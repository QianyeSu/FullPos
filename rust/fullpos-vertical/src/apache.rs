//! OpenIFS CY49R1 `APACHE` coupled vertical interpolation, `PORO1 != PORO2` terrain-following
//! `927`/`ENDPOS` remapping, and `LESCALE` planetary boundary-layer pressure scaling.
//!
//! Reference upstream routines (CY49R1 synced):
//! - `extern/fullpos/upstream/arpifs/pp_obs/apache.F90`
//! - `extern/fullpos/upstream/arpifs/pp_obs/ctstar.F90`
//! - `extern/fullpos/upstream/arpifs/fullpos/endpos.F90`
//! - `extern/fullpos/upstream/arpifs/fullpos/fpps.F90`
//! - `extern/fullpos/upstream/arpifs/fullpos/fpview.F90`
//!
//! Executes in cache-resident column tiles (`VERTICAL_TILE_COLS = 256` for 2D `(ncol, nlev)`
//! layouts; `STRIDED_TILE_COLS = 64` for strided `(n_outer, nlev, n_inner)` layouts) using
//! `try_for_each_init` worker-reused scratch buffers, `ZeroAllocFloat` (`calloc`) outputs,
//! zero full-grid intermediate pressure buffers, and zero `unsafe`.

use fullpos_core::constants::{RATM, RDTDZ1};
use fullpos_core::streaming::{try_par_chunks_mut_with_scratch, try_par_for_each_vec_with_scratch};
use fullpos_core::{FloatSliceRef, FullposError, FullposFloat, Result};

use crate::column_integral::ZeroAllocFloat;
use crate::constants::{
    resolve_custom_thermo, CustomThermo, ThermoConstSource, ThermodynamicConstants,
};
use crate::fast_math::{fast_exp_f64, fast_ln_f64};
use crate::hydrostatic::{
    gpgeo_col_monotonic, gphpre_col_with_prefix, gphpre_pressures_col_with_prefix,
    gprcp_point_with, should_parallelize, validate_hybrid_ab, HybridTopPrefix,
};
use crate::pp_chain::{
    ctstar_point_with_tc, ppflev_point, ppq_col, ppq_col_blend_masked,
    ppt_col_blend_masked_with_tc, ppt_col_with_tc, ppuv_col, ppuv_col_blend_masked,
    resolve_icao_zp, PpBracketPoint, PpColTables,
};
use crate::stream_state::{
    orient_hybrid_ab, prepare_hybrid_geom_tolerant_checked, tolerant_surface_pressure_bounds,
    validate_hybrid_monotonicity_range, FloatSliceIn,
};
use crate::targets::{fpps_col_with_tc, fpview_col, fpview_weights, is_identity_hybrid_grid};

/// Target vertical coordinate specification for OpenIFS CY49R1 `APACHE`.
#[derive(Debug, Clone, Copy)]
pub enum ApacheTarget<'a> {
    /// Constant pressure levels `(nout,)` \[Pa\] shared across all columns (zero 3D buffer).
    Constant(&'a [f64]),
    /// Per-column target pressures `(ncol, nout)` or `(n_outer, nout, n_inner)` \[Pa\],
    /// borrowed zero-copy as `&[f32]` or `&[f64]` via [`FloatSliceIn`].
    PerColumn(FloatSliceIn<'a>),
    /// On-the-fly target hybrid model levels `(ak_tgt, bk_tgt)` (`len = nout + 1`)
    /// evaluated from `target_ps` inside the column tile loop (zero 3D pressure buffer).
    Hybrid { ak: &'a [f64], bk: &'a [f64] },
}

impl<'a> ApacheTarget<'a> {
    /// Construct [`ApacheTarget::PerColumn`] from `&[f32]`, `&[f64]`, [`FloatSliceRef`], or [`FloatSliceIn`].
    #[inline]
    pub fn per_column(targets: impl Into<FloatSliceIn<'a>>) -> Self {
        Self::PerColumn(targets.into())
    }
}

#[inline]
fn validate_apache_target_pressure(p: f64) -> Result<()> {
    if p.is_infinite() || p <= 0.0 {
        return Err(FullposError::InvalidArgument(format!(
            "apache: target pressure must be positive and finite, got {p}"
        )));
    }
    Ok(())
}

#[inline]
fn validate_apache_targets_col(
    targets: FloatSliceIn<'_>,
    range: std::ops::Range<usize>,
) -> Result<()> {
    match targets {
        FloatSliceIn::F64(src) => {
            for &p in &src[range] {
                validate_apache_target_pressure(p)?;
            }
        }
        FloatSliceIn::F32(src) => {
            for &v in &src[range] {
                validate_apache_target_pressure(f64::from(v))?;
            }
        }
    }
    Ok(())
}

#[inline]
fn gather_validate_apache_targets_2d(
    targets: FloatSliceIn<'_>,
    range: std::ops::Range<usize>,
    dst: &mut [f64],
) -> Result<()> {
    match targets {
        FloatSliceIn::F64(src) => {
            for (d, &p) in dst.iter_mut().zip(src[range].iter()) {
                validate_apache_target_pressure(p)?;
                *d = p;
            }
        }
        FloatSliceIn::F32(src) => {
            for (d, &v) in dst.iter_mut().zip(src[range].iter()) {
                let p = f64::from(v);
                validate_apache_target_pressure(p)?;
                *d = p;
            }
        }
    }
    Ok(())
}

#[inline]
fn gather_validate_apache_targets_strided(
    targets: FloatSliceIn<'_>,
    tgt_base: usize,
    nout: usize,
    n_inner: usize,
    tile_cols: usize,
    tile_tgt: &mut [f64],
) -> Result<()> {
    match targets {
        FloatSliceIn::F64(src) => {
            for lev in 0..nout {
                let row = &src[tgt_base + lev * n_inner..tgt_base + lev * n_inner + tile_cols];
                for lj in 0..tile_cols {
                    let p = row[lj];
                    validate_apache_target_pressure(p)?;
                    tile_tgt[lj * nout + lev] = p;
                }
            }
        }
        FloatSliceIn::F32(src) => {
            for lev in 0..nout {
                let row = &src[tgt_base + lev * n_inner..tgt_base + lev * n_inner + tile_cols];
                for lj in 0..tile_cols {
                    let p = f64::from(row[lj]);
                    validate_apache_target_pressure(p)?;
                    tile_tgt[lj * nout + lev] = p;
                }
            }
        }
    }
    Ok(())
}

/// Configuration for OpenIFS CY49R1 `APACHE` coupled vertical interpolation (`927` / `ENDPOS`).
#[derive(Debug, Clone, Copy)]
pub struct ApacheConfig {
    /// Enable `LESCALE` boundary-layer pressure/orography scaling (`YOMPPVI%LESCALE`).
    pub enable_lescale: bool,
    /// Critical PBL thickness \[Pa\] for `FPVIEW` blending (`PDPBLC`, e.g. `17500.0` in `ENDPOS` or `0.0`).
    pub pdpblc: f64,
    /// Compute `CTSTAR` surface temperature extrapolation (`ZTSI`, `ZTSO`) when `PORO1`/`PORO2`
    /// are supplied. Defaults to `false` only when `PORO1 == PORO2 == None` and `PTS1/PTS2 == None`.
    pub use_ctstar: bool,
}

impl Default for ApacheConfig {
    fn default() -> Self {
        Self {
            enable_lescale: false,
            pdpblc: 0.0,
            use_ctstar: false,
        }
    }
}

/// Coupled `(T, U, V, Q)` output returned by OpenIFS CY49R1 `APACHE`.
#[derive(Debug, Clone)]
pub struct ApacheResult<T: FullposFloat> {
    /// Interpolated temperature `(ncol, nout)` \[K\].
    pub temperature: Vec<T>,
    /// Interpolated zonal wind `(ncol, nout)` [m s-1].
    pub u: Vec<T>,
    /// Interpolated meridional wind `(ncol, nout)` [m s-1].
    pub v: Vec<T>,
    /// Interpolated specific humidity `(ncol, nout)` [kg kg-1].
    pub q: Vec<T>,
}

/// General coupled output returned by [`apache_remap_927_strided`] / [`apache_remap_927`].
#[derive(Debug, Clone)]
pub struct Apache927Result<T: FullposFloat> {
    /// Interpolated temperature \[K\].
    pub temperature: Vec<T>,
    /// Optional interpolated zonal wind [m s-1].
    pub u: Option<Vec<T>>,
    /// Optional interpolated meridional wind [m s-1].
    pub v: Option<Vec<T>>,
    /// Optional interpolated specific humidity [kg kg-1].
    pub q: Option<Vec<T>>,
    /// Interpolated passive 3D tracers (e.g. GFL fields other than `q`).
    pub tracers: Vec<Vec<T>>,
}

/// Compute `LESCALE` boundary-layer blending weights (`FPVIEW`, `PDPBLC = 0.0`) when target
/// surface pressure differs from source surface pressure (`YOMPPVI%LESCALE`).
pub fn lescale(
    source_ps: &[f64],
    target_ps: &[f64],
    target_pressures: &[f64],
    ncol: usize,
    nout: usize,
) -> Result<Vec<f64>> {
    fpview_weights(source_ps, target_ps, target_pressures, 0.0, ncol, nout)
}

/// Compute target surface pressure (`PEPS2`) for `PORO1 != PORO2` via OpenIFS CY49R1 `ENDPOS`
/// (`GPHPRE` + `GPRCP` + `GPGEO` + `CTSTAR` + `FPPS`) in cache-resident tiles with zero 3D
/// geopotential or pressure allocations.
///
/// Works on arbitrary C-contiguous `(n_outer, nlev, n_inner)` layouts (`n_inner == 1` for 2D
/// `(ncol, nlev)`), preserving exact `ps[j]` bit-for-bit wherever `source_orography[j] == target_orography[j]`.
#[allow(clippy::too_many_arguments, private_bounds)]
pub fn fpps_terrain_ps_strided<T: FullposFloat>(
    t: &[T],
    q: Option<&[T]>,
    n_outer: usize,
    nlev: usize,
    n_inner: usize,
    ak: &[f64],
    bk: &[f64],
    ps: &[f64],
    source_orography: &[f64],
    target_orography: &[f64],
) -> Result<Vec<f64>> {
    fpps_terrain_ps_strided_with_constants(
        t,
        q,
        n_outer,
        nlev,
        n_inner,
        ak,
        bk,
        ps,
        source_orography,
        target_orography,
        &ThermodynamicConstants::default(),
    )
}

/// Exact OpenIFS CY49R1 `FPPS` surface-pressure solver with custom [`ThermodynamicConstants`].
#[allow(clippy::too_many_arguments, private_bounds)]
pub fn fpps_terrain_ps_strided_with_constants<T: FullposFloat>(
    t: &[T],
    q: Option<&[T]>,
    n_outer: usize,
    nlev: usize,
    n_inner: usize,
    ak: &[f64],
    bk: &[f64],
    ps: &[f64],
    source_orography: &[f64],
    target_orography: &[f64],
    constants: &ThermodynamicConstants,
) -> Result<Vec<f64>> {
    let thermo = resolve_custom_thermo(Some(constants))?;
    fpps_terrain_ps_strided_impl(
        t,
        q,
        n_outer,
        nlev,
        n_inner,
        ak,
        bk,
        ps,
        source_orography,
        target_orography,
        &thermo,
    )
}

#[allow(clippy::too_many_arguments)]
#[cold]
#[inline(never)]
fn reverse_tile_cols(tile: &mut [f64], tile_cols: usize, nlev: usize) {
    for lj in 0..tile_cols {
        tile[lj * nlev..(lj + 1) * nlev].reverse();
    }
}

#[inline(never)]
fn gather_strided_tile<T: FullposFloat>(
    src: &[T],
    dst: &mut [f64],
    in_base: usize,
    nlev: usize,
    n_inner: usize,
    tile_cols: usize,
    src_reversed: bool,
) {
    for k in 0..nlev {
        let row = &src[in_base + k * n_inner..in_base + k * n_inner + tile_cols];
        for lj in 0..tile_cols {
            dst[lj * nlev + k] = row[lj].to_f64();
        }
    }
    if src_reversed {
        reverse_tile_cols(dst, tile_cols, nlev);
    }
}

#[inline(never)]
fn scatter_strided_tile<T: FullposFloat>(
    src: &[f64],
    rows: &mut [&mut [T]],
    tile_cols: usize,
    nout: usize,
) {
    for (lev, dst_row) in rows.iter_mut().enumerate() {
        for lj in 0..tile_cols {
            dst_row[lj] = T::from_f64(src[lj * nout + lev]);
        }
    }
}

#[inline(always)]
fn is_invalid_ps(p: f64) -> bool {
    !p.is_finite() || p <= 0.0
}

#[allow(clippy::too_many_arguments)]
#[inline(never)]
fn run_apache_strided_solve_tile(
    ctx: &ApacheCtx<'_>,
    s: &mut ApacheScratch,
    thermo: &CustomThermo,
    o: usize,
    col_start: usize,
    tile_cols: usize,
    n_inner: usize,
    has_uv: bool,
    has_q: bool,
    has_tracers: bool,
    num_tracers: usize,
    strided_tile: usize,
    per_col_targets: bool,
) -> Result<()> {
    let nlev = ctx.nlev;
    let nout = ctx.nout;
    for lj in 0..tile_cols {
        let j = o * n_inner + col_start + lj;
        if ctx.has_invalid_ps && (is_invalid_ps(ctx.ps[j]) || is_invalid_ps(ctx.eff_target_ps[j])) {
            s.tile_out_t[lj * nout..(lj + 1) * nout].fill(f64::NAN);
            if has_uv {
                s.tile_out_u[lj * nout..(lj + 1) * nout].fill(f64::NAN);
                s.tile_out_v[lj * nout..(lj + 1) * nout].fill(f64::NAN);
            }
            if has_q {
                s.tile_out_q[lj * nout..(lj + 1) * nout].fill(f64::NAN);
            }
            if has_tracers {
                for tr_idx in 0..num_tracers {
                    let out_off = (tr_idx * strided_tile + lj) * nout;
                    s.tile_out_tr[out_off..out_off + nout].fill(f64::NAN);
                }
            }
            continue;
        }
        s.t1_col
            .copy_from_slice(&s.tile_t[lj * nlev..(lj + 1) * nlev]);
        if has_uv {
            s.u1_col
                .copy_from_slice(&s.tile_u[lj * nlev..(lj + 1) * nlev]);
            s.v1_col
                .copy_from_slice(&s.tile_v[lj * nlev..(lj + 1) * nlev]);
        }
        if has_q {
            s.q1_col
                .copy_from_slice(&s.tile_q[lj * nlev..(lj + 1) * nlev]);
        }
        if per_col_targets {
            s.pepr2f_buf
                .copy_from_slice(&s.tile_tgt[lj * nout..(lj + 1) * nout]);
        }
        let (run_escale, is_id, k_src_start) = prepare_and_run_core_col(ctx, s, j, thermo)?;
        s.tile_out_t[lj * nout..(lj + 1) * nout].copy_from_slice(&s.t2_col);
        if has_uv {
            s.tile_out_u[lj * nout..(lj + 1) * nout].copy_from_slice(&s.u2_col);
            s.tile_out_v[lj * nout..(lj + 1) * nout].copy_from_slice(&s.v2_col);
        }
        if has_q {
            s.tile_out_q[lj * nout..(lj + 1) * nout].copy_from_slice(&s.q2_col);
        }
        if has_tracers {
            for tr_idx in 0..num_tracers {
                let in_off = (tr_idx * strided_tile + lj) * nlev;
                s.tr1_col
                    .copy_from_slice(&s.tile_tr_in[in_off..in_off + nlev]);
                interpolate_tracer_col(ctx, s, run_escale, is_id, k_src_start);
                let out_off = (tr_idx * strided_tile + lj) * nout;
                s.tile_out_tr[out_off..out_off + nout].copy_from_slice(&s.tr2_col);
            }
        }
    }
    Ok(())
}

/// Interpolate a strided `(n_outer, nlev, n_inner)` column slab in `fpps` terrain-ps.
fn fpps_terrain_ps_strided_impl<T: FullposFloat>(
    t: &[T],
    q: Option<&[T]>,
    n_outer: usize,
    nlev: usize,
    n_inner: usize,
    ak: &[f64],
    bk: &[f64],
    ps: &[f64],
    source_orography: &[f64],
    target_orography: &[f64],
    thermo: &CustomThermo,
) -> Result<Vec<f64>> {
    if nlev <= 1 {
        return Err(FullposError::InvalidArgument(format!(
            "fpps_terrain_ps requires nlev >= 2, got {nlev}"
        )));
    }
    let ab_nlev = validate_hybrid_ab(ak, bk, 2)?;
    if ab_nlev != nlev {
        return Err(FullposError::dim_mismatch(
            format!("ak/bk length {}", nlev + 1),
            ak.len().to_string(),
        ));
    }
    let ncol = n_outer * n_inner;
    let total_in = ncol * nlev;
    if t.len() != total_in {
        return Err(FullposError::dim_mismatch(
            format!("t length {total_in} ({ncol}x{nlev})"),
            t.len().to_string(),
        ));
    }
    if let Some(q_s) = q {
        if q_s.len() != total_in {
            return Err(FullposError::dim_mismatch(
                format!("q length {total_in} ({ncol}x{nlev})"),
                q_s.len().to_string(),
            ));
        }
    }
    if ps.len() != ncol || source_orography.len() != ncol || target_orography.len() != ncol {
        return Err(FullposError::dim_mismatch(
            format!("ps, source_orography, target_orography length {ncol}"),
            format!(
                "({}, {}, {})",
                ps.len(),
                source_orography.len(),
                target_orography.len()
            ),
        ));
    }
    for (j, (&o1, &o2)) in source_orography
        .iter()
        .zip(target_orography.iter())
        .enumerate()
    {
        if !o1.is_finite() || !o2.is_finite() {
            return Err(FullposError::InvalidArgument(format!(
                "fpps_terrain_ps: orography must be finite at col {j}, got ({o1}, {o2})"
            )));
        }
    }
    let (core, has_invalid_ps) = prepare_hybrid_geom_tolerant_checked(ak, bk, nlev, ps, ncol)?;
    if ncol == 0 {
        return Ok(Vec::new());
    }

    let src_reversed = core.reversed;
    let (ak_cow, bk_cow) = orient_hybrid_ab(ak, bk, src_reversed);
    let ak = ak_cow.as_ref();
    let bk = bk_cow.as_ref();

    let mut vdelb = vec![0.0_f64; nlev];
    let mut vc = vec![0.0_f64; nlev];
    for k in 0..nlev {
        vdelb[k] = bk[k + 1] - bk[k];
        vc[k] = ak[k + 1] * bk[k] - ak[k] * bk[k + 1];
    }
    let top_pressure = thermo.top_pressure();
    let has_zero_top = (ak[0] + bk[0] * core.ps_min <= top_pressure)
        || (ak[0] + bk[0] * core.ps_max <= top_pressure);
    let prefix =
        HybridTopPrefix::build_gphpre(ak, bk, &vdelb, &vc, has_zero_top, top_pressure, true)?;
    let strided_tile = fullpos_core::runtime_config::apache_strided_tile_cols();
    let vertical_tile = fullpos_core::runtime_config::vertical_tile_cols();

    let mut out = vec![0.0_f64; ncol];

    struct FppsScratch {
        presh: Vec<f64>,
        presf: Vec<f64>,
        delp: Vec<f64>,
        rdelp: Vec<f64>,
        lnpr: Vec<f64>,
        alph: Vec<f64>,
        rtgr: Vec<f64>,
        t_col: Vec<f64>,
        rgas: Vec<f64>,
        geoph: Vec<f64>,
        geopf: Vec<f64>,
        tile_t: Vec<f64>,
        tile_q: Vec<f64>,
    }

    let make_scratch = || FppsScratch {
        presh: vec![0.0_f64; nlev + 1],
        presf: vec![0.0_f64; nlev],
        delp: vec![0.0_f64; nlev],
        rdelp: vec![0.0_f64; nlev],
        lnpr: vec![0.0_f64; nlev],
        alph: vec![0.0_f64; nlev],
        rtgr: vec![0.0_f64; nlev],
        t_col: vec![0.0_f64; nlev],
        rgas: vec![thermo.rd(); nlev],
        geoph: vec![0.0_f64; nlev + 1],
        geopf: vec![0.0_f64; nlev],
        tile_t: if n_inner > 1 {
            vec![0.0_f64; strided_tile * nlev]
        } else {
            Vec::new()
        },
        tile_q: if n_inner > 1 && q.is_some() {
            vec![0.0_f64; strided_tile * nlev]
        } else {
            Vec::new()
        },
    };

    let solve_col = |s: &mut FppsScratch, j: usize, has_tile: bool, lj: usize| -> Result<f64> {
        let ps_j = ps[j];
        if has_invalid_ps && is_invalid_ps(ps_j) {
            return Ok(f64::NAN);
        }
        let o1 = source_orography[j];
        let o2 = target_orography[j];
        if o1 == o2 {
            return Ok(ps_j);
        }
        gphpre_col_with_prefix(
            ak,
            bk,
            &vdelb,
            &vc,
            ps_j,
            has_zero_top,
            top_pressure,
            true,
            &prefix,
            &mut s.presh,
            &mut s.presf,
            &mut s.delp,
            &mut s.rdelp,
            &mut s.lnpr,
            &mut s.alph,
            &mut s.rtgr,
        )?;
        if has_tile {
            s.t_col
                .copy_from_slice(&s.tile_t[lj * nlev..(lj + 1) * nlev]);
            if q.is_some() {
                let q_slice = &s.tile_q[lj * nlev..(lj + 1) * nlev];
                for k in 0..nlev {
                    s.rgas[k] = gprcp_point_with(q_slice[k], *thermo).0;
                }
            }
        } else {
            let base = j * nlev;
            for k in 0..nlev {
                s.t_col[k] = t[base + k].to_f64();
            }
            if src_reversed {
                s.t_col.reverse();
            }
            if let Some(q_s) = q {
                for k in 0..nlev {
                    s.rgas[k] = gprcp_point_with(q_s[base + k].to_f64(), *thermo).0;
                }
                if src_reversed {
                    s.rgas.reverse();
                }
            }
        }
        let geoph_monotonic = gpgeo_col_monotonic(
            &s.t_col,
            &s.rgas,
            &s.lnpr,
            &s.alph,
            o1,
            &mut s.geoph,
            &mut s.geopf,
        );
        let (ptstar, _) =
            ctstar_point_with_tc(s.t_col[nlev - 1], ps_j, s.presf[nlev - 1], o1, *thermo);
        let mut p_out = [0.0_f64; 1];
        fpps_col_with_tc(
            &s.geoph,
            &[o2],
            &s.t_col,
            &s.rgas,
            &s.presh,
            ptstar,
            &mut p_out,
            thermo,
            &crate::pp_chain::PpExtrapConfig::default(),
            geoph_monotonic,
            None,
        );
        if o1 > o2 && ptstar.is_nan() {
            return Ok(f64::NAN);
        }
        if !p_out[0].is_finite() || p_out[0] <= 0.0 {
            if o1 < o2
                && p_out[0].is_nan()
                && (s.t_col.iter().any(|v| v.is_nan())
                    || (q.is_some() && s.rgas.iter().any(|v| v.is_nan())))
            {
                return Ok(f64::NAN);
            }
            return Err(FullposError::NumericalError(format!(
                "fpps_terrain_ps: non-positive target surface pressure {} at col {j}",
                p_out[0]
            )));
        }
        Ok(p_out[0])
    };

    if n_inner == 1 {
        let run_tile =
            |s: &mut FppsScratch, (tile_idx, chunk): (usize, &mut [f64])| -> Result<()> {
                let col_start = tile_idx * vertical_tile;
                for (lj, dst) in chunk.iter_mut().enumerate() {
                    *dst = solve_col(s, col_start + lj, false, 0)?;
                }
                Ok(())
            };
        if should_parallelize(total_in) {
            try_par_chunks_mut_with_scratch(
                &mut out,
                vertical_tile,
                true,
                make_scratch,
                |start, chunk, s| run_tile(s, (start / vertical_tile, chunk)),
            )?;
        } else {
            let mut s = make_scratch();
            for (j, dst) in out.iter_mut().enumerate() {
                *dst = solve_col(&mut s, j, false, 0)?;
            }
        }
        return Ok(out);
    }

    let tiles_per_outer = n_inner.div_ceil(strided_tile);
    let mut tile_jobs: Vec<(usize, usize, &mut [f64])> =
        Vec::with_capacity(n_outer * tiles_per_outer);
    for (o, out_outer) in out.chunks_exact_mut(n_inner).enumerate() {
        for (t_idx, seg) in out_outer.chunks_mut(strided_tile).enumerate() {
            tile_jobs.push((o, t_idx * strided_tile, seg));
        }
    }

    let run_strided_tile =
        |s: &mut FppsScratch, (o, col_start, out_seg): (usize, usize, &mut [f64])| -> Result<()> {
            let tile_cols = out_seg.len();
            let base = o * nlev * n_inner + col_start;
            let any_diff = (0..tile_cols).any(|lj| {
                let j = o * n_inner + col_start + lj;
                source_orography[j] != target_orography[j]
            });
            if !any_diff {
                let j0 = o * n_inner + col_start;
                if has_invalid_ps {
                    for (dst, &p_s) in out_seg.iter_mut().zip(&ps[j0..j0 + tile_cols]) {
                        *dst = if is_invalid_ps(p_s) { f64::NAN } else { p_s };
                    }
                } else {
                    out_seg.copy_from_slice(&ps[j0..j0 + tile_cols]);
                }
                return Ok(());
            }
            gather_strided_tile(
                t,
                &mut s.tile_t,
                base,
                nlev,
                n_inner,
                tile_cols,
                src_reversed,
            );
            if let Some(q_s) = q {
                gather_strided_tile(
                    q_s,
                    &mut s.tile_q,
                    base,
                    nlev,
                    n_inner,
                    tile_cols,
                    src_reversed,
                );
            }
            for (lj, dst) in out_seg.iter_mut().enumerate() {
                let j = o * n_inner + col_start + lj;
                *dst = solve_col(s, j, true, lj)?;
            }
            Ok(())
        };

    try_par_for_each_vec_with_scratch(
        tile_jobs,
        should_parallelize(total_in),
        make_scratch,
        |job, s| run_strided_tile(s, job),
    )?;

    Ok(out)
}

/// Worker-reused column and optional strided-tile scratch for `APACHE` `927`.
struct ApacheScratch {
    pres1h: Vec<f64>,
    pres1f: Vec<f64>,
    tables1: PpColTables,
    t1_col: Vec<f64>,
    u1_col: Vec<f64>,
    v1_col: Vec<f64>,
    q1_col: Vec<f64>,
    pr1_col: Vec<f64>,
    pkap1_col: Vec<f64>,
    pepr2f_buf: Vec<f64>,
    lnp2f_buf: Vec<f64>,
    brackets1: Vec<PpBracketPoint>,
    t2_col: Vec<f64>,
    u2_col: Vec<f64>,
    v2_col: Vec<f64>,
    q2_col: Vec<f64>,
    tr1_col: Vec<f64>,
    tr2_col: Vec<f64>,
    buf_a: Vec<f64>,
    buf_b: Vec<f64>,
    // Optional System ESCALE scratch buffers
    zpesch: Vec<f64>,
    zpescf: Vec<f64>,
    tables_e: PpColTables,
    zte_col: Vec<f64>,
    zwalfaf: Vec<f64>,
    brackets_e: Vec<PpBracketPoint>,
    // Optional strided tile gather/scatter buffers (when n_inner > 1)
    tile_t: Vec<f64>,
    tile_u: Vec<f64>,
    tile_v: Vec<f64>,
    tile_q: Vec<f64>,
    tile_tgt: Vec<f64>,
    tile_out_t: Vec<f64>,
    tile_out_u: Vec<f64>,
    tile_out_v: Vec<f64>,
    tile_out_q: Vec<f64>,
    tile_tr_in: Vec<f64>,
    tile_out_tr: Vec<f64>,
}

impl ApacheScratch {
    #[allow(clippy::too_many_arguments)]
    fn new(
        nlev: usize,
        nout: usize,
        has_uv: bool,
        has_q: bool,
        num_tracers: usize,
        enable_lescale: bool,
        is_strided: bool,
        per_col_targets: bool,
        strided_tile: usize,
        thermo: &CustomThermo,
    ) -> Self {
        let has_tracers = num_tracers > 0;
        Self {
            pres1h: vec![0.0_f64; nlev + 1],
            pres1f: vec![0.0_f64; nlev],
            tables1: PpColTables::new(nlev),
            t1_col: vec![0.0_f64; nlev],
            u1_col: if has_uv {
                vec![0.0_f64; nlev]
            } else {
                Vec::new()
            },
            v1_col: if has_uv {
                vec![0.0_f64; nlev]
            } else {
                Vec::new()
            },
            q1_col: if has_q {
                vec![0.0_f64; nlev]
            } else {
                Vec::new()
            },
            pr1_col: vec![thermo.rd(); nlev],
            pkap1_col: vec![thermo.rkappa(); nlev],
            pepr2f_buf: vec![0.0_f64; nout],
            lnp2f_buf: vec![0.0_f64; nout],
            brackets1: Vec::with_capacity(nout),
            t2_col: vec![0.0_f64; nout],
            u2_col: if has_uv {
                vec![0.0_f64; nout]
            } else {
                Vec::new()
            },
            v2_col: if has_uv {
                vec![0.0_f64; nout]
            } else {
                Vec::new()
            },
            q2_col: if has_q {
                vec![0.0_f64; nout]
            } else {
                Vec::new()
            },
            tr1_col: if has_tracers {
                vec![0.0_f64; nlev]
            } else {
                Vec::new()
            },
            tr2_col: if has_tracers {
                vec![0.0_f64; nout]
            } else {
                Vec::new()
            },
            buf_a: vec![0.0_f64; nlev + 1],
            buf_b: vec![0.0_f64; nlev + 1],
            zpesch: if enable_lescale {
                vec![0.0_f64; nlev + 1]
            } else {
                Vec::new()
            },
            zpescf: if enable_lescale {
                vec![0.0_f64; nlev]
            } else {
                Vec::new()
            },
            tables_e: PpColTables::new(if enable_lescale { nlev } else { 0 }),
            zte_col: if enable_lescale {
                vec![0.0_f64; nlev]
            } else {
                Vec::new()
            },
            zwalfaf: if enable_lescale {
                vec![0.0_f64; nout]
            } else {
                Vec::new()
            },
            brackets_e: if enable_lescale {
                vec![
                    PpBracketPoint {
                        klevb_half: 1,
                        klevb_full: 1,
                        ldbelo: false,
                        ldbels: false,
                    };
                    nout
                ]
            } else {
                Vec::new()
            },
            tile_t: if is_strided {
                vec![0.0_f64; strided_tile * nlev]
            } else {
                Vec::new()
            },
            tile_u: if is_strided && has_uv {
                vec![0.0_f64; strided_tile * nlev]
            } else {
                Vec::new()
            },
            tile_v: if is_strided && has_uv {
                vec![0.0_f64; strided_tile * nlev]
            } else {
                Vec::new()
            },
            tile_q: if is_strided && has_q {
                vec![0.0_f64; strided_tile * nlev]
            } else {
                Vec::new()
            },
            tile_tgt: if is_strided && per_col_targets {
                vec![0.0_f64; strided_tile * nout]
            } else {
                Vec::new()
            },
            tile_out_t: if is_strided {
                vec![0.0_f64; strided_tile * nout]
            } else {
                Vec::new()
            },
            tile_out_u: if is_strided && has_uv {
                vec![0.0_f64; strided_tile * nout]
            } else {
                Vec::new()
            },
            tile_out_v: if is_strided && has_uv {
                vec![0.0_f64; strided_tile * nout]
            } else {
                Vec::new()
            },
            tile_out_q: if is_strided && has_q {
                vec![0.0_f64; strided_tile * nout]
            } else {
                Vec::new()
            },
            tile_tr_in: if is_strided && has_tracers {
                vec![0.0_f64; num_tracers * strided_tile * nlev]
            } else {
                Vec::new()
            },
            tile_out_tr: if is_strided && has_tracers {
                vec![0.0_f64; num_tracers * strided_tile * nout]
            } else {
                Vec::new()
            },
        }
    }
}

/// Shared read-only metadata passed into every `APACHE` column execution.
struct ApacheCtx<'a> {
    nlev: usize,
    nout: usize,
    ak: &'a [f64],
    bk: &'a [f64],
    ps: &'a [f64],
    eff_target_ps: &'a [f64],
    target: ApacheTarget<'a>,
    const_lnp: &'a [f64],
    source_orography: Option<&'a [f64]>,
    target_orography: Option<&'a [f64]>,
    pts1_in: Option<&'a [f64]>,
    pts2_in: Option<&'a [f64]>,
    config: ApacheConfig,
    has_ctstar_inputs: bool,
    is_identity_hybrid: bool,
    src_reversed: bool,
    has_invalid_ps: bool,
    has_zero_top_1: bool,
    has_zero_top_e: bool,
    prefix_1: &'a HybridTopPrefix,
    prefix_e: &'a HybridTopPrefix,
    has_uv: bool,
    has_q: bool,
    icao_zp: &'a [f64; 9],
}

/// Prepare System 1 & optional System ESCALE column geometry/brackets/temperatures for column `j`,
/// and run core `(T, U, V, Q)` interpolation into `scratch.{t2_col, u2_col, v2_col, q2_col}`.
///
/// Returns `(run_escale, is_identity_col, k_src_start_escale)`.
#[inline]
#[allow(clippy::too_many_arguments)]
fn prepare_and_run_core_col(
    ctx: &ApacheCtx<'_>,
    s: &mut ApacheScratch,
    j: usize,
    thermo: &CustomThermo,
) -> Result<(bool, bool, usize)> {
    let nlev = ctx.nlev;
    let nout = ctx.nout;
    let ps1 = ctx.ps[j];
    let ps2 = ctx.eff_target_ps[j];

    let poro1 = ctx.source_orography.map_or(0.0, |src| src[j]);
    let poro2 = ctx.target_orography.map_or(0.0, |tgt| tgt[j]);

    gphpre_pressures_col_with_prefix(
        ctx.ak,
        ctx.bk,
        ps1,
        ctx.has_zero_top_1,
        ctx.prefix_1,
        &mut s.pres1h,
        &mut s.pres1f,
    )?;

    if ctx.has_q {
        for k in 0..nlev {
            let (r_moist, _, kap) = gprcp_point_with(s.q1_col[k], *thermo);
            s.pr1_col[k] = r_moist;
            s.pkap1_col[k] = kap;
        }
    }

    let rg = thermo.g();
    let (pts1, pts2, ztstar1, ztsea1) = if ctx.has_ctstar_inputs {
        let (ct_tstar1, _) =
            ctstar_point_with_tc(s.t1_col[nlev - 1], ps1, s.pres1f[nlev - 1], poro1, *thermo);
        let p1 = ctx.pts1_in.map_or(ct_tstar1, |a| a[j]);
        let p2 = ctx
            .pts2_in
            .map_or(p1 + (RDTDZ1 / rg) * (poro2 - poro1), |a| a[j]);
        let t0_1 = p1 + (-RDTDZ1 / rg) * poro1;
        (p1, p2, p1, t0_1)
    } else {
        let t_bot = s.t1_col[nlev - 1];
        (t_bot, t_bot, t_bot, t_bot)
    };

    if ctx.is_identity_hybrid && ps1 == ps2 && poro1 == poro2 && pts1 == pts2 {
        s.t2_col.copy_from_slice(&s.t1_col);
        if ctx.src_reversed {
            s.t2_col.reverse();
        }
        if ctx.has_uv {
            s.u2_col.copy_from_slice(&s.u1_col);
            s.v2_col.copy_from_slice(&s.v1_col);
            if ctx.src_reversed {
                s.u2_col.reverse();
                s.v2_col.reverse();
            }
        }
        if ctx.has_q {
            s.q2_col.copy_from_slice(&s.q1_col);
            if ctx.src_reversed {
                s.q2_col.reverse();
            }
        }
        return Ok((false, true, 0));
    }

    s.tables1
        .fill_full_with_prefix(&s.pres1h, &s.pres1f, ctx.prefix_1, false);

    let (pepr2f, lnp2f): (&[f64], &[f64]) = match ctx.target {
        ApacheTarget::Constant(levels) => (levels, ctx.const_lnp),
        ApacheTarget::PerColumn(_) => {
            for lev in 0..nout {
                s.lnp2f_buf[lev] = fast_ln_f64(s.pepr2f_buf[lev]);
            }
            (&s.pepr2f_buf, &s.lnp2f_buf)
        }
        ApacheTarget::Hybrid { ak: tak, bk: tbk } => {
            for lev in 0..nout {
                let p_top = tak[lev] + tbk[lev] * ps2;
                let p_bot = tak[lev + 1] + tbk[lev + 1] * ps2;
                let p2 = 0.5 * (p_top + p_bot);
                if !p2.is_finite() || p2 <= 0.0 {
                    return Err(FullposError::InvalidArgument(format!(
                        "apache: non-positive target hybrid pressure {p2} at col {j}, level {lev}"
                    )));
                }
                s.pepr2f_buf[lev] = p2;
                s.lnp2f_buf[lev] = fast_ln_f64(p2);
            }
            (&s.pepr2f_buf, &s.lnp2f_buf)
        }
    };

    s.brackets1.clear();
    for &p2 in pepr2f {
        s.brackets1.push(ppflev_point(&s.pres1h, &s.pres1f, p2));
    }

    // System 1 interpolations (apache.F90 sections 4.2.2-4.2.4)
    if ctx.has_uv {
        ppuv_col(
            &s.tables1,
            &s.brackets1,
            lnp2f,
            &s.u1_col,
            &s.v1_col,
            &mut s.u2_col,
            &mut s.v2_col,
            &mut s.buf_a,
            &mut s.buf_b,
        );
    }
    ppt_col_with_tc(
        &s.tables1,
        &s.brackets1,
        pepr2f,
        lnp2f,
        true,
        poro1,
        ztstar1,
        ztsea1,
        &s.pr1_col,
        &s.t1_col,
        &mut s.t2_col,
        &mut s.buf_a,
        &mut s.buf_b,
        ctx.icao_zp,
        *thermo,
    );
    if ctx.has_q {
        ppq_col(
            &s.tables1,
            &s.brackets1,
            pepr2f,
            &s.q1_col,
            &mut s.q2_col,
            &mut s.buf_a,
        );
    }

    let mut run_escale =
        ctx.config.enable_lescale && !(ps1 == ps2 && poro1 == poro2 && pts1 == pts2);
    let mut k_src_start = 0usize;
    if run_escale {
        fpview_col(ps1, ps2, pepr2f, ctx.config.pdpblc, &mut s.zwalfaf);
        if !s.zwalfaf.iter().any(|&w| w < 1.0) {
            run_escale = false;
        }
    }

    if run_escale {
        gphpre_pressures_col_with_prefix(
            ctx.ak,
            ctx.bk,
            ps2,
            ctx.has_zero_top_e,
            ctx.prefix_e,
            &mut s.zpesch,
            &mut s.zpescf,
        )?;

        let mut any_non_below = false;
        let mut min_ibl = nlev;
        for lev in 0..nout {
            if s.zwalfaf[lev] < 1.0 {
                let b = ppflev_point(&s.zpesch, &s.zpescf, pepr2f[lev]);
                s.brackets_e[lev] = b;
                if !b.ldbelo {
                    any_non_below = true;
                    min_ibl = min_ibl.min(b.klevb_full);
                }
            }
        }
        k_src_start = if nlev <= 3 || (any_non_below && min_ibl <= 3) {
            0
        } else if any_non_below {
            min_ibl - 2
        } else {
            nlev - 1
        };

        s.tables_e.fill_suffix_with_fast_ln(
            &s.zpesch,
            &s.zpescf,
            k_src_start,
            thermo.top_pressure(),
        );

        let ln_ratm = RATM.ln();
        let kap_bot = s.pkap1_col[nlev - 1];
        let zthets1 = pts1 * fast_exp_f64(kap_bot * (ln_ratm - s.tables1.ln_presh[nlev]));
        let zthets2 = pts2 * fast_exp_f64(kap_bot * (ln_ratm - s.tables_e.ln_presh[nlev]));
        for k in k_src_start..nlev {
            let kap = s.pkap1_col[k];
            let zthet1 = s.t1_col[k] * fast_exp_f64(kap * (ln_ratm - s.tables1.ln_presf[k + 1]));
            s.zte_col[k] = (zthet1 - zthets1 + zthets2)
                * fast_exp_f64(kap * (s.tables_e.ln_presf[k + 1] - ln_ratm));
        }

        if ctx.has_uv {
            ppuv_col_blend_masked(
                &s.tables_e,
                &s.brackets_e,
                lnp2f,
                &s.zwalfaf,
                k_src_start,
                &s.u1_col,
                &s.v1_col,
                &mut s.u2_col,
                &mut s.v2_col,
                &mut s.buf_a,
                &mut s.buf_b,
            );
        }

        ppt_col_blend_masked_with_tc(
            &s.tables_e,
            &s.brackets_e,
            pepr2f,
            lnp2f,
            &s.zwalfaf,
            k_src_start,
            any_non_below,
            true,
            poro2,
            pts2,
            ztsea1,
            &s.pr1_col,
            &s.zte_col,
            &mut s.t2_col,
            &mut s.buf_a,
            &mut s.buf_b,
            ctx.icao_zp,
            *thermo,
        );

        if ctx.has_q {
            ppq_col_blend_masked(
                &s.tables_e,
                &s.brackets_e,
                pepr2f,
                &s.zwalfaf,
                k_src_start,
                &s.q1_col,
                &mut s.q2_col,
                &mut s.buf_a,
            );
        }
    }

    Ok((run_escale, false, k_src_start))
}

#[inline]
fn interpolate_tracer_col(
    ctx: &ApacheCtx<'_>,
    s: &mut ApacheScratch,
    run_escale: bool,
    is_identity: bool,
    k_src_start: usize,
) {
    if is_identity {
        s.tr2_col.copy_from_slice(&s.tr1_col);
        if ctx.src_reversed {
            s.tr2_col.reverse();
        }
        return;
    }
    let pepr2f: &[f64] = match ctx.target {
        ApacheTarget::Constant(levels) => levels,
        _ => &s.pepr2f_buf,
    };
    ppq_col(
        &s.tables1,
        &s.brackets1,
        pepr2f,
        &s.tr1_col,
        &mut s.tr2_col,
        &mut s.buf_a,
    );
    if run_escale {
        ppq_col_blend_masked(
            &s.tables_e,
            &s.brackets_e,
            pepr2f,
            &s.zwalfaf,
            k_src_start,
            &s.tr1_col,
            &mut s.tr2_col,
            &mut s.buf_a,
        );
    }
}

fn split_strided_output_tiles<T>(
    out: &mut [T],
    n_outer: usize,
    nout: usize,
    n_inner: usize,
    strided_tile: usize,
) -> Vec<(usize, usize, Vec<&mut [T]>)> {
    let tiles_per_outer = n_inner.div_ceil(strided_tile);
    let mut all_tiles: Vec<(usize, usize, Vec<&mut [T]>)> =
        Vec::with_capacity(n_outer * tiles_per_outer);
    for (o, out_outer) in out.chunks_exact_mut(nout * n_inner).enumerate() {
        let mut tiles_for_o: Vec<Vec<&mut [T]>> = (0..tiles_per_outer)
            .map(|_| Vec::with_capacity(nout))
            .collect();
        for row in out_outer.chunks_exact_mut(n_inner) {
            for (t_idx, seg) in row.chunks_mut(strided_tile).enumerate() {
                tiles_for_o[t_idx].push(seg);
            }
        }
        for (t_idx, rows) in tiles_for_o.into_iter().enumerate() {
            all_tiles.push((o, t_idx * strided_tile, rows));
        }
    }
    all_tiles
}

/// General OpenIFS CY49R1 `APACHE` `927` / `ENDPOS` coupled vertical interpolation on
/// arbitrary C-contiguous `(n_outer, nlev, n_inner)` layouts (`n_inner == 1` for 2D `(ncol, nlev)`).
///
/// Supports:
/// - `PORO1 != PORO2` (`source_orography`, `target_orography` in geopotential `m2 s-2`) with
///   `CTSTAR` surface temperature extrapolation (`ZTSTAR`/`ZT0`), `LESCALE` PBL scaling (`PDPBLC`),
///   and sub-surface `PPT`/`PPQ`/`PPUV` handling matching `apache.F90` bit-for-bit;
/// - On-the-fly [`ApacheTarget::Hybrid`] and [`ApacheTarget::Constant`] with zero 3D target pressure buffer;
/// - Optional `(U, V)` winds, optional `Q`, and arbitrary passive 3D tracers interpolated in one pass;
/// - Native `f32`/`f64`, `ZeroAllocFloat` (`calloc`), `try_for_each_init` worker-reused scratch, and `ncol == 0`.
#[allow(clippy::too_many_arguments, clippy::type_complexity, private_bounds)]
pub fn apache_remap_927_strided<T: ZeroAllocFloat>(
    n_outer: usize,
    nlev: usize,
    n_inner: usize,
    nout: usize,
    t: &[T],
    u: Option<&[T]>,
    v: Option<&[T]>,
    q: Option<&[T]>,
    tracers: &[&[T]],
    ak: &[f64],
    bk: &[f64],
    ps: &[f64],
    target: ApacheTarget<'_>,
    target_ps: Option<&[f64]>,
    source_orography: Option<&[f64]>,
    target_orography: Option<&[f64]>,
    pts1: Option<&[f64]>,
    pts2: Option<&[f64]>,
    config: ApacheConfig,
) -> Result<Apache927Result<T>> {
    apache_remap_927_strided_with_constants(
        n_outer,
        nlev,
        n_inner,
        nout,
        t,
        u,
        v,
        q,
        tracers,
        ak,
        bk,
        ps,
        target,
        target_ps,
        source_orography,
        target_orography,
        pts1,
        pts2,
        config,
        &ThermodynamicConstants::default(),
    )
}

/// General OpenIFS CY49R1 `APACHE` `927`/`ENDPOS` remapping with custom
/// [`ThermodynamicConstants`].
#[allow(clippy::too_many_arguments, clippy::type_complexity, private_bounds)]
pub fn apache_remap_927_strided_with_constants<T: ZeroAllocFloat>(
    n_outer: usize,
    nlev: usize,
    n_inner: usize,
    nout: usize,
    t: &[T],
    u: Option<&[T]>,
    v: Option<&[T]>,
    q: Option<&[T]>,
    tracers: &[&[T]],
    ak: &[f64],
    bk: &[f64],
    ps: &[f64],
    target: ApacheTarget<'_>,
    target_ps: Option<&[f64]>,
    source_orography: Option<&[f64]>,
    target_orography: Option<&[f64]>,
    pts1: Option<&[f64]>,
    pts2: Option<&[f64]>,
    config: ApacheConfig,
    constants: &ThermodynamicConstants,
) -> Result<Apache927Result<T>> {
    let thermo = resolve_custom_thermo(Some(constants))?;
    apache_remap_927_strided_impl(
        n_outer,
        nlev,
        n_inner,
        nout,
        t,
        u,
        v,
        q,
        tracers,
        ak,
        bk,
        ps,
        target,
        target_ps,
        source_orography,
        target_orography,
        pts1,
        pts2,
        config,
        &thermo,
    )
}

#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn apache_remap_927_strided_impl<T: ZeroAllocFloat>(
    n_outer: usize,
    nlev: usize,
    n_inner: usize,
    nout: usize,
    t: &[T],
    u: Option<&[T]>,
    v: Option<&[T]>,
    q: Option<&[T]>,
    tracers: &[&[T]],
    ak: &[f64],
    bk: &[f64],
    ps: &[f64],
    target: ApacheTarget<'_>,
    target_ps: Option<&[f64]>,
    source_orography: Option<&[f64]>,
    target_orography: Option<&[f64]>,
    pts1: Option<&[f64]>,
    pts2: Option<&[f64]>,
    config: ApacheConfig,
    thermo: &CustomThermo,
) -> Result<Apache927Result<T>> {
    if nlev <= 1 || nout == 0 {
        return Err(FullposError::InvalidArgument(format!(
            "apache requires nlev >= 2 and nout >= 1; got nlev={nlev}, nout={nout}"
        )));
    }
    let ab_nlev = validate_hybrid_ab(ak, bk, 2)?;
    if ab_nlev != nlev {
        return Err(FullposError::dim_mismatch(
            format!("ak/bk length {}", nlev + 1),
            ak.len().to_string(),
        ));
    }
    if u.is_some() != v.is_some() {
        return Err(FullposError::InvalidArgument(
            "apache: u and v must either both be provided or both be None".to_string(),
        ));
    }
    if !config.pdpblc.is_finite() || config.pdpblc < 0.0 {
        return Err(FullposError::InvalidArgument(format!(
            "apache: pdpblc must be finite and non-negative, got {}",
            config.pdpblc
        )));
    }

    let ncol = n_outer * n_inner;
    let total_in = ncol * nlev;
    if t.len() != total_in {
        return Err(FullposError::dim_mismatch(
            format!("t length {total_in} ({ncol}x{nlev})"),
            t.len().to_string(),
        ));
    }
    if let Some(us) = u {
        if us.len() != total_in {
            return Err(FullposError::dim_mismatch(
                format!("u length {total_in} ({ncol}x{nlev})"),
                us.len().to_string(),
            ));
        }
    }
    if let Some(vs) = v {
        if vs.len() != total_in {
            return Err(FullposError::dim_mismatch(
                format!("v length {total_in} ({ncol}x{nlev})"),
                vs.len().to_string(),
            ));
        }
    }
    if let Some(qs) = q {
        if qs.len() != total_in {
            return Err(FullposError::dim_mismatch(
                format!("q length {total_in} ({ncol}x{nlev})"),
                qs.len().to_string(),
            ));
        }
    }
    for (idx, tr) in tracers.iter().enumerate() {
        if tr.len() != total_in {
            return Err(FullposError::dim_mismatch(
                format!("tracer[{idx}] length {total_in} ({ncol}x{nlev})"),
                tr.len().to_string(),
            ));
        }
    }

    if ps.len() != ncol {
        return Err(FullposError::dim_mismatch(
            format!("ps length {ncol}"),
            ps.len().to_string(),
        ));
    }
    let eff_target_ps = match target_ps {
        Some(tps) => {
            if tps.len() != ncol {
                return Err(FullposError::dim_mismatch(
                    format!("target_ps length {ncol}"),
                    tps.len().to_string(),
                ));
            }
            tps
        }
        None => ps,
    };

    for (name, opt) in [
        ("source_orography", source_orography),
        ("target_orography", target_orography),
        ("pts1", pts1),
        ("pts2", pts2),
    ] {
        if let Some(s) = opt {
            if s.len() != ncol {
                return Err(FullposError::dim_mismatch(
                    format!("{name} length {ncol}"),
                    s.len().to_string(),
                ));
            }
        }
    }

    let (core, has_invalid_ps1) = prepare_hybrid_geom_tolerant_checked(ak, bk, nlev, ps, ncol)?;
    let ((ps2_min, ps2_max), has_invalid_ps2) = if target_ps.is_some() {
        tolerant_surface_pressure_bounds(eff_target_ps, ncol)?
    } else {
        ((core.ps_min, core.ps_max), has_invalid_ps1)
    };
    let has_invalid_ps = has_invalid_ps1 || has_invalid_ps2;
    if target_ps.is_some()
        && config.enable_lescale
        && (ps2_min < core.ps_min || ps2_max > core.ps_max)
    {
        let rev_e = validate_hybrid_monotonicity_range(
            ak,
            bk,
            nlev,
            core.ps_min.min(ps2_min),
            core.ps_max.max(ps2_max),
        )?;
        if rev_e != core.reversed {
            return Err(FullposError::InvalidArgument(
                "apache: hybrid half-level ordering reverses between source and target surface pressures"
                    .to_string(),
            ));
        }
    }

    let total_out = ncol * nout;
    let is_identity_hybrid = match target {
        ApacheTarget::Constant(levels) => {
            if levels.len() != nout {
                return Err(FullposError::dim_mismatch(
                    format!("target levels length {nout}"),
                    levels.len().to_string(),
                ));
            }
            for &p in levels {
                if !p.is_finite() || p <= 0.0 {
                    return Err(FullposError::InvalidArgument(format!(
                        "apache: target pressure must be positive and finite, got {p}"
                    )));
                }
            }
            false
        }
        ApacheTarget::PerColumn(targets) => {
            if targets.len() != total_out {
                return Err(FullposError::dim_mismatch(
                    format!("targets length {total_out} ({ncol}x{nout})"),
                    targets.len().to_string(),
                ));
            }
            // Per-column targets may carry `NaN` (propagated to `NaN` outputs);
            // positivity and finiteness are validated on the fly inside the worker tile gather loops.
            false
        }
        ApacheTarget::Hybrid { ak: tak, bk: tbk } => {
            let tgt_nlev = validate_hybrid_ab(tak, tbk, 1)?;
            if tgt_nlev != nout {
                return Err(FullposError::dim_mismatch(
                    format!("target ak/bk length {}", nout + 1),
                    tak.len().to_string(),
                ));
            }
            prepare_hybrid_geom_tolerant_checked(tak, tbk, nout, eff_target_ps, ncol)?;
            is_identity_hybrid_grid(ak, bk, tak, tbk)
        }
    };

    if let Some(o1) = source_orography {
        for (j, &val) in o1.iter().enumerate() {
            if !val.is_finite() {
                return Err(FullposError::InvalidArgument(format!(
                    "apache: source_orography must be finite at col {j}, got {val}"
                )));
            }
        }
    }
    if let Some(o2) = target_orography {
        for (j, &val) in o2.iter().enumerate() {
            if !val.is_finite() {
                return Err(FullposError::InvalidArgument(format!(
                    "apache: target_orography must be finite at col {j}, got {val}"
                )));
            }
        }
    }
    if let Some(ts1) = pts1 {
        for (j, &val) in ts1.iter().enumerate() {
            if !val.is_finite() || val <= 0.0 {
                return Err(FullposError::InvalidArgument(format!(
                    "apache: pts1 must be positive and finite at col {j}, got {val}"
                )));
            }
        }
    }
    if let Some(ts2) = pts2 {
        for (j, &val) in ts2.iter().enumerate() {
            if !val.is_finite() || val <= 0.0 {
                return Err(FullposError::InvalidArgument(format!(
                    "apache: pts2 must be positive and finite at col {j}, got {val}"
                )));
            }
        }
    }

    if ncol == 0 {
        return Ok(Apache927Result {
            temperature: Vec::new(),
            u: u.map(|_| Vec::new()),
            v: v.map(|_| Vec::new()),
            q: q.map(|_| Vec::new()),
            tracers: vec![Vec::new(); tracers.len()],
        });
    }

    let const_lnp: Vec<f64> = match target {
        ApacheTarget::Constant(levels) => levels.iter().map(|&p| p.ln()).collect(),
        _ => Vec::new(),
    };

    let src_reversed = core.reversed;
    let (ak_cow, bk_cow) = orient_hybrid_ab(ak, bk, src_reversed);
    let ak = ak_cow.as_ref();
    let bk = bk_cow.as_ref();

    let mut vdelb = vec![0.0_f64; nlev];
    let mut vc = vec![0.0_f64; nlev];
    for k in 0..nlev {
        vdelb[k] = bk[k + 1] - bk[k];
        vc[k] = ak[k + 1] * bk[k] - ak[k] * bk[k + 1];
    }
    let top_pressure = thermo.top_pressure();
    let has_zero_top_1 = (ak[0] + bk[0] * core.ps_min <= top_pressure)
        || (ak[0] + bk[0] * core.ps_max <= top_pressure);
    let prefix_1 =
        HybridTopPrefix::build_gphpre(ak, bk, &vdelb, &vc, has_zero_top_1, top_pressure, true)?;
    let has_zero_top_e = if config.enable_lescale {
        (ak[0] + bk[0] * ps2_min <= top_pressure) || (ak[0] + bk[0] * ps2_max <= top_pressure)
    } else {
        false
    };
    let opt_prefix_e = if config.enable_lescale && has_zero_top_e != has_zero_top_1 {
        Some(HybridTopPrefix::build_gphpre(
            ak,
            bk,
            &vdelb,
            &vc,
            has_zero_top_e,
            top_pressure,
            true,
        )?)
    } else {
        None
    };
    let prefix_e = opt_prefix_e.as_ref().unwrap_or(&prefix_1);

    let has_uv = u.is_some();
    let has_q = q.is_some();
    let has_tracers = !tracers.is_empty();
    let has_ctstar_inputs = config.use_ctstar
        || source_orography.is_some()
        || target_orography.is_some()
        || pts1.is_some()
        || pts2.is_some();

    let mut custom_zp = [0.0_f64; 9];
    let icao_zp = resolve_icao_zp(
        thermo.rd(),
        thermo.g(),
        thermo.standard_surface_pressure(),
        &mut custom_zp,
    );

    let ctx = ApacheCtx {
        nlev,
        nout,
        ak,
        bk,
        ps,
        eff_target_ps,
        target,
        const_lnp: &const_lnp,
        source_orography,
        target_orography,
        pts1_in: pts1,
        pts2_in: pts2,
        config,
        has_ctstar_inputs,
        is_identity_hybrid,
        src_reversed,
        has_invalid_ps,
        has_zero_top_1,
        has_zero_top_e,
        prefix_1: &prefix_1,
        prefix_e,
        has_uv,
        has_q,
        icao_zp,
    };

    let mut t_out = T::alloc_zeroed(total_out);
    let mut u_out = if has_uv {
        T::alloc_zeroed(total_out)
    } else {
        Vec::new()
    };
    let mut v_out = if has_uv {
        T::alloc_zeroed(total_out)
    } else {
        Vec::new()
    };
    let mut q_out = if has_q {
        T::alloc_zeroed(total_out)
    } else {
        Vec::new()
    };
    let mut tracers_out: Vec<Vec<T>> = (0..tracers.len())
        .map(|_| T::alloc_zeroed(total_out))
        .collect();

    let per_col_targets = matches!(target, ApacheTarget::PerColumn(_));
    let work_items = ncol * nlev.max(nout);

    // -----------------------------------------------------------------------
    // Path A: 2D unit-stride `(ncol, nlev)` (`n_inner == 1`)
    // -----------------------------------------------------------------------
    if n_inner == 1 {
        let make_scratch = || {
            ApacheScratch::new(
                nlev,
                nout,
                has_uv,
                has_q,
                tracers.len(),
                config.enable_lescale,
                false,
                false,
                0,
                thermo,
            )
        };

        let vertical_tile = fullpos_core::runtime_config::vertical_tile_cols();
        let chunk_elems = vertical_tile * nout;
        let t_chunks: Vec<&mut [T]> = t_out.chunks_mut(chunk_elems).collect();
        let ntiles = t_chunks.len();

        let mut u_chunks: Vec<&mut [T]> = if has_uv {
            u_out.chunks_mut(chunk_elems).collect()
        } else {
            Vec::new()
        };
        let mut v_chunks: Vec<&mut [T]> = if has_uv {
            v_out.chunks_mut(chunk_elems).collect()
        } else {
            Vec::new()
        };
        let mut q_chunks: Vec<&mut [T]> = if has_q {
            q_out.chunks_mut(chunk_elems).collect()
        } else {
            Vec::new()
        };
        let mut tr_tile_chunks: Vec<Vec<&mut [T]>> = (0..ntiles)
            .map(|_| Vec::with_capacity(tracers.len()))
            .collect();
        for tr_vec in &mut tracers_out {
            for (tile_idx, seg) in tr_vec.chunks_mut(chunk_elems).enumerate() {
                tr_tile_chunks[tile_idx].push(seg);
            }
        }

        let mut tile_jobs: Vec<(
            usize,
            &mut [T],
            Option<&mut [T]>,
            Option<&mut [T]>,
            Option<&mut [T]>,
            Vec<&mut [T]>,
        )> = Vec::with_capacity(ntiles);
        for (tile_idx, tc) in t_chunks.into_iter().enumerate() {
            let uc = if has_uv {
                Some(std::mem::take(&mut u_chunks[tile_idx]))
            } else {
                None
            };
            let vc = if has_uv {
                Some(std::mem::take(&mut v_chunks[tile_idx]))
            } else {
                None
            };
            let qc = if has_q {
                Some(std::mem::take(&mut q_chunks[tile_idx]))
            } else {
                None
            };
            let trc = std::mem::take(&mut tr_tile_chunks[tile_idx]);
            tile_jobs.push((tile_idx * vertical_tile, tc, uc, vc, qc, trc));
        }

        let run_2d_tile = |s: &mut ApacheScratch,
                           (col_start, tc, mut uc, mut vc, mut qc, mut trc): (
            usize,
            &mut [T],
            Option<&mut [T]>,
            Option<&mut [T]>,
            Option<&mut [T]>,
            Vec<&mut [T]>,
        )|
         -> Result<()> {
            let tile_cols = tc.len() / nout;
            for lj in 0..tile_cols {
                let j = col_start + lj;
                if ctx.has_invalid_ps
                    && (is_invalid_ps(ctx.ps[j]) || is_invalid_ps(ctx.eff_target_ps[j]))
                {
                    if let ApacheTarget::PerColumn(targets) = ctx.target {
                        validate_apache_targets_col(targets, j * nout..(j + 1) * nout)?;
                    }
                    let out_r = lj * nout..(lj + 1) * nout;
                    let nan = T::from_f64(f64::NAN);
                    tc[out_r.clone()].fill(nan);
                    if let (Some(u_dst), Some(v_dst)) = (uc.as_deref_mut(), vc.as_deref_mut()) {
                        u_dst[out_r.clone()].fill(nan);
                        v_dst[out_r.clone()].fill(nan);
                    }
                    if let Some(q_dst) = qc.as_deref_mut() {
                        q_dst[out_r.clone()].fill(nan);
                    }
                    if has_tracers {
                        for tr_dst in &mut trc {
                            tr_dst[out_r.clone()].fill(nan);
                        }
                    }
                    continue;
                }
                let in_r = j * nlev..(j + 1) * nlev;
                for k in 0..nlev {
                    s.t1_col[k] = t[in_r.start + k].to_f64();
                }
                if ctx.src_reversed {
                    s.t1_col.reverse();
                }
                if let (Some(us), Some(vs)) = (u, v) {
                    for k in 0..nlev {
                        s.u1_col[k] = us[in_r.start + k].to_f64();
                        s.v1_col[k] = vs[in_r.start + k].to_f64();
                    }
                    if ctx.src_reversed {
                        s.u1_col.reverse();
                        s.v1_col.reverse();
                    }
                }
                if let Some(qs) = q {
                    for k in 0..nlev {
                        s.q1_col[k] = qs[in_r.start + k].to_f64();
                    }
                    if ctx.src_reversed {
                        s.q1_col.reverse();
                    }
                }

                if let ApacheTarget::PerColumn(targets) = ctx.target {
                    gather_validate_apache_targets_2d(
                        targets,
                        j * nout..(j + 1) * nout,
                        &mut s.pepr2f_buf,
                    )?;
                }
                let (run_escale, is_id, k_src_start) =
                    prepare_and_run_core_col(&ctx, s, j, thermo)?;

                let out_r = lj * nout..(lj + 1) * nout;
                for lev in 0..nout {
                    tc[out_r.start + lev] = T::from_f64(s.t2_col[lev]);
                }
                if let (Some(u_dst), Some(v_dst)) = (uc.as_deref_mut(), vc.as_deref_mut()) {
                    for lev in 0..nout {
                        u_dst[out_r.start + lev] = T::from_f64(s.u2_col[lev]);
                        v_dst[out_r.start + lev] = T::from_f64(s.v2_col[lev]);
                    }
                }
                if let Some(q_dst) = qc.as_deref_mut() {
                    for lev in 0..nout {
                        q_dst[out_r.start + lev] = T::from_f64(s.q2_col[lev]);
                    }
                }

                if has_tracers {
                    for (tr_idx, tr_in) in tracers.iter().enumerate() {
                        for k in 0..nlev {
                            s.tr1_col[k] = tr_in[in_r.start + k].to_f64();
                        }
                        if ctx.src_reversed {
                            s.tr1_col.reverse();
                        }
                        interpolate_tracer_col(&ctx, s, run_escale, is_id, k_src_start);
                        let dst = &mut trc[tr_idx][out_r.clone()];
                        for lev in 0..nout {
                            dst[lev] = T::from_f64(s.tr2_col[lev]);
                        }
                    }
                }
            }
            Ok(())
        };

        try_par_for_each_vec_with_scratch(
            tile_jobs,
            should_parallelize(work_items),
            make_scratch,
            |job, s| run_2d_tile(s, job),
        )?;

        return Ok(Apache927Result {
            temperature: t_out,
            u: if has_uv { Some(u_out) } else { None },
            v: if has_uv { Some(v_out) } else { None },
            q: if has_q { Some(q_out) } else { None },
            tracers: tracers_out,
        });
    }

    // -----------------------------------------------------------------------
    // Path B: Strided `(n_outer, nlev, n_inner)` (`n_inner > 1`)
    // -----------------------------------------------------------------------
    let strided_tile = fullpos_core::runtime_config::apache_strided_tile_cols();
    let make_scratch = || {
        ApacheScratch::new(
            nlev,
            nout,
            has_uv,
            has_q,
            tracers.len(),
            config.enable_lescale,
            true,
            per_col_targets,
            strided_tile,
            thermo,
        )
    };

    let t_tiles = split_strided_output_tiles(&mut t_out, n_outer, nout, n_inner, strided_tile);
    let ntiles = t_tiles.len();
    let mut u_tiles = if has_uv {
        split_strided_output_tiles(&mut u_out, n_outer, nout, n_inner, strided_tile)
    } else {
        Vec::new()
    };
    let mut v_tiles = if has_uv {
        split_strided_output_tiles(&mut v_out, n_outer, nout, n_inner, strided_tile)
    } else {
        Vec::new()
    };
    let mut q_tiles = if has_q {
        split_strided_output_tiles(&mut q_out, n_outer, nout, n_inner, strided_tile)
    } else {
        Vec::new()
    };
    let mut tr_tiles_by_tile: Vec<Vec<Vec<&mut [T]>>> = (0..ntiles)
        .map(|_| Vec::with_capacity(tracers.len()))
        .collect();
    for tr_vec in &mut tracers_out {
        for (tile_idx, (_, _, rows)) in
            split_strided_output_tiles(tr_vec, n_outer, nout, n_inner, strided_tile)
                .into_iter()
                .enumerate()
        {
            tr_tiles_by_tile[tile_idx].push(rows);
        }
    }

    type StridedTileJob<'a, U> = (
        usize,
        usize,
        Vec<&'a mut [U]>,
        Option<Vec<&'a mut [U]>>,
        Option<Vec<&'a mut [U]>>,
        Option<Vec<&'a mut [U]>>,
        Vec<Vec<&'a mut [U]>>,
    );

    let mut tile_jobs: Vec<StridedTileJob<'_, T>> = Vec::with_capacity(ntiles);
    for (tile_idx, (o, col_start, t_rows)) in t_tiles.into_iter().enumerate() {
        let u_rows = if has_uv {
            Some(std::mem::take(&mut u_tiles[tile_idx].2))
        } else {
            None
        };
        let v_rows = if has_uv {
            Some(std::mem::take(&mut v_tiles[tile_idx].2))
        } else {
            None
        };
        let q_rows = if has_q {
            Some(std::mem::take(&mut q_tiles[tile_idx].2))
        } else {
            None
        };
        let tr_rows = std::mem::take(&mut tr_tiles_by_tile[tile_idx]);
        tile_jobs.push((o, col_start, t_rows, u_rows, v_rows, q_rows, tr_rows));
    }

    let run_strided_tile = |s: &mut ApacheScratch, job: StridedTileJob<'_, T>| -> Result<()> {
        let (o, col_start, mut t_rows, mut u_rows, mut v_rows, mut q_rows, mut tr_rows) = job;
        let tile_cols = t_rows[0].len();
        let in_base = o * nlev * n_inner + col_start;

        // Stride-1 cache-coalesced gather across tile_cols
        gather_strided_tile(
            t,
            &mut s.tile_t,
            in_base,
            nlev,
            n_inner,
            tile_cols,
            src_reversed,
        );
        if let (Some(us), Some(vs)) = (u, v) {
            gather_strided_tile(
                us,
                &mut s.tile_u,
                in_base,
                nlev,
                n_inner,
                tile_cols,
                src_reversed,
            );
            gather_strided_tile(
                vs,
                &mut s.tile_v,
                in_base,
                nlev,
                n_inner,
                tile_cols,
                src_reversed,
            );
        }
        if let Some(qs) = q {
            gather_strided_tile(
                qs,
                &mut s.tile_q,
                in_base,
                nlev,
                n_inner,
                tile_cols,
                src_reversed,
            );
        }
        if let ApacheTarget::PerColumn(targets) = ctx.target {
            gather_validate_apache_targets_strided(
                targets,
                o * nout * n_inner + col_start,
                nout,
                n_inner,
                tile_cols,
                &mut s.tile_tgt,
            )?;
        }

        if has_tracers {
            for (tr_idx, tr_in) in tracers.iter().enumerate() {
                let tr_tile_base = tr_idx * strided_tile * nlev;
                gather_strided_tile(
                    tr_in,
                    &mut s.tile_tr_in[tr_tile_base..tr_tile_base + tile_cols * nlev],
                    in_base,
                    nlev,
                    n_inner,
                    tile_cols,
                    src_reversed,
                );
            }
        }

        run_apache_strided_solve_tile(
            &ctx,
            s,
            thermo,
            o,
            col_start,
            tile_cols,
            n_inner,
            has_uv,
            has_q,
            has_tracers,
            tracers.len(),
            strided_tile,
            per_col_targets,
        )?;

        if has_tracers {
            for (tr_idx, tr_r) in tr_rows.iter_mut().enumerate() {
                let tr_tile_base = tr_idx * strided_tile * nout;
                scatter_strided_tile(
                    &s.tile_out_tr[tr_tile_base..tr_tile_base + tile_cols * nout],
                    tr_r,
                    tile_cols,
                    nout,
                );
            }
        }

        // Stride-1 cache-coalesced scatter directly into C-contiguous (n_outer, nout, n_inner)
        scatter_strided_tile(&s.tile_out_t, &mut t_rows, tile_cols, nout);
        if let (Some(u_r), Some(v_r)) = (u_rows.as_deref_mut(), v_rows.as_deref_mut()) {
            scatter_strided_tile(&s.tile_out_u, u_r, tile_cols, nout);
            scatter_strided_tile(&s.tile_out_v, v_r, tile_cols, nout);
        }
        if let Some(q_r) = q_rows.as_deref_mut() {
            scatter_strided_tile(&s.tile_out_q, q_r, tile_cols, nout);
        }
        Ok(())
    };

    try_par_for_each_vec_with_scratch(
        tile_jobs,
        should_parallelize(work_items),
        make_scratch,
        |job, s| run_strided_tile(s, job),
    )?;

    Ok(Apache927Result {
        temperature: t_out,
        u: if has_uv { Some(u_out) } else { None },
        v: if has_uv { Some(v_out) } else { None },
        q: if has_q { Some(q_out) } else { None },
        tracers: tracers_out,
    })
}

/// Convenience 2D `(ncol, nlev)` wrapper around [`apache_remap_927_strided`] (`n_outer = 1`, `n_inner = ncol`).
///
/// Preserves top-down level order (`k = 0` TOA -> `nlev - 1` surface) and supports `Constant`,
/// `PerColumn`, or zero-3D `Hybrid` target specifications without copying 3D arrays.
#[allow(clippy::too_many_arguments, private_bounds)]
pub fn apache_remap_927<T: ZeroAllocFloat>(
    ncol: usize,
    nlev: usize,
    nout: usize,
    t: &[T],
    u: Option<&[T]>,
    v: Option<&[T]>,
    q: Option<&[T]>,
    tracers: &[&[T]],
    ak: &[f64],
    bk: &[f64],
    ps: &[f64],
    target: ApacheTarget<'_>,
    target_ps: Option<&[f64]>,
    source_orography: Option<&[f64]>,
    target_orography: Option<&[f64]>,
    pts1: Option<&[f64]>,
    pts2: Option<&[f64]>,
    config: ApacheConfig,
) -> Result<Apache927Result<T>> {
    apache_remap_927_strided(
        ncol,
        nlev,
        1,
        nout,
        t,
        u,
        v,
        q,
        tracers,
        ak,
        bk,
        ps,
        target,
        target_ps,
        source_orography,
        target_orography,
        pts1,
        pts2,
        config,
    )
}

/// Custom-constants variant of [`apache_remap_927`] using caller-supplied [`ThermodynamicConstants`].
#[allow(clippy::too_many_arguments, private_bounds)]
pub fn apache_remap_927_with_constants<T: ZeroAllocFloat>(
    ncol: usize,
    nlev: usize,
    nout: usize,
    t: &[T],
    u: Option<&[T]>,
    v: Option<&[T]>,
    q: Option<&[T]>,
    tracers: &[&[T]],
    ak: &[f64],
    bk: &[f64],
    ps: &[f64],
    target: ApacheTarget<'_>,
    target_ps: Option<&[f64]>,
    source_orography: Option<&[f64]>,
    target_orography: Option<&[f64]>,
    pts1: Option<&[f64]>,
    pts2: Option<&[f64]>,
    config: ApacheConfig,
    constants: &ThermodynamicConstants,
) -> Result<Apache927Result<T>> {
    apache_remap_927_strided_with_constants(
        ncol,
        nlev,
        1,
        nout,
        t,
        u,
        v,
        q,
        tracers,
        ak,
        bk,
        ps,
        target,
        target_ps,
        source_orography,
        target_orography,
        pts1,
        pts2,
        config,
        constants,
    )
}

/// Execute coupled OpenIFS CY49R1 `APACHE` vertical interpolation of `(T, U, V, Q)` onto
/// per-column target pressures with optional `target_ps` and `enable_lescale`.
///
/// Matches `extern/fullpos/upstream/arpifs/pp_obs/apache.F90` (`LDNEIGE=F, LDPDEP=F,
/// LDWHALF=F, LDWFULL=F, LDOBS=F, LDSPCH=T, PDPBLC=0, PORO1=PORO2=0`,
/// `LESCALE_T = LESCALE_Q = LESCALE_U = enable_lescale`) and preserves exact bit-for-bit
/// parity when `PORO1 == PORO2 == None`.
#[allow(clippy::too_many_arguments, private_bounds)]
pub fn apache<T: ZeroAllocFloat>(
    ncol: usize,
    nlev: usize,
    nout: usize,
    t: &[T],
    u: &[T],
    v: &[T],
    q: &[T],
    ak: &[f64],
    bk: &[f64],
    ps: &[f64],
    targets: &[f64],
    target_ps: Option<&[f64]>,
    enable_lescale: bool,
) -> Result<ApacheResult<T>> {
    apache_with_constants(
        ncol,
        nlev,
        nout,
        t,
        u,
        v,
        q,
        ak,
        bk,
        ps,
        targets,
        target_ps,
        enable_lescale,
        &ThermodynamicConstants::default(),
    )
}

/// Coupled OpenIFS CY49R1 `APACHE` vertical interpolation (`(T, U, V, Q)`) with [`ThermodynamicConstants`].
///
/// Delegates to [`apache_remap_927_with_constants`] (`pdpblc = 0.0`, `use_ctstar = false`).
#[allow(clippy::too_many_arguments, private_bounds)]
pub fn apache_with_constants<T: ZeroAllocFloat>(
    ncol: usize,
    nlev: usize,
    nout: usize,
    t: &[T],
    u: &[T],
    v: &[T],
    q: &[T],
    ak: &[f64],
    bk: &[f64],
    ps: &[f64],
    targets: &[f64],
    target_ps: Option<&[f64]>,
    enable_lescale: bool,
    constants: &ThermodynamicConstants,
) -> Result<ApacheResult<T>> {
    let res = apache_remap_927_with_constants(
        ncol,
        nlev,
        nout,
        t,
        Some(u),
        Some(v),
        Some(q),
        &[],
        ak,
        bk,
        ps,
        ApacheTarget::PerColumn(FloatSliceIn::F64(targets)),
        target_ps,
        None,
        None,
        None,
        None,
        ApacheConfig {
            enable_lescale,
            pdpblc: 0.0,
            use_ctstar: false,
        },
        constants,
    )?;
    Ok(ApacheResult {
        temperature: res.temperature,
        u: res.u.unwrap_or_default(),
        v: res.v.unwrap_or_default(),
        q: res.q.unwrap_or_default(),
    })
}

/// Convenience alias matching `_vertical_native.apache_pressure_interpolate`.
#[allow(clippy::too_many_arguments, private_bounds)]
pub fn apache_pressure_interpolate<T: ZeroAllocFloat>(
    ncol: usize,
    nlev: usize,
    nout: usize,
    t: &[T],
    u: &[T],
    v: &[T],
    q: &[T],
    ak: &[f64],
    bk: &[f64],
    ps: &[f64],
    targets: &[f64],
    target_ps: Option<&[f64]>,
    enable_lescale: bool,
) -> Result<ApacheResult<T>> {
    apache(
        ncol,
        nlev,
        nout,
        t,
        u,
        v,
        q,
        ak,
        bk,
        ps,
        targets,
        target_ps,
        enable_lescale,
    )
}

/// Convenience alias matching `_vertical_native.apache_pressure_interpolate` with custom
/// [`ThermodynamicConstants`].
#[allow(clippy::too_many_arguments, private_bounds)]
pub fn apache_pressure_interpolate_with_constants<T: ZeroAllocFloat>(
    ncol: usize,
    nlev: usize,
    nout: usize,
    t: &[T],
    u: &[T],
    v: &[T],
    q: &[T],
    ak: &[f64],
    bk: &[f64],
    ps: &[f64],
    targets: &[f64],
    target_ps: Option<&[f64]>,
    enable_lescale: bool,
    constants: &ThermodynamicConstants,
) -> Result<ApacheResult<T>> {
    apache_with_constants(
        ncol,
        nlev,
        nout,
        t,
        u,
        v,
        q,
        ak,
        bk,
        ps,
        targets,
        target_ps,
        enable_lescale,
        constants,
    )
}

/// Coupled OpenIFS CY49R1 `APACHE` vertical interpolation (`(T, U, V, Q)`) accepting
/// `f32`/`f64` per-column target pressures via [`FloatSliceRef`] without full-grid copies.
#[doc(hidden)]
#[allow(clippy::too_many_arguments, private_bounds)]
pub fn apache_pressure_interpolate_slices<T: ZeroAllocFloat>(
    ncol: usize,
    nlev: usize,
    nout: usize,
    t: &[T],
    u: &[T],
    v: &[T],
    q: &[T],
    ak: &[f64],
    bk: &[f64],
    ps: &[f64],
    targets: FloatSliceRef<'_>,
    target_ps: Option<&[f64]>,
    enable_lescale: bool,
    constants: Option<&ThermodynamicConstants>,
) -> Result<ApacheResult<T>> {
    let default_tc = ThermodynamicConstants::default();
    let tc = constants.unwrap_or(&default_tc);
    let res = apache_remap_927_with_constants(
        ncol,
        nlev,
        nout,
        t,
        Some(u),
        Some(v),
        Some(q),
        &[],
        ak,
        bk,
        ps,
        ApacheTarget::PerColumn(targets),
        target_ps,
        None,
        None,
        None,
        None,
        ApacheConfig {
            enable_lescale,
            pdpblc: 0.0,
            use_ctstar: false,
        },
        tc,
    )?;
    Ok(ApacheResult {
        temperature: res.temperature,
        u: res.u.unwrap_or_default(),
        v: res.v.unwrap_or_default(),
        q: res.q.unwrap_or_default(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_hybrid_ab(nlev: usize, reversed: bool) -> (Vec<f64>, Vec<f64>) {
        let mut ak = Vec::with_capacity(nlev + 1);
        let mut bk = Vec::with_capacity(nlev + 1);
        for k in 0..=nlev {
            let s = (k as f64) / (nlev as f64);
            ak.push(20_000.0 * s * (1.0 - s));
            bk.push(s * s);
        }
        if reversed {
            ak.reverse();
            bk.reverse();
        }
        (ak, bk)
    }

    fn invalid_hybrid_cases(nlev: usize, reversed: bool) -> Vec<(Vec<f64>, Vec<f64>)> {
        let (ak_base, bk_base) = sample_hybrid_ab(nlev, reversed);
        let top_idx = if reversed { nlev } else { 0 };

        let mut ak_neg = ak_base.clone();
        ak_neg[top_idx] = -100.0;

        let mut ak_nonmono = ak_base.clone();
        ak_nonmono[2] = 60_000.0;
        ak_nonmono[3] = 5_000.0;

        let mut ak_nan = ak_base.clone();
        ak_nan[1] = f64::NAN;

        let mut bk_inf = bk_base.clone();
        bk_inf[1] = f64::INFINITY;

        vec![
            (ak_neg, bk_base.clone()),
            (ak_nonmono, bk_base.clone()),
            (ak_nan, bk_base.clone()),
            (ak_base, bk_inf),
        ]
    }

    #[test]
    fn fpps_terrain_ps_validates_hybrid_ab_and_masks_invalid_ps() {
        let nlev = 6usize;
        let ps_mixed = [
            101_325.0,
            f64::NAN,
            0.0,
            -500.0,
            f64::INFINITY,
            f64::NEG_INFINITY,
        ];
        let ncol = ps_mixed.len();
        let oro1 = [0.0, 1000.0, 2000.0, 0.0, 500.0, 1500.0];
        let oro2_diff = [5000.0, 2000.0, 1000.0, 3000.0, 1500.0, 500.0];

        for reversed in [false, true] {
            let (ak, bk) = sample_hybrid_ab(nlev, reversed);

            let mut t_2d = vec![0.0_f64; ncol * nlev];
            let mut q_2d = vec![0.0_f64; ncol * nlev];
            for j in 0..ncol {
                for k in 0..nlev {
                    let frac = if reversed {
                        ((nlev - 1 - k) as f64 + 0.5) / (nlev as f64)
                    } else {
                        (k as f64 + 0.5) / (nlev as f64)
                    };
                    t_2d[j * nlev + k] = 215.0 + 75.0 * frac + (j as f64) * 0.25;
                    q_2d[j * nlev + k] = 0.01 * frac * frac;
                }
            }

            // Strided `(n_outer=2, nlev, n_inner=3)` layout matching the same 6 columns
            let (n_outer, n_inner) = (2usize, 3usize);
            let mut t_strided = vec![0.0_f64; ncol * nlev];
            let mut q_strided = vec![0.0_f64; ncol * nlev];
            for o in 0..n_outer {
                for k in 0..nlev {
                    for i in 0..n_inner {
                        let j = o * n_inner + i;
                        t_strided[(o * nlev + k) * n_inner + i] = t_2d[j * nlev + k];
                        q_strided[(o * nlev + k) * n_inner + i] = q_2d[j * nlev + k];
                    }
                }
            }

            // Invalid (ak, bk) must fail even on ncol == 0
            for (bad_ak, bad_bk) in invalid_hybrid_cases(nlev, reversed) {
                assert!(fpps_terrain_ps_strided(
                    &t_2d,
                    Some(&q_2d),
                    ncol,
                    nlev,
                    1,
                    &bad_ak,
                    &bad_bk,
                    &ps_mixed,
                    &oro1,
                    &oro2_diff,
                )
                .is_err());
                assert!(fpps_terrain_ps_strided(
                    &[] as &[f64],
                    None,
                    0,
                    nlev,
                    1,
                    &bad_ak,
                    &bad_bk,
                    &[],
                    &[],
                    &[],
                )
                .is_err());
            }

            // Reference clean col 0
            let ref_diff = fpps_terrain_ps_strided(
                &t_2d[..nlev],
                Some(&q_2d[..nlev]),
                1,
                nlev,
                1,
                &ak,
                &bk,
                &ps_mixed[..1],
                &oro1[..1],
                &oro2_diff[..1],
            )
            .expect("clean fpps");

            for oro2 in [&oro2_diff[..], &oro1[..]] {
                let out_2d = fpps_terrain_ps_strided(
                    &t_2d,
                    Some(&q_2d),
                    ncol,
                    nlev,
                    1,
                    &ak,
                    &bk,
                    &ps_mixed,
                    &oro1,
                    oro2,
                )
                .expect("masked 2d fpps");
                let out_strided = fpps_terrain_ps_strided(
                    &t_strided,
                    Some(&q_strided),
                    n_outer,
                    nlev,
                    n_inner,
                    &ak,
                    &bk,
                    &ps_mixed,
                    &oro1,
                    oro2,
                )
                .expect("masked strided fpps");

                let expected0 = if oro2[0] == oro1[0] {
                    ps_mixed[0]
                } else {
                    ref_diff[0]
                };
                assert!((out_2d[0] - expected0).abs() <= 1e-12);
                assert!((out_strided[0] - expected0).abs() <= 1e-12);
                for j in 1..ncol {
                    assert!(out_2d[j].is_nan(), "expected NaN at 2d col {j}");
                    assert!(out_strided[j].is_nan(), "expected NaN at strided col {j}");
                }
            }

            // All-masked ps returns all-NaN without error
            let ps_all_bad = [f64::NAN, 0.0, -10.0, f64::INFINITY, f64::NEG_INFINITY, -1.0];
            let out_all_bad = fpps_terrain_ps_strided(
                &t_2d,
                Some(&q_2d),
                ncol,
                nlev,
                1,
                &ak,
                &bk,
                &ps_all_bad,
                &oro1,
                &oro2_diff,
            )
            .expect("all-masked fpps");
            assert!(out_all_bad.iter().all(|v| v.is_nan()));
        }
    }

    #[test]
    fn fpps_terrain_ps_propagates_nan_columns_and_rejects_finite_failures() {
        let nlev = 6usize;
        let ncol = 6usize;
        let ps = [101_325.0_f64; 6];
        let oro1_up = [1000.0_f64; 6];
        let oro2_up = [2000.0, 2000.0, 2000.0, 2000.0, 2000.0, 1000.0];
        let oro1_dn = [2000.0, 1000.0005, 2000.0, 2000.0, 2000.0, 1000.0];
        let oro2_dn = [1000.0, 1000.0, 1000.0, 1000.0, 1000.0, 1000.0];

        for reversed in [false, true] {
            let (ak, bk) = sample_hybrid_ab(nlev, reversed);
            let bot_idx = if reversed { 0 } else { nlev - 1 };

            let mut t_2d = vec![0.0_f64; ncol * nlev];
            let mut q_2d = vec![0.0_f64; ncol * nlev];
            for j in 0..ncol {
                for k in 0..nlev {
                    let frac = if reversed {
                        ((nlev - 1 - k) as f64 + 0.5) / (nlev as f64)
                    } else {
                        (k as f64 + 0.5) / (nlev as f64)
                    };
                    t_2d[j * nlev + k] = 215.0 + 75.0 * frac + (j as f64) * 0.25;
                    q_2d[j * nlev + k] = 0.01 * frac * frac;
                }
            }
            // Col 1: all-NaN T; Col 2: bottom-level NaN T; Col 3: bottom-level NaN q;
            // Col 4: NaN ps (valid T/q); Col 5: valid T/q with oro1 == oro2.
            for k in 0..nlev {
                t_2d[1 * nlev + k] = f64::NAN;
            }
            t_2d[2 * nlev + bot_idx] = f64::NAN;
            q_2d[3 * nlev + bot_idx] = f64::NAN;
            let mut ps_mix = ps;
            ps_mix[4] = f64::NAN;

            let (n_outer, n_inner) = (2usize, 3usize);
            let mut t_strided = vec![0.0_f64; ncol * nlev];
            let mut q_strided = vec![0.0_f64; ncol * nlev];
            for o in 0..n_outer {
                for k in 0..nlev {
                    for i in 0..n_inner {
                        let j = o * n_inner + i;
                        t_strided[(o * nlev + k) * n_inner + i] = t_2d[j * nlev + k];
                        q_strided[(o * nlev + k) * n_inner + i] = q_2d[j * nlev + k];
                    }
                }
            }

            for (upward, oro1, oro2) in [(true, &oro1_up, &oro2_up), (false, &oro1_dn, &oro2_dn)] {
                let ref0 = fpps_terrain_ps_strided(
                    &t_2d[..nlev],
                    Some(&q_2d[..nlev]),
                    1,
                    nlev,
                    1,
                    &ak,
                    &bk,
                    &ps_mix[..1],
                    &oro1[..1],
                    &oro2[..1],
                )
                .expect("clean col 0");

                let out_2d = fpps_terrain_ps_strided(
                    &t_2d,
                    Some(&q_2d),
                    ncol,
                    nlev,
                    1,
                    &ak,
                    &bk,
                    &ps_mix,
                    oro1,
                    oro2,
                )
                .expect("2d masked T/q should propagate NaN");
                let out_strided = fpps_terrain_ps_strided(
                    &t_strided,
                    Some(&q_strided),
                    n_outer,
                    nlev,
                    n_inner,
                    &ak,
                    &bk,
                    &ps_mix,
                    oro1,
                    oro2,
                )
                .expect("strided masked T/q should propagate NaN");

                assert!((out_2d[0] - ref0[0]).abs() <= 1e-12);
                assert!((out_strided[0] - ref0[0]).abs() <= 1e-12);
                assert!(out_2d[1].is_nan() && out_strided[1].is_nan());
                assert!(out_2d[2].is_nan() && out_strided[2].is_nan());
                if upward {
                    assert!(out_2d[3].is_nan() && out_strided[3].is_nan());
                } else {
                    assert!(out_2d[3].is_finite() && out_2d[3] > 0.0);
                    assert!((out_strided[3] - out_2d[3]).abs() <= 1e-12);
                }
                assert!(out_2d[4].is_nan() && out_strided[4].is_nan());
                assert_eq!(out_2d[5], ps_mix[5]);
                assert_eq!(out_strided[5], ps_mix[5]);
            }

            // Invalid finite temperature (0.0 K column) must still return NumericalError.
            let t_zero = vec![0.0_f64; nlev];
            let err = fpps_terrain_ps_strided(
                &t_zero,
                Some(&q_2d[..nlev]),
                1,
                nlev,
                1,
                &ak,
                &bk,
                &ps[..1],
                &oro1_up[..1],
                &oro2_up[..1],
            )
            .expect_err("zero finite temperature must raise NumericalError");
            assert!(matches!(err, FullposError::NumericalError(_)));

            // Non-NaN infinity input producing non-finite output must still raise NumericalError.
            let mut t_inf = t_2d[..nlev].to_vec();
            t_inf[bot_idx] = f64::NEG_INFINITY;
            let err_inf = fpps_terrain_ps_strided(
                &t_inf,
                Some(&q_2d[..nlev]),
                1,
                nlev,
                1,
                &ak,
                &bk,
                &ps[..1],
                &oro1_dn[..1],
                &oro2_dn[..1],
            )
            .expect_err("non-NaN infinite temperature must raise NumericalError");
            assert!(matches!(err_inf, FullposError::NumericalError(_)));

            // Downward extrapolation (`o1 > o2`) with `t_bot = +-inf` must still raise
            // `NumericalError` even when unused upper `t` levels or `q` contain `NaN`.
            let top_idx = if reversed { nlev - 1 } else { 0 };
            for bad_t in [f64::INFINITY, f64::NEG_INFINITY] {
                let mut t_inf_top_nan = t_2d[..nlev].to_vec();
                t_inf_top_nan[top_idx] = f64::NAN;
                t_inf_top_nan[bot_idx] = bad_t;
                let err_top = fpps_terrain_ps_strided(
                    &t_inf_top_nan,
                    Some(&q_2d[..nlev]),
                    1,
                    nlev,
                    1,
                    &ak,
                    &bk,
                    &ps[..1],
                    &oro1_dn[..1],
                    &oro2_dn[..1],
                )
                .expect_err(
                    "downward infinite t_bot alongside upper NaN must raise NumericalError",
                );
                assert!(matches!(err_top, FullposError::NumericalError(_)));

                let mut t_inf_q_nan = t_2d[..nlev].to_vec();
                t_inf_q_nan[bot_idx] = bad_t;
                let mut q_bot_nan = q_2d[..nlev].to_vec();
                q_bot_nan[bot_idx] = f64::NAN;
                let err_q = fpps_terrain_ps_strided(
                    &t_inf_q_nan,
                    Some(&q_bot_nan),
                    1,
                    nlev,
                    1,
                    &ak,
                    &bk,
                    &ps[..1],
                    &oro1_dn[..1],
                    &oro2_dn[..1],
                )
                .expect_err("downward infinite t_bot alongside NaN q must raise NumericalError");
                assert!(matches!(err_q, FullposError::NumericalError(_)));
            }
        }
    }

    #[test]
    fn apache_remap_927_validates_hybrid_ab_and_masks_invalid_ps() {
        let nlev = 6usize;
        let ps_mixed = [
            101_325.0,
            f64::NAN,
            0.0,
            -500.0,
            f64::INFINITY,
            f64::NEG_INFINITY,
        ];
        let ps2_mixed = [96_500.0, f64::NAN, 96_000.0, 96_000.0, 96_000.0, 96_000.0];
        let ncol = ps_mixed.len();
        let levels = [30_000.0, 60_000.0, 90_000.0];

        for reversed in [false, true] {
            let (ak, bk) = sample_hybrid_ab(nlev, reversed);
            let mut t = vec![0.0_f64; ncol * nlev];
            let mut u = vec![0.0_f64; ncol * nlev];
            let mut v = vec![0.0_f64; ncol * nlev];
            let mut q = vec![0.0_f64; ncol * nlev];
            let mut tr = vec![0.0_f64; ncol * nlev];
            for j in 0..ncol {
                for k in 0..nlev {
                    let frac = if reversed {
                        ((nlev - 1 - k) as f64 + 0.5) / (nlev as f64)
                    } else {
                        (k as f64 + 0.5) / (nlev as f64)
                    };
                    let idx = j * nlev + k;
                    t[idx] = 215.0 + 75.0 * frac + (j as f64) * 0.2;
                    u[idx] = 15.0 - 5.0 * frac;
                    v[idx] = -2.0 + 4.0 * frac;
                    q[idx] = 0.01 * frac * frac;
                    tr[idx] = 100.0 * frac;
                }
            }

            // Invalid source (ak, bk) rejected for Constant and Hybrid targets (including ncol == 0)
            for (bad_ak, bad_bk) in invalid_hybrid_cases(nlev, reversed) {
                assert!(apache_remap_927(
                    ncol,
                    nlev,
                    levels.len(),
                    &t,
                    Some(&u),
                    Some(&v),
                    Some(&q),
                    &[&tr],
                    &bad_ak,
                    &bad_bk,
                    &ps_mixed,
                    ApacheTarget::Constant(&levels),
                    None,
                    None,
                    None,
                    None,
                    None,
                    ApacheConfig::default(),
                )
                .is_err());

                assert!(apache_remap_927(
                    ncol,
                    nlev,
                    nlev,
                    &t,
                    Some(&u),
                    Some(&v),
                    Some(&q),
                    &[&tr],
                    &ak,
                    &bk,
                    &ps_mixed,
                    ApacheTarget::Hybrid {
                        ak: &bad_ak,
                        bk: &bad_bk,
                    },
                    None,
                    None,
                    None,
                    None,
                    None,
                    ApacheConfig::default(),
                )
                .is_err());

                assert!(apache_remap_927(
                    0,
                    nlev,
                    levels.len(),
                    &[] as &[f64],
                    None,
                    None,
                    None,
                    &[],
                    &bad_ak,
                    &bad_bk,
                    &[],
                    ApacheTarget::Constant(&levels),
                    None,
                    None,
                    None,
                    None,
                    None,
                    ApacheConfig::default(),
                )
                .is_err());
            }

            // Constant pressure target with mixed invalid ps + LESCALE + tracers
            let cfg_ls = ApacheConfig {
                enable_lescale: true,
                pdpblc: 10_000.0,
                use_ctstar: false,
            };
            let ref_col0 = apache_remap_927(
                1,
                nlev,
                levels.len(),
                &t[..nlev],
                Some(&u[..nlev]),
                Some(&v[..nlev]),
                Some(&q[..nlev]),
                &[&tr[..nlev]],
                &ak,
                &bk,
                &ps_mixed[..1],
                ApacheTarget::Constant(&levels),
                Some(&ps2_mixed[..1]),
                None,
                None,
                None,
                None,
                cfg_ls,
            )
            .expect("clean col0 apache");
            let out_const = apache_remap_927(
                ncol,
                nlev,
                levels.len(),
                &t,
                Some(&u),
                Some(&v),
                Some(&q),
                &[&tr],
                &ak,
                &bk,
                &ps_mixed,
                ApacheTarget::Constant(&levels),
                Some(&ps2_mixed),
                None,
                None,
                None,
                None,
                cfg_ls,
            )
            .expect("masked apache const");

            for lev in 0..levels.len() {
                assert!((out_const.temperature[lev] - ref_col0.temperature[lev]).abs() <= 1e-12);
                assert!(
                    (out_const.u.as_ref().expect("u")[lev] - ref_col0.u.as_ref().expect("u")[lev])
                        .abs()
                        <= 1e-12
                );
                assert!(
                    (out_const.v.as_ref().expect("v")[lev] - ref_col0.v.as_ref().expect("v")[lev])
                        .abs()
                        <= 1e-12
                );
                assert!(
                    (out_const.q.as_ref().expect("q")[lev] - ref_col0.q.as_ref().expect("q")[lev])
                        .abs()
                        <= 1e-12
                );
                assert!((out_const.tracers[0][lev] - ref_col0.tracers[0][lev]).abs() <= 1e-12);
            }
            for j in 1..ncol {
                for lev in 0..levels.len() {
                    let idx = j * levels.len() + lev;
                    assert!(out_const.temperature[idx].is_nan());
                    assert!(out_const.u.as_ref().expect("u")[idx].is_nan());
                    assert!(out_const.v.as_ref().expect("v")[idx].is_nan());
                    assert!(out_const.q.as_ref().expect("q")[idx].is_nan());
                    assert!(out_const.tracers[0][idx].is_nan());
                }
            }

            // Identity hybrid target masks invalid ps across core and tracers
            let out_id = apache_remap_927(
                ncol,
                nlev,
                nlev,
                &t,
                Some(&u),
                Some(&v),
                Some(&q),
                &[&tr],
                &ak,
                &bk,
                &ps_mixed,
                ApacheTarget::Hybrid { ak: &ak, bk: &bk },
                None,
                None,
                None,
                None,
                None,
                ApacheConfig::default(),
            )
            .expect("masked identity hybrid apache");
            for k in 0..nlev {
                assert_eq!(out_id.temperature[k], t[k]);
                assert_eq!(out_id.u.as_ref().expect("u")[k], u[k]);
                assert_eq!(out_id.v.as_ref().expect("v")[k], v[k]);
                assert_eq!(out_id.q.as_ref().expect("q")[k], q[k]);
                assert_eq!(out_id.tracers[0][k], tr[k]);
            }
            for j in 1..ncol {
                for k in 0..nlev {
                    let idx = j * nlev + k;
                    assert!(out_id.temperature[idx].is_nan());
                    assert!(out_id.u.as_ref().expect("u")[idx].is_nan());
                    assert!(out_id.v.as_ref().expect("v")[idx].is_nan());
                    assert!(out_id.q.as_ref().expect("q")[idx].is_nan());
                    assert!(out_id.tracers[0][idx].is_nan());
                }
            }

            // Strided 3D `(n_outer=2, nlev, n_inner=3)` matches 2D masked output bit-for-bit
            let (n_outer, n_inner) = (2usize, 3usize);
            let to_strided = |src: &[f64]| -> Vec<f64> {
                let mut dst = vec![0.0_f64; ncol * nlev];
                for o in 0..n_outer {
                    for k in 0..nlev {
                        for i in 0..n_inner {
                            dst[(o * nlev + k) * n_inner + i] = src[(o * n_inner + i) * nlev + k];
                        }
                    }
                }
                dst
            };
            let t_s = to_strided(&t);
            let u_s = to_strided(&u);
            let v_s = to_strided(&v);
            let q_s = to_strided(&q);
            let tr_s = to_strided(&tr);
            let out_s = apache_remap_927_strided(
                n_outer,
                nlev,
                n_inner,
                levels.len(),
                &t_s,
                Some(&u_s),
                Some(&v_s),
                Some(&q_s),
                &[&tr_s],
                &ak,
                &bk,
                &ps_mixed,
                ApacheTarget::Constant(&levels),
                Some(&ps2_mixed),
                None,
                None,
                None,
                None,
                cfg_ls,
            )
            .expect("strided masked apache");
            for o in 0..n_outer {
                for lev in 0..levels.len() {
                    for i in 0..n_inner {
                        let j = o * n_inner + i;
                        let s_idx = (o * levels.len() + lev) * n_inner + i;
                        let c_idx = j * levels.len() + lev;
                        if j == 0 {
                            assert!(
                                (out_s.temperature[s_idx] - out_const.temperature[c_idx]).abs()
                                    <= 1e-12
                            );
                            assert!(
                                (out_s.tracers[0][s_idx] - out_const.tracers[0][c_idx]).abs()
                                    <= 1e-12
                            );
                        } else {
                            assert!(out_s.temperature[s_idx].is_nan());
                            assert!(out_s.u.as_ref().expect("u")[s_idx].is_nan());
                            assert!(out_s.v.as_ref().expect("v")[s_idx].is_nan());
                            assert!(out_s.q.as_ref().expect("q")[s_idx].is_nan());
                            assert!(out_s.tracers[0][s_idx].is_nan());
                        }
                    }
                }
            }
        }
    }
}
