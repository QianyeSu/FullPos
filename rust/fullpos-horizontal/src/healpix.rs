//! High-speed, low-memory HEALPix horizontal interpolation (`H<N>` / `HN<N>`).
//!
//! Supports `bilinear` and `nearest` interpolation between HEALPix (`Ring` and `Nested`)
//! and any Gaussian (`F`/`O`/`N`), regular lat-lon (`LL`), regional projection, or
//! target HEALPix grid:
//! - Exploits compact separable `(n_tlat, n_tlon)` ring tables for BOTH `Ring` and `Nested`
//!   HEALPix sources targeting 2D meshes (~19–22x smaller plan RAM than flat per-point stencils
//!   while staying `0.0` bit-exact with `HealpixGridSpec::ring_bilinear_weights`). For `Nested`
//!   sources, a compact `u32` `ring_to_nest` LUT gathers each unique source ring once into a
//!   2-slot L1-resident per-worker scratch cache reused across adjacent target rows and levels.
//! - Stores compact `u32` indices in bounded LRU caches (`MAX_CACHED_PLANS = 8`) cleared
//!   by [`crate::clear_caches`].
//! - Streams natively in `f32` and `f64` with Rayon parallelism across fields or tiles.

use std::collections::HashMap;
use std::sync::{Arc, OnceLock};

use fullpos_core::{
    healpix_reorder_batch, runtime_config, FullposError, FullposFloat, HealpixGridSpec,
    HealpixOrder, Result, PAR_WORK_THRESHOLD,
};
use rayon::prelude::*;

use crate::plan::{
    detect_separable_mesh, fingerprint_inputs, global_horizontal_cache, should_parallelize,
    validate_batch_and_mask, BoundedLruCache, CompactTargetKey, Fingerprint,
};
use crate::suhow::{InterpolationMethod, MonotonicMode, PolarMode, SourceRowGrid};

const TWO_PI: f64 = 2.0 * core::f64::consts::PI;
const SEPARABLE_STRIP_ROWS: usize = 16;

/// Horizontal interpolation method for HEALPix source/target grids.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum HealpixInterpMethod {
    /// 4-neighbor iso-latitude ring bilinear interpolation (`HealpixGridSpec::ring_bilinear_weights`).
    Bilinear,
    /// Exact nearest HEALPix pixel lookup (`HealpixGridSpec::ang2pix`).
    Nearest,
}

impl HealpixInterpMethod {
    /// Parse `"bilinear"` / `"linear"` or `"nearest"` / `"nn"` (case-insensitive).
    pub fn parse(name: &str) -> Result<Self> {
        match name.trim().to_ascii_lowercase().as_str() {
            "bilinear" | "linear" => Ok(Self::Bilinear),
            "nearest" | "nn" => Ok(Self::Nearest),
            other => Err(FullposError::InvalidArgument(format!(
                "unsupported HEALPix horizontal interpolation method {other:?}; expected 'bilinear' or 'nearest'"
            ))),
        }
    }

    #[inline]
    const fn tag(self) -> u64 {
        match self {
            Self::Bilinear => 0x4850_4249_4c49_4e01,
            Self::Nearest => 0x4850_4e45_4152_0002,
        }
    }
}

/// Deduplicated longitude table for one unique `(nlon, half_shifted)` HEALPix ring class.
#[derive(Debug, Clone)]
pub(crate) struct SepHpLonTable {
    pub(crate) col0: Vec<u32>,
    pub(crate) col1: Vec<u32>,
    pub(crate) frac: Vec<f64>,
}

/// Per-target-latitude descriptor for separable HEALPix ring bilinear interpolation.
#[derive(Debug, Clone, Copy)]
pub(crate) struct SepHpLatRow {
    pub(crate) off_n: usize,
    pub(crate) n_n: usize,
    pub(crate) tab_n: u32,
    pub(crate) off_s: usize,
    pub(crate) n_s: usize,
    pub(crate) tab_s: u32,
    pub(crate) w_n: f64,
    pub(crate) w_s: f64,
}

/// 2-slot L1-resident ring gather cache for `Nested`-ordered separable HEALPix bilinear interpolation.
/// Keeps at most 2 source rings (`<= 4*nside` elements each, e.g. `<= 8 KiB` on `HN128` `f64`) hot in L1
/// and reuses already-gathered rings across adjacent target rows `ty -> ty+1` and across batched levels.
struct NestedRingScratch<T> {
    offsets: [usize; 2],
    bufs: [Vec<T>; 2],
}

impl<T: FullposFloat> NestedRingScratch<T> {
    fn new(max_ring_nlon: usize) -> Self {
        Self {
            offsets: [usize::MAX; 2],
            bufs: [vec![T::ZERO; max_ring_nlon], vec![T::ZERO; max_ring_nlon]],
        }
    }

    #[inline]
    fn reset(&mut self) {
        self.offsets = [usize::MAX; 2];
    }

    #[inline]
    fn prepare_pair(
        &mut self,
        src: &[T],
        lut: &[u32],
        off_n: usize,
        n_n: usize,
        off_s: usize,
        n_s: usize,
    ) -> (usize, usize) {
        #[inline]
        fn gather_ring<T: FullposFloat>(
            buf: &mut [T],
            src: &[T],
            lut: &[u32],
            off: usize,
            n: usize,
        ) {
            let lut_slice = &lut[off..off + n];
            for (dst, &nest_idx) in buf[..n].iter_mut().zip(lut_slice.iter()) {
                *dst = src[nest_idx as usize];
            }
        }

        if off_n == off_s {
            if self.offsets[0] == off_n {
                return (0, 0);
            }
            if self.offsets[1] == off_n {
                return (1, 1);
            }
            gather_ring(&mut self.bufs[0], src, lut, off_n, n_n);
            self.offsets[0] = off_n;
            return (0, 0);
        }

        if self.offsets[0] == off_n && self.offsets[1] == off_s {
            return (0, 1);
        }
        if self.offsets[1] == off_n && self.offsets[0] == off_s {
            return (1, 0);
        }

        if self.offsets[0] == off_n {
            gather_ring(&mut self.bufs[1], src, lut, off_s, n_s);
            self.offsets[1] = off_s;
            return (0, 1);
        }
        if self.offsets[1] == off_n {
            gather_ring(&mut self.bufs[0], src, lut, off_s, n_s);
            self.offsets[0] = off_s;
            return (1, 0);
        }

        if self.offsets[0] == off_s {
            gather_ring(&mut self.bufs[1], src, lut, off_n, n_n);
            self.offsets[1] = off_n;
            return (1, 0);
        }
        if self.offsets[1] == off_s {
            gather_ring(&mut self.bufs[0], src, lut, off_n, n_n);
            self.offsets[0] = off_n;
            return (0, 1);
        }

        gather_ring(&mut self.bufs[0], src, lut, off_n, n_n);
        self.offsets[0] = off_n;
        gather_ring(&mut self.bufs[1], src, lut, off_s, n_s);
        self.offsets[1] = off_s;
        (0, 1)
    }
}

#[inline]
fn eval_sep_hp_row_from_slices<T: FullposFloat>(
    s_n: &[T],
    s_s: &[T],
    row: &SepHpLatRow,
    ring_tables: &[SepHpLonTable],
    n_tlon: usize,
    out_row: &mut [T],
) {
    let t_n = &ring_tables[row.tab_n as usize];
    let t_s = &ring_tables[row.tab_s as usize];
    let wn = row.w_n;
    let ws = row.w_s;
    let c0_n = &t_n.col0[..n_tlon];
    let c1_n = &t_n.col1[..n_tlon];
    let f_n = &t_n.frac[..n_tlon];
    let c0_s = &t_s.col0[..n_tlon];
    let c1_s = &t_s.col1[..n_tlon];
    let f_s = &t_s.frac[..n_tlon];
    for tx in 0..n_tlon {
        let fn_hi = f_n[tx];
        let fn_lo = 1.0 - fn_hi;
        let fs_hi = f_s[tx];
        let fs_lo = 1.0 - fs_hi;
        let sum = (wn * fn_lo) * s_n[c0_n[tx] as usize].to_f64()
            + (wn * fn_hi) * s_n[c1_n[tx] as usize].to_f64()
            + (ws * fs_lo) * s_s[c0_s[tx] as usize].to_f64()
            + (ws * fs_hi) * s_s[c1_s[tx] as usize].to_f64();
        out_row[tx] = T::from_f64(sum);
    }
}

#[inline]
fn apply_sep_nested_seq_with_scratch<T: FullposFloat>(
    rows: &[SepHpLatRow],
    ring_tables: &[SepHpLonTable],
    lut: &[u32],
    n_tlon: usize,
    src: &[T],
    out: &mut [T],
    scratch: &mut NestedRingScratch<T>,
) {
    scratch.reset();
    for (row, out_row) in rows.iter().zip(out.chunks_exact_mut(n_tlon)) {
        let (slot_n, slot_s) =
            scratch.prepare_pair(src, lut, row.off_n, row.n_n, row.off_s, row.n_s);
        let s_n = &scratch.bufs[slot_n][..row.n_n];
        let s_s = &scratch.bufs[slot_s][..row.n_s];
        eval_sep_hp_row_from_slices(s_n, s_s, row, ring_tables, n_tlon, out_row);
    }
}

#[derive(Debug, Clone)]
pub(crate) enum HealpixPlanKernel {
    /// Ultra-compact separable mesh backend for `Ring` and `Nested` HEALPix sources -> 2D `(n_tlat, n_tlon)` target.
    SeparableRingBilinear {
        n_tlon: usize,
        rows: Vec<SepHpLatRow>,
        ring_tables: Vec<SepHpLonTable>,
        /// Compact `u32` `ring -> nest` LUT for `Nested`-ordered sources (`None` for `Ring`).
        ring_to_nest_lut: Option<Vec<u32>>,
        /// Maximum source ring length referenced by `rows` (`<= 4 * nside`).
        max_ring_nlon: usize,
    },
    /// General compact unstructured 4-neighbor bilinear stencil (`ring_to_nest` baked in once).
    UnstructuredBilinear {
        indices: Vec<[u32; 4]>,
        weights: Vec<[f64; 4]>,
    },
    /// Compact 4-byte/target nearest-pixel stencil (`ring_to_nest` baked in once).
    Nearest { indices: Vec<u32> },
}

/// Reusable horizontal interpolation plan from a [`HealpixGridSpec`] source grid to arbitrary
/// target coordinates `(target_lats_rad, target_lons_rad)`.
#[derive(Debug, Clone)]
pub struct HealpixPlan {
    /// Source HEALPix grid geometry & ordering.
    pub source: HealpixGridSpec,
    /// Number of target points.
    pub n_targets: usize,
    /// Interpolation method (`Bilinear` or `Nearest`).
    pub method: HealpixInterpMethod,
    pub(crate) kernel: HealpixPlanKernel,
}

impl HealpixPlan {
    /// Estimate the heap and struct memory footprint of this HEALPix horizontal plan in bytes.
    pub fn estimated_bytes(&self) -> usize {
        use crate::plan::vec_bytes;
        let kernel_bytes = match &self.kernel {
            HealpixPlanKernel::SeparableRingBilinear {
                rows,
                ring_tables,
                ring_to_nest_lut,
                ..
            } => {
                let tables_inner: usize = ring_tables
                    .iter()
                    .map(|t| vec_bytes(&t.col0) + vec_bytes(&t.col1) + vec_bytes(&t.frac))
                    .sum();
                vec_bytes(rows)
                    + vec_bytes(ring_tables)
                    + tables_inner
                    + ring_to_nest_lut.as_ref().map_or(0, vec_bytes)
            }
            HealpixPlanKernel::UnstructuredBilinear { indices, weights } => {
                vec_bytes(indices) + vec_bytes(weights)
            }
            HealpixPlanKernel::Nearest { indices } => vec_bytes(indices),
        };
        core::mem::size_of::<Self>() + kernel_bytes
    }

    /// Build a reusable [`HealpixPlan`] from `source` to `(target_lats_rad, target_lons_rad)` \[radians\].
    pub fn build(
        source: HealpixGridSpec,
        target_lats_rad: &[f64],
        target_lons_rad: &[f64],
        method: HealpixInterpMethod,
    ) -> Result<Self> {
        let separable = detect_separable_mesh(target_lats_rad, target_lons_rad);
        Self::build_with_hint(source, target_lats_rad, target_lons_rad, method, separable)
    }

    fn build_with_hint(
        source: HealpixGridSpec,
        target_lats_rad: &[f64],
        target_lons_rad: &[f64],
        method: HealpixInterpMethod,
        separable: Option<(usize, usize)>,
    ) -> Result<Self> {
        if target_lats_rad.len() != target_lons_rad.len() {
            return Err(FullposError::dim_mismatch(
                format!("{} target latitudes", target_lats_rad.len()),
                format!("{} target longitudes", target_lons_rad.len()),
            ));
        }
        if source.npoints > u32::MAX as usize {
            return Err(FullposError::InvalidGrid(
                "HEALPix source grid exceeds u32::MAX pixels".to_string(),
            ));
        }
        let n_targets = target_lats_rad.len();
        let use_par = should_parallelize(n_targets);

        let kernel = match method {
            HealpixInterpMethod::Nearest => {
                let mut indices = vec![0_u32; n_targets];
                let eval_idx = |i: usize| -> u32 {
                    match source.try_ang2pix(target_lats_rad[i], target_lons_rad[i]) {
                        Some(pix) => pix as u32,
                        None => u32::MAX,
                    }
                };
                if use_par {
                    let target_tile = runtime_config::horizontal_target_tile_size();
                    indices
                        .par_chunks_mut(target_tile)
                        .enumerate()
                        .for_each(|(c_idx, chunk)| {
                            let base = c_idx * target_tile;
                            for (k, dst) in chunk.iter_mut().enumerate() {
                                *dst = eval_idx(base + k);
                            }
                        });
                } else {
                    for (i, dst) in indices.iter_mut().enumerate() {
                        *dst = eval_idx(i);
                    }
                }
                HealpixPlanKernel::Nearest { indices }
            }
            HealpixInterpMethod::Bilinear => {
                if let Some((n_tlat, n_tlon)) = separable {
                    Self::build_separable_ring_bilinear(
                        source,
                        target_lats_rad,
                        target_lons_rad,
                        n_tlat,
                        n_tlon,
                    )
                } else {
                    Self::build_unstructured_bilinear(
                        source,
                        target_lats_rad,
                        target_lons_rad,
                        use_par,
                    )
                }
            }
        };

        Ok(Self {
            source,
            n_targets,
            method,
            kernel,
        })
    }

    fn build_separable_ring_bilinear(
        source: HealpixGridSpec,
        target_lats_rad: &[f64],
        target_lons_rad: &[f64],
        n_tlat: usize,
        n_tlon: usize,
    ) -> HealpixPlanKernel {
        let norm_lons: Vec<f64> = target_lons_rad[..n_tlon]
            .iter()
            .map(|&l| l.rem_euclid(TWO_PI))
            .collect();

        let mut ring_map: HashMap<(usize, bool), u32> = HashMap::new();
        let mut ring_keys: Vec<(usize, bool)> = Vec::new();
        let mut rows = Vec::with_capacity(n_tlat);

        let mut get_ring_idx = |j: usize| -> u32 {
            let nlon = source.ring_nlon(j);
            let half_shifted = source.ring_lon0_rad(j) > 0.0;
            if let Some(&idx) = ring_map.get(&(nlon, half_shifted)) {
                idx
            } else {
                let idx = ring_keys.len() as u32;
                ring_map.insert((nlon, half_shifted), idx);
                ring_keys.push((nlon, half_shifted));
                idx
            }
        };

        let nrings = source.nrings;
        let lat_n = source.ring_lat_rad(0);
        let lat_s = -lat_n;
        let ns = source.nside as f64;

        for ty in 0..n_tlat {
            let lat_rad = target_lats_rad[ty * n_tlon];
            if !lat_rad.is_finite() {
                let tab_0 = get_ring_idx(0);
                rows.push(SepHpLatRow {
                    off_n: source.ring_offset(0),
                    n_n: source.ring_nlon(0),
                    tab_n: tab_0,
                    off_s: source.ring_offset(0),
                    n_s: source.ring_nlon(0),
                    tab_s: tab_0,
                    w_n: f64::NAN,
                    w_s: f64::NAN,
                });
                continue;
            }
            let z = lat_rad.sin().clamp(-1.0, 1.0);
            let lat_clamped = z.asin();
            let (j_n, j_s, w_s) = if lat_clamped >= lat_n || nrings == 1 {
                (0_usize, 0_usize, 0.0)
            } else if lat_clamped <= lat_s {
                (nrings - 1, nrings - 1, 0.0)
            } else {
                let za = z.abs();
                let approx_r = if z > 2.0 / 3.0 {
                    (3.0 * ns * ns * (1.0 - za)).max(0.0).sqrt()
                } else if z >= -2.0 / 3.0 {
                    2.0 * ns - 1.5 * ns * z
                } else {
                    4.0 * ns - (3.0 * ns * ns * (1.0 - za)).max(0.0).sqrt()
                };
                let mut j =
                    (approx_r.floor() as isize - 1).clamp(0, (nrings - 2) as isize) as usize;
                while j + 1 < nrings - 1 && lat_clamped < source.ring_lat_rad(j + 1) {
                    j += 1;
                }
                while j > 0 && lat_clamped > source.ring_lat_rad(j) {
                    j -= 1;
                }
                let la = source.ring_lat_rad(j);
                let lb = source.ring_lat_rad(j + 1);
                let denom = la - lb;
                let t = if denom > 0.0 {
                    ((la - lat_clamped) / denom).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                (j, j + 1, t)
            };
            let w_n = 1.0 - w_s;
            let tab_n = get_ring_idx(j_n);
            let tab_s = get_ring_idx(j_s);
            rows.push(SepHpLatRow {
                off_n: source.ring_offset(j_n),
                n_n: source.ring_nlon(j_n),
                tab_n,
                off_s: source.ring_offset(j_s),
                n_s: source.ring_nlon(j_s),
                tab_s,
                w_n,
                w_s,
            });
        }

        let build_ring = |&(nlon, half_shifted): &(usize, bool)| -> SepHpLonTable {
            let dlon = TWO_PI / (nlon as f64);
            let lon0 = if half_shifted { 0.5 * dlon } else { 0.0 };
            let mut col0 = Vec::with_capacity(n_tlon);
            let mut col1 = Vec::with_capacity(n_tlon);
            let mut frac = Vec::with_capacity(n_tlon);
            for &phi in &norm_lons {
                if !phi.is_finite() {
                    col0.push(0);
                    col1.push(0);
                    frac.push(f64::NAN);
                    continue;
                }
                let rel = (phi - lon0).rem_euclid(TWO_PI) / dlon;
                let k0_f = rel.floor();
                let f = (rel - k0_f).clamp(0.0, 1.0);
                let k0 = (k0_f as usize) % nlon;
                let k1 = if k0 + 1 < nlon { k0 + 1 } else { 0 };
                col0.push(k0 as u32);
                col1.push(k1 as u32);
                frac.push(f);
            }
            SepHpLonTable { col0, col1, frac }
        };

        let ring_tables: Vec<SepHpLonTable> =
            if should_parallelize(ring_keys.len().saturating_mul(n_tlon)) {
                ring_keys.par_iter().map(build_ring).collect()
            } else {
                ring_keys.iter().map(build_ring).collect()
            };

        let max_ring_nlon = rows.iter().map(|r| r.n_n.max(r.n_s)).max().unwrap_or(0);
        let ring_to_nest_lut = if source.order == HealpixOrder::Nested {
            let np = source.npoints;
            let lut: Vec<u32> = if should_parallelize(np) {
                (0..np)
                    .into_par_iter()
                    .map(|r| source.ring_to_nest(r) as u32)
                    .collect()
            } else {
                (0..np).map(|r| source.ring_to_nest(r) as u32).collect()
            };
            Some(lut)
        } else {
            None
        };

        HealpixPlanKernel::SeparableRingBilinear {
            n_tlon,
            rows,
            ring_tables,
            ring_to_nest_lut,
            max_ring_nlon,
        }
    }

    fn build_unstructured_bilinear(
        source: HealpixGridSpec,
        target_lats_rad: &[f64],
        target_lons_rad: &[f64],
        use_par: bool,
    ) -> HealpixPlanKernel {
        let n_targets = target_lats_rad.len();
        let is_nested = source.order == HealpixOrder::Nested;
        let mut indices = vec![[0_u32; 4]; n_targets];
        let mut weights = vec![[0.0_f64; 4]; n_targets];

        let fill_pt = |i: usize| -> ([u32; 4], [f64; 4]) {
            let lat = target_lats_rad[i];
            let lon = target_lons_rad[i];
            if !lat.is_finite() || !lon.is_finite() {
                return ([0_u32; 4], [f64::NAN; 4]);
            }
            let (pix_ring, w) = source.ring_bilinear_weights(lat, lon);
            let idx = if is_nested {
                [
                    source.ring_to_nest(pix_ring[0]) as u32,
                    source.ring_to_nest(pix_ring[1]) as u32,
                    source.ring_to_nest(pix_ring[2]) as u32,
                    source.ring_to_nest(pix_ring[3]) as u32,
                ]
            } else {
                [
                    pix_ring[0] as u32,
                    pix_ring[1] as u32,
                    pix_ring[2] as u32,
                    pix_ring[3] as u32,
                ]
            };
            (idx, w)
        };

        if use_par {
            let target_tile = runtime_config::horizontal_target_tile_size();
            indices
                .par_chunks_mut(target_tile)
                .zip(weights.par_chunks_mut(target_tile))
                .enumerate()
                .for_each(|(c_idx, (i_c, w_c))| {
                    let base = c_idx * target_tile;
                    for k in 0..i_c.len() {
                        let (idx, w) = fill_pt(base + k);
                        i_c[k] = idx;
                        w_c[k] = w;
                    }
                });
        } else {
            for i in 0..n_targets {
                let (idx, w) = fill_pt(i);
                indices[i] = idx;
                weights[i] = w;
            }
        }

        HealpixPlanKernel::UnstructuredBilinear { indices, weights }
    }

    /// Return `true` when this plan uses the compact separable ring-table representation.
    #[inline]
    pub fn is_separable(&self) -> bool {
        matches!(self.kernel, HealpixPlanKernel::SeparableRingBilinear { .. })
    }

    fn apply_field_into<T: FullposFloat>(&self, src: &[T], out: &mut [T], parallelize_inner: bool) {
        debug_assert_eq!(src.len(), self.source.npoints);
        debug_assert_eq!(out.len(), self.n_targets);
        if self.n_targets == 0 {
            return;
        }
        match &self.kernel {
            HealpixPlanKernel::SeparableRingBilinear {
                n_tlon,
                rows,
                ring_tables,
                ring_to_nest_lut,
                max_ring_nlon,
            } => {
                let n_tlon = *n_tlon;
                let par_strips = parallelize_inner
                    && should_parallelize(self.n_targets)
                    && rows.len() > SEPARABLE_STRIP_ROWS;

                if let Some(lut) = ring_to_nest_lut.as_deref() {
                    if par_strips {
                        let strip_elems = SEPARABLE_STRIP_ROWS * n_tlon;
                        out.par_chunks_mut(strip_elems).enumerate().for_each_init(
                            || NestedRingScratch::<T>::new(*max_ring_nlon),
                            |scratch, (strip_idx, out_strip)| {
                                let base_ty = strip_idx * SEPARABLE_STRIP_ROWS;
                                for (ly, out_row) in out_strip.chunks_exact_mut(n_tlon).enumerate()
                                {
                                    let row = &rows[base_ty + ly];
                                    let (slot_n, slot_s) = scratch.prepare_pair(
                                        src, lut, row.off_n, row.n_n, row.off_s, row.n_s,
                                    );
                                    let s_n = &scratch.bufs[slot_n][..row.n_n];
                                    let s_s = &scratch.bufs[slot_s][..row.n_s];
                                    eval_sep_hp_row_from_slices(
                                        s_n,
                                        s_s,
                                        row,
                                        ring_tables,
                                        n_tlon,
                                        out_row,
                                    );
                                }
                            },
                        );
                    } else {
                        let mut scratch = NestedRingScratch::<T>::new(*max_ring_nlon);
                        apply_sep_nested_seq_with_scratch(
                            rows,
                            ring_tables,
                            lut,
                            n_tlon,
                            src,
                            out,
                            &mut scratch,
                        );
                    }
                } else {
                    let eval_row = |ty: usize, out_row: &mut [T]| {
                        let row = &rows[ty];
                        let s_n = &src[row.off_n..row.off_n + row.n_n];
                        let s_s = &src[row.off_s..row.off_s + row.n_s];
                        eval_sep_hp_row_from_slices(s_n, s_s, row, ring_tables, n_tlon, out_row);
                    };
                    if par_strips {
                        let strip_elems = SEPARABLE_STRIP_ROWS * n_tlon;
                        out.par_chunks_mut(strip_elems).enumerate().for_each(
                            |(strip_idx, out_strip)| {
                                let base_ty = strip_idx * SEPARABLE_STRIP_ROWS;
                                for (ly, out_row) in out_strip.chunks_exact_mut(n_tlon).enumerate()
                                {
                                    eval_row(base_ty + ly, out_row);
                                }
                            },
                        );
                    } else {
                        for (ty, out_row) in out.chunks_exact_mut(n_tlon).enumerate() {
                            eval_row(ty, out_row);
                        }
                    }
                }
            }
            HealpixPlanKernel::UnstructuredBilinear { indices, weights } => {
                let eval_chunk = |o_c: &mut [T], i_c: &[[u32; 4]], w_c: &[[f64; 4]]| {
                    for k in 0..o_c.len() {
                        let idx = &i_c[k];
                        let w = &w_c[k];
                        let sum = w[0] * src[idx[0] as usize].to_f64()
                            + w[1] * src[idx[1] as usize].to_f64()
                            + w[2] * src[idx[2] as usize].to_f64()
                            + w[3] * src[idx[3] as usize].to_f64();
                        o_c[k] = T::from_f64(sum);
                    }
                };
                if parallelize_inner && should_parallelize(self.n_targets) {
                    let target_tile = runtime_config::horizontal_target_tile_size();
                    out.par_chunks_mut(target_tile)
                        .zip(indices.par_chunks(target_tile))
                        .zip(weights.par_chunks(target_tile))
                        .for_each(|((o_c, i_c), w_c)| eval_chunk(o_c, i_c, w_c));
                } else {
                    eval_chunk(out, indices, weights);
                }
            }
            HealpixPlanKernel::Nearest { indices } => {
                let eval_chunk = |o_c: &mut [T], i_c: &[u32]| {
                    for (o, &idx) in o_c.iter_mut().zip(i_c.iter()) {
                        *o = if idx == u32::MAX {
                            T::from_f64(f64::NAN)
                        } else {
                            src[idx as usize]
                        };
                    }
                };
                if parallelize_inner && should_parallelize(self.n_targets) {
                    let target_tile = runtime_config::horizontal_target_tile_size();
                    out.par_chunks_mut(target_tile)
                        .zip(indices.par_chunks(target_tile))
                        .for_each(|(o_c, i_c)| eval_chunk(o_c, i_c));
                } else {
                    eval_chunk(out, indices);
                }
            }
        }
    }

    /// Interpolate a single HEALPix field (`len == source.npoints`) into `n_targets` values.
    pub fn apply_single<T: FullposFloat>(&self, values: &[T]) -> Result<Vec<T>> {
        if values.len() != self.source.npoints {
            return Err(FullposError::dim_mismatch(
                format!("{} HEALPix pixels", self.source.npoints),
                format!("{} elements", values.len()),
            ));
        }
        let mut out = vec![T::ZERO; self.n_targets];
        self.apply_field_into(values, &mut out, true);
        Ok(out)
    }

    /// Interpolate a C-contiguous field-major batch `(nfields, source.npoints) -> (nfields, n_targets)`.
    pub fn apply_batch<T: FullposFloat>(&self, values: &[T], nfields: usize) -> Result<Vec<T>> {
        let nsrc = self.source.npoints;
        let (out_len, _) = validate_batch_and_mask(
            "HEALPix",
            values.len(),
            nsrc,
            self.n_targets,
            nfields,
            None,
            false,
        )?;
        let mut out = vec![T::ZERO; out_len];
        if self.n_targets == 0 {
            return Ok(out);
        }
        let n_threads = fullpos_core::active_rayon_threads();
        if nfields > 1 && should_parallelize(out_len) {
            let par_inner = nfields < n_threads && self.n_targets >= PAR_WORK_THRESHOLD;
            if !par_inner {
                if let HealpixPlanKernel::SeparableRingBilinear {
                    n_tlon,
                    rows,
                    ring_tables,
                    ring_to_nest_lut: Some(lut),
                    max_ring_nlon,
                } = &self.kernel
                {
                    out.par_chunks_exact_mut(self.n_targets)
                        .zip(values.par_chunks_exact(nsrc))
                        .for_each_init(
                            || NestedRingScratch::<T>::new(*max_ring_nlon),
                            |scratch, (out_f, src_f)| {
                                apply_sep_nested_seq_with_scratch(
                                    rows,
                                    ring_tables,
                                    lut,
                                    *n_tlon,
                                    src_f,
                                    out_f,
                                    scratch,
                                );
                            },
                        );
                    return Ok(out);
                }
            }
            out.par_chunks_exact_mut(self.n_targets)
                .zip(values.par_chunks_exact(nsrc))
                .for_each(|(out_f, src_f)| {
                    self.apply_field_into(src_f, out_f, par_inner);
                });
        } else if nfields > 1 {
            if let HealpixPlanKernel::SeparableRingBilinear {
                n_tlon,
                rows,
                ring_tables,
                ring_to_nest_lut: Some(lut),
                max_ring_nlon,
            } = &self.kernel
            {
                let mut scratch = NestedRingScratch::<T>::new(*max_ring_nlon);
                for (out_f, src_f) in out
                    .chunks_exact_mut(self.n_targets)
                    .zip(values.chunks_exact(nsrc))
                {
                    apply_sep_nested_seq_with_scratch(
                        rows,
                        ring_tables,
                        lut,
                        *n_tlon,
                        src_f,
                        out_f,
                        &mut scratch,
                    );
                }
                return Ok(out);
            }
            for (out_f, src_f) in out
                .chunks_exact_mut(self.n_targets)
                .zip(values.chunks_exact(nsrc))
            {
                self.apply_field_into(src_f, out_f, false);
            }
        } else {
            self.apply_field_into(values, &mut out, true);
        }
        Ok(out)
    }
}

#[derive(Debug)]
struct HealpixCacheKey {
    fingerprint: Fingerprint,
    source: HealpixGridSpec,
    target_key: CompactTargetKey,
    method: HealpixInterpMethod,
}

/// Thread-safe bounded-LRU cache for [`HealpixPlan`] instances (`MAX_CACHED_PLANS = 8`).
#[derive(Debug, Default)]
pub struct HealpixPlanCache {
    cache: BoundedLruCache<HealpixCacheKey, HealpixPlan>,
}

impl HealpixPlanCache {
    /// Create an empty bounded LRU HEALPix plan cache.
    pub fn new() -> Self {
        Self::default()
    }

    /// Current number of cached [`HealpixPlan`] entries.
    pub fn len(&self) -> usize {
        self.cache.len()
    }

    /// Return `true` when no plans are cached.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Retrieve a cached [`HealpixPlan`] or build and insert a new one.
    pub fn get_or_build(
        &self,
        source: HealpixGridSpec,
        target_lats_rad: &[f64],
        target_lons_rad: &[f64],
        method: HealpixInterpMethod,
    ) -> Result<Arc<HealpixPlan>> {
        let order_tag = match source.order {
            HealpixOrder::Ring => 1_u64,
            HealpixOrder::Nested => 2_u64,
        };
        let nloen_key = [source.nside, source.npoints];
        let fp = fingerprint_inputs(
            &nloen_key,
            &[],
            target_lats_rad,
            target_lons_rad,
            method.tag() ^ (order_tag << 32),
            source.nside as u64,
        );

        if let Some(hit) = self.cache.get_by(|k| {
            k.fingerprint == fp
                && k.source == source
                && k.method == method
                && k.target_key.matches(target_lats_rad, target_lons_rad)
        }) {
            return Ok(hit);
        }

        let separable = detect_separable_mesh(target_lats_rad, target_lons_rad);
        let plan = Arc::new(HealpixPlan::build_with_hint(
            source,
            target_lats_rad,
            target_lons_rad,
            method,
            separable,
        )?);
        let bytes = plan.estimated_bytes();
        let key = HealpixCacheKey {
            fingerprint: fp,
            source,
            target_key: CompactTargetKey::from_slices(target_lats_rad, target_lons_rad, separable),
            method,
        };
        Ok(self
            .cache
            .insert_or_get_with_bytes(key, plan, bytes, |a, b| {
                a.fingerprint == b.fingerprint
                    && a.source == b.source
                    && a.method == b.method
                    && a.target_key.matches(target_lats_rad, target_lons_rad)
            }))
    }

    /// Evict all cached [`HealpixPlan`] entries.
    pub fn clear(&self) {
        self.cache.clear();
    }

    /// Update the maximum cached entries and immediately evict oldest excess entries.
    pub fn set_max_entries(&self, max_entries: usize) {
        self.cache.set_max_entries(max_entries);
    }

    /// Update the byte budget and evict oldest entries while `len > 1 && total_bytes > max_bytes`.
    pub fn set_max_bytes(&self, max_bytes: usize) {
        self.cache.set_max_bytes(max_bytes);
    }

    /// Update both entry and byte limits.
    pub fn set_limits(&self, max_entries: usize, max_bytes: usize) {
        self.cache.set_limits(max_entries, max_bytes);
    }

    /// Return the estimated total cached bytes.
    pub fn total_bytes(&self) -> usize {
        self.cache.total_bytes()
    }
}

type CachedCoords = Arc<(Vec<f64>, Vec<f64>)>;

static GLOBAL_HEALPIX_COORD_CACHE: OnceLock<
    BoundedLruCache<HealpixGridSpec, (Vec<f64>, Vec<f64>)>,
> = OnceLock::new();

fn healpix_pixel_latlon_rad_cached(spec: HealpixGridSpec) -> CachedCoords {
    let cache = GLOBAL_HEALPIX_COORD_CACHE
        .get_or_init(|| BoundedLruCache::new(runtime_config::healpix_coord_cache_size()));
    if let Some(hit) = cache.get_by(|k| k == &spec) {
        return hit;
    }
    let val = Arc::new(healpix_pixel_latlon_rad(spec));
    let bytes = crate::plan::vec_bytes(&val.0) + crate::plan::vec_bytes(&val.1);
    cache.insert_or_get_with_bytes(spec, val, bytes, |a, b| a == b)
}

static GLOBAL_HEALPIX_CACHE: OnceLock<HealpixPlanCache> = OnceLock::new();

/// Access the process-wide [`HealpixPlanCache`].
pub fn global_healpix_cache() -> &'static HealpixPlanCache {
    GLOBAL_HEALPIX_CACHE.get_or_init(HealpixPlanCache::new)
}

#[inline]
pub(crate) fn cached_healpix_bytes() -> usize {
    GLOBAL_HEALPIX_CACHE
        .get()
        .map_or(0, HealpixPlanCache::total_bytes)
        .saturating_add(
            GLOBAL_HEALPIX_COORD_CACHE
                .get()
                .map_or(0, BoundedLruCache::total_bytes),
        )
}

/// Clear all cached HEALPix horizontal interpolation plans & target coordinates
/// (also invoked by [`crate::clear_caches`]).
pub fn clear_healpix_caches() {
    if let Some(cache) = GLOBAL_HEALPIX_CACHE.get() {
        cache.clear();
    }
    if let Some(coord_cache) = GLOBAL_HEALPIX_COORD_CACHE.get() {
        coord_cache.clear();
    }
}

pub(crate) fn sync_healpix_cache_limit() {
    let max_bytes = runtime_config::horizontal_cache_max_bytes();
    if let Some(cache) = GLOBAL_HEALPIX_CACHE.get() {
        cache.set_limits(runtime_config::horizontal_plan_cache_size(), max_bytes);
    }
    if let Some(coord_cache) = GLOBAL_HEALPIX_COORD_CACHE.get() {
        coord_cache.set_limits(runtime_config::healpix_coord_cache_size(), max_bytes);
    }
}

/// High-level single-field HEALPix -> arbitrary target `(target_lats_rad, target_lons_rad)` interpolation.
pub fn healpix_interpolate_single<T: FullposFloat>(
    values: &[T],
    source: HealpixGridSpec,
    target_lats_rad: &[f64],
    target_lons_rad: &[f64],
    method: HealpixInterpMethod,
) -> Result<Vec<T>> {
    let plan =
        global_healpix_cache().get_or_build(source, target_lats_rad, target_lons_rad, method)?;
    plan.apply_single(values)
}

/// High-level batched field-major `(nfields, source.npoints) -> (nfields, n_targets)`
/// HEALPix -> arbitrary target `(target_lats_rad, target_lons_rad)` interpolation (`H -> F/O/N/LL/Projected/H`).
pub fn healpix_interpolate_batch<T: FullposFloat>(
    values: &[T],
    nfields: usize,
    source: HealpixGridSpec,
    target_lats_rad: &[f64],
    target_lons_rad: &[f64],
    method: HealpixInterpMethod,
) -> Result<Vec<T>> {
    let plan =
        global_healpix_cache().get_or_build(source, target_lats_rad, target_lons_rad, method)?;
    plan.apply_batch(values, nfields)
}

/// Compute `(lats_rad, lons_rad)` for all pixels of `spec` in its configured ordering (`Ring` or `Nested`).
pub fn healpix_pixel_latlon_rad(spec: HealpixGridSpec) -> (Vec<f64>, Vec<f64>) {
    let np = spec.npoints;
    let mut ring_lats = Vec::with_capacity(np);
    let mut ring_lons = Vec::with_capacity(np);
    for j in 0..spec.nrings {
        let lat_rad = spec.ring_lat_rad(j);
        let nlon = spec.ring_nlon(j);
        let dlon = spec.ring_dlon_rad(j);
        let lon0 = spec.ring_lon0_rad(j);
        for k in 0..nlon {
            ring_lats.push(lat_rad);
            ring_lons.push(lon0 + (k as f64) * dlon);
        }
    }
    match spec.order {
        HealpixOrder::Ring => (ring_lats, ring_lons),
        HealpixOrder::Nested => {
            let mut nest_lats = vec![0.0_f64; np];
            let mut nest_lons = vec![0.0_f64; np];
            if should_parallelize(np) {
                let target_tile = runtime_config::horizontal_target_tile_size();
                nest_lats
                    .par_chunks_mut(target_tile)
                    .zip(nest_lons.par_chunks_mut(target_tile))
                    .enumerate()
                    .for_each(|(c_idx, (la_c, lo_c))| {
                        let base = c_idx * target_tile;
                        for k in 0..la_c.len() {
                            let r = spec.nest_to_ring(base + k);
                            la_c[k] = ring_lats[r];
                            lo_c[k] = ring_lons[r];
                        }
                    });
            } else {
                for n in 0..np {
                    let r = spec.nest_to_ring(n);
                    nest_lats[n] = ring_lats[r];
                    nest_lons[n] = ring_lons[r];
                }
            }
            (nest_lats, nest_lons)
        }
    }
}

/// High-level batched field-major HEALPix -> HEALPix (`H<N1> -> H<N2>`, any `Ring`/`Nested` combination).
///
/// Uses a zero-stencil identity / reorder fast path when `source.nside == target.nside`.
pub fn healpix_to_healpix_batch<T: FullposFloat>(
    values: &[T],
    nfields: usize,
    source: HealpixGridSpec,
    target: HealpixGridSpec,
    method: HealpixInterpMethod,
) -> Result<Vec<T>> {
    if nfields == 0 {
        return Err(FullposError::InvalidArgument(
            "nfields must be positive".to_string(),
        ));
    }
    if source.nside == target.nside {
        return healpix_reorder_batch(values, nfields, source, target.order);
    }
    let coords = healpix_pixel_latlon_rad_cached(target);
    healpix_interpolate_batch(values, nfields, source, &coords.0, &coords.1, method)
}

/// High-level batched field-major interpolation from any Gaussian or regular lat-lon [`SourceRowGrid`]
/// onto a [`HealpixGridSpec`] target (`F/O/N/LL -> H<N>` / `HN<N>`).
#[allow(clippy::too_many_arguments)]
pub fn grid_to_healpix_batch<T: FullposFloat>(
    values: &[T],
    nfields: usize,
    source_grid: SourceRowGrid,
    source_lats_rad: &[f64],
    target_hp: HealpixGridSpec,
    method: HealpixInterpMethod,
    polar_mode: PolarMode,
) -> Result<Vec<T>> {
    let coords = healpix_pixel_latlon_rad_cached(target_hp);
    match method {
        HealpixInterpMethod::Bilinear => {
            let plan = global_horizontal_cache().get_or_build_regular_for_grid_with_polar_mode(
                source_grid,
                source_lats_rad,
                &coords.0,
                &coords.1,
                InterpolationMethod::Bilinear,
                MonotonicMode::Off,
                polar_mode,
            )?;
            plan.apply_batch_field_major(values, nfields)
        }
        HealpixInterpMethod::Nearest => {
            let plan = global_horizontal_cache().get_or_build_halo_for_grid(
                source_grid,
                source_lats_rad,
                &coords.0,
                &coords.1,
                InterpolationMethod::Nearest,
                1,
            )?;
            // HaloHorizontalPlan::apply_batch handles contiguous field-major `(nfields, nsrc)` identically!
            plan.apply_batch(values, nfields)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn healpix_plan_emits_nan_on_non_finite_targets_for_nearest_and_bilinear() {
        for order in [HealpixOrder::Ring, HealpixOrder::Nested] {
            let hp = HealpixGridSpec::new(8, order).unwrap();
            let vals64: Vec<f64> = (0..hp.npoints).map(|i| 10.0 + i as f64).collect();
            let vals32: Vec<f32> = vals64.iter().map(|&v| v as f32).collect();

            // Unstructured target list mixing finite and non-finite (NaN / Inf) coordinates
            let tlats = [0.2_f64, f64::NAN, 0.0, f64::INFINITY, -0.3];
            let tlons = [0.5_f64, f64::NAN, f64::NAN, 1.0, f64::NEG_INFINITY];

            for method in [HealpixInterpMethod::Nearest, HealpixInterpMethod::Bilinear] {
                let plan = HealpixPlan::build(hp, &tlats, &tlons, method).unwrap();
                let out64 = plan.apply_single(&vals64).unwrap();
                assert!(out64[0].is_finite());
                for &v in &out64[1..] {
                    assert!(v.is_nan(), "order={order:?} method={method:?} got {v}");
                }

                let mut vals64_b = vals64.clone();
                vals64_b.extend(vals64.iter().map(|v| v * 2.0));
                let out64_b = plan.apply_batch(&vals64_b, 2).unwrap();
                assert!(out64_b[0].is_finite() && out64_b[5].is_finite());
                for &v in &out64_b[1..5] {
                    assert!(v.is_nan());
                }
                for &v in &out64_b[6..10] {
                    assert!(v.is_nan());
                }

                let out32 = plan.apply_single(&vals32).unwrap();
                assert!(out32[0].is_finite());
                for &v in &out32[1..] {
                    assert!(v.is_nan(), "f32 order={order:?} method={method:?} got {v}");
                }
            }

            // Separable 2x2 lat-lon target containing a NaN latitude row & NaN longitude col
            let sep_lats = [0.1_f64, 0.1, f64::NAN, f64::NAN];
            let sep_lons = [0.2_f64, f64::NAN, 0.2, f64::NAN];
            let sep_plan = HealpixPlan::build_with_hint(
                hp,
                &sep_lats,
                &sep_lons,
                HealpixInterpMethod::Bilinear,
                Some((2, 2)),
            )
            .unwrap();
            let sep_out = sep_plan.apply_single(&vals64).unwrap();
            assert!(sep_out[0].is_finite());
            assert!(sep_out[1].is_nan());
            assert!(sep_out[2].is_nan());
            assert!(sep_out[3].is_nan());
        }
    }
}
