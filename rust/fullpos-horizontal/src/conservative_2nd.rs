//! Second-order monotone conservative spherical regridding (`method="conservative_2nd"`).
//!
//! Computes piecewise-linear reconstructions inside every valid source cell on the unit sphere:
//! ```text
//! f_i(x) = f_bar_i + alpha_i * (g_i . (x - c_i))
//! ```
//! where `c_i` is the exact area-weighted 3D cell centroid on the unit sphere, `g_i` is an
//! inverse-distance weighted least-squares tangent gradient over the cell's spherical topological
//! neighborhood, and `alpha_i in [0, 1]` is an optional Barth–Jespersen slope limiter enforcing
//! strict local bounds `[min_nbr(f), max_nbr(f)]` and positivity (`f >= 0`).
//!
//! Overlap integrals pair exact cell-overlap areas with exact 3D spherical first moments across
//! all three specialized engines (`SeparableRings`, `HealpixQuadtree`, and `SparseCsr`),
//! guaranteeing `< 1e-13` global integral conservation for every finite field (with or without
//! slope limiting) and full ECMWF `MIR` `MissingValueMode` support.

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, OnceLock};

use fullpos_core::streaming::{
    par_chunks_mut, par_chunks_mut_2, par_chunks_mut_with_scratch, par_for_each_vec,
    par_for_each_vec_with_scratch, par_map_collect,
};
use fullpos_core::{
    runtime_config, FullposError, FullposFloat, HealpixGridSpec, HealpixOrder, Result,
};
use rayon::slice::ParallelSliceMut;

use crate::conservative::{
    apply_hp_target_rings, band_dz, band_integral_cos_z, build_ring_lon_pieces,
    csr_slab_budget_bytes, equatorial_lon_breakpoints, finalize_csr_weights,
    for_each_ring_pixel_fij, global_conservative_cache, healpix_ring_j_k_to_fij, hp_fij_to_nest,
    hp_fij_to_ring, partition_csr_col_spans, partition_csr_row_ranges, polar_lon_breakpoints,
    precompute_healpix_target_geoms, visit_lon_piece_overlaps, AreaSpec, ConservativeGrid,
    ConservativePlan, ConservativePlanScratch, HealpixAnalyticHalf, HealpixAnalyticPixel,
    HpHalfOverlapKind, HpHalfOverlapPlan, QuadtreeMode, RingBandR, RingGridDesc, RingLonSpec,
    SepRowDenAccum,
};
use crate::conservative_fct::{validate_mw_dp_non_negative, validate_mw_inputs, MwDpMeta};
use crate::nonlinear::{heaviest_weight_index, MissingValueMode};
use crate::plan::{
    should_parallelize, slice_mask_for_field, validate_batch_and_mask, BoundedLruCache, Fingerprint,
};
use crate::spatial::{cross3, dist2_xyz, dot3, latlon_to_unit_xyz, normalize3_or, sub3};

const PI: f64 = core::f64::consts::PI;
const TWO_PI: f64 = 2.0 * PI;
const CONSERVATIVE_STRIP_ROWS: usize = 16;
const TARGET_TILE_SIZE: usize = 4_096;

/// 4-point Gauss–Legendre nodes on `[-1, 1]` (exact for polynomials of degree <= 7).
const GL4_NODES: [f64; 4] = [
    -0.861_136_311_594_052_6,
    -0.339_981_043_584_856_3,
    0.339_981_043_584_856_3,
    0.861_136_311_594_052_6,
];

/// 4-point Gauss–Legendre weights on `[-1, 1]` (sum = 2.0).
const GL4_WEIGHTS: [f64; 4] = [
    0.347_854_845_137_453_86,
    0.652_145_154_862_546_1,
    0.652_145_154_862_546_1,
    0.347_854_845_137_453_86,
];

/// Slope limiter applied to cellwise linear gradients in 2nd-order conservative regridding.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum SlopeLimiter {
    /// Monotone Barth–Jespersen cell-bounds limiter (default; strictly preserves positivity & bounds).
    #[default]
    BarthJespersen,
    /// Unlimited 2nd-order piecewise-linear reconstruction (pure `O(h^2)` smooth accuracy).
    None,
}

impl SlopeLimiter {
    /// Parse a user-facing slope limiter name (`"barth_jespersen"`, `"none"`, etc.).
    pub fn parse(name: &str) -> Result<Self> {
        match name.trim().to_ascii_lowercase().replace('-', "_").as_str() {
            "barth_jespersen" | "bj" | "monotone" => Ok(Self::BarthJespersen),
            "none" | "off" | "unlimited" => Ok(Self::None),
            other => Err(FullposError::InvalidArgument(format!(
                "unsupported conservative_2nd slope limiter {other:?}; expected 'barth_jespersen' or 'none'"
            ))),
        }
    }
}

// ============================================================================
// Unit-Sphere Vector & Moment Helpers
// ============================================================================

#[inline(always)]
fn normalize3(v: [f64; 3]) -> [f64; 3] {
    normalize3_or(v, [1.0, 0.0, 0.0])
}

#[inline]
fn tangent_basis(c: [f64; 3]) -> ([f64; 3], [f64; 3]) {
    let n_hat = normalize3(c);
    let ref_axis = if n_hat[2].abs() < 0.9 {
        [0.0, 0.0, 1.0]
    } else {
        [1.0, 0.0, 0.0]
    };
    let e1 = normalize3(cross3(ref_axis, n_hat));
    let e2 = cross3(n_hat, e1);
    (e1, e2)
}

#[inline]
fn angle_in_lon_interval(ang: f64, w: f64, e: f64) -> bool {
    if e - w >= TWO_PI - 1.0e-12 {
        return true;
    }
    let d = (ang - w).rem_euclid(TWO_PI);
    d <= (e - w) + 1.0e-13
}

/// Exact fallback extrema `(min_dot, max_dot)` for wide cells (`dlon >= pi - 1e-12`).
#[cold]
#[inline(never)]
fn box_grad_extrema(
    g: [f64; 3],
    c: [f64; 3],
    phi_lo: f64,
    phi_hi: f64,
    lam_w: f64,
    lam_e: f64,
) -> (f64, f64) {
    let (sw, cw) = lam_w.sin_cos();
    let (se, ce) = lam_e.sin_cos();
    let hw = g[0] * cw + g[1] * sw;
    let he = g[0] * ce + g[1] * se;
    let mut h_min = hw.min(he);
    let mut h_max = hw.max(he);
    let g_xy = g[0].hypot(g[1]);
    if g_xy > 0.0 {
        let ang_max = g[1].atan2(g[0]);
        if angle_in_lon_interval(ang_max, lam_w, lam_e) {
            h_max = h_max.max(g_xy);
        }
        if angle_in_lon_interval(ang_max + PI, lam_w, lam_e) {
            h_min = h_min.min(-g_xy);
        }
    }

    let (s_lo, c_lo) = phi_lo.sin_cos();
    let (s_hi, c_hi) = phi_hi.sin_cos();
    let mut v_max = (h_max * c_lo + g[2] * s_lo).max(h_max * c_hi + g[2] * s_hi);
    if h_max > 0.0 {
        let phi_star = g[2].atan2(h_max);
        if phi_star >= phi_lo && phi_star <= phi_hi {
            v_max = v_max.max(h_max.hypot(g[2]));
        }
    }

    let mut v_min = (h_min * c_lo + g[2] * s_lo).min(h_min * c_hi + g[2] * s_hi);
    if h_min < 0.0 {
        let phi_star = (-g[2]).atan2(-h_min);
        if phi_star >= phi_lo && phi_star <= phi_hi {
            v_min = v_min.min(-(-h_min).hypot(g[2]));
        }
    }

    let dot_gc = dot3(g, c);
    ((v_min - dot_gc).min(0.0), (v_max - dot_gc).max(0.0))
}

/// Trig-free exact extrema `(min_dot, max_dot)` of `g . (x - c)` over a spherical `(phi, lam)` box
/// with `dlon < pi - 1e-12` using precomputed edge `[sin, cos]` values (`hypot` called only on `<0.5%`
/// of cells whose interior contains an extremum).
#[inline]
fn box_grad_extrema_sc(
    g: [f64; 3],
    dot_gc: f64,
    [s_lo, c_lo, s_hi, c_hi]: [f64; 4],
    [sw, cw]: [f64; 2],
    [se, ce]: [f64; 2],
) -> (f64, f64) {
    let gx = g[0];
    let gy = g[1];
    let gz = g[2];
    let hw = gx * cw + gy * sw;
    let he = gx * ce + gy * se;
    let mut h_min = hw.min(he);
    let mut h_max = hw.max(he);

    let c1 = cw * gy - sw * gx;
    let c2 = gx * se - gy * ce;
    if (c1 > 0.0) & (c2 > 0.0) {
        h_max = h_max.max(gx.hypot(gy));
    } else if (c1 < 0.0) & (c2 < 0.0) {
        h_min = h_min.min(-gx.hypot(gy));
    }

    let mut v_max = (h_max * c_lo + gz * s_lo).max(h_max * c_hi + gz * s_hi);
    if (h_max > 0.0) & (gz * c_lo > h_max * s_lo) & (h_max * s_hi > gz * c_hi) {
        v_max = v_max.max(h_max.hypot(gz));
    }

    let mut v_min = (h_min * c_lo + gz * s_lo).min(h_min * c_hi + gz * s_hi);
    if (h_min < 0.0) & (gz * c_lo < h_min * s_lo) & (h_min * s_hi < gz * c_hi) {
        v_min = v_min.min(-(-h_min).hypot(gz));
    }

    ((v_min - dot_gc).min(0.0), (v_max - dot_gc).max(0.0))
}

// ============================================================================
// Source Cell Geometry, Neighbor Topology & Precomputed LS Gradient Weights
// ============================================================================

/// Fixed-capacity stack neighbor list (`<= 8` topological neighbors per cell, zero heap allocs).
#[derive(Debug, Clone, Copy, Default)]
struct NbrSlots {
    ids: [u32; 8],
    len: u8,
}

impl NbrSlots {
    #[inline]
    fn push_unique(&mut self, id: u32) {
        let n = self.len as usize;
        if self.ids[..n].contains(&id) || n >= 8 {
            return;
        }
        self.ids[n] = id;
        self.len = (n + 1) as u8;
    }

    #[inline]
    fn as_slice(&self) -> &[u32] {
        &self.ids[..self.len as usize]
    }
}

type WideCellBounds = ([f64; 2], [f64; 2]);

#[derive(Debug, Clone)]
enum CellBounds2nd {
    Rings {
        row_sc: Vec<[f64; 4]>,
        row_user_off: Vec<u32>,
        row_nloen: Vec<u32>,
        row_edge_off: Vec<u32>,
        lon_reversed: bool,
        cell_row: Vec<u32>,
        edge_sc: Vec<[f64; 2]>,
        wide_cells: HashMap<u32, WideCellBounds>,
    },
    Healpix {
        /// 8 boundary point offsets `(vertex - c_i)` stored in `f32` for compact RAM.
        offsets: Vec<[[f32; 3]; 8]>,
    },
}

#[derive(Debug, Clone)]
struct SourceGeom2nd {
    n_src: usize,
    c_xyz: Vec<[f64; 3]>,
    e1: Vec<[f64; 3]>,
    e2: Vec<[f64; 3]>,
    nbr_ptr: Vec<u32>,
    nbr_idx: Vec<u32>,
    nbr_ab: Vec<[f64; 2]>,
    bounds: CellBounds2nd,
}

impl SourceGeom2nd {
    fn from_ring_desc(desc: &RingGridDesc) -> Self {
        let n_src = desc.npoints;
        let par = should_parallelize(n_src);
        let lon_reversed = matches!(
            desc.lon_spec,
            RingLonSpec::Explicit {
                lon_reversed: true,
                ..
            }
        );

        struct RowGeomOut {
            row_sc: [f64; 4],
            edges_sc: Vec<[f64; 2]>,
            lams_mid: Vec<f64>,
            c_xyz_user: Vec<[f64; 3]>,
            wide: Vec<(u32, WideCellBounds)>,
        }

        let eval_row_geom = |r: usize| -> RowGeomOut {
            let zh = desc.z_hi[r];
            let zl = desc.z_lo[r];
            let phi_lo = desc.phi_lo[r];
            let phi_hi = desc.phi_hi[r];
            let dz = band_dz(phi_lo, phi_hi);
            let ic = band_integral_cos_z(phi_lo, phi_hi);
            let iz = 0.5 * dz * (zh + zl);
            let row_sc = [
                zl.clamp(-1.0, 1.0),
                (1.0 - zl * zl).max(0.0).sqrt(),
                zh.clamp(-1.0, 1.0),
                (1.0 - zh * zh).max(0.0).sqrt(),
            ];
            let n = desc.nloen[r];
            let off = desc.user_row_offsets[r];

            let mut edges_sc = Vec::with_capacity(n + 1);
            let mut lams_mid = match &desc.lon_spec {
                RingLonSpec::Explicit { .. } => Vec::with_capacity(n),
                RingLonSpec::UniformPeriodic { .. } => Vec::new(),
            };
            let mut c_xyz_user = vec![[0.0_f64; 3]; n];
            let mut wide = Vec::new();

            match &desc.lon_spec {
                RingLonSpec::UniformPeriodic { lon0_rad } => {
                    let dlon = TWO_PI / (n as f64);
                    for c in 0..n {
                        let w = *lon0_rad + (c as f64 - 0.5) * dlon;
                        let (sw, cw) = w.sin_cos();
                        edges_sc.push([sw, cw]);
                    }
                    edges_sc.push(edges_sc[0]);
                    let inv_area = 1.0 / (dz * dlon);
                    let cz = iz * dlon * inv_area;
                    for c_int in 0..n {
                        let [sw, cw] = edges_sc[c_int];
                        let [se, ce] = edges_sc[c_int + 1];
                        let cx = ic * (se - sw) * inv_area;
                        let cy = ic * (cw - ce) * inv_area;
                        c_xyz_user[c_int] = [cx, cy, cz];
                        if dlon >= PI - 1.0e-12 {
                            let w = *lon0_rad + (c_int as f64 - 0.5) * dlon;
                            wide.push(((off + c_int) as u32, ([phi_lo, phi_hi], [w, w + dlon])));
                        }
                    }
                }
                RingLonSpec::Explicit { edges_rad, .. } => {
                    for k in 0..=n {
                        let (sk, ck) = edges_rad[k].sin_cos();
                        edges_sc.push([sk, ck]);
                    }
                    for c_int in 0..n {
                        let w = edges_rad[c_int];
                        let e = edges_rad[c_int + 1];
                        let dlon = e - w;
                        let area = dz * dlon;
                        let [sw, cw] = edges_sc[c_int];
                        let [se, ce] = edges_sc[c_int + 1];
                        let cx = ic * (se - sw) / area;
                        let cy = ic * (cw - ce) / area;
                        let cz = iz * dlon / area;
                        let c_user = if lon_reversed { n - 1 - c_int } else { c_int };
                        c_xyz_user[c_user] = [cx, cy, cz];
                        lams_mid.push(0.5 * (w + e));
                        if dlon >= PI - 1.0e-12 {
                            wide.push(((off + c_user) as u32, ([phi_lo, phi_hi], [w, e])));
                        }
                    }
                }
            }

            RowGeomOut {
                row_sc,
                edges_sc,
                lams_mid,
                c_xyz_user,
                wide,
            }
        };

        let row_geoms: Vec<RowGeomOut> = if par {
            par_map_collect(desc.nlat, 1, true, &eval_row_geom)
        } else {
            (0..desc.nlat).map(eval_row_geom).collect()
        };

        let mut c_xyz = vec![[0.0_f64; 3]; n_src];
        let mut cell_row = vec![0_u32; n_src];
        let mut row_sc = Vec::with_capacity(desc.nlat);
        let mut row_user_off = Vec::with_capacity(desc.nlat);
        let mut row_nloen = Vec::with_capacity(desc.nlat);
        let mut row_edge_off = Vec::with_capacity(desc.nlat);
        let mut edge_sc = Vec::with_capacity(n_src + desc.nlat);
        let mut row_lams_mid: Vec<Vec<f64>> =
            Vec::with_capacity(if matches!(desc.lon_spec, RingLonSpec::Explicit { .. }) {
                desc.nlat
            } else {
                0
            });
        let mut wide_cells = HashMap::new();

        for (r, rg) in row_geoms.into_iter().enumerate() {
            let n = desc.nloen[r];
            let off = desc.user_row_offsets[r];
            row_sc.push(rg.row_sc);
            row_user_off.push(off as u32);
            row_nloen.push(n as u32);
            row_edge_off.push(edge_sc.len() as u32);
            edge_sc.extend_from_slice(&rg.edges_sc);
            c_xyz[off..off + n].copy_from_slice(&rg.c_xyz_user);
            cell_row[off..off + n].fill(r as u32);
            if matches!(desc.lon_spec, RingLonSpec::Explicit { .. }) {
                row_lams_mid.push(rg.lams_mid);
            }
            for (u_idx, bounds) in rg.wide {
                wide_cells.insert(u_idx, bounds);
            }
        }

        let is_periodic_lon = match &desc.lon_spec {
            RingLonSpec::UniformPeriodic { .. } => true,
            RingLonSpec::Explicit { edges_rad, .. } => {
                matches!(
                    (edges_rad.first(), edges_rad.last()),
                    (Some(&first), Some(&last))
                        if ((last - first) - TWO_PI).abs() <= runtime_config::mir_351_tol_rad()
                )
            }
        };
        let touches_np = is_periodic_lon && desc.z_hi[0] >= 1.0 - 1.0e-7;
        let touches_sp = is_periodic_lon && desc.z_lo[desc.nlat - 1] <= -1.0 + 1.0e-7;

        let closest_col_on_row = |target_row: usize, lam: f64| -> usize {
            let n = desc.nloen[target_row];
            match &desc.lon_spec {
                RingLonSpec::UniformPeriodic { lon0_rad } => {
                    let dlon = TWO_PI / (n as f64);
                    let k = ((lam - *lon0_rad) / dlon).round() as isize;
                    k.rem_euclid(n as isize) as usize
                }
                RingLonSpec::Explicit { .. } => {
                    let mids = &row_lams_mid[target_row];
                    let mut best_c = 0_usize;
                    let mut best_d = f64::INFINITY;
                    for (c, &m) in mids.iter().enumerate() {
                        let d = if is_periodic_lon {
                            let raw = (m - lam).rem_euclid(TWO_PI);
                            raw.min(TWO_PI - raw)
                        } else {
                            (m - lam).abs()
                        };
                        if d < best_d {
                            best_d = d;
                            best_c = c;
                        }
                    }
                    best_c
                }
            }
        };

        let eval_row_nbrs = |r: usize| -> (usize, Vec<NbrSlots>) {
            let n = desc.nloen[r];
            let off = desc.user_row_offsets[r];
            let mut row_nbrs = vec![NbrSlots::default(); n];
            let row_dlon = TWO_PI / (n as f64);

            for c_int in 0..n {
                let c_user = if lon_reversed { n - 1 - c_int } else { c_int };
                let self_idx = (off + c_user) as u32;
                let lam_c = match &desc.lon_spec {
                    RingLonSpec::UniformPeriodic { lon0_rad } => {
                        *lon0_rad + (c_int as f64) * row_dlon
                    }
                    RingLonSpec::Explicit { .. } => row_lams_mid[r][c_int],
                };
                let mut slots = NbrSlots::default();

                let mut push_cell = |tr: usize, tc_isize: isize| {
                    let tn = desc.nloen[tr];
                    let tc = if is_periodic_lon {
                        tc_isize.rem_euclid(tn as isize) as usize
                    } else if tc_isize >= 0 && (tc_isize as usize) < tn {
                        tc_isize as usize
                    } else {
                        return;
                    };
                    let tc_user = if lon_reversed { tn - 1 - tc } else { tc };
                    let cand = (desc.user_row_offsets[tr] + tc_user) as u32;
                    if cand != self_idx {
                        slots.push_unique(cand);
                    }
                };

                // Same row E/W
                push_cell(r, c_int as isize - 1);
                push_cell(r, c_int as isize + 1);

                // North row (or across North Pole)
                if r > 0 {
                    let c_mid = closest_col_on_row(r - 1, lam_c) as isize;
                    push_cell(r - 1, c_mid - 1);
                    push_cell(r - 1, c_mid);
                    push_cell(r - 1, c_mid + 1);
                } else if touches_np && n >= 2 {
                    let c_anti = closest_col_on_row(0, lam_c + PI) as isize;
                    push_cell(0, c_anti);
                }

                // South row (or across South Pole)
                if r + 1 < desc.nlat {
                    let c_mid = closest_col_on_row(r + 1, lam_c) as isize;
                    push_cell(r + 1, c_mid - 1);
                    push_cell(r + 1, c_mid);
                    push_cell(r + 1, c_mid + 1);
                } else if touches_sp && n >= 2 {
                    let last = desc.nlat - 1;
                    let c_anti = closest_col_on_row(last, lam_c + PI) as isize;
                    push_cell(last, c_anti);
                }

                row_nbrs[c_user] = slots;
            }
            (off, row_nbrs)
        };

        let nbr_rows: Vec<(usize, Vec<NbrSlots>)> = if par {
            par_map_collect(desc.nlat, 1, true, &eval_row_nbrs)
        } else {
            (0..desc.nlat).map(eval_row_nbrs).collect()
        };
        let mut nbr_slots = vec![NbrSlots::default(); n_src];
        for (off, row_nbrs) in nbr_rows {
            let n = row_nbrs.len();
            nbr_slots[off..off + n].copy_from_slice(&row_nbrs);
        }

        Self::finalize_from_nbrs(
            n_src,
            c_xyz,
            nbr_slots,
            CellBounds2nd::Rings {
                row_sc,
                row_user_off,
                row_nloen,
                row_edge_off,
                lon_reversed,
                cell_row,
                edge_sc,
                wide_cells,
            },
        )
    }

    fn from_healpix(hp: HealpixGridSpec) -> Self {
        let n_src = hp.npoints;
        let is_nested = hp.order == HealpixOrder::Nested;
        let k_shift = hp.nside.trailing_zeros();

        let mut c_xyz = vec![[0.0_f64; 3]; n_src];
        let mut ring_c_xyz = vec![[0.0_f64; 3]; n_src];
        let mut ring_user_idx = vec![0_u32; n_src];
        let mut offsets = vec![[[0.0_f32; 3]; 8]; n_src];

        type RingGeomEntry = (usize, u32, [f64; 3], [[f32; 3]; 8]);
        let eval_ring_geom = |j: usize| -> Vec<RingGeomEntry> {
            let start = hp.ring_offset(j);
            let n_pix = hp.ring_nlon(j);
            let mut out = Vec::with_capacity(n_pix);
            for k_lon in 0..n_pix {
                let rpix = start + k_lon;
                let (face, ix, iy) = healpix_ring_j_k_to_fij(hp, j, k_lon);
                let user_idx = if is_nested {
                    hp_fij_to_nest(face, ix, iy, k_shift) as u32
                } else {
                    rpix as u32
                };
                let pix = HealpixAnalyticPixel::from_fij(hp.nside, face, ix, iy);
                let (area, j_vec) = integrate_healpix_pixel_moments(hp.nside, &pix);
                let c = if area > 0.0 {
                    [j_vec[0] / area, j_vec[1] / area, j_vec[2] / area]
                } else {
                    let (_, _, lat, lon) = hp.ring_pix_coords(rpix);
                    latlon_to_unit_xyz(lat, lon)
                };
                let bpts = healpix_pixel_boundary_points(hp, rpix, face, ix, iy, &pix);
                let mut rel = [[0.0_f32; 3]; 8];
                for (slot, &bp) in bpts.iter().enumerate() {
                    rel[slot] = [
                        (bp[0] - c[0]) as f32,
                        (bp[1] - c[1]) as f32,
                        (bp[2] - c[2]) as f32,
                    ];
                }
                out.push((rpix, user_idx, c, rel));
            }
            out
        };

        let ring_results: Vec<_> = if should_parallelize(n_src) {
            par_map_collect(hp.nrings, 1, true, &eval_ring_geom)
        } else {
            (0..hp.nrings).map(eval_ring_geom).collect()
        };
        for chunk in ring_results {
            for (rpix, u_idx, c, rel) in chunk {
                ring_c_xyz[rpix] = c;
                ring_user_idx[rpix] = u_idx;
                c_xyz[u_idx as usize] = c;
                offsets[u_idx as usize] = rel;
            }
        }

        // Find 7-8 topological neighbors on HEALPix via O(1) ring-window search
        let eval_ring_nbrs = |j: usize| -> Vec<(u32, NbrSlots)> {
            let start = hp.ring_offset(j);
            let n_pix = hp.ring_nlon(j);
            let jr_lo = if hp.nside == 1 {
                0
            } else {
                j.saturating_sub(2)
            };
            let jr_hi = if hp.nside == 1 {
                hp.nrings - 1
            } else {
                (j + 2).min(hp.nrings - 1)
            };
            let mut out = Vec::with_capacity(n_pix);
            let mut cands: Vec<(f64, u32)> = Vec::with_capacity(32);

            for k_lon in 0..n_pix {
                let rpix = start + k_lon;
                let self_u = ring_user_idx[rpix];
                let ci = ring_c_xyz[rpix];
                let lam_i = hp.ring_lon0_rad(j) + (k_lon as f64) * hp.ring_dlon_rad(j);
                cands.clear();

                for jr in jr_lo..=jr_hi {
                    let r_start = hp.ring_offset(jr);
                    let r_n = hp.ring_nlon(jr);
                    if r_n <= 9 {
                        for kc in 0..r_n {
                            let rp2 = r_start + kc;
                            let u2 = ring_user_idx[rp2];
                            if u2 != self_u {
                                cands.push((dist2_xyz(ci, ring_c_xyz[rp2]), u2));
                            }
                        }
                    } else {
                        let dlon_r = hp.ring_dlon_rad(jr);
                        let lon0_r = hp.ring_lon0_rad(jr);
                        let k_center = ((lam_i - lon0_r) / dlon_r).round() as isize;
                        for dk in -3..=3_isize {
                            let kc = (k_center + dk).rem_euclid(r_n as isize) as usize;
                            let rp2 = r_start + kc;
                            let u2 = ring_user_idx[rp2];
                            if u2 != self_u {
                                cands.push((dist2_xyz(ci, ring_c_xyz[rp2]), u2));
                            }
                        }
                    }
                }
                cands.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
                cands.dedup_by_key(|a| a.1);
                let min_d2 = cands.first().map_or(0.0, |x| x.0);
                let d2_cutoff = min_d2 * 2.85;
                let mut slots = NbrSlots::default();
                for &(d2, u2) in cands.iter().take(8) {
                    if (slots.len as usize) < 4 || d2 <= d2_cutoff {
                        slots.push_unique(u2);
                    }
                }
                out.push((self_u, slots));
            }
            out
        };

        let nbr_results: Vec<_> = if should_parallelize(n_src) {
            par_map_collect(hp.nrings, 1, true, &eval_ring_nbrs)
        } else {
            (0..hp.nrings).map(eval_ring_nbrs).collect()
        };
        let mut nbr_slots = vec![NbrSlots::default(); n_src];
        for chunk in nbr_results {
            for (u_idx, slots) in chunk {
                nbr_slots[u_idx as usize] = slots;
            }
        }

        Self::finalize_from_nbrs(n_src, c_xyz, nbr_slots, CellBounds2nd::Healpix { offsets })
    }

    fn finalize_from_nbrs(
        n_src: usize,
        c_xyz: Vec<[f64; 3]>,
        nbr_slots: Vec<NbrSlots>,
        bounds: CellBounds2nd,
    ) -> Self {
        let mut e1 = vec![[0.0_f64; 3]; n_src];
        let mut e2 = vec![[0.0_f64; 3]; n_src];
        let mut nbr_ptr = Vec::with_capacity(n_src + 1);
        nbr_ptr.push(0_u32);
        let mut acc = 0_u32;
        for slot in &nbr_slots {
            acc += slot.len as u32;
            nbr_ptr.push(acc);
        }
        let total_nbrs = acc as usize;
        let mut nbr_idx = vec![0_u32; total_nbrs];
        let mut nbr_ab = vec![[0.0_f64; 2]; total_nbrs];

        let eval_cell_weights = |i: usize,
                                 e1_dst: &mut [f64; 3],
                                 e2_dst: &mut [f64; 3],
                                 idx_dst: &mut [u32],
                                 ab_dst: &mut [[f64; 2]]| {
            let ci = c_xyz[i];
            let (t1, t2) = tangent_basis(ci);
            *e1_dst = t1;
            *e2_dst = t2;
            let nbrs = nbr_slots[i].as_slice();
            let mut suu = 0.0_f64;
            let mut suv = 0.0_f64;
            let mut svv = 0.0_f64;
            let mut uvs: [([f64; 2], f64); 8] = [([0.0, 0.0], 0.0); 8];
            for (k_slot, &nb) in nbrs.iter().enumerate() {
                let dc = sub3(c_xyz[nb as usize], ci);
                let u = dot3(dc, t1);
                let v = dot3(dc, t2);
                let d2 = u * u + v * v;
                let w = if d2 > 1.0e-30 { 1.0 / d2 } else { 0.0 };
                suu += w * u * u;
                suv += w * u * v;
                svv += w * v * v;
                uvs[k_slot] = ([u, v], w);
            }
            let det = suu * svv - suv * suv;
            let inv_1d = if suu + svv > 1.0e-30 {
                1.0 / (suu + svv)
            } else {
                0.0
            };
            let full_2d = det > 1.0e-12 * (suu * svv).max(1.0e-30);
            for (k_slot, &nb) in nbrs.iter().enumerate() {
                let ([u, v], w) = uvs[k_slot];
                let (alpha, beta) = if full_2d {
                    let inv_det = 1.0 / det;
                    (
                        (svv * (w * u) - suv * (w * v)) * inv_det,
                        (suu * (w * v) - suv * (w * u)) * inv_det,
                    )
                } else {
                    (w * u * inv_1d, w * v * inv_1d)
                };
                idx_dst[k_slot] = nb;
                ab_dst[k_slot] = [alpha, beta];
            }
        };

        if should_parallelize(n_src) {
            let n_chunks = n_src.div_ceil(TARGET_TILE_SIZE);
            let mut chunk_jobs = Vec::with_capacity(n_chunks);
            let mut e1_rem = e1.as_mut_slice();
            let mut e2_rem = e2.as_mut_slice();
            let mut idx_rem = nbr_idx.as_mut_slice();
            let mut ab_rem = nbr_ab.as_mut_slice();
            for c_idx in 0..n_chunks {
                let base = c_idx * TARGET_TILE_SIZE;
                let end = (base + TARGET_TILE_SIZE).min(n_src);
                let cell_cnt = end - base;
                let edge_cnt = (nbr_ptr[end] - nbr_ptr[base]) as usize;
                let (e1_c, e1_t) = e1_rem.split_at_mut(cell_cnt);
                let (e2_c, e2_t) = e2_rem.split_at_mut(cell_cnt);
                let (idx_c, idx_t) = idx_rem.split_at_mut(edge_cnt);
                let (ab_c, ab_t) = ab_rem.split_at_mut(edge_cnt);
                e1_rem = e1_t;
                e2_rem = e2_t;
                idx_rem = idx_t;
                ab_rem = ab_t;
                chunk_jobs.push((base, e1_c, e2_c, idx_c, ab_c));
            }
            par_for_each_vec(chunk_jobs, true, |(base, e1_c, e2_c, idx_c, ab_c)| {
                let mut edge_off = 0_usize;
                for k in 0..e1_c.len() {
                    let i = base + k;
                    let cnt = nbr_slots[i].len as usize;
                    eval_cell_weights(
                        i,
                        &mut e1_c[k],
                        &mut e2_c[k],
                        &mut idx_c[edge_off..edge_off + cnt],
                        &mut ab_c[edge_off..edge_off + cnt],
                    );
                    edge_off += cnt;
                }
            });
        } else {
            for i in 0..n_src {
                let start = nbr_ptr[i] as usize;
                let end = nbr_ptr[i + 1] as usize;
                eval_cell_weights(
                    i,
                    &mut e1[i],
                    &mut e2[i],
                    &mut nbr_idx[start..end],
                    &mut nbr_ab[start..end],
                );
            }
        }

        Self {
            n_src,
            c_xyz,
            e1,
            e2,
            nbr_ptr,
            nbr_idx,
            nbr_ab,
            bounds,
        }
    }

    /// Compute `[a_or_f, gx, gy, gz]` per source cell (`store_intercept = true` stores
    /// `a_i = f_i - g_i . c_i` for `SeparableRings`, `false` stores `f_i` directly for `SparseCsr` / `Quadtree`).
    fn compute_coeffs<T: FullposFloat>(
        &self,
        src: &[T],
        src_mask: Option<&[bool]>,
        limiter: SlopeLimiter,
        store_intercept: bool,
        out_coeffs: &mut [[f64; 4]],
        par: bool,
    ) {
        debug_assert_eq!(out_coeffs.len(), self.n_src);
        let all_finite = src_mask.is_none() && src.iter().all(|v| v.is_finite());

        let eval_cell = |i: usize, slot: &mut [f64; 4]| {
            let valid_i = src_mask.is_none_or(|m| m[i]);
            let fi = src[i].to_f64();
            if !valid_i || !fi.is_finite() {
                *slot = [0.0; 4];
                return;
            }
            let start = self.nbr_ptr[i] as usize;
            let end = self.nbr_ptr[i + 1] as usize;
            let mut f_min = fi;
            let mut f_max = fi;
            let mut g1 = 0.0_f64;
            let mut g2 = 0.0_f64;

            if all_finite {
                for k in start..end {
                    let fk = src[self.nbr_idx[k] as usize].to_f64();
                    if fk < f_min {
                        f_min = fk;
                    }
                    if fk > f_max {
                        f_max = fk;
                    }
                    let df = fk - fi;
                    let ab = self.nbr_ab[k];
                    g1 += ab[0] * df;
                    g2 += ab[1] * df;
                }
            } else {
                let mut all_nbrs_valid = true;
                for k in start..end {
                    let nb = self.nbr_idx[k] as usize;
                    if src_mask.is_some_and(|m| !m[nb]) {
                        all_nbrs_valid = false;
                        break;
                    }
                    let fk = src[nb].to_f64();
                    if !fk.is_finite() {
                        all_nbrs_valid = false;
                        break;
                    }
                    if fk < f_min {
                        f_min = fk;
                    }
                    if fk > f_max {
                        f_max = fk;
                    }
                    let df = fk - fi;
                    let ab = self.nbr_ab[k];
                    g1 += ab[0] * df;
                    g2 += ab[1] * df;
                }
                if !all_nbrs_valid {
                    (g1, g2, f_min, f_max) =
                        self.masked_ls_gradient(i, fi, start, end, src, src_mask);
                }
            }

            let t1 = self.e1[i];
            let t2 = self.e2[i];
            let mut gx = g1 * t1[0] + g2 * t2[0];
            let mut gy = g1 * t1[1] + g2 * t2[1];
            let mut gz = g1 * t1[2] + g2 * t2[2];
            let ci = if store_intercept || limiter == SlopeLimiter::BarthJespersen {
                self.c_xyz[i]
            } else {
                [0.0; 3]
            };
            let mut dot_gc = if store_intercept || limiter == SlopeLimiter::BarthJespersen {
                gx * ci[0] + gy * ci[1] + gz * ci[2]
            } else {
                0.0
            };

            if limiter == SlopeLimiter::BarthJespersen && (gx != 0.0 || gy != 0.0 || gz != 0.0) {
                let (d_min, d_max) = match &self.bounds {
                    CellBounds2nd::Rings {
                        row_sc,
                        row_user_off,
                        row_nloen,
                        row_edge_off,
                        lon_reversed,
                        cell_row,
                        edge_sc,
                        wide_cells,
                    } => {
                        if let Some(&([phi_lo, phi_hi], [lam_w, lam_e])) = if wide_cells.is_empty()
                        {
                            None
                        } else {
                            wide_cells.get(&(i as u32))
                        } {
                            box_grad_extrema([gx, gy, gz], ci, phi_lo, phi_hi, lam_w, lam_e)
                        } else {
                            let r = cell_row[i] as usize;
                            let c_user = i - row_user_off[r] as usize;
                            let c_int = if *lon_reversed {
                                row_nloen[r] as usize - 1 - c_user
                            } else {
                                c_user
                            };
                            let e_idx = row_edge_off[r] as usize + c_int;
                            box_grad_extrema_sc(
                                [gx, gy, gz],
                                dot_gc,
                                row_sc[r],
                                edge_sc[e_idx],
                                edge_sc[e_idx + 1],
                            )
                        }
                    }
                    CellBounds2nd::Healpix { offsets } => {
                        let mut d_lo = 0.0_f64;
                        let mut d_hi = 0.0_f64;
                        for &off in &offsets[i] {
                            let val =
                                gx * (off[0] as f64) + gy * (off[1] as f64) + gz * (off[2] as f64);
                            if val < d_lo {
                                d_lo = val;
                            }
                            if val > d_hi {
                                d_hi = val;
                            }
                        }
                        (d_lo, d_hi)
                    }
                };
                let tol = 1.0e-30 * (fi.abs() + 1.0);
                let mut alpha = 1.0_f64;
                if d_max > tol {
                    alpha = alpha.min(((f_max - fi) / d_max).max(0.0));
                }
                if d_min < -tol {
                    alpha = alpha.min(((f_min - fi) / d_min).max(0.0));
                }
                if matches!(self.bounds, CellBounds2nd::Healpix { .. }) && alpha < 1.0 {
                    //Tiny safety margin covers f32 corner offset rounding without losing monotonicity.
                    alpha *= 1.0 - 1.0e-6;
                }
                gx *= alpha;
                gy *= alpha;
                gz *= alpha;
                dot_gc *= alpha;
            }

            let c0 = if store_intercept { fi - dot_gc } else { fi };
            *slot = [c0, gx, gy, gz];
        };

        if par && should_parallelize(self.n_src) {
            par_chunks_mut(out_coeffs, TARGET_TILE_SIZE, true, |base, chunk| {
                for (k, slot) in chunk.iter_mut().enumerate() {
                    eval_cell(base + k, slot);
                }
            });
        } else {
            for (i, slot) in out_coeffs.iter_mut().enumerate() {
                eval_cell(i, slot);
            }
        }
    }

    #[cold]
    #[inline(never)]
    fn masked_ls_gradient<T: FullposFloat>(
        &self,
        i: usize,
        fi: f64,
        start: usize,
        end: usize,
        src: &[T],
        src_mask: Option<&[bool]>,
    ) -> (f64, f64, f64, f64) {
        let ci = self.c_xyz[i];
        let t1 = self.e1[i];
        let t2 = self.e2[i];
        let mut f_min = fi;
        let mut f_max = fi;
        let mut suu = 0.0_f64;
        let mut suv = 0.0_f64;
        let mut svv = 0.0_f64;
        let mut r1 = 0.0_f64;
        let mut r2 = 0.0_f64;
        let mut n_valid = 0_usize;

        for k in start..end {
            let nb = self.nbr_idx[k] as usize;
            if src_mask.is_some_and(|m| !m[nb]) {
                continue;
            }
            let fk = src[nb].to_f64();
            if !fk.is_finite() {
                continue;
            }
            n_valid += 1;
            if fk < f_min {
                f_min = fk;
            }
            if fk > f_max {
                f_max = fk;
            }
            let dc = sub3(self.c_xyz[nb], ci);
            let u = dot3(dc, t1);
            let v = dot3(dc, t2);
            let d2 = u * u + v * v;
            let w = if d2 > 1.0e-30 { 1.0 / d2 } else { 0.0 };
            let df = fk - fi;
            suu += w * u * u;
            suv += w * u * v;
            svv += w * v * v;
            r1 += w * u * df;
            r2 += w * v * df;
        }
        if n_valid == 0 {
            return (0.0, 0.0, f_min, f_max);
        }
        let det = suu * svv - suv * suv;
        if n_valid >= 2 && det > 1.0e-12 * (suu * svv).max(1.0e-30) {
            let inv_det = 1.0 / det;
            (
                (svv * r1 - suv * r2) * inv_det,
                (suu * r2 - suv * r1) * inv_det,
                f_min,
                f_max,
            )
        } else if suu + svv > 1.0e-30 {
            let inv = 1.0 / (suu + svv);
            (r1 * inv, r2 * inv, f_min, f_max)
        } else {
            (0.0, 0.0, f_min, f_max)
        }
    }
}

// ============================================================================
// HEALPix Analytical First-Moment Integrals & Boundary Points
// ============================================================================

#[inline]
fn hp_half_z_and_rho(ns_f: f64, half: HealpixAnalyticHalf, s: f64) -> (f64, f64, f64, f64) {
    match half {
        HealpixAnalyticHalf::NorthCap { r_tip, sign, .. } => {
            let r = r_tip + sign * s;
            let r2_term = (r * r) / (3.0 * ns_f * ns_f);
            let z = 1.0 - r2_term;
            let rho = (r / (3.0_f64.sqrt() * ns_f)) * (2.0 - r2_term).max(0.0).sqrt();
            let dz_ds = (2.0 / (3.0 * ns_f * ns_f)) * r;
            (r, z, rho, dz_ds)
        }
        HealpixAnalyticHalf::SouthCap { m_tip, sign, .. } => {
            let m = m_tip + sign * s;
            let m2_term = (m * m) / (3.0 * ns_f * ns_f);
            let z = -1.0 + m2_term;
            let rho = (m / (3.0_f64.sqrt() * ns_f)) * (2.0 - m2_term).max(0.0).sqrt();
            let dz_ds = (2.0 / (3.0 * ns_f * ns_f)) * m;
            (m, z, rho, dz_ds)
        }
        HealpixAnalyticHalf::Equatorial { r_tip, sign, .. } => {
            let r = r_tip + sign * s;
            let z = (2.0 / (3.0 * ns_f)) * (2.0 * ns_f - r);
            let rho = (1.0 - z * z).max(0.0).sqrt();
            let dz_ds = 2.0 / (3.0 * ns_f);
            (r, z, rho, dz_ds)
        }
    }
}

#[inline]
fn hp_half_lon_interval(half: HealpixAnalyticHalf, s: f64, r: f64) -> (f64, f64) {
    match half {
        HealpixAnalyticHalf::NorthCap {
            lam_tip, k_w, k_e, ..
        }
        | HealpixAnalyticHalf::SouthCap {
            lam_tip, k_w, k_e, ..
        } => {
            if r > 1.0e-15 {
                (lam_tip + (k_w * s) / r, lam_tip + (k_e * s) / r)
            } else {
                (lam_tip - 0.25 * PI, lam_tip + 0.25 * PI)
            }
        }
        HealpixAnalyticHalf::Equatorial { lam_tip, step, .. } => {
            (lam_tip - step * s, lam_tip + step * s)
        }
    }
}

fn integrate_healpix_pixel_moments(ns: usize, pix: &HealpixAnalyticPixel) -> (f64, [f64; 3]) {
    let ns_f = ns as f64;
    let mut area = 0.0_f64;
    let mut jx = 0.0_f64;
    let mut jy = 0.0_f64;
    let mut jz = 0.0_f64;

    for &half in &pix.halves {
        for q in 0..4 {
            let s = 0.5 * (1.0 + GL4_NODES[q]);
            let w_q = 0.5 * GL4_WEIGHTS[q];
            let (r, z, rho, dz_ds) = hp_half_z_and_rho(ns_f, half, s);
            let (lam_lo, lam_hi) = hp_half_lon_interval(half, s, r);
            let dlam = lam_hi - lam_lo;
            let da = w_q * dz_ds * dlam;
            let (s_lo, c_lo) = lam_lo.sin_cos();
            let (s_hi, c_hi) = lam_hi.sin_cos();
            area += da;
            jx += w_q * dz_ds * rho * (s_hi - s_lo);
            jy += w_q * dz_ds * rho * (c_lo - c_hi);
            jz += da * z;
        }
    }
    (area, [jx, jy, jz])
}

fn healpix_pixel_boundary_points(
    hp: HealpixGridSpec,
    rpix: usize,
    face: usize,
    ix: usize,
    iy: usize,
    pix: &HealpixAnalyticPixel,
) -> [[f64; 3]; 8] {
    let ns = hp.nside;
    let ns_f = ns as f64;
    let jr_n = ((face >> 2) + 2) * ns - (ix + 1) - (iy + 1);
    let jr_s = ((face >> 2) + 2) * ns - ix - iy;

    let corners_zl = hp.pixel_corners_z_lon_ring(rpix);
    let mut pts = [[0.0_f64; 3]; 8];
    for (idx, &(z, lam)) in corners_zl.iter().enumerate() {
        let zc = z.clamp(-1.0, 1.0);
        let rho = (1.0 - zc * zc).max(0.0).sqrt();
        let (sl, cl) = lam.sin_cos();
        pts[idx] = [rho * cl, rho * sl, zc];
    }
    if jr_n == 0 {
        pts[0] = [0.0, 0.0, 1.0];
    }
    if jr_s == 4 * ns {
        pts[2] = [0.0, 0.0, -1.0];
    }

    // Add 4 edge midpoints at s = 0.5 along top/bottom west & east boundaries
    let mut slot = 4_usize;
    for &half in &pix.halves {
        let (r, z, rho, _) = hp_half_z_and_rho(ns_f, half, 0.5);
        let (lw, le) = hp_half_lon_interval(half, 0.5, r);
        for &lam in &[lw, le] {
            let (sl, cl) = lam.sin_cos();
            pts[slot] = [rho * cl, rho * sl, z];
            slot += 1;
        }
    }
    pts
}

#[derive(Clone, Copy)]
enum ClippedHpHalf2nd {
    Polar {
        s0: f64,
        s1: f64,
        r_tip: f64,
        sign: f64,
        z_sign: f64,
        ns_f: f64,
        two_over_3n2: f64,
        lam_tip: f64,
        k_w: f64,
        k_e: f64,
    },
    Equatorial {
        s0: f64,
        s1: f64,
        r_tip: f64,
        sign: f64,
        ns_f: f64,
        two_over_3n: f64,
        lam_tip: f64,
        step: f64,
        inv_step: f64,
    },
}

impl ClippedHpHalf2nd {
    #[inline]
    fn clip_band(
        half: HealpixAnalyticHalf,
        band: RingBandR,
        ns_f: f64,
        two_over_3n2: f64,
        two_over_3n: f64,
        inv_step: f64,
    ) -> Option<Self> {
        match half {
            HealpixAnalyticHalf::NorthCap {
                r_tip,
                sign,
                lam_tip,
                k_w,
                k_e,
            } => {
                let (s0, s1) = HealpixAnalyticHalf::clip_s_interval(
                    r_tip,
                    sign,
                    band.r_north_hi,
                    band.r_north_lo,
                )?;
                Some(Self::Polar {
                    s0,
                    s1,
                    r_tip,
                    sign,
                    z_sign: 1.0,
                    ns_f,
                    two_over_3n2,
                    lam_tip,
                    k_w,
                    k_e,
                })
            }
            HealpixAnalyticHalf::SouthCap {
                m_tip,
                sign,
                lam_tip,
                k_w,
                k_e,
            } => {
                let (s0, s1) = HealpixAnalyticHalf::clip_s_interval(
                    m_tip,
                    sign,
                    band.m_south_lo,
                    band.m_south_hi,
                )?;
                Some(Self::Polar {
                    s0,
                    s1,
                    r_tip: m_tip,
                    sign,
                    z_sign: -1.0,
                    ns_f,
                    two_over_3n2,
                    lam_tip,
                    k_w,
                    k_e,
                })
            }
            HealpixAnalyticHalf::Equatorial {
                r_tip,
                sign,
                lam_tip,
                step,
            } => {
                let (s0, s1) =
                    HealpixAnalyticHalf::clip_s_interval(r_tip, sign, band.r_eq_hi, band.r_eq_lo)?;
                Some(Self::Equatorial {
                    s0,
                    s1,
                    r_tip,
                    sign,
                    ns_f,
                    two_over_3n,
                    lam_tip,
                    step,
                    inv_step,
                })
            }
        }
    }

    #[inline]
    fn lon_box_area_and_moments(self, cw: f64, ce: f64) -> (f64, [f64; 3]) {
        if ce <= cw {
            return (0.0, [0.0; 3]);
        }
        match self {
            Self::Polar {
                s0,
                s1,
                r_tip,
                sign,
                z_sign,
                ns_f,
                two_over_3n2,
                lam_tip,
                k_w,
                k_e,
            } => {
                let dcw = cw - lam_tip;
                let dce = ce - lam_tip;
                let (pts, n) = polar_lon_breakpoints(s0, s1, r_tip, sign, k_w, k_e, dcw, dce);

                let mut area = 0.0_f64;
                let mut jx = 0.0_f64;
                let mut jy = 0.0_f64;
                let mut jz = 0.0_f64;
                let inv_root3_ns = 1.0 / (3.0_f64.sqrt() * ns_f);
                let inv_3ns2 = 1.0 / (3.0 * ns_f * ns_f);

                for i in 0..n - 1 {
                    let t0 = pts[i];
                    let t1 = pts[i + 1];
                    let ds = t1 - t0;
                    if ds <= 0.0 {
                        continue;
                    }
                    let sm = 0.5 * (t0 + t1);
                    let rm = r_tip + sign * sm;
                    let lo_m = (k_w * sm).max(dcw * rm);
                    let hi_m = (k_e * sm).min(dce * rm);
                    if hi_m <= lo_m {
                        continue;
                    }
                    area += two_over_3n2 * ds * (hi_m - lo_m);

                    let half_ds = 0.5 * ds;
                    for q in 0..4 {
                        let sq = sm + half_ds * GL4_NODES[q];
                        let wq = half_ds * GL4_WEIGHTS[q];
                        let rq = r_tip + sign * sq;
                        if rq <= 0.0 {
                            continue;
                        }
                        let lo = (k_w * sq).max(dcw * rq);
                        let hi = (k_e * sq).min(dce * rq);
                        if hi <= lo {
                            continue;
                        }
                        let lam_lo = lam_tip + lo / rq;
                        let lam_hi = lam_tip + hi / rq;
                        let r2_term = rq * rq * inv_3ns2;
                        let z = z_sign * (1.0 - r2_term);
                        let rho = rq * inv_root3_ns * (2.0 - r2_term).max(0.0).sqrt();
                        let dz_ds_w = two_over_3n2 * rq * wq;
                        let (s_lo, c_lo) = lam_lo.sin_cos();
                        let (s_hi, c_hi) = lam_hi.sin_cos();
                        jx += dz_ds_w * rho * (s_hi - s_lo);
                        jy += dz_ds_w * rho * (c_lo - c_hi);
                        jz += dz_ds_w * (lam_hi - lam_lo) * z;
                    }
                }
                (area, [jx, jy, jz])
            }
            Self::Equatorial {
                s0,
                s1,
                r_tip,
                sign,
                ns_f,
                two_over_3n,
                lam_tip,
                step,
                inv_step,
            } => {
                let dcw = cw - lam_tip;
                let dce = ce - lam_tip;
                let (pts, n) = equatorial_lon_breakpoints(s0, s1, inv_step, dcw, dce);

                let mut area = 0.0_f64;
                let mut jx = 0.0_f64;
                let mut jy = 0.0_f64;
                let mut jz = 0.0_f64;

                for i in 0..n - 1 {
                    let t0 = pts[i];
                    let t1 = pts[i + 1];
                    let ds = t1 - t0;
                    if ds <= 0.0 {
                        continue;
                    }
                    let sm = 0.5 * (t0 + t1);
                    let w_half_m = step * sm;
                    let lo_m = (-w_half_m).max(dcw);
                    let hi_m = w_half_m.min(dce);
                    if hi_m <= lo_m {
                        continue;
                    }
                    area += two_over_3n * ds * (hi_m - lo_m);

                    let half_ds = 0.5 * ds;
                    for q in 0..4 {
                        let sq = sm + half_ds * GL4_NODES[q];
                        let wq = half_ds * GL4_WEIGHTS[q];
                        let w_half = step * sq;
                        let lo = (-w_half).max(dcw);
                        let hi = w_half.min(dce);
                        if hi <= lo {
                            continue;
                        }
                        let lam_lo = lam_tip + lo;
                        let lam_hi = lam_tip + hi;
                        let rq = r_tip + sign * sq;
                        let z = two_over_3n * (2.0 * ns_f - rq);
                        let rho = (1.0 - z * z).max(0.0).sqrt();
                        let dz_ds_w = two_over_3n * wq;
                        let (s_lo, c_lo) = lam_lo.sin_cos();
                        let (s_hi, c_hi) = lam_hi.sin_cos();
                        jx += dz_ds_w * rho * (s_hi - s_lo);
                        jy += dz_ds_w * rho * (c_lo - c_hi);
                        jz += dz_ds_w * (lam_hi - lam_lo) * z;
                    }
                }
                (area, [jx, jy, jz])
            }
        }
    }
}

// ============================================================================
// Fast Path A: Separable O(N) 2nd-Order LatLonRings <-> LatLonRings Engine
// ============================================================================

#[derive(Debug, Clone)]
enum LonTableKind2nd {
    TwoTap {
        c0: Vec<u32>,
        c1: Vec<u32>,
        w0: Vec<f64>,
        w1: Vec<f64>,
        ws0: Vec<f64>,
        ws1: Vec<f64>,
        wc0: Vec<f64>,
        wc1: Vec<f64>,
    },
    Csr {
        col_ptr: Vec<u32>,
        src_col: Vec<u32>,
        w_lon: Vec<f64>,
        w_sin: Vec<f64>,
        w_cos: Vec<f64>,
        tgt_cov_frac: Vec<f64>,
    },
}

#[derive(Debug, Clone)]
struct LonOverlapTable2nd {
    n_tgt_cols: usize,
    full_coverage: bool,
    kind: LonTableKind2nd,
}

#[derive(Debug, Clone)]
struct SepLatTargetRow2nd {
    tgt_user_off: usize,
    n_tgt_cols: usize,
    tgt_lon_reversed: bool,
    /// `(src_row_idx, src_user_off, src_n, dz_ov, ic_ov, iz_ov, lon_table_idx)`.
    overlaps: Vec<(usize, usize, usize, f64, f64, f64, u32)>,
    dz_cov: f64,
    all_tables_full_cov: bool,
}

fn build_lon_overlap_table_2nd(
    src: &RingGridDesc,
    rs: usize,
    tgt: &RingGridDesc,
    rt: usize,
) -> LonOverlapTable2nd {
    let ns = src.nloen[rs];
    let nt = tgt.nloen[rt];
    let src_pieces = build_ring_lon_pieces(src, rs);

    let mut col_ptr: Vec<u32> = Vec::with_capacity(nt + 1);
    let mut src_col = Vec::with_capacity(nt.saturating_mul(2).max(ns));
    let mut w_lon = Vec::with_capacity(nt.saturating_mul(2).max(ns));
    let mut w_sin = Vec::with_capacity(nt.saturating_mul(2).max(ns));
    let mut w_cos = Vec::with_capacity(nt.saturating_mul(2).max(ns));
    let mut tgt_cov_frac = Vec::with_capacity(nt);
    let mut full_coverage = true;
    let mut max_nnz = 0_usize;

    // (src_user, ov_dlon, ov_dsin, ov_dcos)
    let mut row_entries: Vec<(u32, f64, f64, f64)> = Vec::with_capacity(8);
    col_ptr.push(0);
    for ct in 0..nt {
        row_entries.clear();
        let (bw, be, _) = tgt.cell_lon_bounds(rt, ct);
        let width = visit_lon_piece_overlaps(&src_pieces, bw, be, |src_user, l0, l1| {
            let ov = l1 - l0;
            let (s0, c0) = l0.sin_cos();
            let (s1, c1) = l1.sin_cos();
            let ds = s1 - s0;
            let dc = c0 - c1;
            if let Some(last) = row_entries.iter_mut().find(|e| e.0 == src_user) {
                last.1 += ov;
                last.2 += ds;
                last.3 += dc;
            } else {
                row_entries.push((src_user, ov, ds, dc));
            }
        });
        max_nnz = max_nnz.max(row_entries.len());
        let cov: f64 = row_entries.iter().map(|e| e.1).sum();
        let col_full = cov > 0.0 && (cov - width).abs() <= 1.0e-11 * width.max(1.0);
        if !col_full {
            full_coverage = false;
        }
        let denom = if col_full {
            cov
        } else if width > 0.0 {
            width
        } else {
            1.0
        };
        let inv_denom = 1.0 / denom;
        let mut frac_sum = 0.0_f64;
        for &(sc, ov, ds, dc) in &row_entries {
            let w = ov * inv_denom;
            src_col.push(sc);
            w_lon.push(w);
            w_sin.push(ds * inv_denom);
            w_cos.push(dc * inv_denom);
            frac_sum += w;
        }
        col_ptr.push(src_col.len() as u32);
        tgt_cov_frac.push(if col_full { 1.0 } else { frac_sum });
    }

    let kind = if full_coverage && max_nnz <= 2 {
        let mut c0 = Vec::with_capacity(nt);
        let mut c1 = Vec::with_capacity(nt);
        let mut w0 = Vec::with_capacity(nt);
        let mut w1 = Vec::with_capacity(nt);
        let mut ws0 = Vec::with_capacity(nt);
        let mut ws1 = Vec::with_capacity(nt);
        let mut wc0 = Vec::with_capacity(nt);
        let mut wc1 = Vec::with_capacity(nt);
        for ct in 0..nt {
            let start = col_ptr[ct] as usize;
            let end = col_ptr[ct + 1] as usize;
            debug_assert!(end > start && end - start <= 2);
            c0.push(src_col[start]);
            w0.push(w_lon[start]);
            ws0.push(w_sin[start]);
            wc0.push(w_cos[start]);
            if end - start == 1 {
                c1.push(src_col[start]);
                w1.push(0.0);
                ws1.push(0.0);
                wc1.push(0.0);
            } else {
                c1.push(src_col[start + 1]);
                w1.push(w_lon[start + 1]);
                ws1.push(w_sin[start + 1]);
                wc1.push(w_cos[start + 1]);
            }
        }
        LonTableKind2nd::TwoTap {
            c0,
            c1,
            w0,
            w1,
            ws0,
            ws1,
            wc0,
            wc1,
        }
    } else {
        LonTableKind2nd::Csr {
            col_ptr,
            src_col,
            w_lon,
            w_sin,
            w_cos,
            tgt_cov_frac: if full_coverage {
                Vec::new()
            } else {
                tgt_cov_frac
            },
        }
    };

    LonOverlapTable2nd {
        n_tgt_cols: nt,
        full_coverage,
        kind,
    }
}

struct SepRingZonalCache2nd {
    keys: [Option<(usize, u32)>; 2],
    last_used: [u64; 2],
    clock: u64,
    z_a: [Vec<f64>; 2],
    z_xy: [Vec<f64>; 2],
    z_z: [Vec<f64>; 2],
    z_den: [Vec<f64>; 2],
    all_valid: [bool; 2],
}

impl SepRingZonalCache2nd {
    fn new(max_nt: usize) -> Self {
        Self {
            keys: [None; 2],
            last_used: [0; 2],
            clock: 0,
            z_a: [vec![0.0; max_nt], vec![0.0; max_nt]],
            z_xy: [vec![0.0; max_nt], vec![0.0; max_nt]],
            z_z: [vec![0.0; max_nt], vec![0.0; max_nt]],
            z_den: [vec![0.0; max_nt], vec![0.0; max_nt]],
            all_valid: [false; 2],
        }
    }

    #[inline]
    fn reset(&mut self) {
        self.keys = [None; 2];
        self.last_used = [0; 2];
        self.all_valid = [false; 2];
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn get_or_compute<T: FullposFloat>(
        &mut self,
        src_row_idx: usize,
        src_row: &[T],
        coeff_row: &[[f64; 4]],
        src_mask_row: Option<&[bool]>,
        lon_table_idx: u32,
        table: &LonOverlapTable2nd,
    ) -> (&[f64], &[f64], &[f64], &[f64], bool) {
        self.clock = self.clock.wrapping_add(1);
        let now = self.clock;
        let key = (src_row_idx, lon_table_idx);
        let nt = table.n_tgt_cols;

        if let Some(s) = self.keys.iter().position(|k| *k == Some(key)) {
            self.last_used[s] = now;
            return (
                &self.z_a[s][..nt],
                &self.z_xy[s][..nt],
                &self.z_z[s][..nt],
                &self.z_den[s][..nt],
                self.all_valid[s],
            );
        }

        let slot = if self.last_used[0] <= self.last_used[1] {
            0
        } else {
            1
        };
        self.keys[slot] = Some(key);
        self.last_used[slot] = now;

        let row_valid = src_mask_row.is_none() && src_row.iter().all(|v| v.is_finite());
        self.all_valid[slot] = row_valid;
        let z_a = &mut self.z_a[slot][..nt];
        let z_xy = &mut self.z_xy[slot][..nt];
        let z_z = &mut self.z_z[slot][..nt];
        let z_den = &mut self.z_den[slot][..nt];

        match &table.kind {
            LonTableKind2nd::TwoTap {
                c0,
                c1,
                w0,
                w1,
                ws0,
                ws1,
                wc0,
                wc1,
            } => {
                if row_valid {
                    for ct in 0..nt {
                        let a = coeff_row[c0[ct] as usize];
                        let b = coeff_row[c1[ct] as usize];
                        z_a[ct] = w0[ct] * a[0] + w1[ct] * b[0];
                        z_xy[ct] =
                            ws0[ct] * a[1] + wc0[ct] * a[2] + ws1[ct] * b[1] + wc1[ct] * b[2];
                        z_z[ct] = w0[ct] * a[3] + w1[ct] * b[3];
                    }
                } else {
                    for ct in 0..nt {
                        let mut aa = 0.0_f64;
                        let mut axy = 0.0_f64;
                        let mut az = 0.0_f64;
                        let mut den = 0.0_f64;
                        let i0 = c0[ct] as usize;
                        if src_mask_row.is_none_or(|m| m[i0]) && src_row[i0].is_finite() {
                            let a = coeff_row[i0];
                            let wt0 = w0[ct];
                            aa += wt0 * a[0];
                            axy += ws0[ct] * a[1] + wc0[ct] * a[2];
                            az += wt0 * a[3];
                            den += wt0;
                        }
                        let wt1 = w1[ct];
                        if wt1 > 0.0 {
                            let i1 = c1[ct] as usize;
                            if src_mask_row.is_none_or(|m| m[i1]) && src_row[i1].is_finite() {
                                let b = coeff_row[i1];
                                aa += wt1 * b[0];
                                axy += ws1[ct] * b[1] + wc1[ct] * b[2];
                                az += wt1 * b[3];
                                den += wt1;
                            }
                        }
                        z_a[ct] = aa;
                        z_xy[ct] = axy;
                        z_z[ct] = az;
                        z_den[ct] = den;
                    }
                }
            }
            LonTableKind2nd::Csr {
                col_ptr,
                src_col,
                w_lon,
                w_sin,
                w_cos,
                tgt_cov_frac,
            } => {
                if row_valid {
                    for ct in 0..nt {
                        let start = col_ptr[ct] as usize;
                        let end = col_ptr[ct + 1] as usize;
                        let mut aa = 0.0_f64;
                        let mut axy = 0.0_f64;
                        let mut az = 0.0_f64;
                        for k in start..end {
                            let a = coeff_row[src_col[k] as usize];
                            let w = w_lon[k];
                            aa += w * a[0];
                            axy += w_sin[k] * a[1] + w_cos[k] * a[2];
                            az += w * a[3];
                        }
                        z_a[ct] = aa;
                        z_xy[ct] = axy;
                        z_z[ct] = az;
                    }
                    if !table.full_coverage {
                        z_den.copy_from_slice(&tgt_cov_frac[..nt]);
                    }
                } else {
                    for ct in 0..nt {
                        let start = col_ptr[ct] as usize;
                        let end = col_ptr[ct + 1] as usize;
                        let mut aa = 0.0_f64;
                        let mut axy = 0.0_f64;
                        let mut az = 0.0_f64;
                        let mut den = 0.0_f64;
                        for k in start..end {
                            let c = src_col[k] as usize;
                            if src_mask_row.is_some_and(|m| !m[c]) || !src_row[c].is_finite() {
                                continue;
                            }
                            let a = coeff_row[c];
                            let w = w_lon[k];
                            aa += w * a[0];
                            axy += w_sin[k] * a[1] + w_cos[k] * a[2];
                            az += w * a[3];
                            den += w;
                        }
                        z_a[ct] = aa;
                        z_xy[ct] = axy;
                        z_z[ct] = az;
                        z_den[ct] = den;
                    }
                }
            }
        }

        (
            &self.z_a[slot][..nt],
            &self.z_xy[slot][..nt],
            &self.z_z[slot][..nt],
            &self.z_den[slot][..nt],
            row_valid,
        )
    }
}

struct SepModeScratch2nd {
    best_w: Vec<f64>,
    best_val: Vec<f64>,
    flags: Vec<u8>,
}

impl SepModeScratch2nd {
    fn new(max_nt: usize) -> Self {
        Self {
            best_w: vec![f64::NEG_INFINITY; max_nt],
            best_val: vec![f64::NAN; max_nt],
            flags: vec![0_u8; max_nt],
        }
    }
}

struct SepRingsScratch2nd {
    cache: SepRingZonalCache2nd,
    num_buf: Vec<f64>,
    den_buf: Vec<f64>,
    mode: Option<SepModeScratch2nd>,
}

impl SepRingsScratch2nd {
    fn new(max_nt: usize) -> Self {
        Self {
            cache: SepRingZonalCache2nd::new(max_nt),
            num_buf: vec![0.0_f64; max_nt],
            den_buf: vec![0.0_f64; max_nt],
            mode: None,
        }
    }

    #[inline]
    fn reset_for_field(&mut self) {
        self.cache.reset();
    }

    #[inline]
    fn ensure_mode(&mut self, min_len: usize) -> &mut SepModeScratch2nd {
        let cap = self.num_buf.len().max(min_len);
        let m = self.mode.get_or_insert_with(|| SepModeScratch2nd::new(cap));
        if m.best_w.len() < min_len {
            m.best_w.resize(min_len, f64::NEG_INFINITY);
            m.best_val.resize(min_len, f64::NAN);
            m.flags.resize(min_len, 0);
        }
        m
    }
}

#[inline]
fn sep_cell_valid_val<T: FullposFloat>(
    s_row: &[T],
    m_row: Option<&[bool]>,
    col: usize,
) -> (bool, f64) {
    if m_row.is_some_and(|m| !m[col]) {
        return (false, f64::NAN);
    }
    let v = s_row[col].to_f64();
    if v.is_finite() {
        (true, v)
    } else {
        (false, f64::NAN)
    }
}

#[inline]
fn eval_separable_2nd_row<T: FullposFloat>(
    src: &[T],
    coeffs: &[[f64; 4]],
    src_mask: Option<&[bool]>,
    lon_tables: &[LonOverlapTable2nd],
    row: &SepLatTargetRow2nd,
    out_row: &mut [T],
    scratch: &mut SepRingsScratch2nd,
) -> bool {
    let nt = row.n_tgt_cols;
    if row.overlaps.is_empty() || row.dz_cov <= 0.0 {
        out_row.fill(T::from_f64(f64::NAN));
        return true;
    }

    if row.overlaps.len() == 1 {
        let (rs, s_off, s_n, dz_ov, ic_ov, iz_ov, tab_idx) = row.overlaps[0];
        let s_row = &src[s_off..s_off + s_n];
        let c_row = &coeffs[s_off..s_off + s_n];
        let m_row = src_mask.map(|m| &m[s_off..s_off + s_n]);
        let table = &lon_tables[tab_idx as usize];
        let (z_a, z_xy, z_z, z_den, row_valid) = scratch
            .cache
            .get_or_compute(rs, s_row, c_row, m_row, tab_idx, table);
        let inv_dz = 1.0 / dz_ov;
        if row_valid && table.full_coverage {
            let c_ic = ic_ov * inv_dz;
            let c_iz = iz_ov * inv_dz;
            if row.tgt_lon_reversed {
                for ct in 0..nt {
                    out_row[nt - 1 - ct] = T::from_f64(z_a[ct] + c_ic * z_xy[ct] + c_iz * z_z[ct]);
                }
            } else {
                for ct in 0..nt {
                    out_row[ct] = T::from_f64(z_a[ct] + c_ic * z_xy[ct] + c_iz * z_z[ct]);
                }
            }
        } else if row.tgt_lon_reversed {
            for ct in 0..nt {
                let d = z_den[ct];
                out_row[nt - 1 - ct] = if d > 0.0 {
                    T::from_f64(
                        (dz_ov * z_a[ct] + ic_ov * z_xy[ct] + iz_ov * z_z[ct]) / (dz_ov * d),
                    )
                } else {
                    T::from_f64(f64::NAN)
                };
            }
        } else {
            for ct in 0..nt {
                let d = z_den[ct];
                out_row[ct] = if d > 0.0 {
                    T::from_f64(
                        (dz_ov * z_a[ct] + ic_ov * z_xy[ct] + iz_ov * z_z[ct]) / (dz_ov * d),
                    )
                } else {
                    T::from_f64(f64::NAN)
                };
            }
        }
        return row_valid;
    }

    let num = &mut scratch.num_buf[..nt];
    let den = &mut scratch.den_buf[..nt];
    let mut den_acc = SepRowDenAccum::new(src_mask.is_some(), row.all_tables_full_cov);

    for (ov_idx, &(rs, s_off, s_n, dz_ov, ic_ov, iz_ov, tab_idx)) in row.overlaps.iter().enumerate()
    {
        let s_row = &src[s_off..s_off + s_n];
        let c_row = &coeffs[s_off..s_off + s_n];
        let m_row = src_mask.map(|m| &m[s_off..s_off + s_n]);
        let table = &lon_tables[tab_idx as usize];
        let (z_a, z_xy, z_z, z_den, row_valid) = scratch
            .cache
            .get_or_compute(rs, s_row, c_row, m_row, tab_idx, table);
        den_acc.pre_row(row_valid, den);

        if ov_idx == 0 {
            for ct in 0..nt {
                num[ct] = dz_ov * z_a[ct] + ic_ov * z_xy[ct] + iz_ov * z_z[ct];
            }
        } else {
            for ct in 0..nt {
                num[ct] += dz_ov * z_a[ct] + ic_ov * z_xy[ct] + iz_ov * z_z[ct];
            }
        }

        den_acc.post_row(dz_ov, row_valid, table.full_coverage, z_den, den);
    }

    den_acc.finalize_row(num, den, row.tgt_lon_reversed, out_row)
}

#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn eval_separable_2nd_row_mode_cold<T: FullposFloat>(
    src: &[T],
    coeffs: &[[f64; 4]],
    src_mask: Option<&[bool]>,
    lon_tables: &[LonOverlapTable2nd],
    row: &SepLatTargetRow2nd,
    out_row: &mut [T],
    scratch: &mut SepRingsScratch2nd,
    missing_mode: MissingValueMode,
) {
    let nt = row.n_tgt_cols;
    let nan = T::from_f64(f64::NAN);
    if row.overlaps.is_empty() || row.dz_cov <= 0.0 {
        out_row.fill(nan);
        return;
    }
    let mscratch = scratch.ensure_mode(nt);
    match missing_mode {
        MissingValueMode::Heaviest => {
            mscratch.best_w[..nt].fill(f64::NEG_INFINITY);
            mscratch.best_val[..nt].fill(f64::NAN);
            for &(_, s_off, s_n, dz_ov, _, _, tab_idx) in &row.overlaps {
                if dz_ov <= 0.0 {
                    continue;
                }
                let s_row = &src[s_off..s_off + s_n];
                let m_row = src_mask.map(|m| &m[s_off..s_off + s_n]);
                match &lon_tables[tab_idx as usize].kind {
                    LonTableKind2nd::TwoTap { c0, c1, w0, w1, .. } => {
                        for ct in 0..nt {
                            let wt0 = dz_ov * w0[ct];
                            if wt0 > mscratch.best_w[ct] {
                                mscratch.best_w[ct] = wt0;
                                mscratch.best_val[ct] =
                                    sep_cell_valid_val(s_row, m_row, c0[ct] as usize).1;
                            }
                            let wt1 = dz_ov * w1[ct];
                            if wt1 > 0.0 && wt1 > mscratch.best_w[ct] {
                                mscratch.best_w[ct] = wt1;
                                mscratch.best_val[ct] =
                                    sep_cell_valid_val(s_row, m_row, c1[ct] as usize).1;
                            }
                        }
                    }
                    LonTableKind2nd::Csr {
                        col_ptr,
                        src_col,
                        w_lon,
                        ..
                    } => {
                        for ct in 0..nt {
                            let start = col_ptr[ct] as usize;
                            let end = col_ptr[ct + 1] as usize;
                            for k in start..end {
                                let wt = dz_ov * w_lon[k];
                                if wt > 0.0 && wt > mscratch.best_w[ct] {
                                    mscratch.best_w[ct] = wt;
                                    mscratch.best_val[ct] =
                                        sep_cell_valid_val(s_row, m_row, src_col[k] as usize).1;
                                }
                            }
                        }
                    }
                }
            }
            if row.tgt_lon_reversed {
                for ct in 0..nt {
                    out_row[nt - 1 - ct] = T::from_f64(mscratch.best_val[ct]);
                }
            } else {
                for ct in 0..nt {
                    out_row[ct] = T::from_f64(mscratch.best_val[ct]);
                }
            }
        }
        MissingValueMode::MissingIfAny => {
            let _ =
                eval_separable_2nd_row(src, coeffs, src_mask, lon_tables, row, out_row, scratch);
            let mscratch = scratch.ensure_mode(nt);
            mscratch.flags[..nt].fill(0);
            for &(_, s_off, s_n, dz_ov, _, _, tab_idx) in &row.overlaps {
                if dz_ov <= 0.0 {
                    continue;
                }
                let s_row = &src[s_off..s_off + s_n];
                let m_row = src_mask.map(|m| &m[s_off..s_off + s_n]);
                match &lon_tables[tab_idx as usize].kind {
                    LonTableKind2nd::TwoTap { c0, c1, w0, w1, .. } => {
                        for ct in 0..nt {
                            if mscratch.flags[ct] != 0 {
                                continue;
                            }
                            if w0[ct] > 0.0 && !sep_cell_valid_val(s_row, m_row, c0[ct] as usize).0
                            {
                                mscratch.flags[ct] = 1;
                                continue;
                            }
                            if w1[ct] > 0.0 && !sep_cell_valid_val(s_row, m_row, c1[ct] as usize).0
                            {
                                mscratch.flags[ct] = 1;
                            }
                        }
                    }
                    LonTableKind2nd::Csr {
                        col_ptr,
                        src_col,
                        w_lon,
                        ..
                    } => {
                        for ct in 0..nt {
                            if mscratch.flags[ct] != 0 {
                                continue;
                            }
                            let start = col_ptr[ct] as usize;
                            let end = col_ptr[ct + 1] as usize;
                            for k in start..end {
                                if w_lon[k] > 0.0
                                    && !sep_cell_valid_val(s_row, m_row, src_col[k] as usize).0
                                {
                                    mscratch.flags[ct] = 1;
                                    break;
                                }
                            }
                        }
                    }
                }
            }
            for (ct, &flag) in mscratch.flags[..nt].iter().enumerate() {
                if flag != 0 {
                    let out_idx = if row.tgt_lon_reversed {
                        nt - 1 - ct
                    } else {
                        ct
                    };
                    out_row[out_idx] = nan;
                }
            }
        }
        MissingValueMode::MissingIfHeaviest => {
            let _ =
                eval_separable_2nd_row(src, coeffs, src_mask, lon_tables, row, out_row, scratch);
            let mscratch = scratch.ensure_mode(nt);
            mscratch.best_w[..nt].fill(f64::NEG_INFINITY);
            mscratch.flags[..nt].fill(0);
            for &(_, s_off, s_n, dz_ov, _, _, tab_idx) in &row.overlaps {
                if dz_ov <= 0.0 {
                    continue;
                }
                let s_row = &src[s_off..s_off + s_n];
                let m_row = src_mask.map(|m| &m[s_off..s_off + s_n]);
                match &lon_tables[tab_idx as usize].kind {
                    LonTableKind2nd::TwoTap { c0, c1, w0, w1, .. } => {
                        for ct in 0..nt {
                            let wt0 = dz_ov * w0[ct];
                            if wt0 > mscratch.best_w[ct] {
                                mscratch.best_w[ct] = wt0;
                                mscratch.flags[ct] =
                                    u8::from(!sep_cell_valid_val(s_row, m_row, c0[ct] as usize).0);
                            }
                            let wt1 = dz_ov * w1[ct];
                            if wt1 > 0.0 && wt1 > mscratch.best_w[ct] {
                                mscratch.best_w[ct] = wt1;
                                mscratch.flags[ct] =
                                    u8::from(!sep_cell_valid_val(s_row, m_row, c1[ct] as usize).0);
                            }
                        }
                    }
                    LonTableKind2nd::Csr {
                        col_ptr,
                        src_col,
                        w_lon,
                        ..
                    } => {
                        for ct in 0..nt {
                            let start = col_ptr[ct] as usize;
                            let end = col_ptr[ct + 1] as usize;
                            for k in start..end {
                                let wt = dz_ov * w_lon[k];
                                if wt > 0.0 && wt > mscratch.best_w[ct] {
                                    mscratch.best_w[ct] = wt;
                                    mscratch.flags[ct] = u8::from(
                                        !sep_cell_valid_val(s_row, m_row, src_col[k] as usize).0,
                                    );
                                }
                            }
                        }
                    }
                }
            }
            for (ct, &flag) in mscratch.flags[..nt].iter().enumerate() {
                if flag != 0 {
                    let out_idx = if row.tgt_lon_reversed {
                        nt - 1 - ct
                    } else {
                        ct
                    };
                    out_row[out_idx] = nan;
                }
            }
        }
        MissingValueMode::Renormalize | MissingValueMode::MissingIfAll => {}
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn eval_separable_2nd_row_with_mode<T: FullposFloat>(
    src: &[T],
    coeffs: &[[f64; 4]],
    src_mask: Option<&[bool]>,
    lon_tables: &[LonOverlapTable2nd],
    row: &SepLatTargetRow2nd,
    out_row: &mut [T],
    scratch: &mut SepRingsScratch2nd,
    missing_mode: MissingValueMode,
) {
    if missing_mode == MissingValueMode::Heaviest {
        eval_separable_2nd_row_mode_cold(
            src,
            coeffs,
            src_mask,
            lon_tables,
            row,
            out_row,
            scratch,
            missing_mode,
        );
        return;
    }
    let all_valid =
        eval_separable_2nd_row(src, coeffs, src_mask, lon_tables, row, out_row, scratch);
    if !missing_mode.is_renormalize() && !all_valid {
        eval_separable_2nd_row_mode_cold(
            src,
            coeffs,
            src_mask,
            lon_tables,
            row,
            out_row,
            scratch,
            missing_mode,
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn apply_separable_2nd_seq_with_scratch<T: FullposFloat>(
    rows: &[SepLatTargetRow2nd],
    lon_tables: &[LonOverlapTable2nd],
    src: &[T],
    coeffs: &[[f64; 4]],
    src_mask: Option<&[bool]>,
    out: &mut [T],
    scratch: &mut SepRingsScratch2nd,
    missing_mode: MissingValueMode,
) {
    scratch.reset_for_field();
    if missing_mode.is_renormalize() {
        for row in rows {
            let out_row = &mut out[row.tgt_user_off..row.tgt_user_off + row.n_tgt_cols];
            let _ =
                eval_separable_2nd_row(src, coeffs, src_mask, lon_tables, row, out_row, scratch);
        }
    } else {
        for row in rows {
            let out_row = &mut out[row.tgt_user_off..row.tgt_user_off + row.n_tgt_cols];
            eval_separable_2nd_row_with_mode(
                src,
                coeffs,
                src_mask,
                lon_tables,
                row,
                out_row,
                scratch,
                missing_mode,
            );
        }
    }
}

// ============================================================================
// Fast Path B: HEALPix Quadtree 2nd-Order Kernel
// ============================================================================

fn compute_healpix_centroids(hp: HealpixGridSpec) -> Vec<[f64; 3]> {
    let n_pts = hp.npoints;
    let is_nested = hp.order == HealpixOrder::Nested;
    let k_shift = hp.nside.trailing_zeros();
    let mut c_xyz = vec![[0.0_f64; 3]; n_pts];
    let eval_ring = |j: usize| -> Vec<(u32, [f64; 3])> {
        let start = hp.ring_offset(j);
        let n_pix = hp.ring_nlon(j);
        let mut out = Vec::with_capacity(n_pix);
        for k_lon in 0..n_pix {
            let rpix = start + k_lon;
            let (face, ix, iy) = healpix_ring_j_k_to_fij(hp, j, k_lon);
            let u_idx = if is_nested {
                hp_fij_to_nest(face, ix, iy, k_shift) as u32
            } else {
                rpix as u32
            };
            let pix = HealpixAnalyticPixel::from_fij(hp.nside, face, ix, iy);
            let (area, j_vec) = integrate_healpix_pixel_moments(hp.nside, &pix);
            let c = if area > 0.0 {
                [j_vec[0] / area, j_vec[1] / area, j_vec[2] / area]
            } else {
                let (_, _, lat, lon) = hp.ring_pix_coords(rpix);
                latlon_to_unit_xyz(lat, lon)
            };
            out.push((u_idx, c));
        }
        out
    };
    let res: Vec<_> = if should_parallelize(n_pts) {
        par_map_collect(hp.nrings, 1, true, &eval_ring)
    } else {
        (0..hp.nrings).map(eval_ring).collect()
    };
    for chunk in res {
        for (u, c) in chunk {
            c_xyz[u as usize] = c;
        }
    }
    c_xyz
}

fn build_healpix_refine_delta_c(
    s_hp: HealpixGridSpec,
    t_hp: HealpixGridSpec,
    shift: u32,
    src_centroids: &[[f64; 3]],
) -> Vec<[f64; 3]> {
    let lr = shift / 2;
    let n_children = 1_usize << shift;
    let inv_children = 1.0 / (n_children as f64);
    let tgt_centroids = compute_healpix_centroids(t_hp);
    let mut delta_c = vec![[0.0_f64; 3]; t_hp.npoints];

    let s_k = s_hp.nside.trailing_zeros();
    let t_k = t_hp.nside.trailing_zeros();

    // Map each target pixel (in caller order) to its source parent (in caller order)
    // and enforce exact zero child-mean residual per parent for < 1e-15 conservation.
    match (s_hp.order, t_hp.order) {
        (HealpixOrder::Nested, HealpixOrder::Nested) => {
            for (p_src, &cs) in src_centroids.iter().enumerate().take(s_hp.npoints) {
                let base = p_src << shift;
                let mut mean = [0.0_f64; 3];
                for ch in 0..n_children {
                    let ct = tgt_centroids[base + ch];
                    let d = sub3(ct, cs);
                    delta_c[base + ch] = d;
                    mean[0] += d[0];
                    mean[1] += d[1];
                    mean[2] += d[2];
                }
                mean[0] *= inv_children;
                mean[1] *= inv_children;
                mean[2] *= inv_children;
                for ch in 0..n_children {
                    delta_c[base + ch][0] -= mean[0];
                    delta_c[base + ch][1] -= mean[1];
                    delta_c[base + ch][2] -= mean[2];
                }
            }
        }
        _ => {
            // Compute parent index for every target pixel, accumulate per-parent mean residual
            let mut parents = vec![0_usize; t_hp.npoints];
            let mut mean_res = vec![[0.0_f64; 3]; s_hp.npoints];
            for j_ring in 0..t_hp.nrings {
                let r_off = t_hp.ring_offset(j_ring);
                for_each_ring_pixel_fij(t_hp, j_ring, |k_lon, f, tx, ty| {
                    let t_idx = match t_hp.order {
                        HealpixOrder::Ring => r_off + k_lon,
                        HealpixOrder::Nested => hp_fij_to_nest(f, tx, ty, t_k),
                    };
                    let sx = tx >> lr;
                    let sy = ty >> lr;
                    let s_idx = match s_hp.order {
                        HealpixOrder::Ring => hp_fij_to_ring(s_hp, f, sx, sy),
                        HealpixOrder::Nested => hp_fij_to_nest(f, sx, sy, s_k),
                    };
                    parents[t_idx] = s_idx;
                    let d = sub3(tgt_centroids[t_idx], src_centroids[s_idx]);
                    delta_c[t_idx] = d;
                    mean_res[s_idx][0] += d[0];
                    mean_res[s_idx][1] += d[1];
                    mean_res[s_idx][2] += d[2];
                });
            }
            for m in &mut mean_res {
                m[0] *= inv_children;
                m[1] *= inv_children;
                m[2] *= inv_children;
            }
            for (t_idx, &s_idx) in parents.iter().enumerate() {
                let m = mean_res[s_idx];
                delta_c[t_idx][0] -= m[0];
                delta_c[t_idx][1] -= m[1];
                delta_c[t_idx][2] -= m[2];
            }
        }
    }

    delta_c
}

#[allow(clippy::too_many_arguments)]
fn apply_healpix_quadtree_2nd_into<T: FullposFloat>(
    mode: &QuadtreeMode,
    coeffs: &[[f64; 4]],
    delta_c: &[[f64; 3]],
    src: &[T],
    src_mask: Option<&[bool]>,
    out: &mut [T],
    missing_mode: MissingValueMode,
    parallelize_inner: bool,
) {
    match mode {
        // SameNside & Coarsen are mathematically identical to 1st-order because
        // integral_{Omega_i} (x - c_i) dA == 0 for every source cell Omega_i <= Omega_j.
        QuadtreeMode::SameNside { .. } | QuadtreeMode::Coarsen { .. } => {
            unreachable!("SameNside and Coarsen delegate directly to ConservativePlan");
        }
        QuadtreeMode::Refine {
            src: s_hp,
            tgt: t_hp,
            shift,
        } => {
            let shift = *shift;
            let lr = shift / 2;
            let n_children = 1_usize << shift;
            let par = parallelize_inner && should_parallelize(t_hp.npoints);
            let nan = T::from_f64(f64::NAN);
            let is_heaviest = missing_mode == MissingValueMode::Heaviest;

            let eval_child = |s_idx: usize, t_idx: usize| -> T {
                if src_mask.is_some_and(|m| !m[s_idx]) || !src[s_idx].is_finite() {
                    return nan;
                }
                if is_heaviest {
                    return src[s_idx];
                }
                let c = coeffs[s_idx];
                let d = delta_c[t_idx];
                T::from_f64(c[0] + c[1] * d[0] + c[2] * d[1] + c[3] * d[2])
            };

            match (s_hp.order, t_hp.order) {
                (HealpixOrder::Nested, HealpixOrder::Nested) => {
                    if par {
                        let o_tile = TARGET_TILE_SIZE * n_children;
                        par_chunks_mut(out, o_tile, true, |t_base, o_c| {
                            let s_base = t_base / n_children;
                            for (k, ch) in o_c.chunks_exact_mut(n_children).enumerate() {
                                let s_idx = s_base + k;
                                let t0 = t_base + k * n_children;
                                for (off, dst) in ch.iter_mut().enumerate() {
                                    *dst = eval_child(s_idx, t0 + off);
                                }
                            }
                        });
                    } else {
                        for (s_idx, ch) in out.chunks_exact_mut(n_children).enumerate() {
                            let t0 = s_idx * n_children;
                            for (off, dst) in ch.iter_mut().enumerate() {
                                *dst = eval_child(s_idx, t0 + off);
                            }
                        }
                    }
                }
                (HealpixOrder::Ring, HealpixOrder::Ring) => {
                    apply_hp_target_rings(*t_hp, out, parallelize_inner, |j_ring, row_out| {
                        let r_off = t_hp.ring_offset(j_ring);
                        for_each_ring_pixel_fij(*t_hp, j_ring, |k_lon, f, tx, ty| {
                            let s_idx = hp_fij_to_ring(*s_hp, f, tx >> lr, ty >> lr);
                            row_out[k_lon] = eval_child(s_idx, r_off + k_lon);
                        });
                    });
                }
                (HealpixOrder::Nested, HealpixOrder::Ring) => {
                    let s_k = s_hp.nside.trailing_zeros();
                    apply_hp_target_rings(*t_hp, out, parallelize_inner, |j_ring, row_out| {
                        let r_off = t_hp.ring_offset(j_ring);
                        for_each_ring_pixel_fij(*t_hp, j_ring, |k_lon, f, tx, ty| {
                            let s_idx = hp_fij_to_nest(f, tx >> lr, ty >> lr, s_k);
                            row_out[k_lon] = eval_child(s_idx, r_off + k_lon);
                        });
                    });
                }
                (HealpixOrder::Ring, HealpixOrder::Nested) => {
                    if par {
                        let o_tile = TARGET_TILE_SIZE * n_children;
                        par_chunks_mut(out, o_tile, true, |t_base, o_c| {
                            let s_base = t_base / n_children;
                            for (k, ch) in o_c.chunks_exact_mut(n_children).enumerate() {
                                let s_idx = s_hp.nest_to_ring(s_base + k);
                                let t0 = t_base + k * n_children;
                                for (off, dst) in ch.iter_mut().enumerate() {
                                    *dst = eval_child(s_idx, t0 + off);
                                }
                            }
                        });
                    } else {
                        for (p_nest, ch) in out.chunks_exact_mut(n_children).enumerate() {
                            let s_idx = s_hp.nest_to_ring(p_nest);
                            let t0 = p_nest * n_children;
                            for (off, dst) in ch.iter_mut().enumerate() {
                                *dst = eval_child(s_idx, t0 + off);
                            }
                        }
                    }
                }
            }
        }
    }
}

// ============================================================================
// General Path C: SparseCsr 2nd-Order Builder & Executor
// ============================================================================

type Triplet2nd = (u32, u32, f64, [f64; 3]);

fn triplets_2nd_to_csr(
    n_tgt: usize,
    mut triplets: Vec<Triplet2nd>,
) -> (Vec<usize>, Vec<u32>, Vec<f64>, Vec<[f64; 3]>) {
    if should_parallelize(triplets.len()) {
        triplets.par_sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
    } else {
        triplets.sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
    }

    let valid_end = triplets.partition_point(|x| (x.0 as usize) < n_tgt);
    let valid_triplets = &triplets[..valid_end];

    if should_parallelize(valid_triplets.len()) && n_tgt > 0 {
        let len = valid_triplets.len();
        let n_threads = fullpos_core::active_rayon_threads().max(1);
        let n_tiles = (n_threads * 4).min(len.div_ceil(4096)).max(1);

        // Partition `valid_triplets` at target-row boundaries so every target row
        // `0..n_tgt` belongs to exactly one tile and no row is split across tiles.
        let mut tile_bounds: Vec<(usize, usize, usize, usize)> = Vec::with_capacity(n_tiles);
        let mut tri_pos = 0_usize;
        let mut row_pos = 0_usize;
        for ti in 0..n_tiles {
            if ti + 1 == n_tiles {
                tile_bounds.push((tri_pos, len, row_pos, n_tgt));
                break;
            }
            let target_tri = ((len as u128 * (ti + 1) as u128) / (n_tiles as u128)) as usize;
            if target_tri <= tri_pos || target_tri >= len {
                continue;
            }
            let boundary_row = valid_triplets[target_tri].0 as usize;
            let split_tri = tri_pos
                + valid_triplets[tri_pos..].partition_point(|x| (x.0 as usize) < boundary_row);
            if split_tri > tri_pos {
                tile_bounds.push((tri_pos, split_tri, row_pos, boundary_row));
                tri_pos = split_tri;
                row_pos = boundary_row;
            } else {
                let next_row = boundary_row + 1;
                let split_tri2 = tri_pos
                    + valid_triplets[tri_pos..].partition_point(|x| (x.0 as usize) < next_row);
                if split_tri2 < len {
                    tile_bounds.push((tri_pos, split_tri2, row_pos, next_row));
                    tri_pos = split_tri2;
                    row_pos = next_row;
                }
            }
        }

        struct Tile2nd {
            row_counts: Vec<u32>,
            col_idx: Vec<u32>,
            areas: Vec<f64>,
            j_xyz: Vec<[f64; 3]>,
        }

        let tiles: Vec<Tile2nd> = par_map_collect(tile_bounds.len(), 1, true, |idx| {
            let (tri_start, tri_end, row_start, row_end) = tile_bounds[idx];
            let slice = &valid_triplets[tri_start..tri_end];
            let mut row_counts = vec![0_u32; row_end - row_start];
            let mut col_idx = Vec::with_capacity(slice.len());
            let mut areas = Vec::with_capacity(slice.len());
            let mut j_xyz: Vec<[f64; 3]> = Vec::with_capacity(slice.len());

            for &(t_u32, s_u32, area, jv) in slice {
                if area <= 0.0 {
                    continue;
                }
                let rel_t = (t_u32 as usize) - row_start;
                match (
                    row_counts[rel_t] > 0,
                    col_idx.last(),
                    areas.last_mut(),
                    j_xyz.last_mut(),
                ) {
                    (true, Some(&last_s), Some(last_area), Some(last_j)) if last_s == s_u32 => {
                        *last_area += area;
                        last_j[0] += jv[0];
                        last_j[1] += jv[1];
                        last_j[2] += jv[2];
                    }
                    _ => {
                        col_idx.push(s_u32);
                        areas.push(area);
                        j_xyz.push(jv);
                        row_counts[rel_t] += 1;
                    }
                }
            }
            Tile2nd {
                row_counts,
                col_idx,
                areas,
                j_xyz,
            }
        });

        // Release raw triplet buffer before allocating final merged CSR arrays.
        drop(triplets);

        let total_nnz: usize = tiles.iter().map(|t| t.col_idx.len()).sum();
        let mut row_ptr = Vec::with_capacity(n_tgt + 1);
        row_ptr.push(0_usize);
        let mut col_idx = Vec::with_capacity(total_nnz);
        let mut areas = Vec::with_capacity(total_nnz);
        let mut j_xyz: Vec<[f64; 3]> = Vec::with_capacity(total_nnz);

        let mut offset = 0_usize;
        for tile in tiles {
            for cnt in tile.row_counts {
                offset += cnt as usize;
                row_ptr.push(offset);
            }
            col_idx.extend_from_slice(&tile.col_idx);
            areas.extend_from_slice(&tile.areas);
            j_xyz.extend_from_slice(&tile.j_xyz);
        }
        return (row_ptr, col_idx, areas, j_xyz);
    }

    let mut row_ptr = vec![0_usize; n_tgt + 1];
    let mut col_idx = Vec::with_capacity(valid_triplets.len());
    let mut areas = Vec::with_capacity(valid_triplets.len());
    let mut j_xyz: Vec<[f64; 3]> = Vec::with_capacity(valid_triplets.len());

    let mut cur_t = 0_usize;
    for &(t_u32, s_u32, area, jv) in valid_triplets {
        let t = t_u32 as usize;
        if area <= 0.0 {
            continue;
        }
        while cur_t < t {
            cur_t += 1;
            row_ptr[cur_t] = col_idx.len();
        }
        match (
            col_idx.len() > row_ptr[t],
            col_idx.last(),
            areas.last_mut(),
            j_xyz.last_mut(),
        ) {
            (true, Some(&last_s), Some(last_area), Some(last_j)) if last_s == s_u32 => {
                *last_area += area;
                last_j[0] += jv[0];
                last_j[1] += jv[1];
                last_j[2] += jv[2];
            }
            _ => {
                col_idx.push(s_u32);
                areas.push(area);
                j_xyz.push(jv);
            }
        }
    }
    while cur_t < n_tgt {
        cur_t += 1;
        row_ptr[cur_t] = col_idx.len();
    }
    (row_ptr, col_idx, areas, j_xyz)
}

#[allow(clippy::too_many_arguments)]
fn finalize_csr_2nd_weights(
    n_src: usize,
    n_tgt: usize,
    row_ptr: &[usize],
    col_idx: &[u32],
    areas_and_weights: &mut [f64],
    j_xyz: &[[f64; 3]],
    src_centroids: &[[f64; 3]],
    a_src: AreaSpec<'_>,
    a_tgt: AreaSpec<'_>,
    both_global: bool,
) -> Vec<[f64; 3]> {
    const MOMENT_CHUNK: usize = 4096;

    let raw_areas = areas_and_weights.to_vec();
    finalize_csr_weights(
        n_src,
        n_tgt,
        row_ptr,
        col_idx,
        areas_and_weights,
        a_src,
        a_tgt,
        both_global,
    );

    let nnz = col_idx.len();
    let use_par = should_parallelize(nnz);
    let mut moments = vec![[0.0_f64; 3]; nnz];

    if use_par {
        par_chunks_mut(&mut moments, MOMENT_CHUNK, true, |k0, m_chunk| {
            for (off, m_slot) in m_chunk.iter_mut().enumerate() {
                let k = k0 + off;
                let a_raw = raw_areas[k];
                let w = areas_and_weights[k];
                let scale = if a_raw > 0.0 { w / a_raw } else { 0.0 };
                let j = j_xyz[k];
                let c = src_centroids[col_idx[k] as usize];
                *m_slot = [
                    scale * (j[0] - a_raw * c[0]),
                    scale * (j[1] - a_raw * c[1]),
                    scale * (j[2] - a_raw * c[2]),
                ];
            }
        });
    } else {
        for k in 0..nnz {
            let a_raw = raw_areas[k];
            let w = areas_and_weights[k];
            let scale = if a_raw > 0.0 { w / a_raw } else { 0.0 };
            let j = j_xyz[k];
            let c = src_centroids[col_idx[k] as usize];
            moments[k] = [
                scale * (j[0] - a_raw * c[0]),
                scale * (j[1] - a_raw * c[1]),
                scale * (j[2] - a_raw * c[2]),
            ];
        }
    }
    drop(raw_areas);

    if both_global && n_src > 0 && n_tgt > 0 {
        let n_threads = fullpos_core::active_rayon_threads().max(1);
        let par_plan = if use_par && n_threads >= 2 {
            let ranges = partition_csr_row_ranges(row_ptr, n_tgt, n_threads);
            if ranges.len() >= 2 {
                let spans = partition_csr_col_spans(row_ptr, col_idx, &ranges);
                let total_span: usize = spans.iter().map(|&(lo, hi)| hi.saturating_sub(lo)).sum();
                let entry_bytes = core::mem::size_of::<[f64; 3]>() + core::mem::size_of::<f64>();
                let total_bytes = total_span.saturating_mul(entry_bytes);
                if total_bytes <= csr_slab_budget_bytes() && total_span <= nnz {
                    Some((ranges, spans))
                } else {
                    None
                }
            } else {
                None
            }
        } else {
            None
        };

        let r_src = if let Some((ranges, spans)) = par_plan {
            let partials: Vec<(usize, Vec<[f64; 3]>, Vec<f64>)> =
                par_map_collect(ranges.len(), 1, true, |idx| {
                    let (r0, r1) = ranges[idx];
                    let (c_min, c_end) = spans[idx];
                    let span_len = c_end.saturating_sub(c_min);
                    let mut local_r = vec![[0.0_f64; 3]; span_len];
                    let mut local_a = vec![0.0_f64; span_len];
                    if span_len > 0 {
                        for t in r0..r1 {
                            let at = a_tgt.get(t);
                            let start = row_ptr[t];
                            let end = row_ptr[t + 1];
                            for k in start..end {
                                let off = (col_idx[k] as usize) - c_min;
                                let m = moments[k];
                                local_r[off][0] += at * m[0];
                                local_r[off][1] += at * m[1];
                                local_r[off][2] += at * m[2];
                                local_a[off] += at * areas_and_weights[k];
                            }
                        }
                    }
                    (c_min, local_r, local_a)
                });

            let mut r_src = vec![[0.0_f64; 3]; n_src];
            par_chunks_mut(&mut r_src, MOMENT_CHUNK, true, |s0, dst_chunk| {
                let s1 = s0 + dst_chunk.len();
                let mut area_chunk = [0.0_f64; MOMENT_CHUNK];
                let areas = &mut area_chunk[..dst_chunk.len()];
                for (c_min, local_r, local_a) in &partials {
                    let lo = s0.max(*c_min);
                    let hi = s1.min(*c_min + local_a.len());
                    if lo < hi {
                        let src_off = lo - *c_min;
                        let dst_off = lo - s0;
                        let count = hi - lo;
                        for i in 0..count {
                            let r = local_r[src_off + i];
                            dst_chunk[dst_off + i][0] += r[0];
                            dst_chunk[dst_off + i][1] += r[1];
                            dst_chunk[dst_off + i][2] += r[2];
                            areas[dst_off + i] += local_a[src_off + i];
                        }
                    }
                }
                for (dst, &area_s) in dst_chunk.iter_mut().zip(areas.iter()) {
                    if area_s > 0.0 {
                        dst[0] /= area_s;
                        dst[1] /= area_s;
                        dst[2] /= area_s;
                    } else {
                        *dst = [0.0; 3];
                    }
                }
            });
            r_src
        } else {
            let mut r_src = vec![[0.0_f64; 3]; n_src];
            let mut col_area_sum = vec![0.0_f64; n_src];
            for t in 0..n_tgt {
                let at = a_tgt.get(t);
                let start = row_ptr[t];
                let end = row_ptr[t + 1];
                for k in start..end {
                    let s = col_idx[k] as usize;
                    let m = moments[k];
                    r_src[s][0] += at * m[0];
                    r_src[s][1] += at * m[1];
                    r_src[s][2] += at * m[2];
                    col_area_sum[s] += at * areas_and_weights[k];
                }
            }
            for s in 0..n_src {
                let area_s = col_area_sum[s];
                if area_s > 0.0 {
                    r_src[s][0] /= area_s;
                    r_src[s][1] /= area_s;
                    r_src[s][2] /= area_s;
                } else {
                    r_src[s] = [0.0; 3];
                }
            }
            r_src
        };

        if use_par {
            par_chunks_mut(&mut moments, MOMENT_CHUNK, true, |k0, m_chunk| {
                for (off, m_slot) in m_chunk.iter_mut().enumerate() {
                    let k = k0 + off;
                    let s = col_idx[k] as usize;
                    let w = areas_and_weights[k];
                    let rs = r_src[s];
                    m_slot[0] -= w * rs[0];
                    m_slot[1] -= w * rs[1];
                    m_slot[2] -= w * rs[2];
                }
            });
        } else {
            for k in 0..nnz {
                let s = col_idx[k] as usize;
                let w = areas_and_weights[k];
                let rs = r_src[s];
                moments[k][0] -= w * rs[0];
                moments[k][1] -= w * rs[1];
                moments[k][2] -= w * rs[2];
            }
        }
    }

    moments
}

fn compute_healpix_ring_overlaps_2nd(
    hp: HealpixGridSpec,
    ring_grid: &RingGridDesc,
    hp_is_target: bool,
) -> Vec<Triplet2nd> {
    let np = hp.npoints;
    let ns = hp.nside;
    let ns_f = ns as f64;
    let two_over_3n2 = 2.0 / (3.0 * ns_f * ns_f);
    let two_over_3n = 2.0 / (3.0 * ns_f);
    let inv_step = (4.0 * ns_f) / PI;
    let hp_pix_area = hp.pixel_area_sr();
    let is_nested = hp.order == HealpixOrder::Nested;
    let k_shift = ns.trailing_zeros();

    let ring_bands: Vec<RingBandR> = (0..ring_grid.nlat)
        .map(|r| RingBandR::from_z_band(ring_grid.z_lo[r], ring_grid.z_hi[r], ns_f))
        .collect();

    let eval_ring = |j: usize, out: &mut Vec<Triplet2nd>| {
        let start = hp.ring_offset(j);
        let n_pix = hp.ring_nlon(j);
        for k_lon in 0..n_pix {
            let rpix = start + k_lon;
            let (face, ix, iy) = healpix_ring_j_k_to_fij(hp, j, k_lon);
            let pix = HealpixAnalyticPixel::from_fij(ns, face, ix, iy);
            let (x_min, x_max, y_min, y_max) = (pix.x_min, pix.x_max, pix.y_min, pix.y_max);
            if y_max <= y_min || x_max <= x_min {
                continue;
            }
            let r_start = ring_grid.z_lo.partition_point(|&zl| zl >= y_max);
            let hp_user = if is_nested {
                hp_fij_to_nest(face, ix, iy, k_shift) as u32
            } else {
                rpix as u32
            };

            for r in r_start..ring_grid.nlat {
                let zh = ring_grid.z_hi[r];
                let zl = ring_grid.z_lo[r];
                if zh <= y_min {
                    break;
                }
                let band = ring_bands[r];
                let c0 = ClippedHpHalf2nd::clip_band(
                    pix.halves[0],
                    band,
                    ns_f,
                    two_over_3n2,
                    two_over_3n,
                    inv_step,
                );
                let c1 = ClippedHpHalf2nd::clip_band(
                    pix.halves[1],
                    band,
                    ns_f,
                    two_over_3n2,
                    two_over_3n,
                    inv_step,
                );
                if c0.is_none() && c1.is_none() {
                    continue;
                }
                let dz = zh - zl;
                let n_col = ring_grid.nloen[r];
                let row_off = ring_grid.user_row_offsets[r];

                let mut emit = |ring_user: u32, cw: f64, ce: f64, tol: f64| {
                    let (a0, j0) =
                        c0.map_or((0.0, [0.0; 3]), |h| h.lon_box_area_and_moments(cw, ce));
                    let (a1, j1) =
                        c1.map_or((0.0, [0.0; 3]), |h| h.lon_box_area_and_moments(cw, ce));
                    let area = a0 + a1;
                    if area > tol {
                        let j_sum = [j0[0] + j1[0], j0[1] + j1[1], j0[2] + j1[2]];
                        if hp_is_target {
                            out.push((hp_user, ring_user, area, j_sum));
                        } else {
                            out.push((ring_user, hp_user, area, j_sum));
                        }
                    }
                };

                match &ring_grid.lon_spec {
                    RingLonSpec::UniformPeriodic { lon0_rad } => {
                        let dlon = TWO_PI / (n_col as f64);
                        let inv_dlon = 1.0 / dlon;
                        let area_tol = 1.0e-15 * hp_pix_area.min(dz * dlon);
                        let c_lo =
                            ((x_min - *lon0_rad) * inv_dlon + 0.5 - 1.0e-12).floor() as isize;
                        let c_hi =
                            ((x_max - *lon0_rad) * inv_dlon + 0.5 + 1.0e-12).ceil() as isize - 1;
                        for ci in c_lo..=c_hi {
                            let cw = *lon0_rad + (ci as f64 - 0.5) * dlon;
                            let ce = *lon0_rad + (ci as f64 + 0.5) * dlon;
                            if ce <= x_min || cw >= x_max {
                                continue;
                            }
                            let c_mod = ci.rem_euclid(n_col as isize) as usize;
                            emit((row_off + c_mod) as u32, cw, ce, area_tol);
                        }
                    }
                    RingLonSpec::Explicit {
                        edges_rad,
                        lon_reversed,
                    } => {
                        let dom_w0 = edges_rad[0];
                        let dom_e0 = edges_rad[n_col];
                        let k_lo = ((x_min - dom_e0) / TWO_PI).floor() as isize;
                        let k_hi = ((x_max - dom_w0) / TWO_PI).ceil() as isize;
                        for k in k_lo..=k_hi {
                            let shift = (k as f64) * TWO_PI;
                            let dom_w = dom_w0 + shift;
                            let dom_e = dom_e0 + shift;
                            if dom_e <= x_min || dom_w >= x_max {
                                continue;
                            }
                            let c_start =
                                edges_rad[1..=n_col].partition_point(|&e| e + shift <= x_min);
                            for c in c_start..n_col {
                                let cw = edges_rad[c] + shift;
                                let ce = edges_rad[c + 1] + shift;
                                if cw >= x_max {
                                    break;
                                }
                                let area_tol = 1.0e-15 * hp_pix_area.min(dz * (ce - cw));
                                let c_user = if *lon_reversed { n_col - 1 - c } else { c };
                                emit((row_off + c_user) as u32, cw, ce, area_tol);
                            }
                        }
                    }
                }
            }
        }
    };

    if should_parallelize(np) {
        let chunks: Vec<Vec<Triplet2nd>> = par_map_collect(hp.nrings, 1, true, |j| {
            let mut local = Vec::with_capacity(hp.ring_nlon(j) * 4);
            eval_ring(j, &mut local);
            local
        });
        let total: usize = chunks.iter().map(Vec::len).sum();
        let mut all = Vec::with_capacity(total);
        for mut c in chunks {
            all.append(&mut c);
        }
        all
    } else {
        let mut all = Vec::with_capacity(np * 4);
        for j in 0..hp.nrings {
            eval_ring(j, &mut all);
        }
        all
    }
}

#[inline]
fn healpix_half_overlap_area_and_moments(
    ns_a: f64,
    ha: HealpixAnalyticHalf,
    ns_b: f64,
    hb: HealpixAnalyticHalf,
    shift_b: f64,
) -> (f64, [f64; 3]) {
    const TWO_THIRDS: f64 = 2.0 / 3.0;
    const INV_SQRT3: f64 = 0.577_350_269_189_625_7;

    let Some(plan) = HpHalfOverlapPlan::build(ns_a, ha, ns_b, hb, shift_b) else {
        return (0.0, [0.0; 3]);
    };

    let mut area = 0.0_f64;
    let mut jx = 0.0_f64;
    let mut jy = 0.0_f64;
    let mut jz = 0.0_f64;

    for i in 0..plan.n_pts - 1 {
        let t0 = plan.pts[i];
        let t1 = plan.pts[i + 1];
        let dt = t1 - t0;
        if dt <= 0.0 {
            continue;
        }
        let tm = 0.5 * (t0 + t1);
        let lo_m = (plan.cw1 + plan.mw1 * tm).max(plan.cw2 + plan.mw2 * tm);
        let hi_m = (plan.ce1 + plan.me1 * tm).min(plan.ce2 + plan.me2 * tm);
        if hi_m <= lo_m {
            continue;
        }
        area += TWO_THIRDS * dt * (hi_m - lo_m);

        let half_dt = 0.5 * dt;
        match plan.kind {
            HpHalfOverlapKind::Polar { z_sign, u0 } => {
                for q in 0..4 {
                    let tq = tm + half_dt * GL4_NODES[q];
                    let wq = half_dt * GL4_WEIGHTS[q];
                    let u = u0 + tq;
                    if u <= 0.0 {
                        continue;
                    }
                    let lo = (plan.cw1 + plan.mw1 * tq).max(plan.cw2 + plan.mw2 * tq);
                    let hi = (plan.ce1 + plan.me1 * tq).min(plan.ce2 + plan.me2 * tq);
                    if hi <= lo {
                        continue;
                    }
                    let lam_lo = plan.lam_ref + lo / u;
                    let lam_hi = plan.lam_ref + hi / u;
                    let u2_3 = (u * u) / 3.0;
                    let z = z_sign * (1.0 - u2_3);
                    let rho = (u * INV_SQRT3) * (2.0 - u2_3).max(0.0).sqrt();
                    let dz_du = TWO_THIRDS * u;
                    let da_q = wq * TWO_THIRDS * (hi - lo);
                    let (s_lo, c_lo) = lam_lo.sin_cos();
                    let (s_hi, c_hi) = lam_hi.sin_cos();
                    jx += wq * dz_du * rho * (s_hi - s_lo);
                    jy += wq * dz_du * rho * (c_lo - c_hi);
                    jz += da_q * z;
                }
            }
            HpHalfOverlapKind::Equatorial { v0 } => {
                for q in 0..4 {
                    let tq = tm + half_dt * GL4_NODES[q];
                    let wq = half_dt * GL4_WEIGHTS[q];
                    let lo = (plan.cw1 + plan.mw1 * tq).max(plan.cw2 + plan.mw2 * tq);
                    let hi = (plan.ce1 + plan.me1 * tq).min(plan.ce2 + plan.me2 * tq);
                    if hi <= lo {
                        continue;
                    }
                    let lam_lo = plan.lam_ref + lo;
                    let lam_hi = plan.lam_ref + hi;
                    let v = v0 + tq;
                    let z = TWO_THIRDS * (2.0 - v);
                    let rho = (1.0 - z * z).max(0.0).sqrt();
                    let da_q = wq * TWO_THIRDS * (hi - lo);
                    let (s_lo, c_lo) = lam_lo.sin_cos();
                    let (s_hi, c_hi) = lam_hi.sin_cos();
                    jx += wq * TWO_THIRDS * rho * (s_hi - s_lo);
                    jy += wq * TWO_THIRDS * rho * (c_lo - c_hi);
                    jz += da_q * z;
                }
            }
        }
    }
    (area, [jx, jy, jz])
}

#[inline]
fn healpix_pixel_overlap_area_and_moments(
    ns_a: f64,
    pa: &HealpixAnalyticPixel,
    ns_b: f64,
    pb: &HealpixAnalyticPixel,
    shift_b: f64,
) -> (f64, [f64; 3]) {
    let mut area = 0.0_f64;
    let mut j_sum = [0.0_f64; 3];
    for &ha in &pa.halves {
        for &hb in &pb.halves {
            let (a, jv) = healpix_half_overlap_area_and_moments(ns_a, ha, ns_b, hb, shift_b);
            area += a;
            j_sum[0] += jv[0];
            j_sum[1] += jv[1];
            j_sum[2] += jv[2];
        }
    }
    (area, j_sum)
}

fn build_general_hp_to_hp_2nd_csr(
    src_hp: HealpixGridSpec,
    tgt_hp: HealpixGridSpec,
    src_centroids: &[[f64; 3]],
) -> (Vec<usize>, Vec<u32>, Vec<f64>, Vec<[f64; 3]>) {
    let tgt_np = tgt_hp.npoints;
    let src_nested = src_hp.order == HealpixOrder::Nested;
    let ns_src = src_hp.nside;
    let ns_src_f = ns_src as f64;
    let ns_tgt_f = tgt_hp.nside as f64;
    let area_eps = 1.0e-14 * src_hp.pixel_area_sr().min(tgt_hp.pixel_area_sr());

    let (tgt_geoms, ring_z_min, ring_z_max) = precompute_healpix_target_geoms(tgt_hp);

    let eval_src_ring = |js: usize| -> Vec<Triplet2nd> {
        let s_start = src_hp.ring_offset(js);
        let s_n = src_hp.ring_nlon(js);
        let mut local = Vec::with_capacity(s_n * 4);
        for k_lon in 0..s_n {
            let s_rpix = s_start + k_lon;
            let (face, ix, iy) = healpix_ring_j_k_to_fij(src_hp, js, k_lon);
            let s_pix = HealpixAnalyticPixel::from_fij(ns_src, face, ix, iy);
            let src_user = if src_nested {
                src_hp.ring_to_nest(s_rpix) as u32
            } else {
                s_rpix as u32
            };
            let rt_start = ring_z_min.partition_point(|&zmin| zmin >= s_pix.y_max);
            for (jt, &zmax_t) in ring_z_max.iter().enumerate().skip(rt_start) {
                if zmax_t <= s_pix.y_min {
                    break;
                }
                let t_start = tgt_hp.ring_offset(jt);
                let t_n = tgt_hp.ring_nlon(jt);
                let dlon_t = tgt_hp.ring_dlon_rad(jt);
                let lon0_t = tgt_hp.ring_lon0_rad(jt);
                let c_lo = ((s_pix.x_min - lon0_t) / dlon_t - 1.5).floor() as isize;
                let c_hi = ((s_pix.x_max - lon0_t) / dlon_t + 1.5).ceil() as isize;
                let span = (c_hi - c_lo + 1).min(t_n as isize);
                for k in 0..span {
                    let ct = (c_lo + k).rem_euclid(t_n as isize) as usize;
                    let tg = &tgt_geoms[t_start + ct];
                    if tg.pix.y_max <= s_pix.y_min || tg.pix.y_min >= s_pix.y_max {
                        continue;
                    }
                    let mut area = 0.0_f64;
                    let mut j_sum = [0.0_f64; 3];
                    for shift in [-TWO_PI, 0.0, TWO_PI] {
                        if tg.pix.x_max + shift <= s_pix.x_min
                            || tg.pix.x_min + shift >= s_pix.x_max
                        {
                            continue;
                        }
                        let (a, jv) = healpix_pixel_overlap_area_and_moments(
                            ns_src_f, &s_pix, ns_tgt_f, &tg.pix, shift,
                        );
                        area += a;
                        j_sum[0] += jv[0];
                        j_sum[1] += jv[1];
                        j_sum[2] += jv[2];
                    }
                    if area > area_eps {
                        local.push((tg.user_idx, src_user, area, j_sum));
                    }
                }
            }
        }
        local
    };

    let triplets = if should_parallelize(src_hp.npoints) {
        let chunks: Vec<Vec<Triplet2nd>> = par_map_collect(src_hp.nrings, 1, true, &eval_src_ring);
        let total: usize = chunks.iter().map(Vec::len).sum();
        let mut all = Vec::with_capacity(total);
        for mut c in chunks {
            all.append(&mut c);
        }
        all
    } else {
        let mut all = Vec::with_capacity(src_hp.npoints * 4);
        for js in 0..src_hp.nrings {
            all.extend(eval_src_ring(js));
        }
        all
    };

    let (row_ptr, col_idx, mut weights, j_xyz) = triplets_2nd_to_csr(tgt_np, triplets);
    let moments = finalize_csr_2nd_weights(
        src_hp.npoints,
        tgt_np,
        &row_ptr,
        &col_idx,
        &mut weights,
        &j_xyz,
        src_centroids,
        AreaSpec::Uniform(src_hp.pixel_area_sr()),
        AreaSpec::Uniform(tgt_hp.pixel_area_sr()),
        true,
    );
    (row_ptr, col_idx, weights, moments)
}

#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn eval_sparse_csr_2nd_slow<T: FullposFloat>(
    row_ptr: &[usize],
    col_idx: &[u32],
    weights: &[f64],
    moments: &[[f64; 3]],
    src: &[T],
    coeffs: &[[f64; 4]],
    src_mask: Option<&[bool]>,
    out: &mut [T],
    n_tgt: usize,
    missing_mode: MissingValueMode,
    parallelize_inner: bool,
) {
    let eval_range = |base: usize, out_slice: &mut [T]| {
        eval_sparse_csr_2nd_range_slow(
            row_ptr,
            col_idx,
            weights,
            moments,
            src,
            coeffs,
            src_mask,
            base,
            out_slice,
            missing_mode,
        );
    };
    if parallelize_inner && should_parallelize(n_tgt) {
        par_chunks_mut(out, TARGET_TILE_SIZE, true, |start, chunk| {
            eval_range(start, chunk);
        });
    } else {
        eval_range(0, out);
    }
}

#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn eval_sparse_csr_2nd_range_slow<T: FullposFloat>(
    row_ptr: &[usize],
    col_idx: &[u32],
    weights: &[f64],
    moments: &[[f64; 3]],
    src: &[T],
    coeffs: &[[f64; 4]],
    src_mask: Option<&[bool]>,
    base: usize,
    out_slice: &mut [T],
    missing_mode: MissingValueMode,
) {
    let nan = T::from_f64(f64::NAN);
    if missing_mode == MissingValueMode::Heaviest {
        for (k, dst) in out_slice.iter_mut().enumerate() {
            let t = base + k;
            let start = row_ptr[t];
            let end = row_ptr[t + 1];
            *dst = heaviest_weight_index(&weights[start..end]).map_or(nan, |off| {
                let c = col_idx[start + off] as usize;
                if src_mask.is_some_and(|m| !m[c]) {
                    nan
                } else {
                    let v = src[c];
                    if v.is_finite() {
                        v
                    } else {
                        nan
                    }
                }
            });
        }
    } else if missing_mode == MissingValueMode::MissingIfAny {
        for (k, dst) in out_slice.iter_mut().enumerate() {
            let t = base + k;
            let start = row_ptr[t];
            let end = row_ptr[t + 1];
            let mut acc = 0.0_f64;
            let mut wsum = 0.0_f64;
            let mut any_missing = false;
            for j in start..end {
                let w = weights[j];
                if w <= 0.0 {
                    continue;
                }
                let s = col_idx[j] as usize;
                if src_mask.is_some_and(|m| !m[s]) || !src[s].is_finite() {
                    any_missing = true;
                    break;
                }
                let c = coeffs[s];
                let m = moments[j];
                acc += w * c[0] + m[0] * c[1] + m[1] * c[2] + m[2] * c[3];
                wsum += w;
            }
            *dst = if !any_missing && wsum > 0.0 {
                T::from_f64(acc / wsum)
            } else {
                nan
            };
        }
    } else {
        let check_heaviest = missing_mode == MissingValueMode::MissingIfHeaviest;
        for (k, dst) in out_slice.iter_mut().enumerate() {
            let t = base + k;
            let start = row_ptr[t];
            let end = row_ptr[t + 1];
            let mut acc = 0.0_f64;
            let mut wsum = 0.0_f64;
            let mut heaviest_w = f64::NEG_INFINITY;
            let mut heaviest_missing = false;
            for j in start..end {
                let s = col_idx[j] as usize;
                let w = weights[j];
                let masked_out = src_mask.is_some_and(|m| !m[s]);
                let miss = masked_out || !src[s].is_finite();
                if !miss {
                    let c = coeffs[s];
                    let m = moments[j];
                    acc += w * c[0] + m[0] * c[1] + m[1] * c[2] + m[2] * c[3];
                    wsum += w;
                }
                if check_heaviest && heaviest_w < w {
                    heaviest_w = w;
                    heaviest_missing = miss;
                }
            }
            *dst = if wsum > 0.0 && !(check_heaviest && heaviest_missing) {
                T::from_f64(acc / wsum)
            } else {
                nan
            };
        }
    }
}

// ============================================================================
// Conservative2ndPlan + Execution + Bounded LRU Cache
// ============================================================================

#[derive(Debug, Clone)]
enum Conservative2ndKernel {
    SeparableRings {
        src_geom: SourceGeom2nd,
        rows: Vec<SepLatTargetRow2nd>,
        lon_tables: Vec<LonOverlapTable2nd>,
        max_tgt_cols: usize,
        is_regular_tgt: bool,
        tgt_nlon: usize,
    },
    HealpixQuadtree {
        mode: QuadtreeMode,
        src_geom: Option<SourceGeom2nd>,
        refine_delta_c: Option<Vec<[f64; 3]>>,
        /// Fallback 1st-order plan for `SameNside` and `Coarsen` (exact mathematical identity!).
        first_order: Option<Arc<crate::conservative::ConservativePlan>>,
    },
    SparseCsr {
        src_geom: SourceGeom2nd,
        row_ptr: Vec<usize>,
        col_idx: Vec<u32>,
        weights: Vec<f64>,
        moments: Vec<[f64; 3]>,
    },
}

/// Reusable second-order monotone area-weighted conservative regridding plan.
///
/// Pairs piecewise-linear unit-sphere cell reconstructions (inverse-distance weighted
/// least-squares gradients with optional [`SlopeLimiter::BarthJespersen`]) with exact
/// first-moment overlap integrals across `SeparableRings`, `HealpixQuadtree`, and
/// `SparseCsr` engines.
#[derive(Debug, Clone)]
pub struct Conservative2ndPlan {
    /// Number of source grid cells.
    pub n_src: usize,
    /// Number of target grid cells.
    pub n_tgt: usize,
    kernel: Conservative2ndKernel,
}

impl Conservative2ndPlan {
    #[cfg(test)]
    pub(crate) fn sparse_csr(&self) -> Option<(&[usize], &[u32], &[f64], &[[f64; 3]])> {
        match &self.kernel {
            Conservative2ndKernel::SparseCsr {
                row_ptr,
                col_idx,
                weights,
                moments,
                ..
            } => Some((row_ptr, col_idx, weights, moments)),
            _ => None,
        }
    }

    /// Build a [`Conservative2ndPlan`] between any pair of [`ConservativeGrid`]s; see [`Conservative2ndPlanCache`] for cached reuse.
    pub fn build(src: &ConservativeGrid, tgt: &ConservativeGrid) -> Result<Self> {
        let n_src = src.npoints();
        let n_tgt = tgt.npoints();
        if n_src > u32::MAX as usize || n_tgt > u32::MAX as usize {
            return Err(FullposError::InvalidGrid(
                "ConservativeGrid exceeds u32::MAX cells".to_string(),
            ));
        }

        let kernel = match (src, tgt) {
            (ConservativeGrid::Healpix(s_hp), ConservativeGrid::Healpix(t_hp)) => {
                if (s_hp.nside == t_hp.nside
                    && (s_hp.order == t_hp.order || s_hp.nside.is_power_of_two()))
                    || (s_hp.nside.is_power_of_two()
                        && t_hp.nside.is_power_of_two()
                        && s_hp.nside > t_hp.nside)
                {
                    let first_order =
                        crate::conservative::global_conservative_cache().get_or_build(src, tgt)?;
                    let mode = if s_hp.nside == t_hp.nside {
                        QuadtreeMode::SameNside {
                            src: *s_hp,
                            tgt: *t_hp,
                        }
                    } else {
                        let ratio = s_hp.nside / t_hp.nside;
                        QuadtreeMode::Coarsen {
                            src: *s_hp,
                            tgt: *t_hp,
                            shift: 2 * ratio.trailing_zeros(),
                        }
                    };
                    Conservative2ndKernel::HealpixQuadtree {
                        mode,
                        src_geom: None,
                        refine_delta_c: None,
                        first_order: Some(first_order),
                    }
                } else if s_hp.nside.is_power_of_two() && t_hp.nside.is_power_of_two() {
                    let ratio = t_hp.nside / s_hp.nside;
                    let shift = 2 * ratio.trailing_zeros();
                    let src_geom = SourceGeom2nd::from_healpix(*s_hp);
                    let refine_delta_c =
                        build_healpix_refine_delta_c(*s_hp, *t_hp, shift, &src_geom.c_xyz);
                    Conservative2ndKernel::HealpixQuadtree {
                        mode: QuadtreeMode::Refine {
                            src: *s_hp,
                            tgt: *t_hp,
                            shift,
                        },
                        src_geom: Some(src_geom),
                        refine_delta_c: Some(refine_delta_c),
                        first_order: None,
                    }
                } else {
                    let src_geom = SourceGeom2nd::from_healpix(*s_hp);
                    let (row_ptr, col_idx, weights, moments) =
                        build_general_hp_to_hp_2nd_csr(*s_hp, *t_hp, &src_geom.c_xyz);
                    Conservative2ndKernel::SparseCsr {
                        src_geom,
                        row_ptr,
                        col_idx,
                        weights,
                        moments,
                    }
                }
            }
            (ConservativeGrid::Healpix(s_hp), tgt_other) => {
                let t_desc = RingGridDesc::from_conservative_grid(tgt_other)?;
                let src_geom = SourceGeom2nd::from_healpix(*s_hp);
                let triplets = compute_healpix_ring_overlaps_2nd(*s_hp, &t_desc, false);
                let (row_ptr, col_idx, mut weights, j_xyz) =
                    triplets_2nd_to_csr(t_desc.npoints, triplets);
                let a_tgt = t_desc.cell_areas_user_order();
                let moments = finalize_csr_2nd_weights(
                    s_hp.npoints,
                    t_desc.npoints,
                    &row_ptr,
                    &col_idx,
                    &mut weights,
                    &j_xyz,
                    &src_geom.c_xyz,
                    AreaSpec::Uniform(s_hp.pixel_area_sr()),
                    AreaSpec::PerCell(&a_tgt),
                    t_desc.is_global,
                );
                Conservative2ndKernel::SparseCsr {
                    src_geom,
                    row_ptr,
                    col_idx,
                    weights,
                    moments,
                }
            }
            (src_other, ConservativeGrid::Healpix(t_hp)) => {
                let s_desc = RingGridDesc::from_conservative_grid(src_other)?;
                let src_geom = SourceGeom2nd::from_ring_desc(&s_desc);
                let triplets = compute_healpix_ring_overlaps_2nd(*t_hp, &s_desc, true);
                let (row_ptr, col_idx, mut weights, j_xyz) =
                    triplets_2nd_to_csr(t_hp.npoints, triplets);
                let a_src = s_desc.cell_areas_user_order();
                let moments = finalize_csr_2nd_weights(
                    s_desc.npoints,
                    t_hp.npoints,
                    &row_ptr,
                    &col_idx,
                    &mut weights,
                    &j_xyz,
                    &src_geom.c_xyz,
                    AreaSpec::PerCell(&a_src),
                    AreaSpec::Uniform(t_hp.pixel_area_sr()),
                    s_desc.is_global,
                );
                Conservative2ndKernel::SparseCsr {
                    src_geom,
                    row_ptr,
                    col_idx,
                    weights,
                    moments,
                }
            }
            (src_other, tgt_other) => {
                let s_desc = RingGridDesc::from_conservative_grid(src_other)?;
                let t_desc = RingGridDesc::from_conservative_grid(tgt_other)?;
                Self::build_separable_rings(&s_desc, &t_desc)
            }
        };

        Ok(Self {
            n_src,
            n_tgt,
            kernel,
        })
    }

    fn build_separable_rings(
        s_desc: &RingGridDesc,
        t_desc: &RingGridDesc,
    ) -> Conservative2ndKernel {
        let src_geom = SourceGeom2nd::from_ring_desc(s_desc);
        let mut lon_map: HashMap<(usize, usize), u32> = HashMap::new();
        let mut lon_pairs: Vec<(usize, usize)> = Vec::new();
        let mut rows = Vec::with_capacity(t_desc.nlat);

        let tgt_lon_reversed = matches!(
            t_desc.lon_spec,
            RingLonSpec::Explicit {
                lon_reversed: true,
                ..
            }
        );

        let mut rs_cursor = 0_usize;
        for rt in 0..t_desc.nlat {
            let t_zh = t_desc.z_hi[rt];
            let t_zl = t_desc.z_lo[rt];
            while rs_cursor < s_desc.nlat && s_desc.z_lo[rs_cursor] >= t_zh {
                rs_cursor += 1;
            }
            let mut overlaps = Vec::with_capacity(4);
            let mut dz_cov = 0.0_f64;
            let mut rs = rs_cursor;
            while rs < s_desc.nlat {
                let s_zh = s_desc.z_hi[rs];
                let s_zl = s_desc.z_lo[rs];
                if s_zh <= t_zl {
                    break;
                }
                let z0 = s_zl.max(t_zl);
                let z1 = s_zh.min(t_zh);
                let p0 = s_desc.phi_lo[rs].max(t_desc.phi_lo[rt]);
                let p1 = s_desc.phi_hi[rs].min(t_desc.phi_hi[rt]);
                let dz_ov = band_dz(p0, p1);
                if dz_ov > 1.0e-15 {
                    let ic_ov = band_integral_cos_z(p0, p1);
                    let iz_ov = 0.5 * dz_ov * (z1 + z0);
                    let ns = s_desc.nloen[rs];
                    let nt = t_desc.nloen[rt];
                    let tab_idx = if let Some(&idx) = lon_map.get(&(ns, nt)) {
                        idx
                    } else {
                        let idx = lon_pairs.len() as u32;
                        lon_map.insert((ns, nt), idx);
                        lon_pairs.push((rs, rt));
                        idx
                    };
                    overlaps.push((
                        rs,
                        s_desc.user_row_offsets[rs],
                        ns,
                        dz_ov,
                        ic_ov,
                        iz_ov,
                        tab_idx,
                    ));
                    dz_cov += dz_ov;
                }
                rs += 1;
            }
            rows.push(SepLatTargetRow2nd {
                tgt_user_off: t_desc.user_row_offsets[rt],
                n_tgt_cols: t_desc.nloen[rt],
                tgt_lon_reversed,
                overlaps,
                dz_cov,
                all_tables_full_cov: true,
            });
        }

        let lon_tables: Vec<LonOverlapTable2nd> = if should_parallelize(lon_pairs.len() * 256) {
            par_map_collect(lon_pairs.len(), 1, true, |i| {
                let (rs, rt) = lon_pairs[i];
                build_lon_overlap_table_2nd(s_desc, rs, t_desc, rt)
            })
        } else {
            lon_pairs
                .iter()
                .map(|&(rs, rt)| build_lon_overlap_table_2nd(s_desc, rs, t_desc, rt))
                .collect()
        };

        for row in &mut rows {
            row.all_tables_full_cov = !row.overlaps.is_empty()
                && row
                    .overlaps
                    .iter()
                    .all(|&(_, _, _, _, _, _, ti)| lon_tables[ti as usize].full_coverage);
        }

        let max_tgt_cols = t_desc.nloen.iter().copied().max().unwrap_or(0);
        let first_n = t_desc.nloen.first().copied().unwrap_or(0);
        let is_regular_tgt = t_desc.nloen.iter().all(|&n| n == first_n);
        Conservative2ndKernel::SeparableRings {
            src_geom,
            rows,
            lon_tables,
            max_tgt_cols,
            is_regular_tgt,
            tgt_nlon: first_n,
        }
    }

    /// Return which specialized internal engine is used (`"separable_rings"`, `"healpix_quadtree"`, or `"sparse_csr"`).
    pub fn engine_name(&self) -> &'static str {
        match self.kernel {
            Conservative2ndKernel::SeparableRings { .. } => "separable_rings",
            Conservative2ndKernel::HealpixQuadtree { .. } => "healpix_quadtree",
            Conservative2ndKernel::SparseCsr { .. } => "sparse_csr",
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn apply_field_into<T: FullposFloat>(
        &self,
        src: &[T],
        src_mask: Option<&[bool]>,
        out: &mut [T],
        limiter: SlopeLimiter,
        missing_mode: MissingValueMode,
        coeffs_buf: &mut Vec<[f64; 4]>,
        parallelize_inner: bool,
    ) {
        debug_assert_eq!(src.len(), self.n_src);
        debug_assert_eq!(out.len(), self.n_tgt);
        if self.n_tgt == 0 {
            return;
        }

        match &self.kernel {
            Conservative2ndKernel::SeparableRings {
                src_geom,
                rows,
                lon_tables,
                max_tgt_cols,
                is_regular_tgt,
                tgt_nlon,
            } => {
                if coeffs_buf.len() != self.n_src {
                    coeffs_buf.resize(self.n_src, [0.0; 4]);
                }
                src_geom.compute_coeffs(
                    src,
                    src_mask,
                    limiter,
                    true,
                    coeffs_buf,
                    parallelize_inner,
                );
                let coeffs: &[[f64; 4]] = coeffs_buf;

                let par_strips = parallelize_inner
                    && should_parallelize(self.n_tgt)
                    && rows.len() > CONSERVATIVE_STRIP_ROWS;
                let rows_in_user_order =
                    rows.len() <= 1 || rows[0].tgt_user_off < rows[rows.len() - 1].tgt_user_off;

                if par_strips && *is_regular_tgt && rows_in_user_order {
                    let strip_elems = CONSERVATIVE_STRIP_ROWS * (*tgt_nlon);
                    par_chunks_mut_with_scratch(
                        out,
                        strip_elems,
                        true,
                        || SepRingsScratch2nd::new(*max_tgt_cols),
                        |start, out_strip, scratch| {
                            let base_rt = start / (*tgt_nlon);
                            for (ly, out_row) in out_strip.chunks_exact_mut(*tgt_nlon).enumerate() {
                                eval_separable_2nd_row_with_mode(
                                    src,
                                    coeffs,
                                    src_mask,
                                    lon_tables,
                                    &rows[base_rt + ly],
                                    out_row,
                                    scratch,
                                    missing_mode,
                                );
                            }
                        },
                    );
                } else if par_strips {
                    let mut out_rows_user: Vec<&mut [T]> = Vec::with_capacity(rows.len());
                    if rows_in_user_order {
                        let mut rem = out;
                        for r in rows {
                            let (head, tail) = rem.split_at_mut(r.n_tgt_cols);
                            out_rows_user.push(head);
                            rem = tail;
                        }
                    } else {
                        let mut rem = out;
                        for r in rows.iter().rev() {
                            let (head, tail) = rem.split_at_mut(r.n_tgt_cols);
                            out_rows_user.push(head);
                            rem = tail;
                        }
                        out_rows_user.reverse();
                    }
                    par_chunks_mut_with_scratch(
                        &mut out_rows_user,
                        CONSERVATIVE_STRIP_ROWS,
                        true,
                        || SepRingsScratch2nd::new(*max_tgt_cols),
                        |base_rt, slice_chunk, scratch| {
                            for (ly, out_row) in slice_chunk.iter_mut().enumerate() {
                                eval_separable_2nd_row_with_mode(
                                    src,
                                    coeffs,
                                    src_mask,
                                    lon_tables,
                                    &rows[base_rt + ly],
                                    out_row,
                                    scratch,
                                    missing_mode,
                                );
                            }
                        },
                    );
                } else {
                    let mut scratch = SepRingsScratch2nd::new(*max_tgt_cols);
                    apply_separable_2nd_seq_with_scratch(
                        rows,
                        lon_tables,
                        src,
                        coeffs,
                        src_mask,
                        out,
                        &mut scratch,
                        missing_mode,
                    );
                }
            }
            Conservative2ndKernel::HealpixQuadtree {
                mode,
                src_geom,
                refine_delta_c,
                first_order,
            } => {
                if let Some(plan1) = first_order {
                    if let Ok(res) = plan1.apply_single_with_mode(src, src_mask, missing_mode) {
                        out.copy_from_slice(&res);
                    }
                    return;
                }
                let (Some(geom), Some(delta_c)) = (src_geom.as_ref(), refine_delta_c.as_deref())
                else {
                    unreachable!("HealpixQuadtree without first_order always has Refine geometry");
                };
                if coeffs_buf.len() != self.n_src {
                    coeffs_buf.resize(self.n_src, [0.0; 4]);
                }
                geom.compute_coeffs(src, src_mask, limiter, false, coeffs_buf, parallelize_inner);
                apply_healpix_quadtree_2nd_into(
                    mode,
                    coeffs_buf.as_slice(),
                    delta_c,
                    src,
                    src_mask,
                    out,
                    missing_mode,
                    parallelize_inner,
                );
            }
            Conservative2ndKernel::SparseCsr {
                src_geom,
                row_ptr,
                col_idx,
                weights,
                moments,
            } => {
                if coeffs_buf.len() != self.n_src {
                    coeffs_buf.resize(self.n_src, [0.0; 4]);
                }
                src_geom.compute_coeffs(
                    src,
                    src_mask,
                    limiter,
                    false,
                    coeffs_buf,
                    parallelize_inner,
                );
                let coeffs: &[[f64; 4]] = coeffs_buf;
                let all_valid = missing_mode != MissingValueMode::Heaviest
                    && src_mask.is_none()
                    && src.iter().all(|v| v.is_finite());
                if !all_valid {
                    eval_sparse_csr_2nd_slow(
                        row_ptr,
                        col_idx,
                        weights,
                        moments,
                        src,
                        coeffs,
                        src_mask,
                        out,
                        self.n_tgt,
                        missing_mode,
                        parallelize_inner,
                    );
                    return;
                }
                let eval_fast = |base: usize, out_slice: &mut [T]| {
                    for (k, dst) in out_slice.iter_mut().enumerate() {
                        let t = base + k;
                        let start = row_ptr[t];
                        let end = row_ptr[t + 1];
                        if start == end {
                            *dst = T::from_f64(f64::NAN);
                            continue;
                        }
                        let mut acc = 0.0_f64;
                        for j in start..end {
                            let c = coeffs[col_idx[j] as usize];
                            let m = moments[j];
                            acc += weights[j] * c[0] + m[0] * c[1] + m[1] * c[2] + m[2] * c[3];
                        }
                        *dst = T::from_f64(acc);
                    }
                };
                if parallelize_inner && should_parallelize(self.n_tgt) {
                    par_chunks_mut(out, TARGET_TILE_SIZE, true, |start, chunk| {
                        eval_fast(start, chunk);
                    });
                } else {
                    eval_fast(0, out);
                }
            }
        }
    }

    /// Apply 2nd-order conservative regridding to a single field (`len == n_src`).
    pub fn apply_single_with_mode<T: FullposFloat>(
        &self,
        values: &[T],
        src_mask: Option<&[bool]>,
        limiter: SlopeLimiter,
        missing_mode: MissingValueMode,
    ) -> Result<Vec<T>> {
        if values.len() != self.n_src {
            return Err(FullposError::dim_mismatch(
                format!("{} source cells", self.n_src),
                format!("{} elements", values.len()),
            ));
        }
        if let Some(m) = src_mask {
            if m.len() != self.n_src {
                return Err(FullposError::dim_mismatch(
                    format!("{} source mask entries", self.n_src),
                    format!("{} mask entries", m.len()),
                ));
            }
        }
        if let Conservative2ndKernel::HealpixQuadtree {
            first_order: Some(plan1),
            ..
        } = &self.kernel
        {
            return plan1.apply_single_with_mode(values, src_mask, missing_mode);
        }
        let mut out = vec![T::ZERO; self.n_tgt];
        let mut coeffs_buf = Vec::new();
        self.apply_field_into(
            values,
            src_mask,
            &mut out,
            limiter,
            missing_mode,
            &mut coeffs_buf,
            true,
        );
        Ok(out)
    }

    /// Apply 2nd-order conservative regridding to a field-major batch `(nfields, n_src) -> (nfields, n_tgt)`.
    pub fn apply_batch_with_mode<T: FullposFloat>(
        &self,
        values: &[T],
        nfields: usize,
        src_mask: Option<&[bool]>,
        limiter: SlopeLimiter,
        missing_mode: MissingValueMode,
    ) -> Result<Vec<T>> {
        let (out_len, per_field_mask) = validate_batch_and_mask(
            "conservative_2nd",
            values.len(),
            self.n_src,
            self.n_tgt,
            nfields,
            src_mask,
            false,
        )?;
        if let Conservative2ndKernel::HealpixQuadtree {
            first_order: Some(plan1),
            ..
        } = &self.kernel
        {
            return plan1.apply_batch_with_mode(values, nfields, src_mask, missing_mode);
        }

        let mut out = vec![T::ZERO; out_len];
        if self.n_tgt == 0 {
            return Ok(out);
        }

        if allow_outer_batch_parallel(
            nfields,
            self.n_src,
            out_len,
            self.n_src.saturating_mul(core::mem::size_of::<[f64; 4]>()),
        ) {
            if let Conservative2ndKernel::SeparableRings {
                src_geom,
                rows,
                lon_tables,
                max_tgt_cols,
                ..
            } = &self.kernel
            {
                let n_tgt = self.n_tgt;
                let n_src = self.n_src;
                par_chunks_mut_with_scratch(
                    &mut out,
                    n_tgt,
                    true,
                    || {
                        (
                            vec![[0.0; 4]; n_src],
                            SepRingsScratch2nd::new(*max_tgt_cols),
                        )
                    },
                    |start, out_f, (coeffs_buf, scratch)| {
                        let f = start / n_tgt;
                        let src_f = &values[f * n_src..(f + 1) * n_src];
                        let mask_f = slice_mask_for_field(src_mask, per_field_mask, f, n_src);
                        src_geom.compute_coeffs(src_f, mask_f, limiter, true, coeffs_buf, false);
                        apply_separable_2nd_seq_with_scratch(
                            rows,
                            lon_tables,
                            src_f,
                            coeffs_buf,
                            mask_f,
                            out_f,
                            scratch,
                            missing_mode,
                        );
                    },
                );
                return Ok(out);
            }
            let n_tgt = self.n_tgt;
            let n_src = self.n_src;
            par_chunks_mut_with_scratch(
                &mut out,
                n_tgt,
                true,
                || vec![[0.0; 4]; n_src],
                |start, out_f, coeffs_buf| {
                    let f = start / n_tgt;
                    let src_f = &values[f * n_src..(f + 1) * n_src];
                    let mask_f = slice_mask_for_field(src_mask, per_field_mask, f, n_src);
                    self.apply_field_into(
                        src_f,
                        mask_f,
                        out_f,
                        limiter,
                        missing_mode,
                        coeffs_buf,
                        false,
                    );
                },
            );
        } else if nfields > 1 {
            let par_inner = should_parallelize(out_len);
            let mut coeffs_buf = vec![[0.0; 4]; self.n_src];
            if let Conservative2ndKernel::SeparableRings {
                src_geom,
                rows,
                lon_tables,
                max_tgt_cols,
                ..
            } = &self.kernel
            {
                let par_strips = par_inner
                    && should_parallelize(self.n_tgt)
                    && rows.len() > CONSERVATIVE_STRIP_ROWS;
                if !par_strips {
                    let mut scratch = SepRingsScratch2nd::new(*max_tgt_cols);
                    for (f, (out_f, src_f)) in out
                        .chunks_exact_mut(self.n_tgt)
                        .zip(values.chunks_exact(self.n_src))
                        .enumerate()
                    {
                        let mask_f = slice_mask_for_field(src_mask, per_field_mask, f, self.n_src);
                        src_geom.compute_coeffs(
                            src_f,
                            mask_f,
                            limiter,
                            true,
                            &mut coeffs_buf,
                            par_inner,
                        );
                        apply_separable_2nd_seq_with_scratch(
                            rows,
                            lon_tables,
                            src_f,
                            &coeffs_buf,
                            mask_f,
                            out_f,
                            &mut scratch,
                            missing_mode,
                        );
                    }
                    return Ok(out);
                }
            }
            for (f, (out_f, src_f)) in out
                .chunks_exact_mut(self.n_tgt)
                .zip(values.chunks_exact(self.n_src))
                .enumerate()
            {
                let mask_f = slice_mask_for_field(src_mask, per_field_mask, f, self.n_src);
                self.apply_field_into(
                    src_f,
                    mask_f,
                    out_f,
                    limiter,
                    missing_mode,
                    &mut coeffs_buf,
                    par_inner,
                );
            }
        } else {
            let mut coeffs_buf = Vec::new();
            self.apply_field_into(
                values,
                src_mask,
                &mut out,
                limiter,
                missing_mode,
                &mut coeffs_buf,
                true,
            );
        }
        Ok(out)
    }
}

const MAX_COEFFS_SCRATCH_BYTES: usize = 64 * 1024 * 1024;
const LARGE_SRC_COEFFS_THRESHOLD: usize = 131_072;

#[inline]
pub(crate) fn allow_outer_batch_parallel(
    nfields: usize,
    n_src: usize,
    out_len: usize,
    per_worker_bytes: usize,
) -> bool {
    if nfields <= 1 || !should_parallelize(out_len) {
        return false;
    }
    let n_threads = fullpos_core::active_rayon_threads();
    nfields >= n_threads
        && n_src < LARGE_SRC_COEFFS_THRESHOLD
        && n_threads.saturating_mul(per_worker_bytes) <= MAX_COEFFS_SCRATCH_BYTES
}

/// Source pressure thickness `dp` representation for [`apply_mass_weighted_conservative_batch`].
pub enum MassWeightDpInput<'a, T: FullposFloat> {
    /// Explicit layer thickness array: either `(nfields, n_src)` (`shared == false`)
    /// or `(n_src,)` (`shared == true`) broadcast across all fields.
    Explicit { dp: &'a [T], shared: bool },
    /// On-the-fly hybrid level thickness `|(a_{k+1} - a_k) + (b_{k+1} - b_k) * sp|`
    /// avoiding full 3D `dp` allocation on the caller side.
    HybridSp {
        sp: &'a [T],
        n_sp_fields: usize,
        da: &'a [f64],
        db: &'a [f64],
        nlev: usize,
        inner_stride: usize,
    },
}

pub(crate) enum MassWeightPlan {
    First(Arc<ConservativePlan>),
    Second(Arc<Conservative2ndPlan>),
}

impl MassWeightPlan {
    pub(crate) fn build(order: u8, src: &ConservativeGrid, tgt: &ConservativeGrid) -> Result<Self> {
        match order {
            1 => Ok(Self::First(
                global_conservative_cache().get_or_build(src, tgt)?,
            )),
            2 => {
                let p2 = global_conservative_2nd_cache().get_or_build(src, tgt)?;
                if let Conservative2ndKernel::HealpixQuadtree {
                    first_order: Some(p1),
                    ..
                } = &p2.kernel
                {
                    Ok(Self::First(Arc::clone(p1)))
                } else {
                    Ok(Self::Second(p2))
                }
            }
            other => Err(FullposError::InvalidArgument(format!(
                "conservative remapping order must be 1 or 2, got {other}"
            ))),
        }
    }

    #[inline]
    pub(crate) fn is_first_order(&self) -> bool {
        matches!(self, Self::First(_))
    }

    #[inline]
    pub(crate) fn n_src(&self) -> usize {
        match self {
            Self::First(p) => p.n_src,
            Self::Second(p) => p.n_src,
        }
    }

    #[inline]
    pub(crate) fn n_tgt(&self) -> usize {
        match self {
            Self::First(p) => p.n_tgt,
            Self::Second(p) => p.n_tgt,
        }
    }

    pub(crate) fn worker_scratch_bytes(&self, elem_bytes: usize, return_dp: bool) -> usize {
        let n_src = self.n_src();
        let n_tgt = self.n_tgt();
        let dp_tgt_bytes = if return_dp {
            0
        } else {
            n_tgt.saturating_mul(elem_bytes)
        };
        let src_bytes = n_src.saturating_mul(2 * elem_bytes);
        let coeffs_bytes = match self {
            Self::First(_) => 0,
            Self::Second(_) => n_src.saturating_mul(core::mem::size_of::<[f64; 4]>()),
        };
        src_bytes
            .saturating_add(dp_tgt_bytes)
            .saturating_add(coeffs_bytes)
    }

    pub(crate) fn new_remap_scratch(&self) -> MassWeightRemapScratch {
        match self {
            Self::First(p1) => MassWeightRemapScratch {
                plan1_scratch: Some(p1.new_scratch()),
                coeffs_buf: Vec::new(),
                sep2_scratch: None,
            },
            Self::Second(p2) => {
                let sep2_scratch = match &p2.kernel {
                    Conservative2ndKernel::SeparableRings { max_tgt_cols, .. } => {
                        Some(SepRingsScratch2nd::new(*max_tgt_cols))
                    }
                    _ => None,
                };
                MassWeightRemapScratch {
                    plan1_scratch: None,
                    coeffs_buf: Vec::new(),
                    sep2_scratch,
                }
            }
        }
    }

    fn new_worker<T: FullposFloat>(&self) -> MassWeightWorker<T> {
        MassWeightWorker {
            m_src_buf: Vec::new(),
            dp_eff_buf: Vec::new(),
            dp_tgt_buf: Vec::new(),
            remap: self.new_remap_scratch(),
        }
    }
}

pub(crate) struct MassWeightRemapScratch {
    plan1_scratch: Option<ConservativePlanScratch>,
    coeffs_buf: Vec<[f64; 4]>,
    sep2_scratch: Option<SepRingsScratch2nd>,
}

struct MassWeightWorker<T: FullposFloat> {
    m_src_buf: Vec<T>,
    dp_eff_buf: Vec<T>,
    dp_tgt_buf: Vec<T>,
    remap: MassWeightRemapScratch,
}

#[inline]
#[allow(clippy::too_many_arguments)]
pub(crate) fn remap_field_with_scratch<T: FullposFloat>(
    plan: &MassWeightPlan,
    scratch_box: &mut MassWeightRemapScratch,
    src: &[T],
    mask_f: Option<&[bool]>,
    out: &mut [T],
    limiter: SlopeLimiter,
    missing_mode: MissingValueMode,
    par_inner: bool,
) {
    match plan {
        MassWeightPlan::First(p1) => {
            if let Some(scratch) = scratch_box.plan1_scratch.as_mut() {
                p1.apply_field_into_with_scratch(
                    src,
                    mask_f,
                    out,
                    missing_mode,
                    scratch,
                    par_inner,
                );
            } else {
                let mut tmp = p1.new_scratch();
                p1.apply_field_into_with_scratch(
                    src,
                    mask_f,
                    out,
                    missing_mode,
                    &mut tmp,
                    par_inner,
                );
            }
        }
        MassWeightPlan::Second(p2) => {
            if let Conservative2ndKernel::SeparableRings {
                src_geom,
                rows,
                lon_tables,
                max_tgt_cols,
                ..
            } = &p2.kernel
            {
                let par_strips = par_inner
                    && should_parallelize(p2.n_tgt)
                    && rows.len() > CONSERVATIVE_STRIP_ROWS;
                if !par_strips {
                    if scratch_box.coeffs_buf.len() != p2.n_src {
                        scratch_box.coeffs_buf.resize(p2.n_src, [0.0; 4]);
                    }
                    src_geom.compute_coeffs(
                        src,
                        mask_f,
                        limiter,
                        true,
                        &mut scratch_box.coeffs_buf,
                        par_inner,
                    );
                    let scratch = scratch_box
                        .sep2_scratch
                        .get_or_insert_with(|| SepRingsScratch2nd::new(*max_tgt_cols));
                    apply_separable_2nd_seq_with_scratch(
                        rows,
                        lon_tables,
                        src,
                        &scratch_box.coeffs_buf,
                        mask_f,
                        out,
                        scratch,
                        missing_mode,
                    );
                    return;
                }
            }
            p2.apply_field_into(
                src,
                mask_f,
                out,
                limiter,
                missing_mode,
                &mut scratch_box.coeffs_buf,
                par_inner,
            );
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn process_mass_weighted_field<T: FullposFloat>(
    plan: &MassWeightPlan,
    worker: &mut MassWeightWorker<T>,
    q_f: &[T],
    dp_input: &MassWeightDpInput<'_, T>,
    field_idx: usize,
    mask_f: Option<&[bool]>,
    q_out_f: &mut [T],
    dp_out_opt: Option<&mut [T]>,
    limiter: SlopeLimiter,
    missing_mode: MissingValueMode,
    empty_error: bool,
    empty_fill: f64,
    par_inner: bool,
    has_empty: &AtomicBool,
) {
    let n_src = plan.n_src();
    let n_tgt = plan.n_tgt();
    if worker.m_src_buf.len() != n_src {
        worker.m_src_buf.resize(n_src, T::ZERO);
    }

    let explicit_dp_slice: Option<&[T]> = match dp_input {
        MassWeightDpInput::Explicit { dp, shared } => {
            let dp_f = if *shared {
                *dp
            } else {
                &dp[field_idx * n_src..(field_idx + 1) * n_src]
            };
            let all_finite = if par_inner && should_parallelize(n_src) {
                let all_ok = AtomicBool::new(true);
                par_chunks_mut(
                    &mut worker.m_src_buf,
                    TARGET_TILE_SIZE,
                    true,
                    |start, m_c| {
                        let len = m_c.len();
                        let q_c = &q_f[start..start + len];
                        let dp_c = &dp_f[start..start + len];
                        let mut finite = true;
                        for k in 0..len {
                            let qv = q_c[k].to_f64();
                            let dv = dp_c[k].to_f64();
                            if qv.is_finite() && dv.is_finite() {
                                m_c[k] = T::from_f64(qv * dv);
                            } else {
                                m_c[k] = T::from_f64(f64::NAN);
                                finite = false;
                            }
                        }
                        if !finite {
                            all_ok.store(false, Ordering::Relaxed);
                        }
                    },
                );
                all_ok.load(Ordering::Relaxed)
            } else {
                let mut finite = true;
                for k in 0..n_src {
                    let qv = q_f[k].to_f64();
                    let dv = dp_f[k].to_f64();
                    if qv.is_finite() && dv.is_finite() {
                        worker.m_src_buf[k] = T::from_f64(qv * dv);
                    } else {
                        worker.m_src_buf[k] = T::from_f64(f64::NAN);
                        finite = false;
                    }
                }
                finite
            };
            if all_finite {
                Some(dp_f)
            } else {
                if worker.dp_eff_buf.len() != n_src {
                    worker.dp_eff_buf.resize(n_src, T::ZERO);
                }
                let nan_t = T::from_f64(f64::NAN);
                if par_inner && should_parallelize(n_src) {
                    par_chunks_mut(
                        &mut worker.dp_eff_buf,
                        TARGET_TILE_SIZE,
                        true,
                        |start, de_c| {
                            let len = de_c.len();
                            let q_c = &q_f[start..start + len];
                            let dp_c = &dp_f[start..start + len];
                            for k in 0..len {
                                de_c[k] = if q_c[k].to_f64().is_finite()
                                    && dp_c[k].to_f64().is_finite()
                                {
                                    dp_c[k]
                                } else {
                                    nan_t
                                };
                            }
                        },
                    );
                } else {
                    for k in 0..n_src {
                        worker.dp_eff_buf[k] =
                            if q_f[k].to_f64().is_finite() && dp_f[k].to_f64().is_finite() {
                                dp_f[k]
                            } else {
                                nan_t
                            };
                    }
                }
                None
            }
        }
        MassWeightDpInput::HybridSp {
            sp,
            n_sp_fields,
            da,
            db,
            nlev,
            inner_stride,
        } => {
            if worker.dp_eff_buf.len() != n_src {
                worker.dp_eff_buf.resize(n_src, T::ZERO);
            }
            let lev = (field_idx / *inner_stride) % *nlev;
            let sp_raw = (field_idx / ((*nlev) * (*inner_stride))) * (*inner_stride)
                + (field_idx % *inner_stride);
            let sp_row = if *n_sp_fields == 1 { 0 } else { sp_raw };
            let sp_f = &sp[sp_row * n_src..(sp_row + 1) * n_src];
            let a_k = da[lev];
            let b_k = db[lev];
            let nan_t = T::from_f64(f64::NAN);
            if par_inner && should_parallelize(n_src) {
                par_chunks_mut_2(
                    &mut worker.m_src_buf,
                    &mut worker.dp_eff_buf,
                    TARGET_TILE_SIZE,
                    true,
                    |start, m_c, de_c| {
                        let len = m_c.len();
                        let q_c = &q_f[start..start + len];
                        let sp_c = &sp_f[start..start + len];
                        for k in 0..len {
                            let qv = q_c[k].to_f64();
                            let sv = sp_c[k].to_f64();
                            if qv.is_finite() && sv.is_finite() {
                                let d = (a_k + b_k * sv).abs();
                                de_c[k] = T::from_f64(d);
                                m_c[k] = T::from_f64(qv * d);
                            } else {
                                de_c[k] = nan_t;
                                m_c[k] = nan_t;
                            }
                        }
                    },
                );
            } else {
                for k in 0..n_src {
                    let qv = q_f[k].to_f64();
                    let sv = sp_f[k].to_f64();
                    if qv.is_finite() && sv.is_finite() {
                        let d = (a_k + b_k * sv).abs();
                        worker.dp_eff_buf[k] = T::from_f64(d);
                        worker.m_src_buf[k] = T::from_f64(qv * d);
                    } else {
                        worker.dp_eff_buf[k] = nan_t;
                        worker.m_src_buf[k] = nan_t;
                    }
                }
            }
            None
        }
    };

    remap_field_with_scratch(
        plan,
        &mut worker.remap,
        &worker.m_src_buf,
        mask_f,
        q_out_f,
        limiter,
        missing_mode,
        par_inner,
    );

    let dp_tgt_f: &mut [T] = match dp_out_opt {
        Some(slice) => slice,
        None => {
            if worker.dp_tgt_buf.len() != n_tgt {
                worker.dp_tgt_buf.resize(n_tgt, T::ZERO);
            }
            &mut worker.dp_tgt_buf
        }
    };
    let dp_src_slice = explicit_dp_slice.unwrap_or(&worker.dp_eff_buf);
    remap_field_with_scratch(
        plan,
        &mut worker.remap,
        dp_src_slice,
        mask_f,
        dp_tgt_f,
        limiter,
        missing_mode,
        par_inner,
    );

    let nan_t = T::from_f64(f64::NAN);
    let fill_t = T::from_f64(empty_fill);
    let divide_chunk = |q_c: &mut [T], dp_c: &[T]| {
        let mut local_empty = false;
        for (q_slot, &d_val) in q_c.iter_mut().zip(dp_c.iter()) {
            let m = q_slot.to_f64();
            let d = d_val.to_f64();
            if m.is_finite() && d.is_finite() {
                if d > 0.0 {
                    *q_slot = T::from_f64(m / d);
                } else {
                    local_empty = true;
                    *q_slot = fill_t;
                }
            } else {
                local_empty = true;
                *q_slot = nan_t;
            }
        }
        if empty_error && local_empty {
            has_empty.store(true, Ordering::Relaxed);
        }
    };
    if par_inner && should_parallelize(n_tgt) {
        par_chunks_mut(q_out_f, TARGET_TILE_SIZE, true, |start, q_c| {
            let len = q_c.len();
            divide_chunk(q_c, &dp_tgt_f[start..start + len]);
        });
    } else {
        divide_chunk(q_out_f, dp_tgt_f);
    }
}

/// Fused native mass-weighted conservative remapping (`q` over `dp`) supporting `order=1` and
/// `order=2` with shared overlap weights, zero intermediate full-batch Python arrays, and bounded
/// per-worker scratch memory.
#[allow(clippy::too_many_arguments)]
pub fn apply_mass_weighted_conservative_batch<T: FullposFloat>(
    q: &[T],
    dp_input: MassWeightDpInput<'_, T>,
    nfields: usize,
    src: &ConservativeGrid,
    tgt: &ConservativeGrid,
    order: u8,
    limiter: SlopeLimiter,
    src_mask: Option<&[bool]>,
    missing_mode: MissingValueMode,
    empty_error: bool,
    empty_fill: f64,
    return_dp: bool,
) -> Result<(Vec<T>, Option<Vec<T>>)> {
    let plan = MassWeightPlan::build(order, src, tgt)?;
    let n_src = plan.n_src();
    let n_tgt = plan.n_tgt();
    let dp_meta = match &dp_input {
        MassWeightDpInput::Explicit { dp, shared } => MwDpMeta::Explicit {
            dp_len: dp.len(),
            shared: *shared,
        },
        MassWeightDpInput::HybridSp {
            sp,
            n_sp_fields,
            da,
            db,
            nlev,
            inner_stride,
        } => MwDpMeta::HybridSp {
            sp_len: sp.len(),
            n_sp_fields: *n_sp_fields,
            da,
            db,
            nlev: *nlev,
            inner_stride: *inner_stride,
        },
    };
    if let MassWeightDpInput::Explicit { dp, .. } = &dp_input {
        validate_mw_dp_non_negative("mass-weighted conservative", dp)?;
    }
    let (out_len, per_field_mask) = validate_mw_inputs(
        "mass-weighted conservative",
        q.len(),
        &dp_meta,
        n_src,
        n_tgt,
        nfields,
        src_mask,
        false,
    )?;

    let mut q_out = vec![T::ZERO; out_len];
    let mut dp_out = return_dp.then(|| vec![T::ZERO; out_len]);
    if n_tgt == 0 {
        return Ok((q_out, dp_out));
    }

    let has_empty = AtomicBool::new(false);
    let use_outer_par = allow_outer_batch_parallel(
        nfields,
        n_src,
        out_len,
        plan.worker_scratch_bytes(core::mem::size_of::<T>(), return_dp),
    );
    let par_inner = !use_outer_par && (should_parallelize(out_len) || should_parallelize(n_src));

    run_mass_weighted_typed(
        &plan,
        q,
        dp_input,
        n_src,
        n_tgt,
        src_mask,
        per_field_mask,
        &mut q_out,
        dp_out.as_deref_mut(),
        limiter,
        missing_mode,
        empty_error,
        empty_fill,
        use_outer_par,
        par_inner,
        &has_empty,
    );

    if empty_error && has_empty.load(Ordering::Relaxed) {
        return Err(FullposError::InvalidArgument(
            "mass_weighted_conservative_interpolate encountered target cell(s) with non-positive or missing dp_tgt".to_string(),
        ));
    }
    Ok((q_out, dp_out))
}

#[allow(clippy::too_many_arguments)]
fn run_mass_weighted_typed<T: FullposFloat>(
    plan: &MassWeightPlan,
    q: &[T],
    dp_input: MassWeightDpInput<'_, T>,
    n_src: usize,
    n_tgt: usize,
    src_mask: Option<&[bool]>,
    per_field_mask: bool,
    q_out: &mut [T],
    mut dp_out: Option<&mut [T]>,
    limiter: SlopeLimiter,
    missing_mode: MissingValueMode,
    empty_error: bool,
    empty_fill: f64,
    use_outer_par: bool,
    par_inner: bool,
    has_empty: &AtomicBool,
) {
    if use_outer_par {
        if let Some(dp_vec) = dp_out.as_deref_mut() {
            let jobs: Vec<_> = q_out
                .chunks_exact_mut(n_tgt)
                .zip(dp_vec.chunks_exact_mut(n_tgt))
                .enumerate()
                .collect();
            par_for_each_vec_with_scratch(
                jobs,
                true,
                || plan.new_worker::<T>(),
                |(f, (q_out_f, dp_out_f)), worker| {
                    let q_f = &q[f * n_src..(f + 1) * n_src];
                    let mask_f = slice_mask_for_field(src_mask, per_field_mask, f, n_src);
                    process_mass_weighted_field(
                        plan,
                        worker,
                        q_f,
                        &dp_input,
                        f,
                        mask_f,
                        q_out_f,
                        Some(dp_out_f),
                        limiter,
                        missing_mode,
                        empty_error,
                        empty_fill,
                        false,
                        has_empty,
                    );
                },
            );
        } else {
            par_chunks_mut_with_scratch(
                q_out,
                n_tgt,
                true,
                || plan.new_worker::<T>(),
                |start, q_out_f, worker| {
                    let f = start / n_tgt;
                    let q_f = &q[f * n_src..(f + 1) * n_src];
                    let mask_f = slice_mask_for_field(src_mask, per_field_mask, f, n_src);
                    process_mass_weighted_field(
                        plan,
                        worker,
                        q_f,
                        &dp_input,
                        f,
                        mask_f,
                        q_out_f,
                        None,
                        limiter,
                        missing_mode,
                        empty_error,
                        empty_fill,
                        false,
                        has_empty,
                    );
                },
            );
        }
    } else {
        let mut worker = plan.new_worker::<T>();
        if let Some(dp_vec) = dp_out.as_deref_mut() {
            for (f, ((q_out_f, dp_out_f), q_f)) in q_out
                .chunks_exact_mut(n_tgt)
                .zip(dp_vec.chunks_exact_mut(n_tgt))
                .zip(q.chunks_exact(n_src))
                .enumerate()
            {
                let mask_f = slice_mask_for_field(src_mask, per_field_mask, f, n_src);
                process_mass_weighted_field(
                    plan,
                    &mut worker,
                    q_f,
                    &dp_input,
                    f,
                    mask_f,
                    q_out_f,
                    Some(dp_out_f),
                    limiter,
                    missing_mode,
                    empty_error,
                    empty_fill,
                    par_inner,
                    has_empty,
                );
            }
        } else {
            for (f, (q_out_f, q_f)) in q_out
                .chunks_exact_mut(n_tgt)
                .zip(q.chunks_exact(n_src))
                .enumerate()
            {
                let mask_f = slice_mask_for_field(src_mask, per_field_mask, f, n_src);
                process_mass_weighted_field(
                    plan,
                    &mut worker,
                    q_f,
                    &dp_input,
                    f,
                    mask_f,
                    q_out_f,
                    None,
                    limiter,
                    missing_mode,
                    empty_error,
                    empty_fill,
                    par_inner,
                    has_empty,
                );
            }
        }
    }
}

#[derive(Debug)]
struct Conservative2ndCacheKey {
    src_fp: Fingerprint,
    tgt_fp: Fingerprint,
    src_grid: ConservativeGrid,
    tgt_grid: ConservativeGrid,
}

/// Thread-safe bounded-LRU cache for [`Conservative2ndPlan`] instances (`MAX_CACHED_PLANS = 8`).
#[derive(Debug, Default)]
pub struct Conservative2ndPlanCache {
    cache: BoundedLruCache<Conservative2ndCacheKey, Conservative2ndPlan>,
}

impl Conservative2ndPlanCache {
    /// Create an empty bounded LRU 2nd-order conservative plan cache.
    pub fn new() -> Self {
        Self::default()
    }

    /// Return current count of cached 2nd-order conservative plans.
    pub fn len(&self) -> usize {
        self.cache.len()
    }

    /// Return `true` when no plans are cached.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Retrieve a cached [`Conservative2ndPlan`] or build and insert a new one.
    pub fn get_or_build(
        &self,
        src: &ConservativeGrid,
        tgt: &ConservativeGrid,
    ) -> Result<Arc<Conservative2ndPlan>> {
        let src_fp = src.fingerprint();
        let tgt_fp = tgt.fingerprint();

        if let Some(hit) = self.cache.get_by(|k| {
            k.src_fp == src_fp
                && k.tgt_fp == tgt_fp
                && k.src_grid.exact_eq(src)
                && k.tgt_grid.exact_eq(tgt)
        }) {
            return Ok(hit);
        }

        let plan = Arc::new(Conservative2ndPlan::build(src, tgt)?);
        let key = Conservative2ndCacheKey {
            src_fp,
            tgt_fp,
            src_grid: src.clone(),
            tgt_grid: tgt.clone(),
        };
        Ok(self.cache.insert_or_get(key, plan, |a, b| {
            a.src_fp == b.src_fp
                && a.tgt_fp == b.tgt_fp
                && a.src_grid.exact_eq(&b.src_grid)
                && a.tgt_grid.exact_eq(&b.tgt_grid)
        }))
    }

    /// Evict all cached [`Conservative2ndPlan`] entries.
    pub fn clear(&self) {
        self.cache.clear();
    }

    /// Update the maximum cached entries and immediately evict oldest excess entries.
    pub fn set_max_entries(&self, max_entries: usize) {
        self.cache.set_max_entries(max_entries);
    }
}

static GLOBAL_CONSERVATIVE_2ND_CACHE: OnceLock<Conservative2ndPlanCache> = OnceLock::new();

/// Access the process-wide [`Conservative2ndPlanCache`].
pub fn global_conservative_2nd_cache() -> &'static Conservative2ndPlanCache {
    GLOBAL_CONSERVATIVE_2ND_CACHE.get_or_init(Conservative2ndPlanCache::new)
}

/// Clear all cached 2nd-order conservative regridding plans.
pub fn clear_conservative_2nd_caches() {
    if let Some(cache) = GLOBAL_CONSERVATIVE_2ND_CACHE.get() {
        cache.clear();
    }
}

pub(crate) fn sync_conservative_2nd_cache_limit() {
    if let Some(cache) = GLOBAL_CONSERVATIVE_2ND_CACHE.get() {
        cache.set_max_entries(runtime_config::horizontal_plan_cache_size());
    }
}

/// High-level batched 2nd-order area-weighted conservative regridding `(nfields, n_src) -> (nfields, n_tgt)`.
pub fn apply_conservative_2nd_batch_with_mode<T: FullposFloat>(
    values: &[T],
    nfields: usize,
    src: &ConservativeGrid,
    tgt: &ConservativeGrid,
    src_mask: Option<&[bool]>,
    limiter: SlopeLimiter,
    missing_mode: MissingValueMode,
) -> Result<Vec<T>> {
    let plan = global_conservative_2nd_cache().get_or_build(src, tgt)?;
    plan.apply_batch_with_mode(values, nfields, src_mask, limiter, missing_mode)
}

/// High-level single-field 2nd-order area-weighted conservative regridding.
pub fn apply_conservative_2nd_single_with_mode<T: FullposFloat>(
    values: &[T],
    src: &ConservativeGrid,
    tgt: &ConservativeGrid,
    src_mask: Option<&[bool]>,
    limiter: SlopeLimiter,
    missing_mode: MissingValueMode,
) -> Result<Vec<T>> {
    let plan = global_conservative_2nd_cache().get_or_build(src, tgt)?;
    plan.apply_single_with_mode(values, src_mask, limiter, missing_mode)
}
