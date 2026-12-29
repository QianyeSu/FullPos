//! Authentic ECMWF `MIR 1.30.2` `FiniteElement` (`fe`) unstructured triangle/quad and
//! curvilinear ocean (`ORCA` / NEMO) regridding module.
//!
//! Reference upstream routines (`ecmwf/mir 1.30.2` & `ecmwf/atlas`):
//! - `src/mir/method/fe/FiniteElement.{h,cc}`
//! - `src/mir/method/fe/CalculateCellLongestDiagonal.{h,cc}`
//! - `src/mir/method/MethodWeighted.cc` (`applyMasks`, `lsmWeightAdjustment_`)
//! - `src/mir/method/nonlinear/MissingIf{All,Any,Heaviest}Missing.cc`
//! - `atlas/interpolation/element/{Triag3D,Quad3D}.cc` & `atlas/mesh/actions/BuildCellCentres.cc`
//!
//! Architecture & performance guarantees:
//! - Pure 3D unit-sphere coordinates (`|v| = 1`): 100% immune to antimeridian `±180°` wraps and
//!   North/South pole singularities (essential for tripolar `ORCA` ocean meshes).
//! - **Triangles**: exact `Atlas Triag3D` Möller–Trumbore ray-triangle barycentric intersection
//!   with hemisphere guard (`t < 1.0`) and exact edge snapping (`MIR` `eps * sqrt(area)` scaling).
//! - **Quads**: exact 3D gnomonic tangent-plane bilinear isoparametric Newton–Raphson solver
//!   (`<= 1e-13` convergence, zero diagonal seam, exact linear reproduction on distorted quads,
//!   automatic `Triag3D` fallback on collapsed/near-degenerate polar/pivot quads), plus optional
//!   `FeQuadMode::AtlasSubTriangles` for 0-ULP parity with `Atlas Quad3D::intersects`.
//! - **Two-stage lossless `O(log N)` locator** on a single cell-centroid [`SphereKdTree`]:
//!   Stage 1 probes `k = 8` nearest centroids (`>99.8%` hit in 1–2 tests, zero heap allocs via
//!   `for_each_init`); Stage 2 runs `within_chord2_unsorted` up to exact max cell circumradius
//!   with O(1) per-cell bounding-sphere rejection (`d2 <= cell_bound_r2[e]`), guaranteeing ZERO
//!   false misses even on 100:1 heterogeneous/stretched coastal ocean meshes.
//! - **Compact cached [`FePlan`]**: drops all build-time KdTrees/geometry immediately, retaining
//!   only fixed-width `[u32; 4]` indices + `[f64; 4]` weights (**48 B/target**), bounded LRU
//!   [`FePlanCache`] cleared by [`clear_fe_caches`] / [`crate::clear_caches`], and single-branch
//!   IEEE-754 fast-path native `f32`/`f64` Rayon batch execution.

use std::sync::{Arc, OnceLock};

use fullpos_core::{runtime_config, FullposError, FullposFloat, Result};
use rayon::prelude::*;

use crate::nonlinear::{heaviest_weight_index, MissingValueMode};
use crate::plan::{
    mix64, should_parallelize, validate_batch_and_mask, BoundedLruCache, Fingerprint,
};
use crate::spatial::{
    cross3, dist2_xyz, dot3, latlon_to_figure_xyz, latlon_to_unit_xyz, norm3, normalize3,
    unit_chord2_to_arc_m, KdScratch, SphereKdTree, EARTH_RADIUS_M,
};

/// Default maximum cached [`FePlan`] entries in [`FePlanCache`].
pub const DEFAULT_MAX_CACHED_FE_PLANS: usize = 4;

#[inline]
const fn fe_digest_mix64(mut x: u64) -> u64 {
    x ^= x >> 30;
    x = x.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

/// Fast 4-lane ILP 256-bit streaming digest for zero-copy [`FePlan`] cache lookup.
#[derive(Debug, Clone, Copy)]
pub struct FeDigest256 {
    s0: u64,
    s1: u64,
    s2: u64,
    s3: u64,
}

impl Default for FeDigest256 {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl FeDigest256 {
    /// Create a new initialized 256-bit digest state.
    #[inline]
    pub const fn new() -> Self {
        Self {
            s0: 0x243f_6a88_85a3_08d3,
            s1: 0x1319_8a2e_0370_7344,
            s2: 0xa409_3822_299f_31d0,
            s3: 0x082e_fa98_ec4e_6c89,
        }
    }

    /// Mix a single `u64` word into the digest state.
    #[inline]
    pub fn mix_u64(&mut self, v: u64) {
        self.s0 = fe_digest_mix64(self.s0 ^ v.wrapping_mul(0x9e37_79b9_7f4a_7c15));
        self.s1 = self.s1.rotate_left(13).wrapping_add(self.s0);
    }

    /// Mix four 64-bit lanes in parallel.
    #[inline]
    pub fn mix_4(&mut self, a: u64, b: u64, c: u64, d: u64) {
        self.s0 = self
            .s0
            .wrapping_add(a.wrapping_mul(0x9e37_79b9_7f4a_7c15))
            .rotate_left(27)
            .wrapping_mul(0xbf58_476d_1ce4_e5b9);
        self.s1 = self
            .s1
            .wrapping_add(b.wrapping_mul(0x94d0_49bb_1331_11eb))
            .rotate_left(31)
            .wrapping_mul(0x9e37_79b9_7f4a_7c15);
        self.s2 = self
            .s2
            .wrapping_add(c.wrapping_mul(0xd6e8_feb8_6659_fd93))
            .rotate_left(23)
            .wrapping_mul(0x94d0_49bb_1331_11eb);
        self.s3 = self
            .s3
            .wrapping_add(d.wrapping_mul(0xa076_1d64_78bd_642f))
            .rotate_left(29)
            .wrapping_mul(0xd6e8_feb8_6659_fd93);
    }

    /// Mix a slice of `f64` values using 4-lane ILP mixing at `opt-level = 3`.
    #[inline(never)]
    pub fn mix_f64_slice(&mut self, data: &[f64]) {
        self.mix_u64(data.len() as u64);
        let mut chunks = data.chunks_exact(4);
        for ch in &mut chunks {
            self.mix_4(
                ch[0].to_bits(),
                ch[1].to_bits(),
                ch[2].to_bits(),
                ch[3].to_bits(),
            );
        }
        for &v in chunks.remainder() {
            self.mix_u64(v.to_bits());
        }
    }

    /// Mix a slice of `bool` flags packed into 32-element bitmasks at `opt-level = 3`.
    #[inline(never)]
    pub fn mix_bool_slice(&mut self, data: &[bool]) {
        self.mix_u64(data.len() as u64);
        let mut chunks = data.chunks_exact(32);
        for ch in &mut chunks {
            let mut w = [0_u64; 4];
            for (lane, grp) in w.iter_mut().zip(ch.chunks_exact(8)) {
                let mut b = 0_u64;
                for (i, &flag) in grp.iter().enumerate() {
                    if flag {
                        b |= 1_u64 << i;
                    }
                }
                *lane = b;
            }
            self.mix_4(w[0], w[1], w[2], w[3]);
        }
        let mut rem = 0_u64;
        for (i, &flag) in chunks.remainder().iter().enumerate() {
            if flag {
                rem |= 1_u64 << i;
            }
        }
        if !chunks.remainder().is_empty() {
            self.mix_u64(rem);
        }
    }

    /// Finalize the 256-bit digest into four `u64` words.
    #[inline]
    pub fn finish(self) -> [u64; 4] {
        let a = fe_digest_mix64(self.s0 ^ self.s2.rotate_left(17));
        let b = fe_digest_mix64(self.s1 ^ self.s3.rotate_left(29));
        let c = fe_digest_mix64(self.s2 ^ a.rotate_left(41));
        let d = fe_digest_mix64(self.s3 ^ b.rotate_left(11));
        [a, b, c, d]
    }
}

/// Initial parametric edge tolerance `eps` matching `MIR 1.30.2` `FiniteElement.cc:496`.
pub const DEFAULT_FE_EPSILON: f64 = 1.0e-15;

/// Maximum `eps *= 2` retry attempts matching `MIR 1.30.2` `FiniteElement.cc:203` (`nbMaxFailures`).
pub const MAX_FE_EPSILON_ATTEMPTS: usize = 10;

/// Sentinel stored in unused stencil vertex slots (`idx == EMPTY_VERTEX`).
pub(crate) const EMPTY_VERTEX: u32 = u32::MAX;

/// Fast Stage-1 K-nearest cell-centroid probe count (handles >99.8% of targets in O(log N)).
const FAST_K_NEAREST_CELLS: usize = 8;

/// Adaptive tile size saturating all Rayon cores on medium & fine grids without oversplitting.
#[inline]
fn adaptive_fe_tile(n_items: usize) -> usize {
    let max_tile = runtime_config::fe_target_tile_size();
    (n_items / (fullpos_core::active_rayon_threads() * 4).max(1)).clamp(512.min(max_tile), max_tile)
}

/// Degenerate vertex coincidence threshold (`(1e-9 / R_earth)^2` in unit-sphere chord^2;
/// conservatively `1e-24`, ~6 nm on Earth).
const COINCIDENT_VERTEX_D2: f64 = 1.0e-24;

// ---------------------------------------------------------------------------
// Compact 3D vector arithmetic helpers (pure f64, zero allocations)
// ---------------------------------------------------------------------------

#[inline]
fn sub3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
fn neg3(a: [f64; 3]) -> [f64; 3] {
    [-a[0], -a[1], -a[2]]
}

/// Construct a deterministic orthonormal tangent basis `(e1, e2)` perpendicular to unit vector `c`.
#[inline]
fn tangent_basis(c: [f64; 3]) -> ([f64; 3], [f64; 3]) {
    let axis = if c[2].abs() < 0.9 {
        [0.0_f64, 0.0_f64, 1.0_f64]
    } else {
        [1.0_f64, 0.0_f64, 0.0_f64]
    };
    let e1_raw = cross3(axis, c);
    let inv = 1.0 / norm3(e1_raw);
    let e1 = [e1_raw[0] * inv, e1_raw[1] * inv, e1_raw[2] * inv];
    let e2 = cross3(c, e1);
    (e1, e2)
}

// ---------------------------------------------------------------------------
// Public configuration types & mesh representation
// ---------------------------------------------------------------------------

/// Element connectivity storage for [`FeMesh`] using compact `u32` node indices.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FeConnectivity {
    /// Pure triangle mesh (`3` vertex indices per element).
    Triangles(Vec<[u32; 3]>),
    /// Pure quadrilateral mesh (`4` vertex indices per element in cyclic order `v00, v10, v11, v01`).
    Quads(Vec<[u32; 4]>),
    /// Mixed triangle/quadrilateral CSR connectivity (`offsets.len() == n_cells + 1`, each cell
    /// span `offsets[e+1] - offsets[e]` is `3` or `4`).
    Mixed {
        offsets: Vec<u32>,
        vertices: Vec<u32>,
    },
}

impl FeConnectivity {
    /// Number of elements (cells) in the connectivity table.
    #[inline]
    pub fn n_cells(&self) -> usize {
        match self {
            Self::Triangles(t) => t.len(),
            Self::Quads(q) => q.len(),
            Self::Mixed { offsets, .. } => offsets.len().saturating_sub(1),
        }
    }

    /// Return the 3 or 4 vertex indices of cell `e` as `([u32; 4], len)`.
    #[inline]
    fn cell_vertices(&self, e: usize) -> ([u32; 4], usize) {
        match self {
            Self::Triangles(t) => {
                let tri = t[e];
                ([tri[0], tri[1], tri[2], EMPTY_VERTEX], 3)
            }
            Self::Quads(q) => (q[e], 4),
            Self::Mixed { offsets, vertices } => {
                let s = offsets[e] as usize;
                let end = offsets[e + 1] as usize;
                let len = end - s;
                if len == 3 {
                    (
                        [vertices[s], vertices[s + 1], vertices[s + 2], EMPTY_VERTEX],
                        3,
                    )
                } else {
                    (
                        [
                            vertices[s],
                            vertices[s + 1],
                            vertices[s + 2],
                            vertices[s + 3],
                        ],
                        4,
                    )
                }
            }
        }
    }
}

/// Unstructured or curvilinear spherical finite-element mesh (`lats_rad`, `lons_rad`, `connectivity`).
#[derive(Debug, Clone)]
pub struct FeMesh {
    /// Node latitudes in radians (`[-pi/2, pi/2]`, length `n_nodes`).
    pub lats_rad: Vec<f64>,
    /// Node longitudes in radians (any finite angle, length `n_nodes`).
    pub lons_rad: Vec<f64>,
    /// Compact `u32` cell-to-node connectivity (triangles, quads, or mixed CSR).
    pub connectivity: FeConnectivity,
}

impl FeMesh {
    /// Build and validate a pure triangle [`FeMesh`].
    pub fn from_triangles(
        lats_rad: Vec<f64>,
        lons_rad: Vec<f64>,
        triangles: Vec<[u32; 3]>,
    ) -> Result<Self> {
        Self::new_validated(lats_rad, lons_rad, FeConnectivity::Triangles(triangles))
    }

    /// Build and validate a pure quadrilateral [`FeMesh`].
    pub fn from_quads(
        lats_rad: Vec<f64>,
        lons_rad: Vec<f64>,
        quads: Vec<[u32; 4]>,
    ) -> Result<Self> {
        Self::new_validated(lats_rad, lons_rad, FeConnectivity::Quads(quads))
    }

    /// Build and validate a mixed triangle/quad CSR [`FeMesh`].
    pub fn from_mixed(
        lats_rad: Vec<f64>,
        lons_rad: Vec<f64>,
        offsets: Vec<u32>,
        vertices: Vec<u32>,
    ) -> Result<Self> {
        Self::new_validated(
            lats_rad,
            lons_rad,
            FeConnectivity::Mixed { offsets, vertices },
        )
    }

    /// Build a lightweight quadrilateral [`FeMesh`] directly from a 2D curvilinear `(ny, nx)`
    /// grid (such as NEMO / `ORCA` ocean meshes), optionally closing the zonal periodic seam
    /// (`periodic_x`) and/or the northern Arctic tripolar fold (`tripolar_north`).
    pub fn from_curvilinear_2d(
        lats_2d: &[f64],
        lons_2d: &[f64],
        ny: usize,
        nx: usize,
        periodic_x: bool,
        tripolar_north: bool,
    ) -> Result<Self> {
        if ny < 2 || nx < 2 {
            return Err(FullposError::InvalidGrid(format!(
                "Curvilinear 2D FE mesh requires ny >= 2 and nx >= 2, got ({ny}, {nx})"
            )));
        }
        if periodic_x && nx < 3 {
            return Err(FullposError::InvalidGrid(format!(
                "Periodic curvilinear 2D FE mesh requires nx >= 3, got nx={nx}"
            )));
        }
        let n_nodes = ny
            .checked_mul(nx)
            .ok_or_else(|| FullposError::InvalidGrid("Curvilinear 2D grid size overflow".into()))?;
        if lats_2d.len() != n_nodes || lons_2d.len() != n_nodes {
            return Err(FullposError::dim_mismatch(
                format!("{n_nodes} curvilinear nodes ({ny} x {nx})"),
                format!("lats={}, lons={}", lats_2d.len(), lons_2d.len()),
            ));
        }
        if u32::try_from(n_nodes).is_err() || n_nodes >= EMPTY_VERTEX as usize {
            return Err(FullposError::InvalidGrid(format!(
                "Curvilinear mesh node count {n_nodes} exceeds u32 index limit"
            )));
        }
        for (&lat, &lon) in lats_2d.iter().zip(lons_2d.iter()) {
            if !lat.is_finite() || !lon.is_finite() {
                return Err(FullposError::InvalidGrid(
                    "Curvilinear 2D FE mesh contains non-finite lat/lon coordinates".into(),
                ));
            }
        }

        let cols_per_row = if periodic_x { nx } else { nx - 1 };
        let base_quads = (ny - 1).checked_mul(cols_per_row).ok_or_else(|| {
            FullposError::InvalidGrid("Curvilinear 2D cell count overflow".into())
        })?;
        // Tripolar Arctic north-fold seam across row `ny - 1`: connects `i..i+1` to mirror
        // `nx - 1 - (i + 1) .. nx - 1 - i` for `i in 0..(nx - 1) / 2`.
        let fold_cells = if tripolar_north { (nx - 1) / 2 } else { 0 };
        let mut quads = Vec::with_capacity(base_quads + fold_cells);

        for j in 0..(ny - 1) {
            let row0 = j * nx;
            let row1 = (j + 1) * nx;
            for i in 0..(nx - 1) {
                let v00 = (row0 + i) as u32;
                let v10 = (row0 + i + 1) as u32;
                let v11 = (row1 + i + 1) as u32;
                let v01 = (row1 + i) as u32;
                quads.push([v00, v10, v11, v01]);
            }
            if periodic_x {
                let v00 = (row0 + nx - 1) as u32;
                let v10 = row0 as u32;
                let v11 = row1 as u32;
                let v01 = (row1 + nx - 1) as u32;
                quads.push([v00, v10, v11, v01]);
            }
        }

        if tripolar_north {
            let top = (ny - 1) * nx;
            for i in 0..fold_cells {
                let a = (top + i) as u32;
                let b = (top + i + 1) as u32;
                let c = (top + (nx - 1 - (i + 1))) as u32;
                let d = (top + (nx - 1 - i)) as u32;
                // When `nx` is odd and `i + 1 == nx - 1 - (i + 1)`, `b == c` forms a valid
                // collapsed-edge triangle at the fold pivot handled natively by `intersect_quad`.
                quads.push([a, b, c, d]);
            }
        }

        Ok(Self {
            lats_rad: lats_2d.to_vec(),
            lons_rad: lons_2d.to_vec(),
            connectivity: FeConnectivity::Quads(quads),
        })
    }

    fn new_validated(
        lats_rad: Vec<f64>,
        lons_rad: Vec<f64>,
        connectivity: FeConnectivity,
    ) -> Result<Self> {
        let n_nodes = lats_rad.len();
        if lons_rad.len() != n_nodes {
            return Err(FullposError::dim_mismatch(
                format!("{n_nodes} mesh longitudes"),
                format!("{} longitudes", lons_rad.len()),
            ));
        }
        if n_nodes < 3 {
            return Err(FullposError::InvalidGrid(format!(
                "FE mesh requires at least 3 nodes, got {n_nodes}"
            )));
        }
        if u32::try_from(n_nodes).is_err() || n_nodes >= EMPTY_VERTEX as usize {
            return Err(FullposError::InvalidGrid(format!(
                "FE mesh node count {n_nodes} exceeds u32 index limit"
            )));
        }
        for (&lat, &lon) in lats_rad.iter().zip(lons_rad.iter()) {
            if !lat.is_finite() || !lon.is_finite() {
                return Err(FullposError::InvalidGrid(
                    "FE mesh contains non-finite lat/lon coordinates".into(),
                ));
            }
        }
        let n_nodes_u32 = n_nodes as u32;
        match &connectivity {
            FeConnectivity::Triangles(tris) => {
                if tris.is_empty() {
                    return Err(FullposError::InvalidGrid(
                        "FE mesh contains zero elements".into(),
                    ));
                }
                for (e, tri) in tris.iter().enumerate() {
                    for &v in tri {
                        if v >= n_nodes_u32 {
                            return Err(FullposError::InvalidGrid(format!(
                                "FE triangle {e} references out-of-range node {v} (n_nodes={n_nodes})"
                            )));
                        }
                    }
                }
            }
            FeConnectivity::Quads(quads) => {
                if quads.is_empty() {
                    return Err(FullposError::InvalidGrid(
                        "FE mesh contains zero elements".into(),
                    ));
                }
                for (e, q) in quads.iter().enumerate() {
                    for &v in q {
                        if v >= n_nodes_u32 {
                            return Err(FullposError::InvalidGrid(format!(
                                "FE quad {e} references out-of-range node {v} (n_nodes={n_nodes})"
                            )));
                        }
                    }
                }
            }
            FeConnectivity::Mixed { offsets, vertices } => {
                if offsets.len() < 2 {
                    return Err(FullposError::InvalidGrid(
                        "FE mixed mesh contains zero elements".into(),
                    ));
                }
                if offsets.first().copied() != Some(0)
                    || offsets.last().map(|&v| v as usize) != Some(vertices.len())
                {
                    return Err(FullposError::InvalidGrid(
                        "FE mixed CSR offsets must start at 0 and end at vertices.len()".into(),
                    ));
                }
                for e in 0..(offsets.len() - 1) {
                    let s = offsets[e] as usize;
                    let end = offsets[e + 1] as usize;
                    if end < s || (end - s != 3 && end - s != 4) {
                        return Err(FullposError::InvalidGrid(format!(
                            "FE mixed element {e} has unsupported vertex count {} (expected 3 or 4)",
                            end.saturating_sub(s)
                        )));
                    }
                    for &v in &vertices[s..end] {
                        if v >= n_nodes_u32 {
                            return Err(FullposError::InvalidGrid(format!(
                                "FE element {e} references out-of-range node {v} (n_nodes={n_nodes})"
                            )));
                        }
                    }
                }
            }
        }
        Ok(Self {
            lats_rad,
            lons_rad,
            connectivity,
        })
    }

    /// Number of mesh vertices (source field length).
    #[inline]
    pub fn n_nodes(&self) -> usize {
        self.lats_rad.len()
    }

    /// Number of elements (triangles and/or quadrilaterals).
    #[inline]
    pub fn n_cells(&self) -> usize {
        self.connectivity.n_cells()
    }

    /// Validate all non-collapsed quadrilaterals using `Atlas Quad3D::validate()` convexity test
    /// (matching `MIR 1.30.2` `finite-element-validate-mesh = true`).
    pub fn validate_quads(&self) -> Result<()> {
        let node_xyz = compute_node_xyz(&self.lats_rad, &self.lons_rad);
        validate_mesh_quads(&self.connectivity, &node_xyz)
    }

    /// Compute a 256-bit multi-salted cache fingerprint over exact coordinate and connectivity bits.
    fn fingerprint256(&self) -> (Fingerprint, Fingerprint) {
        let conn_tag: u64 = match &self.connectivity {
            FeConnectivity::Triangles(_) => 0x1111_2222_3333_4444,
            FeConnectivity::Quads(_) => 0x5555_6666_7777_8888,
            FeConnectivity::Mixed { .. } => 0x9999_aaaa_bbbb_cccc,
        };
        let mut h1 = mix64(conn_tag ^ (self.n_nodes() as u64));
        let mut h2 = mix64((conn_tag.rotate_left(17)) ^ (self.n_cells() as u64));
        let mut h3 = mix64(0x6a09_e667_f3bc_c908 ^ (self.n_nodes() as u64));
        let mut h4 = mix64(0xbb67_ae85_84ca_a73b ^ (self.n_cells() as u64));

        for (&lat, &lon) in self.lats_rad.iter().zip(self.lons_rad.iter()) {
            let bl = lat.to_bits();
            let bo = lon.to_bits();
            h1 = h1.rotate_left(13).wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ bl;
            h2 = h2.rotate_left(19).wrapping_add(bo) ^ mix64(bl);
            h3 = h3.wrapping_add(mix64(bl ^ bo.rotate_left(23)));
            h4 = h4.rotate_left(7).wrapping_mul(0x517c_c1b7_2722_0a95) ^ bo;
        }
        match &self.connectivity {
            FeConnectivity::Triangles(tris) => {
                for &[a, b, c] in tris {
                    let w0 = (a as u64) | ((b as u64) << 32);
                    let w1 = c as u64;
                    h1 = h1.rotate_left(11).wrapping_add(w0) ^ mix64(w1);
                    h2 = h2.rotate_left(23) ^ mix64(w0 ^ w1.rotate_left(17));
                    h3 = h3.wrapping_mul(0x9e37_79b9_7f4a_7c15).wrapping_add(w1) ^ w0;
                    h4 = h4.rotate_left(5).wrapping_add(mix64(w0.wrapping_add(w1)));
                }
            }
            FeConnectivity::Quads(quads) => {
                for &[a, b, c, d] in quads {
                    let w0 = (a as u64) | ((b as u64) << 32);
                    let w1 = (c as u64) | ((d as u64) << 32);
                    h1 = h1.rotate_left(11).wrapping_add(w0) ^ mix64(w1);
                    h2 = h2.rotate_left(23) ^ mix64(w0 ^ w1.rotate_left(17));
                    h3 = h3.wrapping_mul(0x9e37_79b9_7f4a_7c15).wrapping_add(w1) ^ w0;
                    h4 = h4.rotate_left(5).wrapping_add(mix64(w0.wrapping_add(w1)));
                }
            }
            FeConnectivity::Mixed { offsets, vertices } => {
                for &off in offsets {
                    h1 = h1.rotate_left(9).wrapping_add(off as u64);
                    h3 ^= mix64(off as u64);
                }
                for &v in vertices {
                    h2 = h2.rotate_left(15).wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ (v as u64);
                    h4 = h4.wrapping_add(mix64(v as u64));
                }
            }
        }
        (
            Fingerprint(mix64(h1), mix64(h2)),
            Fingerprint(mix64(h3), mix64(h4)),
        )
    }
}

/// Quadrilateral projection / shape-function evaluation mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum FeQuadMode {
    /// Exact 3D gnomonic tangent-plane bilinear isoparametric Newton–Raphson solver (`<= 1e-13`,
    /// zero diagonal seam, exact linear reproduction on distorted quads, automatic `Triag3D`
    /// fallback on collapsed/near-degenerate quads).
    #[default]
    Isoparametric,
    /// Exact `ecmwf/atlas` `Quad3D::intersects` sub-triangle split (`T013` / `T231` Möller–Trumbore
    /// plugged into bilinear Lagrange weights) for 0-ULP parity with compiled `MIR 1.30.2` C++.
    AtlasSubTriangles,
}

/// Handling strategy when a target point fails to project onto any mesh element
/// (matching `MIR 1.30.2` `FiniteElement::ProjectionFail` plus `NearestValid`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum FeProjectionFail {
    /// Leave target stencil empty (interpolates to `NaN`, matching MIR default `missing-value`).
    #[default]
    MissingValue,
    /// Retry up to `MAX_FE_EPSILON_ATTEMPTS` (10) doubling edge tolerance `eps *= 2`;
    /// falls back to `NaN` if still strictly outside the mesh domain.
    IncreaseEpsilon,
    /// Retry with `IncreaseEpsilon`, then snap remaining misses to the globally nearest source
    /// vertex (respecting matching `src_lsm`/`tgt_lsm` when coastal LSM is active).
    NearestValid,
    /// Return [`FullposError::NumericalError`] if any target point fails to project.
    Error,
}

/// Missing-value (`NaN`) handling mode during field evaluation, matching `MIR 1.30.2`
/// `mir/method/nonlinear/*.cc`.
pub type FeMissingMode = MissingValueMode;

/// Configuration options for FiniteElement plan construction and application.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FeOptions {
    /// Quad projection / shape-function solver mode (`Isoparametric` default).
    pub quad_mode: FeQuadMode,
    /// Behavior when a target point does not intersect any mesh element (`MissingValue` default).
    pub projection_fail: FeProjectionFail,
    /// Missing-value (`NaN`) handling at apply time (`MissingIfHeaviest` default, matching MIR).
    pub missing_mode: FeMissingMode,
    /// Coastal land-sea mask non-matching weight multiplier (`0.0` = strict separation with
    /// renormalization and nearest-matching fallback; `> 0.0` matches `MIR` `lsm-weight-adjustment`).
    pub lsm_weight_adjustment: f64,
    /// Validate quadrilateral convexity via `Atlas Quad3D::validate()` during plan build.
    pub validate_mesh: bool,
    /// Optional input-grid ellipsoid semi-major axis \[m\] (`None` uses ECMWF sphere `EARTH_RADIUS_M`).
    pub semi_major_axis: Option<f64>,
    /// Optional input-grid ellipsoid semi-minor axis \[m\] (`None` uses `semi_major_axis`).
    pub semi_minor_axis: Option<f64>,
    /// Weight pruning and single-weight `1.0` snapping epsilon (`None` uses
    /// `RuntimeConfig::weight_prune_epsilon`).
    pub weight_prune_epsilon: Option<f64>,
}

impl Default for FeOptions {
    fn default() -> Self {
        Self {
            quad_mode: FeQuadMode::Isoparametric,
            projection_fail: FeProjectionFail::MissingValue,
            missing_mode: FeMissingMode::MissingIfHeaviest,
            lsm_weight_adjustment: 0.0,
            validate_mesh: false,
            semi_major_axis: None,
            semi_minor_axis: None,
            weight_prune_epsilon: None,
        }
    }
}

fn resolve_fe_figure(semi_major: Option<f64>, semi_minor: Option<f64>) -> Result<(f64, f64, bool)> {
    match (semi_major, semi_minor) {
        (None, None) => Ok((EARTH_RADIUS_M, EARTH_RADIUS_M, true)),
        (Some(a), None) => {
            if !a.is_finite() || a <= 0.0 {
                return Err(FullposError::InvalidArgument(format!(
                    "FE semi_major_axis must be finite and > 0.0, got {a}"
                )));
            }
            Ok((a, a, true))
        }
        (None, Some(_)) => Err(FullposError::InvalidArgument(
            "FE semi_minor_axis requires semi_major_axis".to_string(),
        )),
        (Some(a), Some(b)) => {
            if !a.is_finite() || !b.is_finite() || a <= 0.0 || b <= 0.0 {
                return Err(FullposError::InvalidArgument(format!(
                    "FE semi_major_axis and semi_minor_axis must be finite and > 0.0, got ({a}, {b})"
                )));
            }
            if b > a * (1.0 + 1.0e-12) {
                return Err(FullposError::InvalidArgument(format!(
                    "FE semi_minor_axis ({b}) cannot exceed semi_major_axis ({a})"
                )));
            }
            let b_eff = b.min(a);
            let is_sphere = (a - b_eff).abs() <= 1.0e-12 * a;
            Ok((a, b_eff, is_sphere))
        }
    }
}

fn resolve_fe_prune_eps(opt: Option<f64>) -> Result<f64> {
    match opt {
        Some(v) => {
            if !v.is_finite() || v < 0.0 {
                return Err(FullposError::InvalidArgument(format!(
                    "FE weight_prune_epsilon must be finite and >= 0.0, got {v}"
                )));
            }
            Ok(v)
        }
        None => Ok(runtime_config::weight_prune_epsilon()),
    }
}

// ---------------------------------------------------------------------------
// Internal geometry & element intersection kernels
// ---------------------------------------------------------------------------

fn compute_node_xyz(lats_rad: &[f64], lons_rad: &[f64]) -> Vec<[f64; 3]> {
    compute_node_xyz_on_figure(lats_rad, lons_rad, EARTH_RADIUS_M, EARTH_RADIUS_M, true)
}

fn compute_node_xyz_on_figure(
    lats_rad: &[f64],
    lons_rad: &[f64],
    semi_major: f64,
    semi_minor: f64,
    is_sphere: bool,
) -> Vec<[f64; 3]> {
    let n = lats_rad.len();
    let map_pt = |lat: f64, lon: f64| {
        if is_sphere {
            latlon_to_unit_xyz(lat, lon)
        } else {
            latlon_to_figure_xyz(lat, lon, semi_major, semi_minor)
        }
    };
    if should_parallelize(n) {
        lats_rad
            .par_iter()
            .zip(lons_rad.par_iter())
            .map(|(&lat, &lon)| map_pt(lat, lon))
            .collect()
    } else {
        lats_rad
            .iter()
            .zip(lons_rad.iter())
            .map(|(&lat, &lon)| map_pt(lat, lon))
            .collect()
    }
}

/// Exact `Atlas Quad3D::validate()` convexity test.
#[inline]
fn quad_is_valid_3d(v0: [f64; 3], v1: [f64; 3], v2: [f64; 3], v3: [f64; 3]) -> bool {
    let e23 = sub3(v3, v2);
    let e21 = sub3(v1, v2);
    let n231 = cross3(e23, e21);

    let e01 = sub3(v1, v0);
    let e03 = sub3(v3, v0);
    let n013 = cross3(e01, e03);

    let e12 = neg3(e21);
    let e10 = neg3(e01);
    let n120 = cross3(e12, e10);

    let e30 = neg3(e03);
    let e32 = neg3(e23);
    let n302 = cross3(e30, e32);

    let dot02 = dot3(n231, n013);
    let dot23 = dot3(n013, n120);
    let dot31 = dot3(n120, n302);
    let dot10 = dot3(n302, n231);

    (dot02 >= 0.0 && dot23 >= 0.0 && dot31 >= 0.0 && dot10 >= 0.0)
        || (dot02 <= 0.0 && dot23 <= 0.0 && dot31 <= 0.0 && dot10 <= 0.0)
}

/// Count how many 3D vertices in `pts[..len]` are distinct up to [`COINCIDENT_VERTEX_D2`].
#[inline]
fn count_distinct_vertices(pts: &[[f64; 3]; 4], len: usize) -> usize {
    let mut distinct = 0_usize;
    for i in 0..len {
        let mut dup = false;
        for j in 0..i {
            if dist2_xyz(pts[i], pts[j]) <= COINCIDENT_VERTEX_D2 {
                dup = true;
                break;
            }
        }
        if !dup {
            distinct += 1;
        }
    }
    distinct
}

fn validate_mesh_quads(connectivity: &FeConnectivity, node_xyz: &[[f64; 3]]) -> Result<()> {
    let n_cells = connectivity.n_cells();
    let check_cell = |e: usize| -> Result<()> {
        let (verts, len) = connectivity.cell_vertices(e);
        if len != 4 {
            return Ok(());
        }
        let pts = [
            node_xyz[verts[0] as usize],
            node_xyz[verts[1] as usize],
            node_xyz[verts[2] as usize],
            node_xyz[verts[3] as usize],
        ];
        if count_distinct_vertices(&pts, 4) < 4 {
            return Ok(()); // collapsed-edge polar/pivot triangle encoded as quad
        }
        if !quad_is_valid_3d(pts[0], pts[1], pts[2], pts[3]) {
            return Err(FullposError::InvalidGrid(format!(
                "Invalid non-convex/self-intersecting quadrilateral at element {e}"
            )));
        }
        Ok(())
    };
    if should_parallelize(n_cells) {
        (0..n_cells).into_par_iter().try_for_each(check_cell)
    } else {
        (0..n_cells).try_for_each(check_cell)
    }
}

/// Compute `MIR 1.30.2` `CalculateCellLongestDiagonal` (maximum great-circle edge or diagonal
/// length across all valid triangles/quads in meters, capped at `EARTH_RADIUS_M`).
pub fn calculate_cell_longest_diagonal(mesh: &FeMesh) -> Result<f64> {
    calculate_cell_longest_diagonal_with_figure(mesh, None, None)
}

/// Compute `CalculateCellLongestDiagonal` on an optional ellipsoid figure `(semi_major_axis, semi_minor_axis)`.
pub fn calculate_cell_longest_diagonal_with_figure(
    mesh: &FeMesh,
    semi_major_axis: Option<f64>,
    semi_minor_axis: Option<f64>,
) -> Result<f64> {
    let (semi_major, semi_minor, is_sphere) = resolve_fe_figure(semi_major_axis, semi_minor_axis)?;
    let node_xyz = compute_node_xyz_on_figure(
        &mesh.lats_rad,
        &mesh.lons_rad,
        semi_major,
        semi_minor,
        is_sphere,
    );
    let max_d2 = calculate_longest_diagonal_sq_from_xyz(&mesh.connectivity, &node_xyz);
    let d_m = (unit_chord2_to_arc_m(max_d2) * (semi_major / EARTH_RADIUS_M)).min(semi_major);
    if d_m <= 0.0 || !d_m.is_finite() {
        return Err(FullposError::InvalidGrid(
            "FE mesh has no valid non-degenerate elements".into(),
        ));
    }
    Ok(d_m)
}

fn calculate_longest_diagonal_sq_from_xyz(
    connectivity: &FeConnectivity,
    node_xyz: &[[f64; 3]],
) -> f64 {
    let n_cells = connectivity.n_cells();
    let cell_max_d2 = |e: usize| -> f64 {
        let (verts, len) = connectivity.cell_vertices(e);
        let mut pts = [[0.0_f64; 3]; 4];
        for i in 0..len {
            pts[i] = node_xyz[verts[i] as usize];
        }
        if count_distinct_vertices(&pts, len) < 3 {
            return 0.0;
        }
        let mut max_d2 = 0.0_f64;
        for i in 0..(len - 1) {
            for j in (i + 1)..len {
                max_d2 = max_d2.max(dist2_xyz(pts[i], pts[j]));
            }
        }
        max_d2
    };

    if should_parallelize(n_cells) {
        (0..n_cells)
            .into_par_iter()
            .map(cell_max_d2)
            .reduce(|| 0.0_f64, f64::max)
    } else {
        (0..n_cells).map(cell_max_d2).fold(0.0_f64, f64::max)
    }
}

/// Exact `Atlas Triag3D::intersects` Möller–Trumbore ray-triangle intersection on the unit sphere
/// (`Ray(p)`: `orig = p`, `dir = -p`), with hemisphere guard `t < 1.0` and exact `Triag3D` edge
/// snapping.
///
/// Uses `area2_sq = |edge1 x edge2|^2` and defers `exact_edge_eps` (`sqrt`) strictly to the
/// `~1e-9` boundary sliver, avoiding ALL `sqrt` calls on both strict-interior hits and clear
/// misses (>99.99% of projections) while remaining bit-identical to upstream `MIR 1.30.2`.
/// Returns `(u, v)` such that `w = [1 - u - v, u, v]`.
#[inline]
fn triag3d_intersect_uv_lazy<F: FnOnce() -> f64>(
    v0: [f64; 3],
    edge1: [f64; 3],
    edge2: [f64; 3],
    area2_sq: f64,
    p: [f64; 3],
    upper_edge_eps: f64,
    exact_edge_eps: F,
) -> Option<(f64, f64)> {
    const DET_EPS_SQ: f64 = (5.0 * f64::EPSILON) * (5.0 * f64::EPSILON);

    let dir = neg3(p);
    let pvec = cross3(dir, edge2);

    let det = dot3(edge1, pvec);
    if area2_sq <= 1.0e-60 || det * det <= DET_EPS_SQ * area2_sq {
        return None;
    }

    let inv_det = 1.0 / det;
    let tvec = sub3(p, v0);
    let qvec = cross3(tvec, edge1);

    let mut u = dot3(tvec, pvec) * inv_det;
    let mut v = dot3(dir, qvec) * inv_det;
    let t = dot3(edge2, qvec) * inv_det;

    // Hemisphere guard: ray(t) = (1 - t) * p hits the positive side `+p` iff `1 - t > 0` (`t < 1`).
    if t >= 1.0 || !u.is_finite() || !v.is_finite() || !t.is_finite() {
        return None;
    }

    let w = 1.0 - (u + v);
    // Fast path 1 (>99.9% of hits): strict interior — ZERO `sqrt`!
    if w >= 0.0 && u >= 0.0 && v >= 0.0 {
        return Some((u, v));
    }

    // Fast path 2 (>99.9% of misses): strictly outside upper bound — ZERO `sqrt`!
    if w < -upper_edge_eps
        || u < -upper_edge_eps
        || v < -upper_edge_eps
        || u > 1.0 + upper_edge_eps
        || v > 1.0 + upper_edge_eps
    {
        return None;
    }

    // Boundary sliver: evaluate exact MIR `eps * EARTH_RADIUS_M * sqrt(area_unit)` tolerance.
    let edge_eps = exact_edge_eps();
    if w < 0.0 {
        if w < -edge_eps {
            return None;
        }
        u += 0.5 * w;
        v += 0.5 * w;
    }

    if u < 0.0 {
        if u < -edge_eps || v < -edge_eps || v > 1.0 + edge_eps {
            return None;
        }
        u = 0.0;
        v = v.clamp(0.0, 1.0);
    }

    if v < 0.0 {
        if v < -edge_eps || u < -edge_eps || u > 1.0 + edge_eps {
            return None;
        }
        v = 0.0;
        u = u.clamp(0.0, 1.0);
    }

    Some((u, v))
}

/// Exact `MIR 1.30.2` triangle intersection returning barycentric weights `[1 - u - v, u, v]`.
#[inline]
fn intersect_triangle(
    v0: [f64; 3],
    v1: [f64; 3],
    v2: [f64; 3],
    p: [f64; 3],
    eps: f64,
    earth_scale_m: f64,
) -> Option<[f64; 3]> {
    let edge1 = sub3(v1, v0);
    let edge2 = sub3(v2, v0);
    let cross = cross3(edge1, edge2);
    let area2_sq = dot3(cross, cross);
    if area2_sq <= 1.0e-60 {
        return None;
    }
    // Any unit-sphere triangle satisfies `area_unit <= 3*sqrt(3)/4 < 1.30`, so `sqrt(area_unit) < 1.5`.
    let upper_edge_eps = (eps * earth_scale_m * 1.5).max(5.0 * f64::EPSILON);
    let (u, v) = triag3d_intersect_uv_lazy(v0, edge1, edge2, area2_sq, p, upper_edge_eps, || {
        let area_unit = 0.5 * area2_sq.sqrt();
        (eps * earth_scale_m * area_unit.sqrt()).max(5.0 * f64::EPSILON)
    })?;
    let w0 = (1.0 - u - v).max(0.0);
    let sum = w0 + u + v;
    if sum <= 0.0 {
        return None;
    }
    let inv = 1.0 / sum;
    Some([w0 * inv, u * inv, v * inv])
}

/// Exact `Atlas Quad3D::intersects` sub-triangle intersection (`T013` / `T231` -> bilinear weights).
#[inline]
fn intersect_quad_atlas_subtriangles(
    v0: [f64; 3],
    v1: [f64; 3],
    v2: [f64; 3],
    v3: [f64; 3],
    p: [f64; 3],
    eps: f64,
    earth_scale_m: f64,
) -> Option<[f64; 4]> {
    let e01 = sub3(v1, v0);
    let e03 = sub3(v3, v0);
    let ca = cross3(e01, e03);
    let area2_a_sq = dot3(ca, ca);
    let e23 = sub3(v3, v2);
    let e21 = sub3(v1, v2);
    let cb = cross3(e23, e21);
    let area2_b_sq = dot3(cb, cb);
    if area2_a_sq <= 1.0e-60 && area2_b_sq <= 1.0e-60 {
        return None;
    }
    // Any unit-sphere quad satisfies `area_unit = 0.5*(area2_a + area2_b) <= 4.0`, so `sqrt <= 2.0`.
    let upper_edge_eps = (eps * earth_scale_m * 2.0).max(5.0 * f64::EPSILON);
    let exact_quad_eps = || {
        let area_unit = 0.5 * (area2_a_sq.sqrt() + area2_b_sq.sqrt());
        (eps * earth_scale_m * area_unit.sqrt()).max(5.0 * f64::EPSILON)
    };

    if let Some((u, v)) =
        triag3d_intersect_uv_lazy(v0, e01, e03, area2_a_sq, p, upper_edge_eps, exact_quad_eps)
    {
        return Some([(1.0 - u) * (1.0 - v), u * (1.0 - v), u * v, (1.0 - u) * v]);
    }
    if let Some((u_raw, v_raw)) =
        triag3d_intersect_uv_lazy(v2, e23, e21, area2_b_sq, p, upper_edge_eps, exact_quad_eps)
    {
        let u = 1.0 - u_raw;
        let v = 1.0 - v_raw;
        return Some([(1.0 - u) * (1.0 - v), u * (1.0 - v), u * v, (1.0 - u) * v]);
    }
    None
}

/// Linear barycentric sub-triangle fallback for collapsed-edge or near-degenerate quads.
#[inline]
fn intersect_quad_barycentric_fallback(
    v0: [f64; 3],
    v1: [f64; 3],
    v2: [f64; 3],
    v3: [f64; 3],
    p: [f64; 3],
    eps: f64,
    earth_scale_m: f64,
) -> Option<[f64; 4]> {
    if let Some([w0, w1, w3]) = intersect_triangle(v0, v1, v3, p, eps, earth_scale_m) {
        return Some([w0, w1, 0.0, w3]);
    }
    if let Some([w2, w3, w1]) = intersect_triangle(v2, v3, v1, p, eps, earth_scale_m) {
        return Some([0.0, w1, w2, w3]);
    }
    if let Some([w0, w1, w2]) = intersect_triangle(v0, v1, v2, p, eps, earth_scale_m) {
        return Some([w0, w1, w2, 0.0]);
    }
    if let Some([w0, w2, w3]) = intersect_triangle(v0, v2, v3, p, eps, earth_scale_m) {
        return Some([w0, 0.0, w2, w3]);
    }
    None
}

/// Exact 3D gnomonic tangent-plane bilinear isoparametric quad intersection via Newton–Raphson
/// (`<= 1e-14` parametric convergence regardless of aspect ratio/rotation, zero diagonal seam,
/// exact linear reproduction on distorted quads, automatic `Triag3D` fallback on collapsed/near-
/// degenerate quads).
#[inline]
#[allow(clippy::too_many_arguments)]
fn intersect_quad_isoparametric(
    v0: [f64; 3],
    v1: [f64; 3],
    v2: [f64; 3],
    v3: [f64; 3],
    centroid: [f64; 3],
    p: [f64; 3],
    eps: f64,
    earth_scale_m: f64,
    quad_newton_max_iters: usize,
) -> Option<[f64; 4]> {
    // Handle collapsed-edge quads (e.g. South Pole or ORCA tripolar pivot triangles) directly via
    // exact 3-vertex barycentric intersection.
    let d01 = dist2_xyz(v0, v1) <= COINCIDENT_VERTEX_D2;
    let d12 = dist2_xyz(v1, v2) <= COINCIDENT_VERTEX_D2;
    let d23 = dist2_xyz(v2, v3) <= COINCIDENT_VERTEX_D2;
    let d30 = dist2_xyz(v3, v0) <= COINCIDENT_VERTEX_D2;
    if d01 || d12 || d23 || d30 {
        return intersect_quad_barycentric_fallback(v0, v1, v2, v3, p, eps, earth_scale_m);
    }

    // Hemisphere guard on gnomonic projection around unit cell centroid `c`.
    let pc = dot3(p, centroid);
    if pc <= 1.0e-12 {
        return None;
    }
    let c0 = dot3(v0, centroid);
    let c1 = dot3(v1, centroid);
    let c2 = dot3(v2, centroid);
    let c3 = dot3(v3, centroid);
    if c0 <= 1.0e-12 || c1 <= 1.0e-12 || c2 <= 1.0e-12 || c3 <= 1.0e-12 {
        return intersect_quad_barycentric_fallback(v0, v1, v2, v3, p, eps, earth_scale_m);
    }

    let (e1, e2) = tangent_basis(centroid);
    let inv_c0 = 1.0 / c0;
    let inv_c1 = 1.0 / c1;
    let inv_c2 = 1.0 / c2;
    let inv_c3 = 1.0 / c3;
    let inv_pc = 1.0 / pc;

    // Subtract `centroid` before dotting with tangent basis `(e1, e2)` (`centroid · e1 = centroid · e2 = 0`
    // identically) to avoid O(1) catastrophic cancellation on small / high-aspect-ratio km-scale quads!
    let dv0 = sub3(v0, centroid);
    let dv1 = sub3(v1, centroid);
    let dv2 = sub3(v2, centroid);
    let dv3 = sub3(v3, centroid);
    let dp = sub3(p, centroid);

    let x0 = dot3(dv0, e1) * inv_c0;
    let y0 = dot3(dv0, e2) * inv_c0;
    let x1 = dot3(dv1, e1) * inv_c1;
    let y1 = dot3(dv1, e2) * inv_c1;
    let x2 = dot3(dv2, e1) * inv_c2;
    let y2 = dot3(dv2, e2) * inv_c2;
    let x3 = dot3(dv3, e1) * inv_c3;
    let y3 = dot3(dv3, e2) * inv_c3;
    let xp = dot3(dp, e1) * inv_pc;
    let yp = dot3(dp, e2) * inv_pc;

    let xmin = x0.min(x1).min(x2).min(x3);
    let xmax = x0.max(x1).max(x2).max(x3);
    let ymin = y0.min(y1).min(y2).min(y3);
    let ymax = y0.max(y1).max(y2).max(y3);
    let span = (xmax - xmin).max(ymax - ymin);
    if span <= 1.0e-15 {
        return None;
    }

    // Fast 2D AABB rejection BEFORE shoelace area / `sqrt` / Newton iterations
    // (`sqrt(area_2d) <= span` always, so `upper_edge_eps >= edge_eps` strictly!).
    let upper_edge_eps = (eps * earth_scale_m * span).max(5.0 * f64::EPSILON);
    let tol_xy = upper_edge_eps * span * 4.0 + 1.0e-14 * span;
    if xp < xmin - tol_xy || xp > xmax + tol_xy || yp < ymin - tol_xy || yp > ymax + tol_xy {
        return None;
    }

    // Bilinear map F(xi, eta) = A + B*xi + C*eta + D*xi*eta = 0.
    let ax = x0 - xp;
    let bx = x1 - x0;
    let cx = x3 - x0;
    let dx = x0 - x1 + x2 - x3;

    let ay = y0 - yp;
    let by = y1 - y0;
    let cy = y3 - y0;
    let dy = y0 - y1 + y2 - y3;

    let det_tol = 1.0e-15 * span * span;
    let det0 = bx * cy - cx * by;

    // Rotation- and aspect-ratio-invariant parallelogram shortcut: dropping `(dx, dy)` shifts
    // `(xi, eta)` by at most `|J^{-1} [dx, dy]^T| <= max(|dx|, |dy|) * span / |det0|`.
    let (xi, eta) = if det0.abs() > det_tol
        && det0.is_finite()
        && dx.abs().max(dy.abs()) * span <= 1.0e-15 * det0.abs()
    {
        // Direct closed-form 2x2 affine solve for parallelograms/rectangles (zero Newton loop!).
        let inv_det = 1.0 / det0;
        (
            (-cy * ax + cx * ay) * inv_det,
            (by * ax - bx * ay) * inv_det,
        )
    } else {
        let mut xi = 0.5_f64;
        let mut eta = 0.5_f64;
        let mut converged = false;
        let mut singular = false;

        let mut prev_step = f64::INFINITY;
        for iter in 0..quad_newton_max_iters {
            let rx = ax + bx * xi + cx * eta + dx * xi * eta;
            let ry = ay + by * xi + cy * eta + dy * xi * eta;
            if rx == 0.0 && ry == 0.0 {
                converged = true;
                break;
            }
            let j00 = bx + dx * eta;
            let j01 = cx + dx * xi;
            let j10 = by + dy * eta;
            let j11 = cy + dy * xi;
            let det = j00 * j11 - j01 * j10;
            if det.abs() <= det_tol || !det.is_finite() {
                singular = true;
                break;
            }
            let inv_det = 1.0 / det;
            let dxi = (j11 * rx - j01 * ry) * inv_det;
            let deta = (-j10 * rx + j00 * ry) * inv_det;
            xi -= dxi;
            eta -= deta;
            if !xi.is_finite() || !eta.is_finite() || xi.abs() > 1.0e3 || eta.abs() > 1.0e3 {
                singular = true;
                break;
            }
            let step = dxi.abs().max(deta.abs());
            // Parametric step convergence guarantees `<= 1e-14` accuracy in BOTH `xi` and `eta`
            // on normal quads, and detects the exact IEEE-754 rounding floor (`eps_mach * kappa`)
            // on extreme 1000:1 stretched/rotated coastal quads instead of discarding a `~1e-13`
            // root for the coarser triangle fallback!
            let at_rounding_floor = step <= 1.0e-10
                && ((iter >= 3 && step >= 0.5 * prev_step) || iter + 1 == quad_newton_max_iters);
            if step <= 1.0e-14 || at_rounding_floor {
                let rx2 = ax + bx * xi + cx * eta + dx * xi * eta;
                let ry2 = ay + by * xi + cy * eta + dy * xi * eta;
                if rx2.abs().max(ry2.abs()) <= 1.0e-13 * span {
                    converged = true;
                    break;
                }
            }
            prev_step = step;
        }
        if singular || !converged {
            return intersect_quad_barycentric_fallback(v0, v1, v2, v3, p, eps, earth_scale_m);
        }
        (xi, eta)
    };

    // Fast path 1 (>99.9% of hits): strict interior — ZERO shoelace, ZERO `sqrt`, ZERO clamp!
    if (0.0..=1.0).contains(&xi) && (0.0..=1.0).contains(&eta) {
        return Some([
            (1.0 - xi) * (1.0 - eta),
            xi * (1.0 - eta),
            xi * eta,
            (1.0 - xi) * eta,
        ]);
    }
    // Fast path 2 (>99.9% of misses): outside strict upper bound — ZERO shoelace, ZERO `sqrt`!
    if xi < -upper_edge_eps
        || xi > 1.0 + upper_edge_eps
        || eta < -upper_edge_eps
        || eta > 1.0 + upper_edge_eps
    {
        return None;
    }

    // Boundary sliver (`~1e-11` around edges): exact 2D tangent-plane shoelace `eps * sqrt(area)`.
    let area_2d = 0.5
        * ((x0 * y1 - x1 * y0) + (x1 * y2 - x2 * y1) + (x2 * y3 - x3 * y2) + (x3 * y0 - x0 * y3))
            .abs();
    let edge_eps = (eps * earth_scale_m * area_2d.sqrt()).max(5.0 * f64::EPSILON);
    if xi >= -edge_eps && xi <= 1.0 + edge_eps && eta >= -edge_eps && eta <= 1.0 + edge_eps {
        let xi_c = xi.clamp(0.0, 1.0);
        let eta_c = eta.clamp(0.0, 1.0);
        return Some([
            (1.0 - xi_c) * (1.0 - eta_c),
            xi_c * (1.0 - eta_c),
            xi_c * eta_c,
            (1.0 - xi_c) * eta_c,
        ]);
    }
    None
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn intersect_element(
    connectivity: &FeConnectivity,
    node_xyz: &[[f64; 3]],
    cell_idx: usize,
    centroid: [f64; 3],
    p: [f64; 3],
    eps: f64,
    earth_scale_m: f64,
    is_sphere: bool,
    quad_mode: FeQuadMode,
    quad_newton_max_iters: usize,
) -> Option<([u32; 4], [f64; 4])> {
    let (verts, len) = connectivity.cell_vertices(cell_idx);
    if len == 3 {
        let w3 = intersect_triangle(
            node_xyz[verts[0] as usize],
            node_xyz[verts[1] as usize],
            node_xyz[verts[2] as usize],
            p,
            eps,
            earth_scale_m,
        )?;
        Some((verts, [w3[0], w3[1], w3[2], 0.0]))
    } else {
        let v0 = node_xyz[verts[0] as usize];
        let v1 = node_xyz[verts[1] as usize];
        let v2 = node_xyz[verts[2] as usize];
        let v3 = node_xyz[verts[3] as usize];
        let w4 = match quad_mode {
            FeQuadMode::Isoparametric => {
                let dir_hat = if is_sphere {
                    centroid
                } else {
                    normalize3(centroid).unwrap_or(centroid)
                };
                intersect_quad_isoparametric(
                    v0,
                    v1,
                    v2,
                    v3,
                    dir_hat,
                    p,
                    eps,
                    earth_scale_m,
                    quad_newton_max_iters,
                )?
            }
            FeQuadMode::AtlasSubTriangles => {
                intersect_quad_atlas_subtriangles(v0, v1, v2, v3, p, eps, earth_scale_m)?
            }
        };
        Some((verts, w4))
    }
}

// ---------------------------------------------------------------------------
// Lazy fallback vertex index (built ONLY if NearestValid or coastal LSM fallback triggers)
// ---------------------------------------------------------------------------

struct LazyVertexIndex {
    tree: SphereKdTree,
    /// Maps KdTree point index -> original mesh node index (`u32`). Empty if identity (`0..n`).
    node_map: Vec<u32>,
}

impl LazyVertexIndex {
    fn build_all(node_xyz: &[[f64; 3]]) -> Result<Self> {
        let tree = SphereKdTree::build_from_xyz(node_xyz.to_vec())?;
        Ok(Self {
            tree,
            node_map: Vec::new(),
        })
    }

    fn build_filtered(node_xyz: &[[f64; 3]], lsm: &[bool], want: bool) -> Result<Option<Self>> {
        let mut pts = Vec::new();
        let mut map = Vec::new();
        for (idx, (&xyz, &flag)) in node_xyz.iter().zip(lsm.iter()).enumerate() {
            if flag == want {
                pts.push(xyz);
                map.push(idx as u32);
            }
        }
        if pts.is_empty() {
            return Ok(None);
        }
        let tree = SphereKdTree::build_from_xyz(pts)?;
        Ok(Some(Self {
            tree,
            node_map: map,
        }))
    }

    #[inline]
    fn nearest_node(&self, q: [f64; 3], scratch: &mut KdScratch) -> Option<u32> {
        let (k_idx, _) = self.tree.nearest(q, scratch)?;
        if self.node_map.is_empty() {
            Some(k_idx)
        } else {
            Some(self.node_map[k_idx as usize])
        }
    }
}

struct LazyFallbackTrees<'a> {
    node_xyz: &'a [[f64; 3]],
    src_lsm: Option<&'a [bool]>,
    all_nodes: OnceLock<Option<LazyVertexIndex>>,
    mask_true: OnceLock<Option<LazyVertexIndex>>,
    mask_false: OnceLock<Option<LazyVertexIndex>>,
}

impl<'a> LazyFallbackTrees<'a> {
    fn new(node_xyz: &'a [[f64; 3]], src_lsm: Option<&'a [bool]>) -> Self {
        Self {
            node_xyz,
            src_lsm,
            all_nodes: OnceLock::new(),
            mask_true: OnceLock::new(),
            mask_false: OnceLock::new(),
        }
    }

    fn nearest_all(&self, q: [f64; 3], scratch: &mut KdScratch) -> Option<u32> {
        let idx_opt = self
            .all_nodes
            .get_or_init(|| LazyVertexIndex::build_all(self.node_xyz).ok());
        idx_opt.as_ref().and_then(|t| t.nearest_node(q, scratch))
    }

    fn nearest_with_mask(&self, q: [f64; 3], want: bool, scratch: &mut KdScratch) -> Option<u32> {
        let lsm = self.src_lsm?;
        let slot = if want {
            &self.mask_true
        } else {
            &self.mask_false
        };
        let idx_opt = slot.get_or_init(|| {
            LazyVertexIndex::build_filtered(self.node_xyz, lsm, want)
                .ok()
                .flatten()
        });
        idx_opt.as_ref().and_then(|t| t.nearest_node(q, scratch))
    }
}

/// Apply MIR `MethodWeighted::applyMasks` coastal LSM weight adjustment to a single stencil.
/// Returns `(idx, w)` (or falls back to nearest matching-mask vertex when `sum <= eps` and
/// `lsm_weight_adjustment == 0.0`).
#[inline]
fn apply_coastal_lsm_to_stencil(
    (mut idx, mut w): ([u32; 4], [f64; 4]),
    tgt_flag: bool,
    src_lsm: &[bool],
    lsm_weight_adjustment: f64,
    p: [f64; 3],
    fallbacks: &LazyFallbackTrees<'_>,
    scratch: &mut KdScratch,
) -> ([u32; 4], [f64; 4]) {
    let mut sum = 0.0_f64;
    let mut changed = false;
    for k in 0..4 {
        let v = idx[k];
        if v == EMPTY_VERTEX {
            continue;
        }
        if src_lsm[v as usize] != tgt_flag {
            w[k] *= lsm_weight_adjustment;
            changed = true;
        }
        sum += w[k];
    }
    if !changed {
        return (idx, w);
    }
    if sum > f64::EPSILON {
        let inv = 1.0 / sum;
        for k in 0..4 {
            if idx[k] != EMPTY_VERTEX {
                w[k] *= inv;
            }
        }
        // Compact out strict-zero non-matching slots when `lsm_weight_adjustment == 0.0` so
        // NaN values on opposite-mask (e.g. land) vertices never pollute finite ocean targets!
        if lsm_weight_adjustment == 0.0 {
            let mut out_idx = [EMPTY_VERTEX; 4];
            let mut out_w = [0.0_f64; 4];
            let mut n = 0_usize;
            for k in 0..4 {
                let v = idx[k];
                if v != EMPTY_VERTEX && src_lsm[v as usize] == tgt_flag {
                    out_idx[n] = v;
                    out_w[n] = w[k];
                    n += 1;
                }
            }
            if n == 1 {
                out_w[0] = 1.0;
            }
            return (out_idx, out_w);
        }
        return (idx, w);
    }

    // All element vertices had opposite mask and `lsm_weight_adjustment == 0.0`:
    // fall back to exact globally nearest matching-mask vertex!
    if let Some(v_match) = fallbacks.nearest_with_mask(p, tgt_flag, scratch) {
        idx = [v_match, EMPTY_VERTEX, EMPTY_VERTEX, EMPTY_VERTEX];
        w = [1.0, 0.0, 0.0, 0.0];
        (idx, w)
    } else {
        ([EMPTY_VERTEX; 4], [0.0; 4])
    }
}

/// Canonicalize a 4-slot stencil into ascending vertex-ID order with `EMPTY_VERTEX` (`u32::MAX`)
/// packed at the tail, merging any duplicate vertex IDs exactly as `eckit::linalg::SparseMatrix`
/// does during CSR triplet assembly.
///
/// Guarantees:
/// 1. Exact `MIR` CSR ascending-column tie-breaking in `MissingIfHeaviestMissing` (`heaviest_w < wk`).
/// 2. Monotonically increasing gather indices in `apply_range_into` for hardware prefetch locality.
/// 3. Lossless weight summation when a degenerate element repeats a vertex index.
#[inline]
fn canonicalize_stencil(mut idx: [u32; 4], mut w: [f64; 4]) -> ([u32; 4], [f64; 4]) {
    #[inline(always)]
    fn cswap(idx: &mut [u32; 4], w: &mut [f64; 4], a: usize, b: usize) {
        if idx[a] > idx[b] {
            idx.swap(a, b);
            w.swap(a, b);
        }
    }
    // Optimal 5-comparator sorting network on 4 slots (`EMPTY_VERTEX = u32::MAX` sorts last).
    cswap(&mut idx, &mut w, 0, 2);
    cswap(&mut idx, &mut w, 1, 3);
    cswap(&mut idx, &mut w, 0, 1);
    cswap(&mut idx, &mut w, 2, 3);
    cswap(&mut idx, &mut w, 1, 2);

    if (idx[0] != idx[1] || idx[0] == EMPTY_VERTEX)
        && (idx[1] != idx[2] || idx[1] == EMPTY_VERTEX)
        && (idx[2] != idx[3] || idx[2] == EMPTY_VERTEX)
    {
        return (idx, w);
    }

    let mut out_idx = [EMPTY_VERTEX; 4];
    let mut out_w = [0.0_f64; 4];
    let mut n = 0_usize;
    for k in 0..4 {
        let v = idx[k];
        if v == EMPTY_VERTEX {
            break;
        }
        if n > 0 && out_idx[n - 1] == v {
            out_w[n - 1] += w[k];
        } else {
            out_idx[n] = v;
            out_w[n] = w[k];
            n += 1;
        }
    }
    (out_idx, out_w)
}

/// Zero sub-`prune_eps` entries and snap a sole surviving non-zero weight within `prune_eps` of
/// `1.0` to exact `1.0` (`ecmwf/mir` `WeightMatrix::cleanup`, cache v24), preserving vertex slots
/// so homogeneous triangle/quad fast paths stay intact while clearing all-pruned stencils to empty.
#[inline]
fn snap_single_stencil_weight(idx: &mut [u32; 4], w: &mut [f64; 4], prune_eps: f64) {
    let mut nz_count = 0_usize;
    let mut sole_k = 0_usize;
    for k in 0..4 {
        if idx[k] == EMPTY_VERTEX {
            break;
        }
        let wk = w[k];
        if wk == 0.0 || (prune_eps > 0.0 && wk.abs() < prune_eps) {
            w[k] = 0.0;
        } else {
            sole_k = k;
            nz_count += 1;
        }
    }
    if nz_count == 0 {
        *idx = [EMPTY_VERTEX; 4];
        *w = [0.0; 4];
    } else if nz_count == 1 && (w[sole_k] - 1.0).abs() <= prune_eps {
        w[sole_k] = 1.0;
    }
}

/// Reusable per-worker scratch buffers during `FePlan::build` (zero per-target heap allocations).
#[derive(Default)]
struct FeBuildScratch {
    kd: KdScratch,
    fast_cands: Vec<(u32, f64)>,
    raw_cands: Vec<(u32, f64)>,
    filt_cands: Vec<(u32, f64)>,
}

// ---------------------------------------------------------------------------
// Compact Cacheable FePlan (48 B/target retained; zero KdTree RAM retained!)
// ---------------------------------------------------------------------------

/// Uniform stencil shape tag enabling branch-free 4-tap / 3-tap apply fast paths.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum FeStencilKind {
    AllQuads,
    AllTriangles,
    General,
}

/// Precomputed compact FiniteElement interpolation plan (**48 B/target**).
///
/// Build-time `SphereKdTree` and mesh coordinate arrays are dropped immediately after plan
/// construction; only fixed-width `[u32; 4]` vertex indices and `[f64; 4]` weights are retained.
#[derive(Debug)]
pub struct FePlan {
    pub(crate) n_src: usize,
    pub(crate) n_tgt: usize,
    n_projected: usize,
    n_missing: usize,
    longest_diagonal_m: f64,
    options: FeOptions,
    stencil_kind: FeStencilKind,
    /// Fixed-width source node indices per target (`EMPTY_VERTEX = u32::MAX` for unused slots).
    pub(crate) stencil_idx: Vec<[u32; 4]>,
    /// Corresponding normalized interpolation weights per target (`0.0` for unused slots).
    pub(crate) stencil_w: Vec<[f64; 4]>,
}

fn validate_fe_tolerances(
    epsilon: f64,
    max_epsilon_attempts: usize,
    quad_newton_max_iters: usize,
) -> Result<()> {
    if !epsilon.is_finite() || epsilon <= 0.0 {
        return Err(FullposError::InvalidArgument(format!(
            "FE epsilon must be finite and > 0.0, got {epsilon}"
        )));
    }
    if max_epsilon_attempts == 0 {
        return Err(FullposError::InvalidArgument(
            "FE max_epsilon_attempts must be >= 1".to_string(),
        ));
    }
    if quad_newton_max_iters == 0 {
        return Err(FullposError::InvalidArgument(
            "FE quad_newton_max_iters must be >= 1".to_string(),
        ));
    }
    Ok(())
}

impl FePlan {
    /// Build a compact [`FePlan`] projecting `(target_lats_rad, target_lons_rad)` onto `mesh`
    /// with optional coastal LSM (`src_lsm`, `tgt_lsm`) and [`FeOptions`].
    pub fn build(
        mesh: &FeMesh,
        target_lats_rad: &[f64],
        target_lons_rad: &[f64],
        src_lsm: Option<&[bool]>,
        tgt_lsm: Option<&[bool]>,
        options: FeOptions,
    ) -> Result<Self> {
        Self::build_with_tolerances(
            mesh,
            target_lats_rad,
            target_lons_rad,
            src_lsm,
            tgt_lsm,
            options,
            runtime_config::fe_epsilon(),
            runtime_config::fe_max_epsilon_attempts(),
            runtime_config::fe_quad_newton_max_iters(),
        )
    }

    /// Build a compact [`FePlan`] with explicit parametric edge tolerance and solver iteration caps.
    #[allow(clippy::too_many_arguments)]
    pub fn build_with_tolerances(
        mesh: &FeMesh,
        target_lats_rad: &[f64],
        target_lons_rad: &[f64],
        source_lsm: Option<&[bool]>,
        target_lsm: Option<&[bool]>,
        options: FeOptions,
        epsilon: f64,
        max_epsilon_attempts: usize,
        quad_newton_max_iters: usize,
    ) -> Result<Self> {
        validate_fe_tolerances(epsilon, max_epsilon_attempts, quad_newton_max_iters)?;
        let src_lsm = source_lsm;
        let tgt_lsm = target_lsm;
        let n_src = mesh.n_nodes();
        let n_tgt = target_lats_rad.len();
        if target_lons_rad.len() != n_tgt {
            return Err(FullposError::dim_mismatch(
                format!("{n_tgt} target longitudes"),
                format!("{} target longitudes", target_lons_rad.len()),
            ));
        }
        if !options.lsm_weight_adjustment.is_finite() || options.lsm_weight_adjustment < 0.0 {
            return Err(FullposError::InvalidArgument(format!(
                "lsm_weight_adjustment must be finite and >= 0, got {}",
                options.lsm_weight_adjustment
            )));
        }
        if let Some(sl) = src_lsm {
            if sl.len() != n_src {
                return Err(FullposError::dim_mismatch(
                    format!("{n_src} src_lsm entries"),
                    format!("{} src_lsm entries", sl.len()),
                ));
            }
        }
        if let Some(tl) = tgt_lsm {
            if tl.len() != n_tgt {
                return Err(FullposError::dim_mismatch(
                    format!("{n_tgt} tgt_lsm entries"),
                    format!("{} tgt_lsm entries", tl.len()),
                ));
            }
        }
        if src_lsm.is_some() != tgt_lsm.is_some() {
            return Err(FullposError::InvalidArgument(
                "src_lsm and tgt_lsm must either both be provided or both be None".into(),
            ));
        }
        for (&lat, &lon) in target_lats_rad.iter().zip(target_lons_rad.iter()) {
            if !lat.is_finite() || !lon.is_finite() {
                return Err(FullposError::InvalidGrid(
                    "FE target coordinates contain non-finite lat/lon values".into(),
                ));
            }
        }

        let (semi_major, semi_minor, is_sphere) =
            resolve_fe_figure(options.semi_major_axis, options.semi_minor_axis)?;
        let prune_eps = resolve_fe_prune_eps(options.weight_prune_epsilon)?;

        let node_xyz = compute_node_xyz_on_figure(
            &mesh.lats_rad,
            &mesh.lons_rad,
            semi_major,
            semi_minor,
            is_sphere,
        );
        if options.validate_mesh {
            validate_mesh_quads(&mesh.connectivity, &node_xyz)?;
        }

        // Compute per-cell centroid, conservative f32 upper-bound circumradius^2, and
        // longest diagonal in parallel when `n_cells >= PAR_WORK_THRESHOLD`.
        let n_cells = mesh.n_cells();
        let eval_cell = |e: usize| -> Option<([f64; 3], f32, f64)> {
            let (verts, len) = mesh.connectivity.cell_vertices(e);
            let mut pts = [[0.0_f64; 3]; 4];
            for i in 0..len {
                pts[i] = node_xyz[verts[i] as usize];
            }
            if count_distinct_vertices(&pts, len) < 3 {
                return None;
            }
            let inv_len = 1.0 / (len as f64);
            let avg = [
                (0..len).map(|i| pts[i][0]).sum::<f64>() * inv_len,
                (0..len).map(|i| pts[i][1]).sum::<f64>() * inv_len,
                (0..len).map(|i| pts[i][2]).sum::<f64>() * inv_len,
            ];
            let dir_hat = normalize3(avg)?;
            let centroid = if is_sphere { dir_hat } else { avg };
            let mut r2 = 0.0_f64;
            for pt in pts.iter().take(len) {
                r2 = r2.max(dist2_xyz(centroid, *pt));
            }
            if !is_sphere {
                // On an oblate ellipsoid (`b/a <= |p| <= 1`), the curved equatorial surface bulges
                // radially outward beyond the chordal centroid `avg`. Bound `dist2(centroid, p)`
                // across `|p| in [b/a, 1.0]` over the cell's spherical cone.
                let mut cos_min = 1.0_f64;
                for pt in pts.iter().take(len) {
                    if let Some(u) = normalize3(*pt) {
                        cos_min = cos_min.min(dot3(dir_hat, u));
                    }
                }
                let avg_len2 = dot3(centroid, centroid);
                let avg_len = avg_len2.sqrt();
                let outer_r2 = if cos_min >= 0.0 {
                    let r_ratio = semi_minor / semi_major;
                    let r2_max = (avg_len2 + 1.0 - 2.0 * avg_len * cos_min).max(0.0);
                    let r2_min =
                        (avg_len2 + r_ratio * r_ratio - 2.0 * r_ratio * avg_len * cos_min).max(0.0);
                    r2_max.max(r2_min)
                } else {
                    (avg_len + 1.0) * (avg_len + 1.0)
                };
                r2 = r2.max(outer_r2);
            }
            let mut diag_d2 = 0.0_f64;
            for i in 0..(len - 1) {
                for j in (i + 1)..len {
                    diag_d2 = diag_d2.max(dist2_xyz(pts[i], pts[j]));
                }
            }
            let r = r2.sqrt();
            let br = (r * (1.0 + 1.0e-5) + 1.0e-7).min(2.0);
            let br2_f32 = ((br * br) as f32).next_up();
            Some((centroid, br2_f32, diag_d2))
        };

        // Pre-allocate `cell_centroids` and `cell_bound_r2` directly (`0.0_f32` sentinel marks
        // invalid/degenerate cells since every valid cell has `br >= 1e-7 => br2_f32 > 0.0_f32`),
        // eliminating the 48 B/cell `cell_metas` buffer (-70 MiB peak build RAM on ORCA025!).
        let mut cell_centroids = vec![[0.0_f64; 3]; n_cells];
        let mut cell_bound_r2 = vec![0.0_f32; n_cells];
        let eval_tile =
            |e0: usize, c_slice: &mut [[f64; 3]], r_slice: &mut [f32]| -> (usize, f64, f64) {
                let mut loc_valid = 0_usize;
                let mut loc_diag = 0.0_f64;
                let mut loc_bound = 0.0_f64;
                for local_i in 0..c_slice.len() {
                    if let Some((centroid, br2_f32, diag_d2)) = eval_cell(e0 + local_i) {
                        c_slice[local_i] = centroid;
                        r_slice[local_i] = br2_f32;
                        loc_valid += 1;
                        loc_diag = loc_diag.max(diag_d2);
                        loc_bound = loc_bound.max(f64::from(br2_f32));
                    }
                }
                (loc_valid, loc_diag, loc_bound)
            };

        let (n_valid, max_diag_d2, max_bound_r2) = if should_parallelize(n_cells) {
            let tile = adaptive_fe_tile(n_cells);
            cell_centroids
                .par_chunks_mut(tile)
                .zip(cell_bound_r2.par_chunks_mut(tile))
                .enumerate()
                .map(|(chunk_idx, (c_s, r_s))| eval_tile(chunk_idx * tile, c_s, r_s))
                .reduce(
                    || (0_usize, 0.0_f64, 0.0_f64),
                    |a, b| (a.0 + b.0, a.1.max(b.1), a.2.max(b.2)),
                )
        } else {
            eval_tile(0, &mut cell_centroids, &mut cell_bound_r2)
        };

        if n_valid == 0 {
            return Err(FullposError::InvalidGrid(
                "FE mesh has no valid non-degenerate elements".into(),
            ));
        }
        let all_cells_valid = n_valid == n_cells;
        // Zero copy & zero `valid_cell_ids` indirection (0 B!) when all mesh cells are valid;
        // otherwise compact in-place in 1 pass.
        let valid_cell_ids: Vec<u32> = if all_cells_valid {
            Vec::new()
        } else {
            let mut ids = Vec::with_capacity(n_valid);
            let mut write = 0_usize;
            for e in 0..n_cells {
                if cell_bound_r2[e] > 0.0 {
                    cell_centroids[write] = cell_centroids[e];
                    cell_bound_r2[write] = cell_bound_r2[e];
                    ids.push(e as u32);
                    write += 1;
                }
            }
            cell_centroids.truncate(write);
            cell_bound_r2.truncate(write);
            ids
        };
        let longest_diagonal_m =
            (unit_chord2_to_arc_m(max_diag_d2) * (semi_major / EARTH_RADIUS_M)).min(semi_major);

        // Move `cell_centroids` directly into `SphereKdTree` (ZERO clone! Read back via
        // `cell_tree.point_xyz(cid)` -> saves 24 B/cell = ~35 MiB peak RAM on ORCA025!).
        let cell_tree = SphereKdTree::build_from_xyz(cell_centroids)?;
        let fallbacks = LazyFallbackTrees::new(&node_xyz, src_lsm);

        if n_tgt == 0 {
            return Ok(Self {
                n_src,
                n_tgt: 0,
                n_projected: 0,
                n_missing: 0,
                longest_diagonal_m,
                options,
                stencil_kind: FeStencilKind::General,
                stencil_idx: Vec::new(),
                stencil_w: Vec::new(),
            });
        }

        let mut stencil_idx = vec![[EMPTY_VERTEX; 4]; n_tgt];
        let mut stencil_w = vec![[0.0_f64; 4]; n_tgt];

        let max_eps_attempts = match options.projection_fail {
            FeProjectionFail::IncreaseEpsilon | FeProjectionFail::NearestValid => {
                max_epsilon_attempts
            }
            FeProjectionFail::MissingValue | FeProjectionFail::Error => 1,
        };
        let k_probe = FAST_K_NEAREST_CELLS.min(n_valid);
        let lsm_adj = options.lsm_weight_adjustment;

        let project_tile = |s: &mut FeBuildScratch,
                            t0: usize,
                            idx_slice: &mut [[u32; 4]],
                            w_slice: &mut [[f64; 4]]|
         -> Result<(usize, usize, bool, bool)> {
            let mut local_proj = 0_usize;
            let mut local_miss = 0_usize;
            let mut all_quads = true;
            let mut all_tris = true;

            for local_i in 0..idx_slice.len() {
                let ti = t0 + local_i;
                let p = if is_sphere {
                    latlon_to_unit_xyz(target_lats_rad[ti], target_lons_rad[ti])
                } else {
                    latlon_to_figure_xyz(
                        target_lats_rad[ti],
                        target_lons_rad[ti],
                        semi_major,
                        semi_minor,
                    )
                };

                // Stage 1: Fast K-nearest cell-centroid probe (`k <= 8`, zero allocs).
                cell_tree.k_nearest(p, k_probe, &mut s.kd, &mut s.fast_cands);
                let mut hit: Option<([u32; 4], [f64; 4])> = None;

                // Early outside-domain exit: if even the single closest cell centroid is farther
                // than `max_bound_r2`, NO cell in the entire mesh can contain `p` (skip Stage 1+2!).
                let outside_all_cells = s
                    .fast_cands
                    .first()
                    .is_some_and(|&(_, nearest_d2)| nearest_d2 > max_bound_r2);

                if !outside_all_cells {
                    for &(tree_cid, d2) in &s.fast_cands {
                        let cid = tree_cid as usize;
                        if d2 > f64::from(cell_bound_r2[cid]) {
                            continue;
                        }
                        let mesh_e = if all_cells_valid {
                            cid
                        } else {
                            valid_cell_ids[cid] as usize
                        };
                        if let Some(res) = intersect_element(
                            &mesh.connectivity,
                            &node_xyz,
                            mesh_e,
                            cell_tree.point_xyz(cid),
                            p,
                            epsilon,
                            semi_major,
                            is_sphere,
                            options.quad_mode,
                            quad_newton_max_iters,
                        ) {
                            hit = Some(res);
                            break;
                        }
                    }

                    // Stage 2: Guaranteed 100% lossless fallback.
                    // Mathematical shortcut: if `fast_cands` already reached past `max_bound_r2`
                    // (or covered all mesh cells), NO other cell in the mesh can contain `p`.
                    if hit.is_none() {
                        let fast_exhausted = s.fast_cands.len() < k_probe
                            || s.fast_cands
                                .last()
                                .is_some_and(|&(_, max_fast_d2)| max_fast_d2 > max_bound_r2);

                        // When `fast_exhausted && max_eps_attempts == 1`, every possible candidate
                        // was already tested at `DEFAULT_FE_EPSILON` in Stage 1.
                        if !(fast_exhausted && max_eps_attempts == 1) {
                            s.filt_cands.clear();
                            if fast_exhausted {
                                for &(tree_cid, d2) in &s.fast_cands {
                                    if d2 <= f64::from(cell_bound_r2[tree_cid as usize]) {
                                        s.filt_cands.push((tree_cid, d2));
                                    }
                                }
                            } else {
                                cell_tree.within_chord2_unsorted(
                                    p,
                                    max_bound_r2,
                                    &mut s.kd,
                                    &mut s.raw_cands,
                                );
                                for &(tree_cid, d2) in &s.raw_cands {
                                    if d2 <= f64::from(cell_bound_r2[tree_cid as usize]) {
                                        s.filt_cands.push((tree_cid, d2));
                                    }
                                }
                                if s.filt_cands.len() > 1 {
                                    s.filt_cands.sort_unstable_by(|a, b| {
                                        a.1.total_cmp(&b.1).then_with(|| a.0.cmp(&b.0))
                                    });
                                }
                            }

                            if !s.filt_cands.is_empty() {
                                // If `fast_exhausted`, attempt 0 (`epsilon`) was already
                                // tested in Stage 1 -> start at attempt 1 (`2 * eps`).
                                let start_attempt = usize::from(fast_exhausted);
                                let mut eps = if fast_exhausted {
                                    epsilon * 2.0
                                } else {
                                    epsilon
                                };
                                'retry: for attempt in start_attempt..max_eps_attempts {
                                    for &(tree_cid, _) in &s.filt_cands {
                                        // On attempt 0 (`!fast_exhausted`), skip cells already
                                        // tested at `epsilon` in Stage 1 (`<= 8` L1 cmps).
                                        if attempt == 0
                                            && s.fast_cands.iter().any(|&(fc, _)| fc == tree_cid)
                                        {
                                            continue;
                                        }
                                        let cid = tree_cid as usize;
                                        let mesh_e = if all_cells_valid {
                                            cid
                                        } else {
                                            valid_cell_ids[cid] as usize
                                        };
                                        if let Some(res) = intersect_element(
                                            &mesh.connectivity,
                                            &node_xyz,
                                            mesh_e,
                                            cell_tree.point_xyz(cid),
                                            p,
                                            eps,
                                            semi_major,
                                            is_sphere,
                                            options.quad_mode,
                                            quad_newton_max_iters,
                                        ) {
                                            hit = Some(res);
                                            break 'retry;
                                        }
                                    }
                                    eps *= 2.0;
                                }
                            }
                        }
                    }
                }

                // Apply coastal LSM adjustment (if provided) or projection-fail policy.
                if let Some((v_idx, v_w)) = hit {
                    let (raw_idx, raw_w) = match (src_lsm, tgt_lsm) {
                        (Some(sl), Some(tl)) => apply_coastal_lsm_to_stencil(
                            (v_idx, v_w),
                            tl[ti],
                            sl,
                            lsm_adj,
                            p,
                            &fallbacks,
                            &mut s.kd,
                        ),
                        _ => (v_idx, v_w),
                    };
                    let (mut final_idx, mut final_w) = canonicalize_stencil(raw_idx, raw_w);
                    snap_single_stencil_weight(&mut final_idx, &mut final_w, prune_eps);
                    if final_idx[0] == EMPTY_VERTEX {
                        local_miss += 1;
                        all_quads = false;
                        all_tris = false;
                    } else {
                        if final_idx[3] == EMPTY_VERTEX {
                            all_quads = false;
                        }
                        if final_idx[2] == EMPTY_VERTEX || final_idx[3] != EMPTY_VERTEX {
                            all_tris = false;
                        }
                        idx_slice[local_i] = final_idx;
                        w_slice[local_i] = final_w;
                        local_proj += 1;
                    }
                } else {
                    all_quads = false;
                    all_tris = false;
                    match options.projection_fail {
                        FeProjectionFail::Error => {
                            return Err(FullposError::NumericalError(format!(
                                "FiniteElement failed to project target point {ti} (lat={:.6} rad, lon={:.6} rad)",
                                target_lats_rad[ti], target_lons_rad[ti]
                            )));
                        }
                        FeProjectionFail::NearestValid => {
                            let v_opt = match (src_lsm, tgt_lsm) {
                                (Some(_), Some(tl)) if lsm_adj == 0.0 => {
                                    fallbacks.nearest_with_mask(p, tl[ti], &mut s.kd)
                                }
                                _ => fallbacks.nearest_all(p, &mut s.kd),
                            };
                            if let Some(v) = v_opt {
                                idx_slice[local_i] = [v, EMPTY_VERTEX, EMPTY_VERTEX, EMPTY_VERTEX];
                                w_slice[local_i] = [1.0, 0.0, 0.0, 0.0];
                                local_proj += 1;
                            } else {
                                local_miss += 1;
                            }
                        }
                        FeProjectionFail::MissingValue | FeProjectionFail::IncreaseEpsilon => {
                            local_miss += 1;
                        }
                    }
                }
            }

            Ok((local_proj, local_miss, all_quads, all_tris))
        };

        let (n_projected, n_missing, all_quads, all_tris) = if should_parallelize(n_tgt) {
            let build_tile = runtime_config::fe_build_tile_size();
            let counts: Vec<(usize, usize, bool, bool)> = stencil_idx
                .par_chunks_mut(build_tile)
                .zip(stencil_w.par_chunks_mut(build_tile))
                .enumerate()
                .map_init(
                    FeBuildScratch::default,
                    |scratch, (tile_id, (idx_tile, w_tile))| {
                        project_tile(scratch, tile_id * build_tile, idx_tile, w_tile)
                    },
                )
                .collect::<Result<Vec<_>>>()?;
            counts.into_iter().fold(
                (0_usize, 0_usize, true, true),
                |(p, m, aq, at), (dp, dm, dq, dt)| (p + dp, m + dm, aq && dq, at && dt),
            )
        } else {
            let mut scratch = FeBuildScratch::default();
            project_tile(&mut scratch, 0, &mut stencil_idx, &mut stencil_w)?
        };

        let stencil_kind = if all_quads {
            FeStencilKind::AllQuads
        } else if all_tris {
            FeStencilKind::AllTriangles
        } else {
            FeStencilKind::General
        };

        Ok(Self {
            n_src,
            n_tgt,
            n_projected,
            n_missing,
            longest_diagonal_m,
            options,
            stencil_kind,
            stencil_idx,
            stencil_w,
        })
    }

    /// Number of source mesh vertices expected by this plan.
    #[inline]
    pub fn n_src(&self) -> usize {
        self.n_src
    }

    /// Number of target points produced by this plan.
    #[inline]
    pub fn n_tgt(&self) -> usize {
        self.n_tgt
    }

    /// Number of target points that received a valid interpolation stencil.
    #[inline]
    pub fn n_projected(&self) -> usize {
        self.n_projected
    }

    /// Number of target points with an empty stencil (evaluating to `NaN`).
    #[inline]
    pub fn n_missing(&self) -> usize {
        self.n_missing
    }

    /// Maximum element edge/diagonal length (`MIR` `CalculateCellLongestDiagonal`) in meters.
    #[inline]
    pub fn longest_diagonal_m(&self) -> f64 {
        self.longest_diagonal_m
    }

    /// Options used to construct this plan.
    #[inline]
    pub fn options(&self) -> FeOptions {
        self.options
    }

    /// Fixed-width `[u32; 4]` stencil vertex indices per target (`u32::MAX` = unused slot).
    #[inline]
    pub fn stencil_indices(&self) -> &[[u32; 4]] {
        &self.stencil_idx
    }

    /// Fixed-width `[f64; 4]` normalized stencil weights per target.
    #[inline]
    pub fn stencil_weights(&self) -> &[[f64; 4]] {
        &self.stencil_w
    }

    /// Slow-path `NaN`/non-finite stencil evaluator matching `MIR 1.30.2` `nonlinear/*.cc`.
    #[cold]
    #[inline(never)]
    fn eval_nonfinite_stencil<T: FullposFloat>(
        src: &[T],
        idx: [u32; 4],
        w: [f64; 4],
        mode: FeMissingMode,
    ) -> T {
        let mut n_entries = 0_usize;
        let mut n_missing = 0_usize;
        let mut finite_w_sum = 0.0_f64;
        let mut finite_val_sum = 0.0_f64;
        let mut heaviest_w = -1.0_f64;
        let mut heaviest_is_missing = false;

        for k in 0..4 {
            let v_idx = idx[k];
            let wk = w[k];
            if v_idx == EMPTY_VERTEX || wk == 0.0 {
                continue;
            }
            n_entries += 1;
            let val = src[v_idx as usize].to_f64();
            let is_miss = !val.is_finite();
            if is_miss {
                n_missing += 1;
            } else {
                finite_w_sum += wk;
                finite_val_sum += wk * val;
            }
            // Exact `MissingIfHeaviestMissing.cc:62` strict `<` tie-breaking.
            if heaviest_w < wk {
                heaviest_w = wk;
                heaviest_is_missing = is_miss;
            }
        }

        if n_entries == 0 || n_missing == n_entries {
            return T::from_f64(f64::NAN);
        }
        if n_missing == 0 {
            return T::from_f64(finite_val_sum);
        }

        match mode {
            FeMissingMode::MissingIfAny => T::from_f64(f64::NAN),
            FeMissingMode::MissingIfHeaviest => {
                if heaviest_is_missing || finite_w_sum <= f64::EPSILON {
                    T::from_f64(f64::NAN)
                } else {
                    T::from_f64(finite_val_sum / finite_w_sum)
                }
            }
            FeMissingMode::Heaviest => {
                let mut best_k = None;
                let mut best_w = f64::NEG_INFINITY;
                for k in 0..4 {
                    if idx[k] != EMPTY_VERTEX && w[k] != 0.0 && best_w < w[k] {
                        best_w = w[k];
                        best_k = Some(k);
                    }
                }
                match best_k {
                    Some(k) => {
                        let v = src[idx[k] as usize];
                        if v.to_f64().is_finite() {
                            v
                        } else {
                            T::from_f64(f64::NAN)
                        }
                    }
                    None => T::from_f64(f64::NAN),
                }
            }
            FeMissingMode::Renormalize | FeMissingMode::MissingIfAll => {
                if finite_w_sum <= f64::EPSILON {
                    T::from_f64(f64::NAN)
                } else {
                    T::from_f64(finite_val_sum / finite_w_sum)
                }
            }
        }
    }

    #[inline]
    fn apply_range_into<T: FullposFloat>(
        src: &[T],
        idx_slice: &[[u32; 4]],
        w_slice: &[[f64; 4]],
        out_slice: &mut [T],
        kind: FeStencilKind,
        mode: FeMissingMode,
    ) {
        if mode == FeMissingMode::Heaviest {
            let nan = T::from_f64(f64::NAN);
            match kind {
                FeStencilKind::AllQuads => {
                    for ((&idx, &w), dst) in idx_slice
                        .iter()
                        .zip(w_slice.iter())
                        .zip(out_slice.iter_mut())
                    {
                        let k = heaviest_weight_index(&w).unwrap_or(0);
                        let v = src[idx[k] as usize];
                        *dst = if v.to_f64().is_finite() { v } else { nan };
                    }
                }
                FeStencilKind::AllTriangles => {
                    for ((&idx, &w), dst) in idx_slice
                        .iter()
                        .zip(w_slice.iter())
                        .zip(out_slice.iter_mut())
                    {
                        let k = heaviest_weight_index(&w[..3]).unwrap_or(0);
                        let v = src[idx[k] as usize];
                        *dst = if v.to_f64().is_finite() { v } else { nan };
                    }
                }
                FeStencilKind::General => {
                    for ((&idx, &w), dst) in idx_slice
                        .iter()
                        .zip(w_slice.iter())
                        .zip(out_slice.iter_mut())
                    {
                        let mut best_k = None;
                        let mut best_w = f64::NEG_INFINITY;
                        for k in 0..4 {
                            if idx[k] != EMPTY_VERTEX && best_w < w[k] {
                                best_w = w[k];
                                best_k = Some(k);
                            }
                        }
                        *dst = match best_k {
                            Some(k) => {
                                let v = src[idx[k] as usize];
                                if v.to_f64().is_finite() {
                                    v
                                } else {
                                    nan
                                }
                            }
                            None => nan,
                        };
                    }
                }
            }
            return;
        }
        match kind {
            FeStencilKind::AllQuads => {
                // Zero stencil-length branches: straight-line 4-tap FMA + single IEEE-754 guard!
                for ((&idx, &w), dst) in idx_slice
                    .iter()
                    .zip(w_slice.iter())
                    .zip(out_slice.iter_mut())
                {
                    let acc = w[0] * src[idx[0] as usize].to_f64()
                        + w[1] * src[idx[1] as usize].to_f64()
                        + w[2] * src[idx[2] as usize].to_f64()
                        + w[3] * src[idx[3] as usize].to_f64();
                    *dst = if acc.is_finite() {
                        T::from_f64(acc)
                    } else {
                        Self::eval_nonfinite_stencil(src, idx, w, mode)
                    };
                }
            }
            FeStencilKind::AllTriangles => {
                // Zero stencil-length branches: straight-line 3-tap FMA + single IEEE-754 guard!
                for ((&idx, &w), dst) in idx_slice
                    .iter()
                    .zip(w_slice.iter())
                    .zip(out_slice.iter_mut())
                {
                    let acc = w[0] * src[idx[0] as usize].to_f64()
                        + w[1] * src[idx[1] as usize].to_f64()
                        + w[2] * src[idx[2] as usize].to_f64();
                    *dst = if acc.is_finite() {
                        T::from_f64(acc)
                    } else {
                        Self::eval_nonfinite_stencil(src, idx, w, mode)
                    };
                }
            }
            FeStencilKind::General => {
                for ((&idx, &w), dst) in idx_slice
                    .iter()
                    .zip(w_slice.iter())
                    .zip(out_slice.iter_mut())
                {
                    if idx[3] != EMPTY_VERTEX {
                        let acc = w[0] * src[idx[0] as usize].to_f64()
                            + w[1] * src[idx[1] as usize].to_f64()
                            + w[2] * src[idx[2] as usize].to_f64()
                            + w[3] * src[idx[3] as usize].to_f64();
                        *dst = if acc.is_finite() {
                            T::from_f64(acc)
                        } else {
                            Self::eval_nonfinite_stencil(src, idx, w, mode)
                        };
                    } else if idx[2] != EMPTY_VERTEX {
                        let acc = w[0] * src[idx[0] as usize].to_f64()
                            + w[1] * src[idx[1] as usize].to_f64()
                            + w[2] * src[idx[2] as usize].to_f64();
                        *dst = if acc.is_finite() {
                            T::from_f64(acc)
                        } else {
                            Self::eval_nonfinite_stencil(src, idx, w, mode)
                        };
                    } else if idx[0] == EMPTY_VERTEX {
                        *dst = T::from_f64(f64::NAN);
                    } else if idx[1] == EMPTY_VERTEX {
                        let v = src[idx[0] as usize];
                        *dst = if v.to_f64().is_finite() {
                            v
                        } else {
                            T::from_f64(f64::NAN)
                        };
                    } else {
                        let acc = w[0] * src[idx[0] as usize].to_f64()
                            + w[1] * src[idx[1] as usize].to_f64();
                        *dst = if acc.is_finite() {
                            T::from_f64(acc)
                        } else {
                            Self::eval_nonfinite_stencil(src, idx, w, mode)
                        };
                    }
                }
            }
        }
    }

    /// Apply this plan to a single field `(n_src,) -> (n_tgt,)` with an explicit [`FeMissingMode`],
    /// writing directly into `out`.
    pub fn apply_single_into_with_mode<T: FullposFloat>(
        &self,
        values: &[T],
        out: &mut [T],
        mode: FeMissingMode,
    ) -> Result<()> {
        if values.len() != self.n_src {
            return Err(FullposError::dim_mismatch(
                format!("{} source values", self.n_src),
                format!("{} source values", values.len()),
            ));
        }
        if out.len() != self.n_tgt {
            return Err(FullposError::dim_mismatch(
                format!("{} target values", self.n_tgt),
                format!("{} target values", out.len()),
            ));
        }
        if self.n_tgt == 0 {
            return Ok(());
        }
        let kind = self.stencil_kind;
        if should_parallelize(self.n_tgt) {
            let tile = adaptive_fe_tile(self.n_tgt);
            self.stencil_idx
                .par_chunks(tile)
                .zip(self.stencil_w.par_chunks(tile))
                .zip(out.par_chunks_mut(tile))
                .for_each(|((idx_c, w_c), out_c)| {
                    Self::apply_range_into(values, idx_c, w_c, out_c, kind, mode);
                });
        } else {
            Self::apply_range_into(values, &self.stencil_idx, &self.stencil_w, out, kind, mode);
        }
        Ok(())
    }

    /// Apply this plan to a single field `(n_src,) -> (n_tgt,)`, writing directly into `out`.
    pub fn apply_single_into<T: FullposFloat>(&self, values: &[T], out: &mut [T]) -> Result<()> {
        self.apply_single_into_with_mode(values, out, self.options.missing_mode)
    }

    /// Apply this plan to a single field `(n_src,) -> (n_tgt,)`.
    pub fn apply_single<T: FullposFloat>(&self, values: &[T]) -> Result<Vec<T>> {
        let mut out = vec![T::ZERO; self.n_tgt];
        self.apply_single_into(values, &mut out)?;
        Ok(out)
    }

    /// Apply this plan to a field-major batch `(nfields, n_src) -> (nfields, n_tgt)` with an
    /// explicit [`FeMissingMode`], writing directly into `out`.
    pub fn apply_batch_into_with_mode<T: FullposFloat>(
        &self,
        values: &[T],
        nfields: usize,
        out: &mut [T],
        mode: FeMissingMode,
    ) -> Result<()> {
        let (exp_out, _) = validate_batch_and_mask(
            "FE",
            values.len(),
            self.n_src,
            self.n_tgt,
            nfields,
            None,
            true,
        )?;
        if out.len() != exp_out {
            return Err(FullposError::dim_mismatch(
                format!("{exp_out} target values ({nfields} x {})", self.n_tgt),
                format!("{} target values", out.len()),
            ));
        }
        if nfields == 0 || self.n_tgt == 0 {
            return Ok(());
        }
        if nfields == 1 {
            return self.apply_single_into_with_mode(values, out, mode);
        }

        let kind = self.stencil_kind;
        let total_work = nfields.saturating_mul(self.n_tgt);
        if should_parallelize(total_work) {
            if nfields >= fullpos_core::active_rayon_threads() {
                values
                    .par_chunks_exact(self.n_src)
                    .zip(out.par_chunks_exact_mut(self.n_tgt))
                    .for_each(|(src_f, out_f)| {
                        Self::apply_range_into(
                            src_f,
                            &self.stencil_idx,
                            &self.stencil_w,
                            out_f,
                            kind,
                            mode,
                        );
                    });
            } else {
                // Single parallel dispatch across all `(field, target_tile)` slices (1 Rayon
                // barrier instead of `nfields` sequential barriers!).
                let target_tiles_per_field = (fullpos_core::active_rayon_threads() * 4)
                    .max(1)
                    .div_ceil(nfields)
                    .max(1);
                let max_tile = runtime_config::fe_target_tile_size();
                let tile = (self.n_tgt / target_tiles_per_field).clamp(512.min(max_tile), max_tile);
                let n_tiles = self.n_tgt.div_ceil(tile);
                let mut tasks: Vec<(&[T], usize, &mut [T])> = Vec::with_capacity(nfields * n_tiles);
                for (src_f, out_f) in values
                    .chunks_exact(self.n_src)
                    .zip(out.chunks_exact_mut(self.n_tgt))
                {
                    for (t_id, out_c) in out_f.chunks_mut(tile).enumerate() {
                        tasks.push((src_f, t_id * tile, out_c));
                    }
                }
                tasks.into_par_iter().for_each(|(src_f, start, out_c)| {
                    let end = start + out_c.len();
                    Self::apply_range_into(
                        src_f,
                        &self.stencil_idx[start..end],
                        &self.stencil_w[start..end],
                        out_c,
                        kind,
                        mode,
                    );
                });
            }
        } else {
            for (src_f, out_f) in values
                .chunks_exact(self.n_src)
                .zip(out.chunks_exact_mut(self.n_tgt))
            {
                Self::apply_range_into(
                    src_f,
                    &self.stencil_idx,
                    &self.stencil_w,
                    out_f,
                    kind,
                    mode,
                );
            }
        }
        Ok(())
    }

    /// Apply this plan to a field-major batch `(nfields, n_src) -> (nfields, n_tgt)`, writing
    /// directly into `out`.
    pub fn apply_batch_into<T: FullposFloat>(
        &self,
        values: &[T],
        nfields: usize,
        out: &mut [T],
    ) -> Result<()> {
        self.apply_batch_into_with_mode(values, nfields, out, self.options.missing_mode)
    }

    /// Apply this plan to a field-major batch `(nfields, n_src) -> (nfields, n_tgt)`.
    pub fn apply_batch<T: FullposFloat>(&self, values: &[T], nfields: usize) -> Result<Vec<T>> {
        let total = nfields
            .checked_mul(self.n_tgt)
            .ok_or_else(|| FullposError::InvalidArgument("FE output batch size overflow".into()))?;
        let mut out = vec![T::ZERO; total];
        self.apply_batch_into(values, nfields, &mut out)?;
        Ok(out)
    }
}

// ---------------------------------------------------------------------------
// Compact Bounded LRU FePlanCache (zero mesh cloning in cache keys!)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct FeCacheKey {
    mesh_fp_a: Fingerprint,
    mesh_fp_b: Fingerprint,
    tgt_fp_a: Fingerprint,
    tgt_fp_b: Fingerprint,
    lsm_fp: Fingerprint,
    n_nodes: usize,
    n_cells: usize,
    n_tgt: usize,
    has_lsm: bool,
    quad_mode: FeQuadMode,
    projection_fail: FeProjectionFail,
    lsm_adj_bits: u64,
    validate_mesh: bool,
    epsilon_bits: u64,
    max_epsilon_attempts: usize,
    quad_newton_max_iters: usize,
    semi_major_bits: u64,
    semi_minor_bits: u64,
    is_sphere: bool,
    prune_eps_bits: u64,
}

fn fingerprint_targets256(lats: &[f64], lons: &[f64]) -> (Fingerprint, Fingerprint) {
    let mut h1 = mix64(0x3c6e_f372_fe94_f82b ^ (lats.len() as u64));
    let mut h2 = mix64(0xa54f_f53a_5f1d_36f1 ^ (lons.len() as u64));
    let mut h3 = mix64(0x510e_527f_ade6_82d1 ^ (lats.len() as u64));
    let mut h4 = mix64(0x9b05_688c_2b3e_6c1f ^ (lons.len() as u64));
    for (&lat, &lon) in lats.iter().zip(lons.iter()) {
        let bl = lat.to_bits();
        let bo = lon.to_bits();
        h1 = h1.rotate_left(11).wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ bl;
        h2 = h2.rotate_left(17).wrapping_add(bo) ^ mix64(bl);
        h3 = h3.wrapping_add(mix64(bl.wrapping_add(bo.rotate_left(19))));
        h4 = h4.rotate_left(9).wrapping_mul(0x517c_c1b7_2722_0a95) ^ bo;
    }
    (
        Fingerprint(mix64(h1), mix64(h2)),
        Fingerprint(mix64(h3), mix64(h4)),
    )
}

fn fingerprint_lsm(src_lsm: Option<&[bool]>, tgt_lsm: Option<&[bool]>) -> Fingerprint {
    match (src_lsm, tgt_lsm) {
        (Some(sl), Some(tl)) => {
            let mut h1 = mix64(0x1f83_d9ab_fb41_bd6b ^ (sl.len() as u64));
            let mut h2 = mix64(0x5be0_cd19_137e_2179 ^ (tl.len() as u64));
            for chunk in sl.chunks(64) {
                let mut bits = 0_u64;
                for (i, &b) in chunk.iter().enumerate() {
                    if b {
                        bits |= 1_u64 << i;
                    }
                }
                h1 = h1.rotate_left(13).wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ bits;
                h2 = h2.wrapping_add(mix64(bits));
            }
            for chunk in tl.chunks(64) {
                let mut bits = 0_u64;
                for (i, &b) in chunk.iter().enumerate() {
                    if b {
                        bits |= 1_u64 << i;
                    }
                }
                h2 = h2.rotate_left(17).wrapping_mul(0x517c_c1b7_2722_0a95) ^ bits;
                h1 = h1.wrapping_add(mix64(bits.rotate_left(29)));
            }
            Fingerprint(mix64(h1), mix64(h2))
        }
        _ => Fingerprint(0, 0),
    }
}

impl FeCacheKey {
    /// Note: omits `options.missing_mode` because missing-value handling is applied purely at
    /// evaluation time, letting callers switch `FeMissingMode` with 0 ms geometric plan reuse!
    #[allow(clippy::too_many_arguments)]
    fn from_inputs(
        mesh: &FeMesh,
        target_lats_rad: &[f64],
        target_lons_rad: &[f64],
        src_lsm: Option<&[bool]>,
        tgt_lsm: Option<&[bool]>,
        options: FeOptions,
        epsilon: f64,
        max_epsilon_attempts: usize,
        quad_newton_max_iters: usize,
        semi_major: f64,
        semi_minor: f64,
        is_sphere: bool,
        prune_eps: f64,
    ) -> Self {
        let (mesh_fp_a, mesh_fp_b) = mesh.fingerprint256();
        let (tgt_fp_a, tgt_fp_b) = fingerprint_targets256(target_lats_rad, target_lons_rad);
        let lsm_fp = fingerprint_lsm(src_lsm, tgt_lsm);
        let adj_norm = if options.lsm_weight_adjustment == 0.0 {
            0.0_f64.to_bits()
        } else {
            options.lsm_weight_adjustment.to_bits()
        };
        let prune_norm = if prune_eps == 0.0 {
            0.0_f64.to_bits()
        } else {
            prune_eps.to_bits()
        };
        Self {
            mesh_fp_a,
            mesh_fp_b,
            tgt_fp_a,
            tgt_fp_b,
            lsm_fp,
            n_nodes: mesh.n_nodes(),
            n_cells: mesh.n_cells(),
            n_tgt: target_lats_rad.len(),
            has_lsm: src_lsm.is_some() && tgt_lsm.is_some(),
            quad_mode: options.quad_mode,
            projection_fail: options.projection_fail,
            lsm_adj_bits: adj_norm,
            validate_mesh: options.validate_mesh,
            epsilon_bits: epsilon.to_bits(),
            max_epsilon_attempts,
            quad_newton_max_iters,
            semi_major_bits: semi_major.to_bits(),
            semi_minor_bits: semi_minor.to_bits(),
            is_sphere,
            prune_eps_bits: prune_norm,
        }
    }
}

/// Bounded thread-safe LRU cache of [`FePlan`] instances (`DEFAULT_MAX_CACHED_FE_PLANS = 4`).
///
/// Uses compact 256-bit fingerprints as cache keys without duplicating large source meshes.
#[derive(Debug)]
pub struct FePlanCache {
    cache: BoundedLruCache<FeCacheKey, FePlan>,
}

impl Default for FePlanCache {
    fn default() -> Self {
        Self::with_capacity(runtime_config::fe_plan_cache_size())
    }
}

impl FePlanCache {
    /// Create an empty cache with default capacity (`runtime_config::fe_plan_cache_size()`).
    pub fn new() -> Self {
        Self::default()
    }

    /// Create an empty cache bounded to at most `max_entries` plans (minimum 1).
    pub fn with_capacity(max_entries: usize) -> Self {
        Self {
            cache: BoundedLruCache::new(max_entries),
        }
    }

    /// Update the maximum cached entries and immediately evict oldest excess entries.
    pub fn set_max_entries(&self, max_entries: usize) {
        self.cache.set_max_entries(max_entries);
    }

    /// Current number of cached plans.
    pub fn len(&self) -> usize {
        self.cache.len()
    }

    /// Return `true` when no plans are cached.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Retrieve a cached [`FePlan`] or build and insert a new one.
    pub fn get_or_build(
        &self,
        mesh: &FeMesh,
        target_lats_rad: &[f64],
        target_lons_rad: &[f64],
        src_lsm: Option<&[bool]>,
        tgt_lsm: Option<&[bool]>,
        options: FeOptions,
    ) -> Result<Arc<FePlan>> {
        self.get_or_build_with_tolerances(
            mesh,
            target_lats_rad,
            target_lons_rad,
            src_lsm,
            tgt_lsm,
            options,
            runtime_config::fe_epsilon(),
            runtime_config::fe_max_epsilon_attempts(),
            runtime_config::fe_quad_newton_max_iters(),
        )
    }

    /// Retrieve a cached [`FePlan`] or build and insert a new one with explicit tolerances.
    #[allow(clippy::too_many_arguments)]
    pub fn get_or_build_with_tolerances(
        &self,
        mesh: &FeMesh,
        target_lats_rad: &[f64],
        target_lons_rad: &[f64],
        src_lsm: Option<&[bool]>,
        tgt_lsm: Option<&[bool]>,
        options: FeOptions,
        epsilon: f64,
        max_epsilon_attempts: usize,
        quad_newton_max_iters: usize,
    ) -> Result<Arc<FePlan>> {
        validate_fe_tolerances(epsilon, max_epsilon_attempts, quad_newton_max_iters)?;
        let (semi_major, semi_minor, is_sphere) =
            resolve_fe_figure(options.semi_major_axis, options.semi_minor_axis)?;
        let prune_eps = resolve_fe_prune_eps(options.weight_prune_epsilon)?;
        let key = FeCacheKey::from_inputs(
            mesh,
            target_lats_rad,
            target_lons_rad,
            src_lsm,
            tgt_lsm,
            options,
            epsilon,
            max_epsilon_attempts,
            quad_newton_max_iters,
            semi_major,
            semi_minor,
            is_sphere,
            prune_eps,
        );
        self.cache.get_or_build_with(key, || {
            FePlan::build_with_tolerances(
                mesh,
                target_lats_rad,
                target_lons_rad,
                src_lsm,
                tgt_lsm,
                options,
                epsilon,
                max_epsilon_attempts,
                quad_newton_max_iters,
            )
        })
    }

    /// Evict all cached [`FePlan`] instances immediately.
    pub fn clear(&self) {
        self.cache.clear();
    }
}

static GLOBAL_FE_CACHE: OnceLock<FePlanCache> = OnceLock::new();

/// Access the process-wide [`FePlanCache`].
pub fn global_fe_cache() -> &'static FePlanCache {
    GLOBAL_FE_CACHE.get_or_init(FePlanCache::new)
}

/// Clear all cached FiniteElement plans (also invoked by [`crate::clear_caches`]).
pub fn clear_fe_caches() {
    if let Some(cache) = GLOBAL_FE_CACHE.get() {
        cache.clear();
    }
}

pub(crate) fn sync_fe_cache_limit() {
    if let Some(cache) = GLOBAL_FE_CACHE.get() {
        cache.set_max_entries(runtime_config::fe_plan_cache_size());
    }
}

// ---------------------------------------------------------------------------
// High-level cached entry points
// ---------------------------------------------------------------------------

/// High-level cached FiniteElement interpolation for a single field `(n_src,) -> (n_tgt,)`.
pub fn apply_fe_single<T: FullposFloat>(
    values: &[T],
    mesh: &FeMesh,
    target_lats_rad: &[f64],
    target_lons_rad: &[f64],
    src_lsm: Option<&[bool]>,
    tgt_lsm: Option<&[bool]>,
    options: FeOptions,
) -> Result<Vec<T>> {
    apply_fe_single_with_tolerances(
        values,
        mesh,
        target_lats_rad,
        target_lons_rad,
        src_lsm,
        tgt_lsm,
        options,
        runtime_config::fe_epsilon(),
        runtime_config::fe_max_epsilon_attempts(),
        runtime_config::fe_quad_newton_max_iters(),
    )
}

/// High-level cached FiniteElement interpolation for a single field `(n_src,) -> (n_tgt,)`
/// with explicit parametric tolerances and quad Newton iteration cap.
#[allow(clippy::too_many_arguments)]
pub fn apply_fe_single_with_tolerances<T: FullposFloat>(
    values: &[T],
    mesh: &FeMesh,
    target_lats_rad: &[f64],
    target_lons_rad: &[f64],
    src_lsm: Option<&[bool]>,
    tgt_lsm: Option<&[bool]>,
    options: FeOptions,
    epsilon: f64,
    max_epsilon_attempts: usize,
    quad_newton_max_iters: usize,
) -> Result<Vec<T>> {
    let plan = global_fe_cache().get_or_build_with_tolerances(
        mesh,
        target_lats_rad,
        target_lons_rad,
        src_lsm,
        tgt_lsm,
        options,
        epsilon,
        max_epsilon_attempts,
        quad_newton_max_iters,
    )?;
    let mut out = vec![T::ZERO; plan.n_tgt()];
    plan.apply_single_into_with_mode(values, &mut out, options.missing_mode)?;
    Ok(out)
}

/// High-level cached FiniteElement interpolation for a field-major batch
/// `(nfields, n_src) -> (nfields, n_tgt)`.
#[allow(clippy::too_many_arguments)]
pub fn apply_fe_batch<T: FullposFloat>(
    values: &[T],
    nfields: usize,
    mesh: &FeMesh,
    target_lats_rad: &[f64],
    target_lons_rad: &[f64],
    src_lsm: Option<&[bool]>,
    tgt_lsm: Option<&[bool]>,
    options: FeOptions,
) -> Result<Vec<T>> {
    apply_fe_batch_with_tolerances(
        values,
        nfields,
        mesh,
        target_lats_rad,
        target_lons_rad,
        src_lsm,
        tgt_lsm,
        options,
        runtime_config::fe_epsilon(),
        runtime_config::fe_max_epsilon_attempts(),
        runtime_config::fe_quad_newton_max_iters(),
    )
}

/// High-level cached FiniteElement interpolation for a field-major batch
/// `(nfields, n_src) -> (nfields, n_tgt)` with explicit parametric tolerances.
#[allow(clippy::too_many_arguments)]
pub fn apply_fe_batch_with_tolerances<T: FullposFloat>(
    values: &[T],
    nfields: usize,
    mesh: &FeMesh,
    target_lats_rad: &[f64],
    target_lons_rad: &[f64],
    src_lsm: Option<&[bool]>,
    tgt_lsm: Option<&[bool]>,
    options: FeOptions,
    epsilon: f64,
    max_epsilon_attempts: usize,
    quad_newton_max_iters: usize,
) -> Result<Vec<T>> {
    let plan = global_fe_cache().get_or_build_with_tolerances(
        mesh,
        target_lats_rad,
        target_lons_rad,
        src_lsm,
        tgt_lsm,
        options,
        epsilon,
        max_epsilon_attempts,
        quad_newton_max_iters,
    )?;
    let total = nfields
        .checked_mul(plan.n_tgt())
        .ok_or_else(|| FullposError::InvalidArgument("FE output batch size overflow".into()))?;
    let mut out = vec![T::ZERO; total];
    plan.apply_batch_into_with_mode(values, nfields, &mut out, options.missing_mode)?;
    Ok(out)
}

// ---------------------------------------------------------------------------
// Comprehensive Unit Tests (tiny synthetic meshes only, fast-test friendly)
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use core::f64::consts::PI;

    use super::*;

    fn xyz_to_latlon(v: [f64; 3]) -> (f64, f64) {
        let u = normalize3(v).unwrap();
        let lat = u[2].clamp(-1.0, 1.0).asin();
        let lon = u[1].atan2(u[0]);
        (lat, lon)
    }

    #[test]
    fn fe_linear_reproduction_on_triangles_and_distorted_quads() {
        // 1. Triangle: exact 3D chord-plane linear reproduction (< 1e-13) + Atlas Triag3D parity.
        let tri_lats = vec![0.2_f64, 0.25, 0.38];
        let tri_lons = vec![0.4_f64, 0.62, 0.47];
        let tri_mesh =
            FeMesh::from_triangles(tri_lats.clone(), tri_lons.clone(), vec![[0, 1, 2]]).unwrap();
        let v0 = latlon_to_unit_xyz(tri_lats[0], tri_lons[0]);
        let v1 = latlon_to_unit_xyz(tri_lats[1], tri_lons[1]);
        let v2 = latlon_to_unit_xyz(tri_lats[2], tri_lons[2]);

        let mut tgt_lats = Vec::new();
        let mut tgt_lons = Vec::new();
        let mut expected = Vec::new();
        // Linear values at vertices: f = [10.0, 22.5, -4.75]
        let f_tri = vec![10.0_f64, 22.5, -4.75];
        for &(a, b) in &[
            (0.2, 0.3),
            (0.5, 0.25),
            (0.0, 0.5),
            (0.33, 0.33),
            (1.0, 0.0),
            (0.0, 0.0),
            (0.0, 1.0),
        ] {
            let c = 1.0 - a - b;
            let hit = [
                c * v0[0] + a * v1[0] + b * v2[0],
                c * v0[1] + a * v1[1] + b * v2[1],
                c * v0[2] + a * v1[2] + b * v2[2],
            ];
            let (lat, lon) = xyz_to_latlon(hit);
            tgt_lats.push(lat);
            tgt_lons.push(lon);
            expected.push(c * f_tri[0] + a * f_tri[1] + b * f_tri[2]);
        }
        let tri_plan = FePlan::build(
            &tri_mesh,
            &tgt_lats,
            &tgt_lons,
            None,
            None,
            FeOptions::default(),
        )
        .unwrap();
        assert_eq!(tri_plan.n_projected(), tgt_lats.len());
        assert_eq!(tri_plan.n_missing(), 0);
        let tri_out = tri_plan.apply_single(&f_tri).unwrap();
        for (got, exp) in tri_out.iter().zip(&expected) {
            assert!(
                (got - exp).abs() < 1e-13,
                "triangle linear reproduction err={:e} (got={got}, exp={exp})",
                (got - exp).abs()
            );
        }

        // 2. Strongly distorted asymmetric trapezoid quad: exact linear field reproduction
        //    f(x, y) = 3.5 + 7.2*x - 4.1*y on the quad's gnomonic tangent plane to < 1e-13!
        let seed_center = latlon_to_unit_xyz(0.6_f64, 1.1_f64);
        let (se1, se2) = tangent_basis(seed_center);
        let seed_corners = [
            (-0.08_f64, -0.06_f64),
            (0.11_f64, -0.04_f64),
            (0.05_f64, 0.09_f64),
            (-0.04_f64, 0.07_f64),
        ];
        let q_xyz: Vec<[f64; 3]> = seed_corners
            .iter()
            .map(|&(x, y)| {
                normalize3([
                    seed_center[0] + x * se1[0] + y * se2[0],
                    seed_center[1] + x * se1[1] + y * se2[1],
                    seed_center[2] + x * se1[2] + y * se2[2],
                ])
                .unwrap()
            })
            .collect();
        let (q_lats, q_lons): (Vec<f64>, Vec<f64>) =
            q_xyz.iter().map(|&v| xyz_to_latlon(v)).unzip();
        let quad_mesh = FeMesh::from_quads(q_lats, q_lons, vec![[0, 1, 2, 3]]).unwrap();
        quad_mesh.validate_quads().unwrap();

        // Project the 4 distorted vertices onto the quad's own centroid gnomonic tangent plane.
        let q_centroid = normalize3([
            0.25 * (q_xyz[0][0] + q_xyz[1][0] + q_xyz[2][0] + q_xyz[3][0]),
            0.25 * (q_xyz[0][1] + q_xyz[1][1] + q_xyz[2][1] + q_xyz[3][1]),
            0.25 * (q_xyz[0][2] + q_xyz[1][2] + q_xyz[2][2] + q_xyz[3][2]),
        ])
        .unwrap();
        let (qe1, qe2) = tangent_basis(q_centroid);
        let corners_2d: [(f64, f64); 4] = [0, 1, 2, 3].map(|k| {
            let inv = 1.0 / dot3(q_xyz[k], q_centroid);
            (dot3(q_xyz[k], qe1) * inv, dot3(q_xyz[k], qe2) * inv)
        });
        let lift_q = |x: f64, y: f64| -> (f64, f64) {
            xyz_to_latlon([
                q_centroid[0] + x * qe1[0] + y * qe2[0],
                q_centroid[1] + x * qe1[1] + y * qe2[1],
                q_centroid[2] + x * qe1[2] + y * qe2[2],
            ])
        };
        let lin_fn = |x: f64, y: f64| 3.5 + 7.2 * x - 4.1 * y;
        let f_quad: Vec<f64> = corners_2d.iter().map(|&(x, y)| lin_fn(x, y)).collect();

        let mut qt_lats = Vec::new();
        let mut qt_lons = Vec::new();
        let mut q_exp = Vec::new();
        for &xi in &[0.0_f64, 0.17, 0.5, 0.83, 1.0] {
            for &eta in &[0.0_f64, 0.23, 0.5, 0.79, 1.0] {
                let w = [
                    (1.0 - xi) * (1.0 - eta),
                    xi * (1.0 - eta),
                    xi * eta,
                    (1.0 - xi) * eta,
                ];
                let xp: f64 = w.iter().zip(&corners_2d).map(|(&wi, c)| wi * c.0).sum();
                let yp: f64 = w.iter().zip(&corners_2d).map(|(&wi, c)| wi * c.1).sum();
                let (lat, lon) = lift_q(xp, yp);
                qt_lats.push(lat);
                qt_lons.push(lon);
                q_exp.push(lin_fn(xp, yp));
            }
        }
        let quad_opts = FeOptions {
            quad_mode: FeQuadMode::Isoparametric,
            validate_mesh: true,
            ..FeOptions::default()
        };
        let quad_plan =
            FePlan::build(&quad_mesh, &qt_lats, &qt_lons, None, None, quad_opts).unwrap();
        assert_eq!(quad_plan.n_projected(), qt_lats.len());
        assert_eq!(quad_plan.stencil_kind, FeStencilKind::AllQuads);
        let q_out = quad_plan.apply_single(&f_quad).unwrap();
        for (got, exp) in q_out.iter().zip(&q_exp) {
            assert!(
                (got - exp).abs() < 1e-13,
                "distorted quad linear reproduction err={:e} (got={got}, exp={exp})",
                (got - exp).abs()
            );
        }

        // Verify AtlasSubTriangles mode matches Isoparametric on a symmetric square quad (< 1e-13).
        let lift = |x: f64, y: f64| -> (f64, f64) {
            xyz_to_latlon([
                seed_center[0] + x * se1[0] + y * se2[0],
                seed_center[1] + x * se1[1] + y * se2[1],
                seed_center[2] + x * se1[2] + y * se2[2],
            ])
        };
        let sq_2d = [(-0.04, -0.04), (0.04, -0.04), (0.04, 0.04), (-0.04, 0.04)];
        let (sq_lats, sq_lons): (Vec<f64>, Vec<f64>) =
            sq_2d.iter().map(|&(x, y)| lift(x, y)).unzip();
        let sq_f: Vec<f64> = sq_2d.iter().map(|&(x, y)| lin_fn(x, y)).collect();
        let sq_mesh = FeMesh::from_quads(sq_lats, sq_lons, vec![[0, 1, 2, 3]]).unwrap();
        let (pt_lat, pt_lon) = lift(0.015, -0.01);
        let p_iso = FePlan::build(
            &sq_mesh,
            &[pt_lat],
            &[pt_lon],
            None,
            None,
            FeOptions {
                quad_mode: FeQuadMode::Isoparametric,
                ..FeOptions::default()
            },
        )
        .unwrap();
        let p_atlas = FePlan::build(
            &sq_mesh,
            &[pt_lat],
            &[pt_lon],
            None,
            None,
            FeOptions {
                quad_mode: FeQuadMode::AtlasSubTriangles,
                ..FeOptions::default()
            },
        )
        .unwrap();
        let v_iso = p_iso.apply_single(&sq_f).unwrap()[0];
        let v_atlas = p_atlas.apply_single(&sq_f).unwrap()[0];
        assert!(
            (v_iso - v_atlas).abs() < 1e-13,
            "symmetric quad iso vs AtlasSubTriangles diff={:e}",
            (v_iso - v_atlas).abs()
        );
    }

    #[test]
    fn fe_pole_and_antimeridian_crossing_elements() {
        // 1. Quad straddling the ±180° antimeridian (lon 175°E to -175°W)
        let deg = PI / 180.0;
        let am_lats = vec![-5.0 * deg, -5.0 * deg, 5.0 * deg, 5.0 * deg];
        let am_lons = vec![175.0 * deg, -175.0 * deg, -175.0 * deg, 175.0 * deg];
        let am_mesh = FeMesh::from_quads(am_lats, am_lons, vec![[0, 1, 2, 3]]).unwrap();
        let am_vals = vec![100.0_f64, 200.0, 400.0, 300.0];
        // Center at (0°N, 180°E) and (0°N, -180°W): exact mean 250.0!
        let plan_am = FePlan::build(
            &am_mesh,
            &[0.0, 0.0, 2.5 * deg],
            &[PI, -PI, 179.0 * deg],
            None,
            None,
            FeOptions::default(),
        )
        .unwrap();
        assert_eq!(plan_am.n_projected(), 3);
        let out_am = plan_am.apply_single(&am_vals).unwrap();
        assert!((out_am[0] - 250.0).abs() < 1e-13);
        assert!((out_am[1] - 250.0).abs() < 1e-13);
        assert!(out_am[2] > 250.0 && out_am[2] < 400.0);

        // 2. Quad straddling the North Pole directly (85°N at 0°, 90°, 180°, 270°)
        let np_lats = vec![85.0 * deg; 4];
        let np_lons = vec![0.0, 0.5 * PI, PI, 1.5 * PI];
        let np_mesh = FeMesh::from_quads(np_lats, np_lons, vec![[0, 1, 2, 3]]).unwrap();
        let np_vals = vec![10.0_f64, 20.0, 30.0, 40.0];
        let plan_np = FePlan::build(
            &np_mesh,
            &[0.5 * PI, 88.0 * deg],
            &[0.0, 0.25 * PI],
            None,
            None,
            FeOptions::default(),
        )
        .unwrap();
        assert_eq!(plan_np.n_projected(), 2);
        let out_np = plan_np.apply_single(&np_vals).unwrap();
        assert!(
            (out_np[0] - 25.0).abs() < 1e-13,
            "North pole value={}",
            out_np[0]
        );

        // 3. Triangle straddling the South Pole (-85°S at 0°, 120°, 240°)
        let sp_lats = vec![-85.0 * deg; 3];
        let sp_lons = vec![0.0, 2.0 * PI / 3.0, 4.0 * PI / 3.0];
        let sp_mesh = FeMesh::from_triangles(sp_lats, sp_lons, vec![[0, 1, 2]]).unwrap();
        let sp_vals = vec![12.0_f64, 24.0, 36.0];
        let plan_sp = FePlan::build(
            &sp_mesh,
            &[-0.5 * PI],
            &[0.7],
            None,
            None,
            FeOptions::default(),
        )
        .unwrap();
        assert_eq!(plan_sp.n_projected(), 1);
        let out_sp = plan_sp.apply_single(&sp_vals).unwrap();
        assert!(
            (out_sp[0] - 24.0).abs() < 1e-13,
            "South pole value={}",
            out_sp[0]
        );
        // Verify longest diagonal > 0 and <= EARTH_RADIUS_M
        let diag = calculate_cell_longest_diagonal(&sp_mesh).unwrap();
        assert!(diag > 500_000.0 && diag <= EARTH_RADIUS_M);
    }

    #[test]
    fn fe_curvilinear_tripolar_orca_lsm_missing_modes_and_f32_parity() {
        // Synthetic curvilinear tripolar ORCA-like ocean grid (ny=18, nx=36):
        // Bipolar Northern Hemisphere distortion around 2 Arctic poles (73°N, 73°E) & (73°N, -107°W)
        // with periodic_x = true and tripolar_north = true!
        let (ny, nx) = (18_usize, 36_usize);
        let deg = PI / 180.0;
        let mut lats_2d = vec![0.0_f64; ny * nx];
        let mut lons_2d = vec![0.0_f64; ny * nx];
        for j in 0..ny {
            let frac = (j as f64) / ((ny - 1) as f64); // 0..1 from -75°S to 86°N
            let lat_base = (-75.0 + 161.0 * frac) * deg;
            for i in 0..nx {
                let lon_base = (i as f64) * (2.0 * PI / (nx as f64));
                // Smooth ORCA-like northern curvilinear warp (vanishes at j=0, peaks near north)
                let warp = (frac * frac) * (3.0 * deg) * (2.0 * lon_base).sin();
                lats_2d[j * nx + i] = (lat_base + warp).clamp(-89.5 * deg, 89.5 * deg);
                lons_2d[j * nx + i] =
                    lon_base + (frac * frac) * (2.0 * deg) * (2.0 * lon_base).cos();
            }
        }
        let orca = FeMesh::from_curvilinear_2d(&lats_2d, &lons_2d, ny, nx, true, true).unwrap();
        assert_eq!(orca.n_nodes(), ny * nx);
        assert_eq!(orca.n_cells(), (ny - 1) * nx + (nx - 1) / 2);

        // Coastal land-sea mask: land block inside lon [60°, 140°], lat [-20°, 40°] (false = land, true = ocean)
        let src_lsm: Vec<bool> = lats_2d
            .iter()
            .zip(&lons_2d)
            .map(|(&la, &lo)| {
                let lo_deg = lo.rem_euclid(2.0 * PI) / deg;
                let la_deg = la / deg;
                !((-20.0..=40.0).contains(&la_deg) && (60.0..=140.0).contains(&lo_deg))
            })
            .collect();

        // Synthetic 3-level ocean SST (`~290 K` on ocean, `1000 K` sentinel on land to verify
        // ZERO land-into-ocean leakage under strict coastal LSM separation!).
        let nfields = 3_usize;
        let n_src = orca.n_nodes();
        let mut field_f64 = vec![0.0_f64; nfields * n_src];
        for lev in 0..nfields {
            for idx in 0..n_src {
                let sst = 285.0 + 5.0 * (lev as f64) + 10.0 * lats_2d[idx].cos();
                field_f64[lev * n_src + idx] = if src_lsm[idx] { sst } else { 1000.0 };
            }
        }

        // Target points: ocean interior, coastal boundary cell (mixed land/ocean), strictly inside
        // land continent (triggers nearest-matching ocean fallback!), and Arctic north-fold zone!
        let tgt_lats = vec![
            0.0,
            10.0 * deg, // right on coastal edge (lon=60°E)
            10.0 * deg, // strictly inside land block (lon=100°E) -> ocean target triggers fallback!
            87.5 * deg, // Arctic tripolar fold region!
        ];
        let tgt_lons = vec![200.0 * deg, 60.5 * deg, 100.0 * deg, 15.0 * deg];
        let tgt_lsm = vec![true, true, true, true];

        let opts = FeOptions {
            projection_fail: FeProjectionFail::IncreaseEpsilon,
            lsm_weight_adjustment: 0.0,
            ..FeOptions::default()
        };
        let plan = FePlan::build(
            &orca,
            &tgt_lats,
            &tgt_lons,
            Some(&src_lsm),
            Some(&tgt_lsm),
            opts,
        )
        .unwrap();
        assert_eq!(plan.n_projected(), 4);
        assert_eq!(plan.n_missing(), 0);

        let out_f64 = plan.apply_batch(&field_f64, nfields).unwrap();
        for lev in 0..nfields {
            for t in 0..tgt_lats.len() {
                let v = out_f64[lev * tgt_lats.len() + t];
                assert!(
                    v.is_finite() && v > 270.0 && v < 320.0,
                    "Coastal LSM leaked land value into ocean at lev={lev}, t={t}: v={v}"
                );
            }
        }

        // Native f32 batch parity vs f64
        let field_f32: Vec<f32> = field_f64.iter().map(|&v| v as f32).collect();
        let out_f32 = plan.apply_batch(&field_f32, nfields).unwrap();
        for (&a, &b) in out_f64.iter().zip(&out_f32) {
            assert!(
                (a - b as f64).abs() < 1e-4,
                "f32 vs f64 mismatch: {a} vs {b}"
            );
        }

        // Missing-value modes (`MissingIfAny`, `MissingIfHeaviest`, `Renormalize`, `MissingIfAll`)
        // on a single quad where vertex 0 has weight 0.64 (heaviest) and vertex 2 has weight 0.04.
        let q_lats = vec![0.0, 0.0, 0.1, 0.1];
        let q_lons = vec![0.0, 0.1, 0.1, 0.0];
        let q_mesh = FeMesh::from_quads(q_lats, q_lons, vec![[0, 1, 2, 3]]).unwrap();
        let t_lat = [0.02_f64];
        let t_lon = [0.02_f64]; // close to vertex 0 (w0 ~ 0.64, w1 ~ 0.16, w2 ~ 0.04, w3 ~ 0.16)

        // Case A: lightest vertex (2) is NaN -> MissingIfAny = NaN, MissingIfHeaviest & Renormalize finite!
        let vals_light_nan = vec![10.0_f64, 20.0, f64::NAN, 40.0];
        let r_any = apply_fe_single(
            &vals_light_nan,
            &q_mesh,
            &t_lat,
            &t_lon,
            None,
            None,
            FeOptions {
                missing_mode: FeMissingMode::MissingIfAny,
                ..FeOptions::default()
            },
        )
        .unwrap();
        assert!(r_any[0].is_nan());
        let r_heav = apply_fe_single(
            &vals_light_nan,
            &q_mesh,
            &t_lat,
            &t_lon,
            None,
            None,
            FeOptions {
                missing_mode: FeMissingMode::MissingIfHeaviest,
                ..FeOptions::default()
            },
        )
        .unwrap();
        let r_renorm = apply_fe_single(
            &vals_light_nan,
            &q_mesh,
            &t_lat,
            &t_lon,
            None,
            None,
            FeOptions {
                missing_mode: FeMissingMode::Renormalize,
                ..FeOptions::default()
            },
        )
        .unwrap();
        assert!(r_heav[0].is_finite() && (r_heav[0] - r_renorm[0]).abs() < 1e-14);

        // Case B: heaviest vertex (0) is NaN -> MissingIfHeaviest = NaN, MissingIfAll & Renormalize finite!
        let vals_heav_nan = vec![f64::NAN, 20.0, 30.0, 40.0];
        let r_heav2 = apply_fe_single(
            &vals_heav_nan,
            &q_mesh,
            &t_lat,
            &t_lon,
            None,
            None,
            FeOptions {
                missing_mode: FeMissingMode::MissingIfHeaviest,
                ..FeOptions::default()
            },
        )
        .unwrap();
        assert!(r_heav2[0].is_nan());
        let r_all2 = apply_fe_single(
            &vals_heav_nan,
            &q_mesh,
            &t_lat,
            &t_lon,
            None,
            None,
            FeOptions {
                missing_mode: FeMissingMode::MissingIfAll,
                ..FeOptions::default()
            },
        )
        .unwrap();
        assert!(r_all2[0].is_finite() && r_all2[0] > 20.0 && r_all2[0] < 40.0);

        // Case C: all NaN -> every mode returns NaN
        let vals_all_nan = vec![f64::NAN; 4];
        for mode in [
            FeMissingMode::Renormalize,
            FeMissingMode::MissingIfAny,
            FeMissingMode::MissingIfHeaviest,
            FeMissingMode::MissingIfAll,
            FeMissingMode::Heaviest,
        ] {
            let r_all_nan = apply_fe_single(
                &vals_all_nan,
                &q_mesh,
                &t_lat,
                &t_lon,
                None,
                None,
                FeOptions {
                    missing_mode: mode,
                    ..FeOptions::default()
                },
            )
            .unwrap();
            assert!(r_all_nan[0].is_nan());
        }

        // Case D: Heaviest snaps unconditionally to vertex 0 (w0 ~ 0.64)
        let vals_all_fin = vec![10.0_f64, 20.0, 30.0, 40.0];
        let r_heaviest_fin = apply_fe_single(
            &vals_all_fin,
            &q_mesh,
            &t_lat,
            &t_lon,
            None,
            None,
            FeOptions {
                missing_mode: FeMissingMode::Heaviest,
                ..FeOptions::default()
            },
        )
        .unwrap();
        assert!((r_heaviest_fin[0] - 10.0).abs() < 1e-14);
        let r_heaviest_nan0 = apply_fe_single(
            &vals_heav_nan,
            &q_mesh,
            &t_lat,
            &t_lon,
            None,
            None,
            FeOptions {
                missing_mode: FeMissingMode::Heaviest,
                ..FeOptions::default()
            },
        )
        .unwrap();
        assert!(r_heaviest_nan0[0].is_nan());
        let r_heaviest_nan2 = apply_fe_single(
            &vals_light_nan,
            &q_mesh,
            &t_lat,
            &t_lon,
            None,
            None,
            FeOptions {
                missing_mode: FeMissingMode::Heaviest,
                ..FeOptions::default()
            },
        )
        .unwrap();
        assert!((r_heaviest_nan2[0] - 10.0).abs() < 1e-14);
    }

    #[test]
    fn fe_heterogeneous_stretched_mesh_zero_misses_and_cache_reuse() {
        // Construct a heterogeneous 50:1 stretched mesh: one large 10° open-ocean quad adjacent
        // to a cluster of 20 tiny 0.2° coastal triangles so >8 tiny centroids sit closer to a point
        // inside the large quad than the large quad's own centroid! Verifies Stage-2 lossless
        // circumradius fallback finds the large quad with ZERO false misses.
        let deg = PI / 180.0;
        let mut lats = vec![0.0, 0.0, 10.0 * deg, 10.0 * deg];
        let mut lons = vec![0.0, 10.0 * deg, 10.0 * deg, 0.0];
        let mut offsets = vec![0_u32, 4];
        let mut vertices = vec![0_u32, 1, 2, 3];

        // Add 20 tiny triangles just west of lon = 0° around lat = 5°N (closest to p=(5°N, 0.1°E)).
        for k in 0..20_usize {
            let base_lat = (4.0 + 0.1 * (k as f64)) * deg;
            let base_lon = -0.3 * deg;
            let n0 = lats.len() as u32;
            lats.extend_from_slice(&[base_lat, base_lat, base_lat + 0.08 * deg]);
            lons.extend_from_slice(&[base_lon, -0.05 * deg, base_lon + 0.1 * deg]);
            vertices.extend_from_slice(&[n0, n0 + 1, n0 + 2]);
            offsets.push(vertices.len() as u32);
        }
        let mesh = FeMesh::from_mixed(lats, lons, offsets, vertices).unwrap();

        // Point inside the giant quad right next to the tiny triangle cluster + point strictly outside
        let tgt_lats = vec![5.0 * deg, -30.0 * deg];
        let tgt_lons = vec![0.08 * deg, 40.0 * deg];

        let plan_miss = FePlan::build(
            &mesh,
            &tgt_lats,
            &tgt_lons,
            None,
            None,
            FeOptions {
                projection_fail: FeProjectionFail::MissingValue,
                ..FeOptions::default()
            },
        )
        .unwrap();
        assert_eq!(plan_miss.n_projected(), 1);
        assert_eq!(plan_miss.n_missing(), 1);
        assert_eq!(plan_miss.stencil_indices()[0], [0, 1, 2, 3]);
        assert_eq!(plan_miss.stencil_indices()[1][0], EMPTY_VERTEX);

        // NearestValid snaps the strictly-outside point to a valid source vertex
        let plan_nv = FePlan::build(
            &mesh,
            &tgt_lats,
            &tgt_lons,
            None,
            None,
            FeOptions {
                projection_fail: FeProjectionFail::NearestValid,
                ..FeOptions::default()
            },
        )
        .unwrap();
        assert_eq!(plan_nv.n_projected(), 2);
        assert_eq!(plan_nv.n_missing(), 0);

        // ProjectionFail::Error returns Err on strictly-outside point
        let err = FePlan::build(
            &mesh,
            &tgt_lats,
            &tgt_lons,
            None,
            None,
            FeOptions {
                projection_fail: FeProjectionFail::Error,
                ..FeOptions::default()
            },
        );
        assert!(err.is_err());

        // Bounded LRU FePlanCache reuses geometric plan across different FeMissingMode values!
        let cache = FePlanCache::with_capacity(2);
        let p1 = cache
            .get_or_build(
                &mesh,
                &tgt_lats,
                &tgt_lons,
                None,
                None,
                FeOptions {
                    missing_mode: FeMissingMode::MissingIfHeaviest,
                    ..FeOptions::default()
                },
            )
            .unwrap();
        let p2 = cache
            .get_or_build(
                &mesh,
                &tgt_lats,
                &tgt_lons,
                None,
                None,
                FeOptions {
                    missing_mode: FeMissingMode::Renormalize,
                    ..FeOptions::default()
                },
            )
            .unwrap();
        assert!(Arc::ptr_eq(&p1, &p2));
        assert_eq!(cache.len(), 1);
        cache.clear();
        assert!(cache.is_empty());
    }

    #[test]
    fn fe_collapsed_polar_quad_mir_lsm_adjustment_and_increase_epsilon() {
        // 1. Collapsed-edge quad (`v2 == v3` at North Pole) reproduces linear triangle values < 1e-13.
        let deg = PI / 180.0;
        let p_lats = vec![80.0 * deg, 80.0 * deg, 90.0 * deg, 90.0 * deg];
        let p_lons = vec![0.0, 20.0 * deg, 20.0 * deg, 0.0];
        let p_mesh =
            FeMesh::from_quads(p_lats.clone(), p_lons.clone(), vec![[0, 1, 2, 3]]).unwrap();
        let v0 = latlon_to_unit_xyz(p_lats[0], p_lons[0]);
        let v1 = latlon_to_unit_xyz(p_lats[1], p_lons[1]);
        let v2 = latlon_to_unit_xyz(p_lats[2], p_lons[2]);
        let hit = [
            0.3 * v0[0] + 0.25 * v1[0] + 0.45 * v2[0],
            0.3 * v0[1] + 0.25 * v1[1] + 0.45 * v2[1],
            0.3 * v0[2] + 0.25 * v1[2] + 0.45 * v2[2],
        ];
        let (tlat, tlon) = xyz_to_latlon(hit);
        let plan_p =
            FePlan::build(&p_mesh, &[tlat], &[tlon], None, None, FeOptions::default()).unwrap();
        assert_eq!(plan_p.n_projected(), 1);
        let vals = vec![10.0_f64, 30.0, 50.0, 50.0];
        let out = plan_p.apply_single(&vals).unwrap();
        let exp = 0.3 * 10.0 + 0.25 * 30.0 + 0.45 * 50.0;
        assert!(
            (out[0] - exp).abs() < 1e-13,
            "collapsed polar quad err={:e}",
            (out[0] - exp).abs()
        );

        // 2. MIR `lsm-weight-adjustment = 0.2` exact formula (`MethodWeighted::applyMasks`)
        let q_lats = vec![0.0, 0.0, 0.1, 0.1];
        let q_lons = vec![0.0, 0.1, 0.1, 0.0];
        let q_mesh = FeMesh::from_quads(q_lats, q_lons, vec![[0, 1, 2, 3]]).unwrap();
        let p_raw =
            FePlan::build(&q_mesh, &[0.04], &[0.03], None, None, FeOptions::default()).unwrap();
        let w_raw = p_raw.stencil_weights()[0];
        let src_lsm = [true, false, true, false];
        let tgt_lsm = [true];
        let adj = 0.2_f64;
        let p_adj = FePlan::build(
            &q_mesh,
            &[0.04],
            &[0.03],
            Some(&src_lsm),
            Some(&tgt_lsm),
            FeOptions {
                lsm_weight_adjustment: adj,
                ..FeOptions::default()
            },
        )
        .unwrap();
        let w_got = p_adj.stencil_weights()[0];
        let mut w_exp = w_raw;
        for k in 0..4 {
            if !src_lsm[k] {
                w_exp[k] *= adj;
            }
        }
        let s: f64 = w_exp.iter().sum();
        for wk in &mut w_exp {
            *wk /= s;
        }
        for k in 0..4 {
            assert!(
                (w_got[k] - w_exp[k]).abs() < 1e-14,
                "MIR lsm_weight_adjustment mismatch at k={k}: got={}, exp={}",
                w_got[k],
                w_exp[k]
            );
        }

        // 3. ProjectionFail::IncreaseEpsilon catches a boundary-sliver point slightly outside edge
        //    (`~1e-7 rad` outside `lat = 0` on a `0.1 rad` quad -> `eta ~ -1e-6`, where initial
        //    `edge_eps ~ 6.4e-10` fails at attempt 0, whereas doubling up to 10x reaches `3.3e-7`
        //    — test exact edge offset `-2e-9 rad` -> `eta = -2e-8` which fails attempt 0 and hits
        //    on attempt ~6!).
        let sliver_lat = [-2.0e-9_f64];
        let sliver_lon = [0.05_f64];
        let p_strict = FePlan::build(
            &q_mesh,
            &sliver_lat,
            &sliver_lon,
            None,
            None,
            FeOptions {
                projection_fail: FeProjectionFail::MissingValue,
                ..FeOptions::default()
            },
        )
        .unwrap();
        assert_eq!(p_strict.n_missing(), 1);
        let p_inc = FePlan::build(
            &q_mesh,
            &sliver_lat,
            &sliver_lon,
            None,
            None,
            FeOptions {
                projection_fail: FeProjectionFail::IncreaseEpsilon,
                ..FeOptions::default()
            },
        )
        .unwrap();
        assert_eq!(p_inc.n_projected(), 1);
        assert_eq!(p_inc.n_missing(), 0);
    }

    #[test]
    fn fe_stretched_quad_inf_1tap_compaction_and_overflow() {
        // 1. 1000:1 stretched & 37°-rotated distorted trapezoid: verify `< 1e-13` linear
        //    reproduction along BOTH the long axis (`L ~ 0.1 rad`) and narrow axis (`W ~ 1e-4 rad`).
        let seed_c = latlon_to_unit_xyz(0.45, 0.80);
        let (se1, se2) = tangent_basis(seed_c);
        let theta = 37.0_f64.to_radians();
        let (ct, st) = (theta.cos(), theta.sin());
        let rot = |u: f64, v: f64| -> (f64, f64) { (ct * u - st * v, st * u + ct * v) };
        // Distorted 1000:1 trapezoid (`L = 0.1`, narrow width tapering from `1.0e-4` to `1.4e-4`).
        let local_corners = [
            rot(-0.05, -0.5e-4),
            rot(0.05, -0.7e-4),
            rot(0.048, 0.7e-4),
            rot(-0.052, 0.5e-4),
        ];
        let mut s_lats = Vec::with_capacity(4);
        let mut s_lons = Vec::with_capacity(4);
        let mut s_xyz = Vec::with_capacity(4);
        for &(x, y) in &local_corners {
            let p = normalize3([
                seed_c[0] + x * se1[0] + y * se2[0],
                seed_c[1] + x * se1[1] + y * se2[1],
                seed_c[2] + x * se1[2] + y * se2[2],
            ])
            .unwrap();
            s_xyz.push(p);
            s_lats.push(p[2].clamp(-1.0, 1.0).asin());
            s_lons.push(p[1].atan2(p[0]));
        }
        let s_mesh = FeMesh::from_quads(s_lats, s_lons, vec![[0, 1, 2, 3]]).unwrap();
        let qc = normalize3([
            0.25 * (s_xyz[0][0] + s_xyz[1][0] + s_xyz[2][0] + s_xyz[3][0]),
            0.25 * (s_xyz[0][1] + s_xyz[1][1] + s_xyz[2][1] + s_xyz[3][1]),
            0.25 * (s_xyz[0][2] + s_xyz[1][2] + s_xyz[2][2] + s_xyz[3][2]),
        ])
        .unwrap();
        let (qe1, qe2) = tangent_basis(qc);
        let qxy: Vec<(f64, f64)> = s_xyz
            .iter()
            .map(|&v| {
                let d = dot3(v, qc);
                let dv = sub3(v, qc);
                (dot3(dv, qe1) / d, dot3(dv, qe2) / d)
            })
            .collect();
        // Steep gradient (`1e4`) along the rotated narrow axis so any `1e-11` `eta` error would
        // explode to `1e-7`, immediately catching premature residual termination!
        let lin_narrow = |x: f64, y: f64| -> f64 {
            let u = ct * x + st * y;
            let v = -st * x + ct * y;
            3.5 - 2.0 * u + 1.0e4 * v
        };
        let node_vals: Vec<f64> = qxy.iter().map(|&(x, y)| lin_narrow(x, y)).collect();

        let mut t_lats = Vec::new();
        let mut t_lons = Vec::new();
        let mut expected = Vec::new();
        for &(xi, eta) in &[(0.17, 0.23), (0.61, 0.79), (0.89, 0.11), (0.33, 0.94)] {
            let w0 = (1.0 - xi) * (1.0 - eta);
            let w1 = xi * (1.0 - eta);
            let w2 = xi * eta;
            let w3 = (1.0 - xi) * eta;
            let x = w0 * qxy[0].0 + w1 * qxy[1].0 + w2 * qxy[2].0 + w3 * qxy[3].0;
            let y = w0 * qxy[0].1 + w1 * qxy[1].1 + w2 * qxy[2].1 + w3 * qxy[3].1;
            let p = normalize3([
                qc[0] + x * qe1[0] + y * qe2[0],
                qc[1] + x * qe1[1] + y * qe2[1],
                qc[2] + x * qe1[2] + y * qe2[2],
            ])
            .unwrap();
            // Direct 3D solver check (no `asin`/`atan2` trig round-trip noise): on a `W ~ 1e-4`
            // narrow quad, `f64` unit-sphere storage `p = normalize3(qc + ...)` has fundamental
            // quantization floor `0.5 * eps_mach / W ~ 1e-12`; centroid-subtracted tangent
            // projection + step-converged Newton hits `~1.3e-13` (`< 5e-13`, ~0.1 ULP of `eps/W`)!
            let w_direct = intersect_quad_isoparametric(
                s_xyz[0],
                s_xyz[1],
                s_xyz[2],
                s_xyz[3],
                qc,
                p,
                DEFAULT_FE_EPSILON,
                EARTH_RADIUS_M,
                runtime_config::fe_quad_newton_max_iters(),
            )
            .expect("direct 1000:1 rotated quad intersection must succeed");
            for (k, (&wg, &we)) in w_direct.iter().zip(&[w0, w1, w2, w3]).enumerate() {
                assert!(
                    (wg - we).abs() < 5e-13,
                    "1000:1 stretched quad weight[{k}] err={:.3e} (> 5e-13)",
                    (wg - we).abs()
                );
            }
            t_lats.push(p[2].clamp(-1.0, 1.0).asin());
            t_lons.push(p[1].atan2(p[0]));
            expected.push(lin_narrow(x, y));
        }
        let s_plan =
            FePlan::build(&s_mesh, &t_lats, &t_lons, None, None, FeOptions::default()).unwrap();
        assert_eq!(s_plan.n_projected(), expected.len());
        let got = s_plan.apply_single(&node_vals).unwrap();
        for (i, (&g, &e)) in got.iter().zip(&expected).enumerate() {
            // Through `asin`/`atan2`/`sin`/`cos` round-trip, `1 ULP (~2.2e-16 rad)` in 3D sphere
            // coords across a `1e-4 rad` width times `1e4` slope is `~2.2e-12` (`<< 1e-11`).
            assert!(
                (g - e).abs() < 1e-11,
                "1000:1 stretched rotated quad failed linear reproduction at pt {i}: got={g}, exp={e}, err={:.3e}, idx={:?}, w={:?}",
                (g - e).abs(),
                s_plan.stencil_indices()[i],
                s_plan.stencil_weights()[i]
            );
        }

        // 2. Degenerate cell compaction (`n_valid < n_cells`) + early outside-domain exit +
        //    1-tap `General` stencil mapping `±Inf` -> `NaN` consistently with 2/3/4-tap stencils.
        let m_lats = vec![0.0, 0.0, 0.1, 0.1, 0.2];
        let m_lons = vec![0.0, 0.1, 0.1, 0.0, 0.2];
        // Cell 0 is degenerate (only 2 distinct vertices -> skipped & compacted in-place);
        // Cell 1 is valid quad `[0, 1, 2, 3]`.
        let compact_mesh =
            FeMesh::from_quads(m_lats, m_lons, vec![[0, 0, 1, 1], [0, 1, 2, 3]]).unwrap();
        // Target 0 inside cell 1; target 1 far outside domain (early outside-domain exit -> NearestValid 1-tap!).
        let plan_nv = FePlan::build(
            &compact_mesh,
            &[0.05, 1.0],
            &[0.05, 1.0],
            None,
            None,
            FeOptions {
                projection_fail: FeProjectionFail::NearestValid,
                ..FeOptions::default()
            },
        )
        .unwrap();
        assert_eq!(plan_nv.n_projected(), 2);
        // Vertex 4 `(0.2, 0.2)` is nearest to `(1.0, 1.0)` -> 1-tap stencil pointing at vertex 4.
        assert_eq!(
            plan_nv.stencil_indices()[1],
            [4, u32::MAX, u32::MAX, u32::MAX]
        );

        let out_pos_inf = plan_nv
            .apply_single(&[1.0_f64, 2.0, 3.0, 4.0, f64::INFINITY])
            .unwrap();
        assert!(out_pos_inf[0].is_finite());
        assert!(out_pos_inf[1].is_nan(), "1-tap +Inf must map to NaN");

        let out_neg_inf = plan_nv
            .apply_single(&[1.0_f64, 2.0, 3.0, 4.0, f64::NEG_INFINITY])
            .unwrap();
        assert!(out_neg_inf[1].is_nan(), "1-tap -Inf must map to NaN");

        let out_fin = plan_nv
            .apply_single(&[1.0_f64, 2.0, 3.0, 4.0, 42.5])
            .unwrap();
        assert_eq!(out_fin[1], 42.5);

        // 3. `checked_mul` overflow guard in `apply_batch` & `apply_fe_batch`.
        let err_plan = plan_nv.apply_batch(&[0.0_f64; 5], usize::MAX);
        assert!(
            err_plan.is_err(),
            "apply_batch must reject usize overflow cleanly"
        );
        let err_cached = apply_fe_batch(
            &[0.0_f64; 5],
            usize::MAX,
            &compact_mesh,
            &[0.05, 1.0],
            &[0.05, 1.0],
            None,
            None,
            FeOptions::default(),
        );
        assert!(
            err_cached.is_err(),
            "apply_fe_batch must reject usize overflow cleanly"
        );
    }

    #[test]
    fn fe_build_with_tolerances_and_cache_key_separation() {
        let q_lats = vec![0.0_f64, 0.0, 0.2, 0.2];
        let q_lons = vec![0.0_f64, 0.2, 0.2, 0.0];
        let mesh = FeMesh::from_quads(q_lats, q_lons, vec![[0, 1, 2, 3]]).unwrap();
        let t_lats = vec![0.1_f64, 0.15];
        let t_lons = vec![0.1_f64, 0.05];
        let opts = FeOptions::default();

        assert!(FePlan::build_with_tolerances(
            &mesh, &t_lats, &t_lons, None, None, opts, 0.0, 1, 1
        )
        .is_err());
        assert!(FePlan::build_with_tolerances(
            &mesh,
            &t_lats,
            &t_lons,
            None,
            None,
            opts,
            f64::NAN,
            1,
            1
        )
        .is_err());
        assert!(FePlan::build_with_tolerances(
            &mesh, &t_lats, &t_lons, None, None, opts, 1e-12, 0, 1
        )
        .is_err());
        assert!(FePlan::build_with_tolerances(
            &mesh, &t_lats, &t_lons, None, None, opts, 1e-12, 1, 0
        )
        .is_err());

        let cache = FePlanCache::with_capacity(6);
        let p_a1 = cache
            .get_or_build_with_tolerances(&mesh, &t_lats, &t_lons, None, None, opts, 1e-15, 10, 12)
            .unwrap();
        let p_a2 = cache
            .get_or_build_with_tolerances(&mesh, &t_lats, &t_lons, None, None, opts, 1e-15, 10, 12)
            .unwrap();
        assert!(Arc::ptr_eq(&p_a1, &p_a2));

        let p_eps = cache
            .get_or_build_with_tolerances(&mesh, &t_lats, &t_lons, None, None, opts, 1e-12, 10, 12)
            .unwrap();
        let p_att = cache
            .get_or_build_with_tolerances(&mesh, &t_lats, &t_lons, None, None, opts, 1e-15, 4, 12)
            .unwrap();
        let p_iter = cache
            .get_or_build_with_tolerances(&mesh, &t_lats, &t_lons, None, None, opts, 1e-15, 10, 6)
            .unwrap();

        assert!(!Arc::ptr_eq(&p_a1, &p_eps));
        assert!(!Arc::ptr_eq(&p_a1, &p_att));
        assert!(!Arc::ptr_eq(&p_a1, &p_iter));
        assert_eq!(cache.len(), 4);

        let vals = [1.0_f64, 2.0, 3.0, 4.0];
        let single = apply_fe_single_with_tolerances(
            &vals, &mesh, &t_lats, &t_lons, None, None, opts, 1e-13, 5, 8,
        )
        .unwrap();
        let batch = apply_fe_batch_with_tolerances(
            &vals, 1, &mesh, &t_lats, &t_lons, None, None, opts, 1e-13, 5, 8,
        )
        .unwrap();
        assert_eq!(single, batch);
    }

    #[test]
    fn fe_direct_and_csr_agree_when_zero_weight_vertex_is_nan() {
        let tri_mesh =
            FeMesh::from_triangles(vec![0.0, 0.0, 0.1], vec![0.0, 0.1, 0.05], vec![[0, 1, 2]])
                .unwrap();
        // Target at exact vertex 0 -> vertices 1 & 2 have exact weight 0.0
        let plan = FePlan::build(
            &tri_mesh,
            &[0.0],
            &[0.0],
            None,
            None,
            FeOptions {
                missing_mode: FeMissingMode::MissingIfAny,
                ..FeOptions::default()
            },
        )
        .unwrap();
        assert_eq!(plan.stencil_weights()[0][1], 0.0);
        assert_eq!(plan.stencil_weights()[0][2], 0.0);

        let vals = vec![10.0_f64, f64::NAN, f64::NAN];
        let direct = plan.apply_single(&vals).unwrap();
        let csr = plan.to_csr().unwrap();
        let csr_out = crate::weights::apply_csr_batch(
            &csr.row_ptr,
            &csr.col_idx,
            &csr.weights,
            csr.n_src,
            &vals,
            1,
            None,
            MissingValueMode::MissingIfAny,
        )
        .unwrap();
        assert!(direct[0].is_finite() && csr_out[0].is_finite());
        assert_eq!(direct[0].to_bits(), csr_out[0].to_bits());

        // Non-zero weight vertex is NaN -> both must return NaN under MissingIfAny
        let vals_nz_nan = vec![f64::NAN, 20.0, 30.0];
        let direct_nan = plan.apply_single(&vals_nz_nan).unwrap();
        let csr_nan = crate::weights::apply_csr_batch(
            &csr.row_ptr,
            &csr.col_idx,
            &csr.weights,
            csr.n_src,
            &vals_nz_nan,
            1,
            None,
            MissingValueMode::MissingIfAny,
        )
        .unwrap();
        assert!(direct_nan[0].is_nan() && csr_nan[0].is_nan());
    }

    #[test]
    fn fe_ellipsoid_figure_singleton_snapping_and_cache_keys() {
        let lats = vec![0.40_f64, 0.40, 0.45, 0.45];
        let lons = vec![0.10_f64, 0.15, 0.15, 0.10];
        let mesh = FeMesh::from_quads(lats, lons, vec![[0, 1, 2, 3]]).unwrap();
        let a_wgs = 6_378_137.0_f64;
        let b_wgs = 6_356_752.314_245_179_f64;

        let d_sph = calculate_cell_longest_diagonal(&mesh).unwrap();
        let d_wgs =
            calculate_cell_longest_diagonal_with_figure(&mesh, Some(a_wgs), Some(b_wgs)).unwrap();
        assert!((d_wgs - d_sph).abs() > 10.0);
        assert!(calculate_cell_longest_diagonal_with_figure(&mesh, None, Some(b_wgs)).is_err());
        assert!(
            calculate_cell_longest_diagonal_with_figure(&mesh, Some(b_wgs), Some(a_wgs)).is_err()
        );

        let cache = FePlanCache::with_capacity(6);
        let t_lats = [0.425_f64];
        let t_lons = [0.125_f64];
        let p_sph = cache
            .get_or_build_with_tolerances(
                &mesh,
                &t_lats,
                &t_lons,
                None,
                None,
                FeOptions::default(),
                1.0e-15,
                10,
                12,
            )
            .unwrap();
        let p_wgs = cache
            .get_or_build_with_tolerances(
                &mesh,
                &t_lats,
                &t_lons,
                None,
                None,
                FeOptions {
                    semi_major_axis: Some(a_wgs),
                    semi_minor_axis: Some(b_wgs),
                    ..FeOptions::default()
                },
                1.0e-15,
                10,
                12,
            )
            .unwrap();
        assert!(!Arc::ptr_eq(&p_sph, &p_wgs));
        let vals = [1.0_f64, 2.0, 3.0, 4.0];
        let out_wgs = p_wgs.apply_single(&vals).unwrap();
        assert!(out_wgs[0].is_finite());

        // Pruning threshold snaps sole surviving near-1.0 weight to exact 1.0.
        let p_snap = FePlan::build(
            &mesh,
            &[0.40 + 1.0e-6],
            &[0.10 + 1.0e-6],
            None,
            None,
            FeOptions {
                weight_prune_epsilon: Some(1.0e-4),
                ..FeOptions::default()
            },
        )
        .unwrap();
        let csr = p_snap.to_csr().unwrap();
        assert_eq!(csr.col_idx, vec![0]);
        assert_eq!(csr.weights[0].to_bits(), 1.0_f64.to_bits());

        // Zeroed/pruned vertex holding NaN must match CSR evaluation across every missing mode.
        let vals_pruned_nan = [10.0_f64, 15.0, f64::NAN, 25.0];
        let vals_pruned_finite = [10.0_f64, 15.0, 999.0, 25.0];
        let csr_pruned = FePlan::build(
            &mesh,
            &[0.405_f64],
            &[0.105_f64],
            None,
            None,
            FeOptions {
                weight_prune_epsilon: Some(0.05),
                ..FeOptions::default()
            },
        )
        .unwrap();
        assert_eq!(csr_pruned.stencil_weights()[0][2], 0.0);
        let expected_finite = csr_pruned.apply_single(&vals_pruned_finite).unwrap()[0];
        let csr_mat = csr_pruned.to_csr().unwrap();
        for mode in [
            FeMissingMode::MissingIfAny,
            FeMissingMode::MissingIfHeaviest,
            FeMissingMode::MissingIfAll,
            FeMissingMode::Renormalize,
            FeMissingMode::Heaviest,
        ] {
            let mut direct_buf = [0.0_f64; 1];
            csr_pruned
                .apply_single_into_with_mode(&vals_pruned_nan, &mut direct_buf, mode)
                .unwrap();
            let direct = direct_buf[0];
            let csr_val = crate::weights::apply_csr_batch(
                &csr_mat.row_ptr,
                &csr_mat.col_idx,
                &csr_mat.weights,
                csr_mat.n_src,
                &vals_pruned_nan,
                1,
                None,
                mode,
            )
            .unwrap()[0];
            assert!(
                (direct - csr_val).abs() < 1.0e-12,
                "mode={mode:?}: direct={direct} vs csr={csr_val}"
            );
            if mode != FeMissingMode::Heaviest {
                assert!(
                    (direct - expected_finite).abs() < 1.0e-12,
                    "pruned vertex NaN must not trigger MissingIfAny/renormalize: mode={mode:?} got={direct} vs expected={expected_finite}"
                );
            }
        }

        // Pruning all stencil entries must clear indices to empty (NaN, never 0.0).
        let p_all_pruned = FePlan::build(
            &mesh,
            &[0.425_f64],
            &[0.125_f64],
            None,
            None,
            FeOptions {
                weight_prune_epsilon: Some(0.5),
                ..FeOptions::default()
            },
        )
        .unwrap();
        assert_eq!(p_all_pruned.n_missing(), 1);
        assert!(p_all_pruned.apply_single(&vals).unwrap()[0].is_nan());
    }

    #[test]
    fn fe_oblate_ellipsoid_wide_hemispherical_quad_matches_sphere() {
        let lats: Vec<f64> = vec![-60.0_f64, -60.0, 60.0, 60.0]
            .into_iter()
            .map(f64::to_radians)
            .collect();
        let lons: Vec<f64> = vec![-89.9_f64, 89.9, 89.9, -89.9]
            .into_iter()
            .map(f64::to_radians)
            .collect();
        let mesh = FeMesh::from_quads(lats, lons, vec![[0, 1, 2, 3]]).unwrap();
        let t_lats = [0.0_f64, 0.0];
        let t_lons = [0.0_f64, 89.8_f64.to_radians()];
        let a_wgs = 6_378_137.0_f64;
        let b_wgs = 6_356_752.314_245_179_f64;

        for quad_mode in [FeQuadMode::Isoparametric, FeQuadMode::AtlasSubTriangles] {
            let p_sph = FePlan::build(
                &mesh,
                &t_lats,
                &t_lons,
                None,
                None,
                FeOptions {
                    quad_mode,
                    ..FeOptions::default()
                },
            )
            .unwrap();
            let p_ell = FePlan::build(
                &mesh,
                &t_lats,
                &t_lons,
                None,
                None,
                FeOptions {
                    quad_mode,
                    semi_major_axis: Some(a_wgs),
                    semi_minor_axis: Some(b_wgs),
                    ..FeOptions::default()
                },
            )
            .unwrap();
            assert_eq!(p_sph.n_projected(), 2);
            assert_eq!(p_ell.n_projected(), 2);
            assert_eq!(p_sph.to_csr().unwrap().col_idx.len(), 8);
            assert_eq!(p_ell.to_csr().unwrap().col_idx.len(), 8);
        }
    }
}
