//! High-speed, low-memory 3D unit-sphere spatial index ([`SphereKdTree`]) and exact
//! ECMWF `eckit`/`MIR` spherical geometry helpers.
//!
//! Shared foundation for horizontal regridding engines:
//! - [`crate::knn`] (`KNearest` distance weightings, coastal LSM, and `Restructure`)
//! - [`crate::voronoi`] (`VoronoiMethod` & `VoronoiStatistics`)
//! - [`crate::fe`] (`FiniteElement` unstructured triangle/quad & curvilinear `ORCA` ocean meshes)
//!
//! # Memory & Performance Design
//! - Flat DFS-preorder leaf-bucketed KD-tree (`LEAF_SIZE = 16`) with compact 16-byte nodes
//!   (`split_val: f64`, `payload: u32`, `tag: u32`), leaf-contiguous `coords: Vec<[f64; 3]>`
//!   (sequential L1-friendly scans), `orig_idx: Vec<u32>`, and `inv_idx: Vec<u32>` (~34 B/point).
//! - Longest-extent median partitioning guarantees balanced `O(log N)` depth even on clustered
//!   polar rings and stretched coastal ocean grids, with parallel top-level Rayon build.
//! - Exact drift-free 3D box-distance (`off2 = [f64; 3]`, zero subtraction) pruning with zero
//!   extra per-node memory and reusable [`KdScratch`] (zero per-query heap allocations).
//! - Deterministic lowest-index tie-breaking matching ECMWF `eckit::types::is_approximately_equal`
//!   and `MIR NearestNeighbourWithLowestIndex`.

use core::cmp::Ordering;
use core::f64::consts::PI;

use fullpos_core::streaming::par_map_collect;
use fullpos_core::{FullposError, Result, PAR_WORK_THRESHOLD};

use crate::plan::should_parallelize;

/// Authentic ECMWF IFS / `atlas::util::DatumIFS` / `eckit::geo::figure::DatumIFS` Earth radius \[m\].
pub const EARTH_RADIUS_M: f64 = 6_371_229.0;

/// Leaf bucket capacity (16 points = 384 B = 6 contiguous 64-byte cache lines).
const LEAF_SIZE: usize = 16;

/// Leaf discriminator bit in `KdNode::tag`.
const LEAF_FLAG: u32 = 1 << 31;

/// Max ULP distance for exact lowest-index tie-breaking (aligned with `eckit::types::FloatCompare`
/// default `maxUlpsDiff = 10` plus 6 ULPs margin for unit-sphere vs `R`-sphere scaling).
const TIE_MAX_ULPS: u64 = 16;

/// Near-zero absolute squared-chord tolerance on the unit sphere (matches `f64::EPSILON / R^2`
/// with a tiny safety margin for `sin`/`cos` roundoff).
const TIE_ABS_TOL: f64 = 1.0e-28;

/// Relative pruning margin applied to far-child box bounds so tied lowest-index points are never
/// pruned before inspection.
const TIE_PRUNE_REL: f64 = 1.0e-14;

/// Maximum `k` handled by the stack-friendly insertion-sorted buffer inside [`KdScratch`] before
/// switching to a binary max-heap.
const SMALL_K_SORTED_LIMIT: usize = 32;

/// Convert geographic `(lat_rad, lon_rad)` to a 3D point on the unit sphere `[x, y, z]`.
#[inline]
pub fn latlon_to_unit_xyz(lat_rad: f64, lon_rad: f64) -> [f64; 3] {
    let (sin_lat, cos_lat) = lat_rad.sin_cos();
    let (sin_lon, cos_lon) = lon_rad.sin_cos();
    [cos_lat * cos_lon, cos_lat * sin_lon, sin_lat]
}

/// Convert geographic `(lat_rad, lon_rad)` to a normalized 3D point on an oblate ellipsoid
/// `(semi_major, semi_minor)` scaled by `1 / semi_major` (`eckit::geo::projection::ToFromXYZ`).
///
/// Delegates to [`latlon_to_unit_xyz`] when spherical (`|a - b| <= 1e-12 * a`).
#[inline]
pub fn latlon_to_figure_xyz(
    lat_rad: f64,
    lon_rad: f64,
    semi_major: f64,
    semi_minor: f64,
) -> [f64; 3] {
    if (semi_major - semi_minor).abs() <= 1.0e-12 * semi_major {
        return latlon_to_unit_xyz(lat_rad, lon_rad);
    }
    let ratio = semi_minor / semi_major;
    let e2 = (1.0 - ratio * ratio).max(0.0);
    let (sin_lat, cos_lat) = lat_rad.sin_cos();
    let (sin_lon, cos_lon) = lon_rad.sin_cos();
    let n_over_a = 1.0 / (1.0 - e2 * sin_lat * sin_lat).sqrt();
    [
        n_over_a * cos_lat * cos_lon,
        n_over_a * cos_lat * sin_lon,
        n_over_a * (1.0 - e2) * sin_lat,
    ]
}

/// Group consecutive neighbours (sorted ascending by squared chord) within `tol_m` of each
/// group's nearest distance and sort each group by ascending `orig_idx`
/// (matching `eckit::geo::Search` `order_as_near`). Returns the last group's leader distance
/// in meters on sphere `EARTH_RADIUS_M`.
pub fn order_as_near_chord2(hits: &mut [(u32, f64)], tol_m: f64) -> f64 {
    order_as_near_chord2_with_d2(hits, tol_m, EARTH_RADIUS_M).0
}

/// Group consecutive neighbours (sorted ascending by squared chord) within `tol_m` of each
/// group's nearest distance on a sphere of radius `radius_m` \[m\] and sort each group by
/// ascending `orig_idx`. Returns the last group's leader distance in meters.
pub fn order_as_near_chord2_with_radius(hits: &mut [(u32, f64)], tol_m: f64, radius_m: f64) -> f64 {
    order_as_near_chord2_with_d2(hits, tol_m, radius_m).0
}

#[inline(always)]
fn maybe_within_chord_tol(d1: f64, d2: f64, tol_eff_sq: f64) -> bool {
    let d1 = d1.max(0.0);
    let d2 = d2.max(0.0);
    let delta = (d2 - d1) - tol_eff_sq;
    delta <= 0.0 || delta * delta <= 4.0 * tol_eff_sq * d1
}

#[inline(never)]
fn order_as_near_chord2_with_d2(hits: &mut [(u32, f64)], tol_m: f64, radius_m: f64) -> (f64, f64) {
    let mut leader_d2 = 0.0_f64;
    let tol_u = if tol_m > 0.0 { tol_m / radius_m } else { 0.0 };
    let tol_eff = tol_u + 1.0e-11 * (1.0 + tol_u);
    let tol_eff_sq = tol_eff * tol_eff;
    let mut first = 0_usize;
    while first < hits.len() {
        leader_d2 = hits[first].1;
        let mut nearest_m: Option<f64> = None;
        let mut last = first + 1;
        while last < hits.len() {
            let d2 = hits[last].1;
            let in_group = if tol_m == 0.0 {
                approx_eq_d2(d2, leader_d2)
            } else if !maybe_within_chord_tol(leader_d2, d2, tol_eff_sq) {
                false
            } else {
                let nm = *nearest_m
                    .get_or_insert_with(|| unit_chord2_to_chord_m_with_radius(leader_d2, radius_m));
                unit_chord2_to_chord_m_with_radius(d2, radius_m) - nm <= tol_m
            };
            if !in_group {
                break;
            }
            last += 1;
        }
        hits[first..last].sort_unstable_by_key(|&(id, _)| id);
        first = last;
    }
    (
        unit_chord2_to_chord_m_with_radius(leader_d2, radius_m),
        leader_d2,
    )
}

#[inline(always)]
pub(crate) fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline(always)]
pub(crate) fn sub3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline(always)]
pub(crate) fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline(always)]
pub(crate) fn norm3(a: [f64; 3]) -> f64 {
    dot3(a, a).sqrt()
}

#[inline(always)]
pub(crate) fn normalize3(a: [f64; 3]) -> Option<[f64; 3]> {
    let n = norm3(a);
    if n > 1.0e-15 && n.is_finite() {
        let inv = 1.0 / n;
        Some([a[0] * inv, a[1] * inv, a[2] * inv])
    } else {
        None
    }
}

#[inline(always)]
pub(crate) fn normalize3_or(a: [f64; 3], fallback: [f64; 3]) -> [f64; 3] {
    let r = norm3(a);
    if r > 0.0 {
        [a[0] / r, a[1] / r, a[2] / r]
    } else {
        fallback
    }
}

/// Exact Van Oosterom–Strackee spherical triangle solid angle \[sr\] for unit-sphere vertices.
#[inline(always)]
pub(crate) fn sph_tri_area(a: [f64; 3], b: [f64; 3], c: [f64; 3]) -> f64 {
    let num = dot3(a, cross3(b, c)).abs();
    let den = 1.0 + dot3(a, b) + dot3(b, c) + dot3(c, a);
    2.0 * num.atan2(den.max(1.0e-30))
}

#[inline(always)]
pub(crate) fn unit_xyz_to_latlon_rad(p: [f64; 3]) -> (f64, f64) {
    let lat = p[2].clamp(-1.0, 1.0).asin();
    let mut lon = p[1].atan2(p[0]);
    if lon < 0.0 {
        lon += core::f64::consts::TAU;
    }
    if lon >= core::f64::consts::TAU {
        lon = 0.0;
    }
    (lat, lon)
}

#[inline(always)]
pub(crate) fn wrap_lon_rad_pm_pi(lon: f64) -> f64 {
    let mut x =
        (lon + core::f64::consts::PI).rem_euclid(core::f64::consts::TAU) - core::f64::consts::PI;
    if x <= -core::f64::consts::PI {
        x += core::f64::consts::TAU;
    }
    x
}

#[inline(always)]
pub(crate) fn wrap_lon_deg_0_360(lon_deg: f64) -> f64 {
    let mut x = lon_deg.rem_euclid(360.0);
    if x >= 360.0 || x == -0.0 {
        x = 0.0;
    }
    x
}

/// Squared 3D Euclidean chord distance between two unit-sphere points.
#[inline]
pub fn dist2_xyz(a: [f64; 3], b: [f64; 3]) -> f64 {
    let dx = a[0] - b[0];
    let dy = a[1] - b[1];
    let dz = a[2] - b[2];
    dx * dx + dy * dy + dz * dz
}

/// Convert squared unit-sphere chord distance `chord2 ∈ [0, 4]` to great-circle central angle \[rad\]
/// (`eckit::geometry::Sphere::centralAngle`: `Δσ = 2 * asin(chord / 2)`).
#[inline]
pub fn chord2_to_arc_rad(chord2: f64) -> f64 {
    if chord2 <= 0.0 {
        return 0.0;
    }
    let half_chord = (0.5 * chord2.sqrt()).min(1.0);
    2.0 * half_chord.asin()
}

/// Convert great-circle central angle `arc_rad ∈ [0, π]` to squared unit-sphere chord distance
/// (`chord2 = 4 * sin^2(arc_rad / 2)`).
#[inline]
pub fn arc_rad_to_chord2(arc_rad: f64) -> f64 {
    if arc_rad <= 0.0 {
        return 0.0;
    }
    if arc_rad >= PI {
        return 4.0;
    }
    let s = (0.5 * arc_rad).sin();
    4.0 * s * s
}

/// Convert 3D Euclidean chord distance in meters on a sphere of radius `radius_m` \[m\]
/// to squared unit-sphere chord distance.
#[inline]
pub fn chord_m_to_unit_chord2_with_radius(dist_m: f64, radius_m: f64) -> f64 {
    if dist_m <= 0.0 {
        return 0.0;
    }
    let c = dist_m / radius_m;
    c * c
}

/// Convert 3D Euclidean chord distance in meters (on sphere `EARTH_RADIUS_M`, matching `MIR`'s
/// `Point3::distance` / `findInSphere`) to squared unit-sphere chord distance.
#[inline]
pub fn chord_m_to_unit_chord2(dist_m: f64) -> f64 {
    chord_m_to_unit_chord2_with_radius(dist_m, EARTH_RADIUS_M)
}

/// Convert squared unit-sphere chord distance to 3D Euclidean chord distance in meters on a sphere
/// of radius `radius_m` \[m\].
#[inline]
pub fn unit_chord2_to_chord_m_with_radius(chord2: f64, radius_m: f64) -> f64 {
    if chord2 <= 0.0 {
        return 0.0;
    }
    radius_m * chord2.sqrt()
}

/// Convert squared unit-sphere chord distance to 3D Euclidean chord distance in meters.
#[inline]
pub fn unit_chord2_to_chord_m(chord2: f64) -> f64 {
    unit_chord2_to_chord_m_with_radius(chord2, EARTH_RADIUS_M)
}

/// Convert great-circle arc distance in meters on a sphere of radius `radius_m` \[m\] to squared
/// unit-sphere chord distance.
#[inline]
pub fn arc_m_to_unit_chord2_with_radius(arc_m: f64, radius_m: f64) -> f64 {
    if arc_m <= 0.0 {
        return 0.0;
    }
    arc_rad_to_chord2(arc_m / radius_m)
}

/// Convert great-circle arc distance in meters (on sphere `EARTH_RADIUS_M`) to squared
/// unit-sphere chord distance.
#[inline]
pub fn arc_m_to_unit_chord2(arc_m: f64) -> f64 {
    arc_m_to_unit_chord2_with_radius(arc_m, EARTH_RADIUS_M)
}

/// Convert squared unit-sphere chord distance to great-circle arc distance in meters on a sphere
/// of radius `radius_m` \[m\].
#[inline]
pub fn unit_chord2_to_arc_m_with_radius(chord2: f64, radius_m: f64) -> f64 {
    radius_m * chord2_to_arc_rad(chord2)
}

/// Convert squared unit-sphere chord distance to great-circle arc distance in meters.
#[inline]
pub fn unit_chord2_to_arc_m(chord2: f64) -> f64 {
    unit_chord2_to_arc_m_with_radius(chord2, EARTH_RADIUS_M)
}

/// Return `true` when two non-negative squared distances are approximately equal within
/// `TIE_ABS_TOL` or `TIE_MAX_ULPS` IEEE-754 ULPs (matching `eckit::types::is_approximately_equal`).
#[inline]
pub fn approx_eq_d2(a: f64, b: f64) -> bool {
    if a == b {
        return true;
    }
    if (a - b).abs() <= TIE_ABS_TOL {
        return true;
    }
    if a >= 0.0 && b >= 0.0 && a.is_finite() && b.is_finite() {
        a.to_bits().abs_diff(b.to_bits()) <= TIE_MAX_ULPS
    } else {
        false
    }
}

/// Compact 16-byte DFS-preorder KD-tree node.
#[derive(Debug, Clone, Copy)]
struct KdNode {
    /// Split coordinate value for internal nodes (unused for leaves).
    split_val: f64,
    /// Internal node: index of right child in `nodes` (left child is always `node_idx + 1`).
    /// Leaf node: starting index in `coords` and `orig_idx`.
    payload: u32,
    /// High bit `0`: internal node (`tag & 3` = split axis `0 | 1 | 2`).
    /// High bit `1`: leaf node (`tag & !LEAF_FLAG` = number of points in leaf).
    tag: u32,
}

impl KdNode {
    #[inline]
    const fn leaf(start: u32, len: u32) -> Self {
        Self {
            split_val: 0.0,
            payload: start,
            tag: LEAF_FLAG | len,
        }
    }

    #[inline]
    const fn internal(axis: u8, split_val: f64, right_child: u32) -> Self {
        Self {
            split_val,
            payload: right_child,
            tag: axis as u32,
        }
    }

    #[inline]
    const fn is_leaf(self) -> bool {
        (self.tag & LEAF_FLAG) != 0
    }

    #[inline]
    const fn axis(self) -> usize {
        (self.tag & 3) as usize
    }

    #[inline]
    const fn leaf_len(self) -> usize {
        (self.tag & !LEAF_FLAG) as usize
    }
}

#[derive(Debug, Clone, Copy)]
struct KdStackEntry {
    node_idx: u32,
    box_d2: f64,
    /// Exact squared per-axis distance `[dx^2, dy^2, dz^2]` from query to node hyper-rectangle.
    off2: [f64; 3],
}

/// Reusable per-thread traversal workspace for [`SphereKdTree`] queries (zero per-query heap allocs).
#[derive(Debug, Clone)]
pub struct KdScratch {
    stack: Vec<KdStackEntry>,
    /// Candidate pool `(orig_idx, d2)` of points approximately tied with the running minimum
    /// distance, used by [`SphereKdTree::nearest`] for traversal-order-independent tie-breaking.
    ties: Vec<(u32, f64)>,
}

impl Default for KdScratch {
    fn default() -> Self {
        Self::new()
    }
}

impl KdScratch {
    /// Allocate a reusable traversal scratch buffer sized for balanced trees up to billions of points.
    pub fn new() -> Self {
        Self {
            stack: Vec::with_capacity(64),
            ties: Vec::with_capacity(8),
        }
    }
}

/// Pop the next unpruned branch from the KD traversal stack, updating `node_idx` and `off2`.
#[inline]
fn pop_unpruned_kd_node(
    stack: &mut Vec<KdStackEntry>,
    prune_limit: f64,
    node_idx: &mut usize,
    off2: &mut [f64; 3],
) -> bool {
    while let Some(entry) = stack.pop() {
        if entry.box_d2 <= prune_limit {
            *node_idx = entry.node_idx as usize;
            *off2 = entry.off2;
            return true;
        }
    }
    false
}

/// Advance an internal KD node by pushing its far child when unpruned and returning the near child.
#[inline]
fn step_internal_kd_node(
    node: KdNode,
    node_idx: usize,
    q: [f64; 3],
    off2: [f64; 3],
    prune_limit: f64,
    stack: &mut Vec<KdStackEntry>,
) -> usize {
    let axis = node.axis();
    let diff = q[axis] - node.split_val;
    let (near_idx, far_idx) = if diff <= 0.0 {
        (node_idx + 1, node.payload)
    } else {
        (node.payload as usize, (node_idx + 1) as u32)
    };
    let mut far_off2 = off2;
    far_off2[axis] = diff * diff;
    let far_d2 = far_off2[0] + far_off2[1] + far_off2[2];
    if far_d2 <= prune_limit {
        stack.push(KdStackEntry {
            node_idx: far_idx,
            box_d2: far_d2,
            off2: far_off2,
        });
    }
    near_idx
}

/// Temporary build item pairing unit-sphere coordinates with original point index so
/// `select_nth_unstable_by` operates sequentially in L1/L2 cache with zero random gathers.
#[derive(Clone, Copy)]
struct BuildPt {
    xyz: [f64; 3],
    orig_idx: u32,
}

/// Flat leaf-bucketed 3D unit-sphere KD-tree (`LEAF_SIZE = 16`, ~34 B/point).
#[derive(Debug, Clone)]
pub struct SphereKdTree {
    nodes: Vec<KdNode>,
    /// Unit-sphere `[x, y, z]` coordinates permuted into contiguous leaf order.
    coords: Vec<[f64; 3]>,
    /// Original caller point index (`0..len`) for each tree-ordered point.
    orig_idx: Vec<u32>,
    /// Inverse mapping `orig_idx -> tree_pos` for `O(1)` [`SphereKdTree::point_xyz`] lookup.
    inv_idx: Vec<u32>,
}

impl SphereKdTree {
    /// Build a [`SphereKdTree`] from geographic latitudes and longitudes \[radians\].
    pub fn build(lats_rad: &[f64], lons_rad: &[f64]) -> Result<Self> {
        if lats_rad.len() != lons_rad.len() {
            return Err(FullposError::dim_mismatch(
                format!("{} latitudes", lats_rad.len()),
                format!("{} longitudes", lons_rad.len()),
            ));
        }
        let n = lats_rad.len();
        if n > i32::MAX as usize {
            return Err(FullposError::InvalidGrid(
                "SphereKdTree supports at most i32::MAX points".to_string(),
            ));
        }
        if n == 0 {
            return Ok(Self::empty());
        }
        if let Some(bad) = lats_rad
            .iter()
            .zip(lons_rad.iter())
            .position(|(&la, &lo)| !la.is_finite() || !lo.is_finite())
        {
            return Err(FullposError::InvalidGrid(format!(
                "non-finite latitude/longitude at index {bad}"
            )));
        }

        let pts: Vec<BuildPt> = par_map_collect(n, 2048, should_parallelize(n), |i| BuildPt {
            xyz: latlon_to_unit_xyz(lats_rad[i], lons_rad[i]),
            orig_idx: i as u32,
        });
        Self::build_from_build_pts(pts)
    }

    /// Build a [`SphereKdTree`] directly from precomputed 3D unit-sphere coordinates `[x, y, z]`.
    pub fn build_from_xyz(coords: Vec<[f64; 3]>) -> Result<Self> {
        let n = coords.len();
        if n > i32::MAX as usize {
            return Err(FullposError::InvalidGrid(
                "SphereKdTree supports at most i32::MAX points".to_string(),
            ));
        }
        if n == 0 {
            return Ok(Self::empty());
        }
        if let Some(bad) = coords
            .iter()
            .position(|p| !p[0].is_finite() || !p[1].is_finite() || !p[2].is_finite())
        {
            return Err(FullposError::InvalidGrid(format!(
                "non-finite 3D coordinate at index {bad}"
            )));
        }
        let pts: Vec<BuildPt> = coords
            .into_iter()
            .enumerate()
            .map(|(i, xyz)| BuildPt {
                xyz,
                orig_idx: i as u32,
            })
            .collect();
        Self::build_from_build_pts(pts)
    }

    fn empty() -> Self {
        Self {
            nodes: Vec::new(),
            coords: Vec::new(),
            orig_idx: Vec::new(),
            inv_idx: Vec::new(),
        }
    }

    fn build_from_build_pts(mut pts: Vec<BuildPt>) -> Result<Self> {
        let n = pts.len();
        let est_nodes = ((2 * n) / LEAF_SIZE).max(4);
        let nodes = if should_parallelize(n) {
            let max_par_depth = fullpos_core::active_rayon_threads()
                .next_power_of_two()
                .trailing_zeros()
                .clamp(1, 5);
            build_subtree_par(&mut pts, 0, 0, max_par_depth)
        } else {
            let mut nodes = Vec::with_capacity(est_nodes);
            build_subtree_seq(&mut pts, 0, &mut nodes);
            nodes
        };

        let mut coords = Vec::with_capacity(n);
        let mut orig_idx = Vec::with_capacity(n);
        let mut inv_idx = vec![0_u32; n];
        for (tree_pos, pt) in pts.into_iter().enumerate() {
            coords.push(pt.xyz);
            orig_idx.push(pt.orig_idx);
            inv_idx[pt.orig_idx as usize] = tree_pos as u32;
        }

        let mut nodes = nodes;
        nodes.shrink_to_fit();

        Ok(Self {
            nodes,
            coords,
            orig_idx,
            inv_idx,
        })
    }

    /// Return the number of indexed points.
    #[inline]
    pub fn len(&self) -> usize {
        self.coords.len()
    }

    /// Return `true` when the tree contains no points.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.coords.is_empty()
    }

    /// Retrieve the unit-sphere `[x, y, z]` coordinate of original caller point `orig_idx`.
    #[inline]
    pub fn point_xyz(&self, orig_idx: usize) -> [f64; 3] {
        self.coords[self.inv_idx[orig_idx] as usize]
    }

    /// Find the closest point `(orig_idx, chord2)` to query `q` on the unit sphere, with
    /// deterministic lowest-index tie-breaking when two candidates are approximately equidistant
    /// (`approx_eq_d2`, matching `MIR NearestNeighbourWithLowestIndex`).
    pub fn nearest(&self, q: [f64; 3], scratch: &mut KdScratch) -> Option<(u32, f64)> {
        self.nearest_with_tol(q, 0.0, EARTH_RADIUS_M, scratch)
    }

    /// Find the closest point `(orig_idx, chord2)` to query `q` on the unit sphere, expanding
    /// the lowest-index tie envelope by `tol_m` \[m\] on sphere `EARTH_RADIUS_M`
    /// (`eckit::geo::Search::search_knn_stable` with `k = 1`). Delegates to
    /// [`SphereKdTree::nearest`] when `tol_m <= 0.0`.
    pub fn nearest_stable(
        &self,
        q: [f64; 3],
        tol_m: f64,
        scratch: &mut KdScratch,
    ) -> Option<(u32, f64)> {
        self.nearest_stable_with_radius(q, tol_m, EARTH_RADIUS_M, scratch)
    }

    /// Find the closest point `(orig_idx, chord2)` to query `q` on the unit sphere, expanding
    /// the lowest-index tie envelope by `tol_m` \[m\] on a sphere of radius `planet_radius_m` \[m\].
    pub fn nearest_stable_with_radius(
        &self,
        q: [f64; 3],
        tol_m: f64,
        planet_radius_m: f64,
        scratch: &mut KdScratch,
    ) -> Option<(u32, f64)> {
        if !planet_radius_m.is_finite() || planet_radius_m <= 0.0 {
            return None;
        }
        self.nearest_with_tol(q, tol_m.max(0.0), planet_radius_m, scratch)
    }

    fn nearest_with_tol(
        &self,
        q: [f64; 3],
        tol_m: f64,
        planet_radius_m: f64,
        scratch: &mut KdScratch,
    ) -> Option<(u32, f64)> {
        if self.nodes.is_empty() || !q[0].is_finite() || !q[1].is_finite() || !q[2].is_finite() {
            return None;
        }
        let tol_u = if tol_m > 0.0 {
            tol_m / planet_radius_m
        } else {
            0.0
        };
        let stack = &mut scratch.stack;
        let ties = &mut scratch.ties;
        stack.clear();
        ties.clear();

        let mut min_d2 = f64::INFINITY;
        let mut prune_limit = f64::INFINITY;
        let mut node_idx = 0_usize;
        let mut off2 = [0.0_f64; 3];

        loop {
            let node = self.nodes[node_idx];
            if node.is_leaf() {
                let start = node.payload as usize;
                let end = start + node.leaf_len();
                let leaf_coords = &self.coords[start..end];
                let leaf_ids = &self.orig_idx[start..end];
                for i in 0..leaf_coords.len() {
                    let d2 = dist2_xyz(q, leaf_coords[i]);
                    if d2 <= prune_limit {
                        let id = leaf_ids[i];
                        if d2 < min_d2 {
                            min_d2 = d2;
                            prune_limit = compute_k_prune_limit(min_d2, tol_u);
                            if tol_u == 0.0 {
                                ties.retain(|&(_, t)| approx_eq_d2(t, d2));
                            } else {
                                ties.retain(|&(_, t)| t <= prune_limit);
                            }
                            ties.push((id, d2));
                        } else if tol_u > 0.0 || approx_eq_d2(d2, min_d2) {
                            ties.push((id, d2));
                        }
                    }
                }
                if !pop_unpruned_kd_node(stack, prune_limit, &mut node_idx, &mut off2) {
                    break;
                }
            } else {
                node_idx = step_internal_kd_node(node, node_idx, q, off2, prune_limit, stack);
            }
        }

        if ties.is_empty() {
            return None;
        }
        if ties.len() == 1 {
            return Some(ties[0]);
        }
        if tol_u == 0.0 {
            ties.iter()
                .copied()
                .filter(|&(_, d2)| approx_eq_d2(d2, min_d2))
                .min_by_key(|&(id, _)| id)
        } else {
            let min_m = unit_chord2_to_chord_m_with_radius(min_d2, planet_radius_m);
            ties.iter()
                .copied()
                .filter(|&(_, d2)| {
                    d2 == min_d2
                        || unit_chord2_to_chord_m_with_radius(d2, planet_radius_m) - min_m <= tol_m
                })
                .min_by_key(|&(id, _)| id)
        }
    }

    fn k_nearest_core(
        &self,
        q: [f64; 3],
        k: usize,
        tol_u: f64,
        scratch: &mut KdScratch,
        out: &mut Vec<(u32, f64)>,
    ) -> (f64, f64) {
        let k_eff = k.min(self.coords.len());
        if out.capacity() < k_eff {
            out.reserve(k_eff - out.capacity());
        }

        let stack = &mut scratch.stack;
        stack.clear();

        let use_sorted_buf = k_eff <= SMALL_K_SORTED_LIMIT;
        let mut worst_d2 = f64::INFINITY;
        let mut prune_limit = f64::INFINITY;
        let mut outside_d2 = f64::INFINITY;

        let mut node_idx = 0_usize;
        let mut off2 = [0.0_f64; 3];

        loop {
            let node = self.nodes[node_idx];
            if node.is_leaf() {
                let start = node.payload as usize;
                let end = start + node.leaf_len();
                let leaf_coords = &self.coords[start..end];
                let leaf_ids = &self.orig_idx[start..end];
                if use_sorted_buf {
                    for i in 0..leaf_coords.len() {
                        let d2 = dist2_xyz(q, leaf_coords[i]);
                        if d2 <= prune_limit {
                            let id = leaf_ids[i];
                            if out.len() < k_eff {
                                insert_sorted_asc(out, (id, d2));
                                if out.len() == k_eff {
                                    worst_d2 = out[k_eff - 1].1;
                                    prune_limit = compute_k_prune_limit(worst_d2, tol_u);
                                }
                            } else if d2 < worst_d2 || (d2 == worst_d2 && id < out[k_eff - 1].0) {
                                let evicted = out[k_eff - 1].1;
                                if evicted < outside_d2 {
                                    outside_d2 = evicted;
                                }
                                replace_last_sorted_asc(out, (id, d2));
                                worst_d2 = out[k_eff - 1].1;
                                prune_limit = compute_k_prune_limit(worst_d2, tol_u);
                            } else if d2 < outside_d2 {
                                outside_d2 = d2;
                            }
                        }
                    }
                } else {
                    for i in 0..leaf_coords.len() {
                        let d2 = dist2_xyz(q, leaf_coords[i]);
                        if d2 <= prune_limit {
                            let id = leaf_ids[i];
                            if out.len() < k_eff {
                                heap_push_max(out, (id, d2));
                                if out.len() == k_eff {
                                    worst_d2 = out[0].1;
                                    prune_limit = compute_k_prune_limit(worst_d2, tol_u);
                                }
                            } else if d2 < worst_d2 || (d2 == worst_d2 && id < out[0].0) {
                                let evicted = out[0].1;
                                if evicted < outside_d2 {
                                    outside_d2 = evicted;
                                }
                                heap_replace_root_max(out, (id, d2));
                                worst_d2 = out[0].1;
                                prune_limit = compute_k_prune_limit(worst_d2, tol_u);
                            } else if d2 < outside_d2 {
                                outside_d2 = d2;
                            }
                        }
                    }
                }

                if !pop_unpruned_kd_node(stack, prune_limit, &mut node_idx, &mut off2) {
                    break;
                }
            } else {
                node_idx = step_internal_kd_node(node, node_idx, q, off2, prune_limit, stack);
            }
        }

        if !use_sorted_buf {
            out.sort_unstable_by(cmp_hit_asc);
        }
        (outside_d2, prune_limit)
    }

    /// Find up to `k` closest points `(orig_idx, chord2)` to query `q`, writing them into `out`
    /// sorted ascending by `(chord2, orig_idx)`.
    ///
    /// For `k == 1`, delegates to [`SphereKdTree::nearest`] so lowest-index tie-breaking is
    /// identical.
    pub fn k_nearest(
        &self,
        q: [f64; 3],
        k: usize,
        scratch: &mut KdScratch,
        out: &mut Vec<(u32, f64)>,
    ) {
        out.clear();
        if k == 0
            || self.nodes.is_empty()
            || !q[0].is_finite()
            || !q[1].is_finite()
            || !q[2].is_finite()
        {
            return;
        }
        if k == 1 {
            if let Some(hit) = self.nearest(q, scratch) {
                out.push(hit);
            }
            return;
        }
        let _ = self.k_nearest_core(q, k, 0.0, scratch, out);
    }

    /// Find all points within `chord2 <= max_chord2` of query `q` (unsorted fast path for
    /// `FiniteElement` candidate cell/vertex lookup).
    pub fn within_chord2_unsorted(
        &self,
        q: [f64; 3],
        max_chord2: f64,
        scratch: &mut KdScratch,
        out: &mut Vec<(u32, f64)>,
    ) {
        out.clear();
        if max_chord2.is_nan()
            || max_chord2 < 0.0
            || self.nodes.is_empty()
            || !q[0].is_finite()
            || !q[1].is_finite()
            || !q[2].is_finite()
        {
            return;
        }
        let prune_limit = if max_chord2.is_infinite() {
            f64::INFINITY
        } else {
            max_chord2 * (1.0 + TIE_PRUNE_REL) + TIE_ABS_TOL
        };
        let stack = &mut scratch.stack;
        stack.clear();

        let mut node_idx = 0_usize;
        let mut off2 = [0.0_f64; 3];

        loop {
            let node = self.nodes[node_idx];
            if node.is_leaf() {
                let start = node.payload as usize;
                let end = start + node.leaf_len();
                let leaf_coords = &self.coords[start..end];
                let leaf_ids = &self.orig_idx[start..end];
                for i in 0..leaf_coords.len() {
                    let d2 = dist2_xyz(q, leaf_coords[i]);
                    if d2 <= max_chord2 {
                        out.push((leaf_ids[i], d2));
                    }
                }
                if let Some(entry) = stack.pop() {
                    node_idx = entry.node_idx as usize;
                    off2 = entry.off2;
                } else {
                    break;
                }
            } else {
                node_idx = step_internal_kd_node(node, node_idx, q, off2, prune_limit, stack);
            }
        }
    }

    /// Find all points within `chord2 <= max_chord2` of query `q`, sorted ascending by
    /// `(chord2, orig_idx)`.
    pub fn within_chord2(
        &self,
        q: [f64; 3],
        max_chord2: f64,
        scratch: &mut KdScratch,
        out: &mut Vec<(u32, f64)>,
    ) {
        self.within_chord2_unsorted(q, max_chord2, scratch, out);
        out.sort_unstable_by(cmp_hit_asc);
    }

    /// Find `k` closest points with tolerance-grouped lowest-index tie-breaking
    /// (`eckit::geo::Search::search_knn_stable`) on sphere `EARTH_RADIUS_M`. May return more
    /// than `k` entries when the `k`-th group extends past index `k - 1` within `tol_m`.
    #[inline(never)]
    pub fn k_nearest_stable(
        &self,
        q: [f64; 3],
        k: usize,
        tol_m: f64,
        scratch: &mut KdScratch,
        out: &mut Vec<(u32, f64)>,
    ) {
        self.k_nearest_stable_with_radius(q, k, tol_m, EARTH_RADIUS_M, scratch, out);
    }

    /// Find `k` closest points with tolerance-grouped lowest-index tie-breaking on a sphere of
    /// radius `planet_radius_m` \[m\].
    #[inline(never)]
    pub fn k_nearest_stable_with_radius(
        &self,
        q: [f64; 3],
        k: usize,
        tol_m: f64,
        planet_radius_m: f64,
        scratch: &mut KdScratch,
        out: &mut Vec<(u32, f64)>,
    ) {
        out.clear();
        if k == 0
            || !planet_radius_m.is_finite()
            || planet_radius_m <= 0.0
            || self.nodes.is_empty()
            || !q[0].is_finite()
            || !q[1].is_finite()
            || !q[2].is_finite()
        {
            return;
        }
        let tol = tol_m.max(0.0);
        let tol_u = tol / planet_radius_m;
        let (outside_d2, prune_limit) = self.k_nearest_core(q, k, tol_u, scratch, out);
        if out.is_empty() {
            return;
        }
        let tol_eff = tol_u + 1.0e-11 * (1.0 + tol_u);
        let tol_eff_sq = tol_eff * tol_eff;
        let any_internal_tie = out.windows(2).any(|w| {
            if tol == 0.0 {
                approx_eq_d2(w[1].1, w[0].1)
            } else {
                maybe_within_chord_tol(w[0].1, w[1].1, tol_eff_sq)
            }
        });
        let possible_outside_tie = if tol == 0.0 {
            outside_d2.is_finite() && approx_eq_d2(outside_d2, out[out.len() - 1].1)
        } else {
            outside_d2 <= prune_limit
        };
        if !any_internal_tie && !possible_outside_tie {
            return;
        }
        self.finish_k_nearest_stable(q, tol, planet_radius_m, outside_d2, scratch, out);
    }

    #[cold]
    #[inline(never)]
    fn finish_k_nearest_stable(
        &self,
        q: [f64; 3],
        tol: f64,
        planet_radius_m: f64,
        outside_d2: f64,
        scratch: &mut KdScratch,
        out: &mut Vec<(u32, f64)>,
    ) {
        let (nearest_m, leader_d2) = order_as_near_chord2_with_d2(out, tol, planet_radius_m);
        let tied_past_k = if !outside_d2.is_finite() {
            false
        } else if tol == 0.0 {
            approx_eq_d2(outside_d2, leader_d2)
        } else {
            unit_chord2_to_chord_m_with_radius(outside_d2, planet_radius_m) - nearest_m <= tol
        };
        if !tied_past_k {
            return;
        }
        let search_r2 = chord_m_to_unit_chord2_with_radius(nearest_m + 2.0 * tol, planet_radius_m)
            .max(outside_d2 * (1.0 + TIE_PRUNE_REL) + TIE_ABS_TOL);
        self.within_chord2(q, search_r2, scratch, out);
        out.retain(|&(_, d2)| {
            if tol == 0.0 {
                d2 <= leader_d2 || approx_eq_d2(d2, leader_d2)
            } else {
                unit_chord2_to_chord_m_with_radius(d2, planet_radius_m) - nearest_m <= tol
            }
        });
        order_as_near_chord2_with_d2(out, tol, planet_radius_m);
    }

    /// Find all points within `radius_m` \[m\] on sphere `EARTH_RADIUS_M` including
    /// tolerance-tied points at the radius boundary, ordered by tolerance-grouped ascending
    /// `orig_idx` (`eckit::geo::Search::search_radius_stable`).
    #[inline(never)]
    pub fn within_radius_stable(
        &self,
        q: [f64; 3],
        radius_m: f64,
        tol_m: f64,
        scratch: &mut KdScratch,
        out: &mut Vec<(u32, f64)>,
    ) {
        self.within_radius_stable_with_radius(q, radius_m, tol_m, EARTH_RADIUS_M, scratch, out);
    }

    /// Find all points within `radius_m` \[m\] on a sphere of radius `planet_radius_m` \[m\]
    /// including tolerance-tied points at the radius boundary, ordered by tolerance-grouped
    /// ascending `orig_idx`.
    #[inline(never)]
    pub fn within_radius_stable_with_radius(
        &self,
        q: [f64; 3],
        radius_m: f64,
        tol_m: f64,
        planet_radius_m: f64,
        scratch: &mut KdScratch,
        out: &mut Vec<(u32, f64)>,
    ) {
        out.clear();
        if !radius_m.is_finite()
            || radius_m < 0.0
            || !planet_radius_m.is_finite()
            || planet_radius_m <= 0.0
            || self.nodes.is_empty()
            || !q[0].is_finite()
            || !q[1].is_finite()
            || !q[2].is_finite()
        {
            return;
        }
        let tol = tol_m.max(0.0);
        let base_r2 = chord_m_to_unit_chord2_with_radius(radius_m, planet_radius_m);
        let search_r2 = chord_m_to_unit_chord2_with_radius(radius_m + 2.0 * tol, planet_radius_m)
            .max(base_r2 * (1.0 + TIE_PRUNE_REL) + TIE_ABS_TOL);
        self.within_chord2(q, search_r2, scratch, out);
        out.retain(|&(_, d2)| {
            if tol == 0.0 {
                d2 <= base_r2 || approx_eq_d2(d2, base_r2)
            } else {
                unit_chord2_to_chord_m_with_radius(d2, planet_radius_m) - radius_m <= tol
            }
        });
        order_as_near_chord2_with_d2(out, tol, planet_radius_m);
    }
}

#[inline]
fn compute_k_prune_limit(worst_d2: f64, tol_u: f64) -> f64 {
    if tol_u == 0.0 {
        worst_d2 * (1.0 + TIE_PRUNE_REL) + TIE_ABS_TOL
    } else {
        let lim = worst_d2.max(0.0).sqrt() + tol_u;
        (lim * lim) * (1.0 + 1.0e-12) + TIE_ABS_TOL
    }
}

#[inline]
fn cmp_hit_asc(a: &(u32, f64), b: &(u32, f64)) -> Ordering {
    a.1.total_cmp(&b.1).then_with(|| a.0.cmp(&b.0))
}

#[inline]
fn hit_is_worse(a: (u32, f64), b: (u32, f64)) -> bool {
    a.1 > b.1 || (a.1 == b.1 && a.0 > b.0)
}

#[inline]
fn insert_sorted_asc(buf: &mut Vec<(u32, f64)>, item: (u32, f64)) {
    buf.push(item);
    let mut i = buf.len() - 1;
    while i > 0 && hit_is_worse(buf[i - 1], item) {
        buf[i] = buf[i - 1];
        i -= 1;
    }
    buf[i] = item;
}

#[inline]
fn replace_last_sorted_asc(buf: &mut [(u32, f64)], item: (u32, f64)) {
    let mut i = buf.len() - 1;
    while i > 0 && hit_is_worse(buf[i - 1], item) {
        buf[i] = buf[i - 1];
        i -= 1;
    }
    buf[i] = item;
}

#[inline]
fn heap_push_max(heap: &mut Vec<(u32, f64)>, item: (u32, f64)) {
    heap.push(item);
    let mut idx = heap.len() - 1;
    while idx > 0 {
        let parent = (idx - 1) >> 1;
        if hit_is_worse(heap[idx], heap[parent]) {
            heap.swap(idx, parent);
            idx = parent;
        } else {
            break;
        }
    }
}

#[inline]
fn heap_replace_root_max(heap: &mut [(u32, f64)], item: (u32, f64)) {
    heap[0] = item;
    let len = heap.len();
    let mut idx = 0_usize;
    loop {
        let left = (idx << 1) + 1;
        if left >= len {
            break;
        }
        let right = left + 1;
        let largest = if right < len && hit_is_worse(heap[right], heap[left]) {
            right
        } else {
            left
        };
        if hit_is_worse(heap[largest], heap[idx]) {
            heap.swap(idx, largest);
            idx = largest;
        } else {
            break;
        }
    }
}

#[inline]
fn longest_axis(pts: &[BuildPt]) -> usize {
    let mut min_v = pts[0].xyz;
    let mut max_v = pts[0].xyz;
    for p in &pts[1..] {
        for a in 0..3 {
            if p.xyz[a] < min_v[a] {
                min_v[a] = p.xyz[a];
            }
            if p.xyz[a] > max_v[a] {
                max_v[a] = p.xyz[a];
            }
        }
    }
    let sx = max_v[0] - min_v[0];
    let sy = max_v[1] - min_v[1];
    let sz = max_v[2] - min_v[2];
    if sx >= sy && sx >= sz {
        0
    } else if sy >= sz {
        1
    } else {
        2
    }
}

fn build_subtree_seq(pts: &mut [BuildPt], base_offset: u32, nodes: &mut Vec<KdNode>) {
    let len = pts.len();
    if len <= LEAF_SIZE {
        nodes.push(KdNode::leaf(base_offset, len as u32));
        return;
    }
    let axis = longest_axis(pts);
    let mid = len >> 1;
    pts.select_nth_unstable_by(mid, |a, b| a.xyz[axis].total_cmp(&b.xyz[axis]));
    let split_val = pts[mid].xyz[axis];

    let node_pos = nodes.len();
    nodes.push(KdNode::internal(axis as u8, split_val, 0));

    let (left, right) = pts.split_at_mut(mid);
    build_subtree_seq(left, base_offset, nodes);
    let right_idx = nodes.len() as u32;
    nodes[node_pos].payload = right_idx;
    build_subtree_seq(right, base_offset + mid as u32, nodes);
}

fn build_subtree_par(
    pts: &mut [BuildPt],
    base_offset: u32,
    depth: u32,
    max_par_depth: u32,
) -> Vec<KdNode> {
    let len = pts.len();
    if depth >= max_par_depth || len < PAR_WORK_THRESHOLD / 2 || len <= LEAF_SIZE {
        let mut nodes = Vec::with_capacity(((2 * len) / LEAF_SIZE).max(4));
        build_subtree_seq(pts, base_offset, &mut nodes);
        return nodes;
    }
    let axis = longest_axis(pts);
    let mid = len >> 1;
    pts.select_nth_unstable_by(mid, |a, b| a.xyz[axis].total_cmp(&b.xyz[axis]));
    let split_val = pts[mid].xyz[axis];
    let (left, right) = pts.split_at_mut(mid);

    let (mut left_nodes, mut right_nodes) = rayon::join(
        || build_subtree_par(left, base_offset, depth + 1, max_par_depth),
        || build_subtree_par(right, base_offset + mid as u32, depth + 1, max_par_depth),
    );

    let right_start = (1 + left_nodes.len()) as u32;
    for n in &mut left_nodes {
        if !n.is_leaf() {
            n.payload += 1;
        }
    }
    for n in &mut right_nodes {
        if !n.is_leaf() {
            n.payload += right_start;
        }
    }

    let mut merged = Vec::with_capacity(1 + left_nodes.len() + right_nodes.len());
    merged.push(KdNode::internal(axis as u8, split_val, right_start));
    merged.append(&mut left_nodes);
    merged.append(&mut right_nodes);
    merged
}

#[cfg(test)]
mod tests {
    use super::*;

    fn brute_nearest(coords: &[[f64; 3]], q: [f64; 3]) -> Option<(u32, f64)> {
        if coords.is_empty() {
            return None;
        }
        let mut min_d2 = f64::INFINITY;
        for &p in coords {
            let d2 = dist2_xyz(q, p);
            if d2 < min_d2 {
                min_d2 = d2;
            }
        }
        for (i, &p) in coords.iter().enumerate() {
            let d2 = dist2_xyz(q, p);
            if approx_eq_d2(d2, min_d2) {
                return Some((i as u32, d2));
            }
        }
        unreachable!()
    }

    fn brute_k_nearest(coords: &[[f64; 3]], q: [f64; 3], k: usize) -> Vec<(u32, f64)> {
        if k == 0 || coords.is_empty() {
            return Vec::new();
        }
        if k == 1 {
            return brute_nearest(coords, q).into_iter().collect();
        }
        let mut all: Vec<(u32, f64)> = coords
            .iter()
            .enumerate()
            .map(|(i, &p)| (i as u32, dist2_xyz(q, p)))
            .collect();
        all.sort_unstable_by(cmp_hit_asc);
        all.truncate(k);
        all
    }

    fn brute_within(coords: &[[f64; 3]], q: [f64; 3], max_chord2: f64) -> Vec<(u32, f64)> {
        let mut hits: Vec<(u32, f64)> = coords
            .iter()
            .enumerate()
            .filter_map(|(i, &p)| {
                let d2 = dist2_xyz(q, p);
                if d2 <= max_chord2 {
                    Some((i as u32, d2))
                } else {
                    None
                }
            })
            .collect();
        hits.sort_unstable_by(cmp_hit_asc);
        hits
    }

    #[test]
    fn kd_node_is_16_bytes_and_sphere_conversions_exact() {
        assert_eq!(core::mem::size_of::<KdNode>(), 16);
        assert_eq!(EARTH_RADIUS_M, 6_371_229.0);

        // Chord <-> great-circle arc roundtrip across [0, pi]
        for deg in [0.0_f64, 1.0e-5, 0.25, 10.0, 45.0, 90.0, 135.0, 179.5, 180.0] {
            let arc = deg.to_radians();
            let c2 = arc_rad_to_chord2(arc);
            let back = chord2_to_arc_rad(c2);
            assert!(
                (back - arc).abs() < 1.0e-14,
                "arc roundtrip drift at {deg} deg: {back} vs {arc}"
            );
            let m = arc * EARTH_RADIUS_M;
            assert!((unit_chord2_to_arc_m(arc_m_to_unit_chord2(m)) - m).abs() < 1.0e-7);
        }

        // Prime meridian & poles unit-norm check
        for (lat_d, lon_d) in [
            (90.0_f64, 0.0_f64),
            (90.0, 137.0),
            (-90.0, -45.0),
            (0.0, 0.0),
            (0.0, 360.0),
            (0.0, 180.0),
            (0.0, -180.0),
            (37.5, -122.4),
        ] {
            let p = latlon_to_unit_xyz(lat_d.to_radians(), lon_d.to_radians());
            let norm2 = p[0] * p[0] + p[1] * p[1] + p[2] * p[2];
            assert!((norm2 - 1.0).abs() < 1.0e-15);
        }
        assert!(
            dist2_xyz(
                latlon_to_unit_xyz(0.0, 0.0),
                latlon_to_unit_xyz(0.0, 2.0 * PI)
            ) < 1.0e-30
        );
    }

    #[test]
    fn kdtree_matches_bruteforce_across_poles_seam_duplicates_k_and_radius() {
        // Synthetic spherical dataset including:
        // - Exact North & South Pole duplicates at non-consecutive indices
        // - Prime-meridian 0/2pi duplicates & antimeridian ±pi points
        // - Regular lat-lon ring points with exact equidistant midpoints
        // - Pseudo-random scattered points (~400 pts total, fast brute-force O(N^2)!)
        let mut lats = Vec::new();
        let mut lons = Vec::new();
        // Pole & seam duplicates
        for &(la, lo) in &[
            (90.0_f64, 0.0_f64),
            (90.0, 90.0),
            (90.0, 180.0),
            (-90.0, 0.0),
            (-90.0, 270.0),
            (0.0, 0.0),
            (0.0, 360.0),
            (0.0, 180.0),
            (0.0, -180.0),
        ] {
            lats.push(la.to_radians());
            lons.push(lo.to_radians());
        }
        // Regular mesh (12 x 24 = 288 pts)
        for r in 0..12 {
            let la = (82.5 - 15.0 * (r as f64)).to_radians();
            for c in 0..24 {
                let lo = (15.0 * (c as f64)).to_radians();
                lats.push(la);
                lons.push(lo);
            }
        }
        // Scattered deterministic points (103 pts)
        let mut state = 0x1234_5678_9abc_def0_u64;
        let mut next_u01 = || -> f64 {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 11) as f64 * (1.0 / ((1_u64 << 53) as f64))
        };
        for _ in 0..103 {
            let z = 2.0 * next_u01() - 1.0;
            lats.push(z.asin());
            lons.push(2.0 * PI * next_u01());
        }

        let coords: Vec<[f64; 3]> = lats
            .iter()
            .zip(lons.iter())
            .map(|(&la, &lo)| latlon_to_unit_xyz(la, lo))
            .collect();
        let tree = SphereKdTree::build(&lats, &lons).unwrap();
        assert_eq!(tree.len(), coords.len());
        assert!(!tree.is_empty());

        // Verify exact point_xyz inverse lookup for every point
        for (i, &c) in coords.iter().enumerate() {
            assert_eq!(tree.point_xyz(i), c);
        }

        // Queries: exact poles, seam, antimeridian, cell midpoints (exact ties!), and random points
        let mut queries = vec![
            latlon_to_unit_xyz(90.0_f64.to_radians(), 45.0_f64.to_radians()),
            latlon_to_unit_xyz((-90.0_f64).to_radians(), 123.0_f64.to_radians()),
            latlon_to_unit_xyz(0.0, 0.0),
            latlon_to_unit_xyz(0.0, PI),
            latlon_to_unit_xyz(75.0_f64.to_radians(), 7.5_f64.to_radians()),
            latlon_to_unit_xyz(0.0, 7.5_f64.to_radians()),
            latlon_to_unit_xyz(0.0, (-7.5_f64).to_radians()),
        ];
        for _ in 0..40 {
            let z = 2.0 * next_u01() - 1.0;
            queries.push(latlon_to_unit_xyz(z.asin(), 2.0 * PI * next_u01()));
        }

        let mut scratch = KdScratch::new();
        let mut out = Vec::new();
        let mut out_unsorted = Vec::new();

        for &q in &queries {
            // 1. Exact nearest with lowest-index tie-breaker
            let got1 = tree.nearest(q, &mut scratch).unwrap();
            let want1 = brute_nearest(&coords, q).unwrap();
            assert_eq!(
                got1.0, want1.0,
                "nearest lowest-index tie mismatch: got={got1:?} vs want={want1:?}"
            );
            assert!(approx_eq_d2(got1.1, want1.1));

            // 2. k_nearest for k = 1, 2, 4, 8, 16, and k = 40 (> SMALL_K_SORTED_LIMIT heap path!)
            for k in [1_usize, 2, 4, 8, 16, 40] {
                tree.k_nearest(q, k, &mut scratch, &mut out);
                let want_k = brute_k_nearest(&coords, q, k);
                assert_eq!(out.len(), want_k.len());
                if k == 1 {
                    assert_eq!(out[0].0, want_k[0].0);
                } else {
                    for j in 0..k {
                        assert!(
                            approx_eq_d2(out[j].1, want_k[j].1),
                            "k={k} j={j} distance mismatch: got={:?} vs want={:?}",
                            out[j],
                            want_k[j]
                        );
                    }
                    // Strictly non-decreasing order
                    for w in out.windows(2) {
                        assert!(cmp_hit_asc(&w[0], &w[1]) != Ordering::Greater);
                    }
                }
            }

            // 3. Radius queries (sorted & unsorted)
            for deg in [0.0_f64, 5.0, 20.0, 45.0] {
                let r2 = arc_rad_to_chord2(deg.to_radians());
                tree.within_chord2(q, r2, &mut scratch, &mut out);
                tree.within_chord2_unsorted(q, r2, &mut scratch, &mut out_unsorted);
                let want_r = brute_within(&coords, q, r2);
                assert_eq!(out, want_r, "within_chord2 mismatch for deg={deg}");
                out_unsorted.sort_unstable_by(cmp_hit_asc);
                assert_eq!(out_unsorted, want_r);
            }
        }

        // 4. Empty tree & error validation
        let empty = SphereKdTree::build(&[], &[]).unwrap();
        assert!(empty.is_empty());
        assert_eq!(empty.nearest([1.0, 0.0, 0.0], &mut scratch), None);
        empty.k_nearest([1.0, 0.0, 0.0], 4, &mut scratch, &mut out);
        assert!(out.is_empty());
        assert!(SphereKdTree::build(&[0.0], &[0.0, 1.0]).is_err());
        assert!(SphereKdTree::build(&[f64::NAN], &[0.0]).is_err());
    }

    #[test]
    fn kdtree_parallel_build_matches_sequential_exact() {
        // Trigger parallel build (>= PAR_WORK_THRESHOLD = 16_384 points) with a tiny synthetic grid
        let nlat = 128_usize;
        let nlon = 144_usize;
        let mut lats = Vec::with_capacity(nlat * nlon);
        let mut lons = Vec::with_capacity(nlat * nlon);
        for r in 0..nlat {
            let la = (0.5 - (r as f64 + 0.5) / (nlat as f64)) * PI;
            for c in 0..nlon {
                lats.push(la);
                lons.push((c as f64) * (2.0 * PI / (nlon as f64)));
            }
        }
        let tree = SphereKdTree::build(&lats, &lons).unwrap();
        assert_eq!(tree.len(), nlat * nlon);

        let mut scratch = KdScratch::new();
        let mut out = Vec::new();
        // Every sampled point must recover itself with d2 == 0 and exact index
        for idx in (0..tree.len()).step_by(317) {
            let q = tree.point_xyz(idx);
            let (hit_idx, d2) = tree.nearest(q, &mut scratch).unwrap();
            assert_eq!(hit_idx as usize, idx);
            assert_eq!(d2, 0.0);
            tree.k_nearest(q, 4, &mut scratch, &mut out);
            assert_eq!(out.len(), 4);
            assert_eq!(out[0].0 as usize, idx);
        }
    }

    #[test]
    fn kdtree_nearest_tie_break_is_permutation_and_far_point_independent() {
        // Four candidates tied within TIE_MAX_ULPS of the true minimum (offsets 22, 12, 10, 0 ULPs)
        // plus optional unrelated far-away points that reshape the tree traversal order.
        let offsets = [22_u64, 12, 10, 0];
        let tied: Vec<[f64; 3]> = offsets
            .iter()
            .map(|&o| [f64::from_bits(1.0_f64.to_bits() + o).sqrt(), 0.0, 0.0])
            .collect();
        let far: Vec<[f64; 3]> = vec![
            [0.0, 0.0, -9.0],
            [0.0, 7.0, 0.0],
            [-6.0, 0.0, 0.0],
            [0.0, -5.0, 3.0],
        ];
        let q = [0.0, 0.0, 0.0];
        let mut scratch = KdScratch::new();

        let mut perm: Vec<usize> = (0..tied.len()).collect();
        let mut perms: Vec<Vec<usize>> = Vec::new();
        fn heap_permute(k: usize, a: &mut [usize], out: &mut Vec<Vec<usize>>) {
            if k == 1 {
                out.push(a.to_vec());
                return;
            }
            for i in 0..k {
                heap_permute(k - 1, a, out);
                if k % 2 == 0 {
                    a.swap(i, k - 1);
                } else {
                    a.swap(0, k - 1);
                }
            }
        }
        heap_permute(perm.len(), &mut perm, &mut perms);
        assert_eq!(perms.len(), 24);

        for p in &perms {
            for n_far in 0..=far.len() {
                for far_first in [false, true] {
                    let mut coords: Vec<[f64; 3]> = Vec::new();
                    if far_first {
                        coords.extend_from_slice(&far[..n_far]);
                    }
                    coords.extend(p.iter().map(|&i| tied[i]));
                    if !far_first {
                        coords.extend_from_slice(&far[..n_far]);
                    }
                    let tree = SphereKdTree::build_from_xyz(coords.clone()).unwrap();
                    let got = tree.nearest(q, &mut scratch).unwrap();
                    let want = brute_nearest(&coords, q).unwrap();
                    assert_eq!(
                        got.0, want.0,
                        "perm={p:?} n_far={n_far} far_first={far_first}: got={got:?} want={want:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn kdtree_nearest_ulp_chain_and_within_chord2_infinity() {
        // Construct exact 3-point ULP shadowing chain inside a single leaf (<= LEAF_SIZE = 16):
        // q = [0.0, 0.0, 0.0] (distances are simply x^2):
        // idx 0 (id=0): x = sqrt(1 + 18 ULP) -> visited first, shadows idx 1
        // idx 1 (id=1): x = sqrt(1 + 10 ULP) -> within 16 ULP of true min (idx 2)!
        // idx 2 (id=2): x = 1.0              -> true min; evicts idx 0 (> 16 ULP), MUST promote idx 1!
        let d2_c = f64::from_bits(1.0_f64.to_bits() + 10);
        let d2_a = f64::from_bits(1.0_f64.to_bits() + 18);
        let coords = vec![
            [d2_a.sqrt(), 0.0, 0.0],
            [d2_c.sqrt(), 0.0, 0.0],
            [1.0, 0.0, 0.0],
        ];
        let q = [0.0, 0.0, 0.0];
        let tree = SphereKdTree::build_from_xyz(coords.clone()).unwrap();
        let mut scratch = KdScratch::new();
        let got = tree.nearest(q, &mut scratch).unwrap();
        let want = brute_nearest(&coords, q).unwrap();
        assert_eq!(
            got.0, want.0,
            "3-point ULP chain must promote prev_min_idx=1 over id=2: got={got:?} vs want={want:?}"
        );
        assert_eq!(got.0, 1);

        // Verify within_chord2(f64::INFINITY) returns ALL points (including antipodes), while
        // NaN and negative radii return empty.
        let mut out = Vec::new();
        let sphere_pts = vec![
            latlon_to_unit_xyz(0.3, 0.7),
            latlon_to_unit_xyz(-0.3, 0.7 + PI), // antipode
            latlon_to_unit_xyz(0.5 * PI, 0.0),
            latlon_to_unit_xyz(-0.5 * PI, 0.0),
        ];
        let stree = SphereKdTree::build_from_xyz(sphere_pts.clone()).unwrap();
        stree.within_chord2(sphere_pts[0], f64::INFINITY, &mut scratch, &mut out);
        assert_eq!(out.len(), sphere_pts.len());
        stree.within_chord2(sphere_pts[0], f64::NAN, &mut scratch, &mut out);
        assert!(out.is_empty());
        stree.within_chord2(sphere_pts[0], -1.0, &mut scratch, &mut out);
        assert!(out.is_empty());

        for bad_q in [
            [f64::NAN, 0.0, 0.0],
            [0.0, f64::NAN, 0.0],
            [0.0, 0.0, f64::INFINITY],
            [f64::NEG_INFINITY, 0.0, 0.0],
        ] {
            assert!(stree.nearest(bad_q, &mut scratch).is_none());
            stree.k_nearest(bad_q, 1, &mut scratch, &mut out);
            assert!(out.is_empty());
            stree.k_nearest(bad_q, 3, &mut scratch, &mut out);
            assert!(out.is_empty());
            stree.within_chord2(bad_q, f64::INFINITY, &mut scratch, &mut out);
            assert!(out.is_empty());
        }
    }

    #[test]
    fn ellipsoid_xyz_and_stable_kdtree_tie_breaking() {
        let a = 6_378_137.0_f64;
        let b = 6_356_752.314_245_179_f64;
        let lat = 45.0_f64.to_radians();
        let lon = 12.0_f64.to_radians();
        let p_sph = latlon_to_figure_xyz(lat, lon, EARTH_RADIUS_M, EARTH_RADIUS_M);
        assert_eq!(p_sph, latlon_to_unit_xyz(lat, lon));
        let p_ell = latlon_to_figure_xyz(lat, lon, a, b);
        assert!((p_ell[0] - p_sph[0]).abs() > 1.0e-4);
        assert!((p_ell[2] - p_sph[2]).abs() > 1.0e-4);

        let arc_lon = |d_m: f64| 2.0 * (d_m / (2.0 * EARTH_RADIUS_M)).asin();
        let lats = [0.0, 0.0, 0.0, 0.0];
        let lons = [
            arc_lon(1_000.4),
            arc_lon(-1_000.5),
            arc_lon(1_000.0),
            arc_lon(2_000.0),
        ];
        let tree = SphereKdTree::build(&lats, &lons).unwrap();
        let q = latlon_to_unit_xyz(0.0, 0.0);
        let mut scratch = KdScratch::new();
        let mut out = Vec::new();

        // Within tol = 1.0 m of nearest (idx 2 at 1000.0 m), indices 0, 1, 2 tie -> lowest index 0 wins.
        tree.k_nearest_stable(q, 1, 1.0, &mut scratch, &mut out);
        assert_eq!(out.iter().map(|h| h.0).collect::<Vec<_>>(), vec![0, 1, 2]);

        tree.within_radius_stable(q, 1_000.0, 1.0, &mut scratch, &mut out);
        assert_eq!(out.iter().map(|h| h.0).collect::<Vec<_>>(), vec![0, 1, 2]);

        tree.within_radius_stable(q, 1_000.0, 0.0, &mut scratch, &mut out);
        assert_eq!(out.iter().map(|h| h.0).collect::<Vec<_>>(), vec![2]);

        // nearest_stable must match k_nearest_stable(q, 1, tol)[0] across tol == 0 and tol > 0,
        // and single-pass k_nearest_stable must match brute-force tolerance-grouped ordering.
        assert_eq!(tree.nearest_stable(q, 1.0, &mut scratch).unwrap().0, 0);
        assert_eq!(tree.nearest_stable(q, 0.0, &mut scratch).unwrap().0, 2);

        let mut rng_lats = Vec::new();
        let mut rng_lons = Vec::new();
        let mut s = 123_456_789_u64;
        for i in 0..80_usize {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
            let lat_r = if i % 5 == 0 {
                0.0
            } else {
                (((s >> 32) as f64) / (u32::MAX as f64) - 0.5) * 0.02
            };
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
            let lon_r = if i % 7 == 0 {
                arc_lon(500.0)
            } else {
                (((s >> 32) as f64) / (u32::MAX as f64) - 0.5) * 0.02
            };
            rng_lats.push(lat_r);
            rng_lons.push(lon_r);
        }
        let rtree = SphereKdTree::build(&rng_lats, &rng_lons).unwrap();
        let rq = latlon_to_unit_xyz(0.0001, -0.0002);
        let mut all_hits: Vec<(u32, f64)> = rng_lats
            .iter()
            .zip(rng_lons.iter())
            .enumerate()
            .map(|(idx, (&la, &lo))| (idx as u32, dist2_xyz(rq, latlon_to_unit_xyz(la, lo))))
            .collect();
        all_hits.sort_unstable_by(cmp_hit_asc);
        for tol in [0.0_f64, 500.0] {
            let mut brute = all_hits.clone();
            order_as_near_chord2(&mut brute, tol);
            assert_eq!(
                rtree.nearest_stable(rq, tol, &mut scratch).unwrap().0,
                brute[0].0
            );
            for k in [1_usize, 4, 20, 40] {
                rtree.k_nearest_stable(rq, k, tol, &mut scratch, &mut out);
                let lim_m = unit_chord2_to_chord_m(brute[(k - 1).min(brute.len() - 1)].1) + tol;
                let got_ids: Vec<u32> = out.iter().map(|h| h.0).collect();
                assert!(got_ids.len() >= k);
                assert_eq!(
                    got_ids[..k],
                    brute[..k].iter().map(|h| h.0).collect::<Vec<_>>()[..]
                );
                for &(_, d2) in &out {
                    assert!(unit_chord2_to_chord_m(d2) <= lim_m + 1.0e-6);
                }
            }
        }
    }

    #[test]
    fn kdtree_stable_tie_check_across_distance_scales() {
        let arc_lon = |d_m: f64| 2.0 * (d_m / (2.0 * EARTH_RADIUS_M)).asin();
        let mut scratch = KdScratch::new();
        let mut out = Vec::new();

        // Check zero, 1 km, 100 km, and ~10,000 km scales with tol_m = 1.0 m.
        for &base_m in &[0.0_f64, 1_000.0, 100_000.0, 10_000_000.0] {
            let lats = [0.0, 0.0, 0.0];
            let lons = [
                arc_lon(base_m + 0.8),
                arc_lon(base_m),
                arc_lon(base_m + 1.5),
            ];
            let tree = SphereKdTree::build(&lats, &lons).unwrap();
            let q = latlon_to_unit_xyz(0.0, 0.0);
            tree.k_nearest_stable(q, 2, 1.0, &mut scratch, &mut out);
            assert_eq!(
                out.iter().map(|h| h.0).collect::<Vec<_>>(),
                vec![0, 1],
                "scale base_m={base_m} failed exact tolerance grouping"
            );

            // Confirm maybe_within_chord_tol agrees with exact chord difference.
            let tol_u = 1.0 / EARTH_RADIUS_M;
            let tol_eff = tol_u + 1.0e-11 * (1.0 + tol_u);
            let tol_eff_sq = tol_eff * tol_eff;
            let d_near = dist2_xyz(q, latlon_to_unit_xyz(0.0, arc_lon(base_m)));
            let d_tie = dist2_xyz(q, latlon_to_unit_xyz(0.0, arc_lon(base_m + 0.8)));
            let d_far = dist2_xyz(q, latlon_to_unit_xyz(0.0, arc_lon(base_m + 1.5)));
            assert!(maybe_within_chord_tol(d_near, d_tie, tol_eff_sq));
            assert!(!maybe_within_chord_tol(d_near, d_far, tol_eff_sq));
        }
    }

    #[test]
    fn custom_planet_radius_chord_arc_and_stable_queries() {
        const MARS_RADIUS_M: f64 = 3_389_500.0;
        let d_m = 40_000.0_f64;

        // Chord and arc conversions round-trip on Mars and scale monotonically with 1/R^2.
        let c2_mars = chord_m_to_unit_chord2_with_radius(d_m, MARS_RADIUS_M);
        let c2_earth = chord_m_to_unit_chord2(d_m);
        assert!((unit_chord2_to_chord_m_with_radius(c2_mars, MARS_RADIUS_M) - d_m).abs() < 1.0e-9);
        let expected_ratio = (EARTH_RADIUS_M / MARS_RADIUS_M).powi(2);
        assert!(((c2_mars / c2_earth) - expected_ratio).abs() < 1.0e-12);

        let a2_mars = arc_m_to_unit_chord2_with_radius(d_m, MARS_RADIUS_M);
        assert!((unit_chord2_to_arc_m_with_radius(a2_mars, MARS_RADIUS_M) - d_m).abs() < 1.0e-9);

        // Two points separated by 1.2 m on Earth (~0.64 m on Mars):
        // With tol_m = 1.0 m, they tie on Mars (pick lower index 0) but do not tie on Earth (pick 1).
        let base_lon = 1_000.0_f64 / MARS_RADIUS_M;
        let delta_lon = 0.64_f64 / MARS_RADIUS_M; // ~1.20 m on Earth, ~0.64 m on Mars
        let lats = [0.0, 0.0];
        let lons = [base_lon + delta_lon, base_lon];
        let tree = SphereKdTree::build(&lats, &lons).unwrap();
        let q = latlon_to_unit_xyz(0.0, 0.0);
        let mut scratch = KdScratch::new();
        let mut out = Vec::new();

        let earth_hit = tree.nearest_stable(q, 1.0, &mut scratch).unwrap();
        let mars_hit = tree
            .nearest_stable_with_radius(q, 1.0, MARS_RADIUS_M, &mut scratch)
            .unwrap();
        assert_eq!(earth_hit.0, 1);
        assert_eq!(mars_hit.0, 0);

        tree.k_nearest_stable(q, 1, 1.0, &mut scratch, &mut out);
        assert_eq!(out[0].0, 1);
        tree.k_nearest_stable_with_radius(q, 1, 1.0, MARS_RADIUS_M, &mut scratch, &mut out);
        assert_eq!(out[0].0, 0);

        // within_radius_stable_with_radius: 0.5 deg (~29.6 km on Mars, ~55.6 km on Earth)
        // with 40 km cutoff finds the point on Mars but not on Earth.
        let half_deg = 0.5_f64.to_radians();
        let tree_grid = SphereKdTree::build(&[0.0], &[half_deg]).unwrap();
        tree_grid.within_radius_stable(q, 40_000.0, 0.0, &mut scratch, &mut out);
        assert!(out.is_empty());
        tree_grid.within_radius_stable_with_radius(
            q,
            40_000.0,
            0.0,
            MARS_RADIUS_M,
            &mut scratch,
            &mut out,
        );
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].0, 0);
    }
}
