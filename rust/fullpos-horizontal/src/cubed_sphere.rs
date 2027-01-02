//! 6-panel gnomonic Cubed-Sphere grid geometry (`"equiangular"` FV3/GEOS and
//! `"equidistant"` Sadourny), exact spherical cell areas (`4 * pi * R^2`),
//! watertight 6-panel dual mesh connectivity, and exact spherical conservative CSR
//! remapping (`CubedSphere <-> CubedSphere / Gaussian / RegularLatLon / Healpix`).

use std::sync::{Arc, OnceLock};

use fullpos_core::constants::RAD2DEG;
use fullpos_core::streaming::{
    par_chunks_mut, par_chunks_mut_2, par_for_each_vec, par_map_collect,
};
use fullpos_core::{runtime_config, FullposError, HealpixGridSpec, HealpixOrder, Result};

use crate::conservative::{
    append_csr_slab, build_row_tiled_csr, chunks_to_csr, csr_slab_budget_bytes,
    finalize_csr_weights, poly_lon_z_vs_healpix_pixel_area, precompute_healpix_target_geoms,
    AreaSpec, ConservativeGrid, RingGridDesc, RingLonSpec,
};
use crate::fe::FeMesh;
use crate::plan::{should_parallelize, BoundedLruCache, Fingerprint};
use crate::spatial::{cross3, dot3, normalize3_or, unit_xyz_to_latlon_rad, wrap_lon_deg_0_360};
use crate::weights::CsrWeights;

const PI: f64 = core::f64::consts::PI;
const TWO_PI: f64 = 2.0 * PI;
#[cfg(test)]
const HALF_PI: f64 = 0.5 * PI;
const FRAC_PI_4: f64 = core::f64::consts::FRAC_PI_4;

/// Gnomonic cubed-sphere grid spacing layout.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CubedSphereLayout {
    /// Equiangular gnomonic projection (`X = tan(alpha)`, `alpha in [-pi/4, pi/4]`, FV3 / GEOS).
    Equiangular,
    /// Equidistant gnomonic projection (`X in [-1, 1]`, Sadourny 1972).
    Equidistant,
}

impl CubedSphereLayout {
    /// Parse a cubed-sphere layout string (`"equiangular"` or `"equidistant"`).
    pub fn parse(raw: &str) -> Result<Self> {
        match raw.trim().to_ascii_lowercase().replace('-', "_").as_str() {
            "equiangular" | "gnomonic_equiangular" | "fv3" | "geos" => Ok(Self::Equiangular),
            "equidistant" | "gnomonic_equidistant" | "sadourny" => Ok(Self::Equidistant),
            other => Err(FullposError::InvalidArgument(format!(
                "unsupported cubed-sphere layout {other:?} (expected 'equiangular' or 'equidistant')"
            ))),
        }
    }

    /// Canonical lowercase layout name.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Equiangular => "equiangular",
            Self::Equidistant => "equidistant",
        }
    }
}

/// Specification of a `6 * N * N` global gnomonic cubed-sphere grid (`C<N>`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CubedSphereSpec {
    /// Number of cells per panel edge (`N >= 1`).
    pub n: usize,
    /// Gnomonic spacing layout (`Equiangular` or `Equidistant`).
    pub layout: CubedSphereLayout,
    /// Earth radius \[m\] used for `cell_areas_m2` (default `RA = 6_371_229.0 m`).
    pub earth_radius: f64,
}

/// Precomputed center/corner coordinates and exact spherical cell areas for a `C<N>` grid.
#[derive(Debug, Clone)]
pub struct CubedSphereGeometry {
    pub n: usize,
    pub layout: CubedSphereLayout,
    pub earth_radius: f64,
    /// Center latitudes \[deg\] in `[-90, 90]`, row-major `(6, n, n)`.
    pub lats_deg: Vec<f64>,
    /// Center longitudes \[deg\] in `[0, 360)`, row-major `(6, n, n)`.
    pub lons_deg: Vec<f64>,
    /// Center latitudes \[rad\] in `[-pi/2, pi/2]`, row-major `(6, n, n)`.
    pub lats_rad: Vec<f64>,
    /// Center longitudes \[rad\] in `[0, 2*pi)`, row-major `(6, n, n)`.
    pub lons_rad: Vec<f64>,
    /// Corner latitudes \[deg\] in `[-90, 90]`, row-major `(6, n + 1, n + 1)`.
    pub corner_lats_deg: Vec<f64>,
    /// Corner longitudes \[deg\] in `[0, 360)`, row-major `(6, n + 1, n + 1)`.
    pub corner_lons_deg: Vec<f64>,
    /// Corner latitudes \[rad\] in `[-pi/2, pi/2]`, row-major `(6, n + 1, n + 1)`.
    pub corner_lats_rad: Vec<f64>,
    /// Corner longitudes \[rad\] in `[0, 2*pi)`, row-major `(6, n + 1, n + 1)`.
    pub corner_lons_rad: Vec<f64>,
    /// Exact spherical cell solid angles \[steradians\], row-major `(6, n, n)`, sum = `4*pi`.
    pub cell_areas_sr: Vec<f64>,
    /// Exact spherical cell areas [m^2], row-major `(6, n, n)`, sum = `4*pi*R^2`.
    pub cell_areas_m2: Vec<f64>,
}

/// Right-handed orthonormal `(u, v, w)` bases for the 6 cube panels (`u x v == w`).
#[derive(Debug, Clone, Copy)]
struct FaceBasis {
    u: [f64; 3],
    v: [f64; 3],
    w: [f64; 3],
}

const FACE_BASES: [FaceBasis; 6] = [
    // Panel 0: +X (lon = 0, lat = 0)
    FaceBasis {
        u: [0.0, 1.0, 0.0],
        v: [0.0, 0.0, 1.0],
        w: [1.0, 0.0, 0.0],
    },
    // Panel 1: +Y (lon = 90E, lat = 0)
    FaceBasis {
        u: [-1.0, 0.0, 0.0],
        v: [0.0, 0.0, 1.0],
        w: [0.0, 1.0, 0.0],
    },
    // Panel 2: -X (lon = 180, lat = 0)
    FaceBasis {
        u: [0.0, -1.0, 0.0],
        v: [0.0, 0.0, 1.0],
        w: [-1.0, 0.0, 0.0],
    },
    // Panel 3: -Y (lon = 270E, lat = 0)
    FaceBasis {
        u: [1.0, 0.0, 0.0],
        v: [0.0, 0.0, 1.0],
        w: [0.0, -1.0, 0.0],
    },
    // Panel 4: +Z (North Pole)
    FaceBasis {
        u: [0.0, 1.0, 0.0],
        v: [-1.0, 0.0, 0.0],
        w: [0.0, 0.0, 1.0],
    },
    // Panel 5: -Z (South Pole)
    FaceBasis {
        u: [0.0, 1.0, 0.0],
        v: [1.0, 0.0, 0.0],
        w: [0.0, 0.0, -1.0],
    },
];

#[inline(always)]
fn norm3(a: [f64; 3]) -> [f64; 3] {
    normalize3_or(a, [0.0, 0.0, 1.0])
}

#[inline]
fn gnomonic_1d_coord(s: f64, layout: CubedSphereLayout) -> f64 {
    match layout {
        CubedSphereLayout::Equiangular => (FRAC_PI_4 * s).tan(),
        CubedSphereLayout::Equidistant => s,
    }
}

#[inline]
fn gnomonic_1d_axes(n: usize, layout: CubedSphereLayout) -> (Vec<f64>, Vec<f64>) {
    let inv_n = 1.0 / (n as f64);
    let mut edges = Vec::with_capacity(n + 1);
    for k in 0..=n {
        let s = -1.0 + 2.0 * (k as f64) * inv_n;
        edges.push(gnomonic_1d_coord(s, layout));
    }
    edges[0] = -1.0;
    edges[n] = 1.0;

    let mut centers = Vec::with_capacity(n);
    for k in 0..n {
        let s = -1.0 + 2.0 * ((k as f64) + 0.5) * inv_n;
        centers.push(gnomonic_1d_coord(s, layout));
    }
    (centers, edges)
}

#[inline]
fn panel_xy_to_xyz(panel: usize, x: f64, y: f64) -> [f64; 3] {
    let b = FACE_BASES[panel];
    norm3([
        b.w[0] + x * b.u[0] + y * b.v[0],
        b.w[1] + x * b.u[1] + y * b.v[1],
        b.w[2] + x * b.u[2] + y * b.v[2],
    ])
}

/// Exact analytical solid angle \[steradians\] of gnomonic rectangle `[x0, x1] x [y0, y1]`.
#[inline]
fn gnomonic_rect_area_sr(x0: f64, x1: f64, y0: f64, y1: f64) -> f64 {
    #[inline]
    fn corner_f(x: f64, y: f64) -> f64 {
        (x * y / (1.0 + x * x + y * y).sqrt()).atan()
    }
    (corner_f(x1, y1) - corner_f(x0, y1) - corner_f(x1, y0) + corner_f(x0, y0)).max(0.0)
}

impl CubedSphereSpec {
    /// Create and validate a cubed-sphere specification (`n >= 1`, finite positive `earth_radius`).
    pub fn new(n: usize, layout: CubedSphereLayout, earth_radius: f64) -> Result<Self> {
        if n == 0 {
            return Err(FullposError::InvalidGrid(
                "cubed-sphere resolution n must be >= 1".to_string(),
            ));
        }
        let npoints = 6_usize
            .checked_mul(n)
            .and_then(|v| v.checked_mul(n))
            .ok_or_else(|| {
                FullposError::InvalidGrid("cubed-sphere npoints overflow".to_string())
            })?;
        if u32::try_from(npoints).is_err() {
            return Err(FullposError::InvalidGrid(
                "cubed-sphere npoints exceeds u32::MAX".to_string(),
            ));
        }
        if !earth_radius.is_finite() || earth_radius <= 0.0 {
            return Err(FullposError::InvalidArgument(
                "cubed-sphere earth_radius must be positive and finite".to_string(),
            ));
        }
        Ok(Self {
            n,
            layout,
            earth_radius,
        })
    }

    /// Total number of cells (`6 * n * n`).
    #[inline]
    pub const fn npoints(&self) -> usize {
        6 * self.n * self.n
    }

    #[inline]
    pub(crate) fn fingerprint(&self) -> Fingerprint {
        let mut h1 = 0x517c_c1b7_2722_0a95_u64;
        let mut h2 = 0x9e37_79b9_7f4a_7c15_u64;
        let mix = |h1: &mut u64, h2: &mut u64, v: u64| {
            *h1 = h1.rotate_left(13).wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ v;
            *h2 = h2
                .rotate_left(7)
                .wrapping_add(v.wrapping_mul(0xbf58_476d_1ce4_e5b9));
        };
        mix(&mut h1, &mut h2, 0x4353_5048_u64);
        mix(&mut h1, &mut h2, self.n as u64);
        mix(&mut h1, &mut h2, self.layout as u64);
        mix(&mut h1, &mut h2, self.earth_radius.to_bits());
        Fingerprint(h1, h2)
    }

    /// Compute exact center coordinates `(6, n, n)`, corner coordinates `(6, n+1, n+1)`,
    /// and exact analytical spherical cell areas [steradians and m^2] in parallel with zero `unsafe`.
    pub fn geometry(&self) -> Result<CubedSphereGeometry> {
        let n = self.n;
        let np = n + 1;
        let panel_cells = n * n;
        let panel_corners = np * np;
        let total_cells = 6 * panel_cells;
        let total_corners = 6 * panel_corners;
        let (ctr_1d, edge_1d) = gnomonic_1d_axes(n, self.layout);
        let r2 = self.earth_radius * self.earth_radius;

        let mut lats_deg = vec![0.0_f64; total_cells];
        let mut lons_deg = vec![0.0_f64; total_cells];
        let mut lats_rad = vec![0.0_f64; total_cells];
        let mut lons_rad = vec![0.0_f64; total_cells];
        let mut cell_areas_sr = vec![0.0_f64; total_cells];
        let mut cell_areas_m2 = vec![0.0_f64; total_cells];

        let mut corner_lats_deg = vec![0.0_f64; total_corners];
        let mut corner_lons_deg = vec![0.0_f64; total_corners];
        let mut corner_lats_rad = vec![0.0_f64; total_corners];
        let mut corner_lons_rad = vec![0.0_f64; total_corners];

        let eval_cell_panel = |p: usize,
                               la_d: &mut [f64],
                               lo_d: &mut [f64],
                               la_r: &mut [f64],
                               lo_r: &mut [f64],
                               ar_sr: &mut [f64],
                               ar_m2: &mut [f64]| {
            for j in 0..n {
                let y = ctr_1d[j];
                let y0 = edge_1d[j];
                let y1 = edge_1d[j + 1];
                let row = j * n;
                for i in 0..n {
                    let x = ctr_1d[i];
                    let x0 = edge_1d[i];
                    let x1 = edge_1d[i + 1];
                    let (lat_r, lon_r) = unit_xyz_to_latlon_rad(panel_xy_to_xyz(p, x, y));
                    let a_sr = gnomonic_rect_area_sr(x0, x1, y0, y1);
                    let idx = row + i;
                    la_r[idx] = lat_r;
                    lo_r[idx] = lon_r;
                    la_d[idx] = lat_r * RAD2DEG;
                    lo_d[idx] = wrap_lon_deg_0_360(lon_r * RAD2DEG);
                    ar_sr[idx] = a_sr;
                    ar_m2[idx] = a_sr * r2;
                }
            }
        };

        let eval_corner_panel =
            |p: usize, la_d: &mut [f64], lo_d: &mut [f64], la_r: &mut [f64], lo_r: &mut [f64]| {
                for (j, &y) in edge_1d.iter().enumerate() {
                    let row = j * np;
                    for (i, &x) in edge_1d.iter().enumerate() {
                        let (lat_r, lon_r) = unit_xyz_to_latlon_rad(panel_xy_to_xyz(p, x, y));
                        let idx = row + i;
                        la_r[idx] = lat_r;
                        lo_r[idx] = lon_r;
                        la_d[idx] = lat_r * RAD2DEG;
                        lo_d[idx] = wrap_lon_deg_0_360(lon_r * RAD2DEG);
                    }
                }
            };

        if should_parallelize(total_cells) {
            let cell_jobs: Vec<_> = lats_deg
                .chunks_mut(panel_cells)
                .zip(lons_deg.chunks_mut(panel_cells))
                .zip(lats_rad.chunks_mut(panel_cells))
                .zip(lons_rad.chunks_mut(panel_cells))
                .zip(cell_areas_sr.chunks_mut(panel_cells))
                .zip(cell_areas_m2.chunks_mut(panel_cells))
                .enumerate()
                .collect();
            par_for_each_vec(
                cell_jobs,
                true,
                |(p, (((((la_d, lo_d), la_r), lo_r), ar_sr), ar_m2))| {
                    eval_cell_panel(p, la_d, lo_d, la_r, lo_r, ar_sr, ar_m2);
                },
            );

            let corner_jobs: Vec<_> = corner_lats_deg
                .chunks_mut(panel_corners)
                .zip(corner_lons_deg.chunks_mut(panel_corners))
                .zip(corner_lats_rad.chunks_mut(panel_corners))
                .zip(corner_lons_rad.chunks_mut(panel_corners))
                .enumerate()
                .collect();
            par_for_each_vec(corner_jobs, true, |(p, (((la_d, lo_d), la_r), lo_r))| {
                eval_corner_panel(p, la_d, lo_d, la_r, lo_r);
            });
        } else {
            for p in 0..6 {
                let c0 = p * panel_cells;
                let c1 = c0 + panel_cells;
                eval_cell_panel(
                    p,
                    &mut lats_deg[c0..c1],
                    &mut lons_deg[c0..c1],
                    &mut lats_rad[c0..c1],
                    &mut lons_rad[c0..c1],
                    &mut cell_areas_sr[c0..c1],
                    &mut cell_areas_m2[c0..c1],
                );
                let v0 = p * panel_corners;
                let v1 = v0 + panel_corners;
                eval_corner_panel(
                    p,
                    &mut corner_lats_deg[v0..v1],
                    &mut corner_lons_deg[v0..v1],
                    &mut corner_lats_rad[v0..v1],
                    &mut corner_lons_rad[v0..v1],
                );
            }
        }

        Ok(CubedSphereGeometry {
            n,
            layout: self.layout,
            earth_radius: self.earth_radius,
            lats_deg,
            lons_deg,
            lats_rad,
            lons_rad,
            corner_lats_deg,
            corner_lons_deg,
            corner_lats_rad,
            corner_lons_rad,
            cell_areas_sr,
            cell_areas_m2,
        })
    }

    /// Compute only exact spherical cell solid angles \[steradians\] of length `6 * n * n`.
    pub fn cell_areas_sr(&self) -> Vec<f64> {
        let n = self.n;
        let panel_cells = n * n;
        let (_, edge_1d) = gnomonic_1d_axes(n, self.layout);
        let mut single_panel = vec![0.0_f64; panel_cells];
        if should_parallelize(panel_cells) {
            par_chunks_mut(&mut single_panel, n, true, |start, row| {
                let j = start / n;
                let y0 = edge_1d[j];
                let y1 = edge_1d[j + 1];
                for i in 0..n {
                    row[i] = gnomonic_rect_area_sr(edge_1d[i], edge_1d[i + 1], y0, y1);
                }
            });
        } else {
            for j in 0..n {
                let y0 = edge_1d[j];
                let y1 = edge_1d[j + 1];
                let off = j * n;
                for i in 0..n {
                    single_panel[off + i] =
                        gnomonic_rect_area_sr(edge_1d[i], edge_1d[i + 1], y0, y1);
                }
            }
        }
        let mut all = Vec::with_capacity(6 * panel_cells);
        for _ in 0..6 {
            all.extend_from_slice(&single_panel);
        }
        all
    }

    /// Compute only center `(lats_rad, lons_rad)` of length `6 * n * n`.
    pub fn center_latlon_rad(&self) -> (Vec<f64>, Vec<f64>) {
        let n = self.n;
        let panel_cells = n * n;
        let total = 6 * panel_cells;
        let (ctr_1d, _) = gnomonic_1d_axes(n, self.layout);
        let mut lats = vec![0.0_f64; total];
        let mut lons = vec![0.0_f64; total];

        let eval_panel = |p: usize, la: &mut [f64], lo: &mut [f64]| {
            for j in 0..n {
                let y = ctr_1d[j];
                let off = j * n;
                for i in 0..n {
                    let (lat_r, lon_r) = unit_xyz_to_latlon_rad(panel_xy_to_xyz(p, ctr_1d[i], y));
                    la[off + i] = lat_r;
                    lo[off + i] = lon_r;
                }
            }
        };

        par_chunks_mut_2(
            &mut lats,
            &mut lons,
            panel_cells,
            should_parallelize(total),
            |start, la, lo| eval_panel(start / panel_cells, la, lo),
        );
        (lats, lons)
    }

    /// Build watertight 6-panel dual mesh connectivity `(offsets, vertices)` in CSR format
    /// over the `6 * n * n` cell centers (`FeConnectivity::Mixed`).
    ///
    /// Contains:
    /// - `6 * (n - 1)^2` interior panel quads,
    /// - `12 * (n - 1)` edge-bridging quads across all 12 cube edges, and
    /// - `8` corner triangles closing all 8 cube vertices.
    ///
    /// Every face is strictly counter-clockwise when viewed from outside the unit sphere,
    /// forming a closed 2-manifold (`V - E + F = 2`) with zero gaps for every `n >= 1`.
    pub fn dual_connectivity(&self) -> Result<(Vec<u32>, Vec<u32>)> {
        let n = self.n;
        let n_interior_quads = 6 * (n - 1) * (n - 1);
        let n_edge_quads = 12 * (n - 1);
        let n_corner_tris = 8_usize;
        let n_cells = n_interior_quads + n_edge_quads + n_corner_tris;
        let n_verts = 4 * (n_interior_quads + n_edge_quads) + 3 * n_corner_tris;

        let mut offsets = Vec::with_capacity(n_cells + 1);
        let mut vertices = Vec::with_capacity(n_verts);
        offsets.push(0_u32);

        let cell_idx = |p: usize, j: usize, i: usize| -> u32 { (p * n * n + j * n + i) as u32 };

        // 1. Interior panel quads
        if n > 1 {
            for p in 0..6 {
                for j in 0..(n - 1) {
                    for i in 0..(n - 1) {
                        vertices.extend_from_slice(&[
                            cell_idx(p, j, i),
                            cell_idx(p, j, i + 1),
                            cell_idx(p, j + 1, i + 1),
                            cell_idx(p, j + 1, i),
                        ]);
                        offsets.push(vertices.len() as u32);
                    }
                }
            }
        }

        // Helper mapping an interior point near a cube boundary onto `(panel, j, i)` cell index.
        let cube_point_to_cell = |p: usize, pt: [f64; 3]| -> u32 {
            let b = FACE_BASES[p];
            let x = dot3(pt, b.u);
            let y = dot3(pt, b.v);
            let i = ((0.5 * (x + 1.0)) * (n as f64))
                .floor()
                .clamp(0.0, (n - 1) as f64) as usize;
            let j = ((0.5 * (y + 1.0)) * (n as f64))
                .floor()
                .clamp(0.0, (n - 1) as f64) as usize;
            cell_idx(p, j, i)
        };

        // 2. 12 cube edges (derived directly from cube geometry so orientation is exact)
        if n > 1 {
            let delta = 0.5 / (n as f64);
            let edge_configs = cube_edges();
            for (pa, pb, mid, tangent) in edge_configs {
                let wa = FACE_BASES[pa].w;
                let wb = FACE_BASES[pb].w;
                let mut a_cells = Vec::with_capacity(n);
                let mut b_cells = Vec::with_capacity(n);
                for k in 0..n {
                    let s = -1.0 + 2.0 * ((k as f64) + 0.5) / (n as f64);
                    let pt_a = [
                        mid[0] - delta * wb[0] + s * tangent[0],
                        mid[1] - delta * wb[1] + s * tangent[1],
                        mid[2] - delta * wb[2] + s * tangent[2],
                    ];
                    let pt_b = [
                        mid[0] - delta * wa[0] + s * tangent[0],
                        mid[1] - delta * wa[1] + s * tangent[1],
                        mid[2] - delta * wa[2] + s * tangent[2],
                    ];
                    a_cells.push(cube_point_to_cell(pa, pt_a));
                    b_cells.push(cube_point_to_cell(pb, pt_b));
                }
                for (aw, bw) in a_cells.windows(2).zip(b_cells.windows(2)) {
                    vertices.extend_from_slice(&[aw[0], bw[0], bw[1], aw[1]]);
                    offsets.push(vertices.len() as u32);
                }
            }
        }

        // 3. 8 cube corners (3 adjacent panel corner cells -> CCW spherical triangle)
        for sx in [-1.0_f64, 1.0_f64] {
            for sy in [-1.0_f64, 1.0_f64] {
                for sz in [-1.0_f64, 1.0_f64] {
                    let corner = [sx, sy, sz];
                    let mut tri = [0_u32; 3];
                    let mut tri_xyz = [[0.0_f64; 3]; 3];
                    let mut count = 0_usize;
                    for (p, b) in FACE_BASES.iter().enumerate() {
                        if dot3(corner, b.w) > 0.5 {
                            let i = if dot3(corner, b.u) > 0.0 { n - 1 } else { 0 };
                            let j = if dot3(corner, b.v) > 0.0 { n - 1 } else { 0 };
                            tri[count] = cell_idx(p, j, i);
                            let x = -1.0 + 2.0 * ((i as f64) + 0.5) / (n as f64);
                            let y = -1.0 + 2.0 * ((j as f64) + 0.5) / (n as f64);
                            tri_xyz[count] = norm3([
                                b.w[0] + x * b.u[0] + y * b.v[0],
                                b.w[1] + x * b.u[1] + y * b.v[1],
                                b.w[2] + x * b.u[2] + y * b.v[2],
                            ]);
                            count += 1;
                        }
                    }
                    debug_assert_eq!(count, 3);
                    if dot3(cross3(tri_xyz[0], tri_xyz[1]), tri_xyz[2]) < 0.0 {
                        tri.swap(1, 2);
                    }
                    vertices.extend_from_slice(&tri);
                    offsets.push(vertices.len() as u32);
                }
            }
        }

        Ok((offsets, vertices))
    }

    /// Build a validated watertight [`FeMesh`] over the `6 * n * n` cell centers.
    ///
    /// Dual-mesh polygons connect adjacent panel-interior and cross-edge centers (yielding
    /// triangles at the 8 cube corners and quads elsewhere) so finite-element and `Nabla`
    /// operators traverse panel seams without boundary artifacts.
    pub fn to_fe_mesh(&self) -> Result<FeMesh> {
        let (lats_rad, lons_rad) = self.center_latlon_rad();
        let (offsets, vertices) = self.dual_connectivity()?;
        FeMesh::from_mixed(lats_rad, lons_rad, offsets, vertices)
    }
}

/// Enumerate all 12 cube edges as `(panel_a, panel_b, midpoint, unit_tangent_ccw_around_a)`.
fn cube_edges() -> Vec<(usize, usize, [f64; 3], [f64; 3])> {
    let mut out = Vec::with_capacity(12);
    for (pa, fa) in FACE_BASES.iter().enumerate() {
        let wa = fa.w;
        for (pb, fb) in FACE_BASES.iter().enumerate().skip(pa + 1) {
            let wb = fb.w;
            if dot3(wa, wb).abs() > 0.5 {
                continue;
            }
            let mid = [wa[0] + wb[0], wa[1] + wb[1], wa[2] + wb[2]];
            // Orient tangent CCW around panel A: det(w_a, mid, t) > 0
            let t = cross3(wa, mid);
            out.push((pa, pb, mid, t));
        }
    }
    out
}

// ============================================================================
// Exact Spherical Conservative Remapping (CubedSphere <-> CS / Gaussian / LL / HP)
// ============================================================================

/// Grid descriptor accepted by [`build_cubed_sphere_conservative_csr`].
#[derive(Debug, Clone)]
pub enum CubedSphereOrConservative {
    CubedSphere(CubedSphereSpec),
    Conservative(ConservativeGrid),
}

impl CubedSphereOrConservative {
    /// Total number of grid cells in either the cubed-sphere or general conservative grid.
    pub fn npoints(&self) -> usize {
        match self {
            Self::CubedSphere(cs) => cs.npoints(),
            Self::Conservative(cg) => cg.npoints(),
        }
    }

    pub(crate) fn fingerprint(&self) -> Fingerprint {
        match self {
            Self::CubedSphere(cs) => cs.fingerprint(),
            Self::Conservative(cg) => cg.fingerprint(),
        }
    }
}

/// Stack-allocated convex spherical polygon on the unit sphere (max 12 vertices).
#[derive(Clone, Copy)]
struct SpherePoly {
    verts: [[f64; 3]; 12],
    len: usize,
}

impl SpherePoly {
    #[inline]
    fn from_quad(q: [[f64; 3]; 4]) -> Self {
        let mut verts = [[0.0_f64; 3]; 12];
        verts[0] = q[0];
        verts[1] = q[1];
        verts[2] = q[2];
        verts[3] = q[3];
        Self { verts, len: 4 }
    }

    /// Clip convex spherical polygon against half-space `dot(normal, p) >= 0`.
    #[inline]
    fn clip_halfspace(&self, normal: [f64; 3]) -> Self {
        let mut out = SpherePoly {
            verts: [[0.0_f64; 3]; 12],
            len: 0,
        };
        if self.len < 3 {
            return out;
        }
        const EPS: f64 = -1.0e-14;
        let mut prev = self.verts[self.len - 1];
        let mut prev_d = dot3(normal, prev);
        let mut prev_in = prev_d >= EPS;
        for &curr in &self.verts[..self.len] {
            let curr_d = dot3(normal, curr);
            let curr_in = curr_d >= EPS;
            if curr_in != prev_in {
                let denom = prev_d - curr_d;
                let t = if denom.abs() > 1.0e-18 {
                    (prev_d / denom).clamp(0.0, 1.0)
                } else if prev_in {
                    0.0
                } else {
                    1.0
                };
                let one_minus_t = 1.0 - t;
                let inter = norm3([
                    one_minus_t * prev[0] + t * curr[0],
                    one_minus_t * prev[1] + t * curr[1],
                    one_minus_t * prev[2] + t * curr[2],
                ]);
                if out.len < 12 {
                    out.verts[out.len] = inter;
                    out.len += 1;
                }
            }
            if curr_in && out.len < 12 {
                out.verts[out.len] = curr;
                out.len += 1;
            }
            prev = curr;
            prev_d = curr_d;
            prev_in = curr_in;
        }
        out
    }

    /// Exact spherical area via Oosterom & Strackee (1983) fan triangulation.
    #[inline]
    fn area_sr(&self) -> f64 {
        if self.len < 3 {
            return 0.0;
        }
        let v0 = self.verts[0];
        let mut sum = 0.0_f64;
        for k in 1..(self.len - 1) {
            let v1 = self.verts[k];
            let v2 = self.verts[k + 1];
            let det = dot3(v0, cross3(v1, v2));
            let denom = 1.0 + dot3(v0, v1) + dot3(v1, v2) + dot3(v2, v0);
            sum += 2.0 * det.atan2(denom);
        }
        sum.max(0.0)
    }
}

/// Exact `[z_min, z_max]` of a CCW spherical convex polygon (including bowed great-circle arcs
/// and interior pole extrema).
#[inline]
fn poly_z_bounds(verts: &[[f64; 3]]) -> (f64, f64) {
    let mut z_min = 1.0_f64;
    let mut z_max = -1.0_f64;
    for &v in verts {
        z_min = z_min.min(v[2]);
        z_max = z_max.max(v[2]);
    }
    let len = verts.len();
    let mut north_all_in = len >= 3;
    let mut north_any_strict = false;
    let mut south_all_in = len >= 3;
    let mut south_any_strict = false;
    for k in 0..len {
        let a = verts[k];
        let b = verts[(k + 1) % len];
        // Normal to the plane of the great circle a -> b (inward for CCW spherical polygons).
        let n = cross3(a, b);
        let n_len = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
        if n_len <= 1.0e-15 {
            continue;
        }
        // The point on the great circle with extreme z lies in span(a, b) with tangent z == 0,
        // i.e. p_ext = +/- norm(z_hat - (z_hat . n_hat) n_hat) = +/- norm((-nx*nz, -ny*nz, 1 - nz^2)).
        let nz = n[2] / n_len;
        if nz < -1.0e-12 {
            north_all_in = false;
        } else if nz > 1.0e-12 {
            north_any_strict = true;
        }
        if nz > 1.0e-12 {
            south_all_in = false;
        } else if nz < -1.0e-12 {
            south_any_strict = true;
        }
        let one_m_nz2 = 1.0 - nz * nz;
        if one_m_nz2 <= 1.0e-15 {
            continue;
        }
        let cand = norm3([-(n[0] / n_len) * nz, -(n[1] / n_len) * nz, one_m_nz2]);
        for sgn in [1.0_f64, -1.0_f64] {
            let p = [sgn * cand[0], sgn * cand[1], sgn * cand[2]];
            // Check if p lies on the shorter arc a -> b: (a x p) . n >= 0 and (p x b) . n >= 0
            if dot3(cross3(a, p), n) >= -1.0e-12 && dot3(cross3(p, b), n) >= -1.0e-12 {
                z_min = z_min.min(p[2]);
                z_max = z_max.max(p[2]);
            }
        }
    }
    if north_all_in && north_any_strict {
        z_max = 1.0;
    }
    if south_all_in && south_any_strict {
        z_min = -1.0;
    }
    (z_min.clamp(-1.0, 1.0), z_max.clamp(-1.0, 1.0))
}

/// Exact `[z_min, z_max]` of a spherical convex quad (including bowed great-circle arcs!).
#[inline]
fn quad_z_bounds(q: [[f64; 3]; 4]) -> (f64, f64) {
    poly_z_bounds(&q)
}

#[inline]
fn cubed_cell_quad(edge_1d: &[f64], panel: usize, j: usize, i: usize) -> [[f64; 3]; 4] {
    let x0 = edge_1d[i];
    let x1 = edge_1d[i + 1];
    let y0 = edge_1d[j];
    let y1 = edge_1d[j + 1];
    [
        panel_xy_to_xyz(panel, x0, y0),
        panel_xy_to_xyz(panel, x1, y0),
        panel_xy_to_xyz(panel, x1, y1),
        panel_xy_to_xyz(panel, x0, y1),
    ]
}

#[inline]
fn wrap_pm_pi(dlam: f64) -> f64 {
    let mut x = (dlam + PI).rem_euclid(TWO_PI) - PI;
    if x <= -PI {
        x += TWO_PI;
    }
    x
}

/// Exact integral of `(1 - z) d(lambda)` along great circle `a -> b` (Oosterom-Strackee).
#[inline]
fn great_circle_north_integral(a: [f64; 3], b: [f64; 3]) -> f64 {
    let det = a[0] * b[1] - a[1] * b[0];
    let denom = (1.0 + a[2]) * (1.0 + b[2]) + a[0] * b[0] + a[1] * b[1];
    2.0 * det.atan2(denom)
}

/// Exact area of convex spherical polygon `poly` (already inside a lune of width `< pi`)
/// intersected with `[z_lo, z_hi]` via exact Stokes boundary integral.
fn clip_lune_poly_z_band(poly: &SpherePoly, z_lo: f64, z_hi: f64) -> f64 {
    if poly.len < 3 || z_hi <= z_lo {
        return 0.0;
    }
    // Split equator-crossing bands at `z = 0.0` so Southern-Hemisphere portions always reflect
    // `z -> -z` and never omit the South Pole winding term.
    if z_lo < 0.0 && z_hi > 0.0 {
        return clip_lune_poly_z_band(poly, z_lo, 0.0) + clip_lune_poly_z_band(poly, 0.0, z_hi);
    }
    // If entirely in Southern hemisphere, reflect z -> -z so `(1 + z_vert) >= 1` (zero pole singularity).
    let (p_work, zl, zh) = if z_hi <= 0.0 {
        let mut flipped = *poly;
        for v in &mut flipped.verts[..flipped.len] {
            v[2] = -v[2];
        }
        // Flipping z reverses polygon orientation in (lambda, z) -> negate by reversing vertex order
        flipped.verts[..flipped.len].reverse();
        (flipped, -z_hi, -z_lo)
    } else if poly.verts[..poly.len].iter().any(|v| v[2] < -1.0 + 1.0e-9) {
        // Guard arbitrary polygons that touch the South Pole and extend into `z > 0`.
        let clipped = poly.clip_halfspace([0.0, 0.0, 1.0]);
        if clipped.len < 3 {
            return 0.0;
        }
        (clipped, z_lo, z_hi)
    } else {
        (*poly, z_lo, z_hi)
    };

    let mut total = 0.0_f64;
    for idx in 0..p_work.len {
        let a = p_work.verts[idx];
        let b = p_work.verts[(idx + 1) % p_work.len];
        // Fast skip for vertical meridian segments (`a x b` lies in z=0 plane with zero azimuth change)
        let det_xy = a[0] * b[1] - a[1] * b[0];
        if det_xy.abs() <= 1.0e-15 && (a[0] * b[0] + a[1] * b[1]) >= 0.0 {
            continue;
        }
        let cos_th = dot3(a, b).clamp(-1.0, 1.0);
        // Upper bound on great-circle arc z deviation from linear chord endpoints
        let sag = (1.0 - cos_th).max(0.0);
        let z_lo_est = a[2].min(b[2]) - sag;
        let z_hi_est = a[2].max(b[2]) + sag;
        if z_lo_est >= zh {
            continue;
        }
        if z_hi_est <= zl || z_lo_est >= zl && z_hi_est <= zh {
            let pa_r2 = a[0] * a[0] + a[1] * a[1];
            let pb_r2 = b[0] * b[0] + b[1] * b[1];
            let dlam = if pa_r2 < 1.0e-24 || pb_r2 < 1.0e-24 {
                0.0
            } else {
                wrap_pm_pi(b[1].atan2(b[0]) - a[1].atan2(a[0]))
            };
            if z_hi_est <= zl {
                total += (zh - zl) * dlam;
            } else {
                total += great_circle_north_integral(a, b) - (1.0 - zh) * dlam;
            }
            continue;
        }
        let sin_th_vec = cross3(a, b);
        let sin_th = (sin_th_vec[0] * sin_th_vec[0]
            + sin_th_vec[1] * sin_th_vec[1]
            + sin_th_vec[2] * sin_th_vec[2])
            .sqrt();
        let theta = sin_th.atan2(cos_th);
        if theta <= 1.0e-15 {
            continue;
        }
        let u = [
            (b[0] - cos_th * a[0]) / sin_th,
            (b[1] - cos_th * a[1]) / sin_th,
            (b[2] - cos_th * a[2]) / sin_th,
        ];
        // Collect parameter split points `t in [0, theta]` where `p_z(t) = a_z cos t + u_z sin t == zl` or `zh`
        let mut ts = [0.0_f64; 6];
        let mut nt = 0_usize;
        ts[nt] = 0.0;
        nt += 1;
        ts[nt] = theta;
        nt += 1;

        let amp = a[2].hypot(u[2]);
        if amp > 1.0e-15 {
            let t0 = u[2].atan2(a[2]);
            for &z_target in &[zl, zh] {
                if z_target.abs() < amp - 1.0e-15 {
                    let d = (z_target / amp).clamp(-1.0, 1.0).acos();
                    for &cand in &[t0 + d, t0 - d] {
                        let t_wrap = cand.rem_euclid(TWO_PI);
                        if t_wrap > 1.0e-13 && t_wrap < theta - 1.0e-13 && nt < 6 {
                            ts[nt] = t_wrap;
                            nt += 1;
                        }
                    }
                }
            }
        }
        ts[..nt].sort_unstable_by(f64::total_cmp);

        for s in 0..(nt - 1) {
            let t_a = ts[s];
            let t_b = ts[s + 1];
            if t_b - t_a <= 1.0e-14 {
                continue;
            }
            let (sa, ca) = t_a.sin_cos();
            let (sb, cb) = t_b.sin_cos();
            let (sm, cm) = (0.5 * (t_a + t_b)).sin_cos();
            let pa = norm3([
                a[0] * ca + u[0] * sa,
                a[1] * ca + u[1] * sa,
                a[2] * ca + u[2] * sa,
            ]);
            let pb = norm3([
                a[0] * cb + u[0] * sb,
                a[1] * cb + u[1] * sb,
                a[2] * cb + u[2] * sb,
            ]);
            let z_mid = a[2] * cm + u[2] * sm;

            if z_mid >= zh {
                continue;
            }
            let pa_r2 = pa[0] * pa[0] + pa[1] * pa[1];
            let pb_r2 = pb[0] * pb[0] + pb[1] * pb[1];
            let dlam = if pa_r2 < 1.0e-24 || pb_r2 < 1.0e-24 {
                0.0
            } else {
                wrap_pm_pi(pb[1].atan2(pb[0]) - pa[1].atan2(pa[0]))
            };
            if z_mid <= zl {
                total += (zh - zl) * dlam;
            } else {
                total += great_circle_north_integral(pa, pb) - (1.0 - zh) * dlam;
            }
        }
    }
    total.max(0.0)
}

/// Exact overlap between a cubed-sphere quad `q` and a lat-lon cell `[lam_w, lam_e] x [z_lo, z_hi]`.
fn overlap_cubed_quad_with_latlon(
    q: [[f64; 3]; 4],
    lam_w: f64,
    lam_e: f64,
    z_lo: f64,
    z_hi: f64,
) -> f64 {
    let span = lam_e - lam_w;
    if span <= 0.0 || z_hi <= z_lo {
        return 0.0;
    }
    if span >= PI - 1.0e-6 {
        let n_sub = ((span / (0.75 * PI)).ceil() as usize).max(2);
        let d = span / (n_sub as f64);
        let mut acc = 0.0_f64;
        for k in 0..n_sub {
            acc += overlap_cubed_quad_with_latlon(
                q,
                lam_w + (k as f64) * d,
                lam_w + ((k + 1) as f64) * d,
                z_lo,
                z_hi,
            );
        }
        return acc;
    }
    let (sw, cw) = lam_w.sin_cos();
    let (se, ce) = lam_e.sin_cos();
    let nw = [-sw, cw, 0.0];
    let ne = [se, -ce, 0.0];
    let p0 = SpherePoly::from_quad(q)
        .clip_halfspace(nw)
        .clip_halfspace(ne);
    if p0.len < 3 {
        return 0.0;
    }
    clip_lune_poly_z_band(&p0, z_lo, z_hi)
}

const CELL_TILE: usize = 256;

enum EmitTarget<'a> {
    Row(&'a mut Vec<(u32, f64)>),
    Triplets(&'a mut Vec<(u32, u32, f64)>),
}

impl EmitTarget<'_> {
    #[inline]
    fn push(&mut self, row: u32, col: u32, weight: f64) {
        match self {
            Self::Row(out) => out.push((col, weight)),
            Self::Triplets(out) => out.push((row, col, weight)),
        }
    }
}

fn collect_cell_tile_chunks<F>(
    total_cs: usize,
    prealloc_per_cell: usize,
    eval_cell: F,
) -> Vec<Vec<(u32, u32, f64)>>
where
    F: Fn(usize, &mut EmitTarget<'_>) + Sync,
{
    if should_parallelize(total_cs) {
        let n_tiles = total_cs.div_ceil(CELL_TILE);
        par_map_collect(n_tiles, 1, true, |tile_idx| {
            let start = tile_idx * CELL_TILE;
            let end = (start + CELL_TILE).min(total_cs);
            let mut local = if prealloc_per_cell > 0 {
                Vec::with_capacity((end - start) * prealloc_per_cell)
            } else {
                Vec::new()
            };
            let mut target = EmitTarget::Triplets(&mut local);
            for cs_idx in start..end {
                eval_cell(cs_idx, &mut target);
            }
            local
        })
    } else {
        let mut all = if prealloc_per_cell > 0 {
            Vec::with_capacity(total_cs * prealloc_per_cell)
        } else {
            Vec::new()
        };
        let mut target = EmitTarget::Triplets(&mut all);
        for cs_idx in 0..total_cs {
            eval_cell(cs_idx, &mut target);
        }
        vec![all]
    }
}

fn build_cubed_vs_ring_csr(
    cs: &CubedSphereSpec,
    ring: &RingGridDesc,
    cubed_is_target: bool,
) -> (Vec<usize>, Vec<u32>, Vec<f64>) {
    let n = cs.n;
    let (_, edge_1d) = gnomonic_1d_axes(n, cs.layout);
    let total_cs = cs.npoints();

    let eval_cubed_cell_into = |cs_idx: usize,
                                z_filter: Option<(f64, f64)>,
                                row_filter: Option<(usize, usize)>,
                                out: &mut EmitTarget<'_>| {
        let p = cs_idx / (n * n);
        let rem = cs_idx % (n * n);
        let j = rem / n;
        let i = rem % n;
        let q = cubed_cell_quad(&edge_1d, p, j, i);
        let (z_min, z_max) = quad_z_bounds(q);
        if let Some((fz_lo, fz_hi)) = z_filter {
            if z_max <= fz_lo || z_min >= fz_hi {
                return;
            }
        }

        // Check if this cell spans a pole (or very close to a pole) so we scan full ring longitude
        let touches_pole = z_max > 1.0 - 1.0e-7
            || z_min < -1.0 + 1.0e-7
            || ((p == 4 || p == 5)
                && edge_1d[i] <= 1.0e-9
                && edge_1d[i + 1] >= -1.0e-9
                && edge_1d[j] <= 1.0e-9
                && edge_1d[j + 1] >= -1.0e-9);

        let (lon_min, lon_max) = if touches_pole {
            (0.0, TWO_PI)
        } else {
            let ctr = panel_xy_to_xyz(
                p,
                0.5 * (edge_1d[i] + edge_1d[i + 1]),
                0.5 * (edge_1d[j] + edge_1d[j + 1]),
            );
            let lon_c = ctr[1].atan2(ctr[0]);
            let mut d_lo = 0.0_f64;
            let mut d_hi = 0.0_f64;
            for &v in &q {
                let d = wrap_pm_pi(v[1].atan2(v[0]) - lon_c);
                d_lo = d_lo.min(d);
                d_hi = d_hi.max(d);
            }
            // Small pad for meridian-arc curvature
            let pad = 1.0e-4 + 0.05 * (d_hi - d_lo);
            (lon_c + d_lo - pad, lon_c + d_hi + pad)
        };

        let r_start = ring.z_lo.partition_point(|&zl| zl >= z_max);
        let mut r_end = r_start;
        while r_end < ring.nlat && ring.z_hi[r_end] > z_min {
            r_end += 1;
        }
        if r_start >= r_end {
            return;
        }

        let push_pair = |ring_idx: usize, area: f64, out: &mut EmitTarget<'_>| {
            if cubed_is_target {
                out.push(cs_idx as u32, ring_idx as u32, area);
            } else if let Some((r0, r1)) = row_filter {
                if ring_idx >= r0 && ring_idx < r1 {
                    out.push((ring_idx - r0) as u32, cs_idx as u32, area);
                }
            } else {
                out.push(ring_idx as u32, cs_idx as u32, area);
            }
        };

        let uniform_nr = if !touches_pole {
            let nr0 = ring.nloen[r_start];
            if ring.nloen[r_start..r_end].iter().all(|&n_r| n_r == nr0) {
                Some(nr0)
            } else {
                None
            }
        } else {
            None
        };

        if let (Some(nr), RingLonSpec::UniformPeriodic { lon0_rad }) = (uniform_nr, &ring.lon_spec)
        {
            let dlon = TWO_PI / (nr as f64);
            if dlon < PI - 1.0e-6 {
                let first_w = lon0_rad - 0.5 * dlon;
                let c_lo = ((lon_min - first_w) / dlon).floor() as isize - 1;
                let c_hi = ((lon_max - first_w) / dlon).ceil() as isize + 1;
                let span = (c_hi - c_lo + 1).min(nr as isize);
                let q_poly = SpherePoly::from_quad(q);
                for k in 0..span {
                    let c = (c_lo + k).rem_euclid(nr as isize) as usize;
                    let lw = *lon0_rad + (c as f64 - 0.5) * dlon;
                    let le = lw + dlon;
                    let (sw, cw) = lw.sin_cos();
                    let (se, ce) = le.sin_cos();
                    let p0 = q_poly
                        .clip_halfspace([-sw, cw, 0.0])
                        .clip_halfspace([se, -ce, 0.0]);
                    if p0.len < 3 {
                        continue;
                    }
                    let (pz_min, pz_max) = poly_z_bounds(&p0.verts[..p0.len]);
                    let mut p0_area_cache: Option<f64> = None;
                    for r in r_start..r_end {
                        let r_zhi = ring.z_hi[r];
                        let r_zlo = ring.z_lo[r];
                        if r_zhi <= pz_min {
                            break;
                        }
                        if r_zlo >= pz_max {
                            continue;
                        }
                        let area = if r_zlo <= pz_min && r_zhi >= pz_max {
                            *p0_area_cache.get_or_insert_with(|| p0.area_sr())
                        } else {
                            clip_lune_poly_z_band(&p0, r_zlo, r_zhi)
                        };
                        if area > 1.0e-18 {
                            push_pair(ring.user_row_offsets[r] + c, area, out);
                        }
                    }
                }
                return;
            }
        }

        for r in r_start..r_end {
            let r_zhi = ring.z_hi[r];
            let r_zlo = ring.z_lo[r];
            let nr = ring.nloen[r];
            if touches_pole {
                for c in 0..nr {
                    let (lw, le, c_user) = ring.cell_lon_bounds(r, c);
                    let area = overlap_cubed_quad_with_latlon(q, lw, le, r_zlo, r_zhi);
                    if area > 1.0e-18 {
                        push_pair(ring.user_row_offsets[r] + c_user, area, out);
                    }
                }
            } else {
                match &ring.lon_spec {
                    RingLonSpec::UniformPeriodic { lon0_rad } => {
                        let dlon = TWO_PI / (nr as f64);
                        let first_w = lon0_rad - 0.5 * dlon;
                        let c_lo = ((lon_min - first_w) / dlon).floor() as isize - 1;
                        let c_hi = ((lon_max - first_w) / dlon).ceil() as isize + 1;
                        let span = (c_hi - c_lo + 1).min(nr as isize);
                        for k in 0..span {
                            let c = (c_lo + k).rem_euclid(nr as isize) as usize;
                            let (lw, le, c_user) = ring.cell_lon_bounds(r, c);
                            let area = overlap_cubed_quad_with_latlon(q, lw, le, r_zlo, r_zhi);
                            if area > 1.0e-18 {
                                push_pair(ring.user_row_offsets[r] + c_user, area, out);
                            }
                        }
                    }
                    RingLonSpec::Explicit { .. } => {
                        for c in 0..nr {
                            let (lw, le, c_user) = ring.cell_lon_bounds(r, c);
                            let mid_l = 0.5 * (lw + le);
                            let half_w = 0.5 * (le - lw);
                            let mid_q = 0.5 * (lon_min + lon_max);
                            let half_q = 0.5 * (lon_max - lon_min);
                            if wrap_pm_pi(mid_l - mid_q).abs() > half_w + half_q + 1.0e-6 {
                                continue;
                            }
                            let area = overlap_cubed_quad_with_latlon(q, lw, le, r_zlo, r_zhi);
                            if area > 1.0e-18 {
                                push_pair(ring.user_row_offsets[r] + c_user, area, out);
                            }
                        }
                    }
                }
            }
        }
    };

    if cubed_is_target {
        return build_row_tiled_csr(total_cs, |cs_idx, row_out| {
            let mut target = EmitTarget::Row(row_out);
            eval_cubed_cell_into(cs_idx, None, None, &mut target);
        });
    }

    let n_tgt = ring.npoints;
    let max_rows_per_slab = (csr_slab_budget_bytes() / 64).max(256);
    if n_tgt <= max_rows_per_slab || ring.nlat <= 1 {
        let chunks = collect_cell_tile_chunks(total_cs, 4, |cs_idx, out| {
            eval_cubed_cell_into(cs_idx, None, None, out);
        });
        return chunks_to_csr(n_tgt, chunks);
    }

    let ascending = ring.user_row_offsets[0] <= ring.user_row_offsets[ring.nlat - 1];
    let order: Vec<usize> = if ascending {
        (0..ring.nlat).collect()
    } else {
        (0..ring.nlat).rev().collect()
    };
    let mut row_ptr = Vec::with_capacity(n_tgt + 1);
    row_ptr.push(0);
    let mut col_idx = Vec::new();
    let mut weights = Vec::new();
    let mut idx = 0_usize;
    while idx < order.len() {
        let r_first = order[idx];
        let base_row = ring.user_row_offsets[r_first];
        let mut slab_pts = ring.nloen[r_first];
        let mut z_lo = ring.z_lo[r_first];
        let mut z_hi = ring.z_hi[r_first];
        let mut end_idx = idx + 1;
        while end_idx < order.len() && slab_pts < max_rows_per_slab {
            let r_cur = order[end_idx];
            slab_pts += ring.nloen[r_cur];
            z_lo = z_lo.min(ring.z_lo[r_cur]);
            z_hi = z_hi.max(ring.z_hi[r_cur]);
            end_idx += 1;
        }
        let z_filt = Some((z_lo, z_hi));
        let row_filt = Some((base_row, base_row + slab_pts));
        let chunks = collect_cell_tile_chunks(total_cs, 0, |cs_idx, out| {
            eval_cubed_cell_into(cs_idx, z_filt, row_filt, out);
        });
        let (srp, sci, sw) = chunks_to_csr(slab_pts, chunks);
        append_csr_slab(&mut row_ptr, &mut col_idx, &mut weights, &srp, sci, sw);
        idx = end_idx;
    }
    (row_ptr, col_idx, weights)
}

const LON_Z_SUB: usize = 12;
const LON_Z_MAX_PTS: usize = 4 * (LON_Z_SUB + 3);
const _: () = assert!(LON_Z_MAX_PTS >= 4 * (LON_Z_SUB + 3));

struct LonZPolys {
    pts: [[f64; 2]; LON_Z_MAX_PTS],
    offsets: [usize; 5],
    n_polys: usize,
    touches_pole: bool,
}

impl LonZPolys {
    #[inline]
    fn new(touches_pole: bool) -> Self {
        Self {
            pts: [[0.0; 2]; LON_Z_MAX_PTS],
            offsets: [0; 5],
            n_polys: 0,
            touches_pole,
        }
    }

    #[inline]
    fn poly(&self, idx: usize) -> &[[f64; 2]] {
        &self.pts[self.offsets[idx]..self.offsets[idx + 1]]
    }

    #[inline]
    fn all_pts(&self) -> &[[f64; 2]] {
        &self.pts[..self.offsets[self.n_polys]]
    }
}

fn cubed_quad_to_lon_z_polys(
    q: [[f64; 3]; 4],
    panel: usize,
    x0: f64,
    x1: f64,
    y0: f64,
    y1: f64,
) -> LonZPolys {
    let touches_pole = (panel == 4 || panel == 5)
        && x0 <= 1.0e-9
        && x1 >= -1.0e-9
        && y0 <= 1.0e-9
        && y1 >= -1.0e-9;

    if touches_pole {
        let z_pole = if panel == 4 { 1.0 } else { -1.0 };
        let mut out = LonZPolys::new(true);
        let mut total_pts = 0_usize;
        for k in 0..4 {
            let a = q[k];
            let b = q[(k + 1) & 3];
            // Skip meridian edges starting/ending directly at a pole (zero longitude span).
            if (a[0] * a[0] + a[1] * a[1]) < 1.0e-24 || (b[0] * b[0] + b[1] * b[1]) < 1.0e-24 {
                continue;
            }
            let start = total_pts;
            let mut len = 0_usize;
            let mut lam_ref = 0.0_f64;
            let mut has_ref = false;
            for s in 0..=LON_Z_SUB {
                let f = (s as f64) / (LON_Z_SUB as f64);
                let p = norm3([
                    a[0] + f * (b[0] - a[0]),
                    a[1] + f * (b[1] - a[1]),
                    a[2] + f * (b[2] - a[2]),
                ]);
                if p[0] * p[0] + p[1] * p[1] < 1.0e-24 {
                    continue;
                }
                let mut lam = p[1].atan2(p[0]);
                if !has_ref {
                    lam_ref = lam;
                    has_ref = true;
                } else {
                    lam = lam_ref + wrap_pm_pi(lam - lam_ref);
                }
                out.pts[start + len] = [lam, p[2]];
                len += 1;
            }
            if len >= 2 {
                let lam_first = out.pts[start][0];
                let lam_last = out.pts[start + len - 1][0];
                if (lam_last - lam_first).abs() > 1.0e-12 {
                    out.pts[start + len] = [lam_last, z_pole];
                    out.pts[start + len + 1] = [lam_first, z_pole];
                    total_pts = start + len + 2;
                    out.n_polys += 1;
                    out.offsets[out.n_polys] = total_pts;
                }
            }
        }
        return out;
    }

    let ctr = norm3([
        q[0][0] + q[1][0] + q[2][0] + q[3][0],
        q[0][1] + q[1][1] + q[2][1] + q[3][1],
        q[0][2] + q[1][2] + q[2][2] + q[3][2],
    ]);
    let lon_ref = ctr[1].atan2(ctr[0]);
    let mut out = LonZPolys::new(false);
    let mut idx = 0_usize;
    for k in 0..4 {
        let a = q[k];
        let b = q[(k + 1) & 3];
        for s in 0..LON_Z_SUB {
            let f = (s as f64) / (LON_Z_SUB as f64);
            let p = norm3([
                a[0] + f * (b[0] - a[0]),
                a[1] + f * (b[1] - a[1]),
                a[2] + f * (b[2] - a[2]),
            ]);
            let lam = lon_ref + wrap_pm_pi(p[1].atan2(p[0]) - lon_ref);
            out.pts[idx] = [lam, p[2]];
            idx += 1;
        }
    }
    out.n_polys = 1;
    out.offsets[1] = idx;
    out
}

fn build_cubed_vs_healpix_csr(
    cs: &CubedSphereSpec,
    hp: HealpixGridSpec,
    cubed_is_target: bool,
) -> (Vec<usize>, Vec<u32>, Vec<f64>) {
    let n = cs.n;
    let (_, edge_1d) = gnomonic_1d_axes(n, cs.layout);
    let total_cs = cs.npoints();
    let hp_nested = hp.order == HealpixOrder::Nested;
    let hp_ns_f = hp.nside as f64;
    let area_eps = 1.0e-14 * hp.pixel_area_sr();

    let (hp_geoms, ring_z_min, ring_z_max) = precompute_healpix_target_geoms(hp);

    let eval_cs_into = |cs_idx: usize,
                        z_filter: Option<(f64, f64)>,
                        row_filter: Option<(usize, usize)>,
                        out: &mut EmitTarget<'_>| {
        let p = cs_idx / (n * n);
        let rem = cs_idx % (n * n);
        let j = rem / n;
        let i = rem % n;
        let q = cubed_cell_quad(&edge_1d, p, j, i);
        let (z_min, z_max) = quad_z_bounds(q);
        if let Some((fz_lo, fz_hi)) = z_filter {
            if z_max <= fz_lo || z_min >= fz_hi {
                return;
            }
        }
        let polys =
            cubed_quad_to_lon_z_polys(q, p, edge_1d[i], edge_1d[i + 1], edge_1d[j], edge_1d[j + 1]);

        let mut sx_min = f64::INFINITY;
        let mut sx_max = f64::NEG_INFINITY;
        for pt in polys.all_pts() {
            sx_min = sx_min.min(pt[0]);
            sx_max = sx_max.max(pt[0]);
        }
        let full_lon = polys.touches_pole || (sx_max - sx_min) > PI;

        let rt_start = ring_z_min.partition_point(|&zm| zm >= z_max);
        for (jr, &zmax_r) in ring_z_max.iter().enumerate().skip(rt_start) {
            if zmax_r <= z_min {
                break;
            }
            let r_start = hp.ring_offset(jr);
            let r_n = hp.ring_nlon(jr);
            let (c_lo, span) = if full_lon {
                (0_isize, r_n as isize)
            } else {
                let dlon = hp.ring_dlon_rad(jr);
                let lon0 = hp.ring_lon0_rad(jr);
                let lo = ((sx_min - lon0) / dlon - 1.5).floor() as isize;
                let hi = ((sx_max - lon0) / dlon + 1.5).ceil() as isize;
                (lo, (hi - lo + 1).min(r_n as isize))
            };
            for k in 0..span {
                let col = (c_lo + k).rem_euclid(r_n as isize) as usize;
                let hg = &hp_geoms[r_start + col];
                if hg.pix.y_max <= z_min || hg.pix.y_min >= z_max {
                    continue;
                }
                // Reject pixels outside the active output slab before any polygon clipping.
                if !cubed_is_target {
                    if let Some((r0, r1)) = row_filter {
                        let hu = hg.user_idx as usize;
                        if hu < r0 || hu >= r1 {
                            continue;
                        }
                    }
                }
                let mut area = 0.0_f64;
                for shift in [-TWO_PI, 0.0, TWO_PI] {
                    if hg.pix.x_max + shift <= sx_min || hg.pix.x_min + shift >= sx_max {
                        continue;
                    }
                    for p_idx in 0..polys.n_polys {
                        let poly = polys.poly(p_idx);
                        area += poly_lon_z_vs_healpix_pixel_area(poly, hp_ns_f, &hg.pix, shift);
                    }
                }
                if area > area_eps {
                    if cubed_is_target {
                        out.push(cs_idx as u32, hg.user_idx, area);
                    } else if let Some((r0, _)) = row_filter {
                        out.push(hg.user_idx - r0 as u32, cs_idx as u32, area);
                    } else {
                        out.push(hg.user_idx, cs_idx as u32, area);
                    }
                }
            }
        }
    };

    if cubed_is_target {
        return build_row_tiled_csr(total_cs, |cs_idx, row_out| {
            let mut target = EmitTarget::Row(row_out);
            eval_cs_into(cs_idx, None, None, &mut target);
        });
    }

    let n_tgt = hp.npoints;
    let max_rows_per_slab = (csr_slab_budget_bytes() / 64).max(256);
    if n_tgt <= max_rows_per_slab {
        let chunks = collect_cell_tile_chunks(total_cs, 4, |cs_idx, out| {
            eval_cs_into(cs_idx, None, None, out);
        });
        return chunks_to_csr(n_tgt, chunks);
    }

    let mut row_ptr = Vec::with_capacity(n_tgt + 1);
    row_ptr.push(0);
    let mut col_idx = Vec::new();
    let mut weights = Vec::new();
    if !hp_nested && hp.nrings > 0 {
        let mut jr0 = 0_usize;
        while jr0 < hp.nrings {
            let off0 = hp.ring_offset(jr0);
            let mut jr1 = jr0 + 1;
            let mut slab_pts = hp.ring_nlon(jr0);
            while jr1 < hp.nrings && slab_pts < max_rows_per_slab {
                slab_pts += hp.ring_nlon(jr1);
                jr1 += 1;
            }
            let z_lo = ring_z_min[jr0..jr1]
                .iter()
                .copied()
                .fold(f64::INFINITY, f64::min);
            let z_hi = ring_z_max[jr0..jr1]
                .iter()
                .copied()
                .fold(f64::NEG_INFINITY, f64::max);
            let z_filt = Some((z_lo, z_hi));
            let row_filt = Some((off0, off0 + slab_pts));
            let chunks = collect_cell_tile_chunks(total_cs, 0, |cs_idx, out| {
                eval_cs_into(cs_idx, z_filt, row_filt, out);
            });
            let (srp, sci, sw) = chunks_to_csr(slab_pts, chunks);
            append_csr_slab(&mut row_ptr, &mut col_idx, &mut weights, &srp, sci, sw);
            jr0 = jr1;
        }
    } else {
        // Per-pixel latitude (`z`) bounds indexed by the caller's output row, so each slab can
        // derive a tight `[z_lo, z_hi]` band and skip cubed-sphere cells outside it up front.
        let mut row_z_min = vec![f64::INFINITY; n_tgt];
        let mut row_z_max = vec![f64::NEG_INFINITY; n_tgt];
        for hg in &hp_geoms {
            row_z_min[hg.user_idx as usize] = hg.pix.y_min;
            row_z_max[hg.user_idx as usize] = hg.pix.y_max;
        }
        for t0 in (0..n_tgt).step_by(max_rows_per_slab) {
            let slab_pts = (n_tgt - t0).min(max_rows_per_slab);
            let slab = t0..t0 + slab_pts;
            let z_lo = row_z_min[slab.clone()]
                .iter()
                .copied()
                .fold(f64::INFINITY, f64::min);
            let z_hi = row_z_max[slab]
                .iter()
                .copied()
                .fold(f64::NEG_INFINITY, f64::max);
            let z_filt = Some((z_lo, z_hi));
            let row_filt = Some((t0, t0 + slab_pts));
            let chunks = collect_cell_tile_chunks(total_cs, 0, |cs_idx, out| {
                eval_cs_into(cs_idx, z_filt, row_filt, out);
            });
            let (srp, sci, sw) = chunks_to_csr(slab_pts, chunks);
            append_csr_slab(&mut row_ptr, &mut col_idx, &mut weights, &srp, sci, sw);
        }
    }
    (row_ptr, col_idx, weights)
}

fn build_cubed_vs_cubed_csr(
    src: &CubedSphereSpec,
    tgt: &CubedSphereSpec,
) -> (Vec<usize>, Vec<u32>, Vec<f64>) {
    let ns = src.n;
    let nt = tgt.n;
    let (_, src_edges) = gnomonic_1d_axes(ns, src.layout);
    let (_, tgt_edges) = gnomonic_1d_axes(nt, tgt.layout);
    let total_tgt = tgt.npoints();

    let project_bounds_on_panel =
        |q: [[f64; 3]; 4], p_src: usize| -> Option<(usize, usize, usize, usize)> {
            let b = FACE_BASES[p_src];
            // Center + 4 corners dot w_src; quick rejection if whole cap is on opposite hemisphere
            let ctr = norm3([
                q[0][0] + q[1][0] + q[2][0] + q[3][0],
                q[0][1] + q[1][1] + q[2][1] + q[3][1],
                q[0][2] + q[1][2] + q[2][2] + q[3][2],
            ]);
            let mut min_cos = 1.0_f64;
            for &v in &q {
                min_cos = min_cos.min(dot3(ctr, v));
            }
            let max_sin = (1.0 - min_cos * min_cos).max(0.0).sqrt();
            // Face lies in |u|<=1, |v|<=1, so angular radius of face from w_src is atan(sqrt(2)) ~ 54.74 deg
            const COS_FACE_RAD: f64 = 0.577_350_269_189_625_8; // 1 / sqrt(3)
            const SIN_FACE_RAD: f64 = 0.816_496_580_927_726; // sqrt(2 / 3)
            if dot3(ctr, b.w) < COS_FACE_RAD * min_cos - SIN_FACE_RAD * max_sin - 1.0e-9 {
                return None;
            }
            let mut x_min = f64::INFINITY;
            let mut x_max = f64::NEG_INFINITY;
            let mut y_min = f64::INFINITY;
            let mut y_max = f64::NEG_INFINITY;
            // Sample corners and edge midpoints so bowed cube-edge projection is strictly bounded
            for k in 0..4 {
                let v0 = q[k];
                let v1 = q[(k + 1) & 3];
                let mid = norm3([v0[0] + v1[0], v0[1] + v1[1], v0[2] + v1[2]]);
                for pt in [v0, mid] {
                    let d = dot3(pt, b.w);
                    if d <= 0.1 {
                        return Some((0, ns - 1, 0, ns - 1));
                    }
                    let x = dot3(pt, b.u) / d;
                    let y = dot3(pt, b.v) / d;
                    x_min = x_min.min(x);
                    x_max = x_max.max(x);
                    y_min = y_min.min(y);
                    y_max = y_max.max(y);
                }
            }
            // Small pad for gnomonic curvature
            let pad = 0.05 * (x_max - x_min).max(y_max - y_min) + 1.0e-6;
            x_min -= pad;
            x_max += pad;
            y_min -= pad;
            y_max += pad;
            if x_max < -1.0 || x_min > 1.0 || y_max < -1.0 || y_min > 1.0 {
                return None;
            }
            let to_s = |val: f64| -> f64 {
                let clamped = val.clamp(-1.0, 1.0);
                match src.layout {
                    CubedSphereLayout::Equiangular => clamped.atan() / FRAC_PI_4,
                    CubedSphereLayout::Equidistant => clamped,
                }
            };
            let i0 = ((0.5 * (to_s(x_min) + 1.0)) * (ns as f64))
                .floor()
                .clamp(0.0, (ns - 1) as f64) as usize;
            let i1 = ((0.5 * (to_s(x_max) + 1.0)) * (ns as f64))
                .ceil()
                .clamp(0.0, (ns - 1) as f64) as usize;
            let j0 = ((0.5 * (to_s(y_min) + 1.0)) * (ns as f64))
                .floor()
                .clamp(0.0, (ns - 1) as f64) as usize;
            let j1 = ((0.5 * (to_s(y_max) + 1.0)) * (ns as f64))
                .ceil()
                .clamp(0.0, (ns - 1) as f64) as usize;
            Some((i0.min(i1), i0.max(i1), j0.min(j1), j0.max(j1)))
        };

    build_row_tiled_csr(total_tgt, |t_idx, local| {
        let pt = t_idx / (nt * nt);
        let rem = t_idx % (nt * nt);
        let jt = rem / nt;
        let it = rem % nt;
        let qt = cubed_cell_quad(&tgt_edges, pt, jt, it);
        // 4 inward edge normals for CCW target quad qt
        let normals = [
            cross3(qt[0], qt[1]),
            cross3(qt[1], qt[2]),
            cross3(qt[2], qt[3]),
            cross3(qt[3], qt[0]),
        ];
        for ps in 0..6 {
            let Some((i0, i1, j0, j1)) = project_bounds_on_panel(qt, ps) else {
                continue;
            };
            for js in j0..=j1 {
                for is_ in i0..=i1 {
                    let qs = cubed_cell_quad(&src_edges, ps, js, is_);
                    let mut poly = SpherePoly::from_quad(qs);
                    for &n_vec in &normals {
                        poly = poly.clip_halfspace(n_vec);
                        if poly.len < 3 {
                            break;
                        }
                    }
                    let area = poly.area_sr();
                    if area > 1.0e-18 {
                        let s_idx = (ps * ns * ns + js * ns + is_) as u32;
                        local.push((s_idx, area));
                    }
                }
            }
        }
    })
}

/// Build an exact area-weighted conservative [`CsrWeights`] matrix between any pair
/// involving a [`CubedSphereSpec`] (`CubedSphere <-> CubedSphere / Gaussian / RegularLatLon / Healpix`).
///
/// Computes exact spherical polygon intersections on the unit sphere (paired with
/// analytical Górski / ring bounds) and applies Sinkhorn–Knopp / area normalization so
/// both global conservation and constant-field preservation hold on closed spheres.
pub fn build_cubed_sphere_conservative_csr(
    src: &CubedSphereOrConservative,
    tgt: &CubedSphereOrConservative,
) -> Result<CsrWeights> {
    let n_src = src.npoints();
    let n_tgt = tgt.npoints();
    if u32::try_from(n_src).is_err() || u32::try_from(n_tgt).is_err() {
        return Err(FullposError::InvalidGrid(
            "CubedSphere conservative grid exceeds u32::MAX cells".to_string(),
        ));
    }

    let (row_ptr_usize, col_idx, mut weights) = match (src, tgt) {
        (
            CubedSphereOrConservative::CubedSphere(s_cs),
            CubedSphereOrConservative::CubedSphere(t_cs),
        ) => {
            let a_src = s_cs.cell_areas_sr();
            let a_tgt = t_cs.cell_areas_sr();
            let (rp, ci, mut w) = build_cubed_vs_cubed_csr(s_cs, t_cs);
            finalize_csr_weights(
                n_src,
                n_tgt,
                &rp,
                &ci,
                &mut w,
                AreaSpec::PerCell(&a_src),
                AreaSpec::PerCell(&a_tgt),
                true,
            );
            (rp, ci, w)
        }
        (
            CubedSphereOrConservative::CubedSphere(s_cs),
            CubedSphereOrConservative::Conservative(t_cg),
        ) => match t_cg {
            ConservativeGrid::Healpix(t_hp) => {
                let a_src = s_cs.cell_areas_sr();
                let (rp, ci, mut w) = build_cubed_vs_healpix_csr(s_cs, *t_hp, false);
                finalize_csr_weights(
                    n_src,
                    n_tgt,
                    &rp,
                    &ci,
                    &mut w,
                    AreaSpec::PerCell(&a_src),
                    AreaSpec::Uniform(t_hp.pixel_area_sr()),
                    true,
                );
                (rp, ci, w)
            }
            other => {
                let t_desc = RingGridDesc::from_conservative_grid(other)?;
                let a_src = s_cs.cell_areas_sr();
                let a_tgt = t_desc.cell_areas_user_order();
                let (rp, ci, mut w) = build_cubed_vs_ring_csr(s_cs, &t_desc, false);
                finalize_csr_weights(
                    n_src,
                    n_tgt,
                    &rp,
                    &ci,
                    &mut w,
                    AreaSpec::PerCell(&a_src),
                    AreaSpec::PerCell(&a_tgt),
                    t_desc.is_global,
                );
                (rp, ci, w)
            }
        },
        (
            CubedSphereOrConservative::Conservative(s_cg),
            CubedSphereOrConservative::CubedSphere(t_cs),
        ) => match s_cg {
            ConservativeGrid::Healpix(s_hp) => {
                let a_tgt = t_cs.cell_areas_sr();
                let (rp, ci, mut w) = build_cubed_vs_healpix_csr(t_cs, *s_hp, true);
                finalize_csr_weights(
                    n_src,
                    n_tgt,
                    &rp,
                    &ci,
                    &mut w,
                    AreaSpec::Uniform(s_hp.pixel_area_sr()),
                    AreaSpec::PerCell(&a_tgt),
                    true,
                );
                (rp, ci, w)
            }
            other => {
                let s_desc = RingGridDesc::from_conservative_grid(other)?;
                let a_src = s_desc.cell_areas_user_order();
                let a_tgt = t_cs.cell_areas_sr();
                let (rp, ci, mut w) = build_cubed_vs_ring_csr(t_cs, &s_desc, true);
                finalize_csr_weights(
                    n_src,
                    n_tgt,
                    &rp,
                    &ci,
                    &mut w,
                    AreaSpec::PerCell(&a_src),
                    AreaSpec::PerCell(&a_tgt),
                    s_desc.is_global,
                );
                (rp, ci, w)
            }
        },
        (
            CubedSphereOrConservative::Conservative(_),
            CubedSphereOrConservative::Conservative(_),
        ) => {
            return Err(FullposError::InvalidArgument(
                "cubed_sphere conservative builder requires at least one CubedSphereSpec"
                    .to_string(),
            ));
        }
    };

    let row_ptr = row_ptr_usize.into_iter().map(|v| v as u64).collect();
    // Ensure clean finite positive weights
    for w in &mut weights {
        if !w.is_finite() || *w < 0.0 {
            *w = 0.0;
        }
    }
    Ok(CsrWeights {
        n_tgt,
        n_src,
        row_ptr,
        col_idx,
        weights,
    })
}

/// Bounded LRU cache of conservative [`CsrWeights`] plans involving [`CubedSphereSpec`].
pub struct CubedSphereConservativeCache {
    cache: BoundedLruCache<(Fingerprint, Fingerprint), CsrWeights>,
}

impl CubedSphereConservativeCache {
    /// Create a bounded LRU cache holding at most `capacity` conservative CSR plans.
    pub fn new(capacity: usize) -> Self {
        Self {
            cache: BoundedLruCache::new(capacity),
        }
    }

    /// Return a cached conservative CSR plan for `(src, tgt)`, building and inserting it on miss.
    pub fn get_or_build(
        &self,
        src: &CubedSphereOrConservative,
        tgt: &CubedSphereOrConservative,
    ) -> Result<Arc<CsrWeights>> {
        let key = (src.fingerprint(), tgt.fingerprint());
        self.cache
            .get_or_build_with(key, || build_cubed_sphere_conservative_csr(src, tgt))
    }

    /// Evict all cached cubed-sphere conservative CSR plans.
    pub fn clear(&self) {
        self.cache.clear();
    }

    /// Update the maximum cached entries and immediately evict oldest excess entries.
    pub fn set_max_entries(&self, max_entries: usize) {
        self.cache.set_max_entries(max_entries);
    }
}

static GLOBAL_CS_CONS_CACHE: OnceLock<CubedSphereConservativeCache> = OnceLock::new();

/// Return the global bounded LRU cache for cubed-sphere conservative CSR plans.
pub fn global_cubed_sphere_conservative_cache() -> &'static CubedSphereConservativeCache {
    GLOBAL_CS_CONS_CACHE.get_or_init(|| {
        CubedSphereConservativeCache::new(runtime_config::horizontal_plan_cache_size())
    })
}

/// Clear the global cubed-sphere conservative CSR plan cache.
pub fn clear_cubed_sphere_caches() {
    if let Some(cache) = GLOBAL_CS_CONS_CACHE.get() {
        cache.clear();
    }
}

pub(crate) fn sync_cubed_sphere_cache_limit() {
    if let Some(cache) = GLOBAL_CS_CONS_CACHE.get() {
        cache.set_max_entries(runtime_config::horizontal_plan_cache_size());
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use super::*;
    use crate::fe::{apply_fe_single, FeConnectivity, FeOptions};
    use crate::nabla::{nabla_divergence, nabla_gradient, NablaGrid, NablaOptions};
    use crate::weights::apply_csr_batch;
    use crate::MissingValueMode;
    use fullpos_core::constants::RA;

    #[test]
    fn cubed_sphere_areas_sum_to_4pi_r2_both_layouts() {
        for layout in [
            CubedSphereLayout::Equiangular,
            CubedSphereLayout::Equidistant,
        ] {
            for n in [1_usize, 4, 8, 24] {
                let spec = CubedSphereSpec::new(n, layout, RA).unwrap();
                let geom = spec.geometry().unwrap();
                let sum_sr: f64 = geom.cell_areas_sr.iter().copied().sum();
                let sum_m2: f64 = geom.cell_areas_m2.iter().copied().sum();
                let rel_sr = (sum_sr - 4.0 * PI).abs() / (4.0 * PI);
                let expected_m2 = 4.0 * PI * RA * RA;
                let rel_m2 = (sum_m2 - expected_m2).abs() / expected_m2;
                assert!(
                    rel_sr < 1.0e-13,
                    "{layout:?} C{n}: sum_sr rel err = {rel_sr}"
                );
                assert!(
                    rel_m2 < 1.0e-13,
                    "{layout:?} C{n}: sum_m2 rel err = {rel_m2}"
                );
                assert_eq!(geom.lats_deg.len(), 6 * n * n);
                assert_eq!(geom.corner_lats_deg.len(), 6 * (n + 1) * (n + 1));
            }
        }
    }

    #[test]
    fn cubed_sphere_dual_mesh_is_closed_2_manifold_for_all_n() {
        for n in [1_usize, 2, 5, 8, 16] {
            let spec = CubedSphereSpec::new(n, CubedSphereLayout::Equiangular, RA).unwrap();
            let mesh = spec.to_fe_mesh().unwrap();
            let v_count = mesh.lats_rad.len();
            let f_count = mesh.connectivity.n_cells();
            assert_eq!(v_count, 6 * n * n);
            assert_eq!(f_count, 6 * n * n + 2);

            let FeConnectivity::Mixed { offsets, vertices } = &mesh.connectivity else {
                panic!("expected Mixed connectivity");
            };
            let mut directed_edges: HashMap<(u32, u32), usize> = HashMap::new();
            let mut total_dual_area = 0.0_f64;
            for f in 0..f_count {
                let s = offsets[f] as usize;
                let e = offsets[f + 1] as usize;
                let m = e - s;
                assert!(m == 3 || m == 4);
                let mut poly_pts = Vec::with_capacity(m);
                for k in 0..m {
                    let u = vertices[s + k];
                    let v = vertices[s + ((k + 1) % m)];
                    *directed_edges.entry((u, v)).or_insert(0) += 1;
                    let lat = mesh.lats_rad[u as usize];
                    let lon = mesh.lons_rad[u as usize];
                    let (sl, cl) = lat.sin_cos();
                    let (so, co) = lon.sin_cos();
                    poly_pts.push([cl * co, cl * so, sl]);
                }
                // Check strictly CCW orientation & positive area
                if m == 3 {
                    let det = dot3(poly_pts[0], cross3(poly_pts[1], poly_pts[2]));
                    let denom = 1.0
                        + dot3(poly_pts[0], poly_pts[1])
                        + dot3(poly_pts[1], poly_pts[2])
                        + dot3(poly_pts[2], poly_pts[0]);
                    let area = 2.0 * det.atan2(denom);
                    assert!(area > 0.0, "C{n} corner tri {f} non-CCW area={area}");
                    total_dual_area += area;
                } else {
                    let p =
                        SpherePoly::from_quad([poly_pts[0], poly_pts[1], poly_pts[2], poly_pts[3]]);
                    let area = p.area_sr();
                    assert!(area > 0.0, "C{n} quad {f} non-CCW area={area}");
                    total_dual_area += area;
                }
            }
            for (&(u, v), &cnt) in &directed_edges {
                assert_eq!(cnt, 1, "C{n} duplicate directed edge ({u}, {v})");
                assert_eq!(
                    directed_edges.get(&(v, u)).copied().unwrap_or(0),
                    1,
                    "C{n} unmatched boundary edge ({u}, {v})"
                );
            }
            let e_count = directed_edges.len() / 2;
            assert_eq!(v_count as isize - e_count as isize + f_count as isize, 2);
            assert!(
                (total_dual_area - 4.0 * PI).abs() < 1.0e-11,
                "C{n} dual mesh area mismatch: {total_dual_area}"
            );
        }
    }

    #[test]
    fn cubed_sphere_conservative_and_fe_and_nabla_work_end_to_end() {
        let cs = CubedSphereSpec::new(8, CubedSphereLayout::Equiangular, RA).unwrap();
        let (cs_lat, cs_lon) = cs.center_latlon_rad();
        let cs_areas = cs.cell_areas_sr();

        // 1. Conservative C8 -> F8 exact conservation & constant preservation
        let nlat_f = 16_usize;
        let nlon_f = 32_usize;
        let f_lats: Vec<f64> = (0..nlat_f)
            .map(|j| HALF_PI - ((j as f64) + 0.5) * PI / (nlat_f as f64))
            .collect();
        let f_nloen = vec![nlon_f; nlat_f];
        let cg = ConservativeGrid::GaussianRings {
            lats_rad: f_lats.clone(),
            nloen: f_nloen.clone(),
            lon0_rad: 0.0,
            lat_bounds_rad: None,
        };
        let f_areas = crate::conservative::grid_cell_areas(&cg).unwrap();
        let csr = build_cubed_sphere_conservative_csr(
            &CubedSphereOrConservative::CubedSphere(cs),
            &CubedSphereOrConservative::Conservative(cg),
        )
        .unwrap();

        let f_src: Vec<f64> = cs_lat
            .iter()
            .zip(cs_lon.iter())
            .map(|(&la, &lo)| 280.0 + 10.0 * la.cos() * lo.cos())
            .collect();
        let f_tgt = apply_csr_batch(
            &csr.row_ptr,
            &csr.col_idx,
            &csr.weights,
            cs.npoints(),
            &f_src,
            1,
            None,
            MissingValueMode::MissingIfAll,
        )
        .unwrap();
        let int_src: f64 = f_src.iter().zip(cs_areas.iter()).map(|(v, a)| v * a).sum();
        let int_tgt: f64 = f_tgt.iter().zip(f_areas.iter()).map(|(v, a)| v * a).sum();
        assert!((int_src - int_tgt).abs() / int_src.abs() < 1.0e-13);

        // 2. FE interpolation C8 -> regular points across cube edges & corners
        let mesh = cs.to_fe_mesh().unwrap();
        let tgt_lats = vec![0.0_f64, 0.75, -0.75, 0.615_479_7, -0.615_479_7];
        let tgt_lons = vec![FRAC_PI_4, 0.75 * PI, 1.75 * PI, FRAC_PI_4, 1.25 * PI];
        let fe_out = apply_fe_single(
            &f_src,
            &mesh,
            &tgt_lats,
            &tgt_lons,
            None,
            None,
            FeOptions::default(),
        )
        .unwrap();
        assert!(fe_out.iter().all(|v| v.is_finite()));

        // 3. Nabla gradient & divergence on C8
        let nabla_grid = NablaGrid::UnstructuredMesh(mesh);
        let (gx, gy) =
            nabla_gradient(&f_src, 1, &nabla_grid, None, NablaOptions::default()).unwrap();
        assert_eq!(gx.len(), cs.npoints());
        assert_eq!(gy.len(), cs.npoints());
        let div =
            nabla_divergence(&gx, &gy, 1, &nabla_grid, None, NablaOptions::default()).unwrap();
        assert!(div.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn test_equator_crossing_band_preserves_south_pole_panel5_conservation() {
        // Direct clip_lune_poly_z_band test on a South-Pole-touching lune polygon with z_lo < 0 < z_hi
        let z_cap = -(1.0 / 3.0_f64).sqrt();
        let r_cap = (1.0 - z_cap * z_cap).sqrt();
        let sp_quad = [
            [0.0, 0.0, -1.0],
            [0.0, r_cap, z_cap],
            [r_cap, 0.0, z_cap],
            [0.5 * r_cap, 0.5 * r_cap, z_cap],
        ];
        // Build an exact convex South-Pole-touching polygon inside lune [0, pi/3]
        let p_sp = SpherePoly::from_quad([
            [0.0, 0.0, -1.0],
            [r_cap * (PI / 3.0).cos(), r_cap * (PI / 3.0).sin(), z_cap],
            [r_cap, 0.0, z_cap],
            [r_cap, 0.0, z_cap],
        ])
        .clip_halfspace([-(0.0_f64).sin(), (0.0_f64).cos(), 0.0])
        .clip_halfspace([(PI / 3.0).sin(), -(PI / 3.0).cos(), 0.0]);
        let _ = sp_quad;
        let area_exact = p_sp.area_sr();
        let area_cross = clip_lune_poly_z_band(&p_sp, -1.0, 0.35);
        let area_split =
            clip_lune_poly_z_band(&p_sp, -1.0, 0.0) + clip_lune_poly_z_band(&p_sp, 0.0, 0.35);
        assert!(area_exact > 0.1);
        assert!((area_cross - area_exact).abs() < 1.0e-12);
        assert!((area_split - area_exact).abs() < 1.0e-12);

        // Asymmetric equator-crossing global lat-lon grid: row 0 [+20, +90], row 1 [-90, +20]
        let ll_lats = [60.0_f64 * PI / 180.0, -20.0_f64 * PI / 180.0];
        let ll_lons = [0.0, 0.5 * PI, PI, 1.5 * PI];
        let ll_lat_edges = [HALF_PI, 20.0_f64 * PI / 180.0, -HALF_PI];
        let ll_lon_edges = [-0.25 * PI, 0.25 * PI, 0.75 * PI, 1.25 * PI, 1.75 * PI];
        let mut ll_areas = Vec::with_capacity(8);
        for r in 0..2 {
            let dz = ll_lat_edges[r].sin() - ll_lat_edges[r + 1].sin();
            for _ in 0..4 {
                ll_areas.push(dz * 0.5 * PI);
            }
        }
        let ll_cg = ConservativeGrid::RegularLatLon {
            lats_rad: ll_lats.to_vec(),
            lons_rad: ll_lons.to_vec(),
            lat_bounds_rad: Some(ll_lat_edges.to_vec()),
            lon_bounds_rad: Some(ll_lon_edges.to_vec()),
        };

        for layout in [
            CubedSphereLayout::Equiangular,
            CubedSphereLayout::Equidistant,
        ] {
            for n in [1_usize, 2, 3, 4] {
                let cs = CubedSphereSpec::new(n, layout, RA).unwrap();
                let cs_areas = cs.cell_areas_sr();

                // LL -> CubedSphere
                let csr_to_cs = build_cubed_sphere_conservative_csr(
                    &CubedSphereOrConservative::Conservative(ll_cg.clone()),
                    &CubedSphereOrConservative::CubedSphere(cs),
                )
                .unwrap();
                let ones_ll = vec![1.0_f64; 8];
                let out_cs = apply_csr_batch(
                    &csr_to_cs.row_ptr,
                    &csr_to_cs.col_idx,
                    &csr_to_cs.weights,
                    8,
                    &ones_ll,
                    1,
                    None,
                    MissingValueMode::MissingIfAll,
                )
                .unwrap();
                for (idx, &v) in out_cs.iter().enumerate() {
                    assert!(
                        (v - 1.0).abs() < 1.0e-12,
                        "n={n} layout={layout:?} cell={idx}: v={v}"
                    );
                }

                // CubedSphere -> LL with localized Panel-5 South Pole pulse
                let csr_to_ll = build_cubed_sphere_conservative_csr(
                    &CubedSphereOrConservative::CubedSphere(cs),
                    &CubedSphereOrConservative::Conservative(ll_cg.clone()),
                )
                .unwrap();
                let mut pulse = vec![0.0_f64; cs.npoints()];
                let p5_start = 5 * n * n;
                for v in &mut pulse[p5_start..p5_start + n * n] {
                    *v = 1.0;
                }
                let out_ll = apply_csr_batch(
                    &csr_to_ll.row_ptr,
                    &csr_to_ll.col_idx,
                    &csr_to_ll.weights,
                    cs.npoints(),
                    &pulse,
                    1,
                    None,
                    MissingValueMode::MissingIfAll,
                )
                .unwrap();
                let mass_src: f64 = pulse.iter().zip(cs_areas.iter()).map(|(v, a)| v * a).sum();
                let mass_tgt: f64 = out_ll.iter().zip(ll_areas.iter()).map(|(v, a)| v * a).sum();
                assert!(
                    (mass_src - mass_tgt).abs() < 1.0e-12,
                    "n={n} layout={layout:?}: mass_src={mass_src}, mass_tgt={mass_tgt}"
                );
            }
        }
    }

    #[test]
    fn cubed_quad_to_lon_z_polys_handles_polar_and_non_polar_cells() {
        for n in [1_usize, 2, 3, 4] {
            let cs = CubedSphereSpec::new(n, CubedSphereLayout::Equiangular, RA).unwrap();
            let (_, edge_1d) = gnomonic_1d_axes(n, cs.layout);
            let mut saw_polar = false;
            let mut saw_non_polar = false;
            for p in 0..6 {
                for j in 0..n {
                    for i in 0..n {
                        let q = cubed_cell_quad(&edge_1d, p, j, i);
                        let polys = cubed_quad_to_lon_z_polys(
                            q,
                            p,
                            edge_1d[i],
                            edge_1d[i + 1],
                            edge_1d[j],
                            edge_1d[j + 1],
                        );
                        assert!(polys.n_polys <= 4);
                        assert!(polys.offsets[polys.n_polys] <= LON_Z_MAX_PTS);
                        if polys.touches_pole {
                            saw_polar = true;
                            assert!(p == 4 || p == 5);
                            assert!(polys.n_polys >= 1);
                            for k in 0..polys.n_polys {
                                let poly = polys.poly(k);
                                assert!(poly.len() >= 4 && poly.len() <= LON_Z_SUB + 3);
                                assert!(poly
                                    .iter()
                                    .all(|pt| pt[0].is_finite() && pt[1].is_finite()));
                            }
                        } else {
                            saw_non_polar = true;
                            assert_eq!(polys.n_polys, 1);
                            assert_eq!(polys.poly(0).len(), 4 * LON_Z_SUB);
                            assert!(polys
                                .all_pts()
                                .iter()
                                .all(|pt| pt[0].is_finite() && pt[1].is_finite()));
                        }
                    }
                }
            }
            assert!(saw_polar, "C{n} should contain polar-touching cells");
            assert!(saw_non_polar, "C{n} should contain non-polar cells");
        }
    }

    #[test]
    fn cubed_sphere_csr_small_grid_and_target_parity() {
        let cs = CubedSphereSpec::new(16, CubedSphereLayout::Equiangular, RA).unwrap();
        let nlat = 48_usize;
        let nlon = 96_usize;
        let ring = ConservativeGrid::GaussianRings {
            lats_rad: (0..nlat)
                .map(|j| HALF_PI - ((j as f64) + 0.5) * PI / (nlat as f64))
                .collect(),
            nloen: vec![nlon; nlat],
            lon0_rad: 0.0,
            lat_bounds_rad: None,
        };
        let hp_ring = HealpixGridSpec::new(16, HealpixOrder::Ring).unwrap();
        let hp_nest = HealpixGridSpec::new(16, HealpixOrder::Nested).unwrap();

        let cs_ref = CubedSphereOrConservative::CubedSphere(cs);
        let ring_ref = CubedSphereOrConservative::Conservative(ring);
        let hp_ring_ref =
            CubedSphereOrConservative::Conservative(ConservativeGrid::Healpix(hp_ring));
        let hp_nest_ref =
            CubedSphereOrConservative::Conservative(ConservativeGrid::Healpix(hp_nest));

        let cs_small = CubedSphereSpec::new(4, CubedSphereLayout::Equiangular, RA).unwrap();
        assert!(cs_small.npoints() < CELL_TILE);
        let cs_small_ref = CubedSphereOrConservative::CubedSphere(cs_small);

        for (label, src, tgt) in [
            ("C16 -> Ring", &cs_ref, &ring_ref),
            ("C16 -> H16(Ring)", &cs_ref, &hp_ring_ref),
            ("C16 -> H16(Nested)", &cs_ref, &hp_nest_ref),
            ("Ring -> C16", &ring_ref, &cs_ref),
            ("H16(Ring) -> C16", &hp_ring_ref, &cs_ref),
            ("H16(Nested) -> C16", &hp_nest_ref, &cs_ref),
            ("C4 -> Ring", &cs_small_ref, &ring_ref),
            ("Ring -> C4", &ring_ref, &cs_small_ref),
            ("C4 -> H16(Ring)", &cs_small_ref, &hp_ring_ref),
            ("H16(Ring) -> C4", &hp_ring_ref, &cs_small_ref),
            ("C4 -> H16(Nested)", &cs_small_ref, &hp_nest_ref),
        ] {
            let csr = build_cubed_sphere_conservative_csr(src, tgt).unwrap();
            let ones = vec![1.0_f64; csr.n_src];
            let out = apply_csr_batch(
                &csr.row_ptr,
                &csr.col_idx,
                &csr.weights,
                csr.n_src,
                &ones,
                1,
                None,
                MissingValueMode::MissingIfAll,
            )
            .unwrap();
            for (idx, &v) in out.iter().enumerate() {
                assert!(
                    (v - 1.0).abs() < 1.0e-11,
                    "{label}: constant field mismatch at row {idx}: {v}"
                );
            }
        }
    }

    #[test]
    fn poly_z_bounds_handles_interior_poles_non_polar_and_degenerate_edges() {
        for layout in [
            CubedSphereLayout::Equiangular,
            CubedSphereLayout::Equidistant,
        ] {
            for n in [1_usize, 3, 5] {
                let (_, edge_1d) = gnomonic_1d_axes(n, layout);
                let mid = n / 2;

                // Panel 4 center cell strictly contains the North Pole (+Z).
                let np_quad = cubed_cell_quad(&edge_1d, 4, mid, mid);
                let (np_lo, np_hi) = quad_z_bounds(np_quad);
                assert_eq!(np_hi, 1.0, "{layout:?} C{n} panel 4 center z_max");
                assert!(np_lo > 0.0 && np_lo < 1.0);
                assert_eq!(poly_z_bounds(&np_quad), (np_lo, np_hi));

                // Panel 5 center cell strictly contains the South Pole (-Z).
                let sp_quad = cubed_cell_quad(&edge_1d, 5, mid, mid);
                let (sp_lo, sp_hi) = quad_z_bounds(sp_quad);
                assert_eq!(sp_lo, -1.0, "{layout:?} C{n} panel 5 center z_min");
                assert!(sp_hi < 0.0 && sp_hi > -1.0);
                assert_eq!(poly_z_bounds(&sp_quad), (sp_lo, sp_hi));

                // Non-polar cells on all panels must not expand to +/-1.0.
                if n > 1 {
                    for panel in 0..6 {
                        for j in 0..n {
                            for i in 0..n {
                                if (panel == 4 || panel == 5) && i == mid && j == mid {
                                    continue;
                                }
                                let q = cubed_cell_quad(&edge_1d, panel, j, i);
                                let (z_lo, z_hi) = quad_z_bounds(q);
                                assert!(
                                    z_hi < 1.0 - 1.0e-6,
                                    "{layout:?} C{n} p={panel} ({j},{i}) unexpected z_max={z_hi}"
                                );
                                assert!(
                                    z_lo > -1.0 + 1.0e-6,
                                    "{layout:?} C{n} p={panel} ({j},{i}) unexpected z_min={z_lo}"
                                );
                            }
                        }
                    }
                }
            }
        }

        // Degenerate polygons (< 3 vertices) must not trigger pole expansion.
        let (two_lo, two_hi) = poly_z_bounds(&[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]);
        assert!(two_lo.abs() < 1.0e-12 && two_hi.abs() < 1.0e-12);

        // Degenerate meridian-only polygon (all edges have nz == 0) must not expand to +/-1.0.
        let z_mid = 0.5_f64;
        let r_mid = (1.0 - z_mid * z_mid).sqrt();
        let meridian_poly = [
            [r_mid, 0.0, z_mid],
            [1.0, 0.0, 0.0],
            [r_mid, 0.0, -z_mid],
            [1.0, 0.0, 0.0],
        ];
        let (m_lo, m_hi) = poly_z_bounds(&meridian_poly);
        assert!((m_lo + z_mid).abs() < 1.0e-12 && (m_hi - z_mid).abs() < 1.0e-12);

        // Equatorial hemisphere triangles (nz == +/-1, one_m_nz2 == 0) still detect interior poles.
        let eq_ccw = [
            [1.0, 0.0, 0.0],
            [-0.5, 0.75_f64.sqrt(), 0.0],
            [-0.5, -0.75_f64.sqrt(), 0.0],
        ];
        let (eq_n_lo, eq_n_hi) = poly_z_bounds(&eq_ccw);
        assert!(eq_n_lo.abs() < 1.0e-12 && eq_n_hi == 1.0);
        let eq_cw = [eq_ccw[0], eq_ccw[2], eq_ccw[1]];
        let (eq_s_lo, eq_s_hi) = poly_z_bounds(&eq_cw);
        assert!(eq_s_lo == -1.0 && eq_s_hi.abs() < 1.0e-12);
    }

    #[test]
    fn odd_cubed_sphere_conservative_csr_preserves_polar_caps_all_targets() {
        let regular_ll_5deg = {
            let nlat = 36_usize;
            let nlon = 72_usize;
            let dlat = PI / (nlat as f64);
            let dlon = TWO_PI / (nlon as f64);
            let lats_rad: Vec<f64> = (0..nlat)
                .map(|j| HALF_PI - ((j as f64) + 0.5) * dlat)
                .collect();
            let lons_rad: Vec<f64> = (0..nlon).map(|i| (i as f64) * dlon).collect();
            let lat_bounds_rad: Vec<f64> =
                (0..=nlat).map(|j| HALF_PI - (j as f64) * dlat).collect();
            let lon_bounds_rad: Vec<f64> = (0..=nlon).map(|i| ((i as f64) - 0.5) * dlon).collect();
            ConservativeGrid::RegularLatLon {
                lats_rad,
                lons_rad,
                lat_bounds_rad: Some(lat_bounds_rad),
                lon_bounds_rad: Some(lon_bounds_rad),
            }
        };

        let gaussian_rings = {
            let nlat = 18_usize;
            let lats_rad: Vec<f64> = (0..nlat)
                .map(|j| HALF_PI - ((j as f64) + 0.5) * PI / (nlat as f64))
                .collect();
            let nloen: Vec<usize> = (0..nlat)
                .map(|j| {
                    let ring_from_pole = j.min(nlat - 1 - j);
                    16 + 4 * ring_from_pole
                })
                .collect();
            ConservativeGrid::GaussianRings {
                lats_rad,
                nloen,
                lon0_rad: 0.0,
                lat_bounds_rad: None,
            }
        };

        let healpix_grid =
            ConservativeGrid::Healpix(HealpixGridSpec::new(16, HealpixOrder::Ring).unwrap());

        let targets = [
            ("RegularLatLon", regular_ll_5deg),
            ("GaussianRings", gaussian_rings),
            ("Healpix", healpix_grid),
        ];

        for (target_name, cg) in &targets {
            let cg_areas = crate::conservative::grid_cell_areas(cg).unwrap();
            let n_cg = cg_areas.len();
            let ones_cg = vec![1.0_f64; n_cg];

            for layout in [
                CubedSphereLayout::Equiangular,
                CubedSphereLayout::Equidistant,
            ] {
                for n in [1_usize, 3, 5] {
                    let cs = CubedSphereSpec::new(n, layout, RA).unwrap();
                    let cs_areas = cs.cell_areas_sr();
                    let n_cs = cs.npoints();
                    let mid = n / 2;
                    let np_idx = 4 * n * n + mid * n + mid;
                    let sp_idx = 5 * n * n + mid * n + mid;

                    // Forward: CubedSphere -> Target
                    let csr_fwd = build_cubed_sphere_conservative_csr(
                        &CubedSphereOrConservative::CubedSphere(cs),
                        &CubedSphereOrConservative::Conservative(cg.clone()),
                    )
                    .unwrap();
                    let zero_weight_rows = (0..n_cg)
                        .filter(|&r| csr_fwd.row_ptr[r] == csr_fwd.row_ptr[r + 1])
                        .count();
                    assert_eq!(
                        zero_weight_rows, 0,
                        "fwd {target_name} {layout:?} C{n}: {zero_weight_rows} empty target rows"
                    );

                    let ones_cs = vec![1.0_f64; n_cs];
                    let out_ones_cg = apply_csr_batch(
                        &csr_fwd.row_ptr,
                        &csr_fwd.col_idx,
                        &csr_fwd.weights,
                        n_cs,
                        &ones_cs,
                        1,
                        None,
                        MissingValueMode::MissingIfAll,
                    )
                    .unwrap();
                    for (idx, &v) in out_ones_cg.iter().enumerate() {
                        assert!(
                            (v - 1.0).abs() < 1.0e-10,
                            "fwd const {target_name} {layout:?} C{n} cell={idx}: v={v}"
                        );
                    }

                    // Polar-cap mass conservation (North & South Pole center cells).
                    for (pole_name, pole_idx) in [("NP", np_idx), ("SP", sp_idx)] {
                        let mut pulse = vec![0.0_f64; n_cs];
                        pulse[pole_idx] = 1.0;
                        let remapped = apply_csr_batch(
                            &csr_fwd.row_ptr,
                            &csr_fwd.col_idx,
                            &csr_fwd.weights,
                            n_cs,
                            &pulse,
                            1,
                            None,
                            MissingValueMode::MissingIfAll,
                        )
                        .unwrap();
                        let mass_src = cs_areas[pole_idx];
                        let mass_tgt: f64 = remapped
                            .iter()
                            .zip(cg_areas.iter())
                            .map(|(v, a)| v * a)
                            .sum();
                        let rel_err = (mass_src - mass_tgt).abs() / mass_src;
                        assert!(
                            rel_err < 1.0e-10,
                            "fwd {pole_name} {target_name} {layout:?} C{n}: src={mass_src}, tgt={mass_tgt}, rel={rel_err}"
                        );
                    }

                    // Reverse: Target -> CubedSphere
                    let csr_rev = build_cubed_sphere_conservative_csr(
                        &CubedSphereOrConservative::Conservative(cg.clone()),
                        &CubedSphereOrConservative::CubedSphere(cs),
                    )
                    .unwrap();
                    let zero_cs_rows = (0..n_cs)
                        .filter(|&r| csr_rev.row_ptr[r] == csr_rev.row_ptr[r + 1])
                        .count();
                    assert_eq!(
                        zero_cs_rows, 0,
                        "rev {target_name} {layout:?} C{n}: {zero_cs_rows} empty CS rows"
                    );

                    let out_ones_cs = apply_csr_batch(
                        &csr_rev.row_ptr,
                        &csr_rev.col_idx,
                        &csr_rev.weights,
                        n_cg,
                        &ones_cg,
                        1,
                        None,
                        MissingValueMode::MissingIfAll,
                    )
                    .unwrap();
                    for (idx, &v) in out_ones_cs.iter().enumerate() {
                        assert!(
                            (v - 1.0).abs() < 1.0e-10,
                            "rev const {target_name} {layout:?} C{n} cell={idx}: v={v}"
                        );
                    }

                    // Reverse polar-cap mass conservation: pulse on first & last target cells (poles).
                    let mut polar_pulse = vec![0.0_f64; n_cg];
                    polar_pulse[0] = 1.0;
                    polar_pulse[n_cg - 1] = 1.0;
                    let remapped_cs = apply_csr_batch(
                        &csr_rev.row_ptr,
                        &csr_rev.col_idx,
                        &csr_rev.weights,
                        n_cg,
                        &polar_pulse,
                        1,
                        None,
                        MissingValueMode::MissingIfAll,
                    )
                    .unwrap();
                    let mass_src = cg_areas[0] + cg_areas[n_cg - 1];
                    let mass_tgt: f64 = remapped_cs
                        .iter()
                        .zip(cs_areas.iter())
                        .map(|(v, a)| v * a)
                        .sum();
                    let rel_err = (mass_src - mass_tgt).abs() / mass_src;
                    assert!(
                        rel_err < 1.0e-10,
                        "rev polar mass {target_name} {layout:?} C{n}: src={mass_src}, tgt={mass_tgt}, rel={rel_err}"
                    );
                    assert!(
                        remapped_cs[np_idx] > 0.0 && remapped_cs[sp_idx] > 0.0,
                        "rev polar cells {target_name} {layout:?} C{n}: np={}, sp={}",
                        remapped_cs[np_idx],
                        remapped_cs[sp_idx]
                    );
                }
            }
        }
    }
}
