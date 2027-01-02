//! Pure-Rust Arakawa-C staggered ocean grid operators and flux-conservative vector regridding.
//!
//! Designed for NEMO / `ORCA`, `MITgcm`, `MOM6`, and coupled ERA6 ocean-atmosphere grids:
//! - Automatic 3D spherical great-circle metric (`e1t/e2t/e1u/e2u/e1v/e2v/e1f/e2f`) and
//!   staggered `U`/`V`/`F` coordinate inference when omitted, plus `tmask`/`umask`/`vmask`/`fmask`
//!   coastline mask derivation.
//! - Exact periodic east–west wrapping (`periodic_x`) and tripolar Arctic north-fold seam
//!   handling (`north_fold = "none" | "T" | "F"`, matching NEMO ORCA T-pivot & F-pivot
//!   sign-flipping continuity).
//! - Single-pass Rayon-parallel discrete operators with zero 3D intermediate scratch and
//!   [`ZeroAllocFloat`] outputs in native `f32`/`f64`:
//!   - [`cgrid_divergence`]: exact finite-volume `T`-cell divergence with optional `e3u/e3v/e3t`.
//!   - [`cgrid_vorticity`]: exact `F`-point Kelvin–Stokes relative vorticity with `fmask` &
//!     `free_slip` / `no_slip` / `masked` coastline boundary options.
//!   - [`cgrid_to_agrid`] & [`agrid_to_cgrid`]: flux/metric-weighted staggered face-to-center
//!     and center-to-face vector reconstruction with zero cross-coastline bleeding and optional
//!     3D spherical rotation between grid-relative and geographic `(u, v)`.
//! - [`regrid_cgrid_vector`]: coastline-masked wet-only flux conversion -> 3D spherical
//!   Cartesian vector rotation (`vector.rs`) -> conservative spherical quad-overlap or chosen
//!   horizontal weight engine with coupled `(u, v)` wet-mask normalization -> geographic A-grid
//!   or target `ArakawaCGrid` `(U, V)` face projection.

use std::sync::{Arc, OnceLock};

use fullpos_core::streaming::{
    par_all_range, par_any_range, par_chunks_mut, par_chunks_mut_2, par_chunks_mut_3,
    par_for_each_vec, par_map_collect_with_scratch,
};

use fullpos_core::{
    fij_corner_to_z_lon, runtime_config, FullposError, FullposFloat, HealpixOrder, Result,
};

use crate::conservative::{
    clip_halfplane, csr_slab_budget_bytes, target_tile_size, ConservativeGrid, Poly2D,
    RingGridDesc, RingLonSpec,
};
use crate::fe::{FeMesh, FeMissingMode, FeOptions, FePlan, FeProjectionFail, FeQuadMode};
use crate::knn::{KnnPick, KnnPlan};
use crate::nonlinear::MissingValueMode;
use crate::plan::{should_parallelize, BoundedLruCache, Fingerprint};
use crate::spatial::{
    chord2_to_arc_rad, cross3, dist2_xyz, dot3, latlon_to_unit_xyz, normalize3, sub3, KdScratch,
    SphereKdTree,
};
use crate::vector::{
    apply_weights_csr_vector_with_bases_into, build_source_bases, curvilinear_rotation_angles,
    ZeroAllocFloat,
};
use crate::voronoi::{VoronoiConfig, VoronoiPlan};
use crate::weights::CsrWeights;

const PI: f64 = core::f64::consts::PI;
const TWO_PI: f64 = 2.0 * PI;
const CGRID_STRIP_FRAMES: usize = 4;

// ---------------------------------------------------------------------------
// Public configuration enums & grid geometry structs
// ---------------------------------------------------------------------------

/// Tripolar Arctic north-fold pivot convention (NEMO `ORCA` `jperio` / `c_NFtype`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum NorthFold {
    /// Open or non-tripolar northern boundary.
    #[default]
    None,
    /// T-pivot north fold: fold line passes through `T(ny-1, *)` and `U(ny-1, *)`.
    TPivot,
    /// F-pivot north fold: fold line passes through `V(ny-1, *)` and `F(ny-1, *)`.
    FPivot,
}

impl NorthFold {
    /// Parse a north-fold identifier (`"none"`, `"T"`, `"F"`).
    pub fn parse(name: &str) -> Result<Self> {
        match name.trim().to_ascii_lowercase().replace('-', "_").as_str() {
            "none" | "off" | "false" | "" => Ok(Self::None),
            "t" | "t_pivot" | "tpivot" => Ok(Self::TPivot),
            "f" | "f_pivot" | "fpivot" => Ok(Self::FPivot),
            other => Err(FullposError::InvalidArgument(format!(
                "unknown north_fold {other:?}; expected 'none', 'T', or 'F'"
            ))),
        }
    }

    #[inline]
    fn code(self) -> u64 {
        match self {
            Self::None => 0,
            Self::TPivot => 1,
            Self::FPivot => 2,
        }
    }
}

/// Lateral coastline boundary treatment for [`cgrid_vorticity`] on `F`-points.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum CoastlineSlip {
    /// Tangential shear vanishes on coastal `F`-points (`!fmask` with >= 1 wet face -> `0.0`).
    #[default]
    FreeSlip,
    /// Zero tangential velocity on dry faces (`!fmask` with >= 1 wet face evaluates Kelvin–Stokes).
    NoSlip,
    /// Mask every `!fmask` `F`-point directly to `NaN`.
    Masked,
}

impl CoastlineSlip {
    /// Parse a coastline slip option (`"free_slip"`, `"no_slip"`, `"masked"`).
    pub fn parse(name: &str) -> Result<Self> {
        match name.trim().to_ascii_lowercase().replace('-', "_").as_str() {
            "free_slip" | "freeslip" | "free" => Ok(Self::FreeSlip),
            "no_slip" | "noslip" | "none" => Ok(Self::NoSlip),
            "masked" | "mask" | "nan" => Ok(Self::Masked),
            other => Err(FullposError::InvalidArgument(format!(
                "unknown coastline slip option {other:?}; expected 'free_slip', 'no_slip', or 'masked'"
            ))),
        }
    }
}

/// Face-to-center / center-to-face reconstruction weighting scheme.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum StaggerWeighting {
    /// Flux/cross-section weighted (`e2u` / `e1v`, optionally `* e3u` / `e3v`).
    #[default]
    Flux,
    /// Face area / cell area weighted (`e1u * e2u`, `e1v * e2v`, or `e1t * e2t`).
    Metric,
    /// Cell area weighted (`e1t * e2t`) for center-to-face averaging.
    Area,
    /// Unweighted arithmetic mean (`0.5`).
    Arithmetic,
}

impl StaggerWeighting {
    /// Parse a stagger weighting scheme (`"flux"`, `"metric"`, `"area"`, `"arithmetic"`).
    pub fn parse(name: &str) -> Result<Self> {
        match name.trim().to_ascii_lowercase().replace('-', "_").as_str() {
            "flux" | "transport" => Ok(Self::Flux),
            "metric" => Ok(Self::Metric),
            "area" => Ok(Self::Area),
            "arithmetic" | "mean" | "uniform" => Ok(Self::Arithmetic),
            other => Err(FullposError::InvalidArgument(format!(
                "unknown stagger weighting {other:?}; expected 'flux', 'metric', 'area', or 'arithmetic'"
            ))),
        }
    }
}

/// Coastline normal-velocity boundary policy in [`cgrid_to_agrid`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum CoastlineMode {
    /// Impermeable coastline (`u_dry = 0.0`, keeping the full metric denominator).
    #[default]
    ZeroFlux,
    /// Renormalize over wet adjacent faces only (constant-preserving near coastlines).
    WetOnly,
}

impl CoastlineMode {
    /// Parse a coastline mode (`"zero_flux"` or `"wet_only"`).
    pub fn parse(name: &str) -> Result<Self> {
        match name.trim().to_ascii_lowercase().replace('-', "_").as_str() {
            "zero_flux" | "zero_wall" | "impermeable" => Ok(Self::ZeroFlux),
            "wet_only" | "renormalize" => Ok(Self::WetOnly),
            other => Err(FullposError::InvalidArgument(format!(
                "unknown coastline_mode {other:?}; expected 'zero_flux' or 'wet_only'"
            ))),
        }
    }
}

/// Spatial regridding weight engine for [`regrid_cgrid_vector`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum CGridRegridMethod {
    /// Area-weighted spherical quad-overlap conservative regridding.
    #[default]
    Conservative,
    /// Isoparametric 2D curvilinear finite-element (`FE` / bilinear) interpolation.
    Fe,
    /// Nearest wet/grid neighbor interpolation.
    Nearest,
    /// Inverse-distance weighted `k`-nearest neighbor interpolation (`k=4`).
    Knn,
    /// Spherical Voronoi dual-cell area/mean regridding.
    Voronoi,
}

impl CGridRegridMethod {
    /// Parse a staggered regridding method name.
    pub fn parse(name: &str) -> Result<Self> {
        match name.trim().to_ascii_lowercase().replace('-', "_").as_str() {
            "conservative" | "area_weighted" | "gridbox" => Ok(Self::Conservative),
            "fe" | "finite_element" | "bilinear" | "linear" => Ok(Self::Fe),
            "nearest" | "nearest_neighbour" | "nearest_neighbor" | "nn" => Ok(Self::Nearest),
            "knn" | "k_nearest" | "knearest" => Ok(Self::Knn),
            "voronoi" => Ok(Self::Voronoi),
            other => Err(FullposError::InvalidArgument(format!(
                "unsupported regrid_staggered_vector method {other:?}; expected 'conservative', 'fe', 'bilinear', 'nearest', 'knn', or 'voronoi'"
            ))),
        }
    }

    #[inline]
    fn code(self) -> u64 {
        match self {
            Self::Conservative => 1,
            Self::Fe => 2,
            Self::Nearest => 3,
            Self::Knn => 4,
            Self::Voronoi => 5,
        }
    }
}

/// Complete inferred Arakawa-C staggered grid coordinates \[radians\], metrics \[m\], and masks.
///
/// Follows NEMO/`ORCA` staggering where `U(j, i)` sits at `(j, i + 1/2)`, `V(j, i)`
/// at `(j + 1/2, i)`, and `F(j, i)` at `(j + 1/2, i + 1/2)` relative to `T(j, i)`.
#[derive(Debug, Clone)]
pub struct CGridGeometry {
    pub ny: usize,
    pub nx: usize,
    pub periodic_x: bool,
    pub north_fold: NorthFold,
    pub radius: f64,
    pub t_lat_rad: Vec<f64>,
    pub t_lon_rad: Vec<f64>,
    pub u_lat_rad: Vec<f64>,
    pub u_lon_rad: Vec<f64>,
    pub v_lat_rad: Vec<f64>,
    pub v_lon_rad: Vec<f64>,
    pub f_lat_rad: Vec<f64>,
    pub f_lon_rad: Vec<f64>,
    pub e1t: Vec<f64>,
    pub e2t: Vec<f64>,
    pub e1u: Vec<f64>,
    pub e2u: Vec<f64>,
    pub e1v: Vec<f64>,
    pub e2v: Vec<f64>,
    pub e1f: Vec<f64>,
    pub e2f: Vec<f64>,
    pub tmask: Vec<bool>,
    pub umask: Vec<bool>,
    pub vmask: Vec<bool>,
    pub fmask: Vec<bool>,
}

/// Borrowed view of Arakawa-C grid slices (for zero-copy PyO3 calls).
#[derive(Clone, Copy)]
pub struct CGridView<'a> {
    pub ny: usize,
    pub nx: usize,
    pub periodic_x: bool,
    pub north_fold: NorthFold,
    pub t_lat_rad: &'a [f64],
    pub t_lon_rad: &'a [f64],
    pub u_lat_rad: &'a [f64],
    pub u_lon_rad: &'a [f64],
    pub v_lat_rad: &'a [f64],
    pub v_lon_rad: &'a [f64],
    pub f_lat_rad: &'a [f64],
    pub f_lon_rad: &'a [f64],
    pub e1t: &'a [f64],
    pub e2t: &'a [f64],
    pub e1u: &'a [f64],
    pub e2u: &'a [f64],
    pub e1v: &'a [f64],
    pub e2v: &'a [f64],
    pub e1f: &'a [f64],
    pub e2f: &'a [f64],
    pub tmask: &'a [bool],
    pub umask: &'a [bool],
    pub vmask: &'a [bool],
    pub fmask: &'a [bool],
}

impl CGridGeometry {
    /// Return a borrowed [`CGridView`] over this owned geometry.
    pub fn as_view(&self) -> CGridView<'_> {
        CGridView {
            ny: self.ny,
            nx: self.nx,
            periodic_x: self.periodic_x,
            north_fold: self.north_fold,
            t_lat_rad: &self.t_lat_rad,
            t_lon_rad: &self.t_lon_rad,
            u_lat_rad: &self.u_lat_rad,
            u_lon_rad: &self.u_lon_rad,
            v_lat_rad: &self.v_lat_rad,
            v_lon_rad: &self.v_lon_rad,
            f_lat_rad: &self.f_lat_rad,
            f_lon_rad: &self.f_lon_rad,
            e1t: &self.e1t,
            e2t: &self.e2t,
            e1u: &self.e1u,
            e2u: &self.e2u,
            e1v: &self.e1v,
            e2v: &self.e2v,
            e1f: &self.e1f,
            e2f: &self.e2f,
            tmask: &self.tmask,
            umask: &self.umask,
            vmask: &self.vmask,
            fmask: &self.fmask,
        }
    }
}

/// Optional vertical scale factors `e3` (either 2D `ny * nx` or 3D `n_outer * ny * nx`),
/// supporting zero-copy `f64` and `f32` slices (widened to `f64` in-register on read).
#[derive(Clone, Copy)]
pub enum E3Slice<'a> {
    None,
    Surface(&'a [f64]),
    Volume(&'a [f64]),
    SurfaceF32(&'a [f32]),
    VolumeF32(&'a [f32]),
}

/// Frame-local view of [`E3Slice`] with three variants so inner cell loops avoid
/// per-element `frame * npts` indexing and extra discriminant checks.
#[derive(Clone, Copy)]
enum FrameE3<'a> {
    None,
    F64(&'a [f64]),
    F32(&'a [f32]),
}

impl<'a> FrameE3<'a> {
    #[inline(always)]
    fn get(self, g: usize) -> f64 {
        match self {
            Self::None => 1.0,
            Self::F64(s) => s[g],
            Self::F32(s) => f64::from(s[g]),
        }
    }
}

impl<'a> E3Slice<'a> {
    fn validate(self, n_outer: usize, npts: usize, name: &str) -> Result<Self> {
        match self {
            Self::None => Ok(Self::None),
            Self::Surface(s) => {
                if s.len() != npts {
                    return Err(FullposError::dim_mismatch(
                        format!("{name} length {npts}"),
                        format!("{}", s.len()),
                    ));
                }
                Ok(Self::Surface(s))
            }
            Self::Volume(s) => {
                let total = n_outer * npts;
                if s.len() == npts {
                    Ok(Self::Surface(s))
                } else if s.len() == total {
                    Ok(Self::Volume(s))
                } else {
                    Err(FullposError::dim_mismatch(
                        format!("{name} length {npts} or {total}"),
                        format!("{}", s.len()),
                    ))
                }
            }
            Self::SurfaceF32(s) => {
                if s.len() != npts {
                    return Err(FullposError::dim_mismatch(
                        format!("{name} length {npts}"),
                        format!("{}", s.len()),
                    ));
                }
                Ok(Self::SurfaceF32(s))
            }
            Self::VolumeF32(s) => {
                let total = n_outer * npts;
                if s.len() == npts {
                    Ok(Self::SurfaceF32(s))
                } else if s.len() == total {
                    Ok(Self::VolumeF32(s))
                } else {
                    Err(FullposError::dim_mismatch(
                        format!("{name} length {npts} or {total}"),
                        format!("{}", s.len()),
                    ))
                }
            }
        }
    }

    #[inline]
    fn frame(self, frame: usize, npts: usize) -> FrameE3<'a> {
        match self {
            Self::None => FrameE3::None,
            Self::Surface(s) => FrameE3::F64(s),
            Self::Volume(s) => {
                let start = frame * npts;
                FrameE3::F64(&s[start..start + npts])
            }
            Self::SurfaceF32(s) => FrameE3::F32(s),
            Self::VolumeF32(s) => {
                let start = frame * npts;
                FrameE3::F32(&s[start..start + npts])
            }
        }
    }

    #[inline]
    fn slice_strip(self, s0: usize, s1: usize) -> Self {
        match self {
            Self::None => Self::None,
            Self::Surface(s) => Self::Surface(s),
            Self::Volume(s) => Self::Volume(&s[s0..s1]),
            Self::SurfaceF32(s) => Self::SurfaceF32(s),
            Self::VolumeF32(s) => Self::VolumeF32(&s[s0..s1]),
        }
    }
}

// ---------------------------------------------------------------------------
// Geometry & metric validation / great-circle inference
// ---------------------------------------------------------------------------

#[inline]
fn unit_midpoint(a: [f64; 3], b: [f64; 3], fallback: [f64; 3]) -> [f64; 3] {
    normalize3([a[0] + b[0], a[1] + b[1], a[2] + b[2]]).unwrap_or(fallback)
}

#[inline]
fn extrap_half_step(prev: [f64; 3], curr: [f64; 3]) -> [f64; 3] {
    normalize3([
        1.5 * curr[0] - 0.5 * prev[0],
        1.5 * curr[1] - 0.5 * prev[1],
        1.5 * curr[2] - 0.5 * prev[2],
    ])
    .unwrap_or(curr)
}

#[inline]
fn unit_to_latlon(p: [f64; 3], nonneg_lon: bool) -> (f64, f64) {
    let lat = p[2].clamp(-1.0, 1.0).asin();
    let mut lon = p[1].atan2(p[0]);
    if nonneg_lon {
        lon = lon.rem_euclid(TWO_PI);
    }
    (lat, lon)
}

#[inline]
fn arc_dist_m(a: [f64; 3], b: [f64; 3], radius: f64) -> f64 {
    radius * chord2_to_arc_rad(dist2_xyz(a, b))
}

#[inline]
fn points_to_unit_xyz_par(lats_rad: &[f64], lons_rad: &[f64]) -> Vec<[f64; 3]> {
    let n = lats_rad.len();
    let mut pts = vec![[0.0_f64; 3]; n];
    if should_parallelize(n) {
        let tile_pts = runtime_config::cgrid_tile_pts();
        par_chunks_mut(&mut pts, tile_pts, true, |start, chunk| {
            for (j, dst) in chunk.iter_mut().enumerate() {
                let idx = start + j;
                *dst = latlon_to_unit_xyz(lats_rad[idx], lons_rad[idx]);
            }
        });
    } else {
        for i in 0..n {
            pts[i] = latlon_to_unit_xyz(lats_rad[i], lons_rad[i]);
        }
    }
    pts
}

fn validate_grid_dims(ny: usize, nx: usize, periodic_x: bool, north_fold: NorthFold) -> Result<()> {
    if ny < 2 || nx < 2 {
        return Err(FullposError::InvalidGrid(format!(
            "ArakawaCGrid requires ny >= 2 and nx >= 2, got ({ny}, {nx})"
        )));
    }
    if north_fold != NorthFold::None && !periodic_x {
        return Err(FullposError::InvalidGrid(
            "tripolar north_fold ('T' or 'F') requires periodic_x=True".to_string(),
        ));
    }
    Ok(())
}

fn validate_len_f64(slice: &[f64], expected: usize, name: &str) -> Result<()> {
    if slice.len() != expected {
        return Err(FullposError::dim_mismatch(
            format!("{name} length {expected}"),
            format!("{}", slice.len()),
        ));
    }
    Ok(())
}

fn validate_len_bool(slice: &[bool], expected: usize, name: &str) -> Result<()> {
    if slice.len() != expected {
        return Err(FullposError::dim_mismatch(
            format!("{name} length {expected}"),
            format!("{}", slice.len()),
        ));
    }
    Ok(())
}

/// Infer missing `U`/`V`/`F` coordinates \[radians\], spherical great-circle metrics \[m\],
/// and staggered land-sea masks for a `(ny, nx)` Arakawa-C ocean grid.
///
/// Requires `ny >= 2`, `nx >= 2`, and `periodic_x = true` whenever `north_fold` is
/// [`NorthFold::TPivot`] or [`NorthFold::FPivot`]. Any omitted staggered coordinates
/// are placed at 3D unit-sphere midpoints; omitted scale factors `e1*`/`e2*` default
/// to great-circle arc lengths on `radius`; omitted `umask`/`vmask`/`fmask` derive from
/// `tmask` (wet only when all adjacent `T` cells are wet).
#[allow(clippy::too_many_arguments)]
pub fn infer_cgrid_geometry(
    ny: usize,
    nx: usize,
    t_lat_rad: &[f64],
    t_lon_rad: &[f64],
    u_lat_rad: Option<&[f64]>,
    u_lon_rad: Option<&[f64]>,
    v_lat_rad: Option<&[f64]>,
    v_lon_rad: Option<&[f64]>,
    f_lat_rad: Option<&[f64]>,
    f_lon_rad: Option<&[f64]>,
    e1t: Option<&[f64]>,
    e2t: Option<&[f64]>,
    e1u: Option<&[f64]>,
    e2u: Option<&[f64]>,
    e1v: Option<&[f64]>,
    e2v: Option<&[f64]>,
    e1f: Option<&[f64]>,
    e2f: Option<&[f64]>,
    tmask: Option<&[bool]>,
    umask: Option<&[bool]>,
    vmask: Option<&[bool]>,
    fmask: Option<&[bool]>,
    periodic_x: bool,
    north_fold: NorthFold,
    radius: f64,
) -> Result<CGridGeometry> {
    validate_grid_dims(ny, nx, periodic_x, north_fold)?;
    if !radius.is_finite() || radius <= 0.0 {
        return Err(FullposError::InvalidArgument(format!(
            "sphere radius must be finite and positive, got {radius}"
        )));
    }
    let npts = ny.checked_mul(nx).ok_or_else(|| {
        FullposError::InvalidGrid("ArakawaCGrid dimensions overflow usize".into())
    })?;
    validate_len_f64(t_lat_rad, npts, "t_lat_rad")?;
    validate_len_f64(t_lon_rad, npts, "t_lon_rad")?;
    let has_nonfinite = |s: &[f64]| {
        if should_parallelize(npts) {
            par_any_range(s.len(), 4_096, true, |start, end| {
                s[start..end].iter().any(|v| !v.is_finite())
            })
        } else {
            s.iter().any(|v| !v.is_finite())
        }
    };
    if has_nonfinite(t_lat_rad) || has_nonfinite(t_lon_rad) {
        return Err(FullposError::InvalidGrid(
            "t_lat_rad and t_lon_rad must contain only finite values".to_string(),
        ));
    }

    let check_opt_pair = |la: Option<&[f64]>, lo: Option<&[f64]>, name: &str| -> Result<bool> {
        match (la, lo) {
            (Some(a), Some(b)) => {
                validate_len_f64(a, npts, &format!("{name}_lat_rad"))?;
                validate_len_f64(b, npts, &format!("{name}_lon_rad"))?;
                if has_nonfinite(a) || has_nonfinite(b) {
                    return Err(FullposError::InvalidGrid(format!(
                        "{name} coordinates must be finite"
                    )));
                }
                Ok(true)
            }
            (None, None) => Ok(false),
            _ => Err(FullposError::InvalidArgument(format!(
                "both {name}_lat and {name}_lon must be provided together"
            ))),
        }
    };
    let _ = check_opt_pair(u_lat_rad, u_lon_rad, "u")?;
    let _ = check_opt_pair(v_lat_rad, v_lon_rad, "v")?;
    let _ = check_opt_pair(f_lat_rad, f_lon_rad, "f")?;

    for (opt, name) in [
        (e1t, "e1t"),
        (e2t, "e2t"),
        (e1u, "e1u"),
        (e2u, "e2u"),
        (e1v, "e1v"),
        (e2v, "e2v"),
        (e1f, "e1f"),
        (e2f, "e2f"),
    ] {
        if let Some(s) = opt {
            validate_len_f64(s, npts, name)?;
            let bad = if should_parallelize(npts) {
                par_any_range(s.len(), 4_096, true, |start, end| {
                    s[start..end].iter().any(|v| !v.is_finite() || *v < 0.0)
                })
            } else {
                s.iter().any(|v| !v.is_finite() || *v < 0.0)
            };
            if bad {
                return Err(FullposError::InvalidGrid(format!(
                    "{name} metrics must be finite and non-negative"
                )));
            }
        }
    }
    for (opt, name) in [
        (tmask, "tmask"),
        (umask, "umask"),
        (vmask, "vmask"),
        (fmask, "fmask"),
    ] {
        if let Some(s) = opt {
            validate_len_bool(s, npts, name)?;
        }
    }

    let nonneg_lon = if should_parallelize(npts) {
        par_all_range(t_lon_rad.len(), 4_096, true, |start, end| {
            t_lon_rad[start..end].iter().all(|&v| v >= -1.0e-9)
        })
    } else {
        t_lon_rad.iter().copied().fold(f64::INFINITY, f64::min) >= -1.0e-9
    };
    let pt = points_to_unit_xyz_par(t_lat_rad, t_lon_rad);
    let par_rows = should_parallelize(npts);

    // U points
    let (u_lat_vec, u_lon_vec, pu) = if let (Some(ula_s), Some(ulo_s)) = (u_lat_rad, u_lon_rad) {
        let ula = ula_s.to_vec();
        let ulo = ulo_s.to_vec();
        let pu = points_to_unit_xyz_par(&ula, &ulo);
        (ula, ulo, pu)
    } else {
        let mut pu = vec![[0.0_f64; 3]; npts];
        let mut ula = vec![0.0_f64; npts];
        let mut ulo = vec![0.0_f64; npts];
        let fill_u_row = |j: usize, pu_r: &mut [[f64; 3]], la_r: &mut [f64], lo_r: &mut [f64]| {
            let row = j * nx;
            for i in 0..nx {
                let g = row + i;
                let p = if i + 1 < nx {
                    unit_midpoint(pt[g], pt[g + 1], pt[g])
                } else if periodic_x {
                    unit_midpoint(pt[g], pt[row], pt[g])
                } else {
                    extrap_half_step(pt[row + nx - 2], pt[g])
                };
                pu_r[i] = p;
                let (la, lo) = unit_to_latlon(p, nonneg_lon);
                la_r[i] = la;
                lo_r[i] = lo;
            }
        };
        if par_rows {
            par_chunks_mut_3(
                &mut pu,
                &mut ula,
                &mut ulo,
                nx,
                true,
                |start, p_r, a_r, o_r| fill_u_row(start / nx, p_r, a_r, o_r),
            );
        } else {
            for j in 0..ny {
                let s = j * nx;
                fill_u_row(
                    j,
                    &mut pu[s..s + nx],
                    &mut ula[s..s + nx],
                    &mut ulo[s..s + nx],
                );
            }
        }
        (ula, ulo, pu)
    };

    // V points
    let (v_lat_vec, v_lon_vec, pv) = if let (Some(vla_s), Some(vlo_s)) = (v_lat_rad, v_lon_rad) {
        let vla = vla_s.to_vec();
        let vlo = vlo_s.to_vec();
        let pv = points_to_unit_xyz_par(&vla, &vlo);
        (vla, vlo, pv)
    } else {
        let mut pv = vec![[0.0_f64; 3]; npts];
        let mut vla = vec![0.0_f64; npts];
        let mut vlo = vec![0.0_f64; npts];
        let interior = (ny - 1) * nx;
        let fill_v_row = |j: usize, pv_r: &mut [[f64; 3]], la_r: &mut [f64], lo_r: &mut [f64]| {
            let row = j * nx;
            for i in 0..nx {
                let g = row + i;
                let p = unit_midpoint(pt[g], pt[(j + 1) * nx + i], pt[g]);
                pv_r[i] = p;
                let (la, lo) = unit_to_latlon(p, nonneg_lon);
                la_r[i] = la;
                lo_r[i] = lo;
            }
        };
        if par_rows {
            par_chunks_mut_3(
                &mut pv[..interior],
                &mut vla[..interior],
                &mut vlo[..interior],
                nx,
                true,
                |start, p_r, a_r, o_r| fill_v_row(start / nx, p_r, a_r, o_r),
            );
        } else {
            for j in 0..(ny - 1) {
                let s = j * nx;
                fill_v_row(
                    j,
                    &mut pv[s..s + nx],
                    &mut vla[s..s + nx],
                    &mut vlo[s..s + nx],
                );
            }
        }
        let top = (ny - 1) * nx;
        for i in 0..nx {
            let g = top + i;
            let p = match north_fold {
                NorthFold::FPivot => unit_midpoint(pt[g], pt[top + (nx - 1 - i)], pt[g]),
                NorthFold::TPivot => pv[(ny - 2) * nx + ((nx - i) % nx)],
                NorthFold::None => extrap_half_step(pt[(ny - 2) * nx + i], pt[g]),
            };
            pv[g] = p;
            let (la, lo) = unit_to_latlon(p, nonneg_lon);
            vla[g] = la;
            vlo[g] = lo;
        }
        (vla, vlo, pv)
    };

    // F points
    let (f_lat_vec, f_lon_vec, pf) = if let (Some(fla_s), Some(flo_s)) = (f_lat_rad, f_lon_rad) {
        let fla = fla_s.to_vec();
        let flo = flo_s.to_vec();
        let pf = points_to_unit_xyz_par(&fla, &flo);
        (fla, flo, pf)
    } else {
        let mut pf = vec![[0.0_f64; 3]; npts];
        let mut fla = vec![0.0_f64; npts];
        let mut flo = vec![0.0_f64; npts];
        let interior = (ny - 1) * nx;
        let fill_f_row = |j: usize, pf_r: &mut [[f64; 3]], la_r: &mut [f64], lo_r: &mut [f64]| {
            let r0 = j * nx;
            let r1 = (j + 1) * nx;
            for i in 0..nx {
                let g = r0 + i;
                let p = if i + 1 < nx || periodic_x {
                    let ir = (i + 1) % nx;
                    let sum = [
                        pt[r0 + i][0] + pt[r0 + ir][0] + pt[r1 + i][0] + pt[r1 + ir][0],
                        pt[r0 + i][1] + pt[r0 + ir][1] + pt[r1 + i][1] + pt[r1 + ir][1],
                        pt[r0 + i][2] + pt[r0 + ir][2] + pt[r1 + i][2] + pt[r1 + ir][2],
                    ];
                    normalize3(sum).unwrap_or(pu[g])
                } else {
                    extrap_half_step(pv[r0 + nx - 2], pv[r0 + nx - 1])
                };
                pf_r[i] = p;
                let (la, lo) = unit_to_latlon(p, nonneg_lon);
                la_r[i] = la;
                lo_r[i] = lo;
            }
        };
        if par_rows {
            par_chunks_mut_3(
                &mut pf[..interior],
                &mut fla[..interior],
                &mut flo[..interior],
                nx,
                true,
                |start, p_r, a_r, o_r| fill_f_row(start / nx, p_r, a_r, o_r),
            );
        } else {
            for j in 0..(ny - 1) {
                let s = j * nx;
                fill_f_row(
                    j,
                    &mut pf[s..s + nx],
                    &mut fla[s..s + nx],
                    &mut flo[s..s + nx],
                );
            }
        }
        let top = (ny - 1) * nx;
        for i in 0..nx {
            let g = top + i;
            let p = match north_fold {
                NorthFold::FPivot => {
                    let ir = (i + 1) % nx;
                    let ml = nx - 1 - i;
                    let mr = nx - 1 - ir;
                    let sum = [
                        pt[top + i][0] + pt[top + ir][0] + pt[top + ml][0] + pt[top + mr][0],
                        pt[top + i][1] + pt[top + ir][1] + pt[top + ml][1] + pt[top + mr][1],
                        pt[top + i][2] + pt[top + ir][2] + pt[top + ml][2] + pt[top + mr][2],
                    ];
                    normalize3(sum).unwrap_or(pu[g])
                }
                NorthFold::TPivot => pf[(ny - 2) * nx + ((nx - 1 - i) % nx)],
                NorthFold::None => {
                    if i + 1 < nx || periodic_x {
                        extrap_half_step(pu[(ny - 2) * nx + i], pu[g])
                    } else {
                        extrap_half_step(pf[top + nx - 2], pf[top + nx - 2])
                    }
                }
            };
            pf[g] = p;
            let (la, lo) = unit_to_latlon(p, nonneg_lon);
            fla[g] = la;
            flo[g] = lo;
        }
        if north_fold == NorthFold::None && !periodic_x {
            let g = top + nx - 1;
            let p = extrap_half_step(pv[top + nx - 2], pv[g]);
            pf[g] = p;
            let (la, lo) = unit_to_latlon(p, nonneg_lon);
            fla[g] = la;
            flo[g] = lo;
        }
        (fla, flo, pf)
    };

    // Infer spherical great-circle metrics where omitted (Rayon-parallel over rows)
    let min_metric = 1.0e-6 * radius.min(1.0);
    let e1u_vec = match e1u {
        Some(s) => s.to_vec(),
        None => {
            let mut out = vec![0.0_f64; npts];
            let fill_row = |j: usize, dst: &mut [f64]| {
                let row = j * nx;
                for i in 0..nx {
                    let g = row + i;
                    dst[i] = if i + 1 < nx || periodic_x {
                        arc_dist_m(pt[g], pt[row + (i + 1) % nx], radius)
                    } else {
                        arc_dist_m(pt[row + nx - 2], pt[g], radius)
                    };
                }
                let fallback = dst.iter().copied().find(|&v| v > min_metric).unwrap_or(1.0);
                for v in dst.iter_mut() {
                    if *v <= min_metric {
                        *v = fallback;
                    }
                }
            };
            if par_rows {
                par_chunks_mut(&mut out, nx, true, |start, r| fill_row(start / nx, r));
            } else {
                for (j, r) in out.chunks_exact_mut(nx).enumerate() {
                    fill_row(j, r);
                }
            }
            out
        }
    };

    let e2v_vec = match e2v {
        Some(s) => s.to_vec(),
        None => {
            let mut out = vec![0.0_f64; npts];
            let interior = (ny - 1) * nx;
            let fill_row = |j: usize, dst: &mut [f64]| {
                let row = j * nx;
                for i in 0..nx {
                    let g = row + i;
                    dst[i] = arc_dist_m(pt[g], pt[(j + 1) * nx + i], radius).max(min_metric);
                }
            };
            if par_rows {
                par_chunks_mut(&mut out[..interior], nx, true, |start, r| {
                    fill_row(start / nx, r);
                });
            } else {
                for (j, r) in out[..interior].chunks_exact_mut(nx).enumerate() {
                    fill_row(j, r);
                }
            }
            let top = (ny - 1) * nx;
            for i in 0..nx {
                let g = top + i;
                let prev = out[(ny - 2) * nx + i];
                let d = match north_fold {
                    NorthFold::FPivot => {
                        let raw = arc_dist_m(pt[g], pt[top + (nx - 1 - i)], radius);
                        if raw > min_metric {
                            raw
                        } else {
                            prev
                        }
                    }
                    NorthFold::TPivot => out[(ny - 2) * nx + ((nx - i) % nx)],
                    NorthFold::None => prev,
                };
                out[g] = d.max(min_metric);
            }
            out
        }
    };

    let e1t_vec = match e1t {
        Some(s) => s.to_vec(),
        None => {
            let mut out = vec![0.0_f64; npts];
            let fill_row = |j: usize, dst: &mut [f64]| {
                let row = j * nx;
                for i in 0..nx {
                    let g = row + i;
                    let d = if i > 0 || periodic_x {
                        arc_dist_m(pu[row + (i + nx - 1) % nx], pu[g], radius)
                    } else {
                        e1u_vec[g]
                    };
                    dst[i] = if d > min_metric { d } else { e1u_vec[g] };
                }
            };
            if par_rows {
                par_chunks_mut(&mut out, nx, true, |start, r| fill_row(start / nx, r));
            } else {
                for (j, r) in out.chunks_exact_mut(nx).enumerate() {
                    fill_row(j, r);
                }
            }
            out
        }
    };

    let e2t_vec = match e2t {
        Some(s) => s.to_vec(),
        None => {
            let mut out = vec![0.0_f64; npts];
            let fill_row = |j: usize, dst: &mut [f64]| {
                let row = j * nx;
                for i in 0..nx {
                    let g = row + i;
                    let d = if j > 0 {
                        arc_dist_m(pv[(j - 1) * nx + i], pv[g], radius)
                    } else {
                        e2v_vec[g]
                    };
                    dst[i] = if d > min_metric { d } else { e2v_vec[g] };
                }
            };
            if par_rows {
                par_chunks_mut(&mut out, nx, true, |start, r| fill_row(start / nx, r));
            } else {
                for (j, r) in out.chunks_exact_mut(nx).enumerate() {
                    fill_row(j, r);
                }
            }
            out
        }
    };

    let e2u_vec = match e2u {
        Some(s) => s.to_vec(),
        None => {
            let mut out = vec![0.0_f64; npts];
            let fill_row = |j: usize, dst: &mut [f64]| {
                let row = j * nx;
                for i in 0..nx {
                    let g = row + i;
                    let ir = if i + 1 < nx || periodic_x {
                        (i + 1) % nx
                    } else {
                        i
                    };
                    let fb = 0.5 * (e2t_vec[g] + e2t_vec[row + ir]);
                    let d = if j > 0 {
                        arc_dist_m(pf[(j - 1) * nx + i], pf[g], radius)
                    } else {
                        fb
                    };
                    dst[i] = if d > min_metric { d } else { fb };
                }
            };
            if par_rows {
                par_chunks_mut(&mut out, nx, true, |start, r| fill_row(start / nx, r));
            } else {
                for (j, r) in out.chunks_exact_mut(nx).enumerate() {
                    fill_row(j, r);
                }
            }
            out
        }
    };

    let e1v_vec = match e1v {
        Some(s) => s.to_vec(),
        None => {
            let mut out = vec![0.0_f64; npts];
            let interior = (ny - 1) * nx;
            let fill_row = |j: usize, dst: &mut [f64]| {
                let row = j * nx;
                let ju = if j + 1 < ny { j + 1 } else { j };
                for i in 0..nx {
                    let g = row + i;
                    let fb = 0.5 * (e1t_vec[g] + e1t_vec[ju * nx + i]);
                    let d = if i > 0 || periodic_x {
                        arc_dist_m(pf[row + (i + nx - 1) % nx], pf[g], radius)
                    } else {
                        fb
                    };
                    dst[i] = if d > min_metric { d } else { fb };
                }
            };
            if par_rows {
                par_chunks_mut(&mut out[..interior], nx, true, |start, r| {
                    fill_row(start / nx, r);
                });
            } else {
                for (j, r) in out[..interior].chunks_exact_mut(nx).enumerate() {
                    fill_row(j, r);
                }
            }
            let top = (ny - 1) * nx;
            for i in 0..nx {
                let g = top + i;
                if north_fold == NorthFold::TPivot {
                    out[g] = out[(ny - 2) * nx + ((nx - i) % nx)];
                } else {
                    let fb = e1t_vec[g];
                    let d = if i > 0 || periodic_x {
                        arc_dist_m(pf[top + (i + nx - 1) % nx], pf[g], radius)
                    } else {
                        fb
                    };
                    out[g] = if d > min_metric { d } else { fb };
                }
            }
            out
        }
    };

    let e1f_vec = match e1f {
        Some(s) => s.to_vec(),
        None => {
            let mut out = vec![0.0_f64; npts];
            let interior = (ny - 1) * nx;
            let fill_row = |j: usize, dst: &mut [f64]| {
                let row = j * nx;
                for i in 0..nx {
                    let g = row + i;
                    let d = if i + 1 < nx || periodic_x {
                        arc_dist_m(pv[g], pv[row + (i + 1) % nx], radius)
                    } else {
                        e1u_vec[g]
                    };
                    dst[i] = if d > min_metric { d } else { e1u_vec[g] };
                }
            };
            if par_rows {
                par_chunks_mut(&mut out[..interior], nx, true, |start, r| {
                    fill_row(start / nx, r);
                });
            } else {
                for (j, r) in out[..interior].chunks_exact_mut(nx).enumerate() {
                    fill_row(j, r);
                }
            }
            let top = (ny - 1) * nx;
            for i in 0..nx {
                let g = top + i;
                if north_fold == NorthFold::TPivot {
                    out[g] = out[(ny - 2) * nx + ((nx - 1 - i) % nx)];
                } else {
                    let d = if i + 1 < nx || periodic_x {
                        arc_dist_m(pv[g], pv[top + (i + 1) % nx], radius)
                    } else {
                        e1u_vec[g]
                    };
                    out[g] = if d > min_metric { d } else { e1u_vec[g] };
                }
            }
            out
        }
    };

    let e2f_vec = match e2f {
        Some(s) => s.to_vec(),
        None => {
            let mut out = vec![0.0_f64; npts];
            let interior = (ny - 1) * nx;
            let fill_row = |j: usize, dst: &mut [f64]| {
                let row = j * nx;
                for i in 0..nx {
                    let g = row + i;
                    let d = arc_dist_m(pu[g], pu[(j + 1) * nx + i], radius);
                    dst[i] = if d > min_metric { d } else { e2v_vec[g] };
                }
            };
            if par_rows {
                par_chunks_mut(&mut out[..interior], nx, true, |start, r| {
                    fill_row(start / nx, r);
                });
            } else {
                for (j, r) in out[..interior].chunks_exact_mut(nx).enumerate() {
                    fill_row(j, r);
                }
            }
            let top = (ny - 1) * nx;
            for i in 0..nx {
                let g = top + i;
                if north_fold == NorthFold::TPivot {
                    out[g] = out[(ny - 2) * nx + ((nx - 1 - i) % nx)];
                } else {
                    let d = if north_fold == NorthFold::FPivot {
                        let im = (2 * nx - 2 - i) % nx;
                        arc_dist_m(pu[g], pu[top + im], radius)
                    } else {
                        e2v_vec[g]
                    };
                    out[g] = if d > min_metric { d } else { e2v_vec[g] };
                }
            }
            out
        }
    };

    // Infer staggered masks (Rayon-parallel)
    let (tmask_vec, umask_vec, vmask_vec, fmask_vec) =
        if tmask.is_none() && umask.is_none() && vmask.is_none() && fmask.is_none() {
            (
                vec![true; npts],
                vec![true; npts],
                vec![true; npts],
                vec![true; npts],
            )
        } else {
            let tm = match tmask {
                Some(s) => s.to_vec(),
                None => {
                    let mut out = vec![false; npts];
                    let fill_row = |j: usize, dst: &mut [bool]| {
                        let row = j * nx;
                        for (i, slot) in dst.iter_mut().enumerate().take(nx) {
                            let g = row + i;
                            let u_e = umask.is_some_and(|m| m[g]);
                            let u_w = umask.is_some_and(|m| {
                                if i > 0 || periodic_x {
                                    m[row + (i + nx - 1) % nx]
                                } else {
                                    false
                                }
                            });
                            let v_n = vmask.is_some_and(|m| m[g]);
                            let v_s = vmask.is_some_and(|m| j > 0 && m[(j - 1) * nx + i]);
                            *slot = u_e || u_w || v_n || v_s;
                        }
                    };
                    if par_rows {
                        par_chunks_mut(&mut out, nx, true, |start, r| fill_row(start / nx, r));
                    } else {
                        for (j, r) in out.chunks_exact_mut(nx).enumerate() {
                            fill_row(j, r);
                        }
                    }
                    out
                }
            };
            let um = match umask {
                Some(s) => s.to_vec(),
                None => {
                    let mut out = vec![false; npts];
                    let fill_row = |j: usize, dst: &mut [bool]| {
                        let row = j * nx;
                        for (i, slot) in dst.iter_mut().enumerate().take(nx) {
                            let g = row + i;
                            *slot = if i + 1 < nx || periodic_x {
                                tm[g] && tm[row + (i + 1) % nx]
                            } else {
                                false
                            };
                        }
                    };
                    if par_rows {
                        par_chunks_mut(&mut out, nx, true, |start, r| fill_row(start / nx, r));
                    } else {
                        for (j, r) in out.chunks_exact_mut(nx).enumerate() {
                            fill_row(j, r);
                        }
                    }
                    out
                }
            };
            let vm = match vmask {
                Some(s) => s.to_vec(),
                None => {
                    let mut out = vec![false; npts];
                    let fill_row = |j: usize, dst: &mut [bool]| {
                        let row = j * nx;
                        for (i, slot) in dst.iter_mut().enumerate().take(nx) {
                            let g = row + i;
                            *slot = if j + 1 < ny {
                                tm[g] && tm[(j + 1) * nx + i]
                            } else {
                                match north_fold {
                                    NorthFold::FPivot => tm[g] && tm[row + (nx - 1 - i)],
                                    NorthFold::TPivot => {
                                        tm[g] && tm[(ny - 2) * nx + ((nx - i) % nx)]
                                    }
                                    NorthFold::None => false,
                                }
                            };
                        }
                    };
                    if par_rows {
                        par_chunks_mut(&mut out, nx, true, |start, r| fill_row(start / nx, r));
                    } else {
                        for (j, r) in out.chunks_exact_mut(nx).enumerate() {
                            fill_row(j, r);
                        }
                    }
                    out
                }
            };
            let fm = match fmask {
                Some(s) => s.to_vec(),
                None => {
                    let mut out = vec![false; npts];
                    let interior = (ny - 1) * nx;
                    let fill_row = |j: usize, dst: &mut [bool]| {
                        let row = j * nx;
                        for (i, slot) in dst.iter_mut().enumerate().take(nx) {
                            *slot = if i + 1 < nx || periodic_x {
                                let ir = (i + 1) % nx;
                                tm[row + i]
                                    && tm[row + ir]
                                    && tm[(j + 1) * nx + i]
                                    && tm[(j + 1) * nx + ir]
                            } else {
                                false
                            };
                        }
                    };
                    if par_rows {
                        par_chunks_mut(&mut out[..interior], nx, true, |start, r| {
                            fill_row(start / nx, r);
                        });
                    } else {
                        for (j, r) in out[..interior].chunks_exact_mut(nx).enumerate() {
                            fill_row(j, r);
                        }
                    }
                    let top = (ny - 1) * nx;
                    for i in 0..nx {
                        let g = top + i;
                        out[g] = match north_fold {
                            NorthFold::FPivot => {
                                let ir = (i + 1) % nx;
                                tm[top + i]
                                    && tm[top + ir]
                                    && tm[top + (nx - 1 - i)]
                                    && tm[top + (nx - 1 - ir)]
                            }
                            NorthFold::TPivot => out[(ny - 2) * nx + ((nx - 1 - i) % nx)],
                            NorthFold::None => false,
                        };
                    }
                    out
                }
            };
            (tm, um, vm, fm)
        };

    Ok(CGridGeometry {
        ny,
        nx,
        periodic_x,
        north_fold,
        radius,
        t_lat_rad: t_lat_rad.to_vec(),
        t_lon_rad: t_lon_rad.to_vec(),
        u_lat_rad: u_lat_vec,
        u_lon_rad: u_lon_vec,
        v_lat_rad: v_lat_vec,
        v_lon_rad: v_lon_vec,
        f_lat_rad: f_lat_vec,
        f_lon_rad: f_lon_vec,
        e1t: e1t_vec,
        e2t: e2t_vec,
        e1u: e1u_vec,
        e2u: e2u_vec,
        e1v: e1v_vec,
        e2v: e2v_vec,
        e1f: e1f_vec,
        e2f: e2f_vec,
        tmask: tmask_vec,
        umask: umask_vec,
        vmask: vmask_vec,
        fmask: fmask_vec,
    })
}

fn validate_field_pair<T: FullposFloat>(
    u: &[T],
    v: &[T],
    n_outer: usize,
    ny: usize,
    nx: usize,
    op_name: &str,
) -> Result<(usize, usize)> {
    let npts = ny
        .checked_mul(nx)
        .ok_or_else(|| FullposError::InvalidGrid("grid dimensions overflow usize".into()))?;
    let total = n_outer
        .checked_mul(npts)
        .ok_or_else(|| FullposError::InvalidArgument(format!("{op_name} size overflows usize")))?;
    if u.len() != total || v.len() != total {
        return Err(FullposError::dim_mismatch(
            format!("{total} elements ({n_outer} x {ny} x {nx})"),
            format!("u={}, v={}", u.len(), v.len()),
        ));
    }
    Ok((npts, total))
}

// ---------------------------------------------------------------------------
// Discrete staggered operators (single-pass Rayon, zero 3D intermediate scratch)
// ---------------------------------------------------------------------------

/// Compute exact finite-volume `T`-cell horizontal divergence on an Arakawa-C grid:
///
/// `div = ((u * e2u * e3u)_i - (u * e2u * e3u)_{i-1} + (v * e1v * e3v)_j - (v * e1v * e3v)_{j-1}) / (e1t * e2t * e3t)`
///
/// Dry `U`/`V` faces (`!umask` / `!vmask`) contribute exact `0.0` (never reading dry values),
/// and dry `T`-cells (`!tmask`) output `NaN`.
#[allow(clippy::too_many_arguments)]
pub fn cgrid_divergence<T: ZeroAllocFloat>(
    u: &[T],
    v: &[T],
    n_outer: usize,
    grid: &CGridView<'_>,
    e3u: E3Slice<'_>,
    e3v: E3Slice<'_>,
    e3t: E3Slice<'_>,
) -> Result<Vec<T>> {
    validate_grid_dims(grid.ny, grid.nx, grid.periodic_x, grid.north_fold)?;
    let (npts, total) = validate_field_pair(u, v, n_outer, grid.ny, grid.nx, "cgrid_divergence")?;
    let e3u = e3u.validate(n_outer, npts, "e3u")?;
    let e3v = e3v.validate(n_outer, npts, "e3v")?;
    let e3t = e3t.validate(n_outer, npts, "e3t")?;
    if n_outer == 0 {
        return Ok(Vec::new());
    }

    let mut out = T::vec_zeroed(total);
    let ny = grid.ny;
    let nx = grid.nx;
    let periodic_x = grid.periodic_x;
    let north_fold = grid.north_fold;
    let nan = T::from_f64(f64::NAN);

    let eval_row = |global_row: usize, dst: &mut [T]| {
        let f = global_row / ny;
        let j = global_row % ny;
        let f_off = f * npts;
        let row_off = j * nx;
        let e3t_f = e3t.frame(f, npts);
        let e3u_f = e3u.frame(f, npts);
        let e3v_f = e3v.frame(f, npts);

        for (i, out_cell) in dst.iter_mut().enumerate() {
            let g = row_off + i;
            if !grid.tmask[g] {
                *out_cell = nan;
                continue;
            }
            let vol = grid.e1t[g] * grid.e2t[g] * e3t_f.get(g);
            if !(vol > 0.0 && vol.is_finite()) {
                *out_cell = nan;
                continue;
            }
            let flux_e = if grid.umask[g] {
                u[f_off + g].to_f64() * grid.e2u[g] * e3u_f.get(g)
            } else {
                0.0
            };
            let flux_w = if i > 0 {
                let gw = g - 1;
                if grid.umask[gw] {
                    u[f_off + gw].to_f64() * grid.e2u[gw] * e3u_f.get(gw)
                } else {
                    0.0
                }
            } else if periodic_x {
                let gw = row_off + (nx - 1);
                if grid.umask[gw] {
                    u[f_off + gw].to_f64() * grid.e2u[gw] * e3u_f.get(gw)
                } else {
                    0.0
                }
            } else {
                0.0
            };

            let flux_n = if j + 1 == ny && north_fold == NorthFold::TPivot {
                let gn = (ny - 2) * nx + ((nx - i) % nx);
                if grid.vmask[gn] {
                    -v[f_off + gn].to_f64() * grid.e1v[gn] * e3v_f.get(gn)
                } else {
                    0.0
                }
            } else if grid.vmask[g] {
                v[f_off + g].to_f64() * grid.e1v[g] * e3v_f.get(g)
            } else {
                0.0
            };

            let flux_s = if j > 0 {
                let gs = g - nx;
                if grid.vmask[gs] {
                    v[f_off + gs].to_f64() * grid.e1v[gs] * e3v_f.get(gs)
                } else {
                    0.0
                }
            } else {
                0.0
            };

            *out_cell = T::from_f64(((flux_e - flux_w) + (flux_n - flux_s)) / vol);
        }
    };

    if should_parallelize(total) {
        par_chunks_mut(&mut out, nx, true, |start, dst| eval_row(start / nx, dst));
    } else {
        for (r, dst) in out.chunks_exact_mut(nx).enumerate() {
            eval_row(r, dst);
        }
    }

    Ok(out)
}

/// Compute exact `F`-point Kelvin–Stokes relative vorticity on an Arakawa-C grid:
///
/// `zeta = ((v * e2v)_{i+1} - (v * e2v)_i - (u * e1u)_{j+1} + (u * e1u)_j) / (e1f * e2f)`
///
/// Dry `U`/`V` faces (`!umask` / `!vmask`) are never read (`0.0` wall velocity), pure-land
/// `F`-points (no adjacent wet face) output `NaN`, and coastal `!fmask` `F`-points follow
/// [`CoastlineSlip`].
pub fn cgrid_vorticity<T: ZeroAllocFloat>(
    u: &[T],
    v: &[T],
    n_outer: usize,
    grid: &CGridView<'_>,
    slip: CoastlineSlip,
) -> Result<Vec<T>> {
    validate_grid_dims(grid.ny, grid.nx, grid.periodic_x, grid.north_fold)?;
    let (npts, total) = validate_field_pair(u, v, n_outer, grid.ny, grid.nx, "cgrid_vorticity")?;
    if n_outer == 0 {
        return Ok(Vec::new());
    }

    let mut out = T::vec_zeroed(total);
    let ny = grid.ny;
    let nx = grid.nx;
    let periodic_x = grid.periodic_x;
    let north_fold = grid.north_fold;
    let nan = T::from_f64(f64::NAN);

    let eval_row = |global_row: usize, dst: &mut [T]| {
        let f = global_row / ny;
        let j = global_row % ny;
        let f_off = f * npts;
        let row_off = j * nx;

        for (i, out_cell) in dst.iter_mut().enumerate() {
            let g = row_off + i;

            // South face U(j, i)
            let wet_s = grid.umask[g];
            let circ_s = if wet_s {
                u[f_off + g].to_f64() * grid.e1u[g]
            } else {
                0.0
            };

            // West face V(j, i)
            let (wet_w, circ_w) = if j + 1 == ny && north_fold == NorthFold::TPivot {
                let gw = (ny - 2) * nx + ((nx - i) % nx);
                if grid.vmask[gw] {
                    (true, -v[f_off + gw].to_f64() * grid.e2v[gw])
                } else {
                    (false, 0.0)
                }
            } else if grid.vmask[g] {
                (true, v[f_off + g].to_f64() * grid.e2v[g])
            } else {
                (false, 0.0)
            };

            // East face V(j, i+1)
            let (wet_e, circ_e) = if i + 1 < nx || periodic_x {
                let ir = (i + 1) % nx;
                if j + 1 == ny && north_fold == NorthFold::TPivot {
                    let ge = (ny - 2) * nx + ((nx - ir) % nx);
                    if grid.vmask[ge] {
                        (true, -v[f_off + ge].to_f64() * grid.e2v[ge])
                    } else {
                        (false, 0.0)
                    }
                } else {
                    let ge = row_off + ir;
                    if grid.vmask[ge] {
                        (true, v[f_off + ge].to_f64() * grid.e2v[ge])
                    } else {
                        (false, 0.0)
                    }
                }
            } else {
                (false, 0.0)
            };

            // North face U(j+1, i)
            let (wet_n, circ_n) = if j + 1 < ny {
                let gn = (j + 1) * nx + i;
                if grid.umask[gn] {
                    (true, u[f_off + gn].to_f64() * grid.e1u[gn])
                } else {
                    (false, 0.0)
                }
            } else {
                match north_fold {
                    NorthFold::FPivot => {
                        let im = (2 * nx - 2 - i) % nx;
                        let gn = row_off + im;
                        if grid.umask[gn] {
                            (true, -u[f_off + gn].to_f64() * grid.e1u[gn])
                        } else {
                            (false, 0.0)
                        }
                    }
                    NorthFold::TPivot => {
                        let im = (nx - 1 - i) % nx;
                        let gn = (ny - 2) * nx + im;
                        if grid.umask[gn] {
                            (true, -u[f_off + gn].to_f64() * grid.e1u[gn])
                        } else {
                            (false, 0.0)
                        }
                    }
                    NorthFold::None => (false, 0.0),
                }
            };

            let any_wet = wet_s || wet_n || wet_w || wet_e;
            let f_wet = grid.fmask[g];
            if !f_wet {
                if !any_wet || slip == CoastlineSlip::Masked {
                    *out_cell = nan;
                    continue;
                }
                if slip == CoastlineSlip::FreeSlip {
                    *out_cell = T::ZERO;
                    continue;
                }
            }

            let area = grid.e1f[g] * grid.e2f[g];
            if !(area > 0.0 && area.is_finite()) {
                *out_cell = nan;
            } else {
                *out_cell = T::from_f64(((circ_e - circ_w) - (circ_n - circ_s)) / area);
            }
        }
    };

    if should_parallelize(total) {
        par_chunks_mut(&mut out, nx, true, |start, dst| eval_row(start / nx, dst));
    } else {
        for (r, dst) in out.chunks_exact_mut(nx).enumerate() {
            eval_row(r, dst);
        }
    }

    Ok(out)
}

#[inline]
fn u_face_weight(
    grid: &CGridView<'_>,
    weighting: StaggerWeighting,
    e3u: FrameE3<'_>,
    g: usize,
) -> f64 {
    match weighting {
        StaggerWeighting::Flux => grid.e2u[g] * e3u.get(g),
        StaggerWeighting::Metric | StaggerWeighting::Area => grid.e1u[g] * grid.e2u[g] * e3u.get(g),
        StaggerWeighting::Arithmetic => 1.0,
    }
}

#[inline]
fn v_face_weight(
    grid: &CGridView<'_>,
    weighting: StaggerWeighting,
    e3v: FrameE3<'_>,
    g: usize,
) -> f64 {
    match weighting {
        StaggerWeighting::Flux => grid.e1v[g] * e3v.get(g),
        StaggerWeighting::Metric | StaggerWeighting::Area => grid.e1v[g] * grid.e2v[g] * e3v.get(g),
        StaggerWeighting::Arithmetic => 1.0,
    }
}

#[inline]
fn t_cell_weight(grid: &CGridView<'_>, weighting: StaggerWeighting, g: usize, is_u: bool) -> f64 {
    match weighting {
        StaggerWeighting::Area => grid.e1t[g] * grid.e2t[g],
        StaggerWeighting::Flux | StaggerWeighting::Metric => {
            if is_u {
                grid.e2t[g]
            } else {
                grid.e1t[g]
            }
        }
        StaggerWeighting::Arithmetic => 1.0,
    }
}

/// Reconstruct collocated `T`-point vectors `(u_t, v_t)` from staggered Arakawa-C `(u_c, v_c)`.
///
/// Supports flux/metric/arithmetic weighting, zero-flux or wet-only coastline handling
/// (never reading dry `!umask` / `!vmask` faces), tripolar north-fold continuity, and
/// optional 3D spherical rotation into geographic `(eastward, northward)` components.
#[allow(clippy::too_many_arguments)]
pub fn cgrid_to_agrid<T: ZeroAllocFloat>(
    u: &[T],
    v: &[T],
    n_outer: usize,
    grid: &CGridView<'_>,
    weighting: StaggerWeighting,
    coastline_mode: CoastlineMode,
    rotate_to_geographic: bool,
    e3u: E3Slice<'_>,
    e3v: E3Slice<'_>,
) -> Result<(Vec<T>, Vec<T>)> {
    validate_grid_dims(grid.ny, grid.nx, grid.periodic_x, grid.north_fold)?;
    let (npts, _total) = validate_field_pair(u, v, n_outer, grid.ny, grid.nx, "cgrid_to_agrid")?;
    let e3u = e3u.validate(n_outer, npts, "e3u")?;
    let e3v = e3v.validate(n_outer, npts, "e3v")?;
    if n_outer == 0 {
        return Ok((Vec::new(), Vec::new()));
    }
    let bases = if rotate_to_geographic {
        Some(build_cgrid_face_vectors(grid, false)?)
    } else {
        None
    };
    cgrid_to_agrid_with_bases(
        u,
        v,
        n_outer,
        grid,
        weighting,
        coastline_mode,
        rotate_to_geographic,
        e3u,
        e3v,
        bases.as_ref(),
    )
}

#[allow(clippy::too_many_arguments)]
fn cgrid_to_agrid_with_bases<T: ZeroAllocFloat>(
    u: &[T],
    v: &[T],
    n_outer: usize,
    grid: &CGridView<'_>,
    weighting: StaggerWeighting,
    coastline_mode: CoastlineMode,
    rotate_to_geographic: bool,
    e3u: E3Slice<'_>,
    e3v: E3Slice<'_>,
    bases: Option<&CGridFaceBases>,
) -> Result<(Vec<T>, Vec<T>)> {
    let total = n_outer * grid.ny * grid.nx;
    let mut u_out = T::vec_zeroed(total);
    let mut v_out = T::vec_zeroed(total);
    cgrid_to_agrid_with_bases_into(
        u,
        v,
        n_outer,
        grid,
        weighting,
        coastline_mode,
        rotate_to_geographic,
        e3u,
        e3v,
        bases,
        &mut u_out,
        &mut v_out,
    )?;
    Ok((u_out, v_out))
}

#[allow(clippy::too_many_arguments)]
fn cgrid_to_agrid_with_bases_into<T: ZeroAllocFloat>(
    u: &[T],
    v: &[T],
    n_outer: usize,
    grid: &CGridView<'_>,
    weighting: StaggerWeighting,
    coastline_mode: CoastlineMode,
    rotate_to_geographic: bool,
    e3u: E3Slice<'_>,
    e3v: E3Slice<'_>,
    bases: Option<&CGridFaceBases>,
    u_out: &mut [T],
    v_out: &mut [T],
) -> Result<()> {
    let ny = grid.ny;
    let nx = grid.nx;
    let npts = ny * nx;
    let total = n_outer * npts;
    if u_out.len() != total || v_out.len() != total {
        return Err(FullposError::dim_mismatch(
            format!("cgrid_to_agrid output length {total}"),
            format!("u_out={}, v_out={}", u_out.len(), v_out.len()),
        ));
    }
    if total == 0 {
        return Ok(());
    }
    let periodic_x = grid.periodic_x;
    let north_fold = grid.north_fold;

    let nan = T::from_f64(f64::NAN);

    let eval_row = |global_row: usize, du: &mut [T], dv: &mut [T]| {
        let f = global_row / ny;
        let j = global_row % ny;
        let f_off = f * npts;
        let row_off = j * nx;
        let e3u_f = e3u.frame(f, npts);
        let e3v_f = e3v.frame(f, npts);
        if let (true, Some(b)) = (rotate_to_geographic, bases) {
            for i in 0..nx {
                let g = row_off + i;
                if !grid.tmask[g] {
                    du[i] = nan;
                    dv[i] = nan;
                    continue;
                }
                let geo = &b.t_geo_e[g];
                let e_lon = [geo[0], geo[1], geo[2]];
                let e_lat = [geo[3], geo[4], geo[5]];

                let mut m00 = 0.0_f64;
                let mut m01 = 0.0_f64;
                let mut m11 = 0.0_f64;
                let mut b0 = 0.0_f64;
                let mut b1 = 0.0_f64;
                let mut any_wet = false;
                let mut bad_val = false;

                let mut accum_face = |e: [f64; 3], w: f64, wet: bool, val: f64| {
                    let tx0 = e[0] * e_lon[0] + e[1] * e_lon[1] + e[2] * e_lon[2];
                    let ty0 = e[0] * e_lat[0] + e[1] * e_lat[1] + e[2] * e_lat[2];
                    let norm = tx0.hypot(ty0);
                    let (tx, ty) = if norm > 1.0e-12 {
                        (tx0 / norm, ty0 / norm)
                    } else {
                        return;
                    };
                    if wet {
                        if !val.is_finite() {
                            bad_val = true;
                            return;
                        }
                        any_wet = true;
                        m00 += w * tx * tx;
                        m01 += w * tx * ty;
                        m11 += w * ty * ty;
                        b0 += w * val * tx;
                        b1 += w * val * ty;
                    } else if coastline_mode == CoastlineMode::ZeroFlux {
                        m00 += w * tx * tx;
                        m01 += w * tx * ty;
                        m11 += w * ty * ty;
                    }
                };

                // East U(j, i)
                let w_e = u_face_weight(grid, weighting, e3u_f, g);
                accum_face(b.eu[g], w_e, grid.umask[g], u[f_off + g].to_f64());
                // West U(j, i-1)
                if i > 0 || periodic_x {
                    let gw = row_off + (i + nx - 1) % nx;
                    let w_w = u_face_weight(grid, weighting, e3u_f, gw);
                    accum_face(b.eu[gw], w_w, grid.umask[gw], u[f_off + gw].to_f64());
                } else if coastline_mode == CoastlineMode::ZeroFlux {
                    accum_face(b.eu[g], w_e, false, 0.0);
                }

                // North V
                let gn = if j + 1 == ny && north_fold == NorthFold::TPivot {
                    (ny - 2) * nx + ((nx - i) % nx)
                } else {
                    g
                };
                let w_n = v_face_weight(grid, weighting, e3v_f, gn);
                accum_face(b.ev[gn], w_n, grid.vmask[gn], v[f_off + gn].to_f64());
                // South V(j-1, i)
                if j > 0 {
                    let gs = g - nx;
                    let w_s = v_face_weight(grid, weighting, e3v_f, gs);
                    accum_face(b.ev[gs], w_s, grid.vmask[gs], v[f_off + gs].to_f64());
                } else if coastline_mode == CoastlineMode::ZeroFlux {
                    accum_face(b.ev[gn], w_n, false, 0.0);
                }

                if bad_val {
                    du[i] = nan;
                    dv[i] = nan;
                    continue;
                }
                let (u_east, v_north) = if !any_wet {
                    (0.0, 0.0)
                } else {
                    let tr = m00 + m11;
                    let det = m00 * m11 - m01 * m01;
                    if det > 1.0e-2 * tr * tr {
                        let inv_det = 1.0 / det;
                        (
                            (m11 * b0 - m01 * b1) * inv_det,
                            (m00 * b1 - m01 * b0) * inv_det,
                        )
                    } else if tr > 0.0 {
                        let diff = m00 - m11;
                        let disc = diff.hypot(2.0 * m01);
                        let lam_max = 0.5 * (tr + disc);
                        let (rx, ry) = if diff >= 0.0 {
                            (0.5 * (disc + diff), m01)
                        } else {
                            (m01, 0.5 * (disc - diff))
                        };
                        let rnorm = rx.hypot(ry);
                        if rnorm > 0.0 && lam_max > 0.0 {
                            let vx = rx / rnorm;
                            let vy = ry / rnorm;
                            let amp = (b0 * vx + b1 * vy) / lam_max;
                            (amp * vx, amp * vy)
                        } else {
                            (b0 / tr, b1 / tr)
                        }
                    } else {
                        (0.0, 0.0)
                    }
                };
                if !(u_east.is_finite() && v_north.is_finite()) {
                    du[i] = nan;
                    dv[i] = nan;
                } else {
                    du[i] = T::from_f64(u_east);
                    dv[i] = T::from_f64(v_north);
                }
            }
            return;
        }

        for i in 0..nx {
            let g = row_off + i;
            if !grid.tmask[g] {
                du[i] = nan;
                dv[i] = nan;
                continue;
            }

            // Zonal U-faces (west & east of T(j, i))
            let w_e = u_face_weight(grid, weighting, e3u_f, g);
            let mut num_u = 0.0_f64;
            let mut wet_u = 0.0_f64;
            let mut tot_u = w_e;
            if grid.umask[g] {
                let val = u[f_off + g].to_f64();
                num_u += w_e * val;
                wet_u += w_e;
            }
            if i > 0 || periodic_x {
                let gw = row_off + (i + nx - 1) % nx;
                let w_w = u_face_weight(grid, weighting, e3u_f, gw);
                tot_u += w_w;
                if grid.umask[gw] {
                    let val = u[f_off + gw].to_f64();
                    num_u += w_w * val;
                    wet_u += w_w;
                }
            } else {
                tot_u += w_e;
            }

            let ug = if wet_u > 0.0 {
                let den = match coastline_mode {
                    CoastlineMode::ZeroFlux => tot_u,
                    CoastlineMode::WetOnly => wet_u,
                };
                if den > 0.0 {
                    num_u / den
                } else {
                    0.0
                }
            } else {
                0.0
            };

            // Meridional V-faces (south & north of T(j, i))
            let (gn, sgn_n, vn_wet) = if j + 1 == ny && north_fold == NorthFold::TPivot {
                let gm = (ny - 2) * nx + ((nx - i) % nx);
                (gm, -1.0_f64, grid.vmask[gm])
            } else {
                (g, 1.0_f64, grid.vmask[g])
            };
            let w_n = v_face_weight(grid, weighting, e3v_f, gn);
            let mut num_v = 0.0_f64;
            let mut wet_v = 0.0_f64;
            let mut tot_v = w_n;
            if vn_wet {
                let val = sgn_n * v[f_off + gn].to_f64();
                num_v += w_n * val;
                wet_v += w_n;
            }
            if j > 0 {
                let gs = g - nx;
                let w_s = v_face_weight(grid, weighting, e3v_f, gs);
                tot_v += w_s;
                if grid.vmask[gs] {
                    let val = v[f_off + gs].to_f64();
                    num_v += w_s * val;
                    wet_v += w_s;
                }
            } else {
                tot_v += w_n;
            }

            let vg = if wet_v > 0.0 {
                let den = match coastline_mode {
                    CoastlineMode::ZeroFlux => tot_v,
                    CoastlineMode::WetOnly => wet_v,
                };
                if den > 0.0 {
                    num_v / den
                } else {
                    0.0
                }
            } else {
                0.0
            };

            if !(ug.is_finite() && vg.is_finite()) {
                du[i] = nan;
                dv[i] = nan;
            } else {
                du[i] = T::from_f64(ug);
                dv[i] = T::from_f64(vg);
            }
        }
    };

    if should_parallelize(total) {
        par_chunks_mut_2(u_out, v_out, nx, true, |start, du, dv| {
            eval_row(start / nx, du, dv);
        });
    } else {
        for (r, (du, dv)) in u_out
            .chunks_exact_mut(nx)
            .zip(v_out.chunks_exact_mut(nx))
            .enumerate()
        {
            eval_row(r, du, dv);
        }
    }

    Ok(())
}

struct CGridFaceBases {
    t_geo_e: Vec<[f64; 6]>,
    t_basis: Option<Vec<[f64; 6]>>,
    eu: Vec<[f64; 3]>,
    ev: Vec<[f64; 3]>,
}

fn build_cgrid_face_vectors(grid: &CGridView<'_>, need_t_basis: bool) -> Result<CGridFaceBases> {
    let ny = grid.ny;
    let nx = grid.nx;
    let npts = ny * nx;
    let par = should_parallelize(npts);
    let pt = points_to_unit_xyz_par(grid.t_lat_rad, grid.t_lon_rad);

    let pu = if grid.u_lat_rad.len() == npts && grid.u_lon_rad.len() == npts {
        points_to_unit_xyz_par(grid.u_lat_rad, grid.u_lon_rad)
    } else {
        let mut out = vec![[0.0_f64; 3]; npts];
        let fill_row = |j: usize, dst: &mut [[f64; 3]]| {
            let row = j * nx;
            for (i, slot) in dst.iter_mut().enumerate().take(nx) {
                let g = row + i;
                *slot = if i + 1 < nx {
                    unit_midpoint(pt[g], pt[g + 1], pt[g])
                } else if grid.periodic_x {
                    unit_midpoint(pt[g], pt[row], pt[g])
                } else {
                    extrap_half_step(pt[row + nx - 2], pt[g])
                };
            }
        };
        if par {
            par_chunks_mut(&mut out, nx, true, |start, r| fill_row(start / nx, r));
        } else {
            for (j, r) in out.chunks_exact_mut(nx).enumerate() {
                fill_row(j, r);
            }
        }
        out
    };

    let pv = if grid.v_lat_rad.len() == npts && grid.v_lon_rad.len() == npts {
        points_to_unit_xyz_par(grid.v_lat_rad, grid.v_lon_rad)
    } else {
        let mut out = vec![[0.0_f64; 3]; npts];
        let interior = (ny - 1) * nx;
        let fill_row = |j: usize, dst: &mut [[f64; 3]]| {
            let row = j * nx;
            for (i, slot) in dst.iter_mut().enumerate().take(nx) {
                let g = row + i;
                *slot = unit_midpoint(pt[g], pt[(j + 1) * nx + i], pt[g]);
            }
        };
        if par {
            par_chunks_mut(&mut out[..interior], nx, true, |start, r| {
                fill_row(start / nx, r);
            });
        } else {
            for (j, r) in out[..interior].chunks_exact_mut(nx).enumerate() {
                fill_row(j, r);
            }
        }
        let top = (ny - 1) * nx;
        for i in 0..nx {
            let g = top + i;
            out[g] = match grid.north_fold {
                NorthFold::FPivot => unit_midpoint(pt[g], pt[top + (nx - 1 - i)], pt[g]),
                NorthFold::TPivot => out[(ny - 2) * nx + ((nx - i) % nx)],
                NorthFold::None => extrap_half_step(pt[(ny - 2) * nx + i], pt[g]),
            };
        }
        out
    };

    let mut t_geo_e = vec![[0.0_f64; 6]; npts];
    let fill_geo = |g: usize, slot: &mut [f64; 6]| {
        let (slat, clat) = grid.t_lat_rad[g].sin_cos();
        let (slon, clon) = grid.t_lon_rad[g].sin_cos();
        *slot = [-slon, clon, 0.0, -slat * clon, -slat * slon, clat];
    };
    if par {
        par_chunks_mut(&mut t_geo_e, 4_096, true, |start, chunk| {
            for (k, slot) in chunk.iter_mut().enumerate() {
                fill_geo(start + k, slot);
            }
        });
    } else {
        for (g, slot) in t_geo_e.iter_mut().enumerate() {
            fill_geo(g, slot);
        }
    }

    let t_basis = if need_t_basis {
        let (ca, sa) =
            curvilinear_rotation_angles(grid.t_lat_rad, grid.t_lon_rad, ny, nx, grid.periodic_x)?;
        let mut tb = vec![[0.0_f64; 6]; npts];
        let fill_tb = |g: usize, slot: &mut [f64; 6]| {
            let geo = &t_geo_e[g];
            let c = ca[g];
            let s = sa[g];
            *slot = [
                c * geo[0] + s * geo[3],
                c * geo[1] + s * geo[4],
                s * geo[5],
                -s * geo[0] + c * geo[3],
                -s * geo[1] + c * geo[4],
                c * geo[5],
            ];
        };
        if par {
            par_chunks_mut(&mut tb, 4_096, true, |start, chunk| {
                for (k, slot) in chunk.iter_mut().enumerate() {
                    fill_tb(start + k, slot);
                }
            });
        } else {
            for (g, slot) in tb.iter_mut().enumerate() {
                fill_tb(g, slot);
            }
        }
        Some(tb)
    } else {
        None
    };

    let project_tangent = |dir: [f64; 3], p: [f64; 3]| -> Option<[f64; 3]> {
        let d = dot3(dir, p);
        normalize3([dir[0] - d * p[0], dir[1] - d * p[1], dir[2] - d * p[2]])
    };

    let mut eu = vec![[0.0_f64; 3]; npts];
    let fill_eu_row = |j: usize, dst: &mut [[f64; 3]]| {
        let row = j * nx;
        for (i, slot) in dst.iter_mut().enumerate().take(nx) {
            let g = row + i;
            let raw_dir = if i + 1 < nx || grid.periodic_x {
                sub3(pt[row + (i + 1) % nx], pt[g])
            } else {
                sub3(pt[g], pt[row + nx - 2])
            };
            let geo = &t_geo_e[g];
            *slot = project_tangent(raw_dir, pu[g]).unwrap_or([geo[0], geo[1], geo[2]]);
        }
    };
    if par {
        par_chunks_mut(&mut eu, nx, true, |start, r| fill_eu_row(start / nx, r));
    } else {
        for (j, r) in eu.chunks_exact_mut(nx).enumerate() {
            fill_eu_row(j, r);
        }
    }

    let mut ev = vec![[0.0_f64; 3]; npts];
    let interior = (ny - 1) * nx;
    let fill_ev_row = |j: usize, dst: &mut [[f64; 3]]| {
        let row = j * nx;
        for (i, slot) in dst.iter_mut().enumerate().take(nx) {
            let g = row + i;
            let raw_dir = sub3(pt[(j + 1) * nx + i], pt[g]);
            let geo = &t_geo_e[g];
            *slot = project_tangent(raw_dir, pv[g]).unwrap_or([geo[3], geo[4], geo[5]]);
        }
    };
    if par {
        par_chunks_mut(&mut ev[..interior], nx, true, |start, r| {
            fill_ev_row(start / nx, r);
        });
    } else {
        for (j, r) in ev[..interior].chunks_exact_mut(nx).enumerate() {
            fill_ev_row(j, r);
        }
    }
    let top = (ny - 1) * nx;
    for i in 0..nx {
        let g = top + i;
        let geo = &t_geo_e[g];
        ev[g] = match grid.north_fold {
            NorthFold::TPivot => {
                let e_m = ev[(ny - 2) * nx + ((nx - i) % nx)];
                [-e_m[0], -e_m[1], -e_m[2]]
            }
            NorthFold::FPivot => {
                let im = nx - 1 - i;
                let raw_dir = sub3(pt[top + im], pt[g]);
                if let Some(d) = project_tangent(raw_dir, pv[g]) {
                    d
                } else {
                    let fallback = sub3(pt[g], pt[(ny - 2) * nx + i]);
                    project_tangent(fallback, pv[g]).unwrap_or([geo[3], geo[4], geo[5]])
                }
            }
            NorthFold::None => {
                let raw_dir = sub3(pt[g], pt[(ny - 2) * nx + i]);
                project_tangent(raw_dir, pv[g]).unwrap_or([geo[3], geo[4], geo[5]])
            }
        };
    }

    Ok(CGridFaceBases {
        t_geo_e,
        t_basis,
        eu,
        ev,
    })
}

#[inline]
fn t_vec3<T: FullposFloat>(
    u: &[T],
    v: &[T],
    idx: usize,
    t_basis_row: &[f64; 6],
) -> Option<[f64; 3]> {
    let uf = u[idx].to_f64();
    let vf = v[idx].to_f64();
    if !(uf.is_finite() && vf.is_finite()) {
        return None;
    }
    Some([
        uf * t_basis_row[0] + vf * t_basis_row[3],
        uf * t_basis_row[1] + vf * t_basis_row[4],
        uf * t_basis_row[2] + vf * t_basis_row[5],
    ])
}

/// Project collocated `T`-point vectors `(u_t, v_t)` onto staggered Arakawa-C `(U, V)` faces.
///
/// Works in 3D spherical Cartesian space so cross-polar flows, grid rotations, and
/// tripolar north-fold sign inversions (`T`-pivot and `F`-pivot) are exact, while never
/// reading dry `!tmask` cells and masking dry `!umask` / `!vmask` faces to `dry_value`
/// (`NaN` by default).
#[allow(clippy::too_many_arguments)]
pub fn agrid_to_cgrid<T: ZeroAllocFloat>(
    u_t: &[T],
    v_t: &[T],
    n_outer: usize,
    grid: &CGridView<'_>,
    geographic: bool,
    weighting: StaggerWeighting,
    dry_value: f64,
) -> Result<(Vec<T>, Vec<T>)> {
    validate_grid_dims(grid.ny, grid.nx, grid.periodic_x, grid.north_fold)?;
    let _ = validate_field_pair(u_t, v_t, n_outer, grid.ny, grid.nx, "agrid_to_cgrid")?;
    if n_outer == 0 {
        return Ok((Vec::new(), Vec::new()));
    }
    let bases = build_cgrid_face_vectors(grid, !geographic)?;
    let basis_rows: &[[f64; 6]] = if geographic {
        &bases.t_geo_e
    } else {
        bases
            .t_basis
            .as_deref()
            .ok_or_else(|| FullposError::InvalidArgument("missing C-grid T-basis".into()))?
    };
    agrid_to_cgrid_with_bases(
        u_t, v_t, n_outer, grid, weighting, dry_value, &bases, basis_rows,
    )
}

#[allow(clippy::too_many_arguments)]
fn agrid_to_cgrid_with_bases<T: ZeroAllocFloat>(
    u_t: &[T],
    v_t: &[T],
    n_outer: usize,
    grid: &CGridView<'_>,
    weighting: StaggerWeighting,
    dry_value: f64,
    bases: &CGridFaceBases,
    basis_rows: &[[f64; 6]],
) -> Result<(Vec<T>, Vec<T>)> {
    let total = n_outer * grid.ny * grid.nx;
    let mut u_out = T::vec_zeroed(total);
    let mut v_out = T::vec_zeroed(total);
    agrid_to_cgrid_with_bases_into(
        u_t, v_t, n_outer, grid, weighting, dry_value, bases, basis_rows, &mut u_out, &mut v_out,
    )?;
    Ok((u_out, v_out))
}

#[allow(clippy::too_many_arguments)]
fn agrid_to_cgrid_with_bases_into<T: ZeroAllocFloat>(
    u_t: &[T],
    v_t: &[T],
    n_outer: usize,
    grid: &CGridView<'_>,
    weighting: StaggerWeighting,
    dry_value: f64,
    bases: &CGridFaceBases,
    basis_rows: &[[f64; 6]],
    u_out: &mut [T],
    v_out: &mut [T],
) -> Result<()> {
    let ny = grid.ny;
    let nx = grid.nx;
    let npts = ny * nx;
    let total = n_outer * npts;
    if u_out.len() != total || v_out.len() != total {
        return Err(FullposError::dim_mismatch(
            format!("agrid_to_cgrid output length {total}"),
            format!("u_out={}, v_out={}", u_out.len(), v_out.len()),
        ));
    }
    if total == 0 {
        return Ok(());
    }
    let periodic_x = grid.periodic_x;
    let north_fold = grid.north_fold;
    let nan = T::from_f64(f64::NAN);
    let dry_t = T::from_f64(dry_value);

    let eval_row = |global_row: usize, du: &mut [T], dv: &mut [T]| {
        let f = global_row / ny;
        let j = global_row % ny;
        let f_off = f * npts;
        let row_off = j * nx;

        for i in 0..nx {
            let g = row_off + i;

            // Project onto U(j, i)
            if !grid.umask[g] {
                du[i] = dry_t;
            } else {
                let mut acc = [0.0_f64; 3];
                let mut wsum = 0.0_f64;
                if grid.tmask[g] {
                    if let Some(v3) = t_vec3(u_t, v_t, f_off + g, &basis_rows[g]) {
                        let w = t_cell_weight(grid, weighting, g, true);
                        acc[0] += w * v3[0];
                        acc[1] += w * v3[1];
                        acc[2] += w * v3[2];
                        wsum += w;
                    }
                }
                if i + 1 < nx || periodic_x {
                    let gr = row_off + (i + 1) % nx;
                    if grid.tmask[gr] {
                        if let Some(v3) = t_vec3(u_t, v_t, f_off + gr, &basis_rows[gr]) {
                            let w = t_cell_weight(grid, weighting, gr, true);
                            acc[0] += w * v3[0];
                            acc[1] += w * v3[1];
                            acc[2] += w * v3[2];
                            wsum += w;
                        }
                    }
                }
                if wsum > 0.0 {
                    let inv = 1.0 / wsum;
                    let e = bases.eu[g];
                    du[i] = T::from_f64((acc[0] * e[0] + acc[1] * e[1] + acc[2] * e[2]) * inv);
                } else {
                    du[i] = nan;
                }
            }

            // Project onto V(j, i)
            if !grid.vmask[g] {
                dv[i] = dry_t;
            } else {
                let mut acc = [0.0_f64; 3];
                let mut wsum = 0.0_f64;
                if j + 1 == ny && north_fold == NorthFold::TPivot {
                    let im = (nx - i) % nx;
                    let g_s_mirror = (ny - 2) * nx + im;
                    let g_n_mirror = (ny - 1) * nx + im;
                    for &gt in &[g_s_mirror, g_n_mirror] {
                        if grid.tmask[gt] {
                            if let Some(v3) = t_vec3(u_t, v_t, f_off + gt, &basis_rows[gt]) {
                                let w = t_cell_weight(grid, weighting, gt, false);
                                acc[0] += w * v3[0];
                                acc[1] += w * v3[1];
                                acc[2] += w * v3[2];
                                wsum += w;
                            }
                        }
                    }
                } else {
                    if grid.tmask[g] {
                        if let Some(v3) = t_vec3(u_t, v_t, f_off + g, &basis_rows[g]) {
                            let w = t_cell_weight(grid, weighting, g, false);
                            acc[0] += w * v3[0];
                            acc[1] += w * v3[1];
                            acc[2] += w * v3[2];
                            wsum += w;
                        }
                    }
                    let g_north = if j + 1 < ny {
                        Some((j + 1) * nx + i)
                    } else if north_fold == NorthFold::FPivot {
                        Some(row_off + (nx - 1 - i))
                    } else {
                        None
                    };
                    if let Some(gn) = g_north {
                        if grid.tmask[gn] {
                            if let Some(v3) = t_vec3(u_t, v_t, f_off + gn, &basis_rows[gn]) {
                                let w = t_cell_weight(grid, weighting, gn, false);
                                acc[0] += w * v3[0];
                                acc[1] += w * v3[1];
                                acc[2] += w * v3[2];
                                wsum += w;
                            }
                        }
                    }
                }
                if wsum > 0.0 {
                    let inv = 1.0 / wsum;
                    let e = bases.ev[g];
                    dv[i] = T::from_f64((acc[0] * e[0] + acc[1] * e[1] + acc[2] * e[2]) * inv);
                } else {
                    dv[i] = nan;
                }
            }
        }
    };

    if should_parallelize(total) {
        par_chunks_mut_2(u_out, v_out, nx, true, |start, du, dv| {
            eval_row(start / nx, du, dv);
        });
    } else {
        for (r, (du, dv)) in u_out
            .chunks_exact_mut(nx)
            .zip(v_out.chunks_exact_mut(nx))
            .enumerate()
        {
            eval_row(r, du, dv);
        }
    }

    Ok(())
}

// ---------------------------------------------------------------------------
// Conservative Spherical Quad-Overlap CSR Builder & Plan Cache
// ---------------------------------------------------------------------------

/// Spherical cell polygon geometry for conservative quad-overlap weight assembly.
#[derive(Debug, Clone)]
struct CellQuadGeom {
    centers: Vec<[f64; 3]>,
    quads: Vec<[[f64; 3]; 4]>,
    bound_r: Vec<f64>,
    areas: Vec<f64>,
}

/// Signed spherical triangle area on unit sphere via van Oosterom & Strackee (1983).
#[inline]
fn signed_spherical_tri_area(a: [f64; 3], b: [f64; 3], c: [f64; 3]) -> f64 {
    let det = dot3(a, cross3(b, c));
    let den = 1.0 + dot3(a, b) + dot3(b, c) + dot3(c, a);
    if den > 0.0 && det.is_finite() {
        2.0 * det.atan2(den)
    } else {
        0.0
    }
}

/// Exact spherical triangle area on unit sphere via van Oosterom & Strackee (1983).
#[inline]
fn spherical_tri_area(a: [f64; 3], b: [f64; 3], c: [f64; 3]) -> f64 {
    signed_spherical_tri_area(a, b, c).abs()
}

#[inline]
fn spherical_quad_area(q: &[[f64; 3]; 4]) -> f64 {
    let d0 = dot3(q[0], cross3(q[1], q[2]));
    let d1 = dot3(q[1], cross3(q[2], q[3]));
    let d2 = dot3(q[2], cross3(q[3], q[0]));
    let d3 = dot3(q[3], cross3(q[0], q[1]));
    if d0 * d2 >= 0.0 {
        spherical_tri_area(q[0], q[1], q[2]) + spherical_tri_area(q[0], q[2], q[3])
    } else if d1 * d3 >= 0.0 {
        spherical_tri_area(q[1], q[2], q[3]) + spherical_tri_area(q[1], q[3], q[0])
    } else {
        (signed_spherical_tri_area(q[0], q[1], q[2]) + signed_spherical_tri_area(q[0], q[2], q[3]))
            .abs()
    }
}

#[inline]
fn tangent_basis_at(c: [f64; 3]) -> ([f64; 3], [f64; 3]) {
    let ref_axis = if c[2].abs() < 0.9 {
        [0.0, 0.0, 1.0]
    } else {
        [1.0, 0.0, 0.0]
    };
    let e1 = normalize3(cross3(ref_axis, c)).unwrap_or([1.0, 0.0, 0.0]);
    let e2 = cross3(c, e1);
    (e1, e2)
}

#[inline]
fn gnomonic_project(p: [f64; 3], c: [f64; 3], e1: [f64; 3], e2: [f64; 3]) -> Option<(f64, f64)> {
    let d = dot3(p, c);
    if d <= 0.05 {
        return None;
    }
    let inv = 1.0 / d;
    Some((dot3(p, e1) * inv, dot3(p, e2) * inv))
}

#[inline]
fn gnomonic_unproject(x: f64, y: f64, c: [f64; 3], e1: [f64; 3], e2: [f64; 3]) -> [f64; 3] {
    let inv = 1.0 / (1.0 + x * x + y * y).sqrt();
    [
        (c[0] + x * e1[0] + y * e2[0]) * inv,
        (c[1] + x * e1[1] + y * e2[1]) * inv,
        (c[2] + x * e1[2] + y * e2[2]) * inv,
    ]
}

fn poly_push_dedup(pts: &mut [(f64, f64); 4], len: &mut usize, p: (f64, f64)) {
    if *len > 0 {
        let prev = pts[*len - 1];
        if (p.0 - prev.0).hypot(p.1 - prev.1) <= 1.0e-13 {
            return;
        }
    }
    pts[*len] = p;
    *len += 1;
}

type SplitQuadResult = Option<([Poly2D; 2], usize, (f64, f64, f64, f64))>;

fn ensure_ccw_and_split(
    quad: &[[f64; 3]; 4],
    c: [f64; 3],
    e1: [f64; 3],
    e2: [f64; 3],
) -> SplitQuadResult {
    let mut raw = [(0.0_f64, 0.0_f64); 4];
    let mut n = 0_usize;
    for &v in quad {
        let gp = gnomonic_project(v, c, e1, e2)?;
        poly_push_dedup(&mut raw, &mut n, gp);
    }
    if n >= 2 && (raw[0].0 - raw[n - 1].0).hypot(raw[0].1 - raw[n - 1].1) <= 1.0e-13 {
        n -= 1;
    }
    if n < 3 {
        return None;
    }

    // Compute signed area and enforce CCW
    let mut signed = 0.0_f64;
    let mut x_min = f64::INFINITY;
    let mut x_max = f64::NEG_INFINITY;
    let mut y_min = f64::INFINITY;
    let mut y_max = f64::NEG_INFINITY;
    for i in 0..n {
        let (x0, y0) = raw[i];
        let (x1, y1) = raw[(i + 1) % n];
        signed += x0 * y1 - x1 * y0;
        x_min = x_min.min(x0);
        x_max = x_max.max(x0);
        y_min = y_min.min(y0);
        y_max = y_max.max(y0);
    }
    if signed.abs() <= 1.0e-26 {
        return None;
    }
    if signed < 0.0 {
        raw[..n].reverse();
    }

    // Check convexity; if convex keep as 1 Poly2D, else split along the reflex vertex diagonal
    let mut reflex_idx: Option<usize> = None;
    if n == 4 {
        for i in 0..4 {
            let a = raw[i];
            let b = raw[(i + 1) % 4];
            let d = raw[(i + 2) % 4];
            let cross = (b.0 - a.0) * (d.1 - b.1) - (b.1 - a.1) * (d.0 - b.0);
            if cross <= 0.0 {
                reflex_idx = Some((i + 1) % 4);
                break;
            }
        }
    }

    let mut out = [Poly2D::empty(), Poly2D::empty()];
    if let Some(r_idx) = reflex_idx {
        if r_idx == 1 || r_idx == 3 {
            out[0].pts[..3].copy_from_slice(&[raw[1], raw[2], raw[3]]);
            out[0].len = 3;
            out[1].pts[..3].copy_from_slice(&[raw[1], raw[3], raw[0]]);
            out[1].len = 3;
        } else {
            out[0].pts[..3].copy_from_slice(&[raw[0], raw[1], raw[2]]);
            out[0].len = 3;
            out[1].pts[..3].copy_from_slice(&[raw[0], raw[2], raw[3]]);
            out[1].len = 3;
        }
        Some((out, 2, (x_min, x_max, y_min, y_max)))
    } else {
        out[0].pts[..n].copy_from_slice(&raw[..n]);
        out[0].len = n;
        Some((out, 1, (x_min, x_max, y_min, y_max)))
    }
}

fn clip_convex_pieces_spherical_area(
    subj: &Poly2D,
    clip: &Poly2D,
    c: [f64; 3],
    e1: [f64; 3],
    e2: [f64; 3],
) -> f64 {
    if subj.len < 3 || clip.len < 3 {
        return 0.0;
    }
    let mut buf_a = *subj;
    let mut buf_b = Poly2D::empty();
    let mut cur = &mut buf_a;
    let mut nxt = &mut buf_b;
    for i in 0..clip.len {
        let (ax, ay) = clip.pts[i];
        let (bx, by) = clip.pts[(i + 1) % clip.len];
        let ex = bx - ax;
        let ey = by - ay;
        clip_halfplane(cur, nxt, |(px, py)| ex * (py - ay) - ey * (px - ax));
        if nxt.len < 3 {
            return 0.0;
        }
        core::mem::swap(&mut cur, &mut nxt);
    }
    if cur.len < 3 {
        return 0.0;
    }
    let u0 = gnomonic_unproject(cur.pts[0].0, cur.pts[0].1, c, e1, e2);
    let mut u_prev = gnomonic_unproject(cur.pts[1].0, cur.pts[1].1, c, e1, e2);
    let mut area = 0.0_f64;
    for &(px, py) in cur.pts.iter().take(cur.len).skip(2) {
        let u_curr = gnomonic_unproject(px, py, c, e1, e2);
        area += spherical_tri_area(u0, u_prev, u_curr);
        u_prev = u_curr;
    }
    area
}

struct CurvilinearQuadSpec<'a> {
    t_lat_rad: &'a [f64],
    t_lon_rad: &'a [f64],
    f_lat_rad: Option<(&'a [f64], &'a [f64])>,
    u_lat_rad: Option<(&'a [f64], &'a [f64])>,
    v_lat_rad: Option<(&'a [f64], &'a [f64])>,
    ny: usize,
    nx: usize,
    periodic_x: bool,
    north_fold: NorthFold,
}

fn build_curvilinear_quad_geom(spec: CurvilinearQuadSpec<'_>) -> Result<CellQuadGeom> {
    let ny = spec.ny;
    let nx = spec.nx;
    let periodic_x = spec.periodic_x;
    let north_fold = spec.north_fold;
    let npts = ny * nx;
    let par = should_parallelize(npts);
    let pt = points_to_unit_xyz_par(spec.t_lat_rad, spec.t_lon_rad);
    let pu = if let Some((ula, ulo)) = spec.u_lat_rad {
        points_to_unit_xyz_par(ula, ulo)
    } else {
        let mut out = vec![[0.0_f64; 3]; npts];
        let fill_row = |j: usize, dst: &mut [[f64; 3]]| {
            let row = j * nx;
            for (i, slot) in dst.iter_mut().enumerate().take(nx) {
                let g = row + i;
                *slot = if i + 1 < nx {
                    unit_midpoint(pt[g], pt[g + 1], pt[g])
                } else if periodic_x {
                    unit_midpoint(pt[g], pt[row], pt[g])
                } else {
                    extrap_half_step(pt[row + nx - 2], pt[g])
                };
            }
        };
        if par {
            par_chunks_mut(&mut out, nx, true, |start, r| fill_row(start / nx, r));
        } else {
            for (j, r) in out.chunks_exact_mut(nx).enumerate() {
                fill_row(j, r);
            }
        }
        out
    };
    let pv = if let Some((vla, vlo)) = spec.v_lat_rad {
        points_to_unit_xyz_par(vla, vlo)
    } else {
        let mut out = vec![[0.0_f64; 3]; npts];
        let interior = (ny - 1) * nx;
        let fill_row = |j: usize, dst: &mut [[f64; 3]]| {
            let row = j * nx;
            for (i, slot) in dst.iter_mut().enumerate().take(nx) {
                let g = row + i;
                *slot = unit_midpoint(pt[g], pt[(j + 1) * nx + i], pt[g]);
            }
        };
        if par {
            par_chunks_mut(&mut out[..interior], nx, true, |start, r| {
                fill_row(start / nx, r);
            });
        } else {
            for (j, r) in out[..interior].chunks_exact_mut(nx).enumerate() {
                fill_row(j, r);
            }
        }
        let top = (ny - 1) * nx;
        for i in 0..nx {
            let g = top + i;
            out[g] = match north_fold {
                NorthFold::FPivot => unit_midpoint(pt[g], pt[top + (nx - 1 - i)], pt[g]),
                NorthFold::TPivot => out[(ny - 2) * nx + ((nx - i) % nx)],
                NorthFold::None => extrap_half_step(pt[(ny - 2) * nx + i], pt[g]),
            };
        }
        out
    };
    let pf = if let Some((fla, flo)) = spec.f_lat_rad {
        points_to_unit_xyz_par(fla, flo)
    } else {
        let mut out = vec![[0.0_f64; 3]; npts];
        let interior = (ny - 1) * nx;
        let fill_row = |j: usize, dst: &mut [[f64; 3]]| {
            let r0 = j * nx;
            let r1 = (j + 1) * nx;
            for (i, slot) in dst.iter_mut().enumerate().take(nx) {
                let g = r0 + i;
                *slot = if i + 1 < nx || periodic_x {
                    let ir = (i + 1) % nx;
                    let sum = [
                        pt[r0 + i][0] + pt[r0 + ir][0] + pt[r1 + i][0] + pt[r1 + ir][0],
                        pt[r0 + i][1] + pt[r0 + ir][1] + pt[r1 + i][1] + pt[r1 + ir][1],
                        pt[r0 + i][2] + pt[r0 + ir][2] + pt[r1 + i][2] + pt[r1 + ir][2],
                    ];
                    normalize3(sum).unwrap_or(pu[g])
                } else {
                    extrap_half_step(pv[r0 + nx - 2], pv[r0 + nx - 1])
                };
            }
        };
        if par {
            par_chunks_mut(&mut out[..interior], nx, true, |start, r| {
                fill_row(start / nx, r);
            });
        } else {
            for (j, r) in out[..interior].chunks_exact_mut(nx).enumerate() {
                fill_row(j, r);
            }
        }
        let top = (ny - 1) * nx;
        for i in 0..nx {
            let g = top + i;
            out[g] = match north_fold {
                NorthFold::FPivot => {
                    let ir = (i + 1) % nx;
                    let ml = nx - 1 - i;
                    let mr = nx - 1 - ir;
                    let sum = [
                        pt[top + i][0] + pt[top + ir][0] + pt[top + ml][0] + pt[top + mr][0],
                        pt[top + i][1] + pt[top + ir][1] + pt[top + ml][1] + pt[top + mr][1],
                        pt[top + i][2] + pt[top + ir][2] + pt[top + ml][2] + pt[top + mr][2],
                    ];
                    normalize3(sum).unwrap_or(pu[g])
                }
                NorthFold::TPivot => out[(ny - 2) * nx + ((nx - 1 - i) % nx)],
                NorthFold::None => {
                    if i + 1 < nx || periodic_x {
                        extrap_half_step(pu[(ny - 2) * nx + i], pu[g])
                    } else {
                        extrap_half_step(out[top + nx - 2], out[top + nx - 2])
                    }
                }
            };
        }
        if north_fold == NorthFold::None && !periodic_x {
            let g = top + nx - 1;
            out[g] = extrap_half_step(pv[top + nx - 2], pv[g]);
        }
        out
    };

    // Build virtual south (j = -1) and west (i = -1 when !periodic_x) F corners
    let mut f_south = vec![[0.0_f64; 3]; nx];
    for i in 0..nx {
        f_south[i] = normalize3([
            2.0 * pu[i][0] - pf[i][0],
            2.0 * pu[i][1] - pf[i][1],
            2.0 * pu[i][2] - pf[i][2],
        ])
        .unwrap_or(pt[i]);
    }
    let mut f_west = vec![[0.0_f64; 3]; ny];
    if !periodic_x {
        for (j, slot) in f_west.iter_mut().enumerate().take(ny) {
            let g0 = j * nx;
            *slot = normalize3([
                2.0 * pv[g0][0] - pf[g0][0],
                2.0 * pv[g0][1] - pf[g0][1],
                2.0 * pv[g0][2] - pf[g0][2],
            ])
            .unwrap_or(pt[g0]);
        }
    }
    let f_sw_corner = normalize3([
        2.0 * pt[0][0] - pf[0][0],
        2.0 * pt[0][1] - pf[0][1],
        2.0 * pt[0][2] - pf[0][2],
    ])
    .unwrap_or(pt[0]);

    let mut quads = vec![[[0.0_f64; 3]; 4]; npts];
    let mut centers = vec![[0.0_f64; 3]; npts];
    let mut bound_r = vec![0.0_f64; npts];
    let mut areas = vec![0.0_f64; npts];

    let build_row = |j: usize,
                     q_row: &mut [[[f64; 3]; 4]],
                     c_row: &mut [[f64; 3]],
                     r_row: &mut [f64],
                     a_row: &mut [f64]| {
        let row = j * nx;
        for i in 0..nx {
            let g = row + i;
            let ne = pf[g];
            let nw = if i > 0 {
                pf[g - 1]
            } else if periodic_x {
                pf[row + nx - 1]
            } else {
                f_west[j]
            };
            let se = if j > 0 {
                pf[(j - 1) * nx + i]
            } else {
                f_south[i]
            };
            let sw = if j > 0 {
                if i > 0 {
                    pf[(j - 1) * nx + (i - 1)]
                } else if periodic_x {
                    pf[(j - 1) * nx + (nx - 1)]
                } else {
                    f_west[j - 1]
                }
            } else if i > 0 {
                f_south[i - 1]
            } else if periodic_x {
                f_south[nx - 1]
            } else {
                f_sw_corner
            };
            let q = [sw, se, ne, nw];
            q_row[i] = q;
            let c = normalize3([
                q[0][0] + q[1][0] + q[2][0] + q[3][0],
                q[0][1] + q[1][1] + q[2][1] + q[3][1],
                q[0][2] + q[1][2] + q[2][2] + q[3][2],
            ])
            .unwrap_or(pt[g]);
            c_row[i] = c;
            let max_d2 = q.iter().map(|&v| dist2_xyz(c, v)).fold(0.0_f64, f64::max);
            r_row[i] = max_d2.sqrt();
            a_row[i] = spherical_quad_area(&q);
        }
    };

    if should_parallelize(npts) {
        let jobs: Vec<_> = quads
            .chunks_exact_mut(nx)
            .zip(centers.chunks_exact_mut(nx))
            .zip(bound_r.chunks_exact_mut(nx))
            .zip(areas.chunks_exact_mut(nx))
            .enumerate()
            .collect();
        par_for_each_vec(jobs, true, |(j, (((q_r, c_r), r_r), a_r))| {
            build_row(j, q_r, c_r, r_r, a_r);
        });
    } else {
        for j in 0..ny {
            let s = j * nx;
            let e = s + nx;
            build_row(
                j,
                &mut quads[s..e],
                &mut centers[s..e],
                &mut bound_r[s..e],
                &mut areas[s..e],
            );
        }
    }

    Ok(CellQuadGeom {
        centers,
        quads,
        bound_r,
        areas,
    })
}

fn build_conservative_grid_quad_geom(grid: &ConservativeGrid) -> Result<CellQuadGeom> {
    match grid {
        ConservativeGrid::Healpix(hp) => {
            let npts = hp.npoints;
            let nside = hp.nside;
            let nested = hp.order == HealpixOrder::Nested;
            let mut centers = vec![[0.0_f64; 3]; npts];
            let mut quads = vec![[[0.0_f64; 3]; 4]; npts];
            let mut bound_r = vec![0.0_f64; npts];
            let areas = vec![4.0 * PI / (npts as f64); npts];

            let k_shift = nside.trailing_zeros();
            let fill_pix = |idx: usize| -> ([f64; 3], [[f64; 3]; 4], f64) {
                let (f, ii, jj) = if nested {
                    crate::conservative::hp_nest_to_fij(idx, k_shift)
                } else {
                    hp.ring_pix_to_fij_general(idx)
                };
                let c_s = fij_corner_to_z_lon(nside, f, ii, jj);
                let c_e = fij_corner_to_z_lon(nside, f, ii + 1, jj);
                let c_n = fij_corner_to_z_lon(nside, f, ii + 1, jj + 1);
                let c_w = fij_corner_to_z_lon(nside, f, ii, jj + 1);
                let to_xyz = |(z, lon): (f64, f64)| -> [f64; 3] {
                    let r = (1.0 - z * z).max(0.0).sqrt();
                    let (sl, cl) = lon.sin_cos();
                    [r * cl, r * sl, z]
                };
                let q = [to_xyz(c_s), to_xyz(c_e), to_xyz(c_n), to_xyz(c_w)];
                let c = normalize3([
                    q[0][0] + q[1][0] + q[2][0] + q[3][0],
                    q[0][1] + q[1][1] + q[2][1] + q[3][1],
                    q[0][2] + q[1][2] + q[2][2] + q[3][2],
                ])
                .unwrap_or(q[0]);
                let max_d2 = q.iter().map(|&v| dist2_xyz(c, v)).fold(0.0_f64, f64::max);
                (c, q, max_d2.sqrt())
            };

            if should_parallelize(npts) {
                par_chunks_mut_3(
                    &mut centers,
                    &mut quads,
                    &mut bound_r,
                    4_096,
                    true,
                    |start, c_c, q_c, r_c| {
                        for k in 0..c_c.len() {
                            let (cc, qq, rr) = fill_pix(start + k);
                            c_c[k] = cc;
                            q_c[k] = qq;
                            r_c[k] = rr;
                        }
                    },
                );
            } else {
                for idx in 0..npts {
                    let (cc, qq, rr) = fill_pix(idx);
                    centers[idx] = cc;
                    quads[idx] = qq;
                    bound_r[idx] = rr;
                }
            }

            Ok(CellQuadGeom {
                centers,
                quads,
                bound_r,
                areas,
            })
        }
        ConservativeGrid::GaussianRings { .. } | ConservativeGrid::RegularLatLon { .. } => {
            let desc = RingGridDesc::from_conservative_grid(grid)?;
            let npts = desc.npoints;
            let mut centers = vec![[0.0_f64; 3]; npts];
            let mut quads = vec![[[0.0_f64; 3]; 4]; npts];
            let mut bound_r = vec![0.0_f64; npts];
            let areas = desc.cell_areas_user_order();

            for r in 0..desc.nlat {
                let z_hi = desc.z_hi[r].clamp(-1.0, 1.0);
                let z_lo = desc.z_lo[r].clamp(-1.0, 1.0);
                let r_hi = (1.0 - z_hi * z_hi).max(0.0).sqrt();
                let r_lo = (1.0 - z_lo * z_lo).max(0.0).sqrt();
                let z_mid = 0.5 * (z_hi + z_lo);
                let r_mid = (1.0 - z_mid * z_mid).max(0.0).sqrt();
                let off = desc.user_row_offsets[r];
                let n = desc.nloen[r];
                for c_int in 0..n {
                    let (lon0, lon1, c_user) = match &desc.lon_spec {
                        RingLonSpec::UniformPeriodic { lon0_rad } => {
                            let dlon = TWO_PI / (n as f64);
                            let l0 = lon0_rad + ((c_int as f64) - 0.5) * dlon;
                            (l0, l0 + dlon, c_int)
                        }
                        RingLonSpec::Explicit {
                            edges_rad,
                            lon_reversed,
                        } => {
                            let cu = if *lon_reversed { n - 1 - c_int } else { c_int };
                            (edges_rad[c_int], edges_rad[c_int + 1], cu)
                        }
                    };
                    let idx = off + c_user;
                    let (sl0, cl0) = lon0.sin_cos();
                    let (sl1, cl1) = lon1.sin_cos();
                    let q = [
                        [r_lo * cl0, r_lo * sl0, z_lo],
                        [r_lo * cl1, r_lo * sl1, z_lo],
                        [r_hi * cl1, r_hi * sl1, z_hi],
                        [r_hi * cl0, r_hi * sl0, z_hi],
                    ];
                    let lon_mid = 0.5 * (lon0 + lon1);
                    let (slm, clm) = lon_mid.sin_cos();
                    let cen = [r_mid * clm, r_mid * slm, z_mid];
                    let max_d2 = q.iter().map(|&v| dist2_xyz(cen, v)).fold(0.0_f64, f64::max);
                    quads[idx] = q;
                    centers[idx] = cen;
                    bound_r[idx] = max_d2.sqrt();
                }
            }

            Ok(CellQuadGeom {
                centers,
                quads,
                bound_r,
                areas,
            })
        }
    }
}

struct QuadOverlapContext<'a> {
    tree: &'a SphereKdTree,
    src_quads: &'a [[[f64; 3]; 4]],
    src_bound_r: &'a [f64],
    max_src_r: f64,
    tgt: &'a CellQuadGeom,
}

impl QuadOverlapContext<'_> {
    #[inline]
    fn compute_row(
        &self,
        t: usize,
        scratch: &mut KdScratch,
        cand: &mut Vec<(u32, f64)>,
        entries: &mut Vec<(u32, f64)>,
    ) {
        entries.clear();
        let t_area = self.tgt.areas[t];
        if !(t_area > 0.0 && t_area.is_finite()) {
            return;
        }
        let ct = self.tgt.centers[t];
        let (e1, e2) = tangent_basis_at(ct);
        let Some((t_pieces, t_np, t_bbox)) = ensure_ccw_and_split(&self.tgt.quads[t], ct, e1, e2)
        else {
            return;
        };

        let rad = (self.tgt.bound_r[t] + self.max_src_r + 1.0e-12).min(2.0);
        self.tree
            .within_chord2_unsorted(ct, rad * rad, scratch, cand);

        let mut total_w = 0.0_f64;
        for &(s_u32, d2) in cand.iter() {
            let s = s_u32 as usize;
            let limit = self.tgt.bound_r[t] + self.src_bound_r[s] + 1.0e-12;
            if d2 > limit * limit {
                continue;
            }
            let Some((s_pieces, s_np, s_bbox)) =
                ensure_ccw_and_split(&self.src_quads[s], ct, e1, e2)
            else {
                continue;
            };
            if s_bbox.1 <= t_bbox.0
                || t_bbox.1 <= s_bbox.0
                || s_bbox.3 <= t_bbox.2
                || t_bbox.3 <= s_bbox.2
            {
                continue;
            }
            let mut ov = 0.0_f64;
            for tp in &t_pieces[..t_np] {
                for sp in &s_pieces[..s_np] {
                    ov += clip_convex_pieces_spherical_area(sp, tp, ct, e1, e2);
                }
            }
            if ov > 1.0e-16 * t_area {
                entries.push((s_u32, ov));
                total_w += ov;
            }
        }
        if total_w > 0.0 {
            let inv = 1.0 / total_w;
            for (_, w) in entries.iter_mut() {
                *w *= inv;
            }
            entries.sort_unstable_by_key(|&(c, _)| c);
        } else {
            entries.clear();
        }
    }
}

fn build_quad_overlap_csr(src: CellQuadGeom, tgt: &CellQuadGeom) -> Result<CsrWeights> {
    let CellQuadGeom {
        centers,
        quads,
        bound_r,
        areas,
    } = src;
    drop(areas);
    let n_src = centers.len();
    let n_tgt = tgt.centers.len();
    if n_src == 0 || n_tgt == 0 {
        return Ok(CsrWeights {
            n_tgt,
            n_src,
            row_ptr: vec![0_u64; n_tgt + 1],
            col_idx: Vec::new(),
            weights: Vec::new(),
        });
    }
    let tree = SphereKdTree::build_from_xyz(centers)?;
    let max_src_r = bound_r.iter().copied().fold(0.0_f64, f64::max);
    let ctx = QuadOverlapContext {
        tree: &tree,
        src_quads: &quads,
        src_bound_r: &bound_r,
        max_src_r,
        tgt,
    };

    let tile_rows = target_tile_size().clamp(64, 4096);
    let max_slab_rows = (csr_slab_budget_bytes() / 256).max(tile_rows).min(n_tgt);
    let mut row_ptr = Vec::with_capacity(n_tgt + 1);
    row_ptr.push(0_u64);
    let mut col_idx = Vec::new();
    let mut weights = Vec::new();

    struct TileCsr {
        counts: Vec<u32>,
        cols: Vec<u32>,
        ws: Vec<f64>,
    }

    for slab_start in (0..n_tgt).step_by(max_slab_rows) {
        let slab_end = (slab_start + max_slab_rows).min(n_tgt);
        let slab_len = slab_end - slab_start;
        if should_parallelize(slab_len) {
            let sub_rows = 64.min(tile_rows);
            let n_sub = slab_len.div_ceil(sub_rows);
            let tiles: Vec<TileCsr> = par_map_collect_with_scratch(
                n_sub,
                1,
                true,
                || {
                    (
                        KdScratch::new(),
                        Vec::with_capacity(32),
                        Vec::with_capacity(8),
                    )
                },
                |ti, (scratch, cand, entries)| {
                    let r0 = slab_start + ti * sub_rows;
                    let r1 = (r0 + sub_rows).min(slab_end);
                    let len = r1 - r0;
                    let mut counts = Vec::with_capacity(len);
                    let mut cols = Vec::with_capacity(len * 4);
                    let mut ws = Vec::with_capacity(len * 4);
                    for t in r0..r1 {
                        ctx.compute_row(t, scratch, cand, entries);
                        counts.push(entries.len() as u32);
                        for &(c, w) in entries.iter() {
                            cols.push(c);
                            ws.push(w);
                        }
                    }
                    TileCsr { counts, cols, ws }
                },
            );
            let slab_nnz: usize = tiles.iter().map(|tile| tile.cols.len()).sum();
            col_idx.reserve(slab_nnz);
            weights.reserve(slab_nnz);
            let mut offset = col_idx.len() as u64;
            for tile in tiles {
                for cnt in tile.counts {
                    offset += u64::from(cnt);
                    row_ptr.push(offset);
                }
                col_idx.extend_from_slice(&tile.cols);
                weights.extend_from_slice(&tile.ws);
            }
        } else {
            let mut scratch = KdScratch::new();
            let mut cand = Vec::with_capacity(32);
            let mut entries = Vec::with_capacity(8);
            for t in slab_start..slab_end {
                ctx.compute_row(t, &mut scratch, &mut cand, &mut entries);
                for &(c, w) in &entries {
                    col_idx.push(c);
                    weights.push(w);
                }
                row_ptr.push(col_idx.len() as u64);
            }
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

/// Target grid representation for [`regrid_cgrid_vector`].
#[allow(clippy::large_enum_variant)]
pub enum CGridTarget<'a> {
    /// Target `ArakawaCGrid` (`C -> C` staggered vector remapping).
    CGrid {
        grid: CGridView<'a>,
        weighting: StaggerWeighting,
        dry_value: f64,
    },
    /// Target 2D curvilinear / projected `A`-grid `(ny, nx)` (`C -> A`).
    CurvilinearA {
        lats_rad: &'a [f64],
        lons_rad: &'a [f64],
        ny: usize,
        nx: usize,
        periodic_x: bool,
        north_fold: NorthFold,
        rot_cos_sin: Option<(&'a [f64], &'a [f64])>,
    },
    /// Target structured `ConservativeGrid` (`RegularLatLon`, `GaussianRings`, `Healpix`) (`C -> A`).
    StructuredA {
        spec: ConservativeGrid,
        lats_rad: &'a [f64],
        lons_rad: &'a [f64],
    },
    /// Target unstructured / arbitrary `(n_tgt)` point cloud (`C -> A`, non-conservative methods).
    PointsA {
        lats_rad: &'a [f64],
        lons_rad: &'a [f64],
    },
}

impl CGridTarget<'_> {
    fn lats_lons_rad(&self) -> (&[f64], &[f64]) {
        match self {
            Self::CGrid { grid, .. } => (grid.t_lat_rad, grid.t_lon_rad),
            Self::CurvilinearA {
                lats_rad, lons_rad, ..
            } => (lats_rad, lons_rad),
            Self::StructuredA {
                lats_rad, lons_rad, ..
            } => (lats_rad, lons_rad),
            Self::PointsA { lats_rad, lons_rad } => (lats_rad, lons_rad),
        }
    }

    fn fingerprint(&self, method: CGridRegridMethod) -> Fingerprint {
        let mut h1 = 0x243f_6a88_85a3_08d3_u64;
        let mut h2 = 0x1319_8a2e_0370_7344_u64;
        let mix = |h1: &mut u64, h2: &mut u64, v: u64| {
            *h1 = h1.rotate_left(11).wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ v;
            *h2 = h2
                .rotate_left(7)
                .wrapping_add(v.wrapping_mul(0xbf58_476d_1ce4_e5b9));
        };
        let hash_slice = |h1: &mut u64, h2: &mut u64, s: &[f64]| {
            mix(h1, h2, s.len() as u64);
            for &v in s {
                let b = v.to_bits();
                *h1 = (*h1 ^ b)
                    .wrapping_mul(0x9e37_79b9_7f4a_7c15)
                    .rotate_left(17);
                *h2 = h2
                    .wrapping_add(b.wrapping_mul(0xbf58_476d_1ce4_e5b9))
                    .rotate_left(13);
            }
        };
        mix(&mut h1, &mut h2, method.code());
        match self {
            Self::CGrid { grid, .. } => {
                mix(&mut h1, &mut h2, 10);
                mix(&mut h1, &mut h2, grid.ny as u64);
                mix(&mut h1, &mut h2, grid.nx as u64);
                mix(&mut h1, &mut h2, u64::from(grid.periodic_x));
                mix(&mut h1, &mut h2, grid.north_fold.code());
                hash_slice(&mut h1, &mut h2, grid.t_lat_rad);
                hash_slice(&mut h1, &mut h2, grid.t_lon_rad);
                if method == CGridRegridMethod::Conservative {
                    hash_slice(&mut h1, &mut h2, grid.f_lat_rad);
                    hash_slice(&mut h1, &mut h2, grid.f_lon_rad);
                    hash_slice(&mut h1, &mut h2, grid.u_lat_rad);
                    hash_slice(&mut h1, &mut h2, grid.u_lon_rad);
                    hash_slice(&mut h1, &mut h2, grid.v_lat_rad);
                    hash_slice(&mut h1, &mut h2, grid.v_lon_rad);
                }
            }
            Self::CurvilinearA {
                lats_rad,
                lons_rad,
                ny,
                nx,
                periodic_x,
                north_fold,
                ..
            } => {
                mix(&mut h1, &mut h2, 20);
                mix(&mut h1, &mut h2, *ny as u64);
                mix(&mut h1, &mut h2, *nx as u64);
                mix(&mut h1, &mut h2, u64::from(*periodic_x));
                mix(&mut h1, &mut h2, north_fold.code());
                hash_slice(&mut h1, &mut h2, lats_rad);
                hash_slice(&mut h1, &mut h2, lons_rad);
            }
            Self::StructuredA { spec, .. } => {
                mix(&mut h1, &mut h2, 30);
                let fp = spec.fingerprint();
                mix(&mut h1, &mut h2, fp.0);
                mix(&mut h1, &mut h2, fp.1);
            }
            Self::PointsA { lats_rad, lons_rad } => {
                mix(&mut h1, &mut h2, 40);
                hash_slice(&mut h1, &mut h2, lats_rad);
                hash_slice(&mut h1, &mut h2, lons_rad);
            }
        }
        Fingerprint(h1, h2)
    }
}

fn source_grid_fingerprint(src: &CGridView<'_>, method: CGridRegridMethod) -> Fingerprint {
    let mut h1 = 0x6a09_e667_f3bc_c908_u64;
    let mut h2 = 0xbb67_ae85_84ca_a73b_u64;
    let mix = |h1: &mut u64, h2: &mut u64, v: u64| {
        *h1 = (*h1 ^ v)
            .wrapping_mul(0x9e37_79b9_7f4a_7c15)
            .rotate_left(13);
        *h2 = h2
            .wrapping_add(v.wrapping_mul(0xbf58_476d_1ce4_e5b9))
            .rotate_left(9);
    };
    let hash_slice = |h1: &mut u64, h2: &mut u64, s: &[f64]| {
        mix(h1, h2, s.len() as u64);
        for &v in s {
            let b = v.to_bits();
            *h1 = (*h1 ^ b)
                .wrapping_mul(0x9e37_79b9_7f4a_7c15)
                .rotate_left(17);
            *h2 = h2
                .wrapping_add(b.wrapping_mul(0xbf58_476d_1ce4_e5b9))
                .rotate_left(13);
        }
    };
    mix(&mut h1, &mut h2, src.ny as u64);
    mix(&mut h1, &mut h2, src.nx as u64);
    mix(&mut h1, &mut h2, u64::from(src.periodic_x));
    mix(&mut h1, &mut h2, src.north_fold.code());
    mix(&mut h1, &mut h2, method.code());
    hash_slice(&mut h1, &mut h2, src.t_lat_rad);
    hash_slice(&mut h1, &mut h2, src.t_lon_rad);
    if method == CGridRegridMethod::Conservative {
        hash_slice(&mut h1, &mut h2, src.f_lat_rad);
        hash_slice(&mut h1, &mut h2, src.f_lon_rad);
        hash_slice(&mut h1, &mut h2, src.u_lat_rad);
        hash_slice(&mut h1, &mut h2, src.u_lon_rad);
        hash_slice(&mut h1, &mut h2, src.v_lat_rad);
        hash_slice(&mut h1, &mut h2, src.v_lon_rad);
    } else if method == CGridRegridMethod::Voronoi {
        hash_slice(&mut h1, &mut h2, src.e1t);
        hash_slice(&mut h1, &mut h2, src.e2t);
    }
    Fingerprint(h1, h2)
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct CGridCacheKey {
    src: Fingerprint,
    tgt: Fingerprint,
}

static GLOBAL_CGRID_CACHE: OnceLock<BoundedLruCache<CGridCacheKey, CsrWeights>> = OnceLock::new();

fn cgrid_cache() -> &'static BoundedLruCache<CGridCacheKey, CsrWeights> {
    GLOBAL_CGRID_CACHE.get_or_init(BoundedLruCache::default)
}

/// Clear the bounded global Arakawa-C CSR plan cache.
pub fn clear_cgrid_caches() {
    if let Some(cache) = GLOBAL_CGRID_CACHE.get() {
        cache.clear();
    }
}

pub(crate) fn sync_cgrid_cache_limit() {
    if let Some(cache) = GLOBAL_CGRID_CACHE.get() {
        cache.set_max_entries(runtime_config::horizontal_plan_cache_size());
    }
}

fn build_cgrid_target_csr(
    src: &CGridView<'_>,
    tgt: &CGridTarget<'_>,
    method: CGridRegridMethod,
) -> Result<CsrWeights> {
    let (t_lats, t_lons) = tgt.lats_lons_rad();
    match method {
        CGridRegridMethod::Conservative => {
            let src_geom = build_curvilinear_quad_geom(CurvilinearQuadSpec {
                t_lat_rad: src.t_lat_rad,
                t_lon_rad: src.t_lon_rad,
                f_lat_rad: Some((src.f_lat_rad, src.f_lon_rad)),
                u_lat_rad: Some((src.u_lat_rad, src.u_lon_rad)),
                v_lat_rad: Some((src.v_lat_rad, src.v_lon_rad)),
                ny: src.ny,
                nx: src.nx,
                periodic_x: src.periodic_x,
                north_fold: src.north_fold,
            })?;
            let tgt_geom = match tgt {
                CGridTarget::CGrid { grid, .. } => {
                    build_curvilinear_quad_geom(CurvilinearQuadSpec {
                        t_lat_rad: grid.t_lat_rad,
                        t_lon_rad: grid.t_lon_rad,
                        f_lat_rad: Some((grid.f_lat_rad, grid.f_lon_rad)),
                        u_lat_rad: Some((grid.u_lat_rad, grid.u_lon_rad)),
                        v_lat_rad: Some((grid.v_lat_rad, grid.v_lon_rad)),
                        ny: grid.ny,
                        nx: grid.nx,
                        periodic_x: grid.periodic_x,
                        north_fold: grid.north_fold,
                    })?
                }
                CGridTarget::CurvilinearA {
                    lats_rad,
                    lons_rad,
                    ny,
                    nx,
                    periodic_x,
                    north_fold,
                    ..
                } => build_curvilinear_quad_geom(CurvilinearQuadSpec {
                    t_lat_rad: lats_rad,
                    t_lon_rad: lons_rad,
                    f_lat_rad: None,
                    u_lat_rad: None,
                    v_lat_rad: None,
                    ny: *ny,
                    nx: *nx,
                    periodic_x: *periodic_x,
                    north_fold: *north_fold,
                })?,
                CGridTarget::StructuredA { spec, .. } => build_conservative_grid_quad_geom(spec)?,
                CGridTarget::PointsA { .. } => {
                    return Err(FullposError::InvalidArgument(
                        "method='conservative' requires a structured/curvilinear/HEALPix target grid with cell geometry; use 'fe', 'voronoi', 'knn', or 'nearest' for unstructured point clouds".to_string(),
                    ));
                }
            };
            build_quad_overlap_csr(src_geom, &tgt_geom)
        }
        CGridRegridMethod::Fe => {
            let tripolar_north = src.north_fold == NorthFold::FPivot;
            let mesh = FeMesh::from_curvilinear_2d(
                src.t_lat_rad,
                src.t_lon_rad,
                src.ny,
                src.nx,
                src.periodic_x,
                tripolar_north,
            )?;
            let plan = FePlan::build(
                &mesh,
                t_lats,
                t_lons,
                None,
                None,
                FeOptions {
                    quad_mode: FeQuadMode::Isoparametric,
                    projection_fail: FeProjectionFail::MissingValue,
                    missing_mode: FeMissingMode::MissingIfAll,
                    lsm_weight_adjustment: 0.0,
                    validate_mesh: false,
                    ..FeOptions::default()
                },
            )?;
            plan.to_csr()
        }
        CGridRegridMethod::Nearest => {
            let plan = KnnPlan::build(
                src.t_lat_rad,
                src.t_lon_rad,
                t_lats,
                t_lons,
                KnnPick::NearestLowestIndex,
                crate::knn::DistanceWeighting::NearestNeighbour,
                None,
            )?;
            plan.to_csr()
        }
        CGridRegridMethod::Knn => {
            let plan = KnnPlan::build(
                src.t_lat_rad,
                src.t_lon_rad,
                t_lats,
                t_lons,
                KnnPick::NClosest(4),
                crate::knn::DistanceWeighting::Shepard { power: 2.0 },
                None,
            )?;
            plan.to_csr()
        }
        CGridRegridMethod::Voronoi => {
            let areas: Vec<f64> = src
                .e1t
                .iter()
                .zip(src.e2t.iter())
                .map(|(a, b)| a * b)
                .collect();
            let cfg = VoronoiConfig {
                fill_unassigned_nearest: true,
                ..VoronoiConfig::default()
            };
            let plan = VoronoiPlan::build(
                src.t_lat_rad,
                src.t_lon_rad,
                t_lats,
                t_lons,
                Some(&areas),
                None,
                None,
                &cfg,
            )?;
            plan.to_csr()
        }
    }
}

fn get_or_build_cgrid_csr(
    src: &CGridView<'_>,
    tgt: &CGridTarget<'_>,
    method: CGridRegridMethod,
) -> Result<Arc<CsrWeights>> {
    let key = CGridCacheKey {
        src: source_grid_fingerprint(src, method),
        tgt: tgt.fingerprint(method),
    };
    cgrid_cache().get_or_build_with(key, || build_cgrid_target_csr(src, tgt, method))
}

/// Remap staggered Arakawa-C `(u_c, v_c)` fields to either any FullPos A-grid or a target
/// `ArakawaCGrid` (`C -> A` or `C -> C`), streaming outer frames in `4`-frame strips to bound
/// intermediate scratch while leveraging [`crate::vector::apply_weights_csr_vector`] register-blocked SpMM.
#[allow(clippy::too_many_arguments)]
pub fn regrid_cgrid_vector<T: ZeroAllocFloat>(
    u: &[T],
    v: &[T],
    n_outer: usize,
    src: &CGridView<'_>,
    tgt: &CGridTarget<'_>,
    method: CGridRegridMethod,
    missing_mode: MissingValueMode,
    weighting: StaggerWeighting,
    coastline_mode: CoastlineMode,
    e3u: E3Slice<'_>,
    e3v: E3Slice<'_>,
    tgt_mask_a: Option<&[bool]>,
) -> Result<(Vec<T>, Vec<T>)> {
    validate_grid_dims(src.ny, src.nx, src.periodic_x, src.north_fold)?;
    let (n_src, _) = validate_field_pair(u, v, n_outer, src.ny, src.nx, "regrid_staggered_vector")?;
    let e3u = e3u.validate(n_outer, n_src, "e3u")?;
    let e3v = e3v.validate(n_outer, n_src, "e3v")?;

    let (t_lats, t_lons) = tgt.lats_lons_rad();
    let n_tgt = t_lats.len();
    if t_lons.len() != n_tgt {
        return Err(FullposError::dim_mismatch(
            format!("target lat length {n_tgt}"),
            format!("lon length {}", t_lons.len()),
        ));
    }
    if let Some(tm) = tgt_mask_a {
        if tm.len() != n_tgt {
            return Err(FullposError::dim_mismatch(
                format!("target_mask length {n_tgt}"),
                format!("{}", tm.len()),
            ));
        }
    }
    if let CGridTarget::CGrid { grid, .. } = tgt {
        validate_grid_dims(grid.ny, grid.nx, grid.periodic_x, grid.north_fold)?;
    }

    let csr = get_or_build_cgrid_csr(src, tgt, method)?;
    let src_bases = build_cgrid_face_vectors(src, false)?;
    let tgt_bases = if let CGridTarget::CGrid { grid, .. } = tgt {
        Some(build_cgrid_face_vectors(grid, false)?)
    } else {
        None
    };
    let tgt_rot = match tgt {
        CGridTarget::CurvilinearA { rot_cos_sin, .. } => *rot_cos_sin,
        _ => None,
    };
    if let Some((ca, sa)) = tgt_rot {
        if ca.len() != n_tgt || sa.len() != n_tgt {
            return Err(FullposError::dim_mismatch(
                format!("tgt rotation cosines length {n_tgt}"),
                format!("cos={}, sin={}", ca.len(), sa.len()),
            ));
        }
    }

    let tgt_cgrid_masks: Option<(Vec<bool>, Vec<bool>, Vec<bool>)> =
        if let (CGridTarget::CGrid { grid: tgrid, .. }, Some(tm)) = (tgt, tgt_mask_a) {
            let tny = tgrid.ny;
            let tnx = tgrid.nx;
            let mut tmask_eff = vec![false; n_tgt];
            let mut umask_eff = vec![false; n_tgt];
            let mut vmask_eff = vec![false; n_tgt];
            let fill_mask_row =
                |j: usize, tm_row: &mut [bool], um_row: &mut [bool], vm_row: &mut [bool]| {
                    let row = j * tnx;
                    for i in 0..tnx {
                        let g = row + i;
                        tm_row[i] = tgrid.tmask[g] && tm[g];
                        let right_ok = if i + 1 < tnx || tgrid.periodic_x {
                            tm[row + (i + 1) % tnx]
                        } else {
                            true
                        };
                        um_row[i] = tgrid.umask[g] && tm[g] && right_ok;
                        let north_ok = if j + 1 < tny {
                            tm[(j + 1) * tnx + i]
                        } else {
                            match tgrid.north_fold {
                                NorthFold::FPivot => tm[row + (tnx - 1 - i)],
                                NorthFold::TPivot => {
                                    let im = (tnx - i) % tnx;
                                    tm[(tny - 2) * tnx + im] && tm[(tny - 1) * tnx + im]
                                }
                                NorthFold::None => true,
                            }
                        };
                        vm_row[i] = tgrid.vmask[g] && tm[g] && north_ok;
                    }
                };
            if should_parallelize(n_tgt) {
                par_chunks_mut_3(
                    &mut tmask_eff,
                    &mut umask_eff,
                    &mut vmask_eff,
                    tnx,
                    true,
                    |start, tm_row, um_row, vm_row| {
                        fill_mask_row(start / tnx, tm_row, um_row, vm_row);
                    },
                );
            } else {
                for (j, ((tm_row, um_row), vm_row)) in tmask_eff
                    .chunks_exact_mut(tnx)
                    .zip(umask_eff.chunks_exact_mut(tnx))
                    .zip(vmask_eff.chunks_exact_mut(tnx))
                    .enumerate()
                {
                    fill_mask_row(j, tm_row, um_row, vm_row);
                }
            }
            Some((tmask_eff, umask_eff, vmask_eff))
        } else {
            None
        };

    let out_total = n_outer.checked_mul(n_tgt).ok_or_else(|| {
        FullposError::InvalidArgument("regrid_staggered_vector output overflows usize".into())
    })?;
    if n_outer == 0 {
        return Ok((Vec::new(), Vec::new()));
    }
    let mut u_out = T::vec_zeroed(out_total);
    let mut v_out = T::vec_zeroed(out_total);
    if n_tgt == 0 {
        return Ok((u_out, v_out));
    }
    let nan = T::from_f64(f64::NAN);

    let tgt_a_bases: Option<Vec<[f64; 6]>> = if tgt_bases.is_none() {
        Some(build_source_bases(t_lats, t_lons, tgt_rot))
    } else {
        None
    };
    let tgt_vec_bases: &[[f64; 6]] = match (tgt_bases.as_ref(), tgt_a_bases.as_deref()) {
        (Some(tb), _) => &tb.t_geo_e,
        (None, Some(ab)) => ab,
        (None, None) => {
            return Err(FullposError::InvalidArgument(
                "missing target vector tangent bases".into(),
            ));
        }
    };

    let strip_cap = n_outer.min(CGRID_STRIP_FRAMES);
    let mut ut_geo_buf = T::vec_zeroed(strip_cap * n_src);
    let mut vt_geo_buf = T::vec_zeroed(strip_cap * n_src);
    let (mut ut_tgt_buf, mut vt_tgt_buf) = if matches!(tgt, CGridTarget::CGrid { .. }) {
        (
            T::vec_zeroed(strip_cap * n_tgt),
            T::vec_zeroed(strip_cap * n_tgt),
        )
    } else {
        (Vec::new(), Vec::new())
    };

    for f0 in (0..n_outer).step_by(CGRID_STRIP_FRAMES) {
        let nf = (n_outer - f0).min(CGRID_STRIP_FRAMES);
        let src_len = nf * n_src;
        let tgt_len = nf * n_tgt;
        let s0 = f0 * n_src;
        let s1 = s0 + src_len;
        let d0 = f0 * n_tgt;
        let d1 = d0 + tgt_len;
        let sub_e3u = e3u.slice_strip(s0, s1);
        let sub_e3v = e3v.slice_strip(s0, s1);

        // Step 1: Coastline-masked wet-only face-to-center geographic reconstruction
        cgrid_to_agrid_with_bases_into(
            &u[s0..s1],
            &v[s0..s1],
            nf,
            src,
            weighting,
            coastline_mode,
            true,
            sub_e3u,
            sub_e3v,
            Some(&src_bases),
            &mut ut_geo_buf[..src_len],
            &mut vt_geo_buf[..src_len],
        )?;

        // Step 2 & Step 3: 3D spherical Cartesian vector integration + target projection/masking
        match (tgt, tgt_bases.as_ref()) {
            (
                CGridTarget::CGrid {
                    grid: tgrid,
                    weighting: t_wt,
                    dry_value,
                },
                Some(tb),
            ) => {
                apply_weights_csr_vector_with_bases_into(
                    &csr.row_ptr,
                    &csr.col_idx,
                    &csr.weights,
                    n_src,
                    &src_bases.t_geo_e,
                    tgt_vec_bases,
                    &ut_geo_buf[..src_len],
                    &vt_geo_buf[..src_len],
                    nf,
                    Some(src.tmask),
                    missing_mode,
                    &mut ut_tgt_buf[..tgt_len],
                    &mut vt_tgt_buf[..tgt_len],
                )?;
                let masked_grid = tgt_cgrid_masks.as_ref().map(|(tm, um, vm)| CGridView {
                    tmask: tm,
                    umask: um,
                    vmask: vm,
                    ..*tgrid
                });
                let eff_tgrid = masked_grid.as_ref().unwrap_or(tgrid);
                agrid_to_cgrid_with_bases_into(
                    &ut_tgt_buf[..tgt_len],
                    &vt_tgt_buf[..tgt_len],
                    nf,
                    eff_tgrid,
                    *t_wt,
                    *dry_value,
                    tb,
                    &tb.t_geo_e,
                    &mut u_out[d0..d1],
                    &mut v_out[d0..d1],
                )?;
                if let Some((_, um_eff, vm_eff)) = tgt_cgrid_masks.as_ref() {
                    if !dry_value.is_nan() {
                        if should_parallelize(tgt_len) {
                            let chunk = 4_096.min(n_tgt);
                            par_chunks_mut_2(
                                &mut u_out[d0..d1],
                                &mut v_out[d0..d1],
                                chunk,
                                true,
                                |start, u_c, v_c| {
                                    let mut idx = start % n_tgt;
                                    for k in 0..u_c.len() {
                                        if tgrid.umask[idx] && !um_eff[idx] {
                                            u_c[k] = nan;
                                        }
                                        if tgrid.vmask[idx] && !vm_eff[idx] {
                                            v_c[k] = nan;
                                        }
                                        idx += 1;
                                        if idx == n_tgt {
                                            idx = 0;
                                        }
                                    }
                                },
                            );
                        } else {
                            for (u_f, v_f) in u_out[d0..d1]
                                .chunks_exact_mut(n_tgt)
                                .zip(v_out[d0..d1].chunks_exact_mut(n_tgt))
                            {
                                for idx in 0..n_tgt {
                                    if tgrid.umask[idx] && !um_eff[idx] {
                                        u_f[idx] = nan;
                                    }
                                    if tgrid.vmask[idx] && !vm_eff[idx] {
                                        v_f[idx] = nan;
                                    }
                                }
                            }
                        }
                    }
                }
            }
            (CGridTarget::CGrid { .. }, None) => {
                return Err(FullposError::InvalidArgument(
                    "missing target C-grid face bases".into(),
                ));
            }
            _ => {
                apply_weights_csr_vector_with_bases_into(
                    &csr.row_ptr,
                    &csr.col_idx,
                    &csr.weights,
                    n_src,
                    &src_bases.t_geo_e,
                    tgt_vec_bases,
                    &ut_geo_buf[..src_len],
                    &vt_geo_buf[..src_len],
                    nf,
                    Some(src.tmask),
                    missing_mode,
                    &mut u_out[d0..d1],
                    &mut v_out[d0..d1],
                )?;
                if let Some(tm) = tgt_mask_a {
                    if should_parallelize(tgt_len) {
                        let chunk = 4_096.min(n_tgt);
                        par_chunks_mut_2(
                            &mut u_out[d0..d1],
                            &mut v_out[d0..d1],
                            chunk,
                            true,
                            |start, u_c, v_c| {
                                let mut idx = start % n_tgt;
                                for k in 0..u_c.len() {
                                    if !tm[idx] {
                                        u_c[k] = nan;
                                        v_c[k] = nan;
                                    }
                                    idx += 1;
                                    if idx == n_tgt {
                                        idx = 0;
                                    }
                                }
                            },
                        );
                    } else {
                        for (u_f, v_f) in u_out[d0..d1]
                            .chunks_exact_mut(n_tgt)
                            .zip(v_out[d0..d1].chunks_exact_mut(n_tgt))
                        {
                            for idx in 0..n_tgt {
                                if !tm[idx] {
                                    u_f[idx] = nan;
                                    v_f[idx] = nan;
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    Ok((u_out, v_out))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_synthetic_orca(ny: usize, nx: usize, fold: NorthFold) -> CGridGeometry {
        let mut t_lat = vec![0.0_f64; ny * nx];
        let mut t_lon = vec![0.0_f64; ny * nx];
        let mut tmask = vec![true; ny * nx];

        for j in 0..ny {
            let frac = (j as f64) / ((ny - 1) as f64);
            let lat_base = (-70.0 + 156.0 * frac).to_radians();
            for i in 0..nx {
                let g = j * nx + i;
                if fold == NorthFold::FPivot && j + 1 == ny {
                    // Symmetric across the Arctic fold seam (i <-> nx - 1 - i)
                    let i_sym = i.min(nx - 1 - i);
                    let ang = PI * ((i_sym as f64) + 0.5) / ((nx / 2) as f64);
                    let sign = if i < nx / 2 { -1.0 } else { 1.0 };
                    t_lat[g] = 86.0_f64.to_radians();
                    t_lon[g] = ang + if sign > 0.0 { 0.02 } else { -0.02 };
                } else if fold == NorthFold::TPivot && j + 1 == ny {
                    let i_sym = (nx - i) % nx;
                    let i_eff = i.min(i_sym);
                    t_lat[g] = 86.0_f64.to_radians();
                    t_lon[g] = TWO_PI * (i_eff as f64) / (nx as f64);
                } else {
                    let lon = TWO_PI * (i as f64) / (nx as f64);
                    t_lat[g] = lat_base + 0.02 * frac * (2.0 * lon).sin();
                    t_lon[g] = (lon + 0.015 * frac * (2.0 * lon).cos()).rem_euclid(TWO_PI);
                }
                // Small mid-latitude island
                if j >= ny / 3 && j <= ny / 3 + 1 && i >= nx / 3 && i <= nx / 3 + 1 {
                    tmask[g] = false;
                }
            }
        }
        // Southern continent rim
        for slot in tmask.iter_mut().take(nx) {
            *slot = false;
        }

        infer_cgrid_geometry(
            ny,
            nx,
            &t_lat,
            &t_lon,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            Some(&tmask),
            None,
            None,
            None,
            true,
            fold,
            6_371_229.0,
        )
        .unwrap()
    }

    #[test]
    fn discrete_div_curl_identities_and_gauss_theorem() {
        for fold in [NorthFold::None, NorthFold::FPivot, NorthFold::TPivot] {
            let ny = 14;
            let nx = 24;
            let geom = make_synthetic_orca(ny, nx, fold);
            let view = geom.as_view();
            let npts = ny * nx;

            // 1) Divergence-free streamfunction psi at F-points (zero on dry/coastal F-points)
            let mut psi = vec![0.0_f64; npts];
            for j in 0..ny {
                for i in 0..nx {
                    let g = j * nx + i;
                    if geom.fmask[g] {
                        psi[g] =
                            (2.0 * geom.f_lat_rad[g]).sin() * (3.0 * geom.f_lon_rad[g] + 0.4).cos();
                    }
                }
            }
            if fold == NorthFold::FPivot {
                for i in 0..nx {
                    let im = (2 * nx - 2 - i) % nx;
                    if i < im {
                        psi[(ny - 1) * nx + im] = psi[(ny - 1) * nx + i];
                    }
                }
            } else if fold == NorthFold::TPivot {
                for i in 0..nx {
                    let im = (nx - 1 - i) % nx;
                    psi[(ny - 1) * nx + i] = psi[(ny - 2) * nx + im];
                }
            }

            let mut u_psi = vec![1.0e6_f64; npts];
            let mut v_psi = vec![1.0e6_f64; npts];
            for j in 0..ny {
                for i in 0..nx {
                    let g = j * nx + i;
                    if geom.umask[g] {
                        let psi_s = if j > 0 { psi[(j - 1) * nx + i] } else { 0.0 };
                        u_psi[g] = -(psi[g] - psi_s) / geom.e2u[g];
                    }
                    if geom.vmask[g] {
                        let psi_w = psi[j * nx + (i + nx - 1) % nx];
                        v_psi[g] = (psi[g] - psi_w) / geom.e1v[g];
                    }
                }
            }

            let div = cgrid_divergence(
                &u_psi,
                &v_psi,
                1,
                &view,
                E3Slice::None,
                E3Slice::None,
                E3Slice::None,
            )
            .unwrap();
            for g in 0..npts {
                if geom.tmask[g] {
                    assert!(
                        div[g].abs() < 1.0e-15,
                        "fold={fold:?} g={g} div(curl(psi))={}",
                        div[g]
                    );
                } else {
                    assert!(div[g].is_nan());
                }
            }

            // 2) Irrotational velocity potential phi at T-points -> curl(grad(phi)) == 0
            let mut phi = vec![1.0e6_f64; npts];
            for j in 0..ny {
                for i in 0..nx {
                    let g = j * nx + i;
                    if geom.tmask[g] {
                        phi[g] = (geom.t_lat_rad[g]).cos() * (2.0 * geom.t_lon_rad[g]).sin();
                    }
                }
            }
            if fold == NorthFold::TPivot {
                for i in 0..nx {
                    let im = (nx - i) % nx;
                    if i < im && geom.tmask[(ny - 1) * nx + i] {
                        phi[(ny - 1) * nx + im] = phi[(ny - 1) * nx + i];
                    }
                }
            }
            let mut u_phi = vec![1.0e6_f64; npts];
            let mut v_phi = vec![1.0e6_f64; npts];
            for j in 0..ny {
                for i in 0..nx {
                    let g = j * nx + i;
                    if geom.umask[g] {
                        let gr = j * nx + (i + 1) % nx;
                        u_phi[g] = (phi[gr] - phi[g]) / geom.e1u[g];
                    }
                    if geom.vmask[g] {
                        let gn = if j + 1 < ny {
                            (j + 1) * nx + i
                        } else if fold == NorthFold::FPivot {
                            j * nx + (nx - 1 - i)
                        } else {
                            (ny - 2) * nx + ((nx - i) % nx)
                        };
                        v_phi[g] = (phi[gn] - phi[g]) / geom.e2v[g];
                    }
                }
            }
            let vort = cgrid_vorticity(&u_phi, &v_phi, 1, &view, CoastlineSlip::FreeSlip).unwrap();
            for g in 0..npts {
                if geom.fmask[g] {
                    assert!(
                        vort[g].abs() < 1.0e-15,
                        "fold={fold:?} g={g} curl(grad(phi))={}",
                        vort[g]
                    );
                }
            }

            // 3) Discrete Gauss divergence theorem on arbitrary wet field (with 1e6 sentinels on dry)
            let mut u_rand = vec![1.0e6_f64; npts];
            let mut v_rand = vec![1.0e6_f64; npts];
            for g in 0..npts {
                if geom.umask[g] {
                    u_rand[g] = ((g as f64) * 0.37).sin();
                }
                if geom.vmask[g] {
                    v_rand[g] = ((g as f64) * 0.53).cos();
                }
            }
            if fold == NorthFold::FPivot {
                for i in 0..(nx / 2) {
                    let g0 = (ny - 1) * nx + i;
                    let gm = (ny - 1) * nx + (nx - 1 - i);
                    if geom.vmask[g0] && geom.vmask[gm] {
                        v_rand[gm] = -v_rand[g0] * (geom.e1v[g0] / geom.e1v[gm]);
                    } else if !geom.vmask[g0] || !geom.vmask[gm] {
                        // Inconsistent asymmetric mask on fold cannot happen on symmetric tmask
                    }
                }
            }
            let div_r = cgrid_divergence(
                &u_rand,
                &v_rand,
                1,
                &view,
                E3Slice::None,
                E3Slice::None,
                E3Slice::None,
            )
            .unwrap();
            let mut integral = 0.0_f64;
            let mut l1_flux = 0.0_f64;
            for j in 0..ny {
                let row_w = if fold == NorthFold::TPivot && j + 1 == ny {
                    0.5
                } else {
                    1.0
                };
                for i in 0..nx {
                    let g = j * nx + i;
                    if geom.tmask[g] {
                        let cell_flux = row_w * div_r[g] * geom.e1t[g] * geom.e2t[g];
                        integral += cell_flux;
                        l1_flux += cell_flux.abs();
                    }
                }
            }
            assert!(
                integral.abs() <= 1.0e-13 * l1_flux.max(1.0),
                "fold={fold:?} Gauss divergence integral={integral} (l1_flux={l1_flux})"
            );
        }
    }

    #[test]
    fn regrid_solid_body_and_conservative_zero_bleeding_f32_f64() {
        let ny = 12;
        let nx = 24;
        let mut t_lat = vec![0.0_f64; ny * nx];
        let mut t_lon = vec![0.0_f64; ny * nx];
        let mut tmask = vec![true; ny * nx];
        for j in 0..ny {
            let lat = (-75.0 + 150.0 * (j as f64) / ((ny - 1) as f64)).to_radians();
            for i in 0..nx {
                let g = j * nx + i;
                t_lat[g] = lat;
                t_lon[g] = TWO_PI * (i as f64) / (nx as f64);
                if (4..=6).contains(&j) && (8..=10).contains(&i) {
                    tmask[g] = false;
                }
            }
        }
        let geom = infer_cgrid_geometry(
            ny,
            nx,
            &t_lat,
            &t_lon,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            Some(&tmask),
            None,
            None,
            None,
            true,
            NorthFold::None,
            6_371_229.0,
        )
        .unwrap();
        let view = geom.as_view();

        // Cross-polar solid-body flow projected onto C-grid faces, with 1e6 dry sentinel
        let omega = 15.0_f64;
        let mut ug_t = vec![1.0e6_f64; ny * nx];
        let mut vg_t = vec![1.0e6_f64; ny * nx];
        for g in 0..ny * nx {
            if geom.tmask[g] {
                ug_t[g] = -omega * geom.t_lat_rad[g].sin() * geom.t_lon_rad[g].sin();
                vg_t[g] = -omega * geom.t_lon_rad[g].cos();
            }
        }
        let (uc, vc) =
            agrid_to_cgrid(&ug_t, &vg_t, 1, &view, true, StaggerWeighting::Area, 1.0e6).unwrap();

        // Regrid conservatively to RegularLatLon 6x12
        let tgt_lats: Vec<f64> = (-2..=2).map(|k| (k as f64 * 25.0).to_radians()).collect();
        let tgt_lons: Vec<f64> = (0..12).map(|k| (k as f64 * 30.0).to_radians()).collect();
        let mut t_pts_lat = Vec::with_capacity(tgt_lats.len() * tgt_lons.len());
        let mut t_pts_lon = Vec::with_capacity(tgt_lats.len() * tgt_lons.len());
        for &la in &tgt_lats {
            for &lo in &tgt_lons {
                t_pts_lat.push(la);
                t_pts_lon.push(lo);
            }
        }
        let tgt = CGridTarget::StructuredA {
            spec: ConservativeGrid::RegularLatLon {
                lats_rad: tgt_lats,
                lons_rad: tgt_lons,
                lat_bounds_rad: None,
                lon_bounds_rad: None,
            },
            lats_rad: &t_pts_lat,
            lons_rad: &t_pts_lon,
        };
        let (u_a, v_a) = regrid_cgrid_vector(
            &uc,
            &vc,
            1,
            &view,
            &tgt,
            CGridRegridMethod::Conservative,
            MissingValueMode::MissingIfAll,
            StaggerWeighting::Flux,
            CoastlineMode::WetOnly,
            E3Slice::None,
            E3Slice::None,
            None,
        )
        .unwrap();

        for idx in 0..t_pts_lat.len() {
            if u_a[idx].is_finite() {
                assert!(u_a[idx].abs() < 20.0 && v_a[idx].abs() < 20.0);
                let lat_d = t_pts_lat[idx].to_degrees();
                let lon_d = t_pts_lon[idx].to_degrees();
                let near_island =
                    (-35.0..=30.0).contains(&lat_d) && (85.0..=185.0).contains(&lon_d);
                if !near_island {
                    let exp_u = -omega * t_pts_lat[idx].sin() * t_pts_lon[idx].sin();
                    let exp_v = -omega * t_pts_lon[idx].cos();
                    assert!((u_a[idx] - exp_u).abs() < 1.5, "u mismatch at {idx}");
                    assert!((v_a[idx] - exp_v).abs() < 1.5, "v mismatch at {idx}");
                }
            }
        }

        // f32 native parity
        let uc32: Vec<f32> = uc.iter().map(|&x| x as f32).collect();
        let vc32: Vec<f32> = vc.iter().map(|&x| x as f32).collect();
        let (u32, v32) = regrid_cgrid_vector(
            &uc32,
            &vc32,
            1,
            &view,
            &tgt,
            CGridRegridMethod::Conservative,
            MissingValueMode::MissingIfAll,
            StaggerWeighting::Flux,
            CoastlineMode::WetOnly,
            E3Slice::None,
            E3Slice::None,
            None,
        )
        .unwrap();
        for idx in 0..t_pts_lat.len() {
            assert_eq!(u32[idx].is_finite(), u_a[idx].is_finite());
            if u32[idx].is_finite() {
                assert!((u32[idx] as f64 - u_a[idx]).abs() < 1.0e-4);
                assert!((v32[idx] as f64 - v_a[idx]).abs() < 1.0e-4);
            }
        }
    }

    #[test]
    fn test_concave_quad_reflex_all_four_vertices_area_and_clip() {
        let to_xyz = |lat_deg: f64, lon_deg: f64| -> [f64; 3] {
            let la = lat_deg.to_radians();
            let lo = lon_deg.to_radians();
            [la.cos() * lo.cos(), la.cos() * lo.sin(), la.sin()]
        };

        // Base concave chevron with reflex vertex at index 2:
        // (0,0), (2,0), (0.6,0.6), (0,2) degrees
        let base = [
            to_xyz(0.0, 0.0),
            to_xyz(0.0, 2.0),
            to_xyz(0.6, 0.6),
            to_xyz(2.0, 0.0),
        ];
        // Analytical exact area = (0,1,2) + (0,2,3) since index 2 is reflex
        let analytical_area = spherical_tri_area(base[0], base[1], base[2])
            + spherical_tri_area(base[0], base[2], base[3]);

        // Enclosing convex box covering [-1, 3] deg x [-1, 3] deg
        let enclosing = [
            to_xyz(-1.0, -1.0),
            to_xyz(-1.0, 3.0),
            to_xyz(3.0, 3.0),
            to_xyz(3.0, -1.0),
        ];
        let center = to_xyz(1.0, 1.0);
        let (e1, e2) = tangent_basis_at(center);
        let (enc_pieces, enc_n, _) = ensure_ccw_and_split(&enclosing, center, e1, e2).unwrap();
        assert_eq!(enc_n, 1);

        // Rotate vertices to place the reflex vertex at each of indices 0, 1, 2, 3,
        // and also test reversed (CW) vertex orderings.
        for shift in 0..4 {
            let mut q = [
                base[shift],
                base[(shift + 1) % 4],
                base[(shift + 2) % 4],
                base[(shift + 3) % 4],
            ];
            for rev in [false, true] {
                if rev {
                    q.reverse();
                }
                let q_area = spherical_quad_area(&q);
                assert!(
                    (q_area - analytical_area).abs() <= 1.0e-13,
                    "shift={shift} rev={rev}: q_area={q_area}, expected={analytical_area}"
                );

                let (pieces, np, _) = ensure_ccw_and_split(&q, center, e1, e2).unwrap();
                assert_eq!(np, 2);

                let mut split_tri_sum = 0.0_f64;
                let mut clip_sum = 0.0_f64;
                for p in &pieces[..np] {
                    assert_eq!(p.len, 3);
                    let a = p.pts[0];
                    let b = p.pts[1];
                    let d = p.pts[2];
                    let cross = (b.0 - a.0) * (d.1 - b.1) - (b.1 - a.1) * (d.0 - b.0);
                    assert!(
                        cross > 0.0,
                        "shift={shift} rev={rev}: split triangle is not strictly CCW (cross={cross})"
                    );
                    let ua = gnomonic_unproject(a.0, a.1, center, e1, e2);
                    let ub = gnomonic_unproject(b.0, b.1, center, e1, e2);
                    let ud = gnomonic_unproject(d.0, d.1, center, e1, e2);
                    split_tri_sum += spherical_tri_area(ua, ub, ud);
                    clip_sum +=
                        clip_convex_pieces_spherical_area(p, &enc_pieces[0], center, e1, e2);
                }
                assert!(
                    (split_tri_sum - analytical_area).abs() <= 1.0e-13,
                    "shift={shift} rev={rev}: split_tri_sum={split_tri_sum}, expected={analytical_area}"
                );
                assert!(
                    (clip_sum - analytical_area).abs() <= 1.0e-13,
                    "shift={shift} rev={rev}: clip_sum={clip_sum}, expected={analytical_area}"
                );
            }
        }
    }

    #[test]
    fn cgrid_conservative_fingerprint_tracks_staggered_uv_coordinates() {
        let ny = 2_usize;
        let nx = 2_usize;
        let t_lat = vec![0.0_f64, 0.0, 0.2, 0.2];
        let t_lon = vec![0.0_f64, 0.2, 0.0, 0.2];
        let f_lat = vec![0.1_f64, 0.1, 0.3, 0.3];
        let f_lon = vec![0.1_f64, 0.3, 0.1, 0.3];
        let u_lat_a = vec![0.0_f64, 0.0, 0.2, 0.2];
        let u_lon_a = vec![0.1_f64, 0.3, 0.1, 0.3];
        let v_lat_a = vec![0.1_f64, 0.1, 0.3, 0.3];
        let v_lon_a = vec![0.0_f64, 0.2, 0.0, 0.2];
        let e = vec![1.0_f64; 4];
        let mask = vec![true; 4];

        let mut u_lat_b = u_lat_a.clone();
        u_lat_b[0] = 0.03;
        let mut v_lon_b = v_lon_a.clone();
        v_lon_b[0] = 0.03;

        let src_a = CGridView {
            ny,
            nx,
            periodic_x: false,
            north_fold: NorthFold::None,
            t_lat_rad: &t_lat,
            t_lon_rad: &t_lon,
            u_lat_rad: &u_lat_a,
            u_lon_rad: &u_lon_a,
            v_lat_rad: &v_lat_a,
            v_lon_rad: &v_lon_a,
            f_lat_rad: &f_lat,
            f_lon_rad: &f_lon,
            e1t: &e,
            e2t: &e,
            e1u: &e,
            e2u: &e,
            e1v: &e,
            e2v: &e,
            e1f: &e,
            e2f: &e,
            tmask: &mask,
            umask: &mask,
            vmask: &mask,
            fmask: &mask,
        };
        let src_b_u = CGridView {
            u_lat_rad: &u_lat_b,
            ..src_a
        };
        let src_b_v = CGridView {
            v_lon_rad: &v_lon_b,
            ..src_a
        };

        let fp_a = source_grid_fingerprint(&src_a, CGridRegridMethod::Conservative);
        let fp_b_u = source_grid_fingerprint(&src_b_u, CGridRegridMethod::Conservative);
        let fp_b_v = source_grid_fingerprint(&src_b_v, CGridRegridMethod::Conservative);
        assert_ne!(fp_a, fp_b_u);
        assert_ne!(fp_a, fp_b_v);

        let tgt_a = CGridTarget::CGrid {
            grid: src_a,
            weighting: StaggerWeighting::Area,
            dry_value: f64::NAN,
        };
        let tgt_b_u = CGridTarget::CGrid {
            grid: src_b_u,
            weighting: StaggerWeighting::Area,
            dry_value: f64::NAN,
        };
        let tgt_b_v = CGridTarget::CGrid {
            grid: src_b_v,
            weighting: StaggerWeighting::Area,
            dry_value: f64::NAN,
        };
        assert_ne!(
            tgt_a.fingerprint(CGridRegridMethod::Conservative),
            tgt_b_u.fingerprint(CGridRegridMethod::Conservative)
        );
        assert_ne!(
            tgt_a.fingerprint(CGridRegridMethod::Conservative),
            tgt_b_v.fingerprint(CGridRegridMethod::Conservative)
        );
    }

    #[test]
    fn cgrid_to_cgrid_applies_target_mask() {
        let src = make_synthetic_orca(6, 10, NorthFold::FPivot);
        let tgt = make_synthetic_orca(5, 8, NorthFold::FPivot);
        let sv = src.as_view();
        let tv = tgt.as_view();
        let n_src = sv.ny * sv.nx;
        let u_in = vec![1.2_f64; n_src];
        let v_in = vec![-0.4_f64; n_src];

        let mut tm = vec![true; tv.ny * tv.nx];
        // Mask wet cells (1, 6) and (3, 5) away from the j=0 continent rim and j in 1..=2, i in 2..=3 island.
        tm[tv.nx + 6] = false;
        tm[3 * tv.nx + 5] = false;

        let target = CGridTarget::CGrid {
            grid: tv,
            weighting: StaggerWeighting::Area,
            dry_value: 0.0,
        };
        let (u_out, v_out) = regrid_cgrid_vector(
            &u_in,
            &v_in,
            1,
            &sv,
            &target,
            CGridRegridMethod::Conservative,
            MissingValueMode::MissingIfAll,
            StaggerWeighting::Flux,
            CoastlineMode::WetOnly,
            E3Slice::None,
            E3Slice::None,
            Some(&tm),
        )
        .expect("C->C with target_mask should succeed");

        // Faces wet on tgt but touching target_mask == false become NaN
        assert!(u_out[tv.nx + 5].is_nan());
        assert!(u_out[tv.nx + 6].is_nan());
        assert!(u_out[3 * tv.nx + 4].is_nan());
        assert!(u_out[3 * tv.nx + 5].is_nan());
        assert!(v_out[2 * tv.nx + 5].is_nan());
        assert!(v_out[3 * tv.nx + 5].is_nan());
        // Pre-existing dry southern rim / island faces keep dry_value (0.0)
        assert_eq!(u_out[0], 0.0);
        assert_eq!(u_out[tv.nx + 1], 0.0);
        // Unmasked wet faces remain finite
        assert!(u_out[tv.nx + 4].is_finite());
        assert!(v_out[tv.nx + 4].is_finite());
    }

    fn reference_quad_overlap_csr(src: &CellQuadGeom, tgt: &CellQuadGeom) -> CsrWeights {
        let n_src = src.centers.len();
        let n_tgt = tgt.centers.len();
        if n_src == 0 || n_tgt == 0 {
            return CsrWeights {
                n_tgt,
                n_src,
                row_ptr: vec![0_u64; n_tgt + 1],
                col_idx: Vec::new(),
                weights: Vec::new(),
            };
        }
        let tree = SphereKdTree::build_from_xyz(src.centers.clone()).unwrap();
        let max_src_r = src.bound_r.iter().copied().fold(0.0_f64, f64::max);
        let ctx = QuadOverlapContext {
            tree: &tree,
            src_quads: &src.quads,
            src_bound_r: &src.bound_r,
            max_src_r,
            tgt,
        };
        let mut scratch = KdScratch::new();
        let mut cand = Vec::with_capacity(32);
        let mut row_ptr = Vec::with_capacity(n_tgt + 1);
        row_ptr.push(0_u64);
        let mut col_idx = Vec::new();
        let mut weights = Vec::new();
        for t in 0..n_tgt {
            let mut entries = Vec::with_capacity(8);
            ctx.compute_row(t, &mut scratch, &mut cand, &mut entries);
            for (c, w) in entries {
                col_idx.push(c);
                weights.push(w);
            }
            row_ptr.push(col_idx.len() as u64);
        }
        CsrWeights {
            n_tgt,
            n_src,
            row_ptr,
            col_idx,
            weights,
        }
    }

    fn assert_csr_parity(actual: &CsrWeights, expected: &CsrWeights) {
        assert_eq!(actual.n_tgt, expected.n_tgt);
        assert_eq!(actual.n_src, expected.n_src);
        assert_eq!(actual.row_ptr, expected.row_ptr);
        assert_eq!(actual.col_idx, expected.col_idx);
        assert_eq!(actual.weights.len(), expected.weights.len());
        for (i, (&a, &b)) in actual
            .weights
            .iter()
            .zip(expected.weights.iter())
            .enumerate()
        {
            if a.is_nan() && b.is_nan() {
                continue;
            }
            let tol = 1.0e-12 + 1.0e-11 * b.abs();
            assert!(
                (a - b).abs() <= tol,
                "weight mismatch at index {i}: actual={a}, expected={b}, tol={tol}"
            );
            assert_eq!(a.to_bits(), b.to_bits(), "bit mismatch at index {i}");
        }
    }

    #[test]
    fn tiled_quad_overlap_csr_matches_row_reference() {
        let src = make_synthetic_orca(14, 24, NorthFold::FPivot);
        let sv = src.as_view();
        let src_geom = build_curvilinear_quad_geom(CurvilinearQuadSpec {
            t_lat_rad: sv.t_lat_rad,
            t_lon_rad: sv.t_lon_rad,
            f_lat_rad: Some((sv.f_lat_rad, sv.f_lon_rad)),
            u_lat_rad: Some((sv.u_lat_rad, sv.u_lon_rad)),
            v_lat_rad: Some((sv.v_lat_rad, sv.v_lon_rad)),
            ny: sv.ny,
            nx: sv.nx,
            periodic_x: sv.periodic_x,
            north_fold: sv.north_fold,
        })
        .unwrap();

        // 1. CGrid target (sequential path)
        let tgt_cgrid = make_synthetic_orca(10, 16, NorthFold::TPivot);
        let tv = tgt_cgrid.as_view();
        let tgt_cgrid_geom = build_curvilinear_quad_geom(CurvilinearQuadSpec {
            t_lat_rad: tv.t_lat_rad,
            t_lon_rad: tv.t_lon_rad,
            f_lat_rad: Some((tv.f_lat_rad, tv.f_lon_rad)),
            u_lat_rad: Some((tv.u_lat_rad, tv.u_lon_rad)),
            v_lat_rad: Some((tv.v_lat_rad, tv.v_lon_rad)),
            ny: tv.ny,
            nx: tv.nx,
            periodic_x: tv.periodic_x,
            north_fold: tv.north_fold,
        })
        .unwrap();
        let ref_cgrid = reference_quad_overlap_csr(&src_geom, &tgt_cgrid_geom);
        let tiled_cgrid = build_cgrid_target_csr(
            &sv,
            &CGridTarget::CGrid {
                grid: tv,
                weighting: StaggerWeighting::Area,
                dry_value: f64::NAN,
            },
            CGridRegridMethod::Conservative,
        )
        .unwrap();
        assert_csr_parity(&tiled_cgrid, &ref_cgrid);

        // 2. CurvilinearA target (including degenerate / zero-area target rows)
        let mut tgt_curv_geom = build_curvilinear_quad_geom(CurvilinearQuadSpec {
            t_lat_rad: tv.t_lat_rad,
            t_lon_rad: tv.t_lon_rad,
            f_lat_rad: None,
            u_lat_rad: None,
            v_lat_rad: None,
            ny: tv.ny,
            nx: tv.nx,
            periodic_x: tv.periodic_x,
            north_fold: tv.north_fold,
        })
        .unwrap();
        let ref_curv = reference_quad_overlap_csr(&src_geom, &tgt_curv_geom);
        let tiled_curv = build_cgrid_target_csr(
            &sv,
            &CGridTarget::CurvilinearA {
                lats_rad: tv.t_lat_rad,
                lons_rad: tv.t_lon_rad,
                ny: tv.ny,
                nx: tv.nx,
                periodic_x: tv.periodic_x,
                north_fold: tv.north_fold,
                rot_cos_sin: None,
            },
            CGridRegridMethod::Conservative,
        )
        .unwrap();
        assert_csr_parity(&tiled_curv, &ref_curv);

        // Degenerate / empty-row edge cases
        tgt_curv_geom.areas[0] = 0.0;
        tgt_curv_geom.areas[1] = f64::NAN;
        tgt_curv_geom.quads[2] = [tgt_curv_geom.centers[2]; 4];
        let ref_degen = reference_quad_overlap_csr(&src_geom, &tgt_curv_geom);
        let tiled_degen = build_quad_overlap_csr(src_geom.clone(), &tgt_curv_geom).unwrap();
        assert_csr_parity(&tiled_degen, &ref_degen);
        assert_eq!(tiled_degen.row_ptr[0], tiled_degen.row_ptr[1]);
        assert_eq!(tiled_degen.row_ptr[1], tiled_degen.row_ptr[2]);
        assert_eq!(tiled_degen.row_ptr[2], tiled_degen.row_ptr[3]);

        // 3. StructuredA target (large enough to exercise parallel tiled path >= PAR_WORK_THRESHOLD)
        let nlat = 100_usize;
        let nlon = 180_usize;
        let tgt_lats: Vec<f64> = (0..nlat)
            .map(|k| (-75.0 + 150.0 * (k as f64) / ((nlat - 1) as f64)).to_radians())
            .collect();
        let tgt_lons: Vec<f64> = (0..nlon)
            .map(|k| (360.0 * (k as f64) / (nlon as f64)).to_radians())
            .collect();
        let mut t_pts_lat = Vec::with_capacity(nlat * nlon);
        let mut t_pts_lon = Vec::with_capacity(nlat * nlon);
        for &la in &tgt_lats {
            for &lo in &tgt_lons {
                t_pts_lat.push(la);
                t_pts_lon.push(lo);
            }
        }
        let spec = ConservativeGrid::RegularLatLon {
            lats_rad: tgt_lats,
            lons_rad: tgt_lons,
            lat_bounds_rad: None,
            lon_bounds_rad: None,
        };
        let tgt_struct_geom = build_conservative_grid_quad_geom(&spec).unwrap();
        assert!(tgt_struct_geom.centers.len() >= fullpos_core::PAR_WORK_THRESHOLD);
        let ref_struct = reference_quad_overlap_csr(&src_geom, &tgt_struct_geom);
        let tiled_struct = build_cgrid_target_csr(
            &sv,
            &CGridTarget::StructuredA {
                spec,
                lats_rad: &t_pts_lat,
                lons_rad: &t_pts_lon,
            },
            CGridRegridMethod::Conservative,
        )
        .unwrap();
        assert_csr_parity(&tiled_struct, &ref_struct);

        // 4. Empty source / target early returns
        let empty = CellQuadGeom {
            centers: Vec::new(),
            quads: Vec::new(),
            bound_r: Vec::new(),
            areas: Vec::new(),
        };
        let empty_src = build_quad_overlap_csr(empty.clone(), &tgt_cgrid_geom).unwrap();
        assert_eq!(
            empty_src.row_ptr,
            vec![0_u64; tgt_cgrid_geom.centers.len() + 1]
        );
        assert!(empty_src.col_idx.is_empty());
        assert!(empty_src.weights.is_empty());
        let empty_tgt = build_quad_overlap_csr(src_geom, &empty).unwrap();
        assert_eq!(empty_tgt.row_ptr, vec![0_u64]);
        assert!(empty_tgt.col_idx.is_empty());
        assert!(empty_tgt.weights.is_empty());
    }

    #[test]
    fn e3slice_f32_matches_f64_bit_for_bit_across_cgrid_operators() {
        let src = make_synthetic_orca(6, 10, NorthFold::FPivot);
        let tgt = make_synthetic_orca(5, 8, NorthFold::FPivot);
        let sv = src.as_view();
        let tv = tgt.as_view();
        let npts = sv.ny * sv.nx;
        // n_outer = 6 exceeds CGRID_STRIP_FRAMES (4) to exercise multi-strip VolumeF32 slicing.
        let n_outer = 6_usize;
        let total = n_outer * npts;

        let u_f32: Vec<f32> = (0..total)
            .map(|k| (((k * 37) % 101) as f32 - 50.0) * 0.03)
            .collect();
        let v_f32: Vec<f32> = (0..total)
            .map(|k| (((k * 53) % 97) as f32 - 48.0) * 0.025)
            .collect();
        let u_f64: Vec<f64> = u_f32.iter().map(|&x| f64::from(x)).collect();
        let v_f64: Vec<f64> = v_f32.iter().map(|&x| f64::from(x)).collect();

        let e3u_2d_f32: Vec<f32> = (0..npts)
            .map(|k| 10.0 + ((k * 13) % 29) as f32 * 0.37)
            .collect();
        let e3v_2d_f32: Vec<f32> = (0..npts)
            .map(|k| 11.0 + ((k * 17) % 31) as f32 * 0.41)
            .collect();
        let e3t_2d_f32: Vec<f32> = (0..npts)
            .map(|k| 12.0 + ((k * 19) % 23) as f32 * 0.29)
            .collect();
        let e3u_2d_f64: Vec<f64> = e3u_2d_f32.iter().map(|&x| f64::from(x)).collect();
        let e3v_2d_f64: Vec<f64> = e3v_2d_f32.iter().map(|&x| f64::from(x)).collect();
        let e3t_2d_f64: Vec<f64> = e3t_2d_f32.iter().map(|&x| f64::from(x)).collect();

        let e3u_3d_f32: Vec<f32> = (0..total)
            .map(|k| 8.0 + ((k * 23) % 41) as f32 * 0.33)
            .collect();
        let e3v_3d_f32: Vec<f32> = (0..total)
            .map(|k| 9.0 + ((k * 29) % 43) as f32 * 0.31)
            .collect();
        let e3t_3d_f32: Vec<f32> = (0..total)
            .map(|k| 10.0 + ((k * 31) % 37) as f32 * 0.27)
            .collect();
        let e3u_3d_f64: Vec<f64> = e3u_3d_f32.iter().map(|&x| f64::from(x)).collect();
        let e3v_3d_f64: Vec<f64> = e3v_3d_f32.iter().map(|&x| f64::from(x)).collect();
        let e3t_3d_f64: Vec<f64> = e3t_3d_f32.iter().map(|&x| f64::from(x)).collect();

        // 1. cgrid_divergence: SurfaceF32 vs Surface, VolumeF32 vs Volume (f32 and f64 velocities)
        let div_surf_f32 = cgrid_divergence(
            &u_f32,
            &v_f32,
            n_outer,
            &sv,
            E3Slice::SurfaceF32(&e3u_2d_f32),
            E3Slice::SurfaceF32(&e3v_2d_f32),
            E3Slice::SurfaceF32(&e3t_2d_f32),
        )
        .expect("SurfaceF32 divergence");
        let div_surf_f64 = cgrid_divergence(
            &u_f32,
            &v_f32,
            n_outer,
            &sv,
            E3Slice::Surface(&e3u_2d_f64),
            E3Slice::Surface(&e3v_2d_f64),
            E3Slice::Surface(&e3t_2d_f64),
        )
        .expect("Surface f64 divergence");
        assert_eq!(div_surf_f32.len(), div_surf_f64.len());
        for (&a, &b) in div_surf_f32.iter().zip(div_surf_f64.iter()) {
            assert_eq!(a.to_bits(), b.to_bits());
        }

        let div_vol_f32 = cgrid_divergence(
            &u_f64,
            &v_f64,
            n_outer,
            &sv,
            E3Slice::VolumeF32(&e3u_3d_f32),
            E3Slice::VolumeF32(&e3v_3d_f32),
            E3Slice::VolumeF32(&e3t_3d_f32),
        )
        .expect("VolumeF32 divergence");
        let div_vol_f64 = cgrid_divergence(
            &u_f64,
            &v_f64,
            n_outer,
            &sv,
            E3Slice::Volume(&e3u_3d_f64),
            E3Slice::Volume(&e3v_3d_f64),
            E3Slice::Volume(&e3t_3d_f64),
        )
        .expect("Volume f64 divergence");
        for (&a, &b) in div_vol_f32.iter().zip(div_vol_f64.iter()) {
            assert_eq!(a.to_bits(), b.to_bits());
        }

        // 2. cgrid_to_agrid: SurfaceF32 and VolumeF32
        let (ua_s_f32, va_s_f32) = cgrid_to_agrid(
            &u_f32,
            &v_f32,
            n_outer,
            &sv,
            StaggerWeighting::Flux,
            CoastlineMode::WetOnly,
            true,
            E3Slice::SurfaceF32(&e3u_2d_f32),
            E3Slice::SurfaceF32(&e3v_2d_f32),
        )
        .expect("SurfaceF32 cgrid_to_agrid");
        let (ua_s_f64, va_s_f64) = cgrid_to_agrid(
            &u_f32,
            &v_f32,
            n_outer,
            &sv,
            StaggerWeighting::Flux,
            CoastlineMode::WetOnly,
            true,
            E3Slice::Surface(&e3u_2d_f64),
            E3Slice::Surface(&e3v_2d_f64),
        )
        .expect("Surface f64 cgrid_to_agrid");
        for (&a, &b) in ua_s_f32.iter().zip(ua_s_f64.iter()) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
        for (&a, &b) in va_s_f32.iter().zip(va_s_f64.iter()) {
            assert_eq!(a.to_bits(), b.to_bits());
        }

        let (ua_v_f32, va_v_f32) = cgrid_to_agrid(
            &u_f64,
            &v_f64,
            n_outer,
            &sv,
            StaggerWeighting::Flux,
            CoastlineMode::ZeroFlux,
            false,
            E3Slice::VolumeF32(&e3u_3d_f32),
            E3Slice::VolumeF32(&e3v_3d_f32),
        )
        .expect("VolumeF32 cgrid_to_agrid");
        let (ua_v_f64, va_v_f64) = cgrid_to_agrid(
            &u_f64,
            &v_f64,
            n_outer,
            &sv,
            StaggerWeighting::Flux,
            CoastlineMode::ZeroFlux,
            false,
            E3Slice::Volume(&e3u_3d_f64),
            E3Slice::Volume(&e3v_3d_f64),
        )
        .expect("Volume f64 cgrid_to_agrid");
        for (&a, &b) in ua_v_f32.iter().zip(ua_v_f64.iter()) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
        for (&a, &b) in va_v_f32.iter().zip(va_v_f64.iter()) {
            assert_eq!(a.to_bits(), b.to_bits());
        }

        // 3. regrid_cgrid_vector: multi-strip SurfaceF32 and VolumeF32
        let target = CGridTarget::CGrid {
            grid: tv,
            weighting: StaggerWeighting::Area,
            dry_value: 0.0,
        };
        let (ru_s_f32, rv_s_f32) = regrid_cgrid_vector(
            &u_f32,
            &v_f32,
            n_outer,
            &sv,
            &target,
            CGridRegridMethod::Conservative,
            MissingValueMode::MissingIfAll,
            StaggerWeighting::Flux,
            CoastlineMode::WetOnly,
            E3Slice::SurfaceF32(&e3u_2d_f32),
            E3Slice::SurfaceF32(&e3v_2d_f32),
            None,
        )
        .expect("SurfaceF32 regrid_cgrid_vector");
        let (ru_s_f64, rv_s_f64) = regrid_cgrid_vector(
            &u_f32,
            &v_f32,
            n_outer,
            &sv,
            &target,
            CGridRegridMethod::Conservative,
            MissingValueMode::MissingIfAll,
            StaggerWeighting::Flux,
            CoastlineMode::WetOnly,
            E3Slice::Surface(&e3u_2d_f64),
            E3Slice::Surface(&e3v_2d_f64),
            None,
        )
        .expect("Surface f64 regrid_cgrid_vector");
        for (&a, &b) in ru_s_f32.iter().zip(ru_s_f64.iter()) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
        for (&a, &b) in rv_s_f32.iter().zip(rv_s_f64.iter()) {
            assert_eq!(a.to_bits(), b.to_bits());
        }

        let (ru_v_f32, rv_v_f32) = regrid_cgrid_vector(
            &u_f64,
            &v_f64,
            n_outer,
            &sv,
            &target,
            CGridRegridMethod::Conservative,
            MissingValueMode::MissingIfAll,
            StaggerWeighting::Flux,
            CoastlineMode::WetOnly,
            E3Slice::VolumeF32(&e3u_3d_f32),
            E3Slice::VolumeF32(&e3v_3d_f32),
            None,
        )
        .expect("VolumeF32 regrid_cgrid_vector");
        let (ru_v_f64, rv_v_f64) = regrid_cgrid_vector(
            &u_f64,
            &v_f64,
            n_outer,
            &sv,
            &target,
            CGridRegridMethod::Conservative,
            MissingValueMode::MissingIfAll,
            StaggerWeighting::Flux,
            CoastlineMode::WetOnly,
            E3Slice::Volume(&e3u_3d_f64),
            E3Slice::Volume(&e3v_3d_f64),
            None,
        )
        .expect("Volume f64 regrid_cgrid_vector");
        for (&a, &b) in ru_v_f32.iter().zip(ru_v_f64.iter()) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
        for (&a, &b) in rv_v_f32.iter().zip(rv_v_f64.iter()) {
            assert_eq!(a.to_bits(), b.to_bits());
        }

        // 4. VolumeF32 of length npts promotes to SurfaceF32, and bad lengths error.
        let promoted = E3Slice::VolumeF32(&e3u_2d_f32)
            .validate(n_outer, npts, "e3u")
            .expect("VolumeF32 with npts length should promote to SurfaceF32");
        assert!(matches!(promoted, E3Slice::SurfaceF32(_)));
        assert!(E3Slice::SurfaceF32(&e3u_2d_f32[..npts - 1])
            .validate(n_outer, npts, "e3u")
            .is_err());
        assert!(E3Slice::VolumeF32(&e3u_3d_f32[..total - 1])
            .validate(n_outer, npts, "e3u")
            .is_err());
    }

    #[test]
    fn regrid_cgrid_vector_strip_reuse_parity_across_targets_folds_and_depths() {
        use crate::vector::apply_weights_csr_vector;

        let assert_f64_parity = |label: &str, got: &[f64], expected: &[f64]| {
            assert_eq!(got.len(), expected.len(), "{label}: length mismatch");
            for (idx, (&a, &b)) in got.iter().zip(expected.iter()).enumerate() {
                if a.is_nan() || b.is_nan() {
                    assert!(
                        a.is_nan() && b.is_nan(),
                        "{label}[{idx}]: NaN mismatch got={a}, expected={b}"
                    );
                } else {
                    assert_eq!(
                        a.to_bits(),
                        b.to_bits(),
                        "{label}[{idx}]: bit mismatch got={a}, expected={b}"
                    );
                }
            }
        };

        // Cover all NorthFold modes and n_outer values including 0, 1, 4, 5, and 75
        for fold in [NorthFold::None, NorthFold::TPivot, NorthFold::FPivot] {
            let src = make_synthetic_orca(6, 10, fold);
            let tgt_c = make_synthetic_orca(5, 8, fold);
            let sv = src.as_view();
            let tv = tgt_c.as_view();
            let n_src = sv.ny * sv.nx;
            let n_tgt_c = tv.ny * tv.nx;

            // Regular A-grid target (StructuredA)
            let reg_nlat = 5_usize;
            let reg_nlon = 8_usize;
            let reg_lats_1d: Vec<f64> = (0..reg_nlat)
                .map(|j| (-50.0 + 25.0 * j as f64).to_radians())
                .collect();
            let reg_lons_1d: Vec<f64> = (0..reg_nlon)
                .map(|i| (360.0 * (i as f64 + 0.5) / reg_nlon as f64).to_radians())
                .collect();
            let mut reg_lats = Vec::with_capacity(reg_nlat * reg_nlon);
            let mut reg_lons = Vec::with_capacity(reg_nlat * reg_nlon);
            for &la in &reg_lats_1d {
                for &lo in &reg_lons_1d {
                    reg_lats.push(la);
                    reg_lons.push(lo);
                }
            }
            let target_reg_a = CGridTarget::StructuredA {
                spec: ConservativeGrid::RegularLatLon {
                    lats_rad: reg_lats_1d.clone(),
                    lons_rad: reg_lons_1d.clone(),
                    lat_bounds_rad: None,
                    lon_bounds_rad: None,
                },
                lats_rad: &reg_lats,
                lons_rad: &reg_lons,
            };

            // Curvilinear A-grid target with explicit rotation cosines/sines
            let rot_ca: Vec<f64> = (0..n_tgt_c).map(|k| (0.07 * k as f64).cos()).collect();
            let rot_sa: Vec<f64> = (0..n_tgt_c).map(|k| (0.07 * k as f64).sin()).collect();
            let target_curv_a = CGridTarget::CurvilinearA {
                lats_rad: tv.t_lat_rad,
                lons_rad: tv.t_lon_rad,
                ny: tv.ny,
                nx: tv.nx,
                periodic_x: tv.periodic_x,
                north_fold: tv.north_fold,
                rot_cos_sin: Some((&rot_ca, &rot_sa)),
            };

            let tgt_mask_c: Vec<bool> = (0..n_tgt_c).map(|k| k % 7 != 0).collect();
            let tgt_mask_reg: Vec<bool> = (0..reg_nlat * reg_nlon).map(|k| k % 6 != 0).collect();

            let n_outer_cases: &[usize] = if fold == NorthFold::FPivot {
                &[0, 1, 4, 5, 75]
            } else {
                &[1, 5]
            };

            for &n_outer in n_outer_cases {
                let total_src = n_outer * n_src;
                let u_f64: Vec<f64> = (0..total_src)
                    .map(|k| (((k * 31) % 89) as f64 - 44.0) * 0.04)
                    .collect();
                let v_f64: Vec<f64> = (0..total_src)
                    .map(|k| (((k * 43) % 83) as f64 - 41.0) * 0.03)
                    .collect();
                let u_f32: Vec<f32> = u_f64.iter().map(|&x| x as f32).collect();
                let v_f32: Vec<f32> = v_f64.iter().map(|&x| x as f32).collect();

                // 1. C -> C (both dry_value = NaN and dry_value = 0.0 with tgt_mask_a)
                for (dry_value, mask_opt) in [(f64::NAN, None), (0.0, Some(tgt_mask_c.as_slice()))]
                {
                    let target_c = CGridTarget::CGrid {
                        grid: tv,
                        weighting: StaggerWeighting::Area,
                        dry_value,
                    };
                    let (u_cc, v_cc) = regrid_cgrid_vector(
                        &u_f64,
                        &v_f64,
                        n_outer,
                        &sv,
                        &target_c,
                        CGridRegridMethod::Conservative,
                        MissingValueMode::MissingIfAll,
                        StaggerWeighting::Area,
                        CoastlineMode::WetOnly,
                        E3Slice::None,
                        E3Slice::None,
                        mask_opt,
                    )
                    .expect("C->C f64");

                    let (u_cc_f32, v_cc_f32) = regrid_cgrid_vector(
                        &u_f32,
                        &v_f32,
                        n_outer,
                        &sv,
                        &target_c,
                        CGridRegridMethod::Conservative,
                        MissingValueMode::MissingIfAll,
                        StaggerWeighting::Area,
                        CoastlineMode::WetOnly,
                        E3Slice::None,
                        E3Slice::None,
                        mask_opt,
                    )
                    .expect("C->C f32");
                    assert_eq!(u_cc_f32.len(), n_outer * n_tgt_c);
                    assert_eq!(v_cc_f32.len(), n_outer * n_tgt_c);

                    if n_outer == 0 {
                        assert!(u_cc.is_empty() && v_cc.is_empty());
                        continue;
                    }

                    // Reference pipeline for unmasked C->C parity
                    if mask_opt.is_none() {
                        let csr =
                            get_or_build_cgrid_csr(&sv, &target_c, CGridRegridMethod::Conservative)
                                .unwrap();
                        let (ua_geo, va_geo) = cgrid_to_agrid(
                            &u_f64,
                            &v_f64,
                            n_outer,
                            &sv,
                            StaggerWeighting::Area,
                            CoastlineMode::WetOnly,
                            true,
                            E3Slice::None,
                            E3Slice::None,
                        )
                        .unwrap();
                        let (ut_ref, vt_ref) = apply_weights_csr_vector(
                            &csr.row_ptr,
                            &csr.col_idx,
                            &csr.weights,
                            n_src,
                            sv.t_lat_rad,
                            sv.t_lon_rad,
                            tv.t_lat_rad,
                            tv.t_lon_rad,
                            &ua_geo,
                            &va_geo,
                            n_outer,
                            Some(sv.tmask),
                            MissingValueMode::MissingIfAll,
                            None,
                            None,
                        )
                        .unwrap();
                        let (uc_ref, vc_ref) = agrid_to_cgrid(
                            &ut_ref,
                            &vt_ref,
                            n_outer,
                            &tv,
                            true,
                            StaggerWeighting::Area,
                            dry_value,
                        )
                        .unwrap();
                        assert_f64_parity("C->C u", &u_cc, &uc_ref);
                        assert_f64_parity("C->C v", &v_cc, &vc_ref);
                    }
                }

                // 2. C -> A regular (with tgt_mask_a)
                let (u_reg, v_reg) = regrid_cgrid_vector(
                    &u_f64,
                    &v_f64,
                    n_outer,
                    &sv,
                    &target_reg_a,
                    CGridRegridMethod::Conservative,
                    MissingValueMode::MissingIfAll,
                    StaggerWeighting::Area,
                    CoastlineMode::WetOnly,
                    E3Slice::None,
                    E3Slice::None,
                    Some(&tgt_mask_reg),
                )
                .expect("C->A regular f64");
                let (u_reg_f32, v_reg_f32) = regrid_cgrid_vector(
                    &u_f32,
                    &v_f32,
                    n_outer,
                    &sv,
                    &target_reg_a,
                    CGridRegridMethod::Conservative,
                    MissingValueMode::MissingIfAll,
                    StaggerWeighting::Area,
                    CoastlineMode::WetOnly,
                    E3Slice::None,
                    E3Slice::None,
                    Some(&tgt_mask_reg),
                )
                .expect("C->A regular f32");
                assert_eq!(u_reg_f32.len(), n_outer * reg_nlat * reg_nlon);
                assert_eq!(v_reg_f32.len(), n_outer * reg_nlat * reg_nlon);

                if n_outer > 0 {
                    let csr =
                        get_or_build_cgrid_csr(&sv, &target_reg_a, CGridRegridMethod::Conservative)
                            .unwrap();
                    let (ua_geo, va_geo) = cgrid_to_agrid(
                        &u_f64,
                        &v_f64,
                        n_outer,
                        &sv,
                        StaggerWeighting::Area,
                        CoastlineMode::WetOnly,
                        true,
                        E3Slice::None,
                        E3Slice::None,
                    )
                    .unwrap();
                    let (mut ut_ref, mut vt_ref) = apply_weights_csr_vector(
                        &csr.row_ptr,
                        &csr.col_idx,
                        &csr.weights,
                        n_src,
                        sv.t_lat_rad,
                        sv.t_lon_rad,
                        &reg_lats,
                        &reg_lons,
                        &ua_geo,
                        &va_geo,
                        n_outer,
                        Some(sv.tmask),
                        MissingValueMode::MissingIfAll,
                        None,
                        None,
                    )
                    .unwrap();
                    let n_reg = reg_nlat * reg_nlon;
                    for f in 0..n_outer {
                        for idx in 0..n_reg {
                            if !tgt_mask_reg[idx] {
                                ut_ref[f * n_reg + idx] = f64::NAN;
                                vt_ref[f * n_reg + idx] = f64::NAN;
                            }
                        }
                    }
                    assert_f64_parity("C->A regular u", &u_reg, &ut_ref);
                    assert_f64_parity("C->A regular v", &v_reg, &vt_ref);
                }

                // 3. C -> A curvilinear with rotation
                let (u_curv, v_curv) = regrid_cgrid_vector(
                    &u_f64,
                    &v_f64,
                    n_outer,
                    &sv,
                    &target_curv_a,
                    CGridRegridMethod::Conservative,
                    MissingValueMode::MissingIfAll,
                    StaggerWeighting::Area,
                    CoastlineMode::WetOnly,
                    E3Slice::None,
                    E3Slice::None,
                    None,
                )
                .expect("C->A curvilinear rot f64");
                let (u_curv_f32, v_curv_f32) = regrid_cgrid_vector(
                    &u_f32,
                    &v_f32,
                    n_outer,
                    &sv,
                    &target_curv_a,
                    CGridRegridMethod::Conservative,
                    MissingValueMode::MissingIfAll,
                    StaggerWeighting::Area,
                    CoastlineMode::WetOnly,
                    E3Slice::None,
                    E3Slice::None,
                    None,
                )
                .expect("C->A curvilinear rot f32");
                assert_eq!(u_curv_f32.len(), n_outer * n_tgt_c);
                assert_eq!(v_curv_f32.len(), n_outer * n_tgt_c);

                if n_outer > 0 {
                    let csr = get_or_build_cgrid_csr(
                        &sv,
                        &target_curv_a,
                        CGridRegridMethod::Conservative,
                    )
                    .unwrap();
                    let (ua_geo, va_geo) = cgrid_to_agrid(
                        &u_f64,
                        &v_f64,
                        n_outer,
                        &sv,
                        StaggerWeighting::Area,
                        CoastlineMode::WetOnly,
                        true,
                        E3Slice::None,
                        E3Slice::None,
                    )
                    .unwrap();
                    let (ut_ref, vt_ref) = apply_weights_csr_vector(
                        &csr.row_ptr,
                        &csr.col_idx,
                        &csr.weights,
                        n_src,
                        sv.t_lat_rad,
                        sv.t_lon_rad,
                        tv.t_lat_rad,
                        tv.t_lon_rad,
                        &ua_geo,
                        &va_geo,
                        n_outer,
                        Some(sv.tmask),
                        MissingValueMode::MissingIfAll,
                        None,
                        Some((&rot_ca, &rot_sa)),
                    )
                    .unwrap();
                    assert_f64_parity("C->A curv rot u", &u_curv, &ut_ref);
                    assert_f64_parity("C->A curv rot v", &v_curv, &vt_ref);
                }
            }
        }
    }
}
