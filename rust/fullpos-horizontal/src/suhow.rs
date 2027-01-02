//! OpenIFS `SUHOW1` / `SUHOW2` / `SUHOX1` stencil geometry and interpolation weight setup.
//!
//! Reference upstream routines:
//! - `extern/fullpos/upstream/arpifs/interpol/suhow1.F90`
//! - `extern/fullpos/upstream/arpifs/interpol/suhow2.F90`
//! - `extern/fullpos/upstream/arpifs/interpol/suhox1.F90`
//! - `extern/fullpos/upstream/arpifs/interpol/slextpol.F90`
//! - `legacy/src/_fpint_wrappers.F90`

use core::f64::consts::{FRAC_PI_2, PI};

use fullpos_core::streaming::par_chunks_mut_2;
use fullpos_core::{runtime_config, FullposError, GaussianGridSpec, Result};

use crate::plan::should_parallelize;
use crate::weights::is_stable_renorm_wsum;

/// Two times pi (`ZDEPI = 2.0_JPRB * PI` in OpenIFS `SUHOW1`/`SUHOX1`).
const TWO_PI: f64 = 2.0 * PI;

/// Validated row-packed horizontal source grid descriptor (`nloen` per latitude ring).
///
/// Unlike [`GaussianGridSpec`], accepts both even-row Gaussian grids (`F*`, `O*`, `N*`)
/// and odd-row regular latitude-longitude grids (e.g., 721-row 0.25-degree ERA5 grids).
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct SourceRowGrid {
    /// Total number of latitude rings (`nlat >= 1`).
    pub nlat: usize,
    /// Number of longitude points on each latitude ring (`NLOEN`, north to south).
    pub nloen: Vec<usize>,
    /// Starting flat index of each latitude ring in a packed global grid buffer (`len == nlat`).
    pub row_offsets: Vec<usize>,
    /// Total number of source grid points (`sum(nloen)`).
    pub npoints: usize,
    /// `true` when every latitude ring has the same longitude count.
    pub is_regular: bool,
    /// `true` when longitude counts vary with latitude (`!is_regular`).
    pub is_reduced: bool,
}

impl SourceRowGrid {
    /// Construct and validate a [`SourceRowGrid`] from per-latitude longitude counts.
    pub fn from_nloen(nloen: Vec<usize>) -> Result<Self> {
        let nlat = nloen.len();
        if nlat == 0 {
            return Err(FullposError::InvalidGrid(
                "nloen must contain at least one latitude ring".to_string(),
            ));
        }
        let mut row_offsets = Vec::with_capacity(nlat);
        let mut offset: usize = 0;
        let first = nloen[0];
        let mut is_regular = true;
        for (j, &count) in nloen.iter().enumerate() {
            if count == 0 {
                return Err(FullposError::InvalidGrid(format!(
                    "nloen[{j}] must be positive, got 0"
                )));
            }
            if count != first {
                is_regular = false;
            }
            row_offsets.push(offset);
            offset = offset.checked_add(count).ok_or_else(|| {
                FullposError::InvalidGrid("total grid point count overflows usize".to_string())
            })?;
        }
        Ok(Self {
            nlat,
            nloen,
            row_offsets,
            npoints: offset,
            is_regular,
            is_reduced: !is_regular,
        })
    }

    /// Construct from signed `i32` row lengths (e.g. NumPy `int32` `nloen` / `pl`).
    pub fn from_nloen_i32(nloen: &[i32]) -> Result<Self> {
        let mut out = Vec::with_capacity(nloen.len());
        for (j, &v) in nloen.iter().enumerate() {
            if v <= 0 {
                return Err(FullposError::InvalidGrid(format!(
                    "nloen[{j}] must be positive, got {v}"
                )));
            }
            out.push(v as usize);
        }
        Self::from_nloen(out)
    }

    /// Validate that a flat horizontal field buffer matches `self.npoints`.
    pub fn validate_field_len(&self, len: usize) -> Result<()> {
        if len != self.npoints {
            return Err(FullposError::dim_mismatch(
                format!("{} grid points", self.npoints),
                format!("{len} grid points"),
            ));
        }
        Ok(())
    }

    /// Return the maximum longitude count `nloen` across all latitude rings.
    #[inline]
    pub fn max_nloen(&self) -> usize {
        self.nloen.iter().copied().max().unwrap_or(0)
    }
}

impl From<GaussianGridSpec> for SourceRowGrid {
    fn from(spec: GaussianGridSpec) -> Self {
        Self {
            nlat: spec.nlat,
            nloen: spec.nloen,
            row_offsets: spec.row_offsets,
            npoints: spec.npoints,
            is_regular: spec.is_regular,
            is_reduced: spec.is_reduced,
        }
    }
}

impl From<&GaussianGridSpec> for SourceRowGrid {
    fn from(spec: &GaussianGridSpec) -> Self {
        Self {
            nlat: spec.nlat,
            nloen: spec.nloen.clone(),
            row_offsets: spec.row_offsets.clone(),
            npoints: spec.npoints,
            is_regular: spec.is_regular,
            is_reduced: spec.is_reduced,
        }
    }
}

/// Interpolation method corresponding to OpenIFS FULLPOS horizontal kernels.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum InterpolationMethod {
    /// 4-point bilinear interpolation (`KBINL = 4`, OpenIFS `FPINT4`).
    Bilinear,
    /// 12-point bi-quadratic interpolation (`KBINL = 12`, OpenIFS `FPINT12`).
    Quadratic12,
    /// 16-point (4x4) bicubic Lagrange with OpenIFS `LAQMLIMITER` quasi-monotonic limiter.
    CubicQm,
    /// 2D tensor-product OpenIFS `LAITRI_WENO` (3 overlapping cubic stencils + `KQM=2` bound).
    Weno,
    /// Nearest-neighbour halo interpolation (OpenIFS `FPNEAR`).
    Nearest,
    /// Halo average interpolation (OpenIFS `FPAVG`).
    Average,
}

impl InterpolationMethod {
    /// Parse a regular/high-order interpolation method string (`"bilinear"`, `"fpint4"`,
    /// `"quadratic12"`, `"fpint12"`, `"cubic_qm"`, `"bicubic_qm"`, `"weno"`, `"laitri_weno"`).
    pub fn parse_regular(method: &str) -> Result<Self> {
        let lower = method.trim().to_ascii_lowercase().replace('-', "_");
        match lower.as_str() {
            "bilinear" | "fpint4" => Ok(Self::Bilinear),
            "quadratic12" | "fpint12" => Ok(Self::Quadratic12),
            "cubic_qm" | "bicubic_qm" | "laqmlimiter" | "cubic" | "bicubic" => Ok(Self::CubicQm),
            "weno" | "laitri_weno" | "cubic_weno" => Ok(Self::Weno),
            _ => Err(FullposError::InvalidArgument(format!(
                "method must be 'bilinear'/'fpint4', 'quadratic12'/'fpint12', 'cubic_qm', or 'weno', got '{method}'"
            ))),
        }
    }

    /// Parse a halo interpolation method string (`"nearest"`, `"fpnear"`, `"average"`, `"fpavg"`).
    pub fn parse_halo(method: &str) -> Result<Self> {
        let lower = method.trim().to_ascii_lowercase().replace('-', "_");
        match lower.as_str() {
            "nearest" | "fpnear" => Ok(Self::Nearest),
            "average" | "fpavg" => Ok(Self::Average),
            _ => Err(FullposError::InvalidArgument(format!(
                "method must be 'nearest'/'fpnear' or 'average'/'fpavg', got '{method}'"
            ))),
        }
    }

    /// Parse any supported horizontal interpolation method string
    /// (`"bilinear"`, `"fpint4"`, `"fpint4x"`, `"quadratic12"`, `"fpint12"`,
    /// `"cubic_qm"`, `"weno"`, `"nearest"`, `"fpnear"`, `"average"`, `"fpavg"`).
    pub fn parse_any(method: &str) -> Result<Self> {
        let lower = method.trim().to_ascii_lowercase().replace('-', "_");
        match lower.as_str() {
            "bilinear" | "fpint4" | "fpint4x" | "linear" => Ok(Self::Bilinear),
            "quadratic12" | "fpint12" | "quadratic" => Ok(Self::Quadratic12),
            "cubic_qm" | "bicubic_qm" | "laqmlimiter" | "cubic" | "bicubic" => Ok(Self::CubicQm),
            "weno" | "laitri_weno" | "cubic_weno" => Ok(Self::Weno),
            "nearest" | "fpnear" => Ok(Self::Nearest),
            "average" | "fpavg" | "avg" => Ok(Self::Average),
            _ => Err(FullposError::InvalidArgument(format!(
                "method must be 'bilinear', 'quadratic12', 'cubic_qm', 'weno', 'nearest', or 'average', got '{method}'"
            ))),
        }
    }
}

/// Polar row treatment policy for regular horizontal interpolation (`SLEXTPOL` opt-in).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum PolarMode {
    /// Backward-compatible polar guard rows (`~safe` rows fall back to nearest halo/row).
    #[default]
    Legacy,
    /// Authentic OpenIFS `SLEXTPOL` across-pole virtual mirror rows (+pi longitude shift)
    /// for seamless smooth interpolation across North and South Poles.
    Slextpol,
}

impl PolarMode {
    /// Parse a polar mode string (`"legacy"` or `"slextpol"`).
    pub fn parse(mode: &str) -> Result<Self> {
        let lower = mode.trim().to_ascii_lowercase().replace('-', "_");
        match lower.as_str() {
            "legacy" | "guard" | "default" => Ok(Self::Legacy),
            "slextpol" | "across_pole" | "polar" => Ok(Self::Slextpol),
            _ => Err(FullposError::InvalidArgument(format!(
                "polar_mode must be 'legacy' or 'slextpol', got '{mode}'"
            ))),
        }
    }
}

/// Monotonicity clamping policy for 12-point `FPINT12` interpolation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum MonotonicMode {
    /// Unconstrained interpolation (`LDMONO = .FALSE.`).
    #[default]
    Off,
    /// Clamp `FPINT12` output to the local 4-point enclosing stencil min/max (`LDMONO = .TRUE.`).
    Clamp4Point,
}

impl From<bool> for MonotonicMode {
    #[inline]
    fn from(monotonic: bool) -> Self {
        if monotonic {
            Self::Clamp4Point
        } else {
            Self::Off
        }
    }
}

/// Precomputed stencil addresses and weights produced by OpenIFS `SUHOW1` + `SUHOW2`.
#[derive(Debug, Clone)]
pub struct Suhow1Weights {
    /// Number of target points (`KPROMA`).
    pub n_targets: usize,
    /// Number of points in stencil (`4` for `FPINT4`, `12` for `FPINT12`).
    pub kbinl: usize,
    /// Direct 0-based flat source stencil indices (`n_targets * kbinl`, row-major per target).
    pub kl0: Vec<usize>,
    /// Primary interpolation weights (`PWXX`, `n_targets * kbinl`, row-major per target).
    pub weights: Vec<f64>,
    /// Mask/box classification per target point (`KBOX`).
    pub kbox: Vec<i32>,
}

/// Mask-adjusted interpolation weights produced by OpenIFS `SUHOW2` / mask renormalization.
#[derive(Debug, Clone)]
pub struct Suhow2Weights {
    /// Number of target points.
    pub n_targets: usize,
    /// Number of points in stencil (`4` or `12`).
    pub kbinl: usize,
    /// Adjusted weights after source validity mask renormalization (`n_targets * kbinl`).
    pub masked_weights: Vec<f64>,
}

/// Raw OpenIFS `SUHOW1` intermediate outputs (verbatim Fortran semantics).
#[derive(Debug, Clone)]
pub struct Suhow1Raw {
    /// Number of target points.
    pub n_targets: usize,
    /// 1-based latitude index of point 1 (`KLA`).
    pub kla: Vec<isize>,
    /// 0-based longitude index of point 13 on row `KLA - 1` (`KLONN`).
    pub klonn: Vec<isize>,
    /// 0-based longitude index of point 7 on row `KLA` (`KLON`).
    pub klon: Vec<isize>,
    /// 0-based longitude index of point 9 on row `KLA + 1` (`KLOS`).
    pub klos: Vec<isize>,
    /// 0-based longitude index of point 15 on row `KLA + 2` (`KLOSS`).
    pub kloss: Vec<isize>,
    /// Meridian linear weights `PDLAT(4, j)` per target point.
    pub pdlat: Vec<[f64; 4]>,
    /// Zonal linear weights `PDLO(0:3, 4, j)` flattened as `[[f64; 4]; 4]` (`[row][ml_idx]`).
    pub pdlo: Vec<[[f64; 4]; 4]>,
}

/// Raw OpenIFS `SUHOW2` outputs (`PWXX` and optional multi-linear `PWXY`).
#[derive(Debug, Clone)]
pub struct Suhow2Raw {
    /// Number of target points.
    pub n_targets: usize,
    /// Stencil size (`4` or `12`).
    pub kbinl: usize,
    /// Primary weights `PWXX` (length `n_targets * kbinl`, target-major `[j * kbinl + k]`).
    pub pwxx: Vec<f64>,
    /// Multi-linear weights `PWXY(5:16)` (length `n_targets * 12`, zeroed when `ldml == false`).
    pub pwxy: Vec<f64>,
}

/// Precomputed halo address table produced by OpenIFS `SUHOX1` + `FPSCAX`.
#[derive(Debug, Clone)]
pub struct Suhox1Halo {
    /// Number of target points.
    pub n_targets: usize,
    /// Halo half-width (`KSLWIDE`), giving `(2 * kslwide)^2` points per target stencil.
    pub kslwide: usize,
    /// Flattened 0-based flat source indices (`n_targets * (2 * kslwide)^2`).
    ///
    /// Stored in row-major `(jla, jlo)` order for `FPAVG`.
    pub ks0: Vec<usize>,
    /// Same halo source indices ordered in `FPNEAR`'s concentric clockwise spiral
    /// (`n_targets * (2 * kslwide)^2`).
    pub near_order: Vec<usize>,
}

/// Virtual polar-extended source rows mirroring OpenIFS `SLEXTPOL` (2 rows beyond each pole).
///
/// Real source row `r in 0..nlat` sits at virtual index `r + 2`.
/// Virtual rows `0, 1` sit north of row `0` and virtual rows `nlat + 2, nlat + 3` sit south
/// of row `nlat - 1`, allowing `SUHOW1`/`SUHOW2` to evaluate full 4-row stencils smoothly
/// right up to and including `±90°` without crashing or falling back to slow Python loops.
#[derive(Debug, Clone)]
pub(crate) struct PolarExtendedRows {
    /// Virtual latitudes in radians, strictly decreasing (`len == nlat + 2 * pad`).
    pub vlat: Vec<f64>,
    /// Whether this virtual row crosses a pole (requiring longitude shift by `+pi`).
    pub lon_shift_pi: Vec<bool>,
    /// `nloen[src_row[v]] / (2 * pi)` for each virtual row (`len == nlat + 2 * pad`).
    pub zlsdepi: Vec<f64>,
    /// `nloen[src_row[v]]` for each virtual row (`len == nlat + 2 * pad`).
    pub nloen: Vec<usize>,
    /// `row_offsets[src_row[v]]` for each virtual row (`len == nlat + 2 * pad`).
    pub row_offsets: Vec<usize>,
    /// Number of real source latitude rows.
    pub nlat: usize,
    /// Number of virtual padding rows at each pole (`2` for 4-row stencils, `3` for 6-row WENO).
    pub pad: usize,
}

impl PolarExtendedRows {
    /// Build standard 2-row polar extension (`len == nlat + 4`, OpenIFS `SLEXTPOL` `NSTENCILWIDE=2`).
    pub(crate) fn build(grid: &SourceRowGrid, source_lats: &[f64]) -> Result<Self> {
        Self::build_with_pad(grid, source_lats, 2)
    }

    /// Build `pad`-row polar extension (`pad >= 2`, `len == nlat + 2 * pad`, OpenIFS `SLEXTPOL`).
    pub(crate) fn build_with_pad(
        grid: &SourceRowGrid,
        source_lats: &[f64],
        pad: usize,
    ) -> Result<Self> {
        let pad = pad.max(2);
        if source_lats.len() != grid.nlat {
            return Err(FullposError::dim_mismatch(
                format!("{} source latitudes", grid.nlat),
                format!("{} source latitudes", source_lats.len()),
            ));
        }
        if grid.nlat == 0 {
            return Err(FullposError::InvalidGrid(
                "source_lats must not be empty".to_string(),
            ));
        }
        for (i, &lat) in source_lats.iter().enumerate() {
            if !lat.is_finite() {
                return Err(FullposError::InvalidGrid(format!(
                    "source_lats[{i}] is not finite: {lat}"
                )));
            }
            if i > 0 && lat >= source_lats[i - 1] {
                return Err(FullposError::InvalidGrid(format!(
                    "source_lats must be strictly decreasing north-to-south (index {i}: {} >= {})",
                    lat,
                    source_lats[i - 1]
                )));
            }
        }

        let nlat = grid.nlat;
        let vlen = nlat + 2 * pad;
        let mut vlat = vec![0.0_f64; vlen];
        let mut src_row = vec![0_usize; vlen];
        let mut lon_shift_pi = vec![false; vlen];

        for r in 0..nlat {
            vlat[r + pad] = source_lats[r];
            src_row[r + pad] = r;
            lon_shift_pi[r + pad] = false;
        }

        if nlat == 1 {
            let lat0 = source_lats[0];
            for k in 1..=pad {
                vlat[pad - k] = lat0 + (k as f64);
                src_row[pad - k] = 0;
                lon_shift_pi[pad - k] = false;

                vlat[pad + k] = lat0 - (k as f64);
                src_row[pad + k] = 0;
                lon_shift_pi[pad + k] = false;
            }
        } else {
            let dlat_north = source_lats[0] - source_lats[1];
            let north_gap = FRAC_PI_2 - source_lats[0];
            let near_north_pole = north_gap <= 1.5 * dlat_north;

            for k in 1..=pad {
                let dst = pad - k;
                if near_north_pole {
                    let mirror_r = if north_gap > 1.0e-12 { k - 1 } else { k };
                    if mirror_r < nlat {
                        vlat[dst] = PI - source_lats[mirror_r];
                        src_row[dst] = mirror_r;
                        lon_shift_pi[dst] = true;
                    } else {
                        let step = vlat[dst + 1] - vlat[dst + 2];
                        vlat[dst] = vlat[dst + 1] + step.max(dlat_north);
                        src_row[dst] = nlat - 1;
                        lon_shift_pi[dst] = north_gap > 1.0e-12;
                    }
                } else {
                    vlat[dst] = source_lats[0] + (k as f64) * dlat_north;
                    src_row[dst] = 0;
                    lon_shift_pi[dst] = false;
                }
            }

            let dlat_south = source_lats[nlat - 2] - source_lats[nlat - 1];
            let south_gap = source_lats[nlat - 1] + FRAC_PI_2;
            let near_south_pole = south_gap <= 1.5 * dlat_south;

            for k in 1..=pad {
                let dst = pad + nlat - 1 + k;
                if near_south_pole {
                    let offset = if south_gap > 1.0e-12 { k } else { k + 1 };
                    if offset <= nlat {
                        let mirror_r = nlat - offset;
                        vlat[dst] = -PI - source_lats[mirror_r];
                        src_row[dst] = mirror_r;
                        lon_shift_pi[dst] = true;
                    } else {
                        let step = vlat[dst - 2] - vlat[dst - 1];
                        vlat[dst] = vlat[dst - 1] - step.max(dlat_south);
                        src_row[dst] = 0;
                        lon_shift_pi[dst] = south_gap > 1.0e-12;
                    }
                } else {
                    vlat[dst] = source_lats[nlat - 1] - (k as f64) * dlat_south;
                    src_row[dst] = nlat - 1;
                    lon_shift_pi[dst] = false;
                }
            }
        }

        let mut zlsdepi = Vec::with_capacity(vlen);
        let mut nloen = Vec::with_capacity(vlen);
        let mut row_offsets = Vec::with_capacity(vlen);
        for &r in &src_row {
            let n = grid.nloen[r];
            nloen.push(n);
            row_offsets.push(grid.row_offsets[r]);
            zlsdepi.push((n as f64) / TWO_PI);
        }

        Ok(Self {
            vlat,
            lon_shift_pi,
            zlsdepi,
            nloen,
            row_offsets,
            nlat,
            pad,
        })
    }

    /// Locate virtual latitude index `v_kla in (pad-1)..=(pad+nlat-1)` such that
    /// `vlat[v_kla] >= plat > vlat[v_kla + 1]`, using the O(1) OpenIFS `SUHOW1`
    /// `P4JP` estimate first and falling back to binary search on strongly non-uniform grids.
    #[inline]
    pub(crate) fn locate_vkla(&self, plat: f64, p4jp: f64) -> usize {
        let min_vkla = self.pad - 1;
        let max_vkla = self.pad + self.nlat - 1;
        if self.nlat == 1 {
            return self.pad;
        }
        // Fast O(1) OpenIFS SUHOW1 guess:
        // IZLAT = INT(P4JP * (0.5 * PI - PLAT) + 0.75)
        // Virtual index for 1-based IZLAT is IZLAT + (pad - 1).
        let izlat_1based = (p4jp * (FRAC_PI_2 - plat) + 0.75) as isize;
        let v_izlat = (izlat_1based + (min_vkla as isize))
            .clamp(min_vkla as isize, (max_vkla + 1) as isize) as usize;
        let v_kla_guess = if self.vlat[v_izlat] >= plat {
            v_izlat
        } else {
            v_izlat.saturating_sub(1)
        };
        if v_kla_guess >= min_vkla
            && v_kla_guess <= max_vkla
            && self.vlat[v_kla_guess] >= plat
            && plat > self.vlat[v_kla_guess + 1]
        {
            return v_kla_guess;
        }

        // Exact fallback for non-uniform or extreme polar latitudes:
        if plat >= self.vlat[min_vkla] {
            return min_vkla;
        }
        if plat <= self.vlat[max_vkla + 1] {
            return max_vkla;
        }
        // Binary search in vlat[min_vkla..=max_vkla+1] (strictly decreasing).
        bsearch_decreasing_bracket(&self.vlat, plat, min_vkla, max_vkla)
    }

    /// Compute normalized longitude in `[0, 2*pi)` for a virtual row, applying the
    /// `+pi` across-pole meridian shift if `self.lon_shift_pi[vrow]` is set.
    #[inline]
    pub(crate) fn row_zloo(&self, vrow: usize, zloo_base: f64) -> f64 {
        if self.lon_shift_pi[vrow] {
            let shifted = zloo_base + PI;
            if shifted >= TWO_PI {
                shifted - TWO_PI
            } else {
                shifted
            }
        } else {
            zloo_base
        }
    }
}

/// Normalize longitude in radians into `[0, 2*pi)` matching Fortran `MOD(PLON, 2*PI)`
/// for non-negative longitudes while safely wrapping negative longitudes (`[-pi, 0)`).
#[inline]
pub(crate) fn normalize_lon_rad(plon: f64) -> f64 {
    let mut zloo = plon % TWO_PI;
    if zloo < 0.0 {
        zloo += TWO_PI;
    }
    if zloo >= TWO_PI {
        zloo = 0.0;
    }
    zloo
}

/// Compute 4-point bilinear stencil indices `[u32; 4]` and weights `[f64; 4]` for one target point.
#[inline]
pub(crate) fn compute_bilinear_point(
    ext: &PolarExtendedRows,
    plat: f64,
    plon: f64,
    p4jp: f64,
) -> ([u32; 4], [f64; 4]) {
    if ext.nlat == 1 {
        if !plat.is_finite() || !plon.is_finite() {
            return ([0; 4], [f64::NAN; 4]);
        }
        let zloo = normalize_lon_rad(plon);
        let zlo = zloo * ext.zlsdepi[2];
        let ilo = zlo as usize;
        let zdlo = zlo - (ilo as f64);
        let n = ext.nloen[2];
        let off = ext.row_offsets[2];
        let c0 = (off + (ilo % n)) as u32;
        let c1 = (off + ((ilo + 1) % n)) as u32;
        return ([c0, c1, c0, c1], [1.0 - zdlo, zdlo, 0.0, 0.0]);
    }

    let v_kla = ext.locate_vkla(plat, p4jp);
    let r1 = v_kla;
    let r2 = v_kla + 1;

    let zdlat = (plat - ext.vlat[r1]) / (ext.vlat[r2] - ext.vlat[r1]);
    let zloo = normalize_lon_rad(plon);

    let zlo1 = ext.row_zloo(r1, zloo) * ext.zlsdepi[r1];
    let ilo1 = zlo1 as usize;
    let zdlo1 = zlo1 - (ilo1 as f64);

    let zlo2 = ext.row_zloo(r2, zloo) * ext.zlsdepi[r2];
    let ilo2 = zlo2 as usize;
    let zdlo2 = zlo2 - (ilo2 as f64);

    let zwy = zdlat;
    let zcy = 1.0 - zdlat;
    let zwxn = zdlo1;
    let zcxn = 1.0 - zdlo1;
    let zwxs = zdlo2;
    let zcxs = 1.0 - zdlo2;

    let n1 = ext.nloen[r1];
    let off1 = ext.row_offsets[r1];
    let c1 = ilo1 % n1;
    let i1 = (off1 + c1) as u32;
    let i2 = (off1 + (c1 + 1) % n1) as u32;

    let n2 = ext.nloen[r2];
    let off2 = ext.row_offsets[r2];
    let c2 = ilo2 % n2;
    let i3 = (off2 + c2) as u32;
    let i4 = (off2 + (c2 + 1) % n2) as u32;

    (
        [i1, i2, i3, i4],
        [zcxn * zcy, zwxn * zcy, zcxs * zwy, zwxs * zwy],
    )
}

/// Compute 12-point bi-quadratic stencil indices `[u32; 12]` and weights `[f64; 12]` for one target point,
/// matching `suhow1.F90` + `suhow2.F90` verbatim.
#[inline]
pub(crate) fn compute_quadratic12_point(
    ext: &PolarExtendedRows,
    plat: f64,
    plon: f64,
    p4jp: f64,
) -> ([u32; 12], [f64; 12]) {
    if ext.nlat == 1 {
        if !plat.is_finite() || !plon.is_finite() {
            return ([0; 12], [f64::NAN; 12]);
        }
        let zloo = normalize_lon_rad(plon);
        let zlo = zloo * ext.zlsdepi[2];
        let ilo = zlo as usize;
        let zdlo = zlo - (ilo as f64);
        let n = ext.nloen[2];
        let off = ext.row_offsets[2];
        let c = ilo % n;
        let cm1 = (off + (c + n - 1) % n) as u32;
        let c0 = (off + c) as u32;
        let c1 = (off + (c + 1) % n) as u32;
        let c2 = (off + (c + 2) % n) as u32;
        let w3 = ((1.0 + zdlo) * zdlo * (zdlo - 1.0)) / 6.0;
        let w2 = -((1.0 + zdlo) * zdlo * (zdlo - 2.0)) / 2.0;
        let w1 = ((1.0 + zdlo) * (zdlo - 1.0) * (zdlo - 2.0)) / 2.0;
        let w0 = 1.0 - w1 - w2 - w3;
        return (
            [c0, c1, c0, c1, c0, c1, cm1, c2, cm1, c2, c0, c1],
            [w1, w2, 0.0, 0.0, 0.0, 0.0, w0, w3, 0.0, 0.0, 0.0, 0.0],
        );
    }

    let v_kla = ext.locate_vkla(plat, p4jp);
    let r0 = v_kla - 1;
    let r1 = v_kla;
    let r2 = v_kla + 1;
    let r3 = v_kla + 2;

    let lat0 = ext.vlat[r0];
    let lat1 = ext.vlat[r1];
    let lat2 = ext.vlat[r2];
    let lat3 = ext.vlat[r3];

    let zdlat = (plat - lat1) / (lat2 - lat1);
    let zloo = normalize_lon_rad(plon);

    let zlo0 = ext.row_zloo(r0, zloo) * ext.zlsdepi[r0];
    let ilo0 = zlo0 as usize;
    let zdlo0 = zlo0 - (ilo0 as f64);

    let zlo1 = ext.row_zloo(r1, zloo) * ext.zlsdepi[r1];
    let ilo1 = zlo1 as usize;
    let zdlo1 = zlo1 - (ilo1 as f64);

    let zlo2 = ext.row_zloo(r2, zloo) * ext.zlsdepi[r2];
    let ilo2 = zlo2 as usize;
    let zdlo2 = zlo2 - (ilo2 as f64);

    let zlo3 = ext.row_zloo(r3, zloo) * ext.zlsdepi[r3];
    let ilo3 = zlo3 as usize;
    let zdlo3 = zlo3 - (ilo3 as f64);

    // Exact OpenIFS SUHOW2 12-point weights (suhow2.F90 lines 194-248)
    let zdy = zdlat * (lat2 - lat1);
    let zdy10 = lat1 - lat0;
    let zdy21 = lat2 - lat1;
    let zdy32 = lat3 - lat2;

    // L-polynomial in x on parallel of point 1
    let zwxn3 = ((1.0 + zdlo1) * zdlo1 * (zdlo1 - 1.0)) / 6.0;
    let zwxn2 = -((1.0 + zdlo1) * zdlo1 * (zdlo1 - 2.0)) / 2.0;
    let zwxn1 = ((1.0 + zdlo1) * (zdlo1 - 1.0) * (zdlo1 - 2.0)) / 2.0;
    let zwxn0 = 1.0 - zwxn1 - zwxn2 - zwxn3;

    // L-polynomial in x on parallel of point 3
    let zwxs3 = ((1.0 + zdlo2) * zdlo2 * (zdlo2 - 1.0)) / 6.0;
    let zwxs2 = -((1.0 + zdlo2) * zdlo2 * (zdlo2 - 2.0)) / 2.0;
    let zwxs1 = ((1.0 + zdlo2) * (zdlo2 - 1.0) * (zdlo2 - 2.0)) / 2.0;
    let zwxs0 = 1.0 - zwxs1 - zwxs2 - zwxs3;

    // L-polynomial in y across the 4 latitudes
    let zwy3 =
        ((zdy + zdy10) * zdy * (zdy - zdy21)) / ((zdy10 + zdy21 + zdy32) * (zdy21 + zdy32) * zdy32);
    let zwy2 = ((zdy + zdy10) * zdy * (zdy - zdy21 - zdy32)) / ((zdy10 + zdy21) * zdy21 * (-zdy32));
    let zwy1 = ((zdy + zdy10) * (zdy - zdy21) * (zdy - zdy21 - zdy32))
        / (zdy10 * (-zdy21) * (-zdy21 - zdy32));
    let zwy0 = 1.0 - zwy1 - zwy2 - zwy3;

    // Linear x-weights for extreme rows
    let zwxnn = zdlo0;
    let zcxnn = 1.0 - zdlo0;
    let zwxss = zdlo3;
    let zcxss = 1.0 - zdlo3;

    // Flat 0-based indices for the 12 points in exact OpenIFS FPINT12 order:
    //  1:(r1, c1),   2:(r1, c1+1), 3:(r2, c2),   4:(r2, c2+1),
    //  5:(r0, c0),   6:(r0, c0+1), 7:(r1, c1-1), 8:(r1, c1+2),
    //  9:(r2, c2-1),10:(r2, c2+2),11:(r3, c3),  12:(r3, c3+1)
    let n0 = ext.nloen[r0];
    let off0 = ext.row_offsets[r0];
    let c0 = ilo0 % n0;
    let pt5 = (off0 + c0) as u32;
    let pt6 = (off0 + (c0 + 1) % n0) as u32;

    let n1 = ext.nloen[r1];
    let off1 = ext.row_offsets[r1];
    let c1 = ilo1 % n1;
    let pt7 = (off1 + (c1 + n1 - 1) % n1) as u32;
    let pt1 = (off1 + c1) as u32;
    let pt2 = (off1 + (c1 + 1) % n1) as u32;
    let pt8 = (off1 + (c1 + 2) % n1) as u32;

    let n2 = ext.nloen[r2];
    let off2 = ext.row_offsets[r2];
    let c2 = ilo2 % n2;
    let pt9 = (off2 + (c2 + n2 - 1) % n2) as u32;
    let pt3 = (off2 + c2) as u32;
    let pt4 = (off2 + (c2 + 1) % n2) as u32;
    let pt10 = (off2 + (c2 + 2) % n2) as u32;

    let n3 = ext.nloen[r3];
    let off3 = ext.row_offsets[r3];
    let c3 = ilo3 % n3;
    let pt11 = (off3 + c3) as u32;
    let pt12 = (off3 + (c3 + 1) % n3) as u32;

    let indices = [
        pt1, pt2, pt3, pt4, pt5, pt6, pt7, pt8, pt9, pt10, pt11, pt12,
    ];
    let weights = [
        zwxn1 * zwy1,
        zwxn2 * zwy1,
        zwxs1 * zwy2,
        zwxs2 * zwy2,
        zcxnn * zwy0,
        zwxnn * zwy0,
        zwxn0 * zwy1,
        zwxn3 * zwy1,
        zwxs0 * zwy2,
        zwxs3 * zwy2,
        zcxss * zwy3,
        zwxss * zwy3,
    ];
    (indices, weights)
}

/// Low-level verbatim port of OpenIFS `SUHOW1` (`suhow1.F90`), including multi-linear (`LDML`) weights.
///
/// `kbinl_suhow1 == 0` computes outer-row zonal weights (`PDLO(0,1,.)` and `PDLO(3,1,.)`)
/// for 12-point interpolation; non-zero selects 4-point bilinear interpolation.
#[allow(clippy::too_many_arguments)]
pub fn suhow1_raw(
    source_grid: &SourceRowGrid,
    source_lats: &[f64],
    target_lats: &[f64],
    target_lons: &[f64],
    kbinl_suhow1: i32,
    ldml: bool,
) -> Result<Suhow1Raw> {
    if source_lats.len() != source_grid.nlat {
        return Err(FullposError::dim_mismatch(
            format!("{} source latitudes", source_grid.nlat),
            format!("{} source latitudes", source_lats.len()),
        ));
    }
    if target_lats.len() != target_lons.len() {
        return Err(FullposError::dim_mismatch(
            format!("{} target latitudes", target_lats.len()),
            format!("{} target longitudes", target_lons.len()),
        ));
    }
    let ext = PolarExtendedRows::build(source_grid, source_lats)?;
    let n_targets = target_lats.len();
    let p4jp = (source_grid.nlat as f64) / PI;
    let zthird = 1.0_f64 / 3.0_f64;

    let mut kla = vec![0_isize; n_targets];
    let mut klonn = vec![0_isize; n_targets];
    let mut klon = vec![0_isize; n_targets];
    let mut klos = vec![0_isize; n_targets];
    let mut kloss = vec![0_isize; n_targets];
    let mut pdlat = vec![[0.0_f64; 4]; n_targets];
    let mut pdlo = vec![[[0.0_f64; 4]; 4]; n_targets];

    for j in 0..n_targets {
        let plat = target_lats[j];
        let v_kla = ext.locate_vkla(plat, p4jp);
        let r0 = v_kla - 1;
        let r1 = v_kla;
        let r2 = v_kla + 1;
        let r3 = v_kla + 2;

        // 1-based global row index of point 1 (v_kla == 2 corresponds to real row 1)
        kla[j] = (v_kla as isize) - 1;
        let zdlat1 = (plat - ext.vlat[r1]) / (ext.vlat[r2] - ext.vlat[r1]);
        pdlat[j][0] = zdlat1;
        if ldml {
            let zdlat4 = (plat - ext.vlat[r0]) / (ext.vlat[r3] - ext.vlat[r0]);
            pdlat[j][1] = zdlat4;
            pdlat[j][2] = zdlat1;
            pdlat[j][3] = zdlat4;
        }

        let zloo = normalize_lon_rad(target_lons[j]);

        let zlo = ext.row_zloo(r0, zloo) * ext.zlsdepi[r0];
        let ilo = zlo as isize;
        klonn[j] = ilo;

        let zlo1 = ext.row_zloo(r1, zloo) * ext.zlsdepi[r1];
        let ilo1 = zlo1 as isize;
        klon[j] = ilo1;

        let zlo2 = ext.row_zloo(r2, zloo) * ext.zlsdepi[r2];
        let ilo2 = zlo2 as isize;
        klos[j] = ilo2;

        let zlo3 = ext.row_zloo(r3, zloo) * ext.zlsdepi[r3];
        let ilo3 = zlo3 as isize;
        kloss[j] = ilo3;

        if kbinl_suhow1 == 0 {
            pdlo[j][0][0] = zlo - (ilo as f64);
        }
        let zdlo1_1 = zlo1 - (ilo1 as f64);
        pdlo[j][1][0] = zdlo1_1;
        let zdlo2_1 = zlo2 - (ilo2 as f64);
        pdlo[j][2][0] = zdlo2_1;
        if kbinl_suhow1 == 0 {
            pdlo[j][3][0] = zlo3 - (ilo3 as f64);
        }

        if ldml {
            let zdlo1_4 = zthird * (zlo - (ilo as f64) + 1.0);
            let zdlo2_4 = zthird * (zlo3 - (ilo3 as f64) + 1.0);
            pdlo[j][1][1] = zdlo1_1;
            pdlo[j][2][1] = zdlo2_1;
            pdlo[j][1][2] = zdlo1_4;
            pdlo[j][2][2] = zdlo2_4;
            pdlo[j][1][3] = zdlo1_4;
            pdlo[j][2][3] = zdlo2_4;
        }
    }

    Ok(Suhow1Raw {
        n_targets,
        kla,
        klonn,
        klon,
        klos,
        kloss,
        pdlat,
        pdlo,
    })
}

/// Low-level verbatim port of OpenIFS `SUHOW2` (`suhow2.F90`), including multi-linear (`LDML`) weights.
///
/// For `kbinl == 4` computes bilinear weights; for `kbinl == 12` computes cubic
/// Lagrange weights on the central two rows (1-based Fortran `PWXX` slots `1..=4`
/// and `7..=10`, i.e., 0-based `0..4` and `6..10`) paired with linear zonal weights
/// on the outer two rows (1-based `5..=6` and `11..=12`, i.e., 0-based `4..6` and
/// `10..12`) across non-uniform Gaussian latitude spacings. When `ldml == true`,
/// blends `PWXX` with coarse multi-linear weights `PWXY` scaled by target/source
/// mesh ratio (`pcr`, `prgmsd`, `pgmsf`).
#[allow(clippy::too_many_arguments)]
pub fn suhow2_raw(
    source_grid: &SourceRowGrid,
    source_lats: &[f64],
    raw: &Suhow1Raw,
    pcr: [f64; 2],
    prgmsd: &[f64],
    pgmsf: &[f64],
    kbinl: usize,
    ldml: bool,
) -> Result<Suhow2Raw> {
    if kbinl != 4 && kbinl != 12 {
        return Err(FullposError::InvalidArgument(format!(
            "suhow2_raw requires kbinl == 4 or 12, got {kbinl}"
        )));
    }
    let n_targets = raw.n_targets;
    if ldml && (prgmsd.len() != n_targets || pgmsf.len() != n_targets) {
        return Err(FullposError::dim_mismatch(
            format!("{n_targets} mesh-size entries"),
            format!("prgmsd={}, pgmsf={}", prgmsd.len(), pgmsf.len()),
        ));
    }
    let ext = PolarExtendedRows::build(source_grid, source_lats)?;

    let mut pwxx = vec![0.0_f64; n_targets * kbinl];
    let mut pwxy = vec![0.0_f64; n_targets * 12];

    if kbinl == 4 {
        for j in 0..n_targets {
            let zwy = raw.pdlat[j][0];
            let zcy = 1.0 - zwy;
            let zwxn = raw.pdlo[j][1][0];
            let zcxn = 1.0 - zwxn;
            let zwxs = raw.pdlo[j][2][0];
            let zcxs = 1.0 - zwxs;
            let base = j * 4;
            pwxx[base] = zcxn * zcy;
            pwxx[base + 1] = zwxn * zcy;
            pwxx[base + 2] = zcxs * zwy;
            pwxx[base + 3] = zwxs * zwy;
        }
    } else {
        for j in 0..n_targets {
            let v_kla = (raw.kla[j] + 1).clamp(1, (ext.nlat + 1) as isize) as usize;
            let lat0 = ext.vlat[v_kla - 1];
            let lat1 = ext.vlat[v_kla];
            let lat2 = ext.vlat[v_kla + 1];
            let lat3 = ext.vlat[v_kla + 2];

            let zdlat = raw.pdlat[j][0];
            let zdy = zdlat * (lat2 - lat1);
            let zdy10 = lat1 - lat0;
            let zdy21 = lat2 - lat1;
            let zdy32 = lat3 - lat2;

            let zdlo1 = raw.pdlo[j][1][0];
            let zwxn3 = ((1.0 + zdlo1) * zdlo1 * (zdlo1 - 1.0)) / 6.0;
            let zwxn2 = -((1.0 + zdlo1) * zdlo1 * (zdlo1 - 2.0)) / 2.0;
            let zwxn1 = ((1.0 + zdlo1) * (zdlo1 - 1.0) * (zdlo1 - 2.0)) / 2.0;
            let zwxn0 = 1.0 - zwxn1 - zwxn2 - zwxn3;

            let zdlo2 = raw.pdlo[j][2][0];
            let zwxs3 = ((1.0 + zdlo2) * zdlo2 * (zdlo2 - 1.0)) / 6.0;
            let zwxs2 = -((1.0 + zdlo2) * zdlo2 * (zdlo2 - 2.0)) / 2.0;
            let zwxs1 = ((1.0 + zdlo2) * (zdlo2 - 1.0) * (zdlo2 - 2.0)) / 2.0;
            let zwxs0 = 1.0 - zwxs1 - zwxs2 - zwxs3;

            let zwy3 = ((zdy + zdy10) * zdy * (zdy - zdy21))
                / ((zdy10 + zdy21 + zdy32) * (zdy21 + zdy32) * zdy32);
            let zwy2 = ((zdy + zdy10) * zdy * (zdy - zdy21 - zdy32))
                / ((zdy10 + zdy21) * zdy21 * (-zdy32));
            let zwy1 = ((zdy + zdy10) * (zdy - zdy21) * (zdy - zdy21 - zdy32))
                / (zdy10 * (-zdy21) * (-zdy21 - zdy32));
            let zwy0 = 1.0 - zwy1 - zwy2 - zwy3;

            let zwxnn = raw.pdlo[j][0][0];
            let zcxnn = 1.0 - zwxnn;
            let zwxss = raw.pdlo[j][3][0];
            let zcxss = 1.0 - zwxss;

            let base = j * 12;
            pwxx[base] = zwxn1 * zwy1;
            pwxx[base + 1] = zwxn2 * zwy1;
            pwxx[base + 2] = zwxs1 * zwy2;
            pwxx[base + 3] = zwxs2 * zwy2;
            pwxx[base + 4] = zcxnn * zwy0;
            pwxx[base + 5] = zwxnn * zwy0;
            pwxx[base + 6] = zwxn0 * zwy1;
            pwxx[base + 7] = zwxn3 * zwy1;
            pwxx[base + 8] = zwxs0 * zwy2;
            pwxx[base + 9] = zwxs3 * zwy2;
            pwxx[base + 10] = zcxss * zwy3;
            pwxx[base + 11] = zwxss * zwy3;
        }
    }

    if ldml {
        for j in 0..n_targets {
            let zr = pcr[0] * prgmsd[j] * pgmsf[j] + pcr[1];
            let zrw4 = 0.25 * (zr - 2.0).clamp(0.0, 1.0);
            let zrw2 = (1.0 / 3.0) * (1.0 - zrw4) * (zr - 1.0).clamp(0.0, 1.0);
            let zrw3 = zrw2;
            let zrw1 = 1.0 - zrw2 - zrw3 - zrw4;

            let base_x = j * kbinl;
            for k in 0..kbinl {
                pwxx[base_x + k] *= zrw1;
            }

            let base_y = j * 12;
            // Points 5, 6, 11, 12 -> PWXY indices 0, 1, 6, 7 (5:16 -> 0:12)
            let zwy = raw.pdlat[j][1];
            let zcy = 1.0 - zwy;
            let zwxn = raw.pdlo[j][1][1];
            let zcxn = 1.0 - zwxn;
            let zwxs = raw.pdlo[j][2][1];
            let zcxs = 1.0 - zwxs;
            pwxy[base_y] = zrw2 * zcxn * zcy; // 5
            pwxy[base_y + 1] = zrw2 * zwxn * zcy; // 6
            pwxy[base_y + 6] = zrw2 * zcxs * zwy; // 11
            pwxy[base_y + 7] = zrw2 * zwxs * zwy; // 12

            // Points 7, 8, 9, 10 -> PWXY indices 2, 3, 4, 5
            let zwy = raw.pdlat[j][2];
            let zcy = 1.0 - zwy;
            let zwxn = raw.pdlo[j][1][2];
            let zcxn = 1.0 - zwxn;
            let zwxs = raw.pdlo[j][2][2];
            let zcxs = 1.0 - zwxs;
            pwxy[base_y + 2] = zrw3 * zcxn * zcy; // 7
            pwxy[base_y + 3] = zrw3 * zwxn * zcy; // 8
            pwxy[base_y + 4] = zrw3 * zcxs * zwy; // 9
            pwxy[base_y + 5] = zrw3 * zwxs * zwy; // 10

            // Points 13, 14, 15, 16 -> PWXY indices 8, 9, 10, 11
            let zwy = raw.pdlat[j][3];
            let zcy = 1.0 - zwy;
            let zwxn = raw.pdlo[j][1][3];
            let zcxn = 1.0 - zwxn;
            let zwxs = raw.pdlo[j][2][3];
            let zcxs = 1.0 - zwxs;
            pwxy[base_y + 8] = zrw4 * zcxn * zcy; // 13
            pwxy[base_y + 9] = zrw4 * zwxn * zcy; // 14
            pwxy[base_y + 10] = zrw4 * zcxs * zwy; // 15
            pwxy[base_y + 11] = zrw4 * zwxs * zwy; // 16
        }
    }

    Ok(Suhow2Raw {
        n_targets,
        kbinl,
        pwxx,
        pwxy,
    })
}

/// Compute OpenIFS `SUHOW1` + `SUHOW2` stencil addresses and horizontal interpolation weights.
///
/// Maps `(target_lats, target_lons)` (in radians, matching OpenIFS `SUHOW1` and `_ectrans.c`) onto
/// a global Gaussian source grid described by `source_spec` and `source_lats` (in radians).
pub fn suhow1(
    source_spec: &GaussianGridSpec,
    source_lats: &[f64],
    target_lats: &[f64],
    target_lons: &[f64],
    method: InterpolationMethod,
) -> Result<Suhow1Weights> {
    let grid = SourceRowGrid::from(source_spec);
    suhow1_for_grid(&grid, source_lats, target_lats, target_lons, method)
}

/// Compute OpenIFS `SUHOW1` + `SUHOW2` stencil addresses and weights for any [`SourceRowGrid`].
///
/// Builds `PolarExtendedRows` so 4-row stencils near the poles mirror across `±pi/2`
/// cleanly, and delegates per-target 4-point (`Bilinear`) or 12-point (`Quadratic12`)
/// weight evaluation in parallel via Rayon when `n_targets >= PAR_WORK_THRESHOLD`.
pub fn suhow1_for_grid(
    source_grid: &SourceRowGrid,
    source_lats: &[f64],
    target_lats: &[f64],
    target_lons: &[f64],
    method: InterpolationMethod,
) -> Result<Suhow1Weights> {
    let kbinl = match method {
        InterpolationMethod::Bilinear => 4,
        InterpolationMethod::Quadratic12 => 12,
        _ => {
            return Err(FullposError::InvalidArgument(
                "suhow1 requires Bilinear or Quadratic12 method".to_string(),
            ));
        }
    };
    if target_lats.len() != target_lons.len() {
        return Err(FullposError::dim_mismatch(
            format!("{} target latitudes", target_lats.len()),
            format!("{} target longitudes", target_lons.len()),
        ));
    }
    if source_grid.npoints > u32::MAX as usize {
        return Err(FullposError::InvalidGrid(
            "source grid exceeds u32::MAX points".to_string(),
        ));
    }

    let ext = PolarExtendedRows::build(source_grid, source_lats)?;
    let n_targets = target_lats.len();
    let p4jp = (source_grid.nlat as f64) / PI;

    let mut kl0 = vec![0_usize; n_targets * kbinl];
    let mut weights = vec![0.0_f64; n_targets * kbinl];
    let kbox = vec![1_i32; n_targets];

    let use_par = should_parallelize(n_targets);
    if kbinl == 4 {
        par_chunks_mut_2(
            &mut kl0,
            &mut weights,
            4 * 256,
            use_par,
            |start, idx_chunk, w_chunk| {
                let n_pts = idx_chunk.len() / 4;
                let j0 = start / 4;
                for local in 0..n_pts {
                    let j = j0 + local;
                    let (idx, w) =
                        compute_bilinear_point(&ext, target_lats[j], target_lons[j], p4jp);
                    let base = local * 4;
                    for k in 0..4 {
                        idx_chunk[base + k] = idx[k] as usize;
                        w_chunk[base + k] = w[k];
                    }
                }
            },
        );
    } else {
        par_chunks_mut_2(
            &mut kl0,
            &mut weights,
            12 * 256,
            use_par,
            |start, idx_chunk, w_chunk| {
                let n_pts = idx_chunk.len() / 12;
                let j0 = start / 12;
                for local in 0..n_pts {
                    let j = j0 + local;
                    let (idx, w) =
                        compute_quadratic12_point(&ext, target_lats[j], target_lons[j], p4jp);
                    let base = local * 12;
                    for k in 0..12 {
                        idx_chunk[base + k] = idx[k] as usize;
                        w_chunk[base + k] = w[k];
                    }
                }
            },
        );
    }

    Ok(Suhow1Weights {
        n_targets,
        kbinl,
        kl0,
        weights,
        kbox,
    })
}

#[cold]
#[inline(never)]
fn suhow2_oob_err(src_idx: usize, mask_len: usize) -> FullposError {
    FullposError::InvalidArgument(format!(
        "stencil source index {src_idx} out of bounds for source_mask len {mask_len}"
    ))
}

fn suhow2_fixed<const K: usize>(
    kl0: &[usize],
    weights: &[f64],
    source_mask: &[f64],
    masked_weights: &mut [f64],
) -> Result<()> {
    let mask_len = source_mask.len();
    for ((idx_row, w_row), out_row) in kl0
        .chunks_exact(K)
        .zip(weights.chunks_exact(K))
        .zip(masked_weights.chunks_exact_mut(K))
    {
        let mut tmp = [0.0_f64; K];
        let mut sum = 0.0_f64;
        let mut abs_sum = 0.0_f64;
        for ((&src_idx, &w), slot) in idx_row.iter().zip(w_row.iter()).zip(tmp.iter_mut()) {
            let m = *source_mask
                .get(src_idx)
                .ok_or_else(|| suhow2_oob_err(src_idx, mask_len))?;
            if m > 0.0 {
                *slot = w;
                sum += w;
                abs_sum += w.abs();
            }
        }
        if is_stable_renorm_wsum(sum, abs_sum) {
            let inv = 1.0 / sum;
            for (dst, &val) in out_row.iter_mut().zip(tmp.iter()) {
                *dst = val * inv;
            }
        }
    }
    Ok(())
}

fn suhow2_generic(
    kbinl: usize,
    kl0: &[usize],
    weights: &[f64],
    source_mask: &[f64],
    masked_weights: &mut [f64],
) -> Result<()> {
    let mask_len = source_mask.len();
    for ((idx_row, w_row), out_row) in kl0
        .chunks_exact(kbinl)
        .zip(weights.chunks_exact(kbinl))
        .zip(masked_weights.chunks_exact_mut(kbinl))
    {
        let mut sum = 0.0_f64;
        let mut abs_sum = 0.0_f64;
        for ((&src_idx, &w), dst) in idx_row.iter().zip(w_row.iter()).zip(out_row.iter_mut()) {
            let m = *source_mask
                .get(src_idx)
                .ok_or_else(|| suhow2_oob_err(src_idx, mask_len))?;
            if m > 0.0 {
                *dst = w;
                sum += w;
                abs_sum += w.abs();
            }
        }
        if is_stable_renorm_wsum(sum, abs_sum) {
            let inv = 1.0 / sum;
            for dst in out_row.iter_mut() {
                *dst *= inv;
            }
        } else {
            out_row.fill(0.0);
        }
    }
    Ok(())
}

/// Compute mask-adjusted interpolation weights from [`Suhow1Weights`] and a source validity mask
/// (`source_mask[idx] > 0.0` indicates a valid source point).
///
/// Renormalizes remaining unmasked stencil weights to sum to `1.0`; when all
/// stencil weights are masked, or when the remaining weight sum is non-positive,
/// non-finite, or severely cancelled relative to `sum(|w|)`, zeroes the row so
/// downstream kernels emit `PUNDEF` / `NaN`.
pub fn suhow2(base: &Suhow1Weights, source_mask: &[f64]) -> Result<Suhow2Weights> {
    let n_targets = base.n_targets;
    let kbinl = base.kbinl;
    let expected = n_targets * kbinl;
    if base.kl0.len() != expected || base.weights.len() != expected {
        return Err(FullposError::dim_mismatch(
            format!("{expected} stencil entries"),
            format!("kl0={}, weights={}", base.kl0.len(), base.weights.len()),
        ));
    }

    let mut masked_weights = vec![0.0_f64; expected];
    if expected == 0 {
        return Ok(Suhow2Weights {
            n_targets,
            kbinl,
            masked_weights,
        });
    }

    match kbinl {
        4 => suhow2_fixed::<4>(&base.kl0, &base.weights, source_mask, &mut masked_weights)?,
        12 => suhow2_fixed::<12>(&base.kl0, &base.weights, source_mask, &mut masked_weights)?,
        _ => suhow2_generic(
            kbinl,
            &base.kl0,
            &base.weights,
            source_mask,
            &mut masked_weights,
        )?,
    }

    Ok(Suhow2Weights {
        n_targets,
        kbinl,
        masked_weights,
    })
}

/// Build the OpenIFS `FPNEAR` concentric square traversal offsets `(jla_0, jlo_0)` (0-based in `0..2*kslwide`).
pub(crate) fn fpnear_spiral_coords(kslwide: usize) -> Vec<(usize, usize)> {
    let width = 2 * kslwide;
    let mut coords = Vec::with_capacity(width * width);
    let islw = kslwide as isize;
    for joff in 1..=islw {
        // Top edge: JLA = ISLW - JOFF + 1, JLO = ISLW - JOFF + 1 ..= ISLW + JOFF - 1
        let jla = (islw - joff) as usize;
        for jlo in (islw - joff)..=(islw + joff - 2) {
            coords.push((jla, jlo as usize));
        }
        // Right edge: JLO = ISLW + JOFF, JLA = ISLW - JOFF + 1 ..= ISLW + JOFF - 1
        let jlo = (islw + joff - 1) as usize;
        for jla in (islw - joff)..=(islw + joff - 2) {
            coords.push((jla as usize, jlo));
        }
        // Bottom edge: JLA = ISLW + JOFF, JLO = ISLW + JOFF down to ISLW - JOFF + 2
        let jla = (islw + joff - 1) as usize;
        for jlo in ((islw - joff + 1)..=(islw + joff - 1)).rev() {
            coords.push((jla, jlo as usize));
        }
        // Left edge: JLO = ISLW - JOFF + 1, JLA = ISLW + JOFF down to ISLW - JOFF + 2
        let jlo = (islw - joff) as usize;
        for jla in ((islw - joff + 1)..=(islw + joff - 1)).rev() {
            coords.push((jla as usize, jlo));
        }
    }
    debug_assert_eq!(coords.len(), width * width);
    coords
}

/// Clamp `val` to `[lo, hi]` while propagating `NaN` (and non-finite values or invalid bounds)
/// instead of panicking in `f64::clamp` or swallowing `NaN` via IEEE-754 `min`/`max`.
#[inline(always)]
pub(crate) fn clamp_nan_preserving(val: f64, lo: f64, hi: f64) -> f64 {
    if !val.is_finite() || !lo.is_finite() || !hi.is_finite() || lo > hi {
        f64::NAN
    } else if val < lo {
        lo
    } else if val > hi {
        hi
    } else {
        val
    }
}

/// Accumulate NaN-propagating `[zmn, zmx]` monotonicity bounds across stencil entries.
#[inline(always)]
pub(crate) fn update_bounds_nan_preserving(init: &mut bool, zmn: &mut f64, zmx: &mut f64, v: f64) {
    if !v.is_finite() {
        *zmn = f64::NAN;
        *zmx = f64::NAN;
        *init = true;
    } else if !*init {
        *zmn = v;
        *zmx = v;
        *init = true;
    } else {
        if v < *zmn {
            *zmn = v;
        }
        if v > *zmx {
            *zmx = v;
        }
    }
}

/// Binary-search a strictly decreasing slice `lats` over `lo..=hi` (requiring
/// `lats[lo] >= plat > lats[hi + 1]`) for the unique index `idx` satisfying
/// `lats[idx] >= plat > lats[idx + 1]`.
#[inline]
fn bsearch_decreasing_bracket(lats: &[f64], plat: f64, mut lo: usize, mut hi: usize) -> usize {
    while lo < hi {
        let mid = lo + (hi - lo).div_ceil(2);
        if lats[mid] >= plat {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    lo
}

#[inline]
pub(crate) fn suhox1_ila_kla(plat: f64, source_lats: &[f64], p4jp: f64) -> (isize, isize) {
    let nlat = source_lats.len();
    if nlat == 0 {
        return (0, 1);
    }
    if nlat == 1 {
        return if plat > source_lats[0] {
            (-1, 0)
        } else {
            (0, 1)
        };
    }

    let nlat_i = nlat as isize;
    // Fast O(1) OpenIFS SUHOX1 P4JP guess:
    let izlat_raw = (p4jp * (FRAC_PI_2 - plat) + 0.75) as isize;
    let izlat = izlat_raw.clamp(1, nlat_i);
    let diff = source_lats[(izlat - 1) as usize] - plat;
    let sign_term = if diff >= 0.0 { 0.5_f64 } else { -0.5_f64 };
    let nint_term = (sign_term - 1.5_f64).round() as isize;
    let ila = izlat + nint_term;
    let kla = ila + 1;
    if kla >= 1 && kla < nlat_i {
        let k0 = (kla - 1) as usize;
        if source_lats[k0] >= plat && plat > source_lats[k0 + 1] {
            return (ila, kla);
        }
    }

    // Exact fallback for regional, non-uniform, or extreme polar latitudes:
    if plat > source_lats[0] {
        return (-1, 0);
    }
    if plat <= source_lats[nlat - 1] {
        return (nlat_i - 1, nlat_i);
    }
    let k0 = bsearch_decreasing_bracket(source_lats, plat, 0, nlat - 2);
    (k0 as isize, (k0 + 1) as isize)
}

/// Compute direct 0-based flat source halo indices for a single target point matching
/// OpenIFS `SUHOX1` (`suhox1.F90`) + `_fpint_wrappers.F90` (`FPSCAX`).
#[inline]
#[allow(clippy::too_many_arguments)]
pub(crate) fn compute_halo_point_rows(
    grid: &SourceRowGrid,
    source_lats: &[f64],
    zlsdepi: &[f64],
    plat: f64,
    plon: f64,
    p4jp: f64,
    kslwide: usize,
    row_lon_pairs: &mut [(usize, usize)],
) {
    let nlat = grid.nlat;
    let islw = kslwide as isize;
    let width = 2 * kslwide;

    // Exact OpenIFS SUHOX1 latitude index with safe clamping at the poles
    let (ila, kla) = suhox1_ila_kla(plat, source_lats, p4jp);

    let zloo = normalize_lon_rad(plon);

    for slot in 1..=width {
        let slot_i = slot as isize;
        // SUHOX1 line 79: KLO(JLEN, JLO) = INT(ZLOO * ZLSDEPI(ILA + (JLO - KSLWIDE)))
        // Clamp polar halo row index into 1..=nlat matching OpenIFS SLEXTPOL
        // (KDGSA <= 0, KLOEN(0) = KLOEN(1)), avoiding the legacy _fpint_wrappers.F90
        // kdgsa=1 out-of-bounds ZLSDEPI(0)/ZLSDEPI(-1) stack read UB.
        let zls_row = (ila + (slot_i - islw)).clamp(1, nlat as isize) as usize;
        let klo = (zloo * zlsdepi[zls_row - 1]) as isize;

        // FPSCAX / _fpint_wrappers.F90 lines 243-247:
        // row = clamp(kla + slot - kslwide, 1, nlat)
        let row = (kla + (slot_i - islw)).clamp(1, nlat as isize) as usize;
        let row0 = row - 1;
        let n = grid.nloen[row0];
        let lon0 = klo.rem_euclid(n as isize) as usize;
        row_lon_pairs[slot - 1] = (row0, lon0);
    }
}

/// Compute OpenIFS `SUHOX1` halo stencil addresses for `FPNEAR` / `FPAVG`.
pub fn suhox1(
    source_spec: &GaussianGridSpec,
    source_lats: &[f64],
    target_lats: &[f64],
    target_lons: &[f64],
    kslwide: usize,
) -> Result<Suhox1Halo> {
    let grid = SourceRowGrid::from(source_spec);
    suhox1_for_grid(&grid, source_lats, target_lats, target_lons, kslwide)
}

/// Compute OpenIFS `SUHOX1` halo stencil addresses for any [`SourceRowGrid`].
///
/// Clamps polar halo latitude rows to `1..=nlat` (matching `SLEXTPOL` boundary
/// extension) rather than reading out-of-bounds `ZLSDEPI` indices, and stores both
/// row-major (`ks0`, for `FPAVG`) and concentric clockwise spiral (`near_order`, for
/// `FPNEAR`) source indices.
pub fn suhox1_for_grid(
    source_grid: &SourceRowGrid,
    source_lats: &[f64],
    target_lats: &[f64],
    target_lons: &[f64],
    kslwide: usize,
) -> Result<Suhox1Halo> {
    if kslwide == 0 {
        return Err(FullposError::InvalidArgument(
            "kslwide must be positive".to_string(),
        ));
    }
    if source_lats.len() != source_grid.nlat {
        return Err(FullposError::dim_mismatch(
            format!("{} source latitudes", source_grid.nlat),
            format!("{} source latitudes", source_lats.len()),
        ));
    }
    if target_lats.len() != target_lons.len() {
        return Err(FullposError::dim_mismatch(
            format!("{} target latitudes", target_lats.len()),
            format!("{} target longitudes", target_lons.len()),
        ));
    }

    let n_targets = target_lats.len();
    let width = 2 * kslwide;
    let stencil_len = width * width;
    let p4jp = (source_grid.nlat as f64) / PI;
    let zlsdepi: Vec<f64> = source_grid
        .nloen
        .iter()
        .map(|&n| (n as f64) / TWO_PI)
        .collect();
    let spiral = fpnear_spiral_coords(kslwide);

    let mut ks0 = vec![0_usize; n_targets * stencil_len];
    let mut near_order = vec![0_usize; n_targets * stencil_len];
    let islw = kslwide as isize;

    let fill_point = |j: usize, ks_out: &mut [usize], near_out: &mut [usize]| {
        let mut pairs = vec![(0_usize, 0_usize); width];
        compute_halo_point_rows(
            source_grid,
            source_lats,
            &zlsdepi,
            target_lats[j],
            target_lons[j],
            p4jp,
            kslwide,
            &mut pairs,
        );
        for jla in 0..width {
            let (row0, lon0) = pairs[jla];
            let n = source_grid.nloen[row0] as isize;
            let off = source_grid.row_offsets[row0];
            for jlo in 0..width {
                let dlon = (jlo as isize + 1) - islw;
                let col = (lon0 as isize + dlon).rem_euclid(n) as usize;
                ks_out[jla * width + jlo] = off + col;
            }
        }
        for (ii, &(jla, jlo)) in spiral.iter().enumerate() {
            near_out[ii] = ks_out[jla * width + jlo];
        }
    };

    par_chunks_mut_2(
        &mut ks0,
        &mut near_order,
        stencil_len * 64,
        should_parallelize(n_targets),
        |start, ks_chunk, near_chunk| {
            let n_pts = ks_chunk.len() / stencil_len;
            let j0 = start / stencil_len;
            for local in 0..n_pts {
                let base = local * stencil_len;
                fill_point(
                    j0 + local,
                    &mut ks_chunk[base..base + stencil_len],
                    &mut near_chunk[base..base + stencil_len],
                );
            }
        },
    );

    Ok(Suhox1Halo {
        n_targets,
        kslwide,
        ks0,
        near_order,
    })
}

/// Authentic OpenIFS CY49R1 `SUHOWLSM` 4-point masked bilinear weights
/// (`extern/fullpos/upstream/arpifs/interpol/suhowlsm.F90`, lines 205–285, `KBINL = 4`, `KLSIM = 3`).
///
/// Given fractional coordinates `(pdlat, pdlo1, pdlo2)` and the 4-corner validity mask
/// `[v1_nw, v2_ne, v3_sw, v4_se]`:
/// - Returns `None` when all 4 corners are invalid/masked.
/// - Returns convex weights in `[0.0, 1.0]` summing to `1.0` with exact `0.0` on invalid
///   corners, reproducing linear fields along any remaining valid row/meridian.
#[inline]
pub fn suhowlsm_bilinear_weights(
    pdlat: f64,
    pdlo1: f64,
    pdlo2: f64,
    valid: [bool; 4],
) -> Option<[f64; 4]> {
    if valid[0] && valid[1] && valid[2] && valid[3] {
        let zcy = 1.0 - pdlat;
        return Some([
            (1.0 - pdlo1) * zcy,
            pdlo1 * zcy,
            (1.0 - pdlo2) * pdlat,
            pdlo2 * pdlat,
        ]);
    }
    if !(valid[0] || valid[1] || valid[2] || valid[3]) {
        return None;
    }

    const ZEPSIL: f64 = 1.0e-5;
    let mut z1 = if valid[0] { 1.0_f64 } else { 0.0_f64 };
    let mut z2 = if valid[1] { 1.0_f64 } else { 0.0_f64 };
    let mut z3 = if valid[2] { 1.0_f64 } else { 0.0_f64 };
    let mut z4 = if valid[3] { 1.0_f64 } else { 0.0_f64 };

    let mut z14 = (z1 + z2).min(1.0);
    let mut z15 = (z3 + z4).min(1.0);
    let z17 = (z14 + z15).min(1.0);

    let i14 = ((z14 + ZEPSIL) as i32) as f64;
    let i15 = ((z15 + ZEPSIL) as i32) as f64;
    let i17 = ((z17 + ZEPSIL) as i32) as f64;

    z1 = 1.0 - i14 * (1.0 - z1);
    z2 = 1.0 - i14 * (1.0 - z2);
    z3 = 1.0 - i15 * (1.0 - z3);
    z4 = 1.0 - i15 * (1.0 - z4);

    z14 = 1.0 - i17 * (1.0 - z14);
    z15 = 1.0 - i17 * (1.0 - z15);

    let zwy = z15 * (1.0 + z14 * (pdlat - 1.0));
    let zcy = 1.0 - zwy;

    let zwxn = z2 * (1.0 + z1 * (pdlo1 - 1.0));
    let zcxn = 1.0 - zwxn;

    let zwxs = z4 * (1.0 + z3 * (pdlo2 - 1.0));
    let zcxs = 1.0 - zwxs;

    let mut w = [
        if valid[0] { zcxn * zcy } else { 0.0 },
        if valid[1] { zwxn * zcy } else { 0.0 },
        if valid[2] { zcxs * zwy } else { 0.0 },
        if valid[3] { zwxs * zwy } else { 0.0 },
    ];
    let zsum = w[0] + w[1] + w[2] + w[3];
    if zsum > 0.0 {
        let inv = 1.0 / zsum;
        w[0] *= inv;
        w[1] *= inv;
        w[2] *= inv;
        w[3] *= inv;
        Some(w)
    } else {
        None
    }
}

/// Build the 16 validity-pattern weight sets for OpenIFS `FPINT4X` (`PWXX(4, 16)`)
/// indexed by `pattern = i1 + 2*i2 + 4*i3 + 8*i4` (`0..16`).
///
/// Slot `0` (all four corners invalid) stays zeroed; slots `1..16` store
/// renormalized bilinear weights for that 4-bit corner validity mask.
#[inline]
pub fn suhowlsm_bilinear_16_patterns(pdlat: f64, pdlo1: f64, pdlo2: f64) -> [[f64; 4]; 16] {
    let mut table = [[0.0_f64; 4]; 16];
    for (pat, slot) in table.iter_mut().enumerate().skip(1) {
        let valid = [
            (pat & 1) != 0,
            (pat & 2) != 0,
            (pat & 4) != 0,
            (pat & 8) != 0,
        ];
        if let Some(w) = suhowlsm_bilinear_weights(pdlat, pdlo1, pdlo2, valid) {
            *slot = w;
        }
    }
    table
}

/// Authentic OpenIFS CY49R1 `SUHOWLSM` 12-point masked bi-quadratic weights
/// (`extern/fullpos/upstream/arpifs/interpol/suhowlsm.F90`, lines 294–487, `KBINL = 12`, `KLSIM = 3`).
///
/// Automatically reduces the Lagrange polynomial degree along each row and meridian when
/// stencil points are masked, zeroes masked weights, and renormalizes so valid weights sum to `1.0`.
/// Returns `None` when all 12 stencil points are invalid/masked.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn suhowlsm_quadratic12_weights(
    zdy: f64,
    zdy10: f64,
    zdy21: f64,
    zdy32: f64,
    pdlo0: f64,
    pdlo1: f64,
    pdlo2: f64,
    pdlo3: f64,
    valid: [bool; 12],
) -> Option<[f64; 12]> {
    if !valid.iter().any(|&v| v) {
        return None;
    }

    const ZEPSIL: f64 = 1.0e-5;
    let mut z = [0.0_f64; 12];
    for k in 0..12 {
        if valid[k] {
            z[k] = 1.0;
        }
    }

    let mut z13 = (z[4] + z[5]).min(1.0);
    let mut z14 = (z[6] + z[0] + z[1] + z[7]).min(1.0);
    let mut z15 = (z[8] + z[2] + z[3] + z[9]).min(1.0);
    let mut z16 = (z[10] + z[11]).min(1.0);
    let z17 = (z13 + z14 + z15 + z16).min(1.0);

    let i13 = ((z13 + ZEPSIL) as i32) as f64;
    let i14 = ((z14 + ZEPSIL) as i32) as f64;
    let i15 = ((z15 + ZEPSIL) as i32) as f64;
    let i16 = ((z16 + ZEPSIL) as i32) as f64;
    let i17 = ((z17 + ZEPSIL) as i32) as f64;

    z[0] = 1.0 - i14 * (1.0 - z[0]);
    z[1] = 1.0 - i14 * (1.0 - z[1]);
    z[2] = 1.0 - i15 * (1.0 - z[2]);
    z[3] = 1.0 - i15 * (1.0 - z[3]);
    z[4] = 1.0 - i13 * (1.0 - z[4]);
    z[5] = 1.0 - i13 * (1.0 - z[5]);
    z[6] = 1.0 - i14 * (1.0 - z[6]);
    z[7] = 1.0 - i14 * (1.0 - z[7]);
    z[8] = 1.0 - i15 * (1.0 - z[8]);
    z[9] = 1.0 - i15 * (1.0 - z[9]);
    z[10] = 1.0 - i16 * (1.0 - z[10]);
    z[11] = 1.0 - i16 * (1.0 - z[11]);

    z13 = 1.0 - i17 * (1.0 - z13);
    z14 = 1.0 - i17 * (1.0 - z14);
    z15 = 1.0 - i17 * (1.0 - z15);
    z16 = 1.0 - i17 * (1.0 - z16);

    // L-polynomial in x-direction; parallel of point 1 (row 1: points 7, 1, 2, 8 -> z[6], z[0], z[1], z[7])
    let zwxn3 = z[7]
        * ((1.0 + z[6] * pdlo1) * (1.0 + z[0] * (pdlo1 - 1.0)) * (1.0 + z[1] * (pdlo1 - 2.0)))
        / ((1.0 + 2.0 * z[6]) * (1.0 + z[0]));
    let zwxn2 = z[1]
        * ((1.0 + z[6] * pdlo1) * (1.0 + z[0] * (pdlo1 - 1.0)) * (1.0 + z[7] * (pdlo1 - 3.0)))
        / ((1.0 + z[6]) * (1.0 - 2.0 * z[7]));
    let zwxn1 = z[0]
        * ((1.0 + z[6] * pdlo1) * (1.0 + z[1] * (pdlo1 - 2.0)) * (1.0 + z[7] * (pdlo1 - 3.0)))
        / ((1.0 - 2.0 * z[1]) * (1.0 - 3.0 * z[7]));
    let zwxn0 = 1.0 - zwxn1 - zwxn2 - zwxn3;

    // L-polynomial in x-direction; parallel of point 3 (row 2: points 9, 3, 4, 10 -> z[8], z[2], z[3], z[9])
    let zwxs3 = z[9]
        * ((1.0 + z[8] * pdlo2) * (1.0 + z[2] * (pdlo2 - 1.0)) * (1.0 + z[3] * (pdlo2 - 2.0)))
        / ((1.0 + 2.0 * z[8]) * (1.0 + z[2]));
    let zwxs2 = z[3]
        * ((1.0 + z[8] * pdlo2) * (1.0 + z[2] * (pdlo2 - 1.0)) * (1.0 + z[9] * (pdlo2 - 3.0)))
        / ((1.0 + z[8]) * (1.0 - 2.0 * z[9]));
    let zwxs1 = z[2]
        * ((1.0 + z[8] * pdlo2) * (1.0 + z[3] * (pdlo2 - 2.0)) * (1.0 + z[9] * (pdlo2 - 3.0)))
        / ((1.0 - 2.0 * z[3]) * (1.0 - 3.0 * z[9]));
    let zwxs0 = 1.0 - zwxs1 - zwxs2 - zwxs3;

    // L-polynomial in y-direction across rows 0, 1, 2, 3 (z13, z14, z15, z16)
    let zwy3 = z16
        * ((1.0 + z13 * (zdy + zdy10 - 1.0))
            * (1.0 + z14 * (zdy - 1.0))
            * (1.0 + z15 * (zdy - zdy21 - 1.0)))
        / ((1.0 + z13 * (zdy10 + zdy21 + zdy32 - 1.0))
            * (1.0 + z14 * (zdy21 + zdy32 - 1.0))
            * (1.0 + z15 * (zdy32 - 1.0)));

    let zwy2 = z15
        * ((1.0 + z13 * (zdy + zdy10 - 1.0))
            * (1.0 + z14 * (zdy - 1.0))
            * (1.0 + z16 * (zdy - zdy21 - zdy32 - 1.0)))
        / ((1.0 + z13 * (zdy10 + zdy21 - 1.0))
            * (1.0 + z14 * (zdy21 - 1.0))
            * (1.0 + z16 * (-zdy32 - 1.0)));

    let zwy1 = z14
        * ((1.0 + z13 * (zdy + zdy10 - 1.0))
            * (1.0 + z15 * (zdy - zdy21 - 1.0))
            * (1.0 + z16 * (zdy - zdy21 - zdy32 - 1.0)))
        / ((1.0 + z13 * (zdy10 - 1.0))
            * (1.0 + z15 * (-zdy21 - 1.0))
            * (1.0 + z16 * (-zdy21 - zdy32 - 1.0)));

    let zwy0 = 1.0 - zwy1 - zwy2 - zwy3;

    // Linear parts for extreme rows 0 and 3
    let zwxnn = z[5] * (1.0 + z[4] * (pdlo0 - 1.0));
    let zcxnn = 1.0 - zwxnn;

    let zwxss = z[11] * (1.0 + z[10] * (pdlo3 - 1.0));
    let zcxss = 1.0 - zwxss;

    let mut w = [
        zwxn1 * zwy1,
        zwxn2 * zwy1,
        zwxs1 * zwy2,
        zwxs2 * zwy2,
        zcxnn * zwy0,
        zwxnn * zwy0,
        zwxn0 * zwy1,
        zwxn3 * zwy1,
        zwxs0 * zwy2,
        zwxs3 * zwy2,
        zcxss * zwy3,
        zwxss * zwy3,
    ];

    let mut zsum = 0.0_f64;
    for k in 0..12 {
        if !valid[k] {
            w[k] = 0.0;
        } else {
            zsum += w[k];
        }
    }
    if zsum.abs() > f64::EPSILON * 10.0 {
        let inv = 1.0 / zsum;
        for wk in &mut w {
            *wk *= inv;
        }
        Some(w)
    } else {
        None
    }
}

// ---------------------------------------------------------------------------
// OpenIFS CY49R1 High-Order Cubic Lagrange (`LASCAW_CLO`/`SUHSLMER`/`LAQMLIMITER`)
// & 2D Tensor-Product WENO (`LAITRI_WENO`/`SUVSLETA`/`LASCAW`)
// ---------------------------------------------------------------------------

/// Verbatim OpenIFS `LAITRI_WENO` `NEDER = 1` (`D1 + D2 + D3`) smoothness-indicator
/// quadratic-form coefficients `ZC(1..3, 1..10)` (`laitri_weno.F90:211-222`).
const WENO_ZC: [[f64; 10]; 3] = [
    // JJ = 1 (central stencil [u1, u2, u3, u4])
    [
        61.0 / 45.0,
        331.0 / 30.0,
        331.0 / 30.0,
        61.0 / 45.0,
        -141.0 / 20.0,
        179.0 / 30.0,
        -293.0 / 180.0,
        -1259.0 / 60.0,
        179.0 / 30.0,
        -141.0 / 20.0,
    ],
    // JJ = 2 (lower/right stencil [u2, u3, u4, u5])
    [
        61.0 / 45.0,
        248.0 / 15.0,
        721.0 / 30.0,
        407.0 / 90.0,
        -553.0 / 60.0,
        103.0 / 10.0,
        -683.0 / 180.0,
        -2309.0 / 60.0,
        439.0 / 30.0,
        -1193.0 / 60.0,
    ],
    // JJ = 3 (upper/left stencil [u0, u1, u2, u3])
    [
        407.0 / 90.0,
        721.0 / 30.0,
        248.0 / 15.0,
        61.0 / 45.0,
        -1193.0 / 60.0,
        439.0 / 30.0,
        -683.0 / 180.0,
        -2309.0 / 60.0,
        103.0 / 10.0,
        -553.0 / 60.0,
    ],
];

/// OpenIFS `LAITRI_WENO` safe denominator floor (`ZEPS_MAX = 100 * eps`, `laitri_weno.F90:179`).
const WENO_EPS_MAX: f64 = 100.0 * f64::EPSILON;

/// Verbatim OpenIFS `LASCAW_CLO` 4-point uniform cubic Lagrange weights for nodes `{-1, 0, 1, 2}`
/// evaluated at `d` (`lascaw_clo.F90:124-126`).
#[inline]
pub(crate) fn cubic_lagrange_uniform_weights(d: f64) -> [f64; 4] {
    let w1 = 0.5 * (d + 1.0) * (d - 1.0) * (d - 2.0);
    let w2 = -0.5 * (d + 1.0) * d * (d - 2.0);
    let w3 = (1.0 / 6.0) * (d + 1.0) * d * (d - 1.0);
    let w0 = 1.0 - w1 - w2 - w3;
    [w0, w1, w2, w3]
}

/// Verbatim OpenIFS `SUHSLMER` / `LASCAW_VINTW` 4-point non-uniform cubic Lagrange weights
/// for strictly monotone nodes `(y0, y1, y2, y3)` evaluated at `y` (`suhslmer.F90:164-173`).
#[inline]
pub(crate) fn cubic_lagrange_nonuniform_weights(
    y: f64,
    y0: f64,
    y1: f64,
    y2: f64,
    y3: f64,
) -> [f64; 4] {
    let d1 = y0 - y1;
    let d2 = y0 - y2;
    let d3 = y0 - y3;
    let d4 = y1 - y2;
    let d5 = y1 - y3;
    let d6 = y2 - y3;

    let ripi1 = -1.0 / (d1 * d4 * d5);
    let ripi2 = 1.0 / (d2 * d4 * d6);
    let ripi3 = -1.0 / (d3 * d5 * d6);

    let g0 = y - y0;
    let g1 = y - y1;
    let g2 = y - y2;
    let g3 = y - y3;

    let w1 = g0 * g2 * g3 * ripi1;
    let w2 = g0 * g1 * g3 * ripi2;
    let w3 = g0 * g1 * g2 * ripi3;
    let w0 = 1.0 - w1 - w2 - w3;
    [w0, w1, w2, w3]
}

/// Compute the 3 overlapping 4-point cubic sub-stencil weight sets and OpenIFS `SUVSLETA`/`LASCAW`
/// ideal linear WENO weights `PCW[0..3]` for 6 strictly monotone nodes `ys = [y0..y5]` at `y in [y2, y3]`.
#[inline]
pub(crate) fn weno_nonuniform_lat_weights(y: f64, ys: [f64; 6]) -> ([[f64; 4]; 3], [f64; 3]) {
    // Sub-stencil 0 (JJ=1, central): [y1, y2, y3, y4]
    let w_central = cubic_lagrange_nonuniform_weights(y, ys[1], ys[2], ys[3], ys[4]);
    // Sub-stencil 1 (JJ=2, lower/south): [y2, y3, y4, y5]
    let w_lower = cubic_lagrange_nonuniform_weights(y, ys[2], ys[3], ys[4], ys[5]);
    // Sub-stencil 2 (JJ=3, upper/north): [y0, y1, y2, y3]
    let w_upper = cubic_lagrange_nonuniform_weights(y, ys[0], ys[1], ys[2], ys[3]);

    // Verbatim OpenIFS SUVSLETA (suvsleta.F90:461-473) + LASCAW (lascaw.F90:948-953)
    let zd1 = ys[0] - ys[4];
    let zd2 = ys[0] - ys[5];
    let zd3 = ys[1] - ys[4];
    let zd4 = ys[1] - ys[5];
    let zd5 = ys[1] - ys[0];

    let gamma3 = 1.0 / (zd1 * zd2);
    let gamma2 = 1.0 / (zd2 * zd4);
    let gamma1 = (1.0 - (zd3 * zd4) / (zd1 * zd2)) / (zd5 * zd4);

    let c1 = gamma1 * (y - ys[0]) * (y - ys[5]);
    let c2 = gamma2 * (y - ys[0]) * (y - ys[1]);
    let c3 = gamma3 * (y - ys[4]) * (y - ys[5]);

    ([w_central, w_lower, w_upper], [c1, c2, c3])
}

/// Evaluate OpenIFS `LAITRI_WENO` smoothness indicator `ZBETA(k)` (`laitri_weno.F90:506-510`)
/// for 4-point sub-stencil `(y0, y1, y2, y3)`.
///
/// Preserves exact left-to-right `(c[i] * y_a) * y_b` evaluation order matching CY49R1
/// Fortran `ZC * Y * Y` so large-offset fields (`T ~ 300 K`, `p ~ 1e5 Pa`) stay bit-exact.
#[inline]
fn weno_smoothness_beta(k: usize, y0: f64, y1: f64, y2: f64, y3: f64) -> f64 {
    let c = &WENO_ZC[k];
    let beta = c[0] * y3 * y3
        + c[1] * y2 * y2
        + c[2] * y1 * y1
        + c[3] * y0 * y0
        + c[4] * y3 * y2
        + c[5] * y3 * y1
        + c[6] * y3 * y0
        + c[7] * y2 * y1
        + c[8] * y2 * y0
        + c[9] * y1 * y0;
    // Preserve NaN (`NaN <= 0.0` is false) instead of IEEE f64::max(0.0) swallowing NaN.
    if beta <= 0.0 {
        0.0
    } else {
        beta
    }
}

/// Combine 3 overlapping cubic sub-stencils via verbatim OpenIFS `LAITRI_WENO` (`laitri_weno.F90:512-540`)
/// with `alpha = 2.0` (`(beta + ZEPS)^2`) and `KQM = 2` monotonicity bound `[min(u2, u3), max(u2, u3)]`.
#[inline]
fn weno_combine(u: [f64; 6], p: [f64; 3], pcw: [f64; 3]) -> f64 {
    let b0 = weno_smoothness_beta(0, u[1], u[2], u[3], u[4]);
    let b1 = weno_smoothness_beta(1, u[2], u[3], u[4], u[5]);
    let b2 = weno_smoothness_beta(2, u[0], u[1], u[2], u[3]);

    let weno_eps = runtime_config::weno_eps();
    let s0 = b0 + weno_eps;
    let s1 = b1 + weno_eps;
    let s2 = b2 + weno_eps;
    let sq0 = s0 * s0;
    let sq1 = s1 * s1;
    let sq2 = s2 * s2;
    let d0 = if sq0 <= WENO_EPS_MAX {
        WENO_EPS_MAX
    } else {
        sq0
    };
    let d1 = if sq1 <= WENO_EPS_MAX {
        WENO_EPS_MAX
    } else {
        sq1
    };
    let d2 = if sq2 <= WENO_EPS_MAX {
        WENO_EPS_MAX
    } else {
        sq2
    };

    let ww0 = pcw[0] / d0;
    let ww1 = pcw[1] / d1;
    let ww2 = pcw[2] / d2;
    let sum_w = ww0 + ww1 + ww2;
    let inv_s = 1.0 / sum_w;
    let w0 = ww0 * inv_s;
    let w1 = ww1 * inv_s;

    let val = w0 * (p[0] - p[2]) + w1 * (p[1] - p[2]) + p[2];
    // OpenIFS LAITRI_WENO KQM = 2 monotonicity safeguard (laitri_weno.F90:535-540)
    let (lo, hi) = if u[2] <= u[3] {
        (u[2], u[3])
    } else {
        (u[3], u[2])
    };
    clamp_nan_preserving(val, lo, hi)
}

/// 1D uniform-spacing OpenIFS `LAITRI_WENO` evaluation on 6 consecutive values `u[0..6]`
/// at fractional coordinate `d in [0, 1]` between `u[2]` and `u[3]`.
///
/// Factors shared shifted-coordinate terms `(d + 2, d + 1, d, d - 1, d - 2, d - 3)` and pair
/// products across the 3 cubic Lagrange sub-stencils (`d`, `d - 1`, `d + 1`) and `LASCAW` `PCW`
/// weights while preserving `<= 1e-15` agreement with unfactored `cubic_lagrange_uniform_weights`.
#[inline]
pub(crate) fn eval_weno_1d_uniform(u: [f64; 6], d: f64) -> f64 {
    let dp2 = d + 2.0;
    let dp1 = d + 1.0;
    let dm1 = d - 1.0;
    let dm2 = d - 2.0;
    let dm3 = d - 3.0;

    let d_dm1 = d * dm1;
    let d_dm2 = d * dm2;
    let dp1_d = dp1 * d;
    let dp1_dm1 = dp1 * dm1;

    // Central stencil [u1, u2, u3, u4] at d
    let wc1 = 0.5 * dp1_dm1 * dm2;
    let wc2 = -0.5 * dp1 * d_dm2;
    let wc3 = (1.0 / 6.0) * dp1 * d_dm1;
    let wc0 = 1.0 - wc1 - wc2 - wc3;

    // Lower/right stencil [u2, u3, u4, u5] at d - 1
    let wl1 = 0.5 * d_dm2 * dm3;
    let wl2 = -0.5 * d_dm1 * dm3;
    let wl3 = (1.0 / 6.0) * d_dm1 * dm2;
    let wl0 = 1.0 - wl1 - wl2 - wl3;

    // Upper/left stencil [u0, u1, u2, u3] at d + 1
    let wu1 = 0.5 * dp2 * d_dm1;
    let wu2 = -0.5 * dp2 * dp1_dm1;
    let wu3 = (1.0 / 6.0) * dp2 * dp1_d;
    let wu0 = 1.0 - wu1 - wu2 - wu3;

    let p0 = wc0 * u[1] + wc1 * u[2] + wc2 * u[3] + wc3 * u[4];
    let p1 = wl0 * u[2] + wl1 * u[3] + wl2 * u[4] + wl3 * u[5];
    let p2 = wu0 * u[0] + wu1 * u[1] + wu2 * u[2] + wu3 * u[3];

    // Verbatim OpenIFS LASCAW regular-mesh PCW (lascaw.F90:937-939)
    let pcw = [-0.10 * dp2 * dm3, 0.05 * dp2 * dp1, 0.05 * dm2 * dm3];
    weno_combine(u, [p0, p1, p2], pcw)
}

/// 1D non-uniform-spacing OpenIFS `LAITRI_WENO` evaluation on 6 values `u[0..6]` using
/// precomputed sub-stencil weights `w_sub` and `pcw` from [`weno_nonuniform_lat_weights`].
#[inline]
pub(crate) fn eval_weno_1d_nonuniform(u: [f64; 6], w_sub: &[[f64; 4]; 3], pcw: &[f64; 3]) -> f64 {
    let p0 = w_sub[0][0] * u[1] + w_sub[0][1] * u[2] + w_sub[0][2] * u[3] + w_sub[0][3] * u[4];
    let p1 = w_sub[1][0] * u[2] + w_sub[1][1] * u[3] + w_sub[1][2] * u[4] + w_sub[1][3] * u[5];
    let p2 = w_sub[2][0] * u[0] + w_sub[2][1] * u[1] + w_sub[2][2] * u[2] + w_sub[2][3] * u[3];
    weno_combine(u, [p0, p1, p2], *pcw)
}

/// Compute direct 16-point bicubic stencil `(indices, weights)` for one target point `(plat, plon)`
/// using `PolarExtendedRows` (`SLEXTPOL` across-pole virtual rows), `LASCAW_CLO`, and `SUHSLMER`.
///
/// Layout: `indices[4 * m + c]` for latitude row `m in 0..4` and longitude slot `c in 0..4`.
/// The 4 inner enclosing cell corners for `LAQMLIMITER` are at positions `5, 6, 9, 10`.
#[inline]
pub(crate) fn compute_cubic_qm_point(
    ext: &PolarExtendedRows,
    plat: f64,
    plon: f64,
    p4jp: f64,
) -> ([u32; 16], [f64; 16]) {
    let v_kla = ext.locate_vkla(plat, p4jp);
    let r = [v_kla - 1, v_kla, v_kla + 1, v_kla + 2];
    let zwy = cubic_lagrange_nonuniform_weights(
        plat,
        ext.vlat[r[0]],
        ext.vlat[r[1]],
        ext.vlat[r[2]],
        ext.vlat[r[3]],
    );
    let zloo_base = normalize_lon_rad(plon);
    let mut indices = [0_u32; 16];
    let mut weights = [0.0_f64; 16];
    for m in 0..4 {
        let vr = r[m];
        let n = ext.nloen[vr];
        let off = ext.row_offsets[vr];
        let zloo = ext.row_zloo(vr, zloo_base);
        let zlo = zloo * ext.zlsdepi[vr];
        let ilo = zlo as usize;
        let d = zlo - (ilo as f64);
        let i1 = ilo % n;
        let i0 = if i1 == 0 { n - 1 } else { i1 - 1 };
        let i2 = if i1 + 1 == n { 0 } else { i1 + 1 };
        let i3 = (i1 + 2) % n;
        let wx = cubic_lagrange_uniform_weights(d);
        let wy = zwy[m];
        let base = 4 * m;
        indices[base] = (off + i0) as u32;
        indices[base + 1] = (off + i1) as u32;
        indices[base + 2] = (off + i2) as u32;
        indices[base + 3] = (off + i3) as u32;
        weights[base] = wx[0] * wy;
        weights[base + 1] = wx[1] * wy;
        weights[base + 2] = wx[2] * wy;
        weights[base + 3] = wx[3] * wy;
    }
    (indices, weights)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn suhox1_ila_kla_handles_regional_and_stretched_grids() {
        // Regional 60°N down to 30°N (1° spacing, nlat = 31)
        let reg_lats: Vec<f64> = (0..31).map(|k| (60.0 - k as f64).to_radians()).collect();
        let p4jp = (reg_lats.len() as f64) / PI;

        // Target at 45°N (exact row 15): 1-based kla = 16, ila = 15
        assert_eq!(
            suhox1_ila_kla(45.0_f64.to_radians(), &reg_lats, p4jp),
            (15, 16)
        );
        // Target at 44.3°N (between row 15 = 45°N and row 16 = 44°N)
        assert_eq!(
            suhox1_ila_kla(44.3_f64.to_radians(), &reg_lats, p4jp),
            (15, 16)
        );
        // North of northernmost row (65°N > 60°N)
        assert_eq!(
            suhox1_ila_kla(65.0_f64.to_radians(), &reg_lats, p4jp),
            (-1, 0)
        );
        // At northernmost row (60°N)
        assert_eq!(
            suhox1_ila_kla(60.0_f64.to_radians(), &reg_lats, p4jp),
            (0, 1)
        );
        // At and south of southernmost row (30°N, 20°N)
        assert_eq!(
            suhox1_ila_kla(30.0_f64.to_radians(), &reg_lats, p4jp),
            (30, 31)
        );
        assert_eq!(
            suhox1_ila_kla(20.0_f64.to_radians(), &reg_lats, p4jp),
            (30, 31)
        );

        // Strongly stretched grid clustered toward North Pole
        let stretched_deg = [89.0_f64, 88.0, 86.0, 82.0, 74.0, 58.0, 26.0, -30.0, -85.0];
        let stretched_lats: Vec<f64> = stretched_deg.iter().map(|d| d.to_radians()).collect();
        let p4jp_s = (stretched_lats.len() as f64) / PI;
        for (k0, pair) in stretched_lats.windows(2).enumerate() {
            let mid = 0.5 * (pair[0] + pair[1]);
            assert_eq!(
                suhox1_ila_kla(mid, &stretched_lats, p4jp_s),
                (k0 as isize, (k0 + 1) as isize)
            );
        }

        // Verify suhox1_for_grid maps regional rows to exact latitude bands
        let grid = SourceRowGrid::from_nloen(vec![36; reg_lats.len()]).unwrap();
        let t_lats = [45.0_f64.to_radians(), 35.0_f64.to_radians()];
        let t_lons = [0.0, 0.0];
        let halo = suhox1_for_grid(&grid, &reg_lats, &t_lats, &t_lons, 1).unwrap();
        // kslwide=1 -> first near_order entry is row0 = kla - 1, lon0 = 0
        assert_eq!(halo.near_order[0], 15 * 36);
        assert_eq!(halo.near_order[4], 25 * 36);
    }

    #[test]
    fn weno_1d_and_smoothness_propagate_nan_without_panic() {
        for k in 0..3 {
            assert!(weno_smoothness_beta(k, f64::NAN, 280.0, 280.0, 280.0).is_nan());
            assert!(weno_smoothness_beta(k, 280.0, f64::NAN, 280.0, 280.0).is_nan());
        }

        // Single NaN in every stencil slot, 2 adjacent NaNs in [2, 3], and all-NaN
        for pos in 0..6 {
            let mut u = [280.0_f64; 6];
            u[pos] = f64::NAN;
            assert!(eval_weno_1d_uniform(u, 0.35).is_nan());
            assert!(eval_weno_1d_uniform(u, 0.0).is_nan());
        }
        let u_pair = [280.0, 280.0, f64::NAN, f64::NAN, 280.0, 280.0];
        assert!(eval_weno_1d_uniform(u_pair, 0.5).is_nan());
        assert!(eval_weno_1d_uniform([f64::NAN; 6], 0.5).is_nan());

        // Finite values continue to clamp cleanly
        assert_eq!(clamp_nan_preserving(295.0, 280.0, 290.0), 290.0);
        assert!(clamp_nan_preserving(285.0, f64::NAN, f64::NAN).is_nan());
        assert!(clamp_nan_preserving(285.0, 290.0, 280.0).is_nan());
    }
}
