//! OpenIFS `SUHOW1` / `SUHOW2` / `SUHOX1` stencil geometry and interpolation weight setup.
//!
//! Reference upstream routines:
//! - `extern/fullpos/upstream/arpifs/interpol/suhow1.F90`
//! - `extern/fullpos/upstream/arpifs/interpol/suhow2.F90`
//! - `extern/fullpos/upstream/arpifs/interpol/suhox1.F90`
//! - `legacy/src/_fpint_wrappers.F90`

use fullpos_core::{FullposError, GaussianGridSpec, Result};

/// Interpolation method corresponding to OpenIFS FULLPOS horizontal kernels.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum InterpolationMethod {
    /// 4-point bilinear interpolation (`KBINL = 4`, OpenIFS `FPINT4`).
    Bilinear,
    /// 12-point bi-quadratic interpolation (`KBINL = 12`, OpenIFS `FPINT12`).
    Quadratic12,
    /// Nearest-neighbour halo interpolation (OpenIFS `FPNEAR`).
    Nearest,
    /// Halo average interpolation (OpenIFS `FPAVG`).
    Average,
}

impl InterpolationMethod {
    /// Parse a regular interpolation method string (`"bilinear"`, `"fpint4"`, `"quadratic12"`, `"fpint12"`).
    pub fn parse_regular(method: &str) -> Result<Self> {
        match method {
            "bilinear" | "fpint4" => Ok(Self::Bilinear),
            "quadratic12" | "fpint12" => Ok(Self::Quadratic12),
            _ => Err(FullposError::InvalidArgument(format!(
                "method must be 'bilinear'/'fpint4' or 'quadratic12'/'fpint12', got '{method}'"
            ))),
        }
    }

    /// Parse a halo interpolation method string (`"nearest"`, `"fpnear"`, `"average"`, `"fpavg"`).
    pub fn parse_halo(method: &str) -> Result<Self> {
        match method {
            "nearest" | "fpnear" => Ok(Self::Nearest),
            "average" | "fpavg" => Ok(Self::Average),
            _ => Err(FullposError::InvalidArgument(format!(
                "method must be 'nearest'/'fpnear' or 'average'/'fpavg', got '{method}'"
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

/// Precomputed stencil addresses and weights produced by OpenIFS `SUHOW1`.
#[derive(Debug, Clone)]
pub struct Suhow1Weights {
    /// Number of target points (`KPROMA`).
    pub n_targets: usize,
    /// Number of points in stencil (`4` for `FPINT4`, `12` for `FPINT12`).
    pub kbinl: usize,
    /// Source stencil base row addresses (`KL0`, flattened).
    pub kl0: Vec<usize>,
    /// Primary interpolation weights (`PWXX`, 4 or 12 per target point).
    pub weights: Vec<f64>,
    /// Mask/box classification per target point (`KBOX`).
    pub kbox: Vec<i32>,
}

/// Mask-adjusted interpolation weights produced by OpenIFS `SUHOW2`.
#[derive(Debug, Clone)]
pub struct Suhow2Weights {
    /// Number of target points.
    pub n_targets: usize,
    /// Adjusted 12-point (or 4-point) weights after land-sea / validity mask renormalization (`PWXY`).
    pub masked_weights: Vec<f64>,
}

/// Precomputed halo address table produced by OpenIFS `SUHOX1`.
#[derive(Debug, Clone)]
pub struct Suhox1Halo {
    /// Number of target points.
    pub n_targets: usize,
    /// Halo half-width (`KSLWIDE`), giving `2 * kslwide` rows/columns in stencil.
    pub kslwide: usize,
    /// Flattened halo stencil indices (`KS0`).
    pub ks0: Vec<usize>,
}

/// Compute OpenIFS `SUHOW1` stencil addresses and horizontal interpolation weights.
///
/// Maps `(target_lats, target_lons)` (in radians, matching OpenIFS `SUHOW1` and `_ectrans.c`) onto
/// a global Gaussian source grid described by `source_spec` and `source_lats` (in radians).
pub fn suhow1(
    _source_spec: &GaussianGridSpec,
    _source_lats: &[f64],
    _target_lats: &[f64],
    _target_lons: &[f64],
    _method: InterpolationMethod,
) -> Result<Suhow1Weights> {
    Err(FullposError::not_implemented(
        "fullpos-horizontal::suhow1",
        "Phase 2 horizontal interpolation worker (OpenIFS SUHOW1)",
    ))
}

/// Compute OpenIFS `SUHOW2` mask-adjusted weights from `SUHOW1` geometry and source masks.
pub fn suhow2(_base: &Suhow1Weights, _source_mask: &[f64]) -> Result<Suhow2Weights> {
    Err(FullposError::not_implemented(
        "fullpos-horizontal::suhow2",
        "Phase 2 horizontal interpolation worker (OpenIFS SUHOW2)",
    ))
}

/// Compute OpenIFS `SUHOX1` halo stencil addresses for `FPNEAR` / `FPAVG`.
pub fn suhox1(
    _source_spec: &GaussianGridSpec,
    _source_lats: &[f64],
    _target_lats: &[f64],
    _target_lons: &[f64],
    _kslwide: usize,
) -> Result<Suhox1Halo> {
    Err(FullposError::not_implemented(
        "fullpos-horizontal::suhox1",
        "Phase 2 horizontal interpolation worker (OpenIFS SUHOX1)",
    ))
}
