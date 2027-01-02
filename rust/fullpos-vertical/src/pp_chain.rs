//! OpenIFS CY49R1 FULLPOS vertical post-processing interpolation chain (`PP*` routines):
//! `PPINIT`, `PPFLEV`, `PPINTP`, `PPITPQ`, `PPSTA`, `PPQ`, `PPUV`, `PPT`, `PPT_OLD`,
//! `PP2DINT`, `PPGEOP`, `PPPMER`, and `ISRCHFLT`.
//!
//! Reference upstream routines:
//! - `extern/fullpos/upstream/arpifs/pp_obs/ppinit.F90`
//! - `extern/fullpos/upstream/arpifs/pp_obs/ppflev.F90`
//! - `extern/fullpos/upstream/arpifs/pp_obs/ppintp.F90`
//! - `extern/fullpos/upstream/arpifs/pp_obs/ppitpq.F90`
//! - `extern/fullpos/upstream/arpifs/pp_obs/ppsta.F90`
//! - `extern/fullpos/upstream/arpifs/pp_obs/ppq.F90`
//! - `extern/fullpos/upstream/arpifs/pp_obs/ppuv.F90`
//! - `extern/fullpos/upstream/arpifs/pp_obs/ppt.F90`
//! - `extern/fullpos/upstream/arpifs/pp_obs/ppt_old.F90`
//! - `extern/fullpos/upstream/arpifs/pp_obs/pp2dint.F90`
//! - `extern/fullpos/upstream/arpifs/pp_obs/ppgeop.F90`
//! - `extern/fullpos/upstream/arpifs/pp_obs/pppmer.F90`
//! - `extern/fullpos/upstream/ifsaux/support/isrchflt.F`

use fullpos_core::constants::{
    ES_TRIPLE_POINT, RD, RDTDZ1, RDTDZ2, RDTDZ3, RDTDZ4, RDTDZ5, RDTDZ6, RDTDZ7, RDTDZ8, RDTDZ9,
    RG, RPSUR, RTABOV, RTMEPO, RTMES2, RTMESO, RTSTPO, RTSTR2, RTSTRA, RTSUR, RTT, RTTROP, RV,
    RZABOV, RZMEPO, RZMES2, RZMESO, RZSTPO, RZSTR2, RZSTRA, RZTROP,
};
use fullpos_core::streaming::{eval_gphpre_layer_fast, try_par_chunks_mut, try_par_chunks_mut_2};
use fullpos_core::thermo::saturation_vapor_pressure_tetens;
use fullpos_core::{FullposError, FullposFloat, Result, PAR_WORK_THRESHOLD};

use crate::constants::{
    resolve_custom_thermo, CustomThermo, ThermoConstSource, ThermodynamicConstants,
};
use crate::fast_math::{fast_exp_f64, fast_ln_f64, saturation_vapor_pressure_scaled};
use crate::hydrostatic::{
    compute_pp_pressures_col_with_prefix, gpgeo_col, gphpre_col_with_prefix, validate_hybrid_ab,
    HybridTopPrefix, LN_TOP_FLOOR,
};
use crate::stream_state::{
    copy_ordered_f64, orient_hybrid_ab, prepare_hybrid_geom_tolerant_checked,
};
use crate::targets::is_identity_hybrid_grid;

/// Tunable OpenIFS CY49R1 vertical post-processing extrapolation parameters shared across
/// `PPT`, `PPGEOP`, `PPPMER`, `PPLTW`, and `FPPS`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PpExtrapConfig {
    /// `PPT` surface temperature plateau cap above 2000 m orography \[K\] (`298.0`).
    pub ppt_t_plateau_k: f64,
    /// `PPT` lower orography height threshold for surface temperature plateau \[m\] (`2000.0`).
    pub ppt_orog_low_m: f64,
    /// `PPT` upper orography height threshold for full surface plateau weighting \[m\] (`2500.0`).
    pub ppt_orog_high_m: f64,
    /// `PPGEOP`/`PPPMER` upper threshold for surface temperature clamping \[K\] (`290.5`).
    pub ppgeop_t_max_k: f64,
    /// `PPGEOP`/`PPPMER` lower threshold for surface temperature clamping \[K\] (`255.0`).
    pub ppgeop_t_min_k: f64,
    /// ICAO QNH reference sea-level temperature `ZT0` \[K\] (`288.15`).
    pub qnh_t0_k: f64,
    /// Reference extrapolation height `HEXTRAP` for `PPLTW`/`FPPS` \[m\] (`150.0`).
    pub hextrap_m: f64,
}

impl Default for PpExtrapConfig {
    #[inline]
    fn default() -> Self {
        Self {
            ppt_t_plateau_k: 298.0,
            ppt_orog_low_m: 2000.0,
            ppt_orog_high_m: 2500.0,
            ppgeop_t_max_k: 290.5,
            ppgeop_t_min_k: 255.0,
            qnh_t0_k: 288.15,
            hextrap_m: 150.0,
        }
    }
}

impl PpExtrapConfig {
    /// Validate that all extrapolation thresholds are finite and ordered.
    pub fn validate(&self) -> Result<()> {
        for (name, val) in [
            ("ppt_t_plateau_k", self.ppt_t_plateau_k),
            ("ppgeop_t_max_k", self.ppgeop_t_max_k),
            ("ppgeop_t_min_k", self.ppgeop_t_min_k),
            ("qnh_t0_k", self.qnh_t0_k),
        ] {
            if !val.is_finite() || val <= 0.0 {
                return Err(FullposError::InvalidArgument(format!(
                    "PpExtrapConfig::{name} must be positive and finite, got {val}"
                )));
            }
        }
        if self.ppgeop_t_max_k < self.ppgeop_t_min_k {
            return Err(FullposError::InvalidArgument(format!(
                "PpExtrapConfig::ppgeop_t_max_k ({}) must be >= ppgeop_t_min_k ({})",
                self.ppgeop_t_max_k, self.ppgeop_t_min_k
            )));
        }
        if !self.ppt_orog_low_m.is_finite() || self.ppt_orog_low_m < 0.0 {
            return Err(FullposError::InvalidArgument(format!(
                "PpExtrapConfig::ppt_orog_low_m must be finite and non-negative, got {}",
                self.ppt_orog_low_m
            )));
        }
        if !self.ppt_orog_high_m.is_finite() || self.ppt_orog_high_m <= self.ppt_orog_low_m {
            return Err(FullposError::InvalidArgument(format!(
                "PpExtrapConfig::ppt_orog_high_m ({}) must be finite and > ppt_orog_low_m ({})",
                self.ppt_orog_high_m, self.ppt_orog_low_m
            )));
        }
        if !self.hextrap_m.is_finite() || self.hextrap_m < 0.0 {
            return Err(FullposError::InvalidArgument(format!(
                "PpExtrapConfig::hextrap_m must be finite and non-negative, got {}",
                self.hextrap_m
            )));
        }
        Ok(())
    }
}

/// Type-erased read-only float slice (`f32` or `f64`) at kernel boundaries so Rayon tile kernels
/// compile once for `f64` instead of monomorphizing across `T = f32 / f64`.
#[derive(Clone, Copy)]
pub(crate) enum FloatSlice<'a> {
    F32(&'a [f32]),
    F64(&'a [f64]),
}

impl<'a> FloatSlice<'a> {
    #[inline]
    pub(crate) fn from_slice<T: FullposFloat>(slice: &'a [T]) -> Self {
        Self::from_ref(T::as_float_slice(slice))
    }

    #[inline]
    pub(crate) fn from_ref(slice: fullpos_core::FloatSliceRef<'a>) -> Self {
        match slice {
            fullpos_core::FloatSliceRef::F32(s) => Self::F32(s),
            fullpos_core::FloatSliceRef::F64(s) => Self::F64(s),
        }
    }

    #[inline]
    pub(crate) fn len(self) -> usize {
        match self {
            Self::F32(s) => s.len(),
            Self::F64(s) => s.len(),
        }
    }

    #[inline]
    pub(crate) fn is_f32(self) -> bool {
        matches!(self, Self::F32(_))
    }

    #[inline]
    pub(crate) fn get_f64(self, idx: usize) -> f64 {
        match self {
            Self::F32(s) => f64::from(s[idx]),
            Self::F64(s) => s[idx],
        }
    }

    /// Borrow `&[f64]` zero-copy when `F64`, or widen `range` into `scratch[..len]` when `F32`.
    #[inline]
    pub(crate) fn read_f64<'s>(
        self,
        range: std::ops::Range<usize>,
        scratch: &'s mut [f64],
    ) -> &'s [f64]
    where
        'a: 's,
    {
        match self {
            Self::F64(s) => &s[range],
            Self::F32(s) => {
                let src = &s[range];
                let dst = &mut scratch[..src.len()];
                for (d, &v) in dst.iter_mut().zip(src.iter()) {
                    *d = f64::from(v);
                }
                dst
            }
        }
    }

    pub(crate) fn to_out_buf(self) -> FloatOutBuf {
        match self {
            Self::F32(s) => FloatOutBuf::F32(s.to_vec()),
            Self::F64(s) => FloatOutBuf::F64(s.to_vec()),
        }
    }
}

pub(crate) enum FloatOutBuf {
    F32(Vec<f32>),
    F64(Vec<f64>),
}

pub(crate) enum FloatOutSlice<'a> {
    F32(&'a mut [f32]),
    F64(&'a mut [f64]),
}

impl FloatOutBuf {
    pub(crate) fn zeros(len: usize, is_f32: bool) -> Self {
        if is_f32 {
            Self::F32(vec![0.0_f32; len])
        } else {
            Self::F64(vec![0.0_f64; len])
        }
    }

    pub(crate) fn into_vec<T: FullposFloat>(self) -> Result<Vec<T>> {
        let mut out = Vec::<T>::new();
        let out_any: &mut dyn std::any::Any = &mut out;
        match self {
            Self::F32(v) => {
                let dst = out_any.downcast_mut::<Vec<f32>>().ok_or_else(|| {
                    FullposError::InvalidArgument("FloatOutBuf::F32 downcast mismatch".to_string())
                })?;
                *dst = v;
            }
            Self::F64(v) => {
                let dst = out_any.downcast_mut::<Vec<f64>>().ok_or_else(|| {
                    FullposError::InvalidArgument("FloatOutBuf::F64 downcast mismatch".to_string())
                })?;
                *dst = v;
            }
        }
        Ok(out)
    }

    pub(crate) fn as_mut_slice(&mut self) -> FloatOutSlice<'_> {
        match self {
            Self::F32(v) => FloatOutSlice::F32(v.as_mut_slice()),
            Self::F64(v) => FloatOutSlice::F64(v.as_mut_slice()),
        }
    }

    pub(crate) fn for_each_chunk_mut(
        &mut self,
        chunk_elems: usize,
        par: bool,
        f: impl Fn(usize, FloatOutSlice<'_>) -> Result<()> + Sync,
    ) -> Result<()> {
        match self {
            Self::F32(v) => {
                if par {
                    try_par_chunks_mut(v, chunk_elems, true, |start, c| {
                        f(start / chunk_elems, FloatOutSlice::F32(c))
                    })
                } else {
                    f(0, FloatOutSlice::F32(v))
                }
            }
            Self::F64(v) => {
                if par {
                    try_par_chunks_mut(v, chunk_elems, true, |start, c| {
                        f(start / chunk_elems, FloatOutSlice::F64(c))
                    })
                } else {
                    f(0, FloatOutSlice::F64(v))
                }
            }
        }
    }

    pub(crate) fn for_each_pair_chunk_mut(
        u: &mut Self,
        v: &mut Self,
        chunk_elems: usize,
        par: bool,
        f: impl Fn(usize, FloatOutSlice<'_>, FloatOutSlice<'_>) -> Result<()> + Sync,
    ) -> Result<()> {
        match (u, v) {
            (Self::F32(uo), Self::F32(vo)) => {
                if par {
                    try_par_chunks_mut_2(uo, vo, chunk_elems, true, |start, uc, vc| {
                        f(
                            start / chunk_elems,
                            FloatOutSlice::F32(uc),
                            FloatOutSlice::F32(vc),
                        )
                    })
                } else {
                    f(0, FloatOutSlice::F32(uo), FloatOutSlice::F32(vo))
                }
            }
            (Self::F64(uo), Self::F64(vo)) => {
                if par {
                    try_par_chunks_mut_2(uo, vo, chunk_elems, true, |start, uc, vc| {
                        f(
                            start / chunk_elems,
                            FloatOutSlice::F64(uc),
                            FloatOutSlice::F64(vc),
                        )
                    })
                } else {
                    f(0, FloatOutSlice::F64(uo), FloatOutSlice::F64(vo))
                }
            }
            _ => unreachable!("mismatched FloatOutBuf variants"),
        }
    }
}

impl FloatOutSlice<'_> {
    #[inline]
    pub(crate) fn len(&self) -> usize {
        match self {
            Self::F32(s) => s.len(),
            Self::F64(s) => s.len(),
        }
    }

    #[inline]
    pub(crate) fn write_f64(&mut self, range: std::ops::Range<usize>, src: &[f64]) {
        match self {
            Self::F64(d) => d[range].copy_from_slice(src),
            Self::F32(d) => {
                for (dst, &val) in d[range].iter_mut().zip(src.iter()) {
                    *dst = val as f32;
                }
            }
        }
    }
}

/// Authentic ECMWF OpenIFS CY49R1 `YOETHF` / `fcttre.func.h` `FOEEWM(T)`:
/// `R2ES * (FOEALFA(T) * exp(R3LES*(T-RTT)/(T-R4LES)) + (1 - FOEALFA(T)) * exp(R3IES*(T-RTT)/(T-R4IES)))`
/// where `R2ES = 611.21 * RD / RV` (`suethf.F90`, matching `fpsaturcap.F90` & `gprh.F90`).
///
/// Short-circuits unused liquid/ice `exp()` outside the mixed-phase band `(RTT - 23 K, RTT)` with
/// `0.0` ULP loss, and uses inlineable `<= 1 ULP` [`fast_exp_f64`].
#[inline]
pub(crate) fn foeewm_cy49r1_with_tc(t: f64, tc: CustomThermo) -> f64 {
    saturation_vapor_pressure_tetens(
        t,
        tc.t_ref(),
        tc.r2es(),
        false,
        tc.r3les(),
        tc.r4les(),
        tc.r3ies(),
        tc.r4ies(),
        tc.rtice_offset(),
        tc.inv_rtice_span(),
    )
}

#[inline]
#[allow(dead_code)]
pub(crate) fn foeewm_cy49r1(t: f64) -> f64 {
    saturation_vapor_pressure_scaled(t, RTT, ES_TRIPLE_POINT * RD / RV, false)
}

pub use fullpos_core::streaming::should_parallelize;

/// Fortran `SIGN(a, b)`: returns `|a|` with the sign of `b` (treating `+0.0` as positive).
#[inline]
pub(crate) fn fortran_sign(a: f64, b: f64) -> f64 {
    if b < 0.0 {
        -a.abs()
    } else {
        a.abs()
    }
}

/// Precomputed vertical pressure coordinate tables produced by OpenIFS `PPINIT`.
#[derive(Debug, Clone)]
pub struct PpInitState {
    /// Number of columns (`KPROMA`).
    pub ncol: usize,
    /// Number of model levels (`KFLEV`).
    pub nlev: usize,
    /// Half-level pressures `(ncol, nlev + 1)` (`PRXP(:, 0..=KFLEV, 1)`).
    pub presh: Vec<f64>,
    /// Full-level pressures `(ncol, nlev)` (`PRXP(:, 1..=KFLEV, 2)`).
    pub presf: Vec<f64>,
    /// `ln(PRESH)` `(ncol, nlev + 1)` with entry `0` set to `ln(0.1)` (`PRXP(:, 0..=KFLEV, 3)`).
    pub ln_presh: Vec<f64>,
    /// `ln(PRESF)` `(ncol, nlev)` (`PRXP(:, 1..=KFLEV, 4)`).
    pub ln_presf: Vec<f64>,
    /// `PRXPD(:, 0..KFLEV, 1)`: `1 / (presh[k+1] - presh[k])`.
    pub inv_dp_h: Vec<f64>,
    /// `PRXPD(:, 0..KFLEV, 2)`: `1 / (presf[k+1] - presf[k])` (with `presf[0] = 0.1`).
    pub inv_dp_f: Vec<f64>,
    /// `PRXPD(:, 0..KFLEV, 3)`: `1 / (ln_presh[k+1] - ln_presh[k])`.
    pub inv_dlnp_h: Vec<f64>,
    /// `PRXPD(:, 0..KFLEV, 4)`: `1 / (ln_presf[k+1] - ln_presf[k])` (with `ln_presf[0] = ln(0.1)`).
    pub inv_dlnp_f: Vec<f64>,
}

/// Per-column `PPINIT` coordinate tables (zero cross-column allocation for parallel kernels).
#[derive(Debug, Clone)]
pub(crate) struct PpColTables {
    pub nlev: usize,
    pub presh: Vec<f64>,      // len = nlev + 1  (PRXP(:, 0..=nlev, 1))
    pub presf_ext: Vec<f64>,  // len = nlev + 1  (PRXP(:, 0..=nlev, 2), index 0 = 0.1)
    pub ln_presh: Vec<f64>,   // len = nlev + 1  (PRXP(:, 0..=nlev, 3), index 0 = ln(0.1))
    pub ln_presf: Vec<f64>,   // len = nlev + 1  (PRXP(:, 0..=nlev, 4), index 0 = ln(0.1))
    pub inv_dp_h: Vec<f64>,   // len = nlev      (PRXPD(:, 0..nlev, 1))
    pub inv_dp_f: Vec<f64>,   // len = nlev      (PRXPD(:, 0..nlev, 2))
    pub inv_dlnp_h: Vec<f64>, // len = nlev      (PRXPD(:, 0..nlev, 3))
    pub inv_dlnp_f: Vec<f64>, // len = nlev      (PRXPD(:, 0..nlev, 4))
}

impl PpColTables {
    pub(crate) fn new(nlev: usize) -> Self {
        Self {
            nlev,
            presh: vec![0.0; nlev + 1],
            presf_ext: vec![0.0; nlev + 1],
            ln_presh: vec![0.0; nlev + 1],
            ln_presf: vec![0.0; nlev + 1],
            inv_dp_h: vec![0.0; nlev],
            inv_dp_f: vec![0.0; nlev],
            inv_dlnp_h: vec![0.0; nlev],
            inv_dlnp_f: vec![0.0; nlev],
        }
    }

    /// Populate from half-level `presh` (`nlev + 1`) and full-level `presf` (`nlev`),
    /// mirroring `ppinit.F90` lines 87-112 bit-for-bit.
    #[allow(dead_code)]
    pub(crate) fn fill_from_pressures(&mut self, presh: &[f64], presf: &[f64]) {
        let nlev = self.nlev;
        self.presh[0] = presh[0];
        self.presf_ext[0] = 0.1;
        self.ln_presh[0] = LN_TOP_FLOOR;
        self.ln_presf[0] = LN_TOP_FLOOR;

        for k in 1..=nlev {
            self.presh[k] = presh[k];
            self.presf_ext[k] = presf[k - 1];
            self.ln_presh[k] = presh[k].ln();
            self.ln_presf[k] = presf[k - 1].ln();
        }

        for k in 0..nlev {
            self.inv_dp_h[k] = 1.0 / (self.presh[k + 1] - self.presh[k]);
            self.inv_dp_f[k] = 1.0 / (self.presf_ext[k + 1] - self.presf_ext[k]);
            self.inv_dlnp_h[k] = 1.0 / (self.ln_presh[k + 1] - self.ln_presh[k]);
            self.inv_dlnp_f[k] = 1.0 / (self.ln_presf[k + 1] - self.ln_presf[k]);
        }
    }

    /// Populate from `GPHPRE` outputs `(presh, presf, lnpr)`, reconstructing `ln_presh` via
    /// `ln_presh[k + 1] = ln_presh[k] + lnpr[k]` (eliminating `nlev - 1` redundant `presh.ln()`
    /// calls per column) and skipping unused half-level reciprocal tables (`inv_dp_h`, `inv_dlnp_h`)
    /// when `need_half_inv == false`.
    #[allow(dead_code)]
    pub(crate) fn fill_from_gphpre_full(
        &mut self,
        presh: &[f64],
        presf: &[f64],
        lnpr: &[f64],
        need_half_inv: bool,
    ) {
        let nlev = self.nlev;
        self.presh[..=nlev].copy_from_slice(&presh[..=nlev]);
        self.presf_ext[0] = 0.1;
        self.presf_ext[1..=nlev].copy_from_slice(&presf[..nlev]);
        self.ln_presh[0] = LN_TOP_FLOOR;
        self.ln_presf[0] = LN_TOP_FLOOR;

        if nlev >= 1 {
            self.ln_presh[1] = presh[1].ln();
            self.ln_presf[1] = presf[0].ln();
            for k in 1..nlev {
                self.ln_presh[k + 1] = self.ln_presh[k] + lnpr[k];
                self.ln_presf[k + 1] = presf[k].ln();
            }
        }

        for k in 0..nlev {
            self.inv_dp_f[k] = 1.0 / (self.presf_ext[k + 1] - self.presf_ext[k]);
            self.inv_dlnp_f[k] = 1.0 / (self.ln_presf[k + 1] - self.ln_presf[k]);
        }
        if need_half_inv {
            for k in 0..nlev {
                self.inv_dp_h[k] = 1.0 / (self.presh[k + 1] - self.presh[k]);
                self.inv_dlnp_h[k] = 1.0 / (self.ln_presh[k + 1] - self.ln_presh[k]);
            }
        }
    }

    /// Populate from `GPHPRE` outputs reusing precomputed [`HybridTopPrefix`] for `0..n_pure_p`
    /// and reconstructing `ln_presh[k + 1] = ln_presh[k] + lnpr[k]` for `k >= n_pure_p`
    /// (zero per-column `presh.ln()` calls when `n_pure_p > 0`).
    pub(crate) fn fill_from_gphpre_with_prefix(
        &mut self,
        presh: &[f64],
        presf: &[f64],
        lnpr: &[f64],
        prefix: &HybridTopPrefix,
        need_half_inv: bool,
    ) {
        let m = prefix.n_pure_p;
        if m == 0 {
            self.fill_from_gphpre_full(presh, presf, lnpr, need_half_inv);
            return;
        }
        let nlev = self.nlev;
        self.presh[..=nlev].copy_from_slice(&presh[..=nlev]);
        self.presf_ext[0] = 0.1;
        self.presf_ext[1..=nlev].copy_from_slice(&presf[..nlev]);

        self.ln_presh[..=m].copy_from_slice(&prefix.ln_presh);
        self.ln_presf[..=m].copy_from_slice(&prefix.ln_presf);
        self.inv_dp_f[..m].copy_from_slice(&prefix.inv_dp_f);
        self.inv_dlnp_f[..m].copy_from_slice(&prefix.inv_dlnp_f);

        for k in m..nlev {
            self.ln_presh[k + 1] = self.ln_presh[k] + lnpr[k];
            self.ln_presf[k + 1] = presf[k].ln();
            self.inv_dp_f[k] = 1.0 / (self.presf_ext[k + 1] - self.presf_ext[k]);
            self.inv_dlnp_f[k] = 1.0 / (self.ln_presf[k + 1] - self.ln_presf[k]);
        }
        if need_half_inv {
            self.inv_dp_h[..m].copy_from_slice(&prefix.inv_dp_h);
            self.inv_dlnp_h[..m].copy_from_slice(&prefix.inv_dlnp_h);
            for k in m..nlev {
                self.inv_dp_h[k] = 1.0 / (self.presh[k + 1] - self.presh[k]);
                self.inv_dlnp_h[k] = 1.0 / (self.ln_presh[k + 1] - self.ln_presh[k]);
            }
        }
    }

    /// Populate all full-level channels (`presf_ext`, `ln_presh`, `ln_presf`, `inv_dp_f`,
    /// `inv_dlnp_f`, plus optional half-level reciprocals) copying pure-pressure levels `0..n_pure_p`
    /// from [`HybridTopPrefix`] (bit-for-bit identical to [`Self::fill_from_pressures`], used by `APACHE`).
    pub(crate) fn fill_full_with_prefix(
        &mut self,
        presh: &[f64],
        presf: &[f64],
        prefix: &HybridTopPrefix,
        need_half_inv: bool,
    ) {
        let nlev = self.nlev;
        let m = prefix.n_pure_p;
        self.presh[..=nlev].copy_from_slice(&presh[..=nlev]);
        self.presf_ext[0] = 0.1;
        self.presf_ext[1..=nlev].copy_from_slice(&presf[..nlev]);

        if m > 0 {
            self.ln_presh[..=m].copy_from_slice(&prefix.ln_presh);
            self.ln_presf[..=m].copy_from_slice(&prefix.ln_presf);
            self.inv_dp_f[..m].copy_from_slice(&prefix.inv_dp_f);
            self.inv_dlnp_f[..m].copy_from_slice(&prefix.inv_dlnp_f);
        } else {
            self.ln_presh[0] = LN_TOP_FLOOR;
            self.ln_presf[0] = LN_TOP_FLOOR;
        }
        for k in m..nlev {
            self.ln_presh[k + 1] = presh[k + 1].ln();
            self.ln_presf[k + 1] = presf[k].ln();
            self.inv_dp_f[k] = 1.0 / (self.presf_ext[k + 1] - self.presf_ext[k]);
            self.inv_dlnp_f[k] = 1.0 / (self.ln_presf[k + 1] - self.ln_presf[k]);
        }
        if need_half_inv {
            if m > 0 {
                self.inv_dp_h[..m].copy_from_slice(&prefix.inv_dp_h);
                self.inv_dlnp_h[..m].copy_from_slice(&prefix.inv_dlnp_h);
            }
            for k in m..nlev {
                self.inv_dp_h[k] = 1.0 / (self.presh[k + 1] - self.presh[k]);
                self.inv_dlnp_h[k] = 1.0 / (self.ln_presh[k + 1] - self.ln_presh[k]);
            }
        }
    }

    /// Populate only the active bottom suffix `k_src_start..nlev` of full-level tables using
    /// SIMD-friendly `fast_ln_f64` (used by `APACHE` System ESCALE over active PBL levels).
    pub(crate) fn fill_suffix_with_fast_ln(
        &mut self,
        presh: &[f64],
        presf: &[f64],
        k_src_start: usize,
        top_pressure: f64,
    ) {
        let nlev = self.nlev;
        if nlev == 0 {
            return;
        }
        let k0 = k_src_start.min(nlev - 1);
        self.presh[k0..=nlev].copy_from_slice(&presh[k0..=nlev]);
        if k0 == 0 {
            self.presf_ext[0] = 0.1;
            self.ln_presh[0] = LN_TOP_FLOOR;
            self.ln_presf[0] = LN_TOP_FLOOR;
        }
        for k in k0..nlev {
            self.presf_ext[k + 1] = presf[k];
            let ph = presh[k + 1];
            self.ln_presh[k + 1] = if ph <= top_pressure {
                LN_TOP_FLOOR
            } else {
                fast_ln_f64(ph)
            };
            self.ln_presf[k + 1] = fast_ln_f64(presf[k]);
        }
        let inv_start = if k0 == 0 { 0 } else { k0 + 1 };
        for k in inv_start..nlev {
            self.inv_dp_f[k] = 1.0 / (self.presf_ext[k + 1] - self.presf_ext[k]);
            self.inv_dlnp_f[k] = 1.0 / (self.ln_presf[k + 1] - self.ln_presf[k]);
        }
    }

    /// Populate ONLY linear-in-P full-level channel (`KSLCT = 2`: `presf_ext`, `inv_dp_f`) for
    /// `PPQ` and `PPVVEL` — ZERO `.ln()` calls per column, bit-for-bit identical.
    pub(crate) fn fill_linear_p_with_prefix(
        &mut self,
        presh: &[f64],
        presf: &[f64],
        prefix: &HybridTopPrefix,
    ) {
        let nlev = self.nlev;
        let m = prefix.n_pure_p;
        self.presh[..=nlev].copy_from_slice(&presh[..=nlev]);
        self.presf_ext[0] = 0.1;
        self.presf_ext[1..=nlev].copy_from_slice(&presf[..nlev]);
        if m > 0 {
            self.inv_dp_f[..m].copy_from_slice(&prefix.inv_dp_f);
        }
        for k in m..nlev {
            self.inv_dp_f[k] = 1.0 / (self.presf_ext[k + 1] - self.presf_ext[k]);
        }
    }

    /// Populate ONLY `ln(P)` full-level channel (`KSLCT = 4`: `ln_presf`, `inv_dlnp_f`) for
    /// `PPUV` — skips all `presh.ln()`, `inv_dp_*`, and `inv_dlnp_h`, bit-for-bit identical.
    pub(crate) fn fill_ln_p_full_with_prefix(
        &mut self,
        presh: &[f64],
        presf: &[f64],
        prefix: &HybridTopPrefix,
    ) {
        let nlev = self.nlev;
        let m = prefix.n_pure_p;
        self.presh[..=nlev].copy_from_slice(&presh[..=nlev]);
        self.presf_ext[0] = 0.1;
        self.presf_ext[1..=nlev].copy_from_slice(&presf[..nlev]);
        if m > 0 {
            self.ln_presf[..=m].copy_from_slice(&prefix.ln_presf);
            self.inv_dlnp_f[..m].copy_from_slice(&prefix.inv_dlnp_f);
        } else {
            self.ln_presf[0] = LN_TOP_FLOOR;
        }
        for k in m..nlev {
            self.ln_presf[k + 1] = presf[k].ln();
            self.inv_dlnp_f[k] = 1.0 / (self.ln_presf[k + 1] - self.ln_presf[k]);
        }
    }

    /// Populate channels required by `PPT` (`presf_ext`, `ln_presh`, `ln_presf`, `inv_dp_f`),
    /// skipping unused `inv_dp_h`, `inv_dlnp_h`, `inv_dlnp_f`, bit-for-bit identical.
    pub(crate) fn fill_for_ppt_with_prefix(
        &mut self,
        presh: &[f64],
        presf: &[f64],
        prefix: &HybridTopPrefix,
    ) {
        let nlev = self.nlev;
        let m = prefix.n_pure_p;
        self.presh[..=nlev].copy_from_slice(&presh[..=nlev]);
        self.presf_ext[0] = 0.1;
        self.presf_ext[1..=nlev].copy_from_slice(&presf[..nlev]);
        if m > 0 {
            self.ln_presh[..=m].copy_from_slice(&prefix.ln_presh);
            self.ln_presf[..=m].copy_from_slice(&prefix.ln_presf);
            self.inv_dp_f[..m].copy_from_slice(&prefix.inv_dp_f);
        } else {
            self.ln_presh[0] = LN_TOP_FLOOR;
            self.ln_presf[0] = LN_TOP_FLOOR;
        }
        for k in m..nlev {
            self.ln_presh[k + 1] = presh[k + 1].ln();
            self.ln_presf[k + 1] = presf[k].ln();
            self.inv_dp_f[k] = 1.0 / (self.presf_ext[k + 1] - self.presf_ext[k]);
        }
    }

    #[inline]
    pub(crate) fn prxp(&self, k: usize, slct: usize) -> f64 {
        match slct {
            1 => self.presh[k],
            2 => self.presf_ext[k],
            3 => self.ln_presh[k],
            4 => self.ln_presf[k],
            _ => unreachable!("invalid KSLCT {slct}"),
        }
    }

    #[inline]
    pub(crate) fn prxpd(&self, k: usize, slct: usize) -> f64 {
        match slct {
            1 => self.inv_dp_h[k],
            2 => self.inv_dp_f[k],
            3 => self.inv_dlnp_h[k],
            4 => self.inv_dlnp_f[k],
            _ => unreachable!("invalid KSLCT {slct}"),
        }
    }
}

/// Per-column level-bracket struct matching `PPFLEV`.
#[derive(Debug, Clone, Copy)]
pub(crate) struct PpBracketPoint {
    /// 1-based half-level bracket index (`KLEVB(:, :, 1)` = `KLEVB(:, :, 3)`), in `1..=nlev`.
    pub klevb_half: usize,
    /// 1-based full-level bracket index (`KLEVB(:, :, 2)` = `KLEVB(:, :, 4)`), in `1..=nlev`.
    pub klevb_full: usize,
    /// `true` if `target_p > presf[nlev - 1]` (below lowest full model level).
    pub ldbelo: bool,
    /// `true` if `target_p > presh[nlev]` (below model surface).
    pub ldbels: bool,
}

impl PpBracketPoint {
    #[inline]
    pub(crate) fn index_for_slct(self, slct: usize) -> usize {
        if slct == 1 || slct == 3 {
            self.klevb_half
        } else {
            self.klevb_full
        }
    }
}

/// Locate bracketing half/full level for one target pressure in one column (`PPFLEV`).
#[inline]
pub(crate) fn ppflev_point(presh: &[f64], presf: &[f64], target_p: f64) -> PpBracketPoint {
    let nlev = presf.len();
    let mut k_half = nlev + 1;
    for (jlev, &ph) in presh.iter().enumerate().take(nlev + 1).skip(1) {
        if ph > target_p {
            k_half = jlev;
            break;
        }
    }
    let ilb = k_half.min(nlev);
    let k_full = if presf[ilb - 1] - target_p >= 0.0 {
        ilb
    } else {
        (ilb + 1).min(nlev)
    };
    PpBracketPoint {
        klevb_half: ilb,
        klevb_full: k_full,
        ldbelo: target_p > presf[nlev - 1],
        ldbels: target_p > presh[nlev],
    }
}

/// Level-bracketing indices and below-surface flags produced by OpenIFS `PPFLEV`.
#[derive(Debug, Clone)]
pub struct PpLevelBrackets {
    /// Number of columns.
    pub ncol: usize,
    /// Number of target levels (`KLEVP`).
    pub nout: usize,
    /// Full-level lower bracket indices `KLEVB(:, :, 2/4)` `(ncol, nout)` (1-based `1..=nlev`).
    pub klevb: Vec<usize>,
    /// Half-level lower bracket indices `KLEVB(:, :, 1/3)` `(ncol, nout)` (1-based `1..=nlev`).
    pub klevb_half: Vec<usize>,
    /// Below-lowest-full-level flags `LDBELO` `(ncol, nout)`.
    pub ldbelo: Vec<bool>,
    /// Below-surface-pressure flags `LDBELS` `(ncol, nout)`.
    pub ldbels: Vec<bool>,
}

/// Initialize vertical pressure & log-pressure coordinate arrays (`PPINIT`).
pub fn ppinit(presh: &[f64], presf: &[f64], ncol: usize, nlev: usize) -> Result<PpInitState> {
    if ncol == 0 || nlev == 0 {
        return Err(FullposError::InvalidArgument(
            "ppinit requires ncol >= 1 and nlev >= 1".to_string(),
        ));
    }
    let nlev_h = nlev + 1;
    if presh.len() != ncol * nlev_h {
        return Err(FullposError::dim_mismatch(
            format!("presh length {} ({ncol}x{nlev_h})", ncol * nlev_h),
            presh.len().to_string(),
        ));
    }
    if presf.len() != ncol * nlev {
        return Err(FullposError::dim_mismatch(
            format!("presf length {} ({ncol}x{nlev})", ncol * nlev),
            presf.len().to_string(),
        ));
    }

    let mut ln_presh = vec![0.0_f64; ncol * nlev_h];
    let mut ln_presf = vec![0.0_f64; ncol * nlev];
    let mut inv_dp_h = vec![0.0_f64; ncol * nlev];
    let mut inv_dp_f = vec![0.0_f64; ncol * nlev];
    let mut inv_dlnp_h = vec![0.0_f64; ncol * nlev];
    let mut inv_dlnp_f = vec![0.0_f64; ncol * nlev];

    for j in 0..ncol {
        let ph = &presh[j * nlev_h..(j + 1) * nlev_h];
        let pf = &presf[j * nlev..(j + 1) * nlev];
        let lph = &mut ln_presh[j * nlev_h..(j + 1) * nlev_h];
        let lpf = &mut ln_presf[j * nlev..(j + 1) * nlev];
        let idph = &mut inv_dp_h[j * nlev..(j + 1) * nlev];
        let idpf = &mut inv_dp_f[j * nlev..(j + 1) * nlev];
        let idlph = &mut inv_dlnp_h[j * nlev..(j + 1) * nlev];
        let idlpf = &mut inv_dlnp_f[j * nlev..(j + 1) * nlev];

        lph[0] = LN_TOP_FLOOR;
        for k in 1..=nlev {
            if ph[k] <= 0.0 || pf[k - 1] <= 0.0 {
                return Err(FullposError::NumericalError(format!(
                    "ppinit: non-positive pressure at col {j}, level {k}"
                )));
            }
            lph[k] = ph[k].ln();
            lpf[k - 1] = pf[k - 1].ln();
        }
        for k in 0..nlev {
            let pf_prev = if k == 0 { 0.1 } else { pf[k - 1] };
            let lpf_prev = if k == 0 { LN_TOP_FLOOR } else { lpf[k - 1] };
            idph[k] = 1.0 / (ph[k + 1] - ph[k]);
            idpf[k] = 1.0 / (pf[k] - pf_prev);
            idlph[k] = 1.0 / (lph[k + 1] - lph[k]);
            idlpf[k] = 1.0 / (lpf[k] - lpf_prev);
        }
    }

    Ok(PpInitState {
        ncol,
        nlev,
        presh: presh.to_vec(),
        presf: presf.to_vec(),
        ln_presh,
        ln_presf,
        inv_dp_h,
        inv_dp_f,
        inv_dlnp_h,
        inv_dlnp_f,
    })
}

/// Extract a per-column [`PpColTables`] view from [`PpInitState`].
fn col_tables_from_state(state: &PpInitState, j: usize) -> PpColTables {
    let nlev = state.nlev;
    let nlev_h = nlev + 1;
    let ph = &state.presh[j * nlev_h..(j + 1) * nlev_h];
    let pf = &state.presf[j * nlev..(j + 1) * nlev];
    let lph = &state.ln_presh[j * nlev_h..(j + 1) * nlev_h];
    let lpf = &state.ln_presf[j * nlev..(j + 1) * nlev];
    let mut presf_ext = Vec::with_capacity(nlev_h);
    presf_ext.push(0.1);
    presf_ext.extend_from_slice(pf);
    let mut ln_presf = Vec::with_capacity(nlev_h);
    ln_presf.push(LN_TOP_FLOOR);
    ln_presf.extend_from_slice(lpf);
    PpColTables {
        nlev,
        presh: ph.to_vec(),
        presf_ext,
        ln_presh: lph.to_vec(),
        ln_presf,
        inv_dp_h: state.inv_dp_h[j * nlev..(j + 1) * nlev].to_vec(),
        inv_dp_f: state.inv_dp_f[j * nlev..(j + 1) * nlev].to_vec(),
        inv_dlnp_h: state.inv_dlnp_h[j * nlev..(j + 1) * nlev].to_vec(),
        inv_dlnp_f: state.inv_dlnp_f[j * nlev..(j + 1) * nlev].to_vec(),
    }
}

/// Locate bracketing model levels for target pressures (`PPFLEV`).
pub fn ppflev(
    state: &PpInitState,
    target_pressures: &[f64],
    nout: usize,
) -> Result<PpLevelBrackets> {
    let ncol = state.ncol;
    let nlev = state.nlev;
    let nlev_h = nlev + 1;
    if nout == 0 {
        return Err(FullposError::InvalidArgument(
            "ppflev requires nout >= 1".to_string(),
        ));
    }
    if target_pressures.len() != ncol * nout {
        return Err(FullposError::dim_mismatch(
            format!("target_pressures length {} ({ncol}x{nout})", ncol * nout),
            target_pressures.len().to_string(),
        ));
    }

    let total = ncol * nout;
    let mut klevb = vec![0usize; total];
    let mut klevb_half = vec![0usize; total];
    let mut ldbelo = vec![false; total];
    let mut ldbels = vec![false; total];

    for j in 0..ncol {
        let ph = &state.presh[j * nlev_h..(j + 1) * nlev_h];
        let pf = &state.presf[j * nlev..(j + 1) * nlev];
        let base = j * nout;
        for lev in 0..nout {
            let b = ppflev_point(ph, pf, target_pressures[base + lev]);
            klevb[base + lev] = b.klevb_full;
            klevb_half[base + lev] = b.klevb_half;
            ldbelo[base + lev] = b.ldbelo;
            ldbels[base + lev] = b.ldbels;
        }
    }

    Ok(PpLevelBrackets {
        ncol,
        nout,
        klevb,
        klevb_half,
        ldbelo,
        ldbels,
    })
}

/// Monotonic threshold search helper matching OpenIFS `ISRCHFLT` (`isrchflt.F`).
///
/// Returns the **1-based** index of the first element strictly less than `target`,
/// `0` if `array` is empty, or `array.len() + 1` if no element satisfies `x < target`.
pub fn isrchflt(array: &[f64], target: f64) -> Result<usize> {
    if array.is_empty() {
        return Ok(0);
    }
    for (idx, &val) in array.iter().enumerate() {
        if val < target {
            return Ok(idx + 1);
        }
    }
    Ok(array.len() + 1)
}

/// 1-based first-element `>= target` search matching OpenIFS `isrchfge.body.h`.
#[inline]
pub(crate) fn isrchfge(array: &[f64], target: f64) -> usize {
    if array.is_empty() {
        return 0;
    }
    for (idx, &val) in array.iter().enumerate() {
        if val >= target {
            return idx + 1;
        }
    }
    array.len() + 1
}

/// 1-based multi-step PV search matching OpenIFS `isrchfltpv.body.h`.
pub(crate) fn isrchfltpv(array: &[f64], target: f64, nbiter: usize) -> Result<usize> {
    let n = array.len();
    if n == 0 {
        return Ok(0);
    }
    if !matches!(nbiter, 0 | 1 | 2 | 3 | 4 | 5 | 6 | 8) {
        return Err(FullposError::InvalidArgument(format!(
            "ISRCHFLTPV: unsupported KITERPV value {nbiter}"
        )));
    }
    if n > nbiter {
        for i in 0..(n - nbiter) {
            if (0..=nbiter).all(|step| array[i + step] < target) {
                return Ok(i + 1);
            }
        }
    }
    if nbiter > 0 {
        let start = n.saturating_sub(nbiter);
        for (offset, &val) in array[start..n].iter().enumerate() {
            if val < target {
                return Ok(start + offset + 1);
            }
        }
    }
    Ok(n + 1)
}

// ---------------------------------------------------------------------------
// Standard Atmosphere (`PPSTA`)
// ---------------------------------------------------------------------------

const PPSTA_ZZ: [f64; 9] = [
    0.0, RZTROP, RZSTRA, RZSTR2, RZSTPO, RZMESO, RZMES2, RZMEPO, RZABOV,
];
const PPSTA_ZT: [f64; 9] = [
    RTSUR, RTTROP, RTSTRA, RTSTR2, RTSTPO, RTMESO, RTMES2, RTMEPO, RTABOV,
];
/// Exact hydrostatically continuous ICAO standard-atmosphere layer boundary pressures \[Pa\]
/// computed from sea-level `P0 = 101325.0 Pa` with `YOMCST::{RD, RG}` (matching OpenIFS `susta.F90` & `sudefo_vv1.F90`).
/// Ensures `dT = 0` and `dz = 0` to `< 1e-11 m` across all 8 layer interfaces in `PPSTA`, `PPT`, `APACHE`, and `PPGEOP`.
const PPSTA_ICAO_ZP: [f64; 9] = [
    RPSUR,
    22_632.844_165_641_865,
    5_475.256_102_080_422,
    868.113_707_312_701_5,
    110.923_695_072_636_96,
    66.950_146_165_112_63,
    3.957_344_124_992_901_3,
    0.373_491_037_467_006_07,
    0.145_787_681_017_248_7,
];
const PPSTA_ZDTDZ: [f64; 9] = [
    RDTDZ1, RDTDZ2, RDTDZ3, RDTDZ4, RDTDZ5, RDTDZ6, RDTDZ7, RDTDZ8, RDTDZ9,
];

const PPSTA_ICAO_LN_ZP: [f64; 9] = [
    11.526_088_451_496_51,
    10.027_157_411_934_157,
    8.607_994_330_226_402,
    6.766_322_705_288_885,
    4.708_842_533_144_724,
    4.203_948_255_332_896,
    1.375_573_124_756_119_8,
    -0.984_861_270_769_448_3,
    -1.925_603_955_314_372_5,
];

#[inline]
fn ppsta_layer_index(p: f64, zp: &[f64; 9]) -> usize {
    if p >= zp[1] {
        0
    } else if p >= zp[2] {
        1
    } else if p >= zp[3] {
        2
    } else if p >= zp[4] {
        3
    } else if p >= zp[5] {
        4
    } else if p >= zp[6] {
        5
    } else if p >= zp[7] {
        6
    } else if p >= zp[8] {
        7
    } else {
        8
    }
}

#[inline]
fn ppsta_eval_table(p: f64, lnp: f64, zp: &[f64; 9], rd: f64, rg: f64) -> (f64, f64) {
    let ipr = ppsta_layer_index(p, zp);
    let zrog = rd / rg;
    let dtdz = PPSTA_ZDTDZ[ipr];
    let (zstz, pstt) = if dtdz != 0.0 {
        let zstz =
            PPSTA_ZZ[ipr] + (PPSTA_ZT[ipr] / dtdz) * ((p / zp[ipr]).powf(-dtdz * zrog) - 1.0);
        let pstt = PPSTA_ZT[ipr] + dtdz * (zstz - PPSTA_ZZ[ipr]);
        (zstz, pstt)
    } else {
        let ln_zp = if rd == RD && rg == RG && zp[0] == RPSUR {
            PPSTA_ICAO_LN_ZP[ipr]
        } else {
            zp[ipr].ln()
        };
        let zstz = PPSTA_ZZ[ipr] - PPSTA_ZT[ipr] * zrog * (lnp - ln_zp);
        (zstz, PPSTA_ZT[ipr])
    };
    (pstt, zstz * rg)
}

/// Fast standard-atmosphere temperature `T_std(p)` using [`fast_exp_f64`] on default constants.
#[inline]
pub(crate) fn ppsta_t_fast(p: f64, lnp: f64, icao_zp: &[f64; 9], rd: f64, rg: f64) -> f64 {
    if rd == RD && rg == RG && icao_zp[0] == RPSUR {
        let ipr = ppsta_layer_index(p, &PPSTA_ICAO_ZP);
        let dtdz = PPSTA_ZDTDZ[ipr];
        if dtdz == 0.0 {
            PPSTA_ZT[ipr]
        } else {
            let zrog = rd / rg;
            PPSTA_ZT[ipr] * fast_exp_f64((-dtdz * zrog) * (lnp - PPSTA_ICAO_LN_ZP[ipr]))
        }
    } else {
        ppsta_eval_table(p, lnp, icao_zp, rd, rg).0
    }
}

/// Fast standard-atmosphere temperature `T_std(p)` using [`fast_exp_f64`] (avoids `libm::pow`).
#[inline]
pub(crate) fn ppsta_t_fast_with_tc(p: f64, lnp: f64, thermo: CustomThermo) -> f64 {
    let rd = thermo.rd();
    let rg = thermo.g();
    let p0 = thermo.standard_surface_pressure();
    if rd == RD && rg == RG && p0 == RPSUR {
        ppsta_t_fast(p, lnp, &PPSTA_ICAO_ZP, rd, rg)
    } else {
        let zp = ppsta_icao_zp(rd, rg, p0);
        ppsta_t_fast(p, lnp, &zp, rd, rg)
    }
}

#[inline]
pub(crate) fn resolve_icao_zp<'a>(
    rd: f64,
    rg: f64,
    p0_std: f64,
    custom_buf: &'a mut [f64; 9],
) -> &'a [f64; 9] {
    if rd == RD && rg == RG && p0_std == RPSUR {
        &PPSTA_ICAO_ZP
    } else {
        *custom_buf = ppsta_icao_zp(rd, rg, p0_std);
        custom_buf
    }
}

#[inline]
pub(crate) fn ppsta_icao_zp_with_tc(tc: CustomThermo) -> [f64; 9] {
    ppsta_icao_zp(tc.rd(), tc.g(), tc.standard_surface_pressure())
}

fn ppsta_icao_zp(rd: f64, rg: f64, p0_std: f64) -> [f64; 9] {
    if rd == RD && rg == RG && p0_std == RPSUR {
        return PPSTA_ICAO_ZP;
    }
    let zrog = rd / rg;
    let mut zp = [0.0_f64; 9];
    zp[0] = p0_std;
    for i in 0..8 {
        let dz = PPSTA_ZZ[i + 1] - PPSTA_ZZ[i];
        let dtdz = PPSTA_ZDTDZ[i];
        zp[i + 1] = if dtdz != 0.0 {
            zp[i] * (1.0 + dtdz * dz / PPSTA_ZT[i]).powf(-1.0 / (dtdz * zrog))
        } else {
            zp[i] * (-dz / (PPSTA_ZT[i] * zrog)).exp()
        };
    }
    zp
}

/// Evaluate hydrostatically continuous ICAO standard atmosphere (`susta.F90`, `P0 = 101325 Pa`)
/// for `PPGEOP` departure integration (zero tropopause height discontinuity).
#[inline]
pub(crate) fn ppsta_icao_point_with_tc(
    p: f64,
    lnp: f64,
    zp: &[f64; 9],
    tc: CustomThermo,
) -> (f64, f64) {
    ppsta_eval_table(p, lnp, zp, tc.rd(), tc.g())
}

/// Standard-atmosphere temperature profile helper (`PPSTA`, returning `PSTT` \[K\]).
pub fn ppsta(pressures: &[f64]) -> Result<Vec<f64>> {
    let (temps, _) = ppsta_full(pressures)?;
    Ok(temps)
}

/// Standard-atmosphere temperature profile helper with custom [`ThermodynamicConstants`].
pub fn ppsta_with_constants(
    pressures: &[f64],
    constants: &ThermodynamicConstants,
) -> Result<Vec<f64>> {
    let (temps, _) = ppsta_full_with_constants(pressures, constants)?;
    Ok(temps)
}

/// Standard-atmosphere temperature (`PSTT` \[K\]) and geopotential (`PSTFI` [m2 s-2]) (`PPSTA`).
pub fn ppsta_full(pressures: &[f64]) -> Result<(Vec<f64>, Vec<f64>)> {
    ppsta_full_impl(pressures, resolve_custom_thermo(None)?)
}

/// Standard-atmosphere temperature and geopotential with custom [`ThermodynamicConstants`].
pub fn ppsta_full_with_constants(
    pressures: &[f64],
    constants: &ThermodynamicConstants,
) -> Result<(Vec<f64>, Vec<f64>)> {
    ppsta_full_impl(pressures, constants.into_effective_custom()?)
}

fn ppsta_full_impl(pressures: &[f64], tc: CustomThermo) -> Result<(Vec<f64>, Vec<f64>)> {
    let rd = tc.rd();
    let rg = tc.g();
    let mut custom_zp = [0.0_f64; 9];
    let zp = resolve_icao_zp(rd, rg, tc.standard_surface_pressure(), &mut custom_zp);
    let mut temps = vec![0.0_f64; pressures.len()];
    let mut geops = vec![0.0_f64; pressures.len()];
    for (i, &p) in pressures.iter().enumerate() {
        if !p.is_finite() || p <= 0.0 {
            return Err(FullposError::InvalidArgument(format!(
                "ppsta: pressure must be positive and finite, got {p}"
            )));
        }
        let (t, phi) = ppsta_eval_table(p, p.ln(), zp, rd, rg);
        temps[i] = t;
        geops[i] = phi;
    }
    Ok((temps, geops))
}

// ---------------------------------------------------------------------------
// Single-column core PP kernels (`PPINTP`, `PPITPQ`, `PPQ`, `PPUV`, `PPT`, `PPT_OLD`, `PP2DINT`, `PPGEOP`, `PPPMER`)
// ---------------------------------------------------------------------------

/// Single-point linear interpolation (`PPINTP`, `ppintp.F90` lines 131-143).
///
/// `pfldi` has length `nlev + 1` (indexed `0..=nlev`). Only called when `!ldbelo`.
#[inline]
pub(crate) fn ppintp_point(
    tables: &PpColTables,
    bracket: PpBracketPoint,
    kslct: usize,
    prpresc: f64,
    pfldi: &[f64],
) -> f64 {
    let ibl = bracket.index_for_slct(kslct);
    let iab = ibl - 1;
    let x_bl = tables.prxp(ibl, kslct);
    let x_ab = tables.prxp(iab, kslct);
    if !prpresc.is_finite() || !x_bl.is_finite() || !x_ab.is_finite() {
        return f64::NAN;
    }
    if prpresc == x_bl {
        return pfldi[ibl];
    }
    if prpresc == x_ab {
        return pfldi[iab];
    }
    let f_bl = pfldi[ibl];
    let df = f_bl - pfldi[iab];
    let dx = prpresc - x_bl;
    if !dx.is_finite() {
        f64::NAN
    } else if df == 0.0 || dx == 0.0 {
        f_bl
    } else {
        f_bl + df * dx * tables.prxpd(iab, kslct)
    }
}

/// Single-point linear interpolation in pressure for `PPQ`.
#[inline(always)]
pub(crate) fn ppq_linear_point(p: f64, p_lo: f64, p_hi: f64, v_lo: f64, v_hi: f64) -> f64 {
    if p == p_hi {
        return v_hi;
    }
    if p == p_lo {
        return v_lo;
    }
    let w = (p - p_hi) / (p_lo - p_hi);
    v_hi + w * (v_lo - v_hi)
}

/// Single-point linear interpolation in `ln(p)` for `PPUV` `(u, v)`.
#[inline(always)]
pub(crate) fn ppuv_linear_point(
    lnp: f64,
    lnp_lo: f64,
    lnp_hi: f64,
    u_lo: f64,
    u_hi: f64,
    v_lo: f64,
    v_hi: f64,
) -> (f64, f64) {
    if lnp == lnp_hi {
        return (u_hi, v_hi);
    }
    if lnp == lnp_lo {
        return (u_lo, v_lo);
    }
    let w = (lnp - lnp_hi) / (lnp_lo - lnp_hi);
    (u_hi + w * (u_lo - u_hi), v_hi + w * (v_lo - v_hi))
}

/// Lagrange denominators `(zden1, zden2)` for 3-point `PPITPQ` quadratic interpolation.
#[inline(always)]
pub(crate) fn ppitpq_dens(x1: f64, x2: f64, x3: f64) -> (f64, f64) {
    ((x2 - x1) * (x1 - x3), (x2 - x3) * (x1 - x3))
}

/// Lagrange weights `(w1, w2)` for 3-point `PPITPQ` quadratic interpolation.
#[inline(always)]
pub(crate) fn ppitpq_weights(
    x: f64,
    x1: f64,
    x2: f64,
    x3: f64,
    zden1: f64,
    zden2: f64,
) -> (f64, f64) {
    ((x - x2) * (x - x3) / zden1, (x - x1) * (x - x2) / zden2)
}

/// Evaluate 3-point `PPITPQ` quadratic interpolant from precomputed weights `(w1, w2)`.
#[inline]
pub(crate) fn ppitpq_eval_with_weights(f1: f64, f2: f64, f3: f64, w1: f64, w2: f64) -> f64 {
    if w1 == -1.0 && w2 == 0.0 {
        f1
    } else if w1 == 0.0 && w2 == 0.0 {
        f2
    } else if w1 == 0.0 && w2 == 1.0 {
        f3
    } else {
        let t1 = if w1 == 0.0 { 0.0 } else { (f2 - f1) * w1 };
        let t2 = if w2 == 0.0 { 0.0 } else { (f2 - f3) * w2 };
        f2 + t1 - t2
    }
}

/// Quadratic top-level override for one target coordinate (`PPITPQ`, `ppitpq.F90` lines 109-143).
///
/// Overwrites `*pzpp` when `prpresc < prxp(i2, ksl)`.
#[inline]
pub(crate) fn ppitpq_point(
    tables: &PpColTables,
    ksl: usize,
    prpresc: f64,
    pfld: &[f64],
    pzpp: &mut f64,
) {
    let (i1, i2, i3) = if ksl == 1 || ksl == 3 {
        (0usize, 1usize, 2usize)
    } else {
        (1usize, 2usize, 3usize)
    };
    if i3 > tables.nlev {
        return;
    }
    let x2 = tables.prxp(i2, ksl);
    if prpresc < x2 {
        let x1 = tables.prxp(i1, ksl);
        if prpresc == x1 {
            *pzpp = pfld[i1];
            return;
        }
        let x3 = tables.prxp(i3, ksl);
        let (zden1, zden2) = ppitpq_dens(x1, x2, x3);
        let (w1, w2) = ppitpq_weights(prpresc, x1, x2, x3, zden1, zden2);
        *pzpp = ppitpq_eval_with_weights(pfld[i1], pfld[i2], pfld[i3], w1, w2);
    }
}

#[inline]
fn ppq_eval_point(
    tables: &PpColTables,
    b: PpBracketPoint,
    p: f64,
    zs: f64,
    zqf_buf: &[f64],
) -> f64 {
    if !p.is_finite() {
        f64::NAN
    } else if b.ldbelo {
        zs
    } else {
        ppintp_point(tables, b, 2, p, zqf_buf)
    }
}

/// Single-column `PPQ` (`ppq.F90`), writing interpolated values into `out` (`nout`).
pub(crate) fn ppq_col(
    tables: &PpColTables,
    brackets: &[PpBracketPoint],
    target_p: &[f64],
    pqf: &[f64],
    out: &mut [f64],
    zqf_buf: &mut [f64],
) {
    let nlev = tables.nlev;
    zqf_buf[0] = pqf[0];
    zqf_buf[1..=nlev].copy_from_slice(&pqf[..nlev]);
    let zs = pqf[nlev - 1];
    for (lev, (&b, &p)) in brackets.iter().zip(target_p.iter()).enumerate() {
        out[lev] = ppq_eval_point(tables, b, p, zs, zqf_buf);
    }
}

/// Active-level `PPQ` blending `q_out[lev] = w * q_out[lev] + (1 - w) * escale` where `w < 1.0`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn ppq_col_blend_masked(
    tables: &PpColTables,
    brackets: &[PpBracketPoint],
    target_p: &[f64],
    zwalfaf: &[f64],
    k_src_start: usize,
    pqf: &[f64],
    q_out: &mut [f64],
    zqf_buf: &mut [f64],
) {
    let nlev = tables.nlev;
    let k0 = k_src_start.min(nlev - 1);
    if k0 == 0 {
        zqf_buf[0] = pqf[0];
    }
    zqf_buf[k0 + 1..=nlev].copy_from_slice(&pqf[k0..nlev]);
    let zs = pqf[nlev - 1];
    for lev in 0..target_p.len() {
        let w = zwalfaf[lev];
        if w < 1.0 {
            let v = ppq_eval_point(tables, brackets[lev], target_p[lev], zs, zqf_buf);
            q_out[lev] = w * q_out[lev] + (1.0 - w) * v;
        }
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn ppuv_eval_point(
    tables: &PpColTables,
    b: PpBracketPoint,
    lnp: f64,
    u_bot: f64,
    v_bot: f64,
    zuf_buf: &[f64],
    zvf_buf: &[f64],
    do_itpq: bool,
) -> (f64, f64) {
    if !lnp.is_finite() {
        return (f64::NAN, f64::NAN);
    }
    let mut u_val = if b.ldbelo {
        u_bot
    } else {
        ppintp_point(tables, b, 4, lnp, zuf_buf)
    };
    let mut v_val = if b.ldbelo {
        v_bot
    } else {
        ppintp_point(tables, b, 4, lnp, zvf_buf)
    };
    if do_itpq {
        ppitpq_point(tables, 4, lnp, zuf_buf, &mut u_val);
        ppitpq_point(tables, 4, lnp, zvf_buf, &mut v_val);
    }
    (u_val, v_val)
}

/// Single-column `PPUV` (`ppuv.F90`, `LRPPUV_CSTEXT = false`, `LRPPUV_CALLITPQ = true`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn ppuv_col(
    tables: &PpColTables,
    brackets: &[PpBracketPoint],
    target_lnp: &[f64],
    puf: &[f64],
    pvf: &[f64],
    u_out: &mut [f64],
    v_out: &mut [f64],
    zuf_buf: &mut [f64],
    zvf_buf: &mut [f64],
) {
    let nlev = tables.nlev;
    zuf_buf[1..=nlev].copy_from_slice(&puf[..nlev]);
    zvf_buf[1..=nlev].copy_from_slice(&pvf[..nlev]);

    if nlev == 1 {
        zuf_buf[0] = puf[0];
        zvf_buf[0] = pvf[0];
    } else {
        // ISLCT = 4: ZUF(0) = PUF(2) + PRXP(2,4)*PRXPD(1,4)*(PUF(1)-PUF(2))
        let factor = tables.prxp(2, 4) * tables.prxpd(1, 4);
        zuf_buf[0] = puf[1] + factor * (puf[0] - puf[1]);
        zvf_buf[0] = pvf[1] + factor * (pvf[0] - pvf[1]);
    }

    let u_bot = puf[nlev - 1];
    let v_bot = pvf[nlev - 1];
    for (lev, (&b, &lnp)) in brackets.iter().zip(target_lnp.iter()).enumerate() {
        let (u_val, v_val) = ppuv_eval_point(tables, b, lnp, u_bot, v_bot, zuf_buf, zvf_buf, true);
        u_out[lev] = u_val;
        v_out[lev] = v_val;
    }
}

/// Active-level `PPUV` blending `u_out/v_out` where `zwalfaf[lev] < 1.0`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn ppuv_col_blend_masked(
    tables: &PpColTables,
    brackets: &[PpBracketPoint],
    target_lnp: &[f64],
    zwalfaf: &[f64],
    k_src_start: usize,
    puf: &[f64],
    pvf: &[f64],
    u_out: &mut [f64],
    v_out: &mut [f64],
    zuf_buf: &mut [f64],
    zvf_buf: &mut [f64],
) {
    let nlev = tables.nlev;
    let k0 = k_src_start.min(nlev - 1);
    zuf_buf[k0 + 1..=nlev].copy_from_slice(&puf[k0..nlev]);
    zvf_buf[k0 + 1..=nlev].copy_from_slice(&pvf[k0..nlev]);
    let do_itpq = k0 == 0;
    if do_itpq {
        if nlev == 1 {
            zuf_buf[0] = puf[0];
            zvf_buf[0] = pvf[0];
        } else {
            let factor = tables.prxp(2, 4) * tables.prxpd(1, 4);
            zuf_buf[0] = puf[1] + factor * (puf[0] - puf[1]);
            zvf_buf[0] = pvf[1] + factor * (pvf[0] - pvf[1]);
        }
    }
    let u_bot = puf[nlev - 1];
    let v_bot = pvf[nlev - 1];
    for lev in 0..target_lnp.len() {
        let w = zwalfaf[lev];
        if w < 1.0 {
            let (u_val, v_val) = ppuv_eval_point(
                tables,
                brackets[lev],
                target_lnp[lev],
                u_bot,
                v_bot,
                zuf_buf,
                zvf_buf,
                do_itpq,
            );
            u_out[lev] = w * u_out[lev] + (1.0 - w) * u_val;
            v_out[lev] = w * v_out[lev] + (1.0 - w) * v_val;
        }
    }
}

/// Asymmetric log-pressure shape factor `zgam` shared by `PPT` and `PPGEOP` brackets.
#[inline(always)]
pub(crate) fn pp_lnp_zgam(lnp_lo: f64, lnp_hi: f64, lnh: f64, denom: f64) -> f64 {
    if denom == 0.0 {
        0.0
    } else {
        (lnp_lo + lnp_hi - 2.0 * lnh) / denom
    }
}

/// `PPT` quadratic departure shape factor `zxx + 3 * zgam * zxx * (zxx - 1)`.
#[inline(always)]
pub(crate) fn ppt_interior_quad_shape(zxx: f64, zgam: f64) -> f64 {
    zxx + 3.0 * zgam * zxx * (zxx - 1.0)
}

/// `PPT` interpolation between the lowest full model level and surface (`!LDBELS && LDBELO`).
#[inline(always)]
pub(crate) fn ppt_below_full_point(
    ptstar: f64,
    ptf_bot: f64,
    lnp: f64,
    ln_psurf: f64,
    ln_pbot: f64,
) -> f64 {
    let zxx = (ln_psurf - lnp) / (ln_psurf - ln_pbot);
    ptstar + zxx * (ptf_bot - ptstar)
}

/// `PPT` below-surface lapse-rate coefficient `zalpha` (`ppt.F90:292-301`) with explicit [`PpExtrapConfig`].
#[inline]
pub(crate) fn ppt_extrap_alpha_with_config(
    porog: f64,
    pt0: f64,
    rd: f64,
    rg: f64,
    extrap: &PpExtrapConfig,
) -> f64 {
    let ztxx = extrap.ppt_t_plateau_k;
    let zfi2000 = extrap.ppt_orog_low_m * rg;
    let zfi2500 = extrap.ppt_orog_high_m * rg;
    let zusdfi = 1.0 / (zfi2500 - zfi2000);
    let zalpc = -RDTDZ1 * rd / rg;
    let zxxx = rd * ((porog - zfi2000) * zusdfi).clamp(0.0, 1.0);
    if zxxx > 0.0 {
        (zalpc + zxxx * (ztxx - pt0).min(0.0) / porog.max(zfi2000)).max(0.0)
    } else {
        zalpc.max(0.0)
    }
}

/// `PPT` below-surface lapse-rate coefficient `zalpha` (`ppt.F90:292-301`).
#[inline]
pub(crate) fn ppt_extrap_alpha(porog: f64, pt0: f64, rd: f64, rg: f64) -> f64 {
    ppt_extrap_alpha_with_config(porog, pt0, rd, rg, &PpExtrapConfig::default())
}

/// `PPT` below-surface 3rd-order Taylor hydrostatic temperature extrapolation (`LDBELS && LDEXTR`).
#[inline(always)]
pub(crate) fn ppt_extrap_below_surface(ptstar: f64, zalpha: f64, lnp: f64, ln_psurf: f64) -> f64 {
    let zalp = zalpha * (lnp - ln_psurf);
    ptstar * (1.0 + (1.0 + (0.5 + zalp / 6.0) * zalp) * zalp)
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn ppt_eval_point_f64(
    tables: &PpColTables,
    b: PpBracketPoint,
    p: f64,
    lnp: f64,
    ldextr: bool,
    zalpha: f64,
    ptstar: f64,
    ptf_bot: f64,
    ln_psurf: f64,
    ln_pbot: f64,
    ztf_buf: &[f64],
    zr0_buf: &[f64],
    icao_zp: &[f64; 9],
    rd: f64,
    rg: f64,
) -> f64 {
    if !p.is_finite() || !lnp.is_finite() || !ln_psurf.is_finite() || !ln_pbot.is_finite() {
        return f64::NAN;
    }
    if !b.ldbelo {
        let st_t_target = ppsta_t_fast(p, lnp, icao_zp, rd, rg);
        let zrp = ppintp_point(tables, b, 2, p, zr0_buf);
        let ibl = b.klevb_full;
        let ln_ibl = tables.ln_presf[ibl];
        let ln_iab = tables.ln_presf[ibl - 1];
        let ln_h_iab = tables.ln_presh[ibl - 1];
        let df = ztf_buf[ibl - 1] - ztf_buf[ibl];
        let quad_term = if df == 0.0 || lnp == ln_ibl {
            0.0
        } else {
            let denom = ln_ibl - ln_iab;
            let zxx = (ln_ibl - lnp) / denom;
            let zgam = pp_lnp_zgam(ln_iab, ln_ibl, ln_h_iab, denom);
            df * ppt_interior_quad_shape(zxx, zgam)
        };
        st_t_target * rd / zrp + ztf_buf[ibl] + quad_term
    } else if !b.ldbels {
        ppt_below_full_point(ptstar, ptf_bot, lnp, ln_psurf, ln_pbot)
    } else if ldextr {
        ppt_extrap_below_surface(ptstar, zalpha, lnp, ln_psurf)
    } else {
        ptf_bot
    }
}

#[allow(clippy::too_many_arguments)]
#[inline(never)]
fn ppt_col_f64(
    tables: &PpColTables,
    brackets: &[PpBracketPoint],
    target_p: &[f64],
    target_lnp: &[f64],
    ldextr: bool,
    porog: f64,
    ptstar: f64,
    pt0: f64,
    pr0: &[f64],
    ptf: &[f64],
    out: &mut [f64],
    ztf_buf: &mut [f64],
    zr0_buf: &mut [f64],
    icao_zp: &[f64; 9],
    rd: f64,
    rg: f64,
    extrap: &PpExtrapConfig,
) {
    let nlev = tables.nlev;
    for k in 1..=nlev {
        let st_t = ppsta_t_fast(tables.presf_ext[k], tables.ln_presf[k], icao_zp, rd, rg);
        ztf_buf[k] = ptf[k - 1] - st_t * rd / pr0[k - 1];
        zr0_buf[k] = pr0[k - 1];
    }
    ztf_buf[0] = ztf_buf[1];
    zr0_buf[0] = zr0_buf[1];

    // Below-surface extrapolation coefficient (ppt.F90 lines 292-301)
    let zalpha = if ldextr {
        ppt_extrap_alpha_with_config(porog, pt0, rd, rg, extrap)
    } else {
        0.0
    };

    let ln_psurf = tables.ln_presh[nlev];
    let ln_pbot = tables.ln_presf[nlev];
    let ptf_bot = ptf[nlev - 1];

    for (lev, (&b, (&p, &lnp))) in brackets
        .iter()
        .zip(target_p.iter().zip(target_lnp.iter()))
        .enumerate()
    {
        out[lev] = ppt_eval_point_f64(
            tables, b, p, lnp, ldextr, zalpha, ptstar, ptf_bot, ln_psurf, ln_pbot, ztf_buf,
            zr0_buf, icao_zp, rd, rg,
        );
    }
}

/// Single-column `PPT` (`ppt.F90`, `LOLDPP = false`, `LNOTS_T = false`).
#[inline]
#[allow(clippy::too_many_arguments)]
pub(crate) fn ppt_col_with_tc(
    tables: &PpColTables,
    brackets: &[PpBracketPoint],
    target_p: &[f64],
    target_lnp: &[f64],
    ldextr: bool,
    porog: f64,
    ptstar: f64,
    pt0: f64,
    pr0: &[f64],
    ptf: &[f64],
    out: &mut [f64],
    ztf_buf: &mut [f64],
    zr0_buf: &mut [f64],
    icao_zp: &[f64; 9],
    tc: CustomThermo,
) {
    ppt_col_f64(
        tables,
        brackets,
        target_p,
        target_lnp,
        ldextr,
        porog,
        ptstar,
        pt0,
        pr0,
        ptf,
        out,
        ztf_buf,
        zr0_buf,
        icao_zp,
        tc.rd(),
        tc.g(),
        &PpExtrapConfig::default(),
    );
}

#[allow(clippy::too_many_arguments)]
#[inline(never)]
fn ppt_col_blend_masked_f64(
    tables: &PpColTables,
    brackets: &[PpBracketPoint],
    target_p: &[f64],
    target_lnp: &[f64],
    zwalfaf: &[f64],
    k_src_start: usize,
    any_non_below: bool,
    ldextr: bool,
    porog: f64,
    ptstar: f64,
    pt0: f64,
    pr0: &[f64],
    ptf: &[f64],
    t_out: &mut [f64],
    ztf_buf: &mut [f64],
    zr0_buf: &mut [f64],
    icao_zp: &[f64; 9],
    rd: f64,
    rg: f64,
) {
    let nlev = tables.nlev;
    let k0 = k_src_start.min(nlev - 1);
    if any_non_below {
        for k in (k0 + 1)..=nlev {
            let st_t = ppsta_t_fast(tables.presf_ext[k], tables.ln_presf[k], icao_zp, rd, rg);
            ztf_buf[k] = ptf[k - 1] - st_t * rd / pr0[k - 1];
            zr0_buf[k] = pr0[k - 1];
        }
        if k0 == 0 {
            ztf_buf[0] = ztf_buf[1];
            zr0_buf[0] = zr0_buf[1];
        }
    }

    let zalpha = if ldextr {
        ppt_extrap_alpha(porog, pt0, rd, rg)
    } else {
        0.0
    };

    let ln_psurf = tables.ln_presh[nlev];
    let ln_pbot = tables.ln_presf[nlev];
    let ptf_bot = ptf[nlev - 1];

    for lev in 0..target_p.len() {
        let w = zwalfaf[lev];
        if w < 1.0 {
            let val = ppt_eval_point_f64(
                tables,
                brackets[lev],
                target_p[lev],
                target_lnp[lev],
                ldextr,
                zalpha,
                ptstar,
                ptf_bot,
                ln_psurf,
                ln_pbot,
                ztf_buf,
                zr0_buf,
                icao_zp,
                rd,
                rg,
            );
            t_out[lev] = w * t_out[lev] + (1.0 - w) * val;
        }
    }
}

/// Active-level `PPT` evaluating `ppsta_t_fast` only on `k_src_start..nlev` and blending into `t_out` where `w < 1.0`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub(crate) fn ppt_col_blend_masked_with_tc(
    tables: &PpColTables,
    brackets: &[PpBracketPoint],
    target_p: &[f64],
    target_lnp: &[f64],
    zwalfaf: &[f64],
    k_src_start: usize,
    any_non_below: bool,
    ldextr: bool,
    porog: f64,
    ptstar: f64,
    pt0: f64,
    pr0: &[f64],
    ptf: &[f64],
    t_out: &mut [f64],
    ztf_buf: &mut [f64],
    zr0_buf: &mut [f64],
    icao_zp: &[f64; 9],
    tc: CustomThermo,
) {
    ppt_col_blend_masked_f64(
        tables,
        brackets,
        target_p,
        target_lnp,
        zwalfaf,
        k_src_start,
        any_non_below,
        ldextr,
        porog,
        ptstar,
        pt0,
        pr0,
        ptf,
        t_out,
        ztf_buf,
        zr0_buf,
        icao_zp,
        tc.rd(),
        tc.g(),
    );
}

#[allow(clippy::too_many_arguments, dead_code)]
pub(crate) fn ppt_col_blend_masked(
    tables: &PpColTables,
    brackets: &[PpBracketPoint],
    target_p: &[f64],
    target_lnp: &[f64],
    zwalfaf: &[f64],
    k_src_start: usize,
    any_non_below: bool,
    ldextr: bool,
    porog: f64,
    ptstar: f64,
    pt0: f64,
    pr0: &[f64],
    ptf: &[f64],
    t_out: &mut [f64],
    ztf_buf: &mut [f64],
    zr0_buf: &mut [f64],
) {
    ppt_col_blend_masked_f64(
        tables,
        brackets,
        target_p,
        target_lnp,
        zwalfaf,
        k_src_start,
        any_non_below,
        ldextr,
        porog,
        ptstar,
        pt0,
        pr0,
        ptf,
        t_out,
        ztf_buf,
        zr0_buf,
        &PPSTA_ICAO_ZP,
        RD,
        RG,
    );
}

/// Single-column `PPT_OLD` (`ppt_old.F90`).
#[allow(clippy::too_many_arguments)]
#[inline(never)]
fn ppt_old_col(
    tables: &PpColTables,
    brackets: &[PpBracketPoint],
    target_p: &[f64],
    ldextr: bool,
    porog: f64,
    ptstar: f64,
    pt0: f64,
    ptf: &[f64],
    out: &mut [f64],
    zptf_buf: &mut [f64],
    rd: f64,
    rg: f64,
) {
    let nlev = tables.nlev;
    zptf_buf[0] = ptf[0];
    zptf_buf[1..=nlev].copy_from_slice(&ptf[..nlev]);

    let zalpha = if ldextr {
        let def = PpExtrapConfig::default();
        let ztx = def.ppt_t_plateau_k;
        let zfi2000 = def.ppt_orog_low_m * rg;
        let zfi2500 = def.ppt_orog_high_m * rg;
        let zusdfi = 1.0 / (zfi2500 - zfi2000);
        let zalphac = -RDTDZ1 * rd / rg;
        let ztplat = pt0.min(ztx);
        let zcoefpl = ((porog - zfi2000) * zusdfi).clamp(0.0, 1.0);
        (zalphac + (rd * zcoefpl * (ztplat - pt0)) / porog.max(zfi2000)).max(0.0)
    } else {
        0.0
    };

    let psurf = tables.presh[nlev];
    let pbot = tables.presf_ext[nlev];
    if !psurf.is_finite() || !pbot.is_finite() {
        out.fill(f64::NAN);
        return;
    }

    for (lev, (&b, &p)) in brackets.iter().zip(target_p.iter()).enumerate() {
        if !p.is_finite() {
            out[lev] = f64::NAN;
            continue;
        }
        if !b.ldbelo {
            out[lev] = ppintp_point(tables, b, 2, p, zptf_buf);
        } else if !b.ldbels {
            let zcoef = (psurf - p) / (psurf - pbot);
            out[lev] = ptstar + zcoef * (ptf[nlev - 1] - ptstar);
        } else if ldextr {
            let zlnprt = (p / psurf).ln();
            let zalflpr = zalpha * zlnprt;
            let zalflp2 = zalflpr * zalflpr;
            let zalflp3 = zalflp2 * zalflpr;
            out[lev] = ptstar * (1.0 + zalflpr + 0.5 * zalflp2 + (1.0 / 6.0) * zalflp3);
        } else {
            out[lev] = ptf[nlev - 1];
        }
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn pppmer_point_f64(
    prpress: f64,
    porog: f64,
    ptstar: f64,
    pt0: f64,
    ldqnh: bool,
    rd: f64,
    rg: f64,
    extrap: &PpExtrapConfig,
) -> f64 {
    let ztx = extrap.ppgeop_t_max_k;
    let zty = extrap.ppgeop_t_min_k;
    let zdtdzsg = -RDTDZ1 / rg;

    let (ztstar, zalpha) = if ldqnh {
        let zt0 = extrap.qnh_t0_k;
        let zts = zt0 + (-zdtdzsg) * porog;
        let zorog = fortran_sign(porog.abs().max(1.0), porog);
        (zts, rd * (zt0 - zts) / zorog)
    } else {
        let zts = if ptstar < zty {
            0.5 * (zty + ptstar)
        } else if ptstar < ztx {
            ptstar
        } else {
            0.5 * (ztx + ptstar)
        };
        let mut zt0 = zts + zdtdzsg * porog;
        if ztx > zts && zt0 > ztx {
            zt0 = ztx;
        } else if ztx <= zts && zt0 > zts {
            zt0 = zts;
        } else {
            zt0 = pt0;
        }
        let zorog = fortran_sign(porog.abs().max(1.0), porog);
        (zts, rd * (zt0 - zts) / zorog)
    };

    if porog.abs() >= 0.001 {
        let zx = porog / (rd * ztstar);
        let zy = zalpha * zx;
        let zy2 = zy * zy;
        prpress * (zx * (1.0 - 0.5 * zy + (1.0 / 3.0) * zy2)).exp()
    } else {
        prpress
    }
}

/// Single-point OpenIFS `PPPMER` mean sea-level pressure reduction (`pppmer.F90`) with explicit
/// [`PpExtrapConfig`].
#[inline]
pub(crate) fn pppmer_point_with_config(
    prpress: f64,
    porog: f64,
    ptstar: f64,
    pt0: f64,
    ldqnh: bool,
    tc: CustomThermo,
    extrap: &PpExtrapConfig,
) -> f64 {
    pppmer_point_f64(prpress, porog, ptstar, pt0, ldqnh, tc.rd(), tc.g(), extrap)
}

#[inline]
#[allow(dead_code)]
pub(crate) fn pppmer_point(prpress: f64, porog: f64, ptstar: f64, pt0: f64, ldqnh: bool) -> f64 {
    pppmer_point_f64(
        prpress,
        porog,
        ptstar,
        pt0,
        ldqnh,
        RD,
        RG,
        &PpExtrapConfig::default(),
    )
}

// ---------------------------------------------------------------------------
// Public PP-chain building-block functions
// ---------------------------------------------------------------------------

/// Linear-in-pressure vertical interpolation (`PPINTP`, `KSLCT = 2`).
pub fn ppintp(
    state: &PpInitState,
    brackets: &PpLevelBrackets,
    values: &[f64],
    target_pressures: &[f64],
) -> Result<Vec<f64>> {
    validate_pp_inputs(state, brackets, values, target_pressures)?;
    let ncol = state.ncol;
    let nlev = state.nlev;
    let nout = brackets.nout;
    let mut out = vec![0.0_f64; ncol * nout];
    let mut pfldi = vec![0.0_f64; nlev + 1];

    for j in 0..ncol {
        let tables = col_tables_from_state(state, j);
        let vcol = &values[j * nlev..(j + 1) * nlev];
        pfldi[0] = vcol[0];
        pfldi[1..=nlev].copy_from_slice(vcol);
        let base = j * nout;
        for lev in 0..nout {
            let b = PpBracketPoint {
                klevb_half: brackets.klevb_half[base + lev],
                klevb_full: brackets.klevb[base + lev],
                ldbelo: brackets.ldbelo[base + lev],
                ldbels: brackets.ldbels[base + lev],
            };
            out[base + lev] = if b.ldbelo {
                vcol[nlev - 1]
            } else {
                ppintp_point(&tables, b, 2, target_pressures[base + lev], &pfldi)
            };
        }
    }
    Ok(out)
}

/// Quadratic top-level vertical interpolation kernel (`PPITPQ`, `KSL = 4`, in `ln(P)`).
///
/// Initializes interior/below levels with linear-in-`ln(P)` interpolation (`PPINTP`) and
/// applies OpenIFS `PPITPQ` quadratic polynomial fit to levels above the second full level.
pub fn ppitpq(
    state: &PpInitState,
    brackets: &PpLevelBrackets,
    values: &[f64],
    target_pressures: &[f64],
) -> Result<Vec<f64>> {
    validate_pp_inputs(state, brackets, values, target_pressures)?;
    let ncol = state.ncol;
    let nlev = state.nlev;
    let nout = brackets.nout;
    let mut out = vec![0.0_f64; ncol * nout];
    let mut pfldi = vec![0.0_f64; nlev + 1];

    for j in 0..ncol {
        let tables = col_tables_from_state(state, j);
        let vcol = &values[j * nlev..(j + 1) * nlev];
        pfldi[0] = vcol[0];
        pfldi[1..=nlev].copy_from_slice(vcol);
        let base = j * nout;
        for lev in 0..nout {
            let p = target_pressures[base + lev];
            if p <= 0.0 {
                return Err(FullposError::InvalidArgument(format!(
                    "ppitpq: target pressure must be positive, got {p}"
                )));
            }
            let lnp = p.ln();
            let b = PpBracketPoint {
                klevb_half: brackets.klevb_half[base + lev],
                klevb_full: brackets.klevb[base + lev],
                ldbelo: brackets.ldbelo[base + lev],
                ldbels: brackets.ldbels[base + lev],
            };
            let mut val = if b.ldbelo {
                vcol[nlev - 1]
            } else {
                ppintp_point(&tables, b, 4, lnp, &pfldi)
            };
            ppitpq_point(&tables, 4, lnp, &pfldi, &mut val);
            out[base + lev] = val;
        }
    }
    Ok(out)
}

/// Scalar/humidity vertical interpolation (`PPQ`).
pub fn ppq(
    state: &PpInitState,
    brackets: &PpLevelBrackets,
    values: &[f64],
    target_pressures: &[f64],
) -> Result<Vec<f64>> {
    validate_pp_inputs(state, brackets, values, target_pressures)?;
    let ncol = state.ncol;
    let nlev = state.nlev;
    let nout = brackets.nout;
    let mut out = vec![0.0_f64; ncol * nout];
    let mut zqf_buf = vec![0.0_f64; nlev + 1];
    let mut b_col = Vec::with_capacity(nout);

    for j in 0..ncol {
        let tables = col_tables_from_state(state, j);
        let base = j * nout;
        b_col.clear();
        for lev in 0..nout {
            b_col.push(PpBracketPoint {
                klevb_half: brackets.klevb_half[base + lev],
                klevb_full: brackets.klevb[base + lev],
                ldbelo: brackets.ldbelo[base + lev],
                ldbels: brackets.ldbels[base + lev],
            });
        }
        ppq_col(
            &tables,
            &b_col,
            &target_pressures[base..base + nout],
            &values[j * nlev..(j + 1) * nlev],
            &mut out[base..base + nout],
            &mut zqf_buf,
        );
    }
    Ok(out)
}

/// Horizontal wind `(u, v)` vertical interpolation (`PPUV`).
pub fn ppuv(
    state: &PpInitState,
    brackets: &PpLevelBrackets,
    u: &[f64],
    v: &[f64],
    target_pressures: &[f64],
) -> Result<(Vec<f64>, Vec<f64>)> {
    validate_pp_inputs(state, brackets, u, target_pressures)?;
    if v.len() != u.len() {
        return Err(FullposError::dim_mismatch(
            format!("v length {}", u.len()),
            v.len().to_string(),
        ));
    }
    let ncol = state.ncol;
    let nlev = state.nlev;
    let nout = brackets.nout;
    let mut u_out = vec![0.0_f64; ncol * nout];
    let mut v_out = vec![0.0_f64; ncol * nout];
    let mut zuf_buf = vec![0.0_f64; nlev + 1];
    let mut zvf_buf = vec![0.0_f64; nlev + 1];
    let mut lnp_col = vec![0.0_f64; nout];
    let mut b_col = Vec::with_capacity(nout);

    for j in 0..ncol {
        let tables = col_tables_from_state(state, j);
        let base = j * nout;
        b_col.clear();
        for lev in 0..nout {
            let p = target_pressures[base + lev];
            if p <= 0.0 {
                return Err(FullposError::InvalidArgument(format!(
                    "ppuv: target pressure must be positive, got {p}"
                )));
            }
            lnp_col[lev] = p.ln();
            b_col.push(PpBracketPoint {
                klevb_half: brackets.klevb_half[base + lev],
                klevb_full: brackets.klevb[base + lev],
                ldbelo: brackets.ldbelo[base + lev],
                ldbels: brackets.ldbels[base + lev],
            });
        }
        ppuv_col(
            &tables,
            &b_col,
            &lnp_col,
            &u[j * nlev..(j + 1) * nlev],
            &v[j * nlev..(j + 1) * nlev],
            &mut u_out[base..base + nout],
            &mut v_out[base..base + nout],
            &mut zuf_buf,
            &mut zvf_buf,
        );
    }
    Ok((u_out, v_out))
}

/// Temperature vertical interpolation with standard-lapse below-ground extrapolation (`PPT`).
pub fn ppt(
    state: &PpInitState,
    brackets: &PpLevelBrackets,
    temperature: &[f64],
    target_pressures: &[f64],
) -> Result<Vec<f64>> {
    ppt_impl(
        state,
        brackets,
        temperature,
        target_pressures,
        resolve_custom_thermo(None)?,
    )
}

/// Temperature vertical interpolation (`PPT`) with custom [`ThermodynamicConstants`].
pub fn ppt_with_constants(
    state: &PpInitState,
    brackets: &PpLevelBrackets,
    temperature: &[f64],
    target_pressures: &[f64],
    constants: &ThermodynamicConstants,
) -> Result<Vec<f64>> {
    ppt_impl(
        state,
        brackets,
        temperature,
        target_pressures,
        constants.into_effective_custom()?,
    )
}

fn ppt_impl(
    state: &PpInitState,
    brackets: &PpLevelBrackets,
    temperature: &[f64],
    target_pressures: &[f64],
    tc: CustomThermo,
) -> Result<Vec<f64>> {
    validate_pp_inputs(state, brackets, temperature, target_pressures)?;
    let rd = tc.rd();
    let rg = tc.g();
    let ncol = state.ncol;
    let nlev = state.nlev;
    let nout = brackets.nout;
    let mut out = vec![0.0_f64; ncol * nout];
    let pr0 = vec![rd; nlev];
    let mut ztf_buf = vec![0.0_f64; nlev + 1];
    let mut zr0_buf = vec![0.0_f64; nlev + 1];
    let mut lnp_col = vec![0.0_f64; nout];
    let mut b_col = Vec::with_capacity(nout);
    let mut custom_zp = [0.0_f64; 9];
    let icao_zp = resolve_icao_zp(rd, rg, tc.standard_surface_pressure(), &mut custom_zp);

    for j in 0..ncol {
        let tables = col_tables_from_state(state, j);
        let base = j * nout;
        let tcol = &temperature[j * nlev..(j + 1) * nlev];
        let tstar = tcol[nlev - 1];
        b_col.clear();
        for lev in 0..nout {
            let p = target_pressures[base + lev];
            if p <= 0.0 {
                return Err(FullposError::InvalidArgument(format!(
                    "ppt: target pressure must be positive, got {p}"
                )));
            }
            lnp_col[lev] = p.ln();
            b_col.push(PpBracketPoint {
                klevb_half: brackets.klevb_half[base + lev],
                klevb_full: brackets.klevb[base + lev],
                ldbelo: brackets.ldbelo[base + lev],
                ldbels: brackets.ldbels[base + lev],
            });
        }
        ppt_col_f64(
            &tables,
            &b_col,
            &target_pressures[base..base + nout],
            &lnp_col,
            true,
            0.0,
            tstar,
            tstar,
            &pr0,
            tcol,
            &mut out[base..base + nout],
            &mut ztf_buf,
            &mut zr0_buf,
            icao_zp,
            rd,
            rg,
            &PpExtrapConfig::default(),
        );
    }
    Ok(out)
}

/// Legacy temperature vertical interpolation (`PPT_OLD`).
pub fn ppt_old(
    state: &PpInitState,
    brackets: &PpLevelBrackets,
    temperature: &[f64],
    target_pressures: &[f64],
) -> Result<Vec<f64>> {
    ppt_old_impl(
        state,
        brackets,
        temperature,
        target_pressures,
        resolve_custom_thermo(None)?,
    )
}

/// Legacy temperature vertical interpolation (`PPT_OLD`) with custom [`ThermodynamicConstants`].
pub fn ppt_old_with_constants(
    state: &PpInitState,
    brackets: &PpLevelBrackets,
    temperature: &[f64],
    target_pressures: &[f64],
    constants: &ThermodynamicConstants,
) -> Result<Vec<f64>> {
    ppt_old_impl(
        state,
        brackets,
        temperature,
        target_pressures,
        constants.into_effective_custom()?,
    )
}

fn ppt_old_impl(
    state: &PpInitState,
    brackets: &PpLevelBrackets,
    temperature: &[f64],
    target_pressures: &[f64],
    tc: CustomThermo,
) -> Result<Vec<f64>> {
    validate_pp_inputs(state, brackets, temperature, target_pressures)?;
    let rd = tc.rd();
    let rg = tc.g();
    let ncol = state.ncol;
    let nlev = state.nlev;
    let nout = brackets.nout;
    let mut out = vec![0.0_f64; ncol * nout];
    let mut zptf_buf = vec![0.0_f64; nlev + 1];
    let mut b_col = Vec::with_capacity(nout);

    for j in 0..ncol {
        let tables = col_tables_from_state(state, j);
        let base = j * nout;
        let tcol = &temperature[j * nlev..(j + 1) * nlev];
        let tstar = tcol[nlev - 1];
        b_col.clear();
        for lev in 0..nout {
            let p = target_pressures[base + lev];
            if p <= 0.0 {
                return Err(FullposError::InvalidArgument(format!(
                    "ppt_old: target pressure must be positive, got {p}"
                )));
            }
            b_col.push(PpBracketPoint {
                klevb_half: brackets.klevb_half[base + lev],
                klevb_full: brackets.klevb[base + lev],
                ldbelo: brackets.ldbelo[base + lev],
                ldbels: brackets.ldbels[base + lev],
            });
        }
        ppt_old_col(
            &tables,
            &b_col,
            &target_pressures[base..base + nout],
            true,
            0.0,
            tstar,
            tstar,
            tcol,
            &mut out[base..base + nout],
            &mut zptf_buf,
            rd,
            rg,
        );
    }
    Ok(out)
}

/// Single-column OpenIFS CY49R1 `PP2DINT` (`pp2dint.F90:129-149`): linear interpolation with
/// linear upward extrapolation above the top full model level (`IBL = MAX(2, KLEVB)`) and
/// constant bottom full-level clamp below the lowest full level (`LDBELO`).
///
/// `slct == 2` interpolates linearly in `P`; `slct == 4` interpolates linearly in `ln(P)`.
#[inline]
pub(crate) fn pp2dint_col(
    tables: &PpColTables,
    brackets: &[PpBracketPoint],
    target_coord: &[f64],
    v_slice: &[f64],
    slct: usize,
    out: &mut [f64],
) {
    let nlev = tables.nlev;
    let bot = v_slice[nlev - 1];
    for (lev, (&b, &coord)) in brackets.iter().zip(target_coord.iter()).enumerate() {
        if b.ldbelo {
            out[lev] = bot;
        } else {
            let ibl = b.klevb_full.max(2);
            let iab = ibl - 1;
            let f_bl = v_slice[ibl - 1];
            let f_ab = v_slice[iab - 1];
            let df = f_bl - f_ab;
            let dx = coord - tables.prxp(ibl, slct);
            out[lev] = if !coord.is_finite() || !dx.is_finite() {
                f64::NAN
            } else if df == 0.0 || dx == 0.0 {
                f_bl
            } else {
                f_bl + df * dx * tables.prxpd(iab, slct)
            };
        }
    }
}

#[allow(clippy::too_many_arguments)]
#[inline(never)]
fn run_pp2dint_chunk(
    values: FloatSlice<'_>,
    ncol_offset: usize,
    nlev: usize,
    nout: usize,
    ak: &[f64],
    bk: &[f64],
    ps: &[f64],
    has_invalid_ps: bool,
    reversed: bool,
    prefix: &HybridTopPrefix,
    targets: FloatSlice<'_>,
    coord_1d: Option<&[f64]>,
    log_pressure: bool,
    slct: usize,
    err_ctx: &str,
    mut out_chunk: FloatOutSlice<'_>,
) -> Result<()> {
    let tile_cols = out_chunk.len() / nout;
    let mut presh = vec![0.0_f64; nlev + 1];
    let mut presf = vec![0.0_f64; nlev];
    let mut tables = PpColTables::new(nlev);
    let mut brackets = Vec::with_capacity(nout);
    let mut p_col = if targets.is_f32() {
        vec![0.0_f64; nout]
    } else {
        Vec::new()
    };
    let mut lnp_col = if coord_1d.is_none() && log_pressure {
        vec![0.0_f64; nout]
    } else {
        Vec::new()
    };
    let mut v_buf = if values.is_f32() {
        vec![0.0_f64; nlev]
    } else {
        Vec::new()
    };
    let mut v_rev = if reversed {
        Vec::with_capacity(nlev)
    } else {
        Vec::new()
    };
    let mut col_out = vec![0.0_f64; nout];

    for local_j in 0..tile_cols {
        let j = ncol_offset + local_j;
        let ps_j = ps[j];
        if has_invalid_ps && (!ps_j.is_finite() || ps_j <= 0.0) {
            if coord_1d.is_none() {
                validate_column_target_slice(targets, j * nout..(j + 1) * nout, err_ctx)?;
            }
            col_out.fill(f64::NAN);
            out_chunk.write_f64(local_j * nout..(local_j + 1) * nout, &col_out);
            continue;
        }
        compute_pp_pressures_col_with_prefix(ak, bk, ps_j, prefix, &mut presh, &mut presf);
        if log_pressure {
            tables.fill_ln_p_full_with_prefix(&presh, &presf, prefix);
        } else {
            tables.fill_linear_p_with_prefix(&presh, &presf, prefix);
        }
        brackets.clear();
        let coord_slice: &[f64] = if let Some(c1d) = coord_1d {
            let t_1d = targets.read_f64(0..nout, &mut p_col);
            for &p in t_1d {
                brackets.push(ppflev_point(&presh, &presf, p));
            }
            c1d
        } else {
            let range = j * nout..(j + 1) * nout;
            let t_slice: &[f64] = match targets {
                FloatSlice::F64(s) => {
                    let col = &s[range];
                    for &p in col {
                        if p.is_infinite() || p <= 0.0 {
                            return Err(FullposError::InvalidArgument(format!("{err_ctx}: {p}")));
                        }
                    }
                    col
                }
                FloatSlice::F32(s) => {
                    for (d, &v) in p_col.iter_mut().zip(s[range].iter()) {
                        let p = f64::from(v);
                        if p.is_infinite() || p <= 0.0 {
                            return Err(FullposError::InvalidArgument(format!("{err_ctx}: {p}")));
                        }
                        *d = p;
                    }
                    &p_col
                }
            };
            if log_pressure {
                for (k, &p) in t_slice.iter().enumerate() {
                    lnp_col[k] = fast_ln_f64(p);
                    brackets.push(ppflev_point(&presh, &presf, p));
                }
                lnp_col.as_slice()
            } else {
                for &p in t_slice {
                    brackets.push(ppflev_point(&presh, &presf, p));
                }
                t_slice
            }
        };
        let v_raw = values.read_f64(j * nlev..(j + 1) * nlev, &mut v_buf);
        let v_col = copy_ordered_f64(v_raw, reversed, &mut v_rev);
        pp2dint_col(&tables, &brackets, coord_slice, v_col, slct, &mut col_out);
        out_chunk.write_f64(local_j * nout..(local_j + 1) * nout, &col_out);
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
#[inline(never)]
fn run_pp2dint_tiled(
    values: FloatSlice<'_>,
    ncol: usize,
    nlev: usize,
    nout: usize,
    ak: &[f64],
    bk: &[f64],
    ps: &[f64],
    targets: FloatSlice<'_>,
    targets_are_1d: bool,
    log_pressure: bool,
    ctx: &str,
) -> Result<FloatOutBuf> {
    validate_batch_common(ncol, nlev, nout, ak, bk, ps)?;
    if nlev < 2 {
        return Err(FullposError::InvalidArgument(format!(
            "{ctx} requires at least 2 model levels, got {nlev}"
        )));
    }
    if values.len() != ncol * nlev {
        return Err(FullposError::dim_mismatch(
            format!("values length {} ({ncol}x{nlev})", ncol * nlev),
            values.len().to_string(),
        ));
    }
    let expected_tgt = if targets_are_1d { nout } else { ncol * nout };
    if targets.len() != expected_tgt {
        return Err(FullposError::dim_mismatch(
            format!("targets length {expected_tgt} ({ncol}x{nout})"),
            targets.len().to_string(),
        ));
    }
    let need_buf_1d = log_pressure || targets.is_f32();
    let lnp_1d: Vec<f64> = if targets_are_1d {
        let p_label = format!("{ctx}: level pressure must be positive and finite, got");
        let mut out_lnp = if need_buf_1d {
            Vec::with_capacity(nout)
        } else {
            Vec::new()
        };
        for k in 0..nout {
            let p = targets.get_f64(k);
            if !p.is_finite() || p <= 0.0 {
                return Err(FullposError::InvalidArgument(format!("{p_label}: {p}")));
            }
            if need_buf_1d {
                out_lnp.push(if log_pressure { p.ln() } else { p });
            }
        }
        out_lnp
    } else {
        Vec::new()
    };

    let (core, has_invalid_ps) = prepare_hybrid_geom_tolerant_checked(ak, bk, nlev, ps, ncol)?;
    let reversed = core.reversed;
    let (ak_c, bk_c) = orient_hybrid_ab(ak, bk, reversed);
    let ak_eff = ak_c.as_ref();
    let bk_eff = bk_c.as_ref();

    let slct = if log_pressure { 4 } else { 2 };
    let coord_1d: Option<&[f64]> = if targets_are_1d {
        Some(if log_pressure {
            &lnp_1d
        } else {
            match targets {
                FloatSlice::F64(s) => s,
                FloatSlice::F32(_) => &lnp_1d,
            }
        })
    } else {
        None
    };
    let p_label = format!("{ctx}: target pressure must be positive and finite, got");
    let prefix = HybridTopPrefix::build_pp(ak_eff, bk_eff);
    let mut out = FloatOutBuf::zeros(ncol * nout, values.is_f32());
    let par = should_parallelize(ncol * nlev.max(nout));
    let tile_cols = fullpos_core::runtime_config::vertical_tile_cols();
    out.for_each_chunk_mut(tile_cols * nout, par, |tile_idx, chunk| {
        run_pp2dint_chunk(
            values,
            tile_idx * tile_cols,
            nlev,
            nout,
            ak_eff,
            bk_eff,
            ps,
            has_invalid_ps,
            reversed,
            &prefix,
            targets,
            coord_1d,
            log_pressure,
            slct,
            &p_label,
            chunk,
        )
    })?;
    Ok(out)
}

/// 256-column tiled Rayon OpenIFS CY49R1 `PP2DINT` interpolation of `values` `(ncol, nlev)` to
/// 1D constant pressure `levels` \[Pa\] (`log_pressure = false` -> linear in `P`, `true` -> linear in `ln(P)`).
///
/// Linearly extrapolates above the top model full level and clamps to the lowest model full level
/// below surface (`pp2dint.F90`), with zero per-column heap allocation and native `f32`/`f64` support.
#[allow(clippy::too_many_arguments)]
pub fn pressure_pp2dint<T: FullposFloat>(
    values: &[T],
    ncol: usize,
    nlev: usize,
    ak: &[f64],
    bk: &[f64],
    ps: &[f64],
    levels: &[f64],
    log_pressure: bool,
) -> Result<Vec<T>> {
    run_pp2dint_tiled(
        FloatSlice::from_slice(values),
        ncol,
        nlev,
        levels.len(),
        ak,
        bk,
        ps,
        FloatSlice::F64(levels),
        true,
        log_pressure,
        "pressure_pp2dint",
    )
    .and_then(FloatOutBuf::into_vec)
}

/// 256-column tiled Rayon OpenIFS CY49R1 `PP2DINT` interpolation of `values` `(ncol, nlev)` to
/// per-column target pressures `(ncol, nout)` \[Pa\] (`log_pressure = false` -> linear in `P`,
/// `true` -> linear in `ln(P)`), with zero per-column heap allocation and native `f32`/`f64` support.
#[allow(clippy::too_many_arguments)]
pub fn column_pressure_pp2dint<T: FullposFloat>(
    values: &[T],
    ncol: usize,
    nlev: usize,
    nout: usize,
    ak: &[f64],
    bk: &[f64],
    ps: &[f64],
    targets: &[f64],
    log_pressure: bool,
) -> Result<Vec<T>> {
    run_pp2dint_tiled(
        FloatSlice::from_slice(values),
        ncol,
        nlev,
        nout,
        ak,
        bk,
        ps,
        FloatSlice::F64(targets),
        false,
        log_pressure,
        "column_pressure_pp2dint",
    )
    .and_then(FloatOutBuf::into_vec)
}

/// 256-column tiled Rayon OpenIFS CY49R1 `PP2DINT` interpolation to `f32`/`f64` per-column
/// target pressures via [`fullpos_core::FloatSliceRef`].
#[doc(hidden)]
#[allow(clippy::too_many_arguments)]
pub fn column_pressure_pp2dint_slices<T: FullposFloat>(
    values: &[T],
    ncol: usize,
    nlev: usize,
    nout: usize,
    ak: &[f64],
    bk: &[f64],
    ps: &[f64],
    targets: fullpos_core::FloatSliceRef<'_>,
    log_pressure: bool,
) -> Result<Vec<T>> {
    run_pp2dint_tiled(
        FloatSlice::from_slice(values),
        ncol,
        nlev,
        nout,
        ak,
        bk,
        ps,
        FloatSlice::from_ref(targets),
        false,
        log_pressure,
        "column_pressure_pp2dint",
    )
    .and_then(FloatOutBuf::into_vec)
}

/// 2D vertical interpolation helper (`PP2DINT`: linear extrapolation at top, surface clamp at bottom).
pub fn pp2dint(
    state: &PpInitState,
    brackets: &PpLevelBrackets,
    values: &[f64],
    target_pressures: &[f64],
) -> Result<Vec<f64>> {
    validate_pp_inputs(state, brackets, values, target_pressures)?;
    let ncol = state.ncol;
    let nlev = state.nlev;
    if nlev < 2 {
        return Err(FullposError::InvalidArgument(
            "pp2dint requires at least 2 model levels".to_string(),
        ));
    }
    let nout = brackets.nout;
    let mut out = vec![0.0_f64; ncol * nout];
    let mut pfldi = vec![0.0_f64; nlev + 1];

    for j in 0..ncol {
        let tables = col_tables_from_state(state, j);
        let vcol = &values[j * nlev..(j + 1) * nlev];
        pfldi[0] = vcol[0];
        pfldi[1..=nlev].copy_from_slice(vcol);
        let base = j * nout;
        for lev in 0..nout {
            let ldbelo = brackets.ldbelo[base + lev];
            out[base + lev] = if ldbelo {
                pfldi[nlev]
            } else {
                let ibl = brackets.klevb[base + lev].max(2);
                let iab = ibl - 1;
                let df = pfldi[ibl] - pfldi[iab];
                let target_p = target_pressures[base + lev];
                let dx = target_p - tables.prxp(ibl, 2);
                if !target_p.is_finite() || !dx.is_finite() {
                    f64::NAN
                } else if df == 0.0 || dx == 0.0 {
                    pfldi[ibl]
                } else {
                    pfldi[ibl] + df * dx * tables.prxpd(iab, 2)
                }
            };
        }
    }
    Ok(out)
}

/// Geopotential vertical interpolation & underground extrapolation (`PPGEOP`, `ppgeop.F90`).
pub fn ppgeop(
    state: &PpInitState,
    brackets: &PpLevelBrackets,
    phi_full: &[f64],
    temperature: &[f64],
    target_pressures: &[f64],
) -> Result<Vec<f64>> {
    ppgeop_impl(
        state,
        brackets,
        phi_full,
        temperature,
        target_pressures,
        resolve_custom_thermo(None)?,
    )
}

/// Geopotential vertical interpolation & underground extrapolation (`PPGEOP`) with custom [`ThermodynamicConstants`].
pub fn ppgeop_with_constants(
    state: &PpInitState,
    brackets: &PpLevelBrackets,
    phi_full: &[f64],
    temperature: &[f64],
    target_pressures: &[f64],
    constants: &ThermodynamicConstants,
) -> Result<Vec<f64>> {
    ppgeop_impl(
        state,
        brackets,
        phi_full,
        temperature,
        target_pressures,
        constants.into_effective_custom()?,
    )
}

fn ppgeop_impl(
    state: &PpInitState,
    brackets: &PpLevelBrackets,
    phi_full: &[f64],
    temperature: &[f64],
    target_pressures: &[f64],
    tc: CustomThermo,
) -> Result<Vec<f64>> {
    validate_pp_inputs(state, brackets, temperature, target_pressures)?;
    if phi_full.len() != temperature.len() {
        return Err(FullposError::dim_mismatch(
            format!("phi_full length {}", temperature.len()),
            phi_full.len().to_string(),
        ));
    }
    let rd = tc.rd();
    let rg = tc.g();
    let ncol = state.ncol;
    let nlev = state.nlev;
    let nlev_h = nlev + 1;
    let nout = brackets.nout;
    let mut out = vec![0.0_f64; ncol * nout];

    let mut lnpr = vec![0.0_f64; nlev];
    let mut alph = vec![0.0_f64; nlev];
    let mut zt_dep = vec![0.0_f64; nlev];
    let mut zsttf = vec![0.0_f64; nlev + 1];
    let mut zfldh = vec![0.0_f64; nlev_h];
    let mut zfldf = vec![0.0_f64; nlev];
    let mut lnp_col = vec![0.0_f64; nout];
    let mut b_col = Vec::with_capacity(nout);
    let r0 = vec![rd; nlev];
    let icao_zp = ppsta_icao_zp(rd, rg, tc.standard_surface_pressure());

    for j in 0..ncol {
        let tables = col_tables_from_state(state, j);
        let ph = &state.presh[j * nlev_h..(j + 1) * nlev_h];
        let tcol = &temperature[j * nlev..(j + 1) * nlev];
        let phicol = &phi_full[j * nlev..(j + 1) * nlev];

        // Compute lnpr and alph consistent with GPHPRE from half-level pressures.
        for k in 0..nlev {
            let p_top = ph[k];
            let p_bot = ph[k + 1];
            let (lr, al) = eval_gphpre_layer_fast(p_top, p_bot, k == 0, p_top <= 0.1, 0.1);
            lnpr[k] = lr;
            alph[k] = al;
        }

        // Recover column surface geopotential (orography) from bottom full-level geopotential.
        let orog = phicol[nlev - 1] - alph[nlev - 1] * rd * tcol[nlev - 1];
        let ptstar = tcol[nlev - 1];

        let base = j * nout;
        b_col.clear();
        for lev in 0..nout {
            let p = target_pressures[base + lev];
            if p <= 0.0 {
                return Err(FullposError::InvalidArgument(format!(
                    "ppgeop: target pressure must be positive, got {p}"
                )));
            }
            lnp_col[lev] = p.ln();
            b_col.push(PpBracketPoint {
                klevb_half: brackets.klevb_half[base + lev],
                klevb_full: brackets.klevb[base + lev],
                ldbelo: brackets.ldbelo[base + lev],
                ldbels: brackets.ldbels[base + lev],
            });
        }

        ppgeop_col_f64(
            &tables,
            &b_col,
            &target_pressures[base..base + nout],
            &lnp_col,
            orog,
            ptstar,
            &r0,
            &lnpr,
            &alph,
            tcol,
            &mut out[base..base + nout],
            &mut zt_dep,
            &mut zfldh,
            &mut zfldf,
            &mut zsttf,
            &icao_zp,
            rd,
            rg,
            &PpExtrapConfig::default(),
        );
    }
    Ok(out)
}

/// Mean sea-level pressure reduction (`PPPMER`, `pppmer.F90`).
pub fn pppmer(ps: &[f64], orog: &[f64], t_star: &[f64], t0: &[f64]) -> Result<Vec<f64>> {
    pppmer_impl(ps, orog, t_star, t0, resolve_custom_thermo(None)?)
}

/// Mean sea-level pressure reduction (`PPPMER`) with custom [`ThermodynamicConstants`].
pub fn pppmer_with_constants(
    ps: &[f64],
    orog: &[f64],
    t_star: &[f64],
    t0: &[f64],
    constants: &ThermodynamicConstants,
) -> Result<Vec<f64>> {
    pppmer_impl(ps, orog, t_star, t0, constants.into_effective_custom()?)
}

fn pppmer_impl(
    ps: &[f64],
    orog: &[f64],
    t_star: &[f64],
    t0: &[f64],
    tc: CustomThermo,
) -> Result<Vec<f64>> {
    let rd = tc.rd();
    let rg = tc.g();
    let ncol = ps.len();
    if orog.len() != ncol || t_star.len() != ncol || t0.len() != ncol {
        return Err(FullposError::dim_mismatch(
            format!("all inputs length {ncol}"),
            format!("({}, {}, {})", orog.len(), t_star.len(), t0.len()),
        ));
    }
    let def_extrap = PpExtrapConfig::default();
    let mut out = vec![0.0_f64; ncol];
    for j in 0..ncol {
        out[j] = pppmer_point_f64(ps[j], orog[j], t_star[j], t0[j], false, rd, rg, &def_extrap);
    }
    Ok(out)
}

fn validate_pp_inputs(
    state: &PpInitState,
    brackets: &PpLevelBrackets,
    values: &[f64],
    target_pressures: &[f64],
) -> Result<()> {
    if brackets.ncol != state.ncol {
        return Err(FullposError::dim_mismatch(
            format!("brackets.ncol == state.ncol ({})", state.ncol),
            brackets.ncol.to_string(),
        ));
    }
    let expected_in = state.ncol * state.nlev;
    if values.len() != expected_in {
        return Err(FullposError::dim_mismatch(
            format!("values length {expected_in}"),
            values.len().to_string(),
        ));
    }
    let expected_out = brackets.ncol * brackets.nout;
    if target_pressures.len() != expected_out {
        return Err(FullposError::dim_mismatch(
            format!("target_pressures length {expected_out}"),
            target_pressures.len().to_string(),
        ));
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// High-level batch dispatchers matching `_vertical_native` PyO3 endpoints
// ---------------------------------------------------------------------------

pub(crate) fn validate_batch_common(
    ncol: usize,
    nlev: usize,
    nout: usize,
    ak: &[f64],
    bk: &[f64],
    ps: &[f64],
) -> Result<()> {
    if ncol == 0 || nlev <= 1 || nout == 0 {
        return Err(FullposError::InvalidArgument(format!(
            "vertical PP interpolation requires ncol >= 1, nlev >= 2, nout >= 1; got ({ncol}, {nlev}, {nout})"
        )));
    }
    let ab_nlev = validate_hybrid_ab(ak, bk, 2)?;
    if ab_nlev != nlev {
        return Err(FullposError::dim_mismatch(
            format!("ak/bk length {}", nlev + 1),
            ak.len().to_string(),
        ));
    }
    if ps.len() != ncol {
        return Err(FullposError::dim_mismatch(
            format!("ps length {ncol}"),
            ps.len().to_string(),
        ));
    }
    Ok(())
}

#[derive(Clone, Copy)]
enum PpTargetKind<'a> {
    Uniform {
        levels: &'a [f64],
        lnp: &'a [f64],
    },
    Column {
        targets: FloatSlice<'a>,
        err_ctx: &'static str,
    },
    Hybrid {
        ak: &'a [f64],
        bk: &'a [f64],
    },
}

#[inline]
fn validate_column_target_slice(
    targets: FloatSlice<'_>,
    range: std::ops::Range<usize>,
    err_ctx: &str,
) -> Result<()> {
    match targets {
        FloatSlice::F64(s) => {
            for &p in &s[range] {
                if p.is_infinite() || p <= 0.0 {
                    return Err(FullposError::InvalidArgument(format!("{err_ctx}: {p}")));
                }
            }
        }
        FloatSlice::F32(s) => {
            for &v in &s[range] {
                let p = f64::from(v);
                if p.is_infinite() || p <= 0.0 {
                    return Err(FullposError::InvalidArgument(format!("{err_ctx}: {p}")));
                }
            }
        }
    }
    Ok(())
}

impl<'a> PpTargetKind<'a> {
    #[inline]
    fn precomputed_lnp(self) -> Option<&'a [f64]> {
        match self {
            Self::Uniform { lnp, .. } => Some(lnp),
            _ => None,
        }
    }

    #[inline]
    fn validate_col_targets(&self, j: usize, nout: usize) -> Result<()> {
        if let Self::Column { targets, err_ctx } = *self {
            validate_column_target_slice(targets, j * nout..(j + 1) * nout, err_ctx)?;
        }
        Ok(())
    }

    #[inline]
    fn fill_p_col<'b>(&self, j: usize, ps_j: f64, p_buf: &'b mut [f64]) -> Result<&'b [f64]>
    where
        'a: 'b,
    {
        match *self {
            Self::Uniform { levels, .. } => Ok(levels),
            Self::Column { targets, err_ctx } => {
                let nout = p_buf.len();
                let range = j * nout..(j + 1) * nout;
                match targets {
                    FloatSlice::F64(s) => {
                        let col = &s[range];
                        for &p in col {
                            if p.is_infinite() || p <= 0.0 {
                                return Err(FullposError::InvalidArgument(format!(
                                    "{err_ctx}: {p}"
                                )));
                            }
                        }
                        Ok(col)
                    }
                    FloatSlice::F32(s) => {
                        for (d, &v) in p_buf.iter_mut().zip(s[range].iter()) {
                            let p = f64::from(v);
                            if p.is_infinite() || p <= 0.0 {
                                return Err(FullposError::InvalidArgument(format!(
                                    "{err_ctx}: {p}"
                                )));
                            }
                            *d = p;
                        }
                        Ok(p_buf)
                    }
                }
            }
            Self::Hybrid { ak, bk } => {
                fill_hybrid_target_pressures_col(ps_j, ak, bk, p_buf, j)?;
                Ok(p_buf)
            }
        }
    }
}

#[derive(Clone, Copy)]
#[expect(
    clippy::large_enum_variant,
    reason = "single Copy dispatch tag per call; boxing CustomThermo would break Copy and add heap allocation"
)]
enum PpScalarOpKind {
    Ppq,
    Ppt {
        tc: CustomThermo,
        extrap: PpExtrapConfig,
    },
}

impl PpScalarOpKind {
    #[inline]
    fn need_lnp(self) -> bool {
        matches!(self, Self::Ppt { .. })
    }

    #[inline]
    fn fill_tables(
        self,
        tables: &mut PpColTables,
        presh: &[f64],
        presf: &[f64],
        prefix: &HybridTopPrefix,
    ) {
        match self {
            Self::Ppq => tables.fill_linear_p_with_prefix(presh, presf, prefix),
            Self::Ppt { .. } => tables.fill_for_ppt_with_prefix(presh, presf, prefix),
        }
    }
}

fn validate_positive_levels(levels: &[f64], ctx: &str) -> Result<()> {
    for &p in levels {
        if !p.is_finite() || p <= 0.0 {
            return Err(FullposError::InvalidArgument(format!("{ctx}: {p}")));
        }
    }
    Ok(())
}

fn validate_positive_levels_with_ln(levels: &[f64], ctx: &str) -> Result<Vec<f64>> {
    let mut lnp_levels = Vec::with_capacity(levels.len());
    for &p in levels {
        if !p.is_finite() || p <= 0.0 {
            return Err(FullposError::InvalidArgument(format!("{ctx}: {p}")));
        }
        lnp_levels.push(p.ln());
    }
    Ok(lnp_levels)
}

#[allow(clippy::too_many_arguments)]
#[inline(never)]
fn run_pp_scalar_chunk(
    values: FloatSlice<'_>,
    col_start: usize,
    nlev: usize,
    nout: usize,
    ak: &[f64],
    bk: &[f64],
    ps: &[f64],
    reversed: bool,
    prefix: &HybridTopPrefix,
    target: PpTargetKind<'_>,
    op: PpScalarOpKind,
    mut out_chunk: FloatOutSlice<'_>,
) -> Result<()> {
    let chunk_cols = out_chunk.len() / nout;
    let mut presh = vec![0.0_f64; nlev + 1];
    let mut presf = vec![0.0_f64; nlev];
    let mut tables = PpColTables::new(nlev);
    let mut p_buf = vec![0.0_f64; nout];
    let mut lnp_buf = if target.precomputed_lnp().is_none() && op.need_lnp() {
        vec![0.0_f64; nout]
    } else {
        Vec::new()
    };
    let mut brackets = Vec::with_capacity(nout);
    let mut col_vals = if values.is_f32() {
        vec![0.0_f64; nlev]
    } else {
        Vec::new()
    };
    let mut col_rev = if reversed {
        Vec::with_capacity(nlev)
    } else {
        Vec::new()
    };
    let mut col_out = vec![0.0_f64; nout];
    let mut buf1 = vec![0.0_f64; nlev + 1];
    let mut buf2 = if matches!(op, PpScalarOpKind::Ppt { .. }) {
        vec![0.0_f64; nlev + 1]
    } else {
        Vec::new()
    };
    let mut custom_zp = [0.0_f64; 9];
    let (pr0, icao_zp): (Vec<f64>, &[f64; 9]) = match op {
        PpScalarOpKind::Ppt { tc, .. } => (
            vec![tc.rd(); nlev],
            resolve_icao_zp(
                tc.rd(),
                tc.g(),
                tc.standard_surface_pressure(),
                &mut custom_zp,
            ),
        ),
        PpScalarOpKind::Ppq => (Vec::new(), &PPSTA_ICAO_ZP),
    };

    for local_j in 0..chunk_cols {
        let j = col_start + local_j;
        let ps_j = ps[j];
        if !ps_j.is_finite() || ps_j <= 0.0 {
            target.validate_col_targets(j, nout)?;
            col_out.fill(f64::NAN);
            out_chunk.write_f64(local_j * nout..(local_j + 1) * nout, &col_out);
            continue;
        }
        let p_slice = target.fill_p_col(j, ps_j, &mut p_buf)?;
        compute_pp_pressures_col_with_prefix(ak, bk, ps_j, prefix, &mut presh, &mut presf);
        op.fill_tables(&mut tables, &presh, &presf, prefix);
        brackets.clear();
        let lnp_slice: &[f64] = if let Some(pre) = target.precomputed_lnp() {
            for &p in p_slice {
                brackets.push(ppflev_point(&presh, &presf, p));
            }
            pre
        } else if op.need_lnp() {
            let lnp_out = &mut lnp_buf[..p_slice.len()];
            for (lnp_dst, &p) in lnp_out.iter_mut().zip(p_slice.iter()) {
                *lnp_dst = p.ln();
                brackets.push(ppflev_point(&presh, &presf, p));
            }
            lnp_out
        } else {
            for &p in p_slice {
                brackets.push(ppflev_point(&presh, &presf, p));
            }
            &[]
        };
        let v_raw = values.read_f64(j * nlev..(j + 1) * nlev, &mut col_vals);
        let v_col = copy_ordered_f64(v_raw, reversed, &mut col_rev);
        match op {
            PpScalarOpKind::Ppq => {
                ppq_col(&tables, &brackets, p_slice, v_col, &mut col_out, &mut buf1);
            }
            PpScalarOpKind::Ppt { tc, extrap } => {
                let tstar = v_col[nlev - 1];
                ppt_col_f64(
                    &tables,
                    &brackets,
                    p_slice,
                    lnp_slice,
                    true,
                    0.0,
                    tstar,
                    tstar,
                    &pr0,
                    v_col,
                    &mut col_out,
                    &mut buf1,
                    &mut buf2,
                    icao_zp,
                    tc.rd(),
                    tc.g(),
                    &extrap,
                );
            }
        }
        out_chunk.write_f64(local_j * nout..(local_j + 1) * nout, &col_out);
    }
    Ok(())
}

#[inline]
fn pp_chunk_cols(ncol: usize, nlev: usize, nout: usize, par: bool) -> usize {
    if !par {
        return ncol.max(1);
    }
    let nthreads = fullpos_core::active_rayon_threads().max(1);
    let max_cols = 4096_usize;
    let min_cols = (PAR_WORK_THRESHOLD / nlev.max(nout).max(1)).clamp(256, max_cols);
    (ncol / (nthreads * 4)).clamp(min_cols, max_cols)
}

#[allow(clippy::too_many_arguments)]
#[inline(never)]
fn run_pp_tiled_scalar(
    values: FloatSlice<'_>,
    ncol: usize,
    nlev: usize,
    nout: usize,
    ak: &[f64],
    bk: &[f64],
    ps: &[f64],
    target: PpTargetKind<'_>,
    op: PpScalarOpKind,
) -> Result<FloatOutBuf> {
    let (core, _) = prepare_hybrid_geom_tolerant_checked(ak, bk, nlev, ps, ncol)?;
    let reversed = core.reversed;
    let (ak_c, bk_c) = orient_hybrid_ab(ak, bk, reversed);
    let ak_eff = ak_c.as_ref();
    let bk_eff = bk_c.as_ref();
    let prefix = HybridTopPrefix::build_pp(ak_eff, bk_eff);
    let mut out = FloatOutBuf::zeros(ncol * nout, values.is_f32());
    let par = should_parallelize(ncol * nlev.max(nout));
    let cols_per_chunk = pp_chunk_cols(ncol, nlev, nout, par);
    out.for_each_chunk_mut(cols_per_chunk * nout, par, |chunk_idx, chunk| {
        run_pp_scalar_chunk(
            values,
            chunk_idx * cols_per_chunk,
            nlev,
            nout,
            ak_eff,
            bk_eff,
            ps,
            reversed,
            &prefix,
            target,
            op,
            chunk,
        )
    })?;
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
#[inline(never)]
fn run_pp_uv_chunk(
    u: FloatSlice<'_>,
    v: FloatSlice<'_>,
    col_start: usize,
    nlev: usize,
    nout: usize,
    ak: &[f64],
    bk: &[f64],
    ps: &[f64],
    reversed: bool,
    prefix: &HybridTopPrefix,
    target: PpTargetKind<'_>,
    mut u_chunk: FloatOutSlice<'_>,
    mut v_chunk: FloatOutSlice<'_>,
) -> Result<()> {
    let chunk_cols = u_chunk.len() / nout;
    let mut presh = vec![0.0_f64; nlev + 1];
    let mut presf = vec![0.0_f64; nlev];
    let mut tables = PpColTables::new(nlev);
    let mut p_buf = vec![0.0_f64; nout];
    let mut lnp_buf = if target.precomputed_lnp().is_none() {
        vec![0.0_f64; nout]
    } else {
        Vec::new()
    };
    let mut brackets = Vec::with_capacity(nout);
    let mut u_col = if u.is_f32() {
        vec![0.0_f64; nlev]
    } else {
        Vec::new()
    };
    let mut v_col = if v.is_f32() {
        vec![0.0_f64; nlev]
    } else {
        Vec::new()
    };
    let mut u_rev = if reversed {
        Vec::with_capacity(nlev)
    } else {
        Vec::new()
    };
    let mut v_rev = if reversed {
        Vec::with_capacity(nlev)
    } else {
        Vec::new()
    };
    let mut uo_col = vec![0.0_f64; nout];
    let mut vo_col = vec![0.0_f64; nout];
    let mut zuf_buf = vec![0.0_f64; nlev + 1];
    let mut zvf_buf = vec![0.0_f64; nlev + 1];

    for local_j in 0..chunk_cols {
        let j = col_start + local_j;
        let ps_j = ps[j];
        if !ps_j.is_finite() || ps_j <= 0.0 {
            target.validate_col_targets(j, nout)?;
            uo_col.fill(f64::NAN);
            vo_col.fill(f64::NAN);
            let dst_range = local_j * nout..(local_j + 1) * nout;
            u_chunk.write_f64(dst_range.clone(), &uo_col);
            v_chunk.write_f64(dst_range, &vo_col);
            continue;
        }
        let p_slice = target.fill_p_col(j, ps_j, &mut p_buf)?;
        compute_pp_pressures_col_with_prefix(ak, bk, ps_j, prefix, &mut presh, &mut presf);
        tables.fill_ln_p_full_with_prefix(&presh, &presf, prefix);
        brackets.clear();
        let lnp_slice: &[f64] = if let Some(pre) = target.precomputed_lnp() {
            for &p in p_slice {
                brackets.push(ppflev_point(&presh, &presf, p));
            }
            pre
        } else {
            let lnp_out = &mut lnp_buf[..p_slice.len()];
            for (lnp_dst, &p) in lnp_out.iter_mut().zip(p_slice.iter()) {
                *lnp_dst = p.ln();
                brackets.push(ppflev_point(&presh, &presf, p));
            }
            lnp_out
        };
        let u_raw = u.read_f64(j * nlev..(j + 1) * nlev, &mut u_col);
        let v_raw = v.read_f64(j * nlev..(j + 1) * nlev, &mut v_col);
        let u_s = copy_ordered_f64(u_raw, reversed, &mut u_rev);
        let v_s = copy_ordered_f64(v_raw, reversed, &mut v_rev);
        ppuv_col(
            &tables,
            &brackets,
            lnp_slice,
            u_s,
            v_s,
            &mut uo_col,
            &mut vo_col,
            &mut zuf_buf,
            &mut zvf_buf,
        );
        let dst_range = local_j * nout..(local_j + 1) * nout;
        u_chunk.write_f64(dst_range.clone(), &uo_col);
        v_chunk.write_f64(dst_range, &vo_col);
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
#[inline(never)]
fn run_pp_tiled_uv(
    u: FloatSlice<'_>,
    v: FloatSlice<'_>,
    ncol: usize,
    nlev: usize,
    nout: usize,
    ak: &[f64],
    bk: &[f64],
    ps: &[f64],
    target: PpTargetKind<'_>,
) -> Result<(FloatOutBuf, FloatOutBuf)> {
    let (core, _) = prepare_hybrid_geom_tolerant_checked(ak, bk, nlev, ps, ncol)?;
    let reversed = core.reversed;
    let (ak_c, bk_c) = orient_hybrid_ab(ak, bk, reversed);
    let ak_eff = ak_c.as_ref();
    let bk_eff = bk_c.as_ref();
    let prefix = HybridTopPrefix::build_pp(ak_eff, bk_eff);
    let mut u_out = FloatOutBuf::zeros(ncol * nout, u.is_f32());
    let mut v_out = FloatOutBuf::zeros(ncol * nout, v.is_f32());
    let par = should_parallelize(ncol * nlev.max(nout));
    let cols_per_chunk = pp_chunk_cols(ncol, nlev, nout, par);
    FloatOutBuf::for_each_pair_chunk_mut(
        &mut u_out,
        &mut v_out,
        cols_per_chunk * nout,
        par,
        |chunk_idx, uc, vc| {
            run_pp_uv_chunk(
                u,
                v,
                chunk_idx * cols_per_chunk,
                nlev,
                nout,
                ak_eff,
                bk_eff,
                ps,
                reversed,
                &prefix,
                target,
                uc,
                vc,
            )
        },
    )?;
    Ok((u_out, v_out))
}

#[inline(never)]
fn pressure_ppq_erased(
    values: FloatSlice<'_>,
    ncol: usize,
    nlev: usize,
    ak: &[f64],
    bk: &[f64],
    ps: &[f64],
    levels: &[f64],
) -> Result<FloatOutBuf> {
    let nout = levels.len();
    validate_batch_common(ncol, nlev, nout, ak, bk, ps)?;
    if values.len() != ncol * nlev {
        return Err(FullposError::dim_mismatch(
            format!("values length {} ({ncol}x{nlev})", ncol * nlev),
            values.len().to_string(),
        ));
    }
    validate_positive_levels(
        levels,
        "pressure_ppq: level pressure must be positive and finite, got",
    )?;
    run_pp_tiled_scalar(
        values,
        ncol,
        nlev,
        nout,
        ak,
        bk,
        ps,
        PpTargetKind::Uniform { levels, lnp: &[] },
        PpScalarOpKind::Ppq,
    )
}

/// Interpolate scalar fields `(ncol, nlev)` to 1D constant pressure levels using `PPQ`.
pub fn pressure_ppq<T: FullposFloat>(
    values: &[T],
    ncol: usize,
    nlev: usize,
    ak: &[f64],
    bk: &[f64],
    ps: &[f64],
    levels: &[f64],
) -> Result<Vec<T>> {
    pressure_ppq_erased(
        FloatSlice::from_slice(values),
        ncol,
        nlev,
        ak,
        bk,
        ps,
        levels,
    )
    .and_then(FloatOutBuf::into_vec)
}

/// Interpolate temperature `(ncol, nlev)` to 1D constant pressure levels using `PPT`.
pub fn pressure_ppt<T: FullposFloat>(
    values: &[T],
    ncol: usize,
    nlev: usize,
    ak: &[f64],
    bk: &[f64],
    ps: &[f64],
    levels: &[f64],
) -> Result<Vec<T>> {
    pressure_ppt_erased(
        FloatSlice::from_slice(values),
        ncol,
        nlev,
        ak,
        bk,
        ps,
        levels,
        resolve_custom_thermo(None)?,
        PpExtrapConfig::default(),
    )
    .and_then(FloatOutBuf::into_vec)
}

/// Interpolate temperature `(ncol, nlev)` to 1D constant pressure levels using `PPT` with custom
/// [`ThermodynamicConstants`].
#[allow(clippy::too_many_arguments)]
pub fn pressure_ppt_with_constants<T: FullposFloat>(
    values: &[T],
    ncol: usize,
    nlev: usize,
    ak: &[f64],
    bk: &[f64],
    ps: &[f64],
    levels: &[f64],
    constants: &ThermodynamicConstants,
) -> Result<Vec<T>> {
    pressure_ppt_erased(
        FloatSlice::from_slice(values),
        ncol,
        nlev,
        ak,
        bk,
        ps,
        levels,
        constants.into_effective_custom()?,
        PpExtrapConfig::default(),
    )
    .and_then(FloatOutBuf::into_vec)
}

/// Interpolate temperature `(ncol, nlev)` to 1D constant pressure levels using `PPT` with optional
/// [`ThermodynamicConstants`] and explicit [`PpExtrapConfig`].
#[allow(clippy::too_many_arguments)]
pub fn pressure_ppt_with_config<T: FullposFloat>(
    values: &[T],
    ncol: usize,
    nlev: usize,
    ak: &[f64],
    bk: &[f64],
    ps: &[f64],
    levels: &[f64],
    constants: Option<&ThermodynamicConstants>,
    extrap: &PpExtrapConfig,
) -> Result<Vec<T>> {
    pressure_ppt_erased(
        FloatSlice::from_slice(values),
        ncol,
        nlev,
        ak,
        bk,
        ps,
        levels,
        resolve_custom_thermo(constants)?,
        *extrap,
    )
    .and_then(FloatOutBuf::into_vec)
}

#[allow(clippy::too_many_arguments)]
#[inline(never)]
fn pressure_ppt_erased(
    values: FloatSlice<'_>,
    ncol: usize,
    nlev: usize,
    ak: &[f64],
    bk: &[f64],
    ps: &[f64],
    levels: &[f64],
    tc: CustomThermo,
    extrap: PpExtrapConfig,
) -> Result<FloatOutBuf> {
    extrap.validate()?;
    let nout = levels.len();
    validate_batch_common(ncol, nlev, nout, ak, bk, ps)?;
    if values.len() != ncol * nlev {
        return Err(FullposError::dim_mismatch(
            format!("values length {} ({ncol}x{nlev})", ncol * nlev),
            values.len().to_string(),
        ));
    }
    let lnp_levels = validate_positive_levels_with_ln(
        levels,
        "pressure_ppt: level pressure must be positive and finite, got",
    )?;
    run_pp_tiled_scalar(
        values,
        ncol,
        nlev,
        nout,
        ak,
        bk,
        ps,
        PpTargetKind::Uniform {
            levels,
            lnp: &lnp_levels,
        },
        PpScalarOpKind::Ppt { tc, extrap },
    )
}

#[allow(clippy::too_many_arguments)]
#[inline(never)]
fn pressure_ppuv_erased(
    u: FloatSlice<'_>,
    v: FloatSlice<'_>,
    ncol: usize,
    nlev: usize,
    ak: &[f64],
    bk: &[f64],
    ps: &[f64],
    levels: &[f64],
) -> Result<(FloatOutBuf, FloatOutBuf)> {
    let nout = levels.len();
    validate_batch_common(ncol, nlev, nout, ak, bk, ps)?;
    if u.len() != ncol * nlev || v.len() != ncol * nlev {
        return Err(FullposError::dim_mismatch(
            format!("u and v length {} ({ncol}x{nlev})", ncol * nlev),
            format!("({}, {})", u.len(), v.len()),
        ));
    }
    let lnp_levels = validate_positive_levels_with_ln(
        levels,
        "pressure_ppuv: level pressure must be positive and finite, got",
    )?;
    run_pp_tiled_uv(
        u,
        v,
        ncol,
        nlev,
        nout,
        ak,
        bk,
        ps,
        PpTargetKind::Uniform {
            levels,
            lnp: &lnp_levels,
        },
    )
}

/// Interpolate `(u, v)` winds `(ncol, nlev)` to 1D constant pressure levels using `PPUV`.
#[allow(clippy::too_many_arguments)]
pub fn pressure_ppuv<T: FullposFloat>(
    u: &[T],
    v: &[T],
    ncol: usize,
    nlev: usize,
    ak: &[f64],
    bk: &[f64],
    ps: &[f64],
    levels: &[f64],
) -> Result<(Vec<T>, Vec<T>)> {
    let (uo, vo) = pressure_ppuv_erased(
        FloatSlice::from_slice(u),
        FloatSlice::from_slice(v),
        ncol,
        nlev,
        ak,
        bk,
        ps,
        levels,
    )?;
    Ok((uo.into_vec()?, vo.into_vec()?))
}

#[allow(clippy::too_many_arguments)]
#[inline(never)]
fn column_pressure_ppq_erased(
    values: FloatSlice<'_>,
    ncol: usize,
    nlev: usize,
    nout: usize,
    ak: &[f64],
    bk: &[f64],
    ps: &[f64],
    targets: FloatSlice<'_>,
) -> Result<FloatOutBuf> {
    validate_batch_common(ncol, nlev, nout, ak, bk, ps)?;
    if values.len() != ncol * nlev {
        return Err(FullposError::dim_mismatch(
            format!("values length {} ({ncol}x{nlev})", ncol * nlev),
            values.len().to_string(),
        ));
    }
    if targets.len() != ncol * nout {
        return Err(FullposError::dim_mismatch(
            format!("targets length {} ({ncol}x{nout})", ncol * nout),
            targets.len().to_string(),
        ));
    }
    run_pp_tiled_scalar(
        values,
        ncol,
        nlev,
        nout,
        ak,
        bk,
        ps,
        PpTargetKind::Column {
            targets,
            err_ctx: "column_pressure_ppq: target pressure must be positive and finite, got",
        },
        PpScalarOpKind::Ppq,
    )
}

/// Interpolate scalar fields `(ncol, nlev)` to per-column target pressures `(ncol, nout)` using `PPQ`.
#[allow(clippy::too_many_arguments)]
pub fn column_pressure_ppq<T: FullposFloat>(
    values: &[T],
    ncol: usize,
    nlev: usize,
    nout: usize,
    ak: &[f64],
    bk: &[f64],
    ps: &[f64],
    targets: &[f64],
) -> Result<Vec<T>> {
    column_pressure_ppq_erased(
        FloatSlice::from_slice(values),
        ncol,
        nlev,
        nout,
        ak,
        bk,
        ps,
        FloatSlice::F64(targets),
    )
    .and_then(FloatOutBuf::into_vec)
}

/// Interpolate scalar fields `(ncol, nlev)` to `f32`/`f64` per-column target pressures via
/// [`fullpos_core::FloatSliceRef`] using `PPQ`.
#[doc(hidden)]
#[allow(clippy::too_many_arguments)]
pub fn column_pressure_ppq_slices<T: FullposFloat>(
    values: &[T],
    ncol: usize,
    nlev: usize,
    nout: usize,
    ak: &[f64],
    bk: &[f64],
    ps: &[f64],
    targets: fullpos_core::FloatSliceRef<'_>,
) -> Result<Vec<T>> {
    column_pressure_ppq_erased(
        FloatSlice::from_slice(values),
        ncol,
        nlev,
        nout,
        ak,
        bk,
        ps,
        FloatSlice::from_ref(targets),
    )
    .and_then(FloatOutBuf::into_vec)
}

/// Interpolate temperature `(ncol, nlev)` to per-column target pressures `(ncol, nout)` using `PPT`.
#[allow(clippy::too_many_arguments)]
pub fn column_pressure_ppt<T: FullposFloat>(
    values: &[T],
    ncol: usize,
    nlev: usize,
    nout: usize,
    ak: &[f64],
    bk: &[f64],
    ps: &[f64],
    targets: &[f64],
) -> Result<Vec<T>> {
    column_pressure_ppt_erased(
        FloatSlice::from_slice(values),
        ncol,
        nlev,
        nout,
        ak,
        bk,
        ps,
        FloatSlice::F64(targets),
        resolve_custom_thermo(None)?,
        PpExtrapConfig::default(),
    )
    .and_then(FloatOutBuf::into_vec)
}

/// Interpolate temperature `(ncol, nlev)` to 2D per-column target pressures `(ncol, nout)` using
/// `PPT` with custom [`ThermodynamicConstants`].
#[allow(clippy::too_many_arguments)]
pub fn column_pressure_ppt_with_constants<T: FullposFloat>(
    values: &[T],
    ncol: usize,
    nlev: usize,
    nout: usize,
    ak: &[f64],
    bk: &[f64],
    ps: &[f64],
    targets: &[f64],
    constants: &ThermodynamicConstants,
) -> Result<Vec<T>> {
    column_pressure_ppt_erased(
        FloatSlice::from_slice(values),
        ncol,
        nlev,
        nout,
        ak,
        bk,
        ps,
        FloatSlice::F64(targets),
        constants.into_effective_custom()?,
        PpExtrapConfig::default(),
    )
    .and_then(FloatOutBuf::into_vec)
}

/// Interpolate temperature `(ncol, nlev)` to 2D per-column target pressures `(ncol, nout)` using
/// `PPT` with optional [`ThermodynamicConstants`] and explicit [`PpExtrapConfig`].
#[allow(clippy::too_many_arguments)]
pub fn column_pressure_ppt_with_config<T: FullposFloat>(
    values: &[T],
    ncol: usize,
    nlev: usize,
    nout: usize,
    ak: &[f64],
    bk: &[f64],
    ps: &[f64],
    targets: &[f64],
    constants: Option<&ThermodynamicConstants>,
    extrap: &PpExtrapConfig,
) -> Result<Vec<T>> {
    column_pressure_ppt_erased(
        FloatSlice::from_slice(values),
        ncol,
        nlev,
        nout,
        ak,
        bk,
        ps,
        FloatSlice::F64(targets),
        resolve_custom_thermo(constants)?,
        *extrap,
    )
    .and_then(FloatOutBuf::into_vec)
}

/// Interpolate temperature `(ncol, nlev)` to `f32`/`f64` 2D per-column target pressures via
/// [`fullpos_core::FloatSliceRef`] using `PPT`.
#[doc(hidden)]
#[allow(clippy::too_many_arguments)]
pub fn column_pressure_ppt_with_config_slices<T: FullposFloat>(
    values: &[T],
    ncol: usize,
    nlev: usize,
    nout: usize,
    ak: &[f64],
    bk: &[f64],
    ps: &[f64],
    targets: fullpos_core::FloatSliceRef<'_>,
    constants: Option<&ThermodynamicConstants>,
    extrap: &PpExtrapConfig,
) -> Result<Vec<T>> {
    column_pressure_ppt_erased(
        FloatSlice::from_slice(values),
        ncol,
        nlev,
        nout,
        ak,
        bk,
        ps,
        FloatSlice::from_ref(targets),
        resolve_custom_thermo(constants)?,
        *extrap,
    )
    .and_then(FloatOutBuf::into_vec)
}

#[allow(clippy::too_many_arguments)]
#[inline(never)]
fn column_pressure_ppt_erased(
    values: FloatSlice<'_>,
    ncol: usize,
    nlev: usize,
    nout: usize,
    ak: &[f64],
    bk: &[f64],
    ps: &[f64],
    targets: FloatSlice<'_>,
    tc: CustomThermo,
    extrap: PpExtrapConfig,
) -> Result<FloatOutBuf> {
    extrap.validate()?;
    validate_batch_common(ncol, nlev, nout, ak, bk, ps)?;
    if values.len() != ncol * nlev {
        return Err(FullposError::dim_mismatch(
            format!("values length {} ({ncol}x{nlev})", ncol * nlev),
            values.len().to_string(),
        ));
    }
    if targets.len() != ncol * nout {
        return Err(FullposError::dim_mismatch(
            format!("targets length {} ({ncol}x{nout})", ncol * nout),
            targets.len().to_string(),
        ));
    }
    run_pp_tiled_scalar(
        values,
        ncol,
        nlev,
        nout,
        ak,
        bk,
        ps,
        PpTargetKind::Column {
            targets,
            err_ctx: "column_pressure_ppt: target pressure must be positive and finite, got",
        },
        PpScalarOpKind::Ppt { tc, extrap },
    )
}

#[allow(clippy::too_many_arguments)]
#[inline(never)]
fn column_pressure_ppuv_erased(
    u: FloatSlice<'_>,
    v: FloatSlice<'_>,
    ncol: usize,
    nlev: usize,
    nout: usize,
    ak: &[f64],
    bk: &[f64],
    ps: &[f64],
    targets: FloatSlice<'_>,
) -> Result<(FloatOutBuf, FloatOutBuf)> {
    validate_batch_common(ncol, nlev, nout, ak, bk, ps)?;
    if u.len() != ncol * nlev || v.len() != ncol * nlev {
        return Err(FullposError::dim_mismatch(
            format!("u and v length {} ({ncol}x{nlev})", ncol * nlev),
            format!("({}, {})", u.len(), v.len()),
        ));
    }
    if targets.len() != ncol * nout {
        return Err(FullposError::dim_mismatch(
            format!("targets length {} ({ncol}x{nout})", ncol * nout),
            targets.len().to_string(),
        ));
    }
    run_pp_tiled_uv(
        u,
        v,
        ncol,
        nlev,
        nout,
        ak,
        bk,
        ps,
        PpTargetKind::Column {
            targets,
            err_ctx: "column_pressure_ppuv: target pressure must be positive and finite, got",
        },
    )
}

/// Interpolate `(u, v)` winds `(ncol, nlev)` to per-column target pressures `(ncol, nout)` using `PPUV`.
#[allow(clippy::too_many_arguments)]
pub fn column_pressure_ppuv<T: FullposFloat>(
    u: &[T],
    v: &[T],
    ncol: usize,
    nlev: usize,
    nout: usize,
    ak: &[f64],
    bk: &[f64],
    ps: &[f64],
    targets: &[f64],
) -> Result<(Vec<T>, Vec<T>)> {
    let (uo, vo) = column_pressure_ppuv_erased(
        FloatSlice::from_slice(u),
        FloatSlice::from_slice(v),
        ncol,
        nlev,
        nout,
        ak,
        bk,
        ps,
        FloatSlice::F64(targets),
    )?;
    Ok((uo.into_vec()?, vo.into_vec()?))
}

/// Interpolate `(u, v)` winds `(ncol, nlev)` to `f32`/`f64` per-column target pressures via
/// [`fullpos_core::FloatSliceRef`] using `PPUV`.
#[doc(hidden)]
#[allow(clippy::too_many_arguments)]
pub fn column_pressure_ppuv_slices<T: FullposFloat>(
    u: &[T],
    v: &[T],
    ncol: usize,
    nlev: usize,
    nout: usize,
    ak: &[f64],
    bk: &[f64],
    ps: &[f64],
    targets: fullpos_core::FloatSliceRef<'_>,
) -> Result<(Vec<T>, Vec<T>)> {
    let (uo, vo) = column_pressure_ppuv_erased(
        FloatSlice::from_slice(u),
        FloatSlice::from_slice(v),
        ncol,
        nlev,
        nout,
        ak,
        bk,
        ps,
        FloatSlice::from_ref(targets),
    )?;
    Ok((uo.into_vec()?, vo.into_vec()?))
}

#[inline]
fn fill_hybrid_target_pressures_col(
    ps_j: f64,
    target_ak: &[f64],
    target_bk: &[f64],
    out_p: &mut [f64],
    col_idx: usize,
) -> Result<()> {
    for (k, dst) in out_p.iter_mut().enumerate() {
        let p =
            0.5 * (target_ak[k] + target_bk[k] * ps_j + target_ak[k + 1] + target_bk[k + 1] * ps_j);
        if !p.is_finite() || p <= 0.0 {
            return Err(FullposError::InvalidArgument(format!(
                "hybrid target pressures must be positive and finite, got {p} at col {col_idx}, level {k}"
            )));
        }
        *dst = p;
    }
    Ok(())
}

fn mask_invalid_ps_identity_buf(buf: &mut FloatOutBuf, ps: &[f64], nlev: usize) {
    match buf {
        FloatOutBuf::F32(v) => {
            for (j, &ps_j) in ps.iter().enumerate() {
                if !ps_j.is_finite() || ps_j <= 0.0 {
                    v[j * nlev..(j + 1) * nlev].fill(f32::NAN);
                }
            }
        }
        FloatOutBuf::F64(v) => {
            for (j, &ps_j) in ps.iter().enumerate() {
                if !ps_j.is_finite() || ps_j <= 0.0 {
                    v[j * nlev..(j + 1) * nlev].fill(f64::NAN);
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
#[inline(never)]
fn hybrid_pressure_ppq_erased(
    values: FloatSlice<'_>,
    ncol: usize,
    nlev: usize,
    ak: &[f64],
    bk: &[f64],
    ps: &[f64],
    target_ak: &[f64],
    target_bk: &[f64],
) -> Result<FloatOutBuf> {
    let nout = validate_hybrid_ab(target_ak, target_bk, 1)?;
    validate_batch_common(ncol, nlev, nout, ak, bk, ps)?;
    if values.len() != ncol * nlev {
        return Err(FullposError::dim_mismatch(
            format!("values length {} ({ncol}x{nlev})", ncol * nlev),
            values.len().to_string(),
        ));
    }
    if is_identity_hybrid_grid(ak, bk, target_ak, target_bk) {
        let (_core, has_invalid_ps) = prepare_hybrid_geom_tolerant_checked(ak, bk, nlev, ps, ncol)?;
        let mut out = values.to_out_buf();
        if has_invalid_ps {
            mask_invalid_ps_identity_buf(&mut out, ps, nlev);
        }
        return Ok(out);
    }
    run_pp_tiled_scalar(
        values,
        ncol,
        nlev,
        nout,
        ak,
        bk,
        ps,
        PpTargetKind::Hybrid {
            ak: target_ak,
            bk: target_bk,
        },
        PpScalarOpKind::Ppq,
    )
}

/// Interpolate scalar fields `(ncol, nlev)` to target hybrid levels `(target_ak, target_bk)` using `PPQ`.
///
/// Uses the OpenIFS `CDCONF='M'` identity-copy fast path when source and target hybrid
/// `(ak, bk)` coefficients coincide identically, and cache-resident column tiling (zero full-grid
/// target-pressure intermediate allocation) otherwise.
#[allow(clippy::too_many_arguments)]
pub fn hybrid_pressure_ppq<T: FullposFloat>(
    values: &[T],
    ncol: usize,
    nlev: usize,
    ak: &[f64],
    bk: &[f64],
    ps: &[f64],
    target_ak: &[f64],
    target_bk: &[f64],
) -> Result<Vec<T>> {
    hybrid_pressure_ppq_erased(
        FloatSlice::from_slice(values),
        ncol,
        nlev,
        ak,
        bk,
        ps,
        target_ak,
        target_bk,
    )
    .and_then(FloatOutBuf::into_vec)
}

/// Interpolate temperature `(ncol, nlev)` to target hybrid levels `(target_ak, target_bk)` using `PPT`.
///
/// Uses the OpenIFS `CDCONF='M'` identity-copy fast path when source and target hybrid
/// `(ak, bk)` coefficients coincide identically, and cache-resident column tiling otherwise.
#[allow(clippy::too_many_arguments)]
pub fn hybrid_pressure_ppt<T: FullposFloat>(
    values: &[T],
    ncol: usize,
    nlev: usize,
    ak: &[f64],
    bk: &[f64],
    ps: &[f64],
    target_ak: &[f64],
    target_bk: &[f64],
) -> Result<Vec<T>> {
    hybrid_pressure_ppt_erased(
        FloatSlice::from_slice(values),
        ncol,
        nlev,
        ak,
        bk,
        ps,
        target_ak,
        target_bk,
        resolve_custom_thermo(None)?,
        PpExtrapConfig::default(),
    )
    .and_then(FloatOutBuf::into_vec)
}

/// Interpolate temperature `(ncol, nlev)` to target hybrid levels `(target_ak, target_bk)` using
/// `PPT` with custom [`ThermodynamicConstants`].
#[allow(clippy::too_many_arguments)]
pub fn hybrid_pressure_ppt_with_constants<T: FullposFloat>(
    values: &[T],
    ncol: usize,
    nlev: usize,
    ak: &[f64],
    bk: &[f64],
    ps: &[f64],
    target_ak: &[f64],
    target_bk: &[f64],
    constants: &ThermodynamicConstants,
) -> Result<Vec<T>> {
    hybrid_pressure_ppt_erased(
        FloatSlice::from_slice(values),
        ncol,
        nlev,
        ak,
        bk,
        ps,
        target_ak,
        target_bk,
        constants.into_effective_custom()?,
        PpExtrapConfig::default(),
    )
    .and_then(FloatOutBuf::into_vec)
}

/// Interpolate temperature `(ncol, nlev)` to target hybrid levels `(target_ak, target_bk)` using
/// `PPT` with optional [`ThermodynamicConstants`] and explicit [`PpExtrapConfig`].
#[allow(clippy::too_many_arguments)]
pub fn hybrid_pressure_ppt_with_config<T: FullposFloat>(
    values: &[T],
    ncol: usize,
    nlev: usize,
    ak: &[f64],
    bk: &[f64],
    ps: &[f64],
    target_ak: &[f64],
    target_bk: &[f64],
    constants: Option<&ThermodynamicConstants>,
    extrap: &PpExtrapConfig,
) -> Result<Vec<T>> {
    hybrid_pressure_ppt_erased(
        FloatSlice::from_slice(values),
        ncol,
        nlev,
        ak,
        bk,
        ps,
        target_ak,
        target_bk,
        resolve_custom_thermo(constants)?,
        *extrap,
    )
    .and_then(FloatOutBuf::into_vec)
}

#[allow(clippy::too_many_arguments)]
#[inline(never)]
fn hybrid_pressure_ppt_erased(
    values: FloatSlice<'_>,
    ncol: usize,
    nlev: usize,
    ak: &[f64],
    bk: &[f64],
    ps: &[f64],
    target_ak: &[f64],
    target_bk: &[f64],
    tc: CustomThermo,
    extrap: PpExtrapConfig,
) -> Result<FloatOutBuf> {
    extrap.validate()?;
    let nout = validate_hybrid_ab(target_ak, target_bk, 1)?;
    validate_batch_common(ncol, nlev, nout, ak, bk, ps)?;
    if values.len() != ncol * nlev {
        return Err(FullposError::dim_mismatch(
            format!("values length {} ({ncol}x{nlev})", ncol * nlev),
            values.len().to_string(),
        ));
    }
    if is_identity_hybrid_grid(ak, bk, target_ak, target_bk) {
        let (_core, has_invalid_ps) = prepare_hybrid_geom_tolerant_checked(ak, bk, nlev, ps, ncol)?;
        let mut out = values.to_out_buf();
        if has_invalid_ps {
            mask_invalid_ps_identity_buf(&mut out, ps, nlev);
        }
        return Ok(out);
    }
    run_pp_tiled_scalar(
        values,
        ncol,
        nlev,
        nout,
        ak,
        bk,
        ps,
        PpTargetKind::Hybrid {
            ak: target_ak,
            bk: target_bk,
        },
        PpScalarOpKind::Ppt { tc, extrap },
    )
}

#[allow(clippy::too_many_arguments)]
#[inline(never)]
fn hybrid_pressure_ppuv_erased(
    u: FloatSlice<'_>,
    v: FloatSlice<'_>,
    ncol: usize,
    nlev: usize,
    ak: &[f64],
    bk: &[f64],
    ps: &[f64],
    target_ak: &[f64],
    target_bk: &[f64],
) -> Result<(FloatOutBuf, FloatOutBuf)> {
    let nout = validate_hybrid_ab(target_ak, target_bk, 1)?;
    validate_batch_common(ncol, nlev, nout, ak, bk, ps)?;
    if u.len() != ncol * nlev || v.len() != ncol * nlev {
        return Err(FullposError::dim_mismatch(
            format!("u and v length {} ({ncol}x{nlev})", ncol * nlev),
            format!("({}, {})", u.len(), v.len()),
        ));
    }
    if is_identity_hybrid_grid(ak, bk, target_ak, target_bk) {
        let (_core, has_invalid_ps) = prepare_hybrid_geom_tolerant_checked(ak, bk, nlev, ps, ncol)?;
        let mut u_out = u.to_out_buf();
        let mut v_out = v.to_out_buf();
        if has_invalid_ps {
            mask_invalid_ps_identity_buf(&mut u_out, ps, nlev);
            mask_invalid_ps_identity_buf(&mut v_out, ps, nlev);
        }
        return Ok((u_out, v_out));
    }
    run_pp_tiled_uv(
        u,
        v,
        ncol,
        nlev,
        nout,
        ak,
        bk,
        ps,
        PpTargetKind::Hybrid {
            ak: target_ak,
            bk: target_bk,
        },
    )
}

/// Interpolate `(u, v)` winds `(ncol, nlev)` to target hybrid levels `(target_ak, target_bk)` using `PPUV`.
///
/// Uses the OpenIFS `CDCONF='M'` identity-copy fast path when source and target hybrid
/// `(ak, bk)` coefficients coincide identically, and cache-resident column tiling otherwise.
#[allow(clippy::too_many_arguments)]
pub fn hybrid_pressure_ppuv<T: FullposFloat>(
    u: &[T],
    v: &[T],
    ncol: usize,
    nlev: usize,
    ak: &[f64],
    bk: &[f64],
    ps: &[f64],
    target_ak: &[f64],
    target_bk: &[f64],
) -> Result<(Vec<T>, Vec<T>)> {
    let (uo, vo) = hybrid_pressure_ppuv_erased(
        FloatSlice::from_slice(u),
        FloatSlice::from_slice(v),
        ncol,
        nlev,
        ak,
        bk,
        ps,
        target_ak,
        target_bk,
    )?;
    Ok((uo.into_vec()?, vo.into_vec()?))
}

// ---------------------------------------------------------------------------
// OpenIFS CY49R1 POS Classic Diagnostics: `CTSTAR`, `PPGEOP` tiled batch, `PPPMER` tiled batch
// ---------------------------------------------------------------------------

#[inline]
fn ctstar_point_f64(
    t_bot: f64,
    pres_surf: f64,
    pres_bot: f64,
    orog: f64,
    rd: f64,
    rg: f64,
) -> (f64, f64) {
    let zdtdzsg = -RDTDZ1 / rg;
    let zalpha = zdtdzsg * rd;
    let ptstar = t_bot * (1.0 + zalpha * (pres_surf / pres_bot - 1.0));
    let pt0 = ptstar + zdtdzsg * orog;
    (ptstar, pt0)
}

/// Compute OpenIFS CY49R1 surface extrapolation temperature `PTSTAR` and standard sea-level
/// temperature `PT0` from the lowest model level (`ctstar.F90:93-98`).
#[inline]
pub(crate) fn ctstar_point_with_tc(
    t_bot: f64,
    pres_surf: f64,
    pres_bot: f64,
    orog: f64,
    tc: CustomThermo,
) -> (f64, f64) {
    ctstar_point_f64(t_bot, pres_surf, pres_bot, orog, tc.rd(), tc.g())
}

/// Compute `(ptstar, pt0)` at one column using default CY49R1 thermodynamic constants.
///
/// `ptstar` extrapolates `t_bot` adiabatically along `RDTDZ1` from `pres_bot` to `pres_surf`,
/// and `pt0 = ptstar - (RDTDZ1 / g) * orog` reduces it to mean sea level.
#[inline]
pub fn ctstar_point(t_bot: f64, pres_surf: f64, pres_bot: f64, orog: f64) -> (f64, f64) {
    ctstar_point_f64(t_bot, pres_surf, pres_bot, orog, RD, RG)
}

/// Compute `(ptstar, pt0)` at one column with caller-supplied [`ThermodynamicConstants`].
#[inline]
pub fn ctstar_point_with_constants(
    t_bot: f64,
    pres_surf: f64,
    pres_bot: f64,
    orog: f64,
    constants: &ThermodynamicConstants,
) -> Result<(f64, f64)> {
    let tc = constants.into_effective_custom()?;
    Ok(ctstar_point_f64(
        t_bot,
        pres_surf,
        pres_bot,
        orog,
        tc.rd(),
        tc.g(),
    ))
}

/// OpenIFS CY49R1 `PPGEOP` below-surface downward extrapolation coefficients `(ztstar, zalpha)`
/// (`ppgeop.F90:306-327`) with explicit [`PpExtrapConfig`].
#[inline]
pub(crate) fn ppgeop_extrap_coeffs_with_config(
    ptstar: f64,
    orog: f64,
    rd: f64,
    rg: f64,
    extrap: &PpExtrapConfig,
) -> (f64, f64) {
    let ztx = extrap.ppgeop_t_max_k;
    let zty = extrap.ppgeop_t_min_k;
    let zdtdzsg = -RDTDZ1 / rg;
    let ztstar = if ptstar < zty {
        0.5 * (zty + ptstar)
    } else if ptstar < ztx {
        ptstar
    } else {
        0.5 * (ztx + ptstar)
    };
    let mut zt0 = ztstar + zdtdzsg * orog;
    if ztx > ztstar && zt0 > ztx {
        zt0 = ztx;
    } else if ztx <= ztstar && zt0 > ztstar {
        zt0 = ztstar;
    }
    let zorog = fortran_sign(orog.abs().max(1.0), orog);
    let zalpha = rd * (zt0 - ztstar) / zorog;
    (ztstar, zalpha)
}

/// `PPGEOP` below-surface geopotential extrapolation (`LDBELS && LDEXTR`).
#[inline(always)]
pub(crate) fn ppgeop_extrap_below_surface(
    orog: f64,
    rd: f64,
    ztstar: f64,
    zalpha: f64,
    lnp: f64,
    ln_psurf: f64,
) -> f64 {
    let zlnprt = lnp - ln_psurf;
    let zalflpr = zalpha * zlnprt;
    orog - rd * ztstar * zlnprt * (1.0 + zalflpr * (0.5 + zalflpr / 6.0))
}

/// `PPGEOP` departure between lowest full model level and surface (`!LDBELS && LDBELO`).
#[inline(always)]
pub(crate) fn ppgeop_below_full_dep(lnp: f64, ln_psurf: f64, ln_pbot: f64, zfldf_bot: f64) -> f64 {
    let zxx = (ln_psurf - lnp) / (ln_psurf - ln_pbot);
    zxx * zfldf_bot
}

/// `PPGEOP` interior bracket departure integral between adjacent full levels.
#[inline(always)]
pub(crate) fn ppgeop_interior_dep(
    zfldf_hi: f64,
    sttf_hi: f64,
    sttf_lo: f64,
    lnp: f64,
    lnp_hi: f64,
    denom: f64,
    zgam: f64,
) -> f64 {
    let dlnp = lnp_hi - lnp;
    if dlnp == 0.0 {
        return zfldf_hi;
    }
    let zxx = if denom == 0.0 { 0.0 } else { dlnp / denom };
    let zval = (0.5 + zgam * (zxx - 1.5)) * zxx;
    zfldf_hi + dlnp * (sttf_hi + (sttf_lo - sttf_hi) * zval)
}

/// `PPGEOP` top-layer isothermal departure extrapolation above `k = 0`.
#[inline(always)]
pub(crate) fn ppgeop_top_dep(zfldf_top: f64, sttf_top: f64, lnp: f64, lnp_top: f64) -> f64 {
    zfldf_top + (lnp_top - lnp) * sttf_top
}

/// Reconstruct total geopotential `orog - zstzh + zstzp(pt) + dep` from a `PPGEOP` departure.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn ppgeop_from_dep(
    orog: f64,
    zstzh: f64,
    pt: f64,
    lnp: f64,
    dep: f64,
    icao_zp: &[f64; 9],
    rd: f64,
    rg: f64,
) -> f64 {
    let (_, zstzp) = ppsta_eval_table(pt, lnp, icao_zp, rd, rg);
    orog - zstzh + zstzp + dep
}

/// Zero-allocation single-column OpenIFS CY49R1 `PPGEOP` (`ppgeop.F90`, `LOLDPP = false`, `LDEXTR = true`).
#[allow(clippy::too_many_arguments)]
#[inline(never)]
fn ppgeop_col_f64(
    tables: &PpColTables,
    brackets: &[PpBracketPoint],
    target_p: &[f64],
    target_lnp: &[f64],
    orog: f64,
    ptstar: f64,
    pr0: &[f64],
    lnpr: &[f64],
    alph: &[f64],
    ptf: &[f64],
    out: &mut [f64],
    zt_dep: &mut [f64],
    zfldh: &mut [f64],
    zfldf: &mut [f64],
    zsttf: &mut [f64],
    icao_zp: &[f64; 9],
    rd: f64,
    rg: f64,
    extrap: &PpExtrapConfig,
) {
    let nlev = tables.nlev;
    // 1.1 Moist temperature departures from continuous ICAO standard atmosphere (ppgeop.F90:179-184)
    for k in 0..nlev {
        let (st_t, _) = ppsta_eval_table(
            tables.presf_ext[k + 1],
            tables.ln_presf[k + 1],
            icao_zp,
            rd,
            rg,
        );
        zt_dep[k] = ptf[k] - st_t * rd / pr0[k];
    }
    // Hydrostatic integration of geopotential departure from surface ZFLDH(KFLEV) = 0 (ppgeop.F90:186-191)
    gpgeo_col(zt_dep, pr0, lnpr, alph, 0.0, zfldh, zfldf);
    for k in 1..=nlev {
        zsttf[k] = zt_dep[k - 1] * pr0[k - 1];
    }
    zsttf[0] = zsttf[1];

    // 1.5 ICAO surface geopotential (ppgeop.F90:292-293)
    let (_, zstzh) = ppsta_eval_table(tables.presh[nlev], tables.ln_presh[nlev], icao_zp, rd, rg);

    // 1.6 Downward extrapolation coefficients (ppgeop.F90:306-327)
    let (ztstar, zalpha) = ppgeop_extrap_coeffs_with_config(ptstar, orog, rd, rg, extrap);

    let ln_psurf = tables.ln_presh[nlev];
    let ln_pbot = tables.ln_presf[nlev];

    for (lev, (&b, (&p, &lnp))) in brackets
        .iter()
        .zip(target_p.iter().zip(target_lnp.iter()))
        .enumerate()
    {
        if !p.is_finite() {
            out[lev] = f64::NAN;
        } else if b.ldbels {
            out[lev] = ppgeop_extrap_below_surface(orog, rd, ztstar, zalpha, lnp, ln_psurf);
        } else {
            let dep = if !b.ldbelo {
                let ibl = b.klevb_full;
                let ln_ibl = tables.ln_presf[ibl];
                let ln_iab = tables.ln_presf[ibl - 1];
                let ln_h_iab = tables.ln_presh[ibl - 1];
                let denom = ln_ibl - ln_iab;
                let zgam = pp_lnp_zgam(ln_iab, ln_ibl, ln_h_iab, denom);
                ppgeop_interior_dep(
                    zfldf[ibl - 1],
                    zsttf[ibl],
                    zsttf[ibl - 1],
                    lnp,
                    ln_ibl,
                    denom,
                    zgam,
                )
            } else {
                ppgeop_below_full_dep(lnp, ln_psurf, ln_pbot, zfldf[nlev - 1])
            };
            out[lev] = ppgeop_from_dep(orog, zstzh, p, lnp, dep, icao_zp, rd, rg);
        }
    }
}

#[allow(clippy::too_many_arguments)]
#[inline(never)]
fn run_ppgeop_tile(
    temperature: FloatSlice<'_>,
    specific_humidity: Option<FloatSlice<'_>>,
    nlev: usize,
    nout: usize,
    ak: &[f64],
    bk: &[f64],
    ps: &[f64],
    orography_geopotential: &[f64],
    targets: FloatSlice<'_>,
    targets_are_1d: bool,
    lnp_1d: &[f64],
    reversed: bool,
    vdelb: &[f64],
    vc: &[f64],
    has_zero_top: bool,
    top_pressure: f64,
    prefix: &HybridTopPrefix,
    tc: CustomThermo,
    inv_rg: f64,
    icao_zp: &[f64; 9],
    extrap: &PpExtrapConfig,
    col_start: usize,
    mut out_chunk: FloatOutSlice<'_>,
) -> Result<()> {
    let rd = tc.rd();
    let rg = tc.g();
    let tile_cols = out_chunk.len() / nout;
    let mut presh = vec![0.0_f64; nlev + 1];
    let mut presf = vec![0.0_f64; nlev];
    let mut delp = vec![0.0_f64; nlev];
    let mut rdelp = vec![0.0_f64; nlev];
    let mut lnpr = vec![0.0_f64; nlev];
    let mut alph = vec![0.0_f64; nlev];
    let mut rtgr = vec![0.0_f64; nlev];
    let mut tables = PpColTables::new(nlev);

    let mut t_buf = if temperature.is_f32() {
        vec![0.0_f64; nlev]
    } else {
        Vec::new()
    };
    let mut q_buf = if specific_humidity.is_some_and(FloatSlice::is_f32) {
        vec![0.0_f64; nlev]
    } else {
        Vec::new()
    };
    let mut t_rev = if reversed {
        Vec::with_capacity(nlev)
    } else {
        Vec::new()
    };
    let mut q_rev = if reversed && specific_humidity.is_some() {
        Vec::with_capacity(nlev)
    } else {
        Vec::new()
    };
    let mut pr0 = vec![rd; nlev];
    let mut zt_dep = vec![0.0_f64; nlev];
    let mut zfldh = vec![0.0_f64; nlev + 1];
    let mut zfldf = vec![0.0_f64; nlev];
    let mut zsttf = vec![0.0_f64; nlev + 1];

    let mut brackets = Vec::with_capacity(nout);
    let mut p_col = if targets.is_f32() {
        vec![0.0_f64; nout]
    } else {
        Vec::new()
    };
    let mut lnp_col = if targets_are_1d {
        Vec::new()
    } else {
        vec![0.0_f64; nout]
    };
    let mut col_out = vec![0.0_f64; nout];

    for local_j in 0..tile_cols {
        let j = col_start + local_j;
        let ps_j = ps[j];
        if !ps_j.is_finite() || ps_j <= 0.0 {
            if !targets_are_1d {
                validate_column_target_slice(
                    targets,
                    j * nout..(j + 1) * nout,
                    "ppgeop: target pressure must be positive and finite, got",
                )?;
            }
            col_out.fill(f64::NAN);
            out_chunk.write_f64(local_j * nout..(local_j + 1) * nout, &col_out);
            continue;
        }
        let orog_j = orography_geopotential[j];

        gphpre_col_with_prefix(
            ak,
            bk,
            vdelb,
            vc,
            ps_j,
            has_zero_top,
            top_pressure,
            true,
            prefix,
            &mut presh,
            &mut presf,
            &mut delp,
            &mut rdelp,
            &mut lnpr,
            &mut alph,
            &mut rtgr,
        )?;
        tables.fill_from_gphpre_with_prefix(&presh, &presf, &lnpr, prefix, false);

        let base = j * nlev;
        let t_raw = temperature.read_f64(base..base + nlev, &mut t_buf);
        let t_col = copy_ordered_f64(t_raw, reversed, &mut t_rev);
        if let Some(q) = specific_humidity {
            let q_raw = q.read_f64(base..base + nlev, &mut q_buf);
            let q_col = copy_ordered_f64(q_raw, reversed, &mut q_rev);
            for k in 0..nlev {
                pr0[k] = tc.r_moist(q_col[k]);
            }
        }

        let (ptstar, _) = ctstar_point_f64(t_col[nlev - 1], ps_j, presf[nlev - 1], orog_j, rd, rg);

        let (tgt_p, tgt_lnp): (&[f64], &[f64]) = if targets_are_1d {
            (targets.read_f64(0..nout, &mut p_col), lnp_1d)
        } else {
            let range = j * nout..(j + 1) * nout;
            match targets {
                FloatSlice::F64(s) => {
                    let tp = &s[range];
                    for (k, &p) in tp.iter().enumerate() {
                        if p.is_infinite() || p <= 0.0 {
                            return Err(FullposError::InvalidArgument(format!(
                                "ppgeop: target pressure must be positive and finite, got {p}"
                            )));
                        }
                        lnp_col[k] = p.ln();
                    }
                    (tp, &lnp_col)
                }
                FloatSlice::F32(s) => {
                    for (k, &v) in s[range].iter().enumerate() {
                        let p = f64::from(v);
                        if p.is_infinite() || p <= 0.0 {
                            return Err(FullposError::InvalidArgument(format!(
                                "ppgeop: target pressure must be positive and finite, got {p}"
                            )));
                        }
                        p_col[k] = p;
                        lnp_col[k] = p.ln();
                    }
                    (&p_col, &lnp_col)
                }
            }
        };

        brackets.clear();
        for &p in tgt_p {
            brackets.push(ppflev_point(&presh, &presf, p));
        }

        ppgeop_col_f64(
            &tables,
            &brackets,
            tgt_p,
            tgt_lnp,
            orog_j,
            ptstar,
            &pr0,
            &lnpr,
            &alph,
            t_col,
            &mut col_out,
            &mut zt_dep,
            &mut zfldh,
            &mut zfldf,
            &mut zsttf,
            icao_zp,
            rd,
            rg,
            extrap,
        );

        if inv_rg != 1.0 {
            for val in &mut col_out {
                *val *= inv_rg;
            }
        }
        out_chunk.write_f64(local_j * nout..(local_j + 1) * nout, &col_out);
    }
    Ok(())
}

/// Shared cache-resident 256-column tiled `PPGEOP` engine for constant or per-column target pressures.
#[allow(clippy::too_many_arguments)]
#[inline(never)]
fn ppgeop_tiled_impl(
    temperature: FloatSlice<'_>,
    specific_humidity: Option<FloatSlice<'_>>,
    ncol: usize,
    nlev: usize,
    nout: usize,
    ak: &[f64],
    bk: &[f64],
    ps: &[f64],
    orography_geopotential: &[f64],
    targets: FloatSlice<'_>,
    targets_are_1d: bool,
    return_height: bool,
    tc: CustomThermo,
    extrap: &PpExtrapConfig,
) -> Result<FloatOutBuf> {
    extrap.validate()?;
    validate_batch_common(ncol, nlev, nout, ak, bk, ps)?;
    let total_in = ncol * nlev;
    if temperature.len() != total_in {
        return Err(FullposError::dim_mismatch(
            format!("temperature length {total_in} ({ncol}x{nlev})"),
            temperature.len().to_string(),
        ));
    }
    if let Some(q) = specific_humidity {
        if q.len() != total_in {
            return Err(FullposError::dim_mismatch(
                format!("specific_humidity length {total_in} ({ncol}x{nlev})"),
                q.len().to_string(),
            ));
        }
    }
    if orography_geopotential.len() != ncol {
        return Err(FullposError::dim_mismatch(
            format!("orography_geopotential length {ncol}"),
            orography_geopotential.len().to_string(),
        ));
    }
    let expected_tgt = if targets_are_1d { nout } else { ncol * nout };
    if targets.len() != expected_tgt {
        return Err(FullposError::dim_mismatch(
            format!("targets length {expected_tgt}"),
            targets.len().to_string(),
        ));
    }
    for (j, &orog) in orography_geopotential.iter().enumerate() {
        if !orog.is_finite() {
            return Err(FullposError::InvalidArgument(format!(
                "ppgeop: orography_geopotential must be finite at col {j}, got {orog}"
            )));
        }
    }
    let (core, _has_invalid_ps) = prepare_hybrid_geom_tolerant_checked(ak, bk, nlev, ps, ncol)?;
    // Constant 1D levels are validated up front; per-column targets validate and widen on the fly
    // inside `run_ppgeop_tile` (propagating `NaN` and rejecting `+/-inf` and non-positive values).
    let lnp_1d: Vec<f64> = if targets_are_1d {
        let mut out_lnp = Vec::with_capacity(nout);
        for k in 0..nout {
            let p = targets.get_f64(k);
            if !p.is_finite() || p <= 0.0 {
                return Err(FullposError::InvalidArgument(format!(
                    "ppgeop: target pressure must be positive and finite, got {p}"
                )));
            }
            out_lnp.push(p.ln());
        }
        out_lnp
    } else {
        Vec::new()
    };

    let reversed = core.reversed;
    let (ak_c, bk_c) = orient_hybrid_ab(ak, bk, reversed);
    let ak_eff = ak_c.as_ref();
    let bk_eff = bk_c.as_ref();

    let mut vdelb = vec![0.0_f64; nlev];
    let mut vc = vec![0.0_f64; nlev];
    for k in 0..nlev {
        vdelb[k] = bk_eff[k + 1] - bk_eff[k];
        vc[k] = ak_eff[k + 1] * bk_eff[k] - ak_eff[k] * bk_eff[k + 1];
    }
    let top_pressure = tc.top_pressure();
    let has_zero_top = ak_eff[0] + bk_eff[0] * core.ps_min <= top_pressure
        || ak_eff[0] + bk_eff[0] * core.ps_max <= top_pressure;
    let prefix = HybridTopPrefix::build_gphpre(
        ak_eff,
        bk_eff,
        &vdelb,
        &vc,
        has_zero_top,
        top_pressure,
        true,
    )?;
    let inv_rg = if return_height { 1.0 / tc.g() } else { 1.0 };
    let icao_zp = ppsta_icao_zp(tc.rd(), tc.g(), tc.standard_surface_pressure());

    let mut out = FloatOutBuf::zeros(ncol * nout, temperature.is_f32());
    let par = should_parallelize(ncol * nlev.max(nout));
    let tile_cols = fullpos_core::runtime_config::vertical_tile_cols();
    out.for_each_chunk_mut(tile_cols * nout, par, |tile_idx, chunk| {
        run_ppgeop_tile(
            temperature,
            specific_humidity,
            nlev,
            nout,
            ak_eff,
            bk_eff,
            ps,
            orography_geopotential,
            targets,
            targets_are_1d,
            &lnp_1d,
            reversed,
            &vdelb,
            &vc,
            has_zero_top,
            top_pressure,
            &prefix,
            tc,
            inv_rg,
            &icao_zp,
            extrap,
            tile_idx * tile_cols,
            chunk,
        )
    })?;
    Ok(out)
}

/// Diagnose geopotential `z` [m2 s-2] (or geopotential height `gh = z / RG` \[m\] when
/// `return_height = true`) on constant pressure levels `levels` `(nout,)` via OpenIFS CY49R1
/// `GPHPRE` + `GPRCP` + `GPGEO` + `CTSTAR` + `PPGEOP` in cache-resident 256-column tiles.
#[allow(clippy::too_many_arguments)]
pub fn pressure_ppgeop<T: FullposFloat>(
    temperature: &[T],
    specific_humidity: Option<&[T]>,
    ncol: usize,
    nlev: usize,
    ak: &[f64],
    bk: &[f64],
    ps: &[f64],
    orography_geopotential: &[f64],
    levels: &[f64],
    return_height: bool,
) -> Result<Vec<T>> {
    ppgeop_tiled_impl(
        FloatSlice::from_slice(temperature),
        specific_humidity.map(FloatSlice::from_slice),
        ncol,
        nlev,
        levels.len(),
        ak,
        bk,
        ps,
        orography_geopotential,
        FloatSlice::F64(levels),
        true,
        return_height,
        resolve_custom_thermo(None)?,
        &PpExtrapConfig::default(),
    )
    .and_then(FloatOutBuf::into_vec)
}

/// Diagnose geopotential `z` [m2 s-2] or `gh` \[m\] on constant pressure levels with custom
/// [`ThermodynamicConstants`].
#[allow(clippy::too_many_arguments)]
pub fn pressure_ppgeop_with_constants<T: FullposFloat>(
    temperature: &[T],
    specific_humidity: Option<&[T]>,
    ncol: usize,
    nlev: usize,
    ak: &[f64],
    bk: &[f64],
    ps: &[f64],
    orography_geopotential: &[f64],
    levels: &[f64],
    return_height: bool,
    constants: &ThermodynamicConstants,
) -> Result<Vec<T>> {
    ppgeop_tiled_impl(
        FloatSlice::from_slice(temperature),
        specific_humidity.map(FloatSlice::from_slice),
        ncol,
        nlev,
        levels.len(),
        ak,
        bk,
        ps,
        orography_geopotential,
        FloatSlice::F64(levels),
        true,
        return_height,
        constants.into_effective_custom()?,
        &PpExtrapConfig::default(),
    )
    .and_then(FloatOutBuf::into_vec)
}

/// Diagnose geopotential `z` [m2 s-2] or `gh` \[m\] on constant pressure levels with optional
/// [`ThermodynamicConstants`] and explicit [`PpExtrapConfig`].
#[allow(clippy::too_many_arguments)]
pub fn pressure_ppgeop_with_config<T: FullposFloat>(
    temperature: &[T],
    specific_humidity: Option<&[T]>,
    ncol: usize,
    nlev: usize,
    ak: &[f64],
    bk: &[f64],
    ps: &[f64],
    orography_geopotential: &[f64],
    levels: &[f64],
    return_height: bool,
    constants: Option<&ThermodynamicConstants>,
    extrap: &PpExtrapConfig,
) -> Result<Vec<T>> {
    ppgeop_tiled_impl(
        FloatSlice::from_slice(temperature),
        specific_humidity.map(FloatSlice::from_slice),
        ncol,
        nlev,
        levels.len(),
        ak,
        bk,
        ps,
        orography_geopotential,
        FloatSlice::F64(levels),
        true,
        return_height,
        resolve_custom_thermo(constants)?,
        extrap,
    )
    .and_then(FloatOutBuf::into_vec)
}

/// Diagnose geopotential `z` [m2 s-2] (or geopotential height `gh = z / RG` \[m\] when
/// `return_height = true`) on per-column target pressures `targets` `(ncol, nout)` via OpenIFS
/// CY49R1 `GPHPRE` + `GPRCP` + `GPGEO` + `CTSTAR` + `PPGEOP` in cache-resident 256-column tiles.
#[allow(clippy::too_many_arguments)]
pub fn column_pressure_ppgeop<T: FullposFloat>(
    temperature: &[T],
    specific_humidity: Option<&[T]>,
    ncol: usize,
    nlev: usize,
    nout: usize,
    ak: &[f64],
    bk: &[f64],
    ps: &[f64],
    orography_geopotential: &[f64],
    targets: &[f64],
    return_height: bool,
) -> Result<Vec<T>> {
    ppgeop_tiled_impl(
        FloatSlice::from_slice(temperature),
        specific_humidity.map(FloatSlice::from_slice),
        ncol,
        nlev,
        nout,
        ak,
        bk,
        ps,
        orography_geopotential,
        FloatSlice::F64(targets),
        false,
        return_height,
        resolve_custom_thermo(None)?,
        &PpExtrapConfig::default(),
    )
    .and_then(FloatOutBuf::into_vec)
}

/// Diagnose geopotential `z` [m2 s-2] or `gh` \[m\] on per-column target pressures with custom
/// [`ThermodynamicConstants`].
#[allow(clippy::too_many_arguments)]
pub fn column_pressure_ppgeop_with_constants<T: FullposFloat>(
    temperature: &[T],
    specific_humidity: Option<&[T]>,
    ncol: usize,
    nlev: usize,
    nout: usize,
    ak: &[f64],
    bk: &[f64],
    ps: &[f64],
    orography_geopotential: &[f64],
    targets: &[f64],
    return_height: bool,
    constants: &ThermodynamicConstants,
) -> Result<Vec<T>> {
    ppgeop_tiled_impl(
        FloatSlice::from_slice(temperature),
        specific_humidity.map(FloatSlice::from_slice),
        ncol,
        nlev,
        nout,
        ak,
        bk,
        ps,
        orography_geopotential,
        FloatSlice::F64(targets),
        false,
        return_height,
        constants.into_effective_custom()?,
        &PpExtrapConfig::default(),
    )
    .and_then(FloatOutBuf::into_vec)
}

/// Diagnose geopotential `z` [m2 s-2] or `gh` \[m\] on per-column target pressures with optional
/// [`ThermodynamicConstants`] and explicit [`PpExtrapConfig`].
#[allow(clippy::too_many_arguments)]
pub fn column_pressure_ppgeop_with_config<T: FullposFloat>(
    temperature: &[T],
    specific_humidity: Option<&[T]>,
    ncol: usize,
    nlev: usize,
    nout: usize,
    ak: &[f64],
    bk: &[f64],
    ps: &[f64],
    orography_geopotential: &[f64],
    targets: &[f64],
    return_height: bool,
    constants: Option<&ThermodynamicConstants>,
    extrap: &PpExtrapConfig,
) -> Result<Vec<T>> {
    ppgeop_tiled_impl(
        FloatSlice::from_slice(temperature),
        specific_humidity.map(FloatSlice::from_slice),
        ncol,
        nlev,
        nout,
        ak,
        bk,
        ps,
        orography_geopotential,
        FloatSlice::F64(targets),
        false,
        return_height,
        resolve_custom_thermo(constants)?,
        extrap,
    )
    .and_then(FloatOutBuf::into_vec)
}

/// Diagnose geopotential `z` [m2 s-2] or `gh` \[m\] on `f32`/`f64` per-column target pressures
/// via [`fullpos_core::FloatSliceRef`].
#[doc(hidden)]
#[allow(clippy::too_many_arguments)]
pub fn column_pressure_ppgeop_with_config_slices<T: FullposFloat>(
    temperature: &[T],
    specific_humidity: Option<&[T]>,
    ncol: usize,
    nlev: usize,
    nout: usize,
    ak: &[f64],
    bk: &[f64],
    ps: &[f64],
    orography_geopotential: &[f64],
    targets: fullpos_core::FloatSliceRef<'_>,
    return_height: bool,
    constants: Option<&ThermodynamicConstants>,
    extrap: &PpExtrapConfig,
) -> Result<Vec<T>> {
    ppgeop_tiled_impl(
        FloatSlice::from_slice(temperature),
        specific_humidity.map(FloatSlice::from_slice),
        ncol,
        nlev,
        nout,
        ak,
        bk,
        ps,
        orography_geopotential,
        FloatSlice::from_ref(targets),
        false,
        return_height,
        resolve_custom_thermo(constants)?,
        extrap,
    )
    .and_then(FloatOutBuf::into_vec)
}

/// Diagnose mean sea-level pressure (`msl` / `qnh`) \[Pa\] via OpenIFS CY49R1 `CTSTAR` + `PPPMER`
/// in cache-resident 256-column tiles, supporting native `f32`/`f64` and Rayon parallelism.
///
/// - When `bottom_level_pressure` is `Some(p_bot)`, `t_star` is treated as lowest-model-level
///   temperature and extrapolated to surface `(PTSTAR, PT0)` via `ctstar_point`.
/// - When `bottom_level_pressure` is `None`, `t_star` is used directly as `PTSTAR`, and `PT0`
///   uses `t0` if supplied or `PTSTAR + (-RDTDZ1 / RG) * orog` otherwise.
pub fn pppmer_batch<T: FullposFloat>(
    ps: &[T],
    orography_geopotential: &[T],
    t_star: &[T],
    t0: Option<&[T]>,
    bottom_level_pressure: Option<&[f64]>,
    qnh: bool,
) -> Result<Vec<T>> {
    pppmer_batch_impl(
        FloatSlice::from_slice(ps),
        FloatSlice::from_slice(orography_geopotential),
        FloatSlice::from_slice(t_star),
        t0.map(FloatSlice::from_slice),
        bottom_level_pressure,
        qnh,
        resolve_custom_thermo(None)?,
        &PpExtrapConfig::default(),
    )
    .and_then(FloatOutBuf::into_vec)
}

/// Diagnose mean sea-level pressure (`msl` / `qnh`) \[Pa\] with custom [`ThermodynamicConstants`].
pub fn pppmer_batch_with_constants<T: FullposFloat>(
    ps: &[T],
    orography_geopotential: &[T],
    t_star: &[T],
    t0: Option<&[T]>,
    bottom_level_pressure: Option<&[f64]>,
    qnh: bool,
    constants: &ThermodynamicConstants,
) -> Result<Vec<T>> {
    pppmer_batch_impl(
        FloatSlice::from_slice(ps),
        FloatSlice::from_slice(orography_geopotential),
        FloatSlice::from_slice(t_star),
        t0.map(FloatSlice::from_slice),
        bottom_level_pressure,
        qnh,
        constants.into_effective_custom()?,
        &PpExtrapConfig::default(),
    )
    .and_then(FloatOutBuf::into_vec)
}

/// Diagnose mean sea-level pressure (`msl` / `qnh`) \[Pa\] with optional [`ThermodynamicConstants`]
/// and explicit [`PpExtrapConfig`].
#[allow(clippy::too_many_arguments)]
pub fn pppmer_batch_with_config<T: FullposFloat>(
    ps: &[T],
    orography_geopotential: &[T],
    t_star: &[T],
    t0: Option<&[T]>,
    bottom_level_pressure: Option<&[f64]>,
    qnh: bool,
    constants: Option<&ThermodynamicConstants>,
    extrap: &PpExtrapConfig,
) -> Result<Vec<T>> {
    pppmer_batch_impl(
        FloatSlice::from_slice(ps),
        FloatSlice::from_slice(orography_geopotential),
        FloatSlice::from_slice(t_star),
        t0.map(FloatSlice::from_slice),
        bottom_level_pressure,
        qnh,
        resolve_custom_thermo(constants)?,
        extrap,
    )
    .and_then(FloatOutBuf::into_vec)
}

#[allow(clippy::too_many_arguments)]
#[inline(never)]
fn run_pppmer_tile(
    ps: FloatSlice<'_>,
    orography_geopotential: FloatSlice<'_>,
    t_star: FloatSlice<'_>,
    t0: Option<FloatSlice<'_>>,
    bottom_level_pressure: Option<&[f64]>,
    qnh: bool,
    rd: f64,
    rg: f64,
    extrap: &PpExtrapConfig,
    col_start: usize,
    mut out_chunk: FloatOutSlice<'_>,
) -> Result<()> {
    let zdtdzsg = -RDTDZ1 / rg;
    let total = out_chunk.len();
    let mut ps_buf = [0.0_f64; 256];
    let mut orog_buf = [0.0_f64; 256];
    let mut ts_buf = [0.0_f64; 256];
    let mut t0_buf = [0.0_f64; 256];
    let mut out_buf = [0.0_f64; 256];

    let mut off = 0;
    while off < total {
        let n = (total - off).min(256);
        let g_start = col_start + off;
        let g_end = g_start + n;
        let ps_s = ps.read_f64(g_start..g_end, &mut ps_buf);
        let orog_s = orography_geopotential.read_f64(g_start..g_end, &mut orog_buf);
        let ts_s = t_star.read_f64(g_start..g_end, &mut ts_buf);
        let t0_s = t0.map(|a| a.read_f64(g_start..g_end, &mut t0_buf));

        for i in 0..n {
            let j = g_start + i;
            let ps_j = ps_s[i];
            let orog_j = orog_s[i];
            let ts_in = ts_s[i];
            if !ps_j.is_finite() || ps_j <= 0.0 {
                return Err(FullposError::InvalidArgument(format!(
                    "diagnose_msl: surface pressure must be positive and finite at col {j}, got {ps_j}"
                )));
            }
            if !orog_j.is_finite() {
                return Err(FullposError::InvalidArgument(format!(
                    "diagnose_msl: orography_geopotential must be finite at col {j}, got {orog_j}"
                )));
            }
            if !ts_in.is_finite() || ts_in <= 0.0 {
                return Err(FullposError::InvalidArgument(format!(
                    "diagnose_msl: temperature must be positive and finite at col {j}, got {ts_in}"
                )));
            }

            let (eff_tstar, eff_t0) = if let Some(pbot_s) = bottom_level_pressure {
                let pbot = pbot_s[j];
                if !pbot.is_finite() || pbot <= 0.0 {
                    return Err(FullposError::InvalidArgument(format!(
                        "diagnose_msl: bottom_level_pressure must be positive and finite at col {j}, got {pbot}"
                    )));
                }
                let (ct_ts, ct_t0) = ctstar_point_f64(ts_in, ps_j, pbot, orog_j, rd, rg);
                let final_t0 = t0_s.map_or(ct_t0, |a| a[i]);
                (ct_ts, final_t0)
            } else {
                let final_t0 = t0_s.map_or(ts_in + zdtdzsg * orog_j, |a| a[i]);
                (ts_in, final_t0)
            };

            out_buf[i] = pppmer_point_f64(ps_j, orog_j, eff_tstar, eff_t0, qnh, rd, rg, extrap);
        }
        out_chunk.write_f64(off..off + n, &out_buf[..n]);
        off += n;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
#[inline(never)]
fn pppmer_batch_impl(
    ps: FloatSlice<'_>,
    orography_geopotential: FloatSlice<'_>,
    t_star: FloatSlice<'_>,
    t0: Option<FloatSlice<'_>>,
    bottom_level_pressure: Option<&[f64]>,
    qnh: bool,
    tc: CustomThermo,
    extrap: &PpExtrapConfig,
) -> Result<FloatOutBuf> {
    extrap.validate()?;
    let ncol = ps.len();
    if ncol == 0 {
        return Err(FullposError::InvalidArgument(
            "diagnose_msl requires at least one column".to_string(),
        ));
    }
    if orography_geopotential.len() != ncol || t_star.len() != ncol {
        return Err(FullposError::dim_mismatch(
            format!("orography_geopotential and t_star length {ncol}"),
            format!("({}, {})", orography_geopotential.len(), t_star.len()),
        ));
    }
    if let Some(t0_s) = t0 {
        if t0_s.len() != ncol {
            return Err(FullposError::dim_mismatch(
                format!("t0 length {ncol}"),
                t0_s.len().to_string(),
            ));
        }
    }
    if let Some(pbot_s) = bottom_level_pressure {
        if pbot_s.len() != ncol {
            return Err(FullposError::dim_mismatch(
                format!("bottom_level_pressure length {ncol}"),
                pbot_s.len().to_string(),
            ));
        }
    }

    let rd = tc.rd();
    let rg = tc.g();
    let mut out = FloatOutBuf::zeros(ncol, ps.is_f32());
    let par = should_parallelize(ncol);
    let tile_cols = fullpos_core::runtime_config::vertical_tile_cols();
    out.for_each_chunk_mut(tile_cols, par, |tile_idx, chunk| {
        run_pppmer_tile(
            ps,
            orography_geopotential,
            t_star,
            t0,
            bottom_level_pressure,
            qnh,
            rd,
            rg,
            extrap,
            tile_idx * tile_cols,
            chunk,
        )
    })?;

    Ok(out)
}

/// Convenience alias for [`pppmer_batch`].
pub fn diagnose_msl<T: FullposFloat>(
    ps: &[T],
    orography_geopotential: &[T],
    t_star: &[T],
    t0: Option<&[T]>,
    bottom_level_pressure: Option<&[f64]>,
    qnh: bool,
) -> Result<Vec<T>> {
    pppmer_batch(
        ps,
        orography_geopotential,
        t_star,
        t0,
        bottom_level_pressure,
        qnh,
    )
}

/// Diagnose mean sea-level pressure (`msl` / `qnh`) \[Pa\] with custom [`ThermodynamicConstants`].
pub fn diagnose_msl_with_constants<T: FullposFloat>(
    ps: &[T],
    orography_geopotential: &[T],
    t_star: &[T],
    t0: Option<&[T]>,
    bottom_level_pressure: Option<&[f64]>,
    qnh: bool,
    constants: &ThermodynamicConstants,
) -> Result<Vec<T>> {
    pppmer_batch_with_constants(
        ps,
        orography_geopotential,
        t_star,
        t0,
        bottom_level_pressure,
        qnh,
        constants,
    )
}

/// Diagnose mean sea-level pressure (`msl` / `qnh`) \[Pa\] with optional [`ThermodynamicConstants`]
/// and explicit [`PpExtrapConfig`].
#[allow(clippy::too_many_arguments)]
pub fn diagnose_msl_with_config<T: FullposFloat>(
    ps: &[T],
    orography_geopotential: &[T],
    t_star: &[T],
    t0: Option<&[T]>,
    bottom_level_pressure: Option<&[f64]>,
    qnh: bool,
    constants: Option<&ThermodynamicConstants>,
    extrap: &PpExtrapConfig,
) -> Result<Vec<T>> {
    pppmer_batch_with_config(
        ps,
        orography_geopotential,
        t_star,
        t0,
        bottom_level_pressure,
        qnh,
        constants,
        extrap,
    )
}

#[cfg(test)]
mod tier1_parity_tests {
    use super::*;
    use crate::constants::default_custom_thermo;
    use crate::hydrostatic::{
        compute_pp_pressures_col, gphpre_col, gphpre_pressures_col_with_prefix,
    };

    fn era5_like_l137_ab(zero_top: bool) -> (Vec<f64>, Vec<f64>) {
        let nlev = 137;
        let n_pure_half = 26; // bk[0..=25] == 0.0 -> n_pure_p == 25 pure-pressure layers
        let mut ak = vec![0.0_f64; nlev + 1];
        let mut bk = vec![0.0_f64; nlev + 1];
        for k in 0..=nlev {
            if k < n_pure_half {
                let frac = (k as f64) / ((n_pure_half - 1) as f64);
                ak[k] = if zero_top && k == 0 {
                    0.0
                } else {
                    1.0 + 7500.0 * frac * frac
                };
                bk[k] = 0.0;
            } else {
                let frac = ((k - (n_pure_half - 1)) as f64) / ((nlev - (n_pure_half - 1)) as f64);
                let b = frac.powi(3);
                ak[k] = 7501.0 * (1.0 - frac) + 15000.0 * frac * (1.0 - b);
                bk[k] = b;
            }
        }
        ak[nlev] = 0.0;
        bk[nlev] = 1.0;
        (ak, bk)
    }

    #[test]
    fn test_hybrid_top_prefix_and_ppinit_dedup_l137_parity() {
        let nlev = 137;
        let ps = 98765.4321_f64;

        for &zero_top in &[true, false] {
            let (ak, bk) = era5_like_l137_ab(zero_top);
            let mut vdelb = vec![0.0_f64; nlev];
            let mut vc = vec![0.0_f64; nlev];
            for k in 0..nlev {
                vdelb[k] = bk[k + 1] - bk[k];
                vc[k] = ak[k + 1] * bk[k] - ak[k] * bk[k + 1];
            }
            let top_p = fullpos_core::constants::TOPPRES;
            let has_zero_top = ak[0] + bk[0] * ps <= top_p;
            assert_eq!(has_zero_top, zero_top);

            let prefix =
                HybridTopPrefix::build_gphpre(&ak, &bk, &vdelb, &vc, has_zero_top, top_p, true)
                    .unwrap();
            assert_eq!(prefix.n_pure_p, 25);

            // Reference gphpre_col vs gphpre_col_with_prefix (0.0 bit-exact!)
            let (mut ph0, mut pf0, mut dp0, mut rdp0, mut lp0, mut al0, mut rt0) = (
                vec![0.0; nlev + 1],
                vec![0.0; nlev],
                vec![0.0; nlev],
                vec![0.0; nlev],
                vec![0.0; nlev],
                vec![0.0; nlev],
                vec![0.0; nlev],
            );
            let (mut ph1, mut pf1, mut dp1, mut rdp1, mut lp1, mut al1, mut rt1) = (
                vec![0.0; nlev + 1],
                vec![0.0; nlev],
                vec![0.0; nlev],
                vec![0.0; nlev],
                vec![0.0; nlev],
                vec![0.0; nlev],
                vec![0.0; nlev],
            );
            gphpre_col(
                &ak,
                &bk,
                &vdelb,
                &vc,
                ps,
                has_zero_top,
                top_p,
                true,
                &mut ph0,
                &mut pf0,
                &mut dp0,
                &mut rdp0,
                &mut lp0,
                &mut al0,
                &mut rt0,
            )
            .unwrap();
            gphpre_col_with_prefix(
                &ak,
                &bk,
                &vdelb,
                &vc,
                ps,
                has_zero_top,
                top_p,
                true,
                &prefix,
                &mut ph1,
                &mut pf1,
                &mut dp1,
                &mut rdp1,
                &mut lp1,
                &mut al1,
                &mut rt1,
            )
            .unwrap();
            assert_eq!(ph0, ph1);
            assert_eq!(pf0, pf1);
            assert_eq!(dp0, dp1);
            assert_eq!(rdp0, rdp1);
            assert_eq!(lp0, lp1);
            assert_eq!(al0, al1);
            assert_eq!(rt0, rt1);

            // gphpre_pressures_col_with_prefix (APACHE fast path): 0.0 bit-exact!
            let mut ph2 = vec![0.0; nlev + 1];
            let mut pf2 = vec![0.0; nlev];
            gphpre_pressures_col_with_prefix(
                &ak,
                &bk,
                ps,
                has_zero_top,
                &prefix,
                &mut ph2,
                &mut pf2,
            )
            .unwrap();
            assert_eq!(ph0, ph2);
            assert_eq!(pf0, pf2);

            // PpColTables parity: fill_from_pressures vs fill_from_gphpre_full / _with_prefix / fill_full_with_prefix
            let mut t_ref = PpColTables::new(nlev);
            t_ref.fill_from_pressures(&ph0, &pf0);

            let mut t_gp = PpColTables::new(nlev);
            t_gp.fill_from_gphpre_full(&ph0, &pf0, &lp0, true);
            let mut t_gpp = PpColTables::new(nlev);
            t_gpp.fill_from_gphpre_with_prefix(&ph0, &pf0, &lp0, &prefix, true);
            let mut t_full = PpColTables::new(nlev);
            t_full.fill_full_with_prefix(&ph0, &pf0, &prefix, true);

            // fill_full_with_prefix is 0.0 bit-exact!
            assert_eq!(t_ref.ln_presh, t_full.ln_presh);
            assert_eq!(t_ref.ln_presf, t_full.ln_presf);
            assert_eq!(t_ref.inv_dp_f, t_full.inv_dp_f);
            assert_eq!(t_ref.inv_dlnp_f, t_full.inv_dlnp_f);
            assert_eq!(t_ref.inv_dp_h, t_full.inv_dp_h);
            assert_eq!(t_ref.inv_dlnp_h, t_full.inv_dlnp_h);

            // fill_from_gphpre_full and fill_from_gphpre_with_prefix <= 1e-14 on L137!
            let max_ln_gp = t_ref
                .ln_presh
                .iter()
                .zip(t_gp.ln_presh.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f64, f64::max);
            let max_ln_gpp = t_ref
                .ln_presh
                .iter()
                .zip(t_gpp.ln_presh.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f64, f64::max);
            assert!(
                max_ln_gp <= 1e-14,
                "fill_from_gphpre_full ln_presh max diff {max_ln_gp:.3e} > 1e-14"
            );
            assert!(
                max_ln_gpp <= 1e-14,
                "fill_from_gphpre_with_prefix ln_presh max diff {max_ln_gpp:.3e} > 1e-14"
            );
            assert_eq!(t_ref.ln_presf, t_gpp.ln_presf);
            assert_eq!(t_ref.inv_dp_f, t_gpp.inv_dp_f);
            assert_eq!(t_ref.inv_dlnp_f, t_gpp.inv_dlnp_f);

            // PP_PRESSURE_FLOOR specialized channel fillers: 0.0 bit-exact!
            let prefix_pp = HybridTopPrefix::build_pp(&ak, &bk);
            let mut ph_pp0 = vec![0.0; nlev + 1];
            let mut pf_pp0 = vec![0.0; nlev];
            let mut ph_pp1 = vec![0.0; nlev + 1];
            let mut pf_pp1 = vec![0.0; nlev];
            compute_pp_pressures_col(&ak, &bk, ps, &mut ph_pp0, &mut pf_pp0);
            compute_pp_pressures_col_with_prefix(
                &ak,
                &bk,
                ps,
                &prefix_pp,
                &mut ph_pp1,
                &mut pf_pp1,
            );
            assert_eq!(ph_pp0, ph_pp1);
            assert_eq!(pf_pp0, pf_pp1);

            let mut tp_ref = PpColTables::new(nlev);
            tp_ref.fill_from_pressures(&ph_pp0, &pf_pp0);
            let mut tp_lin = PpColTables::new(nlev);
            tp_lin.fill_linear_p_with_prefix(&ph_pp1, &pf_pp1, &prefix_pp);
            let mut tp_ln = PpColTables::new(nlev);
            tp_ln.fill_ln_p_full_with_prefix(&ph_pp1, &pf_pp1, &prefix_pp);
            let mut tp_ppt = PpColTables::new(nlev);
            tp_ppt.fill_for_ppt_with_prefix(&ph_pp1, &pf_pp1, &prefix_pp);

            assert_eq!(tp_ref.inv_dp_f, tp_lin.inv_dp_f);
            assert_eq!(tp_ref.ln_presf, tp_ln.ln_presf);
            assert_eq!(tp_ref.inv_dlnp_f, tp_ln.inv_dlnp_f);
            assert_eq!(tp_ref.ln_presh, tp_ppt.ln_presh);
            assert_eq!(tp_ref.ln_presf, tp_ppt.ln_presf);
            assert_eq!(tp_ref.inv_dp_f, tp_ppt.inv_dp_f);
        }
    }

    #[test]
    fn test_pp2dint_tiled_linear_and_logp_parity() {
        let ak = [0.0, 5_000.0, 20_000.0, 35_000.0, 20_000.0, 0.0];
        let bk = [0.0, 0.0, 0.0, 0.15, 0.6, 1.0];
        let nlev = 5;
        let ncol = 300; // > VERTICAL_TILE_COLS (256) to exercise tiled Rayon execution
        let ps: Vec<f64> = (0..ncol).map(|j| 95_000.0 + 25.0 * (j as f64)).collect();

        // Target levels span: above top full level (upward linear extrapolation), interior, and below surface (clamp)
        let levels = [500.0, 2_500.0, 15_000.0, 55_000.0, 108_000.0];
        let nout = levels.len();

        let mut all_presh = vec![0.0_f64; ncol * (nlev + 1)];
        let mut all_presf = vec![0.0_f64; ncol * nlev];
        for j in 0..ncol {
            compute_pp_pressures_col(
                &ak,
                &bk,
                ps[j],
                &mut all_presh[j * (nlev + 1)..(j + 1) * (nlev + 1)],
                &mut all_presf[j * nlev..(j + 1) * nlev],
            );
        }
        let state = ppinit(&all_presh, &all_presf, ncol, nlev).unwrap();
        // Exact linear-in-P field and exact linear-in-ln(P) field
        let mut vals_lin_p = vec![0.0_f64; ncol * nlev];
        let mut vals_ln_p = vec![0.0_f64; ncol * nlev];
        for j in 0..ncol {
            let slope = 1.0e-4 * (1.0 + 0.002 * (j as f64));
            let offset = 10.0 + 0.01 * (j as f64);
            for k in 0..nlev {
                let p = state.presf[j * nlev + k];
                vals_lin_p[j * nlev + k] = offset + slope * p;
                vals_ln_p[j * nlev + k] = offset + 2.5 * p.ln();
            }
        }

        // 1. Parity with legacy `pp2dint` (log_pressure = false)
        let mut targets_2d = vec![0.0_f64; ncol * nout];
        for j in 0..ncol {
            targets_2d[j * nout..(j + 1) * nout].copy_from_slice(&levels);
        }
        let brackets = ppflev(&state, &targets_2d, nout).unwrap();
        let legacy = pp2dint(&state, &brackets, &vals_lin_p, &targets_2d).unwrap();
        let tiled_1d =
            pressure_pp2dint(&vals_lin_p, ncol, nlev, &ak, &bk, &ps, &levels, false).unwrap();
        let tiled_2d = column_pressure_pp2dint(
            &vals_lin_p,
            ncol,
            nlev,
            nout,
            &ak,
            &bk,
            &ps,
            &targets_2d,
            false,
        )
        .unwrap();
        assert_eq!(tiled_1d, tiled_2d, "1D vs broadcast 2D pp2dint mismatch");
        for i in 0..legacy.len() {
            assert!(
                (tiled_1d[i] - legacy[i]).abs() <= 1e-13 * legacy[i].abs().max(1.0),
                "tiled vs legacy pp2dint diff at {i}: {} vs {}",
                tiled_1d[i],
                legacy[i]
            );
        }

        // Verify upward linear extrapolation at levels[0] = 500 Pa (above top full level = 2500 Pa):
        // PP2DINT extrapolates linearly to exact `offset + slope * 500.0`, unlike PPQ which clamps to top!
        let ppq_out = pressure_ppq(&vals_lin_p, ncol, nlev, &ak, &bk, &ps, &levels).unwrap();
        for j in 0..ncol {
            let slope = 1.0e-4 * (1.0 + 0.002 * (j as f64));
            let offset = 10.0 + 0.01 * (j as f64);
            let expected_top = offset + slope * levels[0];
            assert!(
                (tiled_1d[j * nout] - expected_top).abs() <= 1e-12,
                "upward extrapolation failed at col {j}"
            );
            assert!(
                (tiled_1d[j * nout] - ppq_out[j * nout]).abs() > 0.1,
                "pp2dint must extrapolate above top rather than clamp like ppq"
            );
            // Below-surface clamp at levels[4] = 108_000 Pa
            assert_eq!(
                tiled_1d[j * nout + 4],
                vals_lin_p[j * nlev + (nlev - 1)],
                "below-surface clamp failed at col {j}"
            );
        }

        // 2. Exact linear-in-ln(P) reconstruction (including upward extrapolation!) for log_pressure = true
        let log_1d =
            pressure_pp2dint(&vals_ln_p, ncol, nlev, &ak, &bk, &ps, &levels, true).unwrap();
        let log_2d = column_pressure_pp2dint(
            &vals_ln_p,
            ncol,
            nlev,
            nout,
            &ak,
            &bk,
            &ps,
            &targets_2d,
            true,
        )
        .unwrap();
        for j in 0..ncol {
            let offset = 10.0 + 0.01 * (j as f64);
            for (l, &p_t) in levels.iter().enumerate() {
                let idx = j * nout + l;
                assert!(
                    (log_1d[idx] - log_2d[idx]).abs() <= 1e-13 * log_1d[idx].abs().max(1.0),
                    "log_pressure 1D vs 2D diff at ({j}, {l})"
                );
                if l < 4 {
                    let expected = offset + 2.5 * p_t.ln();
                    assert!(
                        (log_1d[idx] - expected).abs() <= 1e-12,
                        "log_pressure exact linear-in-lnP failed at ({j}, {l}): got={}, exp={}",
                        log_1d[idx],
                        expected
                    );
                } else {
                    assert_eq!(log_1d[idx], vals_ln_p[j * nlev + (nlev - 1)]);
                }
            }
        }

        // 3. Native f32 path check
        let vals_f32: Vec<f32> = vals_lin_p.iter().map(|&x| x as f32).collect();
        let tiled_f32 =
            pressure_pp2dint(&vals_f32, ncol, nlev, &ak, &bk, &ps, &levels, false).unwrap();
        for i in 0..tiled_f32.len() {
            assert!((tiled_f32[i] as f64 - tiled_1d[i]).abs() <= 1e-4);
        }
    }

    #[test]
    fn test_legacy_pp_chain_thermodynamic_constants_parity() {
        let def = ThermodynamicConstants::default();
        let custom = ThermodynamicConstants::from_overrides(
            Some(290.0),
            None,
            None,
            Some(9.75),
            None,
            None,
            None,
            None,
            None,
        )
        .unwrap();
        let custom_tc = custom.into_custom().unwrap();

        // 1. Continuous ICAO standard-atmosphere interface pressures under custom (rd, g)
        let zp_def = ppsta_icao_zp_with_tc(default_custom_thermo());
        assert_eq!(zp_def, PPSTA_ICAO_ZP);
        for (i, (&zp, &ln_zp)) in PPSTA_ICAO_ZP
            .iter()
            .zip(PPSTA_ICAO_LN_ZP.iter())
            .enumerate()
        {
            assert!(
                (ln_zp - zp.ln()).abs() < 1e-15,
                "PPSTA_ICAO_LN_ZP[{i}] mismatch: {ln_zp} vs {}",
                zp.ln()
            );
        }
        let zp_cust = ppsta_icao_zp_with_tc(custom_tc);
        assert_eq!(zp_cust[0], 101_325.0);
        assert_ne!(zp_cust[1], zp_def[1]);
        for i in 1..8 {
            let p_iface = zp_cust[i];
            let lnp = p_iface.ln();
            let (t_above, phi_above) =
                ppsta_icao_point_with_tc(p_iface * (1.0 - 1e-11), lnp - 1e-11, &zp_cust, custom_tc);
            let (t_below, phi_below) =
                ppsta_icao_point_with_tc(p_iface * (1.0 + 1e-11), lnp + 1e-11, &zp_cust, custom_tc);
            assert!(
                (t_above - t_below).abs() < 1e-7,
                "ICAO interface {i} temperature jump: {t_above} vs {t_below}"
            );
            assert!(
                ((phi_above - phi_below) / custom.g).abs() < 1e-4,
                "ICAO interface {i} height jump: {} vs {}",
                phi_above / custom.g,
                phi_below / custom.g
            );
        }

        // 1b. Overriding standard_surface_pressure alone recomputes all zp[0..9], keeps continuity,
        // and routes ppsta_t_fast away from the 101325 Pa fast table.
        let tc_p0_100k = ThermodynamicConstants::default()
            .with_standard_surface_pressure(100_000.0)
            .unwrap();
        let cust_p0_100k = tc_p0_100k.into_custom().unwrap();
        let zp_100k = ppsta_icao_zp_with_tc(cust_p0_100k);
        assert_eq!(zp_100k[0], 100_000.0);
        for i in 1..9 {
            assert_ne!(zp_100k[i], PPSTA_ICAO_ZP[i]);
        }
        let (t_sea, geog_sea) = ppsta_full_with_constants(&[100_000.0], &tc_p0_100k).unwrap();
        assert!((t_sea[0] - RTSUR).abs() < 1e-12);
        assert!(geog_sea[0].abs() < 1e-12);
        let (t_def_100k, _) =
            ppsta_full_with_constants(&[100_000.0], &ThermodynamicConstants::default()).unwrap();
        assert!((t_def_100k[0] - RTSUR).abs() > 0.5);
        for p in [100_000.0_f64, 25_000.0, 10_000.0, 1_500.0, 80.0, 10.0, 1.0] {
            let lnp = p.ln();
            let t_eval = ppsta_icao_point_with_tc(p, lnp, &zp_100k, cust_p0_100k).0;
            let t_fast_tc = ppsta_t_fast_with_tc(p, lnp, cust_p0_100k);
            let t_fast_tbl = ppsta_t_fast(p, lnp, &zp_100k, RD, RG);
            assert!((t_fast_tc - t_eval).abs() < 1e-12);
            assert!((t_fast_tbl - t_eval).abs() < 1e-12);
        }
        for i in 1..8 {
            let p_iface = zp_100k[i];
            let lnp = p_iface.ln();
            let (t_above, phi_above) = ppsta_icao_point_with_tc(
                p_iface * (1.0 - 1e-11),
                lnp - 1e-11,
                &zp_100k,
                cust_p0_100k,
            );
            let (t_below, phi_below) = ppsta_icao_point_with_tc(
                p_iface * (1.0 + 1e-11),
                lnp + 1e-11,
                &zp_100k,
                cust_p0_100k,
            );
            assert!(
                (t_above - t_below).abs() < 1e-7,
                "custom-p0 ICAO interface {i} temperature jump: {t_above} vs {t_below}"
            );
            assert!(
                ((phi_above - phi_below) / RG).abs() < 1e-4,
                "custom-p0 ICAO interface {i} height jump: {} vs {}",
                phi_above / RG,
                phi_below / RG
            );
        }

        // 2. Legacy ppgeop_with_constants matches ppgeop on defaults and pressure_ppgeop_with_constants on custom
        let ak = [0.0, 5_000.0, 20_000.0, 35_000.0, 20_000.0, 0.0];
        let bk = [0.0, 0.0, 0.0, 0.15, 0.6, 1.0];
        let nlev = 5;
        let ps = [101_000.0, 92_000.0];
        let ncol = ps.len();
        let orog = [100.0 * custom.g, 800.0 * custom.g];
        let t_col = [
            220.0, 235.0, 255.0, 275.0, 288.0, 218.0, 232.0, 252.0, 272.0, 284.0,
        ];
        let levels = [30_000.0, 70_000.0, 105_000.0];
        let nout = levels.len();

        let mut presh = vec![0.0; ncol * (nlev + 1)];
        let mut presf = vec![0.0; ncol * nlev];
        let mut phi_full_def = vec![0.0; ncol * nlev];
        let mut phi_full_cust = vec![0.0; ncol * nlev];
        let mut lnpr = vec![0.0; nlev];
        let mut alph = vec![0.0; nlev];
        let r0_def = vec![RD; nlev];
        let r0_cust = vec![custom.rd; nlev];
        let mut fldh = vec![0.0; nlev + 1];
        for j in 0..ncol {
            let ph = &mut presh[j * (nlev + 1)..(j + 1) * (nlev + 1)];
            let pf = &mut presf[j * nlev..(j + 1) * nlev];
            compute_pp_pressures_col(&ak, &bk, ps[j], ph, pf);
            for k in 0..nlev {
                if k == 0 && ph[k] <= 0.1 {
                    lnpr[k] = (ph[k + 1] / 0.1).ln();
                    alph[k] = core::f64::consts::LN_2;
                } else {
                    let lr = (ph[k + 1] / ph[k]).ln();
                    lnpr[k] = lr;
                    alph[k] = 1.0 - ph[k] * lr / (ph[k + 1] - ph[k]);
                }
            }
            gpgeo_col(
                &t_col[j * nlev..(j + 1) * nlev],
                &r0_def,
                &lnpr,
                &alph,
                orog[j],
                &mut fldh,
                &mut phi_full_def[j * nlev..(j + 1) * nlev],
            );
            gpgeo_col(
                &t_col[j * nlev..(j + 1) * nlev],
                &r0_cust,
                &lnpr,
                &alph,
                orog[j],
                &mut fldh,
                &mut phi_full_cust[j * nlev..(j + 1) * nlev],
            );
        }
        let state = ppinit(&presh, &presf, ncol, nlev).unwrap();
        let mut targets_2d = vec![0.0; ncol * nout];
        for j in 0..ncol {
            targets_2d[j * nout..(j + 1) * nout].copy_from_slice(&levels);
        }
        let brackets = ppflev(&state, &targets_2d, nout).unwrap();

        let g0 = ppgeop(&state, &brackets, &phi_full_def, &t_col, &targets_2d).unwrap();
        let gd = ppgeop_with_constants(&state, &brackets, &phi_full_def, &t_col, &targets_2d, &def)
            .unwrap();
        assert_eq!(g0, gd);

        let gc = ppgeop_with_constants(
            &state,
            &brackets,
            &phi_full_cust,
            &t_col,
            &targets_2d,
            &custom,
        )
        .unwrap();
        let tiled_gc = pressure_ppgeop_with_constants(
            &t_col, None, ncol, nlev, &ak, &bk, &ps, &orog, &levels, false, &custom,
        )
        .unwrap();
        for j in 0..ncol {
            for lev in 0..nout {
                let idx = j * nout + lev;
                if lev < 2 {
                    assert!(
                        (gc[idx] - tiled_gc[idx]).abs() <= 1e-10 * tiled_gc[idx].abs().max(1.0),
                        "ppgeop_with_constants vs pressure_ppgeop_with_constants mismatch at {idx}: {} vs {}",
                        gc[idx],
                        tiled_gc[idx]
                    );
                } else {
                    // Below surface: legacy ppgeop uses ptstar = tcol[nlev - 1]
                    let ptstar = t_col[j * nlev + nlev - 1];
                    let zdtdzsg = -RDTDZ1 / custom.g;
                    let ztstar = ptstar.clamp(255.0, 290.5);
                    let mut zt0 = ztstar + zdtdzsg * orog[j];
                    if 290.5 > ztstar && zt0 > 290.5 {
                        zt0 = 290.5;
                    } else if 290.5 <= ztstar && zt0 > ztstar {
                        zt0 = ztstar;
                    }
                    let zorog = fortran_sign(orog[j].abs().max(1.0), orog[j]);
                    let zalpha = custom.rd * (zt0 - ztstar) / zorog;
                    let zlnprt = (levels[lev] / ps[j]).ln();
                    let zalflpr = zalpha * zlnprt;
                    let expected = orog[j]
                        - custom.rd * ztstar * zlnprt * (1.0 + zalflpr * (0.5 + zalflpr / 6.0));
                    assert!(
                        (gc[idx] - expected).abs() <= 1e-10,
                        "ppgeop_with_constants below-surface mismatch at {idx}: {} vs {}",
                        gc[idx],
                        expected
                    );
                }
                assert!((gc[idx] - g0[idx]).abs() > 1e-2);
            }
        }

        // 3. Legacy ppt_old_with_constants matches analytical extrapolation for custom (rd, g)
        let t_old_0 = ppt_old(&state, &brackets, &t_col, &targets_2d).unwrap();
        let t_old_d = ppt_old_with_constants(&state, &brackets, &t_col, &targets_2d, &def).unwrap();
        assert_eq!(t_old_0, t_old_d);
        let t_old_c =
            ppt_old_with_constants(&state, &brackets, &t_col, &targets_2d, &custom).unwrap();
        // Below-surface target (index 2 = 105_000 Pa in col 0) depends on RD/RG lapse exponent
        let zalpha_c = -RDTDZ1 * custom.rd / custom.g;
        let lnprt = (levels[2] / ps[0]).ln();
        let a = zalpha_c * lnprt;
        let expected_t_old = t_col[nlev - 1] * (1.0 + a + 0.5 * a * a + (1.0 / 6.0) * a * a * a);
        assert!((t_old_c[2] - expected_t_old).abs() < 1e-12);
        assert!((t_old_c[2] - t_old_0[2]).abs() > 1e-4);

        // 4. Legacy pppmer_with_constants matches pppmer_batch_with_constants
        let tstar = [285.0, 280.0];
        let t0 = [290.0, 285.0];
        let m0 = pppmer(&ps, &orog, &tstar, &t0).unwrap();
        let md = pppmer_with_constants(&ps, &orog, &tstar, &t0, &def).unwrap();
        assert_eq!(m0, md);
        let mc = pppmer_with_constants(&ps, &orog, &tstar, &t0, &custom).unwrap();
        let batch_mc =
            pppmer_batch_with_constants(&ps, &orog, &tstar, Some(&t0), None, false, &custom)
                .unwrap();
        assert_eq!(mc, batch_mc);
        assert!((mc[0] - m0[0]).abs() > 1.0);
    }

    #[test]
    fn test_pp_nan_df_zero_propagation() {
        let ak = [0.0, 10_000.0, 40_000.0, 0.0];
        let bk = [0.0, 0.0, 0.2, 1.0];
        let nlev = 3;
        let ps = [100_000.0];
        let mut presh = vec![0.0; nlev + 1];
        let mut presf = vec![0.0; nlev];
        compute_pp_pressures_col(&ak, &bk, ps[0], &mut presh, &mut presf);
        let state = ppinit(&presh, &presf, 1, nlev).unwrap();
        let tables = col_tables_from_state(&state, 0);

        // Constant profile (`df == 0.0`) must still return NaN for non-finite target pressure.
        let const_vals = [280.0; 4];
        let b0 = ppflev_point(&presh, &presf, 50_000.0);
        assert!(ppintp_point(&tables, b0, 2, f64::NAN, &const_vals).is_nan());

        let nan_brackets = ppflev(&state, &[f64::NAN], 1).unwrap();
        let out_2d = pp2dint(&state, &nan_brackets, &const_vals[..nlev], &[f64::NAN]).unwrap();
        assert!(out_2d[0].is_nan());

        let out_t = ppt(&state, &nan_brackets, &const_vals[..nlev], &[f64::NAN]).unwrap();
        assert!(out_t[0].is_nan());

        let ztf_buf = [280.0; 4];
        let zr0_buf = [RD; 4];
        let icao_zp = [0.0; 9];
        assert!(ppt_eval_point_f64(
            &tables,
            b0,
            50_000.0,
            50_000.0_f64.ln(),
            false,
            0.0,
            280.0,
            280.0,
            f64::NAN,
            presf[nlev - 1].ln(),
            &ztf_buf,
            &zr0_buf,
            &icao_zp,
            RD,
            RG,
        )
        .is_nan());

        let out_t_old = ppt_old(&state, &nan_brackets, &const_vals[..nlev], &[f64::NAN]).unwrap();
        assert!(out_t_old[0].is_nan());
    }

    #[test]
    fn test_pp_chunk_cols_small_nlev_no_panic() {
        let ncol = 16_384_usize;
        let nlev = 2_usize;
        let nout = 1_usize;
        let ak = [0.0, 10_000.0, 0.0];
        let bk = [0.0, 0.2, 1.0];
        let ps = vec![101_325.0_f64; ncol];
        let values = vec![260.0_f64; ncol * nlev];
        let levels = [50_000.0_f64];
        let out = pressure_ppt(&values, ncol, nlev, &ak, &bk, &ps, &levels).unwrap();
        assert_eq!(out.len(), ncol * nout);
        assert!(out.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn test_pp_extrap_config_sensitivity_and_validation() {
        let def = PpExtrapConfig::default();
        assert!(def.validate().is_ok());
        assert!(PpExtrapConfig {
            ppt_orog_high_m: 1500.0,
            ppt_orog_low_m: 2000.0,
            ..def
        }
        .validate()
        .is_err());

        let ak = [0.0, 20_000.0, 0.0];
        let bk = [0.0, 0.5, 1.0];
        let ps = [90_000.0_f64];
        let orog = [2500.0 * RG];
        let t = [240.0_f64, 295.0];
        let levels = [100_000.0_f64];
        let g_def = pressure_ppgeop_with_config(
            &t, None, 1, 2, &ak, &bk, &ps, &orog, &levels, false, None, &def,
        )
        .unwrap();
        let g_cus = pressure_ppgeop_with_config(
            &t,
            None,
            1,
            2,
            &ak,
            &bk,
            &ps,
            &orog,
            &levels,
            false,
            None,
            &PpExtrapConfig {
                ppgeop_t_max_k: 285.0,
                ..def
            },
        )
        .unwrap();
        assert!((g_def[0] - g_cus[0]).abs() > 1.0);

        let msl_def =
            diagnose_msl_with_config(&ps, &orog, &[296.0], None, None, true, None, &def).unwrap();
        let msl_cus = diagnose_msl_with_config(
            &ps,
            &orog,
            &[296.0],
            None,
            None,
            true,
            None,
            &PpExtrapConfig {
                qnh_t0_k: 292.0,
                ..def
            },
        )
        .unwrap();
        assert!((msl_def[0] - msl_cus[0]).abs() > 10.0);

        // Regression: ppt_orog_low_m = 0.0 at porog <= 0.0 must not collapse via 0.0/0.0 -> NaN -> 0.0
        let zero_low = PpExtrapConfig {
            ppt_orog_low_m: 0.0,
            ..def
        };
        let alpha_def = ppt_extrap_alpha_with_config(0.0, 285.0, RD, RG, &def);
        let alpha_zero_0 = ppt_extrap_alpha_with_config(0.0, 285.0, RD, RG, &zero_low);
        let alpha_zero_neg = ppt_extrap_alpha_with_config(-100.0, 285.0, RD, RG, &zero_low);
        assert!((alpha_zero_0 - alpha_def).abs() <= 1e-15);
        assert!((alpha_zero_neg - alpha_def).abs() <= 1e-15);

        let ak3 = [0.0, 20_000.0, 40_000.0, 0.0];
        let bk3 = [0.0, 0.0, 0.5, 1.0];
        let t3 = [220.0_f64, 260.0, 285.0];
        let ppt_def =
            pressure_ppt_with_config(&t3, 1, 3, &ak3, &bk3, &ps, &[105_000.0], None, &def).unwrap();
        let ppt_zero_low =
            pressure_ppt_with_config(&t3, 1, 3, &ak3, &bk3, &ps, &[105_000.0], None, &zero_low)
                .unwrap();
        assert!((ppt_zero_low[0] - ppt_def[0]).abs() <= 1e-12);
    }

    #[test]
    fn test_hybrid_pressure_identity_masks_invalid_ps_and_validates_coeffs() {
        let ak_asc = [0.0, 20_000.0, 10_000.0, 0.0];
        let bk_asc = [0.0, 0.1, 0.5, 1.0];
        let nlev = 3usize;
        let ps_cases: &[&[f64]] = &[
            &[
                101_325.0,
                f64::NAN,
                0.0,
                -500.0,
                f64::INFINITY,
                f64::NEG_INFINITY,
            ],
            &[f64::NAN, 0.0, -250.0, f64::INFINITY],
        ];

        for reversed in [false, true] {
            let (ak, bk): (Vec<f64>, Vec<f64>) = if reversed {
                (
                    ak_asc.iter().copied().rev().collect(),
                    bk_asc.iter().copied().rev().collect(),
                )
            } else {
                (ak_asc.to_vec(), bk_asc.to_vec())
            };

            for &ps in ps_cases {
                let ncol = ps.len();
                let vals: Vec<f64> = (0..ncol * nlev).map(|i| 230.0 + (i as f64) * 1.7).collect();
                let u: Vec<f64> = (0..ncol * nlev).map(|i| 5.0 + (i as f64) * 0.5).collect();
                let v: Vec<f64> = (0..ncol * nlev).map(|i| -3.0 + (i as f64) * 0.25).collect();

                let out_q = hybrid_pressure_ppq(&vals, ncol, nlev, &ak, &bk, ps, &ak, &bk).unwrap();
                let out_t = hybrid_pressure_ppt(&vals, ncol, nlev, &ak, &bk, ps, &ak, &bk).unwrap();
                let (out_u, out_v) =
                    hybrid_pressure_ppuv(&u, &v, ncol, nlev, &ak, &bk, ps, &ak, &bk).unwrap();

                let vals_f32: Vec<f32> = vals.iter().map(|&x| x as f32).collect();
                let u_f32: Vec<f32> = u.iter().map(|&x| x as f32).collect();
                let v_f32: Vec<f32> = v.iter().map(|&x| x as f32).collect();
                let out_q32 =
                    hybrid_pressure_ppq(&vals_f32, ncol, nlev, &ak, &bk, ps, &ak, &bk).unwrap();
                let out_t32 =
                    hybrid_pressure_ppt(&vals_f32, ncol, nlev, &ak, &bk, ps, &ak, &bk).unwrap();
                let (out_u32, out_v32) =
                    hybrid_pressure_ppuv(&u_f32, &v_f32, ncol, nlev, &ak, &bk, ps, &ak, &bk)
                        .unwrap();

                for (j, &ps_j) in ps.iter().enumerate() {
                    let invalid = !ps_j.is_finite() || ps_j <= 0.0;
                    for k in 0..nlev {
                        let idx = j * nlev + k;
                        if invalid {
                            assert!(out_q[idx].is_nan());
                            assert!(out_t[idx].is_nan());
                            assert!(out_u[idx].is_nan());
                            assert!(out_v[idx].is_nan());
                            assert!(out_q32[idx].is_nan());
                            assert!(out_t32[idx].is_nan());
                            assert!(out_u32[idx].is_nan());
                            assert!(out_v32[idx].is_nan());
                        } else {
                            assert_eq!(out_q[idx], vals[idx]);
                            assert_eq!(out_t[idx], vals[idx]);
                            assert_eq!(out_u[idx], u[idx]);
                            assert_eq!(out_v[idx], v[idx]);
                            assert_eq!(out_q32[idx], vals_f32[idx]);
                            assert_eq!(out_t32[idx], vals_f32[idx]);
                            assert_eq!(out_u32[idx], u_f32[idx]);
                            assert_eq!(out_v32[idx], v_f32[idx]);
                        }
                    }
                }
            }
        }

        // Non-monotonic and negative hybrid coefficients must still fail on identity grids.
        let ak_bad = [0.0, 60_000.0, 10_000.0, 0.0];
        let bk_bad = [0.0, 0.0, 0.2, 1.0];
        let ak_neg = [-100.0, 20_000.0, 10_000.0, 0.0];
        let ps_bad = [f64::NAN, 0.0];
        let v2 = vec![260.0_f64; 2 * nlev];
        for (a_err, b_err) in [(&ak_bad[..], &bk_bad[..]), (&ak_neg[..], &bk_asc[..])] {
            assert!(
                hybrid_pressure_ppq(&v2, 2, nlev, a_err, b_err, &ps_bad, a_err, b_err).is_err()
            );
            assert!(
                hybrid_pressure_ppt(&v2, 2, nlev, a_err, b_err, &ps_bad, a_err, b_err).is_err()
            );
            assert!(
                hybrid_pressure_ppuv(&v2, &v2, 2, nlev, a_err, b_err, &ps_bad, a_err, b_err)
                    .is_err()
            );
        }
    }

    #[test]
    fn test_pp2dint_masks_invalid_ps_and_validates_coeffs() {
        let ak_asc = [0.0, 20_000.0, 10_000.0, 0.0];
        let bk_asc = [0.0, 0.1, 0.5, 1.0];
        let nlev = 3usize;
        let levels = [30_000.0_f64, 65_000.0, 95_000.0];
        let nout = levels.len();
        let ps_mixed = [
            101_325.0,
            -500.0,
            0.0,
            f64::NAN,
            f64::INFINITY,
            f64::NEG_INFINITY,
        ];
        let ncol = ps_mixed.len();
        let vals: Vec<f64> = (0..ncol * nlev).map(|i| 220.0 + (i as f64) * 3.5).collect();
        let vals_f32: Vec<f32> = vals.iter().map(|&x| x as f32).collect();
        let col_targets: Vec<f64> = (0..ncol).flat_map(|_| levels.iter().copied()).collect();

        for reversed in [false, true] {
            let (ak, bk): (Vec<f64>, Vec<f64>) = if reversed {
                (
                    ak_asc.iter().copied().rev().collect(),
                    bk_asc.iter().copied().rev().collect(),
                )
            } else {
                (ak_asc.to_vec(), bk_asc.to_vec())
            };

            for log_p in [false, true] {
                let ref0 = pressure_pp2dint(
                    &vals[..nlev],
                    1,
                    nlev,
                    &ak,
                    &bk,
                    &[ps_mixed[0]],
                    &levels,
                    log_p,
                )
                .unwrap();
                let out_1d =
                    pressure_pp2dint(&vals, ncol, nlev, &ak, &bk, &ps_mixed, &levels, log_p)
                        .unwrap();
                let out_col = column_pressure_pp2dint(
                    &vals,
                    ncol,
                    nlev,
                    nout,
                    &ak,
                    &bk,
                    &ps_mixed,
                    &col_targets,
                    log_p,
                )
                .unwrap();
                let out_1d_f32 =
                    pressure_pp2dint(&vals_f32, ncol, nlev, &ak, &bk, &ps_mixed, &levels, log_p)
                        .unwrap();

                for m in 0..nout {
                    assert!((out_1d[m] - ref0[m]).abs() <= 1e-12);
                    assert!((out_col[m] - ref0[m]).abs() <= 1e-12);
                    assert!((f64::from(out_1d_f32[m]) - ref0[m]).abs() <= 1e-3);
                }
                for j in 1..ncol {
                    for m in 0..nout {
                        assert!(out_1d[j * nout + m].is_nan());
                        assert!(out_col[j * nout + m].is_nan());
                        assert!(out_1d_f32[j * nout + m].is_nan());
                    }
                }
            }
        }

        // All-masked ps succeeds and outputs all-NaN; non-monotonic (ak, bk) still fails.
        let ps_all = [f64::NAN, 0.0, -100.0];
        let out_all = pressure_pp2dint(
            &vals[..3 * nlev],
            3,
            nlev,
            &ak_asc,
            &bk_asc,
            &ps_all,
            &levels,
            false,
        )
        .unwrap();
        assert!(out_all.iter().all(|x| x.is_nan()));

        let ak_bad = [0.0, 60_000.0, 10_000.0, 0.0];
        let bk_bad = [0.0, 0.0, 0.2, 1.0];
        assert!(pressure_pp2dint(
            &vals[..3 * nlev],
            3,
            nlev,
            &ak_bad,
            &bk_bad,
            &ps_all,
            &levels,
            false
        )
        .is_err());
    }
}
