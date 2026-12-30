//! Cloud overlap, cloud base/levels, precipitation type, CY49R1 `RADVIS` visibility,
//! and 4-layer marine sea-fog diagnostics following ECMWF OpenIFS CY49R1.
//!
//! Implements:
//! - `cldpp.F90`, `sucld.F90`, `cloud_overlap_decorr_len.F90`, and
//!   `radiation_cloud_cover.F90` (`diagnose_cloud_cover_batch*`,
//!   `StreamingCloudCoverAccumulator`)
//! - `diag_clouds.F90` & `sucumf.F90` (`diagnose_cloud_base_and_levels_batch*`,
//!   `StreamingCloudBaseAccumulator`, `diagnose_precip_type_batch*`)
//! - `radvis.F90` & `susrtcop.F90` (`diagnose_visibility_batch*`,
//!   `diagnose_visibility_with_aerosol_model_batch_with_constants`)
//! - Coupled 4-layer sea-fog diagnostics (`diagnose_sea_fog_batch*`,
//!   `StreamingSeaFogAccumulator`)
//! - OpenIFS CY50R1 `fpicing.F90` aviation icing index (`IcingConstants`,
//!   `icing_index_point_with`, `diagnose_icing_batch_with_constants`)

use core::f64::consts::PI;
use core::sync::atomic::{AtomicBool, Ordering};

use fullpos_core::fast_math::{fast_exp_f64, fast_ln_f64};
use fullpos_core::streaming::{
    ensure_not_consumed, reset_vec_with, should_parallelize, take_or_clone_vec, StackScratchBuf,
    StreamDirection, StreamingAccumulator, StreamingMemoryEstimate, STREAM_TILE_COLS,
};
use fullpos_core::thermo::saturation_vapor_pressure_tetens;
use fullpos_core::thermo_constants::{
    resolve_custom_thermo, use_default_thermo, CustomThermo, DefaultThermo, ThermoConstSource,
    ThermodynamicConstants,
};
use fullpos_core::{
    clamp_max_nan, clamp_min_nan, clamp_nan, max_nan, min_nan, FloatSliceMut, FloatSliceRef,
    FullposError, FullposFloat, Result,
};
use rayon::prelude::*;

use crate::aerosol::AerosolExtinctionModel;
use crate::execution::{adaptive_tile_plan, validate_top_down_field, VerticalOrder};
use crate::moist_thermo::{
    resolve_liquid_r2es, resolve_liquid_tetens, satur_liquid_qsat_with_moist_opt,
    MoistThermoConstants,
};

// ---------------------------------------------------------------------------
// Upstream OpenIFS CY49R1 defaults (`sucld.F90`, `suecrad.F90`, `sucumf.F90`,
// `diag_clouds.F90`, `radvis.F90`, `susrtcop.F90`)
// ---------------------------------------------------------------------------

/// `radiation_cloud_cover.F90::MaxCloudFrac` (`1.0 - 10 * eps`).
const MAX_CLOUD_FRAC: f64 = 1.0 - 10.0 * f64::EPSILON;

/// `cloud_overlap_decorr_len.F90` / `suecrad.F90` `NDECOLAT=1` coefficients.
const DECOLAT1_INTERCEPT_KM: f64 = 2.899;
const DECOLAT1_SLOPE_KM_DEG: f64 = 0.02759;

/// `cloud_overlap_decorr_len.F90` / `suecrad.F90:713-714` `NDECOLAT=2` coefficients.
const RCADECOR_KM: f64 = 0.75;
const RCBDECOR_KM: f64 = 2.149;

/// Exact CY49R1 `radvis.F90:104` `-ln(0.02)` literal.
const DEFAULT_ZLOGNETA: f64 = 3.912023_f64;

/// Numerical fit coefficients for wet-bulb temperature in `diag_clouds.F90:164-168`.
const ZTW1: f64 = 1329.31;
const ZTW2: f64 = 0.0074615;
const ZTW3: f64 = 0.85e5;
const ZTW4: f64 = 40.637;
const ZTW5: f64 = 275.0;

// ---------------------------------------------------------------------------
// Cloud overlap, decorrelation, and visibility configuration enums & structs
// ---------------------------------------------------------------------------

/// Vertical cloud-overlap assumption used for total/low/mid/high cloud diagnostics.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum CloudOverlapScheme {
    /// ECMWF IFS maximum-random overlap between contiguous/separated cloud layers.
    #[default]
    MaximumRandom,
    /// Maximum overlap across all cloud layers.
    Maximum,
    /// Independent random overlap across all cloud layers.
    Random,
    /// Generalized exponential-random overlap with decorrelation length (`CLDPP` `LUSEPRE2017RAD=.FALSE.`).
    GeneralizedExponential,
}

/// Latitude dependence of cloud-overlap decorrelation length (`cloud_overlap_decorr_len.F90::KDECOLAT`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum DecorrLatMode {
    /// Constant decorrelation length `rdecorr_cf_km` (`NDECOLAT = 0`).
    #[default]
    Constant = 0,
    /// Linear in absolute latitude (`NDECOLAT = 1`, Shonk et al. 2010 Eq. 13).
    LinearLat = 1,
    /// Smoothed cosine-squared latitude dependence (`NDECOLAT = 2`).
    CosineSqLat = 2,
}

/// Visibility parameterization selector matching CY49R1 `radvis.F90::CLVISIB_ALGOR`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum VisibilityAlgorithm {
    /// Empirical fit to observations (Gultepe 2006 liquid + Stoelinga-Warner 1999 ice/snow/rain).
    #[default]
    ObsFit,
    /// IFS radiation visible-band (`JSW = 10`, 0.55 um) optical coefficients (`RSASWA/B`, `RSFUA0/1`).
    IfsRad,
}

/// Koschmieder visibility regime thresholds \[m\] and visual contrast ratio.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VisibilityThresholds {
    /// Dense fog threshold \[m\] (default `200.0`).
    pub dense_fog_m: f64,
    /// Fog threshold \[m\] (default `1000.0`).
    pub fog_m: f64,
    /// Mist / haze threshold \[m\] (default `10000.0`).
    pub mist_m: f64,
    /// Visual contrast threshold `\epsilon` in Koschmieder's law (default `0.02`).
    pub contrast_threshold: f64,
}

impl Default for VisibilityThresholds {
    #[inline]
    fn default() -> Self {
        Self {
            dense_fog_m: 200.0,
            fog_m: 1000.0,
            mist_m: 10000.0,
            contrast_threshold: 0.02,
        }
    }
}

impl VisibilityThresholds {
    /// Convert this visibility threshold configuration into a validated [`CloudFogConstants`].
    #[inline]
    pub fn to_cloud_fog_constants(&self) -> CloudFogConstants {
        CloudFogConstants {
            dense_fog_vis_m: self.dense_fog_m,
            fog_vis_m: self.fog_m,
            mist_vis_m: self.mist_m,
            contrast_threshold: self.contrast_threshold,
            ..CloudFogConstants::default()
        }
    }
}

// ---------------------------------------------------------------------------
// Validated CY49R1 CloudFogConstants & zero-overhead dispatch
// ---------------------------------------------------------------------------

/// Validated, immutable runtime constants for CY49R1 cloud overlap, cloud base/levels,
/// precipitation type, `RADVIS` visibility, and 4-layer marine sea-fog diagnostics.
///
/// Defaults match ECMWF OpenIFS CY49R1 (`cldpp.F90`, `sucld.F90`, `sucumf.F90`,
/// `diag_clouds.F90`, `radvis.F90`, and `susrtcop.F90` `JSW=10`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CloudFogConstants {
    // --- Overlap (`cldpp.F90` / `sucld.F90`) ---
    /// High/mid cloud boundary eta `RETAHB` \[1\] (`0.45`).
    pub retahb: f64,
    /// Mid/low cloud boundary eta `RETAMB` \[1\] (`0.80`).
    pub retamb: f64,
    /// Cloud fraction security offset `REPSEC` \[1\] (`1.0e-12`).
    pub repsec: f64,
    /// Minimum cloud fraction floor `REPCLC` \[1\] (`1.0e-12`).
    pub repclc: f64,
    /// Constant cloud-edge decorrelation length `RDECORR_CF` \[km\] (`2.0`).
    pub rdecorr_cf_km: f64,
    /// Linear-latitude decorrelation intercept (`NDECOLAT = 1`) \[km\] (`2.899`).
    pub decolat1_intercept_km: f64,
    /// Linear-latitude decorrelation slope (`NDECOLAT = 1`) [km deg-1] (`0.02759`).
    pub decolat1_slope_km_deg: f64,
    /// Cosine-squared decorrelation minimum (`NDECOLAT = 2`, `RCADECOR`) \[km\] (`0.75`).
    pub rcadecor_km: f64,
    /// Cosine-squared decorrelation amplitude (`NDECOLAT = 2`, `RCBDECOR`) \[km\] (`2.149`).
    pub rcbdecor_km: f64,

    // --- Cloud base / levels / precip (`diag_clouds.F90` / `sucumf.F90`) ---
    /// Cloud base height missing/limit sentinel `RBASE0` \[m\] (`25000.0`).
    pub rbase0_m: f64,
    /// Stratiform cloud-base minimum cloud fraction (`0.01`).
    pub cbase_cc_min: f64,
    /// Stratiform cloud-base minimum total condensate `ql + qi` [kg kg-1] (`1.0e-6`).
    pub cbase_cwc_min: f64,
    /// Aviation ceiling minimum cloud fraction (5 octas) (`0.5`).
    pub ceiling_cc_min: f64,
    /// Minimum pressure for wet-bulb 0C/1C search \[Pa\] (`6000.0`).
    pub twetb_p_min_pa: f64,
    /// Minimum surface precipitation flux for WMO precip-type diagnosis [kg m-2 s-1] (`1.0e-10`).
    pub precip_min_flux: f64,
    /// Warm-regime (`T2m > t_ref`) surface rain fraction minimum for rain (`1`) (`0.8`).
    pub precip_warm_rain_frac_min: f64,
    /// Warm-regime (`T2m > t_ref`) surface rain fraction minimum for sleet (`7`) (`0.2`).
    pub precip_warm_sleet_frac_min: f64,
    /// Sub-freezing (`T2m <= t_ref`) top-of-freezing-layer rain fraction maximum for freezing drizzle (`12`) (`0.01`).
    pub precip_toprfz_drizzle_frac_max: f64,
    /// Sub-freezing (`T2m <= t_ref`) top-of-freezing-layer rain fraction minimum for ice pellets (`8`) (`0.2`).
    pub precip_toprfz_pellet_frac_min: f64,
    /// Sub-freezing (`T2m <= t_ref`) surface rain fraction threshold separating snow/pellets from freezing rain/drizzle (`0.5`).
    pub precip_cold_rain_frac_thresh: f64,
    /// Wet-bulb temperature polynomial fit constant `ZTW1` (`1329.31`).
    pub ztw1: f64,
    /// Wet-bulb temperature polynomial fit pressure slope `ZTW2` (`0.0074615`).
    pub ztw2: f64,
    /// Wet-bulb temperature polynomial fit pressure offset `ZTW3` \[Pa\] (`0.85e5`).
    pub ztw3: f64,
    /// Wet-bulb temperature polynomial fit temperature slope `ZTW4` (`40.637`).
    pub ztw4: f64,
    /// Wet-bulb temperature polynomial fit temperature offset `ZTW5` \[K\] (`275.0`).
    pub ztw5: f64,

    // --- Visibility (`radvis.F90` + `susrtcop.F90` `JSW=10`) ---
    /// Liminal visual contrast threshold `\eta` \[1\] (`0.02`).
    pub contrast_threshold: f64,
    /// Log contrast threshold `-ln(\eta)` (`radvis.F90::ZLOGNETA`, default `3.912023`).
    pub zlogneta: f64,
    /// Clean-air Rayleigh maximum visibility \[m\] (`1.0e5`).
    pub rayleigh_vis_max_m: f64,
    /// Gultepe (2006) cloud liquid droplet number concentration `ZND_LIQ` [cm-3] (`50.0`).
    pub obsfit_nd_liq_cm3: f64,
    /// Gultepe (2006) visibility prefactor (`1002.0`).
    pub obsfit_gultepe_scale: f64,
    /// Gultepe (2006) liquid extinction exponent (`0.6473`).
    pub obsfit_gultepe_exp: f64,
    /// Stoelinga-Warner (1999) ice extinction coefficient [m-1 / (g m-3)] (`163.9e-3`).
    pub obsfit_ice_coeff: f64,
    /// Modified Stallabrass/Stoelinga-Warner snow extinction coefficient (`4.0e-3`).
    pub obsfit_snow_coeff: f64,
    /// Snow extinction water-content exponent (`0.78`).
    pub obsfit_snow_exp: f64,
    /// Modified Stoelinga-Warner rain extinction coefficient (`5.0e-3`).
    pub obsfit_rain_coeff: f64,
    /// Rain extinction water-content exponent (`0.75`).
    pub obsfit_rain_exp: f64,
    /// `IFSRAD` cloud liquid effective radius \[um\] (`10.0`).
    pub ifsrad_re_liq_um: f64,
    /// `IFSRAD` cloud ice effective diameter \[um\] (`60.0`).
    pub ifsrad_de_ice_um: f64,
    /// `IFSRAD` rain effective radius \[um\] (`1000.0`).
    pub ifsrad_re_rain_um: f64,
    /// `IFSRAD` snow effective diameter \[um\] (`2000.0`).
    pub ifsrad_de_snow_um: f64,
    /// Slingo (1989) `RSASWA(10)` (`2.672e-2`).
    pub ifsrad_rsaswa: f64,
    /// Slingo (1989) `RSASWB(10)` (`1.320`).
    pub ifsrad_rsaswb: f64,
    /// Fu (1996) `RSFUA0(10)` (`-9.45458e-5`).
    pub ifsrad_rsfua0: f64,
    /// Fu (1996) `RSFUA1(10)` (`2.52061`).
    pub ifsrad_rsfua1: f64,
    /// `IFSRAD` liquid mass extinction coefficient [m-1 / (g m-3)].
    pub ifsrad_k_liq: f64,
    /// `IFSRAD` ice mass extinction coefficient [m-1 / (g m-3)].
    pub ifsrad_k_ice: f64,
    /// `IFSRAD` rain mass extinction coefficient [m-1 / (g m-3)].
    pub ifsrad_k_rain: f64,
    /// `IFSRAD` snow mass extinction coefficient [m-1 / (g m-3)].
    pub ifsrad_k_snow: f64,

    // --- 4-Layer Sea-Fog Thresholds ---
    /// Dense fog visibility threshold \[m\] (`200.0`).
    pub dense_fog_vis_m: f64,
    /// Fog visibility threshold \[m\] (`1000.0`).
    pub fog_vis_m: f64,
    /// Mist / haze visibility threshold \[m\] (`10000.0`).
    pub mist_vis_m: f64,
    /// Minimum cloud liquid water content for fog/stratus layer [kg kg-1] (`1.0e-5`).
    pub fog_ql_min_kg_kg: f64,
    /// Minimum cloud fraction for fog/stratus layer \[1\] (`0.05`).
    pub fog_cc_min: f64,
    /// Maximum boundary-layer altitude for fog/stratus LWP & depth integration \[m\] (`2000.0`).
    pub fog_top_max_z_m: f64,
    /// Minimum near-surface relative humidity for moist fog coupling \[1\] (`0.95`).
    pub fog_rh_min: f64,
    /// Maximum surface dewpoint depression `T - T_d` for moist fog coupling \[K\] (`1.0`).
    pub fog_t_td_max_k: f64,
    /// Air-sea contrast threshold `T_sfc - SST` separating advection vs steam sea fog \[K\] (`0.0`).
    pub fog_sst_inversion_k: f64,
    /// Maximum lifted marine stratus cloud-base height above sea surface \[m\] (`500.0`).
    pub lifted_stratus_max_base_m: f64,
}

const DEFAULT_CLOUD_FOG_CONSTANTS: CloudFogConstants = CloudFogConstants {
    retahb: 0.45,
    retamb: 0.80,
    repsec: 1.0e-12,
    repclc: 1.0e-12,
    rdecorr_cf_km: 2.0,
    decolat1_intercept_km: DECOLAT1_INTERCEPT_KM,
    decolat1_slope_km_deg: DECOLAT1_SLOPE_KM_DEG,
    rcadecor_km: RCADECOR_KM,
    rcbdecor_km: RCBDECOR_KM,
    rbase0_m: 25_000.0,
    cbase_cc_min: 0.01,
    cbase_cwc_min: 1.0e-6,
    ceiling_cc_min: 0.5,
    twetb_p_min_pa: 6000.0,
    precip_min_flux: 1.0e-10,
    precip_warm_rain_frac_min: 0.8,
    precip_warm_sleet_frac_min: 0.2,
    precip_toprfz_drizzle_frac_max: 0.01,
    precip_toprfz_pellet_frac_min: 0.2,
    precip_cold_rain_frac_thresh: 0.5,
    ztw1: ZTW1,
    ztw2: ZTW2,
    ztw3: ZTW3,
    ztw4: ZTW4,
    ztw5: ZTW5,
    contrast_threshold: 0.02,
    zlogneta: DEFAULT_ZLOGNETA,
    rayleigh_vis_max_m: 1.0e5,
    obsfit_nd_liq_cm3: 50.0,
    obsfit_gultepe_scale: 1002.0,
    obsfit_gultepe_exp: 0.6473,
    obsfit_ice_coeff: 163.9e-3,
    obsfit_snow_coeff: 4.0e-3,
    obsfit_snow_exp: 0.78,
    obsfit_rain_coeff: 5.0e-3,
    obsfit_rain_exp: 0.75,
    ifsrad_re_liq_um: 10.0,
    ifsrad_de_ice_um: 60.0,
    ifsrad_re_rain_um: 1000.0,
    ifsrad_de_snow_um: 2000.0,
    ifsrad_rsaswa: 2.672e-2,
    ifsrad_rsaswb: 1.320,
    ifsrad_rsfua0: -9.45458e-5,
    ifsrad_rsfua1: 2.52061,
    ifsrad_k_liq: DEFAULT_IFSRAD_K_LIQ,
    ifsrad_k_ice: DEFAULT_IFSRAD_K_ICE,
    ifsrad_k_rain: DEFAULT_IFSRAD_K_RAIN,
    ifsrad_k_snow: DEFAULT_IFSRAD_K_SNOW,
    dense_fog_vis_m: 200.0,
    fog_vis_m: 1000.0,
    mist_vis_m: 10000.0,
    fog_ql_min_kg_kg: 1.0e-5,
    fog_cc_min: 0.05,
    fog_top_max_z_m: 2000.0,
    fog_rh_min: 0.95,
    fog_t_td_max_k: 1.0,
    fog_sst_inversion_k: 0.0,
    lifted_stratus_max_base_m: 500.0,
};

impl Default for CloudFogConstants {
    #[inline]
    fn default() -> Self {
        DEFAULT_CLOUD_FOG_CONSTANTS
    }
}

impl CloudFogConstants {
    /// Validate that all fields are finite and satisfy physical bound invariants.
    pub fn validate(&self) -> Result<()> {
        macro_rules! check_cf {
            (pos: $($f:ident),+ $(,)?) => {
                $(if !self.$f.is_finite() || self.$f <= 0.0 {
                    return Err(FullposError::InvalidArgument(format!(
                        "CloudFogConstants.{} must be finite and positive, got {}", stringify!($f), self.$f
                    )));
                })+
            };
            (nonneg: $($f:ident),+ $(,)?) => {
                $(if !self.$f.is_finite() || self.$f < 0.0 {
                    return Err(FullposError::InvalidArgument(format!(
                        "CloudFogConstants.{} must be finite and non-negative, got {}", stringify!($f), self.$f
                    )));
                })+
            };
            (fin: $($f:ident),+ $(,)?) => {
                $(if !self.$f.is_finite() {
                    return Err(FullposError::InvalidArgument(format!(
                        "CloudFogConstants.{} must be finite, got {}", stringify!($f), self.$f
                    )));
                })+
            };
        }
        check_cf!(
            pos: retahb, retamb, repsec, repclc, rdecorr_cf_km, decolat1_intercept_km,
            rcadecor_km, rbase0_m, twetb_p_min_pa, ztw1, ztw3, ztw5,
            contrast_threshold, zlogneta, rayleigh_vis_max_m, obsfit_nd_liq_cm3,
            obsfit_gultepe_scale, obsfit_gultepe_exp, obsfit_snow_exp, obsfit_rain_exp,
            ifsrad_re_liq_um, ifsrad_de_ice_um, ifsrad_re_rain_um, ifsrad_de_snow_um,
            ifsrad_k_liq, ifsrad_k_ice, ifsrad_k_rain, ifsrad_k_snow,
            dense_fog_vis_m, fog_vis_m, mist_vis_m, fog_top_max_z_m, fog_t_td_max_k,
            lifted_stratus_max_base_m
        );
        check_cf!(
            nonneg: decolat1_slope_km_deg, rcbdecor_km, cbase_cc_min, cbase_cwc_min,
            ceiling_cc_min, precip_min_flux, ztw2, ztw4, obsfit_ice_coeff,
            obsfit_snow_coeff, obsfit_rain_coeff, fog_ql_min_kg_kg, fog_cc_min, fog_rh_min
        );
        check_cf!(fin: ifsrad_rsaswa, ifsrad_rsaswb, ifsrad_rsfua0, ifsrad_rsfua1, fog_sst_inversion_k);
        if self.retahb >= self.retamb || self.retamb > 1.0 {
            return Err(FullposError::InvalidArgument(format!(
                "CloudFogConstants requires 0 < retahb < retamb <= 1, got ({}, {})",
                self.retahb, self.retamb
            )));
        }
        if self.repsec >= 0.5 || self.repclc >= 0.5 {
            return Err(FullposError::InvalidArgument(format!(
                "CloudFogConstants requires repsec < 0.5 and repclc < 0.5, got ({}, {})",
                self.repsec, self.repclc
            )));
        }
        if self.contrast_threshold >= 1.0 {
            return Err(FullposError::InvalidArgument(format!(
                "CloudFogConstants.contrast_threshold must be in (0, 1), got {}",
                self.contrast_threshold
            )));
        }
        if self.dense_fog_vis_m > self.fog_vis_m || self.fog_vis_m > self.mist_vis_m {
            return Err(FullposError::InvalidArgument(format!(
                "CloudFogConstants requires dense_fog_vis_m <= fog_vis_m <= mist_vis_m, got ({}, {}, {})",
                self.dense_fog_vis_m, self.fog_vis_m, self.mist_vis_m
            )));
        }
        for (name, val) in [
            ("precip_warm_rain_frac_min", self.precip_warm_rain_frac_min),
            (
                "precip_warm_sleet_frac_min",
                self.precip_warm_sleet_frac_min,
            ),
            (
                "precip_toprfz_drizzle_frac_max",
                self.precip_toprfz_drizzle_frac_max,
            ),
            (
                "precip_toprfz_pellet_frac_min",
                self.precip_toprfz_pellet_frac_min,
            ),
            (
                "precip_cold_rain_frac_thresh",
                self.precip_cold_rain_frac_thresh,
            ),
        ] {
            if !val.is_finite() || val <= 0.0 || val >= 1.0 {
                return Err(FullposError::InvalidArgument(format!(
                    "CloudFogConstants.{name} must be finite and in (0, 1), got {val}"
                )));
            }
        }
        if self.precip_warm_sleet_frac_min >= self.precip_warm_rain_frac_min {
            return Err(FullposError::InvalidArgument(format!(
                "CloudFogConstants requires precip_warm_sleet_frac_min < precip_warm_rain_frac_min, got ({}, {})",
                self.precip_warm_sleet_frac_min, self.precip_warm_rain_frac_min
            )));
        }
        if self.precip_toprfz_drizzle_frac_max >= self.precip_toprfz_pellet_frac_min {
            return Err(FullposError::InvalidArgument(format!(
                "CloudFogConstants requires precip_toprfz_drizzle_frac_max < precip_toprfz_pellet_frac_min, got ({}, {})",
                self.precip_toprfz_drizzle_frac_max, self.precip_toprfz_pellet_frac_min
            )));
        }
        Ok(())
    }

    /// Return `true` when every field equals the CY49R1 default bit-for-bit.
    #[inline]
    pub fn is_default(&self) -> bool {
        *self == DEFAULT_CLOUD_FOG_CONSTANTS
    }
}

/// Precomputed derived constants for validated [`CloudFogConstants`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ResolvedCloudFogConstants {
    /// Underlying validated scalar constants.
    pub c: CloudFogConstants,
    /// `-ln(contrast_threshold)` (`3.912023` when `contrast_threshold == 0.02`).
    pub zlogneta: f64,
    /// Clean-air Rayleigh extinction coefficient [m-1].
    pub zrayext: f64,
    /// `OBSFIT` Gultepe liquid prefactor `zlogneta / obsfit_gultepe_scale`.
    pub obsfit_liq_prefactor: f64,
    /// `IFSRAD` liquid mass extinction coefficient [m-1 / (g m-3)].
    pub ifsrad_k_liq: f64,
    /// `IFSRAD` ice mass extinction coefficient [m-1 / (g m-3)].
    pub ifsrad_k_ice: f64,
    /// `IFSRAD` rain mass extinction coefficient [m-1 / (g m-3)].
    pub ifsrad_k_rain: f64,
    /// `IFSRAD` snow mass extinction coefficient [m-1 / (g m-3)].
    pub ifsrad_k_snow: f64,
}

impl ResolvedCloudFogConstants {
    /// Validate `c` and precompute visibility optical coefficients.
    pub fn new(c: CloudFogConstants) -> Result<Self> {
        c.validate()?;
        let zlogneta = if c.zlogneta != DEFAULT_ZLOGNETA {
            c.zlogneta
        } else if c.contrast_threshold != 0.02 {
            -fast_ln_f64(c.contrast_threshold)
        } else {
            DEFAULT_ZLOGNETA
        };
        let ifsrad_k_liq = if c.ifsrad_k_liq != DEFAULT_IFSRAD_K_LIQ {
            c.ifsrad_k_liq
        } else {
            c.ifsrad_rsaswa + c.ifsrad_rsaswb / c.ifsrad_re_liq_um
        };
        let ifsrad_k_ice = if c.ifsrad_k_ice != DEFAULT_IFSRAD_K_ICE {
            c.ifsrad_k_ice
        } else {
            c.ifsrad_rsfua0 + c.ifsrad_rsfua1 / c.ifsrad_de_ice_um
        };
        let ifsrad_k_rain = if c.ifsrad_k_rain != DEFAULT_IFSRAD_K_RAIN {
            c.ifsrad_k_rain
        } else {
            c.ifsrad_rsaswa + c.ifsrad_rsaswb / c.ifsrad_re_rain_um
        };
        let ifsrad_k_snow = if c.ifsrad_k_snow != DEFAULT_IFSRAD_K_SNOW {
            c.ifsrad_k_snow
        } else {
            c.ifsrad_rsfua0 + c.ifsrad_rsfua1 / c.ifsrad_de_snow_um
        };
        for (name, val) in [
            ("ifsrad_k_liq", ifsrad_k_liq),
            ("ifsrad_k_ice", ifsrad_k_ice),
            ("ifsrad_k_rain", ifsrad_k_rain),
            ("ifsrad_k_snow", ifsrad_k_snow),
        ] {
            if !val.is_finite() || val <= 0.0 {
                return Err(FullposError::InvalidArgument(format!(
                    "CloudFogConstants derived {name} must be finite and positive, got {val}"
                )));
            }
        }
        Ok(Self {
            c,
            zlogneta,
            zrayext: zlogneta / c.rayleigh_vis_max_m,
            obsfit_liq_prefactor: zlogneta / c.obsfit_gultepe_scale,
            ifsrad_k_liq,
            ifsrad_k_ice,
            ifsrad_k_rain,
            ifsrad_k_snow,
        })
    }
}

const DEFAULT_ZRAYEXT: f64 = DEFAULT_ZLOGNETA / 1.0e5;
const DEFAULT_OBSFIT_LIQ_PREFACTOR: f64 = DEFAULT_ZLOGNETA / 1002.0;
const DEFAULT_IFSRAD_K_LIQ: f64 = 2.672e-2 + 1.320 / 10.0;
const DEFAULT_IFSRAD_K_ICE: f64 = -9.45458e-5 + 2.52061 / 60.0;
const DEFAULT_IFSRAD_K_RAIN: f64 = 2.672e-2 + 1.320 / 1000.0;
const DEFAULT_IFSRAD_K_SNOW: f64 = -9.45458e-5 + 2.52061 / 2000.0;

/// Zero-sized compile-time default provider for CY49R1 [`CloudFogConstants`].
#[derive(Debug, Clone, Copy)]
pub struct DefaultCloudFog;

/// Runtime custom constant provider wrapping [`ResolvedCloudFogConstants`].
#[derive(Debug, Clone, Copy)]
pub struct CustomCloudFog(pub ResolvedCloudFogConstants);

macro_rules! define_cloud_fog_const_source {
    (fields: [$($f:ident),+ $(,)?], derived: [$($d:ident),+ $(,)?]) => {
        /// Zero-overhead constant provider trait for cloud, visibility, and sea-fog kernels.
        pub trait CloudFogConstSource: Copy + Sync {
            $(fn $f(self) -> f64;)+
            $(fn $d(self) -> f64;)+
        }
        impl CloudFogConstSource for DefaultCloudFog {
            $(
                #[inline(always)]
                fn $f(self) -> f64 { DEFAULT_CLOUD_FOG_CONSTANTS.$f }
            )+
            #[inline(always)]
            fn zlogneta(self) -> f64 { DEFAULT_ZLOGNETA }
            #[inline(always)]
            fn zrayext(self) -> f64 { DEFAULT_ZRAYEXT }
            #[inline(always)]
            fn obsfit_liq_prefactor(self) -> f64 { DEFAULT_OBSFIT_LIQ_PREFACTOR }
            #[inline(always)]
            fn ifsrad_k_liq(self) -> f64 { DEFAULT_IFSRAD_K_LIQ }
            #[inline(always)]
            fn ifsrad_k_ice(self) -> f64 { DEFAULT_IFSRAD_K_ICE }
            #[inline(always)]
            fn ifsrad_k_rain(self) -> f64 { DEFAULT_IFSRAD_K_RAIN }
            #[inline(always)]
            fn ifsrad_k_snow(self) -> f64 { DEFAULT_IFSRAD_K_SNOW }
        }
        impl CloudFogConstSource for CustomCloudFog {
            $(
                #[inline(always)]
                fn $f(self) -> f64 { self.0.c.$f }
            )+
            $(
                #[inline(always)]
                fn $d(self) -> f64 { self.0.$d }
            )+
        }
    };
}

define_cloud_fog_const_source!(
    fields: [
        retahb,
        retamb,
        repsec,
        repclc,
        rdecorr_cf_km,
        decolat1_intercept_km,
        decolat1_slope_km_deg,
        rcadecor_km,
        rcbdecor_km,
        rbase0_m,
        cbase_cc_min,
        cbase_cwc_min,
        ceiling_cc_min,
        twetb_p_min_pa,
        precip_min_flux,
        precip_warm_rain_frac_min,
        precip_warm_sleet_frac_min,
        precip_toprfz_drizzle_frac_max,
        precip_toprfz_pellet_frac_min,
        precip_cold_rain_frac_thresh,
        ztw1,
        ztw2,
        ztw3,
        ztw4,
        ztw5,
        obsfit_nd_liq_cm3,
        obsfit_gultepe_exp,
        obsfit_ice_coeff,
        obsfit_snow_coeff,
        obsfit_snow_exp,
        obsfit_rain_coeff,
        obsfit_rain_exp,
        dense_fog_vis_m,
        fog_vis_m,
        mist_vis_m,
        fog_ql_min_kg_kg,
        fog_cc_min,
        fog_top_max_z_m,
        fog_rh_min,
        fog_t_td_max_k,
        fog_sst_inversion_k,
        lifted_stratus_max_base_m,
    ],
    derived: [
        zlogneta,
        zrayext,
        obsfit_liq_prefactor,
        ifsrad_k_liq,
        ifsrad_k_ice,
        ifsrad_k_rain,
        ifsrad_k_snow,
    ]
);

/// Return `true` when kernels can take the compile-time [`DefaultCloudFog`] fast path.
#[inline]
pub fn use_default_cloud_fog(constants: Option<&CloudFogConstants>) -> bool {
    match constants {
        Some(c) => c.is_default(),
        None => true,
    }
}

/// Resolve optional [`CloudFogConstants`] into a validated [`CustomCloudFog`].
#[inline]
pub fn resolve_custom_cloud_fog(constants: Option<&CloudFogConstants>) -> Result<CustomCloudFog> {
    let c = constants.copied().unwrap_or_default();
    Ok(CustomCloudFog(ResolvedCloudFogConstants::new(c)?))
}

// ---------------------------------------------------------------------------
// Internal validation and dispatch helpers
// ---------------------------------------------------------------------------

#[inline]
fn verify_len<T>(name: &str, s: &[T], expected: usize) -> Result<()> {
    if s.len() != expected {
        return Err(FullposError::dim_mismatch(
            format!("{name} length {expected}"),
            format!("{name} length {}", s.len()),
        ));
    }
    Ok(())
}

#[inline]
fn verify_all_len<T>(items: &[(&str, &[T])], expected: usize) -> Result<()> {
    for &(name, s) in items {
        verify_len(name, s, expected)?;
    }
    Ok(())
}

#[inline]
fn verify_opt_len<T>(items: &[(&str, Option<&[T]>)], expected: usize) -> Result<()> {
    for &(name, opt) in items {
        if let Some(s) = opt {
            verify_len(name, s, expected)?;
        }
    }
    Ok(())
}

#[inline(always)]
fn pow_pos_fast(x: f64, exp: f64) -> f64 {
    if x > 0.0 {
        fast_exp_f64(exp * fast_ln_f64(x))
    } else if x.is_nan() || exp.is_nan() {
        f64::NAN
    } else {
        0.0
    }
}

#[derive(Debug, Clone)]
struct CloudFogConstState {
    is_default: bool,
    custom_tc: CustomThermo,
    custom_cf: CustomCloudFog,
}

impl CloudFogConstState {
    fn new(
        constants: Option<&ThermodynamicConstants>,
        cf_constants: Option<&CloudFogConstants>,
    ) -> Result<Self> {
        let is_default = use_default_thermo(constants) && use_default_cloud_fog(cf_constants);
        let custom_tc = resolve_custom_thermo(constants)?;
        let custom_cf = resolve_custom_cloud_fog(cf_constants)?;
        Ok(Self {
            is_default,
            custom_tc,
            custom_cf,
        })
    }
}

macro_rules! dispatch_cf {
    ($constants:expr, $cf_constants:expr, |$tc:ident, $cf:ident| $body:expr) => {{
        if use_default_thermo($constants) && use_default_cloud_fog($cf_constants) {
            let $tc = DefaultThermo;
            let $cf = DefaultCloudFog;
            $body
        } else {
            let $tc = resolve_custom_thermo($constants)?;
            let $cf = resolve_custom_cloud_fog($cf_constants)?;
            $body
        }
    }};
}

macro_rules! dispatch_acc {
    ($acc:expr, $method:ident($($arg:expr),*)) => {{
        if $acc.consts.is_default {
            $acc.$method($($arg,)* DefaultThermo, DefaultCloudFog);
        } else {
            let tc = $acc.consts.custom_tc;
            let cf = $acc.consts.custom_cf;
            $acc.$method($($arg,)* tc, cf);
        }
    }};
}

#[inline]
fn opt_to_f64_vec<T: FullposFloat>(s: Option<&[T]>) -> Option<Vec<f64>> {
    s.map(|v| v.iter().map(|x| x.to_f64()).collect())
}

#[derive(Debug, Clone)]
struct StreamStateTracker {
    direction: StreamDirection,
    nlev: usize,
    ncol: usize,
    next_k: usize,
    done: Vec<u8>,
    done_count: usize,
    consumed: bool,
}

impl StreamStateTracker {
    fn new(caller: &str, direction: StreamDirection, nlev: usize, ncol: usize) -> Result<Self> {
        if nlev == 0 {
            return Err(FullposError::InvalidArgument(format!(
                "{caller} requires nlev >= 1, got 0"
            )));
        }
        let next_k = match direction {
            StreamDirection::TopDown => 0,
            StreamDirection::BottomUp => nlev,
        };
        Ok(Self {
            direction,
            nlev,
            ncol,
            next_k,
            done: vec![0_u8; ncol],
            done_count: 0,
            consumed: false,
        })
    }

    fn reset(&mut self) {
        self.next_k = match self.direction {
            StreamDirection::TopDown => 0,
            StreamDirection::BottomUp => self.nlev,
        };
        reset_vec_with(&mut self.done, self.ncol, 0);
        self.done_count = 0;
        self.consumed = false;
    }

    fn all_done(&self) -> bool {
        self.ncol == 0 || self.done_count >= self.ncol
    }

    fn validate_chunk<T>(
        &self,
        caller: &str,
        k_start: usize,
        k_stop: usize,
        slices: &[(&str, &[T])],
        opt_slices: &[(&str, Option<&[T]>)],
    ) -> Result<usize> {
        ensure_not_consumed(self.consumed)?;
        if k_start >= k_stop || k_stop > self.nlev {
            return Err(FullposError::InvalidArgument(format!(
                "{caller}: invalid chunk range [{k_start}, {k_stop}) for nlev={}",
                self.nlev
            )));
        }
        match self.direction {
            StreamDirection::TopDown if k_start != self.next_k => {
                return Err(FullposError::InvalidArgument(format!(
                    "{caller}: top-down streaming requires k_start={}, got {k_start}",
                    self.next_k
                )));
            }
            StreamDirection::BottomUp if k_stop != self.next_k => {
                return Err(FullposError::InvalidArgument(format!(
                    "{caller}: bottom-up streaming requires k_stop={}, got {k_stop}",
                    self.next_k
                )));
            }
            _ => {}
        }
        let chunk_levels = k_stop - k_start;
        let expected_len = chunk_levels.checked_mul(self.ncol).ok_or_else(|| {
            FullposError::InvalidArgument(format!("{caller}: chunk size overflow"))
        })?;
        verify_all_len(slices, expected_len)?;
        verify_opt_len(opt_slices, expected_len)?;
        Ok(chunk_levels)
    }

    fn advance(&mut self, k_start: usize, k_stop: usize) {
        self.next_k = match self.direction {
            StreamDirection::TopDown => k_stop,
            StreamDirection::BottomUp => k_start,
        };
    }

    fn estimate_bytes(
        &self,
        chunk_levels: usize,
        extra_state_bytes: u64,
        n_input_arrays: u64,
        item_bytes: u64,
    ) -> Result<StreamingMemoryEstimate> {
        let state_bytes = extra_state_bytes.saturating_add(self.done.len() as u64);
        let per_level_input_bytes = (self.ncol as u64)
            .saturating_mul(n_input_arrays)
            .saturating_mul(item_bytes);
        let tile_scratch_bytes =
            (rayon::current_num_threads().max(1) as u64) * (STREAM_TILE_COLS as u64) * 32;
        StreamingMemoryEstimate::new(
            self.ncol,
            self.nlev,
            chunk_levels,
            state_bytes,
            per_level_input_bytes,
            tile_scratch_bytes,
        )
    }
}

// ---------------------------------------------------------------------------
// 1. Cloud Cover Diagnostics (`cldpp.F90`, `cloud_overlap_decorr_len.F90`)
// ---------------------------------------------------------------------------

/// Batch output for CY49R1 `CLDPP` total, high, mid, and low cloud cover.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct CloudCoverBatch<T> {
    /// Total cloud cover `PCT` [0..1].
    pub tcc: Vec<T>,
    /// High cloud cover `PCH` [0..1] (`eta < retahb`).
    pub hcc: Vec<T>,
    /// Mid-level cloud cover `PCM` [0..1] (`retahb <= eta <= retamb`).
    pub mcc: Vec<T>,
    /// Low cloud cover `PCL` [0..1] (`eta > retamb`).
    pub lcc: Vec<T>,
}

#[derive(Debug, Clone, Copy, Default)]
struct CloudCoverColState {
    p_sfc: f64,
    decorr_cf_km: f64,
    one_minus_t: f64,
    one_minus_h: f64,
    one_minus_m: f64,
    one_minus_l: f64,
    max_t: f64,
    max_h: f64,
    max_m: f64,
    max_l: f64,
    prev_cc: f64,
    prev_p_mid: f64,
    prev_t: f64,
    has_mid_started: u8,
    has_low_started: u8,
}

impl CloudCoverColState {
    #[inline]
    fn init(p_sfc: f64, decorr_cf_km: f64) -> Self {
        Self {
            p_sfc,
            decorr_cf_km,
            one_minus_t: 1.0,
            one_minus_h: 1.0,
            one_minus_m: 1.0,
            one_minus_l: 1.0,
            ..Default::default()
        }
    }

    #[cold]
    #[inline(never)]
    fn poison(&mut self) {
        self.one_minus_t = f64::NAN;
        self.one_minus_h = f64::NAN;
        self.one_minus_m = f64::NAN;
        self.one_minus_l = f64::NAN;
        self.max_t = f64::NAN;
        self.max_h = f64::NAN;
        self.max_m = f64::NAN;
        self.max_l = f64::NAN;
        self.prev_cc = f64::NAN;
        self.prev_p_mid = f64::NAN;
        self.prev_t = f64::NAN;
    }
}

#[inline(always)]
fn eval_decorr_len_km<CF: CloudFogConstSource>(lat_rad: f64, mode: DecorrLatMode, cf: CF) -> f64 {
    match mode {
        DecorrLatMode::Constant => cf.rdecorr_cf_km(),
        DecorrLatMode::LinearLat => {
            let abs_lat_deg = (lat_rad * (180.0 / PI)).abs();
            clamp_min_nan(
                cf.decolat1_intercept_km() - cf.decolat1_slope_km_deg() * abs_lat_deg,
                1.0e-6,
            )
        }
        DecorrLatMode::CosineSqLat => {
            let c = lat_rad.cos();
            cf.rcadecor_km() + cf.rcbdecor_km() * c * c
        }
    }
}

#[inline(always)]
fn apply_band_mul(
    t: &mut f64,
    h: &mut f64,
    m: &mut f64,
    l: &mut f64,
    k_glob: usize,
    zzeta: f64,
    retahb: f64,
    retamb: f64,
    factor: f64,
) {
    *t *= factor;
    if k_glob == 0 || zzeta < retahb {
        *h *= factor;
    } else if zzeta <= retamb {
        *m *= factor;
    } else {
        *l *= factor;
    }
}
#[cold]
fn top_down_inversion_err(caller: &str, detail: core::fmt::Arguments<'_>) -> FullposError {
    FullposError::InvalidArgument(format!("{caller}: {detail}"))
}

#[inline]
fn update_last_finite<T: FullposFloat>(
    slice: &[T],
    chunk_levels: usize,
    ncol: usize,
    reverse: bool,
    positive_only: bool,
    last: &mut [f64],
) {
    if chunk_levels == 0 || ncol == 0 {
        return;
    }
    let exit_lk = if reverse { 0 } else { chunk_levels - 1 };
    let exit_row = &slice[exit_lk * ncol..exit_lk * ncol + ncol];
    for (j, last_j) in last.iter_mut().enumerate().take(ncol) {
        let v = exit_row[j].to_f64();
        if v.is_finite() && (!positive_only || v > 0.0) {
            *last_j = v;
            continue;
        }
        for step in 1..chunk_levels {
            let lk = if reverse {
                step
            } else {
                chunk_levels - 1 - step
            };
            let cand = slice[lk * ncol + j].to_f64();
            if cand.is_finite() && (!positive_only || cand > 0.0) {
                *last_j = cand;
                break;
            }
        }
    }
}

#[inline]
fn validate_non_negative_dp<T: FullposFloat>(
    caller: &str,
    dp: &[T],
    k_start: usize,
    chunk_levels: usize,
    ncol: usize,
    par: bool,
) -> Result<()> {
    if chunk_levels == 0 || ncol == 0 {
        return Ok(());
    }
    let check_tile = |tile_idx: usize| -> Result<()> {
        let start = tile_idx * STREAM_TILE_COLS;
        let w = (ncol - start).min(STREAM_TILE_COLS);
        for lk in 0..chunk_levels {
            let row = lk * ncol + start;
            let dp_row = &dp[row..row + w];
            for (lj, v) in dp_row.iter().enumerate() {
                let d = v.to_f64();
                if d.is_finite() && d < 0.0 {
                    return Err(FullposError::InvalidArgument(format!(
                        "{caller}: layer pressure thickness dp must be non-negative, got {d} at level {}, col {}",
                        k_start + lk,
                        start + lj
                    )));
                }
            }
        }
        Ok(())
    };
    let n_tiles = ncol.div_ceil(STREAM_TILE_COLS);
    if par {
        (0..n_tiles).into_par_iter().try_for_each(check_tile)
    } else {
        (0..n_tiles).try_for_each(check_tile)
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn validate_top_down_p_geom<T: FullposFloat>(
    caller: &str,
    p: &[T],
    geom: &[T],
    chunk_levels: usize,
    ncol: usize,
    last_p: &[f64],
    last_geom: &[f64],
    par: bool,
) -> Result<()> {
    let check_tile = |tile_idx: usize| -> Result<()> {
        let start = tile_idx * STREAM_TILE_COLS;
        let w = (ncol - start).min(STREAM_TILE_COLS);
        let mut prev_p = [f64::NAN; STREAM_TILE_COLS];
        let mut prev_g = [f64::NAN; STREAM_TILE_COLS];
        prev_p[..w].copy_from_slice(&last_p[start..start + w]);
        prev_g[..w].copy_from_slice(&last_geom[start..start + w]);

        for lk in (0..chunk_levels).rev() {
            let row = lk * ncol + start;
            let p_row = &p[row..row + w];
            let g_row = &geom[row..row + w];
            for lj in 0..w {
                let pk = p_row[lj].to_f64();
                if pk.is_finite() && pk > 0.0 {
                    let prev = prev_p[lj];
                    if prev.is_finite() && pk > prev {
                        let col = start + lj;
                        return Err(top_down_inversion_err(
                            caller,
                            format_args!(
                                "vertical pressure must be top-down (increasing with k), got bottom-up inversion at col {col} ({pk} > {prev})"
                            ),
                        ));
                    }
                    prev_p[lj] = pk;
                }
                let gk = g_row[lj].to_f64();
                if gk.is_finite() {
                    let prev = prev_g[lj];
                    if prev.is_finite() && gk < prev {
                        let col = start + lj;
                        return Err(top_down_inversion_err(
                            caller,
                            format_args!(
                                "vertical geopotential must be top-down (decreasing with k), got bottom-up inversion at col {col} ({gk} < {prev})"
                            ),
                        ));
                    }
                    prev_g[lj] = gk;
                }
            }
        }
        Ok(())
    };

    let n_tiles = ncol.div_ceil(STREAM_TILE_COLS);
    if par {
        (0..n_tiles).into_par_iter().try_for_each(check_tile)
    } else {
        (0..n_tiles).try_for_each(check_tile)
    }
}

#[inline]
fn update_top_down_p_geom<T: FullposFloat>(
    p: &[T],
    geom: &[T],
    chunk_levels: usize,
    ncol: usize,
    last_p: &mut [f64],
    last_geom: &mut [f64],
) {
    update_last_finite(p, chunk_levels, ncol, true, true, last_p);
    update_last_finite(geom, chunk_levels, ncol, true, false, last_geom);
}

#[cold]
#[inline(never)]
fn poison_invalid_cloud_cover_tile<T: FullposFloat>(
    col_tile: &mut [CloudCoverColState],
    p_half_top: &[T],
    p_mid: Option<&[T]>,
    start: usize,
    chunk_levels: usize,
    ncol: usize,
    check_p_mid: bool,
) {
    let check_col = |lj: usize, c: &CloudCoverColState| -> bool {
        if !(c.p_sfc > 0.0 && c.p_sfc < f64::INFINITY) {
            return true;
        }
        for lk in 0..chunk_levels {
            let ph = p_half_top[lk * ncol + start + lj].to_f64();
            if !(ph >= 0.0 && ph < f64::INFINITY) {
                return true;
            }
        }
        if check_p_mid {
            if let Some(pm_slice) = p_mid {
                for lk in 0..chunk_levels {
                    let pm = pm_slice[lk * ncol + start + lj].to_f64();
                    if !(pm > 0.0 && pm < f64::INFINITY) {
                        return true;
                    }
                }
            }
        }
        false
    };
    for (lj, c) in col_tile.iter_mut().enumerate() {
        if check_col(lj, c) {
            c.poison();
        }
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn validate_top_down_cloud_cover_pressure<T: FullposFloat>(
    p_half_top: &[T],
    p_mid: Option<&[T]>,
    p_sfc: &[f64],
    k_stop: usize,
    nlev: usize,
    chunk_levels: usize,
    ncol: usize,
    last_ph: &[f64],
    last_pm: &[f64],
    par: bool,
) -> Result<bool> {
    use core::sync::atomic::{AtomicBool, Ordering};

    let has_invalid = AtomicBool::new(false);
    let check_tile = |tile_idx: usize| -> Result<()> {
        let start = tile_idx * STREAM_TILE_COLS;
        let w = (ncol - start).min(STREAM_TILE_COLS);
        let mut prev_ph = [f64::MIN; STREAM_TILE_COLS];
        for (dst, &src) in prev_ph[..w].iter_mut().zip(&last_ph[start..start + w]) {
            if src.is_finite() {
                *dst = src;
            }
        }
        let mut tile_invalid = false;

        match p_mid {
            Some(pm_slice) => {
                let mut prev_pm = [f64::MIN; STREAM_TILE_COLS];
                for (dst, &src) in prev_pm[..w].iter_mut().zip(&last_pm[start..start + w]) {
                    if src.is_finite() {
                        *dst = src;
                    }
                }
                for lk in 0..chunk_levels {
                    let row = lk * ncol + start;
                    let ph_row = &p_half_top[row..row + w];
                    let pm_row = &pm_slice[row..row + w];
                    for lj in 0..w {
                        let ph = ph_row[lj].to_f64();
                        if ph >= prev_ph[lj] && ph >= 0.0 && ph < f64::INFINITY {
                            prev_ph[lj] = ph;
                        } else {
                            tile_invalid = true;
                            if ph.is_finite() {
                                if ph < prev_ph[lj] {
                                    return Err(top_down_inversion_err(
                                        "StreamingCloudCoverAccumulator",
                                        format_args!(
                                            "vertical pressure must be top-down, got bottom-up inversion in p_half_top at col {} ({ph} < {})",
                                            start + lj,
                                            prev_ph[lj]
                                        ),
                                    ));
                                }
                                prev_ph[lj] = ph;
                            }
                        }
                        let pm = pm_row[lj].to_f64();
                        if pm >= prev_pm[lj] && pm > 0.0 && pm < f64::INFINITY {
                            prev_pm[lj] = pm;
                        } else {
                            tile_invalid = true;
                            if pm.is_finite() {
                                if pm < prev_pm[lj] {
                                    return Err(top_down_inversion_err(
                                        "StreamingCloudCoverAccumulator",
                                        format_args!(
                                            "vertical pressure must be top-down, got bottom-up inversion in p_mid at col {} ({pm} < {})",
                                            start + lj,
                                            prev_pm[lj]
                                        ),
                                    ));
                                }
                                prev_pm[lj] = pm;
                            }
                        }
                    }
                }
            }
            None => {
                for lk in 0..chunk_levels {
                    let row = lk * ncol + start;
                    let ph_row = &p_half_top[row..row + w];
                    for lj in 0..w {
                        let ph = ph_row[lj].to_f64();
                        if ph >= prev_ph[lj] && ph >= 0.0 && ph < f64::INFINITY {
                            prev_ph[lj] = ph;
                        } else {
                            tile_invalid = true;
                            if ph.is_finite() {
                                if ph < prev_ph[lj] {
                                    return Err(top_down_inversion_err(
                                        "StreamingCloudCoverAccumulator",
                                        format_args!(
                                            "vertical pressure must be top-down, got bottom-up inversion in p_half_top at col {} ({ph} < {})",
                                            start + lj,
                                            prev_ph[lj]
                                        ),
                                    ));
                                }
                                prev_ph[lj] = ph;
                            }
                        }
                    }
                }
            }
        }

        if k_stop == nlev {
            let ps_tile = &p_sfc[start..start + w];
            for lj in 0..w {
                let ps = ps_tile[lj];
                let lph = prev_ph[lj];
                if ps > 0.0 && ps < f64::INFINITY && ps < lph {
                    let col = start + lj;
                    return Err(top_down_inversion_err(
                        "StreamingCloudCoverAccumulator",
                        format_args!(
                            "vertical pressure must be top-down, got p_sfc ({ps}) < p_half_top ({lph}) at col {col}"
                        ),
                    ));
                }
            }
        }
        if tile_invalid {
            has_invalid.store(true, Ordering::Relaxed);
        }
        Ok(())
    };

    let n_tiles = ncol.div_ceil(STREAM_TILE_COLS);
    if par {
        (0..n_tiles).into_par_iter().try_for_each(check_tile)?;
    } else {
        (0..n_tiles).try_for_each(check_tile)?;
    }
    Ok(has_invalid.load(Ordering::Relaxed))
}

#[inline(always)]
fn update_exp_ran_band(one_minus: &mut f64, started: bool, prev_cc: f64, curr_cc: f64, alpha: f64) {
    if one_minus.is_nan() || curr_cc.is_nan() || prev_cc.is_nan() || alpha.is_nan() {
        *one_minus = f64::NAN;
    } else if !started {
        *one_minus = 1.0 - curr_cc;
    } else if prev_cc >= MAX_CLOUD_FRAC {
        *one_minus = 0.0;
    } else {
        let pair_cc = alpha * max_nan(prev_cc, curr_cc)
            + (1.0 - alpha) * (prev_cc + curr_cc - prev_cc * curr_cc);
        *one_minus *= (1.0 - pair_cc) / (1.0 - prev_cc);
    }
}

/// Top-down `O(ncol)` streaming accumulator for CY49R1 `CLDPP` total/high/mid/low cloud cover.
#[derive(Debug, Clone)]
pub struct StreamingCloudCoverAccumulator<T: FullposFloat> {
    tracker: StreamStateTracker,
    consts: CloudFogConstState,
    scheme: CloudOverlapScheme,
    decorr_lat_mode: DecorrLatMode,
    p_sfc: Vec<f64>,
    has_invalid_p_sfc: bool,
    lat_rad: Option<Vec<f64>>,
    last_ph: Vec<f64>,
    last_pm: Vec<f64>,
    cols: Vec<CloudCoverColState>,
    _marker: core::marker::PhantomData<T>,
}

#[allow(clippy::too_many_arguments)]
fn feed_cloud_cover_scheme<
    const SCHEME: u8,
    T: FullposFloat,
    C: ThermoConstSource,
    F: CloudFogConstSource,
>(
    cols: &mut [CloudCoverColState],
    p_half_top: &[T],
    cc: &[T],
    p_mid: Option<&[T]>,
    t: Option<&[T]>,
    k_start: usize,
    chunk_levels: usize,
    ncol: usize,
    any_invalid: bool,
    tc: C,
    cf: F,
) {
    let retahb = cf.retahb();
    let retamb = cf.retamb();
    let repclc = cf.repclc();
    let one_minus_repsec = 1.0 - cf.repsec();
    let zrog_km = (tc.rd() / tc.g()) * 1.0e-3;
    let (par, tile_cols) = adaptive_tile_plan(ncol, ncol.saturating_mul(chunk_levels));

    let run_tile = |(tile_idx, col_tile): (usize, &mut [CloudCoverColState])| {
        let start = tile_idx * tile_cols;
        for lk in 0..chunk_levels {
            let k_glob = k_start + lk;
            let row_off = lk * ncol + start;
            for (lj, c) in col_tile.iter_mut().enumerate() {
                let idx = row_off + lj;
                let cc_raw = cc[idx].to_f64();
                let ph_top = p_half_top[idx].to_f64();

                if SCHEME == 0 {
                    if k_glob == 0 {
                        let c0 = clamp_nan(cc_raw, repclc, 1.0 - repclc);
                        c.one_minus_t = 1.0 - c0;
                        c.one_minus_h = 1.0 - c0;
                        c.one_minus_m = 1.0;
                        c.one_minus_l = 1.0;
                    } else if cc_raw.is_nan() || c.prev_cc.is_nan() || c.prev_cc < one_minus_repsec
                    {
                        let factor = (1.0 - max_nan(cc_raw, c.prev_cc))
                            / (1.0 - clamp_max_nan(c.prev_cc, one_minus_repsec));
                        apply_band_mul(
                            &mut c.one_minus_t,
                            &mut c.one_minus_h,
                            &mut c.one_minus_m,
                            &mut c.one_minus_l,
                            k_glob,
                            ph_top / c.p_sfc,
                            retahb,
                            retamb,
                            factor,
                        );
                    }
                    c.prev_cc = cc_raw;
                } else if SCHEME == 1 {
                    let cc_c = clamp_nan(cc_raw, 0.0, 1.0);
                    c.max_t = max_nan(c.max_t, cc_c);
                    if k_glob == 0 {
                        c.max_h = max_nan(c.max_h, cc_c);
                    } else {
                        let zzeta = ph_top / c.p_sfc;
                        let dst = if zzeta < retahb {
                            &mut c.max_h
                        } else if zzeta <= retamb {
                            &mut c.max_m
                        } else {
                            &mut c.max_l
                        };
                        *dst = max_nan(*dst, cc_c);
                    }
                } else if SCHEME == 2 {
                    apply_band_mul(
                        &mut c.one_minus_t,
                        &mut c.one_minus_h,
                        &mut c.one_minus_m,
                        &mut c.one_minus_l,
                        k_glob,
                        ph_top / c.p_sfc,
                        retahb,
                        retamb,
                        1.0 - clamp_nan(cc_raw, 0.0, 1.0),
                    );
                } else {
                    let cc_clamped = clamp_nan(cc_raw, 0.0, 1.0);
                    let pm_k = p_mid.map_or(ph_top, |s| s[idx].to_f64());
                    let t_k = t.map_or(tc.t_ref(), |s| s[idx].to_f64());
                    if k_glob == 0 {
                        c.one_minus_t = 1.0 - cc_clamped;
                        c.one_minus_h = 1.0 - cc_clamped;
                        c.one_minus_m = 1.0;
                        c.one_minus_l = 1.0;
                    } else {
                        let dz_km = zrog_km
                            * 0.5
                            * (c.prev_t + t_k)
                            * fast_ln_f64(clamp_min_nan(pm_k / c.prev_p_mid, 1.0e-12));
                        let alpha = fast_exp_f64(-clamp_min_nan(dz_km, 0.0) / c.decorr_cf_km);
                        let prev_c = c.prev_cc;
                        update_exp_ran_band(&mut c.one_minus_t, true, prev_c, cc_clamped, alpha);
                        let zzeta = ph_top / c.p_sfc;
                        if zzeta < retahb {
                            update_exp_ran_band(
                                &mut c.one_minus_h,
                                true,
                                prev_c,
                                cc_clamped,
                                alpha,
                            );
                        } else if zzeta < retamb && c.has_low_started == 0 {
                            update_exp_ran_band(
                                &mut c.one_minus_m,
                                c.has_mid_started != 0,
                                prev_c,
                                cc_clamped,
                                alpha,
                            );
                            c.has_mid_started = 1;
                        } else {
                            update_exp_ran_band(
                                &mut c.one_minus_l,
                                c.has_low_started != 0,
                                prev_c,
                                cc_clamped,
                                alpha,
                            );
                            c.has_low_started = 1;
                        }
                    }
                    c.prev_cc = cc_clamped;
                    c.prev_p_mid = pm_k;
                    c.prev_t = t_k;
                }
            }
        }
        if any_invalid {
            poison_invalid_cloud_cover_tile(
                col_tile,
                p_half_top,
                p_mid,
                start,
                chunk_levels,
                ncol,
                SCHEME == 3,
            );
        }
    };
    if par {
        cols.par_chunks_mut(tile_cols)
            .enumerate()
            .for_each(run_tile);
    } else {
        cols.chunks_mut(tile_cols).enumerate().for_each(run_tile);
    }
}

impl<T: FullposFloat> StreamingCloudCoverAccumulator<T> {
    /// Create a new [`StreamDirection::TopDown`] cloud-cover streaming accumulator.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        nlev: usize,
        ncol: usize,
        p_sfc: &[T],
        scheme: CloudOverlapScheme,
        decorr_lat_mode: DecorrLatMode,
        lat_rad: Option<&[T]>,
        constants: Option<&ThermodynamicConstants>,
        cloud_fog_constants: Option<&CloudFogConstants>,
    ) -> Result<Self> {
        let tracker = StreamStateTracker::new(
            "StreamingCloudCoverAccumulator",
            StreamDirection::TopDown,
            nlev,
            ncol,
        )?;
        verify_len("p_sfc", p_sfc, ncol)?;
        verify_opt_len(&[("lat_rad", lat_rad)], ncol)?;
        if scheme == CloudOverlapScheme::GeneralizedExponential
            && decorr_lat_mode != DecorrLatMode::Constant
            && lat_rad.is_none()
        {
            return Err(FullposError::InvalidArgument(
                "StreamingCloudCoverAccumulator requires lat_rad when GeneralizedExponential uses DecorrLatMode::LinearLat or CosineSqLat".to_string(),
            ));
        }
        let consts = CloudFogConstState::new(constants, cloud_fog_constants)?;
        let p_sfc_f64: Vec<f64> = p_sfc.iter().map(|v| v.to_f64()).collect();
        let has_invalid_p_sfc = p_sfc_f64.iter().any(|&v| !(v > 0.0 && v < f64::INFINITY));
        let lat_f64 = opt_to_f64_vec(lat_rad);
        let cols = (0..ncol)
            .map(|j| {
                let lat = lat_f64.as_ref().map_or(0.0, |v| v[j]);
                let dlen = if consts.is_default {
                    eval_decorr_len_km(lat, decorr_lat_mode, DefaultCloudFog)
                } else {
                    eval_decorr_len_km(lat, decorr_lat_mode, consts.custom_cf)
                };
                CloudCoverColState::init(p_sfc_f64[j], dlen)
            })
            .collect();
        Ok(Self {
            tracker,
            consts,
            scheme,
            decorr_lat_mode,
            p_sfc: p_sfc_f64,
            has_invalid_p_sfc,
            lat_rad: lat_f64,
            last_ph: vec![f64::NAN; ncol],
            last_pm: vec![f64::NAN; ncol],
            cols,
            _marker: core::marker::PhantomData,
        })
    }

    /// Return the vertical ingestion direction (`StreamDirection::TopDown`).
    #[inline]
    pub const fn direction(&self) -> StreamDirection {
        StreamDirection::TopDown
    }

    /// Ingest a vertical chunk `[k_start, k_stop)` in top-down order.
    ///
    /// `p_half_top` provides the upper half-level pressure `p_half[k]` for each layer in the chunk.
    /// `p_mid` and `t` are required when `scheme == CloudOverlapScheme::GeneralizedExponential` and `nlev > 1`.
    pub fn feed_chunk(
        &mut self,
        p_half_top: &[T],
        cc: &[T],
        p_mid: Option<&[T]>,
        t: Option<&[T]>,
        k_start: usize,
        k_stop: usize,
    ) -> Result<bool> {
        if self.scheme == CloudOverlapScheme::GeneralizedExponential
            && self.tracker.nlev > 1
            && (p_mid.is_none() || t.is_none())
        {
            return Err(FullposError::InvalidArgument(
                "StreamingCloudCoverAccumulator requires p_mid and t for GeneralizedExponential overlap when nlev > 1".to_string(),
            ));
        }
        let chunk_levels = self.tracker.validate_chunk(
            "StreamingCloudCoverAccumulator::feed_chunk",
            k_start,
            k_stop,
            &[("p_half_top", p_half_top), ("cc", cc)],
            &[("p_mid", p_mid), ("t", t)],
        )?;
        let ncol = self.tracker.ncol;
        let par = adaptive_tile_plan(ncol, ncol.saturating_mul(chunk_levels)).0;
        let chunk_invalid = validate_top_down_cloud_cover_pressure(
            p_half_top,
            p_mid,
            &self.p_sfc,
            k_stop,
            self.tracker.nlev,
            chunk_levels,
            ncol,
            &self.last_ph,
            &self.last_pm,
            par,
        )?;
        let any_invalid = self.has_invalid_p_sfc || chunk_invalid;
        self.tracker.advance(k_start, k_stop);
        update_last_finite(
            p_half_top,
            chunk_levels,
            ncol,
            false,
            false,
            &mut self.last_ph,
        );
        if let Some(pm_slice) = p_mid {
            update_last_finite(
                pm_slice,
                chunk_levels,
                ncol,
                false,
                false,
                &mut self.last_pm,
            );
        }
        dispatch_acc!(
            self,
            feed_chunk_typed(p_half_top, cc, p_mid, t, k_start, chunk_levels, any_invalid)
        );
        Ok(false)
    }

    #[allow(clippy::too_many_arguments)]
    fn feed_chunk_typed<C: ThermoConstSource, F: CloudFogConstSource>(
        &mut self,
        p_half_top: &[T],
        cc: &[T],
        p_mid: Option<&[T]>,
        t: Option<&[T]>,
        k_start: usize,
        chunk_levels: usize,
        any_invalid: bool,
        tc: C,
        cf: F,
    ) {
        let ncol = self.tracker.ncol;
        match self.scheme {
            CloudOverlapScheme::MaximumRandom => feed_cloud_cover_scheme::<0, T, C, F>(
                &mut self.cols,
                p_half_top,
                cc,
                p_mid,
                t,
                k_start,
                chunk_levels,
                ncol,
                any_invalid,
                tc,
                cf,
            ),
            CloudOverlapScheme::Maximum => feed_cloud_cover_scheme::<1, T, C, F>(
                &mut self.cols,
                p_half_top,
                cc,
                p_mid,
                t,
                k_start,
                chunk_levels,
                ncol,
                any_invalid,
                tc,
                cf,
            ),
            CloudOverlapScheme::Random => feed_cloud_cover_scheme::<2, T, C, F>(
                &mut self.cols,
                p_half_top,
                cc,
                p_mid,
                t,
                k_start,
                chunk_levels,
                ncol,
                any_invalid,
                tc,
                cf,
            ),
            CloudOverlapScheme::GeneralizedExponential => feed_cloud_cover_scheme::<3, T, C, F>(
                &mut self.cols,
                p_half_top,
                cc,
                p_mid,
                t,
                k_start,
                chunk_levels,
                ncol,
                any_invalid,
                tc,
                cf,
            ),
        }
    }
}

impl<T: FullposFloat> StreamingAccumulator for StreamingCloudCoverAccumulator<T> {
    type Output = CloudCoverBatch<T>;

    fn estimate_memory_bytes(&self, chunk_levels: usize) -> Result<StreamingMemoryEstimate> {
        let extra = (self.cols.len() as u64) * (core::mem::size_of::<CloudCoverColState>() as u64)
            + (self.p_sfc.len() as u64) * 8
            + self.lat_rad.as_ref().map_or(0, |v| v.len() as u64 * 8);
        let n_inputs = if self.scheme == CloudOverlapScheme::GeneralizedExponential {
            4
        } else {
            2
        };
        self.tracker.estimate_bytes(
            chunk_levels,
            extra,
            n_inputs,
            core::mem::size_of::<T>() as u64,
        )
    }

    fn reset(&mut self) {
        self.tracker.reset();
        reset_vec_with(&mut self.last_ph, self.tracker.ncol, f64::NAN);
        reset_vec_with(&mut self.last_pm, self.tracker.ncol, f64::NAN);
        for (j, col) in self.cols.iter_mut().enumerate() {
            let lat = self.lat_rad.as_ref().map_or(0.0, |v| v[j]);
            let dlen = if self.consts.is_default {
                eval_decorr_len_km(lat, self.decorr_lat_mode, DefaultCloudFog)
            } else {
                eval_decorr_len_km(lat, self.decorr_lat_mode, self.consts.custom_cf)
            };
            *col = CloudCoverColState::init(self.p_sfc[j], dlen);
        }
    }

    fn finalize(&self) -> Result<Self::Output> {
        ensure_not_consumed(self.tracker.consumed)?;
        let ncol = self.tracker.ncol;
        let mut tcc = Vec::with_capacity(ncol);
        let mut hcc = Vec::with_capacity(ncol);
        let mut mcc = Vec::with_capacity(ncol);
        let mut lcc = Vec::with_capacity(ncol);
        let is_max = self.scheme == CloudOverlapScheme::Maximum;
        for c in &self.cols {
            let (vt, vh, vm, vl) = if is_max {
                (c.max_t, c.max_h, c.max_m, c.max_l)
            } else {
                (
                    clamp_nan(1.0 - c.one_minus_t, 0.0, 1.0),
                    clamp_nan(1.0 - c.one_minus_h, 0.0, 1.0),
                    clamp_nan(1.0 - c.one_minus_m, 0.0, 1.0),
                    clamp_nan(1.0 - c.one_minus_l, 0.0, 1.0),
                )
            };
            tcc.push(T::from_f64(vt));
            hcc.push(T::from_f64(vh));
            mcc.push(T::from_f64(vm));
            lcc.push(T::from_f64(vl));
        }
        Ok(CloudCoverBatch { tcc, hcc, mcc, lcc })
    }

    fn finalize_with_consume(&mut self, consume: bool) -> Result<Self::Output> {
        let out = self.finalize()?;
        if consume {
            self.tracker.consumed = true;
        }
        Ok(out)
    }
}

/// Diagnose CY49R1 `CLDPP` total, high, mid, and low cloud cover over a 3D `(nlev, ncol)` column batch.
///
/// `p_half` must have shape `(nlev + 1, ncol)` (`PAPHM1` in `cldpp.F90`).
#[allow(clippy::too_many_arguments)]
pub fn diagnose_cloud_cover_batch_with_constants<T: FullposFloat>(
    p_half: &[T],
    cc: &[T],
    nlev: usize,
    ncol: usize,
    scheme: CloudOverlapScheme,
    decorr_lat_mode: DecorrLatMode,
    p_mid: Option<&[T]>,
    t: Option<&[T]>,
    lat_rad: Option<&[T]>,
    constants: Option<&ThermodynamicConstants>,
    cloud_fog_constants: Option<&CloudFogConstants>,
) -> Result<CloudCoverBatch<T>> {
    if nlev == 0 {
        return Err(FullposError::InvalidArgument(
            "diagnose_cloud_cover_batch requires nlev >= 1, got 0".to_string(),
        ));
    }
    let expected_half = (nlev + 1).checked_mul(ncol).ok_or_else(|| {
        FullposError::InvalidArgument("diagnose_cloud_cover_batch size overflow".to_string())
    })?;
    let expected_full = nlev * ncol;
    verify_len("p_half", p_half, expected_half)?;
    verify_len("cc", cc, expected_full)?;
    verify_opt_len(&[("p_mid", p_mid), ("t", t)], expected_full)?;

    let p_half_top = &p_half[..expected_full];
    let p_sfc = &p_half[expected_full..];
    let mut acc = StreamingCloudCoverAccumulator::new(
        nlev,
        ncol,
        p_sfc,
        scheme,
        decorr_lat_mode,
        lat_rad,
        constants,
        cloud_fog_constants,
    )?;
    acc.feed_chunk(p_half_top, cc, p_mid, t, 0, nlev)?;
    acc.finalize_with_consume(true)
}

// ---------------------------------------------------------------------------
// 2. Cloud Base, Levels, Wet-Bulb Heights & Precip Type (`diag_clouds.F90`)
// ---------------------------------------------------------------------------

/// Batch output for CY49R1 `DIAG_CLOUDS` cloud base, aviation ceiling, freezing levels,
/// and 0 C / 1 C wet-bulb heights.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct CloudBaseLevelsBatch<T> {
    /// Cloud base height `PCBASE` [m above ground] (`rbase0_m` when clear).
    pub cbase_m: Vec<T>,
    /// Aviation cloud base ceiling `PCBASEA` (5 octas) [m above ground] (`rbase0_m` when absent).
    pub ceiling_m: Vec<T>,
    /// 0 C dry-bulb temperature level `P0DEGL` [m above ground].
    pub zero_deg_level_m: Vec<T>,
    /// -10 C dry-bulb temperature level `PM10DEGL` [m above ground].
    pub minus10_deg_level_m: Vec<T>,
    /// 0 C wet-bulb temperature level `PZTWETB(:,1)` [m above ground].
    pub twetb_0c_level_m: Vec<T>,
    /// 1 C wet-bulb temperature level `PZTWETB(:,2)` [m above ground].
    pub twetb_1c_level_m: Vec<T>,
}

/// Evaluate `diag_clouds.F90:296-301` wet-bulb temperature in degrees Celsius using
/// `FOEDELTA`, `FOEELIQ`, `FOEEICE` (`saturation_vapor_pressure_scaled` / `fast_exp_f64`).
#[inline(always)]
fn eval_diag_clouds_twetb_c<C: ThermoConstSource, CF: CloudFogConstSource>(
    p: f64,
    t: f64,
    q: f64,
    tc: C,
    cf: CF,
) -> f64 {
    let t_ref = tc.t_ref();
    let r2es = tc.r2es();
    let ew = if t >= t_ref {
        saturation_vapor_pressure_tetens(
            t,
            t_ref,
            r2es,
            true,
            tc.r3les(),
            tc.r4les(),
            tc.r3ies(),
            tc.r4ies(),
            tc.rtice_offset(),
            tc.inv_rtice_span(),
        )
    } else {
        let r4ies = tc.r4ies();
        let t_safe = clamp_min_nan(t, r4ies + 1.0);
        r2es * fast_exp_f64(tc.r3ies() * (t_safe - t_ref) / (t_safe - r4ies))
    };
    let zqs0 = clamp_max_nan(ew / p, 0.5);
    let zqsice = zqs0 / (1.0 - tc.retv() * zqs0);
    let zsubsat = clamp_min_nan(zqsice - q, 0.0);
    t - zsubsat * (cf.ztw1() + cf.ztw2() * (p - cf.ztw3()) - cf.ztw4() * (t - cf.ztw5())) - t_ref
}

#[inline(always)]
fn interp_crossing_height(
    thresh: f64,
    val_below: f64,
    val_curr: f64,
    geom_below: f64,
    geom_curr: f64,
    inv_g: f64,
) -> f64 {
    let denom = clamp_max_nan(val_curr - val_below, -1.0e-8);
    let zdz = (thresh - val_below) * (geom_curr - geom_below) / denom;
    (geom_below + zdz) * inv_g
}

#[derive(Debug, Clone, Copy, Default)]
struct CloudBaseColState {
    z_bases: f64,
    z_ceiling: f64,
    zero_deg: f64,
    minus10_deg: f64,
    twetb_0c: f64,
    twetb_1c: f64,
    prev_t: f64,
    prev_geom: f64,
    prev_twetb: f64,
    found_bases: u8,
    found_ceiling: u8,
    ic0l: u8,
    icm10l: u8,
    ictw0l: u8,
}

impl CloudBaseColState {
    #[inline]
    fn init(rbase0_m: f64) -> Self {
        Self {
            z_bases: rbase0_m,
            z_ceiling: rbase0_m,
            ..Default::default()
        }
    }
}

/// Bottom-up `O(ncol)` streaming accumulator for CY49R1 `DIAG_CLOUDS` cloud base,
/// aviation ceiling, 0 C / -10 C levels, and 0 C / 1 C wet-bulb heights.
#[derive(Debug, Clone)]
pub struct StreamingCloudBaseAccumulator<T: FullposFloat> {
    tracker: StreamStateTracker,
    consts: CloudFogConstState,
    cbase_conv_m: Option<Vec<f64>>,
    last_p: Vec<f64>,
    last_geom: Vec<f64>,
    cols: Vec<CloudBaseColState>,
    _marker: core::marker::PhantomData<T>,
}

impl<T: FullposFloat> StreamingCloudBaseAccumulator<T> {
    /// Create a new [`StreamDirection::BottomUp`] cloud-base and levels accumulator.
    pub fn new(
        nlev: usize,
        ncol: usize,
        constants: Option<&ThermodynamicConstants>,
        cloud_fog_constants: Option<&CloudFogConstants>,
    ) -> Result<Self> {
        let tracker = StreamStateTracker::new(
            "StreamingCloudBaseAccumulator",
            StreamDirection::BottomUp,
            nlev,
            ncol,
        )?;
        let consts = CloudFogConstState::new(constants, cloud_fog_constants)?;
        let rbase0_m = consts.custom_cf.rbase0_m();
        Ok(Self {
            tracker,
            consts,
            cbase_conv_m: None,
            last_p: vec![f64::NAN; ncol],
            last_geom: vec![f64::NAN; ncol],
            cols: vec![CloudBaseColState::init(rbase0_m); ncol],
            _marker: core::marker::PhantomData,
        })
    }

    /// Return the vertical ingestion direction (`StreamDirection::BottomUp`).
    #[inline]
    pub const fn direction(&self) -> StreamDirection {
        StreamDirection::BottomUp
    }

    /// Supply optional convective cloud base height \[m\] (`PGEOH(KCBOT) / RG` when `LDCUM`).
    pub fn with_convective_base(mut self, cbase_conv_m: &[T]) -> Result<Self> {
        self.set_convective_base(cbase_conv_m)?;
        Ok(self)
    }

    /// Set or replace convective cloud base height \[m\].
    pub fn set_convective_base(&mut self, cbase_conv_m: &[T]) -> Result<()> {
        verify_len("cbase_conv_m", cbase_conv_m, self.tracker.ncol)?;
        self.cbase_conv_m = opt_to_f64_vec(Some(cbase_conv_m));
        Ok(())
    }

    /// Ingest a vertical chunk `[k_start, k_stop)` in bottom-up order.
    #[allow(clippy::too_many_arguments)]
    pub fn feed_chunk(
        &mut self,
        p: &[T],
        t: &[T],
        q: &[T],
        ql: &[T],
        qi: &[T],
        cc: &[T],
        geom: &[T],
        k_start: usize,
        k_stop: usize,
    ) -> Result<bool> {
        let chunk_levels = self.tracker.validate_chunk(
            "StreamingCloudBaseAccumulator::feed_chunk",
            k_start,
            k_stop,
            &[
                ("p", p),
                ("t", t),
                ("q", q),
                ("ql", ql),
                ("qi", qi),
                ("cc", cc),
                ("geom", geom),
            ],
            &[],
        )?;
        let ncol = self.tracker.ncol;
        let par = adaptive_tile_plan(ncol, ncol.saturating_mul(chunk_levels)).0;
        validate_top_down_p_geom(
            "StreamingCloudBaseAccumulator::feed_chunk",
            p,
            geom,
            chunk_levels,
            ncol,
            &self.last_p,
            &self.last_geom,
            par,
        )?;
        self.tracker.advance(k_start, k_stop);
        update_top_down_p_geom(
            p,
            geom,
            chunk_levels,
            self.tracker.ncol,
            &mut self.last_p,
            &mut self.last_geom,
        );
        if self.tracker.all_done() {
            return Ok(true);
        }
        dispatch_acc!(
            self,
            feed_chunk_typed(p, t, q, ql, qi, cc, geom, k_start, chunk_levels)
        );
        Ok(self.tracker.all_done())
    }

    #[allow(clippy::too_many_arguments)]
    fn feed_chunk_typed<C: ThermoConstSource, F: CloudFogConstSource>(
        &mut self,
        p: &[T],
        t: &[T],
        q: &[T],
        ql: &[T],
        qi: &[T],
        cc: &[T],
        geom: &[T],
        k_start: usize,
        chunk_levels: usize,
        tc: C,
        cf: F,
    ) {
        let ncol = self.tracker.ncol;
        let nlev = self.tracker.nlev;
        let inv_g = 1.0 / tc.g();
        let rtt = tc.t_ref();
        let ztm10 = rtt - 10.0;
        let cbase_cc_min = cf.cbase_cc_min();
        let cbase_cwc_min = cf.cbase_cwc_min();
        let ceiling_cc_min = cf.ceiling_cc_min();
        let twetb_p_min = cf.twetb_p_min_pa();
        let (par, tile_cols) = adaptive_tile_plan(ncol, ncol.saturating_mul(chunk_levels));

        let run_tile =
            |(tile_idx, (cols_tile, done_tile)): (usize, (&mut [CloudBaseColState], &mut [u8]))| {
                let start = tile_idx * tile_cols;
                for lk in (0..chunk_levels).rev() {
                    let k_glob = k_start + lk;
                    let row_off = lk * ncol + start;
                    for (lj, (c, done)) in
                        cols_tile.iter_mut().zip(done_tile.iter_mut()).enumerate()
                    {
                        if *done != 0 {
                            continue;
                        }
                        let idx = row_off + lj;
                        let pk = p[idx].to_f64();
                        let tk = t[idx].to_f64();
                        let qk = q[idx].to_f64();
                        let gk = geom[idx].to_f64();
                        let qlk = ql[idx].to_f64();
                        let qik = qi[idx].to_f64();
                        let cck = cc[idx].to_f64();

                        if !pk.is_finite()
                            || pk <= 0.0
                            || !tk.is_finite()
                            || !qk.is_finite()
                            || !gk.is_finite()
                            || !qlk.is_finite()
                            || !qik.is_finite()
                            || !cck.is_finite()
                        {
                            c.z_bases = f64::NAN;
                            c.z_ceiling = f64::NAN;
                            c.zero_deg = f64::NAN;
                            c.minus10_deg = f64::NAN;
                            c.twetb_0c = f64::NAN;
                            c.twetb_1c = f64::NAN;
                            *done = 1;
                            continue;
                        }

                        if k_glob < nlev - 1 && pk > twetb_p_min {
                            if c.found_bases == 0 {
                                let cwc = qlk + qik;
                                if cck > cbase_cc_min && cwc > cbase_cwc_min {
                                    c.z_bases = gk * inv_g;
                                    c.found_bases = 1;
                                }
                            }
                            if c.found_ceiling == 0 && cck > ceiling_cc_min {
                                c.z_ceiling = gk * inv_g;
                                c.found_ceiling = 1;
                            }
                            if c.ic0l < 2 && c.prev_t > rtt && tk <= rtt {
                                c.zero_deg = interp_crossing_height(
                                    rtt,
                                    c.prev_t,
                                    tk,
                                    c.prev_geom,
                                    gk,
                                    inv_g,
                                );
                                c.ic0l += 1;
                            }
                            if c.icm10l < 2 && c.prev_t > ztm10 && tk <= ztm10 {
                                c.minus10_deg = interp_crossing_height(
                                    ztm10,
                                    c.prev_t,
                                    tk,
                                    c.prev_geom,
                                    gk,
                                    inv_g,
                                );
                                c.icm10l += 1;
                            }
                        }
                        if pk > twetb_p_min && c.ictw0l < 2 {
                            let tw_k = eval_diag_clouds_twetb_c(pk, tk, qk, tc, cf);
                            if k_glob < nlev - 1 {
                                if c.prev_twetb > 0.0 && tw_k <= 0.0 {
                                    c.twetb_0c = interp_crossing_height(
                                        0.0,
                                        c.prev_twetb,
                                        tw_k,
                                        c.prev_geom,
                                        gk,
                                        inv_g,
                                    );
                                    c.ictw0l += 1;
                                }
                                if c.prev_twetb > 1.0 && tw_k <= 1.0 {
                                    c.twetb_1c = interp_crossing_height(
                                        1.0,
                                        c.prev_twetb,
                                        tw_k,
                                        c.prev_geom,
                                        gk,
                                        inv_g,
                                    );
                                }
                            }
                            c.prev_twetb = tw_k;
                        }

                        c.prev_t = tk;
                        c.prev_geom = gk;

                        if (c.found_bases != 0
                            && c.found_ceiling != 0
                            && c.ic0l >= 2
                            && c.icm10l >= 2
                            && c.ictw0l >= 2)
                            || (k_glob < nlev - 1 && pk <= twetb_p_min)
                        {
                            *done = 1;
                        }
                    }
                }
            };
        if par {
            self.cols
                .par_chunks_mut(tile_cols)
                .zip(self.tracker.done.par_chunks_mut(tile_cols))
                .enumerate()
                .for_each(run_tile);
        } else {
            self.cols
                .chunks_mut(tile_cols)
                .zip(self.tracker.done.chunks_mut(tile_cols))
                .enumerate()
                .for_each(run_tile);
        }
        self.tracker.done_count = self.tracker.done.iter().filter(|&&d| d != 0).count();
    }
}

impl<T: FullposFloat> StreamingAccumulator for StreamingCloudBaseAccumulator<T> {
    type Output = CloudBaseLevelsBatch<T>;

    fn estimate_memory_bytes(&self, chunk_levels: usize) -> Result<StreamingMemoryEstimate> {
        let extra = (self.cols.len() as u64) * (core::mem::size_of::<CloudBaseColState>() as u64)
            + self.cbase_conv_m.as_ref().map_or(0, |v| v.len() as u64 * 8);
        self.tracker
            .estimate_bytes(chunk_levels, extra, 7, core::mem::size_of::<T>() as u64)
    }

    fn reset(&mut self) {
        self.tracker.reset();
        reset_vec_with(&mut self.last_p, self.tracker.ncol, f64::NAN);
        reset_vec_with(&mut self.last_geom, self.tracker.ncol, f64::NAN);
        let rbase0_m = self.consts.custom_cf.rbase0_m();
        reset_vec_with(
            &mut self.cols,
            self.tracker.ncol,
            CloudBaseColState::init(rbase0_m),
        );
    }

    fn finalize(&self) -> Result<Self::Output> {
        ensure_not_consumed(self.tracker.consumed)?;
        let ncol = self.tracker.ncol;
        let rbase0_m = self.consts.custom_cf.rbase0_m();
        let mut out = CloudBaseLevelsBatch {
            cbase_m: Vec::with_capacity(ncol),
            ceiling_m: Vec::with_capacity(ncol),
            zero_deg_level_m: Vec::with_capacity(ncol),
            minus10_deg_level_m: Vec::with_capacity(ncol),
            twetb_0c_level_m: Vec::with_capacity(ncol),
            twetb_1c_level_m: Vec::with_capacity(ncol),
        };
        for (j, c) in self.cols.iter().enumerate() {
            let mut cbase = c.z_bases;
            if let Some(conv) = self.cbase_conv_m.as_ref() {
                let zbasec = conv[j];
                if !zbasec.is_finite() || c.z_bases.is_nan() {
                    cbase = f64::NAN;
                } else if zbasec < rbase0_m && c.z_bases < rbase0_m {
                    cbase = min_nan(zbasec, c.z_bases);
                }
            }
            out.cbase_m.push(T::from_f64(cbase));
            out.ceiling_m.push(T::from_f64(c.z_ceiling));
            out.zero_deg_level_m.push(T::from_f64(c.zero_deg));
            out.minus10_deg_level_m.push(T::from_f64(c.minus10_deg));
            out.twetb_0c_level_m.push(T::from_f64(c.twetb_0c));
            out.twetb_1c_level_m.push(T::from_f64(c.twetb_1c));
        }
        Ok(out)
    }

    fn finalize_with_consume(&mut self, consume: bool) -> Result<Self::Output> {
        let out = self.finalize()?;
        if consume {
            self.tracker.consumed = true;
        }
        Ok(out)
    }
}

/// Diagnose CY49R1 `DIAG_CLOUDS` cloud base, aviation ceiling, 0 C / -10 C levels,
/// and 0 C / 1 C wet-bulb heights over a 3D `(nlev, ncol)` column batch.
#[allow(clippy::too_many_arguments)]
pub fn diagnose_cloud_base_and_levels_batch_with_constants<T: FullposFloat>(
    p: &[T],
    t: &[T],
    q: &[T],
    ql: &[T],
    qi: &[T],
    cc: &[T],
    geom: &[T],
    nlev: usize,
    ncol: usize,
    cbase_conv_m: Option<&[T]>,
    constants: Option<&ThermodynamicConstants>,
    cloud_fog_constants: Option<&CloudFogConstants>,
) -> Result<CloudBaseLevelsBatch<T>> {
    let mut acc = StreamingCloudBaseAccumulator::new(nlev, ncol, constants, cloud_fog_constants)?;
    if let Some(conv) = cbase_conv_m {
        acc.set_convective_base(conv)?;
    }
    acc.feed_chunk(p, t, q, ql, qi, cc, geom, 0, nlev)?;
    acc.finalize_with_consume(true)
}

/// Batch output for CY49R1 `DIAG_CLOUDS` WMO code table 4.201 precipitation type.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct PrecipTypeBatch<T> {
    /// WMO 4.201 precipitation type code (`0=none`, `1=rain`, `3=freezing_rain`,
    /// `5=dry_snow`, `6=wet_snow`, `7=melting_snow_sleet`, `8=ice_pellets`, `12=freezing_drizzle`).
    pub precip_type: Vec<u8>,
    /// Freezing rain / freezing drizzle surface precipitation rate `PFZRA` [kg m-2 s-1].
    pub freezing_rain_flux: Vec<T>,
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn eval_precip_type_point<F: CloudFogConstSource>(
    fplcl: f64,
    fplcn: f64,
    fplsl: f64,
    fplsn: f64,
    rainfrac_toprfz: f64,
    t2m: f64,
    t_ref: f64,
    cf: F,
) -> (u8, f64) {
    if !fplcl.is_finite() || !fplcn.is_finite() || !fplsl.is_finite() || !fplsn.is_finite() {
        return (0, f64::NAN);
    }
    let zrain = fplcl.max(0.0) + fplsl.max(0.0);
    let zsnow = fplcn.max(0.0) + fplsn.max(0.0);
    let ztot = zrain + zsnow;
    if ztot <= cf.precip_min_flux() {
        return (0, 0.0);
    }
    if !t2m.is_finite() || (t2m <= t_ref && !rainfrac_toprfz.is_finite()) {
        return (0, f64::NAN);
    }
    let zrainfrac_sfc = zrain / ztot;
    let cold_rain_thresh = cf.precip_cold_rain_frac_thresh();
    if t2m > t_ref {
        if zrainfrac_sfc > cf.precip_warm_rain_frac_min() {
            (1, 0.0)
        } else if zrainfrac_sfc > cf.precip_warm_sleet_frac_min() {
            (7, 0.0)
        } else {
            (6, 0.0)
        }
    } else {
        let rf_toprfz = rainfrac_toprfz.clamp(0.0, 1.0);
        if rf_toprfz < cf.precip_toprfz_drizzle_frac_max() {
            if zrainfrac_sfc < cold_rain_thresh {
                (5, 0.0)
            } else {
                (12, zrain)
            }
        } else if rf_toprfz < cf.precip_toprfz_pellet_frac_min() {
            if zrainfrac_sfc < cold_rain_thresh {
                (5, 0.0)
            } else {
                (3, zrain)
            }
        } else if zrainfrac_sfc <= cold_rain_thresh {
            (8, 0.0)
        } else {
            (3, zrain)
        }
    }
}

/// Diagnose CY49R1 `DIAG_CLOUDS` surface precipitation type (WMO table 4.201) and freezing-rain flux.
#[allow(clippy::too_many_arguments)]
pub fn diagnose_precip_type_batch_with_constants<T: FullposFloat>(
    fplcl: &[T],
    fplcn: &[T],
    fplsl: &[T],
    fplsn: &[T],
    rainfrac_toprfz: &[T],
    t2m: &[T],
    constants: Option<&ThermodynamicConstants>,
    cloud_fog_constants: Option<&CloudFogConstants>,
) -> Result<PrecipTypeBatch<T>> {
    let ncol = fplcl.len();
    verify_all_len(
        &[
            ("fplcn", fplcn),
            ("fplsl", fplsl),
            ("fplsn", fplsn),
            ("rainfrac_toprfz", rainfrac_toprfz),
            ("t2m", t2m),
        ],
        ncol,
    )?;
    let mut precip_type = vec![0_u8; ncol];
    let mut freezing_rain_flux = vec![T::ZERO; ncol];
    dispatch_cf!(constants, cloud_fog_constants, |tc, cf| {
        let t_ref = tc.t_ref();
        let run_tile = |(tile_idx, (pt_tile, fz_tile)): (usize, (&mut [u8], &mut [T]))| {
            let start = tile_idx * STREAM_TILE_COLS;
            for (lj, (pt_dst, fz_dst)) in pt_tile.iter_mut().zip(fz_tile.iter_mut()).enumerate() {
                let j = start + lj;
                let (pt, fz) = eval_precip_type_point(
                    fplcl[j].to_f64(),
                    fplcn[j].to_f64(),
                    fplsl[j].to_f64(),
                    fplsn[j].to_f64(),
                    rainfrac_toprfz[j].to_f64(),
                    t2m[j].to_f64(),
                    t_ref,
                    cf,
                );
                *pt_dst = pt;
                *fz_dst = T::from_f64(fz);
            }
        };
        if should_parallelize(ncol) {
            precip_type
                .par_chunks_mut(STREAM_TILE_COLS)
                .zip(freezing_rain_flux.par_chunks_mut(STREAM_TILE_COLS))
                .enumerate()
                .for_each(run_tile);
        } else {
            precip_type
                .chunks_mut(STREAM_TILE_COLS)
                .zip(freezing_rain_flux.chunks_mut(STREAM_TILE_COLS))
                .enumerate()
                .for_each(run_tile);
        }
    });
    Ok(PrecipTypeBatch {
        precip_type,
        freezing_rain_flux,
    })
}

// ---------------------------------------------------------------------------
// 3. CY49R1 `RADVIS` Visibility (`radvis.F90`)
// ---------------------------------------------------------------------------

/// Batch output for CY49R1 `RADVIS` meteorological visibility diagnostics.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct VisibilityBatch<T> {
    /// Total visibility `PVISALL` (Rayleigh + aerosol + hydrometeors) \[m\].
    pub vis_all: Vec<T>,
    /// Clear-plus-aerosol visibility `PVISAER` (Rayleigh + aerosol) \[m\].
    pub vis_aer: Vec<T>,
    /// Cloud-plus-precip visibility `PVISCLD` (Rayleigh + hydrometeors) \[m\].
    pub vis_cld: Vec<T>,
    /// Hydrometeor extinction coefficient `ZHYDEXT` [m-1].
    pub ext_hydrometeor: Vec<T>,
    /// Clean-air Rayleigh extinction coefficient `ZRAYEXT` [m-1].
    pub ext_rayleigh: Vec<T>,
    /// WMO visibility regime (`0=clear`, `1=mist_haze`, `2=fog`, `3=dense_fog`).
    pub vis_regime: Vec<u8>,
}

#[inline(always)]
fn classify_vis_regime<F: CloudFogConstSource>(vis_all: f64, cf: F) -> u8 {
    if !vis_all.is_finite() || vis_all >= cf.mist_vis_m() {
        0
    } else if vis_all >= cf.fog_vis_m() {
        1
    } else if vis_all >= cf.dense_fog_vis_m() {
        2
    } else {
        3
    }
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn eval_radvis_point<C: ThermoConstSource, F: CloudFogConstSource>(
    p: f64,
    t: f64,
    ql: f64,
    qi: f64,
    qr: f64,
    qs: f64,
    aer_ext: f64,
    algorithm: VisibilityAlgorithm,
    tc: C,
    cf: F,
) -> (f64, f64, f64, f64, f64, u8) {
    if !p.is_finite()
        || !t.is_finite()
        || !ql.is_finite()
        || !qi.is_finite()
        || !qr.is_finite()
        || !qs.is_finite()
        || !aer_ext.is_finite()
        || p <= 0.0
        || t <= 0.0
    {
        return (f64::NAN, f64::NAN, f64::NAN, f64::NAN, f64::NAN, 0);
    }

    let aer_ext = clamp_min_nan(aer_ext, 0.0);
    let zlogneta = cf.zlogneta();
    let zrayext = cf.zrayext();
    let rho = p / (tc.rd() * t);
    let scale = rho * 1000.0;
    let zqlwc = clamp_min_nan(ql * scale, 0.0);
    let zqiwc = clamp_min_nan(qi * scale, 0.0);
    let zqrwc = clamp_min_nan(qr * scale, 0.0);
    let zqswc = clamp_min_nan(qs * scale, 0.0);

    let (ext_liq, ext_ice, ext_snow, ext_rain) = match algorithm {
        VisibilityAlgorithm::ObsFit => (
            cf.obsfit_liq_prefactor()
                * pow_pos_fast(zqlwc * cf.obsfit_nd_liq_cm3(), cf.obsfit_gultepe_exp()),
            cf.obsfit_ice_coeff() * zqiwc,
            cf.obsfit_snow_coeff() * pow_pos_fast(zqswc, cf.obsfit_snow_exp()),
            cf.obsfit_rain_coeff() * pow_pos_fast(zqrwc, cf.obsfit_rain_exp()),
        ),
        VisibilityAlgorithm::IfsRad => (
            zqlwc * cf.ifsrad_k_liq(),
            zqiwc * cf.ifsrad_k_ice(),
            zqswc * cf.ifsrad_k_snow(),
            zqrwc * cf.ifsrad_k_rain(),
        ),
    };

    let zhydext = ext_ice + ext_liq + ext_snow + ext_rain;
    let vis_all = zlogneta / (zrayext + aer_ext + zhydext);
    let vis_aer = zlogneta / (zrayext + aer_ext);
    let vis_cld = zlogneta / (zrayext + zhydext);
    let regime = classify_vis_regime(vis_all, cf);
    (vis_all, vis_aer, vis_cld, zhydext, zrayext, regime)
}

enum ExtSourceRef<'a> {
    Zero,
    Slice(FloatSliceRef<'a>),
    Model {
        rh: FloatSliceRef<'a>,
        mass_conc: FloatSliceRef<'a>,
        model: &'a dyn AerosolExtinctionModel,
    },
}

impl<'a> ExtSourceRef<'a> {
    #[inline]
    fn fill_tile(&self, start: usize, len: usize, dst: &mut [f64; STREAM_TILE_COLS]) {
        match *self {
            Self::Zero => {
                dst[..len].fill(0.0);
            }
            Self::Slice(s) => {
                s.copy_range_to_f64(start, &mut dst[..len]);
            }
            Self::Model {
                rh,
                mass_conc,
                model,
            } => {
                let mut rh_buf = StackScratchBuf::<STREAM_TILE_COLS>::new();
                let mut mc_buf = StackScratchBuf::<STREAM_TILE_COLS>::new();
                let rh_s = rh.read_slice_f64(start, len, &mut rh_buf);
                let mc_s = mass_conc.read_slice_f64(start, len, &mut mc_buf);
                for lj in 0..len {
                    dst[lj] = model.extinction_coeff(rh_s[lj], mc_s[lj]);
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn run_visibility_kernel<T: FullposFloat>(
    p: &[T],
    t: &[T],
    ql: &[T],
    qi: &[T],
    qr: &[T],
    qs: &[T],
    ext: ExtSourceRef<'_>,
    algorithm: VisibilityAlgorithm,
    constants: Option<&ThermodynamicConstants>,
    cloud_fog_constants: Option<&CloudFogConstants>,
) -> Result<VisibilityBatch<T>> {
    let ncol = p.len();
    verify_all_len(
        &[("t", t), ("ql", ql), ("qi", qi), ("qr", qr), ("qs", qs)],
        ncol,
    )?;
    let mut vis_all = vec![T::ZERO; ncol];
    let mut vis_aer = vec![T::ZERO; ncol];
    let mut vis_cld = vec![T::ZERO; ncol];
    let mut ext_hydrometeor = vec![T::ZERO; ncol];
    let mut ext_rayleigh = vec![T::ZERO; ncol];
    let mut vis_regime = vec![0_u8; ncol];
    run_visibility_kernel_ref(
        T::as_float_slice(p),
        T::as_float_slice(t),
        T::as_float_slice(ql),
        T::as_float_slice(qi),
        T::as_float_slice(qr),
        T::as_float_slice(qs),
        ext,
        algorithm,
        constants,
        cloud_fog_constants,
        T::as_float_slice_mut(&mut vis_all),
        T::as_float_slice_mut(&mut vis_aer),
        T::as_float_slice_mut(&mut vis_cld),
        T::as_float_slice_mut(&mut ext_hydrometeor),
        T::as_float_slice_mut(&mut ext_rayleigh),
        &mut vis_regime,
    )?;
    Ok(VisibilityBatch {
        vis_all,
        vis_aer,
        vis_cld,
        ext_hydrometeor,
        ext_rayleigh,
        vis_regime,
    })
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn run_visibility_kernel_ref(
    p: FloatSliceRef<'_>,
    t: FloatSliceRef<'_>,
    ql: FloatSliceRef<'_>,
    qi: FloatSliceRef<'_>,
    qr: FloatSliceRef<'_>,
    qs: FloatSliceRef<'_>,
    ext: ExtSourceRef<'_>,
    algorithm: VisibilityAlgorithm,
    constants: Option<&ThermodynamicConstants>,
    cloud_fog_constants: Option<&CloudFogConstants>,
    vis_all: FloatSliceMut<'_>,
    vis_aer: FloatSliceMut<'_>,
    vis_cld: FloatSliceMut<'_>,
    ext_hydrometeor: FloatSliceMut<'_>,
    ext_rayleigh: FloatSliceMut<'_>,
    vis_regime: &mut [u8],
) -> Result<()> {
    let ncol = p.len();
    struct VisTile<'a> {
        start: usize,
        vis_all: FloatSliceMut<'a>,
        vis_aer: FloatSliceMut<'a>,
        vis_cld: FloatSliceMut<'a>,
        ext_hydrometeor: FloatSliceMut<'a>,
        ext_rayleigh: FloatSliceMut<'a>,
        vis_regime: &'a mut [u8],
    }
    let ntiles = ncol.div_ceil(STREAM_TILE_COLS);
    let mut c_va = vis_all.split_chunks_mut(STREAM_TILE_COLS).into_iter();
    let mut c_ver = vis_aer.split_chunks_mut(STREAM_TILE_COLS).into_iter();
    let mut c_vc = vis_cld.split_chunks_mut(STREAM_TILE_COLS).into_iter();
    let mut c_eh = ext_hydrometeor
        .split_chunks_mut(STREAM_TILE_COLS)
        .into_iter();
    let mut c_er = ext_rayleigh.split_chunks_mut(STREAM_TILE_COLS).into_iter();
    let mut c_reg = vis_regime.chunks_mut(STREAM_TILE_COLS);
    let mut tiles = Vec::with_capacity(ntiles);
    for tile_idx in 0..ntiles {
        let (Some(va), Some(ver), Some(vc), Some(eh), Some(er), Some(reg)) = (
            c_va.next(),
            c_ver.next(),
            c_vc.next(),
            c_eh.next(),
            c_er.next(),
            c_reg.next(),
        ) else {
            break;
        };
        tiles.push(VisTile {
            start: tile_idx * STREAM_TILE_COLS,
            vis_all: va,
            vis_aer: ver,
            vis_cld: vc,
            ext_hydrometeor: eh,
            ext_rayleigh: er,
            vis_regime: reg,
        });
    }
    dispatch_cf!(constants, cloud_fog_constants, |tc, cf| {
        let run_tile = |mut tile: VisTile<'_>| {
            let len = tile.vis_all.len();
            let start = tile.start;
            let mut p_buf = StackScratchBuf::<STREAM_TILE_COLS>::new();
            let mut t_buf = StackScratchBuf::<STREAM_TILE_COLS>::new();
            let mut ql_buf = StackScratchBuf::<STREAM_TILE_COLS>::new();
            let mut qi_buf = StackScratchBuf::<STREAM_TILE_COLS>::new();
            let mut qr_buf = StackScratchBuf::<STREAM_TILE_COLS>::new();
            let mut qs_buf = StackScratchBuf::<STREAM_TILE_COLS>::new();
            let p_s = p.read_slice_f64(start, len, &mut p_buf);
            let t_s = t.read_slice_f64(start, len, &mut t_buf);
            let ql_s = ql.read_slice_f64(start, len, &mut ql_buf);
            let qi_s = qi.read_slice_f64(start, len, &mut qi_buf);
            let qr_s = qr.read_slice_f64(start, len, &mut qr_buf);
            let qs_s = qs.read_slice_f64(start, len, &mut qs_buf);
            let mut ext_s = [0.0_f64; STREAM_TILE_COLS];
            ext.fill_tile(start, len, &mut ext_s);
            let mut va_o = [0.0_f64; STREAM_TILE_COLS];
            let mut ver_o = [0.0_f64; STREAM_TILE_COLS];
            let mut vc_o = [0.0_f64; STREAM_TILE_COLS];
            let mut eh_o = [0.0_f64; STREAM_TILE_COLS];
            let mut er_o = [0.0_f64; STREAM_TILE_COLS];
            for lj in 0..len {
                let (va, ver, vc, eh, er, reg) = eval_radvis_point(
                    p_s[lj], t_s[lj], ql_s[lj], qi_s[lj], qr_s[lj], qs_s[lj], ext_s[lj], algorithm,
                    tc, cf,
                );
                va_o[lj] = va;
                ver_o[lj] = ver;
                vc_o[lj] = vc;
                eh_o[lj] = eh;
                er_o[lj] = er;
                tile.vis_regime[lj] = reg;
            }
            tile.vis_all.write_from_f64(0, &va_o[..len]);
            tile.vis_aer.write_from_f64(0, &ver_o[..len]);
            tile.vis_cld.write_from_f64(0, &vc_o[..len]);
            tile.ext_hydrometeor.write_from_f64(0, &eh_o[..len]);
            tile.ext_rayleigh.write_from_f64(0, &er_o[..len]);
        };
        if should_parallelize(ncol) {
            tiles.into_par_iter().for_each(run_tile);
        } else {
            tiles.into_iter().for_each(run_tile);
        }
    });
    Ok(())
}

/// Diagnose CY49R1 `RADVIS` visibility over aligned surface/level slices with optional aerosol extinction `aer_ext` [m-1].
#[allow(clippy::too_many_arguments)]
pub fn diagnose_visibility_batch_with_constants<T: FullposFloat>(
    p: &[T],
    t: &[T],
    ql: &[T],
    qi: &[T],
    qr: &[T],
    qs: &[T],
    aer_ext: Option<&[T]>,
    algorithm: VisibilityAlgorithm,
    constants: Option<&ThermodynamicConstants>,
    cloud_fog_constants: Option<&CloudFogConstants>,
) -> Result<VisibilityBatch<T>> {
    verify_opt_len(&[("aer_ext", aer_ext)], p.len())?;
    let ext = match aer_ext {
        Some(s) => ExtSourceRef::Slice(T::as_float_slice(s)),
        None => ExtSourceRef::Zero,
    };
    run_visibility_kernel(
        p,
        t,
        ql,
        qi,
        qr,
        qs,
        ext,
        algorithm,
        constants,
        cloud_fog_constants,
    )
}

/// Diagnose CY49R1 `RADVIS` visibility computing surface aerosol extinction inline via [`AerosolExtinctionModel`].
#[allow(clippy::too_many_arguments)]
pub fn diagnose_visibility_with_aerosol_model_batch_with_constants<T: FullposFloat>(
    p: &[T],
    t: &[T],
    ql: &[T],
    qi: &[T],
    qr: &[T],
    qs: &[T],
    rh: &[T],
    aer_mass_conc: &[T],
    algorithm: VisibilityAlgorithm,
    aerosol_model: &dyn AerosolExtinctionModel,
    constants: Option<&ThermodynamicConstants>,
    cloud_fog_constants: Option<&CloudFogConstants>,
) -> Result<VisibilityBatch<T>> {
    verify_all_len(&[("rh", rh), ("aer_mass_conc", aer_mass_conc)], p.len())?;
    run_visibility_kernel(
        p,
        t,
        ql,
        qi,
        qr,
        qs,
        ExtSourceRef::Model {
            rh: T::as_float_slice(rh),
            mass_conc: T::as_float_slice(aer_mass_conc),
            model: aerosol_model,
        },
        algorithm,
        constants,
        cloud_fog_constants,
    )
}

/// Diagnose CY49R1 `RADVIS` visibility with static monomorphization over a concrete [`AerosolExtinctionModel`].
#[allow(clippy::too_many_arguments)]
pub fn diagnose_visibility_with_concrete_aerosol_model_batch_with_constants<
    T: FullposFloat,
    M: AerosolExtinctionModel,
>(
    p: &[T],
    t: &[T],
    ql: &[T],
    qi: &[T],
    qr: &[T],
    qs: &[T],
    rh: &[T],
    aer_mass_conc: &[T],
    algorithm: VisibilityAlgorithm,
    aerosol_model: &M,
    constants: Option<&ThermodynamicConstants>,
    cloud_fog_constants: Option<&CloudFogConstants>,
) -> Result<VisibilityBatch<T>> {
    diagnose_visibility_with_aerosol_model_batch_with_constants(
        p,
        t,
        ql,
        qi,
        qr,
        qs,
        rh,
        aer_mass_conc,
        algorithm,
        aerosol_model,
        constants,
        cloud_fog_constants,
    )
}

// ---------------------------------------------------------------------------
// 4. 4-Layer Marine Sea-Fog Diagnostics (`StreamingSeaFogAccumulator`)
// ---------------------------------------------------------------------------

/// Coupled 4-layer marine sea-fog diagnostic batch output:
/// - Layer 1: surface visibility (`vis_all_sfc`, `vis_cld_sfc`) & surface condensate (`ql_sfc`, `cc_sfc`)
/// - Layer 2: BL fog/low-stratus vertical geometry (`fog_base_z_m`, `fog_top_z_m`, `fog_depth_m`, `fog_lwp_kg_m2`)
/// - Layer 3: surface moisture coupling (`rh_sfc`, `t_td_sfc_k`)
/// - Layer 4: air-sea thermal contrast (`t_sfc_minus_sst_k`) & regime classification (`sea_fog_regime`)
#[derive(Debug, Clone, PartialEq, Default)]
pub struct SeaFogBatch<T> {
    /// Surface total visibility \[m\].
    pub vis_all_sfc: Vec<T>,
    /// Surface hydrometeor + Rayleigh visibility \[m\].
    pub vis_cld_sfc: Vec<T>,
    /// Lowest-level cloud liquid water content [kg kg-1].
    pub ql_sfc: Vec<T>,
    /// Lowest-level cloud fraction [0..1].
    pub cc_sfc: Vec<T>,
    /// Base height of lowest BL fog/stratus layer in `0..fog_top_max_z_m` \[m\] (`NaN` if none).
    pub fog_base_z_m: Vec<T>,
    /// Top height of lowest BL fog/stratus layer in `0..fog_top_max_z_m` \[m\] (`NaN` if none).
    pub fog_top_z_m: Vec<T>,
    /// Thickness `fog_top_z_m - fog_base_z_m` \[m\] (`0.0` if none).
    pub fog_depth_m: Vec<T>,
    /// Liquid water path integrated across `0..fog_top_max_z_m` [kg m-2].
    pub fog_lwp_kg_m2: Vec<T>,
    /// Surface relative humidity `q_sfc / q_sat` \[1\].
    pub rh_sfc: Vec<T>,
    /// Surface dewpoint depression `T_sfc - T_d` \[K\].
    pub t_td_sfc_k: Vec<T>,
    /// Air-sea temperature contrast `T_sfc - SST` \[K\] (`NaN` when `sst` is `None`).
    pub t_sfc_minus_sst_k: Vec<T>,
    /// Coupled 4-layer sea-fog regime:
    /// `0 = none`, `1 = mist_haze`, `2 = advection_cooling_sea_fog`,
    /// `3 = steam_evaporation_sea_fog`, `4 = lifted_marine_stratus`.
    pub sea_fog_regime: Vec<u8>,
}

#[derive(Debug, Clone, Copy, Default)]
struct SeaFogColState {
    vis_all_sfc: f64,
    vis_cld_sfc: f64,
    ql_sfc: f64,
    cc_sfc: f64,
    t_sfc: f64,
    rh_sfc: f64,
    t_td_sfc: f64,
    lwp_kg_m2: f64,
    cur_base_z: f64,
    cur_top_z: f64,
    best_base_z: f64,
    best_top_z: f64,
    prev_z: f64,
    prev_ql: f64,
    prev_rho: f64,
    cur_active: u8,
    found_layer: u8,
    poisoned: u8,
}

impl SeaFogColState {
    #[inline]
    fn init() -> Self {
        Self {
            vis_all_sfc: f64::NAN,
            vis_cld_sfc: f64::NAN,
            t_sfc: f64::NAN,
            rh_sfc: f64::NAN,
            t_td_sfc: f64::NAN,
            cur_base_z: f64::NAN,
            cur_top_z: f64::NAN,
            best_base_z: f64::NAN,
            best_top_z: f64::NAN,
            ..Default::default()
        }
    }

    #[cold]
    #[inline(never)]
    fn poison(&mut self) {
        self.poisoned = 1;
        self.lwp_kg_m2 = f64::NAN;
        self.cur_active = 0;
        self.found_layer = 0;
        self.cur_base_z = f64::NAN;
        self.cur_top_z = f64::NAN;
        self.best_base_z = f64::NAN;
        self.best_top_z = f64::NAN;
    }

    #[inline(always)]
    fn close_layer(&mut self) {
        if self.cur_active != 0 {
            self.best_base_z = self.cur_base_z;
            self.best_top_z = self.cur_top_z;
            self.cur_active = 0;
            self.found_layer = 1;
        }
    }
}

#[derive(Clone, Copy)]
enum DpSlice<'a, T> {
    None,
    LayerDp(&'a [T]),
    HalfP(&'a [T]),
}

#[inline(always)]
fn eval_surface_rh_and_td_dep<C: ThermoConstSource>(
    t: f64,
    q: f64,
    p: f64,
    tc: C,
    mc_opt: Option<&MoistThermoConstants>,
) -> (f64, f64) {
    let (r3les, r4les) = resolve_liquid_tetens(tc, mc_opt);
    let r2es = resolve_liquid_r2es(tc, mc_opt);
    if !t.is_finite() || !q.is_finite() || !p.is_finite() || p <= 0.0 || t <= r4les {
        return (f64::NAN, f64::NAN);
    }
    let qs = satur_liquid_qsat_with_moist_opt(t, p, tc, mc_opt);
    if !qs.is_finite() || qs <= 0.0 {
        return (f64::NAN, f64::NAN);
    }
    let rh = clamp_min_nan(q / qs, 0.0);
    if q >= qs {
        return (rh, 0.0);
    }
    let q_pos = clamp_min_nan(q, 1.0e-12);
    let za = fast_ln_f64((q_pos * p) / (r2es * (1.0 + tc.retv() * q_pos)));
    let denom = za - r3les;
    if !denom.is_finite() || denom.abs() < 1.0e-12 {
        return (rh, f64::NAN);
    }
    let td = (r4les * za - r3les * tc.t_ref()) / denom;
    (rh, clamp_min_nan(t - td, 0.0))
}

#[inline(always)]
fn finalize_sea_fog_col<F: CloudFogConstSource>(
    c: &SeaFogColState,
    sst_opt: Option<f64>,
    eis_opt: Option<f64>,
    cf: F,
) -> (f64, f64, f64, f64, f64, u8) {
    let (base_z, top_z, depth_m, lwp) = if c.poisoned != 0 {
        (f64::NAN, f64::NAN, f64::NAN, f64::NAN)
    } else if c.found_layer != 0 {
        (
            c.best_base_z,
            c.best_top_z,
            clamp_min_nan(c.best_top_z - c.best_base_z, 0.0),
            c.lwp_kg_m2,
        )
    } else if c.cur_active != 0 {
        (
            c.cur_base_z,
            c.cur_top_z,
            clamp_min_nan(c.cur_top_z - c.cur_base_z, 0.0),
            c.lwp_kg_m2,
        )
    } else {
        (f64::NAN, f64::NAN, 0.0, c.lwp_kg_m2)
    };
    let dt_air_sea = sst_opt.map_or(f64::NAN, |s| c.t_sfc - s);

    if !c.vis_all_sfc.is_finite() {
        return (base_z, top_z, depth_m, lwp, dt_air_sea, 0);
    }
    let moist_sfc = c.rh_sfc >= cf.fog_rh_min() || c.t_td_sfc <= cf.fog_t_td_max_k();
    let cloud_sfc = c.ql_sfc >= cf.fog_ql_min_kg_kg() || c.cc_sfc >= cf.fog_cc_min();
    let has_sfc_fog = c.vis_all_sfc < cf.fog_vis_m() && (cloud_sfc || moist_sfc);

    let regime = if has_sfc_fog {
        if dt_air_sea.is_finite() && dt_air_sea < cf.fog_sst_inversion_k() {
            3
        } else {
            2
        }
    } else if base_z.is_finite()
        && base_z <= cf.lifted_stratus_max_base_m()
        && eis_opt.is_none_or(|e| e > 0.0)
    {
        4
    } else if c.vis_all_sfc < cf.mist_vis_m() {
        1
    } else {
        0
    };
    (base_z, top_z, depth_m, lwp, dt_air_sea, regime)
}

/// Bottom-up `O(ncol)` streaming accumulator for coupled 4-layer marine sea-fog diagnostics.
#[derive(Debug, Clone)]
pub struct StreamingSeaFogAccumulator<T: FullposFloat> {
    tracker: StreamStateTracker,
    consts: CloudFogConstState,
    moist_constants: Option<MoistThermoConstants>,
    algorithm: VisibilityAlgorithm,
    sst: Option<Vec<f64>>,
    aer_ext_sfc: Option<Vec<f64>>,
    eis: Option<Vec<f64>>,
    last_p: Vec<f64>,
    last_geom: Vec<f64>,
    cols: Vec<SeaFogColState>,
    _marker: core::marker::PhantomData<T>,
}

impl<T: FullposFloat> StreamingSeaFogAccumulator<T> {
    /// Create a new [`StreamDirection::BottomUp`] 4-layer sea-fog accumulator.
    pub fn new(
        nlev: usize,
        ncol: usize,
        algorithm: VisibilityAlgorithm,
        constants: Option<&ThermodynamicConstants>,
        moist_constants: Option<&MoistThermoConstants>,
        cloud_fog_constants: Option<&CloudFogConstants>,
    ) -> Result<Self> {
        let tracker = StreamStateTracker::new(
            "StreamingSeaFogAccumulator",
            StreamDirection::BottomUp,
            nlev,
            ncol,
        )?;
        if let Some(mc) = moist_constants {
            mc.validate()?;
        }
        let consts = CloudFogConstState::new(constants, cloud_fog_constants)?;
        Ok(Self {
            tracker,
            consts,
            moist_constants: moist_constants.copied().filter(|m| !m.is_default()),
            algorithm,
            sst: None,
            aer_ext_sfc: None,
            eis: None,
            last_p: vec![f64::NAN; ncol],
            last_geom: vec![f64::NAN; ncol],
            cols: vec![SeaFogColState::init(); ncol],
            _marker: core::marker::PhantomData,
        })
    }

    /// Return the vertical ingestion direction (`StreamDirection::BottomUp`).
    #[inline]
    pub const fn direction(&self) -> StreamDirection {
        StreamDirection::BottomUp
    }

    /// Attach optional surface SST \[K\], surface aerosol extinction [m-1], and EIS \[K\].
    pub fn with_surface_context(
        mut self,
        sst: Option<&[T]>,
        aer_ext_sfc: Option<&[T]>,
        eis: Option<&[T]>,
    ) -> Result<Self> {
        self.set_surface_context(sst, aer_ext_sfc, eis)?;
        Ok(self)
    }

    /// Set or replace optional surface SST \[K\], surface aerosol extinction [m-1], and EIS \[K\].
    pub fn set_surface_context(
        &mut self,
        sst: Option<&[T]>,
        aer_ext_sfc: Option<&[T]>,
        eis: Option<&[T]>,
    ) -> Result<()> {
        ensure_not_consumed(self.tracker.consumed)?;
        if self.tracker.next_k != self.tracker.nlev {
            return Err(FullposError::InvalidArgument(
                "StreamingSeaFogAccumulator::set_surface_context must be called before feeding chunks or after reset()".to_string(),
            ));
        }
        let ncol = self.tracker.ncol;
        verify_opt_len(
            &[("sst", sst), ("aer_ext_sfc", aer_ext_sfc), ("eis", eis)],
            ncol,
        )?;
        self.sst = opt_to_f64_vec(sst);
        self.aer_ext_sfc = opt_to_f64_vec(aer_ext_sfc);
        self.eis = opt_to_f64_vec(eis);
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn feed_with_dp_src(
        &mut self,
        caller: &str,
        t: &[T],
        q: &[T],
        p: &[T],
        geom: &[T],
        ql: &[T],
        qi: &[T],
        qr: &[T],
        qs: &[T],
        cc: &[T],
        dp_src: DpSlice<'_, T>,
        k_start: usize,
        k_stop: usize,
    ) -> Result<bool> {
        let opt_dp = match dp_src {
            DpSlice::LayerDp(s) => Some(s),
            _ => None,
        };
        let chunk_levels = self.tracker.validate_chunk(
            caller,
            k_start,
            k_stop,
            &[
                ("t", t),
                ("q", q),
                ("p", p),
                ("geom", geom),
                ("ql", ql),
                ("qi", qi),
                ("qr", qr),
                ("qs", qs),
                ("cc", cc),
            ],
            &[("dp", opt_dp)],
        )?;
        let ncol = self.tracker.ncol;
        let par = adaptive_tile_plan(ncol, ncol.saturating_mul(chunk_levels)).0;
        match dp_src {
            DpSlice::HalfP(ph) => {
                validate_top_down_field(
                    caller,
                    "p_half",
                    ph,
                    self.tracker.nlev + 1,
                    ncol,
                    VerticalOrder::HalfLevelPressure,
                )?;
            }
            DpSlice::LayerDp(dp) => {
                validate_non_negative_dp(caller, dp, k_start, chunk_levels, ncol, par)?;
            }
            DpSlice::None => {}
        }
        validate_top_down_p_geom(
            caller,
            p,
            geom,
            chunk_levels,
            ncol,
            &self.last_p,
            &self.last_geom,
            par,
        )?;
        self.tracker.advance(k_start, k_stop);
        update_top_down_p_geom(
            p,
            geom,
            chunk_levels,
            self.tracker.ncol,
            &mut self.last_p,
            &mut self.last_geom,
        );
        if self.tracker.all_done() {
            return Ok(true);
        }
        dispatch_acc!(
            self,
            feed_chunk_typed(
                t,
                q,
                p,
                geom,
                ql,
                qi,
                qr,
                qs,
                cc,
                dp_src,
                k_start,
                chunk_levels
            )
        );
        Ok(self.tracker.all_done())
    }

    /// Ingest a vertical chunk `[k_start, k_stop)` in bottom-up order.
    ///
    /// Returns `Ok(true)` once every column exceeds `fog_top_max_z_m`.
    #[allow(clippy::too_many_arguments)]
    pub fn feed_chunk(
        &mut self,
        t: &[T],
        q: &[T],
        p: &[T],
        geom: &[T],
        ql: &[T],
        qi: &[T],
        qr: &[T],
        qs: &[T],
        cc: &[T],
        dp: Option<&[T]>,
        k_start: usize,
        k_stop: usize,
    ) -> Result<bool> {
        let dp_src = dp.map_or(DpSlice::None, DpSlice::LayerDp);
        self.feed_with_dp_src(
            "StreamingSeaFogAccumulator::feed_chunk",
            t,
            q,
            p,
            geom,
            ql,
            qi,
            qr,
            qs,
            cc,
            dp_src,
            k_start,
            k_stop,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn feed_chunk_typed<C: ThermoConstSource, F: CloudFogConstSource>(
        &mut self,
        t: &[T],
        q: &[T],
        p: &[T],
        geom: &[T],
        ql: &[T],
        qi: &[T],
        qr: &[T],
        qs: &[T],
        cc: &[T],
        dp_src: DpSlice<'_, T>,
        k_start: usize,
        chunk_levels: usize,
        tc: C,
        cf: F,
    ) {
        let ncol = self.tracker.ncol;
        let nlev = self.tracker.nlev;
        let inv_g = 1.0 / tc.g();
        let inv_rd = 1.0 / tc.rd();
        let max_z = cf.fog_top_max_z_m();
        let ql_min = cf.fog_ql_min_kg_kg();
        let cc_min = cf.fog_cc_min();
        let alg = self.algorithm;
        let mc_opt = self.moist_constants.as_ref();
        let aer_sfc = self.aer_ext_sfc.as_deref();
        let any_active = AtomicBool::new(false);
        let (par, tile_cols) = adaptive_tile_plan(ncol, ncol.saturating_mul(chunk_levels));

        let run_tile =
            |(tile_idx, (cols_tile, done_tile)): (usize, (&mut [SeaFogColState], &mut [u8]))| {
                let start = tile_idx * tile_cols;
                let mut tile_active = false;
                for lk in (0..chunk_levels).rev() {
                    let k_glob = k_start + lk;
                    let row_off = lk * ncol + start;
                    for (lj, (c, done)) in
                        cols_tile.iter_mut().zip(done_tile.iter_mut()).enumerate()
                    {
                        if *done != 0 {
                            continue;
                        }
                        tile_active = true;
                        let j = start + lj;
                        let idx = row_off + lj;
                        let tk = t[idx].to_f64();
                        let qk = q[idx].to_f64();
                        let pk = p[idx].to_f64();
                        let gk = geom[idx].to_f64();
                        let qlk = ql[idx].to_f64();
                        let cck = cc[idx].to_f64();
                        let zk = gk * inv_g;

                        let dp_opt = match dp_src {
                            DpSlice::LayerDp(s) => {
                                let d = s[idx].to_f64();
                                Some(if d.is_finite() && d >= 0.0 {
                                    d
                                } else {
                                    f64::NAN
                                })
                            }
                            DpSlice::HalfP(ph) => {
                                let ph_top = ph[idx].to_f64();
                                let ph_bot = ph[idx + ncol].to_f64();
                                let dp = ph_bot - ph_top;
                                Some(
                                    if ph_top >= 0.0 && ph_bot >= ph_top && ph_bot < f64::INFINITY {
                                        dp
                                    } else {
                                        f64::NAN
                                    },
                                )
                            }
                            DpSlice::None => None,
                        };
                        let rho_k = if pk.is_finite() && tk.is_finite() && pk > 0.0 && tk > 0.0 {
                            pk * inv_rd / tk
                        } else {
                            f64::NAN
                        };

                        if k_glob == nlev - 1 {
                            let aer = aer_sfc.map_or(0.0, |s| s[j]);
                            let (va, _, vc, _, _, _) = eval_radvis_point(
                                pk,
                                tk,
                                qlk,
                                qi[idx].to_f64(),
                                qr[idx].to_f64(),
                                qs[idx].to_f64(),
                                aer,
                                alg,
                                tc,
                                cf,
                            );
                            let (rh, t_td) = eval_surface_rh_and_td_dep(tk, qk, pk, tc, mc_opt);
                            c.vis_all_sfc = va;
                            c.vis_cld_sfc = vc;
                            c.ql_sfc = qlk;
                            c.cc_sfc = cck;
                            c.t_sfc = tk;
                            c.rh_sfc = rh;
                            c.t_td_sfc = t_td;
                        }

                        if !zk.is_finite() {
                            c.poison();
                        } else if zk <= max_z {
                            let bad_dp = dp_opt.is_some_and(|d| !d.is_finite());
                            if !qlk.is_finite() || !cck.is_finite() || !rho_k.is_finite() || bad_dp
                            {
                                c.poison();
                            } else if c.poisoned == 0 {
                                if let Some(dp_val) = dp_opt {
                                    c.lwp_kg_m2 += clamp_min_nan(qlk, 0.0) * dp_val * inv_g;
                                } else if k_glob == nlev - 1 {
                                    c.lwp_kg_m2 +=
                                        clamp_min_nan(qlk, 0.0) * rho_k * clamp_min_nan(zk, 0.0);
                                } else {
                                    let dz = (zk - c.prev_z).abs();
                                    c.lwp_kg_m2 += 0.5
                                        * (clamp_min_nan(c.prev_ql, 0.0) * c.prev_rho
                                            + clamp_min_nan(qlk, 0.0) * rho_k)
                                        * dz;
                                }

                                if c.found_layer == 0 {
                                    if qlk >= ql_min && cck >= cc_min {
                                        if c.cur_active == 0 {
                                            c.cur_active = 1;
                                            c.cur_base_z = zk;
                                        }
                                        c.cur_top_z = zk;
                                    } else {
                                        c.close_layer();
                                    }
                                }
                                if k_glob == 0 {
                                    c.close_layer();
                                }
                            }
                        } else {
                            if c.poisoned == 0 {
                                c.close_layer();
                            }
                            *done = 1;
                        }

                        c.prev_z = zk;
                        c.prev_ql = qlk;
                        c.prev_rho = rho_k;
                    }
                }
                if tile_active {
                    any_active.store(true, Ordering::Relaxed);
                }
            };
        if par {
            self.cols
                .par_chunks_mut(tile_cols)
                .zip(self.tracker.done.par_chunks_mut(tile_cols))
                .enumerate()
                .for_each(run_tile);
        } else {
            self.cols
                .chunks_mut(tile_cols)
                .zip(self.tracker.done.chunks_mut(tile_cols))
                .enumerate()
                .for_each(run_tile);
        }
        if any_active.load(Ordering::Relaxed) {
            self.tracker.done_count = self.tracker.done.iter().filter(|&&d| d != 0).count();
        }
    }

    fn finalize_typed<F: CloudFogConstSource>(&self, cf: F) -> SeaFogBatch<T> {
        let ncol = self.tracker.ncol;
        let mut out = SeaFogBatch {
            vis_all_sfc: Vec::with_capacity(ncol),
            vis_cld_sfc: Vec::with_capacity(ncol),
            ql_sfc: Vec::with_capacity(ncol),
            cc_sfc: Vec::with_capacity(ncol),
            fog_base_z_m: Vec::with_capacity(ncol),
            fog_top_z_m: Vec::with_capacity(ncol),
            fog_depth_m: Vec::with_capacity(ncol),
            fog_lwp_kg_m2: Vec::with_capacity(ncol),
            rh_sfc: Vec::with_capacity(ncol),
            t_td_sfc_k: Vec::with_capacity(ncol),
            t_sfc_minus_sst_k: Vec::with_capacity(ncol),
            sea_fog_regime: Vec::with_capacity(ncol),
        };
        for (j, c) in self.cols.iter().enumerate() {
            let sst_opt = self.sst.as_ref().map(|v| v[j]);
            let eis_opt = self.eis.as_ref().map(|v| v[j]);
            let (base_z, top_z, depth, lwp, dt, reg) =
                finalize_sea_fog_col(c, sst_opt, eis_opt, cf);
            out.vis_all_sfc.push(T::from_f64(c.vis_all_sfc));
            out.vis_cld_sfc.push(T::from_f64(c.vis_cld_sfc));
            out.ql_sfc.push(T::from_f64(c.ql_sfc));
            out.cc_sfc.push(T::from_f64(c.cc_sfc));
            out.fog_base_z_m.push(T::from_f64(base_z));
            out.fog_top_z_m.push(T::from_f64(top_z));
            out.fog_depth_m.push(T::from_f64(depth));
            out.fog_lwp_kg_m2.push(T::from_f64(lwp));
            out.rh_sfc.push(T::from_f64(c.rh_sfc));
            out.t_td_sfc_k.push(T::from_f64(c.t_td_sfc));
            out.t_sfc_minus_sst_k.push(T::from_f64(dt));
            out.sea_fog_regime.push(reg);
        }
        out
    }
}

impl<T: FullposFloat> StreamingAccumulator for StreamingSeaFogAccumulator<T> {
    type Output = SeaFogBatch<T>;

    fn estimate_memory_bytes(&self, chunk_levels: usize) -> Result<StreamingMemoryEstimate> {
        let extra = (self.cols.len() as u64) * (core::mem::size_of::<SeaFogColState>() as u64)
            + self.sst.as_ref().map_or(0, |v| v.len() as u64 * 8)
            + self.aer_ext_sfc.as_ref().map_or(0, |v| v.len() as u64 * 8)
            + self.eis.as_ref().map_or(0, |v| v.len() as u64 * 8);
        self.tracker
            .estimate_bytes(chunk_levels, extra, 10, core::mem::size_of::<T>() as u64)
    }

    fn reset(&mut self) {
        self.tracker.reset();
        reset_vec_with(&mut self.last_p, self.tracker.ncol, f64::NAN);
        reset_vec_with(&mut self.last_geom, self.tracker.ncol, f64::NAN);
        reset_vec_with(&mut self.cols, self.tracker.ncol, SeaFogColState::init());
    }

    fn finalize(&self) -> Result<Self::Output> {
        ensure_not_consumed(self.tracker.consumed)?;
        if self.consts.is_default {
            Ok(self.finalize_typed(DefaultCloudFog))
        } else {
            Ok(self.finalize_typed(self.consts.custom_cf))
        }
    }

    fn finalize_with_consume(&mut self, consume: bool) -> Result<Self::Output> {
        let out = self.finalize()?;
        if consume {
            self.tracker.consumed = true;
            let _ = take_or_clone_vec(&mut self.cols, true);
        }
        Ok(out)
    }
}

/// Diagnose coupled 4-layer marine sea-fog regimes and boundary-layer LWP/depth over a 3D `(nlev, ncol)` batch.
///
/// `p_half_or_dp`, when `Some`, may have length `(nlev + 1) * ncol` (half-level pressure)
/// or `nlev * ncol` (layer pressure thickness `dp`).
#[allow(clippy::too_many_arguments)]
pub fn diagnose_sea_fog_batch_with_constants<T: FullposFloat>(
    t: &[T],
    q: &[T],
    p: &[T],
    geom: &[T],
    ql: &[T],
    qi: &[T],
    qr: &[T],
    qs: &[T],
    cc: &[T],
    nlev: usize,
    ncol: usize,
    p_half_or_dp: Option<&[T]>,
    sst: Option<&[T]>,
    aer_ext_sfc: Option<&[T]>,
    eis: Option<&[T]>,
    algorithm: VisibilityAlgorithm,
    constants: Option<&ThermodynamicConstants>,
    moist_constants: Option<&MoistThermoConstants>,
    cloud_fog_constants: Option<&CloudFogConstants>,
) -> Result<SeaFogBatch<T>> {
    let mut acc = StreamingSeaFogAccumulator::new(
        nlev,
        ncol,
        algorithm,
        constants,
        moist_constants,
        cloud_fog_constants,
    )?;
    acc.set_surface_context(sst, aer_ext_sfc, eis)?;
    let n_total = nlev * ncol;
    let n_half = (nlev + 1) * ncol;
    let dp_src = match p_half_or_dp {
        None => DpSlice::None,
        Some(s) if s.len() == n_total => DpSlice::LayerDp(s),
        Some(s) if s.len() == n_half => DpSlice::HalfP(s),
        Some(s) => {
            return Err(FullposError::dim_mismatch(
                format!("p_half_or_dp length {n_total} or {n_half}"),
                format!("p_half_or_dp length {}", s.len()),
            ));
        }
    };
    acc.feed_with_dp_src(
        "diagnose_sea_fog_batch_with_constants",
        t,
        q,
        p,
        geom,
        ql,
        qi,
        qr,
        qs,
        cc,
        dp_src,
        0,
        nlev,
    )?;
    acc.finalize_with_consume(true)
}

// ---------------------------------------------------------------------------
// 5. OpenIFS CY50R1 `FPICING` Aviation Icing Index
// ---------------------------------------------------------------------------

/// Validated, immutable runtime constants for OpenIFS CY50R1 `fpicing.F90` aviation icing index.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct IcingConstants {
    /// Freezing reference temperature \[K\] (`273.15`).
    pub t_zero_c_k: f64,
    /// Upper temperature bound for class 1 \[C\] (`0.0`).
    pub t1_c: f64,
    /// Boundary between class 1 and class 2 \[C\] (`-5.0`).
    pub t2_c: f64,
    /// Boundary between class 2 and class 3 \[C\] (`-15.0`).
    pub t3_c: f64,
    /// Lower temperature bound for class 3 \[C\] (`-21.0`).
    pub t4_c: f64,
    /// Minimum relative humidity threshold [%] (`80.0`).
    pub rh_min_pct: f64,
    /// Guard epsilon separating adjacent temperature classes \[C\] (`1.0e-6`).
    pub eps_c: f64,
    /// Temperature coefficient for class 1 (`-2.0 / 5.0`).
    pub alpha1: f64,
    /// Temperature coefficient for class 2 (`1.0 / 5.0`).
    pub alpha2: f64,
    /// Temperature coefficient for class 3 (`4.0 / 3.0`).
    pub alpha3: f64,
    /// Relative-humidity (%) coefficient for class 1 (`2.0 / 5.0`).
    pub beta1: f64,
    /// Relative-humidity (%) coefficient for class 2 (`2.0 / 5.0`).
    pub beta2: f64,
    /// Relative-humidity (%) coefficient for class 3 (`4.0 / 5.0`).
    pub beta3: f64,
    /// Constant offset for class 1 (`-32.0`).
    pub gamma1: f64,
    /// Constant offset for class 2 (`-29.0`).
    pub gamma2: f64,
    /// Constant offset for class 3 (`-52.0`).
    pub gamma3: f64,
    /// Upper clamp for unscaled icing index (`10.0`).
    pub max_raw_index: f64,
    /// Final output multiplier converting `[0, max_raw_index]` to `[0, 100]` (`10.0`).
    pub output_scale: f64,
}

const DEFAULT_ICING_CONSTANTS: IcingConstants = IcingConstants {
    t_zero_c_k: 273.15,
    t1_c: 0.0,
    t2_c: -5.0,
    t3_c: -15.0,
    t4_c: -21.0,
    rh_min_pct: 80.0,
    eps_c: 1.0e-6,
    alpha1: -2.0 / 5.0,
    alpha2: 1.0 / 5.0,
    alpha3: 4.0 / 3.0,
    beta1: 2.0 / 5.0,
    beta2: 2.0 / 5.0,
    beta3: 4.0 / 5.0,
    gamma1: -32.0,
    gamma2: -29.0,
    gamma3: -52.0,
    max_raw_index: 10.0,
    output_scale: 10.0,
};

impl Default for IcingConstants {
    #[inline]
    fn default() -> Self {
        DEFAULT_ICING_CONSTANTS
    }
}

impl IcingConstants {
    /// Validate that all 18 fields are finite and satisfy physical ordering/positivity bounds.
    pub fn validate(&self) -> Result<()> {
        for (name, val) in [
            ("t_zero_c_k", self.t_zero_c_k),
            ("t1_c", self.t1_c),
            ("t2_c", self.t2_c),
            ("t3_c", self.t3_c),
            ("t4_c", self.t4_c),
            ("rh_min_pct", self.rh_min_pct),
            ("eps_c", self.eps_c),
            ("alpha1", self.alpha1),
            ("alpha2", self.alpha2),
            ("alpha3", self.alpha3),
            ("beta1", self.beta1),
            ("beta2", self.beta2),
            ("beta3", self.beta3),
            ("gamma1", self.gamma1),
            ("gamma2", self.gamma2),
            ("gamma3", self.gamma3),
            ("max_raw_index", self.max_raw_index),
            ("output_scale", self.output_scale),
        ] {
            if !val.is_finite() {
                return Err(FullposError::InvalidArgument(format!(
                    "IcingConstants.{name} must be finite, got {val}"
                )));
            }
        }
        if self.t_zero_c_k <= 0.0 {
            return Err(FullposError::InvalidArgument(format!(
                "IcingConstants.t_zero_c_k must be positive, got {}",
                self.t_zero_c_k
            )));
        }
        if !(self.t1_c > self.t2_c && self.t2_c > self.t3_c && self.t3_c > self.t4_c) {
            return Err(FullposError::InvalidArgument(format!(
                "IcingConstants requires t1_c > t2_c > t3_c > t4_c, got ({}, {}, {}, {})",
                self.t1_c, self.t2_c, self.t3_c, self.t4_c
            )));
        }
        if self.eps_c < 0.0 {
            return Err(FullposError::InvalidArgument(format!(
                "IcingConstants.eps_c must be non-negative, got {}",
                self.eps_c
            )));
        }
        if self.max_raw_index <= 0.0 {
            return Err(FullposError::InvalidArgument(format!(
                "IcingConstants.max_raw_index must be positive, got {}",
                self.max_raw_index
            )));
        }
        if self.output_scale <= 0.0 {
            return Err(FullposError::InvalidArgument(format!(
                "IcingConstants.output_scale must be positive, got {}",
                self.output_scale
            )));
        }
        Ok(())
    }

    /// Return `true` when every field equals the CY50R1 `fpicing.F90` default bit-for-bit.
    #[inline]
    pub fn is_default(&self) -> bool {
        *self == DEFAULT_ICING_CONSTANTS
    }
}

#[inline(always)]
fn fortran_step(x: f64) -> f64 {
    // Matches Fortran `MAX(0._JPRB, SIGN(1._JPRB, x))` where `SIGN(1.0, 0.0) == +1.0`.
    if x >= 0.0 {
        1.0
    } else {
        0.0
    }
}

/// Evaluate OpenIFS CY50R1 `fpicing.F90` aviation icing index (`[0, 100]` by default) at a point.
#[inline(always)]
pub fn icing_index_point_with(t_k: f64, rh: f64, rh_in_percent: bool, c: &IcingConstants) -> f64 {
    if !t_k.is_finite() || !rh.is_finite() {
        return f64::NAN;
    }
    let zt = t_k - c.t_zero_c_k;
    let zrhfp = if rh_in_percent { rh } else { rh * 100.0 };
    let rh_mask = fortran_step(zrhfp - c.rh_min_pct);
    let band1 = fortran_step(c.t1_c - zt)
        * fortran_step(zt - c.t2_c)
        * rh_mask
        * (c.alpha1 * zt + c.beta1 * zrhfp + c.gamma1);
    let band2 = fortran_step(c.t2_c - zt - c.eps_c)
        * fortran_step(zt - c.t3_c)
        * rh_mask
        * (c.alpha2 * zt + c.beta2 * zrhfp + c.gamma2);
    let band3 = fortran_step(c.t3_c - zt - c.eps_c)
        * fortran_step(zt - c.t4_c)
        * rh_mask
        * (c.alpha3 * zt + c.beta3 * zrhfp + c.gamma3);
    let zice = band1 + band2 + band3;
    clamp_min_nan(clamp_max_nan(zice, c.max_raw_index), 0.0) * c.output_scale
}

/// Diagnose OpenIFS CY50R1 `fpicing.F90` aviation icing index over aligned slices.
pub fn diagnose_icing_batch_with_constants<T: FullposFloat>(
    temperature: &[T],
    relative_humidity: &[T],
    rh_in_percent: bool,
    icing_constants: Option<&IcingConstants>,
) -> Result<Vec<T>> {
    verify_len("relative_humidity", relative_humidity, temperature.len())?;
    let c = match icing_constants {
        Some(custom) => {
            custom.validate()?;
            *custom
        }
        None => DEFAULT_ICING_CONSTANTS,
    };
    crate::execution::eval_pointwise_tiled(temperature.len(), |i| {
        icing_index_point_with(
            temperature[i].to_f64(),
            relative_humidity[i].to_f64(),
            rh_in_percent,
            &c,
        )
    })
}

#[cfg(test)]
#[path = "clouds_fog_tests.rs"]
mod tests;
