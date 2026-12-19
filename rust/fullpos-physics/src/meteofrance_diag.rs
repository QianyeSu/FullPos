//! Pure-Rust Météo-France OpenIFS CY50R1 visibility and precipitation-type diagnostics.
//!
//! Implements:
//! - `yomdvisi.F90` / `sudvisi.F90`: `TDVISI` constants for AROME (`LMPA = .TRUE.`) and
//!   ARPEGE (`LMPA = .FALSE.`) (`MeteoFranceVisibilityConstants`)
//! - Stoelinga–Warner (1999) hydrometeor extinction and Koschmieder visibility diagnosis
//!   (`diagnose_hydrometeor_visibility_batch*`)
//! - `yomdprecips.F90` / `sudprecips.F90`: `TDPRECIPS` constants (`MeteoFrancePrecipConstants`)
//! - `dprecips_xfu.F90`: 11-class severity-ordered `DPRECIPS_XFU` temporal precipitation-type
//!   aggregation with trace suppression and intermittent remapping (`PrecipXfuStat`,
//!   `diagnose_dprecips_xfu_batch*`)

use fullpos_core::streaming::for_each_col_tile_work;
use fullpos_core::{clamp_min_nan, clamp_nan, FullposError, FullposFloat, Result};

use crate::convection::{verify_all_lens, verify_len, ColTilePtr};

/// Default Koschmieder liminal contrast threshold (`0.02`).
pub const DEFAULT_KOSCHMIEDER_CONTRAST: f64 = 0.02;
/// Default minimum diagnostic visibility floor `[m]` (`10.0`).
pub const DEFAULT_VISIBILITY_MIN_M: f64 = 10.0;
/// Default maximum diagnostic visibility ceiling `[m]` (`100_000.0`).
pub const DEFAULT_VISIBILITY_MAX_M: f64 = 100_000.0;
/// Default clear-air extinction coefficient `[km-1]` (`0.0`).
pub const DEFAULT_CLEAR_AIR_BETA_KM: f64 = 0.0;

/// Default minimum precipitation step fraction in `DPRECIPS_XFU` (`1 / 12`).
pub const DEFAULT_MIN_PRECIP_FRAC: f64 = 1.0 / 12.0;
/// Default intermittent precipitation step fraction in `DPRECIPS_XFU` (`5 / 6`).
pub const DEFAULT_INTERMITTENT_FRAC: f64 = 5.0 / 6.0;

/// Default `INDPTYPE` severity ordering from least severe (`11`) to most severe (`3`) in `dprecips_xfu.F90`.
pub const DEFAULT_PRECIP_SEVERITY_ORDER: [u16; 11] = [11, 1, 7, 8, 9, 5, 6, 193, 10, 12, 3];
/// Default hail precipitation-type code exempt from low-frequency suppression (`10`).
pub const DEFAULT_PRECIP_HAIL_CODE: u16 = 10;

#[inline]
pub(crate) fn check_finite(struct_name: &str, field: &str, val: f64) -> Result<()> {
    if !val.is_finite() {
        return Err(FullposError::InvalidArgument(format!(
            "{struct_name}.{field} must be finite, got {val}"
        )));
    }
    Ok(())
}

#[inline]
pub(crate) fn check_pos(struct_name: &str, field: &str, val: f64) -> Result<()> {
    if !val.is_finite() || val <= 0.0 {
        return Err(FullposError::InvalidArgument(format!(
            "{struct_name}.{field} must be finite and positive, got {val}"
        )));
    }
    Ok(())
}

#[inline]
pub(crate) fn check_nonneg(struct_name: &str, field: &str, val: f64) -> Result<()> {
    if !val.is_finite() || val < 0.0 {
        return Err(FullposError::InvalidArgument(format!(
            "{struct_name}.{field} must be finite and non-negative, got {val}"
        )));
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// 1. Météo-France Visibility Constants (`yomdvisi.F90` / `sudvisi.F90`)
// ---------------------------------------------------------------------------

/// Validated runtime constants for Météo-France `TDVISI` (`sudvisi.F90`) and
/// Stoelinga–Warner (1999) hydrometeor visibility diagnostics.
///
/// `hvisi` and `coef_cm1..coef_cm4` match the `SUDVISI` configuration fields
/// (`LMPA = .TRUE.` for [`Self::arome`], `LMPA = .FALSE.` for [`Self::arpege`])
/// for full configuration parity.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MeteoFranceVisibilityConstants {
    /// Reference height `HVISI` `[m]` from `TDVISI` / `SUDVISI` (`5.0` AROME, `10.0` ARPEGE).
    pub hvisi: f64,
    /// Cloud visibility empirical parameter `COEF_CM1` from `TDVISI` / `SUDVISI`.
    pub coef_cm1: f64,
    /// Cloud visibility empirical parameter `COEF_CM2` from `TDVISI` / `SUDVISI`.
    pub coef_cm2: f64,
    /// Cloud visibility empirical parameter `COEF_CM3` from `TDVISI` / `SUDVISI`.
    pub coef_cm3: f64,
    /// Cloud visibility empirical parameter `COEF_CM4` from `TDVISI` / `SUDVISI`.
    pub coef_cm4: f64,
    /// Rain extinction prefactor `COEF_RM1` `[km-1 / (g m-3)^COEF_RM2]` (`2.5`).
    pub coef_rm1: f64,
    /// Rain extinction exponent `COEF_RM2` (`0.75`).
    pub coef_rm2: f64,
    /// Cloud ice extinction prefactor `COEF_IM1` `[km-1 / (g m-3)^COEF_IM2]` (`163.9`).
    pub coef_im1: f64,
    /// Cloud ice extinction exponent `COEF_IM2` (`1.0`).
    pub coef_im2: f64,
    /// Snow extinction prefactor `COEF_SM1` `[km-1 / (g m-3)^COEF_SM2]` (`10.4`).
    pub coef_sm1: f64,
    /// Snow extinction exponent `COEF_SM2` (`0.78`).
    pub coef_sm2: f64,
    /// Graupel extinction prefactor `COEF_GM1` `[km-1 / (g m-3)^COEF_GM2]` (`2.4`).
    pub coef_gm1: f64,
    /// Graupel extinction exponent `COEF_GM2` (`0.78`).
    pub coef_gm2: f64,
    /// Koschmieder liminal contrast threshold (`0.02`).
    pub koschmieder_contrast: f64,
    /// Minimum output visibility clamp `[m]` (`10.0`).
    pub visibility_min_m: f64,
    /// Maximum output visibility clamp `[m]` (`100_000.0`).
    pub visibility_max_m: f64,
    /// Background clear-air extinction `[km-1]` (`0.0`).
    pub clear_air_beta_km: f64,
}

const AROME_VISIBILITY_CONSTANTS: MeteoFranceVisibilityConstants = MeteoFranceVisibilityConstants {
    hvisi: 5.0,
    coef_cm1: 0.07649,
    coef_cm2: 0.15602,
    coef_cm3: 0.01937,
    coef_cm4: 0.92246,
    coef_rm1: 2.5,
    coef_rm2: 0.75,
    coef_im1: 163.9,
    coef_im2: 1.0,
    coef_sm1: 10.4,
    coef_sm2: 0.78,
    coef_gm1: 2.4,
    coef_gm2: 0.78,
    koschmieder_contrast: DEFAULT_KOSCHMIEDER_CONTRAST,
    visibility_min_m: DEFAULT_VISIBILITY_MIN_M,
    visibility_max_m: DEFAULT_VISIBILITY_MAX_M,
    clear_air_beta_km: DEFAULT_CLEAR_AIR_BETA_KM,
};

const ARPEGE_VISIBILITY_CONSTANTS: MeteoFranceVisibilityConstants =
    MeteoFranceVisibilityConstants {
        hvisi: 10.0,
        coef_cm1: 0.04412,
        coef_cm2: -0.10459,
        coef_cm3: -0.0044,
        coef_cm4: 0.16917,
        ..AROME_VISIBILITY_CONSTANTS
    };

impl Default for MeteoFranceVisibilityConstants {
    #[inline]
    fn default() -> Self {
        AROME_VISIBILITY_CONSTANTS
    }
}

impl MeteoFranceVisibilityConstants {
    /// Return OpenIFS CY50R1 `SUDVISI` AROME defaults (`LMPA = .TRUE.`).
    #[inline]
    pub const fn arome() -> Self {
        AROME_VISIBILITY_CONSTANTS
    }

    /// Return OpenIFS CY50R1 `SUDVISI` ARPEGE defaults (`LMPA = .FALSE.`).
    #[inline]
    pub const fn arpege() -> Self {
        ARPEGE_VISIBILITY_CONSTANTS
    }

    /// Validate all visibility constants and physical range invariants.
    pub fn validate(&self) -> Result<()> {
        check_pos("MeteoFranceVisibilityConstants", "hvisi", self.hvisi)?;
        for (name, val) in [
            ("coef_cm1", self.coef_cm1),
            ("coef_cm2", self.coef_cm2),
            ("coef_cm3", self.coef_cm3),
            ("coef_cm4", self.coef_cm4),
        ] {
            check_finite("MeteoFranceVisibilityConstants", name, val)?;
        }
        for (name, val) in [
            ("coef_rm1", self.coef_rm1),
            ("coef_im1", self.coef_im1),
            ("coef_sm1", self.coef_sm1),
            ("coef_gm1", self.coef_gm1),
            ("clear_air_beta_km", self.clear_air_beta_km),
        ] {
            check_nonneg("MeteoFranceVisibilityConstants", name, val)?;
        }
        for (name, val) in [
            ("coef_rm2", self.coef_rm2),
            ("coef_im2", self.coef_im2),
            ("coef_sm2", self.coef_sm2),
            ("coef_gm2", self.coef_gm2),
            ("visibility_min_m", self.visibility_min_m),
            ("visibility_max_m", self.visibility_max_m),
        ] {
            check_pos("MeteoFranceVisibilityConstants", name, val)?;
        }
        if !self.koschmieder_contrast.is_finite()
            || self.koschmieder_contrast <= 0.0
            || self.koschmieder_contrast >= 1.0
        {
            return Err(FullposError::InvalidArgument(format!(
                "MeteoFranceVisibilityConstants.koschmieder_contrast must be in (0, 1), got {}",
                self.koschmieder_contrast
            )));
        }
        if self.visibility_max_m < self.visibility_min_m {
            return Err(FullposError::InvalidArgument(format!(
                "MeteoFranceVisibilityConstants requires visibility_max_m >= visibility_min_m, got ({}, {})",
                self.visibility_max_m, self.visibility_min_m
            )));
        }
        Ok(())
    }

    /// Return `true` when every field equals the AROME default bit-for-bit.
    #[inline]
    pub fn is_default(&self) -> bool {
        *self == AROME_VISIBILITY_CONSTANTS
    }
}

#[inline(always)]
fn sw_extinction_km(rho: f64, q_x: f64, c1: f64, c2: f64) -> f64 {
    let w = clamp_min_nan(1000.0 * rho * q_x, 0.0);
    if w == 0.0 {
        0.0
    } else if !w.is_finite() {
        f64::NAN
    } else {
        c1 * w.powf(c2)
    }
}

#[allow(clippy::too_many_arguments)]
#[inline(never)]
fn hydrometeor_visibility_point_f64(
    rho: f64,
    qr: f64,
    qi: f64,
    qs: f64,
    qg: f64,
    beta_cloud_km: f64,
    c: &MeteoFranceVisibilityConstants,
    neg_ln_contrast: f64,
) -> f64 {
    if !rho.is_finite()
        || rho < 0.0
        || !qr.is_finite()
        || !qi.is_finite()
        || !qs.is_finite()
        || !qg.is_finite()
        || !beta_cloud_km.is_finite()
    {
        return f64::NAN;
    }

    let b_r = sw_extinction_km(rho, qr, c.coef_rm1, c.coef_rm2);
    let b_i = sw_extinction_km(rho, qi, c.coef_im1, c.coef_im2);
    let b_s = sw_extinction_km(rho, qs, c.coef_sm1, c.coef_sm2);
    let b_g = sw_extinction_km(rho, qg, c.coef_gm1, c.coef_gm2);
    let b_cld = clamp_min_nan(beta_cloud_km, 0.0);
    let beta_total = c.clear_air_beta_km + b_cld + b_r + b_i + b_s + b_g;

    if !beta_total.is_finite() {
        f64::NAN
    } else if beta_total > 0.0 {
        clamp_nan(
            1000.0 * neg_ln_contrast / beta_total,
            c.visibility_min_m,
            c.visibility_max_m,
        )
    } else {
        c.visibility_max_m
    }
}

/// Diagnose Stoelinga–Warner (1999) hydrometeor visibility `[m]` using default AROME constants.
pub fn diagnose_hydrometeor_visibility_batch<T: FullposFloat>(
    rho: &[T],
    qr: &[T],
    qi: &[T],
    qs: &[T],
    qg: &[T],
    beta_cloud_km: Option<&[T]>,
) -> Result<Vec<T>> {
    diagnose_hydrometeor_visibility_batch_with_constants(rho, qr, qi, qs, qg, beta_cloud_km, None)
}

/// Diagnose Stoelinga–Warner (1999) hydrometeor visibility `[m]` with optional
/// [`MeteoFranceVisibilityConstants`].
pub fn diagnose_hydrometeor_visibility_batch_with_constants<T: FullposFloat>(
    rho: &[T],
    qr: &[T],
    qi: &[T],
    qs: &[T],
    qg: &[T],
    beta_cloud_km: Option<&[T]>,
    constants: Option<&MeteoFranceVisibilityConstants>,
) -> Result<Vec<T>> {
    let cfg = constants.copied().unwrap_or_default();
    cfg.validate()?;

    let n = rho.len();
    verify_all_lens(&[("qr", qr), ("qi", qi), ("qs", qs), ("qg", qg)], n)?;
    if let Some(bc) = beta_cloud_km {
        verify_len("beta_cloud_km", bc, n)?;
    }

    let mut out = vec![T::ZERO; n];
    if n == 0 {
        return Ok(out);
    }

    let neg_ln_contrast = -cfg.koschmieder_contrast.ln();
    let p_out = ColTilePtr::new(&mut out);

    for_each_col_tile_work(n, n, |start, end| {
        for j in start..end {
            let b_cld = beta_cloud_km.map_or(0.0, |s| s[j].to_f64());
            let vis = hydrometeor_visibility_point_f64(
                rho[j].to_f64(),
                qr[j].to_f64(),
                qi[j].to_f64(),
                qs[j].to_f64(),
                qg[j].to_f64(),
                b_cld,
                &cfg,
                neg_ln_contrast,
            );
            // SAFETY: `out` has length `n` and `j in start..end` lies in a disjoint tile of `0..n`.
            unsafe {
                p_out.write(j, T::from_f64(vis));
            }
        }
    });

    Ok(out)
}

// ---------------------------------------------------------------------------
// 2. Météo-France Precipitation Constants & `DPRECIPS_XFU` (`sudprecips.F90` / `dprecips_xfu.F90`)
// ---------------------------------------------------------------------------

/// Validated runtime constants for Météo-France `TDPRECIPS` (`sudprecips.F90`) and
/// `DPRECIPS_XFU` (`dprecips_xfu.F90`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MeteoFrancePrecipConstants {
    /// Diagnostic reference height `HDPRECIPS` `[m]` (`2.0`).
    pub hdprecips: f64,
    /// Cloud liquid water height threshold `HDCLWC` `[m]` (`100.0`).
    pub hdclwc: f64,
    /// First hail threshold `RDHAIL1` (`8.0`).
    pub rdhail1: f64,
    /// Second hail threshold `RDHAIL2` (`16.0`).
    pub rdhail2: f64,
    /// First rain/precip ratio threshold `RDSEUIL1` (`0.001`).
    pub rdseuil1: f64,
    /// Second rain/precip ratio threshold `RDSEUIL2` (`0.2`).
    pub rdseuil2: f64,
    /// Third rain/precip ratio threshold `RDSEUIL3` (`0.6`).
    pub rdseuil3: f64,
    /// Fourth rain/precip ratio threshold `RDSEUIL4` (`0.8`).
    pub rdseuil4: f64,
    /// Fifth rain/drizzle intensity threshold `RDSEUIL5` `[mm s-1]` (`0.00015`).
    pub rdseuil5: f64,
    /// Cloud liquid water content threshold `RDCLWC` `[kg kg-1]` (`0.00035`).
    pub rdclwc: f64,
    /// Precipitation presence threshold `RPRECSEUIL` `[mm s-1]` (`0.00003`).
    pub rprecseuil: f64,
    /// Height threshold above ground `RHTOP` `[m]` (`4000.0`).
    pub rhtop: f64,
    /// Wet-bulb temperature threshold `RTPW` `[K]` (`273.15`).
    pub rtpw: f64,
    /// Warm layer area threshold `RAWARM` (`400.0`).
    pub rawarm: f64,
    /// Second warm layer area threshold `RAWARM2` (`100.0`).
    pub rawarm2: f64,
    /// Cold layer area threshold `RACOLD` (`4500.0`).
    pub racold: f64,
    /// Second cold layer area threshold `RACOLD2` (`1800.0`).
    pub racold2: f64,
    /// Minimum precipitation step fraction below which non-hail is suppressed (`1.0 / 12.0`).
    pub min_precip_frac: f64,
    /// Fraction threshold below which continuous precip becomes intermittent (`5.0 / 6.0`).
    pub intermittent_frac: f64,
    /// Ordered 11-class precipitation-type severity ranking (`INDPTYPE`, least severe to most severe).
    pub severity_order: [u16; 11],
    /// Hail precipitation-type code exempt from low-frequency trace suppression (`10`).
    pub hail_code: u16,
}

const DEFAULT_PRECIP_CONSTANTS: MeteoFrancePrecipConstants = MeteoFrancePrecipConstants {
    hdprecips: 2.0,
    hdclwc: 100.0,
    rdhail1: 8.0,
    rdhail2: 16.0,
    rdseuil1: 0.001,
    rdseuil2: 0.2,
    rdseuil3: 0.6,
    rdseuil4: 0.8,
    rdseuil5: 0.00015,
    rdclwc: 0.00035,
    rprecseuil: 0.00003,
    rhtop: 4000.0,
    rtpw: 273.15,
    rawarm: 400.0,
    rawarm2: 100.0,
    racold: 4500.0,
    racold2: 1800.0,
    min_precip_frac: DEFAULT_MIN_PRECIP_FRAC,
    intermittent_frac: DEFAULT_INTERMITTENT_FRAC,
    severity_order: DEFAULT_PRECIP_SEVERITY_ORDER,
    hail_code: DEFAULT_PRECIP_HAIL_CODE,
};

impl Default for MeteoFrancePrecipConstants {
    #[inline]
    fn default() -> Self {
        DEFAULT_PRECIP_CONSTANTS
    }
}

impl MeteoFrancePrecipConstants {
    /// Validate all `TDPRECIPS` and `DPRECIPS_XFU` threshold constants.
    pub fn validate(&self) -> Result<()> {
        for (name, val) in [
            ("hdprecips", self.hdprecips),
            ("hdclwc", self.hdclwc),
            ("rhtop", self.rhtop),
            ("rtpw", self.rtpw),
        ] {
            check_pos("MeteoFrancePrecipConstants", name, val)?;
        }
        for (name, val) in [
            ("rdhail1", self.rdhail1),
            ("rdhail2", self.rdhail2),
            ("rdseuil1", self.rdseuil1),
            ("rdseuil2", self.rdseuil2),
            ("rdseuil3", self.rdseuil3),
            ("rdseuil4", self.rdseuil4),
            ("rdseuil5", self.rdseuil5),
            ("rdclwc", self.rdclwc),
            ("rprecseuil", self.rprecseuil),
            ("rawarm", self.rawarm),
            ("rawarm2", self.rawarm2),
            ("racold", self.racold),
            ("racold2", self.racold2),
        ] {
            check_nonneg("MeteoFrancePrecipConstants", name, val)?;
        }
        if self.rdhail1 > self.rdhail2 {
            return Err(FullposError::InvalidArgument(format!(
                "MeteoFrancePrecipConstants requires rdhail1 <= rdhail2, got ({}, {})",
                self.rdhail1, self.rdhail2
            )));
        }
        if !(self.rdseuil1 <= self.rdseuil2
            && self.rdseuil2 <= self.rdseuil3
            && self.rdseuil3 <= self.rdseuil4
            && self.rdseuil4 <= 1.0)
        {
            return Err(FullposError::InvalidArgument(
                "MeteoFrancePrecipConstants requires 0 <= rdseuil1 <= rdseuil2 <= rdseuil3 <= rdseuil4 <= 1".into(),
            ));
        }
        if !self.min_precip_frac.is_finite()
            || !self.intermittent_frac.is_finite()
            || self.min_precip_frac < 0.0
            || self.min_precip_frac > self.intermittent_frac
            || self.intermittent_frac > 1.0
        {
            return Err(FullposError::InvalidArgument(format!(
                "MeteoFrancePrecipConstants requires 0 <= min_precip_frac <= intermittent_frac <= 1, got ({}, {})",
                self.min_precip_frac, self.intermittent_frac
            )));
        }
        if self.hail_code == 0 {
            return Err(FullposError::InvalidArgument(
                "MeteoFrancePrecipConstants.hail_code must be non-zero".into(),
            ));
        }
        for i in 0..self.severity_order.len() {
            let code = self.severity_order[i];
            if code == 0 {
                return Err(FullposError::InvalidArgument(format!(
                    "MeteoFrancePrecipConstants.severity_order[{i}] must be non-zero"
                )));
            }
            for j in (i + 1)..self.severity_order.len() {
                if self.severity_order[j] == code {
                    return Err(FullposError::InvalidArgument(format!(
                        "MeteoFrancePrecipConstants.severity_order contains duplicate code {code}"
                    )));
                }
            }
        }
        Ok(())
    }

    /// Return `true` when every field equals the OpenIFS CY50R1 default bit-for-bit.
    #[inline]
    pub fn is_default(&self) -> bool {
        *self == DEFAULT_PRECIP_CONSTANTS
    }
}

/// Aggregation statistic mode for `DPRECIPS_XFU` (`KSTATS`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum PrecipXfuStat {
    /// `KSTATS = 0`: most frequent precipitation type, breaking ties toward higher severity.
    Frequent = 0,
    /// `KSTATS = 2`: most severe precipitation type present in the window.
    Severe = 2,
}

#[allow(clippy::too_many_arguments)]
#[inline(never)]
fn dprecips_xfu_col_f64<T: FullposFloat>(
    dprecips: &[T],
    ndtprec: usize,
    ncol: usize,
    j: usize,
    stat: PrecipXfuStat,
    min_precip_count: usize,
    intermittent_count: usize,
    severity_order: &[u16; 11],
    hail_code: u16,
) -> f64 {
    let mut counts = [0usize; 11];
    let mut indtot = 0usize;

    for t in 0..ndtprec {
        let v = dprecips[t * ncol + j].to_f64();
        if !v.is_finite() {
            return f64::NAN;
        }
        for (idx, &code) in severity_order.iter().enumerate() {
            if v == f64::from(code) {
                counts[idx] += 1;
                indtot += 1;
                break;
            }
        }
    }

    let mut itype = 0u16;
    match stat {
        PrecipXfuStat::Frequent => {
            let mut inb = 0usize;
            for (idx, &code) in severity_order.iter().enumerate() {
                if counts[idx] >= inb {
                    itype = code;
                    inb = counts[idx];
                }
            }
        }
        PrecipXfuStat::Severe => {
            for (idx, &code) in severity_order.iter().enumerate() {
                if counts[idx] > 0 {
                    itype = code;
                }
            }
        }
    }

    if indtot < min_precip_count && itype != hail_code {
        itype = 0;
    }

    if indtot < intermittent_count {
        itype = match itype {
            1 => 201,
            7 => 207,
            6 => 206,
            5 => 205,
            193 => 213,
            11 => 201,
            other => other,
        };
    }

    f64::from(itype)
}

/// Aggregate `(ndtprec, ncol)` precipitation type diagnostics following OpenIFS CY50R1
/// `DPRECIPS_XFU` with default [`MeteoFrancePrecipConstants`].
pub fn diagnose_dprecips_xfu_batch<T: FullposFloat>(
    dprecips: &[T],
    ndtprec: usize,
    ncol: usize,
    stat: PrecipXfuStat,
    reset: bool,
) -> Result<Vec<T>> {
    diagnose_dprecips_xfu_batch_with_constants(dprecips, ndtprec, ncol, stat, reset, None)
}

/// Aggregate `(ndtprec, ncol)` precipitation type diagnostics following OpenIFS CY50R1
/// `DPRECIPS_XFU` with optional [`MeteoFrancePrecipConstants`].
///
/// Layout is contiguous `(ndtprec, ncol)` (`dprecips[t * ncol + j]`). Any non-finite step
/// in a column propagates `NaN` to that column's output.
pub fn diagnose_dprecips_xfu_batch_with_constants<T: FullposFloat>(
    dprecips: &[T],
    ndtprec: usize,
    ncol: usize,
    stat: PrecipXfuStat,
    reset: bool,
    constants: Option<&MeteoFrancePrecipConstants>,
) -> Result<Vec<T>> {
    let cfg = constants.copied().unwrap_or_default();
    cfg.validate()?;

    if ndtprec == 0 {
        return Err(FullposError::InvalidArgument(
            "diagnose_dprecips_xfu_batch requires ndtprec >= 1, got 0".into(),
        ));
    }
    let expected = ndtprec
        .checked_mul(ncol)
        .ok_or_else(|| FullposError::InvalidArgument("ndtprec * ncol overflows usize".into()))?;
    verify_len("dprecips", dprecips, expected)?;

    let _ = reset;
    let mut out = vec![T::ZERO; ncol];
    if ncol == 0 {
        return Ok(out);
    }

    let min_precip_count = ((ndtprec as f64) * cfg.min_precip_frac).floor() as usize;
    let intermittent_count = ((ndtprec as f64) * cfg.intermittent_frac).floor() as usize;
    let p_out = ColTilePtr::new(&mut out);

    for_each_col_tile_work(ncol, expected, |start, end| {
        for j in start..end {
            let ptype = dprecips_xfu_col_f64(
                dprecips,
                ndtprec,
                ncol,
                j,
                stat,
                min_precip_count,
                intermittent_count,
                &cfg.severity_order,
                cfg.hail_code,
            );
            // SAFETY: `out` has length `ncol` and `j in start..end` lies in a disjoint tile of `0..ncol`.
            unsafe {
                p_out.write(j, T::from_f64(ptype));
            }
        }
    });

    Ok(out)
}

#[cfg(test)]
pub(crate) mod json_util {
    pub(crate) fn json_section<'a>(src: &'a str, key: &str) -> &'a str {
        let needle = format!("\"{key}\":");
        let start = src.find(&needle).unwrap_or_else(|| panic!("missing {key}"));
        &src[start + needle.len()..]
    }

    pub(crate) fn json_i32(section: &str, key: &str) -> i32 {
        let rest = json_section(section, key).trim_start();
        let end = rest
            .find(|c: char| !c.is_ascii_digit() && c != '-')
            .unwrap_or(rest.len());
        rest[..end]
            .parse::<i32>()
            .unwrap_or_else(|e| panic!("failed parsing int for {key}: {e}"))
    }

    pub(crate) fn json_f64(section: &str, key: &str) -> f64 {
        let needle = format!("\"{key}\":");
        let pos = section
            .find(&needle)
            .unwrap_or_else(|| panic!("missing {key}"));
        let rest = section[pos + needle.len()..].trim_start();
        let end = rest
            .find(|c: char| !matches!(c, '0'..='9' | '.' | '-' | '+' | 'e' | 'E'))
            .unwrap_or(rest.len());
        rest[..end].parse::<f64>().unwrap()
    }

    pub(crate) fn json_vec_f64(section: &str, key: &str) -> Vec<f64> {
        let needle = format!("\"{key}\":");
        let pos = section
            .find(&needle)
            .unwrap_or_else(|| panic!("missing {key}"));
        let rest = section[pos + needle.len()..].trim_start();
        assert!(rest.starts_with('['));
        let mut depth = 0usize;
        let mut end = 0usize;
        for (i, ch) in rest.char_indices() {
            match ch {
                '[' => depth += 1,
                ']' => {
                    depth -= 1;
                    if depth == 0 {
                        end = i + 1;
                        break;
                    }
                }
                _ => {}
            }
        }
        rest[..end]
            .split(|c: char| c == '[' || c == ']' || c == ',')
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(|s| s.parse::<f64>().unwrap())
            .collect()
    }

    pub(crate) fn json_vec_i32(section: &str, key: &str) -> Vec<i32> {
        let rest = json_section(section, key).trim_start();
        assert!(rest.starts_with('['), "expected '[' for {key}");
        let end = rest.find(']').expect("closing bracket");
        rest[1..end]
            .split(',')
            .map(|tok| tok.trim().parse::<i32>().expect("i32 element"))
            .collect()
    }

    pub(crate) fn json_vec_bool(section: &str, key: &str) -> Vec<bool> {
        let needle = format!("\"{key}\":");
        let pos = section
            .find(&needle)
            .unwrap_or_else(|| panic!("missing {key}"));
        let rest = section[pos + needle.len()..].trim_start();
        let end = rest.find(']').unwrap();
        rest[1..end]
            .split(',')
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(|s| s == "true")
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::json_util::*;
    use super::*;

    const GOLDEN_JSON: &str =
        include_str!("../../../tests/fixtures/golden/openifs_cy50r1_cloud_precip_v1.json");

    #[test]
    fn visibility_constants_presets_and_validation() {
        let arome = MeteoFranceVisibilityConstants::arome();
        assert!(arome.is_default());
        assert!(arome.validate().is_ok());
        assert_eq!(arome.hvisi, 5.0);
        assert_eq!(arome.coef_im1, 163.9);

        let arpege = MeteoFranceVisibilityConstants::arpege();
        assert!(!arpege.is_default());
        assert!(arpege.validate().is_ok());
        assert_eq!(arpege.hvisi, 10.0);
        assert!(arpege.coef_cm2 < 0.0);

        for bad in [
            MeteoFranceVisibilityConstants {
                hvisi: 0.0,
                ..arome
            },
            MeteoFranceVisibilityConstants {
                coef_cm1: f64::NAN,
                ..arome
            },
            MeteoFranceVisibilityConstants {
                coef_rm1: -0.1,
                ..arome
            },
            MeteoFranceVisibilityConstants {
                coef_rm2: 0.0,
                ..arome
            },
            MeteoFranceVisibilityConstants {
                koschmieder_contrast: 0.0,
                ..arome
            },
            MeteoFranceVisibilityConstants {
                koschmieder_contrast: 1.0,
                ..arome
            },
            MeteoFranceVisibilityConstants {
                visibility_min_m: 1000.0,
                visibility_max_m: 500.0,
                ..arome
            },
            MeteoFranceVisibilityConstants {
                clear_air_beta_km: -1.0,
                ..arome
            },
        ] {
            assert!(bad.validate().is_err());
        }
    }

    #[test]
    fn visibility_stoelinga_warner_zero_clamps_cloud_and_nan() {
        let cfg = MeteoFranceVisibilityConstants::arome();
        let rho = [1.2_f64, 1.2, 1.2, 1.2, 1.2, f64::NAN];
        let qr = [0.0, 1.0e-4, 0.0, 10.0, 0.0, 0.0];
        let qi = [0.0, 0.0, 2.0e-5, 0.0, 0.0, 0.0];
        let qs = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        let qg = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        let cld = [0.0, 0.0, 0.0, 0.0, 15.0, 0.0];

        let vis =
            diagnose_hydrometeor_visibility_batch(&rho, &qr, &qi, &qs, &qg, Some(&cld)).unwrap();
        assert_eq!(vis[0], cfg.visibility_max_m);

        let expected_rain = 1000.0 * (-0.02_f64.ln())
            / (cfg.coef_rm1 * (1000.0_f64 * 1.2 * 1.0e-4).powf(cfg.coef_rm2));
        assert!((vis[1] - expected_rain).abs() < 1.0e-11);

        let expected_ice = 1000.0 * (-0.02_f64.ln()) / (cfg.coef_im1 * (1000.0 * 1.2 * 2.0e-5));
        assert!((vis[2] - expected_ice).abs() < 1.0e-11);

        assert_eq!(vis[3], cfg.visibility_min_m);
        let expected_cld = 1000.0 * (-0.02_f64.ln()) / 15.0;
        assert!((vis[4] - expected_cld).abs() < 1.0e-11);
        assert!(vis[5].is_nan());

        let vis_qr_nan = diagnose_hydrometeor_visibility_batch(
            &[1.2_f64],
            &[f64::NAN],
            &[0.0],
            &[0.0],
            &[0.0],
            None,
        )
        .unwrap();
        assert!(vis_qr_nan[0].is_nan());
    }

    #[test]
    fn precip_constants_validation_and_golden_defaults() {
        let def = MeteoFrancePrecipConstants::default();
        assert!(def.is_default());
        assert!(def.validate().is_ok());

        for bad in [
            MeteoFrancePrecipConstants {
                hdprecips: 0.0,
                ..def
            },
            MeteoFrancePrecipConstants {
                rdhail1: 20.0,
                rdhail2: 10.0,
                ..def
            },
            MeteoFrancePrecipConstants {
                rdseuil2: 0.9,
                rdseuil3: 0.6,
                ..def
            },
            MeteoFrancePrecipConstants {
                min_precip_frac: 0.9,
                intermittent_frac: 0.8,
                ..def
            },
            MeteoFrancePrecipConstants {
                hail_code: 0,
                ..def
            },
            MeteoFrancePrecipConstants {
                severity_order: [0, 1, 7, 8, 9, 5, 6, 193, 10, 12, 3],
                ..def
            },
            MeteoFrancePrecipConstants {
                severity_order: [11, 1, 7, 8, 9, 5, 6, 193, 10, 12, 11],
                ..def
            },
        ] {
            assert!(bad.validate().is_err());
        }

        // Custom severity_order & hail_code sensitivity
        let tie_data = [1.0_f64, 7.0];
        let def_tie = diagnose_dprecips_xfu_batch_with_constants(
            &tie_data,
            2,
            1,
            PrecipXfuStat::Severe,
            true,
            Some(&MeteoFrancePrecipConstants {
                min_precip_frac: 0.0,
                intermittent_frac: 0.0,
                ..def
            }),
        )
        .unwrap();
        let rev_tie = diagnose_dprecips_xfu_batch_with_constants(
            &tie_data,
            2,
            1,
            PrecipXfuStat::Severe,
            true,
            Some(&MeteoFrancePrecipConstants {
                min_precip_frac: 0.0,
                intermittent_frac: 0.0,
                severity_order: [3, 12, 10, 193, 6, 5, 9, 8, 7, 1, 11],
                ..def
            }),
        )
        .unwrap();
        assert_eq!(def_tie[0], 7.0);
        assert_eq!(rev_tie[0], 1.0);

        let hail_data = [
            10.0_f64, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        ];
        let keep_hail = diagnose_dprecips_xfu_batch_with_constants(
            &hail_data,
            24,
            1,
            PrecipXfuStat::Severe,
            true,
            Some(&def),
        )
        .unwrap();
        let drop_hail = diagnose_dprecips_xfu_batch_with_constants(
            &hail_data,
            24,
            1,
            PrecipXfuStat::Severe,
            true,
            Some(&MeteoFrancePrecipConstants {
                hail_code: 99,
                ..def
            }),
        )
        .unwrap();
        assert_eq!(keep_hail[0], 10.0);
        assert_eq!(drop_hail[0], 0.0);

        let vis_sec = json_section(GOLDEN_JSON, "sudvisi_defaults");
        let arome_sec = json_section(vis_sec, "arome");
        let arpege_sec = json_section(vis_sec, "arpege");
        let arome = MeteoFranceVisibilityConstants::arome();
        assert_eq!(arome.hvisi, json_f64(arome_sec, "hvisi"));
        assert_eq!(arome.coef_cm1, json_f64(arome_sec, "coef_cm1"));
        assert_eq!(arome.coef_cm4, json_f64(arome_sec, "coef_cm4"));
        assert_eq!(arome.coef_im1, json_f64(arome_sec, "coef_im1"));
        let arpege = MeteoFranceVisibilityConstants::arpege();
        assert_eq!(arpege.hvisi, json_f64(arpege_sec, "hvisi"));
        assert_eq!(arpege.coef_cm2, json_f64(arpege_sec, "coef_cm2"));
        assert_eq!(arpege.coef_cm3, json_f64(arpege_sec, "coef_cm3"));

        let pr_sec = json_section(GOLDEN_JSON, "sudprecips_defaults");
        assert_eq!(def.hdprecips, json_f64(pr_sec, "hdprecips"));
        assert_eq!(def.rdseuil5, json_f64(pr_sec, "rdseuil5"));
        assert_eq!(def.rtpw, json_f64(pr_sec, "rtpw"));
        assert_eq!(def.racold2, json_f64(pr_sec, "racold2"));
    }

    #[test]
    fn dprecips_xfu_matches_openifs_cy50r1_golden_and_nan() {
        let sec = json_section(GOLDEN_JSON, "dprecips_xfu");
        for sub in ["n12", "n24", "n6"] {
            let sub_sec = json_section(sec, sub);
            let ndtprec = json_f64(sub_sec, "ndtprec") as usize;
            let ncol = json_f64(sub_sec, "ncol") as usize;
            let data = json_vec_f64(sub_sec, "dprecips");
            let freq_ref = json_vec_f64(sub_sec, "frequent_reset");
            let sev_ref = json_vec_f64(sub_sec, "severe_reset");

            let freq_got =
                diagnose_dprecips_xfu_batch(&data, ndtprec, ncol, PrecipXfuStat::Frequent, true)
                    .unwrap();
            let sev_got =
                diagnose_dprecips_xfu_batch(&data, ndtprec, ncol, PrecipXfuStat::Severe, true)
                    .unwrap();
            assert_eq!(
                freq_got, freq_ref,
                "dprecips_xfu frequent mismatch on {sub}"
            );
            assert_eq!(sev_got, sev_ref, "dprecips_xfu severe mismatch on {sub}");

            if sub == "n12" {
                let freq_nr = json_vec_f64(sub_sec, "frequent_noreset");
                let freq_got_nr = diagnose_dprecips_xfu_batch(
                    &data,
                    ndtprec,
                    ncol,
                    PrecipXfuStat::Frequent,
                    false,
                )
                .unwrap();
                assert_eq!(freq_got_nr, freq_nr);
            }
        }

        // NaN propagation + f32 wrapper + shape error checks
        let mut data_nan = vec![1.0_f32; 12 * 2];
        data_nan[7 * 2 + 1] = f32::NAN;
        let out32 =
            diagnose_dprecips_xfu_batch(&data_nan, 12, 2, PrecipXfuStat::Frequent, true).unwrap();
        assert_eq!(out32[0], 1.0_f32);
        assert!(out32[1].is_nan());

        assert!(
            diagnose_dprecips_xfu_batch(&[0.0_f64], 0, 1, PrecipXfuStat::Frequent, true).is_err()
        );
        assert!(
            diagnose_dprecips_xfu_batch(&[0.0_f64], 2, 2, PrecipXfuStat::Frequent, true).is_err()
        );
    }
}
