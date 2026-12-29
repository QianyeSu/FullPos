//! Low-level CAT eddy dissipation rate (`FPEDRD_LL`) and upper-level / PBL
//! vertical eddy diffusivity (`VDFEXCU`) following ECMWF OpenIFS CY50R1.
//!
//! Implements:
//! - `fpedrd_ll.F90`, `suedrd.F90`, `types_fpcat.F90`: height-level low-level CAT EDR
//!   combination and climatological lognormal conversion (`diagnose_low_level_edr_batch`)
//! - `vdfexcu.F90`, `sugwd.F90`: Beljaars / Sandu / Lock eddy diffusivity with
//!   Lagrangian-type long-tail and Monin-Obukhov short-tail stratospheric blending
//!   (`diagnose_eddy_diffusivity_batch*`)

use fullpos_core::thermo::troplev_stability_col_checked;
use fullpos_core::thermo_constants::{
    resolve_custom_thermo, use_default_thermo, CustomThermo, DefaultThermo, ThermoConstSource,
    ThermodynamicConstants,
};
use fullpos_core::{
    clamp_max_nan, clamp_min_nan, clamp_nan, gather_level_major_tile_f64, min_nan, split_col_tiles,
    ColTileMut, FullposError, FullposFloat, Result,
};
use rayon::prelude::*;

use crate::convection::{verify_all_lens, verify_len, verify_nlev_min, NO_LEVEL_U32};
use crate::execution::{adaptive_tile_plan, validate_top_down_fields, VerticalOrder};
use crate::surface_layer::{
    phi_h_stable_raw, phi_h_unstable_raw, phi_m_stable_raw, phi_m_unstable_raw,
    SurfaceLayerConstants, RCDHALF, RCHETA, RCHETB, REPDU2, REPUST, RKAP,
};

// ---------------------------------------------------------------------------
// OpenIFS CY50R1 `suedrd.F90` / `types_fpcat.F90` constants & `LowLevelEdrConfig`
// ---------------------------------------------------------------------------

/// Default `PHLLX` height-level threshold \[m\] for `FPEDRD_LL` (`suedrd.F90`).
pub const DEFAULT_PHLLX_M: f64 = 3010.0;
/// Default `WND` `ZDEL(3)` lognormal intercept (`suedrd.F90`).
pub const DEFAULT_WND_DELTA: f64 = -4.16707385062;
/// Default `WND` `ZRAT(3)` power exponent (`suedrd.F90`).
pub const DEFAULT_WND_RATIO: f64 = 0.904855366681;
/// Default `EDR` `ZDEL(3)` lognormal intercept (`suedrd.F90`).
pub const DEFAULT_EDR_DELTA: f64 = -0.794018002766;
/// Default `EDR` `ZRAT(3)` power exponent (`suedrd.F90`).
pub const DEFAULT_EDR_RATIO: f64 = 0.143149857397;
/// Default `TKE` `ZDEL(3)` lognormal intercept (`suedrd.F90`).
pub const DEFAULT_TKE_DELTA: f64 = -1.45280290972;
/// Default `TKE` `ZRAT(3)` power exponent (`suedrd.F90`).
pub const DEFAULT_TKE_RATIO: f64 = 0.292271551348;
/// Default `EDRDC` `ZDEL(3)` lognormal intercept (`suedrd.F90`).
pub const DEFAULT_EDRDC_DELTA: f64 = 1.39415096046;
/// Default `EDRDC` `ZRAT(3)` power exponent (`suedrd.F90`).
pub const DEFAULT_EDRDC_RATIO: f64 = 1.56254898122;

/// Validated runtime configuration for OpenIFS CY50R1 `FPEDRD_LL` low-level CAT EDR.
///
/// Defaults match `SUEDRD` / `TYPES_FPCAT` in OpenIFS CY50R1 (`PHLLX = 3010 m`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LowLevelEdrConfig {
    /// Maximum post-processing height \[m\] below which low-level CAT indices combine (`PHLLX`, default `3010.0`).
    pub max_height_m: f64,
    /// Wind-speed lognormal intercept `WND%ZDEL(3)` (default `-4.16707385062`).
    pub wnd_delta: f64,
    /// Wind-speed power-law exponent `WND%ZRAT(3)` (default `0.904855366681`).
    pub wnd_ratio: f64,
    /// Include wind-speed index in low-level `EDRDC` (`ANY(WND%LCOMB)`, default `true`).
    pub combine_wind: bool,
    /// Physics EDR lognormal intercept `EDR%ZDEL(3)` (default `-0.794018002766`).
    pub edr_delta: f64,
    /// Physics EDR power-law exponent `EDR%ZRAT(3)` (default `0.143149857397`).
    pub edr_ratio: f64,
    /// Include physics EDR index in low-level `EDRDC` (`ANY(EDR%LCOMB)`, default `true`).
    pub combine_edr: bool,
    /// TKE lognormal intercept `TKE%ZDEL(3)` (default `-1.45280290972`).
    pub tke_delta: f64,
    /// TKE power-law exponent `TKE%ZRAT(3)` (default `0.292271551348`).
    pub tke_ratio: f64,
    /// Include TKE index in low-level `EDRDC` (`ANY(TKE%LCOMB)`, default `true`).
    pub combine_tke: bool,
    /// Final `EDRDC` conversion lognormal intercept `EDRDC%ZDEL(3)` (default `1.39415096046`).
    pub edrdc_delta: f64,
    /// Final `EDRDC` conversion power-law exponent `EDRDC%ZRAT(3)` (default `1.56254898122`).
    pub edrdc_ratio: f64,
    /// Apply final `CONVERTEDR_LL` conversion (`LCONVEDRALL && EDRDC%LCONVEDR`, default `true`).
    pub convert_edrdc: bool,
}

const DEFAULT_LOW_LEVEL_EDR_CONFIG: LowLevelEdrConfig = LowLevelEdrConfig {
    max_height_m: DEFAULT_PHLLX_M,
    wnd_delta: DEFAULT_WND_DELTA,
    wnd_ratio: DEFAULT_WND_RATIO,
    combine_wind: true,
    edr_delta: DEFAULT_EDR_DELTA,
    edr_ratio: DEFAULT_EDR_RATIO,
    combine_edr: true,
    tke_delta: DEFAULT_TKE_DELTA,
    tke_ratio: DEFAULT_TKE_RATIO,
    combine_tke: true,
    edrdc_delta: DEFAULT_EDRDC_DELTA,
    edrdc_ratio: DEFAULT_EDRDC_RATIO,
    convert_edrdc: true,
};

impl Default for LowLevelEdrConfig {
    #[inline]
    fn default() -> Self {
        DEFAULT_LOW_LEVEL_EDR_CONFIG
    }
}

impl LowLevelEdrConfig {
    /// Validate that all height, intercept, and exponent parameters are finite and in bounds.
    pub fn validate(&self) -> Result<()> {
        if !self.max_height_m.is_finite() || self.max_height_m <= 0.0 {
            return Err(FullposError::InvalidArgument(format!(
                "LowLevelEdrConfig.max_height_m must be finite and positive, got {}",
                self.max_height_m
            )));
        }
        for (name, val) in [
            ("wnd_delta", self.wnd_delta),
            ("edr_delta", self.edr_delta),
            ("tke_delta", self.tke_delta),
            ("edrdc_delta", self.edrdc_delta),
        ] {
            if !val.is_finite() || !val.exp().is_finite() {
                return Err(FullposError::InvalidArgument(format!(
                    "LowLevelEdrConfig.{name} must be finite with finite exp({name}), got {val}"
                )));
            }
        }
        for (name, val) in [
            ("wnd_ratio", self.wnd_ratio),
            ("edr_ratio", self.edr_ratio),
            ("tke_ratio", self.tke_ratio),
            ("edrdc_ratio", self.edrdc_ratio),
        ] {
            if !val.is_finite() || val < 0.0 {
                return Err(FullposError::InvalidArgument(format!(
                    "LowLevelEdrConfig.{name} must be finite and non-negative, got {val}"
                )));
            }
        }
        Ok(())
    }

    /// Return `true` when every field equals the OpenIFS CY50R1 default bit-for-bit.
    #[inline]
    pub fn is_default(&self) -> bool {
        *self == DEFAULT_LOW_LEVEL_EDR_CONFIG
    }
}

#[inline(always)]
fn eval_cat_term(raw: f64, scale: f64, ratio: f64) -> f64 {
    if raw.is_nan() {
        f64::NAN
    } else {
        scale * clamp_min_nan(raw, 0.0).powf(ratio)
    }
}

/// Diagnose OpenIFS CY50R1 `FPEDRD_LL` low-level clear-air turbulence EDR (`EDRDC`) [m2/3 s-1].
///
/// All 2D inputs (`wind_speed`, `edr`, `tke`) and the returned vector use `(nlev, ncol)` C-contiguous
/// layout matching `height_levels` `(nlev,)`.
pub fn diagnose_low_level_edr_batch<T: FullposFloat>(
    height_levels: &[f64],
    wind_speed: Option<&[T]>,
    edr: Option<&[T]>,
    tke: Option<&[T]>,
    ncol: usize,
    height_level_mode: bool,
    config: Option<&LowLevelEdrConfig>,
) -> Result<Vec<T>> {
    let nlev = height_levels.len();
    verify_nlev_min("diagnose_low_level_edr_batch", nlev, 1)?;
    for (k, &h) in height_levels.iter().enumerate() {
        if !h.is_finite() {
            return Err(FullposError::InvalidArgument(format!(
                "diagnose_low_level_edr_batch: height_levels[{k}] must be finite, got {h}"
            )));
        }
    }

    let cfg = config.copied().unwrap_or_default();
    cfg.validate()?;

    let n_total = nlev * ncol;
    for (name, opt) in [("wind_speed", wind_speed), ("edr", edr), ("tke", tke)] {
        if let Some(arr) = opt {
            verify_len(name, arr, n_total)?;
        }
    }

    if cfg.combine_wind && wind_speed.is_none() {
        return Err(FullposError::InvalidArgument(
            "diagnose_low_level_edr_batch: wind_speed is required when combine_wind=true"
                .to_string(),
        ));
    }
    if cfg.combine_edr && edr.is_none() {
        return Err(FullposError::InvalidArgument(
            "diagnose_low_level_edr_batch: edr is required when combine_edr=true".to_string(),
        ));
    }
    if cfg.combine_tke && tke.is_none() {
        return Err(FullposError::InvalidArgument(
            "diagnose_low_level_edr_batch: tke is required when combine_tke=true".to_string(),
        ));
    }

    if ncol == 0 {
        return Ok(Vec::new());
    }

    let edrdc_scale = cfg.edrdc_delta.exp();
    let inactive_fill = if cfg.convert_edrdc {
        edrdc_scale * 0.0_f64.powf(cfg.edrdc_ratio)
    } else {
        0.0
    };
    let inactive_fill_t = T::from_f64(inactive_fill);

    let n_active = (cfg.combine_wind as u8) + (cfg.combine_edr as u8) + (cfg.combine_tke as u8);
    if !height_level_mode || n_active == 0 {
        return Ok(vec![inactive_fill_t; n_total]);
    }

    let w_active = if cfg.combine_wind { wind_speed } else { None };
    let e_active = if cfg.combine_edr { edr } else { None };
    let t_active = if cfg.combine_tke { tke } else { None };

    let w_scale = cfg.wnd_delta.exp();
    let e_scale = cfg.edr_delta.exp();
    let t_scale = cfg.tke_delta.exp();
    let denom = f64::from(n_active.max(1));

    let mut out = vec![inactive_fill_t; n_total];
    let (par, tile_cols) = adaptive_tile_plan(ncol, ncol.saturating_mul(nlev));
    let tiles = split_col_tiles(&mut out, nlev, ncol, tile_cols)?;
    let run_tile = |mut tile: ColTileMut<'_, T>| {
        let start = tile.col_start();
        let width = tile.width();
        for (k, &h_m) in height_levels.iter().enumerate() {
            if h_m >= cfg.max_height_m {
                continue;
            }
            let row = k * ncol + start;
            let dst = tile.level_mut(k);
            for lj in 0..width {
                let idx = row + lj;
                let mut comb = 0.0_f64;
                if let Some(w) = w_active {
                    comb += eval_cat_term(w[idx].to_f64(), w_scale, cfg.wnd_ratio);
                }
                if let Some(e) = e_active {
                    comb += eval_cat_term(e[idx].to_f64(), e_scale, cfg.edr_ratio);
                }
                if let Some(t) = t_active {
                    comb += eval_cat_term(t[idx].to_f64(), t_scale, cfg.tke_ratio);
                }
                let avg = comb / denom;
                let final_val = if cfg.convert_edrdc {
                    eval_cat_term(avg, edrdc_scale, cfg.edrdc_ratio)
                } else {
                    avg
                };
                dst[lj] = T::from_f64(final_val);
            }
        }
    };
    if par {
        tiles.into_par_iter().for_each(run_tile);
    } else {
        tiles.into_iter().for_each(run_tile);
    }

    Ok(out)
}

// ---------------------------------------------------------------------------
// OpenIFS CY50R1 `vdfexcu.F90` / `sugwd.F90` constants & kernel
// ---------------------------------------------------------------------------

const ZEPSILON: f64 = 100.0 * f64::EPSILON;
const ZCONS13: f64 = 1.0 / 3.0;

/// Validated runtime constants for OpenIFS CY50R1 `VDFEXCU` upper-level / PBL
/// vertical eddy diffusivity and stratospheric short-tail diffusion.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EddyDiffusivityConstants {
    /// Enable stratospheric diffusivity reduction above tropopause (`LRDIFF_STRATO`, default `true`).
    pub lrdiff_strato: bool,
    /// Stratospheric reduction scheme (`NDIFF_STRATO`: `0` off, `1` taper, `2` short-tail blend; default `2`).
    pub ndiff_strato: u8,
    /// Truncate tropopause pressure `PTROP` / `PTROPUP` to integer Pa (`vdfexcu.F90:188`
    /// `INTEGER(KIND=JPRB)::PTROP` quirk; default `false`).
    pub truncate_ptrop_pa: bool,
    /// Pressure transition width above tropopause \[Pa\] (`TROP_PRESS_DIFF`, default `2000.0`).
    pub trop_press_diff_pa: f64,
    /// Upper-stratospheric transition pressure \[Pa\] (`RDIFF_STRATO_UPPER`, default `1000.0`).
    pub rdiff_strato_upper_pa: f64,
    /// Lower pressure factor for upper-stratospheric transition (`0.8`).
    pub strato_upper_lo_factor: f64,
    /// Upper pressure factor for upper-stratospheric transition (`1.2`).
    pub strato_upper_hi_factor: f64,
    /// Critical Richardson number above which stratospheric reduction activates (`0.25`).
    pub strato_ri_crit: f64,
    /// Minimum scaling factor for `NDIFF_STRATO == 1` (`0.002`).
    pub strato_min_factor: f64,
    /// Asymptotic unstable mixing length `PLAM` \[m\] (default `150.0`).
    pub plam: f64,
    /// Minimum stable free-shear asymptotic mixing length `ZLMIN` \[m\] (default `30.0`).
    pub lmin_m: f64,
    /// Maximum stable boundary-layer asymptotic mixing length \[m\] (default `300.0`).
    pub lmax_stable_m: f64,
    /// Stable PBL asymptotic mixing-length fraction of PBL height (`0.1`).
    pub stable_l_pbl_factor: f64,
    /// Louis-Tiedtke-Geleyn (LTG) stable stability parameter `ZCB` (default `5.0`).
    pub zcb: f64,
    /// LTG stable stability parameter `ZCD` (default `1.0`).
    pub zcd: f64,
    /// Critical bulk Richardson number `ZRICRI` for stable PBL height \[1\] (default `0.25`).
    pub zricri: f64,
    /// Surface-flux top entrainment coefficient `ZENTRSFC` (default `0.2`).
    pub zentrsfc: f64,
    /// Radiative-cooling top entrainment coefficient `ZENTRRAD` (default `0.3`).
    pub zentrrad: f64,
    /// Safety upper bound on diffusivity `K` [m2 s-1] (default `1e6`).
    pub k_max_m2_s: f64,
    /// Small-planet gravity scaling `RPLRG` \[1\] (default `1.0`).
    pub rplrg: f64,
    /// Small-planet radius scaling `RPLDARE` \[1\] (default `1.0`).
    pub rpldare: f64,
    /// `TROPLEV` stability Brunt-Vaisala threshold `N^2` [s-2] (default `2.5e-4`).
    pub troplev_n2_threshold: f64,
    /// `TROPLEV` minimum search pressure \[Pa\] (default `7000.0`).
    pub troplev_p_min_pa: f64,
    /// `TROPLEV` maximum search pressure \[Pa\] (default `50000.0`).
    pub troplev_p_max_pa: f64,
    /// Buoyancy/surface-static-energy security offset `ZEPS` (default `1.0e-10`).
    pub zeps: f64,
    /// Minimum virtual-temperature jump across inversion for entrainment `ZDTV_MIN` \[K\] (default `1.0e-3`).
    pub zdtv_min_k: f64,
    /// Unstable mixed-layer Businger-Dyer heat similarity coefficient (`39.0`).
    pub businger_heat_coeff: f64,
    /// Unstable mixed-layer Businger-Dyer momentum similarity coefficient (`15.0`).
    pub businger_mom_coeff: f64,
    /// Stratocumulus decoupling sensible heat flux threshold [W m-2] (`-0.1`).
    pub cloud_shf_threshold: f64,
    /// Stratocumulus decoupling SHF/LHF threshold ratio (`0.25`).
    pub cloud_shf_lhf_ratio: f64,
    /// Stratocumulus cloud-top cooling diffusivity scaling factor (`0.85`).
    pub sc_k_factor: f64,
}

const DEFAULT_EDDY_CONSTANTS: EddyDiffusivityConstants = EddyDiffusivityConstants {
    lrdiff_strato: true,
    ndiff_strato: 2,
    truncate_ptrop_pa: false,
    trop_press_diff_pa: 2000.0,
    rdiff_strato_upper_pa: 1000.0,
    strato_upper_lo_factor: 0.8,
    strato_upper_hi_factor: 1.2,
    strato_ri_crit: 0.25,
    strato_min_factor: 0.002,
    plam: 150.0,
    lmin_m: 30.0,
    lmax_stable_m: 300.0,
    stable_l_pbl_factor: 0.1,
    zcb: 5.0,
    zcd: 1.0,
    zricri: 0.25,
    zentrsfc: 0.2,
    zentrrad: 0.3,
    k_max_m2_s: 1.0e6,
    rplrg: 1.0,
    rpldare: 1.0,
    troplev_n2_threshold: 2.5e-4,
    troplev_p_min_pa: 7000.0,
    troplev_p_max_pa: 50_000.0,
    zeps: 1.0e-10,
    zdtv_min_k: 1.0e-3,
    businger_heat_coeff: 39.0,
    businger_mom_coeff: 15.0,
    cloud_shf_threshold: -0.1,
    cloud_shf_lhf_ratio: 0.25,
    sc_k_factor: 0.85,
};

impl Default for EddyDiffusivityConstants {
    #[inline]
    fn default() -> Self {
        DEFAULT_EDDY_CONSTANTS
    }
}

impl EddyDiffusivityConstants {
    /// Validate that all diffusivity and stratospheric parameters are finite and within bounds.
    pub fn validate(&self) -> Result<()> {
        if self.ndiff_strato > 2 {
            return Err(FullposError::InvalidArgument(format!(
                "EddyDiffusivityConstants.ndiff_strato must be 0, 1, or 2, got {}",
                self.ndiff_strato
            )));
        }
        for (name, val) in [
            ("trop_press_diff_pa", self.trop_press_diff_pa),
            ("plam", self.plam),
            ("lmin_m", self.lmin_m),
            ("lmax_stable_m", self.lmax_stable_m),
            ("stable_l_pbl_factor", self.stable_l_pbl_factor),
            ("zricri", self.zricri),
            ("k_max_m2_s", self.k_max_m2_s),
            ("rplrg", self.rplrg),
            ("rpldare", self.rpldare),
            ("troplev_n2_threshold", self.troplev_n2_threshold),
            ("troplev_p_min_pa", self.troplev_p_min_pa),
            ("troplev_p_max_pa", self.troplev_p_max_pa),
            ("zeps", self.zeps),
            ("zdtv_min_k", self.zdtv_min_k),
            ("businger_heat_coeff", self.businger_heat_coeff),
            ("businger_mom_coeff", self.businger_mom_coeff),
            ("sc_k_factor", self.sc_k_factor),
        ] {
            if !val.is_finite() || val <= 0.0 {
                return Err(FullposError::InvalidArgument(format!(
                    "EddyDiffusivityConstants.{name} must be finite and positive, got {val}"
                )));
            }
        }
        for (name, val) in [
            ("rdiff_strato_upper_pa", self.rdiff_strato_upper_pa),
            ("strato_upper_lo_factor", self.strato_upper_lo_factor),
            ("strato_ri_crit", self.strato_ri_crit),
            ("zcb", self.zcb),
            ("zcd", self.zcd),
            ("zentrsfc", self.zentrsfc),
            ("zentrrad", self.zentrrad),
            ("cloud_shf_lhf_ratio", self.cloud_shf_lhf_ratio),
        ] {
            if !val.is_finite() || val < 0.0 {
                return Err(FullposError::InvalidArgument(format!(
                    "EddyDiffusivityConstants.{name} must be finite and non-negative, got {val}"
                )));
            }
        }
        if !self.cloud_shf_threshold.is_finite() {
            return Err(FullposError::InvalidArgument(format!(
                "EddyDiffusivityConstants.cloud_shf_threshold must be finite, got {}",
                self.cloud_shf_threshold
            )));
        }
        if !self.strato_upper_hi_factor.is_finite()
            || self.strato_upper_hi_factor <= self.strato_upper_lo_factor
        {
            return Err(FullposError::InvalidArgument(format!(
                "EddyDiffusivityConstants.strato_upper_hi_factor ({}) must be finite and > strato_upper_lo_factor ({})",
                self.strato_upper_hi_factor, self.strato_upper_lo_factor
            )));
        }
        if !self.strato_min_factor.is_finite() || !(0.0..=1.0).contains(&self.strato_min_factor) {
            return Err(FullposError::InvalidArgument(format!(
                "EddyDiffusivityConstants.strato_min_factor must be in [0.0, 1.0], got {}",
                self.strato_min_factor
            )));
        }
        if self.troplev_p_max_pa <= self.troplev_p_min_pa {
            return Err(FullposError::InvalidArgument(format!(
                "EddyDiffusivityConstants.troplev_p_max_pa ({}) must be > troplev_p_min_pa ({})",
                self.troplev_p_max_pa, self.troplev_p_min_pa
            )));
        }
        Ok(())
    }

    /// Return `true` when every field equals the OpenIFS CY50R1 default bit-for-bit.
    #[inline]
    pub fn is_default(&self) -> bool {
        *self == DEFAULT_EDDY_CONSTANTS
    }
}

/// Batch output of OpenIFS CY50R1 `VDFEXCU` vertical eddy diffusivity diagnostics.
#[derive(Debug, Clone, PartialEq)]
pub struct EddyDiffusivityBatch<T> {
    /// Turbulent diffusivity for momentum `PKM` [m2 s-1], shape `(nlev, ncol)` (row `nlev - 1` is `0.0`).
    pub km: Vec<T>,
    /// Turbulent diffusivity for heat `PKH` [m2 s-1], shape `(nlev, ncol)` (row `nlev - 1` is `0.0`).
    pub kh: Vec<T>,
    /// Scaled momentum exchange coefficient `PCFM` [kg m-2 s-1], shape `(nlev, ncol)` (row `nlev - 1` is `0.0`).
    pub cfm: Vec<T>,
    /// Scaled heat exchange coefficient `PCFH` [kg m-2 s-1], shape `(nlev, ncol)` (row `nlev - 1` is `0.0`).
    pub cfh: Vec<T>,
    /// 1-based `TROPLEV` stability tropopause level index `IKLEVTROP`, shape `(ncol,)`.
    pub k_trop: Vec<i32>,
}

impl<T> Default for EddyDiffusivityBatch<T> {
    #[inline]
    fn default() -> Self {
        Self {
            km: Vec::new(),
            kh: Vec::new(),
            cfm: Vec::new(),
            cfh: Vec::new(),
            k_trop: Vec::new(),
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct SurfaceParams {
    rkap: f64,
    repdu2: f64,
    repust: f64,
    rcdhalf: f64,
    rcheta: f64,
    rchetb: f64,
}

impl SurfaceParams {
    fn from_opt(surface_constants: Option<&SurfaceLayerConstants>) -> Result<Self> {
        if let Some(sc) = surface_constants {
            sc.validate()?;
            Ok(Self {
                rkap: sc.kappa,
                repdu2: sc.repdu2,
                repust: sc.repust,
                rcdhalf: sc.rcdhalf,
                rcheta: sc.rcheta,
                rchetb: sc.rchetb,
            })
        } else {
            Ok(Self {
                rkap: RKAP,
                repdu2: REPDU2,
                repust: REPUST,
                rcdhalf: RCDHALF,
                rcheta: RCHETA,
                rchetb: RCHETB,
            })
        }
    }
}

const EXCU_MICRO_TILE_COLS: usize = 128;

struct ExcuMicroTileScratch {
    u: Vec<f64>,
    v: Vec<f64>,
    t: Vec<f64>,
    q: Vec<f64>,
    p_full: Vec<f64>,
    geom_full: Vec<f64>,
    cptgz: Vec<f64>,
    phr_lw: Vec<f64>,
    phr_sw: Vec<f64>,
    pri: Vec<f64>,
    p_half: Vec<f64>,
    geom_half: Vec<f64>,
    km: Vec<f64>,
    kh: Vec<f64>,
    cfm: Vec<f64>,
    cfh: Vec<f64>,
}

impl ExcuMicroTileScratch {
    fn new(micro_cols: usize, nlev: usize, has_lw: bool, has_sw: bool, has_pri: bool) -> Self {
        let nf = micro_cols * nlev;
        let nh = micro_cols * (nlev + 1);
        Self {
            u: vec![0.0; nf],
            v: vec![0.0; nf],
            t: vec![0.0; nf],
            q: vec![0.0; nf],
            p_full: vec![0.0; nf],
            geom_full: vec![0.0; nf],
            cptgz: vec![0.0; nf],
            phr_lw: if has_lw { vec![0.0; nf] } else { Vec::new() },
            phr_sw: if has_sw { vec![0.0; nf] } else { Vec::new() },
            pri: if has_pri { vec![0.0; nf] } else { Vec::new() },
            p_half: vec![0.0; nh],
            geom_half: vec![0.0; nh],
            km: vec![0.0; nf],
            kh: vec![0.0; nf],
            cfm: vec![0.0; nf],
            cfh: vec![0.0; nf],
        }
    }
}

#[inline(always)]
fn eval_strato_zra(ph: f64, ptrop: f64, ptropup: f64, ed: &EddyDiffusivityConstants) -> f64 {
    if !ph.is_finite() || !ptrop.is_finite() || !ptropup.is_finite() {
        return f64::NAN;
    }
    if ed.ndiff_strato == 1 {
        if ph >= ptrop {
            1.0
        } else if ph >= ptropup {
            let d = ph - ptropup;
            (d * d) / (ed.trop_press_diff_pa * ed.trop_press_diff_pa)
        } else {
            ed.strato_min_factor
        }
    } else if ph >= ptrop {
        1.0
    } else if ph >= ptropup {
        let d = ph - ptropup;
        (d * d) / (ed.trop_press_diff_pa * ed.trop_press_diff_pa)
    } else if ph > ed.strato_upper_hi_factor * ed.rdiff_strato_upper_pa {
        0.0
    } else if ph > ed.strato_upper_lo_factor * ed.rdiff_strato_upper_pa {
        let hi_p = ed.strato_upper_hi_factor * ed.rdiff_strato_upper_pa;
        let d = ph - hi_p;
        let span =
            (ed.strato_upper_hi_factor - ed.strato_upper_lo_factor) * ed.rdiff_strato_upper_pa;
        (d * d) / (span * span)
    } else {
        1.0
    }
}

#[allow(clippy::too_many_arguments)]
fn run_vdfexcu_with_tc<C: ThermoConstSource, T: FullposFloat>(
    u: &[T],
    v: &[T],
    t: &[T],
    q: &[T],
    p_full: &[T],
    geom_full: &[T],
    cptgz: &[T],
    phr_lw: Option<&[T]>,
    phr_sw: Option<&[T]>,
    pri: Option<&[T]>,
    p_half: &[T],
    geom_half: &[T],
    z0m: &[T],
    kmfl: &[T],
    khfl: &[T],
    kqfl: &[T],
    khvfl: &[T],
    k_inv: &[u32],
    k_cbase: &[u32],
    k_ctop: &[u32],
    pbl_type: &[u8],
    nlev: usize,
    ncol: usize,
    tc: C,
    sfc: SurfaceParams,
    ed: EddyDiffusivityConstants,
) -> Result<EddyDiffusivityBatch<T>> {
    let n_full = nlev * ncol;
    let mut out = EddyDiffusivityBatch {
        km: vec![T::ZERO; n_full],
        kh: vec![T::ZERO; n_full],
        cfm: vec![T::ZERO; n_full],
        cfh: vec![T::ZERO; n_full],
        k_trop: vec![0_i32; ncol],
    };

    struct VdfexcuTile<'a, T> {
        km: ColTileMut<'a, T>,
        kh: ColTileMut<'a, T>,
        cfm: ColTileMut<'a, T>,
        cfh: ColTileMut<'a, T>,
        k_trop: &'a mut [i32],
    }

    let rd = tc.rd();
    let rg = tc.g();
    let cpd = tc.cp_dry();
    let retv = tc.retv();
    let rlvtt = tc.lv();
    let rkappa = tc.rkappa();
    let zrg = 1.0 / rg;
    let zrcpd = 1.0 / cpd;
    let rkap = sfc.rkap;
    let repdu2 = sfc.repdu2;
    let repust = sfc.repust;
    let rcdhalf = sfc.rcdhalf;
    let rcheta = sfc.rcheta;
    let rchetb = sfc.rchetb;
    let zeps = ed.zeps;
    let zdtv_min_k = ed.zdtv_min_k;

    let (par, tile_cols) = adaptive_tile_plan(ncol, ncol.saturating_mul(nlev));
    let tiles: Vec<VdfexcuTile<'_, T>> = split_col_tiles(&mut out.km, nlev, ncol, tile_cols)?
        .into_iter()
        .zip(split_col_tiles(&mut out.kh, nlev, ncol, tile_cols)?)
        .zip(split_col_tiles(&mut out.cfm, nlev, ncol, tile_cols)?)
        .zip(split_col_tiles(&mut out.cfh, nlev, ncol, tile_cols)?)
        .zip(out.k_trop.chunks_mut(tile_cols))
        .map(|((((km, kh), cfm), cfh), k_trop)| VdfexcuTile {
            km,
            kh,
            cfm,
            cfh,
            k_trop,
        })
        .collect();

    let max_micro_cap = ncol.min(tile_cols).min(EXCU_MICRO_TILE_COLS);
    let nh = nlev + 1;
    let run_tile = |mt: &mut ExcuMicroTileScratch, mut tile: VdfexcuTile<'_, T>| {
        let start = tile.km.col_start();
        let width = tile.km.width();
        let micro_cap = width.min(max_micro_cap);
        let mut sub_off = 0usize;
        while sub_off < width {
            let sub_w = (width - sub_off).min(micro_cap);
            let col_off = start + sub_off;
            gather_level_major_tile_f64(u, nlev, ncol, col_off, sub_w, &mut mt.u);
            gather_level_major_tile_f64(v, nlev, ncol, col_off, sub_w, &mut mt.v);
            gather_level_major_tile_f64(t, nlev, ncol, col_off, sub_w, &mut mt.t);
            gather_level_major_tile_f64(q, nlev, ncol, col_off, sub_w, &mut mt.q);
            gather_level_major_tile_f64(p_full, nlev, ncol, col_off, sub_w, &mut mt.p_full);
            gather_level_major_tile_f64(geom_full, nlev, ncol, col_off, sub_w, &mut mt.geom_full);
            gather_level_major_tile_f64(cptgz, nlev, ncol, col_off, sub_w, &mut mt.cptgz);
            if let Some(lw) = phr_lw {
                gather_level_major_tile_f64(lw, nlev, ncol, col_off, sub_w, &mut mt.phr_lw);
            }
            if let Some(sw) = phr_sw {
                gather_level_major_tile_f64(sw, nlev, ncol, col_off, sub_w, &mut mt.phr_sw);
            }
            if let Some(pri_arr) = pri {
                gather_level_major_tile_f64(pri_arr, nlev, ncol, col_off, sub_w, &mut mt.pri);
            }
            gather_level_major_tile_f64(p_half, nh, ncol, col_off, sub_w, &mut mt.p_half);
            gather_level_major_tile_f64(geom_half, nh, ncol, col_off, sub_w, &mut mt.geom_half);

            for mj in 0..sub_w {
                let lj = sub_off + mj;
                let j = col_off + mj;
                let f0 = mj * nlev;
                let f1 = f0 + nlev;
                let h0 = mj * nh;
                let h1 = h0 + nh;

                let u_col = &mt.u[f0..f1];
                let v_col = &mt.v[f0..f1];
                let t_col = &mt.t[f0..f1];
                let q_col = &mt.q[f0..f1];
                let pf_col = &mt.p_full[f0..f1];
                let gf_col = &mt.geom_full[f0..f1];
                let cptgz_col = &mt.cptgz[f0..f1];
                let lw_col = if phr_lw.is_some() {
                    Some(&mt.phr_lw[f0..f1])
                } else {
                    None
                };
                let sw_col = if phr_sw.is_some() {
                    Some(&mt.phr_sw[f0..f1])
                } else {
                    None
                };
                let pri_col = if pri.is_some() {
                    Some(&mt.pri[f0..f1])
                } else {
                    None
                };
                let ph_col = &mt.p_half[h0..h1];
                let gh_col = &mt.geom_half[h0..h1];

                let km_out = &mut mt.km[f0..f1];
                let kh_out = &mut mt.kh[f0..f1];
                let cfm_out = &mut mt.cfm[f0..f1];
                let cfh_out = &mut mt.cfh[f0..f1];

                let pbl_type_j = pbl_type[j];
                let k_inv_j = k_inv[j];
                let has_inv = k_inv_j != NO_LEVEL_U32;
                let iinv = k_inv_j as usize;
                let valid_inv = has_inv && iinv < (nlev - 1);
                let k_cb = k_cbase[j];
                let k_ct = k_ctop[j];

                let zust = clamp_min_nan(clamp_min_nan(kmfl[j].to_f64(), 0.0).sqrt(), repust);
                let khvfl_j = khvfl[j].to_f64();
                let mut zl = 1.0_f64;
                if khvfl_j.is_nan() {
                    zl = f64::NAN;
                } else if khvfl_j < 0.0 {
                    let t_bot = t_col[nlev - 1];
                    zl = (zust * zust * zust) * t_bot / (rkap * rg * (khvfl_j - zeps));
                    zl = clamp_min_nan(zl.abs(), ZEPSILON).copysign(zl);
                }

                // Stratocumulus cloud-top radiative flux jump [K m s-1] (`KPBLTYPE == 2`).
                let mut zdradflx = 0.0_f64;
                if has_inv && pbl_type_j == 2 && iinv >= 2 && iinv <= nlev {
                    let rad_cur =
                        lw_col.map_or(0.0, |a| a[iinv - 1]) + sw_col.map_or(0.0, |a| a[iinv - 1]);
                    let rad_above =
                        lw_col.map_or(0.0, |a| a[iinv - 2]) + sw_col.map_or(0.0, |a| a[iinv - 2]);
                    let dgeoh = gh_col[iinv - 1] - gh_col[iinv];
                    zdradflx =
                        clamp_min_nan(-min_nan(rad_cur, rad_above) * dgeoh * zrg / ed.rpldare, 0.0);
                }

                // Stable boundary layer height (`ZPBLHEIGHT`) for `PKHVFL > 0`.
                let mut zpblheight = if khvfl_j.is_nan() { f64::NAN } else { 0.0_f64 };
                if khvfl_j > 0.0 {
                    let g_bot = gf_col[nlev - 1];
                    let zsvbot =
                        cpd * t_col[nlev - 1] * (1.0 + retv * q_col[nlev - 1]) + g_bot + zeps;
                    let mut zrib = 0.0_f64;
                    for k in (0..(nlev - 1)).rev() {
                        let g_k = gf_col[k];
                        let zsv = cpd * t_col[k] * (1.0 + retv * q_col[k]) + g_k;
                        let uk = u_col[k];
                        let vk = v_col[k];
                        let zdu2 = clamp_min_nan(uk * uk + vk * vk, repdu2);
                        let zdroro = (zsv - zsvbot) / (zsv - g_k);
                        let zrilev = (g_k - g_bot) * zdroro / zdu2;
                        if zrilev.is_nan() || zrib.is_nan() || g_k.is_nan() || g_bot.is_nan() {
                            zpblheight = f64::NAN;
                            break;
                        }
                        if zrilev > ed.zricri {
                            let g_below = gf_col[k + 1];
                            zpblheight = ((zrilev - ed.zricri) * g_below
                                + (ed.zricri - zrib) * g_k)
                                / ((zrilev - zrib) * rg);
                            break;
                        }
                        zrib = zrilev;
                    }
                }

                let (k_trop_1idx, trop_nan) = match troplev_stability_col_checked(
                    t_col,
                    pf_col,
                    rd,
                    rg,
                    rkappa,
                    ed.troplev_n2_threshold,
                    ed.troplev_p_min_pa,
                    ed.troplev_p_max_pa,
                ) {
                    Ok(k) => (k.clamp(1, nlev), false),
                    Err(k_nan) => (k_nan.clamp(1, nlev), true),
                };
                tile.k_trop[lj] = k_trop_1idx as i32;

                let ptrop_raw = if trop_nan {
                    f64::NAN
                } else {
                    pf_col[k_trop_1idx - 1]
                };
                let (ptrop, ptropup) = if ed.truncate_ptrop_pa {
                    let pt = ptrop_raw.trunc();
                    (pt, (pt - ed.trop_press_diff_pa).trunc())
                } else {
                    (ptrop_raw, ptrop_raw - ed.trop_press_diff_pa)
                };

                let z0m_j = z0m[j].to_f64();
                let shf = cpd * khfl[j].to_f64();
                let lhf = rlvtt * kqfl[j].to_f64();
                let zml = if has_inv && iinv < nlev {
                    gh_col[iinv] * zrg
                } else {
                    0.0
                };

                for k in (0..(nlev - 1)).rev() {
                    let g0 = gf_col[k];
                    let g1 = gf_col[k + 1];
                    let zmgeom = g0 - g1;
                    let du = u_col[k] - u_col[k + 1];
                    let dv = v_col[k] - v_col[k + 1];
                    let zdu2 = clamp_min_nan(du * du + dv * dv, repdu2);
                    let zdudz = zdu2.sqrt() / zmgeom * rg;

                    let q0 = q_col[k];
                    let q1 = q_col[k + 1];
                    let t0 = t_col[k];
                    let t1 = t_col[k + 1];

                    let zri = if let Some(pri_c) = pri_col {
                        pri_c[k]
                    } else {
                        let c0 = cptgz_col[k];
                        let c1 = cptgz_col[k + 1];
                        let zdroro = 2.0 * (c0 - c1) / (c0 + c1 - g0 - g1) + retv * (q0 - q1);
                        zmgeom * zdroro / zdu2
                    };

                    let zzh = 0.5 * zrg * (g0 + g1) + z0m_j;

                    let (mut pcfm, mut pcfh, pcfmst, pcfhst) = if zri.is_nan() {
                        (f64::NAN, f64::NAN, f64::NAN, f64::NAN)
                    } else if zri > 0.0 {
                        let mut zklent = if zpblheight.is_nan() || g0.is_nan() {
                            f64::NAN
                        } else if g0 * zrg <= zpblheight {
                            clamp_nan(
                                ed.stable_l_pbl_factor * zpblheight * ed.rplrg,
                                ed.lmin_m,
                                ed.lmax_stable_m,
                            )
                        } else {
                            ed.lmin_m
                        };
                        zklent /= ed.rplrg;
                        let zklen2 = rkap * zzh * zklent / (rkap * zzh + zklent);
                        let zklen2_sq = zklen2 * zklen2;
                        let zscf = (1.0 + ed.zcd * zri).sqrt();
                        let zifltgm = 1.0 / (1.0 + 2.0 * ed.zcb * zri / zscf);
                        let zifltgh = 1.0 / (1.0 + 2.0 * ed.zcb * zri * zscf);
                        let cm = zdudz * zklen2_sq * zifltgm;
                        let ch = zdudz * zklen2_sq * zifltgh;

                        let zphim = phi_m_stable_raw(zri, rcheta);
                        let zphih = phi_h_stable_raw(zri, rchetb);
                        let zifmom = 1.0 / (zphim * zphim);
                        let zifmoh = 1.0 / (zphim * zphih);
                        let cmst = zdudz * zklen2_sq * zifmom;
                        let chst = zdudz * zklen2_sq * zifmoh;
                        (cm, ch, cmst, chst)
                    } else {
                        let zklent = ed.plam;
                        let zklen2 = rkap * zzh * zklent / (rkap * zzh + zklent);
                        let zklen2_sq = zklen2 * zklen2;
                        let zphim = phi_m_unstable_raw(zri, rcdhalf);
                        let zphih = phi_h_unstable_raw(zri, rcdhalf);
                        let zifmom = 1.0 / (zphim * zphim);
                        let zifmoh = 1.0 / (zphim * zphih);
                        (
                            zdudz * zklen2_sq * zifmom,
                            zdudz * zklen2_sq * zifmoh,
                            0.0,
                            0.0,
                        )
                    };

                    // Mixed layer parametrization (Fortran `JK = k + 1 > IINV && IINV < KLEV - 1`).
                    if valid_inv && (k + 1) > iinv {
                        let zz = gh_col[k + 1] * zrg;
                        let zdh = zz / clamp_min_nan(zml, ZEPSILON);
                        let zdl = zz / zl;
                        let base_h = 1.0 - ed.businger_heat_coeff * zdl;
                        let base_m = 1.0 - ed.businger_mom_coeff * zdl;

                        let omz = 1.0 - zdh;
                        let omz2 = omz * omz;
                        let mut zznorm = zz * omz2;
                        if pbl_type_j >= 2
                            && k_cb != NO_LEVEL_U32
                            && k_ct != NO_LEVEL_U32
                            && k_cb > k_ct + 1
                            && shf < ed.cloud_shf_threshold
                            && -shf < -ed.cloud_shf_lhf_ratio * lhf
                        {
                            let zdh_cb = clamp_max_nan(
                                zz / clamp_min_nan(gh_col[k_cb as usize] * zrg, ZEPSILON),
                                1.0,
                            );
                            let omcb = 1.0 - zdh_cb;
                            zznorm = zz * omz2 * omz2 + zz * omcb * omcb;
                        }

                        pcfh = if base_h > 0.0 {
                            rkap / base_h.powf(-ZCONS13) * zust * zznorm
                        } else if base_h.is_nan() || zust.is_nan() || zznorm.is_nan() {
                            f64::NAN
                        } else {
                            // OpenIFS CY50R1 `vdfexcu.F90:463,530`: finite inputs with `PKHVFL >= 0`
                            // (`ZL = 1`) in `JK > IINV` yield domain-negative `(1 - 39*ZDL)**(-1/3)`
                            // which Fortran `MIN(PCFH, RKMAX)` caps to `k_max_m2_s`. Preserve exact
                            // finite-input Fortran parity while strictly propagating genuine input NaNs.
                            ed.k_max_m2_s
                        };
                        pcfm = if base_m > 0.0 {
                            rkap / base_m.powf(-ZCONS13) * zust * zznorm
                        } else if base_m.is_nan() || zust.is_nan() || zznorm.is_nan() {
                            f64::NAN
                        } else {
                            ed.k_max_m2_s
                        };

                        if pbl_type_j == 2 && zml > 0.0 {
                            let zvsc = (rg / t0 * zml * zdradflx).powf(ZCONS13);
                            let zkcld = ed.sc_k_factor * rkap * zvsc * (zz * zz) / zml
                                * clamp_min_nan(1.0 - zz / zml, 0.0).sqrt();
                            pcfh += zkcld;
                            pcfm += zkcld;
                        }
                    }

                    // Entrainment at inversion interface (`JK = k + 1 == IINV`).
                    if valid_inv && (k + 1) == iinv && k > 0 {
                        let mut zwtventr = -ed.zentrsfc * khvfl_j;
                        if pbl_type_j == 2 {
                            zwtventr += ed.zentrrad * zdradflx;
                        }
                        zwtventr = clamp_min_nan(zwtventr, 0.0);

                        let zdtv = (cptgz_col[k - 1] - cptgz_col[k]) * zrcpd
                            + retv * 0.5 * (q_col[k - 1] - q0) * (t0 + t_col[k - 1]);

                        let zkh = if !zwtventr.is_finite() || !zdtv.is_finite() {
                            f64::NAN
                        } else if zdtv > zdtv_min_k {
                            zwtventr * (gf_col[k - 1] - g0) * zrg / zdtv
                        } else {
                            0.0
                        };
                        pcfh = zkh;
                        pcfm = zkh;
                    }

                    pcfh = clamp_max_nan(pcfh, ed.k_max_m2_s);
                    pcfm = clamp_max_nan(pcfm, ed.k_max_m2_s);

                    let ph = ph_col[k + 1];
                    if ed.lrdiff_strato && ed.ndiff_strato != 0 && zri > ed.strato_ri_crit {
                        let zra = eval_strato_zra(ph, ptrop, ptropup, &ed);
                        if ed.ndiff_strato == 1 {
                            pcfh *= zra;
                            pcfm *= zra;
                        } else {
                            let zra_c = clamp_nan(zra, 0.0, 1.0);
                            pcfh = pcfh * zra_c + pcfhst * (1.0 - zra_c);
                            pcfm = pcfm * zra_c + pcfmst * (1.0 - zra_c);
                        }
                    }

                    let pkh = pcfh * ed.rpldare;
                    let pkm = pcfm * ed.rpldare;
                    let zcfnc1 = rg * ph
                        / (0.5 * rd * zmgeom * (t0 * (1.0 + retv * q0) + t1 * (1.0 + retv * q1)));
                    let scaled_cfh = pcfh * zcfnc1 * ed.rpldare;
                    let scaled_cfm = pcfm * zcfnc1 * ed.rpldare;

                    kh_out[k] = pkh;
                    km_out[k] = pkm;
                    cfh_out[k] = scaled_cfh;
                    cfm_out[k] = scaled_cfm;
                }
            }

            tile.kh.scatter_tile_f64(sub_off, sub_w, &mt.kh);
            tile.km.scatter_tile_f64(sub_off, sub_w, &mt.km);
            tile.cfh.scatter_tile_f64(sub_off, sub_w, &mt.cfh);
            tile.cfm.scatter_tile_f64(sub_off, sub_w, &mt.cfm);
            sub_off += sub_w;
        }
    };
    if par {
        let scratch_pool = fullpos_core::streaming::ScratchPool::for_active_threads();
        tiles.into_par_iter().for_each_init(
            || {
                scratch_pool.checkout(|| {
                    ExcuMicroTileScratch::new(
                        max_micro_cap,
                        nlev,
                        phr_lw.is_some(),
                        phr_sw.is_some(),
                        pri.is_some(),
                    )
                })
            },
            |mt, tile| run_tile(mt, tile),
        );
    } else {
        let mut mt = ExcuMicroTileScratch::new(
            max_micro_cap,
            nlev,
            phr_lw.is_some(),
            phr_sw.is_some(),
            pri.is_some(),
        );
        for tile in tiles {
            run_tile(&mut mt, tile);
        }
    }

    Ok(out)
}

/// Diagnose OpenIFS CY50R1 `VDFEXCU` upper-level and boundary-layer vertical eddy diffusivity
/// (`km`, `kh`, `cfm`, `cfh`, `k_trop`) with custom constants.
///
/// Full-level arrays `(u, v, t, q, p_full, geom_full, cptgz, optional phr_lw/phr_sw/pri)` have
/// shape `(nlev, ncol)` C-contiguous top-down; half-level arrays `(p_half, geom_half)` have
/// shape `(nlev + 1, ncol)`; surface arrays `(z0m, kmfl, khfl, kqfl, khvfl, optional zinv, k_inv,
/// k_cbase, k_ctop, pbl_type)` have shape `(ncol,)`. Level indices (`k_inv`, `k_cbase`, `k_ctop`)
/// follow `fullpos-physics` 0-based convention matching `diagnose_edmf_pbl_batch` (`NO_LEVEL_U32`
/// when absent), while `k_trop` in the returned [`EddyDiffusivityBatch`] is 1-based (`TROPLEV`).
#[allow(clippy::too_many_arguments)]
pub fn diagnose_eddy_diffusivity_batch_with_constants<T: FullposFloat>(
    u: &[T],
    v: &[T],
    t: &[T],
    q: &[T],
    p_full: &[T],
    geom_full: &[T],
    cptgz: &[T],
    phr_lw: Option<&[T]>,
    phr_sw: Option<&[T]>,
    pri: Option<&[T]>,
    p_half: &[T],
    geom_half: &[T],
    z0m: &[T],
    kmfl: &[T],
    khfl: &[T],
    kqfl: &[T],
    khvfl: &[T],
    zinv: Option<&[T]>,
    k_inv: &[u32],
    k_cbase: &[u32],
    k_ctop: &[u32],
    pbl_type: &[u8],
    nlev: usize,
    ncol: usize,
    eddy_constants: Option<&EddyDiffusivityConstants>,
    surface_constants: Option<&SurfaceLayerConstants>,
    constants: Option<&ThermodynamicConstants>,
) -> Result<EddyDiffusivityBatch<T>> {
    verify_nlev_min("diagnose_eddy_diffusivity_batch_with_constants", nlev, 3)?;
    let n_full = nlev * ncol;
    let n_half = (nlev + 1) * ncol;
    verify_all_lens(
        &[
            ("u", u),
            ("v", v),
            ("t", t),
            ("q", q),
            ("p_full", p_full),
            ("geom_full", geom_full),
            ("cptgz", cptgz),
        ],
        n_full,
    )?;
    for (name, opt) in [("phr_lw", phr_lw), ("phr_sw", phr_sw), ("pri", pri)] {
        if let Some(arr) = opt {
            verify_len(name, arr, n_full)?;
        }
    }
    verify_all_lens(&[("p_half", p_half), ("geom_half", geom_half)], n_half)?;
    verify_all_lens(
        &[
            ("z0m", z0m),
            ("kmfl", kmfl),
            ("khfl", khfl),
            ("kqfl", kqfl),
            ("khvfl", khvfl),
        ],
        ncol,
    )?;
    if let Some(z) = zinv {
        verify_len("zinv", z, ncol)?;
    }
    verify_all_lens(
        &[("k_inv", k_inv), ("k_cbase", k_cbase), ("k_ctop", k_ctop)],
        ncol,
    )?;
    verify_len("pbl_type", pbl_type, ncol)?;
    validate_top_down_fields(
        "diagnose_eddy_diffusivity_batch_with_constants",
        ncol,
        &[
            ("p_full", p_full, nlev, VerticalOrder::Pressure),
            ("p_half", p_half, nlev + 1, VerticalOrder::Pressure),
            ("geom_full", geom_full, nlev, VerticalOrder::Geopotential),
            (
                "geom_half",
                geom_half,
                nlev + 1,
                VerticalOrder::Geopotential,
            ),
        ],
    )?;

    let ed = eddy_constants.copied().unwrap_or_default();
    ed.validate()?;
    let sfc = SurfaceParams::from_opt(surface_constants)?;

    for j in 0..ncol {
        if k_inv[j] != NO_LEVEL_U32 && (k_inv[j] as usize) > nlev {
            return Err(FullposError::InvalidArgument(format!(
                "diagnose_eddy_diffusivity_batch_with_constants: k_inv[{j}]={} exceeds nlev={nlev}",
                k_inv[j]
            )));
        }
        if k_cbase[j] != NO_LEVEL_U32 && (k_cbase[j] as usize) >= nlev {
            return Err(FullposError::InvalidArgument(format!(
                "diagnose_eddy_diffusivity_batch_with_constants: k_cbase[{j}]={} exceeds nlev={nlev}",
                k_cbase[j]
            )));
        }
        if k_ctop[j] != NO_LEVEL_U32 && (k_ctop[j] as usize) >= nlev {
            return Err(FullposError::InvalidArgument(format!(
                "diagnose_eddy_diffusivity_batch_with_constants: k_ctop[{j}]={} exceeds nlev={nlev}",
                k_ctop[j]
            )));
        }
        if pbl_type[j] > 3 {
            return Err(FullposError::InvalidArgument(format!(
                "diagnose_eddy_diffusivity_batch_with_constants: pbl_type[{j}]={} must be in 0..=3",
                pbl_type[j]
            )));
        }
    }

    if ncol == 0 {
        // Validate thermo constants even on empty batch so bad constants fail eagerly.
        if !use_default_thermo(constants) {
            let _ = resolve_custom_thermo(constants)?;
        }
        return Ok(EddyDiffusivityBatch::default());
    }

    if use_default_thermo(constants) {
        run_vdfexcu_with_tc(
            u,
            v,
            t,
            q,
            p_full,
            geom_full,
            cptgz,
            phr_lw,
            phr_sw,
            pri,
            p_half,
            geom_half,
            z0m,
            kmfl,
            khfl,
            kqfl,
            khvfl,
            k_inv,
            k_cbase,
            k_ctop,
            pbl_type,
            nlev,
            ncol,
            DefaultThermo,
            sfc,
            ed,
        )
    } else {
        let custom_tc: CustomThermo = resolve_custom_thermo(constants)?;
        run_vdfexcu_with_tc(
            u, v, t, q, p_full, geom_full, cptgz, phr_lw, phr_sw, pri, p_half, geom_half, z0m,
            kmfl, khfl, kqfl, khvfl, k_inv, k_cbase, k_ctop, pbl_type, nlev, ncol, custom_tc, sfc,
            ed,
        )
    }
}

/// Diagnose OpenIFS CY50R1 `VDFEXCU` vertical eddy diffusivity using default constants.
#[allow(clippy::too_many_arguments)]
pub fn diagnose_eddy_diffusivity_batch<T: FullposFloat>(
    u: &[T],
    v: &[T],
    t: &[T],
    q: &[T],
    p_full: &[T],
    geom_full: &[T],
    cptgz: &[T],
    phr_lw: Option<&[T]>,
    phr_sw: Option<&[T]>,
    pri: Option<&[T]>,
    p_half: &[T],
    geom_half: &[T],
    z0m: &[T],
    kmfl: &[T],
    khfl: &[T],
    kqfl: &[T],
    khvfl: &[T],
    zinv: Option<&[T]>,
    k_inv: &[u32],
    k_cbase: &[u32],
    k_ctop: &[u32],
    pbl_type: &[u8],
    nlev: usize,
    ncol: usize,
) -> Result<EddyDiffusivityBatch<T>> {
    diagnose_eddy_diffusivity_batch_with_constants(
        u, v, t, q, p_full, geom_full, cptgz, phr_lw, phr_sw, pri, p_half, geom_half, z0m, kmfl,
        khfl, kqfl, khvfl, zinv, k_inv, k_cbase, k_ctop, pbl_type, nlev, ncol, None, None, None,
    )
}

#[cfg(test)]
mod tests {
    use fullpos_core::constants::RG;

    use super::*;

    #[test]
    fn low_level_edr_config_defaults_and_validation() {
        let cfg = LowLevelEdrConfig::default();
        assert!(cfg.is_default());
        assert!(cfg.validate().is_ok());

        let mut bad = cfg;
        bad.max_height_m = 0.0;
        assert!(bad.validate().is_err());

        bad = cfg;
        bad.wnd_ratio = -0.1;
        assert!(bad.validate().is_err());

        bad = cfg;
        bad.edr_delta = f64::NAN;
        assert!(bad.validate().is_err());
    }

    #[test]
    fn fpedrd_ll_combines_and_masks_height_threshold() {
        let h = [500.0_f64, 2500.0, 3010.0, 4000.0];
        let ncol = 2;
        let wnd = [10.0, 12.0, 8.0, 9.0, 20.0, 22.0, 30.0, 35.0];
        let edr = [0.2, 0.4, 0.1, 0.3, 0.5, 0.6, 0.7, 0.8];
        let tke = [1.0, 2.0, 0.5, 1.5, 3.0, 4.0, 5.0, 6.0];

        let out =
            diagnose_low_level_edr_batch(&h, Some(&wnd), Some(&edr), Some(&tke), ncol, true, None)
                .unwrap();
        assert_eq!(out.len(), h.len() * ncol);
        assert!(out[0] > 0.0);
        assert!(out[1] > 0.0);
        assert!(out[2] > 0.0);
        assert!(out[3] > 0.0);
        // Levels >= 3010.0 m must be identically zero.
        for idx in 4..8 {
            assert_eq!(out[idx], 0.0);
        }

        // Exact check on column 0, level 0:
        let cfg = LowLevelEdrConfig::default();
        let expected_comb = (cfg.wnd_delta.exp() * 10.0_f64.powf(cfg.wnd_ratio)
            + cfg.edr_delta.exp() * 0.2_f64.powf(cfg.edr_ratio)
            + cfg.tke_delta.exp() * 1.0_f64.powf(cfg.tke_ratio))
            / 3.0;
        let expected = cfg.edrdc_delta.exp() * expected_comb.powf(cfg.edrdc_ratio);
        assert!((out[0] - expected).abs() < 1e-15);

        // Non-height-level mode returns all zeros.
        let p_mode =
            diagnose_low_level_edr_batch(&h, Some(&wnd), Some(&edr), Some(&tke), ncol, false, None)
                .unwrap();
        assert!(p_mode.iter().all(|&x| x == 0.0));

        // Wind-only, without final conversion, negative wind clamped to 0.
        let cfg_wnd = LowLevelEdrConfig {
            combine_edr: false,
            combine_tke: false,
            convert_edrdc: false,
            ..Default::default()
        };
        let w_neg = [-5.0, 4.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0];
        let out_wnd =
            diagnose_low_level_edr_batch(&h, Some(&w_neg), None, None, ncol, true, Some(&cfg_wnd))
                .unwrap();
        assert_eq!(out_wnd[0], 0.0);
        assert!((out_wnd[1] - cfg.wnd_delta.exp() * 4.0_f64.powf(cfg.wnd_ratio)).abs() < 1e-15);
    }

    #[test]
    fn eddy_diffusivity_constants_validation() {
        let ed = EddyDiffusivityConstants::default();
        assert!(ed.is_default());
        assert!(ed.validate().is_ok());

        let bad_ndiff = EddyDiffusivityConstants {
            ndiff_strato: 3,
            ..ed
        };
        assert!(bad_ndiff.validate().is_err());

        let zero_upper = EddyDiffusivityConstants {
            rdiff_strato_upper_pa: 0.0,
            ..ed
        };
        assert!(zero_upper.validate().is_ok());

        let bad_p = EddyDiffusivityConstants {
            troplev_p_max_pa: 5000.0,
            troplev_p_min_pa: 7000.0,
            ..ed
        };
        assert!(bad_p.validate().is_err());
    }

    fn synthetic_column(
        nlev: usize,
    ) -> (
        Vec<f64>,
        Vec<f64>,
        Vec<f64>,
        Vec<f64>,
        Vec<f64>,
        Vec<f64>,
        Vec<f64>,
        Vec<f64>,
        Vec<f64>,
    ) {
        // Monotonic top-down grid from 100 Pa (35 km) down to 100_000 Pa (surface)
        // with a sharp tropopause inversion around k = 6 (~15_000 Pa).
        let mut p_half = vec![0.0_f64; nlev + 1];
        let mut geom_half = vec![0.0_f64; nlev + 1];
        for kh in 0..=nlev {
            let frac = (kh as f64) / (nlev as f64);
            // Exponentially spaced pressures from 200 Pa to 101_000 Pa
            p_half[kh] = 200.0 * (101_000.0 / 200.0_f64).powf(frac);
            geom_half[kh] = -7000.0 * RG * (p_half[kh] / 101_000.0).ln();
        }
        let mut p_full = vec![0.0_f64; nlev];
        let mut geom_full = vec![0.0_f64; nlev];
        let mut t = vec![0.0_f64; nlev];
        let mut q = vec![0.0_f64; nlev];
        let mut u = vec![0.0_f64; nlev];
        let mut v = vec![0.0_f64; nlev];
        let mut cptgz = vec![0.0_f64; nlev];
        for k in 0..nlev {
            p_full[k] = 0.5 * (p_half[k] + p_half[k + 1]);
            geom_full[k] = 0.5 * (geom_half[k] + geom_half[k + 1]);
            let z_km = geom_full[k] / (1000.0 * RG);
            t[k] = if z_km <= 11.0 {
                288.0 - 6.5 * z_km
            } else {
                216.5 + 2.0 * (z_km - 11.0)
            };
            q[k] = if z_km <= 11.0 {
                0.01 * (-z_km / 2.5).exp()
            } else {
                3.0e-6
            };
            u[k] = 5.0 + 2.0 * z_km;
            v[k] = 1.0 + 0.3 * z_km;
            cptgz[k] = geom_full[k] + t[k] * DefaultThermo.cp_moist(q[k]);
        }
        (u, v, t, q, p_full, geom_full, cptgz, p_half, geom_half)
    }

    #[test]
    fn vdfexcu_stratospheric_short_tail_and_ptrop_truncation() {
        let nlev = 24;
        let ncol = 1;
        let (u, v, t, q, mut p_full, geom_full, cptgz, p_half, geom_half) = synthetic_column(nlev);
        // Make tropopause pressure fractional Pa to verify truncate_ptrop_pa toggle.
        for pf in &mut p_full {
            *pf += 0.75;
        }
        let z0m = [0.1_f64];
        let kmfl = [0.09_f64];
        let khfl = [0.02_f64];
        let kqfl = [1.0e-5_f64];
        let khvfl = [0.02_f64];
        let k_inv = [(nlev - 1) as u32];
        let k_cbase = [NO_LEVEL_U32];
        let k_ctop = [NO_LEVEL_U32];
        let pbl_type = [0_u8];

        let res_nd2 = diagnose_eddy_diffusivity_batch(
            &u, &v, &t, &q, &p_full, &geom_full, &cptgz, None, None, None, &p_half, &geom_half,
            &z0m, &kmfl, &khfl, &kqfl, &khvfl, None, &k_inv, &k_cbase, &k_ctop, &pbl_type, nlev,
            ncol,
        )
        .unwrap();

        assert_eq!(res_nd2.km[nlev - 1], 0.0);
        assert_eq!(res_nd2.kh[nlev - 1], 0.0);
        assert_eq!(res_nd2.cfm[nlev - 1], 0.0);
        assert_eq!(res_nd2.cfh[nlev - 1], 0.0);
        assert!((1..=nlev as i32).contains(&res_nd2.k_trop[0]));

        // Compare ndiff_strato=0 (long-tail only) vs ndiff_strato=1 vs ndiff_strato=2
        let ed0 = EddyDiffusivityConstants {
            lrdiff_strato: false,
            ..Default::default()
        };
        let res_nd0 = diagnose_eddy_diffusivity_batch_with_constants(
            &u,
            &v,
            &t,
            &q,
            &p_full,
            &geom_full,
            &cptgz,
            None,
            None,
            None,
            &p_half,
            &geom_half,
            &z0m,
            &kmfl,
            &khfl,
            &kqfl,
            &khvfl,
            None,
            &k_inv,
            &k_cbase,
            &k_ctop,
            &pbl_type,
            nlev,
            ncol,
            Some(&ed0),
            None,
            None,
        )
        .unwrap();

        // Mid-stratosphere (between 1200 Pa and ptropup) must have reduced K under ndiff_strato=2.
        let kt = (res_nd2.k_trop[0] as usize) - 1;
        let mid_strat_k = (0..kt)
            .find(|&k| p_half[k + 1] > 1200.0 && p_half[k + 1] < p_full[kt] - 2000.0)
            .expect("expected mid-stratosphere level");
        assert!(res_nd2.kh[mid_strat_k] < res_nd0.kh[mid_strat_k]);
        assert!(res_nd2.km[mid_strat_k] < res_nd0.km[mid_strat_k]);

        // Above 0.8 * 1000 Pa = 800 Pa, ndiff_strato=2 returns to long-tail diffusion.
        assert!((res_nd2.kh[0] - res_nd0.kh[0]).abs() < 1e-12);
    }

    #[test]
    fn vdfexcu_mixed_layer_stratocumulus_and_explicit_pri() {
        let nlev = 24;
        let ncol = 1;
        let (u, v, t, q, p_full, geom_full, cptgz, p_half, geom_half) = synthetic_column(nlev);
        let z0m = [0.05_f64];
        let kmfl = [0.25_f64];
        let khfl = [-0.08_f64];
        let kqfl = [-5.0e-5_f64];
        let khvfl = [-0.08_f64];
        let k_inv = [(nlev - 4) as u32];
        let k_cbase = [(nlev - 3) as u32];
        let k_ctop = [(nlev - 5) as u32];
        let pbl_type = [2_u8];
        let phr_lw = vec![-1.0e-4_f64; nlev];
        let phr_sw = vec![0.2e-4_f64; nlev];

        let res_inline = diagnose_eddy_diffusivity_batch(
            &u,
            &v,
            &t,
            &q,
            &p_full,
            &geom_full,
            &cptgz,
            Some(&phr_lw),
            Some(&phr_sw),
            None,
            &p_half,
            &geom_half,
            &z0m,
            &kmfl,
            &khfl,
            &kqfl,
            &khvfl,
            None,
            &k_inv,
            &k_cbase,
            &k_ctop,
            &pbl_type,
            nlev,
            ncol,
        )
        .unwrap();

        let pri = crate::pbl::diagnose_layer_richardson_batch(
            &u, &v, &t, &q, &geom_full, nlev, ncol, None,
        )
        .unwrap();
        let res_pri = diagnose_eddy_diffusivity_batch(
            &u,
            &v,
            &t,
            &q,
            &p_full,
            &geom_full,
            &cptgz,
            Some(&phr_lw),
            Some(&phr_sw),
            Some(&pri),
            &p_half,
            &geom_half,
            &z0m,
            &kmfl,
            &khfl,
            &kqfl,
            &khvfl,
            None,
            &k_inv,
            &k_cbase,
            &k_ctop,
            &pbl_type,
            nlev,
            ncol,
        )
        .unwrap();

        for i in 0..nlev {
            assert!((res_inline.km[i] - res_pri.km[i]).abs() < 1e-12);
            assert!((res_inline.kh[i] - res_pri.kh[i]).abs() < 1e-12);
            assert!((res_inline.cfm[i] - res_pri.cfm[i]).abs() < 1e-12);
            assert!((res_inline.cfh[i] - res_pri.cfh[i]).abs() < 1e-12);
        }
        // Mixed layer and entrainment at inversion produce positive diffusivity.
        assert!(res_inline.kh[nlev - 3] > 0.0);
        assert!(res_inline.kh[nlev - 5] > 0.0);
    }

    #[test]
    fn vdfexcu_accepts_no_level_sentinel_and_rejects_out_of_range_kinv() {
        let nlev = 24;
        let ncol = 3;
        let (u1, v1, t1, q1, p_full1, geom_full1, cptgz1, p_half1, geom_half1) =
            synthetic_column(nlev);

        let tile_full = |src: &[f64]| -> Vec<f64> {
            let mut out = vec![0.0_f64; nlev * ncol];
            for k in 0..nlev {
                for j in 0..ncol {
                    out[k * ncol + j] = src[k];
                }
            }
            out
        };
        let tile_half = |src: &[f64]| -> Vec<f64> {
            let mut out = vec![0.0_f64; (nlev + 1) * ncol];
            for k in 0..=nlev {
                for j in 0..ncol {
                    out[k * ncol + j] = src[k];
                }
            }
            out
        };

        let u = tile_full(&u1);
        let v = tile_full(&v1);
        let t = tile_full(&t1);
        let q = tile_full(&q1);
        let p_full = tile_full(&p_full1);
        let geom_full = tile_full(&geom_full1);
        let cptgz = tile_full(&cptgz1);
        let p_half = tile_half(&p_half1);
        let geom_half = tile_half(&geom_half1);
        let phr_lw = vec![-1.0e-4_f64; nlev * ncol];
        let phr_sw = vec![0.2e-4_f64; nlev * ncol];

        let z0m = [0.05_f64; 3];
        let kmfl = [0.25_f64; 3];
        let khfl = [-0.08_f64; 3];
        let kqfl = [-5.0e-5_f64; 3];
        let khvfl = [-0.08_f64; 3];
        // Column 0: pbl_type=0, no inversion; Column 1: pbl_type=2, no inversion;
        // Column 2: pbl_type=2, active inversion at nlev - 4.
        let k_cbase = [NO_LEVEL_U32, (nlev - 3) as u32, (nlev - 3) as u32];
        let k_ctop = [NO_LEVEL_U32, (nlev - 5) as u32, (nlev - 5) as u32];
        let pbl_type = [0_u8, 2_u8, 2_u8];

        let k_inv_sentinel = [NO_LEVEL_U32, NO_LEVEL_U32, (nlev - 4) as u32];
        let k_inv_nlev = [nlev as u32, nlev as u32, (nlev - 4) as u32];

        let res_sentinel = diagnose_eddy_diffusivity_batch(
            &u,
            &v,
            &t,
            &q,
            &p_full,
            &geom_full,
            &cptgz,
            Some(&phr_lw),
            Some(&phr_sw),
            None,
            &p_half,
            &geom_half,
            &z0m,
            &kmfl,
            &khfl,
            &kqfl,
            &khvfl,
            None,
            &k_inv_sentinel,
            &k_cbase,
            &k_ctop,
            &pbl_type,
            nlev,
            ncol,
        )
        .unwrap();

        let res_nlev = diagnose_eddy_diffusivity_batch(
            &u,
            &v,
            &t,
            &q,
            &p_full,
            &geom_full,
            &cptgz,
            Some(&phr_lw),
            Some(&phr_sw),
            None,
            &p_half,
            &geom_half,
            &z0m,
            &kmfl,
            &khfl,
            &kqfl,
            &khvfl,
            None,
            &k_inv_nlev,
            &k_cbase,
            &k_ctop,
            &pbl_type,
            nlev,
            ncol,
        )
        .unwrap();

        assert_eq!(res_sentinel.k_trop, res_nlev.k_trop);
        for (a, b) in [
            (&res_sentinel.km, &res_nlev.km),
            (&res_sentinel.kh, &res_nlev.kh),
            (&res_sentinel.cfm, &res_nlev.cfm),
            (&res_sentinel.cfh, &res_nlev.cfh),
        ] {
            for (&va, &vb) in a.iter().zip(b.iter()) {
                assert!(va.is_finite() && vb.is_finite());
                assert!((va - vb).abs() <= 1e-12 + 1e-11 * vb.abs());
            }
        }

        // Invalid k_inv values (!= NO_LEVEL_U32 and > nlev) must still be rejected.
        for bad_val in [(nlev + 1) as u32, NO_LEVEL_U32 - 1] {
            let bad_kinv = [NO_LEVEL_U32, bad_val, (nlev - 4) as u32];
            let err = diagnose_eddy_diffusivity_batch(
                &u, &v, &t, &q, &p_full, &geom_full, &cptgz, None, None, None, &p_half, &geom_half,
                &z0m, &kmfl, &khfl, &kqfl, &khvfl, None, &bad_kinv, &k_cbase, &k_ctop, &pbl_type,
                nlev, ncol,
            )
            .unwrap_err();
            assert!(matches!(err, FullposError::InvalidArgument(_)));
        }
    }

    #[test]
    fn eddy_diffusivity_zeps_and_zdtv_min_k_validation_and_sensitivity() {
        let def = EddyDiffusivityConstants::default();
        assert_eq!(def.zeps, 1.0e-10);
        assert_eq!(def.zdtv_min_k, 1.0e-3);
        for bad in [
            EddyDiffusivityConstants { zeps: 0.0, ..def },
            EddyDiffusivityConstants { zeps: -1.0, ..def },
            EddyDiffusivityConstants {
                zdtv_min_k: 0.0,
                ..def
            },
            EddyDiffusivityConstants {
                zdtv_min_k: -1.0,
                ..def
            },
        ] {
            assert!(bad.validate().is_err());
        }

        let nlev = 24;
        let ncol = 1;
        let (u, v, t, q, p_full, geom_full, cptgz, p_half, geom_half) = synthetic_column(nlev);
        let z0m = [0.05_f64];
        let kmfl = [0.25_f64];
        let khfl = [-0.08_f64];
        let kqfl = [-5.0e-5_f64];
        let khvfl = [-0.08_f64];
        let k_inv = [(nlev - 4) as u32];
        let k_cbase = [NO_LEVEL_U32];
        let k_ctop = [NO_LEVEL_U32];
        let pbl_type = [1_u8];

        let base = diagnose_eddy_diffusivity_batch_with_constants(
            &u,
            &v,
            &t,
            &q,
            &p_full,
            &geom_full,
            &cptgz,
            None,
            None,
            None,
            &p_half,
            &geom_half,
            &z0m,
            &kmfl,
            &khfl,
            &kqfl,
            &khvfl,
            None,
            &k_inv,
            &k_cbase,
            &k_ctop,
            &pbl_type,
            nlev,
            ncol,
            Some(&def),
            None,
            None,
        )
        .unwrap();

        let alt_zeps = diagnose_eddy_diffusivity_batch_with_constants(
            &u,
            &v,
            &t,
            &q,
            &p_full,
            &geom_full,
            &cptgz,
            None,
            None,
            None,
            &p_half,
            &geom_half,
            &z0m,
            &kmfl,
            &khfl,
            &kqfl,
            &khvfl,
            None,
            &k_inv,
            &k_cbase,
            &k_ctop,
            &pbl_type,
            nlev,
            ncol,
            Some(&EddyDiffusivityConstants { zeps: 0.05, ..def }),
            None,
            None,
        )
        .unwrap();
        assert_ne!(alt_zeps.kh, base.kh);

        let alt_zdtv = diagnose_eddy_diffusivity_batch_with_constants(
            &u,
            &v,
            &t,
            &q,
            &p_full,
            &geom_full,
            &cptgz,
            None,
            None,
            None,
            &p_half,
            &geom_half,
            &z0m,
            &kmfl,
            &khfl,
            &kqfl,
            &khvfl,
            None,
            &k_inv,
            &k_cbase,
            &k_ctop,
            &pbl_type,
            nlev,
            ncol,
            Some(&EddyDiffusivityConstants {
                zdtv_min_k: 50.0,
                ..def
            }),
            None,
            None,
        )
        .unwrap();
        assert_ne!(alt_zdtv.kh, base.kh);
    }

    #[test]
    fn vdfexcu_and_low_level_edr_nan_propagation() {
        let nan = f64::NAN;
        let ll = diagnose_low_level_edr_batch(
            &[1000.0],
            Some(&[nan]),
            Some(&[0.1]),
            Some(&[0.2]),
            1,
            true,
            Some(&LowLevelEdrConfig::default()),
        )
        .unwrap();
        assert!(ll[0].is_nan());

        let nlev = 24;
        let ncol = 2;
        let (u1, v1, t1, q1, p_full1, geom_full1, cptgz1, p_half1, geom_half1) =
            synthetic_column(nlev);
        let tile = |src: &[f64]| -> Vec<f64> {
            let mut out = Vec::with_capacity(src.len() * ncol);
            for &val in src {
                for _ in 0..ncol {
                    out.push(val);
                }
            }
            out
        };
        let u = tile(&u1);
        let v = tile(&v1);
        let t = tile(&t1);
        let q = tile(&q1);
        let p_full = tile(&p_full1);
        let geom_full = tile(&geom_full1);
        let cptgz = tile(&cptgz1);
        let p_half = tile(&p_half1);
        let geom_half = tile(&geom_half1);
        let z0m = [0.05, 0.05];
        let kmfl = [nan, 0.25];
        let khfl = [-0.08, -0.08];
        let kqfl = [-5.0e-5, -5.0e-5];
        let khvfl = [-0.08, nan];
        let k_inv = [(nlev - 4) as u32, (nlev - 4) as u32];
        let k_cbase = [NO_LEVEL_U32, NO_LEVEL_U32];
        let k_ctop = [NO_LEVEL_U32, NO_LEVEL_U32];
        let pbl_type = [1_u8, 1_u8];

        let out = diagnose_eddy_diffusivity_batch(
            &u, &v, &t, &q, &p_full, &geom_full, &cptgz, None, None, None, &p_half, &geom_half,
            &z0m, &kmfl, &khfl, &kqfl, &khvfl, None, &k_inv, &k_cbase, &k_ctop, &pbl_type, nlev,
            ncol,
        )
        .unwrap();
        // Column 0 (kmfl = NaN): mixed-layer km & kh must be NaN (not finite from repust).
        for k in (nlev - 3)..(nlev - 1) {
            assert!(out.km[k * ncol].is_nan());
            assert!(out.kh[k * ncol].is_nan());
        }
        // Column 1 (khvfl = NaN): mixed-layer zl and inversion entrainment must be NaN.
        assert!(out.kh[(nlev - 3) * ncol + 1].is_nan());
        assert!(out.kh[(nlev - 5) * ncol + 1].is_nan());

        // Stable khvfl > 0 inside active inversion: finite column 0 matches Fortran
        // MIN(..., k_max_m2_s), whereas kmfl = NaN column 1 still propagates NaN.
        let ed_def = EddyDiffusivityConstants::default();
        let expected_cap = ed_def.k_max_m2_s * ed_def.rpldare;
        let out_stable_inv = diagnose_eddy_diffusivity_batch(
            &u,
            &v,
            &t,
            &q,
            &p_full,
            &geom_full,
            &cptgz,
            None,
            None,
            None,
            &p_half,
            &geom_half,
            &z0m,
            &[0.25, nan],
            &khfl,
            &kqfl,
            &[0.01, 0.01],
            None,
            &k_inv,
            &k_cbase,
            &k_ctop,
            &[0_u8, 0_u8],
            nlev,
            ncol,
        )
        .unwrap();
        for k in (nlev - 3)..(nlev - 1) {
            assert_eq!(out_stable_inv.km[k * ncol], expected_cap);
            assert_eq!(out_stable_inv.kh[k * ncol], expected_cap);
            assert!(out_stable_inv.km[k * ncol + 1].is_nan());
            assert!(out_stable_inv.kh[k * ncol + 1].is_nan());
        }
    }

    #[test]
    fn eddy_diffusivity_exposed_constants_validation_and_sensitivity() {
        let def = EddyDiffusivityConstants::default();
        assert_eq!(def.strato_upper_lo_factor, 0.8);
        assert_eq!(def.strato_upper_hi_factor, 1.2);
        assert_eq!(def.stable_l_pbl_factor, 0.1);
        assert_eq!(def.businger_heat_coeff, 39.0);
        assert_eq!(def.businger_mom_coeff, 15.0);
        assert_eq!(def.cloud_shf_threshold, -0.1);
        assert_eq!(def.cloud_shf_lhf_ratio, 0.25);
        assert_eq!(def.sc_k_factor, 0.85);

        for bad in [
            EddyDiffusivityConstants {
                strato_upper_lo_factor: -0.1,
                ..def
            },
            EddyDiffusivityConstants {
                strato_upper_hi_factor: 0.8,
                ..def
            },
            EddyDiffusivityConstants {
                strato_upper_hi_factor: f64::NAN,
                ..def
            },
            EddyDiffusivityConstants {
                stable_l_pbl_factor: 0.0,
                ..def
            },
            EddyDiffusivityConstants {
                businger_heat_coeff: 0.0,
                ..def
            },
            EddyDiffusivityConstants {
                businger_mom_coeff: -1.0,
                ..def
            },
            EddyDiffusivityConstants {
                cloud_shf_threshold: f64::INFINITY,
                ..def
            },
            EddyDiffusivityConstants {
                cloud_shf_lhf_ratio: -0.1,
                ..def
            },
            EddyDiffusivityConstants {
                sc_k_factor: 0.0,
                ..def
            },
        ] {
            assert!(bad.validate().is_err());
        }

        // Verify eval_strato_zra sensitivity to strato_upper_lo_factor and strato_upper_hi_factor.
        let zra_def = eval_strato_zra(1_000.0, 20_000.0, 18_000.0, &def);
        let zra_lo = eval_strato_zra(
            1_000.0,
            20_000.0,
            18_000.0,
            &EddyDiffusivityConstants {
                strato_upper_lo_factor: 0.5,
                ..def
            },
        );
        let zra_hi = eval_strato_zra(
            1_000.0,
            20_000.0,
            18_000.0,
            &EddyDiffusivityConstants {
                strato_upper_hi_factor: 1.5,
                ..def
            },
        );
        assert!((zra_def - 0.25).abs() < 1.0e-12);
        assert_ne!(zra_lo, zra_def);
        assert_ne!(zra_hi, zra_def);

        // Unstable Sc PBL (pbl_type=2) exercising Businger coefficients, cloud_shf_threshold,
        // cloud_shf_lhf_ratio, and sc_k_factor.
        let nlev = 24;
        let ncol = 1;
        let (u, v, t, q, p_full, geom_full, cptgz, p_half, geom_half) = synthetic_column(nlev);
        let z0m = [0.05_f64];
        let kmfl = [0.25_f64];
        let khfl = [-0.01_f64];
        let kqfl = [-0.002_f64];
        let khvfl = [-0.05_f64];
        let phr_lw = vec![-1.0e-4_f64; nlev];
        let k_inv = [(nlev - 4) as u32];
        let k_cbase = [(nlev - 2) as u32];
        let k_ctop = [(nlev - 5) as u32];
        let pbl_type = [2_u8];

        let base_sc = diagnose_eddy_diffusivity_batch_with_constants(
            &u,
            &v,
            &t,
            &q,
            &p_full,
            &geom_full,
            &cptgz,
            Some(&phr_lw),
            None,
            None,
            &p_half,
            &geom_half,
            &z0m,
            &kmfl,
            &khfl,
            &kqfl,
            &khvfl,
            None,
            &k_inv,
            &k_cbase,
            &k_ctop,
            &pbl_type,
            nlev,
            ncol,
            Some(&def),
            None,
            None,
        )
        .unwrap();

        for alt_ed in [
            EddyDiffusivityConstants {
                businger_heat_coeff: 25.0,
                ..def
            },
            EddyDiffusivityConstants {
                businger_mom_coeff: 25.0,
                ..def
            },
            EddyDiffusivityConstants {
                cloud_shf_threshold: -100.0,
                ..def
            },
            EddyDiffusivityConstants {
                cloud_shf_lhf_ratio: 1.0e-4,
                ..def
            },
            EddyDiffusivityConstants {
                sc_k_factor: 1.4,
                ..def
            },
        ] {
            let alt = diagnose_eddy_diffusivity_batch_with_constants(
                &u,
                &v,
                &t,
                &q,
                &p_full,
                &geom_full,
                &cptgz,
                Some(&phr_lw),
                None,
                None,
                &p_half,
                &geom_half,
                &z0m,
                &kmfl,
                &khfl,
                &kqfl,
                &khvfl,
                None,
                &k_inv,
                &k_cbase,
                &k_ctop,
                &pbl_type,
                nlev,
                ncol,
                Some(&alt_ed),
                None,
                None,
            )
            .unwrap();
            assert!(alt.km != base_sc.km || alt.kh != base_sc.kh);
        }

        // Stable PBL (khvfl > 0) exercising stable_l_pbl_factor (fine lower levels so
        // zpblheight sits in ~1500-2200 m above z_full[nlev - 2]).
        let mut p_half_st = vec![0.0_f64; nlev + 1];
        let mut geom_half_st = vec![0.0_f64; nlev + 1];
        for (k, slot) in p_half_st.iter_mut().enumerate().take(nlev + 1) {
            *slot = if k < 20 {
                200.0 + (k as f64) * 4_500.0
            } else {
                86_000.0 + ((k - 20) as f64) * 3_750.0
            };
            geom_half_st[k] = -7000.0 * RG * (*slot / 101_000.0).ln();
        }
        let mut p_full_st = vec![0.0_f64; nlev];
        let mut geom_full_st = vec![0.0_f64; nlev];
        let mut t_st = vec![0.0_f64; nlev];
        let mut cptgz_st = vec![0.0_f64; nlev];
        let mut u_st = vec![0.0_f64; nlev];
        for k in 0..nlev {
            p_full_st[k] = 0.5 * (p_half_st[k] + p_half_st[k + 1]);
            geom_full_st[k] = 0.5 * (geom_half_st[k] + geom_half_st[k + 1]);
            let z_km = geom_full_st[k] / (1000.0 * RG);
            t_st[k] = 288.0 - 6.5 * z_km;
            cptgz_st[k] = geom_full_st[k] + t_st[k] * DefaultThermo.cp_moist(q[k]);
            u_st[k] = 12.0 + 3.0 * z_km;
        }
        let base_st = diagnose_eddy_diffusivity_batch_with_constants(
            &u_st,
            &v,
            &t_st,
            &q,
            &p_full_st,
            &geom_full_st,
            &cptgz_st,
            None,
            None,
            None,
            &p_half_st,
            &geom_half_st,
            &z0m,
            &kmfl,
            &[0.01],
            &[0.0],
            &[0.01],
            None,
            &[NO_LEVEL_U32],
            &[NO_LEVEL_U32],
            &[NO_LEVEL_U32],
            &[0_u8],
            nlev,
            ncol,
            Some(&def),
            None,
            None,
        )
        .unwrap();
        let alt_st = diagnose_eddy_diffusivity_batch_with_constants(
            &u_st,
            &v,
            &t_st,
            &q,
            &p_full_st,
            &geom_full_st,
            &cptgz_st,
            None,
            None,
            None,
            &p_half_st,
            &geom_half_st,
            &z0m,
            &kmfl,
            &[0.01],
            &[0.0],
            &[0.01],
            None,
            &[NO_LEVEL_U32],
            &[NO_LEVEL_U32],
            &[NO_LEVEL_U32],
            &[0_u8],
            nlev,
            ncol,
            Some(&EddyDiffusivityConstants {
                stable_l_pbl_factor: 0.4,
                ..def
            }),
            None,
            None,
        )
        .unwrap();
        assert_ne!(alt_st.km, base_st.km);

        // Stable PBL (khvfl > 0) with NaN in surface t or pressure tropopause band must
        // propagate NaN to km/kh/cfm/cfh instead of emitting finite lmin_m or fallback ptrop.
        let mut t_sfc_nan = t_st.clone();
        t_sfc_nan[nlev - 1] = f64::NAN;
        let out_st_nan = diagnose_eddy_diffusivity_batch_with_constants(
            &u_st,
            &v,
            &t_sfc_nan,
            &q,
            &p_full_st,
            &geom_full_st,
            &cptgz_st,
            None,
            None,
            None,
            &p_half_st,
            &geom_half_st,
            &z0m,
            &kmfl,
            &[0.01],
            &[0.0],
            &[0.01],
            None,
            &[NO_LEVEL_U32],
            &[NO_LEVEL_U32],
            &[NO_LEVEL_U32],
            &[0_u8],
            nlev,
            ncol,
            Some(&def),
            None,
            None,
        )
        .unwrap();
        // Level nlev - 3 uses t_st[nlev-3] and t_st[nlev-2] (both finite), yet sits in zri > 0
        // where zpblheight=NaN must poison km/kh/cfm/cfh instead of falling back to lmin_m.
        assert!(out_st_nan.km[(nlev - 3) * ncol].is_nan());
        assert!(out_st_nan.kh[(nlev - 3) * ncol].is_nan());
        assert!(out_st_nan.cfm[(nlev - 3) * ncol].is_nan());
        assert!(out_st_nan.cfh[(nlev - 3) * ncol].is_nan());

        let mut p_trop_nan = p_full_st.clone();
        p_trop_nan[3] = f64::NAN;
        let out_trop_nan = diagnose_eddy_diffusivity_batch_with_constants(
            &u_st,
            &v,
            &t_st,
            &q,
            &p_trop_nan,
            &geom_full_st,
            &cptgz_st,
            None,
            None,
            None,
            &p_half_st,
            &geom_half_st,
            &z0m,
            &kmfl,
            &[0.01],
            &[0.0],
            &[0.01],
            None,
            &[NO_LEVEL_U32],
            &[NO_LEVEL_U32],
            &[NO_LEVEL_U32],
            &[0_u8],
            nlev,
            ncol,
            Some(&EddyDiffusivityConstants {
                lrdiff_strato: true,
                ndiff_strato: 2,
                ..def
            }),
            None,
            None,
        )
        .unwrap();
        assert!(out_trop_nan.km[0].is_nan());
        assert!(out_trop_nan.kh[0].is_nan());
        assert!(out_trop_nan.cfm[0].is_nan());
        assert!(out_trop_nan.cfh[0].is_nan());

        // Bottom-up p/geom rejected cleanly
        let mut p_bu = p_full_st.clone();
        p_bu.reverse();
        let mut ph_bu = p_half_st.clone();
        ph_bu.reverse();
        let mut g_bu = geom_full_st.clone();
        g_bu.reverse();
        let mut gh_bu = geom_half_st.clone();
        gh_bu.reverse();
        assert!(matches!(
            diagnose_eddy_diffusivity_batch(
                &u_st,
                &v,
                &t_st,
                &q,
                &p_bu,
                &g_bu,
                &cptgz_st,
                None,
                None,
                None,
                &ph_bu,
                &gh_bu,
                &z0m,
                &kmfl,
                &[0.01],
                &[0.0],
                &[0.01],
                None,
                &[NO_LEVEL_U32],
                &[NO_LEVEL_U32],
                &[NO_LEVEL_U32],
                &[0_u8],
                nlev,
                ncol,
            ),
            Err(FullposError::InvalidArgument(_))
        ));
    }
}
