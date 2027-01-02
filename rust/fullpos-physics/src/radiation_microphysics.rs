//! Pure-Rust ECMWF OpenIFS CY50R1 solar geometry, cloud effective radius, and
//! aerosol-cloud droplet / ice-nuclei activation diagnostics.
//!
//! Implements:
//! - `cos_sza.F90`: cosine of solar zenith angle with optional model/radiation
//!   timestep averaging (`diagnose_cos_sza_batch*`)
//! - `liquid_effective_radius.F90`: liquid cloud effective radius (`ERA-15`,
//!   `Zhang-Rossow`, `Martin et al. 1994` + `Wood 2000`, optional SPP scaling)
//!   (`diagnose_liquid_effective_radius_batch*`)
//! - `ice_effective_radius.F90`: ice cloud effective radius (`fixed`, `Liou & Ou 1994`,
//!   `Jakob-Klein`, `Sun & Rikus 1999 / Sun 2001` with optional latitude-varying
//!   minimum diameter & SPP/RP scaling) (`diagnose_ice_effective_radius_batch*`)
//! - `aer_cld.F90` & `aer_clcld.F90`: prognostic and climatological-AOD aerosol-cloud
//!   CCN / IN activation, cloud-droplet/ice effective radius, and autoconversion
//!   critical mixing ratio thresholds (`diagnose_cdnc_activation_batch*`,
//!   `diagnose_cdnc_activation_climatology_batch*`)

use fullpos_core::constants::{RDAY, RPI};
use fullpos_core::streaming::STREAM_TILE_COLS;
use fullpos_core::thermo_constants::ThermodynamicConstants;
use fullpos_core::thermo_constants::{resolve_custom_thermo, CustomThermo, ThermoConstSource};
use fullpos_core::{
    clamp_max_nan, clamp_min_nan, clamp_nan, split_col_tiles, ColTileMut, FullposError,
    FullposFloat, Result,
};

use crate::aerosol::{
    rh_table_index, ALF_532_BC, ALF_532_DD, ALF_532_SS, ALF_532_SU, ALF_550_BC, ALF_550_DD,
    ALF_550_SS, ALF_550_SU,
};
use crate::convection::{verify_all_lens, verify_len, verify_nlev_min};
use crate::execution::{
    adaptive_tile_plan, eval_pointwise_tiled, validate_top_down_tile, TopDownOrderField,
    VerticalOrder,
};
use crate::moist_thermo::satur_qsat_with_moist_opt;

// ---------------------------------------------------------------------------
// 1. Constants & Scheme Enums
// ---------------------------------------------------------------------------

/// Validated runtime constants for OpenIFS CY50R1 `COS_SZA` solar zenith angle.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SolarZenithConstants {
    /// Duration of the solar day \[s\] (`YOMCST::RDAY`, default `86400.0`).
    pub rday: f64,
    /// Minimum cosine of solar declination clamp (`1.0e-12`).
    pub min_cos_decl_eps: f64,
    /// Minimum cosine of latitude clamp (`1.0e-12`).
    pub min_cos_lat_eps: f64,
    /// Minimum sunlit hour-angle span \[rad\] for radiation-timestep averaging (`1.0e-8`).
    pub min_hour_angle_span_rad: f64,
}

const DEFAULT_SOLAR_ZENITH_CONSTANTS: SolarZenithConstants = SolarZenithConstants {
    rday: RDAY,
    min_cos_decl_eps: 1.0e-12,
    min_cos_lat_eps: 1.0e-12,
    min_hour_angle_span_rad: 1.0e-8,
};

impl Default for SolarZenithConstants {
    #[inline]
    fn default() -> Self {
        DEFAULT_SOLAR_ZENITH_CONSTANTS
    }
}

impl SolarZenithConstants {
    /// Validate that all solar zenith angle constants are finite and positive.
    pub fn validate(&self) -> Result<()> {
        for (name, val) in [
            ("rday", self.rday),
            ("min_cos_decl_eps", self.min_cos_decl_eps),
            ("min_cos_lat_eps", self.min_cos_lat_eps),
            ("min_hour_angle_span_rad", self.min_hour_angle_span_rad),
        ] {
            if !val.is_finite() || val <= 0.0 {
                return Err(FullposError::InvalidArgument(format!(
                    "SolarZenithConstants.{name} must be finite and positive, got {val}"
                )));
            }
        }
        Ok(())
    }

    /// Return `true` when every field equals the OpenIFS CY50R1 default bit-for-bit.
    #[inline]
    pub fn is_default(&self) -> bool {
        *self == DEFAULT_SOLAR_ZENITH_CONSTANTS
    }
}

/// Liquid cloud effective radius scheme matching OpenIFS CY50R1 `YDERAD%NRADLP`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LiquidEffectiveRadiusScheme {
    /// `IRADLP = 0`: legacy ERA-15 pressure formula.
    Pressure = 0,
    /// `IRADLP = 1`: Zhang & Rossow fixed land/sea values.
    LandSea = 1,
    /// `IRADLP = 2`: Martin et al. (1994) with Wood (2000) drizzle adjustment.
    Martin = 2,
}

/// Validated runtime constants for OpenIFS CY50R1 `LIQUID_EFFECTIVE_RADIUS`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LiquidEffectiveRadiusConstants {
    /// Minimum liquid effective radius \[um\] (`PP_MIN_RE_UM`, default `4.0`).
    pub min_re_um: f64,
    /// Maximum liquid effective radius \[um\] (`PP_MAX_RE_UM`, default `30.0`).
    pub max_re_um: f64,
    /// Minimum cloud fraction considered cloudy (`0.001`).
    pub min_cloud_frac: f64,
    /// Land fraction threshold separating sea vs land (`0.5`).
    pub land_threshold: f64,
    /// Default sea CCN concentration [cm-3] when `use_ccn_sea_field = false` (`YDERAD::RCCNSEA`, `50.0`).
    pub rccnsea: f64,
    /// Default land CCN concentration [cm-3] when `use_ccn_land_field = false` (`YDERAD::RCCNLND`, `900.0`).
    pub rccnlnd: f64,
    /// Spectral dispersion factor over sea (`YDERAD::RRATSEA`, `0.77`).
    pub rratsea: f64,
    /// Spectral dispersion factor over land (`YDERAD::RRATLAND`, `0.69`).
    pub rratland: f64,
    /// Drizzle dispersion ratio numerator (`YDERAD::RRATDRI`, `0.222`).
    pub rratdri: f64,
    /// Minimum `r_e^3` log threshold (`YOERDU::REPLOG`, `1.0e-12`).
    pub replog: f64,
    /// Minimum in-cloud LWC threshold [g m-3] (`YOERDU::REPSCW`, `1.0e-12`).
    pub repscw: f64,
    /// `IRADLP = 0` base effective radius \[um\] (`10.0`).
    pub era15_base_re_um: f64,
    /// `IRADLP = 0` reference pressure \[Pa\] (`100000.0`).
    pub era15_ref_pressure_pa: f64,
    /// `IRADLP = 0` pressure slope [um Pa-1] (`3.5`).
    pub era15_pressure_slope: f64,
    /// `IRADLP = 1` sea effective radius \[um\] (`13.0`).
    pub sea_fixed_re_um: f64,
    /// `IRADLP = 1` land effective radius \[um\] (`10.0`).
    pub land_fixed_re_um: f64,
    /// Optional SPP lognormal mean shift `PN1%MU(1)` (`0.0`).
    pub spp_mu: f64,
    /// Optional SPP perturbation magnitude `PN1%XMAG(1)` (`0.0`).
    pub spp_xmag: f64,
    /// Martin et al. (1994) sea CCN quadratic regression coefficient (`-1.15e-3`).
    pub martin_sea_c2: f64,
    /// Martin et al. (1994) sea CCN linear regression coefficient (`0.963`).
    pub martin_sea_c1: f64,
    /// Martin et al. (1994) sea CCN intercept (`5.30`).
    pub martin_sea_c0: f64,
    /// Martin et al. (1994) land CCN quadratic regression coefficient (`-2.10e-4`).
    pub martin_land_c2: f64,
    /// Martin et al. (1994) land CCN linear regression coefficient (`0.568`).
    pub martin_land_c1: f64,
    /// Martin et al. (1994) land CCN intercept (`-27.9`).
    pub martin_land_c0: f64,
    /// Wood (2000) drizzle numerator exponent (`0.666`).
    pub wood_drizzle_exp: f64,
    /// Wood (2000) drizzle denominator coefficient (`0.2`).
    pub wood_drizzle_coeff: f64,
    /// OpenIFS cube-root exponent (`0.333`).
    pub cube_root_exp: f64,
}

const DEFAULT_LIQUID_EFFECTIVE_RADIUS_CONSTANTS: LiquidEffectiveRadiusConstants =
    LiquidEffectiveRadiusConstants {
        min_re_um: 4.0,
        max_re_um: 30.0,
        min_cloud_frac: 0.001,
        land_threshold: 0.5,
        rccnsea: 50.0,
        rccnlnd: 900.0,
        rratsea: 0.77,
        rratland: 0.69,
        rratdri: 0.222,
        replog: 1.0e-12,
        repscw: 1.0e-12,
        era15_base_re_um: 10.0,
        era15_ref_pressure_pa: 100_000.0,
        era15_pressure_slope: 3.5,
        sea_fixed_re_um: 13.0,
        land_fixed_re_um: 10.0,
        spp_mu: 0.0,
        spp_xmag: 0.0,
        martin_sea_c2: -1.15e-3,
        martin_sea_c1: 0.963,
        martin_sea_c0: 5.30,
        martin_land_c2: -2.10e-4,
        martin_land_c1: 0.568,
        martin_land_c0: -27.9,
        wood_drizzle_exp: 0.666,
        wood_drizzle_coeff: 0.2,
        cube_root_exp: 0.333,
    };

impl Default for LiquidEffectiveRadiusConstants {
    #[inline]
    fn default() -> Self {
        DEFAULT_LIQUID_EFFECTIVE_RADIUS_CONSTANTS
    }
}

impl LiquidEffectiveRadiusConstants {
    /// Validate that all liquid effective radius constants are finite and physically consistent.
    pub fn validate(&self) -> Result<()> {
        for (name, val) in [
            ("min_re_um", self.min_re_um),
            ("max_re_um", self.max_re_um),
            ("min_cloud_frac", self.min_cloud_frac),
            ("rratsea", self.rratsea),
            ("rratland", self.rratland),
            ("rratdri", self.rratdri),
            ("replog", self.replog),
            ("repscw", self.repscw),
            ("era15_ref_pressure_pa", self.era15_ref_pressure_pa),
            ("sea_fixed_re_um", self.sea_fixed_re_um),
            ("land_fixed_re_um", self.land_fixed_re_um),
            ("wood_drizzle_exp", self.wood_drizzle_exp),
            ("cube_root_exp", self.cube_root_exp),
        ] {
            if !val.is_finite() || val <= 0.0 {
                return Err(FullposError::InvalidArgument(format!(
                    "LiquidEffectiveRadiusConstants.{name} must be finite and positive, got {val}"
                )));
            }
        }
        if !self.wood_drizzle_coeff.is_finite() || self.wood_drizzle_coeff < 0.0 {
            return Err(FullposError::InvalidArgument(format!(
                "LiquidEffectiveRadiusConstants.wood_drizzle_coeff must be finite and non-negative, got {}",
                self.wood_drizzle_coeff
            )));
        }
        if self.max_re_um < self.min_re_um {
            return Err(FullposError::InvalidArgument(format!(
                "LiquidEffectiveRadiusConstants.max_re_um ({}) must be >= min_re_um ({})",
                self.max_re_um, self.min_re_um
            )));
        }
        if !self.land_threshold.is_finite() || !(0.0..=1.0).contains(&self.land_threshold) {
            return Err(FullposError::InvalidArgument(format!(
                "LiquidEffectiveRadiusConstants.land_threshold must be in [0, 1], got {}",
                self.land_threshold
            )));
        }
        for (name, val) in [
            ("rccnsea", self.rccnsea),
            ("rccnlnd", self.rccnlnd),
            ("era15_base_re_um", self.era15_base_re_um),
            ("era15_pressure_slope", self.era15_pressure_slope),
            ("spp_mu", self.spp_mu),
            ("spp_xmag", self.spp_xmag),
            ("martin_sea_c2", self.martin_sea_c2),
            ("martin_sea_c1", self.martin_sea_c1),
            ("martin_sea_c0", self.martin_sea_c0),
            ("martin_land_c2", self.martin_land_c2),
            ("martin_land_c1", self.martin_land_c1),
            ("martin_land_c0", self.martin_land_c0),
        ] {
            if !val.is_finite() {
                return Err(FullposError::InvalidArgument(format!(
                    "LiquidEffectiveRadiusConstants.{name} must be finite, got {val}"
                )));
            }
        }
        Ok(())
    }

    /// Return `true` when every field equals the OpenIFS CY50R1 default bit-for-bit.
    #[inline]
    pub fn is_default(&self) -> bool {
        *self == DEFAULT_LIQUID_EFFECTIVE_RADIUS_CONSTANTS
    }
}

/// Ice cloud effective radius scheme matching OpenIFS CY50R1 `YDERAD%NRADIP`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IceEffectiveRadiusScheme {
    /// `NRADIP = 0`: fixed 40 um ice effective radius.
    Fixed = 0,
    /// `NRADIP = 1`: Liou and Ou (1994) bounded to `[40, 130]` um.
    LiouOu = 1,
    /// `NRADIP = 2`: Liou and Ou (1994) with Jakob-Klein bounds `[30, 60]` um.
    LiouOuJakobKlein = 2,
    /// `NRADIP = 3`: Sun and Rikus (1999) revised by Sun (2001).
    SunRikus = 3,
}

/// Validated runtime constants for OpenIFS CY50R1 `ICE_EFFECTIVE_RADIUS`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct IceEffectiveRadiusConstants {
    /// `NRADIP = 0` fixed effective radius \[um\] (`40.0`).
    pub fixed_re_um: f64,
    /// `NRADIP = 1` lower clamp \[um\] (`40.0`).
    pub liou_ou_min_um: f64,
    /// `NRADIP = 1` upper clamp \[um\] (`130.0`).
    pub liou_ou_max_um: f64,
    /// `NRADIP = 2` lower clamp \[um\] (`30.0`).
    pub jakob_klein_min_um: f64,
    /// `NRADIP = 2` upper clamp \[um\] (`60.0`).
    pub jakob_klein_max_um: f64,
    /// Upper Celsius temperature cap in `NRADIP = 1, 2` \[degC\] (`-0.1`).
    pub max_temp_c: f64,
    /// Random-parameter ice effective radius multiplier (`YDERAD::RFACDICE`, `1.0`).
    pub rfacdice: f64,
    /// Default clear/thin-cloud effective diameter \[um\] (`80.0`, scaled by `rre2de`).
    pub default_diameter_um: f64,
    /// Effective diameter to effective radius conversion factor (`YDERAD::RRE2DE`, `0.64952`).
    pub rre2de: f64,
    /// Reference minimum ice effective diameter \[um\] (`YDERAD::RMINICE`, CY50R1 `30.0`).
    pub rminice: f64,
    /// Polar minimum ice effective diameter \[um\] when latitude-varying (`20.0`).
    pub min_polar_diameter_um: f64,
    /// Upper ice effective diameter clamp in `NRADIP = 3` \[um\] (`155.0`).
    pub max_diameter_um: f64,
    /// Minimum cloud fraction threshold for cloudy `NRADIP = 3` evaluation (`0.001`).
    pub min_cloud_frac: f64,
    /// Optional SPP lognormal mean shift `PN1%MU(1)` (`0.0`).
    pub spp_mu: f64,
    /// Optional SPP perturbation magnitude `PN1%XMAG(1)` (`0.0`).
    pub spp_xmag: f64,
    /// Liou and Ou (1994) constant term (`326.3`).
    pub liou_ou_c0: f64,
    /// Liou and Ou (1994) linear term (`12.42`).
    pub liou_ou_c1: f64,
    /// Liou and Ou (1994) quadratic term (`0.197`).
    pub liou_ou_c2: f64,
    /// Liou and Ou (1994) cubic term (`0.0012`).
    pub liou_ou_c3: f64,
    /// Sun and Rikus (1999) `a_iwc` coefficient (`45.8966`).
    pub sun_rikus_a_coeff: f64,
    /// Sun and Rikus (1999) `a_iwc` exponent (`0.2214`).
    pub sun_rikus_a_exp: f64,
    /// Sun and Rikus (1999) `b_iwc` coefficient (`0.7957`).
    pub sun_rikus_b_coeff: f64,
    /// Sun and Rikus (1999) `b_iwc` exponent (`0.2535`).
    pub sun_rikus_b_exp: f64,
    /// Sun (2001) temperature factor intercept (`1.2351`).
    pub sun_rikus_t_offset_c0: f64,
    /// Sun (2001) temperature factor slope (`0.0105`).
    pub sun_rikus_t_slope: f64,
    /// Sun and Rikus (1999) reference temperature \[K\] (`83.15`).
    pub sun_rikus_t_ref_k: f64,
}

const DEFAULT_ICE_EFFECTIVE_RADIUS_CONSTANTS: IceEffectiveRadiusConstants =
    IceEffectiveRadiusConstants {
        fixed_re_um: 40.0,
        liou_ou_min_um: 40.0,
        liou_ou_max_um: 130.0,
        jakob_klein_min_um: 30.0,
        jakob_klein_max_um: 60.0,
        max_temp_c: -0.1,
        rfacdice: 1.0,
        default_diameter_um: 80.0,
        rre2de: 0.64952,
        rminice: 30.0,
        min_polar_diameter_um: 20.0,
        max_diameter_um: 155.0,
        min_cloud_frac: 0.001,
        spp_mu: 0.0,
        spp_xmag: 0.0,
        liou_ou_c0: 326.3,
        liou_ou_c1: 12.42,
        liou_ou_c2: 0.197,
        liou_ou_c3: 0.0012,
        sun_rikus_a_coeff: 45.8966,
        sun_rikus_a_exp: 0.2214,
        sun_rikus_b_coeff: 0.7957,
        sun_rikus_b_exp: 0.2535,
        sun_rikus_t_offset_c0: 1.2351,
        sun_rikus_t_slope: 0.0105,
        sun_rikus_t_ref_k: 83.15,
    };

impl Default for IceEffectiveRadiusConstants {
    #[inline]
    fn default() -> Self {
        DEFAULT_ICE_EFFECTIVE_RADIUS_CONSTANTS
    }
}

impl IceEffectiveRadiusConstants {
    /// Validate that all ice effective radius constants are finite and physically consistent.
    pub fn validate(&self) -> Result<()> {
        for (name, val) in [
            ("fixed_re_um", self.fixed_re_um),
            ("liou_ou_min_um", self.liou_ou_min_um),
            ("liou_ou_max_um", self.liou_ou_max_um),
            ("jakob_klein_min_um", self.jakob_klein_min_um),
            ("jakob_klein_max_um", self.jakob_klein_max_um),
            ("rfacdice", self.rfacdice),
            ("default_diameter_um", self.default_diameter_um),
            ("rre2de", self.rre2de),
            ("rminice", self.rminice),
            ("min_polar_diameter_um", self.min_polar_diameter_um),
            ("max_diameter_um", self.max_diameter_um),
            ("min_cloud_frac", self.min_cloud_frac),
            ("sun_rikus_a_coeff", self.sun_rikus_a_coeff),
            ("sun_rikus_b_coeff", self.sun_rikus_b_coeff),
        ] {
            if !val.is_finite() || val <= 0.0 {
                return Err(FullposError::InvalidArgument(format!(
                    "IceEffectiveRadiusConstants.{name} must be finite and positive, got {val}"
                )));
            }
        }
        for (name, val) in [
            ("sun_rikus_a_exp", self.sun_rikus_a_exp),
            ("sun_rikus_b_exp", self.sun_rikus_b_exp),
            ("sun_rikus_t_ref_k", self.sun_rikus_t_ref_k),
        ] {
            if !val.is_finite() || val < 0.0 {
                return Err(FullposError::InvalidArgument(format!(
                    "IceEffectiveRadiusConstants.{name} must be finite and non-negative, got {val}"
                )));
            }
        }
        if self.liou_ou_max_um < self.liou_ou_min_um {
            return Err(FullposError::InvalidArgument(format!(
                "IceEffectiveRadiusConstants.liou_ou_max_um ({}) must be >= liou_ou_min_um ({})",
                self.liou_ou_max_um, self.liou_ou_min_um
            )));
        }
        if self.jakob_klein_max_um < self.jakob_klein_min_um {
            return Err(FullposError::InvalidArgument(format!(
                "IceEffectiveRadiusConstants.jakob_klein_max_um ({}) must be >= jakob_klein_min_um ({})",
                self.jakob_klein_max_um, self.jakob_klein_min_um
            )));
        }
        if self.max_diameter_um < self.rminice || self.max_diameter_um < self.min_polar_diameter_um
        {
            return Err(FullposError::InvalidArgument(format!(
                "IceEffectiveRadiusConstants.max_diameter_um ({}) must be >= rminice and min_polar_diameter_um",
                self.max_diameter_um
            )));
        }
        for (name, val) in [
            ("max_temp_c", self.max_temp_c),
            ("spp_mu", self.spp_mu),
            ("spp_xmag", self.spp_xmag),
            ("liou_ou_c0", self.liou_ou_c0),
            ("liou_ou_c1", self.liou_ou_c1),
            ("liou_ou_c2", self.liou_ou_c2),
            ("liou_ou_c3", self.liou_ou_c3),
            ("sun_rikus_t_offset_c0", self.sun_rikus_t_offset_c0),
            ("sun_rikus_t_slope", self.sun_rikus_t_slope),
        ] {
            if !val.is_finite() {
                return Err(FullposError::InvalidArgument(format!(
                    "IceEffectiveRadiusConstants.{name} must be finite, got {val}"
                )));
            }
        }
        Ok(())
    }

    /// Return `true` when every field equals the OpenIFS CY50R1 default bit-for-bit.
    #[inline]
    pub fn is_default(&self) -> bool {
        *self == DEFAULT_ICE_EFFECTIVE_RADIUS_CONSTANTS
    }
}

/// Validated runtime constants for OpenIFS CY50R1 `AER_CLD` and `AER_CLCLD`
/// aerosol-cloud droplet / ice-nuclei activation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CdncActivationConstants {
    /// Security floor for cloud mixing ratios, cloud fraction, and aerosol mass (`1.0e-10`).
    pub zepsec: f64,
    /// Minimum prognostic aerosol mixing ratio floor [kg kg-1] (`1.0e-20`).
    pub zepstau: f64,
    /// Pristine ice crystal density [kg m-3] (`900.0`).
    pub rho_ice: f64,
    /// Liquid cloud water density [kg m-3] (`1000.0`).
    pub rho_liq: f64,
    /// Ice-to-snow autoconversion critical radius \[m\] (`60.0e-6`).
    pub rice_crit: f64,
    /// Cloud-to-rain autoconversion critical radius \[m\] (`9.3e-6`).
    pub rliq_crit: f64,
    /// Vertical velocity proxy governing critical IN concentration [m s-1] (`0.1`).
    pub wtot: f64,
    /// Menon et al. (2002) organic matter CCN exponent (`YDECLDP::RCCNOM`, `0.13`).
    pub rccnom: f64,
    /// Menon et al. (2002) sea-salt CCN exponent (`YDECLDP::RCCNSS`, `0.05`).
    pub rccnss: f64,
    /// Menon et al. (2002) sulfate CCN exponent (`YDECLDP::RCCNSU`, `0.50`).
    pub rccnsu: f64,
    /// Background liquid autoconversion critical mixing ratio [kg kg-1] (`YDECLDP::RCLCRIT`, `4.0e-4`).
    pub rclcrit: f64,
    /// Maximum in-cloud condensate mixing ratio cap [kg kg-1] (`YDECLDP::RCLDMAX`, `5.0e-3`).
    pub rcldmax: f64,
    /// Background snow autoconversion critical mixing ratio [kg kg-1] (`YDECLDP::RLCRITSNOW`, `2.0e-5`).
    pub rlcritsnow: f64,
    /// Default ice crystal number concentration [cm-3] (`YDECLDP::RNICE`, `0.027`).
    pub rnice: f64,
    /// Default prognostic CCN fallback [cm-3] when sea-salt/OM/sulfate vanish (`32.0`).
    pub ccn_default_prog_cm3: f64,
    /// Minimum climatological CCN floor [cm-3] in `AER_CLCLD` (`50.0`).
    pub ccn_min_clim_cm3: f64,
    /// Minimum cloud fraction threshold for `ZCLD` in prognostic `AER_CLD` (`0.001`).
    pub min_cloud_frac_prog: f64,
    /// Homogeneous ice nucleation upper temperature threshold \[K\] (`238.0`).
    pub t_homo_k: f64,
    /// Annual column mean sulfate mass concentration [ug m-3] (`1.02`).
    pub maermn_su: f64,
    /// Annual column mean sea-salt mass concentration [ug m-3] (`0.212`).
    pub maermn_ss: f64,
    /// Annual column mean desert dust mass concentration [ug m-3] (`1.01`).
    pub maermn_dd: f64,
    /// Annual column mean black carbon mass concentration [ug m-3] (`0.0305`).
    pub maermn_bc: f64,
    /// Annual column mean organic matter mass concentration [ug m-3] (`0.0305`).
    pub maermn_om: f64,
    /// Optical wavelength \[nm\] for `AER_CLCLD` AOD-to-mass lookup (`532.0` for `IWAVL=8` or `550.0`).
    pub optical_wavelength_nm: f64,
    /// Liou and Ou (1994) constant term (`326.3`).
    pub liou_ou_c0: f64,
    /// Liou and Ou (1994) linear term (`12.42`).
    pub liou_ou_c1: f64,
    /// Liou and Ou (1994) quadratic term (`0.197`).
    pub liou_ou_c2: f64,
    /// Liou and Ou (1994) cubic term (`0.0012`).
    pub liou_ou_c3: f64,
    /// Menon et al. (2002) log10 CCN regression intercept (`2.41`).
    pub menon_ccn_intercept: f64,
    /// Warm effective radius coefficient (`2.387e-10`).
    pub warm_re_coeff: f64,
    /// Ou-Liou to Sun-Rikus diameter conversion constant (`5.113e6`).
    pub ou_liou_d_offset: f64,
    /// Ou-Liou to Sun-Rikus diameter conversion slope (`2.809e3`).
    pub ou_liou_d_slope: f64,
    /// Ou-Liou to Sun-Rikus diameter conversion shift (`2.261e3`).
    pub ou_liou_d_shift: f64,
    /// Ren and MacKenzie critical supersaturation intercept (`2.349`).
    pub ren_scrit_intercept: f64,
    /// Ren and MacKenzie critical supersaturation temperature scale \[K\] (`259.0`).
    pub ren_scrit_temp_scale: f64,
    /// Ren and MacKenzie critical IN concentration prefactor (`5.4e10`).
    pub ren_ncrit_coeff: f64,
    /// Ren and MacKenzie critical IN temperature exponent (`5.415`).
    pub ren_ncrit_temp_exp: f64,
    /// Ice nucleation normalization scaling (`0.01`).
    pub ice_nucl_scale: f64,
    /// Autoconversion spherical mass prefactor (`1.333e6`).
    pub autoconv_sphere_prefactor: f64,
    /// Cube-root exponent (`0.333`).
    pub cube_root_exp: f64,
    /// Dry-to-water-vapor molecular weight ratio (`0.622`).
    pub eps_mol_ratio: f64,
}

const DEFAULT_CDNC_ACTIVATION_CONSTANTS: CdncActivationConstants = CdncActivationConstants {
    zepsec: 1.0e-10,
    zepstau: 1.0e-20,
    rho_ice: 900.0,
    rho_liq: 1000.0,
    rice_crit: 60.0e-6,
    rliq_crit: 9.3e-6,
    wtot: 0.1,
    rccnom: 0.13,
    rccnss: 0.05,
    rccnsu: 0.50,
    rclcrit: 4.0e-4,
    rcldmax: 5.0e-3,
    rlcritsnow: 2.0e-5,
    rnice: 0.027,
    ccn_default_prog_cm3: 32.0,
    ccn_min_clim_cm3: 50.0,
    min_cloud_frac_prog: 0.001,
    t_homo_k: 238.0,
    maermn_su: 1.02,
    maermn_ss: 0.212,
    maermn_dd: 1.01,
    maermn_bc: 0.0305,
    maermn_om: 0.0305,
    optical_wavelength_nm: 532.0,
    liou_ou_c0: 326.3,
    liou_ou_c1: 12.42,
    liou_ou_c2: 0.197,
    liou_ou_c3: 0.0012,
    menon_ccn_intercept: 2.41,
    warm_re_coeff: 2.387e-10,
    ou_liou_d_offset: 5.113e6,
    ou_liou_d_slope: 2.809e3,
    ou_liou_d_shift: 2.261e3,
    ren_scrit_intercept: 2.349,
    ren_scrit_temp_scale: 259.0,
    ren_ncrit_coeff: 5.4e10,
    ren_ncrit_temp_exp: 5.415,
    ice_nucl_scale: 0.01,
    autoconv_sphere_prefactor: 1.333e6,
    cube_root_exp: 0.333,
    eps_mol_ratio: 0.622,
};

impl Default for CdncActivationConstants {
    #[inline]
    fn default() -> Self {
        DEFAULT_CDNC_ACTIVATION_CONSTANTS
    }
}

impl CdncActivationConstants {
    /// Validate that all CDNC / IN activation constants are finite and in physical bounds.
    pub fn validate(&self) -> Result<()> {
        for (name, val) in [
            ("zepsec", self.zepsec),
            ("zepstau", self.zepstau),
            ("rho_ice", self.rho_ice),
            ("rho_liq", self.rho_liq),
            ("rice_crit", self.rice_crit),
            ("rliq_crit", self.rliq_crit),
            ("wtot", self.wtot),
            ("rclcrit", self.rclcrit),
            ("rcldmax", self.rcldmax),
            ("rlcritsnow", self.rlcritsnow),
            ("rnice", self.rnice),
            ("ccn_default_prog_cm3", self.ccn_default_prog_cm3),
            ("ccn_min_clim_cm3", self.ccn_min_clim_cm3),
            ("min_cloud_frac_prog", self.min_cloud_frac_prog),
            ("t_homo_k", self.t_homo_k),
            ("maermn_su", self.maermn_su),
            ("maermn_ss", self.maermn_ss),
            ("maermn_dd", self.maermn_dd),
            ("maermn_bc", self.maermn_bc),
            ("maermn_om", self.maermn_om),
            ("warm_re_coeff", self.warm_re_coeff),
            ("ou_liou_d_offset", self.ou_liou_d_offset),
            ("ou_liou_d_slope", self.ou_liou_d_slope),
            ("ou_liou_d_shift", self.ou_liou_d_shift),
            ("ren_scrit_temp_scale", self.ren_scrit_temp_scale),
            ("ren_ncrit_coeff", self.ren_ncrit_coeff),
            ("autoconv_sphere_prefactor", self.autoconv_sphere_prefactor),
            ("cube_root_exp", self.cube_root_exp),
            ("eps_mol_ratio", self.eps_mol_ratio),
        ] {
            if !val.is_finite() || val <= 0.0 {
                return Err(FullposError::InvalidArgument(format!(
                    "CdncActivationConstants.{name} must be finite and positive, got {val}"
                )));
            }
        }
        for (name, val) in [
            ("rccnom", self.rccnom),
            ("rccnss", self.rccnss),
            ("rccnsu", self.rccnsu),
            ("ren_ncrit_temp_exp", self.ren_ncrit_temp_exp),
            ("ice_nucl_scale", self.ice_nucl_scale),
        ] {
            if !val.is_finite() || val < 0.0 {
                return Err(FullposError::InvalidArgument(format!(
                    "CdncActivationConstants.{name} must be finite and non-negative, got {val}"
                )));
            }
        }
        for (name, val) in [
            ("liou_ou_c0", self.liou_ou_c0),
            ("liou_ou_c1", self.liou_ou_c1),
            ("liou_ou_c2", self.liou_ou_c2),
            ("liou_ou_c3", self.liou_ou_c3),
            ("menon_ccn_intercept", self.menon_ccn_intercept),
            ("ren_scrit_intercept", self.ren_scrit_intercept),
        ] {
            if !val.is_finite() {
                return Err(FullposError::InvalidArgument(format!(
                    "CdncActivationConstants.{name} must be finite, got {val}"
                )));
            }
        }
        if self.eps_mol_ratio >= 1.0 {
            return Err(FullposError::InvalidArgument(format!(
                "CdncActivationConstants.eps_mol_ratio must be in (0, 1), got {}",
                self.eps_mol_ratio
            )));
        }
        if self.optical_wavelength_nm != 532.0 && self.optical_wavelength_nm != 550.0 {
            return Err(FullposError::InvalidArgument(format!(
                "CdncActivationConstants.optical_wavelength_nm must be 532.0 or 550.0, got {}",
                self.optical_wavelength_nm
            )));
        }
        Ok(())
    }

    /// Return `true` when every field equals the OpenIFS CY50R1 default bit-for-bit.
    #[inline]
    pub fn is_default(&self) -> bool {
        *self == DEFAULT_CDNC_ACTIVATION_CONSTANTS
    }
}

/// Output batch for `AER_CLD` and `AER_CLCLD` CDNC / IN microphysics activation.
#[derive(Debug, Clone, PartialEq)]
pub struct CdncActivationBatch<T> {
    /// Critical liquid water mixing ratio for autoconversion `[kg kg-1]`.
    pub plcrit_aer: Vec<T>,
    /// Critical ice water mixing ratio for autoconversion `[kg kg-1]`.
    pub picrit_aer: Vec<T>,
    /// Liquid cloud droplet effective radius `[m]` (`PRE_LIQ`).
    pub pre_liq: Vec<T>,
    /// Ice crystal effective radius `[um]` (`PRE_ICE`).
    pub pre_ice: Vec<T>,
    /// Liquid cloud condensation nuclei concentration `[cm-3]` (`PCCN`).
    pub pccn: Vec<T>,
    /// Ice crystal number concentration `[cm-3]` (`PNICE`).
    pub pnice: Vec<T>,
}

impl<T> Default for CdncActivationBatch<T> {
    fn default() -> Self {
        Self {
            plcrit_aer: Vec::new(),
            picrit_aer: Vec::new(),
            pre_liq: Vec::new(),
            pre_ice: Vec::new(),
            pccn: Vec::new(),
            pnice: Vec::new(),
        }
    }
}

// ---------------------------------------------------------------------------
// Shared tile conversion helpers (zero per-column heap allocation)
// ---------------------------------------------------------------------------

#[inline(always)]
fn load_tile<T: FullposFloat>(src: &[T], dst: &mut [f64], len: usize) {
    for j in 0..len {
        dst[j] = src[j].to_f64();
    }
}

#[inline(always)]
fn store_tile<T: FullposFloat>(dst: &mut ColTileMut<'_, T>, k: usize, src: &[f64], len: usize) {
    let row = dst.level_mut(k);
    for j in 0..len {
        row[j] = T::from_f64(src[j]);
    }
}

#[inline]
fn resolve_sza_constants(
    solar_constants: Option<&SolarZenithConstants>,
) -> Result<SolarZenithConstants> {
    match solar_constants {
        Some(c) => {
            c.validate()?;
            Ok(*c)
        }
        None => Ok(DEFAULT_SOLAR_ZENITH_CONSTANTS),
    }
}

#[inline]
fn resolve_liq_constants(
    liq_constants: Option<&LiquidEffectiveRadiusConstants>,
) -> Result<LiquidEffectiveRadiusConstants> {
    match liq_constants {
        Some(c) => {
            c.validate()?;
            Ok(*c)
        }
        None => Ok(DEFAULT_LIQUID_EFFECTIVE_RADIUS_CONSTANTS),
    }
}

#[inline]
fn resolve_ice_constants(
    ice_constants: Option<&IceEffectiveRadiusConstants>,
) -> Result<IceEffectiveRadiusConstants> {
    match ice_constants {
        Some(c) => {
            c.validate()?;
            Ok(*c)
        }
        None => Ok(DEFAULT_ICE_EFFECTIVE_RADIUS_CONSTANTS),
    }
}

#[inline]
fn resolve_cdnc_constants(
    cdnc_constants: Option<&CdncActivationConstants>,
) -> Result<CdncActivationConstants> {
    match cdnc_constants {
        Some(c) => {
            c.validate()?;
            Ok(*c)
        }
        None => Ok(DEFAULT_CDNC_ACTIVATION_CONSTANTS),
    }
}

// ---------------------------------------------------------------------------
// 2. COS_SZA: single non-generic f64 core + tiled batch wrapper
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
struct CosSzaParams {
    sin_decl: f64,
    cos_decl: f64,
    solar_time_rad: f64,
    cos_solar_time: f64,
    sin_solar_time: f64,
    half_dt_rad: f64,
    solar_time_start: f64,
    solar_time_end: f64,
    tan_decl: f64,
    radiation_timestep: bool,
    average_sza: bool,
    min_cos_lat_eps: f64,
    min_hour_angle_span_rad: f64,
}

#[inline(never)]
fn cos_sza_point_f64(sin_lat: f64, lon_rad: f64, p: &CosSzaParams) -> f64 {
    if !sin_lat.is_finite() || !lon_rad.is_finite() {
        return f64::NAN;
    }
    let cos_lat = clamp_min_nan(1.0 - sin_lat * sin_lat, 0.0).sqrt();
    let sin_dec_sin_lat = p.sin_decl * sin_lat;
    let cos_dec_cos_lat = p.cos_decl * cos_lat;

    if !p.average_sza {
        return clamp_min_nan(
            sin_dec_sin_lat - p.cos_decl * p.cos_solar_time * cos_lat * lon_rad.cos()
                + p.cos_decl * p.sin_solar_time * cos_lat * lon_rad.sin(),
            0.0,
        );
    }

    let cos_ha_sunset = -p.tan_decl * sin_lat / clamp_min_nan(cos_lat, p.min_cos_lat_eps);
    if cos_ha_sunset > 1.0 {
        return 0.0;
    }

    let shift = if p.solar_time_rad + lon_rad < 2.0 * RPI {
        RPI
    } else {
        3.0 * RPI
    };
    let mut ha_start = p.solar_time_start + lon_rad - shift;
    let mut ha_end = p.solar_time_end + lon_rad - shift;

    if cos_ha_sunset >= -1.0 {
        let ha_sunset = cos_ha_sunset.acos();
        if ha_end <= -ha_sunset || ha_start >= ha_sunset {
            return 0.0;
        }
        ha_start = clamp_nan(ha_start, -ha_sunset, ha_sunset);
        ha_end = clamp_nan(ha_end, -ha_sunset, ha_sunset);
    }

    let mu0 = if p.radiation_timestep {
        let span = ha_end - ha_start;
        if span > p.min_hour_angle_span_rad {
            sin_dec_sin_lat + (cos_dec_cos_lat * (ha_end.sin() - ha_start.sin())) / span
        } else {
            0.0
        }
    } else {
        (sin_dec_sin_lat * (ha_end - ha_start) + cos_dec_cos_lat * (ha_end.sin() - ha_start.sin()))
            / (2.0 * p.half_dt_rad)
    };
    clamp_min_nan(mu0, 0.0)
}

/// Compute cosine of solar zenith angle following OpenIFS CY50R1 `cos_sza.F90`.
#[allow(clippy::too_many_arguments)]
pub fn diagnose_cos_sza_batch_with_constants<T: FullposFloat>(
    sin_lat: &[T],
    lon_rad: &[T],
    sin_decl: f64,
    cos_decl: f64,
    solar_time_rad: f64,
    timestep_s: f64,
    nradfr: usize,
    radiation_timestep: bool,
    average_sza: bool,
    centred_time_sza: bool,
    solar_constants: Option<&SolarZenithConstants>,
) -> Result<Vec<T>> {
    verify_len("lon_rad", lon_rad, sin_lat.len())?;
    let c = resolve_sza_constants(solar_constants)?;
    if average_sza && !centred_time_sza {
        return Err(FullposError::InvalidArgument(
            "cos_sza requires centred_time_sza=true when average_sza=true".to_owned(),
        ));
    }
    for (name, val) in [
        ("sin_decl", sin_decl),
        ("cos_decl", cos_decl),
        ("solar_time_rad", solar_time_rad),
        ("timestep_s", timestep_s),
    ] {
        if !val.is_finite() {
            return Err(FullposError::InvalidArgument(format!(
                "cos_sza {name} must be finite, got {val}"
            )));
        }
    }
    if average_sza && timestep_s <= 0.0 {
        return Err(FullposError::InvalidArgument(format!(
            "cos_sza timestep_s must be positive when average_sza=true, got {timestep_s}"
        )));
    }
    if average_sza && radiation_timestep && nradfr == 0 {
        return Err(FullposError::InvalidArgument(
            "cos_sza nradfr must be >= 1 for radiation_timestep=true".to_owned(),
        ));
    }

    let half_dt_rad = if radiation_timestep {
        timestep_s * (nradfr as f64) * RPI / c.rday
    } else {
        timestep_s * RPI / c.rday
    };
    let params = CosSzaParams {
        sin_decl,
        cos_decl,
        solar_time_rad,
        cos_solar_time: solar_time_rad.cos(),
        sin_solar_time: solar_time_rad.sin(),
        half_dt_rad,
        solar_time_start: solar_time_rad - half_dt_rad,
        solar_time_end: solar_time_rad + half_dt_rad,
        tan_decl: sin_decl / clamp_min_nan(cos_decl, c.min_cos_decl_eps),
        radiation_timestep,
        average_sza,
        min_cos_lat_eps: c.min_cos_lat_eps,
        min_hour_angle_span_rad: c.min_hour_angle_span_rad,
    };

    eval_pointwise_tiled(sin_lat.len(), |i| {
        cos_sza_point_f64(sin_lat[i].to_f64(), lon_rad[i].to_f64(), &params)
    })
}

/// Compute cosine of solar zenith angle using default OpenIFS CY50R1 constants.
#[allow(clippy::too_many_arguments)]
pub fn diagnose_cos_sza_batch<T: FullposFloat>(
    sin_lat: &[T],
    lon_rad: &[T],
    sin_decl: f64,
    cos_decl: f64,
    solar_time_rad: f64,
    timestep_s: f64,
    nradfr: usize,
    radiation_timestep: bool,
    average_sza: bool,
    centred_time_sza: bool,
) -> Result<Vec<T>> {
    diagnose_cos_sza_batch_with_constants(
        sin_lat,
        lon_rad,
        sin_decl,
        cos_decl,
        solar_time_rad,
        timestep_s,
        nradfr,
        radiation_timestep,
        average_sza,
        centred_time_sza,
        None,
    )
}

// ---------------------------------------------------------------------------
// 3. LIQUID_EFFECTIVE_RADIUS: single non-generic f64 core
// ---------------------------------------------------------------------------

#[inline(never)]
fn liquid_effective_radius_precompute_tile_f64(
    land_frac: &[f64],
    ccn_land: Option<&[f64]>,
    ccn_sea: Option<&[f64]>,
    pert: Option<&[f64]>,
    ntot_out: &mut [f64],
    disp_out: &mut [f64],
    ratio_out: &mut [f64],
    len: usize,
    use_ccn_land_field: bool,
    use_ccn_sea_field: bool,
    c: &LiquidEffectiveRadiusConstants,
) {
    for j in 0..len {
        if !land_frac[j].is_finite() {
            ntot_out[j] = f64::NAN;
            disp_out[j] = f64::NAN;
            ratio_out[j] = f64::NAN;
            continue;
        }
        let is_sea = land_frac[j] < c.land_threshold;
        let (mut ntot_cm3, disp) = if is_sea {
            let ccn = if use_ccn_sea_field {
                ccn_sea.map_or(c.rccnsea, |s| s[j])
            } else {
                c.rccnsea
            };
            let n = c.martin_sea_c2 * ccn * ccn + c.martin_sea_c1 * ccn + c.martin_sea_c0;
            (n, c.rratsea)
        } else {
            let ccn = if use_ccn_land_field {
                ccn_land.map_or(c.rccnlnd, |s| s[j])
            } else {
                c.rccnlnd
            };
            let n = c.martin_land_c2 * ccn * ccn + c.martin_land_c1 * ccn + c.martin_land_c0;
            (n, c.rratland)
        };
        if let Some(p_arr) = pert {
            ntot_cm3 *= (c.spp_mu + c.spp_xmag * p_arr[j]).exp();
        }
        ntot_out[j] = ntot_cm3;
        disp_out[j] = disp;
        ratio_out[j] = (c.rratdri / disp).powf(c.cube_root_exp);
    }
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn liquid_effective_radius_row_f64(
    scheme: LiquidEffectiveRadiusScheme,
    p: &[f64],
    t: &[f64],
    cc: &[f64],
    ql: &[f64],
    qr: &[f64],
    land_frac: &[f64],
    ntot_tile: &[f64],
    disp_tile: &[f64],
    ratio_tile: &[f64],
    out: &mut [f64],
    len: usize,
    rd: f64,
    c: &LiquidEffectiveRadiusConstants,
) {
    match scheme {
        LiquidEffectiveRadiusScheme::Pressure => {
            for j in 0..len {
                out[j] =
                    c.era15_base_re_um + (c.era15_ref_pressure_pa - p[j]) * c.era15_pressure_slope;
            }
        }
        LiquidEffectiveRadiusScheme::LandSea => {
            for j in 0..len {
                out[j] = if !land_frac[j].is_finite() {
                    f64::NAN
                } else if land_frac[j] < c.land_threshold {
                    c.sea_fixed_re_um
                } else {
                    c.land_fixed_re_um
                };
            }
        }
        LiquidEffectiveRadiusScheme::Martin => {
            let four_pi = 4.0 * RPI;
            for j in 0..len {
                let cc_val = cc[j];
                let q_tot = ql[j] + qr[j];
                if !cc_val.is_finite()
                    || !q_tot.is_finite()
                    || !p[j].is_finite()
                    || !t[j].is_finite()
                    || p[j] <= 0.0
                    || t[j] <= 0.0
                    || !ratio_tile[j].is_finite()
                    || !ntot_tile[j].is_finite()
                    || !disp_tile[j].is_finite()
                {
                    out[j] = f64::NAN;
                } else if cc_val >= c.min_cloud_frac && q_tot > 0.0 {
                    let air_density_gm3 = 1000.0 * p[j] / (rd * t[j]);
                    let lwc_gm3 = air_density_gm3 * ql[j] / cc_val;
                    let rwc_gm3 = air_density_gm3 * qr[j] / cc_val;
                    let wood_factor = if lwc_gm3 > c.repscw {
                        let rain_ratio = rwc_gm3 / lwc_gm3;
                        (1.0 + rain_ratio).powf(c.wood_drizzle_exp)
                            / (1.0 + c.wood_drizzle_coeff * ratio_tile[j] * rain_ratio)
                    } else {
                        1.0
                    };
                    let re_cubed =
                        (3.0 * (lwc_gm3 + rwc_gm3)) / (four_pi * ntot_tile[j] * disp_tile[j]);
                    if !re_cubed.is_finite() || !wood_factor.is_finite() {
                        out[j] = f64::NAN;
                    } else if re_cubed > c.replog {
                        let raw_re = wood_factor * 100.0 * (c.cube_root_exp * re_cubed.ln()).exp();
                        out[j] = clamp_nan(raw_re, c.min_re_um, c.max_re_um);
                    } else {
                        out[j] = c.min_re_um;
                    }
                } else {
                    out[j] = c.min_re_um;
                }
            }
        }
    }
}

/// Diagnose liquid cloud effective radius \[um\] following OpenIFS CY50R1 `liquid_effective_radius.F90`.
#[allow(clippy::too_many_arguments)]
pub fn diagnose_liquid_effective_radius_batch_with_constants<T: FullposFloat>(
    pressure: &[T],
    temperature: &[T],
    cloud_frac: &[T],
    q_liq: &[T],
    q_rain: &[T],
    land_frac: &[T],
    ccn_land: Option<&[T]>,
    ccn_sea: Option<&[T]>,
    pert: Option<&[T]>,
    nlev: usize,
    ncol: usize,
    scheme: LiquidEffectiveRadiusScheme,
    use_ccn_land_field: bool,
    use_ccn_sea_field: bool,
    liq_constants: Option<&LiquidEffectiveRadiusConstants>,
    constants: Option<&ThermodynamicConstants>,
) -> Result<Vec<T>> {
    verify_nlev_min(
        "diagnose_liquid_effective_radius_batch_with_constants",
        nlev,
        1,
    )?;
    let total = nlev * ncol;
    verify_all_lens(
        &[
            ("pressure", pressure),
            ("temperature", temperature),
            ("cloud_frac", cloud_frac),
            ("q_liq", q_liq),
            ("q_rain", q_rain),
        ],
        total,
    )?;
    verify_len("land_frac", land_frac, ncol)?;
    if let Some(arr) = ccn_land {
        verify_len("ccn_land", arr, ncol)?;
    }
    if let Some(arr) = ccn_sea {
        verify_len("ccn_sea", arr, ncol)?;
    }
    if let Some(arr) = pert {
        verify_len("pert", arr, ncol)?;
    }
    let c = resolve_liq_constants(liq_constants)?;
    let tc: CustomThermo = resolve_custom_thermo(constants)?;
    let rd = tc.rd();
    if ncol == 0 {
        return Ok(Vec::new());
    }

    let mut out = vec![T::ZERO; total];
    let (par, tile_cols) = adaptive_tile_plan(ncol, ncol.saturating_mul(nlev));
    let tiles = split_col_tiles(&mut out, nlev, ncol, tile_cols)?;

    let run_tile = |mut tile: ColTileMut<'_, T>| -> Result<()> {
        let col_start = tile.col_start();
        let col_end = tile.col_end();
        let len = tile.width();
        validate_top_down_tile(
            "diagnose_liquid_effective_radius_batch_with_constants",
            ncol,
            col_start,
            len,
            &[TopDownOrderField {
                name: "pressure",
                slice: pressure,
                nlev,
                order: VerticalOrder::Pressure,
            }],
        )?;
        let mut p_buf = [0.0_f64; STREAM_TILE_COLS];
        let mut t_buf = [0.0_f64; STREAM_TILE_COLS];
        let mut cc_buf = [0.0_f64; STREAM_TILE_COLS];
        let mut ql_buf = [0.0_f64; STREAM_TILE_COLS];
        let mut qr_buf = [0.0_f64; STREAM_TILE_COLS];
        let mut land_buf = [0.0_f64; STREAM_TILE_COLS];
        let mut ccn_l_buf = [0.0_f64; STREAM_TILE_COLS];
        let mut ccn_s_buf = [0.0_f64; STREAM_TILE_COLS];
        let mut pert_buf = [0.0_f64; STREAM_TILE_COLS];
        let mut ntot_buf = [0.0_f64; STREAM_TILE_COLS];
        let mut disp_buf = [0.0_f64; STREAM_TILE_COLS];
        let mut ratio_buf = [0.0_f64; STREAM_TILE_COLS];
        let mut out_buf = [0.0_f64; STREAM_TILE_COLS];

        load_tile(&land_frac[col_start..col_end], &mut land_buf, len);
        let ccn_l_opt = ccn_land.map(|s| {
            load_tile(&s[col_start..col_end], &mut ccn_l_buf, len);
            &ccn_l_buf[..len]
        });
        let ccn_s_opt = ccn_sea.map(|s| {
            load_tile(&s[col_start..col_end], &mut ccn_s_buf, len);
            &ccn_s_buf[..len]
        });
        let pert_opt = pert.map(|s| {
            load_tile(&s[col_start..col_end], &mut pert_buf, len);
            &pert_buf[..len]
        });

        if matches!(scheme, LiquidEffectiveRadiusScheme::Martin) {
            liquid_effective_radius_precompute_tile_f64(
                &land_buf[..len],
                ccn_l_opt,
                ccn_s_opt,
                pert_opt,
                &mut ntot_buf,
                &mut disp_buf,
                &mut ratio_buf,
                len,
                use_ccn_land_field,
                use_ccn_sea_field,
                &c,
            );
        }

        for k in 0..nlev {
            let row = k * ncol + col_start;
            let row_end = row + len;
            load_tile(&pressure[row..row_end], &mut p_buf, len);
            if matches!(scheme, LiquidEffectiveRadiusScheme::Martin) {
                load_tile(&temperature[row..row_end], &mut t_buf, len);
                load_tile(&cloud_frac[row..row_end], &mut cc_buf, len);
                load_tile(&q_liq[row..row_end], &mut ql_buf, len);
                load_tile(&q_rain[row..row_end], &mut qr_buf, len);
            }
            liquid_effective_radius_row_f64(
                scheme,
                &p_buf,
                &t_buf,
                &cc_buf,
                &ql_buf,
                &qr_buf,
                &land_buf,
                &ntot_buf,
                &disp_buf,
                &ratio_buf,
                &mut out_buf,
                len,
                rd,
                &c,
            );
            store_tile(&mut tile, k, &out_buf, len);
        }
        Ok(())
    };
    fullpos_core::streaming::try_par_for_each_vec(tiles, par, run_tile)?;

    Ok(out)
}

/// Diagnose liquid cloud effective radius \[um\] with default CY50R1 constants.
#[allow(clippy::too_many_arguments)]
pub fn diagnose_liquid_effective_radius_batch<T: FullposFloat>(
    pressure: &[T],
    temperature: &[T],
    cloud_frac: &[T],
    q_liq: &[T],
    q_rain: &[T],
    land_frac: &[T],
    ccn_land: Option<&[T]>,
    ccn_sea: Option<&[T]>,
    pert: Option<&[T]>,
    nlev: usize,
    ncol: usize,
    scheme: LiquidEffectiveRadiusScheme,
) -> Result<Vec<T>> {
    diagnose_liquid_effective_radius_batch_with_constants(
        pressure,
        temperature,
        cloud_frac,
        q_liq,
        q_rain,
        land_frac,
        ccn_land,
        ccn_sea,
        pert,
        nlev,
        ncol,
        scheme,
        true,
        true,
        None,
        None,
    )
}

// ---------------------------------------------------------------------------
// 4. ICE_EFFECTIVE_RADIUS: single non-generic f64 core
// ---------------------------------------------------------------------------

#[inline(never)]
fn ice_effective_radius_precompute_tile_f64(
    sin_lat: &[f64],
    pert: Option<&[f64]>,
    min_diam_out: &mut [f64],
    spp_scale_out: &mut [f64],
    len: usize,
    lat_varying_min_ice: bool,
    c: &IceEffectiveRadiusConstants,
) {
    for j in 0..len {
        min_diam_out[j] = if lat_varying_min_ice {
            let g = sin_lat[j];
            if !g.is_finite() {
                f64::NAN
            } else {
                c.min_polar_diameter_um
                    + (c.rminice - c.min_polar_diameter_um) * clamp_nan(g, -1.0, 1.0).asin().cos()
            }
        } else {
            c.rminice
        };
        spp_scale_out[j] = match pert {
            Some(p_arr) => (c.spp_mu + c.spp_xmag * p_arr[j]).exp(),
            None => 1.0,
        };
    }
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn ice_effective_radius_row_f64(
    scheme: IceEffectiveRadiusScheme,
    p: &[f64],
    t: &[f64],
    cc: &[f64],
    qi: &[f64],
    qs: &[f64],
    min_diam_tile: &[f64],
    spp_scale_tile: &[f64],
    out: &mut [f64],
    len: usize,
    pertpar: bool,
    rd: f64,
    rtt: f64,
    c: &IceEffectiveRadiusConstants,
) {
    match scheme {
        IceEffectiveRadiusScheme::Fixed => {
            for j in 0..len {
                out[j] = c.fixed_re_um;
            }
        }
        IceEffectiveRadiusScheme::LiouOu | IceEffectiveRadiusScheme::LiouOuJakobKlein => {
            let (lo, hi) = if matches!(scheme, IceEffectiveRadiusScheme::LiouOu) {
                (c.liou_ou_min_um, c.liou_ou_max_um)
            } else {
                (c.jakob_klein_min_um, c.jakob_klein_max_um)
            };
            for j in 0..len {
                if !p[j].is_finite() || !t[j].is_finite() || p[j] <= 0.0 || t[j] <= 0.0 {
                    out[j] = f64::NAN;
                    continue;
                }
                let tc = clamp_max_nan(t[j] - rtt, c.max_temp_c);
                let mut re =
                    c.liou_ou_c0 + tc * (c.liou_ou_c1 + tc * (c.liou_ou_c2 + tc * c.liou_ou_c3));
                if pertpar {
                    re *= c.rfacdice;
                }
                out[j] = clamp_nan(re, lo, hi);
            }
        }
        IceEffectiveRadiusScheme::SunRikus => {
            let default_re_um = c.default_diameter_um * c.rre2de;
            for j in 0..len {
                let cc_val = cc[j];
                let q_tot = qi[j] + qs[j];
                if !cc_val.is_finite()
                    || !q_tot.is_finite()
                    || !p[j].is_finite()
                    || !t[j].is_finite()
                    || p[j] <= 0.0
                    || t[j] <= 0.0
                    || !min_diam_tile[j].is_finite()
                    || !spp_scale_tile[j].is_finite()
                {
                    out[j] = f64::NAN;
                } else if cc_val > c.min_cloud_frac && q_tot > 0.0 {
                    let air_density_gm3 = 1000.0 * p[j] / (rd * t[j]);
                    let iwc_gm3 = air_density_gm3 * q_tot / cc_val;
                    let tc = t[j] - rtt;
                    let aiwc = c.sun_rikus_a_coeff * iwc_gm3.powf(c.sun_rikus_a_exp);
                    let biwc = c.sun_rikus_b_coeff * iwc_gm3.powf(c.sun_rikus_b_exp);
                    let mut diam_um = (c.sun_rikus_t_offset_c0 + c.sun_rikus_t_slope * tc)
                        * (aiwc + biwc * (t[j] - c.sun_rikus_t_ref_k));
                    diam_um *= spp_scale_tile[j];
                    diam_um = clamp_nan(diam_um, min_diam_tile[j], c.max_diameter_um);
                    out[j] = diam_um * c.rre2de;
                } else {
                    out[j] = default_re_um;
                }
            }
        }
    }
}

/// Diagnose ice cloud effective radius \[um\] following OpenIFS CY50R1 `ice_effective_radius.F90`.
#[allow(clippy::too_many_arguments)]
pub fn diagnose_ice_effective_radius_batch_with_constants<T: FullposFloat>(
    pressure: &[T],
    temperature: &[T],
    cloud_frac: &[T],
    q_ice: &[T],
    q_snow: &[T],
    sin_lat: &[T],
    pert: Option<&[T]>,
    nlev: usize,
    ncol: usize,
    scheme: IceEffectiveRadiusScheme,
    lat_varying_min_ice: bool,
    pertpar: bool,
    ice_constants: Option<&IceEffectiveRadiusConstants>,
    constants: Option<&ThermodynamicConstants>,
) -> Result<Vec<T>> {
    verify_nlev_min(
        "diagnose_ice_effective_radius_batch_with_constants",
        nlev,
        1,
    )?;
    let total = nlev * ncol;
    verify_all_lens(
        &[
            ("pressure", pressure),
            ("temperature", temperature),
            ("cloud_frac", cloud_frac),
            ("q_ice", q_ice),
            ("q_snow", q_snow),
        ],
        total,
    )?;
    verify_len("sin_lat", sin_lat, ncol)?;
    if let Some(arr) = pert {
        verify_len("pert", arr, ncol)?;
    }
    let c = resolve_ice_constants(ice_constants)?;
    let tc: CustomThermo = resolve_custom_thermo(constants)?;
    let rd = tc.rd();
    let rtt = tc.t_ref();
    if ncol == 0 {
        return Ok(Vec::new());
    }

    let mut out = vec![T::ZERO; total];
    let (par, tile_cols) = adaptive_tile_plan(ncol, ncol.saturating_mul(nlev));
    let tiles = split_col_tiles(&mut out, nlev, ncol, tile_cols)?;

    let run_tile = |mut tile: ColTileMut<'_, T>| -> Result<()> {
        let col_start = tile.col_start();
        let col_end = tile.col_end();
        let len = tile.width();
        validate_top_down_tile(
            "diagnose_ice_effective_radius_batch_with_constants",
            ncol,
            col_start,
            len,
            &[TopDownOrderField {
                name: "pressure",
                slice: pressure,
                nlev,
                order: VerticalOrder::Pressure,
            }],
        )?;
        let mut p_buf = [0.0_f64; STREAM_TILE_COLS];
        let mut t_buf = [0.0_f64; STREAM_TILE_COLS];
        let mut cc_buf = [0.0_f64; STREAM_TILE_COLS];
        let mut qi_buf = [0.0_f64; STREAM_TILE_COLS];
        let mut qs_buf = [0.0_f64; STREAM_TILE_COLS];
        let mut sin_lat_buf = [0.0_f64; STREAM_TILE_COLS];
        let mut pert_buf = [0.0_f64; STREAM_TILE_COLS];
        let mut min_diam_buf = [0.0_f64; STREAM_TILE_COLS];
        let mut spp_scale_buf = [1.0_f64; STREAM_TILE_COLS];
        let mut out_buf = [0.0_f64; STREAM_TILE_COLS];

        if matches!(scheme, IceEffectiveRadiusScheme::SunRikus) {
            load_tile(&sin_lat[col_start..col_end], &mut sin_lat_buf, len);
            let pert_opt = pert.map(|s| {
                load_tile(&s[col_start..col_end], &mut pert_buf, len);
                &pert_buf[..len]
            });
            ice_effective_radius_precompute_tile_f64(
                &sin_lat_buf[..len],
                pert_opt,
                &mut min_diam_buf,
                &mut spp_scale_buf,
                len,
                lat_varying_min_ice,
                &c,
            );
        }

        for k in 0..nlev {
            let row = k * ncol + col_start;
            let row_end = row + len;
            match scheme {
                IceEffectiveRadiusScheme::Fixed => {}
                IceEffectiveRadiusScheme::LiouOu | IceEffectiveRadiusScheme::LiouOuJakobKlein => {
                    load_tile(&pressure[row..row_end], &mut p_buf, len);
                    load_tile(&temperature[row..row_end], &mut t_buf, len);
                }
                IceEffectiveRadiusScheme::SunRikus => {
                    load_tile(&pressure[row..row_end], &mut p_buf, len);
                    load_tile(&temperature[row..row_end], &mut t_buf, len);
                    load_tile(&cloud_frac[row..row_end], &mut cc_buf, len);
                    load_tile(&q_ice[row..row_end], &mut qi_buf, len);
                    load_tile(&q_snow[row..row_end], &mut qs_buf, len);
                }
            }
            ice_effective_radius_row_f64(
                scheme,
                &p_buf,
                &t_buf,
                &cc_buf,
                &qi_buf,
                &qs_buf,
                &min_diam_buf,
                &spp_scale_buf,
                &mut out_buf,
                len,
                pertpar,
                rd,
                rtt,
                &c,
            );
            store_tile(&mut tile, k, &out_buf, len);
        }
        Ok(())
    };
    fullpos_core::streaming::try_par_for_each_vec(tiles, par, run_tile)?;

    Ok(out)
}

/// Diagnose ice cloud effective radius \[um\] using default CY50R1 constants.
#[allow(clippy::too_many_arguments)]
pub fn diagnose_ice_effective_radius_batch<T: FullposFloat>(
    pressure: &[T],
    temperature: &[T],
    cloud_frac: &[T],
    q_ice: &[T],
    q_snow: &[T],
    sin_lat: &[T],
    pert: Option<&[T]>,
    nlev: usize,
    ncol: usize,
    scheme: IceEffectiveRadiusScheme,
) -> Result<Vec<T>> {
    diagnose_ice_effective_radius_batch_with_constants(
        pressure,
        temperature,
        cloud_frac,
        q_ice,
        q_snow,
        sin_lat,
        pert,
        nlev,
        ncol,
        scheme,
        true,
        false,
        None,
        None,
    )
}

// ---------------------------------------------------------------------------
// 5. AER_CLD & AER_CLCLD: shared warm/ice microphysics f64 kernels
// ---------------------------------------------------------------------------

#[inline(always)]
fn warm_activation_from_ccn(
    pccn: f64,
    zrho: f64,
    zcld: f64,
    c: &CdncActivationConstants,
) -> (f64, f64) {
    let pre_liq = (c.warm_re_coeff * zrho * zcld / pccn).powf(c.cube_root_exp);
    let rliq_c3 = c.rliq_crit * c.rliq_crit * c.rliq_crit;
    let plcrit_raw = c.autoconv_sphere_prefactor * RPI * c.rho_liq * pccn * rliq_c3 / zrho;
    let plcrit_aer = clamp_nan(plcrit_raw, 0.1 * c.rclcrit, 10.0 * c.rclcrit);
    (pre_liq, plcrit_aer)
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn ice_activation_point(
    pt: f64,
    pap: f64,
    pi: f64,
    pa: f64,
    zqs: f64,
    zrho: f64,
    maer_su: f64,
    maer_bc: f64,
    maer_dd: f64,
    rtt: f64,
    c: &CdncActivationConstants,
) -> (f64, f64, f64) {
    if !pt.is_finite()
        || !pap.is_finite()
        || !pi.is_finite()
        || !pa.is_finite()
        || !zqs.is_finite()
        || !zrho.is_finite()
        || !maer_su.is_finite()
        || !maer_bc.is_finite()
        || !maer_dd.is_finite()
    {
        return (f64::NAN, f64::NAN, f64::NAN);
    }
    let zicenucl = clamp_min_nan(
        c.ice_nucl_scale * (maer_su + maer_bc + maer_dd)
            / (c.maermn_su + c.maermn_bc + c.maermn_dd),
        0.0,
    );
    let ztempc = pt - rtt;
    let mut pre_ice = clamp_min_nan(
        0.5 * (c.liou_ou_c0
            + ztempc * (c.liou_ou_c1 + ztempc * (c.liou_ou_c2 + ztempc * c.liou_ou_c3))),
        0.0,
    );
    pre_ice = clamp_min_nan(
        (c.ou_liou_d_offset + c.ou_liou_d_slope * pre_ice.powi(3)).sqrt() - c.ou_liou_d_shift,
        0.0,
    )
    .powf(c.cube_root_exp);
    pre_ice = clamp_min_nan(pre_ice, 1.0);
    let mut pnice = c.rnice;
    let picrit_aer;

    if pt < c.t_homo_k && pi > c.zepsec {
        let zscrithomo = c.ren_scrit_intercept - pt / c.ren_scrit_temp_scale;
        let zsvp = clamp_min_nan(zqs * pap / c.eps_mol_ratio, c.zepsec);
        let zncrit_ren = (c.ren_ncrit_coeff
            * c.wtot.powf(1.5)
            * pap.powf(1.5)
            * (zscrithomo / (zscrithomo - 1.0)).powf(1.5)
            / (pt.powf(c.ren_ncrit_temp_exp) * (1.5 * zsvp).sqrt()))
            / 1.0e6;
        let zcld = clamp_nan(pi / clamp_min_nan(pa, c.zepsec), 0.0, c.rcldmax);
        let znicehomo = if !zcld.is_finite() {
            f64::NAN
        } else if zcld > c.zepsec {
            (0.75 * zrho * zcld / (RPI * c.rho_ice * 1.0e-18 * pre_ice.powi(3))) / 1.0e6
        } else {
            0.0
        };
        pnice = if !zicenucl.is_finite() || !zncrit_ren.is_finite() {
            f64::NAN
        } else if zicenucl < zncrit_ren {
            zicenucl + (1.0 - zicenucl / zncrit_ren) * znicehomo
        } else {
            zicenucl
        };
        pre_ice = if !pnice.is_finite() {
            f64::NAN
        } else if pnice > 0.0 {
            (0.75 * zrho * zcld / (RPI * c.rho_ice * 1.0e6 * pnice)).powf(c.cube_root_exp) * 1.0e6
        } else {
            0.0
        };
        let rice_c3 = c.rice_crit * c.rice_crit * c.rice_crit;
        let picrit_raw = c.autoconv_sphere_prefactor * RPI * c.rho_ice * pnice * rice_c3 / zrho;
        picrit_aer = clamp_nan(picrit_raw, 0.1 * c.rlcritsnow, 10.0 * c.rlcritsnow);
    } else {
        picrit_aer = c.rlcritsnow;
    }

    (pnice, pre_ice, picrit_aer)
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn aer_cld_row_f64(
    aero_ss: &[f64],
    aero_om: &[f64],
    aero_bc: &[f64],
    aero_su: &[f64],
    aero_du: &[f64],
    pt: &[f64],
    pap: &[f64],
    pl: &[f64],
    pi: &[f64],
    pa: &[f64],
    plcrit_out: &mut [f64],
    picrit_out: &mut [f64],
    pre_liq_out: &mut [f64],
    pre_ice_out: &mut [f64],
    pccn_out: &mut [f64],
    pnice_out: &mut [f64],
    len: usize,
    warm_phase: bool,
    ice_phase: bool,
    tc: CustomThermo,
    c: &CdncActivationConstants,
) {
    let rd = tc.rd();
    let rtt = tc.t_ref();
    for j in 0..len {
        let t = pt[j];
        let p = pap[j];
        let zrho = p / (rd * t);
        let mass_fac = zrho * 1.0e9;
        let maer_ss = clamp_min_nan(aero_ss[j], c.zepstau) * mass_fac;
        let maer_om = clamp_min_nan(aero_om[j], c.zepstau) * mass_fac;
        let maer_bc = clamp_min_nan(aero_bc[j], c.zepstau) * mass_fac;
        let maer_su = clamp_min_nan(aero_su[j], c.zepstau) * mass_fac;
        let maer_du = clamp_min_nan(aero_du[j], c.zepstau) * mass_fac;

        if warm_phase {
            let zrelvnt = maer_ss + maer_om + maer_su;
            let zexpn = c.rccnom * clamp_min_nan(maer_om, c.zepsec).log10()
                + c.rccnss * clamp_min_nan(maer_ss, c.zepsec).log10()
                + c.rccnsu * clamp_min_nan(maer_su, c.zepsec).log10();
            let pccn = if !zrelvnt.is_finite() {
                f64::NAN
            } else if zrelvnt > 0.0 {
                10.0_f64.powf(c.menon_ccn_intercept + zexpn)
            } else {
                c.ccn_default_prog_cm3
            };
            let zcld = if !pa[j].is_finite() || !pl[j].is_finite() {
                f64::NAN
            } else if pa[j] >= c.min_cloud_frac_prog {
                clamp_min_nan(pl[j] / pa[j], 0.0)
            } else {
                0.0
            };
            let (pre_liq, plcrit_aer) = warm_activation_from_ccn(pccn, zrho, zcld, c);
            pccn_out[j] = pccn;
            pre_liq_out[j] = pre_liq;
            plcrit_out[j] = plcrit_aer;
        }

        if ice_phase {
            let zqs = satur_qsat_with_moist_opt(t, p, tc, None);
            let (pnice, pre_ice, picrit_aer) = ice_activation_point(
                t, p, pi[j], pa[j], zqs, zrho, maer_su, maer_bc, maer_du, rtt, c,
            );
            pnice_out[j] = pnice;
            pre_ice_out[j] = pre_ice;
            picrit_out[j] = picrit_aer;
        }
    }
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn aer_clcld_row_f64(
    qaer_su: &[f64],
    qaer_ss: &[f64],
    qaer_dd: &[f64],
    qaer_bc: &[f64],
    paph_top: &[f64],
    paph_bot: &[f64],
    pap: &[f64],
    pt: &[f64],
    pq: &[f64],
    pqsat_opt: Option<&[f64]>,
    pl: &[f64],
    pi: &[f64],
    pa: &[f64],
    plcrit_out: &mut [f64],
    picrit_out: &mut [f64],
    pre_liq_out: &mut [f64],
    pre_ice_out: &mut [f64],
    pccn_out: &mut [f64],
    pnice_out: &mut [f64],
    len: usize,
    warm_phase: bool,
    ice_phase: bool,
    tc: CustomThermo,
    c: &CdncActivationConstants,
) {
    let rd = tc.rd();
    let rg = tc.g();
    let rtt = tc.t_ref();
    let use_550 = c.optical_wavelength_nm == 550.0;
    let alf_su_tab = if use_550 { &ALF_550_SU } else { &ALF_532_SU };
    let alf_ss_tab = if use_550 {
        &ALF_550_SS[0]
    } else {
        &ALF_532_SS[0]
    };
    let alf_dd_tab = if use_550 {
        &ALF_550_DD[0]
    } else {
        &ALF_532_DD[0]
    };
    let alf_bc = if use_550 { ALF_550_BC } else { ALF_532_BC };

    for j in 0..len {
        let t = pt[j];
        let p = pap[j];
        let zqs = satur_qsat_with_moist_opt(t, p, tc, None);
        let zqsat_rh = pqsat_opt.map_or(zqs, |s| s[j]);
        let zrho = p / (rd * t);
        let zrh_pct_raw = 100.0 * pq[j] / zqsat_rh;
        let zdpr = paph_bot[j] - paph_top[j];
        if !t.is_finite()
            || !p.is_finite()
            || !zqs.is_finite()
            || !zqsat_rh.is_finite()
            || !pq[j].is_finite()
            || !zrh_pct_raw.is_finite()
            || !zdpr.is_finite()
        {
            if warm_phase {
                pccn_out[j] = f64::NAN;
                pre_liq_out[j] = f64::NAN;
                plcrit_out[j] = f64::NAN;
            }
            if ice_phase {
                pnice_out[j] = f64::NAN;
                pre_ice_out[j] = f64::NAN;
                picrit_out[j] = f64::NAN;
            }
            continue;
        }
        let zrh_pct = clamp_nan(zrh_pct_raw, 1.0, 100.0);
        let irh = rh_table_index(zrh_pct * 0.01);

        let conv_mass = |qaer: f64, alf: f64| -> f64 {
            if !qaer.is_finite() {
                f64::NAN
            } else if alf != 0.0 && zdpr != 0.0 {
                (qaer * rg / (zdpr * alf * 1000.0)) * zrho * 1.0e9
            } else {
                0.0
            }
        };
        let maer_su = conv_mass(qaer_su[j], alf_su_tab[irh]);
        let maer_ss = conv_mass(qaer_ss[j], alf_ss_tab[irh]);
        let maer_dd = conv_mass(qaer_dd[j], alf_dd_tab[irh]);
        let maer_bc = conv_mass(qaer_bc[j], alf_bc);

        if warm_phase {
            let pccn = clamp_min_nan(
                10.0_f64.powf(
                    c.menon_ccn_intercept
                        + c.rccnsu * clamp_min_nan(maer_su, c.zepsec).log10()
                        + c.rccnss * clamp_min_nan(maer_ss, c.zepsec).log10(),
                ),
                c.ccn_min_clim_cm3,
            );
            let zcld = clamp_nan(pl[j] / clamp_min_nan(pa[j], c.zepsec), 0.0, c.rcldmax);
            let (pre_liq, plcrit_aer) = warm_activation_from_ccn(pccn, zrho, zcld, c);
            pccn_out[j] = pccn;
            pre_liq_out[j] = pre_liq;
            plcrit_out[j] = plcrit_aer;
        }

        if ice_phase {
            let (pnice, pre_ice, picrit_aer) = ice_activation_point(
                t, p, pi[j], pa[j], zqs, zrho, maer_su, maer_bc, maer_dd, rtt, c,
            );
            pnice_out[j] = pnice;
            pre_ice_out[j] = pre_ice;
            picrit_out[j] = picrit_aer;
        }
    }
}

struct CdncRowBufs {
    plcrit: [f64; STREAM_TILE_COLS],
    picrit: [f64; STREAM_TILE_COLS],
    pre_liq: [f64; STREAM_TILE_COLS],
    pre_ice: [f64; STREAM_TILE_COLS],
    pccn: [f64; STREAM_TILE_COLS],
    pnice: [f64; STREAM_TILE_COLS],
}

impl CdncRowBufs {
    #[inline(always)]
    fn new() -> Self {
        Self {
            plcrit: [0.0_f64; STREAM_TILE_COLS],
            picrit: [0.0_f64; STREAM_TILE_COLS],
            pre_liq: [0.0_f64; STREAM_TILE_COLS],
            pre_ice: [0.0_f64; STREAM_TILE_COLS],
            pccn: [0.0_f64; STREAM_TILE_COLS],
            pnice: [0.0_f64; STREAM_TILE_COLS],
        }
    }
}

struct CdncOutputTiles<'a, T: FullposFloat> {
    plcrit: ColTileMut<'a, T>,
    picrit: ColTileMut<'a, T>,
    pre_liq: ColTileMut<'a, T>,
    pre_ice: ColTileMut<'a, T>,
    pccn: ColTileMut<'a, T>,
    pnice: ColTileMut<'a, T>,
}

fn split_cdnc_tiles<'a, T: FullposFloat>(
    batch: &'a mut CdncActivationBatch<T>,
    nlev: usize,
    ncol: usize,
    tile_cols: usize,
) -> Result<Vec<CdncOutputTiles<'a, T>>> {
    Ok(
        split_col_tiles(&mut batch.plcrit_aer, nlev, ncol, tile_cols)?
            .into_iter()
            .zip(split_col_tiles(
                &mut batch.picrit_aer,
                nlev,
                ncol,
                tile_cols,
            )?)
            .zip(split_col_tiles(&mut batch.pre_liq, nlev, ncol, tile_cols)?)
            .zip(split_col_tiles(&mut batch.pre_ice, nlev, ncol, tile_cols)?)
            .zip(split_col_tiles(&mut batch.pccn, nlev, ncol, tile_cols)?)
            .zip(split_col_tiles(&mut batch.pnice, nlev, ncol, tile_cols)?)
            .map(
                |(((((plcrit, picrit), pre_liq), pre_ice), pccn), pnice)| CdncOutputTiles {
                    plcrit,
                    picrit,
                    pre_liq,
                    pre_ice,
                    pccn,
                    pnice,
                },
            )
            .collect(),
    )
}

#[inline(always)]
fn allocate_cdnc_batch<T: FullposFloat>(total: usize) -> CdncActivationBatch<T> {
    CdncActivationBatch {
        plcrit_aer: vec![T::ZERO; total],
        picrit_aer: vec![T::ZERO; total],
        pre_liq: vec![T::ZERO; total],
        pre_ice: vec![T::ZERO; total],
        pccn: vec![T::ZERO; total],
        pnice: vec![T::ZERO; total],
    }
}

#[inline(always)]
fn store_cdnc_tile<T: FullposFloat>(
    tiles: &mut CdncOutputTiles<'_, T>,
    k: usize,
    out: &CdncRowBufs,
    len: usize,
    warm_phase: bool,
    ice_phase: bool,
) {
    if warm_phase {
        store_tile(&mut tiles.plcrit, k, &out.plcrit, len);
        store_tile(&mut tiles.pre_liq, k, &out.pre_liq, len);
        store_tile(&mut tiles.pccn, k, &out.pccn, len);
    }
    if ice_phase {
        store_tile(&mut tiles.picrit, k, &out.picrit, len);
        store_tile(&mut tiles.pre_ice, k, &out.pre_ice, len);
        store_tile(&mut tiles.pnice, k, &out.pnice, len);
    }
}

/// Diagnose prognostic aerosol-cloud CDNC/IN activation following OpenIFS CY50R1 `aer_cld.F90`.
#[allow(clippy::too_many_arguments)]
pub fn diagnose_cdnc_activation_batch_with_constants<T: FullposFloat>(
    aero_ss: &[T],
    aero_om: &[T],
    aero_bc: &[T],
    aero_su: &[T],
    aero_du: &[T],
    pt: &[T],
    pap: &[T],
    pl: &[T],
    pi: &[T],
    pa: &[T],
    nlev: usize,
    ncol: usize,
    warm_phase: bool,
    ice_phase: bool,
    cdnc_constants: Option<&CdncActivationConstants>,
    constants: Option<&ThermodynamicConstants>,
) -> Result<CdncActivationBatch<T>> {
    verify_nlev_min("diagnose_cdnc_activation_batch_with_constants", nlev, 1)?;
    let total = nlev * ncol;
    verify_all_lens(
        &[
            ("aero_ss", aero_ss),
            ("aero_om", aero_om),
            ("aero_bc", aero_bc),
            ("aero_su", aero_su),
            ("aero_du", aero_du),
            ("pt", pt),
            ("pap", pap),
            ("pl", pl),
            ("pi", pi),
            ("pa", pa),
        ],
        total,
    )?;
    let c = resolve_cdnc_constants(cdnc_constants)?;
    let tc: CustomThermo = resolve_custom_thermo(constants)?;
    if ncol == 0 {
        return Ok(CdncActivationBatch::default());
    }

    let mut batch = allocate_cdnc_batch(total);
    let (par, tile_cols) = adaptive_tile_plan(ncol, ncol.saturating_mul(nlev));
    let tiles = split_cdnc_tiles(&mut batch, nlev, ncol, tile_cols)?;

    let run_tile = |mut tile: CdncOutputTiles<'_, T>| -> Result<()> {
        let col_start = tile.plcrit.col_start();
        let len = tile.plcrit.width();
        validate_top_down_tile(
            "diagnose_cdnc_activation_batch_with_constants",
            ncol,
            col_start,
            len,
            &[TopDownOrderField {
                name: "pap",
                slice: pap,
                nlev,
                order: VerticalOrder::Pressure,
            }],
        )?;
        let mut ss_buf = [0.0_f64; STREAM_TILE_COLS];
        let mut om_buf = [0.0_f64; STREAM_TILE_COLS];
        let mut bc_buf = [0.0_f64; STREAM_TILE_COLS];
        let mut su_buf = [0.0_f64; STREAM_TILE_COLS];
        let mut du_buf = [0.0_f64; STREAM_TILE_COLS];
        let mut t_buf = [0.0_f64; STREAM_TILE_COLS];
        let mut p_buf = [0.0_f64; STREAM_TILE_COLS];
        let mut pl_buf = [0.0_f64; STREAM_TILE_COLS];
        let mut pi_buf = [0.0_f64; STREAM_TILE_COLS];
        let mut pa_buf = [0.0_f64; STREAM_TILE_COLS];
        let mut out = CdncRowBufs::new();

        for k in 0..nlev {
            let row = k * ncol + col_start;
            let row_end = row + len;
            load_tile(&aero_ss[row..row_end], &mut ss_buf, len);
            load_tile(&aero_om[row..row_end], &mut om_buf, len);
            load_tile(&aero_bc[row..row_end], &mut bc_buf, len);
            load_tile(&aero_su[row..row_end], &mut su_buf, len);
            load_tile(&aero_du[row..row_end], &mut du_buf, len);
            load_tile(&pt[row..row_end], &mut t_buf, len);
            load_tile(&pap[row..row_end], &mut p_buf, len);
            load_tile(&pl[row..row_end], &mut pl_buf, len);
            load_tile(&pi[row..row_end], &mut pi_buf, len);
            load_tile(&pa[row..row_end], &mut pa_buf, len);

            aer_cld_row_f64(
                &ss_buf,
                &om_buf,
                &bc_buf,
                &su_buf,
                &du_buf,
                &t_buf,
                &p_buf,
                &pl_buf,
                &pi_buf,
                &pa_buf,
                &mut out.plcrit,
                &mut out.picrit,
                &mut out.pre_liq,
                &mut out.pre_ice,
                &mut out.pccn,
                &mut out.pnice,
                len,
                warm_phase,
                ice_phase,
                tc,
                &c,
            );
            store_cdnc_tile(&mut tile, k, &out, len, warm_phase, ice_phase);
        }
        Ok(())
    };
    fullpos_core::streaming::try_par_for_each_vec(tiles, par, run_tile)?;

    Ok(batch)
}

/// Diagnose prognostic aerosol-cloud CDNC/IN activation using default CY50R1 constants.
#[allow(clippy::too_many_arguments)]
pub fn diagnose_cdnc_activation_batch<T: FullposFloat>(
    aero_ss: &[T],
    aero_om: &[T],
    aero_bc: &[T],
    aero_su: &[T],
    aero_du: &[T],
    pt: &[T],
    pap: &[T],
    pl: &[T],
    pi: &[T],
    pa: &[T],
    nlev: usize,
    ncol: usize,
) -> Result<CdncActivationBatch<T>> {
    diagnose_cdnc_activation_batch_with_constants(
        aero_ss, aero_om, aero_bc, aero_su, aero_du, pt, pap, pl, pi, pa, nlev, ncol, true, true,
        None, None,
    )
}

/// Diagnose climatological-AOD aerosol-cloud CDNC/IN activation following OpenIFS CY50R1 `aer_clcld.F90`.
///
/// Parameterizes `RADACT` climatological aerosol optical depths (`qaer_su`, `qaer_ss`,
/// `qaer_dd`, `qaer_bc` corresponding to `ZQAER(:, 1..4, :)`) as explicit stateless inputs.
#[allow(clippy::too_many_arguments)]
pub fn diagnose_cdnc_activation_climatology_batch_with_constants<T: FullposFloat>(
    qaer_su: &[T],
    qaer_ss: &[T],
    qaer_dd: &[T],
    qaer_bc: &[T],
    paph: &[T],
    pap: &[T],
    pt: &[T],
    pq: &[T],
    pqsat: Option<&[T]>,
    pl: &[T],
    pi: &[T],
    pa: &[T],
    nlev: usize,
    ncol: usize,
    warm_phase: bool,
    ice_phase: bool,
    cdnc_constants: Option<&CdncActivationConstants>,
    constants: Option<&ThermodynamicConstants>,
) -> Result<CdncActivationBatch<T>> {
    verify_nlev_min(
        "diagnose_cdnc_activation_climatology_batch_with_constants",
        nlev,
        1,
    )?;
    let total = nlev * ncol;
    verify_all_lens(
        &[
            ("qaer_su", qaer_su),
            ("qaer_ss", qaer_ss),
            ("qaer_dd", qaer_dd),
            ("qaer_bc", qaer_bc),
            ("pap", pap),
            ("pt", pt),
            ("pq", pq),
            ("pl", pl),
            ("pi", pi),
            ("pa", pa),
        ],
        total,
    )?;
    verify_len("paph", paph, (nlev + 1) * ncol)?;
    if let Some(qs) = pqsat {
        verify_len("pqsat", qs, total)?;
    }
    let c = resolve_cdnc_constants(cdnc_constants)?;
    let tc: CustomThermo = resolve_custom_thermo(constants)?;
    if ncol == 0 {
        return Ok(CdncActivationBatch::default());
    }

    let mut batch = allocate_cdnc_batch(total);
    let (par, tile_cols) = adaptive_tile_plan(ncol, ncol.saturating_mul(nlev));
    let tiles = split_cdnc_tiles(&mut batch, nlev, ncol, tile_cols)?;

    let run_tile = |mut tile: CdncOutputTiles<'_, T>| -> Result<()> {
        let col_start = tile.plcrit.col_start();
        let len = tile.plcrit.width();
        validate_top_down_tile(
            "diagnose_cdnc_activation_climatology_batch_with_constants",
            ncol,
            col_start,
            len,
            &[
                TopDownOrderField {
                    name: "paph",
                    slice: paph,
                    nlev: nlev + 1,
                    order: VerticalOrder::HalfLevelPressure,
                },
                TopDownOrderField {
                    name: "pap",
                    slice: pap,
                    nlev,
                    order: VerticalOrder::Pressure,
                },
            ],
        )?;
        let mut qsu_buf = [0.0_f64; STREAM_TILE_COLS];
        let mut qss_buf = [0.0_f64; STREAM_TILE_COLS];
        let mut qdd_buf = [0.0_f64; STREAM_TILE_COLS];
        let mut qbc_buf = [0.0_f64; STREAM_TILE_COLS];
        let mut ph_top_buf = [0.0_f64; STREAM_TILE_COLS];
        let mut ph_bot_buf = [0.0_f64; STREAM_TILE_COLS];
        let mut p_buf = [0.0_f64; STREAM_TILE_COLS];
        let mut t_buf = [0.0_f64; STREAM_TILE_COLS];
        let mut q_buf = [0.0_f64; STREAM_TILE_COLS];
        let mut qs_buf = [0.0_f64; STREAM_TILE_COLS];
        let mut pl_buf = [0.0_f64; STREAM_TILE_COLS];
        let mut pi_buf = [0.0_f64; STREAM_TILE_COLS];
        let mut pa_buf = [0.0_f64; STREAM_TILE_COLS];
        let mut out = CdncRowBufs::new();

        for k in 0..nlev {
            let row = k * ncol + col_start;
            let row_end = row + len;
            let row_bot = (k + 1) * ncol + col_start;
            load_tile(&qaer_su[row..row_end], &mut qsu_buf, len);
            load_tile(&qaer_ss[row..row_end], &mut qss_buf, len);
            load_tile(&qaer_dd[row..row_end], &mut qdd_buf, len);
            load_tile(&qaer_bc[row..row_end], &mut qbc_buf, len);
            load_tile(&paph[row..row_end], &mut ph_top_buf, len);
            load_tile(&paph[row_bot..row_bot + len], &mut ph_bot_buf, len);
            load_tile(&pap[row..row_end], &mut p_buf, len);
            load_tile(&pt[row..row_end], &mut t_buf, len);
            load_tile(&pq[row..row_end], &mut q_buf, len);
            let qs_opt = pqsat.map(|qs| {
                load_tile(&qs[row..row_end], &mut qs_buf, len);
                &qs_buf[..len]
            });
            load_tile(&pl[row..row_end], &mut pl_buf, len);
            load_tile(&pi[row..row_end], &mut pi_buf, len);
            load_tile(&pa[row..row_end], &mut pa_buf, len);

            aer_clcld_row_f64(
                &qsu_buf,
                &qss_buf,
                &qdd_buf,
                &qbc_buf,
                &ph_top_buf,
                &ph_bot_buf,
                &p_buf,
                &t_buf,
                &q_buf,
                qs_opt,
                &pl_buf,
                &pi_buf,
                &pa_buf,
                &mut out.plcrit,
                &mut out.picrit,
                &mut out.pre_liq,
                &mut out.pre_ice,
                &mut out.pccn,
                &mut out.pnice,
                len,
                warm_phase,
                ice_phase,
                tc,
                &c,
            );
            store_cdnc_tile(&mut tile, k, &out, len, warm_phase, ice_phase);
        }
        Ok(())
    };
    fullpos_core::streaming::try_par_for_each_vec(tiles, par, run_tile)?;

    Ok(batch)
}

/// Diagnose climatological-AOD aerosol-cloud CDNC/IN activation using default CY50R1 constants.
#[allow(clippy::too_many_arguments)]
pub fn diagnose_cdnc_activation_climatology_batch<T: FullposFloat>(
    qaer_su: &[T],
    qaer_ss: &[T],
    qaer_dd: &[T],
    qaer_bc: &[T],
    paph: &[T],
    pap: &[T],
    pt: &[T],
    pq: &[T],
    pqsat: Option<&[T]>,
    pl: &[T],
    pi: &[T],
    pa: &[T],
    nlev: usize,
    ncol: usize,
) -> Result<CdncActivationBatch<T>> {
    diagnose_cdnc_activation_climatology_batch_with_constants(
        qaer_su, qaer_ss, qaer_dd, qaer_bc, paph, pap, pt, pq, pqsat, pl, pi, pa, nlev, ncol, true,
        true, None, None,
    )
}

#[cfg(test)]
#[path = "radiation_microphysics_tests.rs"]
mod tests;
