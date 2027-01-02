//! Pure-Rust OpenIFS CY50R1 `AER_EQSAM4CLIM` and `AER_EQSAM4CLIM_IFS`
//! thermodynamic gas/aerosol partitioning and water-uptake routines.

use fullpos_core::constants::{RG, RPI};
use fullpos_core::streaming::par_for_each_vec;
use fullpos_core::streaming::{should_parallelize, STREAM_TILE_COLS};
use fullpos_core::thermo_constants::{
    resolve_custom_thermo, ThermoConstSource, ThermodynamicConstants,
};
use fullpos_core::{split_col_tiles, ColTileMut, FullposError, FullposFloat, Result};

use crate::aerosol::{RRHTAB, RSSDENS_RHTAB, RSSGROWTH_RHTAB};
use crate::convection::{verify_all_lens, verify_len, verify_nlev_min};
use crate::execution::{
    adaptive_tile_plan, validate_top_down_tile, TopDownOrderField, VerticalOrder,
};

// ---------------------------------------------------------------------------
// OpenIFS CY50R1 `su_aerp.F90` growth-factor & aerosol tables
// ---------------------------------------------------------------------------

/// Sulfate hygroscopic growth factors across [`RRHTAB`] (`su_aerp.F90::RSO4GROWTH_RHTAB`).
pub const RSO4GROWTH_RHTAB: [f64; 12] = [
    1.00, 1.00, 1.00, 1.00, 1.169, 1.220, 1.282, 1.363, 1.485, 1.581, 1.732, 2.085,
];
/// Polar organic matter hygroscopic growth factors across [`RRHTAB`] (`su_aerp.F90::ROMGROWTH_RHTAB`).
pub const ROMGROWTH_RHTAB: [f64; 12] = [
    1.00, 1.00, 1.05, 1.150, 1.120, 1.1300, 1.1400, 1.1500, 1.1800, 1.200, 1.2500, 1.400,
];
/// Mineral dust hygroscopic growth factors across [`RRHTAB`] (`su_aerp.F90::RDDGROWTH_RHTAB`).
pub const RDDGROWTH_RHTAB: [f64; 12] = [
    1.00, 1.008, 1.016, 1.024, 1.032, 1.038, 1.046, 1.054, 1.062, 1.066, 1.07, 1.074,
];
/// Fine-mode nitrate hygroscopic growth factors across [`RRHTAB`] (`su_aerp.F90::RNI1GROWTH_RHTAB`).
pub const RNI1GROWTH_RHTAB: [f64; 12] = [
    1.00, 1.00, 1.00, 1.00, 1.0, 1.05, 1.1, 1.150, 1.26, 1.400, 1.600, 1.900,
];
/// Coarse-mode nitrate hygroscopic growth factors across [`RRHTAB`] (`su_aerp.F90::RNI2GROWTH_RHTAB`).
pub const RNI2GROWTH_RHTAB: [f64; 12] = [
    1.00, 1.00, 1.03, 1.05, 1.08, 1.1, 1.15, 1.2, 1.37, 1.500, 1.7900, 2.00,
];
/// Anthropogenic SOA hygroscopic growth factors across [`RRHTAB`] (`su_aerp.F90::RSOAAGROWTH_RHTAB`).
pub const RSOAAGROWTH_RHTAB: [f64; 12] = [
    1.00, 1.00, 1.05, 1.10, 1.115, 1.12, 1.125, 1.13, 1.145, 1.155, 1.17, 1.18,
];
/// Biogenic SOA hygroscopic growth factors across [`RRHTAB`] (`su_aerp.F90::RSOABGROWTH_RHTAB`).
pub const RSOABGROWTH_RHTAB: [f64; 12] = [
    1.00, 1.00, 1.05, 1.10, 1.15, 1.2, 1.21, 1.24, 1.129, 1.135, 1.46, 1.47,
];

// ---------------------------------------------------------------------------
// Validated runtime constants (`Eqsam4ClimConstants`)
// ---------------------------------------------------------------------------

/// Validated runtime constants for OpenIFS CY50R1 `AER_EQSAM4CLIM` and `AER_EQSAM4CLIM_IFS`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Eqsam4ClimConstants {
    /// EQSAM4clim universal gas constant [J mol-1 K-1] (`8.314409`).
    pub r_gas_eqsam: f64,
    /// Reference standard atmosphere pressure \[Pa\] (`101325.0`).
    pub p_atm: f64,
    /// Reference equilibrium temperature \[K\] (`298.15`).
    pub t_ref: f64,
    /// Minimum relative humidity clamp [-] (`0.01`).
    pub rh_min: f64,
    /// Maximum relative humidity clamp [-] (`0.98`).
    pub rh_max: f64,
    /// Minimum total ion threshold [mol m-3(air)] (`1.0e-15`).
    pub tinyx: f64,
    /// Minimum water content for pH calculation [kg m-3(air)] (`1.0e-13`).
    pub water_min_ph: f64,
    /// Minimum dry PM mass for growth factor calculation [kg m-3(air)] (`1.0e-13`).
    pub pm_min_gf: f64,
    /// Lower pH output clamp [-] (`0.0`).
    pub ph_min: f64,
    /// Upper pH output clamp [-] (`8.0`).
    pub ph_max: f64,
    /// EQSAM water molar mass [kg mol-1] (`0.018020`).
    pub mw_h2o: f64,
    /// EQSAM pure water density [kg m-3] (`997.0`).
    pub rho_h2o: f64,
    /// IFS wrapper gas constant [J mol-1 K-1] (`8.314`).
    pub r_gas_ifs: f64,
    /// IFS wrapper air molar mass [kg mol-1] (`0.029`).
    pub m_air_ifs: f64,
    /// IFS wrapper Avogadro number [mol-1] (`6.02217e23`).
    pub avogadro_ifs: f64,
    /// Effective gas-phase HNO3 collision diameter \[m\] (`4.5e-10`).
    pub d_molec_hno3: f64,
    /// HNO3 accommodation coefficient [-] (`0.193`).
    pub gamma_hno3: f64,
    /// Maximum HNO3 equilibration timescale \[s\] (`1.0e4`).
    pub tau_max: f64,
    /// Minimum particle number concentration for gas-particle uptake [m-3] (`100.0`).
    pub npart_min: f64,
    /// Minimum cloud cover for cloud water calculation [-] (`0.05`).
    pub cloud_frac_min: f64,
    /// Minimum precipitation cover for rain water calculation [-] (`0.01`).
    pub precip_cov_min: f64,
    /// IFS OM dry density [kg m-3] (`1800.0`).
    pub rho_om: f64,
    /// IFS SOA dry density [kg m-3] (`1800.0`).
    pub rho_soa: f64,
    /// IFS aerosol water density [kg m-3] (`1000.0`).
    pub rho_water: f64,
    /// Fine-mode nitrate dry mass median diameter \[um\] (`0.352`).
    pub rmmd_ni1: f64,
    /// Fine-mode nitrate density [kg m-3] (`1730.0`).
    pub rho_ni1: f64,
    /// Sea-salt bin 1 median diameter \[um\] (`0.68`).
    pub rmmd_ss1: f64,
    /// Sea-salt bin 2 median diameter \[um\] (`2.58`).
    pub rmmd_ss2: f64,
    /// Sea-salt bin 3 median diameter \[um\] (`12.92`).
    pub rmmd_ss3: f64,
    /// Sea-salt particle density at reference RH [kg m-3] (`1182.7`).
    pub rho_ss: f64,
    /// Dust bin 1 median diameter \[um\] (`0.51`).
    pub rmmd_dd1: f64,
    /// Dust bin 2 median diameter \[um\] (`1.41`).
    pub rmmd_dd2: f64,
    /// Dust bin 3 median diameter \[um\] (`5.06`).
    pub rmmd_dd3: f64,
    /// Dust particle density [kg m-3] (`2600.0`).
    pub rho_dd: f64,
    /// Bisulfate-regime effective `X2` coefficient when RH >= RHD [-] (`1.95`).
    pub hso4_rhd_x2: f64,
    /// NH4Cl dissociation constant at `t_ref` [Pa^2] (`1.086e-16`).
    pub keq_acl_ref: f64,
    /// NH4Cl dissociation enthalpy temperature factor [-] (`-71.0`).
    pub keq_acl_t1: f64,
    /// NH4Cl dissociation heat-capacity temperature factor [-] (`2.400`).
    pub keq_acl_t2: f64,
    /// NH4NO3 dissociation constant at `t_ref` [Pa^2] (`5.746e-17`).
    pub keq_ano_ref: f64,
    /// NH4NO3 dissociation enthalpy temperature factor [-] (`-74.38`).
    pub keq_ano_t1: f64,
    /// NH4NO3 dissociation heat-capacity temperature factor [-] (`6.120`).
    pub keq_ano_t2: f64,
    /// Wet-regime NH4Cl equilibrium multiplier [-] (`6.0`).
    pub keq_acl_wet_factor: f64,
    /// Water dissociation constant at `t_ref` [mol^2 kg-2] (`1.010e-14`).
    pub kw_ref: f64,
    /// Water dissociation enthalpy temperature factor [-] (`-22.52`).
    pub kw_t1: f64,
    /// Water dissociation heat-capacity temperature factor [-] (`26.920`).
    pub kw_t2: f64,
    /// Neutral reference pH exponent offset [-] (`7.0`).
    pub ph_neutral: f64,
    /// Acidic excess ion scale for pH computation [mol m-3] (`1.0e-4`).
    pub ph_hplus_scale: f64,
    /// Alkaline excess ion scale for pH computation [-] (`1.0e-6`).
    pub ph_oh_scale: f64,
    /// IFS NH3 molar mass [kg mol-1] (`17.0e-3`).
    pub mw_nh3: f64,
    /// IFS HNO3 molar mass [kg mol-1] (`63.0e-3`).
    pub mw_hno3: f64,
    /// IFS NH4+ molar mass [kg mol-1] (`18.0e-3`).
    pub mw_nh4: f64,
    /// IFS NO3- molar mass [kg mol-1] (`62.0e-3`).
    pub mw_no3: f64,
    /// IFS mineral dust representative molar mass [kg mol-1] (`100.0e-3`).
    pub mw_dust: f64,
    /// IFS CaCO3-equivalent coarse nitrate molar mass [kg mol-1] (`164.0e-3`).
    pub mw_caco3: f64,
    /// IFS Ca2+ molar mass [kg mol-1] (`40.0e-3`).
    pub mw_ca: f64,
    /// IFS NaCl molar mass [kg mol-1] (`58.44e-3`).
    pub mw_nacl: f64,
    /// IFS Na+ molar mass [kg mol-1] (`22.9e-3`).
    pub mw_na: f64,
    /// IFS organic matter carbon molar mass [kg mol-1] (`16.8e-3`).
    pub mw_om: f64,
    /// IFS black carbon molar mass [kg mol-1] (`12.0e-3`).
    pub mw_bc: f64,
    /// IFS Cl- molar mass [kg mol-1] (`35.45e-3`).
    pub mw_cl: f64,
    /// IFS SO4-- molar mass [kg mol-1] (`96.0e-3`).
    pub mw_so4: f64,
    /// Sea-salt Cl- mass fraction [-] (`0.128`).
    pub ss_cl_frac: f64,
    /// Sea-salt Na+ mass fraction [-] (`0.07`).
    pub ss_na_frac: f64,
    /// Sea-salt Ca2+ mass fraction [-] (`0.012`).
    pub ss_ca_frac: f64,
    /// Sea-salt Mg2+ (as NaCl) mass fraction [-] (`0.01`).
    pub ss_mg_frac: f64,
    /// Dust Na+ mass fraction [-] (`0.012`).
    pub dust_na_frac: f64,
    /// Dust K+ mass fraction [-] (`0.015`).
    pub dust_k_frac: f64,
    /// Dust Mg2+ mass fraction [-] (`0.01`).
    pub dust_mg_frac: f64,
    /// OM/BC K+ mass fraction [-] (`0.03`).
    pub om_bc_k_frac: f64,
    /// Fuchs-Sutugin HNO3 uptake transition factor [-] (`0.47`).
    pub fuchs_sutugin_alpha: f64,
}

const DEFAULT_EQSAM4CLIM_CONSTANTS: Eqsam4ClimConstants = Eqsam4ClimConstants {
    r_gas_eqsam: 8.314_409,
    p_atm: 101_325.0,
    t_ref: 298.15,
    rh_min: 0.01,
    rh_max: 0.98,
    tinyx: 1.0e-15,
    water_min_ph: 0.1e-12,
    pm_min_gf: 0.1e-12,
    ph_min: 0.0,
    ph_max: 8.0,
    mw_h2o: 0.018020,
    rho_h2o: 997.0,
    r_gas_ifs: 8.314,
    m_air_ifs: 0.029,
    avogadro_ifs: 6.02217e23,
    d_molec_hno3: 4.5e-10,
    gamma_hno3: 0.193,
    tau_max: 1.0e4,
    npart_min: 100.0,
    cloud_frac_min: 0.05,
    precip_cov_min: 0.01,
    rho_om: 1800.0,
    rho_soa: 1800.0,
    rho_water: 1000.0,
    rmmd_ni1: 0.352,
    rho_ni1: 1730.0,
    rmmd_ss1: 0.68,
    rmmd_ss2: 2.58,
    rmmd_ss3: 12.92,
    rho_ss: 1182.7,
    rmmd_dd1: 0.51,
    rmmd_dd2: 1.41,
    rmmd_dd3: 5.06,
    rho_dd: 2600.0,
    hso4_rhd_x2: 1.95,
    keq_acl_ref: 1.086e-16,
    keq_acl_t1: -71.0,
    keq_acl_t2: 2.400,
    keq_ano_ref: 5.746e-17,
    keq_ano_t1: -74.38,
    keq_ano_t2: 6.120,
    keq_acl_wet_factor: 6.0,
    kw_ref: 1.010e-14,
    kw_t1: -22.52,
    kw_t2: 26.920,
    ph_neutral: 7.0,
    ph_hplus_scale: 1.0e-4,
    ph_oh_scale: 1.0e-6,
    mw_nh3: 17.0e-3,
    mw_hno3: 63.0e-3,
    mw_nh4: 18.0e-3,
    mw_no3: 62.0e-3,
    mw_dust: 100.0e-3,
    mw_caco3: 164.0e-3,
    mw_ca: 40.0e-3,
    mw_nacl: 58.44e-3,
    mw_na: 22.9e-3,
    mw_om: 16.8e-3,
    mw_bc: 12.0e-3,
    mw_cl: 35.45e-3,
    mw_so4: 96.0e-3,
    ss_cl_frac: 0.128,
    ss_na_frac: 0.07,
    ss_ca_frac: 0.012,
    ss_mg_frac: 0.01,
    dust_na_frac: 0.012,
    dust_k_frac: 0.015,
    dust_mg_frac: 0.01,
    om_bc_k_frac: 0.03,
    fuchs_sutugin_alpha: 0.47,
};

impl Default for Eqsam4ClimConstants {
    #[inline]
    fn default() -> Self {
        DEFAULT_EQSAM4CLIM_CONSTANTS
    }
}

impl Eqsam4ClimConstants {
    /// Validate finiteness, positivity, and ordering of all EQSAM4clim constants.
    pub fn validate(&self) -> Result<()> {
        for (name, val) in [
            ("r_gas_eqsam", self.r_gas_eqsam),
            ("p_atm", self.p_atm),
            ("t_ref", self.t_ref),
            ("tinyx", self.tinyx),
            ("water_min_ph", self.water_min_ph),
            ("pm_min_gf", self.pm_min_gf),
            ("mw_h2o", self.mw_h2o),
            ("rho_h2o", self.rho_h2o),
            ("r_gas_ifs", self.r_gas_ifs),
            ("m_air_ifs", self.m_air_ifs),
            ("avogadro_ifs", self.avogadro_ifs),
            ("d_molec_hno3", self.d_molec_hno3),
            ("gamma_hno3", self.gamma_hno3),
            ("tau_max", self.tau_max),
            ("npart_min", self.npart_min),
            ("rho_om", self.rho_om),
            ("rho_soa", self.rho_soa),
            ("rho_water", self.rho_water),
            ("rmmd_ni1", self.rmmd_ni1),
            ("rho_ni1", self.rho_ni1),
            ("rmmd_ss1", self.rmmd_ss1),
            ("rmmd_ss2", self.rmmd_ss2),
            ("rmmd_ss3", self.rmmd_ss3),
            ("rho_ss", self.rho_ss),
            ("rmmd_dd1", self.rmmd_dd1),
            ("rmmd_dd2", self.rmmd_dd2),
            ("rmmd_dd3", self.rmmd_dd3),
            ("rho_dd", self.rho_dd),
            ("hso4_rhd_x2", self.hso4_rhd_x2),
            ("keq_acl_ref", self.keq_acl_ref),
            ("keq_ano_ref", self.keq_ano_ref),
            ("keq_acl_wet_factor", self.keq_acl_wet_factor),
            ("kw_ref", self.kw_ref),
            ("ph_hplus_scale", self.ph_hplus_scale),
            ("ph_oh_scale", self.ph_oh_scale),
            ("mw_nh3", self.mw_nh3),
            ("mw_hno3", self.mw_hno3),
            ("mw_nh4", self.mw_nh4),
            ("mw_no3", self.mw_no3),
            ("mw_dust", self.mw_dust),
            ("mw_caco3", self.mw_caco3),
            ("mw_ca", self.mw_ca),
            ("mw_nacl", self.mw_nacl),
            ("mw_na", self.mw_na),
            ("mw_om", self.mw_om),
            ("mw_bc", self.mw_bc),
            ("mw_cl", self.mw_cl),
            ("mw_so4", self.mw_so4),
        ] {
            if !val.is_finite() || val <= 0.0 {
                return Err(FullposError::InvalidArgument(format!(
                    "Eqsam4ClimConstants.{name} must be finite and positive, got {val}"
                )));
            }
        }
        for (name, val) in [
            ("keq_acl_t1", self.keq_acl_t1),
            ("keq_acl_t2", self.keq_acl_t2),
            ("keq_ano_t1", self.keq_ano_t1),
            ("keq_ano_t2", self.keq_ano_t2),
            ("kw_t1", self.kw_t1),
            ("kw_t2", self.kw_t2),
            ("ph_neutral", self.ph_neutral),
        ] {
            if !val.is_finite() {
                return Err(FullposError::InvalidArgument(format!(
                    "Eqsam4ClimConstants.{name} must be finite, got {val}"
                )));
            }
        }
        if !self.fuchs_sutugin_alpha.is_finite() || self.fuchs_sutugin_alpha < 0.0 {
            return Err(FullposError::InvalidArgument(format!(
                "Eqsam4ClimConstants.fuchs_sutugin_alpha must be finite and >= 0, got {}",
                self.fuchs_sutugin_alpha
            )));
        }
        for (name, val) in [
            ("ss_cl_frac", self.ss_cl_frac),
            ("ss_na_frac", self.ss_na_frac),
            ("ss_ca_frac", self.ss_ca_frac),
            ("ss_mg_frac", self.ss_mg_frac),
            ("dust_na_frac", self.dust_na_frac),
            ("dust_k_frac", self.dust_k_frac),
            ("dust_mg_frac", self.dust_mg_frac),
            ("om_bc_k_frac", self.om_bc_k_frac),
        ] {
            if !val.is_finite() || !(0.0..=1.0).contains(&val) {
                return Err(FullposError::InvalidArgument(format!(
                    "Eqsam4ClimConstants.{name} must be finite and in [0, 1], got {val}"
                )));
            }
        }
        if !self.rh_min.is_finite()
            || !self.rh_max.is_finite()
            || self.rh_min <= 0.0
            || self.rh_max >= 1.0
            || self.rh_min >= self.rh_max
        {
            return Err(FullposError::InvalidArgument(format!(
                "Eqsam4ClimConstants.(rh_min, rh_max) must satisfy 0 < rh_min < rh_max < 1, got ({}, {})",
                self.rh_min, self.rh_max
            )));
        }
        for (name, val) in [
            ("cloud_frac_min", self.cloud_frac_min),
            ("precip_cov_min", self.precip_cov_min),
        ] {
            if !val.is_finite() || !(0.0..1.0).contains(&val) {
                return Err(FullposError::InvalidArgument(format!(
                    "Eqsam4ClimConstants.{name} must be finite and in [0, 1), got {val}"
                )));
            }
        }
        if !self.ph_min.is_finite() || !self.ph_max.is_finite() || self.ph_min > self.ph_max {
            return Err(FullposError::InvalidArgument(format!(
                "Eqsam4ClimConstants.(ph_min, ph_max) must be finite with ph_min <= ph_max, got ({}, {})",
                self.ph_min, self.ph_max
            )));
        }
        Ok(())
    }

    /// Return `true` when all fields match OpenIFS CY50R1 defaults bit-for-bit.
    #[inline]
    pub fn is_default(&self) -> bool {
        *self == DEFAULT_EQSAM4CLIM_CONSTANTS
    }
}

/// Plain resolved environment struct (zero monomorphization bloat).
#[derive(Debug, Clone, Copy)]
pub(crate) struct ResolvedEqsamEnv {
    pub g: f64,
    pub c: Eqsam4ClimConstants,
}

pub(crate) fn resolve_eqsam_env(
    constants: Option<&ThermodynamicConstants>,
    eqsam_constants: Option<&Eqsam4ClimConstants>,
) -> Result<ResolvedEqsamEnv> {
    let g = match constants {
        Some(tc) => resolve_custom_thermo(Some(tc))?.g(),
        None => RG,
    };
    let c = eqsam_constants.copied().unwrap_or_default();
    c.validate()?;
    Ok(ResolvedEqsamEnv { g, c })
}

// ---------------------------------------------------------------------------
// EQSAM4clim static solute tables (`aer_eqsam4clim.F90`)
// ---------------------------------------------------------------------------

const JSOL: usize = 30;
const JVOL: usize = 2;
const JGAS: usize = 4;
const MCATI: usize = 5;
const MANIO: usize = 4;

const EQDUM: usize = 0;
const EQH2O: usize = 1;
const EQHSA: usize = 2;
const EQHNA: usize = 3;
const EQHCA: usize = 4;
const EQXAM: usize = 5;
const EQALC: usize = 6;
const EQASU: usize = 7;
const EQAHS: usize = 8;
const EQANO: usize = 9;
const EQACL: usize = 10;
const EQSLC: usize = 11;
const EQSSU: usize = 12;
const EQSHS: usize = 13;
const EQSNO: usize = 14;
const EQSCL: usize = 15;
const EQPLC: usize = 16;
const EQPSU: usize = 17;
const EQPHS: usize = 18;
const EQPNO: usize = 19;
const EQPCL: usize = 20;
const EQC01: usize = 21;
const EQCSU: usize = 22;
const EQC02: usize = 23;
const EQCNO: usize = 24;
const EQCCL: usize = 25;
const EQM01: usize = 26;
const EQMSU: usize = 27;
const EQM02: usize = 28;
const EQMNO: usize = 29;
const EQMCL: usize = 30;

const MCIAM: usize = 1;
const MCISO: usize = 2;
const MCIPO: usize = 3;
const MCICA: usize = 4;
const MCIMG: usize = 5;

const MDUMM: usize = 0;
const MAISU: usize = 1;
const MAIHS: usize = 2;
const MAINO: usize = 3;
const MAICL: usize = 4;

const EQXPZ: [f64; MCATI + 1] = [1.0, 1.0, 1.0, 1.0, 2.0, 2.0];
const EQXPM: [f64; MCATI + 1] = [1.0, 0.01805, 0.02299, 0.039098, 0.040080, 0.024305];
const EQXMZ: [f64; MANIO + 1] = [1.0, 2.0, 1.0, 1.0, 1.0];
const EQXMM: [f64; MANIO + 1] = [1.0, 0.09607, 0.09708, 0.062010, 0.03545];

const IEQSU: [usize; MCATI] = [EQASU, EQSSU, EQPSU, EQCSU, EQMSU];
const IEQHS: [usize; MCATI] = [EQAHS, EQSHS, EQPHS, MDUMM, MDUMM];
const IEQNO: [usize; MCATI] = [EQANO, EQSNO, EQPNO, EQCNO, EQMNO];
const IEQCL: [usize; MCATI] = [EQACL, EQSCL, EQPCL, EQCCL, EQMCL];

const IEQAMS: [usize; MANIO] = [EQASU, EQAHS, EQANO, EQACL];
const IEQSOS: [usize; MANIO] = [EQSSU, EQSHS, EQSNO, EQSCL];
const IEQPOS: [usize; MANIO] = [EQPSU, EQPHS, EQPNO, EQPCL];
const IEQCAS: [usize; MANIO] = [EQCSU, MDUMM, EQCNO, EQCCL];
const IEQMGS: [usize; MANIO] = [EQMSU, MDUMM, EQMNO, EQMCL];

const IEQVOLA: [usize; JVOL] = [EQACL, EQANO];
const IEQGASES: [usize; JGAS] = [EQHNA, EQHCA, EQXAM, EQHSA];

const LEQSOLUTE: [bool; JSOL + 1] = [
    false, false, false, false, false, false, true, true, true, true, true, false, true, true,
    true, true, false, true, true, true, true, false, true, false, true, true, false, true, false,
    true, true,
];

const IEQSOLUTE_SP: [usize; JSOL + 1] = [
    MDUMM, MDUMM, MDUMM, MDUMM, MDUMM, MCIAM, MCIAM, MCIAM, MCIAM, MCIAM, MCIAM, MCISO, MCISO,
    MCISO, MCISO, MCISO, MCIPO, MCIPO, MCIPO, MCIPO, MCIPO, MDUMM, MCICA, MCICA, MCICA, MCICA,
    MDUMM, MCIMG, MDUMM, MCIMG, MCIMG,
];

const IEQSOLUTE_SM: [usize; JSOL + 1] = [
    MDUMM, MDUMM, MAISU, MAINO, MAICL, MDUMM, MAISU, MAISU, MAIHS, MAINO, MAICL, MAISU, MAISU,
    MAIHS, MAINO, MAICL, MAISU, MAISU, MAIHS, MAINO, MAICL, MDUMM, MAISU, MDUMM, MAINO, MAICL,
    MDUMM, MAISU, MDUMM, MAINO, MAICL,
];

const EQ_MS: [f64; JSOL + 1] = [
    0.0, 0.018020, 0.098090, 0.063020, 0.036460, 0.017040, 0.247300, 0.132170, 0.115130, 0.080060,
    0.053500, 0.262120, 0.142050, 0.120070, 0.085000, 0.058440, 0.310444, 0.174266, 0.136178,
    0.101108, 0.074548, 0.000000, 0.136150, 0.000000, 0.164100, 0.110980, 0.000000, 0.120375,
    0.000000, 0.148325, 0.095205,
];

const EQ_DS: [f64; JSOL + 1] = [
    0.0, 997.0, 1830.0, 1513.0, 1490.0, 696.0, 1775.0, 1770.0, 1780.0, 1720.0, 1519.0, 2565.0,
    2700.0, 2430.0, 2260.0, 2170.0, 2490.0, 2660.0, 2320.0, 2110.0, 1988.0, 1700.0, 2960.0, 1700.0,
    2500.0, 2150.0, 1000.0, 2660.0, 1000.0, 2300.0, 2325.0,
];

const EQ_ZA: [f64; JSOL + 1] = [
    0.0, 1.0, 2.0, 1.0, 1.0, 1.0, 3.0, 2.0, 1.0, 1.0, 1.0, 3.0, 2.0, 1.0, 1.0, 1.0, 3.0, 2.0, 1.0,
    1.0, 1.0, 3.0, 2.0, 3.0, 2.0, 2.0, 1.0, 2.0, 1.0, 2.0, 2.0,
];

const EQ_NS: [f64; JSOL + 1] = [
    0.0, 2.0, 3.0, 2.0, 2.0, 1.0, 5.0, 3.0, 2.0, 2.0, 2.0, 5.0, 3.0, 2.0, 2.0, 2.0, 5.0, 3.0, 2.0,
    2.0, 2.0, 5.0, 2.0, 5.0, 3.0, 3.0, 1.0, 2.0, 1.0, 3.0, 3.0,
];

const EQ_NI: [f64; JSOL + 1] = [
    0.0, 1.000000, 1.761309, 1.793689, 2.681333, 0.527416, 1.616356, 1.274822, 1.253573, 1.051480,
    1.243054, 1.000000, 1.278762, 1.293906, 1.160345, 1.358377, 1.000000, 1.286445, 1.308499,
    1.014102, 1.256989, 1.000000, 1.271828, 1.000000, 1.586562, 2.024869, 1.000000, 1.435281,
    1.000000, 1.878693, 2.107772,
];

const EQ_RHD: [f64; JSOL + 1] = [
    0.0, 1.000000, 1.000000, 1.000000, 1.000000, 1.000000, 0.690000, 0.799700, 0.400000, 0.618300,
    0.771000, 0.390000, 0.930000, 0.520000, 0.737900, 0.752800, 1.000000, 0.975000, 0.860000,
    0.924800, 0.842600, 1.000000, 0.990000, 1.000000, 0.490600, 0.283000, 1.000000, 0.861300,
    1.000000, 0.540000, 0.328400,
];

// ---------------------------------------------------------------------------
// Core `AER_EQSAM4CLIM` scalar computation (non-generic f64)
// ---------------------------------------------------------------------------

/// Input state for a single `AER_EQSAM4CLIM` equilibrium calculation.
#[derive(Debug, Clone, Copy)]
pub struct Eqsam4ClimInput {
    pub pressure: f64,
    pub temperature: f64,
    pub rh: f64,
    pub cloud_water: f64,
    pub rain_water: f64,
    pub aer_water_in: f64,
    pub dry_diameter: f64,
    pub cations: [f64; MCATI],
    pub anions: [f64; MANIO],
    pub aer_ph_in: f64,
    pub cloud_ph_in: f64,
    pub rain_ph_in: f64,
}

/// Output state from a single `AER_EQSAM4CLIM` equilibrium calculation.
#[derive(Debug, Clone, Copy, Default)]
pub struct Eqsam4ClimPoint {
    pub aer_water: f64,
    pub total_water: f64,
    pub hno3_gas: f64,
    pub hcl_gas: f64,
    pub nh3_gas: f64,
    pub h2so4_gas: f64,
    pub nh4_aq: f64,
    pub nh4_solid: f64,
    pub no3_aq: f64,
    pub no3_solid: f64,
    pub no3_na: f64,
    pub no3_ca: f64,
    pub no3_other: f64,
    pub pm_dry_umol: f64,
    pub pm_aq_umol: f64,
    pub pm_dry_ug: f64,
    pub pm_total_ug: f64,
    pub wet_density: f64,
    pub volume: f64,
    pub ph: f64,
    pub aer_ph: f64,
    pub cloud_ph: f64,
    pub rain_ph: f64,
    pub h_plus: f64,
    pub growth_factor: f64,
    pub domain: f64,
    pub eq_skip: bool,
}

impl Eqsam4ClimPoint {
    fn nan() -> Self {
        Self {
            aer_water: f64::NAN,
            total_water: f64::NAN,
            hno3_gas: f64::NAN,
            hcl_gas: f64::NAN,
            nh3_gas: f64::NAN,
            h2so4_gas: f64::NAN,
            nh4_aq: f64::NAN,
            nh4_solid: f64::NAN,
            no3_aq: f64::NAN,
            no3_solid: f64::NAN,
            no3_na: f64::NAN,
            no3_ca: f64::NAN,
            no3_other: f64::NAN,
            pm_dry_umol: f64::NAN,
            pm_aq_umol: f64::NAN,
            pm_dry_ug: f64::NAN,
            pm_total_ug: f64::NAN,
            wet_density: f64::NAN,
            volume: f64::NAN,
            ph: f64::NAN,
            aer_ph: f64::NAN,
            cloud_ph: f64::NAN,
            rain_ph: f64::NAN,
            h_plus: f64::NAN,
            growth_factor: f64::NAN,
            domain: f64::NAN,
            eq_skip: true,
        }
    }
}

#[inline(never)]
pub(crate) fn eqsam4clim_core(inp: &Eqsam4ClimInput, env: &ResolvedEqsamEnv) -> Eqsam4ClimPoint {
    let c = &env.c;
    if !inp.pressure.is_finite()
        || !inp.temperature.is_finite()
        || !inp.rh.is_finite()
        || !inp.cloud_water.is_finite()
        || !inp.rain_water.is_finite()
        || !inp.aer_water_in.is_finite()
        || !inp.dry_diameter.is_finite()
        || inp.pressure <= 0.0
        || inp.temperature <= 0.0
        || inp.cations.iter().any(|v| !v.is_finite())
        || inp.anions.iter().any(|v| !v.is_finite())
    {
        return Eqsam4ClimPoint::nan();
    }

    let realzero = f64::MIN_POSITIVE;
    let eq_r = c.r_gas_eqsam / c.p_atm;
    let aq_wh2o = inp.aer_water_in;
    let eq_tt = inp.temperature;
    let eq_rh = inp.rh.clamp(c.rh_min, c.rh_max);

    let mut eqxp = [0.0_f64; MCATI + 1];
    let mut eqxm = [0.0_f64; MANIO + 1];
    let mut eq_xpi = 0.0_f64;
    let mut eq_xmi = 0.0_f64;
    for ij in 1..=MCATI {
        eqxp[ij] = inp.cations[ij - 1];
        eq_xpi += eqxp[ij] * EQXPZ[ij];
    }
    for ij in 1..=MANIO {
        eqxm[ij] = inp.anions[ij - 1];
        eq_xmi += eqxm[ij] * EQXMZ[ij];
    }

    if eq_xpi + eq_xmi < c.tinyx {
        return Eqsam4ClimPoint {
            aer_water: aq_wh2o,
            total_water: aq_wh2o,
            nh4_aq: inp.cations[0],
            no3_aq: inp.anions[2],
            aer_ph: inp.aer_ph_in,
            cloud_ph: inp.cloud_ph_in,
            rain_ph: inp.rain_ph_in,
            eq_skip: true,
            ..Default::default()
        };
    }

    // Domains (lmetastable = .TRUE., lHSO4 = .TRUE., lrhdm = .TRUE., lvola = .TRUE.)
    let _iwateq = 1usize; // metastable when lmetastable = .TRUE.
    let tso4 = eqxm[MAIHS] + eqxm[MAISU];
    let x1 = EQXMZ[MAIHS] * eqxm[MAIHS];
    let mut x2 = EQXMZ[MAISU];
    if eq_xpi > 0.0 && eq_xpi < x1 + x2 {
        let mut is_idx = EQASU;
        if eqxp[MCIAM] >= eqxm[MAISU] * 0.5 {
            is_idx = EQAHS;
        }
        if eqxp[MCIPO] >= eqxm[MAISU] * 0.5 {
            is_idx = EQPHS;
        }
        if eqxp[MCISO] >= eqxm[MAISU] * 0.5 {
            is_idx = EQSHS;
        }
        if eq_rh >= EQ_RHD[is_idx] {
            x2 = c.hso4_rhd_x2;
        }
    }
    x2 *= eqxm[MAISU];
    let x3 = EQXPZ[MCIAM] * eqxp[MCIAM];
    let id_eq: usize;
    if eq_xpi < c.tinyx && tso4 > c.tinyx {
        id_eq = 5;
        eqxm[MAISU] += eqxm[MAIHS];
        eqxm[MAIHS] = 0.0;
    } else if eq_xpi > c.tinyx && eq_xpi < tso4 {
        id_eq = 4;
        eqxm[MAIHS] += eqxm[MAISU];
        eqxm[MAISU] = 0.0;
    } else if eq_xpi >= tso4 && eq_xpi < x1 + x2 {
        id_eq = 3;
        eqxm[MAISU] += eqxm[MAIHS];
        eqxm[MAIHS] = 0.0;
        let xz = (x1 + x2 - eq_xpi).max(0.0);
        eqxm[MAIHS] += xz;
        eqxm[MAISU] -= xz;
    } else if eq_xpi >= x1 + x2 && eq_xpi - x3 < tso4 {
        id_eq = 2;
    } else if eq_xpi - x3 >= tso4 {
        id_eq = 1;
    } else {
        id_eq = 0;
    }
    if id_eq <= 2 {
        eqxm[MAISU] += eqxm[MAIHS];
        eqxm[MAIHS] = 0.0;
    }

    let mw = c.mw_h2o;
    let dw = c.rho_h2o;
    let mut eq_wh2o = 0.0_f64;
    let mut eq_molm = 0.0_f64;
    let mut eq_ms = 0.0_f64;
    let mut eq_ns = 0.0_f64;
    let mut eq_nzm = 0.0_f64;
    let mut eq_rhdm = 1.0_f64;
    let mut eq_gf = 1.0_f64;
    let mut eq_rho = 1.0_f64;

    let mut eqyp = [[0.0_f64; 2]; MCATI + 1];
    let mut eqym = [[0.0_f64; 2]; MANIO + 1];
    let mut eqyg = [0.0_f64; JGAS + 1];

    let mut ieqsalt = [0usize; JSOL + 1];
    let mut eqxy_mol = [0.0_f64; JSOL + 1];
    let mut eqxy_rhd = [1.0_f64; JSOL + 1];
    let mut eqys_ap = [0.0_f64; JSOL + 1];
    let eqys_dp = [0.0_f64; JSOL + 1];

    let mut eq_ph = -999.0_f64;
    let mut eq_ph_aer = -999.0_f64;
    let mut eq_ph_cloud = -999.0_f64;
    let mut eq_ph_rain = -999.0_f64;

    // Neutralization / reaction order
    if id_eq < 3 {
        let ord = [
            EQCSU, EQMSU, EQPSU, EQSSU, EQASU, EQCNO, EQMNO, EQPNO, EQSNO, EQANO, EQCCL, EQMCL,
            EQPCL, EQSCL, EQACL,
        ];
        ieqsalt[1..=ord.len()].copy_from_slice(&ord);
    } else if id_eq == 3 {
        let ord = [EQCSU, EQMSU, EQPSU, EQPHS, EQSSU, EQSHS, EQASU, EQAHS];
        ieqsalt[1..=ord.len()].copy_from_slice(&ord);
    } else if id_eq == 4 {
        let ord = [EQCSU, EQMSU, EQPHS, EQSHS, EQAHS, EQHSA, EQALC];
        ieqsalt[1..=ord.len()].copy_from_slice(&ord);
    } else {
        ieqsalt[1] = EQHSA;
        ieqsalt[2] = EQALC;
    }

    // Solute molality (3 iterations, lke = .FALSE., eqxyKe = 1, eqxyA = 1)
    for &is_idx in &ieqsalt[1..=JSOL] {
        if !LEQSOLUTE[is_idx] {
            continue;
        }
        let z = EQ_NI[is_idx];
        let mut mol = ((1.0 / eq_rh - 1.0) / mw / z).powf(1.0 / z);
        for _ in 0..3 {
            let xs = 1.0 / (1.0 / (EQ_MS[is_idx] * mol) + 1.0);
            let b = xs.powf(1.0 / (1.0 + z + xs));
            let c_val = ((1.0 / eq_rh - 1.0) / mw / z).powf(1.0 / z);
            if b < c_val {
                mol = c_val - b;
            }
        }
        eqxy_mol[is_idx] = mol;
    }

    // IWATeq == 1 when lmetastable = .TRUE.
    for &is_idx in &ieqsalt[1..=JSOL] {
        eqxy_rhd[is_idx] = eq_rh;
    }

    // Equilibrium
    for &is_idx in &ieqsalt[1..=JSOL] {
        if !LEQSOLUTE[is_idx] {
            continue;
        }
        let ip = IEQSOLUTE_SP[is_idx];
        let im = IEQSOLUTE_SM[is_idx];
        if ip == 0 || im == 0 || id_eq == 5 {
            continue;
        }
        if eqxp[ip] * eqxm[im] > realzero {
            let xz = (EQXPZ[ip] * eqxp[ip]).min(EQXMZ[im] * eqxm[im]).max(0.0);
            eqxp[ip] = (eqxp[ip] - xz / EQXPZ[ip]).max(0.0);
            eqxm[im] = (eqxm[im] - xz / EQXMZ[im]).max(0.0);
            eqys_ap[is_idx] += xz / EQ_ZA[is_idx];
            eq_ns += eqys_ap[is_idx];
        } else {
            eqxy_rhd[is_idx] = 1.0;
        }
    }

    // lrhdm = .TRUE., IWATeq == 1 so eqRHDM stays 1.0 (only executes if IWATeq == 2)
    let _ = (
        &mut eq_molm,
        &mut eq_ms,
        &mut eq_nzm,
        &mut eq_rhdm,
        &mut eq_ns,
    );

    // Gas/aerosol partitioning of semi-volatiles (lvola = .TRUE., lmixs = .FALSE.)
    for &is_idx in &IEQVOLA {
        if !LEQSOLUTE[is_idx] || id_eq > 2 {
            continue;
        }
        let ip = IEQSOLUTE_SP[is_idx];
        let im = IEQSOLUTE_SM[is_idx];
        let xz = eqys_ap[is_idx];
        if xz > c.tinyx {
            let t0t = c.t_ref / eq_tt;
            let coef_t = 1.0 + t0t.ln() - t0t;
            let x1_v = 1.0 / (1.0 / (EQ_MS[is_idx] * eqxy_mol[is_idx]) + 1.0);
            let x2_v = (2.0 * x1_v * x1_v).clamp(0.0, 2.0);
            let xrhdmin = eqxy_rhd[is_idx];
            let x3_v = if is_idx == EQACL {
                c.keq_acl_ref * (c.keq_acl_t1 * (t0t - 1.0) + c.keq_acl_t2 * coef_t).exp()
            } else {
                c.keq_ano_ref * (c.keq_ano_t1 * (t0t - 1.0) + c.keq_ano_t2 * coef_t).exp()
            };
            let mut keq = x3_v / (eq_r * eq_tt) / (eq_r * eq_tt);
            let coef = if eq_rh < xrhdmin {
                1.0
            } else {
                if is_idx == EQACL {
                    keq *= c.keq_acl_wet_factor;
                }
                x2_v
            };
            keq *= coef;
            let s1 = eqxp[ip] + eqxm[im];
            let s2 = (s1 * s1 + 4.0 * keq).sqrt();
            let dx = (0.5 * (-s1 + s2)).min(xz);
            eqxp[ip] += dx;
            eqxm[im] += dx;
            eqys_ap[is_idx] = (eqys_ap[is_idx] - dx).max(0.0);
        }
    }

    // Aerosol water (AW) [kg/m^3(air)]
    for &is_idx in &ieqsalt[1..=JSOL] {
        if LEQSOLUTE[is_idx] && eqxy_mol[is_idx] > realzero {
            eq_wh2o += eqys_ap[is_idx] / eqxy_mol[is_idx];
        }
    }

    // Remaining H+/OH- [mol]
    eq_xpi = 0.0;
    eq_xmi = 0.0;
    for ij in 1..=MCATI {
        eq_xpi += eqxp[ij] * EQXPZ[ij];
    }
    for ij in 1..=MANIO {
        eq_xmi += eqxm[ij] * EQXMZ[ij];
    }

    // Residual gases
    for &is_idx in &IEQGASES {
        let ip = IEQSOLUTE_SP[is_idx];
        let im = IEQSOLUTE_SM[is_idx];
        let xz = if is_idx == EQXAM {
            eqxp[ip]
        } else if is_idx == EQHSA {
            eqxm[MAISU] + eqxm[MAIHS]
        } else {
            eqxm[im]
        };
        if xz < realzero {
            continue;
        }
        if is_idx == EQHNA {
            eqyg[1] = xz;
            eqxm[im] = 0.0;
        } else if is_idx == EQHCA {
            eqyg[2] = xz;
            eqxm[im] = 0.0;
        } else if is_idx == EQXAM {
            eqyg[3] = xz;
            eqxp[ip] = 0.0;
        } else if is_idx == EQHSA && eqxy_mol[EQALC] > realzero {
            eq_wh2o += xz / eqxy_mol[EQALC];
        }
    }

    let t_wh2o = aq_wh2o + eq_wh2o + inp.cloud_water + inp.rain_water;
    if t_wh2o > c.water_min_ph {
        let t0t = c.t_ref / eq_tt;
        let coef = 1.0 + t0t.ln() - t0t;
        let keq = c.kw_ref * (c.kw_t1 * (t0t - 1.0) + c.kw_t2 * coef).exp();
        let akw = keq.sqrt();
        let yy = akw / mw / (1.0 - eq_rh * eq_rh);
        let xz = yy - eq_xpi + eq_xmi;
        let hplus_raw = if xz < 0.0 {
            t_wh2o / 10.0_f64.powf(c.ph_neutral + (-xz / c.ph_hplus_scale).ln())
        } else if xz == 0.0 {
            yy * c.ph_oh_scale
        } else {
            xz * c.ph_oh_scale
        };
        eq_ph = -(hplus_raw / t_wh2o).log10();
        let l_wh2o = aq_wh2o + eq_wh2o;
        if l_wh2o > c.water_min_ph {
            eq_ph_aer = -(hplus_raw / l_wh2o).log10();
        }
        if inp.cloud_water > c.water_min_ph {
            eq_ph_cloud = -(hplus_raw / inp.cloud_water).log10();
        }
        if inp.rain_water > c.water_min_ph {
            eq_ph_rain = -(hplus_raw / inp.rain_water).log10();
        }
    }

    // Output aggregation
    let mut eq_apm = 0.0_f64;
    let mut eq_spm = 0.0_f64;
    let mut eq_pmt = 0.0_f64;
    let mut eq_pms = 0.0_f64;
    let mut eq_vol = 0.0_f64;

    for ij in 1..=MCATI {
        eqyp[ij][0] += eqxp[ij];
        eq_apm += eqxp[ij];
        eq_pmt += eqxp[ij] * EQXPM[ij];
    }
    for ij in 1..=MANIO {
        eqym[ij][0] += eqxm[ij];
        eq_apm += eqxm[ij];
        eq_pmt += eqxm[ij] * EQXMM[ij];
    }
    for ij in 0..MCATI {
        let su = IEQSU[ij];
        eqym[MAISU][0] += eqys_ap[su] * EQ_ZA[su] / EQXMZ[IEQSOLUTE_SM[su]];
        eqym[MAISU][1] += eqys_dp[su] * EQ_ZA[su] / EQXMZ[IEQSOLUTE_SM[su]];
        let hs = IEQHS[ij];
        eqym[MAIHS][0] += eqys_ap[hs] * EQ_ZA[hs] / EQXMZ[IEQSOLUTE_SM[hs]];
        eqym[MAIHS][1] += eqys_dp[hs] * EQ_ZA[hs] / EQXMZ[IEQSOLUTE_SM[hs]];
        let no = IEQNO[ij];
        eqym[MAINO][0] += eqys_ap[no] * EQ_ZA[no] / EQXMZ[IEQSOLUTE_SM[no]];
        eqym[MAINO][1] += eqys_dp[no] * EQ_ZA[no] / EQXMZ[IEQSOLUTE_SM[no]];
        let cl = IEQCL[ij];
        eqym[MAICL][0] += eqys_ap[cl] * EQ_ZA[cl] / EQXMZ[IEQSOLUTE_SM[cl]];
        eqym[MAICL][1] += eqys_dp[cl] * EQ_ZA[cl] / EQXMZ[IEQSOLUTE_SM[cl]];
    }
    for ij in 0..MANIO {
        let am = IEQAMS[ij];
        eqyp[MCIAM][0] += eqys_ap[am] * EQ_ZA[am] / EQXPZ[IEQSOLUTE_SP[am]];
        eqyp[MCIAM][1] += eqys_dp[am] * EQ_ZA[am] / EQXPZ[IEQSOLUTE_SP[am]];
        let so = IEQSOS[ij];
        eqyp[MCISO][0] += eqys_ap[so] * EQ_ZA[so] / EQXPZ[IEQSOLUTE_SP[so]];
        eqyp[MCISO][1] += eqys_dp[so] * EQ_ZA[so] / EQXPZ[IEQSOLUTE_SP[so]];
        let po = IEQPOS[ij];
        eqyp[MCIPO][0] += eqys_ap[po] * EQ_ZA[po] / EQXPZ[IEQSOLUTE_SP[po]];
        eqyp[MCIPO][1] += eqys_dp[po] * EQ_ZA[po] / EQXPZ[IEQSOLUTE_SP[po]];
        let ca = IEQCAS[ij];
        eqyp[MCICA][0] += eqys_ap[ca] * EQ_ZA[ca] / EQXPZ[IEQSOLUTE_SP[ca]];
        eqyp[MCICA][1] += eqys_dp[ca] * EQ_ZA[ca] / EQXPZ[IEQSOLUTE_SP[ca]];
        let mg = IEQMGS[ij];
        eqyp[MCIMG][0] += eqys_ap[mg] * EQ_ZA[mg] / EQXPZ[IEQSOLUTE_SP[mg]];
        eqyp[MCIMG][1] += eqys_dp[mg] * EQ_ZA[mg] / EQXPZ[IEQSOLUTE_SP[mg]];
    }

    let x_no3_2na = (eqys_dp[EQSNO] + eqys_ap[EQSNO]) * EQ_ZA[EQSNO] / EQXPZ[IEQSOLUTE_SP[EQSNO]];
    let x_no3_2ca = (eqys_dp[EQCNO] + eqys_ap[EQCNO]) * EQ_ZA[EQCNO] / EQXPZ[IEQSOLUTE_SP[EQCNO]];
    let x_no3_2oth = (eqys_dp[EQPNO] + eqys_ap[EQPNO]) * EQ_ZA[EQPNO] / EQXPZ[IEQSOLUTE_SP[EQPNO]]
        + (eqys_dp[EQMNO] + eqys_ap[EQMNO]) * EQ_ZA[EQMNO] / EQXPZ[IEQSOLUTE_SP[EQMNO]];

    for is_idx in 1..=JSOL {
        if !LEQSOLUTE[is_idx] {
            continue;
        }
        eq_spm += eqys_dp[is_idx] * EQ_NS[is_idx];
        eq_apm += eqys_ap[is_idx] * EQ_NS[is_idx];
        eq_pmt += eqys_ap[is_idx] * EQ_MS[is_idx];
        eq_pms += eqys_dp[is_idx] * EQ_MS[is_idx];
        eq_vol += eqys_ap[is_idx] * EQ_MS[is_idx] / EQ_DS[is_idx];
        eq_vol += eqys_dp[is_idx] * EQ_MS[is_idx] / EQ_DS[is_idx];
    }

    eq_pmt += eq_pms;
    if eq_vol > realzero {
        eq_rho = eq_pmt / eq_vol;
    }
    if eq_pmt > c.pm_min_gf {
        eq_gf = (eq_rho / dw * eq_wh2o / eq_pmt + 1.0).powf(1.0 / 3.0);
    }

    let x_pmt = eq_pmt * 1.0e9;
    let x_pms = eq_pms * 1.0e9;
    let x_spm = eq_spm * 1.0e6;
    let x_apm = eq_apm * 1.0e6;
    let eq_hplus = if eq_ph > -999.0 {
        10.0_f64.powf(-eq_ph)
    } else {
        0.0
    };
    let x_rho = eq_rho * 1.0e-3;
    let x_vol = x_pmt / x_rho;

    let _ = EQDUM;
    let _ = EQH2O;
    let _ = EQSLC;
    let _ = EQPLC;
    let _ = EQC01;
    let _ = EQC02;
    let _ = EQM01;
    let _ = EQM02;

    Eqsam4ClimPoint {
        aer_water: aq_wh2o + eq_wh2o,
        total_water: t_wh2o,
        hno3_gas: eqyg[1],
        hcl_gas: eqyg[2],
        nh3_gas: eqyg[3],
        h2so4_gas: eqyg[4],
        nh4_aq: eqyp[MCIAM][0],
        nh4_solid: eqyp[MCIAM][1],
        no3_aq: eqym[MAINO][0],
        no3_solid: eqym[MAINO][1],
        no3_na: x_no3_2na,
        no3_ca: x_no3_2ca,
        no3_other: x_no3_2oth,
        pm_dry_umol: x_spm,
        pm_aq_umol: x_apm,
        pm_dry_ug: x_pms,
        pm_total_ug: x_pmt,
        wet_density: x_rho,
        volume: x_vol,
        ph: eq_ph,
        aer_ph: eq_ph_aer.clamp(c.ph_min, c.ph_max),
        cloud_ph: eq_ph_cloud.clamp(c.ph_min, c.ph_max),
        rain_ph: eq_ph_rain.clamp(c.ph_min, c.ph_max),
        h_plus: eq_hplus,
        growth_factor: eq_gf,
        domain: id_eq as f64,
        eq_skip: false,
    }
}

// ---------------------------------------------------------------------------
// Pointwise batch `diagnose_eqsam4clim`
// ---------------------------------------------------------------------------

/// Batch output of [`diagnose_eqsam4clim_batch_with_constants`].
#[derive(Debug, Clone, PartialEq)]
pub struct Eqsam4ClimBatch<T: FullposFloat> {
    pub aer_water: Vec<T>,
    pub total_water: Vec<T>,
    pub hno3_gas: Vec<T>,
    pub hcl_gas: Vec<T>,
    pub nh3_gas: Vec<T>,
    pub h2so4_gas: Vec<T>,
    pub nh4_aq: Vec<T>,
    pub nh4_solid: Vec<T>,
    pub no3_aq: Vec<T>,
    pub no3_solid: Vec<T>,
    pub no3_na: Vec<T>,
    pub no3_ca: Vec<T>,
    pub no3_other: Vec<T>,
    pub pm_dry_umol: Vec<T>,
    pub pm_aq_umol: Vec<T>,
    pub pm_dry_ug: Vec<T>,
    pub pm_total_ug: Vec<T>,
    pub wet_density: Vec<T>,
    pub volume: Vec<T>,
    pub ph: Vec<T>,
    pub aer_ph: Vec<T>,
    pub cloud_ph: Vec<T>,
    pub rain_ph: Vec<T>,
    pub h_plus: Vec<T>,
    pub growth_factor: Vec<T>,
    pub domain: Vec<T>,
}

#[inline(always)]
fn opt_at<T: FullposFloat>(opt: Option<&[T]>, idx: usize, default: f64) -> f64 {
    match opt {
        Some(s) => s[idx].to_f64(),
        None => default,
    }
}

/// Evaluate `AER_EQSAM4CLIM` across contiguous 1-D slices.
#[allow(clippy::too_many_arguments)]
pub fn diagnose_eqsam4clim_batch_with_constants<T: FullposFloat>(
    pressure: &[T],
    temperature: &[T],
    rh: &[T],
    nh4: Option<&[T]>,
    na: Option<&[T]>,
    k: Option<&[T]>,
    ca: Option<&[T]>,
    mg: Option<&[T]>,
    so4: Option<&[T]>,
    hso4: Option<&[T]>,
    no3: Option<&[T]>,
    cl: Option<&[T]>,
    cloud_water: Option<&[T]>,
    rain_water: Option<&[T]>,
    aer_water_in: Option<&[T]>,
    dry_diameter: Option<&[T]>,
    constants: Option<&ThermodynamicConstants>,
    eqsam_constants: Option<&Eqsam4ClimConstants>,
) -> Result<Eqsam4ClimBatch<T>> {
    let n = pressure.len();
    verify_all_lens(&[("temperature", temperature), ("rh", rh)], n)?;
    for (name, opt) in [
        ("nh4", nh4),
        ("na", na),
        ("k", k),
        ("ca", ca),
        ("mg", mg),
        ("so4", so4),
        ("hso4", hso4),
        ("no3", no3),
        ("cl", cl),
        ("cloud_water", cloud_water),
        ("rain_water", rain_water),
        ("aer_water_in", aer_water_in),
        ("dry_diameter", dry_diameter),
    ] {
        if let Some(s) = opt {
            verify_len(name, s, n)?;
        }
    }

    let env = resolve_eqsam_env(constants, eqsam_constants)?;

    let mut out = Eqsam4ClimBatch {
        aer_water: vec![T::ZERO; n],
        total_water: vec![T::ZERO; n],
        hno3_gas: vec![T::ZERO; n],
        hcl_gas: vec![T::ZERO; n],
        nh3_gas: vec![T::ZERO; n],
        h2so4_gas: vec![T::ZERO; n],
        nh4_aq: vec![T::ZERO; n],
        nh4_solid: vec![T::ZERO; n],
        no3_aq: vec![T::ZERO; n],
        no3_solid: vec![T::ZERO; n],
        no3_na: vec![T::ZERO; n],
        no3_ca: vec![T::ZERO; n],
        no3_other: vec![T::ZERO; n],
        pm_dry_umol: vec![T::ZERO; n],
        pm_aq_umol: vec![T::ZERO; n],
        pm_dry_ug: vec![T::ZERO; n],
        pm_total_ug: vec![T::ZERO; n],
        wet_density: vec![T::ZERO; n],
        volume: vec![T::ZERO; n],
        ph: vec![T::ZERO; n],
        aer_ph: vec![T::ZERO; n],
        cloud_ph: vec![T::ZERO; n],
        rain_ph: vec![T::ZERO; n],
        h_plus: vec![T::ZERO; n],
        growth_factor: vec![T::ZERO; n],
        domain: vec![T::ZERO; n],
    };
    if n == 0 {
        return Ok(out);
    }

    struct EqsamTile<'a, T> {
        start: usize,
        aw: &'a mut [T],
        tw: &'a mut [T],
        hg: &'a mut [T],
        cg: &'a mut [T],
        ng: &'a mut [T],
        sg: &'a mut [T],
        naq: &'a mut [T],
        nsol: &'a mut [T],
        no3a: &'a mut [T],
        no3s: &'a mut [T],
        nna: &'a mut [T],
        nca: &'a mut [T],
        noth: &'a mut [T],
        pdu: &'a mut [T],
        pau: &'a mut [T],
        pdg: &'a mut [T],
        ptg: &'a mut [T],
        rho: &'a mut [T],
        vol: &'a mut [T],
        ph: &'a mut [T],
        aph: &'a mut [T],
        cph: &'a mut [T],
        rph: &'a mut [T],
        hp: &'a mut [T],
        gf: &'a mut [T],
        dom: &'a mut [T],
    }

    let ntiles = n.div_ceil(STREAM_TILE_COLS);
    let mut c_aw = out.aer_water.chunks_mut(STREAM_TILE_COLS);
    let mut c_tw = out.total_water.chunks_mut(STREAM_TILE_COLS);
    let mut c_hg = out.hno3_gas.chunks_mut(STREAM_TILE_COLS);
    let mut c_cg = out.hcl_gas.chunks_mut(STREAM_TILE_COLS);
    let mut c_ng = out.nh3_gas.chunks_mut(STREAM_TILE_COLS);
    let mut c_sg = out.h2so4_gas.chunks_mut(STREAM_TILE_COLS);
    let mut c_naq = out.nh4_aq.chunks_mut(STREAM_TILE_COLS);
    let mut c_nsol = out.nh4_solid.chunks_mut(STREAM_TILE_COLS);
    let mut c_no3a = out.no3_aq.chunks_mut(STREAM_TILE_COLS);
    let mut c_no3s = out.no3_solid.chunks_mut(STREAM_TILE_COLS);
    let mut c_nna = out.no3_na.chunks_mut(STREAM_TILE_COLS);
    let mut c_nca = out.no3_ca.chunks_mut(STREAM_TILE_COLS);
    let mut c_noth = out.no3_other.chunks_mut(STREAM_TILE_COLS);
    let mut c_pdu = out.pm_dry_umol.chunks_mut(STREAM_TILE_COLS);
    let mut c_pau = out.pm_aq_umol.chunks_mut(STREAM_TILE_COLS);
    let mut c_pdg = out.pm_dry_ug.chunks_mut(STREAM_TILE_COLS);
    let mut c_ptg = out.pm_total_ug.chunks_mut(STREAM_TILE_COLS);
    let mut c_rho = out.wet_density.chunks_mut(STREAM_TILE_COLS);
    let mut c_vol = out.volume.chunks_mut(STREAM_TILE_COLS);
    let mut c_ph = out.ph.chunks_mut(STREAM_TILE_COLS);
    let mut c_aph = out.aer_ph.chunks_mut(STREAM_TILE_COLS);
    let mut c_cph = out.cloud_ph.chunks_mut(STREAM_TILE_COLS);
    let mut c_rph = out.rain_ph.chunks_mut(STREAM_TILE_COLS);
    let mut c_hp = out.h_plus.chunks_mut(STREAM_TILE_COLS);
    let mut c_gf = out.growth_factor.chunks_mut(STREAM_TILE_COLS);
    let mut c_dom = out.domain.chunks_mut(STREAM_TILE_COLS);

    let mut tiles = Vec::with_capacity(ntiles);
    for tile_idx in 0..ntiles {
        let (
            Some(aw),
            Some(tw),
            Some(hg),
            Some(cg),
            Some(ng),
            Some(sg),
            Some(naq),
            Some(nsol),
            Some(no3a),
            Some(no3s),
            Some(nna),
            Some(nca),
            Some(noth),
            Some(pdu),
            Some(pau),
            Some(pdg),
            Some(ptg),
            Some(rho),
            Some(vol),
            Some(ph),
            Some(aph),
            Some(cph),
            Some(rph),
            Some(hp),
            Some(gf),
            Some(dom),
        ) = (
            c_aw.next(),
            c_tw.next(),
            c_hg.next(),
            c_cg.next(),
            c_ng.next(),
            c_sg.next(),
            c_naq.next(),
            c_nsol.next(),
            c_no3a.next(),
            c_no3s.next(),
            c_nna.next(),
            c_nca.next(),
            c_noth.next(),
            c_pdu.next(),
            c_pau.next(),
            c_pdg.next(),
            c_ptg.next(),
            c_rho.next(),
            c_vol.next(),
            c_ph.next(),
            c_aph.next(),
            c_cph.next(),
            c_rph.next(),
            c_hp.next(),
            c_gf.next(),
            c_dom.next(),
        )
        else {
            break;
        };
        tiles.push(EqsamTile {
            start: tile_idx * STREAM_TILE_COLS,
            aw,
            tw,
            hg,
            cg,
            ng,
            sg,
            naq,
            nsol,
            no3a,
            no3s,
            nna,
            nca,
            noth,
            pdu,
            pau,
            pdg,
            ptg,
            rho,
            vol,
            ph,
            aph,
            cph,
            rph,
            hp,
            gf,
            dom,
        });
    }

    let run_tile = |tile: EqsamTile<'_, T>| {
        for offset in 0..tile.aw.len() {
            let i = tile.start + offset;
            let inp = Eqsam4ClimInput {
                pressure: pressure[i].to_f64(),
                temperature: temperature[i].to_f64(),
                rh: rh[i].to_f64(),
                cloud_water: opt_at(cloud_water, i, 0.0),
                rain_water: opt_at(rain_water, i, 0.0),
                aer_water_in: opt_at(aer_water_in, i, 0.0),
                dry_diameter: opt_at(dry_diameter, i, 1.0e-6),
                cations: [
                    opt_at(nh4, i, 0.0),
                    opt_at(na, i, 0.0),
                    opt_at(k, i, 0.0),
                    opt_at(ca, i, 0.0),
                    opt_at(mg, i, 0.0),
                ],
                anions: [
                    opt_at(so4, i, 0.0),
                    opt_at(hso4, i, 0.0),
                    opt_at(no3, i, 0.0),
                    opt_at(cl, i, 0.0),
                ],
                aer_ph_in: 0.0,
                cloud_ph_in: 0.0,
                rain_ph_in: 0.0,
            };
            let pt = eqsam4clim_core(&inp, &env);
            tile.aw[offset] = T::from_f64(pt.aer_water);
            tile.tw[offset] = T::from_f64(pt.total_water);
            tile.hg[offset] = T::from_f64(pt.hno3_gas);
            tile.cg[offset] = T::from_f64(pt.hcl_gas);
            tile.ng[offset] = T::from_f64(pt.nh3_gas);
            tile.sg[offset] = T::from_f64(pt.h2so4_gas);
            tile.naq[offset] = T::from_f64(pt.nh4_aq);
            tile.nsol[offset] = T::from_f64(pt.nh4_solid);
            tile.no3a[offset] = T::from_f64(pt.no3_aq);
            tile.no3s[offset] = T::from_f64(pt.no3_solid);
            tile.nna[offset] = T::from_f64(pt.no3_na);
            tile.nca[offset] = T::from_f64(pt.no3_ca);
            tile.noth[offset] = T::from_f64(pt.no3_other);
            tile.pdu[offset] = T::from_f64(pt.pm_dry_umol);
            tile.pau[offset] = T::from_f64(pt.pm_aq_umol);
            tile.pdg[offset] = T::from_f64(pt.pm_dry_ug);
            tile.ptg[offset] = T::from_f64(pt.pm_total_ug);
            tile.rho[offset] = T::from_f64(pt.wet_density);
            tile.vol[offset] = T::from_f64(pt.volume);
            tile.ph[offset] = T::from_f64(pt.ph);
            tile.aph[offset] = T::from_f64(pt.aer_ph);
            tile.cph[offset] = T::from_f64(pt.cloud_ph);
            tile.rph[offset] = T::from_f64(pt.rain_ph);
            tile.hp[offset] = T::from_f64(pt.h_plus);
            tile.gf[offset] = T::from_f64(pt.growth_factor);
            tile.dom[offset] = T::from_f64(pt.domain);
        }
    };
    par_for_each_vec(tiles, should_parallelize(n), run_tile);

    Ok(out)
}

// ---------------------------------------------------------------------------
// IFS column wrapper `AER_EQSAM4CLIM_IFS`
// ---------------------------------------------------------------------------

/// Batch output of [`diagnose_eqsam4clim_ifs_batch_with_constants`].
#[derive(Debug, Clone, PartialEq)]
pub struct Eqsam4ClimIfsBatch<T: FullposFloat> {
    pub ptno3_1: Vec<T>,
    pub ptno3_2: Vec<T>,
    pub ptnh4: Vec<T>,
    pub ptnh3: Vec<T>,
    pub pthno3: Vec<T>,
    pub pfno3_1: Vec<T>,
    pub pfno3_2: Vec<T>,
    pub pfnh4: Vec<T>,
    pub paerph: Vec<T>,
    pub pcloudph: Vec<T>,
    pub prainph: Vec<T>,
    pub paerwat: Vec<T>,
    pub pad: Vec<T>,
}

#[derive(Debug, Clone, Copy)]
struct IfsLevelInput {
    p: f64,
    t: f64,
    rho: f64,
    dz: f64,
    dp: f64,
    rh: f64,
    so4: f64,
    no3_1: f64,
    no3_2: f64,
    nh4: f64,
    nh3: f64,
    hno3: f64,
    dust1: f64,
    dust2: f64,
    dust3: f64,
    om1: f64,
    om2: f64,
    bc1: f64,
    bc2: f64,
    soa1: f64,
    soa2: f64,
    ss1: f64,
    ss2: f64,
    ss3: f64,
    ql: f64,
    cloud_frac: f64,
    precip_cov: f64,
    flx_tot: f64,
    aer_ph_in: f64,
    cloud_ph_in: f64,
    rain_ph_in: f64,
}

impl IfsLevelInput {
    #[inline]
    fn all_finite(self) -> bool {
        self.p.is_finite()
            && self.t.is_finite()
            && self.rho.is_finite()
            && self.dz.is_finite()
            && self.dp.is_finite()
            && self.rh.is_finite()
            && self.so4.is_finite()
            && self.no3_1.is_finite()
            && self.no3_2.is_finite()
            && self.nh4.is_finite()
            && self.nh3.is_finite()
            && self.hno3.is_finite()
            && self.dust1.is_finite()
            && self.dust2.is_finite()
            && self.dust3.is_finite()
            && self.om1.is_finite()
            && self.om2.is_finite()
            && self.bc1.is_finite()
            && self.bc2.is_finite()
            && self.soa1.is_finite()
            && self.soa2.is_finite()
            && self.ss1.is_finite()
            && self.ss2.is_finite()
            && self.ss3.is_finite()
            && self.ql.is_finite()
            && self.cloud_frac.is_finite()
            && self.precip_cov.is_finite()
            && self.flx_tot.is_finite()
            && self.aer_ph_in.is_finite()
            && self.cloud_ph_in.is_finite()
            && self.rain_ph_in.is_finite()
    }
}

#[derive(Debug, Clone, Copy)]
struct IfsLevelOutput {
    ptno3_1: f64,
    ptno3_2: f64,
    ptnh4: f64,
    ptnh3: f64,
    pthno3: f64,
    paerph: f64,
    pcloudph: f64,
    prainph: f64,
    paerwat: f64,
    domain: f64,
}

#[inline(never)]
fn hno3_uptake_coeff(
    wet_diam: f64,
    mass_conc: f64,
    rho_part: f64,
    zmfp: f64,
    zdghno3: f64,
    zgamma: f64,
    alpha: f64,
) -> (f64, f64) {
    let zmass = rho_part * 4.0 * RPI * (wet_diam * 0.5).powi(3) / 3.0;
    let znpart = mass_conc / zmass;
    let zkn = 2.0 * zmfp / wet_diam;
    let zkhno3 = 2.0 * RPI * wet_diam * zdghno3
        / (1.0 + (4.0 * zkn / 3.0 * zgamma) * (1.0 - (alpha * zgamma / (1.0 + zkn))));
    (znpart, znpart * zkhno3)
}

#[inline(never)]
fn eval_ifs_level(
    inp: IfsLevelInput,
    frac_ca1: f64,
    frac_ca2: f64,
    dt: f64,
    env: &ResolvedEqsamEnv,
) -> IfsLevelOutput {
    let c = &env.c;
    if !inp.all_finite()
        || !frac_ca1.is_finite()
        || !frac_ca2.is_finite()
        || inp.p <= 0.0
        || inp.t <= 0.0
        || inp.rho <= 0.0
        || inp.dz <= 0.0
    {
        return IfsLevelOutput {
            ptno3_1: f64::NAN,
            ptno3_2: f64::NAN,
            ptnh4: f64::NAN,
            ptnh3: f64::NAN,
            pthno3: f64::NAN,
            paerph: f64::NAN,
            pcloudph: f64::NAN,
            prainph: f64::NAN,
            paerwat: f64::NAN,
            domain: f64::NAN,
        };
    }

    let zrhod = RSSDENS_RHTAB[0];
    let zdryd = RSSGROWTH_RHTAB[0];
    let zrhos = RSSDENS_RHTAB[8];
    let zstandd = RSSGROWTH_RHTAB[8];
    let zdrydom = ROMGROWTH_RHTAB[0];
    let zdrydsoa = RSOAAGROWTH_RHTAB[0];
    let zdryddd = RDDGROWTH_RHTAB[0];

    let mut irh = 0usize;
    for (jtab, &thr) in RRHTAB.iter().enumerate() {
        if inp.rh * 100.0 > thr {
            irh = jtab;
        }
    }

    let zrhow = RSSDENS_RHTAB[irh];
    let zwetd = RSSGROWTH_RHTAB[irh];
    let zfactsswat = ((zwetd.powi(3) * zrhow) - (zdryd.powi(3) * zrhod)) / (zstandd * 3.0 * zrhos);

    let zvfrac_om = 1.0 / ROMGROWTH_RHTAB[irh].powi(3);
    let zrhowom = c.rho_water * (1.0 - zvfrac_om) + zvfrac_om * c.rho_om;
    let zwetdom = ROMGROWTH_RHTAB[irh];
    let zfactomwat =
        ((zwetdom.powi(3) * zrhowom) - (zdrydom.powi(3) * c.rho_om)) / (zdrydom.powi(3) * c.rho_om);

    let zvfrac_dd = 1.0 / RDDGROWTH_RHTAB[irh].powi(3);
    let zrhowdd = c.rho_water * (1.0 - zvfrac_dd) + zvfrac_dd * c.rho_dd;
    let zwetddd = RDDGROWTH_RHTAB[irh];
    let zfactddwat =
        ((zwetddd.powi(3) * zrhowdd) - (zdryddd.powi(3) * c.rho_dd)) / (zdryddd.powi(3) * c.rho_dd);

    let zvfrac_soa = 1.0 / RSOAAGROWTH_RHTAB[irh].powi(3);
    let zrhowsoa = c.rho_water * (1.0 - zvfrac_soa) + zvfrac_soa * c.rho_soa;
    let zwetdsoab = RSOABGROWTH_RHTAB[irh];
    let zfactsoawatb = ((zwetdsoab.powi(3) * zrhowsoa) - (zdrydsoa.powi(3) * c.rho_soa))
        / (zdrydsoa.powi(3) * c.rho_soa);
    let zwetdsoaa = RSOAAGROWTH_RHTAB[irh];
    let zfactsoawata = ((zwetdsoaa.powi(3) * zrhowsoa) - (zdrydsoa.powi(3) * c.rho_soa))
        / (zdrydsoa.powi(3) * c.rho_soa);

    let ztotss = inp.ss1 + inp.ss2 + inp.ss3;
    let ztotdust = inp.dust1 + inp.dust2 + inp.dust3;

    let ztotwatss = (inp.ss3 + inp.ss2) * zfactsswat * inp.rho;
    let ztotwatdd = ztotdust * zfactddwat * inp.rho;
    let ztotwatom = inp.om1 * zfactomwat * inp.rho;
    let ztotwatsoa = (inp.soa1 * zfactsoawatb + inp.soa2 * zfactsoawata).max(0.0) * inp.rho;
    let zxwh2o = ztotwatss + ztotwatom + ztotwatsoa + ztotwatdd;

    let zxyma = [
        inp.so4 * inp.rho / c.mw_so4,
        0.0,
        (inp.no3_1 + inp.no3_2) * inp.rho / c.mw_no3 + inp.hno3 * inp.rho / c.mw_hno3,
        c.ss_cl_frac * ztotss * inp.rho / c.mw_cl,
    ];
    let zxypa = [
        inp.nh4 * inp.rho / c.mw_nh4 + inp.nh3 * inp.rho / c.mw_nh3,
        c.ss_na_frac * ztotss * inp.rho / c.mw_na + c.dust_na_frac * ztotdust * inp.rho / c.mw_dust,
        c.dust_k_frac * ztotdust * inp.rho / c.mw_dust
            + c.om_bc_k_frac * (inp.om1 + inp.om2) * inp.rho / c.mw_om
            + c.om_bc_k_frac * (inp.bc1 + inp.bc2) * inp.rho / c.mw_bc,
        ((inp.dust1 + inp.dust2) * frac_ca1 + inp.dust3 * frac_ca2) * inp.rho / c.mw_dust
            + inp.no3_2 * inp.rho / c.mw_caco3
            + c.ss_ca_frac * ztotss * inp.rho / c.mw_ca,
        c.dust_mg_frac * ztotdust * inp.rho / c.mw_dust
            + c.ss_mg_frac * ztotss * inp.rho / c.mw_nacl,
    ];

    let zlp = if inp.cloud_frac > c.cloud_frac_min {
        inp.ql * inp.rho / inp.cloud_frac
    } else {
        0.0
    };
    let zrp = if inp.precip_cov > c.precip_cov_min {
        inp.flx_tot / (inp.precip_cov * inp.dz)
    } else {
        0.0
    };

    let eq = eqsam4clim_core(
        &Eqsam4ClimInput {
            pressure: inp.p,
            temperature: inp.t,
            rh: inp.rh,
            cloud_water: zlp,
            rain_water: zrp,
            aer_water_in: zxwh2o,
            dry_diameter: 1.0e-6,
            cations: zxypa,
            anions: zxyma,
            aer_ph_in: inp.aer_ph_in,
            cloud_ph_in: inp.cloud_ph_in,
            rain_ph_in: inp.rain_ph_in,
        },
        env,
    );

    if eq.eq_skip {
        return IfsLevelOutput {
            ptno3_1: 0.0,
            ptno3_2: 0.0,
            ptnh4: 0.0,
            ptnh3: 0.0,
            pthno3: 0.0,
            paerph: eq.aer_ph,
            pcloudph: eq.cloud_ph,
            prainph: eq.rain_ph,
            paerwat: eq.aer_water,
            domain: 0.0,
        };
    }

    let zwetdni = c.rmmd_ni1 * RNI1GROWTH_RHTAB[irh] * 1.0e-6;
    let zwetdss1 = c.rmmd_ss1 * RSSGROWTH_RHTAB[irh] * 1.0e-6;
    let zwetdss2 = c.rmmd_ss2 * RSSGROWTH_RHTAB[irh] * 1.0e-6;
    let zwetdss3 = c.rmmd_ss3 * RSSGROWTH_RHTAB[irh] * 1.0e-6;
    let zwetddd1 = c.rmmd_dd1 * RDDGROWTH_RHTAB[irh] * 1.0e-6;
    let zwetddd2 = c.rmmd_dd2 * RDDGROWTH_RHTAB[irh] * 1.0e-6;
    let zwetddd3 = c.rmmd_dd3 * RDDGROWTH_RHTAB[irh] * 1.0e-6;

    let ratio_hno3 = (c.mw_hno3 + c.m_air_ifs) / c.mw_hno3;
    let zdg0 = 3.0 / (8.0 * c.avogadro_ifs * inp.rho * c.d_molec_hno3.powi(2));
    let zdghno3 = zdg0 * (c.r_gas_ifs * c.m_air_ifs / 2.0 / RPI * inp.t * ratio_hno3).powf(0.5);
    let zmfp = 3.0 * zdghno3 / (8.0 * c.r_gas_ifs * inp.t / (RPI * c.mw_hno3)).sqrt();

    let zvfrac_ni = 1.0 / RNI1GROWTH_RHTAB[irh].powi(3);
    let zrhoni = c.rho_water * (1.0 - zvfrac_ni) + zvfrac_ni * c.rho_ni1;
    let zvfrac_ss = 1.0 / RSSGROWTH_RHTAB[irh].powi(3);
    let zrhoss = c.rho_water * (1.0 - zvfrac_ss) + zvfrac_ss * c.rho_ss;
    let zvfrac_dd_p = 1.0 / RDDGROWTH_RHTAB[irh].powi(3);
    let zrhodd = c.rho_water * (1.0 - zvfrac_dd_p) + zvfrac_dd_p * c.rho_dd;

    let pairs = [
        (zwetdni, inp.no3_1, zrhoni),
        (zwetdss1, inp.ss1, zrhoss),
        (zwetdss2, inp.ss2, zrhoss),
        (zwetdss3, inp.ss3, zrhoss),
        (zwetddd1, inp.dust1, zrhodd),
        (zwetddd2, inp.dust2, zrhodd),
        (zwetddd3, inp.dust3, zrhodd),
    ];

    let mut sum_npart = 0.0_f64;
    let mut sum_nk = 0.0_f64;
    for (diam, mass, rho_p) in pairs {
        let (znpart, nk) = hno3_uptake_coeff(
            diam,
            mass,
            rho_p,
            zmfp,
            zdghno3,
            c.gamma_hno3,
            c.fuchs_sutugin_alpha,
        );
        sum_npart += znpart;
        sum_nk += nk;
    }

    let mut ztau = if sum_npart > c.npart_min {
        1.0 / (inp.rho * sum_nk)
    } else {
        c.tau_max
    };
    if ztau > c.tau_max {
        ztau = c.tau_max;
    }
    let ztfac = 1.0 - (-dt / ztau).exp();

    let no3_2_tot = eq.no3_na + eq.no3_ca + eq.no3_other;
    let mut ptno3_2 = (no3_2_tot * c.mw_no3 / inp.rho - inp.no3_2) / dt;
    let mut pthno3 = (eq.hno3_gas * c.mw_hno3 / inp.rho - inp.hno3) / dt;
    let mut ptnh3 = (eq.nh3_gas * c.mw_nh3 / inp.rho - inp.nh3) / dt;
    let mut ptno3_1 = -1.0 * pthno3 * c.mw_no3 / c.mw_hno3 - ptno3_2;
    let mut ptnh4 = -1.0 * ptnh3 * c.mw_nh4 / c.mw_nh3;

    if ptno3_1 > 0.0 && ptno3_2 > 0.0 {
        ptno3_2 = ztfac * (no3_2_tot * c.mw_no3 / inp.rho - inp.no3_2) / dt;
        pthno3 = ztfac * (eq.hno3_gas * c.mw_hno3 / inp.rho - inp.hno3) / dt;
        ptnh3 = ztfac * (eq.nh3_gas * c.mw_nh3 / inp.rho - inp.nh3) / dt;
        ptno3_1 = -1.0 * pthno3 * c.mw_no3 / c.mw_hno3 - ptno3_2;
        ptnh4 = -1.0 * ptnh3 * c.mw_nh4 / c.mw_nh3;
    }

    IfsLevelOutput {
        ptno3_1,
        ptno3_2,
        ptnh4,
        ptnh3,
        pthno3,
        paerph: eq.aer_ph,
        pcloudph: eq.cloud_ph,
        prainph: eq.rain_ph,
        paerwat: eq.aer_water,
        domain: eq.domain,
    }
}

/// Evaluate single-timestep OpenIFS CY50R1 `AER_EQSAM4CLIM_IFS` across `(nlev, ncol)` columns.
#[allow(clippy::too_many_arguments)]
pub fn diagnose_eqsam4clim_ifs_batch_with_constants<T: FullposFloat>(
    pressure: &[T],
    temperature: &[T],
    rho: &[T],
    dz: &[T],
    dp: &[T],
    rh: &[T],
    so4: &[T],
    no3_1: &[T],
    no3_2: &[T],
    nh4: &[T],
    nh3: &[T],
    hno3: &[T],
    dust1: Option<&[T]>,
    dust2: Option<&[T]>,
    dust3: Option<&[T]>,
    om1: Option<&[T]>,
    om2: Option<&[T]>,
    bc1: Option<&[T]>,
    bc2: Option<&[T]>,
    soa1: Option<&[T]>,
    soa2: Option<&[T]>,
    ss1: Option<&[T]>,
    ss2: Option<&[T]>,
    ss3: Option<&[T]>,
    ql: Option<&[T]>,
    cloud_frac: Option<&[T]>,
    precip_cov: Option<&[T]>,
    flxr: Option<&[T]>,
    flxs: Option<&[T]>,
    flxrc: Option<&[T]>,
    flxsc: Option<&[T]>,
    aer_ph_in: Option<&[T]>,
    cloud_ph_in: Option<&[T]>,
    rain_ph_in: Option<&[T]>,
    k_trop: Option<&[u32]>,
    frac_ca1: Option<&[T]>,
    frac_ca2: Option<&[T]>,
    dt: f64,
    trop_offset: usize,
    nlev: usize,
    ncol: usize,
    constants: Option<&ThermodynamicConstants>,
    eqsam_constants: Option<&Eqsam4ClimConstants>,
) -> Result<Eqsam4ClimIfsBatch<T>> {
    verify_nlev_min("diagnose_eqsam4clim_ifs", nlev, 1)?;
    if !dt.is_finite() || dt <= 0.0 {
        return Err(FullposError::InvalidArgument(format!(
            "dt must be finite and positive, got {dt}"
        )));
    }
    let full_n = nlev * ncol;
    let half_n = (nlev + 1) * ncol;
    verify_all_lens(
        &[
            ("pressure", pressure),
            ("temperature", temperature),
            ("rho", rho),
            ("dz", dz),
            ("dp", dp),
            ("rh", rh),
            ("so4", so4),
            ("no3_1", no3_1),
            ("no3_2", no3_2),
            ("nh4", nh4),
            ("nh3", nh3),
            ("hno3", hno3),
        ],
        full_n,
    )?;
    for (name, opt) in [
        ("dust1", dust1),
        ("dust2", dust2),
        ("dust3", dust3),
        ("om1", om1),
        ("om2", om2),
        ("bc1", bc1),
        ("bc2", bc2),
        ("soa1", soa1),
        ("soa2", soa2),
        ("ss1", ss1),
        ("ss2", ss2),
        ("ss3", ss3),
        ("ql", ql),
        ("cloud_frac", cloud_frac),
        ("precip_cov", precip_cov),
        ("aer_ph_in", aer_ph_in),
        ("cloud_ph_in", cloud_ph_in),
        ("rain_ph_in", rain_ph_in),
    ] {
        if let Some(s) = opt {
            verify_len(name, s, full_n)?;
        }
    }
    for (name, opt) in [
        ("flxr", flxr),
        ("flxs", flxs),
        ("flxrc", flxrc),
        ("flxsc", flxsc),
    ] {
        if let Some(s) = opt {
            verify_len(name, s, half_n)?;
        }
    }
    if let Some(kt) = k_trop {
        verify_len("k_trop", kt, ncol)?;
        if let Some(&bad) = kt.iter().find(|&&v| v as usize > nlev) {
            return Err(FullposError::InvalidArgument(format!(
                "k_trop must be in 0..={nlev}, got {bad}"
            )));
        }
    }
    for (name, opt) in [("frac_ca1", frac_ca1), ("frac_ca2", frac_ca2)] {
        if let Some(s) = opt {
            verify_len(name, s, ncol)?;
        }
    }

    let env = resolve_eqsam_env(constants, eqsam_constants)?;

    let mut out = Eqsam4ClimIfsBatch {
        ptno3_1: vec![T::ZERO; full_n],
        ptno3_2: vec![T::ZERO; full_n],
        ptnh4: vec![T::ZERO; full_n],
        ptnh3: vec![T::ZERO; full_n],
        pthno3: vec![T::ZERO; full_n],
        pfno3_1: vec![T::ZERO; ncol],
        pfno3_2: vec![T::ZERO; ncol],
        pfnh4: vec![T::ZERO; ncol],
        paerph: vec![T::ZERO; full_n],
        pcloudph: vec![T::ZERO; full_n],
        prainph: vec![T::ZERO; full_n],
        paerwat: vec![T::ZERO; full_n],
        pad: vec![T::ZERO; ncol],
    };
    if ncol == 0 {
        return Ok(out);
    }

    struct IfsTile<'a, T> {
        ptno3_1: ColTileMut<'a, T>,
        ptno3_2: ColTileMut<'a, T>,
        ptnh4: ColTileMut<'a, T>,
        ptnh3: ColTileMut<'a, T>,
        pthno3: ColTileMut<'a, T>,
        pfno3_1: &'a mut [T],
        pfno3_2: &'a mut [T],
        pfnh4: &'a mut [T],
        paerph: ColTileMut<'a, T>,
        pcloudph: ColTileMut<'a, T>,
        prainph: ColTileMut<'a, T>,
        paerwat: ColTileMut<'a, T>,
        pad: &'a mut [T],
    }

    let (par, tile_cols) = adaptive_tile_plan(ncol, ncol.saturating_mul(nlev));
    let ntiles = ncol.div_ceil(tile_cols);
    let mut i_tno3_1 = split_col_tiles(&mut out.ptno3_1, nlev, ncol, tile_cols)?.into_iter();
    let mut i_tno3_2 = split_col_tiles(&mut out.ptno3_2, nlev, ncol, tile_cols)?.into_iter();
    let mut i_tnh4 = split_col_tiles(&mut out.ptnh4, nlev, ncol, tile_cols)?.into_iter();
    let mut i_tnh3 = split_col_tiles(&mut out.ptnh3, nlev, ncol, tile_cols)?.into_iter();
    let mut i_thno3 = split_col_tiles(&mut out.pthno3, nlev, ncol, tile_cols)?.into_iter();
    let mut i_fno3_1 = out.pfno3_1.chunks_mut(tile_cols);
    let mut i_fno3_2 = out.pfno3_2.chunks_mut(tile_cols);
    let mut i_fnh4 = out.pfnh4.chunks_mut(tile_cols);
    let mut i_aerph = split_col_tiles(&mut out.paerph, nlev, ncol, tile_cols)?.into_iter();
    let mut i_cloudph = split_col_tiles(&mut out.pcloudph, nlev, ncol, tile_cols)?.into_iter();
    let mut i_rainph = split_col_tiles(&mut out.prainph, nlev, ncol, tile_cols)?.into_iter();
    let mut i_aerwat = split_col_tiles(&mut out.paerwat, nlev, ncol, tile_cols)?.into_iter();
    let mut i_ad = out.pad.chunks_mut(tile_cols);

    let mut tiles = Vec::with_capacity(ntiles);
    for _ in 0..ntiles {
        let (
            Some(ptno3_1),
            Some(ptno3_2),
            Some(ptnh4),
            Some(ptnh3),
            Some(pthno3),
            Some(pfno3_1),
            Some(pfno3_2),
            Some(pfnh4),
            Some(paerph),
            Some(pcloudph),
            Some(prainph),
            Some(paerwat),
            Some(pad),
        ) = (
            i_tno3_1.next(),
            i_tno3_2.next(),
            i_tnh4.next(),
            i_tnh3.next(),
            i_thno3.next(),
            i_fno3_1.next(),
            i_fno3_2.next(),
            i_fnh4.next(),
            i_aerph.next(),
            i_cloudph.next(),
            i_rainph.next(),
            i_aerwat.next(),
            i_ad.next(),
        )
        else {
            break;
        };
        tiles.push(IfsTile {
            ptno3_1,
            ptno3_2,
            ptnh4,
            ptnh3,
            pthno3,
            pfno3_1,
            pfno3_2,
            pfnh4,
            paerph,
            pcloudph,
            prainph,
            paerwat,
            pad,
        });
    }

    let run_tile = |mut tile: IfsTile<'_, T>| -> Result<()> {
        let start = tile.ptno3_1.col_start();
        let tile_w = tile.ptno3_1.width();
        validate_top_down_tile(
            "diagnose_eqsam4clim_ifs",
            ncol,
            start,
            tile_w,
            &[TopDownOrderField {
                name: "pressure",
                slice: pressure,
                nlev,
                order: VerticalOrder::Pressure,
            }],
        )?;
        let mut start_ks = [0_usize; STREAM_TILE_COLS];
        let mut f_ca1s = [0.0_f64; STREAM_TILE_COLS];
        let mut f_ca2s = [0.0_f64; STREAM_TILE_COLS];
        let mut sum_no3_1 = [0.0_f64; STREAM_TILE_COLS];
        let mut sum_no3_2 = [0.0_f64; STREAM_TILE_COLS];
        let mut sum_nh4 = [0.0_f64; STREAM_TILE_COLS];
        let mut pad_val = [0.0_f64; STREAM_TILE_COLS];

        for lj in 0..tile_w {
            let j = start + lj;
            let kt = k_trop.map_or(0, |s| s[j] as usize);
            start_ks[lj] = kt.saturating_add(trop_offset).min(nlev);
            f_ca1s[lj] = opt_at(frac_ca1, j, 0.0);
            f_ca2s[lj] = opt_at(frac_ca2, j, 0.0);
        }

        for k in 0..nlev {
            let row = k * ncol;
            let r_tno3_1 = tile.ptno3_1.level_mut(k);
            let r_tno3_2 = tile.ptno3_2.level_mut(k);
            let r_tnh4 = tile.ptnh4.level_mut(k);
            let r_tnh3 = tile.ptnh3.level_mut(k);
            let r_thno3 = tile.pthno3.level_mut(k);
            let r_aerph = tile.paerph.level_mut(k);
            let r_cloudph = tile.pcloudph.level_mut(k);
            let r_rainph = tile.prainph.level_mut(k);
            let r_aerwat = tile.paerwat.level_mut(k);
            for lj in 0..tile_w {
                let j = start + lj;
                let idx = row + j;
                if k < start_ks[lj] {
                    r_aerph[lj] = T::from_f64(opt_at(aer_ph_in, idx, 0.0));
                    r_cloudph[lj] = T::from_f64(opt_at(cloud_ph_in, idx, 0.0));
                    r_rainph[lj] = T::from_f64(opt_at(rain_ph_in, idx, 0.0));
                    continue;
                }

                let dp_val = dp[idx].to_f64();
                let flx_tot = opt_at(flxr, idx, 0.0)
                    + opt_at(flxs, idx, 0.0)
                    + opt_at(flxrc, idx, 0.0)
                    + opt_at(flxsc, idx, 0.0);
                let res = eval_ifs_level(
                    IfsLevelInput {
                        p: pressure[idx].to_f64(),
                        t: temperature[idx].to_f64(),
                        rho: rho[idx].to_f64(),
                        dz: dz[idx].to_f64(),
                        dp: dp_val,
                        rh: rh[idx].to_f64(),
                        so4: so4[idx].to_f64(),
                        no3_1: no3_1[idx].to_f64(),
                        no3_2: no3_2[idx].to_f64(),
                        nh4: nh4[idx].to_f64(),
                        nh3: nh3[idx].to_f64(),
                        hno3: hno3[idx].to_f64(),
                        dust1: opt_at(dust1, idx, 0.0),
                        dust2: opt_at(dust2, idx, 0.0),
                        dust3: opt_at(dust3, idx, 0.0),
                        om1: opt_at(om1, idx, 0.0),
                        om2: opt_at(om2, idx, 0.0),
                        bc1: opt_at(bc1, idx, 0.0),
                        bc2: opt_at(bc2, idx, 0.0),
                        soa1: opt_at(soa1, idx, 0.0),
                        soa2: opt_at(soa2, idx, 0.0),
                        ss1: opt_at(ss1, idx, 0.0),
                        ss2: opt_at(ss2, idx, 0.0),
                        ss3: opt_at(ss3, idx, 0.0),
                        ql: opt_at(ql, idx, 0.0),
                        cloud_frac: opt_at(cloud_frac, idx, 0.0),
                        precip_cov: opt_at(precip_cov, idx, 0.0),
                        flx_tot,
                        aer_ph_in: opt_at(aer_ph_in, idx, 0.0),
                        cloud_ph_in: opt_at(cloud_ph_in, idx, 0.0),
                        rain_ph_in: opt_at(rain_ph_in, idx, 0.0),
                    },
                    f_ca1s[lj],
                    f_ca2s[lj],
                    dt,
                    &env,
                );
                if k == nlev - 1 {
                    pad_val[lj] = res.domain;
                }
                sum_no3_1[lj] += res.ptno3_1 * dp_val / env.g;
                sum_no3_2[lj] += res.ptno3_2 * dp_val / env.g;
                sum_nh4[lj] += res.ptnh4 * dp_val / env.g;
                r_tno3_1[lj] = T::from_f64(res.ptno3_1);
                r_tno3_2[lj] = T::from_f64(res.ptno3_2);
                r_tnh4[lj] = T::from_f64(res.ptnh4);
                r_tnh3[lj] = T::from_f64(res.ptnh3);
                r_thno3[lj] = T::from_f64(res.pthno3);
                r_aerph[lj] = T::from_f64(res.paerph);
                r_cloudph[lj] = T::from_f64(res.pcloudph);
                r_rainph[lj] = T::from_f64(res.prainph);
                r_aerwat[lj] = T::from_f64(res.paerwat);
            }
        }

        for lj in 0..tile_w {
            if !f_ca1s[lj].is_finite() || !f_ca2s[lj].is_finite() {
                sum_no3_1[lj] = f64::NAN;
                sum_no3_2[lj] = f64::NAN;
                sum_nh4[lj] = f64::NAN;
                pad_val[lj] = f64::NAN;
            }
            tile.pfno3_1[lj] = T::from_f64(sum_no3_1[lj]);
            tile.pfno3_2[lj] = T::from_f64(sum_no3_2[lj]);
            tile.pfnh4[lj] = T::from_f64(sum_nh4[lj]);
            tile.pad[lj] = T::from_f64(pad_val[lj]);
        }
        Ok(())
    };
    fullpos_core::streaming::try_par_for_each_vec(tiles, par, run_tile)?;

    Ok(out)
}
