//! Pure-Rust ECMWF OpenIFS CY50R1 land-surface & surface-energy-balance routines.
//!
//! Implements all 7 stateless single-timestep CY50R1 routines (`ifs-source/surf/module/`):
//! 1. `vsflx_mod.F90` (`VSFLX`): [`diagnose_surface_kinematic_fluxes_point`], [`diagnose_surface_kinematic_fluxes_batch`]
//! 2. `vlamsk_mod.F90` (`VLAMSK`): [`diagnose_skin_conductivity_batch`]
//! 3. `surfseb_ctl_mod.F90` (`SURFSEB_CTL`): [`diagnose_surface_energy_balance_batch`]
//! 4. `vsurf_mod.F90` (`VSURF`, `LEAGS = .FALSE.` Jarvis-Stewart mode): [`diagnose_surface_canopy_resistance_batch`]
//! 5. `vevap_mod.F90` (`VEVAP`): [`diagnose_surface_evap_partition_batch`]
//! 6. `canalb_mod.F90` (`CANALB`): [`diagnose_urban_canyon_albedo_point`], [`diagnose_urban_canyon_albedo_batch`]
//! 7. `sppgust_mod.F90` (`SPPGUST`): [`diagnose_surface_gust_point`], [`diagnose_surface_gust_batch`]

pub mod canopy;
pub mod fluxes;
#[cfg(test)]
mod tests;

use core::f64::consts::PI;

use fullpos_core::constants::{RCPD, RD, RETV, RG, RLSTT, RLVTT, RSIGMA, RTT};
use fullpos_core::thermo_constants::{
    resolve_custom_thermo, use_default_thermo, ThermodynamicConstants,
};
use fullpos_core::{FullposError, Result};

use crate::moist_thermo::{
    resolve_moist_with_thermo, MoistConstSource, MoistThermoConstants, R2ES, R3IES, R3LES, R4IES,
    R4LES, R5IES, R5LES,
};

pub use canopy::{
    diagnose_surface_canopy_resistance_batch,
    diagnose_surface_canopy_resistance_batch_with_constants, diagnose_surface_evap_partition_batch,
    diagnose_surface_evap_partition_batch_with_constants, diagnose_urban_canyon_albedo_batch,
    diagnose_urban_canyon_albedo_batch_with_constants, diagnose_urban_canyon_albedo_point,
    diagnose_urban_canyon_albedo_point_with_constants, SurfaceCanopyResistanceBatch,
    SurfaceEvapPartitionBatch,
};
pub use fluxes::{
    diagnose_skin_conductivity_batch, diagnose_skin_conductivity_batch_with_constants,
    diagnose_surface_energy_balance_batch, diagnose_surface_energy_balance_batch_with_constants,
    diagnose_surface_gust_batch, diagnose_surface_gust_batch_with_constants,
    diagnose_surface_gust_point, diagnose_surface_gust_point_with_constants,
    diagnose_surface_kinematic_fluxes_batch,
    diagnose_surface_kinematic_fluxes_batch_with_constants,
    diagnose_surface_kinematic_fluxes_point,
    diagnose_surface_kinematic_fluxes_point_with_constants, SurfaceEnergyBalanceBatch,
    SurfaceKinematicFluxes, SurfaceKinematicFluxesBatch,
};

/// Standard number of OpenIFS CY50R1 surface tiles (`KTILES = 10`).
pub const NTILES: usize = 10;
/// Standard number of OpenIFS CY50R1 soil layers (`KLEVS = 4`).
pub const DEFAULT_KLEVS: usize = 4;
/// Number of BATS vegetation types (`0..=20`, where index `0` aliases desert `8`).
pub const NVTYPES_WITH_ZERO: usize = 21;
/// Number of Van Genuchten soil texture classes (`0..=7`, where `0` is water).
pub const NSOILTYPES_WITH_ZERO: usize = 8;

// ---------------------------------------------------------------------------
// OpenIFS CY50R1 defaults (`YOS_CST`, `YOS_THF`, `YOS_EXC`, `YOS_VEG`, `YOS_SOIL`, `YOS_URB`, `YOS_FLAKE`)
// ---------------------------------------------------------------------------

/// `YOS_THF::RVTMP2` default in `SUSTHF` (`0.0`, neglects `cp,moist` in surf library).
pub const DEFAULT_RVTMP2: f64 = 0.0;
/// `YOS_CST::RSIGMA` Stefan-Boltzmann constant `[W m-2 K-4]` (`suscst_mod.F90`).
pub const DEFAULT_RSIGMA: f64 = RSIGMA;
/// `YOS_CST::RLSTT` latent heat of sublimation `[J kg-1]`.
pub const DEFAULT_RLSTT: f64 = RLSTT;
/// `YOS_EXC::RKAP` von Karman constant (`0.4`).
pub const DEFAULT_KAPPA: f64 = 0.4;
/// `YOS_EXC::RPARZI` boundary-layer depth for gustiness `[m]` (`1000.0`).
pub const DEFAULT_PBL_HEIGHT_M: f64 = 1000.0;
/// `YOS_EXC::RUGN` neutral wind gustiness coefficient (`7.20`, CY48R1+/CY50R1).
pub const DEFAULT_RUGN: f64 = 7.20;
/// `YOS_EXC::RUGNA` unstable wind gustiness numerator (`0.5`).
pub const DEFAULT_RUGNA: f64 = 0.5;
/// `YOS_EXC::RUGNB` unstable wind gustiness denominator (`12.0`).
pub const DEFAULT_RUGNB: f64 = 12.0;
/// `YOS_EXC::RSALIN` ocean salinity saturation factor (`0.98`).
pub const DEFAULT_RSALIN: f64 = 0.98;
/// `YOS_FLAKE::RH_ICE_MIN_FLK` minimum lake ice thickness `[m]` (`1e-9`).
pub const DEFAULT_RH_ICE_MIN_FLK: f64 = 1.0e-9;
/// `YOS_VEG::RVTRSR(1)` SW transmission fraction through low vegetation (`0.05`).
pub const DEFAULT_RVTRSR_LOW: f64 = 0.05;
/// `YOS_VEG::RVTRSR(3)` SW transmission fraction through high vegetation (`0.03`).
pub const DEFAULT_RVTRSR_HIGH: f64 = 0.03;
/// `YOS_VEG::RLHAERO` unstable aerodynamic conductivity high-canopy to snow (`15.0`).
pub const DEFAULT_RLHAERO: f64 = 15.0;
/// `YOS_VEG::RLHAEROS` stable aerodynamic conductivity high-canopy to snow (`10.0`).
pub const DEFAULT_RLHAEROS: f64 = 10.0;
/// `VEVAP` surface air `rho * cp` estimate `[J m-3 K-1]` (`1200.0`).
pub const DEFAULT_RHO_CP_SNOW_CANOPY: f64 = 1200.0;
/// `YOS_VEG::RCEPSW` minimum soil moisture stress factor `F2` (`1e-3`).
pub const DEFAULT_RCEPSW: f64 = 1.0e-3;
/// `YOS_VEG::RVLAMSK_DESERT` unstable bare-soil skin conductivity `[W m-2 K-1]` (`15.0`).
pub const DEFAULT_RVLAMSK_DESERT: f64 = 15.0;
/// `YOS_VEG::RVLAMSKS_DESERT` stable bare-soil skin conductivity `[W m-2 K-1]` (`15.0`).
pub const DEFAULT_RVLAMSKS_DESERT: f64 = 15.0;
/// `YOS_VEG::RVLAMSK_SNOW` unstable sea-ice/snow skin conductivity `[W m-2 K-1]` (`58.0`).
pub const DEFAULT_RVLAMSK_SNOW: f64 = 58.0;
/// `YOS_VEG::RVLAMSKS_SNOW` stable sea-ice/snow skin conductivity `[W m-2 K-1]` (`58.0`).
pub const DEFAULT_RVLAMSKS_SNOW: f64 = 58.0;
/// `VSURF` minimum moisture deficit stress factor `F3` (`1e-5`).
pub const DEFAULT_ZEPSF3: f64 = 1.0e-5;
/// `VSURF` fallback canopy resistance when scaled LAI == 0 `[s m-1]` (`1e6`).
pub const DEFAULT_VSURF_RVA: f64 = 1.0e6;
/// `YOS_SOIL::RSNLARGE` open water/lake skin conductivity `[W m-2 K-1]` (`1e10`).
pub const DEFAULT_RSNLARGE: f64 = 1.0e10;
/// `YOS_SOIL::RSNLARGESN` melting snow skin conductivity `[W m-2 K-1]` (`50.0`).
pub const DEFAULT_RSNLARGESN: f64 = 50.0;
/// `YOS_SOIL::RSNLARGEWT` wet skin conductivity `[W m-2 K-1]` (`20.0`).
pub const DEFAULT_RSNLARGEWT: f64 = 20.0;
/// `YOS_SOIL::RSNSNOW` snow tile skin conductivity `[W m-2 K-1]` (`7.0`).
pub const DEFAULT_RSNSNOW: f64 = 7.0;
/// `YOS_SOIL::RSNSNOWHVEG` snow under high veg skin conductivity `[W m-2 K-1]` (`20.0`).
pub const DEFAULT_RSNSNOWHVEG: f64 = 20.0;
/// `YOS_SOIL::RSNRTTEMP` melting snow threshold temperature `[K]` (`272.96`).
pub const DEFAULT_RSNRTTEMP: f64 = 272.96;
/// `VLAMSK::ZSNOW_GLACIER` glacier snow skin conductivity `[W m-2 K-1]` (`8.0`).
pub const DEFAULT_ZSNOW_GLACIER: f64 = 8.0;
/// `VLAMSK::ZSNOW_SICE` snow over sea-ice skin conductivity `[W m-2 K-1]` (`10.0`).
pub const DEFAULT_ZSNOW_SICE: f64 = 10.0;
/// `VLAMSK` glacier snow mass threshold `[kg m-2]` (`9000.0`).
pub const DEFAULT_RSN_GLACIER_THRESH: f64 = 9000.0;
/// `YOS_SOIL::RQSNCR` inverse critical snow depth `[m-1]` (`0.1`).
pub const DEFAULT_RQSNCR: f64 = 0.1;
/// `YOS_SOIL::RHOCI` volumetric ice heat capacity `[J m-3 K-1]` (`2.05e6`).
pub const DEFAULT_RHOCI: f64 = 2.05e6;
/// `YOS_SOIL::RHOICE` density of ice `[kg m-3]` (`920.0`).
pub const DEFAULT_RHOICE: f64 = 920.0;
/// `YOS_SOIL::RSMINZ` minimum snow depth for `LESKTI5` `[m]` (`0.01`).
pub const DEFAULT_RSMINZ: f64 = 0.01;
/// `YOS_SOIL::FSNTCONDA` snow thermal conductivity constant term (`0.024`).
pub const DEFAULT_FSNTCONDA: f64 = 0.024;
/// `YOS_SOIL::FSNTCONDB` snow thermal conductivity linear term (`-1.23e-4`).
pub const DEFAULT_FSNTCONDB: f64 = -1.23e-4;
/// `YOS_SOIL::FSNTCONDC` snow thermal conductivity quadratic term (`2.5e-6`).
pub const DEFAULT_FSNTCONDC: f64 = 2.5e-6;
/// `YOS_SOIL::RLAMBDAMIN` minimum soil thermal conductivity `[W m-1 K-1]` (`0.19`).
pub const DEFAULT_RLAMBDAMIN: f64 = 0.19;
/// `YOS_SOIL::RLAMBDAMAX` maximum soil thermal conductivity `[W m-1 K-1]` (`2.0`).
pub const DEFAULT_RLAMBDAMAX: f64 = 2.0;
/// `YOS_SOIL::RLAMBDAICE` ice thermal conductivity `[W m-1 K-1]` (`2.2`).
pub const DEFAULT_RLAMBDAICE: f64 = 2.2;
/// `YOS_SOIL::RLAMBDAWAT` liquid water thermal conductivity `[W m-1 K-1]` (`0.57`).
pub const DEFAULT_RLAMBDAWAT: f64 = 0.57;
/// `YOS_SOIL::RKERST1` Kersten number minimum relative soil moisture (`0.1`).
pub const DEFAULT_RKERST1: f64 = 0.1;
/// `YOS_SOIL::RKERST2` Kersten number log10 slope (`1.0`).
pub const DEFAULT_RKERST2: f64 = 1.0;
/// `YOS_SOIL::RKERST3` Kersten number offset (`1.0`).
pub const DEFAULT_RKERST3: f64 = 1.0;
/// `YOS_SOIL::RDAW(1)` top soil layer thickness `[m]` (`0.07`).
pub const DEFAULT_RDAW1: f64 = 0.07;
/// `YOS_SOIL::RTF1` upper temperature for soil water freezing `[K]` (`274.16`).
pub const DEFAULT_RTF1: f64 = 274.16;
/// `YOS_SOIL::RTF2` lower temperature for soil water freezing `[K]` (`272.16`).
pub const DEFAULT_RTF2: f64 = 272.16;
/// `YOS_SOIL::RCLU` unstressed grassland canopy resistance `[s m-1]` (`50.0`).
pub const DEFAULT_RCLU: f64 = 50.0;
/// `YOS_SOIL::RRSF1A` Betts radiation stress coefficient `a` (`0.81`).
pub const DEFAULT_RRSF1A: f64 = 0.81;
/// `YOS_SOIL::RRSF1B` Betts radiation stress scale `1/b` `[W m-2]` (`250.0`).
pub const DEFAULT_RRSF1B: f64 = 250.0;
/// `YOS_SOIL::RRSF1C` Betts radiation stress coefficient `c` (`0.05`).
pub const DEFAULT_RRSF1C: f64 = 0.05;
/// `YOS_SOIL::RWCAP` medium-soil field capacity (`0.32275` from `CPTAVE`).
pub const DEFAULT_RWCAP: f64 = 0.322_749_999_999_999_98;
/// `YOS_SOIL::RWPWP` medium-soil wilting point (`0.1715` from `CPTAVE`).
pub const DEFAULT_RWPWP: f64 = 0.171_499_999_999_999_99;
/// `YOS_SOIL::RWSAT` medium-soil saturation (`0.47225` from `CPTAVE`).
pub const DEFAULT_RWSAT: f64 = 0.472_249_999_999_999_95;
/// `YOS_SOIL::RLAMBDADRY` medium-soil dry conductivity (`SUSSOIL`).
pub const DEFAULT_RLAMBDADRY: f64 = 0.190_334_393_291_287_87;
/// `YOS_SOIL::RLAMSAT1` medium-soil saturated conductivity factor (`SUSSOIL`).
pub const DEFAULT_RLAMSAT1: f64 = 1.916_281_647_020_252_6;
/// `SUSDP_DFLT::RVRSMINB2D` bare-soil minimum resistance `[s m-1]` (`50.0`).
pub const DEFAULT_RVRSMINB: f64 = 50.0;
/// `VSURF` non-`LEVGEN` bare-soil wilting floor (`0.05`).
pub const DEFAULT_BARE_SOIL_WILT_FLOOR: f64 = 0.05;
/// `YOS_URB::RURBTC` urban thermal conductivity `[W m-2 K-1]` (`SUSURB`, `35.0`).
pub const DEFAULT_RURBTC: f64 = 35.0;
/// `YOS_URB::RURBRES` urban bulk resistance `[s m-1]` (`SUSURB`, `143.74253566568785`).
pub const DEFAULT_RURBRES: f64 = 143.742_535_665_687_85;
/// `YOS_URB::RWALALB` urban wall albedo (`0.6`).
pub const DEFAULT_URBAN_WALL_ALBEDO: f64 = 0.6;
/// `YOS_URB::RROAALB` urban road albedo (`0.05`).
pub const DEFAULT_URBAN_ROAD_ALBEDO: f64 = 0.05;
/// `YOS_URB::RHWR` urban canyon height-to-road-width ratio (`1.0`).
pub const DEFAULT_URBAN_CANYON_HWR: f64 = 1.0;
/// `CANALB` fraction of SW scattered by sky (`x_f = 0.3`).
pub const DEFAULT_URBAN_SKY_SCATTER_FRAC: f64 = 0.3;
/// `CANALB` tangent solar zenith angle lower floor (`1e-4`).
pub const DEFAULT_URBAN_TAN_THETA_FLOOR: f64 = 1.0e-4;

// ---------------------------------------------------------------------------
// OpenIFS CY50R1 lookup tables (`SUSVEG`, `SUSSOIL`, `SRFROOTFR`, `SUSDP_DFLT`, `SUSDP_DERIV`)
// ---------------------------------------------------------------------------

/// Standard 4-layer soil thicknesses `[m]` (`SUSSOIL::RDAW`).
pub const DEFAULT_SOIL_DEPTHS_4: [f64; 4] = [0.07, 0.21, 0.72, 1.89];

/// `YOS_VEG::RVCOV(0..=20)` ESA-CCI v3/v4 vegetation cover fraction (`susveg_mod.F90`).
pub const RVCOV_TABLE: [f64; NVTYPES_WITH_ZERO] = [
    0.0,  // 0 -> 8 (Desert)
    0.9,  // 1: Crops, Mixed Farming
    0.85, // 2: Short Grass
    0.9,  // 3: Evergreen Needleleaf Trees
    0.9,  // 4: Deciduous Needleleaf Trees
    0.9,  // 5: Deciduous Broadleaf Trees
    0.99, // 6: Evergreen Broadleaf Trees
    0.7,  // 7: Tall Grass / mixed crops
    0.0,  // 8: Desert
    0.5,  // 9: Tundra
    0.9,  // 10: Irrigated Crops
    0.1,  // 11: Semidesert / sparse vegetation
    0.0,  // 12: Ice Caps and Glaciers
    0.6,  // 13: Bogs and Marshes
    0.0,  // 14: Inland Water
    0.0,  // 15: Ocean
    0.5,  // 16: Evergreen Shrubs
    0.4,  // 17: Deciduous Shrubs
    0.9,  // 18: Mixed Forest / Woodland / Broad Savanna
    0.9,  // 19: Interrupted Forest
    0.6,  // 20: Water and Land Mixtures
];

/// `YOS_VEG::RVLAMSK(0..=20)` unstable skin conductivity `[W m-2 K-1]` (`susveg_mod.F90`).
pub const RVLAMSK_TABLE: [f64; NVTYPES_WITH_ZERO] = [
    15.0,   // 0 -> 8
    10.0,   // 1
    10.0,   // 2
    10.0,   // 3
    10.0,   // 4
    10.0,   // 5
    10.0,   // 6
    10.0,   // 7
    15.0,   // 8
    10.0,   // 9
    10.0,   // 10
    10.0,   // 11
    58.0,   // 12
    10.0,   // 13
    1.0e10, // 14
    1.0e10, // 15
    10.0,   // 16
    10.0,   // 17
    10.0,   // 18
    10.0,   // 19
    1.0e10, // 20
];

/// `YOS_VEG::RVLAMSKS(0..=20)` stable skin conductivity `[W m-2 K-1]` (`susveg_mod.F90`).
pub const RVLAMSKS_TABLE: [f64; NVTYPES_WITH_ZERO] = RVLAMSK_TABLE;

/// `YOS_VEG::RVRSMIN(0..=20)` minimum stomatal resistance `[s m-1]` (`susveg_mod.F90`).
pub const RVRSMIN_TABLE: [f64; NVTYPES_WITH_ZERO] = [
    250.0, // 0 -> 8
    125.0, // 1
    80.0,  // 2
    395.0, // 3
    320.0, // 4
    215.0, // 5
    320.0, // 6
    100.0, // 7
    250.0, // 8
    45.0,  // 9
    110.0, // 10
    45.0,  // 11
    0.0,   // 12
    130.0, // 13
    0.0,   // 14
    0.0,   // 15
    230.0, // 16
    110.0, // 17
    180.0, // 18
    175.0, // 19
    150.0, // 20
];

/// Unscaled `YOS_VEG::RVHSTR(0..=20)` before `SUSDP_DERIV_CTL` `1013.25 * (RETV + 1)` factor.
pub const RVHSTR_RAW_TABLE: [f64; NVTYPES_WITH_ZERO] = [
    0.0,  // 0 -> 8
    0.0,  // 1
    0.0,  // 2
    0.03, // 3
    0.03, // 4
    0.03, // 5
    0.03, // 6
    0.0,  // 7
    0.0,  // 8
    0.0,  // 9
    0.0,  // 10
    0.0,  // 11
    0.0,  // 12
    0.0,  // 13
    0.0,  // 14
    0.0,  // 15
    0.0,  // 16
    0.0,  // 17
    0.03, // 18
    0.03, // 19
    0.0,  // 20
];

/// `SRFROOTFR` Zeng et al. (1998) `a` coefficients for vegetation types `1..=20`.
const ROOT_AA_1_20: [f64; 20] = [
    5.558, 10.739, 6.706, 7.066, 5.990, 7.344, 8.235, 4.372, 8.992, 5.558, 4.372, 0.0, 7.344, 0.0,
    0.0, 6.326, 6.326, 4.453, 4.453, 0.0,
];
/// `SRFROOTFR` Zeng et al. (1998) `b` coefficients for vegetation types `1..=20`.
const ROOT_BB_1_20: [f64; 20] = [
    2.614, 2.608, 2.175, 1.953, 1.955, 1.303, 1.627, 0.978, 8.992, 2.614, 0.978, 0.0, 1.303, 0.0,
    0.0, 1.567, 1.567, 1.631, 1.631, 0.0,
];

/// Van Genuchten soil class `RWCAPM3D(0..=7)` (`SUSDP_DERIV_CTL`).
pub const SOIL_RWCAP_TABLE: [f64; NSOILTYPES_WITH_ZERO] = [
    0.0,
    0.242_341_733_939_823_92,
    0.345_938_814_797_764_8,
    0.382_372_263_146_092_5,
    0.447_681_500_536_980_75,
    0.540_518_348_003_709_3,
    0.661_579_689_383_594_5,
    0.345_938_814_797_764_8,
];

/// Van Genuchten soil class `RWPWPM3D(0..=7)` (`SUSDP_DERIV_CTL`).
pub const SOIL_RWPWP_TABLE: [f64; NSOILTYPES_WITH_ZERO] = [
    0.0,
    0.059_104_065_147_948_09,
    0.150_804_387_735_863_5,
    0.132_703_231_393_964_6,
    0.278_707_750_480_328_75,
    0.334_761_989_324_651_8,
    0.266_843_877_308_700_7,
    0.150_804_387_735_863_5,
];

/// Van Genuchten soil class `RWRESTM3D(0..=7)` (`SUSSOIL` / `SUSDP_DFLT`).
pub const SOIL_RWREST_TABLE: [f64; NSOILTYPES_WITH_ZERO] =
    [0.0, 0.025, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01];

/// Van Genuchten soil class `RWSATM3D(0..=7)` (`SUSSOIL` / `SUSDP_DFLT`).
pub const SOIL_RWSAT_TABLE: [f64; NSOILTYPES_WITH_ZERO] =
    [0.0, 0.403, 0.439, 0.430, 0.520, 0.614, 0.766, 0.439];

/// Soil class `RLAMBDADRYM3D(0..=7)` (`SUSDP_DERIV_CTL` with `RLAMBDRYMC = 0.947_JPRM`).
pub const SOIL_RLAMBDADRY_TABLE: [f64; NSOILTYPES_WITH_ZERO] = [
    2.999_302_699_112_935_7,
    0.240_561_674_572_591_45,
    0.212_696_708_252_303_3,
    0.219_275_909_477_158_53,
    0.162_736_442_227_959_55,
    0.119_902_285_413_428_84,
    0.071_367_960_782_351_29,
    0.212_696_708_252_303_3,
];

/// Soil class `RLAMSAT1M3D(0..=7)` (`SUSDP_DERIV_CTL`).
pub const SOIL_RLAMSAT1_TABLE: [f64; NSOILTYPES_WITH_ZERO] = [
    3.429_369_550_894_532_5,
    2.087_002_309_294_305_8,
    1.996_435_185_181_606_9,
    2.018_701_677_240_123_2,
    1.806_769_946_560_294_2,
    1.609_135_866_129_471_5,
    1.334_259_007_151_825_7,
    1.996_435_185_181_606_9,
];

// ---------------------------------------------------------------------------
// Validated LandSurfaceConstants bundle
// ---------------------------------------------------------------------------

/// Validated runtime empirical & physical constants for OpenIFS CY50R1 land-surface routines
/// (`VSFLX`, `VLAMSK`, `SURFSEB_CTL`, `VSURF`, `VEVAP`, `CANALB`, `SPPGUST`).
///
/// Defaults match OpenIFS CY50R1 (`YOS_CST`, `YOS_THF`, `YOS_EXC`, `YOS_VEG`, `YOS_SOIL`,
/// `YOS_URB`, `YOS_FLAKE`) bit-for-bit.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LandSurfaceConstants {
    /// Moisture `cp` correction factor (`YOS_THF::RVTMP2`, `SUSTHF` default `0.0`).
    pub rvtmp2: f64,
    /// Stefan-Boltzmann constant `[W m-2 K-4]` (`YOS_CST::RSIGMA`).
    pub rsigma: f64,
    /// Latent heat of sublimation `[J kg-1]` (`YOS_CST::RLSTT`, default `2.8345e6`).
    pub rlstt: f64,
    /// Von Karman constant (`YOS_EXC::RKAP`, default `0.4`).
    pub kappa: f64,
    /// Boundary-layer depth `z_i` for gustiness `[m]` (`YOS_EXC::RPARZI`, default `1000.0`).
    pub pbl_height_m: f64,
    /// Neutral gustiness factor (`YOS_EXC::RUGN`, default `7.20`).
    pub rugn: f64,
    /// Unstable gustiness numerator (`YOS_EXC::RUGNA`, default `0.5`).
    pub rugna: f64,
    /// Unstable gustiness denominator (`YOS_EXC::RUGNB`, default `12.0`).
    pub rugnb: f64,
    /// Ocean salinity saturation factor (`YOS_EXC::RSALIN`, default `0.98`).
    pub rsalin: f64,
    /// Minimum lake ice thickness `[m]` (`YOS_FLAKE::RH_ICE_MIN_FLK`, default `1e-9`).
    pub rh_ice_min_flk: f64,
    /// SW transmission through low vegetation (`YOS_VEG::RVTRSR(1)`, default `0.05`).
    pub rvtrsr_low: f64,
    /// SW transmission through high vegetation (`YOS_VEG::RVTRSR(3)`, default `0.03`).
    pub rvtrsr_high: f64,
    /// Unstable aerodynamic conductivity high-canopy to snow (`YOS_VEG::RLHAERO`, default `15.0`).
    pub rlhaero: f64,
    /// Stable aerodynamic conductivity high-canopy to snow (`YOS_VEG::RLHAEROS`, default `10.0`).
    pub rlhaeros: f64,
    /// Surface `rho * cp` estimate `[J m-3 K-1]` (`VEVAP`, default `1200.0`).
    pub rho_cp_snow_canopy: f64,
    /// Minimum soil moisture stress factor `F2` (`YOS_VEG::RCEPSW`, default `1e-3`).
    pub rcepsw: f64,
    /// Unstable desert/bare-soil skin conductivity `[W m-2 K-1]` (`15.0`).
    pub rvlamsk_desert: f64,
    /// Stable desert/bare-soil skin conductivity `[W m-2 K-1]` (`15.0`).
    pub rvlamsks_desert: f64,
    /// Unstable sea-ice/snow skin conductivity `[W m-2 K-1]` (`58.0`).
    pub rvlamsk_snow: f64,
    /// Stable sea-ice/snow skin conductivity `[W m-2 K-1]` (`58.0`).
    pub rvlamsks_snow: f64,
    /// Minimum moisture deficit stress factor `F3` (`VSURF::ZEPSF3`, default `1e-5`).
    pub zepsf3: f64,
    /// Fallback canopy resistance when scaled LAI == 0 `[s m-1]` (`1e6`).
    pub vsurf_rva: f64,
    /// Open water / lake skin conductivity `[W m-2 K-1]` (`YOS_SOIL::RSNLARGE`, default `1e10`).
    pub rsnlarge: f64,
    /// Melting snow skin conductivity `[W m-2 K-1]` (`YOS_SOIL::RSNLARGESN`, default `50.0`).
    pub rsnlargesn: f64,
    /// Wet skin conductivity `[W m-2 K-1]` (`YOS_SOIL::RSNLARGEWT`, default `20.0`).
    pub rsnlargewt: f64,
    /// Snow tile skin conductivity `[W m-2 K-1]` (`YOS_SOIL::RSNSNOW`, default `7.0`).
    pub rsnsnow: f64,
    /// Snow under high-vegetation skin conductivity `[W m-2 K-1]` (`20.0`).
    pub rsnsnowhveg: f64,
    /// Melting snow conductivity threshold temperature `[K]` (`272.96`).
    pub rsnrttemp: f64,
    /// Glacier snow skin conductivity `[W m-2 K-1]` (`VLAMSK`, default `8.0`).
    pub zsnow_glacier: f64,
    /// Sea-ice snow skin conductivity `[W m-2 K-1]` (`VLAMSK`, default `10.0`).
    pub zsnow_sice: f64,
    /// Glacier snow mass threshold `[kg m-2]` (`VLAMSK`, default `9000.0`).
    pub rsn_glacier_thresh: f64,
    /// Inverse critical snow depth `[m-1]` (`YOS_SOIL::RQSNCR`, default `0.1`).
    pub rqsncr: f64,
    /// Volumetric ice heat capacity `[J m-3 K-1]` (`YOS_SOIL::RHOCI`, default `2.05e6`).
    pub rhoci: f64,
    /// Ice density `[kg m-3]` (`YOS_SOIL::RHOICE`, default `920.0`).
    pub rhoice: f64,
    /// Minimum snow thickness for `LESKTI5` `[m]` (`YOS_SOIL::RSMINZ`, default `0.01`).
    pub rsminz: f64,
    /// Snow thermal conductivity constant term (`YOS_SOIL::FSNTCONDA`, default `0.024`).
    pub fsntconda: f64,
    /// Snow thermal conductivity linear term (`YOS_SOIL::FSNTCONDB`, default `-1.23e-4`).
    pub fsntcondb: f64,
    /// Snow thermal conductivity quadratic term (`YOS_SOIL::FSNTCONDC`, default `2.5e-6`).
    pub fsntcondc: f64,
    /// Minimum soil thermal conductivity `[W m-1 K-1]` (`0.19`).
    pub rlambdamin: f64,
    /// Maximum soil thermal conductivity `[W m-1 K-1]` (`2.0`).
    pub rlambdamax: f64,
    /// Ice thermal conductivity `[W m-1 K-1]` (`2.2`).
    pub rlambdaice: f64,
    /// Liquid water thermal conductivity `[W m-1 K-1]` (`0.57`).
    pub rlambdawat: f64,
    /// Kersten number minimum relative soil moisture (`0.1`).
    pub rkerst1: f64,
    /// Kersten number log10 slope (`1.0`).
    pub rkerst2: f64,
    /// Kersten number offset (`1.0`).
    pub rkerst3: f64,
    /// Top soil layer thickness `[m]` (`YOS_SOIL::RDAW(1)`, default `0.07`).
    pub rdaw1: f64,
    /// Upper temperature for soil water freezing `[K]` (`274.16`).
    pub rtf1: f64,
    /// Lower temperature for soil water freezing `[K]` (`272.16`).
    pub rtf2: f64,
    /// Unstressed grassland canopy resistance `[s m-1]` (`YOS_SOIL::RCLU`, default `50.0`).
    pub rclu: f64,
    /// Betts radiation stress coefficient `a` (`YOS_SOIL::RRSF1A`, default `0.81`).
    pub rrsf1a: f64,
    /// Betts radiation stress scale `1/b` `[W m-2]` (`YOS_SOIL::RRSF1B`, default `250.0`).
    pub rrsf1b: f64,
    /// Betts radiation stress coefficient `c` (`YOS_SOIL::RRSF1C`, default `0.05`).
    pub rrsf1c: f64,
    /// Medium-soil field capacity (`YOS_SOIL::RWCAP`, default `0.32275`).
    pub rwcap: f64,
    /// Medium-soil wilting point (`YOS_SOIL::RWPWP`, default `0.1715`).
    pub rwpwp: f64,
    /// Medium-soil saturation (`YOS_SOIL::RWSAT`, default `0.47225`).
    pub rwsat: f64,
    /// Medium-soil dry thermal conductivity `[W m-1 K-1]` (`YOS_SOIL::RLAMBDADRY`).
    pub rlambdadry: f64,
    /// Medium-soil saturated thermal conductivity factor (`YOS_SOIL::RLAMSAT1`).
    pub rlamsat1: f64,
    /// Default bare-soil minimum resistance `[s m-1]` (`SUSDP_DFLT::RVRSMINB2D`, `50.0`).
    pub rvrsminb_default: f64,
    /// Non-`LEVGEN` bare-soil wilting floor (`0.05`).
    pub bare_soil_wilt_floor: f64,
    /// Urban thermal conductivity `[W m-2 K-1]` (`YOS_URB::RURBTC`, default `35.0`).
    pub rurbtc: f64,
    /// Urban bulk resistance `[s m-1]` (`YOS_URB::RURBRES`, default `143.74253566568785`).
    pub rurbres: f64,
    /// Urban wall albedo (`YOS_URB::RWALALB`, default `0.6`).
    pub urban_wall_albedo: f64,
    /// Urban road albedo (`YOS_URB::RROAALB`, default `0.05`).
    pub urban_road_albedo: f64,
    /// Urban canyon height-to-road-width ratio (`YOS_URB::RHWR`, default `1.0`).
    pub urban_canyon_hwr: f64,
    /// Fraction of SW scattered by sky (`CANALB::x_f`, default `0.3`).
    pub urban_sky_scatter_frac: f64,
    /// Tangent solar zenith angle floor (`CANALB`, default `1e-4`).
    pub urban_tan_theta_floor: f64,
}

const DEFAULT_LAND_SURFACE_CONSTANTS: LandSurfaceConstants = LandSurfaceConstants {
    rvtmp2: DEFAULT_RVTMP2,
    rsigma: DEFAULT_RSIGMA,
    rlstt: DEFAULT_RLSTT,
    kappa: DEFAULT_KAPPA,
    pbl_height_m: DEFAULT_PBL_HEIGHT_M,
    rugn: DEFAULT_RUGN,
    rugna: DEFAULT_RUGNA,
    rugnb: DEFAULT_RUGNB,
    rsalin: DEFAULT_RSALIN,
    rh_ice_min_flk: DEFAULT_RH_ICE_MIN_FLK,
    rvtrsr_low: DEFAULT_RVTRSR_LOW,
    rvtrsr_high: DEFAULT_RVTRSR_HIGH,
    rlhaero: DEFAULT_RLHAERO,
    rlhaeros: DEFAULT_RLHAEROS,
    rho_cp_snow_canopy: DEFAULT_RHO_CP_SNOW_CANOPY,
    rcepsw: DEFAULT_RCEPSW,
    rvlamsk_desert: DEFAULT_RVLAMSK_DESERT,
    rvlamsks_desert: DEFAULT_RVLAMSKS_DESERT,
    rvlamsk_snow: DEFAULT_RVLAMSK_SNOW,
    rvlamsks_snow: DEFAULT_RVLAMSKS_SNOW,
    zepsf3: DEFAULT_ZEPSF3,
    vsurf_rva: DEFAULT_VSURF_RVA,
    rsnlarge: DEFAULT_RSNLARGE,
    rsnlargesn: DEFAULT_RSNLARGESN,
    rsnlargewt: DEFAULT_RSNLARGEWT,
    rsnsnow: DEFAULT_RSNSNOW,
    rsnsnowhveg: DEFAULT_RSNSNOWHVEG,
    rsnrttemp: DEFAULT_RSNRTTEMP,
    zsnow_glacier: DEFAULT_ZSNOW_GLACIER,
    zsnow_sice: DEFAULT_ZSNOW_SICE,
    rsn_glacier_thresh: DEFAULT_RSN_GLACIER_THRESH,
    rqsncr: DEFAULT_RQSNCR,
    rhoci: DEFAULT_RHOCI,
    rhoice: DEFAULT_RHOICE,
    rsminz: DEFAULT_RSMINZ,
    fsntconda: DEFAULT_FSNTCONDA,
    fsntcondb: DEFAULT_FSNTCONDB,
    fsntcondc: DEFAULT_FSNTCONDC,
    rlambdamin: DEFAULT_RLAMBDAMIN,
    rlambdamax: DEFAULT_RLAMBDAMAX,
    rlambdaice: DEFAULT_RLAMBDAICE,
    rlambdawat: DEFAULT_RLAMBDAWAT,
    rkerst1: DEFAULT_RKERST1,
    rkerst2: DEFAULT_RKERST2,
    rkerst3: DEFAULT_RKERST3,
    rdaw1: DEFAULT_RDAW1,
    rtf1: DEFAULT_RTF1,
    rtf2: DEFAULT_RTF2,
    rclu: DEFAULT_RCLU,
    rrsf1a: DEFAULT_RRSF1A,
    rrsf1b: DEFAULT_RRSF1B,
    rrsf1c: DEFAULT_RRSF1C,
    rwcap: DEFAULT_RWCAP,
    rwpwp: DEFAULT_RWPWP,
    rwsat: DEFAULT_RWSAT,
    rlambdadry: DEFAULT_RLAMBDADRY,
    rlamsat1: DEFAULT_RLAMSAT1,
    rvrsminb_default: DEFAULT_RVRSMINB,
    bare_soil_wilt_floor: DEFAULT_BARE_SOIL_WILT_FLOOR,
    rurbtc: DEFAULT_RURBTC,
    rurbres: DEFAULT_RURBRES,
    urban_wall_albedo: DEFAULT_URBAN_WALL_ALBEDO,
    urban_road_albedo: DEFAULT_URBAN_ROAD_ALBEDO,
    urban_canyon_hwr: DEFAULT_URBAN_CANYON_HWR,
    urban_sky_scatter_frac: DEFAULT_URBAN_SKY_SCATTER_FRAC,
    urban_tan_theta_floor: DEFAULT_URBAN_TAN_THETA_FLOOR,
};

impl Default for LandSurfaceConstants {
    #[inline]
    fn default() -> Self {
        DEFAULT_LAND_SURFACE_CONSTANTS
    }
}

impl LandSurfaceConstants {
    /// Validate finiteness, positivity, and physical bounds for every constant.
    pub fn validate(&self) -> Result<()> {
        for (name, val) in [
            ("rsigma", self.rsigma),
            ("rlstt", self.rlstt),
            ("kappa", self.kappa),
            ("rugnb", self.rugnb),
            ("rsalin", self.rsalin),
            ("rh_ice_min_flk", self.rh_ice_min_flk),
            ("rlhaero", self.rlhaero),
            ("rlhaeros", self.rlhaeros),
            ("rho_cp_snow_canopy", self.rho_cp_snow_canopy),
            ("rcepsw", self.rcepsw),
            ("rvlamsk_desert", self.rvlamsk_desert),
            ("rvlamsks_desert", self.rvlamsks_desert),
            ("rvlamsk_snow", self.rvlamsk_snow),
            ("rvlamsks_snow", self.rvlamsks_snow),
            ("zepsf3", self.zepsf3),
            ("vsurf_rva", self.vsurf_rva),
            ("rsnlarge", self.rsnlarge),
            ("rsnlargesn", self.rsnlargesn),
            ("rsnlargewt", self.rsnlargewt),
            ("rsnsnow", self.rsnsnow),
            ("rsnsnowhveg", self.rsnsnowhveg),
            ("rsnrttemp", self.rsnrttemp),
            ("zsnow_glacier", self.zsnow_glacier),
            ("zsnow_sice", self.zsnow_sice),
            ("rqsncr", self.rqsncr),
            ("rhoci", self.rhoci),
            ("rhoice", self.rhoice),
            ("rsminz", self.rsminz),
            ("rlambdamin", self.rlambdamin),
            ("rlambdamax", self.rlambdamax),
            ("rlambdaice", self.rlambdaice),
            ("rlambdawat", self.rlambdawat),
            ("rkerst1", self.rkerst1),
            ("rdaw1", self.rdaw1),
            ("rtf1", self.rtf1),
            ("rtf2", self.rtf2),
            ("rclu", self.rclu),
            ("rrsf1b", self.rrsf1b),
            ("rrsf1c", self.rrsf1c),
            ("rwcap", self.rwcap),
            ("rwsat", self.rwsat),
            ("rlambdadry", self.rlambdadry),
            ("rlamsat1", self.rlamsat1),
            ("rvrsminb_default", self.rvrsminb_default),
            ("rurbtc", self.rurbtc),
            ("rurbres", self.rurbres),
            ("urban_canyon_hwr", self.urban_canyon_hwr),
            ("urban_tan_theta_floor", self.urban_tan_theta_floor),
        ] {
            if !val.is_finite() || val <= 0.0 {
                return Err(FullposError::InvalidArgument(format!(
                    "LandSurfaceConstants.{name} must be finite and positive, got {val}"
                )));
            }
        }
        for (name, val) in [
            ("rvtmp2", self.rvtmp2),
            ("pbl_height_m", self.pbl_height_m),
            ("rugn", self.rugn),
            ("rugna", self.rugna),
            ("rsn_glacier_thresh", self.rsn_glacier_thresh),
            ("rrsf1a", self.rrsf1a),
            ("rwpwp", self.rwpwp),
            ("bare_soil_wilt_floor", self.bare_soil_wilt_floor),
        ] {
            if !val.is_finite() || val < 0.0 {
                return Err(FullposError::InvalidArgument(format!(
                    "LandSurfaceConstants.{name} must be finite and non-negative, got {val}"
                )));
            }
        }
        for (name, val) in [
            ("fsntconda", self.fsntconda),
            ("fsntcondb", self.fsntcondb),
            ("fsntcondc", self.fsntcondc),
            ("rkerst2", self.rkerst2),
            ("rkerst3", self.rkerst3),
        ] {
            if !val.is_finite() {
                return Err(FullposError::InvalidArgument(format!(
                    "LandSurfaceConstants.{name} must be finite, got {val}"
                )));
            }
        }
        for (name, val) in [
            ("rvtrsr_low", self.rvtrsr_low),
            ("rvtrsr_high", self.rvtrsr_high),
            ("urban_wall_albedo", self.urban_wall_albedo),
            ("urban_road_albedo", self.urban_road_albedo),
            ("urban_sky_scatter_frac", self.urban_sky_scatter_frac),
        ] {
            if !val.is_finite() || !(0.0..=1.0).contains(&val) {
                return Err(FullposError::InvalidArgument(format!(
                    "LandSurfaceConstants.{name} must be finite and in [0.0, 1.0], got {val}"
                )));
            }
        }
        if self.rtf1 <= self.rtf2 {
            return Err(FullposError::InvalidArgument(format!(
                "LandSurfaceConstants.rtf1 ({}) must be > rtf2 ({})",
                self.rtf1, self.rtf2
            )));
        }
        if self.rlambdamin > self.rlambdamax {
            return Err(FullposError::InvalidArgument(format!(
                "LandSurfaceConstants.rlambdamin ({}) must be <= rlambdamax ({})",
                self.rlambdamin, self.rlambdamax
            )));
        }
        if self.rwcap <= self.rwpwp {
            return Err(FullposError::InvalidArgument(format!(
                "LandSurfaceConstants.rwcap ({}) must be > rwpwp ({})",
                self.rwcap, self.rwpwp
            )));
        }
        Ok(())
    }

    /// Return `true` when every field equals the OpenIFS CY50R1 default bit-for-bit.
    #[inline]
    pub fn is_default(&self) -> bool {
        *self == DEFAULT_LAND_SURFACE_CONSTANTS
    }
}

// ---------------------------------------------------------------------------
// Plain ResolvedLandSurfaceEnv (eliminates 4x monomorphization bloat)
// ---------------------------------------------------------------------------

/// Plain resolved environment passed to non-generic `#[inline(never)]` `f64` kernels.
#[derive(Debug, Clone, Copy)]
pub(crate) struct ResolvedLandSurfaceEnv {
    pub(crate) rd: f64,
    pub(crate) retv: f64,
    pub(crate) g: f64,
    pub(crate) cp_dry: f64,
    pub(crate) rlvtt: f64,
    pub(crate) rtt: f64,
    pub(crate) r2es: f64,
    pub(crate) r3les: f64,
    pub(crate) r3ies: f64,
    pub(crate) r4les: f64,
    pub(crate) r4ies: f64,
    pub(crate) r5les: f64,
    pub(crate) r5ies: f64,
    pub(crate) ls: LandSurfaceConstants,
    pub(crate) rtf3: f64,
    pub(crate) rtf4: f64,
    pub(crate) rqwevap: f64,
    pub(crate) hstr_conv: f64,
}

#[inline(never)]
pub(crate) fn resolve_land_surface_env(
    constants: Option<&ThermodynamicConstants>,
    moist_constants: Option<&MoistThermoConstants>,
    land_constants: Option<&LandSurfaceConstants>,
) -> Result<ResolvedLandSurfaceEnv> {
    let ls = land_constants.copied().unwrap_or_default();
    ls.validate()?;
    let (rd, retv, g, cp_dry, rlvtt, rtt, r2es, r3les, r3ies, r4les, r4ies, r5les, r5ies) =
        if use_default_thermo(constants)
            && moist_constants.is_none_or(MoistThermoConstants::is_default)
        {
            (
                RD, RETV, RG, RCPD, RLVTT, RTT, R2ES, R3LES, R3IES, R4LES, R4IES, R5LES, R5IES,
            )
        } else {
            let tc = resolve_custom_thermo(constants)?;
            let mc = resolve_moist_with_thermo(tc, moist_constants)?;
            let rtt = tc.c.t_ref;
            let r2es = mc.es_triple_point() * tc.c.rd / tc.c.rv;
            let r5les = mc.r3les() * (rtt - mc.r4les());
            let r5ies = mc.r3ies() * (rtt - mc.r4ies());
            (
                tc.c.rd,
                tc.c.retv,
                tc.c.g,
                tc.c.cp_dry,
                tc.c.lv,
                rtt,
                r2es,
                mc.r3les(),
                mc.r3ies(),
                mc.r4les(),
                mc.r4ies(),
                r5les,
                r5ies,
            )
        };
    Ok(ResolvedLandSurfaceEnv {
        rd,
        retv,
        g,
        cp_dry,
        rlvtt,
        rtt,
        r2es,
        r3les,
        r3ies,
        r4les,
        r4ies,
        r5les,
        r5ies,
        ls,
        rtf3: 0.5 * (ls.rtf1 + ls.rtf2),
        rtf4: PI / (ls.rtf1 - ls.rtf2),
        rqwevap: 1.0 / (ls.rwcap - ls.rwpwp),
        hstr_conv: 1013.25 * (retv + 1.0),
    })
}

/// Validate that `tile` is a valid OpenIFS tile index `1..=10`.
#[inline]
pub(crate) fn validate_tile_id(tile: usize, op: &str) -> Result<usize> {
    if !(1..=NTILES).contains(&tile) {
        return Err(FullposError::InvalidArgument(format!(
            "{op}: tile must be in 1..={NTILES}, got {tile}"
        )));
    }
    Ok(tile)
}

/// Compute `SRFROOTFR` root fractions (`klevs x 21`, index 0 aliased to type 8) for arbitrary `soil_depths`.
#[inline(never)]
pub(crate) fn compute_root_fractions(soil_depths: &[f64]) -> Result<Vec<[f64; NVTYPES_WITH_ZERO]>> {
    let klevs = soil_depths.len();
    if klevs == 0 {
        return Err(FullposError::InvalidArgument(
            "soil_depths must have at least 1 layer".into(),
        ));
    }
    let mut isd = Vec::with_capacity(klevs);
    let mut acc = 0.0_f64;
    for (k, &d) in soil_depths.iter().enumerate() {
        if !d.is_finite() || d <= 0.0 {
            return Err(FullposError::InvalidArgument(format!(
                "soil_depths[{k}] must be finite and positive, got {d}"
            )));
        }
        acc += d;
        isd.push(acc);
    }
    let mut table = vec![[0.0_f64; NVTYPES_WITH_ZERO]; klevs];
    for vt in 1..=20 {
        let za = ROOT_AA_1_20[vt - 1];
        let zb = ROOT_BB_1_20[vt - 1];
        if za <= 0.01 {
            // Types 12, 14, 15, 20 are overridden to layer-1 = 1.0 below.
            continue;
        }
        if klevs == 1 {
            table[0][vt] = 1.0;
        } else {
            table[0][vt] = 1.0 - 0.5 * ((-za * isd[0]).exp() + (-zb * isd[0]).exp());
            let mut sum_prev = table[0][vt];
            for kz in 1..(klevs - 1) {
                let val = 0.5
                    * ((-za * isd[kz - 1]).exp() + (-zb * isd[kz - 1]).exp()
                        - (-za * isd[kz]).exp()
                        - (-zb * isd[kz]).exp());
                table[kz][vt] = val;
                sum_prev += val;
            }
            table[klevs - 1][vt] = 1.0 - sum_prev;
        }
    }
    // Redefine root depth of funny classes (8, 12, 14, 15, 20) as top soil layer
    for vt in [8usize, 12, 14, 15, 20] {
        table[0][vt] = 1.0;
        for row in table.iter_mut().skip(1) {
            row[vt] = 0.0;
        }
    }
    for row in table.iter_mut() {
        row[0] = row[8];
    }
    Ok(table)
}

#[inline(always)]
pub(crate) fn clamp_veg_type(k: usize) -> usize {
    if k < NVTYPES_WITH_ZERO {
        k
    } else {
        0
    }
}

#[inline(always)]
pub(crate) fn clamp_soil_type(k: usize) -> usize {
    if k < NSOILTYPES_WITH_ZERO {
        k
    } else {
        0
    }
}

#[inline(always)]
pub(crate) fn validate_pos_finite_scalar(val: f64, name: &str, op: &str) -> Result<()> {
    if !val.is_finite() || val <= 0.0 {
        return Err(FullposError::InvalidArgument(format!(
            "{op}: {name} must be finite and positive, got {val}"
        )));
    }
    Ok(())
}
