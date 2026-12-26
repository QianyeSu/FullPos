//! Authentic ECMWF OpenIFS CY49R1 physical and standard-atmosphere constants.
//!
//! Values match `extern/fullpos/upstream/arpifs/module/yomcst.F90` (`SETUP_CONSTANTS`)
//! and `yomsta.F90` / `legacy/src/_vertical_support.F90` bit-for-bit in IEEE-754 `f64`.

use core::f64::consts::{LN_2, PI};

// ---------------------------------------------------------------------------
// YOMCST A1.0: Fundamental constants
// ---------------------------------------------------------------------------

/// Number Pi (`RPI = 2 * asin(1)`).
pub const RPI: f64 = PI;
/// Speed of light in vacuum [m s-1].
pub const RCLUM: f64 = 299_792_458.0;
/// Planck constant [J s].
pub const RHPLA: f64 = 6.626_075_5e-34;
/// Boltzmann constant [J K-1].
pub const RKBOL: f64 = 1.380_658e-23;
/// Avogadro number [mol-1].
pub const RNAVO: f64 = 6.022_136_7e23;

// ---------------------------------------------------------------------------
// YOMCST A1.1: Astronomical constants
// ---------------------------------------------------------------------------

/// Invariant time unit of 86400 s \[s\].
pub const RDAYI: f64 = 86_400.0;
/// Duration of the solar day \[s\].
pub const RDAY: f64 = 86_400.0;
/// Duration of the solar hour \[s\].
pub const RHOUR: f64 = 3_600.0;
/// Astronomical unit (mean Earth-Sun distance) \[m\].
pub const REA: f64 = 149_597_870_000.0;
/// Polar axis tilting angle (obliquity) \[rad\].
pub const REPSM: f64 = 0.409_093;
/// Duration of the sidereal year \[s\].
pub const RSIYEA: f64 = 365.25 * RDAY * 2.0 * RPI / 6.283_076;
/// Duration of the sidereal day \[s\].
pub const RSIDAY: f64 = RDAY / (1.0 + RDAY / RSIYEA);
/// Angular velocity of Earth rotation [s-1].
pub const ROMEGA: f64 = 2.0 * RPI / RSIDAY;

// ---------------------------------------------------------------------------
// YOMCST A1.2: Geoid
// ---------------------------------------------------------------------------

/// Earth mean radius \[m\] (`YOMCST::RA` and `ecTrans` `setup_trans0.F90`).
pub const RA: f64 = 6_371_229.0;
/// Standard gravity acceleration [m s-2].
pub const RG: f64 = 9.806_65;
/// Inverse Earth radius `1 / RA` [m-1].
pub const R1SA: f64 = 1.0 / RA;
/// Degrees to radians conversion factor (`PI / 180`).
pub const DEG2RAD: f64 = RPI / 180.0;
/// Radians to degrees conversion factor (`180 / PI`).
pub const RAD2DEG: f64 = 180.0 / RPI;

// ---------------------------------------------------------------------------
// YOMCST A1.3: Radiation
// ---------------------------------------------------------------------------

/// Stefan-Boltzmann constant [W m-2 K-4].
pub const RSIGMA: f64 = 2.0
    * (RPI * RPI * RPI * RPI * RPI)
    * ((RKBOL / RHPLA) * (RKBOL / RHPLA) * (RKBOL / RHPLA))
    * RKBOL
    / (15.0 * RCLUM * RCLUM);
/// Total solar irradiance (solar constant) [W m-2].
pub const RI0: f64 = 1_366.0;

// ---------------------------------------------------------------------------
// YOMCST A1.4: Thermodynamic gas phase
// ---------------------------------------------------------------------------

/// Universal perfect gas constant `RNAVO * RKBOL` [J mol-1 K-1].
pub const R: f64 = RNAVO * RKBOL;
/// Dry air molar mass [g mol-1].
pub const RMD: f64 = 28.9644;
/// Water vapour molar mass [g mol-1].
pub const RMV: f64 = 18.0153;
/// Ozone molar mass [g mol-1].
pub const RMO3: f64 = 47.9942;
/// Specific gas constant for dry air `1000 * R / RMD` [J kg-1 K-1] (`287.0596736665907`).
pub const RD: f64 = 1_000.0 * R / RMD;
/// Specific gas constant for water vapour `1000 * R / RMV` [J kg-1 K-1] (`461.5249933083879`).
pub const RV: f64 = 1_000.0 * R / RMV;
/// Specific heat capacity of dry air at constant pressure `3.5 * RD` [J kg-1 K-1].
pub const RCPD: f64 = 3.5 * RD;
/// Specific heat capacity of dry air at constant volume `RCPD - RD` [J kg-1 K-1].
pub const RCVD: f64 = RCPD - RD;
/// Specific heat capacity of water vapour at constant pressure `4.0 * RV` [J kg-1 K-1].
pub const RCPV: f64 = 4.0 * RV;
/// Specific heat capacity of water vapour at constant volume `RCPV - RV` [J kg-1 K-1].
pub const RCVV: f64 = RCPV - RV;
/// Poisson exponent `RD / RCPD` (= 2/7) \[1\].
pub const RKAPPA: f64 = RD / RCPD;
/// Virtual temperature factor `RV / RD - 1.0` \[1\].
pub const RETV: f64 = RV / RD - 1.0;

// ---------------------------------------------------------------------------
// YOMCST A1.5-A1.8: Condensed phases, phase transitions & saturation curve
// ---------------------------------------------------------------------------

/// Specific heat capacity of liquid water [J kg-1 K-1].
pub const RCW: f64 = 4_218.0;
/// Specific heat capacity of ice [J kg-1 K-1].
pub const RCS: f64 = 2_106.0;
/// Reference atmospheric pressure \[Pa\].
pub const RATM: f64 = 100_000.0;
/// Triple point / water fusion temperature \[K\].
pub const RTT: f64 = 273.16;
/// `RTT - Tx(ew - ei)` \[K\].
pub const RDT: f64 = 11.82;
/// Latent heat of vaporisation at `T = RTT` [J kg-1].
pub const RLVTT: f64 = 2.500_8e6;
/// Latent heat of sublimation at `T = RTT` [J kg-1].
pub const RLSTT: f64 = 2.834_5e6;
/// Latent heat of vaporisation at `T = 0 K` [J kg-1].
pub const RLVZER: f64 = RLVTT + RTT * (RCW - RCPV);
/// Latent heat of sublimation at `T = 0 K` [J kg-1].
pub const RLSZER: f64 = RLSTT + RTT * (RCS - RCPV);
/// Latent heat of melting at `T = RTT` [J kg-1].
pub const RLMLT: f64 = RLSTT - RLVTT;

/// Saturation vapour pressure at `T = RTT` \[Pa\] (`YOMCST::RESTT`).
pub const RESTT: f64 = 611.14;
/// Triple-point saturation vapour pressure \[Pa\] (`YOETHF`, `suethf.F90`, `(RETV + 1) * R2ES`).
pub const ES_TRIPLE_POINT: f64 = 611.21;
/// Tetens numerator coefficient over liquid water (`YOETHF::R3LES`).
pub const R3LES: f64 = 17.502;
/// Tetens temperature offset over liquid water \[K\] (`YOETHF::R4LES`).
pub const R4LES: f64 = 32.19;
/// Tetens numerator coefficient over ice (`YOETHF::R3IES`).
pub const R3IES: f64 = 22.587;
/// Tetens temperature offset over ice \[K\] (`YOETHF::R4IES`).
pub const R4IES: f64 = -0.7;
/// Mixed-phase cloud ice threshold offset below `T_ref` \[K\] (`YOETHF::RTWAT - YOETHF::RTICE`).
pub const RTICE_OFFSET: f64 = 23.0;
/// Saturation curve gamma coefficient over water.
pub const RGAMW: f64 = (RCW - RCPV) / RV;
/// Saturation curve beta coefficient over water.
pub const RBETW: f64 = RLVTT / RV + RGAMW * RTT;
/// Saturation curve alpha coefficient over water (`ln(RESTT) + RBETW/RTT + RGAMW*ln(RTT)`).
pub const RALPW: f64 = 60.222_747_883_722_59;
/// Saturation curve gamma coefficient over ice.
pub const RGAMS: f64 = (RCS - RCPV) / RV;
/// Saturation curve beta coefficient over ice.
pub const RBETS: f64 = RLSTT / RV + RGAMS * RTT;
/// Saturation curve alpha coefficient over ice (`ln(RESTT) + RBETS/RTT + RGAMS*ln(RTT)`).
pub const RALPS: f64 = 32.621_179_808_194_71;
/// Difference `RALPS - RALPW`.
pub const RALPD: f64 = RALPS - RALPW;
/// Difference `RBETS - RBETW`.
pub const RBETD: f64 = RBETS - RBETW;
/// Difference `RGAMS - RGAMW`.
pub const RGAMD: f64 = RGAMS - RGAMW;

// ---------------------------------------------------------------------------
// YOMSTA: ICAO / OpenIFS standard atmosphere & post-processing reference
// ---------------------------------------------------------------------------

/// Tropospheric standard temperature lapse rate `dT/dz` [K m-1] (`-6.5 K km-1`).
pub const RDTDZ1: f64 = -0.0065;
/// Tropopause lapse rate [K m-1].
pub const RDTDZ2: f64 = 0.0;
/// Lower stratosphere lapse rate [K m-1].
pub const RDTDZ3: f64 = 0.001;
/// Upper stratosphere lapse rate [K m-1].
pub const RDTDZ4: f64 = 0.0028;
/// Stratopause lapse rate [K m-1].
pub const RDTDZ5: f64 = 0.0;
/// Lower mesosphere lapse rate [K m-1].
pub const RDTDZ6: f64 = -0.0028;
/// Upper mesosphere lapse rate [K m-1].
pub const RDTDZ7: f64 = -0.002;
/// Mesopause lapse rate [K m-1].
pub const RDTDZ8: f64 = 0.0;
/// Above-mesopause lapse rate [K m-1].
pub const RDTDZ9: f64 = 0.0;

/// Tropopause height \[m\].
pub const RZTROP: f64 = 11_000.0;
/// Bottom of stratosphere height \[m\].
pub const RZSTRA: f64 = 20_000.0;
/// Stratosphere gradient transition height \[m\].
pub const RZSTR2: f64 = 32_000.0;
/// Stratopause height \[m\].
pub const RZSTPO: f64 = 47_000.0;
/// Bottom of mesosphere height \[m\].
pub const RZMESO: f64 = 51_000.0;
/// Mesosphere gradient transition height \[m\].
pub const RZMES2: f64 = 71_000.0;
/// Mesopause height \[m\].
pub const RZMEPO: f64 = 84_852.0;
/// Top of standard atmosphere height \[m\].
pub const RZABOV: f64 = 90_000.0;

/// Standard atmosphere surface temperature \[K\].
pub const RTSUR: f64 = 288.15;
/// Standard atmosphere tropopause temperature \[K\].
pub const RTTROP: f64 = 216.65;
/// Standard atmosphere bottom-of-stratosphere temperature \[K\].
pub const RTSTRA: f64 = 216.65;
/// Standard atmosphere mid-stratosphere temperature \[K\].
pub const RTSTR2: f64 = 228.65;
/// Standard atmosphere stratopause temperature \[K\].
pub const RTSTPO: f64 = 270.65;
/// Standard atmosphere bottom-of-mesosphere temperature \[K\].
pub const RTMESO: f64 = 270.65;
/// Standard atmosphere mid-mesosphere temperature \[K\].
pub const RTMES2: f64 = 214.65;
/// Standard atmosphere mesopause temperature \[K\].
pub const RTMEPO: f64 = 186.946;
/// Standard atmosphere above-mesopause temperature \[K\].
pub const RTABOV: f64 = 186.946;

/// Standard atmosphere sea-level surface pressure \[Pa\] (`SUSTA` / ICAO `P0`).
pub const RPSUR: f64 = 101_325.0;
/// Standard atmosphere tropopause pressure \[Pa\].
pub const RPTROP: f64 = 22_632.06;
/// Standard atmosphere bottom-of-stratosphere pressure \[Pa\].
pub const RPSTRA: f64 = 5_474.889;
/// Standard atmosphere mid-stratosphere pressure \[Pa\].
pub const RPSTR2: f64 = 868.0187;
/// Standard atmosphere stratopause pressure \[Pa\].
pub const RPSTPO: f64 = 110.9063;
/// Standard atmosphere bottom-of-mesosphere pressure \[Pa\].
pub const RPMESO: f64 = 66.938_87;
/// Standard atmosphere mid-mesosphere pressure \[Pa\].
pub const RPMES2: f64 = 3.956_420;
/// Standard atmosphere mesopause pressure \[Pa\].
pub const RPMEPO: f64 = 0.3734;
/// Standard atmosphere above-mesopause pressure \[Pa\].
pub const RPABOV: f64 = 0.1;

// ---------------------------------------------------------------------------
// YOMVERT / YOMCVER / FULLPOS defaults
// ---------------------------------------------------------------------------

/// Reference surface pressure for hybrid-sigma coordinate (`VP00`) \[Pa\].
pub const VP00: f64 = 100_000.0;
/// Top pressure threshold for vertical coordinate (`TOPPRES`) \[Pa\].
pub const TOPPRES: f64 = 0.1;
/// Top-layer alpha default `ln(2)` (`YOMCVER%RHYDR0`).
pub const RHYDR0: f64 = LN_2;
/// Default FULLPOS missing/undefined fill value (`PUNDEF`).
pub const PUNDEF: f64 = 1.0e20;
/// Bolton (1980) LCL temperature offset \[K\] (`56.0`).
pub const BOLTON_LCL_T_OFFSET: f64 = 56.0;
/// Bolton (1980) LCL logarithmic denominator \[K\] (`800.0`).
pub const BOLTON_LCL_DENOM: f64 = 800.0;
/// Default wind-gust convective stability ratio `RUGNA / RUGNB` (`0.5 / 12.0`).
pub const DEFAULT_GUST_STAB_RATIO: f64 = 0.5 / 12.0;
