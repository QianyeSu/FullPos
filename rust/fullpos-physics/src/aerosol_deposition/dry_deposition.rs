//! Pure-Rust OpenIFS CY50R1 aerosol and gas dry deposition + gravitational settling routines.
//!
//! Implements:
//! - `aer_vgrav.F90` (`AER_VGRAV`)
//! - `aer_dcoff.F90` (`AER_DCOFF`)
//! - `aer_drydepvel.F90`, `aer_drydepvelem20.F90`, `aer_drydepvelzh14.F90`
//! - `ddr_we_season.F90`, `ddr_zh_season.F90`, `ddr_zh_seasonone.F90`
//! - `ddr_laminar_res.F90`, `ddr_laminar_res_gc.F90`
//! - `ddr_surf_res1.F90`, `ddr_surf_res_gc.F90`, `ddr_surf_res_gc_v2.F90`
//! - `depvel_wsl.F90`, `depvel_gc.F90`

use fullpos_core::constants::{R, RG, RKBOL, RPI};
use fullpos_core::streaming::{should_parallelize, STREAM_TILE_COLS};
use fullpos_core::thermo_constants::{
    resolve_custom_thermo, ThermoConstSource, ThermodynamicConstants,
};
use fullpos_core::{clamp_nan, FullposError, FullposFloat, Result};
use rayon::prelude::*;

use crate::convection::{verify_all_lens, verify_len, verify_nlev_min};
use crate::execution::{adaptive_tile_plan, eval_chunks_1d, try_eval_chunks_1d};

#[inline(never)]
#[allow(clippy::type_complexity)]
fn eval_chunks_1d_pair_dyn<T: Send>(
    a: &mut [T],
    b: &mut [T],
    work_items: usize,
    f: &(dyn Fn(usize, &mut [T], &mut [T]) -> Result<()> + Sync),
) -> Result<()> {
    if should_parallelize(work_items) {
        a.par_chunks_mut(STREAM_TILE_COLS)
            .zip(b.par_chunks_mut(STREAM_TILE_COLS))
            .enumerate()
            .try_for_each(|(tile_idx, (ta, tb))| f(tile_idx * STREAM_TILE_COLS, ta, tb))
    } else {
        a.chunks_mut(STREAM_TILE_COLS)
            .zip(b.chunks_mut(STREAM_TILE_COLS))
            .enumerate()
            .try_for_each(|(tile_idx, (ta, tb))| f(tile_idx * STREAM_TILE_COLS, ta, tb))
    }
}

#[inline]
fn eval_chunks_1d_pair<T: Send, F: Fn(usize, &mut [T], &mut [T]) -> Result<()> + Sync>(
    a: &mut [T],
    b: &mut [T],
    work_items: usize,
    f: F,
) -> Result<()> {
    eval_chunks_1d_pair_dyn(a, b, work_items, &f)
}

/// Number of IFS surface tiles (`1..=10`); tile indices outside this range have no resistance branch.
const DRYDEP_N_TILES: usize = 10;
/// Largest IFS high/low vegetation type index (`1..=20`; `0` marks "no vegetation", e.g. ocean).
const DRYDEP_MAX_VEG_IFS: u32 = 20;

#[cold]
#[inline(never)]
fn invalid_tile_err(name: &str, tile: i32, lo: i32) -> FullposError {
    FullposError::InvalidArgument(format!(
        "{name} must be in {lo}..={DRYDEP_N_TILES}, got {tile}"
    ))
}

// ---------------------------------------------------------------------------
// Enums for scheme dispatch
// ---------------------------------------------------------------------------

/// Aerosol dry-deposition resistance scheme (`AER_DRYDEPVEL*`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AerosolDryDepScheme {
    /// Zhang et al. (2001) (`aer_drydepvel.F90`, `NDRYDEPVEL_DYN = 1`).
    Zhang01 = 1,
    /// Zhang & He (2014) (`aer_drydepvelzh14.F90`, `NDRYDEPVEL_DYN = 2`).
    Zhang14 = 2,
    /// Emerson et al. (2020) (`aer_drydepvelem20.F90`, `NDRYDEPVEL_DYN = 3`).
    Emerson20 = 3,
}

/// Dry-deposition season and land-use mapping scheme (`DDR_*_SEASON*`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DryDepSeasonScheme {
    /// Wesely 11-class land-use + 5-season mapping (`ddr_we_season.F90`).
    Wesely = 1,
    /// Zhang 15-class land-use + 5-season mapping (`ddr_zh_season.F90`).
    Zhang = 2,
    /// Scalar single-point Zhang 15-class mapping (`ddr_zh_seasonone.F90`).
    ZhangOne = 3,
}

/// Gas laminar-resistance scheme (`DDR_LAMINAR_RES*`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LaminarResScheme {
    /// Wesely / SUMO laminar resistance (`ddr_laminar_res.F90`).
    Wesely = 1,
    /// GEOS-Chem kinetic gas-diffusivity laminar resistance (`ddr_laminar_res_gc.F90`).
    GeosChem = 2,
}

/// Gas surface-resistance scheme (`DDR_SURF_RES*`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SurfResScheme {
    /// Wesely / SUMO surface resistance (`ddr_surf_res1.F90`).
    Wesely = 1,
    /// GEOS-Chem v1 surface resistance (`ddr_surf_res_gc.F90`, `KCHEM_DRYDEP = 2`).
    GeosChem = 2,
    /// GEOS-Chem v2 surface resistance (`ddr_surf_res_gc_v2.F90`, `KCHEM_DRYDEP = 3, 4`).
    GeosChemV2 = 3,
}

/// Gas dry-deposition velocity driver (`DEPVEL_WSL` / `DEPVEL_GC`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GasDryDepScheme {
    /// Wesely dominant-tile driver (`depvel_wsl.F90`, `KCHEM_DRYDEP = 1`).
    Wesely = 1,
    /// GEOS-Chem multi-tile driver (`depvel_gc.F90`, `KCHEM_DRYDEP = 2, 3, 4`).
    GeosChem = 2,
}

// ---------------------------------------------------------------------------
// Validated runtime constants (`DryDepositionConstants`)
// ---------------------------------------------------------------------------

/// Validated runtime constants for OpenIFS CY50R1 aerosol/gas dry deposition and
/// gravitational settling (`DRYDEP_PAR`, `DRYDEP_PAR_GC`, `AER_VGRAV`, `AER_DRYDEPVEL*`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DryDepositionConstants {
    /// Maximum resistance clamp [s m-1] (`DRYDEP_PAR::PPRMAX`, `1.0e5`).
    pub pprmax: f64,
    /// Maximum stomatal resistance clamp [s m-1] (`DRYDEP_PAR::RSMAX`, `5000.0`).
    pub rsmax: f64,
    /// Von Karman constant (`DRYDEP_PAR::PPKARMAN`, `0.4`).
    pub ppkarman: f64,
    /// Kinematic viscosity of air [cm2 s-1] (`DRYDEP_PAR::PPINVI`, `0.15`).
    pub ppinvi: f64,
    /// Molecular diffusivity of H2O [cm2 s-1] (`DRYDEP_PAR::PPDIMOH2O`, `0.15 / 0.595`).
    pub ppdimoh2o: f64,
    /// Prandtl number (`DRYDEP_PAR::PPRAND`, `0.72`).
    pub pprand: f64,
    /// Wet-skin upper-canopy SO2 resistance [s m-1] (`DRYDEP_PAR::ZLUSW`, `50.0`).
    pub zlusw: f64,
    /// Wet-skin ground SO2 resistance [s m-1] (`DRYDEP_PAR::ZGSS_W`, `50.0`).
    pub zgss_w: f64,
    /// Minimum surface resistance floor [s m-1] (`DRYDEP_PAR::ZEPS2`, `10.0`).
    pub zeps2: f64,
    /// Minimum tile fraction processed in `DEPVEL_GC` (`0.01`).
    pub min_tile_frac: f64,
    /// Wet-skin vegetation cover threshold (`0.5`).
    pub wet_veg_thresh: f64,
    /// Thermal diffusivity of air in `DDR_LAMINAR_RES_GC` [m2 s-1] (`0.2e-4`).
    pub zdair: f64,
    /// Moist air molar mass in `DDR_LAMINAR_RES_GC` / `DIFFG` [kg mol-1] (`28.8e-3`).
    pub xm_air: f64,
    /// Air molecule collision radius \[m\] (`1.2e-10`).
    pub rad_air: f64,
    /// Gas molecule collision radius \[m\] (`1.5e-10`).
    pub rad_gas: f64,
    /// Avogadro constant in `DDR_LAMINAR_RES_GC` / `DIFFG` [mol-1] (`6.023e23`).
    pub avogadro: f64,
    /// Soil `[H+]` concentration for NH3 effective Henry's law [mol L-1] (`3.16227e-6`).
    pub h_plus: f64,
    /// Minimum HNO3/H2O2 surface resistance [s m-1] (`10.0`).
    pub hno3_r_min: f64,
    /// Low-temperature surface resistance threshold \[K\] (`271.0`).
    pub tcor_t_thresh: f64,
    /// Minimum temperature clamp for `ZTCOR` \[K\] (`260.0`).
    pub tcor_t_min: f64,
    /// Reference temperature for `ZTCOR` in `DDR_SURF_RES1`/`GC` \[K\] (`269.0`).
    pub tcor_t_ref: f64,
    /// Reference temperature for `ZTCOR` in `DDR_SURF_RES_GC_V2` \[K\] (`269.15`).
    pub tcor_t_ref_gc_v2: f64,
    /// Low-temperature exponential resistance prefactor [s m-1] (`1000.0`).
    pub tcor_scale: f64,
    /// Radians-to-degrees factor used in `DDR_*_SEASON*` (`57.2957795`).
    pub rad2deg_ddr: f64,
    /// Tropical latitude band boundary \[deg\] (`30.0`).
    pub lat_trop_deg: f64,
    /// Cunningham slip factor A (`1.257`).
    pub cunningham_a: f64,
    /// Cunningham slip factor B (`0.4`).
    pub cunningham_b: f64,
    /// Cunningham slip factor C (`1.1`).
    pub cunningham_c: f64,
    /// Reference air dynamic viscosity [kg m-1 s-1] (`1.83e-5`).
    pub visc_ref: f64,
    /// Sutherland temperature constant \[K\] (`120.0`).
    pub visc_suth: f64,
    /// Sutherland reference temperature \[K\] (`296.16`).
    pub visc_t_ref: f64,
    /// Sutherland numerator `visc_t_ref + visc_suth` \[K\] (`416.16`).
    pub visc_num: f64,
    /// Air molecular mass in `AER_DRYDEPVEL*` \[kg\] (`4.78e-26`).
    pub air_mol_mass: f64,
    /// Minimum particle density for rebound [kg m-3] (`2300.0`).
    pub rebound_rho_min: f64,
    /// Minimum friction velocity for rebound [m s-1] (`0.335`).
    pub rebound_ustar_min: f64,
    /// Minimum wet diameter for rebound \[m\] (`2.5e-6`).
    pub rebound_diam_min: f64,
    /// Default dust rebound weighting factor (`1.0`).
    pub dust_rebound_default: f64,
    /// Emerson (2020) Brownian collection coefficient (`0.2`).
    pub em20_eb_coeff: f64,
    /// Emerson (2020) Brownian Schmidt exponent (`-0.66`).
    pub em20_eb_exp: f64,
    /// Emerson (2020) impaction coefficient (`0.4`).
    pub em20_eim_coeff: f64,
    /// Emerson (2020) impaction exponent (`1.7`).
    pub em20_eim_exp: f64,
    /// Emerson (2020) interception coefficient (`2.5`).
    pub em20_ein_coeff: f64,
    /// Emerson (2020) interception exponent (`0.8`).
    pub em20_ein_exp: f64,
    /// Zhang (2001) interception coefficient (`0.5`).
    pub zhang01_ein_coeff: f64,
    /// Zhang (2001) impaction exponent (`2.0`).
    pub zhang01_eim_exp: f64,
    /// Fallback maximum aerosol surface resistance in `AER_DRYDEPVELZH14` [s m-1] (`100000.0`).
    pub vdep_max_res_zh14: f64,
    /// Zhang & He (2014) fine-mode diameter boundary \[m\] (`2.5e-6`).
    pub zh14_fine_diam_max: f64,
    /// Zhang & He (2014) fine-mode LAI exponential factor [-] (`1.5`).
    pub zh14_lai_exp_coeff: f64,
    /// Zhang & He (2014) coarse-mode diameter boundary \[m\] (`10.0e-6`).
    pub zh14_coarse_diam_max: f64,
    /// Zhang & He (2014) minimum valid deposition velocity threshold [m s-1] (`1.0e-6`).
    pub zh14_vds_min: f64,
    /// Reference temperature for Henry/dissociation adjustment \[K\] (`298.0`).
    pub henry_t_ref: f64,
    /// NH3 first dissociation constant at `henry_t_ref` [mol L-1] (`1.7e-5`).
    pub nh3_ka1_ref: f64,
    /// NH3 dissociation exponential temperature coefficient \[K\] (`-450.0`).
    pub nh3_ka1_exp: f64,
    /// Water ion product at `henry_t_ref` [(mol L-1)^2] (`1.0e-14`).
    pub nh3_kw_ref: f64,
    /// Water ion product exponential temperature coefficient \[K\] (`-6718.0`).
    pub nh3_kw_exp: f64,
    /// Mesophyll resistance reactivity scale [s m-1] (`100.0`).
    pub rmes_reactivity_coeff: f64,
    /// Mesophyll resistance Henry scale (Wesely / CTESSEL) [-] (`3.3e-4`).
    pub rmes_henry_coeff: f64,
    /// Leaf cuticular/ground Henry divisor scale [-] (`1.0e-5`).
    pub rlu_henry_coeff: f64,
    /// Wet outer-leaf cuticular resistance multiplier (`0.75`).
    pub zluow_coeff: f64,
    /// Wet-canopy cuticular Henry sensitivity coefficient (`1.0e-7`).
    pub zluprod_henry_coeff: f64,
    /// Buoyant convection aerodynamic resistance scale [s m-1] (`100.0`).
    pub zdc_scale: f64,
    /// Buoyant convection insolation numerator [W m-2] (`1000.0`).
    pub zdc_rad_num: f64,
    /// Buoyant convection insolation offset [W m-2] (`10.0`).
    pub zdc_rad_offset: f64,
    /// Baldocchi polynomial LAI lower bound [m2 m-2] (`0.2`).
    pub biofit_lai_min: f64,
    /// Baldocchi polynomial LAI upper bound / scale [m2 m-2] (`11.0`).
    pub biofit_lai_max: f64,
    /// Baldocchi polynomial cos(SZA) lower bound [-] (`0.05`).
    pub biofit_suncos_min: f64,
    /// Baldocchi polynomial cloud fraction [-] (`0.05` f32 widened).
    pub biofit_cfrac: f64,
    /// Baldocchi polynomial minimum output floor [-] (`0.1`).
    pub biofit_min: f64,
    /// GEOS-Chem v2 fallback cuticular resistance [s m-1] (`1.0e6`).
    pub gc_v2_lu_fallback: f64,
    /// GEOS-Chem v2 infinite-resistance sentinel [s m-1] (`1.0e12`).
    pub gc_v2_res_inf: f64,
    /// GEOS-Chem v2 stomatal temperature window minimum \[K\] (`273.16`).
    pub gc_v2_t_min_stom: f64,
    /// GEOS-Chem v2 stomatal temperature window maximum \[K\] (`313.14`).
    pub gc_v2_t_max_stom: f64,
    /// GEOS-Chem v2 stomatal temperature formula numerator [K^2] (`400.0`).
    pub gc_v2_t_num_stom: f64,
    /// GEOS-Chem v2 stomatal temperature zero point \[K\] (`273.15`).
    pub gc_v2_t0_stom: f64,
    /// GEOS-Chem v2 stomatal temperature upper asymptote \[K\] (`313.15`).
    pub gc_v2_t1_stom: f64,
    /// GEOS-Chem v2 out-of-range stomatal stress multiplier [-] (`100.0`).
    pub gc_v2_gfac_fallback: f64,
    /// Water vapor molar mass in `DDR_SURF_RES_GC_V2` [kg mol-1] (`18.0e-3`).
    pub mw_h2o_gc: f64,
    /// GEOS-Chem v2 mesophyll Henry divisor (`3000.0`).
    pub gc_v2_rmes_henry_div: f64,
    /// GEOS-Chem v2 non-vegetated stomatal resistance (`kchem=4`) [s m-1] (`1.0e5`).
    pub gc_v2_nonveg_stom: f64,
    /// GEOS-Chem v2 maximum O3 over-water resistance [s m-1] (`999999.0`).
    pub gc_v2_o3_water_max: f64,
    /// GEOS-Chem v2 general maximum surface resistance [s m-1] (`9999.0`).
    pub gc_v2_rc_max: f64,
}

const DEFAULT_DRYDEP_CONSTANTS: DryDepositionConstants = DryDepositionConstants {
    pprmax: 1.0e5,
    rsmax: 5000.0,
    ppkarman: 0.4_f32 as f64,
    ppinvi: 0.15_f32 as f64,
    ppdimoh2o: (0.15_f32 / 0.595_f32) as f64,
    pprand: 0.72_f32 as f64,
    zlusw: 50.0,
    zgss_w: 50.0,
    zeps2: 10.0,
    min_tile_frac: 0.01,
    wet_veg_thresh: 0.5,
    zdair: 0.2e-4_f32 as f64,
    xm_air: 28.8e-3,
    rad_air: 1.2e-10,
    rad_gas: 1.5e-10,
    avogadro: 6.023e23,
    h_plus: 3.16227e-6,
    hno3_r_min: 10.0,
    tcor_t_thresh: 271.0,
    tcor_t_min: 260.0,
    tcor_t_ref: 269.0,
    tcor_t_ref_gc_v2: 269.15,
    tcor_scale: 1000.0,
    rad2deg_ddr: 57.2957795,
    lat_trop_deg: 30.0,
    cunningham_a: 1.257,
    cunningham_b: 0.4,
    cunningham_c: 1.1,
    visc_ref: 1.83e-5,
    visc_suth: 120.0,
    visc_t_ref: 296.16,
    visc_num: 416.16,
    air_mol_mass: 4.78e-26,
    rebound_rho_min: 2300.0,
    rebound_ustar_min: 0.335,
    rebound_diam_min: 2.5e-6,
    dust_rebound_default: 1.0,
    em20_eb_coeff: 0.2,
    em20_eb_exp: -0.66,
    em20_eim_coeff: 0.4,
    em20_eim_exp: 1.7,
    em20_ein_coeff: 2.5,
    em20_ein_exp: 0.8,
    zhang01_ein_coeff: 0.5,
    zhang01_eim_exp: 2.0,
    vdep_max_res_zh14: 100_000.0,
    zh14_fine_diam_max: 2.5e-6,
    zh14_lai_exp_coeff: 1.5,
    zh14_coarse_diam_max: 10.0e-6,
    zh14_vds_min: 1.0e-6,
    henry_t_ref: 298.0,
    nh3_ka1_ref: 1.7e-5,
    nh3_ka1_exp: -450.0,
    nh3_kw_ref: 1.0e-14,
    nh3_kw_exp: -6718.0,
    rmes_reactivity_coeff: 100.0,
    rmes_henry_coeff: 3.3e-4,
    rlu_henry_coeff: 1.0e-5,
    zluow_coeff: 0.75,
    zluprod_henry_coeff: 1.0e-7,
    zdc_scale: 100.0,
    zdc_rad_num: 1000.0,
    zdc_rad_offset: 10.0,
    biofit_lai_min: 0.2,
    biofit_lai_max: 11.0,
    biofit_suncos_min: 0.05,
    biofit_cfrac: 0.05_f32 as f64,
    biofit_min: 0.1,
    gc_v2_lu_fallback: 1.0e6,
    gc_v2_res_inf: 1.0e12,
    gc_v2_t_min_stom: 273.16,
    gc_v2_t_max_stom: 313.14,
    gc_v2_t_num_stom: 400.0,
    gc_v2_t0_stom: 273.15,
    gc_v2_t1_stom: 313.15,
    gc_v2_gfac_fallback: 100.0,
    mw_h2o_gc: 18.0e-3,
    gc_v2_rmes_henry_div: 3000.0,
    gc_v2_nonveg_stom: 1.0e5,
    gc_v2_o3_water_max: 999_999.0,
    gc_v2_rc_max: 9999.0,
};

impl Default for DryDepositionConstants {
    #[inline]
    fn default() -> Self {
        DEFAULT_DRYDEP_CONSTANTS
    }
}

impl DryDepositionConstants {
    /// Validate finiteness, positivity, and physical bounds of all dry-deposition constants.
    pub fn validate(&self) -> Result<()> {
        for (name, val) in [
            ("pprmax", self.pprmax),
            ("rsmax", self.rsmax),
            ("ppkarman", self.ppkarman),
            ("ppinvi", self.ppinvi),
            ("ppdimoh2o", self.ppdimoh2o),
            ("pprand", self.pprand),
            ("zlusw", self.zlusw),
            ("zgss_w", self.zgss_w),
            ("zeps2", self.zeps2),
            ("zdair", self.zdair),
            ("xm_air", self.xm_air),
            ("rad_air", self.rad_air),
            ("rad_gas", self.rad_gas),
            ("avogadro", self.avogadro),
            ("h_plus", self.h_plus),
            ("hno3_r_min", self.hno3_r_min),
            ("tcor_t_thresh", self.tcor_t_thresh),
            ("tcor_t_min", self.tcor_t_min),
            ("tcor_t_ref", self.tcor_t_ref),
            ("tcor_t_ref_gc_v2", self.tcor_t_ref_gc_v2),
            ("tcor_scale", self.tcor_scale),
            ("rad2deg_ddr", self.rad2deg_ddr),
            ("lat_trop_deg", self.lat_trop_deg),
            ("cunningham_a", self.cunningham_a),
            ("cunningham_b", self.cunningham_b),
            ("cunningham_c", self.cunningham_c),
            ("visc_ref", self.visc_ref),
            ("visc_suth", self.visc_suth),
            ("visc_t_ref", self.visc_t_ref),
            ("visc_num", self.visc_num),
            ("air_mol_mass", self.air_mol_mass),
            ("rebound_rho_min", self.rebound_rho_min),
            ("rebound_ustar_min", self.rebound_ustar_min),
            ("rebound_diam_min", self.rebound_diam_min),
            ("em20_eb_coeff", self.em20_eb_coeff),
            ("em20_eim_coeff", self.em20_eim_coeff),
            ("em20_eim_exp", self.em20_eim_exp),
            ("em20_ein_coeff", self.em20_ein_coeff),
            ("em20_ein_exp", self.em20_ein_exp),
            ("zhang01_ein_coeff", self.zhang01_ein_coeff),
            ("zhang01_eim_exp", self.zhang01_eim_exp),
            ("vdep_max_res_zh14", self.vdep_max_res_zh14),
            ("zh14_fine_diam_max", self.zh14_fine_diam_max),
            ("zh14_coarse_diam_max", self.zh14_coarse_diam_max),
            ("zh14_vds_min", self.zh14_vds_min),
            ("henry_t_ref", self.henry_t_ref),
            ("nh3_ka1_ref", self.nh3_ka1_ref),
            ("nh3_kw_ref", self.nh3_kw_ref),
            ("rmes_reactivity_coeff", self.rmes_reactivity_coeff),
            ("rmes_henry_coeff", self.rmes_henry_coeff),
            ("rlu_henry_coeff", self.rlu_henry_coeff),
            ("zluow_coeff", self.zluow_coeff),
            ("zluprod_henry_coeff", self.zluprod_henry_coeff),
            ("zdc_scale", self.zdc_scale),
            ("zdc_rad_num", self.zdc_rad_num),
            ("zdc_rad_offset", self.zdc_rad_offset),
            ("biofit_lai_min", self.biofit_lai_min),
            ("biofit_lai_max", self.biofit_lai_max),
            ("biofit_min", self.biofit_min),
            ("gc_v2_lu_fallback", self.gc_v2_lu_fallback),
            ("gc_v2_res_inf", self.gc_v2_res_inf),
            ("gc_v2_t_min_stom", self.gc_v2_t_min_stom),
            ("gc_v2_t_max_stom", self.gc_v2_t_max_stom),
            ("gc_v2_t_num_stom", self.gc_v2_t_num_stom),
            ("gc_v2_t0_stom", self.gc_v2_t0_stom),
            ("gc_v2_t1_stom", self.gc_v2_t1_stom),
            ("gc_v2_gfac_fallback", self.gc_v2_gfac_fallback),
            ("mw_h2o_gc", self.mw_h2o_gc),
            ("gc_v2_rmes_henry_div", self.gc_v2_rmes_henry_div),
            ("gc_v2_nonveg_stom", self.gc_v2_nonveg_stom),
            ("gc_v2_o3_water_max", self.gc_v2_o3_water_max),
            ("gc_v2_rc_max", self.gc_v2_rc_max),
        ] {
            if !val.is_finite() || val <= 0.0 {
                return Err(FullposError::InvalidArgument(format!(
                    "DryDepositionConstants.{name} must be finite and positive, got {val}"
                )));
            }
        }
        // `pwrc.clamp(1.0, max_cap)` requires both caps to be at least 1.0.
        for (name, val) in [
            ("gc_v2_o3_water_max", self.gc_v2_o3_water_max),
            ("gc_v2_rc_max", self.gc_v2_rc_max),
        ] {
            if val < 1.0 {
                return Err(FullposError::InvalidArgument(format!(
                    "DryDepositionConstants.{name} must be >= 1.0, got {val}"
                )));
            }
        }
        for (name, val) in [
            ("zh14_lai_exp_coeff", self.zh14_lai_exp_coeff),
            ("nh3_ka1_exp", self.nh3_ka1_exp),
            ("nh3_kw_exp", self.nh3_kw_exp),
        ] {
            if !val.is_finite() {
                return Err(FullposError::InvalidArgument(format!(
                    "DryDepositionConstants.{name} must be finite, got {val}"
                )));
            }
        }
        if self.zh14_fine_diam_max >= self.zh14_coarse_diam_max {
            return Err(FullposError::InvalidArgument(format!(
                "DryDepositionConstants.(zh14_fine_diam_max, zh14_coarse_diam_max) must satisfy fine < coarse, got ({}, {})",
                self.zh14_fine_diam_max, self.zh14_coarse_diam_max
            )));
        }
        if self.biofit_lai_min >= self.biofit_lai_max {
            return Err(FullposError::InvalidArgument(format!(
                "DryDepositionConstants.(biofit_lai_min, biofit_lai_max) must satisfy min < max, got ({}, {})",
                self.biofit_lai_min, self.biofit_lai_max
            )));
        }
        if self.gc_v2_t_min_stom >= self.gc_v2_t_max_stom
            || self.gc_v2_t0_stom >= self.gc_v2_t1_stom
        {
            return Err(FullposError::InvalidArgument(
                "DryDepositionConstants stomatal temperature bounds must satisfy min < max and t0 < t1"
                    .to_string(),
            ));
        }
        if !self.biofit_suncos_min.is_finite()
            || self.biofit_suncos_min <= 0.0
            || self.biofit_suncos_min > 1.0
        {
            return Err(FullposError::InvalidArgument(format!(
                "DryDepositionConstants.biofit_suncos_min must be in (0, 1], got {}",
                self.biofit_suncos_min
            )));
        }
        if !self.em20_eb_exp.is_finite() || self.em20_eb_exp >= 0.0 {
            return Err(FullposError::InvalidArgument(format!(
                "DryDepositionConstants.em20_eb_exp must be finite and negative, got {}",
                self.em20_eb_exp
            )));
        }
        if !self.dust_rebound_default.is_finite() || self.dust_rebound_default < 0.0 {
            return Err(FullposError::InvalidArgument(format!(
                "DryDepositionConstants.dust_rebound_default must be finite and non-negative, got {}",
                self.dust_rebound_default
            )));
        }
        for (name, val) in [
            ("min_tile_frac", self.min_tile_frac),
            ("wet_veg_thresh", self.wet_veg_thresh),
            ("biofit_cfrac", self.biofit_cfrac),
        ] {
            if !val.is_finite() || !(0.0..=1.0).contains(&val) {
                return Err(FullposError::InvalidArgument(format!(
                    "DryDepositionConstants.{name} must be finite and in [0, 1], got {val}"
                )));
            }
        }
        Ok(())
    }

    /// Return `true` when every field equals OpenIFS CY50R1 defaults bit-for-bit.
    #[inline]
    pub fn is_default(&self) -> bool {
        *self == DEFAULT_DRYDEP_CONSTANTS
    }
}

/// Plain resolved dry-deposition environment struct (zero monomorphization bloat).
#[derive(Debug, Clone, Copy)]
pub(crate) struct ResolvedDryDepEnv {
    pub g: f64,
    pub r_gas: f64,
    pub rkbol: f64,
    pub rpi: f64,
    pub c: DryDepositionConstants,
}

pub(crate) fn resolve_drydep_env(
    constants: Option<&ThermodynamicConstants>,
    drydep_constants: Option<&DryDepositionConstants>,
) -> Result<ResolvedDryDepEnv> {
    let (g, r_gas, rkbol, rpi) = match constants {
        Some(tc) => {
            let ct = resolve_custom_thermo(Some(tc))?;
            (ct.g(), R, RKBOL, RPI)
        }
        None => (RG, R, RKBOL, RPI),
    };
    let c = drydep_constants.copied().unwrap_or_default();
    c.validate()?;
    Ok(ResolvedDryDepEnv {
        g,
        r_gas,
        rkbol,
        rpi,
        c,
    })
}

// ---------------------------------------------------------------------------
// Shared static lookup tables (`DRYDEP_PAR`, `DRYDEP_PAR_GC`, Zhang01/14/EM20)
// ---------------------------------------------------------------------------

// Wesely (11 veg x 5 seasons) tables stored as [season_0..4][veg_0..10]
const ZRLU_WE: [[f64; 11]; 5] = [
    [
        9999.0, 2000.0, 2000.0, 2000.0, 2000.0, 2000.0, 9999.0, 9999.0, 2500.0, 2000.0, 4000.0,
    ],
    [
        9999.0, 9000.0, 9000.0, 9000.0, 4000.0, 8000.0, 9999.0, 9999.0, 9000.0, 9000.0, 9000.0,
    ],
    [
        9999.0, 9999.0, 9000.0, 9000.0, 4000.0, 8000.0, 9999.0, 9999.0, 9000.0, 9000.0, 9000.0,
    ],
    [
        9999.0, 9999.0, 9999.0, 9999.0, 6000.0, 9000.0, 9999.0, 9999.0, 9000.0, 9000.0, 9000.0,
    ],
    [
        9999.0, 4000.0, 4000.0, 4000.0, 2000.0, 3000.0, 9999.0, 9999.0, 4000.0, 4000.0, 8000.0,
    ],
];

const ZRAC_WE: [[f64; 11]; 5] = [
    [
        100.0, 200.0, 100.0, 2000.0, 2000.0, 2000.0, 0.0, 0.0, 300.0, 150.0, 200.0,
    ],
    [
        100.0, 150.0, 100.0, 1500.0, 2000.0, 1700.0, 0.0, 0.0, 200.0, 120.0, 140.0,
    ],
    [
        100.0, 10.0, 100.0, 1000.0, 2000.0, 1500.0, 0.0, 0.0, 100.0, 50.0, 120.0,
    ],
    [
        100.0, 10.0, 10.0, 1000.0, 2000.0, 1500.0, 0.0, 0.0, 50.0, 10.0, 50.0,
    ],
    [
        100.0, 50.0, 80.0, 1200.0, 2000.0, 1500.0, 0.0, 0.0, 200.0, 60.0, 120.0,
    ],
];

const ZRGSS_WE: [[f64; 11]; 5] = [
    [
        400.0, 150.0, 350.0, 500.0, 500.0, 100.0, 0.0, 1000.0, 0.0, 220.0, 400.0,
    ],
    [
        400.0, 200.0, 350.0, 500.0, 500.0, 100.0, 0.0, 1000.0, 0.0, 300.0, 400.0,
    ],
    [
        400.0, 150.0, 350.0, 500.0, 500.0, 200.0, 0.0, 1000.0, 0.0, 200.0, 400.0,
    ],
    [
        100.0, 100.0, 100.0, 100.0, 100.0, 100.0, 0.0, 1000.0, 100.0, 100.0, 50.0,
    ],
    [
        500.0, 150.0, 350.0, 500.0, 500.0, 200.0, 0.0, 1000.0, 0.0, 250.0, 400.0,
    ],
];

const ZRGSO_WE: [[f64; 11]; 5] = [
    [
        300.0, 150.0, 200.0, 200.0, 200.0, 300.0, 2000.0, 400.0, 1000.0, 180.0, 200.0,
    ],
    [
        300.0, 150.0, 200.0, 200.0, 200.0, 300.0, 2000.0, 400.0, 800.0, 180.0, 200.0,
    ],
    [
        300.0, 150.0, 200.0, 200.0, 200.0, 300.0, 2000.0, 400.0, 1000.0, 180.0, 200.0,
    ],
    [
        600.0, 3500.0, 3500.0, 3500.0, 3500.0, 3500.0, 2000.0, 400.0, 3500.0, 3500.0, 3500.0,
    ],
    [
        300.0, 150.0, 200.0, 200.0, 200.0, 300.0, 2000.0, 400.0, 1000.0, 180.0, 200.0,
    ],
];

const ZRCLS_WE: [[f64; 11]; 5] = [
    [
        9999.0, 2000.0, 2000.0, 2000.0, 2000.0, 2000.0, 9999.0, 9999.0, 2500.0, 2000.0, 4000.0,
    ],
    [
        9999.0, 9000.0, 9000.0, 9000.0, 2000.0, 4000.0, 9999.0, 9999.0, 9000.0, 9000.0, 9000.0,
    ],
    [
        9999.0, 9999.0, 9000.0, 9000.0, 3000.0, 6000.0, 9999.0, 9999.0, 9000.0, 9000.0, 9000.0,
    ],
    [
        9999.0, 9999.0, 9999.0, 9000.0, 200.0, 400.0, 9999.0, 9999.0, 9000.0, 9999.0, 9000.0,
    ],
    [
        9999.0, 4000.0, 4000.0, 4000.0, 2000.0, 3000.0, 9999.0, 9999.0, 4000.0, 4000.0, 8000.0,
    ],
];

const ZRCLO_WE: [[f64; 11]; 5] = [
    [
        9999.0, 1000.0, 1000.0, 1000.0, 1000.0, 1000.0, 9999.0, 9999.0, 1000.0, 1000.0, 1000.0,
    ],
    [
        9999.0, 400.0, 400.0, 400.0, 1000.0, 600.0, 9999.0, 9999.0, 400.0, 400.0, 400.0,
    ],
    [
        9999.0, 1000.0, 400.0, 400.0, 1000.0, 600.0, 9999.0, 9999.0, 800.0, 600.0, 600.0,
    ],
    [
        9999.0, 1000.0, 1000.0, 400.0, 1500.0, 600.0, 9999.0, 9999.0, 800.0, 1000.0, 800.0,
    ],
    [
        9999.0, 1000.0, 500.0, 500.0, 1500.0, 700.0, 9999.0, 9999.0, 600.0, 800.0, 800.0,
    ],
];

// GEOS-Chem shared 11-class lookup tables (`DRYDEP_PAR_GC`)
const IRLU_GC: [f64; 11] = [
    9999.0, 9000.0, 9000.0, 9000.0, 9000.0, 1000.0, 4000.0, 9999.0, 9000.0, 9999.0, 9999.0,
];
const IRAC_GC: [f64; 11] = [
    0.0, 2000.0, 2000.0, 200.0, 100.0, 2000.0, 0.0, 0.0, 300.0, 100.0, 0.0,
];
const IRGSS_GC: [f64; 11] = [
    100.0, 500.0, 500.0, 150.0, 350.0, 200.0, 340.0, 1000.0, 0.0, 400.0, 0.0,
];
const IRGSO_GC: [f64; 11] = [
    9999.0, 150.0, 150.0, 110.0, 150.0, 150.0, 260.0, 300.0, 750.0, 225.0, 2000.0,
];
const IRCLS_GC: [f64; 11] = [
    9999.0, 2000.0, 2000.0, 2000.0, 2000.0, 9999.0, 9999.0, 9999.0, 2500.0, 9999.0, 9999.0,
];
const IRCLO_GC: [f64; 11] = [
    1000.0, 1000.0, 1000.0, 1000.0, 1000.0, 9999.0, 9999.0, 9999.0, 1000.0, 9999.0, 9999.0,
];
const IRI_GC: [f64; 11] = [
    9999.0, 200.0, 400.0, 200.0, 200.0, 200.0, 200.0, 9999.0, 200.0, 9999.0, 9999.0,
];
const BALDOCCHI_COEFF: [f64; 20] = [
    -0.358_f32 as f64,
    3.02_f32 as f64,
    3.85_f32 as f64,
    -0.0978_f32 as f64,
    -3.66_f32 as f64,
    12.0_f32 as f64,
    0.252_f32 as f64,
    -7.8_f32 as f64,
    0.226_f32 as f64,
    0.274_f32 as f64,
    1.14_f32 as f64,
    -2.19_f32 as f64,
    0.261_f32 as f64,
    -4.62_f32 as f64,
    0.685_f32 as f64,
    -0.254_f32 as f64,
    4.37_f32 as f64,
    -0.266_f32 as f64,
    -0.159_f32 as f64,
    -0.20_f32 as f64,
];

const IVEG_GC_TYPES: [i32; 20] = [4, 5, 3, 3, 2, 6, 5, 8, 7, 4, 5, 1, 9, 11, 11, 5, 5, 2, 2, 9];

const ZYR_ZH: [f64; 15] = [
    0.56, 0.58, 0.56, 0.56, 0.56, 0.54, 0.54, 0.54, 0.54, 0.54, 0.54, 0.54, 0.5, 0.56, 0.56,
];
const ZALPHA_ZH: [f64; 15] = [
    1.0, 0.6, 1.1, 0.8, 0.8, 1.2, 1.2, 50.0, 50.0, 1.3, 2.0, 50.0, 100.0, 100.0, 1.5,
];
const ZCR_ZH: [[f64; 15]; 5] = [
    [
        8e-4, 2e-3, 8e-4, 2e-3, 2e-3, 8e-4, 8e-4, 8e-4, 8e-4, 4e-3, 4e-3, 4e-3, 4e-3, 4e-3, 4e-3,
    ],
    [
        8e-4, 2e-3, 8e-4, 2e-3, 2e-3, 8e-4, 8e-4, 8e-4, 8e-4, 4e-3, 4e-3, 4e-3, 4e-3, 4e-3, 4e-3,
    ],
    [
        8e-4, 2e-3, 2e-3, 4e-3, 2e-3, 2e-3, 8e-4, 8e-4, 8e-4, 4e-3, 4e-3, 4e-3, 4e-3, 4e-3, 4e-3,
    ],
    [
        8e-4, 2e-3, 2e-3, 4e-3, 2e-3, 2e-3, 8e-4, 8e-4, 8e-4, 4e-3, 4e-3, 4e-3, 4e-3, 4e-3, 4e-3,
    ],
    [
        8e-4, 2e-3, 8e-4, 2e-3, 2e-3, 8e-4, 8e-4, 8e-4, 8e-4, 4e-3, 4e-3, 4e-3, 4e-3, 4e-3, 4e-3,
    ],
];

const ZH14_ZA1: [f64; 5] = [3.4e-3, 4.3e-3, 4.8e-3, 5.4e-3, 6.9e-3];
const ZH14_ZB1: [f64; 15] = [
    2.6e-1, 3.9e-1, -1.6e-1, 1.6e-2, -5.3e-2, 6.7e-2, 5.6e-2, 7.5e-2, 7.1e-2, 9.9e-2, -1.2e-1,
    1.6e-2, 5.6e-2, -7.9e-2, -6.0e-2,
];
const ZH14_ZB2: [f64; 15] = [
    -1.3, -3.3, 1.5, 3.4e-1, 6.6e-1, 3.2e-2, 1.6e-1, 1.2e-1, 7.0e-3, -1.3e-2, 1.2, 3.4e-1, 1.6e-1,
    1.0, 1.0,
];
const ZH14_ZB3: [f64; 15] = [
    3.0, 8.8, 7.8e-1, 4.5e-1, 6.7e-1, 1.2e-1, 2.8e-1, 2.4e-1, 5.7e-2, 4.6e-2, 7.1e-1, 4.5e-1,
    2.8e-1, 6.6e-1, 6.5e-1,
];
const ZH14_ZD1: [f64; 15] = [
    -8.7e-1, -7.3, -9.8e-1, -2.2, -1.7, -1.3, -2.2, -2.1, -7.2e-1, -9.8e-2, -1.6, -2.2, -2.2, -2.0,
    -2.0,
];
const ZH14_ZD2: [f64; 15] = [
    -5.5, 4.6e1, 7.1e1, 3.9e1, 5.2e1, 1.3e1, 2.7e1, 2.4e1, 6.4, 2.1, 6.6e1, 3.9e1, 2.7e1, 6.3e1,
    6.2e1,
];
const ZH14_ZD3: [f64; 15] = [
    9.9e1, 9.4e1, -9.5, -6.7, -1.2e1, 5.3e-1, -2.7, -1.8, 1.4, 3.3, -1.7e1, -6.7, -2.7, -1.6e1,
    -1.5e1,
];
const ZH14_ZC1: [f64; 15] = [
    0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 4.8, 1.8, 7.4e-1, 5.1, 3.4,
];
const ZH14_ZC2: [f64; 15] = [
    0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -5.1, -2.0e-1, 1.7, -4.2, -2.4,
];
const ZH14_ZC3: [f64; 15] = [
    0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.8, -5.3e-1, 1.4, 9.9e-1, 3.4e-1,
];
const ZH14_ZF1: [f64; 15] = [
    0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 7.7, 6.2, 7.7e-1, 1.1e1, 7.9,
];
const ZH14_ZF2: [f64; 15] = [
    0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.5e1, -1.2e1, -1.4e1, 2.0e1, -1.5e1,
];
const ZH14_ZF3: [f64; 15] = [
    0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 7.8, 6.1e-1, 7.4, 1.1e1, 8.0,
];
const ZH14_LAIMAX: [f64; 15] = [
    0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 5.0, 5.0, 3.0, 2.0, 4.0,
];

// ---------------------------------------------------------------------------
// 3. `AER_VGRAV` (`diagnose_aerosol_gravitational_settling`)
// ---------------------------------------------------------------------------

#[inline(never)]
pub(crate) fn aer_vgrav_core(
    dp: f64,
    sigma: f64,
    dvisc: f64,
    mfpa: f64,
    rho_p: f64,
    env: &ResolvedDryDepEnv,
) -> f64 {
    if !dp.is_finite()
        || !sigma.is_finite()
        || !dvisc.is_finite()
        || !mfpa.is_finite()
        || !rho_p.is_finite()
        || dp <= 0.0
        || sigma <= 0.0
        || dvisc <= 0.0
        || mfpa < 0.0
        || rho_p < 0.0
    {
        return f64::NAN;
    }
    let c = &env.c;
    let zkng = 1.0
        + (2.0 * mfpa / dp)
            * (c.cunningham_a + c.cunningham_b * (-c.cunningham_c * dp / mfpa).exp());
    let zpref = rho_p * dp * dp * env.g / (18.0 * dvisc);
    zpref * zkng
}

/// Evaluate OpenIFS CY50R1 `AER_VGRAV` gravitational settling velocity [m s-1].
pub fn diagnose_aerosol_gravitational_settling_batch_with_constants<T: FullposFloat>(
    diameter: &[T],
    sigma: &[T],
    dvisc: &[T],
    mfpa: &[T],
    rho_p: &[T],
    moment: i32,
    constants: Option<&ThermodynamicConstants>,
    drydep_constants: Option<&DryDepositionConstants>,
) -> Result<Vec<T>> {
    if moment != 0 && moment != 3 {
        return Err(FullposError::InvalidArgument(format!(
            "moment (KIK) must be 0 or 3, got {moment}"
        )));
    }
    let n = diameter.len();
    verify_all_lens(
        &[
            ("sigma", sigma),
            ("dvisc", dvisc),
            ("mfpa", mfpa),
            ("rho_p", rho_p),
        ],
        n,
    )?;
    let env = resolve_drydep_env(constants, drydep_constants)?;
    let mut out = vec![T::ZERO; n];
    if n == 0 {
        return Ok(out);
    }
    eval_chunks_1d(&mut out, n, |start, tile| {
        for (offset, dst) in tile.iter_mut().enumerate() {
            let i = start + offset;
            let v = aer_vgrav_core(
                diameter[i].to_f64(),
                sigma[i].to_f64(),
                dvisc[i].to_f64(),
                mfpa[i].to_f64(),
                rho_p[i].to_f64(),
                &env,
            );
            *dst = T::from_f64(v);
        }
    });
    Ok(out)
}

// ---------------------------------------------------------------------------
// 4. `AER_DRYDEPVEL` / `AER_DRYDEPVELEM20` / `AER_DRYDEPVELZH14`
// ---------------------------------------------------------------------------

#[inline(never)]
fn air_visc_and_mfpa(pt: f64, prho: f64, env: &ResolvedDryDepEnv) -> (f64, f64) {
    let c = &env.c;
    let zvisc = c.visc_ref * (c.visc_num / (pt + c.visc_suth)) * (pt / c.visc_t_ref).sqrt().powi(3);
    let zvba = (8.0 * env.rkbol * pt).sqrt() / (env.rpi * c.air_mol_mass);
    let zmfpa = 2.0 * zvisc / (prho * zvba);
    (zvisc, zmfpa)
}

#[inline(never)]
fn aer_dcoff_core(dp: f64, pt: f64, zvisc: f64, env: &ResolvedDryDepEnv) -> f64 {
    env.rkbol * pt / (3.0 * env.rpi * zvisc * dp)
}

#[inline(never)]
fn aer_drydepvel_core(
    scheme: AerosolDryDepScheme,
    season_we: i32,
    veg_ifs: i32,
    veg_zh: i32,
    lai: f64,
    rho_p: f64,
    wetd: f64,
    sigma: f64,
    ustar: f64,
    pt: f64,
    rho_air: f64,
    dust_rebound: f64,
    env: &ResolvedDryDepEnv,
) -> Result<f64> {
    if !(1..=5).contains(&season_we) {
        return Err(FullposError::InvalidArgument(format!(
            "season_we must be in 1..=5, got {season_we}"
        )));
    }
    if !(1..=15).contains(&veg_zh) {
        return Err(FullposError::InvalidArgument(format!(
            "veg_zh must be in 1..=15, got {veg_zh}"
        )));
    }
    let s_idx = (season_we - 1) as usize;
    let z_idx = (veg_zh - 1) as usize;
    if scheme == AerosolDryDepScheme::Zhang14 && !(1..=20).contains(&veg_ifs) {
        return Err(FullposError::InvalidArgument(format!(
            "veg_ifs must be in 1..=20 for zhang14, got {veg_ifs}"
        )));
    }
    if !rho_p.is_finite()
        || !wetd.is_finite()
        || !sigma.is_finite()
        || !ustar.is_finite()
        || !pt.is_finite()
        || !rho_air.is_finite()
        || !lai.is_finite()
        || !dust_rebound.is_finite()
        || pt <= 0.0
        || rho_air <= 0.0
        || wetd <= 0.0
        || ustar <= 0.0
        || sigma <= 0.0
        || rho_p < 0.0
    {
        return Ok(f64::NAN);
    }

    let c = &env.c;
    let is_smooth = matches!(veg_zh, 8 | 9 | 12 | 13 | 14);
    let (zvisc, zmfpa) = air_visc_and_mfpa(pt, rho_air, env);
    let vgrav_rho = if scheme == AerosolDryDepScheme::Zhang14 {
        rho_air
    } else {
        rho_p
    };
    let zvgrav = aer_vgrav_core(wetd, sigma, zvisc, zmfpa, vgrav_rho, env);

    let zsn = if is_smooth {
        zvgrav * ustar * ustar / zvisc
    } else {
        zvgrav * ustar / (env.g * ZCR_ZH[s_idx][z_idx])
    };

    let mut zsr = match scheme {
        AerosolDryDepScheme::Zhang01 | AerosolDryDepScheme::Emerson20 => {
            let zdcoef = aer_dcoff_core(wetd, pt, zvisc, env);
            let zps = (zvisc / rho_air) / zdcoef;
            let (zeb, zeim, zein) = match scheme {
                AerosolDryDepScheme::Zhang01 => {
                    let eb = zps.powf(-ZYR_ZH[z_idx]);
                    let eim = (zsn / (ZALPHA_ZH[z_idx] + zsn)).powf(c.zhang01_eim_exp);
                    let ein = if is_smooth {
                        0.0
                    } else {
                        c.zhang01_ein_coeff * (wetd / ZCR_ZH[s_idx][z_idx]).powi(2)
                    };
                    (eb, eim, ein)
                }
                AerosolDryDepScheme::Emerson20 => {
                    let eb = c.em20_eb_coeff * zps.powf(c.em20_eb_exp);
                    let eim =
                        c.em20_eim_coeff * (zsn / (ZALPHA_ZH[z_idx] + zsn)).powf(c.em20_eim_exp);
                    let ein = if is_smooth {
                        0.0
                    } else {
                        c.em20_ein_coeff * (wetd / ZCR_ZH[s_idx][z_idx]).powf(c.em20_ein_exp)
                    };
                    (eb, eim, ein)
                }
                AerosolDryDepScheme::Zhang14 => unreachable!(),
            };
            1.0 / (3.0 * ustar * (zeb + zeim + zein))
        }
        AerosolDryDepScheme::Zhang14 => {
            let jland2: usize = match veg_ifs {
                12 | 3 | 6 | 4 | 5 | 9 | 8 | 18 | 19 | 11 => 1,
                16 | 17 | 7 => 2,
                2 | 1 | 10 | 13 | 20 => 3,
                15 | 14 => 4,
                _ => unreachable!(),
            };
            let jland: usize = match veg_ifs {
                14 | 15 => 0,
                8 | 9 | 12 | 11 => 1,
                3 => 2,
                6 | 18 | 19 => 3,
                4 | 17 => 10,
                5 => 11,
                1 => 14,
                7 => 13,
                2 | 10 | 16 => 7,
                13 | 20 => 8,
                _ => unreachable!(),
            };
            let zvds = if wetd < c.zh14_fine_diam_max {
                if jland >= 10 {
                    ZH14_ZA1[jland2]
                        * ustar
                        * (c.zh14_lai_exp_coeff * lai / ZH14_LAIMAX[jland])
                            .max(0.0)
                            .exp()
                } else {
                    ZH14_ZA1[jland2] * ustar
                }
            } else if wetd < c.zh14_coarse_diam_max {
                let base = ZH14_ZB1[jland] * ustar
                    + ZH14_ZB2[jland] * ustar * ustar
                    + ZH14_ZB3[jland] * ustar.powi(3);
                if jland >= 10 {
                    let zk1 = ZH14_ZC1[jland] * ustar
                        + ZH14_ZC2[jland] * ustar * ustar
                        + ZH14_ZC3[jland] * ustar.powi(3);
                    base * (zk1 * ((lai / ZH14_LAIMAX[jland]).min(1.0) - 1.0)).exp()
                } else {
                    base
                }
            } else {
                let base = ZH14_ZD1[jland] * ustar
                    + ZH14_ZD2[jland] * ustar * ustar
                    + ZH14_ZD3[jland] * ustar.powi(3);
                if jland >= 10 {
                    let zk1 = ZH14_ZF1[jland] * ustar
                        + ZH14_ZF2[jland] * ustar * ustar
                        + ZH14_ZF3[jland] * ustar.powi(3);
                    base * (zk1 * ((lai / ZH14_LAIMAX[jland]).min(1.0) - 1.0)).exp()
                } else {
                    base
                }
            };
            if zvds > c.zh14_vds_min {
                1.0 / zvds
            } else {
                c.vdep_max_res_zh14
            }
        }
    };

    let apply_rebound = match scheme {
        AerosolDryDepScheme::Zhang01 => {
            rho_air > c.rebound_rho_min
                && ustar > c.rebound_ustar_min
                && wetd >= c.rebound_diam_min
                && veg_zh < 13
        }
        AerosolDryDepScheme::Zhang14 => {
            rho_air > c.rebound_rho_min
                && ustar > c.rebound_ustar_min
                && wetd >= c.rebound_diam_min
                && veg_ifs != 14
                && veg_ifs != 15
        }
        AerosolDryDepScheme::Emerson20 => false,
    };
    if apply_rebound {
        let zrebound = (-dust_rebound * zsn.sqrt()).exp();
        zsr /= zrebound;
    }

    Ok(zsr)
}

/// Batch output of [`diagnose_aerosol_dry_deposition_velocity_batch_with_constants`].
#[derive(Debug, Clone, PartialEq)]
pub struct AerosolDryDepBatch<T: FullposFloat> {
    /// Aerosol surface resistance `PVRES` [s m-1].
    pub surface_resistance: Vec<T>,
    /// Aerosol dry deposition velocity `1 / (ra + PVRES)` [m s-1].
    pub deposition_velocity: Vec<T>,
}

/// Evaluate OpenIFS CY50R1 `AER_DRYDEPVEL` / `AER_DRYDEPVELEM20` / `AER_DRYDEPVELZH14`.
#[allow(clippy::too_many_arguments)]
pub fn diagnose_aerosol_dry_deposition_velocity_batch_with_constants<T: FullposFloat>(
    season_we: &[i32],
    veg_zh: &[i32],
    rho_p: &[T],
    wet_diameter: &[T],
    sigma: &[T],
    z0m: &[T],
    ustar: &[T],
    temperature: &[T],
    rho_air: &[T],
    veg_ifs: Option<&[i32]>,
    lai: Option<&[T]>,
    dust_rebound: Option<&[T]>,
    ra: Option<&[T]>,
    scheme: AerosolDryDepScheme,
    constants: Option<&ThermodynamicConstants>,
    drydep_constants: Option<&DryDepositionConstants>,
) -> Result<AerosolDryDepBatch<T>> {
    let n = rho_p.len();
    verify_len("season_we", season_we, n)?;
    verify_len("veg_zh", veg_zh, n)?;
    verify_all_lens(
        &[
            ("wet_diameter", wet_diameter),
            ("sigma", sigma),
            ("z0m", z0m),
            ("ustar", ustar),
            ("temperature", temperature),
            ("rho_air", rho_air),
        ],
        n,
    )?;
    if let Some(v) = veg_ifs {
        verify_len("veg_ifs", v, n)?;
    }
    for (name, opt) in [("lai", lai), ("dust_rebound", dust_rebound), ("ra", ra)] {
        if let Some(s) = opt {
            verify_len(name, s, n)?;
        }
    }

    if scheme == AerosolDryDepScheme::Zhang14 && veg_ifs.is_none() {
        return Err(FullposError::InvalidArgument(
            "veg_ifs is required when scheme is 'zhang14'".to_string(),
        ));
    }

    let env = resolve_drydep_env(constants, drydep_constants)?;
    let mut out = AerosolDryDepBatch {
        surface_resistance: vec![T::ZERO; n],
        deposition_velocity: vec![T::ZERO; n],
    };
    if n == 0 {
        return Ok(out);
    }
    for &s in season_we {
        if !(1..=5).contains(&s) {
            return Err(FullposError::InvalidArgument(format!(
                "season_we must be in 1..=5, got {s}"
            )));
        }
    }
    for &z in veg_zh {
        if !(1..=15).contains(&z) {
            return Err(FullposError::InvalidArgument(format!(
                "veg_zh must be in 1..=15, got {z}"
            )));
        }
    }
    if let Some(vi) = veg_ifs {
        if scheme == AerosolDryDepScheme::Zhang14 {
            for &v in vi {
                if !(1..=20).contains(&v) {
                    return Err(FullposError::InvalidArgument(format!(
                        "veg_ifs must be in 1..=20 for zhang14, got {v}"
                    )));
                }
            }
        }
    }

    eval_chunks_1d_pair(
        &mut out.surface_resistance,
        &mut out.deposition_velocity,
        n,
        |start, res_tile, vel_tile| {
            for (offset, (res_dst, vel_dst)) in
                res_tile.iter_mut().zip(vel_tile.iter_mut()).enumerate()
            {
                let i = start + offset;
                // A non-finite roughness length invalidates the whole point (both outputs).
                let pvres = if z0m[i].to_f64().is_finite() {
                    aer_drydepvel_core(
                        scheme,
                        season_we[i],
                        veg_ifs.map_or(1, |s| s[i]),
                        veg_zh[i],
                        lai.map_or(1.0, |s| s[i].to_f64()),
                        rho_p[i].to_f64(),
                        wet_diameter[i].to_f64(),
                        sigma[i].to_f64(),
                        ustar[i].to_f64(),
                        temperature[i].to_f64(),
                        rho_air[i].to_f64(),
                        dust_rebound.map_or(env.c.dust_rebound_default, |s| s[i].to_f64()),
                        &env,
                    )?
                } else {
                    f64::NAN
                };
                let ra_v = ra.map_or(0.0, |s| s[i].to_f64());
                let vdep = if !ra_v.is_finite() || !pvres.is_finite() {
                    f64::NAN
                } else {
                    1.0 / (ra_v + pvres)
                };
                *res_dst = T::from_f64(pvres);
                *vel_dst = T::from_f64(vdep);
            }
            Ok(())
        },
    )?;
    Ok(out)
}

// ---------------------------------------------------------------------------
// 5. `DDR_WE_SEASON` / `DDR_ZH_SEASON` / `DDR_ZH_SEASONONE`
// ---------------------------------------------------------------------------

#[inline(never)]
fn season_from_lat_month(
    scheme: DryDepSeasonScheme,
    month: i32,
    lat: f64,
    env: &ResolvedDryDepEnv,
) -> Result<i32> {
    let zlat3 = env.c.lat_trop_deg / env.c.rad2deg_ddr;
    let zlat4 = match scheme {
        // Upstream CY50R1 `ddr_zh_season.F90` line 77 defines `zlat4 = -30.0_JPRB` (without `/zd2r`),
        // whereas `ddr_we_season.F90` and `ddr_zh_seasonone.F90` divide by `zd2r`.
        DryDepSeasonScheme::Zhang | DryDepSeasonScheme::ZhangOne => -env.c.lat_trop_deg,
        DryDepSeasonScheme::Wesely => -env.c.lat_trop_deg / env.c.rad2deg_ddr,
    };
    let nh_season = match month {
        3..=5 => 5,
        6..=8 => 1,
        9..=11 => 2,
        12 | 1 | 2 => 3,
        _ => {
            return Err(FullposError::InvalidArgument(format!(
                "month must be in 1..=12, got {month}"
            )))
        }
    };
    let sh_season = match month {
        3..=5 => 2,
        6..=8 => 3,
        9..=11 => 5,
        12 | 1 | 2 => 1,
        _ => unreachable!(),
    };
    let s = if lat < zlat3 && lat > zlat4 {
        1
    } else if match scheme {
        DryDepSeasonScheme::Wesely => lat > zlat3,
        DryDepSeasonScheme::Zhang | DryDepSeasonScheme::ZhangOne => lat >= zlat3,
    } {
        nh_season
    } else if match scheme {
        DryDepSeasonScheme::Wesely => lat < zlat4,
        DryDepSeasonScheme::Zhang | DryDepSeasonScheme::ZhangOne => lat <= zlat4,
    } {
        sh_season
    } else {
        1
    };
    Ok(s)
}

#[inline(never)]
pub(crate) fn drydep_season_landuse_core(
    scheme: DryDepSeasonScheme,
    month: i32,
    lat: f64,
    tile: i32,
    veg_ifs: i32,
    env: &ResolvedDryDepEnv,
) -> Result<(i32, i32)> {
    if !lat.is_finite() {
        return Err(FullposError::InvalidArgument(
            "lat must be finite".to_string(),
        ));
    }
    let mut kseason = season_from_lat_month(scheme, month, lat, env)?;
    let kveg = match scheme {
        DryDepSeasonScheme::Wesely => match tile {
            1 | 9 | 0 => 7,
            2 => {
                kseason = 4;
                7
            }
            4 => match veg_ifs {
                1 | 10 => 2,
                2 | 7 | 16 | 17 => 3,
                9 => 11,
                11 => 8,
                13 | 20 => 9,
                _ => 10,
            },
            5 => {
                kseason = 4;
                8
            }
            6 => match veg_ifs {
                3 | 6 => 5,
                4 | 5 => 4,
                18 | 19 => 6,
                _ => 6,
            },
            7 => {
                kseason = 4;
                match veg_ifs {
                    3 | 6 => 5,
                    4 | 5 => 4,
                    18 | 19 => 6,
                    _ => 6,
                }
            }
            8 | 10 => 8,
            _ => 0,
        },
        DryDepSeasonScheme::Zhang | DryDepSeasonScheme::ZhangOne => match tile {
            1 | 0 => 14,
            9 => 13,
            2 => 12,
            3 => 11,
            4 => match veg_ifs {
                1 | 10 => 7,
                2 | 7 => 6,
                9 => 9,
                11 => 8,
                13 | 20 => 11,
                16 | 17 => 10,
                _ => 6,
            },
            5 => {
                kseason = 4;
                9
            }
            6 => match veg_ifs {
                3 => 1,
                4 => 3,
                5 => 4,
                6 => 2,
                18 => 5,
                19 => 10,
                _ => 5,
            },
            7 => {
                kseason = 4;
                match veg_ifs {
                    3 => 1,
                    4 => 3,
                    5 => 4,
                    6 => 2,
                    18 => 5,
                    19 => 10,
                    _ => 5,
                }
            }
            8 => 8,
            10 if scheme == DryDepSeasonScheme::Zhang => 8,
            _ => 0,
        },
    };
    Ok((kseason, kveg))
}

/// Batch output of [`diagnose_drydep_season_landuse_batch_with_constants`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DryDepSeasonLanduseBatch {
    pub season: Vec<i32>,
    pub veg_type: Vec<i32>,
}

/// Evaluate OpenIFS CY50R1 `DDR_WE_SEASON` / `DDR_ZH_SEASON` / `DDR_ZH_SEASONONE`.
pub fn diagnose_drydep_season_landuse_batch_with_constants<T: FullposFloat>(
    lat: &[T],
    tile: &[i32],
    veg_ifs: &[i32],
    month: i32,
    day: i32,
    scheme: DryDepSeasonScheme,
    drydep_constants: Option<&DryDepositionConstants>,
) -> Result<DryDepSeasonLanduseBatch> {
    if !(1..=12).contains(&month) {
        return Err(FullposError::InvalidArgument(format!(
            "month must be in 1..=12, got {month}"
        )));
    }
    if !(1..=31).contains(&day) {
        return Err(FullposError::InvalidArgument(format!(
            "day must be in 1..=31, got {day}"
        )));
    }
    let n = lat.len();
    verify_len("tile", tile, n)?;
    verify_len("veg_ifs", veg_ifs, n)?;
    let env = resolve_drydep_env(None, drydep_constants)?;
    let mut season = vec![0i32; n];
    let mut veg_type = vec![0i32; n];
    if n == 0 {
        return Ok(DryDepSeasonLanduseBatch { season, veg_type });
    }
    for v in lat {
        if !v.to_f64().is_finite() {
            return Err(FullposError::InvalidArgument(
                "lat must be finite".to_string(),
            ));
        }
    }
    for &t in tile {
        if !(0..=DRYDEP_N_TILES as i32).contains(&t) {
            return Err(invalid_tile_err("tile", t, 0));
        }
    }
    for &v in veg_ifs {
        if !(0..=DRYDEP_MAX_VEG_IFS as i32).contains(&v) {
            return Err(FullposError::InvalidArgument(format!(
                "veg_ifs must be in 0..={DRYDEP_MAX_VEG_IFS}, got {v}"
            )));
        }
    }
    eval_chunks_1d_pair(&mut season, &mut veg_type, n, |start, s_tile, v_tile| {
        for (offset, (s_dst, v_dst)) in s_tile.iter_mut().zip(v_tile.iter_mut()).enumerate() {
            let i = start + offset;
            let (s, v) = drydep_season_landuse_core(
                scheme,
                month,
                lat[i].to_f64(),
                tile[i],
                veg_ifs[i],
                &env,
            )?;
            *s_dst = s;
            *v_dst = v;
        }
        Ok(())
    })?;
    Ok(DryDepSeasonLanduseBatch { season, veg_type })
}

// ---------------------------------------------------------------------------
// 6. `DDR_LAMINAR_RES` / `DDR_LAMINAR_RES_GC`
// ---------------------------------------------------------------------------

#[inline(never)]
fn diff_gas_gc(
    pts: f64,
    press: f64,
    pxm: f64,
    r_gas: f64,
    pi: f64,
    c: &DryDepositionConstants,
) -> f64 {
    let zairden = (press * c.avogadro) / (r_gas * pts);
    let zdiam = c.rad_gas + c.rad_air;
    let zz = pxm / c.xm_air;
    let zfrpath = 1.0 / (pi * (1.0 + zz).sqrt() * zairden * zdiam * zdiam);
    let zspeed = (8.0 * r_gas * pts / (pi * pxm)).sqrt();
    (3.0 * pi / 32.0) * (1.0 + zz) * zfrpath * zspeed
}

#[inline(never)]
pub(crate) fn laminar_res_core(
    scheme: LaminarResScheme,
    ustar: f64,
    diffusivity_ratio: f64,
    pts: f64,
    pressure: f64,
    molar_mass: f64,
    env: &ResolvedDryDepEnv,
) -> f64 {
    let c = &env.c;
    let rb = match scheme {
        LaminarResScheme::Wesely => {
            if !ustar.is_finite()
                || !diffusivity_ratio.is_finite()
                || ustar <= 0.0
                || diffusivity_ratio < 0.0
            {
                return f64::NAN;
            }
            (2.0 / (c.ppkarman * ustar))
                * (c.ppinvi * diffusivity_ratio / (c.ppdimoh2o * c.pprand)).powf(2.0 / 3.0)
        }
        LaminarResScheme::GeosChem => {
            if !ustar.is_finite()
                || !pts.is_finite()
                || !pressure.is_finite()
                || !molar_mass.is_finite()
                || ustar <= 0.0
                || pts <= 0.0
                || pressure <= 0.0
                || molar_mass <= 0.0
            {
                return f64::NAN;
            }
            let zdiff_g = diff_gas_gc(pts, pressure, molar_mass, env.r_gas, env.rpi, c);
            (2.0 / (c.ppkarman * ustar)) * (c.zdair / zdiff_g).powf(2.0 / 3.0)
        }
    };
    rb.min(c.pprmax)
}

/// Evaluate OpenIFS CY50R1 `DDR_LAMINAR_RES` or `DDR_LAMINAR_RES_GC` [s m-1].
pub fn diagnose_drydep_laminar_resistance_batch_with_constants<T: FullposFloat>(
    ustar: &[T],
    diffusivity_ratio: &[T],
    ts: Option<&[T]>,
    pressure: Option<&[T]>,
    molar_mass: Option<&[T]>,
    scheme: LaminarResScheme,
    constants: Option<&ThermodynamicConstants>,
    drydep_constants: Option<&DryDepositionConstants>,
) -> Result<Vec<T>> {
    let n = ustar.len();
    verify_len("diffusivity_ratio", diffusivity_ratio, n)?;
    if scheme == LaminarResScheme::GeosChem
        && (ts.is_none() || pressure.is_none() || molar_mass.is_none())
    {
        return Err(FullposError::InvalidArgument(
            "geos_chem laminar resistance requires ts, pressure, and molar_mass".to_string(),
        ));
    }
    for (name, opt) in [
        ("ts", ts),
        ("pressure", pressure),
        ("molar_mass", molar_mass),
    ] {
        if let Some(s) = opt {
            verify_len(name, s, n)?;
        }
    }
    let env = resolve_drydep_env(constants, drydep_constants)?;
    let mut out = vec![T::ZERO; n];
    if n == 0 {
        return Ok(out);
    }
    eval_chunks_1d(&mut out, n, |start, tile| {
        for (offset, dst) in tile.iter_mut().enumerate() {
            let i = start + offset;
            let v = laminar_res_core(
                scheme,
                ustar[i].to_f64(),
                diffusivity_ratio[i].to_f64(),
                ts.map_or(288.0, |s| s[i].to_f64()),
                pressure.map_or(101_325.0, |s| s[i].to_f64()),
                molar_mass.map_or(0.048, |s| s[i].to_f64()),
                &env,
            );
            *dst = T::from_f64(v);
        }
    });
    Ok(out)
}

// ---------------------------------------------------------------------------
// 7. `DDR_SURF_RES1` / `DDR_SURF_RES_GC` / `DDR_SURF_RES_GC_V2`
// ---------------------------------------------------------------------------

#[inline(never)]
fn compute_henry_effective(
    species: &str,
    pts: f64,
    henry: f64,
    henry_exp: f64,
    c: &DryDepositionConstants,
) -> f64 {
    let mut zhenry = henry * (henry_exp * (1.0 / pts - 1.0 / c.henry_t_ref)).exp();
    if species == "NH3" {
        let ztr = 1.0 / pts - 1.0 / c.henry_t_ref;
        let zka1 = c.nh3_ka1_ref * (c.nh3_ka1_exp * ztr).exp();
        let zkw = c.nh3_kw_ref * (c.nh3_kw_exp * ztr).exp();
        zhenry *= 1.0 + zka1 * c.h_plus / zkw;
    }
    zhenry
}

#[inline(never)]
fn combine_wesely_veg_resistance(
    species: &str,
    prsto: f64,
    pfrso: f64,
    zhenry: f64,
    pxdimo: f64,
    pxcf0: f64,
    ztcor: f64,
    zlu: f64,
    zclo: f64,
    zcls: f64,
    zac: f64,
    zgso: f64,
    mut zgss: f64,
    llwetveg: bool,
    c: &DryDepositionConstants,
) -> f64 {
    let zluow = c.zluow_coeff * zlu + ztcor;
    let zgssw = c.zgss_w + ztcor;

    let mut zwrcveg =
        prsto * pxdimo + 1.0 / (c.rmes_reactivity_coeff * pxcf0 + c.rmes_henry_coeff * zhenry);
    zwrcveg = 1.0 / zwrcveg;

    let zludry = zlu / (pxcf0 + c.rlu_henry_coeff * zhenry) + ztcor;
    if llwetveg {
        match species {
            "O3" | "O3S" | "OX" => zwrcveg += 1.0 / zluow,
            "SO2" => zwrcveg += 1.0 / c.zlusw,
            _ => {
                let zluprod =
                    1.0 / (1.0 / (3.0 * zludry) + c.zluprod_henry_coeff * zhenry + pxcf0 / zluow);
                zwrcveg += 1.0 / zluprod;
            }
        }
    } else {
        zwrcveg += 1.0 / zludry;
    }

    let zdc = c.zdc_scale * (1.0 + c.zdc_rad_num / (pfrso + c.zdc_rad_offset));
    match species {
        "O3" | "O3S" | "OX" => zwrcveg += 1.0 / (zclo + zdc),
        "SO2" => zwrcveg += 1.0 / (zcls + zdc),
        _ => {
            let zclx = 1.0 / (c.rlu_henry_coeff * zhenry / zcls + pxcf0 / zclo);
            zwrcveg += 1.0 / (zdc + zclx);
        }
    }

    if llwetveg {
        zgss = zgssw;
    }
    match species {
        "O3" | "O3S" | "OX" => zwrcveg += 1.0 / (zgso + zac),
        "SO2" => zwrcveg += 1.0 / (zgss + zac),
        _ => {
            let zgsx = 1.0 / (c.rlu_henry_coeff * zhenry / zgss + pxcf0 / zgso);
            zwrcveg += 1.0 / (zac + zgsx);
        }
    }
    1.0 / zwrcveg
}

#[inline(never)]
fn nonveg_surface_resistance(
    species: &str,
    zhenry: f64,
    pxcf0: f64,
    zgss: f64,
    zgso: f64,
    c: &DryDepositionConstants,
) -> f64 {
    match species {
        "O3" | "O3S" | "OX" => zgso,
        "SO2" => zgss,
        _ => {
            let v = 1.0 / (c.rlu_henry_coeff * zhenry / zgss + pxcf0 / zgso);
            if v.is_nan() {
                f64::NAN
            } else {
                v.min(c.pprmax)
            }
        }
    }
}

#[inline(never)]
fn bio_fit_gc(lai: f64, cos_sza: f64, c: &DryDepositionConstants) -> f64 {
    let zlai = lai.clamp(c.biofit_lai_min, c.biofit_lai_max) / c.biofit_lai_max;
    let zsuncos = cos_sza.clamp(c.biofit_suncos_min, 1.0);
    let zcfrac = c.biofit_cfrac;
    let zterm = [1.0, zlai, zsuncos, zcfrac];
    let mut sum = 0.0_f64;
    let mut ik = 0usize;
    for ik3 in 0..4 {
        for ik2 in ik3..4 {
            for ik1 in ik2..4 {
                sum += BALDOCCHI_COEFF[ik] * zterm[ik1] * zterm[ik2] * zterm[ik3];
                ik += 1;
            }
        }
    }
    sum.max(c.biofit_min)
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn surf_res_core(
    scheme: SurfResScheme,
    kchem_drydep: i32,
    species: &str,
    pts: f64,
    pfrso: f64,
    prsto: f64,
    tile: i32,
    tile_nowet: i32,
    season_we: i32,
    veg_type: i32,
    lai: f64,
    henry: f64,
    henry_exp: f64,
    diffusivity_ratio: f64,
    reactivity: f64,
    cos_sza: f64,
    molar_mass: f64,
    pressure: f64,
    env: &ResolvedDryDepEnv,
) -> Result<f64> {
    if !pts.is_finite()
        || !pfrso.is_finite()
        || !prsto.is_finite()
        || !lai.is_finite()
        || !henry.is_finite()
        || !henry_exp.is_finite()
        || !diffusivity_ratio.is_finite()
        || !reactivity.is_finite()
        || !cos_sza.is_finite()
        || !molar_mass.is_finite()
        || !pressure.is_finite()
        || pts <= 0.0
    {
        return Ok(f64::NAN);
    }
    let c = &env.c;
    let sp = species.trim();

    if scheme == SurfResScheme::Wesely && !(1..=5).contains(&season_we) {
        return Err(FullposError::InvalidArgument(format!(
            "season_we must be in 1..=5 for wesely, got {season_we}"
        )));
    }
    if !(1..=11).contains(&veg_type) {
        return Err(FullposError::InvalidArgument(format!(
            "veg_type must be in 1..=11, got {veg_type}"
        )));
    }
    let v_idx = (veg_type - 1) as usize;

    if scheme == SurfResScheme::GeosChemV2 {
        if kchem_drydep != 3 && kchem_drydep != 4 {
            return Err(FullposError::InvalidArgument(format!(
                "kchem_drydep must be 3 or 4 for geos_chem_v2, got {kchem_drydep}"
            )));
        }
        if sp == "HNO3" || sp == "H2O2" {
            return Ok(c.hno3_r_min);
        }
        if pressure <= 0.0 || molar_mass <= 0.0 {
            return Ok(f64::NAN);
        }
        let zts = pts.max(c.tcor_t_min);
        let ztcor = c.tcor_scale * (-zts + c.tcor_t_ref_gc_v2).exp();
        let zhenry = compute_henry_effective(sp, pts, henry, henry_exp, c);

        let ikveg_we = if matches!(tile, 2 | 5 | 7) {
            1
        } else {
            veg_type
        };
        let k_idx = (ikveg_we - 1) as usize;

        let zlu = if IRLU_GC[k_idx] >= c.gc_v2_rc_max || lai <= 0.0 {
            c.gc_v2_lu_fallback
        } else {
            let zlu0 = IRLU_GC[k_idx] / lai;
            (zlu0 + ztcor).min(2.0 * zlu0)
        };
        let mut zac = IRAC_GC[k_idx].max(1.0);
        if zac >= c.gc_v2_rc_max {
            zac = c.gc_v2_res_inf;
        }
        let mut zgss = IRGSS_GC[k_idx].max(1.0);
        zgss = (zgss + ztcor).min(2.0 * zgss);
        if zgss >= c.gc_v2_rc_max {
            zgss = c.gc_v2_res_inf;
        }
        let mut zgso = IRGSO_GC[k_idx].max(1.0);
        zgso = (zgso + ztcor).min(2.0 * zgso);
        if zgso >= c.gc_v2_rc_max {
            zgso = c.gc_v2_res_inf;
        }
        let mut zcls = IRCLS_GC[k_idx];
        zcls = (zcls + ztcor).min(2.0 * zcls);
        if zcls >= c.gc_v2_rc_max {
            zcls = c.gc_v2_res_inf;
        }
        let mut zclo = IRCLO_GC[k_idx];
        zclo = (zclo + ztcor).min(2.0 * zclo);
        if zclo >= c.gc_v2_rc_max {
            zclo = c.gc_v2_res_inf;
        }

        let zixx = if kchem_drydep == 3 {
            let mut zi = IRI_GC[k_idx];
            if zi >= c.gc_v2_rc_max {
                zi = c.gc_v2_res_inf;
            } else {
                let zgfact = if pts > c.gc_v2_t_min_stom && pts < c.gc_v2_t_max_stom {
                    c.gc_v2_t_num_stom / (pts - c.gc_v2_t0_stom) / (c.gc_v2_t1_stom - pts)
                } else {
                    c.gc_v2_gfac_fallback
                };
                let zgfaci = if pfrso > 0.0 && lai > 0.0 {
                    1.0 / bio_fit_gc(lai, cos_sza, c)
                } else {
                    c.gc_v2_gfac_fallback
                };
                zi *= zgfact * zgfaci;
            }
            let diff_h2o = diff_gas_gc(pts, pressure, c.mw_h2o_gc, env.r_gas, env.rpi, c);
            let diff_x = diff_gas_gc(pts, pressure, molar_mass, env.r_gas, env.rpi, c);
            zi * diff_h2o / diff_x
                + 1.0 / (zhenry / c.gc_v2_rmes_henry_div + c.rmes_reactivity_coeff * reactivity)
        } else if matches!(tile_nowet, 4 | 6 | 7) {
            prsto * diffusivity_ratio
                + 1.0 / (c.rmes_reactivity_coeff * reactivity + c.rmes_henry_coeff * zhenry)
        } else {
            c.gc_v2_nonveg_stom
        };

        let zdc = c.zdc_scale * (1.0 + c.zdc_rad_num / (pfrso + c.zdc_rad_offset));
        let zluxx = if zlu < c.gc_v2_rc_max {
            zlu / (zhenry * c.rlu_henry_coeff + reactivity)
        } else {
            c.gc_v2_res_inf
        };
        let zgsx = 1.0 / (zhenry * c.rlu_henry_coeff / zgss + reactivity / zgso);
        let zclx = 1.0 / (zhenry * c.rlu_henry_coeff / zcls + reactivity / zclo);
        let pwrc = 1.0 / (1.0 / zixx + 1.0 / zluxx + 1.0 / (zac + zgsx) + 1.0 / (zdc + zclx));
        let max_cap = if sp == "O3" && ikveg_we == 11 {
            c.gc_v2_o3_water_max
        } else {
            c.gc_v2_rc_max
        };
        return Ok(if pwrc.is_nan() {
            f64::NAN
        } else {
            clamp_nan(pwrc, 1.0, max_cap)
        });
    }

    // `Wesely` (`ddr_surf_res1`) & `GeosChem` (`ddr_surf_res_gc`)
    if sp == "HNO3" || sp == "H2O2" {
        let mut ztcor = 0.0;
        if pts < c.tcor_t_thresh && matches!(tile, 2 | 4 | 5 | 6 | 7 | 8 | 10) {
            let zts = pts.max(c.tcor_t_min);
            ztcor = c.pprmax.min(c.tcor_scale * (-zts + c.tcor_t_ref).exp());
        }
        return Ok(c.hno3_r_min.max(ztcor));
    }

    let ztcor = if pts < c.tcor_t_thresh {
        let zts = pts.max(c.tcor_t_min);
        c.pprmax.min(c.tcor_scale * (-zts + c.tcor_t_ref).exp())
    } else {
        0.0
    };
    let zhenry = compute_henry_effective(sp, pts, henry, henry_exp, c);
    let mut itile = tile;
    let mut llwetveg = false;
    if itile == 3 && (tile_nowet == 4 || tile_nowet == 6) {
        itile = tile_nowet;
        llwetveg = true;
    }

    let pwrc = match scheme {
        SurfResScheme::Wesely => {
            let s_idx = (season_we - 1) as usize;
            match itile {
                1 | 9 => nonveg_surface_resistance(
                    sp,
                    zhenry,
                    reactivity,
                    ZRGSS_WE[s_idx][6].max(c.zeps2),
                    ZRGSO_WE[s_idx][6].max(c.zeps2),
                    c,
                ),
                3 => nonveg_surface_resistance(
                    sp,
                    zhenry,
                    reactivity,
                    c.zgss_w,
                    ZRGSO_WE[s_idx][8].max(c.zeps2) + ztcor,
                    c,
                ),
                2 | 5 | 7 | 8 | 10 => nonveg_surface_resistance(
                    sp,
                    zhenry,
                    reactivity,
                    ZRGSS_WE[s_idx][7].max(c.zeps2) + ztcor,
                    ZRGSO_WE[s_idx][7].max(c.zeps2) + ztcor,
                    c,
                ),
                4 | 6 => combine_wesely_veg_resistance(
                    sp,
                    prsto,
                    pfrso,
                    zhenry,
                    diffusivity_ratio,
                    reactivity,
                    ztcor,
                    ZRLU_WE[s_idx][v_idx].max(c.zeps2),
                    ZRCLO_WE[s_idx][v_idx].max(c.zeps2) + ztcor,
                    ZRCLS_WE[s_idx][v_idx].max(c.zeps2) + ztcor,
                    ZRAC_WE[s_idx][v_idx].max(c.zeps2),
                    ZRGSO_WE[s_idx][v_idx].max(c.zeps2) + ztcor,
                    ZRGSS_WE[s_idx][v_idx].max(c.zeps2) + ztcor,
                    llwetveg,
                    c,
                ),
                _ => return Err(invalid_tile_err("tile", itile, 1)),
            }
        }
        SurfResScheme::GeosChem => match itile {
            1 | 9 => nonveg_surface_resistance(
                sp,
                zhenry,
                reactivity,
                IRGSS_GC[10].max(c.zeps2),
                IRGSO_GC[10].max(c.zeps2),
                c,
            ),
            3 => nonveg_surface_resistance(
                sp,
                zhenry,
                reactivity,
                c.zgss_w,
                IRGSO_GC[8].max(c.zeps2) + ztcor,
                c,
            ),
            2 | 5 | 7 | 8 | 10 => nonveg_surface_resistance(
                sp,
                zhenry,
                reactivity,
                IRGSS_GC[7] + ztcor,
                IRGSO_GC[7] + ztcor,
                c,
            ),
            4 | 6 => {
                let mut zlu = IRLU_GC[v_idx].max(c.zeps2);
                if lai <= 0.0 {
                    zlu = c.gc_v2_lu_fallback;
                } else {
                    zlu /= lai;
                }
                combine_wesely_veg_resistance(
                    sp,
                    prsto,
                    pfrso,
                    zhenry,
                    diffusivity_ratio,
                    reactivity,
                    ztcor,
                    zlu,
                    IRCLO_GC[v_idx].max(c.zeps2) + ztcor,
                    IRCLS_GC[v_idx].max(c.zeps2) + ztcor,
                    IRAC_GC[v_idx].max(c.zeps2),
                    IRGSO_GC[v_idx].max(c.zeps2) + ztcor,
                    IRGSS_GC[v_idx].max(c.zeps2) + ztcor,
                    llwetveg,
                    c,
                )
            }
            _ => return Err(invalid_tile_err("tile", itile, 1)),
        },
        SurfResScheme::GeosChemV2 => unreachable!(),
    };
    Ok(if pwrc.is_nan() {
        f64::NAN
    } else {
        pwrc.min(c.pprmax)
    })
}

/// Evaluate OpenIFS CY50R1 `DDR_SURF_RES1`, `DDR_SURF_RES_GC`, or `DDR_SURF_RES_GC_V2` [s m-1].
#[allow(clippy::too_many_arguments)]
pub fn diagnose_drydep_surface_resistance_batch_with_constants<T: FullposFloat>(
    ts: &[T],
    solar_rad: &[T],
    rsto: &[T],
    tile: &[i32],
    tile_nowet: &[i32],
    veg_type: &[i32],
    species: &str,
    henry: f64,
    henry_exp: f64,
    diffusivity_ratio: f64,
    reactivity: f64,
    season_we: Option<&[i32]>,
    lai: Option<&[T]>,
    cos_sza: Option<&[T]>,
    molar_mass: f64,
    pressure: Option<&[T]>,
    kchem_drydep: i32,
    scheme: SurfResScheme,
    constants: Option<&ThermodynamicConstants>,
    drydep_constants: Option<&DryDepositionConstants>,
) -> Result<Vec<T>> {
    let n = ts.len();
    verify_all_lens(&[("solar_rad", solar_rad), ("rsto", rsto)], n)?;
    verify_len("tile", tile, n)?;
    verify_len("tile_nowet", tile_nowet, n)?;
    verify_len("veg_type", veg_type, n)?;
    if let Some(s) = season_we {
        verify_len("season_we", s, n)?;
    }
    for (name, opt) in [("lai", lai), ("cos_sza", cos_sza), ("pressure", pressure)] {
        if let Some(s) = opt {
            verify_len(name, s, n)?;
        }
    }
    if scheme == SurfResScheme::GeosChemV2 {
        if kchem_drydep != 3 && kchem_drydep != 4 {
            return Err(FullposError::InvalidArgument(format!(
                "kchem_drydep must be 3 or 4 for geos_chem_v2, got {kchem_drydep}"
            )));
        }
        if kchem_drydep == 3 && (cos_sza.is_none() || pressure.is_none()) {
            return Err(FullposError::InvalidArgument(
                "geos_chem_v2 with kchem_drydep=3 requires cos_sza and pressure".to_string(),
            ));
        }
    }
    let env = resolve_drydep_env(constants, drydep_constants)?;
    let mut out = vec![T::ZERO; n];
    if n == 0 {
        return Ok(out);
    }
    for &v in veg_type {
        if !(1..=11).contains(&v) {
            return Err(FullposError::InvalidArgument(format!(
                "veg_type must be in 1..=11, got {v}"
            )));
        }
    }
    if scheme == SurfResScheme::Wesely {
        if let Some(sw) = season_we {
            for &s in sw {
                if !(1..=5).contains(&s) {
                    return Err(FullposError::InvalidArgument(format!(
                        "season_we must be in 1..=5 for wesely, got {s}"
                    )));
                }
            }
        }
    }

    for (name, arr) in [("tile", tile), ("tile_nowet", tile_nowet)] {
        for &t in arr {
            if !(1..=DRYDEP_N_TILES as i32).contains(&t) {
                return Err(invalid_tile_err(name, t, 1));
            }
        }
    }

    try_eval_chunks_1d(&mut out, n, |start, out_tile| {
        for (offset, dst) in out_tile.iter_mut().enumerate() {
            let i = start + offset;
            let rc = surf_res_core(
                scheme,
                kchem_drydep,
                species,
                ts[i].to_f64(),
                solar_rad[i].to_f64(),
                rsto[i].to_f64(),
                tile[i],
                tile_nowet[i],
                season_we.map_or(1, |s| s[i]),
                veg_type[i],
                lai.map_or(1.0, |s| s[i].to_f64()),
                henry,
                henry_exp,
                diffusivity_ratio,
                reactivity,
                cos_sza.map_or(0.5, |s| s[i].to_f64()),
                molar_mass,
                pressure.map_or(101_325.0, |s| s[i].to_f64()),
                &env,
            )?;
            *dst = T::from_f64(rc);
        }
        Ok(())
    })?;
    Ok(out)
}

// ---------------------------------------------------------------------------
// 8. `DEPVEL_WSL` / `DEPVEL_GC` (`diagnose_gas_dry_deposition_velocity`)
// ---------------------------------------------------------------------------

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn depvel_wsl_col(
    pfrti: &[f64],
    lat: f64,
    pcvl: f64,
    pcvh: f64,
    ktvl: i32,
    ktvh: i32,
    pcrl: f64,
    pcrh: f64,
    pcrhs: f64,
    pts: f64,
    pfrso: f64,
    pkclev: f64,
    pustar: f64,
    month: i32,
    species: &str,
    henry: f64,
    henry_exp: f64,
    diffusivity_ratio: f64,
    reactivity: f64,
    env: &ResolvedDryDepEnv,
) -> Result<f64> {
    if pfrti.iter().any(|v| !v.is_finite())
        || !lat.is_finite()
        || !pcvl.is_finite()
        || !pcvh.is_finite()
        || !pcrl.is_finite()
        || !pcrh.is_finite()
        || !pcrhs.is_finite()
        || !pts.is_finite()
        || !pfrso.is_finite()
        || !pkclev.is_finite()
        || !pustar.is_finite()
        || !henry.is_finite()
        || !henry_exp.is_finite()
        || !diffusivity_ratio.is_finite()
        || !reactivity.is_finite()
        || pkclev <= 0.0
        || pustar <= 0.0
        || pts <= 0.0
    {
        return Ok(f64::NAN);
    }
    let c = &env.c;
    // Dominant tile (1-based, first max matching Fortran MAXLOC)
    let mut best_idx = 1i32;
    let mut best_val = f64::NEG_INFINITY;
    for (idx0, &frac) in pfrti.iter().enumerate() {
        if frac > best_val {
            best_val = frac;
            best_idx = (idx0 + 1) as i32;
        }
    }
    let idomtile_org = best_idx;
    let mut idomtile = idomtile_org;
    let zveg0 = pcvl + pcvh;
    if idomtile_org == 3 {
        if zveg0 < c.wet_veg_thresh {
            idomtile = 8;
        } else {
            idomtile = if pcvl <= pcvh { 6 } else { 4 };
        }
    }
    let ivegi = match idomtile {
        1 | 9 | 0 => 15,
        2 => 12,
        6 | 7 => ktvh,
        4 => ktvl,
        8 | 10 | 5 => 8,
        _ => 15,
    };

    let (iseason_we, iveg_we) =
        drydep_season_landuse_core(DryDepSeasonScheme::Wesely, month, lat, idomtile, ivegi, env)?;
    let zraero = (1.0 / pkclev).min(c.pprmax);
    let mut zrsto1 = match idomtile {
        4 => pcrl,
        6 => pcrh,
        7 => pcrhs,
        _ => 0.0,
    };
    zrsto1 = zrsto1.min(c.rsmax);

    let zwrb = laminar_res_core(
        LaminarResScheme::Wesely,
        pustar,
        diffusivity_ratio,
        pts,
        101_325.0,
        0.048,
        env,
    );
    let zwrc = surf_res_core(
        SurfResScheme::Wesely,
        1,
        species,
        pts,
        pfrso,
        zrsto1,
        idomtile_org,
        idomtile,
        iseason_we,
        iveg_we,
        0.0,
        henry,
        henry_exp,
        diffusivity_ratio,
        reactivity,
        0.5,
        0.048,
        101_325.0,
        env,
    )?;
    Ok(1.0 / (zraero + zwrb + zwrc))
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn depvel_gc_col(
    pfrti: &[f64],
    pcvl: f64,
    pcvh: f64,
    plail: f64,
    plaih: f64,
    ktvl: i32,
    ktvh: i32,
    pcrl: f64,
    pcrh: f64,
    pcrhs: f64,
    pts: f64,
    pfrso: f64,
    pkclev: f64,
    pustar: f64,
    pressure: f64,
    cos_sza: f64,
    kchem_drydep: i32,
    species: &str,
    henry: f64,
    henry_exp: f64,
    diffusivity_ratio: f64,
    reactivity: f64,
    molar_mass: f64,
    env: &ResolvedDryDepEnv,
) -> Result<f64> {
    if pfrti.iter().any(|v| !v.is_finite())
        || !pcvl.is_finite()
        || !pcvh.is_finite()
        || !plail.is_finite()
        || !plaih.is_finite()
        || !pcrl.is_finite()
        || !pcrh.is_finite()
        || !pcrhs.is_finite()
        || !pts.is_finite()
        || !pfrso.is_finite()
        || !pkclev.is_finite()
        || !pustar.is_finite()
        || !pressure.is_finite()
        || !cos_sza.is_finite()
        || !henry.is_finite()
        || !henry_exp.is_finite()
        || !diffusivity_ratio.is_finite()
        || !reactivity.is_finite()
        || !molar_mass.is_finite()
        || pkclev <= 0.0
        || pustar <= 0.0
        || pts <= 0.0
        || pressure <= 0.0
        || molar_mass <= 0.0
    {
        return Ok(f64::NAN);
    }
    if !(2..=4).contains(&kchem_drydep) {
        return Err(FullposError::InvalidArgument(format!(
            "kchem_drydep must be 2, 3, or 4 for geos_chem, got {kchem_drydep}"
        )));
    }
    let c = &env.c;
    let zraero = 1.0 / pkclev;
    let zwrb = laminar_res_core(
        LaminarResScheme::GeosChem,
        pustar,
        diffusivity_ratio,
        pts,
        pressure,
        molar_mass,
        env,
    );
    let zveg0 = pcvl + pcvh;
    let surf_scheme = if kchem_drydep == 2 {
        SurfResScheme::GeosChem
    } else {
        SurfResScheme::GeosChemV2
    };

    let map_veg_gc = |idx: i32| -> Result<i32> {
        if !(1..=20).contains(&idx) {
            return Err(FullposError::InvalidArgument(format!(
                "ktvl/ktvh vegetation index must be in 1..=20, got {idx}"
            )));
        }
        Ok(IVEG_GC_TYPES[(idx - 1) as usize])
    };

    let mut vdep_sum = 0.0_f64;
    let mut iveg_gc = 1i32;
    for (id0, &zdeptile) in pfrti.iter().enumerate() {
        if zdeptile < c.min_tile_frac {
            continue;
        }
        let id = (id0 + 1) as i32;
        let mut id_nowet = id;
        let mut zlai = 0.0_f64;
        match id {
            1 | 9 => iveg_gc = 11,
            2 | 5 | 7 => iveg_gc = 1,
            3 => {
                if zveg0 < c.wet_veg_thresh {
                    iveg_gc = 8;
                    id_nowet = 8;
                } else {
                    // Validate only the vegetation index of the dominant (selected) type, so
                    // `ktvl == 0` and `ktvh == 0` are rejected symmetrically.
                    if pcvl <= pcvh {
                        iveg_gc = map_veg_gc(ktvh)?;
                        zlai = plaih;
                        id_nowet = 6;
                    } else {
                        iveg_gc = map_veg_gc(ktvl)?;
                        zlai = plail;
                        id_nowet = 4;
                    }
                }
            }
            4 => {
                iveg_gc = map_veg_gc(ktvl)?;
                zlai = plail;
            }
            6 => {
                iveg_gc = map_veg_gc(ktvh)?;
                zlai = plaih;
            }
            8 | 10 => iveg_gc = 8,
            _ => {}
        }

        let zrsto1 = match id_nowet {
            4 => pcrl,
            6 => pcrh,
            7 => pcrhs,
            _ => 0.0,
        }
        .min(c.rsmax);

        let zwrc = surf_res_core(
            surf_scheme,
            kchem_drydep,
            species,
            pts,
            pfrso,
            zrsto1,
            id,
            id_nowet,
            1,
            iveg_gc,
            zlai,
            henry,
            henry_exp,
            diffusivity_ratio,
            reactivity,
            cos_sza,
            molar_mass,
            pressure,
            env,
        )?;
        vdep_sum += zdeptile / (zwrc + zwrb + zraero);
    }
    Ok(vdep_sum)
}

/// Evaluate OpenIFS CY50R1 `DEPVEL_WSL` or `DEPVEL_GC` gas dry-deposition velocity [m s-1].
///
/// `tile_fracs` has `(ktiles, ncol)` row-major layout (`ktiles >= 1`).
#[allow(clippy::too_many_arguments)]
pub fn diagnose_gas_dry_deposition_velocity_batch_with_constants<T: FullposFloat>(
    tile_fracs: &[T],
    lat: &[T],
    pcvl: &[T],
    pcvh: &[T],
    plail: &[T],
    plaih: &[T],
    ktvl: &[u32],
    ktvh: &[u32],
    pcrl: &[T],
    pcrh: &[T],
    pcrhs: &[T],
    ts: &[T],
    solar_rad: &[T],
    kclev: &[T],
    ustar: &[T],
    pressure: Option<&[T]>,
    cos_sza: Option<&[T]>,
    month: i32,
    species: &str,
    henry: f64,
    henry_exp: f64,
    diffusivity_ratio: f64,
    reactivity: f64,
    molar_mass: f64,
    kchem_drydep: i32,
    scheme: GasDryDepScheme,
    ktiles: usize,
    ncol: usize,
    constants: Option<&ThermodynamicConstants>,
    drydep_constants: Option<&DryDepositionConstants>,
) -> Result<Vec<T>> {
    verify_nlev_min("diagnose_gas_dry_deposition_velocity", ktiles, 1)?;
    if ktiles > DRYDEP_N_TILES {
        return Err(FullposError::InvalidArgument(format!(
            "ktiles must be in 1..={DRYDEP_N_TILES}, got {ktiles}"
        )));
    }
    verify_len("tile_fracs", tile_fracs, ktiles * ncol)?;
    verify_all_lens(
        &[
            ("lat", lat),
            ("pcvl", pcvl),
            ("pcvh", pcvh),
            ("plail", plail),
            ("plaih", plaih),
            ("pcrl", pcrl),
            ("pcrh", pcrh),
            ("pcrhs", pcrhs),
            ("ts", ts),
            ("solar_rad", solar_rad),
            ("kclev", kclev),
            ("ustar", ustar),
        ],
        ncol,
    )?;
    verify_len("ktvl", ktvl, ncol)?;
    verify_len("ktvh", ktvh, ncol)?;
    if scheme == GasDryDepScheme::GeosChem {
        if !(2..=4).contains(&kchem_drydep) {
            return Err(FullposError::InvalidArgument(format!(
                "kchem_drydep must be 2, 3, or 4 for geos_chem, got {kchem_drydep}"
            )));
        }
        if pressure.is_none() {
            return Err(FullposError::InvalidArgument(
                "geos_chem gas dry deposition requires pressure".to_string(),
            ));
        }
        if kchem_drydep == 3 && cos_sza.is_none() {
            return Err(FullposError::InvalidArgument(
                "geos_chem gas dry deposition with kchem_drydep=3 requires cos_sza".to_string(),
            ));
        }
    } else if !(1..=12).contains(&month) {
        return Err(FullposError::InvalidArgument(format!(
            "month must be in 1..=12, got {month}"
        )));
    }
    for (name, opt) in [("pressure", pressure), ("cos_sza", cos_sza)] {
        if let Some(s) = opt {
            verify_len(name, s, ncol)?;
        }
    }

    let env = resolve_drydep_env(constants, drydep_constants)?;
    let mut out = vec![T::ZERO; ncol];
    if ncol == 0 {
        return Ok(out);
    }
    // `0` marks "no vegetation" (ocean, sea ice); columns that actually need a vegetation
    // type are validated where the type is consumed.
    for &v in ktvl.iter().chain(ktvh.iter()) {
        if v > DRYDEP_MAX_VEG_IFS {
            return Err(FullposError::InvalidArgument(format!(
                "ktvl/ktvh vegetation index must be in 0..={DRYDEP_MAX_VEG_IFS}, got {v}"
            )));
        }
    }
    let (par, tile_cols) = adaptive_tile_plan(ncol, ncol.saturating_mul(ktiles));
    let run_tile = |(tile_idx, out_tile): (usize, &mut [T])| -> Result<()> {
        let start = tile_idx * tile_cols;
        let mut stack_buf = [0.0_f64; 16];
        let mut heap_buf = if ktiles > 16 {
            vec![0.0_f64; ktiles]
        } else {
            Vec::new()
        };
        let tile_buf: &mut [f64] = if ktiles <= 16 {
            &mut stack_buf[..ktiles]
        } else {
            &mut heap_buf[..]
        };
        for (offset, dst) in out_tile.iter_mut().enumerate() {
            let j = start + offset;
            for t in 0..ktiles {
                tile_buf[t] = tile_fracs[t * ncol + j].to_f64();
            }
            let vd = match scheme {
                GasDryDepScheme::Wesely => depvel_wsl_col(
                    tile_buf,
                    lat[j].to_f64(),
                    pcvl[j].to_f64(),
                    pcvh[j].to_f64(),
                    ktvl[j] as i32,
                    ktvh[j] as i32,
                    pcrl[j].to_f64(),
                    pcrh[j].to_f64(),
                    pcrhs[j].to_f64(),
                    ts[j].to_f64(),
                    solar_rad[j].to_f64(),
                    kclev[j].to_f64(),
                    ustar[j].to_f64(),
                    month,
                    species,
                    henry,
                    henry_exp,
                    diffusivity_ratio,
                    reactivity,
                    &env,
                ),
                GasDryDepScheme::GeosChem => depvel_gc_col(
                    tile_buf,
                    pcvl[j].to_f64(),
                    pcvh[j].to_f64(),
                    plail[j].to_f64(),
                    plaih[j].to_f64(),
                    ktvl[j] as i32,
                    ktvh[j] as i32,
                    pcrl[j].to_f64(),
                    pcrh[j].to_f64(),
                    pcrhs[j].to_f64(),
                    ts[j].to_f64(),
                    solar_rad[j].to_f64(),
                    kclev[j].to_f64(),
                    ustar[j].to_f64(),
                    pressure.map_or(101_325.0, |s| s[j].to_f64()),
                    cos_sza.map_or(0.5, |s| s[j].to_f64()),
                    kchem_drydep,
                    species,
                    henry,
                    henry_exp,
                    diffusivity_ratio,
                    reactivity,
                    molar_mass,
                    &env,
                ),
            };
            *dst = T::from_f64(vd?);
        }
        Ok(())
    };
    if par {
        out.par_chunks_mut(tile_cols)
            .enumerate()
            .try_for_each(run_tile)?;
    } else {
        out.chunks_mut(tile_cols)
            .enumerate()
            .try_for_each(run_tile)?;
    }
    Ok(out)
}
