//! Non-generic `f32` and `f64` entry points for `fullpos-physics` kernels.
//!
//! Each entry point is compiled inside `fullpos-physics`'s `opt-level = 3` codegen units
//! with `#[inline(never)]` so size-optimized downstream consumers (including `fullpos-py`
//! compiled at `opt-level = "z"`) invoke pre-compiled SIMD loops without monomorphizing
//! generic kernels under `minsize`.

use fullpos_core::streaming::StreamingAccumulator;
use fullpos_core::{Result, ThermodynamicConstants};

use crate::aerosol::{
    diagnose_aerosol_lidar_532nm_batch_with_constants,
    diagnose_aerosol_optics_550nm_batch_with_constants,
    diagnose_dust_emission_potential_batch_with_scheme,
    diagnose_sea_salt_emission_batch_with_constants, AerosolConstants, AerosolLidarBatch,
    AerosolOpticsBatch, AerosolSpeciesSlices, CamsHygroscopicExtinction, DustEmissionScheme,
    SeaSaltScheme, ZeroAerosolExtinction,
};
use crate::aerosol_deposition::dry_deposition::{
    diagnose_aerosol_dry_deposition_velocity_batch_with_constants,
    diagnose_aerosol_gravitational_settling_batch_with_constants,
    diagnose_drydep_laminar_resistance_batch_with_constants,
    diagnose_drydep_season_landuse_batch_with_constants,
    diagnose_drydep_surface_resistance_batch_with_constants,
    diagnose_gas_dry_deposition_velocity_batch_with_constants, AerosolDryDepBatch,
    AerosolDryDepScheme, DryDepSeasonLanduseBatch, DryDepSeasonScheme, DryDepositionConstants,
    GasDryDepScheme, LaminarResScheme, SurfResScheme,
};
use crate::aerosol_deposition::eqsam4clim::{
    diagnose_eqsam4clim_batch_with_constants, diagnose_eqsam4clim_ifs_batch_with_constants,
    Eqsam4ClimBatch, Eqsam4ClimConstants, Eqsam4ClimIfsBatch,
};
use crate::cloud_optics::{
    diagnose_ac_cloud_model2_batch_with_constants, diagnose_ac_cloud_model_batch_with_constants,
    Acraneb2CloudOpticsBatch, Acraneb2CloudOpticsConstants, AcranebCloudOpticsBatch,
    AcranebCloudOpticsConstants,
};
use crate::clouds_fog::{
    diagnose_cloud_base_and_levels_batch_with_constants, diagnose_cloud_cover_batch_with_constants,
    diagnose_icing_batch_with_constants, diagnose_precip_type_batch_with_constants,
    diagnose_sea_fog_batch_with_constants, diagnose_visibility_batch_with_constants,
    diagnose_visibility_with_concrete_aerosol_model_batch_with_constants, CloudBaseLevelsBatch,
    CloudCoverBatch, CloudFogConstants, CloudOverlapScheme, DecorrLatMode, IcingConstants,
    PrecipTypeBatch, SeaFogBatch, StreamingCloudBaseAccumulator, StreamingCloudCoverAccumulator,
    StreamingSeaFogAccumulator, VisibilityAlgorithm, VisibilityBatch,
};
use crate::convection::cape_plume::{
    diagnose_cape_cin_batch_with_constants, diagnose_convective_base_batch_with_constants,
    diagnose_edmf_pbl_batch_with_constants, CapeCinBatch, ConvectiveBaseBatch, EdmfPblBatch,
};
use crate::convection::downdraft::{
    diagnose_convective_downdraft_batch_with_constants,
    diagnose_convective_lfs_batch_with_constants, diagnose_simplified_updraft_batch_with_constants,
    ConvectiveDowndraftBatch, ConvectiveLfsBatch, SimplifiedUpdraftBatch, SimplifiedUpdraftOptions,
};
use crate::convection::lightning::{
    cell_area_km2_batch, diagnose_lightning_and_nox_batch_with_constants,
    diagnose_lightning_batch_with_constants, diagnose_lightning_nox_batch_with_constants,
    LightningAndNoxBatch, LightningBatch, LightningMode, LightningNoxBatch,
    StreamingLightningAccumulator,
};
use crate::convection::updraft::{
    diagnose_convective_ascent_batch_with_constants,
    diagnose_convective_cloud_diag_batch_with_constants, ConvectiveAscentBatch,
    ConvectiveCloudDiagBatch,
};
use crate::convection::{
    diagnose_convective_env_init_batch_with_constants, ConvectionConstants, ConvectiveEnvInitBatch,
    NjktLevels,
};
use crate::eddy_diffusivity::{
    diagnose_eddy_diffusivity_batch_with_constants, diagnose_low_level_edr_batch,
    EddyDiffusivityBatch, EddyDiffusivityConstants, LowLevelEdrConfig,
};
use crate::gravity_wave::orographic::{
    diagnose_sso_drag_batch_with_constants, diagnose_sso_profile_batch_with_constants,
    diagnose_sso_setup_batch_with_constants, SsoDragBatch, SsoProfileBatch, SsoSetupBatch,
};
use crate::gravity_wave::spectral::{
    diagnose_spectral_gwd_batch_with_constants,
    diagnose_spectral_gwd_simplified_batch_with_constants, SpectralGwdBatch,
};
use crate::gravity_wave::{GravityWaveConstants, GwdLevels};
use crate::land_surface::canopy::{
    diagnose_surface_canopy_resistance_batch_with_constants,
    diagnose_surface_evap_partition_batch_with_constants,
    diagnose_urban_canyon_albedo_batch_with_constants, SurfaceCanopyResistanceBatch,
    SurfaceEvapPartitionBatch,
};
use crate::land_surface::fluxes::{
    diagnose_skin_conductivity_batch_with_constants,
    diagnose_surface_energy_balance_batch_with_constants, diagnose_surface_gust_batch,
    diagnose_surface_gust_batch_with_constants,
    diagnose_surface_kinematic_fluxes_batch_with_constants, SurfaceEnergyBalanceBatch,
    SurfaceKinematicFluxesBatch,
};
use crate::land_surface::LandSurfaceConstants;
use crate::mcica::{
    diagnose_mcica_clouds_batch_with_constants, diagnose_mcica_generator_batch_with_constants,
    McicaBatch, McicaConstants, McicaXcwTable,
};
use crate::meteofrance_diag::{
    diagnose_dprecips_xfu_batch_with_constants,
    diagnose_hydrometeor_visibility_batch_with_constants, MeteoFrancePrecipConstants,
    MeteoFranceVisibilityConstants, PrecipXfuStat,
};
use crate::moist_thermo::{
    cuadjtq_batch_with_moist_constants, lcl_batch_with_moist_constants,
    qsupersatclip_batch_with_moist_constants, satur_batch_with_moist_constants,
    wet_bulb_temperature_batch_with_moist_constants, CuadjtqMode, MoistThermoConstants, SaturFlag,
};
use crate::pbl::{
    diagnose_cat_ellrod_batch_with_constants,
    diagnose_convective_velocity_scale_batch_with_constants, diagnose_eis_batch_with_constants,
    diagnose_inversion_strength_batch_with_constants,
    diagnose_layer_richardson_batch_with_constants, diagnose_pbl_height_batch_with_constants,
    diagnose_refractivity_ducting_batch_with_constants, diagnose_tofd_batch_with_constants,
    diagnose_turbulence_edr_batch_with_constants, CatEllrodBatch, ConvectiveGwdInput,
    ConvectiveVelocityScaleBatch, DuctingBatch, EisBatch, InversionStrengthBatch, PblConstants,
    PblHeightBatch, StreamingDuctingAccumulator, StreamingInversionAccumulator,
    StreamingPblHeightAccumulator, TurbulenceEdrBatch,
};
use crate::radiation_microphysics::{
    diagnose_cdnc_activation_batch_with_constants,
    diagnose_cdnc_activation_climatology_batch_with_constants,
    diagnose_cos_sza_batch_with_constants, diagnose_ice_effective_radius_batch_with_constants,
    diagnose_liquid_effective_radius_batch_with_constants, CdncActivationBatch,
    CdncActivationConstants, IceEffectiveRadiusConstants, IceEffectiveRadiusScheme,
    LiquidEffectiveRadiusConstants, LiquidEffectiveRadiusScheme, SolarZenithConstants,
};
use crate::supersat::{
    diagnose_cloud_satadj_batch_with_constants, diagnose_cloud_supersatcheck_batch_with_constants,
    diagnose_supsat_batch_with_constants, CloudSatAdjBatch, CloudSatAdjConstants,
    SupersatCheckBatch, SupersatPhasePartition, SupsatTendencyBatch,
};
use crate::surface_blending::{
    diagnose_blending_wind_batch_with_constants, diagnose_height_wind_batch_with_constants,
    HeightTarget, HeightWindBatch, SurfaceBlendingConstants,
};
use crate::surface_layer::{
    diagnose_ocean_skin_batch_with_surface_constants,
    diagnose_screen_level_batch_with_surface_constants,
    monin_obukhov_from_fluxes_batch_with_surface_constants,
    monin_obukhov_from_profile_batch_with_surface_constants,
    sea_roughness_batch_with_surface_constants, MoninObukhovFluxBatch, MoninObukhovFluxConfig,
    MoninObukhovProfileBatch, MoninObukhovProfileConfig, OceanSkinBatch, OceanSkinConfig,
    ScreenLevelBatch, SurfaceLayerConstants,
};
use crate::turbulence_edr::{
    diagnose_multilayer_edr_batch, diagnose_upper_level_edr_batch, MultiLayerCatIndices,
    MultiLayerEdrBatch, MultiLayerEdrConstants, PressureLevels, UpperConvectiveGwdInput,
    UpperF3dInput, UpperGradKinematicsInput, UpperLevelEdrBatch, UpperLevelEdrConstants,
};

macro_rules! define_physics_free_a {
    ($T:ty, $doc:literal, $f0:ident, $f1:ident, $f2:ident, $f3:ident, $f4:ident, $f5:ident, $f6:ident, $f7:ident, $f8:ident, $f9:ident, $f10:ident, $f11:ident, $f12:ident, $f13:ident, $f14:ident, $f15:ident, $f16:ident, $f17:ident, $f18:ident, $f19:ident, $f20:ident, $f21:ident, $f22:ident, $f23:ident, $f24:ident, $f25:ident, $f26:ident, $f27:ident, $f28:ident, $f29:ident, $f30:ident, $f31:ident, $f32:ident, $f33:ident, $f34:ident, $f35:ident, $f36:ident, $f37:ident, $f38:ident, $f39:ident) => {
        #[doc = concat!("Non-generic `", $doc, "` entry point for [`diagnose_sea_salt_emission_batch_with_constants`].")]
        #[allow(clippy::too_many_arguments)]
        #[inline(never)]
        pub fn $f0(wind10: &[$T], lsm: &[$T], lake_cover: &[$T], sea_ice: &[$T], sst: &[$T], rh: &[$T], scheme: SeaSaltScheme, constants: Option<&ThermodynamicConstants>, aerosol_constants: Option<&AerosolConstants>) -> Result<Vec<$T>> {
            diagnose_sea_salt_emission_batch_with_constants::<$T>(wind10, lsm, lake_cover, sea_ice, sst, rh, scheme, constants, aerosol_constants)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`diagnose_dust_emission_potential_batch_with_scheme`].")]
        #[allow(clippy::too_many_arguments)]
        #[inline(never)]
        pub fn $f1(u_star: &[$T], wind_gust: &[$T], bare_soil_frac: &[$T], clay_frac: &[$T], soil_moisture: &[$T], snow_depth: &[$T], z0m: &[$T], rho_air: &[$T], sand_frac: Option<&[$T]>, lsm: Option<&[$T]>, scheme: DustEmissionScheme, constants: Option<&ThermodynamicConstants>, aerosol_constants: Option<&AerosolConstants>) -> Result<Vec<$T>> {
            diagnose_dust_emission_potential_batch_with_scheme::<$T>(u_star, wind_gust, bare_soil_frac, clay_frac, soil_moisture, snow_depth, z0m, rho_air, sand_frac, lsm, scheme, constants, aerosol_constants)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`diagnose_aerosol_optics_550nm_batch_with_constants`].")]
        #[allow(clippy::too_many_arguments)]
        #[inline(never)]
        pub fn $f2(p: &[$T], dp: &[$T], t: &[$T], q: &[$T], species: AerosolSpeciesSlices<'_, $T>, nlev: usize, ncol: usize, ss_rh80_flag: bool, constants: Option<&ThermodynamicConstants>, moist_constants: Option<&MoistThermoConstants>, aerosol_constants: Option<&AerosolConstants>) -> Result<AerosolOpticsBatch<$T>> {
            diagnose_aerosol_optics_550nm_batch_with_constants::<$T>(p, dp, t, q, species, nlev, ncol, ss_rh80_flag, constants, moist_constants, aerosol_constants)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`diagnose_aerosol_lidar_532nm_batch_with_constants`].")]
        #[allow(clippy::too_many_arguments)]
        #[inline(never)]
        pub fn $f3(p: &[$T], dp: &[$T], dz: &[$T], t: &[$T], species: AerosolSpeciesSlices<'_, $T>, rh: &[$T], nlev: usize, ncol: usize, ss_rh80_flag: bool, constants: Option<&ThermodynamicConstants>, aerosol_constants: Option<&AerosolConstants>) -> Result<AerosolLidarBatch<$T>> {
            diagnose_aerosol_lidar_532nm_batch_with_constants::<$T>(p, dp, dz, t, species, rh, nlev, ncol, ss_rh80_flag, constants, aerosol_constants)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`diagnose_aerosol_gravitational_settling_batch_with_constants`].")]
        #[allow(clippy::too_many_arguments)]
        #[inline(never)]
        pub fn $f4(diameter: &[$T], sigma: &[$T], dvisc: &[$T], mfpa: &[$T], rho_p: &[$T], moment: i32, constants: Option<&ThermodynamicConstants>, drydep_constants: Option<&DryDepositionConstants>) -> Result<Vec<$T>> {
            diagnose_aerosol_gravitational_settling_batch_with_constants::<$T>(diameter, sigma, dvisc, mfpa, rho_p, moment, constants, drydep_constants)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`diagnose_aerosol_dry_deposition_velocity_batch_with_constants`].")]
        #[allow(clippy::too_many_arguments)]
        #[inline(never)]
        pub fn $f5(season_we: &[i32], veg_zh: &[i32], rho_p: &[$T], wet_diameter: &[$T], sigma: &[$T], z0m: &[$T], ustar: &[$T], temperature: &[$T], rho_air: &[$T], veg_ifs: Option<&[i32]>, lai: Option<&[$T]>, dust_rebound: Option<&[$T]>, ra: Option<&[$T]>, scheme: AerosolDryDepScheme, constants: Option<&ThermodynamicConstants>, drydep_constants: Option<&DryDepositionConstants>) -> Result<AerosolDryDepBatch<$T>> {
            diagnose_aerosol_dry_deposition_velocity_batch_with_constants::<$T>(season_we, veg_zh, rho_p, wet_diameter, sigma, z0m, ustar, temperature, rho_air, veg_ifs, lai, dust_rebound, ra, scheme, constants, drydep_constants)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`diagnose_drydep_season_landuse_batch_with_constants`].")]
        #[inline(never)]
        pub fn $f6(lat: &[$T], tile: &[i32], veg_ifs: &[i32], month: i32, day: i32, scheme: DryDepSeasonScheme, drydep_constants: Option<&DryDepositionConstants>) -> Result<DryDepSeasonLanduseBatch> {
            diagnose_drydep_season_landuse_batch_with_constants::<$T>(lat, tile, veg_ifs, month, day, scheme, drydep_constants)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`diagnose_drydep_laminar_resistance_batch_with_constants`].")]
        #[allow(clippy::too_many_arguments)]
        #[inline(never)]
        pub fn $f7(ustar: &[$T], diffusivity_ratio: &[$T], ts: Option<&[$T]>, pressure: Option<&[$T]>, molar_mass: Option<&[$T]>, scheme: LaminarResScheme, constants: Option<&ThermodynamicConstants>, drydep_constants: Option<&DryDepositionConstants>) -> Result<Vec<$T>> {
            diagnose_drydep_laminar_resistance_batch_with_constants::<$T>(ustar, diffusivity_ratio, ts, pressure, molar_mass, scheme, constants, drydep_constants)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`diagnose_drydep_surface_resistance_batch_with_constants`].")]
        #[allow(clippy::too_many_arguments)]
        #[inline(never)]
        pub fn $f8(ts: &[$T], solar_rad: &[$T], rsto: &[$T], tile: &[i32], tile_nowet: &[i32], veg_type: &[i32], species: &str, henry: f64, henry_exp: f64, diffusivity_ratio: f64, reactivity: f64, season_we: Option<&[i32]>, lai: Option<&[$T]>, cos_sza: Option<&[$T]>, molar_mass: f64, pressure: Option<&[$T]>, kchem_drydep: i32, scheme: SurfResScheme, constants: Option<&ThermodynamicConstants>, drydep_constants: Option<&DryDepositionConstants>) -> Result<Vec<$T>> {
            diagnose_drydep_surface_resistance_batch_with_constants::<$T>(ts, solar_rad, rsto, tile, tile_nowet, veg_type, species, henry, henry_exp, diffusivity_ratio, reactivity, season_we, lai, cos_sza, molar_mass, pressure, kchem_drydep, scheme, constants, drydep_constants)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`diagnose_gas_dry_deposition_velocity_batch_with_constants`].")]
        #[allow(clippy::too_many_arguments)]
        #[inline(never)]
        pub fn $f9(tile_fracs: &[$T], lat: &[$T], pcvl: &[$T], pcvh: &[$T], plail: &[$T], plaih: &[$T], ktvl: &[u32], ktvh: &[u32], pcrl: &[$T], pcrh: &[$T], pcrhs: &[$T], ts: &[$T], solar_rad: &[$T], kclev: &[$T], ustar: &[$T], pressure: Option<&[$T]>, cos_sza: Option<&[$T]>, month: i32, species: &str, henry: f64, henry_exp: f64, diffusivity_ratio: f64, reactivity: f64, molar_mass: f64, kchem_drydep: i32, scheme: GasDryDepScheme, ktiles: usize, ncol: usize, constants: Option<&ThermodynamicConstants>, drydep_constants: Option<&DryDepositionConstants>) -> Result<Vec<$T>> {
            diagnose_gas_dry_deposition_velocity_batch_with_constants::<$T>(tile_fracs, lat, pcvl, pcvh, plail, plaih, ktvl, ktvh, pcrl, pcrh, pcrhs, ts, solar_rad, kclev, ustar, pressure, cos_sza, month, species, henry, henry_exp, diffusivity_ratio, reactivity, molar_mass, kchem_drydep, scheme, ktiles, ncol, constants, drydep_constants)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`diagnose_eqsam4clim_batch_with_constants`].")]
        #[allow(clippy::too_many_arguments)]
        #[inline(never)]
        pub fn $f10(pressure: &[$T], temperature: &[$T], rh: &[$T], nh4: Option<&[$T]>, na: Option<&[$T]>, k: Option<&[$T]>, ca: Option<&[$T]>, mg: Option<&[$T]>, so4: Option<&[$T]>, hso4: Option<&[$T]>, no3: Option<&[$T]>, cl: Option<&[$T]>, cloud_water: Option<&[$T]>, rain_water: Option<&[$T]>, aer_water_in: Option<&[$T]>, dry_diameter: Option<&[$T]>, constants: Option<&ThermodynamicConstants>, eqsam_constants: Option<&Eqsam4ClimConstants>) -> Result<Eqsam4ClimBatch<$T>> {
            diagnose_eqsam4clim_batch_with_constants::<$T>(pressure, temperature, rh, nh4, na, k, ca, mg, so4, hso4, no3, cl, cloud_water, rain_water, aer_water_in, dry_diameter, constants, eqsam_constants)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`diagnose_eqsam4clim_ifs_batch_with_constants`].")]
        #[allow(clippy::too_many_arguments)]
        #[inline(never)]
        pub fn $f11(pressure: &[$T], temperature: &[$T], rho: &[$T], dz: &[$T], dp: &[$T], rh: &[$T], so4: &[$T], no3_1: &[$T], no3_2: &[$T], nh4: &[$T], nh3: &[$T], hno3: &[$T], dust1: Option<&[$T]>, dust2: Option<&[$T]>, dust3: Option<&[$T]>, om1: Option<&[$T]>, om2: Option<&[$T]>, bc1: Option<&[$T]>, bc2: Option<&[$T]>, soa1: Option<&[$T]>, soa2: Option<&[$T]>, ss1: Option<&[$T]>, ss2: Option<&[$T]>, ss3: Option<&[$T]>, ql: Option<&[$T]>, cloud_frac: Option<&[$T]>, precip_cov: Option<&[$T]>, flxr: Option<&[$T]>, flxs: Option<&[$T]>, flxrc: Option<&[$T]>, flxsc: Option<&[$T]>, aer_ph_in: Option<&[$T]>, cloud_ph_in: Option<&[$T]>, rain_ph_in: Option<&[$T]>, k_trop: Option<&[u32]>, frac_ca1: Option<&[$T]>, frac_ca2: Option<&[$T]>, dt: f64, trop_offset: usize, nlev: usize, ncol: usize, constants: Option<&ThermodynamicConstants>, eqsam_constants: Option<&Eqsam4ClimConstants>) -> Result<Eqsam4ClimIfsBatch<$T>> {
            diagnose_eqsam4clim_ifs_batch_with_constants::<$T>(pressure, temperature, rho, dz, dp, rh, so4, no3_1, no3_2, nh4, nh3, hno3, dust1, dust2, dust3, om1, om2, bc1, bc2, soa1, soa2, ss1, ss2, ss3, ql, cloud_frac, precip_cov, flxr, flxs, flxrc, flxsc, aer_ph_in, cloud_ph_in, rain_ph_in, k_trop, frac_ca1, frac_ca2, dt, trop_offset, nlev, ncol, constants, eqsam_constants)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`diagnose_ac_cloud_model_batch_with_constants`].")]
        #[allow(clippy::too_many_arguments)]
        #[inline(never)]
        pub fn $f12(pdelp: &[$T], pneb: &[$T], pqi: &[$T], pql: &[$T], pr: &[$T], paprsf: &[$T], pt: &[$T], pepsneb: f64, nlev: usize, ncol: usize, constants: Option<&ThermodynamicConstants>, optics_constants: Option<&AcranebCloudOpticsConstants>) -> Result<AcranebCloudOpticsBatch<$T>> {
            diagnose_ac_cloud_model_batch_with_constants::<$T>(pdelp, pneb, pqi, pql, pr, paprsf, pt, pepsneb, nlev, ncol, constants, optics_constants)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`diagnose_ac_cloud_model2_batch_with_constants`].")]
        #[allow(clippy::too_many_arguments)]
        #[inline(never)]
        pub fn $f13(pdelp: &[$T], pneb: &[$T], pqi: &[$T], pql: &[$T], pr: &[$T], paprsf: &[$T], pt: &[$T], pdeosa: &[$T], daylight_mask: Option<&[bool]>, nlev: usize, ncol: usize, constants: Option<&ThermodynamicConstants>, optics_constants: Option<&Acraneb2CloudOpticsConstants>) -> Result<Acraneb2CloudOpticsBatch<$T>> {
            diagnose_ac_cloud_model2_batch_with_constants::<$T>(pdelp, pneb, pqi, pql, pr, paprsf, pt, pdeosa, daylight_mask, nlev, ncol, constants, optics_constants)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`diagnose_cloud_cover_batch_with_constants`].")]
        #[allow(clippy::too_many_arguments)]
        #[inline(never)]
        pub fn $f14(p_half: &[$T], cc: &[$T], nlev: usize, ncol: usize, scheme: CloudOverlapScheme, decorr_lat_mode: DecorrLatMode, p_mid: Option<&[$T]>, t: Option<&[$T]>, lat_rad: Option<&[$T]>, constants: Option<&ThermodynamicConstants>, cloud_fog_constants: Option<&CloudFogConstants>) -> Result<CloudCoverBatch<$T>> {
            diagnose_cloud_cover_batch_with_constants::<$T>(p_half, cc, nlev, ncol, scheme, decorr_lat_mode, p_mid, t, lat_rad, constants, cloud_fog_constants)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`diagnose_cloud_base_and_levels_batch_with_constants`].")]
        #[allow(clippy::too_many_arguments)]
        #[inline(never)]
        pub fn $f15(p: &[$T], t: &[$T], q: &[$T], ql: &[$T], qi: &[$T], cc: &[$T], geom: &[$T], nlev: usize, ncol: usize, cbase_conv_m: Option<&[$T]>, constants: Option<&ThermodynamicConstants>, cloud_fog_constants: Option<&CloudFogConstants>) -> Result<CloudBaseLevelsBatch<$T>> {
            diagnose_cloud_base_and_levels_batch_with_constants::<$T>(p, t, q, ql, qi, cc, geom, nlev, ncol, cbase_conv_m, constants, cloud_fog_constants)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`diagnose_precip_type_batch_with_constants`].")]
        #[allow(clippy::too_many_arguments)]
        #[inline(never)]
        pub fn $f16(fplcl: &[$T], fplcn: &[$T], fplsl: &[$T], fplsn: &[$T], rainfrac_toprfz: &[$T], t2m: &[$T], constants: Option<&ThermodynamicConstants>, cloud_fog_constants: Option<&CloudFogConstants>) -> Result<PrecipTypeBatch<$T>> {
            diagnose_precip_type_batch_with_constants::<$T>(fplcl, fplcn, fplsl, fplsn, rainfrac_toprfz, t2m, constants, cloud_fog_constants)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`diagnose_visibility_batch_with_constants`].")]
        #[allow(clippy::too_many_arguments)]
        #[inline(never)]
        pub fn $f17(p: &[$T], t: &[$T], ql: &[$T], qi: &[$T], qr: &[$T], qs: &[$T], aer_ext: Option<&[$T]>, algorithm: VisibilityAlgorithm, constants: Option<&ThermodynamicConstants>, cloud_fog_constants: Option<&CloudFogConstants>) -> Result<VisibilityBatch<$T>> {
            diagnose_visibility_batch_with_constants::<$T>(p, t, ql, qi, qr, qs, aer_ext, algorithm, constants, cloud_fog_constants)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`diagnose_sea_fog_batch_with_constants`].")]
        #[allow(clippy::too_many_arguments)]
        #[inline(never)]
        pub fn $f18(t: &[$T], q: &[$T], p: &[$T], geom: &[$T], ql: &[$T], qi: &[$T], qr: &[$T], qs: &[$T], cc: &[$T], nlev: usize, ncol: usize, p_half_or_dp: Option<&[$T]>, sst: Option<&[$T]>, aer_ext_sfc: Option<&[$T]>, eis: Option<&[$T]>, algorithm: VisibilityAlgorithm, constants: Option<&ThermodynamicConstants>, moist_constants: Option<&MoistThermoConstants>, cloud_fog_constants: Option<&CloudFogConstants>) -> Result<SeaFogBatch<$T>> {
            diagnose_sea_fog_batch_with_constants::<$T>(t, q, p, geom, ql, qi, qr, qs, cc, nlev, ncol, p_half_or_dp, sst, aer_ext_sfc, eis, algorithm, constants, moist_constants, cloud_fog_constants)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`diagnose_icing_batch_with_constants`].")]
        #[inline(never)]
        pub fn $f19(temperature: &[$T], relative_humidity: &[$T], rh_in_percent: bool, icing_constants: Option<&IcingConstants>) -> Result<Vec<$T>> {
            diagnose_icing_batch_with_constants::<$T>(temperature, relative_humidity, rh_in_percent, icing_constants)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`diagnose_cape_cin_batch_with_constants`].")]
        #[allow(clippy::too_many_arguments)]
        #[inline(never)]
        pub fn $f20(p: &[$T], p_h: &[$T], t: &[$T], q: &[$T], nlev: usize, ncol: usize, njkt: Option<NjktLevels>, ldphylin: bool, constants: Option<&ThermodynamicConstants>, conv_constants: Option<&ConvectionConstants>) -> Result<CapeCinBatch<$T>> {
            diagnose_cape_cin_batch_with_constants::<$T>(p, p_h, t, q, nlev, ncol, njkt, ldphylin, constants, conv_constants)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`diagnose_convective_base_batch_with_constants`].")]
        #[allow(clippy::too_many_arguments)]
        #[inline(never)]
        pub fn $f21(t_enh: &[$T], q_enh: &[$T], geom_h: &[$T], p_h: &[$T], q_hfl_sfc: &[$T], ahfs_sfc: &[$T], t_enqa: Option<&[$T]>, kmfl_sfc: &[$T], t_en: &[$T], q_en: &[$T], q_sen: &[$T], geom: &[$T], ldland: &[bool], ldmixs: bool, ldtdkmf: bool, kindex: Option<usize>, njkt: Option<NjktLevels>, ldphylin: bool, nlev: usize, ncol: usize, constants: Option<&ThermodynamicConstants>, conv_constants: Option<&ConvectionConstants>) -> Result<ConvectiveBaseBatch<$T>> {
            diagnose_convective_base_batch_with_constants::<$T>(t_enh, q_enh, geom_h, p_h, q_hfl_sfc, ahfs_sfc, t_enqa, kmfl_sfc, t_en, q_en, q_sen, geom, ldland, ldmixs, ldtdkmf, kindex, njkt, ldphylin, nlev, ncol, constants, conv_constants)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`diagnose_edmf_pbl_batch_with_constants`].")]
        #[allow(clippy::too_many_arguments)]
        #[inline(never)]
        pub fn $f22(t: &[$T], q: &[$T], u: &[$T], v: &[$T], p: &[$T], p_h: &[$T], geom: &[$T], geom_h: &[$T], pblh: &[$T], kmfl: &[$T], khfl: &[$T], kqfl: &[$T], slgsm1: Option<&[$T]>, qe: Option<&[$T]>, ldland: &[bool], ptmst: f64, use_eis: bool, ldphylin: bool, njkt: Option<NjktLevels>, nlev: usize, ncol: usize, constants: Option<&ThermodynamicConstants>, conv_constants: Option<&ConvectionConstants>) -> Result<EdmfPblBatch<$T>> {
            diagnose_edmf_pbl_batch_with_constants::<$T>(t, q, u, v, p, p_h, geom, geom_h, pblh, kmfl, khfl, kqfl, slgsm1, qe, ldland, ptmst, use_eis, ldphylin, njkt, nlev, ncol, constants, conv_constants)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`diagnose_convective_lfs_batch_with_constants`].")]
        #[allow(clippy::too_many_arguments)]
        #[inline(never)]
        pub fn $f23(t_enh: &[$T], q_enh: &[$T], t_en: &[$T], q_sen: &[$T], geom: &[$T], geom_h: &[$T], p_h: &[$T], t_u: &[$T], q_u: &[$T], mfub: &[$T], prfl: &[$T], kcbot: &[u32], kctop: &[u32], ktype: &[u8], ldcum: &[bool], ldphylin: bool, nlev: usize, ncol: usize, constants: Option<&ThermodynamicConstants>, conv_constants: Option<&ConvectionConstants>) -> Result<ConvectiveLfsBatch<$T>> {
            diagnose_convective_lfs_batch_with_constants::<$T>(t_enh, q_enh, t_en, q_sen, geom, geom_h, p_h, t_u, q_u, mfub, prfl, kcbot, kctop, ktype, ldcum, ldphylin, nlev, ncol, constants, conv_constants)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`diagnose_convective_downdraft_batch_with_constants`].")]
        #[allow(clippy::too_many_arguments)]
        #[inline(never)]
        pub fn $f24(t_enh: &[$T], q_enh: &[$T], geom: &[$T], geom_h: &[$T], p_h: &[$T], t_d: &[$T], q_d: &[$T], mfu: &[$T], mfd: &[$T], mfd_s: &[$T], mfd_q: &[$T], prfl: &[$T], lddraf: &[bool], dmf_dp_in: Option<&[$T]>, njkt3: Option<usize>, ldphylin: bool, nlev: usize, ncol: usize, constants: Option<&ThermodynamicConstants>, conv_constants: Option<&ConvectionConstants>) -> Result<ConvectiveDowndraftBatch<$T>> {
            diagnose_convective_downdraft_batch_with_constants::<$T>(t_enh, q_enh, geom, geom_h, p_h, t_d, q_d, mfu, mfd, mfd_s, mfd_q, prfl, lddraf, dmf_dp_in, njkt3, ldphylin, nlev, ncol, constants, conv_constants)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`diagnose_simplified_updraft_batch_with_constants`].")]
        #[allow(clippy::too_many_arguments)]
        #[inline(never)]
        pub fn $f25(q_enh: &[$T], geom: &[$T], geom_h: &[$T], p_h: &[$T], q_sen: &[$T], s_enh: &[$T], t_u: &[$T], q_u: &[$T], l_u: &[$T], wu2_h: &[$T], s_uh: &[$T], buo_h: &[$T], klab: &[u8], llgo_on: &[bool], opts: SimplifiedUpdraftOptions<'_, $T>, nlev: usize, ncol: usize, constants: Option<&ThermodynamicConstants>, conv_constants: Option<&ConvectionConstants>) -> Result<SimplifiedUpdraftBatch<$T>> {
            diagnose_simplified_updraft_batch_with_constants::<$T>(q_enh, geom, geom_h, p_h, q_sen, s_enh, t_u, q_u, l_u, wu2_h, s_uh, buo_h, klab, llgo_on, opts, nlev, ncol, constants, conv_constants)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`cell_area_km2_batch`].")]
        #[inline(never)]
        pub fn $f26(pgaw: &[$T]) -> Result<Vec<$T>> {
            cell_area_km2_batch::<$T>(pgaw)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`diagnose_lightning_batch_with_constants`].")]
        #[allow(clippy::too_many_arguments)]
        #[inline(never)]
        pub fn $f27(p: &[$T], p_half: &[$T], geoh: &[$T], geof: &[$T], t: &[$T], plu: &[$T], pmfu: &[$T], pfplcl: &[$T], pfplcn: &[$T], pqpfroz: Option<&[$T]>, pgaw: &[$T], cape: &[$T], ldcum: &[bool], ldland: &[bool], kcbot: &[u32], kctop: &[u32], nlev: usize, ncol: usize, mode: LightningMode, constants: Option<&ThermodynamicConstants>, conv_constants: Option<&ConvectionConstants>) -> Result<LightningBatch<$T>> {
            diagnose_lightning_batch_with_constants::<$T>(p, p_half, geoh, geof, t, plu, pmfu, pfplcl, pfplcn, pqpfroz, pgaw, cape, ldcum, ldland, kcbot, kctop, nlev, ncol, mode, constants, conv_constants)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`diagnose_lightning_nox_batch_with_constants`].")]
        #[allow(clippy::too_many_arguments)]
        #[inline(never)]
        pub fn $f28(lat_rad: &[$T], p_half: &[$T], geoh: &[$T], geof: &[$T], t: &[$T], ldland: &[bool], ldlinox: &[bool], kctop: &[u32], flash_total: &[$T], flash_ctg: &[$T], nlev: usize, ncol: usize, constants: Option<&ThermodynamicConstants>, conv_constants: Option<&ConvectionConstants>) -> Result<LightningNoxBatch<$T>> {
            diagnose_lightning_nox_batch_with_constants::<$T>(lat_rad, p_half, geoh, geof, t, ldland, ldlinox, kctop, flash_total, flash_ctg, nlev, ncol, constants, conv_constants)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`diagnose_lightning_and_nox_batch_with_constants`].")]
        #[allow(clippy::too_many_arguments)]
        #[inline(never)]
        pub fn $f29(p: &[$T], p_half: &[$T], geoh: &[$T], geof: &[$T], t: &[$T], plu: &[$T], pmfu: &[$T], pfplcl: &[$T], pfplcn: &[$T], pqpfroz: Option<&[$T]>, pgaw: &[$T], lat_rad: &[$T], cape: &[$T], ldcum: &[bool], ldland: &[bool], kcbot: &[u32], kctop: &[u32], nlev: usize, ncol: usize, mode: LightningMode, constants: Option<&ThermodynamicConstants>, conv_constants: Option<&ConvectionConstants>) -> Result<LightningAndNoxBatch<$T>> {
            diagnose_lightning_and_nox_batch_with_constants::<$T>(p, p_half, geoh, geof, t, plu, pmfu, pfplcl, pfplcn, pqpfroz, pgaw, lat_rad, cape, ldcum, ldland, kcbot, kctop, nlev, ncol, mode, constants, conv_constants)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`diagnose_convective_env_init_batch_with_constants`].")]
        #[allow(clippy::too_many_arguments)]
        #[inline(never)]
        pub fn $f30(t_en: &[$T], q_en: &[$T], q_sen: &[$T], u_en: Option<&[$T]>, v_en: Option<&[$T]>, geom: &[$T], geom_h: &[$T], p_h: &[$T], nlev: usize, ncol: usize, njkt2: Option<usize>, ldphylin: bool, constants: Option<&ThermodynamicConstants>, conv_constants: Option<&ConvectionConstants>) -> Result<ConvectiveEnvInitBatch<$T>> {
            diagnose_convective_env_init_batch_with_constants::<$T>(t_en, q_en, q_sen, u_en, v_en, geom, geom_h, p_h, nlev, ncol, njkt2, ldphylin, constants, conv_constants)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`diagnose_convective_ascent_batch_with_constants`].")]
        #[allow(clippy::too_many_arguments)]
        #[inline(never)]
        pub fn $f31(t_enh: &[$T], q_enh: &[$T], t_en: &[$T], q_en: &[$T], q_sen: &[$T], litot: &[$T], geom: &[$T], geom_h: &[$T], p: &[$T], p_h: &[$T], vervel: &[$T], t_u: &[$T], q_u: &[$T], l_u: &[$T], klab: &[u8], w_ubase: &[$T], mfub: &[$T], ldcum: &[bool], ktype: &[u8], kcbot: &[u32], kdpl: &[u32], ptsphy: f64, ldtdkmf: bool, ldphylin: bool, njkt7: Option<usize>, nlev: usize, ncol: usize, constants: Option<&ThermodynamicConstants>, conv_constants: Option<&ConvectionConstants>) -> Result<ConvectiveAscentBatch<$T>> {
            diagnose_convective_ascent_batch_with_constants::<$T>(t_enh, q_enh, t_en, q_en, q_sen, litot, geom, geom_h, p, p_h, vervel, t_u, q_u, l_u, klab, w_ubase, mfub, ldcum, ktype, kcbot, kdpl, ptsphy, ldtdkmf, ldphylin, njkt7, nlev, ncol, constants, conv_constants)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`diagnose_convective_cloud_diag_batch_with_constants`].")]
        #[allow(clippy::too_many_arguments)]
        #[inline(never)]
        pub fn $f32(q_u: &[$T], l_u: &[$T], mfu: &[$T], rain: &[$T], kcbot: &[u32], kctop: &[u32], ldcum: &[bool], arprc_in: Option<&[$T]>, ktopc_in: Option<&[u32]>, kbasec_in: Option<&[u32]>, kstep: usize, nradfr: usize, lecumf: bool, leradi: bool, ldphylin: bool, nlev: usize, ncol: usize, constants: Option<&ThermodynamicConstants>, conv_constants: Option<&ConvectionConstants>) -> Result<ConvectiveCloudDiagBatch<$T>> {
            diagnose_convective_cloud_diag_batch_with_constants::<$T>(q_u, l_u, mfu, rain, kcbot, kctop, ldcum, arprc_in, ktopc_in, kbasec_in, kstep, nradfr, lecumf, leradi, ldphylin, nlev, ncol, constants, conv_constants)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`diagnose_low_level_edr_batch`].")]
        #[inline(never)]
        pub fn $f33(height_levels: &[f64], wind_speed: Option<&[$T]>, edr: Option<&[$T]>, tke: Option<&[$T]>, ncol: usize, height_level_mode: bool, config: Option<&LowLevelEdrConfig>) -> Result<Vec<$T>> {
            diagnose_low_level_edr_batch::<$T>(height_levels, wind_speed, edr, tke, ncol, height_level_mode, config)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`diagnose_eddy_diffusivity_batch_with_constants`].")]
        #[allow(clippy::too_many_arguments)]
        #[inline(never)]
        pub fn $f34(u: &[$T], v: &[$T], t: &[$T], q: &[$T], p_full: &[$T], geom_full: &[$T], cptgz: &[$T], phr_lw: Option<&[$T]>, phr_sw: Option<&[$T]>, pri: Option<&[$T]>, p_half: &[$T], geom_half: &[$T], z0m: &[$T], kmfl: &[$T], khfl: &[$T], kqfl: &[$T], khvfl: &[$T], zinv: Option<&[$T]>, k_inv: &[u32], k_cbase: &[u32], k_ctop: &[u32], pbl_type: &[u8], nlev: usize, ncol: usize, eddy_constants: Option<&EddyDiffusivityConstants>, surface_constants: Option<&SurfaceLayerConstants>, constants: Option<&ThermodynamicConstants>) -> Result<EddyDiffusivityBatch<$T>> {
            diagnose_eddy_diffusivity_batch_with_constants::<$T>(u, v, t, q, p_full, geom_full, cptgz, phr_lw, phr_sw, pri, p_half, geom_half, z0m, kmfl, khfl, kqfl, khvfl, zinv, k_inv, k_cbase, k_ctop, pbl_type, nlev, ncol, eddy_constants, surface_constants, constants)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`diagnose_sso_setup_batch_with_constants`].")]
        #[allow(clippy::too_many_arguments)]
        #[inline(never)]
        pub fn $f35(p_h: &[$T], p: &[$T], u: &[$T], v: &[$T], t: &[$T], geom: &[$T], hstd: &[$T], theta: &[$T], gamma: &[$T], ld_gwd: Option<&[bool]>, levels: Option<GwdLevels>, nlev: usize, ncol: usize, constants: Option<&ThermodynamicConstants>, gwd_constants: Option<&GravityWaveConstants>) -> Result<SsoSetupBatch<$T>> {
            diagnose_sso_setup_batch_with_constants::<$T>(p_h, p, u, v, t, geom, hstd, theta, gamma, ld_gwd, levels, nlev, ncol, constants, gwd_constants)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`diagnose_sso_profile_batch_with_constants`].")]
        #[allow(clippy::too_many_arguments)]
        #[inline(never)]
        pub fn $f36(p_h: &[$T], rho: &[$T], stab: &[$T], vph: &[$T], ri: &[$T], tau_init: &[$T], dmod: &[$T], sig: &[$T], hstd: &[$T], kkcrith: &[u32], kcrit: &[u32], kkenvh: &[u32], kknu: &[u32], kknu2: &[u32], ld_gwd: Option<&[bool]>, nlev: usize, ncol: usize, gwd_constants: Option<&GravityWaveConstants>) -> Result<SsoProfileBatch<$T>> {
            diagnose_sso_profile_batch_with_constants::<$T>(p_h, rho, stab, vph, ri, tau_init, dmod, sig, hstd, kkcrith, kcrit, kkenvh, kknu, kknu2, ld_gwd, nlev, ncol, gwd_constants)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`diagnose_sso_drag_batch_with_constants`].")]
        #[allow(clippy::too_many_arguments)]
        #[inline(never)]
        pub fn $f37(p_h: &[$T], p: &[$T], geom: &[$T], t: &[$T], u: &[$T], v: &[$T], hstd: &[$T], gamma: &[$T], theta: &[$T], sig: &[$T], levels: Option<GwdLevels>, nlev: usize, ncol: usize, constants: Option<&ThermodynamicConstants>, gwd_constants: Option<&GravityWaveConstants>) -> Result<SsoDragBatch<$T>> {
            diagnose_sso_drag_batch_with_constants::<$T>(p_h, p, geom, t, u, v, hstd, gamma, theta, sig, levels, nlev, ncol, constants, gwd_constants)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`diagnose_spectral_gwd_simplified_batch_with_constants`].")]
        #[allow(clippy::too_many_arguments)]
        #[inline(never)]
        pub fn $f38(t: &[$T], u: &[$T], v: &[$T], p: &[$T], p_h: &[$T], geom: &[$T], lat: &[$T], gaw: &[$T], nlev: usize, ncol: usize, levels: Option<GwdLevels>, ptstep: Option<f64>, constants: Option<&ThermodynamicConstants>, gwd_constants: Option<&GravityWaveConstants>) -> Result<SpectralGwdBatch<$T>> {
            diagnose_spectral_gwd_simplified_batch_with_constants::<$T>(t, u, v, p, p_h, geom, lat, gaw, nlev, ncol, levels, ptstep, constants, gwd_constants)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`diagnose_surface_canopy_resistance_batch_with_constants`].")]
        #[allow(clippy::too_many_arguments)]
        #[inline(never)]
        pub fn $f39(wsa_m1m: &[$T], tsa_m1m: &[$T], t_lev: &[$T], q_lev: &[$T], p_surf: &[$T], tsk_m1m: &[$T], srfd: &[$T], raq: &[$T], plail: &[$T], plaih: &[$T], frti_7: &[$T], frti_8: &[$T], frti_9: &[$T], ktvl: &[u8], ktvh: &[u8], ksoty: &[u8], soil_depths: Option<&[f64]>, rvcovl: Option<&[$T]>, rvcovh: Option<&[$T]>, rvhstrl: Option<&[$T]>, rvhstrh: Option<&[$T]>, rvrsminl: Option<&[$T]>, rvrsminh: Option<&[$T]>, rvrsminb: Option<&[$T]>, wetb_in: Option<&[$T]>, wetl_in: Option<&[$T]>, wetlu_in: Option<&[$T]>, weth_in: Option<&[$T]>, weths_in: Option<&[$T]>, klevs: usize, ncol: usize, tile: usize, leocsa: bool, levgen: bool, leurban: bool, constants: Option<&ThermodynamicConstants>, moist_constants: Option<&MoistThermoConstants>, land_constants: Option<&LandSurfaceConstants>) -> Result<SurfaceCanopyResistanceBatch<$T>> {
            diagnose_surface_canopy_resistance_batch_with_constants::<$T>(wsa_m1m, tsa_m1m, t_lev, q_lev, p_surf, tsk_m1m, srfd, raq, plail, plaih, frti_7, frti_8, frti_9, ktvl, ktvh, ksoty, soil_depths, rvcovl, rvcovh, rvhstrl, rvhstrh, rvrsminl, rvrsminh, rvrsminb, wetb_in, wetl_in, wetlu_in, weth_in, weths_in, klevs, ncol, tile, leocsa, levgen, leurban, constants, moist_constants, land_constants)
        }

    };
}

define_physics_free_a!(
    f32,
    "f32",
    diagnose_sea_salt_emission_batch_with_constants_f32,
    diagnose_dust_emission_potential_batch_with_scheme_f32,
    diagnose_aerosol_optics_550nm_batch_with_constants_f32,
    diagnose_aerosol_lidar_532nm_batch_with_constants_f32,
    diagnose_aerosol_gravitational_settling_batch_with_constants_f32,
    diagnose_aerosol_dry_deposition_velocity_batch_with_constants_f32,
    diagnose_drydep_season_landuse_batch_with_constants_f32,
    diagnose_drydep_laminar_resistance_batch_with_constants_f32,
    diagnose_drydep_surface_resistance_batch_with_constants_f32,
    diagnose_gas_dry_deposition_velocity_batch_with_constants_f32,
    diagnose_eqsam4clim_batch_with_constants_f32,
    diagnose_eqsam4clim_ifs_batch_with_constants_f32,
    diagnose_ac_cloud_model_batch_with_constants_f32,
    diagnose_ac_cloud_model2_batch_with_constants_f32,
    diagnose_cloud_cover_batch_with_constants_f32,
    diagnose_cloud_base_and_levels_batch_with_constants_f32,
    diagnose_precip_type_batch_with_constants_f32,
    diagnose_visibility_batch_with_constants_f32,
    diagnose_sea_fog_batch_with_constants_f32,
    diagnose_icing_batch_with_constants_f32,
    diagnose_cape_cin_batch_with_constants_f32,
    diagnose_convective_base_batch_with_constants_f32,
    diagnose_edmf_pbl_batch_with_constants_f32,
    diagnose_convective_lfs_batch_with_constants_f32,
    diagnose_convective_downdraft_batch_with_constants_f32,
    diagnose_simplified_updraft_batch_with_constants_f32,
    cell_area_km2_batch_f32,
    diagnose_lightning_batch_with_constants_f32,
    diagnose_lightning_nox_batch_with_constants_f32,
    diagnose_lightning_and_nox_batch_with_constants_f32,
    diagnose_convective_env_init_batch_with_constants_f32,
    diagnose_convective_ascent_batch_with_constants_f32,
    diagnose_convective_cloud_diag_batch_with_constants_f32,
    diagnose_low_level_edr_batch_f32,
    diagnose_eddy_diffusivity_batch_with_constants_f32,
    diagnose_sso_setup_batch_with_constants_f32,
    diagnose_sso_profile_batch_with_constants_f32,
    diagnose_sso_drag_batch_with_constants_f32,
    diagnose_spectral_gwd_simplified_batch_with_constants_f32,
    diagnose_surface_canopy_resistance_batch_with_constants_f32
);
define_physics_free_a!(
    f64,
    "f64",
    diagnose_sea_salt_emission_batch_with_constants_f64,
    diagnose_dust_emission_potential_batch_with_scheme_f64,
    diagnose_aerosol_optics_550nm_batch_with_constants_f64,
    diagnose_aerosol_lidar_532nm_batch_with_constants_f64,
    diagnose_aerosol_gravitational_settling_batch_with_constants_f64,
    diagnose_aerosol_dry_deposition_velocity_batch_with_constants_f64,
    diagnose_drydep_season_landuse_batch_with_constants_f64,
    diagnose_drydep_laminar_resistance_batch_with_constants_f64,
    diagnose_drydep_surface_resistance_batch_with_constants_f64,
    diagnose_gas_dry_deposition_velocity_batch_with_constants_f64,
    diagnose_eqsam4clim_batch_with_constants_f64,
    diagnose_eqsam4clim_ifs_batch_with_constants_f64,
    diagnose_ac_cloud_model_batch_with_constants_f64,
    diagnose_ac_cloud_model2_batch_with_constants_f64,
    diagnose_cloud_cover_batch_with_constants_f64,
    diagnose_cloud_base_and_levels_batch_with_constants_f64,
    diagnose_precip_type_batch_with_constants_f64,
    diagnose_visibility_batch_with_constants_f64,
    diagnose_sea_fog_batch_with_constants_f64,
    diagnose_icing_batch_with_constants_f64,
    diagnose_cape_cin_batch_with_constants_f64,
    diagnose_convective_base_batch_with_constants_f64,
    diagnose_edmf_pbl_batch_with_constants_f64,
    diagnose_convective_lfs_batch_with_constants_f64,
    diagnose_convective_downdraft_batch_with_constants_f64,
    diagnose_simplified_updraft_batch_with_constants_f64,
    cell_area_km2_batch_f64,
    diagnose_lightning_batch_with_constants_f64,
    diagnose_lightning_nox_batch_with_constants_f64,
    diagnose_lightning_and_nox_batch_with_constants_f64,
    diagnose_convective_env_init_batch_with_constants_f64,
    diagnose_convective_ascent_batch_with_constants_f64,
    diagnose_convective_cloud_diag_batch_with_constants_f64,
    diagnose_low_level_edr_batch_f64,
    diagnose_eddy_diffusivity_batch_with_constants_f64,
    diagnose_sso_setup_batch_with_constants_f64,
    diagnose_sso_profile_batch_with_constants_f64,
    diagnose_sso_drag_batch_with_constants_f64,
    diagnose_spectral_gwd_simplified_batch_with_constants_f64,
    diagnose_surface_canopy_resistance_batch_with_constants_f64
);

macro_rules! define_physics_free_b {
    ($T:ty, $doc:literal, $f0:ident, $f1:ident, $f2:ident, $f3:ident, $f4:ident, $f5:ident, $f6:ident, $f7:ident, $f8:ident, $f9:ident, $f10:ident, $f11:ident, $f12:ident, $f13:ident, $f14:ident, $f15:ident, $f16:ident, $f17:ident, $f18:ident, $f19:ident, $f20:ident, $f21:ident, $f22:ident, $f23:ident, $f24:ident, $f25:ident, $f26:ident, $f27:ident, $f28:ident, $f29:ident, $f30:ident, $f31:ident, $f32:ident, $f33:ident, $f34:ident, $f35:ident, $f36:ident, $f37:ident, $f38:ident, $f39:ident) => {
        #[doc = concat!("Non-generic `", $doc, "` entry point for [`diagnose_surface_evap_partition_batch_with_constants`].")]
        #[allow(clippy::too_many_arguments)]
        #[inline(never)]
        pub fn $f0(wlmx: &[$T], t_lev: &[$T], q_lev: &[$T], p_surf: &[$T], tsk_m1m: &[$T], tsa_m1m: &[$T], qs: &[$T], cfq: &[$T], wetb: &[$T], wetl: &[$T], wetlu: &[$T], weth: &[$T], weths: &[$T], tile: usize, dt: f64, constants: Option<&ThermodynamicConstants>, land_constants: Option<&LandSurfaceConstants>) -> Result<SurfaceEvapPartitionBatch<$T>> {
            diagnose_surface_evap_partition_batch_with_constants::<$T>(wlmx, t_lev, q_lev, p_surf, tsk_m1m, tsa_m1m, qs, cfq, wetb, wetl, wetlu, weth, weths, tile, dt, constants, land_constants)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`diagnose_urban_canyon_albedo_batch_with_constants`].")]
        #[inline(never)]
        pub fn $f1(mu0: &[$T], wall_albedo: Option<&[$T]>, road_albedo: Option<&[$T]>, canyon_hwr: Option<&[$T]>, land_constants: Option<&LandSurfaceConstants>) -> Result<Vec<$T>> {
            diagnose_urban_canyon_albedo_batch_with_constants::<$T>(mu0, wall_albedo, road_albedo, canyon_hwr, land_constants)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`diagnose_surface_kinematic_fluxes_batch_with_constants`].")]
        #[allow(clippy::too_many_arguments)]
        #[inline(never)]
        pub fn $f2(u: &[$T], v: &[$T], t: &[$T], q: &[$T], ps: &[$T], cptgz_lev: &[$T], cpts: &[$T], qs: &[$T], cfm: &[$T], cfh: &[$T], cfq: &[$T], cair: &[$T], csat: &[$T], u_curr: Option<&[$T]>, v_curr: Option<&[$T]>, dt: f64, rvdifts: f64, constants: Option<&ThermodynamicConstants>, land_constants: Option<&LandSurfaceConstants>) -> Result<SurfaceKinematicFluxesBatch<$T>> {
            diagnose_surface_kinematic_fluxes_batch_with_constants::<$T>(u, v, t, q, ps, cptgz_lev, cpts, qs, cfm, cfh, cfq, cair, csat, u_curr, v_curr, dt, rvdifts, constants, land_constants)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`diagnose_skin_conductivity_batch_with_constants`].")]
        #[allow(clippy::too_many_arguments)]
        #[inline(never)]
        pub fn $f3(tskm1m: &[$T], tsrf: &[$T], snm_top: &[$T], snm_total: Option<&[$T]>, rsn_top: &[$T], ldsice: &[bool], ktvl: &[u8], ktvh: &[u8], wsa_top: Option<&[$T]>, ksoty: Option<&[u8]>, rvlamskl: Option<&[$T]>, rvlamsksl: Option<&[$T]>, rvlamskh: Option<&[$T]>, rvlamsksh: Option<&[$T]>, rlambdadrym: Option<&[$T]>, rwsatm: Option<&[$T]>, rlamsat1m: Option<&[$T]>, ntiles: usize, ncol: usize, dt: f64, lsicoup: bool, leskti5: bool, leskti8: bool, constants: Option<&ThermodynamicConstants>, land_constants: Option<&LandSurfaceConstants>) -> Result<Vec<$T>> {
            diagnose_skin_conductivity_batch_with_constants::<$T>(tskm1m, tsrf, snm_top, snm_total, rsn_top, ldsice, ktvl, ktvh, wsa_top, ksoty, rvlamskl, rvlamsksl, rvlamskh, rvlamsksh, rlambdadrym, rwsatm, rlamsat1m, ntiles, ncol, dt, lsicoup, leskti5, leskti8, constants, land_constants)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`diagnose_surface_energy_balance_batch_with_constants`].")]
        #[allow(clippy::too_many_arguments)]
        #[inline(never)]
        pub fn $f4(sskm1m: &[$T], tskm1m: &[$T], qskm1m: &[$T], dqsdt: &[$T], rhochu: &[$T], rhocqu: &[$T], alphal: &[$T], alphas: &[$T], ssrfl: &[$T], frti: &[$T], tsrf: &[$T], lamsk: &[$T], slrfl: &[$T], tskrad: &[$T], emis: &[$T], asl: &[$T], bsl: &[$T], aql: &[$T], bql: &[$T], hlice: Option<&[$T]>, ntiles: usize, ncol: usize, lelwdd: bool, lelwtl: bool, constants: Option<&ThermodynamicConstants>, land_constants: Option<&LandSurfaceConstants>) -> Result<SurfaceEnergyBalanceBatch<$T>> {
            diagnose_surface_energy_balance_batch_with_constants::<$T>(sskm1m, tskm1m, qskm1m, dqsdt, rhochu, rhocqu, alphal, alphas, ssrfl, frti, tsrf, lamsk, slrfl, tskrad, emis, asl, bsl, aql, bql, hlice, ntiles, ncol, lelwdd, lelwtl, constants, land_constants)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`diagnose_surface_gust_batch`].")]
        #[inline(never)]
        pub fn $f5(z0m: &[$T], buom: &[$T], ustar: &[$T], u10m: &[$T], v10m: &[$T]) -> Result<Vec<$T>> {
            diagnose_surface_gust_batch::<$T>(z0m, buom, ustar, u10m, v10m)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`diagnose_surface_gust_batch_with_constants`].")]
        #[inline(never)]
        pub fn $f6(z0m: &[$T], buom: &[$T], ustar: &[$T], u10m: &[$T], v10m: &[$T], land_constants: Option<&LandSurfaceConstants>) -> Result<Vec<$T>> {
            diagnose_surface_gust_batch_with_constants::<$T>(z0m, buom, ustar, u10m, v10m, land_constants)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`diagnose_mcica_generator_batch_with_constants`].")]
        #[allow(clippy::too_many_arguments)]
        #[inline(never)]
        pub fn $f7(pzf: &[$T], pavg_cf: &[$T], pavg_qlw: &[$T], pavg_qiw: &[$T], pavg_qsw: &[$T], pglat: &[$T], pglon: &[$T], prlc_cf: &[$T], prlc_cw: &[$T], psigma_qcw: &[$T], nlev: usize, ncol: usize, nx_loc: usize, ldpph: bool, ldmaxran: bool, xcw_table: Option<&McicaXcwTable>, constants: Option<&McicaConstants>) -> Result<McicaBatch<$T>> {
            diagnose_mcica_generator_batch_with_constants::<$T>(pzf, pavg_cf, pavg_qlw, pavg_qiw, pavg_qsw, pglat, pglon, prlc_cf, prlc_cw, psigma_qcw, nlev, ncol, nx_loc, ldpph, ldmaxran, xcw_table, constants)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`diagnose_mcica_clouds_batch_with_constants`].")]
        #[allow(clippy::too_many_arguments)]
        #[inline(never)]
        pub fn $f8(pnua: &[$T], pliqwcin: &[$T], picewcin: &[$T], psnowcin: &[$T], prlc_cf: &[$T], prlc_cw: &[$T], pglat: &[$T], pglon: &[$T], psigma_qcw: &[$T], pt: &[$T], pap: &[$T], nlev: usize, ncol: usize, nx_loc: usize, ldpph: bool, ldmaxran: bool, xcw_table: Option<&McicaXcwTable>, constants: Option<&McicaConstants>, thermo_constants: Option<&ThermodynamicConstants>) -> Result<McicaBatch<$T>> {
            diagnose_mcica_clouds_batch_with_constants::<$T>(pnua, pliqwcin, picewcin, psnowcin, prlc_cf, prlc_cw, pglat, pglon, psigma_qcw, pt, pap, nlev, ncol, nx_loc, ldpph, ldmaxran, xcw_table, constants, thermo_constants)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`diagnose_hydrometeor_visibility_batch_with_constants`].")]
        #[inline(never)]
        pub fn $f9(rho: &[$T], qr: &[$T], qi: &[$T], qs: &[$T], qg: &[$T], beta_cloud_km: Option<&[$T]>, constants: Option<&MeteoFranceVisibilityConstants>) -> Result<Vec<$T>> {
            diagnose_hydrometeor_visibility_batch_with_constants::<$T>(rho, qr, qi, qs, qg, beta_cloud_km, constants)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`diagnose_dprecips_xfu_batch_with_constants`].")]
        #[inline(never)]
        pub fn $f10(dprecips: &[$T], ndtprec: usize, ncol: usize, stat: PrecipXfuStat, reset: bool, constants: Option<&MeteoFrancePrecipConstants>) -> Result<Vec<$T>> {
            diagnose_dprecips_xfu_batch_with_constants::<$T>(dprecips, ndtprec, ncol, stat, reset, constants)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`satur_batch_with_moist_constants`].")]
        #[inline(never)]
        pub fn $f11(p: &[$T], t: &[$T], flag: SaturFlag, ldphylin: bool, constants: Option<&ThermodynamicConstants>, moist_constants: Option<&MoistThermoConstants>) -> Result<Vec<$T>> {
            satur_batch_with_moist_constants::<$T>(p, t, flag, ldphylin, constants, moist_constants)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`cuadjtq_batch_with_moist_constants`].")]
        #[inline(never)]
        pub fn $f12(p: &[$T], t: &[$T], q: &[$T], mode: CuadjtqMode, ldphylin: bool, constants: Option<&ThermodynamicConstants>, moist_constants: Option<&MoistThermoConstants>) -> Result<(Vec<$T>, Vec<$T>)> {
            cuadjtq_batch_with_moist_constants::<$T>(p, t, q, mode, ldphylin, constants, moist_constants)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`wet_bulb_temperature_batch_with_moist_constants`].")]
        #[inline(never)]
        pub fn $f13(p: &[$T], t: &[$T], q: &[$T], constants: Option<&ThermodynamicConstants>, moist_constants: Option<&MoistThermoConstants>) -> Result<Vec<$T>> {
            wet_bulb_temperature_batch_with_moist_constants::<$T>(p, t, q, constants, moist_constants)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`lcl_batch_with_moist_constants`].")]
        #[inline(never)]
        pub fn $f14(p: &[$T], t: &[$T], q: &[$T], constants: Option<&ThermodynamicConstants>, moist_constants: Option<&MoistThermoConstants>) -> Result<(Vec<$T>, Vec<$T>)> {
            lcl_batch_with_moist_constants::<$T>(p, t, q, constants, moist_constants)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`qsupersatclip_batch_with_moist_constants`].")]
        #[inline(never)]
        pub fn $f15(p: &[$T], t: &[$T], q: &[$T], flag: SaturFlag, constants: Option<&ThermodynamicConstants>, moist_constants: Option<&MoistThermoConstants>) -> Result<Vec<$T>> {
            qsupersatclip_batch_with_moist_constants::<$T>(p, t, q, flag, constants, moist_constants)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`diagnose_pbl_height_batch_with_constants`].")]
        #[allow(clippy::too_many_arguments)]
        #[inline(never)]
        pub fn $f16(u: &[$T], v: &[$T], t: &[$T], q: &[$T], geom: &[$T], nlev: usize, ncol: usize, khfl: Option<&[$T]>, kqfl: Option<&[$T]>, constants: Option<&ThermodynamicConstants>, pbl_constants: Option<&PblConstants>) -> Result<PblHeightBatch<$T>> {
            diagnose_pbl_height_batch_with_constants::<$T>(u, v, t, q, geom, nlev, ncol, khfl, kqfl, constants, pbl_constants)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`diagnose_eis_batch_with_constants`].")]
        #[allow(clippy::too_many_arguments)]
        #[inline(never)]
        pub fn $f17(t_sfc: &[$T], q_sfc: &[$T], p_sfc: &[$T], t_upper: &[$T], p_upper: &[$T], geom_upper: &[$T], p_mid: &[$T], lcl: Option<&[$T]>, constants: Option<&ThermodynamicConstants>, moist_constants: Option<&MoistThermoConstants>, pbl_constants: Option<&PblConstants>) -> Result<EisBatch<$T>> {
            diagnose_eis_batch_with_constants::<$T>(t_sfc, q_sfc, p_sfc, t_upper, p_upper, geom_upper, p_mid, lcl, constants, moist_constants, pbl_constants)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`diagnose_inversion_strength_batch_with_constants`].")]
        #[allow(clippy::too_many_arguments)]
        #[inline(never)]
        pub fn $f18(t: &[$T], q: &[$T], p: &[$T], geom: &[$T], nlev: usize, ncol: usize, k_upper: Option<usize>, k_mid: Option<usize>, lcl: Option<&[$T]>, constants: Option<&ThermodynamicConstants>, moist_constants: Option<&MoistThermoConstants>, pbl_constants: Option<&PblConstants>) -> Result<InversionStrengthBatch<$T>> {
            diagnose_inversion_strength_batch_with_constants::<$T>(t, q, p, geom, nlev, ncol, k_upper, k_mid, lcl, constants, moist_constants, pbl_constants)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`diagnose_convective_velocity_scale_batch_with_constants`].")]
        #[inline(never)]
        pub fn $f19(khfl: &[$T], kqfl: &[$T], t_bot: &[$T], q_bot: &[$T], blh: &[$T], constants: Option<&ThermodynamicConstants>, pbl_constants: Option<&PblConstants>) -> Result<ConvectiveVelocityScaleBatch<$T>> {
            diagnose_convective_velocity_scale_batch_with_constants::<$T>(khfl, kqfl, t_bot, q_bot, blh, constants, pbl_constants)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`diagnose_layer_richardson_batch_with_constants`].")]
        #[allow(clippy::too_many_arguments)]
        #[inline(never)]
        pub fn $f20(u: &[$T], v: &[$T], t: &[$T], q: &[$T], geom: &[$T], nlev: usize, ncol: usize, constants: Option<&ThermodynamicConstants>, pbl_constants: Option<&PblConstants>) -> Result<Vec<$T>> {
            diagnose_layer_richardson_batch_with_constants::<$T>(u, v, t, q, geom, nlev, ncol, constants, pbl_constants)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`diagnose_turbulence_edr_batch_with_constants`].")]
        #[allow(clippy::too_many_arguments)]
        #[inline(never)]
        pub fn $f21(u: &[$T], v: &[$T], tend_udif: &[$T], tend_vdif: &[$T], tenogw_u: &[$T], tenogw_v: &[$T], disscu: &[$T], nlev: usize, ncol: usize, k_top: usize, gwd: Option<&ConvectiveGwdInput<'_, $T>>, constants: Option<&ThermodynamicConstants>, pbl_constants: Option<&PblConstants>) -> Result<TurbulenceEdrBatch<$T>> {
            diagnose_turbulence_edr_batch_with_constants::<$T>(u, v, tend_udif, tend_vdif, tenogw_u, tenogw_v, disscu, nlev, ncol, k_top, gwd, constants, pbl_constants)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`diagnose_cat_ellrod_batch_with_constants`].")]
        #[allow(clippy::too_many_arguments)]
        #[inline(never)]
        pub fn $f22(u: &[$T], v: &[$T], t: &[$T], p: &[$T], geom: &[$T], dudx: &[$T], dvdx: &[$T], vor: &[$T], div: &[$T], nlev: usize, ncol: usize, k_top: usize, ri: Option<&[$T]>, dtdx: Option<&[$T]>, dtdy: Option<&[$T]>, orog: Option<&[$T]>, orog_std: Option<&[$T]>, uv_low: Option<&[$T]>, constants: Option<&ThermodynamicConstants>, pbl_constants: Option<&PblConstants>) -> Result<CatEllrodBatch<$T>> {
            diagnose_cat_ellrod_batch_with_constants::<$T>(u, v, t, p, geom, dudx, dvdx, vor, div, nlev, ncol, k_top, ri, dtdx, dtdy, orog, orog_std, uv_low, constants, pbl_constants)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`diagnose_refractivity_ducting_batch_with_constants`].")]
        #[allow(clippy::too_many_arguments)]
        #[inline(never)]
        pub fn $f23(t: &[$T], q: &[$T], p: &[$T], geom: &[$T], nlev: usize, ncol: usize, return_refractivity: bool, constants: Option<&ThermodynamicConstants>, pbl_constants: Option<&PblConstants>) -> Result<DuctingBatch<$T>> {
            diagnose_refractivity_ducting_batch_with_constants::<$T>(t, q, p, geom, nlev, ncol, return_refractivity, constants, pbl_constants)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`diagnose_tofd_batch_with_constants`].")]
        #[allow(clippy::too_many_arguments)]
        #[inline(never)]
        pub fn $f24(u: &[$T], v: &[$T], geom: &[$T], sigflt: &[$T], nlev: usize, ncol: usize, constants: Option<&ThermodynamicConstants>, pbl_constants: Option<&PblConstants>) -> Result<Vec<$T>> {
            diagnose_tofd_batch_with_constants::<$T>(u, v, geom, sigflt, nlev, ncol, constants, pbl_constants)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`diagnose_cos_sza_batch_with_constants`].")]
        #[allow(clippy::too_many_arguments)]
        #[inline(never)]
        pub fn $f25(sin_lat: &[$T], lon_rad: &[$T], sin_decl: f64, cos_decl: f64, solar_time_rad: f64, timestep_s: f64, nradfr: usize, radiation_timestep: bool, average_sza: bool, centred_time_sza: bool, solar_constants: Option<&SolarZenithConstants>) -> Result<Vec<$T>> {
            diagnose_cos_sza_batch_with_constants::<$T>(sin_lat, lon_rad, sin_decl, cos_decl, solar_time_rad, timestep_s, nradfr, radiation_timestep, average_sza, centred_time_sza, solar_constants)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`diagnose_liquid_effective_radius_batch_with_constants`].")]
        #[allow(clippy::too_many_arguments)]
        #[inline(never)]
        pub fn $f26(pressure: &[$T], temperature: &[$T], cloud_frac: &[$T], q_liq: &[$T], q_rain: &[$T], land_frac: &[$T], ccn_land: Option<&[$T]>, ccn_sea: Option<&[$T]>, pert: Option<&[$T]>, nlev: usize, ncol: usize, scheme: LiquidEffectiveRadiusScheme, use_ccn_land_field: bool, use_ccn_sea_field: bool, liq_constants: Option<&LiquidEffectiveRadiusConstants>, constants: Option<&ThermodynamicConstants>) -> Result<Vec<$T>> {
            diagnose_liquid_effective_radius_batch_with_constants::<$T>(pressure, temperature, cloud_frac, q_liq, q_rain, land_frac, ccn_land, ccn_sea, pert, nlev, ncol, scheme, use_ccn_land_field, use_ccn_sea_field, liq_constants, constants)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`diagnose_ice_effective_radius_batch_with_constants`].")]
        #[allow(clippy::too_many_arguments)]
        #[inline(never)]
        pub fn $f27(pressure: &[$T], temperature: &[$T], cloud_frac: &[$T], q_ice: &[$T], q_snow: &[$T], sin_lat: &[$T], pert: Option<&[$T]>, nlev: usize, ncol: usize, scheme: IceEffectiveRadiusScheme, lat_varying_min_ice: bool, pertpar: bool, ice_constants: Option<&IceEffectiveRadiusConstants>, constants: Option<&ThermodynamicConstants>) -> Result<Vec<$T>> {
            diagnose_ice_effective_radius_batch_with_constants::<$T>(pressure, temperature, cloud_frac, q_ice, q_snow, sin_lat, pert, nlev, ncol, scheme, lat_varying_min_ice, pertpar, ice_constants, constants)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`diagnose_cdnc_activation_batch_with_constants`].")]
        #[allow(clippy::too_many_arguments)]
        #[inline(never)]
        pub fn $f28(aero_ss: &[$T], aero_om: &[$T], aero_bc: &[$T], aero_su: &[$T], aero_du: &[$T], pt: &[$T], pap: &[$T], pl: &[$T], pi: &[$T], pa: &[$T], nlev: usize, ncol: usize, warm_phase: bool, ice_phase: bool, cdnc_constants: Option<&CdncActivationConstants>, constants: Option<&ThermodynamicConstants>) -> Result<CdncActivationBatch<$T>> {
            diagnose_cdnc_activation_batch_with_constants::<$T>(aero_ss, aero_om, aero_bc, aero_su, aero_du, pt, pap, pl, pi, pa, nlev, ncol, warm_phase, ice_phase, cdnc_constants, constants)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`diagnose_cdnc_activation_climatology_batch_with_constants`].")]
        #[allow(clippy::too_many_arguments)]
        #[inline(never)]
        pub fn $f29(qaer_su: &[$T], qaer_ss: &[$T], qaer_dd: &[$T], qaer_bc: &[$T], paph: &[$T], pap: &[$T], pt: &[$T], pq: &[$T], pqsat: Option<&[$T]>, pl: &[$T], pi: &[$T], pa: &[$T], nlev: usize, ncol: usize, warm_phase: bool, ice_phase: bool, cdnc_constants: Option<&CdncActivationConstants>, constants: Option<&ThermodynamicConstants>) -> Result<CdncActivationBatch<$T>> {
            diagnose_cdnc_activation_climatology_batch_with_constants::<$T>(qaer_su, qaer_ss, qaer_dd, qaer_bc, paph, pap, pt, pq, pqsat, pl, pi, pa, nlev, ncol, warm_phase, ice_phase, cdnc_constants, constants)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`diagnose_cloud_supersatcheck_batch_with_constants`].")]
        #[allow(clippy::too_many_arguments)]
        #[inline(never)]
        pub fn $f30(t: &[$T], q: &[$T], a: &[$T], p: &[$T], ps: &[$T], dt: f64, partition: SupersatPhasePartition, constants: Option<&ThermodynamicConstants>, moist_constants: Option<&MoistThermoConstants>, cloud_constants: Option<&CloudSatAdjConstants>) -> Result<SupersatCheckBatch<$T>> {
            diagnose_cloud_supersatcheck_batch_with_constants::<$T>(t, q, a, p, ps, dt, partition, constants, moist_constants, cloud_constants)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`diagnose_supsat_batch_with_constants`].")]
        #[allow(clippy::too_many_arguments)]
        #[inline(never)]
        pub fn $f31(t: &[$T], q: &[$T], a: &[$T], p: &[$T], p_h: &[$T], pcen_t: Option<&[$T]>, pcen_q: Option<&[$T]>, pcen_a: Option<&[$T]>, pten_t: Option<&[$T]>, pten_q: Option<&[$T]>, pten_a: Option<&[$T]>, pten_ql: Option<&[$T]>, pten_qi: Option<&[$T]>, nlev: usize, ncol: usize, dt: f64, top_level: usize, partition: SupersatPhasePartition, constants: Option<&ThermodynamicConstants>, moist_constants: Option<&MoistThermoConstants>, cloud_constants: Option<&CloudSatAdjConstants>) -> Result<SupsatTendencyBatch<$T>> {
            diagnose_supsat_batch_with_constants::<$T>(t, q, a, p, p_h, pcen_t, pcen_q, pcen_a, pten_t, pten_q, pten_a, pten_ql, pten_qi, nlev, ncol, dt, top_level, partition, constants, moist_constants, cloud_constants)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`diagnose_cloud_satadj_batch_with_constants`].")]
        #[allow(clippy::too_many_arguments)]
        #[inline(never)]
        pub fn $f32(p: &[$T], p_h: &[$T], t: &[$T], q: &[$T], a: &[$T], ql: &[$T], qi: &[$T], cml_t: Option<&[$T]>, cml_q: Option<&[$T]>, cml_a: Option<&[$T]>, cml_l: Option<&[$T]>, cml_i: Option<&[$T]>, hrsw: Option<&[$T]>, hrlw: Option<&[$T]>, vdf_t: Option<&[$T]>, vdf_q: Option<&[$T]>, ludeli_q: Option<&[$T]>, ludeli_t: Option<&[$T]>, vervel: Option<&[$T]>, nlev: usize, ncol: usize, dt: f64, top_level: usize, constants: Option<&ThermodynamicConstants>, moist_constants: Option<&MoistThermoConstants>, cloud_constants: Option<&CloudSatAdjConstants>) -> Result<CloudSatAdjBatch<$T>> {
            diagnose_cloud_satadj_batch_with_constants::<$T>(p, p_h, t, q, a, ql, qi, cml_t, cml_q, cml_a, cml_l, cml_i, hrsw, hrlw, vdf_t, vdf_q, ludeli_q, ludeli_t, vervel, nlev, ncol, dt, top_level, constants, moist_constants, cloud_constants)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`diagnose_height_wind_batch_with_constants`].")]
        #[allow(clippy::too_many_arguments)]
        #[inline(never)]
        pub fn $f33(u: &[$T], v: &[$T], geopotential: &[$T], height: HeightTarget<'_, $T>, nlev: usize, ncol: usize, constants: Option<&ThermodynamicConstants>, blending_constants: Option<&SurfaceBlendingConstants>) -> Result<HeightWindBatch<$T>> {
            diagnose_height_wind_batch_with_constants::<$T>(u, v, geopotential, height, nlev, ncol, constants, blending_constants)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`diagnose_blending_wind_batch_with_constants`].")]
        #[allow(clippy::too_many_arguments)]
        #[inline(never)]
        pub fn $f34(u: &[$T], v: &[$T], geopotential: &[$T], blending_height: HeightTarget<'_, $T>, u_curr: Option<&[$T]>, v_curr: Option<&[$T]>, nlev: usize, ncol: usize, constants: Option<&ThermodynamicConstants>, blending_constants: Option<&SurfaceBlendingConstants>) -> Result<Vec<$T>> {
            diagnose_blending_wind_batch_with_constants::<$T>(u, v, geopotential, blending_height, u_curr, v_curr, nlev, ncol, constants, blending_constants)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`sea_roughness_batch_with_surface_constants`].")]
        #[inline(never)]
        pub fn $f35(u_star: &[$T], charnock: Option<f64>, sea_state_heat: bool, charnock_hq: Option<f64>, constants: Option<&ThermodynamicConstants>, surface_constants: Option<&SurfaceLayerConstants>) -> Result<(Vec<$T>, Vec<$T>, Vec<$T>)> {
            sea_roughness_batch_with_surface_constants::<$T>(u_star, charnock, sea_state_heat, charnock_hq, constants, surface_constants)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`monin_obukhov_from_fluxes_batch_with_surface_constants`].")]
        #[allow(clippy::too_many_arguments)]
        #[inline(never)]
        pub fn $f36(sshf: &[$T], slhf: &[$T], ewss: &[$T], nsss: &[$T], t_ref: &[$T], q_ref: &[$T], ps: &[$T], z_m: &[$T], cfg: &MoninObukhovFluxConfig, constants: Option<&ThermodynamicConstants>, surface_constants: Option<&SurfaceLayerConstants>) -> Result<MoninObukhovFluxBatch<$T>> {
            monin_obukhov_from_fluxes_batch_with_surface_constants::<$T>(sshf, slhf, ewss, nsss, t_ref, q_ref, ps, z_m, cfg, constants, surface_constants)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`monin_obukhov_from_profile_batch_with_surface_constants`].")]
        #[allow(clippy::too_many_arguments)]
        #[inline(never)]
        pub fn $f37(u: &[$T], v: &[$T], t: &[$T], q: &[$T], ps: &[$T], geomlev: &[$T], cptgzlev: &[$T], cpts: &[$T], qsam: &[$T], z0m: &[$T], z0h: &[$T], z0q: &[$T], buom: &[$T], ucurr: Option<&[$T]>, vcurr: Option<&[$T]>, init_zdl: Option<&[$T]>, cfg: &MoninObukhovProfileConfig, constants: Option<&ThermodynamicConstants>, surface_constants: Option<&SurfaceLayerConstants>) -> Result<MoninObukhovProfileBatch<$T>> {
            monin_obukhov_from_profile_batch_with_surface_constants::<$T>(u, v, t, q, ps, geomlev, cptgzlev, cpts, qsam, z0m, z0h, z0q, buom, ucurr, vcurr, init_zdl, cfg, constants, surface_constants)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`diagnose_screen_level_batch_with_surface_constants`].")]
        #[allow(clippy::too_many_arguments)]
        #[inline(never)]
        pub fn $f38(u: &[$T], v: &[$T], q: &[$T], geomlev: &[$T], cpts: &[$T], cptgzlev: &[$T], ps: &[$T], z0m: &[$T], zdl_wind: &[$T], z0ms: &[$T], z0h: &[$T], z0q: &[$T], zdl: &[$T], qsa: &[$T], pblend: Option<&[$T]>, fblend: Option<&[$T]>, ucurr: Option<&[$T]>, vcurr: Option<&[$T]>, lwind: bool, constants: Option<&ThermodynamicConstants>, surface_constants: Option<&SurfaceLayerConstants>, moist_constants: Option<&MoistThermoConstants>) -> Result<ScreenLevelBatch<$T>> {
            diagnose_screen_level_batch_with_surface_constants::<$T>(u, v, q, geomlev, cpts, cptgzlev, ps, z0m, zdl_wind, z0ms, z0h, z0q, zdl, qsa, pblend, fblend, ucurr, vcurr, lwind, constants, surface_constants, moist_constants)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`diagnose_ocean_skin_batch_with_surface_constants`].")]
        #[allow(clippy::too_many_arguments)]
        #[inline(never)]
        pub fn $f39(ssr: &[$T], slr: &[$T], sshf: &[$T], slhf: &[$T], ewss: &[$T], nsss: &[$T], u: &[$T], v: &[$T], t_skin_prev: &[$T], sst: &[$T], u_stokes: Option<&[$T]>, v_stokes: Option<&[$T]>, cfg: &OceanSkinConfig, constants: Option<&ThermodynamicConstants>, surface_constants: Option<&SurfaceLayerConstants>) -> Result<OceanSkinBatch<$T>> {
            diagnose_ocean_skin_batch_with_surface_constants::<$T>(ssr, slr, sshf, slhf, ewss, nsss, u, v, t_skin_prev, sst, u_stokes, v_stokes, cfg, constants, surface_constants)
        }

    };
}

define_physics_free_b!(
    f32,
    "f32",
    diagnose_surface_evap_partition_batch_with_constants_f32,
    diagnose_urban_canyon_albedo_batch_with_constants_f32,
    diagnose_surface_kinematic_fluxes_batch_with_constants_f32,
    diagnose_skin_conductivity_batch_with_constants_f32,
    diagnose_surface_energy_balance_batch_with_constants_f32,
    diagnose_surface_gust_batch_f32,
    diagnose_surface_gust_batch_with_constants_f32,
    diagnose_mcica_generator_batch_with_constants_f32,
    diagnose_mcica_clouds_batch_with_constants_f32,
    diagnose_hydrometeor_visibility_batch_with_constants_f32,
    diagnose_dprecips_xfu_batch_with_constants_f32,
    satur_batch_with_moist_constants_f32,
    cuadjtq_batch_with_moist_constants_f32,
    wet_bulb_temperature_batch_with_moist_constants_f32,
    lcl_batch_with_moist_constants_f32,
    qsupersatclip_batch_with_moist_constants_f32,
    diagnose_pbl_height_batch_with_constants_f32,
    diagnose_eis_batch_with_constants_f32,
    diagnose_inversion_strength_batch_with_constants_f32,
    diagnose_convective_velocity_scale_batch_with_constants_f32,
    diagnose_layer_richardson_batch_with_constants_f32,
    diagnose_turbulence_edr_batch_with_constants_f32,
    diagnose_cat_ellrod_batch_with_constants_f32,
    diagnose_refractivity_ducting_batch_with_constants_f32,
    diagnose_tofd_batch_with_constants_f32,
    diagnose_cos_sza_batch_with_constants_f32,
    diagnose_liquid_effective_radius_batch_with_constants_f32,
    diagnose_ice_effective_radius_batch_with_constants_f32,
    diagnose_cdnc_activation_batch_with_constants_f32,
    diagnose_cdnc_activation_climatology_batch_with_constants_f32,
    diagnose_cloud_supersatcheck_batch_with_constants_f32,
    diagnose_supsat_batch_with_constants_f32,
    diagnose_cloud_satadj_batch_with_constants_f32,
    diagnose_height_wind_batch_with_constants_f32,
    diagnose_blending_wind_batch_with_constants_f32,
    sea_roughness_batch_with_surface_constants_f32,
    monin_obukhov_from_fluxes_batch_with_surface_constants_f32,
    monin_obukhov_from_profile_batch_with_surface_constants_f32,
    diagnose_screen_level_batch_with_surface_constants_f32,
    diagnose_ocean_skin_batch_with_surface_constants_f32
);
define_physics_free_b!(
    f64,
    "f64",
    diagnose_surface_evap_partition_batch_with_constants_f64,
    diagnose_urban_canyon_albedo_batch_with_constants_f64,
    diagnose_surface_kinematic_fluxes_batch_with_constants_f64,
    diagnose_skin_conductivity_batch_with_constants_f64,
    diagnose_surface_energy_balance_batch_with_constants_f64,
    diagnose_surface_gust_batch_f64,
    diagnose_surface_gust_batch_with_constants_f64,
    diagnose_mcica_generator_batch_with_constants_f64,
    diagnose_mcica_clouds_batch_with_constants_f64,
    diagnose_hydrometeor_visibility_batch_with_constants_f64,
    diagnose_dprecips_xfu_batch_with_constants_f64,
    satur_batch_with_moist_constants_f64,
    cuadjtq_batch_with_moist_constants_f64,
    wet_bulb_temperature_batch_with_moist_constants_f64,
    lcl_batch_with_moist_constants_f64,
    qsupersatclip_batch_with_moist_constants_f64,
    diagnose_pbl_height_batch_with_constants_f64,
    diagnose_eis_batch_with_constants_f64,
    diagnose_inversion_strength_batch_with_constants_f64,
    diagnose_convective_velocity_scale_batch_with_constants_f64,
    diagnose_layer_richardson_batch_with_constants_f64,
    diagnose_turbulence_edr_batch_with_constants_f64,
    diagnose_cat_ellrod_batch_with_constants_f64,
    diagnose_refractivity_ducting_batch_with_constants_f64,
    diagnose_tofd_batch_with_constants_f64,
    diagnose_cos_sza_batch_with_constants_f64,
    diagnose_liquid_effective_radius_batch_with_constants_f64,
    diagnose_ice_effective_radius_batch_with_constants_f64,
    diagnose_cdnc_activation_batch_with_constants_f64,
    diagnose_cdnc_activation_climatology_batch_with_constants_f64,
    diagnose_cloud_supersatcheck_batch_with_constants_f64,
    diagnose_supsat_batch_with_constants_f64,
    diagnose_cloud_satadj_batch_with_constants_f64,
    diagnose_height_wind_batch_with_constants_f64,
    diagnose_blending_wind_batch_with_constants_f64,
    sea_roughness_batch_with_surface_constants_f64,
    monin_obukhov_from_fluxes_batch_with_surface_constants_f64,
    monin_obukhov_from_profile_batch_with_surface_constants_f64,
    diagnose_screen_level_batch_with_surface_constants_f64,
    diagnose_ocean_skin_batch_with_surface_constants_f64
);

macro_rules! define_visibility_aerosol_concrete {
    ($T:ty, $doc:literal, $zero_fn:ident, $cams_fn:ident) => {
        #[doc = concat!("Non-generic `", $doc, "` entry point for [`diagnose_visibility_with_concrete_aerosol_model_batch_with_constants`] with [`ZeroAerosolExtinction`].")]
        #[allow(clippy::too_many_arguments)]
        #[inline(never)]
        pub fn $zero_fn(
            p: &[$T],
            t: &[$T],
            ql: &[$T],
            qi: &[$T],
            qr: &[$T],
            qs: &[$T],
            rh: &[$T],
            aer_mass_conc: &[$T],
            algorithm: VisibilityAlgorithm,
            aerosol_model: &ZeroAerosolExtinction,
            constants: Option<&ThermodynamicConstants>,
            cloud_fog_constants: Option<&CloudFogConstants>,
        ) -> Result<VisibilityBatch<$T>> {
            diagnose_visibility_with_concrete_aerosol_model_batch_with_constants::<$T, ZeroAerosolExtinction>(
                p, t, ql, qi, qr, qs, rh, aer_mass_conc, algorithm, aerosol_model, constants, cloud_fog_constants,
            )
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`diagnose_visibility_with_concrete_aerosol_model_batch_with_constants`] with [`CamsHygroscopicExtinction`].")]
        #[allow(clippy::too_many_arguments)]
        #[inline(never)]
        pub fn $cams_fn(
            p: &[$T],
            t: &[$T],
            ql: &[$T],
            qi: &[$T],
            qr: &[$T],
            qs: &[$T],
            rh: &[$T],
            aer_mass_conc: &[$T],
            algorithm: VisibilityAlgorithm,
            aerosol_model: &CamsHygroscopicExtinction,
            constants: Option<&ThermodynamicConstants>,
            cloud_fog_constants: Option<&CloudFogConstants>,
        ) -> Result<VisibilityBatch<$T>> {
            diagnose_visibility_with_concrete_aerosol_model_batch_with_constants::<$T, CamsHygroscopicExtinction>(
                p, t, ql, qi, qr, qs, rh, aer_mass_conc, algorithm, aerosol_model, constants, cloud_fog_constants,
            )
        }
    };
}

define_visibility_aerosol_concrete!(
    f32,
    "f32",
    diagnose_visibility_with_zero_aerosol_model_batch_with_constants_f32,
    diagnose_visibility_with_cams_aerosol_model_batch_with_constants_f32
);
define_visibility_aerosol_concrete!(
    f64,
    "f64",
    diagnose_visibility_with_zero_aerosol_model_batch_with_constants_f64,
    diagnose_visibility_with_cams_aerosol_model_batch_with_constants_f64
);

/// Non-generic `f32` entry point for [`diagnose_upper_level_edr_batch`].
#[allow(clippy::too_many_arguments)]
#[inline(never)]
pub fn diagnose_upper_level_edr_batch_f32(
    u: &[f32],
    v: &[f32],
    tend_udif: &[f32],
    tend_vdif: &[f32],
    tenogw_u: &[f32],
    tenogw_v: &[f32],
    disscu: &[f32],
    nlev: usize,
    ncol: usize,
    k_top: usize,
    compute_ellrod: bool,
    severe_turb_opt: bool,
    grad: Option<&UpperGradKinematicsInput<'_, f32>>,
    ri: Option<&[f32]>,
    f3d: Option<&UpperF3dInput<'_, f32>>,
    gwd: Option<&UpperConvectiveGwdInput<'_, f32>>,
    thermo_constants: Option<&ThermodynamicConstants>,
    edr_constants: Option<&UpperLevelEdrConstants>,
) -> Result<UpperLevelEdrBatch<f32>> {
    diagnose_upper_level_edr_batch::<f32>(
        u,
        v,
        tend_udif,
        tend_vdif,
        tenogw_u,
        tenogw_v,
        disscu,
        nlev,
        ncol,
        k_top,
        compute_ellrod,
        severe_turb_opt,
        grad,
        ri,
        f3d,
        gwd,
        thermo_constants,
        edr_constants,
    )
}

/// Non-generic `f32` entry point for [`diagnose_multilayer_edr_batch`].
#[inline(never)]
pub fn diagnose_multilayer_edr_batch_f32(
    pressure: PressureLevels<'_, f32>,
    indices: &MultiLayerCatIndices<'_, f32>,
    nlev: usize,
    ncol: usize,
    constants: Option<&MultiLayerEdrConstants>,
) -> Result<MultiLayerEdrBatch<f32>> {
    diagnose_multilayer_edr_batch::<f32>(pressure, indices, nlev, ncol, constants)
}

macro_rules! impl_physics_streaming_concrete {
    ($T:ty, $doc:literal, $new:ident, $feed:ident, $fin:ident, $finc:ident, $set_cb:ident, $set_sf:ident, $set_flx:ident, $set_lcl:ident) => {
        impl StreamingCloudCoverAccumulator<$T> {
            #[doc = concat!("Non-generic `", $doc, "` entry point for [`StreamingCloudCoverAccumulator::new`].")]
            #[allow(clippy::too_many_arguments)]
            #[inline(never)]
            pub fn $new(
                nlev: usize,
                ncol: usize,
                p_sfc: &[$T],
                scheme: CloudOverlapScheme,
                decorr_lat_mode: DecorrLatMode,
                lat_rad: Option<&[$T]>,
                constants: Option<&ThermodynamicConstants>,
                cloud_fog_constants: Option<&CloudFogConstants>,
            ) -> Result<Self> {
                Self::new(nlev, ncol, p_sfc, scheme, decorr_lat_mode, lat_rad, constants, cloud_fog_constants)
            }

            #[doc = concat!("Non-generic `", $doc, "` entry point for [`StreamingCloudCoverAccumulator::feed_chunk`].")]
            #[inline(never)]
            pub fn $feed(
                &mut self,
                p_half_top: &[$T],
                cc: &[$T],
                p_mid: Option<&[$T]>,
                t: Option<&[$T]>,
                k_start: usize,
                k_stop: usize,
            ) -> Result<bool> {
                self.feed_chunk(p_half_top, cc, p_mid, t, k_start, k_stop)
            }

            #[doc = concat!("Non-generic `", $doc, "` entry point for [`StreamingAccumulator::finalize`].")]
            #[inline(never)]
            pub fn $fin(&self) -> Result<CloudCoverBatch<$T>> {
                <Self as StreamingAccumulator>::finalize(self)
            }

            #[doc = concat!("Non-generic `", $doc, "` entry point for [`StreamingAccumulator::finalize_with_consume`].")]
            #[inline(never)]
            pub fn $finc(&mut self, consume: bool) -> Result<CloudCoverBatch<$T>> {
                <Self as StreamingAccumulator>::finalize_with_consume(self, consume)
            }
        }

        impl StreamingCloudBaseAccumulator<$T> {
            #[doc = concat!("Non-generic `", $doc, "` entry point for [`StreamingCloudBaseAccumulator::new`].")]
            #[inline(never)]
            pub fn $new(
                nlev: usize,
                ncol: usize,
                constants: Option<&ThermodynamicConstants>,
                cloud_fog_constants: Option<&CloudFogConstants>,
            ) -> Result<Self> {
                Self::new(nlev, ncol, constants, cloud_fog_constants)
            }

            #[doc = concat!("Non-generic `", $doc, "` entry point for [`StreamingCloudBaseAccumulator::set_convective_base`].")]
            #[inline(never)]
            pub fn $set_cb(&mut self, cbase_conv_m: &[$T]) -> Result<()> {
                self.set_convective_base(cbase_conv_m)
            }

            #[doc = concat!("Non-generic `", $doc, "` entry point for [`StreamingCloudBaseAccumulator::feed_chunk`].")]
            #[allow(clippy::too_many_arguments)]
            #[inline(never)]
            pub fn $feed(
                &mut self,
                p: &[$T],
                t: &[$T],
                q: &[$T],
                ql: &[$T],
                qi: &[$T],
                cc: &[$T],
                geom: &[$T],
                k_start: usize,
                k_stop: usize,
            ) -> Result<bool> {
                self.feed_chunk(p, t, q, ql, qi, cc, geom, k_start, k_stop)
            }

            #[doc = concat!("Non-generic `", $doc, "` entry point for [`StreamingAccumulator::finalize`].")]
            #[inline(never)]
            pub fn $fin(&self) -> Result<CloudBaseLevelsBatch<$T>> {
                <Self as StreamingAccumulator>::finalize(self)
            }

            #[doc = concat!("Non-generic `", $doc, "` entry point for [`StreamingAccumulator::finalize_with_consume`].")]
            #[inline(never)]
            pub fn $finc(&mut self, consume: bool) -> Result<CloudBaseLevelsBatch<$T>> {
                <Self as StreamingAccumulator>::finalize_with_consume(self, consume)
            }
        }

        impl StreamingSeaFogAccumulator<$T> {
            #[doc = concat!("Non-generic `", $doc, "` entry point for [`StreamingSeaFogAccumulator::new`].")]
            #[inline(never)]
            pub fn $new(
                nlev: usize,
                ncol: usize,
                algorithm: VisibilityAlgorithm,
                constants: Option<&ThermodynamicConstants>,
                moist_constants: Option<&MoistThermoConstants>,
                cloud_fog_constants: Option<&CloudFogConstants>,
            ) -> Result<Self> {
                Self::new(nlev, ncol, algorithm, constants, moist_constants, cloud_fog_constants)
            }

            #[doc = concat!("Non-generic `", $doc, "` entry point for [`StreamingSeaFogAccumulator::set_surface_context`].")]
            #[inline(never)]
            pub fn $set_sf(
                &mut self,
                sst: Option<&[$T]>,
                aer_ext_sfc: Option<&[$T]>,
                eis: Option<&[$T]>,
            ) -> Result<()> {
                self.set_surface_context(sst, aer_ext_sfc, eis)
            }

            #[doc = concat!("Non-generic `", $doc, "` entry point for [`StreamingSeaFogAccumulator::feed_chunk`].")]
            #[allow(clippy::too_many_arguments)]
            #[inline(never)]
            pub fn $feed(
                &mut self,
                t: &[$T],
                q: &[$T],
                p: &[$T],
                geom: &[$T],
                ql: &[$T],
                qi: &[$T],
                qr: &[$T],
                qs: &[$T],
                cc: &[$T],
                dp: Option<&[$T]>,
                k_start: usize,
                k_stop: usize,
            ) -> Result<bool> {
                self.feed_chunk(t, q, p, geom, ql, qi, qr, qs, cc, dp, k_start, k_stop)
            }

            #[doc = concat!("Non-generic `", $doc, "` entry point for [`StreamingAccumulator::finalize`].")]
            #[inline(never)]
            pub fn $fin(&self) -> Result<SeaFogBatch<$T>> {
                <Self as StreamingAccumulator>::finalize(self)
            }

            #[doc = concat!("Non-generic `", $doc, "` entry point for [`StreamingAccumulator::finalize_with_consume`].")]
            #[inline(never)]
            pub fn $finc(&mut self, consume: bool) -> Result<SeaFogBatch<$T>> {
                <Self as StreamingAccumulator>::finalize_with_consume(self, consume)
            }
        }

        impl StreamingLightningAccumulator<$T> {
            #[doc = concat!("Non-generic `", $doc, "` entry point for [`StreamingLightningAccumulator::new`].")]
            #[allow(clippy::too_many_arguments)]
            #[inline(never)]
            pub fn $new(
                nlev: usize,
                ncol: usize,
                mode: LightningMode,
                p_sfc: &[$T],
                geoh_sfc: &[$T],
                pgaw: &[$T],
                cape: &[$T],
                ldcum: &[bool],
                ldland: &[bool],
                kcbot: &[u32],
                kctop: &[u32],
                constants: Option<&ThermodynamicConstants>,
                conv_constants: Option<&ConvectionConstants>,
            ) -> Result<Self> {
                Self::new(nlev, ncol, mode, p_sfc, geoh_sfc, pgaw, cape, ldcum, ldland, kcbot, kctop, constants, conv_constants)
            }

            #[doc = concat!("Non-generic `", $doc, "` entry point for [`StreamingLightningAccumulator::feed_chunk`].")]
            #[allow(clippy::too_many_arguments)]
            #[inline(never)]
            pub fn $feed(
                &mut self,
                p: &[$T],
                t: &[$T],
                plu: &[$T],
                pmfu: &[$T],
                p_half_top: &[$T],
                geoh_top: &[$T],
                geof: &[$T],
                pfplcl_bot: &[$T],
                pfplcn_bot: &[$T],
                pqpfroz: Option<&[$T]>,
                k_start: usize,
                k_stop: usize,
            ) -> Result<bool> {
                self.feed_chunk(p, t, plu, pmfu, p_half_top, geoh_top, geof, pfplcl_bot, pfplcn_bot, pqpfroz, k_start, k_stop)
            }

            #[doc = concat!("Non-generic `", $doc, "` entry point for [`StreamingAccumulator::finalize`].")]
            #[inline(never)]
            pub fn $fin(&self) -> Result<LightningBatch<$T>> {
                <Self as StreamingAccumulator>::finalize(self)
            }

            #[doc = concat!("Non-generic `", $doc, "` entry point for [`StreamingAccumulator::finalize_with_consume`].")]
            #[inline(never)]
            pub fn $finc(&mut self, consume: bool) -> Result<LightningBatch<$T>> {
                <Self as StreamingAccumulator>::finalize_with_consume(self, consume)
            }
        }

        impl StreamingPblHeightAccumulator<$T> {
            #[doc = concat!("Non-generic `", $doc, "` entry point for [`StreamingPblHeightAccumulator::new`].")]
            #[inline(never)]
            pub fn $new(
                nlev: usize,
                ncol: usize,
                constants: Option<&ThermodynamicConstants>,
                pbl_constants: Option<&PblConstants>,
            ) -> Result<Self> {
                Self::new(nlev, ncol, constants, pbl_constants)
            }

            #[doc = concat!("Non-generic `", $doc, "` entry point for [`StreamingPblHeightAccumulator::set_surface_fluxes`].")]
            #[inline(never)]
            pub fn $set_flx(&mut self, khfl: &[$T], kqfl: &[$T]) -> Result<()> {
                self.set_surface_fluxes(khfl, kqfl)
            }

            #[doc = concat!("Non-generic `", $doc, "` entry point for [`StreamingPblHeightAccumulator::feed_chunk`].")]
            #[allow(clippy::too_many_arguments)]
            #[inline(never)]
            pub fn $feed(
                &mut self,
                u: &[$T],
                v: &[$T],
                t: &[$T],
                q: &[$T],
                geom: &[$T],
                k_start: usize,
                k_stop: usize,
            ) -> Result<bool> {
                self.feed_chunk(u, v, t, q, geom, k_start, k_stop)
            }

            #[doc = concat!("Non-generic `", $doc, "` entry point for [`StreamingAccumulator::finalize`].")]
            #[inline(never)]
            pub fn $fin(&self) -> Result<PblHeightBatch<$T>> {
                <Self as StreamingAccumulator>::finalize(self)
            }

            #[doc = concat!("Non-generic `", $doc, "` entry point for [`StreamingAccumulator::finalize_with_consume`].")]
            #[inline(never)]
            pub fn $finc(&mut self, consume: bool) -> Result<PblHeightBatch<$T>> {
                <Self as StreamingAccumulator>::finalize_with_consume(self, consume)
            }
        }

        impl StreamingInversionAccumulator<$T> {
            #[doc = concat!("Non-generic `", $doc, "` entry point for [`StreamingInversionAccumulator::new`].")]
            #[allow(clippy::too_many_arguments)]
            #[inline(never)]
            pub fn $new(
                nlev: usize,
                ncol: usize,
                k_upper: Option<usize>,
                k_mid: Option<usize>,
                constants: Option<&ThermodynamicConstants>,
                moist_constants: Option<&MoistThermoConstants>,
                pbl_constants: Option<&PblConstants>,
            ) -> Result<Self> {
                Self::new(nlev, ncol, k_upper, k_mid, constants, moist_constants, pbl_constants)
            }

            #[doc = concat!("Non-generic `", $doc, "` entry point for [`StreamingInversionAccumulator::set_lcl`].")]
            #[inline(never)]
            pub fn $set_lcl(&mut self, lcl: &[$T]) -> Result<()> {
                self.set_lcl(lcl)
            }

            #[doc = concat!("Non-generic `", $doc, "` entry point for [`StreamingInversionAccumulator::feed_chunk`].")]
            #[inline(never)]
            pub fn $feed(
                &mut self,
                t: &[$T],
                q: &[$T],
                p: &[$T],
                geom: &[$T],
                k_start: usize,
                k_stop: usize,
            ) -> Result<bool> {
                self.feed_chunk(t, q, p, geom, k_start, k_stop)
            }

            #[doc = concat!("Non-generic `", $doc, "` entry point for [`StreamingAccumulator::finalize`].")]
            #[inline(never)]
            pub fn $fin(&self) -> Result<InversionStrengthBatch<$T>> {
                <Self as StreamingAccumulator>::finalize(self)
            }

            #[doc = concat!("Non-generic `", $doc, "` entry point for [`StreamingAccumulator::finalize_with_consume`].")]
            #[inline(never)]
            pub fn $finc(&mut self, consume: bool) -> Result<InversionStrengthBatch<$T>> {
                <Self as StreamingAccumulator>::finalize_with_consume(self, consume)
            }
        }

        impl StreamingDuctingAccumulator<$T> {
            #[doc = concat!("Non-generic `", $doc, "` entry point for [`StreamingDuctingAccumulator::new`].")]
            #[inline(never)]
            pub fn $new(
                nlev: usize,
                ncol: usize,
                constants: Option<&ThermodynamicConstants>,
                pbl_constants: Option<&PblConstants>,
            ) -> Result<Self> {
                Self::new(nlev, ncol, constants, pbl_constants)
            }

            #[doc = concat!("Non-generic `", $doc, "` entry point for [`StreamingDuctingAccumulator::feed_chunk`].")]
            #[inline(never)]
            pub fn $feed(
                &mut self,
                t: &[$T],
                q: &[$T],
                p: &[$T],
                geom: &[$T],
                k_start: usize,
                k_stop: usize,
            ) -> Result<bool> {
                self.feed_chunk(t, q, p, geom, k_start, k_stop)
            }

            #[doc = concat!("Non-generic `", $doc, "` entry point for [`StreamingAccumulator::finalize`].")]
            #[inline(never)]
            pub fn $fin(&self) -> Result<DuctingBatch<$T>> {
                <Self as StreamingAccumulator>::finalize(self)
            }

            #[doc = concat!("Non-generic `", $doc, "` entry point for [`StreamingAccumulator::finalize_with_consume`].")]
            #[inline(never)]
            pub fn $finc(&mut self, consume: bool) -> Result<DuctingBatch<$T>> {
                <Self as StreamingAccumulator>::finalize_with_consume(self, consume)
            }
        }
    };
}

impl_physics_streaming_concrete!(
    f32,
    "f32",
    new_f32,
    feed_chunk_f32,
    finalize_f32,
    finalize_with_consume_f32,
    set_convective_base_f32,
    set_surface_context_f32,
    set_surface_fluxes_f32,
    set_lcl_f32
);

impl_physics_streaming_concrete!(
    f64,
    "f64",
    new_f64,
    feed_chunk_f64,
    finalize_f64,
    finalize_with_consume_f64,
    set_convective_base_f64,
    set_surface_context_f64,
    set_surface_fluxes_f64,
    set_lcl_f64
);

macro_rules! define_spectral_gwd_concrete {
    ($T:ty, $doc:literal, $fn_name:ident) => {
        #[doc = concat!("Non-generic `", $doc, "` entry point for [`diagnose_spectral_gwd_batch_with_constants`].")]
        #[allow(clippy::too_many_arguments)]
        #[inline(never)]
        pub fn $fn_name(
            t: &[$T],
            u: &[$T],
            v: &[$T],
            p: &[$T],
            p_h: &[$T],
            geom: &[$T],
            lat: &[$T],
            gaw: &[$T],
            precip: Option<&[$T]>,
            std_atm: Option<(&[$T], &[$T], &[$T])>,
            nlev: usize,
            ncol: usize,
            levels: Option<GwdLevels>,
            klaunch: Option<usize>,
            ptstep: Option<f64>,
            constants: Option<&ThermodynamicConstants>,
            gwd_constants: Option<&GravityWaveConstants>,
        ) -> Result<SpectralGwdBatch<$T>> {
            diagnose_spectral_gwd_batch_with_constants::<$T>(
                t, u, v, p, p_h, geom, lat, gaw, precip, std_atm, nlev, ncol, levels, klaunch, ptstep, constants, gwd_constants,
            )
        }
    };
}

define_spectral_gwd_concrete!(f32, "f32", diagnose_spectral_gwd_batch_with_constants_f32);
define_spectral_gwd_concrete!(f64, "f64", diagnose_spectral_gwd_batch_with_constants_f64);
