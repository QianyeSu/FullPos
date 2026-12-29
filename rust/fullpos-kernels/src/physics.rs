//! Concrete `opt-level = 3` dispatch entry points for `fullpos-physics` kernels.

use fullpos_core::{FullposFloat, Result, ThermodynamicConstants};
#[allow(unused_imports)]
use fullpos_physics::{
    aerosol::*,
    aerosol_deposition::{dry_deposition::*, eqsam4clim::*, *},
    cloud_optics::*,
    clouds_fog::*,
    convection::{cape_plume::*, downdraft::*, lightning::*, updraft::*, *},
    eddy_diffusivity::*,
    gravity_wave::{orographic::*, spectral::*, *},
    land_surface::{canopy::*, fluxes::*, *},
    mcica::*,
    meteofrance_diag::*,
    moist_thermo::*,
    pbl::*,
    radiation_microphysics::*,
    supersat::*,
    surface_blending::*,
    surface_layer::*,
    turbulence_edr::*,
};

/// Sealed float trait dispatching `fullpos-physics` kernels to concrete `#[inline(never)]`
/// `f32`/`f64` instantiations compiled at `opt-level = 3`.
pub trait PhysicsFloat: FullposFloat + Sized {
    #[allow(clippy::too_many_arguments)]
    fn diagnose_sea_salt_emission_batch_with_constants(
        wind10: &[Self],
        lsm: &[Self],
        lake_cover: &[Self],
        sea_ice: &[Self],
        sst: &[Self],
        rh: &[Self],
        scheme: SeaSaltScheme,
        constants: Option<&ThermodynamicConstants>,
        aerosol_constants: Option<&AerosolConstants>,
    ) -> Result<Vec<Self>>;
    #[allow(clippy::too_many_arguments)]
    fn diagnose_dust_emission_potential_batch_with_scheme(
        u_star: &[Self],
        wind_gust: &[Self],
        bare_soil_frac: &[Self],
        clay_frac: &[Self],
        soil_moisture: &[Self],
        snow_depth: &[Self],
        z0m: &[Self],
        rho_air: &[Self],
        sand_frac: Option<&[Self]>,
        lsm: Option<&[Self]>,
        scheme: DustEmissionScheme,
        constants: Option<&ThermodynamicConstants>,
        aerosol_constants: Option<&AerosolConstants>,
    ) -> Result<Vec<Self>>;
    #[allow(clippy::too_many_arguments)]
    fn diagnose_aerosol_optics_550nm_batch_with_constants(
        p: &[Self],
        dp: &[Self],
        t: &[Self],
        q: &[Self],
        species: AerosolSpeciesSlices<'_, Self>,
        nlev: usize,
        ncol: usize,
        ss_rh80_flag: bool,
        constants: Option<&ThermodynamicConstants>,
        moist_constants: Option<&MoistThermoConstants>,
        aerosol_constants: Option<&AerosolConstants>,
    ) -> Result<AerosolOpticsBatch<Self>>;
    #[allow(clippy::too_many_arguments)]
    fn diagnose_aerosol_lidar_532nm_batch_with_constants(
        p: &[Self],
        dp: &[Self],
        dz: &[Self],
        t: &[Self],
        species: AerosolSpeciesSlices<'_, Self>,
        rh: &[Self],
        nlev: usize,
        ncol: usize,
        ss_rh80_flag: bool,
        constants: Option<&ThermodynamicConstants>,
        aerosol_constants: Option<&AerosolConstants>,
    ) -> Result<AerosolLidarBatch<Self>>;
    #[allow(clippy::too_many_arguments)]
    fn diagnose_aerosol_gravitational_settling_batch_with_constants(
        diameter: &[Self],
        sigma: &[Self],
        dvisc: &[Self],
        mfpa: &[Self],
        rho_p: &[Self],
        moment: i32,
        constants: Option<&ThermodynamicConstants>,
        drydep_constants: Option<&DryDepositionConstants>,
    ) -> Result<Vec<Self>>;
    #[allow(clippy::too_many_arguments)]
    fn diagnose_aerosol_dry_deposition_velocity_batch_with_constants(
        season_we: &[i32],
        veg_zh: &[i32],
        rho_p: &[Self],
        wet_diameter: &[Self],
        sigma: &[Self],
        z0m: &[Self],
        ustar: &[Self],
        temperature: &[Self],
        rho_air: &[Self],
        veg_ifs: Option<&[i32]>,
        lai: Option<&[Self]>,
        dust_rebound: Option<&[Self]>,
        ra: Option<&[Self]>,
        scheme: AerosolDryDepScheme,
        constants: Option<&ThermodynamicConstants>,
        drydep_constants: Option<&DryDepositionConstants>,
    ) -> Result<AerosolDryDepBatch<Self>>;
    #[allow(clippy::too_many_arguments)]
    fn diagnose_drydep_season_landuse_batch_with_constants(
        lat: &[Self],
        tile: &[i32],
        veg_ifs: &[i32],
        month: i32,
        day: i32,
        scheme: DryDepSeasonScheme,
        drydep_constants: Option<&DryDepositionConstants>,
    ) -> Result<DryDepSeasonLanduseBatch>;
    #[allow(clippy::too_many_arguments)]
    fn diagnose_drydep_laminar_resistance_batch_with_constants(
        ustar: &[Self],
        diffusivity_ratio: &[Self],
        ts: Option<&[Self]>,
        pressure: Option<&[Self]>,
        molar_mass: Option<&[Self]>,
        scheme: LaminarResScheme,
        constants: Option<&ThermodynamicConstants>,
        drydep_constants: Option<&DryDepositionConstants>,
    ) -> Result<Vec<Self>>;
    #[allow(clippy::too_many_arguments)]
    fn diagnose_drydep_surface_resistance_batch_with_constants(
        ts: &[Self],
        solar_rad: &[Self],
        rsto: &[Self],
        tile: &[i32],
        tile_nowet: &[i32],
        veg_type: &[i32],
        species: &str,
        henry: f64,
        henry_exp: f64,
        diffusivity_ratio: f64,
        reactivity: f64,
        season_we: Option<&[i32]>,
        lai: Option<&[Self]>,
        cos_sza: Option<&[Self]>,
        molar_mass: f64,
        pressure: Option<&[Self]>,
        kchem_drydep: i32,
        scheme: SurfResScheme,
        constants: Option<&ThermodynamicConstants>,
        drydep_constants: Option<&DryDepositionConstants>,
    ) -> Result<Vec<Self>>;
    #[allow(clippy::too_many_arguments)]
    fn diagnose_gas_dry_deposition_velocity_batch_with_constants(
        tile_fracs: &[Self],
        lat: &[Self],
        pcvl: &[Self],
        pcvh: &[Self],
        plail: &[Self],
        plaih: &[Self],
        ktvl: &[u32],
        ktvh: &[u32],
        pcrl: &[Self],
        pcrh: &[Self],
        pcrhs: &[Self],
        ts: &[Self],
        solar_rad: &[Self],
        kclev: &[Self],
        ustar: &[Self],
        pressure: Option<&[Self]>,
        cos_sza: Option<&[Self]>,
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
    ) -> Result<Vec<Self>>;
    #[allow(clippy::too_many_arguments)]
    fn diagnose_eqsam4clim_batch_with_constants(
        pressure: &[Self],
        temperature: &[Self],
        rh: &[Self],
        nh4: Option<&[Self]>,
        na: Option<&[Self]>,
        k: Option<&[Self]>,
        ca: Option<&[Self]>,
        mg: Option<&[Self]>,
        so4: Option<&[Self]>,
        hso4: Option<&[Self]>,
        no3: Option<&[Self]>,
        cl: Option<&[Self]>,
        cloud_water: Option<&[Self]>,
        rain_water: Option<&[Self]>,
        aer_water_in: Option<&[Self]>,
        dry_diameter: Option<&[Self]>,
        constants: Option<&ThermodynamicConstants>,
        eqsam_constants: Option<&Eqsam4ClimConstants>,
    ) -> Result<Eqsam4ClimBatch<Self>>;
    #[allow(clippy::too_many_arguments)]
    fn diagnose_eqsam4clim_ifs_batch_with_constants(
        pressure: &[Self],
        temperature: &[Self],
        rho: &[Self],
        dz: &[Self],
        dp: &[Self],
        rh: &[Self],
        so4: &[Self],
        no3_1: &[Self],
        no3_2: &[Self],
        nh4: &[Self],
        nh3: &[Self],
        hno3: &[Self],
        dust1: Option<&[Self]>,
        dust2: Option<&[Self]>,
        dust3: Option<&[Self]>,
        om1: Option<&[Self]>,
        om2: Option<&[Self]>,
        bc1: Option<&[Self]>,
        bc2: Option<&[Self]>,
        soa1: Option<&[Self]>,
        soa2: Option<&[Self]>,
        ss1: Option<&[Self]>,
        ss2: Option<&[Self]>,
        ss3: Option<&[Self]>,
        ql: Option<&[Self]>,
        cloud_frac: Option<&[Self]>,
        precip_cov: Option<&[Self]>,
        flxr: Option<&[Self]>,
        flxs: Option<&[Self]>,
        flxrc: Option<&[Self]>,
        flxsc: Option<&[Self]>,
        aer_ph_in: Option<&[Self]>,
        cloud_ph_in: Option<&[Self]>,
        rain_ph_in: Option<&[Self]>,
        k_trop: Option<&[u32]>,
        frac_ca1: Option<&[Self]>,
        frac_ca2: Option<&[Self]>,
        dt: f64,
        trop_offset: usize,
        nlev: usize,
        ncol: usize,
        constants: Option<&ThermodynamicConstants>,
        eqsam_constants: Option<&Eqsam4ClimConstants>,
    ) -> Result<Eqsam4ClimIfsBatch<Self>>;
    #[allow(clippy::too_many_arguments)]
    fn diagnose_ac_cloud_model_batch_with_constants(
        pdelp: &[Self],
        pneb: &[Self],
        pqi: &[Self],
        pql: &[Self],
        pr: &[Self],
        paprsf: &[Self],
        pt: &[Self],
        pepsneb: f64,
        nlev: usize,
        ncol: usize,
        constants: Option<&ThermodynamicConstants>,
        optics_constants: Option<&AcranebCloudOpticsConstants>,
    ) -> Result<AcranebCloudOpticsBatch<Self>>;
    #[allow(clippy::too_many_arguments)]
    fn diagnose_ac_cloud_model2_batch_with_constants(
        pdelp: &[Self],
        pneb: &[Self],
        pqi: &[Self],
        pql: &[Self],
        pr: &[Self],
        paprsf: &[Self],
        pt: &[Self],
        pdeosa: &[Self],
        daylight_mask: Option<&[bool]>,
        nlev: usize,
        ncol: usize,
        constants: Option<&ThermodynamicConstants>,
        optics_constants: Option<&Acraneb2CloudOpticsConstants>,
    ) -> Result<Acraneb2CloudOpticsBatch<Self>>;
    #[allow(clippy::too_many_arguments)]
    fn diagnose_cloud_cover_batch_with_constants(
        p_half: &[Self],
        cc: &[Self],
        nlev: usize,
        ncol: usize,
        scheme: CloudOverlapScheme,
        decorr_lat_mode: DecorrLatMode,
        p_mid: Option<&[Self]>,
        t: Option<&[Self]>,
        lat_rad: Option<&[Self]>,
        constants: Option<&ThermodynamicConstants>,
        cloud_fog_constants: Option<&CloudFogConstants>,
    ) -> Result<CloudCoverBatch<Self>>;
    #[allow(clippy::too_many_arguments)]
    fn diagnose_cloud_base_and_levels_batch_with_constants(
        p: &[Self],
        t: &[Self],
        q: &[Self],
        ql: &[Self],
        qi: &[Self],
        cc: &[Self],
        geom: &[Self],
        nlev: usize,
        ncol: usize,
        cbase_conv_m: Option<&[Self]>,
        constants: Option<&ThermodynamicConstants>,
        cloud_fog_constants: Option<&CloudFogConstants>,
    ) -> Result<CloudBaseLevelsBatch<Self>>;
    #[allow(clippy::too_many_arguments)]
    fn diagnose_precip_type_batch_with_constants(
        fplcl: &[Self],
        fplcn: &[Self],
        fplsl: &[Self],
        fplsn: &[Self],
        rainfrac_toprfz: &[Self],
        t2m: &[Self],
        constants: Option<&ThermodynamicConstants>,
        cloud_fog_constants: Option<&CloudFogConstants>,
    ) -> Result<PrecipTypeBatch<Self>>;
    #[allow(clippy::too_many_arguments)]
    fn diagnose_visibility_batch_with_constants(
        p: &[Self],
        t: &[Self],
        ql: &[Self],
        qi: &[Self],
        qr: &[Self],
        qs: &[Self],
        aer_ext: Option<&[Self]>,
        algorithm: VisibilityAlgorithm,
        constants: Option<&ThermodynamicConstants>,
        cloud_fog_constants: Option<&CloudFogConstants>,
    ) -> Result<VisibilityBatch<Self>>;
    #[allow(clippy::too_many_arguments)]
    fn diagnose_sea_fog_batch_with_constants(
        t: &[Self],
        q: &[Self],
        p: &[Self],
        geom: &[Self],
        ql: &[Self],
        qi: &[Self],
        qr: &[Self],
        qs: &[Self],
        cc: &[Self],
        nlev: usize,
        ncol: usize,
        p_half_or_dp: Option<&[Self]>,
        sst: Option<&[Self]>,
        aer_ext_sfc: Option<&[Self]>,
        eis: Option<&[Self]>,
        algorithm: VisibilityAlgorithm,
        constants: Option<&ThermodynamicConstants>,
        moist_constants: Option<&MoistThermoConstants>,
        cloud_fog_constants: Option<&CloudFogConstants>,
    ) -> Result<SeaFogBatch<Self>>;
    #[allow(clippy::too_many_arguments)]
    fn diagnose_icing_batch_with_constants(
        temperature: &[Self],
        relative_humidity: &[Self],
        rh_in_percent: bool,
        icing_constants: Option<&IcingConstants>,
    ) -> Result<Vec<Self>>;
    #[allow(clippy::too_many_arguments)]
    fn diagnose_cape_cin_batch_with_constants(
        p: &[Self],
        p_h: &[Self],
        t: &[Self],
        q: &[Self],
        nlev: usize,
        ncol: usize,
        njkt: Option<NjktLevels>,
        ldphylin: bool,
        constants: Option<&ThermodynamicConstants>,
        conv_constants: Option<&ConvectionConstants>,
    ) -> Result<CapeCinBatch<Self>>;
    #[allow(clippy::too_many_arguments)]
    fn diagnose_convective_base_batch_with_constants(
        t_enh: &[Self],
        q_enh: &[Self],
        geom_h: &[Self],
        p_h: &[Self],
        q_hfl_sfc: &[Self],
        ahfs_sfc: &[Self],
        t_enqa: Option<&[Self]>,
        kmfl_sfc: &[Self],
        t_en: &[Self],
        q_en: &[Self],
        q_sen: &[Self],
        geom: &[Self],
        ldland: &[bool],
        ldmixs: bool,
        ldtdkmf: bool,
        kindex: Option<usize>,
        njkt: Option<NjktLevels>,
        ldphylin: bool,
        nlev: usize,
        ncol: usize,
        constants: Option<&ThermodynamicConstants>,
        conv_constants: Option<&ConvectionConstants>,
    ) -> Result<ConvectiveBaseBatch<Self>>;
    #[allow(clippy::too_many_arguments)]
    fn diagnose_edmf_pbl_batch_with_constants(
        t: &[Self],
        q: &[Self],
        u: &[Self],
        v: &[Self],
        p: &[Self],
        p_h: &[Self],
        geom: &[Self],
        geom_h: &[Self],
        pblh: &[Self],
        kmfl: &[Self],
        khfl: &[Self],
        kqfl: &[Self],
        slgsm1: Option<&[Self]>,
        qe: Option<&[Self]>,
        ldland: &[bool],
        ptmst: f64,
        use_eis: bool,
        ldphylin: bool,
        njkt: Option<NjktLevels>,
        nlev: usize,
        ncol: usize,
        constants: Option<&ThermodynamicConstants>,
        conv_constants: Option<&ConvectionConstants>,
    ) -> Result<EdmfPblBatch<Self>>;
    #[allow(clippy::too_many_arguments)]
    fn diagnose_convective_lfs_batch_with_constants(
        t_enh: &[Self],
        q_enh: &[Self],
        t_en: &[Self],
        q_sen: &[Self],
        geom: &[Self],
        geom_h: &[Self],
        p_h: &[Self],
        t_u: &[Self],
        q_u: &[Self],
        mfub: &[Self],
        prfl: &[Self],
        kcbot: &[u32],
        kctop: &[u32],
        ktype: &[u8],
        ldcum: &[bool],
        ldphylin: bool,
        nlev: usize,
        ncol: usize,
        constants: Option<&ThermodynamicConstants>,
        conv_constants: Option<&ConvectionConstants>,
    ) -> Result<ConvectiveLfsBatch<Self>>;
    #[allow(clippy::too_many_arguments)]
    fn diagnose_convective_downdraft_batch_with_constants(
        t_enh: &[Self],
        q_enh: &[Self],
        geom: &[Self],
        geom_h: &[Self],
        p_h: &[Self],
        t_d: &[Self],
        q_d: &[Self],
        mfu: &[Self],
        mfd: &[Self],
        mfd_s: &[Self],
        mfd_q: &[Self],
        prfl: &[Self],
        lddraf: &[bool],
        dmf_dp_in: Option<&[Self]>,
        njkt3: Option<usize>,
        ldphylin: bool,
        nlev: usize,
        ncol: usize,
        constants: Option<&ThermodynamicConstants>,
        conv_constants: Option<&ConvectionConstants>,
    ) -> Result<ConvectiveDowndraftBatch<Self>>;
    #[allow(clippy::too_many_arguments)]
    fn diagnose_simplified_updraft_batch_with_constants(
        q_enh: &[Self],
        geom: &[Self],
        geom_h: &[Self],
        p_h: &[Self],
        q_sen: &[Self],
        s_enh: &[Self],
        t_u: &[Self],
        q_u: &[Self],
        l_u: &[Self],
        wu2_h: &[Self],
        s_uh: &[Self],
        buo_h: &[Self],
        klab: &[u8],
        llgo_on: &[bool],
        opts: SimplifiedUpdraftOptions<'_, Self>,
        nlev: usize,
        ncol: usize,
        constants: Option<&ThermodynamicConstants>,
        conv_constants: Option<&ConvectionConstants>,
    ) -> Result<SimplifiedUpdraftBatch<Self>>;
    #[allow(clippy::too_many_arguments)]
    fn cell_area_km2_batch(pgaw: &[Self]) -> Result<Vec<Self>>;
    #[allow(clippy::too_many_arguments)]
    fn diagnose_lightning_batch_with_constants(
        p: &[Self],
        p_half: &[Self],
        geoh: &[Self],
        geof: &[Self],
        t: &[Self],
        plu: &[Self],
        pmfu: &[Self],
        pfplcl: &[Self],
        pfplcn: &[Self],
        pqpfroz: Option<&[Self]>,
        pgaw: &[Self],
        cape: &[Self],
        ldcum: &[bool],
        ldland: &[bool],
        kcbot: &[u32],
        kctop: &[u32],
        nlev: usize,
        ncol: usize,
        mode: LightningMode,
        constants: Option<&ThermodynamicConstants>,
        conv_constants: Option<&ConvectionConstants>,
    ) -> Result<LightningBatch<Self>>;
    #[allow(clippy::too_many_arguments)]
    fn diagnose_lightning_nox_batch_with_constants(
        lat_rad: &[Self],
        p_half: &[Self],
        geoh: &[Self],
        geof: &[Self],
        t: &[Self],
        ldland: &[bool],
        ldlinox: &[bool],
        kctop: &[u32],
        flash_total: &[Self],
        flash_ctg: &[Self],
        nlev: usize,
        ncol: usize,
        constants: Option<&ThermodynamicConstants>,
        conv_constants: Option<&ConvectionConstants>,
    ) -> Result<LightningNoxBatch<Self>>;
    #[allow(clippy::too_many_arguments)]
    fn diagnose_lightning_and_nox_batch_with_constants(
        p: &[Self],
        p_half: &[Self],
        geoh: &[Self],
        geof: &[Self],
        t: &[Self],
        plu: &[Self],
        pmfu: &[Self],
        pfplcl: &[Self],
        pfplcn: &[Self],
        pqpfroz: Option<&[Self]>,
        pgaw: &[Self],
        lat_rad: &[Self],
        cape: &[Self],
        ldcum: &[bool],
        ldland: &[bool],
        kcbot: &[u32],
        kctop: &[u32],
        nlev: usize,
        ncol: usize,
        mode: LightningMode,
        constants: Option<&ThermodynamicConstants>,
        conv_constants: Option<&ConvectionConstants>,
    ) -> Result<LightningAndNoxBatch<Self>>;
    #[allow(clippy::too_many_arguments)]
    fn diagnose_convective_env_init_batch_with_constants(
        t_en: &[Self],
        q_en: &[Self],
        q_sen: &[Self],
        u_en: Option<&[Self]>,
        v_en: Option<&[Self]>,
        geom: &[Self],
        geom_h: &[Self],
        p_h: &[Self],
        nlev: usize,
        ncol: usize,
        njkt2: Option<usize>,
        ldphylin: bool,
        constants: Option<&ThermodynamicConstants>,
        conv_constants: Option<&ConvectionConstants>,
    ) -> Result<ConvectiveEnvInitBatch<Self>>;
    #[allow(clippy::too_many_arguments)]
    fn diagnose_convective_ascent_batch_with_constants(
        t_enh: &[Self],
        q_enh: &[Self],
        t_en: &[Self],
        q_en: &[Self],
        q_sen: &[Self],
        litot: &[Self],
        geom: &[Self],
        geom_h: &[Self],
        p: &[Self],
        p_h: &[Self],
        vervel: &[Self],
        t_u: &[Self],
        q_u: &[Self],
        l_u: &[Self],
        klab: &[u8],
        w_ubase: &[Self],
        mfub: &[Self],
        ldcum: &[bool],
        ktype: &[u8],
        kcbot: &[u32],
        kdpl: &[u32],
        ptsphy: f64,
        ldtdkmf: bool,
        ldphylin: bool,
        njkt7: Option<usize>,
        nlev: usize,
        ncol: usize,
        constants: Option<&ThermodynamicConstants>,
        conv_constants: Option<&ConvectionConstants>,
    ) -> Result<ConvectiveAscentBatch<Self>>;
    #[allow(clippy::too_many_arguments)]
    fn diagnose_convective_cloud_diag_batch_with_constants(
        q_u: &[Self],
        l_u: &[Self],
        mfu: &[Self],
        rain: &[Self],
        kcbot: &[u32],
        kctop: &[u32],
        ldcum: &[bool],
        arprc_in: Option<&[Self]>,
        ktopc_in: Option<&[u32]>,
        kbasec_in: Option<&[u32]>,
        kstep: usize,
        nradfr: usize,
        lecumf: bool,
        leradi: bool,
        ldphylin: bool,
        nlev: usize,
        ncol: usize,
        constants: Option<&ThermodynamicConstants>,
        conv_constants: Option<&ConvectionConstants>,
    ) -> Result<ConvectiveCloudDiagBatch<Self>>;
    #[allow(clippy::too_many_arguments)]
    fn diagnose_low_level_edr_batch(
        height_levels: &[f64],
        wind_speed: Option<&[Self]>,
        edr: Option<&[Self]>,
        tke: Option<&[Self]>,
        ncol: usize,
        height_level_mode: bool,
        config: Option<&LowLevelEdrConfig>,
    ) -> Result<Vec<Self>>;
    #[allow(clippy::too_many_arguments)]
    fn diagnose_eddy_diffusivity_batch_with_constants(
        u: &[Self],
        v: &[Self],
        t: &[Self],
        q: &[Self],
        p_full: &[Self],
        geom_full: &[Self],
        cptgz: &[Self],
        phr_lw: Option<&[Self]>,
        phr_sw: Option<&[Self]>,
        pri: Option<&[Self]>,
        p_half: &[Self],
        geom_half: &[Self],
        z0m: &[Self],
        kmfl: &[Self],
        khfl: &[Self],
        kqfl: &[Self],
        khvfl: &[Self],
        zinv: Option<&[Self]>,
        k_inv: &[u32],
        k_cbase: &[u32],
        k_ctop: &[u32],
        pbl_type: &[u8],
        nlev: usize,
        ncol: usize,
        eddy_constants: Option<&EddyDiffusivityConstants>,
        surface_constants: Option<&SurfaceLayerConstants>,
        constants: Option<&ThermodynamicConstants>,
    ) -> Result<EddyDiffusivityBatch<Self>>;
    #[allow(clippy::too_many_arguments)]
    fn diagnose_sso_setup_batch_with_constants(
        p_h: &[Self],
        p: &[Self],
        u: &[Self],
        v: &[Self],
        t: &[Self],
        geom: &[Self],
        hstd: &[Self],
        theta: &[Self],
        gamma: &[Self],
        ld_gwd: Option<&[bool]>,
        levels: Option<GwdLevels>,
        nlev: usize,
        ncol: usize,
        constants: Option<&ThermodynamicConstants>,
        gwd_constants: Option<&GravityWaveConstants>,
    ) -> Result<SsoSetupBatch<Self>>;
    #[allow(clippy::too_many_arguments)]
    fn diagnose_sso_profile_batch_with_constants(
        p_h: &[Self],
        rho: &[Self],
        stab: &[Self],
        vph: &[Self],
        ri: &[Self],
        tau_init: &[Self],
        dmod: &[Self],
        sig: &[Self],
        hstd: &[Self],
        kkcrith: &[u32],
        kcrit: &[u32],
        kkenvh: &[u32],
        kknu: &[u32],
        kknu2: &[u32],
        ld_gwd: Option<&[bool]>,
        nlev: usize,
        ncol: usize,
        gwd_constants: Option<&GravityWaveConstants>,
    ) -> Result<SsoProfileBatch<Self>>;
    #[allow(clippy::too_many_arguments)]
    fn diagnose_sso_drag_batch_with_constants(
        p_h: &[Self],
        p: &[Self],
        geom: &[Self],
        t: &[Self],
        u: &[Self],
        v: &[Self],
        hstd: &[Self],
        gamma: &[Self],
        theta: &[Self],
        sig: &[Self],
        levels: Option<GwdLevels>,
        nlev: usize,
        ncol: usize,
        constants: Option<&ThermodynamicConstants>,
        gwd_constants: Option<&GravityWaveConstants>,
    ) -> Result<SsoDragBatch<Self>>;
    #[allow(clippy::too_many_arguments)]
    fn diagnose_spectral_gwd_batch_with_constants(
        t: &[Self],
        u: &[Self],
        v: &[Self],
        p: &[Self],
        p_h: &[Self],
        geom: &[Self],
        lat: &[Self],
        gaw: &[Self],
        precip: Option<&[Self]>,
        std_atm: Option<(&[Self], &[Self], &[Self])>,
        nlev: usize,
        ncol: usize,
        levels: Option<GwdLevels>,
        klaunch: Option<usize>,
        ptstep: Option<f64>,
        constants: Option<&ThermodynamicConstants>,
        gwd_constants: Option<&GravityWaveConstants>,
    ) -> Result<SpectralGwdBatch<Self>>;
    #[allow(clippy::too_many_arguments)]
    fn diagnose_spectral_gwd_simplified_batch_with_constants(
        t: &[Self],
        u: &[Self],
        v: &[Self],
        p: &[Self],
        p_h: &[Self],
        geom: &[Self],
        lat: &[Self],
        gaw: &[Self],
        nlev: usize,
        ncol: usize,
        levels: Option<GwdLevels>,
        ptstep: Option<f64>,
        constants: Option<&ThermodynamicConstants>,
        gwd_constants: Option<&GravityWaveConstants>,
    ) -> Result<SpectralGwdBatch<Self>>;
    #[allow(clippy::too_many_arguments)]
    fn diagnose_surface_canopy_resistance_batch_with_constants(
        wsa_m1m: &[Self],
        tsa_m1m: &[Self],
        t_lev: &[Self],
        q_lev: &[Self],
        p_surf: &[Self],
        tsk_m1m: &[Self],
        srfd: &[Self],
        raq: &[Self],
        plail: &[Self],
        plaih: &[Self],
        frti_7: &[Self],
        frti_8: &[Self],
        frti_9: &[Self],
        ktvl: &[u8],
        ktvh: &[u8],
        ksoty: &[u8],
        soil_depths: Option<&[f64]>,
        rvcovl: Option<&[Self]>,
        rvcovh: Option<&[Self]>,
        rvhstrl: Option<&[Self]>,
        rvhstrh: Option<&[Self]>,
        rvrsminl: Option<&[Self]>,
        rvrsminh: Option<&[Self]>,
        rvrsminb: Option<&[Self]>,
        wetb_in: Option<&[Self]>,
        wetl_in: Option<&[Self]>,
        wetlu_in: Option<&[Self]>,
        weth_in: Option<&[Self]>,
        weths_in: Option<&[Self]>,
        klevs: usize,
        ncol: usize,
        tile: usize,
        leocsa: bool,
        levgen: bool,
        leurban: bool,
        constants: Option<&ThermodynamicConstants>,
        moist_constants: Option<&MoistThermoConstants>,
        land_constants: Option<&LandSurfaceConstants>,
    ) -> Result<SurfaceCanopyResistanceBatch<Self>>;
    #[allow(clippy::too_many_arguments)]
    fn diagnose_surface_evap_partition_batch_with_constants(
        wlmx: &[Self],
        t_lev: &[Self],
        q_lev: &[Self],
        p_surf: &[Self],
        tsk_m1m: &[Self],
        tsa_m1m: &[Self],
        qs: &[Self],
        cfq: &[Self],
        wetb: &[Self],
        wetl: &[Self],
        wetlu: &[Self],
        weth: &[Self],
        weths: &[Self],
        tile: usize,
        dt: f64,
        constants: Option<&ThermodynamicConstants>,
        land_constants: Option<&LandSurfaceConstants>,
    ) -> Result<SurfaceEvapPartitionBatch<Self>>;
    #[allow(clippy::too_many_arguments)]
    fn diagnose_urban_canyon_albedo_batch_with_constants(
        mu0: &[Self],
        wall_albedo: Option<&[Self]>,
        road_albedo: Option<&[Self]>,
        canyon_hwr: Option<&[Self]>,
        land_constants: Option<&LandSurfaceConstants>,
    ) -> Result<Vec<Self>>;
    #[allow(clippy::too_many_arguments)]
    fn diagnose_surface_kinematic_fluxes_batch_with_constants(
        u: &[Self],
        v: &[Self],
        t: &[Self],
        q: &[Self],
        ps: &[Self],
        cptgz_lev: &[Self],
        cpts: &[Self],
        qs: &[Self],
        cfm: &[Self],
        cfh: &[Self],
        cfq: &[Self],
        cair: &[Self],
        csat: &[Self],
        u_curr: Option<&[Self]>,
        v_curr: Option<&[Self]>,
        dt: f64,
        rvdifts: f64,
        constants: Option<&ThermodynamicConstants>,
        land_constants: Option<&LandSurfaceConstants>,
    ) -> Result<SurfaceKinematicFluxesBatch<Self>>;
    #[allow(clippy::too_many_arguments)]
    fn diagnose_skin_conductivity_batch_with_constants(
        tskm1m: &[Self],
        tsrf: &[Self],
        snm_top: &[Self],
        snm_total: Option<&[Self]>,
        rsn_top: &[Self],
        ldsice: &[bool],
        ktvl: &[u8],
        ktvh: &[u8],
        wsa_top: Option<&[Self]>,
        ksoty: Option<&[u8]>,
        rvlamskl: Option<&[Self]>,
        rvlamsksl: Option<&[Self]>,
        rvlamskh: Option<&[Self]>,
        rvlamsksh: Option<&[Self]>,
        rlambdadrym: Option<&[Self]>,
        rwsatm: Option<&[Self]>,
        rlamsat1m: Option<&[Self]>,
        ntiles: usize,
        ncol: usize,
        dt: f64,
        lsicoup: bool,
        leskti5: bool,
        leskti8: bool,
        constants: Option<&ThermodynamicConstants>,
        land_constants: Option<&LandSurfaceConstants>,
    ) -> Result<Vec<Self>>;
    #[allow(clippy::too_many_arguments)]
    fn diagnose_surface_energy_balance_batch_with_constants(
        sskm1m: &[Self],
        tskm1m: &[Self],
        qskm1m: &[Self],
        dqsdt: &[Self],
        rhochu: &[Self],
        rhocqu: &[Self],
        alphal: &[Self],
        alphas: &[Self],
        ssrfl: &[Self],
        frti: &[Self],
        tsrf: &[Self],
        lamsk: &[Self],
        slrfl: &[Self],
        tskrad: &[Self],
        emis: &[Self],
        asl: &[Self],
        bsl: &[Self],
        aql: &[Self],
        bql: &[Self],
        hlice: Option<&[Self]>,
        ntiles: usize,
        ncol: usize,
        lelwdd: bool,
        lelwtl: bool,
        constants: Option<&ThermodynamicConstants>,
        land_constants: Option<&LandSurfaceConstants>,
    ) -> Result<SurfaceEnergyBalanceBatch<Self>>;
    #[allow(clippy::too_many_arguments)]
    fn diagnose_surface_gust_batch_with_constants(
        z0m: &[Self],
        buom: &[Self],
        ustar: &[Self],
        u10m: &[Self],
        v10m: &[Self],
        land_constants: Option<&LandSurfaceConstants>,
    ) -> Result<Vec<Self>>;
    #[allow(clippy::too_many_arguments)]
    fn diagnose_mcica_generator_batch_with_constants(
        pzf: &[Self],
        pavg_cf: &[Self],
        pavg_qlw: &[Self],
        pavg_qiw: &[Self],
        pavg_qsw: &[Self],
        pglat: &[Self],
        pglon: &[Self],
        prlc_cf: &[Self],
        prlc_cw: &[Self],
        psigma_qcw: &[Self],
        nlev: usize,
        ncol: usize,
        nx_loc: usize,
        ldpph: bool,
        ldmaxran: bool,
        xcw_table: Option<&McicaXcwTable>,
        constants: Option<&McicaConstants>,
    ) -> Result<McicaBatch<Self>>;
    #[allow(clippy::too_many_arguments)]
    fn diagnose_mcica_clouds_batch_with_constants(
        pnua: &[Self],
        pliqwcin: &[Self],
        picewcin: &[Self],
        psnowcin: &[Self],
        prlc_cf: &[Self],
        prlc_cw: &[Self],
        pglat: &[Self],
        pglon: &[Self],
        psigma_qcw: &[Self],
        pt: &[Self],
        pap: &[Self],
        nlev: usize,
        ncol: usize,
        nx_loc: usize,
        ldpph: bool,
        ldmaxran: bool,
        xcw_table: Option<&McicaXcwTable>,
        constants: Option<&McicaConstants>,
        thermo_constants: Option<&ThermodynamicConstants>,
    ) -> Result<McicaBatch<Self>>;
    #[allow(clippy::too_many_arguments)]
    fn diagnose_hydrometeor_visibility_batch_with_constants(
        rho: &[Self],
        qr: &[Self],
        qi: &[Self],
        qs: &[Self],
        qg: &[Self],
        beta_cloud_km: Option<&[Self]>,
        constants: Option<&MeteoFranceVisibilityConstants>,
    ) -> Result<Vec<Self>>;
    #[allow(clippy::too_many_arguments)]
    fn diagnose_dprecips_xfu_batch_with_constants(
        dprecips: &[Self],
        ndtprec: usize,
        ncol: usize,
        stat: PrecipXfuStat,
        reset: bool,
        constants: Option<&MeteoFrancePrecipConstants>,
    ) -> Result<Vec<Self>>;
    #[allow(clippy::too_many_arguments)]
    fn satur_batch_with_moist_constants(
        p: &[Self],
        t: &[Self],
        flag: SaturFlag,
        ldphylin: bool,
        constants: Option<&ThermodynamicConstants>,
        moist_constants: Option<&MoistThermoConstants>,
    ) -> Result<Vec<Self>>;
    #[allow(clippy::too_many_arguments)]
    fn cuadjtq_batch_with_moist_constants(
        p: &[Self],
        t: &[Self],
        q: &[Self],
        mode: CuadjtqMode,
        ldphylin: bool,
        constants: Option<&ThermodynamicConstants>,
        moist_constants: Option<&MoistThermoConstants>,
    ) -> Result<(Vec<Self>, Vec<Self>)>;
    #[allow(clippy::too_many_arguments)]
    fn wet_bulb_temperature_batch_with_moist_constants(
        p: &[Self],
        t: &[Self],
        q: &[Self],
        constants: Option<&ThermodynamicConstants>,
        moist_constants: Option<&MoistThermoConstants>,
    ) -> Result<Vec<Self>>;
    #[allow(clippy::too_many_arguments)]
    fn lcl_batch_with_moist_constants(
        p: &[Self],
        t: &[Self],
        q: &[Self],
        constants: Option<&ThermodynamicConstants>,
        moist_constants: Option<&MoistThermoConstants>,
    ) -> Result<(Vec<Self>, Vec<Self>)>;
    #[allow(clippy::too_many_arguments)]
    fn qsupersatclip_batch_with_moist_constants(
        p: &[Self],
        t: &[Self],
        q: &[Self],
        flag: SaturFlag,
        constants: Option<&ThermodynamicConstants>,
        moist_constants: Option<&MoistThermoConstants>,
    ) -> Result<Vec<Self>>;
    #[allow(clippy::too_many_arguments)]
    fn diagnose_pbl_height_batch_with_constants(
        u: &[Self],
        v: &[Self],
        t: &[Self],
        q: &[Self],
        geom: &[Self],
        nlev: usize,
        ncol: usize,
        khfl: Option<&[Self]>,
        kqfl: Option<&[Self]>,
        constants: Option<&ThermodynamicConstants>,
        pbl_constants: Option<&PblConstants>,
    ) -> Result<PblHeightBatch<Self>>;
    #[allow(clippy::too_many_arguments)]
    fn diagnose_eis_batch_with_constants(
        t_sfc: &[Self],
        q_sfc: &[Self],
        p_sfc: &[Self],
        t_upper: &[Self],
        p_upper: &[Self],
        geom_upper: &[Self],
        p_mid: &[Self],
        lcl: Option<&[Self]>,
        constants: Option<&ThermodynamicConstants>,
        moist_constants: Option<&MoistThermoConstants>,
        pbl_constants: Option<&PblConstants>,
    ) -> Result<EisBatch<Self>>;
    #[allow(clippy::too_many_arguments)]
    fn diagnose_inversion_strength_batch_with_constants(
        t: &[Self],
        q: &[Self],
        p: &[Self],
        geom: &[Self],
        nlev: usize,
        ncol: usize,
        k_upper: Option<usize>,
        k_mid: Option<usize>,
        lcl: Option<&[Self]>,
        constants: Option<&ThermodynamicConstants>,
        moist_constants: Option<&MoistThermoConstants>,
        pbl_constants: Option<&PblConstants>,
    ) -> Result<InversionStrengthBatch<Self>>;
    #[allow(clippy::too_many_arguments)]
    fn diagnose_convective_velocity_scale_batch_with_constants(
        khfl: &[Self],
        kqfl: &[Self],
        t_bot: &[Self],
        q_bot: &[Self],
        blh: &[Self],
        constants: Option<&ThermodynamicConstants>,
        pbl_constants: Option<&PblConstants>,
    ) -> Result<ConvectiveVelocityScaleBatch<Self>>;
    #[allow(clippy::too_many_arguments)]
    fn diagnose_layer_richardson_batch_with_constants(
        u: &[Self],
        v: &[Self],
        t: &[Self],
        q: &[Self],
        geom: &[Self],
        nlev: usize,
        ncol: usize,
        constants: Option<&ThermodynamicConstants>,
        pbl_constants: Option<&PblConstants>,
    ) -> Result<Vec<Self>>;
    #[allow(clippy::too_many_arguments)]
    fn diagnose_turbulence_edr_batch_with_constants(
        u: &[Self],
        v: &[Self],
        tend_udif: &[Self],
        tend_vdif: &[Self],
        tenogw_u: &[Self],
        tenogw_v: &[Self],
        disscu: &[Self],
        nlev: usize,
        ncol: usize,
        k_top: usize,
        gwd: Option<&ConvectiveGwdInput<'_, Self>>,
        constants: Option<&ThermodynamicConstants>,
        pbl_constants: Option<&PblConstants>,
    ) -> Result<TurbulenceEdrBatch<Self>>;
    #[allow(clippy::too_many_arguments)]
    fn diagnose_cat_ellrod_batch_with_constants(
        u: &[Self],
        v: &[Self],
        t: &[Self],
        p: &[Self],
        geom: &[Self],
        dudx: &[Self],
        dvdx: &[Self],
        vor: &[Self],
        div: &[Self],
        nlev: usize,
        ncol: usize,
        k_top: usize,
        ri: Option<&[Self]>,
        dtdx: Option<&[Self]>,
        dtdy: Option<&[Self]>,
        orog: Option<&[Self]>,
        orog_std: Option<&[Self]>,
        uv_low: Option<&[Self]>,
        constants: Option<&ThermodynamicConstants>,
        pbl_constants: Option<&PblConstants>,
    ) -> Result<CatEllrodBatch<Self>>;
    #[allow(clippy::too_many_arguments)]
    fn diagnose_refractivity_ducting_batch_with_constants(
        t: &[Self],
        q: &[Self],
        p: &[Self],
        geom: &[Self],
        nlev: usize,
        ncol: usize,
        return_refractivity: bool,
        constants: Option<&ThermodynamicConstants>,
        pbl_constants: Option<&PblConstants>,
    ) -> Result<DuctingBatch<Self>>;
    #[allow(clippy::too_many_arguments)]
    fn diagnose_tofd_batch_with_constants(
        u: &[Self],
        v: &[Self],
        geom: &[Self],
        sigflt: &[Self],
        nlev: usize,
        ncol: usize,
        constants: Option<&ThermodynamicConstants>,
        pbl_constants: Option<&PblConstants>,
    ) -> Result<Vec<Self>>;
    #[allow(clippy::too_many_arguments)]
    fn diagnose_cos_sza_batch_with_constants(
        sin_lat: &[Self],
        lon_rad: &[Self],
        sin_decl: f64,
        cos_decl: f64,
        solar_time_rad: f64,
        timestep_s: f64,
        nradfr: usize,
        radiation_timestep: bool,
        average_sza: bool,
        centred_time_sza: bool,
        solar_constants: Option<&SolarZenithConstants>,
    ) -> Result<Vec<Self>>;
    #[allow(clippy::too_many_arguments)]
    fn diagnose_liquid_effective_radius_batch_with_constants(
        pressure: &[Self],
        temperature: &[Self],
        cloud_frac: &[Self],
        q_liq: &[Self],
        q_rain: &[Self],
        land_frac: &[Self],
        ccn_land: Option<&[Self]>,
        ccn_sea: Option<&[Self]>,
        pert: Option<&[Self]>,
        nlev: usize,
        ncol: usize,
        scheme: LiquidEffectiveRadiusScheme,
        use_ccn_land_field: bool,
        use_ccn_sea_field: bool,
        liq_constants: Option<&LiquidEffectiveRadiusConstants>,
        constants: Option<&ThermodynamicConstants>,
    ) -> Result<Vec<Self>>;
    #[allow(clippy::too_many_arguments)]
    fn diagnose_ice_effective_radius_batch_with_constants(
        pressure: &[Self],
        temperature: &[Self],
        cloud_frac: &[Self],
        q_ice: &[Self],
        q_snow: &[Self],
        sin_lat: &[Self],
        pert: Option<&[Self]>,
        nlev: usize,
        ncol: usize,
        scheme: IceEffectiveRadiusScheme,
        lat_varying_min_ice: bool,
        pertpar: bool,
        ice_constants: Option<&IceEffectiveRadiusConstants>,
        constants: Option<&ThermodynamicConstants>,
    ) -> Result<Vec<Self>>;
    #[allow(clippy::too_many_arguments)]
    fn diagnose_cdnc_activation_batch_with_constants(
        aero_ss: &[Self],
        aero_om: &[Self],
        aero_bc: &[Self],
        aero_su: &[Self],
        aero_du: &[Self],
        pt: &[Self],
        pap: &[Self],
        pl: &[Self],
        pi: &[Self],
        pa: &[Self],
        nlev: usize,
        ncol: usize,
        warm_phase: bool,
        ice_phase: bool,
        cdnc_constants: Option<&CdncActivationConstants>,
        constants: Option<&ThermodynamicConstants>,
    ) -> Result<CdncActivationBatch<Self>>;
    #[allow(clippy::too_many_arguments)]
    fn diagnose_cdnc_activation_climatology_batch_with_constants(
        qaer_su: &[Self],
        qaer_ss: &[Self],
        qaer_dd: &[Self],
        qaer_bc: &[Self],
        paph: &[Self],
        pap: &[Self],
        pt: &[Self],
        pq: &[Self],
        pqsat: Option<&[Self]>,
        pl: &[Self],
        pi: &[Self],
        pa: &[Self],
        nlev: usize,
        ncol: usize,
        warm_phase: bool,
        ice_phase: bool,
        cdnc_constants: Option<&CdncActivationConstants>,
        constants: Option<&ThermodynamicConstants>,
    ) -> Result<CdncActivationBatch<Self>>;
    #[allow(clippy::too_many_arguments)]
    fn diagnose_cloud_supersatcheck_batch_with_constants(
        t: &[Self],
        q: &[Self],
        a: &[Self],
        p: &[Self],
        ps: &[Self],
        dt: f64,
        partition: SupersatPhasePartition,
        constants: Option<&ThermodynamicConstants>,
        moist_constants: Option<&MoistThermoConstants>,
        cloud_constants: Option<&CloudSatAdjConstants>,
    ) -> Result<SupersatCheckBatch<Self>>;
    #[allow(clippy::too_many_arguments)]
    fn diagnose_supsat_batch_with_constants(
        t: &[Self],
        q: &[Self],
        a: &[Self],
        p: &[Self],
        p_h: &[Self],
        pcen_t: Option<&[Self]>,
        pcen_q: Option<&[Self]>,
        pcen_a: Option<&[Self]>,
        pten_t: Option<&[Self]>,
        pten_q: Option<&[Self]>,
        pten_a: Option<&[Self]>,
        pten_ql: Option<&[Self]>,
        pten_qi: Option<&[Self]>,
        nlev: usize,
        ncol: usize,
        dt: f64,
        top_level: usize,
        partition: SupersatPhasePartition,
        constants: Option<&ThermodynamicConstants>,
        moist_constants: Option<&MoistThermoConstants>,
        cloud_constants: Option<&CloudSatAdjConstants>,
    ) -> Result<SupsatTendencyBatch<Self>>;
    #[allow(clippy::too_many_arguments)]
    fn diagnose_cloud_satadj_batch_with_constants(
        p: &[Self],
        p_h: &[Self],
        t: &[Self],
        q: &[Self],
        a: &[Self],
        ql: &[Self],
        qi: &[Self],
        cml_t: Option<&[Self]>,
        cml_q: Option<&[Self]>,
        cml_a: Option<&[Self]>,
        cml_l: Option<&[Self]>,
        cml_i: Option<&[Self]>,
        hrsw: Option<&[Self]>,
        hrlw: Option<&[Self]>,
        vdf_t: Option<&[Self]>,
        vdf_q: Option<&[Self]>,
        ludeli_q: Option<&[Self]>,
        ludeli_t: Option<&[Self]>,
        vervel: Option<&[Self]>,
        nlev: usize,
        ncol: usize,
        dt: f64,
        top_level: usize,
        constants: Option<&ThermodynamicConstants>,
        moist_constants: Option<&MoistThermoConstants>,
        cloud_constants: Option<&CloudSatAdjConstants>,
    ) -> Result<CloudSatAdjBatch<Self>>;
    #[allow(clippy::too_many_arguments)]
    fn diagnose_height_wind_batch_with_constants(
        u: &[Self],
        v: &[Self],
        geopotential: &[Self],
        height: HeightTarget<'_, Self>,
        nlev: usize,
        ncol: usize,
        constants: Option<&ThermodynamicConstants>,
        blending_constants: Option<&SurfaceBlendingConstants>,
    ) -> Result<HeightWindBatch<Self>>;
    #[allow(clippy::too_many_arguments)]
    fn diagnose_blending_wind_batch_with_constants(
        u: &[Self],
        v: &[Self],
        geopotential: &[Self],
        blending_height: HeightTarget<'_, Self>,
        u_curr: Option<&[Self]>,
        v_curr: Option<&[Self]>,
        nlev: usize,
        ncol: usize,
        constants: Option<&ThermodynamicConstants>,
        blending_constants: Option<&SurfaceBlendingConstants>,
    ) -> Result<Vec<Self>>;
    #[allow(clippy::too_many_arguments)]
    fn sea_roughness_batch_with_surface_constants(
        u_star: &[Self],
        charnock: Option<f64>,
        sea_state_heat: bool,
        charnock_hq: Option<f64>,
        constants: Option<&ThermodynamicConstants>,
        surface_constants: Option<&SurfaceLayerConstants>,
    ) -> Result<(Vec<Self>, Vec<Self>, Vec<Self>)>;
    #[allow(clippy::too_many_arguments)]
    fn monin_obukhov_from_fluxes_batch_with_surface_constants(
        sshf: &[Self],
        slhf: &[Self],
        ewss: &[Self],
        nsss: &[Self],
        t_ref: &[Self],
        q_ref: &[Self],
        ps: &[Self],
        z_m: &[Self],
        cfg: &MoninObukhovFluxConfig,
        constants: Option<&ThermodynamicConstants>,
        surface_constants: Option<&SurfaceLayerConstants>,
    ) -> Result<MoninObukhovFluxBatch<Self>>;
    #[allow(clippy::too_many_arguments)]
    fn monin_obukhov_from_profile_batch_with_surface_constants(
        u: &[Self],
        v: &[Self],
        t: &[Self],
        q: &[Self],
        ps: &[Self],
        geomlev: &[Self],
        cptgzlev: &[Self],
        cpts: &[Self],
        qsam: &[Self],
        z0m: &[Self],
        z0h: &[Self],
        z0q: &[Self],
        buom: &[Self],
        ucurr: Option<&[Self]>,
        vcurr: Option<&[Self]>,
        init_zdl: Option<&[Self]>,
        cfg: &MoninObukhovProfileConfig,
        constants: Option<&ThermodynamicConstants>,
        surface_constants: Option<&SurfaceLayerConstants>,
    ) -> Result<MoninObukhovProfileBatch<Self>>;
    #[allow(clippy::too_many_arguments)]
    fn diagnose_screen_level_batch_with_surface_constants(
        u: &[Self],
        v: &[Self],
        q: &[Self],
        geomlev: &[Self],
        cpts: &[Self],
        cptgzlev: &[Self],
        ps: &[Self],
        z0m: &[Self],
        zdl_wind: &[Self],
        z0ms: &[Self],
        z0h: &[Self],
        z0q: &[Self],
        zdl: &[Self],
        qsa: &[Self],
        pblend: Option<&[Self]>,
        fblend: Option<&[Self]>,
        ucurr: Option<&[Self]>,
        vcurr: Option<&[Self]>,
        lwind: bool,
        constants: Option<&ThermodynamicConstants>,
        surface_constants: Option<&SurfaceLayerConstants>,
        moist_constants: Option<&MoistThermoConstants>,
    ) -> Result<ScreenLevelBatch<Self>>;
    #[allow(clippy::too_many_arguments)]
    fn diagnose_ocean_skin_batch_with_surface_constants(
        ssr: &[Self],
        slr: &[Self],
        sshf: &[Self],
        slhf: &[Self],
        ewss: &[Self],
        nsss: &[Self],
        u: &[Self],
        v: &[Self],
        t_skin_prev: &[Self],
        sst: &[Self],
        u_stokes: Option<&[Self]>,
        v_stokes: Option<&[Self]>,
        cfg: &OceanSkinConfig,
        constants: Option<&ThermodynamicConstants>,
        surface_constants: Option<&SurfaceLayerConstants>,
    ) -> Result<OceanSkinBatch<Self>>;
    #[allow(clippy::too_many_arguments)]
    fn diagnose_upper_level_edr_batch(
        u: &[Self],
        v: &[Self],
        tend_udif: &[Self],
        tend_vdif: &[Self],
        tenogw_u: &[Self],
        tenogw_v: &[Self],
        disscu: &[Self],
        nlev: usize,
        ncol: usize,
        k_top: usize,
        compute_ellrod: bool,
        severe_turb_opt: bool,
        grad: Option<&UpperGradKinematicsInput<'_, Self>>,
        ri: Option<&[Self]>,
        f3d: Option<&UpperF3dInput<'_, Self>>,
        gwd: Option<&UpperConvectiveGwdInput<'_, Self>>,
        thermo_constants: Option<&ThermodynamicConstants>,
        edr_constants: Option<&UpperLevelEdrConstants>,
    ) -> Result<UpperLevelEdrBatch<Self>>;
    #[allow(clippy::too_many_arguments)]
    fn diagnose_multilayer_edr_batch(
        pressure: PressureLevels<'_, Self>,
        indices: &MultiLayerCatIndices<'_, Self>,
        nlev: usize,
        ncol: usize,
        constants: Option<&MultiLayerEdrConstants>,
    ) -> Result<MultiLayerEdrBatch<Self>>;
    #[allow(clippy::too_many_arguments)]
    fn diagnose_visibility_zero_aerosol_batch_with_constants(
        p: &[Self],
        t: &[Self],
        ql: &[Self],
        qi: &[Self],
        qr: &[Self],
        qs: &[Self],
        rh: &[Self],
        aer_mass_conc: &[Self],
        algorithm: VisibilityAlgorithm,
        aerosol_model: &ZeroAerosolExtinction,
        constants: Option<&ThermodynamicConstants>,
        cloud_fog_constants: Option<&CloudFogConstants>,
    ) -> Result<VisibilityBatch<Self>>;
    #[allow(clippy::too_many_arguments)]
    fn diagnose_visibility_cams_aerosol_batch_with_constants(
        p: &[Self],
        t: &[Self],
        ql: &[Self],
        qi: &[Self],
        qr: &[Self],
        qs: &[Self],
        rh: &[Self],
        aer_mass_conc: &[Self],
        algorithm: VisibilityAlgorithm,
        aerosol_model: &CamsHygroscopicExtinction,
        constants: Option<&ThermodynamicConstants>,
        cloud_fog_constants: Option<&CloudFogConstants>,
    ) -> Result<VisibilityBatch<Self>>;
}

macro_rules! impl_physics_float {
    ($T:ty) => {
        impl PhysicsFloat for $T {
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn diagnose_sea_salt_emission_batch_with_constants(wind10: &[$T], lsm: &[$T], lake_cover: &[$T], sea_ice: &[$T], sst: &[$T], rh: &[$T], scheme: SeaSaltScheme, constants: Option<&ThermodynamicConstants>, aerosol_constants: Option<&AerosolConstants>) -> Result<Vec<$T>> {
                fullpos_physics::aerosol::diagnose_sea_salt_emission_batch_with_constants::<$T>(wind10, lsm, lake_cover, sea_ice, sst, rh, scheme, constants, aerosol_constants)
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn diagnose_dust_emission_potential_batch_with_scheme(u_star: &[$T], wind_gust: &[$T], bare_soil_frac: &[$T], clay_frac: &[$T], soil_moisture: &[$T], snow_depth: &[$T], z0m: &[$T], rho_air: &[$T], sand_frac: Option<&[$T]>, lsm: Option<&[$T]>, scheme: DustEmissionScheme, constants: Option<&ThermodynamicConstants>, aerosol_constants: Option<&AerosolConstants>) -> Result<Vec<$T>> {
                fullpos_physics::aerosol::diagnose_dust_emission_potential_batch_with_scheme::<$T>(u_star, wind_gust, bare_soil_frac, clay_frac, soil_moisture, snow_depth, z0m, rho_air, sand_frac, lsm, scheme, constants, aerosol_constants)
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn diagnose_aerosol_optics_550nm_batch_with_constants(p: &[$T], dp: &[$T], t: &[$T], q: &[$T], species: AerosolSpeciesSlices<'_, $T>, nlev: usize, ncol: usize, ss_rh80_flag: bool, constants: Option<&ThermodynamicConstants>, moist_constants: Option<&MoistThermoConstants>, aerosol_constants: Option<&AerosolConstants>) -> Result<AerosolOpticsBatch<$T>> {
                fullpos_physics::aerosol::diagnose_aerosol_optics_550nm_batch_with_constants::<$T>(p, dp, t, q, species, nlev, ncol, ss_rh80_flag, constants, moist_constants, aerosol_constants)
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn diagnose_aerosol_lidar_532nm_batch_with_constants(p: &[$T], dp: &[$T], dz: &[$T], t: &[$T], species: AerosolSpeciesSlices<'_, $T>, rh: &[$T], nlev: usize, ncol: usize, ss_rh80_flag: bool, constants: Option<&ThermodynamicConstants>, aerosol_constants: Option<&AerosolConstants>) -> Result<AerosolLidarBatch<$T>> {
                fullpos_physics::aerosol::diagnose_aerosol_lidar_532nm_batch_with_constants::<$T>(p, dp, dz, t, species, rh, nlev, ncol, ss_rh80_flag, constants, aerosol_constants)
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn diagnose_aerosol_gravitational_settling_batch_with_constants(diameter: &[$T], sigma: &[$T], dvisc: &[$T], mfpa: &[$T], rho_p: &[$T], moment: i32, constants: Option<&ThermodynamicConstants>, drydep_constants: Option<&DryDepositionConstants>) -> Result<Vec<$T>> {
                fullpos_physics::aerosol_deposition::dry_deposition::diagnose_aerosol_gravitational_settling_batch_with_constants::<$T>(diameter, sigma, dvisc, mfpa, rho_p, moment, constants, drydep_constants)
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn diagnose_aerosol_dry_deposition_velocity_batch_with_constants(season_we: &[i32], veg_zh: &[i32], rho_p: &[$T], wet_diameter: &[$T], sigma: &[$T], z0m: &[$T], ustar: &[$T], temperature: &[$T], rho_air: &[$T], veg_ifs: Option<&[i32]>, lai: Option<&[$T]>, dust_rebound: Option<&[$T]>, ra: Option<&[$T]>, scheme: AerosolDryDepScheme, constants: Option<&ThermodynamicConstants>, drydep_constants: Option<&DryDepositionConstants>) -> Result<AerosolDryDepBatch<$T>> {
                fullpos_physics::aerosol_deposition::dry_deposition::diagnose_aerosol_dry_deposition_velocity_batch_with_constants::<$T>(season_we, veg_zh, rho_p, wet_diameter, sigma, z0m, ustar, temperature, rho_air, veg_ifs, lai, dust_rebound, ra, scheme, constants, drydep_constants)
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn diagnose_drydep_season_landuse_batch_with_constants(lat: &[$T], tile: &[i32], veg_ifs: &[i32], month: i32, day: i32, scheme: DryDepSeasonScheme, drydep_constants: Option<&DryDepositionConstants>) -> Result<DryDepSeasonLanduseBatch> {
                fullpos_physics::aerosol_deposition::dry_deposition::diagnose_drydep_season_landuse_batch_with_constants::<$T>(lat, tile, veg_ifs, month, day, scheme, drydep_constants)
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn diagnose_drydep_laminar_resistance_batch_with_constants(ustar: &[$T], diffusivity_ratio: &[$T], ts: Option<&[$T]>, pressure: Option<&[$T]>, molar_mass: Option<&[$T]>, scheme: LaminarResScheme, constants: Option<&ThermodynamicConstants>, drydep_constants: Option<&DryDepositionConstants>) -> Result<Vec<$T>> {
                fullpos_physics::aerosol_deposition::dry_deposition::diagnose_drydep_laminar_resistance_batch_with_constants::<$T>(ustar, diffusivity_ratio, ts, pressure, molar_mass, scheme, constants, drydep_constants)
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn diagnose_drydep_surface_resistance_batch_with_constants(ts: &[$T], solar_rad: &[$T], rsto: &[$T], tile: &[i32], tile_nowet: &[i32], veg_type: &[i32], species: &str, henry: f64, henry_exp: f64, diffusivity_ratio: f64, reactivity: f64, season_we: Option<&[i32]>, lai: Option<&[$T]>, cos_sza: Option<&[$T]>, molar_mass: f64, pressure: Option<&[$T]>, kchem_drydep: i32, scheme: SurfResScheme, constants: Option<&ThermodynamicConstants>, drydep_constants: Option<&DryDepositionConstants>) -> Result<Vec<$T>> {
                fullpos_physics::aerosol_deposition::dry_deposition::diagnose_drydep_surface_resistance_batch_with_constants::<$T>(ts, solar_rad, rsto, tile, tile_nowet, veg_type, species, henry, henry_exp, diffusivity_ratio, reactivity, season_we, lai, cos_sza, molar_mass, pressure, kchem_drydep, scheme, constants, drydep_constants)
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn diagnose_gas_dry_deposition_velocity_batch_with_constants(tile_fracs: &[$T], lat: &[$T], pcvl: &[$T], pcvh: &[$T], plail: &[$T], plaih: &[$T], ktvl: &[u32], ktvh: &[u32], pcrl: &[$T], pcrh: &[$T], pcrhs: &[$T], ts: &[$T], solar_rad: &[$T], kclev: &[$T], ustar: &[$T], pressure: Option<&[$T]>, cos_sza: Option<&[$T]>, month: i32, species: &str, henry: f64, henry_exp: f64, diffusivity_ratio: f64, reactivity: f64, molar_mass: f64, kchem_drydep: i32, scheme: GasDryDepScheme, ktiles: usize, ncol: usize, constants: Option<&ThermodynamicConstants>, drydep_constants: Option<&DryDepositionConstants>) -> Result<Vec<$T>> {
                fullpos_physics::aerosol_deposition::dry_deposition::diagnose_gas_dry_deposition_velocity_batch_with_constants::<$T>(tile_fracs, lat, pcvl, pcvh, plail, plaih, ktvl, ktvh, pcrl, pcrh, pcrhs, ts, solar_rad, kclev, ustar, pressure, cos_sza, month, species, henry, henry_exp, diffusivity_ratio, reactivity, molar_mass, kchem_drydep, scheme, ktiles, ncol, constants, drydep_constants)
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn diagnose_eqsam4clim_batch_with_constants(pressure: &[$T], temperature: &[$T], rh: &[$T], nh4: Option<&[$T]>, na: Option<&[$T]>, k: Option<&[$T]>, ca: Option<&[$T]>, mg: Option<&[$T]>, so4: Option<&[$T]>, hso4: Option<&[$T]>, no3: Option<&[$T]>, cl: Option<&[$T]>, cloud_water: Option<&[$T]>, rain_water: Option<&[$T]>, aer_water_in: Option<&[$T]>, dry_diameter: Option<&[$T]>, constants: Option<&ThermodynamicConstants>, eqsam_constants: Option<&Eqsam4ClimConstants>) -> Result<Eqsam4ClimBatch<$T>> {
                fullpos_physics::aerosol_deposition::eqsam4clim::diagnose_eqsam4clim_batch_with_constants::<$T>(pressure, temperature, rh, nh4, na, k, ca, mg, so4, hso4, no3, cl, cloud_water, rain_water, aer_water_in, dry_diameter, constants, eqsam_constants)
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn diagnose_eqsam4clim_ifs_batch_with_constants(pressure: &[$T], temperature: &[$T], rho: &[$T], dz: &[$T], dp: &[$T], rh: &[$T], so4: &[$T], no3_1: &[$T], no3_2: &[$T], nh4: &[$T], nh3: &[$T], hno3: &[$T], dust1: Option<&[$T]>, dust2: Option<&[$T]>, dust3: Option<&[$T]>, om1: Option<&[$T]>, om2: Option<&[$T]>, bc1: Option<&[$T]>, bc2: Option<&[$T]>, soa1: Option<&[$T]>, soa2: Option<&[$T]>, ss1: Option<&[$T]>, ss2: Option<&[$T]>, ss3: Option<&[$T]>, ql: Option<&[$T]>, cloud_frac: Option<&[$T]>, precip_cov: Option<&[$T]>, flxr: Option<&[$T]>, flxs: Option<&[$T]>, flxrc: Option<&[$T]>, flxsc: Option<&[$T]>, aer_ph_in: Option<&[$T]>, cloud_ph_in: Option<&[$T]>, rain_ph_in: Option<&[$T]>, k_trop: Option<&[u32]>, frac_ca1: Option<&[$T]>, frac_ca2: Option<&[$T]>, dt: f64, trop_offset: usize, nlev: usize, ncol: usize, constants: Option<&ThermodynamicConstants>, eqsam_constants: Option<&Eqsam4ClimConstants>) -> Result<Eqsam4ClimIfsBatch<$T>> {
                fullpos_physics::aerosol_deposition::eqsam4clim::diagnose_eqsam4clim_ifs_batch_with_constants::<$T>(pressure, temperature, rho, dz, dp, rh, so4, no3_1, no3_2, nh4, nh3, hno3, dust1, dust2, dust3, om1, om2, bc1, bc2, soa1, soa2, ss1, ss2, ss3, ql, cloud_frac, precip_cov, flxr, flxs, flxrc, flxsc, aer_ph_in, cloud_ph_in, rain_ph_in, k_trop, frac_ca1, frac_ca2, dt, trop_offset, nlev, ncol, constants, eqsam_constants)
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn diagnose_ac_cloud_model_batch_with_constants(pdelp: &[$T], pneb: &[$T], pqi: &[$T], pql: &[$T], pr: &[$T], paprsf: &[$T], pt: &[$T], pepsneb: f64, nlev: usize, ncol: usize, constants: Option<&ThermodynamicConstants>, optics_constants: Option<&AcranebCloudOpticsConstants>) -> Result<AcranebCloudOpticsBatch<$T>> {
                fullpos_physics::diagnose_ac_cloud_model_batch_with_constants::<$T>(pdelp, pneb, pqi, pql, pr, paprsf, pt, pepsneb, nlev, ncol, constants, optics_constants)
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn diagnose_ac_cloud_model2_batch_with_constants(pdelp: &[$T], pneb: &[$T], pqi: &[$T], pql: &[$T], pr: &[$T], paprsf: &[$T], pt: &[$T], pdeosa: &[$T], daylight_mask: Option<&[bool]>, nlev: usize, ncol: usize, constants: Option<&ThermodynamicConstants>, optics_constants: Option<&Acraneb2CloudOpticsConstants>) -> Result<Acraneb2CloudOpticsBatch<$T>> {
                fullpos_physics::diagnose_ac_cloud_model2_batch_with_constants::<$T>(pdelp, pneb, pqi, pql, pr, paprsf, pt, pdeosa, daylight_mask, nlev, ncol, constants, optics_constants)
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn diagnose_cloud_cover_batch_with_constants(p_half: &[$T], cc: &[$T], nlev: usize, ncol: usize, scheme: CloudOverlapScheme, decorr_lat_mode: DecorrLatMode, p_mid: Option<&[$T]>, t: Option<&[$T]>, lat_rad: Option<&[$T]>, constants: Option<&ThermodynamicConstants>, cloud_fog_constants: Option<&CloudFogConstants>) -> Result<CloudCoverBatch<$T>> {
                fullpos_physics::clouds_fog::diagnose_cloud_cover_batch_with_constants::<$T>(p_half, cc, nlev, ncol, scheme, decorr_lat_mode, p_mid, t, lat_rad, constants, cloud_fog_constants)
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn diagnose_cloud_base_and_levels_batch_with_constants(p: &[$T], t: &[$T], q: &[$T], ql: &[$T], qi: &[$T], cc: &[$T], geom: &[$T], nlev: usize, ncol: usize, cbase_conv_m: Option<&[$T]>, constants: Option<&ThermodynamicConstants>, cloud_fog_constants: Option<&CloudFogConstants>) -> Result<CloudBaseLevelsBatch<$T>> {
                fullpos_physics::clouds_fog::diagnose_cloud_base_and_levels_batch_with_constants::<$T>(p, t, q, ql, qi, cc, geom, nlev, ncol, cbase_conv_m, constants, cloud_fog_constants)
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn diagnose_precip_type_batch_with_constants(fplcl: &[$T], fplcn: &[$T], fplsl: &[$T], fplsn: &[$T], rainfrac_toprfz: &[$T], t2m: &[$T], constants: Option<&ThermodynamicConstants>, cloud_fog_constants: Option<&CloudFogConstants>) -> Result<PrecipTypeBatch<$T>> {
                fullpos_physics::clouds_fog::diagnose_precip_type_batch_with_constants::<$T>(fplcl, fplcn, fplsl, fplsn, rainfrac_toprfz, t2m, constants, cloud_fog_constants)
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn diagnose_visibility_batch_with_constants(p: &[$T], t: &[$T], ql: &[$T], qi: &[$T], qr: &[$T], qs: &[$T], aer_ext: Option<&[$T]>, algorithm: VisibilityAlgorithm, constants: Option<&ThermodynamicConstants>, cloud_fog_constants: Option<&CloudFogConstants>) -> Result<VisibilityBatch<$T>> {
                fullpos_physics::clouds_fog::diagnose_visibility_batch_with_constants::<$T>(p, t, ql, qi, qr, qs, aer_ext, algorithm, constants, cloud_fog_constants)
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn diagnose_sea_fog_batch_with_constants(t: &[$T], q: &[$T], p: &[$T], geom: &[$T], ql: &[$T], qi: &[$T], qr: &[$T], qs: &[$T], cc: &[$T], nlev: usize, ncol: usize, p_half_or_dp: Option<&[$T]>, sst: Option<&[$T]>, aer_ext_sfc: Option<&[$T]>, eis: Option<&[$T]>, algorithm: VisibilityAlgorithm, constants: Option<&ThermodynamicConstants>, moist_constants: Option<&MoistThermoConstants>, cloud_fog_constants: Option<&CloudFogConstants>) -> Result<SeaFogBatch<$T>> {
                fullpos_physics::clouds_fog::diagnose_sea_fog_batch_with_constants::<$T>(t, q, p, geom, ql, qi, qr, qs, cc, nlev, ncol, p_half_or_dp, sst, aer_ext_sfc, eis, algorithm, constants, moist_constants, cloud_fog_constants)
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn diagnose_icing_batch_with_constants(temperature: &[$T], relative_humidity: &[$T], rh_in_percent: bool, icing_constants: Option<&IcingConstants>) -> Result<Vec<$T>> {
                fullpos_physics::clouds_fog::diagnose_icing_batch_with_constants::<$T>(temperature, relative_humidity, rh_in_percent, icing_constants)
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn diagnose_cape_cin_batch_with_constants(p: &[$T], p_h: &[$T], t: &[$T], q: &[$T], nlev: usize, ncol: usize, njkt: Option<NjktLevels>, ldphylin: bool, constants: Option<&ThermodynamicConstants>, conv_constants: Option<&ConvectionConstants>) -> Result<CapeCinBatch<$T>> {
                fullpos_physics::convection::cape_plume::diagnose_cape_cin_batch_with_constants::<$T>(p, p_h, t, q, nlev, ncol, njkt, ldphylin, constants, conv_constants)
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn diagnose_convective_base_batch_with_constants(t_enh: &[$T], q_enh: &[$T], geom_h: &[$T], p_h: &[$T], q_hfl_sfc: &[$T], ahfs_sfc: &[$T], t_enqa: Option<&[$T]>, kmfl_sfc: &[$T], t_en: &[$T], q_en: &[$T], q_sen: &[$T], geom: &[$T], ldland: &[bool], ldmixs: bool, ldtdkmf: bool, kindex: Option<usize>, njkt: Option<NjktLevels>, ldphylin: bool, nlev: usize, ncol: usize, constants: Option<&ThermodynamicConstants>, conv_constants: Option<&ConvectionConstants>) -> Result<ConvectiveBaseBatch<$T>> {
                fullpos_physics::convection::cape_plume::diagnose_convective_base_batch_with_constants::<$T>(t_enh, q_enh, geom_h, p_h, q_hfl_sfc, ahfs_sfc, t_enqa, kmfl_sfc, t_en, q_en, q_sen, geom, ldland, ldmixs, ldtdkmf, kindex, njkt, ldphylin, nlev, ncol, constants, conv_constants)
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn diagnose_edmf_pbl_batch_with_constants(t: &[$T], q: &[$T], u: &[$T], v: &[$T], p: &[$T], p_h: &[$T], geom: &[$T], geom_h: &[$T], pblh: &[$T], kmfl: &[$T], khfl: &[$T], kqfl: &[$T], slgsm1: Option<&[$T]>, qe: Option<&[$T]>, ldland: &[bool], ptmst: f64, use_eis: bool, ldphylin: bool, njkt: Option<NjktLevels>, nlev: usize, ncol: usize, constants: Option<&ThermodynamicConstants>, conv_constants: Option<&ConvectionConstants>) -> Result<EdmfPblBatch<$T>> {
                fullpos_physics::convection::cape_plume::diagnose_edmf_pbl_batch_with_constants::<$T>(t, q, u, v, p, p_h, geom, geom_h, pblh, kmfl, khfl, kqfl, slgsm1, qe, ldland, ptmst, use_eis, ldphylin, njkt, nlev, ncol, constants, conv_constants)
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn diagnose_convective_lfs_batch_with_constants(t_enh: &[$T], q_enh: &[$T], t_en: &[$T], q_sen: &[$T], geom: &[$T], geom_h: &[$T], p_h: &[$T], t_u: &[$T], q_u: &[$T], mfub: &[$T], prfl: &[$T], kcbot: &[u32], kctop: &[u32], ktype: &[u8], ldcum: &[bool], ldphylin: bool, nlev: usize, ncol: usize, constants: Option<&ThermodynamicConstants>, conv_constants: Option<&ConvectionConstants>) -> Result<ConvectiveLfsBatch<$T>> {
                fullpos_physics::convection::downdraft::diagnose_convective_lfs_batch_with_constants::<$T>(t_enh, q_enh, t_en, q_sen, geom, geom_h, p_h, t_u, q_u, mfub, prfl, kcbot, kctop, ktype, ldcum, ldphylin, nlev, ncol, constants, conv_constants)
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn diagnose_convective_downdraft_batch_with_constants(t_enh: &[$T], q_enh: &[$T], geom: &[$T], geom_h: &[$T], p_h: &[$T], t_d: &[$T], q_d: &[$T], mfu: &[$T], mfd: &[$T], mfd_s: &[$T], mfd_q: &[$T], prfl: &[$T], lddraf: &[bool], dmf_dp_in: Option<&[$T]>, njkt3: Option<usize>, ldphylin: bool, nlev: usize, ncol: usize, constants: Option<&ThermodynamicConstants>, conv_constants: Option<&ConvectionConstants>) -> Result<ConvectiveDowndraftBatch<$T>> {
                fullpos_physics::convection::downdraft::diagnose_convective_downdraft_batch_with_constants::<$T>(t_enh, q_enh, geom, geom_h, p_h, t_d, q_d, mfu, mfd, mfd_s, mfd_q, prfl, lddraf, dmf_dp_in, njkt3, ldphylin, nlev, ncol, constants, conv_constants)
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn diagnose_simplified_updraft_batch_with_constants(q_enh: &[$T], geom: &[$T], geom_h: &[$T], p_h: &[$T], q_sen: &[$T], s_enh: &[$T], t_u: &[$T], q_u: &[$T], l_u: &[$T], wu2_h: &[$T], s_uh: &[$T], buo_h: &[$T], klab: &[u8], llgo_on: &[bool], opts: SimplifiedUpdraftOptions<'_, $T>, nlev: usize, ncol: usize, constants: Option<&ThermodynamicConstants>, conv_constants: Option<&ConvectionConstants>) -> Result<SimplifiedUpdraftBatch<$T>> {
                fullpos_physics::convection::downdraft::diagnose_simplified_updraft_batch_with_constants::<$T>(q_enh, geom, geom_h, p_h, q_sen, s_enh, t_u, q_u, l_u, wu2_h, s_uh, buo_h, klab, llgo_on, opts, nlev, ncol, constants, conv_constants)
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn cell_area_km2_batch(pgaw: &[$T]) -> Result<Vec<$T>> {
                fullpos_physics::convection::lightning::cell_area_km2_batch::<$T>(pgaw)
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn diagnose_lightning_batch_with_constants(p: &[$T], p_half: &[$T], geoh: &[$T], geof: &[$T], t: &[$T], plu: &[$T], pmfu: &[$T], pfplcl: &[$T], pfplcn: &[$T], pqpfroz: Option<&[$T]>, pgaw: &[$T], cape: &[$T], ldcum: &[bool], ldland: &[bool], kcbot: &[u32], kctop: &[u32], nlev: usize, ncol: usize, mode: LightningMode, constants: Option<&ThermodynamicConstants>, conv_constants: Option<&ConvectionConstants>) -> Result<LightningBatch<$T>> {
                fullpos_physics::convection::lightning::diagnose_lightning_batch_with_constants::<$T>(p, p_half, geoh, geof, t, plu, pmfu, pfplcl, pfplcn, pqpfroz, pgaw, cape, ldcum, ldland, kcbot, kctop, nlev, ncol, mode, constants, conv_constants)
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn diagnose_lightning_nox_batch_with_constants(lat_rad: &[$T], p_half: &[$T], geoh: &[$T], geof: &[$T], t: &[$T], ldland: &[bool], ldlinox: &[bool], kctop: &[u32], flash_total: &[$T], flash_ctg: &[$T], nlev: usize, ncol: usize, constants: Option<&ThermodynamicConstants>, conv_constants: Option<&ConvectionConstants>) -> Result<LightningNoxBatch<$T>> {
                fullpos_physics::convection::lightning::diagnose_lightning_nox_batch_with_constants::<$T>(lat_rad, p_half, geoh, geof, t, ldland, ldlinox, kctop, flash_total, flash_ctg, nlev, ncol, constants, conv_constants)
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn diagnose_lightning_and_nox_batch_with_constants(p: &[$T], p_half: &[$T], geoh: &[$T], geof: &[$T], t: &[$T], plu: &[$T], pmfu: &[$T], pfplcl: &[$T], pfplcn: &[$T], pqpfroz: Option<&[$T]>, pgaw: &[$T], lat_rad: &[$T], cape: &[$T], ldcum: &[bool], ldland: &[bool], kcbot: &[u32], kctop: &[u32], nlev: usize, ncol: usize, mode: LightningMode, constants: Option<&ThermodynamicConstants>, conv_constants: Option<&ConvectionConstants>) -> Result<LightningAndNoxBatch<$T>> {
                fullpos_physics::convection::lightning::diagnose_lightning_and_nox_batch_with_constants::<$T>(p, p_half, geoh, geof, t, plu, pmfu, pfplcl, pfplcn, pqpfroz, pgaw, lat_rad, cape, ldcum, ldland, kcbot, kctop, nlev, ncol, mode, constants, conv_constants)
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn diagnose_convective_env_init_batch_with_constants(t_en: &[$T], q_en: &[$T], q_sen: &[$T], u_en: Option<&[$T]>, v_en: Option<&[$T]>, geom: &[$T], geom_h: &[$T], p_h: &[$T], nlev: usize, ncol: usize, njkt2: Option<usize>, ldphylin: bool, constants: Option<&ThermodynamicConstants>, conv_constants: Option<&ConvectionConstants>) -> Result<ConvectiveEnvInitBatch<$T>> {
                fullpos_physics::convection::diagnose_convective_env_init_batch_with_constants::<$T>(t_en, q_en, q_sen, u_en, v_en, geom, geom_h, p_h, nlev, ncol, njkt2, ldphylin, constants, conv_constants)
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn diagnose_convective_ascent_batch_with_constants(t_enh: &[$T], q_enh: &[$T], t_en: &[$T], q_en: &[$T], q_sen: &[$T], litot: &[$T], geom: &[$T], geom_h: &[$T], p: &[$T], p_h: &[$T], vervel: &[$T], t_u: &[$T], q_u: &[$T], l_u: &[$T], klab: &[u8], w_ubase: &[$T], mfub: &[$T], ldcum: &[bool], ktype: &[u8], kcbot: &[u32], kdpl: &[u32], ptsphy: f64, ldtdkmf: bool, ldphylin: bool, njkt7: Option<usize>, nlev: usize, ncol: usize, constants: Option<&ThermodynamicConstants>, conv_constants: Option<&ConvectionConstants>) -> Result<ConvectiveAscentBatch<$T>> {
                fullpos_physics::convection::updraft::diagnose_convective_ascent_batch_with_constants::<$T>(t_enh, q_enh, t_en, q_en, q_sen, litot, geom, geom_h, p, p_h, vervel, t_u, q_u, l_u, klab, w_ubase, mfub, ldcum, ktype, kcbot, kdpl, ptsphy, ldtdkmf, ldphylin, njkt7, nlev, ncol, constants, conv_constants)
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn diagnose_convective_cloud_diag_batch_with_constants(q_u: &[$T], l_u: &[$T], mfu: &[$T], rain: &[$T], kcbot: &[u32], kctop: &[u32], ldcum: &[bool], arprc_in: Option<&[$T]>, ktopc_in: Option<&[u32]>, kbasec_in: Option<&[u32]>, kstep: usize, nradfr: usize, lecumf: bool, leradi: bool, ldphylin: bool, nlev: usize, ncol: usize, constants: Option<&ThermodynamicConstants>, conv_constants: Option<&ConvectionConstants>) -> Result<ConvectiveCloudDiagBatch<$T>> {
                fullpos_physics::convection::updraft::diagnose_convective_cloud_diag_batch_with_constants::<$T>(q_u, l_u, mfu, rain, kcbot, kctop, ldcum, arprc_in, ktopc_in, kbasec_in, kstep, nradfr, lecumf, leradi, ldphylin, nlev, ncol, constants, conv_constants)
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn diagnose_low_level_edr_batch(height_levels: &[f64], wind_speed: Option<&[$T]>, edr: Option<&[$T]>, tke: Option<&[$T]>, ncol: usize, height_level_mode: bool, config: Option<&LowLevelEdrConfig>) -> Result<Vec<$T>> {
                fullpos_physics::eddy_diffusivity::diagnose_low_level_edr_batch::<$T>(height_levels, wind_speed, edr, tke, ncol, height_level_mode, config)
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn diagnose_eddy_diffusivity_batch_with_constants(u: &[$T], v: &[$T], t: &[$T], q: &[$T], p_full: &[$T], geom_full: &[$T], cptgz: &[$T], phr_lw: Option<&[$T]>, phr_sw: Option<&[$T]>, pri: Option<&[$T]>, p_half: &[$T], geom_half: &[$T], z0m: &[$T], kmfl: &[$T], khfl: &[$T], kqfl: &[$T], khvfl: &[$T], zinv: Option<&[$T]>, k_inv: &[u32], k_cbase: &[u32], k_ctop: &[u32], pbl_type: &[u8], nlev: usize, ncol: usize, eddy_constants: Option<&EddyDiffusivityConstants>, surface_constants: Option<&SurfaceLayerConstants>, constants: Option<&ThermodynamicConstants>) -> Result<EddyDiffusivityBatch<$T>> {
                fullpos_physics::eddy_diffusivity::diagnose_eddy_diffusivity_batch_with_constants::<$T>(u, v, t, q, p_full, geom_full, cptgz, phr_lw, phr_sw, pri, p_half, geom_half, z0m, kmfl, khfl, kqfl, khvfl, zinv, k_inv, k_cbase, k_ctop, pbl_type, nlev, ncol, eddy_constants, surface_constants, constants)
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn diagnose_sso_setup_batch_with_constants(p_h: &[$T], p: &[$T], u: &[$T], v: &[$T], t: &[$T], geom: &[$T], hstd: &[$T], theta: &[$T], gamma: &[$T], ld_gwd: Option<&[bool]>, levels: Option<GwdLevels>, nlev: usize, ncol: usize, constants: Option<&ThermodynamicConstants>, gwd_constants: Option<&GravityWaveConstants>) -> Result<SsoSetupBatch<$T>> {
                fullpos_physics::gravity_wave::orographic::diagnose_sso_setup_batch_with_constants::<$T>(p_h, p, u, v, t, geom, hstd, theta, gamma, ld_gwd, levels, nlev, ncol, constants, gwd_constants)
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn diagnose_sso_profile_batch_with_constants(p_h: &[$T], rho: &[$T], stab: &[$T], vph: &[$T], ri: &[$T], tau_init: &[$T], dmod: &[$T], sig: &[$T], hstd: &[$T], kkcrith: &[u32], kcrit: &[u32], kkenvh: &[u32], kknu: &[u32], kknu2: &[u32], ld_gwd: Option<&[bool]>, nlev: usize, ncol: usize, gwd_constants: Option<&GravityWaveConstants>) -> Result<SsoProfileBatch<$T>> {
                fullpos_physics::gravity_wave::orographic::diagnose_sso_profile_batch_with_constants::<$T>(p_h, rho, stab, vph, ri, tau_init, dmod, sig, hstd, kkcrith, kcrit, kkenvh, kknu, kknu2, ld_gwd, nlev, ncol, gwd_constants)
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn diagnose_sso_drag_batch_with_constants(p_h: &[$T], p: &[$T], geom: &[$T], t: &[$T], u: &[$T], v: &[$T], hstd: &[$T], gamma: &[$T], theta: &[$T], sig: &[$T], levels: Option<GwdLevels>, nlev: usize, ncol: usize, constants: Option<&ThermodynamicConstants>, gwd_constants: Option<&GravityWaveConstants>) -> Result<SsoDragBatch<$T>> {
                fullpos_physics::gravity_wave::orographic::diagnose_sso_drag_batch_with_constants::<$T>(p_h, p, geom, t, u, v, hstd, gamma, theta, sig, levels, nlev, ncol, constants, gwd_constants)
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn diagnose_spectral_gwd_batch_with_constants(t: &[$T], u: &[$T], v: &[$T], p: &[$T], p_h: &[$T], geom: &[$T], lat: &[$T], gaw: &[$T], precip: Option<&[$T]>, std_atm: Option<(&[$T], &[$T], &[$T])>, nlev: usize, ncol: usize, levels: Option<GwdLevels>, klaunch: Option<usize>, ptstep: Option<f64>, constants: Option<&ThermodynamicConstants>, gwd_constants: Option<&GravityWaveConstants>) -> Result<SpectralGwdBatch<$T>> {
                fullpos_physics::gravity_wave::spectral::diagnose_spectral_gwd_batch_with_constants::<$T>(t, u, v, p, p_h, geom, lat, gaw, precip, std_atm, nlev, ncol, levels, klaunch, ptstep, constants, gwd_constants)
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn diagnose_spectral_gwd_simplified_batch_with_constants(t: &[$T], u: &[$T], v: &[$T], p: &[$T], p_h: &[$T], geom: &[$T], lat: &[$T], gaw: &[$T], nlev: usize, ncol: usize, levels: Option<GwdLevels>, ptstep: Option<f64>, constants: Option<&ThermodynamicConstants>, gwd_constants: Option<&GravityWaveConstants>) -> Result<SpectralGwdBatch<$T>> {
                fullpos_physics::gravity_wave::spectral::diagnose_spectral_gwd_simplified_batch_with_constants::<$T>(t, u, v, p, p_h, geom, lat, gaw, nlev, ncol, levels, ptstep, constants, gwd_constants)
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn diagnose_surface_canopy_resistance_batch_with_constants(wsa_m1m: &[$T], tsa_m1m: &[$T], t_lev: &[$T], q_lev: &[$T], p_surf: &[$T], tsk_m1m: &[$T], srfd: &[$T], raq: &[$T], plail: &[$T], plaih: &[$T], frti_7: &[$T], frti_8: &[$T], frti_9: &[$T], ktvl: &[u8], ktvh: &[u8], ksoty: &[u8], soil_depths: Option<&[f64]>, rvcovl: Option<&[$T]>, rvcovh: Option<&[$T]>, rvhstrl: Option<&[$T]>, rvhstrh: Option<&[$T]>, rvrsminl: Option<&[$T]>, rvrsminh: Option<&[$T]>, rvrsminb: Option<&[$T]>, wetb_in: Option<&[$T]>, wetl_in: Option<&[$T]>, wetlu_in: Option<&[$T]>, weth_in: Option<&[$T]>, weths_in: Option<&[$T]>, klevs: usize, ncol: usize, tile: usize, leocsa: bool, levgen: bool, leurban: bool, constants: Option<&ThermodynamicConstants>, moist_constants: Option<&MoistThermoConstants>, land_constants: Option<&LandSurfaceConstants>) -> Result<SurfaceCanopyResistanceBatch<$T>> {
                fullpos_physics::land_surface::canopy::diagnose_surface_canopy_resistance_batch_with_constants::<$T>(wsa_m1m, tsa_m1m, t_lev, q_lev, p_surf, tsk_m1m, srfd, raq, plail, plaih, frti_7, frti_8, frti_9, ktvl, ktvh, ksoty, soil_depths, rvcovl, rvcovh, rvhstrl, rvhstrh, rvrsminl, rvrsminh, rvrsminb, wetb_in, wetl_in, wetlu_in, weth_in, weths_in, klevs, ncol, tile, leocsa, levgen, leurban, constants, moist_constants, land_constants)
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn diagnose_surface_evap_partition_batch_with_constants(wlmx: &[$T], t_lev: &[$T], q_lev: &[$T], p_surf: &[$T], tsk_m1m: &[$T], tsa_m1m: &[$T], qs: &[$T], cfq: &[$T], wetb: &[$T], wetl: &[$T], wetlu: &[$T], weth: &[$T], weths: &[$T], tile: usize, dt: f64, constants: Option<&ThermodynamicConstants>, land_constants: Option<&LandSurfaceConstants>) -> Result<SurfaceEvapPartitionBatch<$T>> {
                fullpos_physics::land_surface::canopy::diagnose_surface_evap_partition_batch_with_constants::<$T>(wlmx, t_lev, q_lev, p_surf, tsk_m1m, tsa_m1m, qs, cfq, wetb, wetl, wetlu, weth, weths, tile, dt, constants, land_constants)
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn diagnose_urban_canyon_albedo_batch_with_constants(mu0: &[$T], wall_albedo: Option<&[$T]>, road_albedo: Option<&[$T]>, canyon_hwr: Option<&[$T]>, land_constants: Option<&LandSurfaceConstants>) -> Result<Vec<$T>> {
                fullpos_physics::land_surface::canopy::diagnose_urban_canyon_albedo_batch_with_constants::<$T>(mu0, wall_albedo, road_albedo, canyon_hwr, land_constants)
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn diagnose_surface_kinematic_fluxes_batch_with_constants(u: &[$T], v: &[$T], t: &[$T], q: &[$T], ps: &[$T], cptgz_lev: &[$T], cpts: &[$T], qs: &[$T], cfm: &[$T], cfh: &[$T], cfq: &[$T], cair: &[$T], csat: &[$T], u_curr: Option<&[$T]>, v_curr: Option<&[$T]>, dt: f64, rvdifts: f64, constants: Option<&ThermodynamicConstants>, land_constants: Option<&LandSurfaceConstants>) -> Result<SurfaceKinematicFluxesBatch<$T>> {
                fullpos_physics::land_surface::fluxes::diagnose_surface_kinematic_fluxes_batch_with_constants::<$T>(u, v, t, q, ps, cptgz_lev, cpts, qs, cfm, cfh, cfq, cair, csat, u_curr, v_curr, dt, rvdifts, constants, land_constants)
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn diagnose_skin_conductivity_batch_with_constants(tskm1m: &[$T], tsrf: &[$T], snm_top: &[$T], snm_total: Option<&[$T]>, rsn_top: &[$T], ldsice: &[bool], ktvl: &[u8], ktvh: &[u8], wsa_top: Option<&[$T]>, ksoty: Option<&[u8]>, rvlamskl: Option<&[$T]>, rvlamsksl: Option<&[$T]>, rvlamskh: Option<&[$T]>, rvlamsksh: Option<&[$T]>, rlambdadrym: Option<&[$T]>, rwsatm: Option<&[$T]>, rlamsat1m: Option<&[$T]>, ntiles: usize, ncol: usize, dt: f64, lsicoup: bool, leskti5: bool, leskti8: bool, constants: Option<&ThermodynamicConstants>, land_constants: Option<&LandSurfaceConstants>) -> Result<Vec<$T>> {
                fullpos_physics::land_surface::fluxes::diagnose_skin_conductivity_batch_with_constants::<$T>(tskm1m, tsrf, snm_top, snm_total, rsn_top, ldsice, ktvl, ktvh, wsa_top, ksoty, rvlamskl, rvlamsksl, rvlamskh, rvlamsksh, rlambdadrym, rwsatm, rlamsat1m, ntiles, ncol, dt, lsicoup, leskti5, leskti8, constants, land_constants)
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn diagnose_surface_energy_balance_batch_with_constants(sskm1m: &[$T], tskm1m: &[$T], qskm1m: &[$T], dqsdt: &[$T], rhochu: &[$T], rhocqu: &[$T], alphal: &[$T], alphas: &[$T], ssrfl: &[$T], frti: &[$T], tsrf: &[$T], lamsk: &[$T], slrfl: &[$T], tskrad: &[$T], emis: &[$T], asl: &[$T], bsl: &[$T], aql: &[$T], bql: &[$T], hlice: Option<&[$T]>, ntiles: usize, ncol: usize, lelwdd: bool, lelwtl: bool, constants: Option<&ThermodynamicConstants>, land_constants: Option<&LandSurfaceConstants>) -> Result<SurfaceEnergyBalanceBatch<$T>> {
                fullpos_physics::land_surface::fluxes::diagnose_surface_energy_balance_batch_with_constants::<$T>(sskm1m, tskm1m, qskm1m, dqsdt, rhochu, rhocqu, alphal, alphas, ssrfl, frti, tsrf, lamsk, slrfl, tskrad, emis, asl, bsl, aql, bql, hlice, ntiles, ncol, lelwdd, lelwtl, constants, land_constants)
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn diagnose_surface_gust_batch_with_constants(z0m: &[$T], buom: &[$T], ustar: &[$T], u10m: &[$T], v10m: &[$T], land_constants: Option<&LandSurfaceConstants>) -> Result<Vec<$T>> {
                fullpos_physics::land_surface::fluxes::diagnose_surface_gust_batch_with_constants::<$T>(z0m, buom, ustar, u10m, v10m, land_constants)
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn diagnose_mcica_generator_batch_with_constants(pzf: &[$T], pavg_cf: &[$T], pavg_qlw: &[$T], pavg_qiw: &[$T], pavg_qsw: &[$T], pglat: &[$T], pglon: &[$T], prlc_cf: &[$T], prlc_cw: &[$T], psigma_qcw: &[$T], nlev: usize, ncol: usize, nx_loc: usize, ldpph: bool, ldmaxran: bool, xcw_table: Option<&McicaXcwTable>, constants: Option<&McicaConstants>) -> Result<McicaBatch<$T>> {
                fullpos_physics::mcica::diagnose_mcica_generator_batch_with_constants::<$T>(pzf, pavg_cf, pavg_qlw, pavg_qiw, pavg_qsw, pglat, pglon, prlc_cf, prlc_cw, psigma_qcw, nlev, ncol, nx_loc, ldpph, ldmaxran, xcw_table, constants)
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn diagnose_mcica_clouds_batch_with_constants(pnua: &[$T], pliqwcin: &[$T], picewcin: &[$T], psnowcin: &[$T], prlc_cf: &[$T], prlc_cw: &[$T], pglat: &[$T], pglon: &[$T], psigma_qcw: &[$T], pt: &[$T], pap: &[$T], nlev: usize, ncol: usize, nx_loc: usize, ldpph: bool, ldmaxran: bool, xcw_table: Option<&McicaXcwTable>, constants: Option<&McicaConstants>, thermo_constants: Option<&ThermodynamicConstants>) -> Result<McicaBatch<$T>> {
                fullpos_physics::mcica::diagnose_mcica_clouds_batch_with_constants::<$T>(pnua, pliqwcin, picewcin, psnowcin, prlc_cf, prlc_cw, pglat, pglon, psigma_qcw, pt, pap, nlev, ncol, nx_loc, ldpph, ldmaxran, xcw_table, constants, thermo_constants)
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn diagnose_hydrometeor_visibility_batch_with_constants(rho: &[$T], qr: &[$T], qi: &[$T], qs: &[$T], qg: &[$T], beta_cloud_km: Option<&[$T]>, constants: Option<&MeteoFranceVisibilityConstants>) -> Result<Vec<$T>> {
                fullpos_physics::diagnose_hydrometeor_visibility_batch_with_constants::<$T>(rho, qr, qi, qs, qg, beta_cloud_km, constants)
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn diagnose_dprecips_xfu_batch_with_constants(dprecips: &[$T], ndtprec: usize, ncol: usize, stat: PrecipXfuStat, reset: bool, constants: Option<&MeteoFrancePrecipConstants>) -> Result<Vec<$T>> {
                fullpos_physics::diagnose_dprecips_xfu_batch_with_constants::<$T>(dprecips, ndtprec, ncol, stat, reset, constants)
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn satur_batch_with_moist_constants(p: &[$T], t: &[$T], flag: SaturFlag, ldphylin: bool, constants: Option<&ThermodynamicConstants>, moist_constants: Option<&MoistThermoConstants>) -> Result<Vec<$T>> {
                fullpos_physics::moist_thermo::satur_batch_with_moist_constants::<$T>(p, t, flag, ldphylin, constants, moist_constants)
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn cuadjtq_batch_with_moist_constants(p: &[$T], t: &[$T], q: &[$T], mode: CuadjtqMode, ldphylin: bool, constants: Option<&ThermodynamicConstants>, moist_constants: Option<&MoistThermoConstants>) -> Result<(Vec<$T>, Vec<$T>)> {
                fullpos_physics::moist_thermo::cuadjtq_batch_with_moist_constants::<$T>(p, t, q, mode, ldphylin, constants, moist_constants)
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn wet_bulb_temperature_batch_with_moist_constants(p: &[$T], t: &[$T], q: &[$T], constants: Option<&ThermodynamicConstants>, moist_constants: Option<&MoistThermoConstants>) -> Result<Vec<$T>> {
                fullpos_physics::moist_thermo::wet_bulb_temperature_batch_with_moist_constants::<$T>(p, t, q, constants, moist_constants)
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn lcl_batch_with_moist_constants(p: &[$T], t: &[$T], q: &[$T], constants: Option<&ThermodynamicConstants>, moist_constants: Option<&MoistThermoConstants>) -> Result<(Vec<$T>, Vec<$T>)> {
                fullpos_physics::moist_thermo::lcl_batch_with_moist_constants::<$T>(p, t, q, constants, moist_constants)
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn qsupersatclip_batch_with_moist_constants(p: &[$T], t: &[$T], q: &[$T], flag: SaturFlag, constants: Option<&ThermodynamicConstants>, moist_constants: Option<&MoistThermoConstants>) -> Result<Vec<$T>> {
                fullpos_physics::moist_thermo::qsupersatclip_batch_with_moist_constants::<$T>(p, t, q, flag, constants, moist_constants)
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn diagnose_pbl_height_batch_with_constants(u: &[$T], v: &[$T], t: &[$T], q: &[$T], geom: &[$T], nlev: usize, ncol: usize, khfl: Option<&[$T]>, kqfl: Option<&[$T]>, constants: Option<&ThermodynamicConstants>, pbl_constants: Option<&PblConstants>) -> Result<PblHeightBatch<$T>> {
                fullpos_physics::pbl::diagnose_pbl_height_batch_with_constants::<$T>(u, v, t, q, geom, nlev, ncol, khfl, kqfl, constants, pbl_constants)
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn diagnose_eis_batch_with_constants(t_sfc: &[$T], q_sfc: &[$T], p_sfc: &[$T], t_upper: &[$T], p_upper: &[$T], geom_upper: &[$T], p_mid: &[$T], lcl: Option<&[$T]>, constants: Option<&ThermodynamicConstants>, moist_constants: Option<&MoistThermoConstants>, pbl_constants: Option<&PblConstants>) -> Result<EisBatch<$T>> {
                fullpos_physics::pbl::diagnose_eis_batch_with_constants::<$T>(t_sfc, q_sfc, p_sfc, t_upper, p_upper, geom_upper, p_mid, lcl, constants, moist_constants, pbl_constants)
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn diagnose_inversion_strength_batch_with_constants(t: &[$T], q: &[$T], p: &[$T], geom: &[$T], nlev: usize, ncol: usize, k_upper: Option<usize>, k_mid: Option<usize>, lcl: Option<&[$T]>, constants: Option<&ThermodynamicConstants>, moist_constants: Option<&MoistThermoConstants>, pbl_constants: Option<&PblConstants>) -> Result<InversionStrengthBatch<$T>> {
                fullpos_physics::pbl::diagnose_inversion_strength_batch_with_constants::<$T>(t, q, p, geom, nlev, ncol, k_upper, k_mid, lcl, constants, moist_constants, pbl_constants)
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn diagnose_convective_velocity_scale_batch_with_constants(khfl: &[$T], kqfl: &[$T], t_bot: &[$T], q_bot: &[$T], blh: &[$T], constants: Option<&ThermodynamicConstants>, pbl_constants: Option<&PblConstants>) -> Result<ConvectiveVelocityScaleBatch<$T>> {
                fullpos_physics::pbl::diagnose_convective_velocity_scale_batch_with_constants::<$T>(khfl, kqfl, t_bot, q_bot, blh, constants, pbl_constants)
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn diagnose_layer_richardson_batch_with_constants(u: &[$T], v: &[$T], t: &[$T], q: &[$T], geom: &[$T], nlev: usize, ncol: usize, constants: Option<&ThermodynamicConstants>, pbl_constants: Option<&PblConstants>) -> Result<Vec<$T>> {
                fullpos_physics::pbl::diagnose_layer_richardson_batch_with_constants::<$T>(u, v, t, q, geom, nlev, ncol, constants, pbl_constants)
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn diagnose_turbulence_edr_batch_with_constants(u: &[$T], v: &[$T], tend_udif: &[$T], tend_vdif: &[$T], tenogw_u: &[$T], tenogw_v: &[$T], disscu: &[$T], nlev: usize, ncol: usize, k_top: usize, gwd: Option<&ConvectiveGwdInput<'_, $T>>, constants: Option<&ThermodynamicConstants>, pbl_constants: Option<&PblConstants>) -> Result<TurbulenceEdrBatch<$T>> {
                fullpos_physics::pbl::diagnose_turbulence_edr_batch_with_constants::<$T>(u, v, tend_udif, tend_vdif, tenogw_u, tenogw_v, disscu, nlev, ncol, k_top, gwd, constants, pbl_constants)
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn diagnose_cat_ellrod_batch_with_constants(u: &[$T], v: &[$T], t: &[$T], p: &[$T], geom: &[$T], dudx: &[$T], dvdx: &[$T], vor: &[$T], div: &[$T], nlev: usize, ncol: usize, k_top: usize, ri: Option<&[$T]>, dtdx: Option<&[$T]>, dtdy: Option<&[$T]>, orog: Option<&[$T]>, orog_std: Option<&[$T]>, uv_low: Option<&[$T]>, constants: Option<&ThermodynamicConstants>, pbl_constants: Option<&PblConstants>) -> Result<CatEllrodBatch<$T>> {
                fullpos_physics::pbl::diagnose_cat_ellrod_batch_with_constants::<$T>(u, v, t, p, geom, dudx, dvdx, vor, div, nlev, ncol, k_top, ri, dtdx, dtdy, orog, orog_std, uv_low, constants, pbl_constants)
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn diagnose_refractivity_ducting_batch_with_constants(t: &[$T], q: &[$T], p: &[$T], geom: &[$T], nlev: usize, ncol: usize, return_refractivity: bool, constants: Option<&ThermodynamicConstants>, pbl_constants: Option<&PblConstants>) -> Result<DuctingBatch<$T>> {
                fullpos_physics::pbl::diagnose_refractivity_ducting_batch_with_constants::<$T>(t, q, p, geom, nlev, ncol, return_refractivity, constants, pbl_constants)
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn diagnose_tofd_batch_with_constants(u: &[$T], v: &[$T], geom: &[$T], sigflt: &[$T], nlev: usize, ncol: usize, constants: Option<&ThermodynamicConstants>, pbl_constants: Option<&PblConstants>) -> Result<Vec<$T>> {
                fullpos_physics::pbl::diagnose_tofd_batch_with_constants::<$T>(u, v, geom, sigflt, nlev, ncol, constants, pbl_constants)
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn diagnose_cos_sza_batch_with_constants(sin_lat: &[$T], lon_rad: &[$T], sin_decl: f64, cos_decl: f64, solar_time_rad: f64, timestep_s: f64, nradfr: usize, radiation_timestep: bool, average_sza: bool, centred_time_sza: bool, solar_constants: Option<&SolarZenithConstants>) -> Result<Vec<$T>> {
                fullpos_physics::radiation_microphysics::diagnose_cos_sza_batch_with_constants::<$T>(sin_lat, lon_rad, sin_decl, cos_decl, solar_time_rad, timestep_s, nradfr, radiation_timestep, average_sza, centred_time_sza, solar_constants)
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn diagnose_liquid_effective_radius_batch_with_constants(pressure: &[$T], temperature: &[$T], cloud_frac: &[$T], q_liq: &[$T], q_rain: &[$T], land_frac: &[$T], ccn_land: Option<&[$T]>, ccn_sea: Option<&[$T]>, pert: Option<&[$T]>, nlev: usize, ncol: usize, scheme: LiquidEffectiveRadiusScheme, use_ccn_land_field: bool, use_ccn_sea_field: bool, liq_constants: Option<&LiquidEffectiveRadiusConstants>, constants: Option<&ThermodynamicConstants>) -> Result<Vec<$T>> {
                fullpos_physics::radiation_microphysics::diagnose_liquid_effective_radius_batch_with_constants::<$T>(pressure, temperature, cloud_frac, q_liq, q_rain, land_frac, ccn_land, ccn_sea, pert, nlev, ncol, scheme, use_ccn_land_field, use_ccn_sea_field, liq_constants, constants)
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn diagnose_ice_effective_radius_batch_with_constants(pressure: &[$T], temperature: &[$T], cloud_frac: &[$T], q_ice: &[$T], q_snow: &[$T], sin_lat: &[$T], pert: Option<&[$T]>, nlev: usize, ncol: usize, scheme: IceEffectiveRadiusScheme, lat_varying_min_ice: bool, pertpar: bool, ice_constants: Option<&IceEffectiveRadiusConstants>, constants: Option<&ThermodynamicConstants>) -> Result<Vec<$T>> {
                fullpos_physics::radiation_microphysics::diagnose_ice_effective_radius_batch_with_constants::<$T>(pressure, temperature, cloud_frac, q_ice, q_snow, sin_lat, pert, nlev, ncol, scheme, lat_varying_min_ice, pertpar, ice_constants, constants)
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn diagnose_cdnc_activation_batch_with_constants(aero_ss: &[$T], aero_om: &[$T], aero_bc: &[$T], aero_su: &[$T], aero_du: &[$T], pt: &[$T], pap: &[$T], pl: &[$T], pi: &[$T], pa: &[$T], nlev: usize, ncol: usize, warm_phase: bool, ice_phase: bool, cdnc_constants: Option<&CdncActivationConstants>, constants: Option<&ThermodynamicConstants>) -> Result<CdncActivationBatch<$T>> {
                fullpos_physics::radiation_microphysics::diagnose_cdnc_activation_batch_with_constants::<$T>(aero_ss, aero_om, aero_bc, aero_su, aero_du, pt, pap, pl, pi, pa, nlev, ncol, warm_phase, ice_phase, cdnc_constants, constants)
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn diagnose_cdnc_activation_climatology_batch_with_constants(qaer_su: &[$T], qaer_ss: &[$T], qaer_dd: &[$T], qaer_bc: &[$T], paph: &[$T], pap: &[$T], pt: &[$T], pq: &[$T], pqsat: Option<&[$T]>, pl: &[$T], pi: &[$T], pa: &[$T], nlev: usize, ncol: usize, warm_phase: bool, ice_phase: bool, cdnc_constants: Option<&CdncActivationConstants>, constants: Option<&ThermodynamicConstants>) -> Result<CdncActivationBatch<$T>> {
                fullpos_physics::radiation_microphysics::diagnose_cdnc_activation_climatology_batch_with_constants::<$T>(qaer_su, qaer_ss, qaer_dd, qaer_bc, paph, pap, pt, pq, pqsat, pl, pi, pa, nlev, ncol, warm_phase, ice_phase, cdnc_constants, constants)
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn diagnose_cloud_supersatcheck_batch_with_constants(t: &[$T], q: &[$T], a: &[$T], p: &[$T], ps: &[$T], dt: f64, partition: SupersatPhasePartition, constants: Option<&ThermodynamicConstants>, moist_constants: Option<&MoistThermoConstants>, cloud_constants: Option<&CloudSatAdjConstants>) -> Result<SupersatCheckBatch<$T>> {
                fullpos_physics::supersat::diagnose_cloud_supersatcheck_batch_with_constants::<$T>(t, q, a, p, ps, dt, partition, constants, moist_constants, cloud_constants)
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn diagnose_supsat_batch_with_constants(t: &[$T], q: &[$T], a: &[$T], p: &[$T], p_h: &[$T], pcen_t: Option<&[$T]>, pcen_q: Option<&[$T]>, pcen_a: Option<&[$T]>, pten_t: Option<&[$T]>, pten_q: Option<&[$T]>, pten_a: Option<&[$T]>, pten_ql: Option<&[$T]>, pten_qi: Option<&[$T]>, nlev: usize, ncol: usize, dt: f64, top_level: usize, partition: SupersatPhasePartition, constants: Option<&ThermodynamicConstants>, moist_constants: Option<&MoistThermoConstants>, cloud_constants: Option<&CloudSatAdjConstants>) -> Result<SupsatTendencyBatch<$T>> {
                fullpos_physics::supersat::diagnose_supsat_batch_with_constants::<$T>(t, q, a, p, p_h, pcen_t, pcen_q, pcen_a, pten_t, pten_q, pten_a, pten_ql, pten_qi, nlev, ncol, dt, top_level, partition, constants, moist_constants, cloud_constants)
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn diagnose_cloud_satadj_batch_with_constants(p: &[$T], p_h: &[$T], t: &[$T], q: &[$T], a: &[$T], ql: &[$T], qi: &[$T], cml_t: Option<&[$T]>, cml_q: Option<&[$T]>, cml_a: Option<&[$T]>, cml_l: Option<&[$T]>, cml_i: Option<&[$T]>, hrsw: Option<&[$T]>, hrlw: Option<&[$T]>, vdf_t: Option<&[$T]>, vdf_q: Option<&[$T]>, ludeli_q: Option<&[$T]>, ludeli_t: Option<&[$T]>, vervel: Option<&[$T]>, nlev: usize, ncol: usize, dt: f64, top_level: usize, constants: Option<&ThermodynamicConstants>, moist_constants: Option<&MoistThermoConstants>, cloud_constants: Option<&CloudSatAdjConstants>) -> Result<CloudSatAdjBatch<$T>> {
                fullpos_physics::supersat::diagnose_cloud_satadj_batch_with_constants::<$T>(p, p_h, t, q, a, ql, qi, cml_t, cml_q, cml_a, cml_l, cml_i, hrsw, hrlw, vdf_t, vdf_q, ludeli_q, ludeli_t, vervel, nlev, ncol, dt, top_level, constants, moist_constants, cloud_constants)
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn diagnose_height_wind_batch_with_constants(u: &[$T], v: &[$T], geopotential: &[$T], height: HeightTarget<'_, $T>, nlev: usize, ncol: usize, constants: Option<&ThermodynamicConstants>, blending_constants: Option<&SurfaceBlendingConstants>) -> Result<HeightWindBatch<$T>> {
                fullpos_physics::surface_blending::diagnose_height_wind_batch_with_constants::<$T>(u, v, geopotential, height, nlev, ncol, constants, blending_constants)
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn diagnose_blending_wind_batch_with_constants(u: &[$T], v: &[$T], geopotential: &[$T], blending_height: HeightTarget<'_, $T>, u_curr: Option<&[$T]>, v_curr: Option<&[$T]>, nlev: usize, ncol: usize, constants: Option<&ThermodynamicConstants>, blending_constants: Option<&SurfaceBlendingConstants>) -> Result<Vec<$T>> {
                fullpos_physics::surface_blending::diagnose_blending_wind_batch_with_constants::<$T>(u, v, geopotential, blending_height, u_curr, v_curr, nlev, ncol, constants, blending_constants)
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn sea_roughness_batch_with_surface_constants(u_star: &[$T], charnock: Option<f64>, sea_state_heat: bool, charnock_hq: Option<f64>, constants: Option<&ThermodynamicConstants>, surface_constants: Option<&SurfaceLayerConstants>) -> Result<(Vec<$T>, Vec<$T>, Vec<$T>)> {
                fullpos_physics::surface_layer::sea_roughness_batch_with_surface_constants::<$T>(u_star, charnock, sea_state_heat, charnock_hq, constants, surface_constants)
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn monin_obukhov_from_fluxes_batch_with_surface_constants(sshf: &[$T], slhf: &[$T], ewss: &[$T], nsss: &[$T], t_ref: &[$T], q_ref: &[$T], ps: &[$T], z_m: &[$T], cfg: &MoninObukhovFluxConfig, constants: Option<&ThermodynamicConstants>, surface_constants: Option<&SurfaceLayerConstants>) -> Result<MoninObukhovFluxBatch<$T>> {
                fullpos_physics::surface_layer::monin_obukhov_from_fluxes_batch_with_surface_constants::<$T>(sshf, slhf, ewss, nsss, t_ref, q_ref, ps, z_m, cfg, constants, surface_constants)
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn monin_obukhov_from_profile_batch_with_surface_constants(u: &[$T], v: &[$T], t: &[$T], q: &[$T], ps: &[$T], geomlev: &[$T], cptgzlev: &[$T], cpts: &[$T], qsam: &[$T], z0m: &[$T], z0h: &[$T], z0q: &[$T], buom: &[$T], ucurr: Option<&[$T]>, vcurr: Option<&[$T]>, init_zdl: Option<&[$T]>, cfg: &MoninObukhovProfileConfig, constants: Option<&ThermodynamicConstants>, surface_constants: Option<&SurfaceLayerConstants>) -> Result<MoninObukhovProfileBatch<$T>> {
                fullpos_physics::surface_layer::monin_obukhov_from_profile_batch_with_surface_constants::<$T>(u, v, t, q, ps, geomlev, cptgzlev, cpts, qsam, z0m, z0h, z0q, buom, ucurr, vcurr, init_zdl, cfg, constants, surface_constants)
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn diagnose_screen_level_batch_with_surface_constants(u: &[$T], v: &[$T], q: &[$T], geomlev: &[$T], cpts: &[$T], cptgzlev: &[$T], ps: &[$T], z0m: &[$T], zdl_wind: &[$T], z0ms: &[$T], z0h: &[$T], z0q: &[$T], zdl: &[$T], qsa: &[$T], pblend: Option<&[$T]>, fblend: Option<&[$T]>, ucurr: Option<&[$T]>, vcurr: Option<&[$T]>, lwind: bool, constants: Option<&ThermodynamicConstants>, surface_constants: Option<&SurfaceLayerConstants>, moist_constants: Option<&MoistThermoConstants>) -> Result<ScreenLevelBatch<$T>> {
                fullpos_physics::surface_layer::diagnose_screen_level_batch_with_surface_constants::<$T>(u, v, q, geomlev, cpts, cptgzlev, ps, z0m, zdl_wind, z0ms, z0h, z0q, zdl, qsa, pblend, fblend, ucurr, vcurr, lwind, constants, surface_constants, moist_constants)
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn diagnose_ocean_skin_batch_with_surface_constants(ssr: &[$T], slr: &[$T], sshf: &[$T], slhf: &[$T], ewss: &[$T], nsss: &[$T], u: &[$T], v: &[$T], t_skin_prev: &[$T], sst: &[$T], u_stokes: Option<&[$T]>, v_stokes: Option<&[$T]>, cfg: &OceanSkinConfig, constants: Option<&ThermodynamicConstants>, surface_constants: Option<&SurfaceLayerConstants>) -> Result<OceanSkinBatch<$T>> {
                fullpos_physics::surface_layer::diagnose_ocean_skin_batch_with_surface_constants::<$T>(ssr, slr, sshf, slhf, ewss, nsss, u, v, t_skin_prev, sst, u_stokes, v_stokes, cfg, constants, surface_constants)
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn diagnose_upper_level_edr_batch(u: &[$T], v: &[$T], tend_udif: &[$T], tend_vdif: &[$T], tenogw_u: &[$T], tenogw_v: &[$T], disscu: &[$T], nlev: usize, ncol: usize, k_top: usize, compute_ellrod: bool, severe_turb_opt: bool, grad: Option<&UpperGradKinematicsInput<'_, $T>>, ri: Option<&[$T]>, f3d: Option<&UpperF3dInput<'_, $T>>, gwd: Option<&UpperConvectiveGwdInput<'_, $T>>, thermo_constants: Option<&ThermodynamicConstants>, edr_constants: Option<&UpperLevelEdrConstants>) -> Result<UpperLevelEdrBatch<$T>> {
                fullpos_physics::turbulence_edr::diagnose_upper_level_edr_batch::<$T>(u, v, tend_udif, tend_vdif, tenogw_u, tenogw_v, disscu, nlev, ncol, k_top, compute_ellrod, severe_turb_opt, grad, ri, f3d, gwd, thermo_constants, edr_constants)
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn diagnose_multilayer_edr_batch(pressure: PressureLevels<'_, $T>, indices: &MultiLayerCatIndices<'_, $T>, nlev: usize, ncol: usize, constants: Option<&MultiLayerEdrConstants>) -> Result<MultiLayerEdrBatch<$T>> {
                fullpos_physics::turbulence_edr::diagnose_multilayer_edr_batch::<$T>(pressure, indices, nlev, ncol, constants)
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn diagnose_visibility_zero_aerosol_batch_with_constants(p: &[$T], t: &[$T], ql: &[$T], qi: &[$T], qr: &[$T], qs: &[$T], rh: &[$T], aer_mass_conc: &[$T], algorithm: VisibilityAlgorithm, aerosol_model: &ZeroAerosolExtinction, constants: Option<&ThermodynamicConstants>, cloud_fog_constants: Option<&CloudFogConstants>) -> Result<VisibilityBatch<$T>> {
                fullpos_physics::clouds_fog::diagnose_visibility_with_concrete_aerosol_model_batch_with_constants::<$T, ZeroAerosolExtinction>(p, t, ql, qi, qr, qs, rh, aer_mass_conc, algorithm, aerosol_model, constants, cloud_fog_constants)
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn diagnose_visibility_cams_aerosol_batch_with_constants(p: &[$T], t: &[$T], ql: &[$T], qi: &[$T], qr: &[$T], qs: &[$T], rh: &[$T], aer_mass_conc: &[$T], algorithm: VisibilityAlgorithm, aerosol_model: &CamsHygroscopicExtinction, constants: Option<&ThermodynamicConstants>, cloud_fog_constants: Option<&CloudFogConstants>) -> Result<VisibilityBatch<$T>> {
                fullpos_physics::clouds_fog::diagnose_visibility_with_concrete_aerosol_model_batch_with_constants::<$T, CamsHygroscopicExtinction>(p, t, ql, qi, qr, qs, rh, aer_mass_conc, algorithm, aerosol_model, constants, cloud_fog_constants)
            }
        }
    };
}

impl_physics_float!(f32);
impl_physics_float!(f64);

/// Concrete `opt-level = 3` dispatch for `diagnose_sea_salt_emission_batch_with_constants`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn diagnose_sea_salt_emission_batch_with_constants<T: PhysicsFloat>(
    wind10: &[T],
    lsm: &[T],
    lake_cover: &[T],
    sea_ice: &[T],
    sst: &[T],
    rh: &[T],
    scheme: SeaSaltScheme,
    constants: Option<&ThermodynamicConstants>,
    aerosol_constants: Option<&AerosolConstants>,
) -> Result<Vec<T>> {
    T::diagnose_sea_salt_emission_batch_with_constants(
        wind10,
        lsm,
        lake_cover,
        sea_ice,
        sst,
        rh,
        scheme,
        constants,
        aerosol_constants,
    )
}

/// Concrete `opt-level = 3` dispatch for `diagnose_dust_emission_potential_batch_with_scheme`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn diagnose_dust_emission_potential_batch_with_scheme<T: PhysicsFloat>(
    u_star: &[T],
    wind_gust: &[T],
    bare_soil_frac: &[T],
    clay_frac: &[T],
    soil_moisture: &[T],
    snow_depth: &[T],
    z0m: &[T],
    rho_air: &[T],
    sand_frac: Option<&[T]>,
    lsm: Option<&[T]>,
    scheme: DustEmissionScheme,
    constants: Option<&ThermodynamicConstants>,
    aerosol_constants: Option<&AerosolConstants>,
) -> Result<Vec<T>> {
    T::diagnose_dust_emission_potential_batch_with_scheme(
        u_star,
        wind_gust,
        bare_soil_frac,
        clay_frac,
        soil_moisture,
        snow_depth,
        z0m,
        rho_air,
        sand_frac,
        lsm,
        scheme,
        constants,
        aerosol_constants,
    )
}

/// Concrete `opt-level = 3` dispatch for `diagnose_aerosol_optics_550nm_batch_with_constants`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn diagnose_aerosol_optics_550nm_batch_with_constants<T: PhysicsFloat>(
    p: &[T],
    dp: &[T],
    t: &[T],
    q: &[T],
    species: AerosolSpeciesSlices<'_, T>,
    nlev: usize,
    ncol: usize,
    ss_rh80_flag: bool,
    constants: Option<&ThermodynamicConstants>,
    moist_constants: Option<&MoistThermoConstants>,
    aerosol_constants: Option<&AerosolConstants>,
) -> Result<AerosolOpticsBatch<T>> {
    T::diagnose_aerosol_optics_550nm_batch_with_constants(
        p,
        dp,
        t,
        q,
        species,
        nlev,
        ncol,
        ss_rh80_flag,
        constants,
        moist_constants,
        aerosol_constants,
    )
}

/// Concrete `opt-level = 3` dispatch for `diagnose_aerosol_lidar_532nm_batch_with_constants`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn diagnose_aerosol_lidar_532nm_batch_with_constants<T: PhysicsFloat>(
    p: &[T],
    dp: &[T],
    dz: &[T],
    t: &[T],
    species: AerosolSpeciesSlices<'_, T>,
    rh: &[T],
    nlev: usize,
    ncol: usize,
    ss_rh80_flag: bool,
    constants: Option<&ThermodynamicConstants>,
    aerosol_constants: Option<&AerosolConstants>,
) -> Result<AerosolLidarBatch<T>> {
    T::diagnose_aerosol_lidar_532nm_batch_with_constants(
        p,
        dp,
        dz,
        t,
        species,
        rh,
        nlev,
        ncol,
        ss_rh80_flag,
        constants,
        aerosol_constants,
    )
}

/// Concrete `opt-level = 3` dispatch for `diagnose_aerosol_gravitational_settling_batch_with_constants`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn diagnose_aerosol_gravitational_settling_batch_with_constants<T: PhysicsFloat>(
    diameter: &[T],
    sigma: &[T],
    dvisc: &[T],
    mfpa: &[T],
    rho_p: &[T],
    moment: i32,
    constants: Option<&ThermodynamicConstants>,
    drydep_constants: Option<&DryDepositionConstants>,
) -> Result<Vec<T>> {
    T::diagnose_aerosol_gravitational_settling_batch_with_constants(
        diameter,
        sigma,
        dvisc,
        mfpa,
        rho_p,
        moment,
        constants,
        drydep_constants,
    )
}

/// Concrete `opt-level = 3` dispatch for `diagnose_aerosol_dry_deposition_velocity_batch_with_constants`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn diagnose_aerosol_dry_deposition_velocity_batch_with_constants<T: PhysicsFloat>(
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
    T::diagnose_aerosol_dry_deposition_velocity_batch_with_constants(
        season_we,
        veg_zh,
        rho_p,
        wet_diameter,
        sigma,
        z0m,
        ustar,
        temperature,
        rho_air,
        veg_ifs,
        lai,
        dust_rebound,
        ra,
        scheme,
        constants,
        drydep_constants,
    )
}

/// Concrete `opt-level = 3` dispatch for `diagnose_drydep_season_landuse_batch_with_constants`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn diagnose_drydep_season_landuse_batch_with_constants<T: PhysicsFloat>(
    lat: &[T],
    tile: &[i32],
    veg_ifs: &[i32],
    month: i32,
    day: i32,
    scheme: DryDepSeasonScheme,
    drydep_constants: Option<&DryDepositionConstants>,
) -> Result<DryDepSeasonLanduseBatch> {
    T::diagnose_drydep_season_landuse_batch_with_constants(
        lat,
        tile,
        veg_ifs,
        month,
        day,
        scheme,
        drydep_constants,
    )
}

/// Concrete `opt-level = 3` dispatch for `diagnose_drydep_laminar_resistance_batch_with_constants`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn diagnose_drydep_laminar_resistance_batch_with_constants<T: PhysicsFloat>(
    ustar: &[T],
    diffusivity_ratio: &[T],
    ts: Option<&[T]>,
    pressure: Option<&[T]>,
    molar_mass: Option<&[T]>,
    scheme: LaminarResScheme,
    constants: Option<&ThermodynamicConstants>,
    drydep_constants: Option<&DryDepositionConstants>,
) -> Result<Vec<T>> {
    T::diagnose_drydep_laminar_resistance_batch_with_constants(
        ustar,
        diffusivity_ratio,
        ts,
        pressure,
        molar_mass,
        scheme,
        constants,
        drydep_constants,
    )
}

/// Concrete `opt-level = 3` dispatch for `diagnose_drydep_surface_resistance_batch_with_constants`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn diagnose_drydep_surface_resistance_batch_with_constants<T: PhysicsFloat>(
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
    T::diagnose_drydep_surface_resistance_batch_with_constants(
        ts,
        solar_rad,
        rsto,
        tile,
        tile_nowet,
        veg_type,
        species,
        henry,
        henry_exp,
        diffusivity_ratio,
        reactivity,
        season_we,
        lai,
        cos_sza,
        molar_mass,
        pressure,
        kchem_drydep,
        scheme,
        constants,
        drydep_constants,
    )
}

/// Concrete `opt-level = 3` dispatch for `diagnose_gas_dry_deposition_velocity_batch_with_constants`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn diagnose_gas_dry_deposition_velocity_batch_with_constants<T: PhysicsFloat>(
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
    T::diagnose_gas_dry_deposition_velocity_batch_with_constants(
        tile_fracs,
        lat,
        pcvl,
        pcvh,
        plail,
        plaih,
        ktvl,
        ktvh,
        pcrl,
        pcrh,
        pcrhs,
        ts,
        solar_rad,
        kclev,
        ustar,
        pressure,
        cos_sza,
        month,
        species,
        henry,
        henry_exp,
        diffusivity_ratio,
        reactivity,
        molar_mass,
        kchem_drydep,
        scheme,
        ktiles,
        ncol,
        constants,
        drydep_constants,
    )
}

/// Concrete `opt-level = 3` dispatch for `diagnose_eqsam4clim_batch_with_constants`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn diagnose_eqsam4clim_batch_with_constants<T: PhysicsFloat>(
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
    T::diagnose_eqsam4clim_batch_with_constants(
        pressure,
        temperature,
        rh,
        nh4,
        na,
        k,
        ca,
        mg,
        so4,
        hso4,
        no3,
        cl,
        cloud_water,
        rain_water,
        aer_water_in,
        dry_diameter,
        constants,
        eqsam_constants,
    )
}

/// Concrete `opt-level = 3` dispatch for `diagnose_eqsam4clim_ifs_batch_with_constants`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn diagnose_eqsam4clim_ifs_batch_with_constants<T: PhysicsFloat>(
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
    T::diagnose_eqsam4clim_ifs_batch_with_constants(
        pressure,
        temperature,
        rho,
        dz,
        dp,
        rh,
        so4,
        no3_1,
        no3_2,
        nh4,
        nh3,
        hno3,
        dust1,
        dust2,
        dust3,
        om1,
        om2,
        bc1,
        bc2,
        soa1,
        soa2,
        ss1,
        ss2,
        ss3,
        ql,
        cloud_frac,
        precip_cov,
        flxr,
        flxs,
        flxrc,
        flxsc,
        aer_ph_in,
        cloud_ph_in,
        rain_ph_in,
        k_trop,
        frac_ca1,
        frac_ca2,
        dt,
        trop_offset,
        nlev,
        ncol,
        constants,
        eqsam_constants,
    )
}

/// Concrete `opt-level = 3` dispatch for `diagnose_ac_cloud_model_batch_with_constants`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn diagnose_ac_cloud_model_batch_with_constants<T: PhysicsFloat>(
    pdelp: &[T],
    pneb: &[T],
    pqi: &[T],
    pql: &[T],
    pr: &[T],
    paprsf: &[T],
    pt: &[T],
    pepsneb: f64,
    nlev: usize,
    ncol: usize,
    constants: Option<&ThermodynamicConstants>,
    optics_constants: Option<&AcranebCloudOpticsConstants>,
) -> Result<AcranebCloudOpticsBatch<T>> {
    T::diagnose_ac_cloud_model_batch_with_constants(
        pdelp,
        pneb,
        pqi,
        pql,
        pr,
        paprsf,
        pt,
        pepsneb,
        nlev,
        ncol,
        constants,
        optics_constants,
    )
}

/// Concrete `opt-level = 3` dispatch for `diagnose_ac_cloud_model2_batch_with_constants`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn diagnose_ac_cloud_model2_batch_with_constants<T: PhysicsFloat>(
    pdelp: &[T],
    pneb: &[T],
    pqi: &[T],
    pql: &[T],
    pr: &[T],
    paprsf: &[T],
    pt: &[T],
    pdeosa: &[T],
    daylight_mask: Option<&[bool]>,
    nlev: usize,
    ncol: usize,
    constants: Option<&ThermodynamicConstants>,
    optics_constants: Option<&Acraneb2CloudOpticsConstants>,
) -> Result<Acraneb2CloudOpticsBatch<T>> {
    T::diagnose_ac_cloud_model2_batch_with_constants(
        pdelp,
        pneb,
        pqi,
        pql,
        pr,
        paprsf,
        pt,
        pdeosa,
        daylight_mask,
        nlev,
        ncol,
        constants,
        optics_constants,
    )
}

/// Concrete `opt-level = 3` dispatch for `diagnose_cloud_cover_batch_with_constants`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn diagnose_cloud_cover_batch_with_constants<T: PhysicsFloat>(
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
    T::diagnose_cloud_cover_batch_with_constants(
        p_half,
        cc,
        nlev,
        ncol,
        scheme,
        decorr_lat_mode,
        p_mid,
        t,
        lat_rad,
        constants,
        cloud_fog_constants,
    )
}

/// Concrete `opt-level = 3` dispatch for `diagnose_cloud_base_and_levels_batch_with_constants`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn diagnose_cloud_base_and_levels_batch_with_constants<T: PhysicsFloat>(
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
    T::diagnose_cloud_base_and_levels_batch_with_constants(
        p,
        t,
        q,
        ql,
        qi,
        cc,
        geom,
        nlev,
        ncol,
        cbase_conv_m,
        constants,
        cloud_fog_constants,
    )
}

/// Concrete `opt-level = 3` dispatch for `diagnose_precip_type_batch_with_constants`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn diagnose_precip_type_batch_with_constants<T: PhysicsFloat>(
    fplcl: &[T],
    fplcn: &[T],
    fplsl: &[T],
    fplsn: &[T],
    rainfrac_toprfz: &[T],
    t2m: &[T],
    constants: Option<&ThermodynamicConstants>,
    cloud_fog_constants: Option<&CloudFogConstants>,
) -> Result<PrecipTypeBatch<T>> {
    T::diagnose_precip_type_batch_with_constants(
        fplcl,
        fplcn,
        fplsl,
        fplsn,
        rainfrac_toprfz,
        t2m,
        constants,
        cloud_fog_constants,
    )
}

/// Concrete `opt-level = 3` dispatch for `diagnose_visibility_batch_with_constants`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn diagnose_visibility_batch_with_constants<T: PhysicsFloat>(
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
    T::diagnose_visibility_batch_with_constants(
        p,
        t,
        ql,
        qi,
        qr,
        qs,
        aer_ext,
        algorithm,
        constants,
        cloud_fog_constants,
    )
}

/// Concrete `opt-level = 3` dispatch for `diagnose_sea_fog_batch_with_constants`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn diagnose_sea_fog_batch_with_constants<T: PhysicsFloat>(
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
    T::diagnose_sea_fog_batch_with_constants(
        t,
        q,
        p,
        geom,
        ql,
        qi,
        qr,
        qs,
        cc,
        nlev,
        ncol,
        p_half_or_dp,
        sst,
        aer_ext_sfc,
        eis,
        algorithm,
        constants,
        moist_constants,
        cloud_fog_constants,
    )
}

/// Concrete `opt-level = 3` dispatch for `diagnose_icing_batch_with_constants`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn diagnose_icing_batch_with_constants<T: PhysicsFloat>(
    temperature: &[T],
    relative_humidity: &[T],
    rh_in_percent: bool,
    icing_constants: Option<&IcingConstants>,
) -> Result<Vec<T>> {
    T::diagnose_icing_batch_with_constants(
        temperature,
        relative_humidity,
        rh_in_percent,
        icing_constants,
    )
}

/// Concrete `opt-level = 3` dispatch for `diagnose_cape_cin_batch_with_constants`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn diagnose_cape_cin_batch_with_constants<T: PhysicsFloat>(
    p: &[T],
    p_h: &[T],
    t: &[T],
    q: &[T],
    nlev: usize,
    ncol: usize,
    njkt: Option<NjktLevels>,
    ldphylin: bool,
    constants: Option<&ThermodynamicConstants>,
    conv_constants: Option<&ConvectionConstants>,
) -> Result<CapeCinBatch<T>> {
    T::diagnose_cape_cin_batch_with_constants(
        p,
        p_h,
        t,
        q,
        nlev,
        ncol,
        njkt,
        ldphylin,
        constants,
        conv_constants,
    )
}

/// Concrete `opt-level = 3` dispatch for `diagnose_convective_base_batch_with_constants`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn diagnose_convective_base_batch_with_constants<T: PhysicsFloat>(
    t_enh: &[T],
    q_enh: &[T],
    geom_h: &[T],
    p_h: &[T],
    q_hfl_sfc: &[T],
    ahfs_sfc: &[T],
    t_enqa: Option<&[T]>,
    kmfl_sfc: &[T],
    t_en: &[T],
    q_en: &[T],
    q_sen: &[T],
    geom: &[T],
    ldland: &[bool],
    ldmixs: bool,
    ldtdkmf: bool,
    kindex: Option<usize>,
    njkt: Option<NjktLevels>,
    ldphylin: bool,
    nlev: usize,
    ncol: usize,
    constants: Option<&ThermodynamicConstants>,
    conv_constants: Option<&ConvectionConstants>,
) -> Result<ConvectiveBaseBatch<T>> {
    T::diagnose_convective_base_batch_with_constants(
        t_enh,
        q_enh,
        geom_h,
        p_h,
        q_hfl_sfc,
        ahfs_sfc,
        t_enqa,
        kmfl_sfc,
        t_en,
        q_en,
        q_sen,
        geom,
        ldland,
        ldmixs,
        ldtdkmf,
        kindex,
        njkt,
        ldphylin,
        nlev,
        ncol,
        constants,
        conv_constants,
    )
}

/// Concrete `opt-level = 3` dispatch for `diagnose_edmf_pbl_batch_with_constants`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn diagnose_edmf_pbl_batch_with_constants<T: PhysicsFloat>(
    t: &[T],
    q: &[T],
    u: &[T],
    v: &[T],
    p: &[T],
    p_h: &[T],
    geom: &[T],
    geom_h: &[T],
    pblh: &[T],
    kmfl: &[T],
    khfl: &[T],
    kqfl: &[T],
    slgsm1: Option<&[T]>,
    qe: Option<&[T]>,
    ldland: &[bool],
    ptmst: f64,
    use_eis: bool,
    ldphylin: bool,
    njkt: Option<NjktLevels>,
    nlev: usize,
    ncol: usize,
    constants: Option<&ThermodynamicConstants>,
    conv_constants: Option<&ConvectionConstants>,
) -> Result<EdmfPblBatch<T>> {
    T::diagnose_edmf_pbl_batch_with_constants(
        t,
        q,
        u,
        v,
        p,
        p_h,
        geom,
        geom_h,
        pblh,
        kmfl,
        khfl,
        kqfl,
        slgsm1,
        qe,
        ldland,
        ptmst,
        use_eis,
        ldphylin,
        njkt,
        nlev,
        ncol,
        constants,
        conv_constants,
    )
}

/// Concrete `opt-level = 3` dispatch for `diagnose_convective_lfs_batch_with_constants`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn diagnose_convective_lfs_batch_with_constants<T: PhysicsFloat>(
    t_enh: &[T],
    q_enh: &[T],
    t_en: &[T],
    q_sen: &[T],
    geom: &[T],
    geom_h: &[T],
    p_h: &[T],
    t_u: &[T],
    q_u: &[T],
    mfub: &[T],
    prfl: &[T],
    kcbot: &[u32],
    kctop: &[u32],
    ktype: &[u8],
    ldcum: &[bool],
    ldphylin: bool,
    nlev: usize,
    ncol: usize,
    constants: Option<&ThermodynamicConstants>,
    conv_constants: Option<&ConvectionConstants>,
) -> Result<ConvectiveLfsBatch<T>> {
    T::diagnose_convective_lfs_batch_with_constants(
        t_enh,
        q_enh,
        t_en,
        q_sen,
        geom,
        geom_h,
        p_h,
        t_u,
        q_u,
        mfub,
        prfl,
        kcbot,
        kctop,
        ktype,
        ldcum,
        ldphylin,
        nlev,
        ncol,
        constants,
        conv_constants,
    )
}

/// Concrete `opt-level = 3` dispatch for `diagnose_convective_downdraft_batch_with_constants`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn diagnose_convective_downdraft_batch_with_constants<T: PhysicsFloat>(
    t_enh: &[T],
    q_enh: &[T],
    geom: &[T],
    geom_h: &[T],
    p_h: &[T],
    t_d: &[T],
    q_d: &[T],
    mfu: &[T],
    mfd: &[T],
    mfd_s: &[T],
    mfd_q: &[T],
    prfl: &[T],
    lddraf: &[bool],
    dmf_dp_in: Option<&[T]>,
    njkt3: Option<usize>,
    ldphylin: bool,
    nlev: usize,
    ncol: usize,
    constants: Option<&ThermodynamicConstants>,
    conv_constants: Option<&ConvectionConstants>,
) -> Result<ConvectiveDowndraftBatch<T>> {
    T::diagnose_convective_downdraft_batch_with_constants(
        t_enh,
        q_enh,
        geom,
        geom_h,
        p_h,
        t_d,
        q_d,
        mfu,
        mfd,
        mfd_s,
        mfd_q,
        prfl,
        lddraf,
        dmf_dp_in,
        njkt3,
        ldphylin,
        nlev,
        ncol,
        constants,
        conv_constants,
    )
}

/// Concrete `opt-level = 3` dispatch for `diagnose_simplified_updraft_batch_with_constants`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn diagnose_simplified_updraft_batch_with_constants<T: PhysicsFloat>(
    q_enh: &[T],
    geom: &[T],
    geom_h: &[T],
    p_h: &[T],
    q_sen: &[T],
    s_enh: &[T],
    t_u: &[T],
    q_u: &[T],
    l_u: &[T],
    wu2_h: &[T],
    s_uh: &[T],
    buo_h: &[T],
    klab: &[u8],
    llgo_on: &[bool],
    opts: SimplifiedUpdraftOptions<'_, T>,
    nlev: usize,
    ncol: usize,
    constants: Option<&ThermodynamicConstants>,
    conv_constants: Option<&ConvectionConstants>,
) -> Result<SimplifiedUpdraftBatch<T>> {
    T::diagnose_simplified_updraft_batch_with_constants(
        q_enh,
        geom,
        geom_h,
        p_h,
        q_sen,
        s_enh,
        t_u,
        q_u,
        l_u,
        wu2_h,
        s_uh,
        buo_h,
        klab,
        llgo_on,
        opts,
        nlev,
        ncol,
        constants,
        conv_constants,
    )
}

/// Concrete `opt-level = 3` dispatch for `cell_area_km2_batch`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn cell_area_km2_batch<T: PhysicsFloat>(pgaw: &[T]) -> Result<Vec<T>> {
    T::cell_area_km2_batch(pgaw)
}

/// Concrete `opt-level = 3` dispatch for `diagnose_lightning_batch_with_constants`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn diagnose_lightning_batch_with_constants<T: PhysicsFloat>(
    p: &[T],
    p_half: &[T],
    geoh: &[T],
    geof: &[T],
    t: &[T],
    plu: &[T],
    pmfu: &[T],
    pfplcl: &[T],
    pfplcn: &[T],
    pqpfroz: Option<&[T]>,
    pgaw: &[T],
    cape: &[T],
    ldcum: &[bool],
    ldland: &[bool],
    kcbot: &[u32],
    kctop: &[u32],
    nlev: usize,
    ncol: usize,
    mode: LightningMode,
    constants: Option<&ThermodynamicConstants>,
    conv_constants: Option<&ConvectionConstants>,
) -> Result<LightningBatch<T>> {
    T::diagnose_lightning_batch_with_constants(
        p,
        p_half,
        geoh,
        geof,
        t,
        plu,
        pmfu,
        pfplcl,
        pfplcn,
        pqpfroz,
        pgaw,
        cape,
        ldcum,
        ldland,
        kcbot,
        kctop,
        nlev,
        ncol,
        mode,
        constants,
        conv_constants,
    )
}

/// Concrete `opt-level = 3` dispatch for `diagnose_lightning_nox_batch_with_constants`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn diagnose_lightning_nox_batch_with_constants<T: PhysicsFloat>(
    lat_rad: &[T],
    p_half: &[T],
    geoh: &[T],
    geof: &[T],
    t: &[T],
    ldland: &[bool],
    ldlinox: &[bool],
    kctop: &[u32],
    flash_total: &[T],
    flash_ctg: &[T],
    nlev: usize,
    ncol: usize,
    constants: Option<&ThermodynamicConstants>,
    conv_constants: Option<&ConvectionConstants>,
) -> Result<LightningNoxBatch<T>> {
    T::diagnose_lightning_nox_batch_with_constants(
        lat_rad,
        p_half,
        geoh,
        geof,
        t,
        ldland,
        ldlinox,
        kctop,
        flash_total,
        flash_ctg,
        nlev,
        ncol,
        constants,
        conv_constants,
    )
}

/// Concrete `opt-level = 3` dispatch for `diagnose_lightning_and_nox_batch_with_constants`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn diagnose_lightning_and_nox_batch_with_constants<T: PhysicsFloat>(
    p: &[T],
    p_half: &[T],
    geoh: &[T],
    geof: &[T],
    t: &[T],
    plu: &[T],
    pmfu: &[T],
    pfplcl: &[T],
    pfplcn: &[T],
    pqpfroz: Option<&[T]>,
    pgaw: &[T],
    lat_rad: &[T],
    cape: &[T],
    ldcum: &[bool],
    ldland: &[bool],
    kcbot: &[u32],
    kctop: &[u32],
    nlev: usize,
    ncol: usize,
    mode: LightningMode,
    constants: Option<&ThermodynamicConstants>,
    conv_constants: Option<&ConvectionConstants>,
) -> Result<LightningAndNoxBatch<T>> {
    T::diagnose_lightning_and_nox_batch_with_constants(
        p,
        p_half,
        geoh,
        geof,
        t,
        plu,
        pmfu,
        pfplcl,
        pfplcn,
        pqpfroz,
        pgaw,
        lat_rad,
        cape,
        ldcum,
        ldland,
        kcbot,
        kctop,
        nlev,
        ncol,
        mode,
        constants,
        conv_constants,
    )
}

/// Concrete `opt-level = 3` dispatch for `diagnose_convective_env_init_batch_with_constants`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn diagnose_convective_env_init_batch_with_constants<T: PhysicsFloat>(
    t_en: &[T],
    q_en: &[T],
    q_sen: &[T],
    u_en: Option<&[T]>,
    v_en: Option<&[T]>,
    geom: &[T],
    geom_h: &[T],
    p_h: &[T],
    nlev: usize,
    ncol: usize,
    njkt2: Option<usize>,
    ldphylin: bool,
    constants: Option<&ThermodynamicConstants>,
    conv_constants: Option<&ConvectionConstants>,
) -> Result<ConvectiveEnvInitBatch<T>> {
    T::diagnose_convective_env_init_batch_with_constants(
        t_en,
        q_en,
        q_sen,
        u_en,
        v_en,
        geom,
        geom_h,
        p_h,
        nlev,
        ncol,
        njkt2,
        ldphylin,
        constants,
        conv_constants,
    )
}

/// Concrete `opt-level = 3` dispatch for `diagnose_convective_ascent_batch_with_constants`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn diagnose_convective_ascent_batch_with_constants<T: PhysicsFloat>(
    t_enh: &[T],
    q_enh: &[T],
    t_en: &[T],
    q_en: &[T],
    q_sen: &[T],
    litot: &[T],
    geom: &[T],
    geom_h: &[T],
    p: &[T],
    p_h: &[T],
    vervel: &[T],
    t_u: &[T],
    q_u: &[T],
    l_u: &[T],
    klab: &[u8],
    w_ubase: &[T],
    mfub: &[T],
    ldcum: &[bool],
    ktype: &[u8],
    kcbot: &[u32],
    kdpl: &[u32],
    ptsphy: f64,
    ldtdkmf: bool,
    ldphylin: bool,
    njkt7: Option<usize>,
    nlev: usize,
    ncol: usize,
    constants: Option<&ThermodynamicConstants>,
    conv_constants: Option<&ConvectionConstants>,
) -> Result<ConvectiveAscentBatch<T>> {
    T::diagnose_convective_ascent_batch_with_constants(
        t_enh,
        q_enh,
        t_en,
        q_en,
        q_sen,
        litot,
        geom,
        geom_h,
        p,
        p_h,
        vervel,
        t_u,
        q_u,
        l_u,
        klab,
        w_ubase,
        mfub,
        ldcum,
        ktype,
        kcbot,
        kdpl,
        ptsphy,
        ldtdkmf,
        ldphylin,
        njkt7,
        nlev,
        ncol,
        constants,
        conv_constants,
    )
}

/// Concrete `opt-level = 3` dispatch for `diagnose_convective_cloud_diag_batch_with_constants`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn diagnose_convective_cloud_diag_batch_with_constants<T: PhysicsFloat>(
    q_u: &[T],
    l_u: &[T],
    mfu: &[T],
    rain: &[T],
    kcbot: &[u32],
    kctop: &[u32],
    ldcum: &[bool],
    arprc_in: Option<&[T]>,
    ktopc_in: Option<&[u32]>,
    kbasec_in: Option<&[u32]>,
    kstep: usize,
    nradfr: usize,
    lecumf: bool,
    leradi: bool,
    ldphylin: bool,
    nlev: usize,
    ncol: usize,
    constants: Option<&ThermodynamicConstants>,
    conv_constants: Option<&ConvectionConstants>,
) -> Result<ConvectiveCloudDiagBatch<T>> {
    T::diagnose_convective_cloud_diag_batch_with_constants(
        q_u,
        l_u,
        mfu,
        rain,
        kcbot,
        kctop,
        ldcum,
        arprc_in,
        ktopc_in,
        kbasec_in,
        kstep,
        nradfr,
        lecumf,
        leradi,
        ldphylin,
        nlev,
        ncol,
        constants,
        conv_constants,
    )
}

/// Concrete `opt-level = 3` dispatch for `diagnose_low_level_edr_batch`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn diagnose_low_level_edr_batch<T: PhysicsFloat>(
    height_levels: &[f64],
    wind_speed: Option<&[T]>,
    edr: Option<&[T]>,
    tke: Option<&[T]>,
    ncol: usize,
    height_level_mode: bool,
    config: Option<&LowLevelEdrConfig>,
) -> Result<Vec<T>> {
    T::diagnose_low_level_edr_batch(
        height_levels,
        wind_speed,
        edr,
        tke,
        ncol,
        height_level_mode,
        config,
    )
}

/// Concrete `opt-level = 3` dispatch for `diagnose_eddy_diffusivity_batch_with_constants`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn diagnose_eddy_diffusivity_batch_with_constants<T: PhysicsFloat>(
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
    T::diagnose_eddy_diffusivity_batch_with_constants(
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
        zinv,
        k_inv,
        k_cbase,
        k_ctop,
        pbl_type,
        nlev,
        ncol,
        eddy_constants,
        surface_constants,
        constants,
    )
}

/// Concrete `opt-level = 3` dispatch for `diagnose_sso_setup_batch_with_constants`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn diagnose_sso_setup_batch_with_constants<T: PhysicsFloat>(
    p_h: &[T],
    p: &[T],
    u: &[T],
    v: &[T],
    t: &[T],
    geom: &[T],
    hstd: &[T],
    theta: &[T],
    gamma: &[T],
    ld_gwd: Option<&[bool]>,
    levels: Option<GwdLevels>,
    nlev: usize,
    ncol: usize,
    constants: Option<&ThermodynamicConstants>,
    gwd_constants: Option<&GravityWaveConstants>,
) -> Result<SsoSetupBatch<T>> {
    T::diagnose_sso_setup_batch_with_constants(
        p_h,
        p,
        u,
        v,
        t,
        geom,
        hstd,
        theta,
        gamma,
        ld_gwd,
        levels,
        nlev,
        ncol,
        constants,
        gwd_constants,
    )
}

/// Concrete `opt-level = 3` dispatch for `diagnose_sso_profile_batch_with_constants`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn diagnose_sso_profile_batch_with_constants<T: PhysicsFloat>(
    p_h: &[T],
    rho: &[T],
    stab: &[T],
    vph: &[T],
    ri: &[T],
    tau_init: &[T],
    dmod: &[T],
    sig: &[T],
    hstd: &[T],
    kkcrith: &[u32],
    kcrit: &[u32],
    kkenvh: &[u32],
    kknu: &[u32],
    kknu2: &[u32],
    ld_gwd: Option<&[bool]>,
    nlev: usize,
    ncol: usize,
    gwd_constants: Option<&GravityWaveConstants>,
) -> Result<SsoProfileBatch<T>> {
    T::diagnose_sso_profile_batch_with_constants(
        p_h,
        rho,
        stab,
        vph,
        ri,
        tau_init,
        dmod,
        sig,
        hstd,
        kkcrith,
        kcrit,
        kkenvh,
        kknu,
        kknu2,
        ld_gwd,
        nlev,
        ncol,
        gwd_constants,
    )
}

/// Concrete `opt-level = 3` dispatch for `diagnose_sso_drag_batch_with_constants`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn diagnose_sso_drag_batch_with_constants<T: PhysicsFloat>(
    p_h: &[T],
    p: &[T],
    geom: &[T],
    t: &[T],
    u: &[T],
    v: &[T],
    hstd: &[T],
    gamma: &[T],
    theta: &[T],
    sig: &[T],
    levels: Option<GwdLevels>,
    nlev: usize,
    ncol: usize,
    constants: Option<&ThermodynamicConstants>,
    gwd_constants: Option<&GravityWaveConstants>,
) -> Result<SsoDragBatch<T>> {
    T::diagnose_sso_drag_batch_with_constants(
        p_h,
        p,
        geom,
        t,
        u,
        v,
        hstd,
        gamma,
        theta,
        sig,
        levels,
        nlev,
        ncol,
        constants,
        gwd_constants,
    )
}

/// Concrete `opt-level = 3` dispatch for `diagnose_spectral_gwd_batch_with_constants`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn diagnose_spectral_gwd_batch_with_constants<T: PhysicsFloat>(
    t: &[T],
    u: &[T],
    v: &[T],
    p: &[T],
    p_h: &[T],
    geom: &[T],
    lat: &[T],
    gaw: &[T],
    precip: Option<&[T]>,
    std_atm: Option<(&[T], &[T], &[T])>,
    nlev: usize,
    ncol: usize,
    levels: Option<GwdLevels>,
    klaunch: Option<usize>,
    ptstep: Option<f64>,
    constants: Option<&ThermodynamicConstants>,
    gwd_constants: Option<&GravityWaveConstants>,
) -> Result<SpectralGwdBatch<T>> {
    T::diagnose_spectral_gwd_batch_with_constants(
        t,
        u,
        v,
        p,
        p_h,
        geom,
        lat,
        gaw,
        precip,
        std_atm,
        nlev,
        ncol,
        levels,
        klaunch,
        ptstep,
        constants,
        gwd_constants,
    )
}

/// Concrete `opt-level = 3` dispatch for `diagnose_spectral_gwd_simplified_batch_with_constants`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn diagnose_spectral_gwd_simplified_batch_with_constants<T: PhysicsFloat>(
    t: &[T],
    u: &[T],
    v: &[T],
    p: &[T],
    p_h: &[T],
    geom: &[T],
    lat: &[T],
    gaw: &[T],
    nlev: usize,
    ncol: usize,
    levels: Option<GwdLevels>,
    ptstep: Option<f64>,
    constants: Option<&ThermodynamicConstants>,
    gwd_constants: Option<&GravityWaveConstants>,
) -> Result<SpectralGwdBatch<T>> {
    T::diagnose_spectral_gwd_simplified_batch_with_constants(
        t,
        u,
        v,
        p,
        p_h,
        geom,
        lat,
        gaw,
        nlev,
        ncol,
        levels,
        ptstep,
        constants,
        gwd_constants,
    )
}

/// Concrete `opt-level = 3` dispatch for `diagnose_surface_canopy_resistance_batch_with_constants`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn diagnose_surface_canopy_resistance_batch_with_constants<T: PhysicsFloat>(
    wsa_m1m: &[T],
    tsa_m1m: &[T],
    t_lev: &[T],
    q_lev: &[T],
    p_surf: &[T],
    tsk_m1m: &[T],
    srfd: &[T],
    raq: &[T],
    plail: &[T],
    plaih: &[T],
    frti_7: &[T],
    frti_8: &[T],
    frti_9: &[T],
    ktvl: &[u8],
    ktvh: &[u8],
    ksoty: &[u8],
    soil_depths: Option<&[f64]>,
    rvcovl: Option<&[T]>,
    rvcovh: Option<&[T]>,
    rvhstrl: Option<&[T]>,
    rvhstrh: Option<&[T]>,
    rvrsminl: Option<&[T]>,
    rvrsminh: Option<&[T]>,
    rvrsminb: Option<&[T]>,
    wetb_in: Option<&[T]>,
    wetl_in: Option<&[T]>,
    wetlu_in: Option<&[T]>,
    weth_in: Option<&[T]>,
    weths_in: Option<&[T]>,
    klevs: usize,
    ncol: usize,
    tile: usize,
    leocsa: bool,
    levgen: bool,
    leurban: bool,
    constants: Option<&ThermodynamicConstants>,
    moist_constants: Option<&MoistThermoConstants>,
    land_constants: Option<&LandSurfaceConstants>,
) -> Result<SurfaceCanopyResistanceBatch<T>> {
    T::diagnose_surface_canopy_resistance_batch_with_constants(
        wsa_m1m,
        tsa_m1m,
        t_lev,
        q_lev,
        p_surf,
        tsk_m1m,
        srfd,
        raq,
        plail,
        plaih,
        frti_7,
        frti_8,
        frti_9,
        ktvl,
        ktvh,
        ksoty,
        soil_depths,
        rvcovl,
        rvcovh,
        rvhstrl,
        rvhstrh,
        rvrsminl,
        rvrsminh,
        rvrsminb,
        wetb_in,
        wetl_in,
        wetlu_in,
        weth_in,
        weths_in,
        klevs,
        ncol,
        tile,
        leocsa,
        levgen,
        leurban,
        constants,
        moist_constants,
        land_constants,
    )
}

/// Concrete `opt-level = 3` dispatch for `diagnose_surface_evap_partition_batch_with_constants`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn diagnose_surface_evap_partition_batch_with_constants<T: PhysicsFloat>(
    wlmx: &[T],
    t_lev: &[T],
    q_lev: &[T],
    p_surf: &[T],
    tsk_m1m: &[T],
    tsa_m1m: &[T],
    qs: &[T],
    cfq: &[T],
    wetb: &[T],
    wetl: &[T],
    wetlu: &[T],
    weth: &[T],
    weths: &[T],
    tile: usize,
    dt: f64,
    constants: Option<&ThermodynamicConstants>,
    land_constants: Option<&LandSurfaceConstants>,
) -> Result<SurfaceEvapPartitionBatch<T>> {
    T::diagnose_surface_evap_partition_batch_with_constants(
        wlmx,
        t_lev,
        q_lev,
        p_surf,
        tsk_m1m,
        tsa_m1m,
        qs,
        cfq,
        wetb,
        wetl,
        wetlu,
        weth,
        weths,
        tile,
        dt,
        constants,
        land_constants,
    )
}

/// Concrete `opt-level = 3` dispatch for `diagnose_urban_canyon_albedo_batch_with_constants`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn diagnose_urban_canyon_albedo_batch_with_constants<T: PhysicsFloat>(
    mu0: &[T],
    wall_albedo: Option<&[T]>,
    road_albedo: Option<&[T]>,
    canyon_hwr: Option<&[T]>,
    land_constants: Option<&LandSurfaceConstants>,
) -> Result<Vec<T>> {
    T::diagnose_urban_canyon_albedo_batch_with_constants(
        mu0,
        wall_albedo,
        road_albedo,
        canyon_hwr,
        land_constants,
    )
}

/// Concrete `opt-level = 3` dispatch for `diagnose_surface_kinematic_fluxes_batch_with_constants`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn diagnose_surface_kinematic_fluxes_batch_with_constants<T: PhysicsFloat>(
    u: &[T],
    v: &[T],
    t: &[T],
    q: &[T],
    ps: &[T],
    cptgz_lev: &[T],
    cpts: &[T],
    qs: &[T],
    cfm: &[T],
    cfh: &[T],
    cfq: &[T],
    cair: &[T],
    csat: &[T],
    u_curr: Option<&[T]>,
    v_curr: Option<&[T]>,
    dt: f64,
    rvdifts: f64,
    constants: Option<&ThermodynamicConstants>,
    land_constants: Option<&LandSurfaceConstants>,
) -> Result<SurfaceKinematicFluxesBatch<T>> {
    T::diagnose_surface_kinematic_fluxes_batch_with_constants(
        u,
        v,
        t,
        q,
        ps,
        cptgz_lev,
        cpts,
        qs,
        cfm,
        cfh,
        cfq,
        cair,
        csat,
        u_curr,
        v_curr,
        dt,
        rvdifts,
        constants,
        land_constants,
    )
}

/// Concrete `opt-level = 3` dispatch for `diagnose_skin_conductivity_batch_with_constants`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn diagnose_skin_conductivity_batch_with_constants<T: PhysicsFloat>(
    tskm1m: &[T],
    tsrf: &[T],
    snm_top: &[T],
    snm_total: Option<&[T]>,
    rsn_top: &[T],
    ldsice: &[bool],
    ktvl: &[u8],
    ktvh: &[u8],
    wsa_top: Option<&[T]>,
    ksoty: Option<&[u8]>,
    rvlamskl: Option<&[T]>,
    rvlamsksl: Option<&[T]>,
    rvlamskh: Option<&[T]>,
    rvlamsksh: Option<&[T]>,
    rlambdadrym: Option<&[T]>,
    rwsatm: Option<&[T]>,
    rlamsat1m: Option<&[T]>,
    ntiles: usize,
    ncol: usize,
    dt: f64,
    lsicoup: bool,
    leskti5: bool,
    leskti8: bool,
    constants: Option<&ThermodynamicConstants>,
    land_constants: Option<&LandSurfaceConstants>,
) -> Result<Vec<T>> {
    T::diagnose_skin_conductivity_batch_with_constants(
        tskm1m,
        tsrf,
        snm_top,
        snm_total,
        rsn_top,
        ldsice,
        ktvl,
        ktvh,
        wsa_top,
        ksoty,
        rvlamskl,
        rvlamsksl,
        rvlamskh,
        rvlamsksh,
        rlambdadrym,
        rwsatm,
        rlamsat1m,
        ntiles,
        ncol,
        dt,
        lsicoup,
        leskti5,
        leskti8,
        constants,
        land_constants,
    )
}

/// Concrete `opt-level = 3` dispatch for `diagnose_surface_energy_balance_batch_with_constants`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn diagnose_surface_energy_balance_batch_with_constants<T: PhysicsFloat>(
    sskm1m: &[T],
    tskm1m: &[T],
    qskm1m: &[T],
    dqsdt: &[T],
    rhochu: &[T],
    rhocqu: &[T],
    alphal: &[T],
    alphas: &[T],
    ssrfl: &[T],
    frti: &[T],
    tsrf: &[T],
    lamsk: &[T],
    slrfl: &[T],
    tskrad: &[T],
    emis: &[T],
    asl: &[T],
    bsl: &[T],
    aql: &[T],
    bql: &[T],
    hlice: Option<&[T]>,
    ntiles: usize,
    ncol: usize,
    lelwdd: bool,
    lelwtl: bool,
    constants: Option<&ThermodynamicConstants>,
    land_constants: Option<&LandSurfaceConstants>,
) -> Result<SurfaceEnergyBalanceBatch<T>> {
    T::diagnose_surface_energy_balance_batch_with_constants(
        sskm1m,
        tskm1m,
        qskm1m,
        dqsdt,
        rhochu,
        rhocqu,
        alphal,
        alphas,
        ssrfl,
        frti,
        tsrf,
        lamsk,
        slrfl,
        tskrad,
        emis,
        asl,
        bsl,
        aql,
        bql,
        hlice,
        ntiles,
        ncol,
        lelwdd,
        lelwtl,
        constants,
        land_constants,
    )
}

/// Concrete `opt-level = 3` dispatch for `diagnose_surface_gust_batch_with_constants`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn diagnose_surface_gust_batch_with_constants<T: PhysicsFloat>(
    z0m: &[T],
    buom: &[T],
    ustar: &[T],
    u10m: &[T],
    v10m: &[T],
    land_constants: Option<&LandSurfaceConstants>,
) -> Result<Vec<T>> {
    T::diagnose_surface_gust_batch_with_constants(z0m, buom, ustar, u10m, v10m, land_constants)
}

/// Concrete `opt-level = 3` dispatch for `diagnose_mcica_generator_batch_with_constants`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn diagnose_mcica_generator_batch_with_constants<T: PhysicsFloat>(
    pzf: &[T],
    pavg_cf: &[T],
    pavg_qlw: &[T],
    pavg_qiw: &[T],
    pavg_qsw: &[T],
    pglat: &[T],
    pglon: &[T],
    prlc_cf: &[T],
    prlc_cw: &[T],
    psigma_qcw: &[T],
    nlev: usize,
    ncol: usize,
    nx_loc: usize,
    ldpph: bool,
    ldmaxran: bool,
    xcw_table: Option<&McicaXcwTable>,
    constants: Option<&McicaConstants>,
) -> Result<McicaBatch<T>> {
    T::diagnose_mcica_generator_batch_with_constants(
        pzf, pavg_cf, pavg_qlw, pavg_qiw, pavg_qsw, pglat, pglon, prlc_cf, prlc_cw, psigma_qcw,
        nlev, ncol, nx_loc, ldpph, ldmaxran, xcw_table, constants,
    )
}

/// Concrete `opt-level = 3` dispatch for `diagnose_mcica_clouds_batch_with_constants`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn diagnose_mcica_clouds_batch_with_constants<T: PhysicsFloat>(
    pnua: &[T],
    pliqwcin: &[T],
    picewcin: &[T],
    psnowcin: &[T],
    prlc_cf: &[T],
    prlc_cw: &[T],
    pglat: &[T],
    pglon: &[T],
    psigma_qcw: &[T],
    pt: &[T],
    pap: &[T],
    nlev: usize,
    ncol: usize,
    nx_loc: usize,
    ldpph: bool,
    ldmaxran: bool,
    xcw_table: Option<&McicaXcwTable>,
    constants: Option<&McicaConstants>,
    thermo_constants: Option<&ThermodynamicConstants>,
) -> Result<McicaBatch<T>> {
    T::diagnose_mcica_clouds_batch_with_constants(
        pnua,
        pliqwcin,
        picewcin,
        psnowcin,
        prlc_cf,
        prlc_cw,
        pglat,
        pglon,
        psigma_qcw,
        pt,
        pap,
        nlev,
        ncol,
        nx_loc,
        ldpph,
        ldmaxran,
        xcw_table,
        constants,
        thermo_constants,
    )
}

/// Concrete `opt-level = 3` dispatch for `diagnose_hydrometeor_visibility_batch_with_constants`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn diagnose_hydrometeor_visibility_batch_with_constants<T: PhysicsFloat>(
    rho: &[T],
    qr: &[T],
    qi: &[T],
    qs: &[T],
    qg: &[T],
    beta_cloud_km: Option<&[T]>,
    constants: Option<&MeteoFranceVisibilityConstants>,
) -> Result<Vec<T>> {
    T::diagnose_hydrometeor_visibility_batch_with_constants(
        rho,
        qr,
        qi,
        qs,
        qg,
        beta_cloud_km,
        constants,
    )
}

/// Concrete `opt-level = 3` dispatch for `diagnose_dprecips_xfu_batch_with_constants`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn diagnose_dprecips_xfu_batch_with_constants<T: PhysicsFloat>(
    dprecips: &[T],
    ndtprec: usize,
    ncol: usize,
    stat: PrecipXfuStat,
    reset: bool,
    constants: Option<&MeteoFrancePrecipConstants>,
) -> Result<Vec<T>> {
    T::diagnose_dprecips_xfu_batch_with_constants(dprecips, ndtprec, ncol, stat, reset, constants)
}

/// Concrete `opt-level = 3` dispatch for `satur_batch_with_moist_constants`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn satur_batch_with_moist_constants<T: PhysicsFloat>(
    p: &[T],
    t: &[T],
    flag: SaturFlag,
    ldphylin: bool,
    constants: Option<&ThermodynamicConstants>,
    moist_constants: Option<&MoistThermoConstants>,
) -> Result<Vec<T>> {
    T::satur_batch_with_moist_constants(p, t, flag, ldphylin, constants, moist_constants)
}

/// Concrete `opt-level = 3` dispatch for `cuadjtq_batch_with_moist_constants`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn cuadjtq_batch_with_moist_constants<T: PhysicsFloat>(
    p: &[T],
    t: &[T],
    q: &[T],
    mode: CuadjtqMode,
    ldphylin: bool,
    constants: Option<&ThermodynamicConstants>,
    moist_constants: Option<&MoistThermoConstants>,
) -> Result<(Vec<T>, Vec<T>)> {
    T::cuadjtq_batch_with_moist_constants(p, t, q, mode, ldphylin, constants, moist_constants)
}

/// Concrete `opt-level = 3` dispatch for `wet_bulb_temperature_batch_with_moist_constants`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn wet_bulb_temperature_batch_with_moist_constants<T: PhysicsFloat>(
    p: &[T],
    t: &[T],
    q: &[T],
    constants: Option<&ThermodynamicConstants>,
    moist_constants: Option<&MoistThermoConstants>,
) -> Result<Vec<T>> {
    T::wet_bulb_temperature_batch_with_moist_constants(p, t, q, constants, moist_constants)
}

/// Concrete `opt-level = 3` dispatch for `lcl_batch_with_moist_constants`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn lcl_batch_with_moist_constants<T: PhysicsFloat>(
    p: &[T],
    t: &[T],
    q: &[T],
    constants: Option<&ThermodynamicConstants>,
    moist_constants: Option<&MoistThermoConstants>,
) -> Result<(Vec<T>, Vec<T>)> {
    T::lcl_batch_with_moist_constants(p, t, q, constants, moist_constants)
}

/// Concrete `opt-level = 3` dispatch for `qsupersatclip_batch_with_moist_constants`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn qsupersatclip_batch_with_moist_constants<T: PhysicsFloat>(
    p: &[T],
    t: &[T],
    q: &[T],
    flag: SaturFlag,
    constants: Option<&ThermodynamicConstants>,
    moist_constants: Option<&MoistThermoConstants>,
) -> Result<Vec<T>> {
    T::qsupersatclip_batch_with_moist_constants(p, t, q, flag, constants, moist_constants)
}

/// Concrete `opt-level = 3` dispatch for `diagnose_pbl_height_batch_with_constants`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn diagnose_pbl_height_batch_with_constants<T: PhysicsFloat>(
    u: &[T],
    v: &[T],
    t: &[T],
    q: &[T],
    geom: &[T],
    nlev: usize,
    ncol: usize,
    khfl: Option<&[T]>,
    kqfl: Option<&[T]>,
    constants: Option<&ThermodynamicConstants>,
    pbl_constants: Option<&PblConstants>,
) -> Result<PblHeightBatch<T>> {
    T::diagnose_pbl_height_batch_with_constants(
        u,
        v,
        t,
        q,
        geom,
        nlev,
        ncol,
        khfl,
        kqfl,
        constants,
        pbl_constants,
    )
}

/// Concrete `opt-level = 3` dispatch for `diagnose_eis_batch_with_constants`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn diagnose_eis_batch_with_constants<T: PhysicsFloat>(
    t_sfc: &[T],
    q_sfc: &[T],
    p_sfc: &[T],
    t_upper: &[T],
    p_upper: &[T],
    geom_upper: &[T],
    p_mid: &[T],
    lcl: Option<&[T]>,
    constants: Option<&ThermodynamicConstants>,
    moist_constants: Option<&MoistThermoConstants>,
    pbl_constants: Option<&PblConstants>,
) -> Result<EisBatch<T>> {
    T::diagnose_eis_batch_with_constants(
        t_sfc,
        q_sfc,
        p_sfc,
        t_upper,
        p_upper,
        geom_upper,
        p_mid,
        lcl,
        constants,
        moist_constants,
        pbl_constants,
    )
}

/// Concrete `opt-level = 3` dispatch for `diagnose_inversion_strength_batch_with_constants`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn diagnose_inversion_strength_batch_with_constants<T: PhysicsFloat>(
    t: &[T],
    q: &[T],
    p: &[T],
    geom: &[T],
    nlev: usize,
    ncol: usize,
    k_upper: Option<usize>,
    k_mid: Option<usize>,
    lcl: Option<&[T]>,
    constants: Option<&ThermodynamicConstants>,
    moist_constants: Option<&MoistThermoConstants>,
    pbl_constants: Option<&PblConstants>,
) -> Result<InversionStrengthBatch<T>> {
    T::diagnose_inversion_strength_batch_with_constants(
        t,
        q,
        p,
        geom,
        nlev,
        ncol,
        k_upper,
        k_mid,
        lcl,
        constants,
        moist_constants,
        pbl_constants,
    )
}

/// Concrete `opt-level = 3` dispatch for `diagnose_convective_velocity_scale_batch_with_constants`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn diagnose_convective_velocity_scale_batch_with_constants<T: PhysicsFloat>(
    khfl: &[T],
    kqfl: &[T],
    t_bot: &[T],
    q_bot: &[T],
    blh: &[T],
    constants: Option<&ThermodynamicConstants>,
    pbl_constants: Option<&PblConstants>,
) -> Result<ConvectiveVelocityScaleBatch<T>> {
    T::diagnose_convective_velocity_scale_batch_with_constants(
        khfl,
        kqfl,
        t_bot,
        q_bot,
        blh,
        constants,
        pbl_constants,
    )
}

/// Concrete `opt-level = 3` dispatch for `diagnose_layer_richardson_batch_with_constants`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn diagnose_layer_richardson_batch_with_constants<T: PhysicsFloat>(
    u: &[T],
    v: &[T],
    t: &[T],
    q: &[T],
    geom: &[T],
    nlev: usize,
    ncol: usize,
    constants: Option<&ThermodynamicConstants>,
    pbl_constants: Option<&PblConstants>,
) -> Result<Vec<T>> {
    T::diagnose_layer_richardson_batch_with_constants(
        u,
        v,
        t,
        q,
        geom,
        nlev,
        ncol,
        constants,
        pbl_constants,
    )
}

/// Concrete `opt-level = 3` dispatch for `diagnose_turbulence_edr_batch_with_constants`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn diagnose_turbulence_edr_batch_with_constants<T: PhysicsFloat>(
    u: &[T],
    v: &[T],
    tend_udif: &[T],
    tend_vdif: &[T],
    tenogw_u: &[T],
    tenogw_v: &[T],
    disscu: &[T],
    nlev: usize,
    ncol: usize,
    k_top: usize,
    gwd: Option<&ConvectiveGwdInput<'_, T>>,
    constants: Option<&ThermodynamicConstants>,
    pbl_constants: Option<&PblConstants>,
) -> Result<TurbulenceEdrBatch<T>> {
    T::diagnose_turbulence_edr_batch_with_constants(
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
        gwd,
        constants,
        pbl_constants,
    )
}

/// Concrete `opt-level = 3` dispatch for `diagnose_cat_ellrod_batch_with_constants`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn diagnose_cat_ellrod_batch_with_constants<T: PhysicsFloat>(
    u: &[T],
    v: &[T],
    t: &[T],
    p: &[T],
    geom: &[T],
    dudx: &[T],
    dvdx: &[T],
    vor: &[T],
    div: &[T],
    nlev: usize,
    ncol: usize,
    k_top: usize,
    ri: Option<&[T]>,
    dtdx: Option<&[T]>,
    dtdy: Option<&[T]>,
    orog: Option<&[T]>,
    orog_std: Option<&[T]>,
    uv_low: Option<&[T]>,
    constants: Option<&ThermodynamicConstants>,
    pbl_constants: Option<&PblConstants>,
) -> Result<CatEllrodBatch<T>> {
    T::diagnose_cat_ellrod_batch_with_constants(
        u,
        v,
        t,
        p,
        geom,
        dudx,
        dvdx,
        vor,
        div,
        nlev,
        ncol,
        k_top,
        ri,
        dtdx,
        dtdy,
        orog,
        orog_std,
        uv_low,
        constants,
        pbl_constants,
    )
}

/// Concrete `opt-level = 3` dispatch for `diagnose_refractivity_ducting_batch_with_constants`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn diagnose_refractivity_ducting_batch_with_constants<T: PhysicsFloat>(
    t: &[T],
    q: &[T],
    p: &[T],
    geom: &[T],
    nlev: usize,
    ncol: usize,
    return_refractivity: bool,
    constants: Option<&ThermodynamicConstants>,
    pbl_constants: Option<&PblConstants>,
) -> Result<DuctingBatch<T>> {
    T::diagnose_refractivity_ducting_batch_with_constants(
        t,
        q,
        p,
        geom,
        nlev,
        ncol,
        return_refractivity,
        constants,
        pbl_constants,
    )
}

/// Concrete `opt-level = 3` dispatch for `diagnose_tofd_batch_with_constants`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn diagnose_tofd_batch_with_constants<T: PhysicsFloat>(
    u: &[T],
    v: &[T],
    geom: &[T],
    sigflt: &[T],
    nlev: usize,
    ncol: usize,
    constants: Option<&ThermodynamicConstants>,
    pbl_constants: Option<&PblConstants>,
) -> Result<Vec<T>> {
    T::diagnose_tofd_batch_with_constants(u, v, geom, sigflt, nlev, ncol, constants, pbl_constants)
}

/// Concrete `opt-level = 3` dispatch for `diagnose_cos_sza_batch_with_constants`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn diagnose_cos_sza_batch_with_constants<T: PhysicsFloat>(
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
    T::diagnose_cos_sza_batch_with_constants(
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
        solar_constants,
    )
}

/// Concrete `opt-level = 3` dispatch for `diagnose_liquid_effective_radius_batch_with_constants`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn diagnose_liquid_effective_radius_batch_with_constants<T: PhysicsFloat>(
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
    T::diagnose_liquid_effective_radius_batch_with_constants(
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
        use_ccn_land_field,
        use_ccn_sea_field,
        liq_constants,
        constants,
    )
}

/// Concrete `opt-level = 3` dispatch for `diagnose_ice_effective_radius_batch_with_constants`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn diagnose_ice_effective_radius_batch_with_constants<T: PhysicsFloat>(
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
    T::diagnose_ice_effective_radius_batch_with_constants(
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
        lat_varying_min_ice,
        pertpar,
        ice_constants,
        constants,
    )
}

/// Concrete `opt-level = 3` dispatch for `diagnose_cdnc_activation_batch_with_constants`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn diagnose_cdnc_activation_batch_with_constants<T: PhysicsFloat>(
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
    T::diagnose_cdnc_activation_batch_with_constants(
        aero_ss,
        aero_om,
        aero_bc,
        aero_su,
        aero_du,
        pt,
        pap,
        pl,
        pi,
        pa,
        nlev,
        ncol,
        warm_phase,
        ice_phase,
        cdnc_constants,
        constants,
    )
}

/// Concrete `opt-level = 3` dispatch for `diagnose_cdnc_activation_climatology_batch_with_constants`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn diagnose_cdnc_activation_climatology_batch_with_constants<T: PhysicsFloat>(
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
    T::diagnose_cdnc_activation_climatology_batch_with_constants(
        qaer_su,
        qaer_ss,
        qaer_dd,
        qaer_bc,
        paph,
        pap,
        pt,
        pq,
        pqsat,
        pl,
        pi,
        pa,
        nlev,
        ncol,
        warm_phase,
        ice_phase,
        cdnc_constants,
        constants,
    )
}

/// Concrete `opt-level = 3` dispatch for `diagnose_cloud_supersatcheck_batch_with_constants`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn diagnose_cloud_supersatcheck_batch_with_constants<T: PhysicsFloat>(
    t: &[T],
    q: &[T],
    a: &[T],
    p: &[T],
    ps: &[T],
    dt: f64,
    partition: SupersatPhasePartition,
    constants: Option<&ThermodynamicConstants>,
    moist_constants: Option<&MoistThermoConstants>,
    cloud_constants: Option<&CloudSatAdjConstants>,
) -> Result<SupersatCheckBatch<T>> {
    T::diagnose_cloud_supersatcheck_batch_with_constants(
        t,
        q,
        a,
        p,
        ps,
        dt,
        partition,
        constants,
        moist_constants,
        cloud_constants,
    )
}

/// Concrete `opt-level = 3` dispatch for `diagnose_supsat_batch_with_constants`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn diagnose_supsat_batch_with_constants<T: PhysicsFloat>(
    t: &[T],
    q: &[T],
    a: &[T],
    p: &[T],
    p_h: &[T],
    pcen_t: Option<&[T]>,
    pcen_q: Option<&[T]>,
    pcen_a: Option<&[T]>,
    pten_t: Option<&[T]>,
    pten_q: Option<&[T]>,
    pten_a: Option<&[T]>,
    pten_ql: Option<&[T]>,
    pten_qi: Option<&[T]>,
    nlev: usize,
    ncol: usize,
    dt: f64,
    top_level: usize,
    partition: SupersatPhasePartition,
    constants: Option<&ThermodynamicConstants>,
    moist_constants: Option<&MoistThermoConstants>,
    cloud_constants: Option<&CloudSatAdjConstants>,
) -> Result<SupsatTendencyBatch<T>> {
    T::diagnose_supsat_batch_with_constants(
        t,
        q,
        a,
        p,
        p_h,
        pcen_t,
        pcen_q,
        pcen_a,
        pten_t,
        pten_q,
        pten_a,
        pten_ql,
        pten_qi,
        nlev,
        ncol,
        dt,
        top_level,
        partition,
        constants,
        moist_constants,
        cloud_constants,
    )
}

/// Concrete `opt-level = 3` dispatch for `diagnose_cloud_satadj_batch_with_constants`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn diagnose_cloud_satadj_batch_with_constants<T: PhysicsFloat>(
    p: &[T],
    p_h: &[T],
    t: &[T],
    q: &[T],
    a: &[T],
    ql: &[T],
    qi: &[T],
    cml_t: Option<&[T]>,
    cml_q: Option<&[T]>,
    cml_a: Option<&[T]>,
    cml_l: Option<&[T]>,
    cml_i: Option<&[T]>,
    hrsw: Option<&[T]>,
    hrlw: Option<&[T]>,
    vdf_t: Option<&[T]>,
    vdf_q: Option<&[T]>,
    ludeli_q: Option<&[T]>,
    ludeli_t: Option<&[T]>,
    vervel: Option<&[T]>,
    nlev: usize,
    ncol: usize,
    dt: f64,
    top_level: usize,
    constants: Option<&ThermodynamicConstants>,
    moist_constants: Option<&MoistThermoConstants>,
    cloud_constants: Option<&CloudSatAdjConstants>,
) -> Result<CloudSatAdjBatch<T>> {
    T::diagnose_cloud_satadj_batch_with_constants(
        p,
        p_h,
        t,
        q,
        a,
        ql,
        qi,
        cml_t,
        cml_q,
        cml_a,
        cml_l,
        cml_i,
        hrsw,
        hrlw,
        vdf_t,
        vdf_q,
        ludeli_q,
        ludeli_t,
        vervel,
        nlev,
        ncol,
        dt,
        top_level,
        constants,
        moist_constants,
        cloud_constants,
    )
}

/// Concrete `opt-level = 3` dispatch for `diagnose_height_wind_batch_with_constants`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn diagnose_height_wind_batch_with_constants<T: PhysicsFloat>(
    u: &[T],
    v: &[T],
    geopotential: &[T],
    height: HeightTarget<'_, T>,
    nlev: usize,
    ncol: usize,
    constants: Option<&ThermodynamicConstants>,
    blending_constants: Option<&SurfaceBlendingConstants>,
) -> Result<HeightWindBatch<T>> {
    T::diagnose_height_wind_batch_with_constants(
        u,
        v,
        geopotential,
        height,
        nlev,
        ncol,
        constants,
        blending_constants,
    )
}

/// Concrete `opt-level = 3` dispatch for `diagnose_blending_wind_batch_with_constants`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn diagnose_blending_wind_batch_with_constants<T: PhysicsFloat>(
    u: &[T],
    v: &[T],
    geopotential: &[T],
    blending_height: HeightTarget<'_, T>,
    u_curr: Option<&[T]>,
    v_curr: Option<&[T]>,
    nlev: usize,
    ncol: usize,
    constants: Option<&ThermodynamicConstants>,
    blending_constants: Option<&SurfaceBlendingConstants>,
) -> Result<Vec<T>> {
    T::diagnose_blending_wind_batch_with_constants(
        u,
        v,
        geopotential,
        blending_height,
        u_curr,
        v_curr,
        nlev,
        ncol,
        constants,
        blending_constants,
    )
}

/// Concrete `opt-level = 3` dispatch for `sea_roughness_batch_with_surface_constants`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn sea_roughness_batch_with_surface_constants<T: PhysicsFloat>(
    u_star: &[T],
    charnock: Option<f64>,
    sea_state_heat: bool,
    charnock_hq: Option<f64>,
    constants: Option<&ThermodynamicConstants>,
    surface_constants: Option<&SurfaceLayerConstants>,
) -> Result<(Vec<T>, Vec<T>, Vec<T>)> {
    T::sea_roughness_batch_with_surface_constants(
        u_star,
        charnock,
        sea_state_heat,
        charnock_hq,
        constants,
        surface_constants,
    )
}

/// Concrete `opt-level = 3` dispatch for `monin_obukhov_from_fluxes_batch_with_surface_constants`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn monin_obukhov_from_fluxes_batch_with_surface_constants<T: PhysicsFloat>(
    sshf: &[T],
    slhf: &[T],
    ewss: &[T],
    nsss: &[T],
    t_ref: &[T],
    q_ref: &[T],
    ps: &[T],
    z_m: &[T],
    cfg: &MoninObukhovFluxConfig,
    constants: Option<&ThermodynamicConstants>,
    surface_constants: Option<&SurfaceLayerConstants>,
) -> Result<MoninObukhovFluxBatch<T>> {
    T::monin_obukhov_from_fluxes_batch_with_surface_constants(
        sshf,
        slhf,
        ewss,
        nsss,
        t_ref,
        q_ref,
        ps,
        z_m,
        cfg,
        constants,
        surface_constants,
    )
}

/// Concrete `opt-level = 3` dispatch for `monin_obukhov_from_profile_batch_with_surface_constants`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn monin_obukhov_from_profile_batch_with_surface_constants<T: PhysicsFloat>(
    u: &[T],
    v: &[T],
    t: &[T],
    q: &[T],
    ps: &[T],
    geomlev: &[T],
    cptgzlev: &[T],
    cpts: &[T],
    qsam: &[T],
    z0m: &[T],
    z0h: &[T],
    z0q: &[T],
    buom: &[T],
    ucurr: Option<&[T]>,
    vcurr: Option<&[T]>,
    init_zdl: Option<&[T]>,
    cfg: &MoninObukhovProfileConfig,
    constants: Option<&ThermodynamicConstants>,
    surface_constants: Option<&SurfaceLayerConstants>,
) -> Result<MoninObukhovProfileBatch<T>> {
    T::monin_obukhov_from_profile_batch_with_surface_constants(
        u,
        v,
        t,
        q,
        ps,
        geomlev,
        cptgzlev,
        cpts,
        qsam,
        z0m,
        z0h,
        z0q,
        buom,
        ucurr,
        vcurr,
        init_zdl,
        cfg,
        constants,
        surface_constants,
    )
}

/// Concrete `opt-level = 3` dispatch for `diagnose_screen_level_batch_with_surface_constants`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn diagnose_screen_level_batch_with_surface_constants<T: PhysicsFloat>(
    u: &[T],
    v: &[T],
    q: &[T],
    geomlev: &[T],
    cpts: &[T],
    cptgzlev: &[T],
    ps: &[T],
    z0m: &[T],
    zdl_wind: &[T],
    z0ms: &[T],
    z0h: &[T],
    z0q: &[T],
    zdl: &[T],
    qsa: &[T],
    pblend: Option<&[T]>,
    fblend: Option<&[T]>,
    ucurr: Option<&[T]>,
    vcurr: Option<&[T]>,
    lwind: bool,
    constants: Option<&ThermodynamicConstants>,
    surface_constants: Option<&SurfaceLayerConstants>,
    moist_constants: Option<&MoistThermoConstants>,
) -> Result<ScreenLevelBatch<T>> {
    T::diagnose_screen_level_batch_with_surface_constants(
        u,
        v,
        q,
        geomlev,
        cpts,
        cptgzlev,
        ps,
        z0m,
        zdl_wind,
        z0ms,
        z0h,
        z0q,
        zdl,
        qsa,
        pblend,
        fblend,
        ucurr,
        vcurr,
        lwind,
        constants,
        surface_constants,
        moist_constants,
    )
}

/// Concrete `opt-level = 3` dispatch for `diagnose_ocean_skin_batch_with_surface_constants`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn diagnose_ocean_skin_batch_with_surface_constants<T: PhysicsFloat>(
    ssr: &[T],
    slr: &[T],
    sshf: &[T],
    slhf: &[T],
    ewss: &[T],
    nsss: &[T],
    u: &[T],
    v: &[T],
    t_skin_prev: &[T],
    sst: &[T],
    u_stokes: Option<&[T]>,
    v_stokes: Option<&[T]>,
    cfg: &OceanSkinConfig,
    constants: Option<&ThermodynamicConstants>,
    surface_constants: Option<&SurfaceLayerConstants>,
) -> Result<OceanSkinBatch<T>> {
    T::diagnose_ocean_skin_batch_with_surface_constants(
        ssr,
        slr,
        sshf,
        slhf,
        ewss,
        nsss,
        u,
        v,
        t_skin_prev,
        sst,
        u_stokes,
        v_stokes,
        cfg,
        constants,
        surface_constants,
    )
}

/// Concrete `opt-level = 3` dispatch for `diagnose_upper_level_edr_batch`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn diagnose_upper_level_edr_batch<T: PhysicsFloat>(
    u: &[T],
    v: &[T],
    tend_udif: &[T],
    tend_vdif: &[T],
    tenogw_u: &[T],
    tenogw_v: &[T],
    disscu: &[T],
    nlev: usize,
    ncol: usize,
    k_top: usize,
    compute_ellrod: bool,
    severe_turb_opt: bool,
    grad: Option<&UpperGradKinematicsInput<'_, T>>,
    ri: Option<&[T]>,
    f3d: Option<&UpperF3dInput<'_, T>>,
    gwd: Option<&UpperConvectiveGwdInput<'_, T>>,
    thermo_constants: Option<&ThermodynamicConstants>,
    edr_constants: Option<&UpperLevelEdrConstants>,
) -> Result<UpperLevelEdrBatch<T>> {
    T::diagnose_upper_level_edr_batch(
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

/// Concrete `opt-level = 3` dispatch for `diagnose_multilayer_edr_batch`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn diagnose_multilayer_edr_batch<T: PhysicsFloat>(
    pressure: PressureLevels<'_, T>,
    indices: &MultiLayerCatIndices<'_, T>,
    nlev: usize,
    ncol: usize,
    constants: Option<&MultiLayerEdrConstants>,
) -> Result<MultiLayerEdrBatch<T>> {
    T::diagnose_multilayer_edr_batch(pressure, indices, nlev, ncol, constants)
}

/// Concrete `opt-level = 3` dispatch for `diagnose_visibility_with_concrete_aerosol_model_batch_with_constants` (`ZeroAerosolExtinction`).
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn diagnose_visibility_zero_aerosol_batch_with_constants<T: PhysicsFloat>(
    p: &[T],
    t: &[T],
    ql: &[T],
    qi: &[T],
    qr: &[T],
    qs: &[T],
    rh: &[T],
    aer_mass_conc: &[T],
    algorithm: VisibilityAlgorithm,
    aerosol_model: &ZeroAerosolExtinction,
    constants: Option<&ThermodynamicConstants>,
    cloud_fog_constants: Option<&CloudFogConstants>,
) -> Result<VisibilityBatch<T>> {
    T::diagnose_visibility_zero_aerosol_batch_with_constants(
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

/// Concrete `opt-level = 3` dispatch for `diagnose_visibility_with_concrete_aerosol_model_batch_with_constants` (`CamsHygroscopicExtinction`).
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn diagnose_visibility_cams_aerosol_batch_with_constants<T: PhysicsFloat>(
    p: &[T],
    t: &[T],
    ql: &[T],
    qi: &[T],
    qr: &[T],
    qs: &[T],
    rh: &[T],
    aer_mass_conc: &[T],
    algorithm: VisibilityAlgorithm,
    aerosol_model: &CamsHygroscopicExtinction,
    constants: Option<&ThermodynamicConstants>,
    cloud_fog_constants: Option<&CloudFogConstants>,
) -> Result<VisibilityBatch<T>> {
    T::diagnose_visibility_cams_aerosol_batch_with_constants(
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
