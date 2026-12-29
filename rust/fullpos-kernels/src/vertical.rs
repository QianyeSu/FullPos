//! Concrete `opt-level = 3` dispatch entry points for `fullpos-vertical` kernels.

use fullpos_core::{FullposFloat, Result, ThermodynamicConstants};
#[allow(unused_imports)]
use fullpos_vertical::*;

/// Sealed float trait dispatching `fullpos-vertical` kernels to concrete `#[inline(never)]`
/// `f32`/`f64` instantiations compiled at `opt-level = 3`.
pub trait VerticalFloat: FullposFloat + ZeroAllocFloat + Sized {
    #[allow(clippy::too_many_arguments)]
    fn apache_pressure_interpolate_with_constants(
        ncol: usize,
        nlev: usize,
        nout: usize,
        t: &[Self],
        u: &[Self],
        v: &[Self],
        q: &[Self],
        ak: &[f64],
        bk: &[f64],
        ps: &[f64],
        targets: &[f64],
        target_ps: Option<&[f64]>,
        enable_lescale: bool,
        constants: &ThermodynamicConstants,
    ) -> Result<ApacheResult<Self>>;
    #[allow(clippy::too_many_arguments)]
    fn apache_remap_927_strided_with_constants(
        n_outer: usize,
        nlev: usize,
        n_inner: usize,
        nout: usize,
        t: &[Self],
        u: Option<&[Self]>,
        v: Option<&[Self]>,
        q: Option<&[Self]>,
        tracers: &[&[Self]],
        ak: &[f64],
        bk: &[f64],
        ps: &[f64],
        target: ApacheTarget<'_>,
        target_ps: Option<&[f64]>,
        source_orography: Option<&[f64]>,
        target_orography: Option<&[f64]>,
        pts1: Option<&[f64]>,
        pts2: Option<&[f64]>,
        config: ApacheConfig,
        constants: &ThermodynamicConstants,
    ) -> Result<Apache927Result<Self>>;
    #[allow(clippy::too_many_arguments)]
    fn apply_qm_limiter(
        pxf: &[Self],
        zmin: &[Self],
        zmax: &[Self],
        vetah: Option<&[f64]>,
        nlev: usize,
        ncol: usize,
        conserve_vertical: bool,
    ) -> Result<Vec<Self>>;
    #[allow(clippy::too_many_arguments)]
    fn cap_saturation_humidity_hybrid_with_constants(
        temperature: &[Self],
        specific_humidity: &[Self],
        ncol: usize,
        nlev: usize,
        ak: &[f64],
        bk: &[f64],
        ps: &[f64],
        constants: &ThermodynamicConstants,
    ) -> Result<Vec<Self>>;
    #[allow(clippy::too_many_arguments)]
    fn cap_saturation_humidity_with_constants(
        temperature: &[Self],
        specific_humidity: &[Self],
        pressure: &[f64],
        ncol: usize,
        nlev: usize,
        pressure_is_1d: bool,
        constants: &ThermodynamicConstants,
    ) -> Result<Vec<Self>>;
    #[allow(clippy::too_many_arguments)]
    fn column_pressure_pp2dint(
        values: &[Self],
        ncol: usize,
        nlev: usize,
        nout: usize,
        ak: &[f64],
        bk: &[f64],
        ps: &[f64],
        targets: &[f64],
        log_pressure: bool,
    ) -> Result<Vec<Self>>;
    #[allow(clippy::too_many_arguments)]
    fn column_pressure_ppgeop_with_config(
        temperature: &[Self],
        specific_humidity: Option<&[Self]>,
        ncol: usize,
        nlev: usize,
        nout: usize,
        ak: &[f64],
        bk: &[f64],
        ps: &[f64],
        orography_geopotential: &[f64],
        targets: &[f64],
        return_height: bool,
        constants: Option<&ThermodynamicConstants>,
        extrap: &PpExtrapConfig,
    ) -> Result<Vec<Self>>;
    #[allow(clippy::too_many_arguments)]
    fn column_pressure_ppq(
        values: &[Self],
        ncol: usize,
        nlev: usize,
        nout: usize,
        ak: &[f64],
        bk: &[f64],
        ps: &[f64],
        targets: &[f64],
    ) -> Result<Vec<Self>>;
    #[allow(clippy::too_many_arguments)]
    fn column_pressure_ppt_with_config(
        values: &[Self],
        ncol: usize,
        nlev: usize,
        nout: usize,
        ak: &[f64],
        bk: &[f64],
        ps: &[f64],
        targets: &[f64],
        constants: Option<&ThermodynamicConstants>,
        extrap: &PpExtrapConfig,
    ) -> Result<Vec<Self>>;
    #[allow(clippy::too_many_arguments)]
    fn column_pressure_ppuv(
        u: &[Self],
        v: &[Self],
        ncol: usize,
        nlev: usize,
        nout: usize,
        ak: &[f64],
        bk: &[f64],
        ps: &[f64],
        targets: &[f64],
    ) -> Result<(Vec<Self>, Vec<Self>)>;
    #[allow(clippy::too_many_arguments)]
    fn column_pressure_ppvvel(
        vvel: &[Self],
        ncol: usize,
        nlev: usize,
        nout: usize,
        ak: &[f64],
        bk: &[f64],
        ps: &[f64],
        targets: &[f64],
        omega_over_p: bool,
    ) -> Result<Vec<Self>>;
    #[allow(clippy::too_many_arguments)]
    fn conservative_remap_hybrid_to_hybrid_strided(
        values: &[Self],
        n_outer: usize,
        nlev: usize,
        n_inner: usize,
        ak_src: &[f64],
        bk_src: &[f64],
        ps_src: &[f64],
        ak_tgt: &[f64],
        bk_tgt: &[f64],
        ps_tgt: Option<&[f64]>,
        config: ConservativeRemapConfig,
    ) -> Result<Vec<Self>>;
    #[allow(clippy::too_many_arguments)]
    fn convert_vertical_velocity_hybrid_with_constants(
        vvel: &[Self],
        temperature: &[Self],
        specific_humidity: Option<&[Self]>,
        ncol: usize,
        nlev: usize,
        ak: &[f64],
        bk: &[f64],
        ps: &[f64],
        to_geometric_w: bool,
        constants: &ThermodynamicConstants,
    ) -> Result<Vec<Self>>;
    #[allow(clippy::too_many_arguments)]
    fn convert_vertical_velocity_with_constants(
        vvel: &[Self],
        temperature: &[Self],
        specific_humidity: Option<&[Self]>,
        pressure: &[f64],
        ncol: usize,
        nlev: usize,
        pressure_is_1d: bool,
        to_geometric_w: bool,
        constants: &ThermodynamicConstants,
    ) -> Result<Vec<Self>>;
    #[allow(clippy::too_many_arguments)]
    fn ctvtot_with_constants(
        temperature: &[Self],
        specific_humidity: &[Self],
        to_virtual: bool,
        constants: &ThermodynamicConstants,
    ) -> Result<Vec<Self>>;
    #[allow(clippy::too_many_arguments)]
    fn diagnose_cloud_base_hybrid_with_constants(
        cloud_cover: StridedLayout<'_, Self>,
        ak: &[f64],
        bk: &[f64],
        surface_pressure: SurfaceLayout<'_, Self>,
        temperature: Option<StridedLayout<'_, Self>>,
        specific_humidity: Option<StridedLayout<'_, Self>>,
        z_sfc: Option<SurfaceLayout<'_, Self>>,
        n_outer: usize,
        nlev: usize,
        n_inner: usize,
        base_threshold: f64,
        ceiling_threshold: f64,
        lcl_fallback: bool,
        interpolate: bool,
        constants: &ThermodynamicConstants,
    ) -> Result<CloudBaseResult<Self>>;
    #[allow(clippy::too_many_arguments)]
    fn diagnose_cloud_base_pressure_with_constants(
        cloud_cover: StridedLayout<'_, Self>,
        pressure: Option<StridedLayout<'_, Self>>,
        height: Option<StridedLayout<'_, Self>>,
        temperature: Option<StridedLayout<'_, Self>>,
        specific_humidity: Option<StridedLayout<'_, Self>>,
        z_sfc: Option<SurfaceLayout<'_, Self>>,
        n_outer: usize,
        nlev: usize,
        n_inner: usize,
        base_threshold: f64,
        ceiling_threshold: f64,
        lcl_fallback: bool,
        interpolate: bool,
        constants: &ThermodynamicConstants,
    ) -> Result<CloudBaseResult<Self>>;
    #[allow(clippy::too_many_arguments)]
    fn diagnose_freezing_level_hybrid_with_constants(
        temperature: StridedLayout<'_, Self>,
        specific_humidity: Option<StridedLayout<'_, Self>>,
        ak: &[f64],
        bk: &[f64],
        surface_pressure: SurfaceLayout<'_, Self>,
        z_sfc: Option<SurfaceLayout<'_, Self>>,
        n_outer: usize,
        nlev: usize,
        n_inner: usize,
        target_temp: f64,
        crossing_mode: FreezingCrossingMode,
        subfreezing_mode: SubfreezingMode,
        constants: &ThermodynamicConstants,
    ) -> Result<FreezingLevelResult<Self>>;
    #[allow(clippy::too_many_arguments)]
    fn diagnose_freezing_level_pressure_with_constants(
        temperature: StridedLayout<'_, Self>,
        pressure: StridedLayout<'_, Self>,
        geopotential_height: Option<StridedLayout<'_, Self>>,
        specific_humidity: Option<StridedLayout<'_, Self>>,
        z_sfc: Option<SurfaceLayout<'_, Self>>,
        n_outer: usize,
        nlev: usize,
        n_inner: usize,
        target_temp: f64,
        crossing_mode: FreezingCrossingMode,
        subfreezing_mode: SubfreezingMode,
        constants: &ThermodynamicConstants,
    ) -> Result<FreezingLevelResult<Self>>;
    #[allow(clippy::too_many_arguments)]
    fn diagnose_geopotential_gradient_batch(
        ak: &[f64],
        bk: &[f64],
        ps: &[f64],
        prel: &[Self],
        prem: &[Self],
        t: &[Self],
        tl: &[Self],
        tm: &[Self],
        orogl: &[Self],
        orogm: &[Self],
        q: Option<&[Self]>,
        ql: Option<&[Self]>,
        qm: Option<&[Self]>,
        constants: &ThermodynamicConstants,
        hd_constants: &HybridDynamicsConstants,
    ) -> Result<GeopotentialGradientResult<Self>>;
    #[allow(clippy::too_many_arguments)]
    fn diagnose_msl_with_config(
        ps: &[Self],
        orography_geopotential: &[Self],
        t_star: &[Self],
        t0: Option<&[Self]>,
        bottom_level_pressure: Option<&[f64]>,
        qnh: bool,
        constants: Option<&ThermodynamicConstants>,
        extrap: &PpExtrapConfig,
    ) -> Result<Vec<Self>>;
    #[allow(clippy::too_many_arguments)]
    fn diagnose_potential_vorticity_with_constants(
        ncol: usize,
        nlev: usize,
        u: &[Self],
        v: &[Self],
        temperature: &[Self],
        vorticity: &[Self],
        tm: &[Self],
        tl: &[Self],
        spm: &[Self],
        spl: &[Self],
        kappa: &[Self],
        ak: &[f64],
        bk: &[f64],
        ps: &[f64],
        coriolis: &[f64],
        constants: &ThermodynamicConstants,
    ) -> Result<PotentialVorticityDiagnostics<Self>>;
    #[allow(clippy::too_many_arguments)]
    fn diagnose_precipitation_type_hybrid_with_thresholds(
        temperature: StridedLayout<'_, Self>,
        specific_humidity: Option<StridedLayout<'_, Self>>,
        ak: &[f64],
        bk: &[f64],
        surface_pressure: SurfaceLayout<'_, Self>,
        t_sfc: Option<SurfaceLayout<'_, Self>>,
        precip: Option<SurfaceLayout<'_, Self>>,
        n_outer: usize,
        nlev: usize,
        n_inner: usize,
        use_wet_bulb: bool,
        precip_threshold: f64,
        constants: Option<&ThermodynamicConstants>,
        thresholds: &PtypeThresholds,
    ) -> Result<Vec<i32>>;
    #[allow(clippy::too_many_arguments)]
    fn diagnose_precipitation_type_pressure_with_thresholds(
        temperature: StridedLayout<'_, Self>,
        pressure: StridedLayout<'_, Self>,
        specific_humidity: Option<StridedLayout<'_, Self>>,
        t_sfc: Option<SurfaceLayout<'_, Self>>,
        precip: Option<SurfaceLayout<'_, Self>>,
        n_outer: usize,
        nlev: usize,
        n_inner: usize,
        use_wet_bulb: bool,
        precip_threshold: f64,
        constants: Option<&ThermodynamicConstants>,
        thresholds: &PtypeThresholds,
    ) -> Result<Vec<i32>>;
    #[allow(clippy::too_many_arguments)]
    fn diagnose_pressure_gradient_force_batch(
        ak: &[f64],
        bk: &[f64],
        ps: &[f64],
        prel: &[Self],
        prem: &[Self],
        t: &[Self],
        tl: &[Self],
        tm: &[Self],
        orogl: &[Self],
        orogm: &[Self],
        q: Option<&[Self]>,
        ql: Option<&[Self]>,
        qm: Option<&[Self]>,
        constants: &ThermodynamicConstants,
        hd_constants: &HybridDynamicsConstants,
    ) -> Result<DiagnosedPressureGradientForce<Self>>;
    #[allow(clippy::too_many_arguments)]
    fn diagnose_srh_geopotential_with_bunkers(
        u: &[Self],
        v: &[Self],
        geop_full: &[f64],
        orog: &[f64],
        presf: Option<&[f64]>,
        delp_neg: Option<&[f64]>,
        ncol: usize,
        nlev: usize,
        top_height_m: f64,
        mode: StormMotionMode,
        explicit_storm_u: Option<&[f64]>,
        explicit_storm_v: Option<&[f64]>,
        constants: Option<&ThermodynamicConstants>,
        bunkers: &BunkersConfig,
    ) -> Result<SrhResult<Self>>;
    #[allow(clippy::too_many_arguments)]
    fn diagnose_srh_hybrid_with_bunkers(
        u: &[Self],
        v: &[Self],
        temperature: &[Self],
        specific_humidity: Option<&[Self]>,
        ncol: usize,
        nlev: usize,
        ak: &[f64],
        bk: &[f64],
        ps: &[f64],
        orog: &[f64],
        top_height_m: f64,
        mode: StormMotionMode,
        explicit_storm_u: Option<&[f64]>,
        explicit_storm_v: Option<&[f64]>,
        constants: Option<&ThermodynamicConstants>,
        bunkers: &BunkersConfig,
    ) -> Result<SrhResult<Self>>;
    #[allow(clippy::too_many_arguments)]
    fn diagnose_tropopause_hybrid_with_config(
        temperature: &[Self],
        specific_humidity: Option<&[Self]>,
        ncol: usize,
        nlev: usize,
        ak: &[f64],
        bk: &[f64],
        ps: &[f64],
        orography_geopotential: Option<&[f64]>,
        mode: u8,
        constants: Option<&ThermodynamicConstants>,
        config: &TropopauseConfig,
    ) -> Result<TropopauseResult<Self>>;
    #[allow(clippy::too_many_arguments)]
    fn diagnose_tropopause_pressure_with_config(
        temperature: &[Self],
        specific_humidity: Option<&[Self]>,
        pressure: &[f64],
        geopotential: Option<&[f64]>,
        ncol: usize,
        nlev: usize,
        pressure_is_1d: bool,
        mode: u8,
        constants: Option<&ThermodynamicConstants>,
        config: &TropopauseConfig,
    ) -> Result<TropopauseResult<Self>>;
    #[allow(clippy::too_many_arguments)]
    fn diagnose_wind_gust_with_config(
        u10: &[Self],
        v10: Option<&[Self]>,
        u_star: Option<&[Self]>,
        roughness_length: Option<&[Self]>,
        obukhov_length: Option<&[Self]>,
        t2m: Option<&[Self]>,
        t_skin: Option<&[Self]>,
        u850: Option<&[Self]>,
        v850: Option<&[Self]>,
        u950: Option<&[Self]>,
        v950: Option<&[Self]>,
        convective_precip: Option<&[Self]>,
        config: &WindGustConfig,
        constants: Option<&ThermodynamicConstants>,
    ) -> Result<Vec<Self>>;
    #[allow(clippy::too_many_arguments)]
    fn fpcincape_with_config_and_bounds(
        temperature: &[Self],
        qv: &[Self],
        pressure: &[f64],
        ncol: usize,
        nlev: usize,
        pressure_is_1d: bool,
        klevst: i32,
        cfg: &CapeConfig,
        constants: Option<&ThermodynamicConstants>,
        bounds: &CapeBounds,
    ) -> Result<CapeCinResult<Self>>;
    #[allow(clippy::too_many_arguments)]
    fn fpps_terrain_ps_strided_with_constants(
        t: &[Self],
        q: Option<&[Self]>,
        n_outer: usize,
        nlev: usize,
        n_inner: usize,
        ak: &[f64],
        bk: &[f64],
        ps: &[f64],
        source_orography: &[f64],
        target_orography: &[f64],
        constants: &ThermodynamicConstants,
    ) -> Result<Vec<f64>>;
    #[allow(clippy::too_many_arguments)]
    fn gpcty_batch_with_constants(
        ak: &[f64],
        bk: &[f64],
        ps: &[f64],
        u: &[Self],
        v: &[Self],
        div: &[Self],
        prel: &[Self],
        prem: &[Self],
        pevt: Option<&[Self]>,
        dphycty: Option<&[Self]>,
        ldrubc: bool,
        hd_constants: &HybridDynamicsConstants,
    ) -> Result<GpctyResult<Self>>;
    #[allow(clippy::too_many_arguments)]
    fn gpept_hybrid_with_constants(
        temperature: &[Self],
        theta: Option<&[Self]>,
        ncol: usize,
        nlev: usize,
        ak: &[f64],
        bk: &[f64],
        ps: &[f64],
        lneige: bool,
        constants: &ThermodynamicConstants,
    ) -> Result<Vec<Self>>;
    #[allow(clippy::too_many_arguments)]
    fn gpept_with_constants(
        temperature: &[Self],
        pressure: &[f64],
        theta: Option<&[Self]>,
        ncol: usize,
        nlev: usize,
        pressure_is_1d: bool,
        lneige: bool,
        constants: &ThermodynamicConstants,
    ) -> Result<Vec<Self>>;
    #[allow(clippy::too_many_arguments)]
    fn gpgrgeo_batch_with_constants(
        ncol: usize,
        nlev: usize,
        rt: &[Self],
        rtl: &[Self],
        rtm: &[Self],
        lnpr: &[Self],
        alph: &[Self],
        lnprl_der: &[Self],
        lnprm_der: &[Self],
        alphl_der: &[Self],
        alphm_der: &[Self],
        orogl: &[Self],
        orogm: &[Self],
    ) -> Result<GeopotentialGradientResult<Self>>;
    #[allow(clippy::too_many_arguments)]
    fn gpgrp_batch_with_constants(
        ncol: usize,
        nlev: usize,
        rt: &[Self],
        rtl: &[Self],
        rtm: &[Self],
        alph: &[Self],
        alphpll_der: &[Self],
        alphplm_der: &[Self],
        phihl: &[Self],
        phihm: &[Self],
    ) -> Result<PressureGradientForceResult<Self>>;
    #[allow(clippy::too_many_arguments)]
    fn gpgrxyb_batch_with_constants(
        ak: &[f64],
        bk: &[f64],
        ps: &[f64],
        prel: &[Self],
        prem: &[Self],
        hd_constants: &HybridDynamicsConstants,
    ) -> Result<GpgrxybResult<Self>>;
    #[allow(clippy::too_many_arguments)]
    fn gpiet_hybrid_with_constants(
        temperature: &[Self],
        specific_humidity: &[Self],
        cp: Option<&[Self]>,
        ncol: usize,
        nlev: usize,
        ak: &[f64],
        bk: &[f64],
        ps: &[f64],
        lneige: bool,
        constants: &ThermodynamicConstants,
    ) -> Result<Vec<Self>>;
    #[allow(clippy::too_many_arguments)]
    fn gpiet_with_constants(
        temperature: &[Self],
        specific_humidity: &[Self],
        pressure: &[f64],
        cp: Option<&[Self]>,
        ncol: usize,
        nlev: usize,
        pressure_is_1d: bool,
        lneige: bool,
        constants: &ThermodynamicConstants,
    ) -> Result<Vec<Self>>;
    #[allow(clippy::too_many_arguments)]
    fn gppwc_hybrid_batch_with_constants(
        ak: &[f64],
        bk: &[f64],
        ps: &[f64],
        q: &[Self],
        constants: &ThermodynamicConstants,
    ) -> Result<Vec<Self>>;
    #[allow(clippy::too_many_arguments)]
    fn gppwc_presh_batch_with_constants(
        q: &[Self],
        presh: &[Self],
        ncol: usize,
        nlev: usize,
        constants: &ThermodynamicConstants,
    ) -> Result<Vec<Self>>;
    #[allow(clippy::too_many_arguments)]
    fn gprcp_kappa_with_constants(
        q: &[Self],
        ncol: usize,
        nlev: usize,
        constants: &ThermodynamicConstants,
    ) -> Result<Vec<Self>>;
    #[allow(clippy::too_many_arguments)]
    fn gprh_hybrid_with_constants(
        temperature: &[Self],
        specific_humidity: &[Self],
        ncol: usize,
        nlev: usize,
        ak: &[f64],
        bk: &[f64],
        ps: &[f64],
        water_only: bool,
        clip: bool,
        rh_min: f64,
        rh_max: f64,
        constants: &ThermodynamicConstants,
    ) -> Result<Vec<Self>>;
    #[allow(clippy::too_many_arguments)]
    fn gprh_with_constants(
        temperature: &[Self],
        specific_humidity: &[Self],
        pressure: &[f64],
        ncol: usize,
        nlev: usize,
        pressure_is_1d: bool,
        water_only: bool,
        clip: bool,
        rh_min: f64,
        rh_max: f64,
        constants: &ThermodynamicConstants,
    ) -> Result<Vec<Self>>;
    #[allow(clippy::too_many_arguments)]
    fn gptco3_delp_batch_with_constants(
        o3: &[Self],
        delp: &[Self],
        ncol: usize,
        nlev: usize,
        constants: &ThermodynamicConstants,
    ) -> Result<Vec<Self>>;
    #[allow(clippy::too_many_arguments)]
    fn gptco3_hybrid_batch_with_constants(
        ak: &[f64],
        bk: &[f64],
        ps: &[f64],
        o3: &[Self],
        constants: &ThermodynamicConstants,
    ) -> Result<Vec<Self>>;
    #[allow(clippy::too_many_arguments)]
    fn hybrid_pressure_ppq(
        values: &[Self],
        ncol: usize,
        nlev: usize,
        ak: &[f64],
        bk: &[f64],
        ps: &[f64],
        target_ak: &[f64],
        target_bk: &[f64],
    ) -> Result<Vec<Self>>;
    #[allow(clippy::too_many_arguments)]
    fn hybrid_pressure_ppt_with_config(
        values: &[Self],
        ncol: usize,
        nlev: usize,
        ak: &[f64],
        bk: &[f64],
        ps: &[f64],
        target_ak: &[f64],
        target_bk: &[f64],
        constants: Option<&ThermodynamicConstants>,
        extrap: &PpExtrapConfig,
    ) -> Result<Vec<Self>>;
    #[allow(clippy::too_many_arguments)]
    fn hybrid_pressure_ppuv(
        u: &[Self],
        v: &[Self],
        ncol: usize,
        nlev: usize,
        ak: &[f64],
        bk: &[f64],
        ps: &[f64],
        target_ak: &[f64],
        target_bk: &[f64],
    ) -> Result<(Vec<Self>, Vec<Self>)>;
    #[allow(clippy::too_many_arguments)]
    fn mass_streamfunction_hybrid(
        wind: &[Self],
        n_outer: usize,
        nlev: usize,
        hmap: &MsfHorizontalMap,
        ak: &[f64],
        bk: &[f64],
        ps: &[f64],
        target_pressures_pa: &[f64],
        below_surface: BelowSurfacePolicy,
        skipna: bool,
        barotropic_wind: Option<&[f64]>,
        constants: &ThermodynamicConstants,
    ) -> Result<Vec<f64>>;
    #[allow(clippy::too_many_arguments)]
    fn ocean_conservative_remap_depth_strided(
        values: &[Self],
        n_outer: usize,
        nlev: usize,
        n_inner: usize,
        src_edges: StridedLayout<'_, Self>,
        dst_edges: StridedLayout<'_, Self>,
        nout: usize,
        bottom_depth: Option<SurfaceLayout<'_, Self>>,
        positive_down: Option<bool>,
    ) -> Result<Vec<Self>>;
    #[allow(clippy::too_many_arguments)]
    fn ocean_potential_density_typed(
        temperature: &[Self],
        salinity: &[Self],
        pressure_dbar: Option<&[Self]>,
        p_ref_dbar: f64,
        eos: OceanEos,
        anomaly: bool,
    ) -> Result<Vec<Self>>;
    #[allow(clippy::too_many_arguments)]
    fn ocean_sigma_to_depth_strided(
        s_levels: &[Self],
        bathymetry: SurfaceLayout<'_, Self>,
        ssh: Option<SurfaceLayout<'_, Self>>,
        n_outer: usize,
        n_inner: usize,
        cs: Option<&[Self]>,
        hc: f64,
        vtransform: u8,
        positive_down: bool,
    ) -> Result<Vec<Self>>;
    #[allow(clippy::too_many_arguments)]
    fn ocean_vertical_interp_depth_strided(
        values: &[Self],
        n_outer: usize,
        nlev: usize,
        n_inner: usize,
        src_z: StridedLayout<'_, Self>,
        dst_z: StridedLayout<'_, Self>,
        nout: usize,
        method: OceanDepthMethod,
        extrapolate: OceanExtrapolateMode,
        bottom_depth: Option<SurfaceLayout<'_, Self>>,
        positive_down: Option<bool>,
    ) -> Result<Vec<Self>>;
    #[allow(clippy::too_many_arguments)]
    fn ocean_vertical_interp_isopycnal_strided(
        values: StridedLayout<'_, Self>,
        density: StridedLayout<'_, Self>,
        n_outer: usize,
        nlev: usize,
        n_inner: usize,
        target_sigma: StridedLayout<'_, Self>,
        nout: usize,
        method: OceanDepthMethod,
        inversion_mode: IsopycnalInversionMode,
        extrapolate: OceanExtrapolateMode,
    ) -> Result<Vec<Self>>;
    #[allow(clippy::too_many_arguments)]
    fn ocean_vertical_interp_sigma_strided(
        values: &[Self],
        n_outer: usize,
        nlev: usize,
        n_inner: usize,
        src_z: StridedLayout<'_, Self>,
        s_levels: &[Self],
        bathymetry: SurfaceLayout<'_, Self>,
        ssh: Option<SurfaceLayout<'_, Self>>,
        cs: Option<&[Self]>,
        hc: f64,
        vtransform: u8,
        method: OceanDepthMethod,
        conservative: bool,
        extrapolate: OceanExtrapolateMode,
        positive_down: Option<bool>,
    ) -> Result<Vec<Self>>;
    #[allow(clippy::too_many_arguments)]
    fn ppthpw_hybrid_with_config(
        temperature: &[Self],
        qv: &[Self],
        ql: Option<&[Self]>,
        qi: Option<&[Self]>,
        ncol: usize,
        nlev: usize,
        ak: &[f64],
        bk: &[f64],
        ps: &[f64],
        lneige: bool,
        nbiter: usize,
        config: &PpThpwConfig,
        constants: Option<&ThermodynamicConstants>,
    ) -> Result<Vec<Self>>;
    #[allow(clippy::too_many_arguments)]
    fn ppthpw_with_config(
        temperature: &[Self],
        qv: &[Self],
        ql: Option<&[Self]>,
        qi: Option<&[Self]>,
        pressure: &[f64],
        ncol: usize,
        nlev: usize,
        pressure_is_1d: bool,
        lneige: bool,
        nbiter: usize,
        config: &PpThpwConfig,
        constants: Option<&ThermodynamicConstants>,
    ) -> Result<Vec<Self>>;
    #[allow(clippy::too_many_arguments)]
    fn pressure_pp2dint(
        values: &[Self],
        ncol: usize,
        nlev: usize,
        ak: &[f64],
        bk: &[f64],
        ps: &[f64],
        levels: &[f64],
        log_pressure: bool,
    ) -> Result<Vec<Self>>;
    #[allow(clippy::too_many_arguments)]
    fn pressure_ppgeop_with_config(
        temperature: &[Self],
        specific_humidity: Option<&[Self]>,
        ncol: usize,
        nlev: usize,
        ak: &[f64],
        bk: &[f64],
        ps: &[f64],
        orography_geopotential: &[f64],
        levels: &[f64],
        return_height: bool,
        constants: Option<&ThermodynamicConstants>,
        extrap: &PpExtrapConfig,
    ) -> Result<Vec<Self>>;
    #[allow(clippy::too_many_arguments)]
    fn pressure_ppq(
        values: &[Self],
        ncol: usize,
        nlev: usize,
        ak: &[f64],
        bk: &[f64],
        ps: &[f64],
        levels: &[f64],
    ) -> Result<Vec<Self>>;
    #[allow(clippy::too_many_arguments)]
    fn pressure_ppt_with_config(
        values: &[Self],
        ncol: usize,
        nlev: usize,
        ak: &[f64],
        bk: &[f64],
        ps: &[f64],
        levels: &[f64],
        constants: Option<&ThermodynamicConstants>,
        extrap: &PpExtrapConfig,
    ) -> Result<Vec<Self>>;
    #[allow(clippy::too_many_arguments)]
    fn pressure_ppuv(
        u: &[Self],
        v: &[Self],
        ncol: usize,
        nlev: usize,
        ak: &[f64],
        bk: &[f64],
        ps: &[f64],
        levels: &[f64],
    ) -> Result<(Vec<Self>, Vec<Self>)>;
    #[allow(clippy::too_many_arguments)]
    fn pressure_ppvvel(
        vvel: &[Self],
        ncol: usize,
        nlev: usize,
        ak: &[f64],
        bk: &[f64],
        ps: &[f64],
        levels: &[f64],
        omega_over_p: bool,
    ) -> Result<Vec<Self>>;
    #[allow(clippy::too_many_arguments)]
    fn sl3d_interpolate_hybrid_into_with_options(
        data: &[Self],
        nbatch: usize,
        nlev: usize,
        grid: &Sl3dHorizontalGrid,
        ak: &[f64],
        bk: &[f64],
        sp: &[Self],
        sp_shared: bool,
        target_lats_rad: &[f64],
        target_lons_rad: &[f64],
        target_levels: &[f64],
        method: Sl3dMethod,
        stencil: Sl3dStencil,
        log_p: bool,
        bounds: Sl3dBounds,
        comad: Sl3dComadWeights<'_>,
        opts: Sl3dApplyOptions<'_>,
        out: &mut [Self],
    ) -> Result<()>;
    #[allow(clippy::too_many_arguments)]
    fn sl3d_interpolate_hybrid_many_into_with_options(
        fields: &[&[Self]],
        nlev: usize,
        grid: &Sl3dHorizontalGrid,
        ak: &[f64],
        bk: &[f64],
        sp: &[Self],
        target_lats_rad: &[f64],
        target_lons_rad: &[f64],
        target_levels: &[f64],
        method: Sl3dMethod,
        stencil: Sl3dStencil,
        log_p: bool,
        bounds: Sl3dBounds,
        comad: Sl3dComadWeights<'_>,
        opts: Sl3dApplyOptions<'_>,
        out_slices: &mut [&mut [Self]],
    ) -> Result<()>;
    #[allow(clippy::too_many_arguments)]
    fn sl3d_interpolate_hybrid_many_with_options(
        fields: &[&[Self]],
        nlev: usize,
        grid: &Sl3dHorizontalGrid,
        ak: &[f64],
        bk: &[f64],
        sp: &[Self],
        target_lats_rad: &[f64],
        target_lons_rad: &[f64],
        target_levels: &[f64],
        method: Sl3dMethod,
        stencil: Sl3dStencil,
        log_p: bool,
        bounds: Sl3dBounds,
        comad: Sl3dComadWeights<'_>,
        opts: Sl3dApplyOptions<'_>,
    ) -> Result<Vec<Vec<Self>>>;
    #[allow(clippy::too_many_arguments)]
    fn sl3d_interpolate_hybrid_with_options(
        data: &[Self],
        nbatch: usize,
        nlev: usize,
        grid: &Sl3dHorizontalGrid,
        ak: &[f64],
        bk: &[f64],
        sp: &[Self],
        sp_shared: bool,
        target_lats_rad: &[f64],
        target_lons_rad: &[f64],
        target_levels: &[f64],
        method: Sl3dMethod,
        stencil: Sl3dStencil,
        log_p: bool,
        bounds: Sl3dBounds,
        comad: Sl3dComadWeights<'_>,
        opts: Sl3dApplyOptions<'_>,
    ) -> Result<Vec<Self>>;
    #[allow(clippy::too_many_arguments)]
    fn sl3d_interpolate_pressure_into_with_options(
        data: &[Self],
        nbatch: usize,
        grid: &Sl3dHorizontalGrid,
        levels: &[f64],
        target_lats_rad: &[f64],
        target_lons_rad: &[f64],
        target_levels: &[f64],
        method: Sl3dMethod,
        stencil: Sl3dStencil,
        log_p: bool,
        bounds: Sl3dBounds,
        comad: Sl3dComadWeights<'_>,
        opts: Sl3dApplyOptions<'_>,
        out: &mut [Self],
    ) -> Result<()>;
    #[allow(clippy::too_many_arguments)]
    fn sl3d_interpolate_pressure_many_into_with_options(
        fields: &[&[Self]],
        grid: &Sl3dHorizontalGrid,
        levels: &[f64],
        target_lats_rad: &[f64],
        target_lons_rad: &[f64],
        target_levels: &[f64],
        method: Sl3dMethod,
        stencil: Sl3dStencil,
        log_p: bool,
        bounds: Sl3dBounds,
        comad: Sl3dComadWeights<'_>,
        opts: Sl3dApplyOptions<'_>,
        out_slices: &mut [&mut [Self]],
    ) -> Result<()>;
    #[allow(clippy::too_many_arguments)]
    fn sl3d_interpolate_pressure_many_with_options(
        fields: &[&[Self]],
        grid: &Sl3dHorizontalGrid,
        levels: &[f64],
        target_lats_rad: &[f64],
        target_lons_rad: &[f64],
        target_levels: &[f64],
        method: Sl3dMethod,
        stencil: Sl3dStencil,
        log_p: bool,
        bounds: Sl3dBounds,
        comad: Sl3dComadWeights<'_>,
        opts: Sl3dApplyOptions<'_>,
    ) -> Result<Vec<Vec<Self>>>;
    #[allow(clippy::too_many_arguments)]
    fn sl3d_interpolate_pressure_with_options(
        data: &[Self],
        nbatch: usize,
        grid: &Sl3dHorizontalGrid,
        levels: &[f64],
        target_lats_rad: &[f64],
        target_lons_rad: &[f64],
        target_levels: &[f64],
        method: Sl3dMethod,
        stencil: Sl3dStencil,
        log_p: bool,
        bounds: Sl3dBounds,
        comad: Sl3dComadWeights<'_>,
        opts: Sl3dApplyOptions<'_>,
    ) -> Result<Vec<Self>>;
    #[allow(clippy::too_many_arguments)]
    fn sl3d_plan_apply_batch_into_with_options(
        plan: &Sl3dPlan,
        data: &[Self],
        nbatch: usize,
        out: &mut [Self],
        opts: Sl3dApplyOptions<'_>,
    ) -> Result<()>;
    #[allow(clippy::too_many_arguments)]
    fn mass_streamfunction_pressure_1d_f64p(
        wind: &[Self],
        n_outer: usize,
        nlev: usize,
        hmap: &MsfHorizontalMap,
        pressures: &[f64],
        is_full: bool,
        ps: Option<&[f64]>,
        target_pressures_pa: Option<&[f64]>,
        below_surface: BelowSurfacePolicy,
        skipna: bool,
        barotropic_wind: Option<&[f64]>,
        constants: &ThermodynamicConstants,
    ) -> Result<Vec<f64>>;
    #[allow(clippy::too_many_arguments)]
    fn fpcica_with_config_and_bounds(
        temperature: &[Self],
        qv: &[Self],
        pressure: &[f64],
        ncol: usize,
        nlev: usize,
        pressure_is_1d: bool,
        cls: Option<(&[f64], &[f64], &[f64])>,
        cfg: &CapeConfig,
        constants: Option<&ThermodynamicConstants>,
        bounds: &CapeBounds,
    ) -> Result<CapeCinResult<Self>>;
    #[allow(clippy::too_many_arguments)]
    fn fpcica_hybrid_with_config_and_bounds(
        temperature: &[Self],
        qv: &[Self],
        ncol: usize,
        nlev: usize,
        ak: &[f64],
        bk: &[f64],
        ps: &[f64],
        cls: Option<(&[f64], &[f64], &[f64])>,
        cfg: &CapeConfig,
        constants: Option<&ThermodynamicConstants>,
        bounds: &CapeBounds,
    ) -> Result<CapeCinResult<Self>>;
}

macro_rules! impl_vertical_float {
    ($T:ty) => {
        impl VerticalFloat for $T {
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn apache_pressure_interpolate_with_constants(
                ncol: usize,
                nlev: usize,
                nout: usize,
                t: &[$T],
                u: &[$T],
                v: &[$T],
                q: &[$T],
                ak: &[f64],
                bk: &[f64],
                ps: &[f64],
                targets: &[f64],
                target_ps: Option<&[f64]>,
                enable_lescale: bool,
                constants: &ThermodynamicConstants,
            ) -> Result<ApacheResult<$T>> {
                fullpos_vertical::apache_pressure_interpolate_with_constants::<$T>(
                    ncol,
                    nlev,
                    nout,
                    t,
                    u,
                    v,
                    q,
                    ak,
                    bk,
                    ps,
                    targets,
                    target_ps,
                    enable_lescale,
                    constants,
                )
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn apache_remap_927_strided_with_constants(
                n_outer: usize,
                nlev: usize,
                n_inner: usize,
                nout: usize,
                t: &[$T],
                u: Option<&[$T]>,
                v: Option<&[$T]>,
                q: Option<&[$T]>,
                tracers: &[&[$T]],
                ak: &[f64],
                bk: &[f64],
                ps: &[f64],
                target: ApacheTarget<'_>,
                target_ps: Option<&[f64]>,
                source_orography: Option<&[f64]>,
                target_orography: Option<&[f64]>,
                pts1: Option<&[f64]>,
                pts2: Option<&[f64]>,
                config: ApacheConfig,
                constants: &ThermodynamicConstants,
            ) -> Result<Apache927Result<$T>> {
                fullpos_vertical::apache_remap_927_strided_with_constants::<$T>(
                    n_outer,
                    nlev,
                    n_inner,
                    nout,
                    t,
                    u,
                    v,
                    q,
                    tracers,
                    ak,
                    bk,
                    ps,
                    target,
                    target_ps,
                    source_orography,
                    target_orography,
                    pts1,
                    pts2,
                    config,
                    constants,
                )
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn apply_qm_limiter(
                pxf: &[$T],
                zmin: &[$T],
                zmax: &[$T],
                vetah: Option<&[f64]>,
                nlev: usize,
                ncol: usize,
                conserve_vertical: bool,
            ) -> Result<Vec<$T>> {
                fullpos_vertical::apply_qm_limiter::<$T>(
                    pxf,
                    zmin,
                    zmax,
                    vetah,
                    nlev,
                    ncol,
                    conserve_vertical,
                )
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn cap_saturation_humidity_hybrid_with_constants(
                temperature: &[$T],
                specific_humidity: &[$T],
                ncol: usize,
                nlev: usize,
                ak: &[f64],
                bk: &[f64],
                ps: &[f64],
                constants: &ThermodynamicConstants,
            ) -> Result<Vec<$T>> {
                fullpos_vertical::cap_saturation_humidity_hybrid_with_constants::<$T>(
                    temperature,
                    specific_humidity,
                    ncol,
                    nlev,
                    ak,
                    bk,
                    ps,
                    constants,
                )
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn cap_saturation_humidity_with_constants(
                temperature: &[$T],
                specific_humidity: &[$T],
                pressure: &[f64],
                ncol: usize,
                nlev: usize,
                pressure_is_1d: bool,
                constants: &ThermodynamicConstants,
            ) -> Result<Vec<$T>> {
                fullpos_vertical::cap_saturation_humidity_with_constants::<$T>(
                    temperature,
                    specific_humidity,
                    pressure,
                    ncol,
                    nlev,
                    pressure_is_1d,
                    constants,
                )
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn column_pressure_pp2dint(
                values: &[$T],
                ncol: usize,
                nlev: usize,
                nout: usize,
                ak: &[f64],
                bk: &[f64],
                ps: &[f64],
                targets: &[f64],
                log_pressure: bool,
            ) -> Result<Vec<$T>> {
                fullpos_vertical::column_pressure_pp2dint::<$T>(
                    values,
                    ncol,
                    nlev,
                    nout,
                    ak,
                    bk,
                    ps,
                    targets,
                    log_pressure,
                )
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn column_pressure_ppgeop_with_config(
                temperature: &[$T],
                specific_humidity: Option<&[$T]>,
                ncol: usize,
                nlev: usize,
                nout: usize,
                ak: &[f64],
                bk: &[f64],
                ps: &[f64],
                orography_geopotential: &[f64],
                targets: &[f64],
                return_height: bool,
                constants: Option<&ThermodynamicConstants>,
                extrap: &PpExtrapConfig,
            ) -> Result<Vec<$T>> {
                fullpos_vertical::column_pressure_ppgeop_with_config::<$T>(
                    temperature,
                    specific_humidity,
                    ncol,
                    nlev,
                    nout,
                    ak,
                    bk,
                    ps,
                    orography_geopotential,
                    targets,
                    return_height,
                    constants,
                    extrap,
                )
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn column_pressure_ppq(
                values: &[$T],
                ncol: usize,
                nlev: usize,
                nout: usize,
                ak: &[f64],
                bk: &[f64],
                ps: &[f64],
                targets: &[f64],
            ) -> Result<Vec<$T>> {
                fullpos_vertical::column_pressure_ppq::<$T>(
                    values, ncol, nlev, nout, ak, bk, ps, targets,
                )
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn column_pressure_ppt_with_config(
                values: &[$T],
                ncol: usize,
                nlev: usize,
                nout: usize,
                ak: &[f64],
                bk: &[f64],
                ps: &[f64],
                targets: &[f64],
                constants: Option<&ThermodynamicConstants>,
                extrap: &PpExtrapConfig,
            ) -> Result<Vec<$T>> {
                fullpos_vertical::column_pressure_ppt_with_config::<$T>(
                    values, ncol, nlev, nout, ak, bk, ps, targets, constants, extrap,
                )
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn column_pressure_ppuv(
                u: &[$T],
                v: &[$T],
                ncol: usize,
                nlev: usize,
                nout: usize,
                ak: &[f64],
                bk: &[f64],
                ps: &[f64],
                targets: &[f64],
            ) -> Result<(Vec<$T>, Vec<$T>)> {
                fullpos_vertical::column_pressure_ppuv::<$T>(
                    u, v, ncol, nlev, nout, ak, bk, ps, targets,
                )
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn column_pressure_ppvvel(
                vvel: &[$T],
                ncol: usize,
                nlev: usize,
                nout: usize,
                ak: &[f64],
                bk: &[f64],
                ps: &[f64],
                targets: &[f64],
                omega_over_p: bool,
            ) -> Result<Vec<$T>> {
                fullpos_vertical::column_pressure_ppvvel::<$T>(
                    vvel,
                    ncol,
                    nlev,
                    nout,
                    ak,
                    bk,
                    ps,
                    targets,
                    omega_over_p,
                )
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn conservative_remap_hybrid_to_hybrid_strided(
                values: &[$T],
                n_outer: usize,
                nlev: usize,
                n_inner: usize,
                ak_src: &[f64],
                bk_src: &[f64],
                ps_src: &[f64],
                ak_tgt: &[f64],
                bk_tgt: &[f64],
                ps_tgt: Option<&[f64]>,
                config: ConservativeRemapConfig,
            ) -> Result<Vec<$T>> {
                fullpos_vertical::conservative_remap_hybrid_to_hybrid_strided::<$T>(
                    values, n_outer, nlev, n_inner, ak_src, bk_src, ps_src, ak_tgt, bk_tgt, ps_tgt,
                    config,
                )
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn convert_vertical_velocity_hybrid_with_constants(
                vvel: &[$T],
                temperature: &[$T],
                specific_humidity: Option<&[$T]>,
                ncol: usize,
                nlev: usize,
                ak: &[f64],
                bk: &[f64],
                ps: &[f64],
                to_geometric_w: bool,
                constants: &ThermodynamicConstants,
            ) -> Result<Vec<$T>> {
                fullpos_vertical::convert_vertical_velocity_hybrid_with_constants::<$T>(
                    vvel,
                    temperature,
                    specific_humidity,
                    ncol,
                    nlev,
                    ak,
                    bk,
                    ps,
                    to_geometric_w,
                    constants,
                )
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn convert_vertical_velocity_with_constants(
                vvel: &[$T],
                temperature: &[$T],
                specific_humidity: Option<&[$T]>,
                pressure: &[f64],
                ncol: usize,
                nlev: usize,
                pressure_is_1d: bool,
                to_geometric_w: bool,
                constants: &ThermodynamicConstants,
            ) -> Result<Vec<$T>> {
                fullpos_vertical::convert_vertical_velocity_with_constants::<$T>(
                    vvel,
                    temperature,
                    specific_humidity,
                    pressure,
                    ncol,
                    nlev,
                    pressure_is_1d,
                    to_geometric_w,
                    constants,
                )
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn ctvtot_with_constants(
                temperature: &[$T],
                specific_humidity: &[$T],
                to_virtual: bool,
                constants: &ThermodynamicConstants,
            ) -> Result<Vec<$T>> {
                fullpos_vertical::ctvtot_with_constants::<$T>(
                    temperature,
                    specific_humidity,
                    to_virtual,
                    constants,
                )
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn diagnose_cloud_base_hybrid_with_constants(
                cloud_cover: StridedLayout<'_, $T>,
                ak: &[f64],
                bk: &[f64],
                surface_pressure: SurfaceLayout<'_, $T>,
                temperature: Option<StridedLayout<'_, $T>>,
                specific_humidity: Option<StridedLayout<'_, $T>>,
                z_sfc: Option<SurfaceLayout<'_, $T>>,
                n_outer: usize,
                nlev: usize,
                n_inner: usize,
                base_threshold: f64,
                ceiling_threshold: f64,
                lcl_fallback: bool,
                interpolate: bool,
                constants: &ThermodynamicConstants,
            ) -> Result<CloudBaseResult<$T>> {
                fullpos_vertical::diagnose_cloud_base_hybrid_with_constants::<$T>(
                    cloud_cover,
                    ak,
                    bk,
                    surface_pressure,
                    temperature,
                    specific_humidity,
                    z_sfc,
                    n_outer,
                    nlev,
                    n_inner,
                    base_threshold,
                    ceiling_threshold,
                    lcl_fallback,
                    interpolate,
                    constants,
                )
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn diagnose_cloud_base_pressure_with_constants(
                cloud_cover: StridedLayout<'_, $T>,
                pressure: Option<StridedLayout<'_, $T>>,
                height: Option<StridedLayout<'_, $T>>,
                temperature: Option<StridedLayout<'_, $T>>,
                specific_humidity: Option<StridedLayout<'_, $T>>,
                z_sfc: Option<SurfaceLayout<'_, $T>>,
                n_outer: usize,
                nlev: usize,
                n_inner: usize,
                base_threshold: f64,
                ceiling_threshold: f64,
                lcl_fallback: bool,
                interpolate: bool,
                constants: &ThermodynamicConstants,
            ) -> Result<CloudBaseResult<$T>> {
                fullpos_vertical::diagnose_cloud_base_pressure_with_constants::<$T>(
                    cloud_cover,
                    pressure,
                    height,
                    temperature,
                    specific_humidity,
                    z_sfc,
                    n_outer,
                    nlev,
                    n_inner,
                    base_threshold,
                    ceiling_threshold,
                    lcl_fallback,
                    interpolate,
                    constants,
                )
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn diagnose_freezing_level_hybrid_with_constants(
                temperature: StridedLayout<'_, $T>,
                specific_humidity: Option<StridedLayout<'_, $T>>,
                ak: &[f64],
                bk: &[f64],
                surface_pressure: SurfaceLayout<'_, $T>,
                z_sfc: Option<SurfaceLayout<'_, $T>>,
                n_outer: usize,
                nlev: usize,
                n_inner: usize,
                target_temp: f64,
                crossing_mode: FreezingCrossingMode,
                subfreezing_mode: SubfreezingMode,
                constants: &ThermodynamicConstants,
            ) -> Result<FreezingLevelResult<$T>> {
                fullpos_vertical::diagnose_freezing_level_hybrid_with_constants::<$T>(
                    temperature,
                    specific_humidity,
                    ak,
                    bk,
                    surface_pressure,
                    z_sfc,
                    n_outer,
                    nlev,
                    n_inner,
                    target_temp,
                    crossing_mode,
                    subfreezing_mode,
                    constants,
                )
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn diagnose_freezing_level_pressure_with_constants(
                temperature: StridedLayout<'_, $T>,
                pressure: StridedLayout<'_, $T>,
                geopotential_height: Option<StridedLayout<'_, $T>>,
                specific_humidity: Option<StridedLayout<'_, $T>>,
                z_sfc: Option<SurfaceLayout<'_, $T>>,
                n_outer: usize,
                nlev: usize,
                n_inner: usize,
                target_temp: f64,
                crossing_mode: FreezingCrossingMode,
                subfreezing_mode: SubfreezingMode,
                constants: &ThermodynamicConstants,
            ) -> Result<FreezingLevelResult<$T>> {
                fullpos_vertical::diagnose_freezing_level_pressure_with_constants::<$T>(
                    temperature,
                    pressure,
                    geopotential_height,
                    specific_humidity,
                    z_sfc,
                    n_outer,
                    nlev,
                    n_inner,
                    target_temp,
                    crossing_mode,
                    subfreezing_mode,
                    constants,
                )
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn diagnose_geopotential_gradient_batch(
                ak: &[f64],
                bk: &[f64],
                ps: &[f64],
                prel: &[$T],
                prem: &[$T],
                t: &[$T],
                tl: &[$T],
                tm: &[$T],
                orogl: &[$T],
                orogm: &[$T],
                q: Option<&[$T]>,
                ql: Option<&[$T]>,
                qm: Option<&[$T]>,
                constants: &ThermodynamicConstants,
                hd_constants: &HybridDynamicsConstants,
            ) -> Result<GeopotentialGradientResult<$T>> {
                fullpos_vertical::diagnose_geopotential_gradient_batch::<$T>(
                    ak,
                    bk,
                    ps,
                    prel,
                    prem,
                    t,
                    tl,
                    tm,
                    orogl,
                    orogm,
                    q,
                    ql,
                    qm,
                    constants,
                    hd_constants,
                )
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn diagnose_msl_with_config(
                ps: &[$T],
                orography_geopotential: &[$T],
                t_star: &[$T],
                t0: Option<&[$T]>,
                bottom_level_pressure: Option<&[f64]>,
                qnh: bool,
                constants: Option<&ThermodynamicConstants>,
                extrap: &PpExtrapConfig,
            ) -> Result<Vec<$T>> {
                fullpos_vertical::diagnose_msl_with_config::<$T>(
                    ps,
                    orography_geopotential,
                    t_star,
                    t0,
                    bottom_level_pressure,
                    qnh,
                    constants,
                    extrap,
                )
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn diagnose_potential_vorticity_with_constants(
                ncol: usize,
                nlev: usize,
                u: &[$T],
                v: &[$T],
                temperature: &[$T],
                vorticity: &[$T],
                tm: &[$T],
                tl: &[$T],
                spm: &[$T],
                spl: &[$T],
                kappa: &[$T],
                ak: &[f64],
                bk: &[f64],
                ps: &[f64],
                coriolis: &[f64],
                constants: &ThermodynamicConstants,
            ) -> Result<PotentialVorticityDiagnostics<$T>> {
                fullpos_vertical::diagnose_potential_vorticity_with_constants::<$T>(
                    ncol,
                    nlev,
                    u,
                    v,
                    temperature,
                    vorticity,
                    tm,
                    tl,
                    spm,
                    spl,
                    kappa,
                    ak,
                    bk,
                    ps,
                    coriolis,
                    constants,
                )
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn diagnose_precipitation_type_hybrid_with_thresholds(
                temperature: StridedLayout<'_, $T>,
                specific_humidity: Option<StridedLayout<'_, $T>>,
                ak: &[f64],
                bk: &[f64],
                surface_pressure: SurfaceLayout<'_, $T>,
                t_sfc: Option<SurfaceLayout<'_, $T>>,
                precip: Option<SurfaceLayout<'_, $T>>,
                n_outer: usize,
                nlev: usize,
                n_inner: usize,
                use_wet_bulb: bool,
                precip_threshold: f64,
                constants: Option<&ThermodynamicConstants>,
                thresholds: &PtypeThresholds,
            ) -> Result<Vec<i32>> {
                fullpos_vertical::diagnose_precipitation_type_hybrid_with_thresholds::<$T>(
                    temperature,
                    specific_humidity,
                    ak,
                    bk,
                    surface_pressure,
                    t_sfc,
                    precip,
                    n_outer,
                    nlev,
                    n_inner,
                    use_wet_bulb,
                    precip_threshold,
                    constants,
                    thresholds,
                )
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn diagnose_precipitation_type_pressure_with_thresholds(
                temperature: StridedLayout<'_, $T>,
                pressure: StridedLayout<'_, $T>,
                specific_humidity: Option<StridedLayout<'_, $T>>,
                t_sfc: Option<SurfaceLayout<'_, $T>>,
                precip: Option<SurfaceLayout<'_, $T>>,
                n_outer: usize,
                nlev: usize,
                n_inner: usize,
                use_wet_bulb: bool,
                precip_threshold: f64,
                constants: Option<&ThermodynamicConstants>,
                thresholds: &PtypeThresholds,
            ) -> Result<Vec<i32>> {
                fullpos_vertical::diagnose_precipitation_type_pressure_with_thresholds::<$T>(
                    temperature,
                    pressure,
                    specific_humidity,
                    t_sfc,
                    precip,
                    n_outer,
                    nlev,
                    n_inner,
                    use_wet_bulb,
                    precip_threshold,
                    constants,
                    thresholds,
                )
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn diagnose_pressure_gradient_force_batch(
                ak: &[f64],
                bk: &[f64],
                ps: &[f64],
                prel: &[$T],
                prem: &[$T],
                t: &[$T],
                tl: &[$T],
                tm: &[$T],
                orogl: &[$T],
                orogm: &[$T],
                q: Option<&[$T]>,
                ql: Option<&[$T]>,
                qm: Option<&[$T]>,
                constants: &ThermodynamicConstants,
                hd_constants: &HybridDynamicsConstants,
            ) -> Result<DiagnosedPressureGradientForce<$T>> {
                fullpos_vertical::diagnose_pressure_gradient_force_batch::<$T>(
                    ak,
                    bk,
                    ps,
                    prel,
                    prem,
                    t,
                    tl,
                    tm,
                    orogl,
                    orogm,
                    q,
                    ql,
                    qm,
                    constants,
                    hd_constants,
                )
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn diagnose_srh_geopotential_with_bunkers(
                u: &[$T],
                v: &[$T],
                geop_full: &[f64],
                orog: &[f64],
                presf: Option<&[f64]>,
                delp_neg: Option<&[f64]>,
                ncol: usize,
                nlev: usize,
                top_height_m: f64,
                mode: StormMotionMode,
                explicit_storm_u: Option<&[f64]>,
                explicit_storm_v: Option<&[f64]>,
                constants: Option<&ThermodynamicConstants>,
                bunkers: &BunkersConfig,
            ) -> Result<SrhResult<$T>> {
                fullpos_vertical::diagnose_srh_geopotential_with_bunkers::<$T>(
                    u,
                    v,
                    geop_full,
                    orog,
                    presf,
                    delp_neg,
                    ncol,
                    nlev,
                    top_height_m,
                    mode,
                    explicit_storm_u,
                    explicit_storm_v,
                    constants,
                    bunkers,
                )
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn diagnose_srh_hybrid_with_bunkers(
                u: &[$T],
                v: &[$T],
                temperature: &[$T],
                specific_humidity: Option<&[$T]>,
                ncol: usize,
                nlev: usize,
                ak: &[f64],
                bk: &[f64],
                ps: &[f64],
                orog: &[f64],
                top_height_m: f64,
                mode: StormMotionMode,
                explicit_storm_u: Option<&[f64]>,
                explicit_storm_v: Option<&[f64]>,
                constants: Option<&ThermodynamicConstants>,
                bunkers: &BunkersConfig,
            ) -> Result<SrhResult<$T>> {
                fullpos_vertical::diagnose_srh_hybrid_with_bunkers::<$T>(
                    u,
                    v,
                    temperature,
                    specific_humidity,
                    ncol,
                    nlev,
                    ak,
                    bk,
                    ps,
                    orog,
                    top_height_m,
                    mode,
                    explicit_storm_u,
                    explicit_storm_v,
                    constants,
                    bunkers,
                )
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn diagnose_tropopause_hybrid_with_config(
                temperature: &[$T],
                specific_humidity: Option<&[$T]>,
                ncol: usize,
                nlev: usize,
                ak: &[f64],
                bk: &[f64],
                ps: &[f64],
                orography_geopotential: Option<&[f64]>,
                mode: u8,
                constants: Option<&ThermodynamicConstants>,
                config: &TropopauseConfig,
            ) -> Result<TropopauseResult<$T>> {
                fullpos_vertical::diagnose_tropopause_hybrid_with_config::<$T>(
                    temperature,
                    specific_humidity,
                    ncol,
                    nlev,
                    ak,
                    bk,
                    ps,
                    orography_geopotential,
                    mode,
                    constants,
                    config,
                )
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn diagnose_tropopause_pressure_with_config(
                temperature: &[$T],
                specific_humidity: Option<&[$T]>,
                pressure: &[f64],
                geopotential: Option<&[f64]>,
                ncol: usize,
                nlev: usize,
                pressure_is_1d: bool,
                mode: u8,
                constants: Option<&ThermodynamicConstants>,
                config: &TropopauseConfig,
            ) -> Result<TropopauseResult<$T>> {
                fullpos_vertical::diagnose_tropopause_pressure_with_config::<$T>(
                    temperature,
                    specific_humidity,
                    pressure,
                    geopotential,
                    ncol,
                    nlev,
                    pressure_is_1d,
                    mode,
                    constants,
                    config,
                )
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn diagnose_wind_gust_with_config(
                u10: &[$T],
                v10: Option<&[$T]>,
                u_star: Option<&[$T]>,
                roughness_length: Option<&[$T]>,
                obukhov_length: Option<&[$T]>,
                t2m: Option<&[$T]>,
                t_skin: Option<&[$T]>,
                u850: Option<&[$T]>,
                v850: Option<&[$T]>,
                u950: Option<&[$T]>,
                v950: Option<&[$T]>,
                convective_precip: Option<&[$T]>,
                config: &WindGustConfig,
                constants: Option<&ThermodynamicConstants>,
            ) -> Result<Vec<$T>> {
                fullpos_vertical::diagnose_wind_gust_with_config::<$T>(
                    u10,
                    v10,
                    u_star,
                    roughness_length,
                    obukhov_length,
                    t2m,
                    t_skin,
                    u850,
                    v850,
                    u950,
                    v950,
                    convective_precip,
                    config,
                    constants,
                )
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn fpcincape_with_config_and_bounds(
                temperature: &[$T],
                qv: &[$T],
                pressure: &[f64],
                ncol: usize,
                nlev: usize,
                pressure_is_1d: bool,
                klevst: i32,
                cfg: &CapeConfig,
                constants: Option<&ThermodynamicConstants>,
                bounds: &CapeBounds,
            ) -> Result<CapeCinResult<$T>> {
                fullpos_vertical::fpcincape_with_config_and_bounds::<$T>(
                    temperature,
                    qv,
                    pressure,
                    ncol,
                    nlev,
                    pressure_is_1d,
                    klevst,
                    cfg,
                    constants,
                    bounds,
                )
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn fpps_terrain_ps_strided_with_constants(
                t: &[$T],
                q: Option<&[$T]>,
                n_outer: usize,
                nlev: usize,
                n_inner: usize,
                ak: &[f64],
                bk: &[f64],
                ps: &[f64],
                source_orography: &[f64],
                target_orography: &[f64],
                constants: &ThermodynamicConstants,
            ) -> Result<Vec<f64>> {
                fullpos_vertical::fpps_terrain_ps_strided_with_constants::<$T>(
                    t,
                    q,
                    n_outer,
                    nlev,
                    n_inner,
                    ak,
                    bk,
                    ps,
                    source_orography,
                    target_orography,
                    constants,
                )
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn gpcty_batch_with_constants(
                ak: &[f64],
                bk: &[f64],
                ps: &[f64],
                u: &[$T],
                v: &[$T],
                div: &[$T],
                prel: &[$T],
                prem: &[$T],
                pevt: Option<&[$T]>,
                dphycty: Option<&[$T]>,
                ldrubc: bool,
                hd_constants: &HybridDynamicsConstants,
            ) -> Result<GpctyResult<$T>> {
                fullpos_vertical::gpcty_batch_with_constants::<$T>(
                    ak,
                    bk,
                    ps,
                    u,
                    v,
                    div,
                    prel,
                    prem,
                    pevt,
                    dphycty,
                    ldrubc,
                    hd_constants,
                )
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn gpept_hybrid_with_constants(
                temperature: &[$T],
                theta: Option<&[$T]>,
                ncol: usize,
                nlev: usize,
                ak: &[f64],
                bk: &[f64],
                ps: &[f64],
                lneige: bool,
                constants: &ThermodynamicConstants,
            ) -> Result<Vec<$T>> {
                fullpos_vertical::gpept_hybrid_with_constants::<$T>(
                    temperature,
                    theta,
                    ncol,
                    nlev,
                    ak,
                    bk,
                    ps,
                    lneige,
                    constants,
                )
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn gpept_with_constants(
                temperature: &[$T],
                pressure: &[f64],
                theta: Option<&[$T]>,
                ncol: usize,
                nlev: usize,
                pressure_is_1d: bool,
                lneige: bool,
                constants: &ThermodynamicConstants,
            ) -> Result<Vec<$T>> {
                fullpos_vertical::gpept_with_constants::<$T>(
                    temperature,
                    pressure,
                    theta,
                    ncol,
                    nlev,
                    pressure_is_1d,
                    lneige,
                    constants,
                )
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn gpgrgeo_batch_with_constants(
                ncol: usize,
                nlev: usize,
                rt: &[$T],
                rtl: &[$T],
                rtm: &[$T],
                lnpr: &[$T],
                alph: &[$T],
                lnprl_der: &[$T],
                lnprm_der: &[$T],
                alphl_der: &[$T],
                alphm_der: &[$T],
                orogl: &[$T],
                orogm: &[$T],
            ) -> Result<GeopotentialGradientResult<$T>> {
                fullpos_vertical::gpgrgeo_batch_with_constants::<$T>(
                    ncol, nlev, rt, rtl, rtm, lnpr, alph, lnprl_der, lnprm_der, alphl_der,
                    alphm_der, orogl, orogm,
                )
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn gpgrp_batch_with_constants(
                ncol: usize,
                nlev: usize,
                rt: &[$T],
                rtl: &[$T],
                rtm: &[$T],
                alph: &[$T],
                alphpll_der: &[$T],
                alphplm_der: &[$T],
                phihl: &[$T],
                phihm: &[$T],
            ) -> Result<PressureGradientForceResult<$T>> {
                fullpos_vertical::gpgrp_batch_with_constants::<$T>(
                    ncol,
                    nlev,
                    rt,
                    rtl,
                    rtm,
                    alph,
                    alphpll_der,
                    alphplm_der,
                    phihl,
                    phihm,
                )
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn gpgrxyb_batch_with_constants(
                ak: &[f64],
                bk: &[f64],
                ps: &[f64],
                prel: &[$T],
                prem: &[$T],
                hd_constants: &HybridDynamicsConstants,
            ) -> Result<GpgrxybResult<$T>> {
                fullpos_vertical::gpgrxyb_batch_with_constants::<$T>(
                    ak,
                    bk,
                    ps,
                    prel,
                    prem,
                    hd_constants,
                )
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn gpiet_hybrid_with_constants(
                temperature: &[$T],
                specific_humidity: &[$T],
                cp: Option<&[$T]>,
                ncol: usize,
                nlev: usize,
                ak: &[f64],
                bk: &[f64],
                ps: &[f64],
                lneige: bool,
                constants: &ThermodynamicConstants,
            ) -> Result<Vec<$T>> {
                fullpos_vertical::gpiet_hybrid_with_constants::<$T>(
                    temperature,
                    specific_humidity,
                    cp,
                    ncol,
                    nlev,
                    ak,
                    bk,
                    ps,
                    lneige,
                    constants,
                )
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn gpiet_with_constants(
                temperature: &[$T],
                specific_humidity: &[$T],
                pressure: &[f64],
                cp: Option<&[$T]>,
                ncol: usize,
                nlev: usize,
                pressure_is_1d: bool,
                lneige: bool,
                constants: &ThermodynamicConstants,
            ) -> Result<Vec<$T>> {
                fullpos_vertical::gpiet_with_constants::<$T>(
                    temperature,
                    specific_humidity,
                    pressure,
                    cp,
                    ncol,
                    nlev,
                    pressure_is_1d,
                    lneige,
                    constants,
                )
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn gppwc_hybrid_batch_with_constants(
                ak: &[f64],
                bk: &[f64],
                ps: &[f64],
                q: &[$T],
                constants: &ThermodynamicConstants,
            ) -> Result<Vec<$T>> {
                fullpos_vertical::gppwc_hybrid_batch_with_constants::<$T>(ak, bk, ps, q, constants)
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn gppwc_presh_batch_with_constants(
                q: &[$T],
                presh: &[$T],
                ncol: usize,
                nlev: usize,
                constants: &ThermodynamicConstants,
            ) -> Result<Vec<$T>> {
                fullpos_vertical::gppwc_presh_batch_with_constants::<$T>(
                    q, presh, ncol, nlev, constants,
                )
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn gprcp_kappa_with_constants(
                q: &[$T],
                ncol: usize,
                nlev: usize,
                constants: &ThermodynamicConstants,
            ) -> Result<Vec<$T>> {
                fullpos_vertical::gprcp_kappa_with_constants::<$T>(q, ncol, nlev, constants)
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn gprh_hybrid_with_constants(
                temperature: &[$T],
                specific_humidity: &[$T],
                ncol: usize,
                nlev: usize,
                ak: &[f64],
                bk: &[f64],
                ps: &[f64],
                water_only: bool,
                clip: bool,
                rh_min: f64,
                rh_max: f64,
                constants: &ThermodynamicConstants,
            ) -> Result<Vec<$T>> {
                fullpos_vertical::gprh_hybrid_with_constants::<$T>(
                    temperature,
                    specific_humidity,
                    ncol,
                    nlev,
                    ak,
                    bk,
                    ps,
                    water_only,
                    clip,
                    rh_min,
                    rh_max,
                    constants,
                )
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn gprh_with_constants(
                temperature: &[$T],
                specific_humidity: &[$T],
                pressure: &[f64],
                ncol: usize,
                nlev: usize,
                pressure_is_1d: bool,
                water_only: bool,
                clip: bool,
                rh_min: f64,
                rh_max: f64,
                constants: &ThermodynamicConstants,
            ) -> Result<Vec<$T>> {
                fullpos_vertical::gprh_with_constants::<$T>(
                    temperature,
                    specific_humidity,
                    pressure,
                    ncol,
                    nlev,
                    pressure_is_1d,
                    water_only,
                    clip,
                    rh_min,
                    rh_max,
                    constants,
                )
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn gptco3_delp_batch_with_constants(
                o3: &[$T],
                delp: &[$T],
                ncol: usize,
                nlev: usize,
                constants: &ThermodynamicConstants,
            ) -> Result<Vec<$T>> {
                fullpos_vertical::gptco3_delp_batch_with_constants::<$T>(
                    o3, delp, ncol, nlev, constants,
                )
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn gptco3_hybrid_batch_with_constants(
                ak: &[f64],
                bk: &[f64],
                ps: &[f64],
                o3: &[$T],
                constants: &ThermodynamicConstants,
            ) -> Result<Vec<$T>> {
                fullpos_vertical::gptco3_hybrid_batch_with_constants::<$T>(
                    ak, bk, ps, o3, constants,
                )
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn hybrid_pressure_ppq(
                values: &[$T],
                ncol: usize,
                nlev: usize,
                ak: &[f64],
                bk: &[f64],
                ps: &[f64],
                target_ak: &[f64],
                target_bk: &[f64],
            ) -> Result<Vec<$T>> {
                fullpos_vertical::hybrid_pressure_ppq::<$T>(
                    values, ncol, nlev, ak, bk, ps, target_ak, target_bk,
                )
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn hybrid_pressure_ppt_with_config(
                values: &[$T],
                ncol: usize,
                nlev: usize,
                ak: &[f64],
                bk: &[f64],
                ps: &[f64],
                target_ak: &[f64],
                target_bk: &[f64],
                constants: Option<&ThermodynamicConstants>,
                extrap: &PpExtrapConfig,
            ) -> Result<Vec<$T>> {
                fullpos_vertical::hybrid_pressure_ppt_with_config::<$T>(
                    values, ncol, nlev, ak, bk, ps, target_ak, target_bk, constants, extrap,
                )
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn hybrid_pressure_ppuv(
                u: &[$T],
                v: &[$T],
                ncol: usize,
                nlev: usize,
                ak: &[f64],
                bk: &[f64],
                ps: &[f64],
                target_ak: &[f64],
                target_bk: &[f64],
            ) -> Result<(Vec<$T>, Vec<$T>)> {
                fullpos_vertical::hybrid_pressure_ppuv::<$T>(
                    u, v, ncol, nlev, ak, bk, ps, target_ak, target_bk,
                )
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn mass_streamfunction_hybrid(
                wind: &[$T],
                n_outer: usize,
                nlev: usize,
                hmap: &MsfHorizontalMap,
                ak: &[f64],
                bk: &[f64],
                ps: &[f64],
                target_pressures_pa: &[f64],
                below_surface: BelowSurfacePolicy,
                skipna: bool,
                barotropic_wind: Option<&[f64]>,
                constants: &ThermodynamicConstants,
            ) -> Result<Vec<f64>> {
                fullpos_vertical::mass_streamfunction_hybrid::<$T>(
                    wind,
                    n_outer,
                    nlev,
                    hmap,
                    ak,
                    bk,
                    ps,
                    target_pressures_pa,
                    below_surface,
                    skipna,
                    barotropic_wind,
                    constants,
                )
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn ocean_conservative_remap_depth_strided(
                values: &[$T],
                n_outer: usize,
                nlev: usize,
                n_inner: usize,
                src_edges: StridedLayout<'_, $T>,
                dst_edges: StridedLayout<'_, $T>,
                nout: usize,
                bottom_depth: Option<SurfaceLayout<'_, $T>>,
                positive_down: Option<bool>,
            ) -> Result<Vec<$T>> {
                fullpos_vertical::ocean_conservative_remap_depth_strided::<$T>(
                    values,
                    n_outer,
                    nlev,
                    n_inner,
                    src_edges,
                    dst_edges,
                    nout,
                    bottom_depth,
                    positive_down,
                )
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn ocean_potential_density_typed(
                temperature: &[$T],
                salinity: &[$T],
                pressure_dbar: Option<&[$T]>,
                p_ref_dbar: f64,
                eos: OceanEos,
                anomaly: bool,
            ) -> Result<Vec<$T>> {
                fullpos_vertical::ocean_potential_density_typed::<$T>(
                    temperature,
                    salinity,
                    pressure_dbar,
                    p_ref_dbar,
                    eos,
                    anomaly,
                )
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn ocean_sigma_to_depth_strided(
                s_levels: &[$T],
                bathymetry: SurfaceLayout<'_, $T>,
                ssh: Option<SurfaceLayout<'_, $T>>,
                n_outer: usize,
                n_inner: usize,
                cs: Option<&[$T]>,
                hc: f64,
                vtransform: u8,
                positive_down: bool,
            ) -> Result<Vec<$T>> {
                fullpos_vertical::ocean_sigma_to_depth_strided::<$T>(
                    s_levels,
                    bathymetry,
                    ssh,
                    n_outer,
                    n_inner,
                    cs,
                    hc,
                    vtransform,
                    positive_down,
                )
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn ocean_vertical_interp_depth_strided(
                values: &[$T],
                n_outer: usize,
                nlev: usize,
                n_inner: usize,
                src_z: StridedLayout<'_, $T>,
                dst_z: StridedLayout<'_, $T>,
                nout: usize,
                method: OceanDepthMethod,
                extrapolate: OceanExtrapolateMode,
                bottom_depth: Option<SurfaceLayout<'_, $T>>,
                positive_down: Option<bool>,
            ) -> Result<Vec<$T>> {
                fullpos_vertical::ocean_vertical_interp_depth_strided::<$T>(
                    values,
                    n_outer,
                    nlev,
                    n_inner,
                    src_z,
                    dst_z,
                    nout,
                    method,
                    extrapolate,
                    bottom_depth,
                    positive_down,
                )
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn ocean_vertical_interp_isopycnal_strided(
                values: StridedLayout<'_, $T>,
                density: StridedLayout<'_, $T>,
                n_outer: usize,
                nlev: usize,
                n_inner: usize,
                target_sigma: StridedLayout<'_, $T>,
                nout: usize,
                method: OceanDepthMethod,
                inversion_mode: IsopycnalInversionMode,
                extrapolate: OceanExtrapolateMode,
            ) -> Result<Vec<$T>> {
                fullpos_vertical::ocean_vertical_interp_isopycnal_strided::<$T>(
                    values,
                    density,
                    n_outer,
                    nlev,
                    n_inner,
                    target_sigma,
                    nout,
                    method,
                    inversion_mode,
                    extrapolate,
                )
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn ocean_vertical_interp_sigma_strided(
                values: &[$T],
                n_outer: usize,
                nlev: usize,
                n_inner: usize,
                src_z: StridedLayout<'_, $T>,
                s_levels: &[$T],
                bathymetry: SurfaceLayout<'_, $T>,
                ssh: Option<SurfaceLayout<'_, $T>>,
                cs: Option<&[$T]>,
                hc: f64,
                vtransform: u8,
                method: OceanDepthMethod,
                conservative: bool,
                extrapolate: OceanExtrapolateMode,
                positive_down: Option<bool>,
            ) -> Result<Vec<$T>> {
                fullpos_vertical::ocean_vertical_interp_sigma_strided::<$T>(
                    values,
                    n_outer,
                    nlev,
                    n_inner,
                    src_z,
                    s_levels,
                    bathymetry,
                    ssh,
                    cs,
                    hc,
                    vtransform,
                    method,
                    conservative,
                    extrapolate,
                    positive_down,
                )
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn ppthpw_hybrid_with_config(
                temperature: &[$T],
                qv: &[$T],
                ql: Option<&[$T]>,
                qi: Option<&[$T]>,
                ncol: usize,
                nlev: usize,
                ak: &[f64],
                bk: &[f64],
                ps: &[f64],
                lneige: bool,
                nbiter: usize,
                config: &PpThpwConfig,
                constants: Option<&ThermodynamicConstants>,
            ) -> Result<Vec<$T>> {
                fullpos_vertical::ppthpw_hybrid_with_config::<$T>(
                    temperature,
                    qv,
                    ql,
                    qi,
                    ncol,
                    nlev,
                    ak,
                    bk,
                    ps,
                    lneige,
                    nbiter,
                    config,
                    constants,
                )
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn ppthpw_with_config(
                temperature: &[$T],
                qv: &[$T],
                ql: Option<&[$T]>,
                qi: Option<&[$T]>,
                pressure: &[f64],
                ncol: usize,
                nlev: usize,
                pressure_is_1d: bool,
                lneige: bool,
                nbiter: usize,
                config: &PpThpwConfig,
                constants: Option<&ThermodynamicConstants>,
            ) -> Result<Vec<$T>> {
                fullpos_vertical::ppthpw_with_config::<$T>(
                    temperature,
                    qv,
                    ql,
                    qi,
                    pressure,
                    ncol,
                    nlev,
                    pressure_is_1d,
                    lneige,
                    nbiter,
                    config,
                    constants,
                )
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn pressure_pp2dint(
                values: &[$T],
                ncol: usize,
                nlev: usize,
                ak: &[f64],
                bk: &[f64],
                ps: &[f64],
                levels: &[f64],
                log_pressure: bool,
            ) -> Result<Vec<$T>> {
                fullpos_vertical::pressure_pp2dint::<$T>(
                    values,
                    ncol,
                    nlev,
                    ak,
                    bk,
                    ps,
                    levels,
                    log_pressure,
                )
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn pressure_ppgeop_with_config(
                temperature: &[$T],
                specific_humidity: Option<&[$T]>,
                ncol: usize,
                nlev: usize,
                ak: &[f64],
                bk: &[f64],
                ps: &[f64],
                orography_geopotential: &[f64],
                levels: &[f64],
                return_height: bool,
                constants: Option<&ThermodynamicConstants>,
                extrap: &PpExtrapConfig,
            ) -> Result<Vec<$T>> {
                fullpos_vertical::pressure_ppgeop_with_config::<$T>(
                    temperature,
                    specific_humidity,
                    ncol,
                    nlev,
                    ak,
                    bk,
                    ps,
                    orography_geopotential,
                    levels,
                    return_height,
                    constants,
                    extrap,
                )
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn pressure_ppq(
                values: &[$T],
                ncol: usize,
                nlev: usize,
                ak: &[f64],
                bk: &[f64],
                ps: &[f64],
                levels: &[f64],
            ) -> Result<Vec<$T>> {
                fullpos_vertical::pressure_ppq::<$T>(values, ncol, nlev, ak, bk, ps, levels)
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn pressure_ppt_with_config(
                values: &[$T],
                ncol: usize,
                nlev: usize,
                ak: &[f64],
                bk: &[f64],
                ps: &[f64],
                levels: &[f64],
                constants: Option<&ThermodynamicConstants>,
                extrap: &PpExtrapConfig,
            ) -> Result<Vec<$T>> {
                fullpos_vertical::pressure_ppt_with_config::<$T>(
                    values, ncol, nlev, ak, bk, ps, levels, constants, extrap,
                )
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn pressure_ppuv(
                u: &[$T],
                v: &[$T],
                ncol: usize,
                nlev: usize,
                ak: &[f64],
                bk: &[f64],
                ps: &[f64],
                levels: &[f64],
            ) -> Result<(Vec<$T>, Vec<$T>)> {
                fullpos_vertical::pressure_ppuv::<$T>(u, v, ncol, nlev, ak, bk, ps, levels)
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn pressure_ppvvel(
                vvel: &[$T],
                ncol: usize,
                nlev: usize,
                ak: &[f64],
                bk: &[f64],
                ps: &[f64],
                levels: &[f64],
                omega_over_p: bool,
            ) -> Result<Vec<$T>> {
                fullpos_vertical::pressure_ppvvel::<$T>(
                    vvel,
                    ncol,
                    nlev,
                    ak,
                    bk,
                    ps,
                    levels,
                    omega_over_p,
                )
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn sl3d_interpolate_hybrid_into_with_options(
                data: &[$T],
                nbatch: usize,
                nlev: usize,
                grid: &Sl3dHorizontalGrid,
                ak: &[f64],
                bk: &[f64],
                sp: &[$T],
                sp_shared: bool,
                target_lats_rad: &[f64],
                target_lons_rad: &[f64],
                target_levels: &[f64],
                method: Sl3dMethod,
                stencil: Sl3dStencil,
                log_p: bool,
                bounds: Sl3dBounds,
                comad: Sl3dComadWeights<'_>,
                opts: Sl3dApplyOptions<'_>,
                out: &mut [$T],
            ) -> Result<()> {
                fullpos_vertical::sl3d_interpolate_hybrid_into_with_options::<$T>(
                    data,
                    nbatch,
                    nlev,
                    grid,
                    ak,
                    bk,
                    sp,
                    sp_shared,
                    target_lats_rad,
                    target_lons_rad,
                    target_levels,
                    method,
                    stencil,
                    log_p,
                    bounds,
                    comad,
                    opts,
                    out,
                )
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn sl3d_interpolate_hybrid_many_into_with_options(
                fields: &[&[$T]],
                nlev: usize,
                grid: &Sl3dHorizontalGrid,
                ak: &[f64],
                bk: &[f64],
                sp: &[$T],
                target_lats_rad: &[f64],
                target_lons_rad: &[f64],
                target_levels: &[f64],
                method: Sl3dMethod,
                stencil: Sl3dStencil,
                log_p: bool,
                bounds: Sl3dBounds,
                comad: Sl3dComadWeights<'_>,
                opts: Sl3dApplyOptions<'_>,
                out_slices: &mut [&mut [$T]],
            ) -> Result<()> {
                fullpos_vertical::sl3d_interpolate_hybrid_many_into_with_options::<$T>(
                    fields,
                    nlev,
                    grid,
                    ak,
                    bk,
                    sp,
                    target_lats_rad,
                    target_lons_rad,
                    target_levels,
                    method,
                    stencil,
                    log_p,
                    bounds,
                    comad,
                    opts,
                    out_slices,
                )
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn sl3d_interpolate_hybrid_many_with_options(
                fields: &[&[$T]],
                nlev: usize,
                grid: &Sl3dHorizontalGrid,
                ak: &[f64],
                bk: &[f64],
                sp: &[$T],
                target_lats_rad: &[f64],
                target_lons_rad: &[f64],
                target_levels: &[f64],
                method: Sl3dMethod,
                stencil: Sl3dStencil,
                log_p: bool,
                bounds: Sl3dBounds,
                comad: Sl3dComadWeights<'_>,
                opts: Sl3dApplyOptions<'_>,
            ) -> Result<Vec<Vec<$T>>> {
                fullpos_vertical::sl3d_interpolate_hybrid_many_with_options::<$T>(
                    fields,
                    nlev,
                    grid,
                    ak,
                    bk,
                    sp,
                    target_lats_rad,
                    target_lons_rad,
                    target_levels,
                    method,
                    stencil,
                    log_p,
                    bounds,
                    comad,
                    opts,
                )
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn sl3d_interpolate_hybrid_with_options(
                data: &[$T],
                nbatch: usize,
                nlev: usize,
                grid: &Sl3dHorizontalGrid,
                ak: &[f64],
                bk: &[f64],
                sp: &[$T],
                sp_shared: bool,
                target_lats_rad: &[f64],
                target_lons_rad: &[f64],
                target_levels: &[f64],
                method: Sl3dMethod,
                stencil: Sl3dStencil,
                log_p: bool,
                bounds: Sl3dBounds,
                comad: Sl3dComadWeights<'_>,
                opts: Sl3dApplyOptions<'_>,
            ) -> Result<Vec<$T>> {
                fullpos_vertical::sl3d_interpolate_hybrid_with_options::<$T>(
                    data,
                    nbatch,
                    nlev,
                    grid,
                    ak,
                    bk,
                    sp,
                    sp_shared,
                    target_lats_rad,
                    target_lons_rad,
                    target_levels,
                    method,
                    stencil,
                    log_p,
                    bounds,
                    comad,
                    opts,
                )
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn sl3d_interpolate_pressure_into_with_options(
                data: &[$T],
                nbatch: usize,
                grid: &Sl3dHorizontalGrid,
                levels: &[f64],
                target_lats_rad: &[f64],
                target_lons_rad: &[f64],
                target_levels: &[f64],
                method: Sl3dMethod,
                stencil: Sl3dStencil,
                log_p: bool,
                bounds: Sl3dBounds,
                comad: Sl3dComadWeights<'_>,
                opts: Sl3dApplyOptions<'_>,
                out: &mut [$T],
            ) -> Result<()> {
                fullpos_vertical::sl3d_interpolate_pressure_into_with_options::<$T>(
                    data,
                    nbatch,
                    grid,
                    levels,
                    target_lats_rad,
                    target_lons_rad,
                    target_levels,
                    method,
                    stencil,
                    log_p,
                    bounds,
                    comad,
                    opts,
                    out,
                )
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn sl3d_interpolate_pressure_many_into_with_options(
                fields: &[&[$T]],
                grid: &Sl3dHorizontalGrid,
                levels: &[f64],
                target_lats_rad: &[f64],
                target_lons_rad: &[f64],
                target_levels: &[f64],
                method: Sl3dMethod,
                stencil: Sl3dStencil,
                log_p: bool,
                bounds: Sl3dBounds,
                comad: Sl3dComadWeights<'_>,
                opts: Sl3dApplyOptions<'_>,
                out_slices: &mut [&mut [$T]],
            ) -> Result<()> {
                fullpos_vertical::sl3d_interpolate_pressure_many_into_with_options::<$T>(
                    fields,
                    grid,
                    levels,
                    target_lats_rad,
                    target_lons_rad,
                    target_levels,
                    method,
                    stencil,
                    log_p,
                    bounds,
                    comad,
                    opts,
                    out_slices,
                )
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn sl3d_interpolate_pressure_many_with_options(
                fields: &[&[$T]],
                grid: &Sl3dHorizontalGrid,
                levels: &[f64],
                target_lats_rad: &[f64],
                target_lons_rad: &[f64],
                target_levels: &[f64],
                method: Sl3dMethod,
                stencil: Sl3dStencil,
                log_p: bool,
                bounds: Sl3dBounds,
                comad: Sl3dComadWeights<'_>,
                opts: Sl3dApplyOptions<'_>,
            ) -> Result<Vec<Vec<$T>>> {
                fullpos_vertical::sl3d_interpolate_pressure_many_with_options::<$T>(
                    fields,
                    grid,
                    levels,
                    target_lats_rad,
                    target_lons_rad,
                    target_levels,
                    method,
                    stencil,
                    log_p,
                    bounds,
                    comad,
                    opts,
                )
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn sl3d_interpolate_pressure_with_options(
                data: &[$T],
                nbatch: usize,
                grid: &Sl3dHorizontalGrid,
                levels: &[f64],
                target_lats_rad: &[f64],
                target_lons_rad: &[f64],
                target_levels: &[f64],
                method: Sl3dMethod,
                stencil: Sl3dStencil,
                log_p: bool,
                bounds: Sl3dBounds,
                comad: Sl3dComadWeights<'_>,
                opts: Sl3dApplyOptions<'_>,
            ) -> Result<Vec<$T>> {
                fullpos_vertical::sl3d_interpolate_pressure_with_options::<$T>(
                    data,
                    nbatch,
                    grid,
                    levels,
                    target_lats_rad,
                    target_lons_rad,
                    target_levels,
                    method,
                    stencil,
                    log_p,
                    bounds,
                    comad,
                    opts,
                )
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn sl3d_plan_apply_batch_into_with_options(
                plan: &Sl3dPlan,
                data: &[$T],
                nbatch: usize,
                out: &mut [$T],
                opts: Sl3dApplyOptions<'_>,
            ) -> Result<()> {
                plan.apply_batch_into_with_options::<$T>(data, nbatch, out, opts)
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn mass_streamfunction_pressure_1d_f64p(
                wind: &[$T],
                n_outer: usize,
                nlev: usize,
                hmap: &MsfHorizontalMap,
                pressures: &[f64],
                is_full: bool,
                ps: Option<&[f64]>,
                target_pressures_pa: Option<&[f64]>,
                below_surface: BelowSurfacePolicy,
                skipna: bool,
                barotropic_wind: Option<&[f64]>,
                constants: &ThermodynamicConstants,
            ) -> Result<Vec<f64>> {
                fullpos_vertical::mass_streamfunction_pressure_1d::<$T, f64>(
                    wind,
                    n_outer,
                    nlev,
                    hmap,
                    pressures,
                    is_full,
                    ps,
                    target_pressures_pa,
                    below_surface,
                    skipna,
                    barotropic_wind,
                    constants,
                )
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn fpcica_with_config_and_bounds(
                temperature: &[$T],
                qv: &[$T],
                pressure: &[f64],
                ncol: usize,
                nlev: usize,
                pressure_is_1d: bool,
                cls: Option<(&[f64], &[f64], &[f64])>,
                cfg: &CapeConfig,
                constants: Option<&ThermodynamicConstants>,
                bounds: &CapeBounds,
            ) -> Result<CapeCinResult<$T>> {
                fullpos_vertical::fpcica_with_config_and_bounds::<$T>(
                    temperature,
                    qv,
                    pressure,
                    ncol,
                    nlev,
                    pressure_is_1d,
                    cls,
                    cfg,
                    constants,
                    bounds,
                )
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn fpcica_hybrid_with_config_and_bounds(
                temperature: &[$T],
                qv: &[$T],
                ncol: usize,
                nlev: usize,
                ak: &[f64],
                bk: &[f64],
                ps: &[f64],
                cls: Option<(&[f64], &[f64], &[f64])>,
                cfg: &CapeConfig,
                constants: Option<&ThermodynamicConstants>,
                bounds: &CapeBounds,
            ) -> Result<CapeCinResult<$T>> {
                fullpos_vertical::fpcica_hybrid_with_config_and_bounds::<$T>(
                    temperature,
                    qv,
                    ncol,
                    nlev,
                    ak,
                    bk,
                    ps,
                    cls,
                    cfg,
                    constants,
                    bounds,
                )
            }
        }
    };
}

impl_vertical_float!(f32);
impl_vertical_float!(f64);

/// Concrete `opt-level = 3` dispatch for `apache_pressure_interpolate`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn apache_pressure_interpolate<T: VerticalFloat>(
    ncol: usize,
    nlev: usize,
    nout: usize,
    t: &[T],
    u: &[T],
    v: &[T],
    q: &[T],
    ak: &[f64],
    bk: &[f64],
    ps: &[f64],
    targets: &[f64],
    target_ps: Option<&[f64]>,
    enable_lescale: bool,
) -> Result<ApacheResult<T>> {
    T::apache_pressure_interpolate_with_constants(
        ncol,
        nlev,
        nout,
        t,
        u,
        v,
        q,
        ak,
        bk,
        ps,
        targets,
        target_ps,
        enable_lescale,
        &ThermodynamicConstants::default(),
    )
}

/// Concrete `opt-level = 3` dispatch for `apache_pressure_interpolate_with_constants`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn apache_pressure_interpolate_with_constants<T: VerticalFloat>(
    ncol: usize,
    nlev: usize,
    nout: usize,
    t: &[T],
    u: &[T],
    v: &[T],
    q: &[T],
    ak: &[f64],
    bk: &[f64],
    ps: &[f64],
    targets: &[f64],
    target_ps: Option<&[f64]>,
    enable_lescale: bool,
    constants: &ThermodynamicConstants,
) -> Result<ApacheResult<T>> {
    T::apache_pressure_interpolate_with_constants(
        ncol,
        nlev,
        nout,
        t,
        u,
        v,
        q,
        ak,
        bk,
        ps,
        targets,
        target_ps,
        enable_lescale,
        constants,
    )
}

/// Concrete `opt-level = 3` dispatch for `apache_remap_927_strided`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn apache_remap_927_strided<T: VerticalFloat>(
    n_outer: usize,
    nlev: usize,
    n_inner: usize,
    nout: usize,
    t: &[T],
    u: Option<&[T]>,
    v: Option<&[T]>,
    q: Option<&[T]>,
    tracers: &[&[T]],
    ak: &[f64],
    bk: &[f64],
    ps: &[f64],
    target: ApacheTarget<'_>,
    target_ps: Option<&[f64]>,
    source_orography: Option<&[f64]>,
    target_orography: Option<&[f64]>,
    pts1: Option<&[f64]>,
    pts2: Option<&[f64]>,
    config: ApacheConfig,
) -> Result<Apache927Result<T>> {
    T::apache_remap_927_strided_with_constants(
        n_outer,
        nlev,
        n_inner,
        nout,
        t,
        u,
        v,
        q,
        tracers,
        ak,
        bk,
        ps,
        target,
        target_ps,
        source_orography,
        target_orography,
        pts1,
        pts2,
        config,
        &ThermodynamicConstants::default(),
    )
}

/// Concrete `opt-level = 3` dispatch for `apache_remap_927_strided_with_constants`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn apache_remap_927_strided_with_constants<T: VerticalFloat>(
    n_outer: usize,
    nlev: usize,
    n_inner: usize,
    nout: usize,
    t: &[T],
    u: Option<&[T]>,
    v: Option<&[T]>,
    q: Option<&[T]>,
    tracers: &[&[T]],
    ak: &[f64],
    bk: &[f64],
    ps: &[f64],
    target: ApacheTarget<'_>,
    target_ps: Option<&[f64]>,
    source_orography: Option<&[f64]>,
    target_orography: Option<&[f64]>,
    pts1: Option<&[f64]>,
    pts2: Option<&[f64]>,
    config: ApacheConfig,
    constants: &ThermodynamicConstants,
) -> Result<Apache927Result<T>> {
    T::apache_remap_927_strided_with_constants(
        n_outer,
        nlev,
        n_inner,
        nout,
        t,
        u,
        v,
        q,
        tracers,
        ak,
        bk,
        ps,
        target,
        target_ps,
        source_orography,
        target_orography,
        pts1,
        pts2,
        config,
        constants,
    )
}

/// Concrete `opt-level = 3` dispatch for `apply_qm_limiter`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn apply_qm_limiter<T: VerticalFloat>(
    pxf: &[T],
    zmin: &[T],
    zmax: &[T],
    vetah: Option<&[f64]>,
    nlev: usize,
    ncol: usize,
    conserve_vertical: bool,
) -> Result<Vec<T>> {
    T::apply_qm_limiter(pxf, zmin, zmax, vetah, nlev, ncol, conserve_vertical)
}

/// Concrete `opt-level = 3` dispatch for `cap_saturation_humidity`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn cap_saturation_humidity<T: VerticalFloat>(
    temperature: &[T],
    specific_humidity: &[T],
    pressure: &[f64],
    ncol: usize,
    nlev: usize,
    pressure_is_1d: bool,
) -> Result<Vec<T>> {
    T::cap_saturation_humidity_with_constants(
        temperature,
        specific_humidity,
        pressure,
        ncol,
        nlev,
        pressure_is_1d,
        &ThermodynamicConstants::default(),
    )
}

/// Concrete `opt-level = 3` dispatch for `cap_saturation_humidity_hybrid`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn cap_saturation_humidity_hybrid<T: VerticalFloat>(
    temperature: &[T],
    specific_humidity: &[T],
    ncol: usize,
    nlev: usize,
    ak: &[f64],
    bk: &[f64],
    ps: &[f64],
) -> Result<Vec<T>> {
    T::cap_saturation_humidity_hybrid_with_constants(
        temperature,
        specific_humidity,
        ncol,
        nlev,
        ak,
        bk,
        ps,
        &ThermodynamicConstants::default(),
    )
}

/// Concrete `opt-level = 3` dispatch for `cap_saturation_humidity_hybrid_with_constants`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn cap_saturation_humidity_hybrid_with_constants<T: VerticalFloat>(
    temperature: &[T],
    specific_humidity: &[T],
    ncol: usize,
    nlev: usize,
    ak: &[f64],
    bk: &[f64],
    ps: &[f64],
    constants: &ThermodynamicConstants,
) -> Result<Vec<T>> {
    T::cap_saturation_humidity_hybrid_with_constants(
        temperature,
        specific_humidity,
        ncol,
        nlev,
        ak,
        bk,
        ps,
        constants,
    )
}

/// Concrete `opt-level = 3` dispatch for `cap_saturation_humidity_with_constants`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn cap_saturation_humidity_with_constants<T: VerticalFloat>(
    temperature: &[T],
    specific_humidity: &[T],
    pressure: &[f64],
    ncol: usize,
    nlev: usize,
    pressure_is_1d: bool,
    constants: &ThermodynamicConstants,
) -> Result<Vec<T>> {
    T::cap_saturation_humidity_with_constants(
        temperature,
        specific_humidity,
        pressure,
        ncol,
        nlev,
        pressure_is_1d,
        constants,
    )
}

/// Concrete `opt-level = 3` dispatch for `column_pressure_pp2dint`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn column_pressure_pp2dint<T: VerticalFloat>(
    values: &[T],
    ncol: usize,
    nlev: usize,
    nout: usize,
    ak: &[f64],
    bk: &[f64],
    ps: &[f64],
    targets: &[f64],
    log_pressure: bool,
) -> Result<Vec<T>> {
    T::column_pressure_pp2dint(values, ncol, nlev, nout, ak, bk, ps, targets, log_pressure)
}

/// Concrete `opt-level = 3` dispatch for `column_pressure_ppgeop_with_config`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn column_pressure_ppgeop_with_config<T: VerticalFloat>(
    temperature: &[T],
    specific_humidity: Option<&[T]>,
    ncol: usize,
    nlev: usize,
    nout: usize,
    ak: &[f64],
    bk: &[f64],
    ps: &[f64],
    orography_geopotential: &[f64],
    targets: &[f64],
    return_height: bool,
    constants: Option<&ThermodynamicConstants>,
    extrap: &PpExtrapConfig,
) -> Result<Vec<T>> {
    T::column_pressure_ppgeop_with_config(
        temperature,
        specific_humidity,
        ncol,
        nlev,
        nout,
        ak,
        bk,
        ps,
        orography_geopotential,
        targets,
        return_height,
        constants,
        extrap,
    )
}

/// Concrete `opt-level = 3` dispatch for `column_pressure_ppq`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn column_pressure_ppq<T: VerticalFloat>(
    values: &[T],
    ncol: usize,
    nlev: usize,
    nout: usize,
    ak: &[f64],
    bk: &[f64],
    ps: &[f64],
    targets: &[f64],
) -> Result<Vec<T>> {
    T::column_pressure_ppq(values, ncol, nlev, nout, ak, bk, ps, targets)
}

/// Concrete `opt-level = 3` dispatch for `column_pressure_ppt_with_config`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn column_pressure_ppt_with_config<T: VerticalFloat>(
    values: &[T],
    ncol: usize,
    nlev: usize,
    nout: usize,
    ak: &[f64],
    bk: &[f64],
    ps: &[f64],
    targets: &[f64],
    constants: Option<&ThermodynamicConstants>,
    extrap: &PpExtrapConfig,
) -> Result<Vec<T>> {
    T::column_pressure_ppt_with_config(
        values, ncol, nlev, nout, ak, bk, ps, targets, constants, extrap,
    )
}

/// Concrete `opt-level = 3` dispatch for `column_pressure_ppuv`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn column_pressure_ppuv<T: VerticalFloat>(
    u: &[T],
    v: &[T],
    ncol: usize,
    nlev: usize,
    nout: usize,
    ak: &[f64],
    bk: &[f64],
    ps: &[f64],
    targets: &[f64],
) -> Result<(Vec<T>, Vec<T>)> {
    T::column_pressure_ppuv(u, v, ncol, nlev, nout, ak, bk, ps, targets)
}

/// Concrete `opt-level = 3` dispatch for `column_pressure_ppvvel`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn column_pressure_ppvvel<T: VerticalFloat>(
    vvel: &[T],
    ncol: usize,
    nlev: usize,
    nout: usize,
    ak: &[f64],
    bk: &[f64],
    ps: &[f64],
    targets: &[f64],
    omega_over_p: bool,
) -> Result<Vec<T>> {
    T::column_pressure_ppvvel(vvel, ncol, nlev, nout, ak, bk, ps, targets, omega_over_p)
}

/// Concrete `opt-level = 3` dispatch for `conservative_remap_hybrid_to_hybrid_strided`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn conservative_remap_hybrid_to_hybrid_strided<T: VerticalFloat>(
    values: &[T],
    n_outer: usize,
    nlev: usize,
    n_inner: usize,
    ak_src: &[f64],
    bk_src: &[f64],
    ps_src: &[f64],
    ak_tgt: &[f64],
    bk_tgt: &[f64],
    ps_tgt: Option<&[f64]>,
    config: ConservativeRemapConfig,
) -> Result<Vec<T>> {
    T::conservative_remap_hybrid_to_hybrid_strided(
        values, n_outer, nlev, n_inner, ak_src, bk_src, ps_src, ak_tgt, bk_tgt, ps_tgt, config,
    )
}

/// Concrete `opt-level = 3` dispatch for `convert_vertical_velocity`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn convert_vertical_velocity<T: VerticalFloat>(
    vvel: &[T],
    temperature: &[T],
    specific_humidity: Option<&[T]>,
    pressure: &[f64],
    ncol: usize,
    nlev: usize,
    pressure_is_1d: bool,
    to_geometric_w: bool,
) -> Result<Vec<T>> {
    T::convert_vertical_velocity_with_constants(
        vvel,
        temperature,
        specific_humidity,
        pressure,
        ncol,
        nlev,
        pressure_is_1d,
        to_geometric_w,
        &ThermodynamicConstants::default(),
    )
}

/// Concrete `opt-level = 3` dispatch for `convert_vertical_velocity_hybrid`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn convert_vertical_velocity_hybrid<T: VerticalFloat>(
    vvel: &[T],
    temperature: &[T],
    specific_humidity: Option<&[T]>,
    ncol: usize,
    nlev: usize,
    ak: &[f64],
    bk: &[f64],
    ps: &[f64],
    to_geometric_w: bool,
) -> Result<Vec<T>> {
    T::convert_vertical_velocity_hybrid_with_constants(
        vvel,
        temperature,
        specific_humidity,
        ncol,
        nlev,
        ak,
        bk,
        ps,
        to_geometric_w,
        &ThermodynamicConstants::default(),
    )
}

/// Concrete `opt-level = 3` dispatch for `convert_vertical_velocity_hybrid_with_constants`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn convert_vertical_velocity_hybrid_with_constants<T: VerticalFloat>(
    vvel: &[T],
    temperature: &[T],
    specific_humidity: Option<&[T]>,
    ncol: usize,
    nlev: usize,
    ak: &[f64],
    bk: &[f64],
    ps: &[f64],
    to_geometric_w: bool,
    constants: &ThermodynamicConstants,
) -> Result<Vec<T>> {
    T::convert_vertical_velocity_hybrid_with_constants(
        vvel,
        temperature,
        specific_humidity,
        ncol,
        nlev,
        ak,
        bk,
        ps,
        to_geometric_w,
        constants,
    )
}

/// Concrete `opt-level = 3` dispatch for `convert_vertical_velocity_with_constants`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn convert_vertical_velocity_with_constants<T: VerticalFloat>(
    vvel: &[T],
    temperature: &[T],
    specific_humidity: Option<&[T]>,
    pressure: &[f64],
    ncol: usize,
    nlev: usize,
    pressure_is_1d: bool,
    to_geometric_w: bool,
    constants: &ThermodynamicConstants,
) -> Result<Vec<T>> {
    T::convert_vertical_velocity_with_constants(
        vvel,
        temperature,
        specific_humidity,
        pressure,
        ncol,
        nlev,
        pressure_is_1d,
        to_geometric_w,
        constants,
    )
}

/// Concrete `opt-level = 3` dispatch for `ctvtot`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn ctvtot<T: VerticalFloat>(
    temperature: &[T],
    specific_humidity: &[T],
    to_virtual: bool,
) -> Result<Vec<T>> {
    T::ctvtot_with_constants(
        temperature,
        specific_humidity,
        to_virtual,
        &ThermodynamicConstants::default(),
    )
}

/// Concrete `opt-level = 3` dispatch for `ctvtot_with_constants`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn ctvtot_with_constants<T: VerticalFloat>(
    temperature: &[T],
    specific_humidity: &[T],
    to_virtual: bool,
    constants: &ThermodynamicConstants,
) -> Result<Vec<T>> {
    T::ctvtot_with_constants(temperature, specific_humidity, to_virtual, constants)
}

/// Concrete `opt-level = 3` dispatch for `diagnose_cloud_base_hybrid`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn diagnose_cloud_base_hybrid<T: VerticalFloat>(
    cloud_cover: StridedLayout<'_, T>,
    ak: &[f64],
    bk: &[f64],
    surface_pressure: SurfaceLayout<'_, T>,
    temperature: Option<StridedLayout<'_, T>>,
    specific_humidity: Option<StridedLayout<'_, T>>,
    z_sfc: Option<SurfaceLayout<'_, T>>,
    n_outer: usize,
    nlev: usize,
    n_inner: usize,
    base_threshold: f64,
    ceiling_threshold: f64,
    lcl_fallback: bool,
    interpolate: bool,
) -> Result<CloudBaseResult<T>> {
    T::diagnose_cloud_base_hybrid_with_constants(
        cloud_cover,
        ak,
        bk,
        surface_pressure,
        temperature,
        specific_humidity,
        z_sfc,
        n_outer,
        nlev,
        n_inner,
        base_threshold,
        ceiling_threshold,
        lcl_fallback,
        interpolate,
        &ThermodynamicConstants::default(),
    )
}

/// Concrete `opt-level = 3` dispatch for `diagnose_cloud_base_hybrid_with_constants`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn diagnose_cloud_base_hybrid_with_constants<T: VerticalFloat>(
    cloud_cover: StridedLayout<'_, T>,
    ak: &[f64],
    bk: &[f64],
    surface_pressure: SurfaceLayout<'_, T>,
    temperature: Option<StridedLayout<'_, T>>,
    specific_humidity: Option<StridedLayout<'_, T>>,
    z_sfc: Option<SurfaceLayout<'_, T>>,
    n_outer: usize,
    nlev: usize,
    n_inner: usize,
    base_threshold: f64,
    ceiling_threshold: f64,
    lcl_fallback: bool,
    interpolate: bool,
    constants: &ThermodynamicConstants,
) -> Result<CloudBaseResult<T>> {
    T::diagnose_cloud_base_hybrid_with_constants(
        cloud_cover,
        ak,
        bk,
        surface_pressure,
        temperature,
        specific_humidity,
        z_sfc,
        n_outer,
        nlev,
        n_inner,
        base_threshold,
        ceiling_threshold,
        lcl_fallback,
        interpolate,
        constants,
    )
}

/// Concrete `opt-level = 3` dispatch for `diagnose_cloud_base_pressure`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn diagnose_cloud_base_pressure<T: VerticalFloat>(
    cloud_cover: StridedLayout<'_, T>,
    pressure: Option<StridedLayout<'_, T>>,
    height: Option<StridedLayout<'_, T>>,
    temperature: Option<StridedLayout<'_, T>>,
    specific_humidity: Option<StridedLayout<'_, T>>,
    z_sfc: Option<SurfaceLayout<'_, T>>,
    n_outer: usize,
    nlev: usize,
    n_inner: usize,
    base_threshold: f64,
    ceiling_threshold: f64,
    lcl_fallback: bool,
    interpolate: bool,
) -> Result<CloudBaseResult<T>> {
    T::diagnose_cloud_base_pressure_with_constants(
        cloud_cover,
        pressure,
        height,
        temperature,
        specific_humidity,
        z_sfc,
        n_outer,
        nlev,
        n_inner,
        base_threshold,
        ceiling_threshold,
        lcl_fallback,
        interpolate,
        &ThermodynamicConstants::default(),
    )
}

/// Concrete `opt-level = 3` dispatch for `diagnose_cloud_base_pressure_with_constants`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn diagnose_cloud_base_pressure_with_constants<T: VerticalFloat>(
    cloud_cover: StridedLayout<'_, T>,
    pressure: Option<StridedLayout<'_, T>>,
    height: Option<StridedLayout<'_, T>>,
    temperature: Option<StridedLayout<'_, T>>,
    specific_humidity: Option<StridedLayout<'_, T>>,
    z_sfc: Option<SurfaceLayout<'_, T>>,
    n_outer: usize,
    nlev: usize,
    n_inner: usize,
    base_threshold: f64,
    ceiling_threshold: f64,
    lcl_fallback: bool,
    interpolate: bool,
    constants: &ThermodynamicConstants,
) -> Result<CloudBaseResult<T>> {
    T::diagnose_cloud_base_pressure_with_constants(
        cloud_cover,
        pressure,
        height,
        temperature,
        specific_humidity,
        z_sfc,
        n_outer,
        nlev,
        n_inner,
        base_threshold,
        ceiling_threshold,
        lcl_fallback,
        interpolate,
        constants,
    )
}

/// Concrete `opt-level = 3` dispatch for `diagnose_freezing_level_hybrid`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn diagnose_freezing_level_hybrid<T: VerticalFloat>(
    temperature: StridedLayout<'_, T>,
    specific_humidity: Option<StridedLayout<'_, T>>,
    ak: &[f64],
    bk: &[f64],
    surface_pressure: SurfaceLayout<'_, T>,
    z_sfc: Option<SurfaceLayout<'_, T>>,
    n_outer: usize,
    nlev: usize,
    n_inner: usize,
    target_temp: f64,
    crossing_mode: FreezingCrossingMode,
    subfreezing_mode: SubfreezingMode,
) -> Result<FreezingLevelResult<T>> {
    T::diagnose_freezing_level_hybrid_with_constants(
        temperature,
        specific_humidity,
        ak,
        bk,
        surface_pressure,
        z_sfc,
        n_outer,
        nlev,
        n_inner,
        target_temp,
        crossing_mode,
        subfreezing_mode,
        &ThermodynamicConstants::default(),
    )
}

/// Concrete `opt-level = 3` dispatch for `diagnose_freezing_level_hybrid_with_constants`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn diagnose_freezing_level_hybrid_with_constants<T: VerticalFloat>(
    temperature: StridedLayout<'_, T>,
    specific_humidity: Option<StridedLayout<'_, T>>,
    ak: &[f64],
    bk: &[f64],
    surface_pressure: SurfaceLayout<'_, T>,
    z_sfc: Option<SurfaceLayout<'_, T>>,
    n_outer: usize,
    nlev: usize,
    n_inner: usize,
    target_temp: f64,
    crossing_mode: FreezingCrossingMode,
    subfreezing_mode: SubfreezingMode,
    constants: &ThermodynamicConstants,
) -> Result<FreezingLevelResult<T>> {
    T::diagnose_freezing_level_hybrid_with_constants(
        temperature,
        specific_humidity,
        ak,
        bk,
        surface_pressure,
        z_sfc,
        n_outer,
        nlev,
        n_inner,
        target_temp,
        crossing_mode,
        subfreezing_mode,
        constants,
    )
}

/// Concrete `opt-level = 3` dispatch for `diagnose_freezing_level_pressure`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn diagnose_freezing_level_pressure<T: VerticalFloat>(
    temperature: StridedLayout<'_, T>,
    pressure: StridedLayout<'_, T>,
    geopotential_height: Option<StridedLayout<'_, T>>,
    specific_humidity: Option<StridedLayout<'_, T>>,
    z_sfc: Option<SurfaceLayout<'_, T>>,
    n_outer: usize,
    nlev: usize,
    n_inner: usize,
    target_temp: f64,
    crossing_mode: FreezingCrossingMode,
    subfreezing_mode: SubfreezingMode,
) -> Result<FreezingLevelResult<T>> {
    T::diagnose_freezing_level_pressure_with_constants(
        temperature,
        pressure,
        geopotential_height,
        specific_humidity,
        z_sfc,
        n_outer,
        nlev,
        n_inner,
        target_temp,
        crossing_mode,
        subfreezing_mode,
        &ThermodynamicConstants::default(),
    )
}

/// Concrete `opt-level = 3` dispatch for `diagnose_freezing_level_pressure_with_constants`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn diagnose_freezing_level_pressure_with_constants<T: VerticalFloat>(
    temperature: StridedLayout<'_, T>,
    pressure: StridedLayout<'_, T>,
    geopotential_height: Option<StridedLayout<'_, T>>,
    specific_humidity: Option<StridedLayout<'_, T>>,
    z_sfc: Option<SurfaceLayout<'_, T>>,
    n_outer: usize,
    nlev: usize,
    n_inner: usize,
    target_temp: f64,
    crossing_mode: FreezingCrossingMode,
    subfreezing_mode: SubfreezingMode,
    constants: &ThermodynamicConstants,
) -> Result<FreezingLevelResult<T>> {
    T::diagnose_freezing_level_pressure_with_constants(
        temperature,
        pressure,
        geopotential_height,
        specific_humidity,
        z_sfc,
        n_outer,
        nlev,
        n_inner,
        target_temp,
        crossing_mode,
        subfreezing_mode,
        constants,
    )
}

/// Concrete `opt-level = 3` dispatch for `diagnose_geopotential_gradient_batch`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn diagnose_geopotential_gradient_batch<T: VerticalFloat>(
    ak: &[f64],
    bk: &[f64],
    ps: &[f64],
    prel: &[T],
    prem: &[T],
    t: &[T],
    tl: &[T],
    tm: &[T],
    orogl: &[T],
    orogm: &[T],
    q: Option<&[T]>,
    ql: Option<&[T]>,
    qm: Option<&[T]>,
    constants: &ThermodynamicConstants,
    hd_constants: &HybridDynamicsConstants,
) -> Result<GeopotentialGradientResult<T>> {
    T::diagnose_geopotential_gradient_batch(
        ak,
        bk,
        ps,
        prel,
        prem,
        t,
        tl,
        tm,
        orogl,
        orogm,
        q,
        ql,
        qm,
        constants,
        hd_constants,
    )
}

/// Concrete `opt-level = 3` dispatch for `diagnose_msl_with_config`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn diagnose_msl_with_config<T: VerticalFloat>(
    ps: &[T],
    orography_geopotential: &[T],
    t_star: &[T],
    t0: Option<&[T]>,
    bottom_level_pressure: Option<&[f64]>,
    qnh: bool,
    constants: Option<&ThermodynamicConstants>,
    extrap: &PpExtrapConfig,
) -> Result<Vec<T>> {
    T::diagnose_msl_with_config(
        ps,
        orography_geopotential,
        t_star,
        t0,
        bottom_level_pressure,
        qnh,
        constants,
        extrap,
    )
}

/// Concrete `opt-level = 3` dispatch for `diagnose_potential_vorticity`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn diagnose_potential_vorticity<T: VerticalFloat>(
    ncol: usize,
    nlev: usize,
    u: &[T],
    v: &[T],
    temperature: &[T],
    vorticity: &[T],
    tm: &[T],
    tl: &[T],
    spm: &[T],
    spl: &[T],
    kappa: &[T],
    ak: &[f64],
    bk: &[f64],
    ps: &[f64],
    coriolis: &[f64],
) -> Result<PotentialVorticityDiagnostics<T>> {
    T::diagnose_potential_vorticity_with_constants(
        ncol,
        nlev,
        u,
        v,
        temperature,
        vorticity,
        tm,
        tl,
        spm,
        spl,
        kappa,
        ak,
        bk,
        ps,
        coriolis,
        &ThermodynamicConstants::default(),
    )
}

/// Concrete `opt-level = 3` dispatch for `diagnose_potential_vorticity_with_constants`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn diagnose_potential_vorticity_with_constants<T: VerticalFloat>(
    ncol: usize,
    nlev: usize,
    u: &[T],
    v: &[T],
    temperature: &[T],
    vorticity: &[T],
    tm: &[T],
    tl: &[T],
    spm: &[T],
    spl: &[T],
    kappa: &[T],
    ak: &[f64],
    bk: &[f64],
    ps: &[f64],
    coriolis: &[f64],
    constants: &ThermodynamicConstants,
) -> Result<PotentialVorticityDiagnostics<T>> {
    T::diagnose_potential_vorticity_with_constants(
        ncol,
        nlev,
        u,
        v,
        temperature,
        vorticity,
        tm,
        tl,
        spm,
        spl,
        kappa,
        ak,
        bk,
        ps,
        coriolis,
        constants,
    )
}

/// Concrete `opt-level = 3` dispatch for `diagnose_precipitation_type_hybrid_with_thresholds`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn diagnose_precipitation_type_hybrid_with_thresholds<T: VerticalFloat>(
    temperature: StridedLayout<'_, T>,
    specific_humidity: Option<StridedLayout<'_, T>>,
    ak: &[f64],
    bk: &[f64],
    surface_pressure: SurfaceLayout<'_, T>,
    t_sfc: Option<SurfaceLayout<'_, T>>,
    precip: Option<SurfaceLayout<'_, T>>,
    n_outer: usize,
    nlev: usize,
    n_inner: usize,
    use_wet_bulb: bool,
    precip_threshold: f64,
    constants: Option<&ThermodynamicConstants>,
    thresholds: &PtypeThresholds,
) -> Result<Vec<i32>> {
    T::diagnose_precipitation_type_hybrid_with_thresholds(
        temperature,
        specific_humidity,
        ak,
        bk,
        surface_pressure,
        t_sfc,
        precip,
        n_outer,
        nlev,
        n_inner,
        use_wet_bulb,
        precip_threshold,
        constants,
        thresholds,
    )
}

/// Concrete `opt-level = 3` dispatch for `diagnose_precipitation_type_pressure_with_thresholds`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn diagnose_precipitation_type_pressure_with_thresholds<T: VerticalFloat>(
    temperature: StridedLayout<'_, T>,
    pressure: StridedLayout<'_, T>,
    specific_humidity: Option<StridedLayout<'_, T>>,
    t_sfc: Option<SurfaceLayout<'_, T>>,
    precip: Option<SurfaceLayout<'_, T>>,
    n_outer: usize,
    nlev: usize,
    n_inner: usize,
    use_wet_bulb: bool,
    precip_threshold: f64,
    constants: Option<&ThermodynamicConstants>,
    thresholds: &PtypeThresholds,
) -> Result<Vec<i32>> {
    T::diagnose_precipitation_type_pressure_with_thresholds(
        temperature,
        pressure,
        specific_humidity,
        t_sfc,
        precip,
        n_outer,
        nlev,
        n_inner,
        use_wet_bulb,
        precip_threshold,
        constants,
        thresholds,
    )
}

/// Concrete `opt-level = 3` dispatch for `diagnose_pressure_gradient_force_batch`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn diagnose_pressure_gradient_force_batch<T: VerticalFloat>(
    ak: &[f64],
    bk: &[f64],
    ps: &[f64],
    prel: &[T],
    prem: &[T],
    t: &[T],
    tl: &[T],
    tm: &[T],
    orogl: &[T],
    orogm: &[T],
    q: Option<&[T]>,
    ql: Option<&[T]>,
    qm: Option<&[T]>,
    constants: &ThermodynamicConstants,
    hd_constants: &HybridDynamicsConstants,
) -> Result<DiagnosedPressureGradientForce<T>> {
    T::diagnose_pressure_gradient_force_batch(
        ak,
        bk,
        ps,
        prel,
        prem,
        t,
        tl,
        tm,
        orogl,
        orogm,
        q,
        ql,
        qm,
        constants,
        hd_constants,
    )
}

/// Concrete `opt-level = 3` dispatch for `diagnose_srh_geopotential_with_bunkers`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn diagnose_srh_geopotential_with_bunkers<T: VerticalFloat>(
    u: &[T],
    v: &[T],
    geop_full: &[f64],
    orog: &[f64],
    presf: Option<&[f64]>,
    delp_neg: Option<&[f64]>,
    ncol: usize,
    nlev: usize,
    top_height_m: f64,
    mode: StormMotionMode,
    explicit_storm_u: Option<&[f64]>,
    explicit_storm_v: Option<&[f64]>,
    constants: Option<&ThermodynamicConstants>,
    bunkers: &BunkersConfig,
) -> Result<SrhResult<T>> {
    T::diagnose_srh_geopotential_with_bunkers(
        u,
        v,
        geop_full,
        orog,
        presf,
        delp_neg,
        ncol,
        nlev,
        top_height_m,
        mode,
        explicit_storm_u,
        explicit_storm_v,
        constants,
        bunkers,
    )
}

/// Concrete `opt-level = 3` dispatch for `diagnose_srh_hybrid_with_bunkers`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn diagnose_srh_hybrid_with_bunkers<T: VerticalFloat>(
    u: &[T],
    v: &[T],
    temperature: &[T],
    specific_humidity: Option<&[T]>,
    ncol: usize,
    nlev: usize,
    ak: &[f64],
    bk: &[f64],
    ps: &[f64],
    orog: &[f64],
    top_height_m: f64,
    mode: StormMotionMode,
    explicit_storm_u: Option<&[f64]>,
    explicit_storm_v: Option<&[f64]>,
    constants: Option<&ThermodynamicConstants>,
    bunkers: &BunkersConfig,
) -> Result<SrhResult<T>> {
    T::diagnose_srh_hybrid_with_bunkers(
        u,
        v,
        temperature,
        specific_humidity,
        ncol,
        nlev,
        ak,
        bk,
        ps,
        orog,
        top_height_m,
        mode,
        explicit_storm_u,
        explicit_storm_v,
        constants,
        bunkers,
    )
}

/// Concrete `opt-level = 3` dispatch for `diagnose_tropopause_hybrid_with_config`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn diagnose_tropopause_hybrid_with_config<T: VerticalFloat>(
    temperature: &[T],
    specific_humidity: Option<&[T]>,
    ncol: usize,
    nlev: usize,
    ak: &[f64],
    bk: &[f64],
    ps: &[f64],
    orography_geopotential: Option<&[f64]>,
    mode: u8,
    constants: Option<&ThermodynamicConstants>,
    config: &TropopauseConfig,
) -> Result<TropopauseResult<T>> {
    T::diagnose_tropopause_hybrid_with_config(
        temperature,
        specific_humidity,
        ncol,
        nlev,
        ak,
        bk,
        ps,
        orography_geopotential,
        mode,
        constants,
        config,
    )
}

/// Concrete `opt-level = 3` dispatch for `diagnose_tropopause_pressure_with_config`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn diagnose_tropopause_pressure_with_config<T: VerticalFloat>(
    temperature: &[T],
    specific_humidity: Option<&[T]>,
    pressure: &[f64],
    geopotential: Option<&[f64]>,
    ncol: usize,
    nlev: usize,
    pressure_is_1d: bool,
    mode: u8,
    constants: Option<&ThermodynamicConstants>,
    config: &TropopauseConfig,
) -> Result<TropopauseResult<T>> {
    T::diagnose_tropopause_pressure_with_config(
        temperature,
        specific_humidity,
        pressure,
        geopotential,
        ncol,
        nlev,
        pressure_is_1d,
        mode,
        constants,
        config,
    )
}

/// Concrete `opt-level = 3` dispatch for `diagnose_wind_gust_with_config`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn diagnose_wind_gust_with_config<T: VerticalFloat>(
    u10: &[T],
    v10: Option<&[T]>,
    u_star: Option<&[T]>,
    roughness_length: Option<&[T]>,
    obukhov_length: Option<&[T]>,
    t2m: Option<&[T]>,
    t_skin: Option<&[T]>,
    u850: Option<&[T]>,
    v850: Option<&[T]>,
    u950: Option<&[T]>,
    v950: Option<&[T]>,
    convective_precip: Option<&[T]>,
    config: &WindGustConfig,
    constants: Option<&ThermodynamicConstants>,
) -> Result<Vec<T>> {
    T::diagnose_wind_gust_with_config(
        u10,
        v10,
        u_star,
        roughness_length,
        obukhov_length,
        t2m,
        t_skin,
        u850,
        v850,
        u950,
        v950,
        convective_precip,
        config,
        constants,
    )
}

/// Concrete `opt-level = 3` dispatch for `fpcincape_with_config_and_bounds`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn fpcincape_with_config_and_bounds<T: VerticalFloat>(
    temperature: &[T],
    qv: &[T],
    pressure: &[f64],
    ncol: usize,
    nlev: usize,
    pressure_is_1d: bool,
    klevst: i32,
    cfg: &CapeConfig,
    constants: Option<&ThermodynamicConstants>,
    bounds: &CapeBounds,
) -> Result<CapeCinResult<T>> {
    T::fpcincape_with_config_and_bounds(
        temperature,
        qv,
        pressure,
        ncol,
        nlev,
        pressure_is_1d,
        klevst,
        cfg,
        constants,
        bounds,
    )
}

/// Concrete `opt-level = 3` dispatch for `fpps_terrain_ps_strided`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn fpps_terrain_ps_strided<T: VerticalFloat>(
    t: &[T],
    q: Option<&[T]>,
    n_outer: usize,
    nlev: usize,
    n_inner: usize,
    ak: &[f64],
    bk: &[f64],
    ps: &[f64],
    source_orography: &[f64],
    target_orography: &[f64],
) -> Result<Vec<f64>> {
    T::fpps_terrain_ps_strided_with_constants(
        t,
        q,
        n_outer,
        nlev,
        n_inner,
        ak,
        bk,
        ps,
        source_orography,
        target_orography,
        &ThermodynamicConstants::default(),
    )
}

/// Concrete `opt-level = 3` dispatch for `fpps_terrain_ps_strided_with_constants`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn fpps_terrain_ps_strided_with_constants<T: VerticalFloat>(
    t: &[T],
    q: Option<&[T]>,
    n_outer: usize,
    nlev: usize,
    n_inner: usize,
    ak: &[f64],
    bk: &[f64],
    ps: &[f64],
    source_orography: &[f64],
    target_orography: &[f64],
    constants: &ThermodynamicConstants,
) -> Result<Vec<f64>> {
    T::fpps_terrain_ps_strided_with_constants(
        t,
        q,
        n_outer,
        nlev,
        n_inner,
        ak,
        bk,
        ps,
        source_orography,
        target_orography,
        constants,
    )
}

/// Concrete `opt-level = 3` dispatch for `gpcty_batch_with_constants`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn gpcty_batch_with_constants<T: VerticalFloat>(
    ak: &[f64],
    bk: &[f64],
    ps: &[f64],
    u: &[T],
    v: &[T],
    div: &[T],
    prel: &[T],
    prem: &[T],
    pevt: Option<&[T]>,
    dphycty: Option<&[T]>,
    ldrubc: bool,
    hd_constants: &HybridDynamicsConstants,
) -> Result<GpctyResult<T>> {
    T::gpcty_batch_with_constants(
        ak,
        bk,
        ps,
        u,
        v,
        div,
        prel,
        prem,
        pevt,
        dphycty,
        ldrubc,
        hd_constants,
    )
}

/// Concrete `opt-level = 3` dispatch for `gpept`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn gpept<T: VerticalFloat>(
    temperature: &[T],
    pressure: &[f64],
    theta: Option<&[T]>,
    ncol: usize,
    nlev: usize,
    pressure_is_1d: bool,
    lneige: bool,
) -> Result<Vec<T>> {
    T::gpept_with_constants(
        temperature,
        pressure,
        theta,
        ncol,
        nlev,
        pressure_is_1d,
        lneige,
        &ThermodynamicConstants::default(),
    )
}

/// Concrete `opt-level = 3` dispatch for `gpept_hybrid`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn gpept_hybrid<T: VerticalFloat>(
    temperature: &[T],
    theta: Option<&[T]>,
    ncol: usize,
    nlev: usize,
    ak: &[f64],
    bk: &[f64],
    ps: &[f64],
    lneige: bool,
) -> Result<Vec<T>> {
    T::gpept_hybrid_with_constants(
        temperature,
        theta,
        ncol,
        nlev,
        ak,
        bk,
        ps,
        lneige,
        &ThermodynamicConstants::default(),
    )
}

/// Concrete `opt-level = 3` dispatch for `gpept_hybrid_with_constants`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn gpept_hybrid_with_constants<T: VerticalFloat>(
    temperature: &[T],
    theta: Option<&[T]>,
    ncol: usize,
    nlev: usize,
    ak: &[f64],
    bk: &[f64],
    ps: &[f64],
    lneige: bool,
    constants: &ThermodynamicConstants,
) -> Result<Vec<T>> {
    T::gpept_hybrid_with_constants(
        temperature,
        theta,
        ncol,
        nlev,
        ak,
        bk,
        ps,
        lneige,
        constants,
    )
}

/// Concrete `opt-level = 3` dispatch for `gpept_with_constants`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn gpept_with_constants<T: VerticalFloat>(
    temperature: &[T],
    pressure: &[f64],
    theta: Option<&[T]>,
    ncol: usize,
    nlev: usize,
    pressure_is_1d: bool,
    lneige: bool,
    constants: &ThermodynamicConstants,
) -> Result<Vec<T>> {
    T::gpept_with_constants(
        temperature,
        pressure,
        theta,
        ncol,
        nlev,
        pressure_is_1d,
        lneige,
        constants,
    )
}

/// Concrete `opt-level = 3` dispatch for `gpgrgeo_batch_with_constants`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn gpgrgeo_batch_with_constants<T: VerticalFloat>(
    ncol: usize,
    nlev: usize,
    rt: &[T],
    rtl: &[T],
    rtm: &[T],
    lnpr: &[T],
    alph: &[T],
    lnprl_der: &[T],
    lnprm_der: &[T],
    alphl_der: &[T],
    alphm_der: &[T],
    orogl: &[T],
    orogm: &[T],
) -> Result<GeopotentialGradientResult<T>> {
    T::gpgrgeo_batch_with_constants(
        ncol, nlev, rt, rtl, rtm, lnpr, alph, lnprl_der, lnprm_der, alphl_der, alphm_der, orogl,
        orogm,
    )
}

/// Concrete `opt-level = 3` dispatch for `gpgrp_batch_with_constants`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn gpgrp_batch_with_constants<T: VerticalFloat>(
    ncol: usize,
    nlev: usize,
    rt: &[T],
    rtl: &[T],
    rtm: &[T],
    alph: &[T],
    alphpll_der: &[T],
    alphplm_der: &[T],
    phihl: &[T],
    phihm: &[T],
) -> Result<PressureGradientForceResult<T>> {
    T::gpgrp_batch_with_constants(
        ncol,
        nlev,
        rt,
        rtl,
        rtm,
        alph,
        alphpll_der,
        alphplm_der,
        phihl,
        phihm,
    )
}

/// Concrete `opt-level = 3` dispatch for `gpgrxyb_batch_with_constants`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn gpgrxyb_batch_with_constants<T: VerticalFloat>(
    ak: &[f64],
    bk: &[f64],
    ps: &[f64],
    prel: &[T],
    prem: &[T],
    hd_constants: &HybridDynamicsConstants,
) -> Result<GpgrxybResult<T>> {
    T::gpgrxyb_batch_with_constants(ak, bk, ps, prel, prem, hd_constants)
}

/// Concrete `opt-level = 3` dispatch for `gpiet`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn gpiet<T: VerticalFloat>(
    temperature: &[T],
    specific_humidity: &[T],
    pressure: &[f64],
    cp: Option<&[T]>,
    ncol: usize,
    nlev: usize,
    pressure_is_1d: bool,
    lneige: bool,
) -> Result<Vec<T>> {
    T::gpiet_with_constants(
        temperature,
        specific_humidity,
        pressure,
        cp,
        ncol,
        nlev,
        pressure_is_1d,
        lneige,
        &ThermodynamicConstants::default(),
    )
}

/// Concrete `opt-level = 3` dispatch for `gpiet_hybrid`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn gpiet_hybrid<T: VerticalFloat>(
    temperature: &[T],
    specific_humidity: &[T],
    cp: Option<&[T]>,
    ncol: usize,
    nlev: usize,
    ak: &[f64],
    bk: &[f64],
    ps: &[f64],
    lneige: bool,
) -> Result<Vec<T>> {
    T::gpiet_hybrid_with_constants(
        temperature,
        specific_humidity,
        cp,
        ncol,
        nlev,
        ak,
        bk,
        ps,
        lneige,
        &ThermodynamicConstants::default(),
    )
}

/// Concrete `opt-level = 3` dispatch for `gpiet_hybrid_with_constants`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn gpiet_hybrid_with_constants<T: VerticalFloat>(
    temperature: &[T],
    specific_humidity: &[T],
    cp: Option<&[T]>,
    ncol: usize,
    nlev: usize,
    ak: &[f64],
    bk: &[f64],
    ps: &[f64],
    lneige: bool,
    constants: &ThermodynamicConstants,
) -> Result<Vec<T>> {
    T::gpiet_hybrid_with_constants(
        temperature,
        specific_humidity,
        cp,
        ncol,
        nlev,
        ak,
        bk,
        ps,
        lneige,
        constants,
    )
}

/// Concrete `opt-level = 3` dispatch for `gpiet_with_constants`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn gpiet_with_constants<T: VerticalFloat>(
    temperature: &[T],
    specific_humidity: &[T],
    pressure: &[f64],
    cp: Option<&[T]>,
    ncol: usize,
    nlev: usize,
    pressure_is_1d: bool,
    lneige: bool,
    constants: &ThermodynamicConstants,
) -> Result<Vec<T>> {
    T::gpiet_with_constants(
        temperature,
        specific_humidity,
        pressure,
        cp,
        ncol,
        nlev,
        pressure_is_1d,
        lneige,
        constants,
    )
}

/// Concrete `opt-level = 3` dispatch for `gppwc_hybrid_batch_with_constants`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn gppwc_hybrid_batch_with_constants<T: VerticalFloat>(
    ak: &[f64],
    bk: &[f64],
    ps: &[f64],
    q: &[T],
    constants: &ThermodynamicConstants,
) -> Result<Vec<T>> {
    T::gppwc_hybrid_batch_with_constants(ak, bk, ps, q, constants)
}

/// Concrete `opt-level = 3` dispatch for `gppwc_presh_batch_with_constants`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn gppwc_presh_batch_with_constants<T: VerticalFloat>(
    q: &[T],
    presh: &[T],
    ncol: usize,
    nlev: usize,
    constants: &ThermodynamicConstants,
) -> Result<Vec<T>> {
    T::gppwc_presh_batch_with_constants(q, presh, ncol, nlev, constants)
}

/// Concrete `opt-level = 3` dispatch for `gprcp_kappa`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn gprcp_kappa<T: VerticalFloat>(q: &[T], ncol: usize, nlev: usize) -> Result<Vec<T>> {
    T::gprcp_kappa_with_constants(q, ncol, nlev, &ThermodynamicConstants::default())
}

/// Concrete `opt-level = 3` dispatch for `gprcp_kappa_with_constants`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn gprcp_kappa_with_constants<T: VerticalFloat>(
    q: &[T],
    ncol: usize,
    nlev: usize,
    constants: &ThermodynamicConstants,
) -> Result<Vec<T>> {
    T::gprcp_kappa_with_constants(q, ncol, nlev, constants)
}

/// Concrete `opt-level = 3` dispatch for `gprh`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn gprh<T: VerticalFloat>(
    temperature: &[T],
    specific_humidity: &[T],
    pressure: &[f64],
    ncol: usize,
    nlev: usize,
    pressure_is_1d: bool,
    water_only: bool,
    clip: bool,
    rh_min: f64,
    rh_max: f64,
) -> Result<Vec<T>> {
    T::gprh_with_constants(
        temperature,
        specific_humidity,
        pressure,
        ncol,
        nlev,
        pressure_is_1d,
        water_only,
        clip,
        rh_min,
        rh_max,
        &ThermodynamicConstants::default(),
    )
}

/// Concrete `opt-level = 3` dispatch for `gprh_hybrid`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn gprh_hybrid<T: VerticalFloat>(
    temperature: &[T],
    specific_humidity: &[T],
    ncol: usize,
    nlev: usize,
    ak: &[f64],
    bk: &[f64],
    ps: &[f64],
    water_only: bool,
    clip: bool,
    rh_min: f64,
    rh_max: f64,
) -> Result<Vec<T>> {
    T::gprh_hybrid_with_constants(
        temperature,
        specific_humidity,
        ncol,
        nlev,
        ak,
        bk,
        ps,
        water_only,
        clip,
        rh_min,
        rh_max,
        &ThermodynamicConstants::default(),
    )
}

/// Concrete `opt-level = 3` dispatch for `gprh_hybrid_with_constants`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn gprh_hybrid_with_constants<T: VerticalFloat>(
    temperature: &[T],
    specific_humidity: &[T],
    ncol: usize,
    nlev: usize,
    ak: &[f64],
    bk: &[f64],
    ps: &[f64],
    water_only: bool,
    clip: bool,
    rh_min: f64,
    rh_max: f64,
    constants: &ThermodynamicConstants,
) -> Result<Vec<T>> {
    T::gprh_hybrid_with_constants(
        temperature,
        specific_humidity,
        ncol,
        nlev,
        ak,
        bk,
        ps,
        water_only,
        clip,
        rh_min,
        rh_max,
        constants,
    )
}

/// Concrete `opt-level = 3` dispatch for `gprh_with_constants`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn gprh_with_constants<T: VerticalFloat>(
    temperature: &[T],
    specific_humidity: &[T],
    pressure: &[f64],
    ncol: usize,
    nlev: usize,
    pressure_is_1d: bool,
    water_only: bool,
    clip: bool,
    rh_min: f64,
    rh_max: f64,
    constants: &ThermodynamicConstants,
) -> Result<Vec<T>> {
    T::gprh_with_constants(
        temperature,
        specific_humidity,
        pressure,
        ncol,
        nlev,
        pressure_is_1d,
        water_only,
        clip,
        rh_min,
        rh_max,
        constants,
    )
}

/// Concrete `opt-level = 3` dispatch for `gptco3_delp_batch_with_constants`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn gptco3_delp_batch_with_constants<T: VerticalFloat>(
    o3: &[T],
    delp: &[T],
    ncol: usize,
    nlev: usize,
    constants: &ThermodynamicConstants,
) -> Result<Vec<T>> {
    T::gptco3_delp_batch_with_constants(o3, delp, ncol, nlev, constants)
}

/// Concrete `opt-level = 3` dispatch for `gptco3_hybrid_batch_with_constants`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn gptco3_hybrid_batch_with_constants<T: VerticalFloat>(
    ak: &[f64],
    bk: &[f64],
    ps: &[f64],
    o3: &[T],
    constants: &ThermodynamicConstants,
) -> Result<Vec<T>> {
    T::gptco3_hybrid_batch_with_constants(ak, bk, ps, o3, constants)
}

/// Concrete `opt-level = 3` dispatch for `hybrid_pressure_ppq`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn hybrid_pressure_ppq<T: VerticalFloat>(
    values: &[T],
    ncol: usize,
    nlev: usize,
    ak: &[f64],
    bk: &[f64],
    ps: &[f64],
    target_ak: &[f64],
    target_bk: &[f64],
) -> Result<Vec<T>> {
    T::hybrid_pressure_ppq(values, ncol, nlev, ak, bk, ps, target_ak, target_bk)
}

/// Concrete `opt-level = 3` dispatch for `hybrid_pressure_ppt_with_config`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn hybrid_pressure_ppt_with_config<T: VerticalFloat>(
    values: &[T],
    ncol: usize,
    nlev: usize,
    ak: &[f64],
    bk: &[f64],
    ps: &[f64],
    target_ak: &[f64],
    target_bk: &[f64],
    constants: Option<&ThermodynamicConstants>,
    extrap: &PpExtrapConfig,
) -> Result<Vec<T>> {
    T::hybrid_pressure_ppt_with_config(
        values, ncol, nlev, ak, bk, ps, target_ak, target_bk, constants, extrap,
    )
}

/// Concrete `opt-level = 3` dispatch for `hybrid_pressure_ppuv`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn hybrid_pressure_ppuv<T: VerticalFloat>(
    u: &[T],
    v: &[T],
    ncol: usize,
    nlev: usize,
    ak: &[f64],
    bk: &[f64],
    ps: &[f64],
    target_ak: &[f64],
    target_bk: &[f64],
) -> Result<(Vec<T>, Vec<T>)> {
    T::hybrid_pressure_ppuv(u, v, ncol, nlev, ak, bk, ps, target_ak, target_bk)
}

/// Concrete `opt-level = 3` dispatch for `mass_streamfunction_hybrid`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn mass_streamfunction_hybrid<T: VerticalFloat>(
    wind: &[T],
    n_outer: usize,
    nlev: usize,
    hmap: &MsfHorizontalMap,
    ak: &[f64],
    bk: &[f64],
    ps: &[f64],
    target_pressures_pa: &[f64],
    below_surface: BelowSurfacePolicy,
    skipna: bool,
    barotropic_wind: Option<&[f64]>,
    constants: &ThermodynamicConstants,
) -> Result<Vec<f64>> {
    T::mass_streamfunction_hybrid(
        wind,
        n_outer,
        nlev,
        hmap,
        ak,
        bk,
        ps,
        target_pressures_pa,
        below_surface,
        skipna,
        barotropic_wind,
        constants,
    )
}

/// Concrete `opt-level = 3` dispatch for `ocean_conservative_remap_depth_strided`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn ocean_conservative_remap_depth_strided<T: VerticalFloat>(
    values: &[T],
    n_outer: usize,
    nlev: usize,
    n_inner: usize,
    src_edges: StridedLayout<'_, T>,
    dst_edges: StridedLayout<'_, T>,
    nout: usize,
    bottom_depth: Option<SurfaceLayout<'_, T>>,
    positive_down: Option<bool>,
) -> Result<Vec<T>> {
    T::ocean_conservative_remap_depth_strided(
        values,
        n_outer,
        nlev,
        n_inner,
        src_edges,
        dst_edges,
        nout,
        bottom_depth,
        positive_down,
    )
}

/// Concrete `opt-level = 3` dispatch for `ocean_potential_density_typed`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn ocean_potential_density_typed<T: VerticalFloat>(
    temperature: &[T],
    salinity: &[T],
    pressure_dbar: Option<&[T]>,
    p_ref_dbar: f64,
    eos: OceanEos,
    anomaly: bool,
) -> Result<Vec<T>> {
    T::ocean_potential_density_typed(
        temperature,
        salinity,
        pressure_dbar,
        p_ref_dbar,
        eos,
        anomaly,
    )
}

/// Concrete `opt-level = 3` dispatch for `ocean_sigma_to_depth_strided`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn ocean_sigma_to_depth_strided<T: VerticalFloat>(
    s_levels: &[T],
    bathymetry: SurfaceLayout<'_, T>,
    ssh: Option<SurfaceLayout<'_, T>>,
    n_outer: usize,
    n_inner: usize,
    cs: Option<&[T]>,
    hc: f64,
    vtransform: u8,
    positive_down: bool,
) -> Result<Vec<T>> {
    T::ocean_sigma_to_depth_strided(
        s_levels,
        bathymetry,
        ssh,
        n_outer,
        n_inner,
        cs,
        hc,
        vtransform,
        positive_down,
    )
}

/// Concrete `opt-level = 3` dispatch for `ocean_vertical_interp_depth_strided`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn ocean_vertical_interp_depth_strided<T: VerticalFloat>(
    values: &[T],
    n_outer: usize,
    nlev: usize,
    n_inner: usize,
    src_z: StridedLayout<'_, T>,
    dst_z: StridedLayout<'_, T>,
    nout: usize,
    method: OceanDepthMethod,
    extrapolate: OceanExtrapolateMode,
    bottom_depth: Option<SurfaceLayout<'_, T>>,
    positive_down: Option<bool>,
) -> Result<Vec<T>> {
    T::ocean_vertical_interp_depth_strided(
        values,
        n_outer,
        nlev,
        n_inner,
        src_z,
        dst_z,
        nout,
        method,
        extrapolate,
        bottom_depth,
        positive_down,
    )
}

/// Concrete `opt-level = 3` dispatch for `ocean_vertical_interp_isopycnal_strided`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn ocean_vertical_interp_isopycnal_strided<T: VerticalFloat>(
    values: StridedLayout<'_, T>,
    density: StridedLayout<'_, T>,
    n_outer: usize,
    nlev: usize,
    n_inner: usize,
    target_sigma: StridedLayout<'_, T>,
    nout: usize,
    method: OceanDepthMethod,
    inversion_mode: IsopycnalInversionMode,
    extrapolate: OceanExtrapolateMode,
) -> Result<Vec<T>> {
    T::ocean_vertical_interp_isopycnal_strided(
        values,
        density,
        n_outer,
        nlev,
        n_inner,
        target_sigma,
        nout,
        method,
        inversion_mode,
        extrapolate,
    )
}

/// Concrete `opt-level = 3` dispatch for `ocean_vertical_interp_sigma_strided`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn ocean_vertical_interp_sigma_strided<T: VerticalFloat>(
    values: &[T],
    n_outer: usize,
    nlev: usize,
    n_inner: usize,
    src_z: StridedLayout<'_, T>,
    s_levels: &[T],
    bathymetry: SurfaceLayout<'_, T>,
    ssh: Option<SurfaceLayout<'_, T>>,
    cs: Option<&[T]>,
    hc: f64,
    vtransform: u8,
    method: OceanDepthMethod,
    conservative: bool,
    extrapolate: OceanExtrapolateMode,
    positive_down: Option<bool>,
) -> Result<Vec<T>> {
    T::ocean_vertical_interp_sigma_strided(
        values,
        n_outer,
        nlev,
        n_inner,
        src_z,
        s_levels,
        bathymetry,
        ssh,
        cs,
        hc,
        vtransform,
        method,
        conservative,
        extrapolate,
        positive_down,
    )
}

/// Concrete `opt-level = 3` dispatch for `ppthpw_hybrid_with_config`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn ppthpw_hybrid_with_config<T: VerticalFloat>(
    temperature: &[T],
    qv: &[T],
    ql: Option<&[T]>,
    qi: Option<&[T]>,
    ncol: usize,
    nlev: usize,
    ak: &[f64],
    bk: &[f64],
    ps: &[f64],
    lneige: bool,
    nbiter: usize,
    config: &PpThpwConfig,
    constants: Option<&ThermodynamicConstants>,
) -> Result<Vec<T>> {
    T::ppthpw_hybrid_with_config(
        temperature,
        qv,
        ql,
        qi,
        ncol,
        nlev,
        ak,
        bk,
        ps,
        lneige,
        nbiter,
        config,
        constants,
    )
}

/// Concrete `opt-level = 3` dispatch for `ppthpw_with_config`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn ppthpw_with_config<T: VerticalFloat>(
    temperature: &[T],
    qv: &[T],
    ql: Option<&[T]>,
    qi: Option<&[T]>,
    pressure: &[f64],
    ncol: usize,
    nlev: usize,
    pressure_is_1d: bool,
    lneige: bool,
    nbiter: usize,
    config: &PpThpwConfig,
    constants: Option<&ThermodynamicConstants>,
) -> Result<Vec<T>> {
    T::ppthpw_with_config(
        temperature,
        qv,
        ql,
        qi,
        pressure,
        ncol,
        nlev,
        pressure_is_1d,
        lneige,
        nbiter,
        config,
        constants,
    )
}

/// Concrete `opt-level = 3` dispatch for `pressure_pp2dint`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn pressure_pp2dint<T: VerticalFloat>(
    values: &[T],
    ncol: usize,
    nlev: usize,
    ak: &[f64],
    bk: &[f64],
    ps: &[f64],
    levels: &[f64],
    log_pressure: bool,
) -> Result<Vec<T>> {
    T::pressure_pp2dint(values, ncol, nlev, ak, bk, ps, levels, log_pressure)
}

/// Concrete `opt-level = 3` dispatch for `pressure_ppgeop_with_config`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn pressure_ppgeop_with_config<T: VerticalFloat>(
    temperature: &[T],
    specific_humidity: Option<&[T]>,
    ncol: usize,
    nlev: usize,
    ak: &[f64],
    bk: &[f64],
    ps: &[f64],
    orography_geopotential: &[f64],
    levels: &[f64],
    return_height: bool,
    constants: Option<&ThermodynamicConstants>,
    extrap: &PpExtrapConfig,
) -> Result<Vec<T>> {
    T::pressure_ppgeop_with_config(
        temperature,
        specific_humidity,
        ncol,
        nlev,
        ak,
        bk,
        ps,
        orography_geopotential,
        levels,
        return_height,
        constants,
        extrap,
    )
}

/// Concrete `opt-level = 3` dispatch for `pressure_ppq`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn pressure_ppq<T: VerticalFloat>(
    values: &[T],
    ncol: usize,
    nlev: usize,
    ak: &[f64],
    bk: &[f64],
    ps: &[f64],
    levels: &[f64],
) -> Result<Vec<T>> {
    T::pressure_ppq(values, ncol, nlev, ak, bk, ps, levels)
}

/// Concrete `opt-level = 3` dispatch for `pressure_ppt_with_config`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn pressure_ppt_with_config<T: VerticalFloat>(
    values: &[T],
    ncol: usize,
    nlev: usize,
    ak: &[f64],
    bk: &[f64],
    ps: &[f64],
    levels: &[f64],
    constants: Option<&ThermodynamicConstants>,
    extrap: &PpExtrapConfig,
) -> Result<Vec<T>> {
    T::pressure_ppt_with_config(values, ncol, nlev, ak, bk, ps, levels, constants, extrap)
}

/// Concrete `opt-level = 3` dispatch for `pressure_ppuv`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn pressure_ppuv<T: VerticalFloat>(
    u: &[T],
    v: &[T],
    ncol: usize,
    nlev: usize,
    ak: &[f64],
    bk: &[f64],
    ps: &[f64],
    levels: &[f64],
) -> Result<(Vec<T>, Vec<T>)> {
    T::pressure_ppuv(u, v, ncol, nlev, ak, bk, ps, levels)
}

/// Concrete `opt-level = 3` dispatch for `pressure_ppvvel`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn pressure_ppvvel<T: VerticalFloat>(
    vvel: &[T],
    ncol: usize,
    nlev: usize,
    ak: &[f64],
    bk: &[f64],
    ps: &[f64],
    levels: &[f64],
    omega_over_p: bool,
) -> Result<Vec<T>> {
    T::pressure_ppvvel(vvel, ncol, nlev, ak, bk, ps, levels, omega_over_p)
}

/// Concrete `opt-level = 3` dispatch for `sl3d_interpolate_hybrid_into_with_options`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn sl3d_interpolate_hybrid_into_with_options<T: VerticalFloat>(
    data: &[T],
    nbatch: usize,
    nlev: usize,
    grid: &Sl3dHorizontalGrid,
    ak: &[f64],
    bk: &[f64],
    sp: &[T],
    sp_shared: bool,
    target_lats_rad: &[f64],
    target_lons_rad: &[f64],
    target_levels: &[f64],
    method: Sl3dMethod,
    stencil: Sl3dStencil,
    log_p: bool,
    bounds: Sl3dBounds,
    comad: Sl3dComadWeights<'_>,
    opts: Sl3dApplyOptions<'_>,
    out: &mut [T],
) -> Result<()> {
    T::sl3d_interpolate_hybrid_into_with_options(
        data,
        nbatch,
        nlev,
        grid,
        ak,
        bk,
        sp,
        sp_shared,
        target_lats_rad,
        target_lons_rad,
        target_levels,
        method,
        stencil,
        log_p,
        bounds,
        comad,
        opts,
        out,
    )
}

/// Concrete `opt-level = 3` dispatch for `sl3d_interpolate_hybrid_many_into_with_options`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn sl3d_interpolate_hybrid_many_into_with_options<T: VerticalFloat>(
    fields: &[&[T]],
    nlev: usize,
    grid: &Sl3dHorizontalGrid,
    ak: &[f64],
    bk: &[f64],
    sp: &[T],
    target_lats_rad: &[f64],
    target_lons_rad: &[f64],
    target_levels: &[f64],
    method: Sl3dMethod,
    stencil: Sl3dStencil,
    log_p: bool,
    bounds: Sl3dBounds,
    comad: Sl3dComadWeights<'_>,
    opts: Sl3dApplyOptions<'_>,
    out_slices: &mut [&mut [T]],
) -> Result<()> {
    T::sl3d_interpolate_hybrid_many_into_with_options(
        fields,
        nlev,
        grid,
        ak,
        bk,
        sp,
        target_lats_rad,
        target_lons_rad,
        target_levels,
        method,
        stencil,
        log_p,
        bounds,
        comad,
        opts,
        out_slices,
    )
}

/// Concrete `opt-level = 3` dispatch for `sl3d_interpolate_hybrid_many_with_options`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn sl3d_interpolate_hybrid_many_with_options<T: VerticalFloat>(
    fields: &[&[T]],
    nlev: usize,
    grid: &Sl3dHorizontalGrid,
    ak: &[f64],
    bk: &[f64],
    sp: &[T],
    target_lats_rad: &[f64],
    target_lons_rad: &[f64],
    target_levels: &[f64],
    method: Sl3dMethod,
    stencil: Sl3dStencil,
    log_p: bool,
    bounds: Sl3dBounds,
    comad: Sl3dComadWeights<'_>,
    opts: Sl3dApplyOptions<'_>,
) -> Result<Vec<Vec<T>>> {
    T::sl3d_interpolate_hybrid_many_with_options(
        fields,
        nlev,
        grid,
        ak,
        bk,
        sp,
        target_lats_rad,
        target_lons_rad,
        target_levels,
        method,
        stencil,
        log_p,
        bounds,
        comad,
        opts,
    )
}

/// Concrete `opt-level = 3` dispatch for `sl3d_interpolate_hybrid_with_options`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn sl3d_interpolate_hybrid_with_options<T: VerticalFloat>(
    data: &[T],
    nbatch: usize,
    nlev: usize,
    grid: &Sl3dHorizontalGrid,
    ak: &[f64],
    bk: &[f64],
    sp: &[T],
    sp_shared: bool,
    target_lats_rad: &[f64],
    target_lons_rad: &[f64],
    target_levels: &[f64],
    method: Sl3dMethod,
    stencil: Sl3dStencil,
    log_p: bool,
    bounds: Sl3dBounds,
    comad: Sl3dComadWeights<'_>,
    opts: Sl3dApplyOptions<'_>,
) -> Result<Vec<T>> {
    T::sl3d_interpolate_hybrid_with_options(
        data,
        nbatch,
        nlev,
        grid,
        ak,
        bk,
        sp,
        sp_shared,
        target_lats_rad,
        target_lons_rad,
        target_levels,
        method,
        stencil,
        log_p,
        bounds,
        comad,
        opts,
    )
}

/// Concrete `opt-level = 3` dispatch for `sl3d_interpolate_pressure_into_with_options`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn sl3d_interpolate_pressure_into_with_options<T: VerticalFloat>(
    data: &[T],
    nbatch: usize,
    grid: &Sl3dHorizontalGrid,
    levels: &[f64],
    target_lats_rad: &[f64],
    target_lons_rad: &[f64],
    target_levels: &[f64],
    method: Sl3dMethod,
    stencil: Sl3dStencil,
    log_p: bool,
    bounds: Sl3dBounds,
    comad: Sl3dComadWeights<'_>,
    opts: Sl3dApplyOptions<'_>,
    out: &mut [T],
) -> Result<()> {
    T::sl3d_interpolate_pressure_into_with_options(
        data,
        nbatch,
        grid,
        levels,
        target_lats_rad,
        target_lons_rad,
        target_levels,
        method,
        stencil,
        log_p,
        bounds,
        comad,
        opts,
        out,
    )
}

/// Concrete `opt-level = 3` dispatch for `sl3d_interpolate_pressure_many_into_with_options`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn sl3d_interpolate_pressure_many_into_with_options<T: VerticalFloat>(
    fields: &[&[T]],
    grid: &Sl3dHorizontalGrid,
    levels: &[f64],
    target_lats_rad: &[f64],
    target_lons_rad: &[f64],
    target_levels: &[f64],
    method: Sl3dMethod,
    stencil: Sl3dStencil,
    log_p: bool,
    bounds: Sl3dBounds,
    comad: Sl3dComadWeights<'_>,
    opts: Sl3dApplyOptions<'_>,
    out_slices: &mut [&mut [T]],
) -> Result<()> {
    T::sl3d_interpolate_pressure_many_into_with_options(
        fields,
        grid,
        levels,
        target_lats_rad,
        target_lons_rad,
        target_levels,
        method,
        stencil,
        log_p,
        bounds,
        comad,
        opts,
        out_slices,
    )
}

/// Concrete `opt-level = 3` dispatch for `sl3d_interpolate_pressure_many_with_options`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn sl3d_interpolate_pressure_many_with_options<T: VerticalFloat>(
    fields: &[&[T]],
    grid: &Sl3dHorizontalGrid,
    levels: &[f64],
    target_lats_rad: &[f64],
    target_lons_rad: &[f64],
    target_levels: &[f64],
    method: Sl3dMethod,
    stencil: Sl3dStencil,
    log_p: bool,
    bounds: Sl3dBounds,
    comad: Sl3dComadWeights<'_>,
    opts: Sl3dApplyOptions<'_>,
) -> Result<Vec<Vec<T>>> {
    T::sl3d_interpolate_pressure_many_with_options(
        fields,
        grid,
        levels,
        target_lats_rad,
        target_lons_rad,
        target_levels,
        method,
        stencil,
        log_p,
        bounds,
        comad,
        opts,
    )
}

/// Concrete `opt-level = 3` dispatch for `sl3d_interpolate_pressure_with_options`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn sl3d_interpolate_pressure_with_options<T: VerticalFloat>(
    data: &[T],
    nbatch: usize,
    grid: &Sl3dHorizontalGrid,
    levels: &[f64],
    target_lats_rad: &[f64],
    target_lons_rad: &[f64],
    target_levels: &[f64],
    method: Sl3dMethod,
    stencil: Sl3dStencil,
    log_p: bool,
    bounds: Sl3dBounds,
    comad: Sl3dComadWeights<'_>,
    opts: Sl3dApplyOptions<'_>,
) -> Result<Vec<T>> {
    T::sl3d_interpolate_pressure_with_options(
        data,
        nbatch,
        grid,
        levels,
        target_lats_rad,
        target_lons_rad,
        target_levels,
        method,
        stencil,
        log_p,
        bounds,
        comad,
        opts,
    )
}

/// Concrete `opt-level = 3` dispatch for `fpcica_with_config_and_bounds`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn fpcica_with_config_and_bounds<T: VerticalFloat>(
    temperature: &[T],
    qv: &[T],
    pressure: &[f64],
    ncol: usize,
    nlev: usize,
    pressure_is_1d: bool,
    cls: Option<(&[f64], &[f64], &[f64])>,
    cfg: &CapeConfig,
    constants: Option<&ThermodynamicConstants>,
    bounds: &CapeBounds,
) -> Result<CapeCinResult<T>> {
    T::fpcica_with_config_and_bounds(
        temperature,
        qv,
        pressure,
        ncol,
        nlev,
        pressure_is_1d,
        cls,
        cfg,
        constants,
        bounds,
    )
}

/// Concrete `opt-level = 3` dispatch for `fpcica_hybrid_with_config_and_bounds`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn fpcica_hybrid_with_config_and_bounds<T: VerticalFloat>(
    temperature: &[T],
    qv: &[T],
    ncol: usize,
    nlev: usize,
    ak: &[f64],
    bk: &[f64],
    ps: &[f64],
    cls: Option<(&[f64], &[f64], &[f64])>,
    cfg: &CapeConfig,
    constants: Option<&ThermodynamicConstants>,
    bounds: &CapeBounds,
) -> Result<CapeCinResult<T>> {
    T::fpcica_hybrid_with_config_and_bounds(
        temperature,
        qv,
        ncol,
        nlev,
        ak,
        bk,
        ps,
        cls,
        cfg,
        constants,
        bounds,
    )
}

/// Concrete `opt-level = 3` dispatch for `Sl3dPlan::apply_batch_into_with_options`.
#[inline]
pub fn sl3d_plan_apply_batch_into_with_options<T: VerticalFloat>(
    plan: &Sl3dPlan,
    data: &[T],
    nbatch: usize,
    out: &mut [T],
    opts: Sl3dApplyOptions<'_>,
) -> Result<()> {
    T::sl3d_plan_apply_batch_into_with_options(plan, data, nbatch, out, opts)
}

/// Concrete `opt-level = 3` dispatch for `mass_streamfunction_pressure_1d<T, f64>`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn mass_streamfunction_pressure_1d<T: VerticalFloat>(
    wind: &[T],
    n_outer: usize,
    nlev: usize,
    hmap: &MsfHorizontalMap,
    pressures: &[f64],
    is_full: bool,
    ps: Option<&[f64]>,
    target_pressures_pa: Option<&[f64]>,
    below_surface: BelowSurfacePolicy,
    skipna: bool,
    barotropic_wind: Option<&[f64]>,
    constants: &ThermodynamicConstants,
) -> Result<Vec<f64>> {
    T::mass_streamfunction_pressure_1d_f64p(
        wind,
        n_outer,
        nlev,
        hmap,
        pressures,
        is_full,
        ps,
        target_pressures_pa,
        below_surface,
        skipna,
        barotropic_wind,
        constants,
    )
}

/// Sealed `(T, P)` float-pair trait dispatching two-generic strided `fullpos-vertical`
/// kernels to concrete `#[inline(never)]` instantiations compiled at `opt-level = 3`.
pub trait VerticalFloatPair<P: FullposFloat>: ZeroAllocFloat + Sized {
    #[allow(clippy::too_many_arguments)]
    fn column_cumsum_strided_with_constants(
        values: &[Self],
        n_outer: usize,
        nlev: usize,
        n_inner: usize,
        coord: VerticalCoord<'_, P>,
        p_top: BoundSpec<'_>,
        p_bottom: BoundSpec<'_>,
        config: ColumnCumsumConfig,
        constants: &ThermodynamicConstants,
    ) -> Result<Vec<Self>>;
    #[allow(clippy::too_many_arguments)]
    fn vertical_velocity_strided(
        div: &[Self],
        u_grad_lnps: Option<&[Self]>,
        dlnps_dt: Option<&[f64]>,
        temperature: Option<&[Self]>,
        specific_humidity: Option<&[Self]>,
        n_outer: usize,
        nlev: usize,
        n_inner: usize,
        coord: VerticalCoord<'_, P>,
        config: VerticalVelocityConfig,
        constants: &ThermodynamicConstants,
    ) -> Result<Vec<Self>>;
    #[allow(clippy::too_many_arguments)]
    fn vertical_velocity_strided_fused(
        div: &[Self],
        fused: FusedUGradLnps<'_, Self>,
        dlnps_dt: Option<&[f64]>,
        temperature: Option<&[Self]>,
        specific_humidity: Option<&[Self]>,
        n_outer: usize,
        nlev: usize,
        n_inner: usize,
        coord: VerticalCoord<'_, P>,
        config: VerticalVelocityConfig,
        constants: &ThermodynamicConstants,
    ) -> Result<Vec<Self>>;
    #[allow(clippy::too_many_arguments)]
    fn column_integral_strided_with_constants(
        values: &[Self],
        n_outer: usize,
        nlev: usize,
        n_inner: usize,
        coord: VerticalCoord<'_, P>,
        p_top: BoundSpec<'_>,
        p_bottom: BoundSpec<'_>,
        config: ColumnIntegralConfig,
        constants: &ThermodynamicConstants,
    ) -> Result<Vec<Self>>;
    #[allow(clippy::too_many_arguments)]
    fn diagnose_tcwv_strided_with_constants(
        q: &[Self],
        n_outer: usize,
        nlev: usize,
        n_inner: usize,
        coord: VerticalCoord<'_, P>,
        p_top: BoundSpec<'_>,
        p_bottom: BoundSpec<'_>,
        skipna: bool,
        constants: &ThermodynamicConstants,
    ) -> Result<Vec<Self>>;
    #[allow(clippy::too_many_arguments)]
    fn diagnose_ivt_strided_with_constants(
        q: &[Self],
        u: &[Self],
        v: &[Self],
        n_outer: usize,
        nlev: usize,
        n_inner: usize,
        coord: VerticalCoord<'_, P>,
        p_top: BoundSpec<'_>,
        p_bottom: BoundSpec<'_>,
        skipna: bool,
        constants: &ThermodynamicConstants,
    ) -> Result<(Vec<Self>, Vec<Self>, Vec<Self>)>;
    #[allow(clippy::too_many_arguments)]
    fn diagnose_column_energy_strided_with_constants(
        t: &[Self],
        q: Option<&[Self]>,
        phi: Option<&[Self]>,
        u: Option<&[Self]>,
        v: Option<&[Self]>,
        orog: BoundSpec<'_>,
        n_outer: usize,
        nlev: usize,
        n_inner: usize,
        coord: VerticalCoord<'_, P>,
        p_top: BoundSpec<'_>,
        p_bottom: BoundSpec<'_>,
        skipna: bool,
        constants: &ThermodynamicConstants,
    ) -> Result<ColumnEnergyResult<Self>>;
    #[allow(clippy::too_many_arguments)]
    fn conservative_remap_pressures_strided(
        values: &[Self],
        n_outer: usize,
        nlev: usize,
        n_inner: usize,
        p_half_src: &[P],
        src_is_1d: bool,
        p_half_tgt: &[P],
        nout: usize,
        tgt_is_1d: bool,
        config: ConservativeRemapConfig,
    ) -> Result<Vec<Self>>;
    #[allow(clippy::too_many_arguments)]
    fn conservative_remap_hybrid_to_pressures_strided(
        values: &[Self],
        n_outer: usize,
        nlev: usize,
        n_inner: usize,
        ak_src: &[f64],
        bk_src: &[f64],
        ps_src: &[f64],
        p_half_tgt: &[P],
        nout: usize,
        tgt_is_1d: bool,
        config: ConservativeRemapConfig,
    ) -> Result<Vec<Self>>;
    #[allow(clippy::too_many_arguments)]
    fn conservative_remap_pressures_to_hybrid_strided(
        values: &[Self],
        n_outer: usize,
        nlev: usize,
        n_inner: usize,
        p_half_src: &[P],
        src_is_1d: bool,
        ak_tgt: &[f64],
        bk_tgt: &[f64],
        ps_tgt: &[f64],
        config: ConservativeRemapConfig,
    ) -> Result<Vec<Self>>;
}

macro_rules! impl_vertical_float_pair {
    ($T:ty, $P:ty) => {
        impl VerticalFloatPair<$P> for $T {
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn column_cumsum_strided_with_constants(
                values: &[$T],
                n_outer: usize,
                nlev: usize,
                n_inner: usize,
                coord: VerticalCoord<'_, $P>,
                p_top: BoundSpec<'_>,
                p_bottom: BoundSpec<'_>,
                config: ColumnCumsumConfig,
                constants: &ThermodynamicConstants,
            ) -> Result<Vec<$T>> {
                fullpos_vertical::column_cumsum_strided_with_constants::<$T, $P>(
                    values, n_outer, nlev, n_inner, coord, p_top, p_bottom, config, constants,
                )
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn vertical_velocity_strided(
                div: &[$T],
                u_grad_lnps: Option<&[$T]>,
                dlnps_dt: Option<&[f64]>,
                temperature: Option<&[$T]>,
                specific_humidity: Option<&[$T]>,
                n_outer: usize,
                nlev: usize,
                n_inner: usize,
                coord: VerticalCoord<'_, $P>,
                config: VerticalVelocityConfig,
                constants: &ThermodynamicConstants,
            ) -> Result<Vec<$T>> {
                fullpos_vertical::vertical_velocity_strided::<$T, $P>(
                    div,
                    u_grad_lnps,
                    dlnps_dt,
                    temperature,
                    specific_humidity,
                    n_outer,
                    nlev,
                    n_inner,
                    coord,
                    config,
                    constants,
                )
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn vertical_velocity_strided_fused(
                div: &[$T],
                fused: FusedUGradLnps<'_, $T>,
                dlnps_dt: Option<&[f64]>,
                temperature: Option<&[$T]>,
                specific_humidity: Option<&[$T]>,
                n_outer: usize,
                nlev: usize,
                n_inner: usize,
                coord: VerticalCoord<'_, $P>,
                config: VerticalVelocityConfig,
                constants: &ThermodynamicConstants,
            ) -> Result<Vec<$T>> {
                fullpos_vertical::vertical_velocity_strided_fused::<$T, $P>(
                    div,
                    fused,
                    dlnps_dt,
                    temperature,
                    specific_humidity,
                    n_outer,
                    nlev,
                    n_inner,
                    coord,
                    config,
                    constants,
                )
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn column_integral_strided_with_constants(
                values: &[$T],
                n_outer: usize,
                nlev: usize,
                n_inner: usize,
                coord: VerticalCoord<'_, $P>,
                p_top: BoundSpec<'_>,
                p_bottom: BoundSpec<'_>,
                config: ColumnIntegralConfig,
                constants: &ThermodynamicConstants,
            ) -> Result<Vec<$T>> {
                fullpos_vertical::column_integral_strided_with_constants::<$T, $P>(
                    values, n_outer, nlev, n_inner, coord, p_top, p_bottom, config, constants,
                )
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn diagnose_tcwv_strided_with_constants(
                q: &[$T],
                n_outer: usize,
                nlev: usize,
                n_inner: usize,
                coord: VerticalCoord<'_, $P>,
                p_top: BoundSpec<'_>,
                p_bottom: BoundSpec<'_>,
                skipna: bool,
                constants: &ThermodynamicConstants,
            ) -> Result<Vec<$T>> {
                fullpos_vertical::diagnose_tcwv_strided_with_constants::<$T, $P>(
                    q, n_outer, nlev, n_inner, coord, p_top, p_bottom, skipna, constants,
                )
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn diagnose_ivt_strided_with_constants(
                q: &[$T],
                u: &[$T],
                v: &[$T],
                n_outer: usize,
                nlev: usize,
                n_inner: usize,
                coord: VerticalCoord<'_, $P>,
                p_top: BoundSpec<'_>,
                p_bottom: BoundSpec<'_>,
                skipna: bool,
                constants: &ThermodynamicConstants,
            ) -> Result<(Vec<$T>, Vec<$T>, Vec<$T>)> {
                fullpos_vertical::diagnose_ivt_strided_with_constants::<$T, $P>(
                    q, u, v, n_outer, nlev, n_inner, coord, p_top, p_bottom, skipna, constants,
                )
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn diagnose_column_energy_strided_with_constants(
                t: &[$T],
                q: Option<&[$T]>,
                phi: Option<&[$T]>,
                u: Option<&[$T]>,
                v: Option<&[$T]>,
                orog: BoundSpec<'_>,
                n_outer: usize,
                nlev: usize,
                n_inner: usize,
                coord: VerticalCoord<'_, $P>,
                p_top: BoundSpec<'_>,
                p_bottom: BoundSpec<'_>,
                skipna: bool,
                constants: &ThermodynamicConstants,
            ) -> Result<ColumnEnergyResult<$T>> {
                fullpos_vertical::diagnose_column_energy_strided_with_constants::<$T, $P>(
                    t, q, phi, u, v, orog, n_outer, nlev, n_inner, coord, p_top, p_bottom, skipna,
                    constants,
                )
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn conservative_remap_pressures_strided(
                values: &[$T],
                n_outer: usize,
                nlev: usize,
                n_inner: usize,
                p_half_src: &[$P],
                src_is_1d: bool,
                p_half_tgt: &[$P],
                nout: usize,
                tgt_is_1d: bool,
                config: ConservativeRemapConfig,
            ) -> Result<Vec<$T>> {
                fullpos_vertical::conservative_remap_pressures_strided::<$T, $P>(
                    values, n_outer, nlev, n_inner, p_half_src, src_is_1d, p_half_tgt, nout,
                    tgt_is_1d, config,
                )
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn conservative_remap_hybrid_to_pressures_strided(
                values: &[$T],
                n_outer: usize,
                nlev: usize,
                n_inner: usize,
                ak_src: &[f64],
                bk_src: &[f64],
                ps_src: &[f64],
                p_half_tgt: &[$P],
                nout: usize,
                tgt_is_1d: bool,
                config: ConservativeRemapConfig,
            ) -> Result<Vec<$T>> {
                fullpos_vertical::conservative_remap_hybrid_to_pressures_strided::<$T, $P>(
                    values, n_outer, nlev, n_inner, ak_src, bk_src, ps_src, p_half_tgt, nout,
                    tgt_is_1d, config,
                )
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn conservative_remap_pressures_to_hybrid_strided(
                values: &[$T],
                n_outer: usize,
                nlev: usize,
                n_inner: usize,
                p_half_src: &[$P],
                src_is_1d: bool,
                ak_tgt: &[f64],
                bk_tgt: &[f64],
                ps_tgt: &[f64],
                config: ConservativeRemapConfig,
            ) -> Result<Vec<$T>> {
                fullpos_vertical::conservative_remap_pressures_to_hybrid_strided::<$T, $P>(
                    values, n_outer, nlev, n_inner, p_half_src, src_is_1d, ak_tgt, bk_tgt, ps_tgt,
                    config,
                )
            }
        }
    };
}

impl_vertical_float_pair!(f32, f32);
impl_vertical_float_pair!(f32, f64);
impl_vertical_float_pair!(f64, f32);
impl_vertical_float_pair!(f64, f64);

/// Concrete `opt-level = 3` dispatch for `column_cumsum_strided_with_constants`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn column_cumsum_strided_with_constants<T: VerticalFloatPair<P>, P: FullposFloat>(
    values: &[T],
    n_outer: usize,
    nlev: usize,
    n_inner: usize,
    coord: VerticalCoord<'_, P>,
    p_top: BoundSpec<'_>,
    p_bottom: BoundSpec<'_>,
    config: ColumnCumsumConfig,
    constants: &ThermodynamicConstants,
) -> Result<Vec<T>> {
    T::column_cumsum_strided_with_constants(
        values, n_outer, nlev, n_inner, coord, p_top, p_bottom, config, constants,
    )
}

/// Concrete `opt-level = 3` dispatch for `vertical_velocity_strided`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn vertical_velocity_strided<T: VerticalFloatPair<P>, P: FullposFloat>(
    div: &[T],
    u_grad_lnps: Option<&[T]>,
    dlnps_dt: Option<&[f64]>,
    temperature: Option<&[T]>,
    specific_humidity: Option<&[T]>,
    n_outer: usize,
    nlev: usize,
    n_inner: usize,
    coord: VerticalCoord<'_, P>,
    config: VerticalVelocityConfig,
    constants: &ThermodynamicConstants,
) -> Result<Vec<T>> {
    T::vertical_velocity_strided(
        div,
        u_grad_lnps,
        dlnps_dt,
        temperature,
        specific_humidity,
        n_outer,
        nlev,
        n_inner,
        coord,
        config,
        constants,
    )
}

/// Concrete `opt-level = 3` dispatch for `vertical_velocity_strided_fused`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn vertical_velocity_strided_fused<T: VerticalFloatPair<P>, P: FullposFloat>(
    div: &[T],
    fused: FusedUGradLnps<'_, T>,
    dlnps_dt: Option<&[f64]>,
    temperature: Option<&[T]>,
    specific_humidity: Option<&[T]>,
    n_outer: usize,
    nlev: usize,
    n_inner: usize,
    coord: VerticalCoord<'_, P>,
    config: VerticalVelocityConfig,
    constants: &ThermodynamicConstants,
) -> Result<Vec<T>> {
    T::vertical_velocity_strided_fused(
        div,
        fused,
        dlnps_dt,
        temperature,
        specific_humidity,
        n_outer,
        nlev,
        n_inner,
        coord,
        config,
        constants,
    )
}

/// Concrete `opt-level = 3` dispatch for `column_integral_strided_with_constants`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn column_integral_strided_with_constants<T: VerticalFloatPair<P>, P: FullposFloat>(
    values: &[T],
    n_outer: usize,
    nlev: usize,
    n_inner: usize,
    coord: VerticalCoord<'_, P>,
    p_top: BoundSpec<'_>,
    p_bottom: BoundSpec<'_>,
    config: ColumnIntegralConfig,
    constants: &ThermodynamicConstants,
) -> Result<Vec<T>> {
    T::column_integral_strided_with_constants(
        values, n_outer, nlev, n_inner, coord, p_top, p_bottom, config, constants,
    )
}

/// Concrete `opt-level = 3` dispatch for `diagnose_tcwv_strided_with_constants`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn diagnose_tcwv_strided_with_constants<T: VerticalFloatPair<P>, P: FullposFloat>(
    q: &[T],
    n_outer: usize,
    nlev: usize,
    n_inner: usize,
    coord: VerticalCoord<'_, P>,
    p_top: BoundSpec<'_>,
    p_bottom: BoundSpec<'_>,
    skipna: bool,
    constants: &ThermodynamicConstants,
) -> Result<Vec<T>> {
    T::diagnose_tcwv_strided_with_constants(
        q, n_outer, nlev, n_inner, coord, p_top, p_bottom, skipna, constants,
    )
}

/// Concrete `opt-level = 3` dispatch for `diagnose_ivt_strided_with_constants`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn diagnose_ivt_strided_with_constants<T: VerticalFloatPair<P>, P: FullposFloat>(
    q: &[T],
    u: &[T],
    v: &[T],
    n_outer: usize,
    nlev: usize,
    n_inner: usize,
    coord: VerticalCoord<'_, P>,
    p_top: BoundSpec<'_>,
    p_bottom: BoundSpec<'_>,
    skipna: bool,
    constants: &ThermodynamicConstants,
) -> Result<(Vec<T>, Vec<T>, Vec<T>)> {
    T::diagnose_ivt_strided_with_constants(
        q, u, v, n_outer, nlev, n_inner, coord, p_top, p_bottom, skipna, constants,
    )
}

/// Concrete `opt-level = 3` dispatch for `diagnose_column_energy_strided_with_constants`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn diagnose_column_energy_strided_with_constants<T: VerticalFloatPair<P>, P: FullposFloat>(
    t: &[T],
    q: Option<&[T]>,
    phi: Option<&[T]>,
    u: Option<&[T]>,
    v: Option<&[T]>,
    orog: BoundSpec<'_>,
    n_outer: usize,
    nlev: usize,
    n_inner: usize,
    coord: VerticalCoord<'_, P>,
    p_top: BoundSpec<'_>,
    p_bottom: BoundSpec<'_>,
    skipna: bool,
    constants: &ThermodynamicConstants,
) -> Result<ColumnEnergyResult<T>> {
    T::diagnose_column_energy_strided_with_constants(
        t, q, phi, u, v, orog, n_outer, nlev, n_inner, coord, p_top, p_bottom, skipna, constants,
    )
}

/// Concrete `opt-level = 3` dispatch for `conservative_remap_pressures_strided`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn conservative_remap_pressures_strided<T: VerticalFloatPair<P>, P: FullposFloat>(
    values: &[T],
    n_outer: usize,
    nlev: usize,
    n_inner: usize,
    p_half_src: &[P],
    src_is_1d: bool,
    p_half_tgt: &[P],
    nout: usize,
    tgt_is_1d: bool,
    config: ConservativeRemapConfig,
) -> Result<Vec<T>> {
    T::conservative_remap_pressures_strided(
        values, n_outer, nlev, n_inner, p_half_src, src_is_1d, p_half_tgt, nout, tgt_is_1d, config,
    )
}

/// Concrete `opt-level = 3` dispatch for `conservative_remap_hybrid_to_pressures_strided`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn conservative_remap_hybrid_to_pressures_strided<T: VerticalFloatPair<P>, P: FullposFloat>(
    values: &[T],
    n_outer: usize,
    nlev: usize,
    n_inner: usize,
    ak_src: &[f64],
    bk_src: &[f64],
    ps_src: &[f64],
    p_half_tgt: &[P],
    nout: usize,
    tgt_is_1d: bool,
    config: ConservativeRemapConfig,
) -> Result<Vec<T>> {
    T::conservative_remap_hybrid_to_pressures_strided(
        values, n_outer, nlev, n_inner, ak_src, bk_src, ps_src, p_half_tgt, nout, tgt_is_1d, config,
    )
}

/// Concrete `opt-level = 3` dispatch for `conservative_remap_pressures_to_hybrid_strided`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn conservative_remap_pressures_to_hybrid_strided<T: VerticalFloatPair<P>, P: FullposFloat>(
    values: &[T],
    n_outer: usize,
    nlev: usize,
    n_inner: usize,
    p_half_src: &[P],
    src_is_1d: bool,
    ak_tgt: &[f64],
    bk_tgt: &[f64],
    ps_tgt: &[f64],
    config: ConservativeRemapConfig,
) -> Result<Vec<T>> {
    T::conservative_remap_pressures_to_hybrid_strided(
        values, n_outer, nlev, n_inner, p_half_src, src_is_1d, ak_tgt, bk_tgt, ps_tgt, config,
    )
}
