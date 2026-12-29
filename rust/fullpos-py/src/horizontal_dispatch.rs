//! Non-generic `f32`/`f64` dispatch trait for `horizontal.rs`.
//!
//! Routes typed PyO3 helpers to pre-compiled `opt-level = 3` concrete entry points in
//! `fullpos-horizontal` instead of instantiating generic kernels under `fullpos-py`'s
//! `opt-level = "z"` profile.

use fullpos_core::{HealpixGridSpec, Result, ThermodynamicConstants};
use fullpos_horizontal::{
    AchmtDiagnostics, AchmtOptions, ClipFieldOptions, ConservativeGrid, DistanceWeighting,
    FeMissingMode, FePlan, Fphor12Mode, Fpint12Inputs, Fpint4Inputs, Fpint4xInputs,
    HaloKernelInputs, HealpixInterpMethod, HorizontalSurfaceConstants, InterpolationMethod,
    KnnOptions, KnnPick, LsmWeightConfig, MaskedApplyOptions, MassWeightDpInput, MissingValueMode,
    MonotonicMode, OrographyCorrectionOptions, OrographyCorrectionOutput, PhysicalFieldKind,
    PolarMode, RegularHorizontalPlan, SimRefMaxOptions, SimReflectivityConfig, SlopeLimiter,
    SourceRowGrid, VoronoiConfig, VoronoiStat,
};

use crate::ffi::FfiFloat;

#[allow(clippy::too_many_arguments)]
pub(crate) trait HorizontalDispatch: FfiFloat {
    fn fpint4_kernel(inputs: &Fpint4Inputs<'_, Self>) -> Result<Vec<Self>>;
    fn fpint12_kernel(inputs: &Fpint12Inputs<'_, Self>) -> Result<Vec<Self>>;
    fn fpint4x_kernel(inputs: &Fpint4xInputs<'_, Self>) -> Result<Vec<Self>>;
    fn fpavg_kernel(inputs: &HaloKernelInputs<'_, Self>) -> Result<Vec<Self>>;
    fn fpnear_kernel(inputs: &HaloKernelInputs<'_, Self>) -> Result<Vec<Self>>;

    fn horizontal_regular_kernel_for_grid_with_polar_mode(
        values: &[Self],
        source_grid: SourceRowGrid,
        source_lats: &[f64],
        target_lats: &[f64],
        target_lons: &[f64],
        method: InterpolationMethod,
        monotonic: MonotonicMode,
        polar_mode: PolarMode,
    ) -> Result<Vec<Self>>;

    fn horizontal_regular_kernel_batch_for_grid_with_polar_mode(
        values: &[Self],
        nfields: usize,
        source_grid: SourceRowGrid,
        source_lats: &[f64],
        target_lats: &[f64],
        target_lons: &[f64],
        method: InterpolationMethod,
        monotonic: MonotonicMode,
        polar_mode: PolarMode,
    ) -> Result<Vec<Self>>;

    fn horizontal_regular_kernel_batch_field_major_for_grid_with_polar_mode(
        values: &[Self],
        nfields: usize,
        source_grid: SourceRowGrid,
        source_lats: &[f64],
        target_lats: &[f64],
        target_lons: &[f64],
        method: InterpolationMethod,
        monotonic: MonotonicMode,
        polar_mode: PolarMode,
    ) -> Result<Vec<Self>>;

    fn plan_apply_batch_field_major_into(
        plan: &RegularHorizontalPlan,
        values: &[Self],
        nfields: usize,
        out: &mut [Self],
    ) -> Result<()>;

    fn horizontal_halo_kernel_for_grid(
        values: &[Self],
        source_grid: SourceRowGrid,
        source_lats: &[f64],
        target_lats: &[f64],
        target_lons: &[f64],
        method: InterpolationMethod,
        kslwide: usize,
    ) -> Result<Vec<Self>>;

    fn horizontal_halo_kernel_batch_for_grid(
        values: &[Self],
        nfields: usize,
        source_grid: SourceRowGrid,
        source_lats: &[f64],
        target_lats: &[f64],
        target_lons: &[f64],
        method: InterpolationMethod,
        kslwide: usize,
    ) -> Result<Vec<Self>>;

    fn horizontal_masked_kernel_for_grid(
        values: &[Self],
        source_grid: SourceRowGrid,
        source_lats: &[f64],
        target_lats: &[f64],
        target_lons: &[f64],
        method: InterpolationMethod,
        monotonic: MonotonicMode,
        kslwide: usize,
        opts: MaskedApplyOptions<'_>,
    ) -> Result<Vec<Self>>;

    fn horizontal_masked_kernel_batch_field_major_for_grid(
        values: &[Self],
        nfields: usize,
        source_grid: SourceRowGrid,
        source_lats: &[f64],
        target_lats: &[f64],
        target_lons: &[f64],
        method: InterpolationMethod,
        monotonic: MonotonicMode,
        kslwide: usize,
        opts: MaskedApplyOptions<'_>,
    ) -> Result<Vec<Self>>;

    fn correct_surface_orography_with_constants(
        source_orography: &[Self],
        target_orography: &[Self],
        sp: Option<&[Self]>,
        t2m: Option<&[Self]>,
        ts: Option<&[Self]>,
        q2m: Option<&[Self]>,
        rh2m: Option<&[Self]>,
        options: OrographyCorrectionOptions,
        constants: Option<&ThermodynamicConstants>,
        surface_constants: Option<&HorizontalSurfaceConstants>,
    ) -> Result<OrographyCorrectionOutput<Self>>;

    fn clip_physical_field(
        values: &[Self],
        kind: PhysicalFieldKind,
        options: ClipFieldOptions<'_, Self>,
    ) -> Result<Vec<Self>>;

    fn fphor12_clip(
        values: &[Self],
        mode: Fphor12Mode,
        lsm: Option<&[Self]>,
        psea: Option<&[Self]>,
        pmin: Option<&[Self]>,
        pmax: Option<&[Self]>,
        pscal: Option<&[Self]>,
        ptt: Option<&[Self]>,
        default_lsm: f64,
        default_sea: f64,
        default_min: f64,
        default_max: f64,
        default_scale: f64,
        default_threshold: f64,
    ) -> Result<Vec<Self>>;

    fn diagnose_surface_achmt_with_constants(
        t_low: &[Self],
        q_low: &[Self],
        u_low: &[Self],
        v_low: &[Self],
        ts: &[Self],
        qs: &[Self],
        z0m: &[Self],
        z0h: &[Self],
        z_low: Option<&[Self]>,
        p_surf: Option<&[Self]>,
        options: AchmtOptions,
        constants: Option<&ThermodynamicConstants>,
        surface_constants: Option<&HorizontalSurfaceConstants>,
    ) -> Result<AchmtDiagnostics<Self>>;

    fn diagnose_sim_ref_max(
        reflectivity: &[Self],
        geopotential: &[Self],
        orography: Option<&[Self]>,
        n_outer: usize,
        nlev: usize,
        n_inner: usize,
        options: SimRefMaxOptions,
    ) -> Result<Vec<Self>>;

    fn diagnose_simulated_reflectivity(
        temperature: &[Self],
        pressure: &[Self],
        specific_humidity: Option<&[Self]>,
        cloud_liquid: Option<&[Self]>,
        rain: Option<&[Self]>,
        cloud_ice: Option<&[Self]>,
        snow: Option<&[Self]>,
        graupel: Option<&[Self]>,
        r_moist: Option<&[Self]>,
        compute_mmh: bool,
        compute_dbz: bool,
        config: SimReflectivityConfig,
    ) -> Result<(Option<Vec<Self>>, Option<Vec<Self>>)>;

    fn rotate_vector_field(
        u: &[Self],
        v: &[Self],
        cos_alpha: &[Self],
        sin_alpha: &[Self],
        inverse: bool,
    ) -> Result<(Vec<Self>, Vec<Self>)>;

    fn rotate_tensor_field(
        t11: &[Self],
        t12: &[Self],
        t22: &[Self],
        cos_alpha: &[Self],
        sin_alpha: &[Self],
        inverse: bool,
    ) -> Result<(Vec<Self>, Vec<Self>, Vec<Self>)>;

    fn modify_precipitation_field(values: &[Self], grid: &SourceRowGrid) -> Result<Vec<Self>>;

    fn modify_precipitation_field_batch(
        values: &[Self],
        grid: &SourceRowGrid,
        nfields: usize,
    ) -> Result<Vec<Self>>;

    fn apply_conservative_single_with_mode(
        values: &[Self],
        src: &ConservativeGrid,
        tgt: &ConservativeGrid,
        src_mask: Option<&[bool]>,
        missing_mode: MissingValueMode,
    ) -> Result<Vec<Self>>;

    fn apply_conservative_batch_with_mode(
        values: &[Self],
        nfields: usize,
        src: &ConservativeGrid,
        tgt: &ConservativeGrid,
        src_mask: Option<&[bool]>,
        missing_mode: MissingValueMode,
    ) -> Result<Vec<Self>>;

    fn apply_conservative_2nd_single_with_mode(
        values: &[Self],
        src: &ConservativeGrid,
        tgt: &ConservativeGrid,
        src_mask: Option<&[bool]>,
        limiter: SlopeLimiter,
        missing_mode: MissingValueMode,
    ) -> Result<Vec<Self>>;

    fn apply_conservative_2nd_batch_with_mode(
        values: &[Self],
        nfields: usize,
        src: &ConservativeGrid,
        tgt: &ConservativeGrid,
        src_mask: Option<&[bool]>,
        limiter: SlopeLimiter,
        missing_mode: MissingValueMode,
    ) -> Result<Vec<Self>>;

    fn apply_mass_weighted_conservative_batch(
        q: &[Self],
        dp_input: MassWeightDpInput<'_, Self>,
        nfields: usize,
        src: &ConservativeGrid,
        tgt: &ConservativeGrid,
        order: u8,
        limiter: SlopeLimiter,
        src_mask: Option<&[bool]>,
        missing_mode: MissingValueMode,
        empty_error: bool,
        empty_fill: f64,
        return_dp: bool,
    ) -> Result<(Vec<Self>, Option<Vec<Self>>)>;

    fn healpix_interpolate_single(
        values: &[Self],
        source: HealpixGridSpec,
        target_lats_rad: &[f64],
        target_lons_rad: &[f64],
        method: HealpixInterpMethod,
    ) -> Result<Vec<Self>>;

    fn healpix_interpolate_batch(
        values: &[Self],
        nfields: usize,
        source: HealpixGridSpec,
        target_lats_rad: &[f64],
        target_lons_rad: &[f64],
        method: HealpixInterpMethod,
    ) -> Result<Vec<Self>>;

    fn healpix_to_healpix_batch(
        values: &[Self],
        nfields: usize,
        source: HealpixGridSpec,
        target: HealpixGridSpec,
        method: HealpixInterpMethod,
    ) -> Result<Vec<Self>>;

    fn grid_to_healpix_batch(
        values: &[Self],
        nfields: usize,
        source_grid: SourceRowGrid,
        source_lats_rad: &[f64],
        target_hp: HealpixGridSpec,
        method: HealpixInterpMethod,
        polar_mode: PolarMode,
    ) -> Result<Vec<Self>>;

    fn apply_knn_single_with_options(
        values: &[Self],
        src_lats_rad: &[f64],
        src_lons_rad: &[f64],
        tgt_lats_rad: &[f64],
        tgt_lons_rad: &[f64],
        pick: KnnPick,
        weighting: DistanceWeighting,
        lsm_weight: Option<&LsmWeightConfig>,
        src_mask: Option<&[bool]>,
        missing_mode: MissingValueMode,
        options: KnnOptions,
    ) -> Result<Vec<Self>>;

    fn apply_knn_batch_with_options(
        values: &[Self],
        nfields: usize,
        src_lats_rad: &[f64],
        src_lons_rad: &[f64],
        tgt_lats_rad: &[f64],
        tgt_lons_rad: &[f64],
        pick: KnnPick,
        weighting: DistanceWeighting,
        lsm_weight: Option<&LsmWeightConfig>,
        src_mask: Option<&[bool]>,
        missing_mode: MissingValueMode,
        options: KnnOptions,
    ) -> Result<Vec<Self>>;

    fn apply_restructure_single(
        values: &[Self],
        src_lats_rad: &[f64],
        src_lons_rad: &[f64],
        tgt_lats_rad: &[f64],
        tgt_lons_rad: &[f64],
        max_distance_m: Option<f64>,
        src_mask: Option<&[bool]>,
        fill_value: f64,
    ) -> Result<Vec<Self>>;

    fn apply_restructure_batch(
        values: &[Self],
        nfields: usize,
        src_lats_rad: &[f64],
        src_lons_rad: &[f64],
        tgt_lats_rad: &[f64],
        tgt_lons_rad: &[f64],
        max_distance_m: Option<f64>,
        src_mask: Option<&[bool]>,
        fill_value: f64,
    ) -> Result<Vec<Self>>;

    fn apply_voronoi_single_with_mode(
        values: &[Self],
        src_lats_rad: &[f64],
        src_lons_rad: &[f64],
        tgt_lats_rad: &[f64],
        tgt_lons_rad: &[f64],
        src_weights: Option<&[f64]>,
        src_lsm: Option<&[bool]>,
        tgt_lsm: Option<&[bool]>,
        config: &VoronoiConfig,
        missing_mode: MissingValueMode,
    ) -> Result<Vec<Self>>;

    fn apply_voronoi_batch_with_mode(
        values: &[Self],
        nfields: usize,
        src_lats_rad: &[f64],
        src_lons_rad: &[f64],
        tgt_lats_rad: &[f64],
        tgt_lons_rad: &[f64],
        src_weights: Option<&[f64]>,
        src_lsm: Option<&[bool]>,
        tgt_lsm: Option<&[bool]>,
        config: &VoronoiConfig,
        missing_mode: MissingValueMode,
    ) -> Result<Vec<Self>>;

    fn apply_voronoi_stats_single_with_mode(
        values: &[Self],
        src_lats_rad: &[f64],
        src_lons_rad: &[f64],
        tgt_lats_rad: &[f64],
        tgt_lons_rad: &[f64],
        src_weights: Option<&[f64]>,
        src_lsm: Option<&[bool]>,
        tgt_lsm: Option<&[bool]>,
        config: &VoronoiConfig,
        stat: VoronoiStat,
        missing_mode: MissingValueMode,
    ) -> Result<Vec<Self>>;

    fn apply_voronoi_stats_batch_with_mode(
        values: &[Self],
        nfields: usize,
        src_lats_rad: &[f64],
        src_lons_rad: &[f64],
        tgt_lats_rad: &[f64],
        tgt_lons_rad: &[f64],
        src_weights: Option<&[f64]>,
        src_lsm: Option<&[bool]>,
        tgt_lsm: Option<&[bool]>,
        config: &VoronoiConfig,
        stat: VoronoiStat,
        missing_mode: MissingValueMode,
    ) -> Result<Vec<Self>>;

    fn fe_apply_single_into_with_mode(
        plan: &FePlan,
        values: &[Self],
        out: &mut [Self],
        mode: FeMissingMode,
    ) -> Result<()>;

    fn fe_apply_batch_into_with_mode(
        plan: &FePlan,
        values: &[Self],
        nfields: usize,
        out: &mut [Self],
        mode: FeMissingMode,
    ) -> Result<()>;

    fn apply_csr_batch(
        row_ptr: &[u64],
        col_idx: &[u32],
        weights: &[f64],
        n_src: usize,
        values: &[Self],
        nfields: usize,
        src_mask: Option<&[bool]>,
        missing_mode: MissingValueMode,
    ) -> Result<Vec<Self>>;

    fn apply_csr_into_slice(
        row_ptr: &[u64],
        col_idx: &[u32],
        weights: &[f64],
        n_src: usize,
        values: &[Self],
        nfields: usize,
        src_mask: Option<&[bool]>,
        missing_mode: MissingValueMode,
        out: &mut [Self],
    ) -> Result<()>;

    fn apply_quadratic12_monotonic_stencil_batch(
        col_idx: &[u32],
        weights: &[f64],
        n_src: usize,
        values: &[Self],
        nfields: usize,
        src_mask: Option<&[bool]>,
        missing_mode: MissingValueMode,
    ) -> Result<Vec<Self>>;
}

macro_rules! impl_horizontal_dispatch {
    ($T:ty,
        $fp4:ident, $fp12:ident, $fp4x:ident, $fpavg:ident, $fpnear:ident,
        $hreg_g:ident, $hreg_bg:ident, $hreg_bfmg:ident, $plan_fm:ident,
        $hhalo_g:ident, $hhalo_bg:ident, $mask_s:ident, $mask_b:ident,
        $orog:ident, $clip:ident, $fphor12:ident, $achmt:ident, $simmax:ident, $simref:ident,
        $rot_v:ident, $rot_t:ident, $prec:ident, $prec_b:ident,
        $cons_s:ident, $cons_b:ident, $cons2_s:ident, $cons2_b:ident, $cons_mw:ident,
        $hp_s:ident, $hp_b:ident, $hp_hp:ident, $g_hp:ident,
        $knn_s:ident, $knn_b:ident, $rest_s:ident, $rest_b:ident,
        $vor_s:ident, $vor_b:ident, $vors_s:ident, $vors_b:ident,
        $fe_s:ident, $fe_b:ident, $csr_b:ident, $csr_i:ident, $q12:ident
    ) => {
        impl HorizontalDispatch for $T {
            fn fpint4_kernel(inputs: &Fpint4Inputs<'_, Self>) -> Result<Vec<Self>> {
                fullpos_horizontal::$fp4(inputs)
            }
            fn fpint12_kernel(inputs: &Fpint12Inputs<'_, Self>) -> Result<Vec<Self>> {
                fullpos_horizontal::$fp12(inputs)
            }
            fn fpint4x_kernel(inputs: &Fpint4xInputs<'_, Self>) -> Result<Vec<Self>> {
                fullpos_horizontal::$fp4x(inputs)
            }
            fn fpavg_kernel(inputs: &HaloKernelInputs<'_, Self>) -> Result<Vec<Self>> {
                fullpos_horizontal::$fpavg(inputs)
            }
            fn fpnear_kernel(inputs: &HaloKernelInputs<'_, Self>) -> Result<Vec<Self>> {
                fullpos_horizontal::$fpnear(inputs)
            }
            fn horizontal_regular_kernel_for_grid_with_polar_mode(
                values: &[Self],
                source_grid: SourceRowGrid,
                source_lats: &[f64],
                target_lats: &[f64],
                target_lons: &[f64],
                method: InterpolationMethod,
                monotonic: MonotonicMode,
                polar_mode: PolarMode,
            ) -> Result<Vec<Self>> {
                fullpos_horizontal::$hreg_g(
                    values,
                    source_grid,
                    source_lats,
                    target_lats,
                    target_lons,
                    method,
                    monotonic,
                    polar_mode,
                )
            }
            fn horizontal_regular_kernel_batch_for_grid_with_polar_mode(
                values: &[Self],
                nfields: usize,
                source_grid: SourceRowGrid,
                source_lats: &[f64],
                target_lats: &[f64],
                target_lons: &[f64],
                method: InterpolationMethod,
                monotonic: MonotonicMode,
                polar_mode: PolarMode,
            ) -> Result<Vec<Self>> {
                fullpos_horizontal::$hreg_bg(
                    values,
                    nfields,
                    source_grid,
                    source_lats,
                    target_lats,
                    target_lons,
                    method,
                    monotonic,
                    polar_mode,
                )
            }
            fn horizontal_regular_kernel_batch_field_major_for_grid_with_polar_mode(
                values: &[Self],
                nfields: usize,
                source_grid: SourceRowGrid,
                source_lats: &[f64],
                target_lats: &[f64],
                target_lons: &[f64],
                method: InterpolationMethod,
                monotonic: MonotonicMode,
                polar_mode: PolarMode,
            ) -> Result<Vec<Self>> {
                fullpos_horizontal::$hreg_bfmg(
                    values,
                    nfields,
                    source_grid,
                    source_lats,
                    target_lats,
                    target_lons,
                    method,
                    monotonic,
                    polar_mode,
                )
            }
            fn plan_apply_batch_field_major_into(
                plan: &RegularHorizontalPlan,
                values: &[Self],
                nfields: usize,
                out: &mut [Self],
            ) -> Result<()> {
                plan.$plan_fm(values, nfields, out)
            }
            fn horizontal_halo_kernel_for_grid(
                values: &[Self],
                source_grid: SourceRowGrid,
                source_lats: &[f64],
                target_lats: &[f64],
                target_lons: &[f64],
                method: InterpolationMethod,
                kslwide: usize,
            ) -> Result<Vec<Self>> {
                fullpos_horizontal::$hhalo_g(
                    values,
                    source_grid,
                    source_lats,
                    target_lats,
                    target_lons,
                    method,
                    kslwide,
                )
            }
            fn horizontal_halo_kernel_batch_for_grid(
                values: &[Self],
                nfields: usize,
                source_grid: SourceRowGrid,
                source_lats: &[f64],
                target_lats: &[f64],
                target_lons: &[f64],
                method: InterpolationMethod,
                kslwide: usize,
            ) -> Result<Vec<Self>> {
                fullpos_horizontal::$hhalo_bg(
                    values,
                    nfields,
                    source_grid,
                    source_lats,
                    target_lats,
                    target_lons,
                    method,
                    kslwide,
                )
            }
            fn horizontal_masked_kernel_for_grid(
                values: &[Self],
                source_grid: SourceRowGrid,
                source_lats: &[f64],
                target_lats: &[f64],
                target_lons: &[f64],
                method: InterpolationMethod,
                monotonic: MonotonicMode,
                kslwide: usize,
                opts: MaskedApplyOptions<'_>,
            ) -> Result<Vec<Self>> {
                fullpos_horizontal::$mask_s(
                    values,
                    source_grid,
                    source_lats,
                    target_lats,
                    target_lons,
                    method,
                    monotonic,
                    kslwide,
                    opts,
                )
            }
            fn horizontal_masked_kernel_batch_field_major_for_grid(
                values: &[Self],
                nfields: usize,
                source_grid: SourceRowGrid,
                source_lats: &[f64],
                target_lats: &[f64],
                target_lons: &[f64],
                method: InterpolationMethod,
                monotonic: MonotonicMode,
                kslwide: usize,
                opts: MaskedApplyOptions<'_>,
            ) -> Result<Vec<Self>> {
                fullpos_horizontal::$mask_b(
                    values,
                    nfields,
                    source_grid,
                    source_lats,
                    target_lats,
                    target_lons,
                    method,
                    monotonic,
                    kslwide,
                    opts,
                )
            }
            fn correct_surface_orography_with_constants(
                source_orography: &[Self],
                target_orography: &[Self],
                sp: Option<&[Self]>,
                t2m: Option<&[Self]>,
                ts: Option<&[Self]>,
                q2m: Option<&[Self]>,
                rh2m: Option<&[Self]>,
                options: OrographyCorrectionOptions,
                constants: Option<&ThermodynamicConstants>,
                surface_constants: Option<&HorizontalSurfaceConstants>,
            ) -> Result<OrographyCorrectionOutput<Self>> {
                fullpos_horizontal::$orog(
                    source_orography,
                    target_orography,
                    sp,
                    t2m,
                    ts,
                    q2m,
                    rh2m,
                    options,
                    constants,
                    surface_constants,
                )
            }
            fn clip_physical_field(
                values: &[Self],
                kind: PhysicalFieldKind,
                options: ClipFieldOptions<'_, Self>,
            ) -> Result<Vec<Self>> {
                fullpos_horizontal::$clip(values, kind, options)
            }
            fn fphor12_clip(
                values: &[Self],
                mode: Fphor12Mode,
                lsm: Option<&[Self]>,
                psea: Option<&[Self]>,
                pmin: Option<&[Self]>,
                pmax: Option<&[Self]>,
                pscal: Option<&[Self]>,
                ptt: Option<&[Self]>,
                default_lsm: f64,
                default_sea: f64,
                default_min: f64,
                default_max: f64,
                default_scale: f64,
                default_threshold: f64,
            ) -> Result<Vec<Self>> {
                fullpos_horizontal::$fphor12(
                    values,
                    mode,
                    lsm,
                    psea,
                    pmin,
                    pmax,
                    pscal,
                    ptt,
                    default_lsm,
                    default_sea,
                    default_min,
                    default_max,
                    default_scale,
                    default_threshold,
                )
            }
            fn diagnose_surface_achmt_with_constants(
                t_low: &[Self],
                q_low: &[Self],
                u_low: &[Self],
                v_low: &[Self],
                ts: &[Self],
                qs: &[Self],
                z0m: &[Self],
                z0h: &[Self],
                z_low: Option<&[Self]>,
                p_surf: Option<&[Self]>,
                options: AchmtOptions,
                constants: Option<&ThermodynamicConstants>,
                surface_constants: Option<&HorizontalSurfaceConstants>,
            ) -> Result<AchmtDiagnostics<Self>> {
                fullpos_horizontal::$achmt(
                    t_low,
                    q_low,
                    u_low,
                    v_low,
                    ts,
                    qs,
                    z0m,
                    z0h,
                    z_low,
                    p_surf,
                    options,
                    constants,
                    surface_constants,
                )
            }
            fn diagnose_sim_ref_max(
                reflectivity: &[Self],
                geopotential: &[Self],
                orography: Option<&[Self]>,
                n_outer: usize,
                nlev: usize,
                n_inner: usize,
                options: SimRefMaxOptions,
            ) -> Result<Vec<Self>> {
                fullpos_horizontal::$simmax(
                    reflectivity,
                    geopotential,
                    orography,
                    n_outer,
                    nlev,
                    n_inner,
                    options,
                )
            }
            fn diagnose_simulated_reflectivity(
                temperature: &[Self],
                pressure: &[Self],
                specific_humidity: Option<&[Self]>,
                cloud_liquid: Option<&[Self]>,
                rain: Option<&[Self]>,
                cloud_ice: Option<&[Self]>,
                snow: Option<&[Self]>,
                graupel: Option<&[Self]>,
                r_moist: Option<&[Self]>,
                compute_mmh: bool,
                compute_dbz: bool,
                config: SimReflectivityConfig,
            ) -> Result<(Option<Vec<Self>>, Option<Vec<Self>>)> {
                fullpos_horizontal::$simref(
                    temperature,
                    pressure,
                    specific_humidity,
                    cloud_liquid,
                    rain,
                    cloud_ice,
                    snow,
                    graupel,
                    r_moist,
                    compute_mmh,
                    compute_dbz,
                    config,
                )
            }
            fn rotate_vector_field(
                u: &[Self],
                v: &[Self],
                cos_alpha: &[Self],
                sin_alpha: &[Self],
                inverse: bool,
            ) -> Result<(Vec<Self>, Vec<Self>)> {
                fullpos_horizontal::$rot_v(u, v, cos_alpha, sin_alpha, inverse)
            }
            fn rotate_tensor_field(
                t11: &[Self],
                t12: &[Self],
                t22: &[Self],
                cos_alpha: &[Self],
                sin_alpha: &[Self],
                inverse: bool,
            ) -> Result<(Vec<Self>, Vec<Self>, Vec<Self>)> {
                fullpos_horizontal::$rot_t(t11, t12, t22, cos_alpha, sin_alpha, inverse)
            }
            fn modify_precipitation_field(
                values: &[Self],
                grid: &SourceRowGrid,
            ) -> Result<Vec<Self>> {
                fullpos_horizontal::$prec(values, grid)
            }
            fn modify_precipitation_field_batch(
                values: &[Self],
                grid: &SourceRowGrid,
                nfields: usize,
            ) -> Result<Vec<Self>> {
                fullpos_horizontal::$prec_b(values, grid, nfields)
            }
            fn apply_conservative_single_with_mode(
                values: &[Self],
                src: &ConservativeGrid,
                tgt: &ConservativeGrid,
                src_mask: Option<&[bool]>,
                missing_mode: MissingValueMode,
            ) -> Result<Vec<Self>> {
                fullpos_horizontal::$cons_s(values, src, tgt, src_mask, missing_mode)
            }
            fn apply_conservative_batch_with_mode(
                values: &[Self],
                nfields: usize,
                src: &ConservativeGrid,
                tgt: &ConservativeGrid,
                src_mask: Option<&[bool]>,
                missing_mode: MissingValueMode,
            ) -> Result<Vec<Self>> {
                fullpos_horizontal::$cons_b(values, nfields, src, tgt, src_mask, missing_mode)
            }
            fn apply_conservative_2nd_single_with_mode(
                values: &[Self],
                src: &ConservativeGrid,
                tgt: &ConservativeGrid,
                src_mask: Option<&[bool]>,
                limiter: SlopeLimiter,
                missing_mode: MissingValueMode,
            ) -> Result<Vec<Self>> {
                fullpos_horizontal::$cons2_s(values, src, tgt, src_mask, limiter, missing_mode)
            }
            fn apply_conservative_2nd_batch_with_mode(
                values: &[Self],
                nfields: usize,
                src: &ConservativeGrid,
                tgt: &ConservativeGrid,
                src_mask: Option<&[bool]>,
                limiter: SlopeLimiter,
                missing_mode: MissingValueMode,
            ) -> Result<Vec<Self>> {
                fullpos_horizontal::$cons2_b(
                    values,
                    nfields,
                    src,
                    tgt,
                    src_mask,
                    limiter,
                    missing_mode,
                )
            }
            fn apply_mass_weighted_conservative_batch(
                q: &[Self],
                dp_input: MassWeightDpInput<'_, Self>,
                nfields: usize,
                src: &ConservativeGrid,
                tgt: &ConservativeGrid,
                order: u8,
                limiter: SlopeLimiter,
                src_mask: Option<&[bool]>,
                missing_mode: MissingValueMode,
                empty_error: bool,
                empty_fill: f64,
                return_dp: bool,
            ) -> Result<(Vec<Self>, Option<Vec<Self>>)> {
                fullpos_horizontal::$cons_mw(
                    q,
                    dp_input,
                    nfields,
                    src,
                    tgt,
                    order,
                    limiter,
                    src_mask,
                    missing_mode,
                    empty_error,
                    empty_fill,
                    return_dp,
                )
            }
            fn healpix_interpolate_single(
                values: &[Self],
                source: HealpixGridSpec,
                target_lats_rad: &[f64],
                target_lons_rad: &[f64],
                method: HealpixInterpMethod,
            ) -> Result<Vec<Self>> {
                fullpos_horizontal::$hp_s(values, source, target_lats_rad, target_lons_rad, method)
            }
            fn healpix_interpolate_batch(
                values: &[Self],
                nfields: usize,
                source: HealpixGridSpec,
                target_lats_rad: &[f64],
                target_lons_rad: &[f64],
                method: HealpixInterpMethod,
            ) -> Result<Vec<Self>> {
                fullpos_horizontal::$hp_b(
                    values,
                    nfields,
                    source,
                    target_lats_rad,
                    target_lons_rad,
                    method,
                )
            }
            fn healpix_to_healpix_batch(
                values: &[Self],
                nfields: usize,
                source: HealpixGridSpec,
                target: HealpixGridSpec,
                method: HealpixInterpMethod,
            ) -> Result<Vec<Self>> {
                fullpos_horizontal::$hp_hp(values, nfields, source, target, method)
            }
            fn grid_to_healpix_batch(
                values: &[Self],
                nfields: usize,
                source_grid: SourceRowGrid,
                source_lats_rad: &[f64],
                target_hp: HealpixGridSpec,
                method: HealpixInterpMethod,
                polar_mode: PolarMode,
            ) -> Result<Vec<Self>> {
                fullpos_horizontal::$g_hp(
                    values,
                    nfields,
                    source_grid,
                    source_lats_rad,
                    target_hp,
                    method,
                    polar_mode,
                )
            }
            fn apply_knn_single_with_options(
                values: &[Self],
                src_lats_rad: &[f64],
                src_lons_rad: &[f64],
                tgt_lats_rad: &[f64],
                tgt_lons_rad: &[f64],
                pick: KnnPick,
                weighting: DistanceWeighting,
                lsm_weight: Option<&LsmWeightConfig>,
                src_mask: Option<&[bool]>,
                missing_mode: MissingValueMode,
                options: KnnOptions,
            ) -> Result<Vec<Self>> {
                fullpos_horizontal::$knn_s(
                    values,
                    src_lats_rad,
                    src_lons_rad,
                    tgt_lats_rad,
                    tgt_lons_rad,
                    pick,
                    weighting,
                    lsm_weight,
                    src_mask,
                    missing_mode,
                    options,
                )
            }
            fn apply_knn_batch_with_options(
                values: &[Self],
                nfields: usize,
                src_lats_rad: &[f64],
                src_lons_rad: &[f64],
                tgt_lats_rad: &[f64],
                tgt_lons_rad: &[f64],
                pick: KnnPick,
                weighting: DistanceWeighting,
                lsm_weight: Option<&LsmWeightConfig>,
                src_mask: Option<&[bool]>,
                missing_mode: MissingValueMode,
                options: KnnOptions,
            ) -> Result<Vec<Self>> {
                fullpos_horizontal::$knn_b(
                    values,
                    nfields,
                    src_lats_rad,
                    src_lons_rad,
                    tgt_lats_rad,
                    tgt_lons_rad,
                    pick,
                    weighting,
                    lsm_weight,
                    src_mask,
                    missing_mode,
                    options,
                )
            }
            fn apply_restructure_single(
                values: &[Self],
                src_lats_rad: &[f64],
                src_lons_rad: &[f64],
                tgt_lats_rad: &[f64],
                tgt_lons_rad: &[f64],
                max_distance_m: Option<f64>,
                src_mask: Option<&[bool]>,
                fill_value: f64,
            ) -> Result<Vec<Self>> {
                fullpos_horizontal::$rest_s(
                    values,
                    src_lats_rad,
                    src_lons_rad,
                    tgt_lats_rad,
                    tgt_lons_rad,
                    max_distance_m,
                    src_mask,
                    fill_value,
                )
            }
            fn apply_restructure_batch(
                values: &[Self],
                nfields: usize,
                src_lats_rad: &[f64],
                src_lons_rad: &[f64],
                tgt_lats_rad: &[f64],
                tgt_lons_rad: &[f64],
                max_distance_m: Option<f64>,
                src_mask: Option<&[bool]>,
                fill_value: f64,
            ) -> Result<Vec<Self>> {
                fullpos_horizontal::$rest_b(
                    values,
                    nfields,
                    src_lats_rad,
                    src_lons_rad,
                    tgt_lats_rad,
                    tgt_lons_rad,
                    max_distance_m,
                    src_mask,
                    fill_value,
                )
            }
            fn apply_voronoi_single_with_mode(
                values: &[Self],
                src_lats_rad: &[f64],
                src_lons_rad: &[f64],
                tgt_lats_rad: &[f64],
                tgt_lons_rad: &[f64],
                src_weights: Option<&[f64]>,
                src_lsm: Option<&[bool]>,
                tgt_lsm: Option<&[bool]>,
                config: &VoronoiConfig,
                missing_mode: MissingValueMode,
            ) -> Result<Vec<Self>> {
                fullpos_horizontal::$vor_s(
                    values,
                    src_lats_rad,
                    src_lons_rad,
                    tgt_lats_rad,
                    tgt_lons_rad,
                    src_weights,
                    src_lsm,
                    tgt_lsm,
                    config,
                    missing_mode,
                )
            }
            fn apply_voronoi_batch_with_mode(
                values: &[Self],
                nfields: usize,
                src_lats_rad: &[f64],
                src_lons_rad: &[f64],
                tgt_lats_rad: &[f64],
                tgt_lons_rad: &[f64],
                src_weights: Option<&[f64]>,
                src_lsm: Option<&[bool]>,
                tgt_lsm: Option<&[bool]>,
                config: &VoronoiConfig,
                missing_mode: MissingValueMode,
            ) -> Result<Vec<Self>> {
                fullpos_horizontal::$vor_b(
                    values,
                    nfields,
                    src_lats_rad,
                    src_lons_rad,
                    tgt_lats_rad,
                    tgt_lons_rad,
                    src_weights,
                    src_lsm,
                    tgt_lsm,
                    config,
                    missing_mode,
                )
            }
            fn apply_voronoi_stats_single_with_mode(
                values: &[Self],
                src_lats_rad: &[f64],
                src_lons_rad: &[f64],
                tgt_lats_rad: &[f64],
                tgt_lons_rad: &[f64],
                src_weights: Option<&[f64]>,
                src_lsm: Option<&[bool]>,
                tgt_lsm: Option<&[bool]>,
                config: &VoronoiConfig,
                stat: VoronoiStat,
                missing_mode: MissingValueMode,
            ) -> Result<Vec<Self>> {
                fullpos_horizontal::$vors_s(
                    values,
                    src_lats_rad,
                    src_lons_rad,
                    tgt_lats_rad,
                    tgt_lons_rad,
                    src_weights,
                    src_lsm,
                    tgt_lsm,
                    config,
                    stat,
                    missing_mode,
                )
            }
            fn apply_voronoi_stats_batch_with_mode(
                values: &[Self],
                nfields: usize,
                src_lats_rad: &[f64],
                src_lons_rad: &[f64],
                tgt_lats_rad: &[f64],
                tgt_lons_rad: &[f64],
                src_weights: Option<&[f64]>,
                src_lsm: Option<&[bool]>,
                tgt_lsm: Option<&[bool]>,
                config: &VoronoiConfig,
                stat: VoronoiStat,
                missing_mode: MissingValueMode,
            ) -> Result<Vec<Self>> {
                fullpos_horizontal::$vors_b(
                    values,
                    nfields,
                    src_lats_rad,
                    src_lons_rad,
                    tgt_lats_rad,
                    tgt_lons_rad,
                    src_weights,
                    src_lsm,
                    tgt_lsm,
                    config,
                    stat,
                    missing_mode,
                )
            }
            fn fe_apply_single_into_with_mode(
                plan: &FePlan,
                values: &[Self],
                out: &mut [Self],
                mode: FeMissingMode,
            ) -> Result<()> {
                plan.$fe_s(values, out, mode)
            }
            fn fe_apply_batch_into_with_mode(
                plan: &FePlan,
                values: &[Self],
                nfields: usize,
                out: &mut [Self],
                mode: FeMissingMode,
            ) -> Result<()> {
                plan.$fe_b(values, nfields, out, mode)
            }
            fn apply_csr_batch(
                row_ptr: &[u64],
                col_idx: &[u32],
                weights: &[f64],
                n_src: usize,
                values: &[Self],
                nfields: usize,
                src_mask: Option<&[bool]>,
                missing_mode: MissingValueMode,
            ) -> Result<Vec<Self>> {
                fullpos_horizontal::$csr_b(
                    row_ptr,
                    col_idx,
                    weights,
                    n_src,
                    values,
                    nfields,
                    src_mask,
                    missing_mode,
                )
            }
            fn apply_csr_into_slice(
                row_ptr: &[u64],
                col_idx: &[u32],
                weights: &[f64],
                n_src: usize,
                values: &[Self],
                nfields: usize,
                src_mask: Option<&[bool]>,
                missing_mode: MissingValueMode,
                out: &mut [Self],
            ) -> Result<()> {
                fullpos_horizontal::$csr_i(
                    row_ptr,
                    col_idx,
                    weights,
                    n_src,
                    values,
                    nfields,
                    src_mask,
                    missing_mode,
                    out,
                )
            }
            fn apply_quadratic12_monotonic_stencil_batch(
                col_idx: &[u32],
                weights: &[f64],
                n_src: usize,
                values: &[Self],
                nfields: usize,
                src_mask: Option<&[bool]>,
                missing_mode: MissingValueMode,
            ) -> Result<Vec<Self>> {
                fullpos_horizontal::$q12(
                    col_idx,
                    weights,
                    n_src,
                    values,
                    nfields,
                    src_mask,
                    missing_mode,
                )
            }
        }
    };
}

impl_horizontal_dispatch!(
    f32,
    fpint4_kernel_f32,
    fpint12_kernel_f32,
    fpint4x_kernel_f32,
    fpavg_kernel_f32,
    fpnear_kernel_f32,
    horizontal_regular_kernel_for_grid_with_polar_mode_f32,
    horizontal_regular_kernel_batch_for_grid_with_polar_mode_f32,
    horizontal_regular_kernel_batch_field_major_for_grid_with_polar_mode_f32,
    apply_batch_field_major_into_f32,
    horizontal_halo_kernel_for_grid_f32,
    horizontal_halo_kernel_batch_for_grid_f32,
    horizontal_masked_kernel_for_grid_f32,
    horizontal_masked_kernel_batch_field_major_for_grid_f32,
    correct_surface_orography_with_constants_f32,
    clip_physical_field_f32,
    fphor12_clip_f32,
    diagnose_surface_achmt_with_constants_f32,
    diagnose_sim_ref_max_f32,
    diagnose_simulated_reflectivity_f32,
    rotate_vector_field_f32,
    rotate_tensor_field_f32,
    modify_precipitation_field_f32,
    modify_precipitation_field_batch_f32,
    apply_conservative_single_with_mode_f32,
    apply_conservative_batch_with_mode_f32,
    apply_conservative_2nd_single_with_mode_f32,
    apply_conservative_2nd_batch_with_mode_f32,
    apply_mass_weighted_conservative_batch_f32,
    healpix_interpolate_single_f32,
    healpix_interpolate_batch_f32,
    healpix_to_healpix_batch_f32,
    grid_to_healpix_batch_f32,
    apply_knn_single_with_options_f32,
    apply_knn_batch_with_options_f32,
    apply_restructure_single_f32,
    apply_restructure_batch_f32,
    apply_voronoi_single_with_mode_f32,
    apply_voronoi_batch_with_mode_f32,
    apply_voronoi_stats_single_with_mode_f32,
    apply_voronoi_stats_batch_with_mode_f32,
    apply_single_into_with_mode_f32,
    apply_batch_into_with_mode_f32,
    apply_csr_batch_f32,
    apply_csr_into_slice_f32,
    apply_quadratic12_monotonic_stencil_batch_f32
);

impl_horizontal_dispatch!(
    f64,
    fpint4_kernel_f64,
    fpint12_kernel_f64,
    fpint4x_kernel_f64,
    fpavg_kernel_f64,
    fpnear_kernel_f64,
    horizontal_regular_kernel_for_grid_with_polar_mode_f64,
    horizontal_regular_kernel_batch_for_grid_with_polar_mode_f64,
    horizontal_regular_kernel_batch_field_major_for_grid_with_polar_mode_f64,
    apply_batch_field_major_into_f64,
    horizontal_halo_kernel_for_grid_f64,
    horizontal_halo_kernel_batch_for_grid_f64,
    horizontal_masked_kernel_for_grid_f64,
    horizontal_masked_kernel_batch_field_major_for_grid_f64,
    correct_surface_orography_with_constants_f64,
    clip_physical_field_f64,
    fphor12_clip_f64,
    diagnose_surface_achmt_with_constants_f64,
    diagnose_sim_ref_max_f64,
    diagnose_simulated_reflectivity_f64,
    rotate_vector_field_f64,
    rotate_tensor_field_f64,
    modify_precipitation_field_f64,
    modify_precipitation_field_batch_f64,
    apply_conservative_single_with_mode_f64,
    apply_conservative_batch_with_mode_f64,
    apply_conservative_2nd_single_with_mode_f64,
    apply_conservative_2nd_batch_with_mode_f64,
    apply_mass_weighted_conservative_batch_f64,
    healpix_interpolate_single_f64,
    healpix_interpolate_batch_f64,
    healpix_to_healpix_batch_f64,
    grid_to_healpix_batch_f64,
    apply_knn_single_with_options_f64,
    apply_knn_batch_with_options_f64,
    apply_restructure_single_f64,
    apply_restructure_batch_f64,
    apply_voronoi_single_with_mode_f64,
    apply_voronoi_batch_with_mode_f64,
    apply_voronoi_stats_single_with_mode_f64,
    apply_voronoi_stats_batch_with_mode_f64,
    apply_single_into_with_mode_f64,
    apply_batch_into_with_mode_f64,
    apply_csr_batch_f64,
    apply_csr_into_slice_f64,
    apply_quadratic12_monotonic_stencil_batch_f64
);
