//! Concrete `opt-level = 3` dispatch entry points for `fullpos-horizontal` kernels.

use fullpos_core::{FullposFloat, HealpixGridSpec, Result, ThermodynamicConstants};
use fullpos_horizontal::area::{Bbox2DCropPlan, ReducedGaussianCropPlan, Regular2DCropPlan};
use fullpos_horizontal::conservative_fct::CaasAuxSlice;
use fullpos_horizontal::fe::FeMissingMode;
use fullpos_horizontal::gridbox_stats::{GridBoxStat, GridBoxStatsOptions};
use fullpos_horizontal::nabla::NablaPlan;
use fullpos_horizontal::plan::RegularHorizontalPlan;
use fullpos_horizontal::vector::ZeroAllocFloat;
use fullpos_horizontal::{
    AchmtDiagnostics, AchmtOptions, CGridRegridMethod, CGridTarget, CGridView, ClipFieldOptions,
    CoastlineMode, CoastlineSlip, ConservativeGrid, DistanceWeighting, E3Slice, FePlan,
    Fphor12Mode, Fpint12Inputs, Fpint4Inputs, Fpint4xInputs, HaloKernelInputs, HealpixInterpMethod,
    HorizontalSurfaceConstants, InterpolationMethod, KnnOptions, KnnPick, LsmWeightConfig,
    MaskedApplyOptions, MassWeightDpInput, MissingValueMode, MonotonicMode, NablaOptions,
    OrographyCorrectionOptions, OrographyCorrectionOutput, PhysicalFieldKind, PolarMode,
    PropertyPreservationOptions, SimRefMaxOptions, SimReflectivityConfig, SlopeLimiter,
    SourceRowGrid, StaggerWeighting, VoronoiConfig, VoronoiStat,
};

/// Sealed float trait dispatching `fullpos-horizontal` kernels to concrete `#[inline(never)]`
/// `f32`/`f64` instantiations compiled at `opt-level = 3`.
pub trait HorizontalFloat: FullposFloat + ZeroAllocFloat + Sized {
    #[allow(clippy::too_many_arguments)]
    fn crop_regular_2d_batch(
        values: &[Self],
        n_outer: usize,
        nlat: usize,
        nlon: usize,
        plan: &Regular2DCropPlan,
    ) -> Result<Vec<Self>>;
    #[allow(clippy::too_many_arguments)]
    fn roll_regular_longitude_batch(
        values: &[Self],
        n_outer: usize,
        nlat: usize,
        nlon: usize,
        lons: &[f64],
        target_west: f64,
    ) -> Result<(Vec<Self>, Vec<f64>)>;
    #[allow(clippy::too_many_arguments)]
    fn crop_reduced_gaussian_batch(
        values: &[Self],
        n_outer: usize,
        npts_in: usize,
        plan: &ReducedGaussianCropPlan,
    ) -> Result<Vec<Self>>;
    #[allow(clippy::too_many_arguments)]
    fn shift_reduced_gaussian_longitude_batch(
        values: &[Self],
        n_outer: usize,
        npts: usize,
        pl: &[usize],
        ring_first_lons: Option<&[f64]>,
        target_west: f64,
        compute_coords: bool,
    ) -> Result<(Vec<Self>, Option<Vec<f64>>)>;
    #[allow(clippy::too_many_arguments)]
    fn crop_indexed_1d_batch(
        values: &[Self],
        n_outer: usize,
        npts_in: usize,
        indices: &[usize],
    ) -> Result<Vec<Self>>;
    #[allow(clippy::too_many_arguments)]
    fn crop_2d_bbox_batch(
        values: &[Self],
        n_outer: usize,
        ny: usize,
        nx: usize,
        plan: &Bbox2DCropPlan,
        mask_outside: bool,
    ) -> Result<Vec<Self>>;
    #[allow(clippy::too_many_arguments)]
    fn apply_conservative_batch_with_mode(
        values: &[Self],
        nfields: usize,
        src: &ConservativeGrid,
        tgt: &ConservativeGrid,
        src_mask: Option<&[bool]>,
        missing_mode: MissingValueMode,
    ) -> Result<Vec<Self>>;
    #[allow(clippy::too_many_arguments)]
    fn apply_conservative_single_with_mode(
        values: &[Self],
        src: &ConservativeGrid,
        tgt: &ConservativeGrid,
        src_mask: Option<&[bool]>,
        missing_mode: MissingValueMode,
    ) -> Result<Vec<Self>>;
    #[allow(clippy::too_many_arguments)]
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
    #[allow(clippy::too_many_arguments)]
    fn apply_conservative_2nd_batch_with_mode(
        values: &[Self],
        nfields: usize,
        src: &ConservativeGrid,
        tgt: &ConservativeGrid,
        src_mask: Option<&[bool]>,
        limiter: SlopeLimiter,
        missing_mode: MissingValueMode,
    ) -> Result<Vec<Self>>;
    #[allow(clippy::too_many_arguments)]
    fn apply_conservative_2nd_single_with_mode(
        values: &[Self],
        src: &ConservativeGrid,
        tgt: &ConservativeGrid,
        src_mask: Option<&[bool]>,
        limiter: SlopeLimiter,
        missing_mode: MissingValueMode,
    ) -> Result<Vec<Self>>;
    #[allow(clippy::too_many_arguments)]
    fn apply_conservative_fct_batch(
        values: &[Self],
        nfields: usize,
        src: &ConservativeGrid,
        tgt: &ConservativeGrid,
        order: u8,
        limiter: SlopeLimiter,
        src_mask: Option<&[bool]>,
        missing_mode: MissingValueMode,
        options: &PropertyPreservationOptions,
    ) -> Result<Vec<Self>>;
    #[allow(clippy::too_many_arguments)]
    fn apply_mass_weighted_conservative_fct_batch(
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
        options: &PropertyPreservationOptions,
    ) -> Result<(Vec<Self>, Option<Vec<Self>>)>;
    #[allow(clippy::too_many_arguments)]
    fn apply_caas_filter_batch_slices(
        values: &[Self],
        nfields: usize,
        n_pts: usize,
        weights: Option<CaasAuxSlice<'_>>,
        lo_arr: Option<CaasAuxSlice<'_>>,
        hi_arr: Option<CaasAuxSlice<'_>>,
        use_global_bounds: bool,
        min_val: Option<f64>,
        max_val: Option<f64>,
    ) -> Result<Vec<Self>>;
    #[allow(clippy::too_many_arguments)]
    fn fe_apply_single_into_with_mode(
        plan: &FePlan,
        values: &[Self],
        out: &mut [Self],
        mode: FeMissingMode,
    ) -> Result<()>;
    #[allow(clippy::too_many_arguments)]
    fn fe_apply_batch_into_with_mode(
        plan: &FePlan,
        values: &[Self],
        nfields: usize,
        out: &mut [Self],
        mode: FeMissingMode,
    ) -> Result<()>;
    #[allow(clippy::too_many_arguments)]
    fn frame_mask_2d_batch(
        values: &[Self],
        nfields: usize,
        ny: usize,
        nx: usize,
        frame: usize,
        fill_value: Self,
    ) -> Result<Vec<Self>>;
    #[allow(clippy::too_many_arguments)]
    fn frame_extract_2d_batch(
        values: &[Self],
        nfields: usize,
        ny: usize,
        nx: usize,
        frame: usize,
    ) -> Result<Vec<Self>>;
    #[allow(clippy::too_many_arguments)]
    fn frame_expand_2d_batch(
        frame_values: &[Self],
        nfields: usize,
        ny: usize,
        nx: usize,
        frame: usize,
        fill_value: Self,
    ) -> Result<Vec<Self>>;
    #[allow(clippy::too_many_arguments)]
    fn frame_mask_reduced_batch(
        values: &[Self],
        nfields: usize,
        pl: &[usize],
        frame: usize,
        fill_value: Self,
    ) -> Result<Vec<Self>>;
    #[allow(clippy::too_many_arguments)]
    fn frame_extract_reduced_batch(
        values: &[Self],
        nfields: usize,
        pl: &[usize],
        frame: usize,
    ) -> Result<Vec<Self>>;
    #[allow(clippy::too_many_arguments)]
    fn frame_expand_reduced_batch(
        frame_values: &[Self],
        nfields: usize,
        pl: &[usize],
        frame: usize,
        fill_value: Self,
    ) -> Result<Vec<Self>>;
    #[allow(clippy::too_many_arguments)]
    fn apply_gridbox_stats_single_with_mode(
        values: &[Self],
        src: &ConservativeGrid,
        tgt: &ConservativeGrid,
        src_mask: Option<&[bool]>,
        stat: GridBoxStat,
        options: &GridBoxStatsOptions,
        missing_mode: MissingValueMode,
    ) -> Result<Vec<Self>>;
    #[allow(clippy::too_many_arguments)]
    fn apply_gridbox_stats_batch_with_mode(
        values: &[Self],
        nfields: usize,
        src: &ConservativeGrid,
        tgt: &ConservativeGrid,
        src_mask: Option<&[bool]>,
        stat: GridBoxStat,
        options: &GridBoxStatsOptions,
        missing_mode: MissingValueMode,
    ) -> Result<Vec<Self>>;
    #[allow(clippy::too_many_arguments)]
    fn healpix_interpolate_single(
        values: &[Self],
        source: HealpixGridSpec,
        target_lats_rad: &[f64],
        target_lons_rad: &[f64],
        method: HealpixInterpMethod,
    ) -> Result<Vec<Self>>;
    #[allow(clippy::too_many_arguments)]
    fn healpix_interpolate_batch(
        values: &[Self],
        nfields: usize,
        source: HealpixGridSpec,
        target_lats_rad: &[f64],
        target_lons_rad: &[f64],
        method: HealpixInterpMethod,
    ) -> Result<Vec<Self>>;
    #[allow(clippy::too_many_arguments)]
    fn healpix_to_healpix_batch(
        values: &[Self],
        nfields: usize,
        source: HealpixGridSpec,
        target: HealpixGridSpec,
        method: HealpixInterpMethod,
    ) -> Result<Vec<Self>>;
    #[allow(clippy::too_many_arguments)]
    fn grid_to_healpix_batch(
        values: &[Self],
        nfields: usize,
        source_grid: SourceRowGrid,
        source_lats_rad: &[f64],
        target_hp: HealpixGridSpec,
        method: HealpixInterpMethod,
        polar_mode: PolarMode,
    ) -> Result<Vec<Self>>;
    #[allow(clippy::too_many_arguments)]
    fn fpint4_kernel(inputs: &Fpint4Inputs<'_, Self>) -> Result<Vec<Self>>;
    #[allow(clippy::too_many_arguments)]
    fn fpint12_kernel(inputs: &Fpint12Inputs<'_, Self>) -> Result<Vec<Self>>;
    #[allow(clippy::too_many_arguments)]
    fn fpint4x_kernel(inputs: &Fpint4xInputs<'_, Self>) -> Result<Vec<Self>>;
    #[allow(clippy::too_many_arguments)]
    fn fpavg_kernel(inputs: &HaloKernelInputs<'_, Self>) -> Result<Vec<Self>>;
    #[allow(clippy::too_many_arguments)]
    fn fpnear_kernel(inputs: &HaloKernelInputs<'_, Self>) -> Result<Vec<Self>>;
    #[allow(clippy::too_many_arguments)]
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
    #[allow(clippy::too_many_arguments)]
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
    #[allow(clippy::too_many_arguments)]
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
    #[allow(clippy::too_many_arguments)]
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
    #[allow(clippy::too_many_arguments)]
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
    #[allow(clippy::too_many_arguments)]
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
    #[allow(clippy::too_many_arguments)]
    fn nabla_gradient_batch(
        plan: &NablaPlan,
        values: &[Self],
        nfields: usize,
        src_mask: Option<&[bool]>,
        options: NablaOptions,
    ) -> Result<(Vec<Self>, Vec<Self>)>;
    #[allow(clippy::too_many_arguments)]
    fn nabla_divergence_batch(
        plan: &NablaPlan,
        u: &[Self],
        v: &[Self],
        nfields: usize,
        src_mask: Option<&[bool]>,
        options: NablaOptions,
    ) -> Result<Vec<Self>>;
    #[allow(clippy::too_many_arguments)]
    fn nabla_curl_batch(
        plan: &NablaPlan,
        u: &[Self],
        v: &[Self],
        nfields: usize,
        src_mask: Option<&[bool]>,
        options: NablaOptions,
    ) -> Result<Vec<Self>>;
    #[allow(clippy::too_many_arguments)]
    fn nabla_laplacian_batch(
        plan: &NablaPlan,
        values: &[Self],
        nfields: usize,
        src_mask: Option<&[bool]>,
        options: NablaOptions,
    ) -> Result<Vec<Self>>;
    #[allow(clippy::too_many_arguments)]
    fn cgrid_divergence(
        u: &[Self],
        v: &[Self],
        n_outer: usize,
        grid: &CGridView<'_>,
        e3u: E3Slice<'_>,
        e3v: E3Slice<'_>,
        e3t: E3Slice<'_>,
    ) -> Result<Vec<Self>>;
    #[allow(clippy::too_many_arguments)]
    fn cgrid_vorticity(
        u: &[Self],
        v: &[Self],
        n_outer: usize,
        grid: &CGridView<'_>,
        slip: CoastlineSlip,
    ) -> Result<Vec<Self>>;
    #[allow(clippy::too_many_arguments)]
    fn cgrid_to_agrid(
        u: &[Self],
        v: &[Self],
        n_outer: usize,
        grid: &CGridView<'_>,
        weighting: StaggerWeighting,
        coastline_mode: CoastlineMode,
        rotate_to_geographic: bool,
        e3u: E3Slice<'_>,
        e3v: E3Slice<'_>,
    ) -> Result<(Vec<Self>, Vec<Self>)>;
    #[allow(clippy::too_many_arguments)]
    fn agrid_to_cgrid(
        u_t: &[Self],
        v_t: &[Self],
        n_outer: usize,
        grid: &CGridView<'_>,
        geographic: bool,
        weighting: StaggerWeighting,
        dry_value: f64,
    ) -> Result<(Vec<Self>, Vec<Self>)>;
    #[allow(clippy::too_many_arguments)]
    fn regrid_cgrid_vector(
        u: &[Self],
        v: &[Self],
        n_outer: usize,
        src: &CGridView<'_>,
        tgt: &CGridTarget<'_>,
        method: CGridRegridMethod,
        missing_mode: MissingValueMode,
        weighting: StaggerWeighting,
        coastline_mode: CoastlineMode,
        e3u: E3Slice<'_>,
        e3v: E3Slice<'_>,
        tgt_mask_a: Option<&[bool]>,
    ) -> Result<(Vec<Self>, Vec<Self>)>;
    #[allow(clippy::too_many_arguments)]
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
    #[allow(clippy::too_many_arguments)]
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
    #[allow(clippy::too_many_arguments)]
    fn clip_physical_field(
        values: &[Self],
        kind: PhysicalFieldKind,
        options: ClipFieldOptions<'_, Self>,
    ) -> Result<Vec<Self>>;
    #[allow(clippy::too_many_arguments)]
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
    #[allow(clippy::too_many_arguments)]
    fn modify_precipitation_field(values: &[Self], grid: &SourceRowGrid) -> Result<Vec<Self>>;
    #[allow(clippy::too_many_arguments)]
    fn modify_precipitation_field_batch(
        values: &[Self],
        grid: &SourceRowGrid,
        nfields: usize,
    ) -> Result<Vec<Self>>;
    #[allow(clippy::too_many_arguments)]
    fn diagnose_sim_ref_max(
        reflectivity: &[Self],
        geopotential: &[Self],
        orography: Option<&[Self]>,
        n_outer: usize,
        nlev: usize,
        n_inner: usize,
        options: SimRefMaxOptions,
    ) -> Result<Vec<Self>>;
    #[allow(clippy::too_many_arguments)]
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
    #[allow(clippy::too_many_arguments)]
    fn regular_plan_apply_batch_field_major_into(
        plan: &RegularHorizontalPlan,
        values: &[Self],
        nfields: usize,
        out: &mut [Self],
    ) -> Result<()>;
    #[allow(clippy::too_many_arguments)]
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
    #[allow(clippy::too_many_arguments)]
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
    #[allow(clippy::too_many_arguments)]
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
    #[allow(clippy::too_many_arguments)]
    fn horizontal_halo_kernel_for_grid(
        values: &[Self],
        source_grid: SourceRowGrid,
        source_lats: &[f64],
        target_lats: &[f64],
        target_lons: &[f64],
        method: InterpolationMethod,
        kslwide: usize,
    ) -> Result<Vec<Self>>;
    #[allow(clippy::too_many_arguments)]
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
    #[allow(clippy::too_many_arguments)]
    fn rotate_vector_field(
        u: &[Self],
        v: &[Self],
        cos_alpha: &[Self],
        sin_alpha: &[Self],
        inverse: bool,
    ) -> Result<(Vec<Self>, Vec<Self>)>;
    #[allow(clippy::too_many_arguments)]
    fn rotate_tensor_field(
        t11: &[Self],
        t12: &[Self],
        t22: &[Self],
        cos_alpha: &[Self],
        sin_alpha: &[Self],
        inverse: bool,
    ) -> Result<(Vec<Self>, Vec<Self>, Vec<Self>)>;
    #[allow(clippy::too_many_arguments)]
    fn uv_to_cartesian_3d(
        u: &[Self],
        v: &[Self],
        lats_rad: &[f64],
        lons_rad: &[f64],
        nfields: usize,
    ) -> Result<(Vec<Self>, Vec<Self>, Vec<Self>)>;
    #[allow(clippy::too_many_arguments)]
    fn cartesian_3d_to_uv(
        vx: &[Self],
        vy: &[Self],
        vz: &[Self],
        lats_rad: &[f64],
        lons_rad: &[f64],
        nfields: usize,
    ) -> Result<(Vec<Self>, Vec<Self>)>;
    #[allow(clippy::too_many_arguments)]
    fn apply_weights_csr_vector(
        row_ptr: &[u64],
        col_idx: &[u32],
        weights: &[f64],
        n_src: usize,
        src_lats_rad: &[f64],
        src_lons_rad: &[f64],
        tgt_lats_rad: &[f64],
        tgt_lons_rad: &[f64],
        u_values: &[Self],
        v_values: &[Self],
        nfields: usize,
        src_mask: Option<&[bool]>,
        missing_mode: MissingValueMode,
        src_rot_cos_sin: Option<(&[f64], &[f64])>,
        tgt_rot_cos_sin: Option<(&[f64], &[f64])>,
    ) -> Result<(Vec<Self>, Vec<Self>)>;
    #[allow(clippy::too_many_arguments)]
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
    #[allow(clippy::too_many_arguments)]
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
    #[allow(clippy::too_many_arguments)]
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
    #[allow(clippy::too_many_arguments)]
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
    #[allow(clippy::too_many_arguments)]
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
    #[allow(clippy::too_many_arguments)]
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
    #[allow(clippy::too_many_arguments)]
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

macro_rules! impl_horizontal_float {
    ($T:ty) => {
        impl HorizontalFloat for $T {
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn crop_regular_2d_batch(values: &[$T], n_outer: usize, nlat: usize, nlon: usize, plan: &Regular2DCropPlan) -> Result<Vec<$T>> {
                fullpos_horizontal::area::crop_regular_2d_batch::<$T>(values, n_outer, nlat, nlon, plan)
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn roll_regular_longitude_batch(values: &[$T], n_outer: usize, nlat: usize, nlon: usize, lons: &[f64], target_west: f64) -> Result<(Vec<$T>, Vec<f64>)> {
                fullpos_horizontal::area::roll_regular_longitude_batch::<$T>(values, n_outer, nlat, nlon, lons, target_west)
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn crop_reduced_gaussian_batch(values: &[$T], n_outer: usize, npts_in: usize, plan: &ReducedGaussianCropPlan) -> Result<Vec<$T>> {
                fullpos_horizontal::area::crop_reduced_gaussian_batch::<$T>(values, n_outer, npts_in, plan)
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn shift_reduced_gaussian_longitude_batch(values: &[$T], n_outer: usize, npts: usize, pl: &[usize], ring_first_lons: Option<&[f64]>, target_west: f64, compute_coords: bool) -> Result<(Vec<$T>, Option<Vec<f64>>)> {
                fullpos_horizontal::area::shift_reduced_gaussian_longitude_batch::<$T>(values, n_outer, npts, pl, ring_first_lons, target_west, compute_coords)
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn crop_indexed_1d_batch(values: &[$T], n_outer: usize, npts_in: usize, indices: &[usize]) -> Result<Vec<$T>> {
                fullpos_horizontal::area::crop_indexed_1d_batch::<$T>(values, n_outer, npts_in, indices)
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn crop_2d_bbox_batch(values: &[$T], n_outer: usize, ny: usize, nx: usize, plan: &Bbox2DCropPlan, mask_outside: bool) -> Result<Vec<$T>> {
                fullpos_horizontal::area::crop_2d_bbox_batch::<$T>(values, n_outer, ny, nx, plan, mask_outside)
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn apply_conservative_batch_with_mode(values: &[$T], nfields: usize, src: &ConservativeGrid, tgt: &ConservativeGrid, src_mask: Option<&[bool]>, missing_mode: MissingValueMode) -> Result<Vec<$T>> {
                fullpos_horizontal::apply_conservative_batch_with_mode::<$T>(values, nfields, src, tgt, src_mask, missing_mode)
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn apply_conservative_single_with_mode(values: &[$T], src: &ConservativeGrid, tgt: &ConservativeGrid, src_mask: Option<&[bool]>, missing_mode: MissingValueMode) -> Result<Vec<$T>> {
                fullpos_horizontal::apply_conservative_single_with_mode::<$T>(values, src, tgt, src_mask, missing_mode)
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn apply_mass_weighted_conservative_batch(q: &[$T], dp_input: MassWeightDpInput<'_, $T>, nfields: usize, src: &ConservativeGrid, tgt: &ConservativeGrid, order: u8, limiter: SlopeLimiter, src_mask: Option<&[bool]>, missing_mode: MissingValueMode, empty_error: bool, empty_fill: f64, return_dp: bool) -> Result<(Vec<$T>, Option<Vec<$T>>)> {
                fullpos_horizontal::apply_mass_weighted_conservative_batch::<$T>(q, dp_input, nfields, src, tgt, order, limiter, src_mask, missing_mode, empty_error, empty_fill, return_dp)
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn apply_conservative_2nd_batch_with_mode(values: &[$T], nfields: usize, src: &ConservativeGrid, tgt: &ConservativeGrid, src_mask: Option<&[bool]>, limiter: SlopeLimiter, missing_mode: MissingValueMode) -> Result<Vec<$T>> {
                fullpos_horizontal::apply_conservative_2nd_batch_with_mode::<$T>(values, nfields, src, tgt, src_mask, limiter, missing_mode)
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn apply_conservative_2nd_single_with_mode(values: &[$T], src: &ConservativeGrid, tgt: &ConservativeGrid, src_mask: Option<&[bool]>, limiter: SlopeLimiter, missing_mode: MissingValueMode) -> Result<Vec<$T>> {
                fullpos_horizontal::apply_conservative_2nd_single_with_mode::<$T>(values, src, tgt, src_mask, limiter, missing_mode)
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn apply_conservative_fct_batch(values: &[$T], nfields: usize, src: &ConservativeGrid, tgt: &ConservativeGrid, order: u8, limiter: SlopeLimiter, src_mask: Option<&[bool]>, missing_mode: MissingValueMode, options: &PropertyPreservationOptions) -> Result<Vec<$T>> {
                fullpos_horizontal::conservative_fct::apply_conservative_fct_batch::<$T>(values, nfields, src, tgt, order, limiter, src_mask, missing_mode, options)
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn apply_mass_weighted_conservative_fct_batch(q: &[$T], dp_input: MassWeightDpInput<'_, $T>, nfields: usize, src: &ConservativeGrid, tgt: &ConservativeGrid, order: u8, limiter: SlopeLimiter, src_mask: Option<&[bool]>, missing_mode: MissingValueMode, empty_error: bool, empty_fill: f64, return_dp: bool, options: &PropertyPreservationOptions) -> Result<(Vec<$T>, Option<Vec<$T>>)> {
                fullpos_horizontal::conservative_fct::apply_mass_weighted_conservative_fct_batch::<$T>(q, dp_input, nfields, src, tgt, order, limiter, src_mask, missing_mode, empty_error, empty_fill, return_dp, options)
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn apply_caas_filter_batch_slices(values: &[$T], nfields: usize, n_pts: usize, weights: Option<CaasAuxSlice<'_>>, lo_arr: Option<CaasAuxSlice<'_>>, hi_arr: Option<CaasAuxSlice<'_>>, use_global_bounds: bool, min_val: Option<f64>, max_val: Option<f64>) -> Result<Vec<$T>> {
                fullpos_horizontal::conservative_fct::apply_caas_filter_batch_slices::<$T>(values, nfields, n_pts, weights, lo_arr, hi_arr, use_global_bounds, min_val, max_val)
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn fe_apply_single_into_with_mode(plan: &FePlan, values: &[$T], out: &mut [$T], mode: FeMissingMode) -> Result<()> {
                plan.apply_single_into_with_mode::<$T>(values, out, mode)
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn fe_apply_batch_into_with_mode(plan: &FePlan, values: &[$T], nfields: usize, out: &mut [$T], mode: FeMissingMode) -> Result<()> {
                plan.apply_batch_into_with_mode::<$T>(values, nfields, out, mode)
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn frame_mask_2d_batch(values: &[$T], nfields: usize, ny: usize, nx: usize, frame: usize, fill_value: $T) -> Result<Vec<$T>> {
                fullpos_horizontal::frame::frame_mask_2d_batch::<$T>(values, nfields, ny, nx, frame, fill_value)
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn frame_extract_2d_batch(values: &[$T], nfields: usize, ny: usize, nx: usize, frame: usize) -> Result<Vec<$T>> {
                fullpos_horizontal::frame::frame_extract_2d_batch::<$T>(values, nfields, ny, nx, frame)
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn frame_expand_2d_batch(frame_values: &[$T], nfields: usize, ny: usize, nx: usize, frame: usize, fill_value: $T) -> Result<Vec<$T>> {
                fullpos_horizontal::frame::frame_expand_2d_batch::<$T>(frame_values, nfields, ny, nx, frame, fill_value)
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn frame_mask_reduced_batch(values: &[$T], nfields: usize, pl: &[usize], frame: usize, fill_value: $T) -> Result<Vec<$T>> {
                fullpos_horizontal::frame::frame_mask_reduced_batch::<$T>(values, nfields, pl, frame, fill_value)
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn frame_extract_reduced_batch(values: &[$T], nfields: usize, pl: &[usize], frame: usize) -> Result<Vec<$T>> {
                fullpos_horizontal::frame::frame_extract_reduced_batch::<$T>(values, nfields, pl, frame)
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn frame_expand_reduced_batch(frame_values: &[$T], nfields: usize, pl: &[usize], frame: usize, fill_value: $T) -> Result<Vec<$T>> {
                fullpos_horizontal::frame::frame_expand_reduced_batch::<$T>(frame_values, nfields, pl, frame, fill_value)
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn apply_gridbox_stats_single_with_mode(values: &[$T], src: &ConservativeGrid, tgt: &ConservativeGrid, src_mask: Option<&[bool]>, stat: GridBoxStat, options: &GridBoxStatsOptions, missing_mode: MissingValueMode) -> Result<Vec<$T>> {
                fullpos_horizontal::gridbox_stats::apply_gridbox_stats_single_with_mode::<$T>(values, src, tgt, src_mask, stat, options, missing_mode)
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn apply_gridbox_stats_batch_with_mode(values: &[$T], nfields: usize, src: &ConservativeGrid, tgt: &ConservativeGrid, src_mask: Option<&[bool]>, stat: GridBoxStat, options: &GridBoxStatsOptions, missing_mode: MissingValueMode) -> Result<Vec<$T>> {
                fullpos_horizontal::gridbox_stats::apply_gridbox_stats_batch_with_mode::<$T>(values, nfields, src, tgt, src_mask, stat, options, missing_mode)
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn healpix_interpolate_single(values: &[$T], source: HealpixGridSpec, target_lats_rad: &[f64], target_lons_rad: &[f64], method: HealpixInterpMethod) -> Result<Vec<$T>> {
                fullpos_horizontal::healpix_interpolate_single::<$T>(values, source, target_lats_rad, target_lons_rad, method)
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn healpix_interpolate_batch(values: &[$T], nfields: usize, source: HealpixGridSpec, target_lats_rad: &[f64], target_lons_rad: &[f64], method: HealpixInterpMethod) -> Result<Vec<$T>> {
                fullpos_horizontal::healpix_interpolate_batch::<$T>(values, nfields, source, target_lats_rad, target_lons_rad, method)
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn healpix_to_healpix_batch(values: &[$T], nfields: usize, source: HealpixGridSpec, target: HealpixGridSpec, method: HealpixInterpMethod) -> Result<Vec<$T>> {
                fullpos_horizontal::healpix_to_healpix_batch::<$T>(values, nfields, source, target, method)
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn grid_to_healpix_batch(values: &[$T], nfields: usize, source_grid: SourceRowGrid, source_lats_rad: &[f64], target_hp: HealpixGridSpec, method: HealpixInterpMethod, polar_mode: PolarMode) -> Result<Vec<$T>> {
                fullpos_horizontal::grid_to_healpix_batch::<$T>(values, nfields, source_grid, source_lats_rad, target_hp, method, polar_mode)
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn fpint4_kernel(inputs: &Fpint4Inputs<'_, $T>) -> Result<Vec<$T>> {
                fullpos_horizontal::fpint4_kernel::<$T>(inputs)
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn fpint12_kernel(inputs: &Fpint12Inputs<'_, $T>) -> Result<Vec<$T>> {
                fullpos_horizontal::fpint12_kernel::<$T>(inputs)
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn fpint4x_kernel(inputs: &Fpint4xInputs<'_, $T>) -> Result<Vec<$T>> {
                fullpos_horizontal::fpint4x_kernel::<$T>(inputs)
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn fpavg_kernel(inputs: &HaloKernelInputs<'_, $T>) -> Result<Vec<$T>> {
                fullpos_horizontal::fpavg_kernel::<$T>(inputs)
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn fpnear_kernel(inputs: &HaloKernelInputs<'_, $T>) -> Result<Vec<$T>> {
                fullpos_horizontal::fpnear_kernel::<$T>(inputs)
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn apply_knn_single_with_options(values: &[$T], src_lats_rad: &[f64], src_lons_rad: &[f64], tgt_lats_rad: &[f64], tgt_lons_rad: &[f64], pick: KnnPick, weighting: DistanceWeighting, lsm_weight: Option<&LsmWeightConfig>, src_mask: Option<&[bool]>, missing_mode: MissingValueMode, options: KnnOptions) -> Result<Vec<$T>> {
                fullpos_horizontal::apply_knn_single_with_options::<$T>(values, src_lats_rad, src_lons_rad, tgt_lats_rad, tgt_lons_rad, pick, weighting, lsm_weight, src_mask, missing_mode, options)
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn apply_knn_batch_with_options(values: &[$T], nfields: usize, src_lats_rad: &[f64], src_lons_rad: &[f64], tgt_lats_rad: &[f64], tgt_lons_rad: &[f64], pick: KnnPick, weighting: DistanceWeighting, lsm_weight: Option<&LsmWeightConfig>, src_mask: Option<&[bool]>, missing_mode: MissingValueMode, options: KnnOptions) -> Result<Vec<$T>> {
                fullpos_horizontal::apply_knn_batch_with_options::<$T>(values, nfields, src_lats_rad, src_lons_rad, tgt_lats_rad, tgt_lons_rad, pick, weighting, lsm_weight, src_mask, missing_mode, options)
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn apply_restructure_single(values: &[$T], src_lats_rad: &[f64], src_lons_rad: &[f64], tgt_lats_rad: &[f64], tgt_lons_rad: &[f64], max_distance_m: Option<f64>, src_mask: Option<&[bool]>, fill_value: f64) -> Result<Vec<$T>> {
                fullpos_horizontal::apply_restructure_single::<$T>(values, src_lats_rad, src_lons_rad, tgt_lats_rad, tgt_lons_rad, max_distance_m, src_mask, fill_value)
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn apply_restructure_batch(values: &[$T], nfields: usize, src_lats_rad: &[f64], src_lons_rad: &[f64], tgt_lats_rad: &[f64], tgt_lons_rad: &[f64], max_distance_m: Option<f64>, src_mask: Option<&[bool]>, fill_value: f64) -> Result<Vec<$T>> {
                fullpos_horizontal::apply_restructure_batch::<$T>(values, nfields, src_lats_rad, src_lons_rad, tgt_lats_rad, tgt_lons_rad, max_distance_m, src_mask, fill_value)
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn horizontal_masked_kernel_for_grid(values: &[$T], source_grid: SourceRowGrid, source_lats: &[f64], target_lats: &[f64], target_lons: &[f64], method: InterpolationMethod, monotonic: MonotonicMode, kslwide: usize, opts: MaskedApplyOptions<'_>) -> Result<Vec<$T>> {
                fullpos_horizontal::horizontal_masked_kernel_for_grid::<$T>(values, source_grid, source_lats, target_lats, target_lons, method, monotonic, kslwide, opts)
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn horizontal_masked_kernel_batch_field_major_for_grid(values: &[$T], nfields: usize, source_grid: SourceRowGrid, source_lats: &[f64], target_lats: &[f64], target_lons: &[f64], method: InterpolationMethod, monotonic: MonotonicMode, kslwide: usize, opts: MaskedApplyOptions<'_>) -> Result<Vec<$T>> {
                fullpos_horizontal::horizontal_masked_kernel_batch_field_major_for_grid::<$T>(values, nfields, source_grid, source_lats, target_lats, target_lons, method, monotonic, kslwide, opts)
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn nabla_gradient_batch(plan: &NablaPlan, values: &[$T], nfields: usize, src_mask: Option<&[bool]>, options: NablaOptions) -> Result<(Vec<$T>, Vec<$T>)> {
                plan.gradient_batch::<$T>(values, nfields, src_mask, options)
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn nabla_divergence_batch(plan: &NablaPlan, u: &[$T], v: &[$T], nfields: usize, src_mask: Option<&[bool]>, options: NablaOptions) -> Result<Vec<$T>> {
                plan.divergence_batch::<$T>(u, v, nfields, src_mask, options)
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn nabla_curl_batch(plan: &NablaPlan, u: &[$T], v: &[$T], nfields: usize, src_mask: Option<&[bool]>, options: NablaOptions) -> Result<Vec<$T>> {
                plan.curl_batch::<$T>(u, v, nfields, src_mask, options)
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn nabla_laplacian_batch(plan: &NablaPlan, values: &[$T], nfields: usize, src_mask: Option<&[bool]>, options: NablaOptions) -> Result<Vec<$T>> {
                plan.laplacian_batch::<$T>(values, nfields, src_mask, options)
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn cgrid_divergence(u: &[$T], v: &[$T], n_outer: usize, grid: &CGridView<'_>, e3u: E3Slice<'_>, e3v: E3Slice<'_>, e3t: E3Slice<'_>) -> Result<Vec<$T>> {
                fullpos_horizontal::cgrid_divergence::<$T>(u, v, n_outer, grid, e3u, e3v, e3t)
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn cgrid_vorticity(u: &[$T], v: &[$T], n_outer: usize, grid: &CGridView<'_>, slip: CoastlineSlip) -> Result<Vec<$T>> {
                fullpos_horizontal::cgrid_vorticity::<$T>(u, v, n_outer, grid, slip)
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn cgrid_to_agrid(u: &[$T], v: &[$T], n_outer: usize, grid: &CGridView<'_>, weighting: StaggerWeighting, coastline_mode: CoastlineMode, rotate_to_geographic: bool, e3u: E3Slice<'_>, e3v: E3Slice<'_>) -> Result<(Vec<$T>, Vec<$T>)> {
                fullpos_horizontal::cgrid_to_agrid::<$T>(u, v, n_outer, grid, weighting, coastline_mode, rotate_to_geographic, e3u, e3v)
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn agrid_to_cgrid(u_t: &[$T], v_t: &[$T], n_outer: usize, grid: &CGridView<'_>, geographic: bool, weighting: StaggerWeighting, dry_value: f64) -> Result<(Vec<$T>, Vec<$T>)> {
                fullpos_horizontal::agrid_to_cgrid::<$T>(u_t, v_t, n_outer, grid, geographic, weighting, dry_value)
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn regrid_cgrid_vector(u: &[$T], v: &[$T], n_outer: usize, src: &CGridView<'_>, tgt: &CGridTarget<'_>, method: CGridRegridMethod, missing_mode: MissingValueMode, weighting: StaggerWeighting, coastline_mode: CoastlineMode, e3u: E3Slice<'_>, e3v: E3Slice<'_>, tgt_mask_a: Option<&[bool]>) -> Result<(Vec<$T>, Vec<$T>)> {
                fullpos_horizontal::regrid_cgrid_vector::<$T>(u, v, n_outer, src, tgt, method, missing_mode, weighting, coastline_mode, e3u, e3v, tgt_mask_a)
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn correct_surface_orography_with_constants(source_orography: &[$T], target_orography: &[$T], sp: Option<&[$T]>, t2m: Option<&[$T]>, ts: Option<&[$T]>, q2m: Option<&[$T]>, rh2m: Option<&[$T]>, options: OrographyCorrectionOptions, constants: Option<&ThermodynamicConstants>, surface_constants: Option<&HorizontalSurfaceConstants>) -> Result<OrographyCorrectionOutput<$T>> {
                fullpos_horizontal::correct_surface_orography_with_constants::<$T>(source_orography, target_orography, sp, t2m, ts, q2m, rh2m, options, constants, surface_constants)
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn fphor12_clip(values: &[$T], mode: Fphor12Mode, lsm: Option<&[$T]>, psea: Option<&[$T]>, pmin: Option<&[$T]>, pmax: Option<&[$T]>, pscal: Option<&[$T]>, ptt: Option<&[$T]>, default_lsm: f64, default_sea: f64, default_min: f64, default_max: f64, default_scale: f64, default_threshold: f64) -> Result<Vec<$T>> {
                fullpos_horizontal::fphor12_clip::<$T>(values, mode, lsm, psea, pmin, pmax, pscal, ptt, default_lsm, default_sea, default_min, default_max, default_scale, default_threshold)
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn clip_physical_field(values: &[$T], kind: PhysicalFieldKind, options: ClipFieldOptions<'_, $T>) -> Result<Vec<$T>> {
                fullpos_horizontal::clip_physical_field::<$T>(values, kind, options)
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn diagnose_surface_achmt_with_constants(t_low: &[$T], q_low: &[$T], u_low: &[$T], v_low: &[$T], ts: &[$T], qs: &[$T], z0m: &[$T], z0h: &[$T], z_low: Option<&[$T]>, p_surf: Option<&[$T]>, options: AchmtOptions, constants: Option<&ThermodynamicConstants>, surface_constants: Option<&HorizontalSurfaceConstants>) -> Result<AchmtDiagnostics<$T>> {
                fullpos_horizontal::diagnose_surface_achmt_with_constants::<$T>(t_low, q_low, u_low, v_low, ts, qs, z0m, z0h, z_low, p_surf, options, constants, surface_constants)
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn modify_precipitation_field(values: &[$T], grid: &SourceRowGrid) -> Result<Vec<$T>> {
                fullpos_horizontal::modify_precipitation_field::<$T>(values, grid)
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn modify_precipitation_field_batch(values: &[$T], grid: &SourceRowGrid, nfields: usize) -> Result<Vec<$T>> {
                fullpos_horizontal::modify_precipitation_field_batch::<$T>(values, grid, nfields)
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn diagnose_sim_ref_max(reflectivity: &[$T], geopotential: &[$T], orography: Option<&[$T]>, n_outer: usize, nlev: usize, n_inner: usize, options: SimRefMaxOptions) -> Result<Vec<$T>> {
                fullpos_horizontal::diagnose_sim_ref_max::<$T>(reflectivity, geopotential, orography, n_outer, nlev, n_inner, options)
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn diagnose_simulated_reflectivity(temperature: &[$T], pressure: &[$T], specific_humidity: Option<&[$T]>, cloud_liquid: Option<&[$T]>, rain: Option<&[$T]>, cloud_ice: Option<&[$T]>, snow: Option<&[$T]>, graupel: Option<&[$T]>, r_moist: Option<&[$T]>, compute_mmh: bool, compute_dbz: bool, config: SimReflectivityConfig) -> Result<(Option<Vec<$T>>, Option<Vec<$T>>)> {
                fullpos_horizontal::diagnose_simulated_reflectivity::<$T>(temperature, pressure, specific_humidity, cloud_liquid, rain, cloud_ice, snow, graupel, r_moist, compute_mmh, compute_dbz, config)
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn regular_plan_apply_batch_field_major_into(plan: &RegularHorizontalPlan, values: &[$T], nfields: usize, out: &mut [$T]) -> Result<()> {
                plan.apply_batch_field_major_into::<$T>(values, nfields, out)
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn horizontal_regular_kernel_for_grid_with_polar_mode(values: &[$T], source_grid: SourceRowGrid, source_lats: &[f64], target_lats: &[f64], target_lons: &[f64], method: InterpolationMethod, monotonic: MonotonicMode, polar_mode: PolarMode) -> Result<Vec<$T>> {
                fullpos_horizontal::horizontal_regular_kernel_for_grid_with_polar_mode::<$T>(values, source_grid, source_lats, target_lats, target_lons, method, monotonic, polar_mode)
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn horizontal_regular_kernel_batch_for_grid_with_polar_mode(values: &[$T], nfields: usize, source_grid: SourceRowGrid, source_lats: &[f64], target_lats: &[f64], target_lons: &[f64], method: InterpolationMethod, monotonic: MonotonicMode, polar_mode: PolarMode) -> Result<Vec<$T>> {
                fullpos_horizontal::horizontal_regular_kernel_batch_for_grid_with_polar_mode::<$T>(values, nfields, source_grid, source_lats, target_lats, target_lons, method, monotonic, polar_mode)
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn horizontal_regular_kernel_batch_field_major_for_grid_with_polar_mode(values: &[$T], nfields: usize, source_grid: SourceRowGrid, source_lats: &[f64], target_lats: &[f64], target_lons: &[f64], method: InterpolationMethod, monotonic: MonotonicMode, polar_mode: PolarMode) -> Result<Vec<$T>> {
                fullpos_horizontal::horizontal_regular_kernel_batch_field_major_for_grid_with_polar_mode::<$T>(values, nfields, source_grid, source_lats, target_lats, target_lons, method, monotonic, polar_mode)
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn horizontal_halo_kernel_for_grid(values: &[$T], source_grid: SourceRowGrid, source_lats: &[f64], target_lats: &[f64], target_lons: &[f64], method: InterpolationMethod, kslwide: usize) -> Result<Vec<$T>> {
                fullpos_horizontal::horizontal_halo_kernel_for_grid::<$T>(values, source_grid, source_lats, target_lats, target_lons, method, kslwide)
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn horizontal_halo_kernel_batch_for_grid(values: &[$T], nfields: usize, source_grid: SourceRowGrid, source_lats: &[f64], target_lats: &[f64], target_lons: &[f64], method: InterpolationMethod, kslwide: usize) -> Result<Vec<$T>> {
                fullpos_horizontal::horizontal_halo_kernel_batch_for_grid::<$T>(values, nfields, source_grid, source_lats, target_lats, target_lons, method, kslwide)
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn rotate_vector_field(u: &[$T], v: &[$T], cos_alpha: &[$T], sin_alpha: &[$T], inverse: bool) -> Result<(Vec<$T>, Vec<$T>)> {
                fullpos_horizontal::rotate_vector_field::<$T>(u, v, cos_alpha, sin_alpha, inverse)
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn rotate_tensor_field(t11: &[$T], t12: &[$T], t22: &[$T], cos_alpha: &[$T], sin_alpha: &[$T], inverse: bool) -> Result<(Vec<$T>, Vec<$T>, Vec<$T>)> {
                fullpos_horizontal::rotate_tensor_field::<$T>(t11, t12, t22, cos_alpha, sin_alpha, inverse)
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn uv_to_cartesian_3d(u: &[$T], v: &[$T], lats_rad: &[f64], lons_rad: &[f64], nfields: usize) -> Result<(Vec<$T>, Vec<$T>, Vec<$T>)> {
                fullpos_horizontal::uv_to_cartesian_3d::<$T>(u, v, lats_rad, lons_rad, nfields)
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn cartesian_3d_to_uv(vx: &[$T], vy: &[$T], vz: &[$T], lats_rad: &[f64], lons_rad: &[f64], nfields: usize) -> Result<(Vec<$T>, Vec<$T>)> {
                fullpos_horizontal::cartesian_3d_to_uv::<$T>(vx, vy, vz, lats_rad, lons_rad, nfields)
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn apply_weights_csr_vector(row_ptr: &[u64], col_idx: &[u32], weights: &[f64], n_src: usize, src_lats_rad: &[f64], src_lons_rad: &[f64], tgt_lats_rad: &[f64], tgt_lons_rad: &[f64], u_values: &[$T], v_values: &[$T], nfields: usize, src_mask: Option<&[bool]>, missing_mode: MissingValueMode, src_rot_cos_sin: Option<(&[f64], &[f64])>, tgt_rot_cos_sin: Option<(&[f64], &[f64])>) -> Result<(Vec<$T>, Vec<$T>)> {
                fullpos_horizontal::apply_weights_csr_vector::<$T>(row_ptr, col_idx, weights, n_src, src_lats_rad, src_lons_rad, tgt_lats_rad, tgt_lons_rad, u_values, v_values, nfields, src_mask, missing_mode, src_rot_cos_sin, tgt_rot_cos_sin)
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn apply_voronoi_single_with_mode(values: &[$T], src_lats_rad: &[f64], src_lons_rad: &[f64], tgt_lats_rad: &[f64], tgt_lons_rad: &[f64], src_weights: Option<&[f64]>, src_lsm: Option<&[bool]>, tgt_lsm: Option<&[bool]>, config: &VoronoiConfig, missing_mode: MissingValueMode) -> Result<Vec<$T>> {
                fullpos_horizontal::apply_voronoi_single_with_mode::<$T>(values, src_lats_rad, src_lons_rad, tgt_lats_rad, tgt_lons_rad, src_weights, src_lsm, tgt_lsm, config, missing_mode)
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn apply_voronoi_batch_with_mode(values: &[$T], nfields: usize, src_lats_rad: &[f64], src_lons_rad: &[f64], tgt_lats_rad: &[f64], tgt_lons_rad: &[f64], src_weights: Option<&[f64]>, src_lsm: Option<&[bool]>, tgt_lsm: Option<&[bool]>, config: &VoronoiConfig, missing_mode: MissingValueMode) -> Result<Vec<$T>> {
                fullpos_horizontal::apply_voronoi_batch_with_mode::<$T>(values, nfields, src_lats_rad, src_lons_rad, tgt_lats_rad, tgt_lons_rad, src_weights, src_lsm, tgt_lsm, config, missing_mode)
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn apply_voronoi_stats_single_with_mode(values: &[$T], src_lats_rad: &[f64], src_lons_rad: &[f64], tgt_lats_rad: &[f64], tgt_lons_rad: &[f64], src_weights: Option<&[f64]>, src_lsm: Option<&[bool]>, tgt_lsm: Option<&[bool]>, config: &VoronoiConfig, stat: VoronoiStat, missing_mode: MissingValueMode) -> Result<Vec<$T>> {
                fullpos_horizontal::apply_voronoi_stats_single_with_mode::<$T>(values, src_lats_rad, src_lons_rad, tgt_lats_rad, tgt_lons_rad, src_weights, src_lsm, tgt_lsm, config, stat, missing_mode)
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn apply_voronoi_stats_batch_with_mode(values: &[$T], nfields: usize, src_lats_rad: &[f64], src_lons_rad: &[f64], tgt_lats_rad: &[f64], tgt_lons_rad: &[f64], src_weights: Option<&[f64]>, src_lsm: Option<&[bool]>, tgt_lsm: Option<&[bool]>, config: &VoronoiConfig, stat: VoronoiStat, missing_mode: MissingValueMode) -> Result<Vec<$T>> {
                fullpos_horizontal::apply_voronoi_stats_batch_with_mode::<$T>(values, nfields, src_lats_rad, src_lons_rad, tgt_lats_rad, tgt_lons_rad, src_weights, src_lsm, tgt_lsm, config, stat, missing_mode)
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn apply_csr_batch(row_ptr: &[u64], col_idx: &[u32], weights: &[f64], n_src: usize, values: &[$T], nfields: usize, src_mask: Option<&[bool]>, missing_mode: MissingValueMode) -> Result<Vec<$T>> {
                fullpos_horizontal::apply_csr_batch::<$T>(row_ptr, col_idx, weights, n_src, values, nfields, src_mask, missing_mode)
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn apply_csr_into_slice(row_ptr: &[u64], col_idx: &[u32], weights: &[f64], n_src: usize, values: &[$T], nfields: usize, src_mask: Option<&[bool]>, missing_mode: MissingValueMode, out: &mut [$T]) -> Result<()> {
                fullpos_horizontal::apply_csr_into_slice::<$T>(row_ptr, col_idx, weights, n_src, values, nfields, src_mask, missing_mode, out)
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn apply_quadratic12_monotonic_stencil_batch(col_idx: &[u32], weights: &[f64], n_src: usize, values: &[$T], nfields: usize, src_mask: Option<&[bool]>, missing_mode: MissingValueMode) -> Result<Vec<$T>> {
                fullpos_horizontal::apply_quadratic12_monotonic_stencil_batch::<$T>(col_idx, weights, n_src, values, nfields, src_mask, missing_mode)
            }
        }
    };
}

impl_horizontal_float!(f32);
impl_horizontal_float!(f64);

/// Concrete `opt-level = 3` dispatch for `crop_regular_2d_batch`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn crop_regular_2d_batch<T: HorizontalFloat>(
    values: &[T],
    n_outer: usize,
    nlat: usize,
    nlon: usize,
    plan: &Regular2DCropPlan,
) -> Result<Vec<T>> {
    T::crop_regular_2d_batch(values, n_outer, nlat, nlon, plan)
}

/// Concrete `opt-level = 3` dispatch for `roll_regular_longitude_batch`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn roll_regular_longitude_batch<T: HorizontalFloat>(
    values: &[T],
    n_outer: usize,
    nlat: usize,
    nlon: usize,
    lons: &[f64],
    target_west: f64,
) -> Result<(Vec<T>, Vec<f64>)> {
    T::roll_regular_longitude_batch(values, n_outer, nlat, nlon, lons, target_west)
}

/// Concrete `opt-level = 3` dispatch for `crop_reduced_gaussian_batch`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn crop_reduced_gaussian_batch<T: HorizontalFloat>(
    values: &[T],
    n_outer: usize,
    npts_in: usize,
    plan: &ReducedGaussianCropPlan,
) -> Result<Vec<T>> {
    T::crop_reduced_gaussian_batch(values, n_outer, npts_in, plan)
}

/// Concrete `opt-level = 3` dispatch for `shift_reduced_gaussian_longitude_batch`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn shift_reduced_gaussian_longitude_batch<T: HorizontalFloat>(
    values: &[T],
    n_outer: usize,
    npts: usize,
    pl: &[usize],
    ring_first_lons: Option<&[f64]>,
    target_west: f64,
    compute_coords: bool,
) -> Result<(Vec<T>, Option<Vec<f64>>)> {
    T::shift_reduced_gaussian_longitude_batch(
        values,
        n_outer,
        npts,
        pl,
        ring_first_lons,
        target_west,
        compute_coords,
    )
}

/// Concrete `opt-level = 3` dispatch for `crop_indexed_1d_batch`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn crop_indexed_1d_batch<T: HorizontalFloat>(
    values: &[T],
    n_outer: usize,
    npts_in: usize,
    indices: &[usize],
) -> Result<Vec<T>> {
    T::crop_indexed_1d_batch(values, n_outer, npts_in, indices)
}

/// Concrete `opt-level = 3` dispatch for `crop_2d_bbox_batch`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn crop_2d_bbox_batch<T: HorizontalFloat>(
    values: &[T],
    n_outer: usize,
    ny: usize,
    nx: usize,
    plan: &Bbox2DCropPlan,
    mask_outside: bool,
) -> Result<Vec<T>> {
    T::crop_2d_bbox_batch(values, n_outer, ny, nx, plan, mask_outside)
}

/// Concrete `opt-level = 3` dispatch for `apply_conservative_batch_with_mode`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn apply_conservative_batch_with_mode<T: HorizontalFloat>(
    values: &[T],
    nfields: usize,
    src: &ConservativeGrid,
    tgt: &ConservativeGrid,
    src_mask: Option<&[bool]>,
    missing_mode: MissingValueMode,
) -> Result<Vec<T>> {
    T::apply_conservative_batch_with_mode(values, nfields, src, tgt, src_mask, missing_mode)
}

/// Concrete `opt-level = 3` dispatch for `apply_conservative_single_with_mode`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn apply_conservative_single_with_mode<T: HorizontalFloat>(
    values: &[T],
    src: &ConservativeGrid,
    tgt: &ConservativeGrid,
    src_mask: Option<&[bool]>,
    missing_mode: MissingValueMode,
) -> Result<Vec<T>> {
    T::apply_conservative_single_with_mode(values, src, tgt, src_mask, missing_mode)
}

/// Concrete `opt-level = 3` dispatch for `apply_mass_weighted_conservative_batch`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn apply_mass_weighted_conservative_batch<T: HorizontalFloat>(
    q: &[T],
    dp_input: MassWeightDpInput<'_, T>,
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
) -> Result<(Vec<T>, Option<Vec<T>>)> {
    T::apply_mass_weighted_conservative_batch(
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

/// Concrete `opt-level = 3` dispatch for `apply_conservative_2nd_batch_with_mode`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn apply_conservative_2nd_batch_with_mode<T: HorizontalFloat>(
    values: &[T],
    nfields: usize,
    src: &ConservativeGrid,
    tgt: &ConservativeGrid,
    src_mask: Option<&[bool]>,
    limiter: SlopeLimiter,
    missing_mode: MissingValueMode,
) -> Result<Vec<T>> {
    T::apply_conservative_2nd_batch_with_mode(
        values,
        nfields,
        src,
        tgt,
        src_mask,
        limiter,
        missing_mode,
    )
}

/// Concrete `opt-level = 3` dispatch for `apply_conservative_2nd_single_with_mode`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn apply_conservative_2nd_single_with_mode<T: HorizontalFloat>(
    values: &[T],
    src: &ConservativeGrid,
    tgt: &ConservativeGrid,
    src_mask: Option<&[bool]>,
    limiter: SlopeLimiter,
    missing_mode: MissingValueMode,
) -> Result<Vec<T>> {
    T::apply_conservative_2nd_single_with_mode(values, src, tgt, src_mask, limiter, missing_mode)
}

/// Concrete `opt-level = 3` dispatch for `apply_conservative_fct_batch`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn apply_conservative_fct_batch<T: HorizontalFloat>(
    values: &[T],
    nfields: usize,
    src: &ConservativeGrid,
    tgt: &ConservativeGrid,
    order: u8,
    limiter: SlopeLimiter,
    src_mask: Option<&[bool]>,
    missing_mode: MissingValueMode,
    options: &PropertyPreservationOptions,
) -> Result<Vec<T>> {
    T::apply_conservative_fct_batch(
        values,
        nfields,
        src,
        tgt,
        order,
        limiter,
        src_mask,
        missing_mode,
        options,
    )
}

/// Concrete `opt-level = 3` dispatch for `apply_mass_weighted_conservative_fct_batch`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn apply_mass_weighted_conservative_fct_batch<T: HorizontalFloat>(
    q: &[T],
    dp_input: MassWeightDpInput<'_, T>,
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
    options: &PropertyPreservationOptions,
) -> Result<(Vec<T>, Option<Vec<T>>)> {
    T::apply_mass_weighted_conservative_fct_batch(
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
        options,
    )
}

/// Concrete `opt-level = 3` dispatch for `apply_caas_filter_batch_slices`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn apply_caas_filter_batch_slices<T: HorizontalFloat>(
    values: &[T],
    nfields: usize,
    n_pts: usize,
    weights: Option<CaasAuxSlice<'_>>,
    lo_arr: Option<CaasAuxSlice<'_>>,
    hi_arr: Option<CaasAuxSlice<'_>>,
    use_global_bounds: bool,
    min_val: Option<f64>,
    max_val: Option<f64>,
) -> Result<Vec<T>> {
    T::apply_caas_filter_batch_slices(
        values,
        nfields,
        n_pts,
        weights,
        lo_arr,
        hi_arr,
        use_global_bounds,
        min_val,
        max_val,
    )
}

/// Concrete `opt-level = 3` dispatch for `fe_apply_single_into_with_mode`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn fe_apply_single_into_with_mode<T: HorizontalFloat>(
    plan: &FePlan,
    values: &[T],
    out: &mut [T],
    mode: FeMissingMode,
) -> Result<()> {
    T::fe_apply_single_into_with_mode(plan, values, out, mode)
}

/// Concrete `opt-level = 3` dispatch for `fe_apply_batch_into_with_mode`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn fe_apply_batch_into_with_mode<T: HorizontalFloat>(
    plan: &FePlan,
    values: &[T],
    nfields: usize,
    out: &mut [T],
    mode: FeMissingMode,
) -> Result<()> {
    T::fe_apply_batch_into_with_mode(plan, values, nfields, out, mode)
}

/// Concrete `opt-level = 3` dispatch for `frame_mask_2d_batch`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn frame_mask_2d_batch<T: HorizontalFloat>(
    values: &[T],
    nfields: usize,
    ny: usize,
    nx: usize,
    frame: usize,
    fill_value: T,
) -> Result<Vec<T>> {
    T::frame_mask_2d_batch(values, nfields, ny, nx, frame, fill_value)
}

/// Concrete `opt-level = 3` dispatch for `frame_extract_2d_batch`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn frame_extract_2d_batch<T: HorizontalFloat>(
    values: &[T],
    nfields: usize,
    ny: usize,
    nx: usize,
    frame: usize,
) -> Result<Vec<T>> {
    T::frame_extract_2d_batch(values, nfields, ny, nx, frame)
}

/// Concrete `opt-level = 3` dispatch for `frame_expand_2d_batch`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn frame_expand_2d_batch<T: HorizontalFloat>(
    frame_values: &[T],
    nfields: usize,
    ny: usize,
    nx: usize,
    frame: usize,
    fill_value: T,
) -> Result<Vec<T>> {
    T::frame_expand_2d_batch(frame_values, nfields, ny, nx, frame, fill_value)
}

/// Concrete `opt-level = 3` dispatch for `frame_mask_reduced_batch`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn frame_mask_reduced_batch<T: HorizontalFloat>(
    values: &[T],
    nfields: usize,
    pl: &[usize],
    frame: usize,
    fill_value: T,
) -> Result<Vec<T>> {
    T::frame_mask_reduced_batch(values, nfields, pl, frame, fill_value)
}

/// Concrete `opt-level = 3` dispatch for `frame_extract_reduced_batch`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn frame_extract_reduced_batch<T: HorizontalFloat>(
    values: &[T],
    nfields: usize,
    pl: &[usize],
    frame: usize,
) -> Result<Vec<T>> {
    T::frame_extract_reduced_batch(values, nfields, pl, frame)
}

/// Concrete `opt-level = 3` dispatch for `frame_expand_reduced_batch`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn frame_expand_reduced_batch<T: HorizontalFloat>(
    frame_values: &[T],
    nfields: usize,
    pl: &[usize],
    frame: usize,
    fill_value: T,
) -> Result<Vec<T>> {
    T::frame_expand_reduced_batch(frame_values, nfields, pl, frame, fill_value)
}

/// Concrete `opt-level = 3` dispatch for `apply_gridbox_stats_single_with_mode`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn apply_gridbox_stats_single_with_mode<T: HorizontalFloat>(
    values: &[T],
    src: &ConservativeGrid,
    tgt: &ConservativeGrid,
    src_mask: Option<&[bool]>,
    stat: GridBoxStat,
    options: &GridBoxStatsOptions,
    missing_mode: MissingValueMode,
) -> Result<Vec<T>> {
    T::apply_gridbox_stats_single_with_mode(values, src, tgt, src_mask, stat, options, missing_mode)
}

/// Concrete `opt-level = 3` dispatch for `apply_gridbox_stats_batch_with_mode`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn apply_gridbox_stats_batch_with_mode<T: HorizontalFloat>(
    values: &[T],
    nfields: usize,
    src: &ConservativeGrid,
    tgt: &ConservativeGrid,
    src_mask: Option<&[bool]>,
    stat: GridBoxStat,
    options: &GridBoxStatsOptions,
    missing_mode: MissingValueMode,
) -> Result<Vec<T>> {
    T::apply_gridbox_stats_batch_with_mode(
        values,
        nfields,
        src,
        tgt,
        src_mask,
        stat,
        options,
        missing_mode,
    )
}

/// Concrete `opt-level = 3` dispatch for `healpix_interpolate_single`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn healpix_interpolate_single<T: HorizontalFloat>(
    values: &[T],
    source: HealpixGridSpec,
    target_lats_rad: &[f64],
    target_lons_rad: &[f64],
    method: HealpixInterpMethod,
) -> Result<Vec<T>> {
    T::healpix_interpolate_single(values, source, target_lats_rad, target_lons_rad, method)
}

/// Concrete `opt-level = 3` dispatch for `healpix_interpolate_batch`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn healpix_interpolate_batch<T: HorizontalFloat>(
    values: &[T],
    nfields: usize,
    source: HealpixGridSpec,
    target_lats_rad: &[f64],
    target_lons_rad: &[f64],
    method: HealpixInterpMethod,
) -> Result<Vec<T>> {
    T::healpix_interpolate_batch(
        values,
        nfields,
        source,
        target_lats_rad,
        target_lons_rad,
        method,
    )
}

/// Concrete `opt-level = 3` dispatch for `healpix_to_healpix_batch`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn healpix_to_healpix_batch<T: HorizontalFloat>(
    values: &[T],
    nfields: usize,
    source: HealpixGridSpec,
    target: HealpixGridSpec,
    method: HealpixInterpMethod,
) -> Result<Vec<T>> {
    T::healpix_to_healpix_batch(values, nfields, source, target, method)
}

/// Concrete `opt-level = 3` dispatch for `grid_to_healpix_batch`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn grid_to_healpix_batch<T: HorizontalFloat>(
    values: &[T],
    nfields: usize,
    source_grid: SourceRowGrid,
    source_lats_rad: &[f64],
    target_hp: HealpixGridSpec,
    method: HealpixInterpMethod,
    polar_mode: PolarMode,
) -> Result<Vec<T>> {
    T::grid_to_healpix_batch(
        values,
        nfields,
        source_grid,
        source_lats_rad,
        target_hp,
        method,
        polar_mode,
    )
}

/// Concrete `opt-level = 3` dispatch for `fpint4_kernel`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn fpint4_kernel<T: HorizontalFloat>(inputs: &Fpint4Inputs<'_, T>) -> Result<Vec<T>> {
    T::fpint4_kernel(inputs)
}

/// Concrete `opt-level = 3` dispatch for `fpint12_kernel`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn fpint12_kernel<T: HorizontalFloat>(inputs: &Fpint12Inputs<'_, T>) -> Result<Vec<T>> {
    T::fpint12_kernel(inputs)
}

/// Concrete `opt-level = 3` dispatch for `fpint4x_kernel`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn fpint4x_kernel<T: HorizontalFloat>(inputs: &Fpint4xInputs<'_, T>) -> Result<Vec<T>> {
    T::fpint4x_kernel(inputs)
}

/// Concrete `opt-level = 3` dispatch for `fpavg_kernel`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn fpavg_kernel<T: HorizontalFloat>(inputs: &HaloKernelInputs<'_, T>) -> Result<Vec<T>> {
    T::fpavg_kernel(inputs)
}

/// Concrete `opt-level = 3` dispatch for `fpnear_kernel`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn fpnear_kernel<T: HorizontalFloat>(inputs: &HaloKernelInputs<'_, T>) -> Result<Vec<T>> {
    T::fpnear_kernel(inputs)
}

/// Concrete `opt-level = 3` dispatch for `apply_knn_single_with_options`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn apply_knn_single_with_options<T: HorizontalFloat>(
    values: &[T],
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
) -> Result<Vec<T>> {
    T::apply_knn_single_with_options(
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

/// Concrete `opt-level = 3` dispatch for `apply_knn_batch_with_options`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn apply_knn_batch_with_options<T: HorizontalFloat>(
    values: &[T],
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
) -> Result<Vec<T>> {
    T::apply_knn_batch_with_options(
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

/// Concrete `opt-level = 3` dispatch for `apply_restructure_single`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn apply_restructure_single<T: HorizontalFloat>(
    values: &[T],
    src_lats_rad: &[f64],
    src_lons_rad: &[f64],
    tgt_lats_rad: &[f64],
    tgt_lons_rad: &[f64],
    max_distance_m: Option<f64>,
    src_mask: Option<&[bool]>,
    fill_value: f64,
) -> Result<Vec<T>> {
    T::apply_restructure_single(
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

/// Concrete `opt-level = 3` dispatch for `apply_restructure_batch`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn apply_restructure_batch<T: HorizontalFloat>(
    values: &[T],
    nfields: usize,
    src_lats_rad: &[f64],
    src_lons_rad: &[f64],
    tgt_lats_rad: &[f64],
    tgt_lons_rad: &[f64],
    max_distance_m: Option<f64>,
    src_mask: Option<&[bool]>,
    fill_value: f64,
) -> Result<Vec<T>> {
    T::apply_restructure_batch(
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

/// Concrete `opt-level = 3` dispatch for `horizontal_masked_kernel_for_grid`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn horizontal_masked_kernel_for_grid<T: HorizontalFloat>(
    values: &[T],
    source_grid: SourceRowGrid,
    source_lats: &[f64],
    target_lats: &[f64],
    target_lons: &[f64],
    method: InterpolationMethod,
    monotonic: MonotonicMode,
    kslwide: usize,
    opts: MaskedApplyOptions<'_>,
) -> Result<Vec<T>> {
    T::horizontal_masked_kernel_for_grid(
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

/// Concrete `opt-level = 3` dispatch for `horizontal_masked_kernel_batch_field_major_for_grid`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn horizontal_masked_kernel_batch_field_major_for_grid<T: HorizontalFloat>(
    values: &[T],
    nfields: usize,
    source_grid: SourceRowGrid,
    source_lats: &[f64],
    target_lats: &[f64],
    target_lons: &[f64],
    method: InterpolationMethod,
    monotonic: MonotonicMode,
    kslwide: usize,
    opts: MaskedApplyOptions<'_>,
) -> Result<Vec<T>> {
    T::horizontal_masked_kernel_batch_field_major_for_grid(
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

/// Concrete `opt-level = 3` dispatch for `nabla_gradient_batch`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn nabla_gradient_batch<T: HorizontalFloat>(
    plan: &NablaPlan,
    values: &[T],
    nfields: usize,
    src_mask: Option<&[bool]>,
    options: NablaOptions,
) -> Result<(Vec<T>, Vec<T>)> {
    T::nabla_gradient_batch(plan, values, nfields, src_mask, options)
}

/// Concrete `opt-level = 3` dispatch for `nabla_divergence_batch`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn nabla_divergence_batch<T: HorizontalFloat>(
    plan: &NablaPlan,
    u: &[T],
    v: &[T],
    nfields: usize,
    src_mask: Option<&[bool]>,
    options: NablaOptions,
) -> Result<Vec<T>> {
    T::nabla_divergence_batch(plan, u, v, nfields, src_mask, options)
}

/// Concrete `opt-level = 3` dispatch for `nabla_curl_batch`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn nabla_curl_batch<T: HorizontalFloat>(
    plan: &NablaPlan,
    u: &[T],
    v: &[T],
    nfields: usize,
    src_mask: Option<&[bool]>,
    options: NablaOptions,
) -> Result<Vec<T>> {
    T::nabla_curl_batch(plan, u, v, nfields, src_mask, options)
}

/// Concrete `opt-level = 3` dispatch for `nabla_laplacian_batch`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn nabla_laplacian_batch<T: HorizontalFloat>(
    plan: &NablaPlan,
    values: &[T],
    nfields: usize,
    src_mask: Option<&[bool]>,
    options: NablaOptions,
) -> Result<Vec<T>> {
    T::nabla_laplacian_batch(plan, values, nfields, src_mask, options)
}

/// Concrete `opt-level = 3` dispatch for `cgrid_divergence`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn cgrid_divergence<T: HorizontalFloat>(
    u: &[T],
    v: &[T],
    n_outer: usize,
    grid: &CGridView<'_>,
    e3u: E3Slice<'_>,
    e3v: E3Slice<'_>,
    e3t: E3Slice<'_>,
) -> Result<Vec<T>> {
    T::cgrid_divergence(u, v, n_outer, grid, e3u, e3v, e3t)
}

/// Concrete `opt-level = 3` dispatch for `cgrid_vorticity`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn cgrid_vorticity<T: HorizontalFloat>(
    u: &[T],
    v: &[T],
    n_outer: usize,
    grid: &CGridView<'_>,
    slip: CoastlineSlip,
) -> Result<Vec<T>> {
    T::cgrid_vorticity(u, v, n_outer, grid, slip)
}

/// Concrete `opt-level = 3` dispatch for `cgrid_to_agrid`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn cgrid_to_agrid<T: HorizontalFloat>(
    u: &[T],
    v: &[T],
    n_outer: usize,
    grid: &CGridView<'_>,
    weighting: StaggerWeighting,
    coastline_mode: CoastlineMode,
    rotate_to_geographic: bool,
    e3u: E3Slice<'_>,
    e3v: E3Slice<'_>,
) -> Result<(Vec<T>, Vec<T>)> {
    T::cgrid_to_agrid(
        u,
        v,
        n_outer,
        grid,
        weighting,
        coastline_mode,
        rotate_to_geographic,
        e3u,
        e3v,
    )
}

/// Concrete `opt-level = 3` dispatch for `agrid_to_cgrid`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn agrid_to_cgrid<T: HorizontalFloat>(
    u_t: &[T],
    v_t: &[T],
    n_outer: usize,
    grid: &CGridView<'_>,
    geographic: bool,
    weighting: StaggerWeighting,
    dry_value: f64,
) -> Result<(Vec<T>, Vec<T>)> {
    T::agrid_to_cgrid(u_t, v_t, n_outer, grid, geographic, weighting, dry_value)
}

/// Concrete `opt-level = 3` dispatch for `regrid_cgrid_vector`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn regrid_cgrid_vector<T: HorizontalFloat>(
    u: &[T],
    v: &[T],
    n_outer: usize,
    src: &CGridView<'_>,
    tgt: &CGridTarget<'_>,
    method: CGridRegridMethod,
    missing_mode: MissingValueMode,
    weighting: StaggerWeighting,
    coastline_mode: CoastlineMode,
    e3u: E3Slice<'_>,
    e3v: E3Slice<'_>,
    tgt_mask_a: Option<&[bool]>,
) -> Result<(Vec<T>, Vec<T>)> {
    T::regrid_cgrid_vector(
        u,
        v,
        n_outer,
        src,
        tgt,
        method,
        missing_mode,
        weighting,
        coastline_mode,
        e3u,
        e3v,
        tgt_mask_a,
    )
}

/// Concrete `opt-level = 3` dispatch for `correct_surface_orography_with_constants`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn correct_surface_orography_with_constants<T: HorizontalFloat>(
    source_orography: &[T],
    target_orography: &[T],
    sp: Option<&[T]>,
    t2m: Option<&[T]>,
    ts: Option<&[T]>,
    q2m: Option<&[T]>,
    rh2m: Option<&[T]>,
    options: OrographyCorrectionOptions,
    constants: Option<&ThermodynamicConstants>,
    surface_constants: Option<&HorizontalSurfaceConstants>,
) -> Result<OrographyCorrectionOutput<T>> {
    T::correct_surface_orography_with_constants(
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

/// Concrete `opt-level = 3` dispatch for `fphor12_clip`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn fphor12_clip<T: HorizontalFloat>(
    values: &[T],
    mode: Fphor12Mode,
    lsm: Option<&[T]>,
    psea: Option<&[T]>,
    pmin: Option<&[T]>,
    pmax: Option<&[T]>,
    pscal: Option<&[T]>,
    ptt: Option<&[T]>,
    default_lsm: f64,
    default_sea: f64,
    default_min: f64,
    default_max: f64,
    default_scale: f64,
    default_threshold: f64,
) -> Result<Vec<T>> {
    T::fphor12_clip(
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

/// Concrete `opt-level = 3` dispatch for `clip_physical_field`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn clip_physical_field<T: HorizontalFloat>(
    values: &[T],
    kind: PhysicalFieldKind,
    options: ClipFieldOptions<'_, T>,
) -> Result<Vec<T>> {
    T::clip_physical_field(values, kind, options)
}

/// Concrete `opt-level = 3` dispatch for `diagnose_surface_achmt_with_constants`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn diagnose_surface_achmt_with_constants<T: HorizontalFloat>(
    t_low: &[T],
    q_low: &[T],
    u_low: &[T],
    v_low: &[T],
    ts: &[T],
    qs: &[T],
    z0m: &[T],
    z0h: &[T],
    z_low: Option<&[T]>,
    p_surf: Option<&[T]>,
    options: AchmtOptions,
    constants: Option<&ThermodynamicConstants>,
    surface_constants: Option<&HorizontalSurfaceConstants>,
) -> Result<AchmtDiagnostics<T>> {
    T::diagnose_surface_achmt_with_constants(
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

/// Concrete `opt-level = 3` dispatch for `modify_precipitation_field`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn modify_precipitation_field<T: HorizontalFloat>(
    values: &[T],
    grid: &SourceRowGrid,
) -> Result<Vec<T>> {
    T::modify_precipitation_field(values, grid)
}

/// Concrete `opt-level = 3` dispatch for `modify_precipitation_field_batch`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn modify_precipitation_field_batch<T: HorizontalFloat>(
    values: &[T],
    grid: &SourceRowGrid,
    nfields: usize,
) -> Result<Vec<T>> {
    T::modify_precipitation_field_batch(values, grid, nfields)
}

/// Concrete `opt-level = 3` dispatch for `diagnose_sim_ref_max`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn diagnose_sim_ref_max<T: HorizontalFloat>(
    reflectivity: &[T],
    geopotential: &[T],
    orography: Option<&[T]>,
    n_outer: usize,
    nlev: usize,
    n_inner: usize,
    options: SimRefMaxOptions,
) -> Result<Vec<T>> {
    T::diagnose_sim_ref_max(
        reflectivity,
        geopotential,
        orography,
        n_outer,
        nlev,
        n_inner,
        options,
    )
}

/// Concrete `opt-level = 3` dispatch for `diagnose_simulated_reflectivity`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn diagnose_simulated_reflectivity<T: HorizontalFloat>(
    temperature: &[T],
    pressure: &[T],
    specific_humidity: Option<&[T]>,
    cloud_liquid: Option<&[T]>,
    rain: Option<&[T]>,
    cloud_ice: Option<&[T]>,
    snow: Option<&[T]>,
    graupel: Option<&[T]>,
    r_moist: Option<&[T]>,
    compute_mmh: bool,
    compute_dbz: bool,
    config: SimReflectivityConfig,
) -> Result<(Option<Vec<T>>, Option<Vec<T>>)> {
    T::diagnose_simulated_reflectivity(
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

/// Concrete `opt-level = 3` dispatch for `regular_plan_apply_batch_field_major_into`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn regular_plan_apply_batch_field_major_into<T: HorizontalFloat>(
    plan: &RegularHorizontalPlan,
    values: &[T],
    nfields: usize,
    out: &mut [T],
) -> Result<()> {
    T::regular_plan_apply_batch_field_major_into(plan, values, nfields, out)
}

/// Concrete `opt-level = 3` dispatch for `horizontal_regular_kernel_for_grid_with_polar_mode`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn horizontal_regular_kernel_for_grid_with_polar_mode<T: HorizontalFloat>(
    values: &[T],
    source_grid: SourceRowGrid,
    source_lats: &[f64],
    target_lats: &[f64],
    target_lons: &[f64],
    method: InterpolationMethod,
    monotonic: MonotonicMode,
    polar_mode: PolarMode,
) -> Result<Vec<T>> {
    T::horizontal_regular_kernel_for_grid_with_polar_mode(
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

/// Concrete `opt-level = 3` dispatch for `horizontal_regular_kernel_batch_for_grid_with_polar_mode`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn horizontal_regular_kernel_batch_for_grid_with_polar_mode<T: HorizontalFloat>(
    values: &[T],
    nfields: usize,
    source_grid: SourceRowGrid,
    source_lats: &[f64],
    target_lats: &[f64],
    target_lons: &[f64],
    method: InterpolationMethod,
    monotonic: MonotonicMode,
    polar_mode: PolarMode,
) -> Result<Vec<T>> {
    T::horizontal_regular_kernel_batch_for_grid_with_polar_mode(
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

/// Concrete `opt-level = 3` dispatch for `horizontal_regular_kernel_batch_field_major_for_grid_with_polar_mode`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn horizontal_regular_kernel_batch_field_major_for_grid_with_polar_mode<T: HorizontalFloat>(
    values: &[T],
    nfields: usize,
    source_grid: SourceRowGrid,
    source_lats: &[f64],
    target_lats: &[f64],
    target_lons: &[f64],
    method: InterpolationMethod,
    monotonic: MonotonicMode,
    polar_mode: PolarMode,
) -> Result<Vec<T>> {
    T::horizontal_regular_kernel_batch_field_major_for_grid_with_polar_mode(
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

/// Concrete `opt-level = 3` dispatch for `horizontal_halo_kernel_for_grid`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn horizontal_halo_kernel_for_grid<T: HorizontalFloat>(
    values: &[T],
    source_grid: SourceRowGrid,
    source_lats: &[f64],
    target_lats: &[f64],
    target_lons: &[f64],
    method: InterpolationMethod,
    kslwide: usize,
) -> Result<Vec<T>> {
    T::horizontal_halo_kernel_for_grid(
        values,
        source_grid,
        source_lats,
        target_lats,
        target_lons,
        method,
        kslwide,
    )
}

/// Concrete `opt-level = 3` dispatch for `horizontal_halo_kernel_batch_for_grid`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn horizontal_halo_kernel_batch_for_grid<T: HorizontalFloat>(
    values: &[T],
    nfields: usize,
    source_grid: SourceRowGrid,
    source_lats: &[f64],
    target_lats: &[f64],
    target_lons: &[f64],
    method: InterpolationMethod,
    kslwide: usize,
) -> Result<Vec<T>> {
    T::horizontal_halo_kernel_batch_for_grid(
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

/// Concrete `opt-level = 3` dispatch for `rotate_vector_field`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn rotate_vector_field<T: HorizontalFloat>(
    u: &[T],
    v: &[T],
    cos_alpha: &[T],
    sin_alpha: &[T],
    inverse: bool,
) -> Result<(Vec<T>, Vec<T>)> {
    T::rotate_vector_field(u, v, cos_alpha, sin_alpha, inverse)
}

/// Concrete `opt-level = 3` dispatch for `rotate_tensor_field`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn rotate_tensor_field<T: HorizontalFloat>(
    t11: &[T],
    t12: &[T],
    t22: &[T],
    cos_alpha: &[T],
    sin_alpha: &[T],
    inverse: bool,
) -> Result<(Vec<T>, Vec<T>, Vec<T>)> {
    T::rotate_tensor_field(t11, t12, t22, cos_alpha, sin_alpha, inverse)
}

/// Concrete `opt-level = 3` dispatch for `uv_to_cartesian_3d`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn uv_to_cartesian_3d<T: HorizontalFloat>(
    u: &[T],
    v: &[T],
    lats_rad: &[f64],
    lons_rad: &[f64],
    nfields: usize,
) -> Result<(Vec<T>, Vec<T>, Vec<T>)> {
    T::uv_to_cartesian_3d(u, v, lats_rad, lons_rad, nfields)
}

/// Concrete `opt-level = 3` dispatch for `cartesian_3d_to_uv`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn cartesian_3d_to_uv<T: HorizontalFloat>(
    vx: &[T],
    vy: &[T],
    vz: &[T],
    lats_rad: &[f64],
    lons_rad: &[f64],
    nfields: usize,
) -> Result<(Vec<T>, Vec<T>)> {
    T::cartesian_3d_to_uv(vx, vy, vz, lats_rad, lons_rad, nfields)
}

/// Concrete `opt-level = 3` dispatch for `apply_weights_csr_vector`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn apply_weights_csr_vector<T: HorizontalFloat>(
    row_ptr: &[u64],
    col_idx: &[u32],
    weights: &[f64],
    n_src: usize,
    src_lats_rad: &[f64],
    src_lons_rad: &[f64],
    tgt_lats_rad: &[f64],
    tgt_lons_rad: &[f64],
    u_values: &[T],
    v_values: &[T],
    nfields: usize,
    src_mask: Option<&[bool]>,
    missing_mode: MissingValueMode,
    src_rot_cos_sin: Option<(&[f64], &[f64])>,
    tgt_rot_cos_sin: Option<(&[f64], &[f64])>,
) -> Result<(Vec<T>, Vec<T>)> {
    T::apply_weights_csr_vector(
        row_ptr,
        col_idx,
        weights,
        n_src,
        src_lats_rad,
        src_lons_rad,
        tgt_lats_rad,
        tgt_lons_rad,
        u_values,
        v_values,
        nfields,
        src_mask,
        missing_mode,
        src_rot_cos_sin,
        tgt_rot_cos_sin,
    )
}

/// Concrete `opt-level = 3` dispatch for `apply_voronoi_single_with_mode`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn apply_voronoi_single_with_mode<T: HorizontalFloat>(
    values: &[T],
    src_lats_rad: &[f64],
    src_lons_rad: &[f64],
    tgt_lats_rad: &[f64],
    tgt_lons_rad: &[f64],
    src_weights: Option<&[f64]>,
    src_lsm: Option<&[bool]>,
    tgt_lsm: Option<&[bool]>,
    config: &VoronoiConfig,
    missing_mode: MissingValueMode,
) -> Result<Vec<T>> {
    T::apply_voronoi_single_with_mode(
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

/// Concrete `opt-level = 3` dispatch for `apply_voronoi_batch_with_mode`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn apply_voronoi_batch_with_mode<T: HorizontalFloat>(
    values: &[T],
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
) -> Result<Vec<T>> {
    T::apply_voronoi_batch_with_mode(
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

/// Concrete `opt-level = 3` dispatch for `apply_voronoi_stats_single_with_mode`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn apply_voronoi_stats_single_with_mode<T: HorizontalFloat>(
    values: &[T],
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
) -> Result<Vec<T>> {
    T::apply_voronoi_stats_single_with_mode(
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

/// Concrete `opt-level = 3` dispatch for `apply_voronoi_stats_batch_with_mode`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn apply_voronoi_stats_batch_with_mode<T: HorizontalFloat>(
    values: &[T],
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
) -> Result<Vec<T>> {
    T::apply_voronoi_stats_batch_with_mode(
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

/// Concrete `opt-level = 3` dispatch for `apply_csr_batch`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn apply_csr_batch<T: HorizontalFloat>(
    row_ptr: &[u64],
    col_idx: &[u32],
    weights: &[f64],
    n_src: usize,
    values: &[T],
    nfields: usize,
    src_mask: Option<&[bool]>,
    missing_mode: MissingValueMode,
) -> Result<Vec<T>> {
    T::apply_csr_batch(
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

/// Concrete `opt-level = 3` dispatch for `apply_csr_into_slice`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn apply_csr_into_slice<T: HorizontalFloat>(
    row_ptr: &[u64],
    col_idx: &[u32],
    weights: &[f64],
    n_src: usize,
    values: &[T],
    nfields: usize,
    src_mask: Option<&[bool]>,
    missing_mode: MissingValueMode,
    out: &mut [T],
) -> Result<()> {
    T::apply_csr_into_slice(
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

/// Concrete `opt-level = 3` dispatch for `apply_quadratic12_monotonic_stencil_batch`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn apply_quadratic12_monotonic_stencil_batch<T: HorizontalFloat>(
    col_idx: &[u32],
    weights: &[f64],
    n_src: usize,
    values: &[T],
    nfields: usize,
    src_mask: Option<&[bool]>,
    missing_mode: MissingValueMode,
) -> Result<Vec<T>> {
    T::apply_quadratic12_monotonic_stencil_batch(
        col_idx,
        weights,
        n_src,
        values,
        nfields,
        src_mask,
        missing_mode,
    )
}
