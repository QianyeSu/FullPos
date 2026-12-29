//! Non-generic `f32` and `f64` entry points for `fullpos-horizontal` kernels.
//!
//! Each entry point is compiled inside `fullpos-horizontal`'s `opt-level = 3` codegen units
//! with `#[inline(never)]` so size-optimized downstream consumers (including `fullpos-py`
//! compiled at `opt-level = "z"`) invoke pre-compiled SIMD loops without monomorphizing
//! generic kernels under `minsize`.

use fullpos_core::{GaussianGridSpec, HealpixGridSpec, Result, ThermodynamicConstants};

use crate::area::{
    crop_2d_bbox_batch, crop_indexed_1d_batch, crop_reduced_gaussian_batch, crop_regular_2d_batch,
    roll_regular_longitude_batch, shift_reduced_gaussian_longitude_batch, Bbox2DCropPlan,
    ReducedGaussianCropPlan, Regular2DCropPlan,
};
use crate::conservative::{
    apply_conservative_batch, apply_conservative_batch_with_mode,
    apply_conservative_single_with_mode, ConservativeGrid,
};
use crate::conservative_2nd::{
    apply_conservative_2nd_batch_with_mode, apply_conservative_2nd_single_with_mode,
    apply_mass_weighted_conservative_batch, MassWeightDpInput, SlopeLimiter,
};
use crate::conservative_fct::{
    apply_caas_filter_batch_slices, apply_conservative_fct_batch,
    apply_mass_weighted_conservative_fct_batch, CaasAuxSlice, PropertyPreservationOptions,
};
use crate::fe::{FeMissingMode, FePlan};
use crate::frame::{
    frame_expand_2d_batch, frame_expand_reduced_batch, frame_extract_2d_batch,
    frame_extract_reduced_batch, frame_mask_2d_batch, frame_mask_reduced_batch,
};
use crate::gridbox_stats::{
    apply_gridbox_stats_batch_with_mode, apply_gridbox_stats_single_with_mode, GridBoxStat,
    GridBoxStatsOptions,
};
use crate::healpix::{
    grid_to_healpix_batch, healpix_interpolate_batch, healpix_interpolate_single,
    healpix_to_healpix_batch, HealpixInterpMethod,
};
use crate::kernels::{
    fpavg_kernel, fpint12_kernel, fpint4_kernel, fpint4x_kernel, fpnear_kernel, Fpint12Inputs,
    Fpint4Inputs, Fpint4xInputs, HaloKernelInputs,
};
use crate::knn::{
    apply_knn_batch_with_options, apply_knn_single_with_options, apply_restructure_batch,
    apply_restructure_single, DistanceWeighting, KnnOptions, KnnPick, LsmWeightConfig,
    MissingValueMode,
};
use crate::masked::{
    horizontal_masked_kernel_batch_field_major_for_grid, horizontal_masked_kernel_for_grid,
    MaskedApplyOptions,
};
use crate::nabla::{NablaOptions, NablaPlan};
use crate::ocean_cgrid::{
    agrid_to_cgrid, cgrid_divergence, cgrid_to_agrid, cgrid_vorticity, regrid_cgrid_vector,
    CGridRegridMethod, CGridTarget, CGridView, CoastlineMode, CoastlineSlip, E3Slice,
    StaggerWeighting,
};
use crate::physical::{
    clip_physical_field, correct_surface_orography, correct_surface_orography_with_constants,
    diagnose_sim_ref_max, diagnose_simulated_reflectivity, diagnose_surface_achmt,
    diagnose_surface_achmt_with_constants, fphor12_clip, modify_precipitation_field,
    modify_precipitation_field_batch, AchmtDiagnostics, AchmtOptions, ClipFieldOptions,
    Fphor12Mode, HorizontalSurfaceConstants, OrographyCorrectionOptions, OrographyCorrectionOutput,
    PhysicalFieldKind, SimRefMaxOptions, SimReflectivityConfig,
};
use crate::plan::{
    horizontal_halo_kernel, horizontal_halo_kernel_batch, horizontal_halo_kernel_batch_for_grid,
    horizontal_halo_kernel_for_grid, horizontal_regular_kernel, horizontal_regular_kernel_batch,
    horizontal_regular_kernel_batch_field_major,
    horizontal_regular_kernel_batch_field_major_for_grid_with_polar_mode,
    horizontal_regular_kernel_batch_for_grid_with_polar_mode,
    horizontal_regular_kernel_for_grid_with_polar_mode, RegularHorizontalPlan,
};
use crate::projection::{rotate_tensor_field, rotate_vector_field};
use crate::suhow::{InterpolationMethod, MonotonicMode, PolarMode, SourceRowGrid};
use crate::vector::{apply_weights_csr_vector, cartesian_3d_to_uv, uv_to_cartesian_3d};
use crate::voronoi::{
    apply_voronoi_batch_with_mode, apply_voronoi_single_with_mode,
    apply_voronoi_stats_batch_with_mode, apply_voronoi_stats_single_with_mode, VoronoiConfig,
    VoronoiStat,
};
use crate::weights::{
    apply_csr_batch, apply_csr_into_slice, apply_quadratic12_monotonic_stencil_batch, CsrWeights,
};
use crate::weights_interop::{coo_1based_to_csr, csr_to_coo_1based};

/// Concrete 1-based index slice for non-generic COO-to-CSR conversion.
#[derive(Clone, Copy)]
pub enum OneBasedIndexSlice<'a> {
    /// 32-bit signed 1-based indices.
    I32(&'a [i32]),
    /// 64-bit signed 1-based indices.
    I64(&'a [i64]),
    /// 32-bit unsigned 1-based indices.
    U32(&'a [u32]),
    /// 64-bit unsigned 1-based indices.
    U64(&'a [u64]),
}

macro_rules! impl_horizontal_plans_concrete {
    ($T:ty, $doc:literal, $fe_s:ident, $fe_b:ident, $ng:ident, $nd:ident, $nc:ident, $nl:ident, $reg_fm:ident) => {
        impl FePlan {
            #[doc = concat!("Non-generic `", $doc, "` entry point for [`FePlan::apply_single_into_with_mode`].")]
            #[inline(never)]
            pub fn $fe_s(&self, values: &[$T], out: &mut [$T], mode: FeMissingMode) -> Result<()> {
                self.apply_single_into_with_mode::<$T>(values, out, mode)
            }

            #[doc = concat!("Non-generic `", $doc, "` entry point for [`FePlan::apply_batch_into_with_mode`].")]
            #[inline(never)]
            pub fn $fe_b(
                &self,
                values: &[$T],
                nfields: usize,
                out: &mut [$T],
                mode: FeMissingMode,
            ) -> Result<()> {
                self.apply_batch_into_with_mode::<$T>(values, nfields, out, mode)
            }
        }

        impl NablaPlan {
            #[doc = concat!("Non-generic `", $doc, "` entry point for [`NablaPlan::gradient_batch`].")]
            #[inline(never)]
            pub fn $ng(
                &self,
                values: &[$T],
                nfields: usize,
                src_mask: Option<&[bool]>,
                options: NablaOptions,
            ) -> Result<(Vec<$T>, Vec<$T>)> {
                self.gradient_batch::<$T>(values, nfields, src_mask, options)
            }

            #[doc = concat!("Non-generic `", $doc, "` entry point for [`NablaPlan::divergence_batch`].")]
            #[inline(never)]
            pub fn $nd(
                &self,
                u: &[$T],
                v: &[$T],
                nfields: usize,
                src_mask: Option<&[bool]>,
                options: NablaOptions,
            ) -> Result<Vec<$T>> {
                self.divergence_batch::<$T>(u, v, nfields, src_mask, options)
            }

            #[doc = concat!("Non-generic `", $doc, "` entry point for [`NablaPlan::curl_batch`].")]
            #[inline(never)]
            pub fn $nc(
                &self,
                u: &[$T],
                v: &[$T],
                nfields: usize,
                src_mask: Option<&[bool]>,
                options: NablaOptions,
            ) -> Result<Vec<$T>> {
                self.curl_batch::<$T>(u, v, nfields, src_mask, options)
            }

            #[doc = concat!("Non-generic `", $doc, "` entry point for [`NablaPlan::laplacian_batch`].")]
            #[inline(never)]
            pub fn $nl(
                &self,
                values: &[$T],
                nfields: usize,
                src_mask: Option<&[bool]>,
                options: NablaOptions,
            ) -> Result<Vec<$T>> {
                self.laplacian_batch::<$T>(values, nfields, src_mask, options)
            }
        }

        impl RegularHorizontalPlan {
            #[doc = concat!("Non-generic `", $doc, "` entry point for [`RegularHorizontalPlan::apply_batch_field_major_into`].")]
            #[inline(never)]
            pub fn $reg_fm(&self, values: &[$T], nfields: usize, out: &mut [$T]) -> Result<()> {
                self.apply_batch_field_major_into::<$T>(values, nfields, out)
            }
        }
    };
}

impl_horizontal_plans_concrete!(
    f32,
    "f32",
    apply_single_into_with_mode_f32,
    apply_batch_into_with_mode_f32,
    gradient_batch_f32,
    divergence_batch_f32,
    curl_batch_f32,
    laplacian_batch_f32,
    apply_batch_field_major_into_f32
);

impl_horizontal_plans_concrete!(
    f64,
    "f64",
    apply_single_into_with_mode_f64,
    apply_batch_into_with_mode_f64,
    gradient_batch_f64,
    divergence_batch_f64,
    curl_batch_f64,
    laplacian_batch_f64,
    apply_batch_field_major_into_f64
);

macro_rules! define_horizontal_free_a {
    ($T:ty, $doc:literal,
        $crop_reg:ident, $roll_reg:ident, $crop_red:ident, $shift_red:ident, $crop_idx:ident, $crop_bbox:ident,
        $cons_b:ident, $cons_bm:ident, $cons_sm:ident,
        $cons_mw:ident, $cons2_bm:ident, $cons2_sm:ident,
        $fct_b:ident, $fct_mw:ident, $caas_b:ident,
        $fm2d:ident, $fe2d:ident, $fx2d:ident, $fmred:ident, $fered:ident, $fxred:ident,
        $gbs_s:ident, $gbs_b:ident,
        $hp_s:ident, $hp_b:ident, $hp_hp:ident, $g_hp:ident,
        $fp4:ident, $fp12:ident, $fp4x:ident, $fpavg:ident, $fpnear:ident,
        $knn_s:ident, $knn_b:ident, $rest_s:ident, $rest_b:ident,
        $mask_s:ident, $mask_b:ident
    ) => {
        #[doc = concat!("Non-generic `", $doc, "` entry point for [`crop_regular_2d_batch`].")]
        #[inline(never)]
        pub fn $crop_reg(values: &[$T], n_outer: usize, nlat: usize, nlon: usize, plan: &Regular2DCropPlan) -> Result<Vec<$T>> {
            crop_regular_2d_batch::<$T>(values, n_outer, nlat, nlon, plan)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`roll_regular_longitude_batch`].")]
        #[inline(never)]
        pub fn $roll_reg(values: &[$T], n_outer: usize, nlat: usize, nlon: usize, lons: &[f64], target_west: f64) -> Result<(Vec<$T>, Vec<f64>)> {
            roll_regular_longitude_batch::<$T>(values, n_outer, nlat, nlon, lons, target_west)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`crop_reduced_gaussian_batch`].")]
        #[inline(never)]
        pub fn $crop_red(values: &[$T], n_outer: usize, npts_in: usize, plan: &ReducedGaussianCropPlan) -> Result<Vec<$T>> {
            crop_reduced_gaussian_batch::<$T>(values, n_outer, npts_in, plan)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`shift_reduced_gaussian_longitude_batch`].")]
        #[allow(clippy::too_many_arguments)]
        #[inline(never)]
        pub fn $shift_red(values: &[$T], n_outer: usize, npts: usize, pl: &[usize], ring_first_lons: Option<&[f64]>, target_west: f64, compute_coords: bool) -> Result<(Vec<$T>, Option<Vec<f64>>)> {
            shift_reduced_gaussian_longitude_batch::<$T>(values, n_outer, npts, pl, ring_first_lons, target_west, compute_coords)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`crop_indexed_1d_batch`].")]
        #[inline(never)]
        pub fn $crop_idx(values: &[$T], n_outer: usize, npts_in: usize, indices: &[usize]) -> Result<Vec<$T>> {
            crop_indexed_1d_batch::<$T>(values, n_outer, npts_in, indices)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`crop_2d_bbox_batch`].")]
        #[inline(never)]
        pub fn $crop_bbox(values: &[$T], n_outer: usize, ny: usize, nx: usize, plan: &Bbox2DCropPlan, mask_outside: bool) -> Result<Vec<$T>> {
            crop_2d_bbox_batch::<$T>(values, n_outer, ny, nx, plan, mask_outside)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`apply_conservative_batch`].")]
        #[inline(never)]
        pub fn $cons_b(values: &[$T], nfields: usize, src: &ConservativeGrid, tgt: &ConservativeGrid, src_mask: Option<&[bool]>) -> Result<Vec<$T>> {
            apply_conservative_batch::<$T>(values, nfields, src, tgt, src_mask)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`apply_conservative_batch_with_mode`].")]
        #[inline(never)]
        pub fn $cons_bm(values: &[$T], nfields: usize, src: &ConservativeGrid, tgt: &ConservativeGrid, src_mask: Option<&[bool]>, missing_mode: MissingValueMode) -> Result<Vec<$T>> {
            apply_conservative_batch_with_mode::<$T>(values, nfields, src, tgt, src_mask, missing_mode)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`apply_conservative_single_with_mode`].")]
        #[inline(never)]
        pub fn $cons_sm(values: &[$T], src: &ConservativeGrid, tgt: &ConservativeGrid, src_mask: Option<&[bool]>, missing_mode: MissingValueMode) -> Result<Vec<$T>> {
            apply_conservative_single_with_mode::<$T>(values, src, tgt, src_mask, missing_mode)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`apply_mass_weighted_conservative_batch`].")]
        #[allow(clippy::too_many_arguments)]
        #[inline(never)]
        pub fn $cons_mw(q: &[$T], dp_input: MassWeightDpInput<'_, $T>, nfields: usize, src: &ConservativeGrid, tgt: &ConservativeGrid, order: u8, limiter: SlopeLimiter, src_mask: Option<&[bool]>, missing_mode: MissingValueMode, empty_error: bool, empty_fill: f64, return_dp: bool) -> Result<(Vec<$T>, Option<Vec<$T>>)> {
            apply_mass_weighted_conservative_batch::<$T>(q, dp_input, nfields, src, tgt, order, limiter, src_mask, missing_mode, empty_error, empty_fill, return_dp)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`apply_conservative_2nd_batch_with_mode`].")]
        #[allow(clippy::too_many_arguments)]
        #[inline(never)]
        pub fn $cons2_bm(values: &[$T], nfields: usize, src: &ConservativeGrid, tgt: &ConservativeGrid, src_mask: Option<&[bool]>, limiter: SlopeLimiter, missing_mode: MissingValueMode) -> Result<Vec<$T>> {
            apply_conservative_2nd_batch_with_mode::<$T>(values, nfields, src, tgt, src_mask, limiter, missing_mode)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`apply_conservative_2nd_single_with_mode`].")]
        #[inline(never)]
        pub fn $cons2_sm(values: &[$T], src: &ConservativeGrid, tgt: &ConservativeGrid, src_mask: Option<&[bool]>, limiter: SlopeLimiter, missing_mode: MissingValueMode) -> Result<Vec<$T>> {
            apply_conservative_2nd_single_with_mode::<$T>(values, src, tgt, src_mask, limiter, missing_mode)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`apply_conservative_fct_batch`].")]
        #[allow(clippy::too_many_arguments)]
        #[inline(never)]
        pub fn $fct_b(values: &[$T], nfields: usize, src: &ConservativeGrid, tgt: &ConservativeGrid, order: u8, limiter: SlopeLimiter, src_mask: Option<&[bool]>, missing_mode: MissingValueMode, options: &PropertyPreservationOptions) -> Result<Vec<$T>> {
            apply_conservative_fct_batch::<$T>(values, nfields, src, tgt, order, limiter, src_mask, missing_mode, options)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`apply_mass_weighted_conservative_fct_batch`].")]
        #[allow(clippy::too_many_arguments)]
        #[inline(never)]
        pub fn $fct_mw(q: &[$T], dp_input: MassWeightDpInput<'_, $T>, nfields: usize, src: &ConservativeGrid, tgt: &ConservativeGrid, order: u8, limiter: SlopeLimiter, src_mask: Option<&[bool]>, missing_mode: MissingValueMode, empty_error: bool, empty_fill: f64, return_dp: bool, options: &PropertyPreservationOptions) -> Result<(Vec<$T>, Option<Vec<$T>>)> {
            apply_mass_weighted_conservative_fct_batch::<$T>(q, dp_input, nfields, src, tgt, order, limiter, src_mask, missing_mode, empty_error, empty_fill, return_dp, options)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`apply_caas_filter_batch_slices`].")]
        #[allow(clippy::too_many_arguments)]
        #[inline(never)]
        pub fn $caas_b(values: &[$T], nfields: usize, n_pts: usize, weights: Option<CaasAuxSlice<'_>>, lo_arr: Option<CaasAuxSlice<'_>>, hi_arr: Option<CaasAuxSlice<'_>>, use_global_bounds: bool, min_val: Option<f64>, max_val: Option<f64>) -> Result<Vec<$T>> {
            apply_caas_filter_batch_slices::<$T>(values, nfields, n_pts, weights, lo_arr, hi_arr, use_global_bounds, min_val, max_val)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`frame_mask_2d_batch`].")]
        #[inline(never)]
        pub fn $fm2d(values: &[$T], nfields: usize, ny: usize, nx: usize, frame: usize, fill_value: $T) -> Result<Vec<$T>> {
            frame_mask_2d_batch::<$T>(values, nfields, ny, nx, frame, fill_value)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`frame_extract_2d_batch`].")]
        #[inline(never)]
        pub fn $fe2d(values: &[$T], nfields: usize, ny: usize, nx: usize, frame: usize) -> Result<Vec<$T>> {
            frame_extract_2d_batch::<$T>(values, nfields, ny, nx, frame)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`frame_expand_2d_batch`].")]
        #[inline(never)]
        pub fn $fx2d(frame_values: &[$T], nfields: usize, ny: usize, nx: usize, frame: usize, fill_value: $T) -> Result<Vec<$T>> {
            frame_expand_2d_batch::<$T>(frame_values, nfields, ny, nx, frame, fill_value)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`frame_mask_reduced_batch`].")]
        #[inline(never)]
        pub fn $fmred(values: &[$T], nfields: usize, pl: &[usize], frame: usize, fill_value: $T) -> Result<Vec<$T>> {
            frame_mask_reduced_batch::<$T>(values, nfields, pl, frame, fill_value)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`frame_extract_reduced_batch`].")]
        #[inline(never)]
        pub fn $fered(values: &[$T], nfields: usize, pl: &[usize], frame: usize) -> Result<Vec<$T>> {
            frame_extract_reduced_batch::<$T>(values, nfields, pl, frame)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`frame_expand_reduced_batch`].")]
        #[inline(never)]
        pub fn $fxred(frame_values: &[$T], nfields: usize, pl: &[usize], frame: usize, fill_value: $T) -> Result<Vec<$T>> {
            frame_expand_reduced_batch::<$T>(frame_values, nfields, pl, frame, fill_value)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`apply_gridbox_stats_single_with_mode`].")]
        #[allow(clippy::too_many_arguments)]
        #[inline(never)]
        pub fn $gbs_s(values: &[$T], src: &ConservativeGrid, tgt: &ConservativeGrid, src_mask: Option<&[bool]>, stat: GridBoxStat, options: &GridBoxStatsOptions, missing_mode: MissingValueMode) -> Result<Vec<$T>> {
            apply_gridbox_stats_single_with_mode::<$T>(values, src, tgt, src_mask, stat, options, missing_mode)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`apply_gridbox_stats_batch_with_mode`].")]
        #[allow(clippy::too_many_arguments)]
        #[inline(never)]
        pub fn $gbs_b(values: &[$T], nfields: usize, src: &ConservativeGrid, tgt: &ConservativeGrid, src_mask: Option<&[bool]>, stat: GridBoxStat, options: &GridBoxStatsOptions, missing_mode: MissingValueMode) -> Result<Vec<$T>> {
            apply_gridbox_stats_batch_with_mode::<$T>(values, nfields, src, tgt, src_mask, stat, options, missing_mode)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`healpix_interpolate_single`].")]
        #[inline(never)]
        pub fn $hp_s(values: &[$T], source: HealpixGridSpec, target_lats_rad: &[f64], target_lons_rad: &[f64], method: HealpixInterpMethod) -> Result<Vec<$T>> {
            healpix_interpolate_single::<$T>(values, source, target_lats_rad, target_lons_rad, method)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`healpix_interpolate_batch`].")]
        #[inline(never)]
        pub fn $hp_b(values: &[$T], nfields: usize, source: HealpixGridSpec, target_lats_rad: &[f64], target_lons_rad: &[f64], method: HealpixInterpMethod) -> Result<Vec<$T>> {
            healpix_interpolate_batch::<$T>(values, nfields, source, target_lats_rad, target_lons_rad, method)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`healpix_to_healpix_batch`].")]
        #[inline(never)]
        pub fn $hp_hp(values: &[$T], nfields: usize, source: HealpixGridSpec, target: HealpixGridSpec, method: HealpixInterpMethod) -> Result<Vec<$T>> {
            healpix_to_healpix_batch::<$T>(values, nfields, source, target, method)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`grid_to_healpix_batch`].")]
        #[allow(clippy::too_many_arguments)]
        #[inline(never)]
        pub fn $g_hp(values: &[$T], nfields: usize, source_grid: SourceRowGrid, source_lats_rad: &[f64], target_hp: HealpixGridSpec, method: HealpixInterpMethod, polar_mode: PolarMode) -> Result<Vec<$T>> {
            grid_to_healpix_batch::<$T>(values, nfields, source_grid, source_lats_rad, target_hp, method, polar_mode)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`fpint4_kernel`].")]
        #[inline(never)]
        pub fn $fp4(inputs: &Fpint4Inputs<'_, $T>) -> Result<Vec<$T>> {
            fpint4_kernel::<$T>(inputs)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`fpint12_kernel`].")]
        #[inline(never)]
        pub fn $fp12(inputs: &Fpint12Inputs<'_, $T>) -> Result<Vec<$T>> {
            fpint12_kernel::<$T>(inputs)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`fpint4x_kernel`].")]
        #[inline(never)]
        pub fn $fp4x(inputs: &Fpint4xInputs<'_, $T>) -> Result<Vec<$T>> {
            fpint4x_kernel::<$T>(inputs)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`fpavg_kernel`].")]
        #[inline(never)]
        pub fn $fpavg(inputs: &HaloKernelInputs<'_, $T>) -> Result<Vec<$T>> {
            fpavg_kernel::<$T>(inputs)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`fpnear_kernel`].")]
        #[inline(never)]
        pub fn $fpnear(inputs: &HaloKernelInputs<'_, $T>) -> Result<Vec<$T>> {
            fpnear_kernel::<$T>(inputs)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`apply_knn_single_with_options`].")]
        #[allow(clippy::too_many_arguments)]
        #[inline(never)]
        pub fn $knn_s(values: &[$T], src_lats_rad: &[f64], src_lons_rad: &[f64], tgt_lats_rad: &[f64], tgt_lons_rad: &[f64], pick: KnnPick, weighting: DistanceWeighting, lsm_weight: Option<&LsmWeightConfig>, src_mask: Option<&[bool]>, missing_mode: MissingValueMode, options: KnnOptions) -> Result<Vec<$T>> {
            apply_knn_single_with_options::<$T>(values, src_lats_rad, src_lons_rad, tgt_lats_rad, tgt_lons_rad, pick, weighting, lsm_weight, src_mask, missing_mode, options)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`apply_knn_batch_with_options`].")]
        #[allow(clippy::too_many_arguments)]
        #[inline(never)]
        pub fn $knn_b(values: &[$T], nfields: usize, src_lats_rad: &[f64], src_lons_rad: &[f64], tgt_lats_rad: &[f64], tgt_lons_rad: &[f64], pick: KnnPick, weighting: DistanceWeighting, lsm_weight: Option<&LsmWeightConfig>, src_mask: Option<&[bool]>, missing_mode: MissingValueMode, options: KnnOptions) -> Result<Vec<$T>> {
            apply_knn_batch_with_options::<$T>(values, nfields, src_lats_rad, src_lons_rad, tgt_lats_rad, tgt_lons_rad, pick, weighting, lsm_weight, src_mask, missing_mode, options)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`apply_restructure_single`].")]
        #[allow(clippy::too_many_arguments)]
        #[inline(never)]
        pub fn $rest_s(values: &[$T], src_lats_rad: &[f64], src_lons_rad: &[f64], tgt_lats_rad: &[f64], tgt_lons_rad: &[f64], max_distance_m: Option<f64>, src_mask: Option<&[bool]>, fill_value: f64) -> Result<Vec<$T>> {
            apply_restructure_single::<$T>(values, src_lats_rad, src_lons_rad, tgt_lats_rad, tgt_lons_rad, max_distance_m, src_mask, fill_value)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`apply_restructure_batch`].")]
        #[allow(clippy::too_many_arguments)]
        #[inline(never)]
        pub fn $rest_b(values: &[$T], nfields: usize, src_lats_rad: &[f64], src_lons_rad: &[f64], tgt_lats_rad: &[f64], tgt_lons_rad: &[f64], max_distance_m: Option<f64>, src_mask: Option<&[bool]>, fill_value: f64) -> Result<Vec<$T>> {
            apply_restructure_batch::<$T>(values, nfields, src_lats_rad, src_lons_rad, tgt_lats_rad, tgt_lons_rad, max_distance_m, src_mask, fill_value)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`horizontal_masked_kernel_for_grid`].")]
        #[allow(clippy::too_many_arguments)]
        #[inline(never)]
        pub fn $mask_s(values: &[$T], source_grid: SourceRowGrid, source_lats: &[f64], target_lats: &[f64], target_lons: &[f64], method: InterpolationMethod, monotonic: MonotonicMode, kslwide: usize, opts: MaskedApplyOptions<'_>) -> Result<Vec<$T>> {
            horizontal_masked_kernel_for_grid::<$T>(values, source_grid, source_lats, target_lats, target_lons, method, monotonic, kslwide, opts)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`horizontal_masked_kernel_batch_field_major_for_grid`].")]
        #[allow(clippy::too_many_arguments)]
        #[inline(never)]
        pub fn $mask_b(values: &[$T], nfields: usize, source_grid: SourceRowGrid, source_lats: &[f64], target_lats: &[f64], target_lons: &[f64], method: InterpolationMethod, monotonic: MonotonicMode, kslwide: usize, opts: MaskedApplyOptions<'_>) -> Result<Vec<$T>> {
            horizontal_masked_kernel_batch_field_major_for_grid::<$T>(values, nfields, source_grid, source_lats, target_lats, target_lons, method, monotonic, kslwide, opts)
        }
    };
}

define_horizontal_free_a!(
    f32,
    "f32",
    crop_regular_2d_batch_f32,
    roll_regular_longitude_batch_f32,
    crop_reduced_gaussian_batch_f32,
    shift_reduced_gaussian_longitude_batch_f32,
    crop_indexed_1d_batch_f32,
    crop_2d_bbox_batch_f32,
    apply_conservative_batch_f32,
    apply_conservative_batch_with_mode_f32,
    apply_conservative_single_with_mode_f32,
    apply_mass_weighted_conservative_batch_f32,
    apply_conservative_2nd_batch_with_mode_f32,
    apply_conservative_2nd_single_with_mode_f32,
    apply_conservative_fct_batch_f32,
    apply_mass_weighted_conservative_fct_batch_f32,
    apply_caas_filter_batch_slices_f32,
    frame_mask_2d_batch_f32,
    frame_extract_2d_batch_f32,
    frame_expand_2d_batch_f32,
    frame_mask_reduced_batch_f32,
    frame_extract_reduced_batch_f32,
    frame_expand_reduced_batch_f32,
    apply_gridbox_stats_single_with_mode_f32,
    apply_gridbox_stats_batch_with_mode_f32,
    healpix_interpolate_single_f32,
    healpix_interpolate_batch_f32,
    healpix_to_healpix_batch_f32,
    grid_to_healpix_batch_f32,
    fpint4_kernel_f32,
    fpint12_kernel_f32,
    fpint4x_kernel_f32,
    fpavg_kernel_f32,
    fpnear_kernel_f32,
    apply_knn_single_with_options_f32,
    apply_knn_batch_with_options_f32,
    apply_restructure_single_f32,
    apply_restructure_batch_f32,
    horizontal_masked_kernel_for_grid_f32,
    horizontal_masked_kernel_batch_field_major_for_grid_f32
);

define_horizontal_free_a!(
    f64,
    "f64",
    crop_regular_2d_batch_f64,
    roll_regular_longitude_batch_f64,
    crop_reduced_gaussian_batch_f64,
    shift_reduced_gaussian_longitude_batch_f64,
    crop_indexed_1d_batch_f64,
    crop_2d_bbox_batch_f64,
    apply_conservative_batch_f64,
    apply_conservative_batch_with_mode_f64,
    apply_conservative_single_with_mode_f64,
    apply_mass_weighted_conservative_batch_f64,
    apply_conservative_2nd_batch_with_mode_f64,
    apply_conservative_2nd_single_with_mode_f64,
    apply_conservative_fct_batch_f64,
    apply_mass_weighted_conservative_fct_batch_f64,
    apply_caas_filter_batch_slices_f64,
    frame_mask_2d_batch_f64,
    frame_extract_2d_batch_f64,
    frame_expand_2d_batch_f64,
    frame_mask_reduced_batch_f64,
    frame_extract_reduced_batch_f64,
    frame_expand_reduced_batch_f64,
    apply_gridbox_stats_single_with_mode_f64,
    apply_gridbox_stats_batch_with_mode_f64,
    healpix_interpolate_single_f64,
    healpix_interpolate_batch_f64,
    healpix_to_healpix_batch_f64,
    grid_to_healpix_batch_f64,
    fpint4_kernel_f64,
    fpint12_kernel_f64,
    fpint4x_kernel_f64,
    fpavg_kernel_f64,
    fpnear_kernel_f64,
    apply_knn_single_with_options_f64,
    apply_knn_batch_with_options_f64,
    apply_restructure_single_f64,
    apply_restructure_batch_f64,
    horizontal_masked_kernel_for_grid_f64,
    horizontal_masked_kernel_batch_field_major_for_grid_f64
);

macro_rules! define_horizontal_free_b {
    ($T:ty, $doc:literal,
        $cg_div:ident, $cg_vort:ident, $cg_to_a:ident, $a_to_cg:ident, $cg_reg:ident,
        $orog_c:ident, $orog:ident, $fphor12:ident, $clip:ident, $achmt_c:ident, $achmt:ident, $prec:ident, $prec_b:ident, $simmax:ident, $simref:ident,
        $hreg:ident, $hreg_g:ident, $hreg_b:ident, $hreg_bg:ident, $hreg_bfm:ident, $hreg_bfmg:ident,
        $hhalo:ident, $hhalo_g:ident, $hhalo_b:ident, $hhalo_bg:ident,
        $rot_v:ident, $rot_t:ident,
        $uv3:ident, $c3uv:ident, $csrv:ident,
        $vor_s:ident, $vor_b:ident, $vors_s:ident, $vors_b:ident,
        $csr_b:ident, $csr_i:ident, $q12:ident
    ) => {
        #[doc = concat!("Non-generic `", $doc, "` entry point for [`cgrid_divergence`].")]
        #[inline(never)]
        pub fn $cg_div(u: &[$T], v: &[$T], n_outer: usize, grid: &CGridView<'_>, e3u: E3Slice<'_>, e3v: E3Slice<'_>, e3t: E3Slice<'_>) -> Result<Vec<$T>> {
            cgrid_divergence::<$T>(u, v, n_outer, grid, e3u, e3v, e3t)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`cgrid_vorticity`].")]
        #[inline(never)]
        pub fn $cg_vort(u: &[$T], v: &[$T], n_outer: usize, grid: &CGridView<'_>, slip: CoastlineSlip) -> Result<Vec<$T>> {
            cgrid_vorticity::<$T>(u, v, n_outer, grid, slip)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`cgrid_to_agrid`].")]
        #[allow(clippy::too_many_arguments)]
        #[inline(never)]
        pub fn $cg_to_a(u: &[$T], v: &[$T], n_outer: usize, grid: &CGridView<'_>, weighting: StaggerWeighting, coastline_mode: CoastlineMode, rotate_to_geographic: bool, e3u: E3Slice<'_>, e3v: E3Slice<'_>) -> Result<(Vec<$T>, Vec<$T>)> {
            cgrid_to_agrid::<$T>(u, v, n_outer, grid, weighting, coastline_mode, rotate_to_geographic, e3u, e3v)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`agrid_to_cgrid`].")]
        #[inline(never)]
        pub fn $a_to_cg(u_t: &[$T], v_t: &[$T], n_outer: usize, grid: &CGridView<'_>, geographic: bool, weighting: StaggerWeighting, dry_value: f64) -> Result<(Vec<$T>, Vec<$T>)> {
            agrid_to_cgrid::<$T>(u_t, v_t, n_outer, grid, geographic, weighting, dry_value)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`regrid_cgrid_vector`].")]
        #[allow(clippy::too_many_arguments)]
        #[inline(never)]
        pub fn $cg_reg(u: &[$T], v: &[$T], n_outer: usize, src: &CGridView<'_>, tgt: &CGridTarget<'_>, method: CGridRegridMethod, missing_mode: MissingValueMode, weighting: StaggerWeighting, coastline_mode: CoastlineMode, e3u: E3Slice<'_>, e3v: E3Slice<'_>, tgt_mask_a: Option<&[bool]>) -> Result<(Vec<$T>, Vec<$T>)> {
            regrid_cgrid_vector::<$T>(u, v, n_outer, src, tgt, method, missing_mode, weighting, coastline_mode, e3u, e3v, tgt_mask_a)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`correct_surface_orography_with_constants`].")]
        #[allow(clippy::too_many_arguments)]
        #[inline(never)]
        pub fn $orog_c(source_orography: &[$T], target_orography: &[$T], sp: Option<&[$T]>, t2m: Option<&[$T]>, ts: Option<&[$T]>, q2m: Option<&[$T]>, rh2m: Option<&[$T]>, options: OrographyCorrectionOptions, constants: Option<&ThermodynamicConstants>, surface_constants: Option<&HorizontalSurfaceConstants>) -> Result<OrographyCorrectionOutput<$T>> {
            correct_surface_orography_with_constants::<$T>(source_orography, target_orography, sp, t2m, ts, q2m, rh2m, options, constants, surface_constants)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`correct_surface_orography`].")]
        #[allow(clippy::too_many_arguments)]
        #[inline(never)]
        pub fn $orog(source_orography: &[$T], target_orography: &[$T], sp: Option<&[$T]>, t2m: Option<&[$T]>, ts: Option<&[$T]>, q2m: Option<&[$T]>, rh2m: Option<&[$T]>, options: OrographyCorrectionOptions) -> Result<OrographyCorrectionOutput<$T>> {
            correct_surface_orography::<$T>(source_orography, target_orography, sp, t2m, ts, q2m, rh2m, options)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`fphor12_clip`].")]
        #[allow(clippy::too_many_arguments)]
        #[inline(never)]
        pub fn $fphor12(values: &[$T], mode: Fphor12Mode, lsm: Option<&[$T]>, psea: Option<&[$T]>, pmin: Option<&[$T]>, pmax: Option<&[$T]>, pscal: Option<&[$T]>, ptt: Option<&[$T]>, default_lsm: f64, default_sea: f64, default_min: f64, default_max: f64, default_scale: f64, default_threshold: f64) -> Result<Vec<$T>> {
            fphor12_clip::<$T>(values, mode, lsm, psea, pmin, pmax, pscal, ptt, default_lsm, default_sea, default_min, default_max, default_scale, default_threshold)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`clip_physical_field`].")]
        #[inline(never)]
        pub fn $clip(values: &[$T], kind: PhysicalFieldKind, options: ClipFieldOptions<'_, $T>) -> Result<Vec<$T>> {
            clip_physical_field::<$T>(values, kind, options)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`diagnose_surface_achmt_with_constants`].")]
        #[allow(clippy::too_many_arguments)]
        #[inline(never)]
        pub fn $achmt_c(t_low: &[$T], q_low: &[$T], u_low: &[$T], v_low: &[$T], ts: &[$T], qs: &[$T], z0m: &[$T], z0h: &[$T], z_low: Option<&[$T]>, p_surf: Option<&[$T]>, options: AchmtOptions, constants: Option<&ThermodynamicConstants>, surface_constants: Option<&HorizontalSurfaceConstants>) -> Result<AchmtDiagnostics<$T>> {
            diagnose_surface_achmt_with_constants::<$T>(t_low, q_low, u_low, v_low, ts, qs, z0m, z0h, z_low, p_surf, options, constants, surface_constants)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`diagnose_surface_achmt`].")]
        #[allow(clippy::too_many_arguments)]
        #[inline(never)]
        pub fn $achmt(t_low: &[$T], q_low: &[$T], u_low: &[$T], v_low: &[$T], ts: &[$T], qs: &[$T], z0m: &[$T], z0h: &[$T], z_low: Option<&[$T]>, p_surf: Option<&[$T]>, options: AchmtOptions) -> Result<AchmtDiagnostics<$T>> {
            diagnose_surface_achmt::<$T>(t_low, q_low, u_low, v_low, ts, qs, z0m, z0h, z_low, p_surf, options)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`modify_precipitation_field`].")]
        #[inline(never)]
        pub fn $prec(values: &[$T], grid: &SourceRowGrid) -> Result<Vec<$T>> {
            modify_precipitation_field::<$T>(values, grid)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`modify_precipitation_field_batch`].")]
        #[inline(never)]
        pub fn $prec_b(values: &[$T], grid: &SourceRowGrid, nfields: usize) -> Result<Vec<$T>> {
            modify_precipitation_field_batch::<$T>(values, grid, nfields)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`diagnose_sim_ref_max`].")]
        #[inline(never)]
        pub fn $simmax(reflectivity: &[$T], geopotential: &[$T], orography: Option<&[$T]>, n_outer: usize, nlev: usize, n_inner: usize, options: SimRefMaxOptions) -> Result<Vec<$T>> {
            diagnose_sim_ref_max::<$T>(reflectivity, geopotential, orography, n_outer, nlev, n_inner, options)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`diagnose_simulated_reflectivity`].")]
        #[allow(clippy::too_many_arguments)]
        #[inline(never)]
        pub fn $simref(temperature: &[$T], pressure: &[$T], specific_humidity: Option<&[$T]>, cloud_liquid: Option<&[$T]>, rain: Option<&[$T]>, cloud_ice: Option<&[$T]>, snow: Option<&[$T]>, graupel: Option<&[$T]>, r_moist: Option<&[$T]>, compute_mmh: bool, compute_dbz: bool, config: SimReflectivityConfig) -> Result<(Option<Vec<$T>>, Option<Vec<$T>>)> {
            diagnose_simulated_reflectivity::<$T>(temperature, pressure, specific_humidity, cloud_liquid, rain, cloud_ice, snow, graupel, r_moist, compute_mmh, compute_dbz, config)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`horizontal_regular_kernel`].")]
        #[allow(clippy::too_many_arguments)]
        #[inline(never)]
        pub fn $hreg(values: &[$T], source_spec: GaussianGridSpec, source_lats: &[f64], target_lats: &[f64], target_lons: &[f64], method: InterpolationMethod, monotonic: MonotonicMode) -> Result<Vec<$T>> {
            horizontal_regular_kernel::<$T>(values, source_spec, source_lats, target_lats, target_lons, method, monotonic)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`horizontal_regular_kernel_for_grid_with_polar_mode`].")]
        #[allow(clippy::too_many_arguments)]
        #[inline(never)]
        pub fn $hreg_g(values: &[$T], source_grid: SourceRowGrid, source_lats: &[f64], target_lats: &[f64], target_lons: &[f64], method: InterpolationMethod, monotonic: MonotonicMode, polar_mode: PolarMode) -> Result<Vec<$T>> {
            horizontal_regular_kernel_for_grid_with_polar_mode::<$T>(values, source_grid, source_lats, target_lats, target_lons, method, monotonic, polar_mode)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`horizontal_regular_kernel_batch`].")]
        #[allow(clippy::too_many_arguments)]
        #[inline(never)]
        pub fn $hreg_b(values: &[$T], nfields: usize, source_spec: GaussianGridSpec, source_lats: &[f64], target_lats: &[f64], target_lons: &[f64], method: InterpolationMethod, monotonic: MonotonicMode) -> Result<Vec<$T>> {
            horizontal_regular_kernel_batch::<$T>(values, nfields, source_spec, source_lats, target_lats, target_lons, method, monotonic)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`horizontal_regular_kernel_batch_for_grid_with_polar_mode`].")]
        #[allow(clippy::too_many_arguments)]
        #[inline(never)]
        pub fn $hreg_bg(values: &[$T], nfields: usize, source_grid: SourceRowGrid, source_lats: &[f64], target_lats: &[f64], target_lons: &[f64], method: InterpolationMethod, monotonic: MonotonicMode, polar_mode: PolarMode) -> Result<Vec<$T>> {
            horizontal_regular_kernel_batch_for_grid_with_polar_mode::<$T>(values, nfields, source_grid, source_lats, target_lats, target_lons, method, monotonic, polar_mode)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`horizontal_regular_kernel_batch_field_major`].")]
        #[allow(clippy::too_many_arguments)]
        #[inline(never)]
        pub fn $hreg_bfm(values: &[$T], nfields: usize, source_spec: GaussianGridSpec, source_lats: &[f64], target_lats: &[f64], target_lons: &[f64], method: InterpolationMethod, monotonic: MonotonicMode) -> Result<Vec<$T>> {
            horizontal_regular_kernel_batch_field_major::<$T>(values, nfields, source_spec, source_lats, target_lats, target_lons, method, monotonic)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`horizontal_regular_kernel_batch_field_major_for_grid_with_polar_mode`].")]
        #[allow(clippy::too_many_arguments)]
        #[inline(never)]
        pub fn $hreg_bfmg(values: &[$T], nfields: usize, source_grid: SourceRowGrid, source_lats: &[f64], target_lats: &[f64], target_lons: &[f64], method: InterpolationMethod, monotonic: MonotonicMode, polar_mode: PolarMode) -> Result<Vec<$T>> {
            horizontal_regular_kernel_batch_field_major_for_grid_with_polar_mode::<$T>(values, nfields, source_grid, source_lats, target_lats, target_lons, method, monotonic, polar_mode)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`horizontal_halo_kernel`].")]
        #[allow(clippy::too_many_arguments)]
        #[inline(never)]
        pub fn $hhalo(values: &[$T], source_spec: GaussianGridSpec, source_lats: &[f64], target_lats: &[f64], target_lons: &[f64], method: InterpolationMethod, kslwide: usize) -> Result<Vec<$T>> {
            horizontal_halo_kernel::<$T>(values, source_spec, source_lats, target_lats, target_lons, method, kslwide)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`horizontal_halo_kernel_for_grid`].")]
        #[allow(clippy::too_many_arguments)]
        #[inline(never)]
        pub fn $hhalo_g(values: &[$T], source_grid: SourceRowGrid, source_lats: &[f64], target_lats: &[f64], target_lons: &[f64], method: InterpolationMethod, kslwide: usize) -> Result<Vec<$T>> {
            horizontal_halo_kernel_for_grid::<$T>(values, source_grid, source_lats, target_lats, target_lons, method, kslwide)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`horizontal_halo_kernel_batch`].")]
        #[allow(clippy::too_many_arguments)]
        #[inline(never)]
        pub fn $hhalo_b(values: &[$T], nfields: usize, source_spec: GaussianGridSpec, source_lats: &[f64], target_lats: &[f64], target_lons: &[f64], method: InterpolationMethod, kslwide: usize) -> Result<Vec<$T>> {
            horizontal_halo_kernel_batch::<$T>(values, nfields, source_spec, source_lats, target_lats, target_lons, method, kslwide)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`horizontal_halo_kernel_batch_for_grid`].")]
        #[allow(clippy::too_many_arguments)]
        #[inline(never)]
        pub fn $hhalo_bg(values: &[$T], nfields: usize, source_grid: SourceRowGrid, source_lats: &[f64], target_lats: &[f64], target_lons: &[f64], method: InterpolationMethod, kslwide: usize) -> Result<Vec<$T>> {
            horizontal_halo_kernel_batch_for_grid::<$T>(values, nfields, source_grid, source_lats, target_lats, target_lons, method, kslwide)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`rotate_vector_field`].")]
        #[inline(never)]
        pub fn $rot_v(u: &[$T], v: &[$T], cos_alpha: &[$T], sin_alpha: &[$T], inverse: bool) -> Result<(Vec<$T>, Vec<$T>)> {
            rotate_vector_field::<$T>(u, v, cos_alpha, sin_alpha, inverse)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`rotate_tensor_field`].")]
        #[inline(never)]
        pub fn $rot_t(t11: &[$T], t12: &[$T], t22: &[$T], cos_alpha: &[$T], sin_alpha: &[$T], inverse: bool) -> Result<(Vec<$T>, Vec<$T>, Vec<$T>)> {
            rotate_tensor_field::<$T>(t11, t12, t22, cos_alpha, sin_alpha, inverse)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`uv_to_cartesian_3d`].")]
        #[inline(never)]
        pub fn $uv3(u: &[$T], v: &[$T], lats_rad: &[f64], lons_rad: &[f64], nfields: usize) -> Result<(Vec<$T>, Vec<$T>, Vec<$T>)> {
            uv_to_cartesian_3d::<$T>(u, v, lats_rad, lons_rad, nfields)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`cartesian_3d_to_uv`].")]
        #[inline(never)]
        pub fn $c3uv(vx: &[$T], vy: &[$T], vz: &[$T], lats_rad: &[f64], lons_rad: &[f64], nfields: usize) -> Result<(Vec<$T>, Vec<$T>)> {
            cartesian_3d_to_uv::<$T>(vx, vy, vz, lats_rad, lons_rad, nfields)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`apply_weights_csr_vector`].")]
        #[allow(clippy::too_many_arguments)]
        #[inline(never)]
        pub fn $csrv(row_ptr: &[u64], col_idx: &[u32], weights: &[f64], n_src: usize, src_lats_rad: &[f64], src_lons_rad: &[f64], tgt_lats_rad: &[f64], tgt_lons_rad: &[f64], u_values: &[$T], v_values: &[$T], nfields: usize, src_mask: Option<&[bool]>, missing_mode: MissingValueMode, src_rot_cos_sin: Option<(&[f64], &[f64])>, tgt_rot_cos_sin: Option<(&[f64], &[f64])>) -> Result<(Vec<$T>, Vec<$T>)> {
            apply_weights_csr_vector::<$T>(row_ptr, col_idx, weights, n_src, src_lats_rad, src_lons_rad, tgt_lats_rad, tgt_lons_rad, u_values, v_values, nfields, src_mask, missing_mode, src_rot_cos_sin, tgt_rot_cos_sin)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`apply_voronoi_single_with_mode`].")]
        #[allow(clippy::too_many_arguments)]
        #[inline(never)]
        pub fn $vor_s(values: &[$T], src_lats_rad: &[f64], src_lons_rad: &[f64], tgt_lats_rad: &[f64], tgt_lons_rad: &[f64], src_weights: Option<&[f64]>, src_lsm: Option<&[bool]>, tgt_lsm: Option<&[bool]>, config: &VoronoiConfig, missing_mode: MissingValueMode) -> Result<Vec<$T>> {
            apply_voronoi_single_with_mode::<$T>(values, src_lats_rad, src_lons_rad, tgt_lats_rad, tgt_lons_rad, src_weights, src_lsm, tgt_lsm, config, missing_mode)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`apply_voronoi_batch_with_mode`].")]
        #[allow(clippy::too_many_arguments)]
        #[inline(never)]
        pub fn $vor_b(values: &[$T], nfields: usize, src_lats_rad: &[f64], src_lons_rad: &[f64], tgt_lats_rad: &[f64], tgt_lons_rad: &[f64], src_weights: Option<&[f64]>, src_lsm: Option<&[bool]>, tgt_lsm: Option<&[bool]>, config: &VoronoiConfig, missing_mode: MissingValueMode) -> Result<Vec<$T>> {
            apply_voronoi_batch_with_mode::<$T>(values, nfields, src_lats_rad, src_lons_rad, tgt_lats_rad, tgt_lons_rad, src_weights, src_lsm, tgt_lsm, config, missing_mode)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`apply_voronoi_stats_single_with_mode`].")]
        #[allow(clippy::too_many_arguments)]
        #[inline(never)]
        pub fn $vors_s(values: &[$T], src_lats_rad: &[f64], src_lons_rad: &[f64], tgt_lats_rad: &[f64], tgt_lons_rad: &[f64], src_weights: Option<&[f64]>, src_lsm: Option<&[bool]>, tgt_lsm: Option<&[bool]>, config: &VoronoiConfig, stat: VoronoiStat, missing_mode: MissingValueMode) -> Result<Vec<$T>> {
            apply_voronoi_stats_single_with_mode::<$T>(values, src_lats_rad, src_lons_rad, tgt_lats_rad, tgt_lons_rad, src_weights, src_lsm, tgt_lsm, config, stat, missing_mode)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`apply_voronoi_stats_batch_with_mode`].")]
        #[allow(clippy::too_many_arguments)]
        #[inline(never)]
        pub fn $vors_b(values: &[$T], nfields: usize, src_lats_rad: &[f64], src_lons_rad: &[f64], tgt_lats_rad: &[f64], tgt_lons_rad: &[f64], src_weights: Option<&[f64]>, src_lsm: Option<&[bool]>, tgt_lsm: Option<&[bool]>, config: &VoronoiConfig, stat: VoronoiStat, missing_mode: MissingValueMode) -> Result<Vec<$T>> {
            apply_voronoi_stats_batch_with_mode::<$T>(values, nfields, src_lats_rad, src_lons_rad, tgt_lats_rad, tgt_lons_rad, src_weights, src_lsm, tgt_lsm, config, stat, missing_mode)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`apply_csr_batch`].")]
        #[allow(clippy::too_many_arguments)]
        #[inline(never)]
        pub fn $csr_b(row_ptr: &[u64], col_idx: &[u32], weights: &[f64], n_src: usize, values: &[$T], nfields: usize, src_mask: Option<&[bool]>, missing_mode: MissingValueMode) -> Result<Vec<$T>> {
            apply_csr_batch::<$T>(row_ptr, col_idx, weights, n_src, values, nfields, src_mask, missing_mode)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`apply_csr_into_slice`].")]
        #[allow(clippy::too_many_arguments)]
        #[inline(never)]
        pub fn $csr_i(row_ptr: &[u64], col_idx: &[u32], weights: &[f64], n_src: usize, values: &[$T], nfields: usize, src_mask: Option<&[bool]>, missing_mode: MissingValueMode, out: &mut [$T]) -> Result<()> {
            apply_csr_into_slice::<$T>(row_ptr, col_idx, weights, n_src, values, nfields, src_mask, missing_mode, out)
        }

        #[doc = concat!("Non-generic `", $doc, "` entry point for [`apply_quadratic12_monotonic_stencil_batch`].")]
        #[inline(never)]
        pub fn $q12(col_idx: &[u32], weights: &[f64], n_src: usize, values: &[$T], nfields: usize, src_mask: Option<&[bool]>, missing_mode: MissingValueMode) -> Result<Vec<$T>> {
            apply_quadratic12_monotonic_stencil_batch::<$T>(col_idx, weights, n_src, values, nfields, src_mask, missing_mode)
        }
    };
}

define_horizontal_free_b!(
    f32,
    "f32",
    cgrid_divergence_f32,
    cgrid_vorticity_f32,
    cgrid_to_agrid_f32,
    agrid_to_cgrid_f32,
    regrid_cgrid_vector_f32,
    correct_surface_orography_with_constants_f32,
    correct_surface_orography_f32,
    fphor12_clip_f32,
    clip_physical_field_f32,
    diagnose_surface_achmt_with_constants_f32,
    diagnose_surface_achmt_f32,
    modify_precipitation_field_f32,
    modify_precipitation_field_batch_f32,
    diagnose_sim_ref_max_f32,
    diagnose_simulated_reflectivity_f32,
    horizontal_regular_kernel_f32,
    horizontal_regular_kernel_for_grid_with_polar_mode_f32,
    horizontal_regular_kernel_batch_f32,
    horizontal_regular_kernel_batch_for_grid_with_polar_mode_f32,
    horizontal_regular_kernel_batch_field_major_f32,
    horizontal_regular_kernel_batch_field_major_for_grid_with_polar_mode_f32,
    horizontal_halo_kernel_f32,
    horizontal_halo_kernel_for_grid_f32,
    horizontal_halo_kernel_batch_f32,
    horizontal_halo_kernel_batch_for_grid_f32,
    rotate_vector_field_f32,
    rotate_tensor_field_f32,
    uv_to_cartesian_3d_f32,
    cartesian_3d_to_uv_f32,
    apply_weights_csr_vector_f32,
    apply_voronoi_single_with_mode_f32,
    apply_voronoi_batch_with_mode_f32,
    apply_voronoi_stats_single_with_mode_f32,
    apply_voronoi_stats_batch_with_mode_f32,
    apply_csr_batch_f32,
    apply_csr_into_slice_f32,
    apply_quadratic12_monotonic_stencil_batch_f32
);

define_horizontal_free_b!(
    f64,
    "f64",
    cgrid_divergence_f64,
    cgrid_vorticity_f64,
    cgrid_to_agrid_f64,
    agrid_to_cgrid_f64,
    regrid_cgrid_vector_f64,
    correct_surface_orography_with_constants_f64,
    correct_surface_orography_f64,
    fphor12_clip_f64,
    clip_physical_field_f64,
    diagnose_surface_achmt_with_constants_f64,
    diagnose_surface_achmt_f64,
    modify_precipitation_field_f64,
    modify_precipitation_field_batch_f64,
    diagnose_sim_ref_max_f64,
    diagnose_simulated_reflectivity_f64,
    horizontal_regular_kernel_f64,
    horizontal_regular_kernel_for_grid_with_polar_mode_f64,
    horizontal_regular_kernel_batch_f64,
    horizontal_regular_kernel_batch_for_grid_with_polar_mode_f64,
    horizontal_regular_kernel_batch_field_major_f64,
    horizontal_regular_kernel_batch_field_major_for_grid_with_polar_mode_f64,
    horizontal_halo_kernel_f64,
    horizontal_halo_kernel_for_grid_f64,
    horizontal_halo_kernel_batch_f64,
    horizontal_halo_kernel_batch_for_grid_f64,
    rotate_vector_field_f64,
    rotate_tensor_field_f64,
    uv_to_cartesian_3d_f64,
    cartesian_3d_to_uv_f64,
    apply_weights_csr_vector_f64,
    apply_voronoi_single_with_mode_f64,
    apply_voronoi_batch_with_mode_f64,
    apply_voronoi_stats_single_with_mode_f64,
    apply_voronoi_stats_batch_with_mode_f64,
    apply_csr_batch_f64,
    apply_csr_into_slice_f64,
    apply_quadratic12_monotonic_stencil_batch_f64
);

macro_rules! define_coo_to_csr_concrete {
    ($fn_name:ident, $W:ty, $doc:literal) => {
        #[doc = concat!("Non-generic `", $doc, "` entry point for [`coo_1based_to_csr`].")]
        #[inline(never)]
        pub fn $fn_name(
            row_1based: OneBasedIndexSlice<'_>,
            col_1based: OneBasedIndexSlice<'_>,
            weights: &[$W],
            n_tgt: usize,
            n_src: usize,
        ) -> Result<CsrWeights> {
            macro_rules! dispatch_col {
                ($r:expr) => {
                    match col_1based {
                        OneBasedIndexSlice::I32(c) => {
                            coo_1based_to_csr::<_, i32, $W>($r, c, weights, n_tgt, n_src)
                        }
                        OneBasedIndexSlice::I64(c) => {
                            coo_1based_to_csr::<_, i64, $W>($r, c, weights, n_tgt, n_src)
                        }
                        OneBasedIndexSlice::U32(c) => {
                            coo_1based_to_csr::<_, u32, $W>($r, c, weights, n_tgt, n_src)
                        }
                        OneBasedIndexSlice::U64(c) => {
                            coo_1based_to_csr::<_, u64, $W>($r, c, weights, n_tgt, n_src)
                        }
                    }
                };
            }
            match row_1based {
                OneBasedIndexSlice::I32(r) => dispatch_col!(r),
                OneBasedIndexSlice::I64(r) => dispatch_col!(r),
                OneBasedIndexSlice::U32(r) => dispatch_col!(r),
                OneBasedIndexSlice::U64(r) => dispatch_col!(r),
            }
        }
    };
}

define_coo_to_csr_concrete!(coo_1based_to_csr_f32, f32, "f32");
define_coo_to_csr_concrete!(coo_1based_to_csr_f64, f64, "f64");

macro_rules! define_csr_to_coo_concrete {
    ($fn_name:ident, $I:ty, $doc:literal) => {
        #[doc = concat!("Non-generic `", $doc, "` entry point for [`csr_to_coo_1based`].")]
        #[inline(never)]
        pub fn $fn_name(
            row_ptr: &[u64],
            col_idx: &[u32],
            n_src: usize,
        ) -> Result<(Vec<$I>, Vec<$I>)> {
            csr_to_coo_1based::<$I, $I>(row_ptr, col_idx, n_src)
        }
    };
}

define_csr_to_coo_concrete!(csr_to_coo_1based_i32, i32, "i32");
define_csr_to_coo_concrete!(csr_to_coo_1based_i64, i64, "i64");
define_csr_to_coo_concrete!(csr_to_coo_1based_u32, u32, "u32");
define_csr_to_coo_concrete!(csr_to_coo_1based_u64, u64, "u64");
