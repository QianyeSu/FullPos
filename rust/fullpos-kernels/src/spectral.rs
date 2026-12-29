//! Concrete `opt-level = 3` dispatch entry points for `fullpos-spectral` kernels.

use fullpos_core::{FullposFloat, GaussianGridSpec, Result};
use fullpos_spectral::helmholtz::SpectralNorms;
use fullpos_spectral::lam::LamSpectralNorms;
use fullpos_spectral::mass_correction::{
    GpmasscorResult, MassCorrectionConstants, SphericalPoissonResult,
};
use fullpos_spectral::{
    GpmasscorMode, HealpixSpectralPlan, HelmholtzOutputs, LamEzonePlan, LamFilterKind,
    LamSpectralGeometry, LamSpectralPlan, MapFactor, SchmidtParams, SpectralPlan,
    StretchedFilterMatrix, WindFrame,
};

/// Sealed float trait dispatching `fullpos-spectral` kernels to concrete `#[inline(never)]`
/// `f32`/`f64` instantiations compiled at `opt-level = 3`.
pub trait SpectralFloat: FullposFloat + Sized {
    #[allow(clippy::too_many_arguments)]
    fn spectral_plan_fit_into(
        plan: &SpectralPlan,
        values: &[Self],
        nfld: usize,
        out: &mut [Self],
    ) -> Result<()>;
    #[allow(clippy::too_many_arguments)]
    fn spectral_plan_synthesis_into(
        plan: &SpectralPlan,
        coefficients: &[Self],
        nfld: usize,
        out: &mut [Self],
    ) -> Result<()>;
    #[allow(clippy::too_many_arguments)]
    fn spectral_plan_filter_diagonal_into(
        plan: &SpectralPlan,
        values: &[Self],
        nfld: usize,
        profiles: Option<(&[f64], usize)>,
        out: &mut [Self],
    ) -> Result<()>;
    #[allow(clippy::too_many_arguments)]
    fn spectral_plan_filter_bandpass(
        plan: &SpectralPlan,
        values: &[Self],
        nfld: usize,
        min_m: usize,
        max_m: usize,
        min_n: usize,
        max_n: usize,
    ) -> Result<Vec<Self>>;
    #[allow(clippy::too_many_arguments)]
    fn spectral_plan_filter_stretched_into(
        plan: &SpectralPlan,
        values: &[Self],
        nfld: usize,
        filter: &StretchedFilterMatrix,
        out: &mut [Self],
    ) -> Result<()>;
    #[allow(clippy::too_many_arguments)]
    fn spectral_plan_filter_stretched_packed_into(
        plan: &SpectralPlan,
        values: &[Self],
        nfld: usize,
        nsmax: usize,
        packed_blocks: &[f64],
        out: &mut [Self],
    ) -> Result<()>;
    #[allow(clippy::too_many_arguments)]
    fn spectral_plan_vordiv_synthesis_into(
        plan: &SpectralPlan,
        vorticity: &[Self],
        divergence: &[Self],
        nvordiv: usize,
        out_uv: &mut [Self],
    ) -> Result<()>;
    #[allow(clippy::too_many_arguments)]
    fn spectral_plan_vector_scalar_diagnostics_into(
        plan: &SpectralPlan,
        u: &[Self],
        v: &[Self],
        scalars: &[Self],
        nvordiv: usize,
        nscalar: usize,
        out_vort: &mut [Self],
        out_div: &mut [Self],
        out_ns: &mut [Self],
        out_ew: &mut [Self],
    ) -> Result<()>;
    #[allow(clippy::too_many_arguments)]
    fn apply_cesaro_spectral(
        coeffs: &[Self],
        nfld: usize,
        trunc: usize,
        k: f64,
        tmin: usize,
    ) -> Result<Vec<Self>>;
    #[allow(clippy::too_many_arguments)]
    fn apply_bandpass_spectral(
        coeffs: &[Self],
        nfld: usize,
        trunc: usize,
        min_m: usize,
        max_m: usize,
        min_n: usize,
        max_n: usize,
    ) -> Result<Vec<Self>>;
    #[allow(clippy::too_many_arguments)]
    fn stretched_filter_apply_spectral_into(
        plan: &StretchedFilterMatrix,
        coeffs: &[Self],
        nfld: usize,
        out: &mut [Self],
    ) -> Result<()>;
    #[allow(clippy::too_many_arguments)]
    fn stretched_filter_apply_spectral_packed_into(
        nsmax: usize,
        packed_blocks: &[f64],
        coeffs: &[Self],
        nfld: usize,
        out: &mut [Self],
    ) -> Result<()>;
    #[allow(clippy::too_many_arguments)]
    fn healpix_plan_synthesis_into(
        plan: &HealpixSpectralPlan,
        coefficients: &[Self],
        nfld: usize,
        out: &mut [Self],
    ) -> Result<()>;
    #[allow(clippy::too_many_arguments)]
    fn healpix_plan_vordiv_synthesis_into(
        plan: &HealpixSpectralPlan,
        vorticity: &[Self],
        divergence: &[Self],
        nvordiv: usize,
        out_uv: &mut [Self],
    ) -> Result<()>;
    #[allow(clippy::too_many_arguments)]
    fn healpix_plan_fit_into(
        plan: &HealpixSpectralPlan,
        values: &[Self],
        nfld: usize,
        niter: usize,
        out_spec: &mut [Self],
    ) -> Result<()>;
    #[allow(clippy::too_many_arguments)]
    fn fpuv2kp_spectral(
        vorticity: &[Self],
        divergence: &[Self],
        nfld: usize,
        trunc: usize,
    ) -> Result<(Vec<Self>, Vec<Self>)>;
    #[allow(clippy::too_many_arguments)]
    fn spectral_norms(
        coefficients: &[Self],
        nfld: usize,
        trunc: usize,
        metric: Option<&[f64]>,
        zero_below_eps: bool,
    ) -> Result<SpectralNorms>;
    #[allow(clippy::too_many_arguments)]
    fn kinetic_energy_spectrum_spectral(
        vor_spec: &[Self],
        div_spec: &[Self],
        nfld: usize,
        trunc: usize,
    ) -> Result<(Vec<f64>, Vec<f64>, Vec<f64>)>;
    #[allow(clippy::too_many_arguments)]
    fn spectral_plan_uv_to_vordiv_spectral_into(
        plan: &SpectralPlan,
        u: &[Self],
        v: &[Self],
        nfld: usize,
        gm: MapFactor<'_>,
        out_vor: &mut [Self],
        out_div: &mut [Self],
    ) -> Result<()>;
    #[allow(clippy::too_many_arguments)]
    fn spectral_plan_helmholtz_decompose_into(
        plan: &SpectralPlan,
        u: &[Self],
        v: &[Self],
        nfld: usize,
        gm: MapFactor<'_>,
        out: HelmholtzOutputs<'_, Self>,
    ) -> Result<()>;
    #[allow(clippy::too_many_arguments)]
    fn spectral_plan_kinetic_energy_spectrum_grid(
        plan: &SpectralPlan,
        u: &[Self],
        v: &[Self],
        nfld: usize,
        gm: MapFactor<'_>,
    ) -> Result<(Vec<f64>, Vec<f64>, Vec<f64>)>;
    #[allow(clippy::too_many_arguments)]
    fn lam_plan_fit_into(
        plan: &LamSpectralPlan,
        values: &[Self],
        nfields: usize,
        out_spec: &mut [Self],
    ) -> Result<()>;
    #[allow(clippy::too_many_arguments)]
    fn lam_plan_synthesis_into(
        plan: &LamSpectralPlan,
        coeffs: &[Self],
        nfields: usize,
        out_grid: &mut [Self],
    ) -> Result<()>;
    #[allow(clippy::too_many_arguments)]
    fn lam_plan_derivatives_spectral_into(
        plan: &LamSpectralPlan,
        coeffs: &[Self],
        nfields: usize,
        out_dx: &mut [Self],
        out_dy: &mut [Self],
    ) -> Result<()>;
    #[allow(clippy::too_many_arguments)]
    fn lam_plan_derivatives_grid_into(
        plan: &LamSpectralPlan,
        values: &[Self],
        nfields: usize,
        out_dx: &mut [Self],
        out_dy: &mut [Self],
    ) -> Result<()>;
    #[allow(clippy::too_many_arguments)]
    fn lam_plan_uv_to_vordiv_spectral_into(
        plan: &LamSpectralPlan,
        u_spec: &[Self],
        v_spec: &[Self],
        nfields: usize,
        out_vor: &mut [Self],
        out_div: &mut [Self],
        out_mean_u: &mut [f64],
        out_mean_v: &mut [f64],
    ) -> Result<()>;
    #[allow(clippy::too_many_arguments)]
    fn lam_plan_vordiv_to_uv_spectral_into(
        plan: &LamSpectralPlan,
        vor_spec: &[Self],
        div_spec: &[Self],
        nfields: usize,
        mean_u: Option<&[f64]>,
        mean_v: Option<&[f64]>,
        out_u: &mut [Self],
        out_v: &mut [Self],
    ) -> Result<()>;
    #[allow(clippy::too_many_arguments)]
    fn lam_plan_filter_spectral_into(
        plan: &LamSpectralPlan,
        coeffs: &[Self],
        nfields: usize,
        kind: &LamFilterKind,
        out_spec: &mut [Self],
    ) -> Result<()>;
    #[allow(clippy::too_many_arguments)]
    fn lam_plan_filter_grid_into(
        plan: &LamSpectralPlan,
        values: &[Self],
        nfields: usize,
        kind: &LamFilterKind,
        out_grid: &mut [Self],
    ) -> Result<()>;
    #[allow(clippy::too_many_arguments)]
    fn lam_spectral_norms(
        coeffs: &[Self],
        nfields: usize,
        geom: &LamSpectralGeometry,
    ) -> Result<LamSpectralNorms>;
    #[allow(clippy::too_many_arguments)]
    fn lam_ezone_plan_extend_into(
        plan: &LamEzonePlan,
        input: &[Self],
        nfields: usize,
        out: &mut [Self],
    ) -> Result<()>;
    #[allow(clippy::too_many_arguments)]
    fn lam_crop_ci_domain_into(
        values: &[Self],
        nfields: usize,
        ny_ext: usize,
        nx_ext: usize,
        ny_ci: usize,
        nx_ci: usize,
        offset_y: usize,
        offset_x: usize,
        out: &mut [Self],
    ) -> Result<()>;
    #[allow(clippy::too_many_arguments)]
    fn solve_spherical_poisson(
        rhs: &[Self],
        nfld: usize,
        spec: GaussianGridSpec,
        trunc: usize,
        include_chi: bool,
        constants: &MassCorrectionConstants,
    ) -> Result<SphericalPoissonResult<Self>>;
    #[allow(clippy::too_many_arguments)]
    fn spectral_flux_divergence(
        flux_u: &[Self],
        flux_v: &[Self],
        nfld: usize,
        spec: GaussianGridSpec,
        trunc: usize,
        constants: &MassCorrectionConstants,
    ) -> Result<Vec<Self>>;
    #[allow(clippy::too_many_arguments)]
    fn gpmasscor_surface_pressure(
        lnsp: &[Self],
        nfld: usize,
        spec: GaussianGridSpec,
        trunc: usize,
        orog: Option<&[Self]>,
        mass_target: &[f64],
        mass_current: Option<&[f64]>,
        mode: GpmasscorMode,
        constants: &MassCorrectionConstants,
    ) -> Result<GpmasscorResult<Self>>;
    #[allow(clippy::too_many_arguments)]
    fn schmidt_rotate_winds_into(
        u: &[Self],
        v: &[Self],
        nfld: usize,
        cos_alpha: &[f64],
        sin_alpha: &[f64],
        map_factor: Option<&[f64]>,
        inverse: bool,
        scale_by_map_factor: bool,
        out_u: &mut [Self],
        out_v: &mut [Self],
    ) -> Result<()>;
    #[allow(clippy::too_many_arguments)]
    fn schmidt_rotate_winds_grid_into(
        u: &[Self],
        v: &[Self],
        nfld: usize,
        grid: &GaussianGridSpec,
        params: &SchmidtParams,
        inverse: bool,
        scale_by_map_factor: bool,
        out_u: &mut [Self],
        out_v: &mut [Self],
    ) -> Result<()>;
    #[allow(clippy::too_many_arguments)]
    fn schmidt_spectral_fit_into(
        values: &[Self],
        nfld: usize,
        grid: &GaussianGridSpec,
        trunc: usize,
        params: &SchmidtParams,
        map_factor_power: i8,
        out: &mut [Self],
    ) -> Result<()>;
    #[allow(clippy::too_many_arguments)]
    fn schmidt_spectral_synthesis_into(
        coeffs: &[Self],
        nfld: usize,
        grid: &GaussianGridSpec,
        trunc: usize,
        params: &SchmidtParams,
        map_factor_power: i8,
        out: &mut [Self],
    ) -> Result<()>;
    #[allow(clippy::too_many_arguments)]
    fn schmidt_spectral_regrid_into(
        values: &[Self],
        nfld: usize,
        src_grid: &GaussianGridSpec,
        src_params: &SchmidtParams,
        tgt_grid: &GaussianGridSpec,
        tgt_params: &SchmidtParams,
        trunc: usize,
        out: &mut [Self],
    ) -> Result<()>;
    #[allow(clippy::too_many_arguments)]
    fn schmidt_spectral_regrid_vector_into(
        u: &[Self],
        v: &[Self],
        nfld: usize,
        src_grid: &GaussianGridSpec,
        src_params: &SchmidtParams,
        tgt_grid: &GaussianGridSpec,
        tgt_params: &SchmidtParams,
        trunc: usize,
        src_frame: WindFrame,
        tgt_frame: WindFrame,
        out_u: &mut [Self],
        out_v: &mut [Self],
    ) -> Result<()>;
}

macro_rules! impl_spectral_float {
    ($T:ty) => {
        impl SpectralFloat for $T {
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn spectral_plan_fit_into(
                plan: &SpectralPlan,
                values: &[$T],
                nfld: usize,
                out: &mut [$T],
            ) -> Result<()> {
                plan.fit_into::<$T>(values, nfld, out)
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn spectral_plan_synthesis_into(
                plan: &SpectralPlan,
                coefficients: &[$T],
                nfld: usize,
                out: &mut [$T],
            ) -> Result<()> {
                plan.synthesis_into::<$T>(coefficients, nfld, out)
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn spectral_plan_filter_diagonal_into(
                plan: &SpectralPlan,
                values: &[$T],
                nfld: usize,
                profiles: Option<(&[f64], usize)>,
                out: &mut [$T],
            ) -> Result<()> {
                plan.filter_diagonal_into::<$T>(values, nfld, profiles, out)
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn spectral_plan_filter_bandpass(
                plan: &SpectralPlan,
                values: &[$T],
                nfld: usize,
                min_m: usize,
                max_m: usize,
                min_n: usize,
                max_n: usize,
            ) -> Result<Vec<$T>> {
                plan.filter_bandpass::<$T>(values, nfld, min_m, max_m, min_n, max_n)
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn spectral_plan_filter_stretched_into(
                plan: &SpectralPlan,
                values: &[$T],
                nfld: usize,
                filter: &StretchedFilterMatrix,
                out: &mut [$T],
            ) -> Result<()> {
                plan.filter_stretched_into::<$T>(values, nfld, filter, out)
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn spectral_plan_filter_stretched_packed_into(
                plan: &SpectralPlan,
                values: &[$T],
                nfld: usize,
                nsmax: usize,
                packed_blocks: &[f64],
                out: &mut [$T],
            ) -> Result<()> {
                plan.filter_stretched_packed_into::<$T>(values, nfld, nsmax, packed_blocks, out)
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn spectral_plan_vordiv_synthesis_into(
                plan: &SpectralPlan,
                vorticity: &[$T],
                divergence: &[$T],
                nvordiv: usize,
                out_uv: &mut [$T],
            ) -> Result<()> {
                plan.vordiv_synthesis_into::<$T>(vorticity, divergence, nvordiv, out_uv)
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn spectral_plan_vector_scalar_diagnostics_into(
                plan: &SpectralPlan,
                u: &[$T],
                v: &[$T],
                scalars: &[$T],
                nvordiv: usize,
                nscalar: usize,
                out_vort: &mut [$T],
                out_div: &mut [$T],
                out_ns: &mut [$T],
                out_ew: &mut [$T],
            ) -> Result<()> {
                plan.vector_scalar_diagnostics_into::<$T>(
                    u, v, scalars, nvordiv, nscalar, out_vort, out_div, out_ns, out_ew,
                )
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn apply_cesaro_spectral(
                coeffs: &[$T],
                nfld: usize,
                trunc: usize,
                k: f64,
                tmin: usize,
            ) -> Result<Vec<$T>> {
                fullpos_spectral::apply_cesaro_spectral::<$T>(coeffs, nfld, trunc, k, tmin)
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn apply_bandpass_spectral(
                coeffs: &[$T],
                nfld: usize,
                trunc: usize,
                min_m: usize,
                max_m: usize,
                min_n: usize,
                max_n: usize,
            ) -> Result<Vec<$T>> {
                fullpos_spectral::apply_bandpass_spectral::<$T>(
                    coeffs, nfld, trunc, min_m, max_m, min_n, max_n,
                )
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn stretched_filter_apply_spectral_into(
                plan: &StretchedFilterMatrix,
                coeffs: &[$T],
                nfld: usize,
                out: &mut [$T],
            ) -> Result<()> {
                plan.apply_spectral_into::<$T>(coeffs, nfld, out)
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn stretched_filter_apply_spectral_packed_into(
                nsmax: usize,
                packed_blocks: &[f64],
                coeffs: &[$T],
                nfld: usize,
                out: &mut [$T],
            ) -> Result<()> {
                StretchedFilterMatrix::apply_spectral_packed_into::<$T>(
                    nsmax,
                    packed_blocks,
                    coeffs,
                    nfld,
                    out,
                )
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn healpix_plan_synthesis_into(
                plan: &HealpixSpectralPlan,
                coefficients: &[$T],
                nfld: usize,
                out: &mut [$T],
            ) -> Result<()> {
                plan.synthesis_into::<$T>(coefficients, nfld, out)
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn healpix_plan_vordiv_synthesis_into(
                plan: &HealpixSpectralPlan,
                vorticity: &[$T],
                divergence: &[$T],
                nvordiv: usize,
                out_uv: &mut [$T],
            ) -> Result<()> {
                plan.vordiv_synthesis_into::<$T>(vorticity, divergence, nvordiv, out_uv)
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn healpix_plan_fit_into(
                plan: &HealpixSpectralPlan,
                values: &[$T],
                nfld: usize,
                niter: usize,
                out_spec: &mut [$T],
            ) -> Result<()> {
                plan.fit_into::<$T>(values, nfld, niter, out_spec)
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn fpuv2kp_spectral(
                vorticity: &[$T],
                divergence: &[$T],
                nfld: usize,
                trunc: usize,
            ) -> Result<(Vec<$T>, Vec<$T>)> {
                fullpos_spectral::fpuv2kp_spectral::<$T>(vorticity, divergence, nfld, trunc)
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn spectral_norms(
                coefficients: &[$T],
                nfld: usize,
                trunc: usize,
                metric: Option<&[f64]>,
                zero_below_eps: bool,
            ) -> Result<SpectralNorms> {
                fullpos_spectral::spectral_norms::<$T>(
                    coefficients,
                    nfld,
                    trunc,
                    metric,
                    zero_below_eps,
                )
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn kinetic_energy_spectrum_spectral(
                vor_spec: &[$T],
                div_spec: &[$T],
                nfld: usize,
                trunc: usize,
            ) -> Result<(Vec<f64>, Vec<f64>, Vec<f64>)> {
                fullpos_spectral::kinetic_energy_spectrum_spectral::<$T>(
                    vor_spec, div_spec, nfld, trunc,
                )
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn spectral_plan_uv_to_vordiv_spectral_into(
                plan: &SpectralPlan,
                u: &[$T],
                v: &[$T],
                nfld: usize,
                gm: MapFactor<'_>,
                out_vor: &mut [$T],
                out_div: &mut [$T],
            ) -> Result<()> {
                plan.uv_to_vordiv_spectral_into::<$T>(u, v, nfld, gm, out_vor, out_div)
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn spectral_plan_helmholtz_decompose_into(
                plan: &SpectralPlan,
                u: &[$T],
                v: &[$T],
                nfld: usize,
                gm: MapFactor<'_>,
                out: HelmholtzOutputs<'_, $T>,
            ) -> Result<()> {
                plan.helmholtz_decompose_into::<$T>(u, v, nfld, gm, out)
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn spectral_plan_kinetic_energy_spectrum_grid(
                plan: &SpectralPlan,
                u: &[$T],
                v: &[$T],
                nfld: usize,
                gm: MapFactor<'_>,
            ) -> Result<(Vec<f64>, Vec<f64>, Vec<f64>)> {
                plan.kinetic_energy_spectrum_grid::<$T>(u, v, nfld, gm)
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn lam_plan_fit_into(
                plan: &LamSpectralPlan,
                values: &[$T],
                nfields: usize,
                out_spec: &mut [$T],
            ) -> Result<()> {
                plan.fit_into::<$T>(values, nfields, out_spec)
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn lam_plan_synthesis_into(
                plan: &LamSpectralPlan,
                coeffs: &[$T],
                nfields: usize,
                out_grid: &mut [$T],
            ) -> Result<()> {
                plan.synthesis_into::<$T>(coeffs, nfields, out_grid)
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn lam_plan_derivatives_spectral_into(
                plan: &LamSpectralPlan,
                coeffs: &[$T],
                nfields: usize,
                out_dx: &mut [$T],
                out_dy: &mut [$T],
            ) -> Result<()> {
                plan.derivatives_spectral_into::<$T>(coeffs, nfields, out_dx, out_dy)
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn lam_plan_derivatives_grid_into(
                plan: &LamSpectralPlan,
                values: &[$T],
                nfields: usize,
                out_dx: &mut [$T],
                out_dy: &mut [$T],
            ) -> Result<()> {
                plan.derivatives_grid_into::<$T>(values, nfields, out_dx, out_dy)
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn lam_plan_uv_to_vordiv_spectral_into(
                plan: &LamSpectralPlan,
                u_spec: &[$T],
                v_spec: &[$T],
                nfields: usize,
                out_vor: &mut [$T],
                out_div: &mut [$T],
                out_mean_u: &mut [f64],
                out_mean_v: &mut [f64],
            ) -> Result<()> {
                plan.uv_to_vordiv_spectral_into::<$T>(
                    u_spec, v_spec, nfields, out_vor, out_div, out_mean_u, out_mean_v,
                )
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn lam_plan_vordiv_to_uv_spectral_into(
                plan: &LamSpectralPlan,
                vor_spec: &[$T],
                div_spec: &[$T],
                nfields: usize,
                mean_u: Option<&[f64]>,
                mean_v: Option<&[f64]>,
                out_u: &mut [$T],
                out_v: &mut [$T],
            ) -> Result<()> {
                plan.vordiv_to_uv_spectral_into::<$T>(
                    vor_spec, div_spec, nfields, mean_u, mean_v, out_u, out_v,
                )
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn lam_plan_filter_spectral_into(
                plan: &LamSpectralPlan,
                coeffs: &[$T],
                nfields: usize,
                kind: &LamFilterKind,
                out_spec: &mut [$T],
            ) -> Result<()> {
                plan.filter_spectral_into::<$T>(coeffs, nfields, kind, out_spec)
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn lam_plan_filter_grid_into(
                plan: &LamSpectralPlan,
                values: &[$T],
                nfields: usize,
                kind: &LamFilterKind,
                out_grid: &mut [$T],
            ) -> Result<()> {
                plan.filter_grid_into::<$T>(values, nfields, kind, out_grid)
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn lam_spectral_norms(
                coeffs: &[$T],
                nfields: usize,
                geom: &LamSpectralGeometry,
            ) -> Result<LamSpectralNorms> {
                fullpos_spectral::lam_spectral_norms::<$T>(coeffs, nfields, geom)
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn lam_ezone_plan_extend_into(
                plan: &LamEzonePlan,
                input: &[$T],
                nfields: usize,
                out: &mut [$T],
            ) -> Result<()> {
                plan.extend_into::<$T>(input, nfields, out)
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn lam_crop_ci_domain_into(
                values: &[$T],
                nfields: usize,
                ny_ext: usize,
                nx_ext: usize,
                ny_ci: usize,
                nx_ci: usize,
                offset_y: usize,
                offset_x: usize,
                out: &mut [$T],
            ) -> Result<()> {
                fullpos_spectral::lam_crop_ci_domain_into::<$T>(
                    values, nfields, ny_ext, nx_ext, ny_ci, nx_ci, offset_y, offset_x, out,
                )
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn solve_spherical_poisson(
                rhs: &[$T],
                nfld: usize,
                spec: GaussianGridSpec,
                trunc: usize,
                include_chi: bool,
                constants: &MassCorrectionConstants,
            ) -> Result<SphericalPoissonResult<$T>> {
                fullpos_spectral::solve_spherical_poisson::<$T>(
                    rhs,
                    nfld,
                    spec,
                    trunc,
                    include_chi,
                    constants,
                )
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn spectral_flux_divergence(
                flux_u: &[$T],
                flux_v: &[$T],
                nfld: usize,
                spec: GaussianGridSpec,
                trunc: usize,
                constants: &MassCorrectionConstants,
            ) -> Result<Vec<$T>> {
                fullpos_spectral::spectral_flux_divergence::<$T>(
                    flux_u, flux_v, nfld, spec, trunc, constants,
                )
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn gpmasscor_surface_pressure(
                lnsp: &[$T],
                nfld: usize,
                spec: GaussianGridSpec,
                trunc: usize,
                orog: Option<&[$T]>,
                mass_target: &[f64],
                mass_current: Option<&[f64]>,
                mode: GpmasscorMode,
                constants: &MassCorrectionConstants,
            ) -> Result<GpmasscorResult<$T>> {
                fullpos_spectral::gpmasscor_surface_pressure::<$T>(
                    lnsp,
                    nfld,
                    spec,
                    trunc,
                    orog,
                    mass_target,
                    mass_current,
                    mode,
                    constants,
                )
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn schmidt_rotate_winds_into(
                u: &[$T],
                v: &[$T],
                nfld: usize,
                cos_alpha: &[f64],
                sin_alpha: &[f64],
                map_factor: Option<&[f64]>,
                inverse: bool,
                scale_by_map_factor: bool,
                out_u: &mut [$T],
                out_v: &mut [$T],
            ) -> Result<()> {
                fullpos_spectral::schmidt_rotate_winds_into::<$T, $T>(
                    u,
                    v,
                    nfld,
                    cos_alpha,
                    sin_alpha,
                    map_factor,
                    inverse,
                    scale_by_map_factor,
                    out_u,
                    out_v,
                )
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn schmidt_rotate_winds_grid_into(
                u: &[$T],
                v: &[$T],
                nfld: usize,
                grid: &GaussianGridSpec,
                params: &SchmidtParams,
                inverse: bool,
                scale_by_map_factor: bool,
                out_u: &mut [$T],
                out_v: &mut [$T],
            ) -> Result<()> {
                fullpos_spectral::schmidt_rotate_winds_grid_into::<$T>(
                    u,
                    v,
                    nfld,
                    grid,
                    params,
                    inverse,
                    scale_by_map_factor,
                    out_u,
                    out_v,
                )
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn schmidt_spectral_fit_into(
                values: &[$T],
                nfld: usize,
                grid: &GaussianGridSpec,
                trunc: usize,
                params: &SchmidtParams,
                map_factor_power: i8,
                out: &mut [$T],
            ) -> Result<()> {
                fullpos_spectral::schmidt_spectral_fit_into::<$T>(
                    values,
                    nfld,
                    grid,
                    trunc,
                    params,
                    map_factor_power,
                    out,
                )
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn schmidt_spectral_synthesis_into(
                coeffs: &[$T],
                nfld: usize,
                grid: &GaussianGridSpec,
                trunc: usize,
                params: &SchmidtParams,
                map_factor_power: i8,
                out: &mut [$T],
            ) -> Result<()> {
                fullpos_spectral::schmidt_spectral_synthesis_into::<$T>(
                    coeffs,
                    nfld,
                    grid,
                    trunc,
                    params,
                    map_factor_power,
                    out,
                )
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn schmidt_spectral_regrid_into(
                values: &[$T],
                nfld: usize,
                src_grid: &GaussianGridSpec,
                src_params: &SchmidtParams,
                tgt_grid: &GaussianGridSpec,
                tgt_params: &SchmidtParams,
                trunc: usize,
                out: &mut [$T],
            ) -> Result<()> {
                fullpos_spectral::schmidt_spectral_regrid_into::<$T>(
                    values, nfld, src_grid, src_params, tgt_grid, tgt_params, trunc, out,
                )
            }
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn schmidt_spectral_regrid_vector_into(
                u: &[$T],
                v: &[$T],
                nfld: usize,
                src_grid: &GaussianGridSpec,
                src_params: &SchmidtParams,
                tgt_grid: &GaussianGridSpec,
                tgt_params: &SchmidtParams,
                trunc: usize,
                src_frame: WindFrame,
                tgt_frame: WindFrame,
                out_u: &mut [$T],
                out_v: &mut [$T],
            ) -> Result<()> {
                fullpos_spectral::schmidt_spectral_regrid_vector_into::<$T>(
                    u, v, nfld, src_grid, src_params, tgt_grid, tgt_params, trunc, src_frame,
                    tgt_frame, out_u, out_v,
                )
            }
        }
    };
}

impl_spectral_float!(f32);
impl_spectral_float!(f64);

/// Concrete `opt-level = 3` dispatch for `spectral_plan_fit_into`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn spectral_plan_fit_into<T: SpectralFloat>(
    plan: &SpectralPlan,
    values: &[T],
    nfld: usize,
    out: &mut [T],
) -> Result<()> {
    T::spectral_plan_fit_into(plan, values, nfld, out)
}

/// Concrete `opt-level = 3` dispatch for `spectral_plan_synthesis_into`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn spectral_plan_synthesis_into<T: SpectralFloat>(
    plan: &SpectralPlan,
    coefficients: &[T],
    nfld: usize,
    out: &mut [T],
) -> Result<()> {
    T::spectral_plan_synthesis_into(plan, coefficients, nfld, out)
}

/// Concrete `opt-level = 3` dispatch for `spectral_plan_filter_diagonal_into`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn spectral_plan_filter_diagonal_into<T: SpectralFloat>(
    plan: &SpectralPlan,
    values: &[T],
    nfld: usize,
    profiles: Option<(&[f64], usize)>,
    out: &mut [T],
) -> Result<()> {
    T::spectral_plan_filter_diagonal_into(plan, values, nfld, profiles, out)
}

/// Concrete `opt-level = 3` dispatch for `spectral_plan_filter_bandpass`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn spectral_plan_filter_bandpass<T: SpectralFloat>(
    plan: &SpectralPlan,
    values: &[T],
    nfld: usize,
    min_m: usize,
    max_m: usize,
    min_n: usize,
    max_n: usize,
) -> Result<Vec<T>> {
    T::spectral_plan_filter_bandpass(plan, values, nfld, min_m, max_m, min_n, max_n)
}

/// Concrete `opt-level = 3` dispatch for `spectral_plan_filter_stretched_into`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn spectral_plan_filter_stretched_into<T: SpectralFloat>(
    plan: &SpectralPlan,
    values: &[T],
    nfld: usize,
    filter: &StretchedFilterMatrix,
    out: &mut [T],
) -> Result<()> {
    T::spectral_plan_filter_stretched_into(plan, values, nfld, filter, out)
}

/// Concrete `opt-level = 3` dispatch for `spectral_plan_filter_stretched_packed_into`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn spectral_plan_filter_stretched_packed_into<T: SpectralFloat>(
    plan: &SpectralPlan,
    values: &[T],
    nfld: usize,
    nsmax: usize,
    packed_blocks: &[f64],
    out: &mut [T],
) -> Result<()> {
    T::spectral_plan_filter_stretched_packed_into(plan, values, nfld, nsmax, packed_blocks, out)
}

/// Concrete `opt-level = 3` dispatch for `spectral_plan_vordiv_synthesis_into`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn spectral_plan_vordiv_synthesis_into<T: SpectralFloat>(
    plan: &SpectralPlan,
    vorticity: &[T],
    divergence: &[T],
    nvordiv: usize,
    out_uv: &mut [T],
) -> Result<()> {
    T::spectral_plan_vordiv_synthesis_into(plan, vorticity, divergence, nvordiv, out_uv)
}

/// Concrete `opt-level = 3` dispatch for `spectral_plan_vector_scalar_diagnostics_into`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn spectral_plan_vector_scalar_diagnostics_into<T: SpectralFloat>(
    plan: &SpectralPlan,
    u: &[T],
    v: &[T],
    scalars: &[T],
    nvordiv: usize,
    nscalar: usize,
    out_vort: &mut [T],
    out_div: &mut [T],
    out_ns: &mut [T],
    out_ew: &mut [T],
) -> Result<()> {
    T::spectral_plan_vector_scalar_diagnostics_into(
        plan, u, v, scalars, nvordiv, nscalar, out_vort, out_div, out_ns, out_ew,
    )
}

/// Concrete `opt-level = 3` dispatch for `apply_cesaro_spectral`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn apply_cesaro_spectral<T: SpectralFloat>(
    coeffs: &[T],
    nfld: usize,
    trunc: usize,
    k: f64,
    tmin: usize,
) -> Result<Vec<T>> {
    T::apply_cesaro_spectral(coeffs, nfld, trunc, k, tmin)
}

/// Concrete `opt-level = 3` dispatch for `apply_bandpass_spectral`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn apply_bandpass_spectral<T: SpectralFloat>(
    coeffs: &[T],
    nfld: usize,
    trunc: usize,
    min_m: usize,
    max_m: usize,
    min_n: usize,
    max_n: usize,
) -> Result<Vec<T>> {
    T::apply_bandpass_spectral(coeffs, nfld, trunc, min_m, max_m, min_n, max_n)
}

/// Concrete `opt-level = 3` dispatch for `stretched_filter_apply_spectral_into`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn stretched_filter_apply_spectral_into<T: SpectralFloat>(
    plan: &StretchedFilterMatrix,
    coeffs: &[T],
    nfld: usize,
    out: &mut [T],
) -> Result<()> {
    T::stretched_filter_apply_spectral_into(plan, coeffs, nfld, out)
}

/// Concrete `opt-level = 3` dispatch for `stretched_filter_apply_spectral_packed_into`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn stretched_filter_apply_spectral_packed_into<T: SpectralFloat>(
    nsmax: usize,
    packed_blocks: &[f64],
    coeffs: &[T],
    nfld: usize,
    out: &mut [T],
) -> Result<()> {
    T::stretched_filter_apply_spectral_packed_into(nsmax, packed_blocks, coeffs, nfld, out)
}

/// Concrete `opt-level = 3` dispatch for `healpix_plan_synthesis_into`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn healpix_plan_synthesis_into<T: SpectralFloat>(
    plan: &HealpixSpectralPlan,
    coefficients: &[T],
    nfld: usize,
    out: &mut [T],
) -> Result<()> {
    T::healpix_plan_synthesis_into(plan, coefficients, nfld, out)
}

/// Concrete `opt-level = 3` dispatch for `healpix_plan_vordiv_synthesis_into`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn healpix_plan_vordiv_synthesis_into<T: SpectralFloat>(
    plan: &HealpixSpectralPlan,
    vorticity: &[T],
    divergence: &[T],
    nvordiv: usize,
    out_uv: &mut [T],
) -> Result<()> {
    T::healpix_plan_vordiv_synthesis_into(plan, vorticity, divergence, nvordiv, out_uv)
}

/// Concrete `opt-level = 3` dispatch for `healpix_plan_fit_into`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn healpix_plan_fit_into<T: SpectralFloat>(
    plan: &HealpixSpectralPlan,
    values: &[T],
    nfld: usize,
    niter: usize,
    out_spec: &mut [T],
) -> Result<()> {
    T::healpix_plan_fit_into(plan, values, nfld, niter, out_spec)
}

/// Concrete `opt-level = 3` dispatch for `fpuv2kp_spectral`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn fpuv2kp_spectral<T: SpectralFloat>(
    vorticity: &[T],
    divergence: &[T],
    nfld: usize,
    trunc: usize,
) -> Result<(Vec<T>, Vec<T>)> {
    T::fpuv2kp_spectral(vorticity, divergence, nfld, trunc)
}

/// Concrete `opt-level = 3` dispatch for `spectral_norms`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn spectral_norms<T: SpectralFloat>(
    coefficients: &[T],
    nfld: usize,
    trunc: usize,
    metric: Option<&[f64]>,
    zero_below_eps: bool,
) -> Result<SpectralNorms> {
    T::spectral_norms(coefficients, nfld, trunc, metric, zero_below_eps)
}

/// Concrete `opt-level = 3` dispatch for `kinetic_energy_spectrum_spectral`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn kinetic_energy_spectrum_spectral<T: SpectralFloat>(
    vor_spec: &[T],
    div_spec: &[T],
    nfld: usize,
    trunc: usize,
) -> Result<(Vec<f64>, Vec<f64>, Vec<f64>)> {
    T::kinetic_energy_spectrum_spectral(vor_spec, div_spec, nfld, trunc)
}

/// Concrete `opt-level = 3` dispatch for `spectral_plan_uv_to_vordiv_spectral_into`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn spectral_plan_uv_to_vordiv_spectral_into<T: SpectralFloat>(
    plan: &SpectralPlan,
    u: &[T],
    v: &[T],
    nfld: usize,
    gm: MapFactor<'_>,
    out_vor: &mut [T],
    out_div: &mut [T],
) -> Result<()> {
    T::spectral_plan_uv_to_vordiv_spectral_into(plan, u, v, nfld, gm, out_vor, out_div)
}

/// Concrete `opt-level = 3` dispatch for `spectral_plan_helmholtz_decompose_into`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn spectral_plan_helmholtz_decompose_into<T: SpectralFloat>(
    plan: &SpectralPlan,
    u: &[T],
    v: &[T],
    nfld: usize,
    gm: MapFactor<'_>,
    out: HelmholtzOutputs<'_, T>,
) -> Result<()> {
    T::spectral_plan_helmholtz_decompose_into(plan, u, v, nfld, gm, out)
}

/// Concrete `opt-level = 3` dispatch for `spectral_plan_kinetic_energy_spectrum_grid`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn spectral_plan_kinetic_energy_spectrum_grid<T: SpectralFloat>(
    plan: &SpectralPlan,
    u: &[T],
    v: &[T],
    nfld: usize,
    gm: MapFactor<'_>,
) -> Result<(Vec<f64>, Vec<f64>, Vec<f64>)> {
    T::spectral_plan_kinetic_energy_spectrum_grid(plan, u, v, nfld, gm)
}

/// Concrete `opt-level = 3` dispatch for `lam_plan_fit_into`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn lam_plan_fit_into<T: SpectralFloat>(
    plan: &LamSpectralPlan,
    values: &[T],
    nfields: usize,
    out_spec: &mut [T],
) -> Result<()> {
    T::lam_plan_fit_into(plan, values, nfields, out_spec)
}

/// Concrete `opt-level = 3` dispatch for `lam_plan_synthesis_into`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn lam_plan_synthesis_into<T: SpectralFloat>(
    plan: &LamSpectralPlan,
    coeffs: &[T],
    nfields: usize,
    out_grid: &mut [T],
) -> Result<()> {
    T::lam_plan_synthesis_into(plan, coeffs, nfields, out_grid)
}

/// Concrete `opt-level = 3` dispatch for `lam_plan_derivatives_spectral_into`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn lam_plan_derivatives_spectral_into<T: SpectralFloat>(
    plan: &LamSpectralPlan,
    coeffs: &[T],
    nfields: usize,
    out_dx: &mut [T],
    out_dy: &mut [T],
) -> Result<()> {
    T::lam_plan_derivatives_spectral_into(plan, coeffs, nfields, out_dx, out_dy)
}

/// Concrete `opt-level = 3` dispatch for `lam_plan_derivatives_grid_into`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn lam_plan_derivatives_grid_into<T: SpectralFloat>(
    plan: &LamSpectralPlan,
    values: &[T],
    nfields: usize,
    out_dx: &mut [T],
    out_dy: &mut [T],
) -> Result<()> {
    T::lam_plan_derivatives_grid_into(plan, values, nfields, out_dx, out_dy)
}

/// Concrete `opt-level = 3` dispatch for `lam_plan_uv_to_vordiv_spectral_into`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn lam_plan_uv_to_vordiv_spectral_into<T: SpectralFloat>(
    plan: &LamSpectralPlan,
    u_spec: &[T],
    v_spec: &[T],
    nfields: usize,
    out_vor: &mut [T],
    out_div: &mut [T],
    out_mean_u: &mut [f64],
    out_mean_v: &mut [f64],
) -> Result<()> {
    T::lam_plan_uv_to_vordiv_spectral_into(
        plan, u_spec, v_spec, nfields, out_vor, out_div, out_mean_u, out_mean_v,
    )
}

/// Concrete `opt-level = 3` dispatch for `lam_plan_vordiv_to_uv_spectral_into`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn lam_plan_vordiv_to_uv_spectral_into<T: SpectralFloat>(
    plan: &LamSpectralPlan,
    vor_spec: &[T],
    div_spec: &[T],
    nfields: usize,
    mean_u: Option<&[f64]>,
    mean_v: Option<&[f64]>,
    out_u: &mut [T],
    out_v: &mut [T],
) -> Result<()> {
    T::lam_plan_vordiv_to_uv_spectral_into(
        plan, vor_spec, div_spec, nfields, mean_u, mean_v, out_u, out_v,
    )
}

/// Concrete `opt-level = 3` dispatch for `lam_plan_filter_spectral_into`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn lam_plan_filter_spectral_into<T: SpectralFloat>(
    plan: &LamSpectralPlan,
    coeffs: &[T],
    nfields: usize,
    kind: &LamFilterKind,
    out_spec: &mut [T],
) -> Result<()> {
    T::lam_plan_filter_spectral_into(plan, coeffs, nfields, kind, out_spec)
}

/// Concrete `opt-level = 3` dispatch for `lam_plan_filter_grid_into`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn lam_plan_filter_grid_into<T: SpectralFloat>(
    plan: &LamSpectralPlan,
    values: &[T],
    nfields: usize,
    kind: &LamFilterKind,
    out_grid: &mut [T],
) -> Result<()> {
    T::lam_plan_filter_grid_into(plan, values, nfields, kind, out_grid)
}

/// Concrete `opt-level = 3` dispatch for `lam_spectral_norms`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn lam_spectral_norms<T: SpectralFloat>(
    coeffs: &[T],
    nfields: usize,
    geom: &LamSpectralGeometry,
) -> Result<LamSpectralNorms> {
    T::lam_spectral_norms(coeffs, nfields, geom)
}

/// Concrete `opt-level = 3` dispatch for `lam_ezone_plan_extend_into`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn lam_ezone_plan_extend_into<T: SpectralFloat>(
    plan: &LamEzonePlan,
    input: &[T],
    nfields: usize,
    out: &mut [T],
) -> Result<()> {
    T::lam_ezone_plan_extend_into(plan, input, nfields, out)
}

/// Concrete `opt-level = 3` dispatch for `lam_crop_ci_domain_into`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn lam_crop_ci_domain_into<T: SpectralFloat>(
    values: &[T],
    nfields: usize,
    ny_ext: usize,
    nx_ext: usize,
    ny_ci: usize,
    nx_ci: usize,
    offset_y: usize,
    offset_x: usize,
    out: &mut [T],
) -> Result<()> {
    T::lam_crop_ci_domain_into(
        values, nfields, ny_ext, nx_ext, ny_ci, nx_ci, offset_y, offset_x, out,
    )
}

/// Concrete `opt-level = 3` dispatch for `solve_spherical_poisson`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn solve_spherical_poisson<T: SpectralFloat>(
    rhs: &[T],
    nfld: usize,
    spec: GaussianGridSpec,
    trunc: usize,
    include_chi: bool,
    constants: &MassCorrectionConstants,
) -> Result<SphericalPoissonResult<T>> {
    T::solve_spherical_poisson(rhs, nfld, spec, trunc, include_chi, constants)
}

/// Concrete `opt-level = 3` dispatch for `spectral_flux_divergence`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn spectral_flux_divergence<T: SpectralFloat>(
    flux_u: &[T],
    flux_v: &[T],
    nfld: usize,
    spec: GaussianGridSpec,
    trunc: usize,
    constants: &MassCorrectionConstants,
) -> Result<Vec<T>> {
    T::spectral_flux_divergence(flux_u, flux_v, nfld, spec, trunc, constants)
}

/// Concrete `opt-level = 3` dispatch for `gpmasscor_surface_pressure`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn gpmasscor_surface_pressure<T: SpectralFloat>(
    lnsp: &[T],
    nfld: usize,
    spec: GaussianGridSpec,
    trunc: usize,
    orog: Option<&[T]>,
    mass_target: &[f64],
    mass_current: Option<&[f64]>,
    mode: GpmasscorMode,
    constants: &MassCorrectionConstants,
) -> Result<GpmasscorResult<T>> {
    T::gpmasscor_surface_pressure(
        lnsp,
        nfld,
        spec,
        trunc,
        orog,
        mass_target,
        mass_current,
        mode,
        constants,
    )
}

/// Concrete `opt-level = 3` dispatch for `schmidt_rotate_winds_into`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn schmidt_rotate_winds_into<T: SpectralFloat>(
    u: &[T],
    v: &[T],
    nfld: usize,
    cos_alpha: &[f64],
    sin_alpha: &[f64],
    map_factor: Option<&[f64]>,
    inverse: bool,
    scale_by_map_factor: bool,
    out_u: &mut [T],
    out_v: &mut [T],
) -> Result<()> {
    T::schmidt_rotate_winds_into(
        u,
        v,
        nfld,
        cos_alpha,
        sin_alpha,
        map_factor,
        inverse,
        scale_by_map_factor,
        out_u,
        out_v,
    )
}

/// Concrete `opt-level = 3` dispatch for `schmidt_rotate_winds_grid_into`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn schmidt_rotate_winds_grid_into<T: SpectralFloat>(
    u: &[T],
    v: &[T],
    nfld: usize,
    grid: &GaussianGridSpec,
    params: &SchmidtParams,
    inverse: bool,
    scale_by_map_factor: bool,
    out_u: &mut [T],
    out_v: &mut [T],
) -> Result<()> {
    T::schmidt_rotate_winds_grid_into(
        u,
        v,
        nfld,
        grid,
        params,
        inverse,
        scale_by_map_factor,
        out_u,
        out_v,
    )
}

/// Concrete `opt-level = 3` dispatch for `schmidt_spectral_fit_into`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn schmidt_spectral_fit_into<T: SpectralFloat>(
    values: &[T],
    nfld: usize,
    grid: &GaussianGridSpec,
    trunc: usize,
    params: &SchmidtParams,
    map_factor_power: i8,
    out: &mut [T],
) -> Result<()> {
    T::schmidt_spectral_fit_into(values, nfld, grid, trunc, params, map_factor_power, out)
}

/// Concrete `opt-level = 3` dispatch for `schmidt_spectral_synthesis_into`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn schmidt_spectral_synthesis_into<T: SpectralFloat>(
    coeffs: &[T],
    nfld: usize,
    grid: &GaussianGridSpec,
    trunc: usize,
    params: &SchmidtParams,
    map_factor_power: i8,
    out: &mut [T],
) -> Result<()> {
    T::schmidt_spectral_synthesis_into(coeffs, nfld, grid, trunc, params, map_factor_power, out)
}

/// Concrete `opt-level = 3` dispatch for `schmidt_spectral_regrid_into`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn schmidt_spectral_regrid_into<T: SpectralFloat>(
    values: &[T],
    nfld: usize,
    src_grid: &GaussianGridSpec,
    src_params: &SchmidtParams,
    tgt_grid: &GaussianGridSpec,
    tgt_params: &SchmidtParams,
    trunc: usize,
    out: &mut [T],
) -> Result<()> {
    T::schmidt_spectral_regrid_into(
        values, nfld, src_grid, src_params, tgt_grid, tgt_params, trunc, out,
    )
}

/// Concrete `opt-level = 3` dispatch for `schmidt_spectral_regrid_vector_into`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn schmidt_spectral_regrid_vector_into<T: SpectralFloat>(
    u: &[T],
    v: &[T],
    nfld: usize,
    src_grid: &GaussianGridSpec,
    src_params: &SchmidtParams,
    tgt_grid: &GaussianGridSpec,
    tgt_params: &SchmidtParams,
    trunc: usize,
    src_frame: WindFrame,
    tgt_frame: WindFrame,
    out_u: &mut [T],
    out_v: &mut [T],
) -> Result<()> {
    T::schmidt_spectral_regrid_vector_into(
        u, v, nfld, src_grid, src_params, tgt_grid, tgt_params, trunc, src_frame, tgt_frame, out_u,
        out_v,
    )
}
