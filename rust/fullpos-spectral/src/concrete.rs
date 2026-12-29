//! Non-generic `f32` and `f64` entry points for `fullpos-spectral` kernels.
//!
//! Each entry point is compiled inside `fullpos-spectral`'s `opt-level = 3` codegen units
//! with `#[inline(never)]` so size-optimized downstream consumers (including `fullpos-py`
//! compiled at `opt-level = "z"`) invoke pre-compiled SIMD loops without monomorphizing
//! generic kernels under `minsize`.

use fullpos_core::{GaussianGridSpec, Result};

use crate::engine::SpectralPlan;
use crate::filter::{apply_bandpass_spectral, apply_cesaro_spectral, StretchedFilterMatrix};
use crate::healpix::HealpixSpectralPlan;
use crate::helmholtz::{
    fpuv2kp_spectral, kinetic_energy_spectrum_spectral, spectral_norms, HelmholtzOutputs,
    MapFactor, SpectralNorms,
};
use crate::lam::{
    lam_spectral_norms, LamFilterKind, LamSpectralGeometry, LamSpectralNorms, LamSpectralPlan,
};
use crate::lam_ezone::{lam_crop_ci_domain_into, LamEzonePlan};
use crate::mass_correction::{
    gpmasscor_surface_pressure, solve_spherical_poisson, spectral_flux_divergence, GpmasscorMode,
    GpmasscorResult, MassCorrectionConstants, SphericalPoissonResult,
};
use crate::schmidt::{
    schmidt_rotate_winds_grid_into, schmidt_rotate_winds_into, schmidt_spectral_fit_into,
    schmidt_spectral_regrid_into, schmidt_spectral_regrid_vector_into,
    schmidt_spectral_synthesis_into, SchmidtParams, WindFrame,
};

macro_rules! impl_spectral_plan_concrete {
    ($T:ty, $suffix_doc:literal, $fit:ident, $synth:ident, $regrid:ident, $fdiag:ident, $fband:ident, $fstr:ident, $fstrp:ident, $vd:ident, $vsd:ident, $uv2vd:ident, $helm:ident, $ke:ident, $pois:ident, $fdiv:ident, $gpm:ident) => {
        impl SpectralPlan {
            #[doc = concat!("Non-generic `", $suffix_doc, "` entry point for [`SpectralPlan::fit_into`].")]
            #[inline(never)]
            pub fn $fit(&self, values: &[$T], nfld: usize, out: &mut [$T]) -> Result<()> {
                self.fit_into::<$T>(values, nfld, out)
            }

            #[doc = concat!("Non-generic `", $suffix_doc, "` entry point for [`SpectralPlan::synthesis_into`].")]
            #[inline(never)]
            pub fn $synth(&self, coefficients: &[$T], nfld: usize, out: &mut [$T]) -> Result<()> {
                self.synthesis_into::<$T>(coefficients, nfld, out)
            }

            #[doc = concat!("Non-generic `", $suffix_doc, "` entry point for [`SpectralPlan::regrid_into`].")]
            #[inline(never)]
            pub fn $regrid(
                &self,
                target: &SpectralPlan,
                values: &[$T],
                nfld: usize,
                out: &mut [$T],
            ) -> Result<()> {
                self.regrid_into::<$T>(target, values, nfld, out)
            }

            #[doc = concat!("Non-generic `", $suffix_doc, "` entry point for [`SpectralPlan::filter_diagonal_into`].")]
            #[inline(never)]
            pub fn $fdiag(
                &self,
                values: &[$T],
                nfld: usize,
                profiles: Option<(&[f64], usize)>,
                out: &mut [$T],
            ) -> Result<()> {
                self.filter_diagonal_into::<$T>(values, nfld, profiles, out)
            }

            #[doc = concat!("Non-generic `", $suffix_doc, "` entry point for [`SpectralPlan::filter_bandpass`].")]
            #[allow(clippy::too_many_arguments)]
            #[inline(never)]
            pub fn $fband(
                &self,
                values: &[$T],
                nfld: usize,
                min_m: usize,
                max_m: usize,
                min_n: usize,
                max_n: usize,
            ) -> Result<Vec<$T>> {
                self.filter_bandpass::<$T>(values, nfld, min_m, max_m, min_n, max_n)
            }

            #[doc = concat!("Non-generic `", $suffix_doc, "` entry point for [`SpectralPlan::filter_stretched_into`].")]
            #[inline(never)]
            pub fn $fstr(
                &self,
                values: &[$T],
                nfld: usize,
                filter: &StretchedFilterMatrix,
                out: &mut [$T],
            ) -> Result<()> {
                self.filter_stretched_into::<$T>(values, nfld, filter, out)
            }

            #[doc = concat!("Non-generic `", $suffix_doc, "` entry point for [`SpectralPlan::filter_stretched_packed_into`].")]
            #[inline(never)]
            pub fn $fstrp(
                &self,
                values: &[$T],
                nfld: usize,
                nsmax: usize,
                packed: &[f64],
                out: &mut [$T],
            ) -> Result<()> {
                self.filter_stretched_packed_into::<$T>(values, nfld, nsmax, packed, out)
            }

            #[doc = concat!("Non-generic `", $suffix_doc, "` entry point for [`SpectralPlan::vordiv_synthesis_into`].")]
            #[inline(never)]
            pub fn $vd(
                &self,
                vorticity: &[$T],
                divergence: &[$T],
                nvordiv: usize,
                out_uv: &mut [$T],
            ) -> Result<()> {
                self.vordiv_synthesis_into::<$T>(vorticity, divergence, nvordiv, out_uv)
            }

            #[doc = concat!("Non-generic `", $suffix_doc, "` entry point for [`SpectralPlan::vector_scalar_diagnostics_into`].")]
            #[allow(clippy::too_many_arguments)]
            #[inline(never)]
            pub fn $vsd(
                &self,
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
                self.vector_scalar_diagnostics_into::<$T>(
                    u, v, scalars, nvordiv, nscalar, out_vort, out_div, out_ns, out_ew,
                )
            }

            #[doc = concat!("Non-generic `", $suffix_doc, "` entry point for [`SpectralPlan::uv_to_vordiv_spectral_into`].")]
            #[inline(never)]
            pub fn $uv2vd(
                &self,
                u: &[$T],
                v: &[$T],
                nfld: usize,
                gm: MapFactor<'_>,
                out_vor: &mut [$T],
                out_div: &mut [$T],
            ) -> Result<()> {
                self.uv_to_vordiv_spectral_into::<$T>(u, v, nfld, gm, out_vor, out_div)
            }

            #[doc = concat!("Non-generic `", $suffix_doc, "` entry point for [`SpectralPlan::helmholtz_decompose_into`].")]
            #[inline(never)]
            pub fn $helm(
                &self,
                u: &[$T],
                v: &[$T],
                nfld: usize,
                gm: MapFactor<'_>,
                out: HelmholtzOutputs<'_, $T>,
            ) -> Result<()> {
                self.helmholtz_decompose_into::<$T>(u, v, nfld, gm, out)
            }

            #[doc = concat!("Non-generic `", $suffix_doc, "` entry point for [`SpectralPlan::kinetic_energy_spectrum_grid`].")]
            #[inline(never)]
            pub fn $ke(
                &self,
                u: &[$T],
                v: &[$T],
                nfld: usize,
                gm: MapFactor<'_>,
            ) -> Result<(Vec<f64>, Vec<f64>, Vec<f64>)> {
                self.kinetic_energy_spectrum_grid::<$T>(u, v, nfld, gm)
            }

            #[doc = concat!("Non-generic `", $suffix_doc, "` entry point for [`SpectralPlan::solve_spherical_poisson`].")]
            #[inline(never)]
            pub fn $pois(
                &self,
                rhs: &[$T],
                nfld: usize,
                include_chi: bool,
                constants: &MassCorrectionConstants,
            ) -> Result<SphericalPoissonResult<$T>> {
                self.solve_spherical_poisson::<$T>(rhs, nfld, include_chi, constants)
            }

            #[doc = concat!("Non-generic `", $suffix_doc, "` entry point for [`SpectralPlan::spectral_flux_divergence`].")]
            #[inline(never)]
            pub fn $fdiv(
                &self,
                flux_u: &[$T],
                flux_v: &[$T],
                nfld: usize,
                constants: &MassCorrectionConstants,
            ) -> Result<Vec<$T>> {
                self.spectral_flux_divergence::<$T>(flux_u, flux_v, nfld, constants)
            }

            #[doc = concat!("Non-generic `", $suffix_doc, "` entry point for [`SpectralPlan::gpmasscor_surface_pressure`].")]
            #[allow(clippy::too_many_arguments)]
            #[inline(never)]
            pub fn $gpm(
                &self,
                lnsp: &[$T],
                nfld: usize,
                orog: Option<&[$T]>,
                mass_target: &[f64],
                mass_current: Option<&[f64]>,
                mode: GpmasscorMode,
                constants: &MassCorrectionConstants,
            ) -> Result<GpmasscorResult<$T>> {
                self.gpmasscor_surface_pressure::<$T>(
                    lnsp,
                    nfld,
                    orog,
                    mass_target,
                    mass_current,
                    mode,
                    constants,
                )
            }
        }
    };
}

impl_spectral_plan_concrete!(
    f32,
    "f32",
    fit_into_f32,
    synthesis_into_f32,
    regrid_into_f32,
    filter_diagonal_into_f32,
    filter_bandpass_f32,
    filter_stretched_into_f32,
    filter_stretched_packed_into_f32,
    vordiv_synthesis_into_f32,
    vector_scalar_diagnostics_into_f32,
    uv_to_vordiv_spectral_into_f32,
    helmholtz_decompose_into_f32,
    kinetic_energy_spectrum_grid_f32,
    solve_spherical_poisson_f32,
    spectral_flux_divergence_f32,
    gpmasscor_surface_pressure_f32
);

impl_spectral_plan_concrete!(
    f64,
    "f64",
    fit_into_f64,
    synthesis_into_f64,
    regrid_into_f64,
    filter_diagonal_into_f64,
    filter_bandpass_f64,
    filter_stretched_into_f64,
    filter_stretched_packed_into_f64,
    vordiv_synthesis_into_f64,
    vector_scalar_diagnostics_into_f64,
    uv_to_vordiv_spectral_into_f64,
    helmholtz_decompose_into_f64,
    kinetic_energy_spectrum_grid_f64,
    solve_spherical_poisson_f64,
    spectral_flux_divergence_f64,
    gpmasscor_surface_pressure_f64
);

macro_rules! impl_other_plans_concrete {
    ($T:ty, $suffix_doc:literal, $hfit:ident, $hsynth:ident, $hvd:ident, $lfit:ident, $lsynth:ident, $lds:ident, $ldg:ident, $luv:ident, $lvd:ident, $lfs:ident, $lfg:ident, $ezext:ident, $sf_app:ident, $sf_appp:ident) => {
        impl HealpixSpectralPlan {
            #[doc = concat!("Non-generic `", $suffix_doc, "` entry point for [`HealpixSpectralPlan::fit_into`].")]
            #[inline(never)]
            pub fn $hfit(
                &self,
                values: &[$T],
                nfld: usize,
                niter: usize,
                out_spec: &mut [$T],
            ) -> Result<()> {
                self.fit_into::<$T>(values, nfld, niter, out_spec)
            }

            #[doc = concat!("Non-generic `", $suffix_doc, "` entry point for [`HealpixSpectralPlan::synthesis_into`].")]
            #[inline(never)]
            pub fn $hsynth(&self, coefficients: &[$T], nfld: usize, out: &mut [$T]) -> Result<()> {
                self.synthesis_into::<$T>(coefficients, nfld, out)
            }

            #[doc = concat!("Non-generic `", $suffix_doc, "` entry point for [`HealpixSpectralPlan::vordiv_synthesis_into`].")]
            #[inline(never)]
            pub fn $hvd(
                &self,
                vorticity: &[$T],
                divergence: &[$T],
                nvordiv: usize,
                out_uv: &mut [$T],
            ) -> Result<()> {
                self.vordiv_synthesis_into::<$T>(vorticity, divergence, nvordiv, out_uv)
            }
        }

        impl LamSpectralPlan {
            #[doc = concat!("Non-generic `", $suffix_doc, "` entry point for [`LamSpectralPlan::fit_into`].")]
            #[inline(never)]
            pub fn $lfit(&self, values: &[$T], nfields: usize, out_spec: &mut [$T]) -> Result<()> {
                self.fit_into::<$T>(values, nfields, out_spec)
            }

            #[doc = concat!("Non-generic `", $suffix_doc, "` entry point for [`LamSpectralPlan::synthesis_into`].")]
            #[inline(never)]
            pub fn $lsynth(&self, coeffs: &[$T], nfields: usize, out_grid: &mut [$T]) -> Result<()> {
                self.synthesis_into::<$T>(coeffs, nfields, out_grid)
            }

            #[doc = concat!("Non-generic `", $suffix_doc, "` entry point for [`LamSpectralPlan::derivatives_spectral_into`].")]
            #[inline(never)]
            pub fn $lds(
                &self,
                coeffs: &[$T],
                nfields: usize,
                out_dx: &mut [$T],
                out_dy: &mut [$T],
            ) -> Result<()> {
                self.derivatives_spectral_into::<$T>(coeffs, nfields, out_dx, out_dy)
            }

            #[doc = concat!("Non-generic `", $suffix_doc, "` entry point for [`LamSpectralPlan::derivatives_grid_into`].")]
            #[inline(never)]
            pub fn $ldg(
                &self,
                values: &[$T],
                nfields: usize,
                out_dx: &mut [$T],
                out_dy: &mut [$T],
            ) -> Result<()> {
                self.derivatives_grid_into::<$T>(values, nfields, out_dx, out_dy)
            }

            #[doc = concat!("Non-generic `", $suffix_doc, "` entry point for [`LamSpectralPlan::uv_to_vordiv_spectral_into`].")]
            #[allow(clippy::too_many_arguments)]
            #[inline(never)]
            pub fn $luv(
                &self,
                u_spec: &[$T],
                v_spec: &[$T],
                nfields: usize,
                out_vor: &mut [$T],
                out_div: &mut [$T],
                out_mean_u: &mut [f64],
                out_mean_v: &mut [f64],
            ) -> Result<()> {
                self.uv_to_vordiv_spectral_into::<$T>(
                    u_spec, v_spec, nfields, out_vor, out_div, out_mean_u, out_mean_v,
                )
            }

            #[doc = concat!("Non-generic `", $suffix_doc, "` entry point for [`LamSpectralPlan::vordiv_to_uv_spectral_into`].")]
            #[allow(clippy::too_many_arguments)]
            #[inline(never)]
            pub fn $lvd(
                &self,
                vor_spec: &[$T],
                div_spec: &[$T],
                nfields: usize,
                mean_u: Option<&[f64]>,
                mean_v: Option<&[f64]>,
                out_u: &mut [$T],
                out_v: &mut [$T],
            ) -> Result<()> {
                self.vordiv_to_uv_spectral_into::<$T>(
                    vor_spec, div_spec, nfields, mean_u, mean_v, out_u, out_v,
                )
            }

            #[doc = concat!("Non-generic `", $suffix_doc, "` entry point for [`LamSpectralPlan::filter_spectral_into`].")]
            #[inline(never)]
            pub fn $lfs(
                &self,
                coeffs: &[$T],
                nfields: usize,
                kind: &LamFilterKind,
                out_spec: &mut [$T],
            ) -> Result<()> {
                self.filter_spectral_into::<$T>(coeffs, nfields, kind, out_spec)
            }

            #[doc = concat!("Non-generic `", $suffix_doc, "` entry point for [`LamSpectralPlan::filter_grid_into`].")]
            #[inline(never)]
            pub fn $lfg(
                &self,
                values: &[$T],
                nfields: usize,
                kind: &LamFilterKind,
                out_grid: &mut [$T],
            ) -> Result<()> {
                self.filter_grid_into::<$T>(values, nfields, kind, out_grid)
            }
        }

        impl LamEzonePlan {
            #[doc = concat!("Non-generic `", $suffix_doc, "` entry point for [`LamEzonePlan::extend_into`].")]
            #[inline(never)]
            pub fn $ezext(&self, input: &[$T], nfields: usize, out: &mut [$T]) -> Result<()> {
                self.extend_into::<$T>(input, nfields, out)
            }
        }

        impl StretchedFilterMatrix {
            #[doc = concat!("Non-generic `", $suffix_doc, "` entry point for [`StretchedFilterMatrix::apply_spectral_into`].")]
            #[inline(never)]
            pub fn $sf_app(&self, coeffs: &[$T], nfld: usize, out: &mut [$T]) -> Result<()> {
                self.apply_spectral_into::<$T>(coeffs, nfld, out)
            }

            #[doc = concat!("Non-generic `", $suffix_doc, "` entry point for [`StretchedFilterMatrix::apply_spectral_packed_into`].")]
            #[inline(never)]
            pub fn $sf_appp(
                nsmax: usize,
                packed: &[f64],
                coeffs: &[$T],
                nfld: usize,
                out: &mut [$T],
            ) -> Result<()> {
                Self::apply_spectral_packed_into::<$T>(nsmax, packed, coeffs, nfld, out)
            }
        }
    };
}

impl_other_plans_concrete!(
    f32,
    "f32",
    fit_into_f32,
    synthesis_into_f32,
    vordiv_synthesis_into_f32,
    fit_into_f32,
    synthesis_into_f32,
    derivatives_spectral_into_f32,
    derivatives_grid_into_f32,
    uv_to_vordiv_spectral_into_f32,
    vordiv_to_uv_spectral_into_f32,
    filter_spectral_into_f32,
    filter_grid_into_f32,
    extend_into_f32,
    apply_spectral_into_f32,
    apply_spectral_packed_into_f32
);

impl_other_plans_concrete!(
    f64,
    "f64",
    fit_into_f64,
    synthesis_into_f64,
    vordiv_synthesis_into_f64,
    fit_into_f64,
    synthesis_into_f64,
    derivatives_spectral_into_f64,
    derivatives_grid_into_f64,
    uv_to_vordiv_spectral_into_f64,
    vordiv_to_uv_spectral_into_f64,
    filter_spectral_into_f64,
    filter_grid_into_f64,
    extend_into_f64,
    apply_spectral_into_f64,
    apply_spectral_packed_into_f64
);

macro_rules! define_spectral_free_concrete {
    ($T:ty, $suffix_doc:literal, $cesaro:ident, $bandpass:ident, $fpuv2kp:ident, $spnorms:ident, $kespec:ident, $lamnorms:ident, $lamcrop:ident, $pois:ident, $fdiv:ident, $gpm:ident, $srot:ident, $srotg:ident, $sfit:ident, $ssynth:ident, $sregrid:ident, $sregridv:ident) => {
        #[doc = concat!("Non-generic `", $suffix_doc, "` entry point for [`apply_cesaro_spectral`].")]
        #[inline(never)]
        pub fn $cesaro(
            coeffs: &[$T],
            nfld: usize,
            trunc: usize,
            k: f64,
            tmin: usize,
        ) -> Result<Vec<$T>> {
            apply_cesaro_spectral::<$T>(coeffs, nfld, trunc, k, tmin)
        }

        #[doc = concat!("Non-generic `", $suffix_doc, "` entry point for [`apply_bandpass_spectral`].")]
        #[allow(clippy::too_many_arguments)]
        #[inline(never)]
        pub fn $bandpass(
            coeffs: &[$T],
            nfld: usize,
            trunc: usize,
            min_m: usize,
            max_m: usize,
            min_n: usize,
            max_n: usize,
        ) -> Result<Vec<$T>> {
            apply_bandpass_spectral::<$T>(coeffs, nfld, trunc, min_m, max_m, min_n, max_n)
        }

        #[doc = concat!("Non-generic `", $suffix_doc, "` entry point for [`fpuv2kp_spectral`].")]
        #[inline(never)]
        pub fn $fpuv2kp(
            vorticity: &[$T],
            divergence: &[$T],
            nfld: usize,
            trunc: usize,
        ) -> Result<(Vec<$T>, Vec<$T>)> {
            fpuv2kp_spectral::<$T>(vorticity, divergence, nfld, trunc)
        }

        #[doc = concat!("Non-generic `", $suffix_doc, "` entry point for [`spectral_norms`].")]
        #[inline(never)]
        pub fn $spnorms(
            coefficients: &[$T],
            nfld: usize,
            trunc: usize,
            metric: Option<&[f64]>,
            zero_below_eps: bool,
        ) -> Result<SpectralNorms> {
            spectral_norms::<$T>(coefficients, nfld, trunc, metric, zero_below_eps)
        }

        #[doc = concat!("Non-generic `", $suffix_doc, "` entry point for [`kinetic_energy_spectrum_spectral`].")]
        #[inline(never)]
        pub fn $kespec(
            vor_spec: &[$T],
            div_spec: &[$T],
            nfld: usize,
            trunc: usize,
        ) -> Result<(Vec<f64>, Vec<f64>, Vec<f64>)> {
            kinetic_energy_spectrum_spectral::<$T>(vor_spec, div_spec, nfld, trunc)
        }

        #[doc = concat!("Non-generic `", $suffix_doc, "` entry point for [`lam_spectral_norms`].")]
        #[inline(never)]
        pub fn $lamnorms(
            coeffs: &[$T],
            nfields: usize,
            geom: &LamSpectralGeometry,
        ) -> Result<LamSpectralNorms> {
            lam_spectral_norms::<$T>(coeffs, nfields, geom)
        }

        #[doc = concat!("Non-generic `", $suffix_doc, "` entry point for [`lam_crop_ci_domain_into`].")]
        #[allow(clippy::too_many_arguments)]
        #[inline(never)]
        pub fn $lamcrop(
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
            lam_crop_ci_domain_into::<$T>(
                values, nfields, ny_ext, nx_ext, ny_ci, nx_ci, offset_y, offset_x, out,
            )
        }

        #[doc = concat!("Non-generic `", $suffix_doc, "` entry point for [`solve_spherical_poisson`].")]
        #[inline(never)]
        pub fn $pois(
            rhs: &[$T],
            nfld: usize,
            spec: GaussianGridSpec,
            trunc: usize,
            include_chi: bool,
            constants: &MassCorrectionConstants,
        ) -> Result<SphericalPoissonResult<$T>> {
            solve_spherical_poisson::<$T>(rhs, nfld, spec, trunc, include_chi, constants)
        }

        #[doc = concat!("Non-generic `", $suffix_doc, "` entry point for [`spectral_flux_divergence`].")]
        #[inline(never)]
        pub fn $fdiv(
            flux_u: &[$T],
            flux_v: &[$T],
            nfld: usize,
            spec: GaussianGridSpec,
            trunc: usize,
            constants: &MassCorrectionConstants,
        ) -> Result<Vec<$T>> {
            spectral_flux_divergence::<$T>(flux_u, flux_v, nfld, spec, trunc, constants)
        }

        #[doc = concat!("Non-generic `", $suffix_doc, "` entry point for [`gpmasscor_surface_pressure`].")]
        #[allow(clippy::too_many_arguments)]
        #[inline(never)]
        pub fn $gpm(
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
            gpmasscor_surface_pressure::<$T>(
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

        #[doc = concat!("Non-generic `", $suffix_doc, "` entry point for [`schmidt_rotate_winds_into`].")]
        #[allow(clippy::too_many_arguments)]
        #[inline(never)]
        pub fn $srot(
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
            schmidt_rotate_winds_into::<$T, $T>(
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

        #[doc = concat!("Non-generic `", $suffix_doc, "` entry point for [`schmidt_rotate_winds_grid_into`].")]
        #[allow(clippy::too_many_arguments)]
        #[inline(never)]
        pub fn $srotg(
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
            schmidt_rotate_winds_grid_into::<$T>(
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

        #[doc = concat!("Non-generic `", $suffix_doc, "` entry point for [`schmidt_spectral_fit_into`].")]
        #[inline(never)]
        pub fn $sfit(
            values: &[$T],
            nfld: usize,
            grid: &GaussianGridSpec,
            trunc: usize,
            params: &SchmidtParams,
            map_factor_power: i8,
            out: &mut [$T],
        ) -> Result<()> {
            schmidt_spectral_fit_into::<$T>(
                values,
                nfld,
                grid,
                trunc,
                params,
                map_factor_power,
                out,
            )
        }

        #[doc = concat!("Non-generic `", $suffix_doc, "` entry point for [`schmidt_spectral_synthesis_into`].")]
        #[inline(never)]
        pub fn $ssynth(
            coeffs: &[$T],
            nfld: usize,
            grid: &GaussianGridSpec,
            trunc: usize,
            params: &SchmidtParams,
            map_factor_power: i8,
            out: &mut [$T],
        ) -> Result<()> {
            schmidt_spectral_synthesis_into::<$T>(
                coeffs,
                nfld,
                grid,
                trunc,
                params,
                map_factor_power,
                out,
            )
        }

        #[doc = concat!("Non-generic `", $suffix_doc, "` entry point for [`schmidt_spectral_regrid_into`].")]
        #[allow(clippy::too_many_arguments)]
        #[inline(never)]
        pub fn $sregrid(
            values: &[$T],
            nfld: usize,
            src_grid: &GaussianGridSpec,
            src_params: &SchmidtParams,
            tgt_grid: &GaussianGridSpec,
            tgt_params: &SchmidtParams,
            trunc: usize,
            out: &mut [$T],
        ) -> Result<()> {
            schmidt_spectral_regrid_into::<$T>(
                values, nfld, src_grid, src_params, tgt_grid, tgt_params, trunc, out,
            )
        }

        #[doc = concat!("Non-generic `", $suffix_doc, "` entry point for [`schmidt_spectral_regrid_vector_into`].")]
        #[allow(clippy::too_many_arguments)]
        #[inline(never)]
        pub fn $sregridv(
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
            schmidt_spectral_regrid_vector_into::<$T>(
                u, v, nfld, src_grid, src_params, tgt_grid, tgt_params, trunc, src_frame,
                tgt_frame, out_u, out_v,
            )
        }
    };
}

define_spectral_free_concrete!(
    f32,
    "f32",
    apply_cesaro_spectral_f32,
    apply_bandpass_spectral_f32,
    fpuv2kp_spectral_f32,
    spectral_norms_f32,
    kinetic_energy_spectrum_spectral_f32,
    lam_spectral_norms_f32,
    lam_crop_ci_domain_into_f32,
    solve_spherical_poisson_f32,
    spectral_flux_divergence_f32,
    gpmasscor_surface_pressure_f32,
    schmidt_rotate_winds_into_f32,
    schmidt_rotate_winds_grid_into_f32,
    schmidt_spectral_fit_into_f32,
    schmidt_spectral_synthesis_into_f32,
    schmidt_spectral_regrid_into_f32,
    schmidt_spectral_regrid_vector_into_f32
);

define_spectral_free_concrete!(
    f64,
    "f64",
    apply_cesaro_spectral_f64,
    apply_bandpass_spectral_f64,
    fpuv2kp_spectral_f64,
    spectral_norms_f64,
    kinetic_energy_spectrum_spectral_f64,
    lam_spectral_norms_f64,
    lam_crop_ci_domain_into_f64,
    solve_spherical_poisson_f64,
    spectral_flux_divergence_f64,
    gpmasscor_surface_pressure_f64,
    schmidt_rotate_winds_into_f64,
    schmidt_rotate_winds_grid_into_f64,
    schmidt_spectral_fit_into_f64,
    schmidt_spectral_synthesis_into_f64,
    schmidt_spectral_regrid_into_f64,
    schmidt_spectral_regrid_vector_into_f64
);
