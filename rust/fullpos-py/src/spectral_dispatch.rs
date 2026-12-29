//! Non-generic `f32`/`f64` dispatch trait for spectral PyO3 bindings.

use fullpos_spectral::{
    apply_bandpass_spectral_f32, apply_bandpass_spectral_f64, apply_cesaro_spectral_f32,
    apply_cesaro_spectral_f64, fpuv2kp_spectral_f32, fpuv2kp_spectral_f64,
    kinetic_energy_spectrum_spectral_f32, kinetic_energy_spectrum_spectral_f64,
    lam_spectral_norms_f32, lam_spectral_norms_f64, spectral_norms_f32, spectral_norms_f64,
    HealpixSpectralPlan, HelmholtzOutputs, LamFilterKind, LamSpectralGeometry, LamSpectralNorms,
    LamSpectralPlan, MapFactor, SpectralNorms, SpectralPlan, StretchedFilterMatrix,
};

use crate::ffi::FfiFloat;

/// Concrete `f32`/`f64` dispatch into `fullpos-spectral`'s `opt-level = 3` entry points.
pub(crate) trait SpectralDispatch: FfiFloat {
    fn plan_fit_into(
        plan: &SpectralPlan,
        values: &[Self],
        nfld: usize,
        out: &mut [Self],
    ) -> fullpos_core::Result<()>;
    fn plan_synthesis_into(
        plan: &SpectralPlan,
        coeffs: &[Self],
        nfld: usize,
        out: &mut [Self],
    ) -> fullpos_core::Result<()>;
    fn plan_regrid_into(
        src: &SpectralPlan,
        dst: &SpectralPlan,
        values: &[Self],
        nfld: usize,
        out: &mut [Self],
    ) -> fullpos_core::Result<()>;
    fn plan_vordiv_synthesis_into(
        plan: &SpectralPlan,
        vor: &[Self],
        div: &[Self],
        nvordiv: usize,
        out_uv: &mut [Self],
    ) -> fullpos_core::Result<()>;
    #[allow(clippy::too_many_arguments)]
    fn plan_vector_scalar_diagnostics_into(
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
    ) -> fullpos_core::Result<()>;
    fn plan_filter_diagonal_into(
        plan: &SpectralPlan,
        values: &[Self],
        nfld: usize,
        profiles: Option<(&[f64], usize)>,
        out: &mut [Self],
    ) -> fullpos_core::Result<()>;
    fn plan_filter_bandpass(
        plan: &SpectralPlan,
        values: &[Self],
        nfld: usize,
        min_m: usize,
        max_m: usize,
        min_n: usize,
        max_n: usize,
    ) -> fullpos_core::Result<Vec<Self>>;
    fn plan_filter_stretched_into(
        plan: &SpectralPlan,
        values: &[Self],
        nfld: usize,
        mat: &StretchedFilterMatrix,
        out: &mut [Self],
    ) -> fullpos_core::Result<()>;
    fn plan_filter_stretched_packed_into(
        plan: &SpectralPlan,
        values: &[Self],
        nfld: usize,
        nsmax: usize,
        packed: &[f64],
        out: &mut [Self],
    ) -> fullpos_core::Result<()>;
    fn apply_spectral_packed_into(
        nsmax: usize,
        packed: &[f64],
        coeffs: &[Self],
        nfld: usize,
        out: &mut [Self],
    ) -> fullpos_core::Result<()>;
    fn plan_uv_to_vordiv_spectral_into(
        plan: &SpectralPlan,
        u: &[Self],
        v: &[Self],
        nfld: usize,
        gm: MapFactor<'_>,
        out_vor: &mut [Self],
        out_div: &mut [Self],
    ) -> fullpos_core::Result<()>;
    fn plan_helmholtz_decompose_into(
        plan: &SpectralPlan,
        u: &[Self],
        v: &[Self],
        nfld: usize,
        gm: MapFactor<'_>,
        out: HelmholtzOutputs<'_, Self>,
    ) -> fullpos_core::Result<()>;
    fn plan_kinetic_energy_spectrum_grid(
        plan: &SpectralPlan,
        u: &[Self],
        v: &[Self],
        nfld: usize,
        gm: MapFactor<'_>,
    ) -> fullpos_core::Result<(Vec<f64>, Vec<f64>, Vec<f64>)>;
    fn fpuv2kp_spectral(
        vor: &[Self],
        div: &[Self],
        nfld: usize,
        trunc: usize,
    ) -> fullpos_core::Result<(Vec<Self>, Vec<Self>)>;
    fn spectral_norms(
        coeffs: &[Self],
        nfld: usize,
        trunc: usize,
        metric: Option<&[f64]>,
        zero_below_eps: bool,
    ) -> fullpos_core::Result<SpectralNorms>;
    fn apply_cesaro_spectral(
        coeffs: &[Self],
        nfld: usize,
        trunc: usize,
        k: f64,
        tmin: usize,
    ) -> fullpos_core::Result<Vec<Self>>;
    fn apply_bandpass_spectral(
        coeffs: &[Self],
        nfld: usize,
        trunc: usize,
        min_m: usize,
        max_m: usize,
        min_n: usize,
        max_n: usize,
    ) -> fullpos_core::Result<Vec<Self>>;
    fn kinetic_energy_spectrum_spectral(
        vor: &[Self],
        div: &[Self],
        nfld: usize,
        trunc: usize,
    ) -> fullpos_core::Result<(Vec<f64>, Vec<f64>, Vec<f64>)>;
    fn lam_fit_into(
        plan: &LamSpectralPlan,
        values: &[Self],
        nfields: usize,
        out_spec: &mut [Self],
    ) -> fullpos_core::Result<()>;
    fn lam_synthesis_into(
        plan: &LamSpectralPlan,
        coeffs: &[Self],
        nfields: usize,
        out_grid: &mut [Self],
    ) -> fullpos_core::Result<()>;
    fn lam_derivatives_grid_into(
        plan: &LamSpectralPlan,
        values: &[Self],
        nfields: usize,
        out_dx: &mut [Self],
        out_dy: &mut [Self],
    ) -> fullpos_core::Result<()>;
    fn lam_derivatives_spectral_into(
        plan: &LamSpectralPlan,
        coeffs: &[Self],
        nfields: usize,
        out_dx: &mut [Self],
        out_dy: &mut [Self],
    ) -> fullpos_core::Result<()>;
    #[allow(clippy::too_many_arguments)]
    fn lam_uv_to_vordiv_spectral_into(
        plan: &LamSpectralPlan,
        u_spec: &[Self],
        v_spec: &[Self],
        nfields: usize,
        out_vor: &mut [Self],
        out_div: &mut [Self],
        out_mean_u: &mut [f64],
        out_mean_v: &mut [f64],
    ) -> fullpos_core::Result<()>;
    #[allow(clippy::too_many_arguments)]
    fn lam_vordiv_to_uv_spectral_into(
        plan: &LamSpectralPlan,
        vor_spec: &[Self],
        div_spec: &[Self],
        nfields: usize,
        mean_u: Option<&[f64]>,
        mean_v: Option<&[f64]>,
        out_u: &mut [Self],
        out_v: &mut [Self],
    ) -> fullpos_core::Result<()>;
    fn lam_filter_grid_into(
        plan: &LamSpectralPlan,
        values: &[Self],
        nfields: usize,
        kind: &LamFilterKind,
        out_grid: &mut [Self],
    ) -> fullpos_core::Result<()>;
    fn lam_filter_spectral_into(
        plan: &LamSpectralPlan,
        coeffs: &[Self],
        nfields: usize,
        kind: &LamFilterKind,
        out_spec: &mut [Self],
    ) -> fullpos_core::Result<()>;
    fn lam_spectral_norms(
        coeffs: &[Self],
        nfields: usize,
        geom: &LamSpectralGeometry,
    ) -> fullpos_core::Result<LamSpectralNorms>;
    fn healpix_synthesis_into(
        plan: &HealpixSpectralPlan,
        coeffs: &[Self],
        nfld: usize,
        out: &mut [Self],
    ) -> fullpos_core::Result<()>;
    fn healpix_vordiv_synthesis_into(
        plan: &HealpixSpectralPlan,
        vor: &[Self],
        div: &[Self],
        nvordiv: usize,
        out_uv: &mut [Self],
    ) -> fullpos_core::Result<()>;
    fn healpix_fit_into(
        plan: &HealpixSpectralPlan,
        values: &[Self],
        nfld: usize,
        niter: usize,
        out_spec: &mut [Self],
    ) -> fullpos_core::Result<()>;
}

macro_rules! impl_spectral_dispatch {
    ($T:ty, $fit:ident, $synth:ident, $regrid:ident, $vd:ident, $vsd:ident, $fdiag:ident, $fband:ident, $fstr:ident, $fstrp:ident, $sfp:ident, $uv2vd:ident, $helm:ident, $keg:ident, $fpuv2kp:ident, $spnorms:ident, $cesaro:ident, $bandpass:ident, $kespec:ident, $lds:ident, $ldg:ident, $luv:ident, $lvd:ident, $lfg:ident, $lfs:ident, $lamnorms:ident) => {
        impl SpectralDispatch for $T {
            fn plan_fit_into(
                p: &SpectralPlan,
                v: &[$T],
                n: usize,
                o: &mut [$T],
            ) -> fullpos_core::Result<()> {
                p.$fit(v, n, o)
            }
            fn plan_synthesis_into(
                p: &SpectralPlan,
                c: &[$T],
                n: usize,
                o: &mut [$T],
            ) -> fullpos_core::Result<()> {
                p.$synth(c, n, o)
            }
            fn plan_regrid_into(
                s: &SpectralPlan,
                d: &SpectralPlan,
                v: &[$T],
                n: usize,
                o: &mut [$T],
            ) -> fullpos_core::Result<()> {
                s.$regrid(d, v, n, o)
            }
            fn plan_vordiv_synthesis_into(
                p: &SpectralPlan,
                vo: &[$T],
                di: &[$T],
                n: usize,
                o: &mut [$T],
            ) -> fullpos_core::Result<()> {
                p.$vd(vo, di, n, o)
            }
            fn plan_vector_scalar_diagnostics_into(
                p: &SpectralPlan,
                u: &[$T],
                v: &[$T],
                sc: &[$T],
                nv: usize,
                ns: usize,
                ov: &mut [$T],
                od: &mut [$T],
                on: &mut [$T],
                oe: &mut [$T],
            ) -> fullpos_core::Result<()> {
                p.$vsd(u, v, sc, nv, ns, ov, od, on, oe)
            }
            fn plan_filter_diagonal_into(
                p: &SpectralPlan,
                v: &[$T],
                n: usize,
                pr: Option<(&[f64], usize)>,
                o: &mut [$T],
            ) -> fullpos_core::Result<()> {
                p.$fdiag(v, n, pr, o)
            }
            fn plan_filter_bandpass(
                p: &SpectralPlan,
                v: &[$T],
                n: usize,
                a: usize,
                b: usize,
                c: usize,
                d: usize,
            ) -> fullpos_core::Result<Vec<$T>> {
                p.$fband(v, n, a, b, c, d)
            }
            fn plan_filter_stretched_into(
                p: &SpectralPlan,
                v: &[$T],
                n: usize,
                m: &StretchedFilterMatrix,
                o: &mut [$T],
            ) -> fullpos_core::Result<()> {
                p.$fstr(v, n, m, o)
            }
            fn plan_filter_stretched_packed_into(
                p: &SpectralPlan,
                v: &[$T],
                n: usize,
                ns: usize,
                pk: &[f64],
                o: &mut [$T],
            ) -> fullpos_core::Result<()> {
                p.$fstrp(v, n, ns, pk, o)
            }
            fn apply_spectral_packed_into(
                ns: usize,
                pk: &[f64],
                c: &[$T],
                n: usize,
                o: &mut [$T],
            ) -> fullpos_core::Result<()> {
                StretchedFilterMatrix::$sfp(ns, pk, c, n, o)
            }
            fn plan_uv_to_vordiv_spectral_into(
                p: &SpectralPlan,
                u: &[$T],
                v: &[$T],
                n: usize,
                gm: MapFactor<'_>,
                ov: &mut [$T],
                od: &mut [$T],
            ) -> fullpos_core::Result<()> {
                p.$uv2vd(u, v, n, gm, ov, od)
            }
            fn plan_helmholtz_decompose_into(
                p: &SpectralPlan,
                u: &[$T],
                v: &[$T],
                n: usize,
                gm: MapFactor<'_>,
                o: HelmholtzOutputs<'_, $T>,
            ) -> fullpos_core::Result<()> {
                p.$helm(u, v, n, gm, o)
            }
            fn plan_kinetic_energy_spectrum_grid(
                p: &SpectralPlan,
                u: &[$T],
                v: &[$T],
                n: usize,
                gm: MapFactor<'_>,
            ) -> fullpos_core::Result<(Vec<f64>, Vec<f64>, Vec<f64>)> {
                p.$keg(u, v, n, gm)
            }
            fn fpuv2kp_spectral(
                vo: &[$T],
                di: &[$T],
                n: usize,
                t: usize,
            ) -> fullpos_core::Result<(Vec<$T>, Vec<$T>)> {
                $fpuv2kp(vo, di, n, t)
            }
            fn spectral_norms(
                c: &[$T],
                n: usize,
                t: usize,
                m: Option<&[f64]>,
                z: bool,
            ) -> fullpos_core::Result<SpectralNorms> {
                $spnorms(c, n, t, m, z)
            }
            fn apply_cesaro_spectral(
                c: &[$T],
                n: usize,
                t: usize,
                k: f64,
                tm: usize,
            ) -> fullpos_core::Result<Vec<$T>> {
                $cesaro(c, n, t, k, tm)
            }
            fn apply_bandpass_spectral(
                c: &[$T],
                n: usize,
                t: usize,
                a: usize,
                b: usize,
                c0: usize,
                d: usize,
            ) -> fullpos_core::Result<Vec<$T>> {
                $bandpass(c, n, t, a, b, c0, d)
            }
            fn kinetic_energy_spectrum_spectral(
                vo: &[$T],
                di: &[$T],
                n: usize,
                t: usize,
            ) -> fullpos_core::Result<(Vec<f64>, Vec<f64>, Vec<f64>)> {
                $kespec(vo, di, n, t)
            }
            fn lam_fit_into(
                p: &LamSpectralPlan,
                v: &[$T],
                n: usize,
                o: &mut [$T],
            ) -> fullpos_core::Result<()> {
                p.$fit(v, n, o)
            }
            fn lam_synthesis_into(
                p: &LamSpectralPlan,
                c: &[$T],
                n: usize,
                o: &mut [$T],
            ) -> fullpos_core::Result<()> {
                p.$synth(c, n, o)
            }
            fn lam_derivatives_grid_into(
                p: &LamSpectralPlan,
                v: &[$T],
                n: usize,
                dx: &mut [$T],
                dy: &mut [$T],
            ) -> fullpos_core::Result<()> {
                p.$ldg(v, n, dx, dy)
            }
            fn lam_derivatives_spectral_into(
                p: &LamSpectralPlan,
                c: &[$T],
                n: usize,
                dx: &mut [$T],
                dy: &mut [$T],
            ) -> fullpos_core::Result<()> {
                p.$lds(c, n, dx, dy)
            }
            fn lam_uv_to_vordiv_spectral_into(
                p: &LamSpectralPlan,
                u: &[$T],
                v: &[$T],
                n: usize,
                vo: &mut [$T],
                di: &mut [$T],
                mu: &mut [f64],
                mv: &mut [f64],
            ) -> fullpos_core::Result<()> {
                p.$luv(u, v, n, vo, di, mu, mv)
            }
            fn lam_vordiv_to_uv_spectral_into(
                p: &LamSpectralPlan,
                vo: &[$T],
                di: &[$T],
                n: usize,
                mu: Option<&[f64]>,
                mv: Option<&[f64]>,
                u: &mut [$T],
                v: &mut [$T],
            ) -> fullpos_core::Result<()> {
                p.$lvd(vo, di, n, mu, mv, u, v)
            }
            fn lam_filter_grid_into(
                p: &LamSpectralPlan,
                v: &[$T],
                n: usize,
                k: &LamFilterKind,
                o: &mut [$T],
            ) -> fullpos_core::Result<()> {
                p.$lfg(v, n, k, o)
            }
            fn lam_filter_spectral_into(
                p: &LamSpectralPlan,
                c: &[$T],
                n: usize,
                k: &LamFilterKind,
                o: &mut [$T],
            ) -> fullpos_core::Result<()> {
                p.$lfs(c, n, k, o)
            }
            fn lam_spectral_norms(
                c: &[$T],
                n: usize,
                g: &LamSpectralGeometry,
            ) -> fullpos_core::Result<LamSpectralNorms> {
                $lamnorms(c, n, g)
            }
            fn healpix_synthesis_into(
                p: &HealpixSpectralPlan,
                c: &[$T],
                n: usize,
                o: &mut [$T],
            ) -> fullpos_core::Result<()> {
                p.$synth(c, n, o)
            }
            fn healpix_vordiv_synthesis_into(
                p: &HealpixSpectralPlan,
                vo: &[$T],
                di: &[$T],
                n: usize,
                o: &mut [$T],
            ) -> fullpos_core::Result<()> {
                p.$vd(vo, di, n, o)
            }
            fn healpix_fit_into(
                p: &HealpixSpectralPlan,
                v: &[$T],
                n: usize,
                ni: usize,
                o: &mut [$T],
            ) -> fullpos_core::Result<()> {
                p.$fit(v, n, ni, o)
            }
        }
    };
}

impl_spectral_dispatch!(
    f32,
    fit_into_f32,
    synthesis_into_f32,
    regrid_into_f32,
    vordiv_synthesis_into_f32,
    vector_scalar_diagnostics_into_f32,
    filter_diagonal_into_f32,
    filter_bandpass_f32,
    filter_stretched_into_f32,
    filter_stretched_packed_into_f32,
    apply_spectral_packed_into_f32,
    uv_to_vordiv_spectral_into_f32,
    helmholtz_decompose_into_f32,
    kinetic_energy_spectrum_grid_f32,
    fpuv2kp_spectral_f32,
    spectral_norms_f32,
    apply_cesaro_spectral_f32,
    apply_bandpass_spectral_f32,
    kinetic_energy_spectrum_spectral_f32,
    derivatives_spectral_into_f32,
    derivatives_grid_into_f32,
    uv_to_vordiv_spectral_into_f32,
    vordiv_to_uv_spectral_into_f32,
    filter_grid_into_f32,
    filter_spectral_into_f32,
    lam_spectral_norms_f32
);

impl_spectral_dispatch!(
    f64,
    fit_into_f64,
    synthesis_into_f64,
    regrid_into_f64,
    vordiv_synthesis_into_f64,
    vector_scalar_diagnostics_into_f64,
    filter_diagonal_into_f64,
    filter_bandpass_f64,
    filter_stretched_into_f64,
    filter_stretched_packed_into_f64,
    apply_spectral_packed_into_f64,
    uv_to_vordiv_spectral_into_f64,
    helmholtz_decompose_into_f64,
    kinetic_energy_spectrum_grid_f64,
    fpuv2kp_spectral_f64,
    spectral_norms_f64,
    apply_cesaro_spectral_f64,
    apply_bandpass_spectral_f64,
    kinetic_energy_spectrum_spectral_f64,
    derivatives_spectral_into_f64,
    derivatives_grid_into_f64,
    uv_to_vordiv_spectral_into_f64,
    vordiv_to_uv_spectral_into_f64,
    filter_grid_into_f64,
    filter_spectral_into_f64,
    lam_spectral_norms_f64
);
