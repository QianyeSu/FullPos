//! Upper-level CAT/MWT Eddy Dissipation Rate (`DIAG_TURB` 2024 climatology) and
//! 3-layer `SUEDRD` / `TYPES_FPCAT` multi-level EDR calibration following ECMWF OpenIFS CY50R1.
//!
//! Implements:
//! - `diag_turb.F90`: Ko & Bechtold (2024) and Sharman & Pearson (2017) climatological
//!   EDR mappings for `TCo1279` and `TCo639`, Ellrod-1 (`LLCOMP_ELLR`), 3D frontogenesis
//!   mountain-wave turbulence (`LLCOMP_F3D`), convective GWD (`LEGWWMS`), and medium-to-severe
//!   quantile calibration (`LLOPT_SEVTURB`).
//! - `types_fpcat.F90`, `suedrd.F90`, `fpedrd_ll.F90`: 3-layer (`HIGH`, `MEDIUM`, `LOW`)
//!   piecewise-linear pressure blending, multi-index lognormal combination, layer maxima
//!   (`EDRDCH`, `EDRDCM`, `EDRDCL`), and individual CAT index conversion.

use fullpos_core::streaming::STREAM_TILE_COLS;
use fullpos_core::thermo_constants::ThermodynamicConstants;
use fullpos_core::{
    split_col_tiles, split_opt_col_tiles, ColTileMut, FullposError, FullposFloat, Result,
};

use crate::convection::{adaptive_tile_plan, verify_all_lens, verify_len, verify_nlev_min};
use crate::execution::{
    validate_top_down_field, validate_top_down_tile, TopDownOrderField, VerticalOrder,
};
use crate::meteofrance_diag::{check_finite, check_nonneg, check_pos};

const STRUCT_UPPER: &str = "UpperLevelEdrConstants";
const STRUCT_MULTI: &str = "MultiLayerEdrConstants";

/// Climatological lognormal calibration presets for OpenIFS CY50R1 `DIAG_TURB`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DiagTurbClimatology {
    /// Ko & Bechtold (2024) aircraft-calibrated climatology (`ZC1 = -3.174`, `ZC2 = 0.8728`).
    KoBechtold2024,
    /// Sharman & Pearson (2017) climatology (`ZC1 = -2.572`, `ZC2 = 0.5087`).
    Sharman2017,
}

/// Model-resolution lognormal fit presets for OpenIFS CY50R1 `DIAG_TURB`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DiagTurbResolution {
    /// Operational TCo1279 fit (`ZEV`, `ZSD`).
    Tco1279,
    /// TCo639 fit (`ZEV`, `ZSD`).
    Tco639,
}

/// Validated, immutable runtime constants for OpenIFS CY50R1 `DIAG_TURB`.
///
/// Defaults match the operational CY50R1 Ko & Bechtold (2024) + TCo1279 configuration.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct UpperLevelEdrConstants {
    /// Lognormal EDR mapping intercept `ZC1` (default `-3.174`).
    pub c1: f64,
    /// Lognormal EDR mapping slope `ZC2` (default `0.8728`).
    pub c2: f64,
    /// Convective GWD TKE-to-EDR coefficient `ZC_EPS` (default `1.0`).
    pub c_eps: f64,
    /// Turbulent dissipation cube-root exponent (`diag_turb.F90:223-224`, default `0.3333`).
    pub diss_exp: f64,
    /// Convective GWD TKE cube-root exponent (`diag_turb.F90:395`, default `0.33333`).
    pub cgwd_exp: f64,
    /// Operational turbulent dissipation CAT scaling factor (default `0.66`).
    pub cat_scale: f64,
    /// Ellrod-1 CAT scaling factor (`diag_turb.F90:290`, default `0.86`).
    pub ellrod_scale: f64,
    /// Upper EDR saturation cap [(m2 s-3)^(1/3)] (default `1.0`).
    pub edr_cap: f64,
    /// 5-element lognormal expected values `[Ellrod1, F3D, MWT3, GWD, TURB]`.
    pub ev: [f64; 5],
    /// 5-element lognormal variance parameters `ZSD` `[Ellrod1, F3D, MWT3, GWD, TURB]`.
    pub sd: [f64; 5],
    /// Maximum capping orography height for MWT scaling \[m\] (default `2750.0`).
    pub orog_max_m: f64,
    /// Minimum subgrid orography standard deviation for MWT activation \[m\] (default `10.0`).
    pub orog_std_min_m: f64,
    /// Minimum convective column heating `ZHEAT` to activate GWD enhancement (default `2.0`).
    pub cgwd_heat_threshold: f64,
    /// Dry-contribution offset subtracted from `ZHEAT` in GWD TKE (default `1.0`).
    pub cgwd_heat_offset: f64,
    /// Maximum GWD `ZTKE` clamp (default `1.0e5`).
    pub cgwd_tke_max: f64,
    /// Richardson number floor in Ellrod-1 damping (`1.0e-6`).
    pub ellrod_ri_floor: f64,
    /// Richardson number damping numerator in Ellrod-1 (`0.5`).
    pub ellrod_ri_num: f64,
    /// Minimum `|del(theta)|` floor in 3D frontogenesis (`1.0e-12`).
    pub f3d_deltheta_min: f64,
    /// Reference pressure for Exner potential temperature conversion \[Pa\] (`1.0e5`).
    pub p_ref_pa: f64,
    /// Severe turbulence quantile-mapping observed std `1.87` (`LLOPT_SEVTURB`).
    pub sev_sigma_obs: f64,
    /// Severe turbulence quantile-mapping model std `0.592241` (`LLOPT_SEVTURB`).
    pub sev_sigma_mod: f64,
    /// Severe turbulence quantile-mapping observed mean `-5.18` (`LLOPT_SEVTURB`).
    pub sev_mu_obs: f64,
    /// Severe turbulence quantile-mapping model mean `-2.93498` (`LLOPT_SEVTURB`).
    pub sev_mu_mod: f64,
}

const TCO1279_EV: [f64; 5] = [-15.4, -16.3, -5.80, -2.4, -3.3];
const TCO1279_SD: [f64; 5] = [1.40, 1.80, 2.50, 0.65, 0.6];
const TCO639_EV: [f64; 5] = [-15.4, -16.3, -6.15, -2.2, -3.3];
const TCO639_SD: [f64; 5] = [1.25, 1.80, 2.50, 0.52, 0.6];

const DEFAULT_UPPER_LEVEL_EDR_CONSTANTS: UpperLevelEdrConstants = UpperLevelEdrConstants {
    c1: -3.174,
    c2: 0.8728,
    c_eps: 1.0,
    diss_exp: 0.3333,
    cgwd_exp: 0.33333,
    cat_scale: 0.66,
    ellrod_scale: 0.86,
    edr_cap: 1.0,
    ev: TCO1279_EV,
    sd: TCO1279_SD,
    orog_max_m: 2750.0,
    orog_std_min_m: 10.0,
    cgwd_heat_threshold: 2.0,
    cgwd_heat_offset: 1.0,
    cgwd_tke_max: 1.0e5,
    ellrod_ri_floor: 1.0e-6,
    ellrod_ri_num: 0.5,
    f3d_deltheta_min: 1.0e-12,
    p_ref_pa: 1.0e5,
    sev_sigma_obs: 1.87,
    sev_sigma_mod: 0.592241,
    sev_mu_obs: -5.18,
    sev_mu_mod: -2.93498,
};

impl Default for UpperLevelEdrConstants {
    #[inline]
    fn default() -> Self {
        DEFAULT_UPPER_LEVEL_EDR_CONSTANTS
    }
}

impl UpperLevelEdrConstants {
    /// Construct a preset bundle from `(climatology, resolution)`.
    #[inline]
    pub const fn from_preset(
        climatology: DiagTurbClimatology,
        resolution: DiagTurbResolution,
    ) -> Self {
        let (c1, c2, diss_exp) = match climatology {
            DiagTurbClimatology::KoBechtold2024 => (-3.174, 0.8728, 0.3333),
            DiagTurbClimatology::Sharman2017 => (-2.572, 0.5087, 0.3333),
        };
        let (ev, sd) = match resolution {
            DiagTurbResolution::Tco1279 => (TCO1279_EV, TCO1279_SD),
            DiagTurbResolution::Tco639 => (TCO639_EV, TCO639_SD),
        };
        Self {
            c1,
            c2,
            diss_exp,
            ev,
            sd,
            ..DEFAULT_UPPER_LEVEL_EDR_CONSTANTS
        }
    }

    /// Derive `(zea, zb)` directly from `c1`, `c2`, `ev`, and `sd` as a single source of truth.
    #[inline]
    pub fn resolve_mapping(&self) -> ([f64; 5], [f64; 5]) {
        let mut zea = [0.0_f64; 5];
        let mut zb = [0.0_f64; 5];
        for i in 0..5 {
            let b = self.c2 / self.sd[i].sqrt();
            let a = self.c1 - b * self.ev[i];
            zb[i] = b;
            zea[i] = a.exp();
        }
        (zea, zb)
    }

    /// Validate all fields and derived mapping factors.
    pub fn validate(&self) -> Result<()> {
        for (name, val) in [
            ("c2", self.c2),
            ("diss_exp", self.diss_exp),
            ("cgwd_exp", self.cgwd_exp),
            ("edr_cap", self.edr_cap),
            ("cgwd_tke_max", self.cgwd_tke_max),
            ("ellrod_ri_floor", self.ellrod_ri_floor),
            ("f3d_deltheta_min", self.f3d_deltheta_min),
            ("p_ref_pa", self.p_ref_pa),
            ("sev_sigma_obs", self.sev_sigma_obs),
            ("sev_sigma_mod", self.sev_sigma_mod),
        ] {
            check_pos(STRUCT_UPPER, name, val)?;
        }
        for (name, val) in [
            ("c_eps", self.c_eps),
            ("cat_scale", self.cat_scale),
            ("ellrod_scale", self.ellrod_scale),
            ("orog_max_m", self.orog_max_m),
            ("orog_std_min_m", self.orog_std_min_m),
            ("cgwd_heat_threshold", self.cgwd_heat_threshold),
            ("cgwd_heat_offset", self.cgwd_heat_offset),
            ("ellrod_ri_num", self.ellrod_ri_num),
        ] {
            check_nonneg(STRUCT_UPPER, name, val)?;
        }
        for (name, val) in [
            ("c1", self.c1),
            ("sev_mu_obs", self.sev_mu_obs),
            ("sev_mu_mod", self.sev_mu_mod),
        ] {
            check_finite(STRUCT_UPPER, name, val)?;
        }
        for (i, (&e, &s)) in self.ev.iter().zip(self.sd.iter()).enumerate() {
            if !e.is_finite() {
                return Err(FullposError::InvalidArgument(format!(
                    "{STRUCT_UPPER}.ev[{i}] must be finite, got {e}"
                )));
            }
            if !s.is_finite() || s <= 0.0 {
                return Err(FullposError::InvalidArgument(format!(
                    "{STRUCT_UPPER}.sd[{i}] must be finite and positive, got {s}"
                )));
            }
        }
        let (zea, zb) = self.resolve_mapping();
        for (i, (&ea, &b)) in zea.iter().zip(zb.iter()).enumerate() {
            if !ea.is_finite() || !b.is_finite() {
                return Err(FullposError::InvalidArgument(format!(
                    "{STRUCT_UPPER} derived mapping[{i}] is non-finite (zea={ea}, zb={b})"
                )));
            }
        }
        Ok(())
    }

    /// Return `true` when every field equals the operational CY50R1 default bit-for-bit.
    #[inline]
    pub fn is_default(&self) -> bool {
        *self == DEFAULT_UPPER_LEVEL_EDR_CONSTANTS
    }
}

/// Optional convective GWD inputs (`LEGWWMS = .TRUE.`) for [`diagnose_upper_level_edr_batch`].
#[derive(Debug, Clone, Copy)]
pub struct UpperConvectiveGwdInput<'a, T> {
    /// Convection type per column (`KTYPE`, convective GWD activates where `k_type == 1`).
    pub k_type: &'a [i32],
    /// 0-based maximum level index for gravity-wave enhancement (`JK <= KLAUNCH`).
    pub k_launch: usize,
    /// 0-based top level index of convective heating integral (`NJKT1 - 1`).
    pub k_heat_top: usize,
    /// 0-based bottom level index of convective heating integral (`NJKT5 - 1`).
    pub k_heat_bot: usize,
    /// Convective temperature tendency `PTEND_T` [K s-1], shape `(nlev, ncol)`.
    pub tend_t: &'a [T],
    /// Half-level pressure `PAPH` \[Pa\], shape `(nlev + 1, ncol)`.
    pub paph: &'a [T],
}

/// Low-level wind magnitude source for 3D frontogenesis mountain-wave turbulence (`LLCOMP_F3D`).
#[derive(Debug, Clone, Copy)]
pub enum LowLevelWindInput<'a, T> {
    /// Compute `max(|V(k_950)|, |V(k_850)|)` directly from 3D `u, v` at the two 0-based indices.
    Levels {
        /// 0-based 950 hPa level index (`NJKT4 - 1`).
        k_950: usize,
        /// 0-based 850 hPa level index (`NJKT3 - 1`).
        k_850: usize,
    },
    /// Pre-supplied 2D low-level maximum wind speed [m s-1], shape `(ncol,)`.
    UvLow(&'a [T]),
}

/// Gradient and state fields required when `compute_ellrod` or `f3d` is enabled.
#[derive(Debug, Clone, Copy)]
pub struct UpperGradKinematicsInput<'a, T> {
    /// Air temperature `PT` \[K\], shape `(nlev, ncol)`.
    pub t: &'a [T],
    /// Full-level pressure `PAP` \[Pa\], shape `(nlev, ncol)`.
    pub p: &'a [T],
    /// Full-level geopotential `PGEO` [m2 s-2], shape `(nlev, ncol)`.
    pub geom: &'a [T],
    /// Zonal wind gradient `PUDX` [s-1], shape `(nlev, ncol)`.
    pub dudx: &'a [T],
    /// Meridional gradient of zonal wind / zonal gradient of meridional wind `PVDX` [s-1], shape `(nlev, ncol)`.
    pub dvdx: &'a [T],
    /// Relative vorticity `PVOR` [s-1], shape `(nlev, ncol)`.
    pub vor: &'a [T],
    /// Horizontal divergence `PDIV` [s-1], shape `(nlev, ncol)`.
    pub div: &'a [T],
}

/// Optional 3D frontogenesis mountain-wave inputs (`LLCOMP_F3D`) for [`diagnose_upper_level_edr_batch`].
#[derive(Debug, Clone, Copy)]
pub struct UpperF3dInput<'a, T> {
    /// Zonal temperature gradient `PTDX` [K m-1], shape `(nlev, ncol)`.
    pub dtdx: &'a [T],
    /// Meridional temperature gradient `PTDY` [K m-1], shape `(nlev, ncol)`.
    pub dtdy: &'a [T],
    /// Surface orography height `POROG` \[m\], shape `(ncol,)`.
    pub orog: &'a [T],
    /// Subgrid orography standard deviation `POROGSTD` \[m\], shape `(ncol,)`.
    pub orog_std: &'a [T],
    /// Low-level wind speed specification (`k_950`/`k_850` or `uv_low`).
    pub low_wind: LowLevelWindInput<'a, T>,
}

/// Batch output for OpenIFS CY50R1 `DIAG_TURB`.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct UpperLevelEdrBatch<T> {
    /// Clear-air turbulence EDR `PEDRP(:,:,1)` [(m2 s-3)^(1/3)], shape `(nlev, ncol)`.
    pub edr_cat: Vec<T>,
    /// Mountain-wave / secondary turbulence EDR `PEDRP(:,:,2)` [(m2 s-3)^(1/3)], shape `(nlev, ncol)`.
    pub edr_mwt: Vec<T>,
    /// Optional Ellrod-1 index `shear * deformation` [s-2] when `compute_ellrod=true`, shape `(nlev, ncol)`.
    pub ellrod1: Option<Vec<T>>,
    /// Optional Ellrod-1 Ri-damped EDR (`diag_turb.F90:290`) when `compute_ellrod=true`, shape `(nlev, ncol)`.
    pub edr_ellrod: Option<Vec<T>>,
    /// Optional `|F3D|` [K m-1 s-1] when `f3d` is provided, shape `(nlev, ncol)`.
    pub f3d_abs: Option<Vec<T>>,
}

#[inline(always)]
fn pow_checked(base: f64, exp: f64, require_nonneg: bool) -> f64 {
    if !base.is_finite() || (require_nonneg && base < 0.0) {
        f64::NAN
    } else if base == 0.0 {
        0.0
    } else {
        let out = base.powf(exp);
        if out.is_finite() {
            out
        } else {
            f64::NAN
        }
    }
}

#[inline(always)]
fn clamp_cap_strict(val: f64, cap: f64) -> f64 {
    if val.is_finite() {
        val.min(cap)
    } else {
        f64::NAN
    }
}

#[inline(always)]
fn potential_temperature_strict(t: f64, p: f64, p_ref: f64, rkappa: f64) -> f64 {
    if !p.is_finite() || p <= 0.0 || !t.is_finite() {
        f64::NAN
    } else {
        let th = t * (p_ref / p).powf(rkappa);
        if th.is_finite() {
            th
        } else {
            f64::NAN
        }
    }
}

/// Diagnose OpenIFS CY50R1 `DIAG_TURB` upper-level CAT/MWT EDR over generic `T: FullposFloat`
/// storage (using `f64` internal arithmetic per grid point).
#[allow(clippy::too_many_arguments)]
pub fn diagnose_upper_level_edr_batch<T: FullposFloat>(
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
    verify_nlev_min("diagnose_upper_level_edr_batch", nlev, 1)?;
    if k_top >= nlev {
        return Err(FullposError::InvalidArgument(format!(
            "k_top={k_top} must be < nlev={nlev}"
        )));
    }
    let cfg = edr_constants.copied().unwrap_or_default();
    cfg.validate()?;
    let tc = thermo_constants.copied().unwrap_or_default();
    tc.validate()?;

    let n_total = nlev * ncol;
    verify_all_lens(
        &[
            ("u", u),
            ("v", v),
            ("tend_udif", tend_udif),
            ("tend_vdif", tend_vdif),
            ("tenogw_u", tenogw_u),
            ("tenogw_v", tenogw_v),
            ("disscu", disscu),
        ],
        n_total,
    )?;

    if compute_ellrod || f3d.is_some() {
        let g_in = grad.ok_or_else(|| {
            FullposError::InvalidArgument(
                "grad (t, p, geom, dudx, dvdx, vor, div) is required when compute_ellrod or f3d is enabled"
                    .to_string(),
            )
        })?;
        verify_all_lens(
            &[
                ("t", g_in.t),
                ("p", g_in.p),
                ("geom", g_in.geom),
                ("dudx", g_in.dudx),
                ("dvdx", g_in.dvdx),
                ("vor", g_in.vor),
                ("div", g_in.div),
            ],
            n_total,
        )?;
    }
    if let Some(ri_s) = ri {
        verify_len("ri", ri_s, n_total)?;
    }
    if let Some(f3d_in) = f3d {
        verify_all_lens(&[("dtdx", f3d_in.dtdx), ("dtdy", f3d_in.dtdy)], n_total)?;
        verify_len("orog", f3d_in.orog, ncol)?;
        verify_len("orog_std", f3d_in.orog_std, ncol)?;
        match f3d_in.low_wind {
            LowLevelWindInput::Levels { k_950, k_850 } => {
                if k_950 >= nlev || k_850 >= nlev {
                    return Err(FullposError::InvalidArgument(format!(
                        "k_950={k_950} and k_850={k_850} must be < nlev={nlev}"
                    )));
                }
            }
            LowLevelWindInput::UvLow(uvl) => {
                verify_len("uv_low", uvl, ncol)?;
            }
        }
    }
    if let Some(g) = gwd {
        if g.k_launch >= nlev {
            return Err(FullposError::InvalidArgument(format!(
                "k_launch={} must be < nlev={nlev}",
                g.k_launch
            )));
        }
        if g.k_heat_top > g.k_heat_bot || g.k_heat_bot >= nlev {
            return Err(FullposError::InvalidArgument(format!(
                "invalid convective heating range [{}..={}] for nlev={nlev}",
                g.k_heat_top, g.k_heat_bot
            )));
        }
        verify_len("k_type", g.k_type, ncol)?;
        verify_len("tend_t", g.tend_t, n_total)?;
        verify_len("paph", g.paph, (nlev + 1) * ncol)?;
    }

    let mut edr_cat = vec![T::ZERO; n_total];
    let mut edr_mwt = vec![T::ZERO; n_total];
    let mut ellrod1 = compute_ellrod.then(|| vec![T::ZERO; n_total]);
    let mut edr_ellrod = compute_ellrod.then(|| vec![T::ZERO; n_total]);
    let mut f3d_abs = f3d.map(|_| vec![T::ZERO; n_total]);

    if ncol == 0 {
        return Ok(UpperLevelEdrBatch {
            edr_cat,
            edr_mwt,
            ellrod1,
            edr_ellrod,
            f3d_abs,
        });
    }

    let (zea, zb) = cfg.resolve_mapping();
    let g_grav = tc.g;
    let rkappa = tc.rkappa();
    let cp_over_g = tc.cp_dry / tc.g;

    struct UpperEdrTile<'a, T> {
        edr_cat: ColTileMut<'a, T>,
        edr_mwt: ColTileMut<'a, T>,
        ellrod1: Option<ColTileMut<'a, T>>,
        edr_ellrod: Option<ColTileMut<'a, T>>,
        f3d_abs: Option<ColTileMut<'a, T>>,
    }

    let (par, tile_cols) = adaptive_tile_plan(ncol, n_total);
    let mut it_cat = split_col_tiles(&mut edr_cat, nlev, ncol, tile_cols)?.into_iter();
    let mut it_mwt = split_col_tiles(&mut edr_mwt, nlev, ncol, tile_cols)?.into_iter();
    let mut it_el1 =
        split_opt_col_tiles(ellrod1.as_deref_mut(), nlev, ncol, tile_cols)?.into_iter();
    let mut it_edr_el =
        split_opt_col_tiles(edr_ellrod.as_deref_mut(), nlev, ncol, tile_cols)?.into_iter();
    let mut it_f3d =
        split_opt_col_tiles(f3d_abs.as_deref_mut(), nlev, ncol, tile_cols)?.into_iter();

    let mut tiles = Vec::with_capacity(ncol.div_ceil(tile_cols));
    while let (Some(edr_cat), Some(edr_mwt), Some(ellrod1), Some(edr_ellrod), Some(f3d_abs)) = (
        it_cat.next(),
        it_mwt.next(),
        it_el1.next(),
        it_edr_el.next(),
        it_f3d.next(),
    ) {
        tiles.push(UpperEdrTile {
            edr_cat,
            edr_mwt,
            ellrod1,
            edr_ellrod,
            f3d_abs,
        });
    }

    let run_tile = |mut tile: UpperEdrTile<'_, T>| -> Result<()> {
        let start = tile.edr_cat.col_start();
        let tile_w = tile.edr_cat.width();
        if compute_ellrod || f3d.is_some() {
            if let Some(g_in) = grad {
                validate_top_down_tile(
                    "diagnose_upper_level_edr_batch",
                    ncol,
                    start,
                    tile_w,
                    &[
                        TopDownOrderField {
                            name: "p",
                            slice: g_in.p,
                            nlev,
                            order: VerticalOrder::Pressure,
                        },
                        TopDownOrderField {
                            name: "geom",
                            slice: g_in.geom,
                            nlev,
                            order: VerticalOrder::Geopotential,
                        },
                    ],
                )?;
            }
        }
        if let Some(g_in) = gwd {
            validate_top_down_tile(
                "diagnose_upper_level_edr_batch",
                ncol,
                start,
                tile_w,
                &[TopDownOrderField {
                    name: "paph",
                    slice: g_in.paph,
                    nlev: nlev + 1,
                    order: VerticalOrder::HalfLevelPressure,
                }],
            )?;
        }

        // 1. Precompute column-wise convective heating ZHEAT when LEGWWMS is active.
        let mut zheat = [0.0_f64; STREAM_TILE_COLS];
        if let Some(g_in) = gwd {
            for k in (g_in.k_heat_top..=g_in.k_heat_bot).rev() {
                let row = k * ncol;
                let row1 = (k + 1) * ncol;
                for (lj, heat_val) in zheat[..tile_w].iter_mut().enumerate() {
                    let j = start + lj;
                    if g_in.k_type[j] == 1 {
                        let p1 = g_in.paph[row1 + j].to_f64();
                        let p0 = g_in.paph[row + j].to_f64();
                        let tt = g_in.tend_t[row + j].to_f64();
                        if !p1.is_finite() || !p0.is_finite() || !tt.is_finite() {
                            *heat_val = f64::NAN;
                        } else if !heat_val.is_nan() {
                            *heat_val += tt * (p1 - p0) * cp_over_g;
                        }
                    }
                }
            }
        }

        // 2. Precompute ZSMW and upper-boundary ZTHETA when LLCOMP_ELLR or LLCOMP_F3D is active.
        let mut zsmw = [0.0_f64; STREAM_TILE_COLS];
        if let Some(f3d_in) = f3d {
            for (lj, smw_slot) in zsmw[..tile_w].iter_mut().enumerate() {
                let j = start + lj;
                let orog_j = f3d_in.orog[j].to_f64();
                let ostd_j = f3d_in.orog_std[j].to_f64();
                let uv_max = match f3d_in.low_wind {
                    LowLevelWindInput::Levels { k_950, k_850 } => {
                        let idx950 = k_950 * ncol + j;
                        let idx850 = k_850 * ncol + j;
                        let u9 = u[idx950].to_f64();
                        let v9 = v[idx950].to_f64();
                        let u8 = u[idx850].to_f64();
                        let v8 = v[idx850].to_f64();
                        if !u9.is_finite() || !v9.is_finite() || !u8.is_finite() || !v8.is_finite()
                        {
                            f64::NAN
                        } else {
                            u9.hypot(v9).max(u8.hypot(v8))
                        }
                    }
                    LowLevelWindInput::UvLow(uvl) => {
                        let val = uvl[j].to_f64();
                        if !val.is_finite() {
                            f64::NAN
                        } else {
                            val.max(0.0)
                        }
                    }
                };
                if !orog_j.is_finite() || !ostd_j.is_finite() || !uv_max.is_finite() {
                    *smw_slot = f64::NAN;
                } else if ostd_j < cfg.orog_std_min_m {
                    *smw_slot = 0.0;
                } else {
                    let smw = uv_max * orog_j.clamp(0.0, cfg.orog_max_m);
                    *smw_slot = if smw.is_finite() { smw } else { f64::NAN };
                }
            }
        }

        let k_grad_start = k_top.max(1);
        let mut theta_prev = [0.0_f64; STREAM_TILE_COLS];
        if let Some(g_in) = grad {
            if k_grad_start < nlev {
                let init_row = (k_grad_start - 1) * ncol;
                for (lj, th_slot) in theta_prev[..tile_w].iter_mut().enumerate() {
                    let idx = init_row + start + lj;
                    *th_slot = potential_temperature_strict(
                        g_in.t[idx].to_f64(),
                        g_in.p[idx].to_f64(),
                        cfg.p_ref_pa,
                        rkappa,
                    );
                }
            }
        }

        // 3. Top-down level sweep across k_top..nlev (maintaining theta_prev cleanly).
        for k in k_top..nlev {
            let row = k * ncol;
            let cat_row = tile.edr_cat.level_mut(k);
            let mwt_row = tile.edr_mwt.level_mut(k);
            let mut el1_row = tile.ellrod1.as_mut().map(|t| t.level_mut(k));
            let mut eel_row = tile.edr_ellrod.as_mut().map(|t| t.level_mut(k));
            let mut f3d_row = tile.f3d_abs.as_mut().map(|t| t.level_mut(k));

            for lj in 0..tile_w {
                let j = start + lj;
                let idx = row + j;

                let uk = u[idx].to_f64();
                let vk = v[idx].to_f64();
                let tud = tend_udif[idx].to_f64();
                let tvd = tend_vdif[idx].to_f64();
                let ugw = tenogw_u[idx].to_f64();
                let vgw = tenogw_v[idx].to_f64();
                let dcu = disscu[idx].to_f64();

                let mut cat = if !uk.is_finite()
                    || !vk.is_finite()
                    || !tud.is_finite()
                    || !tvd.is_finite()
                    || !ugw.is_finite()
                    || !vgw.is_finite()
                    || !dcu.is_finite()
                {
                    f64::NAN
                } else {
                    let t_diff = (uk * tud + vk * tvd).abs();
                    let t_gw = (uk * ugw + vk * vgw).abs();
                    let ztdiss = pow_checked(t_diff, cfg.diss_exp, false)
                        + pow_checked(t_gw, cfg.diss_exp, false)
                        + dcu;
                    let mapped = pow_checked(ztdiss, zb[4], true);
                    let capped = clamp_cap_strict(zea[4] * mapped, cfg.edr_cap);
                    let res = cfg.cat_scale * capped;
                    if res.is_finite() {
                        res
                    } else {
                        f64::NAN
                    }
                };
                // An undefined `cat` (non-finite inputs) must not leave a defined zero `mwt`.
                let mut mwt = if cat.is_nan() { f64::NAN } else { 0.0_f64 };

                if let Some(g_in) = grad {
                    if k >= k_grad_start {
                        let ik = k - 1;
                        let idx_ik = ik * ncol + j;
                        let g_ik = g_in.geom[idx_ik].to_f64();
                        let g_k = g_in.geom[idx].to_f64();
                        let u_ik = u[idx_ik].to_f64();
                        let v_ik = v[idx_ik].to_f64();
                        let dudx_k = g_in.dudx[idx].to_f64();
                        let dvdx_k = g_in.dvdx[idx].to_f64();
                        let vor_k = g_in.vor[idx].to_f64();
                        let div_k = g_in.div[idx].to_f64();
                        let pk = g_in.p[idx].to_f64();
                        let tk = g_in.t[idx].to_f64();

                        let zdz = if !g_ik.is_finite() || !g_k.is_finite() || g_ik == g_k {
                            f64::NAN
                        } else {
                            g_grav / (g_ik - g_k)
                        };
                        let dudz = (u_ik - uk) * zdz;
                        let dvdz = (v_ik - vk) * zdz;
                        let dudy = dvdx_k - vor_k;
                        let dvdy = div_k - dudx_k;

                        let theta_cur = potential_temperature_strict(tk, pk, cfg.p_ref_pa, rkappa);
                        let dthetadz = (theta_prev[lj] - theta_cur) * zdz;
                        theta_prev[lj] = theta_cur;

                        if compute_ellrod {
                            let shr = (dudz * dudz + dvdz * dvdz).sqrt();
                            let def = ((dvdx_k + dudy) * (dvdx_k + dudy)
                                + (dudx_k - dvdy) * (dudx_k - dvdy))
                                .sqrt();
                            let el1 = shr * def;
                            let el1_out = if el1.is_finite() { el1 } else { f64::NAN };
                            let mapped_el = pow_checked(el1_out, zb[0], false);
                            let zel1 = zea[0] * mapped_el;
                            let ri_damp = match ri {
                                Some(ri_s) => {
                                    let rv = ri_s[idx].to_f64();
                                    if !rv.is_finite() {
                                        f64::NAN
                                    } else {
                                        clamp_cap_strict(
                                            cfg.ellrod_ri_num / rv.max(cfg.ellrod_ri_floor),
                                            1.0,
                                        )
                                    }
                                }
                                None => 1.0,
                            };
                            let v_el = cfg.ellrod_scale * zel1 * ri_damp;
                            let edr_el = if v_el.is_finite() { v_el } else { f64::NAN };
                            if let Some(ref mut r_e1) = el1_row {
                                r_e1[lj] = T::from_f64(el1_out);
                            }
                            if let Some(ref mut r_eel) = eel_row {
                                r_eel[lj] = T::from_f64(edr_el);
                            }
                            // Unmodified CY50R1 `diag_turb.F90:291` sets PEDRP(:,2) = MIN(PEDRP(:,1), edr_cap).
                            mwt = clamp_cap_strict(cat, cfg.edr_cap);
                        }

                        if let Some(f3d_in) = f3d {
                            let dtdx_raw = f3d_in.dtdx[idx].to_f64();
                            let dtdy_raw = f3d_in.dtdy[idx].to_f64();
                            let f3_val = if !pk.is_finite()
                                || pk <= 0.0
                                || !dtdx_raw.is_finite()
                                || !dtdy_raw.is_finite()
                                || !dthetadz.is_finite()
                                || !dudx_k.is_finite()
                                || !dvdx_k.is_finite()
                                || !dudy.is_finite()
                                || !dvdy.is_finite()
                                || !dudz.is_finite()
                                || !dvdz.is_finite()
                                || !div_k.is_finite()
                            {
                                f64::NAN
                            } else {
                                let exn = (cfg.p_ref_pa / pk).powf(rkappa);
                                let dtdx = dtdx_raw * exn;
                                let dtdy = dtdy_raw * exn;
                                let dwdz = -div_k;
                                let del_th =
                                    (dtdx * dtdx + dtdy * dtdy + dthetadz * dthetadz).sqrt();
                                if !del_th.is_finite() {
                                    f64::NAN
                                } else if del_th < cfg.f3d_deltheta_min {
                                    0.0
                                } else {
                                    let num = -dtdx * (dtdx * dudx_k + dtdy * dvdx_k)
                                        - dtdy * (dtdx * dudy + dtdy * dvdy)
                                        - dthetadz * (dtdx * dudz + dtdy * dvdz + dthetadz * dwdz);
                                    let res = (num / del_th).abs();
                                    if res.is_finite() {
                                        res
                                    } else {
                                        f64::NAN
                                    }
                                }
                            };
                            if let Some(ref mut rf) = f3d_row {
                                rf[lj] = T::from_f64(f3_val);
                            }
                            let smw = zsmw[lj];
                            mwt = if !f3_val.is_finite() || !smw.is_finite() {
                                f64::NAN
                            } else {
                                let pw = pow_checked(f3_val * smw, zb[2], false);
                                clamp_cap_strict(zea[2] * pw, cfg.edr_cap)
                            };
                        }
                    } else if compute_ellrod {
                        // k == 0 when k_top == 0: `diag_turb.F90:291` still clamps PEDRP(JL,JK,1).
                        mwt = clamp_cap_strict(cat, cfg.edr_cap);
                    }
                }

                // 4. Convective gravity wave drag enhancement (`LEGWWMS`).
                if let Some(g_in) = gwd {
                    if k < nlev - 1 && k <= g_in.k_launch {
                        let heat_val = zheat[lj];
                        if !heat_val.is_finite() {
                            cat = f64::NAN;
                            mwt = f64::NAN;
                        } else if heat_val > cfg.cgwd_heat_threshold {
                            if !uk.is_finite()
                                || !vk.is_finite()
                                || !ugw.is_finite()
                                || !vgw.is_finite()
                            {
                                cat = f64::NAN;
                                mwt = f64::NAN;
                            } else {
                                let ztke = clamp_cap_strict(
                                    (ugw * uk + vgw * vk).abs()
                                        * (heat_val - cfg.cgwd_heat_offset).max(0.0),
                                    cfg.cgwd_tke_max,
                                );
                                let inner = pow_checked(cfg.c_eps * ztke, cfg.cgwd_exp, false);
                                let outer = pow_checked(inner, zb[3], false);
                                let zcgwd = zea[3] * outer;
                                if !zcgwd.is_finite() {
                                    cat = f64::NAN;
                                    mwt = f64::NAN;
                                } else {
                                    cat = clamp_cap_strict(cat + zcgwd, cfg.edr_cap);
                                    mwt = clamp_cap_strict(mwt + zcgwd, cfg.edr_cap);
                                }
                            }
                        }
                    }
                }

                // 5. Optional Ko (2024) medium-to-severe quantile mapping (`LLOPT_SEVTURB`).
                if severe_turb_opt && cat.is_finite() && cat > 0.0 {
                    let slope = cfg.sev_sigma_obs / cfg.sev_sigma_mod;
                    let arg = slope * cat.ln() + cfg.sev_mu_obs - slope * cfg.sev_mu_mod;
                    let mapped = arg.exp();
                    cat = if mapped.is_finite() { mapped } else { f64::NAN };
                }

                cat_row[lj] = T::from_f64(cat);
                mwt_row[lj] = T::from_f64(mwt);
            }
        }
        Ok(())
    };
    fullpos_core::streaming::try_par_for_each_vec(tiles, par, run_tile)?;

    Ok(UpperLevelEdrBatch {
        edr_cat,
        edr_mwt,
        ellrod1,
        edr_ellrod,
        f3d_abs,
    })
}

/// Diagnose OpenIFS CY50R1 `DIAG_TURB` upper-level CAT/MWT EDR in pure `f64`.
#[allow(clippy::too_many_arguments)]
pub fn diagnose_upper_level_edr_batch_f64(
    u: &[f64],
    v: &[f64],
    tend_udif: &[f64],
    tend_vdif: &[f64],
    tenogw_u: &[f64],
    tenogw_v: &[f64],
    disscu: &[f64],
    nlev: usize,
    ncol: usize,
    k_top: usize,
    compute_ellrod: bool,
    severe_turb_opt: bool,
    grad: Option<&UpperGradKinematicsInput<'_, f64>>,
    ri: Option<&[f64]>,
    f3d: Option<&UpperF3dInput<'_, f64>>,
    gwd: Option<&UpperConvectiveGwdInput<'_, f64>>,
    thermo_constants: Option<&ThermodynamicConstants>,
    edr_constants: Option<&UpperLevelEdrConstants>,
) -> Result<UpperLevelEdrBatch<f64>> {
    diagnose_upper_level_edr_batch(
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

// ---------------------------------------------------------------------------
// Part B: 3-Layer `SUEDRD` / `TYPES_FPCAT` Multi-Level EDR Calibration
// ---------------------------------------------------------------------------

/// Lognormal calibration curve `TYPE_FPCAT` across `[HIGH, MEDIUM, LOW]` layers.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CatIndexCurve {
    /// Log-log intercept `ZDEL(1:3)` for `[HIGH, MEDIUM, LOW]`.
    pub delta: [f64; 3],
    /// Power-law exponent `ZRAT(1:3)` for `[HIGH, MEDIUM, LOW]`.
    pub ratio: [f64; 3],
    /// Inclusion flags `LCOMB(1:3)` for `[HIGH, MEDIUM, LOW]`.
    pub combine: [bool; 3],
    /// Whether this index converts into EDR units when post-processed (`LCONVEDR`).
    pub convert_edr: bool,
}

impl CatIndexCurve {
    /// Validate that `exp(delta[l])` is finite and `ratio[l]` is finite non-negative.
    pub fn validate(&self, name: &str) -> Result<()> {
        for l in 0..3 {
            let d = self.delta[l];
            if !d.is_finite() || !d.exp().is_finite() {
                return Err(FullposError::InvalidArgument(format!(
                    "{STRUCT_MULTI}.{name}.delta[{l}] must be finite with finite exp(delta), got {d}"
                )));
            }
            let r = self.ratio[l];
            if !r.is_finite() || r < 0.0 {
                return Err(FullposError::InvalidArgument(format!(
                    "{STRUCT_MULTI}.{name}.ratio[{l}] must be finite and non-negative, got {r}"
                )));
            }
        }
        Ok(())
    }

    #[inline]
    pub(crate) fn exp_delta(&self) -> [f64; 3] {
        [
            self.delta[0].exp(),
            self.delta[1].exp(),
            self.delta[2].exp(),
        ]
    }
}

/// Validated runtime constants for OpenIFS CY50R1 `SUEDRD` / `TYPES_FPCAT`
/// 3-layer (`HIGH` / `MEDIUM` / `LOW`) multi-level EDR calibration.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MultiLayerEdrConstants {
    /// Top pressure of `HIGH` layer `PPRESH` \[Pa\] (default `7170.0`).
    pub p_high_top_pa: f64,
    /// Transition center `HIGH -> MEDIUM` `PPRESM` \[Pa\] (default `46569.0`).
    pub p_high_med_pa: f64,
    /// Transition center `MEDIUM -> LOW` `PPRESL` \[Pa\] (default `69686.0`).
    pub p_med_low_pa: f64,
    /// Pressure transition band width `PPDELTA` \[Pa\] (default `5000.0`).
    pub p_delta_pa: f64,
    /// Maximum height for low-level height-level EDR `PHLLX` \[m\] (default `3010.0`).
    ///
    /// Configuration/metadata field carried from `TYPES_FPCAT` / `ALL_FPCAT_TYPES`;
    /// `diagnose_multilayer_edr` operates directly on precomputed CAT indices over pressure levels.
    pub max_low_height_m: f64,
    /// Brunt–Väisälä squared threshold `PPTHLDBVF` (default `1.0e-4`).
    ///
    /// Configuration/metadata field carried from `TYPES_FPCAT` / `ALL_FPCAT_TYPES`;
    /// `diagnose_multilayer_edr` operates directly on precomputed CAT indices over pressure levels.
    pub bvf_threshold: f64,
    /// Richardson threshold `PPTHLDRI` (default `1.0e-3`).
    ///
    /// Configuration/metadata field carried from `TYPES_FPCAT` / `ALL_FPCAT_TYPES`;
    /// `diagnose_multilayer_edr` operates directly on precomputed CAT indices over pressure levels.
    pub ri_threshold: f64,
    /// Global EDR conversion switch `LCONVEDRALL` (default `true`).
    pub convert_edr_all: bool,
    /// `Def/Ri` (`DFR`) index curve.
    pub dfr: CatIndexCurve,
    /// Subgrid `EDR` index curve.
    pub edr: CatIndexCurve,
    /// Subgrid `TKE` index curve.
    pub tke: CatIndexCurve,
    /// Thermal-wind `1/RITW` (`INVRITW`) index curve.
    pub invritw: CatIndexCurve,
    /// Vertical velocity squared `SQVV` (`VVSQ`) index curve.
    pub vvsq: CatIndexCurve,
    /// Wind speed `FF` (`WND`) index curve.
    pub wnd: CatIndexCurve,
    /// Dutton index `DUT` curve.
    pub dut: CatIndexCurve,
    /// Combined diagnostic `EDRDC` conversion curve.
    pub edrdc: CatIndexCurve,
}

const DEFAULT_MULTILAYER_EDR_CONSTANTS: MultiLayerEdrConstants = MultiLayerEdrConstants {
    p_high_top_pa: 7170.0,
    p_high_med_pa: 46569.0,
    p_med_low_pa: 69686.0,
    p_delta_pa: 5000.0,
    max_low_height_m: 3010.0,
    bvf_threshold: 1.0e-4,
    ri_threshold: 1.0e-3,
    convert_edr_all: true,
    dfr: CatIndexCurve {
        delta: [2.35163717253, 2.23517296052, 1.00094636815],
        ratio: [0.223277549752, 0.213033895181, 0.157519690395],
        combine: [true, false, false],
        convert_edr: false,
    },
    edr: CatIndexCurve {
        delta: [-0.475573069676, -0.305349522203, -0.794018002766],
        ratio: [0.116116504969, 0.122061332051, 0.143149857397],
        combine: [false, false, true],
        convert_edr: false,
    },
    tke: CatIndexCurve {
        delta: [-1.03487570956, -1.05311036477, -1.45280290972],
        ratio: [0.131655726795, 0.106064342474, 0.292271551348],
        combine: [true, true, true],
        convert_edr: false,
    },
    invritw: CatIndexCurve {
        delta: [-1.60996064358, -1.65123315647, -1.83605932933],
        ratio: [0.342009871582, 0.288248526425, 0.148823807769],
        combine: [true, false, false],
        convert_edr: false,
    },
    vvsq: CatIndexCurve {
        delta: [-1.33091926488, -1.4719180236, -1.37426201147],
        ratio: [0.236510730915, 0.251288250253, 0.207641539387],
        combine: [true, true, false],
        convert_edr: false,
    },
    wnd: CatIndexCurve {
        delta: [-6.37740258318, -5.33099570917, -4.16707385062],
        ratio: [1.19963148918, 1.10378909, 0.904855366681],
        combine: [false, false, true],
        convert_edr: false,
    },
    dut: CatIndexCurve {
        delta: [-4.25109589636, -3.8060204266, -2.83877204459],
        ratio: [0.593663634293, 0.538202071898, 0.202734000606],
        combine: [true, false, false],
        convert_edr: false,
    },
    edrdc: CatIndexCurve {
        delta: [1.43351368634, 0.955070867915, 1.39415096046],
        ratio: [1.80310818439, 1.60048290663, 1.56254898122],
        combine: [false, false, false],
        convert_edr: true,
    },
};

impl Default for MultiLayerEdrConstants {
    #[inline]
    fn default() -> Self {
        DEFAULT_MULTILAYER_EDR_CONSTANTS
    }
}

impl MultiLayerEdrConstants {
    /// Validate pressure ordering, transition widths, thresholds, and all 8 `SUEDRD` curves.
    pub fn validate(&self) -> Result<()> {
        check_pos(STRUCT_MULTI, "p_high_top_pa", self.p_high_top_pa)?;
        check_pos(STRUCT_MULTI, "p_high_med_pa", self.p_high_med_pa)?;
        check_pos(STRUCT_MULTI, "p_med_low_pa", self.p_med_low_pa)?;
        check_nonneg(STRUCT_MULTI, "p_delta_pa", self.p_delta_pa)?;
        check_pos(STRUCT_MULTI, "max_low_height_m", self.max_low_height_m)?;
        check_pos(STRUCT_MULTI, "bvf_threshold", self.bvf_threshold)?;
        check_pos(STRUCT_MULTI, "ri_threshold", self.ri_threshold)?;

        if !(self.p_high_top_pa < self.p_high_med_pa && self.p_high_med_pa < self.p_med_low_pa) {
            return Err(FullposError::InvalidArgument(format!(
                "{STRUCT_MULTI} requires 0 < p_high_top_pa < p_high_med_pa < p_med_low_pa, got ({}, {}, {})",
                self.p_high_top_pa, self.p_high_med_pa, self.p_med_low_pa
            )));
        }
        if self.p_high_med_pa - self.p_high_top_pa < 0.5 * self.p_delta_pa {
            return Err(FullposError::InvalidArgument(format!(
                "{STRUCT_MULTI} requires p_high_med_pa - p_high_top_pa >= 0.5 * p_delta_pa"
            )));
        }
        if self.p_med_low_pa - self.p_high_med_pa < self.p_delta_pa {
            return Err(FullposError::InvalidArgument(format!(
                "{STRUCT_MULTI} requires p_med_low_pa - p_high_med_pa >= p_delta_pa"
            )));
        }

        for (name, curve) in [
            ("dfr", &self.dfr),
            ("edr", &self.edr),
            ("tke", &self.tke),
            ("invritw", &self.invritw),
            ("vvsq", &self.vvsq),
            ("wnd", &self.wnd),
            ("dut", &self.dut),
            ("edrdc", &self.edrdc),
        ] {
            curve.validate(name)?;
        }
        Ok(())
    }

    /// Return `true` when every field equals the `SUEDRD` default bit-for-bit.
    #[inline]
    pub fn is_default(&self) -> bool {
        *self == DEFAULT_MULTILAYER_EDR_CONSTANTS
    }
}

/// Pressure level layout for [`diagnose_multilayer_edr_batch_f64`] and [`convert_cat_index_batch_f64`].
/// Pressure specification for [`diagnose_multilayer_edr_batch`] and [`convert_cat_index_batch`].
#[derive(Debug, Clone, Copy)]
pub enum PressureLevels<'a, T> {
    /// Uniform 1D pressure profile \[Pa\], shape `(nlev,)`.
    Uniform1D(&'a [T]),
    /// Full 2D pressure field \[Pa\], shape `(nlev, ncol)`.
    Full2D(&'a [T]),
}

impl<'a, T: FullposFloat> PressureLevels<'a, T> {
    fn verify(&self, nlev: usize, ncol: usize) -> Result<()> {
        match *self {
            Self::Uniform1D(p) => verify_len("pressure", p, nlev),
            Self::Full2D(p) => verify_len("pressure", p, nlev * ncol),
        }
    }

    #[inline(always)]
    fn at(&self, k: usize, j: usize, ncol: usize) -> f64 {
        match *self {
            Self::Uniform1D(p) => p[k].to_f64(),
            Self::Full2D(p) => p[k * ncol + j].to_f64(),
        }
    }
}

/// Optional CAT index inputs for [`diagnose_multilayer_edr_batch`].
#[derive(Debug, Clone, Copy, Default)]
pub struct MultiLayerCatIndices<'a, T> {
    /// `Def/Ri` (`DFR`), shape `(nlev, ncol)`.
    pub dfr: Option<&'a [T]>,
    /// Subgrid `EDR`, shape `(nlev, ncol)`.
    pub edr: Option<&'a [T]>,
    /// Subgrid `TKE`, shape `(nlev, ncol)`.
    pub tke: Option<&'a [T]>,
    /// Thermal-wind `1/RITW` (`INVRITW`), shape `(nlev, ncol)`.
    pub invritw: Option<&'a [T]>,
    /// Vertical velocity squared `SQVV` (`VVSQ`), shape `(nlev, ncol)`.
    pub vvsq: Option<&'a [T]>,
    /// Wind speed `FF` (`WND`), shape `(nlev, ncol)`.
    pub wnd: Option<&'a [T]>,
    /// Dutton index `DUT`, shape `(nlev, ncol)`.
    pub dut: Option<&'a [T]>,
}

/// Batch output for OpenIFS CY50R1 `SUEDRD` / `TYPES_FPCAT` multi-layer EDR calibration.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct MultiLayerEdrBatch<T> {
    /// Blended 3-layer diagnostic EDR `EDRDC` [(m2 s-3)^(1/3)], shape `(nlev, ncol)`.
    pub edrdc: Vec<T>,
    /// Column maximum of `EDRDC` over levels with `w_high > 0` (`EDRDCH`), shape `(ncol,)`.
    pub edrdc_high: Vec<T>,
    /// Column maximum of `EDRDC` over levels with `w_medium > 0` (`EDRDCM`), shape `(ncol,)`.
    pub edrdc_medium: Vec<T>,
    /// Column maximum of `EDRDC` over levels with `w_low > 0` (`EDRDCL`), shape `(ncol,)`.
    pub edrdc_low: Vec<T>,
}

/// Compute piecewise-linear `(w_high, w_medium, w_low)` layer weights at pressure `p` \[Pa\].
///
/// Returns `[f64::NAN; 3]` for non-finite `p`, `[0.0; 3]` above `p_high_top_pa` (`p < PPRESH`),
/// and exact partition-of-unity weights summing to `1.0` for `p >= p_high_top_pa`.
#[inline]
pub fn multilayer_pressure_weights(p: f64, cfg: &MultiLayerEdrConstants) -> [f64; 3] {
    if !p.is_finite() {
        return [f64::NAN, f64::NAN, f64::NAN];
    }
    if p < cfg.p_high_top_pa {
        return [0.0, 0.0, 0.0];
    }
    let half_d = 0.5 * cfg.p_delta_pa;
    let hm_lo = cfg.p_high_med_pa - half_d;
    let hm_hi = cfg.p_high_med_pa + half_d;
    let ml_lo = cfg.p_med_low_pa - half_d;
    let ml_hi = cfg.p_med_low_pa + half_d;

    if p <= hm_lo {
        [1.0, 0.0, 0.0]
    } else if p < hm_hi {
        let t = (p - hm_lo) / cfg.p_delta_pa;
        [1.0 - t, t, 0.0]
    } else if p <= ml_lo {
        [0.0, 1.0, 0.0]
    } else if p < ml_hi {
        let t = (p - ml_lo) / cfg.p_delta_pa;
        [0.0, 1.0 - t, t]
    } else {
        [0.0, 0.0, 1.0]
    }
}

#[inline(always)]
fn eval_curve_layer(x: f64, exp_delta: f64, ratio: f64) -> f64 {
    if !x.is_finite() {
        return f64::NAN;
    }
    let clamped = x.max(0.0);
    let p = if clamped == 0.0 {
        if ratio == 0.0 {
            1.0
        } else {
            0.0
        }
    } else {
        clamped.powf(ratio)
    };
    let out = exp_delta * p;
    if out.is_finite() {
        out
    } else {
        f64::NAN
    }
}

/// Convert a scalar CAT index value into EDR units using precomputed `CatIndexCurve` weights.
#[inline]
pub fn convert_cat_index_with_weights(
    val: f64,
    weights: [f64; 3],
    exp_delta: [f64; 3],
    ratio: [f64; 3],
) -> f64 {
    if !val.is_finite()
        || !weights[0].is_finite()
        || !weights[1].is_finite()
        || !weights[2].is_finite()
    {
        return f64::NAN;
    }
    let mut out = 0.0_f64;
    for l in 0..3 {
        if weights[l] > 0.0 {
            let v_l = eval_curve_layer(val, exp_delta[l], ratio[l]);
            if !v_l.is_finite() {
                return f64::NAN;
            }
            out += weights[l] * v_l;
        }
    }
    if out.is_finite() {
        out
    } else {
        f64::NAN
    }
}

/// Convert an entire `(nlev, ncol)` CAT index array using `SUEDRD` 3-layer pressure blending
/// over generic `T: FullposFloat` storage.
pub fn convert_cat_index_batch<T: FullposFloat>(
    index_values: &[T],
    pressure: PressureLevels<'_, T>,
    curve: &CatIndexCurve,
    nlev: usize,
    ncol: usize,
    constants: Option<&MultiLayerEdrConstants>,
) -> Result<Vec<T>> {
    verify_nlev_min("convert_cat_index_batch", nlev, 1)?;
    let cfg = constants.copied().unwrap_or_default();
    cfg.validate()?;
    curve.validate("custom_curve")?;

    let n_total = nlev * ncol;
    verify_len("index_values", index_values, n_total)?;
    pressure.verify(nlev, ncol)?;
    if let PressureLevels::Uniform1D(p) = pressure {
        validate_top_down_field(
            "convert_cat_index_batch",
            "pressure",
            p,
            nlev,
            1,
            VerticalOrder::Pressure,
        )?;
    }

    let mut out = vec![T::ZERO; n_total];
    if ncol == 0 {
        return Ok(out);
    }
    let exp_delta = curve.exp_delta();
    let apply_conv = cfg.convert_edr_all && curve.convert_edr;
    let (par, tile_cols) = adaptive_tile_plan(ncol, n_total);
    let tiles = split_col_tiles(&mut out, nlev, ncol, tile_cols)?;
    let run_tile = |mut tile: ColTileMut<'_, T>| -> Result<()> {
        let start = tile.col_start();
        let tile_w = tile.width();
        if let PressureLevels::Full2D(p) = pressure {
            validate_top_down_tile(
                "convert_cat_index_batch",
                ncol,
                start,
                tile_w,
                &[TopDownOrderField {
                    name: "pressure",
                    slice: p,
                    nlev,
                    order: VerticalOrder::Pressure,
                }],
            )?;
        }
        for k in 0..nlev {
            let row = k * ncol;
            let out_row = tile.level_mut(k);
            for (lj, dst) in out_row[..tile_w].iter_mut().enumerate() {
                let j = start + lj;
                let idx = row + j;
                let p = pressure.at(k, j, ncol);
                let w = multilayer_pressure_weights(p, &cfg);
                let val = index_values[idx].to_f64();
                let converted = if !w[0].is_finite() || !val.is_finite() {
                    f64::NAN
                } else if apply_conv {
                    convert_cat_index_with_weights(val, w, exp_delta, curve.ratio)
                } else if w[0] == 0.0 && w[1] == 0.0 && w[2] == 0.0 {
                    0.0
                } else {
                    val
                };
                *dst = T::from_f64(converted);
            }
        }
        Ok(())
    };
    fullpos_core::streaming::try_par_for_each_vec(tiles, par, run_tile)?;

    Ok(out)
}

/// Convert an entire `(nlev, ncol)` CAT index array using `SUEDRD` 3-layer pressure blending in `f64`.
pub fn convert_cat_index_batch_f64(
    index_values: &[f64],
    pressure: PressureLevels<'_, f64>,
    curve: &CatIndexCurve,
    nlev: usize,
    ncol: usize,
    constants: Option<&MultiLayerEdrConstants>,
) -> Result<Vec<f64>> {
    convert_cat_index_batch(index_values, pressure, curve, nlev, ncol, constants)
}

/// Diagnose 3-layer (`HIGH`, `MEDIUM`, `LOW`) blended `EDRDC` and `(ncol,)` layer maxima
/// (`edrdc_high`, `edrdc_medium`, `edrdc_low`) over generic `T: FullposFloat` storage.
pub fn diagnose_multilayer_edr_batch<T: FullposFloat>(
    pressure: PressureLevels<'_, T>,
    indices: &MultiLayerCatIndices<'_, T>,
    nlev: usize,
    ncol: usize,
    constants: Option<&MultiLayerEdrConstants>,
) -> Result<MultiLayerEdrBatch<T>> {
    verify_nlev_min("diagnose_multilayer_edr_batch", nlev, 1)?;
    let cfg = constants.copied().unwrap_or_default();
    cfg.validate()?;

    let n_total = nlev * ncol;
    pressure.verify(nlev, ncol)?;
    if let PressureLevels::Uniform1D(p) = pressure {
        validate_top_down_field(
            "diagnose_multilayer_edr_batch",
            "pressure",
            p,
            nlev,
            1,
            VerticalOrder::Pressure,
        )?;
    }

    let raw_pairs: [(&str, Option<&[T]>, &CatIndexCurve); 7] = [
        ("dfr", indices.dfr, &cfg.dfr),
        ("edr", indices.edr, &cfg.edr),
        ("tke", indices.tke, &cfg.tke),
        ("invritw", indices.invritw, &cfg.invritw),
        ("vvsq", indices.vvsq, &cfg.vvsq),
        ("wnd", indices.wnd, &cfg.wnd),
        ("dut", indices.dut, &cfg.dut),
    ];

    let mut has_any = false;
    for &(name, opt_s, _) in &raw_pairs {
        if let Some(s) = opt_s {
            verify_len(name, s, n_total)?;
            has_any = true;
        }
    }
    if !has_any {
        return Err(FullposError::InvalidArgument(
            "diagnose_multilayer_edr_batch requires at least one CAT index input".to_string(),
        ));
    }

    let mut edrdc = vec![T::ZERO; n_total];
    let mut edrdc_high = vec![T::ZERO; ncol];
    let mut edrdc_medium = vec![T::ZERO; ncol];
    let mut edrdc_low = vec![T::ZERO; ncol];

    if ncol == 0 {
        return Ok(MultiLayerEdrBatch {
            edrdc,
            edrdc_high,
            edrdc_medium,
            edrdc_low,
        });
    }

    // Precollect active (slice, exp(delta), ratio) triples per layer [HIGH, MEDIUM, LOW].
    let mut layer_terms: [Vec<(&[T], f64, f64)>; 3] = [Vec::new(), Vec::new(), Vec::new()];
    for &(_, opt_s, curve) in &raw_pairs {
        if let Some(s) = opt_s {
            let exp_d = curve.exp_delta();
            for l in 0..3 {
                if curve.combine[l] {
                    layer_terms[l].push((s, exp_d[l], curve.ratio[l]));
                }
            }
        }
    }

    let edrdc_exp = cfg.edrdc.exp_delta();
    let apply_edrdc = cfg.convert_edr_all && cfg.edrdc.convert_edr;

    struct MultiLayerTile<'a, T> {
        edrdc: ColTileMut<'a, T>,
        high: &'a mut [T],
        medium: &'a mut [T],
        low: &'a mut [T],
    }

    let (par, tile_cols) = adaptive_tile_plan(ncol, n_total);
    let mut it_edrdc = split_col_tiles(&mut edrdc, nlev, ncol, tile_cols)?.into_iter();
    let mut it_high = edrdc_high.chunks_mut(tile_cols);
    let mut it_med = edrdc_medium.chunks_mut(tile_cols);
    let mut it_low = edrdc_low.chunks_mut(tile_cols);

    let mut tiles = Vec::with_capacity(ncol.div_ceil(tile_cols));
    while let (Some(edrdc), Some(high), Some(medium), Some(low)) = (
        it_edrdc.next(),
        it_high.next(),
        it_med.next(),
        it_low.next(),
    ) {
        tiles.push(MultiLayerTile {
            edrdc,
            high,
            medium,
            low,
        });
    }

    let run_tile = |mut tile: MultiLayerTile<'_, T>| -> Result<()> {
        let start = tile.edrdc.col_start();
        let tile_w = tile.edrdc.width();
        if let PressureLevels::Full2D(p) = pressure {
            validate_top_down_tile(
                "diagnose_multilayer_edr_batch",
                ncol,
                start,
                tile_w,
                &[TopDownOrderField {
                    name: "pressure",
                    slice: p,
                    nlev,
                    order: VerticalOrder::Pressure,
                }],
            )?;
        }
        let mut max_vals = [[0.0_f64; STREAM_TILE_COLS]; 3];

        for k in 0..nlev {
            let row = k * ncol;
            let edrdc_row = tile.edrdc.level_mut(k);
            for (lj, dst) in edrdc_row[..tile_w].iter_mut().enumerate() {
                let j = start + lj;
                let idx = row + j;
                let p = pressure.at(k, j, ncol);
                let w = multilayer_pressure_weights(p, &cfg);

                if !w[0].is_finite() {
                    *dst = T::from_f64(f64::NAN);
                    for max_arr in &mut max_vals {
                        max_arr[lj] = f64::NAN;
                    }
                    continue;
                }

                if w[0] == 0.0 && w[1] == 0.0 && w[2] == 0.0 {
                    *dst = T::ZERO;
                    continue;
                }

                let mut blended = 0.0_f64;
                for l in 0..3 {
                    if w[l] > 0.0 {
                        let terms = &layer_terms[l];
                        let mean = if terms.is_empty() {
                            0.0
                        } else {
                            let mut sum = 0.0_f64;
                            for &(slice, exp_d, rat) in terms {
                                let c = eval_curve_layer(slice[idx].to_f64(), exp_d, rat);
                                if !c.is_finite() {
                                    sum = f64::NAN;
                                    break;
                                }
                                sum += c;
                            }
                            if sum.is_finite() {
                                sum / (terms.len() as f64)
                            } else {
                                f64::NAN
                            }
                        };
                        let layer_val = if !mean.is_finite() {
                            f64::NAN
                        } else if apply_edrdc {
                            eval_curve_layer(mean, edrdc_exp[l], cfg.edrdc.ratio[l])
                        } else {
                            mean
                        };
                        if !layer_val.is_finite() {
                            blended = f64::NAN;
                            break;
                        }
                        blended += w[l] * layer_val;
                    }
                }
                if !blended.is_finite() {
                    blended = f64::NAN;
                }

                *dst = T::from_f64(blended);
                for l in 0..3 {
                    if w[l] > 0.0 {
                        let cur = max_vals[l][lj];
                        max_vals[l][lj] = if cur.is_nan() || blended.is_nan() {
                            f64::NAN
                        } else {
                            cur.max(blended)
                        };
                    }
                }
            }
        }

        for lj in 0..tile_w {
            tile.high[lj] = T::from_f64(max_vals[0][lj]);
            tile.medium[lj] = T::from_f64(max_vals[1][lj]);
            tile.low[lj] = T::from_f64(max_vals[2][lj]);
        }
        Ok(())
    };
    fullpos_core::streaming::try_par_for_each_vec(tiles, par, run_tile)?;

    Ok(MultiLayerEdrBatch {
        edrdc,
        edrdc_high,
        edrdc_medium,
        edrdc_low,
    })
}

/// Diagnose 3-layer (`HIGH`, `MEDIUM`, `LOW`) blended `EDRDC` and `(ncol,)` layer maxima
/// (`edrdc_high`, `edrdc_medium`, `edrdc_low`) in pure `f64`.
pub fn diagnose_multilayer_edr_batch_f64(
    pressure: PressureLevels<'_, f64>,
    indices: &MultiLayerCatIndices<'_, f64>,
    nlev: usize,
    ncol: usize,
    constants: Option<&MultiLayerEdrConstants>,
) -> Result<MultiLayerEdrBatch<f64>> {
    diagnose_multilayer_edr_batch(pressure, indices, nlev, ncol, constants)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn upper_level_edr_constants_presets_and_validation() {
        let def = UpperLevelEdrConstants::default();
        assert!(def.is_default());
        assert_eq!(
            UpperLevelEdrConstants::from_preset(
                DiagTurbClimatology::KoBechtold2024,
                DiagTurbResolution::Tco1279
            ),
            def
        );
        let sh = UpperLevelEdrConstants::from_preset(
            DiagTurbClimatology::Sharman2017,
            DiagTurbResolution::Tco639,
        );
        assert_eq!(sh.diss_exp, 0.3333);
        assert!(sh.validate().is_ok());

        for bad in [
            UpperLevelEdrConstants { c2: 0.0, ..def },
            UpperLevelEdrConstants {
                c1: f64::NAN,
                ..def
            },
            UpperLevelEdrConstants {
                sd: [1.0, 0.0, 1.0, 1.0, 1.0],
                ..def
            },
            UpperLevelEdrConstants {
                ev: [-1.0, f64::INFINITY, -1.0, -1.0, -1.0],
                ..def
            },
            UpperLevelEdrConstants {
                edr_cap: -0.1,
                ..def
            },
        ] {
            assert!(bad.validate().is_err());
        }
    }

    #[test]
    fn multilayer_edr_constants_validation_paths() {
        let def = MultiLayerEdrConstants::default();
        assert!(def.is_default());
        assert!(def.validate().is_ok());

        for bad in [
            MultiLayerEdrConstants {
                max_low_height_m: 0.0,
                ..def
            },
            MultiLayerEdrConstants {
                bvf_threshold: -1.0,
                ..def
            },
            MultiLayerEdrConstants {
                ri_threshold: f64::NAN,
                ..def
            },
            MultiLayerEdrConstants {
                p_high_med_pa: 5000.0,
                ..def
            },
            MultiLayerEdrConstants {
                p_delta_pa: 80000.0,
                ..def
            },
            MultiLayerEdrConstants {
                p_high_med_pa: 8000.0,
                p_delta_pa: 5000.0,
                ..def
            },
            MultiLayerEdrConstants {
                wnd: CatIndexCurve {
                    ratio: [-0.1, 1.0, 1.0],
                    ..def.wnd
                },
                ..def
            },
            MultiLayerEdrConstants {
                dfr: CatIndexCurve {
                    delta: [1000.0, 0.0, 0.0],
                    ..def.dfr
                },
                ..def
            },
        ] {
            assert!(bad.validate().is_err());
        }
    }

    #[test]
    fn upper_level_boundaries_and_overflow_nan_propagation() {
        // ncol == 0
        let empty = diagnose_upper_level_edr_batch_f64(
            &[],
            &[],
            &[],
            &[],
            &[],
            &[],
            &[],
            1,
            0,
            0,
            false,
            false,
            None,
            None,
            None,
            None,
            None,
            None,
        )
        .unwrap();
        assert!(empty.edr_cat.is_empty());
        assert!(empty.edr_mwt.is_empty());

        // nlev == 1 with compute_ellrod == true (k_grad_start = 1 >= nlev, still clamps MWT)
        let single = diagnose_upper_level_edr_batch_f64(
            &[20.0],
            &[-5.0],
            &[-1e-4],
            &[-3e-5],
            &[-2e-5],
            &[-1e-5],
            &[0.01],
            1,
            1,
            0,
            true,
            false,
            Some(&UpperGradKinematicsInput {
                t: &[220.0],
                p: &[25000.0],
                geom: &[90000.0],
                dudx: &[1e-5],
                dvdx: &[-1e-5],
                vor: &[1e-5],
                div: &[-5e-6],
            }),
            None,
            None,
            None,
            None,
            None,
        )
        .unwrap();
        assert!(single.edr_cat[0].is_finite() && single.edr_cat[0] > 0.0);
        assert_eq!(single.edr_mwt[0], single.edr_cat[0].min(1.0));

        // Strict +inf propagation through caps (ellrod ri, cgwd ztke, cat+zcgwd, mwt+zcgwd)
        let cfg = UpperLevelEdrConstants {
            ellrod_ri_floor: 1.0e-308,
            ellrod_ri_num: 1.0e308,
            ..Default::default()
        };
        let inf_ellr = diagnose_upper_level_edr_batch_f64(
            &[30.0, 20.0],
            &[5.0, 2.0],
            &[-1e-4, -1e-4],
            &[-1e-5, -1e-5],
            &[-1e-5, -1e-5],
            &[-1e-5, -1e-5],
            &[0.01, 0.01],
            2,
            1,
            0,
            true,
            false,
            Some(&UpperGradKinematicsInput {
                t: &[220.0, 230.0],
                p: &[20000.0, 30000.0],
                geom: &[110000.0, 90000.0],
                dudx: &[2e-5, 2e-5],
                dvdx: &[-1e-5, -1e-5],
                vor: &[1e-5, 1e-5],
                div: &[-5e-6, -5e-6],
            }),
            Some(&[1.0, 1.0e-308]),
            None,
            None,
            None,
            Some(&cfg),
        )
        .unwrap();
        assert!(inf_ellr.edr_ellrod.unwrap()[1].is_nan());

        let inf_gwd = diagnose_upper_level_edr_batch_f64(
            &[1e200, 10.0],
            &[0.0, 0.0],
            &[-1e-4, -1e-4],
            &[0.0, 0.0],
            &[1e200, 0.0],
            &[0.0, 0.0],
            &[0.01, 0.01],
            2,
            1,
            0,
            false,
            false,
            None,
            None,
            None,
            Some(&UpperConvectiveGwdInput {
                k_type: &[1],
                k_launch: 1,
                k_heat_top: 0,
                k_heat_bot: 0,
                tend_t: &[0.001, 0.0],
                paph: &[10000.0, 20000.0, 30000.0],
            }),
            None,
            None,
        )
        .unwrap();
        assert!(inf_gwd.edr_cat[0].is_nan());
        assert!(inf_gwd.edr_mwt[0].is_nan());
    }

    #[test]
    fn multilayer_weights_batch_and_zero_ratio_edrdc() {
        let cfg = MultiLayerEdrConstants::default();
        let curve = CatIndexCurve {
            delta: [0.5, 0.25, -0.5],
            ratio: [0.5, 1.0, 2.0],
            combine: [true, true, true],
            convert_edr: true,
        };
        let exp_d = curve.exp_delta();
        let w = multilayer_pressure_weights(cfg.p_high_med_pa, &cfg);
        assert!((w[0] - 0.5).abs() < 1e-12 && (w[1] - 0.5).abs() < 1e-12 && w[2] == 0.0);
        let scalar = convert_cat_index_with_weights(4.0, w, exp_d, curve.ratio);
        let batch = convert_cat_index_batch_f64(
            &[4.0, 4.0],
            PressureLevels::Uniform1D(&[5000.0, cfg.p_high_med_pa]),
            &curve,
            2,
            1,
            Some(&cfg),
        )
        .unwrap();
        assert_eq!(batch[0], 0.0);
        assert!((batch[1] - scalar).abs() < 1e-12);

        // Empty-layer terms with edrdc.ratio[0] == 0.0 matches eval_curve_layer(0.0, exp_delta, 0.0)
        let mut cfg_z = cfg;
        cfg_z.edrdc.ratio[0] = 0.0;
        let out_z = diagnose_multilayer_edr_batch_f64(
            PressureLevels::Uniform1D(&[20000.0]),
            &MultiLayerCatIndices {
                edr: Some(&[0.5]), // edr.combine = [false, false, true] -> HIGH terms_count == 0
                ..Default::default()
            },
            1,
            1,
            Some(&cfg_z),
        )
        .unwrap();
        let expected = cfg_z.edrdc.delta[0].exp();
        assert!((out_z.edrdc[0] - expected).abs() < 1e-12);
        assert!((out_z.edrdc_high[0] - expected).abs() < 1e-12);

        // ncol == 0
        let empty = diagnose_multilayer_edr_batch_f64(
            PressureLevels::Uniform1D(&[20000.0]),
            &MultiLayerCatIndices {
                wnd: Some(&[]),
                ..Default::default()
            },
            1,
            0,
            None,
        )
        .unwrap();
        assert!(empty.edrdc.is_empty());
        assert!(empty.edrdc_low.is_empty());
    }

    #[test]
    fn native_f32_parity_upper_and_multilayer() {
        let u64 = [20.0_f64, 25.0, 10.0, 12.0];
        let v64 = [5.0_f64, -3.0, 2.0, 1.0];
        let tud64 = [-1.0e-4_f64, -2.0e-4, -0.5e-4, -0.8e-4];
        let tvd64 = [0.5e-4_f64, -0.4e-4, 0.2e-4, 0.1e-4];
        let ugw64 = [0.2e-4_f64, 0.3e-4, 0.1e-4, 0.05e-4];
        let vgw64 = [-0.1e-4_f64, 0.2e-4, -0.05e-4, 0.02e-4];
        let dcu64 = [0.002_f64, 0.003, 0.001, 0.0015];
        let t64 = [220.0_f64, 222.0, 235.0, 236.0];
        let p64 = [20000.0_f64, 21000.0, 50000.0, 51000.0];
        let geom64 = [110000.0_f64, 108000.0, 55000.0, 54000.0];
        let dudx64 = [2.0e-5_f64, -1.0e-5, 1.5e-5, 0.5e-5];
        let dvdx64 = [-1.0e-5_f64, 2.0e-5, -0.5e-5, 1.0e-5];
        let vor64 = [1.0e-5_f64, 1.2e-5, 0.8e-5, -0.4e-5];
        let div64 = [-5.0e-6_f64, 3.0e-6, -2.0e-6, 1.0e-6];
        let ri64 = [0.5_f64, 1.5, 0.8, 2.0];
        let dtdx64 = [1.0e-5_f64, -1.5e-5, 2.0e-5, 0.5e-5];
        let dtdy64 = [-2.0e-5_f64, 1.0e-5, -1.5e-5, 1.0e-5];
        let orog64 = [1500.0_f64, 800.0];
        let ostd64 = [200.0_f64, 150.0];
        let uvl64 = [15.0_f64, 12.0];

        let to_f32 = |s: &[f64]| -> Vec<f32> { s.iter().map(|&x| x as f32).collect() };
        let u32 = to_f32(&u64);
        let v32 = to_f32(&v64);
        let tud32 = to_f32(&tud64);
        let tvd32 = to_f32(&tvd64);
        let ugw32 = to_f32(&ugw64);
        let vgw32 = to_f32(&vgw64);
        let dcu32 = to_f32(&dcu64);
        let t32 = to_f32(&t64);
        let p32 = to_f32(&p64);
        let geom32 = to_f32(&geom64);
        let dudx32 = to_f32(&dudx64);
        let dvdx32 = to_f32(&dvdx64);
        let vor32 = to_f32(&vor64);
        let div32 = to_f32(&div64);
        let ri32 = to_f32(&ri64);
        let dtdx32 = to_f32(&dtdx64);
        let dtdy32 = to_f32(&dtdy64);
        let orog32 = to_f32(&orog64);
        let ostd32 = to_f32(&ostd64);
        let uvl32 = to_f32(&uvl64);

        let res64 = diagnose_upper_level_edr_batch::<f64>(
            &u64,
            &v64,
            &tud64,
            &tvd64,
            &ugw64,
            &vgw64,
            &dcu64,
            2,
            2,
            0,
            true,
            true,
            Some(&UpperGradKinematicsInput {
                t: &t64,
                p: &p64,
                geom: &geom64,
                dudx: &dudx64,
                dvdx: &dvdx64,
                vor: &vor64,
                div: &div64,
            }),
            Some(&ri64),
            Some(&UpperF3dInput {
                dtdx: &dtdx64,
                dtdy: &dtdy64,
                orog: &orog64,
                orog_std: &ostd64,
                low_wind: LowLevelWindInput::UvLow(&uvl64),
            }),
            None,
            None,
            None,
        )
        .unwrap();

        let res32 = diagnose_upper_level_edr_batch::<f32>(
            &u32,
            &v32,
            &tud32,
            &tvd32,
            &ugw32,
            &vgw32,
            &dcu32,
            2,
            2,
            0,
            true,
            true,
            Some(&UpperGradKinematicsInput {
                t: &t32,
                p: &p32,
                geom: &geom32,
                dudx: &dudx32,
                dvdx: &dvdx32,
                vor: &vor32,
                div: &div32,
            }),
            Some(&ri32),
            Some(&UpperF3dInput {
                dtdx: &dtdx32,
                dtdy: &dtdy32,
                orog: &orog32,
                orog_std: &ostd32,
                low_wind: LowLevelWindInput::UvLow(&uvl32),
            }),
            None,
            None,
            None,
        )
        .unwrap();

        for (a, b) in res64.edr_cat.iter().zip(res32.edr_cat.iter()) {
            assert!((*a - (*b as f64)).abs() <= 1e-5 * a.abs().max(1.0));
        }
        for (a, b) in res64.edr_mwt.iter().zip(res32.edr_mwt.iter()) {
            assert!((*a - (*b as f64)).abs() <= 1e-5 * a.abs().max(1.0));
        }
        for (a, b) in res64
            .ellrod1
            .as_ref()
            .unwrap()
            .iter()
            .zip(res32.ellrod1.as_ref().unwrap().iter())
        {
            assert!((*a - (*b as f64)).abs() <= 1e-5 * a.abs().max(1.0));
        }
        for (a, b) in res64
            .f3d_abs
            .as_ref()
            .unwrap()
            .iter()
            .zip(res32.f3d_abs.as_ref().unwrap().iter())
        {
            assert!((*a - (*b as f64)).abs() <= 1e-5 * a.abs().max(1.0));
        }

        let p_ml64 = [20000.0_f64, 50000.0];
        let p_ml32 = to_f32(&p_ml64);
        let dfr64 = [0.4_f64, 0.8, 0.2, 0.5];
        let dfr32 = to_f32(&dfr64);
        let wnd64 = [25.0_f64, 15.0, 12.0, 8.0];
        let wnd32 = to_f32(&wnd64);

        let ml64 = diagnose_multilayer_edr_batch::<f64>(
            PressureLevels::Uniform1D(&p_ml64),
            &MultiLayerCatIndices {
                dfr: Some(&dfr64),
                wnd: Some(&wnd64),
                ..Default::default()
            },
            2,
            2,
            None,
        )
        .unwrap();
        let ml32 = diagnose_multilayer_edr_batch::<f32>(
            PressureLevels::Uniform1D(&p_ml32),
            &MultiLayerCatIndices {
                dfr: Some(&dfr32),
                wnd: Some(&wnd32),
                ..Default::default()
            },
            2,
            2,
            None,
        )
        .unwrap();
        for (a, b) in ml64.edrdc.iter().zip(ml32.edrdc.iter()) {
            assert!((*a - (*b as f64)).abs() <= 1e-5 * a.abs().max(1.0));
        }
        for (a, b) in ml64.edrdc_high.iter().zip(ml32.edrdc_high.iter()) {
            assert!((*a - (*b as f64)).abs() <= 1e-5 * a.abs().max(1.0));
        }

        // Bottom-up pressure/geopotential rejected in upper-level & multi-layer EDR
        let p_bu = [50000.0, 20000.0];
        let g_bu = [54000.0, 108000.0];
        let ph_bu = [60000.0, 35000.0, 10000.0];
        assert!(matches!(
            diagnose_upper_level_edr_batch::<f64>(
                &u64[..2],
                &v64[..2],
                &tud64[..2],
                &tvd64[..2],
                &ugw64[..2],
                &vgw64[..2],
                &dcu64[..2],
                2,
                1,
                0,
                true,
                false,
                Some(&UpperGradKinematicsInput {
                    t: &t64[..2],
                    p: &p_bu,
                    geom: &g_bu,
                    dudx: &dudx64[..2],
                    dvdx: &dvdx64[..2],
                    vor: &vor64[..2],
                    div: &div64[..2],
                }),
                None,
                None,
                None,
                None,
                None,
            ),
            Err(FullposError::InvalidArgument(_))
        ));
        assert!(matches!(
            diagnose_upper_level_edr_batch::<f64>(
                &u64[..2],
                &v64[..2],
                &tud64[..2],
                &tvd64[..2],
                &ugw64[..2],
                &vgw64[..2],
                &dcu64[..2],
                2,
                1,
                0,
                false,
                false,
                None,
                None,
                None,
                Some(&UpperConvectiveGwdInput {
                    k_type: &[1],
                    k_launch: 1,
                    k_heat_top: 0,
                    k_heat_bot: 0,
                    tend_t: &[0.001, 0.0],
                    paph: &ph_bu,
                }),
                None,
                None,
            ),
            Err(FullposError::InvalidArgument(_))
        ));
        assert!(matches!(
            diagnose_multilayer_edr_batch::<f64>(
                PressureLevels::Uniform1D(&p_bu),
                &MultiLayerCatIndices {
                    wnd: Some(&wnd64[..2]),
                    ..Default::default()
                },
                2,
                1,
                None,
            ),
            Err(FullposError::InvalidArgument(_))
        ));
        assert!(matches!(
            convert_cat_index_batch_f64(
                &wnd64[..2],
                PressureLevels::Uniform1D(&p_bu),
                &MultiLayerEdrConstants::default().wnd,
                2,
                1,
                None,
            ),
            Err(FullposError::InvalidArgument(_))
        ));
    }
}
