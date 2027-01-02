//! Pure-Rust ECMWF OpenIFS CY49R1 subgrid-scale orographic (SSO) and spectral
//! non-orographic gravity wave drag (GWD) physics module.
//!
//! Covers:
//! - `yoegwd.F90` / `yoegwwms.F90` / `sugwd.F90` / `sugwwms.F90` validated constants
//!   ([`GravityWaveConstants`]) and vertical index bounds ([`GwdLevels`],
//!   [`compute_gwd_levels_from_pressure`])
//! - `gwsetup.F90`, `gwprofil.F90`, and `gwdrag.F90` SSO blocking & wave drag ([`orographic`])
//! - `gwdrag_wms.F90` and `gwdrag_wmss.F90` spectral non-orographic GWD ([`spectral`])

pub mod orographic;
pub mod spectral;

#[cfg(test)]
mod spectral_tests;
#[cfg(test)]
mod tests;

use fullpos_core::constants::RHOUR;
use fullpos_core::thermo_constants::{CustomThermo, ThermoConstSource};
use fullpos_core::{FullposError, FullposFloat, Result};

use crate::execution::{validate_top_down_field, VerticalOrder};

/// Reference pressure `ZPR` \[Pa\] for `SUGWD` `NKTOPG` / `NGWDTOP` computation (`sugwd.F90:123`).
const SUGWD_ZPR_PA: f64 = 80_000.0;
/// Reference sigma threshold `ZSIGT` \[1\] for `SUGWD` `NKTOPG` (`sugwd.F90:122`).
const SUGWD_ZSIGT: f64 = 0.94;
/// Tendency-limiter pressure threshold `ZPLIM` \[Pa\] when `nlev > 19` (`sugwd.F90:176`).
const SUGWD_ZPLIM_HIGH_RES_PA: f64 = 5_000.0;
/// Tendency-limiter pressure threshold `ZPLIM` \[Pa\] when `nlev <= 19` (`sugwd.F90:178`).
const SUGWD_ZPLIM_LOW_RES_PA: f64 = 1_000.0;

/// Configuration for subgrid gravity-wave stress and breaking diagnostics.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GravityWaveConfig {
    /// Include non-orographic gravity-wave spectrum forcing (default `true`).
    pub include_non_orographic: bool,
    /// Critical Froude number separating blocked flow from propagating waves (default `0.40`).
    pub critical_froude: f64,
}

impl Default for GravityWaveConfig {
    #[inline]
    fn default() -> Self {
        Self {
            include_non_orographic: true,
            critical_froude: 0.40,
        }
    }
}

impl GravityWaveConfig {
    /// Convert this diagnostic config into a full [`GravityWaveConstants`].
    #[inline]
    pub fn to_gwd_constants(&self) -> GravityWaveConstants {
        GravityWaveConstants {
            gfrcrit: self.critical_froude,
            ..GravityWaveConstants::default()
        }
    }
}

macro_rules! define_gravity_wave_constants {
    (
        floats: [$(#[doc = $fdoc:literal] $f:ident : $fdef:expr),+ $(,)?],
        usizes: [$(#[doc = $udoc:literal] $u:ident : $udef:expr),+ $(,)?],
        i32s: [$(#[doc = $idoc:literal] $i:ident : $idef:expr),+ $(,)?],
        bools: [$(#[doc = $bdoc:literal] $b:ident : $bdef:expr),+ $(,)?]
    ) => {
        /// Validated, immutable runtime constants for CY49R1 subgrid-scale orographic
        /// (`YOEGWD`/`SUGWD`) and spectral non-orographic (`YOEGWWMS`/`SUGWWMS`) gravity-wave drag.
        #[derive(Debug, Clone, Copy, PartialEq)]
        pub struct GravityWaveConstants {
            $(#[doc = $fdoc] pub $f: f64,)+
            $(#[doc = $udoc] pub $u: usize,)+
            $(#[doc = $idoc] pub $i: i32,)+
            $(#[doc = $bdoc] pub $b: bool,)+
        }

        const DEFAULT_GWD_CONSTANTS: GravityWaveConstants = GravityWaveConstants {
            $($f: $fdef,)+
            $($u: $udef,)+
            $($i: $idef,)+
            $($b: $bdef,)+
        };

        /// Zero-overhead constant provider trait for CY49R1 orographic and spectral GWD kernels.
        pub trait GravityWaveConstSource: Copy + Sync {
            $(fn $f(self) -> f64;)+
            $(fn $u(self) -> usize;)+
            $(fn $i(self) -> i32;)+
            $(fn $b(self) -> bool;)+
            /// Effective gravity-wave drag constant (`rlpdrag` if `lphylin`, else `gkdrag`).
            fn zkdrag(self) -> f64;
            /// Launch momentum flux \[Pa\] for 0-based launch index `klaunch` (`0..3`).
            fn gfluxlaun_at(self, klaunch: usize) -> f64;
            /// Launch spectral peak length scale `m_*` \[m\] for 0-based launch index `klaunch` (`0..3`).
            fn gmstar_l_at(self, klaunch: usize) -> f64;
            /// Tropical Gaussian amplification `GGAUSSB` for 0-based launch index `klaunch` (`0..3`).
            fn ggaussb_at(self, klaunch: usize) -> f64;
            /// Launch target pressure `ZLAUNCHP` \[Pa\] for 0-based launch index `klaunch` (`0..3`).
            fn zlaunchp_at(self, klaunch: usize) -> f64;
        }

        impl GravityWaveConstSource for DefaultGravityWave {
            $(#[inline(always)] fn $f(self) -> f64 { DEFAULT_GWD_CONSTANTS.$f })+
            $(#[inline(always)] fn $u(self) -> usize { DEFAULT_GWD_CONSTANTS.$u })+
            $(#[inline(always)] fn $i(self) -> i32 { DEFAULT_GWD_CONSTANTS.$i })+
            $(#[inline(always)] fn $b(self) -> bool { DEFAULT_GWD_CONSTANTS.$b })+
            #[inline(always)]
            fn zkdrag(self) -> f64 { DEFAULT_GWD_CONSTANTS.gkdrag }
            #[inline(always)]
            fn gfluxlaun_at(self, klaunch: usize) -> f64 {
                [
                    DEFAULT_GWD_CONSTANTS.gfluxlaun,
                    DEFAULT_GWD_CONSTANTS.gfluxlaun2,
                    DEFAULT_GWD_CONSTANTS.gfluxlaun3,
                ][klaunch.min(2)]
            }
            #[inline(always)]
            fn gmstar_l_at(self, klaunch: usize) -> f64 {
                [
                    DEFAULT_GWD_CONSTANTS.gmstar_l1,
                    DEFAULT_GWD_CONSTANTS.gmstar_l2,
                    DEFAULT_GWD_CONSTANTS.gmstar_l3,
                ][klaunch.min(2)]
            }
            #[inline(always)]
            fn ggaussb_at(self, klaunch: usize) -> f64 {
                [
                    DEFAULT_GWD_CONSTANTS.ggaussb1,
                    DEFAULT_GWD_CONSTANTS.ggaussb2,
                    DEFAULT_GWD_CONSTANTS.ggaussb3,
                ][klaunch.min(2)]
            }
            #[inline(always)]
            fn zlaunchp_at(self, klaunch: usize) -> f64 {
                [
                    DEFAULT_GWD_CONSTANTS.zlaunchp1,
                    DEFAULT_GWD_CONSTANTS.zlaunchp2,
                    DEFAULT_GWD_CONSTANTS.zlaunchp3,
                ][klaunch.min(2)]
            }
        }

        impl GravityWaveConstSource for CustomGravityWave {
            $(#[inline(always)] fn $f(self) -> f64 { self.0.c.$f })+
            $(#[inline(always)] fn $u(self) -> usize { self.0.c.$u })+
            $(#[inline(always)] fn $i(self) -> i32 { self.0.c.$i })+
            $(#[inline(always)] fn $b(self) -> bool { self.0.c.$b })+
            #[inline(always)] fn zkdrag(self) -> f64 { self.0.zkdrag }
            #[inline(always)] fn gfluxlaun_at(self, k: usize) -> f64 { self.0.gfluxlaunl[k.min(2)] }
            #[inline(always)] fn gmstar_l_at(self, k: usize) -> f64 { self.0.gmstar_l[k.min(2)] }
            #[inline(always)] fn ggaussb_at(self, k: usize) -> f64 { self.0.ggaussb[k.min(2)] }
            #[inline(always)] fn zlaunchp_at(self, k: usize) -> f64 { self.0.zlaunchp[k.min(2)] }
        }
    };
}

/// Zero-sized compile-time default provider for CY49R1 [`GravityWaveConstants`].
#[derive(Debug, Clone, Copy)]
pub struct DefaultGravityWave;

/// Runtime custom constant provider wrapping [`ResolvedGravityWaveConstants`].
#[derive(Debug, Clone, Copy)]
pub struct CustomGravityWave(pub ResolvedGravityWaveConstants);

define_gravity_wave_constants!(
    floats: [
        /// `YOEGWD%GKDRAG`: subgrid gravity-wave drag constant \[1\] (`0.15`).
        gkdrag: 0.15,
        /// `YOEGWD%GKWAKE`: low-level wake / blocked-flow drag coefficient \[1\] (`3.0`).
        gkwake: 3.0,
        /// `YOEGWD%GRCRIT`: critical Richardson number for wave breaking \[1\] (`0.25`).
        grcrit: 0.25,
        /// `YOEGWD%GFRCRIT`: critical Froude number for blocked flow \[1\] (`0.40`).
        gfrcrit: 0.40,
        /// `YOEGWD%GVSEC`: minimum velocity projection security [m s-1] (`0.10`).
        gvsec: 0.10,
        /// `YOEGWD%GSSEC`: minimum squared Brunt-Vaisala stability security [s-2] (`1.0e-12`).
        gssec: 1.0e-12,
        /// `YOEGWD%GTSEC`: minimum stress / anisotropy security [Pa / 1] (`1.0e-7`).
        gtsec: 1.0e-7,
        /// `YOEGWD%GRFPLM`: upper-atmosphere tendency adjustment pressure threshold \[Pa\] (`9.9`).
        grfplm: 9.9,
        /// `YOEGWD%GTENLIM`: stratospheric/mesospheric wind tendency limiter [m s-2] (`80.0 / 3600.0`).
        gtenlim: 80.0 / RHOUR,
        /// Minimum subgrid orographic std `PHSTD` \[m\] for active SSO (`gwdrag.F90:1392`, `50.0`).
        sso_active_hstd_min_m: 50.0,
        /// Dynamical wave-breaking mixing threshold `ZNUP > 1.5` (`gwsetup.F90:913`, `1.5`).
        breaking_nu_crit: 1.5,
        /// Reference pressure `ZPR` \[Pa\] for `SUGWD` `NKTOPG` / `NGWDTOP` (`80000.0`).
        sugwd_zpr_pa: SUGWD_ZPR_PA,
        /// Reference sigma threshold `ZSIGT` \[1\] for `SUGWD` `NKTOPG` (`0.94`).
        sugwd_zsigt: SUGWD_ZSIGT,
        /// Tendency-limiter pressure threshold `ZPLIM` \[Pa\] when `nlev > 19` (`5000.0`).
        sugwd_zplim_high_res_pa: SUGWD_ZPLIM_HIGH_RES_PA,
        /// Tendency-limiter pressure threshold `ZPLIM` \[Pa\] when `nlev <= 19` (`1000.0`).
        sugwd_zplim_low_res_pa: SUGWD_ZPLIM_LOW_RES_PA,
        /// Maximum intrinsic wave speed `ZCIMAX` [m s-1] (`100.0`).
        zcimax: 100.0,
        /// Operational minimum intrinsic wave speed `ZCIMIN` [m s-1] (`0.50`).
        zcimin_operational: spectral::DEFAULT_ZCIMIN_OPERATIONAL,
        /// Simplified minimum intrinsic wave speed `ZCIMIN` [m s-1] (`0.25`).
        zcimin_simplified: spectral::DEFAULT_ZCIMIN_SIMPLIFIED,
        /// Default coordinate stretch half-width `ZGAM` when `!lgacalc` or simplified `GWDRAG_WMSS` (`0.25`).
        zgam: spectral::DEFAULT_ZGAM,
        /// Inverse grid-resolution lower taper threshold `ZDXA` [m-1] (`1 / 29e3`).
        zdxa: 1.0 / 29.0e3,
        /// Inverse grid-resolution upper taper threshold `ZDXB` [m-1] (`1 / 3.5e3`).
        zdxb: 1.0 / 3.5e3,
        /// `YOEPHLI%RLPDRAG`: linearized-physics GWD drag constant \[1\] (`0.15`).
        rlpdrag: 0.15,
        /// `YOEGWWMS%GFLUXLAUN`: launch momentum flux per azimuth at primary launch level \[Pa\] (`3.75e-3`).
        gfluxlaun: 3.75e-3,
        /// `YOEGWWMS%GFLUXLAUNL(2)`: launch momentum flux at second launch level \[Pa\] (`0.0`).
        gfluxlaun2: 0.0,
        /// `YOEGWWMS%GFLUXLAUNL(3)`: launch momentum flux at third launch level \[Pa\] (`0.0`).
        gfluxlaun3: 0.0,
        /// `YOEGWWMS%GCSTAR`: McLandress & Scinocca (2005) saturation constant `C_*` \[1\] (`1.0`).
        gcstar: 1.0,
        /// `YOEGWWMS%GMSTAR_L(1)`: launch vertical wavelength scale `m_*` at level 1 \[m\] (`2000.0`).
        gmstar_l1: 2000.0,
        /// `YOEGWWMS%GMSTAR_L(2)`: launch vertical wavelength scale `m_*` at level 2 \[m\] (`2000.0`).
        gmstar_l2: 2000.0,
        /// `YOEGWWMS%GMSTAR_L(3)`: launch vertical wavelength scale `m_*` at level 3 \[m\] (`2000.0`).
        gmstar_l3: 2000.0,
        /// `YOEGWWMS%GPTWO`: spectral frequency exponent `2 * p` \[1\] (`2.0` or `3.0`).
        gptwo: 2.0,
        /// `YOEGWWMS%GTPHYGWWMS`: call interval for non-orographic GWD \[s\] (`3600.0`).
        gtphygwwms: RHOUR,
        /// `YOEGWWMS%GGAUSSA`: tropical Gaussian half-width \[deg\] (`20.0`).
        ggaussa: 20.0,
        /// `YOEGWWMS%GGAUSSB(1)`: Gaussian amplification at equator for launch level 1 \[1\] (`-0.25`).
        ggaussb1: -0.25,
        /// `YOEGWWMS%GGAUSSB(2)`: Gaussian amplification at equator for launch level 2 \[1\] (`-0.25`).
        ggaussb2: -0.25,
        /// `YOEGWWMS%GGAUSSB(3)`: Gaussian amplification at equator for launch level 3 \[1\] (`-0.25`).
        ggaussb3: -0.25,
        /// `YOEGWWMS%GCOEFF`: precipitation scaling coefficient when `ngauss == 1` [s m-1 / scaled] (`2000.0`).
        gcoeff: 2000.0,
        /// `SUGWWMS ZLAUNCHP(1)`: primary spectral launch pressure \[Pa\] (`45000.0`).
        zlaunchp1: 45_000.0,
        /// `SUGWWMS ZLAUNCHP(2)`: secondary spectral launch pressure \[Pa\] (`70000.0`).
        zlaunchp2: 70_000.0,
        /// `SUGWWMS ZLAUNCHP(3)`: tertiary spectral launch pressure \[Pa\] (`20000.0`).
        zlaunchp3: 20_000.0,
        /// `YOMDYNCORE%RPLRG`: small-planet gravity scaling factor \[1\] (`1.0`).
        rplrg: 1.0,
    ],
    usizes: [
        /// `YOEGWD%NDIFF_STRATO`: stratospheric reduced vertical diffusion mode (`5`).
        ndiff_strato: 5,
        /// `YOEGWWMS%NLAUNCHLEV`: number of spectral launch levels (`1..=3`, default `1`).
        nlaunchlev: 1,
    ],
    i32s: [
        /// `YOEGWWMS%NSLOPE`: small-`m` spectral slope (`-1`, `0`, `1`, `2`, default `1`).
        nslope: 1,
        /// `YOEGWWMS%NGAUSS`: tropical launch-flux modulation mode (`1..=4`, default `2`).
        ngauss: 2,
    ],
    bools: [
        /// `YOEGWD%LRDIFF_STRATO`: reduced vertical diffusion in stratosphere (`false`).
        lrdiff_strato: false,
        /// `YOEGWD%LDIAG_STRATO`: diagnose stratospheric wave momentum fluxes (`false`).
        ldiag_strato: false,
        /// `YOEPHLI%LPHYLIN`: use linearized physics drag `rlpdrag` instead of `gkdrag` (`false`).
        lphylin: false,
        /// `YOEGWWMS%LOZPR`: apply precipitation/latitude launch-flux modulation (`true`).
        lozpr: true,
        /// `YOEGWWMS%LGACALC`: recompute coordinate stretch `ZGAM` for equal bin ratio (`false`).
        lgacalc: false,
        /// `YOEGWWMS%LGSATL`: saturate launch spectrum up to `m_*` (`false`).
        lgsatl: false,
        /// `YOEGWWMS%LGINDL`: make launch saturation factor independent of column location (`false`).
        lgindl: false,
    ]
);

impl Default for GravityWaveConstants {
    #[inline]
    fn default() -> Self {
        DEFAULT_GWD_CONSTANTS
    }
}

impl GravityWaveConstants {
    /// Validate that all scalar fields and mode switches satisfy CY49R1 physical invariants.
    pub fn validate(&self) -> Result<()> {
        macro_rules! check_gwd {
            ($cond:expr, $msg:expr, $($f:ident),+ $(,)?) => {
                $(if !$cond(self.$f) {
                    return Err(FullposError::InvalidArgument(format!(
                        "GravityWaveConstants.{} {}, got {}",
                        stringify!($f),
                        $msg,
                        self.$f
                    )));
                })+
            };
        }

        check_gwd!(
            |v: f64| v.is_finite() && v > 0.0,
            "must be finite and positive",
            grcrit,
            gfrcrit,
            gvsec,
            gssec,
            gtsec,
            grfplm,
            gtenlim,
            breaking_nu_crit,
            sugwd_zpr_pa,
            sugwd_zplim_high_res_pa,
            sugwd_zplim_low_res_pa,
            zcimax,
            zcimin_operational,
            zcimin_simplified,
            zgam,
            zdxa,
            zdxb,
            gcstar,
            gmstar_l1,
            gmstar_l2,
            gmstar_l3,
            gtphygwwms,
            ggaussa,
            zlaunchp1,
            zlaunchp2,
            zlaunchp3,
            rplrg
        );
        check_gwd!(
            |v: f64| v.is_finite() && v >= 0.0,
            "must be finite and non-negative",
            gkdrag,
            gkwake,
            sso_active_hstd_min_m,
            rlpdrag,
            gfluxlaun,
            gfluxlaun2,
            gfluxlaun3,
            gcoeff
        );
        check_gwd!(
            |v: f64| v.is_finite(),
            "must be finite",
            ggaussb1,
            ggaussb2,
            ggaussb3
        );

        let err_arg = |msg: String| Err(FullposError::InvalidArgument(msg));
        if !(self.gptwo == 2.0 || self.gptwo == 3.0) {
            return err_arg(format!(
                "GravityWaveConstants.gptwo must be 2.0 or 3.0, got {}",
                self.gptwo
            ));
        }
        if !matches!(self.nslope, -1 | 0 | 1 | 2) {
            return err_arg(format!(
                "GravityWaveConstants.nslope must be in {{-1, 0, 1, 2}}, got {}",
                self.nslope
            ));
        }
        if !matches!(self.ngauss, 1..=4) {
            return err_arg(format!(
                "GravityWaveConstants.ngauss must be in 1..=4, got {}",
                self.ngauss
            ));
        }
        if !matches!(self.nlaunchlev, 1..=3) {
            return err_arg(format!(
                "GravityWaveConstants.nlaunchlev must be in 1..=3, got {}",
                self.nlaunchlev
            ));
        }
        if !self.sugwd_zsigt.is_finite() || self.sugwd_zsigt <= 0.0 || self.sugwd_zsigt > 1.0 {
            return err_arg(format!(
                "GravityWaveConstants.sugwd_zsigt must be finite and in (0.0, 1.0], got {}",
                self.sugwd_zsigt
            ));
        }
        if self.zcimin_operational >= self.zcimax || self.zcimin_simplified >= self.zcimax {
            return err_arg(format!(
                "GravityWaveConstants requires zcimin_operational ({}) < zcimax ({}) and zcimin_simplified ({}) < zcimax ({})",
                self.zcimin_operational, self.zcimax, self.zcimin_simplified, self.zcimax
            ));
        }
        if self.zdxa >= self.zdxb {
            return err_arg(format!(
                "GravityWaveConstants requires zdxa ({}) < zdxb ({})",
                self.zdxa, self.zdxb
            ));
        }
        Ok(())
    }

    /// Return `true` when every field equals the OpenIFS CY49R1 default bit-for-bit.
    #[inline]
    pub fn is_default(&self) -> bool {
        *self == DEFAULT_GWD_CONSTANTS
    }
}

/// Precomputed constants derived from a validated [`GravityWaveConstants`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ResolvedGravityWaveConstants {
    /// Underlying validated scalar and switch constants.
    pub c: GravityWaveConstants,
    /// Effective orographic gravity-wave drag constant (`rlpdrag` when `lphylin`, else `gkdrag`).
    pub zkdrag: f64,
    /// Multi-level adjusted launch momentum flux `[Pa]` (`SUGWWMS GFLUXLAUNL`).
    pub gfluxlaunl: [f64; 3],
    /// Multi-level adjusted spectral peak wavelength scale `[m]` (`SUGWWMS GMSTAR_L`).
    pub gmstar_l: [f64; 3],
    /// Tropical Gaussian amplification `[1]` (`GGAUSSB`).
    pub ggaussb: [f64; 3],
    /// Launch target pressures `[Pa]` (`ZLAUNCHP`).
    pub zlaunchp: [f64; 3],
}

impl ResolvedGravityWaveConstants {
    /// Validate `c` and precompute effective drag and multi-level spectral launch scaling.
    pub fn new(c: GravityWaveConstants) -> Result<Self> {
        c.validate()?;
        let zkdrag = if c.lphylin { c.rlpdrag } else { c.gkdrag };
        let mut gfluxlaunl = [c.gfluxlaun, c.gfluxlaun2, c.gfluxlaun3];
        let mut gmstar_l = [c.gmstar_l1, c.gmstar_l2, c.gmstar_l3];
        let zlaunchp = [c.zlaunchp1, c.zlaunchp2, c.zlaunchp3];

        // Match `sugwwms.F90:384-396` multi-level spectral launch adjustment.
        if c.nlaunchlev > 1 {
            if c.nslope == 1 {
                gmstar_l[1] = c.gmstar_l1 * (c.zlaunchp1 / c.zlaunchp2).powf(0.25);
                gmstar_l[2] = c.gmstar_l1 * (c.zlaunchp1 / c.zlaunchp3).powf(0.25);
                gfluxlaunl[1] = c.gfluxlaun2 * (c.zlaunchp2 / c.zlaunchp1).powf(0.5);
                gfluxlaunl[2] = c.gfluxlaun3 * (c.zlaunchp3 / c.zlaunchp1).powf(0.5);
            } else if c.nslope == 2 {
                let exp_m = 0.2_f32 as f64;
                let exp_f = 0.6_f32 as f64;
                gmstar_l[1] = c.gmstar_l1 * (c.zlaunchp1 / c.zlaunchp2).powf(exp_m);
                gmstar_l[2] = c.gmstar_l1 * (c.zlaunchp1 / c.zlaunchp3).powf(exp_m);
                gfluxlaunl[1] = c.gfluxlaun2 * (c.zlaunchp2 / c.zlaunchp1).powf(exp_f);
                gfluxlaunl[2] = c.gfluxlaun3 * (c.zlaunchp3 / c.zlaunchp1).powf(exp_f);
            }
        }

        Ok(Self {
            c,
            zkdrag,
            gfluxlaunl,
            gmstar_l,
            ggaussb: [c.ggaussb1, c.ggaussb2, c.ggaussb3],
            zlaunchp,
        })
    }
}

/// Return `true` when kernels can take the compile-time [`DefaultGravityWave`] fast path.
#[inline]
pub fn use_default_gravity_wave(constants: Option<&GravityWaveConstants>) -> bool {
    match constants {
        Some(c) => c.is_default(),
        None => true,
    }
}

/// Precomputed [`CustomGravityWave`] matching OpenIFS CY49R1 defaults bit-for-bit.
#[inline]
pub const fn default_custom_gravity_wave() -> CustomGravityWave {
    CustomGravityWave(ResolvedGravityWaveConstants {
        c: DEFAULT_GWD_CONSTANTS,
        zkdrag: DEFAULT_GWD_CONSTANTS.gkdrag,
        gfluxlaunl: [
            DEFAULT_GWD_CONSTANTS.gfluxlaun,
            DEFAULT_GWD_CONSTANTS.gfluxlaun2,
            DEFAULT_GWD_CONSTANTS.gfluxlaun3,
        ],
        gmstar_l: [
            DEFAULT_GWD_CONSTANTS.gmstar_l1,
            DEFAULT_GWD_CONSTANTS.gmstar_l2,
            DEFAULT_GWD_CONSTANTS.gmstar_l3,
        ],
        ggaussb: [
            DEFAULT_GWD_CONSTANTS.ggaussb1,
            DEFAULT_GWD_CONSTANTS.ggaussb2,
            DEFAULT_GWD_CONSTANTS.ggaussb3,
        ],
        zlaunchp: [
            DEFAULT_GWD_CONSTANTS.zlaunchp1,
            DEFAULT_GWD_CONSTANTS.zlaunchp2,
            DEFAULT_GWD_CONSTANTS.zlaunchp3,
        ],
    })
}

/// Resolve optional [`GravityWaveConstants`] into a validated [`CustomGravityWave`].
#[inline]
pub fn resolve_custom_gravity_wave(
    constants: Option<&GravityWaveConstants>,
) -> Result<CustomGravityWave> {
    if use_default_gravity_wave(constants) {
        return Ok(default_custom_gravity_wave());
    }
    let c = constants.copied().unwrap_or_default();
    Ok(CustomGravityWave(ResolvedGravityWaveConstants::new(c)?))
}

/// Resolve optional thermodynamic and gravity-wave constants into concrete
/// `(&CustomThermo, &CustomGravityWave)` bundles.
macro_rules! dispatch_gwd {
    ($thermo:expr, $gwd:expr, |$tc:ident, $gc:ident| $body:expr) => {{
        let tc_val = fullpos_core::thermo_constants::resolve_custom_thermo($thermo)?;
        let gc_val = crate::gravity_wave::resolve_custom_gravity_wave($gwd)?;
        let $tc = &tc_val;
        let $gc = &gc_val;
        $body
    }};
}
pub(crate) use dispatch_gwd;

// ---------------------------------------------------------------------------
// OpenIFS CY49R1 `SUGWD` / `SUGWWMS` 0-based vertical level indices
// ---------------------------------------------------------------------------

/// 0-based vertical level indices matching OpenIFS CY49R1 `sugwd.F90` and `sugwwms.F90`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct GwdLevels {
    /// Topmost 0-based level defining the low-level flow (`NKTOPG - 1`, `SUGWD`).
    pub nktopg: usize,
    /// Bottom-most 0-based level with `zpm1r < grfplm` (`NGWDTOP - 1`, `SUGWD`).
    pub ngwdtop: usize,
    /// 0-based level index above which tendencies (`k < ngwdlim`) are clamped to `gtenlim`
    /// (`NGWDLIM - 1` when `NGWDLIM >= 1`, else `0`, `SUGWD`).
    pub ngwdlim: usize,
    /// Default 0-based launch level (`nlaunchl[0]`, `SUGWWMS`).
    pub nlaunch: usize,
    /// 0-based launch levels `[450 hPa, 700 hPa, 200 hPa]` (`NLAUNCHL - 1`, `SUGWWMS`).
    pub nlaunchl: [usize; 3],
}

impl GwdLevels {
    /// Clamp all stored indices into `0..nlev` for safe column indexing.
    #[inline]
    pub(crate) fn clamp_for_nlev(self, nlev: usize) -> Self {
        let m = nlev.saturating_sub(1);
        Self {
            nktopg: self.nktopg.min(m),
            ngwdtop: self.ngwdtop.min(m),
            ngwdlim: self.ngwdlim.min(m),
            nlaunch: self.nlaunch.min(m),
            nlaunchl: [
                self.nlaunchl[0].min(m),
                self.nlaunchl[1].min(m),
                self.nlaunchl[2].min(m),
            ],
        }
    }
}

#[inline]
fn gwd_levels_from_fns(
    nlev: usize,
    gc: &CustomGravityWave,
    mut get_pref: impl FnMut(usize) -> f64,
    mut get_zpm1r: impl FnMut(usize) -> f64,
) -> GwdLevels {
    if nlev == 0 {
        return GwdLevels::default();
    }
    let zpr = gc.sugwd_zpr_pa();
    let zsigt = gc.sugwd_zsigt();
    let mut nktopg = nlev - 1;
    for k in (0..nlev).rev() {
        if (get_zpm1r(k) / zpr) >= zsigt {
            nktopg = k;
        }
    }

    let grfplm = gc.grfplm();
    let mut ngwdtop = 0;
    for k in 0..nlev {
        if get_zpm1r(k) < grfplm {
            ngwdtop = k;
        }
    }

    let zplim = if nlev > 19 {
        gc.sugwd_zplim_high_res_pa()
    } else {
        gc.sugwd_zplim_low_res_pa()
    };
    let mut ngwdlim = 0;
    for k in (0..nlev).rev() {
        if get_pref(k) >= zplim {
            ngwdlim = k;
        }
    }

    let zlaunchp = [gc.zlaunchp1(), gc.zlaunchp2(), gc.zlaunchp3()];
    let mut nlaunchl = [nlev.saturating_sub(2); 3];
    for k in (1..nlev).rev() {
        let pk = get_pref(k);
        for il in 0..3 {
            if pk > zlaunchp[il] {
                nlaunchl[il] = k;
            }
        }
    }

    GwdLevels {
        nktopg,
        ngwdtop,
        ngwdlim,
        nlaunch: nlaunchl[0],
        nlaunchl,
    }
}

/// Compute 0-based [`GwdLevels`] from a top-down reference pressure profile `p_ref` \[Pa\]
/// and optional hybrid coordinate half-level coefficients `(pvah, pvbh)` following OpenIFS CY49R1
/// `sugwd.F90` and `sugwwms.F90`.
pub fn compute_gwd_levels_from_pressure(
    p_ref: &[f64],
    pvah: Option<&[f64]>,
    pvbh: Option<&[f64]>,
    constants: Option<&GravityWaveConstants>,
) -> Result<GwdLevels> {
    let nlev = p_ref.len();
    verify_nlev_min("compute_gwd_levels_from_pressure", nlev, 1)?;
    for (k, &pk) in p_ref.iter().enumerate() {
        if !pk.is_finite() || pk < 0.0 {
            return Err(FullposError::InvalidArgument(format!(
                "compute_gwd_levels_from_pressure: p_ref[{k}] must be finite and >= 0, got {pk}"
            )));
        }
    }
    validate_top_down_field(
        "compute_gwd_levels_from_pressure",
        "p_ref",
        p_ref,
        nlev,
        1,
        VerticalOrder::Pressure,
    )?;
    let ab = match (pvah, pvbh) {
        (Some(a), Some(b)) => {
            verify_len("pvah", a, nlev + 1)?;
            verify_len("pvbh", b, nlev + 1)?;
            if a.iter().chain(b.iter()).any(|v| !v.is_finite()) {
                return Err(FullposError::InvalidArgument(
                    "compute_gwd_levels_from_pressure: pvah/pvbh entries must be finite"
                        .to_string(),
                ));
            }
            Some((a, b))
        }
        (None, None) => None,
        _ => {
            return Err(FullposError::InvalidArgument(
                "compute_gwd_levels_from_pressure: pvah and pvbh must both be provided or omitted"
                    .to_string(),
            ));
        }
    };

    dispatch_gwd!(None, constants, |_tc, gc| {
        Ok(gwd_levels_from_fns(
            nlev,
            gc,
            |k| p_ref[k],
            |k| match ab {
                Some((a, b)) => 0.5 * (a[k] + a[k + 1] + gc.sugwd_zpr_pa() * (b[k] + b[k + 1])),
                None => p_ref[k],
            },
        ))
    })
}

#[inline]
pub(crate) fn gwd_levels_from_strided<T: FullposFloat>(
    p: &[T],
    nlev: usize,
    ncol: usize,
    j: usize,
    gc: &CustomGravityWave,
) -> GwdLevels {
    gwd_levels_from_fns(
        nlev,
        gc,
        |k| p[k * ncol + j].to_f64(),
        |k| p[k * ncol + j].to_f64(),
    )
}

#[inline]
pub(crate) fn gwd_levels_from_col(p: &[f64], gc: &CustomGravityWave) -> GwdLevels {
    gwd_levels_from_fns(p.len(), gc, |k| p[k], |k| p[k])
}

// ---------------------------------------------------------------------------
// Internal validation & shared half-level physics helpers
// ---------------------------------------------------------------------------

pub(crate) use crate::convection::{verify_all_lens, verify_len, verify_nlev_min};

#[inline]
pub(crate) fn column_has_finite_levels<T: FullposFloat>(
    slices: &[&[T]],
    nlev: usize,
    ncol: usize,
    j: usize,
) -> bool {
    for &s in slices {
        for k in 0..nlev {
            if !s[k * ncol + j].to_f64().is_finite() {
                return false;
            }
        }
    }
    true
}

#[inline]
pub(crate) fn column_slices_are_finite(slices: &[&[f64]]) -> bool {
    slices.iter().all(|s| s.iter().all(|v| v.is_finite()))
}

#[inline]
pub(crate) fn column_has_finite_scalars<T: FullposFloat>(slices: &[&[T]], j: usize) -> bool {
    slices.iter().all(|s| s[j].to_f64().is_finite())
}

/// Interpolate full-level `(u, v, t)` to half-level interfaces `0..nlev`
/// following `GWDRAG_WMS` / `GWDRAG_WMSS`: index `0` equals level `0`,
/// and index `k in 1..nlev` is the midpoint of levels `k - 1` and `k`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub(crate) fn interpolate_half_level_wind_temp<T: FullposFloat>(
    u: &[T],
    v: &[T],
    t: &[T],
    nlev: usize,
    ncol: usize,
    j: usize,
    u_h: &mut [f64],
    v_h: &mut [f64],
    t_h: &mut [f64],
) {
    u_h[0] = u[j].to_f64();
    v_h[0] = v[j].to_f64();
    t_h[0] = t[j].to_f64();
    for k in 1..nlev {
        let (cur, prev) = (k * ncol + j, (k - 1) * ncol + j);
        u_h[k] = 0.5 * (u[prev].to_f64() + u[cur].to_f64());
        v_h[k] = 0.5 * (v[prev].to_f64() + v[cur].to_f64());
        t_h[k] = 0.5 * (t[prev].to_f64() + t[cur].to_f64());
    }
}

/// Half-level dry air density `rho = p_h / (R_d * T_h)` [kg m-3].
#[inline(always)]
pub(crate) fn half_level_rho(p_h_iface: f64, t_half: f64, inv_rd: f64) -> f64 {
    p_h_iface * inv_rd / t_half
}

/// Dry Brunt-Vaisala frequency squared `N^2` [s-2] from pressure difference `dp = p[k] - p[k-1]`
/// (`GWSETUP` hydrostatic form), clamped at `gssec`.
#[inline(always)]
pub(crate) fn dry_brunt_vaisala_sq_from_dp(
    t_upper: f64,
    t_lower: f64,
    dp: f64,
    rho_half: f64,
    cpd: f64,
    g2_over_cpd: f64,
    gssec: f64,
) -> f64 {
    ((2.0 * g2_over_cpd / (t_lower + t_upper)) * (1.0 - cpd * rho_half * (t_lower - t_upper) / dp))
        .max(gssec)
}

/// Dry Brunt-Vaisala frequency squared `N^2` [s-2] from geopotential difference
/// `dgeom = geom[k] - geom[k-1]` (`GWDRAG_WMS` / `GWDRAG_WMSS`), clamped at `gssec`.
#[inline(always)]
pub(crate) fn dry_brunt_vaisala_sq_from_dgeom(
    t_upper: f64,
    t_lower: f64,
    t_half: f64,
    dgeom: f64,
    cpd: f64,
    g2_over_cpd: f64,
    gssec: f64,
) -> f64 {
    ((g2_over_cpd / t_half) * (1.0 + cpd * (t_lower - t_upper) / dgeom)).max(gssec)
}

/// Populate half-level density `rho_h[1..nlev]` [kg m-3] and Brunt-Vaisala frequency
/// `bvf_h[1..nlev]` [s-1] from full-level geopotential and temperature (`GWDRAG_WMS` / `GWDRAG_WMSS`).
#[inline]
#[allow(clippy::too_many_arguments)]
pub(crate) fn fill_half_level_rho_and_n_from_geom<T: FullposFloat>(
    p_h: &[T],
    t: &[T],
    geom: &[T],
    t_h: &[f64],
    nlev: usize,
    ncol: usize,
    j: usize,
    tc: &CustomThermo,
    gc: &CustomGravityWave,
    rho_h: &mut [f64],
    bvf_h: &mut [f64],
) {
    let inv_rd = 1.0 / tc.rd();
    let cpd = tc.cp_dry();
    let g2_over_cpd = (tc.g() * tc.g()) / cpd;
    let gssec = gc.gssec();
    for k in (1..nlev).rev() {
        let (cur, prev) = (k * ncol + j, (k - 1) * ncol + j);
        let dgeom = geom[cur].to_f64() - geom[prev].to_f64();
        let t_half = t_h[k];
        rho_h[k] = half_level_rho(p_h[cur].to_f64(), t_half, inv_rd);
        bvf_h[k] = dry_brunt_vaisala_sq_from_dgeom(
            t[prev].to_f64(),
            t[cur].to_f64(),
            t_half,
            dgeom,
            cpd,
            g2_over_cpd,
            gssec,
        )
        .sqrt();
    }
}
