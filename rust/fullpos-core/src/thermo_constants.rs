//! Validated runtime thermodynamic and physical constants for FULLPOS crates.
//!
//! Defaults bit-for-bit to ECMWF OpenIFS CY49R1 `YOMCST` constants while
//! allowing callers to override any subset of scalar parameters cleanly.
//!
//! # Cross-Kernel Coupling & Zero-Overhead Dispatch
//! - `c_liquid` (`RCW` by default) is shared between latent heat `folh()`,
//!   moist-enthalpy streaming budgets, and saturation/moist-thermodynamic
//!   kernels; positive-finiteness is enforced by [`ThermodynamicConstants::validate`].
//! - Kernels monomorphize over [`ThermoConstSource`] ([`DefaultThermo`] vs [`CustomThermo`])
//!   so default runs compile to compile-time `YOMCST` constants with zero branching or register pressure.

use crate::constants::{
    BOLTON_LCL_DENOM, BOLTON_LCL_T_OFFSET, ES_TRIPLE_POINT, R3IES, R3LES, R4IES, R4LES, RALPD,
    RALPW, RBETD, RBETW, RCPD, RCPV, RCS, RCW, RD, RESTT, RETV, RG, RGAMD, RGAMW, RKAPPA, RLMLT,
    RLSTT, RLVTT, RPSUR, RTICE_OFFSET, RTT, RV, TOPPRES,
};
use crate::runtime_config;
use crate::{FullposError, Result};

/// Validated thermodynamic and gravitational constants for atmospheric vertical and physics kernels.
///
/// Defaults bit-for-bit to ECMWF OpenIFS CY49R1 `YOMCST`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ThermodynamicConstants {
    /// Dry-air specific gas constant `R_d` [J kg-1 K-1] (`YOMCST::RD`).
    pub rd: f64,
    /// Water-vapor specific gas constant `R_v` [J kg-1 K-1] (`YOMCST::RV`).
    pub rv: f64,
    /// Virtual temperature moisture factor `R_v / R_d - 1` \[1\] (`YOMCST::RETV`).
    pub retv: f64,
    /// Gravitational acceleration `g` [m s-2] (`YOMCST::RG`).
    pub g: f64,
    /// Specific heat capacity of dry air at constant pressure `c_pd` [J kg-1 K-1] (`YOMCST::RCPD`).
    pub cp_dry: f64,
    /// Specific heat capacity of water vapor at constant pressure `c_pv` [J kg-1 K-1] (`YOMCST::RCPV`).
    pub cp_vapor: f64,
    /// Specific heat capacity of liquid water `c_w` [J kg-1 K-1] (`YOMCST::RCW`).
    pub c_liquid: f64,
    /// Latent heat of vaporization at `t_ref` [J kg-1] (`YOMCST::RLVTT`).
    pub lv: f64,
    /// Reference temperature `T_ref` \[K\] (`YOMCST::RTT = 273.16`).
    pub t_ref: f64,
    /// Top pressure threshold for vertical coordinate `TOPPRES` \[Pa\] (`0.1`).
    pub top_pressure: f64,
    /// ICAO standard-atmosphere sea-level reference pressure `P0_std` \[Pa\] (`SUSTA` / `RPSUR = 101325.0`).
    pub standard_surface_pressure: f64,
    /// Triple-point saturation vapor pressure `e_s(T_ref)` \[Pa\] (`YOETHF`, `611.21`).
    pub es_triple_point: f64,
    /// Tetens numerator coefficient over liquid water (`YOETHF::R3LES = 17.502`).
    pub r3les: f64,
    /// Tetens temperature offset over liquid water \[K\] (`YOETHF::R4LES = 32.19`).
    pub r4les: f64,
    /// Tetens numerator coefficient over ice (`YOETHF::R3IES = 22.587`).
    pub r3ies: f64,
    /// Tetens temperature offset over ice \[K\] (`YOETHF::R4IES = -0.7`).
    pub r4ies: f64,
    /// Mixed-phase cloud ice threshold offset below `T_ref` \[K\] (`YOETHF::RTWAT - YOETHF::RTICE = 23.0`).
    pub rtice_offset: f64,
    /// Bolton (1980) LCL temperature offset \[K\] (`56.0`).
    pub bolton_lcl_t_offset: f64,
    /// Bolton (1980) LCL logarithmic denominator \[K\] (`800.0`).
    pub bolton_lcl_denom: f64,
}

impl Default for ThermodynamicConstants {
    #[inline]
    fn default() -> Self {
        Self {
            rd: RD,
            rv: RV,
            retv: RETV,
            g: RG,
            cp_dry: RCPD,
            cp_vapor: RCPV,
            c_liquid: RCW,
            lv: RLVTT,
            t_ref: RTT,
            top_pressure: TOPPRES,
            standard_surface_pressure: RPSUR,
            es_triple_point: ES_TRIPLE_POINT,
            r3les: R3LES,
            r4les: R4LES,
            r3ies: R3IES,
            r4ies: R4IES,
            rtice_offset: RTICE_OFFSET,
            bolton_lcl_t_offset: BOLTON_LCL_T_OFFSET,
            bolton_lcl_denom: BOLTON_LCL_DENOM,
        }
    }
}

impl ThermodynamicConstants {
    /// Construct a validated `ThermodynamicConstants` from optional field overrides.
    ///
    /// When `retv` is `None`, it is derived consistently as `rv / rd - 1.0`.
    #[allow(clippy::too_many_arguments)]
    pub fn from_overrides(
        rd: Option<f64>,
        rv: Option<f64>,
        retv: Option<f64>,
        g: Option<f64>,
        cp_dry: Option<f64>,
        cp_vapor: Option<f64>,
        c_liquid: Option<f64>,
        lv: Option<f64>,
        t_ref: Option<f64>,
    ) -> Result<Self> {
        Self::from_overrides_full(rd, rv, retv, g, cp_dry, cp_vapor, c_liquid, lv, t_ref, None)
    }

    /// Construct a validated `ThermodynamicConstants` from all optional field overrides
    /// including `top_pressure`.
    ///
    /// When `retv` is `None`, it is derived consistently as `rv / rd - 1.0`.
    #[allow(clippy::too_many_arguments)]
    pub fn from_overrides_full(
        rd: Option<f64>,
        rv: Option<f64>,
        retv: Option<f64>,
        g: Option<f64>,
        cp_dry: Option<f64>,
        cp_vapor: Option<f64>,
        c_liquid: Option<f64>,
        lv: Option<f64>,
        t_ref: Option<f64>,
        top_pressure: Option<f64>,
    ) -> Result<Self> {
        Self::from_overrides_all(
            rd,
            rv,
            retv,
            g,
            cp_dry,
            cp_vapor,
            c_liquid,
            lv,
            t_ref,
            top_pressure,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )
    }

    /// Construct a validated `ThermodynamicConstants` from all optional field overrides
    /// including `top_pressure`, `standard_surface_pressure`, and Tetens/triple-point parameters.
    ///
    /// When `retv` is `None`, it is derived consistently as `rv / rd - 1.0`.
    #[allow(clippy::too_many_arguments)]
    pub fn from_overrides_all(
        rd: Option<f64>,
        rv: Option<f64>,
        retv: Option<f64>,
        g: Option<f64>,
        cp_dry: Option<f64>,
        cp_vapor: Option<f64>,
        c_liquid: Option<f64>,
        lv: Option<f64>,
        t_ref: Option<f64>,
        top_pressure: Option<f64>,
        standard_surface_pressure: Option<f64>,
        es_triple_point: Option<f64>,
        r3les: Option<f64>,
        r4les: Option<f64>,
        r3ies: Option<f64>,
        r4ies: Option<f64>,
        rtice_offset: Option<f64>,
    ) -> Result<Self> {
        Self::from_overrides_extended(
            rd,
            rv,
            retv,
            g,
            cp_dry,
            cp_vapor,
            c_liquid,
            lv,
            t_ref,
            top_pressure,
            standard_surface_pressure,
            es_triple_point,
            r3les,
            r4les,
            r3ies,
            r4ies,
            rtice_offset,
            None,
            None,
        )
    }

    /// Construct a validated `ThermodynamicConstants` from all optional field overrides
    /// including Bolton (1980) LCL parameters.
    #[allow(clippy::too_many_arguments)]
    pub fn from_overrides_extended(
        rd: Option<f64>,
        rv: Option<f64>,
        retv: Option<f64>,
        g: Option<f64>,
        cp_dry: Option<f64>,
        cp_vapor: Option<f64>,
        c_liquid: Option<f64>,
        lv: Option<f64>,
        t_ref: Option<f64>,
        top_pressure: Option<f64>,
        standard_surface_pressure: Option<f64>,
        es_triple_point: Option<f64>,
        r3les: Option<f64>,
        r4les: Option<f64>,
        r3ies: Option<f64>,
        r4ies: Option<f64>,
        rtice_offset: Option<f64>,
        bolton_lcl_t_offset: Option<f64>,
        bolton_lcl_denom: Option<f64>,
    ) -> Result<Self> {
        let rd_val = rd.unwrap_or(RD);
        let rv_val = rv.unwrap_or(RV);
        let retv_val = match retv {
            Some(v) => v,
            None => {
                if !rd_val.is_finite() || rd_val <= 0.0 {
                    return Err(FullposError::InvalidArgument(format!(
                        "ThermodynamicConstants.rd must be finite and positive, got {rd_val}"
                    )));
                }
                if !rv_val.is_finite() || rv_val <= 0.0 {
                    return Err(FullposError::InvalidArgument(format!(
                        "ThermodynamicConstants.rv must be finite and positive, got {rv_val}"
                    )));
                }
                rv_val / rd_val - 1.0
            }
        };
        let out = Self {
            rd: rd_val,
            rv: rv_val,
            retv: retv_val,
            g: g.unwrap_or(RG),
            cp_dry: cp_dry.unwrap_or(RCPD),
            cp_vapor: cp_vapor.unwrap_or(RCPV),
            c_liquid: c_liquid.unwrap_or(RCW),
            lv: lv.unwrap_or(RLVTT),
            t_ref: t_ref.unwrap_or(RTT),
            top_pressure: top_pressure.unwrap_or(TOPPRES),
            standard_surface_pressure: standard_surface_pressure.unwrap_or(RPSUR),
            es_triple_point: es_triple_point.unwrap_or(ES_TRIPLE_POINT),
            r3les: r3les.unwrap_or(R3LES),
            r4les: r4les.unwrap_or(R4LES),
            r3ies: r3ies.unwrap_or(R3IES),
            r4ies: r4ies.unwrap_or(R4IES),
            rtice_offset: rtice_offset.unwrap_or(RTICE_OFFSET),
            bolton_lcl_t_offset: bolton_lcl_t_offset.unwrap_or(BOLTON_LCL_T_OFFSET),
            bolton_lcl_denom: bolton_lcl_denom.unwrap_or(BOLTON_LCL_DENOM),
        };
        out.validate()?;
        Ok(out)
    }

    /// Return a validated copy with Bolton (1980) LCL parameters overridden.
    pub fn with_bolton_lcl(mut self, t_offset: f64, denom: f64) -> Result<Self> {
        self.bolton_lcl_t_offset = t_offset;
        self.bolton_lcl_denom = denom;
        self.validate()?;
        Ok(self)
    }

    /// Return a validated copy with `top_pressure` overridden.
    pub fn with_top_pressure(mut self, top_pressure: f64) -> Result<Self> {
        self.top_pressure = top_pressure;
        self.validate()?;
        Ok(self)
    }

    /// Return a validated copy with `standard_surface_pressure` overridden.
    pub fn with_standard_surface_pressure(
        mut self,
        standard_surface_pressure: f64,
    ) -> Result<Self> {
        self.standard_surface_pressure = standard_surface_pressure;
        self.validate()?;
        Ok(self)
    }

    /// Validate that every thermodynamic constant is finite and satisfies physical bound invariants.
    ///
    /// Called automatically by [`ThermodynamicConstants::from_overrides`] and before kernel
    /// entry so invalid overrides fail early with `FullposError::InvalidArgument`.
    pub fn validate(&self) -> Result<()> {
        for (name, val) in [
            ("rd", self.rd),
            ("rv", self.rv),
            ("retv", self.retv),
            ("g", self.g),
            ("cp_dry", self.cp_dry),
            ("cp_vapor", self.cp_vapor),
            ("c_liquid", self.c_liquid),
            ("lv", self.lv),
            ("t_ref", self.t_ref),
            ("top_pressure", self.top_pressure),
            ("standard_surface_pressure", self.standard_surface_pressure),
            ("es_triple_point", self.es_triple_point),
            ("r3les", self.r3les),
            ("r3ies", self.r3ies),
            ("rtice_offset", self.rtice_offset),
            ("bolton_lcl_denom", self.bolton_lcl_denom),
        ] {
            if !val.is_finite() || val <= 0.0 {
                return Err(FullposError::InvalidArgument(format!(
                    "ThermodynamicConstants.{name} must be finite and positive, got {val}"
                )));
            }
        }
        if !self.bolton_lcl_t_offset.is_finite()
            || self.bolton_lcl_t_offset <= 0.0
            || self.bolton_lcl_t_offset >= self.t_ref
        {
            return Err(FullposError::InvalidArgument(format!(
                "ThermodynamicConstants.bolton_lcl_t_offset must be finite and in (0, t_ref={}), got {}",
                self.t_ref, self.bolton_lcl_t_offset
            )));
        }
        for (name, val) in [("r4les", self.r4les), ("r4ies", self.r4ies)] {
            if !val.is_finite() {
                return Err(FullposError::InvalidArgument(format!(
                    "ThermodynamicConstants.{name} must be finite, got {val}"
                )));
            }
        }
        if self.t_ref <= self.r4les + 1.0 {
            return Err(FullposError::InvalidArgument(format!(
                "ThermodynamicConstants requires t_ref > r4les + 1.0, got t_ref={}, r4les={}",
                self.t_ref, self.r4les
            )));
        }
        if self.t_ref <= self.r4ies + 1.0 {
            return Err(FullposError::InvalidArgument(format!(
                "ThermodynamicConstants requires t_ref > r4ies + 1.0, got t_ref={}, r4ies={}",
                self.t_ref, self.r4ies
            )));
        }
        Ok(())
    }

    /// Return `true` when every field equals the OpenIFS CY49R1 `YOMCST`/`YOETHF` default bit-for-bit.
    #[inline]
    pub fn is_default(&self) -> bool {
        self.rd == RD
            && self.rv == RV
            && self.retv == RETV
            && self.g == RG
            && self.cp_dry == RCPD
            && self.cp_vapor == RCPV
            && self.c_liquid == RCW
            && self.lv == RLVTT
            && self.t_ref == RTT
            && self.top_pressure == TOPPRES
            && self.standard_surface_pressure == RPSUR
            && self.es_triple_point == ES_TRIPLE_POINT
            && self.r3les == R3LES
            && self.r4les == R4LES
            && self.r3ies == R3IES
            && self.r4ies == R4IES
            && self.rtice_offset == RTICE_OFFSET
            && self.bolton_lcl_t_offset == BOLTON_LCL_T_OFFSET
            && self.bolton_lcl_denom == BOLTON_LCL_DENOM
    }

    /// Resolve effective top pressure threshold (`self.top_pressure` if explicitly overridden,
    /// otherwise `runtime_config::top_pressure_pa()`).
    #[inline]
    pub fn effective_top_pressure(&self) -> f64 {
        if self.top_pressure != TOPPRES {
            self.top_pressure
        } else {
            runtime_config::top_pressure_pa()
        }
    }

    /// Return `true` when every constant (including runtime `top_pressure_pa`) equals the
    /// OpenIFS CY49R1 `YOMCST` default bit-for-bit.
    #[inline]
    pub fn is_effective_default(&self) -> bool {
        self.is_default() && runtime_config::top_pressure_pa() == TOPPRES
    }

    /// Dry-air Poisson exponent `R_d / c_pd` \[1\].
    #[inline]
    pub fn rkappa(&self) -> f64 {
        self.rd / self.cp_dry
    }

    /// Prepare internal precomputed custom-constant state after validation.
    #[inline]
    pub fn into_custom(self) -> Result<CustomThermo> {
        self.validate()?;
        Ok(CustomThermo::new(self))
    }

    /// Prepare custom-constant state with effective runtime `top_pressure_pa` materialized so
    /// hot inner loops read `self.c.top_pressure` directly without an atomic load or branch.
    #[inline]
    pub fn into_effective_custom(mut self) -> Result<CustomThermo> {
        self.validate()?;
        self.top_pressure = self.effective_top_pressure();
        Ok(CustomThermo::new(self))
    }
}

/// Return `true` when kernels can take the compile-time [`DefaultThermo`] fast path.
#[inline]
pub fn use_default_thermo(constants: Option<&ThermodynamicConstants>) -> bool {
    match constants {
        Some(c) => c.is_effective_default(),
        None => runtime_config::top_pressure_pa() == TOPPRES,
    }
}

/// Resolve optional [`ThermodynamicConstants`] into a validated [`CustomThermo`].
#[inline]
pub fn resolve_custom_thermo(constants: Option<&ThermodynamicConstants>) -> Result<CustomThermo> {
    match constants {
        Some(c) if !c.is_effective_default() => c.into_effective_custom(),
        None if runtime_config::top_pressure_pa() != TOPPRES => {
            ThermodynamicConstants::default().into_effective_custom()
        }
        _ => Ok(default_custom_thermo()),
    }
}

/// Return the [`CustomThermo`] corresponding to CY49R1 `YOMCST` defaults.
#[inline]
pub fn default_custom_thermo() -> CustomThermo {
    CustomThermo::new(ThermodynamicConstants::default())
}

/// Zero-overhead abstraction over compile-time `YOMCST` defaults vs runtime overrides.
///
/// Monomorphizing kernels over `C: ThermoConstSource` ensures the `constants = None`
/// / `ThermodynamicConstants::default()` path compiles to identical instructions with
/// zero extra register pressure or branches.
pub trait ThermoConstSource: Copy + Sync {
    fn rd(self) -> f64;
    fn rv(self) -> f64;
    fn retv(self) -> f64;
    fn g(self) -> f64;
    fn cp_dry(self) -> f64;
    fn cp_vapor(self) -> f64;
    fn c_liquid(self) -> f64;
    fn lv(self) -> f64;
    fn t_ref(self) -> f64;
    fn top_pressure(self) -> f64;
    fn standard_surface_pressure(self) -> f64;
    fn es_triple_point(self) -> f64;
    fn r3les(self) -> f64;
    fn r4les(self) -> f64;
    fn r3ies(self) -> f64;
    fn r4ies(self) -> f64;
    fn rtice_offset(self) -> f64;
    fn inv_rtice_span(self) -> f64;
    fn bolton_lcl_t_offset(self) -> f64;
    fn bolton_lcl_denom(self) -> f64;

    fn rkappa(self) -> f64;
    fn r2es(self) -> f64;
    fn ralpw(self) -> f64;
    fn rbetw(self) -> f64;
    fn rgamw(self) -> f64;
    fn ralpd(self) -> f64;
    fn rbetd(self) -> f64;
    fn rgamd(self) -> f64;
    fn retv_explicit(self) -> bool;

    #[inline(always)]
    fn r_moist(self, q: f64) -> f64 {
        if self.retv_explicit() {
            self.rd() * (1.0 + self.retv() * q)
        } else {
            self.rd() + (self.rv() - self.rd()) * q
        }
    }

    #[inline(always)]
    fn cp_moist(self, q: f64) -> f64 {
        self.cp_dry() + (self.cp_vapor() - self.cp_dry()) * q
    }

    #[inline(always)]
    fn gprcp_point(self, q: f64) -> (f64, f64, f64) {
        let r = self.r_moist(q);
        let cp = self.cp_moist(q);
        (r, cp, r / cp)
    }

    #[inline(always)]
    fn folh(self, t: f64, delta: f64) -> f64 {
        let dt = t - self.t_ref();
        self.lv()
            + (self.cp_vapor() - self.c_liquid()) * dt
            + delta * (RLMLT + (self.c_liquid() - RCS) * dt)
    }

    #[inline(always)]
    fn ctv_retv_exact(self) -> f64 {
        if self.retv_explicit() {
            self.retv()
        } else {
            (self.rv() - self.rd()) / self.rd()
        }
    }

    #[inline(always)]
    fn ctv_to_virtual(self, t: f64, q: f64) -> f64 {
        t * (1.0 + self.ctv_retv_exact() * q)
    }

    #[inline(always)]
    fn ctv_to_dry(self, tv: f64, q: f64) -> f64 {
        if self.retv_explicit() {
            tv / (1.0 + self.retv() * q)
        } else {
            let zr = self.rd() + (self.rv() - self.rd()) * q;
            self.rd() * tv / zr
        }
    }
}

/// Zero-sized compile-time OpenIFS CY49R1 `YOMCST` constant provider.
#[derive(Debug, Clone, Copy)]
pub struct DefaultThermo;

impl ThermoConstSource for DefaultThermo {
    #[inline(always)]
    fn rd(self) -> f64 {
        RD
    }
    #[inline(always)]
    fn rv(self) -> f64 {
        RV
    }
    #[inline(always)]
    fn retv(self) -> f64 {
        RETV
    }
    #[inline(always)]
    fn g(self) -> f64 {
        RG
    }
    #[inline(always)]
    fn cp_dry(self) -> f64 {
        RCPD
    }
    #[inline(always)]
    fn cp_vapor(self) -> f64 {
        RCPV
    }
    #[inline(always)]
    fn c_liquid(self) -> f64 {
        RCW
    }
    #[inline(always)]
    fn lv(self) -> f64 {
        RLVTT
    }
    #[inline(always)]
    fn t_ref(self) -> f64 {
        RTT
    }
    #[inline(always)]
    fn top_pressure(self) -> f64 {
        TOPPRES
    }
    #[inline(always)]
    fn standard_surface_pressure(self) -> f64 {
        RPSUR
    }
    #[inline(always)]
    fn es_triple_point(self) -> f64 {
        ES_TRIPLE_POINT
    }
    #[inline(always)]
    fn r3les(self) -> f64 {
        R3LES
    }
    #[inline(always)]
    fn r4les(self) -> f64 {
        R4LES
    }
    #[inline(always)]
    fn r3ies(self) -> f64 {
        R3IES
    }
    #[inline(always)]
    fn r4ies(self) -> f64 {
        R4IES
    }
    #[inline(always)]
    fn rtice_offset(self) -> f64 {
        RTICE_OFFSET
    }
    #[inline(always)]
    fn inv_rtice_span(self) -> f64 {
        1.0 / RTICE_OFFSET
    }
    #[inline(always)]
    fn bolton_lcl_t_offset(self) -> f64 {
        BOLTON_LCL_T_OFFSET
    }
    #[inline(always)]
    fn bolton_lcl_denom(self) -> f64 {
        BOLTON_LCL_DENOM
    }
    #[inline(always)]
    fn rkappa(self) -> f64 {
        RKAPPA
    }
    #[inline(always)]
    fn r2es(self) -> f64 {
        ES_TRIPLE_POINT * RD / RV
    }
    #[inline(always)]
    fn ralpw(self) -> f64 {
        RALPW
    }
    #[inline(always)]
    fn rbetw(self) -> f64 {
        RBETW
    }
    #[inline(always)]
    fn rgamw(self) -> f64 {
        RGAMW
    }
    #[inline(always)]
    fn ralpd(self) -> f64 {
        RALPD
    }
    #[inline(always)]
    fn rbetd(self) -> f64 {
        RBETD
    }
    #[inline(always)]
    fn rgamd(self) -> f64 {
        RGAMD
    }
    #[inline(always)]
    fn retv_explicit(self) -> bool {
        false
    }
}

/// Precomputed runtime constant provider for non-default [`ThermodynamicConstants`].
#[derive(Debug, Clone, Copy)]
pub struct CustomThermo {
    pub c: ThermodynamicConstants,
    pub rkappa: f64,
    pub r2es: f64,
    pub inv_rtice_span: f64,
    pub ralpw: f64,
    pub rbetw: f64,
    pub rgamw: f64,
    pub ralpd: f64,
    pub rbetd: f64,
    pub rgamd: f64,
    pub retv_explicit: bool,
}

impl CustomThermo {
    fn new(c: ThermodynamicConstants) -> Self {
        let rkappa = c.rd / c.cp_dry;
        let r2es = c.es_triple_point * c.rd / c.rv;
        let inv_rtice_span = 1.0 / c.rtice_offset;
        let retv_explicit = c.retv != c.rv / c.rd - 1.0;

        let (ralpw, rbetw, rgamw, ralpd, rbetd, rgamd) = if c.c_liquid == RCW
            && c.cp_vapor == RCPV
            && c.rv == RV
            && c.lv == RLVTT
            && c.t_ref == RTT
        {
            (RALPW, RBETW, RGAMW, RALPD, RBETD, RGAMD)
        } else {
            let rgamw = (c.c_liquid - c.cp_vapor) / c.rv;
            let rbetw = c.lv / c.rv + rgamw * c.t_ref;
            let ralpw = RESTT.ln() + rbetw / c.t_ref + rgamw * c.t_ref.ln();

            let rgams = (RCS - c.cp_vapor) / c.rv;
            let rbets = if c.lv == RLVTT {
                RLSTT / c.rv + rgams * c.t_ref
            } else {
                (c.lv + RLMLT) / c.rv + rgams * c.t_ref
            };
            let ralps = RESTT.ln() + rbets / c.t_ref + rgams * c.t_ref.ln();

            (
                ralpw,
                rbetw,
                rgamw,
                ralps - ralpw,
                rbets - rbetw,
                rgams - rgamw,
            )
        };

        Self {
            c,
            rkappa,
            r2es,
            inv_rtice_span,
            ralpw,
            rbetw,
            rgamw,
            ralpd,
            rbetd,
            rgamd,
            retv_explicit,
        }
    }
}

impl ThermoConstSource for CustomThermo {
    #[inline(always)]
    fn rd(self) -> f64 {
        self.c.rd
    }
    #[inline(always)]
    fn rv(self) -> f64 {
        self.c.rv
    }
    #[inline(always)]
    fn retv(self) -> f64 {
        self.c.retv
    }
    #[inline(always)]
    fn g(self) -> f64 {
        self.c.g
    }
    #[inline(always)]
    fn cp_dry(self) -> f64 {
        self.c.cp_dry
    }
    #[inline(always)]
    fn cp_vapor(self) -> f64 {
        self.c.cp_vapor
    }
    #[inline(always)]
    fn c_liquid(self) -> f64 {
        self.c.c_liquid
    }
    #[inline(always)]
    fn lv(self) -> f64 {
        self.c.lv
    }
    #[inline(always)]
    fn t_ref(self) -> f64 {
        self.c.t_ref
    }
    #[inline(always)]
    fn top_pressure(self) -> f64 {
        self.c.top_pressure
    }
    #[inline(always)]
    fn standard_surface_pressure(self) -> f64 {
        self.c.standard_surface_pressure
    }
    #[inline(always)]
    fn es_triple_point(self) -> f64 {
        self.c.es_triple_point
    }
    #[inline(always)]
    fn r3les(self) -> f64 {
        self.c.r3les
    }
    #[inline(always)]
    fn r4les(self) -> f64 {
        self.c.r4les
    }
    #[inline(always)]
    fn r3ies(self) -> f64 {
        self.c.r3ies
    }
    #[inline(always)]
    fn r4ies(self) -> f64 {
        self.c.r4ies
    }
    #[inline(always)]
    fn rtice_offset(self) -> f64 {
        self.c.rtice_offset
    }
    #[inline(always)]
    fn inv_rtice_span(self) -> f64 {
        self.inv_rtice_span
    }
    #[inline(always)]
    fn bolton_lcl_t_offset(self) -> f64 {
        self.c.bolton_lcl_t_offset
    }
    #[inline(always)]
    fn bolton_lcl_denom(self) -> f64 {
        self.c.bolton_lcl_denom
    }
    #[inline(always)]
    fn rkappa(self) -> f64 {
        self.rkappa
    }
    #[inline(always)]
    fn r2es(self) -> f64 {
        self.r2es
    }
    #[inline(always)]
    fn ralpw(self) -> f64 {
        self.ralpw
    }
    #[inline(always)]
    fn rbetw(self) -> f64 {
        self.rbetw
    }
    #[inline(always)]
    fn rgamw(self) -> f64 {
        self.rgamw
    }
    #[inline(always)]
    fn ralpd(self) -> f64 {
        self.ralpd
    }
    #[inline(always)]
    fn rbetd(self) -> f64 {
        self.rbetd
    }
    #[inline(always)]
    fn rgamd(self) -> f64 {
        self.rgamd
    }
    #[inline(always)]
    fn retv_explicit(self) -> bool {
        self.retv_explicit
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_and_custom_thermo_sources_match() {
        let def = ThermodynamicConstants::default();
        assert!(def.is_default());
        assert!(use_default_thermo(Some(&def)));

        let custom = default_custom_thermo();
        assert_eq!(custom.rd(), DefaultThermo.rd());
        assert_eq!(custom.rv(), DefaultThermo.rv());
        assert_eq!(custom.rkappa(), DefaultThermo.rkappa());
        assert_eq!(custom.r2es(), DefaultThermo.r2es());
        assert!((custom.folh(280.0, 0.0) - DefaultThermo.folh(280.0, 0.0)).abs() == 0.0);

        let resolved = resolve_custom_thermo(None).unwrap();
        assert_eq!(resolved.c.top_pressure, def.effective_top_pressure());

        let invalid = ThermodynamicConstants::from_overrides(
            Some(-1.0),
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        );
        assert!(invalid.is_err());

        assert_eq!(def.es_triple_point, ES_TRIPLE_POINT);
        assert_eq!(def.r3les, R3LES);
        assert_eq!(def.r4les, R4LES);
        assert_eq!(def.r3ies, R3IES);
        assert_eq!(def.r4ies, R4IES);
        assert_eq!(def.rtice_offset, RTICE_OFFSET);
        assert_eq!(DefaultThermo.es_triple_point(), ES_TRIPLE_POINT);
        assert_eq!(DefaultThermo.r3les(), R3LES);
        assert_eq!(DefaultThermo.r4les(), R4LES);
        assert_eq!(DefaultThermo.r3ies(), R3IES);
        assert_eq!(DefaultThermo.r4ies(), R4IES);
        assert_eq!(DefaultThermo.rtice_offset(), RTICE_OFFSET);
        assert_eq!(DefaultThermo.inv_rtice_span(), 1.0 / RTICE_OFFSET);

        let tetens_custom = ThermodynamicConstants::from_overrides_all(
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            Some(612.0),
            Some(17.6),
            Some(30.0),
            Some(22.5),
            Some(-1.0),
            Some(20.0),
        )
        .unwrap();
        assert!(!tetens_custom.is_default());
        let tc_src = tetens_custom.into_custom().unwrap();
        assert_eq!(tc_src.es_triple_point(), 612.0);
        assert_eq!(tc_src.r2es(), 612.0 * RD / RV);
        assert_eq!(tc_src.r3les(), 17.6);
        assert_eq!(tc_src.r4les(), 30.0);
        assert_eq!(tc_src.r3ies(), 22.5);
        assert_eq!(tc_src.r4ies(), -1.0);
        assert_eq!(tc_src.rtice_offset(), 20.0);
        assert_eq!(tc_src.inv_rtice_span(), 1.0 / 20.0);

        for bad in [
            ThermodynamicConstants {
                es_triple_point: 0.0,
                ..def
            },
            ThermodynamicConstants {
                rtice_offset: -1.0,
                ..def
            },
            ThermodynamicConstants { r3les: 0.0, ..def },
            ThermodynamicConstants { r3ies: 0.0, ..def },
            ThermodynamicConstants {
                r4les: f64::NAN,
                ..def
            },
            ThermodynamicConstants {
                r4ies: f64::INFINITY,
                ..def
            },
            ThermodynamicConstants { r4les: RTT, ..def },
            ThermodynamicConstants {
                r4ies: RTT - 0.5,
                ..def
            },
            ThermodynamicConstants {
                bolton_lcl_t_offset: 0.0,
                ..def
            },
            ThermodynamicConstants {
                bolton_lcl_t_offset: RTT,
                ..def
            },
            ThermodynamicConstants {
                bolton_lcl_denom: -10.0,
                ..def
            },
        ] {
            assert!(bad.validate().is_err());
        }

        let bolton = def.with_bolton_lcl(58.0, 820.0).unwrap();
        assert!(!bolton.is_default());
        assert_eq!(bolton.bolton_lcl_t_offset, 58.0);
        assert_eq!(bolton.bolton_lcl_denom, 820.0);
    }
}
