//! ECMWF OpenIFS CY49R1 moist thermodynamic primitives, `SATUR`, `CUADJTQ`, and derived diagnostics.
//!
//! Covers:
//! - `yoethf.F90` / `fcttre.func.h` / `yoephli.F90` saturation constants and statement functions
//! - `satur.F90` (`satur_point`, `saturation_state_point`, `satur_batch`)
//! - `cuadjtq.F90` (`cuadjtq_point`, `cuadjtq_batch`) across modes `0..=6` with standard and
//!   regularized linearized physics (`ldphylin = true`)
//! - Derived moist diagnostics (`wet_bulb_temperature_*`, `lcl_*`, `qsupersatclip_*`)
//! - Runtime-overridable [`MoistThermoConstants`] (`*_with_moist_constants`)
//!
//! All primitives monomorphize over [`ThermoConstSource`] ([`DefaultThermo`] vs [`CustomThermo`])
//! and `MoistConstSource` (`DefaultMoist` vs `CustomMoist`), preserving backward-compatible
//! re-exports from `fullpos_core::thermo`.

pub use fullpos_core::thermo::*;
pub use fullpos_core::ThermodynamicConstants;

use fullpos_core::constants::{RCPD, RD, RLMLT, RLSTT, RLVTT, RTT, RV};
use fullpos_core::fast_math::{fast_exp_f64, fast_ln_f64};
use fullpos_core::streaming::{should_parallelize, STREAM_TILE_COLS};
use fullpos_core::thermo_constants::{
    resolve_custom_thermo, use_default_thermo, CustomThermo, DefaultThermo, ThermoConstSource,
};
use fullpos_core::{FullposError, FullposFloat, Result};
use rayon::prelude::*;

use crate::execution::eval_pointwise_tiled;

// ---------------------------------------------------------------------------
// OpenIFS CY49R1 `YOETHF` / `YOEPHLI` constants
// ---------------------------------------------------------------------------

/// `YOETHF::R2ES = ES_TRIPLE_POINT * RD / RV` \[Pa\] (`suethf.F90`).
pub const R2ES: f64 = ES_TRIPLE_POINT * RD / RV;
/// `YOETHF::R5LES = R3LES * (RTT - R4LES)` \[K\].
pub const R5LES: f64 = R3LES * (RTT - R4LES);
/// `YOETHF::R5IES = R3IES * (RTT - R4IES)` \[K\].
pub const R5IES: f64 = R3IES * (RTT - R4IES);
/// `YOETHF::RALVDCP = RLVTT / RCPD` \[K\].
pub const RALVDCP: f64 = RLVTT / RCPD;
/// `YOETHF::RALSDCP = RLSTT / RCPD` \[K\].
pub const RALSDCP: f64 = RLSTT / RCPD;
/// `YOETHF::R5ALVCP = R5LES * RLVTT / RCPD` [K^2].
pub const R5ALVCP: f64 = R5LES * RLVTT / RCPD;
/// `YOETHF::R5ALSCP = R5IES * RLSTT / RCPD` [K^2].
pub const R5ALSCP: f64 = R5IES * RLSTT / RCPD;
/// Liquid water threshold temperature \[K\] (`YOETHF::RTWAT = RTT`).
pub const RTWAT: f64 = RTT;
/// Ice threshold temperature for mixed-phase cloud \[K\] (`YOETHF::RTICE = RTT - 23.0`).
pub const RTICE: f64 = RTT - RTICE_OFFSET;
/// Ice threshold temperature for convective mixed phase \[K\] (`YOETHF::RTICECU = RTT - 23.0`).
pub const RTICECU: f64 = RTT - RTICE_OFFSET;
/// Reciprocal mixed-phase temperature span `1 / (RTWAT - RTICECU)` [K-1].
pub const RTWAT_RTICECU_R: f64 = 1.0 / (RTWAT - RTICECU);
/// Maximum `e_s / p` ratio before saturation specific humidity clamping (`satur.F90::ZQMAX`).
pub const ZQMAX: f64 = 0.5;

/// Linearized physics mixed-phase smoothing coefficient [K-1] (`YOEPHLI::RLPAL1`).
pub const RLPAL1: f64 = 0.15;
/// Linearized physics stability smoothing coefficient (`YOEPHLI::RLPAL2`).
pub const RLPAL2: f64 = 20.0;
/// Linearized physics critical mixed-phase temperature \[K\] (`YOEPHLI::RLPTRC = RTICE + (RTWAT - RTICE) / sqrt(2)`).
pub const RLPTRC: f64 = RTICE + (RTWAT - RTICE) * core::f64::consts::FRAC_1_SQRT_2;

// ---------------------------------------------------------------------------
// Public enums & structs
// ---------------------------------------------------------------------------

/// Saturation formulation selector matching OpenIFS CY49R1 `satur.F90` (`KFLAG`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SaturFlag {
    /// Convective saturation curve (`FOEEWMCU`, `KFLAG = 1`).
    Convection = 1,
    /// Stratiform / cloud saturation curve (`FOEEWM`, `KFLAG = 2`).
    Cloud = 2,
}

/// Adjustment mode matching OpenIFS CY49R1 `cuadjtq.F90` (`KCALL`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CuadjtqMode {
    /// Environmental saturation initialization (`KCALL = 0`, `FOEEWM`/`FOEDEM`/`FOELDCPM`).
    EnvInit = 0,
    /// Convective updraft condensation only (`KCALL = 1`, `max(zcond, 0.0)`).
    UpdraftCondensation = 1,
    /// Convective downdraft evaporation only (`KCALL = 2`, `min(zcond, 0.0)`).
    DowndraftEvaporation = 2,
    /// Convective both-sign saturation adjustment (`KCALL = 3`, `FOEEWMCU`/`FOEDEMCU`/`FOELDCPMCU`).
    ConvectiveSaturation = 3,
    /// Masked environmental/moist both-sign adjustment (`KCALL = 4`, `FOEEWM`/`FOEDEM`/`FOELDCPM`).
    MoistSaturationMasked = 4,
    /// Unconstrained environmental/moist both-sign adjustment (`KCALL = 5`, `FOEEWM`/`FOEDEM`/`FOELDCPM`).
    MoistSaturation = 5,
    /// Masked updraft condensation only (`KCALL = 6`, water-only when `water_only_mask`, else mixed).
    UpdraftCondensationMaskedWater = 6,
}

/// Runtime-overridable OpenIFS CY49R1 `YOETHF` / `YOEPHLI` moist thermodynamic constants.
///
/// Defaults bit-for-bit to ECMWF OpenIFS CY49R1 (`R3LES=17.502`, `R3IES=22.587`,
/// `R4LES=32.19`, `R4IES=-0.7`, `rtice_offset=23.0`, `rticecu_offset=23.0`,
/// `zqmax=0.5`, `rlpal1=0.15`, `rlpal2=20.0`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MoistThermoConstants {
    /// Tetens numerator coefficient over liquid water (`YOETHF::R3LES`).
    pub r3les: f64,
    /// Tetens numerator coefficient over ice (`YOETHF::R3IES`).
    pub r3ies: f64,
    /// Tetens temperature offset over liquid water \[K\] (`YOETHF::R4LES`).
    pub r4les: f64,
    /// Tetens temperature offset over ice \[K\] (`YOETHF::R4IES`).
    pub r4ies: f64,
    /// Triple-point saturation vapor pressure \[Pa\] (`YOETHF`, `611.21`).
    pub es_triple_point: f64,
    /// Cloud mixed-phase temperature span `RTWAT - RTICE` \[K\] (`23.0`).
    pub rtice_offset: f64,
    /// Convective mixed-phase temperature span `RTWAT - RTICECU` \[K\] (`23.0`).
    pub rticecu_offset: f64,
    /// Maximum `e_s / p` ratio (`satur.F90::ZQMAX`, `0.5`).
    pub zqmax: f64,
    /// Linearized physics mixed-phase smoothing coefficient [K-1] (`YOEPHLI::RLPAL1`, `0.15`).
    pub rlpal1: f64,
    /// Linearized physics stability smoothing coefficient (`YOEPHLI::RLPAL2`, `20.0`).
    pub rlpal2: f64,
}

impl Default for MoistThermoConstants {
    #[inline]
    fn default() -> Self {
        Self {
            r3les: R3LES,
            r3ies: R3IES,
            r4les: R4LES,
            r4ies: R4IES,
            es_triple_point: ES_TRIPLE_POINT,
            rtice_offset: RTICE_OFFSET,
            rticecu_offset: RTICE_OFFSET,
            zqmax: ZQMAX,
            rlpal1: RLPAL1,
            rlpal2: RLPAL2,
        }
    }
}

impl MoistThermoConstants {
    /// Validate that every moist thermodynamic override is finite and within physical bounds.
    pub fn validate(&self) -> Result<()> {
        for (name, val) in [
            ("r3les", self.r3les),
            ("r3ies", self.r3ies),
            ("es_triple_point", self.es_triple_point),
            ("rtice_offset", self.rtice_offset),
            ("rticecu_offset", self.rticecu_offset),
            ("rlpal1", self.rlpal1),
            ("rlpal2", self.rlpal2),
        ] {
            if !val.is_finite() || val <= 0.0 {
                return Err(FullposError::InvalidArgument(format!(
                    "MoistThermoConstants.{name} must be finite and positive, got {val}"
                )));
            }
        }
        for (name, val) in [("r4les", self.r4les), ("r4ies", self.r4ies)] {
            if !val.is_finite() {
                return Err(FullposError::InvalidArgument(format!(
                    "MoistThermoConstants.{name} must be finite, got {val}"
                )));
            }
        }
        if !self.zqmax.is_finite() || self.zqmax <= 0.0 || self.zqmax >= 1.0 {
            return Err(FullposError::InvalidArgument(format!(
                "MoistThermoConstants.zqmax must be finite and in (0, 1), got {}",
                self.zqmax
            )));
        }
        Ok(())
    }

    /// Return `true` when every field equals the OpenIFS CY49R1 `YOETHF`/`YOEPHLI` default bit-for-bit.
    #[inline]
    pub fn is_default(&self) -> bool {
        self.r3les == R3LES
            && self.r3ies == R3IES
            && self.r4les == R4LES
            && self.r4ies == R4IES
            && self.es_triple_point == ES_TRIPLE_POINT
            && self.rtice_offset == RTICE_OFFSET
            && self.rticecu_offset == RTICE_OFFSET
            && self.zqmax == ZQMAX
            && self.rlpal1 == RLPAL1
            && self.rlpal2 == RLPAL2
    }
}

/// Pointwise thermodynamic saturation state at `(T, p)`.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct SaturationState {
    /// Saturation vapor pressure `e_s` \[Pa\].
    pub es: f64,
    /// Saturation specific humidity `q_s` [kg kg-1].
    pub qs: f64,
    /// Temperature derivative `d(q_s) / dT` [kg kg-1 K-1].
    pub dqs_dt: f64,
}

/// Evaluate [`SaturationState`] `(e_s, q_s, dq_s/dT)` at `(t [K], p [Pa])` for phase weight
/// `delta` (`0.0` liquid, `1.0` ice) using default or custom [`ThermodynamicConstants`].
#[inline]
pub fn saturation_state_with_constants(
    t: f64,
    p: f64,
    delta: f64,
    constants: Option<&ThermodynamicConstants>,
) -> Result<SaturationState> {
    if !t.is_finite() || !p.is_finite() || p <= 0.0 || !delta.is_finite() {
        return Err(FullposError::InvalidArgument(format!(
            "invalid thermodynamic state (t={t}, p={p}, delta={delta})"
        )));
    }
    let (es, qs, dqs_dt) = match constants {
        Some(c) => {
            let es = foew_with_constants(t, delta, c)?;
            let pesp = es / p;
            let qs = foqs_with_constants(pesp, c)?;
            let dlew = fodlew_with_constants(t, delta, c)?;
            let dqs_dt = fodqs_with_constants(qs, pesp, dlew, c)?;
            (es, qs, dqs_dt)
        }
        None => {
            let es = foew(t, delta);
            let pesp = es / p;
            let qs = foqs(pesp);
            let dlew = fodlew(t, delta);
            let dqs_dt = fodqs(qs, pesp, dlew);
            (es, qs, dqs_dt)
        }
    };
    Ok(SaturationState { es, qs, dqs_dt })
}

// ---------------------------------------------------------------------------
// Internal zero-overhead ThermoConstSource + MoistConstSource dispatch
// ---------------------------------------------------------------------------

pub(crate) trait MoistThermoSource: ThermoConstSource {
    fn ralvdcp(self) -> f64;
    fn ralsdcp(self) -> f64;
    fn ralfdcp(self) -> f64;
}

impl MoistThermoSource for DefaultThermo {
    #[inline(always)]
    fn ralvdcp(self) -> f64 {
        RALVDCP
    }
    #[inline(always)]
    fn ralsdcp(self) -> f64 {
        RALSDCP
    }
    #[inline(always)]
    fn ralfdcp(self) -> f64 {
        RLMLT / RCPD
    }
}

impl MoistThermoSource for CustomThermo {
    #[inline(always)]
    fn ralvdcp(self) -> f64 {
        self.lv() / self.cp_dry()
    }
    #[inline(always)]
    fn ralsdcp(self) -> f64 {
        (self.lv() + RLMLT) / self.cp_dry()
    }
    #[inline(always)]
    fn ralfdcp(self) -> f64 {
        RLMLT / self.cp_dry()
    }
}

pub(crate) trait MoistConstSource: Copy + Sync {
    fn r3les(self) -> f64;
    fn r3ies(self) -> f64;
    fn r4les(self) -> f64;
    fn r4ies(self) -> f64;
    fn es_triple_point(self) -> f64;
    fn rtice_offset(self) -> f64;
    fn rticecu_offset(self) -> f64;
    fn inv_rtice_span(self) -> f64;
    fn inv_rticecu_span(self) -> f64;
    fn zqmax(self) -> f64;
    fn rlpal1(self) -> f64;
    fn rlpal2(self) -> f64;
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct DefaultMoist;

impl MoistConstSource for DefaultMoist {
    #[inline(always)]
    fn r3les(self) -> f64 {
        R3LES
    }
    #[inline(always)]
    fn r3ies(self) -> f64 {
        R3IES
    }
    #[inline(always)]
    fn r4les(self) -> f64 {
        R4LES
    }
    #[inline(always)]
    fn r4ies(self) -> f64 {
        R4IES
    }
    #[inline(always)]
    fn es_triple_point(self) -> f64 {
        ES_TRIPLE_POINT
    }
    #[inline(always)]
    fn rtice_offset(self) -> f64 {
        RTICE_OFFSET
    }
    #[inline(always)]
    fn rticecu_offset(self) -> f64 {
        RTICE_OFFSET
    }
    #[inline(always)]
    fn inv_rtice_span(self) -> f64 {
        RTWAT_RTICECU_R
    }
    #[inline(always)]
    fn inv_rticecu_span(self) -> f64 {
        RTWAT_RTICECU_R
    }
    #[inline(always)]
    fn zqmax(self) -> f64 {
        ZQMAX
    }
    #[inline(always)]
    fn rlpal1(self) -> f64 {
        RLPAL1
    }
    #[inline(always)]
    fn rlpal2(self) -> f64 {
        RLPAL2
    }
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct CustomMoist {
    m: MoistThermoConstants,
    inv_rtice_span: f64,
    inv_rticecu_span: f64,
}

impl CustomMoist {
    fn new(m: MoistThermoConstants) -> Result<Self> {
        m.validate()?;
        Ok(Self {
            m,
            inv_rtice_span: 1.0 / m.rtice_offset,
            inv_rticecu_span: 1.0 / m.rticecu_offset,
        })
    }
}

impl MoistConstSource for CustomMoist {
    #[inline(always)]
    fn r3les(self) -> f64 {
        self.m.r3les
    }
    #[inline(always)]
    fn r3ies(self) -> f64 {
        self.m.r3ies
    }
    #[inline(always)]
    fn r4les(self) -> f64 {
        self.m.r4les
    }
    #[inline(always)]
    fn r4ies(self) -> f64 {
        self.m.r4ies
    }
    #[inline(always)]
    fn es_triple_point(self) -> f64 {
        self.m.es_triple_point
    }
    #[inline(always)]
    fn rtice_offset(self) -> f64 {
        self.m.rtice_offset
    }
    #[inline(always)]
    fn rticecu_offset(self) -> f64 {
        self.m.rticecu_offset
    }
    #[inline(always)]
    fn inv_rtice_span(self) -> f64 {
        self.inv_rtice_span
    }
    #[inline(always)]
    fn inv_rticecu_span(self) -> f64 {
        self.inv_rticecu_span
    }
    #[inline(always)]
    fn zqmax(self) -> f64 {
        self.m.zqmax
    }
    #[inline(always)]
    fn rlpal1(self) -> f64 {
        self.m.rlpal1
    }
    #[inline(always)]
    fn rlpal2(self) -> f64 {
        self.m.rlpal2
    }
}

#[inline]
fn use_default_moist(moist_constants: Option<&MoistThermoConstants>) -> bool {
    match moist_constants {
        Some(m) => m.is_default(),
        None => true,
    }
}

/// Resolve optional [`MoistThermoConstants`] while inheriting any default Tetens/triple-point
/// fields from `tc`.
#[inline]
pub(crate) fn resolve_moist_with_thermo(
    tc: CustomThermo,
    moist_constants: Option<&MoistThermoConstants>,
) -> Result<CustomMoist> {
    if let Some(mc) = moist_constants {
        mc.validate()?;
    }
    let mut m = moist_constants.copied().unwrap_or_default();
    let use_tc = moist_constants.is_none();
    if use_tc || m.r3les == R3LES {
        m.r3les = tc.r3les();
    }
    if use_tc || m.r3ies == R3IES {
        m.r3ies = tc.r3ies();
    }
    if use_tc || m.r4les == R4LES {
        m.r4les = tc.r4les();
    }
    if use_tc || m.r4ies == R4IES {
        m.r4ies = tc.r4ies();
    }
    if use_tc || m.es_triple_point == ES_TRIPLE_POINT {
        m.es_triple_point = tc.es_triple_point();
    }
    if use_tc || m.rtice_offset == RTICE_OFFSET {
        m.rtice_offset = tc.rtice_offset();
    }
    CustomMoist::new(m)
}

/// Resolve liquid Tetens `(r3les, r4les)`, inheriting `tc` when `mc_opt` is `None` or leaves a field default.
#[inline(always)]
pub(crate) fn resolve_liquid_tetens<C: ThermoConstSource>(
    tc: C,
    mc_opt: Option<&MoistThermoConstants>,
) -> (f64, f64) {
    match mc_opt {
        Some(m) => (
            if m.r3les != R3LES {
                m.r3les
            } else {
                tc.r3les()
            },
            if m.r4les != R4LES {
                m.r4les
            } else {
                tc.r4les()
            },
        ),
        None => (tc.r3les(), tc.r4les()),
    }
}

/// Resolve liquid `r2es`, inheriting `tc.r2es()` unless `mc_opt` overrides `es_triple_point`.
#[inline(always)]
pub(crate) fn resolve_liquid_r2es<C: ThermoConstSource>(
    tc: C,
    mc_opt: Option<&MoistThermoConstants>,
) -> f64 {
    match mc_opt {
        Some(m) if m.es_triple_point != ES_TRIPLE_POINT => m.es_triple_point * tc.rd() / tc.rv(),
        _ => tc.r2es(),
    }
}

macro_rules! dispatch_point_moist {
    ($constants:expr, $moist_constants:expr, $err_val:expr, |$tc:ident, $mc:ident| $body:expr) => {{
        if use_default_thermo($constants) && use_default_moist($moist_constants) {
            let $tc = DefaultThermo;
            let $mc = DefaultMoist;
            $body
        } else if use_default_moist($moist_constants) {
            match resolve_custom_thermo($constants) {
                Ok(tc_val) => {
                    let $tc = tc_val;
                    let $mc = ThermoBackedMoist(tc_val);
                    $body
                }
                _ => $err_val,
            }
        } else {
            match resolve_custom_thermo($constants).and_then(|tc_val| {
                resolve_moist_with_thermo(tc_val, $moist_constants).map(|mc| (tc_val, mc))
            }) {
                Ok((tc_val, mc_val)) => {
                    let $tc = tc_val;
                    let $mc = mc_val;
                    $body
                }
                _ => $err_val,
            }
        }
    }};
}

macro_rules! dispatch_batch_moist {
    ($constants:expr, $moist_constants:expr, |$tc:ident, $mc:ident| $body:expr) => {{
        if use_default_thermo($constants) && use_default_moist($moist_constants) {
            let $tc = DefaultThermo;
            let $mc = DefaultMoist;
            $body
        } else if use_default_moist($moist_constants) {
            let tc_val = resolve_custom_thermo($constants)?;
            let $tc = tc_val;
            let $mc = ThermoBackedMoist(tc_val);
            $body
        } else {
            let tc_val = resolve_custom_thermo($constants)?;
            let mc_val = resolve_moist_with_thermo(tc_val, $moist_constants)?;
            let $tc = tc_val;
            let $mc = mc_val;
            $body
        }
    }};
}

#[inline(always)]
pub(crate) fn clamp_t_safe<M: MoistConstSource>(t: f64, mc: M) -> f64 {
    if !t.is_finite() {
        return f64::NAN;
    }
    t.max(mc.r4les().max(mc.r4ies()) + 1.0)
}

#[inline(always)]
fn alpha_and_deriv_span(t_safe: f64, t_ref: f64, span: f64, inv_span: f64) -> (f64, f64) {
    let t_ice = t_ref - span;
    if t_safe >= t_ref {
        (1.0, 0.0)
    } else if t_safe <= t_ice {
        (0.0, 0.0)
    } else {
        let x = (t_safe - t_ice) * inv_span;
        (x * x, 2.0 * x * inv_span)
    }
}

#[inline(always)]
pub(crate) fn mixed_alpha_from_span(t_safe: f64, t_ref: f64, span: f64, inv_span: f64) -> f64 {
    if !t_safe.is_finite() {
        return f64::NAN;
    }
    let t_ice = t_ref - span;
    let x = (t_safe.clamp(t_ice, t_ref) - t_ice) * inv_span;
    (x * x).min(1.0)
}

#[inline(always)]
fn phase_alpha<M: MoistConstSource>(
    t_safe: f64,
    ldphylin: bool,
    water_only: bool,
    convective: bool,
    t_ref: f64,
    mc: M,
) -> f64 {
    if water_only {
        1.0
    } else if ldphylin {
        let rlptrc =
            (t_ref - mc.rtice_offset()) + mc.rtice_offset() * core::f64::consts::FRAC_1_SQRT_2;
        0.5 * ((mc.rlpal1() * (t_safe - rlptrc)).tanh() + 1.0)
    } else if convective {
        mixed_alpha_from_span(t_safe, t_ref, mc.rticecu_offset(), mc.inv_rticecu_span())
    } else {
        mixed_alpha_from_span(t_safe, t_ref, mc.rtice_offset(), mc.inv_rtice_span())
    }
}

#[inline(always)]
fn r5_coeffs<C: MoistThermoSource, M: MoistConstSource>(tc: C, mc: M) -> (f64, f64, f64, f64) {
    let t_ref = tc.t_ref();
    let r5les = mc.r3les() * (t_ref - mc.r4les());
    let r5ies = mc.r3ies() * (t_ref - mc.r4ies());
    (r5les, r5ies, r5les * tc.ralvdcp(), r5ies * tc.ralsdcp())
}

#[inline(always)]
pub(crate) fn foedem_from_alpha<C: MoistThermoSource, M: MoistConstSource>(
    t_safe: f64,
    alpha: f64,
    tc: C,
    mc: M,
) -> f64 {
    let dl = t_safe - mc.r4les();
    let di = t_safe - mc.r4ies();
    let (_, _, r5alvcp, r5alscp) = r5_coeffs(tc, mc);
    if alpha >= 1.0 {
        r5alvcp / (dl * dl)
    } else if alpha <= 0.0 {
        r5alscp / (di * di)
    } else {
        alpha * r5alvcp / (dl * dl) + (1.0 - alpha) * r5alscp / (di * di)
    }
}

#[inline(always)]
pub(crate) fn foeldcpm_from_alpha<C: MoistThermoSource>(alpha: f64, tc: C) -> f64 {
    if alpha >= 1.0 {
        tc.ralvdcp()
    } else if alpha <= 0.0 {
        tc.ralsdcp()
    } else {
        alpha * tc.ralvdcp() + (1.0 - alpha) * tc.ralsdcp()
    }
}

#[inline(always)]
fn eff_r2es<C: ThermoConstSource, M: MoistConstSource>(tc: C, mc: M) -> f64 {
    let es0 = mc.es_triple_point();
    if es0 == ES_TRIPLE_POINT {
        tc.r2es()
    } else {
        es0 * tc.rd() / tc.rv()
    }
}

/// Single-phase Tetens saturation factor `(exp(r3 * (t - t_ref) / (t - r4)), r5 / (t - r4)^2)`.
///
/// Preserves the exact IEEE-754 operation order of OpenIFS `YOETHF` / `VSURF` when
/// `use_fast_exp = false`, or dispatches to `fast_exp_f64` when `use_fast_exp = true`.
#[inline(always)]
pub(crate) fn tetens_single_phase_factor(
    t: f64,
    t_ref: f64,
    r3: f64,
    r4: f64,
    r5: f64,
    use_fast_exp: bool,
) -> (f64, f64) {
    let d = t - r4;
    let arg = r3 * (t - t_ref) / d;
    let ew = if use_fast_exp {
        fast_exp_f64(arg)
    } else {
        arg.exp()
    };
    (ew, r5 / (d * d))
}

/// Pure liquid/ice Tetens `(es, desu)` using `t >= t_ref` branch (`surf_foeew` / `FOEEW`).
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn tetens_liquid_ice_es_and_desu(
    t: f64,
    t_ref: f64,
    r2es: f64,
    r3les: f64,
    r4les: f64,
    r5les: f64,
    r3ies: f64,
    r4ies: f64,
    r5ies: f64,
) -> (f64, f64) {
    let (ew, desu) = if t >= t_ref {
        tetens_single_phase_factor(t, t_ref, r3les, r4les, r5les, false)
    } else {
        tetens_single_phase_factor(t, t_ref, r3ies, r4ies, r5ies, false)
    };
    (r2es * ew, desu)
}

#[inline(always)]
pub(crate) fn zew_from_alpha<C: ThermoConstSource, M: MoistConstSource>(
    t_safe: f64,
    alpha: f64,
    tc: C,
    mc: M,
) -> f64 {
    let t_ref = tc.t_ref();
    let r2es = eff_r2es(tc, mc);
    if alpha >= 1.0 {
        r2es * tetens_single_phase_factor(t_safe, t_ref, mc.r3les(), mc.r4les(), 0.0, true).0
    } else if alpha <= 0.0 {
        r2es * tetens_single_phase_factor(t_safe, t_ref, mc.r3ies(), mc.r4ies(), 0.0, true).0
    } else {
        let ew = tetens_single_phase_factor(t_safe, t_ref, mc.r3les(), mc.r4les(), 0.0, true).0;
        let ei = tetens_single_phase_factor(t_safe, t_ref, mc.r3ies(), mc.r4ies(), 0.0, true).0;
        r2es * (alpha * ew + (1.0 - alpha) * ei)
    }
}

#[inline(always)]
pub(crate) fn eval_mixed_terms<C: MoistThermoSource, M: MoistConstSource>(
    t_safe: f64,
    alpha: f64,
    tc: C,
    mc: M,
) -> (f64, f64, f64) {
    (
        zew_from_alpha(t_safe, alpha, tc, mc),
        foedem_from_alpha(t_safe, alpha, tc, mc),
        foeldcpm_from_alpha(alpha, tc),
    )
}

#[inline]
fn validate_slice_pair<T>(a: &[T], b: &[T], a_name: &str, b_name: &str) -> Result<usize> {
    if a.len() != b.len() {
        return Err(FullposError::dim_mismatch(
            format!("{a_name} length {}", a.len()),
            format!("{b_name} length {}", b.len()),
        ));
    }
    Ok(a.len())
}

#[inline]
fn validate_slice_triple<T>(
    a: &[T],
    b: &[T],
    c: &[T],
    a_name: &str,
    b_name: &str,
    c_name: &str,
) -> Result<usize> {
    let n = validate_slice_pair(a, b, a_name, b_name)?;
    if c.len() != n {
        return Err(FullposError::dim_mismatch(
            format!("{a_name} length {n}"),
            format!("{c_name} length {}", c.len()),
        ));
    }
    Ok(n)
}

#[inline]
fn eval_pair_tile<T: FullposFloat, F: Fn(usize) -> (f64, f64)>(
    tile_idx: usize,
    tile_a: &mut [T],
    tile_b: &mut [T],
    f: &F,
) {
    let base = tile_idx * STREAM_TILE_COLS;
    for (offset, (dst_a, dst_b)) in tile_a.iter_mut().zip(tile_b.iter_mut()).enumerate() {
        let (va, vb) = f(base + offset);
        *dst_a = T::from_f64(va);
        *dst_b = T::from_f64(vb);
    }
}

#[inline(never)]
fn eval_pair_chunks_dyn<T: Send>(
    out_a: &mut [T],
    out_b: &mut [T],
    n: usize,
    f: &(dyn Fn(usize, &mut [T], &mut [T]) + Sync),
) {
    if should_parallelize(n) {
        out_a
            .par_chunks_mut(STREAM_TILE_COLS)
            .zip(out_b.par_chunks_mut(STREAM_TILE_COLS))
            .enumerate()
            .for_each(|(tile_idx, (ta, tb))| f(tile_idx, ta, tb));
    } else {
        for (tile_idx, (ta, tb)) in out_a
            .chunks_mut(STREAM_TILE_COLS)
            .zip(out_b.chunks_mut(STREAM_TILE_COLS))
            .enumerate()
        {
            f(tile_idx, ta, tb);
        }
    }
}

fn eval_pair_tiled<T: FullposFloat, F: Fn(usize) -> (f64, f64) + Sync>(
    n: usize,
    f: F,
) -> Result<(Vec<T>, Vec<T>)> {
    if n == 0 {
        return Ok((Vec::new(), Vec::new()));
    }
    let mut out_a = vec![T::ZERO; n];
    let mut out_b = vec![T::ZERO; n];
    eval_pair_chunks_dyn(&mut out_a, &mut out_b, n, &|tile_idx, ta, tb| {
        eval_pair_tile(tile_idx, ta, tb, &f);
    });
    Ok((out_a, out_b))
}

// ---------------------------------------------------------------------------
// OpenIFS CY49R1 `fcttre.func.h` statement functions
// ---------------------------------------------------------------------------

#[inline(always)]
pub(crate) fn foealfcu_with_span(
    t: f64,
    t_ref: f64,
    rticecu_offset: f64,
    inv_rticecu_span: f64,
) -> f64 {
    mixed_alpha_from_span(t, t_ref, rticecu_offset, inv_rticecu_span)
}

#[inline(always)]
pub(crate) fn foeewm_with_tc<C: ThermoConstSource>(t: f64, tc: C) -> f64 {
    fullpos_core::thermo::saturation_vapor_pressure_tetens(
        t,
        tc.t_ref(),
        tc.r2es(),
        false,
        tc.r3les(),
        tc.r4les(),
        tc.r3ies(),
        tc.r4ies(),
        tc.rtice_offset(),
        tc.inv_rtice_span(),
    )
}

#[inline(always)]
pub(crate) fn foeldcp_with_tc<C: MoistThermoSource>(t: f64, tc: C) -> f64 {
    if t >= tc.t_ref() {
        tc.ralvdcp()
    } else {
        tc.ralsdcp()
    }
}

#[inline(always)]
pub(crate) fn foelh_with_tc<C: ThermoConstSource>(t: f64, tc: C) -> f64 {
    if t >= tc.t_ref() {
        tc.lv()
    } else {
        tc.lv() + RLMLT
    }
}

/// Convective liquid-phase fraction `FOEALFCU(T)` (`fcttre.func.h`).
#[inline]
pub fn foealfcu(temperature: f64) -> f64 {
    mixed_alpha_from_span(temperature, RTWAT, RTICE_OFFSET, RTWAT_RTICECU_R)
}

/// Mixed-phase modified saturation vapor pressure `FOEEWM(T)` = `(RD / RV) * e_s(T)` \[Pa\].
#[inline]
pub fn foeewm(temperature: f64) -> f64 {
    saturation_vapor_pressure_scaled(temperature, RTT, R2ES, false)
}

/// Convective mixed-phase modified saturation vapor pressure `FOEEWMCU(T)` \[Pa\].
#[inline]
pub fn foeewmcu(temperature: f64) -> f64 {
    let t_safe = clamp_t_safe(temperature, DefaultMoist);
    zew_from_alpha(t_safe, foealfcu(t_safe), DefaultThermo, DefaultMoist)
}

/// Mixed-phase `FOEDEM(T)` = `(L / c_pd) * d(ln e_s) / dT` (`fcttre.func.h`).
#[inline]
pub fn foedem(temperature: f64) -> f64 {
    let t_safe = clamp_t_safe(temperature, DefaultMoist);
    foedem_from_alpha(t_safe, foealfa(t_safe), DefaultThermo, DefaultMoist)
}

/// Convective mixed-phase `FOEDEMCU(T)` (`fcttre.func.h`).
#[inline]
pub fn foedemcu(temperature: f64) -> f64 {
    let t_safe = clamp_t_safe(temperature, DefaultMoist);
    foedem_from_alpha(t_safe, foealfcu(t_safe), DefaultThermo, DefaultMoist)
}

/// Mixed-phase latent heat over dry `c_p`: `FOELDCPM(T)` \[K\] (`fcttre.func.h`).
#[inline]
pub fn foeldcpm(temperature: f64) -> f64 {
    foeldcpm_from_alpha(foealfa(temperature), DefaultThermo)
}

/// Convective mixed-phase latent heat over dry `c_p`: `FOELDCPMCU(T)` \[K\] (`fcttre.func.h`).
#[inline]
pub fn foeldcpmcu(temperature: f64) -> f64 {
    foeldcpm_from_alpha(foealfcu(temperature), DefaultThermo)
}

// ---------------------------------------------------------------------------
// OpenIFS CY49R1 `satur.F90`
// ---------------------------------------------------------------------------

#[inline(always)]
fn satur_with_tc<C: ThermoConstSource, M: MoistConstSource>(
    p: f64,
    t: f64,
    flag: SaturFlag,
    ldphylin: bool,
    tc: C,
    mc: M,
) -> f64 {
    if !p.is_finite() || !t.is_finite() || p <= 0.0 {
        return f64::NAN;
    }
    let t_safe = clamp_t_safe(t, mc);
    let convective = !ldphylin && matches!(flag, SaturFlag::Convection);
    let alpha = phase_alpha(t_safe, false, false, convective, tc.t_ref(), mc);
    let zew = zew_from_alpha(t_safe, alpha, tc, mc);
    let zqs = (zew / p).min(mc.zqmax());
    let zcor = 1.0 / (1.0 - tc.retv() * zqs);
    zqs * zcor
}

#[derive(Debug, Clone, Copy)]
struct ThermoBackedMoist<C: ThermoConstSource>(C);

impl<C: ThermoConstSource> MoistConstSource for ThermoBackedMoist<C> {
    #[inline(always)]
    fn r3les(self) -> f64 {
        self.0.r3les()
    }
    #[inline(always)]
    fn r3ies(self) -> f64 {
        self.0.r3ies()
    }
    #[inline(always)]
    fn r4les(self) -> f64 {
        self.0.r4les()
    }
    #[inline(always)]
    fn r4ies(self) -> f64 {
        self.0.r4ies()
    }
    #[inline(always)]
    fn es_triple_point(self) -> f64 {
        self.0.es_triple_point()
    }
    #[inline(always)]
    fn rtice_offset(self) -> f64 {
        self.0.rtice_offset()
    }
    #[inline(always)]
    fn rticecu_offset(self) -> f64 {
        self.0.rtice_offset()
    }
    #[inline(always)]
    fn inv_rtice_span(self) -> f64 {
        self.0.inv_rtice_span()
    }
    #[inline(always)]
    fn inv_rticecu_span(self) -> f64 {
        self.0.inv_rtice_span()
    }
    #[inline(always)]
    fn zqmax(self) -> f64 {
        ZQMAX
    }
    #[inline(always)]
    fn rlpal1(self) -> f64 {
        RLPAL1
    }
    #[inline(always)]
    fn rlpal2(self) -> f64 {
        RLPAL2
    }
}

#[derive(Debug, Clone, Copy)]
struct ConvMoist<C: ThermoConstSource> {
    tc: C,
    rticecu_offset: f64,
    inv_rticecu_span: f64,
}

impl<C: ThermoConstSource> MoistConstSource for ConvMoist<C> {
    #[inline(always)]
    fn r3les(self) -> f64 {
        self.tc.r3les()
    }
    #[inline(always)]
    fn r3ies(self) -> f64 {
        self.tc.r3ies()
    }
    #[inline(always)]
    fn r4les(self) -> f64 {
        self.tc.r4les()
    }
    #[inline(always)]
    fn r4ies(self) -> f64 {
        self.tc.r4ies()
    }
    #[inline(always)]
    fn es_triple_point(self) -> f64 {
        self.tc.es_triple_point()
    }
    #[inline(always)]
    fn rtice_offset(self) -> f64 {
        self.tc.rtice_offset()
    }
    #[inline(always)]
    fn rticecu_offset(self) -> f64 {
        self.rticecu_offset
    }
    #[inline(always)]
    fn inv_rtice_span(self) -> f64 {
        self.tc.inv_rtice_span()
    }
    #[inline(always)]
    fn inv_rticecu_span(self) -> f64 {
        self.inv_rticecu_span
    }
    #[inline(always)]
    fn zqmax(self) -> f64 {
        ZQMAX
    }
    #[inline(always)]
    fn rlpal1(self) -> f64 {
        RLPAL1
    }
    #[inline(always)]
    fn rlpal2(self) -> f64 {
        RLPAL2
    }
}

#[inline(always)]
pub(crate) fn satur_conv_with_tc<C: ThermoConstSource>(
    p: f64,
    t: f64,
    flag: SaturFlag,
    ldphylin: bool,
    rticecu_offset: f64,
    inv_rticecu_span: f64,
    tc: C,
) -> f64 {
    let mc = ConvMoist {
        tc,
        rticecu_offset,
        inv_rticecu_span,
    };
    satur_with_tc(p, t, flag, ldphylin, tc, mc)
}

#[inline(always)]
pub(crate) fn satur_qsat_with_moist_opt<C: ThermoConstSource>(
    t: f64,
    p: f64,
    tc: C,
    mc_opt: Option<&MoistThermoConstants>,
) -> f64 {
    match mc_opt {
        Some(m) if !m.is_default() => {
            let (r3les, r4les) = resolve_liquid_tetens(tc, Some(m));
            let rtice_offset = if m.rtice_offset != RTICE_OFFSET {
                m.rtice_offset
            } else {
                tc.rtice_offset()
            };
            let inv_rtice_span = if m.rtice_offset != RTICE_OFFSET {
                1.0 / rtice_offset
            } else {
                tc.inv_rtice_span()
            };
            let merged = MoistThermoConstants {
                r3les,
                r3ies: if m.r3ies != R3IES {
                    m.r3ies
                } else {
                    tc.r3ies()
                },
                r4les,
                r4ies: if m.r4ies != R4IES {
                    m.r4ies
                } else {
                    tc.r4ies()
                },
                es_triple_point: if m.es_triple_point != ES_TRIPLE_POINT {
                    m.es_triple_point
                } else {
                    tc.es_triple_point()
                },
                rtice_offset,
                ..*m
            };
            let mc = CustomMoist {
                m: merged,
                inv_rtice_span,
                inv_rticecu_span: 1.0 / merged.rticecu_offset,
            };
            satur_with_tc(p, t, SaturFlag::Cloud, false, tc, mc)
        }
        _ => satur_with_tc(p, t, SaturFlag::Cloud, false, tc, ThermoBackedMoist(tc)),
    }
}

/// Compute liquid-only WMO saturation specific humidity `q_sat,l(p, T)` (`FOEEWMO` / `LDWMORH`)
/// using liquid Tetens constants resolved from `tc` and optional `mc_opt`.
#[inline(always)]
pub(crate) fn satur_liquid_qsat_with_moist_opt<C: ThermoConstSource>(
    t: f64,
    p: f64,
    tc: C,
    mc_opt: Option<&MoistThermoConstants>,
) -> f64 {
    let (r3les, r4les) = resolve_liquid_tetens(tc, mc_opt);
    let r2es = resolve_liquid_r2es(tc, mc_opt);
    let zqmax = mc_opt.map_or(ZQMAX, |m| m.zqmax);
    if !t.is_finite() || !p.is_finite() || p <= 0.0 || t <= r4les {
        return f64::NAN;
    }
    let zew = r2es * fast_exp_f64(r3les * (t - tc.t_ref()) / (t - r4les));
    if !zew.is_finite() {
        return f64::NAN;
    }
    let zqs = clamp_max_nan(zew / p, zqmax);
    let qs = zqs / (1.0 - tc.retv() * zqs);
    if !qs.is_finite() || qs <= 0.0 {
        return f64::NAN;
    }
    qs
}

/// Compute saturation specific humidity `q_sat(p, T)` [kg kg-1] following OpenIFS CY49R1 `satur.F90`.
#[inline]
pub fn satur_point(
    p: f64,
    t: f64,
    flag: SaturFlag,
    ldphylin: bool,
    constants: Option<&ThermodynamicConstants>,
) -> f64 {
    satur_point_with_moist_constants(p, t, flag, ldphylin, constants, None)
}

/// Compute saturation specific humidity `q_sat(p, T)` [kg kg-1] with custom
/// [`ThermodynamicConstants`] and [`MoistThermoConstants`].
#[inline]
pub fn satur_point_with_moist_constants(
    p: f64,
    t: f64,
    flag: SaturFlag,
    ldphylin: bool,
    constants: Option<&ThermodynamicConstants>,
    moist_constants: Option<&MoistThermoConstants>,
) -> f64 {
    dispatch_point_moist!(
        constants,
        moist_constants,
        f64::NAN,
        |tc, mc| satur_with_tc(p, t, flag, ldphylin, tc, mc)
    )
}

#[inline]
fn saturation_state_with_tc<C: MoistThermoSource, M: MoistConstSource>(
    p: f64,
    t: f64,
    flag: SaturFlag,
    tc: C,
    mc: M,
) -> SaturationState {
    if !p.is_finite() || !t.is_finite() || p <= 0.0 {
        return SaturationState {
            es: f64::NAN,
            qs: f64::NAN,
            dqs_dt: f64::NAN,
        };
    }
    let t_ref = tc.t_ref();
    let t_clamp = mc.r4les().max(mc.r4ies()) + 1.0;
    let t_safe = t.max(t_clamp);
    let (alpha, dalpha_dt) = match flag {
        SaturFlag::Convection => {
            alpha_and_deriv_span(t_safe, t_ref, mc.rticecu_offset(), mc.inv_rticecu_span())
        }
        SaturFlag::Cloud => {
            alpha_and_deriv_span(t_safe, t_ref, mc.rtice_offset(), mc.inv_rtice_span())
        }
    };
    let (r5les, r5ies, _, _) = r5_coeffs(tc, mc);
    let r2es = eff_r2es(tc, mc);
    let (zew, dzew_dt) = if alpha >= 1.0 {
        let (ew, desu_w) =
            tetens_single_phase_factor(t_safe, t_ref, mc.r3les(), mc.r4les(), r5les, true);
        let zew = r2es * ew;
        (zew, zew * desu_w)
    } else if alpha <= 0.0 {
        let (ei, desu_i) =
            tetens_single_phase_factor(t_safe, t_ref, mc.r3ies(), mc.r4ies(), r5ies, true);
        let zew = r2es * ei;
        (zew, zew * desu_i)
    } else {
        let (ew, desu_w) =
            tetens_single_phase_factor(t_safe, t_ref, mc.r3les(), mc.r4les(), r5les, true);
        let (ei, desu_i) =
            tetens_single_phase_factor(t_safe, t_ref, mc.r3ies(), mc.r4ies(), r5ies, true);
        let zew = r2es * (alpha * ew + (1.0 - alpha) * ei);
        let dzew_dt =
            r2es * (dalpha_dt * (ew - ei) + alpha * ew * desu_w + (1.0 - alpha) * ei * desu_i);
        (zew, dzew_dt)
    };
    let es = (1.0 + tc.retv()) * zew;
    let zqs_raw = zew / p;
    let zqmax = mc.zqmax();
    if zqs_raw >= zqmax {
        let zcor = 1.0 / (1.0 - tc.retv() * zqmax);
        return SaturationState {
            es,
            qs: zqmax * zcor,
            dqs_dt: 0.0,
        };
    }
    let zcor = 1.0 / (1.0 - tc.retv() * zqs_raw);
    let qs = zqs_raw * zcor;
    let dqs_dt = if t < t_clamp {
        0.0
    } else {
        (dzew_dt / p) * (zcor * zcor)
    };
    SaturationState { es, qs, dqs_dt }
}

/// Evaluate [`SaturationState`] `(e_s, q_s, dq_s/dT)` at `(p [Pa], t [K])` using mixed-phase
/// OpenIFS `FOEEWM`/`FOEEWMCU` saturation thermodynamics.
#[inline]
pub fn saturation_state_point(
    p: f64,
    t: f64,
    flag: SaturFlag,
    constants: Option<&ThermodynamicConstants>,
) -> SaturationState {
    saturation_state_point_with_moist_constants(p, t, flag, constants, None)
}

/// Evaluate [`SaturationState`] `(e_s, q_s, dq_s/dT)` at `(p [Pa], t [K])` with custom
/// [`ThermodynamicConstants`] and [`MoistThermoConstants`].
#[inline]
pub fn saturation_state_point_with_moist_constants(
    p: f64,
    t: f64,
    flag: SaturFlag,
    constants: Option<&ThermodynamicConstants>,
    moist_constants: Option<&MoistThermoConstants>,
) -> SaturationState {
    dispatch_point_moist!(
        constants,
        moist_constants,
        SaturationState {
            es: f64::NAN,
            qs: f64::NAN,
            dqs_dt: f64::NAN,
        },
        |tc, mc| saturation_state_with_tc(p, t, flag, tc, mc)
    )
}

/// Compute saturation specific humidity `q_sat(p, T)` [kg kg-1] over aligned slices in
/// cache-resident `STREAM_TILE_COLS` tiles.
pub fn satur_batch<T: FullposFloat>(
    p: &[T],
    t: &[T],
    flag: SaturFlag,
    ldphylin: bool,
    constants: Option<&ThermodynamicConstants>,
) -> Result<Vec<T>> {
    satur_batch_with_moist_constants(p, t, flag, ldphylin, constants, None)
}

/// Compute saturation specific humidity `q_sat(p, T)` [kg kg-1] over aligned slices with
/// custom [`ThermodynamicConstants`] and [`MoistThermoConstants`].
pub fn satur_batch_with_moist_constants<T: FullposFloat>(
    p: &[T],
    t: &[T],
    flag: SaturFlag,
    ldphylin: bool,
    constants: Option<&ThermodynamicConstants>,
    moist_constants: Option<&MoistThermoConstants>,
) -> Result<Vec<T>> {
    let n = validate_slice_pair(p, t, "p", "t")?;
    dispatch_batch_moist!(constants, moist_constants, |tc, mc| eval_pointwise_tiled(
        n,
        |i| satur_with_tc(p[i].to_f64(), t[i].to_f64(), flag, ldphylin, tc, mc)
    ))
}

// ---------------------------------------------------------------------------
// OpenIFS CY49R1 `cuadjtq.F90`
// ---------------------------------------------------------------------------

#[inline(always)]
fn cuadjtq_step<C: MoistThermoSource, M: MoistConstSource>(
    zqp: f64,
    t: f64,
    q: f64,
    ldphylin: bool,
    water_only: bool,
    convective: bool,
    clip_zqmax_post_tanh: bool,
    tc: C,
    mc: M,
) -> (f64, f64) {
    let t_safe = clamp_t_safe(t, mc);
    let alpha = phase_alpha(t_safe, ldphylin, water_only, convective, tc.t_ref(), mc);
    let (zew, foedem_val, foeldcpm_val) = eval_mixed_terms(t_safe, alpha, tc, mc);
    let zqsat_raw = zew * zqp;
    let zqmax = mc.zqmax();
    let zqsat = if ldphylin {
        let z1s = (mc.rlpal2() * (zqsat_raw - zqmax)).tanh();
        let smoothed = 0.5 * ((1.0 - z1s) * zqsat_raw + (1.0 + z1s) * zqmax);
        if clip_zqmax_post_tanh {
            smoothed.min(zqmax)
        } else {
            smoothed
        }
    } else {
        zqsat_raw.min(zqmax)
    };
    let zcor = 1.0 / (1.0 - tc.retv() * zqsat);
    let zqsat = zqsat * zcor;
    let zcond = (q - zqsat) / (1.0 + zqsat * zcor * foedem_val);
    (zcond, foeldcpm_val)
}

#[inline]
fn cuadjtq_with_tc<C: MoistThermoSource, M: MoistConstSource>(
    p: f64,
    t: f64,
    q: f64,
    mode: CuadjtqMode,
    ldphylin: bool,
    water_only_mask: bool,
    tc: C,
    mc: M,
) -> (f64, f64) {
    if !p.is_finite() || !t.is_finite() || !q.is_finite() || p <= 0.0 {
        return (f64::NAN, f64::NAN);
    }
    let zqp = 1.0 / p;
    let water_only = matches!(mode, CuadjtqMode::UpdraftCondensationMaskedWater) && water_only_mask;
    let convective = matches!(
        mode,
        CuadjtqMode::UpdraftCondensation
            | CuadjtqMode::DowndraftEvaporation
            | CuadjtqMode::ConvectiveSaturation
            | CuadjtqMode::UpdraftCondensationMaskedWater
    );

    // Pass 1
    let (mut zcond, ldcp1) =
        cuadjtq_step(zqp, t, q, ldphylin, water_only, convective, false, tc, mc);
    let has_sign_guard = match mode {
        CuadjtqMode::UpdraftCondensation | CuadjtqMode::UpdraftCondensationMaskedWater => {
            zcond = zcond.max(0.0);
            true
        }
        CuadjtqMode::DowndraftEvaporation => {
            zcond = zcond.min(0.0);
            true
        }
        CuadjtqMode::EnvInit
        | CuadjtqMode::ConvectiveSaturation
        | CuadjtqMode::MoistSaturationMasked
        | CuadjtqMode::MoistSaturation => false,
    };

    let t1 = t + ldcp1 * zcond;
    let q1 = q - zcond;

    if has_sign_guard && zcond == 0.0 {
        return (t1, q1);
    }

    // Pass 2
    let clip_post_tanh = matches!(mode, CuadjtqMode::MoistSaturationMasked);
    let (zcond1, ldcp2) = cuadjtq_step(
        zqp,
        t1,
        q1,
        ldphylin,
        water_only,
        convective,
        clip_post_tanh,
        tc,
        mc,
    );
    (t1 + ldcp2 * zcond1, q1 - zcond1)
}

#[inline(always)]
pub(crate) fn cuadjtq_conv_point<C: MoistThermoSource>(
    p: f64,
    t: f64,
    q: f64,
    mode: CuadjtqMode,
    ldphylin: bool,
    water_only_mask: bool,
    rticecu_offset: f64,
    inv_rticecu_span: f64,
    tc: C,
) -> (f64, f64) {
    let mc = ConvMoist {
        tc,
        rticecu_offset,
        inv_rticecu_span,
    };
    cuadjtq_with_tc(p, t, q, mode, ldphylin, water_only_mask, tc, mc)
}

#[inline(always)]
pub(crate) fn cuadjtqs_env_init<C: MoistThermoSource>(p: f64, t: f64, q: f64, tc: C) -> (f64, f64) {
    if !p.is_finite() || !t.is_finite() || !q.is_finite() || p <= 0.0 {
        return (f64::NAN, f64::NAN);
    }
    let t_ref = tc.t_ref();
    let (r3es, r4es, aldcp) = if t > t_ref {
        (tc.r3les(), tc.r4les(), tc.ralvdcp())
    } else {
        (tc.r3ies(), tc.r4ies(), tc.ralsdcp())
    };
    let r5alcp = r3es * (t_ref - r4es) * aldcp;
    let zqp = 1.0 / p;
    let mut t_cur = t;
    let mut q_cur = q;
    for _ in 0..2 {
        let zfoeew = tc.r2es() * fast_exp_f64(r3es * (t_cur - t_ref) / (t_cur - r4es));
        let zqsat_raw = (zqp * zfoeew).min(ZQMAX);
        let zcor = 1.0 / (1.0 - tc.retv() * zqsat_raw);
        let zqsat = zqsat_raw * zcor;
        let denom = t_cur - r4es;
        let z2s = r5alcp / (denom * denom);
        let zcond = (q_cur - zqsat) / (1.0 + zqsat * zcor * z2s);
        t_cur += aldcp * zcond;
        q_cur -= zcond;
    }
    (t_cur, q_cur)
}

/// 2-pass Newton saturation adjustment `(T_adj, q_adj)` following OpenIFS CY49R1 `cuadjtq.F90`.
#[inline]
pub fn cuadjtq_point(
    p: f64,
    t: f64,
    q: f64,
    mode: CuadjtqMode,
    ldphylin: bool,
    water_only_mask: bool,
    constants: Option<&ThermodynamicConstants>,
) -> (f64, f64) {
    cuadjtq_point_with_moist_constants(p, t, q, mode, ldphylin, water_only_mask, constants, None)
}

/// 2-pass Newton saturation adjustment `(T_adj, q_adj)` with custom
/// [`ThermodynamicConstants`] and [`MoistThermoConstants`].
#[inline]
pub fn cuadjtq_point_with_moist_constants(
    p: f64,
    t: f64,
    q: f64,
    mode: CuadjtqMode,
    ldphylin: bool,
    water_only_mask: bool,
    constants: Option<&ThermodynamicConstants>,
    moist_constants: Option<&MoistThermoConstants>,
) -> (f64, f64) {
    dispatch_point_moist!(
        constants,
        moist_constants,
        (f64::NAN, f64::NAN),
        |tc, mc| cuadjtq_with_tc(p, t, q, mode, ldphylin, water_only_mask, tc, mc)
    )
}

/// 2-pass Newton saturation adjustment `(T_adj, q_adj)` across aligned slices in cache-resident
/// `STREAM_TILE_COLS` tiles.
pub fn cuadjtq_batch<T: FullposFloat>(
    p: &[T],
    t: &[T],
    q: &[T],
    mode: CuadjtqMode,
    ldphylin: bool,
    constants: Option<&ThermodynamicConstants>,
) -> Result<(Vec<T>, Vec<T>)> {
    cuadjtq_batch_with_moist_constants(p, t, q, mode, ldphylin, constants, None)
}

/// 2-pass Newton saturation adjustment `(T_adj, q_adj)` across aligned slices with custom
/// [`ThermodynamicConstants`] and [`MoistThermoConstants`].
pub fn cuadjtq_batch_with_moist_constants<T: FullposFloat>(
    p: &[T],
    t: &[T],
    q: &[T],
    mode: CuadjtqMode,
    ldphylin: bool,
    constants: Option<&ThermodynamicConstants>,
    moist_constants: Option<&MoistThermoConstants>,
) -> Result<(Vec<T>, Vec<T>)> {
    let n = validate_slice_triple(p, t, q, "p", "t", "q")?;
    dispatch_batch_moist!(constants, moist_constants, |tc, mc| eval_pair_tiled(
        n,
        |i| {
            cuadjtq_with_tc(
                p[i].to_f64(),
                t[i].to_f64(),
                q[i].to_f64(),
                mode,
                ldphylin,
                false,
                tc,
                mc,
            )
        }
    ))
}

// ---------------------------------------------------------------------------
// Derived moist thermodynamic diagnostics
// ---------------------------------------------------------------------------

#[inline]
fn wet_bulb_temperature_with_tc<C: MoistThermoSource, M: MoistConstSource>(
    p: f64,
    t: f64,
    q: f64,
    tc: C,
    mc: M,
) -> f64 {
    if !p.is_finite() || !t.is_finite() || !q.is_finite() || p <= 0.0 || t <= 0.0 {
        return f64::NAN;
    }
    let q_clamped = q.max(0.0);
    let qs_init = satur_with_tc(p, t, SaturFlag::Cloud, false, tc, mc);
    if q_clamped >= qs_init {
        return t;
    }
    let mut t_cur = t;
    let mut q_cur = q_clamped;
    for _ in 0..32 {
        let (t_next, q_next) = cuadjtq_with_tc(
            p,
            t_cur,
            q_cur,
            CuadjtqMode::MoistSaturation,
            false,
            false,
            tc,
            mc,
        );
        if !t_next.is_finite() || !q_next.is_finite() {
            break;
        }
        let dt = (t_next - t_cur).abs();
        t_cur = t_next;
        q_cur = q_next;
        if dt < 1.0e-12 {
            break;
        }
    }
    t_cur.min(t)
}

/// Isobaric wet-bulb temperature `T_w` \[K\] computed by iterating mixed-phase `cuadjtq`
/// moist-adiabatic adjustment until `|dT| < 1e-12 K` (returning `T` when already saturated).
#[inline]
pub fn wet_bulb_temperature_point(
    p: f64,
    t: f64,
    q: f64,
    constants: Option<&ThermodynamicConstants>,
) -> f64 {
    wet_bulb_temperature_point_with_moist_constants(p, t, q, constants, None)
}

/// Isobaric wet-bulb temperature `T_w` \[K\] with custom [`ThermodynamicConstants`] and
/// [`MoistThermoConstants`].
#[inline]
pub fn wet_bulb_temperature_point_with_moist_constants(
    p: f64,
    t: f64,
    q: f64,
    constants: Option<&ThermodynamicConstants>,
    moist_constants: Option<&MoistThermoConstants>,
) -> f64 {
    dispatch_point_moist!(constants, moist_constants, f64::NAN, |tc, mc| {
        wet_bulb_temperature_with_tc(p, t, q, tc, mc)
    })
}

/// Isobaric wet-bulb temperature `T_w` \[K\] across aligned slices.
pub fn wet_bulb_temperature_batch<T: FullposFloat>(
    p: &[T],
    t: &[T],
    q: &[T],
    constants: Option<&ThermodynamicConstants>,
) -> Result<Vec<T>> {
    wet_bulb_temperature_batch_with_moist_constants(p, t, q, constants, None)
}

/// Isobaric wet-bulb temperature `T_w` \[K\] across aligned slices with custom
/// [`ThermodynamicConstants`] and [`MoistThermoConstants`].
pub fn wet_bulb_temperature_batch_with_moist_constants<T: FullposFloat>(
    p: &[T],
    t: &[T],
    q: &[T],
    constants: Option<&ThermodynamicConstants>,
    moist_constants: Option<&MoistThermoConstants>,
) -> Result<Vec<T>> {
    let n = validate_slice_triple(p, t, q, "p", "t", "q")?;
    dispatch_batch_moist!(constants, moist_constants, |tc, mc| eval_pointwise_tiled(
        n,
        |i| wet_bulb_temperature_with_tc(p[i].to_f64(), t[i].to_f64(), q[i].to_f64(), tc, mc)
    ))
}

#[inline]
fn lcl_with_tc<C: MoistThermoSource, M: MoistConstSource>(
    p: f64,
    t: f64,
    q: f64,
    tc: C,
    mc: M,
) -> (f64, f64) {
    if !p.is_finite() || !t.is_finite() || !q.is_finite() || p <= 0.0 || t <= 0.0 || q <= 0.0 {
        return (f64::NAN, f64::NAN);
    }
    let qs0 = satur_with_tc(p, t, SaturFlag::Cloud, false, tc, mc);
    if q >= qs0 {
        return (p, t);
    }
    let t_min = mc.r4les().max(mc.r4ies()).max(0.0) + 1.0;
    if t <= t_min {
        return (p, t);
    }

    let inv_kappa = 1.0 / tc.rkappa();
    let p_adiabat = |t_l: f64| -> f64 { p * fast_exp_f64(inv_kappa * fast_ln_f64(t_l / t)) };

    let mut hi = t;
    let mut lo = (t - 20.0).max(t_min);
    let mut f_lo = satur_with_tc(p_adiabat(lo), lo, SaturFlag::Cloud, false, tc, mc) - q;
    while f_lo > 0.0 && lo > t_min {
        hi = lo;
        lo = (lo - 30.0).max(t_min);
        f_lo = satur_with_tc(p_adiabat(lo), lo, SaturFlag::Cloud, false, tc, mc) - q;
    }
    if f_lo > 0.0 {
        return (f64::NAN, f64::NAN);
    }
    if f_lo == 0.0 {
        return (p_adiabat(lo), lo);
    }

    let mut t_l = 0.5 * (lo + hi);
    for _ in 0..48 {
        let p_l = p_adiabat(t_l);
        let st = saturation_state_with_tc(p_l, t_l, SaturFlag::Cloud, tc, mc);
        let diff = st.qs - q;
        if diff.abs() <= 1.0e-14 * q || (hi - lo) <= 1.0e-12 * hi.max(1.0) {
            break;
        }
        if diff > 0.0 {
            hi = t_l;
        } else {
            lo = t_l;
        }

        let g = fast_ln_f64(st.qs / q);
        let total_dqs_dt = if st.dqs_dt > 0.0 {
            st.dqs_dt - st.qs * (1.0 + tc.retv() * st.qs) * inv_kappa / t_l
        } else {
            0.0
        };
        let dg_dt = total_dqs_dt / st.qs;
        let t_next = if dg_dt > 0.0 && g.is_finite() {
            let cand = t_l - g / dg_dt;
            if cand > lo && cand < hi {
                cand
            } else {
                0.5 * (lo + hi)
            }
        } else {
            0.5 * (lo + hi)
        };
        let step = (t_next - t_l).abs();
        t_l = t_next;
        if step <= 1.0e-12 * t_l.max(1.0) {
            break;
        }
    }

    (p_adiabat(t_l), t_l)
}

/// Lifting condensation level `(p_lcl [Pa], T_lcl [K])` along constant potential temperature
/// `theta` and specific humidity `q` (returning `(p, t)` when already saturated).
#[inline]
pub fn lcl_point(p: f64, t: f64, q: f64, constants: Option<&ThermodynamicConstants>) -> (f64, f64) {
    lcl_point_with_moist_constants(p, t, q, constants, None)
}

/// Lifting condensation level `(p_lcl [Pa], T_lcl [K])` with custom [`ThermodynamicConstants`]
/// and [`MoistThermoConstants`].
#[inline]
pub fn lcl_point_with_moist_constants(
    p: f64,
    t: f64,
    q: f64,
    constants: Option<&ThermodynamicConstants>,
    moist_constants: Option<&MoistThermoConstants>,
) -> (f64, f64) {
    dispatch_point_moist!(
        constants,
        moist_constants,
        (f64::NAN, f64::NAN),
        |tc, mc| lcl_with_tc(p, t, q, tc, mc)
    )
}

/// Lifting condensation level `(p_lcl, T_lcl)` across aligned slices.
pub fn lcl_batch<T: FullposFloat>(
    p: &[T],
    t: &[T],
    q: &[T],
    constants: Option<&ThermodynamicConstants>,
) -> Result<(Vec<T>, Vec<T>)> {
    lcl_batch_with_moist_constants(p, t, q, constants, None)
}

/// Lifting condensation level `(p_lcl, T_lcl)` across aligned slices with custom
/// [`ThermodynamicConstants`] and [`MoistThermoConstants`].
pub fn lcl_batch_with_moist_constants<T: FullposFloat>(
    p: &[T],
    t: &[T],
    q: &[T],
    constants: Option<&ThermodynamicConstants>,
    moist_constants: Option<&MoistThermoConstants>,
) -> Result<(Vec<T>, Vec<T>)> {
    let n = validate_slice_triple(p, t, q, "p", "t", "q")?;
    dispatch_batch_moist!(constants, moist_constants, |tc, mc| eval_pair_tiled(
        n,
        |i| lcl_with_tc(p[i].to_f64(), t[i].to_f64(), q[i].to_f64(), tc, mc)
    ))
}

#[inline(always)]
fn qsupersatclip_with_tc<C: MoistThermoSource, M: MoistConstSource>(
    p: f64,
    t: f64,
    q: f64,
    flag: SaturFlag,
    tc: C,
    mc: M,
) -> f64 {
    let qs = satur_with_tc(p, t, flag, false, tc, mc);
    if !q.is_finite() || !qs.is_finite() {
        return f64::NAN;
    }
    q.clamp(0.0, qs.max(0.0))
}

/// Clamp specific humidity to `[0, q_sat(p, T)]` (`fpsaturcap.F90`).
#[inline]
pub fn qsupersatclip_point(
    p: f64,
    t: f64,
    q: f64,
    flag: SaturFlag,
    constants: Option<&ThermodynamicConstants>,
) -> f64 {
    qsupersatclip_point_with_moist_constants(p, t, q, flag, constants, None)
}

/// Clamp specific humidity to `[0, q_sat(p, T)]` with custom [`ThermodynamicConstants`] and
/// [`MoistThermoConstants`].
#[inline]
pub fn qsupersatclip_point_with_moist_constants(
    p: f64,
    t: f64,
    q: f64,
    flag: SaturFlag,
    constants: Option<&ThermodynamicConstants>,
    moist_constants: Option<&MoistThermoConstants>,
) -> f64 {
    dispatch_point_moist!(constants, moist_constants, f64::NAN, |tc, mc| {
        qsupersatclip_with_tc(p, t, q, flag, tc, mc)
    })
}

/// Clamp specific humidity to `[0, q_sat(p, T)]` across aligned slices.
pub fn qsupersatclip_batch<T: FullposFloat>(
    p: &[T],
    t: &[T],
    q: &[T],
    flag: SaturFlag,
    constants: Option<&ThermodynamicConstants>,
) -> Result<Vec<T>> {
    qsupersatclip_batch_with_moist_constants(p, t, q, flag, constants, None)
}

/// Clamp specific humidity to `[0, q_sat(p, T)]` across aligned slices with custom
/// [`ThermodynamicConstants`] and [`MoistThermoConstants`].
pub fn qsupersatclip_batch_with_moist_constants<T: FullposFloat>(
    p: &[T],
    t: &[T],
    q: &[T],
    flag: SaturFlag,
    constants: Option<&ThermodynamicConstants>,
    moist_constants: Option<&MoistThermoConstants>,
) -> Result<Vec<T>> {
    let n = validate_slice_triple(p, t, q, "p", "t", "q")?;
    dispatch_batch_moist!(constants, moist_constants, |tc, mc| eval_pointwise_tiled(
        n,
        |i| qsupersatclip_with_tc(p[i].to_f64(), t[i].to_f64(), q[i].to_f64(), flag, tc, mc)
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use fullpos_core::PAR_WORK_THRESHOLD;

    fn custom_constants() -> ThermodynamicConstants {
        ThermodynamicConstants::from_overrides(
            Some(288.0),
            Some(462.0),
            None,
            None,
            Some(1008.0),
            None,
            None,
            Some(2.501e6),
            Some(273.15),
        )
        .unwrap()
    }

    #[test]
    fn cy49r1_constants_and_statement_functions_match_phases() {
        assert!((R2ES * (1.0 + (RV / RD - 1.0)) - 611.21).abs() < 1.0e-12);
        assert_eq!(RTWAT, RTT);
        assert_eq!(RTICE, RTT - 23.0);
        assert_eq!(RTICECU, RTT - 23.0);
        assert_eq!(ZQMAX, 0.5);
        assert_eq!(RLPAL1, 0.15);
        assert_eq!(RLPAL2, 20.0);
        assert!((RLPTRC - (RTICE + (RTWAT - RTICE) / 2.0_f64.sqrt())).abs() < 1.0e-12);
        assert!(MoistThermoConstants::default().is_default());
        assert!(MoistThermoConstants::default().validate().is_ok());

        // Water phase (T > RTWAT)
        assert_eq!(foealfa(RTT + 5.0), 1.0);
        assert_eq!(foealfcu(RTT + 5.0), 1.0);
        assert!((foeldcpm(RTT + 5.0) - RALVDCP).abs() < 1.0e-12);
        assert!((foeldcpmcu(RTT + 5.0) - RALVDCP).abs() < 1.0e-12);

        // Ice phase (T < RTICE)
        assert_eq!(foealfa(RTT - 30.0), 0.0);
        assert_eq!(foealfcu(RTT - 30.0), 0.0);
        assert!((foeldcpm(RTT - 30.0) - RALSDCP).abs() < 1.0e-12);
        assert!((foeldcpmcu(RTT - 30.0) - RALSDCP).abs() < 1.0e-12);

        // Mixed-phase midpoint (T = RTT - 11.5 K -> alpha = 0.25)
        let t_mid = RTT - 11.5;
        assert!((foealfa(t_mid) - 0.25).abs() < 1.0e-14);
        assert!((foealfcu(t_mid) - 0.25).abs() < 1.0e-14);
        assert!((foeewm(t_mid) - foeewmcu(t_mid)).abs() < 1.0e-12);
        assert!((foedem(t_mid) - foedemcu(t_mid)).abs() < 1.0e-14);
        assert!((foeldcpm(t_mid) - (0.25 * RALVDCP + 0.75 * RALSDCP)).abs() < 1.0e-12);

        // Triple point e_s == 611.21 Pa
        assert!((foeewm(RTT) - R2ES).abs() < 1.0e-11);
    }

    #[test]
    fn satur_and_saturation_state_cover_water_ice_mixed_and_ldphylin() {
        let p = 85_000.0;
        for t in [235.0, 263.16, 273.16, 293.16] {
            let qs_cloud = satur_point(p, t, SaturFlag::Cloud, false, None);
            let qs_conv = satur_point(p, t, SaturFlag::Convection, false, None);
            let qs_lin = satur_point(p, t, SaturFlag::Cloud, true, None);
            assert!(qs_cloud > 0.0 && qs_cloud < 1.0);
            assert!((qs_cloud - qs_conv).abs() < 1.0e-15);
            assert!((qs_cloud - qs_lin).abs() < 1.0e-15);

            let st = saturation_state_point(p, t, SaturFlag::Cloud, None);
            assert!((st.qs - qs_cloud).abs() < 1.0e-15);
            assert!(st.es > 0.0 && st.dqs_dt > 0.0);

            // Finite-difference check on analytical dqs_dt (avoiding C1 kink right at RTT)
            if (t - RTT).abs() > 0.1 {
                let h = 1.0e-4;
                let fd = (satur_point(p, t + h, SaturFlag::Cloud, false, None)
                    - satur_point(p, t - h, SaturFlag::Cloud, false, None))
                    / (2.0 * h);
                assert!((st.dqs_dt - fd).abs() < 1.0e-9);
            }
        }

        // Clamping at low pressure (ZQMAX = 0.5 -> q_s = 0.5 / (1 - 0.5 * RETV))
        let st_low_p = saturation_state_point(100.0, 320.0, SaturFlag::Cloud, None);
        let expected_cap = 0.5 / (1.0 - 0.5 * (RV / RD - 1.0));
        assert!((st_low_p.qs - expected_cap).abs() < 1.0e-14);
        assert_eq!(st_low_p.dqs_dt, 0.0);
    }

    #[test]
    fn cuadjtq_modes_and_ldphylin_behave_as_specified() {
        let p = 80_000.0;

        // 1. UpdraftCondensation (KCALL=1): condenses supersaturated air, leaves subsaturated untouched
        let t_sup = 285.0;
        let q_sup = 0.015;
        let (t1, q1) = cuadjtq_point(
            p,
            t_sup,
            q_sup,
            CuadjtqMode::UpdraftCondensation,
            false,
            false,
            None,
        );
        assert!(t1 > t_sup && q1 < q_sup);
        let qs1 = satur_point(p, t1, SaturFlag::Convection, false, None);
        assert!((q1 - qs1).abs() < 1.0e-5);

        let q_sub = 0.002;
        let (t1_sub, q1_sub) = cuadjtq_point(
            p,
            t_sup,
            q_sub,
            CuadjtqMode::UpdraftCondensation,
            false,
            false,
            None,
        );
        assert_eq!((t1_sub, q1_sub), (t_sup, q_sub));

        // 2. DowndraftEvaporation (KCALL=2): evaporates into subsaturated air, leaves supersaturated untouched
        let (t2_sub, q2_sub) = cuadjtq_point(
            p,
            t_sup,
            q_sub,
            CuadjtqMode::DowndraftEvaporation,
            false,
            false,
            None,
        );
        assert!(t2_sub < t_sup && q2_sub > q_sub);
        let (t2_sup, q2_sup) = cuadjtq_point(
            p,
            t_sup,
            q_sup,
            CuadjtqMode::DowndraftEvaporation,
            false,
            false,
            None,
        );
        assert_eq!((t2_sup, q2_sup), (t_sup, q_sup));

        // 3. Modes 0, 3, 4, 5: unconstrained both-sign 2-pass adjustment
        for mode in [
            CuadjtqMode::EnvInit,
            CuadjtqMode::ConvectiveSaturation,
            CuadjtqMode::MoistSaturationMasked,
            CuadjtqMode::MoistSaturation,
        ] {
            let (ta, qa) = cuadjtq_point(p, t_sup, q_sub, mode, false, false, None);
            assert!(ta < t_sup && qa > q_sub);
            let qsa = satur_point(p, ta, SaturFlag::Cloud, false, None);
            assert!((qa - qsa).abs() < 5.0e-5);
        }

        // 4. UpdraftCondensationMaskedWater (KCALL=6): water_only_mask uses liquid curve below RTICE
        let t_cold = 245.0;
        let q_cold_sup = 0.001;
        let (tw_only, qw_only) = cuadjtq_point(
            p,
            t_cold,
            q_cold_sup,
            CuadjtqMode::UpdraftCondensationMaskedWater,
            false,
            true,
            None,
        );
        let (tmix, qmix) = cuadjtq_point(
            p,
            t_cold,
            q_cold_sup,
            CuadjtqMode::UpdraftCondensationMaskedWater,
            false,
            false,
            None,
        );
        assert!(qw_only > qmix && tw_only < tmix);

        // 5. ldphylin = true uses smooth tanh(RLPAL1 * (T - RLPTRC)) across mixed phase
        let t_near_freeze = RTT - 2.0;
        let q_nf = 0.005;
        let (tl_lin, ql_lin) = cuadjtq_point(
            p,
            t_near_freeze,
            q_nf,
            CuadjtqMode::MoistSaturation,
            true,
            false,
            None,
        );
        let (tl_std, ql_std) = cuadjtq_point(
            p,
            t_near_freeze,
            q_nf,
            CuadjtqMode::MoistSaturation,
            false,
            false,
            None,
        );
        assert!(tl_lin.is_finite() && ql_lin.is_finite());
        assert!((tl_lin - tl_std).abs() > 1.0e-5 || (ql_lin - ql_std).abs() > 1.0e-7);

        // Exact CY49R1 ldphylin parity point (mixed-phase supersaturated parcel)
        let (tl_ref, ql_ref) = cuadjtq_point(
            65_000.0,
            260.0,
            0.0045,
            CuadjtqMode::MoistSaturationMasked,
            true,
            false,
            None,
        );
        assert!((tl_ref - 264.481_812_097_510_3).abs() < 1.0e-12);
        assert!((ql_ref - 0.002_891_891_394_286_728_4).abs() < 1.0e-14);
    }

    #[test]
    fn derived_wet_bulb_lcl_and_clip_satisfy_invariants() {
        let p = 95_000.0;
        let t = 295.0;
        let q = 0.008;

        // Wet-bulb temperature: Tw <= T and saturated at (p, Tw)
        let tw = wet_bulb_temperature_point(p, t, q, None);
        assert!(tw <= t && tw > 270.0);
        let q_at_tw = satur_point(p, tw, SaturFlag::Cloud, false, None);
        assert!(q_at_tw > q);

        // Already saturated air: Tw == T and LCL == (p, t)
        let qs = satur_point(p, t, SaturFlag::Cloud, false, None);
        assert_eq!(wet_bulb_temperature_point(p, t, qs * 1.1, None), t);
        assert_eq!(lcl_point(p, t, qs * 1.1, None), (p, t));

        // LCL: lower p, lower T, exact saturation at (p_lcl, t_lcl), and Poisson invariant
        let (p_lcl, t_lcl) = lcl_point(p, t, q, None);
        assert!(p_lcl < p && p_lcl > 0.0);
        assert!(t_lcl < t && t_lcl > 200.0);
        let qs_lcl = satur_point(p_lcl, t_lcl, SaturFlag::Cloud, false, None);
        assert!((qs_lcl - q).abs() < 1.0e-12);
        let theta_0 = t * (100_000.0 / p).powf(RD / RCPD);
        let theta_lcl = t_lcl * (100_000.0 / p_lcl).powf(RD / RCPD);
        assert!((theta_0 - theta_lcl).abs() < 1.0e-10);

        // qsupersatclip
        assert_eq!(
            qsupersatclip_point(p, t, -0.01, SaturFlag::Cloud, None),
            0.0
        );
        assert_eq!(qsupersatclip_point(p, t, q, SaturFlag::Cloud, None), q);
        assert_eq!(
            qsupersatclip_point(p, t, qs * 1.5, SaturFlag::Cloud, None),
            qs
        );
    }

    #[test]
    fn batch_f32_f64_and_custom_constants_parity() {
        let custom = custom_constants();
        let n = PAR_WORK_THRESHOLD + 64;
        let p_f64: Vec<f64> = (0..n)
            .map(|i| 50_000.0 + (i % 500) as f64 * 100.0)
            .collect();
        let t_f64: Vec<f64> = (0..n).map(|i| 250.0 + (i % 50) as f64).collect();
        let q_f64: Vec<f64> = (0..n).map(|i| 0.001 + (i % 15) as f64 * 0.001).collect();

        let p_f32: Vec<f32> = p_f64.iter().map(|&v| v as f32).collect();
        let t_f32: Vec<f32> = t_f64.iter().map(|&v| v as f32).collect();
        let q_f32: Vec<f32> = q_f64.iter().map(|&v| v as f32).collect();

        let sat_64 = satur_batch(&p_f64, &t_f64, SaturFlag::Cloud, false, Some(&custom)).unwrap();
        let sat_32 = satur_batch(&p_f32, &t_f32, SaturFlag::Cloud, false, Some(&custom)).unwrap();
        assert_eq!(sat_64.len(), n);
        assert_eq!(sat_32.len(), n);
        for i in [0, 123, n - 1] {
            let pt = satur_point(p_f64[i], t_f64[i], SaturFlag::Cloud, false, Some(&custom));
            assert!((sat_64[i] - pt).abs() < 1.0e-15);
            assert!(((sat_32[i] as f64) - pt).abs() < 1.0e-5);
        }

        let (ct_64, cq_64) = cuadjtq_batch(
            &p_f64,
            &t_f64,
            &q_f64,
            CuadjtqMode::MoistSaturation,
            false,
            Some(&custom),
        )
        .unwrap();
        let (ct_32, cq_32) = cuadjtq_batch(
            &p_f32,
            &t_f32,
            &q_f32,
            CuadjtqMode::MoistSaturation,
            false,
            Some(&custom),
        )
        .unwrap();
        for i in [0, 500, n - 1] {
            let (pt_t, pt_q) = cuadjtq_point(
                p_f64[i],
                t_f64[i],
                q_f64[i],
                CuadjtqMode::MoistSaturation,
                false,
                false,
                Some(&custom),
            );
            assert!((ct_64[i] - pt_t).abs() < 1.0e-13);
            assert!((cq_64[i] - pt_q).abs() < 1.0e-15);
            assert!(((ct_32[i] as f64) - pt_t).abs() < 1.0e-3);
            assert!(((cq_32[i] as f64) - pt_q).abs() < 1.0e-5);
        }

        let tw_64 =
            wet_bulb_temperature_batch(&p_f64[..32], &t_f64[..32], &q_f64[..32], Some(&custom))
                .unwrap();
        let (lp_64, lt_64) =
            lcl_batch(&p_f64[..32], &t_f64[..32], &q_f64[..32], Some(&custom)).unwrap();
        let qc_64 = qsupersatclip_batch(
            &p_f64[..32],
            &t_f64[..32],
            &q_f64[..32],
            SaturFlag::Convection,
            Some(&custom),
        )
        .unwrap();
        for i in 0..32 {
            assert!(tw_64[i] <= t_f64[i]);
            assert!(lp_64[i] <= p_f64[i] && lt_64[i] <= t_f64[i]);
            assert!(qc_64[i] >= 0.0 && qc_64[i] <= sat_64[i] + 1.0e-12);
        }

        // Dimension mismatch & empty inputs
        assert!(satur_batch(&p_f64[..4], &t_f64[..3], SaturFlag::Cloud, false, None).is_err());
        assert!(
            cuadjtq_batch::<f64>(&[], &[], &[], CuadjtqMode::EnvInit, false, None)
                .unwrap()
                .0
                .is_empty()
        );
    }

    #[test]
    fn custom_moist_thermo_constants_validation_and_overrides() {
        let def = MoistThermoConstants::default();
        assert!(def.is_default());
        assert!(def.validate().is_ok());

        // Invalid overrides fail validation
        for bad in [
            MoistThermoConstants { r3les: 0.0, ..def },
            MoistThermoConstants {
                rtice_offset: -1.0,
                ..def
            },
            MoistThermoConstants {
                rticecu_offset: 0.0,
                ..def
            },
            MoistThermoConstants { zqmax: 1.0, ..def },
            MoistThermoConstants {
                rlpal1: f64::NAN,
                ..def
            },
            MoistThermoConstants {
                r4les: f64::INFINITY,
                ..def
            },
        ] {
            assert!(bad.validate().is_err());
            assert!(satur_batch_with_moist_constants(
                &[85_000.0],
                &[280.0],
                SaturFlag::Cloud,
                false,
                None,
                Some(&bad),
            )
            .is_err());
        }

        // Distinct rtice_offset vs rticecu_offset separates Cloud vs Convection in mixed phase
        let custom_mc = MoistThermoConstants {
            r3les: 17.67,
            r4les: 29.65,
            rtice_offset: 38.0,
            rticecu_offset: 12.0,
            zqmax: 0.4,
            rlpal1: 0.25,
            ..def
        };
        assert!(!custom_mc.is_default());
        assert!(custom_mc.validate().is_ok());

        let p = 85_000.0;
        let t_mix = RTT - 10.0;
        let qs_cloud = satur_point_with_moist_constants(
            p,
            t_mix,
            SaturFlag::Cloud,
            false,
            None,
            Some(&custom_mc),
        );
        let qs_conv = satur_point_with_moist_constants(
            p,
            t_mix,
            SaturFlag::Convection,
            false,
            None,
            Some(&custom_mc),
        );
        assert!(qs_cloud > qs_conv);

        // State derivative finite-difference parity under custom moist constants
        let st = saturation_state_point_with_moist_constants(
            p,
            t_mix,
            SaturFlag::Cloud,
            None,
            Some(&custom_mc),
        );
        let h = 1.0e-4;
        let fd = (satur_point_with_moist_constants(
            p,
            t_mix + h,
            SaturFlag::Cloud,
            false,
            None,
            Some(&custom_mc),
        ) - satur_point_with_moist_constants(
            p,
            t_mix - h,
            SaturFlag::Cloud,
            false,
            None,
            Some(&custom_mc),
        )) / (2.0 * h);
        assert!((st.dqs_dt - fd).abs() < 1.0e-9);

        // All batch & point *_with_moist_constants match default when given Some(&def)
        let q = 0.005;
        assert_eq!(
            cuadjtq_point_with_moist_constants(
                p,
                280.0,
                q,
                CuadjtqMode::MoistSaturation,
                true,
                false,
                None,
                Some(&def),
            ),
            cuadjtq_point(p, 280.0, q, CuadjtqMode::MoistSaturation, true, false, None)
        );
        let (ct, cq) = cuadjtq_batch_with_moist_constants(
            &[p],
            &[280.0],
            &[q],
            CuadjtqMode::MoistSaturation,
            true,
            None,
            Some(&custom_mc),
        )
        .unwrap();
        let (pt_t, pt_q) = cuadjtq_point_with_moist_constants(
            p,
            280.0,
            q,
            CuadjtqMode::MoistSaturation,
            true,
            false,
            None,
            Some(&custom_mc),
        );
        assert!((ct[0] - pt_t).abs() < 1.0e-13);
        assert!((cq[0] - pt_q).abs() < 1.0e-15);

        let tw_pt =
            wet_bulb_temperature_point_with_moist_constants(p, 285.0, q, None, Some(&custom_mc));
        let tw_b = wet_bulb_temperature_batch_with_moist_constants(
            &[p],
            &[285.0],
            &[q],
            None,
            Some(&custom_mc),
        )
        .unwrap();
        assert!((tw_b[0] - tw_pt).abs() < 1.0e-13 && tw_pt <= 285.0);

        let (p_lcl, t_lcl) = lcl_point_with_moist_constants(p, 285.0, q, None, Some(&custom_mc));
        let (lp_b, lt_b) =
            lcl_batch_with_moist_constants(&[p], &[285.0], &[q], None, Some(&custom_mc)).unwrap();
        assert!((lp_b[0] - p_lcl).abs() < 1.0e-10 && (lt_b[0] - t_lcl).abs() < 1.0e-13);
        let qs_lcl = satur_point_with_moist_constants(
            p_lcl,
            t_lcl,
            SaturFlag::Cloud,
            false,
            None,
            Some(&custom_mc),
        );
        assert!((qs_lcl - q).abs() < 1.0e-12);

        let clip_pt = qsupersatclip_point_with_moist_constants(
            p,
            280.0,
            0.05,
            SaturFlag::Convection,
            None,
            Some(&custom_mc),
        );
        let clip_b = qsupersatclip_batch_with_moist_constants(
            &[p],
            &[280.0],
            &[0.05],
            SaturFlag::Convection,
            None,
            Some(&custom_mc),
        )
        .unwrap();
        assert!((clip_b[0] - clip_pt).abs() < 1.0e-15);

        let bad_es = MoistThermoConstants {
            es_triple_point: 0.0,
            ..MoistThermoConstants::default()
        };
        assert!(bad_es.validate().is_err());
        let es_cus = MoistThermoConstants {
            es_triple_point: 700.0,
            ..MoistThermoConstants::default()
        };
        let qs_def =
            satur_point_with_moist_constants(p, 285.0, SaturFlag::Cloud, false, None, None);
        let qs_es = satur_point_with_moist_constants(
            p,
            285.0,
            SaturFlag::Cloud,
            false,
            None,
            Some(&es_cus),
        );
        assert_ne!(qs_es, qs_def);
    }

    #[test]
    fn thermodynamic_constants_tetens_and_triple_point_propagate_when_moist_is_none() {
        let def_tc = ThermodynamicConstants::default();
        let cus_tc = ThermodynamicConstants {
            es_triple_point: 625.0,
            r3les: 17.7,
            r4les: 30.0,
            r3ies: 22.8,
            r4ies: -2.0,
            rtice_offset: 16.0,
            ..def_tc
        };
        let custom = resolve_custom_thermo(Some(&cus_tc)).unwrap();

        assert_ne!(
            foeewm_with_tc(262.0, custom),
            foeewm_with_tc(262.0, DefaultThermo)
        );
        assert_ne!(
            satur_qsat_with_moist_opt(262.0, 85_000.0, custom, None),
            satur_qsat_with_moist_opt(262.0, 85_000.0, DefaultThermo, None)
        );
        let inv_off = 1.0 / 23.0;
        assert_ne!(
            satur_conv_with_tc(
                85_000.0,
                262.0,
                SaturFlag::Cloud,
                false,
                23.0,
                inv_off,
                custom
            ),
            satur_conv_with_tc(
                85_000.0,
                262.0,
                SaturFlag::Cloud,
                false,
                23.0,
                inv_off,
                DefaultThermo,
            )
        );
        assert_ne!(
            cuadjtq_conv_point(
                80_000.0,
                285.0,
                0.015,
                CuadjtqMode::UpdraftCondensation,
                false,
                false,
                23.0,
                1.0 / 23.0,
                custom,
            ),
            cuadjtq_conv_point(
                80_000.0,
                285.0,
                0.015,
                CuadjtqMode::UpdraftCondensation,
                false,
                false,
                23.0,
                1.0 / 23.0,
                DefaultThermo,
            )
        );
        assert_ne!(
            cuadjtqs_env_init(85_000.0, 285.0, 0.012, custom),
            cuadjtqs_env_init(85_000.0, 285.0, 0.012, DefaultThermo)
        );
        assert_ne!(
            satur_point(85_000.0, 262.0, SaturFlag::Cloud, false, Some(&cus_tc)),
            satur_point(85_000.0, 262.0, SaturFlag::Cloud, false, None)
        );
    }
}
