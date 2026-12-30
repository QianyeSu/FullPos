//! Pure-Rust ECMWF OpenIFS CY50R1 supersaturation removal and cloud saturation adjustment.
//!
//! Implements:
//! - `cloud_supersatcheck.F90`: gridbox-mean Koop/mixed-phase supersaturation check
//!   and phase partitioning (`kftliqice = 1, 2, 3`) (`diagnose_cloud_supersatcheck_*`)
//! - `supsat.F90`: multi-level column supersaturation tendency update (`diagnose_supsat_*`)
//! - `cloud_satadj.F90`: prognostic cloud saturation adjustment (`QSATMIXADJ`, `QSATWATADJ`,
//!   clear-air/in-cloud condensation, evaporation, and supersaturation clipping)
//!   (`diagnose_cloud_satadj_*`)

use fullpos_core::constants::{RCPD, RD, RTT};
use fullpos_core::streaming::{should_parallelize, STREAM_TILE_COLS};
use fullpos_core::thermo::saturation_vapor_pressure_scaled;
use fullpos_core::thermo_constants::{
    resolve_custom_thermo, use_default_thermo, CustomThermo, DefaultThermo, ThermoConstSource,
    ThermodynamicConstants,
};
use fullpos_core::{split_col_tiles, ColTileMut, FullposError, FullposFloat, Result};
use rayon::prelude::*;

use crate::convection::{adaptive_tile_plan, verify_all_lens, verify_nlev_min};
use crate::execution::{validate_top_down_fields, VerticalOrder};
use crate::moist_thermo::{
    clamp_t_safe, foealfa, foedem, foedem_from_alpha, foeewm, foeldcpm, foeldcpm_from_alpha,
    mixed_alpha_from_span, resolve_moist_with_thermo, zew_from_alpha, CustomMoist, DefaultMoist,
    MoistConstSource, MoistThermoConstants, MoistThermoSource, R2ES, R4LES, R5LES, RALSDCP,
    RALVDCP, ZQMAX,
};

// ---------------------------------------------------------------------------
// OpenIFS CY50R1 `YOECLDP` (`sucldp.F90`) & `YOETHF` (`suphec.F90`) defaults
// ---------------------------------------------------------------------------

/// Default base critical relative humidity (`YDECLDP::RAMID`, `sucldp.F90`).
pub const DEFAULT_RAMID: f64 = 0.8;
/// Default minimum cloud fraction cutoff (`YDECLDP::RAMIN`, `sucldp.F90`).
pub const DEFAULT_RAMIN: f64 = 1.0e-8;
/// Default minimum cloud condensate cutoff (`YDECLDP::RLMIN`, `sucldp.F90`).
pub const DEFAULT_RLMIN: f64 = 1.0e-8;
/// Default homogeneous freezing threshold \[K\] (`YDECLDP::RTHOMO = RTT - 38.0`, `sucldp.F90`).
pub const DEFAULT_RTHOMO: f64 = RTT - 38.0;
/// Default ice supersaturation removal timescale \[s\] (`YDECLDP::RKOOPTAU = 2 * 3600`, `sucldp.F90`).
pub const DEFAULT_RKOOPTAU: f64 = 7200.0;
/// Default Koop curve intercept (`YOETHF::RKOOP1`, `suphec.F90`).
pub const DEFAULT_RKOOP1: f64 = 2.583;
/// Default Koop curve slope [K-1] (`YOETHF::RKOOP2`, `suphec.F90`).
pub const DEFAULT_RKOOP2: f64 = 0.48116e-2;
/// Default numerical security threshold (`ZEPSEC`, `cloud_supersatcheck.F90` / `cloud_satadj.F90`).
pub const DEFAULT_ZEPSEC: f64 = 1.0e-14;
/// Default minimum temperature safety floor \[K\] (`cloud_supersatcheck.F90` / `cloud_satadj.F90`).
pub const DEFAULT_MIN_T_K: f64 = 160.0;
/// Default sigma threshold above which critical RH ramps toward `1.0` (`0.8`).
pub const DEFAULT_SIGMA_RHC_THRESH: f64 = 0.8;
/// Default blend weight between Koop and mixed-phase saturation (`0.5`).
pub const DEFAULT_KOOP_BLEND_WEIGHT: f64 = 0.5;
/// Default temperature offset \[K\] in `kftliqice = 3` `tanh` partition (`14.0`).
pub const DEFAULT_TANH_OFFSET_K: f64 = 14.0;
/// Default temperature scale \[K\] in `kftliqice = 3` `tanh` partition (`6.0`).
pub const DEFAULT_TANH_SCALE_K: f64 = 6.0;
/// Default clear-air condensation denominator factor (`2.0`, `cloud_satadj.F90`).
pub const DEFAULT_ENV_COND_DENOM_FACTOR: f64 = 2.0;

/// Liquid/ice phase-partitioning mode matching OpenIFS CY50R1 `CLOUD_SUPERSATCHECK` (`KFTLIQICE`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SupersatPhasePartition {
    /// `KFTLIQICE = 1`: partition liquid and ice via `FOEALFA(T)` and heat via `FOELDCPM(T)`.
    MixedPhase = 1,
    /// `KFTLIQICE = 2`: all liquid for `T >= RTHOMO`, all ice for `T < RTHOMO`.
    HomoFreeze = 2,
    /// `KFTLIQICE = 3`: `tanh` mixed-phase ramp between `RTHOMO` and `RTT`.
    TanhMixedPhase = 3,
}

/// Validated runtime constants for OpenIFS CY50R1 `CLOUD_SUPERSATCHECK`, `SUPSAT`, and `CLOUD_SATADJ`.
///
/// Defaults match ECMWF OpenIFS CY50R1 (`sucldp.F90` and `suphec.F90`) bit-for-bit.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CloudSatAdjConstants {
    /// Base critical relative humidity (`YDECLDP::RAMID`, default `0.8`).
    pub ramid: f64,
    /// Minimum cloud fraction cutoff (`YDECLDP::RAMIN`, default `1.0e-8`).
    pub ramin: f64,
    /// Minimum cloud condensate cutoff (`YDECLDP::RLMIN`, default `1.0e-8`).
    pub rlmin: f64,
    /// Homogeneous freezing temperature threshold \[K\] (`YDECLDP::RTHOMO`, default `235.16`).
    pub rthomo: f64,
    /// Ice supersaturation overcast relaxation timescale \[s\] (`YDECLDP::RKOOPTAU`, default `7200.0`).
    pub rkooptau: f64,
    /// Koop homogeneous nucleation curve intercept (`YOETHF::RKOOP1`, default `2.583`).
    pub rkoop1: f64,
    /// Koop homogeneous nucleation curve slope [K-1] (`YOETHF::RKOOP2`, default `0.0048116`).
    pub rkoop2: f64,
    /// Numerical security threshold (`ZEPSEC`, default `1.0e-14`).
    pub zepsec: f64,
    /// Minimum temperature safety floor \[K\] (default `160.0`).
    pub min_t_k: f64,
    /// Sigma threshold above which critical RH ramps to `1.0` (default `0.8`).
    pub sigma_rhc_thresh: f64,
    /// Blend weight between Koop saturation and mixed-phase saturation (default `0.5`).
    pub koop_blend_weight: f64,
    /// Temperature offset \[K\] in `kftliqice = 3` `tanh` partition (default `14.0`).
    pub tanh_offset_k: f64,
    /// Temperature scale \[K\] in `kftliqice = 3` `tanh` partition (default `6.0`).
    pub tanh_scale_k: f64,
    /// Clear-air condensation denominator factor (`2.0`, `cloud_satadj.F90`).
    pub env_cond_denom_factor: f64,
}

const DEFAULT_CLOUD_SATADJ_CONSTANTS: CloudSatAdjConstants = CloudSatAdjConstants {
    ramid: DEFAULT_RAMID,
    ramin: DEFAULT_RAMIN,
    rlmin: DEFAULT_RLMIN,
    rthomo: DEFAULT_RTHOMO,
    rkooptau: DEFAULT_RKOOPTAU,
    rkoop1: DEFAULT_RKOOP1,
    rkoop2: DEFAULT_RKOOP2,
    zepsec: DEFAULT_ZEPSEC,
    min_t_k: DEFAULT_MIN_T_K,
    sigma_rhc_thresh: DEFAULT_SIGMA_RHC_THRESH,
    koop_blend_weight: DEFAULT_KOOP_BLEND_WEIGHT,
    tanh_offset_k: DEFAULT_TANH_OFFSET_K,
    tanh_scale_k: DEFAULT_TANH_SCALE_K,
    env_cond_denom_factor: DEFAULT_ENV_COND_DENOM_FACTOR,
};

impl Default for CloudSatAdjConstants {
    #[inline]
    fn default() -> Self {
        DEFAULT_CLOUD_SATADJ_CONSTANTS
    }
}

impl CloudSatAdjConstants {
    /// Validate that every cloud saturation adjustment constant is finite and in physical bounds.
    pub fn validate(&self) -> Result<()> {
        for (name, val) in [
            ("rthomo", self.rthomo),
            ("rkooptau", self.rkooptau),
            ("rkoop1", self.rkoop1),
            ("zepsec", self.zepsec),
            ("min_t_k", self.min_t_k),
            ("tanh_scale_k", self.tanh_scale_k),
            ("env_cond_denom_factor", self.env_cond_denom_factor),
        ] {
            if !val.is_finite() || val <= 0.0 {
                return Err(FullposError::InvalidArgument(format!(
                    "CloudSatAdjConstants.{name} must be finite and positive, got {val}"
                )));
            }
        }
        if !self.rkoop2.is_finite() || self.rkoop2 < 0.0 {
            return Err(FullposError::InvalidArgument(format!(
                "CloudSatAdjConstants.rkoop2 must be finite and non-negative, got {}",
                self.rkoop2
            )));
        }
        if !self.tanh_offset_k.is_finite() {
            return Err(FullposError::InvalidArgument(format!(
                "CloudSatAdjConstants.tanh_offset_k must be finite, got {}",
                self.tanh_offset_k
            )));
        }
        if !self.ramid.is_finite() || self.ramid <= 0.0 || self.ramid > 1.0 {
            return Err(FullposError::InvalidArgument(format!(
                "CloudSatAdjConstants.ramid must be finite and in (0, 1], got {}",
                self.ramid
            )));
        }
        for (name, val) in [
            ("ramin", self.ramin),
            ("rlmin", self.rlmin),
            ("sigma_rhc_thresh", self.sigma_rhc_thresh),
        ] {
            if !val.is_finite() || val < 0.0 || val >= 1.0 {
                return Err(FullposError::InvalidArgument(format!(
                    "CloudSatAdjConstants.{name} must be finite and in [0, 1), got {val}"
                )));
            }
        }
        if !self.koop_blend_weight.is_finite()
            || self.koop_blend_weight < 0.0
            || self.koop_blend_weight > 1.0
        {
            return Err(FullposError::InvalidArgument(format!(
                "CloudSatAdjConstants.koop_blend_weight must be finite and in [0, 1], got {}",
                self.koop_blend_weight
            )));
        }
        Ok(())
    }

    /// Return `true` when every field equals the OpenIFS CY50R1 default bit-for-bit.
    #[inline]
    pub fn is_default(&self) -> bool {
        *self == DEFAULT_CLOUD_SATADJ_CONSTANTS
    }
}

// ---------------------------------------------------------------------------
// Compact 2-way zero-overhead dispatch (Default vs Custom)
// ---------------------------------------------------------------------------

trait SupersatEnv: Copy + Sync {
    fn rg(self) -> f64;
    fn zrdcp(self) -> f64;
    fn retv(self) -> f64;
    fn rtt(self) -> f64;
    fn ralvdcp(self) -> f64;
    fn ralsdcp(self) -> f64;
    fn r4les(self) -> f64;
    fn r5les(self) -> f64;
    fn zqmax(self) -> f64;

    fn ramid(self) -> f64;
    fn ramin(self) -> f64;
    fn rlmin(self) -> f64;
    fn rthomo(self) -> f64;
    fn rkooptau(self) -> f64;
    fn rkoop1(self) -> f64;
    fn rkoop2(self) -> f64;
    fn zepsec(self) -> f64;
    fn min_t_k(self) -> f64;
    fn sigma_rhc_thresh(self) -> f64;
    fn koop_blend_weight(self) -> f64;
    fn tanh_offset_k(self) -> f64;
    fn tanh_scale_k(self) -> f64;
    fn env_cond_denom_factor(self) -> f64;

    fn foealfa(self, t: f64) -> f64;
    fn foeeliq(self, t: f64) -> f64;
    fn foeew_water_ice(self, t: f64) -> f64;
    fn foeewm(self, t: f64) -> f64;
    fn foedem(self, t: f64) -> f64;
    fn foeldcpm(self, t: f64) -> f64;
}

#[derive(Debug, Clone, Copy)]
struct DefaultSupersatEnv;

impl SupersatEnv for DefaultSupersatEnv {
    #[inline(always)]
    fn rg(self) -> f64 {
        DefaultThermo.g()
    }
    #[inline(always)]
    fn zrdcp(self) -> f64 {
        RD / RCPD
    }
    #[inline(always)]
    fn retv(self) -> f64 {
        DefaultThermo.retv()
    }
    #[inline(always)]
    fn rtt(self) -> f64 {
        RTT
    }
    #[inline(always)]
    fn ralvdcp(self) -> f64 {
        RALVDCP
    }
    #[inline(always)]
    fn ralsdcp(self) -> f64 {
        RALSDCP
    }
    #[inline(always)]
    fn r4les(self) -> f64 {
        R4LES
    }
    #[inline(always)]
    fn r5les(self) -> f64 {
        R5LES
    }
    #[inline(always)]
    fn zqmax(self) -> f64 {
        ZQMAX
    }
    #[inline(always)]
    fn ramid(self) -> f64 {
        DEFAULT_RAMID
    }
    #[inline(always)]
    fn ramin(self) -> f64 {
        DEFAULT_RAMIN
    }
    #[inline(always)]
    fn rlmin(self) -> f64 {
        DEFAULT_RLMIN
    }
    #[inline(always)]
    fn rthomo(self) -> f64 {
        DEFAULT_RTHOMO
    }
    #[inline(always)]
    fn rkooptau(self) -> f64 {
        DEFAULT_RKOOPTAU
    }
    #[inline(always)]
    fn rkoop1(self) -> f64 {
        DEFAULT_RKOOP1
    }
    #[inline(always)]
    fn rkoop2(self) -> f64 {
        DEFAULT_RKOOP2
    }
    #[inline(always)]
    fn zepsec(self) -> f64 {
        DEFAULT_ZEPSEC
    }
    #[inline(always)]
    fn min_t_k(self) -> f64 {
        DEFAULT_MIN_T_K
    }
    #[inline(always)]
    fn sigma_rhc_thresh(self) -> f64 {
        DEFAULT_SIGMA_RHC_THRESH
    }
    #[inline(always)]
    fn koop_blend_weight(self) -> f64 {
        DEFAULT_KOOP_BLEND_WEIGHT
    }
    #[inline(always)]
    fn tanh_offset_k(self) -> f64 {
        DEFAULT_TANH_OFFSET_K
    }
    #[inline(always)]
    fn tanh_scale_k(self) -> f64 {
        DEFAULT_TANH_SCALE_K
    }
    #[inline(always)]
    fn env_cond_denom_factor(self) -> f64 {
        DEFAULT_ENV_COND_DENOM_FACTOR
    }
    #[inline(always)]
    fn foealfa(self, t: f64) -> f64 {
        foealfa(t)
    }
    #[inline(always)]
    fn foeeliq(self, t: f64) -> f64 {
        saturation_vapor_pressure_scaled(t, RTT, R2ES, true)
    }
    #[inline(always)]
    fn foeew_water_ice(self, t: f64) -> f64 {
        let t_safe = clamp_t_safe(t, DefaultMoist);
        let alpha = if t >= RTT { 1.0 } else { 0.0 };
        zew_from_alpha(t_safe, alpha, DefaultThermo, DefaultMoist)
    }
    #[inline(always)]
    fn foeewm(self, t: f64) -> f64 {
        foeewm(t)
    }
    #[inline(always)]
    fn foedem(self, t: f64) -> f64 {
        foedem(t)
    }
    #[inline(always)]
    fn foeldcpm(self, t: f64) -> f64 {
        foeldcpm(t)
    }
}

#[derive(Debug, Clone, Copy)]
struct CustomSupersatEnv {
    tc: CustomThermo,
    mc: CustomMoist,
    cs: CloudSatAdjConstants,
    r5les: f64,
}

impl CustomSupersatEnv {
    fn new(tc: CustomThermo, mc: CustomMoist, cs: CloudSatAdjConstants) -> Self {
        let r5les = mc.r3les() * (tc.t_ref() - mc.r4les());
        Self { tc, mc, cs, r5les }
    }
}

impl SupersatEnv for CustomSupersatEnv {
    #[inline(always)]
    fn rg(self) -> f64 {
        self.tc.g()
    }
    #[inline(always)]
    fn zrdcp(self) -> f64 {
        self.tc.rd() / self.tc.cp_dry()
    }
    #[inline(always)]
    fn retv(self) -> f64 {
        self.tc.retv()
    }
    #[inline(always)]
    fn rtt(self) -> f64 {
        self.tc.t_ref()
    }
    #[inline(always)]
    fn ralvdcp(self) -> f64 {
        self.tc.ralvdcp()
    }
    #[inline(always)]
    fn ralsdcp(self) -> f64 {
        self.tc.ralsdcp()
    }
    #[inline(always)]
    fn r4les(self) -> f64 {
        self.mc.r4les()
    }
    #[inline(always)]
    fn r5les(self) -> f64 {
        self.r5les
    }
    #[inline(always)]
    fn zqmax(self) -> f64 {
        self.mc.zqmax()
    }
    #[inline(always)]
    fn ramid(self) -> f64 {
        self.cs.ramid
    }
    #[inline(always)]
    fn ramin(self) -> f64 {
        self.cs.ramin
    }
    #[inline(always)]
    fn rlmin(self) -> f64 {
        self.cs.rlmin
    }
    #[inline(always)]
    fn rthomo(self) -> f64 {
        self.cs.rthomo
    }
    #[inline(always)]
    fn rkooptau(self) -> f64 {
        self.cs.rkooptau
    }
    #[inline(always)]
    fn rkoop1(self) -> f64 {
        self.cs.rkoop1
    }
    #[inline(always)]
    fn rkoop2(self) -> f64 {
        self.cs.rkoop2
    }
    #[inline(always)]
    fn zepsec(self) -> f64 {
        self.cs.zepsec
    }
    #[inline(always)]
    fn min_t_k(self) -> f64 {
        self.cs.min_t_k
    }
    #[inline(always)]
    fn sigma_rhc_thresh(self) -> f64 {
        self.cs.sigma_rhc_thresh
    }
    #[inline(always)]
    fn koop_blend_weight(self) -> f64 {
        self.cs.koop_blend_weight
    }
    #[inline(always)]
    fn tanh_offset_k(self) -> f64 {
        self.cs.tanh_offset_k
    }
    #[inline(always)]
    fn tanh_scale_k(self) -> f64 {
        self.cs.tanh_scale_k
    }
    #[inline(always)]
    fn env_cond_denom_factor(self) -> f64 {
        self.cs.env_cond_denom_factor
    }
    #[inline(always)]
    fn foealfa(self, t: f64) -> f64 {
        mixed_alpha_from_span(
            t,
            self.tc.t_ref(),
            self.mc.rtice_offset(),
            self.mc.inv_rtice_span(),
        )
    }
    #[inline(always)]
    fn foeeliq(self, t: f64) -> f64 {
        let ts = clamp_t_safe(t, self.mc);
        zew_from_alpha(ts, 1.0, self.tc, self.mc)
    }
    #[inline(always)]
    fn foeew_water_ice(self, t: f64) -> f64 {
        let ts = clamp_t_safe(t, self.mc);
        let alpha = if t >= self.tc.t_ref() { 1.0 } else { 0.0 };
        zew_from_alpha(ts, alpha, self.tc, self.mc)
    }
    #[inline(always)]
    fn foeewm(self, t: f64) -> f64 {
        let ts = clamp_t_safe(t, self.mc);
        zew_from_alpha(ts, self.foealfa(ts), self.tc, self.mc)
    }
    #[inline(always)]
    fn foedem(self, t: f64) -> f64 {
        let ts = clamp_t_safe(t, self.mc);
        foedem_from_alpha(ts, self.foealfa(ts), self.tc, self.mc)
    }
    #[inline(always)]
    fn foeldcpm(self, t: f64) -> f64 {
        foeldcpm_from_alpha(self.foealfa(t), self.tc)
    }
}

#[inline]
fn is_default_moist(mc: Option<&MoistThermoConstants>) -> bool {
    mc.is_none_or(MoistThermoConstants::is_default)
}

#[inline]
fn is_default_cloud_satadj(cs: Option<&CloudSatAdjConstants>) -> bool {
    cs.is_none_or(CloudSatAdjConstants::is_default)
}

#[inline]
fn resolve_custom_env(
    constants: Option<&ThermodynamicConstants>,
    moist_constants: Option<&MoistThermoConstants>,
    cloud_constants: Option<&CloudSatAdjConstants>,
) -> Result<CustomSupersatEnv> {
    let tc = resolve_custom_thermo(constants)?;
    let mc = resolve_moist_with_thermo(tc, moist_constants)?;
    let cs = cloud_constants.copied().unwrap_or_default();
    cs.validate()?;
    Ok(CustomSupersatEnv::new(tc, mc, cs))
}

macro_rules! dispatch_supersat_env {
    ($constants:expr, $moist:expr, $cloud:expr, |$env:ident| $body:expr) => {{
        if use_default_thermo($constants)
            && is_default_moist($moist)
            && is_default_cloud_satadj($cloud)
        {
            let $env = DefaultSupersatEnv;
            $body
        } else {
            let $env = resolve_custom_env($constants, $moist, $cloud)?;
            $body
        }
    }};
}

// ---------------------------------------------------------------------------
// Shared saturation & internal `QSATMIXADJ` / `QSATWATADJ` helpers
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy)]
struct KoopMixedSat {
    qsliqk: f64,
    foealfa: f64,
    qsmix: f64,
    corqsmix: f64,
}

#[inline(always)]
fn eval_koop_mixed_sat<E: SupersatEnv>(t: f64, inv_p: f64, env: E) -> KoopMixedSat {
    let retv = env.retv();
    let zqmax = env.zqmax();

    let zfoeeliq = (env.foeeliq(t) * inv_p).min(zqmax);
    let zfoeeice = (env.foeew_water_ice(t) * inv_p).min(zqmax);
    let zfokoop = (zfoeeice * (env.rkoop1() - env.rkoop2() * t)).min(zfoeeliq);
    let qsliqk_raw = zfokoop / (1.0 - retv * zfokoop);

    let foealfa = env.foealfa(t);
    let zfoeemix = (env.foeewm(t) * inv_p).min(zqmax);
    let zcor = 1.0 / (1.0 - retv * zfoeemix);
    let qsmix = zfoeemix * zcor;
    let corqsmix = 1.0 + qsmix * zcor * env.foedem(t);

    let w = env.koop_blend_weight();
    let qsliqk = w * qsliqk_raw + (1.0 - w) * qsmix;

    KoopMixedSat {
        qsliqk,
        foealfa,
        qsmix,
        corqsmix,
    }
}

#[inline(always)]
fn qsatmixadj_core<E: SupersatEnv>(pt: f64, pq: f64, pp: f64, env: E) -> f64 {
    let mut zt = pt;
    let mut zq = pq;
    let zp_r = 1.0 / pp;
    let retv = env.retv();
    let zqmax = env.zqmax();
    for _ in 0..2 {
        let zfoeet = (env.foeewm(zt) * zp_r).min(zqmax);
        let zcor = 1.0 / (1.0 - retv * zfoeet);
        let zqsat = zfoeet * zcor;
        let zcorqs = 1.0 + zqsat * zcor * env.foedem(zt);
        let zcond = (zq - zqsat) / zcorqs;
        zt += env.foeldcpm(zt) * zcond;
        zq -= zcond;
    }
    zq
}

#[inline(always)]
fn qsatwatadj_core<E: SupersatEnv>(pt: f64, pq: f64, pp: f64, env: E) -> f64 {
    let mut zt = pt;
    let mut zq = pq;
    let zp_r = 1.0 / pp;
    let retv = env.retv();
    let zqmax = env.zqmax();
    let ralvdcp = env.ralvdcp();
    let r4les = env.r4les();
    let r5les = env.r5les();
    for _ in 0..2 {
        let zfoeet = (env.foeeliq(zt) * zp_r).min(zqmax);
        let zcor = 1.0 / (1.0 - retv * zfoeet);
        let zqsat = zfoeet * zcor;
        let d = zt - r4les;
        let zfac = r5les / (d * d);
        let zdqsdt = zfac * zcor * zqsat;
        let zcorqs = 1.0 + ralvdcp * zdqsdt;
        let zcond = (zq - zqsat) / zcorqs;
        zt += ralvdcp * zcond;
        zq -= zcond;
    }
    zq
}

/// Perform 2-iteration mixed-phase saturation adjustment (`CLOUD_SATADJ::QSATMIXADJ`).
#[inline]
pub fn qsatmixadj_point(
    t: f64,
    q: f64,
    p: f64,
    constants: Option<&ThermodynamicConstants>,
    moist_constants: Option<&MoistThermoConstants>,
) -> Result<f64> {
    if !t.is_finite() || !q.is_finite() || !p.is_finite() || p <= 0.0 || t <= 0.0 {
        return Ok(f64::NAN);
    }
    dispatch_supersat_env!(constants, moist_constants, None, |env| {
        Ok(qsatmixadj_core(t, q, p, env))
    })
}

/// Perform 2-iteration liquid-water saturation adjustment (`CLOUD_SATADJ::QSATWATADJ`).
#[inline]
pub fn qsatwatadj_point(
    t: f64,
    q: f64,
    p: f64,
    constants: Option<&ThermodynamicConstants>,
    moist_constants: Option<&MoistThermoConstants>,
) -> Result<f64> {
    if !t.is_finite() || !q.is_finite() || !p.is_finite() || p <= 0.0 || t <= 0.0 {
        return Ok(f64::NAN);
    }
    dispatch_supersat_env!(constants, moist_constants, None, |env| {
        Ok(qsatwatadj_core(t, q, p, env))
    })
}

// ---------------------------------------------------------------------------
// 1. `CLOUD_SUPERSATCHECK`
// ---------------------------------------------------------------------------

/// Pointwise result of `CLOUD_SUPERSATCHECK` `(t_adj, q_adj, a_adj, ql_adj, qi_adj)`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SupersatCheckPoint {
    /// Temperature adjustment `PT_ADJ` \[K\].
    pub t_adj: f64,
    /// Specific humidity adjustment `PQ_ADJ` [kg kg-1].
    pub q_adj: f64,
    /// Cloud fraction adjustment `PA_ADJ` [0-1].
    pub a_adj: f64,
    /// Cloud liquid water adjustment `PL_ADJ` [kg kg-1].
    pub ql_adj: f64,
    /// Cloud ice adjustment `PI_ADJ` [kg kg-1].
    pub qi_adj: f64,
}

/// Batch result of `diagnose_cloud_supersatcheck_batch*` (`CLOUD_SUPERSATCHECK`).
#[derive(Debug, Clone, PartialEq)]
pub struct SupersatCheckBatch<T: FullposFloat> {
    /// Temperature adjustment `PT_ADJ` \[K\].
    pub t_adj: Vec<T>,
    /// Specific humidity adjustment `PQ_ADJ` [kg kg-1].
    pub q_adj: Vec<T>,
    /// Cloud fraction adjustment `PA_ADJ` [0-1].
    pub a_adj: Vec<T>,
    /// Cloud liquid water adjustment `PL_ADJ` [kg kg-1].
    pub ql_adj: Vec<T>,
    /// Cloud ice adjustment `PI_ADJ` [kg kg-1].
    pub qi_adj: Vec<T>,
}

#[inline(never)]
fn cloud_supersatcheck_core<E: SupersatEnv>(
    t: f64,
    q: f64,
    a: f64,
    p: f64,
    ps: f64,
    dt: f64,
    partition: SupersatPhasePartition,
    env: E,
) -> SupersatCheckPoint {
    if !t.is_finite()
        || !q.is_finite()
        || !a.is_finite()
        || !p.is_finite()
        || !ps.is_finite()
        || p <= 0.0
        || ps <= 0.0
    {
        return SupersatCheckPoint {
            t_adj: f64::NAN,
            q_adj: f64::NAN,
            a_adj: f64::NAN,
            ql_adj: f64::NAN,
            qi_adj: f64::NAN,
        };
    }

    let zt = t.max(env.min_t_k());
    let za = a.clamp(0.0, 1.0);
    let zp_r = 1.0 / p;
    let zssicefactor = (dt / env.rkooptau()).min(1.0);
    let sat = eval_koop_mixed_sat(zt, zp_r, env);

    let mut zqslim = za * sat.qsmix + (1.0 - za) * sat.qsliqk;
    let mut zcond = (q - zqslim).max(0.0);
    let mut zda = 0.0;

    if zcond > env.zepsec() {
        let zfaci = sat.foealfa + (1.0 - sat.foealfa) * zssicefactor;
        zda = (1.0 - za) * zfaci;
        let za_upd = za + zda;
        zqslim = za_upd * sat.qsmix + (1.0 - za_upd) * sat.qsliqk;
        zcond = (q - zqslim) / sat.corqsmix;
    }

    let q_adj = -zcond;
    let a_adj = zda;
    let (ql_adj, qi_adj, t_adj) = match partition {
        SupersatPhasePartition::MixedPhase => {
            let ql = zcond * sat.foealfa;
            let qi = zcond * (1.0 - sat.foealfa);
            let dt_adj = env.foeldcpm(zt) * zcond;
            (ql, qi, dt_adj)
        }
        SupersatPhasePartition::HomoFreeze => {
            if t >= env.rthomo() {
                (zcond, 0.0, env.ralvdcp() * zcond)
            } else {
                (0.0, zcond, env.ralsdcp() * zcond)
            }
        }
        SupersatPhasePartition::TanhMixedPhase => {
            if t >= env.rtt() {
                (zcond, 0.0, env.ralvdcp() * zcond)
            } else if t < env.rthomo() {
                (0.0, zcond, env.ralsdcp() * zcond)
            } else {
                let zfoetanh = 0.5
                    * (1.0 + (((t - env.rtt()) + env.tanh_offset_k()) / env.tanh_scale_k()).tanh());
                let ql = zcond * zfoetanh;
                let qi = zcond * (1.0 - zfoetanh);
                let dt_adj = env.ralvdcp() * ql + env.ralsdcp() * qi;
                (ql, qi, dt_adj)
            }
        }
    };

    SupersatCheckPoint {
        t_adj,
        q_adj,
        a_adj,
        ql_adj,
        qi_adj,
    }
}

#[inline]
fn validate_dt(dt: f64, op: &str) -> Result<()> {
    if !dt.is_finite() || dt <= 0.0 {
        return Err(FullposError::InvalidArgument(format!(
            "{op}: dt must be finite and positive, got {dt}"
        )));
    }
    Ok(())
}

/// Evaluate OpenIFS CY50R1 `CLOUD_SUPERSATCHECK` at a single gridpoint.
#[allow(clippy::too_many_arguments)]
pub fn diagnose_cloud_supersatcheck_point_with_constants(
    t: f64,
    q: f64,
    a: f64,
    p: f64,
    ps: f64,
    dt: f64,
    partition: SupersatPhasePartition,
    constants: Option<&ThermodynamicConstants>,
    moist_constants: Option<&MoistThermoConstants>,
    cloud_constants: Option<&CloudSatAdjConstants>,
) -> Result<SupersatCheckPoint> {
    validate_dt(dt, "diagnose_cloud_supersatcheck")?;
    dispatch_supersat_env!(constants, moist_constants, cloud_constants, |env| {
        Ok(cloud_supersatcheck_core(t, q, a, p, ps, dt, partition, env))
    })
}

/// Batch evaluate OpenIFS CY50R1 `CLOUD_SUPERSATCHECK` over aligned pointwise slices.
#[allow(clippy::too_many_arguments)]
pub fn diagnose_cloud_supersatcheck_batch<T: FullposFloat>(
    t: &[T],
    q: &[T],
    a: &[T],
    p: &[T],
    ps: &[T],
    dt: f64,
    partition: SupersatPhasePartition,
    constants: Option<&ThermodynamicConstants>,
) -> Result<SupersatCheckBatch<T>> {
    diagnose_cloud_supersatcheck_batch_with_constants(
        t, q, a, p, ps, dt, partition, constants, None, None,
    )
}

/// Batch evaluate OpenIFS CY50R1 `CLOUD_SUPERSATCHECK` with custom constants.
#[allow(clippy::too_many_arguments)]
pub fn diagnose_cloud_supersatcheck_batch_with_constants<T: FullposFloat>(
    t: &[T],
    q: &[T],
    a: &[T],
    p: &[T],
    ps: &[T],
    dt: f64,
    partition: SupersatPhasePartition,
    constants: Option<&ThermodynamicConstants>,
    moist_constants: Option<&MoistThermoConstants>,
    cloud_constants: Option<&CloudSatAdjConstants>,
) -> Result<SupersatCheckBatch<T>> {
    validate_dt(dt, "diagnose_cloud_supersatcheck")?;
    let n = t.len();
    verify_all_lens(&[("q", q), ("a", a), ("p", p), ("ps", ps)], n)?;
    let mut out = SupersatCheckBatch {
        t_adj: vec![T::ZERO; n],
        q_adj: vec![T::ZERO; n],
        a_adj: vec![T::ZERO; n],
        ql_adj: vec![T::ZERO; n],
        qi_adj: vec![T::ZERO; n],
    };
    if n == 0 {
        return Ok(out);
    }

    dispatch_supersat_env!(constants, moist_constants, cloud_constants, |env| {
        let eval_tile =
            |base: usize, ot: &mut [T], oq: &mut [T], oa: &mut [T], ol: &mut [T], oi: &mut [T]| {
                for idx in 0..ot.len() {
                    let i = base + idx;
                    let res = cloud_supersatcheck_core(
                        t[i].to_f64(),
                        q[i].to_f64(),
                        a[i].to_f64(),
                        p[i].to_f64(),
                        ps[i].to_f64(),
                        dt,
                        partition,
                        env,
                    );
                    ot[idx] = T::from_f64(res.t_adj);
                    oq[idx] = T::from_f64(res.q_adj);
                    oa[idx] = T::from_f64(res.a_adj);
                    ol[idx] = T::from_f64(res.ql_adj);
                    oi[idx] = T::from_f64(res.qi_adj);
                }
            };

        if should_parallelize(n) {
            out.t_adj
                .par_chunks_mut(STREAM_TILE_COLS)
                .zip(out.q_adj.par_chunks_mut(STREAM_TILE_COLS))
                .zip(out.a_adj.par_chunks_mut(STREAM_TILE_COLS))
                .zip(out.ql_adj.par_chunks_mut(STREAM_TILE_COLS))
                .zip(out.qi_adj.par_chunks_mut(STREAM_TILE_COLS))
                .enumerate()
                .for_each(|(ti, ((((ot, oq), oa), ol), oi))| {
                    eval_tile(ti * STREAM_TILE_COLS, ot, oq, oa, ol, oi);
                });
        } else {
            for (ti, ((((ot, oq), oa), ol), oi)) in out
                .t_adj
                .chunks_mut(STREAM_TILE_COLS)
                .zip(out.q_adj.chunks_mut(STREAM_TILE_COLS))
                .zip(out.a_adj.chunks_mut(STREAM_TILE_COLS))
                .zip(out.ql_adj.chunks_mut(STREAM_TILE_COLS))
                .zip(out.qi_adj.chunks_mut(STREAM_TILE_COLS))
                .enumerate()
            {
                eval_tile(ti * STREAM_TILE_COLS, ot, oq, oa, ol, oi);
            }
        }
        Ok(out)
    })
}

// ---------------------------------------------------------------------------
// 2. `SUPSAT`
// ---------------------------------------------------------------------------

/// Batch output of `diagnose_supsat_batch*` (`SUPSAT`) with shape `(nlev, ncol)`.
#[derive(Debug, Clone, PartialEq)]
pub struct SupsatTendencyBatch<T: FullposFloat> {
    /// Updated temperature tendency `PTENT` [K s-1].
    pub ptent: Vec<T>,
    /// Updated humidity tendency `PTENQ` [kg kg-1 s-1].
    pub ptenq: Vec<T>,
    /// Updated cloud fraction tendency `PTENA` [s-1].
    pub ptena: Vec<T>,
    /// Updated cloud liquid water tendency `PTENCLD(:,:,NCLDQL)` [kg kg-1 s-1].
    pub ptenql: Vec<T>,
    /// Updated cloud ice tendency `PTENCLD(:,:,NCLDQI)` [kg kg-1 s-1].
    pub ptenqi: Vec<T>,
}

#[inline]
fn opt_val<T: FullposFloat>(slice: Option<&[T]>, idx: usize) -> f64 {
    slice.map_or(0.0, |s| s[idx].to_f64())
}

#[inline]
fn validate_opt_slices<T: FullposFloat>(
    items: &[(&str, Option<&[T]>)],
    expected_len: usize,
) -> Result<()> {
    for &(name, opt) in items {
        if let Some(s) = opt {
            if s.len() != expected_len {
                return Err(FullposError::dim_mismatch(
                    format!("{name} length {expected_len}"),
                    format!("{name} length {}", s.len()),
                ));
            }
        }
    }
    Ok(())
}

#[inline]
fn validate_top_level(top_level: usize, nlev: usize, op: &str) -> Result<()> {
    if top_level > nlev {
        return Err(FullposError::InvalidArgument(format!(
            "{op}: top_level ({top_level}) must be <= nlev ({nlev})"
        )));
    }
    Ok(())
}

/// Multi-level column supersaturation removal (`SUPSAT`) over `(nlev, ncol)` arrays.
///
/// `top_level` is the 0-based top model level (`NCLDTOP - 1` in OpenIFS; levels `< top_level`
/// preserve their input `pten_*` values).
#[allow(clippy::too_many_arguments)]
pub fn diagnose_supsat_batch<T: FullposFloat>(
    t: &[T],
    q: &[T],
    a: &[T],
    p: &[T],
    p_h: &[T],
    pcen_t: Option<&[T]>,
    pcen_q: Option<&[T]>,
    pcen_a: Option<&[T]>,
    pten_t: Option<&[T]>,
    pten_q: Option<&[T]>,
    pten_a: Option<&[T]>,
    pten_ql: Option<&[T]>,
    pten_qi: Option<&[T]>,
    nlev: usize,
    ncol: usize,
    dt: f64,
    top_level: usize,
    partition: SupersatPhasePartition,
    constants: Option<&ThermodynamicConstants>,
) -> Result<SupsatTendencyBatch<T>> {
    diagnose_supsat_batch_with_constants(
        t, q, a, p, p_h, pcen_t, pcen_q, pcen_a, pten_t, pten_q, pten_a, pten_ql, pten_qi, nlev,
        ncol, dt, top_level, partition, constants, None, None,
    )
}

/// Multi-level column supersaturation removal (`SUPSAT`) with custom constants.
#[allow(clippy::too_many_arguments)]
pub fn diagnose_supsat_batch_with_constants<T: FullposFloat>(
    t: &[T],
    q: &[T],
    a: &[T],
    p: &[T],
    p_h: &[T],
    pcen_t: Option<&[T]>,
    pcen_q: Option<&[T]>,
    pcen_a: Option<&[T]>,
    pten_t: Option<&[T]>,
    pten_q: Option<&[T]>,
    pten_a: Option<&[T]>,
    pten_ql: Option<&[T]>,
    pten_qi: Option<&[T]>,
    nlev: usize,
    ncol: usize,
    dt: f64,
    top_level: usize,
    partition: SupersatPhasePartition,
    constants: Option<&ThermodynamicConstants>,
    moist_constants: Option<&MoistThermoConstants>,
    cloud_constants: Option<&CloudSatAdjConstants>,
) -> Result<SupsatTendencyBatch<T>> {
    verify_nlev_min("diagnose_supsat", nlev, 1)?;
    validate_dt(dt, "diagnose_supsat")?;
    validate_top_level(top_level, nlev, "diagnose_supsat")?;
    let n_full = nlev
        .checked_mul(ncol)
        .ok_or_else(|| FullposError::InvalidArgument("nlev * ncol overflows usize".into()))?;
    let n_half = (nlev + 1)
        .checked_mul(ncol)
        .ok_or_else(|| FullposError::InvalidArgument("(nlev + 1) * ncol overflows usize".into()))?;
    verify_all_lens(&[("t", t), ("q", q), ("a", a), ("p", p)], n_full)?;
    verify_all_lens(&[("p_h", p_h)], n_half)?;
    validate_top_down_fields(
        "diagnose_supsat",
        ncol,
        &[
            ("p", p, nlev, VerticalOrder::Pressure),
            ("p_h", p_h, nlev + 1, VerticalOrder::HalfLevelPressure),
        ],
    )?;
    validate_opt_slices(
        &[
            ("pcen_t", pcen_t),
            ("pcen_q", pcen_q),
            ("pcen_a", pcen_a),
            ("pten_t", pten_t),
            ("pten_q", pten_q),
            ("pten_a", pten_a),
            ("pten_ql", pten_ql),
            ("pten_qi", pten_qi),
        ],
        n_full,
    )?;

    let mut out = SupsatTendencyBatch {
        ptent: vec![T::ZERO; n_full],
        ptenq: vec![T::ZERO; n_full],
        ptena: vec![T::ZERO; n_full],
        ptenql: vec![T::ZERO; n_full],
        ptenqi: vec![T::ZERO; n_full],
    };
    if ncol == 0 {
        return Ok(out);
    }

    struct SupsatTile<'a, T> {
        ptent: ColTileMut<'a, T>,
        ptenq: ColTileMut<'a, T>,
        ptena: ColTileMut<'a, T>,
        ptenql: ColTileMut<'a, T>,
        ptenqi: ColTileMut<'a, T>,
    }

    let inv_dt = 1.0 / dt;
    let (par, tile_cols) = adaptive_tile_plan(ncol, ncol.saturating_mul(nlev));
    let mut it_ot = split_col_tiles(&mut out.ptent, nlev, ncol, tile_cols)?.into_iter();
    let mut it_oq = split_col_tiles(&mut out.ptenq, nlev, ncol, tile_cols)?.into_iter();
    let mut it_oa = split_col_tiles(&mut out.ptena, nlev, ncol, tile_cols)?.into_iter();
    let mut it_ol = split_col_tiles(&mut out.ptenql, nlev, ncol, tile_cols)?.into_iter();
    let mut it_oi = split_col_tiles(&mut out.ptenqi, nlev, ncol, tile_cols)?.into_iter();

    let mut tiles = Vec::with_capacity(ncol.div_ceil(tile_cols));
    while let (Some(ptent), Some(ptenq), Some(ptena), Some(ptenql), Some(ptenqi)) = (
        it_ot.next(),
        it_oq.next(),
        it_oa.next(),
        it_ol.next(),
        it_oi.next(),
    ) {
        tiles.push(SupsatTile {
            ptent,
            ptenq,
            ptena,
            ptenql,
            ptenqi,
        });
    }

    dispatch_supersat_env!(constants, moist_constants, cloud_constants, |env| {
        let run_tile = |mut tile: SupsatTile<'_, T>| {
            let j0 = tile.ptent.col_start();
            let width = tile.ptent.width();
            for lj in 0..width {
                let j = j0 + lj;
                let ps = p_h[nlev * ncol + j].to_f64();
                for k in 0..top_level {
                    let idx = k * ncol + j;
                    tile.ptent
                        .set_local(k, lj, T::from_f64(opt_val(pten_t, idx)));
                    tile.ptenq
                        .set_local(k, lj, T::from_f64(opt_val(pten_q, idx)));
                    tile.ptena
                        .set_local(k, lj, T::from_f64(opt_val(pten_a, idx)));
                    tile.ptenql
                        .set_local(k, lj, T::from_f64(opt_val(pten_ql, idx)));
                    tile.ptenqi
                        .set_local(k, lj, T::from_f64(opt_val(pten_qi, idx)));
                }
                for k in top_level..nlev {
                    let idx = k * ncol + j;
                    let ct = opt_val(pcen_t, idx);
                    let cq = opt_val(pcen_q, idx);
                    let ca = opt_val(pcen_a, idx);
                    let tt = opt_val(pten_t, idx);
                    let tq = opt_val(pten_q, idx);
                    let ta = opt_val(pten_a, idx);
                    let tl = opt_val(pten_ql, idx);
                    let ti = opt_val(pten_qi, idx);
                    let (ot, oq, oa, ol, oi) = if !ct.is_finite()
                        || !cq.is_finite()
                        || !ca.is_finite()
                        || !tt.is_finite()
                        || !tq.is_finite()
                        || !ta.is_finite()
                        || !tl.is_finite()
                        || !ti.is_finite()
                    {
                        (f64::NAN, f64::NAN, f64::NAN, f64::NAN, f64::NAN)
                    } else {
                        let zt_upd = t[idx].to_f64() + dt * (ct + tt);
                        let zq_upd = q[idx].to_f64() + dt * (cq + tq);
                        let za_upd = a[idx].to_f64() + dt * (ca + ta);
                        let adj = cloud_supersatcheck_core(
                            zt_upd,
                            zq_upd,
                            za_upd,
                            p[idx].to_f64(),
                            ps,
                            dt,
                            partition,
                            env,
                        );
                        (
                            tt + adj.t_adj * inv_dt,
                            tq + adj.q_adj * inv_dt,
                            ta + adj.a_adj * inv_dt,
                            tl + adj.ql_adj * inv_dt,
                            ti + adj.qi_adj * inv_dt,
                        )
                    };
                    tile.ptent.set_local(k, lj, T::from_f64(ot));
                    tile.ptenq.set_local(k, lj, T::from_f64(oq));
                    tile.ptena.set_local(k, lj, T::from_f64(oa));
                    tile.ptenql.set_local(k, lj, T::from_f64(ol));
                    tile.ptenqi.set_local(k, lj, T::from_f64(oi));
                }
            }
        };
        if par {
            tiles.into_par_iter().for_each(run_tile);
        } else {
            tiles.into_iter().for_each(run_tile);
        }
        Ok(out)
    })
}

// ---------------------------------------------------------------------------
// 3. `CLOUD_SATADJ`
// ---------------------------------------------------------------------------

/// Batch output of `diagnose_cloud_satadj_batch*` (`CLOUD_SATADJ`), shape `(nlev, ncol)`.
#[derive(Debug, Clone, PartialEq)]
pub struct CloudSatAdjBatch<T: FullposFloat> {
    /// Local temperature tendency `PTENDENCY_LOC_T` [K s-1].
    pub ptend_loc_t: Vec<T>,
    /// Local specific humidity tendency `PTENDENCY_LOC_Q` [kg kg-1 s-1].
    pub ptend_loc_q: Vec<T>,
    /// Local cloud fraction tendency `PTENDENCY_LOC_A` [s-1].
    pub ptend_loc_a: Vec<T>,
    /// Local cloud liquid water tendency `PTENDENCY_LOC_L` [kg kg-1 s-1].
    pub ptend_loc_l: Vec<T>,
    /// Local cloud ice water tendency `PTENDENCY_LOC_I` [kg kg-1 s-1].
    pub ptend_loc_i: Vec<T>,
}

#[allow(clippy::too_many_arguments)]
#[inline(never)]
fn cloud_satadj_level<E: SupersatEnv>(
    pap: f64,
    paph_top: f64,
    paph_bot: f64,
    ps: f64,
    pt: f64,
    pq: f64,
    pa: f64,
    pl: f64,
    pi: f64,
    cml_t: f64,
    cml_q: f64,
    cml_a: f64,
    cml_l: f64,
    cml_i: f64,
    hrsw: f64,
    hrlw: f64,
    vdf_t: f64,
    vdf_q: f64,
    ludeli_q: f64,
    ludeli_t: f64,
    vervel: f64,
    dt: f64,
    env: E,
) -> (f64, f64, f64, f64, f64) {
    let zdp = paph_bot - paph_top;
    if !pap.is_finite()
        || !paph_top.is_finite()
        || !paph_bot.is_finite()
        || !ps.is_finite()
        || !pt.is_finite()
        || !pq.is_finite()
        || !pa.is_finite()
        || !pl.is_finite()
        || !pi.is_finite()
        || !cml_t.is_finite()
        || !cml_q.is_finite()
        || !cml_a.is_finite()
        || !cml_l.is_finite()
        || !cml_i.is_finite()
        || !hrsw.is_finite()
        || !hrlw.is_finite()
        || !vdf_t.is_finite()
        || !vdf_q.is_finite()
        || !ludeli_q.is_finite()
        || !ludeli_t.is_finite()
        || !vervel.is_finite()
        || pap <= 0.0
        || ps <= 0.0
        || zdp <= 0.0
        || pt <= 0.0
    {
        return (f64::NAN, f64::NAN, f64::NAN, f64::NAN, f64::NAN);
    }

    let zqtmst = 1.0 / dt;
    let zrdcp = env.zrdcp();
    let zepsec = env.zepsec();
    let rlmin = env.rlmin();
    let ramin = env.ramin();
    let rthomo = env.rthomo();
    let ralvdcp = env.ralvdcp();
    let ralsdcp = env.ralsdcp();
    let zssicefactor = (dt / env.rkooptau()).min(1.0);

    // 1. Updated state
    let zt = pt + dt * cml_t;
    if !zt.is_finite() || zt <= 0.0 {
        return (f64::NAN, f64::NAN, f64::NAN, f64::NAN, f64::NAN);
    }
    let zq = pq + dt * cml_q;
    let za = (pa + dt * cml_a).clamp(0.0, 1.0);
    let zl = pl + dt * cml_l;
    let zi = pi + dt * cml_i;

    // Forcing terms for condensation / evaporation
    let zgdp = env.rg() / zdp;
    let zdtgdp = dt * zgdp;
    let zdtdp = zrdcp * pt / pap;
    let zdpmxdt = zdp * zqtmst;
    let zdiab_cap = zdpmxdt * zdtdp;
    // `0 * inf` bounds would make `f64::clamp` panic; surface them as NaN instead.
    if zdpmxdt.is_nan() || zdiab_cap.is_nan() {
        return (f64::NAN, f64::NAN, f64::NAN, f64::NAN, f64::NAN);
    }
    let zwtot = vervel.clamp(-zdpmxdt, zdpmxdt);
    let zzzdt = hrsw + hrlw;
    let zdtdiab = zzzdt.clamp(-zdiab_cap, zdiab_cap) * dt;
    let zdtforce = zdtdp * zwtot * dt + zdtdiab + ludeli_t * zdtgdp + vdf_t * dt;
    let zdqforce = ludeli_q * zdtgdp + vdf_q * dt;

    let zp_r = 1.0 / pap;
    let zli = zl + zi;
    let (zliqfrac, zicefrac) = if zli > rlmin {
        let lf = zl / zli;
        (lf, 1.0 - lf)
    } else {
        (0.0, 0.0)
    };

    let ramid = env.ramid();
    let mut zrhc = ramid;
    let zsigk = pap / ps;
    let sigma_thresh = env.sigma_rhc_thresh();
    if zsigk > sigma_thresh {
        let ratio = (zsigk - sigma_thresh) / (1.0 - sigma_thresh);
        zrhc = ramid + (1.0 - ramid) * ratio * ratio;
    }

    // Saturation functions at start-of-step (pt) and updated (zt) state
    let sat_start = eval_koop_mixed_sat(pt, zp_r, env);
    let sat_upd = eval_koop_mixed_sat(zt, zp_r, env);

    // 2. Condensation/evaporation due to dqs/dt
    let zttmp = (pt + zdtforce).max(env.min_t_k());
    let zqtmp = sat_start.qsmix + zdqforce;
    let zqsatnew = qsatmixadj_core(zttmp, zqtmp, pap, env);
    let zdqs = zqsatnew - zqtmp;

    // Clear-air condensation
    let mut zlcond_env_l = 0.0;
    let mut zlcond_env_i = 0.0;
    let mut zacond = 0.0;
    if zdqs <= -rlmin && pa < 1.0 - zepsec {
        let mut zqe = (pq - pa * sat_start.qsmix) / (1.0 - pa).max(zepsec);
        zqe = zqe.max(0.0);
        if zqe >= zrhc * sat_start.qsliqk && zqe < sat_start.qsliqk {
            let factor = env.env_cond_denom_factor();
            zacond = -(1.0 - pa) * zdqs / (factor * (sat_start.qsliqk - zqe)).max(zepsec);
            let zfaci = sat_upd.foealfa + (1.0 - sat_upd.foealfa) * zssicefactor;
            zacond = zacond.min((1.0 - pa) * zfaci).min(1.0 - pa);

            let mut zlcond_env = -zdqs * 0.5 * zacond;
            let zzdl = factor * (sat_start.qsliqk - zqe) / (1.0 - pa).max(zepsec);
            if zdqs < -zzdl {
                let zlcondlim = (pa - 1.0) * zdqs - sat_start.qsliqk + pq;
                zlcond_env = zlcond_env.min(zlcondlim);
            }
            zlcond_env = zlcond_env.max(0.0);
            if zlcond_env < rlmin || (1.0 - pa) < zepsec {
                zlcond_env = 0.0;
                zacond = 0.0;
            }
            if zlcond_env == 0.0 {
                zacond = 0.0;
            }
            if pt > rthomo {
                zlcond_env_l = zlcond_env;
            } else {
                zlcond_env_i = zlcond_env;
            }
        }
    }

    // Cloudy-part condensation
    let mut zlcond_cld_l = 0.0;
    let mut zlcond_cld_i = 0.0;
    if pa > zepsec && zdqs <= -rlmin {
        let mut zlcond_cld = (-zdqs).max(0.0);
        let zcdmax = ((zq - sat_upd.qsmix) / sat_upd.corqsmix).max(0.0);
        zlcond_cld = pa * zlcond_cld.min(zcdmax);
        if zlcond_cld < rlmin {
            zlcond_cld = 0.0;
        }
        if pt > rthomo {
            zlcond_cld_l = zlcond_cld;
        } else {
            zlcond_cld_i = zlcond_cld;
        }
    }

    // Cloudy-part evaporation
    let (zlevap_cld_l, zlevap_cld_i, zaevap) = if zdqs > 0.0 && zli > 0.0 {
        let zlevap_cld = (pa * zdqs).min(zli);
        (
            zliqfrac * zlevap_cld,
            zicefrac * zlevap_cld,
            pa * zlevap_cld / zli,
        )
    } else {
        (0.0, 0.0, 0.0)
    };

    // 3. Update variables for supersaturation check
    let zt_upd = zt
        + ralvdcp * (zlcond_cld_l + zlcond_env_l - zlevap_cld_l)
        + ralsdcp * (zlcond_cld_i + zlcond_env_i - zlevap_cld_i);
    let zq_upd = zq
        + (zlevap_cld_l - zlcond_cld_l - zlcond_env_l)
        + (zlevap_cld_i - zlcond_cld_i - zlcond_env_i);
    let mut zanew_pre = (za + zacond - zaevap).min(1.0);
    if zanew_pre < ramin {
        zanew_pre = 0.0;
    }
    let za_upd = zanew_pre;

    // 4. Supersaturation check (IFTLIQICE = 2)
    let adj = cloud_supersatcheck_core(
        zt_upd,
        zq_upd,
        za_upd,
        pap,
        ps,
        dt,
        SupersatPhasePartition::HomoFreeze,
        env,
    );
    let (zsupsatl, zsupsati) = if zt_upd > rthomo {
        (adj.ql_adj + adj.qi_adj, 0.0)
    } else {
        (0.0, adj.ql_adj + adj.qi_adj)
    };
    let zsupsata = adj.a_adj;

    // Total tendencies
    let mut ptend_t = ralvdcp * (zlcond_cld_l + zlcond_env_l + zsupsatl - zlevap_cld_l) * zqtmst
        + ralsdcp * (zlcond_cld_i + zlcond_env_i + zsupsati - zlevap_cld_i) * zqtmst;
    let mut ptend_q = ((zlevap_cld_l - zlcond_cld_l - zlcond_env_l - zsupsatl)
        + (zlevap_cld_i - zlcond_cld_i - zlcond_env_i - zsupsati))
        * zqtmst;

    let mut zanew = (za + zacond - zaevap + zsupsata).min(1.0);
    if zanew < ramin {
        zanew = 0.0;
    }
    let ptend_a = (zanew - za) * zqtmst;

    let mut ptend_l = (zlcond_cld_l + zlcond_env_l + zsupsatl - zlevap_cld_l) * zqtmst;
    let mut ptend_i = (zlcond_cld_i + zlcond_env_i + zsupsati - zlevap_cld_i) * zqtmst;

    // Tidy up small negative values matching cloud_satadj.F90 lines 832-847
    let zl_adj = zl + ptend_l * dt;
    if zl_adj < 0.0 {
        let dzl = zl_adj * zqtmst;
        ptend_l -= dzl;
        ptend_q += dzl;
        ptend_t -= ralvdcp * dzl;
    }
    let zi_adj = zi + ptend_i * dt;
    if zi_adj < 0.0 {
        let dzi = zi_adj * zqtmst;
        ptend_i -= dzi;
        ptend_q += dzi;
        ptend_t -= ralsdcp * dzi;
    }

    (ptend_t, ptend_q, ptend_a, ptend_l, ptend_i)
}

/// Prognostic cloud saturation adjustment (`CLOUD_SATADJ`) over `(nlev, ncol)` columns.
///
/// Optional tendencies/forcings (`cml_*`, `hrsw`, `hrlw`, `vdf_*`, `ludeli_*`, `vervel`)
/// default to `0.0` when `None`. Levels `< top_level` (`NCLDTOP - 1`) output `0.0`.
#[allow(clippy::too_many_arguments)]
pub fn diagnose_cloud_satadj_batch<T: FullposFloat>(
    p: &[T],
    p_h: &[T],
    t: &[T],
    q: &[T],
    a: &[T],
    ql: &[T],
    qi: &[T],
    cml_t: Option<&[T]>,
    cml_q: Option<&[T]>,
    cml_a: Option<&[T]>,
    cml_l: Option<&[T]>,
    cml_i: Option<&[T]>,
    hrsw: Option<&[T]>,
    hrlw: Option<&[T]>,
    vdf_t: Option<&[T]>,
    vdf_q: Option<&[T]>,
    ludeli_q: Option<&[T]>,
    ludeli_t: Option<&[T]>,
    vervel: Option<&[T]>,
    nlev: usize,
    ncol: usize,
    dt: f64,
    top_level: usize,
    constants: Option<&ThermodynamicConstants>,
) -> Result<CloudSatAdjBatch<T>> {
    diagnose_cloud_satadj_batch_with_constants(
        p, p_h, t, q, a, ql, qi, cml_t, cml_q, cml_a, cml_l, cml_i, hrsw, hrlw, vdf_t, vdf_q,
        ludeli_q, ludeli_t, vervel, nlev, ncol, dt, top_level, constants, None, None,
    )
}

/// Prognostic cloud saturation adjustment (`CLOUD_SATADJ`) with custom constants.
#[allow(clippy::too_many_arguments)]
pub fn diagnose_cloud_satadj_batch_with_constants<T: FullposFloat>(
    p: &[T],
    p_h: &[T],
    t: &[T],
    q: &[T],
    a: &[T],
    ql: &[T],
    qi: &[T],
    cml_t: Option<&[T]>,
    cml_q: Option<&[T]>,
    cml_a: Option<&[T]>,
    cml_l: Option<&[T]>,
    cml_i: Option<&[T]>,
    hrsw: Option<&[T]>,
    hrlw: Option<&[T]>,
    vdf_t: Option<&[T]>,
    vdf_q: Option<&[T]>,
    ludeli_q: Option<&[T]>,
    ludeli_t: Option<&[T]>,
    vervel: Option<&[T]>,
    nlev: usize,
    ncol: usize,
    dt: f64,
    top_level: usize,
    constants: Option<&ThermodynamicConstants>,
    moist_constants: Option<&MoistThermoConstants>,
    cloud_constants: Option<&CloudSatAdjConstants>,
) -> Result<CloudSatAdjBatch<T>> {
    verify_nlev_min("diagnose_cloud_satadj", nlev, 1)?;
    validate_dt(dt, "diagnose_cloud_satadj")?;
    validate_top_level(top_level, nlev, "diagnose_cloud_satadj")?;
    let n_full = nlev
        .checked_mul(ncol)
        .ok_or_else(|| FullposError::InvalidArgument("nlev * ncol overflows usize".into()))?;
    let n_half = (nlev + 1)
        .checked_mul(ncol)
        .ok_or_else(|| FullposError::InvalidArgument("(nlev + 1) * ncol overflows usize".into()))?;
    verify_all_lens(
        &[
            ("p", p),
            ("t", t),
            ("q", q),
            ("a", a),
            ("ql", ql),
            ("qi", qi),
        ],
        n_full,
    )?;
    verify_all_lens(&[("p_h", p_h)], n_half)?;
    validate_top_down_fields(
        "diagnose_cloud_satadj",
        ncol,
        &[
            ("p", p, nlev, VerticalOrder::Pressure),
            ("p_h", p_h, nlev + 1, VerticalOrder::HalfLevelPressure),
        ],
    )?;
    validate_opt_slices(
        &[
            ("cml_t", cml_t),
            ("cml_q", cml_q),
            ("cml_a", cml_a),
            ("cml_l", cml_l),
            ("cml_i", cml_i),
            ("hrsw", hrsw),
            ("hrlw", hrlw),
            ("vdf_t", vdf_t),
            ("vdf_q", vdf_q),
            ("ludeli_q", ludeli_q),
            ("ludeli_t", ludeli_t),
            ("vervel", vervel),
        ],
        n_full,
    )?;

    let mut out = CloudSatAdjBatch {
        ptend_loc_t: vec![T::ZERO; n_full],
        ptend_loc_q: vec![T::ZERO; n_full],
        ptend_loc_a: vec![T::ZERO; n_full],
        ptend_loc_l: vec![T::ZERO; n_full],
        ptend_loc_i: vec![T::ZERO; n_full],
    };
    if ncol == 0 {
        return Ok(out);
    }

    struct SatAdjTile<'a, T> {
        ptend_loc_t: ColTileMut<'a, T>,
        ptend_loc_q: ColTileMut<'a, T>,
        ptend_loc_a: ColTileMut<'a, T>,
        ptend_loc_l: ColTileMut<'a, T>,
        ptend_loc_i: ColTileMut<'a, T>,
    }

    let (par, tile_cols) = adaptive_tile_plan(ncol, ncol.saturating_mul(nlev));
    let mut it_ot = split_col_tiles(&mut out.ptend_loc_t, nlev, ncol, tile_cols)?.into_iter();
    let mut it_oq = split_col_tiles(&mut out.ptend_loc_q, nlev, ncol, tile_cols)?.into_iter();
    let mut it_oa = split_col_tiles(&mut out.ptend_loc_a, nlev, ncol, tile_cols)?.into_iter();
    let mut it_ol = split_col_tiles(&mut out.ptend_loc_l, nlev, ncol, tile_cols)?.into_iter();
    let mut it_oi = split_col_tiles(&mut out.ptend_loc_i, nlev, ncol, tile_cols)?.into_iter();

    let mut tiles = Vec::with_capacity(ncol.div_ceil(tile_cols));
    while let (
        Some(ptend_loc_t),
        Some(ptend_loc_q),
        Some(ptend_loc_a),
        Some(ptend_loc_l),
        Some(ptend_loc_i),
    ) = (
        it_ot.next(),
        it_oq.next(),
        it_oa.next(),
        it_ol.next(),
        it_oi.next(),
    ) {
        tiles.push(SatAdjTile {
            ptend_loc_t,
            ptend_loc_q,
            ptend_loc_a,
            ptend_loc_l,
            ptend_loc_i,
        });
    }

    dispatch_supersat_env!(constants, moist_constants, cloud_constants, |env| {
        let run_tile = |mut tile: SatAdjTile<'_, T>| {
            let j0 = tile.ptend_loc_t.col_start();
            let width = tile.ptend_loc_t.width();
            for lj in 0..width {
                let j = j0 + lj;
                let ps = p_h[nlev * ncol + j].to_f64();
                for k in top_level..nlev {
                    let idx = k * ncol + j;
                    let idx_h_top = k * ncol + j;
                    let idx_h_bot = (k + 1) * ncol + j;
                    let (ot, oq, oa, ol, oi) = cloud_satadj_level(
                        p[idx].to_f64(),
                        p_h[idx_h_top].to_f64(),
                        p_h[idx_h_bot].to_f64(),
                        ps,
                        t[idx].to_f64(),
                        q[idx].to_f64(),
                        a[idx].to_f64(),
                        ql[idx].to_f64(),
                        qi[idx].to_f64(),
                        opt_val(cml_t, idx),
                        opt_val(cml_q, idx),
                        opt_val(cml_a, idx),
                        opt_val(cml_l, idx),
                        opt_val(cml_i, idx),
                        opt_val(hrsw, idx),
                        opt_val(hrlw, idx),
                        opt_val(vdf_t, idx),
                        opt_val(vdf_q, idx),
                        opt_val(ludeli_q, idx),
                        opt_val(ludeli_t, idx),
                        opt_val(vervel, idx),
                        dt,
                        env,
                    );
                    tile.ptend_loc_t.set_local(k, lj, T::from_f64(ot));
                    tile.ptend_loc_q.set_local(k, lj, T::from_f64(oq));
                    tile.ptend_loc_a.set_local(k, lj, T::from_f64(oa));
                    tile.ptend_loc_l.set_local(k, lj, T::from_f64(ol));
                    tile.ptend_loc_i.set_local(k, lj, T::from_f64(oi));
                }
            }
        };
        if par {
            tiles.into_par_iter().for_each(run_tile);
        } else {
            tiles.into_iter().for_each(run_tile);
        }
        Ok(out)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cloud_satadj_constants_validation_and_defaults() {
        let def = CloudSatAdjConstants::default();
        assert!(def.is_default());
        assert!(def.validate().is_ok());
        assert_eq!(def.ramid, 0.8);
        assert_eq!(def.rthomo, RTT - 38.0);
        assert_eq!(def.rkooptau, 7200.0);

        for bad in [
            CloudSatAdjConstants { ramid: 0.0, ..def },
            CloudSatAdjConstants { ramid: 1.5, ..def },
            CloudSatAdjConstants { ramin: -1.0, ..def },
            CloudSatAdjConstants {
                rkooptau: 0.0,
                ..def
            },
            CloudSatAdjConstants {
                rkoop2: -0.1,
                ..def
            },
            CloudSatAdjConstants {
                koop_blend_weight: 1.2,
                ..def
            },
            CloudSatAdjConstants {
                tanh_offset_k: f64::NAN,
                ..def
            },
            CloudSatAdjConstants {
                tanh_scale_k: 0.0,
                ..def
            },
        ] {
            assert!(bad.validate().is_err());
        }
    }

    #[test]
    fn supersatcheck_subsaturated_returns_zero_and_supersaturated_conserves_moist_static() {
        // Subsaturated state -> zero adjustment
        let sub = diagnose_cloud_supersatcheck_point_with_constants(
            280.0,
            0.001,
            0.0,
            85_000.0,
            101_325.0,
            900.0,
            SupersatPhasePartition::TanhMixedPhase,
            None,
            None,
            None,
        )
        .unwrap();
        assert_eq!(sub.t_adj, 0.0);
        assert_eq!(sub.q_adj, 0.0);
        assert_eq!(sub.a_adj, 0.0);
        assert_eq!(sub.ql_adj, 0.0);
        assert_eq!(sub.qi_adj, 0.0);

        // Supersaturated cold mixed-phase state across all 3 kftliqice modes
        for part in [
            SupersatPhasePartition::MixedPhase,
            SupersatPhasePartition::HomoFreeze,
            SupersatPhasePartition::TanhMixedPhase,
        ] {
            let res = diagnose_cloud_supersatcheck_point_with_constants(
                260.0, 0.004, 0.2, 60_000.0, 101_325.0, 900.0, part, None, None, None,
            )
            .unwrap();
            assert!(res.q_adj < 0.0);
            assert!(res.a_adj > 0.0);
            assert!((res.ql_adj + res.qi_adj + res.q_adj).abs() < 1e-15);
            assert!(res.t_adj > 0.0);
        }

        // Non-finite input propagates to NaN
        let nan_res = diagnose_cloud_supersatcheck_point_with_constants(
            f64::NAN,
            0.004,
            0.2,
            60_000.0,
            101_325.0,
            900.0,
            SupersatPhasePartition::TanhMixedPhase,
            None,
            None,
            None,
        )
        .unwrap();
        assert!(nan_res.t_adj.is_nan() && nan_res.q_adj.is_nan());
    }

    #[test]
    fn supsat_and_cloud_satadj_top_level_and_qsat_helpers() {
        let qm = qsatmixadj_point(265.0, 0.005, 70_000.0, None, None).unwrap();
        let qw = qsatwatadj_point(285.0, 0.015, 90_000.0, None, None).unwrap();
        assert!(qm > 0.0 && qm < 0.005);
        assert!(qw > 0.0 && qw < 0.015);

        let nlev = 3;
        let ncol = 1;
        let t = [220.0_f64, 260.0, 285.0];
        let q = [0.001_f64, 0.004, 0.012];
        let a = [0.1_f64, 0.3, 0.5];
        let ql = [0.0_f64, 1e-4, 2e-4];
        let qi = [1e-4_f64, 1e-4, 0.0];
        let p = [20_000.0_f64, 60_000.0, 95_000.0];
        let p_h = [10_000.0_f64, 40_000.0, 80_000.0, 101_325.0];
        let vervel = [-0.2_f64, -0.5, -0.1];

        let sup = diagnose_supsat_batch(
            &t,
            &q,
            &a,
            &p,
            &p_h,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            nlev,
            ncol,
            900.0,
            1,
            SupersatPhasePartition::TanhMixedPhase,
            None,
        )
        .unwrap();
        assert_eq!(sup.ptent[0], 0.0);
        assert!(sup.ptenq[1] < 0.0);

        let sat = diagnose_cloud_satadj_batch(
            &p,
            &p_h,
            &t,
            &q,
            &a,
            &ql,
            &qi,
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
            Some(&vervel),
            nlev,
            ncol,
            900.0,
            1,
            None,
        )
        .unwrap();
        assert_eq!(sat.ptend_loc_t[0], 0.0);
        assert!(sat.ptend_loc_q[1].is_finite());
        assert!(sat.ptend_loc_t[2].is_finite());

        // Negative condensate tidy-up with dt != 1.0 must scale by 1/dt (zqtmst)
        for &dt_test in &[900.0_f64, 300.0_f64] {
            let neg = diagnose_cloud_satadj_batch(
                &[90_000.0_f64],
                &[85_000.0_f64, 95_000.0_f64],
                &[285.0_f64],
                &[1.0e-4_f64],
                &[0.0_f64],
                &[0.0_f64],
                &[0.0_f64],
                None,
                None,
                None,
                Some(&[-1.0e-6_f64]),
                Some(&[-2.0e-7_f64]),
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                1,
                1,
                dt_test,
                0,
                None,
            )
            .unwrap();
            let ql_upd = dt_test * (-1.0e-6 + neg.ptend_loc_l[0]);
            let qi_upd = dt_test * (-2.0e-7 + neg.ptend_loc_i[0]);
            assert!(ql_upd.abs() < 1.0e-18, "ql_upd={ql_upd} at dt={dt_test}");
            assert!(qi_upd.abs() < 1.0e-18, "qi_upd={qi_upd} at dt={dt_test}");
            let total_q_tend = neg.ptend_loc_q[0] + neg.ptend_loc_l[0] + neg.ptend_loc_i[0];
            assert!(
                total_q_tend.abs() < 1.0e-18,
                "water non-conservation: {total_q_tend}"
            );
            let env = DefaultThermo;
            let mse_tend = neg.ptend_loc_t[0]
                - env.ralvdcp() * neg.ptend_loc_l[0]
                - env.ralsdcp() * neg.ptend_loc_i[0];
            assert!(
                mse_tend.abs() < 1.0e-14,
                "moist static energy non-conservation: {mse_tend}"
            );
        }

        // Bottom-up pressure rejected cleanly in both SUPSAT and CLOUD_SATADJ
        let p_inv = [95_000.0_f64, 60_000.0, 20_000.0];
        let ph_inv = [101_325.0_f64, 80_000.0, 40_000.0, 10_000.0];
        assert!(matches!(
            diagnose_supsat_batch(
                &t,
                &q,
                &a,
                &p_inv,
                &ph_inv,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                nlev,
                ncol,
                900.0,
                0,
                SupersatPhasePartition::TanhMixedPhase,
                None,
            ),
            Err(FullposError::InvalidArgument(_))
        ));
        assert!(matches!(
            diagnose_cloud_satadj_batch(
                &p_inv, &ph_inv, &t, &q, &a, &ql, &qi, None, None, None, None, None, None, None,
                None, None, None, None, None, nlev, ncol, 900.0, 0, None,
            ),
            Err(FullposError::InvalidArgument(_))
        ));
    }
}
