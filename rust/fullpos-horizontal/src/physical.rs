//! OpenIFS CY49R1 physical orography-difference corrections, physical bounds clipping,
//! and standalone screen-level 2 m / 10 m Monin–Obukhov surface diagnostics.
//!
//! Reference upstream routines (CY49R1 synced):
//! - `extern/fullpos/upstream/arpifs/fullpos/fpcorphy.F90`
//! - `extern/fullpos/upstream/arpifs/fullpos/fpcliphy.F90`
//! - `extern/fullpos/upstream/arpifs/fullpos/fpcordyn.F90`
//! - `extern/fullpos/upstream/arpifs/fullpos/fphor12.F90`
//! - `extern/fullpos/upstream/arpifs/fullpos/fpps.F90`
//! - `extern/fullpos/upstream/arpifs/fullpos/fpsaturcap.F90`
//! - `extern/fullpos/upstream/arpifs/fullpos/fpachmt.F90`
//! - `extern/fullpos/upstream/arpifs/fullpos/fpmodprec.F90`
//! - `extern/fullpos/upstream/arpifs/pp_obs/pppmer.F90`

use fullpos_core::constants::{RCPD, RD, RDTDZ1, RETV, RG, RTSUR, RTT};
use fullpos_core::{FullposError, FullposFloat, Result};
use rayon::prelude::*;

use crate::plan::should_parallelize;
use crate::suhow::SourceRowGrid;

/// Authentic ECMWF OpenIFS CY49R1 `YOETHF` saturation-vapor-pressure constants (`suethf.F90`).
const ES_TRIPLE_POINT: f64 = 611.21;
const R3LES: f64 = 17.502;
const R4LES: f64 = 32.19;
const R3IES: f64 = 22.587;
const R4IES: f64 = -0.7;
const RTWAT: f64 = RTT;
const RTICE: f64 = RTT - 23.0;
const RTWAT_RTICE_R: f64 = 1.0 / (RTWAT - RTICE);

/// Default ECMWF land-sea mask threshold (`YOMCLI::SMASK = 0.5`).
pub const DEFAULT_SMASK: f64 = 0.5;
/// Von Kármán constant used in ECMWF/Météo-France `ACHMT` surface-layer similarity.
const VKARMN: f64 = 0.4;
/// Louis (1979) / Geleyn (1988) `ACHMT` stability constants (`EDB`, `EDC`, `EDD`).
const LOUIS_B: f64 = 5.0;
const LOUIS_C: f64 = 5.0;
const LOUIS_D: f64 = 5.0;

/// ECMWF liquid-phase fraction `FOEALFA(T)` (`fcttre.func.h`).
#[inline]
pub fn foealfa(temperature: f64) -> f64 {
    let x = (temperature.clamp(RTICE, RTWAT) - RTICE) * RTWAT_RTICE_R;
    (x * x).min(1.0)
}

/// ECMWF saturation vapor pressure `e_s(T)` [Pa] (`(RETV + 1) * FOEEWM(T)` / `FOEEWMO(T)`).
#[inline]
pub fn saturation_vapor_pressure(temperature: f64, water_only: bool) -> f64 {
    let t = temperature.max(R4LES + 1.0);
    let ew = ES_TRIPLE_POINT * (R3LES * (t - RTT) / (t - R4LES)).exp();
    if water_only {
        return ew;
    }
    let ei = ES_TRIPLE_POINT * (R3IES * (t - RTT) / (t - R4IES)).exp();
    let alpha = foealfa(t);
    alpha * ew + (1.0 - alpha) * ei
}

/// ECMWF `FPSATURCAP` saturation specific humidity `q_sat(T, P)` [kg kg-1] (`fpsaturcap.F90:95-97`).
#[inline]
pub fn saturation_specific_humidity(temperature: f64, pressure: f64, water_only: bool) -> f64 {
    if pressure <= 0.0 || !pressure.is_finite() || !temperature.is_finite() {
        return 0.0;
    }
    let es = saturation_vapor_pressure(temperature, water_only);
    let zqs = (es / ((RETV + 1.0) * pressure)).min(0.5);
    zqs / (1.0 - RETV * zqs)
}

/// Exact OpenIFS CY49R1 `GPRH` fractional relative humidity from `(T, q, P)`.
#[inline]
pub fn relative_humidity_from_q(
    temperature: f64,
    specific_humidity: f64,
    pressure: f64,
    water_only: bool,
) -> f64 {
    let es = saturation_vapor_pressure(temperature, water_only);
    if es <= 0.0 {
        return 0.0;
    }
    (pressure * specific_humidity * (RETV + 1.0)) / ((1.0 + RETV * specific_humidity) * es)
}

/// Exact inverse of `GPRH`: specific humidity `q` [kg kg-1] from fractional `rh`, `(T, P)`.
#[inline]
pub fn specific_humidity_from_rh(
    temperature: f64,
    relative_humidity: f64,
    pressure: f64,
    water_only: bool,
) -> f64 {
    if pressure <= 0.0 || relative_humidity <= 0.0 {
        return 0.0;
    }
    let es = saturation_vapor_pressure(temperature, water_only);
    let ratio = ((relative_humidity * es) / ((RETV + 1.0) * pressure)).min(0.5);
    (ratio / (1.0 - RETV * ratio)).max(0.0)
}

// ---------------------------------------------------------------------------
// 1. Physical Orography-Difference Corrections (FPCORPHY / FPPS / FPSATURCAP)
// ---------------------------------------------------------------------------

/// Configuration for [`correct_surface_orography`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OrographyCorrectionOptions {
    /// Tropospheric temperature lapse rate `dT/dz` [K m-1] (default: `YOMSTA::RDTDZ1 = -0.0065`).
    pub lapse_rate: f64,
    /// When `true` (default, matching OpenIFS `SFIS`/`GFIS`), `source_orography` and
    /// `target_orography` are surface geopotentials [m2 s-2] (`delta_z = delta_phi / RG`).
    /// When `false`, they are geometric elevations [m].
    pub orography_is_geopotential: bool,
    /// Use WMO liquid-water-only saturation curve (`FOEEWMO`) instead of mixed water/ice (`FOEEWM`).
    pub water_only: bool,
    /// Clamp adjusted `rh2m` to `[0, 1]` (or `[0, 100]` if `rh_percent`) and cap `q2m` at `q_sat`.
    pub clip_humidity: bool,
    /// When `true`, `rh2m` is expressed in percent `[0, 100]` rather than fraction `[0, 1]`.
    pub rh_percent: bool,
}

impl Default for OrographyCorrectionOptions {
    fn default() -> Self {
        Self {
            lapse_rate: RDTDZ1,
            orography_is_geopotential: true,
            water_only: false,
            clip_humidity: true,
            rh_percent: false,
        }
    }
}

/// Output buffers produced by [`correct_surface_orography`].
#[derive(Debug, Clone)]
pub struct OrographyCorrectionOutput<T: FullposFloat> {
    /// Hydrostatically adjusted surface pressure [Pa], present if `sp` was supplied.
    pub sp: Option<Vec<T>>,
    /// Lapse-rate adjusted 2 m temperature [K], present if `t2m` was supplied.
    pub t2m: Option<Vec<T>>,
    /// Lapse-rate adjusted skin/surface temperature [K], present if `ts` was supplied.
    pub ts: Option<Vec<T>>,
    /// RH-preserving, saturation-capped 2 m specific humidity [kg kg-1], present if `q2m` was supplied.
    pub q2m: Option<Vec<T>>,
    /// Preserved/clipped 2 m relative humidity, present if `rh2m` was supplied.
    pub rh2m: Option<Vec<T>>,
}

/// Compute single-point hydrostatic pressure adjustment from `z_src` to `z_tgt` (`delta_z = z_tgt - z_src`)
/// under constant tropospheric lapse rate `gamma = dT/dz` (`RDTDZ1 = -0.0065 K/m`).
///
/// Exact polytropic integral of `dp/p = -g / (Rd * (T_ref + gamma * zeta)) d(zeta)`:
/// - Returns exact `sp` bit-for-bit when `delta_z == 0.0`.
/// - Satisfies exact composition (`dz1 + dz2`) and exact invertibility (`+dz` then `-dz`).
/// - Matches OpenIFS `PPPMER`/`FPPS` Taylor series through `O((gamma * dz / T_ref)^3)`.
#[inline]
fn adjust_pressure_hydrostatic(sp: f64, t_ref: f64, delta_z: f64, lapse_rate: f64) -> f64 {
    if delta_z == 0.0 || !sp.is_finite() || sp <= 0.0 {
        return sp;
    }
    let t0 = t_ref.max(100.0);
    let t_new = (t0 + lapse_rate * delta_z).max(1.0);
    if lapse_rate.abs() > 1.0e-12 {
        let ratio_m1 = (t_new - t0) / t0;
        let exponent = -RG / (RD * lapse_rate);
        sp * (exponent * ratio_m1.ln_1p()).exp()
    } else {
        sp * (-RG * delta_z / (RD * t0)).exp()
    }
}

/// Apply OpenIFS CY49R1 surface/screen-level orography-difference corrections (`fpcorphy` +
/// `fpps`/`pppmer` + `fpsaturcap`) to any combination of `(sp, t2m, ts, q2m, rh2m)`.
///
/// Guarantees:
/// - Exact bit-for-bit identity at every point where `target_orography == source_orography`.
/// - Exact `t2m_adj = t2m + lapse_rate * delta_z` and `ts_adj = ts + lapse_rate * delta_z`
///   (`fpcorphy.F90:764-880, 1069`), clamped `>= 0 K`.
/// - Exact hydrostatic `sp` adjustment under constant lapse rate `lapse_rate`.
/// - `q2m` adjustment preserving relative humidity at `(t2m_adj, sp_adj)` under `FOEEWM`
///   saturation cap (`fpsaturcap.F90:95-99`).
#[allow(clippy::too_many_arguments)]
pub fn correct_surface_orography<T: FullposFloat>(
    source_orography: &[T],
    target_orography: &[T],
    sp: Option<&[T]>,
    t2m: Option<&[T]>,
    ts: Option<&[T]>,
    q2m: Option<&[T]>,
    rh2m: Option<&[T]>,
    options: OrographyCorrectionOptions,
) -> Result<OrographyCorrectionOutput<T>> {
    let n = source_orography.len();
    if target_orography.len() != n {
        return Err(FullposError::dim_mismatch(
            format!("target_orography length {n}"),
            format!("{}", target_orography.len()),
        ));
    }
    for (name, slice) in [
        ("sp", sp),
        ("t2m", t2m),
        ("ts", ts),
        ("q2m", q2m),
        ("rh2m", rh2m),
    ] {
        if let Some(s) = slice {
            if s.len() != n {
                return Err(FullposError::dim_mismatch(
                    format!("{name} length {n}"),
                    format!("{}", s.len()),
                ));
            }
        }
    }
    if !options.lapse_rate.is_finite() {
        return Err(FullposError::InvalidArgument(format!(
            "lapse_rate must be finite, got {}",
            options.lapse_rate
        )));
    }

    let inv_scale = if options.orography_is_geopotential {
        1.0 / RG
    } else {
        1.0
    };
    let gamma = options.lapse_rate;
    let rh_scale = if options.rh_percent { 100.0 } else { 1.0 };

    let mut sp_out = sp.map(|_| vec![T::ZERO; n]);
    let mut t2m_out = t2m.map(|_| vec![T::ZERO; n]);
    let mut ts_out = ts.map(|_| vec![T::ZERO; n]);
    let mut q2m_out = q2m.map(|_| vec![T::ZERO; n]);
    let mut rh2m_out = rh2m.map(|_| vec![T::ZERO; n]);

    let compute_point = |i: usize| -> (f64, f64, f64, f64, f64) {
        let o_src = source_orography[i].to_f64();
        let o_tgt = target_orography[i].to_f64();
        let diff = o_tgt - o_src;

        let sp_in = sp.map_or(101_325.0, |s| s[i].to_f64());
        let t2m_in = t2m.map_or(f64::NAN, |s| s[i].to_f64());
        let ts_in = ts.map_or(f64::NAN, |s| s[i].to_f64());
        let q2m_in = q2m.map_or(f64::NAN, |s| s[i].to_f64());
        let rh2m_in = rh2m.map_or(f64::NAN, |s| s[i].to_f64());

        // Exact identity when target and source orographies coincide (delta_z == 0).
        if diff == 0.0 {
            return (sp_in, t2m_in, ts_in, q2m_in, rh2m_in);
        }

        let dz = diff * inv_scale;
        let dt = gamma * dz;

        let t_ref = if t2m.is_some() && t2m_in.is_finite() {
            t2m_in
        } else if ts.is_some() && ts_in.is_finite() {
            ts_in
        } else {
            RTSUR
        };

        let sp_adj = if sp.is_some() {
            adjust_pressure_hydrostatic(sp_in, t_ref, dz, gamma)
        } else {
            adjust_pressure_hydrostatic(101_325.0, t_ref, dz, gamma)
        };
        let t2m_adj = if t2m.is_some() {
            if t2m_in.is_finite() {
                (t2m_in + dt).max(0.0)
            } else {
                t2m_in
            }
        } else {
            f64::NAN
        };
        let ts_adj = if ts.is_some() {
            if ts_in.is_finite() {
                (ts_in + dt).max(0.0)
            } else {
                ts_in
            }
        } else {
            f64::NAN
        };

        let rh2m_adj = if rh2m.is_some() {
            if rh2m_in.is_finite() && options.clip_humidity {
                rh2m_in.clamp(0.0, rh_scale)
            } else {
                rh2m_in
            }
        } else {
            f64::NAN
        };

        let q2m_adj = if q2m.is_some() {
            if !q2m_in.is_finite() {
                q2m_in
            } else {
                let t_old = if t2m.is_some() && t2m_in.is_finite() {
                    t2m_in
                } else {
                    t_ref
                };
                let t_new = if t2m.is_some() && t2m_adj.is_finite() {
                    t2m_adj
                } else {
                    (t_old + dt).max(1.0)
                };
                let rh_frac = if rh2m.is_some() && rh2m_in.is_finite() {
                    let raw = rh2m_in / rh_scale;
                    if options.clip_humidity {
                        raw.clamp(0.0, 1.0)
                    } else {
                        raw.max(0.0)
                    }
                } else {
                    let raw = relative_humidity_from_q(t_old, q2m_in, sp_in, options.water_only);
                    if options.clip_humidity {
                        raw.clamp(0.0, 1.0)
                    } else {
                        raw.max(0.0)
                    }
                };
                let q_new = specific_humidity_from_rh(t_new, rh_frac, sp_adj, options.water_only);
                if options.clip_humidity {
                    let q_sat = saturation_specific_humidity(t_new, sp_adj, options.water_only);
                    q_new.clamp(0.0, q_sat)
                } else {
                    q_new.max(0.0)
                }
            }
        } else {
            f64::NAN
        };

        (sp_adj, t2m_adj, ts_adj, q2m_adj, rh2m_adj)
    };

    const CHUNK: usize = 4_096;
    if should_parallelize(n) {
        // Compute in parallel chunks without intermediate Vec<(f64;5)> allocation.
        let nchunks = n.div_ceil(CHUNK);
        let sp_ptr = sp_out.as_mut().map(|v| v.as_mut_ptr() as usize);
        let t2m_ptr = t2m_out.as_mut().map(|v| v.as_mut_ptr() as usize);
        let ts_ptr = ts_out.as_mut().map(|v| v.as_mut_ptr() as usize);
        let q2m_ptr = q2m_out.as_mut().map(|v| v.as_mut_ptr() as usize);
        let rh2m_ptr = rh2m_out.as_mut().map(|v| v.as_mut_ptr() as usize);

        (0..nchunks).into_par_iter().for_each(|c| {
            let start = c * CHUNK;
            let end = (start + CHUNK).min(n);
            for i in start..end {
                let (v_sp, v_t2m, v_ts, v_q2m, v_rh2m) = compute_point(i);
                // SAFETY: Each chunk `[start..end)` is strictly disjoint across parallel iterations.
                unsafe {
                    if let Some(p) = sp_ptr {
                        *(p as *mut T).add(i) = T::from_f64(v_sp);
                    }
                    if let Some(p) = t2m_ptr {
                        *(p as *mut T).add(i) = T::from_f64(v_t2m);
                    }
                    if let Some(p) = ts_ptr {
                        *(p as *mut T).add(i) = T::from_f64(v_ts);
                    }
                    if let Some(p) = q2m_ptr {
                        *(p as *mut T).add(i) = T::from_f64(v_q2m);
                    }
                    if let Some(p) = rh2m_ptr {
                        *(p as *mut T).add(i) = T::from_f64(v_rh2m);
                    }
                }
            }
        });
    } else {
        for i in 0..n {
            let (v_sp, v_t2m, v_ts, v_q2m, v_rh2m) = compute_point(i);
            if let Some(out) = sp_out.as_mut() {
                out[i] = T::from_f64(v_sp);
            }
            if let Some(out) = t2m_out.as_mut() {
                out[i] = T::from_f64(v_t2m);
            }
            if let Some(out) = ts_out.as_mut() {
                out[i] = T::from_f64(v_ts);
            }
            if let Some(out) = q2m_out.as_mut() {
                out[i] = T::from_f64(v_q2m);
            }
            if let Some(out) = rh2m_out.as_mut() {
                out[i] = T::from_f64(v_rh2m);
            }
        }
    }

    Ok(OrographyCorrectionOutput {
        sp: sp_out,
        t2m: t2m_out,
        ts: ts_out,
        q2m: q2m_out,
        rh2m: rh2m_out,
    })
}

// ---------------------------------------------------------------------------
// 2. Physical Bounds Clipping (FPHOR12 / FPCORDYN / FPCORPHY / FPCLIPHY)
// ---------------------------------------------------------------------------

/// Authentic OpenIFS `FPHOR12` correction mode (`KORR = 1..7`, `fphor12.F90:120-155`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Fphor12Mode {
    /// `KORR = 1`: `lsm * max(pmin, val) + (1 - lsm) * psea` (skin reservoir, snow depth without T crit, LAI).
    LandMinSeaFixed = 1,
    /// `KORR = 2`: `pscal * max(0, val) * lsm * max(0, sign(1, ptt - psea))` (snow cover with critical `T_s`).
    SnowTempThreshold = 2,
    /// `KORR = 3`: `pscal * (lsm * clamp(val, pmin, pmax) + (1 - lsm) * psea)` (soil moisture, veg, snow albedo).
    LandBoundsSeaFixed = 3,
    /// `KORR = 4`: `max(pmin, val)` (positive fields: `q`, `o3`, precip, `tke`, `cape`, `T`).
    LowerBound = 4,
    /// `KORR = 5`: `max(0, sign(1, val - ptt))` (binary land-sea mask `0.0` or `1.0` at threshold `ptt`).
    BinaryMask = 5,
    /// `KORR = 6`: `clamp(val, pmin, pmax)` (normed fields: `rh`, cloud fraction, albedo, sea ice).
    Bounds = 6,
    /// `KORR = 7`: `pscal * max(0, val) * lsm` (non-negative land-only field zeroed over sea).
    LandPositiveZeroSea = 7,
}

impl Fphor12Mode {
    /// Parse an integer `KORR` (`1..=7`).
    pub fn from_korr(korr: i32) -> Result<Self> {
        match korr {
            1 => Ok(Self::LandMinSeaFixed),
            2 => Ok(Self::SnowTempThreshold),
            3 => Ok(Self::LandBoundsSeaFixed),
            4 => Ok(Self::LowerBound),
            5 => Ok(Self::BinaryMask),
            6 => Ok(Self::Bounds),
            7 => Ok(Self::LandPositiveZeroSea),
            _ => Err(FullposError::InvalidArgument(format!(
                "FPHOR12 KORR must be in 1..=7, got {korr}"
            ))),
        }
    }
}

/// Fortran `SIGN(1.0_JPRB, x)` semantics: `+1.0` when `x >= 0.0` (including `+0.0`), `-1.0` when `x < 0.0`.
#[inline]
fn fortran_sign_one(x: f64) -> f64 {
    if x >= 0.0 {
        1.0
    } else {
        -1.0
    }
}

/// Exact OpenIFS CY49R1 `FPHOR12` elementwise corrector (`fphor12.F90:120-155`).
///
/// Any optional array (`lsm`, `psea`, `pmin`, `pmax`, `pscal`, `ptt`) falls back to its
/// corresponding scalar default when `None`.
#[allow(clippy::too_many_arguments)]
pub fn fphor12_clip<T: FullposFloat>(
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
    let n = values.len();
    for (name, slice) in [
        ("lsm", lsm),
        ("psea", psea),
        ("pmin", pmin),
        ("pmax", pmax),
        ("pscal", pscal),
        ("ptt", ptt),
    ] {
        if let Some(s) = slice {
            if s.len() != n {
                return Err(FullposError::dim_mismatch(
                    format!("{name} length {n}"),
                    format!("{}", s.len()),
                ));
            }
        }
    }

    let apply_at = |i: usize| -> T {
        let v = values[i].to_f64();
        if !v.is_finite() {
            return values[i];
        }
        let l = lsm.map_or(default_lsm, |s| s[i].to_f64());
        let sea = psea.map_or(default_sea, |s| s[i].to_f64());
        let mn = pmin.map_or(default_min, |s| s[i].to_f64());
        let mx = pmax.map_or(default_max, |s| s[i].to_f64());
        let sc = pscal.map_or(default_scale, |s| s[i].to_f64());
        let tt = ptt.map_or(default_threshold, |s| s[i].to_f64());

        let out = match mode {
            Fphor12Mode::LandMinSeaFixed => l * v.max(mn) + (1.0 - l) * sea,
            Fphor12Mode::SnowTempThreshold => {
                sc * v.max(0.0) * l * fortran_sign_one(tt - sea).max(0.0)
            }
            Fphor12Mode::LandBoundsSeaFixed => {
                let c = v.max(mn).min(mx);
                sc * (l * c + (1.0 - l) * sea)
            }
            Fphor12Mode::LowerBound => v.max(mn),
            Fphor12Mode::BinaryMask => fortran_sign_one(v - tt).max(0.0),
            Fphor12Mode::Bounds => v.max(mn).min(mx),
            Fphor12Mode::LandPositiveZeroSea => sc * v.max(0.0) * l,
        };
        T::from_f64(out)
    };

    let mut out = vec![T::ZERO; n];
    if should_parallelize(n) {
        out.par_iter_mut().enumerate().for_each(|(i, dst)| {
            *dst = apply_at(i);
        });
    } else {
        for (i, dst) in out.iter_mut().enumerate() {
            *dst = apply_at(i);
        }
    }
    Ok(out)
}

/// Named physical field presets matching OpenIFS CY49R1 `FPCORDYN` & `FPCORPHY`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PhysicalFieldKind {
    /// Specific humidity, ozone, hydrometeors, precip, CAPE, PBLH (`>= 0`).
    NonNegative,
    /// TKE / EDR (`>= 1e-6`, `fpcordyn.F90:198-204`).
    Tke,
    /// Relative humidity in fraction `[0, 1]`.
    RelativeHumidity,
    /// Relative humidity in percent `[0, 100]` or icing index `[0, 100]`.
    RelativeHumidityPercent,
    /// Cloud fraction / sea-ice concentration / vegetation cover fraction `[0, 1]`.
    UnitFraction,
    /// Land-sea mask binary projection (`0` or `1` at `0.5`).
    LandSeaMask,
    /// Snow depth/cover (`>= 0`, zero over sea when `lsm` given, zero when `ts > RTT` if `ts` given).
    Snow,
    /// Surface albedo (`[0.05, 0.85]` by default).
    Albedo,
    /// ECMWF snow albedo (`[0.50, 0.85]` over land, `0.06` over sea when `lsm` given).
    SnowAlbedo,
    /// Soil moisture / soil wetness index (`[0, 1]` over land, `1.0` over sea when `lsm` given).
    SoilMoisture,
    /// Vegetation fraction (`[0, 1]` over land, `0.0` over sea when `lsm` given).
    Vegetation,
    /// Leaf area index (`>= 0` over land, `0.0` over sea when `lsm` given).
    Lai,
    /// Absolute temperature [K] (`>= 0`).
    Temperature,
    /// Custom user-specified bounds / sea consistency.
    Custom,
}

impl PhysicalFieldKind {
    /// Parse a canonical ECMWF/CF/GRIB field kind name.
    pub fn parse(name: &str) -> Result<Self> {
        let lower = name.trim().to_ascii_lowercase().replace('-', "_");
        match lower.as_str() {
            "q" | "q2m" | "specific_humidity" | "o3" | "o3mx" | "clwc" | "ciwc" | "crwc"
            | "cswc" | "rain" | "precip" | "tp" | "cp" | "lsp" | "cape" | "cin" | "pblh" | "z0"
            | "z0m" | "z0h" | "non_negative" | "positive" => Ok(Self::NonNegative),
            "tke" | "edr" => Ok(Self::Tke),
            "rh" | "rh2m" | "hu" | "relative_humidity" => Ok(Self::RelativeHumidity),
            "rh_percent" | "hu100" | "icing" => Ok(Self::RelativeHumidityPercent),
            "cloud_fraction" | "clf" | "cc" | "tcc" | "lcc" | "mcc" | "hcc" | "ci" | "siconc"
            | "sea_ice" | "cvh" | "cvl" | "lan" | "unit_fraction" | "fraction" => {
                Ok(Self::UnitFraction)
            }
            "lsm" | "land_sea_mask" => Ok(Self::LandSeaMask),
            "snow" | "sd" | "sdsl" | "snow_depth" | "snow_cover" => Ok(Self::Snow),
            "albedo" | "al" | "fal" => Ok(Self::Albedo),
            "snow_albedo" | "asn" => Ok(Self::SnowAlbedo),
            "soil_moisture" | "swvl" | "swvl1" | "swvl2" | "swvl3" | "swvl4" | "cssw" | "cdsw"
            | "ssw" | "dsw" | "swi" => Ok(Self::SoilMoisture),
            "veg" | "vegetation" => Ok(Self::Vegetation),
            "lai" | "lai_hv" | "lai_lv" => Ok(Self::Lai),
            "t" | "t2m" | "ts" | "skt" | "sst" | "temperature" => Ok(Self::Temperature),
            "custom" => Ok(Self::Custom),
            _ => Err(FullposError::InvalidArgument(format!(
                "unsupported physical field kind '{name}'"
            ))),
        }
    }
}

/// Options for [`clip_physical_field`].
#[derive(Debug, Clone, Copy, Default)]
pub struct ClipFieldOptions<'a, T: FullposFloat> {
    /// Optional land-sea mask (`1 = land`, `0 = sea`).
    pub lsm: Option<&'a [T]>,
    /// Optional surface temperature [K] for critical snow melting (`LCRITSNOWTEMP`, `ts > RTT`).
    pub surface_temperature: Option<&'a [T]>,
    /// Optional explicit lower bound override.
    pub min_val: Option<f64>,
    /// Optional explicit upper bound override.
    pub max_val: Option<f64>,
    /// Optional explicit value assigned over sea (`lsm == 0`).
    pub sea_val: Option<f64>,
    /// Optional threshold override (default `0.5` for `LandSeaMask`, `RTT = 273.16` for `Snow`).
    pub threshold: Option<f64>,
}

/// Apply authentic OpenIFS CY49R1 physical bounds & land/sea consistency clipping
/// (`fpcordyn.F90` + `fpcorphy.F90` + `fphor12.F90`).
pub fn clip_physical_field<T: FullposFloat>(
    values: &[T],
    kind: PhysicalFieldKind,
    options: ClipFieldOptions<'_, T>,
) -> Result<Vec<T>> {
    match kind {
        PhysicalFieldKind::NonNegative => fphor12_clip(
            values,
            Fphor12Mode::LowerBound,
            None,
            None,
            None,
            None,
            None,
            None,
            1.0,
            0.0,
            options.min_val.unwrap_or(0.0),
            f64::INFINITY,
            1.0,
            0.0,
        ),
        PhysicalFieldKind::Tke => fphor12_clip(
            values,
            Fphor12Mode::LowerBound,
            None,
            None,
            None,
            None,
            None,
            None,
            1.0,
            0.0,
            options.min_val.unwrap_or(1.0e-6),
            f64::INFINITY,
            1.0,
            0.0,
        ),
        PhysicalFieldKind::RelativeHumidity | PhysicalFieldKind::UnitFraction => fphor12_clip(
            values,
            Fphor12Mode::Bounds,
            None,
            None,
            None,
            None,
            None,
            None,
            1.0,
            0.0,
            options.min_val.unwrap_or(0.0),
            options.max_val.unwrap_or(1.0),
            1.0,
            0.0,
        ),
        PhysicalFieldKind::RelativeHumidityPercent => fphor12_clip(
            values,
            Fphor12Mode::Bounds,
            None,
            None,
            None,
            None,
            None,
            None,
            1.0,
            0.0,
            options.min_val.unwrap_or(0.0),
            options.max_val.unwrap_or(100.0),
            1.0,
            0.0,
        ),
        PhysicalFieldKind::LandSeaMask => fphor12_clip(
            values,
            Fphor12Mode::BinaryMask,
            None,
            None,
            None,
            None,
            None,
            None,
            1.0,
            0.0,
            0.0,
            1.0,
            1.0,
            options.threshold.unwrap_or(DEFAULT_SMASK),
        ),
        PhysicalFieldKind::Snow => {
            if let Some(lsm) = options.lsm {
                if let Some(ts) = options.surface_temperature {
                    fphor12_clip(
                        values,
                        Fphor12Mode::SnowTempThreshold,
                        Some(lsm),
                        Some(ts),
                        None,
                        None,
                        None,
                        None,
                        1.0,
                        0.0,
                        0.0,
                        f64::INFINITY,
                        1.0,
                        options.threshold.unwrap_or(RTT),
                    )
                } else {
                    fphor12_clip(
                        values,
                        Fphor12Mode::LandPositiveZeroSea,
                        Some(lsm),
                        None,
                        None,
                        None,
                        None,
                        None,
                        1.0,
                        options.sea_val.unwrap_or(0.0),
                        options.min_val.unwrap_or(0.0),
                        f64::INFINITY,
                        1.0,
                        0.0,
                    )
                }
            } else {
                fphor12_clip(
                    values,
                    Fphor12Mode::LowerBound,
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                    1.0,
                    0.0,
                    options.min_val.unwrap_or(0.0),
                    f64::INFINITY,
                    1.0,
                    0.0,
                )
            }
        }
        PhysicalFieldKind::Albedo => fphor12_clip(
            values,
            Fphor12Mode::Bounds,
            None,
            None,
            None,
            None,
            None,
            None,
            1.0,
            0.0,
            options.min_val.unwrap_or(0.05),
            options.max_val.unwrap_or(0.85),
            1.0,
            0.0,
        ),
        PhysicalFieldKind::SnowAlbedo => {
            let mn = options.min_val.unwrap_or(0.50);
            let mx = options.max_val.unwrap_or(0.85);
            if let Some(lsm) = options.lsm {
                fphor12_clip(
                    values,
                    Fphor12Mode::LandBoundsSeaFixed,
                    Some(lsm),
                    None,
                    None,
                    None,
                    None,
                    None,
                    1.0,
                    options.sea_val.unwrap_or(0.06),
                    mn,
                    mx,
                    1.0,
                    0.0,
                )
            } else {
                fphor12_clip(
                    values,
                    Fphor12Mode::Bounds,
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                    1.0,
                    0.0,
                    mn,
                    mx,
                    1.0,
                    0.0,
                )
            }
        }
        PhysicalFieldKind::SoilMoisture => {
            let mn = options.min_val.unwrap_or(0.0);
            let mx = options.max_val.unwrap_or(1.0);
            if let Some(lsm) = options.lsm {
                fphor12_clip(
                    values,
                    Fphor12Mode::LandBoundsSeaFixed,
                    Some(lsm),
                    None,
                    None,
                    None,
                    None,
                    None,
                    1.0,
                    options.sea_val.unwrap_or(1.0),
                    mn,
                    mx,
                    1.0,
                    0.0,
                )
            } else {
                fphor12_clip(
                    values,
                    Fphor12Mode::Bounds,
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                    1.0,
                    0.0,
                    mn,
                    mx,
                    1.0,
                    0.0,
                )
            }
        }
        PhysicalFieldKind::Vegetation => {
            let mn = options.min_val.unwrap_or(0.0);
            let mx = options.max_val.unwrap_or(1.0);
            if let Some(lsm) = options.lsm {
                fphor12_clip(
                    values,
                    Fphor12Mode::LandBoundsSeaFixed,
                    Some(lsm),
                    None,
                    None,
                    None,
                    None,
                    None,
                    1.0,
                    options.sea_val.unwrap_or(0.0),
                    mn,
                    mx,
                    1.0,
                    0.0,
                )
            } else {
                fphor12_clip(
                    values,
                    Fphor12Mode::Bounds,
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                    1.0,
                    0.0,
                    mn,
                    mx,
                    1.0,
                    0.0,
                )
            }
        }
        PhysicalFieldKind::Lai => {
            let mn = options.min_val.unwrap_or(0.0);
            if let Some(lsm) = options.lsm {
                fphor12_clip(
                    values,
                    Fphor12Mode::LandMinSeaFixed,
                    Some(lsm),
                    None,
                    None,
                    None,
                    None,
                    None,
                    1.0,
                    options.sea_val.unwrap_or(0.0),
                    mn,
                    f64::INFINITY,
                    1.0,
                    0.0,
                )
            } else {
                fphor12_clip(
                    values,
                    Fphor12Mode::LowerBound,
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                    1.0,
                    0.0,
                    mn,
                    f64::INFINITY,
                    1.0,
                    0.0,
                )
            }
        }
        PhysicalFieldKind::Temperature => fphor12_clip(
            values,
            Fphor12Mode::LowerBound,
            None,
            None,
            None,
            None,
            None,
            None,
            1.0,
            0.0,
            options.min_val.unwrap_or(0.0),
            f64::INFINITY,
            1.0,
            0.0,
        ),
        PhysicalFieldKind::Custom => {
            let mn = options.min_val.unwrap_or(f64::NEG_INFINITY);
            let mx = options.max_val.unwrap_or(f64::INFINITY);
            if let Some(lsm) = options.lsm {
                fphor12_clip(
                    values,
                    Fphor12Mode::LandBoundsSeaFixed,
                    Some(lsm),
                    None,
                    None,
                    None,
                    None,
                    None,
                    1.0,
                    options.sea_val.unwrap_or(0.0),
                    mn,
                    mx,
                    1.0,
                    0.0,
                )
            } else {
                fphor12_clip(
                    values,
                    Fphor12Mode::Bounds,
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                    1.0,
                    0.0,
                    mn,
                    mx,
                    1.0,
                    0.0,
                )
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 3. Standalone Screen-Level 2 m / 10 m Monin–Obukhov Diagnostic (FPACHMT)
// ---------------------------------------------------------------------------

/// Options for [`diagnose_surface_achmt`] (`fpachmt.F90` / Geleyn 1988 / Louis 1979).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AchmtOptions {
    /// Height AGL of temperature/humidity screen level [m] (`YOMPHY2::HTCLS`, default `2.0`).
    pub screen_height_t: f64,
    /// Height AGL of anemometer wind level [m] (`YOMPHY2::HVCLS`, default `10.0`).
    pub screen_height_u: f64,
    /// Default height AGL of the lowest model full level [m] when `z_low` array is omitted (default `10.0`).
    pub default_z_low: f64,
    /// Default surface pressure [Pa] when `p_surf` array is omitted (default `101325.0`).
    pub default_p_surf: f64,
    /// Use WMO water-only saturation for `rh2m` (default `false`: mixed water/ice `FOEEWM`).
    pub water_only: bool,
}

impl Default for AchmtOptions {
    fn default() -> Self {
        Self {
            screen_height_t: 2.0,
            screen_height_u: 10.0,
            default_z_low: 10.0,
            default_p_surf: 101_325.0,
            water_only: false,
        }
    }
}

/// Output fields diagnosed by [`diagnose_surface_achmt`] (`fpachmt.F90:147-159`).
#[derive(Debug, Clone)]
pub struct AchmtDiagnostics<T: FullposFloat> {
    /// 2 m temperature `PTCLS` [K].
    pub t2m: Vec<T>,
    /// 2 m specific humidity `PQCLS` [kg kg-1].
    pub q2m: Vec<T>,
    /// 2 m relative humidity `PRHCLS` in `[0, 1]`.
    pub rh2m: Vec<T>,
    /// 10 m zonal wind `PUCLS` [m s-1].
    pub u10m: Vec<T>,
    /// 10 m meridional wind `PVCLS` [m s-1].
    pub v10m: Vec<T>,
    /// 10 m wind speed `PFCLS = sqrt(u10m^2 + v10m^2)` [m s-1].
    pub wind_speed_10m: Vec<T>,
}

/// Geleyn (1988) analytical PBL interpolation weight `w in [0, 1]` from surface (`0`) to `z_low` (`1`).
#[inline]
fn geleyn_pbl_weight(z_target: f64, z_low: f64, z0: f64, bn: f64, b_stab: f64, ri: f64) -> f64 {
    if z_target <= 0.0 {
        return 0.0;
    }
    let ratio = z_target / z_low;
    let b_eff = b_stab.max(1.0e-12);
    let w = if ri >= 0.0 {
        // Stable / neutral boundary layer: logarithmic + linear Monin–Obukhov correction
        ((1.0 + z_target / z0).ln() + ratio * (b_eff - bn)) / b_eff
    } else {
        // Unstable boundary layer (Geleyn 1988 eq. 14): smooth match to neutral at Ri -> 0-
        let term1 = (1.0 + ratio * (bn.exp() - 1.0)).ln();
        let exp_diff = (bn - b_eff).exp();
        let inner = (1.0 + ratio * (exp_diff - 1.0)).max(1.0e-12);
        (term1 - inner.ln()) / b_eff
    };
    if z_target <= z_low {
        w.clamp(0.0, 1.0)
    } else {
        w.max(0.0)
    }
}

/// Diagnose screen-level 2 m temperature/humidity (`t2m`, `q2m`, `rh2m`) and 10 m winds
/// (`u10m`, `v10m`, `wind_speed_10m`) from lowest-model-level `(t, q, u, v)` and surface
/// `(ts, qs, z0m, z0h)` using the OpenIFS/ARPEGE Louis (1979) + Geleyn (1988) `ACHMT`
/// Monin–Obukhov surface-layer similarity scheme (`fpachmt.F90`).
#[allow(clippy::too_many_arguments)]
pub fn diagnose_surface_achmt<T: FullposFloat>(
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
) -> Result<AchmtDiagnostics<T>> {
    let n = t_low.len();
    for (name, slice) in [
        ("q_low", q_low),
        ("u_low", u_low),
        ("v_low", v_low),
        ("ts", ts),
        ("qs", qs),
        ("z0m", z0m),
        ("z0h", z0h),
    ] {
        if slice.len() != n {
            return Err(FullposError::dim_mismatch(
                format!("{name} length {n}"),
                format!("{}", slice.len()),
            ));
        }
    }
    if let Some(zl) = z_low {
        if zl.len() != n {
            return Err(FullposError::dim_mismatch(
                format!("z_low length {n}"),
                format!("{}", zl.len()),
            ));
        }
    }
    if let Some(ps) = p_surf {
        if ps.len() != n {
            return Err(FullposError::dim_mismatch(
                format!("p_surf length {n}"),
                format!("{}", ps.len()),
            ));
        }
    }
    if options.screen_height_t < 0.0 || options.screen_height_u < 0.0 {
        return Err(FullposError::InvalidArgument(
            "screen heights must be non-negative".to_string(),
        ));
    }

    let z_t = options.screen_height_t;
    let z_u = options.screen_height_u;

    let compute_point = |i: usize| -> (f64, f64, f64, f64, f64, f64) {
        let tl = t_low[i].to_f64();
        let ql = q_low[i].to_f64().max(0.0);
        let ul = u_low[i].to_f64();
        let vl = v_low[i].to_f64();
        let tsurf = ts[i].to_f64();
        let qsurf = qs[i].to_f64().max(0.0);
        let zm = z0m[i].to_f64().max(1.0e-5);
        let zh = z0h[i].to_f64().max(1.0e-6);
        let zl = z_low
            .map_or(options.default_z_low, |s| s[i].to_f64())
            .max(2.0 * zm);
        let ps = p_surf
            .map_or(options.default_p_surf, |s| s[i].to_f64())
            .max(100.0);

        if !(tl.is_finite()
            && ql.is_finite()
            && ul.is_finite()
            && vl.is_finite()
            && tsurf.is_finite()
            && qsurf.is_finite())
        {
            return (f64::NAN, f64::NAN, f64::NAN, f64::NAN, f64::NAN, f64::NAN);
        }

        // Virtual dry static energies at lowest full level and surface
        let sv_low = RCPD * tl * (1.0 + RETV * ql) + RG * zl;
        let sv_surf = RCPD * tsurf * (1.0 + RETV * qsurf);
        let u2 = (ul * ul + vl * vl).max(1.0e-4);
        let ri = (RG * zl * 2.0 * (sv_low - sv_surf)) / ((sv_low + sv_surf).max(1.0) * u2);

        // Neutral drag / heat exchange coefficients (Louis 1979 / ACHMT)
        let bnm = (1.0 + zl / zm).ln();
        let bnh = (1.0 + zl / zh).ln();
        let cdn = (VKARMN / bnm) * (VKARMN / bnm);
        let chn = (VKARMN * VKARMN) / (bnm * bnh);

        let (fm, fh) = if ri >= 0.0 {
            let root = (1.0 + LOUIS_D * ri).sqrt();
            let fm = 1.0 / (1.0 + 2.0 * LOUIS_B * ri / root);
            let fh = 1.0 / (1.0 + 3.0 * LOUIS_B * ri * root);
            (fm, fh)
        } else {
            let neg_ri = -ri;
            let fm = 1.0
                - (2.0 * LOUIS_B * ri)
                    / (1.0 + 3.0 * LOUIS_B * LOUIS_C * cdn * (neg_ri * (1.0 + zl / zm)).sqrt());
            let fh = 1.0
                - (3.0 * LOUIS_B * ri)
                    / (1.0 + 3.0 * LOUIS_B * LOUIS_C * chn * (neg_ri * (1.0 + zl / zh)).sqrt());
            (fm, fh)
        };

        let cd = (cdn * fm).max(1.0e-12);
        let ch = (chn * fh).max(1.0e-12);
        let sqrt_cd = cd.sqrt();
        let bm = VKARMN / sqrt_cd;
        let bh = (VKARMN * sqrt_cd) / ch;

        let wu = geleyn_pbl_weight(z_u, zl, zm, bnm, bm, ri);
        let wt = geleyn_pbl_weight(z_t, zl, zh, bnh, bh, ri);

        // Dry static energy interpolation -> T2m
        let t2m = (tsurf + wt * (tl - tsurf + (RG / RCPD) * zl) - (RG / RCPD) * z_t).max(1.0);
        let p2m = ps * (-RG * z_t / (RD * t2m)).exp();
        let q_sat_2m = saturation_specific_humidity(t2m, p2m, options.water_only);
        let q2m = (qsurf + wt * (ql - qsurf)).clamp(0.0, q_sat_2m);
        let rh2m = relative_humidity_from_q(t2m, q2m, p2m, options.water_only).clamp(0.0, 1.0);

        let u10m = wu * ul;
        let v10m = wu * vl;
        let ff10m = u10m.hypot(v10m);

        (t2m, q2m, rh2m, u10m, v10m, ff10m)
    };

    let mut t2m = vec![T::ZERO; n];
    let mut q2m = vec![T::ZERO; n];
    let mut rh2m = vec![T::ZERO; n];
    let mut u10m = vec![T::ZERO; n];
    let mut v10m = vec![T::ZERO; n];
    let mut wind_speed_10m = vec![T::ZERO; n];

    const CHUNK: usize = 4_096;
    if should_parallelize(n) {
        let nchunks = n.div_ceil(CHUNK);
        let p_t = t2m.as_mut_ptr() as usize;
        let p_q = q2m.as_mut_ptr() as usize;
        let p_rh = rh2m.as_mut_ptr() as usize;
        let p_u = u10m.as_mut_ptr() as usize;
        let p_v = v10m.as_mut_ptr() as usize;
        let p_ff = wind_speed_10m.as_mut_ptr() as usize;

        (0..nchunks).into_par_iter().for_each(|c| {
            let start = c * CHUNK;
            let end = (start + CHUNK).min(n);
            for i in start..end {
                let (vt, vq, vrh, vu, vv, vff) = compute_point(i);
                // SAFETY: Chunks `[start..end)` are pairwise disjoint.
                unsafe {
                    *(p_t as *mut T).add(i) = T::from_f64(vt);
                    *(p_q as *mut T).add(i) = T::from_f64(vq);
                    *(p_rh as *mut T).add(i) = T::from_f64(vrh);
                    *(p_u as *mut T).add(i) = T::from_f64(vu);
                    *(p_v as *mut T).add(i) = T::from_f64(vv);
                    *(p_ff as *mut T).add(i) = T::from_f64(vff);
                }
            }
        });
    } else {
        for i in 0..n {
            let (vt, vq, vrh, vu, vv, vff) = compute_point(i);
            t2m[i] = T::from_f64(vt);
            q2m[i] = T::from_f64(vq);
            rh2m[i] = T::from_f64(vrh);
            u10m[i] = T::from_f64(vu);
            v10m[i] = T::from_f64(vv);
            wind_speed_10m[i] = T::from_f64(vff);
        }
    }

    Ok(AchmtDiagnostics {
        t2m,
        q2m,
        rh2m,
        u10m,
        v10m,
        wind_speed_10m,
    })
}

/// Evaluate one adjacent latitude row neighbor in verbatim CY49R1 `FPMODPREC` (`fpmodprec.F90:169-199,284-285`).
#[inline]
fn fpmodprec_adj_neighbor<T: FullposFloat>(
    adj: &[T],
    n_adj: usize,
    c: usize,
    same_n: bool,
    zratio: f64,
) -> f64 {
    if same_n {
        adj[c].to_f64()
    } else {
        let zlon = (c as f64) * zratio + 1.0;
        let ilo = zlon as usize;
        let zw = 1.0 - (zlon - (ilo as f64));
        let idx_w = ilo.saturating_sub(1) % n_adj;
        let idx_e = if idx_w + 1 < n_adj { idx_w + 1 } else { 0 };
        (1.0 - zw) * adj[idx_e].to_f64() + zw * adj[idx_w].to_f64()
    }
}

/// Stream one latitude ring of CY49R1 `FPMODPREC` (`fpmodprec.F90:243-290`) directly from
/// caller row slices into `out_row` with zero extra full-field buffers.
#[inline]
fn fpmodprec_eval_row<T: FullposFloat>(
    src: &[T],
    grid: &SourceRowGrid,
    r: usize,
    out_row: &mut [T],
) {
    let nlat = grid.nlat;
    let r0 = r.saturating_sub(1);
    let r2 = (r + 1).min(nlat - 1);

    let n0 = grid.nloen[r0];
    let n1 = grid.nloen[r];
    let n2 = grid.nloen[r2];

    let row0 = &src[grid.row_offsets[r0]..grid.row_offsets[r0] + n0];
    let row1 = &src[grid.row_offsets[r]..grid.row_offsets[r] + n1];
    let row2 = &src[grid.row_offsets[r2]..grid.row_offsets[r2] + n2];

    debug_assert_eq!(out_row.len(), n1);
    if n1 == 0 {
        return;
    }

    let same_n0 = n0 == n1;
    let same_n2 = n2 == n1;

    if same_n0 && same_n2 {
        if n1 == 1 {
            let zval0 = row1[0].to_f64();
            if zval0 > 0.0 || zval0.is_nan() {
                out_row[0] = row1[0];
            } else {
                let zvalx = row0[0].to_f64().max(row2[0].to_f64()).max(zval0);
                out_row[0] = T::from_f64(0.0 - zvalx);
            }
            return;
        }

        // Peel west boundary `c = 0`
        {
            let zval0 = row1[0].to_f64();
            if zval0 > 0.0 || zval0.is_nan() {
                out_row[0] = row1[0];
            } else {
                let zvalx = row0[0]
                    .to_f64()
                    .max(row2[0].to_f64())
                    .max(row1[n1 - 1].to_f64())
                    .max(row1[1].to_f64());
                out_row[0] = T::from_f64(0.0 - zvalx);
            }
        }

        // Branch-free interior `1..n1 - 1` (zero periodic modulo)
        for c in 1..n1 - 1 {
            let zval0 = row1[c].to_f64();
            if zval0 > 0.0 || zval0.is_nan() {
                out_row[c] = row1[c];
            } else {
                let zvalx = row0[c]
                    .to_f64()
                    .max(row2[c].to_f64())
                    .max(row1[c - 1].to_f64())
                    .max(row1[c + 1].to_f64());
                out_row[c] = T::from_f64(0.0 - zvalx);
            }
        }

        // Peel east boundary `c = n1 - 1`
        {
            let last = n1 - 1;
            let zval0 = row1[last].to_f64();
            if zval0 > 0.0 || zval0.is_nan() {
                out_row[last] = row1[last];
            } else {
                let zvalx = row0[last]
                    .to_f64()
                    .max(row2[last].to_f64())
                    .max(row1[last - 1].to_f64())
                    .max(row1[0].to_f64());
                out_row[last] = T::from_f64(0.0 - zvalx);
            }
        }
        return;
    }

    let zratio_top = (n0 as f64) / (n1 as f64);
    let zratio_bot = (n2 as f64) / (n1 as f64);

    for (c, out_val) in out_row.iter_mut().enumerate() {
        let zval0 = row1[c].to_f64();
        if zval0 > 0.0 || zval0.is_nan() {
            *out_val = row1[c];
            continue;
        }
        let w_idx = if c == 0 { n1 - 1 } else { c - 1 };
        let e_idx = if c + 1 < n1 { c + 1 } else { 0 };
        let zvalw = row1[w_idx].to_f64();
        let zvale = row1[e_idx].to_f64();
        let zvaln = fpmodprec_adj_neighbor(row0, n0, c, same_n0, zratio_top);
        let zvals = fpmodprec_adj_neighbor(row2, n2, c, same_n2, zratio_bot);
        let zvalx = zvaln.max(zvals).max(zvalw).max(zvale);
        *out_val = T::from_f64(0.0 - zvalx);
    }
}

fn fpmodprec_field_into<T: FullposFloat>(
    src: &[T],
    grid: &SourceRowGrid,
    out: &mut [T],
    parallelize_rows: bool,
) {
    debug_assert_eq!(src.len(), grid.npoints);
    debug_assert_eq!(out.len(), grid.npoints);
    if grid.npoints == 0 {
        return;
    }
    if parallelize_rows && should_parallelize(grid.npoints) && grid.nlat > 1 {
        if grid.is_regular {
            let nlon = grid.nloen[0];
            out.par_chunks_exact_mut(nlon)
                .enumerate()
                .for_each(|(r, out_row)| fpmodprec_eval_row(src, grid, r, out_row));
        } else {
            let mut row_slices: Vec<&mut [T]> = Vec::with_capacity(grid.nlat);
            let mut rem = out;
            for &n in &grid.nloen {
                let (head, tail) = rem.split_at_mut(n);
                row_slices.push(head);
                rem = tail;
            }
            row_slices
                .into_par_iter()
                .enumerate()
                .for_each(|(r, out_row)| fpmodprec_eval_row(src, grid, r, out_row));
        }
    } else {
        for r in 0..grid.nlat {
            let off = grid.row_offsets[r];
            let n = grid.nloen[r];
            fpmodprec_eval_row(src, grid, r, &mut out[off..off + n]);
        }
    }
}

/// Modify a precipitation field prior to horizontal interpolation matching OpenIFS CY49R1
/// `FPMODPREC` (`extern/fullpos/upstream/arpifs/fullpos/fpmodprec.F90:135-295`).
///
/// For each grid point:
/// - `Z0 = MAX(0.0, -SIGN(1.0, -ZVAL0))` (`1.0` strictly when `ZVAL0 > 0.0`, else `0.0` including `0.0`).
/// - Outputs `ZVAL0` when `ZVAL0 > 0.0`, else `-MAX(ZVALN, ZVALS, ZVALW, ZVALE)`, where `ZVALN` and
///   `ZVALS` are linearly interpolated on adjacent rows when `NLOEN` differs on reduced Gaussian grids.
///
/// Streams row-by-row with zero extra full-field buffers and native `f32`/`f64` support.
pub fn modify_precipitation_field<T: FullposFloat>(
    values: &[T],
    grid: &SourceRowGrid,
) -> Result<Vec<T>> {
    grid.validate_field_len(values.len())?;
    let mut out = vec![T::ZERO; grid.npoints];
    fpmodprec_field_into(values, grid, &mut out, true);
    Ok(out)
}

/// Batched field-major `(nfields, grid.npoints)` variant of [`modify_precipitation_field`]
/// parallelizing across fields via Rayon with zero intermediate full-field halo allocations.
pub fn modify_precipitation_field_batch<T: FullposFloat>(
    values: &[T],
    grid: &SourceRowGrid,
    nfields: usize,
) -> Result<Vec<T>> {
    if nfields == 0 {
        return Err(FullposError::InvalidArgument(
            "nfields must be positive".to_string(),
        ));
    }
    let expected = grid.npoints.checked_mul(nfields).ok_or_else(|| {
        FullposError::InvalidArgument("precipitation batch size overflows usize".to_string())
    })?;
    if values.len() != expected {
        return Err(FullposError::dim_mismatch(
            format!(
                "{expected} elements ({nfields} fields x {} points)",
                grid.npoints
            ),
            format!("{} elements", values.len()),
        ));
    }
    let mut out = vec![T::ZERO; expected];
    if grid.npoints == 0 {
        return Ok(out);
    }
    let n_threads = rayon::current_num_threads();
    if nfields > 1 && should_parallelize(expected) {
        let par_rows = nfields < n_threads;
        out.par_chunks_exact_mut(grid.npoints)
            .zip(values.par_chunks_exact(grid.npoints))
            .for_each(|(out_f, src_f)| fpmodprec_field_into(src_f, grid, out_f, par_rows));
    } else {
        for (out_f, src_f) in out
            .chunks_exact_mut(grid.npoints)
            .zip(values.chunks_exact(grid.npoints))
        {
            fpmodprec_field_into(src_f, grid, out_f, nfields == 1);
        }
    }
    Ok(out)
}
