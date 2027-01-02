//! Pure-Rust ECMWF OpenIFS CY50R1 McICA stochastic cloud subcolumn generator.
//!
//! Implements:
//! - `random_numbers_mix.F90` & `setran.F90` (`EcRandomStream`, `setran_seed`,
//!   `setran_seed_with_constants`, `uniform_distribution`)
//! - `yoe_mcica.F90` (`McicaXcwTable`, `tabulate_mcica_xcw`)
//! - `mcica_cld_generator.F90` (`diagnose_mcica_generator_batch`,
//!   `diagnose_mcica_generator_batch_with_constants`)
//! - `mcica_cld_gen.F90` (`diagnose_mcica_clouds_batch`,
//!   `diagnose_mcica_clouds_batch_with_constants`)

use fullpos_core::constants::RDAY;
use fullpos_core::fast_math::{fast_exp_f64, fast_ln_f64};
use fullpos_core::streaming::{should_parallelize, STREAM_TILE_COLS};
use fullpos_core::streaming::{try_par_for_each_range, try_par_for_each_vec_with_scratch};
use fullpos_core::thermo::clamp_min_nan;
use fullpos_core::thermo_constants::{
    resolve_custom_thermo, ThermoConstSource, ThermodynamicConstants,
};
use fullpos_core::{
    active_rayon_threads, clamp_nan, max_nan, min_nan, split_col_tiles, ColTileMut, FullposError,
    FullposFloat, Result,
};

use crate::convection::{verify_all_lens, verify_len, verify_nlev_min};
use crate::execution::{validate_top_down_tile, TopDownOrderField, VerticalOrder};
use crate::meteofrance_diag::{check_finite, check_nonneg, check_pos};

// ---------------------------------------------------------------------------
// OpenIFS CY50R1 `SETRAN`, `RANDOM_NUMBERS_MIX`, and `MCICA_CLD_*` constants
// ---------------------------------------------------------------------------

/// Default cloud fraction cutoff (`MCICA_CLD_GEN::CUT`, `MCICA_CLD_GENERATOR::CUT`).
pub const DEFAULT_MCICA_CUT: f64 = 0.001;
/// Default meters-to-kilometers conversion factor (`MCICA_CLD_GEN::M2KM`).
pub const DEFAULT_MCICA_M2KM: f64 = 1.0e-3;
/// Default small-planet gravity scaling (`YOMDYNCORE::RPLRG`).
pub const DEFAULT_MCICA_RPLRG: f64 = 1.0;
/// Default longitude seed scale (`MCICA_CLD_GENERATOR`, `PGLON * 9000.0`).
pub const DEFAULT_MCICA_SEED_LON_SCALE: f64 = 9000.0;
/// Default latitude seed scale (`MCICA_CLD_GENERATOR`, `PGLAT * 100.0`).
pub const DEFAULT_MCICA_SEED_LAT_SCALE: f64 = 100.0;
/// Default condensate variability table slope (`MCICA_CLD_GENERATOR`, `40.0 * PSIGMA_QCW - 3.0`).
pub const DEFAULT_MCICA_SIGMA_SCALE: f64 = 40.0;
/// Default condensate variability table offset (`MCICA_CLD_GENERATOR`, `40.0 * PSIGMA_QCW - 3.0`).
pub const DEFAULT_MCICA_SIGMA_OFFSET: f64 = 3.0;
/// Default run initial date `YYYYMMDD` (`YOMRIP0::NINDAT`).
pub const DEFAULT_MCICA_NINDAT: i32 = 20200101;
/// Default run initial time in seconds (`YOMRIP0::NSSSSS`).
pub const DEFAULT_MCICA_NSSSSS: i32 = 0;
/// Default model timestep index (`YOMCT3::NSTEP`).
pub const DEFAULT_MCICA_NSTEP: i32 = 0;
/// Default timestep length \[s\] (`YOMRIP::TSTEP`).
pub const DEFAULT_MCICA_TSTEP: f64 = 1800.0;

/// Default `XCW` cumulative probability dimension (`YOE_MCICA::NMCI1`).
pub const DEFAULT_MCICA_NMCI1: usize = 1000;
/// Default `XCW` normalized standard deviation dimension (`YOE_MCICA::NMCI2`).
pub const DEFAULT_MCICA_NMCI2: usize = 140;

const RNG_JPP: usize = 273;
const RNG_JPQ: usize = 607;
const RNG_JPS: usize = 105;
const RNG_JPMM: usize = 30;
const RNG_JPM: u32 = 1_u32 << RNG_JPMM;
const RNG_IVAR: i32 = 0x3FFF_FFFF;
const RNG_JPMASK: i32 = 123_459_876;
const RNG_WARMUP_SHFT: usize = 64;
const RNG_WARMUP_LFG: usize = 999;

// ---------------------------------------------------------------------------
// Validated McicaConstants
// ---------------------------------------------------------------------------

/// Validated runtime constants for OpenIFS CY50R1 McICA stochastic cloud generation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct McicaConstants {
    /// Minimum cloud fraction threshold (`CUT`, default `0.001`).
    pub cut: f64,
    /// Meters-to-kilometers factor (`M2KM`, default `1e-3`).
    pub m2km: f64,
    /// Small-planet gravity scaling (`RPLRG`, default `1.0`).
    pub rplrg: f64,
    /// Longitude seeding multiplier (`9000.0`).
    pub seed_lon_scale: f64,
    /// Latitude seeding multiplier (`100.0`).
    pub seed_lat_scale: f64,
    /// Relative standard deviation slope (`40.0`).
    pub sigma_scale: f64,
    /// Relative standard deviation offset (`3.0`).
    pub sigma_offset: f64,
    /// Run initial date `YYYYMMDD` (`NINDAT`, default `20200101`).
    pub nindat: i32,
    /// Run initial time in seconds (`NSSSSS`, default `0`).
    pub nsssss: i32,
    /// Model timestep index (`NSTEP`, default `0`).
    pub nstep: i32,
    /// Model timestep length \[s\] (`TSTEP`, default `1800.0`).
    pub tstep: f64,
}

const DEFAULT_MCICA_CONSTANTS: McicaConstants = McicaConstants {
    cut: DEFAULT_MCICA_CUT,
    m2km: DEFAULT_MCICA_M2KM,
    rplrg: DEFAULT_MCICA_RPLRG,
    seed_lon_scale: DEFAULT_MCICA_SEED_LON_SCALE,
    seed_lat_scale: DEFAULT_MCICA_SEED_LAT_SCALE,
    sigma_scale: DEFAULT_MCICA_SIGMA_SCALE,
    sigma_offset: DEFAULT_MCICA_SIGMA_OFFSET,
    nindat: DEFAULT_MCICA_NINDAT,
    nsssss: DEFAULT_MCICA_NSSSSS,
    nstep: DEFAULT_MCICA_NSTEP,
    tstep: DEFAULT_MCICA_TSTEP,
};

impl Default for McicaConstants {
    #[inline]
    fn default() -> Self {
        DEFAULT_MCICA_CONSTANTS
    }
}

fn validate_nindat(nindat: i32) -> Result<()> {
    let year = nindat / 10000;
    let day = nindat % 100;
    let month = ((nindat - day) / 100) % 100;
    if year < 1 || !(1..=12).contains(&month) || !(1..=31).contains(&day) {
        return Err(FullposError::InvalidArgument(format!(
            "McicaConstants.nindat must encode valid YYYYMMDD date, got {nindat}"
        )));
    }
    Ok(())
}

impl McicaConstants {
    /// Validate that all McICA constants are finite and within physical/integer bounds.
    pub fn validate(&self) -> Result<()> {
        if !self.cut.is_finite() || self.cut < 0.0 || self.cut >= 1.0 {
            return Err(FullposError::InvalidArgument(format!(
                "McicaConstants.cut must be finite and in [0, 1), got {}",
                self.cut
            )));
        }
        for (name, val) in [
            ("m2km", self.m2km),
            ("rplrg", self.rplrg),
            ("sigma_scale", self.sigma_scale),
        ] {
            check_pos("McicaConstants", name, val)?;
        }
        for (name, val) in [
            ("seed_lon_scale", self.seed_lon_scale),
            ("seed_lat_scale", self.seed_lat_scale),
            ("sigma_offset", self.sigma_offset),
        ] {
            check_finite("McicaConstants", name, val)?;
        }
        check_nonneg("McicaConstants", "tstep", self.tstep)?;
        validate_nindat(self.nindat)?;
        if self.nsssss < 0 {
            return Err(FullposError::InvalidArgument(format!(
                "McicaConstants.nsssss must be non-negative, got {}",
                self.nsssss
            )));
        }
        if self.nstep < 0 {
            return Err(FullposError::InvalidArgument(format!(
                "McicaConstants.nstep must be non-negative, got {}",
                self.nstep
            )));
        }
        let itim_f = (self.nstep as f64) * self.tstep / 60.0;
        if !itim_f.is_finite() || itim_f.abs() > 2.0e9 {
            return Err(FullposError::InvalidArgument(format!(
                "McicaConstants nstep * tstep / 60 out of i32 range: {itim_f}"
            )));
        }
        Ok(())
    }

    /// Return `true` when every field equals the OpenIFS CY50R1 default bit-for-bit.
    #[inline]
    pub fn is_default(&self) -> bool {
        *self == DEFAULT_MCICA_CONSTANTS
    }
}

// ---------------------------------------------------------------------------
// OpenIFS `SETRAN` & `RANDOM_NUMBERS_MIX` bit-for-bit Rust translation
// ---------------------------------------------------------------------------

#[inline(always)]
fn fortran_sign_one(x: i32) -> i32 {
    if x >= 0 {
        1
    } else {
        -1
    }
}

/// Exact Fortran `FRACTION(X)` for IEEE-754 `f64` (`[0.5, 1.0)` significand, `0.0` for zero).
#[inline]
fn fortran_fraction_f64(x: f64) -> f64 {
    if x == 0.0 {
        return x;
    }
    if !x.is_finite() {
        return f64::NAN;
    }
    let bits = x.to_bits();
    let exp = (bits >> 52) & 0x7FF;
    let norm_bits = if exp == 0 {
        let scaled = x * ((1_u64 << 54) as f64);
        scaled.to_bits()
    } else {
        bits
    };
    f64::from_bits((norm_bits & 0x800F_FFFF_FFFF_FFFF) | 0x3FE0_0000_0000_0000)
}

/// Compute OpenIFS `RJUDAT` (`fcttim.func.h`) Julian day for `(year, month, day)`.
#[inline]
fn fcttim_rjudat(kgrdat: i32) -> f64 {
    let kdd = kgrdat % 100;
    let kmm = ((kgrdat - kdd) / 100) % 100;
    let kaaaa = kgrdat / 10000;
    let sgn = fortran_sign_one(kmm - 3);
    let nzzaa = kaaaa - ((1 - sgn) / 2);
    let nzzmm = kmm + 6 * (1 - sgn);
    let jdays = 2 - nzzaa / 100
        + (nzzaa / 100) / 4
        + (365.25_f64 * (nzzaa as f64)).trunc() as i32
        + (30.601_f64 * ((nzzmm + 1) as f64)).trunc() as i32
        + kdd;
    1_720_994.5_f64 + (jdays as f64)
}

/// Compute OpenIFS `SETRAN` (`ifs-source/openifs/var/setran.F90`) integer seed bit-for-bit.
pub fn setran_seed(
    kconseed: i32,
    nindat: i32,
    nsssss: i32,
    nstep: i32,
    tstep: f64,
    reseeding: bool,
    rtimst_abs: Option<f64>,
) -> Result<i32> {
    validate_nindat(nindat)?;
    if nsssss < 0 {
        return Err(FullposError::InvalidArgument(format!(
            "setran_seed: nsssss must be non-negative, got {nsssss}"
        )));
    }
    check_nonneg("setran_seed", "tstep", tstep)?;
    if let Some(rtimst) = rtimst_abs {
        check_finite("setran_seed", "rtimst_abs", rtimst)?;
    }

    let zirr1 = 0.5_f64 * (5.0_f64.sqrt() - 1.0_f64);
    let mut ztim = if let Some(rtimst) = rtimst_abs {
        rtimst + (nstep as f64) * tstep - 1_720_994.5_f64 - 2_581_470.3_f64 * (kconseed as f64)
    } else {
        let mut base = fcttim_rjudat(nindat) - 1_720_994.5_f64 + (nsssss as f64) / RDAY
            - 2_581_470.3_f64 * (kconseed as f64);
        if reseeding {
            let zirr2 = 0.5_f64 * (20.0_f64.sqrt() - 3.0_f64);
            base += (nstep as f64) * zirr2;
        }
        base
    };

    ztim = fortran_fraction_f64(zirr1 * ztim.abs());

    let mut zs = 0.0_f64;
    let mut zt = ztim;
    let idigits = f64::MANTISSA_DIGITS;
    for _ in 0..idigits {
        zt *= 2.0_f64;
        let is_bit = zt.trunc() as i32;
        zt -= is_bit as f64;
        zs = (zs + (is_bit as f64)) / 2.0_f64;
    }

    let iscale = (i32::MAX - 100_000_000) / 2;
    let iseed = 1 + 2 * (((iscale as f64) * zs).trunc() as i32);
    Ok(iseed)
}

/// Compute OpenIFS `SETRAN` seed using parameters from [`McicaConstants`].
#[inline]
pub fn setran_seed_with_constants(
    kconseed: i32,
    constants: &McicaConstants,
    reseeding: bool,
    rtimst_abs: Option<f64>,
) -> Result<i32> {
    constants.validate()?;
    setran_seed(
        kconseed,
        constants.nindat,
        constants.nsssss,
        constants.nstep,
        constants.tstep,
        reseeding,
        rtimst_abs,
    )
}

/// Portable OpenIFS CY50R1 `RANDOM_NUMBERS_MIX::RANDOMNUMBERSTREAM` lagged-Fibonacci RNG.
#[derive(Debug, Clone, PartialEq)]
pub struct EcRandomStream {
    iused: usize,
    ix: [i32; RNG_JPQ],
    zrm: f64,
}

impl EcRandomStream {
    /// Initialize a lagged-Fibonacci stream from integer seed `kseed` (`INITIALIZE_RANDOM_NUMBERS`).
    pub fn new(kseed: i32) -> Self {
        let mut idum = (kseed ^ RNG_JPMASK).wrapping_abs();
        if idum == 0 {
            idum = RNG_JPMASK;
        }
        let mut u = idum as u32;
        for _ in 0..RNG_WARMUP_SHFT {
            if (u & 0x8000_0000) != 0 {
                u = ((u ^ 87) << 1) | 1;
            } else {
                u <<= 1;
            }
        }

        let mut ix = [0_i32; RNG_JPQ];
        // IX(2) = ISHFT(IBITS(IDUM, 0, JPMM-1), 1)
        ix[1] = ((u & 0x1FFF_FFFF) << 1) as i32;
        // IX(JPQ) = IBITS(IDUM, JPMM-1, BIT_SIZE(IDUM)+1-JPMM)
        ix[RNG_JPQ - 1] = ((u >> (RNG_JPMM - 1)) & 0x7) as i32;

        for jbit in 1..RNG_JPMM {
            for slot in ix.iter_mut().take(RNG_JPQ - 1).skip(2) {
                if (u & 0x8000_0000) != 0 {
                    u = ((u ^ 87) << 1) | 1;
                    *slot |= 1_i32 << jbit;
                } else {
                    u <<= 1;
                }
            }
        }
        ix[RNG_JPQ - RNG_JPS - 1] |= 1;

        let mut stream = Self {
            iused: RNG_JPQ,
            ix,
            zrm: 1.0_f64 / (RNG_JPM as f64),
        };
        let mut warmup = [0.0_f64; RNG_WARMUP_LFG];
        stream.uniform_distribution(&mut warmup);
        stream
    }

    /// Seed and initialize a stream directly via [`setran_seed_with_constants`].
    pub fn from_setran(kconseed: i32, constants: &McicaConstants) -> Result<Self> {
        let seed = setran_seed_with_constants(kconseed, constants, false, None)?;
        Ok(Self::new(seed))
    }

    /// Fill `out` with uniformly distributed `f64` values in `[0.0, 1.0)` (`UNIFORM_DISTRIBUTION`).
    pub fn uniform_distribution(&mut self, out: &mut [f64]) {
        let n = out.len();
        if n == 0 {
            return;
        }
        let avail = (RNG_JPQ - self.iused).min(n);
        for (dst, &src) in out[..avail]
            .iter_mut()
            .zip(&self.ix[self.iused..self.iused + avail])
        {
            *dst = (src as f64) * self.zrm;
        }
        self.iused += avail;
        let mut ifilled = avail;
        if ifilled == n {
            return;
        }

        while ifilled < n {
            for jj in 0..RNG_JPP {
                self.ix[jj] = self.ix[jj].wrapping_add(self.ix[jj + RNG_JPQ - RNG_JPP]) & RNG_IVAR;
            }
            for jj in RNG_JPP..RNG_JPQ {
                self.ix[jj] = self.ix[jj].wrapping_add(self.ix[jj - RNG_JPP]) & RNG_IVAR;
            }
            let take = (n - ifilled).min(RNG_JPQ);
            for (dst, &src) in out[ifilled..ifilled + take]
                .iter_mut()
                .zip(&self.ix[..take])
            {
                *dst = (src as f64) * self.zrm;
            }
            self.iused = take;
            ifilled += take;
        }
    }
}

/// Fill `out` with uniform `[0.0, 1.0)` values from `stream` (`RANDOM_NUMBERS_MIX::UNIFORM_DISTRIBUTION`).
#[inline]
pub fn uniform_distribution(stream: &mut EcRandomStream, out: &mut [f64]) {
    stream.uniform_distribution(out);
}

// ---------------------------------------------------------------------------
// On-demand Raisanen-Barker Gamma-PDF quantile table (`McicaXcwTable`)
// ---------------------------------------------------------------------------

/// Lookup table `XCW(nmci1, nmci2)` of normalized cloud condensate ratios `cw = q_c / mean(q_c)`
/// in row-major `(nmci1, nmci2)` order.
#[derive(Debug, Clone, PartialEq)]
pub struct McicaXcwTable {
    /// Number of cumulative probability quantiles (`NMCI1`, >= 2).
    pub nmci1: usize,
    /// Number of normalized standard-deviation grid points (`NMCI2`, >= 2).
    pub nmci2: usize,
    /// Flattened row-major `(nmci1, nmci2)` condensate ratio values.
    pub data: Vec<f64>,
}

impl McicaXcwTable {
    /// Construct and validate a row-major `(nmci1, nmci2)` `XCW` table.
    pub fn new(nmci1: usize, nmci2: usize, data: Vec<f64>) -> Result<Self> {
        let table = Self { nmci1, nmci2, data };
        table.validate()?;
        Ok(table)
    }

    /// Construct and validate a `McicaXcwTable` from Fortran column-major `XCW(nmci1, nmci2)`.
    pub fn from_fortran_col_major(nmci1: usize, nmci2: usize, col_major: &[f64]) -> Result<Self> {
        let expected = validate_xcw_dims(nmci1, nmci2)?;
        if col_major.len() != expected {
            return Err(FullposError::dim_mismatch(
                format!("xcw length {expected}"),
                format!("xcw length {}", col_major.len()),
            ));
        }
        let mut data = vec![0.0_f64; expected];
        for i1 in 0..nmci1 {
            for i2 in 0..nmci2 {
                data[i1 * nmci2 + i2] = col_major[i2 * nmci1 + i1];
            }
        }
        Self::new(nmci1, nmci2, data)
    }

    /// Validate table dimensions and confirm all entries are finite and non-negative.
    pub fn validate(&self) -> Result<()> {
        let expected = validate_xcw_dims(self.nmci1, self.nmci2)?;
        if self.data.len() != expected {
            return Err(FullposError::dim_mismatch(
                format!("McicaXcwTable.data length {expected}"),
                format!("McicaXcwTable.data length {}", self.data.len()),
            ));
        }
        for (idx, &v) in self.data.iter().enumerate() {
            if !v.is_finite() || v < 0.0 {
                return Err(FullposError::InvalidArgument(format!(
                    "McicaXcwTable.data[{idx}] must be finite and non-negative, got {v}"
                )));
            }
        }
        Ok(())
    }
}

fn validate_xcw_dims(nmci1: usize, nmci2: usize) -> Result<usize> {
    if nmci1 < 2 || nmci2 < 2 {
        return Err(FullposError::InvalidArgument(format!(
            "McicaXcwTable dimensions must be >= 2, got ({nmci1}, {nmci2})"
        )));
    }
    nmci1.checked_mul(nmci2).ok_or_else(|| {
        FullposError::InvalidArgument(format!(
            "McicaXcwTable dimensions ({nmci1}, {nmci2}) overflow usize"
        ))
    })
}

/// Lanczos `ln(Gamma(z))` for `z > 0` (`g = 7`, 9-term double-precision coefficients).
fn ln_gamma_pos(z: f64) -> f64 {
    const COEFFS: [f64; 9] = [
        0.999_999_999_999_809_9,
        676.520_368_121_885_1,
        -1_259.139_216_722_402_8,
        771.323_428_777_653_1,
        -176.615_029_162_140_6,
        12.507_343_278_686_905,
        -0.138_571_095_265_720_12,
        9.984_369_578_019_572e-6,
        1.505_632_735_149_311_6e-7,
    ];
    if z < 0.5 {
        return ln_gamma_pos(z + 1.0) - z.ln();
    }
    let zm1 = z - 1.0;
    let mut x = COEFFS[0];
    for (idx, &c) in COEFFS.iter().enumerate().skip(1) {
        x += c / (zm1 + (idx as f64));
    }
    let t = zm1 + 7.5;
    0.5 * (2.0 * core::f64::consts::PI).ln() + (zm1 + 0.5) * t.ln() - t + x.ln()
}

/// Regularized lower and upper incomplete gamma `(P(a, x), Q(a, x))` for `a > 0, x >= 0`.
fn incomplete_gamma_pq(a: f64, x: f64, log_gamma_a: f64) -> (f64, f64) {
    if x <= 0.0 {
        return (0.0, 1.0);
    }
    let log_pref = -x + a * x.ln() - log_gamma_a;
    if x < a + 1.0 {
        let mut ap = a;
        let mut sum = 1.0 / a;
        let mut del = sum;
        for _ in 0..2000 {
            ap += 1.0;
            del *= x / ap;
            sum += del;
            if del.abs() <= sum.abs() * 1.0e-15 {
                break;
            }
        }
        let p = clamp_nan(sum * log_pref.exp(), 0.0, 1.0);
        (p, 1.0 - p)
    } else {
        const FPMIN: f64 = 1.0e-300;
        let mut b = x + 1.0 - a;
        let mut c = 1.0 / FPMIN;
        let mut d = 1.0 / b;
        let mut h = d;
        for i in 1..=2000 {
            let fi = i as f64;
            let an = -fi * (fi - a);
            b += 2.0;
            d = an * d + b;
            if d.abs() < FPMIN {
                d = FPMIN;
            }
            c = b + an / c;
            if c.abs() < FPMIN {
                c = FPMIN;
            }
            d = 1.0 / d;
            let del = d * c;
            h *= del;
            if (del - 1.0).abs() <= 1.0e-15 {
                break;
            }
        }
        let q = clamp_nan(log_pref.exp() * h, 0.0, 1.0);
        (1.0 - q, q)
    }
}

/// Standard normal inverse CDF rational approximation for Wilson-Hilferty initial guesses.
fn norm_ppf(p: f64) -> f64 {
    let q = if p < 0.5 { p } else { 1.0 - p };
    let t = (-2.0 * q.ln()).sqrt();
    let num = ((0.010_328 * t + 0.802_853) * t + 2.515_517) * t;
    let den = ((0.001_308 * t + 0.189_269) * t + 1.432_788) * t + 1.0;
    let z = t - num / den;
    if p < 0.5 {
        -z
    } else {
        z
    }
}

fn gamma_quantile_u_guess(p: f64, a: f64, log_gamma_a: f64) -> f64 {
    if a >= 1.0 {
        let z = norm_ppf(p);
        let d = 1.0 / (9.0 * a);
        let w = clamp_min_nan(1.0 - d + z * d.sqrt(), 1.0e-4);
        (a * w * w * w).ln()
    } else {
        let log_ga1 = log_gamma_a + a.ln();
        let u_small = (p.ln() + log_ga1) / a;
        if p < 0.45 && u_small < -0.5 {
            u_small
        } else {
            clamp_min_nan(1.0 - (1.0 - p).ln(), 1.0e-6).ln()
        }
    }
}

/// Invert `P(a, x) = p` in `u = ln(x)` with safeguarded Newton-bisection.
fn standard_gamma_quantile(p: f64, a: f64, log_gamma_a: f64, u_hint: Option<f64>) -> (f64, f64) {
    let mut u = match u_hint {
        Some(prev) => max_nan(prev, gamma_quantile_u_guess(p, a, log_gamma_a)),
        None => gamma_quantile_u_guess(p, a, log_gamma_a),
    };

    let eval_err = |u_val: f64| -> (f64, f64) {
        let x = u_val.exp();
        let (pv, qv) = incomplete_gamma_pq(a, x, log_gamma_a);
        let err = if p <= 0.5 { pv - p } else { (1.0 - p) - qv };
        (err, x)
    };

    let mut u_lo = u_hint.unwrap_or(u);
    let mut step = 1.0_f64;
    while eval_err(u_lo).0 > 0.0 && u_lo > -700.0 {
        u_lo -= step;
        step *= 2.0;
    }

    let mut u_hi = max_nan(u, u_lo);
    step = 1.0_f64;
    while eval_err(u_hi).0 < 0.0 && u_hi < 64.0 {
        u_hi += step;
        step *= 2.0;
    }

    u = clamp_nan(u, u_lo, u_hi);
    if u == u_lo || u == u_hi {
        u = 0.5 * (u_lo + u_hi);
    }

    let scale_tol = 1.0e-14 * min_nan(p, 1.0 - p);
    for _ in 0..64 {
        let (err, x) = eval_err(u);
        if err < 0.0 {
            u_lo = u;
        } else {
            u_hi = u;
        }
        if err.abs() <= scale_tol || (u_hi - u_lo) <= 1.0e-13 * (1.0 + u.abs()) {
            return (x, u);
        }
        let dp_du = (a * u - x - log_gamma_a).exp();
        let next_u = if dp_du > 1.0e-300 {
            let cand = u - err / dp_du;
            if cand > u_lo && cand < u_hi {
                cand
            } else {
                0.5 * (u_lo + u_hi)
            }
        } else {
            0.5 * (u_lo + u_hi)
        };
        if (next_u - u).abs() <= 1.0e-14 * (1.0 + u.abs()) {
            return (next_u.exp(), next_u);
        }
        u = next_u;
    }
    (u.exp(), u)
}

/// Tabulate the Raisanen-Barker Gamma-PDF quantile array `XCW(nmci1, nmci2)` on demand
/// using custom [`McicaConstants`] (`sigma(ind2) = (ind2 + sigma_offset) / sigma_scale` for `ind2 = 1..=nmci2`).
pub fn tabulate_mcica_xcw_with_constants(
    nmci1: usize,
    nmci2: usize,
    constants: &McicaConstants,
) -> Result<McicaXcwTable> {
    constants.validate()?;
    let total = validate_xcw_dims(nmci1, nmci2)?;
    let min_sigma = (1.0_f64 + constants.sigma_offset) / constants.sigma_scale;
    let max_sigma = ((nmci2 as f64) + constants.sigma_offset) / constants.sigma_scale;
    if !min_sigma.is_finite() || !max_sigma.is_finite() || min_sigma <= 0.0 || max_sigma <= 0.0 {
        return Err(FullposError::InvalidArgument(format!(
            "tabulate_mcica_xcw_with_constants: invalid derived sigma bounds ({min_sigma}, {max_sigma})"
        )));
    }

    let mut data = vec![0.0_f64; total];
    let inv_n1 = 1.0_f64 / (nmci1 as f64);
    for i2 in 0..nmci2 {
        let ind2 = (i2 + 1) as f64;
        let sigma = (ind2 + constants.sigma_offset) / constants.sigma_scale;
        let nu = 1.0_f64 / (sigma * sigma);
        let log_gamma_nu = ln_gamma_pos(nu);
        let mut u_hint: Option<f64> = None;
        for i1 in 0..nmci1 {
            let p = ((i1 as f64) + 0.5_f64) * inv_n1;
            let (q_std, u_sol) = standard_gamma_quantile(p, nu, log_gamma_nu, u_hint);
            u_hint = Some(u_sol);
            data[i1 * nmci2 + i2] = q_std / nu;
        }
    }
    McicaXcwTable::new(nmci1, nmci2, data)
}

/// Tabulate the Raisanen-Barker Gamma-PDF quantile array `XCW(nmci1, nmci2)` on demand.
///
/// Matches the OpenIFS `MCICA_CLD_GENERATOR` `sigma` index mapping
/// `ZRIND2 = sigma_scale * PSIGMA_QCW - sigma_offset` using default [`McicaConstants`]
/// and unit-mean Gamma distribution `Gamma(nu, 1/nu)` with `nu = 1 / sigma^2` at midpoint
/// cumulative probabilities `y_i = (i + 0.5) / nmci1`.
pub fn tabulate_mcica_xcw(nmci1: usize, nmci2: usize) -> Result<McicaXcwTable> {
    tabulate_mcica_xcw_with_constants(nmci1, nmci2, &DEFAULT_MCICA_CONSTANTS)
}

fn default_xcw_table() -> Result<&'static McicaXcwTable> {
    static DEFAULT_XCW_TABLE: std::sync::OnceLock<McicaXcwTable> = std::sync::OnceLock::new();
    if let Some(tbl) = DEFAULT_XCW_TABLE.get() {
        return Ok(tbl);
    }
    let tbl = tabulate_mcica_xcw_with_constants(
        DEFAULT_MCICA_NMCI1,
        DEFAULT_MCICA_NMCI2,
        &DEFAULT_MCICA_CONSTANTS,
    )?;
    let _ = DEFAULT_XCW_TABLE.set(tbl);
    DEFAULT_XCW_TABLE.get().ok_or_else(|| {
        FullposError::InvalidArgument("default McICA XCW table initialization failed".to_string())
    })
}

// ---------------------------------------------------------------------------
// McicaBatch<T> & column-tiled non-generic f64 inner core
// ---------------------------------------------------------------------------

/// Output container for McICA stochastic cloud subcolumns (`MCICA_CLD_GENERATOR` / `MCICA_CLD_GEN`).
///
/// Subcolumn arrays are flattened in row-major `(nx_loc, nlev, ncol)` order (`[ii * nlev * ncol + k * ncol + j]`),
/// so each `(k, j)` slice matches contiguous column tiling.
#[derive(Debug, Clone, PartialEq)]
pub struct McicaBatch<T: FullposFloat> {
    /// Number of cloudy subcolumns generated per column (`KNCLDY`, shape `(ncol,)`).
    pub kncldy: Vec<i32>,
    /// Subcolumn liquid water mixing ratio (`PLIQWCIN_S`, shape `(nx_loc, nlev, ncol)`).
    /// Units: `[g m-3]` from `diagnose_mcica_generator_batch*`, `[kg kg-1]` from `diagnose_mcica_clouds_batch*`.
    pub pliqwcin_s: Vec<T>,
    /// Subcolumn ice water mixing ratio (`PICEWCIN_S`, shape `(nx_loc, nlev, ncol)`).
    /// Units: `[g m-3]` from `diagnose_mcica_generator_batch*`, `[kg kg-1]` from `diagnose_mcica_clouds_batch*`.
    pub picewcin_s: Vec<T>,
    /// Subcolumn snow water mixing ratio (`PSNOWCIN_S`, shape `(nx_loc, nlev, ncol)`).
    /// Units: `[g m-3]` from `diagnose_mcica_generator_batch*`, `[kg kg-1]` from `diagnose_mcica_clouds_batch*`.
    pub psnowcin_s: Vec<T>,
}

struct ColScratch {
    zm: Vec<f64>,
    cf: Vec<f64>,
    qlw: Vec<f64>,
    qiw: Vec<f64>,
    qsw: Vec<f64>,
    rlc_cf: Vec<f64>,
    rlc_cw: Vec<f64>,
    sigma: Vec<f64>,
    i2: Vec<usize>,
    zrind2: Vec<f64>,
    zalpha: Vec<f64>,
    zrcorr: Vec<f64>,
    zzx: Vec<f64>,
    zzy: Vec<f64>,
    zzx1: Vec<f64>,
    zzy1: Vec<f64>,
    zzx2: Vec<f64>,
    zzy2: Vec<f64>,
}

impl ColScratch {
    fn new(nlev: usize) -> Self {
        Self {
            zm: vec![0.0; nlev],
            cf: vec![0.0; nlev],
            qlw: vec![0.0; nlev],
            qiw: vec![0.0; nlev],
            qsw: vec![0.0; nlev],
            rlc_cf: vec![0.0; nlev],
            rlc_cw: vec![0.0; nlev],
            sigma: vec![0.0; nlev],
            i2: vec![0; nlev],
            zrind2: vec![0.0; nlev],
            zalpha: vec![0.0; nlev],
            zrcorr: vec![0.0; nlev],
            zzx: vec![0.0; nlev],
            zzy: vec![0.0; nlev],
            zzx1: vec![0.0; nlev],
            zzy1: vec![0.0; nlev],
            zzx2: vec![0.0; nlev],
            zzy2: vec![0.0; nlev],
        }
    }
}

struct McicaColParams<'a> {
    nlev: usize,
    nx_loc: usize,
    ldmaxran: bool,
    iday: i32,
    itim: i32,
    c: &'a McicaConstants,
    xcw: Option<&'a McicaXcwTable>,
}

struct McicaTile<'a, T> {
    kncldy: &'a mut [i32],
    liq: ColTileMut<'a, T>,
    ice: ColTileMut<'a, T>,
    snw: ColTileMut<'a, T>,
}

#[inline]
fn fill_column_nan<T: FullposFloat>(
    lj: usize,
    nlev: usize,
    nx_loc: usize,
    tile: &mut McicaTile<'_, T>,
) {
    let nan_val = T::from_f64(f64::NAN);
    tile.kncldy[lj] = 0;
    for ii in 0..nx_loc {
        let sub_row = ii * nlev;
        for k in 0..nlev {
            let row = sub_row + k;
            tile.liq.set_local(row, lj, nan_val);
            tile.ice.set_local(row, lj, nan_val);
            tile.snw.set_local(row, lj, nan_val);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn run_mcica_subcolumns<const LDMAXRAN: bool, const LDPPH: bool, T: FullposFloat>(
    lj: usize,
    nlev: usize,
    nx_loc: usize,
    i_top: usize,
    i_base: usize,
    rng: &mut EcRandomStream,
    scratch: &mut ColScratch,
    tbl_data: &[f64],
    tbl_nmci1: usize,
    tbl_nmci2: usize,
    tile: &mut McicaTile<'_, T>,
) -> i32 {
    let mut i_loc: i32 = 1;
    let max_ind1_f = if !LDPPH {
        tbl_nmci1.saturating_sub(1) as f64
    } else {
        0.0
    };

    for ii in 0..nx_loc {
        rng.uniform_distribution(&mut scratch.zzx[..nlev]);
        rng.uniform_distribution(&mut scratch.zzy[..nlev]);
        rng.uniform_distribution(&mut scratch.zzx1[..nlev]);
        rng.uniform_distribution(&mut scratch.zzy1[..nlev]);
        rng.uniform_distribution(&mut scratch.zzx2[..nlev]);
        rng.uniform_distribution(&mut scratch.zzy2[..nlev]);

        let mut zx = 0.0_f64;
        let mut zy = 0.0_f64;
        let mut ll_cld = false;
        let sub_row = ii * nlev;

        for k in i_top..=i_base {
            if k == i_top {
                zx = scratch.zzx[k];
                zy = scratch.zzy[k];
            }
            let zx1 = scratch.zzx1[k];
            let zy1 = scratch.zzy1[k];
            let zx2 = scratch.zzx2[k];
            let zy2 = scratch.zzy2[k];

            // Safe guard at k == 0 when i_top == 0: no upper layer k - 1 exists above model top.
            if k > 0 {
                if LDMAXRAN {
                    let cf_above = scratch.cf[k - 1];
                    if zx < 1.0 - cf_above {
                        zx = zx1 * (1.0 - cf_above);
                        zy = zy1;
                    }
                } else {
                    if zx1 > scratch.zalpha[k - 1] {
                        zx = zx2;
                    }
                    if zy1 > scratch.zrcorr[k - 1] {
                        zy = zy2;
                    }
                }
            }

            let cf_k = scratch.cf[k];
            if zx > 1.0 - cf_k {
                let zcw = if LDPPH {
                    1.0
                } else {
                    let zrind1_raw = zy * max_ind1_f + 1.0;
                    let ind1 = clamp_nan(zrind1_raw.trunc(), 1.0, max_ind1_f) as usize;
                    let zrind1 = zrind1_raw - (ind1 as f64);

                    let i1 = ind1 - 1;
                    let i2 = scratch.i2[k];
                    let zrind2 = scratch.zrind2[k];
                    let row0 = i1 * tbl_nmci2 + i2;
                    let row1 = row0 + tbl_nmci2;
                    let w00 = tbl_data[row0];
                    let w01 = tbl_data[row0 + 1];
                    let w10 = tbl_data[row1];
                    let w11 = tbl_data[row1 + 1];

                    (1.0 - zrind1) * (1.0 - zrind2) * w00
                        + (1.0 - zrind1) * zrind2 * w01
                        + zrind1 * (1.0 - zrind2) * w10
                        + zrind1 * zrind2 * w11
                };

                let liq_val = zcw * scratch.qlw[k];
                let ice_val = zcw * scratch.qiw[k];
                let snw_val = zcw * scratch.qsw[k];

                let row = sub_row + k;
                tile.liq.set_local(row, lj, T::from_f64(liq_val));
                tile.ice.set_local(row, lj, T::from_f64(ice_val));
                tile.snw.set_local(row, lj, T::from_f64(snw_val));
                ll_cld = true;
            }
        }

        if ll_cld {
            i_loc += 1;
        }
    }

    i_loc - 1
}

#[allow(clippy::too_many_arguments)]
fn mcica_column_core<T: FullposFloat>(
    lj: usize,
    lat: f64,
    lon: f64,
    has_nonfinite_input: bool,
    scratch: &mut ColScratch,
    params: &McicaColParams<'_>,
    tile: &mut McicaTile<'_, T>,
) {
    let nlev = params.nlev;
    let nx_loc = params.nx_loc;
    let c = params.c;

    if has_nonfinite_input || !lat.is_finite() || !lon.is_finite() {
        fill_column_nan(lj, nlev, nx_loc, tile);
        return;
    }

    let seed_coord = lon * c.seed_lon_scale + lat * c.seed_lat_scale;
    if !seed_coord.is_finite() || seed_coord.abs() > 2.0e9 {
        fill_column_nan(lj, nlev, nx_loc, tile);
        return;
    }

    let mut top_opt: Option<usize> = None;
    let mut base_opt: Option<usize> = None;
    for k in 0..nlev {
        if scratch.cf[k] > c.cut {
            if top_opt.is_none() {
                top_opt = Some(k);
            }
            base_opt = Some(k);
        }
    }

    let (Some(i_top), Some(i_base)) = (top_opt, base_opt) else {
        tile.kncldy[lj] = 0;
        return;
    };

    if !params.ldmaxran {
        scratch.zalpha[..nlev].fill(0.0);
        scratch.zrcorr[..nlev].fill(0.0);
        for k in i_top..i_base {
            scratch.zalpha[k] = if scratch.rlc_cf[k] > 0.0 {
                fast_exp_f64(-(scratch.zm[k] / scratch.rlc_cf[k]))
            } else {
                0.0
            };
            scratch.zrcorr[k] = if scratch.rlc_cw[k] > 0.0 {
                fast_exp_f64(-(scratch.zm[k] / scratch.rlc_cw[k]))
            } else {
                0.0
            };
        }
    }

    if let Some(tbl) = params.xcw {
        let max_ind2_f = (tbl.nmci2 - 1) as f64;
        for k in i_top..=i_base {
            let zrind2_raw = c.sigma_scale * scratch.sigma[k] - c.sigma_offset;
            let ind2 = clamp_nan(zrind2_raw.trunc(), 1.0, max_ind2_f) as usize;
            scratch.i2[k] = ind2 - 1;
            scratch.zrind2[k] = zrind2_raw - (ind2 as f64);
        }
    }

    let kconseed = (seed_coord.round() as i32)
        .wrapping_add(params.itim)
        .wrapping_add(params.iday);
    let seed = match setran_seed_with_constants(kconseed, c, false, None) {
        Ok(s) => s,
        Err(_) => {
            fill_column_nan(lj, nlev, nx_loc, tile);
            return;
        }
    };
    let mut rng = EcRandomStream::new(seed);

    let kncldy_val = match (params.ldmaxran, params.xcw) {
        (true, None) => run_mcica_subcolumns::<true, true, T>(
            lj,
            nlev,
            nx_loc,
            i_top,
            i_base,
            &mut rng,
            scratch,
            &[],
            0,
            0,
            tile,
        ),
        (true, Some(tbl)) => run_mcica_subcolumns::<true, false, T>(
            lj, nlev, nx_loc, i_top, i_base, &mut rng, scratch, &tbl.data, tbl.nmci1, tbl.nmci2,
            tile,
        ),
        (false, None) => run_mcica_subcolumns::<false, true, T>(
            lj,
            nlev,
            nx_loc,
            i_top,
            i_base,
            &mut rng,
            scratch,
            &[],
            0,
            0,
            tile,
        ),
        (false, Some(tbl)) => run_mcica_subcolumns::<false, false, T>(
            lj, nlev, nx_loc, i_top, i_base, &mut rng, scratch, &tbl.data, tbl.nmci1, tbl.nmci2,
            tile,
        ),
    };

    tile.kncldy[lj] = kncldy_val;
}

enum McicaInputMode<'a, T> {
    Generator {
        pzf: &'a [T],
        pavg_qlw: &'a [T],
        pavg_qiw: &'a [T],
        pavg_qsw: &'a [T],
    },
    Clouds {
        pliqwcin: &'a [T],
        picewcin: &'a [T],
        psnowcin: &'a [T],
        pt: &'a [T],
        pap: &'a [T],
        rd: f64,
        zrog: f64,
    },
}

#[allow(clippy::too_many_arguments)]
fn run_mcica_tiled<T: FullposFloat>(
    caller: &str,
    mode: McicaInputMode<'_, T>,
    cf: &[T],
    pglat: &[T],
    pglon: &[T],
    prlc_cf: &[T],
    prlc_cw: &[T],
    psigma_qcw: &[T],
    nlev: usize,
    ncol: usize,
    nx_loc: usize,
    ldpph: bool,
    ldmaxran: bool,
    xcw_table: Option<&McicaXcwTable>,
    constants: Option<&McicaConstants>,
) -> Result<McicaBatch<T>> {
    verify_nlev_min(caller, nlev, 1)?;
    let expected_2d = nlev.checked_mul(ncol).ok_or_else(|| {
        FullposError::InvalidArgument(format!("{caller}: nlev * ncol overflow ({nlev} * {ncol})"))
    })?;
    let expected_3d = nx_loc.checked_mul(expected_2d).ok_or_else(|| {
        FullposError::InvalidArgument(format!(
            "{caller}: nx_loc * nlev * ncol overflow ({nx_loc} * {nlev} * {ncol})"
        ))
    })?;

    verify_all_lens(
        &[
            ("cloud_fraction", cf),
            ("prlc_cf", prlc_cf),
            ("prlc_cw", prlc_cw),
            ("psigma_qcw", psigma_qcw),
        ],
        expected_2d,
    )?;
    match &mode {
        McicaInputMode::Generator {
            pzf,
            pavg_qlw,
            pavg_qiw,
            pavg_qsw,
        } => {
            verify_all_lens(
                &[
                    ("pzf", pzf),
                    ("pavg_qlw", pavg_qlw),
                    ("pavg_qiw", pavg_qiw),
                    ("pavg_qsw", pavg_qsw),
                ],
                expected_2d,
            )?;
        }
        McicaInputMode::Clouds {
            pliqwcin,
            picewcin,
            psnowcin,
            pt,
            pap,
            ..
        } => {
            verify_all_lens(
                &[
                    ("pliqwcin", pliqwcin),
                    ("picewcin", picewcin),
                    ("psnowcin", psnowcin),
                    ("pt", pt),
                    ("pap", pap),
                ],
                expected_2d,
            )?;
        }
    }
    verify_len("pglat", pglat, ncol)?;
    verify_len("pglon", pglon, ncol)?;

    let c = match constants {
        Some(custom) => {
            custom.validate()?;
            *custom
        }
        None => DEFAULT_MCICA_CONSTANTS,
    };
    if let Some(tbl) = xcw_table {
        tbl.validate()?;
    }

    if ncol == 0 || nx_loc == 0 {
        if ncol > 0 {
            if let McicaInputMode::Clouds { pap, .. } = &mode {
                let n_tiles = ncol.div_ceil(STREAM_TILE_COLS);
                try_par_for_each_range(n_tiles, 1, should_parallelize(expected_2d), |s, e| {
                    for tile_idx in s..e {
                        let start = tile_idx * STREAM_TILE_COLS;
                        let width = (ncol - start).min(STREAM_TILE_COLS);
                        validate_top_down_tile(
                            caller,
                            ncol,
                            start,
                            width,
                            &[TopDownOrderField {
                                name: "pap",
                                slice: pap,
                                nlev,
                                order: VerticalOrder::Pressure,
                            }],
                        )?;
                    }
                    Ok(())
                })?;
            }
        }
        return Ok(McicaBatch {
            kncldy: vec![0; ncol],
            pliqwcin_s: vec![T::ZERO; expected_3d],
            picewcin_s: vec![T::ZERO; expected_3d],
            psnowcin_s: vec![T::ZERO; expected_3d],
        });
    }

    let owned_xcw = if !ldpph
        && xcw_table.is_none()
        && (c.sigma_scale != DEFAULT_MCICA_SIGMA_SCALE
            || c.sigma_offset != DEFAULT_MCICA_SIGMA_OFFSET)
    {
        Some(tabulate_mcica_xcw_with_constants(
            DEFAULT_MCICA_NMCI1,
            DEFAULT_MCICA_NMCI2,
            &c,
        )?)
    } else {
        None
    };
    let active_xcw = if ldpph {
        None
    } else if let Some(tbl) = xcw_table {
        Some(tbl)
    } else if let Some(ref tbl) = owned_xcw {
        Some(tbl)
    } else {
        Some(default_xcw_table()?)
    };

    let iday = c.nindat % 100;
    let itim = ((c.nstep as f64) * c.tstep / 60.0).round() as i32;
    let params = McicaColParams {
        nlev,
        nx_loc,
        ldmaxran,
        iday,
        itim,
        c: &c,
        xcw: active_xcw,
    };

    let mut kncldy = vec![0_i32; ncol];
    let mut pliqwcin_s = vec![T::ZERO; expected_3d];
    let mut picewcin_s = vec![T::ZERO; expected_3d];
    let mut psnowcin_s = vec![T::ZERO; expected_3d];

    let work_items = expected_3d;
    let par = should_parallelize(work_items);
    let tile_cols = if par {
        let nt = active_rayon_threads().max(1);
        ncol.checked_div(nt.saturating_mul(4))
            .unwrap_or(STREAM_TILE_COLS)
            .clamp(32, STREAM_TILE_COLS)
    } else {
        STREAM_TILE_COLS
    };
    let nlev_3d = nx_loc * nlev;
    let tiles: Vec<McicaTile<'_, T>> = kncldy
        .chunks_mut(tile_cols)
        .zip(split_col_tiles(&mut pliqwcin_s, nlev_3d, ncol, tile_cols)?)
        .zip(split_col_tiles(&mut picewcin_s, nlev_3d, ncol, tile_cols)?)
        .zip(split_col_tiles(&mut psnowcin_s, nlev_3d, ncol, tile_cols)?)
        .map(|(((kncldy, liq), ice), snw)| McicaTile {
            kncldy,
            liq,
            ice,
            snw,
        })
        .collect();

    let run_tile = |scratch: &mut ColScratch, mut tile: McicaTile<'_, T>| -> Result<()> {
        let start = tile.liq.col_start();
        let width = tile.liq.width();
        if let McicaInputMode::Clouds { pap, .. } = &mode {
            validate_top_down_tile(
                caller,
                ncol,
                start,
                width,
                &[TopDownOrderField {
                    name: "pap",
                    slice: pap,
                    nlev,
                    order: VerticalOrder::Pressure,
                }],
            )?;
        }
        for lj in 0..width {
            let j = start + lj;
            let mut has_nonfinite = false;
            for k in 0..nlev {
                let idx = k * ncol + j;
                let cf_k = cf[idx].to_f64();
                let rc_f = prlc_cf[idx].to_f64();
                let rc_w = prlc_cw[idx].to_f64();
                let sig = psigma_qcw[idx].to_f64();
                scratch.cf[k] = cf_k;
                scratch.rlc_cf[k] = rc_f;
                scratch.rlc_cw[k] = rc_w;
                scratch.sigma[k] = sig;
                if !cf_k.is_finite() || !rc_f.is_finite() || !rc_w.is_finite() || !sig.is_finite() {
                    has_nonfinite = true;
                }
            }

            match &mode {
                McicaInputMode::Generator {
                    pzf,
                    pavg_qlw,
                    pavg_qiw,
                    pavg_qsw,
                } => {
                    for k in 0..nlev {
                        let idx = k * ncol + j;
                        let zf_k = pzf[idx].to_f64();
                        let ql_k = pavg_qlw[idx].to_f64();
                        let qi_k = pavg_qiw[idx].to_f64();
                        let qs_k = pavg_qsw[idx].to_f64();
                        scratch.zm[k] = zf_k;
                        scratch.qlw[k] = ql_k;
                        scratch.qiw[k] = qi_k;
                        scratch.qsw[k] = qs_k;
                        if !zf_k.is_finite()
                            || !ql_k.is_finite()
                            || !qi_k.is_finite()
                            || !qs_k.is_finite()
                        {
                            has_nonfinite = true;
                        }
                    }
                }
                McicaInputMode::Clouds {
                    pliqwcin,
                    picewcin,
                    psnowcin,
                    pt,
                    pap,
                    rd,
                    zrog,
                } => {
                    for k in 0..nlev {
                        let idx = k * ncol + j;
                        let t_k = pt[idx].to_f64();
                        let p_k = pap[idx].to_f64();
                        let l_k = pliqwcin[idx].to_f64();
                        let i_k = picewcin[idx].to_f64();
                        let s_k = psnowcin[idx].to_f64();
                        if !t_k.is_finite()
                            || t_k <= 0.0
                            || !p_k.is_finite()
                            || p_k <= 0.0
                            || !l_k.is_finite()
                            || !i_k.is_finite()
                            || !s_k.is_finite()
                        {
                            has_nonfinite = true;
                        }
                        if k + 1 < nlev {
                            let idx_next = (k + 1) * ncol + j;
                            let t_next = pt[idx_next].to_f64();
                            let p_next = pap[idx_next].to_f64();
                            let zplay = p_next / p_k;
                            let zm_k = zrog * 0.5 * (t_k + t_next) * fast_ln_f64(zplay) * c.m2km;
                            scratch.zm[k] = zm_k;
                            if !zm_k.is_finite() {
                                has_nonfinite = true;
                            }
                        } else {
                            scratch.zm[k] = 0.0;
                        }

                        if scratch.cf[k] > c.cut {
                            let zrho = 1000.0 * p_k / (rd * t_k);
                            scratch.qlw[k] = l_k;
                            scratch.qiw[k] = i_k;
                            scratch.qsw[k] = s_k;
                            if !zrho.is_finite() || zrho <= 0.0 {
                                has_nonfinite = true;
                            }
                        } else {
                            scratch.qlw[k] = 0.0;
                            scratch.qiw[k] = 0.0;
                            scratch.qsw[k] = 0.0;
                        }
                    }
                }
            }

            let lat = pglat[j].to_f64();
            let lon = pglon[j].to_f64();
            if !lat.is_finite() || !lon.is_finite() {
                has_nonfinite = true;
            }
            mcica_column_core(lj, lat, lon, has_nonfinite, scratch, &params, &mut tile);
        }
        Ok(())
    };
    try_par_for_each_vec_with_scratch(
        tiles,
        par,
        || ColScratch::new(nlev),
        |tile, scratch| run_tile(scratch, tile),
    )?;

    Ok(McicaBatch {
        kncldy,
        pliqwcin_s,
        picewcin_s,
        psnowcin_s,
    })
}

/// Run OpenIFS CY50R1 `MCICA_CLD_GENERATOR` over `(nlev, ncol)` inputs with custom constants.
///
/// Input 2D fields are row-major `(nlev, ncol)` (top-of-atmosphere `k = 0` to surface `k = nlev - 1`);
/// output subcolumns are row-major `(nx_loc, nlev, ncol)` in `[g m-3]`.
#[allow(clippy::too_many_arguments)]
pub fn diagnose_mcica_generator_batch_with_constants<T: FullposFloat>(
    pzf: &[T],
    pavg_cf: &[T],
    pavg_qlw: &[T],
    pavg_qiw: &[T],
    pavg_qsw: &[T],
    pglat: &[T],
    pglon: &[T],
    prlc_cf: &[T],
    prlc_cw: &[T],
    psigma_qcw: &[T],
    nlev: usize,
    ncol: usize,
    nx_loc: usize,
    ldpph: bool,
    ldmaxran: bool,
    xcw_table: Option<&McicaXcwTable>,
    constants: Option<&McicaConstants>,
) -> Result<McicaBatch<T>> {
    run_mcica_tiled(
        "diagnose_mcica_generator_batch",
        McicaInputMode::Generator {
            pzf,
            pavg_qlw,
            pavg_qiw,
            pavg_qsw,
        },
        pavg_cf,
        pglat,
        pglon,
        prlc_cf,
        prlc_cw,
        psigma_qcw,
        nlev,
        ncol,
        nx_loc,
        ldpph,
        ldmaxran,
        xcw_table,
        constants,
    )
}

/// Run OpenIFS CY50R1 `MCICA_CLD_GENERATOR` with default [`McicaConstants`].
#[allow(clippy::too_many_arguments)]
pub fn diagnose_mcica_generator_batch<T: FullposFloat>(
    pzf: &[T],
    pavg_cf: &[T],
    pavg_qlw: &[T],
    pavg_qiw: &[T],
    pavg_qsw: &[T],
    pglat: &[T],
    pglon: &[T],
    prlc_cf: &[T],
    prlc_cw: &[T],
    psigma_qcw: &[T],
    nlev: usize,
    ncol: usize,
    nx_loc: usize,
    ldpph: bool,
    ldmaxran: bool,
    xcw_table: Option<&McicaXcwTable>,
) -> Result<McicaBatch<T>> {
    diagnose_mcica_generator_batch_with_constants(
        pzf, pavg_cf, pavg_qlw, pavg_qiw, pavg_qsw, pglat, pglon, prlc_cf, prlc_cw, psigma_qcw,
        nlev, ncol, nx_loc, ldpph, ldmaxran, xcw_table, None,
    )
}

/// Run OpenIFS CY50R1 `MCICA_CLD_GEN` over `(nlev, ncol)` profiles with custom constants.
///
/// Computes mid-layer depths `ZM` from `pt` and `pap`, converts mixing ratios `[kg kg-1]` to
/// `[g m-3]` for generator sampling, and divides back to `[kg kg-1]` subcolumns of shape `(nx_loc, nlev, ncol)`.
#[allow(clippy::too_many_arguments)]
pub fn diagnose_mcica_clouds_batch_with_constants<T: FullposFloat>(
    pnua: &[T],
    pliqwcin: &[T],
    picewcin: &[T],
    psnowcin: &[T],
    prlc_cf: &[T],
    prlc_cw: &[T],
    pglat: &[T],
    pglon: &[T],
    psigma_qcw: &[T],
    pt: &[T],
    pap: &[T],
    nlev: usize,
    ncol: usize,
    nx_loc: usize,
    ldpph: bool,
    ldmaxran: bool,
    xcw_table: Option<&McicaXcwTable>,
    constants: Option<&McicaConstants>,
    thermo_constants: Option<&ThermodynamicConstants>,
) -> Result<McicaBatch<T>> {
    let thermo = resolve_custom_thermo(thermo_constants)?;
    let rplrg = constants.map_or(DEFAULT_MCICA_RPLRG, |m| m.rplrg);
    if !rplrg.is_finite() || rplrg <= 0.0 {
        return Err(FullposError::InvalidArgument(format!(
            "McicaConstants.rplrg must be finite and positive, got {rplrg}"
        )));
    }
    let rd = thermo.rd();
    let rg = thermo.g();
    let zrog = rd / (rg / rplrg);

    run_mcica_tiled(
        "diagnose_mcica_clouds_batch",
        McicaInputMode::Clouds {
            pliqwcin,
            picewcin,
            psnowcin,
            pt,
            pap,
            rd,
            zrog,
        },
        pnua,
        pglat,
        pglon,
        prlc_cf,
        prlc_cw,
        psigma_qcw,
        nlev,
        ncol,
        nx_loc,
        ldpph,
        ldmaxran,
        xcw_table,
        constants,
    )
}

/// Run OpenIFS CY50R1 `MCICA_CLD_GEN` with default [`McicaConstants`] and [`ThermodynamicConstants`].
#[allow(clippy::too_many_arguments)]
pub fn diagnose_mcica_clouds_batch<T: FullposFloat>(
    pnua: &[T],
    pliqwcin: &[T],
    picewcin: &[T],
    psnowcin: &[T],
    prlc_cf: &[T],
    prlc_cw: &[T],
    pglat: &[T],
    pglon: &[T],
    psigma_qcw: &[T],
    pt: &[T],
    pap: &[T],
    nlev: usize,
    ncol: usize,
    nx_loc: usize,
    ldpph: bool,
    ldmaxran: bool,
    xcw_table: Option<&McicaXcwTable>,
) -> Result<McicaBatch<T>> {
    diagnose_mcica_clouds_batch_with_constants(
        pnua, pliqwcin, picewcin, psnowcin, prlc_cf, prlc_cw, pglat, pglon, psigma_qcw, pt, pap,
        nlev, ncol, nx_loc, ldpph, ldmaxran, xcw_table, None, None,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::meteofrance_diag::json_util::*;

    const GOLDEN_FIXTURE_JSON: &str =
        include_str!("../../../tests/fixtures/golden/openifs_cy50r1_mcica_v1.json");

    fn assert_close(actual: f64, expected: f64, rtol: f64, atol: f64, label: &str) {
        let tol = atol + rtol * expected.abs();
        let diff = (actual - expected).abs();
        assert!(
            diff <= tol,
            "{label}: actual={actual:.16e}, expected={expected:.16e}, diff={diff:.3e} > tol={tol:.3e}"
        );
    }

    #[test]
    fn mcica_constants_and_xcw_validation() {
        let def = McicaConstants::default();
        assert!(def.is_default());
        assert!(def.validate().is_ok());

        let mut bad_cut = def;
        bad_cut.cut = 1.0;
        assert!(bad_cut.validate().is_err());

        let mut bad_neg_cut = def;
        bad_neg_cut.cut = -0.01;
        assert!(bad_neg_cut.validate().is_err());

        let mut bad_m2km = def;
        bad_m2km.m2km = 0.0;
        assert!(bad_m2km.validate().is_err());

        let mut bad_date = def;
        bad_date.nindat = 20201301;
        assert!(bad_date.validate().is_err());

        let mut bad_nstep = def;
        bad_nstep.nstep = -1;
        assert!(bad_nstep.validate().is_err());

        assert!(tabulate_mcica_xcw(1, 10).is_err());
        assert!(tabulate_mcica_xcw(10, 1).is_err());
        let bad_sigma_offset = McicaConstants {
            sigma_offset: -2.0,
            ..def
        };
        assert!(tabulate_mcica_xcw_with_constants(10, 10, &bad_sigma_offset).is_err());

        let custom_mc = McicaConstants {
            sigma_scale: 20.0,
            sigma_offset: 1.0,
            ..def
        };
        let custom_tbl =
            tabulate_mcica_xcw_with_constants(64, 10, &custom_mc).expect("custom constants xcw ok");
        assert_eq!(custom_tbl.nmci1, 64);
        assert_eq!(custom_tbl.nmci2, 10);
        let col0_mean: f64 = (0..64).map(|i1| custom_tbl.data[i1 * 10]).sum::<f64>() / 64.0;
        let col0_std = ((0..64)
            .map(|i1| (custom_tbl.data[i1 * 10] - col0_mean).powi(2))
            .sum::<f64>()
            / 64.0)
            .sqrt();
        let expected_sigma = (1.0 + custom_mc.sigma_offset) / custom_mc.sigma_scale;
        assert!((col0_std - expected_sigma).abs() < 2.0e-2);
        assert!(McicaXcwTable::new(2, 2, vec![1.0, f64::NAN, 1.0, 1.0]).is_err());
        assert!(McicaXcwTable::new(2, 2, vec![1.0, -0.1, 1.0, 1.0]).is_err());
        assert!(McicaXcwTable::new(2, 2, vec![1.0, 1.0, 1.0]).is_err());
    }

    #[test]
    fn mcica_setran_and_rng_match_openifs_cy50r1_golden() {
        let cases = [
            (
                "epoch_default",
                0_i32,
                20200101_i32,
                0_i32,
                0_i32,
                1800.0_f64,
                false,
                None,
            ),
            (
                "mid_forecast_positive",
                123456,
                20200101,
                43200,
                12,
                900.0,
                false,
                None,
            ),
            (
                "negative_conseed_jan_feb",
                -1620000,
                19990215,
                21600,
                48,
                1800.0,
                false,
                None,
            ),
            ("reseed_leap_day", 42, 20240229, 3600, 7, 1200.0, true, None),
            (
                "abstime_mode",
                98765,
                20200101,
                0,
                5,
                900.0,
                false,
                Some(631152000.0),
            ),
        ];

        for (name, kconseed, nindat, nsssss, nstep, tstep, reseeding, abstime) in cases {
            let marker = format!("\"name\":\"{name}\"");
            let pos = GOLDEN_FIXTURE_JSON
                .find(&marker)
                .unwrap_or_else(|| panic!("missing setran case {name}"));
            let slice = &GOLDEN_FIXTURE_JSON[pos..];

            let expected_iseed = json_i32(slice, "golden_iseed");
            let expected_x1 = json_vec_f64(slice, "golden_x1");
            let expected_x3 = json_vec_f64(slice, "golden_x3");

            let iseed = setran_seed(kconseed, nindat, nsssss, nstep, tstep, reseeding, abstime)
                .expect("setran_seed ok");
            assert_eq!(iseed, expected_iseed, "iseed mismatch for {name}");

            let mut stream = EcRandomStream::new(iseed);
            let mut x1 = vec![0.0_f64; 32];
            let mut x2 = vec![0.0_f64; 600];
            let mut x3 = vec![0.0_f64; 16];
            uniform_distribution(&mut stream, &mut x1);
            uniform_distribution(&mut stream, &mut x2);
            uniform_distribution(&mut stream, &mut x3);

            assert_eq!(x1.len(), expected_x1.len());
            for (idx, (&a, &e)) in x1.iter().zip(&expected_x1).enumerate() {
                assert_eq!(a.to_bits(), e.to_bits(), "{name} x1[{idx}] bit mismatch");
            }
            assert_eq!(x3.len(), expected_x3.len());
            for (idx, (&a, &e)) in x3.iter().zip(&expected_x3).enumerate() {
                assert_eq!(a.to_bits(), e.to_bits(), "{name} x3[{idx}] bit mismatch");
            }
        }
    }

    #[test]
    fn mcica_cld_gen_and_generator_match_openifs_cy50r1_golden() {
        let mc_start = GOLDEN_FIXTURE_JSON
            .find("\"mcica\":")
            .expect("mcica section");
        let mc_src = &GOLDEN_FIXTURE_JSON[mc_start..];

        let nlev = json_i32(mc_src, "nlev") as usize;
        let ncol = json_i32(mc_src, "ncol") as usize;
        let nx_loc = json_i32(mc_src, "nx_loc") as usize;
        let nmci1 = json_i32(mc_src, "nmci1") as usize;
        let nmci2 = json_i32(mc_src, "nmci2") as usize;

        let consts = McicaConstants {
            nindat: json_i32(mc_src, "nindat"),
            nsssss: json_i32(mc_src, "nsssss"),
            nstep: json_i32(mc_src, "nstep"),
            tstep: json_f64(mc_src, "tstep"),
            rplrg: json_f64(mc_src, "rplrg"),
            ..McicaConstants::default()
        };

        let xcw_data = json_vec_f64(mc_src, "xcw");
        let xcw = McicaXcwTable::new(nmci1, nmci2, xcw_data).expect("golden xcw ok");

        let pnua = json_vec_f64(mc_src, "pnua");
        let pliqwcin = json_vec_f64(mc_src, "pliqwcin");
        let picewcin = json_vec_f64(mc_src, "picewcin");
        let psnowcin = json_vec_f64(mc_src, "psnowcin");
        let pavg_qlw = json_vec_f64(mc_src, "pavg_qlw");
        let pavg_qiw = json_vec_f64(mc_src, "pavg_qiw");
        let pavg_qsw = json_vec_f64(mc_src, "pavg_qsw");
        let pzf = json_vec_f64(mc_src, "pzf");
        let prlc_cf = json_vec_f64(mc_src, "prlc_cf");
        let prlc_cw = json_vec_f64(mc_src, "prlc_cw");
        let psigma_qcw = json_vec_f64(mc_src, "psigma_qcw");
        let pt = json_vec_f64(mc_src, "pt");
        let pap = json_vec_f64(mc_src, "pap");
        let pglat = json_vec_f64(mc_src, "pglat");
        let pglon = json_vec_f64(mc_src, "pglon");

        let cld_gen_idx = mc_src.find("\"mcica_cld_gen\":").expect("mcica_cld_gen");
        let gen_idx = mc_src
            .find("\"mcica_cld_generator\":")
            .expect("mcica_cld_generator");
        let cld_gen_sec = &mc_src[cld_gen_idx..gen_idx];
        let gen_sec = &mc_src[gen_idx..];

        for (label, ldpph, ldmaxran) in [
            ("pph_maxran", true, true),
            ("pph_gen", true, false),
            ("var_gen", false, false),
        ] {
            let mode_needle = format!("\"{label}\":");
            let cg_slice = &cld_gen_sec[cld_gen_sec.find(&mode_needle).expect(label)..];
            let exp_kncldy = json_vec_i32(cg_slice, "kncldy");
            let exp_liq = json_vec_f64(cg_slice, "pliqwcin_s");
            let exp_ice = json_vec_f64(cg_slice, "picewcin_s");
            let exp_snw = json_vec_f64(cg_slice, "psnowcin_s");

            let out = diagnose_mcica_clouds_batch_with_constants(
                &pnua,
                &pliqwcin,
                &picewcin,
                &psnowcin,
                &prlc_cf,
                &prlc_cw,
                &pglat,
                &pglon,
                &psigma_qcw,
                &pt,
                &pap,
                nlev,
                ncol,
                nx_loc,
                ldpph,
                ldmaxran,
                Some(&xcw),
                Some(&consts),
                None,
            )
            .expect("clouds ok");

            assert_eq!(out.kncldy, exp_kncldy, "cld_gen {label} kncldy");
            for (idx, (&a, &e)) in out.pliqwcin_s.iter().zip(&exp_liq).enumerate() {
                assert_close(
                    a,
                    e,
                    1.0e-11,
                    1.0e-12,
                    &format!("cld_gen {label} liq[{idx}]"),
                );
            }
            for (idx, (&a, &e)) in out.picewcin_s.iter().zip(&exp_ice).enumerate() {
                assert_close(
                    a,
                    e,
                    1.0e-11,
                    1.0e-12,
                    &format!("cld_gen {label} ice[{idx}]"),
                );
            }
            for (idx, (&a, &e)) in out.psnowcin_s.iter().zip(&exp_snw).enumerate() {
                assert_close(
                    a,
                    e,
                    1.0e-11,
                    1.0e-12,
                    &format!("cld_gen {label} snw[{idx}]"),
                );
            }

            let g_slice = &gen_sec[gen_sec.find(&mode_needle).expect(label)..];
            let exp_g_kncldy = json_vec_i32(g_slice, "kncldy");
            let exp_g_liq = json_vec_f64(g_slice, "pliqwcin_s");
            let exp_g_ice = json_vec_f64(g_slice, "picewcin_s");
            let exp_g_snw = json_vec_f64(g_slice, "psnowcin_s");

            let out_g = diagnose_mcica_generator_batch_with_constants(
                &pzf,
                &pnua,
                &pavg_qlw,
                &pavg_qiw,
                &pavg_qsw,
                &pglat,
                &pglon,
                &prlc_cf,
                &prlc_cw,
                &psigma_qcw,
                nlev,
                ncol,
                nx_loc,
                ldpph,
                ldmaxran,
                Some(&xcw),
                Some(&consts),
            )
            .expect("generator ok");

            assert_eq!(out_g.kncldy, exp_g_kncldy, "generator {label} kncldy");
            for (idx, (&a, &e)) in out_g.pliqwcin_s.iter().zip(&exp_g_liq).enumerate() {
                assert_close(a, e, 1.0e-11, 1.0e-12, &format!("gen {label} liq[{idx}]"));
            }
            for (idx, (&a, &e)) in out_g.picewcin_s.iter().zip(&exp_g_ice).enumerate() {
                assert_close(a, e, 1.0e-11, 1.0e-12, &format!("gen {label} ice[{idx}]"));
            }
            for (idx, (&a, &e)) in out_g.psnowcin_s.iter().zip(&exp_g_snw).enumerate() {
                assert_close(a, e, 1.0e-11, 1.0e-12, &format!("gen {label} snw[{idx}]"));
            }
        }
    }

    #[test]
    fn mcica_tabulate_xcw_moments_and_monotonicity() {
        let tbl = tabulate_mcica_xcw(DEFAULT_MCICA_NMCI1, DEFAULT_MCICA_NMCI2)
            .expect("tabulate default 1000x140 ok");
        assert_eq!(tbl.nmci1, 1000);
        assert_eq!(tbl.nmci2, 140);
        assert_eq!(tbl.data.len(), 140_000);

        for i2 in 0..tbl.nmci2 {
            let mut prev = 0.0_f64;
            for i1 in 0..tbl.nmci1 {
                let v = tbl.data[i1 * tbl.nmci2 + i2];
                assert!(v.is_finite() && v > 0.0);
                assert!(v > prev, "non-monotonic at i1={i1}, i2={i2}");
                prev = v;
            }
        }

        // Check Gamma mean == 1.0 and std == sigma for atmospheric sigma columns (0.25, 0.50, 0.75, 1.00)
        for ind2 in [7_usize, 17, 27, 37] {
            let i2 = ind2 - 1;
            let sigma = ((ind2 as f64) + DEFAULT_MCICA_SIGMA_OFFSET) / DEFAULT_MCICA_SIGMA_SCALE;
            let n = tbl.nmci1 as f64;
            let mean: f64 = (0..tbl.nmci1)
                .map(|i1| tbl.data[i1 * tbl.nmci2 + i2])
                .sum::<f64>()
                / n;
            let var: f64 = (0..tbl.nmci1)
                .map(|i1| {
                    let d = tbl.data[i1 * tbl.nmci2 + i2] - mean;
                    d * d
                })
                .sum::<f64>()
                / n;
            let std = var.sqrt();
            assert!(
                (mean - 1.0).abs() < 2.0e-3,
                "sigma={sigma}: mean={mean} deviates from 1.0"
            );
            assert!(
                (std - sigma).abs() < 1.5e-2,
                "sigma={sigma}: std={std} deviates from {sigma}"
            );
        }
    }

    #[test]
    fn mcica_top_layer_cloud_guard_and_nan_propagation() {
        let nlev = 3;
        let ncol = 3;
        let nx_loc = 8;

        // Col 0: cloudy top layer k=0 (tests safe k==0 guard with ldmaxran=true and false)
        // Col 1: NaN in pnua
        // Col 2: NaN in lon
        let pnua = [0.6, 0.4, 0.2, 0.5, f64::NAN, 0.2, 0.5, 0.4, 0.2];
        let ql = [1.0e-4; 9];
        let qi = [5.0e-5; 9];
        let qs = [1.0e-5; 9];
        let rlc_cf = [2.0; 9];
        let rlc_cw = [1.0; 9];
        let sigma = [0.5; 9];
        let pt = [
            240.0, 260.0, 280.0, 240.0, 260.0, 280.0, 240.0, 260.0, 280.0,
        ];
        let pap = [
            30000.0, 60000.0, 90000.0, 30000.0, 60000.0, 90000.0, 30000.0, 60000.0, 90000.0,
        ];
        let lat = [35.0, 10.0, -20.0];
        let lon = [15.0, -45.0, f64::NAN];

        for ldmaxran in [true, false] {
            let res = diagnose_mcica_clouds_batch(
                &pnua, &ql, &qi, &qs, &rlc_cf, &rlc_cw, &lat, &lon, &sigma, &pt, &pap, nlev, ncol,
                nx_loc, true, ldmaxran, None,
            )
            .expect("clouds with top cloud & NaN ok");

            assert!(res.kncldy[0] > 0);
            assert_eq!(res.kncldy[1], 0);
            assert_eq!(res.kncldy[2], 0);

            for ii in 0..nx_loc {
                for k in 0..nlev {
                    let i0 = ii * nlev * ncol + k * ncol;
                    let i1 = i0 + 1;
                    let i2 = i0 + 2;
                    assert!(res.pliqwcin_s[i0].is_finite());
                    assert!(res.pliqwcin_s[i1].is_nan());
                    assert!(res.picewcin_s[i1].is_nan());
                    assert!(res.psnowcin_s[i1].is_nan());
                    assert!(res.pliqwcin_s[i2].is_nan());
                    assert!(res.picewcin_s[i2].is_nan());
                    assert!(res.psnowcin_s[i2].is_nan());
                }
            }
        }

        // Also test f32 wrapper & default on-demand XCW table (ldpph=false, xcw_table=None)
        let to32 = |s: &[f64]| -> Vec<f32> { s.iter().map(|&v| v as f32).collect() };
        let zf = [1.5_f64; 9];
        let out32 = diagnose_mcica_generator_batch(
            &to32(&zf),
            &to32(&pnua),
            &to32(&ql),
            &to32(&qi),
            &to32(&qs),
            &to32(&lat),
            &to32(&lon),
            &to32(&rlc_cf),
            &to32(&rlc_cw),
            &to32(&sigma),
            nlev,
            ncol,
            nx_loc,
            false,
            false,
            None,
        )
        .expect("f32 on-demand xcw ok");
        assert!(out32.kncldy[0] > 0);
        assert!(out32.pliqwcin_s[1].is_nan());
        assert!(out32.pliqwcin_s[2].is_nan());

        // Empty ncol / nx_loc
        let empty = diagnose_mcica_generator_batch::<f64>(
            &[],
            &[],
            &[],
            &[],
            &[],
            &[],
            &[],
            &[],
            &[],
            &[],
            3,
            0,
            4,
            true,
            true,
            None,
        )
        .expect("empty ncol ok");
        assert!(empty.kncldy.is_empty());
        assert!(empty.pliqwcin_s.is_empty());
    }

    #[test]
    fn mcica_nonfinite_inf_and_nonpositive_pt_propagate_nan() {
        let nlev = 3;
        let ncol = 4;
        let nx_loc = 4;
        // Col 0: valid reference
        // Col 1: psigma_qcw = +inf (with ldpph=false)
        // Col 2: paired negative (p, t) across all levels (p_next / p_k > 0, p_k / t_k > 0)
        // Col 3: pap = 0.0 at bottom clear level (k = nlev - 1, cf = 0.0)
        let mut pnua = vec![0.5_f64; nlev * ncol];
        pnua[2 * ncol + 3] = 0.0;
        let ql = vec![1.0e-4_f64; nlev * ncol];
        let qi = vec![5.0e-5_f64; nlev * ncol];
        let qs = vec![1.0e-5_f64; nlev * ncol];
        let rlc_cf = vec![2.0_f64; nlev * ncol];
        let rlc_cw = vec![1.0_f64; nlev * ncol];
        let mut sigma = vec![0.5_f64; nlev * ncol];
        sigma[ncol + 1] = f64::INFINITY;

        let mut pt = vec![0.0_f64; nlev * ncol];
        let mut pap = vec![0.0_f64; nlev * ncol];
        let t_prof = [240.0_f64, 260.0, 280.0];
        let p_prof = [30000.0_f64, 60000.0, 90000.0];
        for k in 0..nlev {
            for j in 0..ncol {
                pt[k * ncol + j] = if j == 2 { -t_prof[k] } else { t_prof[k] };
                pap[k * ncol + j] = if j == 2 { -p_prof[k] } else { p_prof[k] };
            }
        }
        pap[2 * ncol + 3] = 0.0;

        let lat = [35.0, 10.0, -20.0, 5.0];
        let lon = [15.0, -45.0, 30.0, 60.0];

        let cld_res = diagnose_mcica_clouds_batch(
            &pnua, &ql, &qi, &qs, &rlc_cf, &rlc_cw, &lat, &lon, &sigma, &pt, &pap, nlev, ncol,
            nx_loc, false, false, None,
        )
        .expect("clouds nonfinite/nonpositive ok");
        assert!(cld_res.kncldy[0] > 0);
        for j in 1..ncol {
            assert_eq!(cld_res.kncldy[j], 0, "expected kncldy=0 for col {j}");
            for ii in 0..nx_loc {
                for k in 0..nlev {
                    let idx = ii * nlev * ncol + k * ncol + j;
                    assert!(cld_res.pliqwcin_s[idx].is_nan());
                    assert!(cld_res.picewcin_s[idx].is_nan());
                    assert!(cld_res.psnowcin_s[idx].is_nan());
                }
            }
        }

        // Generator mode: +inf in psigma_qcw and -inf in pzf
        let mut zf = vec![1.5_f64; nlev * ncol];
        zf[2 * ncol + 2] = f64::NEG_INFINITY;
        let gen_res = diagnose_mcica_generator_batch(
            &zf, &pnua, &ql, &qi, &qs, &lat, &lon, &rlc_cf, &rlc_cw, &sigma, nlev, ncol, nx_loc,
            false, false, None,
        )
        .expect("generator nonfinite ok");
        assert!(gen_res.kncldy[0] > 0);
        for j in [1_usize, 2] {
            assert_eq!(gen_res.kncldy[j], 0);
            for ii in 0..nx_loc {
                for k in 0..nlev {
                    let idx = ii * nlev * ncol + k * ncol + j;
                    assert!(gen_res.pliqwcin_s[idx].is_nan());
                    assert!(gen_res.picewcin_s[idx].is_nan());
                    assert!(gen_res.psnowcin_s[idx].is_nan());
                }
            }
        }

        // Bottom-up pressure rejected in diagnose_mcica_clouds_batch
        let pap_inv = [90000.0, 60000.0, 30000.0];
        let pt1 = [280.0, 260.0, 240.0];
        let z1 = [0.5, 0.5, 0.5];
        assert!(matches!(
            diagnose_mcica_clouds_batch(
                &z1,
                &z1,
                &z1,
                &z1,
                &z1,
                &z1,
                &[0.0],
                &[0.0],
                &z1,
                &pt1,
                &pap_inv,
                3,
                1,
                2,
                false,
                false,
                None,
            ),
            Err(FullposError::InvalidArgument(_))
        ));
    }
}
