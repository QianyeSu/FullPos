//! Pure-Rust ECMWF OpenIFS CY49R1 lightning flash density (`CULIGHT`) and
//! lightning NOx emissions (`CULINOX`) kernels with `O(ncol)` bottom-up streaming.
//!
//! Implements:
//! - `culight.F90`: all 8 lightning flash density parameterizations (`NLIMODE = 1..=8`,
//!   default `6` = Lopez 2016), parameterized (`lmfpen = true`) and explicit
//!   (`lmfpen = false`) graupel/snow charge partitioning, `FOEALFCU` glaciation
//!   consistency (`LMFGLAC`), and Price & Rind (1994) cloud-to-ground fraction.
//! - `culinox.F90`: Ott et al. (2010) 4x17 vertical emission profile (`ISURF = 1..=4`)
//!   with CY49R1 `PNOEMI * ZSCALE` scaling and TM5 C-shape 3-region distribution
//!   (`ligh_cshape = true`, safely clamped for `nlev <= 11`).
//! - `StreamingLightningAccumulator`: `StreamDirection::BottomUp` `O(ncol)` accumulator
//!   implementing [`fullpos_core::streaming::StreamingAccumulator`].

use fullpos_core::constants::{RA, RDAYI, RNAVO, RPI};
use fullpos_core::streaming::{
    ensure_not_consumed, StackScratchBuf, StreamDirection, StreamingAccumulator,
    StreamingMemoryEstimate, STREAM_TILE_COLS,
};
use fullpos_core::thermo_constants::{ThermoConstSource, ThermodynamicConstants};
use fullpos_core::{
    split_col_tiles, ColTileMut, FloatSliceRef, FullposError, FullposFloat, Result,
};
use rayon::prelude::*;

use crate::execution::{
    validate_and_update_bottom_up_chunks, validate_top_down_fields, BottomUpOrderField,
    VerticalOrder,
};
use crate::moist_thermo::foealfcu_with_span;

use super::{
    adaptive_tile_plan, dispatch_conv, verify_all_lens, verify_len, verify_nlev_min,
    ConvectionConstSource, ConvectionConstants, NO_LEVEL_U32,
};

/// Inactive sentinel value for `PCTOPH` and `PWMFU` in `culight.F90:203,207`.
const INACTIVE_DIAG_SENTINEL: f64 = -99.0;

/// Ott et al. (2010) Table 2 percentage NO emission profiles over 1-17 km (`culinox.F90:119-136`):
/// - index `0` (`ISURF = 1`): Subtropics (`20 < |lat| < 35`)
/// - index `1` (`ISURF = 2`): Mid-latitudes (`|lat| >= 35`)
/// - index `2` (`ISURF = 3`): Tropics continental (`|lat| <= 20`, land)
/// - index `3` (`ISURF = 4`): Tropics marine (`|lat| <= 20`, ocean)
const OTT_2010_PROFILE_PCT: [[f64; 17]; 4] = [
    [
        1.0, 2.1, 3.9, 5.8, 7.7, 9.3, 10.5, 11.0, 11.0, 10.4, 9.2, 7.5, 5.5, 3.4, 1.5, 0.2, 0.0,
    ],
    [
        2.4, 5.0, 7.4, 9.3, 10.6, 11.4, 11.5, 11.0, 9.9, 8.3, 6.3, 4.2, 2.2, 0.5, 0.0, 0.0, 0.0,
    ],
    [
        0.2, 0.5, 0.6, 1.4, 2.7, 4.0, 5.0, 6.2, 8.6, 10.3, 11.6, 12.4, 12.7, 12.4, 7.6, 3.0, 0.8,
    ],
    [
        0.6, 1.5, 2.9, 4.3, 5.4, 6.7, 7.7, 8.5, 9.6, 10.2, 10.5, 10.2, 8.2, 6.5, 4.5, 2.2, 0.5,
    ],
];

const FLAG_LAND: u8 = 1 << 0;
const FLAG_ACTIVE: u8 = 1 << 1;
const FLAG_HAS_FREEZ: u8 = 1 << 2;
const FLAG_HAS_FREEZ15: u8 = 1 << 3;
const FLAG_HAS_FREEZ25: u8 = 1 << 4;
const FLAG_ABOVE_FREEZ25: u8 = 1 << 5;
const FLAG_HAS_PRECMX: u8 = 1 << 6;
const FLAG_POISONED: u8 = 1 << 7;

// ---------------------------------------------------------------------------
// Public configuration enums & output containers
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(u8)]
/// Lightning flash density parameterization selector (`CULIGHT` `NLIMODE = 1..=8`).
pub enum LightningMode {
    Lopez2005V1 = 1,
    Lopez2005V2 = 2,
    Lopez2005V3 = 3,
    Meijer2001 = 4,
    PriceRind1993 = 5,
    #[default]
    Lopez2016 = 6,
    Grewe2001 = 7,
    AllenPickering2002 = 8,
}

impl LightningMode {
    /// Convert an OpenIFS `NLIMODE` integer (`1..=8`) into [`LightningMode`].
    pub fn from_u8(mode: u8) -> Result<Self> {
        match mode {
            1 => Ok(Self::Lopez2005V1),
            2 => Ok(Self::Lopez2005V2),
            3 => Ok(Self::Lopez2005V3),
            4 => Ok(Self::Meijer2001),
            5 => Ok(Self::PriceRind1993),
            6 => Ok(Self::Lopez2016),
            7 => Ok(Self::Grewe2001),
            8 => Ok(Self::AllenPickering2002),
            _ => Err(FullposError::InvalidArgument(format!(
                "LightningMode must be in 1..=8 (OpenIFS NLIMODE), got {mode}"
            ))),
        }
    }

    /// Return the OpenIFS CY49R1 `NLIMODE` integer (`1..=8`).
    #[inline]
    pub const fn as_u8(self) -> u8 {
        self as u8
    }
}

/// Vertical lightning NOx distribution selector matching OpenIFS CY49R1 `CULINOX` (`LCHEM_CSHAPE`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(u8)]
pub enum LinoxProfileMode {
    /// Ott et al. (2010) 4x17 1 km vertical distribution (`ligh_cshape = false`, default).
    #[default]
    Ott2010 = 0,
    /// TM5 3-region C-shape vertical distribution (`ligh_cshape = true`).
    Tm5CShape = 1,
}

impl LinoxProfileMode {
    /// Map `ConvectionConstants::ligh_cshape` (`LCHEM_CSHAPE`) to [`LinoxProfileMode`].
    #[inline]
    pub const fn from_cshape(ligh_cshape: bool) -> Self {
        if ligh_cshape {
            Self::Tm5CShape
        } else {
            Self::Ott2010
        }
    }
}

/// Batch output for OpenIFS CY49R1 `CULIGHT` lightning flash density diagnostics.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct LightningBatch<T> {
    /// Active lightning NOx flag `LDLINOX` (`cbase < 4 km / rplrg && precip_max > precmx_min`).
    pub ldlinox: Vec<bool>,
    /// Total lightning flash density `PLIGH_TOT` [flashes km-2 day-1].
    pub flash_total: Vec<T>,
    /// Cloud-to-ground lightning flash density `PLIGH_CTG` [flashes km-2 day-1].
    pub flash_ctg: Vec<T>,
    /// Convective cloud depth `PCTOPH` \[km\] (`-99.0` when inactive).
    pub ctop_height_km: Vec<T>,
    /// Maximum convective precipitation flux between cloud base and top `PPRECMX` [kg m-2 s-1].
    pub precip_max: Vec<T>,
    /// Total convective cloud ice path `PICE` [kg m-2] (populated for modes `1..=3`).
    pub cloud_ice_kg_m2: Vec<T>,
    /// Cold cloud depth above freezing level `PCDEPTH` \[km\].
    pub cold_depth_km: Vec<T>,
    /// Mean convective updraft vertical velocity `PWMFU` [m s-1] (`-99.0` when inactive).
    pub mean_updraft_w: Vec<T>,
    /// Electric charge production rate `PCHARGE` (populated for mode `6`).
    pub charge_rate: Vec<T>,
}

/// Batch output for OpenIFS CY49R1 `CULINOX` lightning NO emissions.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct LightningNoxBatch<T> {
    /// 3D lightning NO emission rate `PNOEMI` [kg m-2 s-1], shape `(nlev, ncol)`.
    pub no_emission_3d: Vec<T>,
    /// Column-integrated lightning NO emission rate `PNOEMI2D` [kg m-2 s-1], shape `(ncol,)`.
    pub no_emission_2d: Vec<T>,
}

/// Combined output for coupled `CULIGHT` + `CULINOX` execution.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct LightningAndNoxBatch<T> {
    /// Lightning flash density diagnostics from `CULIGHT`.
    pub lightning: LightningBatch<T>,
    /// Lightning NO emissions from `CULINOX`.
    pub nox: LightningNoxBatch<T>,
}

// ---------------------------------------------------------------------------
// Internal physics helpers
// ---------------------------------------------------------------------------

/// Compute Gaussian grid-cell area \[km2\] from OpenIFS Gaussian weight `pgaw`:
/// `ZAREA = 1e-6 * 4 * pi * RA^2 * PGAW` (`culight.F90:216`).
#[inline]
pub fn cell_area_km2_from_pgaw(pgaw: f64) -> f64 {
    1.0e-6 * 4.0 * RPI * RA * RA * pgaw
}

/// Convert a slice of OpenIFS Gaussian weights `pgaw` to grid-cell areas \[km2\].
pub fn cell_area_km2_batch<T: FullposFloat>(pgaw: &[T]) -> Result<Vec<T>> {
    let mut out = Vec::with_capacity(pgaw.len());
    for &w in pgaw {
        let wf = w.to_f64();
        out.push(T::from_f64(if wf.is_finite() && wf > 0.0 {
            cell_area_km2_from_pgaw(wf)
        } else {
            f64::NAN
        }));
    }
    Ok(out)
}

/// Price & Rind (1994) cloud-to-ground flash fraction polynomial (`culight.F90:421-427,442-448`).
#[inline(always)]
fn price_rind_1994_ctg_fraction(cold_depth_km: f64, poly: [f64; 5], clamp_nonneg: bool) -> f64 {
    let d = cold_depth_km;
    let d2 = d * d;
    let d3 = d2 * d;
    let d4 = d2 * d2;
    let denom = poly[4] * d4 + poly[3] * d3 + poly[2] * d2 + poly[1] * d + poly[0];
    let frac = if denom == 0.0 { 0.0 } else { 1.0 / denom };
    if clamp_nonneg {
        frac.max(0.0)
    } else {
        frac
    }
}

#[inline]
fn validate_level_bounds(
    caller: &str,
    kcbot: Option<&[u32]>,
    kctop: &[u32],
    nlev: usize,
) -> Result<()> {
    for (name, opt) in [("kctop", Some(kctop)), ("kcbot", kcbot)] {
        if let Some(s) = opt {
            for (j, &idx) in s.iter().enumerate() {
                if idx != NO_LEVEL_U32 && (idx as usize) >= nlev {
                    return Err(FullposError::InvalidArgument(format!(
                        "{caller}: {name}[{j}]={idx} >= nlev={nlev}"
                    )));
                }
            }
        }
    }
    Ok(())
}

#[derive(Debug, Clone, Copy, Default)]
struct LightningColState {
    area_km2: f64,
    cape: f64,
    p_sfc: f64,
    prev_p_half: f64,
    prev_geoh: f64,
    geoh_sfc: f64,
    geof_lowest: f64,
    geof_cbot: f64,
    geoh_cbot_bot: f64,
    geoh_ctop_bot: f64,
    geoh_freez_bot: f64,
    pprecmx: f64,
    pice: f64,
    w_sum: f64,
    w_depth: f64,
    pcharge: f64,
    pfplcl_sfc: f64,
    pfplcn_sfc: f64,
    kcbot: u32,
    kctop: u32,
    k_freez15: i32,
    flags: u8,
    done: u8,
}

impl LightningColState {
    #[inline]
    fn init(
        pgaw: f64,
        cape: f64,
        p_sfc: f64,
        geoh_sfc: f64,
        ldcum: bool,
        ldland: bool,
        kcbot: u32,
        kctop: u32,
    ) -> Self {
        let active = ldcum && kctop != NO_LEVEL_U32 && kcbot != NO_LEVEL_U32 && kctop <= kcbot;
        let invalid = !pgaw.is_finite()
            || pgaw <= 0.0
            || !p_sfc.is_finite()
            || p_sfc <= 0.0
            || !geoh_sfc.is_finite()
            || (active && !cape.is_finite());
        let flags = u8::from(ldland)
            | if active { FLAG_ACTIVE } else { 0 }
            | if invalid { FLAG_POISONED } else { 0 };
        Self {
            area_km2: if invalid {
                f64::NAN
            } else {
                cell_area_km2_from_pgaw(pgaw)
            },
            cape,
            p_sfc,
            prev_p_half: p_sfc,
            prev_geoh: geoh_sfc,
            geoh_sfc,
            geoh_cbot_bot: geoh_sfc,
            geoh_ctop_bot: geoh_sfc,
            geoh_freez_bot: geoh_sfc,
            kcbot,
            kctop,
            k_freez15: -1,
            flags,
            done: u8::from(!active || invalid),
            ..Default::default()
        }
    }

    #[inline]
    fn reset_col(&mut self) {
        let active = (self.flags & FLAG_ACTIVE) != 0;
        let poisoned = self.area_km2.is_nan()
            || !self.p_sfc.is_finite()
            || self.p_sfc <= 0.0
            || !self.geoh_sfc.is_finite()
            || (active && !self.cape.is_finite());
        *self = Self {
            area_km2: self.area_km2,
            cape: self.cape,
            p_sfc: self.p_sfc,
            prev_p_half: self.p_sfc,
            prev_geoh: self.geoh_sfc,
            geoh_sfc: self.geoh_sfc,
            geoh_cbot_bot: self.geoh_sfc,
            geoh_ctop_bot: self.geoh_sfc,
            geoh_freez_bot: self.geoh_sfc,
            kcbot: self.kcbot,
            kctop: self.kctop,
            k_freez15: -1,
            flags: (self.flags & (FLAG_LAND | FLAG_ACTIVE))
                | if poisoned { FLAG_POISONED } else { 0 },
            done: u8::from(!active || poisoned),
            ..Default::default()
        };
    }
}

#[derive(Debug, Clone)]
struct LightningStreamCore {
    nlev: usize,
    ncol: usize,
    mode: LightningMode,
    expected_k_stop: usize,
    done_count: usize,
    consumed: bool,
    lmfpen: bool,
    constants: Option<ThermodynamicConstants>,
    conv_constants: Option<ConvectionConstants>,
    p_sfc_init: Vec<f64>,
    geoh_sfc_init: Vec<f64>,
    last_p: Vec<f64>,
    last_p_half: Vec<f64>,
    last_geoh: Vec<f64>,
    last_geof: Vec<f64>,
    cols: Vec<LightningColState>,
}

impl LightningStreamCore {
    #[allow(clippy::too_many_arguments)]
    fn new_ref(
        nlev: usize,
        ncol: usize,
        mode: LightningMode,
        p_sfc: FloatSliceRef<'_>,
        geoh_sfc: FloatSliceRef<'_>,
        pgaw: FloatSliceRef<'_>,
        cape: FloatSliceRef<'_>,
        ldcum: &[bool],
        ldland: &[bool],
        kcbot: &[u32],
        kctop: &[u32],
        constants: Option<&ThermodynamicConstants>,
        conv_constants: Option<&ConvectionConstants>,
    ) -> Result<Self> {
        verify_nlev_min("StreamingLightningAccumulator::new", nlev, 1)?;
        for &(name, s) in &[
            ("p_sfc", p_sfc),
            ("geoh_sfc", geoh_sfc),
            ("pgaw", pgaw),
            ("cape", cape),
        ] {
            if s.len() != ncol {
                return Err(FullposError::InvalidArgument(format!(
                    "expected {name} length {ncol}, got {}",
                    s.len()
                )));
            }
        }
        verify_all_lens(&[("ldcum", ldcum), ("ldland", ldland)], ncol)?;
        verify_all_lens(&[("kcbot", kcbot), ("kctop", kctop)], ncol)?;
        validate_level_bounds(
            "StreamingLightningAccumulator::new",
            Some(kcbot),
            kctop,
            nlev,
        )?;

        if let Some(c) = constants {
            c.validate()?;
        }
        if let Some(cc) = conv_constants {
            cc.validate()?;
        }
        let lmfpen = conv_constants.map_or(true, |cc| cc.lmfpen);
        let cols: Vec<LightningColState> = (0..ncol)
            .map(|j| {
                LightningColState::init(
                    pgaw.get_f64(j),
                    cape.get_f64(j),
                    p_sfc.get_f64(j),
                    geoh_sfc.get_f64(j),
                    ldcum[j],
                    ldland[j],
                    kcbot[j],
                    kctop[j],
                )
            })
            .collect();
        let done_count = cols.iter().filter(|c| c.done != 0).count();
        let p_sfc_init: Vec<f64> = (0..ncol)
            .map(|j| {
                let p = p_sfc.get_f64(j);
                if p.is_finite() && p > 0.0 {
                    p
                } else {
                    f64::NAN
                }
            })
            .collect();
        let geoh_sfc_init: Vec<f64> = (0..ncol).map(|j| geoh_sfc.get_f64(j)).collect();

        Ok(Self {
            nlev,
            ncol,
            mode,
            expected_k_stop: nlev,
            done_count,
            consumed: false,
            lmfpen,
            constants: constants.copied(),
            conv_constants: conv_constants.copied(),
            last_p: vec![f64::NAN; ncol],
            last_p_half: p_sfc_init.clone(),
            last_geoh: geoh_sfc_init.clone(),
            last_geof: vec![f64::NAN; ncol],
            p_sfc_init,
            geoh_sfc_init,
            cols,
        })
    }

    #[inline]
    fn all_done(&self) -> bool {
        self.ncol == 0 || self.done_count >= self.ncol
    }

    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    fn feed_chunk_ref(
        &mut self,
        p: FloatSliceRef<'_>,
        t: FloatSliceRef<'_>,
        plu: FloatSliceRef<'_>,
        pmfu: FloatSliceRef<'_>,
        p_half_top: FloatSliceRef<'_>,
        geoh_top: FloatSliceRef<'_>,
        geof: FloatSliceRef<'_>,
        pfplcl_bot: FloatSliceRef<'_>,
        pfplcn_bot: FloatSliceRef<'_>,
        pqpfroz: Option<FloatSliceRef<'_>>,
        k_start: usize,
        k_stop: usize,
    ) -> Result<bool> {
        ensure_not_consumed(self.consumed)?;
        if k_start >= k_stop || k_stop > self.nlev {
            return Err(FullposError::InvalidArgument(format!(
                "StreamingLightningAccumulator::feed_chunk: invalid chunk range [{k_start}, {k_stop}) for nlev={}",
                self.nlev
            )));
        }
        if k_stop != self.expected_k_stop {
            return Err(FullposError::InvalidArgument(format!(
                "StreamingLightningAccumulator::feed_chunk: bottom-up streaming requires k_stop={}, got {k_stop}",
                self.expected_k_stop
            )));
        }
        let chunk_levels = k_stop - k_start;
        let expected_len = chunk_levels.checked_mul(self.ncol).ok_or_else(|| {
            FullposError::InvalidArgument(
                "StreamingLightningAccumulator::feed_chunk: chunk size overflow".to_string(),
            )
        })?;
        for &(name, s) in &[
            ("p", p),
            ("t", t),
            ("plu", plu),
            ("pmfu", pmfu),
            ("p_half_top", p_half_top),
            ("geoh_top", geoh_top),
            ("geof", geof),
            ("pfplcl_bot", pfplcl_bot),
            ("pfplcn_bot", pfplcn_bot),
        ] {
            if s.len() != expected_len {
                return Err(FullposError::InvalidArgument(format!(
                    "expected {name} length {expected_len}, got {}",
                    s.len()
                )));
            }
        }
        if let Some(qpf) = pqpfroz {
            if qpf.len() != expected_len {
                return Err(FullposError::InvalidArgument(format!(
                    "expected pqpfroz length {expected_len}, got {}",
                    qpf.len()
                )));
            }
        }

        if self.mode == LightningMode::Lopez2016 && !self.lmfpen && pqpfroz.is_none() {
            return Err(FullposError::InvalidArgument(
                "StreamingLightningAccumulator::feed_chunk requires pqpfroz when mode=Lopez2016 and lmfpen=false"
                    .to_string(),
            ));
        }
        let _ = validate_and_update_bottom_up_chunks(
            "StreamingLightningAccumulator::feed_chunk",
            k_start,
            chunk_levels,
            self.ncol,
            &mut [
                BottomUpOrderField {
                    name: "p",
                    slice: p,
                    last_finite: &mut self.last_p,
                    order: VerticalOrder::Pressure,
                },
                BottomUpOrderField {
                    name: "p_half_top",
                    slice: p_half_top,
                    last_finite: &mut self.last_p_half,
                    order: VerticalOrder::HalfLevelPressure,
                },
                BottomUpOrderField {
                    name: "geoh_top",
                    slice: geoh_top,
                    last_finite: &mut self.last_geoh,
                    order: VerticalOrder::Geopotential,
                },
                BottomUpOrderField {
                    name: "geof",
                    slice: geof,
                    last_finite: &mut self.last_geof,
                    order: VerticalOrder::Geopotential,
                },
            ],
        )?;

        self.expected_k_stop = k_start;
        if self.all_done() {
            return Ok(true);
        }

        let slices = ChunkSlices {
            p,
            t,
            plu,
            pmfu,
            p_half_top,
            geoh_top,
            geof,
            pfplcl_bot,
            pfplcn_bot,
            pqpfroz,
        };
        let newly_done = dispatch_conv!(
            self.constants.as_ref(),
            self.conv_constants.as_ref(),
            |tc, cc| {
                macro_rules! run_mode {
                    ($m:expr) => {
                        feed_lightning_mode::<$m, true, _, _>(
                            &mut self.cols,
                            self.nlev,
                            self.ncol,
                            slices,
                            k_start,
                            chunk_levels,
                            tc,
                            cc,
                        )
                    };
                }
                match self.mode {
                    LightningMode::Lopez2005V1 => run_mode!(1),
                    LightningMode::Lopez2005V2 => run_mode!(2),
                    LightningMode::Lopez2005V3 => run_mode!(3),
                    LightningMode::Meijer2001 => run_mode!(4),
                    LightningMode::PriceRind1993 => run_mode!(5),
                    LightningMode::Lopez2016 if cc.lmfpen() => run_mode!(6),
                    LightningMode::Lopez2016 => feed_lightning_mode::<6, false, _, _>(
                        &mut self.cols,
                        self.nlev,
                        self.ncol,
                        slices,
                        k_start,
                        chunk_levels,
                        tc,
                        cc,
                    ),
                    LightningMode::Grewe2001 => run_mode!(7),
                    LightningMode::AllenPickering2002 => run_mode!(8),
                }
            }
        );
        self.done_count += newly_done;
        Ok(self.all_done())
    }

    fn reset(&mut self) {
        self.expected_k_stop = self.nlev;
        self.consumed = false;
        self.done_count = 0;
        self.last_p.fill(f64::NAN);
        self.last_p_half.copy_from_slice(&self.p_sfc_init);
        self.last_geoh.copy_from_slice(&self.geoh_sfc_init);
        self.last_geof.fill(f64::NAN);
        for c in &mut self.cols {
            c.reset_col();
            self.done_count += c.done as usize;
        }
    }
}

/// Bottom-up `O(ncol)` streaming accumulator for ECMWF OpenIFS CY49R1 `CULIGHT`
/// lightning flash density (`NLIMODE = 1..=8`).
#[derive(Debug, Clone)]
pub struct StreamingLightningAccumulator<T: FullposFloat> {
    core: LightningStreamCore,
    _marker: core::marker::PhantomData<T>,
}

impl<T: FullposFloat> StreamingLightningAccumulator<T> {
    /// Construct a new [`StreamDirection::BottomUp`] lightning flash accumulator.
    #[allow(clippy::too_many_arguments)]
    #[inline(always)]
    pub fn new(
        nlev: usize,
        ncol: usize,
        mode: LightningMode,
        p_sfc: &[T],
        geoh_sfc: &[T],
        pgaw: &[T],
        cape: &[T],
        ldcum: &[bool],
        ldland: &[bool],
        kcbot: &[u32],
        kctop: &[u32],
        constants: Option<&ThermodynamicConstants>,
        conv_constants: Option<&ConvectionConstants>,
    ) -> Result<Self> {
        Ok(Self {
            core: LightningStreamCore::new_ref(
                nlev,
                ncol,
                mode,
                T::as_float_slice(p_sfc),
                T::as_float_slice(geoh_sfc),
                T::as_float_slice(pgaw),
                T::as_float_slice(cape),
                ldcum,
                ldland,
                kcbot,
                kctop,
                constants,
                conv_constants,
            )?,
            _marker: core::marker::PhantomData,
        })
    }

    /// Return the vertical ingestion direction (`StreamDirection::BottomUp`).
    #[inline]
    pub const fn direction(&self) -> StreamDirection {
        StreamDirection::BottomUp
    }

    /// Return total vertical level count `nlev`.
    #[inline]
    pub const fn nlev(&self) -> usize {
        self.core.nlev
    }

    /// Return horizontal column count `ncol`.
    #[inline]
    pub const fn ncol(&self) -> usize {
        self.core.ncol
    }

    /// Return the configured [`LightningMode`] (`NLIMODE = 1..=8`).
    #[inline]
    pub const fn mode(&self) -> LightningMode {
        self.core.mode
    }

    /// Return `true` when all columns have finished or `ncol == 0`.
    #[inline]
    pub fn all_done(&self) -> bool {
        self.core.all_done()
    }

    /// Ingest a contiguous vertical chunk `[k_start, k_stop)` in bottom-up order
    /// (`k_stop == nlev` on the first chunk down to `k_start == 0`).
    ///
    /// Returns `Ok(true)` once all columns have finished (permitting early exit on
    /// remaining upper chunks when `mode >= 6` or no active convection remains).
    #[allow(clippy::too_many_arguments)]
    #[inline(always)]
    pub fn feed_chunk(
        &mut self,
        p: &[T],
        t: &[T],
        plu: &[T],
        pmfu: &[T],
        p_half_top: &[T],
        geoh_top: &[T],
        geof: &[T],
        pfplcl_bot: &[T],
        pfplcn_bot: &[T],
        pqpfroz: Option<&[T]>,
        k_start: usize,
        k_stop: usize,
    ) -> Result<bool> {
        self.core.feed_chunk_ref(
            T::as_float_slice(p),
            T::as_float_slice(t),
            T::as_float_slice(plu),
            T::as_float_slice(pmfu),
            T::as_float_slice(p_half_top),
            T::as_float_slice(geoh_top),
            T::as_float_slice(geof),
            T::as_float_slice(pfplcl_bot),
            T::as_float_slice(pfplcn_bot),
            pqpfroz.map(T::as_float_slice),
            k_start,
            k_stop,
        )
    }

    /// Precision-erased variant of [`Self::feed_chunk`] accepting [`FloatSliceRef`] views.
    #[allow(clippy::too_many_arguments)]
    #[inline(always)]
    pub fn feed_chunk_ref(
        &mut self,
        p: FloatSliceRef<'_>,
        t: FloatSliceRef<'_>,
        plu: FloatSliceRef<'_>,
        pmfu: FloatSliceRef<'_>,
        p_half_top: FloatSliceRef<'_>,
        geoh_top: FloatSliceRef<'_>,
        geof: FloatSliceRef<'_>,
        pfplcl_bot: FloatSliceRef<'_>,
        pfplcn_bot: FloatSliceRef<'_>,
        pqpfroz: Option<FloatSliceRef<'_>>,
        k_start: usize,
        k_stop: usize,
    ) -> Result<bool> {
        self.core.feed_chunk_ref(
            p, t, plu, pmfu, p_half_top, geoh_top, geof, pfplcl_bot, pfplcn_bot, pqpfroz, k_start,
            k_stop,
        )
    }
}

#[derive(Clone, Copy)]
struct ChunkSlices<'a> {
    p: FloatSliceRef<'a>,
    t: FloatSliceRef<'a>,
    plu: FloatSliceRef<'a>,
    pmfu: FloatSliceRef<'a>,
    p_half_top: FloatSliceRef<'a>,
    geoh_top: FloatSliceRef<'a>,
    geof: FloatSliceRef<'a>,
    pfplcl_bot: FloatSliceRef<'a>,
    pfplcn_bot: FloatSliceRef<'a>,
    pqpfroz: Option<FloatSliceRef<'a>>,
}

struct LightningRowBufs {
    p: StackScratchBuf<STREAM_TILE_COLS>,
    t: StackScratchBuf<STREAM_TILE_COLS>,
    plu: StackScratchBuf<STREAM_TILE_COLS>,
    pmfu: StackScratchBuf<STREAM_TILE_COLS>,
    ph: StackScratchBuf<STREAM_TILE_COLS>,
    gh: StackScratchBuf<STREAM_TILE_COLS>,
    gf: StackScratchBuf<STREAM_TILE_COLS>,
    pr: StackScratchBuf<STREAM_TILE_COLS>,
    ps: StackScratchBuf<STREAM_TILE_COLS>,
    qpf: StackScratchBuf<STREAM_TILE_COLS>,
}

impl LightningRowBufs {
    fn new() -> Self {
        Self {
            p: StackScratchBuf::new(),
            t: StackScratchBuf::new(),
            plu: StackScratchBuf::new(),
            pmfu: StackScratchBuf::new(),
            ph: StackScratchBuf::new(),
            gh: StackScratchBuf::new(),
            gf: StackScratchBuf::new(),
            pr: StackScratchBuf::new(),
            ps: StackScratchBuf::new(),
            qpf: StackScratchBuf::new(),
        }
    }
}

struct LightningRowRefs<'a> {
    p: &'a [f64],
    t: &'a [f64],
    plu: &'a [f64],
    pmfu: &'a [f64],
    ph: &'a [f64],
    gh: &'a [f64],
    gf: &'a [f64],
    pr: &'a [f64],
    ps: &'a [f64],
    qpf: Option<&'a [f64]>,
}

#[inline(never)]
fn read_lightning_row<'a>(
    s: ChunkSlices<'a>,
    base: usize,
    w: usize,
    need_qpf: bool,
    bufs: &'a mut LightningRowBufs,
) -> LightningRowRefs<'a> {
    LightningRowRefs {
        p: s.p.read_slice_f64(base, w, &mut bufs.p),
        t: s.t.read_slice_f64(base, w, &mut bufs.t),
        plu: s.plu.read_slice_f64(base, w, &mut bufs.plu),
        pmfu: s.pmfu.read_slice_f64(base, w, &mut bufs.pmfu),
        ph: s.p_half_top.read_slice_f64(base, w, &mut bufs.ph),
        gh: s.geoh_top.read_slice_f64(base, w, &mut bufs.gh),
        gf: s.geof.read_slice_f64(base, w, &mut bufs.gf),
        pr: s.pfplcl_bot.read_slice_f64(base, w, &mut bufs.pr),
        ps: s.pfplcn_bot.read_slice_f64(base, w, &mut bufs.ps),
        qpf: if need_qpf {
            s.pqpfroz.map(|q| q.read_slice_f64(base, w, &mut bufs.qpf))
        } else {
            None
        },
    }
}

#[allow(clippy::too_many_arguments)]
fn feed_lightning_mode<
    const MODE: u8,
    const LMFPEN: bool,
    C: ThermoConstSource,
    K: ConvectionConstSource,
>(
    cols: &mut [LightningColState],
    nlev: usize,
    ncol: usize,
    s: ChunkSlices<'_>,
    k_start: usize,
    chunk_levels: usize,
    tc: C,
    cc: K,
) -> usize {
    let (z1g, rd, rtt) = (1.0 / tc.g(), tc.rd(), tc.t_ref());
    let (zgeo2km, t_m15, t_m25) = (0.001 * z1g, rtt - 15.0, rtt - 25.0);
    let (rticecu_off, inv_rticecu) = (cc.rticecu_offset(), cc.inv_rticecu_span());
    let (cbase_max_limit, precmx_min) = (cc.ligh_cbase_max_km() / cc.rplrg(), cc.ligh_precmx_min());
    let (land_beta, sea_beta) = (cc.ligh_land_beta(), cc.ligh_sea_beta());
    let (inv_graup_fall, inv_snow_fall) =
        (1.0 / cc.ligh_graup_fall_ms(), 1.0 / cc.ligh_snow_fall_ms());

    let (par, tile_cols) = adaptive_tile_plan(ncol, ncol.saturating_mul(chunk_levels));
    let run_tile = |(tile_idx, cols_tile): (usize, &mut [LightningColState])| -> usize {
        let start = tile_idx * tile_cols;
        let w = cols_tile.len();
        let mut active_in_tile = cols_tile.iter().filter(|c| c.done == 0).count();
        if active_in_tile == 0 {
            return 0;
        }
        let mut tile_done = 0usize;
        let mut bufs = LightningRowBufs::new();

        for lk in (0..chunk_levels).rev() {
            if active_in_tile == 0 {
                break;
            }
            let k_glob = k_start + lk;
            let base = lk * ncol + start;
            let row = read_lightning_row(s, base, w, MODE == 6 && !LMFPEN, &mut bufs);
            let p_row = row.p;
            let t_row = row.t;
            let plu_row = row.plu;
            let pmfu_row = row.pmfu;
            let ph_row = row.ph;
            let gh_row = row.gh;
            let gf_row = row.gf;
            let pr_row = row.pr;
            let ps_row = row.ps;
            let qpf_row = row.qpf;

            for (lj, c) in cols_tile.iter_mut().enumerate() {
                if c.done != 0 {
                    continue;
                }
                let (pk, tk, pluk, pmfuk) = (p_row[lj], t_row[lj], plu_row[lj], pmfu_row[lj]);
                let (ph_top, gh_top, gf) = (ph_row[lj], gh_row[lj], gf_row[lj]);
                let (pr_bot, ps_bot) = (pr_row[lj], ps_row[lj]);
                let qpf_k = qpf_row.map_or(0.0, |q| q[lj]);
                if !pk.is_finite()
                    || !tk.is_finite()
                    || !pluk.is_finite()
                    || !pmfuk.is_finite()
                    || !(ph_top >= 0.0 && ph_top <= c.prev_p_half && c.prev_p_half < f64::INFINITY)
                    || !gh_top.is_finite()
                    || !gf.is_finite()
                    || !pr_bot.is_finite()
                    || !ps_bot.is_finite()
                    || !qpf_k.is_finite()
                    || pk <= 0.0
                    || tk <= 0.0
                {
                    c.flags |= FLAG_POISONED;
                    c.done = 1;
                    tile_done += 1;
                    active_in_tile -= 1;
                    continue;
                }

                let dp = c.prev_p_half - ph_top;
                let gh_bot = c.prev_geoh;
                let dz_geo = gh_top - gh_bot;

                if k_glob == nlev - 1 {
                    c.geof_lowest = gf;
                    c.pfplcl_sfc = pr_bot;
                    c.pfplcn_sfc = ps_bot;
                }

                if (c.flags & FLAG_HAS_FREEZ) == 0 && tk <= rtt {
                    c.flags |= FLAG_HAS_FREEZ;
                    c.geoh_freez_bot = gh_bot;
                }

                let kcbot = c.kcbot as usize;
                let kctop = c.kctop as usize;

                if MODE == 6
                    && (c.flags & FLAG_HAS_FREEZ) != 0
                    && (c.flags & FLAG_ABOVE_FREEZ25) == 0
                    && k_glob <= kcbot
                    && k_glob >= kctop
                {
                    let beta = if (c.flags & FLAG_LAND) != 0 {
                        land_beta
                    } else {
                        sea_beta
                    };
                    let (zqgraup, zqsnow) = if LMFPEN {
                        let zrho = pk / (rd * tk);
                        let zpfrozen = ps_bot.max(0.0);
                        (
                            beta * zpfrozen * inv_graup_fall / zrho,
                            (1.0 - beta) * zpfrozen * inv_snow_fall / zrho,
                        )
                    } else {
                        (beta * qpf_k, (1.0 - beta) * qpf_k)
                    };
                    c.pcharge += zqgraup * (pluk.max(0.0) + zqsnow) * dp * z1g;
                }

                if (c.flags & FLAG_HAS_FREEZ25) == 0 && tk <= t_m25 {
                    c.flags |= FLAG_HAS_FREEZ25 | FLAG_ABOVE_FREEZ25;
                }
                if (c.flags & FLAG_HAS_FREEZ15) == 0 && tk <= t_m15 {
                    c.flags |= FLAG_HAS_FREEZ15;
                    c.k_freez15 = k_glob as i32;
                }

                if k_glob == kcbot {
                    c.geof_cbot = gf;
                    c.geoh_cbot_bot = gh_bot;
                }
                if k_glob == kctop {
                    c.geoh_ctop_bot = gh_bot;
                }
                if k_glob >= kctop && k_glob <= kcbot {
                    let ptot = pr_bot + ps_bot;
                    if (c.flags & FLAG_HAS_PRECMX) == 0 || ptot > c.pprecmx {
                        c.pprecmx = ptot;
                        c.flags |= FLAG_HAS_PRECMX;
                    }
                }

                if MODE <= 3 {
                    let ice_frac = 1.0 - foealfcu_with_span(tk, rtt, rticecu_off, inv_rticecu);
                    c.pice += (pluk * ice_frac).max(0.0) * dp * z1g;
                }
                if (MODE <= 3 || MODE == 7) && k_glob >= kctop && k_glob <= kcbot && pmfuk > 0.0 {
                    let zrho = pk / (rd * tk);
                    c.w_depth += dz_geo;
                    c.w_sum += pmfuk * dz_geo / zrho;
                }

                c.prev_p_half = ph_top;
                c.prev_geoh = gh_top;

                if k_glob <= kctop {
                    let zbashg = (c.geof_cbot - c.geof_lowest) * zgeo2km;
                    let trig_fail = zbashg >= cbase_max_limit || c.pprecmx <= precmx_min;
                    let mode_done = MODE >= 6
                        || (MODE == 4 && (c.flags & FLAG_HAS_FREEZ25) != 0)
                        || (MODE == 5 && (c.flags & FLAG_HAS_FREEZ) != 0);
                    if trig_fail || mode_done {
                        c.done = 1;
                        tile_done += 1;
                        active_in_tile -= 1;
                    }
                }
            }
        }
        tile_done
    };

    if par {
        cols.par_chunks_mut(tile_cols)
            .enumerate()
            .map(run_tile)
            .sum()
    } else {
        cols.chunks_mut(tile_cols).enumerate().map(run_tile).sum()
    }
}

#[inline]
fn finalize_column<C: ThermoConstSource, K: ConvectionConstSource>(
    c: &LightningColState,
    mode: LightningMode,
    tc: C,
    cc: K,
) -> (bool, f64, f64, f64, f64, f64, f64, f64, f64) {
    if (c.flags & FLAG_POISONED) != 0 {
        let n = f64::NAN;
        return (false, n, n, n, n, n, n, n, n);
    }
    let s = INACTIVE_DIAG_SENTINEL;
    if (c.flags & FLAG_ACTIVE) == 0 {
        return (false, 0.0, 0.0, s, 0.0, 0.0, 0.0, s, 0.0);
    }
    let zgeo2km = 0.001 / tc.g();
    let zbashg = (c.geof_cbot - c.geof_lowest) * zgeo2km;
    let pprecmx = c.pprecmx;
    if !(zbashg < (cc.ligh_cbase_max_km() / cc.rplrg()) && pprecmx > cc.ligh_precmx_min()) {
        return (false, 0.0, 0.0, s, pprecmx, 0.0, 0.0, s, 0.0);
    }

    let ldland = (c.flags & FLAG_LAND) != 0;
    let has_freez = (c.flags & FLAG_HAS_FREEZ) != 0;
    let has_freez15 = (c.flags & FLAG_HAS_FREEZ15) != 0;
    let has_freez25 = (c.flags & FLAG_HAS_FREEZ25) != 0;
    let pctoph = ((c.geoh_ctop_bot - c.geoh_cbot_bot) * zgeo2km).max(0.0);
    let pcdepth = if has_freez {
        ((c.geoh_ctop_bot - c.geoh_freez_bot) * zgeo2km)
            .max(0.0)
            .min(pctoph)
    } else {
        0.0
    };
    let pwmfu = if (mode.as_u8() <= 3 || mode == LightningMode::Grewe2001) && c.w_depth > 0.0 {
        c.w_sum / c.w_depth
    } else {
        s
    };
    let pice = if mode.as_u8() <= 3 { c.pice } else { 0.0 };
    let pcharge = if mode == LightningMode::Lopez2016 {
        c.pcharge
    } else {
        0.0
    };
    let (mut pligh_tot, mut pligh_ctg) = (0.0, 0.0);

    match mode {
        LightningMode::Lopez2005V1
            if pcdepth > cc.ligh_cold_depth_min()
                && (pctoph - pcdepth) > cc.ligh_lopez1_warm_depth_min_km()
                && pwmfu > 0.0 =>
        {
            pligh_tot = (if ldland {
                cc.ligh_lopez1_land_coeff()
            } else {
                cc.ligh_lopez1_sea_coeff()
            }) * pice
                * pwmfu
                * pcdepth;
        }
        LightningMode::Lopez2005V2
            if pcdepth > cc.ligh_cold_depth_min()
                && (pctoph - pcdepth) > cc.ligh_lopez2_warm_depth_min_km()
                && pctoph > cc.ligh_lopez2_cdepth_min_km()
                && pwmfu > cc.ligh_lopez2_w_min_ms() =>
        {
            pligh_tot = (if ldland {
                cc.ligh_lopez2_land_coeff()
            } else {
                cc.ligh_lopez2_sea_coeff()
            }) * pice
                * pwmfu
                * pcdepth;
        }
        LightningMode::Lopez2005V3
            if pcdepth > cc.ligh_cold_depth_min()
                && (pctoph - pcdepth) > cc.ligh_lopez3_warm_depth_min_km()
                && pctoph > cc.ligh_lopez3_cdepth_min_km()
                && pwmfu > cc.ligh_lopez3_w_min_ms() =>
        {
            pligh_tot = (if ldland {
                cc.ligh_lopez3_land_coeff()
            } else {
                cc.ligh_lopez3_sea_coeff()
            }) * (pice * pcdepth).powi(2)
                * pwmfu.sqrt();
        }
        LightningMode::Meijer2001 if pctoph > cc.ligh_meijer_cdepth_min_km() && has_freez25 => {
            let base = cc.ligh_meijer_flash_scale() * c.pfplcl_sfc * 1.0e-9 * RDAYI;
            pligh_tot = if ldland {
                base
            } else {
                cc.ligh_meijer_sea_factor() * base
            };
        }
        LightningMode::PriceRind1993 if has_freez => {
            let scale = 1440.0 / c.area_km2;
            pligh_tot = scale
                * if ldland {
                    cc.ligh_pr93_land_coeff() * pctoph.powf(cc.ligh_pr93_land_exp())
                } else {
                    cc.ligh_pr93_sea_coeff() * pctoph.powf(cc.ligh_pr93_sea_exp())
                };
        }
        LightningMode::Lopez2016 => {
            let zcbaseh = ((c.geoh_cbot_bot - c.geoh_sfc) * zgeo2km).max(0.0);
            if pctoph > cc.ligh_cdepth_min()
                && c.cape > cc.ligh_cape_min()
                && zcbaseh > cc.ligh_cbase_min_km()
                && has_freez15
                && (c.kctop as i32) < c.k_freez15
                && pcdepth > cc.ligh_cold_depth_min()
            {
                let area_fac = 1.0_f64
                    .min((c.area_km2.sqrt() / cc.ligh_area_ref_scale()).powf(cc.ligh_area_exp()));
                let h_eff = zcbaseh.min(cc.ligh_zhbmax_km());
                pligh_tot =
                    cc.ligh_charge_scale() * area_fac * pcharge * c.cape.sqrt() * h_eff * h_eff;
            }
        }
        LightningMode::Grewe2001 if pwmfu > 0.0 => {
            pligh_tot = cc.ligh_grewe_coeff()
                * (pwmfu * (pctoph * 1000.0).sqrt()).powf(cc.ligh_grewe_exp())
                * (1440.0 / c.area_km2);
        }
        LightningMode::AllenPickering2002 => {
            let p = ((c.pfplcl_sfc + c.pfplcn_sfc) * 86400.0).min(cc.ligh_ap_precip_cap_mm_day());
            if p > cc.ligh_ap_precip_min_mm_day() {
                let (p2, p3, p4) = (p * p, p * p * p, p * p * p * p);
                let poly_c = if ldland {
                    cc.ligh_ap_land_poly()
                } else {
                    cc.ligh_ap_ocean_poly()
                };
                let poly =
                    poly_c[0] + poly_c[1] * p + poly_c[2] * p2 + poly_c[3] * p3 + poly_c[4] * p4;
                pligh_ctg = poly.max(0.0) * (1440.0 / cc.ligh_ap_area_ref_km2());
                let zcolddpt = pcdepth.max(cc.ligh_ap_cold_depth_min_km());
                let zpctg = if zcolddpt < cc.ligh_ap_cold_depth_cg_thresh_km() {
                    price_rind_1994_ctg_fraction(zcolddpt, cc.ligh_pr94_cg_poly(), true)
                } else {
                    cc.ligh_ap_cg_min_frac()
                };
                pligh_tot = pligh_ctg / zpctg;
            }
        }
        _ => {}
    }

    if mode != LightningMode::AllenPickering2002 {
        pligh_ctg = if pcdepth > cc.ligh_pr94_cold_depth_min_km()
            && pcdepth < cc.ligh_pr94_cold_depth_max_km()
        {
            price_rind_1994_ctg_fraction(pcdepth, cc.ligh_pr94_cg_poly(), false) * pligh_tot
        } else {
            pligh_tot
        };
    }

    (
        true, pligh_tot, pligh_ctg, pctoph, pprecmx, pice, pcdepth, pwmfu, pcharge,
    )
}

impl<T: FullposFloat> StreamingAccumulator for StreamingLightningAccumulator<T> {
    type Output = LightningBatch<T>;

    fn estimate_memory_bytes(&self, chunk_levels: usize) -> Result<StreamingMemoryEstimate> {
        let state_bytes = (self.core.cols.len() * core::mem::size_of::<LightningColState>()) as u64;
        let n_inputs: u64 = if self.core.mode == LightningMode::Lopez2016 && !self.core.lmfpen {
            10
        } else {
            9
        };
        let per_level_input_bytes = (self.core.ncol as u64)
            .saturating_mul(n_inputs)
            .saturating_mul(core::mem::size_of::<T>() as u64);
        let tile_scratch_bytes =
            (fullpos_core::active_rayon_threads().max(1) as u64) * (STREAM_TILE_COLS as u64) * 32;
        StreamingMemoryEstimate::new(
            self.core.ncol,
            self.core.nlev,
            chunk_levels,
            state_bytes,
            per_level_input_bytes,
            tile_scratch_bytes,
        )
    }

    fn reset(&mut self) {
        self.core.reset();
    }

    fn finalize(&self) -> Result<Self::Output> {
        ensure_not_consumed(self.core.consumed)?;
        let n = self.core.ncol;
        let mut out = LightningBatch {
            ldlinox: Vec::with_capacity(n),
            flash_total: Vec::with_capacity(n),
            flash_ctg: Vec::with_capacity(n),
            ctop_height_km: Vec::with_capacity(n),
            precip_max: Vec::with_capacity(n),
            cloud_ice_kg_m2: Vec::with_capacity(n),
            cold_depth_km: Vec::with_capacity(n),
            mean_updraft_w: Vec::with_capacity(n),
            charge_rate: Vec::with_capacity(n),
        };
        dispatch_conv!(
            self.core.constants.as_ref(),
            self.core.conv_constants.as_ref(),
            |tc, cc| {
                for c in &self.core.cols {
                    let r = finalize_column(c, self.core.mode, tc, cc);
                    out.ldlinox.push(r.0);
                    out.flash_total.push(T::from_f64(r.1));
                    out.flash_ctg.push(T::from_f64(r.2));
                    out.ctop_height_km.push(T::from_f64(r.3));
                    out.precip_max.push(T::from_f64(r.4));
                    out.cloud_ice_kg_m2.push(T::from_f64(r.5));
                    out.cold_depth_km.push(T::from_f64(r.6));
                    out.mean_updraft_w.push(T::from_f64(r.7));
                    out.charge_rate.push(T::from_f64(r.8));
                }
                Ok(out)
            }
        )
    }

    fn finalize_with_consume(&mut self, consume: bool) -> Result<Self::Output> {
        let out = self.finalize()?;
        if consume {
            self.core.consumed = true;
        }
        Ok(out)
    }
}

// ---------------------------------------------------------------------------
// Batch `CULIGHT` entry points
// ---------------------------------------------------------------------------

#[inline]
fn check_full_half_dims(caller: &str, nlev: usize, ncol: usize) -> Result<(usize, usize)> {
    verify_nlev_min(caller, nlev, 1)?;
    let n_full = nlev
        .checked_mul(ncol)
        .ok_or_else(|| FullposError::InvalidArgument(format!("{caller}: nlev * ncol overflow")))?;
    let n_half = (nlev + 1).checked_mul(ncol).ok_or_else(|| {
        FullposError::InvalidArgument(format!("{caller}: (nlev + 1) * ncol overflow"))
    })?;
    Ok((n_full, n_half))
}

/// Diagnose ECMWF OpenIFS CY49R1 `CULIGHT` lightning flash density and auxiliary
/// storm diagnostics over a 3D `(nlev, ncol)` batch with custom constants.
#[allow(clippy::too_many_arguments)]
pub fn diagnose_lightning_batch_with_constants<T: FullposFloat>(
    p: &[T],
    p_half: &[T],
    geoh: &[T],
    geof: &[T],
    t: &[T],
    plu: &[T],
    pmfu: &[T],
    pfplcl: &[T],
    pfplcn: &[T],
    pqpfroz: Option<&[T]>,
    pgaw: &[T],
    cape: &[T],
    ldcum: &[bool],
    ldland: &[bool],
    kcbot: &[u32],
    kctop: &[u32],
    nlev: usize,
    ncol: usize,
    mode: LightningMode,
    constants: Option<&ThermodynamicConstants>,
    conv_constants: Option<&ConvectionConstants>,
) -> Result<LightningBatch<T>> {
    let (n_full, n_half) =
        check_full_half_dims("diagnose_lightning_batch_with_constants", nlev, ncol)?;
    verify_all_lens(
        &[
            ("p", p),
            ("geof", geof),
            ("t", t),
            ("plu", plu),
            ("pmfu", pmfu),
        ],
        n_full,
    )?;
    verify_all_lens(
        &[
            ("p_half", p_half),
            ("geoh", geoh),
            ("pfplcl", pfplcl),
            ("pfplcn", pfplcn),
        ],
        n_half,
    )?;
    if let Some(qpf) = pqpfroz {
        verify_len("pqpfroz", qpf, n_full)?;
    }
    let mut acc = StreamingLightningAccumulator::new(
        nlev,
        ncol,
        mode,
        &p_half[n_full..],
        &geoh[n_full..],
        pgaw,
        cape,
        ldcum,
        ldland,
        kcbot,
        kctop,
        constants,
        conv_constants,
    )?;
    acc.feed_chunk(
        p,
        t,
        plu,
        pmfu,
        &p_half[..n_full],
        &geoh[..n_full],
        geof,
        &pfplcl[ncol..],
        &pfplcn[ncol..],
        pqpfroz,
        0,
        nlev,
    )?;
    acc.finalize_with_consume(true)
}

/// Diagnose ECMWF OpenIFS CY49R1 `CULIGHT` lightning flash density with default constants.
#[allow(clippy::too_many_arguments)]
pub fn diagnose_lightning_batch<T: FullposFloat>(
    p: &[T],
    p_half: &[T],
    geoh: &[T],
    geof: &[T],
    t: &[T],
    plu: &[T],
    pmfu: &[T],
    pfplcl: &[T],
    pfplcn: &[T],
    pqpfroz: Option<&[T]>,
    pgaw: &[T],
    cape: &[T],
    ldcum: &[bool],
    ldland: &[bool],
    kcbot: &[u32],
    kctop: &[u32],
    nlev: usize,
    ncol: usize,
    mode: LightningMode,
    constants: Option<&ThermodynamicConstants>,
) -> Result<LightningBatch<T>> {
    diagnose_lightning_batch_with_constants(
        p, p_half, geoh, geof, t, plu, pmfu, pfplcl, pfplcn, pqpfroz, pgaw, cape, ldcum, ldland,
        kcbot, kctop, nlev, ncol, mode, constants, None,
    )
}

// ---------------------------------------------------------------------------
// `CULINOX` Lightning NOx Emission Kernels (Ott et al. 2010 & TM5 C-shape)
// ---------------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
fn run_culinox_kernel<C: ThermoConstSource, K: ConvectionConstSource, T: FullposFloat>(
    lat_rad: &[T],
    p_half: &[T],
    geoh: &[T],
    geof: &[T],
    t: &[T],
    ldland: &[bool],
    ldlinox: &[bool],
    kctop: &[u32],
    flash_total: &[T],
    flash_ctg: &[T],
    nlev: usize,
    ncol: usize,
    tc: C,
    cc: K,
    out_3d: &mut [T],
    out_2d: &mut [T],
) -> Result<()> {
    let (z1g, rtt) = (1.0 / tc.g(), tc.t_ref());
    let (t_m15, cshape) = (rtt - 15.0, cc.ligh_cshape());
    let conv_factor = cc.ligh_linox_scaling()
        * (cc.ligh_no_molar_mass_kg() * cc.ligh_no_per_j() * cc.ligh_flash_energy_j() / RNAVO)
        / (RDAYI * 1.0e6);
    let (rad_to_deg, k_bl_top) = (180.0 / RPI, nlev.saturating_sub(11));

    let (par, tile_cols) = adaptive_tile_plan(ncol, ncol.saturating_mul(nlev));
    let tiles_3d = split_col_tiles(out_3d, nlev, ncol, tile_cols)?;
    let tiles: Vec<(ColTileMut<'_, T>, &mut [T])> = tiles_3d
        .into_iter()
        .zip(out_2d.chunks_mut(tile_cols))
        .collect();

    let run_tile = |(mut tile_3d, slice_2d): (ColTileMut<'_, T>, &mut [T])| {
        let j0 = tile_3d.col_start();
        let width = tile_3d.width();
        let nan = T::from_f64(f64::NAN);
        for lj in 0..width {
            let j = j0 + lj;
            let (lat, ftot, fctg) = (
                lat_rad[j].to_f64(),
                flash_total[j].to_f64(),
                flash_ctg[j].to_f64(),
            );
            if !lat.is_finite() || !ftot.is_finite() || !fctg.is_finite() {
                slice_2d[lj] = nan;
                tile_3d.fill_col(lj, nan);
                continue;
            }
            if !ldlinox[j] || fctg <= 0.0 {
                continue;
            }

            let k_top = kctop[j] as usize;
            let ph_sfc = p_half[nlev * ncol + j].to_f64();
            let mut valid_col =
                geoh[nlev * ncol + j].is_finite() && ph_sfc >= 0.0 && ph_sfc < f64::INFINITY;
            let mut ph_below = ph_sfc;
            let mut ifreez15: Option<usize> = None;
            if valid_col {
                for k in (0..nlev).rev() {
                    let idx = k * ncol + j;
                    let (tk, ph, gh, gf) = (
                        t[idx].to_f64(),
                        p_half[idx].to_f64(),
                        geoh[idx].to_f64(),
                        geof[idx].to_f64(),
                    );
                    if !tk.is_finite()
                        || !(ph >= 0.0 && ph <= ph_below)
                        || !gh.is_finite()
                        || !gf.is_finite()
                    {
                        valid_col = false;
                        break;
                    }
                    ph_below = ph;
                    if ifreez15.is_none() && tk <= t_m15 {
                        ifreez15 = Some(k);
                    }
                }
            }
            if !valid_col {
                slice_2d[lj] = nan;
                tile_3d.fill_col(lj, nan);
                continue;
            }

            let zno_cg = conv_factor * fctg;
            let zno_ic = conv_factor * (ftot - fctg);
            let pnoemi2d = zno_ic + zno_cg;
            slice_2d[lj] = T::from_f64(pnoemi2d);

            if cshape {
                let kf15 = ifreez15.unwrap_or(k_top).max(k_top);
                let regions = [
                    (
                        k_top,
                        kf15,
                        zno_ic + 0.7 * zno_cg,
                        p_half[(kf15 + 1) * ncol + j].to_f64() - p_half[k_top * ncol + j].to_f64(),
                    ),
                    (
                        kf15,
                        nlev - 1,
                        0.1 * zno_cg,
                        p_half[nlev * ncol + j].to_f64() - p_half[kf15 * ncol + j].to_f64(),
                    ),
                    (
                        k_bl_top,
                        nlev - 1,
                        0.2 * zno_cg,
                        p_half[nlev * ncol + j].to_f64() - p_half[k_bl_top * ncol + j].to_f64(),
                    ),
                ];
                for &(k_lo, k_hi, zno_reg, zdelpc) in &regions {
                    if zdelpc > 0.0 {
                        for k in (k_lo..=k_hi).rev() {
                            let dp =
                                p_half[(k + 1) * ncol + j].to_f64() - p_half[k * ncol + j].to_f64();
                            let cur = tile_3d.get_mut_local(k, lj);
                            *cur = T::from_f64(cur.to_f64() + zno_reg * dp / zdelpc);
                        }
                    }
                }
            } else {
                let zlat = (rad_to_deg * lat).abs();
                let isurf_idx = if zlat >= 35.0 {
                    1
                } else if zlat > 20.0 {
                    0
                } else if ldland[j] {
                    2
                } else {
                    3
                };
                let sfc_z_m = geoh[nlev * ncol + j].to_f64() * z1g;
                let (mut il1, mut zscale) = ((nlev - 1) as isize, 0.0);
                for ihkm in 0..17 {
                    let zasl = ((ihkm + 1) as f64) * 1000.0 + sfc_z_m;
                    let mut best = (0usize, f64::INFINITY);
                    for k in 0..nlev {
                        let d = (geof[k * ncol + j].to_f64() * z1g - zasl).abs();
                        if d < best.1 {
                            best = (k, d);
                        }
                    }
                    let il2 = best.0 as isize;
                    if il2 <= il1 {
                        let zdelh = geoh[il2 as usize * ncol + j].to_f64()
                            - geoh[(il1 as usize + 1) * ncol + j].to_f64();
                        if zdelh != 0.0 {
                            let pct = OTT_2010_PROFILE_PCT[isurf_idx][ihkm] * 0.01;
                            let zno = pct * pnoemi2d;
                            for k in (il2 as usize)..=(il1 as usize) {
                                let w = (geoh[k * ncol + j].to_f64()
                                    - geoh[(k + 1) * ncol + j].to_f64())
                                    / zdelh;
                                zscale += pct * w;
                                tile_3d.set_local(k, lj, T::from_f64(zno * w));
                            }
                        }
                    }
                    il1 = il2 - 1;
                }
                for k in 0..nlev {
                    let cur = tile_3d.get_mut_local(k, lj);
                    *cur = T::from_f64(cur.to_f64() * zscale);
                }
            }
        }
    };
    if par {
        tiles.into_par_iter().for_each(run_tile);
    } else {
        tiles.into_iter().for_each(run_tile);
    }
    Ok(())
}

/// Diagnose ECMWF OpenIFS CY49R1 `CULINOX` 3D and column-integrated lightning NO emissions
/// over a `(nlev, ncol)` batch with custom constants.
#[allow(clippy::too_many_arguments)]
pub fn diagnose_lightning_nox_batch_with_constants<T: FullposFloat>(
    lat_rad: &[T],
    p_half: &[T],
    geoh: &[T],
    geof: &[T],
    t: &[T],
    ldland: &[bool],
    ldlinox: &[bool],
    kctop: &[u32],
    flash_total: &[T],
    flash_ctg: &[T],
    nlev: usize,
    ncol: usize,
    constants: Option<&ThermodynamicConstants>,
    conv_constants: Option<&ConvectionConstants>,
) -> Result<LightningNoxBatch<T>> {
    let (n_full, n_half) =
        check_full_half_dims("diagnose_lightning_nox_batch_with_constants", nlev, ncol)?;
    verify_all_lens(&[("geof", geof), ("t", t)], n_full)?;
    verify_all_lens(&[("p_half", p_half), ("geoh", geoh)], n_half)?;
    verify_all_lens(
        &[
            ("lat_rad", lat_rad),
            ("flash_total", flash_total),
            ("flash_ctg", flash_ctg),
        ],
        ncol,
    )?;
    verify_all_lens(&[("ldland", ldland), ("ldlinox", ldlinox)], ncol)?;
    verify_len("kctop", kctop, ncol)?;
    validate_level_bounds(
        "diagnose_lightning_nox_batch_with_constants",
        None,
        kctop,
        nlev,
    )?;
    validate_top_down_fields(
        "diagnose_lightning_nox_batch_with_constants",
        ncol,
        &[
            ("p_half", p_half, nlev + 1, VerticalOrder::HalfLevelPressure),
            ("geoh", geoh, nlev + 1, VerticalOrder::Geopotential),
            ("geof", geof, nlev, VerticalOrder::Geopotential),
        ],
    )?;

    if conv_constants.is_some_and(|c| c.ligh_cshape) {
        for j in 0..ncol {
            if ldlinox[j] && flash_ctg[j].to_f64() > 0.0 && kctop[j] == NO_LEVEL_U32 {
                return Err(FullposError::InvalidArgument(format!(
                    "diagnose_lightning_nox_batch_with_constants: kctop[{j}] unset with ligh_cshape=true"
                )));
            }
        }
    }

    let mut out = LightningNoxBatch {
        no_emission_3d: vec![T::ZERO; n_full],
        no_emission_2d: vec![T::ZERO; ncol],
    };
    if ncol == 0 {
        return Ok(out);
    }

    dispatch_conv!(constants, conv_constants, |tc, cc| {
        run_culinox_kernel(
            lat_rad,
            p_half,
            geoh,
            geof,
            t,
            ldland,
            ldlinox,
            kctop,
            flash_total,
            flash_ctg,
            nlev,
            ncol,
            tc,
            cc,
            &mut out.no_emission_3d,
            &mut out.no_emission_2d,
        )?;
        Ok(out)
    })
}

/// Diagnose ECMWF OpenIFS CY49R1 `CULINOX` lightning NO emissions with default constants.
#[allow(clippy::too_many_arguments)]
pub fn diagnose_lightning_nox_batch<T: FullposFloat>(
    lat_rad: &[T],
    p_half: &[T],
    geoh: &[T],
    geof: &[T],
    t: &[T],
    ldland: &[bool],
    ldlinox: &[bool],
    kctop: &[u32],
    flash_total: &[T],
    flash_ctg: &[T],
    nlev: usize,
    ncol: usize,
    constants: Option<&ThermodynamicConstants>,
) -> Result<LightningNoxBatch<T>> {
    diagnose_lightning_nox_batch_with_constants(
        lat_rad,
        p_half,
        geoh,
        geof,
        t,
        ldland,
        ldlinox,
        kctop,
        flash_total,
        flash_ctg,
        nlev,
        ncol,
        constants,
        None,
    )
}

/// Coupled ECMWF OpenIFS CY49R1 `CULIGHT` + `CULINOX` lightning flash density and
/// lightning NOx emission diagnostics with custom constants.
#[allow(clippy::too_many_arguments)]
pub fn diagnose_lightning_and_nox_batch_with_constants<T: FullposFloat>(
    p: &[T],
    p_half: &[T],
    geoh: &[T],
    geof: &[T],
    t: &[T],
    plu: &[T],
    pmfu: &[T],
    pfplcl: &[T],
    pfplcn: &[T],
    pqpfroz: Option<&[T]>,
    pgaw: &[T],
    lat_rad: &[T],
    cape: &[T],
    ldcum: &[bool],
    ldland: &[bool],
    kcbot: &[u32],
    kctop: &[u32],
    nlev: usize,
    ncol: usize,
    mode: LightningMode,
    constants: Option<&ThermodynamicConstants>,
    conv_constants: Option<&ConvectionConstants>,
) -> Result<LightningAndNoxBatch<T>> {
    verify_len("lat_rad", lat_rad, ncol)?;
    let lightning = diagnose_lightning_batch_with_constants(
        p,
        p_half,
        geoh,
        geof,
        t,
        plu,
        pmfu,
        pfplcl,
        pfplcn,
        pqpfroz,
        pgaw,
        cape,
        ldcum,
        ldland,
        kcbot,
        kctop,
        nlev,
        ncol,
        mode,
        constants,
        conv_constants,
    )?;
    let nox = diagnose_lightning_nox_batch_with_constants(
        lat_rad,
        p_half,
        geoh,
        geof,
        t,
        ldland,
        &lightning.ldlinox,
        kctop,
        &lightning.flash_total,
        &lightning.flash_ctg,
        nlev,
        ncol,
        constants,
        conv_constants,
    )?;
    Ok(LightningAndNoxBatch { lightning, nox })
}
