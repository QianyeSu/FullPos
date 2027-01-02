//! Single-pass, cache-tiled, Rayon-parallel fused column budget moment accumulator.
//!
//! Accumulates the 18 exact `float64` column moments required for closed-form
//! barotropic wind-correction `(du, dv)` energy and moisture budget reconstruction
//! without allocating any 3D intermediate buffers or whole-chunk `f32 -> f64` copies:
//! - Mass, moisture & enthalpy moments: `m_dry`, `m_q`, `m_lq`, `m_h`, `m_h_storage`
//! - Unadjusted flux moments: `f_dry_{u,v}`, `f_q_{u,v}`, `f_lq_{u,v}`, `f_h_{u,v}`
//! - Kinetic moments: `m_uu`, `m_uv`, `m_vv`, `f_ku`, `f_kv`

#![cfg_attr(
    not(test),
    deny(
        clippy::arithmetic_side_effects,
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        clippy::cast_possible_wrap,
    )
)]

use fullpos_core::streaming::par_for_each_vec;
use fullpos_core::{FullposError, FullposFloat, Result};

use crate::constants::{
    resolve_custom_thermo, CustomThermo, ThermoConstSource, ThermodynamicConstants,
};
use crate::pp_chain::should_parallelize;
use crate::stream_state::{
    ensure_not_consumed, eval_gphpre_layer_fast, reset_vec_with, FloatSlice, FloatSliceIn,
    HalfPressureSeamTracker, HydrostaticStreamState, MergeableAccumulator, RowBuf,
    StreamingAccumulator, StreamingMemoryEstimate,
};
use crate::streaming_column::validate_chunked_half_pressures_with_seam;

const NUM_BUDGET_MOMENTS: usize = 18;

/// Energy and latent-heat thermodynamic formulation for [`StreamingBudgetAccumulator`].
///
/// Controls how sensible enthalpy `h` and specific latent heat `L_v` are evaluated
/// in the column energy and moisture budget integrals:
///
/// - [`BudgetFormulation::Coupled`] (default; Mayer et al. 2017 Eq. 20 / OpenIFS):
///   `h = ((1 - q) * c_pd + q * c_w) * (T - T_0) + Phi`
///   with temperature-dependent latent heat
///   `L_v(T) = L_v0 + (c_pv - c_w) * (T - T_ref)` (`folh(T, 0)`).
///   Appropriate for coupled atmosphere-ocean budgets when surface water enthalpy
///   fluxes `F_p, F_e` are accounted for consistently.
/// - [`BudgetFormulation::Atmospheric`] (Mayer et al. 2017 Eq. 24; Mayer et al. 2021 Eq. 3):
///   `h = (1 - q) * c_pd * (T - T_0) + Phi`
///   with `L_v(T) = L_v0 + (c_pv - c_w) * (T - T_ref)` (`folh(T, 0)`).
///   Self-consistent, `T_0`-independent formulation for pure-atmosphere horizontal
///   energy flux divergence when surface water enthalpy fluxes `F_p, F_e` are omitted.
/// - [`BudgetFormulation::Classic`] (Peixoto & Oort 1992; Trenberth 1997):
///   `h = c_pd * (T - T_0) + Phi`
///   with constant latent heat `L_v = L_v0` (`constants.lv` at `T_ref`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum BudgetFormulation {
    /// Coupled atmosphere-ocean OpenIFS formulation (Mayer et al. 2017 Eq. 20).
    #[default]
    Coupled,
    /// Pure-atmosphere reference-temperature-independent formulation (Mayer et al. 2017 Eq. 24; Mayer et al. 2021 Eq. 3).
    Atmospheric,
    /// Classic dry-air `c_pd` and constant `L_v` formulation (Peixoto & Oort 1992; Trenberth 1997).
    Classic,
}

impl BudgetFormulation {
    /// Parse a formulation name (`"coupled"`, `"atmospheric"`, or `"classic"`, case-insensitive).
    pub fn parse(name: &str) -> Result<Self> {
        let trimmed = name.trim();
        if trimmed.eq_ignore_ascii_case("coupled") {
            Ok(Self::Coupled)
        } else if trimmed.eq_ignore_ascii_case("atmospheric") {
            Ok(Self::Atmospheric)
        } else if trimmed.eq_ignore_ascii_case("classic") {
            Ok(Self::Classic)
        } else {
            Err(FullposError::InvalidArgument(format!(
                "budget formulation must be 'coupled', 'atmospheric', or 'classic', got {name:?}"
            )))
        }
    }

    /// Return the canonical lowercase name of this formulation.
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Coupled => "coupled",
            Self::Atmospheric => "atmospheric",
            Self::Classic => "classic",
        }
    }
}

/// Configuration for [`StreamingBudgetAccumulator`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BudgetConfig {
    /// Divide pressure-thickness integrals by `constants.g` (`true` by default).
    pub divide_by_g: bool,
    /// Skip non-finite layer samples instead of propagating `NaN` (`false` by default).
    pub skipna: bool,
    /// Optional reference temperature `T_0` \[K\] subtracted from `T` in sensible enthalpy
    /// according to [`BudgetFormulation`] (`None` -> `0.0 K`).
    pub enthalpy_reference_temp: Option<f64>,
    /// Input element size in bytes (`4` for `f32`, `8` for `f64`) for pre-flight estimation.
    pub input_itemsize: usize,
    /// Energy and latent-heat formulation (`BudgetFormulation::Coupled` by default).
    pub formulation: BudgetFormulation,
}

impl Default for BudgetConfig {
    fn default() -> Self {
        Self {
            divide_by_g: true,
            skipna: false,
            enthalpy_reference_temp: None,
            input_itemsize: std::mem::size_of::<f32>(),
            formulation: BudgetFormulation::Coupled,
        }
    }
}

impl BudgetConfig {
    /// Return the effective enthalpy reference temperature `T_0` \[K\] (`None` -> `0.0 K`).
    #[inline]
    pub fn effective_enthalpy_reference_temp(self) -> f64 {
        self.enthalpy_reference_temp.unwrap_or(0.0)
    }

    /// Return `true` when two configs are semantically compatible for [`StreamingBudgetAccumulator::merge`].
    #[inline]
    pub(crate) fn is_compatible_for_merge(self, other: Self) -> bool {
        self.divide_by_g == other.divide_by_g
            && self.skipna == other.skipna
            && self.formulation == other.formulation
            && self.effective_enthalpy_reference_temp() == other.effective_enthalpy_reference_temp()
    }
}

/// The 18 exact `float64` column moments produced by [`StreamingBudgetAccumulator::finalize`].
#[derive(Debug, Clone, PartialEq)]
pub struct BudgetMomentResult {
    pub m_dry: Vec<f64>,
    pub m_q: Vec<f64>,
    pub m_lq: Vec<f64>,
    pub m_h: Vec<f64>,
    /// Column internal energy + 3D geopotential storage:
    /// `(1/g) ∫ [h - R_m * T] dp`, where `T` is absolute temperature in K (never
    /// `T - T_0`) and `R_m = (1 - q) * R_d + q * R_v` (via `thermo.r_moist(q)`,
    /// honoring explicit `retv` overrides and matching hydrostatic `Phi` integration).
    ///
    /// Using moist `R_m * T` with absolute `T` enforces the strict Moist First-Law
    /// identity `u + Phi = h - R_m * T`, eliminating water-vapor expansion-work
    /// double-counting while matching hydrostatic `h_sens + Phi_s` exactly for
    /// full columns (`p_top = 0`) and remaining exact for truncated columns
    /// (`p_top > 0`, where the discrete hydrostatic boundary term is
    /// `-p_top * (Phi_top - Phi_s) / g`) and explicit 3D `phi`.
    ///
    /// Exact `T_0`-invariance of `dE/dt + div(F_E)` under dry-mass continuity
    /// (`dM_dry/dt + div(F_dry) = 0`) holds specifically for
    /// [`BudgetFormulation::Atmospheric`]; [`BudgetFormulation::Coupled`] requires
    /// paired surface water enthalpy fluxes `F_e, F_p`, and
    /// [`BudgetFormulation::Classic`] uses total-air `c_pd`. Mayer CDS v1.0
    /// (`derived-reanalysis-energy-moisture-budget`) omits both `-R_d * T_0 * M_dry`
    /// and `-(1/g) ∫ q * R_v * T dp` relative to [`BudgetFormulation::Atmospheric`]
    /// `m_total_storage`.
    pub m_h_storage: Vec<f64>,
    pub f_dry_u: Vec<f64>,
    pub f_dry_v: Vec<f64>,
    pub f_q_u: Vec<f64>,
    pub f_q_v: Vec<f64>,
    pub f_lq_u: Vec<f64>,
    pub f_lq_v: Vec<f64>,
    pub f_h_u: Vec<f64>,
    pub f_h_v: Vec<f64>,
    pub m_uu: Vec<f64>,
    pub m_uv: Vec<f64>,
    pub m_vv: Vec<f64>,
    pub f_ku: Vec<f64>,
    pub f_kv: Vec<f64>,
}

/// Closed-form barotropically adjusted 2D column budgets from [`finalize_budget`].
#[derive(Debug, Clone, PartialEq)]
pub struct FinalizedBudgetResult {
    pub f_dry_u: Vec<f64>,
    pub f_dry_v: Vec<f64>,
    pub f_q_u: Vec<f64>,
    pub f_q_v: Vec<f64>,
    pub f_lq_u: Vec<f64>,
    pub f_lq_v: Vec<f64>,
    pub f_h_u: Vec<f64>,
    pub f_h_v: Vec<f64>,
    pub m_k: Vec<f64>,
    pub f_ku: Vec<f64>,
    pub f_kv: Vec<f64>,
    pub f_total_u: Vec<f64>,
    pub f_total_v: Vec<f64>,
    /// Column total energy storage `m_h_storage + m_lq + m_k`.
    pub m_total_storage: Vec<f64>,
}

/// Shared 64-bit-word bitmask tracking ingested vertical level indices `[0, nlev)`.
#[derive(Debug, Clone, Default)]
pub(crate) struct LevelMask {
    words: Vec<u64>,
}

impl LevelMask {
    pub(crate) fn new(nlev: usize) -> Self {
        Self {
            words: vec![0_u64; nlev.div_ceil(64)],
        }
    }

    pub(crate) fn validate_disjoint_range(
        &self,
        k_start: usize,
        k_stop: usize,
        nlev: usize,
    ) -> Result<()> {
        if k_start >= k_stop || k_stop > nlev {
            return Err(FullposError::InvalidArgument(format!(
                "invalid chunk range [{k_start}, {k_stop}) for nlev={nlev}"
            )));
        }
        for k in k_start..k_stop {
            let word = k >> 6;
            let bit = k & 63;
            if let Some(&w) = self.words.get(word) {
                if (w & (1_u64 << bit)) != 0 {
                    return Err(FullposError::InvalidArgument(format!(
                        "overlapping or duplicate vertical chunk range [{k_start}, {k_stop}) at level {k}"
                    )));
                }
            }
        }
        Ok(())
    }

    pub(crate) fn commit_range(&mut self, k_start: usize, k_stop: usize) {
        for k in k_start..k_stop {
            let word = k >> 6;
            let bit = k & 63;
            if let Some(w) = self.words.get_mut(word) {
                *w |= 1_u64 << bit;
            }
        }
    }

    pub(crate) fn check_disjoint(&self, other: &Self) -> Result<()> {
        if self.words.len() != other.words.len() {
            return Err(FullposError::InvalidArgument(
                "cannot merge accumulators with mismatched vertical level mask length".to_string(),
            ));
        }
        for (&a, &b) in self.words.iter().zip(other.words.iter()) {
            if (a & b) != 0 {
                return Err(FullposError::InvalidArgument(
                    "cannot merge accumulators with overlapping or duplicate vertical chunks"
                        .to_string(),
                ));
            }
        }
        Ok(())
    }

    pub(crate) fn merge_from(&mut self, other: &Self) {
        for (a, &b) in self.words.iter_mut().zip(other.words.iter()) {
            *a |= b;
        }
    }

    pub(crate) fn reset(&mut self) {
        self.words.fill(0);
    }

    pub(crate) fn memory_bytes(&self) -> u64 {
        (self.words.len() as u64).saturating_mul(std::mem::size_of::<u64>() as u64)
    }
}

#[inline]
pub(crate) fn slices_match_f64(a: &[f64], b: &[f64]) -> bool {
    a.len() == b.len()
        && a.iter()
            .zip(b.iter())
            .all(|(&x, &y)| x == y || (x.is_nan() && y.is_nan()))
}

pub(crate) fn hydro_states_match(a: &HydrostaticStreamState, b: &HydrostaticStreamState) -> bool {
    a.is_hybrid() == b.is_hybrid()
        && a.is_reversed() == b.is_reversed()
        && slices_match_f64(a.ak(), b.ak())
        && slices_match_f64(a.bk(), b.bk())
        && slices_match_f64(a.ps(), b.ps())
        && slices_match_f64(a.phis(), b.phis())
}

/// Advance the hydrostatic geopotential by one layer on the default `skipna = false` fast path
/// without touching [`HydroGapState`] or computing layer midpoint pressure.
#[inline(always)]
pub(crate) fn step_hydrostatic_phi_direct(
    tk: f64,
    r_moist: f64,
    lnpr: f64,
    alph: f64,
    phi_b: &mut f64,
) -> f64 {
    if !tk.is_finite() {
        *phi_b = f64::NAN;
        f64::NAN
    } else {
        let rt = r_moist * tk;
        let pk = *phi_b + alph * rt;
        *phi_b += rt * lnpr;
        pk
    }
}

/// Per-column streaming state that reproduces the monolithic `skipna` hydrostatic `NaN`-gap
/// fallback of `column_integral` (`step_hydrostatic_phi_nan_fallback`) across vertical chunks.
///
/// The monolithic path fills a missing layer temperature by interpolating linearly in
/// `ln(p_mid)` between the nearest finite layers above and below (or copies the single finite
/// neighbour when only one side exists). Streaming sweeps bottom-up, so the finite layer above
/// a gap is unknown until it arrives; gap contributions are therefore accumulated as sums over
/// the pending layers and settled when the next finite layer is reached.
#[derive(Debug, Clone, Copy)]
pub(crate) struct HydroGapState {
    /// Last finite layer temperature below the pending gap (`NaN` when none yet).
    t_below: f64,
    /// Arithmetic mid-layer pressure of the layer that supplied `t_below`.
    p_below: f64,
    /// `ln(p_below)`, computed lazily when a gap opens.
    lnp_ref: f64,
    /// `sum(r_moist * lnpr)` over pending layers with finite `ln(p_mid)`.
    s_interp: f64,
    /// `sum(r_moist * lnpr * (ln(p_mid) - lnp_ref))` over the same layers.
    s_slope: f64,
    /// `sum(r_moist * lnpr)` over pending layers with non-finite `ln(p_mid)`.
    s_mid: f64,
    /// Whether at least one `NaN` layer is awaiting a finite layer above.
    pending: bool,
}

impl HydroGapState {
    pub(crate) const EMPTY: Self = Self {
        t_below: f64::NAN,
        p_below: f64::NAN,
        lnp_ref: f64::NAN,
        s_interp: 0.0,
        s_slope: 0.0,
        s_mid: 0.0,
        pending: false,
    };

    /// Record a finite temperature from an underground (`lo >= ps`) layer that does not advance
    /// hydrostatic geopotential, so a subsequent `NaN` gap above it can interpolate against this
    /// lower neighbour.
    #[inline]
    pub(crate) fn record_below(&mut self, tk: f64, p_mid: f64) {
        if !self.pending {
            self.t_below = tk;
            self.p_below = p_mid;
        }
    }

    /// Geopotential increment owed by the pending gap once the finite layer above is known.
    #[cold]
    #[inline(never)]
    fn settle(&mut self, t_above: f64, p_mid_above: f64) -> f64 {
        let total = self.s_interp + self.s_mid;
        let out = if self.t_below.is_finite() {
            let t_below = self.t_below;
            let lna = p_mid_above.ln();
            let lnb = self.lnp_ref;
            if lna.is_finite() && lnb.is_finite() && lnb != lna {
                t_below * self.s_interp
                    + ((t_above - t_below) / (lna - lnb)) * self.s_slope
                    + 0.5 * (t_above + t_below) * self.s_mid
            } else {
                0.5 * (t_above + t_below) * total
            }
        } else {
            t_above * total
        };
        self.s_interp = 0.0;
        self.s_slope = 0.0;
        self.s_mid = 0.0;
        self.pending = false;
        out
    }
}

/// Advance the hydrostatic geopotential by one layer, reproducing the monolithic `skipna`
/// `NaN`-gap fallback via [`HydroGapState`]. Returns the full-level geopotential (`NaN` for a
/// missing temperature).
#[inline]
#[allow(clippy::too_many_arguments)]
pub(crate) fn step_hydrostatic_phi_gap_aware(
    tk: f64,
    r_moist: f64,
    lnpr: f64,
    alph: f64,
    p_mid: f64,
    skipna: bool,
    phi_b: &mut f64,
    gap: &mut HydroGapState,
) -> f64 {
    if !tk.is_finite() {
        if !skipna {
            *phi_b = f64::NAN;
            return f64::NAN;
        }
        if !gap.pending && gap.t_below.is_finite() {
            gap.lnp_ref = gap.p_below.ln();
        }
        gap.pending = true;
        let c = r_moist * lnpr;
        let lnk = p_mid.ln();
        if lnk.is_finite() {
            gap.s_interp += c;
            gap.s_slope += c * (lnk - gap.lnp_ref);
        } else {
            gap.s_mid += c;
        }
        return f64::NAN;
    }
    if gap.pending {
        *phi_b += gap.settle(tk, p_mid);
    }
    gap.t_below = tk;
    gap.p_below = p_mid;
    let rt = r_moist * tk;
    let pk = *phi_b + alph * rt;
    *phi_b += rt * lnpr;
    pk
}

/// Single-pass cache-tiled streaming accumulator for the 18 column energy/moisture moments.
#[derive(Debug, Clone)]
pub struct StreamingBudgetAccumulator {
    ncol: usize,
    nlev: usize,
    hydrostatic: HydrostaticStreamState,
    half_seam: Option<HalfPressureSeamTracker>,
    config: BudgetConfig,
    has_explicit_phi: bool,
    levels_accumulated: usize,
    level_mask: LevelMask,
    last_t: Vec<HydroGapState>,
    m_dry: Vec<f64>,
    m_q: Vec<f64>,
    m_lq: Vec<f64>,
    m_h: Vec<f64>,
    m_h_storage: Vec<f64>,
    f_dry_u: Vec<f64>,
    f_dry_v: Vec<f64>,
    f_q_u: Vec<f64>,
    f_q_v: Vec<f64>,
    f_lq_u: Vec<f64>,
    f_lq_v: Vec<f64>,
    f_h_u: Vec<f64>,
    f_h_v: Vec<f64>,
    m_uu: Vec<f64>,
    m_uv: Vec<f64>,
    m_vv: Vec<f64>,
    f_ku: Vec<f64>,
    f_kv: Vec<f64>,
    /// Tracks whether at least one finite layer contributed per column (for `skipna`).
    any_finite: Vec<u8>,
    /// Tracks explicit `NaN` hit when `!skipna`.
    nan_hit: Vec<u8>,
    consumed: bool,
}

macro_rules! collect_budget_tiles {
    ($fn:ident, $self:expr, $phi_half:expr, $last_t_opt:expr $(, $extra:expr)* $(,)?) => {
        $fn(
            &mut $self.m_dry,
            &mut $self.m_q,
            &mut $self.m_lq,
            &mut $self.m_h,
            &mut $self.m_h_storage,
            &mut $self.f_dry_u,
            &mut $self.f_dry_v,
            &mut $self.f_q_u,
            &mut $self.f_q_v,
            &mut $self.f_lq_u,
            &mut $self.f_lq_v,
            &mut $self.f_h_u,
            &mut $self.f_h_v,
            &mut $self.m_uu,
            &mut $self.m_uv,
            &mut $self.m_vv,
            &mut $self.f_ku,
            &mut $self.f_kv,
            $phi_half,
            $last_t_opt,
            &mut $self.any_finite,
            &mut $self.nan_hit,
            $($extra),*
        )
    };
}

impl StreamingBudgetAccumulator {
    /// Create a hybrid-coordinate [`StreamingBudgetAccumulator`] with on-the-fly hydrostatic
    /// geopotential reconstruction (or explicit `phi` when passed per chunk).
    pub fn new_hybrid(
        ak: &[f64],
        bk: &[f64],
        ps: &[f64],
        phis: Option<&[f64]>,
        constants: ThermodynamicConstants,
        config: BudgetConfig,
    ) -> Result<Self> {
        let hydrostatic = HydrostaticStreamState::new_hybrid(ak, bk, ps, phis, constants)?;
        Self::from_hydrostatic(hydrostatic, config)
    }

    /// Create a pressure-coordinate [`StreamingBudgetAccumulator`] (for explicit `p_half` chunks).
    pub fn new_pressure(
        ncol: usize,
        nlev: usize,
        reversed: bool,
        phis: Option<&[f64]>,
        constants: ThermodynamicConstants,
        config: BudgetConfig,
    ) -> Result<Self> {
        let hydrostatic =
            HydrostaticStreamState::new_pressure(ncol, nlev, reversed, phis, constants)?;
        Self::from_hydrostatic(hydrostatic, config)
    }

    fn from_hydrostatic(hydrostatic: HydrostaticStreamState, config: BudgetConfig) -> Result<Self> {
        if config.input_itemsize != 4 && config.input_itemsize != 8 {
            return Err(FullposError::InvalidArgument(format!(
                "input_itemsize must be 4 or 8 bytes, got {}",
                config.input_itemsize
            )));
        }
        if let Some(t0) = config.enthalpy_reference_temp {
            if !t0.is_finite() {
                return Err(FullposError::InvalidArgument(format!(
                    "enthalpy_reference_temp must be finite, got {t0}"
                )));
            }
        }
        let ncol = hydrostatic.ncol();
        let nlev = hydrostatic.nlev();
        let half_seam = if hydrostatic.is_hybrid() {
            None
        } else {
            Some(HalfPressureSeamTracker::new(
                ncol,
                hydrostatic.is_reversed(),
            ))
        };
        Ok(Self {
            ncol,
            nlev,
            hydrostatic,
            half_seam,
            config,
            has_explicit_phi: false,
            levels_accumulated: 0,
            level_mask: LevelMask::new(nlev),
            last_t: if config.skipna {
                vec![HydroGapState::EMPTY; ncol]
            } else {
                Vec::new()
            },
            m_dry: vec![0.0; ncol],
            m_q: vec![0.0; ncol],
            m_lq: vec![0.0; ncol],
            m_h: vec![0.0; ncol],
            m_h_storage: vec![0.0; ncol],
            f_dry_u: vec![0.0; ncol],
            f_dry_v: vec![0.0; ncol],
            f_q_u: vec![0.0; ncol],
            f_q_v: vec![0.0; ncol],
            f_lq_u: vec![0.0; ncol],
            f_lq_v: vec![0.0; ncol],
            f_h_u: vec![0.0; ncol],
            f_h_v: vec![0.0; ncol],
            m_uu: vec![0.0; ncol],
            m_uv: vec![0.0; ncol],
            m_vv: vec![0.0; ncol],
            f_ku: vec![0.0; ncol],
            f_kv: vec![0.0; ncol],
            any_finite: vec![0; ncol],
            nan_hit: vec![0; ncol],
            consumed: false,
        })
    }

    #[inline]
    pub fn ncol(&self) -> usize {
        self.ncol
    }

    #[inline]
    pub fn nlev(&self) -> usize {
        self.nlev
    }

    #[inline]
    pub fn levels_accumulated(&self) -> usize {
        self.levels_accumulated
    }

    #[inline]
    pub fn is_complete(&self) -> bool {
        self.levels_accumulated == self.nlev
    }

    #[inline]
    pub fn constants(&self) -> &ThermodynamicConstants {
        self.hydrostatic.constants()
    }

    #[inline]
    pub fn config(&self) -> BudgetConfig {
        self.config
    }

    #[inline]
    pub fn formulation(&self) -> BudgetFormulation {
        self.config.formulation
    }

    #[inline]
    pub fn hydrostatic(&self) -> &HydrostaticStreamState {
        &self.hydrostatic
    }

    #[allow(clippy::too_many_arguments)]
    fn validate_update_preamble(
        &self,
        expect_hybrid: bool,
        k_start: usize,
        k_stop: usize,
        u_len: usize,
        v_len: usize,
        q_len: usize,
        t_len: usize,
        phi_len: Option<usize>,
        n_outer: usize,
        n_inner: usize,
    ) -> Result<usize> {
        ensure_not_consumed(self.consumed)?;
        if self.hydrostatic.is_hybrid() != expect_hybrid {
            let msg = if expect_hybrid {
                "update_hybrid_chunk called on pressure-mode StreamingBudgetAccumulator"
            } else {
                "update_pressure_chunk called on hybrid-mode StreamingBudgetAccumulator"
            };
            return Err(FullposError::InvalidArgument(msg.to_string()));
        }
        if self.levels_accumulated > 0 && phi_len.is_some() != self.has_explicit_phi {
            return Err(FullposError::InvalidArgument(
                "cannot mix explicit phi chunks and hydrostatic (phi=None) chunks in StreamingBudgetAccumulator"
                    .to_string(),
            ));
        }
        self.level_mask
            .validate_disjoint_range(k_start, k_stop, self.nlev)?;
        if phi_len.is_none() {
            self.hydrostatic.validate_chunk_range(k_start, k_stop)?;
        }
        let chunk_levels = k_stop.checked_sub(k_start).ok_or_else(|| {
            FullposError::InvalidArgument(format!(
                "invalid chunk range [{k_start}, {k_stop}) for nlev={}",
                self.nlev
            ))
        })?;
        self.validate_chunk_inputs(
            chunk_levels,
            u_len,
            v_len,
            q_len,
            t_len,
            phi_len,
            n_outer,
            n_inner,
        )?;
        Ok(chunk_levels)
    }

    fn commit_update_range(
        &mut self,
        k_start: usize,
        k_stop: usize,
        chunk_levels: usize,
        has_phi: bool,
    ) -> Result<()> {
        if !has_phi {
            self.hydrostatic.commit_chunk_range(k_start, k_stop)?;
        }
        self.has_explicit_phi = has_phi;
        self.level_mask.commit_range(k_start, k_stop);
        self.levels_accumulated = self
            .levels_accumulated
            .checked_add(chunk_levels)
            .ok_or_else(|| {
                FullposError::InvalidArgument(
                    "StreamingBudgetAccumulator levels_accumulated overflow".to_string(),
                )
            })?;
        Ok(())
    }

    /// Update the 18 moments across a contiguous hybrid chunk `[k_start, k_stop)` in
    /// `(n_outer, chunk_levels, n_inner)` strided C-order, reading `f32` or `f64` inputs
    /// directly without whole-chunk conversion copies.
    #[allow(clippy::too_many_arguments)]
    pub fn update_hybrid_chunk<T: FullposFloat, P: FullposFloat>(
        &mut self,
        k_start: usize,
        k_stop: usize,
        u_chunk: &[T],
        v_chunk: &[T],
        q_chunk: &[T],
        t_chunk: &[T],
        phi_chunk: Option<&[P]>,
        n_outer: usize,
        n_inner: usize,
    ) -> Result<()> {
        self.update_hybrid_chunk_slices(
            k_start,
            k_stop,
            T::as_float_slice(u_chunk),
            T::as_float_slice(v_chunk),
            T::as_float_slice(q_chunk),
            T::as_float_slice(t_chunk),
            phi_chunk.map(P::as_float_slice),
            n_outer,
            n_inner,
        )
    }

    /// Update the 18 moments across a contiguous hybrid chunk `[k_start, k_stop)` using
    /// per-field borrowed `f32`/`f64` slices without whole-chunk conversion copies.
    #[allow(clippy::too_many_arguments)]
    pub fn update_hybrid_chunk_slices(
        &mut self,
        k_start: usize,
        k_stop: usize,
        u_chunk: FloatSliceIn<'_>,
        v_chunk: FloatSliceIn<'_>,
        q_chunk: FloatSliceIn<'_>,
        t_chunk: FloatSliceIn<'_>,
        phi_chunk: Option<FloatSliceIn<'_>>,
        n_outer: usize,
        n_inner: usize,
    ) -> Result<()> {
        let u_s = FloatSlice::from(u_chunk);
        let v_s = FloatSlice::from(v_chunk);
        let q_s = FloatSlice::from(q_chunk);
        let t_s = FloatSlice::from(t_chunk);
        let phi_s = phi_chunk.map(FloatSlice::from);
        let chunk_levels = self.validate_update_preamble(
            true,
            k_start,
            k_stop,
            u_s.len(),
            v_s.len(),
            q_s.len(),
            t_s.len(),
            phi_s.map(FloatSlice::len),
            n_outer,
            n_inner,
        )?;
        let thermo = resolve_custom_thermo(Some(self.hydrostatic.constants()))?;
        if self.ncol == 0 {
            return self.commit_update_range(k_start, k_stop, chunk_levels, phi_s.is_some());
        }

        self.update_hybrid_chunk_impl(
            k_start, k_stop, u_s, v_s, q_s, t_s, phi_s, n_outer, n_inner, &thermo,
        );
        self.commit_update_range(k_start, k_stop, chunk_levels, phi_s.is_some())
    }

    /// Update the 18 moments across a contiguous explicit half-pressure chunk `[k_start, k_stop)`.
    ///
    /// `p_half_chunk` has `chunk_levels + 1` levels when `p_is_1d == true` or
    /// `(n_outer, chunk_levels + 1, n_inner)` when `p_is_1d == false`.
    #[allow(clippy::too_many_arguments)]
    pub fn update_pressure_chunk<T: FullposFloat, P: FullposFloat, Q: FullposFloat>(
        &mut self,
        k_start: usize,
        k_stop: usize,
        u_chunk: &[T],
        v_chunk: &[T],
        q_chunk: &[T],
        t_chunk: &[T],
        p_half_chunk: &[P],
        p_is_1d: bool,
        phi_chunk: Option<&[Q]>,
        n_outer: usize,
        n_inner: usize,
    ) -> Result<()> {
        self.update_pressure_chunk_slices(
            k_start,
            k_stop,
            T::as_float_slice(u_chunk),
            T::as_float_slice(v_chunk),
            T::as_float_slice(q_chunk),
            T::as_float_slice(t_chunk),
            P::as_float_slice(p_half_chunk),
            p_is_1d,
            phi_chunk.map(Q::as_float_slice),
            n_outer,
            n_inner,
        )
    }

    /// Update the 18 moments across a contiguous explicit half-pressure chunk `[k_start, k_stop)`
    /// using per-field borrowed `f32`/`f64` slices without whole-chunk conversion copies.
    #[allow(clippy::too_many_arguments)]
    pub fn update_pressure_chunk_slices(
        &mut self,
        k_start: usize,
        k_stop: usize,
        u_chunk: FloatSliceIn<'_>,
        v_chunk: FloatSliceIn<'_>,
        q_chunk: FloatSliceIn<'_>,
        t_chunk: FloatSliceIn<'_>,
        p_half_chunk: FloatSliceIn<'_>,
        p_is_1d: bool,
        phi_chunk: Option<FloatSliceIn<'_>>,
        n_outer: usize,
        n_inner: usize,
    ) -> Result<()> {
        let u_s = FloatSlice::from(u_chunk);
        let v_s = FloatSlice::from(v_chunk);
        let q_s = FloatSlice::from(q_chunk);
        let t_s = FloatSlice::from(t_chunk);
        let p_s = FloatSlice::from(p_half_chunk);
        let phi_s = phi_chunk.map(FloatSlice::from);
        let chunk_levels = self.validate_update_preamble(
            false,
            k_start,
            k_stop,
            u_s.len(),
            v_s.len(),
            q_s.len(),
            t_s.len(),
            phi_s.map(FloatSlice::len),
            n_outer,
            n_inner,
        )?;
        let chunk_half_levels = chunk_levels.checked_add(1).ok_or_else(|| {
            FullposError::InvalidArgument(
                "StreamingBudgetAccumulator chunk half-level overflow".to_string(),
            )
        })?;
        let expected_p = if p_is_1d {
            chunk_half_levels
        } else {
            self.ncol.checked_mul(chunk_half_levels).ok_or_else(|| {
                FullposError::InvalidArgument(
                    "StreamingBudgetAccumulator p_half_chunk size overflow".to_string(),
                )
            })?
        };
        if p_s.len() != expected_p {
            return Err(FullposError::DimensionMismatch {
                expected: format!("p_half_chunk len {expected_p}"),
                actual: p_s.len().to_string(),
            });
        }
        let pending_half = if let Some(ref mut seam) = self.half_seam {
            Some(validate_chunked_half_pressures_with_seam(
                seam,
                k_start,
                k_stop,
                p_s,
                p_is_1d,
                chunk_half_levels,
                n_outer,
                n_inner,
                self.hydrostatic.is_reversed(),
            )?)
        } else {
            None
        };
        let thermo = resolve_custom_thermo(Some(self.hydrostatic.constants()))?;
        if self.ncol == 0 {
            self.commit_update_range(k_start, k_stop, chunk_levels, phi_s.is_some())?;
            if let (Some(ref mut seam), Some(pending)) = (&mut self.half_seam, pending_half) {
                seam.commit_pending(
                    pending,
                    k_start,
                    k_stop,
                    p_s,
                    chunk_half_levels,
                    n_outer,
                    n_inner,
                );
            }
            return Ok(());
        }

        self.update_pressure_chunk_impl(
            k_start, k_stop, u_s, v_s, q_s, t_s, p_s, p_is_1d, phi_s, n_outer, n_inner, &thermo,
        );
        self.commit_update_range(k_start, k_stop, chunk_levels, phi_s.is_some())?;
        if let (Some(ref mut seam), Some(pending)) = (&mut self.half_seam, pending_half) {
            seam.commit_pending(
                pending,
                k_start,
                k_stop,
                p_s,
                chunk_half_levels,
                n_outer,
                n_inner,
            );
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn validate_chunk_inputs(
        &self,
        chunk_levels: usize,
        u_len: usize,
        v_len: usize,
        q_len: usize,
        t_len: usize,
        phi_len: Option<usize>,
        n_outer: usize,
        n_inner: usize,
    ) -> Result<()> {
        let expected_ncol = n_outer.checked_mul(n_inner).ok_or_else(|| {
            FullposError::InvalidArgument("StreamingBudgetAccumulator column overflow".to_string())
        })?;
        if expected_ncol != self.ncol {
            return Err(FullposError::DimensionMismatch {
                expected: format!("ncol {}", self.ncol),
                actual: expected_ncol.to_string(),
            });
        }
        let expected_len = expected_ncol.checked_mul(chunk_levels).ok_or_else(|| {
            FullposError::InvalidArgument("StreamingBudgetAccumulator chunk overflow".to_string())
        })?;
        for (name, len) in [
            ("u_chunk", u_len),
            ("v_chunk", v_len),
            ("q_chunk", q_len),
            ("t_chunk", t_len),
        ] {
            if len != expected_len {
                return Err(FullposError::DimensionMismatch {
                    expected: format!("{name} len {expected_len}"),
                    actual: len.to_string(),
                });
            }
        }
        if let Some(pl) = phi_len {
            if pl != expected_len {
                return Err(FullposError::DimensionMismatch {
                    expected: format!("phi_chunk len {expected_len}"),
                    actual: pl.to_string(),
                });
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn update_hybrid_chunk_impl(
        &mut self,
        k_start: usize,
        k_stop: usize,
        u_chunk: FloatSlice<'_>,
        v_chunk: FloatSlice<'_>,
        q_chunk: FloatSlice<'_>,
        t_chunk: FloatSlice<'_>,
        phi_chunk: Option<FloatSlice<'_>>,
        n_outer: usize,
        n_inner: usize,
        thermo: &CustomThermo,
    ) {
        let chunk_levels = k_stop.saturating_sub(k_start);
        let nlev = self.nlev;
        let last_lev = nlev.saturating_sub(1);
        let skipna = self.config.skipna;
        let t_ref_h = self.config.effective_enthalpy_reference_temp();
        let formulation = self.config.formulation;

        let hydro = self.hydrostatic.update_parts_mut();
        let reversed = hydro.reversed;
        let has_zero_top = hydro.has_zero_top;
        let n_pure_p = hydro.n_pure_p;
        let ak = hydro.ak;
        let bk = hydro.bk;
        let da = hydro.da;
        let db = hydro.db;
        let ps = hydro.ps;
        let prefix_dp = hydro.prefix_dp;
        let prefix_lnpr = hydro.prefix_lnpr;
        let prefix_alph = hydro.prefix_alph;
        let top_pressure = thermo.top_pressure();
        let stream_tile = fullpos_core::runtime_config::stream_tile_cols().max(1);

        let last_t_opt = if self.last_t.is_empty() {
            None
        } else {
            Some(self.last_t.as_mut_slice())
        };

        if n_inner == 1 {
            let num_tiles = self.ncol.div_ceil(stream_tile);
            let tile_refs = collect_budget_tiles!(
                collect_budget_tiles_1d,
                self,
                hydro.phi_half,
                last_t_opt,
                stream_tile,
                num_tiles,
            );
            run_budget_1d_tiles(
                tile_refs,
                self.ncol,
                chunk_levels,
                stream_tile,
                reversed,
                skipna,
                t_ref_h,
                thermo,
                formulation,
                u_chunk,
                v_chunk,
                q_chunk,
                t_chunk,
                phi_chunk,
                |j, lk, need_phi| {
                    let k_glob = k_start.saturating_add(lk);
                    if !reversed && k_glob < n_pure_p {
                        let p_mid = if skipna {
                            0.5 * (ak[k_glob] + ak[k_glob.saturating_add(1)])
                        } else {
                            0.0
                        };
                        (
                            prefix_dp[k_glob],
                            prefix_lnpr[k_glob],
                            prefix_alph[k_glob],
                            p_mid,
                        )
                    } else if !need_phi {
                        (da[k_glob] + db[k_glob] * ps[j], 0.0, 0.0, f64::NAN)
                    } else {
                        let ps_j = ps[j];
                        let k_next = k_glob.saturating_add(1);
                        let p0 = ak[k_glob] + bk[k_glob] * ps_j;
                        let p1 = ak[k_next] + bk[k_next] * ps_j;
                        let (pt, pb) = if !reversed { (p0, p1) } else { (p1, p0) };
                        let is_top = if !reversed {
                            k_glob == 0
                        } else {
                            k_glob == last_lev
                        };
                        let (lp, al) =
                            eval_gphpre_layer_fast(pt, pb, is_top, has_zero_top, top_pressure);
                        let p_mid = if skipna { 0.5 * (pt + pb) } else { 0.0 };
                        (pb - pt, lp, al, p_mid)
                    }
                },
            );
            return;
        }

        // Strided `(n_outer, chunk_levels, n_inner)` with unit-stride inner tiles
        let tile_refs = collect_budget_tiles!(
            collect_budget_tiles_strided,
            self,
            hydro.phi_half,
            last_t_opt,
            n_outer,
            n_inner,
            stream_tile,
        );

        let run_strided_tile = |(o, col_start, mut tile): (usize, usize, BudgetTile<'_>)| {
            let tile_cols = tile.m.m_dry.len();
            let row_col_base = o.saturating_mul(n_inner).saturating_add(col_start);
            let ps_row = &ps[row_col_base..row_col_base.saturating_add(tile_cols)];
            let base = o
                .saturating_mul(chunk_levels)
                .saturating_mul(n_inner)
                .saturating_add(col_start);

            macro_rules! step_hybrid_lk {
                ($k_glob:expr, $u_r:expr, $v_r:expr, $q_r:expr, $t_r:expr, $phi_r:expr, $to_f64:expr) => {{
                    let k_glob = $k_glob;
                    let u_row = $u_r;
                    let v_row = $v_r;
                    let q_row = $q_r;
                    let t_row = $t_r;
                    let phi_row = $phi_r;
                    let to_f64 = $to_f64;
                    if !reversed && k_glob < n_pure_p {
                        let dp = prefix_dp[k_glob];
                        let lnpr = prefix_lnpr[k_glob];
                        let alph = prefix_alph[k_glob];
                        let p_mid = if skipna {
                            0.5 * (ak[k_glob] + ak[k_glob.saturating_add(1)])
                        } else {
                            0.0
                        };
                        for lj in 0..tile_cols {
                            if !skipna && tile.m.nan_hit[lj] != 0 {
                                continue;
                            }
                            let _ = step_budget_strided_col(
                                &mut tile,
                                lj,
                                to_f64(u_row[lj]),
                                to_f64(v_row[lj]),
                                to_f64(q_row[lj]),
                                to_f64(t_row[lj]),
                                dp,
                                lnpr,
                                alph,
                                p_mid,
                                phi_row.map(|pr| to_f64(pr[lj])),
                                skipna,
                                t_ref_h,
                                thermo,
                                formulation,
                            );
                        }
                    } else if let Some(phi_r) = phi_row {
                        let da_k = da[k_glob];
                        let db_k = db[k_glob];
                        for lj in 0..tile_cols {
                            if !skipna && tile.m.nan_hit[lj] != 0 {
                                continue;
                            }
                            let dp = da_k + db_k * ps_row[lj];
                            let _ = step_budget_strided_col(
                                &mut tile,
                                lj,
                                to_f64(u_row[lj]),
                                to_f64(v_row[lj]),
                                to_f64(q_row[lj]),
                                to_f64(t_row[lj]),
                                dp,
                                0.0,
                                0.0,
                                0.0,
                                Some(to_f64(phi_r[lj])),
                                skipna,
                                t_ref_h,
                                thermo,
                                formulation,
                            );
                        }
                    } else {
                        let k_next = k_glob.saturating_add(1);
                        let a0 = ak[k_glob];
                        let b0 = bk[k_glob];
                        let a1 = ak[k_next];
                        let b1 = bk[k_next];
                        let is_top = if !reversed {
                            k_glob == 0
                        } else {
                            k_glob == last_lev
                        };
                        for lj in 0..tile_cols {
                            if !skipna && tile.m.nan_hit[lj] != 0 {
                                continue;
                            }
                            let (dp, lnpr, alph, p_mid) = eval_hybrid_layer_geom(
                                a0,
                                b0,
                                a1,
                                b1,
                                ps_row[lj],
                                reversed,
                                is_top,
                                has_zero_top,
                                top_pressure,
                                skipna,
                            );
                            let _ = step_budget_strided_col(
                                &mut tile,
                                lj,
                                to_f64(u_row[lj]),
                                to_f64(v_row[lj]),
                                to_f64(q_row[lj]),
                                to_f64(t_row[lj]),
                                dp,
                                lnpr,
                                alph,
                                p_mid,
                                None,
                                skipna,
                                t_ref_h,
                                thermo,
                                formulation,
                            );
                        }
                    }
                }};
            }

            if let Some((u_s, v_s, q_s, t_s, phi_s)) =
                as_homogeneous_f32(u_chunk, v_chunk, q_chunk, t_chunk, phi_chunk)
            {
                let mut step_lk_f32 = |lk: usize| {
                    let k_glob = k_start.saturating_add(lk);
                    let row_off = base.saturating_add(lk.saturating_mul(n_inner));
                    let row_end = row_off.saturating_add(tile_cols);
                    step_hybrid_lk!(
                        k_glob,
                        &u_s[row_off..row_end],
                        &v_s[row_off..row_end],
                        &q_s[row_off..row_end],
                        &t_s[row_off..row_end],
                        phi_s.map(|s| &s[row_off..row_end]),
                        |x: f32| f64::from(x)
                    );
                };

                if !reversed {
                    for lk in (0..chunk_levels).rev() {
                        step_lk_f32(lk);
                    }
                } else {
                    for lk in 0..chunk_levels {
                        step_lk_f32(lk);
                    }
                }
                return;
            }

            let mut u_buf = RowBuf::new();
            let mut v_buf = RowBuf::new();
            let mut q_buf = RowBuf::new();
            let mut t_buf = RowBuf::new();
            let mut phi_buf = RowBuf::new();

            let mut step_lk = |lk: usize| {
                let k_glob = k_start.saturating_add(lk);
                let row_off = base.saturating_add(lk.saturating_mul(n_inner));
                step_hybrid_lk!(
                    k_glob,
                    u_chunk.read_slice_f64(row_off, tile_cols, &mut u_buf),
                    v_chunk.read_slice_f64(row_off, tile_cols, &mut v_buf),
                    q_chunk.read_slice_f64(row_off, tile_cols, &mut q_buf),
                    t_chunk.read_slice_f64(row_off, tile_cols, &mut t_buf),
                    phi_chunk.map(|s| s.read_slice_f64(row_off, tile_cols, &mut phi_buf)),
                    |x: f64| x
                );
            };

            if !reversed {
                for lk in (0..chunk_levels).rev() {
                    step_lk(lk);
                }
            } else {
                for lk in 0..chunk_levels {
                    step_lk(lk);
                }
            }
        };

        par_for_each_vec(
            tile_refs,
            should_parallelize(self.ncol.saturating_mul(chunk_levels)),
            run_strided_tile,
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn update_pressure_chunk_impl(
        &mut self,
        k_start: usize,
        k_stop: usize,
        u_chunk: FloatSlice<'_>,
        v_chunk: FloatSlice<'_>,
        q_chunk: FloatSlice<'_>,
        t_chunk: FloatSlice<'_>,
        p_half_chunk: FloatSlice<'_>,
        p_is_1d: bool,
        phi_chunk: Option<FloatSlice<'_>>,
        n_outer: usize,
        n_inner: usize,
        thermo: &CustomThermo,
    ) {
        let chunk_levels = k_stop.saturating_sub(k_start);
        let p_stride = chunk_levels.saturating_add(1);
        let reversed = self.hydrostatic.is_reversed();
        let nlev = self.nlev;
        let last_lev = nlev.saturating_sub(1);
        let skipna = self.config.skipna;
        let t_ref_h = self.config.effective_enthalpy_reference_temp();
        let formulation = self.config.formulation;
        let top_pressure = thermo.top_pressure();
        let stream_tile = fullpos_core::runtime_config::stream_tile_cols().max(1);

        let last_t_opt = if self.last_t.is_empty() {
            None
        } else {
            Some(self.last_t.as_mut_slice())
        };

        if n_inner == 1 {
            let num_tiles = self.ncol.div_ceil(stream_tile);
            let tile_refs = collect_budget_tiles!(
                collect_budget_tiles_1d,
                self,
                self.hydrostatic.phi_half_mut(),
                last_t_opt,
                stream_tile,
                num_tiles,
            );
            run_budget_1d_tiles(
                tile_refs,
                self.ncol,
                chunk_levels,
                stream_tile,
                reversed,
                skipna,
                t_ref_h,
                thermo,
                formulation,
                u_chunk,
                v_chunk,
                q_chunk,
                t_chunk,
                phi_chunk,
                |j, lk, need_phi| {
                    let lk_next = lk.saturating_add(1);
                    let (p0, p1) = if p_is_1d {
                        (p_half_chunk.get_f64(lk), p_half_chunk.get_f64(lk_next))
                    } else {
                        let p_off = j.saturating_mul(p_stride);
                        (
                            p_half_chunk.get_f64(p_off.saturating_add(lk)),
                            p_half_chunk.get_f64(p_off.saturating_add(lk_next)),
                        )
                    };
                    let (pt, pb) = if !reversed { (p0, p1) } else { (p1, p0) };
                    let dp = pb - pt;
                    if !need_phi || !pt.is_finite() || !pb.is_finite() {
                        (dp, 0.0, 0.0, 0.0)
                    } else {
                        let k_glob = k_start.saturating_add(lk);
                        let is_top = if !reversed {
                            k_glob == 0
                        } else {
                            k_glob == last_lev
                        };
                        let (lp, al) = eval_gphpre_layer_fast(
                            pt,
                            pb,
                            is_top || pt <= 1.0e-12,
                            pt <= top_pressure,
                            top_pressure,
                        );
                        let p_mid = if skipna { 0.5 * (pt + pb) } else { 0.0 };
                        (dp, lp, al, p_mid)
                    }
                },
            );
            return;
        }

        let tile_refs = collect_budget_tiles!(
            collect_budget_tiles_strided,
            self,
            self.hydrostatic.phi_half_mut(),
            last_t_opt,
            n_outer,
            n_inner,
            stream_tile,
        );

        let run_strided_tile = |(o, col_start, mut tile): (usize, usize, BudgetTile<'_>)| {
            let tile_cols = tile.m.m_dry.len();
            let base = o
                .saturating_mul(chunk_levels)
                .saturating_mul(n_inner)
                .saturating_add(col_start);
            let p_base = o
                .saturating_mul(p_stride)
                .saturating_mul(n_inner)
                .saturating_add(col_start);

            let p_f32_opt = if p_is_1d {
                Some(None)
            } else if let FloatSlice::F32(p_s) = p_half_chunk {
                Some(Some(p_s))
            } else {
                None
            };
            if let (Some((u_s, v_s, q_s, t_s, phi_s)), Some(p_f32)) = (
                as_homogeneous_f32(u_chunk, v_chunk, q_chunk, t_chunk, phi_chunk),
                p_f32_opt,
            ) {
                let mut step_lk_f32 = |lk: usize| {
                    let k_glob = k_start.saturating_add(lk);
                    let lk_next = lk.saturating_add(1);
                    let row_off = base.saturating_add(lk.saturating_mul(n_inner));
                    let row_end = row_off.saturating_add(tile_cols);
                    let u_row = &u_s[row_off..row_end];
                    let v_row = &v_s[row_off..row_end];
                    let q_row = &q_s[row_off..row_end];
                    let t_row = &t_s[row_off..row_end];
                    let phi_row = phi_s.map(|s| &s[row_off..row_end]);
                    let has_phi = phi_row.is_some();
                    let is_top = if !reversed {
                        k_glob == 0
                    } else {
                        k_glob == last_lev
                    };
                    let p0_off = p_base.saturating_add(lk.saturating_mul(n_inner));
                    let p1_off = p_base.saturating_add(lk_next.saturating_mul(n_inner));
                    let p_1d_pair = if p_is_1d {
                        (p_half_chunk.get_f64(lk), p_half_chunk.get_f64(lk_next))
                    } else {
                        (0.0, 0.0)
                    };
                    let p_rows = p_f32.map(|p_s| {
                        (
                            &p_s[p0_off..p0_off.saturating_add(tile_cols)],
                            &p_s[p1_off..p1_off.saturating_add(tile_cols)],
                        )
                    });

                    for lj in 0..tile_cols {
                        if !skipna && tile.m.nan_hit[lj] != 0 {
                            continue;
                        }
                        let (p0, p1) = if let Some((p0_r, p1_r)) = p_rows {
                            (f64::from(p0_r[lj]), f64::from(p1_r[lj]))
                        } else {
                            p_1d_pair
                        };
                        let (dp, lnpr, alph, p_mid) = eval_pressure_layer_geom(
                            p0,
                            p1,
                            reversed,
                            is_top,
                            has_phi,
                            skipna,
                            top_pressure,
                        );
                        let _ = step_budget_strided_col(
                            &mut tile,
                            lj,
                            f64::from(u_row[lj]),
                            f64::from(v_row[lj]),
                            f64::from(q_row[lj]),
                            f64::from(t_row[lj]),
                            dp,
                            lnpr,
                            alph,
                            p_mid,
                            phi_row.map(|pr| f64::from(pr[lj])),
                            skipna,
                            t_ref_h,
                            thermo,
                            formulation,
                        );
                    }
                };

                if !reversed {
                    for lk in (0..chunk_levels).rev() {
                        step_lk_f32(lk);
                    }
                } else {
                    for lk in 0..chunk_levels {
                        step_lk_f32(lk);
                    }
                }
                return;
            }

            let mut u_buf = RowBuf::new();
            let mut v_buf = RowBuf::new();
            let mut q_buf = RowBuf::new();
            let mut t_buf = RowBuf::new();
            let mut phi_buf = RowBuf::new();
            let mut p0_buf = RowBuf::new();
            let mut p1_buf = RowBuf::new();

            let mut step_lk = |lk: usize| {
                let k_glob = k_start.saturating_add(lk);
                let lk_next = lk.saturating_add(1);
                let row_off = base.saturating_add(lk.saturating_mul(n_inner));
                let u_row = u_chunk.read_slice_f64(row_off, tile_cols, &mut u_buf);
                let v_row = v_chunk.read_slice_f64(row_off, tile_cols, &mut v_buf);
                let q_row = q_chunk.read_slice_f64(row_off, tile_cols, &mut q_buf);
                let t_row = t_chunk.read_slice_f64(row_off, tile_cols, &mut t_buf);
                let phi_row = phi_chunk.map(|s| s.read_slice_f64(row_off, tile_cols, &mut phi_buf));
                let has_phi = phi_row.is_some();
                let is_top = if !reversed {
                    k_glob == 0
                } else {
                    k_glob == last_lev
                };
                let p0_off = p_base.saturating_add(lk.saturating_mul(n_inner));
                let p1_off = p_base.saturating_add(lk_next.saturating_mul(n_inner));
                let p_1d_pair = if p_is_1d {
                    (p_half_chunk.get_f64(lk), p_half_chunk.get_f64(lk_next))
                } else {
                    (0.0, 0.0)
                };
                let p_rows = if p_is_1d {
                    None
                } else {
                    Some((
                        p_half_chunk.read_slice_f64(p0_off, tile_cols, &mut p0_buf),
                        p_half_chunk.read_slice_f64(p1_off, tile_cols, &mut p1_buf),
                    ))
                };

                for lj in 0..tile_cols {
                    if !skipna && tile.m.nan_hit[lj] != 0 {
                        continue;
                    }
                    let (p0, p1) = if let Some((p0_r, p1_r)) = p_rows {
                        (p0_r[lj], p1_r[lj])
                    } else {
                        p_1d_pair
                    };
                    let (dp, lnpr, alph, p_mid) = eval_pressure_layer_geom(
                        p0,
                        p1,
                        reversed,
                        is_top,
                        has_phi,
                        skipna,
                        top_pressure,
                    );
                    let _ = step_budget_strided_col(
                        &mut tile,
                        lj,
                        u_row[lj],
                        v_row[lj],
                        q_row[lj],
                        t_row[lj],
                        dp,
                        lnpr,
                        alph,
                        p_mid,
                        phi_row.map(|pr| pr[lj]),
                        skipna,
                        t_ref_h,
                        thermo,
                        formulation,
                    );
                }
            };

            if !reversed {
                for lk in (0..chunk_levels).rev() {
                    step_lk(lk);
                }
            } else {
                for lk in 0..chunk_levels {
                    step_lk(lk);
                }
            }
        };

        par_for_each_vec(
            tile_refs,
            should_parallelize(self.ncol.saturating_mul(chunk_levels)),
            run_strided_tile,
        );
    }

    /// Reconstruct closed-form barotropic adjusted budgets from accumulated moments and `(du, dv)`.
    pub fn finalize_budget(&self, du: &[f64], dv: &[f64]) -> Result<FinalizedBudgetResult> {
        ensure_not_consumed(self.consumed)?;
        let moments = self.finalize()?;
        finalize_budget(&moments, du, dv)
    }

    /// Reconstruct closed-form barotropic adjusted budgets, optionally consuming internal
    /// buffers in-place (`consume = true`) for zero-copy ownership transfer.
    pub fn finalize_budget_with_consume(
        &mut self,
        du: &[f64],
        dv: &[f64],
        consume: bool,
    ) -> Result<FinalizedBudgetResult> {
        ensure_not_consumed(self.consumed)?;
        if du.len() != self.ncol || dv.len() != self.ncol {
            return Err(FullposError::DimensionMismatch {
                expected: format!("du/dv len {}", self.ncol),
                actual: format!("du={}, dv={}", du.len(), dv.len()),
            });
        }
        let moments = self.finalize_with_consume(consume)?;
        finalize_budget_owned(moments, du, dv)
    }
}

impl StreamingAccumulator for StreamingBudgetAccumulator {
    type Output = BudgetMomentResult;

    fn estimate_memory_bytes(&self, chunk_levels: usize) -> Result<StreamingMemoryEstimate> {
        let to_u64 = |val: usize| -> Result<u64> {
            u64::try_from(val).map_err(|_| {
                FullposError::InvalidArgument(
                    "StreamingBudgetAccumulator memory estimate integer overflow".to_string(),
                )
            })
        };
        let ncol_u64 = to_u64(self.ncol)?;
        let moments_bytes = to_u64(NUM_BUDGET_MOMENTS)?
            .saturating_mul(ncol_u64)
            .saturating_mul(to_u64(std::mem::size_of::<f64>())?);
        let flags_bytes = to_u64(self.any_finite.len().saturating_add(self.nan_hit.len()))?
            .saturating_add(self.level_mask.memory_bytes())
            .saturating_add(
                to_u64(self.last_t.len())?
                    .saturating_mul(to_u64(std::mem::size_of::<HydroGapState>())?),
            );
        let seam_bytes = self
            .half_seam
            .as_ref()
            .map_or(0, HalfPressureSeamTracker::memory_bytes);
        let state_bytes = moments_bytes
            .saturating_add(self.hydrostatic.memory_bytes())
            .saturating_add(seam_bytes)
            .saturating_add(flags_bytes);

        // Per-chunk inputs: (u, v, q, t) = 4; +1 for explicit phi; +1 in pressure mode for p_half.
        let n_inputs = 4_u64
            .saturating_add(u64::from(self.has_explicit_phi))
            .saturating_add(u64::from(!self.hydrostatic.is_hybrid()));
        let per_level_input_bytes = n_inputs
            .saturating_mul(ncol_u64)
            .saturating_mul(to_u64(self.config.input_itemsize)?);
        let threads = to_u64(fullpos_core::active_rayon_threads().max(1))?;
        let tile_cols = to_u64(fullpos_core::runtime_config::stream_tile_cols())?;
        let tile_scratch_bytes = threads
            .saturating_mul(tile_cols)
            .saturating_mul(32)
            .saturating_mul(8);
        StreamingMemoryEstimate::new(
            self.ncol,
            self.nlev,
            chunk_levels,
            state_bytes,
            per_level_input_bytes,
            tile_scratch_bytes,
        )
    }

    fn reset(&mut self) {
        let n = self.ncol;
        reset_vec_with(&mut self.m_dry, n, 0.0);
        reset_vec_with(&mut self.m_q, n, 0.0);
        reset_vec_with(&mut self.m_lq, n, 0.0);
        reset_vec_with(&mut self.m_h, n, 0.0);
        reset_vec_with(&mut self.m_h_storage, n, 0.0);
        reset_vec_with(&mut self.f_dry_u, n, 0.0);
        reset_vec_with(&mut self.f_dry_v, n, 0.0);
        reset_vec_with(&mut self.f_q_u, n, 0.0);
        reset_vec_with(&mut self.f_q_v, n, 0.0);
        reset_vec_with(&mut self.f_lq_u, n, 0.0);
        reset_vec_with(&mut self.f_lq_v, n, 0.0);
        reset_vec_with(&mut self.f_h_u, n, 0.0);
        reset_vec_with(&mut self.f_h_v, n, 0.0);
        reset_vec_with(&mut self.m_uu, n, 0.0);
        reset_vec_with(&mut self.m_uv, n, 0.0);
        reset_vec_with(&mut self.m_vv, n, 0.0);
        reset_vec_with(&mut self.f_ku, n, 0.0);
        reset_vec_with(&mut self.f_kv, n, 0.0);
        reset_vec_with(&mut self.any_finite, n, 0);
        reset_vec_with(&mut self.nan_hit, n, 0);
        if self.config.skipna {
            reset_vec_with(&mut self.last_t, n, HydroGapState::EMPTY);
        } else {
            self.last_t.clear();
        }
        self.level_mask.reset();
        self.levels_accumulated = 0;
        self.has_explicit_phi = false;
        self.consumed = false;
        self.hydrostatic.reset();
        if let Some(ref mut seam) = self.half_seam {
            seam.reset();
        }
    }

    fn finalize(&self) -> Result<Self::Output> {
        ensure_not_consumed(self.consumed)?;
        let inv_g = if self.config.divide_by_g {
            1.0 / self.hydrostatic.constants().g
        } else {
            1.0
        };
        let mut res = BudgetMomentResult {
            m_dry: self.m_dry.clone(),
            m_q: self.m_q.clone(),
            m_lq: self.m_lq.clone(),
            m_h: self.m_h.clone(),
            m_h_storage: self.m_h_storage.clone(),
            f_dry_u: self.f_dry_u.clone(),
            f_dry_v: self.f_dry_v.clone(),
            f_q_u: self.f_q_u.clone(),
            f_q_v: self.f_q_v.clone(),
            f_lq_u: self.f_lq_u.clone(),
            f_lq_v: self.f_lq_v.clone(),
            f_h_u: self.f_h_u.clone(),
            f_h_v: self.f_h_v.clone(),
            m_uu: self.m_uu.clone(),
            m_uv: self.m_uv.clone(),
            m_vv: self.m_vv.clone(),
            f_ku: self.f_ku.clone(),
            f_kv: self.f_kv.clone(),
        };
        scale_budget_moments_in_place(
            &mut res,
            &self.any_finite,
            &self.nan_hit,
            inv_g,
            self.config.skipna,
            self.levels_accumulated,
        );
        Ok(res)
    }

    fn finalize_with_consume(&mut self, consume: bool) -> Result<Self::Output> {
        ensure_not_consumed(self.consumed)?;
        if !consume {
            return self.finalize();
        }
        let inv_g = if self.config.divide_by_g {
            1.0 / self.hydrostatic.constants().g
        } else {
            1.0
        };
        let mut res = BudgetMomentResult {
            m_dry: std::mem::take(&mut self.m_dry),
            m_q: std::mem::take(&mut self.m_q),
            m_lq: std::mem::take(&mut self.m_lq),
            m_h: std::mem::take(&mut self.m_h),
            m_h_storage: std::mem::take(&mut self.m_h_storage),
            f_dry_u: std::mem::take(&mut self.f_dry_u),
            f_dry_v: std::mem::take(&mut self.f_dry_v),
            f_q_u: std::mem::take(&mut self.f_q_u),
            f_q_v: std::mem::take(&mut self.f_q_v),
            f_lq_u: std::mem::take(&mut self.f_lq_u),
            f_lq_v: std::mem::take(&mut self.f_lq_v),
            f_h_u: std::mem::take(&mut self.f_h_u),
            f_h_v: std::mem::take(&mut self.f_h_v),
            m_uu: std::mem::take(&mut self.m_uu),
            m_uv: std::mem::take(&mut self.m_uv),
            m_vv: std::mem::take(&mut self.m_vv),
            f_ku: std::mem::take(&mut self.f_ku),
            f_kv: std::mem::take(&mut self.f_kv),
        };
        let any_finite = std::mem::take(&mut self.any_finite);
        let nan_hit = std::mem::take(&mut self.nan_hit);
        drop(std::mem::take(&mut self.last_t));
        scale_budget_moments_in_place(
            &mut res,
            &any_finite,
            &nan_hit,
            inv_g,
            self.config.skipna,
            self.levels_accumulated,
        );
        self.hydrostatic.release_working_buffers();
        if let Some(ref mut seam) = self.half_seam {
            seam.release_working_buffers();
        }
        self.consumed = true;
        Ok(res)
    }
}

fn scale_budget_moments_in_place(
    m: &mut BudgetMomentResult,
    any_finite: &[u8],
    nan_hit: &[u8],
    inv_g: f64,
    skipna: bool,
    levels_accumulated: usize,
) {
    let slices: [&mut [f64]; 18] = [
        &mut m.m_dry,
        &mut m.m_q,
        &mut m.m_lq,
        &mut m.m_h,
        &mut m.m_h_storage,
        &mut m.f_dry_u,
        &mut m.f_dry_v,
        &mut m.f_q_u,
        &mut m.f_q_v,
        &mut m.f_lq_u,
        &mut m.f_lq_v,
        &mut m.f_h_u,
        &mut m.f_h_v,
        &mut m.m_uu,
        &mut m.m_uv,
        &mut m.m_vv,
        &mut m.f_ku,
        &mut m.f_kv,
    ];
    for s in slices {
        for (j, v) in s.iter_mut().enumerate() {
            // An empty accumulator (levels_accumulated == 0) integrates over zero layers
            // and consistently emits 0.0 under both skipna=false and skipna=true. Once
            // levels have been ingested, an all-NaN column (any_finite == 0) emits NaN.
            let bad = nan_hit[j] != 0 || (skipna && levels_accumulated > 0 && any_finite[j] == 0);
            *v = if bad { f64::NAN } else { *v * inv_g };
        }
    }
}

fn finalize_budget_owned(
    mut moments: BudgetMomentResult,
    du: &[f64],
    dv: &[f64],
) -> Result<FinalizedBudgetResult> {
    let ncol = moments.m_dry.len();
    if du.len() != ncol || dv.len() != ncol {
        return Err(FullposError::DimensionMismatch {
            expected: format!("du/dv len {ncol}"),
            actual: format!("du={}, dv={}", du.len(), dv.len()),
        });
    }
    for j in 0..ncol {
        let du_j = du[j];
        let dv_j = dv[j];
        let m_dry = moments.m_dry[j];
        let m_q = moments.m_q[j];
        let m_lq = moments.m_lq[j];
        let m_h = moments.m_h[j];
        let m_h_storage = moments.m_h_storage[j];
        let m_air = m_dry + m_q;
        let f_air_u0 = moments.f_dry_u[j] + moments.f_q_u[j];
        let f_air_v0 = moments.f_dry_v[j] + moments.f_q_v[j];

        moments.f_dry_u[j] += m_dry * du_j;
        moments.f_dry_v[j] += m_dry * dv_j;
        moments.f_q_u[j] += m_q * du_j;
        moments.f_q_v[j] += m_q * dv_j;
        let flqu = moments.f_lq_u[j] + m_lq * du_j;
        let flqv = moments.f_lq_v[j] + m_lq * dv_j;
        moments.f_lq_u[j] = flqu;
        moments.f_lq_v[j] = flqv;
        let fhu = moments.f_h_u[j] + m_h * du_j;
        let fhv = moments.f_h_v[j] + m_h * dv_j;
        moments.f_h_u[j] = fhu;
        moments.f_h_v[j] = fhv;

        let du2 = du_j * du_j;
        let dv2 = dv_j * dv_j;
        let duv = du_j * dv_j;
        let d2 = du2 + dv2;
        let m_uu = moments.m_uu[j];
        let m_uv = moments.m_uv[j];
        let m_vv = moments.m_vv[j];

        let mk = 0.5 * (m_uu + m_vv) + f_air_u0 * du_j + f_air_v0 * dv_j + 0.5 * m_air * d2;
        let fku = moments.f_ku[j]
            + (1.5 * m_uu + 0.5 * m_vv) * du_j
            + m_uv * dv_j
            + 1.5 * f_air_u0 * du2
            + f_air_v0 * duv
            + 0.5 * f_air_u0 * dv2
            + 0.5 * m_air * d2 * du_j;
        let fkv = moments.f_kv[j]
            + m_uv * du_j
            + (0.5 * m_uu + 1.5 * m_vv) * dv_j
            + 0.5 * f_air_v0 * du2
            + f_air_u0 * duv
            + 1.5 * f_air_v0 * dv2
            + 0.5 * m_air * d2 * dv_j;

        moments.m_uu[j] = mk;
        moments.f_ku[j] = fku;
        moments.f_kv[j] = fkv;
        moments.m_dry[j] = fhu + flqu + fku;
        moments.m_q[j] = fhv + flqv + fkv;
        moments.m_h_storage[j] = m_h_storage + m_lq + mk;
    }
    Ok(FinalizedBudgetResult {
        f_dry_u: moments.f_dry_u,
        f_dry_v: moments.f_dry_v,
        f_q_u: moments.f_q_u,
        f_q_v: moments.f_q_v,
        f_lq_u: moments.f_lq_u,
        f_lq_v: moments.f_lq_v,
        f_h_u: moments.f_h_u,
        f_h_v: moments.f_h_v,
        m_k: moments.m_uu,
        f_ku: moments.f_ku,
        f_kv: moments.f_kv,
        f_total_u: moments.m_dry,
        f_total_v: moments.m_q,
        m_total_storage: moments.m_h_storage,
    })
}

impl MergeableAccumulator for StreamingBudgetAccumulator {
    fn merge(&mut self, other: &Self) -> Result<()> {
        ensure_not_consumed(self.consumed)?;
        ensure_not_consumed(other.consumed)?;
        if self.ncol != other.ncol || self.nlev != other.nlev {
            return Err(FullposError::DimensionMismatch {
                expected: format!("({}, {})", self.ncol, self.nlev),
                actual: format!("({}, {})", other.ncol, other.nlev),
            });
        }
        if self.hydrostatic.constants() != other.hydrostatic.constants()
            || !self.config.is_compatible_for_merge(other.config)
        {
            return Err(FullposError::InvalidArgument(
                "cannot merge StreamingBudgetAccumulator with mismatched constants or config"
                    .to_string(),
            ));
        }
        if !hydro_states_match(&self.hydrostatic, &other.hydrostatic) {
            return Err(FullposError::InvalidArgument(
                "cannot merge StreamingBudgetAccumulator with mismatched coordinate mode, ordering, or (ak, bk, ps, phis)"
                    .to_string(),
            ));
        }
        if other.levels_accumulated == 0 {
            return Ok(());
        }
        let adopting_empty = self.levels_accumulated == 0;
        if !adopting_empty && (!self.has_explicit_phi || !other.has_explicit_phi) {
            return Err(FullposError::InvalidArgument(
                "merge across vertical chunks requires explicit geopotential (phi) chunks"
                    .to_string(),
            ));
        }
        self.level_mask.check_disjoint(&other.level_mask)?;
        let merged_levels = self
            .levels_accumulated
            .checked_add(other.levels_accumulated)
            .ok_or_else(|| FullposError::InvalidArgument("merged levels overflow".to_string()))?;
        if merged_levels > self.nlev {
            return Err(FullposError::InvalidArgument(format!(
                "merged levels ({merged_levels}) exceed nlev ({})",
                self.nlev
            )));
        }
        let merged_half_seam = match (&self.half_seam, &other.half_seam) {
            (Some(a_seam), Some(b_seam)) => a_seam.try_merge(b_seam)?,
            (None, None) => None,
            _ => {
                return Err(FullposError::InvalidArgument(
                    "cannot merge StreamingBudgetAccumulator with mismatched coordinate mode"
                        .to_string(),
                ));
            }
        };
        if adopting_empty {
            if other.has_explicit_phi {
                self.has_explicit_phi = true;
            } else {
                self.hydrostatic = other.hydrostatic.clone();
                self.last_t = other.last_t.clone();
                self.has_explicit_phi = false;
            }
        }
        if let (Some(ref mut seam), Some(spans)) = (&mut self.half_seam, merged_half_seam) {
            seam.set_spans(spans);
        }
        let add_slice = |dst: &mut [f64], src: &[f64]| {
            for (d, &s) in dst.iter_mut().zip(src.iter()) {
                *d += s;
            }
        };
        add_slice(&mut self.m_dry, &other.m_dry);
        add_slice(&mut self.m_q, &other.m_q);
        add_slice(&mut self.m_lq, &other.m_lq);
        add_slice(&mut self.m_h, &other.m_h);
        add_slice(&mut self.m_h_storage, &other.m_h_storage);
        add_slice(&mut self.f_dry_u, &other.f_dry_u);
        add_slice(&mut self.f_dry_v, &other.f_dry_v);
        add_slice(&mut self.f_q_u, &other.f_q_u);
        add_slice(&mut self.f_q_v, &other.f_q_v);
        add_slice(&mut self.f_lq_u, &other.f_lq_u);
        add_slice(&mut self.f_lq_v, &other.f_lq_v);
        add_slice(&mut self.f_h_u, &other.f_h_u);
        add_slice(&mut self.f_h_v, &other.f_h_v);
        add_slice(&mut self.m_uu, &other.m_uu);
        add_slice(&mut self.m_uv, &other.m_uv);
        add_slice(&mut self.m_vv, &other.m_vv);
        add_slice(&mut self.f_ku, &other.f_ku);
        add_slice(&mut self.f_kv, &other.f_kv);
        for j in 0..self.ncol {
            self.any_finite[j] |= other.any_finite[j];
            self.nan_hit[j] |= other.nan_hit[j];
        }
        self.level_mask.merge_from(&other.level_mask);
        self.levels_accumulated = merged_levels;
        Ok(())
    }
}

/// Closed-form reconstruction of barotropically adjusted atmospheric energy and moisture
/// fluxes from the 18 column moments and 2D wind corrections `(du, dv)`.
pub fn finalize_budget(
    moments: &BudgetMomentResult,
    du: &[f64],
    dv: &[f64],
) -> Result<FinalizedBudgetResult> {
    let ncol = moments.m_dry.len();
    if du.len() != ncol || dv.len() != ncol {
        return Err(FullposError::DimensionMismatch {
            expected: format!("du/dv len {ncol}"),
            actual: format!("du={}, dv={}", du.len(), dv.len()),
        });
    }
    for (name, len) in [
        ("m_q", moments.m_q.len()),
        ("m_lq", moments.m_lq.len()),
        ("m_h", moments.m_h.len()),
        ("m_h_storage", moments.m_h_storage.len()),
        ("f_dry_u", moments.f_dry_u.len()),
        ("f_dry_v", moments.f_dry_v.len()),
        ("f_q_u", moments.f_q_u.len()),
        ("f_q_v", moments.f_q_v.len()),
        ("f_lq_u", moments.f_lq_u.len()),
        ("f_lq_v", moments.f_lq_v.len()),
        ("f_h_u", moments.f_h_u.len()),
        ("f_h_v", moments.f_h_v.len()),
        ("m_uu", moments.m_uu.len()),
        ("m_uv", moments.m_uv.len()),
        ("m_vv", moments.m_vv.len()),
        ("f_ku", moments.f_ku.len()),
        ("f_kv", moments.f_kv.len()),
    ] {
        if len != ncol {
            return Err(FullposError::DimensionMismatch {
                expected: format!("{name} len {ncol}"),
                actual: len.to_string(),
            });
        }
    }

    let mut out = FinalizedBudgetResult {
        f_dry_u: vec![0.0; ncol],
        f_dry_v: vec![0.0; ncol],
        f_q_u: vec![0.0; ncol],
        f_q_v: vec![0.0; ncol],
        f_lq_u: vec![0.0; ncol],
        f_lq_v: vec![0.0; ncol],
        f_h_u: vec![0.0; ncol],
        f_h_v: vec![0.0; ncol],
        m_k: vec![0.0; ncol],
        f_ku: vec![0.0; ncol],
        f_kv: vec![0.0; ncol],
        f_total_u: vec![0.0; ncol],
        f_total_v: vec![0.0; ncol],
        m_total_storage: vec![0.0; ncol],
    };

    for j in 0..ncol {
        let du_j = du[j];
        let dv_j = dv[j];
        let m_dry = moments.m_dry[j];
        let m_q = moments.m_q[j];
        let m_lq = moments.m_lq[j];
        let m_h = moments.m_h[j];
        let m_h_storage = moments.m_h_storage[j];
        let m_air = m_dry + m_q;
        let f_air_u0 = moments.f_dry_u[j] + moments.f_q_u[j];
        let f_air_v0 = moments.f_dry_v[j] + moments.f_q_v[j];

        let fdu = moments.f_dry_u[j] + m_dry * du_j;
        let fdv = moments.f_dry_v[j] + m_dry * dv_j;
        let fqu = moments.f_q_u[j] + m_q * du_j;
        let fqv = moments.f_q_v[j] + m_q * dv_j;
        let flqu = moments.f_lq_u[j] + m_lq * du_j;
        let flqv = moments.f_lq_v[j] + m_lq * dv_j;
        let fhu = moments.f_h_u[j] + m_h * du_j;
        let fhv = moments.f_h_v[j] + m_h * dv_j;

        let du2 = du_j * du_j;
        let dv2 = dv_j * dv_j;
        let duv = du_j * dv_j;
        let d2 = du2 + dv2;

        let m_uu = moments.m_uu[j];
        let m_uv = moments.m_uv[j];
        let m_vv = moments.m_vv[j];

        let mk = 0.5 * (m_uu + m_vv) + f_air_u0 * du_j + f_air_v0 * dv_j + 0.5 * m_air * d2;
        let fku = moments.f_ku[j]
            + (1.5 * m_uu + 0.5 * m_vv) * du_j
            + m_uv * dv_j
            + 1.5 * f_air_u0 * du2
            + f_air_v0 * duv
            + 0.5 * f_air_u0 * dv2
            + 0.5 * m_air * d2 * du_j;
        let fkv = moments.f_kv[j]
            + m_uv * du_j
            + (0.5 * m_uu + 1.5 * m_vv) * dv_j
            + 0.5 * f_air_v0 * du2
            + f_air_u0 * duv
            + 1.5 * f_air_v0 * dv2
            + 0.5 * m_air * d2 * dv_j;

        out.f_dry_u[j] = fdu;
        out.f_dry_v[j] = fdv;
        out.f_q_u[j] = fqu;
        out.f_q_v[j] = fqv;
        out.f_lq_u[j] = flqu;
        out.f_lq_v[j] = flqv;
        out.f_h_u[j] = fhu;
        out.f_h_v[j] = fhv;
        out.m_k[j] = mk;
        out.f_ku[j] = fku;
        out.f_kv[j] = fkv;
        out.f_total_u[j] = fhu + flqu + fku;
        out.f_total_v[j] = fhv + flqv + fkv;
        out.m_total_storage[j] = m_h_storage + m_lq + mk;
    }

    Ok(out)
}

#[inline(always)]
fn eval_enthalpy_and_lq(
    q0: f64,
    dry: f64,
    t0: f64,
    phi_k: f64,
    t_ref_h: f64,
    thermo: &CustomThermo,
    formulation: BudgetFormulation,
) -> (f64, f64, f64) {
    let (lv_t, cp_eff) = match formulation {
        BudgetFormulation::Coupled => (
            thermo.folh(t0, 0.0),
            dry * thermo.cp_dry() + q0 * thermo.c_liquid(),
        ),
        BudgetFormulation::Atmospheric => (thermo.folh(t0, 0.0), dry * thermo.cp_dry()),
        BudgetFormulation::Classic => (thermo.lv(), thermo.cp_dry()),
    };
    let lq = lv_t * q0;
    let dt = t0 - t_ref_h;
    let h = cp_eff * dt + phi_k;
    // Strict Moist First-Law internal energy + 3D geopotential:
    // u + Phi = h - R_m * T using absolute temperature `t0` [K] (never `t0 - t_ref_h`)
    // and exact moist gas constant `R_m = (1 - q) * R_d + q * R_v` (honoring explicit
    // `retv` overrides via `thermo.r_moist(q0)`, consistent with hydrostatic `Phi`
    // integration in `step_budget_layer`).
    // Under dry-mass continuity, exact `t_ref_h`-invariance of `dE/dt + div(F_E)`
    // holds for `Atmospheric` (`Coupled` requires paired surface water enthalpy
    // fluxes `F_e, F_p`; `Classic` uses total-air `c_pd`). Mayer CDS v1.0 omits both
    // `-R_d * T_0 * M_dry` and `-(1/g) ∫ q * R_v * T dp` relative to `Atmospheric`.
    let r_storage = thermo.r_moist(q0);
    let h_storage = h - r_storage * t0;
    (h, h_storage, lq)
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn accumulate_layer_moments(
    tile: &mut BudgetMomentsTile<'_>,
    lj: usize,
    u0: f64,
    v0: f64,
    q0: f64,
    t0: f64,
    phi_k: f64,
    dp: f64,
    t_ref_h: f64,
    thermo: &CustomThermo,
    formulation: BudgetFormulation,
) {
    let dry = 1.0 - q0;
    let (h, h_storage, lq) = eval_enthalpy_and_lq(q0, dry, t0, phi_k, t_ref_h, thermo, formulation);
    let ke0 = 0.5 * (u0 * u0 + v0 * v0);

    let dry_dp = dry * dp;
    let q_dp = q0 * dp;
    let lq_dp = lq * dp;
    let h_dp = h * dp;
    let h_storage_dp = h_storage * dp;
    let ke_dp = ke0 * dp;

    tile.m_dry[lj] += dry_dp;
    tile.m_q[lj] += q_dp;
    tile.m_lq[lj] += lq_dp;
    tile.m_h[lj] += h_dp;
    tile.m_h_storage[lj] += h_storage_dp;

    tile.f_dry_u[lj] += dry_dp * u0;
    tile.f_dry_v[lj] += dry_dp * v0;
    tile.f_q_u[lj] += q_dp * u0;
    tile.f_q_v[lj] += q_dp * v0;
    tile.f_lq_u[lj] += lq_dp * u0;
    tile.f_lq_v[lj] += lq_dp * v0;
    tile.f_h_u[lj] += h_dp * u0;
    tile.f_h_v[lj] += h_dp * v0;

    let u_dp = u0 * dp;
    let v_dp = v0 * dp;
    tile.m_uu[lj] += u_dp * u0;
    tile.m_uv[lj] += u_dp * v0;
    tile.m_vv[lj] += v_dp * v0;
    tile.f_ku[lj] += ke_dp * u0;
    tile.f_kv[lj] += ke_dp * v0;
    tile.any_finite[lj] = 1;
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn step_budget_layer(
    tile: &mut BudgetMomentsTile<'_>,
    lj: usize,
    u0: f64,
    v0: f64,
    q0: f64,
    t0: f64,
    dp: f64,
    lnpr: f64,
    alph: f64,
    p_mid: f64,
    phi_explicit: Option<f64>,
    phi_b: &mut f64,
    last_t: Option<&mut HydroGapState>,
    skipna: bool,
    t_ref_h: f64,
    thermo: &CustomThermo,
    formulation: BudgetFormulation,
) -> bool {
    let phi_k = match phi_explicit {
        Some(pk) => pk,
        None => {
            if !dp.is_finite() || dp < 0.0 || (!skipna && !q0.is_finite()) {
                f64::NAN
            } else {
                let r_moist = if q0.is_finite() {
                    thermo.r_moist(q0)
                } else {
                    thermo.rd()
                };
                match last_t {
                    Some(gap) => step_hydrostatic_phi_gap_aware(
                        t0, r_moist, lnpr, alph, p_mid, true, phi_b, gap,
                    ),
                    None => step_hydrostatic_phi_direct(t0, r_moist, lnpr, alph, phi_b),
                }
            }
        }
    };
    if !(dp.is_finite()
        && dp >= 0.0
        && u0.is_finite()
        && v0.is_finite()
        && q0.is_finite()
        && t0.is_finite()
        && phi_k.is_finite())
    {
        if !skipna {
            tile.nan_hit[lj] = 1;
            return false;
        }
        return true;
    }
    accumulate_layer_moments(
        tile,
        lj,
        u0,
        v0,
        q0,
        t0,
        phi_k,
        dp,
        t_ref_h,
        thermo,
        formulation,
    );
    true
}

#[inline(always)]
#[allow(clippy::type_complexity)]
fn as_homogeneous_f32<'a>(
    u: FloatSlice<'a>,
    v: FloatSlice<'a>,
    q: FloatSlice<'a>,
    t: FloatSlice<'a>,
    phi: Option<FloatSlice<'a>>,
) -> Option<(
    &'a [f32],
    &'a [f32],
    &'a [f32],
    &'a [f32],
    Option<&'a [f32]>,
)> {
    match (u, v, q, t, phi) {
        (
            FloatSlice::F32(u_s),
            FloatSlice::F32(v_s),
            FloatSlice::F32(q_s),
            FloatSlice::F32(t_s),
            None,
        ) => Some((u_s, v_s, q_s, t_s, None)),
        (
            FloatSlice::F32(u_s),
            FloatSlice::F32(v_s),
            FloatSlice::F32(q_s),
            FloatSlice::F32(t_s),
            Some(FloatSlice::F32(p_s)),
        ) => Some((u_s, v_s, q_s, t_s, Some(p_s))),
        _ => None,
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn eval_hybrid_layer_geom(
    a0: f64,
    b0: f64,
    a1: f64,
    b1: f64,
    ps_j: f64,
    reversed: bool,
    is_top: bool,
    has_zero_top: bool,
    top_pressure: f64,
    skipna: bool,
) -> (f64, f64, f64, f64) {
    let p0 = a0 + b0 * ps_j;
    let p1 = a1 + b1 * ps_j;
    let (pt, pb) = if !reversed { (p0, p1) } else { (p1, p0) };
    let (lp, al) = eval_gphpre_layer_fast(pt, pb, is_top, has_zero_top, top_pressure);
    let pm = if skipna { 0.5 * (pt + pb) } else { 0.0 };
    (pb - pt, lp, al, pm)
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn eval_pressure_layer_geom(
    p0: f64,
    p1: f64,
    reversed: bool,
    is_top: bool,
    has_phi: bool,
    skipna: bool,
    top_pressure: f64,
) -> (f64, f64, f64, f64) {
    let (pt, pb) = if !reversed { (p0, p1) } else { (p1, p0) };
    let dp = pb - pt;
    if has_phi || !pt.is_finite() || !pb.is_finite() {
        (dp, 0.0, 0.0, 0.0)
    } else {
        let (lp, al) = eval_gphpre_layer_fast(
            pt,
            pb,
            is_top || pt <= 1.0e-12,
            pt <= top_pressure,
            top_pressure,
        );
        let pm = if skipna { 0.5 * (pt + pb) } else { 0.0 };
        (dp, lp, al, pm)
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn step_budget_strided_col(
    tile: &mut BudgetTile<'_>,
    lj: usize,
    u0: f64,
    v0: f64,
    q0: f64,
    t0: f64,
    dp: f64,
    lnpr: f64,
    alph: f64,
    p_mid: f64,
    phi_explicit: Option<f64>,
    skipna: bool,
    t_ref_h: f64,
    thermo: &CustomThermo,
    formulation: BudgetFormulation,
) -> bool {
    let gap = tile.last_t.as_deref_mut().map(|s| &mut s[lj]);
    step_budget_layer(
        &mut tile.m,
        lj,
        u0,
        v0,
        q0,
        t0,
        dp,
        lnpr,
        alph,
        p_mid,
        phi_explicit,
        &mut tile.phi_half[lj],
        gap,
        skipna,
        t_ref_h,
        thermo,
        formulation,
    )
}

#[allow(clippy::too_many_arguments)]
fn run_budget_1d_tiles<F>(
    tile_refs: Vec<BudgetTile<'_>>,
    ncol: usize,
    chunk_levels: usize,
    stream_tile: usize,
    reversed: bool,
    skipna: bool,
    t_ref_h: f64,
    thermo: &CustomThermo,
    formulation: BudgetFormulation,
    u_chunk: FloatSlice<'_>,
    v_chunk: FloatSlice<'_>,
    q_chunk: FloatSlice<'_>,
    t_chunk: FloatSlice<'_>,
    phi_chunk: Option<FloatSlice<'_>>,
    layer_geom: F,
) where
    F: Fn(usize, usize, bool) -> (f64, f64, f64, f64) + Sync,
{
    let run_tile = |(t_idx, mut tile): (usize, BudgetTile<'_>)| {
        let col_start = t_idx.saturating_mul(stream_tile);
        let tile_cols = tile.m.m_dry.len();
        if let Some((u_s, v_s, q_s, t_s, phi_s)) =
            as_homogeneous_f32(u_chunk, v_chunk, q_chunk, t_chunk, phi_chunk)
        {
            for lj in 0..tile_cols {
                if !skipna && tile.m.nan_hit[lj] != 0 {
                    continue;
                }
                let j = col_start.saturating_add(lj);
                let off = j.saturating_mul(chunk_levels);
                let end = off.saturating_add(chunk_levels);
                let u_col = &u_s[off..end];
                let v_col = &v_s[off..end];
                let q_col = &q_s[off..end];
                let t_col = &t_s[off..end];
                let phi_col = phi_s.map(|s| &s[off..end]);
                let mut phi_b = tile.phi_half[lj];
                let mut gap_slot = tile.last_t.as_deref_mut().map(|s| &mut s[lj]);

                let mut step_k = |lk: usize| -> bool {
                    let (dp, lnpr, alph, p_mid) = layer_geom(j, lk, phi_col.is_none());
                    step_budget_layer(
                        &mut tile.m,
                        lj,
                        f64::from(u_col[lk]),
                        f64::from(v_col[lk]),
                        f64::from(q_col[lk]),
                        f64::from(t_col[lk]),
                        dp,
                        lnpr,
                        alph,
                        p_mid,
                        phi_col.map(|pc| f64::from(pc[lk])),
                        &mut phi_b,
                        gap_slot.as_deref_mut(),
                        skipna,
                        t_ref_h,
                        thermo,
                        formulation,
                    )
                };

                if !reversed {
                    for lk in (0..chunk_levels).rev() {
                        if !step_k(lk) {
                            break;
                        }
                    }
                } else {
                    for lk in 0..chunk_levels {
                        if !step_k(lk) {
                            break;
                        }
                    }
                }
                if phi_col.is_none() {
                    tile.phi_half[lj] = phi_b;
                }
            }
            return;
        }
        let mut u_buf = RowBuf::new();
        let mut v_buf = RowBuf::new();
        let mut q_buf = RowBuf::new();
        let mut t_buf = RowBuf::new();
        let mut phi_buf = RowBuf::new();
        for lj in 0..tile_cols {
            if !skipna && tile.m.nan_hit[lj] != 0 {
                continue;
            }
            let j = col_start.saturating_add(lj);
            let off = j.saturating_mul(chunk_levels);
            let u_col = u_chunk.read_slice_f64(off, chunk_levels, &mut u_buf);
            let v_col = v_chunk.read_slice_f64(off, chunk_levels, &mut v_buf);
            let q_col = q_chunk.read_slice_f64(off, chunk_levels, &mut q_buf);
            let t_col = t_chunk.read_slice_f64(off, chunk_levels, &mut t_buf);
            let phi_col = phi_chunk.map(|s| s.read_slice_f64(off, chunk_levels, &mut phi_buf));
            let mut phi_b = tile.phi_half[lj];
            let mut gap_slot = tile.last_t.as_deref_mut().map(|s| &mut s[lj]);

            let mut step_k = |lk: usize| -> bool {
                let (dp, lnpr, alph, p_mid) = layer_geom(j, lk, phi_col.is_none());
                step_budget_layer(
                    &mut tile.m,
                    lj,
                    u_col[lk],
                    v_col[lk],
                    q_col[lk],
                    t_col[lk],
                    dp,
                    lnpr,
                    alph,
                    p_mid,
                    phi_col.map(|pc| pc[lk]),
                    &mut phi_b,
                    gap_slot.as_deref_mut(),
                    skipna,
                    t_ref_h,
                    thermo,
                    formulation,
                )
            };

            if !reversed {
                for lk in (0..chunk_levels).rev() {
                    if !step_k(lk) {
                        break;
                    }
                }
            } else {
                for lk in 0..chunk_levels {
                    if !step_k(lk) {
                        break;
                    }
                }
            }
            if phi_col.is_none() {
                tile.phi_half[lj] = phi_b;
            }
        }
    };

    let indexed: Vec<_> = tile_refs.into_iter().enumerate().collect();
    par_for_each_vec(
        indexed,
        should_parallelize(ncol.saturating_mul(chunk_levels)),
        run_tile,
    );
}

struct BudgetMomentsTile<'a> {
    m_dry: &'a mut [f64],
    m_q: &'a mut [f64],
    m_lq: &'a mut [f64],
    m_h: &'a mut [f64],
    m_h_storage: &'a mut [f64],
    f_dry_u: &'a mut [f64],
    f_dry_v: &'a mut [f64],
    f_q_u: &'a mut [f64],
    f_q_v: &'a mut [f64],
    f_lq_u: &'a mut [f64],
    f_lq_v: &'a mut [f64],
    f_h_u: &'a mut [f64],
    f_h_v: &'a mut [f64],
    m_uu: &'a mut [f64],
    m_uv: &'a mut [f64],
    m_vv: &'a mut [f64],
    f_ku: &'a mut [f64],
    f_kv: &'a mut [f64],
    any_finite: &'a mut [u8],
    nan_hit: &'a mut [u8],
}

struct BudgetTile<'a> {
    m: BudgetMomentsTile<'a>,
    phi_half: &'a mut [f64],
    last_t: Option<&'a mut [HydroGapState]>,
}

#[allow(clippy::too_many_arguments)]
fn collect_budget_tiles_1d<'a>(
    m_dry: &'a mut [f64],
    m_q: &'a mut [f64],
    m_lq: &'a mut [f64],
    m_h: &'a mut [f64],
    m_h_storage: &'a mut [f64],
    f_dry_u: &'a mut [f64],
    f_dry_v: &'a mut [f64],
    f_q_u: &'a mut [f64],
    f_q_v: &'a mut [f64],
    f_lq_u: &'a mut [f64],
    f_lq_v: &'a mut [f64],
    f_h_u: &'a mut [f64],
    f_h_v: &'a mut [f64],
    m_uu: &'a mut [f64],
    m_uv: &'a mut [f64],
    m_vv: &'a mut [f64],
    f_ku: &'a mut [f64],
    f_kv: &'a mut [f64],
    phi_half: &'a mut [f64],
    last_t: Option<&'a mut [HydroGapState]>,
    any_finite: &'a mut [u8],
    nan_hit: &'a mut [u8],
    tile_w: usize,
    cap: usize,
) -> Vec<BudgetTile<'a>> {
    let mut out = Vec::with_capacity(cap);
    let mut it_md = m_dry.chunks_mut(tile_w);
    let mut it_mq = m_q.chunks_mut(tile_w);
    let mut it_ml = m_lq.chunks_mut(tile_w);
    let mut it_mh = m_h.chunks_mut(tile_w);
    let mut it_ms = m_h_storage.chunks_mut(tile_w);
    let mut it_fdu = f_dry_u.chunks_mut(tile_w);
    let mut it_fdv = f_dry_v.chunks_mut(tile_w);
    let mut it_fqu = f_q_u.chunks_mut(tile_w);
    let mut it_fqv = f_q_v.chunks_mut(tile_w);
    let mut it_flu = f_lq_u.chunks_mut(tile_w);
    let mut it_flv = f_lq_v.chunks_mut(tile_w);
    let mut it_fhu = f_h_u.chunks_mut(tile_w);
    let mut it_fhv = f_h_v.chunks_mut(tile_w);
    let mut it_muu = m_uu.chunks_mut(tile_w);
    let mut it_muv = m_uv.chunks_mut(tile_w);
    let mut it_mvv = m_vv.chunks_mut(tile_w);
    let mut it_fku = f_ku.chunks_mut(tile_w);
    let mut it_fkv = f_kv.chunks_mut(tile_w);
    let mut it_phi = phi_half.chunks_mut(tile_w);
    let mut it_lt = last_t.map(|s| s.chunks_mut(tile_w));
    let mut it_any = any_finite.chunks_mut(tile_w);
    let mut it_nan = nan_hit.chunks_mut(tile_w);

    while let (
        Some(md),
        Some(mq),
        Some(ml),
        Some(mh),
        Some(ms),
        Some(fdu),
        Some(fdv),
        Some(fqu),
        Some(fqv),
        Some(flu),
        Some(flv),
        Some(fhu),
        Some(fhv),
        Some(muu),
        Some(muv),
        Some(mvv),
        Some(fku),
        Some(fkv),
        Some(phi),
        Some(any),
        Some(nan),
    ) = (
        it_md.next(),
        it_mq.next(),
        it_ml.next(),
        it_mh.next(),
        it_ms.next(),
        it_fdu.next(),
        it_fdv.next(),
        it_fqu.next(),
        it_fqv.next(),
        it_flu.next(),
        it_flv.next(),
        it_fhu.next(),
        it_fhv.next(),
        it_muu.next(),
        it_muv.next(),
        it_mvv.next(),
        it_fku.next(),
        it_fkv.next(),
        it_phi.next(),
        it_any.next(),
        it_nan.next(),
    ) {
        let lt = it_lt.as_mut().and_then(Iterator::next);
        out.push(BudgetTile {
            m: BudgetMomentsTile {
                m_dry: md,
                m_q: mq,
                m_lq: ml,
                m_h: mh,
                m_h_storage: ms,
                f_dry_u: fdu,
                f_dry_v: fdv,
                f_q_u: fqu,
                f_q_v: fqv,
                f_lq_u: flu,
                f_lq_v: flv,
                f_h_u: fhu,
                f_h_v: fhv,
                m_uu: muu,
                m_uv: muv,
                m_vv: mvv,
                f_ku: fku,
                f_kv: fkv,
                any_finite: any,
                nan_hit: nan,
            },
            phi_half: phi,
            last_t: lt,
        });
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn collect_budget_tiles_strided<'a>(
    m_dry: &'a mut [f64],
    m_q: &'a mut [f64],
    m_lq: &'a mut [f64],
    m_h: &'a mut [f64],
    m_h_storage: &'a mut [f64],
    f_dry_u: &'a mut [f64],
    f_dry_v: &'a mut [f64],
    f_q_u: &'a mut [f64],
    f_q_v: &'a mut [f64],
    f_lq_u: &'a mut [f64],
    f_lq_v: &'a mut [f64],
    f_h_u: &'a mut [f64],
    f_h_v: &'a mut [f64],
    m_uu: &'a mut [f64],
    m_uv: &'a mut [f64],
    m_vv: &'a mut [f64],
    f_ku: &'a mut [f64],
    f_kv: &'a mut [f64],
    phi_half: &'a mut [f64],
    last_t: Option<&'a mut [HydroGapState]>,
    any_finite: &'a mut [u8],
    nan_hit: &'a mut [u8],
    n_outer: usize,
    n_inner: usize,
    tile_w: usize,
) -> Vec<(usize, usize, BudgetTile<'a>)> {
    if n_outer == 0 || n_inner == 0 {
        return Vec::new();
    }
    let eff_tile_w = tile_w.max(1);
    let tiles_per_row = n_inner.div_ceil(eff_tile_w);
    let mut out = Vec::with_capacity(n_outer.saturating_mul(tiles_per_row));
    let mut r_md = m_dry.chunks_exact_mut(n_inner);
    let mut r_mq = m_q.chunks_exact_mut(n_inner);
    let mut r_ml = m_lq.chunks_exact_mut(n_inner);
    let mut r_mh = m_h.chunks_exact_mut(n_inner);
    let mut r_ms = m_h_storage.chunks_exact_mut(n_inner);
    let mut r_fdu = f_dry_u.chunks_exact_mut(n_inner);
    let mut r_fdv = f_dry_v.chunks_exact_mut(n_inner);
    let mut r_fqu = f_q_u.chunks_exact_mut(n_inner);
    let mut r_fqv = f_q_v.chunks_exact_mut(n_inner);
    let mut r_flu = f_lq_u.chunks_exact_mut(n_inner);
    let mut r_flv = f_lq_v.chunks_exact_mut(n_inner);
    let mut r_fhu = f_h_u.chunks_exact_mut(n_inner);
    let mut r_fhv = f_h_v.chunks_exact_mut(n_inner);
    let mut r_muu = m_uu.chunks_exact_mut(n_inner);
    let mut r_muv = m_uv.chunks_exact_mut(n_inner);
    let mut r_mvv = m_vv.chunks_exact_mut(n_inner);
    let mut r_fku = f_ku.chunks_exact_mut(n_inner);
    let mut r_fkv = f_kv.chunks_exact_mut(n_inner);
    let mut r_phi = phi_half.chunks_exact_mut(n_inner);
    let mut r_lt = last_t.map(|s| s.chunks_exact_mut(n_inner));
    let mut r_any = any_finite.chunks_exact_mut(n_inner);
    let mut r_nan = nan_hit.chunks_exact_mut(n_inner);

    let mut o = 0usize;
    while let (
        Some(md),
        Some(mq),
        Some(ml),
        Some(mh),
        Some(ms),
        Some(fdu),
        Some(fdv),
        Some(fqu),
        Some(fqv),
        Some(flu),
        Some(flv),
        Some(fhu),
        Some(fhv),
        Some(muu),
        Some(muv),
        Some(mvv),
        Some(fku),
        Some(fkv),
        Some(phi),
        Some(any),
        Some(nan),
    ) = (
        r_md.next(),
        r_mq.next(),
        r_ml.next(),
        r_mh.next(),
        r_ms.next(),
        r_fdu.next(),
        r_fdv.next(),
        r_fqu.next(),
        r_fqv.next(),
        r_flu.next(),
        r_flv.next(),
        r_fhu.next(),
        r_fhv.next(),
        r_muu.next(),
        r_muv.next(),
        r_mvv.next(),
        r_fku.next(),
        r_fkv.next(),
        r_phi.next(),
        r_any.next(),
        r_nan.next(),
    ) {
        if o >= n_outer {
            break;
        }
        let lt = r_lt.as_mut().and_then(Iterator::next);
        let row_tiles = collect_budget_tiles_1d(
            md,
            mq,
            ml,
            mh,
            ms,
            fdu,
            fdv,
            fqu,
            fqv,
            flu,
            flv,
            fhu,
            fhv,
            muu,
            muv,
            mvv,
            fku,
            fkv,
            phi,
            lt,
            any,
            nan,
            eff_tile_w,
            tiles_per_row,
        );
        for (t_idx, tile) in row_tiles.into_iter().enumerate() {
            out.push((o, t_idx.saturating_mul(eff_tile_w), tile));
        }
        o = o.saturating_add(1);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_close_nan(got: &[f64], ref_vals: &[f64], rtol: f64, atol: f64) {
        assert_eq!(got.len(), ref_vals.len());
        for (i, (&g, &r)) in got.iter().zip(ref_vals.iter()).enumerate() {
            if g.is_nan() && r.is_nan() {
                continue;
            }
            let tol = atol + rtol * r.abs();
            assert!(
                (g - r).abs() <= tol,
                "idx {i}: got={g}, ref={r}, diff={}",
                (g - r).abs()
            );
        }
    }

    #[test]
    fn test_budget_merge_bitmask_coords_empty_and_skipna_phi_bot() {
        let ak = [100.0, 20_000.0, 40_000.0, 30_000.0, 15_000.0, 5_000.0, 0.0];
        let bk = [0.0, 0.05, 0.15, 0.40, 0.65, 0.85, 1.0];
        let nlev = 6;
        let ncol = 2;
        let ps = [100_000.0, 96_000.0];
        let tc = ThermodynamicConstants::default();
        let cfg = BudgetConfig {
            input_itemsize: 8,
            ..BudgetConfig::default()
        };
        let u = [
            10.0, 12.0, 8.0, 6.0, 4.0, 2.0, -5.0, -3.0, 1.0, 3.0, 5.0, 7.0,
        ];
        let v = [2.0, 1.0, -1.0, -2.0, 3.0, 4.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let q = [
            1e-4, 5e-4, 2e-3, 5e-3, 9e-3, 1.2e-2, 1e-4, 4e-4, 1.5e-3, 4e-3, 8e-3, 1.1e-2,
        ];
        let t = [
            220.0, 235.0, 250.0, 265.0, 278.0, 288.0, 218.0, 232.0, 248.0, 262.0, 275.0, 285.0,
        ];
        let phi = [
            150_000.0, 110_000.0, 75_000.0, 45_000.0, 22_000.0, 6_000.0, 148_000.0, 108_000.0,
            73_000.0, 44_000.0, 21_000.0, 5_500.0,
        ];

        // Monolithic reference with explicit phi
        let mut mono =
            StreamingBudgetAccumulator::new_hybrid(&ak, &bk, &ps, None, tc, cfg).unwrap();
        mono.update_hybrid_chunk::<f64, f64>(0, 6, &u, &v, &q, &t, Some(&phi), 2, 1)
            .unwrap();
        let ref_m = mono.finalize().unwrap();

        // Split into [0,3) and [3,6) and merge into an empty phi=None accumulator
        let slice_cols = |arr: &[f64], ks: usize, ke: usize| -> Vec<f64> {
            let mut out = Vec::new();
            for j in 0..ncol {
                out.extend_from_slice(&arr[j * nlev + ks..j * nlev + ke]);
            }
            out
        };
        let mut a0 = StreamingBudgetAccumulator::new_hybrid(&ak, &bk, &ps, None, tc, cfg).unwrap();
        a0.update_hybrid_chunk::<f64, f64>(
            0,
            3,
            &slice_cols(&u, 0, 3),
            &slice_cols(&v, 0, 3),
            &slice_cols(&q, 0, 3),
            &slice_cols(&t, 0, 3),
            Some(&slice_cols(&phi, 0, 3)),
            2,
            1,
        )
        .unwrap();
        let mut a1 = StreamingBudgetAccumulator::new_hybrid(&ak, &bk, &ps, None, tc, cfg).unwrap();
        a1.update_hybrid_chunk::<f64, f64>(
            3,
            6,
            &slice_cols(&u, 3, 6),
            &slice_cols(&v, 3, 6),
            &slice_cols(&q, 3, 6),
            &slice_cols(&t, 3, 6),
            Some(&slice_cols(&phi, 3, 6)),
            2,
            1,
        )
        .unwrap();

        let mut merged =
            StreamingBudgetAccumulator::new_hybrid(&ak, &bk, &ps, None, tc, cfg).unwrap();
        merged.merge(&a0).unwrap();
        merged.merge(&a1).unwrap();
        assert!(merged.is_complete());
        let got_m = merged.finalize().unwrap();
        assert_close_nan(&got_m.m_dry, &ref_m.m_dry, 1e-11, 1e-12);
        assert_close_nan(&got_m.m_h, &ref_m.m_h, 1e-11, 1e-12);
        assert_close_nan(&got_m.m_h_storage, &ref_m.m_h_storage, 1e-11, 1e-12);
        assert_close_nan(&got_m.f_h_u, &ref_m.f_h_u, 1e-11, 1e-12);
        assert_close_nan(&got_m.f_ku, &ref_m.f_ku, 1e-11, 1e-12);

        // Reject overlapping/duplicate chunks (both direct update and merge)
        let mut dup = StreamingBudgetAccumulator::new_hybrid(&ak, &bk, &ps, None, tc, cfg).unwrap();
        dup.update_hybrid_chunk::<f64, f64>(
            3,
            6,
            &slice_cols(&u, 3, 6),
            &slice_cols(&v, 3, 6),
            &slice_cols(&q, 3, 6),
            &slice_cols(&t, 3, 6),
            Some(&slice_cols(&phi, 3, 6)),
            2,
            1,
        )
        .unwrap();
        assert!(dup
            .update_hybrid_chunk::<f64, f64>(
                3,
                6,
                &slice_cols(&u, 3, 6),
                &slice_cols(&v, 3, 6),
                &slice_cols(&q, 3, 6),
                &slice_cols(&t, 3, 6),
                Some(&slice_cols(&phi, 3, 6)),
                2,
                1,
            )
            .is_err());
        assert!(dup.merge(&a1).is_err());

        // Reject hybrid vs pressure, mismatched ps, and reversed order
        let p_acc =
            StreamingBudgetAccumulator::new_pressure(ncol, nlev, false, None, tc, cfg).unwrap();
        assert!(merged.merge(&p_acc).is_err());

        let ps_other = [99_000.0, 96_000.0];
        let mut a1_ps =
            StreamingBudgetAccumulator::new_hybrid(&ak, &bk, &ps_other, None, tc, cfg).unwrap();
        a1_ps
            .update_hybrid_chunk::<f64, f64>(
                3,
                6,
                &slice_cols(&u, 3, 6),
                &slice_cols(&v, 3, 6),
                &slice_cols(&q, 3, 6),
                &slice_cols(&t, 3, 6),
                Some(&slice_cols(&phi, 3, 6)),
                2,
                1,
            )
            .unwrap();
        assert!(a0.merge(&a1_ps).is_err());

        let ak_rev: Vec<f64> = ak.iter().copied().rev().collect();
        let bk_rev: Vec<f64> = bk.iter().copied().rev().collect();
        let a1_rev =
            StreamingBudgetAccumulator::new_hybrid(&ak_rev, &bk_rev, &ps, None, tc, cfg).unwrap();
        assert!(a0.merge(&a1_rev).is_err());

        // phi=None, skipna=True with T[k]=NaN advances phi_bot across skipped layer
        let cfg_skip = BudgetConfig {
            skipna: true,
            input_itemsize: 8,
            ..BudgetConfig::default()
        };
        let t_iso = [270.0_f64; 12];
        let mut t_iso_nan = t_iso;
        t_iso_nan[3] = f64::NAN;
        let q_iso = [0.004_f64; 12];

        // Compute exact hydrostatic phi for isothermal t_iso
        let mut phi_iso = [0.0_f64; 12];
        let custom = tc.into_effective_custom().unwrap();
        for j in 0..ncol {
            let mut pb = 0.0_f64;
            for k in (0..nlev).rev() {
                let pt = ak[k] + bk[k] * ps[j];
                let pbot = ak[k + 1] + bk[k + 1] * ps[j];
                let (lnpr, alph) =
                    eval_gphpre_layer_fast(pt, pbot, k == 0, false, custom.top_pressure());
                let rt = custom.r_moist(q_iso[j * nlev + k]) * t_iso[j * nlev + k];
                phi_iso[j * nlev + k] = pb + alph * rt;
                pb += rt * lnpr;
            }
        }
        let mut exp_acc =
            StreamingBudgetAccumulator::new_hybrid(&ak, &bk, &ps, None, tc, cfg_skip).unwrap();
        exp_acc
            .update_hybrid_chunk::<f64, f64>(0, 6, &u, &v, &q_iso, &t_iso_nan, Some(&phi_iso), 2, 1)
            .unwrap();
        let ref_skip = exp_acc.finalize().unwrap();

        let mut hydro_acc =
            StreamingBudgetAccumulator::new_hybrid(&ak, &bk, &ps, None, tc, cfg_skip).unwrap();
        hydro_acc
            .update_hybrid_chunk::<f64, f64>(
                3,
                6,
                &slice_cols(&u, 3, 6),
                &slice_cols(&v, 3, 6),
                &slice_cols(&q_iso, 3, 6),
                &slice_cols(&t_iso_nan, 3, 6),
                None::<&[f64]>,
                2,
                1,
            )
            .unwrap();
        hydro_acc
            .update_hybrid_chunk::<f64, f64>(
                0,
                3,
                &slice_cols(&u, 0, 3),
                &slice_cols(&v, 0, 3),
                &slice_cols(&q_iso, 0, 3),
                &slice_cols(&t_iso_nan, 0, 3),
                None::<&[f64]>,
                2,
                1,
            )
            .unwrap();
        let got_skip = hydro_acc.finalize().unwrap();
        assert_close_nan(&got_skip.m_h, &ref_skip.m_h, 1e-12, 1e-12);
        assert_close_nan(&got_skip.m_h_storage, &ref_skip.m_h_storage, 1e-12, 1e-12);
        assert_close_nan(&got_skip.f_h_u, &ref_skip.f_h_u, 1e-12, 1e-12);

        // Verify exact Moist First-Law identity m_h - m_h_storage == (1/g) ∫ R_m * T dp (absolute T),
        // hydrostatic h - R_m*T + Phi vs h_sens + Phi_s boundary parity for p_top > 0,
        // explicit retv override, two-T_ref Atmospheric invariance, and consume=False/True parity.
        let orog = [1_500.0_f64, 4_200.0_f64];
        let mut with_phis =
            StreamingBudgetAccumulator::new_hybrid(&ak, &bk, &ps, Some(&orog), tc, cfg).unwrap();
        with_phis
            .update_hybrid_chunk::<f64, f64>(
                3,
                6,
                &slice_cols(&u, 3, 6),
                &slice_cols(&v, 3, 6),
                &slice_cols(&q, 3, 6),
                &slice_cols(&t, 3, 6),
                None::<&[f64]>,
                2,
                1,
            )
            .unwrap();
        with_phis
            .update_hybrid_chunk::<f64, f64>(
                0,
                3,
                &slice_cols(&u, 0, 3),
                &slice_cols(&v, 0, 3),
                &slice_cols(&q, 0, 3),
                &slice_cols(&t, 0, 3),
                None::<&[f64]>,
                2,
                1,
            )
            .unwrap();
        let mom_nc = with_phis.finalize().unwrap();
        let mut ref_rm_t = vec![0.0_f64; ncol];
        let mut ref_hs_phis = vec![0.0_f64; ncol];
        for j in 0..ncol {
            let mut phi_b = orog[j];
            for k in (0..nlev).rev() {
                let p0 = ak[k] + bk[k] * ps[j];
                let p1 = ak[k + 1] + bk[k + 1] * ps[j];
                let idx = j * nlev + k;
                let rm = custom.r_moist(q[idx]);
                let (lnpr, _alph) =
                    eval_gphpre_layer_fast(p0, p1, k == 0, false, custom.top_pressure());
                phi_b += rm * t[idx] * lnpr;
                ref_rm_t[j] += (rm * t[idx] * (p1 - p0)) / tc.g;
                let cp_eff = (1.0 - q[idx]) * tc.cp_dry + q[idx] * tc.c_liquid;
                ref_hs_phis[j] += ((cp_eff * t[idx] + orog[j]) * (p1 - p0)) / tc.g;
            }
            let p_top = ak[0] + bk[0] * ps[j];
            let boundary_term = p_top * (phi_b - orog[j]) / tc.g;
            assert_close_nan(
                &[mom_nc.m_h[j] - mom_nc.m_h_storage[j]],
                &[ref_rm_t[j]],
                1e-12,
                1e-9,
            );
            assert_close_nan(
                &[mom_nc.m_h_storage[j]],
                &[ref_hs_phis[j] - boundary_term],
                1e-12,
                1e-8,
            );
        }

        // Explicit retv override must propagate identically into r_moist(q) for both Phi and m_h_storage.
        let tc_retv = ThermodynamicConstants::from_overrides(
            None,
            None,
            Some(0.62),
            None,
            None,
            None,
            None,
            None,
            None,
        )
        .unwrap();
        let mut acc_retv =
            StreamingBudgetAccumulator::new_hybrid(&ak, &bk, &ps, Some(&orog), tc_retv, cfg)
                .unwrap();
        acc_retv
            .update_hybrid_chunk::<f64, f64>(
                3,
                6,
                &slice_cols(&u, 3, 6),
                &slice_cols(&v, 3, 6),
                &slice_cols(&q, 3, 6),
                &slice_cols(&t, 3, 6),
                None::<&[f64]>,
                2,
                1,
            )
            .unwrap();
        acc_retv
            .update_hybrid_chunk::<f64, f64>(
                0,
                3,
                &slice_cols(&u, 0, 3),
                &slice_cols(&v, 0, 3),
                &slice_cols(&q, 0, 3),
                &slice_cols(&t, 0, 3),
                None::<&[f64]>,
                2,
                1,
            )
            .unwrap();
        let mom_retv = acc_retv.finalize().unwrap();
        for j in 0..ncol {
            let mut expected_diff = 0.0_f64;
            for k in 0..nlev {
                let p0 = ak[k] + bk[k] * ps[j];
                let p1 = ak[k + 1] + bk[k + 1] * ps[j];
                let idx = j * nlev + k;
                expected_diff +=
                    tc_retv.rd * (1.0 + 0.62 * q[idx]) * t[idx] * (p1 - p0) / tc_retv.g;
            }
            assert_close_nan(
                &[mom_retv.m_h[j] - mom_retv.m_h_storage[j]],
                &[expected_diff],
                1e-12,
                1e-9,
            );
            assert!((mom_retv.m_h_storage[j] - mom_nc.m_h_storage[j]).abs() > 1.0);
        }

        // Two-T_ref invariance for Atmospheric: shifting T_0 shifts both m_h and m_h_storage
        // by exact -c_pd * T_0 * m_dry.
        let cfg_atmo_0 = BudgetConfig {
            input_itemsize: 8,
            enthalpy_reference_temp: Some(0.0),
            formulation: BudgetFormulation::Atmospheric,
            ..BudgetConfig::default()
        };
        let cfg_atmo_t0 = BudgetConfig {
            enthalpy_reference_temp: Some(273.15),
            ..cfg_atmo_0
        };
        let mut atmo_0 =
            StreamingBudgetAccumulator::new_hybrid(&ak, &bk, &ps, Some(&orog), tc, cfg_atmo_0)
                .unwrap();
        let mut atmo_t0 =
            StreamingBudgetAccumulator::new_hybrid(&ak, &bk, &ps, Some(&orog), tc, cfg_atmo_t0)
                .unwrap();
        for (ks, ke) in [(3, 6), (0, 3)] {
            let uc = slice_cols(&u, ks, ke);
            let vc = slice_cols(&v, ks, ke);
            let qc = slice_cols(&q, ks, ke);
            let tc_s = slice_cols(&t, ks, ke);
            atmo_0
                .update_hybrid_chunk::<f64, f64>(ks, ke, &uc, &vc, &qc, &tc_s, None::<&[f64]>, 2, 1)
                .unwrap();
            atmo_t0
                .update_hybrid_chunk::<f64, f64>(ks, ke, &uc, &vc, &qc, &tc_s, None::<&[f64]>, 2, 1)
                .unwrap();
        }
        let m_a0 = atmo_0.finalize().unwrap();
        let m_at0 = atmo_t0.finalize().unwrap();
        for j in 0..ncol {
            let expected_shift = -tc.cp_dry * 273.15 * m_a0.m_dry[j];
            assert_close_nan(
                &[m_at0.m_h[j] - m_a0.m_h[j]],
                &[expected_shift],
                1e-12,
                1e-8,
            );
            assert_close_nan(
                &[m_at0.m_h_storage[j] - m_a0.m_h_storage[j]],
                &[expected_shift],
                1e-12,
                1e-8,
            );
        }
        let fin_nc = with_phis
            .finalize_budget(&[0.2, -0.3], &[-0.1, 0.4])
            .unwrap();
        let fin_c = with_phis
            .finalize_budget_with_consume(&[0.2, -0.3], &[-0.1, 0.4], true)
            .unwrap();
        assert_eq!(fin_nc.m_total_storage, fin_c.m_total_storage);
        for j in 0..ncol {
            assert_eq!(
                fin_nc.m_total_storage[j],
                mom_nc.m_h_storage[j] + mom_nc.m_lq[j] + fin_nc.m_k[j]
            );
        }
        // Shifting surface geopotential adds delta_phis * (m_dry + m_q) to m_h_storage
        let mut without_phis =
            StreamingBudgetAccumulator::new_hybrid(&ak, &bk, &ps, None, tc, cfg).unwrap();
        without_phis
            .update_hybrid_chunk::<f64, f64>(
                3,
                6,
                &slice_cols(&u, 3, 6),
                &slice_cols(&v, 3, 6),
                &slice_cols(&q, 3, 6),
                &slice_cols(&t, 3, 6),
                None::<&[f64]>,
                2,
                1,
            )
            .unwrap();
        without_phis
            .update_hybrid_chunk::<f64, f64>(
                0,
                3,
                &slice_cols(&u, 0, 3),
                &slice_cols(&v, 0, 3),
                &slice_cols(&q, 0, 3),
                &slice_cols(&t, 0, 3),
                None::<&[f64]>,
                2,
                1,
            )
            .unwrap();
        let mom_zero = without_phis.finalize().unwrap();
        for j in 0..ncol {
            let expected_shift = orog[j] * (mom_zero.m_dry[j] + mom_zero.m_q[j]);
            assert_close_nan(
                &[mom_nc.m_h_storage[j] - mom_zero.m_h_storage[j]],
                &[expected_shift],
                1e-12,
                1e-10,
            );
        }

        // Empty (ncol == 0) boundary
        let empty_acc =
            StreamingBudgetAccumulator::new_pressure(0, nlev, false, None, tc, cfg).unwrap();
        let empty_mom = empty_acc.finalize().unwrap();
        assert!(empty_mom.m_h_storage.is_empty());
        let empty_fin = empty_acc.finalize_budget(&[], &[]).unwrap();
        assert!(empty_fin.m_total_storage.is_empty());
    }

    #[test]
    fn pressure_chunk_rejects_invalid_half_pressures_and_preserves_state() {
        let tc = ThermodynamicConstants::default();
        let nlev = 6usize;

        // Helper to build a 3D p_half array of shape (n_outer, n_half, n_inner) from per-column profiles.
        let pack_p_half = |profiles: &[Vec<f64>], n_outer: usize, n_inner: usize| -> Vec<f64> {
            let n_half = profiles[0].len();
            let mut out = vec![0.0_f64; n_outer * n_half * n_inner];
            for o in 0..n_outer {
                for i in 0..n_inner {
                    let col = o * n_inner + i;
                    for k in 0..n_half {
                        out[o * n_half * n_inner + k * n_inner + i] = profiles[col][k];
                    }
                }
            }
            out
        };

        let make_bad_profiles = |reversed: bool| -> Vec<(&'static str, Vec<f64>)> {
            if !reversed {
                vec![
                    ("inverted", vec![0.0, 50_000.0, 40_000.0, 70_000.0]),
                    ("duplicate", vec![0.0, 30_000.0, 30_000.0, 70_000.0]),
                    ("negative", vec![-100.0, 20_000.0, 50_000.0, 70_000.0]),
                ]
            } else {
                vec![
                    ("inverted", vec![100_000.0, 70_000.0, 80_000.0, 40_000.0]),
                    ("duplicate", vec![100_000.0, 70_000.0, 70_000.0, 40_000.0]),
                    ("negative", vec![100_000.0, 70_000.0, 40_000.0, -50.0]),
                ]
            }
        };

        for &reversed in &[false, true] {
            for &skipna in &[false, true] {
                let cfg = BudgetConfig {
                    skipna,
                    input_itemsize: 8,
                    ..BudgetConfig::default()
                };
                for &(n_outer, n_inner) in &[(2usize, 1usize), (2usize, 3usize)] {
                    let ncol = n_outer * n_inner;
                    let chunk_levels = 3usize;
                    let n_elems = ncol * chunk_levels;
                    let u = vec![5.0_f64; n_elems];
                    let v = vec![-2.0_f64; n_elems];
                    let q = vec![0.005_f64; n_elems];
                    let t = vec![280.0_f64; n_elems];
                    let phi = vec![10_000.0_f64; n_elems];

                    let valid_first = if !reversed {
                        vec![70_000.0, 85_000.0, 95_000.0, 100_000.0]
                    } else {
                        vec![100_000.0, 95_000.0, 85_000.0, 70_000.0]
                    };
                    let (first_ks, first_ke, second_ks, second_ke) = if !reversed {
                        (3, 6, 0, 3)
                    } else {
                        (0, 3, 3, 6)
                    };

                    for &p_is_1d in &[true, false] {
                        for (label, bad_prof) in make_bad_profiles(reversed) {
                            let mut acc = StreamingBudgetAccumulator::new_pressure(
                                ncol, nlev, reversed, None, tc, cfg,
                            )
                            .unwrap();

                            // Accumulate one valid chunk first so we can verify state is preserved on error.
                            let p_first = if p_is_1d {
                                valid_first.clone()
                            } else {
                                pack_p_half(&vec![valid_first.clone(); ncol], n_outer, n_inner)
                            };
                            acc.update_pressure_chunk::<f64, f64, f64>(
                                first_ks,
                                first_ke,
                                &u,
                                &v,
                                &q,
                                &t,
                                &p_first,
                                p_is_1d,
                                Some(&phi),
                                n_outer,
                                n_inner,
                            )
                            .unwrap();
                            let snap = acc.finalize().unwrap();
                            assert_eq!(acc.levels_accumulated(), chunk_levels);

                            // Put the invalid profile in the last column for 3D to exercise strided/tiled scans.
                            let p_bad = if p_is_1d {
                                bad_prof.clone()
                            } else {
                                let valid_second = if !reversed {
                                    vec![0.0, 20_000.0, 50_000.0, 70_000.0]
                                } else {
                                    vec![70_000.0, 50_000.0, 20_000.0, 0.0]
                                };
                                let mut profs = vec![valid_second; ncol];
                                profs[ncol - 1] = bad_prof.clone();
                                pack_p_half(&profs, n_outer, n_inner)
                            };

                            let err = acc
                                .update_pressure_chunk::<f64, f64, f64>(
                                    second_ks,
                                    second_ke,
                                    &u,
                                    &v,
                                    &q,
                                    &t,
                                    &p_bad,
                                    p_is_1d,
                                    Some(&phi),
                                    n_outer,
                                    n_inner,
                                )
                                .expect_err(&format!(
                                    "expected InvalidArgument for {label} \
                                     (reversed={reversed}, skipna={skipna}, p_is_1d={p_is_1d}, \
                                      n_outer={n_outer}, n_inner={n_inner})"
                                ));
                            assert!(
                                matches!(err, FullposError::InvalidArgument(_)),
                                "unexpected error variant for {label}: {err:?}"
                            );

                            // Verify levels_accumulated and moments are unchanged after rejection.
                            assert_eq!(acc.levels_accumulated(), chunk_levels);
                            let after = acc.finalize().unwrap();
                            assert_eq!(after.m_dry, snap.m_dry);
                            assert_eq!(after.m_q, snap.m_q);
                            assert_eq!(after.m_h, snap.m_h);
                            assert_eq!(after.m_h_storage, snap.m_h_storage);
                        }
                    }
                }
            }
        }

        // Valid chunks with NaN half-pressures preserve existing skipna behavior.
        let ncol = 1usize;
        let u = vec![4.0_f64; nlev];
        let v = vec![-1.0_f64; nlev];
        let q = vec![0.004_f64; nlev];
        let t = vec![275.0_f64; nlev];
        let phi = vec![5_000.0_f64; nlev];
        let p_with_nan = [
            0.0,
            20_000.0,
            f64::NAN,
            60_000.0,
            80_000.0,
            90_000.0,
            100_000.0,
        ];

        let cfg_skip = BudgetConfig {
            skipna: true,
            input_itemsize: 8,
            ..BudgetConfig::default()
        };
        let mut acc_skip =
            StreamingBudgetAccumulator::new_pressure(ncol, nlev, false, None, tc, cfg_skip)
                .unwrap();
        acc_skip
            .update_pressure_chunk::<f64, f64, f64>(
                0,
                nlev,
                &u,
                &v,
                &q,
                &t,
                &p_with_nan,
                true,
                Some(&phi),
                1,
                1,
            )
            .unwrap();
        let mom_skip = acc_skip.finalize().unwrap();
        // Layers 1 and 2 touch p_half[2] = NaN and are skipped; remaining dp sum is
        // (20_000 - 0) + (80_000 - 60_000) + (90_000 - 80_000) + (100_000 - 90_000) = 60_000 Pa.
        let expected_m_dry = (1.0 - 0.004) * 60_000.0 / tc.g;
        assert_close_nan(&mom_skip.m_dry, &[expected_m_dry], 1e-12, 1e-12);

        let cfg_noskip = BudgetConfig {
            skipna: false,
            input_itemsize: 8,
            ..BudgetConfig::default()
        };
        let mut acc_noskip =
            StreamingBudgetAccumulator::new_pressure(ncol, nlev, false, None, tc, cfg_noskip)
                .unwrap();
        acc_noskip
            .update_pressure_chunk::<f64, f64, f64>(
                0,
                nlev,
                &u,
                &v,
                &q,
                &t,
                &p_with_nan,
                true,
                Some(&phi),
                1,
                1,
            )
            .unwrap();
        let mom_noskip = acc_noskip.finalize().unwrap();
        assert!(mom_noskip.m_dry[0].is_nan());

        // Empty (ncol == 0) boundary: 1D invalid p_half is rejected, 3D empty p_half succeeds.
        let mut empty_1d =
            StreamingBudgetAccumulator::new_pressure(0, 3, false, None, tc, cfg_skip).unwrap();
        let err_empty_1d = empty_1d
            .update_pressure_chunk::<f64, f64, f64>(
                0,
                3,
                &[],
                &[],
                &[],
                &[],
                &[0.0, 50_000.0, 40_000.0, 100_000.0],
                true,
                None,
                0,
                1,
            )
            .unwrap_err();
        assert!(matches!(err_empty_1d, FullposError::InvalidArgument(_)));
        assert_eq!(empty_1d.levels_accumulated(), 0);

        let mut empty_3d =
            StreamingBudgetAccumulator::new_pressure(0, 3, false, None, tc, cfg_skip).unwrap();
        empty_3d
            .update_pressure_chunk::<f64, f64, f64>(
                0,
                3,
                &[],
                &[],
                &[],
                &[],
                &[],
                false,
                None,
                0,
                1,
            )
            .unwrap();
        assert_eq!(empty_3d.levels_accumulated(), 3);
    }

    #[test]
    fn mixed_precision_float_slice_in_matches_f64_hybrid_and_pressure() {
        let tc = ThermodynamicConstants::default();
        let nlev = 6usize;
        let ak = [0.0, 10_000.0, 25_000.0, 45_000.0, 65_000.0, 85_000.0, 0.0];
        let bk = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0];
        let p_half_1d_f32: [f32; 7] = [
            0.0, 12_000.0, 28_000.0, 48_000.0, 68_000.0, 86_000.0, 100_000.0,
        ];
        let p_half_1d_f64: Vec<f64> = p_half_1d_f32.iter().map(|&x| f64::from(x)).collect();

        for (n_outer, n_inner) in [(4usize, 1usize), (2usize, 3usize)] {
            let ncol = n_outer * n_inner;
            let ps = vec![100_500.0_f64; ncol];
            let phis = vec![250.0_f64; ncol];
            let total = ncol * nlev;
            let mut u32 = vec![0.0_f32; total];
            let mut v32 = vec![0.0_f32; total];
            let mut q32 = vec![0.0_f32; total];
            let mut t32 = vec![0.0_f32; total];
            let mut phi32 = vec![0.0_f32; total];
            for idx in 0..total {
                u32[idx] = 5.0 + (idx % 7) as f32 * 0.75;
                v32[idx] = -2.5 + (idx % 5) as f32 * 0.5;
                q32[idx] = 0.002 + (idx % 6) as f32 * 0.001;
                t32[idx] = 220.0 + (idx % 6) as f32 * 12.0;
                phi32[idx] = 10_000.0 + (idx % 6) as f32 * 8_000.0;
            }
            // Inject NaN into one column to verify skipna parity.
            q32[1] = f32::NAN;

            let u64: Vec<f64> = u32.iter().map(|&x| f64::from(x)).collect();
            let v64: Vec<f64> = v32.iter().map(|&x| f64::from(x)).collect();
            let q64: Vec<f64> = q32.iter().map(|&x| f64::from(x)).collect();
            let t64: Vec<f64> = t32.iter().map(|&x| f64::from(x)).collect();
            let phi64: Vec<f64> = phi32.iter().map(|&x| f64::from(x)).collect();

            for skipna in [false, true] {
                let cfg = BudgetConfig {
                    skipna,
                    input_itemsize: 4,
                    ..BudgetConfig::default()
                };

                // Hybrid mode: mixed f32 (u, v, q) + f64 (t, phi) vs all-f64 reference.
                let mut h_mix =
                    StreamingBudgetAccumulator::new_hybrid(&ak, &bk, &ps, Some(&phis), tc, cfg)
                        .unwrap();
                let mut h_ref =
                    StreamingBudgetAccumulator::new_hybrid(&ak, &bk, &ps, Some(&phis), tc, cfg)
                        .unwrap();
                h_mix
                    .update_hybrid_chunk_slices(
                        0,
                        nlev,
                        FloatSliceIn::F32(&u32),
                        FloatSliceIn::F32(&v32),
                        FloatSliceIn::F32(&q32),
                        FloatSliceIn::F64(&t64),
                        Some(FloatSliceIn::F64(&phi64)),
                        n_outer,
                        n_inner,
                    )
                    .unwrap();
                h_ref
                    .update_hybrid_chunk::<f64, f64>(
                        0,
                        nlev,
                        &u64,
                        &v64,
                        &q64,
                        &t64,
                        Some(&phi64),
                        n_outer,
                        n_inner,
                    )
                    .unwrap();
                let m_mix = h_mix.finalize().unwrap();
                let m_ref = h_ref.finalize().unwrap();
                assert_close_nan(&m_mix.m_dry, &m_ref.m_dry, 1e-11, 1e-12);
                assert_close_nan(&m_mix.m_q, &m_ref.m_q, 1e-11, 1e-12);
                assert_close_nan(&m_mix.m_h, &m_ref.m_h, 1e-11, 1e-12);
                assert_close_nan(&m_mix.f_h_u, &m_ref.f_h_u, 1e-11, 1e-12);
                assert_close_nan(&m_mix.f_ku, &m_ref.f_ku, 1e-11, 1e-12);

                // Pressure mode: mixed f32 (u, v, p_half, phi) + f64 (q, t) vs all-f64 reference.
                let mut p_mix = StreamingBudgetAccumulator::new_pressure(
                    ncol,
                    nlev,
                    false,
                    Some(&phis),
                    tc,
                    cfg,
                )
                .unwrap();
                let mut p_ref = StreamingBudgetAccumulator::new_pressure(
                    ncol,
                    nlev,
                    false,
                    Some(&phis),
                    tc,
                    cfg,
                )
                .unwrap();
                p_mix
                    .update_pressure_chunk_slices(
                        0,
                        nlev,
                        FloatSliceIn::F32(&u32),
                        FloatSliceIn::F32(&v32),
                        FloatSliceIn::F64(&q64),
                        FloatSliceIn::F64(&t64),
                        FloatSliceIn::F32(&p_half_1d_f32),
                        true,
                        Some(FloatSliceIn::F32(&phi32)),
                        n_outer,
                        n_inner,
                    )
                    .unwrap();
                p_ref
                    .update_pressure_chunk::<f64, f64, f64>(
                        0,
                        nlev,
                        &u64,
                        &v64,
                        &q64,
                        &t64,
                        &p_half_1d_f64,
                        true,
                        Some(&phi64),
                        n_outer,
                        n_inner,
                    )
                    .unwrap();
                let pm_mix = p_mix.finalize().unwrap();
                let pm_ref = p_ref.finalize().unwrap();
                assert_close_nan(&pm_mix.m_dry, &pm_ref.m_dry, 1e-11, 1e-12);
                assert_close_nan(&pm_mix.m_q, &pm_ref.m_q, 1e-11, 1e-12);
                assert_close_nan(&pm_mix.m_h, &pm_ref.m_h, 1e-11, 1e-12);
                assert_close_nan(&pm_mix.f_h_v, &pm_ref.f_h_v, 1e-11, 1e-12);
                assert_close_nan(&pm_mix.f_kv, &pm_ref.f_kv, 1e-11, 1e-12);
            }
        }
    }

    #[test]
    fn test_budget_pressure_cross_chunk_seam_inversions_and_atomicity() {
        let tc = ThermodynamicConstants::default();
        let cfg = BudgetConfig::default();
        let n_outer = 2;
        let n_inner = 2;
        let ncol = n_outer * n_inner;

        let build_p3d = |levels: &[f64]| -> Vec<f64> {
            let nh = levels.len();
            let mut out = vec![0.0_f64; n_outer * nh * n_inner];
            for o in 0..n_outer {
                for (k, &v) in levels.iter().enumerate() {
                    for i in 0..n_inner {
                        out[o * nh * n_inner + k * n_inner + i] = v;
                    }
                }
            }
            out
        };

        let u = vec![5.0_f64; ncol * 2];
        let v = vec![-3.0_f64; ncol * 2];
        let q = vec![0.004_f64; ncol * 2];
        let t = vec![275.0_f64; ncol * 2];
        let phi = vec![4_000.0_f64; ncol * 2];

        for p_is_1d in [true, false] {
            for reversed in [false, true] {
                let (p1, p2_bad, p2_ok) = if !reversed {
                    (
                        [0.0, 25_000.0, 50_000.0],
                        [45_000.0, 75_000.0, 100_000.0],
                        [50_000.0, 75_000.0, 100_000.0],
                    )
                } else {
                    (
                        [100_000.0, 75_000.0, 50_000.0],
                        [55_000.0, 25_000.0, 0.0],
                        [50_000.0, 25_000.0, 0.0],
                    )
                };
                let p1_buf = if p_is_1d { p1.to_vec() } else { build_p3d(&p1) };
                let p2_bad_buf = if p_is_1d {
                    p2_bad.to_vec()
                } else {
                    build_p3d(&p2_bad)
                };
                let p2_ok_buf = if p_is_1d {
                    p2_ok.to_vec()
                } else {
                    build_p3d(&p2_ok)
                };

                let mut acc =
                    StreamingBudgetAccumulator::new_pressure(ncol, 4, reversed, None, tc, cfg)
                        .unwrap();
                let mem0 = acc.estimate_memory_bytes(2).unwrap().state_bytes;
                acc.update_pressure_chunk::<f64, f64, f64>(
                    0,
                    2,
                    &u,
                    &v,
                    &q,
                    &t,
                    &p1_buf,
                    p_is_1d,
                    Some(&phi),
                    n_outer,
                    n_inner,
                )
                .unwrap();
                let mem1 = acc.estimate_memory_bytes(2).unwrap().state_bytes;
                assert!(mem1 > mem0);

                assert!(matches!(
                    acc.update_pressure_chunk::<f64, f64, f64>(
                        2,
                        4,
                        &u,
                        &v,
                        &q,
                        &t,
                        &p2_bad_buf,
                        p_is_1d,
                        Some(&phi),
                        n_outer,
                        n_inner,
                    ),
                    Err(FullposError::InvalidArgument(_))
                ));
                assert_eq!(acc.levels_accumulated(), 2);

                // Valid retry after rejection succeeds and matches reference
                acc.update_pressure_chunk::<f64, f64, f64>(
                    2,
                    4,
                    &u,
                    &v,
                    &q,
                    &t,
                    &p2_ok_buf,
                    p_is_1d,
                    Some(&phi),
                    n_outer,
                    n_inner,
                )
                .unwrap();
                let mem2 = acc.estimate_memory_bytes(2).unwrap().state_bytes;
                let expected_scratch = if p_is_1d {
                    0
                } else {
                    (ncol * std::mem::size_of::<f64>()) as u64
                };
                assert_eq!(mem2, mem1 + expected_scratch);
                let got = acc.finalize().unwrap();
                for &md in &got.m_dry {
                    assert!((md - (1.0 - 0.004) * 100_000.0 / tc.g).abs() < 1.0e-6);
                }

                acc.reset();
                assert_eq!(acc.estimate_memory_bytes(2).unwrap().state_bytes, mem0);
            }
        }
    }

    #[test]
    fn test_budget_pressure_merge_seam_validation() {
        let tc = ThermodynamicConstants::default();
        let cfg = BudgetConfig::default();
        let ncol = 2;
        let u = vec![4.0_f64; ncol * 2];
        let v = vec![2.0_f64; ncol * 2];
        let q = vec![0.005_f64; ncol * 2];
        let t = vec![280.0_f64; ncol * 2];
        let phi = vec![5_000.0_f64; ncol * 2];

        for reversed in [false, true] {
            let (p_left, p_right_bad, p_right_ok) = if !reversed {
                (
                    [0.0, 25_000.0, 50_000.0],
                    [40_000.0, 70_000.0, 100_000.0],
                    [50_000.0, 75_000.0, 100_000.0],
                )
            } else {
                (
                    [100_000.0, 75_000.0, 50_000.0],
                    [60_000.0, 30_000.0, 0.0],
                    [50_000.0, 25_000.0, 0.0],
                )
            };
            let mut left =
                StreamingBudgetAccumulator::new_pressure(ncol, 4, reversed, None, tc, cfg).unwrap();
            let mut right_bad =
                StreamingBudgetAccumulator::new_pressure(ncol, 4, reversed, None, tc, cfg).unwrap();
            let mut right_ok =
                StreamingBudgetAccumulator::new_pressure(ncol, 4, reversed, None, tc, cfg).unwrap();

            left.update_pressure_chunk::<f64, f64, f64>(
                0,
                2,
                &u,
                &v,
                &q,
                &t,
                &p_left,
                true,
                Some(&phi),
                ncol,
                1,
            )
            .unwrap();
            right_bad
                .update_pressure_chunk::<f64, f64, f64>(
                    2,
                    4,
                    &u,
                    &v,
                    &q,
                    &t,
                    &p_right_bad,
                    true,
                    Some(&phi),
                    ncol,
                    1,
                )
                .unwrap();
            right_ok
                .update_pressure_chunk::<f64, f64, f64>(
                    2,
                    4,
                    &u,
                    &v,
                    &q,
                    &t,
                    &p_right_ok,
                    true,
                    Some(&phi),
                    ncol,
                    1,
                )
                .unwrap();

            assert!(matches!(
                left.merge(&right_bad),
                Err(FullposError::InvalidArgument(_))
            ));
            assert_eq!(left.levels_accumulated(), 2);

            left.merge(&right_ok).unwrap();
            assert_eq!(left.levels_accumulated(), 4);
            let got = left.finalize().unwrap();
            for &md in &got.m_dry {
                assert!((md - (1.0 - 0.005) * 100_000.0 / tc.g).abs() < 1.0e-6);
            }
        }
    }

    #[test]
    fn test_budget_zero_pressure_top_after_nan_interface_parity() {
        let tc = ThermodynamicConstants::default();
        let cfg = BudgetConfig {
            skipna: true,
            ..BudgetConfig::default()
        };
        let ncol = 2_usize;
        let nlev_masked = 4_usize;
        let nlev_ref = 3_usize;
        let phis = [1_200.0_f64, 500.0];

        let p_masked_fwd = [f64::NAN, 0.0, 25_000.0, 60_000.0, 100_000.0];
        let p_ref_fwd = [0.0, 25_000.0, 60_000.0, 100_000.0];
        let u_c0 = [18.0, 14.0, 9.0, 4.0];
        let u_c1 = [15.0, 11.0, 7.0, 3.0];
        let v_c0 = [5.0, 4.0, 3.0, 1.0];
        let v_c1 = [4.0, 3.0, 2.0, 0.5];
        let q_c0 = [1e-5, 5e-4, 4e-3, 1.1e-2];
        let q_c1 = [2e-5, 7e-4, 5e-3, 1.3e-2];
        let t_c0 = [210.0, 225.0, 255.0, 288.0];
        let t_c1 = [215.0, 232.0, 260.0, 292.0];

        let build = |c0: &[f64], c1: &[f64], reversed: bool, n_inner: usize| -> Vec<f64> {
            let n = c0.len();
            let mut out = vec![0.0_f64; ncol * n];
            for k in 0..n {
                let src = if reversed { n - 1 - k } else { k };
                if n_inner == 1 {
                    out[k] = c0[src];
                    out[n + k] = c1[src];
                } else {
                    out[k * ncol] = c0[src];
                    out[k * ncol + 1] = c1[src];
                }
            }
            out
        };

        let assert_rel = |got: &[f64], expected: &[f64], rtol: f64, label: &str| {
            for (i, (&g, &e)) in got.iter().zip(expected.iter()).enumerate() {
                let diff = (g - e).abs();
                let tol = rtol * e.abs().max(1.0);
                assert!(
                    diff <= tol,
                    "{label}[{i}]: got={g}, expected={e}, diff={diff}, tol={tol}"
                );
            }
        };

        for reversed in [false, true] {
            // Reference 3-level column without the masked NaN top interface.
            let p_ref_1d: Vec<f64> = if reversed {
                p_ref_fwd.iter().copied().rev().collect()
            } else {
                p_ref_fwd.to_vec()
            };
            let u_ref = build(&u_c0[1..], &u_c1[1..], reversed, 1);
            let v_ref = build(&v_c0[1..], &v_c1[1..], reversed, 1);
            let q_ref = build(&q_c0[1..], &q_c1[1..], reversed, 1);
            let t_ref = build(&t_c0[1..], &t_c1[1..], reversed, 1);
            let mut acc_ref = StreamingBudgetAccumulator::new_pressure(
                ncol,
                nlev_ref,
                reversed,
                Some(&phis),
                tc,
                cfg,
            )
            .unwrap();
            acc_ref
                .update_pressure_chunk::<f64, f64, f64>(
                    0, nlev_ref, &u_ref, &v_ref, &q_ref, &t_ref, &p_ref_1d, true, None, ncol, 1,
                )
                .unwrap();
            let expected = acc_ref.finalize().unwrap();

            let p_1d: Vec<f64> = if reversed {
                p_masked_fwd.iter().copied().rev().collect()
            } else {
                p_masked_fwd.to_vec()
            };

            // Test 1D (n_inner=1) and strided (n_inner=2), both p_is_1d=true/false, in f64.
            for (n_outer, n_inner) in [(ncol, 1_usize), (1_usize, ncol)] {
                let u_all = build(&u_c0, &u_c1, reversed, n_inner);
                let v_all = build(&v_c0, &v_c1, reversed, n_inner);
                let q_all = build(&q_c0, &q_c1, reversed, n_inner);
                let t_all = build(&t_c0, &t_c1, reversed, n_inner);
                let p_nd = build(&p_masked_fwd, &p_masked_fwd, reversed, n_inner);

                for p_is_1d in [true, false] {
                    let mut acc = StreamingBudgetAccumulator::new_pressure(
                        ncol,
                        nlev_masked,
                        reversed,
                        Some(&phis),
                        tc,
                        cfg,
                    )
                    .unwrap();
                    let chunks: [(usize, usize); 2] = if !reversed {
                        [(2, 4), (0, 2)]
                    } else {
                        [(0, 2), (2, 4)]
                    };
                    for (ks, ke) in chunks {
                        let cl = ke - ks;
                        let slice_var = |arr: &[f64]| -> Vec<f64> {
                            if n_inner == 1 {
                                let mut out = Vec::with_capacity(ncol * cl);
                                for j in 0..ncol {
                                    out.extend_from_slice(
                                        &arr[j * nlev_masked + ks..j * nlev_masked + ke],
                                    );
                                }
                                out
                            } else {
                                arr[ks * n_inner..ke * n_inner].to_vec()
                            }
                        };
                        let p_chunk: Vec<f64> = if p_is_1d {
                            p_1d[ks..=ke].to_vec()
                        } else if n_inner == 1 {
                            let mut out = Vec::with_capacity(ncol * (cl + 1));
                            for j in 0..ncol {
                                out.extend_from_slice(
                                    &p_nd[j * (nlev_masked + 1) + ks..=j * (nlev_masked + 1) + ke],
                                );
                            }
                            out
                        } else {
                            p_nd[ks * n_inner..(ke + 1) * n_inner].to_vec()
                        };
                        acc.update_pressure_chunk::<f64, f64, f64>(
                            ks,
                            ke,
                            &slice_var(&u_all),
                            &slice_var(&v_all),
                            &slice_var(&q_all),
                            &slice_var(&t_all),
                            &p_chunk,
                            p_is_1d,
                            None,
                            n_outer,
                            n_inner,
                        )
                        .unwrap();
                    }
                    let got = acc.finalize().unwrap();
                    assert_rel(&got.m_dry, &expected.m_dry, 1e-12, "m_dry");
                    assert_rel(&got.m_q, &expected.m_q, 1e-12, "m_q");
                    assert_rel(&got.m_h, &expected.m_h, 1e-12, "m_h");
                    assert_rel(
                        &got.m_h_storage,
                        &expected.m_h_storage,
                        1e-12,
                        "m_h_storage",
                    );
                    assert_rel(&got.f_dry_u, &expected.f_dry_u, 1e-12, "f_dry_u");
                    assert_rel(&got.f_h_u, &expected.f_h_u, 1e-12, "f_h_u");
                    assert_rel(&got.f_h_v, &expected.f_h_v, 1e-12, "f_h_v");
                }
            }

            // Also cover the homogeneous strided f32 fast path (n_outer=1, n_inner=2).
            let u_f32: Vec<f32> = build(&u_c0, &u_c1, reversed, ncol)
                .into_iter()
                .map(|x| x as f32)
                .collect();
            let v_f32: Vec<f32> = build(&v_c0, &v_c1, reversed, ncol)
                .into_iter()
                .map(|x| x as f32)
                .collect();
            let q_f32: Vec<f32> = build(&q_c0, &q_c1, reversed, ncol)
                .into_iter()
                .map(|x| x as f32)
                .collect();
            let t_f32: Vec<f32> = build(&t_c0, &t_c1, reversed, ncol)
                .into_iter()
                .map(|x| x as f32)
                .collect();
            let p_f32: Vec<f32> = build(&p_masked_fwd, &p_masked_fwd, reversed, ncol)
                .into_iter()
                .map(|x| x as f32)
                .collect();
            let mut acc_f32 = StreamingBudgetAccumulator::new_pressure(
                ncol,
                nlev_masked,
                reversed,
                Some(&phis),
                tc,
                cfg,
            )
            .unwrap();
            acc_f32
                .update_pressure_chunk::<f32, f32, f32>(
                    0,
                    nlev_masked,
                    &u_f32,
                    &v_f32,
                    &q_f32,
                    &t_f32,
                    &p_f32,
                    false,
                    None,
                    1,
                    ncol,
                )
                .unwrap();
            let got_f32 = acc_f32.finalize().unwrap();
            assert_rel(&got_f32.m_dry, &expected.m_dry, 1e-5, "f32 m_dry");
            assert_rel(&got_f32.m_h, &expected.m_h, 1e-5, "f32 m_h");
            assert_rel(
                &got_f32.m_h_storage,
                &expected.m_h_storage,
                1e-5,
                "f32 m_h_storage",
            );
        }
    }
}
