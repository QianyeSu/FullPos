//! Stateful cross-chunk column integral accumulators (`column_integral`, `diagnose_tcwv`,
//! `diagnose_ivt`, `diagnose_column_energy`, and chunked geopotential reconstruction).

use fullpos_core::streaming::{
    balanced_chunk_size, par_chunks_mut, par_chunks_mut_2, par_chunks_mut_3, par_for_each_vec,
    par_for_each_vec_with_scratch, try_par_for_each_range_dyn, try_par_for_each_vec_with_scratch,
};
use fullpos_core::{FullposError, FullposFloat, Result};
use std::sync::atomic::{AtomicBool, Ordering};

use crate::column_integral::{
    step_energy_layer, step_ivt_coupled_layer, step_scalar_layer, BoundSpec, ColumnEnergyResult,
    ColumnIntegralConfig,
};
use crate::constants::{CustomThermo, ThermoConstSource, ThermodynamicConstants};
use crate::pp_chain::should_parallelize;
use crate::stream_state::{
    build_1d_full_pressures, build_1d_half_pressures, ensure_not_consumed, eval_gphpre_layer_fast,
    fmax_fast, fmin_fast, layer_overlap, reset_vec_with, validate_bound_pair,
    validate_surface_pressures, ChunkSeamState, FloatSlice, FloatSliceIn, FusedSeamSpec,
    HalfPressureSeamTracker, HalfPressureSpan, HydrostaticStreamState, MergeableAccumulator,
    PendingHalfSpan, RowBuf, StreamDirection, StreamingAccumulator, StreamingMemoryEstimate,
};
use crate::streaming_budget::{
    hydro_states_match, slices_match_f64, step_hydrostatic_phi_direct,
    step_hydrostatic_phi_gap_aware, HydroGapState, LevelMask,
};

/// Diagnostic mode for [`StreamingColumnIntegralAccumulator`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StreamingColumnIntegralMode {
    /// Generic scalar column integral (`column_integral`).
    Generic { divide_by_g: bool, skipna: bool },
    /// Total Column Water Vapor (`diagnose_tcwv`, `divide_by_g = true`).
    Tcwv { skipna: bool },
    /// Integrated Vapor Transport (`diagnose_ivt`: `(ivt_u, ivt_v, ivt)`).
    Ivt { skipna: bool },
    /// Fused column static & kinetic energy (`diagnose_column_energy`: `dse`, optional `mse`, `ke`).
    ColumnEnergy {
        has_q: bool,
        has_ke: bool,
        skipna: bool,
    },
}

impl StreamingColumnIntegralMode {
    #[inline]
    pub fn skipna(self) -> bool {
        match self {
            Self::Generic { skipna, .. }
            | Self::Tcwv { skipna }
            | Self::Ivt { skipna }
            | Self::ColumnEnergy { skipna, .. } => skipna,
        }
    }

    #[inline]
    pub fn divide_by_g(self) -> bool {
        match self {
            Self::Generic { divide_by_g, .. } => divide_by_g,
            Self::Tcwv { .. } | Self::Ivt { .. } | Self::ColumnEnergy { .. } => true,
        }
    }

    #[inline]
    fn num_inputs(self) -> usize {
        match self {
            Self::Generic { .. } | Self::Tcwv { .. } => 1,
            Self::Ivt { .. } => 3,
            Self::ColumnEnergy { has_q, has_ke, .. } => {
                1 + usize::from(has_q) + 2 * usize::from(has_ke)
            }
        }
    }
}

/// Output payload returned by [`StreamingColumnIntegralAccumulator::finalize`].
#[derive(Debug, Clone, PartialEq)]
pub enum StreamingColumnIntegralOutput {
    Generic(Vec<f64>),
    Tcwv(Vec<f64>),
    Ivt {
        u: Vec<f64>,
        v: Vec<f64>,
        magnitude: Vec<f64>,
    },
    ColumnEnergy(ColumnEnergyResult<f64>),
}

const COL_FLAG_ANY_W: u8 = 1 << 0;
const COL_FLAG_ANY_VALID_P: u8 = 1 << 1;

#[derive(Debug, Clone)]
enum ColCoordKind {
    Hybrid {
        hydro: HydrostaticStreamState,
    },
    HalfPressures1D {
        p_lo: Vec<f64>,
        p_hi: Vec<f64>,
        dp: Vec<f64>,
        reversed: bool,
        hydro: Option<HydrostaticStreamState>,
    },
    HalfPressuresChunked {
        reversed: bool,
        hydro: Option<HydrostaticStreamState>,
        half_seam: HalfPressureSeamTracker,
    },
    FullPressures1D {
        p_lo: Vec<f64>,
        p_hi: Vec<f64>,
        dp: Vec<f64>,
        reversed: bool,
        hydro: Option<HydrostaticStreamState>,
    },
    FullPressuresChunked {
        seam: ChunkSeamState,
        hydro: Option<HydrostaticStreamState>,
        /// Bits 0..=1: stage (0=empty, 1=one level, 2=streaming); bits 2..=3: direction (1=asc, 2=desc).
        col_state: Vec<u8>,
        empty_1d_seam: (u8, u8, f64),
    },
}

impl ColCoordKind {
    #[inline]
    fn phis(&self) -> Option<&[f64]> {
        match self {
            Self::Hybrid { hydro } => Some(hydro.phis()),
            Self::HalfPressures1D { hydro, .. }
            | Self::HalfPressuresChunked { hydro, .. }
            | Self::FullPressures1D { hydro, .. }
            | Self::FullPressuresChunked { hydro, .. } => hydro.as_ref().map(|h| h.phis()),
        }
    }
}

fn apply_nonfinite_phis_nan(
    result: &mut ColumnEnergyResult<f64>,
    phis: Option<&[f64]>,
    has_explicit_phi: bool,
) {
    if has_explicit_phi {
        return;
    }
    let Some(phis) = phis else {
        return;
    };
    for (j, (&p, dse_j)) in phis.iter().zip(result.dse.iter_mut()).enumerate() {
        if !p.is_finite() {
            *dse_j = f64::NAN;
            if let Some(mse) = result.mse.as_deref_mut() {
                if let Some(m) = mse.get_mut(j) {
                    *m = f64::NAN;
                }
            }
            if let Some(ke) = result.ke.as_deref_mut() {
                if let Some(k) = ke.get_mut(j) {
                    *k = f64::NAN;
                }
            }
        }
    }
}

#[derive(Debug, Clone)]
enum StoredBound {
    None,
    Scalar(f64),
    PerColumn(Vec<f64>),
}

impl StoredBound {
    fn from_spec(spec: BoundSpec<'_>) -> Self {
        match spec {
            BoundSpec::None => Self::None,
            BoundSpec::Scalar(v) => Self::Scalar(v),
            BoundSpec::PerColumn(s) => Self::PerColumn(s.to_vec()),
        }
    }

    fn matches(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::None, Self::None) => true,
            (Self::Scalar(a), Self::Scalar(b)) => a == b || (a.is_nan() && b.is_nan()),
            (Self::PerColumn(a), Self::PerColumn(b)) => slices_match_f64(a, b),
            _ => false,
        }
    }

    fn matches_p_top(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::None, Self::Scalar(v)) | (Self::Scalar(v), Self::None) => *v == 0.0,
            _ => self.matches(other),
        }
    }

    fn memory_bytes(&self) -> u64 {
        match self {
            Self::PerColumn(v) => (v.len() as u64).saturating_mul(8),
            _ => 0,
        }
    }
}

fn opt_hydro_match(a: &Option<HydrostaticStreamState>, b: &Option<HydrostaticStreamState>) -> bool {
    match (a, b) {
        (None, None) => true,
        (Some(ha), Some(hb)) => hydro_states_match(ha, hb),
        _ => false,
    }
}

fn coords_match(a: &ColCoordKind, b: &ColCoordKind) -> bool {
    match (a, b) {
        (ColCoordKind::Hybrid { hydro: ha }, ColCoordKind::Hybrid { hydro: hb }) => {
            hydro_states_match(ha, hb)
        }
        (
            ColCoordKind::HalfPressures1D {
                p_lo: alo,
                p_hi: ahi,
                reversed: arev,
                hydro: ah,
                ..
            },
            ColCoordKind::HalfPressures1D {
                p_lo: blo,
                p_hi: bhi,
                reversed: brev,
                hydro: bh,
                ..
            },
        ) => {
            arev == brev
                && slices_match_f64(alo, blo)
                && slices_match_f64(ahi, bhi)
                && opt_hydro_match(ah, bh)
        }
        (
            ColCoordKind::HalfPressuresChunked {
                reversed: arev,
                hydro: ah,
                ..
            },
            ColCoordKind::HalfPressuresChunked {
                reversed: brev,
                hydro: bh,
                ..
            },
        ) => arev == brev && opt_hydro_match(ah, bh),
        (
            ColCoordKind::FullPressures1D {
                p_lo: alo,
                p_hi: ahi,
                reversed: arev,
                hydro: ah,
                ..
            },
            ColCoordKind::FullPressures1D {
                p_lo: blo,
                p_hi: bhi,
                reversed: brev,
                hydro: bh,
                ..
            },
        ) => {
            arev == brev
                && slices_match_f64(alo, blo)
                && slices_match_f64(ahi, bhi)
                && opt_hydro_match(ah, bh)
        }
        _ => false,
    }
}

/// Stateful cross-chunk vertical column integral accumulator.
///
/// Supports chunked `column_integral`, `diagnose_tcwv`, `diagnose_ivt`, and
/// `diagnose_column_energy` (with on-the-fly [`HydrostaticStreamState`] geopotential
/// reconstruction when explicit `phi` is omitted).
#[derive(Debug, Clone)]
pub struct StreamingColumnIntegralAccumulator {
    ncol: usize,
    nlev: usize,
    mode: StreamingColumnIntegralMode,
    coord: ColCoordKind,
    constants: ThermodynamicConstants,
    p_top: StoredBound,
    p_bottom: StoredBound,
    ps_optional: Option<Vec<f64>>,
    has_explicit_phi: bool,
    input_itemsize: usize,
    levels_accumulated: usize,
    level_mask: LevelMask,
    last_t: Vec<HydroGapState>,
    acc0: Vec<f64>,
    acc1: Vec<f64>,
    acc2: Vec<f64>,
    any0: Vec<u8>,
    any1: Vec<u8>,
    any2: Vec<u8>,
    nan0: Vec<u8>,
    nan1: Vec<u8>,
    nan2: Vec<u8>,
    col_flags: Vec<u8>,
    consumed: bool,
}

impl StreamingColumnIntegralAccumulator {
    /// Construct a hybrid-coordinate [`StreamingColumnIntegralAccumulator`].
    #[allow(clippy::too_many_arguments)]
    pub fn new_hybrid(
        mode: StreamingColumnIntegralMode,
        ak: &[f64],
        bk: &[f64],
        ps: &[f64],
        phis: Option<&[f64]>,
        p_top: BoundSpec<'_>,
        p_bottom: BoundSpec<'_>,
        constants: ThermodynamicConstants,
        input_itemsize: usize,
    ) -> Result<Self> {
        let hydro = HydrostaticStreamState::new_hybrid(ak, bk, ps, phis, constants)?;
        let ncol = hydro.ncol();
        let nlev = hydro.nlev();
        Self::new_inner(
            ncol,
            nlev,
            mode,
            ColCoordKind::Hybrid { hydro },
            constants,
            p_top,
            p_bottom,
            None,
            input_itemsize,
        )
    }

    /// Construct a 1D-half-pressure [`StreamingColumnIntegralAccumulator`].
    #[allow(clippy::too_many_arguments)]
    pub fn new_half_pressure_1d<P: FullposFloat>(
        mode: StreamingColumnIntegralMode,
        ncol: usize,
        p_half_1d: &[P],
        ps: Option<&[f64]>,
        phis: Option<&[f64]>,
        p_top: BoundSpec<'_>,
        p_bottom: BoundSpec<'_>,
        constants: ThermodynamicConstants,
        input_itemsize: usize,
    ) -> Result<Self> {
        if p_half_1d.len() < 2 {
            return Err(FullposError::InvalidArgument(
                "p_half_1d must have length >= 2".to_string(),
            ));
        }
        let nlev = p_half_1d.len() - 1;
        let (p_lo, p_hi, dp, reversed) = build_1d_half_pressures(p_half_1d, nlev)?;
        let hydro = if matches!(mode, StreamingColumnIntegralMode::ColumnEnergy { .. }) {
            Some(HydrostaticStreamState::new_pressure(
                ncol, nlev, reversed, phis, constants,
            )?)
        } else {
            None
        };
        Self::new_inner(
            ncol,
            nlev,
            mode,
            ColCoordKind::HalfPressures1D {
                p_lo,
                p_hi,
                dp,
                reversed,
                hydro,
            },
            constants,
            p_top,
            p_bottom,
            ps,
            input_itemsize,
        )
    }

    /// Construct a chunked N-D half-pressure [`StreamingColumnIntegralAccumulator`].
    #[allow(clippy::too_many_arguments)]
    pub fn new_half_pressure_chunked(
        mode: StreamingColumnIntegralMode,
        ncol: usize,
        nlev: usize,
        reversed: bool,
        ps: Option<&[f64]>,
        phis: Option<&[f64]>,
        p_top: BoundSpec<'_>,
        p_bottom: BoundSpec<'_>,
        constants: ThermodynamicConstants,
        input_itemsize: usize,
    ) -> Result<Self> {
        let hydro = if matches!(mode, StreamingColumnIntegralMode::ColumnEnergy { .. }) {
            Some(HydrostaticStreamState::new_pressure(
                ncol, nlev, reversed, phis, constants,
            )?)
        } else {
            None
        };
        Self::new_inner(
            ncol,
            nlev,
            mode,
            ColCoordKind::HalfPressuresChunked {
                reversed,
                hydro,
                half_seam: HalfPressureSeamTracker::new(ncol, reversed),
            },
            constants,
            p_top,
            p_bottom,
            ps,
            input_itemsize,
        )
    }

    /// Construct a 1D-full-pressure [`StreamingColumnIntegralAccumulator`].
    #[allow(clippy::too_many_arguments)]
    pub fn new_full_pressure_1d<P: FullposFloat>(
        mode: StreamingColumnIntegralMode,
        ncol: usize,
        p_full_1d: &[P],
        ps: Option<&[f64]>,
        phis: Option<&[f64]>,
        p_top: BoundSpec<'_>,
        p_bottom: BoundSpec<'_>,
        constants: ThermodynamicConstants,
        input_itemsize: usize,
    ) -> Result<Self> {
        let nlev = p_full_1d.len();
        let (p_lo, p_hi, dp, reversed) = build_1d_full_pressures(p_full_1d, nlev)?;
        let hydro = if matches!(mode, StreamingColumnIntegralMode::ColumnEnergy { .. }) {
            Some(HydrostaticStreamState::new_pressure(
                ncol, nlev, reversed, phis, constants,
            )?)
        } else {
            None
        };
        Self::new_inner(
            ncol,
            nlev,
            mode,
            ColCoordKind::FullPressures1D {
                p_lo,
                p_hi,
                dp,
                reversed,
                hydro,
            },
            constants,
            p_top,
            p_bottom,
            ps,
            input_itemsize,
        )
    }

    /// Construct a chunked N-D full-pressure [`StreamingColumnIntegralAccumulator`]
    /// using a `ChunkSeamState` midpoint seam across `[k_start, k_stop)` chunks.
    #[allow(clippy::too_many_arguments)]
    pub fn new_full_pressure_chunked(
        mode: StreamingColumnIntegralMode,
        ncol: usize,
        nlev: usize,
        direction: StreamDirection,
        ps: Option<&[f64]>,
        phis: Option<&[f64]>,
        p_top: BoundSpec<'_>,
        p_bottom: BoundSpec<'_>,
        constants: ThermodynamicConstants,
        input_itemsize: usize,
    ) -> Result<Self> {
        if nlev < 2 {
            return Err(FullposError::InvalidArgument(
                "full-level pressure streaming requires nlev >= 2".to_string(),
            ));
        }
        // `overlap_levels = 2`: slot 0 holds `p_prev`, slot 1 holds deferred `p_curr`,
        // `field_seams` slot 0/1 holds deferred field values.
        let n_fields = mode.num_inputs()
            + usize::from(matches!(
                mode,
                StreamingColumnIntegralMode::ColumnEnergy { .. }
            ));
        let seam = ChunkSeamState::new(ncol, nlev, 2, n_fields, direction, false)?;
        let reversed_guess = matches!(direction, StreamDirection::TopDown);
        let hydro = if matches!(mode, StreamingColumnIntegralMode::ColumnEnergy { .. }) {
            Some(HydrostaticStreamState::new_pressure(
                ncol,
                nlev,
                !reversed_guess,
                phis,
                constants,
            )?)
        } else {
            None
        };
        Self::new_inner(
            ncol,
            nlev,
            mode,
            ColCoordKind::FullPressuresChunked {
                seam,
                hydro,
                col_state: vec![0_u8; ncol],
                empty_1d_seam: (0, 0, f64::NAN),
            },
            constants,
            p_top,
            p_bottom,
            ps,
            input_itemsize,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn new_inner(
        ncol: usize,
        nlev: usize,
        mode: StreamingColumnIntegralMode,
        coord: ColCoordKind,
        constants: ThermodynamicConstants,
        p_top: BoundSpec<'_>,
        p_bottom: BoundSpec<'_>,
        ps_optional: Option<&[f64]>,
        input_itemsize: usize,
    ) -> Result<Self> {
        constants.validate()?;
        if nlev == 0 {
            return Err(FullposError::InvalidArgument(
                "nlev must be positive".to_string(),
            ));
        }
        if input_itemsize != 4 && input_itemsize != 8 {
            return Err(FullposError::InvalidArgument(format!(
                "input_itemsize must be 4 or 8 bytes, got {input_itemsize}"
            )));
        }
        validate_bound_pair(p_top, p_bottom, ncol)?;
        let pt = StoredBound::from_spec(p_top);
        let pb = StoredBound::from_spec(p_bottom);
        let ps_vec = match ps_optional {
            Some(ps_s) => {
                validate_surface_pressures(ps_s, ncol)?;
                Some(ps_s.to_vec())
            }
            None => None,
        };

        let need_1 = matches!(
            mode,
            StreamingColumnIntegralMode::Ivt { .. }
                | StreamingColumnIntegralMode::ColumnEnergy { has_q: true, .. }
        );
        let need_2 = matches!(
            mode,
            StreamingColumnIntegralMode::ColumnEnergy { has_ke: true, .. }
        );
        let init_flag = if matches!(
            coord,
            ColCoordKind::HalfPressuresChunked { .. } | ColCoordKind::FullPressuresChunked { .. }
        ) {
            0
        } else {
            COL_FLAG_ANY_VALID_P
        };
        let need_last_t = matches!(
            mode,
            StreamingColumnIntegralMode::ColumnEnergy { skipna: true, .. }
        );
        Ok(Self {
            ncol,
            nlev,
            mode,
            coord,
            constants,
            p_top: pt,
            p_bottom: pb,
            ps_optional: ps_vec,
            has_explicit_phi: false,
            input_itemsize,
            levels_accumulated: 0,
            level_mask: LevelMask::new(nlev),
            last_t: if need_last_t {
                vec![HydroGapState::EMPTY; ncol]
            } else {
                Vec::new()
            },
            acc0: vec![0.0; ncol],
            acc1: if need_1 { vec![0.0; ncol] } else { Vec::new() },
            acc2: if need_2 { vec![0.0; ncol] } else { Vec::new() },
            any0: vec![0; ncol],
            any1: if need_1 { vec![0; ncol] } else { Vec::new() },
            any2: if need_2 { vec![0; ncol] } else { Vec::new() },
            nan0: vec![0; ncol],
            nan1: if need_1 { vec![0; ncol] } else { Vec::new() },
            nan2: if need_2 { vec![0; ncol] } else { Vec::new() },
            col_flags: vec![init_flag; ncol],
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
    pub fn mode(&self) -> StreamingColumnIntegralMode {
        self.mode
    }

    #[inline]
    pub fn constants(&self) -> &ThermodynamicConstants {
        &self.constants
    }

    #[inline]
    pub fn levels_accumulated(&self) -> usize {
        self.levels_accumulated
    }

    #[inline]
    pub fn is_complete(&self) -> bool {
        self.levels_accumulated == self.nlev
    }

    /// Update a scalar (`Generic` or `Tcwv`) accumulator with a chunk `[k_start, k_stop)`.
    #[allow(clippy::too_many_arguments)]
    pub fn update_scalar_chunk<T: FullposFloat, P: FullposFloat>(
        &mut self,
        k_start: usize,
        k_stop: usize,
        values_chunk: &[T],
        p_chunk: Option<&[P]>,
        p_is_1d: bool,
        n_outer: usize,
        n_inner: usize,
    ) -> Result<()> {
        self.update_scalar_chunk_slices(
            k_start,
            k_stop,
            T::as_float_slice(values_chunk),
            p_chunk.map(P::as_float_slice),
            p_is_1d,
            n_outer,
            n_inner,
        )
    }

    /// Update a scalar (`Generic` or `Tcwv`) accumulator with per-field borrowed `f32`/`f64` slices.
    #[allow(clippy::too_many_arguments)]
    pub fn update_scalar_chunk_slices(
        &mut self,
        k_start: usize,
        k_stop: usize,
        values_chunk: FloatSliceIn<'_>,
        p_chunk: Option<FloatSliceIn<'_>>,
        p_is_1d: bool,
        n_outer: usize,
        n_inner: usize,
    ) -> Result<()> {
        let values_s = FloatSlice::from(values_chunk);
        let p_s = p_chunk.map(FloatSlice::from);
        ensure_not_consumed(self.consumed)?;
        if !matches!(
            self.mode,
            StreamingColumnIntegralMode::Generic { .. } | StreamingColumnIntegralMode::Tcwv { .. }
        ) {
            return Err(FullposError::InvalidArgument(
                "update_scalar_chunk requires Generic or Tcwv mode".to_string(),
            ));
        }
        let chunk_levels = self.validate_chunk_common(
            k_start,
            k_stop,
            &[("values", values_s.len())],
            n_outer,
            n_inner,
        )?;
        self.level_mask
            .validate_disjoint_range(k_start, k_stop, self.nlev)?;
        self.dispatch_scalar_chunk_mono(
            k_start,
            k_stop,
            chunk_levels,
            values_s,
            p_s,
            p_is_1d,
            n_outer,
            n_inner,
        )
    }

    /// Update an `Ivt` accumulator with `(q, u, v)` chunk `[k_start, k_stop)`.
    #[allow(clippy::too_many_arguments)]
    pub fn update_ivt_chunk<T: FullposFloat, P: FullposFloat>(
        &mut self,
        k_start: usize,
        k_stop: usize,
        q_chunk: &[T],
        u_chunk: &[T],
        v_chunk: &[T],
        p_chunk: Option<&[P]>,
        p_is_1d: bool,
        n_outer: usize,
        n_inner: usize,
    ) -> Result<()> {
        self.update_ivt_chunk_slices(
            k_start,
            k_stop,
            T::as_float_slice(q_chunk),
            T::as_float_slice(u_chunk),
            T::as_float_slice(v_chunk),
            p_chunk.map(P::as_float_slice),
            p_is_1d,
            n_outer,
            n_inner,
        )
    }

    /// Update an `Ivt` accumulator with per-field borrowed `f32`/`f64` slices.
    #[allow(clippy::too_many_arguments)]
    pub fn update_ivt_chunk_slices(
        &mut self,
        k_start: usize,
        k_stop: usize,
        q_chunk: FloatSliceIn<'_>,
        u_chunk: FloatSliceIn<'_>,
        v_chunk: FloatSliceIn<'_>,
        p_chunk: Option<FloatSliceIn<'_>>,
        p_is_1d: bool,
        n_outer: usize,
        n_inner: usize,
    ) -> Result<()> {
        let q_s = FloatSlice::from(q_chunk);
        let u_s = FloatSlice::from(u_chunk);
        let v_s = FloatSlice::from(v_chunk);
        let p_s = p_chunk.map(FloatSlice::from);
        ensure_not_consumed(self.consumed)?;
        if !matches!(self.mode, StreamingColumnIntegralMode::Ivt { .. }) {
            return Err(FullposError::InvalidArgument(
                "update_ivt_chunk requires Ivt mode".to_string(),
            ));
        }
        let chunk_levels = self.validate_chunk_common(
            k_start,
            k_stop,
            &[("q", q_s.len()), ("u", u_s.len()), ("v", v_s.len())],
            n_outer,
            n_inner,
        )?;
        self.level_mask
            .validate_disjoint_range(k_start, k_stop, self.nlev)?;
        self.dispatch_ivt_chunk_mono(
            k_start,
            k_stop,
            chunk_levels,
            q_s,
            u_s,
            v_s,
            p_s,
            p_is_1d,
            n_outer,
            n_inner,
        )
    }

    /// Update a `ColumnEnergy` accumulator with `(t, q, phi, u, v)` chunk `[k_start, k_stop)`.
    #[allow(clippy::too_many_arguments)]
    pub fn update_energy_chunk<T: FullposFloat, Q: FullposFloat, P: FullposFloat>(
        &mut self,
        k_start: usize,
        k_stop: usize,
        t_chunk: &[T],
        q_chunk: Option<&[T]>,
        phi_chunk: Option<&[Q]>,
        u_chunk: Option<&[T]>,
        v_chunk: Option<&[T]>,
        p_chunk: Option<&[P]>,
        p_is_1d: bool,
        n_outer: usize,
        n_inner: usize,
    ) -> Result<()> {
        self.update_energy_chunk_slices(
            k_start,
            k_stop,
            T::as_float_slice(t_chunk),
            q_chunk.map(T::as_float_slice),
            phi_chunk.map(Q::as_float_slice),
            u_chunk.map(T::as_float_slice),
            v_chunk.map(T::as_float_slice),
            p_chunk.map(P::as_float_slice),
            p_is_1d,
            n_outer,
            n_inner,
        )
    }

    /// Update a `ColumnEnergy` accumulator with per-field borrowed `f32`/`f64` slices.
    #[allow(clippy::too_many_arguments)]
    pub fn update_energy_chunk_slices(
        &mut self,
        k_start: usize,
        k_stop: usize,
        t_chunk: FloatSliceIn<'_>,
        q_chunk: Option<FloatSliceIn<'_>>,
        phi_chunk: Option<FloatSliceIn<'_>>,
        u_chunk: Option<FloatSliceIn<'_>>,
        v_chunk: Option<FloatSliceIn<'_>>,
        p_chunk: Option<FloatSliceIn<'_>>,
        p_is_1d: bool,
        n_outer: usize,
        n_inner: usize,
    ) -> Result<()> {
        let t_s = FloatSlice::from(t_chunk);
        let q_s = q_chunk.map(FloatSlice::from);
        let phi_s = phi_chunk.map(FloatSlice::from);
        let u_s = u_chunk.map(FloatSlice::from);
        let v_s = v_chunk.map(FloatSlice::from);
        let p_s = p_chunk.map(FloatSlice::from);
        ensure_not_consumed(self.consumed)?;
        let (has_q, has_ke) = match self.mode {
            StreamingColumnIntegralMode::ColumnEnergy { has_q, has_ke, .. } => (has_q, has_ke),
            _ => {
                return Err(FullposError::InvalidArgument(
                    "update_energy_chunk requires ColumnEnergy mode".to_string(),
                ))
            }
        };
        if q_s.is_some() != has_q {
            return Err(FullposError::InvalidArgument(format!(
                "q_chunk presence ({}) must match mode has_q={has_q}",
                q_s.is_some()
            )));
        }
        if (u_s.is_some() || v_s.is_some()) && (u_s.is_none() || v_s.is_none()) {
            return Err(FullposError::InvalidArgument(
                "u_chunk and v_chunk must both be provided or both omitted".to_string(),
            ));
        }
        if u_s.is_some() != has_ke {
            return Err(FullposError::InvalidArgument(format!(
                "u/v presence ({}) must match mode has_ke={has_ke}",
                u_s.is_some()
            )));
        }
        if self.levels_accumulated > 0 && phi_s.is_some() != self.has_explicit_phi {
            return Err(FullposError::InvalidArgument(
                "cannot mix explicit phi chunks and hydrostatic (phi=None) chunks in StreamingColumnIntegralAccumulator"
                    .to_string(),
            ));
        }
        let mut checks = vec![("t", t_s.len())];
        if let Some(qs) = q_s {
            checks.push(("q", qs.len()));
        }
        if let Some(ps) = phi_s {
            checks.push(("phi", ps.len()));
        }
        if let Some(us) = u_s {
            checks.push(("u", us.len()));
        }
        if let Some(vs) = v_s {
            checks.push(("v", vs.len()));
        }
        let chunk_levels =
            self.validate_chunk_common(k_start, k_stop, &checks, n_outer, n_inner)?;
        self.level_mask
            .validate_disjoint_range(k_start, k_stop, self.nlev)?;
        let thermo = self.constants.into_effective_custom()?;
        self.dispatch_energy_chunk_mono(
            k_start,
            k_stop,
            chunk_levels,
            t_s,
            q_s,
            phi_s,
            u_s,
            v_s,
            p_s,
            p_is_1d,
            n_outer,
            n_inner,
            thermo,
        )
    }

    fn validate_chunk_common(
        &self,
        k_start: usize,
        k_stop: usize,
        arrays: &[(&str, usize)],
        n_outer: usize,
        n_inner: usize,
    ) -> Result<usize> {
        if k_start >= k_stop || k_stop > self.nlev {
            return Err(FullposError::InvalidArgument(format!(
                "invalid chunk range [{k_start}, {k_stop}) for nlev={}",
                self.nlev
            )));
        }
        let chunk_levels = k_stop - k_start;
        let expected_ncol = n_outer
            .checked_mul(n_inner)
            .ok_or_else(|| FullposError::InvalidArgument("column count overflow".to_string()))?;
        if expected_ncol != self.ncol {
            return Err(FullposError::DimensionMismatch {
                expected: format!("ncol {}", self.ncol),
                actual: expected_ncol.to_string(),
            });
        }
        let expected_len = expected_ncol
            .checked_mul(chunk_levels)
            .ok_or_else(|| FullposError::InvalidArgument("chunk length overflow".to_string()))?;
        for &(name, len) in arrays {
            if len != expected_len {
                return Err(FullposError::DimensionMismatch {
                    expected: format!("{name}_chunk len {expected_len}"),
                    actual: len.to_string(),
                });
            }
        }
        Ok(chunk_levels)
    }

    fn check_p_chunk<'a>(
        &self,
        p_chunk: Option<FloatSlice<'a>>,
        p_is_1d: bool,
        expected_levels: usize,
        label: &str,
    ) -> Result<FloatSlice<'a>> {
        let Some(p_s) = p_chunk else {
            return Err(FullposError::InvalidArgument(format!(
                "{label} pressure chunk is required for chunked pressure coordinate"
            )));
        };
        let expected_len = if p_is_1d {
            expected_levels
        } else {
            self.ncol * expected_levels
        };
        if p_s.len() != expected_len {
            return Err(FullposError::DimensionMismatch {
                expected: format!("{label} len {expected_len}"),
                actual: p_s.len().to_string(),
            });
        }
        Ok(p_s)
    }

    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    fn dispatch_scalar_chunk_mono(
        &mut self,
        k_start: usize,
        k_stop: usize,
        chunk_levels: usize,
        values_chunk: FloatSlice<'_>,
        p_chunk: Option<FloatSlice<'_>>,
        p_is_1d: bool,
        n_outer: usize,
        n_inner: usize,
    ) -> Result<()> {
        let skipna = self.mode.skipna();

        // Handle FullPressuresChunked via `ChunkSeamState` midpoint seam
        if matches!(self.coord, ColCoordKind::FullPressuresChunked { .. }) {
            let p_s = self.check_p_chunk(p_chunk, p_is_1d, chunk_levels, "p_full")?;
            self.step_full_pressure_chunked_scalar(
                k_start,
                k_stop,
                values_chunk,
                p_s,
                p_is_1d,
                n_outer,
                n_inner,
            )?;
            self.level_mask.commit_range(k_start, k_stop);
            self.levels_accumulated += chunk_levels;
            return Ok(());
        }

        let checked_p_s = if matches!(self.coord, ColCoordKind::HalfPressuresChunked { .. }) {
            Some(self.check_p_chunk(p_chunk, p_is_1d, chunk_levels + 1, "p_half")?)
        } else {
            None
        };
        let incoming_half_span = if let (
            Some(p_s),
            ColCoordKind::HalfPressuresChunked {
                reversed,
                ref mut half_seam,
                ..
            },
        ) = (checked_p_s, &mut self.coord)
        {
            let pending = validate_chunked_half_pressures_with_seam(
                half_seam,
                k_start,
                k_stop,
                p_s,
                p_is_1d,
                chunk_levels + 1,
                n_outer,
                n_inner,
                *reversed,
            )?;
            Some((pending, p_s))
        } else {
            None
        };

        if self.ncol == 0 {
            commit_half_seam(
                &mut self.coord,
                incoming_half_span,
                k_start,
                k_stop,
                chunk_levels + 1,
                n_outer,
                n_inner,
            );
            self.level_mask.commit_range(k_start, k_stop);
            self.levels_accumulated += chunk_levels;
            return Ok(());
        }

        let stream_tile = fullpos_core::runtime_config::stream_tile_cols();
        let parallelize = should_parallelize(self.ncol * chunk_levels);
        let nlev = self.nlev;
        let mut p1d_scratch = RowBuf::new();
        let (p_1d_slice, p_nd_chunk): (&[f64], Option<FloatSlice<'_>>) = match p_chunk {
            Some(pc) if p_is_1d => (pc.read_slice_f64(0, pc.len(), &mut p1d_scratch), None),
            Some(pc) => (&[], Some(pc)),
            None => (&[], None),
        };
        let Self {
            coord,
            p_top,
            p_bottom,
            ps_optional,
            acc0,
            any0,
            nan0,
            col_flags,
            ..
        } = self;

        let cview = ColCoordView::from_coord(coord, p_1d_slice, p_nd_chunk, p_is_1d, nlev)?;
        let ps_opt = ps_optional.as_deref();

        if n_inner == 1 {
            let tiles = collect_tiles_1d(
                acc0,
                None,
                None,
                any0,
                None,
                None,
                nan0,
                None,
                None,
                col_flags,
                None,
                None,
                stream_tile,
            );
            let ctx = ScalarTileCtx {
                k_start,
                chunk_levels,
                n_inner,
                skipna,
                values_chunk,
                p_nd_chunk,
                cview,
                p_top,
                p_bottom,
                ps_opt,
            };
            try_par_for_each_vec_with_scratch(tiles, parallelize, TileScratch::new, |t, s| {
                run_scalar_tile_1d(s, t, &ctx)
            })?;
        } else {
            let tiles = collect_tiles_strided(
                acc0,
                None,
                None,
                any0,
                None,
                None,
                nan0,
                None,
                None,
                col_flags,
                None,
                None,
                n_outer,
                n_inner,
                stream_tile,
            );
            let ctx = ScalarTileCtx {
                k_start,
                chunk_levels,
                n_inner,
                skipna,
                values_chunk,
                p_nd_chunk,
                cview,
                p_top,
                p_bottom,
                ps_opt,
            };
            par_for_each_vec_with_scratch(tiles, parallelize, TileScratch::new, |t, s| {
                run_scalar_tile_strided(s, t, &ctx)
            });
        }
        commit_half_seam(
            &mut self.coord,
            incoming_half_span,
            k_start,
            k_stop,
            chunk_levels + 1,
            n_outer,
            n_inner,
        );
        self.level_mask.commit_range(k_start, k_stop);
        self.levels_accumulated += chunk_levels;
        Ok(())
    }

    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    fn step_full_pressure_chunked_scalar(
        &mut self,
        k_start: usize,
        k_stop: usize,
        values_chunk: FloatSlice<'_>,
        p_chunk: FloatSlice<'_>,
        p_is_1d: bool,
        n_outer: usize,
        n_inner: usize,
    ) -> Result<()> {
        let chunk_levels = k_stop - k_start;
        let skipna = self.mode.skipna();

        let Self {
            coord,
            p_top,
            p_bottom,
            ps_optional,
            acc0,
            any0,
            nan0,
            col_flags,
            ncol,
            ..
        } = self;
        let ncol = *ncol;

        if let ColCoordKind::FullPressuresChunked {
            ref mut seam,
            ref mut col_state,
            ref mut empty_1d_seam,
            ..
        } = coord
        {
            seam.validate_chunk_range(k_start, k_stop)?;
            let direction = seam.direction;
            let mut p1d_scratch = RowBuf::new();
            let p1d_slice: &[f64] = if p_is_1d {
                p_chunk.read_slice_f64(0, p_chunk.len(), &mut p1d_scratch)
            } else {
                &[]
            };
            if ncol == 0 {
                let next_empty = if p_is_1d {
                    validate_full_pressure_1d_seq(
                        k_start,
                        chunk_levels,
                        direction,
                        p1d_slice,
                        empty_1d_seam.0,
                        empty_1d_seam.1,
                        empty_1d_seam.2,
                    )?
                } else {
                    *empty_1d_seam
                };
                seam.commit_chunk_range(k_start, k_stop, 2)?;
                *empty_1d_seam = next_empty;
                return Ok(());
            }

            let p_curr_ro = seam.coord_seam_slice(1)?;
            validate_full_pressure_chunk(
                k_start,
                chunk_levels,
                direction,
                p_chunk,
                p1d_slice,
                p_is_1d,
                n_outer,
                n_inner,
                col_state,
                p_curr_ro,
            )?;

            let stream_tile = fullpos_core::runtime_config::stream_tile_cols();
            let parallelize = should_parallelize(ncol * chunk_levels);
            let ps_opt = ps_optional.as_deref();
            let sm = seam.split_mut();
            let (p_prev_buf, rest_coord) = sm.coord_seam.split_at_mut(ncol);
            let (p_curr_buf, _) = rest_coord.split_at_mut(ncol);
            let v_curr_buf = &mut sm.field_seams[ncol..2 * ncol];

            let ctx = SeamTileCtx {
                chunk_levels,
                n_inner,
                direction,
                skipna,
                p_is_1d,
                values_chunk,
                p_chunk,
                p1d_slice,
                p_top,
                p_bottom,
                ps_opt,
            };

            if n_inner == 1 {
                let tiles = collect_seam_tiles_1d(
                    acc0,
                    any0,
                    nan0,
                    col_flags,
                    col_state,
                    p_prev_buf,
                    p_curr_buf,
                    v_curr_buf,
                    stream_tile,
                );
                par_for_each_vec_with_scratch(tiles, parallelize, TileScratch::new, |t, s| {
                    run_seam_scalar_tile_1d(s, t, &ctx)
                });
            } else {
                let tiles = collect_seam_tiles_strided(
                    acc0,
                    any0,
                    nan0,
                    col_flags,
                    col_state,
                    p_prev_buf,
                    p_curr_buf,
                    v_curr_buf,
                    n_outer,
                    n_inner,
                    stream_tile,
                );
                par_for_each_vec_with_scratch(tiles, parallelize, TileScratch::new, |t, s| {
                    run_seam_scalar_tile_strided(s, t, &ctx)
                });
            }

            let pop = (self.levels_accumulated + chunk_levels).min(2);
            seam.commit_chunk_range(k_start, k_stop, pop)?;
        } else {
            return Err(FullposError::InvalidArgument(
                "step_full_pressure_chunked_scalar requires FullPressuresChunked coordinate"
                    .to_string(),
            ));
        }
        Ok(())
    }

    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    fn dispatch_ivt_chunk_mono(
        &mut self,
        k_start: usize,
        k_stop: usize,
        chunk_levels: usize,
        q_chunk: FloatSlice<'_>,
        u_chunk: FloatSlice<'_>,
        v_chunk: FloatSlice<'_>,
        p_chunk: Option<FloatSlice<'_>>,
        p_is_1d: bool,
        n_outer: usize,
        n_inner: usize,
    ) -> Result<()> {
        let skipna = self.mode.skipna();

        let checked_p_s = match &self.coord {
            ColCoordKind::HalfPressuresChunked { .. } => {
                Some(self.check_p_chunk(p_chunk, p_is_1d, chunk_levels + 1, "p_half")?)
            }
            ColCoordKind::FullPressuresChunked { .. } => {
                return Err(FullposError::NotImplemented {
                    component: "StreamingColumnIntegralAccumulator::Ivt",
                    detail: "use FullPressures1D or HalfPressures for chunked IVT",
                });
            }
            _ => None,
        };
        let incoming_half_span = if let (
            Some(p_s),
            ColCoordKind::HalfPressuresChunked {
                reversed,
                ref mut half_seam,
                ..
            },
        ) = (checked_p_s, &mut self.coord)
        {
            let pending = validate_chunked_half_pressures_with_seam(
                half_seam,
                k_start,
                k_stop,
                p_s,
                p_is_1d,
                chunk_levels + 1,
                n_outer,
                n_inner,
                *reversed,
            )?;
            Some((pending, p_s))
        } else {
            None
        };

        if self.ncol == 0 {
            commit_half_seam(
                &mut self.coord,
                incoming_half_span,
                k_start,
                k_stop,
                chunk_levels + 1,
                n_outer,
                n_inner,
            );
            self.level_mask.commit_range(k_start, k_stop);
            self.levels_accumulated += chunk_levels;
            return Ok(());
        }

        let stream_tile = fullpos_core::runtime_config::stream_tile_cols();
        let parallelize = should_parallelize(self.ncol * chunk_levels);
        let nlev = self.nlev;
        let mut p1d_scratch = RowBuf::new();
        let (p_1d_slice, p_nd_chunk): (&[f64], Option<FloatSlice<'_>>) = match p_chunk {
            Some(pc) if p_is_1d => (pc.read_slice_f64(0, pc.len(), &mut p1d_scratch), None),
            Some(pc) => (&[], Some(pc)),
            None => (&[], None),
        };
        let Self {
            coord,
            p_top,
            p_bottom,
            ps_optional,
            acc0,
            acc1,
            any0,
            any1,
            nan0,
            nan1,
            col_flags,
            ..
        } = self;

        let cview = ColCoordView::from_coord(coord, p_1d_slice, p_nd_chunk, p_is_1d, nlev)?;
        let ps_opt = ps_optional.as_deref();

        let ctx = IvtTileCtx {
            k_start,
            chunk_levels,
            n_inner,
            skipna,
            q_chunk,
            u_chunk,
            v_chunk,
            p_nd_chunk,
            cview,
            p_top,
            p_bottom,
            ps_opt,
        };

        if n_inner == 1 {
            let tiles = collect_tiles_1d(
                acc0,
                Some(acc1),
                None,
                any0,
                Some(any1),
                None,
                nan0,
                Some(nan1),
                None,
                col_flags,
                None,
                None,
                stream_tile,
            );
            try_par_for_each_vec_with_scratch(tiles, parallelize, TileScratch::new, |t, s| {
                run_ivt_tile_1d(s, t, &ctx)
            })?;
        } else {
            let tiles = collect_tiles_strided(
                acc0,
                Some(acc1),
                None,
                any0,
                Some(any1),
                None,
                nan0,
                Some(nan1),
                None,
                col_flags,
                None,
                None,
                n_outer,
                n_inner,
                stream_tile,
            );
            try_par_for_each_vec_with_scratch(tiles, parallelize, TileScratch::new, |t, s| {
                run_ivt_tile_strided(s, t, &ctx)
            })?;
        }
        commit_half_seam(
            &mut self.coord,
            incoming_half_span,
            k_start,
            k_stop,
            chunk_levels + 1,
            n_outer,
            n_inner,
        );
        self.level_mask.commit_range(k_start, k_stop);
        self.levels_accumulated += chunk_levels;
        Ok(())
    }

    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    fn dispatch_energy_chunk_mono(
        &mut self,
        k_start: usize,
        k_stop: usize,
        chunk_levels: usize,
        t_chunk: FloatSlice<'_>,
        q_chunk: Option<FloatSlice<'_>>,
        phi_chunk: Option<FloatSlice<'_>>,
        u_chunk: Option<FloatSlice<'_>>,
        v_chunk: Option<FloatSlice<'_>>,
        p_chunk: Option<FloatSlice<'_>>,
        p_is_1d: bool,
        n_outer: usize,
        n_inner: usize,
        thermo: CustomThermo,
    ) -> Result<()> {
        let skipna = self.mode.skipna();

        let checked_p_s = match &self.coord {
            ColCoordKind::HalfPressuresChunked { .. } => {
                Some(self.check_p_chunk(p_chunk, p_is_1d, chunk_levels + 1, "p_half")?)
            }
            ColCoordKind::FullPressuresChunked { .. } => {
                return Err(FullposError::NotImplemented {
                    component: "StreamingColumnIntegralAccumulator::ColumnEnergy",
                    detail: "use FullPressures1D or HalfPressures for chunked ColumnEnergy",
                });
            }
            _ => None,
        };
        let incoming_half_span = if let (
            Some(p_s),
            ColCoordKind::HalfPressuresChunked {
                reversed,
                ref mut half_seam,
                ..
            },
        ) = (checked_p_s, &mut self.coord)
        {
            let pending = validate_chunked_half_pressures_with_seam(
                half_seam,
                k_start,
                k_stop,
                p_s,
                p_is_1d,
                chunk_levels + 1,
                n_outer,
                n_inner,
                *reversed,
            )?;
            Some((pending, p_s))
        } else {
            None
        };

        // Validate bottom-up hydrostatic order when `phi_chunk` is omitted.
        if phi_chunk.is_none() {
            match &mut self.coord {
                ColCoordKind::Hybrid { hydro } => hydro.validate_chunk_range(k_start, k_stop)?,
                ColCoordKind::HalfPressures1D { hydro, .. }
                | ColCoordKind::HalfPressuresChunked { hydro, .. }
                | ColCoordKind::FullPressures1D { hydro, .. } => {
                    if let Some(ref mut h) = hydro {
                        h.validate_chunk_range(k_start, k_stop)?;
                    }
                }
                ColCoordKind::FullPressuresChunked { .. } => unreachable!(),
            }
        }

        let reversed = match &self.coord {
            ColCoordKind::Hybrid { hydro } => hydro.is_reversed(),
            ColCoordKind::HalfPressures1D { reversed, .. }
            | ColCoordKind::HalfPressuresChunked { reversed, .. }
            | ColCoordKind::FullPressures1D { reversed, .. } => *reversed,
            ColCoordKind::FullPressuresChunked { .. } => false,
        };

        if self.ncol == 0 {
            if phi_chunk.is_none() {
                match &mut self.coord {
                    ColCoordKind::Hybrid { hydro } => hydro.commit_chunk_range(k_start, k_stop)?,
                    ColCoordKind::HalfPressures1D { hydro, .. }
                    | ColCoordKind::HalfPressuresChunked { hydro, .. }
                    | ColCoordKind::FullPressures1D { hydro, .. } => {
                        if let Some(ref mut h) = hydro {
                            h.commit_chunk_range(k_start, k_stop)?;
                        }
                    }
                    ColCoordKind::FullPressuresChunked { .. } => unreachable!(),
                }
            }
            commit_half_seam(
                &mut self.coord,
                incoming_half_span,
                k_start,
                k_stop,
                chunk_levels + 1,
                n_outer,
                n_inner,
            );
            self.has_explicit_phi = phi_chunk.is_some();
            self.level_mask.commit_range(k_start, k_stop);
            self.levels_accumulated += chunk_levels;
            return Ok(());
        }

        let nlev = self.nlev;
        let stream_tile = fullpos_core::runtime_config::stream_tile_cols();
        let parallelize = should_parallelize(self.ncol * chunk_levels);
        let need_hydro = phi_chunk.is_none();
        let top_pressure = thermo.top_pressure();
        let has_q = q_chunk.is_some();
        let mut p1d_scratch = RowBuf::new();
        let (p_1d_slice, p_nd_chunk): (&[f64], Option<FloatSlice<'_>>) = match p_chunk {
            Some(pc) if p_is_1d => (pc.read_slice_f64(0, pc.len(), &mut p1d_scratch), None),
            Some(pc) => (&[], Some(pc)),
            None => (&[], None),
        };

        {
            let Self {
                coord,
                p_top,
                p_bottom,
                ps_optional,
                last_t,
                acc0,
                acc1,
                acc2,
                any0,
                any1,
                any2,
                nan0,
                nan1,
                nan2,
                col_flags,
                ..
            } = self;

            let (cview, phi_half_opt): (ColCoordView<'_>, Option<&mut [f64]>) = match coord {
                ColCoordKind::Hybrid { hydro } => {
                    let hp = hydro.update_parts_mut();
                    (
                        ColCoordView::Hybrid {
                            ak: hp.ak,
                            bk: hp.bk,
                            ps: hp.ps,
                            nlev,
                            reversed: hp.reversed,
                            has_zero_top: hp.has_zero_top,
                            n_pure_p: hp.n_pure_p,
                            prefix_lnpr: hp.prefix_lnpr,
                            prefix_alph: hp.prefix_alph,
                        },
                        if need_hydro { Some(hp.phi_half) } else { None },
                    )
                }
                ColCoordKind::HalfPressures1D {
                    p_lo,
                    p_hi,
                    reversed,
                    hydro,
                    ..
                } => (
                    ColCoordView::Fixed1D {
                        p_lo,
                        p_hi,
                        reversed: *reversed,
                        is_full: false,
                    },
                    if need_hydro {
                        hydro.as_mut().map(|h| h.update_parts_mut().phi_half)
                    } else {
                        None
                    },
                ),
                ColCoordKind::FullPressures1D {
                    p_lo,
                    p_hi,
                    reversed,
                    hydro,
                    ..
                } => (
                    ColCoordView::Fixed1D {
                        p_lo,
                        p_hi,
                        reversed: *reversed,
                        is_full: true,
                    },
                    if need_hydro {
                        hydro.as_mut().map(|h| h.update_parts_mut().phi_half)
                    } else {
                        None
                    },
                ),
                ColCoordKind::HalfPressuresChunked {
                    reversed, hydro, ..
                } => {
                    let p_src = ChunkedHalfSource::from_parts(p_1d_slice, p_nd_chunk, p_is_1d)?;
                    (
                        ColCoordView::ChunkedHalf {
                            p_src,
                            nlev,
                            reversed: *reversed,
                        },
                        if need_hydro {
                            hydro.as_mut().map(|h| h.update_parts_mut().phi_half)
                        } else {
                            None
                        },
                    )
                }
                ColCoordKind::FullPressuresChunked { .. } => unreachable!(),
            };

            let ps_opt = ps_optional.as_deref();

            let ctx = EnergyTileCtx {
                k_start,
                chunk_levels,
                n_inner,
                reversed,
                need_hydro,
                has_q,
                skipna,
                top_pressure,
                thermo,
                t_chunk,
                q_chunk,
                phi_chunk,
                u_chunk,
                v_chunk,
                p_nd_chunk,
                cview,
                p_top,
                p_bottom,
                ps_opt,
            };

            if n_inner == 1 {
                let tiles = collect_tiles_1d(
                    acc0,
                    opt_nonempty(acc1),
                    opt_nonempty(acc2),
                    any0,
                    opt_nonempty(any1),
                    opt_nonempty(any2),
                    nan0,
                    opt_nonempty(nan1),
                    opt_nonempty(nan2),
                    col_flags,
                    phi_half_opt,
                    opt_nonempty(last_t),
                    stream_tile,
                );
                try_par_for_each_vec_with_scratch(tiles, parallelize, TileScratch::new, |t, s| {
                    run_energy_tile_1d(s, t, &ctx)
                })?;
            } else {
                let tiles = collect_tiles_strided(
                    acc0,
                    opt_nonempty(acc1),
                    opt_nonempty(acc2),
                    any0,
                    opt_nonempty(any1),
                    opt_nonempty(any2),
                    nan0,
                    opt_nonempty(nan1),
                    opt_nonempty(nan2),
                    col_flags,
                    phi_half_opt,
                    opt_nonempty(last_t),
                    n_outer,
                    n_inner,
                    stream_tile,
                );
                try_par_for_each_vec_with_scratch(tiles, parallelize, TileScratch::new, |t, s| {
                    run_energy_tile_strided(s, t, &ctx)
                })?;
            }
        }

        if phi_chunk.is_none() {
            match &mut self.coord {
                ColCoordKind::Hybrid { hydro } => hydro.commit_chunk_range(k_start, k_stop)?,
                ColCoordKind::HalfPressures1D { hydro, .. }
                | ColCoordKind::HalfPressuresChunked { hydro, .. }
                | ColCoordKind::FullPressures1D { hydro, .. } => {
                    if let Some(ref mut h) = hydro {
                        h.commit_chunk_range(k_start, k_stop)?;
                    }
                }
                ColCoordKind::FullPressuresChunked { .. } => unreachable!(),
            }
        }
        commit_half_seam(
            &mut self.coord,
            incoming_half_span,
            k_start,
            k_stop,
            chunk_levels + 1,
            n_outer,
            n_inner,
        );
        self.has_explicit_phi = phi_chunk.is_some();
        self.level_mask.commit_range(k_start, k_stop);
        self.levels_accumulated += chunk_levels;
        Ok(())
    }

    fn finalize_full_pressure_tail(
        &self,
        acc0: &mut [f64],
        any0: &mut [u8],
        nan0: &mut [u8],
        col_flags: &mut [u8],
    ) -> Result<()> {
        let ColCoordKind::FullPressuresChunked {
            ref seam,
            ref col_state,
            ..
        } = self.coord
        else {
            return Ok(());
        };
        if !seam.is_complete() {
            return Err(FullposError::InvalidArgument(
                "finalize called before all vertical levels were ingested".to_string(),
            ));
        }
        let p_prev = seam.coord_seam_slice(0)?;
        let p_curr = seam.coord_seam_slice(1)?;
        let v_curr = seam.field_seam_slice(0, 1)?;
        let skipna = self.mode.skipna();
        let ps_opt = self.ps_optional.as_deref();
        let tile_w = fullpos_core::runtime_config::stream_tile_cols();

        let run_tile = |col_start: usize,
                        a0_t: &mut [f64],
                        y0_t: &mut [u8],
                        n0_t: &mut [u8],
                        f_t: &mut [u8],
                        st_t: &[u8],
                        pp_t: &[f64],
                        pc_t: &[f64],
                        vc_t: &[f64]| {
            let bounds =
                TileBounds::slice(&self.p_top, &self.p_bottom, ps_opt, col_start, a0_t.len());
            for lj in 0..a0_t.len() {
                if !skipna && n0_t[lj] != 0 {
                    continue;
                }
                if (st_t[lj] & 0x3) < 2 {
                    n0_t[lj] = 1;
                    continue;
                }
                f_t[lj] |= COL_FLAG_ANY_VALID_P;
                let pp = pp_t[lj];
                let pc = pc_t[lj];
                let e_mid = 0.5 * (pp + pc);
                let e_end = pc + 0.5 * (pc - pp);
                let e_end_clamped = if pc < pp {
                    fmax_fast(0.0, e_end)
                } else {
                    e_end
                };
                let (lo, hi) = if e_mid <= e_end_clamped {
                    (e_mid, e_end_clamped)
                } else {
                    (e_end_clamped, e_mid)
                };
                let is_bottom_layer = pc > pp;
                let Some(w) = bounds.weight(lj, lo, hi, 0.0, f64::INFINITY, true, is_bottom_layer)
                else {
                    n0_t[lj] = 1;
                    continue;
                };
                if w > 0.0 {
                    f_t[lj] |= COL_FLAG_ANY_W;
                    step_scalar_layer(
                        vc_t[lj],
                        w,
                        skipna,
                        &mut a0_t[lj],
                        &mut y0_t[lj],
                        &mut n0_t[lj],
                    );
                }
            }
        };

        if should_parallelize(self.ncol) {
            let jobs: Vec<_> = acc0
                .chunks_mut(tile_w)
                .zip(any0.chunks_mut(tile_w))
                .zip(nan0.chunks_mut(tile_w))
                .zip(col_flags.chunks_mut(tile_w))
                .enumerate()
                .collect();
            par_for_each_vec(jobs, true, |(t_idx, (((a0_t, y0_t), n0_t), f_t))| {
                let start = t_idx * tile_w;
                let end = start + a0_t.len();
                run_tile(
                    start,
                    a0_t,
                    y0_t,
                    n0_t,
                    f_t,
                    &col_state[start..end],
                    &p_prev[start..end],
                    &p_curr[start..end],
                    &v_curr[start..end],
                );
            });
        } else {
            run_tile(
                0, acc0, any0, nan0, col_flags, col_state, p_prev, p_curr, v_curr,
            );
        }
        Ok(())
    }
}

impl StreamingAccumulator for StreamingColumnIntegralAccumulator {
    type Output = StreamingColumnIntegralOutput;

    fn estimate_memory_bytes(&self, chunk_levels: usize) -> Result<StreamingMemoryEstimate> {
        let mut state_bytes = (self.acc0.len() + self.acc1.len() + self.acc2.len()) as u64 * 8;
        state_bytes += (self.any0.len()
            + self.any1.len()
            + self.any2.len()
            + self.nan0.len()
            + self.nan1.len()
            + self.nan2.len()
            + self.col_flags.len()) as u64;
        state_bytes += self.level_mask.memory_bytes()
            + (self.last_t.len() as u64)
                .saturating_mul(std::mem::size_of::<HydroGapState>() as u64);
        state_bytes += self.p_top.memory_bytes() + self.p_bottom.memory_bytes();
        if let Some(ref ps) = self.ps_optional {
            state_bytes += (ps.len() as u64) * 8;
        }
        match &self.coord {
            ColCoordKind::Hybrid { hydro } => state_bytes += hydro.memory_bytes(),
            ColCoordKind::HalfPressures1D {
                p_lo,
                p_hi,
                dp,
                hydro,
                ..
            }
            | ColCoordKind::FullPressures1D {
                p_lo,
                p_hi,
                dp,
                hydro,
                ..
            } => {
                state_bytes += ((p_lo.len() + p_hi.len() + dp.len()) as u64) * 8;
                if let Some(h) = hydro {
                    state_bytes += h.memory_bytes();
                }
            }
            ColCoordKind::HalfPressuresChunked {
                hydro, half_seam, ..
            } => {
                state_bytes += half_seam.memory_bytes();
                if let Some(h) = hydro {
                    state_bytes += h.memory_bytes();
                }
            }
            ColCoordKind::FullPressuresChunked {
                seam,
                hydro,
                col_state,
                ..
            } => {
                state_bytes += seam.memory_bytes() + col_state.len() as u64;
                if let Some(h) = hydro {
                    state_bytes += h.memory_bytes();
                }
            }
        }
        let n_in = self.mode.num_inputs() as u64 + u64::from(self.has_explicit_phi);
        let per_level_input_bytes = n_in
            .saturating_mul(self.ncol as u64)
            .saturating_mul(self.input_itemsize as u64);
        let threads = fullpos_core::active_rayon_threads().max(1) as u64;
        let tile_scratch_bytes = threads
            .saturating_mul(fullpos_core::runtime_config::stream_tile_cols() as u64)
            .saturating_mul(64);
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
        let len1 = if matches!(
            self.mode,
            StreamingColumnIntegralMode::Ivt { .. }
                | StreamingColumnIntegralMode::ColumnEnergy { has_q: true, .. }
        ) {
            self.ncol
        } else {
            0
        };
        let len2 = if matches!(
            self.mode,
            StreamingColumnIntegralMode::ColumnEnergy { has_ke: true, .. }
        ) {
            self.ncol
        } else {
            0
        };
        let init_flag = if matches!(
            self.coord,
            ColCoordKind::HalfPressuresChunked { .. } | ColCoordKind::FullPressuresChunked { .. }
        ) {
            0
        } else {
            COL_FLAG_ANY_VALID_P
        };
        reset_vec_with(&mut self.acc0, self.ncol, 0.0);
        reset_vec_with(&mut self.acc1, len1, 0.0);
        reset_vec_with(&mut self.acc2, len2, 0.0);
        reset_vec_with(&mut self.any0, self.ncol, 0);
        reset_vec_with(&mut self.any1, len1, 0);
        reset_vec_with(&mut self.any2, len2, 0);
        reset_vec_with(&mut self.nan0, self.ncol, 0);
        reset_vec_with(&mut self.nan1, len1, 0);
        reset_vec_with(&mut self.nan2, len2, 0);
        reset_vec_with(&mut self.col_flags, self.ncol, init_flag);
        if matches!(
            self.mode,
            StreamingColumnIntegralMode::ColumnEnergy { skipna: true, .. }
        ) {
            reset_vec_with(&mut self.last_t, self.ncol, HydroGapState::EMPTY);
        } else {
            self.last_t.clear();
        }
        self.level_mask.reset();
        self.levels_accumulated = 0;
        self.has_explicit_phi = false;
        self.consumed = false;
        match &mut self.coord {
            ColCoordKind::Hybrid { hydro } => hydro.reset(),
            ColCoordKind::HalfPressures1D { hydro, .. }
            | ColCoordKind::FullPressures1D { hydro, .. } => {
                if let Some(h) = hydro {
                    h.reset();
                }
            }
            ColCoordKind::HalfPressuresChunked {
                hydro, half_seam, ..
            } => {
                if let Some(h) = hydro {
                    h.reset();
                }
                half_seam.reset();
            }
            ColCoordKind::FullPressuresChunked {
                seam,
                hydro,
                col_state,
                empty_1d_seam,
            } => {
                seam.reset();
                if let Some(h) = hydro {
                    h.reset();
                }
                reset_vec_with(col_state, self.ncol, 0);
                *empty_1d_seam = (0, 0, f64::NAN);
            }
        }
    }

    fn finalize(&self) -> Result<Self::Output> {
        ensure_not_consumed(self.consumed)?;
        if self.levels_accumulated == 0 {
            return Err(FullposError::InvalidArgument(
                "finalize called before any vertical levels were ingested".to_string(),
            ));
        }
        let mut a0 = self.acc0.clone();
        let mut any0 = self.any0.clone();
        let mut nan0 = self.nan0.clone();
        let mut flags = self.col_flags.clone();
        if matches!(self.coord, ColCoordKind::FullPressuresChunked { .. }) {
            self.finalize_full_pressure_tail(&mut a0, &mut any0, &mut nan0, &mut flags)?;
        }

        let inv_g = if self.mode.divide_by_g() {
            1.0 / self.constants.g
        } else {
            1.0
        };
        let skipna = self.mode.skipna();

        match self.mode {
            StreamingColumnIntegralMode::Generic { .. } => {
                Ok(StreamingColumnIntegralOutput::Generic(
                    finish_col_vec_in_place(a0, &any0, &nan0, &flags, inv_g, skipna),
                ))
            }
            StreamingColumnIntegralMode::Tcwv { .. } => Ok(StreamingColumnIntegralOutput::Tcwv(
                finish_col_vec_in_place(a0, &any0, &nan0, &flags, inv_g, skipna),
            )),
            StreamingColumnIntegralMode::Ivt { .. } => {
                let u = finish_col_vec_in_place(a0, &any0, &nan0, &flags, inv_g, skipna);
                let v = finish_col_vec_in_place(
                    self.acc1.clone(),
                    &self.any1,
                    &self.nan1,
                    &flags,
                    inv_g,
                    skipna,
                );
                let magnitude = compute_ivt_magnitude(&u, &v);
                Ok(StreamingColumnIntegralOutput::Ivt { u, v, magnitude })
            }
            StreamingColumnIntegralMode::ColumnEnergy { has_q, has_ke, .. } => {
                let dse = finish_col_vec_in_place(a0, &any0, &nan0, &flags, inv_g, skipna);
                let mse = if has_q {
                    Some(finish_col_vec_in_place(
                        self.acc1.clone(),
                        &self.any1,
                        &self.nan1,
                        &flags,
                        inv_g,
                        skipna,
                    ))
                } else {
                    None
                };
                let ke = if has_ke {
                    Some(finish_col_vec_in_place(
                        self.acc2.clone(),
                        &self.any2,
                        &self.nan2,
                        &flags,
                        inv_g,
                        skipna,
                    ))
                } else {
                    None
                };
                let mut res = ColumnEnergyResult { dse, mse, ke };
                apply_nonfinite_phis_nan(&mut res, self.coord.phis(), self.has_explicit_phi);
                Ok(StreamingColumnIntegralOutput::ColumnEnergy(res))
            }
        }
    }

    fn finalize_with_consume(&mut self, consume: bool) -> Result<Self::Output> {
        ensure_not_consumed(self.consumed)?;
        if !consume {
            return self.finalize();
        }
        if self.levels_accumulated == 0 {
            return Err(FullposError::InvalidArgument(
                "finalize called before any vertical levels were ingested".to_string(),
            ));
        }
        if let ColCoordKind::FullPressuresChunked { ref seam, .. } = self.coord {
            if !seam.is_complete() {
                return Err(FullposError::InvalidArgument(
                    "finalize called before all vertical levels were ingested".to_string(),
                ));
            }
        }
        let mut a0 = std::mem::take(&mut self.acc0);
        let mut any0 = std::mem::take(&mut self.any0);
        let mut nan0 = std::mem::take(&mut self.nan0);
        let mut flags = std::mem::take(&mut self.col_flags);
        if matches!(self.coord, ColCoordKind::FullPressuresChunked { .. }) {
            self.finalize_full_pressure_tail(&mut a0, &mut any0, &mut nan0, &mut flags)?;
        }
        let inv_g = if self.mode.divide_by_g() {
            1.0 / self.constants.g
        } else {
            1.0
        };
        let skipna = self.mode.skipna();

        let out = match self.mode {
            StreamingColumnIntegralMode::Generic { .. } => {
                Ok(StreamingColumnIntegralOutput::Generic(
                    finish_col_vec_in_place(a0, &any0, &nan0, &flags, inv_g, skipna),
                ))
            }
            StreamingColumnIntegralMode::Tcwv { .. } => Ok(StreamingColumnIntegralOutput::Tcwv(
                finish_col_vec_in_place(a0, &any0, &nan0, &flags, inv_g, skipna),
            )),
            StreamingColumnIntegralMode::Ivt { .. } => {
                let a1 = std::mem::take(&mut self.acc1);
                let any1 = std::mem::take(&mut self.any1);
                let nan1 = std::mem::take(&mut self.nan1);
                let u = finish_col_vec_in_place(a0, &any0, &nan0, &flags, inv_g, skipna);
                let v = finish_col_vec_in_place(a1, &any1, &nan1, &flags, inv_g, skipna);
                let magnitude = compute_ivt_magnitude(&u, &v);
                Ok(StreamingColumnIntegralOutput::Ivt { u, v, magnitude })
            }
            StreamingColumnIntegralMode::ColumnEnergy { has_q, has_ke, .. } => {
                let dse = finish_col_vec_in_place(a0, &any0, &nan0, &flags, inv_g, skipna);
                let a1 = std::mem::take(&mut self.acc1);
                let any1 = std::mem::take(&mut self.any1);
                let nan1 = std::mem::take(&mut self.nan1);
                let a2 = std::mem::take(&mut self.acc2);
                let any2 = std::mem::take(&mut self.any2);
                let nan2 = std::mem::take(&mut self.nan2);
                let mse = if has_q {
                    Some(finish_col_vec_in_place(
                        a1, &any1, &nan1, &flags, inv_g, skipna,
                    ))
                } else {
                    None
                };
                let ke = if has_ke {
                    Some(finish_col_vec_in_place(
                        a2, &any2, &nan2, &flags, inv_g, skipna,
                    ))
                } else {
                    None
                };
                let mut res = ColumnEnergyResult { dse, mse, ke };
                apply_nonfinite_phis_nan(&mut res, self.coord.phis(), self.has_explicit_phi);
                Ok(StreamingColumnIntegralOutput::ColumnEnergy(res))
            }
        }?;
        drop(std::mem::take(&mut self.acc1));
        drop(std::mem::take(&mut self.acc2));
        drop(std::mem::take(&mut self.any1));
        drop(std::mem::take(&mut self.any2));
        drop(std::mem::take(&mut self.nan1));
        drop(std::mem::take(&mut self.nan2));
        drop(std::mem::take(&mut self.last_t));
        match &mut self.coord {
            ColCoordKind::Hybrid { hydro } => hydro.release_working_buffers(),
            ColCoordKind::HalfPressures1D { hydro, .. }
            | ColCoordKind::FullPressures1D { hydro, .. } => {
                if let Some(h) = hydro {
                    h.release_working_buffers();
                }
            }
            ColCoordKind::HalfPressuresChunked {
                hydro, half_seam, ..
            } => {
                if let Some(h) = hydro {
                    h.release_working_buffers();
                }
                half_seam.release_working_buffers();
            }
            ColCoordKind::FullPressuresChunked {
                hydro,
                col_state,
                empty_1d_seam,
                ..
            } => {
                if let Some(h) = hydro {
                    h.release_working_buffers();
                }
                *col_state = Vec::new();
                *empty_1d_seam = (0, 0, f64::NAN);
            }
        }
        self.consumed = true;
        Ok(out)
    }
}

#[inline]
fn finish_col_vec_in_place(
    mut raw: Vec<f64>,
    any: &[u8],
    nan: &[u8],
    col_flags: &[u8],
    inv_g: f64,
    skipna: bool,
) -> Vec<f64> {
    let tile_w = fullpos_core::runtime_config::stream_tile_cols();
    let is_bad = |n: u8, a: u8, f: u8| -> bool {
        n != 0
            || (skipna
                && ((f & COL_FLAG_ANY_VALID_P) == 0 || ((f & COL_FLAG_ANY_W) != 0 && a == 0)))
    };
    let par = should_parallelize(raw.len());
    par_chunks_mut(&mut raw, tile_w, par, |start, r_t| {
        for lj in 0..r_t.len() {
            let j = start + lj;
            r_t[lj] = if is_bad(nan[j], any[j], col_flags[j]) {
                f64::NAN
            } else {
                r_t[lj] * inv_g
            };
        }
    });
    raw
}

fn compute_ivt_magnitude(u: &[f64], v: &[f64]) -> Vec<f64> {
    let mut mag = vec![0.0_f64; u.len()];
    let tile_w = fullpos_core::runtime_config::stream_tile_cols();
    par_chunks_mut(
        &mut mag,
        tile_w,
        should_parallelize(u.len()),
        |start, m_t| {
            for lj in 0..m_t.len() {
                let j = start + lj;
                m_t[lj] = u[j].hypot(v[j]);
            }
        },
    );
    mag
}

fn merge_channel(
    dst_acc: &mut [f64],
    dst_any: &mut [u8],
    dst_nan: &mut [u8],
    src_acc: &[f64],
    src_any: &[u8],
    src_nan: &[u8],
) {
    let tile_w = fullpos_core::runtime_config::stream_tile_cols();
    par_chunks_mut_3(
        dst_acc,
        dst_any,
        dst_nan,
        tile_w,
        should_parallelize(dst_acc.len()),
        |start, da, dy, dn| {
            for lj in 0..da.len() {
                let j = start + lj;
                da[lj] += src_acc[j];
                dy[lj] |= src_any[j];
                dn[lj] |= src_nan[j];
            }
        },
    );
}

#[derive(Clone, Copy)]
enum BoundTile<'a> {
    None,
    Scalar(f64),
    Slice(&'a [f64]),
}

impl<'a> BoundTile<'a> {
    #[inline]
    fn from_stored(bound: &'a StoredBound, col_start: usize, tile_cols: usize) -> Self {
        match bound {
            StoredBound::None => Self::None,
            StoredBound::Scalar(v) => Self::Scalar(*v),
            StoredBound::PerColumn(s) => Self::Slice(&s[col_start..col_start + tile_cols]),
        }
    }

    #[inline(always)]
    fn get(self, lj: usize) -> Option<f64> {
        match self {
            Self::None => None,
            Self::Scalar(v) => Some(v),
            Self::Slice(s) => Some(s[lj]),
        }
    }
}

#[derive(Clone, Copy)]
struct TileBounds<'a> {
    p_top: BoundTile<'a>,
    p_bottom: BoundTile<'a>,
    ps: Option<&'a [f64]>,
    has_bounds: bool,
}

impl<'a> TileBounds<'a> {
    #[inline]
    fn slice(
        p_top: &'a StoredBound,
        p_bottom: &'a StoredBound,
        ps_opt: Option<&'a [f64]>,
        col_start: usize,
        tile_cols: usize,
    ) -> Self {
        let pt = BoundTile::from_stored(p_top, col_start, tile_cols);
        let pb = BoundTile::from_stored(p_bottom, col_start, tile_cols);
        let ps = ps_opt.map(|s| &s[col_start..col_start + tile_cols]);
        let has_bounds =
            !matches!(pt, BoundTile::None) || !matches!(pb, BoundTile::None) || ps.is_some();
        Self {
            p_top: pt,
            p_bottom: pb,
            ps,
            has_bounds,
        }
    }

    #[inline(always)]
    fn is_uniform_1d(self) -> bool {
        self.ps.is_none()
            && !matches!(self.p_top, BoundTile::Slice(_))
            && !matches!(self.p_bottom, BoundTile::Slice(_))
    }

    #[inline(always)]
    fn weight(
        self,
        lj: usize,
        lo: f64,
        hi: f64,
        col_top: f64,
        col_bot: f64,
        extend_to_ps: bool,
        is_bottom_layer: bool,
    ) -> Option<f64> {
        let eff_hi = if extend_to_ps && is_bottom_layer {
            if let Some(ps_s) = self.ps {
                fmax_fast(hi, ps_s[lj])
            } else {
                hi
            }
        } else {
            hi
        };
        if !self.has_bounds {
            return Some(eff_hi - lo);
        }
        let mut et = col_top;
        if let Some(pt) = self.p_top.get(lj) {
            if !pt.is_finite() {
                return None;
            }
            et = fmax_fast(et, pt);
        }
        let mut eb = if let Some(ps_s) = self.ps {
            let p_s = ps_s[lj];
            if extend_to_ps && p_s > col_bot {
                p_s
            } else {
                fmin_fast(col_bot, p_s)
            }
        } else {
            col_bot
        };
        if let Some(pb) = self.p_bottom.get(lj) {
            if !pb.is_finite() {
                return None;
            }
            eb = fmin_fast(eb, pb);
        }
        Some(layer_overlap(lo, eff_hi, et, eb))
    }
}

struct ColumnTile<'a> {
    acc0: &'a mut [f64],
    acc1: Option<&'a mut [f64]>,
    acc2: Option<&'a mut [f64]>,
    any0: &'a mut [u8],
    any1: Option<&'a mut [u8]>,
    any2: Option<&'a mut [u8]>,
    nan0: &'a mut [u8],
    nan1: Option<&'a mut [u8]>,
    nan2: Option<&'a mut [u8]>,
    col_flags: &'a mut [u8],
    phi_half: Option<&'a mut [f64]>,
    last_t: Option<&'a mut [HydroGapState]>,
}

struct SeamScalarTile<'a> {
    acc0: &'a mut [f64],
    any0: &'a mut [u8],
    nan0: &'a mut [u8],
    col_flags: &'a mut [u8],
    col_state: &'a mut [u8],
    p_prev: &'a mut [f64],
    p_curr: &'a mut [f64],
    v_curr: &'a mut [f64],
}

#[inline]
fn opt_nonempty<T>(s: &mut [T]) -> Option<&mut [T]> {
    if s.is_empty() {
        None
    } else {
        Some(s)
    }
}

#[allow(clippy::too_many_arguments)]
fn collect_tiles_1d<'a>(
    acc0: &'a mut [f64],
    acc1: Option<&'a mut [f64]>,
    acc2: Option<&'a mut [f64]>,
    any0: &'a mut [u8],
    any1: Option<&'a mut [u8]>,
    any2: Option<&'a mut [u8]>,
    nan0: &'a mut [u8],
    nan1: Option<&'a mut [u8]>,
    nan2: Option<&'a mut [u8]>,
    col_flags: &'a mut [u8],
    phi_half: Option<&'a mut [f64]>,
    last_t: Option<&'a mut [HydroGapState]>,
    tile_w: usize,
) -> Vec<(usize, ColumnTile<'a>)> {
    let mut out = Vec::with_capacity(acc0.len().div_ceil(tile_w));
    let mut it_a0 = acc0.chunks_mut(tile_w);
    let mut it_a1 = acc1.map(|s| s.chunks_mut(tile_w));
    let mut it_a2 = acc2.map(|s| s.chunks_mut(tile_w));
    let mut it_y0 = any0.chunks_mut(tile_w);
    let mut it_y1 = any1.map(|s| s.chunks_mut(tile_w));
    let mut it_y2 = any2.map(|s| s.chunks_mut(tile_w));
    let mut it_n0 = nan0.chunks_mut(tile_w);
    let mut it_n1 = nan1.map(|s| s.chunks_mut(tile_w));
    let mut it_n2 = nan2.map(|s| s.chunks_mut(tile_w));
    let mut it_cf = col_flags.chunks_mut(tile_w);
    let mut it_ph = phi_half.map(|s| s.chunks_mut(tile_w));
    let mut it_lt = last_t.map(|s| s.chunks_mut(tile_w));

    let mut col_start = 0;
    while let (Some(a0), Some(y0), Some(n0), Some(cf)) =
        (it_a0.next(), it_y0.next(), it_n0.next(), it_cf.next())
    {
        let len = a0.len();
        out.push((
            col_start,
            ColumnTile {
                acc0: a0,
                acc1: it_a1.as_mut().and_then(Iterator::next),
                acc2: it_a2.as_mut().and_then(Iterator::next),
                any0: y0,
                any1: it_y1.as_mut().and_then(Iterator::next),
                any2: it_y2.as_mut().and_then(Iterator::next),
                nan0: n0,
                nan1: it_n1.as_mut().and_then(Iterator::next),
                nan2: it_n2.as_mut().and_then(Iterator::next),
                col_flags: cf,
                phi_half: it_ph.as_mut().and_then(Iterator::next),
                last_t: it_lt.as_mut().and_then(Iterator::next),
            },
        ));
        col_start += len;
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn collect_tiles_strided<'a>(
    acc0: &'a mut [f64],
    acc1: Option<&'a mut [f64]>,
    acc2: Option<&'a mut [f64]>,
    any0: &'a mut [u8],
    any1: Option<&'a mut [u8]>,
    any2: Option<&'a mut [u8]>,
    nan0: &'a mut [u8],
    nan1: Option<&'a mut [u8]>,
    nan2: Option<&'a mut [u8]>,
    col_flags: &'a mut [u8],
    phi_half: Option<&'a mut [f64]>,
    last_t: Option<&'a mut [HydroGapState]>,
    n_outer: usize,
    n_inner: usize,
    tile_w: usize,
) -> Vec<(usize, usize, ColumnTile<'a>)> {
    let tiles_per_row = n_inner.div_ceil(tile_w);
    let mut out = Vec::with_capacity(n_outer * tiles_per_row);
    let mut r_a0 = acc0.chunks_exact_mut(n_inner);
    let mut r_a1 = acc1.map(|s| s.chunks_exact_mut(n_inner));
    let mut r_a2 = acc2.map(|s| s.chunks_exact_mut(n_inner));
    let mut r_y0 = any0.chunks_exact_mut(n_inner);
    let mut r_y1 = any1.map(|s| s.chunks_exact_mut(n_inner));
    let mut r_y2 = any2.map(|s| s.chunks_exact_mut(n_inner));
    let mut r_n0 = nan0.chunks_exact_mut(n_inner);
    let mut r_n1 = nan1.map(|s| s.chunks_exact_mut(n_inner));
    let mut r_n2 = nan2.map(|s| s.chunks_exact_mut(n_inner));
    let mut r_cf = col_flags.chunks_exact_mut(n_inner);
    let mut r_ph = phi_half.map(|s| s.chunks_exact_mut(n_inner));
    let mut r_lt = last_t.map(|s| s.chunks_exact_mut(n_inner));

    let mut o = 0usize;
    while let (Some(a0), Some(y0), Some(n0), Some(cf)) =
        (r_a0.next(), r_y0.next(), r_n0.next(), r_cf.next())
    {
        if o >= n_outer {
            break;
        }
        let row_tiles = collect_tiles_1d(
            a0,
            r_a1.as_mut().and_then(Iterator::next),
            r_a2.as_mut().and_then(Iterator::next),
            y0,
            r_y1.as_mut().and_then(Iterator::next),
            r_y2.as_mut().and_then(Iterator::next),
            n0,
            r_n1.as_mut().and_then(Iterator::next),
            r_n2.as_mut().and_then(Iterator::next),
            cf,
            r_ph.as_mut().and_then(Iterator::next),
            r_lt.as_mut().and_then(Iterator::next),
            tile_w,
        );
        for (col_start, tile) in row_tiles {
            out.push((o, col_start, tile));
        }
        o += 1;
    }
    out
}

#[inline]
fn commit_half_seam(
    coord: &mut ColCoordKind,
    pending: Option<(PendingHalfSpan, FloatSlice<'_>)>,
    k_start: usize,
    k_stop: usize,
    n_half: usize,
    n_outer: usize,
    n_inner: usize,
) {
    if let (
        Some((p, p_s)),
        ColCoordKind::HalfPressuresChunked {
            ref mut half_seam, ..
        },
    ) = (pending, coord)
    {
        half_seam.commit_pending(p, k_start, k_stop, p_s, n_half, n_outer, n_inner);
    }
}

#[allow(clippy::too_many_arguments)]
fn collect_seam_tiles_1d<'a>(
    acc0: &'a mut [f64],
    any0: &'a mut [u8],
    nan0: &'a mut [u8],
    col_flags: &'a mut [u8],
    col_state: &'a mut [u8],
    p_prev: &'a mut [f64],
    p_curr: &'a mut [f64],
    v_curr: &'a mut [f64],
    tile_w: usize,
) -> Vec<(usize, SeamScalarTile<'a>)> {
    let mut out = Vec::with_capacity(acc0.len().div_ceil(tile_w));
    let mut it_a0 = acc0.chunks_mut(tile_w);
    let mut it_y0 = any0.chunks_mut(tile_w);
    let mut it_n0 = nan0.chunks_mut(tile_w);
    let mut it_cf = col_flags.chunks_mut(tile_w);
    let mut it_cs = col_state.chunks_mut(tile_w);
    let mut it_pp = p_prev.chunks_mut(tile_w);
    let mut it_pc = p_curr.chunks_mut(tile_w);
    let mut it_vc = v_curr.chunks_mut(tile_w);
    let mut col_start = 0;
    while let (Some(a0), Some(y0), Some(n0), Some(cf), Some(cs), Some(pp), Some(pc), Some(vc)) = (
        it_a0.next(),
        it_y0.next(),
        it_n0.next(),
        it_cf.next(),
        it_cs.next(),
        it_pp.next(),
        it_pc.next(),
        it_vc.next(),
    ) {
        let len = a0.len();
        out.push((
            col_start,
            SeamScalarTile {
                acc0: a0,
                any0: y0,
                nan0: n0,
                col_flags: cf,
                col_state: cs,
                p_prev: pp,
                p_curr: pc,
                v_curr: vc,
            },
        ));
        col_start += len;
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn collect_seam_tiles_strided<'a>(
    acc0: &'a mut [f64],
    any0: &'a mut [u8],
    nan0: &'a mut [u8],
    col_flags: &'a mut [u8],
    col_state: &'a mut [u8],
    p_prev: &'a mut [f64],
    p_curr: &'a mut [f64],
    v_curr: &'a mut [f64],
    n_outer: usize,
    n_inner: usize,
    tile_w: usize,
) -> Vec<(usize, usize, SeamScalarTile<'a>)> {
    let tiles_per_row = n_inner.div_ceil(tile_w);
    let mut out = Vec::with_capacity(n_outer * tiles_per_row);
    let mut r_a0 = acc0.chunks_exact_mut(n_inner);
    let mut r_y0 = any0.chunks_exact_mut(n_inner);
    let mut r_n0 = nan0.chunks_exact_mut(n_inner);
    let mut r_cf = col_flags.chunks_exact_mut(n_inner);
    let mut r_cs = col_state.chunks_exact_mut(n_inner);
    let mut r_pp = p_prev.chunks_exact_mut(n_inner);
    let mut r_pc = p_curr.chunks_exact_mut(n_inner);
    let mut r_vc = v_curr.chunks_exact_mut(n_inner);
    let mut o = 0usize;
    while let (Some(a0), Some(y0), Some(n0), Some(cf), Some(cs), Some(pp), Some(pc), Some(vc)) = (
        r_a0.next(),
        r_y0.next(),
        r_n0.next(),
        r_cf.next(),
        r_cs.next(),
        r_pp.next(),
        r_pc.next(),
        r_vc.next(),
    ) {
        if o >= n_outer {
            break;
        }
        let row_tiles = collect_seam_tiles_1d(a0, y0, n0, cf, cs, pp, pc, vc, tile_w);
        for (col_start, tile) in row_tiles {
            out.push((o, col_start, tile));
        }
        o += 1;
    }
    out
}

struct TileScratch {
    v0: RowBuf,
    v1: RowBuf,
    v2: RowBuf,
    v3: RowBuf,
    v4: RowBuf,
    p0: RowBuf,
    p1: RowBuf,
    w: Vec<f64>,
    old_acc: Vec<f64>,
    lnpr: Vec<f64>,
    alph: Vec<f64>,
    bound_err: Vec<u8>,
    p_valid: Vec<u8>,
    hydro_valid: Vec<u8>,
    p_mid: Vec<f64>,
}

impl TileScratch {
    fn new() -> Self {
        Self {
            v0: RowBuf::new(),
            v1: RowBuf::new(),
            v2: RowBuf::new(),
            v3: RowBuf::new(),
            v4: RowBuf::new(),
            p0: RowBuf::new(),
            p1: RowBuf::new(),
            w: Vec::new(),
            old_acc: Vec::new(),
            lnpr: Vec::new(),
            alph: Vec::new(),
            bound_err: Vec::new(),
            p_valid: Vec::new(),
            hydro_valid: Vec::new(),
            p_mid: Vec::new(),
        }
    }
}

#[derive(Clone, Copy)]
struct EvalTileFlags {
    any_err: bool,
    all_p_valid: bool,
    all_w_pos: bool,
}

#[derive(Clone, Copy)]
struct LayerEval {
    w: Option<f64>,
    p_valid: bool,
    hydro_valid: bool,
    lnpr: f64,
    alph: f64,
    /// Mid-layer pressure used for hydrostatic gap interpolation (`NaN` when not tracked).
    p_mid: f64,
}

#[inline(always)]
fn fixed_1d_p_mid(
    lo: f64,
    hi: f64,
    is_top: bool,
    top_pressure: f64,
    bounds: TileBounds<'_>,
) -> f64 {
    if bounds.is_uniform_1d() {
        let eff_lo = if is_top && lo <= top_pressure {
            top_pressure
        } else {
            lo
        };
        (eff_lo * hi).sqrt()
    } else {
        0.5 * (lo + hi)
    }
}

#[inline(always)]
fn eval_pressure_hydro(
    lo: f64,
    eff_hi: f64,
    ps_j: Option<f64>,
    is_top: bool,
    top_pressure: f64,
) -> (bool, f64, f64) {
    let (hydro_hi, hydro_valid) = if let Some(p_s) = ps_j {
        if lo >= p_s {
            (eff_hi, false)
        } else {
            (fmin_fast(eff_hi, p_s), true)
        }
    } else {
        (eff_hi, true)
    };
    if hydro_valid {
        let (lnpr, alph) = eval_gphpre_layer_fast(
            lo,
            hydro_hi,
            is_top || lo <= 1.0e-12,
            lo <= top_pressure,
            top_pressure,
        );
        (true, lnpr, alph)
    } else {
        (false, 0.0, 0.0)
    }
}

#[derive(Clone, Copy)]
enum ChunkedHalfSource<'a> {
    P1d(&'a [f64]),
    PNd(FloatSlice<'a>),
}

impl<'a> ChunkedHalfSource<'a> {
    fn from_parts(p_1d: &'a [f64], p_nd: Option<FloatSlice<'a>>, p_is_1d: bool) -> Result<Self> {
        if p_is_1d {
            Ok(Self::P1d(p_1d))
        } else {
            let p_s = p_nd.ok_or_else(|| {
                FullposError::InvalidArgument(
                    "chunked half-pressure coordinate requires p_nd when p_is_1d is false"
                        .to_string(),
                )
            })?;
            Ok(Self::PNd(p_s))
        }
    }
}

const VALIDATE_HALF_P_TILE_COLS: usize = 64;

#[allow(clippy::too_many_arguments)]
pub(crate) fn validate_chunked_half_pressures_with_seam(
    seam: &mut HalfPressureSeamTracker,
    k_start: usize,
    k_stop: usize,
    p_s: FloatSlice<'_>,
    p_is_1d: bool,
    n_half: usize,
    n_outer: usize,
    n_inner: usize,
    reversed: bool,
) -> Result<PendingHalfSpan> {
    let ncol = n_outer.saturating_mul(n_inner);
    if !p_is_1d && ncol > 0 && n_half > 0 {
        if seam.is_empty() {
            let init_ok = match p_s {
                FloatSlice::F32(s) => {
                    validate_half_pressures_init_fast(s, n_half, n_outer, n_inner, reversed)
                }
                FloatSlice::F64(s) => {
                    validate_half_pressures_init_fast(s, n_half, n_outer, n_inner, reversed)
                }
            };
            if let Some((lo_vals, hi_vals)) = init_ok {
                return Ok(PendingHalfSpan::Extracted(
                    HalfPressureSeamTracker::make_all_edge_span(k_start, k_stop, lo_vals, hi_vals),
                ));
            }
        } else if let Some(spec) = seam.split_for_fused_fast(k_start, k_stop, p_is_1d, n_half, ncol)
        {
            let is_append = spec.is_append;
            let ok = match p_s {
                FloatSlice::F32(s) => {
                    validate_half_pressures_fused_fast(s, n_half, n_outer, n_inner, reversed, spec)
                }
                FloatSlice::F64(s) => {
                    validate_half_pressures_fused_fast(s, n_half, n_outer, n_inner, reversed, spec)
                }
            };
            if ok {
                return Ok(if is_append {
                    PendingHalfSpan::AppendInPlace
                } else {
                    PendingHalfSpan::PrependInPlace
                });
            }
        }
    }
    validate_chunked_half_pressures(p_s, p_is_1d, n_half, n_outer, n_inner, reversed)?;
    let span = HalfPressureSpan::extract(k_start, k_stop, p_s, p_is_1d, n_half, n_outer, n_inner);
    seam.validate_span(&span)?;
    Ok(PendingHalfSpan::Extracted(span))
}

#[inline(always)]
fn check_strided_tile_fast<P: FullposFloat>(
    p_s: &[P],
    col_base: usize,
    w: usize,
    n_half: usize,
    n_inner: usize,
    reversed: bool,
) -> Option<(&[P], &[P])> {
    let row0 = &p_s[col_base..col_base + w];
    for &x in row0 {
        let v = x.to_f64();
        if !((v >= 0.0) & (v < f64::INFINITY)) {
            return None;
        }
    }
    let mut prev_row = row0;
    if !reversed {
        for k in 1..n_half {
            let cur_row = &p_s[col_base + k * n_inner..col_base + k * n_inner + w];
            for (&cx, &px) in cur_row.iter().zip(prev_row.iter()) {
                let c = cx.to_f64();
                let p = px.to_f64();
                if !((c > p) & (c < f64::INFINITY)) {
                    return None;
                }
            }
            prev_row = cur_row;
        }
    } else {
        for k in 1..n_half {
            let cur_row = &p_s[col_base + k * n_inner..col_base + k * n_inner + w];
            for (&cx, &px) in cur_row.iter().zip(prev_row.iter()) {
                let c = cx.to_f64();
                let p = px.to_f64();
                if !((c >= 0.0) & (c < p)) {
                    return None;
                }
            }
            prev_row = cur_row;
        }
    }
    Some((row0, prev_row))
}

/// Single-pass Chunk 0 validator + boundary extractor for strictly finite monotonic N-D grids.
fn validate_half_pressures_init_fast<P: FullposFloat>(
    p_s: &[P],
    n_half: usize,
    n_outer: usize,
    n_inner: usize,
    reversed: bool,
) -> Option<(Vec<f64>, Vec<f64>)> {
    let ncol = n_outer.saturating_mul(n_inner);
    let mut lo_vals = vec![0.0_f64; ncol];
    let mut hi_vals = vec![0.0_f64; ncol];
    let parallelize = should_parallelize(ncol.saturating_mul(n_half));
    let saw_slow = AtomicBool::new(false);
    let chunk = if n_inner == 1 || n_outer == 1 {
        balanced_chunk_size(ncol, 64, 4_096)
    } else {
        n_inner
    };
    par_chunks_mut_2(
        &mut lo_vals,
        &mut hi_vals,
        chunk,
        parallelize,
        |chunk_start, lo_c, hi_c| {
            if n_inner == 1 {
                if !reversed {
                    for lj in 0..lo_c.len() {
                        let j = chunk_start + lj;
                        let col = &p_s[j * n_half..(j + 1) * n_half];
                        let v0 = col[0].to_f64();
                        let mut prev = v0;
                        let mut s = !((v0 >= 0.0) & (v0 < f64::INFINITY));
                        if !s {
                            for &x in &col[1..] {
                                let c = x.to_f64();
                                s |= !((c > prev) & (c < f64::INFINITY));
                                prev = c;
                            }
                        }
                        if s {
                            saw_slow.store(true, Ordering::Relaxed);
                            return;
                        }
                        lo_c[lj] = v0;
                        hi_c[lj] = prev;
                    }
                } else {
                    for lj in 0..lo_c.len() {
                        let j = chunk_start + lj;
                        let col = &p_s[j * n_half..(j + 1) * n_half];
                        let v0 = col[0].to_f64();
                        let mut prev = v0;
                        let mut s = !((v0 >= 0.0) & (v0 < f64::INFINITY));
                        if !s {
                            for &x in &col[1..] {
                                let c = x.to_f64();
                                s |= !((c >= 0.0) & (c < prev));
                                prev = c;
                            }
                        }
                        if s {
                            saw_slow.store(true, Ordering::Relaxed);
                            return;
                        }
                        lo_c[lj] = v0;
                        hi_c[lj] = prev;
                    }
                }
            } else {
                let (p_base, i_start) = if n_outer == 1 {
                    (0, chunk_start)
                } else {
                    (chunk_start * n_half, 0)
                };
                let mut off = 0_usize;
                while off < lo_c.len() {
                    let w = (lo_c.len() - off).min(VALIDATE_HALF_P_TILE_COLS);
                    let col_base = p_base + i_start + off;
                    let Some((row0, last_row)) =
                        check_strided_tile_fast(p_s, col_base, w, n_half, n_inner, reversed)
                    else {
                        saw_slow.store(true, Ordering::Relaxed);
                        return;
                    };
                    for lj in 0..w {
                        lo_c[off + lj] = row0[lj].to_f64();
                        hi_c[off + lj] = last_row[lj].to_f64();
                    }
                    off += w;
                }
            }
        },
    );
    if saw_slow.into_inner() {
        None
    } else {
        Some((lo_vals, hi_vals))
    }
}

/// Single-pass validator + inline seam check + next-boundary writer for finite monotonic N-D grids.
fn validate_half_pressures_fused_fast<P: FullposFloat>(
    p_s: &[P],
    n_half: usize,
    n_outer: usize,
    n_inner: usize,
    reversed: bool,
    spec: FusedSeamSpec<'_>,
) -> bool {
    let FusedSeamSpec {
        is_append,
        neighbor_vals,
        out_vals,
    } = spec;
    let ncol = out_vals.len();
    let parallelize = should_parallelize(ncol.saturating_mul(n_half));
    let saw_slow = AtomicBool::new(false);
    let chunk = if n_inner == 1 || n_outer == 1 {
        balanced_chunk_size(ncol, 64, 4_096)
    } else {
        n_inner
    };
    par_chunks_mut(out_vals, chunk, parallelize, |chunk_start, ov| {
        if n_inner == 1 {
            if is_append {
                if !reversed {
                    for lj in 0..ov.len() {
                        let j = chunk_start + lj;
                        let col = &p_s[j * n_half..(j + 1) * n_half];
                        let v0 = col[0].to_f64();
                        let mut prev = v0;
                        let mut s = !((v0 >= neighbor_vals[j]) & (v0 < f64::INFINITY));
                        if !s {
                            for &x in &col[1..] {
                                let c = x.to_f64();
                                s |= !((c > prev) & (c < f64::INFINITY));
                                prev = c;
                            }
                        }
                        if s {
                            saw_slow.store(true, Ordering::Relaxed);
                            return;
                        }
                        ov[lj] = prev;
                    }
                } else {
                    for lj in 0..ov.len() {
                        let j = chunk_start + lj;
                        let col = &p_s[j * n_half..(j + 1) * n_half];
                        let v0 = col[0].to_f64();
                        let mut prev = v0;
                        let mut s = !((v0 >= 0.0) & (v0 <= neighbor_vals[j]));
                        if !s {
                            for &x in &col[1..] {
                                let c = x.to_f64();
                                s |= !((c >= 0.0) & (c < prev));
                                prev = c;
                            }
                        }
                        if s {
                            saw_slow.store(true, Ordering::Relaxed);
                            return;
                        }
                        ov[lj] = prev;
                    }
                }
            } else if !reversed {
                for lj in 0..ov.len() {
                    let j = chunk_start + lj;
                    let col = &p_s[j * n_half..(j + 1) * n_half];
                    let v0 = col[0].to_f64();
                    let mut prev = v0;
                    let mut s = !((v0 >= 0.0) & (v0 < f64::INFINITY));
                    if !s {
                        for &x in &col[1..] {
                            let c = x.to_f64();
                            s |= !((c > prev) & (c < f64::INFINITY));
                            prev = c;
                        }
                        s |= prev > neighbor_vals[j];
                    }
                    if s {
                        saw_slow.store(true, Ordering::Relaxed);
                        return;
                    }
                    ov[lj] = v0;
                }
            } else {
                for lj in 0..ov.len() {
                    let j = chunk_start + lj;
                    let col = &p_s[j * n_half..(j + 1) * n_half];
                    let v0 = col[0].to_f64();
                    let mut prev = v0;
                    let mut s = !((v0 >= 0.0) & (v0 < f64::INFINITY));
                    if !s {
                        for &x in &col[1..] {
                            let c = x.to_f64();
                            s |= !((c >= 0.0) & (c < prev));
                            prev = c;
                        }
                        s |= prev < neighbor_vals[j];
                    }
                    if s {
                        saw_slow.store(true, Ordering::Relaxed);
                        return;
                    }
                    ov[lj] = v0;
                }
            }
        } else {
            let (p_base, i_start) = if n_outer == 1 {
                (0, chunk_start)
            } else {
                (chunk_start * n_half, 0)
            };
            let mut off = 0_usize;
            while off < ov.len() {
                let w = (ov.len() - off).min(VALIDATE_HALF_P_TILE_COLS);
                let col_base = p_base + i_start + off;
                let Some((row0, last_row)) =
                    check_strided_tile_fast(p_s, col_base, w, n_half, n_inner, reversed)
                else {
                    saw_slow.store(true, Ordering::Relaxed);
                    return;
                };
                if is_append {
                    let mut bad = false;
                    if !reversed {
                        for lj in 0..w {
                            bad |= row0[lj].to_f64() < neighbor_vals[chunk_start + off + lj];
                        }
                    } else {
                        for lj in 0..w {
                            bad |= row0[lj].to_f64() > neighbor_vals[chunk_start + off + lj];
                        }
                    }
                    if bad {
                        saw_slow.store(true, Ordering::Relaxed);
                        return;
                    }
                    for lj in 0..w {
                        ov[off + lj] = last_row[lj].to_f64();
                    }
                } else {
                    let mut bad = false;
                    if !reversed {
                        for lj in 0..w {
                            bad |= last_row[lj].to_f64() > neighbor_vals[chunk_start + off + lj];
                        }
                    } else {
                        for lj in 0..w {
                            bad |= last_row[lj].to_f64() < neighbor_vals[chunk_start + off + lj];
                        }
                    }
                    if bad {
                        saw_slow.store(true, Ordering::Relaxed);
                        return;
                    }
                    for lj in 0..w {
                        ov[off + lj] = row0[lj].to_f64();
                    }
                }
                off += w;
            }
        }
    });
    !saw_slow.into_inner()
}

pub(crate) fn validate_chunked_half_pressures(
    p_s: FloatSlice<'_>,
    p_is_1d: bool,
    n_half: usize,
    n_outer: usize,
    n_inner: usize,
    reversed: bool,
) -> Result<()> {
    match p_s {
        FloatSlice::F32(s) => {
            validate_half_pressures_typed(s, p_is_1d, n_half, n_outer, n_inner, reversed)
        }
        FloatSlice::F64(s) => {
            validate_half_pressures_typed(s, p_is_1d, n_half, n_outer, n_inner, reversed)
        }
    }
}

#[cold]
#[inline(never)]
fn neg_half_p_err(v: f64, k: usize) -> FullposError {
    FullposError::InvalidArgument(format!(
        "p_half: pressure must be non-negative, got {v} at index {k}"
    ))
}

#[cold]
#[inline(never)]
fn nonmono_half_p_err(k: usize, prev: f64, v: f64) -> FullposError {
    FullposError::InvalidArgument(format!(
        "p_half: half-level pressures must be strictly monotonic (index {k}: {prev} -> {v})"
    ))
}

#[cold]
#[inline(never)]
fn validate_col_slow<P: FullposFloat>(col: &[P], reversed: bool) -> Result<()> {
    let mut prev = f64::NAN;
    for (k, p) in col.iter().enumerate() {
        let v = p.to_f64();
        if v.is_finite() {
            if v < 0.0 {
                return Err(neg_half_p_err(v, k));
            }
            if prev.is_finite() && ((!reversed && v <= prev) || (reversed && v >= prev)) {
                return Err(nonmono_half_p_err(k, prev, v));
            }
            prev = v;
        }
    }
    Ok(())
}

#[cold]
#[inline(never)]
fn validate_tile_slow<P: FullposFloat>(
    p_s: &[P],
    base: usize,
    n_half: usize,
    n_inner: usize,
    w: usize,
    reversed: bool,
) -> Result<()> {
    let mut prev = [f64::NAN; VALIDATE_HALF_P_TILE_COLS];
    for k in 0..n_half {
        let row = &p_s[base + k * n_inner..base + k * n_inner + w];
        for (v_t, slot) in row.iter().zip(prev[..w].iter_mut()) {
            let v = v_t.to_f64();
            if v.is_finite() {
                if v < 0.0 {
                    return Err(neg_half_p_err(v, k));
                }
                let p = *slot;
                if p.is_finite() && ((!reversed && v <= p) || (reversed && v >= p)) {
                    return Err(nonmono_half_p_err(k, p, v));
                }
                *slot = v;
            }
        }
    }
    Ok(())
}

#[inline(always)]
fn check_col_fast<P: FullposFloat>(col: &[P], reversed: bool) -> Result<()> {
    let Some((first, rest)) = col.split_first() else {
        return Ok(());
    };
    let v0 = first.to_f64();
    let mut any_slow = !((v0 >= 0.0) & (v0 < f64::INFINITY));
    if !any_slow {
        let mut prev = v0;
        if !reversed {
            for &x in rest {
                let c = x.to_f64();
                any_slow |= !((c > prev) & (c < f64::INFINITY));
                prev = c;
            }
        } else {
            for &x in rest {
                let c = x.to_f64();
                any_slow |= !((c >= 0.0) & (c < prev));
                prev = c;
            }
        }
    }
    if any_slow {
        return validate_col_slow(col, reversed);
    }
    Ok(())
}

pub(crate) fn validate_half_pressures_typed<P: FullposFloat>(
    p_s: &[P],
    p_is_1d: bool,
    n_half: usize,
    n_outer: usize,
    n_inner: usize,
    reversed: bool,
) -> Result<()> {
    if n_half == 0 {
        return Ok(());
    }
    if p_is_1d {
        return check_col_fast(&p_s[..n_half.min(p_s.len())], reversed);
    }

    let ncol = n_outer.saturating_mul(n_inner);
    if ncol == 0 {
        return Ok(());
    }

    let parallelize = should_parallelize(ncol.saturating_mul(n_half));
    if n_inner == 1 {
        let check_col = |j: usize| -> Result<()> {
            let col = &p_s[j * n_half..(j + 1) * n_half];
            check_col_fast(col, reversed)
        };
        try_par_for_each_range_dyn(ncol, 64, parallelize, &|start, end| {
            for j in start..end {
                check_col(j)?;
            }
            Ok(())
        })
    } else {
        let n_inner_tiles = n_inner.div_ceil(VALIDATE_HALF_P_TILE_COLS);
        let total_tiles = n_outer.saturating_mul(n_inner_tiles);
        let check_tile = |tile_id: usize| -> Result<()> {
            let o = tile_id / n_inner_tiles;
            let col_start = (tile_id % n_inner_tiles) * VALIDATE_HALF_P_TILE_COLS;
            let w = (n_inner - col_start).min(VALIDATE_HALF_P_TILE_COLS);
            let base = o * n_half * n_inner + col_start;
            let row0 = &p_s[base..base + w];
            let mut any_slow = false;
            for &x in row0 {
                let v = x.to_f64();
                any_slow |= !((v >= 0.0) & (v < f64::INFINITY));
            }
            if !any_slow {
                let mut prev_row = row0;
                if !reversed {
                    for k in 1..n_half {
                        let cur_row = &p_s[base + k * n_inner..base + k * n_inner + w];
                        for (&cx, &px) in cur_row.iter().zip(prev_row.iter()) {
                            let c = cx.to_f64();
                            let p = px.to_f64();
                            any_slow |= !((c > p) & (c < f64::INFINITY));
                        }
                        if any_slow {
                            break;
                        }
                        prev_row = cur_row;
                    }
                } else {
                    for k in 1..n_half {
                        let cur_row = &p_s[base + k * n_inner..base + k * n_inner + w];
                        for (&cx, &px) in cur_row.iter().zip(prev_row.iter()) {
                            let c = cx.to_f64();
                            let p = px.to_f64();
                            any_slow |= !((c >= 0.0) & (c < p));
                        }
                        if any_slow {
                            break;
                        }
                        prev_row = cur_row;
                    }
                }
            }
            if any_slow {
                return validate_tile_slow(p_s, base, n_half, n_inner, w, reversed);
            }
            Ok(())
        };
        try_par_for_each_range_dyn(total_tiles, 1, parallelize, &|start, end| {
            for tile_id in start..end {
                check_tile(tile_id)?;
            }
            Ok(())
        })
    }
}

#[derive(Clone, Copy)]
enum ColCoordView<'a> {
    Hybrid {
        ak: &'a [f64],
        bk: &'a [f64],
        ps: &'a [f64],
        nlev: usize,
        reversed: bool,
        has_zero_top: bool,
        n_pure_p: usize,
        prefix_lnpr: &'a [f64],
        prefix_alph: &'a [f64],
    },
    Fixed1D {
        p_lo: &'a [f64],
        p_hi: &'a [f64],
        reversed: bool,
        is_full: bool,
    },
    ChunkedHalf {
        p_src: ChunkedHalfSource<'a>,
        nlev: usize,
        reversed: bool,
    },
}

impl<'a> ColCoordView<'a> {
    fn from_coord(
        coord: &'a ColCoordKind,
        p_1d: &'a [f64],
        p_nd: Option<FloatSlice<'a>>,
        p_is_1d: bool,
        nlev: usize,
    ) -> Result<Self> {
        Ok(match coord {
            ColCoordKind::Hybrid { hydro } => Self::Hybrid {
                ak: hydro.ak(),
                bk: hydro.bk(),
                ps: hydro.ps(),
                nlev,
                reversed: hydro.is_reversed(),
                has_zero_top: hydro.has_zero_top(),
                n_pure_p: hydro.n_pure_pressure(),
                prefix_lnpr: hydro.prefix_tables().1,
                prefix_alph: hydro.prefix_tables().2,
            },
            ColCoordKind::HalfPressures1D {
                p_lo,
                p_hi,
                reversed,
                ..
            } => Self::Fixed1D {
                p_lo,
                p_hi,
                reversed: *reversed,
                is_full: false,
            },
            ColCoordKind::FullPressures1D {
                p_lo,
                p_hi,
                reversed,
                ..
            } => Self::Fixed1D {
                p_lo,
                p_hi,
                reversed: *reversed,
                is_full: true,
            },
            ColCoordKind::HalfPressuresChunked { reversed, .. } => Self::ChunkedHalf {
                p_src: ChunkedHalfSource::from_parts(p_1d, p_nd, p_is_1d)?,
                nlev,
                reversed: *reversed,
            },
            ColCoordKind::FullPressuresChunked { .. } => {
                return Err(FullposError::InvalidArgument(
                    "FullPressuresChunked is handled by the seam kernel".to_string(),
                ));
            }
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn eval_layer_at_col(
        self,
        bounds: TileBounds<'_>,
        lj: usize,
        k_glob: usize,
        lk: usize,
        col: usize,
        p_col: &[f64],
        need_hydro: bool,
        top_pressure: f64,
    ) -> LayerEval {
        match self {
            Self::Hybrid {
                ak,
                bk,
                ps,
                nlev,
                reversed,
                has_zero_top,
                n_pure_p,
                prefix_lnpr,
                prefix_alph,
            } => {
                let ps_j = ps[col];
                let p0 = ak[k_glob] + bk[k_glob] * ps_j;
                let p1 = ak[k_glob + 1] + bk[k_glob + 1] * ps_j;
                let (lo, hi) = if !reversed { (p0, p1) } else { (p1, p0) };
                let (top_idx, bot_idx) = if !reversed { (0, nlev) } else { (nlev, 0) };
                let top = ak[top_idx] + bk[top_idx] * ps_j;
                let bot = ak[bot_idx] + bk[bot_idx] * ps_j;
                let (lp, al) = if !need_hydro {
                    (0.0, 0.0)
                } else if !reversed && k_glob < n_pure_p {
                    (prefix_lnpr[k_glob], prefix_alph[k_glob])
                } else {
                    let is_top = if !reversed {
                        k_glob == 0
                    } else {
                        k_glob == nlev - 1
                    };
                    eval_gphpre_layer_fast(lo, hi, is_top, has_zero_top, top_pressure)
                };
                let w = bounds.weight(lj, lo, hi, top, bot, false, false);
                LayerEval {
                    w,
                    p_valid: true,
                    hydro_valid: true,
                    lnpr: lp,
                    alph: al,
                    p_mid: 0.5 * (lo + hi),
                }
            }
            Self::Fixed1D {
                p_lo,
                p_hi,
                reversed,
                is_full,
            } => {
                let nlev = p_lo.len();
                let lo = p_lo[k_glob];
                let hi = p_hi[k_glob];
                let top = if !reversed { p_lo[0] } else { p_lo[nlev - 1] };
                let bot = if !reversed { p_hi[nlev - 1] } else { p_hi[0] };
                let bottom_k = if !reversed { nlev - 1 } else { 0 };
                let is_bottom = k_glob == bottom_k;
                let is_top = if !reversed {
                    k_glob == 0
                } else {
                    k_glob == nlev - 1
                };
                let ps_j = bounds.ps.map(|s| s[lj]);
                let w = bounds.weight(lj, lo, hi, top, bot, is_full, is_bottom);
                let (hydro_valid, lp, al) = if !need_hydro {
                    (false, 0.0, 0.0)
                } else {
                    let eff_hi = if is_full && is_bottom {
                        ps_j.map_or(hi, |p_s| fmax_fast(hi, p_s))
                    } else {
                        hi
                    };
                    eval_pressure_hydro(lo, eff_hi, ps_j, is_top, top_pressure)
                };
                LayerEval {
                    w,
                    p_valid: true,
                    hydro_valid,
                    lnpr: lp,
                    alph: al,
                    p_mid: fixed_1d_p_mid(lo, hi, is_top, top_pressure, bounds),
                }
            }
            Self::ChunkedHalf {
                p_src,
                nlev,
                reversed,
            } => {
                let (a, b) = match p_src {
                    ChunkedHalfSource::P1d(p_1d) => (p_1d[lk], p_1d[lk + 1]),
                    ChunkedHalfSource::PNd(_) => (p_col[lk], p_col[lk + 1]),
                };
                if !a.is_finite() || !b.is_finite() {
                    return LayerEval {
                        w: None,
                        p_valid: false,
                        hydro_valid: false,
                        lnpr: 0.0,
                        alph: 0.0,
                        p_mid: f64::NAN,
                    };
                }
                let (lo, hi) = if !reversed { (a, b) } else { (b, a) };
                let w = bounds.weight(lj, lo, hi, 0.0, f64::INFINITY, false, false);
                let (hydro_valid, lp, al) = if !need_hydro {
                    (false, 0.0, 0.0)
                } else {
                    let is_top = if !reversed {
                        k_glob == 0
                    } else {
                        k_glob == nlev - 1
                    };
                    eval_pressure_hydro(lo, hi, bounds.ps.map(|s| s[lj]), is_top, top_pressure)
                };
                LayerEval {
                    w,
                    p_valid: true,
                    hydro_valid,
                    lnpr: lp,
                    alph: al,
                    p_mid: 0.5 * (lo + hi),
                }
            }
        }
    }
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn eval_tile_level(
    cview: ColCoordView<'_>,
    bounds: TileBounds<'_>,
    k_glob: usize,
    lk: usize,
    chunk_levels: usize,
    o: usize,
    col_start: usize,
    tile_cols: usize,
    n_inner: usize,
    need_hydro: bool,
    need_mid: bool,
    top_pressure: f64,
    scratch: &mut TileScratch,
) -> EvalTileFlags {
    scratch.w.resize(tile_cols, 0.0);
    if bounds.has_bounds {
        scratch.bound_err.resize(tile_cols, 0);
    }
    if need_mid {
        scratch.p_mid.resize(tile_cols, f64::NAN);
    }
    if need_hydro {
        scratch.lnpr.resize(tile_cols, 0.0);
        scratch.alph.resize(tile_cols, 0.0);
        scratch.hydro_valid.resize(tile_cols, 1);
    }
    let mut any_err = false;
    let mut all_p_valid = true;
    let mut all_w_pos = true;
    match cview {
        ColCoordView::Hybrid {
            ak,
            bk,
            ps,
            nlev,
            reversed,
            has_zero_top,
            n_pure_p,
            prefix_lnpr,
            prefix_alph,
        } => {
            if need_hydro {
                scratch.hydro_valid[..tile_cols].fill(1);
            }
            let (top_idx, bot_idx) = if !reversed { (0, nlev) } else { (nlev, 0) };
            let a_top = ak[top_idx];
            let b_top = bk[top_idx];
            let a_bot = ak[bot_idx];
            let b_bot = bk[bot_idx];
            let ps_row = &ps[o * n_inner + col_start..o * n_inner + col_start + tile_cols];
            if !reversed && k_glob < n_pure_p {
                let lo = ak[k_glob];
                let hi = ak[k_glob + 1];
                if need_mid {
                    scratch.p_mid[..tile_cols].fill(0.5 * (lo + hi));
                }
                if need_hydro {
                    scratch.lnpr[..tile_cols].fill(prefix_lnpr[k_glob]);
                    scratch.alph[..tile_cols].fill(prefix_alph[k_glob]);
                }
                if !bounds.has_bounds {
                    let w = hi - lo;
                    scratch.w[..tile_cols].fill(w);
                    all_w_pos = w > 0.0;
                } else {
                    for lj in 0..tile_cols {
                        let ps_j = ps_row[lj];
                        if let Some(w) = bounds.weight(
                            lj,
                            lo,
                            hi,
                            a_top + b_top * ps_j,
                            a_bot + b_bot * ps_j,
                            false,
                            false,
                        ) {
                            scratch.w[lj] = w;
                            all_w_pos &= w > 0.0;
                        } else {
                            if !any_err {
                                scratch.bound_err[..tile_cols].fill(0);
                                any_err = true;
                            }
                            scratch.w[lj] = 0.0;
                            scratch.bound_err[lj] = 1;
                            all_w_pos = false;
                        }
                    }
                }
            } else {
                let a0 = ak[k_glob];
                let b0 = bk[k_glob];
                let a1 = ak[k_glob + 1];
                let b1 = bk[k_glob + 1];
                let is_top = if !reversed {
                    k_glob == 0
                } else {
                    k_glob == nlev - 1
                };
                for lj in 0..tile_cols {
                    let ps_j = ps_row[lj];
                    let p0 = a0 + b0 * ps_j;
                    let p1 = a1 + b1 * ps_j;
                    let (lo, hi) = if !reversed { (p0, p1) } else { (p1, p0) };
                    if need_mid {
                        scratch.p_mid[lj] = 0.5 * (lo + hi);
                    }
                    if need_hydro {
                        let (lnpr, alph) =
                            eval_gphpre_layer_fast(lo, hi, is_top, has_zero_top, top_pressure);
                        scratch.lnpr[lj] = lnpr;
                        scratch.alph[lj] = alph;
                    }
                    if !bounds.has_bounds {
                        let w = hi - lo;
                        scratch.w[lj] = w;
                        all_w_pos &= w > 0.0;
                    } else if let Some(w) = bounds.weight(
                        lj,
                        lo,
                        hi,
                        a_top + b_top * ps_j,
                        a_bot + b_bot * ps_j,
                        false,
                        false,
                    ) {
                        scratch.w[lj] = w;
                        all_w_pos &= w > 0.0;
                    } else {
                        if !any_err {
                            scratch.bound_err[..tile_cols].fill(0);
                            any_err = true;
                        }
                        scratch.w[lj] = 0.0;
                        scratch.bound_err[lj] = 1;
                        all_w_pos = false;
                    }
                }
            }
        }
        ColCoordView::Fixed1D {
            p_lo,
            p_hi,
            reversed,
            is_full,
        } => {
            let nlev = p_lo.len();
            let lo = p_lo[k_glob];
            let hi = p_hi[k_glob];
            let col_top = if !reversed { p_lo[0] } else { p_lo[nlev - 1] };
            let col_bot = if !reversed { p_hi[nlev - 1] } else { p_hi[0] };
            let bottom_k = if !reversed { nlev - 1 } else { 0 };
            let is_bottom = k_glob == bottom_k;
            let is_top = if !reversed {
                k_glob == 0
            } else {
                k_glob == nlev - 1
            };
            if need_mid {
                scratch.p_mid[..tile_cols].fill(fixed_1d_p_mid(
                    lo,
                    hi,
                    is_top,
                    top_pressure,
                    bounds,
                ));
            }
            if need_hydro {
                if let Some(ps_s) = bounds.ps {
                    for (lj, &p_s) in ps_s.iter().enumerate().take(tile_cols) {
                        let eff_hi = if is_full && is_bottom {
                            fmax_fast(hi, p_s)
                        } else {
                            hi
                        };
                        let (hv, lp, al) =
                            eval_pressure_hydro(lo, eff_hi, Some(p_s), is_top, top_pressure);
                        scratch.hydro_valid[lj] = u8::from(hv);
                        scratch.lnpr[lj] = lp;
                        scratch.alph[lj] = al;
                    }
                } else {
                    let (lnpr, alph) =
                        eval_gphpre_layer_fast(lo, hi, is_top, lo <= top_pressure, top_pressure);
                    scratch.hydro_valid[..tile_cols].fill(1);
                    scratch.lnpr[..tile_cols].fill(lnpr);
                    scratch.alph[..tile_cols].fill(alph);
                }
            }
            if !bounds.has_bounds {
                let w = hi - lo;
                scratch.w[..tile_cols].fill(w);
                all_w_pos = w > 0.0;
            } else {
                for lj in 0..tile_cols {
                    if let Some(w) = bounds.weight(lj, lo, hi, col_top, col_bot, is_full, is_bottom)
                    {
                        scratch.w[lj] = w;
                        all_w_pos &= w > 0.0;
                    } else {
                        if !any_err {
                            scratch.bound_err[..tile_cols].fill(0);
                            any_err = true;
                        }
                        scratch.w[lj] = 0.0;
                        scratch.bound_err[lj] = 1;
                        all_w_pos = false;
                    }
                }
            }
        }
        ColCoordView::ChunkedHalf {
            p_src,
            nlev,
            reversed,
        } => {
            let is_top = if !reversed {
                k_glob == 0
            } else {
                k_glob == nlev - 1
            };
            match p_src {
                ChunkedHalfSource::P1d(p_1d) => {
                    let a = p_1d[lk];
                    let b = p_1d[lk + 1];
                    if !a.is_finite() || !b.is_finite() {
                        scratch.p_valid.resize(tile_cols, 0);
                        scratch.p_valid[..tile_cols].fill(0);
                        scratch.w[..tile_cols].fill(0.0);
                        if need_mid {
                            scratch.p_mid[..tile_cols].fill(f64::NAN);
                        }
                        if need_hydro {
                            scratch.hydro_valid[..tile_cols].fill(0);
                        }
                        all_p_valid = false;
                        all_w_pos = false;
                    } else {
                        let (lo, hi) = if !reversed { (a, b) } else { (b, a) };
                        if need_mid {
                            scratch.p_mid[..tile_cols].fill(0.5 * (lo + hi));
                        }
                        if need_hydro {
                            if let Some(ps_s) = bounds.ps {
                                for (lj, &p_s) in ps_s.iter().enumerate().take(tile_cols) {
                                    let (hv, lp, al) = eval_pressure_hydro(
                                        lo,
                                        hi,
                                        Some(p_s),
                                        is_top,
                                        top_pressure,
                                    );
                                    scratch.hydro_valid[lj] = u8::from(hv);
                                    scratch.lnpr[lj] = lp;
                                    scratch.alph[lj] = al;
                                }
                            } else {
                                let (lnpr, alph) = eval_gphpre_layer_fast(
                                    lo,
                                    hi,
                                    is_top || lo <= 1.0e-12,
                                    lo <= top_pressure,
                                    top_pressure,
                                );
                                scratch.hydro_valid[..tile_cols].fill(1);
                                scratch.lnpr[..tile_cols].fill(lnpr);
                                scratch.alph[..tile_cols].fill(alph);
                            }
                        }
                        if !bounds.has_bounds {
                            let w = hi - lo;
                            scratch.w[..tile_cols].fill(w);
                            all_w_pos = w > 0.0;
                        } else {
                            for lj in 0..tile_cols {
                                if let Some(w) =
                                    bounds.weight(lj, lo, hi, 0.0, f64::INFINITY, false, false)
                                {
                                    scratch.w[lj] = w;
                                    all_w_pos &= w > 0.0;
                                } else {
                                    if !any_err {
                                        scratch.bound_err[..tile_cols].fill(0);
                                        any_err = true;
                                    }
                                    scratch.w[lj] = 0.0;
                                    scratch.bound_err[lj] = 1;
                                    all_w_pos = false;
                                }
                            }
                        }
                    }
                }
                ChunkedHalfSource::PNd(p_s) => {
                    let p_base = o * (chunk_levels + 1) * n_inner + col_start;
                    let p0_row =
                        p_s.read_slice_f64(p_base + lk * n_inner, tile_cols, &mut scratch.p0);
                    let p1_row =
                        p_s.read_slice_f64(p_base + (lk + 1) * n_inner, tile_cols, &mut scratch.p1);
                    for lj in 0..tile_cols {
                        let a = p0_row[lj];
                        let b = p1_row[lj];
                        if !a.is_finite() || !b.is_finite() {
                            if all_p_valid {
                                scratch.p_valid.resize(tile_cols, 1);
                                scratch.p_valid[..tile_cols].fill(1);
                                all_p_valid = false;
                            }
                            scratch.p_valid[lj] = 0;
                            scratch.w[lj] = 0.0;
                            if need_mid {
                                scratch.p_mid[lj] = f64::NAN;
                            }
                            if need_hydro {
                                scratch.hydro_valid[lj] = 0;
                            }
                            all_w_pos = false;
                            continue;
                        }
                        let (lo, hi) = if !reversed { (a, b) } else { (b, a) };
                        if need_mid {
                            scratch.p_mid[lj] = 0.5 * (lo + hi);
                        }
                        if need_hydro {
                            let (hv, lp, al) = eval_pressure_hydro(
                                lo,
                                hi,
                                bounds.ps.map(|s| s[lj]),
                                is_top,
                                top_pressure,
                            );
                            scratch.hydro_valid[lj] = u8::from(hv);
                            scratch.lnpr[lj] = lp;
                            scratch.alph[lj] = al;
                        }
                        if !bounds.has_bounds {
                            let w = hi - lo;
                            scratch.w[lj] = w;
                            all_w_pos &= w > 0.0;
                        } else if let Some(w) =
                            bounds.weight(lj, lo, hi, 0.0, f64::INFINITY, false, false)
                        {
                            scratch.w[lj] = w;
                            all_w_pos &= w > 0.0;
                        } else {
                            if !any_err {
                                scratch.bound_err[..tile_cols].fill(0);
                                any_err = true;
                            }
                            scratch.w[lj] = 0.0;
                            scratch.bound_err[lj] = 1;
                            all_w_pos = false;
                        }
                    }
                }
            }
        }
    }
    EvalTileFlags {
        any_err,
        all_p_valid,
        all_w_pos,
    }
}

struct ScalarTileCtx<'a> {
    k_start: usize,
    chunk_levels: usize,
    n_inner: usize,
    skipna: bool,
    values_chunk: FloatSlice<'a>,
    p_nd_chunk: Option<FloatSlice<'a>>,
    cview: ColCoordView<'a>,
    p_top: &'a StoredBound,
    p_bottom: &'a StoredBound,
    ps_opt: Option<&'a [f64]>,
}

#[inline(never)]
fn run_scalar_tile_1d(
    scratch: &mut TileScratch,
    (col_start, tile): (usize, ColumnTile<'_>),
    ctx: &ScalarTileCtx<'_>,
) -> Result<()> {
    let tile_cols = tile.acc0.len();
    let bounds = TileBounds::slice(ctx.p_top, ctx.p_bottom, ctx.ps_opt, col_start, tile_cols);
    match ctx.cview {
        ColCoordView::Fixed1D {
            p_lo,
            p_hi,
            reversed,
            is_full,
        } if !bounds.has_bounds => {
            scratch.w.resize(ctx.chunk_levels, 0.0);
            let mut all_w_pos = true;
            for lk in 0..ctx.chunk_levels {
                let k_glob = ctx.k_start + lk;
                let w = p_hi[k_glob] - p_lo[k_glob];
                scratch.w[lk] = w;
                all_w_pos &= w > 0.0;
            }
            let w_levels = &scratch.w[..ctx.chunk_levels];
            let _ = (reversed, is_full);
            for lj in 0..tile_cols {
                if !ctx.skipna && tile.nan0[lj] != 0 {
                    continue;
                }
                let j = col_start + lj;
                let v_col = ctx.values_chunk.read_slice_f64(
                    j * ctx.chunk_levels,
                    ctx.chunk_levels,
                    &mut scratch.v0,
                );
                if all_w_pos {
                    let mut acc = tile.acc0[lj];
                    for lk in 0..ctx.chunk_levels {
                        acc += v_col[lk] * w_levels[lk];
                    }
                    if acc.is_finite() {
                        tile.acc0[lj] = acc;
                        tile.any0[lj] = 1;
                        tile.col_flags[lj] |= COL_FLAG_ANY_VALID_P | COL_FLAG_ANY_W;
                        continue;
                    }
                }
                tile.col_flags[lj] |= COL_FLAG_ANY_VALID_P;
                for lk in 0..ctx.chunk_levels {
                    let w = w_levels[lk];
                    if w > 0.0 {
                        tile.col_flags[lj] |= COL_FLAG_ANY_W;
                    }
                    if !step_scalar_layer(
                        v_col[lk],
                        w,
                        ctx.skipna,
                        &mut tile.acc0[lj],
                        &mut tile.any0[lj],
                        &mut tile.nan0[lj],
                    ) {
                        break;
                    }
                }
            }
        }
        ColCoordView::Hybrid {
            ak,
            bk,
            ps,
            nlev,
            reversed,
            ..
        } => {
            let (top_idx, bot_idx) = if !reversed { (0, nlev) } else { (nlev, 0) };
            let a_top = ak[top_idx];
            let b_top = bk[top_idx];
            let a_bot = ak[bot_idx];
            let b_bot = bk[bot_idx];
            for lj in 0..tile_cols {
                if !ctx.skipna && tile.nan0[lj] != 0 {
                    continue;
                }
                let j = col_start + lj;
                let ps_j = ps[j];
                let v_col = ctx.values_chunk.read_slice_f64(
                    j * ctx.chunk_levels,
                    ctx.chunk_levels,
                    &mut scratch.v0,
                );
                if !bounds.has_bounds && !reversed {
                    let mut acc = tile.acc0[lj];
                    let mut all_w_pos = true;
                    for lk in 0..ctx.chunk_levels {
                        let k_glob = ctx.k_start + lk;
                        let p0 = ak[k_glob] + bk[k_glob] * ps_j;
                        let p1 = ak[k_glob + 1] + bk[k_glob + 1] * ps_j;
                        let w = p1 - p0;
                        all_w_pos &= w > 0.0;
                        acc += v_col[lk] * w;
                    }
                    if all_w_pos && acc.is_finite() {
                        tile.acc0[lj] = acc;
                        tile.any0[lj] = 1;
                        tile.col_flags[lj] |= COL_FLAG_ANY_VALID_P | COL_FLAG_ANY_W;
                        continue;
                    }
                }
                tile.col_flags[lj] |= COL_FLAG_ANY_VALID_P;
                let mut et = a_top + b_top * ps_j;
                let mut eb = a_bot + b_bot * ps_j;
                if bounds.has_bounds {
                    if let Some(pt) = bounds.p_top.get(lj) {
                        if !pt.is_finite() {
                            tile.nan0[lj] = 1;
                            continue;
                        }
                        et = fmax_fast(et, pt);
                    }
                    if let Some(ps_s) = bounds.ps {
                        eb = fmin_fast(eb, ps_s[lj]);
                    }
                    if let Some(pb) = bounds.p_bottom.get(lj) {
                        if !pb.is_finite() {
                            tile.nan0[lj] = 1;
                            continue;
                        }
                        eb = fmin_fast(eb, pb);
                    }
                }
                for lk in 0..ctx.chunk_levels {
                    let k_glob = ctx.k_start + lk;
                    let p0 = ak[k_glob] + bk[k_glob] * ps_j;
                    let p1 = ak[k_glob + 1] + bk[k_glob + 1] * ps_j;
                    let (lo, hi) = if !reversed { (p0, p1) } else { (p1, p0) };
                    let w = if !bounds.has_bounds {
                        hi - lo
                    } else {
                        layer_overlap(lo, hi, et, eb)
                    };
                    if w > 0.0 {
                        tile.col_flags[lj] |= COL_FLAG_ANY_W;
                    }
                    if !step_scalar_layer(
                        v_col[lk],
                        w,
                        ctx.skipna,
                        &mut tile.acc0[lj],
                        &mut tile.any0[lj],
                        &mut tile.nan0[lj],
                    ) {
                        break;
                    }
                }
            }
        }
        _ => {
            let p_nd_chunk = if matches!(
                ctx.cview,
                ColCoordView::ChunkedHalf {
                    p_src: ChunkedHalfSource::PNd(_),
                    ..
                }
            ) {
                Some(ctx.p_nd_chunk.ok_or_else(|| {
                    FullposError::InvalidArgument(
                        "p_col required for ND chunked half-pressure".to_string(),
                    )
                })?)
            } else {
                None
            };
            for lj in 0..tile_cols {
                if !ctx.skipna && tile.nan0[lj] != 0 {
                    continue;
                }
                let j = col_start + lj;
                let v_col = ctx.values_chunk.read_slice_f64(
                    j * ctx.chunk_levels,
                    ctx.chunk_levels,
                    &mut scratch.v0,
                );
                let p_col: &[f64] = p_nd_chunk.map_or(&[], |s| {
                    s.read_slice_f64(
                        j * (ctx.chunk_levels + 1),
                        ctx.chunk_levels + 1,
                        &mut scratch.p0,
                    )
                });
                for lk in 0..ctx.chunk_levels {
                    let k_glob = ctx.k_start + lk;
                    let ev = ctx
                        .cview
                        .eval_layer_at_col(bounds, lj, k_glob, lk, j, p_col, false, 0.0);
                    if !ev.p_valid {
                        if !ctx.skipna {
                            tile.nan0[lj] = 1;
                            break;
                        }
                        continue;
                    }
                    tile.col_flags[lj] |= COL_FLAG_ANY_VALID_P;
                    let Some(w) = ev.w else {
                        tile.nan0[lj] = 1;
                        break;
                    };
                    if w > 0.0 {
                        tile.col_flags[lj] |= COL_FLAG_ANY_W;
                    }
                    if !step_scalar_layer(
                        v_col[lk],
                        w,
                        ctx.skipna,
                        &mut tile.acc0[lj],
                        &mut tile.any0[lj],
                        &mut tile.nan0[lj],
                    ) {
                        break;
                    }
                }
            }
        }
    }
    Ok(())
}

#[inline(never)]
fn run_scalar_tile_strided(
    scratch: &mut TileScratch,
    (o, col_start, tile): (usize, usize, ColumnTile<'_>),
    ctx: &ScalarTileCtx<'_>,
) {
    let tile_cols = tile.acc0.len();
    let bounds = TileBounds::slice(
        ctx.p_top,
        ctx.p_bottom,
        ctx.ps_opt,
        o * ctx.n_inner + col_start,
        tile_cols,
    );
    let base = o * ctx.chunk_levels * ctx.n_inner + col_start;
    scratch.old_acc.resize(tile_cols, 0.0);
    let mut any_prior_nan = !ctx.skipna && tile.nan0.iter().any(|&n| n != 0);
    let mut fast_set_flags = false;

    for lk in 0..ctx.chunk_levels {
        let k_glob = ctx.k_start + lk;
        let row_off = base + lk * ctx.n_inner;
        let ev_flags = eval_tile_level(
            ctx.cview,
            bounds,
            k_glob,
            lk,
            ctx.chunk_levels,
            o,
            col_start,
            tile_cols,
            ctx.n_inner,
            false,
            false,
            0.0,
            scratch,
        );
        let v_row = ctx
            .values_chunk
            .read_slice_f64(row_off, tile_cols, &mut scratch.v0);
        let w_row = &scratch.w[..tile_cols];
        if !any_prior_nan && ev_flags.all_p_valid && ev_flags.all_w_pos && !ev_flags.any_err {
            scratch.old_acc[..tile_cols].copy_from_slice(tile.acc0);
            for lj in 0..tile_cols {
                tile.acc0[lj] += v_row[lj] * w_row[lj];
            }
            let mut all_finite = true;
            for lj in 0..tile_cols {
                all_finite &= tile.acc0[lj].is_finite();
            }
            if all_finite {
                fast_set_flags = true;
                continue;
            }
            tile.acc0.copy_from_slice(&scratch.old_acc[..tile_cols]);
        }

        for lj in 0..tile_cols {
            if !ctx.skipna && tile.nan0[lj] != 0 {
                continue;
            }
            if !ev_flags.all_p_valid && scratch.p_valid[lj] == 0 {
                if !ctx.skipna {
                    tile.nan0[lj] = 1;
                    any_prior_nan = true;
                }
                continue;
            }
            tile.col_flags[lj] |= COL_FLAG_ANY_VALID_P;
            if ev_flags.any_err && scratch.bound_err[lj] != 0 {
                tile.nan0[lj] = 1;
                if !ctx.skipna {
                    any_prior_nan = true;
                }
                continue;
            }
            let w = w_row[lj];
            if w > 0.0 {
                tile.col_flags[lj] |= COL_FLAG_ANY_W;
            }
            if !step_scalar_layer(
                v_row[lj],
                w,
                ctx.skipna,
                &mut tile.acc0[lj],
                &mut tile.any0[lj],
                &mut tile.nan0[lj],
            ) {
                any_prior_nan = true;
            }
        }
    }

    if fast_set_flags {
        tile.any0.fill(1);
        for cf in tile.col_flags.iter_mut() {
            *cf |= COL_FLAG_ANY_VALID_P | COL_FLAG_ANY_W;
        }
    }
}

struct SeamTileCtx<'a> {
    chunk_levels: usize,
    n_inner: usize,
    direction: StreamDirection,
    skipna: bool,
    p_is_1d: bool,
    values_chunk: FloatSlice<'a>,
    p_chunk: FloatSlice<'a>,
    p1d_slice: &'a [f64],
    p_top: &'a StoredBound,
    p_bottom: &'a StoredBound,
    ps_opt: Option<&'a [f64]>,
}

#[inline(never)]
fn run_seam_scalar_tile_1d(
    scratch: &mut TileScratch,
    (col_start, tile): (usize, SeamScalarTile<'_>),
    ctx: &SeamTileCtx<'_>,
) {
    let tile_cols = tile.acc0.len();
    let bounds = TileBounds::slice(ctx.p_top, ctx.p_bottom, ctx.ps_opt, col_start, tile_cols);
    for lj in 0..tile_cols {
        let j = col_start + lj;
        let off = j * ctx.chunk_levels;
        let v_col = ctx
            .values_chunk
            .read_slice_f64(off, ctx.chunk_levels, &mut scratch.v0);
        let p_col = if ctx.p_is_1d {
            ctx.p1d_slice
        } else {
            ctx.p_chunk
                .read_slice_f64(off, ctx.chunk_levels, &mut scratch.p0)
        };
        let mut col_st = tile.col_state[lj];
        let mut p_prev = tile.p_prev[lj];
        let mut p_curr = tile.p_curr[lj];
        let mut v_curr = tile.v_curr[lj];
        let mut a0 = tile.acc0[lj];
        let mut y0 = tile.any0[lj];
        let mut n0 = tile.nan0[lj];
        let mut cf = tile.col_flags[lj];

        for step_i in 0..ctx.chunk_levels {
            let lk = match ctx.direction {
                StreamDirection::TopDown => step_i,
                StreamDirection::BottomUp => ctx.chunk_levels - 1 - step_i,
            };
            step_full_pressure_col(
                p_col[lk],
                v_col[lk],
                &mut p_prev,
                &mut p_curr,
                &mut v_curr,
                &mut col_st,
                bounds,
                lj,
                ctx.skipna,
                &mut a0,
                &mut y0,
                &mut n0,
                &mut cf,
            );
        }
        tile.col_state[lj] = col_st;
        tile.p_prev[lj] = p_prev;
        tile.p_curr[lj] = p_curr;
        tile.v_curr[lj] = v_curr;
        tile.acc0[lj] = a0;
        tile.any0[lj] = y0;
        tile.nan0[lj] = n0;
        tile.col_flags[lj] = cf;
    }
}

#[inline(never)]
fn run_seam_scalar_tile_strided(
    scratch: &mut TileScratch,
    (o, col_start, tile): (usize, usize, SeamScalarTile<'_>),
    ctx: &SeamTileCtx<'_>,
) {
    let tile_cols = tile.acc0.len();
    let bounds = TileBounds::slice(
        ctx.p_top,
        ctx.p_bottom,
        ctx.ps_opt,
        o * ctx.n_inner + col_start,
        tile_cols,
    );
    let base = o * ctx.chunk_levels * ctx.n_inner + col_start;

    for step_i in 0..ctx.chunk_levels {
        let lk = match ctx.direction {
            StreamDirection::TopDown => step_i,
            StreamDirection::BottomUp => ctx.chunk_levels - 1 - step_i,
        };
        let row_off = base + lk * ctx.n_inner;
        let v_row = ctx
            .values_chunk
            .read_slice_f64(row_off, tile_cols, &mut scratch.v0);
        let p_row = if ctx.p_is_1d {
            None
        } else {
            Some(
                ctx.p_chunk
                    .read_slice_f64(row_off, tile_cols, &mut scratch.p0),
            )
        };
        let p_1d_val = if ctx.p_is_1d { ctx.p1d_slice[lk] } else { 0.0 };
        for lj in 0..tile_cols {
            let p_next = match p_row {
                Some(pr) => pr[lj],
                None => p_1d_val,
            };
            step_full_pressure_col(
                p_next,
                v_row[lj],
                &mut tile.p_prev[lj],
                &mut tile.p_curr[lj],
                &mut tile.v_curr[lj],
                &mut tile.col_state[lj],
                bounds,
                lj,
                ctx.skipna,
                &mut tile.acc0[lj],
                &mut tile.any0[lj],
                &mut tile.nan0[lj],
                &mut tile.col_flags[lj],
            );
        }
    }
}

struct IvtTileCtx<'a> {
    k_start: usize,
    chunk_levels: usize,
    n_inner: usize,
    skipna: bool,
    q_chunk: FloatSlice<'a>,
    u_chunk: FloatSlice<'a>,
    v_chunk: FloatSlice<'a>,
    p_nd_chunk: Option<FloatSlice<'a>>,
    cview: ColCoordView<'a>,
    p_top: &'a StoredBound,
    p_bottom: &'a StoredBound,
    ps_opt: Option<&'a [f64]>,
}

#[inline(never)]
fn run_ivt_tile_1d(
    scratch: &mut TileScratch,
    (col_start, mut tile): (usize, ColumnTile<'_>),
    ctx: &IvtTileCtx<'_>,
) -> Result<()> {
    let tile_cols = tile.acc0.len();
    let bounds = TileBounds::slice(ctx.p_top, ctx.p_bottom, ctx.ps_opt, col_start, tile_cols);
    let a1 = tile.acc1.as_deref_mut().ok_or_else(|| {
        FullposError::InvalidArgument("IVT requires acc1 tile buffer".to_string())
    })?;
    let y1 = tile.any1.as_deref_mut().ok_or_else(|| {
        FullposError::InvalidArgument("IVT requires any1 tile buffer".to_string())
    })?;
    let n1 = tile.nan1.as_deref_mut().ok_or_else(|| {
        FullposError::InvalidArgument("IVT requires nan1 tile buffer".to_string())
    })?;
    let p_nd_chunk = if matches!(
        ctx.cview,
        ColCoordView::ChunkedHalf {
            p_src: ChunkedHalfSource::PNd(_),
            ..
        }
    ) {
        Some(ctx.p_nd_chunk.ok_or_else(|| {
            FullposError::InvalidArgument("p_col required for ND chunked half-pressure".to_string())
        })?)
    } else {
        None
    };
    for lj in 0..tile_cols {
        if !ctx.skipna && (tile.nan0[lj] != 0 || n1[lj] != 0) {
            continue;
        }
        let j = col_start + lj;
        let off = j * ctx.chunk_levels;
        let q_col = ctx
            .q_chunk
            .read_slice_f64(off, ctx.chunk_levels, &mut scratch.v0);
        let u_col = ctx
            .u_chunk
            .read_slice_f64(off, ctx.chunk_levels, &mut scratch.v1);
        let v_col = ctx
            .v_chunk
            .read_slice_f64(off, ctx.chunk_levels, &mut scratch.v2);
        let p_col: &[f64] = p_nd_chunk.map_or(&[], |s| {
            s.read_slice_f64(
                j * (ctx.chunk_levels + 1),
                ctx.chunk_levels + 1,
                &mut scratch.p0,
            )
        });
        for lk in 0..ctx.chunk_levels {
            let k_glob = ctx.k_start + lk;
            let ev = ctx
                .cview
                .eval_layer_at_col(bounds, lj, k_glob, lk, j, p_col, false, 0.0);
            if !ev.p_valid {
                if !ctx.skipna {
                    tile.nan0[lj] = 1;
                    n1[lj] = 1;
                    break;
                }
                continue;
            }
            tile.col_flags[lj] |= COL_FLAG_ANY_VALID_P;
            let Some(w) = ev.w else {
                tile.nan0[lj] = 1;
                n1[lj] = 1;
                break;
            };
            if w > 0.0 {
                tile.col_flags[lj] |= COL_FLAG_ANY_W;
                if !ivt_step_col(
                    q_col[lk],
                    u_col[lk],
                    v_col[lk],
                    w,
                    ctx.skipna,
                    &mut tile.acc0[lj],
                    &mut tile.any0[lj],
                    &mut tile.nan0[lj],
                    &mut a1[lj],
                    &mut y1[lj],
                    &mut n1[lj],
                ) {
                    break;
                }
            }
        }
    }
    Ok(())
}

#[inline(never)]
fn run_ivt_tile_strided(
    scratch: &mut TileScratch,
    (o, col_start, mut tile): (usize, usize, ColumnTile<'_>),
    ctx: &IvtTileCtx<'_>,
) -> Result<()> {
    let tile_cols = tile.acc0.len();
    let bounds = TileBounds::slice(
        ctx.p_top,
        ctx.p_bottom,
        ctx.ps_opt,
        o * ctx.n_inner + col_start,
        tile_cols,
    );
    let base = o * ctx.chunk_levels * ctx.n_inner + col_start;
    let a1 = tile.acc1.as_deref_mut().ok_or_else(|| {
        FullposError::InvalidArgument("IVT requires acc1 tile buffer".to_string())
    })?;
    let y1 = tile.any1.as_deref_mut().ok_or_else(|| {
        FullposError::InvalidArgument("IVT requires any1 tile buffer".to_string())
    })?;
    let n1 = tile.nan1.as_deref_mut().ok_or_else(|| {
        FullposError::InvalidArgument("IVT requires nan1 tile buffer".to_string())
    })?;
    for lk in 0..ctx.chunk_levels {
        let k_glob = ctx.k_start + lk;
        let row_off = base + lk * ctx.n_inner;
        let ev_flags = eval_tile_level(
            ctx.cview,
            bounds,
            k_glob,
            lk,
            ctx.chunk_levels,
            o,
            col_start,
            tile_cols,
            ctx.n_inner,
            false,
            false,
            0.0,
            scratch,
        );
        let q_row = ctx
            .q_chunk
            .read_slice_f64(row_off, tile_cols, &mut scratch.v0);
        let u_row = ctx
            .u_chunk
            .read_slice_f64(row_off, tile_cols, &mut scratch.v1);
        let v_row = ctx
            .v_chunk
            .read_slice_f64(row_off, tile_cols, &mut scratch.v2);
        let w_row = &scratch.w[..tile_cols];
        for lj in 0..tile_cols {
            if !ctx.skipna && (tile.nan0[lj] != 0 || n1[lj] != 0) {
                continue;
            }
            if !ev_flags.all_p_valid && scratch.p_valid[lj] == 0 {
                if !ctx.skipna {
                    tile.nan0[lj] = 1;
                    n1[lj] = 1;
                }
                continue;
            }
            tile.col_flags[lj] |= COL_FLAG_ANY_VALID_P;
            if ev_flags.any_err && scratch.bound_err[lj] != 0 {
                tile.nan0[lj] = 1;
                n1[lj] = 1;
                continue;
            }
            let w = w_row[lj];
            if w > 0.0 {
                tile.col_flags[lj] |= COL_FLAG_ANY_W;
                ivt_step_col(
                    q_row[lj],
                    u_row[lj],
                    v_row[lj],
                    w,
                    ctx.skipna,
                    &mut tile.acc0[lj],
                    &mut tile.any0[lj],
                    &mut tile.nan0[lj],
                    &mut a1[lj],
                    &mut y1[lj],
                    &mut n1[lj],
                );
            }
        }
    }
    Ok(())
}

struct EnergyTileCtx<'a> {
    k_start: usize,
    chunk_levels: usize,
    n_inner: usize,
    reversed: bool,
    need_hydro: bool,
    has_q: bool,
    skipna: bool,
    top_pressure: f64,
    thermo: CustomThermo,
    t_chunk: FloatSlice<'a>,
    q_chunk: Option<FloatSlice<'a>>,
    phi_chunk: Option<FloatSlice<'a>>,
    u_chunk: Option<FloatSlice<'a>>,
    v_chunk: Option<FloatSlice<'a>>,
    p_nd_chunk: Option<FloatSlice<'a>>,
    cview: ColCoordView<'a>,
    p_top: &'a StoredBound,
    p_bottom: &'a StoredBound,
    ps_opt: Option<&'a [f64]>,
}

#[inline(never)]
fn run_energy_tile_1d(
    scratch: &mut TileScratch,
    (col_start, mut tile): (usize, ColumnTile<'_>),
    ctx: &EnergyTileCtx<'_>,
) -> Result<()> {
    let tile_cols = tile.acc0.len();
    let bounds = TileBounds::slice(ctx.p_top, ctx.p_bottom, ctx.ps_opt, col_start, tile_cols);
    let p_nd_chunk = if matches!(
        ctx.cview,
        ColCoordView::ChunkedHalf {
            p_src: ChunkedHalfSource::PNd(_),
            ..
        }
    ) {
        Some(ctx.p_nd_chunk.ok_or_else(|| {
            FullposError::InvalidArgument("p_col required for ND chunked half-pressure".to_string())
        })?)
    } else {
        None
    };
    let mut phi_half_buf = tile.phi_half.take();
    let mut last_t_buf = tile.last_t.take();
    for lj in 0..tile_cols {
        let j = col_start + lj;
        let off = j * ctx.chunk_levels;
        let t_col = ctx
            .t_chunk
            .read_slice_f64(off, ctx.chunk_levels, &mut scratch.v0);
        let q_col = ctx
            .q_chunk
            .map(|s| s.read_slice_f64(off, ctx.chunk_levels, &mut scratch.v1));
        let phi_col = ctx
            .phi_chunk
            .map(|s| s.read_slice_f64(off, ctx.chunk_levels, &mut scratch.v2));
        let u_col = ctx
            .u_chunk
            .map(|s| s.read_slice_f64(off, ctx.chunk_levels, &mut scratch.v3));
        let v_col = ctx
            .v_chunk
            .map(|s| s.read_slice_f64(off, ctx.chunk_levels, &mut scratch.v4));
        let p_col: &[f64] = p_nd_chunk.map_or(&[], |s| {
            s.read_slice_f64(
                j * (ctx.chunk_levels + 1),
                ctx.chunk_levels + 1,
                &mut scratch.p0,
            )
        });
        let mut phi_b = phi_half_buf.as_deref().map_or(0.0, |p| p[lj]);
        let mut last_t_slot = last_t_buf.as_deref_mut().map(|s| &mut s[lj]);

        for step_i in 0..ctx.chunk_levels {
            let lk = if !ctx.reversed {
                ctx.chunk_levels - 1 - step_i
            } else {
                step_i
            };
            let k_glob = ctx.k_start + lk;
            let ev = ctx.cview.eval_layer_at_col(
                bounds,
                lj,
                k_glob,
                lk,
                j,
                p_col,
                ctx.need_hydro,
                ctx.top_pressure,
            );
            let tk = t_col[lk];
            let qk = q_col.map_or(0.0, |qs| qs[lk]);
            let phi_explicit = phi_col.map(|pc| pc[lk]);
            let uv = match (u_col, v_col) {
                (Some(us), Some(vs)) => Some((us[lk], vs[lk])),
                _ => None,
            };
            energy_step_col(
                &mut tile,
                lj,
                ev,
                tk,
                qk,
                ctx.has_q,
                phi_explicit,
                uv,
                &mut phi_b,
                last_t_slot.as_deref_mut(),
                ctx.thermo,
                ctx.skipna,
            );
        }
        if let Some(ph) = phi_half_buf.as_deref_mut() {
            ph[lj] = phi_b;
        }
    }
    Ok(())
}

#[inline(never)]
fn run_energy_tile_strided(
    scratch: &mut TileScratch,
    (o, col_start, mut tile): (usize, usize, ColumnTile<'_>),
    ctx: &EnergyTileCtx<'_>,
) -> Result<()> {
    let tile_cols = tile.acc0.len();
    let bounds = TileBounds::slice(
        ctx.p_top,
        ctx.p_bottom,
        ctx.ps_opt,
        o * ctx.n_inner + col_start,
        tile_cols,
    );
    let base = o * ctx.chunk_levels * ctx.n_inner + col_start;
    let mut phi_half_buf = tile.phi_half.take();
    let mut last_t_buf = tile.last_t.take();
    if ctx.need_hydro && phi_half_buf.is_none() {
        return Err(FullposError::InvalidArgument(
            "ColumnEnergy hydrostatic mode requires phi_half buffer".to_string(),
        ));
    }
    let mut dummy_phi = 0.0_f64;
    let need_mid = ctx.need_hydro && ctx.skipna;

    for step_i in 0..ctx.chunk_levels {
        let lk = if !ctx.reversed {
            ctx.chunk_levels - 1 - step_i
        } else {
            step_i
        };
        let k_glob = ctx.k_start + lk;
        let row_off = base + lk * ctx.n_inner;
        let ev_flags = eval_tile_level(
            ctx.cview,
            bounds,
            k_glob,
            lk,
            ctx.chunk_levels,
            o,
            col_start,
            tile_cols,
            ctx.n_inner,
            ctx.need_hydro,
            need_mid,
            ctx.top_pressure,
            scratch,
        );
        let t_row = ctx
            .t_chunk
            .read_slice_f64(row_off, tile_cols, &mut scratch.v0);
        let q_row = ctx
            .q_chunk
            .map(|s| s.read_slice_f64(row_off, tile_cols, &mut scratch.v1));
        let phi_row = ctx
            .phi_chunk
            .map(|s| s.read_slice_f64(row_off, tile_cols, &mut scratch.v2));
        let u_row = ctx
            .u_chunk
            .map(|s| s.read_slice_f64(row_off, tile_cols, &mut scratch.v3));
        let v_row = ctx
            .v_chunk
            .map(|s| s.read_slice_f64(row_off, tile_cols, &mut scratch.v4));

        for lj in 0..tile_cols {
            let p_valid = ev_flags.all_p_valid || scratch.p_valid[lj] != 0;
            let w_opt = if !p_valid || (ev_flags.any_err && scratch.bound_err[lj] != 0) {
                None
            } else {
                Some(scratch.w[lj])
            };
            let (hydro_valid, lnpr, alph) = if ctx.need_hydro {
                (
                    scratch.hydro_valid[lj] != 0,
                    scratch.lnpr[lj],
                    scratch.alph[lj],
                )
            } else {
                (false, 0.0, 0.0)
            };
            let ev = LayerEval {
                w: w_opt,
                p_valid,
                hydro_valid,
                lnpr,
                alph,
                p_mid: if need_mid {
                    scratch.p_mid[lj]
                } else {
                    f64::NAN
                },
            };
            let tk = t_row[lj];
            let qk = q_row.map_or(0.0, |qs| qs[lj]);
            let phi_explicit = phi_row.map(|pc| pc[lj]);
            let uv = match (u_row, v_row) {
                (Some(us), Some(vs)) => Some((us[lj], vs[lj])),
                _ => None,
            };
            let phi_b_slot = match phi_half_buf.as_deref_mut() {
                Some(ph) => &mut ph[lj],
                None => &mut dummy_phi,
            };
            let last_t_slot = last_t_buf.as_deref_mut().map(|lt| &mut lt[lj]);
            energy_step_col(
                &mut tile,
                lj,
                ev,
                tk,
                qk,
                ctx.has_q,
                phi_explicit,
                uv,
                phi_b_slot,
                last_t_slot,
                ctx.thermo,
                ctx.skipna,
            );
        }
    }
    Ok(())
}

#[cold]
#[inline(never)]
fn neg_full_p_err(v: f64, k_glob: usize) -> FullposError {
    FullposError::InvalidArgument(format!(
        "p_full: pressure must be non-negative, got {v} at level {k_glob}"
    ))
}

#[cold]
#[inline(never)]
fn nonmono_full_p_err(k_glob: usize, prev: f64, v: f64) -> FullposError {
    FullposError::InvalidArgument(format!(
        "p_full: full-level pressures must be strictly monotonic (level {k_glob}: {prev} -> {v})"
    ))
}

#[inline]
fn validate_full_pressure_step(
    v: f64,
    k_glob: usize,
    st: &mut u8,
    dir: &mut u8,
    last_p: &mut f64,
) -> Result<()> {
    if !v.is_finite() {
        return Ok(());
    }
    if v < 0.0 {
        return Err(neg_full_p_err(v, k_glob));
    }
    if *st >= 1 {
        let prev = *last_p;
        if v == prev {
            return Err(nonmono_full_p_err(k_glob, prev, v));
        }
        let step_dir = if v > prev { 1_u8 } else { 2_u8 };
        if *dir != 0 && *dir != step_dir {
            return Err(nonmono_full_p_err(k_glob, prev, v));
        }
        *dir = step_dir;
        *st = 2;
    } else {
        *st = 1;
    }
    *last_p = v;
    Ok(())
}

fn validate_full_pressure_1d_seq(
    k_start: usize,
    chunk_levels: usize,
    direction: StreamDirection,
    p1d: &[f64],
    init_state: u8,
    init_dir: u8,
    init_last_p: f64,
) -> Result<(u8, u8, f64)> {
    let mut st = init_state;
    let mut dir = init_dir;
    let mut last_p = init_last_p;
    for step_i in 0..chunk_levels {
        let lk = match direction {
            StreamDirection::TopDown => step_i,
            StreamDirection::BottomUp => chunk_levels - 1 - step_i,
        };
        validate_full_pressure_step(p1d[lk], k_start + lk, &mut st, &mut dir, &mut last_p)?;
    }
    Ok((st, dir, last_p))
}

#[inline(always)]
fn validate_full_p_col_1d<T: FullposFloat>(
    src: &[T],
    off: usize,
    chunk_levels: usize,
    k_start: usize,
    top_down: bool,
    init_packed_state: u8,
    init_last_p: f64,
) -> Result<()> {
    let mut st = init_packed_state & 0x3;
    let mut dir = init_packed_state >> 2;
    let mut last_p = init_last_p;
    let col = &src[off..off + chunk_levels];
    if st >= 2 && dir != 0 {
        if top_down {
            if dir == 1 {
                for (lk, &x) in col.iter().enumerate() {
                    let v = x.to_f64();
                    if v > last_p {
                        if v.is_finite() {
                            last_p = v;
                        }
                    } else if !v.is_finite() {
                        continue;
                    } else if v < 0.0 {
                        return Err(neg_full_p_err(v, k_start + lk));
                    } else {
                        return Err(nonmono_full_p_err(k_start + lk, last_p, v));
                    }
                }
            } else {
                for (lk, &x) in col.iter().enumerate() {
                    let v = x.to_f64();
                    if v < last_p && v >= 0.0 {
                        last_p = v;
                    } else if !v.is_finite() {
                        continue;
                    } else if v < 0.0 {
                        return Err(neg_full_p_err(v, k_start + lk));
                    } else {
                        return Err(nonmono_full_p_err(k_start + lk, last_p, v));
                    }
                }
            }
        } else if dir == 1 {
            for (lk, &x) in col.iter().enumerate().rev() {
                let v = x.to_f64();
                if v > last_p {
                    if v.is_finite() {
                        last_p = v;
                    }
                } else if !v.is_finite() {
                    continue;
                } else if v < 0.0 {
                    return Err(neg_full_p_err(v, k_start + lk));
                } else {
                    return Err(nonmono_full_p_err(k_start + lk, last_p, v));
                }
            }
        } else {
            for (lk, &x) in col.iter().enumerate().rev() {
                let v = x.to_f64();
                if v < last_p && v >= 0.0 {
                    last_p = v;
                } else if !v.is_finite() {
                    continue;
                } else if v < 0.0 {
                    return Err(neg_full_p_err(v, k_start + lk));
                } else {
                    return Err(nonmono_full_p_err(k_start + lk, last_p, v));
                }
            }
        }
        return Ok(());
    }
    if top_down {
        for (lk, &x) in col.iter().enumerate() {
            validate_full_pressure_step(x.to_f64(), k_start + lk, &mut st, &mut dir, &mut last_p)?;
        }
    } else {
        for (lk, &x) in col.iter().enumerate().rev() {
            validate_full_pressure_step(x.to_f64(), k_start + lk, &mut st, &mut dir, &mut last_p)?;
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn validate_full_pressure_chunk(
    k_start: usize,
    chunk_levels: usize,
    direction: StreamDirection,
    p_chunk: FloatSlice<'_>,
    p1d_slice: &[f64],
    p_is_1d: bool,
    n_outer: usize,
    n_inner: usize,
    col_state: &[u8],
    p_curr: &[f64],
) -> Result<()> {
    let ncol = col_state.len();
    if ncol == 0 {
        return Ok(());
    }
    if p_is_1d {
        let packed0 = col_state[0];
        let st0 = packed0 & 0x3;
        let dir0 = packed0 >> 2;
        let init_last_p = if st0 >= 1 { p_curr[0] } else { f64::NAN };
        validate_full_pressure_1d_seq(
            k_start,
            chunk_levels,
            direction,
            p1d_slice,
            st0,
            dir0,
            init_last_p,
        )?;
        return Ok(());
    }

    let top_down = matches!(direction, StreamDirection::TopDown);
    let parallelize = should_parallelize(ncol.saturating_mul(chunk_levels));
    if n_inner == 1 {
        let chunk = balanced_chunk_size(ncol, 64, 4_096);
        match p_chunk {
            FloatSlice::F32(src) => {
                try_par_for_each_range_dyn(ncol, chunk, parallelize, &|s, e| {
                    for j in s..e {
                        let packed = col_state[j];
                        let init_last_p = if (packed & 0x3) >= 1 {
                            p_curr[j]
                        } else {
                            f64::NAN
                        };
                        validate_full_p_col_1d(
                            src,
                            j * chunk_levels,
                            chunk_levels,
                            k_start,
                            top_down,
                            packed,
                            init_last_p,
                        )?;
                    }
                    Ok(())
                })
            }
            FloatSlice::F64(src) => {
                try_par_for_each_range_dyn(ncol, chunk, parallelize, &|s, e| {
                    for j in s..e {
                        let packed = col_state[j];
                        let init_last_p = if (packed & 0x3) >= 1 {
                            p_curr[j]
                        } else {
                            f64::NAN
                        };
                        validate_full_p_col_1d(
                            src,
                            j * chunk_levels,
                            chunk_levels,
                            k_start,
                            top_down,
                            packed,
                            init_last_p,
                        )?;
                    }
                    Ok(())
                })
            }
        }
    } else {
        let n_inner_tiles = n_inner.div_ceil(VALIDATE_HALF_P_TILE_COLS);
        let total_tiles = n_outer.saturating_mul(n_inner_tiles);
        let tile_chunk = balanced_chunk_size(total_tiles, 1, 64);
        try_par_for_each_range_dyn(total_tiles, tile_chunk, parallelize, &|start, end| {
            let mut st_buf = [0_u8; VALIDATE_HALF_P_TILE_COLS];
            let mut dir_buf = [0_u8; VALIDATE_HALF_P_TILE_COLS];
            let mut lp_buf = [f64::NAN; VALIDATE_HALF_P_TILE_COLS];
            for tile_id in start..end {
                let o = tile_id / n_inner_tiles;
                let col_start = (tile_id % n_inner_tiles) * VALIDATE_HALF_P_TILE_COLS;
                let w = (n_inner - col_start).min(VALIDATE_HALF_P_TILE_COLS);
                let col_base = o * n_inner + col_start;
                for lj in 0..w {
                    let j = col_base + lj;
                    let packed = col_state[j];
                    let st = packed & 0x3;
                    st_buf[lj] = st;
                    dir_buf[lj] = packed >> 2;
                    lp_buf[lj] = if st >= 1 { p_curr[j] } else { f64::NAN };
                }
                let p_base = o * chunk_levels * n_inner + col_start;
                for step_i in 0..chunk_levels {
                    let lk = if top_down {
                        step_i
                    } else {
                        chunk_levels - 1 - step_i
                    };
                    let row_off = p_base + lk * n_inner;
                    let k_glob = k_start + lk;
                    for lj in 0..w {
                        let v = p_chunk.get_f64(row_off + lj);
                        validate_full_pressure_step(
                            v,
                            k_glob,
                            &mut st_buf[lj],
                            &mut dir_buf[lj],
                            &mut lp_buf[lj],
                        )?;
                    }
                }
            }
            Ok(())
        })
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn step_full_pressure_col(
    p_next: f64,
    v_next: f64,
    p_prev: &mut f64,
    p_curr: &mut f64,
    v_curr: &mut f64,
    col_state: &mut u8,
    bounds: TileBounds<'_>,
    lj: usize,
    skipna: bool,
    acc0: &mut f64,
    any0: &mut u8,
    nan0: &mut u8,
    col_flags: &mut u8,
) {
    if !p_next.is_finite() {
        if !skipna {
            *nan0 = 1;
        }
        return;
    }
    let poisoned = !skipna && *nan0 != 0;
    let packed = *col_state;
    let st = packed & 0x3;
    if st == 0 {
        *p_curr = p_next;
        *v_curr = v_next;
        *col_state = 1;
        return;
    }
    let pc = *p_curr;
    let next_packed = if st == 1 {
        let dir = if p_next > pc { 1_u8 } else { 2_u8 };
        2 | (dir << 2)
    } else {
        packed
    };
    if !poisoned {
        let (lo, hi, is_bottom_layer) = if st == 1 {
            let step_half = 0.5 * (p_next - pc);
            if p_next > pc {
                (fmax_fast(0.0, pc - step_half), 0.5 * (pc + p_next), false)
            } else {
                (0.5 * (pc + p_next), pc - step_half, true)
            }
        } else {
            let e0 = 0.5 * (*p_prev + pc);
            let e1 = 0.5 * (pc + p_next);
            if e0 <= e1 {
                (e0, e1, false)
            } else {
                (e1, e0, false)
            }
        };
        if let Some(w) = bounds.weight(lj, lo, hi, 0.0, f64::INFINITY, true, is_bottom_layer) {
            if w > 0.0 {
                *col_flags |= COL_FLAG_ANY_W;
                step_scalar_layer(*v_curr, w, skipna, acc0, any0, nan0);
            }
        } else {
            *nan0 = 1;
        }
    }
    *p_prev = pc;
    *p_curr = p_next;
    *v_curr = v_next;
    *col_state = next_packed;
}

#[allow(clippy::too_many_arguments)]
fn ivt_step_col(
    qv: f64,
    uv: f64,
    vv: f64,
    w: f64,
    skipna: bool,
    acc0: &mut f64,
    any0: &mut u8,
    nan0: &mut u8,
    acc1: &mut f64,
    any1: &mut u8,
    nan1: &mut u8,
) -> bool {
    let mut any = *any0 != 0;
    let mut nan_hit = *nan0 != 0 || *nan1 != 0;
    let keep_going =
        step_ivt_coupled_layer(qv, uv, vv, w, skipna, acc0, acc1, &mut any, &mut nan_hit);
    let any_u8 = u8::from(any);
    let nan_u8 = u8::from(nan_hit);
    *any0 |= any_u8;
    *any1 |= any_u8;
    *nan0 |= nan_u8;
    *nan1 |= nan_u8;
    keep_going
}

#[inline(always)]
fn poison_energy_col(tile: &mut ColumnTile<'_>, lj: usize) {
    tile.nan0[lj] = 1;
    if let Some(n1) = tile.nan1.as_deref_mut() {
        n1[lj] = 1;
    }
    if let Some(n2) = tile.nan2.as_deref_mut() {
        n2[lj] = 1;
    }
}

#[allow(clippy::too_many_arguments)]
fn energy_step_col(
    tile: &mut ColumnTile<'_>,
    lj: usize,
    ev: LayerEval,
    tk: f64,
    qk: f64,
    has_q: bool,
    phi_explicit: Option<f64>,
    uv: Option<(f64, f64)>,
    phi_b: &mut f64,
    last_t: Option<&mut HydroGapState>,
    thermo: CustomThermo,
    skipna: bool,
) {
    if !ev.p_valid {
        if !skipna {
            poison_energy_col(tile, lj);
        }
        return;
    }
    tile.col_flags[lj] |= COL_FLAG_ANY_VALID_P;

    let phi_k = match phi_explicit {
        Some(pk) => pk,
        None if ev.hydro_valid => {
            let r_moist = if has_q && (!skipna || qk.is_finite()) {
                thermo.r_moist(qk)
            } else {
                thermo.rd()
            };
            match last_t {
                Some(gap) => step_hydrostatic_phi_gap_aware(
                    tk, r_moist, ev.lnpr, ev.alph, ev.p_mid, true, phi_b, gap,
                ),
                None => step_hydrostatic_phi_direct(tk, r_moist, ev.lnpr, ev.alph, phi_b),
            }
        }
        None => {
            if let Some(gap) = last_t {
                if tk.is_finite() {
                    gap.record_below(tk, ev.p_mid);
                }
            }
            0.0
        }
    };

    let Some(w) = ev.w else {
        poison_energy_col(tile, lj);
        return;
    };

    if w > 0.0 {
        tile.col_flags[lj] |= COL_FLAG_ANY_W;
    }

    step_energy_layer(
        w,
        tk,
        qk,
        phi_k,
        has_q,
        uv,
        skipna,
        thermo,
        &mut tile.acc0[lj],
        &mut tile.any0[lj],
        &mut tile.nan0[lj],
        tile.acc1.as_deref_mut().map(|a| &mut a[lj]),
        tile.any1.as_deref_mut().map(|y| &mut y[lj]),
        tile.nan1.as_deref_mut().map(|n| &mut n[lj]),
        tile.acc2.as_deref_mut().map(|a| &mut a[lj]),
        tile.any2.as_deref_mut().map(|y| &mut y[lj]),
        tile.nan2.as_deref_mut().map(|n| &mut n[lj]),
    );
}

impl MergeableAccumulator for StreamingColumnIntegralAccumulator {
    fn merge(&mut self, other: &Self) -> Result<()> {
        ensure_not_consumed(self.consumed)?;
        ensure_not_consumed(other.consumed)?;
        if self.ncol != other.ncol || self.nlev != other.nlev {
            return Err(FullposError::DimensionMismatch {
                expected: format!("({}, {})", self.ncol, self.nlev),
                actual: format!("({}, {})", other.ncol, other.nlev),
            });
        }
        if self.mode != other.mode || self.constants != other.constants {
            return Err(FullposError::InvalidArgument(
                "cannot merge StreamingColumnIntegralAccumulator with mismatched mode or constants"
                    .to_string(),
            ));
        }
        if matches!(self.coord, ColCoordKind::FullPressuresChunked { .. })
            || matches!(other.coord, ColCoordKind::FullPressuresChunked { .. })
        {
            return Err(FullposError::InvalidArgument(
                "merging FullPressuresChunked accumulators across vertical splits is not supported"
                    .to_string(),
            ));
        }
        if !coords_match(&self.coord, &other.coord)
            || !self.p_top.matches_p_top(&other.p_top)
            || !self.p_bottom.matches(&other.p_bottom)
            || self.ps_optional.as_deref().is_some() != other.ps_optional.as_deref().is_some()
            || matches!(
                (&self.ps_optional, &other.ps_optional),
                (Some(a), Some(b)) if !slices_match_f64(a, b)
            )
        {
            return Err(FullposError::InvalidArgument(
                "cannot merge StreamingColumnIntegralAccumulator with mismatched coordinates, bounds, or surface pressure"
                    .to_string(),
            ));
        }
        if other.levels_accumulated == 0 {
            return Ok(());
        }
        let adopting_empty = self.levels_accumulated == 0;
        if matches!(self.mode, StreamingColumnIntegralMode::ColumnEnergy { .. })
            && !adopting_empty
            && (!self.has_explicit_phi || !other.has_explicit_phi)
        {
            return Err(FullposError::InvalidArgument(
                "merging ColumnEnergy accumulators across vertical chunks requires explicit geopotential"
                    .to_string(),
            ));
        }
        self.level_mask.check_disjoint(&other.level_mask)?;
        if self.levels_accumulated + other.levels_accumulated > self.nlev {
            return Err(FullposError::InvalidArgument(format!(
                "merged levels ({}) exceed nlev ({})",
                self.levels_accumulated + other.levels_accumulated,
                self.nlev
            )));
        }
        let merged_half_seam = match (&self.coord, &other.coord) {
            (
                ColCoordKind::HalfPressuresChunked {
                    half_seam: a_seam, ..
                },
                ColCoordKind::HalfPressuresChunked {
                    half_seam: b_seam, ..
                },
            ) => a_seam.try_merge(b_seam)?,
            _ => None,
        };
        if adopting_empty && matches!(self.mode, StreamingColumnIntegralMode::ColumnEnergy { .. }) {
            if other.has_explicit_phi {
                self.has_explicit_phi = true;
            } else {
                self.coord = other.coord.clone();
                self.last_t = other.last_t.clone();
                self.has_explicit_phi = false;
            }
        }
        if let (
            Some(spans),
            ColCoordKind::HalfPressuresChunked {
                ref mut half_seam, ..
            },
        ) = (merged_half_seam, &mut self.coord)
        {
            half_seam.set_spans(spans);
        }
        merge_channel(
            &mut self.acc0,
            &mut self.any0,
            &mut self.nan0,
            &other.acc0,
            &other.any0,
            &other.nan0,
        );
        for (df, &sf) in self.col_flags.iter_mut().zip(other.col_flags.iter()) {
            *df |= sf;
        }
        if !self.acc1.is_empty() {
            merge_channel(
                &mut self.acc1,
                &mut self.any1,
                &mut self.nan1,
                &other.acc1,
                &other.any1,
                &other.nan1,
            );
        }
        if !self.acc2.is_empty() {
            merge_channel(
                &mut self.acc2,
                &mut self.any2,
                &mut self.nan2,
                &other.acc2,
                &other.any2,
                &other.nan2,
            );
        }
        self.level_mask.merge_from(&other.level_mask);
        self.levels_accumulated += other.levels_accumulated;
        Ok(())
    }
}

/// Convenience helper constructing [`ColumnIntegralConfig`] for streaming generic integrals.
impl From<ColumnIntegralConfig> for StreamingColumnIntegralMode {
    fn from(cfg: ColumnIntegralConfig) -> Self {
        Self::Generic {
            divide_by_g: cfg.divide_by_g,
            skipna: cfg.skipna,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::column_integral::{
        column_integral_strided, diagnose_column_energy_strided, diagnose_ivt_strided,
        VerticalCoord,
    };

    fn assert_close_nan(got: &[f64], ref_vals: &[f64], rtol: f64, atol: f64) {
        assert_eq!(got.len(), ref_vals.len());
        for (i, (&g, &r)) in got.iter().zip(ref_vals.iter()).enumerate() {
            if g.is_nan() && r.is_nan() {
                continue;
            }
            assert!(
                g.is_finite() && r.is_finite(),
                "index {i}: finiteness mismatch got={g}, ref={r}"
            );
            let tol = atol + rtol * r.abs();
            assert!((g - r).abs() <= tol, "index {i}: got={g}, ref={r}");
        }
    }

    #[test]
    fn test_issue_191_full_pressure_extends_to_surface_pressure() {
        let p_asc = [10_000.0, 40_000.0, 70_000.0, 95_000.0];
        let p_desc: Vec<f64> = p_asc.iter().copied().rev().collect();
        let ps = [115_000.0, 112_000.0]; // > col_bot (107_500.0)
        let ones = [1.0_f64; 8];
        let tc = ThermodynamicConstants::default();

        for (p_1d, dir) in [
            (&p_asc[..], StreamDirection::TopDown),
            (&p_asc[..], StreamDirection::BottomUp),
            (&p_desc[..], StreamDirection::TopDown),
            (&p_desc[..], StreamDirection::BottomUp),
        ] {
            let mono = column_integral_strided(
                &ones,
                2,
                4,
                1,
                VerticalCoord::FullPressures {
                    p_full: p_1d,
                    is_1d: true,
                    ps: Some(&ps),
                },
                BoundSpec::None,
                BoundSpec::None,
                ColumnIntegralConfig::default(),
            )
            .unwrap();

            // FullPressures1D
            let mut acc_1d = StreamingColumnIntegralAccumulator::new_full_pressure_1d(
                StreamingColumnIntegralMode::Generic {
                    divide_by_g: true,
                    skipna: false,
                },
                2,
                p_1d,
                Some(&ps),
                None,
                BoundSpec::None,
                BoundSpec::None,
                tc,
                8,
            )
            .unwrap();
            acc_1d
                .update_scalar_chunk::<f64, f64>(0, 2, &ones[..4], None, false, 2, 1)
                .unwrap();
            acc_1d
                .update_scalar_chunk::<f64, f64>(2, 4, &ones[4..], None, false, 2, 1)
                .unwrap();
            if let StreamingColumnIntegralOutput::Generic(got) = acc_1d.finalize().unwrap() {
                assert_close_nan(&got, &mono, 1.0e-12, 1.0e-12);
            } else {
                panic!("expected Generic");
            }

            // FullPressuresChunked (1D and 3D strided)
            let p_nd = [p_1d, p_1d].concat();
            let mut acc_nd = StreamingColumnIntegralAccumulator::new_full_pressure_chunked(
                StreamingColumnIntegralMode::Generic {
                    divide_by_g: true,
                    skipna: false,
                },
                2,
                4,
                dir,
                Some(&ps),
                None,
                BoundSpec::None,
                BoundSpec::None,
                tc,
                8,
            )
            .unwrap();
            let chunks = match dir {
                StreamDirection::TopDown => [(0, 2), (2, 4)],
                StreamDirection::BottomUp => [(2, 4), (0, 2)],
            };
            for (ks, ke) in chunks {
                let p_c = [&p_nd[ks..ke], &p_nd[4 + ks..4 + ke]].concat();
                acc_nd
                    .update_scalar_chunk(ks, ke, &ones[..4], Some(&p_c), false, 2, 1)
                    .unwrap();
            }
            if let StreamingColumnIntegralOutput::Generic(got) = acc_nd.finalize().unwrap() {
                assert_close_nan(&got, &mono, 1.0e-12, 1.0e-12);
            } else {
                panic!("expected Generic");
            }
        }
    }

    #[test]
    fn test_issue_192_full_pressure_chunked_nan_parity() {
        let p3d_cols = [
            10_000.0,
            30_000.0,
            f64::NAN,
            90_000.0,
            f64::NAN,
            30_000.0,
            60_000.0,
            90_000.0,
        ];
        let vals_cols = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
        let ps = [100_000.0, 100_000.0];
        let tc = ThermodynamicConstants::default();

        // Strided (n_outer=1, nlev=4, n_inner=2)
        let mut p3d_strided = vec![0.0_f64; 8];
        let mut vals_strided = vec![0.0_f64; 8];
        for j in 0..2 {
            for k in 0..4 {
                p3d_strided[k * 2 + j] = p3d_cols[j * 4 + k];
                vals_strided[k * 2 + j] = vals_cols[j * 4 + k];
            }
        }

        for skipna in [false, true] {
            for use_ps in [false, true] {
                let ps_opt = if use_ps { Some(&ps[..]) } else { None };
                let mono = column_integral_strided(
                    &vals_strided,
                    1,
                    4,
                    2,
                    VerticalCoord::FullPressures {
                        p_full: &p3d_strided,
                        is_1d: false,
                        ps: ps_opt,
                    },
                    BoundSpec::None,
                    BoundSpec::None,
                    ColumnIntegralConfig {
                        divide_by_g: true,
                        skipna,
                    },
                )
                .unwrap();

                let mut acc = StreamingColumnIntegralAccumulator::new_full_pressure_chunked(
                    StreamingColumnIntegralMode::Generic {
                        divide_by_g: true,
                        skipna,
                    },
                    2,
                    4,
                    StreamDirection::TopDown,
                    ps_opt,
                    None,
                    BoundSpec::None,
                    BoundSpec::None,
                    tc,
                    8,
                )
                .unwrap();
                acc.update_scalar_chunk(
                    0,
                    2,
                    &vals_strided[..4],
                    Some(&p3d_strided[..4]),
                    false,
                    1,
                    2,
                )
                .unwrap();
                acc.update_scalar_chunk(
                    2,
                    4,
                    &vals_strided[4..],
                    Some(&p3d_strided[4..]),
                    false,
                    1,
                    2,
                )
                .unwrap();
                if let StreamingColumnIntegralOutput::Generic(got) = acc.finalize().unwrap() {
                    assert_close_nan(&got, &mono, 1.0e-12, 1.0e-12);
                } else {
                    panic!("expected Generic");
                }
            }
        }
    }

    #[test]
    fn test_issue_275_ivt_half_chunked_consume_and_zero_overlap() {
        let tc = ThermodynamicConstants::default();

        // 1. IVT partial-NaN coupled parity
        let ak = [0.0, 20_000.0, 50_000.0, 0.0];
        let bk = [0.0, 0.0, 0.0, 1.0];
        let ps = [100_000.0];
        let q = [0.01, 0.01, 0.01];
        let u = [10.0, 10.0, 10.0];
        let v = [f64::NAN, 5.0, 5.0];
        for skipna in [false, true] {
            let (ru, rv, rm) = diagnose_ivt_strided(
                &q,
                &u,
                &v,
                1,
                3,
                1,
                VerticalCoord::<f64>::Hybrid {
                    ak: &ak,
                    bk: &bk,
                    ps: &ps,
                },
                BoundSpec::None,
                BoundSpec::None,
                skipna,
            )
            .unwrap();
            let mut acc = StreamingColumnIntegralAccumulator::new_hybrid(
                StreamingColumnIntegralMode::Ivt { skipna },
                &ak,
                &bk,
                &ps,
                None,
                BoundSpec::None,
                BoundSpec::None,
                tc,
                8,
            )
            .unwrap();
            acc.update_ivt_chunk::<f64, f64>(0, 2, &q[..2], &u[..2], &v[..2], None, false, 1, 1)
                .unwrap();
            acc.update_ivt_chunk::<f64, f64>(2, 3, &q[2..], &u[2..], &v[2..], None, false, 1, 1)
                .unwrap();
            if let StreamingColumnIntegralOutput::Ivt {
                u: su,
                v: sv,
                magnitude: sm,
            } = acc.finalize().unwrap()
            {
                assert_close_nan(&su, &ru, 1.0e-12, 1.0e-12);
                assert_close_nan(&sv, &rv, 1.0e-12, 1.0e-12);
                assert_close_nan(&sm, &rm, 1.0e-12, 1.0e-12);
            } else {
                panic!("expected Ivt");
            }
        }

        // 2. HalfPressuresChunked NaN swallowing
        let ph = [0.0, f64::NAN, 70_000.0, 100_000.0];
        let x = [1.0, 1.0, 1.0];
        let mut acc_hp = StreamingColumnIntegralAccumulator::new_half_pressure_chunked(
            StreamingColumnIntegralMode::Generic {
                divide_by_g: false,
                skipna: false,
            },
            1,
            3,
            false,
            None,
            None,
            BoundSpec::Scalar(10_000.0),
            BoundSpec::Scalar(90_000.0),
            tc,
            8,
        )
        .unwrap();
        acc_hp
            .update_scalar_chunk(0, 3, &x, Some(&ph), false, 1, 1)
            .unwrap();
        if let StreamingColumnIntegralOutput::Generic(out_hp) = acc_hp.finalize().unwrap() {
            assert!(out_hp[0].is_nan());
        } else {
            panic!("expected Generic");
        }

        // 3. finalize_with_consume(true) error atomicity
        let mut acc_fp = StreamingColumnIntegralAccumulator::new_full_pressure_chunked(
            StreamingColumnIntegralMode::Generic {
                divide_by_g: true,
                skipna: false,
            },
            4,
            4,
            StreamDirection::TopDown,
            None,
            None,
            BoundSpec::None,
            BoundSpec::None,
            tc,
            8,
        )
        .unwrap();
        let vals_top = [1.0_f64; 8];
        let p_top_chunk = [
            10_000.0, 10_000.0, 10_000.0, 10_000.0, 30_000.0, 30_000.0, 30_000.0, 30_000.0,
        ];
        acc_fp
            .update_scalar_chunk(0, 2, &vals_top, Some(&p_top_chunk), false, 1, 4)
            .unwrap();
        assert!(acc_fp.finalize_with_consume(true).is_err());
        let p_bot_chunk = [
            60_000.0, 60_000.0, 60_000.0, 60_000.0, 90_000.0, 90_000.0, 90_000.0, 90_000.0,
        ];
        acc_fp
            .update_scalar_chunk(2, 4, &vals_top, Some(&p_bot_chunk), false, 1, 4)
            .unwrap();
        assert!(acc_fp.finalize_with_consume(true).is_ok());

        // 4. skipna=True zero-overlap returns 0.0
        let ph1d = [10_000.0, 40_000.0, 70_000.0];
        let vals = [2.0, 3.0];
        let ref_zero = column_integral_strided(
            &vals,
            1,
            2,
            1,
            VerticalCoord::HalfPressures {
                p_half: &ph1d,
                is_1d: true,
                ps: None,
            },
            BoundSpec::Scalar(80_000.0),
            BoundSpec::Scalar(90_000.0),
            ColumnIntegralConfig {
                divide_by_g: true,
                skipna: true,
            },
        )
        .unwrap();
        let mut acc_zero = StreamingColumnIntegralAccumulator::new_half_pressure_1d(
            StreamingColumnIntegralMode::Generic {
                divide_by_g: true,
                skipna: true,
            },
            1,
            &ph1d,
            None,
            None,
            BoundSpec::Scalar(80_000.0),
            BoundSpec::Scalar(90_000.0),
            tc,
            8,
        )
        .unwrap();
        acc_zero
            .update_scalar_chunk::<f64, f64>(0, 2, &vals, None, false, 1, 1)
            .unwrap();
        if let StreamingColumnIntegralOutput::Generic(got_zero) = acc_zero.finalize().unwrap() {
            assert_close_nan(&got_zero, &ref_zero, 1.0e-12, 1.0e-12);
            assert_eq!(got_zero[0], 0.0);
        } else {
            panic!("expected Generic");
        }
    }

    #[test]
    fn test_issue_281_streaming_energy_surface_pressure_clipping() {
        let p_half = [10_000.0, 40_000.0, 70_000.0, 100_000.0];
        let ps = [70_000.0, 55_000.0];
        let t = [220.0, 250.0, 280.0, 222.0, 255.0, 285.0];
        let q = [1e-4, 2e-3, 1e-2, 1e-4, 2e-3, 1e-2];
        let tc = ThermodynamicConstants::default();

        let mono = diagnose_column_energy_strided(
            &t,
            Some(&q),
            None,
            None,
            None,
            BoundSpec::None,
            2,
            3,
            1,
            VerticalCoord::HalfPressures {
                p_half: &p_half,
                is_1d: true,
                ps: Some(&ps),
            },
            BoundSpec::None,
            BoundSpec::None,
            false,
        )
        .unwrap();

        let mut acc = StreamingColumnIntegralAccumulator::new_half_pressure_1d(
            StreamingColumnIntegralMode::ColumnEnergy {
                has_q: true,
                has_ke: false,
                skipna: false,
            },
            2,
            &p_half,
            Some(&ps),
            None,
            BoundSpec::None,
            BoundSpec::None,
            tc,
            8,
        )
        .unwrap();
        let t_c1 = [t[2], t[5]];
        let q_c1 = [q[2], q[5]];
        acc.update_energy_chunk::<f64, f64, f64>(
            2,
            3,
            &t_c1,
            Some(&q_c1),
            None,
            None,
            None,
            None,
            false,
            2,
            1,
        )
        .unwrap();
        let t_c0 = [t[0], t[1], t[3], t[4]];
        let q_c0 = [q[0], q[1], q[3], q[4]];
        acc.update_energy_chunk::<f64, f64, f64>(
            0,
            2,
            &t_c0,
            Some(&q_c0),
            None,
            None,
            None,
            None,
            false,
            2,
            1,
        )
        .unwrap();

        if let StreamingColumnIntegralOutput::ColumnEnergy(ce) = acc.finalize().unwrap() {
            assert_close_nan(&ce.dse, &mono.dse, 1.0e-11, 1.0e-12);
            assert_close_nan(
                ce.mse.as_ref().unwrap(),
                mono.mse.as_ref().unwrap(),
                1.0e-11,
                1.0e-12,
            );
        } else {
            panic!("expected ColumnEnergy");
        }
    }

    #[test]
    fn test_column_merge_bitmask_coords_bounds_empty_and_skipna_phi_bot() {
        let p_half = [
            5_000.0, 20_000.0, 40_000.0, 60_000.0, 80_000.0, 95_000.0, 102_000.0,
        ];
        let tc = ThermodynamicConstants::default();
        let t = [220.0, 235.0, 250.0, 265.0, 278.0, 288.0];
        let q = [1e-4, 5e-4, 2e-3, 5e-3, 9e-3, 1.2e-2];
        let phi = [150_000.0, 110_000.0, 75_000.0, 45_000.0, 22_000.0, 6_000.0];
        let mode = StreamingColumnIntegralMode::ColumnEnergy {
            has_q: true,
            has_ke: false,
            skipna: false,
        };

        let mut mono = StreamingColumnIntegralAccumulator::new_half_pressure_1d(
            mode,
            1,
            &p_half,
            None,
            None,
            BoundSpec::Scalar(10_000.0),
            BoundSpec::Scalar(98_000.0),
            tc,
            8,
        )
        .unwrap();
        mono.update_energy_chunk::<f64, f64, f64>(
            0,
            6,
            &t,
            Some(&q),
            Some(&phi),
            None,
            None,
            None,
            false,
            1,
            1,
        )
        .unwrap();

        let mut a0 = StreamingColumnIntegralAccumulator::new_half_pressure_1d(
            mode,
            1,
            &p_half,
            None,
            None,
            BoundSpec::Scalar(10_000.0),
            BoundSpec::Scalar(98_000.0),
            tc,
            8,
        )
        .unwrap();
        a0.update_energy_chunk::<f64, f64, f64>(
            0,
            3,
            &t[..3],
            Some(&q[..3]),
            Some(&phi[..3]),
            None,
            None,
            None,
            false,
            1,
            1,
        )
        .unwrap();
        let mut a1 = StreamingColumnIntegralAccumulator::new_half_pressure_1d(
            mode,
            1,
            &p_half,
            None,
            None,
            BoundSpec::Scalar(10_000.0),
            BoundSpec::Scalar(98_000.0),
            tc,
            8,
        )
        .unwrap();
        a1.update_energy_chunk::<f64, f64, f64>(
            3,
            6,
            &t[3..],
            Some(&q[3..]),
            Some(&phi[3..]),
            None,
            None,
            None,
            false,
            1,
            1,
        )
        .unwrap();

        // Merge into empty ColumnEnergy accumulator (phi=None default state)
        let mut merged = StreamingColumnIntegralAccumulator::new_half_pressure_1d(
            mode,
            1,
            &p_half,
            None,
            None,
            BoundSpec::Scalar(10_000.0),
            BoundSpec::Scalar(98_000.0),
            tc,
            8,
        )
        .unwrap();
        merged.merge(&a0).unwrap();
        merged.merge(&a1).unwrap();
        assert!(merged.is_complete());
        match (merged.finalize().unwrap(), mono.finalize().unwrap()) {
            (
                StreamingColumnIntegralOutput::ColumnEnergy(got),
                StreamingColumnIntegralOutput::ColumnEnergy(ref_v),
            ) => {
                assert_close_nan(&got.dse, &ref_v.dse, 1e-11, 1e-12);
                assert_close_nan(
                    got.mse.as_ref().unwrap(),
                    ref_v.mse.as_ref().unwrap(),
                    1e-11,
                    1e-12,
                );
            }
            _ => panic!("expected ColumnEnergy"),
        }

        // Duplicate chunk and overlapping merge rejected
        assert!(a0
            .update_energy_chunk::<f64, f64, f64>(
                0,
                3,
                &t[..3],
                Some(&q[..3]),
                Some(&phi[..3]),
                None,
                None,
                None,
                false,
                1,
                1,
            )
            .is_err());
        assert!(merged.merge(&a0).is_err());

        // Mismatched bounds and coord kinds rejected
        let mut a1_bad_bound = StreamingColumnIntegralAccumulator::new_half_pressure_1d(
            mode,
            1,
            &p_half,
            None,
            None,
            BoundSpec::Scalar(20_000.0),
            BoundSpec::Scalar(98_000.0),
            tc,
            8,
        )
        .unwrap();
        a1_bad_bound
            .update_energy_chunk::<f64, f64, f64>(
                3,
                6,
                &t[3..],
                Some(&q[3..]),
                Some(&phi[3..]),
                None,
                None,
                None,
                false,
                1,
                1,
            )
            .unwrap();
        assert!(a0.merge(&a1_bad_bound).is_err());

        let mut a1_fp = StreamingColumnIntegralAccumulator::new_full_pressure_1d(
            mode,
            1,
            &[10_000.0, 25_000.0, 45_000.0, 65_000.0, 85_000.0, 100_000.0],
            None,
            None,
            BoundSpec::Scalar(10_000.0),
            BoundSpec::Scalar(98_000.0),
            tc,
            8,
        )
        .unwrap();
        a1_fp
            .update_energy_chunk::<f64, f64, f64>(
                3,
                6,
                &t[3..],
                Some(&q[3..]),
                Some(&phi[3..]),
                None,
                None,
                None,
                false,
                1,
                1,
            )
            .unwrap();
        assert!(a0.merge(&a1_fp).is_err());

        // phi=None, skipna=True with T[k]=NaN advances phi_bot across skipped layer
        let mode_skip = StreamingColumnIntegralMode::ColumnEnergy {
            has_q: true,
            has_ke: false,
            skipna: true,
        };
        let t_iso = [275.0_f64; 6];
        let mut t_iso_nan = t_iso;
        t_iso_nan[2] = f64::NAN;
        let q_iso = [0.004_f64; 6];
        let custom = tc.into_effective_custom().unwrap();
        let mut phi_iso = [0.0_f64; 6];
        let mut pb = 0.0_f64;
        for k in (0..6).rev() {
            let (lnpr, alph) = eval_gphpre_layer_fast(
                p_half[k],
                p_half[k + 1],
                k == 0,
                false,
                custom.top_pressure(),
            );
            let rt = custom.r_moist(q_iso[k]) * t_iso[k];
            phi_iso[k] = pb + alph * rt;
            pb += rt * lnpr;
        }

        let mut acc_exp = StreamingColumnIntegralAccumulator::new_half_pressure_1d(
            mode_skip,
            1,
            &p_half,
            None,
            None,
            BoundSpec::None,
            BoundSpec::None,
            tc,
            8,
        )
        .unwrap();
        acc_exp
            .update_energy_chunk::<f64, f64, f64>(
                0,
                6,
                &t_iso_nan,
                Some(&q_iso),
                Some(&phi_iso),
                None,
                None,
                None,
                false,
                1,
                1,
            )
            .unwrap();

        let mut acc_hydro = StreamingColumnIntegralAccumulator::new_half_pressure_1d(
            mode_skip,
            1,
            &p_half,
            None,
            None,
            BoundSpec::None,
            BoundSpec::None,
            tc,
            8,
        )
        .unwrap();
        acc_hydro
            .update_energy_chunk::<f64, f64, f64>(
                3,
                6,
                &t_iso_nan[3..],
                Some(&q_iso[3..]),
                None,
                None,
                None,
                None,
                false,
                1,
                1,
            )
            .unwrap();
        acc_hydro
            .update_energy_chunk::<f64, f64, f64>(
                0,
                3,
                &t_iso_nan[..3],
                Some(&q_iso[..3]),
                None,
                None,
                None,
                None,
                false,
                1,
                1,
            )
            .unwrap();

        match (acc_hydro.finalize().unwrap(), acc_exp.finalize().unwrap()) {
            (
                StreamingColumnIntegralOutput::ColumnEnergy(got),
                StreamingColumnIntegralOutput::ColumnEnergy(ref_v),
            ) => {
                assert_close_nan(&got.dse, &ref_v.dse, 1e-12, 1e-12);
                assert_close_nan(
                    got.mse.as_ref().unwrap(),
                    ref_v.mse.as_ref().unwrap(),
                    1e-12,
                    1e-12,
                );
            }
            _ => panic!("expected ColumnEnergy"),
        }
    }

    #[test]
    fn test_column_energy_1d_pressure_skipna_interior_gap_parity() {
        let tc = ThermodynamicConstants::default();
        let mode = StreamingColumnIntegralMode::ColumnEnergy {
            has_q: true,
            has_ke: true,
            skipna: true,
        };
        let nlev = 6usize;
        let ncol = 2usize;
        let t_base: [f64; 12] = [
            215.0,
            232.0,
            f64::NAN,
            268.0,
            284.0,
            298.0, // col 0: interior T gap
            218.0,
            f64::NAN,
            f64::NAN,
            265.0,
            281.0,
            295.0, // col 1: multi-level interior T gap
        ];
        let q_base: [f64; 12] = [
            0.0002, 0.0010, 0.0025, 0.0050, 0.0090, 0.0130, 0.0003, 0.0012, 0.0030, 0.0055, 0.0085,
            0.0120,
        ];
        let u_base: [f64; 12] = [
            22.0, 18.0, 14.0, 10.0, 6.0, 3.0, -15.0, -12.0, -9.0, -6.0, -4.0, -2.0,
        ];
        let v_base: [f64; 12] = [5.0, 4.0, 3.0, 2.0, 1.0, 0.5, 8.0, 6.0, 5.0, 4.0, 2.0, 1.0];
        let phis = [1_500.0, 4_200.0];
        let ps = [98_000.0, 95_000.0];
        let p_top_per_col = [5_000.0, 10_000.0];
        let p_bot_per_col = [96_000.0, 94_000.0];

        let p_half_grids: [&[f64]; 2] = [
            &[
                1_000.0, 10_000.0, 30_000.0, 55_000.0, 75_000.0, 90_000.0, 100_000.0,
            ],
            &[
                0.0, 5_000.0, 25_000.0, 50_000.0, 75_000.0, 90_000.0, 100_000.0,
            ],
        ];

        // 1D half-pressure: uniform (no bounds, scalar bounds), per-column bounds, and per-column ps
        for &p_half in &p_half_grids {
            let cases: [(Option<&[f64]>, BoundSpec<'_>, BoundSpec<'_>); 4] = [
                (None, BoundSpec::None, BoundSpec::None),
                (
                    None,
                    BoundSpec::Scalar(5_000.0),
                    BoundSpec::Scalar(95_000.0),
                ),
                (
                    None,
                    BoundSpec::PerColumn(&p_top_per_col),
                    BoundSpec::PerColumn(&p_bot_per_col),
                ),
                (Some(&ps), BoundSpec::None, BoundSpec::None),
            ];
            for (ps_opt, pt, pb) in cases {
                let mono = diagnose_column_energy_strided(
                    &t_base,
                    Some(&q_base),
                    None,
                    Some(&u_base),
                    Some(&v_base),
                    BoundSpec::PerColumn(&phis),
                    ncol,
                    nlev,
                    1,
                    VerticalCoord::HalfPressures {
                        p_half,
                        is_1d: true,
                        ps: ps_opt,
                    },
                    pt,
                    pb,
                    true,
                )
                .unwrap();

                // 1D contiguous layout (eval_layer_at_col)
                let mut acc = StreamingColumnIntegralAccumulator::new_half_pressure_1d(
                    mode,
                    ncol,
                    p_half,
                    ps_opt,
                    Some(&phis),
                    pt,
                    pb,
                    tc,
                    8,
                )
                .unwrap();
                for (ks, ke) in [(3, 6), (0, 3)] {
                    let t_c = [&t_base[ks..ke], &t_base[nlev + ks..nlev + ke]].concat();
                    let q_c = [&q_base[ks..ke], &q_base[nlev + ks..nlev + ke]].concat();
                    let u_c = [&u_base[ks..ke], &u_base[nlev + ks..nlev + ke]].concat();
                    let v_c = [&v_base[ks..ke], &v_base[nlev + ks..nlev + ke]].concat();
                    acc.update_energy_chunk::<f64, f64, f64>(
                        ks,
                        ke,
                        &t_c,
                        Some(&q_c),
                        None,
                        Some(&u_c),
                        Some(&v_c),
                        None,
                        false,
                        ncol,
                        1,
                    )
                    .unwrap();
                }
                let StreamingColumnIntegralOutput::ColumnEnergy(got) = acc.finalize().unwrap()
                else {
                    panic!("expected ColumnEnergy");
                };
                assert_close_nan(&got.dse, &mono.dse, 1e-12, 1e-10);
                assert_close_nan(
                    got.mse.as_ref().unwrap(),
                    mono.mse.as_ref().unwrap(),
                    1e-12,
                    1e-10,
                );
                assert_close_nan(
                    got.ke.as_ref().unwrap(),
                    mono.ke.as_ref().unwrap(),
                    1e-12,
                    1e-10,
                );

                // Strided layout n_outer=1, n_inner=2 (eval_tile_level)
                let mut t_str = vec![0.0; ncol * nlev];
                let mut q_str = vec![0.0; ncol * nlev];
                let mut u_str = vec![0.0; ncol * nlev];
                let mut v_str = vec![0.0; ncol * nlev];
                for j in 0..ncol {
                    for k in 0..nlev {
                        t_str[k * ncol + j] = t_base[j * nlev + k];
                        q_str[k * ncol + j] = q_base[j * nlev + k];
                        u_str[k * ncol + j] = u_base[j * nlev + k];
                        v_str[k * ncol + j] = v_base[j * nlev + k];
                    }
                }
                let mut acc_str = StreamingColumnIntegralAccumulator::new_half_pressure_1d(
                    mode,
                    ncol,
                    p_half,
                    ps_opt,
                    Some(&phis),
                    pt,
                    pb,
                    tc,
                    8,
                )
                .unwrap();
                for (ks, ke) in [(3, 6), (0, 3)] {
                    acc_str
                        .update_energy_chunk::<f64, f64, f64>(
                            ks,
                            ke,
                            &t_str[ks * ncol..ke * ncol],
                            Some(&q_str[ks * ncol..ke * ncol]),
                            None,
                            Some(&u_str[ks * ncol..ke * ncol]),
                            Some(&v_str[ks * ncol..ke * ncol]),
                            None,
                            false,
                            1,
                            ncol,
                        )
                        .unwrap();
                }
                let StreamingColumnIntegralOutput::ColumnEnergy(got_str) =
                    acc_str.finalize_with_consume(true).unwrap()
                else {
                    panic!("expected ColumnEnergy");
                };
                assert_close_nan(&got_str.dse, &mono.dse, 1e-12, 1e-10);
                assert_close_nan(
                    got_str.mse.as_ref().unwrap(),
                    mono.mse.as_ref().unwrap(),
                    1e-12,
                    1e-10,
                );
                assert_close_nan(
                    got_str.ke.as_ref().unwrap(),
                    mono.ke.as_ref().unwrap(),
                    1e-12,
                    1e-10,
                );
            }
        }

        // 1D full-pressure with interior gap (including clamped top edge <= top_pressure)
        let p_full = [2_000.0, 15_000.0, 35_000.0, 60_000.0, 82_000.0, 96_000.0];
        let mono_full = diagnose_column_energy_strided(
            &t_base,
            Some(&q_base),
            None,
            Some(&u_base),
            Some(&v_base),
            BoundSpec::PerColumn(&phis),
            ncol,
            nlev,
            1,
            VerticalCoord::FullPressures {
                p_full: &p_full,
                is_1d: true,
                ps: None,
            },
            BoundSpec::None,
            BoundSpec::None,
            true,
        )
        .unwrap();
        let mut acc_full = StreamingColumnIntegralAccumulator::new_full_pressure_1d(
            mode,
            ncol,
            &p_full,
            None,
            Some(&phis),
            BoundSpec::None,
            BoundSpec::None,
            tc,
            8,
        )
        .unwrap();
        for (ks, ke) in [(3, 6), (0, 3)] {
            let t_c = [&t_base[ks..ke], &t_base[nlev + ks..nlev + ke]].concat();
            let q_c = [&q_base[ks..ke], &q_base[nlev + ks..nlev + ke]].concat();
            let u_c = [&u_base[ks..ke], &u_base[nlev + ks..nlev + ke]].concat();
            let v_c = [&v_base[ks..ke], &v_base[nlev + ks..nlev + ke]].concat();
            acc_full
                .update_energy_chunk::<f64, f64, f64>(
                    ks,
                    ke,
                    &t_c,
                    Some(&q_c),
                    None,
                    Some(&u_c),
                    Some(&v_c),
                    None,
                    false,
                    ncol,
                    1,
                )
                .unwrap();
        }
        let StreamingColumnIntegralOutput::ColumnEnergy(got_full) = acc_full.finalize().unwrap()
        else {
            panic!("expected ColumnEnergy");
        };
        assert_close_nan(&got_full.dse, &mono_full.dse, 1e-12, 1e-10);
        assert_close_nan(
            got_full.mse.as_ref().unwrap(),
            mono_full.mse.as_ref().unwrap(),
            1e-12,
            1e-10,
        );
        assert_close_nan(
            got_full.ke.as_ref().unwrap(),
            mono_full.ke.as_ref().unwrap(),
            1e-12,
            1e-10,
        );
    }

    #[test]
    fn test_column_energy_nonfinite_phis_poisons_all_outputs_parity() {
        let tc = ThermodynamicConstants::default();
        let ak = [0.0, 5_000.0, 20_000.0, 40_000.0, 0.0];
        let bk = [0.0, 0.0, 0.2, 0.5, 1.0];
        let p_half = [1_000.0, 20_000.0, 50_000.0, 80_000.0, 100_000.0];
        let nlev = 4usize;
        let ncol = 3usize;
        let ps = [101_000.0, 99_500.0, 100_200.0];
        let phis = [f64::NAN, 2_500.0, f64::INFINITY];
        let t = [
            220.0, 250.0, 275.0, 292.0, // col 0: phis = NaN
            222.0, 252.0, 277.0, 294.0, // col 1: phis finite
            218.0, 248.0, 272.0, 290.0, // col 2: phis = +inf
        ];
        let q = [
            0.0005, 0.003, 0.007, 0.011, 0.0006, 0.0035, 0.0075, 0.012, 0.0004, 0.0025, 0.006,
            0.010,
        ];
        let u = [
            15.0, 12.0, 8.0, 4.0, -10.0, -8.0, -5.0, -2.0, 9.0, 7.0, 5.0, 3.0,
        ];
        let v = [
            3.0, 2.0, 1.0, 0.5, 4.0, 3.0, 2.0, 1.0, -2.0, -1.5, -1.0, -0.5,
        ];

        for skipna in [false, true] {
            let mode = StreamingColumnIntegralMode::ColumnEnergy {
                has_q: true,
                has_ke: true,
                skipna,
            };

            // Hybrid hydrostatic path
            let mono_hyb = diagnose_column_energy_strided(
                &t,
                Some(&q),
                None,
                Some(&u),
                Some(&v),
                BoundSpec::PerColumn(&phis),
                ncol,
                nlev,
                1,
                VerticalCoord::<f64>::Hybrid {
                    ak: &ak,
                    bk: &bk,
                    ps: &ps,
                },
                BoundSpec::None,
                BoundSpec::None,
                skipna,
            )
            .unwrap();

            let mut acc_hyb = StreamingColumnIntegralAccumulator::new_hybrid(
                mode,
                &ak,
                &bk,
                &ps,
                Some(&phis),
                BoundSpec::None,
                BoundSpec::None,
                tc,
                8,
            )
            .unwrap();
            for (ks, ke) in [(2, 4), (0, 2)] {
                let t_c: Vec<f64> = (0..ncol)
                    .flat_map(|j| t[j * nlev + ks..j * nlev + ke].iter().copied())
                    .collect();
                let q_c: Vec<f64> = (0..ncol)
                    .flat_map(|j| q[j * nlev + ks..j * nlev + ke].iter().copied())
                    .collect();
                let u_c: Vec<f64> = (0..ncol)
                    .flat_map(|j| u[j * nlev + ks..j * nlev + ke].iter().copied())
                    .collect();
                let v_c: Vec<f64> = (0..ncol)
                    .flat_map(|j| v[j * nlev + ks..j * nlev + ke].iter().copied())
                    .collect();
                acc_hyb
                    .update_energy_chunk::<f64, f64, f64>(
                        ks,
                        ke,
                        &t_c,
                        Some(&q_c),
                        None,
                        Some(&u_c),
                        Some(&v_c),
                        None,
                        false,
                        ncol,
                        1,
                    )
                    .unwrap();
            }

            let StreamingColumnIntegralOutput::ColumnEnergy(got_hyb) = acc_hyb.finalize().unwrap()
            else {
                panic!("expected ColumnEnergy");
            };
            assert!(got_hyb.dse[0].is_nan() && got_hyb.dse[2].is_nan());
            assert!(got_hyb.mse.as_ref().unwrap()[0].is_nan());
            assert!(got_hyb.mse.as_ref().unwrap()[2].is_nan());
            assert!(got_hyb.ke.as_ref().unwrap()[0].is_nan());
            assert!(got_hyb.ke.as_ref().unwrap()[2].is_nan());
            assert!(got_hyb.ke.as_ref().unwrap()[1].is_finite());
            assert_close_nan(&got_hyb.dse, &mono_hyb.dse, 1e-12, 1e-10);
            assert_close_nan(
                got_hyb.mse.as_ref().unwrap(),
                mono_hyb.mse.as_ref().unwrap(),
                1e-12,
                1e-10,
            );
            assert_close_nan(
                got_hyb.ke.as_ref().unwrap(),
                mono_hyb.ke.as_ref().unwrap(),
                1e-12,
                1e-10,
            );

            let StreamingColumnIntegralOutput::ColumnEnergy(got_hyb_c) =
                acc_hyb.finalize_with_consume(true).unwrap()
            else {
                panic!("expected ColumnEnergy");
            };
            assert_close_nan(&got_hyb_c.dse, &mono_hyb.dse, 1e-12, 1e-10);
            assert_close_nan(
                got_hyb_c.mse.as_ref().unwrap(),
                mono_hyb.mse.as_ref().unwrap(),
                1e-12,
                1e-10,
            );
            assert_close_nan(
                got_hyb_c.ke.as_ref().unwrap(),
                mono_hyb.ke.as_ref().unwrap(),
                1e-12,
                1e-10,
            );

            // 1D half-pressure hydrostatic path
            let mono_p1d = diagnose_column_energy_strided(
                &t,
                Some(&q),
                None,
                Some(&u),
                Some(&v),
                BoundSpec::PerColumn(&phis),
                ncol,
                nlev,
                1,
                VerticalCoord::HalfPressures {
                    p_half: &p_half,
                    is_1d: true,
                    ps: None,
                },
                BoundSpec::None,
                BoundSpec::None,
                skipna,
            )
            .unwrap();

            let mut acc_p1d = StreamingColumnIntegralAccumulator::new_half_pressure_1d(
                mode,
                ncol,
                &p_half,
                None,
                Some(&phis),
                BoundSpec::None,
                BoundSpec::None,
                tc,
                8,
            )
            .unwrap();
            acc_p1d
                .update_energy_chunk::<f64, f64, f64>(
                    0,
                    nlev,
                    &t,
                    Some(&q),
                    None,
                    Some(&u),
                    Some(&v),
                    None,
                    false,
                    ncol,
                    1,
                )
                .unwrap();
            let StreamingColumnIntegralOutput::ColumnEnergy(got_p1d) =
                acc_p1d.finalize_with_consume(true).unwrap()
            else {
                panic!("expected ColumnEnergy");
            };
            assert!(got_p1d.ke.as_ref().unwrap()[0].is_nan());
            assert!(got_p1d.ke.as_ref().unwrap()[2].is_nan());
            assert!(got_p1d.ke.as_ref().unwrap()[1].is_finite());
            assert_close_nan(&got_p1d.dse, &mono_p1d.dse, 1e-12, 1e-10);
            assert_close_nan(
                got_p1d.mse.as_ref().unwrap(),
                mono_p1d.mse.as_ref().unwrap(),
                1e-12,
                1e-10,
            );
            assert_close_nan(
                got_p1d.ke.as_ref().unwrap(),
                mono_p1d.ke.as_ref().unwrap(),
                1e-12,
                1e-10,
            );
        }
    }

    #[test]
    fn test_column_energy_finite_phis_mid_column_t_nan_keeps_ke_finite_parity() {
        let tc = ThermodynamicConstants::default();
        let ak = [0.0, 5_000.0, 20_000.0, 40_000.0, 0.0];
        let bk = [0.0, 0.0, 0.2, 0.5, 1.0];
        let ps = [100_500.0];
        let phis = [1_200.0];
        let t = [220.0, f64::NAN, 275.0, 292.0];
        let q = [0.0005, 0.003, 0.007, 0.011];
        let u = [16.0, 12.0, 8.0, 4.0];
        let v = [4.0, 3.0, 2.0, 1.0];

        for skipna in [false, true] {
            let mode = StreamingColumnIntegralMode::ColumnEnergy {
                has_q: true,
                has_ke: true,
                skipna,
            };
            let mono = diagnose_column_energy_strided(
                &t,
                Some(&q),
                None,
                Some(&u),
                Some(&v),
                BoundSpec::PerColumn(&phis),
                1,
                4,
                1,
                VerticalCoord::<f64>::Hybrid {
                    ak: &ak,
                    bk: &bk,
                    ps: &ps,
                },
                BoundSpec::None,
                BoundSpec::None,
                skipna,
            )
            .unwrap();

            let mut acc = StreamingColumnIntegralAccumulator::new_hybrid(
                mode,
                &ak,
                &bk,
                &ps,
                Some(&phis),
                BoundSpec::None,
                BoundSpec::None,
                tc,
                8,
            )
            .unwrap();
            acc.update_energy_chunk::<f64, f64, f64>(
                2,
                4,
                &t[2..4],
                Some(&q[2..4]),
                None,
                Some(&u[2..4]),
                Some(&v[2..4]),
                None,
                false,
                1,
                1,
            )
            .unwrap();
            acc.update_energy_chunk::<f64, f64, f64>(
                0,
                2,
                &t[0..2],
                Some(&q[0..2]),
                None,
                Some(&u[0..2]),
                Some(&v[0..2]),
                None,
                false,
                1,
                1,
            )
            .unwrap();
            let StreamingColumnIntegralOutput::ColumnEnergy(got) = acc.finalize().unwrap() else {
                panic!("expected ColumnEnergy");
            };
            assert!(got.ke.as_ref().unwrap()[0].is_finite());
            assert_close_nan(&got.dse, &mono.dse, 1e-12, 1e-10);
            assert_close_nan(
                got.mse.as_ref().unwrap(),
                mono.mse.as_ref().unwrap(),
                1e-12,
                1e-10,
            );
            assert_close_nan(
                got.ke.as_ref().unwrap(),
                mono.ke.as_ref().unwrap(),
                1e-12,
                1e-10,
            );
        }
    }

    #[test]
    fn test_column_energy_explicit_phi_ignores_nonfinite_phis_parity() {
        let tc = ThermodynamicConstants::default();
        let ak = [0.0, 5_000.0, 20_000.0, 40_000.0, 0.0];
        let bk = [0.0, 0.0, 0.2, 0.5, 1.0];
        let ps = [100_000.0];
        let phis = [f64::NAN];
        let t = [220.0, 250.0, 275.0, 292.0];
        let q = [0.0005, 0.003, 0.007, 0.011];
        let phi = [140_000.0, 85_000.0, 42_000.0, 8_000.0];
        let u = [16.0, 12.0, 8.0, 4.0];
        let v = [4.0, 3.0, 2.0, 1.0];

        let mode = StreamingColumnIntegralMode::ColumnEnergy {
            has_q: true,
            has_ke: true,
            skipna: false,
        };
        let mono = diagnose_column_energy_strided(
            &t,
            Some(&q),
            Some(&phi),
            Some(&u),
            Some(&v),
            BoundSpec::PerColumn(&phis),
            1,
            4,
            1,
            VerticalCoord::<f64>::Hybrid {
                ak: &ak,
                bk: &bk,
                ps: &ps,
            },
            BoundSpec::None,
            BoundSpec::None,
            false,
        )
        .unwrap();

        let mut acc = StreamingColumnIntegralAccumulator::new_hybrid(
            mode,
            &ak,
            &bk,
            &ps,
            Some(&phis),
            BoundSpec::None,
            BoundSpec::None,
            tc,
            8,
        )
        .unwrap();
        acc.update_energy_chunk::<f64, f64, f64>(
            0,
            4,
            &t,
            Some(&q),
            Some(&phi),
            Some(&u),
            Some(&v),
            None,
            false,
            1,
            1,
        )
        .unwrap();
        let StreamingColumnIntegralOutput::ColumnEnergy(got) = acc.finalize().unwrap() else {
            panic!("expected ColumnEnergy");
        };
        assert!(got.dse[0].is_finite());
        assert!(got.mse.as_ref().unwrap()[0].is_finite());
        assert!(got.ke.as_ref().unwrap()[0].is_finite());
        assert_close_nan(&got.dse, &mono.dse, 1e-12, 1e-10);
        assert_close_nan(
            got.mse.as_ref().unwrap(),
            mono.mse.as_ref().unwrap(),
            1e-12,
            1e-10,
        );
        assert_close_nan(
            got.ke.as_ref().unwrap(),
            mono.ke.as_ref().unwrap(),
            1e-12,
            1e-10,
        );
    }

    #[test]
    fn test_half_pressure_chunked_rejects_non_monotonic_and_preserves_state() {
        let tc = ThermodynamicConstants::default();
        let x = [1.0_f64, 2.0, 3.0];
        let q = [1e-3_f64, 2e-3, 3e-3];
        let u = [5.0_f64, 6.0, 7.0];
        let v = [-2.0_f64, -3.0, -4.0];
        let t = [230.0_f64, 260.0, 290.0];
        let ph_inv = [10_000.0_f64, 60_000.0, 40_000.0, 100_000.0];
        let ph_ok = [10_000.0_f64, 40_000.0, 70_000.0, 100_000.0];
        let ph_rev = [100_000.0_f64, 70_000.0, 40_000.0, 10_000.0];
        let ph_neg = [-10.0_f64, 40_000.0, 70_000.0, 100_000.0];
        let ph_eq = [10_000.0_f64, 40_000.0, 40_000.0, 100_000.0];

        // 1. Generic scalar: 1D & ND inverted / reversed / equal / negative rejected without mutating state
        for &p_is_1d in &[true, false] {
            let mut acc = StreamingColumnIntegralAccumulator::new_half_pressure_chunked(
                StreamingColumnIntegralMode::Generic {
                    divide_by_g: false,
                    skipna: false,
                },
                1,
                3,
                false,
                None,
                None,
                BoundSpec::None,
                BoundSpec::None,
                tc,
                8,
            )
            .unwrap();
            for bad_ph in [&ph_inv, &ph_rev, &ph_neg, &ph_eq] {
                let err = acc.update_scalar_chunk(0, 3, &x, Some(bad_ph.as_slice()), p_is_1d, 1, 1);
                assert!(matches!(err, Err(FullposError::InvalidArgument(_))));
                assert_eq!(acc.levels_accumulated(), 0);
            }
            // Valid chunk still succeeds after rejected updates.
            acc.update_scalar_chunk(0, 3, &x, Some(&ph_ok), p_is_1d, 1, 1)
                .unwrap();
            let StreamingColumnIntegralOutput::Generic(got) = acc.finalize().unwrap() else {
                panic!("expected Generic");
            };
            assert!((got[0] - (1.0 + 2.0 + 3.0) * 30_000.0).abs() < 1e-9);
        }

        // 2. Reversed=true accepts descending and rejects ascending
        let mut acc_rev = StreamingColumnIntegralAccumulator::new_half_pressure_chunked(
            StreamingColumnIntegralMode::Generic {
                divide_by_g: false,
                skipna: false,
            },
            1,
            3,
            true,
            None,
            None,
            BoundSpec::None,
            BoundSpec::None,
            tc,
            8,
        )
        .unwrap();
        assert!(matches!(
            acc_rev.update_scalar_chunk(0, 3, &x, Some(&ph_ok), false, 1, 1),
            Err(FullposError::InvalidArgument(_))
        ));
        acc_rev
            .update_scalar_chunk(0, 3, &x, Some(&ph_rev), false, 1, 1)
            .unwrap();
        let StreamingColumnIntegralOutput::Generic(got_rev) = acc_rev.finalize().unwrap() else {
            panic!("expected Generic");
        };
        assert!((got_rev[0] - (1.0 + 2.0 + 3.0) * 30_000.0).abs() < 1e-9);

        // 3. Strided layout (n_outer=1, chunk_levels+1=4, n_inner=2) rejects inverted second column
        let x_strided = [1.0_f64, 1.0, 2.0, 2.0, 3.0, 3.0];
        let ph_strided_bad = [
            10_000.0, 10_000.0, 40_000.0, 60_000.0, 70_000.0, 40_000.0, 100_000.0, 100_000.0,
        ];
        let mut acc_strided = StreamingColumnIntegralAccumulator::new_half_pressure_chunked(
            StreamingColumnIntegralMode::Generic {
                divide_by_g: false,
                skipna: false,
            },
            2,
            3,
            false,
            None,
            None,
            BoundSpec::None,
            BoundSpec::None,
            tc,
            8,
        )
        .unwrap();
        assert!(matches!(
            acc_strided.update_scalar_chunk(0, 3, &x_strided, Some(&ph_strided_bad), false, 1, 2),
            Err(FullposError::InvalidArgument(_))
        ));
        assert_eq!(acc_strided.levels_accumulated(), 0);

        // 4. IVT and ColumnEnergy also reject inverted chunked p_half
        let mut acc_ivt = StreamingColumnIntegralAccumulator::new_half_pressure_chunked(
            StreamingColumnIntegralMode::Ivt { skipna: false },
            1,
            3,
            false,
            None,
            None,
            BoundSpec::None,
            BoundSpec::None,
            tc,
            8,
        )
        .unwrap();
        assert!(matches!(
            acc_ivt.update_ivt_chunk(0, 3, &q, &u, &v, Some(&ph_inv), false, 1, 1),
            Err(FullposError::InvalidArgument(_))
        ));

        let mut acc_ce = StreamingColumnIntegralAccumulator::new_half_pressure_chunked(
            StreamingColumnIntegralMode::ColumnEnergy {
                has_q: true,
                has_ke: false,
                skipna: false,
            },
            1,
            3,
            false,
            None,
            None,
            BoundSpec::None,
            BoundSpec::None,
            tc,
            8,
        )
        .unwrap();
        assert!(matches!(
            acc_ce.update_energy_chunk::<f64, f64, f64>(
                0,
                3,
                &t,
                Some(&q),
                None,
                None,
                None,
                Some(&ph_inv),
                false,
                1,
                1,
            ),
            Err(FullposError::InvalidArgument(_))
        ));
    }

    #[test]
    fn test_half_pressure_chunked_merge_checks_reversed_all_modes() {
        let tc = ThermodynamicConstants::default();
        let modes = [
            StreamingColumnIntegralMode::Generic {
                divide_by_g: true,
                skipna: false,
            },
            StreamingColumnIntegralMode::Tcwv { skipna: false },
            StreamingColumnIntegralMode::Ivt { skipna: false },
            StreamingColumnIntegralMode::ColumnEnergy {
                has_q: true,
                has_ke: true,
                skipna: false,
            },
        ];
        for mode in modes {
            let mut a_fwd = StreamingColumnIntegralAccumulator::new_half_pressure_chunked(
                mode,
                2,
                4,
                false,
                None,
                None,
                BoundSpec::None,
                BoundSpec::None,
                tc,
                8,
            )
            .unwrap();
            let b_rev = StreamingColumnIntegralAccumulator::new_half_pressure_chunked(
                mode,
                2,
                4,
                true,
                None,
                None,
                BoundSpec::None,
                BoundSpec::None,
                tc,
                8,
            )
            .unwrap();
            assert!(matches!(
                a_fwd.merge(&b_rev),
                Err(FullposError::InvalidArgument(_))
            ));

            let b_fwd = StreamingColumnIntegralAccumulator::new_half_pressure_chunked(
                mode,
                2,
                4,
                false,
                None,
                None,
                BoundSpec::None,
                BoundSpec::None,
                tc,
                8,
            )
            .unwrap();
            a_fwd.merge(&b_fwd).unwrap();

            let mut a_rev = StreamingColumnIntegralAccumulator::new_half_pressure_chunked(
                mode,
                2,
                4,
                true,
                None,
                None,
                BoundSpec::None,
                BoundSpec::None,
                tc,
                8,
            )
            .unwrap();
            a_rev.merge(&b_rev).unwrap();
        }
    }

    #[test]
    fn test_validate_half_pressures_fast_and_slow_paths_parity() {
        let n_half = 5usize;
        let asc_prof = [0.0_f64, 20_000.0, 50_000.0, 80_000.0, 100_000.0];
        let desc_prof = [100_000.0_f64, 80_000.0, 50_000.0, 20_000.0, 0.0];

        // Empty n_half == 0 succeeds across 1D, flat, and strided layouts.
        validate_half_pressures_typed::<f64>(&[], true, 0, 0, 1, false).unwrap();
        validate_half_pressures_typed::<f64>(&[], false, 0, 2, 130, true).unwrap();

        // 1D validation runs even when ncol == 0.
        validate_half_pressures_typed(&asc_prof, true, n_half, 0, 1, false).unwrap();
        validate_half_pressures_typed(&desc_prof, true, n_half, 0, 1, true).unwrap();
        assert!(matches!(
            validate_half_pressures_typed(&asc_prof, true, n_half, 0, 1, true),
            Err(FullposError::InvalidArgument(_))
        ));

        for &reversed in &[false, true] {
            let prof = if reversed { desc_prof } else { asc_prof };
            // Multi-tile strided layout (n_outer = 2, n_inner = 200 -> 4 tiles per outer slice).
            let n_outer = 2usize;
            let n_inner = 200usize;
            let mut strided = vec![0.0_f64; n_outer * n_half * n_inner];
            let mut flat = vec![0.0_f64; n_inner * n_half];
            for o in 0..n_outer {
                for k in 0..n_half {
                    for i in 0..n_inner {
                        strided[(o * n_half + k) * n_inner + i] = prof[k];
                    }
                }
            }
            for j in 0..n_inner {
                for k in 0..n_half {
                    flat[j * n_half + k] = prof[k];
                }
            }

            // Clean fast path (f64 and f32).
            validate_half_pressures_typed(&strided, false, n_half, n_outer, n_inner, reversed)
                .unwrap();
            validate_half_pressures_typed(&flat, false, n_half, n_inner, 1, reversed).unwrap();
            let strided_f32: Vec<f32> = strided.iter().map(|&v| v as f32).collect();
            validate_half_pressures_typed(&strided_f32, false, n_half, n_outer, n_inner, reversed)
                .unwrap();

            // Valid NaN / +-Inf gaps in a late tile trigger slow path and still succeed.
            let mut with_gaps = strided.clone();
            let target_col = 135usize;
            with_gaps[(1 * n_half) * n_inner + target_col] = f64::NAN;
            with_gaps[(1 * n_half + 2) * n_inner + target_col] = f64::INFINITY;
            with_gaps[(1 * n_half + 4) * n_inner + target_col] = f64::NEG_INFINITY;
            validate_half_pressures_typed(&with_gaps, false, n_half, n_outer, n_inner, reversed)
                .unwrap();

            // Negative pressure at k == 0 and at k > 0 (after NaN at k == 0) must be rejected.
            let mut neg_k0 = strided.clone();
            neg_k0[target_col] = -1.0;
            assert!(matches!(
                validate_half_pressures_typed(&neg_k0, false, n_half, n_outer, n_inner, reversed),
                Err(FullposError::InvalidArgument(_))
            ));
            let mut neg_after_nan = strided.clone();
            neg_after_nan[target_col] = f64::NAN;
            neg_after_nan[2 * n_inner + target_col] = -5.0;
            assert!(matches!(
                validate_half_pressures_typed(
                    &neg_after_nan,
                    false,
                    n_half,
                    n_outer,
                    n_inner,
                    reversed
                ),
                Err(FullposError::InvalidArgument(_))
            ));

            // Inversion spanning a NaN gap must be rejected on both strided and flat layouts.
            let mut inv_across_nan = strided.clone();
            inv_across_nan[(1 * n_half + 2) * n_inner + target_col] = f64::NAN;
            inv_across_nan[(1 * n_half + 3) * n_inner + target_col] = prof[1];
            assert!(matches!(
                validate_half_pressures_typed(
                    &inv_across_nan,
                    false,
                    n_half,
                    n_outer,
                    n_inner,
                    reversed
                ),
                Err(FullposError::InvalidArgument(_))
            ));

            let mut flat_inv = flat.clone();
            flat_inv[target_col * n_half + 2] = f64::NAN;
            flat_inv[target_col * n_half + 3] = prof[1];
            assert!(matches!(
                validate_half_pressures_typed(&flat_inv, false, n_half, n_inner, 1, reversed),
                Err(FullposError::InvalidArgument(_))
            ));
        }
    }

    #[test]
    fn test_full_pressure_chunked_rejects_negative_nonmonotonic_and_cross_chunk_inversions() {
        let tc = ThermodynamicConstants::default();
        let mode = StreamingColumnIntegralMode::Generic {
            divide_by_g: true,
            skipna: false,
        };
        let vals_2 = [1.0_f64; 2];

        for dir in [StreamDirection::TopDown, StreamDirection::BottomUp] {
            // 1. Negative pressure (1D f64 & f32)
            let mut acc_neg = StreamingColumnIntegralAccumulator::new_full_pressure_chunked(
                mode,
                1,
                4,
                dir,
                None,
                None,
                BoundSpec::None,
                BoundSpec::None,
                tc,
                8,
            )
            .unwrap();
            let (ks, ke) = if dir == StreamDirection::TopDown {
                (0, 2)
            } else {
                (2, 4)
            };
            assert!(matches!(
                acc_neg.update_scalar_chunk::<f64, f64>(
                    ks,
                    ke,
                    &vals_2,
                    Some(&[-100.0_f64, 50_000.0]),
                    true,
                    1,
                    1,
                ),
                Err(FullposError::InvalidArgument(_))
            ));
            assert!(matches!(
                acc_neg.update_scalar_chunk::<f32, f32>(
                    ks,
                    ke,
                    &[1.0_f32; 2],
                    Some(&[10_000.0_f32, -5.0_f32]),
                    true,
                    1,
                    1,
                ),
                Err(FullposError::InvalidArgument(_))
            ));

            // 2. Intra-chunk non-monotonic pressure (reversal and equal adjacent)
            let mut acc_intra = StreamingColumnIntegralAccumulator::new_full_pressure_chunked(
                mode,
                1,
                4,
                dir,
                None,
                None,
                BoundSpec::None,
                BoundSpec::None,
                tc,
                8,
            )
            .unwrap();
            assert!(matches!(
                acc_intra.update_scalar_chunk::<f64, f64>(
                    0,
                    4,
                    &[1.0_f64; 4],
                    Some(&[10_000.0, 50_000.0, 30_000.0, 90_000.0]),
                    true,
                    1,
                    1,
                ),
                Err(FullposError::InvalidArgument(_))
            ));
            assert!(matches!(
                acc_intra.update_scalar_chunk::<f64, f64>(
                    0,
                    4,
                    &[1.0_f64; 4],
                    Some(&[10_000.0, 50_000.0, 50_000.0, 90_000.0]),
                    true,
                    1,
                    1,
                ),
                Err(FullposError::InvalidArgument(_))
            ));

            // 3. Cross-chunk inversion + atomicity (valid chunk after rejected chunk succeeds)
            let mut acc = StreamingColumnIntegralAccumulator::new_full_pressure_chunked(
                mode,
                1,
                4,
                dir,
                None,
                None,
                BoundSpec::None,
                BoundSpec::None,
                tc,
                8,
            )
            .unwrap();
            let (c1, c2, p1, p2_bad, p2_ok) = if dir == StreamDirection::TopDown {
                (
                    (0, 2),
                    (2, 4),
                    [10_000.0, 40_000.0],
                    [30_000.0, 80_000.0],
                    [70_000.0, 100_000.0],
                )
            } else {
                (
                    (2, 4),
                    (0, 2),
                    [70_000.0, 100_000.0],
                    [20_000.0, 80_000.0],
                    [10_000.0, 40_000.0],
                )
            };
            acc.update_scalar_chunk::<f64, f64>(c1.0, c1.1, &vals_2, Some(&p1), true, 1, 1)
                .unwrap();
            assert!(matches!(
                acc.update_scalar_chunk::<f64, f64>(c2.0, c2.1, &vals_2, Some(&p2_bad), true, 1, 1),
                Err(FullposError::InvalidArgument(_))
            ));
            // Failed update must leave accumulator state unchanged so a valid retry matches reference.
            assert_eq!(acc.levels_accumulated(), 2);
            acc.update_scalar_chunk::<f64, f64>(c2.0, c2.1, &vals_2, Some(&p2_ok), true, 1, 1)
                .unwrap();
            let StreamingColumnIntegralOutput::Generic(got) = acc.finalize().unwrap() else {
                panic!("expected Generic");
            };
            let mono = column_integral_strided(
                &[1.0_f64; 4],
                1,
                4,
                1,
                VerticalCoord::FullPressures {
                    p_full: &[10_000.0, 40_000.0, 70_000.0, 100_000.0],
                    is_1d: true,
                    ps: None,
                },
                BoundSpec::None,
                BoundSpec::None,
                ColumnIntegralConfig::default(),
            )
            .unwrap();
            assert_close_nan(&got, &mono, 1.0e-12, 1.0e-12);

            // 4. Reset clears col_dir so opposite-orientation pressure grid succeeds afterwards.
            acc.reset();
            let p_desc_1 = if dir == StreamDirection::TopDown {
                [100_000.0, 70_000.0]
            } else {
                [40_000.0, 10_000.0]
            };
            let p_desc_2 = if dir == StreamDirection::TopDown {
                [40_000.0, 10_000.0]
            } else {
                [100_000.0, 70_000.0]
            };
            acc.update_scalar_chunk::<f64, f64>(c1.0, c1.1, &vals_2, Some(&p_desc_1), true, 1, 1)
                .unwrap();
            acc.update_scalar_chunk::<f64, f64>(c2.0, c2.1, &vals_2, Some(&p_desc_2), true, 1, 1)
                .unwrap();
            let StreamingColumnIntegralOutput::Generic(got_desc) = acc.finalize().unwrap() else {
                panic!("expected Generic");
            };
            assert_close_nan(&got_desc, &mono, 1.0e-12, 1.0e-12);
        }

        // 5. 3D strided (n_outer=2, n_inner=3) with NaN gap and cross-chunk inversion on one column
        let n_outer = 2;
        let n_inner = 3;
        let ncol = n_outer * n_inner;
        let mut acc3 = StreamingColumnIntegralAccumulator::new_full_pressure_chunked(
            StreamingColumnIntegralMode::Generic {
                divide_by_g: true,
                skipna: true,
            },
            ncol,
            4,
            StreamDirection::TopDown,
            None,
            None,
            BoundSpec::None,
            BoundSpec::None,
            tc,
            8,
        )
        .unwrap();
        let est = acc3.estimate_memory_bytes(2).unwrap();
        assert!(est.state_bytes > 0);
        let v_chunk = vec![1.0_f64; ncol * 2];
        let mut p_c1 = vec![0.0_f64; ncol * 2];
        for o in 0..n_outer {
            for i in 0..n_inner {
                p_c1[o * 2 * n_inner + i] = 10_000.0;
                p_c1[o * 2 * n_inner + n_inner + i] = 40_000.0;
            }
        }
        // NaN gap at level 1 on column (o=1, i=2)
        p_c1[1 * 2 * n_inner + n_inner + 2] = f64::NAN;
        acc3.update_scalar_chunk::<f64, f64>(0, 2, &v_chunk, Some(&p_c1), false, n_outer, n_inner)
            .unwrap();

        let mut p_c2_bad = vec![0.0_f64; ncol * 2];
        for o in 0..n_outer {
            for i in 0..n_inner {
                p_c2_bad[o * 2 * n_inner + i] = 70_000.0;
                p_c2_bad[o * 2 * n_inner + n_inner + i] = 100_000.0;
            }
        }
        // Invert column (o=1, i=2) across the NaN gap (10_000 -> NaN -> 5_000 -> 20_000 reverses!)
        p_c2_bad[1 * 2 * n_inner + 2] = 5_000.0;
        p_c2_bad[1 * 2 * n_inner + n_inner + 2] = 20_000.0;
        assert!(matches!(
            acc3.update_scalar_chunk::<f64, f64>(
                2,
                4,
                &v_chunk,
                Some(&p_c2_bad),
                false,
                n_outer,
                n_inner,
            ),
            Err(FullposError::InvalidArgument(_))
        ));

        // 6. Empty grid (ncol == 0) with 1D p_full still validates cross-chunk inversion
        let mut acc_empty = StreamingColumnIntegralAccumulator::new_full_pressure_chunked(
            mode,
            0,
            4,
            StreamDirection::TopDown,
            None,
            None,
            BoundSpec::None,
            BoundSpec::None,
            tc,
            8,
        )
        .unwrap();
        acc_empty
            .update_scalar_chunk::<f64, f64>(0, 2, &[], Some(&[10_000.0, 40_000.0]), true, 0, 1)
            .unwrap();
        assert!(matches!(
            acc_empty.update_scalar_chunk::<f64, f64>(
                2,
                4,
                &[],
                Some(&[30_000.0, 80_000.0]),
                true,
                0,
                1,
            ),
            Err(FullposError::InvalidArgument(_))
        ));
    }

    #[test]
    fn test_half_pressure_chunked_cross_chunk_seam_inversions_and_atomicity() {
        let tc = ThermodynamicConstants::default();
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

        for p_is_1d in [true, false] {
            for reversed in [false, true] {
                let (p1, p2_bad, p2_ok) = if !reversed {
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
                let ones = vec![1.0_f64; ncol * 2];

                // Scalar mode
                let mut acc_s = StreamingColumnIntegralAccumulator::new_half_pressure_chunked(
                    StreamingColumnIntegralMode::Generic {
                        divide_by_g: true,
                        skipna: false,
                    },
                    ncol,
                    4,
                    reversed,
                    None,
                    None,
                    BoundSpec::None,
                    BoundSpec::None,
                    tc,
                    8,
                )
                .unwrap();
                let mem0 = acc_s.estimate_memory_bytes(2).unwrap().state_bytes;
                acc_s
                    .update_scalar_chunk::<f64, f64>(
                        0,
                        2,
                        &ones,
                        Some(&p1_buf),
                        p_is_1d,
                        n_outer,
                        n_inner,
                    )
                    .unwrap();
                let mem1 = acc_s.estimate_memory_bytes(2).unwrap().state_bytes;
                assert!(mem1 > mem0);
                assert!(matches!(
                    acc_s.update_scalar_chunk::<f64, f64>(
                        2,
                        4,
                        &ones,
                        Some(&p2_bad_buf),
                        p_is_1d,
                        n_outer,
                        n_inner,
                    ),
                    Err(FullposError::InvalidArgument(_))
                ));
                // Atomicity: valid retry succeeds and coalesces spans
                assert_eq!(acc_s.levels_accumulated(), 2);
                acc_s
                    .update_scalar_chunk::<f64, f64>(
                        2,
                        4,
                        &ones,
                        Some(&p2_ok_buf),
                        p_is_1d,
                        n_outer,
                        n_inner,
                    )
                    .unwrap();
                let mem2 = acc_s.estimate_memory_bytes(2).unwrap().state_bytes;
                let expected_scratch = if p_is_1d {
                    0
                } else {
                    (ncol * std::mem::size_of::<f64>()) as u64
                };
                assert_eq!(mem2, mem1 + expected_scratch);
                let StreamingColumnIntegralOutput::Generic(got_s) = acc_s.finalize().unwrap()
                else {
                    panic!("expected Generic");
                };
                for &v in &got_s {
                    assert!((v - 100_000.0 / tc.g).abs() < 1.0e-9);
                }
                acc_s.reset();
                assert_eq!(acc_s.estimate_memory_bytes(2).unwrap().state_bytes, mem0);

                // IVT mode
                let mut acc_ivt = StreamingColumnIntegralAccumulator::new_half_pressure_chunked(
                    StreamingColumnIntegralMode::Ivt { skipna: false },
                    ncol,
                    4,
                    reversed,
                    None,
                    None,
                    BoundSpec::None,
                    BoundSpec::None,
                    tc,
                    8,
                )
                .unwrap();
                acc_ivt
                    .update_ivt_chunk::<f64, f64>(
                        0,
                        2,
                        &ones,
                        &ones,
                        &ones,
                        Some(&p1_buf),
                        p_is_1d,
                        n_outer,
                        n_inner,
                    )
                    .unwrap();
                assert!(matches!(
                    acc_ivt.update_ivt_chunk::<f64, f64>(
                        2,
                        4,
                        &ones,
                        &ones,
                        &ones,
                        Some(&p2_bad_buf),
                        p_is_1d,
                        n_outer,
                        n_inner,
                    ),
                    Err(FullposError::InvalidArgument(_))
                ));

                // ColumnEnergy mode (explicit phi so any chunk order is allowed)
                let t_c = vec![280.0_f64; ncol * 2];
                let q_c = vec![0.005_f64; ncol * 2];
                let phi_c = vec![5_000.0_f64; ncol * 2];
                let mut acc_ce = StreamingColumnIntegralAccumulator::new_half_pressure_chunked(
                    StreamingColumnIntegralMode::ColumnEnergy {
                        has_q: true,
                        has_ke: false,
                        skipna: false,
                    },
                    ncol,
                    4,
                    reversed,
                    None,
                    None,
                    BoundSpec::None,
                    BoundSpec::None,
                    tc,
                    8,
                )
                .unwrap();
                acc_ce
                    .update_energy_chunk::<f64, f64, f64>(
                        0,
                        2,
                        &t_c,
                        Some(&q_c),
                        Some(&phi_c),
                        None,
                        None,
                        Some(&p1_buf),
                        p_is_1d,
                        n_outer,
                        n_inner,
                    )
                    .unwrap();
                assert!(matches!(
                    acc_ce.update_energy_chunk::<f64, f64, f64>(
                        2,
                        4,
                        &t_c,
                        Some(&q_c),
                        Some(&phi_c),
                        None,
                        None,
                        Some(&p2_bad_buf),
                        p_is_1d,
                        n_outer,
                        n_inner,
                    ),
                    Err(FullposError::InvalidArgument(_))
                ));
            }
        }

        // Separated out-of-order spans require strict inequality (`left_hi < right_lo`)
        let mut acc_sep = StreamingColumnIntegralAccumulator::new_half_pressure_chunked(
            StreamingColumnIntegralMode::Generic {
                divide_by_g: true,
                skipna: true,
            },
            1,
            3,
            false,
            None,
            None,
            BoundSpec::None,
            BoundSpec::None,
            tc,
            8,
        )
        .unwrap();
        acc_sep
            .update_scalar_chunk::<f64, f64>(0, 1, &[1.0], Some(&[10_000.0, 50_000.0]), true, 1, 1)
            .unwrap();
        // Equal boundary on separated span [2, 3) must fail
        assert!(matches!(
            acc_sep.update_scalar_chunk::<f64, f64>(
                2,
                3,
                &[1.0],
                Some(&[50_000.0, 90_000.0]),
                true,
                1,
                1,
            ),
            Err(FullposError::InvalidArgument(_))
        ));
        // Strictly greater boundary on separated span [2, 3) succeeds
        acc_sep
            .update_scalar_chunk::<f64, f64>(2, 3, &[1.0], Some(&[60_000.0, 90_000.0]), true, 1, 1)
            .unwrap();
        // Filling the middle [1, 2) with valid pressures succeeds
        acc_sep
            .update_scalar_chunk::<f64, f64>(1, 2, &[1.0], Some(&[50_000.0, 60_000.0]), true, 1, 1)
            .unwrap();
    }

    #[test]
    fn test_half_pressure_chunked_merge_seam_validation() {
        let tc = ThermodynamicConstants::default();
        let mode = StreamingColumnIntegralMode::Generic {
            divide_by_g: true,
            skipna: false,
        };
        let mut left = StreamingColumnIntegralAccumulator::new_half_pressure_chunked(
            mode,
            2,
            4,
            false,
            None,
            None,
            BoundSpec::None,
            BoundSpec::None,
            tc,
            8,
        )
        .unwrap();
        let mut right_bad = StreamingColumnIntegralAccumulator::new_half_pressure_chunked(
            mode,
            2,
            4,
            false,
            None,
            None,
            BoundSpec::None,
            BoundSpec::None,
            tc,
            8,
        )
        .unwrap();
        let mut right_ok = StreamingColumnIntegralAccumulator::new_half_pressure_chunked(
            mode,
            2,
            4,
            false,
            None,
            None,
            BoundSpec::None,
            BoundSpec::None,
            tc,
            8,
        )
        .unwrap();

        let ones = [1.0_f64; 4];
        left.update_scalar_chunk::<f64, f64>(
            0,
            2,
            &ones,
            Some(&[0.0, 25_000.0, 50_000.0]),
            true,
            2,
            1,
        )
        .unwrap();
        right_bad
            .update_scalar_chunk::<f64, f64>(
                2,
                4,
                &ones,
                Some(&[40_000.0, 70_000.0, 100_000.0]),
                true,
                2,
                1,
            )
            .unwrap();
        right_ok
            .update_scalar_chunk::<f64, f64>(
                2,
                4,
                &ones,
                Some(&[50_000.0, 75_000.0, 100_000.0]),
                true,
                2,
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
        let StreamingColumnIntegralOutput::Generic(got) = left.finalize().unwrap() else {
            panic!("expected Generic");
        };
        for &v in &got {
            assert!((v - 100_000.0 / tc.g).abs() < 1.0e-9);
        }
    }

    #[test]
    fn test_full_pressure_chunked_poisoned_nan_bound_and_1d_seam_tracking() {
        let tc = ThermodynamicConstants::default();

        // (a) skipna=false with nan0 != 0 from NaN value must still track pressure monotonicity
        // across chunks and reject the 300 -> 250 seam inversion.
        let mode_strict = StreamingColumnIntegralMode::Generic {
            divide_by_g: true,
            skipna: false,
        };
        let mut acc_vnan = StreamingColumnIntegralAccumulator::new_full_pressure_chunked(
            mode_strict,
            1,
            5,
            StreamDirection::TopDown,
            None,
            None,
            BoundSpec::None,
            BoundSpec::None,
            tc,
            8,
        )
        .unwrap();
        acc_vnan
            .update_scalar_chunk::<f64, f64>(
                0,
                3,
                &[f64::NAN, 1.0, 1.0],
                Some(&[100.0, 200.0, 300.0]),
                false,
                1,
                1,
            )
            .unwrap();
        let err = acc_vnan
            .update_scalar_chunk::<f64, f64>(3, 5, &[1.0, 1.0], Some(&[250.0, 400.0]), false, 1, 1)
            .unwrap_err();
        assert!(matches!(err, FullposError::InvalidArgument(_)));
        assert!(
            err.to_string().contains("300 -> 250"),
            "unexpected error: {err}"
        );

        // (b) skipna=false with leading NaN pressure must still track subsequent finite pressures.
        let mut acc_pnan = StreamingColumnIntegralAccumulator::new_full_pressure_chunked(
            mode_strict,
            1,
            5,
            StreamDirection::TopDown,
            None,
            None,
            BoundSpec::None,
            BoundSpec::None,
            tc,
            8,
        )
        .unwrap();
        acc_pnan
            .update_scalar_chunk::<f64, f64>(
                0,
                3,
                &[1.0, 1.0, 1.0],
                Some(&[f64::NAN, 100.0, 200.0]),
                false,
                1,
                1,
            )
            .unwrap();
        let err = acc_pnan
            .update_scalar_chunk::<f64, f64>(3, 5, &[1.0, 1.0], Some(&[50.0, 20.0]), false, 1, 1)
            .unwrap_err();
        assert!(matches!(err, FullposError::InvalidArgument(_)));
        assert!(
            err.to_string().contains("200 -> 50"),
            "unexpected error: {err}"
        );

        // (c) Per-column NaN bound (bounds.weight == None) with skipna=true must still advance
        // pressure seam state and reject inversions on that column.
        let mode_skipna = StreamingColumnIntegralMode::Generic {
            divide_by_g: true,
            skipna: true,
        };
        let mut acc_bound = StreamingColumnIntegralAccumulator::new_full_pressure_chunked(
            mode_skipna,
            2,
            5,
            StreamDirection::TopDown,
            None,
            None,
            BoundSpec::PerColumn(&[f64::NAN, 50.0]),
            BoundSpec::None,
            tc,
            8,
        )
        .unwrap();
        acc_bound
            .update_scalar_chunk::<f64, f64>(
                0,
                3,
                &[1.0; 6],
                Some(&[100.0, 200.0, 300.0, 100.0, 200.0, 300.0]),
                false,
                2,
                1,
            )
            .unwrap();
        let err = acc_bound
            .update_scalar_chunk::<f64, f64>(
                3,
                5,
                &[1.0; 4],
                Some(&[250.0, 400.0, 350.0, 400.0]),
                false,
                2,
                1,
            )
            .unwrap_err();
        assert!(matches!(err, FullposError::InvalidArgument(_)));
        assert!(
            err.to_string().contains("300 -> 250"),
            "unexpected error: {err}"
        );

        // (d) p_is_1d=true with ncol > 0 and poisoned col 0 must validate via 1D seam state
        // and report accurate prev -> cur values.
        let mut acc_1d = StreamingColumnIntegralAccumulator::new_full_pressure_chunked(
            mode_strict,
            2,
            5,
            StreamDirection::TopDown,
            None,
            None,
            BoundSpec::None,
            BoundSpec::None,
            tc,
            8,
        )
        .unwrap();
        acc_1d
            .update_scalar_chunk::<f64, f64>(
                0,
                3,
                &[f64::NAN, 1.0, 1.0, 1.0, 1.0, 1.0],
                Some(&[100.0, 200.0, 300.0]),
                true,
                2,
                1,
            )
            .unwrap();
        let err = acc_1d
            .update_scalar_chunk::<f64, f64>(3, 5, &[1.0; 4], Some(&[250.0, 400.0]), true, 2, 1)
            .unwrap_err();
        assert!(matches!(err, FullposError::InvalidArgument(_)));
        assert!(
            err.to_string().contains("300 -> 250"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn test_half_pressure_edge_provenance_distinct_interfaces_and_out_of_order() {
        let tc = ThermodynamicConstants::default();
        let mode = StreamingColumnIntegralMode::Generic {
            divide_by_g: true,
            skipna: true,
        };
        let make_half = |ncol: usize, nlev: usize, reversed: bool| {
            StreamingColumnIntegralAccumulator::new_half_pressure_chunked(
                mode,
                ncol,
                nlev,
                reversed,
                None,
                None,
                BoundSpec::None,
                BoundSpec::None,
                tc,
                8,
            )
            .unwrap()
        };
        let ones2 = [1.0_f64; 2];

        // 1. Distinct-interface equal pressures must be rejected even on adjacent spans (1D, both directions).
        for (reversed, p0, p1) in [
            (false, [100.0, 200.0, f64::NAN], [200.0, 400.0, 500.0]),
            (false, [100.0, 200.0, 300.0], [f64::NAN, 300.0, 500.0]),
            (true, [500.0, 400.0, f64::NAN], [400.0, 200.0, 100.0]),
            (true, [500.0, 400.0, 300.0], [f64::NAN, 300.0, 100.0]),
        ] {
            let mut acc = make_half(1, 4, reversed);
            acc.update_scalar_chunk::<f64, f64>(0, 2, &ones2, Some(&p0), true, 1, 1)
                .unwrap();
            assert!(
                matches!(
                    acc.update_scalar_chunk::<f64, f64>(2, 4, &ones2, Some(&p1), true, 1, 1),
                    Err(FullposError::InvalidArgument(_))
                ),
                "expected reject for reversed={reversed} p0={p0:?} p1={p1:?}"
            );
        }

        // 2. Shared-interface equal pressures on adjacent spans must pass.
        for (reversed, p0, p1) in [
            (false, [100.0, 200.0, 300.0], [300.0, 400.0, 500.0]),
            (true, [500.0, 400.0, 300.0], [300.0, 200.0, 100.0]),
        ] {
            let mut acc = make_half(1, 4, reversed);
            acc.update_scalar_chunk::<f64, f64>(0, 2, &ones2, Some(&p0), true, 1, 1)
                .unwrap();
            acc.update_scalar_chunk::<f64, f64>(2, 4, &ones2, Some(&p1), true, 1, 1)
                .unwrap();
        }

        // 3. N-D mixed column: col 0 shares interface 300==300, col 1 has distinct interface 200==200.
        let mut acc_nd = make_half(2, 4, false);
        acc_nd
            .update_scalar_chunk::<f64, f64>(
                0,
                2,
                &[1.0; 4],
                Some(&[100.0, 200.0, 300.0, 100.0, 200.0, f64::NAN]),
                false,
                2,
                1,
            )
            .unwrap();
        assert!(matches!(
            acc_nd.update_scalar_chunk::<f64, f64>(
                2,
                4,
                &[1.0; 4],
                Some(&[300.0, 400.0, 500.0, 200.0, 400.0, 500.0]),
                false,
                2,
                1,
            ),
            Err(FullposError::InvalidArgument(_))
        ));

        // 4. All-NaN middle span [2,4) must reject equal pressures 300==300 regardless of ingestion order.
        let p_nan = [f64::NAN; 3];
        let p_a = [100.0, 200.0, 300.0];
        let p_c_eq = [300.0, 400.0, 500.0];

        // Sequential [0,2) -> [2,4) -> [4,6)
        let mut acc_seq = make_half(1, 6, false);
        acc_seq
            .update_scalar_chunk::<f64, f64>(0, 2, &ones2, Some(&p_a), true, 1, 1)
            .unwrap();
        acc_seq
            .update_scalar_chunk::<f64, f64>(2, 4, &ones2, Some(&p_nan), true, 1, 1)
            .unwrap();
        assert!(matches!(
            acc_seq.update_scalar_chunk::<f64, f64>(4, 6, &ones2, Some(&p_c_eq), true, 1, 1),
            Err(FullposError::InvalidArgument(_))
        ));

        // Reverse-coalesced [2,4) -> [0,2) -> [4,6)
        let mut acc_rev = make_half(1, 6, false);
        acc_rev
            .update_scalar_chunk::<f64, f64>(2, 4, &ones2, Some(&p_nan), true, 1, 1)
            .unwrap();
        acc_rev
            .update_scalar_chunk::<f64, f64>(0, 2, &ones2, Some(&p_a), true, 1, 1)
            .unwrap();
        assert!(matches!(
            acc_rev.update_scalar_chunk::<f64, f64>(4, 6, &ones2, Some(&p_c_eq), true, 1, 1),
            Err(FullposError::InvalidArgument(_))
        ));

        // Out-of-order [0,2) -> [4,6) -> [2,4)
        let mut acc_ooo_eq = make_half(1, 6, false);
        acc_ooo_eq
            .update_scalar_chunk::<f64, f64>(0, 2, &ones2, Some(&p_a), true, 1, 1)
            .unwrap();
        assert!(matches!(
            acc_ooo_eq.update_scalar_chunk::<f64, f64>(4, 6, &ones2, Some(&p_c_eq), true, 1, 1),
            Err(FullposError::InvalidArgument(_))
        ));

        // Out-of-order [0,2) -> [4,6) -> [2,4) with interior-only middle span [NaN, 350, NaN] must reject 350==350.
        let mut acc_ooo_mid = make_half(1, 6, false);
        acc_ooo_mid
            .update_scalar_chunk::<f64, f64>(0, 2, &ones2, Some(&p_a), true, 1, 1)
            .unwrap();
        acc_ooo_mid
            .update_scalar_chunk::<f64, f64>(4, 6, &ones2, Some(&[350.0, 400.0, 500.0]), true, 1, 1)
            .unwrap();
        assert!(matches!(
            acc_ooo_mid.update_scalar_chunk::<f64, f64>(
                2,
                4,
                &ones2,
                Some(&[f64::NAN, 350.0, f64::NAN]),
                true,
                1,
                1,
            ),
            Err(FullposError::InvalidArgument(_))
        ));
        // Valid shared-interface middle chunk [300, 320, 350] succeeds.
        acc_ooo_mid
            .update_scalar_chunk::<f64, f64>(2, 4, &ones2, Some(&[300.0, 320.0, 350.0]), true, 1, 1)
            .unwrap();
        assert_eq!(acc_ooo_mid.levels_accumulated(), 6);

        // 5. Merge of coalesced [0,4) (trailing all-NaN) with [4,6) starting at 300 must reject.
        let mut left = make_half(1, 6, false);
        left.update_scalar_chunk::<f64, f64>(0, 2, &ones2, Some(&p_a), true, 1, 1)
            .unwrap();
        left.update_scalar_chunk::<f64, f64>(2, 4, &ones2, Some(&p_nan), true, 1, 1)
            .unwrap();
        let mut right = make_half(1, 6, false);
        right
            .update_scalar_chunk::<f64, f64>(4, 6, &ones2, Some(&p_c_eq), true, 1, 1)
            .unwrap();
        assert!(matches!(
            left.merge(&right),
            Err(FullposError::InvalidArgument(_))
        ));
    }

    #[test]
    fn test_half_pressure_inplace_nonfinite_edge_cannot_bypass_seam_inversion() {
        let tc = ThermodynamicConstants::default();
        let mode = StreamingColumnIntegralMode::Generic {
            divide_by_g: true,
            skipna: true,
        };
        let make_half = |ncol: usize, nlev: usize, reversed: bool| {
            StreamingColumnIntegralAccumulator::new_half_pressure_chunked(
                mode,
                ncol,
                nlev,
                reversed,
                None,
                None,
                BoundSpec::None,
                BoundSpec::None,
                tc,
                8,
            )
            .unwrap()
        };

        // Append N-D fast path: leading +Inf (!reversed) or -Inf (reversed) must NOT bypass seam inversion.
        for (reversed, p0, p1_bad) in [
            (
                false,
                [100.0, 150.0, 200.0, 100.0, 150.0, 200.0],
                [f64::INFINITY, 50.0, 300.0, 200.0, 250.0, 300.0],
            ),
            (
                true,
                [300.0, 250.0, 200.0, 300.0, 250.0, 200.0],
                [f64::NEG_INFINITY, 250.0, 100.0, 200.0, 150.0, 100.0],
            ),
        ] {
            let mut acc = make_half(2, 4, reversed);
            acc.update_scalar_chunk::<f64, f64>(0, 2, &[1.0; 4], Some(&p0), false, 2, 1)
                .unwrap();
            assert!(
                matches!(
                    acc.update_scalar_chunk::<f64, f64>(
                        2,
                        4,
                        &[1.0; 4],
                        Some(&p1_bad),
                        false,
                        2,
                        1
                    ),
                    Err(FullposError::InvalidArgument(_))
                ),
                "append non-finite bypass for reversed={reversed}"
            );
        }

        // Prepend N-D fast path: trailing -Inf (!reversed) or +Inf (reversed) must NOT bypass seam inversion.
        for (reversed, p1, p0_bad) in [
            (
                false,
                [200.0, 250.0, 300.0, 200.0, 250.0, 300.0],
                [100.0, 250.0, f64::NEG_INFINITY, 100.0, 150.0, 200.0],
            ),
            (
                true,
                [200.0, 150.0, 100.0, 200.0, 150.0, 100.0],
                [300.0, 150.0, f64::INFINITY, 300.0, 250.0, 200.0],
            ),
        ] {
            let mut acc = make_half(2, 4, reversed);
            acc.update_scalar_chunk::<f64, f64>(2, 4, &[1.0; 4], Some(&p1), false, 2, 1)
                .unwrap();
            assert!(
                matches!(
                    acc.update_scalar_chunk::<f64, f64>(
                        0,
                        2,
                        &[1.0; 4],
                        Some(&p0_bad),
                        false,
                        2,
                        1
                    ),
                    Err(FullposError::InvalidArgument(_))
                ),
                "prepend non-finite bypass for reversed={reversed}"
            );
        }

        // Axis-0 (n_outer=1, n_inner=2) strided append with leading +Inf must also reject.
        let mut acc_strided = make_half(2, 4, false);
        acc_strided
            .update_scalar_chunk::<f64, f64>(
                0,
                2,
                &[1.0; 4],
                Some(&[100.0, 100.0, 150.0, 150.0, 200.0, 200.0]),
                false,
                1,
                2,
            )
            .unwrap();
        assert!(matches!(
            acc_strided.update_scalar_chunk::<f64, f64>(
                2,
                4,
                &[1.0; 4],
                Some(&[f64::INFINITY, 200.0, 50.0, 250.0, 300.0, 300.0]),
                false,
                1,
                2,
            ),
            Err(FullposError::InvalidArgument(_))
        ));
    }

    #[test]
    fn test_zero_pressure_top_after_nan_interface_parity() {
        let tc = ThermodynamicConstants::default();
        let mode = StreamingColumnIntegralMode::ColumnEnergy {
            has_q: true,
            has_ke: true,
            skipna: true,
        };
        let nlev = 4_usize;
        let ncol = 2_usize;
        let phis = [1_200.0_f64, 500.0];
        let ps_vals = [100_000.0_f64, 95_000.0];

        let p_fwd_1d = [f64::NAN, 0.0, 25_000.0, 60_000.0, 100_000.0];
        let t_fwd_col0 = [210.0, 225.0, 255.0, 288.0];
        let t_fwd_col1 = [215.0, 232.0, 260.0, 292.0];
        let q_fwd_col0 = [1e-5, 5e-4, 4e-3, 1.1e-2];
        let q_fwd_col1 = [2e-5, 7e-4, 5e-3, 1.3e-2];
        let u_fwd_col0 = [18.0, 14.0, 9.0, 4.0];
        let u_fwd_col1 = [15.0, 11.0, 7.0, 3.0];
        let v_fwd_col0 = [5.0, 4.0, 3.0, 1.0];
        let v_fwd_col1 = [4.0, 3.0, 2.0, 0.5];

        let build_layout = |c0: &[f64], c1: &[f64], reversed: bool, n_inner: usize| -> Vec<f64> {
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

        for reversed in [false, true] {
            let p_1d: Vec<f64> = if reversed {
                p_fwd_1d.iter().copied().rev().collect()
            } else {
                p_fwd_1d.to_vec()
            };
            for (n_outer, n_inner) in [(ncol, 1_usize), (1_usize, ncol)] {
                let t_all = build_layout(&t_fwd_col0, &t_fwd_col1, reversed, n_inner);
                let q_all = build_layout(&q_fwd_col0, &q_fwd_col1, reversed, n_inner);
                let u_all = build_layout(&u_fwd_col0, &u_fwd_col1, reversed, n_inner);
                let v_all = build_layout(&v_fwd_col0, &v_fwd_col1, reversed, n_inner);
                let p_nd = build_layout(&p_fwd_1d, &p_fwd_1d, reversed, n_inner);

                for p_is_1d in [true, false] {
                    for use_ps in [false, true] {
                        let ps_opt = if use_ps { Some(&ps_vals[..]) } else { None };
                        let mono = diagnose_column_energy_strided(
                            &t_all,
                            Some(&q_all),
                            None,
                            Some(&u_all),
                            Some(&v_all),
                            BoundSpec::PerColumn(&phis),
                            n_outer,
                            nlev,
                            n_inner,
                            VerticalCoord::HalfPressures {
                                p_half: &p_nd,
                                is_1d: false,
                                ps: ps_opt,
                            },
                            BoundSpec::None,
                            BoundSpec::None,
                            true,
                        )
                        .unwrap();

                        let mut acc =
                            StreamingColumnIntegralAccumulator::new_half_pressure_chunked(
                                mode,
                                ncol,
                                nlev,
                                reversed,
                                ps_opt,
                                Some(&phis),
                                BoundSpec::None,
                                BoundSpec::None,
                                tc,
                                8,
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
                                        out.extend_from_slice(&arr[j * nlev + ks..j * nlev + ke]);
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
                                        &p_nd[j * (nlev + 1) + ks..=j * (nlev + 1) + ke],
                                    );
                                }
                                out
                            } else {
                                p_nd[ks * n_inner..(ke + 1) * n_inner].to_vec()
                            };
                            acc.update_energy_chunk::<f64, f64, f64>(
                                ks,
                                ke,
                                &slice_var(&t_all),
                                Some(&slice_var(&q_all)),
                                None,
                                Some(&slice_var(&u_all)),
                                Some(&slice_var(&v_all)),
                                Some(&p_chunk),
                                p_is_1d,
                                n_outer,
                                n_inner,
                            )
                            .unwrap();
                        }

                        let StreamingColumnIntegralOutput::ColumnEnergy(got) =
                            acc.finalize().unwrap()
                        else {
                            panic!("expected ColumnEnergy");
                        };
                        assert_close_nan(&got.dse, &mono.dse, 1e-12, 1e-9);
                        assert_close_nan(
                            got.mse.as_ref().unwrap(),
                            mono.mse.as_ref().unwrap(),
                            1e-12,
                            1e-9,
                        );
                        assert_close_nan(
                            got.ke.as_ref().unwrap(),
                            mono.ke.as_ref().unwrap(),
                            1e-12,
                            1e-9,
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn test_underground_finite_t_below_nan_gap_parity() {
        let tc = ThermodynamicConstants::default();
        let mode = StreamingColumnIntegralMode::ColumnEnergy {
            has_q: true,
            has_ke: false,
            skipna: true,
        };
        let nlev = 5_usize;
        let ncol = 2_usize;
        let phis = [800.0_f64, 1_500.0];
        let ps = [85_000.0_f64, 85_000.0];

        // Level 4 ([90_000, 105_000]) is underground (lo >= ps).
        // Col 0: finite underground T (298 K) beneath a NaN gap at level 3 ([80_000, 90_000]).
        // Col 1: NaN underground T must NOT open a pending gap or alter phi_b; finite T at level 3
        //        interpolates across a NaN gap at level 2.
        let p_fwd_1d = [10_000.0, 30_000.0, 55_000.0, 80_000.0, 90_000.0, 105_000.0];
        let t_fwd_col0 = [220.0, 248.0, 272.0, f64::NAN, 298.0];
        let t_fwd_col1 = [222.0, 250.0, f64::NAN, 288.0, f64::NAN];
        let q_fwd_col0 = [1e-4, 1e-3, 5e-3, 9e-3, 1.2e-2];
        let q_fwd_col1 = [2e-4, 1.5e-3, 6e-3, 1.0e-2, 1.1e-2];

        let build_layout = |c0: &[f64], c1: &[f64], reversed: bool, n_inner: usize| -> Vec<f64> {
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

        for reversed in [false, true] {
            let p_1d: Vec<f64> = if reversed {
                p_fwd_1d.iter().copied().rev().collect()
            } else {
                p_fwd_1d.to_vec()
            };
            for (n_outer, n_inner) in [(ncol, 1_usize), (1_usize, ncol)] {
                let t_all = build_layout(&t_fwd_col0, &t_fwd_col1, reversed, n_inner);
                let q_all = build_layout(&q_fwd_col0, &q_fwd_col1, reversed, n_inner);

                let mono = diagnose_column_energy_strided(
                    &t_all,
                    Some(&q_all),
                    None,
                    None,
                    None,
                    BoundSpec::PerColumn(&phis),
                    n_outer,
                    nlev,
                    n_inner,
                    VerticalCoord::HalfPressures {
                        p_half: &p_1d,
                        is_1d: true,
                        ps: Some(&ps),
                    },
                    BoundSpec::None,
                    BoundSpec::None,
                    true,
                )
                .unwrap();

                let mut acc = StreamingColumnIntegralAccumulator::new_half_pressure_chunked(
                    mode,
                    ncol,
                    nlev,
                    reversed,
                    Some(&ps),
                    Some(&phis),
                    BoundSpec::None,
                    BoundSpec::None,
                    tc,
                    8,
                )
                .unwrap();

                let chunks: [(usize, usize); 2] = if !reversed {
                    [(3, 5), (0, 3)]
                } else {
                    [(0, 2), (2, 5)]
                };
                for (ks, ke) in chunks {
                    let cl = ke - ks;
                    let slice_var = |arr: &[f64]| -> Vec<f64> {
                        if n_inner == 1 {
                            let mut out = Vec::with_capacity(ncol * cl);
                            for j in 0..ncol {
                                out.extend_from_slice(&arr[j * nlev + ks..j * nlev + ke]);
                            }
                            out
                        } else {
                            arr[ks * n_inner..ke * n_inner].to_vec()
                        }
                    };
                    acc.update_energy_chunk::<f64, f64, f64>(
                        ks,
                        ke,
                        &slice_var(&t_all),
                        Some(&slice_var(&q_all)),
                        None,
                        None,
                        None,
                        Some(&p_1d[ks..=ke]),
                        true,
                        n_outer,
                        n_inner,
                    )
                    .unwrap();
                }

                let StreamingColumnIntegralOutput::ColumnEnergy(got) = acc.finalize().unwrap()
                else {
                    panic!("expected ColumnEnergy");
                };
                assert_close_nan(&got.dse, &mono.dse, 1e-12, 1e-9);
                assert_close_nan(
                    got.mse.as_ref().unwrap(),
                    mono.mse.as_ref().unwrap(),
                    1e-12,
                    1e-9,
                );
            }
        }
    }
}
