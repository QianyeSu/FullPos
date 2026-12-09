//! Stateful cross-chunk column integral accumulators (`column_integral`, `diagnose_tcwv`,
//! `diagnose_ivt`, `diagnose_column_energy`, and chunked geopotential reconstruction).

use fullpos_core::{FullposError, FullposFloat, Result};

use crate::column_integral::{BoundSpec, ColumnEnergyResult, ColumnIntegralConfig};
use crate::constants::{
    use_default_thermo, DefaultThermo, ThermoConstSource, ThermodynamicConstants,
};
use crate::stream_state::{
    ensure_not_consumed, eval_gphpre_layer_fast, reset_vec_with, ChunkSeamState,
    HydrostaticStreamState, MergeableAccumulator, StreamDirection, StreamingAccumulator,
    StreamingMemoryEstimate,
};

#[inline(always)]
fn fmin_fast(a: f64, b: f64) -> f64 {
    if a < b {
        a
    } else {
        b
    }
}

#[inline(always)]
fn fmax_fast(a: f64, b: f64) -> f64 {
    if a > b {
        a
    } else {
        b
    }
}

#[inline(always)]
fn layer_overlap(p_lo: f64, p_hi: f64, eff_top: f64, eff_bot: f64) -> f64 {
    let a = fmax_fast(p_lo, eff_top);
    let b = fmin_fast(p_hi, eff_bot);
    fmax_fast(b - a, 0.0)
}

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
        hydro: Option<HydrostaticStreamState>,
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
        reversed: Option<bool>,
        deferred_is_first: bool,
    },
}

#[derive(Debug, Clone)]
enum StoredBound {
    None,
    Scalar(f64),
    PerColumn(Vec<f64>),
}

impl StoredBound {
    fn from_spec(spec: BoundSpec<'_>, ncol: usize, label: &str) -> Result<Self> {
        match spec {
            BoundSpec::None => Ok(Self::None),
            BoundSpec::Scalar(v) => {
                if v.is_finite() && v < 0.0 {
                    return Err(FullposError::InvalidArgument(format!(
                        "{label}: pressure bound must be non-negative, got {v}"
                    )));
                }
                Ok(Self::Scalar(v))
            }
            BoundSpec::PerColumn(s) => {
                if s.len() != ncol {
                    return Err(FullposError::DimensionMismatch {
                        expected: format!("{label} len {ncol}"),
                        actual: s.len().to_string(),
                    });
                }
                for (j, &v) in s.iter().enumerate() {
                    if v.is_finite() && v < 0.0 {
                        return Err(FullposError::InvalidArgument(format!(
                            "{label}: pressure bound must be non-negative at column {j}, got {v}"
                        )));
                    }
                }
                Ok(Self::PerColumn(s.to_vec()))
            }
        }
    }

    #[inline]
    fn get(&self, col: usize) -> Option<f64> {
        match self {
            Self::None => None,
            Self::Scalar(v) => Some(*v),
            Self::PerColumn(s) => Some(s[col]),
        }
    }

    #[inline]
    fn is_none(&self) -> bool {
        matches!(self, Self::None)
    }

    fn memory_bytes(&self) -> u64 {
        match self {
            Self::PerColumn(v) => (v.len() as u64).saturating_mul(8),
            _ => 0,
        }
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
    acc0: Vec<f64>,
    acc1: Vec<f64>,
    acc2: Vec<f64>,
    any0: Vec<u8>,
    any1: Vec<u8>,
    any2: Vec<u8>,
    nan0: Vec<u8>,
    nan1: Vec<u8>,
    nan2: Vec<u8>,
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
        let first = p_half_1d[0].to_f64();
        let last = p_half_1d[nlev].to_f64();
        if !first.is_finite() || !last.is_finite() || first < 0.0 || last < 0.0 || first == last {
            return Err(FullposError::InvalidArgument(
                "1D half-level pressures must be finite, non-negative, and strictly monotonic"
                    .to_string(),
            ));
        }
        let reversed = last < first;
        let mut prev = first;
        for (k, p) in p_half_1d.iter().enumerate().skip(1) {
            let v = p.to_f64();
            if !v.is_finite() || v < 0.0 || (!reversed && v <= prev) || (reversed && v >= prev) {
                return Err(FullposError::InvalidArgument(format!(
                    "1D half-level pressures must be strictly monotonic at index {k}"
                )));
            }
            prev = v;
        }
        let mut p_lo = Vec::with_capacity(nlev);
        let mut p_hi = Vec::with_capacity(nlev);
        let mut dp = Vec::with_capacity(nlev);
        for k in 0..nlev {
            let a = p_half_1d[k].to_f64();
            let b = p_half_1d[k + 1].to_f64();
            let (lo, hi) = if !reversed { (a, b) } else { (b, a) };
            p_lo.push(lo);
            p_hi.push(hi);
            dp.push(hi - lo);
        }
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
            ColCoordKind::HalfPressuresChunked { hydro },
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
        if nlev < 2 {
            return Err(FullposError::InvalidArgument(
                "1D full-level pressure grid requires at least 2 levels".to_string(),
            ));
        }
        let first = p_full_1d[0].to_f64();
        let last = p_full_1d[nlev - 1].to_f64();
        if !first.is_finite() || !last.is_finite() || first < 0.0 || last < 0.0 || first == last {
            return Err(FullposError::InvalidArgument(
                "1D full-level pressures must be finite, non-negative, and strictly monotonic"
                    .to_string(),
            ));
        }
        let reversed = last < first;
        let mut asc = Vec::with_capacity(nlev);
        if !reversed {
            let mut prev = first;
            asc.push(first);
            for (k, p) in p_full_1d.iter().enumerate().skip(1) {
                let v = p.to_f64();
                if !v.is_finite() || v <= prev {
                    return Err(FullposError::InvalidArgument(format!(
                        "1D full-level pressures must be strictly monotonic at index {k}"
                    )));
                }
                asc.push(v);
                prev = v;
            }
        } else {
            let mut prev = last;
            asc.push(last);
            for k in 1..nlev {
                let v = p_full_1d[nlev - 1 - k].to_f64();
                if !v.is_finite() || v <= prev {
                    return Err(FullposError::InvalidArgument(format!(
                        "1D full-level pressures must be strictly monotonic at index {}",
                        nlev - 1 - k
                    )));
                }
                asc.push(v);
                prev = v;
            }
        }
        let mut edges_asc = Vec::with_capacity(nlev + 1);
        edges_asc.push(fmax_fast(0.0, asc[0] - 0.5 * (asc[1] - asc[0])));
        for k in 1..nlev {
            edges_asc.push(0.5 * (asc[k - 1] + asc[k]));
        }
        edges_asc.push(asc[nlev - 1] + 0.5 * (asc[nlev - 1] - asc[nlev - 2]));

        let mut p_lo = Vec::with_capacity(nlev);
        let mut p_hi = Vec::with_capacity(nlev);
        let mut dp = Vec::with_capacity(nlev);
        for k in 0..nlev {
            let idx = if !reversed { k } else { nlev - 1 - k };
            let lo = edges_asc[idx];
            let hi = edges_asc[idx + 1];
            p_lo.push(lo);
            p_hi.push(hi);
            dp.push(hi - lo);
        }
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
                reversed: None,
                deferred_is_first: true,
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
        let pt = StoredBound::from_spec(p_top, ncol, "p_top")?;
        let pb = StoredBound::from_spec(p_bottom, ncol, "p_bottom")?;
        for j in 0..ncol {
            if let (Some(t), Some(b)) = (pt.get(j), pb.get(j)) {
                if t.is_finite() && b.is_finite() && t > b {
                    return Err(FullposError::InvalidArgument(format!(
                        "p_top ({t}) must be <= p_bottom ({b}) at column {j}"
                    )));
                }
            }
        }
        let ps_vec = match ps_optional {
            Some(ps_s) => {
                if ps_s.len() != ncol {
                    return Err(FullposError::DimensionMismatch {
                        expected: format!("surface_pressure len {ncol}"),
                        actual: ps_s.len().to_string(),
                    });
                }
                for (j, &p) in ps_s.iter().enumerate() {
                    if !p.is_finite() || p <= 0.0 {
                        return Err(FullposError::InvalidArgument(format!(
                            "surface_pressure must be positive and finite at column {j}, got {p}"
                        )));
                    }
                }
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
            acc0: vec![0.0; ncol],
            acc1: if need_1 { vec![0.0; ncol] } else { Vec::new() },
            acc2: if need_2 { vec![0.0; ncol] } else { Vec::new() },
            any0: vec![0; ncol],
            any1: if need_1 { vec![0; ncol] } else { Vec::new() },
            any2: if need_2 { vec![0; ncol] } else { Vec::new() },
            nan0: vec![0; ncol],
            nan1: if need_1 { vec![0; ncol] } else { Vec::new() },
            nan2: if need_2 { vec![0; ncol] } else { Vec::new() },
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

    #[inline]
    fn has_bounds(&self) -> bool {
        !self.p_top.is_none() || !self.p_bottom.is_none() || self.ps_optional.is_some()
    }

    #[inline]
    fn resolve_bounds(&self, col: usize, col_top: f64, col_bot: f64) -> Option<(f64, f64)> {
        let mut et = col_top;
        let mut eb = col_bot;
        if let Some(pt) = self.p_top.get(col) {
            if !pt.is_finite() {
                return None;
            }
            et = fmax_fast(et, pt);
        }
        if let Some(pb) = self.p_bottom.get(col) {
            if !pb.is_finite() {
                return None;
            }
            eb = fmin_fast(eb, pb);
        }
        if let Some(ref ps_v) = self.ps_optional {
            eb = fmin_fast(eb, ps_v[col]);
        }
        Some((et, eb))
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
            &[("values", values_chunk.len())],
            n_outer,
            n_inner,
        )?;
        self.dispatch_scalar_chunk(
            k_start,
            k_stop,
            chunk_levels,
            values_chunk,
            p_chunk,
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
        ensure_not_consumed(self.consumed)?;
        if !matches!(self.mode, StreamingColumnIntegralMode::Ivt { .. }) {
            return Err(FullposError::InvalidArgument(
                "update_ivt_chunk requires Ivt mode".to_string(),
            ));
        }
        let chunk_levels = self.validate_chunk_common(
            k_start,
            k_stop,
            &[
                ("q", q_chunk.len()),
                ("u", u_chunk.len()),
                ("v", v_chunk.len()),
            ],
            n_outer,
            n_inner,
        )?;
        self.dispatch_ivt_chunk(
            k_start,
            k_stop,
            chunk_levels,
            q_chunk,
            u_chunk,
            v_chunk,
            p_chunk,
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
        ensure_not_consumed(self.consumed)?;
        let (has_q, has_ke) = match self.mode {
            StreamingColumnIntegralMode::ColumnEnergy { has_q, has_ke, .. } => (has_q, has_ke),
            _ => {
                return Err(FullposError::InvalidArgument(
                    "update_energy_chunk requires ColumnEnergy mode".to_string(),
                ))
            }
        };
        if q_chunk.is_some() != has_q {
            return Err(FullposError::InvalidArgument(format!(
                "q_chunk presence ({}) must match mode has_q={has_q}",
                q_chunk.is_some()
            )));
        }
        if (u_chunk.is_some() || v_chunk.is_some()) && (u_chunk.is_none() || v_chunk.is_none()) {
            return Err(FullposError::InvalidArgument(
                "u_chunk and v_chunk must both be provided or both omitted".to_string(),
            ));
        }
        if u_chunk.is_some() != has_ke {
            return Err(FullposError::InvalidArgument(format!(
                "u/v presence ({}) must match mode has_ke={has_ke}",
                u_chunk.is_some()
            )));
        }
        let mut checks = vec![("t", t_chunk.len())];
        if let Some(qs) = q_chunk {
            checks.push(("q", qs.len()));
        }
        if let Some(ps) = phi_chunk {
            checks.push(("phi", ps.len()));
            self.has_explicit_phi = true;
        }
        if let Some(us) = u_chunk {
            checks.push(("u", us.len()));
        }
        if let Some(vs) = v_chunk {
            checks.push(("v", vs.len()));
        }
        let chunk_levels =
            self.validate_chunk_common(k_start, k_stop, &checks, n_outer, n_inner)?;
        if use_default_thermo(Some(&self.constants)) {
            self.dispatch_energy_chunk(
                k_start,
                k_stop,
                chunk_levels,
                t_chunk,
                q_chunk,
                phi_chunk,
                u_chunk,
                v_chunk,
                p_chunk,
                p_is_1d,
                n_outer,
                n_inner,
                DefaultThermo,
            )
        } else {
            let custom = self.constants.into_effective_custom()?;
            self.dispatch_energy_chunk(
                k_start,
                k_stop,
                chunk_levels,
                t_chunk,
                q_chunk,
                phi_chunk,
                u_chunk,
                v_chunk,
                p_chunk,
                p_is_1d,
                n_outer,
                n_inner,
                custom,
            )
        }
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

    fn check_p_chunk<P: FullposFloat>(
        &self,
        p_chunk: Option<&[P]>,
        p_is_1d: bool,
        expected_levels: usize,
        label: &str,
    ) -> Result<()> {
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
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn layer_bounds_for_col(
        coord: &ColCoordKind,
        k_glob: usize,
        lk: usize,
        chunk_levels: usize,
        col: usize,
        o: usize,
        col_inner: usize,
        n_inner: usize,
        p_chunk: Option<&[f64]>,
        p_is_1d: bool,
    ) -> (f64, f64, f64, f64) {
        match coord {
            ColCoordKind::Hybrid { hydro } => {
                let ps_j = hydro.ps()[col];
                let ak = hydro.ak();
                let bk = hydro.bk();
                let rev = hydro.is_reversed();
                let p0 = ak[k_glob] + bk[k_glob] * ps_j;
                let p1 = ak[k_glob + 1] + bk[k_glob + 1] * ps_j;
                let (lo, hi) = if !rev { (p0, p1) } else { (p1, p0) };
                let top = if !rev {
                    ak[0] + bk[0] * ps_j
                } else {
                    ak[hydro.nlev()] + bk[hydro.nlev()] * ps_j
                };
                let bot = if !rev {
                    ak[hydro.nlev()] + bk[hydro.nlev()] * ps_j
                } else {
                    ak[0] + bk[0] * ps_j
                };
                (lo, hi, top, bot)
            }
            ColCoordKind::HalfPressures1D {
                p_lo,
                p_hi,
                reversed,
                ..
            }
            | ColCoordKind::FullPressures1D {
                p_lo,
                p_hi,
                reversed,
                ..
            } => {
                let nlev = p_lo.len();
                let top = if !*reversed { p_lo[0] } else { p_lo[nlev - 1] };
                let bot = if !*reversed { p_hi[nlev - 1] } else { p_hi[0] };
                (p_lo[k_glob], p_hi[k_glob], top, bot)
            }
            ColCoordKind::HalfPressuresChunked { hydro } => {
                let p_s = p_chunk.expect("validated");
                let (a, b) = if p_is_1d {
                    (p_s[lk], p_s[lk + 1])
                } else if n_inner == 1 {
                    let off = col * (chunk_levels + 1) + lk;
                    (p_s[off], p_s[off + 1])
                } else {
                    let off0 = (o * (chunk_levels + 1) + lk) * n_inner + col_inner;
                    let off1 = off0 + n_inner;
                    (p_s[off0], p_s[off1])
                };
                let rev = hydro.as_ref().is_some_and(|h| h.is_reversed()) || b < a;
                let (lo, hi) = if !rev { (a, b) } else { (b, a) };
                (lo, hi, 0.0, f64::INFINITY)
            }
            ColCoordKind::FullPressuresChunked { .. } => unreachable!(),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn dispatch_scalar_chunk<T: FullposFloat, P: FullposFloat>(
        &mut self,
        k_start: usize,
        k_stop: usize,
        chunk_levels: usize,
        values_chunk: &[T],
        p_chunk: Option<&[P]>,
        p_is_1d: bool,
        n_outer: usize,
        n_inner: usize,
    ) -> Result<()> {
        let skipna = self.mode.skipna();
        let has_bounds = self.has_bounds();

        // Handle FullPressuresChunked via `ChunkSeamState` midpoint seam
        if matches!(self.coord, ColCoordKind::FullPressuresChunked { .. }) {
            self.check_p_chunk(p_chunk, p_is_1d, chunk_levels, "p_full")?;
            let p_s = p_chunk.unwrap();
            let p_f64: Vec<f64> = p_s.iter().map(|v| v.to_f64()).collect();
            self.step_full_pressure_chunked_scalar(
                k_start,
                k_stop,
                values_chunk,
                &p_f64,
                p_is_1d,
                n_outer,
                n_inner,
            )?;
            self.levels_accumulated += chunk_levels;
            return Ok(());
        }

        let p_f64_opt: Option<Vec<f64>> = match &self.coord {
            ColCoordKind::HalfPressuresChunked { .. } => {
                self.check_p_chunk(p_chunk, p_is_1d, chunk_levels + 1, "p_half")?;
                Some(p_chunk.unwrap().iter().map(|v| v.to_f64()).collect())
            }
            _ => None,
        };

        if self.ncol == 0 {
            self.levels_accumulated += chunk_levels;
            return Ok(());
        }

        for o in 0..n_outer {
            for ci in 0..n_inner {
                let j = o * n_inner + ci;
                if !skipna && self.nan0[j] != 0 {
                    continue;
                }
                for lk in 0..chunk_levels {
                    let k_glob = k_start + lk;
                    let idx = if n_inner == 1 {
                        j * chunk_levels + lk
                    } else {
                        (o * chunk_levels + lk) * n_inner + ci
                    };
                    let (lo, hi, col_top, col_bot) = Self::layer_bounds_for_col(
                        &self.coord,
                        k_glob,
                        lk,
                        chunk_levels,
                        j,
                        o,
                        ci,
                        n_inner,
                        p_f64_opt.as_deref(),
                        p_is_1d,
                    );
                    let w = if !has_bounds {
                        hi - lo
                    } else if let Some((et, eb)) = self.resolve_bounds(j, col_top, col_bot) {
                        layer_overlap(lo, hi, et, eb)
                    } else {
                        self.nan0[j] = 1;
                        break;
                    };
                    if w > 0.0 {
                        let v = values_chunk[idx].to_f64();
                        if v.is_finite() {
                            self.acc0[j] += v * w;
                            self.any0[j] = 1;
                        } else if !skipna {
                            self.nan0[j] = 1;
                            break;
                        }
                    }
                }
            }
        }
        self.levels_accumulated += chunk_levels;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn step_full_pressure_chunked_scalar<T: FullposFloat>(
        &mut self,
        k_start: usize,
        k_stop: usize,
        values_chunk: &[T],
        p_f64: &[f64],
        p_is_1d: bool,
        n_outer: usize,
        n_inner: usize,
    ) -> Result<()> {
        let chunk_levels = k_stop - k_start;
        let skipna = self.mode.skipna();
        let has_bounds = self.has_bounds();

        let Self {
            coord,
            p_top,
            p_bottom,
            ps_optional,
            acc0,
            any0,
            nan0,
            ncol,
            ..
        } = self;
        let ncol = *ncol;

        if let ColCoordKind::FullPressuresChunked {
            ref mut seam,
            ref mut deferred_is_first,
            ..
        } = coord
        {
            seam.validate_chunk_range(k_start, k_stop)?;
            let mut has_prev = seam.populated_levels >= 2;
            let mut has_curr = seam.populated_levels >= 1;
            let mut is_first_deferred = *deferred_is_first;
            let direction = seam.direction;
            let sm = seam.split_mut();
            let (p_prev_buf, rest_coord) = sm.coord_seam.split_at_mut(ncol);
            let (p_curr_buf, _) = rest_coord.split_at_mut(ncol);
            let v_curr_buf = &mut sm.field_seams[ncol..2 * ncol];

            for step_i in 0..chunk_levels {
                let lk = match direction {
                    StreamDirection::TopDown => step_i,
                    StreamDirection::BottomUp => chunk_levels - 1 - step_i,
                };
                for o in 0..n_outer {
                    for ci in 0..n_inner {
                        let j = o * n_inner + ci;
                        let idx = if n_inner == 1 {
                            j * chunk_levels + lk
                        } else {
                            (o * chunk_levels + lk) * n_inner + ci
                        };
                        let p_next = if p_is_1d {
                            p_f64[lk]
                        } else if n_inner == 1 {
                            p_f64[j * chunk_levels + lk]
                        } else {
                            p_f64[(o * chunk_levels + lk) * n_inner + ci]
                        };
                        let v_next = values_chunk[idx].to_f64();

                        if has_curr {
                            let p_c = p_curr_buf[j];
                            let (e0, e1) = if is_first_deferred {
                                let step_half = 0.5 * (p_next - p_c);
                                let e_outer = if p_next > p_c {
                                    fmax_fast(0.0, p_c - step_half)
                                } else {
                                    p_c - step_half
                                };
                                (e_outer, 0.5 * (p_c + p_next))
                            } else {
                                let p_p = p_prev_buf[j];
                                (0.5 * (p_p + p_c), 0.5 * (p_c + p_next))
                            };
                            let (lo, hi) = if e0 <= e1 { (e0, e1) } else { (e1, e0) };
                            if skipna || nan0[j] == 0 {
                                let w = if !has_bounds {
                                    hi - lo
                                } else if let Some((et, eb)) = Self::resolve_bounds_parts(
                                    p_top,
                                    p_bottom,
                                    ps_optional.as_deref(),
                                    j,
                                    0.0,
                                    f64::INFINITY,
                                ) {
                                    layer_overlap(lo, hi, et, eb)
                                } else {
                                    nan0[j] = 1;
                                    0.0
                                };
                                if w > 0.0 && (skipna || nan0[j] == 0) {
                                    let vc = v_curr_buf[j];
                                    if vc.is_finite() {
                                        acc0[j] += vc * w;
                                        any0[j] = 1;
                                    } else if !skipna {
                                        nan0[j] = 1;
                                    }
                                }
                            }
                        }

                        if has_curr {
                            p_prev_buf[j] = p_curr_buf[j];
                        }
                        p_curr_buf[j] = p_next;
                        v_curr_buf[j] = v_next;
                    }
                }
                if has_curr {
                    has_prev = true;
                    is_first_deferred = false;
                }
                has_curr = true;
            }

            let pop = usize::from(has_curr) + usize::from(has_prev);
            seam.commit_chunk_range(k_start, k_stop, pop)?;
            *deferred_is_first = is_first_deferred;
        } else {
            unreachable!();
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn dispatch_ivt_chunk<T: FullposFloat, P: FullposFloat>(
        &mut self,
        k_start: usize,
        _k_stop: usize,
        chunk_levels: usize,
        q_chunk: &[T],
        u_chunk: &[T],
        v_chunk: &[T],
        p_chunk: Option<&[P]>,
        p_is_1d: bool,
        n_outer: usize,
        n_inner: usize,
    ) -> Result<()> {
        let skipna = self.mode.skipna();
        let has_bounds = self.has_bounds();

        let p_f64_opt: Option<Vec<f64>> = match &self.coord {
            ColCoordKind::HalfPressuresChunked { .. } => {
                self.check_p_chunk(p_chunk, p_is_1d, chunk_levels + 1, "p_half")?;
                Some(p_chunk.unwrap().iter().map(|v| v.to_f64()).collect())
            }
            ColCoordKind::FullPressuresChunked { .. } => {
                return Err(FullposError::NotImplemented {
                    component: "StreamingColumnIntegralAccumulator::Ivt",
                    detail: "use FullPressures1D or HalfPressures for chunked IVT",
                });
            }
            _ => None,
        };

        if self.ncol == 0 {
            self.levels_accumulated += chunk_levels;
            return Ok(());
        }

        for o in 0..n_outer {
            for ci in 0..n_inner {
                let j = o * n_inner + ci;
                if !skipna && (self.nan0[j] != 0 || self.nan1[j] != 0) {
                    continue;
                }
                for lk in 0..chunk_levels {
                    let k_glob = k_start + lk;
                    let idx = if n_inner == 1 {
                        j * chunk_levels + lk
                    } else {
                        (o * chunk_levels + lk) * n_inner + ci
                    };
                    let (lo, hi, col_top, col_bot) = Self::layer_bounds_for_col(
                        &self.coord,
                        k_glob,
                        lk,
                        chunk_levels,
                        j,
                        o,
                        ci,
                        n_inner,
                        p_f64_opt.as_deref(),
                        p_is_1d,
                    );
                    let w = if !has_bounds {
                        hi - lo
                    } else if let Some((et, eb)) = self.resolve_bounds(j, col_top, col_bot) {
                        layer_overlap(lo, hi, et, eb)
                    } else {
                        self.nan0[j] = 1;
                        self.nan1[j] = 1;
                        break;
                    };
                    if w > 0.0 {
                        let qv = q_chunk[idx].to_f64();
                        let uv = u_chunk[idx].to_f64();
                        let vv = v_chunk[idx].to_f64();
                        let qu = qv * uv;
                        let q_v = qv * vv;
                        if qu.is_finite() {
                            self.acc0[j] += qu * w;
                            self.any0[j] = 1;
                        } else if !skipna {
                            self.nan0[j] = 1;
                        }
                        if q_v.is_finite() {
                            self.acc1[j] += q_v * w;
                            self.any1[j] = 1;
                        } else if !skipna {
                            self.nan1[j] = 1;
                        }
                        if !skipna && (self.nan0[j] != 0 || self.nan1[j] != 0) {
                            break;
                        }
                    }
                }
            }
        }
        self.levels_accumulated += chunk_levels;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn dispatch_energy_chunk<
        T: FullposFloat,
        Q: FullposFloat,
        P: FullposFloat,
        C: ThermoConstSource,
    >(
        &mut self,
        k_start: usize,
        k_stop: usize,
        chunk_levels: usize,
        t_chunk: &[T],
        q_chunk: Option<&[T]>,
        phi_chunk: Option<&[Q]>,
        u_chunk: Option<&[T]>,
        v_chunk: Option<&[T]>,
        p_chunk: Option<&[P]>,
        p_is_1d: bool,
        n_outer: usize,
        n_inner: usize,
        thermo: C,
    ) -> Result<()> {
        let skipna = self.mode.skipna();

        let p_f64_opt: Option<Vec<f64>> = match &self.coord {
            ColCoordKind::HalfPressuresChunked { .. } => {
                self.check_p_chunk(p_chunk, p_is_1d, chunk_levels + 1, "p_half")?;
                Some(p_chunk.unwrap().iter().map(|v| v.to_f64()).collect())
            }
            ColCoordKind::FullPressuresChunked { .. } => {
                return Err(FullposError::NotImplemented {
                    component: "StreamingColumnIntegralAccumulator::ColumnEnergy",
                    detail: "use FullPressures1D or HalfPressures for chunked ColumnEnergy",
                });
            }
            _ => None,
        };

        // Validate bottom-up hydrostatic order when `phi_chunk` is omitted.
        if phi_chunk.is_none() {
            match &mut self.coord {
                ColCoordKind::Hybrid { hydro } => hydro.validate_chunk_range(k_start, k_stop)?,
                ColCoordKind::HalfPressures1D { hydro, .. }
                | ColCoordKind::HalfPressuresChunked { hydro }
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
            | ColCoordKind::FullPressures1D { reversed, .. } => *reversed,
            ColCoordKind::HalfPressuresChunked { hydro } => {
                hydro.as_ref().is_some_and(|h| h.is_reversed())
            }
            ColCoordKind::FullPressuresChunked { .. } => false,
        };

        if self.ncol == 0 {
            if phi_chunk.is_none() {
                match &mut self.coord {
                    ColCoordKind::Hybrid { hydro } => hydro.commit_chunk_range(k_start, k_stop)?,
                    ColCoordKind::HalfPressures1D { hydro, .. }
                    | ColCoordKind::HalfPressuresChunked { hydro }
                    | ColCoordKind::FullPressures1D { hydro, .. } => {
                        if let Some(ref mut h) = hydro {
                            h.commit_chunk_range(k_start, k_stop)?;
                        }
                    }
                    ColCoordKind::FullPressuresChunked { .. } => unreachable!(),
                }
            }
            self.levels_accumulated += chunk_levels;
            return Ok(());
        }

        // Extract immutable coordinate tables before mutating `self.acc*` and `hydro.phi_half_mut()`.
        enum CoordView<'a> {
            Hybrid {
                ak: &'a [f64],
                bk: &'a [f64],
                ps: &'a [f64],
                has_zero_top: bool,
                n_pure_p: usize,
                prefix_lnpr: &'a [f64],
                prefix_alph: &'a [f64],
            },
            Fixed1D {
                p_lo: &'a [f64],
                p_hi: &'a [f64],
            },
            ChunkedHalf {
                p_s: &'a [f64],
                p_is_1d: bool,
            },
        }

        let mut dummy_phi_half: [f64; 0] = [];
        let nlev = self.nlev;
        let has_bounds = self.has_bounds();
        let Self {
            coord,
            p_top,
            p_bottom,
            ps_optional,
            acc0,
            acc1,
            acc2,
            any0,
            any1,
            any2,
            nan0,
            nan1,
            nan2,
            ..
        } = self;

        let (cview, phi_half_slice): (CoordView<'_>, &mut [f64]) = match coord {
            ColCoordKind::Hybrid { hydro } => {
                let hp = hydro.update_parts_mut();
                (
                    CoordView::Hybrid {
                        ak: hp.ak,
                        bk: hp.bk,
                        ps: hp.ps,
                        has_zero_top: hp.has_zero_top,
                        n_pure_p: hp.n_pure_p,
                        prefix_lnpr: hp.prefix_lnpr,
                        prefix_alph: hp.prefix_alph,
                    },
                    hp.phi_half,
                )
            }
            ColCoordKind::HalfPressures1D {
                p_lo, p_hi, hydro, ..
            }
            | ColCoordKind::FullPressures1D {
                p_lo, p_hi, hydro, ..
            } => (
                CoordView::Fixed1D { p_lo, p_hi },
                match hydro {
                    Some(ref mut h) => h.update_parts_mut().phi_half,
                    None => &mut dummy_phi_half,
                },
            ),
            ColCoordKind::HalfPressuresChunked { hydro } => (
                CoordView::ChunkedHalf {
                    p_s: p_f64_opt.as_deref().unwrap(),
                    p_is_1d,
                },
                match hydro {
                    Some(ref mut h) => h.update_parts_mut().phi_half,
                    None => &mut dummy_phi_half,
                },
            ),
            ColCoordKind::FullPressuresChunked { .. } => unreachable!(),
        };

        for o in 0..n_outer {
            for ci in 0..n_inner {
                let j = o * n_inner + ci;
                let mut phi_b = if phi_chunk.is_none() {
                    phi_half_slice[j]
                } else {
                    0.0
                };
                for step_i in 0..chunk_levels {
                    let lk = if !reversed {
                        chunk_levels - 1 - step_i
                    } else {
                        step_i
                    };
                    let k_glob = k_start + lk;
                    let idx = if n_inner == 1 {
                        j * chunk_levels + lk
                    } else {
                        (o * chunk_levels + lk) * n_inner + ci
                    };
                    let (lo, hi, col_top, col_bot, lnpr, alph) = match cview {
                        CoordView::Hybrid {
                            ak,
                            bk,
                            ps,
                            has_zero_top,
                            n_pure_p,
                            prefix_lnpr,
                            prefix_alph,
                        } => {
                            let ps_j = ps[j];
                            let p0 = ak[k_glob] + bk[k_glob] * ps_j;
                            let p1 = ak[k_glob + 1] + bk[k_glob + 1] * ps_j;
                            let (lo, hi) = if !reversed { (p0, p1) } else { (p1, p0) };
                            let top = if !reversed {
                                ak[0] + bk[0] * ps_j
                            } else {
                                ak[nlev] + bk[nlev] * ps_j
                            };
                            let bot = if !reversed {
                                ak[nlev] + bk[nlev] * ps_j
                            } else {
                                ak[0] + bk[0] * ps_j
                            };
                            let (lp, al) = if !reversed && k_glob < n_pure_p {
                                (prefix_lnpr[k_glob], prefix_alph[k_glob])
                            } else if phi_chunk.is_some() {
                                (0.0, 0.0)
                            } else {
                                let is_top = if !reversed {
                                    k_glob == 0
                                } else {
                                    k_glob == nlev - 1
                                };
                                eval_gphpre_layer_fast(
                                    lo,
                                    hi,
                                    is_top,
                                    has_zero_top,
                                    thermo.top_pressure(),
                                )
                            };
                            (lo, hi, top, bot, lp, al)
                        }
                        CoordView::Fixed1D { p_lo, p_hi } => {
                            let lo = p_lo[k_glob];
                            let hi = p_hi[k_glob];
                            let top = if !reversed { p_lo[0] } else { p_lo[nlev - 1] };
                            let bot = if !reversed { p_hi[nlev - 1] } else { p_hi[0] };
                            let (lp, al) = if phi_chunk.is_some() {
                                (0.0, 0.0)
                            } else {
                                let is_top = if !reversed {
                                    k_glob == 0
                                } else {
                                    k_glob == nlev - 1
                                };
                                let top_p = thermo.top_pressure();
                                eval_gphpre_layer_fast(lo, hi, is_top, lo <= top_p, top_p)
                            };
                            (lo, hi, top, bot, lp, al)
                        }
                        CoordView::ChunkedHalf { p_s, p_is_1d } => {
                            let (a, b) = if p_is_1d {
                                (p_s[lk], p_s[lk + 1])
                            } else if n_inner == 1 {
                                let off = j * (chunk_levels + 1) + lk;
                                (p_s[off], p_s[off + 1])
                            } else {
                                let off0 = (o * (chunk_levels + 1) + lk) * n_inner + ci;
                                (p_s[off0], p_s[off0 + n_inner])
                            };
                            let (lo, hi) = if !reversed { (a, b) } else { (b, a) };
                            let (lp, al) = if phi_chunk.is_some() {
                                (0.0, 0.0)
                            } else {
                                let is_top = if !reversed {
                                    k_glob == 0
                                } else {
                                    k_glob == nlev - 1
                                };
                                let top_p = thermo.top_pressure();
                                eval_gphpre_layer_fast(lo, hi, is_top, lo <= top_p, top_p)
                            };
                            (lo, hi, 0.0, f64::INFINITY, lp, al)
                        }
                    };

                    let tk = t_chunk[idx].to_f64();
                    let qk = q_chunk.map_or(0.0, |qs| qs[idx].to_f64());
                    let phi_k = match phi_chunk {
                        Some(pc) => pc[idx].to_f64(),
                        None => {
                            if !tk.is_finite() || (q_chunk.is_some() && !qk.is_finite()) {
                                f64::NAN
                            } else {
                                let r_moist = if q_chunk.is_some() {
                                    thermo.r_moist(qk)
                                } else {
                                    thermo.rd()
                                };
                                let rt = r_moist * tk;
                                let pk = phi_b + alph * rt;
                                phi_b += rt * lnpr;
                                pk
                            }
                        }
                    };

                    let w = if !has_bounds {
                        hi - lo
                    } else if let Some((et, eb)) = Self::resolve_bounds_parts(
                        p_top,
                        p_bottom,
                        ps_optional.as_deref(),
                        j,
                        col_top,
                        col_bot,
                    ) {
                        layer_overlap(lo, hi, et, eb)
                    } else {
                        nan0[j] = 1;
                        if !nan1.is_empty() {
                            nan1[j] = 1;
                        }
                        if !nan2.is_empty() {
                            nan2[j] = 1;
                        }
                        continue;
                    };

                    if w > 0.0 {
                        if tk.is_finite() && phi_k.is_finite() {
                            let dse_k = thermo.cp_dry() * tk + phi_k;
                            acc0[j] += dse_k * w;
                            any0[j] = 1;
                            if q_chunk.is_some() {
                                if qk.is_finite() {
                                    acc1[j] += (dse_k + thermo.lv() * qk) * w;
                                    any1[j] = 1;
                                } else if !skipna {
                                    nan1[j] = 1;
                                }
                            }
                        } else if !skipna {
                            nan0[j] = 1;
                            if !nan1.is_empty() {
                                nan1[j] = 1;
                            }
                        }
                        if let (Some(us), Some(vs)) = (u_chunk, v_chunk) {
                            let uk = us[idx].to_f64();
                            let vk = vs[idx].to_f64();
                            let ke_k = 0.5 * (uk * uk + vk * vk);
                            if ke_k.is_finite() {
                                acc2[j] += ke_k * w;
                                any2[j] = 1;
                            } else if !skipna {
                                nan2[j] = 1;
                            }
                        }
                    }
                }
                if phi_chunk.is_none() {
                    phi_half_slice[j] = phi_b;
                }
            }
        }

        if phi_chunk.is_none() {
            match &mut self.coord {
                ColCoordKind::Hybrid { hydro } => hydro.commit_chunk_range(k_start, k_stop)?,
                ColCoordKind::HalfPressures1D { hydro, .. }
                | ColCoordKind::HalfPressuresChunked { hydro }
                | ColCoordKind::FullPressures1D { hydro, .. } => {
                    if let Some(ref mut h) = hydro {
                        h.commit_chunk_range(k_start, k_stop)?;
                    }
                }
                ColCoordKind::FullPressuresChunked { .. } => unreachable!(),
            }
        }
        self.levels_accumulated += chunk_levels;
        Ok(())
    }

    #[inline]
    fn resolve_bounds_parts(
        p_top: &StoredBound,
        p_bottom: &StoredBound,
        ps_opt: Option<&[f64]>,
        col: usize,
        col_top: f64,
        col_bot: f64,
    ) -> Option<(f64, f64)> {
        let mut et = col_top;
        let mut eb = col_bot;
        if let Some(pt) = p_top.get(col) {
            if !pt.is_finite() {
                return None;
            }
            et = fmax_fast(et, pt);
        }
        if let Some(pb) = p_bottom.get(col) {
            if !pb.is_finite() {
                return None;
            }
            eb = fmin_fast(eb, pb);
        }
        if let Some(ps_v) = ps_opt {
            eb = fmin_fast(eb, ps_v[col]);
        }
        Some((et, eb))
    }

    fn finalize_full_pressure_tail(
        &self,
        acc0: &mut [f64],
        any0: &mut [u8],
        nan0: &mut [u8],
    ) -> Result<()> {
        let ColCoordKind::FullPressuresChunked {
            ref seam,
            deferred_is_first,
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
        let has_bounds = self.has_bounds();

        for j in 0..self.ncol {
            if !skipna && nan0[j] != 0 {
                continue;
            }
            let pc = p_curr[j];
            let (e0, e1) = if deferred_is_first {
                (pc, pc)
            } else {
                let pp = p_prev[j];
                let e_mid = 0.5 * (pp + pc);
                let e_end = pc + 0.5 * (pc - pp);
                let e_end_clamped = if pc < pp {
                    fmax_fast(0.0, e_end)
                } else {
                    e_end
                };
                (e_mid, e_end_clamped)
            };
            let (lo, hi) = if e0 <= e1 { (e0, e1) } else { (e1, e0) };
            let w = if !has_bounds {
                hi - lo
            } else if let Some((et, eb)) = Self::resolve_bounds_parts(
                &self.p_top,
                &self.p_bottom,
                self.ps_optional.as_deref(),
                j,
                0.0,
                f64::INFINITY,
            ) {
                layer_overlap(lo, hi, et, eb)
            } else {
                nan0[j] = 1;
                continue;
            };
            if w > 0.0 {
                let vc = v_curr[j];
                if vc.is_finite() {
                    acc0[j] += vc * w;
                    any0[j] = 1;
                } else if !skipna {
                    nan0[j] = 1;
                }
            }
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
            + self.nan2.len()) as u64;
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
            ColCoordKind::HalfPressuresChunked { hydro } => {
                if let Some(h) = hydro {
                    state_bytes += h.memory_bytes();
                }
            }
            ColCoordKind::FullPressuresChunked { seam, hydro, .. } => {
                state_bytes += seam.memory_bytes();
                if let Some(h) = hydro {
                    state_bytes += h.memory_bytes();
                }
            }
        }
        let n_in = self.mode.num_inputs() as u64 + u64::from(self.has_explicit_phi);
        let per_level_input_bytes = n_in
            .saturating_mul(self.ncol as u64)
            .saturating_mul(self.input_itemsize as u64);
        let threads = rayon::current_num_threads().max(1) as u64;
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
        reset_vec_with(&mut self.acc0, self.ncol, 0.0);
        reset_vec_with(&mut self.acc1, len1, 0.0);
        reset_vec_with(&mut self.acc2, len2, 0.0);
        reset_vec_with(&mut self.any0, self.ncol, 0);
        reset_vec_with(&mut self.any1, len1, 0);
        reset_vec_with(&mut self.any2, len2, 0);
        reset_vec_with(&mut self.nan0, self.ncol, 0);
        reset_vec_with(&mut self.nan1, len1, 0);
        reset_vec_with(&mut self.nan2, len2, 0);
        self.levels_accumulated = 0;
        self.has_explicit_phi = false;
        self.consumed = false;
        match &mut self.coord {
            ColCoordKind::Hybrid { hydro } => hydro.reset(),
            ColCoordKind::HalfPressures1D { hydro, .. }
            | ColCoordKind::HalfPressuresChunked { hydro }
            | ColCoordKind::FullPressures1D { hydro, .. } => {
                if let Some(h) = hydro {
                    h.reset();
                }
            }
            ColCoordKind::FullPressuresChunked {
                seam,
                hydro,
                reversed,
                deferred_is_first,
            } => {
                seam.reset();
                if let Some(h) = hydro {
                    h.reset();
                }
                *reversed = None;
                *deferred_is_first = true;
            }
        }
    }

    fn finalize(&self) -> Result<Self::Output> {
        ensure_not_consumed(self.consumed)?;
        let mut a0 = self.acc0.clone();
        let mut any0 = self.any0.clone();
        let mut nan0 = self.nan0.clone();
        if matches!(self.coord, ColCoordKind::FullPressuresChunked { .. }) {
            self.finalize_full_pressure_tail(&mut a0, &mut any0, &mut nan0)?;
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
                    finish_col_vec_in_place(a0, &any0, &nan0, inv_g, skipna),
                ))
            }
            StreamingColumnIntegralMode::Tcwv { .. } => Ok(StreamingColumnIntegralOutput::Tcwv(
                finish_col_vec_in_place(a0, &any0, &nan0, inv_g, skipna),
            )),
            StreamingColumnIntegralMode::Ivt { .. } => {
                let u = finish_col_vec_in_place(a0, &any0, &nan0, inv_g, skipna);
                let v = finish_col_vec_in_place(
                    self.acc1.clone(),
                    &self.any1,
                    &self.nan1,
                    inv_g,
                    skipna,
                );
                let mut mag = vec![0.0_f64; self.ncol];
                for j in 0..self.ncol {
                    mag[j] = u[j].hypot(v[j]);
                }
                Ok(StreamingColumnIntegralOutput::Ivt {
                    u,
                    v,
                    magnitude: mag,
                })
            }
            StreamingColumnIntegralMode::ColumnEnergy { has_q, has_ke, .. } => {
                let dse = finish_col_vec_in_place(a0, &any0, &nan0, inv_g, skipna);
                let mse = if has_q {
                    Some(finish_col_vec_in_place(
                        self.acc1.clone(),
                        &self.any1,
                        &self.nan1,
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
                        inv_g,
                        skipna,
                    ))
                } else {
                    None
                };
                Ok(StreamingColumnIntegralOutput::ColumnEnergy(
                    ColumnEnergyResult { dse, mse, ke },
                ))
            }
        }
    }

    fn finalize_with_consume(&mut self, consume: bool) -> Result<Self::Output> {
        ensure_not_consumed(self.consumed)?;
        if !consume {
            return self.finalize();
        }
        let mut a0 = std::mem::take(&mut self.acc0);
        let mut any0 = std::mem::take(&mut self.any0);
        let mut nan0 = std::mem::take(&mut self.nan0);
        if matches!(self.coord, ColCoordKind::FullPressuresChunked { .. }) {
            self.finalize_full_pressure_tail(&mut a0, &mut any0, &mut nan0)?;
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
                    finish_col_vec_in_place(a0, &any0, &nan0, inv_g, skipna),
                ))
            }
            StreamingColumnIntegralMode::Tcwv { .. } => Ok(StreamingColumnIntegralOutput::Tcwv(
                finish_col_vec_in_place(a0, &any0, &nan0, inv_g, skipna),
            )),
            StreamingColumnIntegralMode::Ivt { .. } => {
                let a1 = std::mem::take(&mut self.acc1);
                let any1 = std::mem::take(&mut self.any1);
                let nan1 = std::mem::take(&mut self.nan1);
                let u = finish_col_vec_in_place(a0, &any0, &nan0, inv_g, skipna);
                let v = finish_col_vec_in_place(a1, &any1, &nan1, inv_g, skipna);
                let mut mag = vec![0.0_f64; self.ncol];
                for j in 0..self.ncol {
                    mag[j] = u[j].hypot(v[j]);
                }
                Ok(StreamingColumnIntegralOutput::Ivt {
                    u,
                    v,
                    magnitude: mag,
                })
            }
            StreamingColumnIntegralMode::ColumnEnergy { has_q, has_ke, .. } => {
                let dse = finish_col_vec_in_place(a0, &any0, &nan0, inv_g, skipna);
                let a1 = std::mem::take(&mut self.acc1);
                let any1 = std::mem::take(&mut self.any1);
                let nan1 = std::mem::take(&mut self.nan1);
                let a2 = std::mem::take(&mut self.acc2);
                let any2 = std::mem::take(&mut self.any2);
                let nan2 = std::mem::take(&mut self.nan2);
                let mse = if has_q {
                    Some(finish_col_vec_in_place(a1, &any1, &nan1, inv_g, skipna))
                } else {
                    None
                };
                let ke = if has_ke {
                    Some(finish_col_vec_in_place(a2, &any2, &nan2, inv_g, skipna))
                } else {
                    None
                };
                Ok(StreamingColumnIntegralOutput::ColumnEnergy(
                    ColumnEnergyResult { dse, mse, ke },
                ))
            }
        }?;
        drop(std::mem::take(&mut self.acc1));
        drop(std::mem::take(&mut self.acc2));
        drop(std::mem::take(&mut self.any1));
        drop(std::mem::take(&mut self.any2));
        drop(std::mem::take(&mut self.nan1));
        drop(std::mem::take(&mut self.nan2));
        match &mut self.coord {
            ColCoordKind::Hybrid { hydro } => hydro.release_working_buffers(),
            ColCoordKind::HalfPressures1D { hydro, .. }
            | ColCoordKind::HalfPressuresChunked { hydro }
            | ColCoordKind::FullPressures1D { hydro, .. }
            | ColCoordKind::FullPressuresChunked { hydro, .. } => {
                if let Some(h) = hydro {
                    h.release_working_buffers();
                }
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
    inv_g: f64,
    skipna: bool,
) -> Vec<f64> {
    for j in 0..raw.len() {
        let bad = nan[j] != 0 || (skipna && any[j] == 0);
        raw[j] = if bad { f64::NAN } else { raw[j] * inv_g };
    }
    raw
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
        if matches!(self.mode, StreamingColumnIntegralMode::ColumnEnergy { .. })
            && (!self.has_explicit_phi || !other.has_explicit_phi)
        {
            return Err(FullposError::InvalidArgument(
                "merging ColumnEnergy accumulators across vertical chunks requires explicit geopotential"
                    .to_string(),
            ));
        }
        if matches!(self.coord, ColCoordKind::FullPressuresChunked { .. }) {
            return Err(FullposError::InvalidArgument(
                "merging FullPressuresChunked accumulators across vertical splits is not supported"
                    .to_string(),
            ));
        }
        if self.levels_accumulated + other.levels_accumulated > self.nlev {
            return Err(FullposError::InvalidArgument(format!(
                "merged levels ({}) exceed nlev ({})",
                self.levels_accumulated + other.levels_accumulated,
                self.nlev
            )));
        }
        for j in 0..self.ncol {
            self.acc0[j] += other.acc0[j];
            self.any0[j] |= other.any0[j];
            self.nan0[j] |= other.nan0[j];
        }
        if !self.acc1.is_empty() {
            for j in 0..self.ncol {
                self.acc1[j] += other.acc1[j];
                self.any1[j] |= other.any1[j];
                self.nan1[j] |= other.nan1[j];
            }
        }
        if !self.acc2.is_empty() {
            for j in 0..self.ncol {
                self.acc2[j] += other.acc2[j];
                self.any2[j] |= other.any2[j];
                self.nan2[j] |= other.nan2[j];
            }
        }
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
