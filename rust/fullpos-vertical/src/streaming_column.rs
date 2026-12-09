//! Stateful cross-chunk column integral accumulators (`column_integral`, `diagnose_tcwv`,
//! `diagnose_ivt`, `diagnose_column_energy`, and chunked geopotential reconstruction).

use fullpos_core::{FullposError, FullposFloat, Result};
use rayon::prelude::*;

use crate::column_integral::{BoundSpec, ColumnEnergyResult, ColumnIntegralConfig};
use crate::constants::{CustomThermo, ThermoConstSource, ThermodynamicConstants};
use crate::pp_chain::should_parallelize;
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
        self.dispatch_scalar_chunk_mono(
            k_start,
            k_stop,
            chunk_levels,
            ColInputSlice::from_slice(values_chunk),
            p_chunk.map(ColInputSlice::from_slice),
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
        self.dispatch_ivt_chunk_mono(
            k_start,
            k_stop,
            chunk_levels,
            ColInputSlice::from_slice(q_chunk),
            ColInputSlice::from_slice(u_chunk),
            ColInputSlice::from_slice(v_chunk),
            p_chunk.map(ColInputSlice::from_slice),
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
        let thermo = self.constants.into_effective_custom()?;
        self.dispatch_energy_chunk_mono(
            k_start,
            k_stop,
            chunk_levels,
            ColInputSlice::from_slice(t_chunk),
            q_chunk.map(ColInputSlice::from_slice),
            phi_chunk.map(ColInputSlice::from_slice),
            u_chunk.map(ColInputSlice::from_slice),
            v_chunk.map(ColInputSlice::from_slice),
            p_chunk.map(ColInputSlice::from_slice),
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

    fn check_p_chunk(
        &self,
        p_chunk: Option<ColInputSlice<'_>>,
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

    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    fn dispatch_scalar_chunk_mono(
        &mut self,
        k_start: usize,
        k_stop: usize,
        chunk_levels: usize,
        values_chunk: ColInputSlice<'_>,
        p_chunk: Option<ColInputSlice<'_>>,
        p_is_1d: bool,
        n_outer: usize,
        n_inner: usize,
    ) -> Result<()> {
        let skipna = self.mode.skipna();

        // Handle FullPressuresChunked via `ChunkSeamState` midpoint seam
        if matches!(self.coord, ColCoordKind::FullPressuresChunked { .. }) {
            self.check_p_chunk(p_chunk, p_is_1d, chunk_levels, "p_full")?;
            let p_s = p_chunk.unwrap();
            self.step_full_pressure_chunked_scalar(
                k_start,
                k_stop,
                values_chunk,
                p_s,
                p_is_1d,
                n_outer,
                n_inner,
            )?;
            self.levels_accumulated += chunk_levels;
            return Ok(());
        }

        if matches!(self.coord, ColCoordKind::HalfPressuresChunked { .. }) {
            self.check_p_chunk(p_chunk, p_is_1d, chunk_levels + 1, "p_half")?;
        }

        if self.ncol == 0 {
            self.levels_accumulated += chunk_levels;
            return Ok(());
        }

        let stream_tile = fullpos_core::runtime_config::stream_tile_cols();
        let parallelize = should_parallelize(self.ncol * chunk_levels);
        let nlev = self.nlev;
        let mut p1d_scratch = Vec::new();
        let (p_1d_slice, p_nd_chunk): (&[f64], Option<ColInputSlice<'_>>) = match p_chunk {
            Some(pc) if p_is_1d => (pc.row_as_f64(0, pc.len(), &mut p1d_scratch), None),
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
            ..
        } = self;

        let cview = ColCoordView::from_coord(coord, p_1d_slice, p_nd_chunk, p_is_1d, nlev, true);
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
            if parallelize {
                tiles
                    .into_par_iter()
                    .for_each_init(TileScratch::new, |s, t| run_scalar_tile_1d(s, t, &ctx));
            } else {
                let mut scratch = TileScratch::new();
                for tile in tiles {
                    run_scalar_tile_1d(&mut scratch, tile, &ctx);
                }
            }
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
            if parallelize {
                tiles
                    .into_par_iter()
                    .for_each_init(TileScratch::new, |s, t| run_scalar_tile_strided(s, t, &ctx));
            } else {
                let mut scratch = TileScratch::new();
                for tile in tiles {
                    run_scalar_tile_strided(&mut scratch, tile, &ctx);
                }
            }
        }
        self.levels_accumulated += chunk_levels;
        Ok(())
    }

    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    fn step_full_pressure_chunked_scalar(
        &mut self,
        k_start: usize,
        k_stop: usize,
        values_chunk: ColInputSlice<'_>,
        p_chunk: ColInputSlice<'_>,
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
            if ncol == 0 {
                for _ in 0..chunk_levels {
                    if has_curr {
                        has_prev = true;
                        is_first_deferred = false;
                    }
                    has_curr = true;
                }
                let pop = usize::from(has_curr) + usize::from(has_prev);
                seam.commit_chunk_range(k_start, k_stop, pop)?;
                *deferred_is_first = is_first_deferred;
                return Ok(());
            }

            let stream_tile = fullpos_core::runtime_config::stream_tile_cols();
            let parallelize = should_parallelize(ncol * chunk_levels);
            let ps_opt = ps_optional.as_deref();
            let mut p1d_scratch = Vec::new();
            let p1d_slice: &[f64] = if p_is_1d {
                p_chunk.row_as_f64(0, p_chunk.len(), &mut p1d_scratch)
            } else {
                &[]
            };
            let sm = seam.split_mut();
            let (p_prev_buf, rest_coord) = sm.coord_seam.split_at_mut(ncol);
            let (p_curr_buf, _) = rest_coord.split_at_mut(ncol);
            let v_curr_buf = &mut sm.field_seams[ncol..2 * ncol];

            let ctx = SeamTileCtx {
                chunk_levels,
                n_inner,
                direction,
                has_curr,
                is_first_deferred,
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
                    p_prev_buf,
                    p_curr_buf,
                    v_curr_buf,
                    stream_tile,
                );
                if parallelize {
                    tiles
                        .into_par_iter()
                        .for_each_init(TileScratch::new, |s, t| {
                            run_seam_scalar_tile_1d(s, t, &ctx)
                        });
                } else {
                    let mut scratch = TileScratch::new();
                    for tile in tiles {
                        run_seam_scalar_tile_1d(&mut scratch, tile, &ctx);
                    }
                }
            } else {
                let tiles = collect_seam_tiles_strided(
                    acc0,
                    any0,
                    nan0,
                    p_prev_buf,
                    p_curr_buf,
                    v_curr_buf,
                    n_outer,
                    n_inner,
                    stream_tile,
                );
                if parallelize {
                    tiles
                        .into_par_iter()
                        .for_each_init(TileScratch::new, |s, t| {
                            run_seam_scalar_tile_strided(s, t, &ctx)
                        });
                } else {
                    let mut scratch = TileScratch::new();
                    for tile in tiles {
                        run_seam_scalar_tile_strided(&mut scratch, tile, &ctx);
                    }
                }
            }

            for _ in 0..chunk_levels {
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

    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    fn dispatch_ivt_chunk_mono(
        &mut self,
        k_start: usize,
        _k_stop: usize,
        chunk_levels: usize,
        q_chunk: ColInputSlice<'_>,
        u_chunk: ColInputSlice<'_>,
        v_chunk: ColInputSlice<'_>,
        p_chunk: Option<ColInputSlice<'_>>,
        p_is_1d: bool,
        n_outer: usize,
        n_inner: usize,
    ) -> Result<()> {
        let skipna = self.mode.skipna();

        match &self.coord {
            ColCoordKind::HalfPressuresChunked { .. } => {
                self.check_p_chunk(p_chunk, p_is_1d, chunk_levels + 1, "p_half")?;
            }
            ColCoordKind::FullPressuresChunked { .. } => {
                return Err(FullposError::NotImplemented {
                    component: "StreamingColumnIntegralAccumulator::Ivt",
                    detail: "use FullPressures1D or HalfPressures for chunked IVT",
                });
            }
            _ => {}
        }

        if self.ncol == 0 {
            self.levels_accumulated += chunk_levels;
            return Ok(());
        }

        let stream_tile = fullpos_core::runtime_config::stream_tile_cols();
        let parallelize = should_parallelize(self.ncol * chunk_levels);
        let nlev = self.nlev;
        let mut p1d_scratch = Vec::new();
        let (p_1d_slice, p_nd_chunk): (&[f64], Option<ColInputSlice<'_>>) = match p_chunk {
            Some(pc) if p_is_1d => (pc.row_as_f64(0, pc.len(), &mut p1d_scratch), None),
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
            ..
        } = self;

        let cview = ColCoordView::from_coord(coord, p_1d_slice, p_nd_chunk, p_is_1d, nlev, true);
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
                None,
                stream_tile,
            );
            if parallelize {
                tiles
                    .into_par_iter()
                    .for_each_init(TileScratch::new, |s, t| run_ivt_tile_1d(s, t, &ctx));
            } else {
                let mut scratch = TileScratch::new();
                for tile in tiles {
                    run_ivt_tile_1d(&mut scratch, tile, &ctx);
                }
            }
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
                None,
                n_outer,
                n_inner,
                stream_tile,
            );
            if parallelize {
                tiles
                    .into_par_iter()
                    .for_each_init(TileScratch::new, |s, t| run_ivt_tile_strided(s, t, &ctx));
            } else {
                let mut scratch = TileScratch::new();
                for tile in tiles {
                    run_ivt_tile_strided(&mut scratch, tile, &ctx);
                }
            }
        }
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
        t_chunk: ColInputSlice<'_>,
        q_chunk: Option<ColInputSlice<'_>>,
        phi_chunk: Option<ColInputSlice<'_>>,
        u_chunk: Option<ColInputSlice<'_>>,
        v_chunk: Option<ColInputSlice<'_>>,
        p_chunk: Option<ColInputSlice<'_>>,
        p_is_1d: bool,
        n_outer: usize,
        n_inner: usize,
        thermo: CustomThermo,
    ) -> Result<()> {
        let skipna = self.mode.skipna();

        match &self.coord {
            ColCoordKind::HalfPressuresChunked { .. } => {
                self.check_p_chunk(p_chunk, p_is_1d, chunk_levels + 1, "p_half")?;
            }
            ColCoordKind::FullPressuresChunked { .. } => {
                return Err(FullposError::NotImplemented {
                    component: "StreamingColumnIntegralAccumulator::ColumnEnergy",
                    detail: "use FullPressures1D or HalfPressures for chunked ColumnEnergy",
                });
            }
            _ => {}
        }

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

        let nlev = self.nlev;
        let stream_tile = fullpos_core::runtime_config::stream_tile_cols();
        let parallelize = should_parallelize(self.ncol * chunk_levels);
        let need_hydro = phi_chunk.is_none();
        let top_pressure = thermo.top_pressure();
        let has_q = q_chunk.is_some();
        let mut p1d_scratch = Vec::new();
        let (p_1d_slice, p_nd_chunk): (&[f64], Option<ColInputSlice<'_>>) = match p_chunk {
            Some(pc) if p_is_1d => (pc.row_as_f64(0, pc.len(), &mut p1d_scratch), None),
            Some(pc) => (&[], Some(pc)),
            None => (&[], None),
        };

        {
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
                }
                | ColCoordKind::FullPressures1D {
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
                    },
                    if need_hydro {
                        hydro.as_mut().map(|h| h.update_parts_mut().phi_half)
                    } else {
                        None
                    },
                ),
                ColCoordKind::HalfPressuresChunked { hydro } => {
                    let rev = hydro.as_ref().is_some_and(|h| h.is_reversed());
                    (
                        ColCoordView::ChunkedHalf {
                            p_1d: p_1d_slice,
                            p_nd: p_nd_chunk,
                            p_is_1d,
                            nlev,
                            reversed: rev,
                            infer_reversed: hydro.is_none(),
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
                    phi_half_opt,
                    stream_tile,
                );
                if parallelize {
                    tiles
                        .into_par_iter()
                        .for_each_init(TileScratch::new, |s, t| run_energy_tile_1d(s, t, &ctx));
                } else {
                    let mut scratch = TileScratch::new();
                    for tile in tiles {
                        run_energy_tile_1d(&mut scratch, tile, &ctx);
                    }
                }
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
                    phi_half_opt,
                    n_outer,
                    n_inner,
                    stream_tile,
                );
                if parallelize {
                    tiles
                        .into_par_iter()
                        .for_each_init(TileScratch::new, |s, t| {
                            run_energy_tile_strided(s, t, &ctx)
                        });
                } else {
                    let mut scratch = TileScratch::new();
                    for tile in tiles {
                        run_energy_tile_strided(&mut scratch, tile, &ctx);
                    }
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
        let ps_opt = self.ps_optional.as_deref();
        let tile_w = fullpos_core::runtime_config::stream_tile_cols();

        let run_tile = |col_start: usize,
                        a0_t: &mut [f64],
                        y0_t: &mut [u8],
                        n0_t: &mut [u8],
                        pp_t: &[f64],
                        pc_t: &[f64],
                        vc_t: &[f64]| {
            let bounds =
                TileBounds::slice(&self.p_top, &self.p_bottom, ps_opt, col_start, a0_t.len());
            for lj in 0..a0_t.len() {
                if !skipna && n0_t[lj] != 0 {
                    continue;
                }
                let pc = pc_t[lj];
                let (e0, e1) = if deferred_is_first {
                    (pc, pc)
                } else {
                    let pp = pp_t[lj];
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
                let Some(w) = bounds.weight(lj, lo, hi, 0.0, f64::INFINITY) else {
                    n0_t[lj] = 1;
                    continue;
                };
                if w > 0.0 {
                    let vc = vc_t[lj];
                    if vc.is_finite() {
                        a0_t[lj] += vc * w;
                        y0_t[lj] = 1;
                    } else if !skipna {
                        n0_t[lj] = 1;
                    }
                }
            }
        };

        if should_parallelize(self.ncol) {
            acc0.par_chunks_mut(tile_w)
                .zip(any0.par_chunks_mut(tile_w))
                .zip(nan0.par_chunks_mut(tile_w))
                .zip(p_prev.par_chunks(tile_w))
                .zip(p_curr.par_chunks(tile_w))
                .zip(v_curr.par_chunks(tile_w))
                .enumerate()
                .for_each(|(t_idx, (((((a0_t, y0_t), n0_t), pp_t), pc_t), vc_t))| {
                    run_tile(t_idx * tile_w, a0_t, y0_t, n0_t, pp_t, pc_t, vc_t);
                });
        } else {
            run_tile(0, acc0, any0, nan0, p_prev, p_curr, v_curr);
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
                let magnitude = compute_ivt_magnitude(&u, &v);
                Ok(StreamingColumnIntegralOutput::Ivt { u, v, magnitude })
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
                let magnitude = compute_ivt_magnitude(&u, &v);
                Ok(StreamingColumnIntegralOutput::Ivt { u, v, magnitude })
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
    let tile_w = fullpos_core::runtime_config::stream_tile_cols();
    if should_parallelize(raw.len()) {
        raw.par_chunks_mut(tile_w)
            .zip(any.par_chunks(tile_w))
            .zip(nan.par_chunks(tile_w))
            .for_each(|((r_t, a_t), n_t)| {
                for j in 0..r_t.len() {
                    let bad = n_t[j] != 0 || (skipna && a_t[j] == 0);
                    r_t[j] = if bad { f64::NAN } else { r_t[j] * inv_g };
                }
            });
    } else {
        for j in 0..raw.len() {
            let bad = nan[j] != 0 || (skipna && any[j] == 0);
            raw[j] = if bad { f64::NAN } else { raw[j] * inv_g };
        }
    }
    raw
}

fn compute_ivt_magnitude(u: &[f64], v: &[f64]) -> Vec<f64> {
    let mut mag = vec![0.0_f64; u.len()];
    let tile_w = fullpos_core::runtime_config::stream_tile_cols();
    if should_parallelize(u.len()) {
        mag.par_chunks_mut(tile_w)
            .zip(u.par_chunks(tile_w))
            .zip(v.par_chunks(tile_w))
            .for_each(|((m_t, u_t), v_t)| {
                for j in 0..m_t.len() {
                    m_t[j] = u_t[j].hypot(v_t[j]);
                }
            });
    } else {
        for j in 0..u.len() {
            mag[j] = u[j].hypot(v[j]);
        }
    }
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
    if should_parallelize(dst_acc.len()) {
        dst_acc
            .par_chunks_mut(tile_w)
            .zip(dst_any.par_chunks_mut(tile_w))
            .zip(dst_nan.par_chunks_mut(tile_w))
            .zip(src_acc.par_chunks(tile_w))
            .zip(src_any.par_chunks(tile_w))
            .zip(src_nan.par_chunks(tile_w))
            .for_each(|(((((da, dy), dn), sa), sy), sn)| {
                for j in 0..da.len() {
                    da[j] += sa[j];
                    dy[j] |= sy[j];
                    dn[j] |= sn[j];
                }
            });
    } else {
        for j in 0..dst_acc.len() {
            dst_acc[j] += src_acc[j];
            dst_any[j] |= src_any[j];
            dst_nan[j] |= src_nan[j];
        }
    }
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
    fn weight(self, lj: usize, lo: f64, hi: f64, col_top: f64, col_bot: f64) -> Option<f64> {
        if !self.has_bounds {
            return Some(hi - lo);
        }
        let mut et = col_top;
        let mut eb = col_bot;
        if let Some(pt) = self.p_top.get(lj) {
            if !pt.is_finite() {
                return None;
            }
            et = fmax_fast(et, pt);
        }
        if let Some(pb) = self.p_bottom.get(lj) {
            if !pb.is_finite() {
                return None;
            }
            eb = fmin_fast(eb, pb);
        }
        if let Some(ps_s) = self.ps {
            eb = fmin_fast(eb, ps_s[lj]);
        }
        Some(layer_overlap(lo, hi, et, eb))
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
    phi_half: Option<&'a mut [f64]>,
}

struct SeamScalarTile<'a> {
    acc0: &'a mut [f64],
    any0: &'a mut [u8],
    nan0: &'a mut [u8],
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
    phi_half: Option<&'a mut [f64]>,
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
    let mut it_ph = phi_half.map(|s| s.chunks_mut(tile_w));

    let mut col_start = 0;
    while let (Some(a0), Some(y0), Some(n0)) = (it_a0.next(), it_y0.next(), it_n0.next()) {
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
                phi_half: it_ph.as_mut().and_then(Iterator::next),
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
    phi_half: Option<&'a mut [f64]>,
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
    let mut r_ph = phi_half.map(|s| s.chunks_exact_mut(n_inner));

    for o in 0..n_outer {
        let row_tiles = collect_tiles_1d(
            r_a0.next().unwrap(),
            r_a1.as_mut().and_then(Iterator::next),
            r_a2.as_mut().and_then(Iterator::next),
            r_y0.next().unwrap(),
            r_y1.as_mut().and_then(Iterator::next),
            r_y2.as_mut().and_then(Iterator::next),
            r_n0.next().unwrap(),
            r_n1.as_mut().and_then(Iterator::next),
            r_n2.as_mut().and_then(Iterator::next),
            r_ph.as_mut().and_then(Iterator::next),
            tile_w,
        );
        for (col_start, tile) in row_tiles {
            out.push((o, col_start, tile));
        }
    }
    out
}

fn collect_seam_tiles_1d<'a>(
    acc0: &'a mut [f64],
    any0: &'a mut [u8],
    nan0: &'a mut [u8],
    p_prev: &'a mut [f64],
    p_curr: &'a mut [f64],
    v_curr: &'a mut [f64],
    tile_w: usize,
) -> Vec<(usize, SeamScalarTile<'a>)> {
    let mut out = Vec::with_capacity(acc0.len().div_ceil(tile_w));
    let mut it_a0 = acc0.chunks_mut(tile_w);
    let mut it_y0 = any0.chunks_mut(tile_w);
    let mut it_n0 = nan0.chunks_mut(tile_w);
    let mut it_pp = p_prev.chunks_mut(tile_w);
    let mut it_pc = p_curr.chunks_mut(tile_w);
    let mut it_vc = v_curr.chunks_mut(tile_w);
    let mut col_start = 0;
    while let (Some(a0), Some(y0), Some(n0), Some(pp), Some(pc), Some(vc)) = (
        it_a0.next(),
        it_y0.next(),
        it_n0.next(),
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
    let mut r_pp = p_prev.chunks_exact_mut(n_inner);
    let mut r_pc = p_curr.chunks_exact_mut(n_inner);
    let mut r_vc = v_curr.chunks_exact_mut(n_inner);
    for o in 0..n_outer {
        let row_tiles = collect_seam_tiles_1d(
            r_a0.next().unwrap(),
            r_y0.next().unwrap(),
            r_n0.next().unwrap(),
            r_pp.next().unwrap(),
            r_pc.next().unwrap(),
            r_vc.next().unwrap(),
            tile_w,
        );
        for (col_start, tile) in row_tiles {
            out.push((o, col_start, tile));
        }
    }
    out
}

#[derive(Clone, Copy)]
enum ColInputSlice<'a> {
    F32(&'a [f32]),
    F64(&'a [f64]),
}

impl<'a> ColInputSlice<'a> {
    #[inline]
    fn from_slice<T: FullposFloat>(s: &'a [T]) -> Self {
        if core::any::TypeId::of::<T>() == core::any::TypeId::of::<f64>() {
            // SAFETY: `TypeId::of::<T>() == TypeId::of::<f64>()` guarantees `T` is `f64`.
            Self::F64(unsafe { core::slice::from_raw_parts(s.as_ptr().cast::<f64>(), s.len()) })
        } else if core::any::TypeId::of::<T>() == core::any::TypeId::of::<f32>() {
            // SAFETY: `TypeId::of::<T>() == TypeId::of::<f32>()` guarantees `T` is `f32`.
            Self::F32(unsafe { core::slice::from_raw_parts(s.as_ptr().cast::<f32>(), s.len()) })
        } else {
            unreachable!("FullposFloat is only implemented for f32 and f64")
        }
    }

    #[inline]
    fn len(self) -> usize {
        match self {
            Self::F32(s) => s.len(),
            Self::F64(s) => s.len(),
        }
    }

    #[inline(always)]
    fn row_as_f64<'b>(self, off: usize, len: usize, scratch: &'b mut Vec<f64>) -> &'b [f64]
    where
        'a: 'b,
    {
        match self {
            Self::F64(s) => &s[off..off + len],
            Self::F32(s) => {
                scratch.clear();
                scratch.extend(s[off..off + len].iter().map(|&x| f64::from(x)));
                scratch.as_slice()
            }
        }
    }
}

struct TileScratch {
    v0: Vec<f64>,
    v1: Vec<f64>,
    v2: Vec<f64>,
    v3: Vec<f64>,
    v4: Vec<f64>,
    p0: Vec<f64>,
    p1: Vec<f64>,
    w: Vec<f64>,
    lnpr: Vec<f64>,
    alph: Vec<f64>,
    bound_err: Vec<u8>,
}

impl TileScratch {
    fn new() -> Self {
        Self {
            v0: Vec::new(),
            v1: Vec::new(),
            v2: Vec::new(),
            v3: Vec::new(),
            v4: Vec::new(),
            p0: Vec::new(),
            p1: Vec::new(),
            w: Vec::new(),
            lnpr: Vec::new(),
            alph: Vec::new(),
            bound_err: Vec::new(),
        }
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
    },
    ChunkedHalf {
        p_1d: &'a [f64],
        p_nd: Option<ColInputSlice<'a>>,
        p_is_1d: bool,
        nlev: usize,
        reversed: bool,
        infer_reversed: bool,
    },
}

impl<'a> ColCoordView<'a> {
    fn from_coord(
        coord: &'a ColCoordKind,
        p_1d: &'a [f64],
        p_nd: Option<ColInputSlice<'a>>,
        p_is_1d: bool,
        nlev: usize,
        infer_reversed: bool,
    ) -> Self {
        match coord {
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
            }
            | ColCoordKind::FullPressures1D {
                p_lo,
                p_hi,
                reversed,
                ..
            } => Self::Fixed1D {
                p_lo,
                p_hi,
                reversed: *reversed,
            },
            ColCoordKind::HalfPressuresChunked { hydro } => Self::ChunkedHalf {
                p_1d,
                p_nd,
                p_is_1d,
                nlev,
                reversed: hydro.as_ref().is_some_and(|h| h.is_reversed()),
                infer_reversed,
            },
            ColCoordKind::FullPressuresChunked { .. } => unreachable!(),
        }
    }

    fn bounds_and_hydro_at_col(
        self,
        k_glob: usize,
        lk: usize,
        col: usize,
        p_col: Option<&[f64]>,
        need_hydro: bool,
        top_pressure: f64,
    ) -> (f64, f64, f64, f64, f64, f64) {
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
                (lo, hi, top, bot, lp, al)
            }
            Self::Fixed1D {
                p_lo,
                p_hi,
                reversed,
            } => {
                let nlev = p_lo.len();
                let lo = p_lo[k_glob];
                let hi = p_hi[k_glob];
                let top = if !reversed { p_lo[0] } else { p_lo[nlev - 1] };
                let bot = if !reversed { p_hi[nlev - 1] } else { p_hi[0] };
                let (lp, al) = if !need_hydro {
                    (0.0, 0.0)
                } else {
                    let is_top = if !reversed {
                        k_glob == 0
                    } else {
                        k_glob == nlev - 1
                    };
                    eval_gphpre_layer_fast(lo, hi, is_top, lo <= top_pressure, top_pressure)
                };
                (lo, hi, top, bot, lp, al)
            }
            Self::ChunkedHalf {
                p_1d,
                p_is_1d,
                nlev,
                reversed,
                infer_reversed,
                ..
            } => {
                let (a, b) = if p_is_1d {
                    (p_1d[lk], p_1d[lk + 1])
                } else {
                    let pc = p_col.expect("p_col validated");
                    (pc[lk], pc[lk + 1])
                };
                let rev = if infer_reversed {
                    reversed || b < a
                } else {
                    reversed
                };
                let (lo, hi) = if !rev { (a, b) } else { (b, a) };
                let (lp, al) = if !need_hydro {
                    (0.0, 0.0)
                } else {
                    let is_top = if !reversed {
                        k_glob == 0
                    } else {
                        k_glob == nlev - 1
                    };
                    eval_gphpre_layer_fast(lo, hi, is_top, lo <= top_pressure, top_pressure)
                };
                (lo, hi, 0.0, f64::INFINITY, lp, al)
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
    top_pressure: f64,
    scratch: &mut TileScratch,
) -> bool {
    scratch.w.resize(tile_cols, 0.0);
    if bounds.has_bounds {
        scratch.bound_err.resize(tile_cols, 0);
    }
    if need_hydro {
        scratch.lnpr.resize(tile_cols, 0.0);
        scratch.alph.resize(tile_cols, 0.0);
    }
    let mut any_err = false;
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
            let (top_idx, bot_idx) = if !reversed { (0, nlev) } else { (nlev, 0) };
            let a_top = ak[top_idx];
            let b_top = bk[top_idx];
            let a_bot = ak[bot_idx];
            let b_bot = bk[bot_idx];
            let ps_row = &ps[o * n_inner + col_start..o * n_inner + col_start + tile_cols];
            if !reversed && k_glob < n_pure_p {
                let lo = ak[k_glob];
                let hi = ak[k_glob + 1];
                if need_hydro {
                    scratch.lnpr[..tile_cols].fill(prefix_lnpr[k_glob]);
                    scratch.alph[..tile_cols].fill(prefix_alph[k_glob]);
                }
                if !bounds.has_bounds {
                    scratch.w[..tile_cols].fill(hi - lo);
                } else {
                    for lj in 0..tile_cols {
                        let ps_j = ps_row[lj];
                        if let Some(w) =
                            bounds.weight(lj, lo, hi, a_top + b_top * ps_j, a_bot + b_bot * ps_j)
                        {
                            scratch.w[lj] = w;
                            scratch.bound_err[lj] = 0;
                        } else {
                            scratch.w[lj] = 0.0;
                            scratch.bound_err[lj] = 1;
                            any_err = true;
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
                    if need_hydro {
                        let (lnpr, alph) =
                            eval_gphpre_layer_fast(lo, hi, is_top, has_zero_top, top_pressure);
                        scratch.lnpr[lj] = lnpr;
                        scratch.alph[lj] = alph;
                    }
                    if !bounds.has_bounds {
                        scratch.w[lj] = hi - lo;
                    } else if let Some(w) =
                        bounds.weight(lj, lo, hi, a_top + b_top * ps_j, a_bot + b_bot * ps_j)
                    {
                        scratch.w[lj] = w;
                        scratch.bound_err[lj] = 0;
                    } else {
                        scratch.w[lj] = 0.0;
                        scratch.bound_err[lj] = 1;
                        any_err = true;
                    }
                }
            }
        }
        ColCoordView::Fixed1D {
            p_lo,
            p_hi,
            reversed,
        } => {
            let nlev = p_lo.len();
            let lo = p_lo[k_glob];
            let hi = p_hi[k_glob];
            let col_top = if !reversed { p_lo[0] } else { p_lo[nlev - 1] };
            let col_bot = if !reversed { p_hi[nlev - 1] } else { p_hi[0] };
            if need_hydro {
                let is_top = if !reversed {
                    k_glob == 0
                } else {
                    k_glob == nlev - 1
                };
                let (lnpr, alph) =
                    eval_gphpre_layer_fast(lo, hi, is_top, lo <= top_pressure, top_pressure);
                scratch.lnpr[..tile_cols].fill(lnpr);
                scratch.alph[..tile_cols].fill(alph);
            }
            if !bounds.has_bounds {
                scratch.w[..tile_cols].fill(hi - lo);
            } else {
                for lj in 0..tile_cols {
                    if let Some(w) = bounds.weight(lj, lo, hi, col_top, col_bot) {
                        scratch.w[lj] = w;
                        scratch.bound_err[lj] = 0;
                    } else {
                        scratch.w[lj] = 0.0;
                        scratch.bound_err[lj] = 1;
                        any_err = true;
                    }
                }
            }
        }
        ColCoordView::ChunkedHalf {
            p_1d,
            p_nd,
            p_is_1d,
            nlev,
            reversed,
            infer_reversed,
        } => {
            let is_top = if !reversed {
                k_glob == 0
            } else {
                k_glob == nlev - 1
            };
            if p_is_1d {
                let a = p_1d[lk];
                let b = p_1d[lk + 1];
                let rev = if infer_reversed {
                    reversed || b < a
                } else {
                    reversed
                };
                let (lo, hi) = if !rev { (a, b) } else { (b, a) };
                if need_hydro {
                    let (lnpr, alph) =
                        eval_gphpre_layer_fast(lo, hi, is_top, lo <= top_pressure, top_pressure);
                    scratch.lnpr[..tile_cols].fill(lnpr);
                    scratch.alph[..tile_cols].fill(alph);
                }
                if !bounds.has_bounds {
                    scratch.w[..tile_cols].fill(hi - lo);
                } else {
                    for lj in 0..tile_cols {
                        if let Some(w) = bounds.weight(lj, lo, hi, 0.0, f64::INFINITY) {
                            scratch.w[lj] = w;
                            scratch.bound_err[lj] = 0;
                        } else {
                            scratch.w[lj] = 0.0;
                            scratch.bound_err[lj] = 1;
                            any_err = true;
                        }
                    }
                }
            } else {
                let p_s = p_nd.expect("p_nd validated");
                let p_base = o * (chunk_levels + 1) * n_inner + col_start;
                let p0_row = p_s.row_as_f64(p_base + lk * n_inner, tile_cols, &mut scratch.p0);
                let p1_row =
                    p_s.row_as_f64(p_base + (lk + 1) * n_inner, tile_cols, &mut scratch.p1);
                for lj in 0..tile_cols {
                    let a = p0_row[lj];
                    let b = p1_row[lj];
                    let rev = if infer_reversed {
                        reversed || b < a
                    } else {
                        reversed
                    };
                    let (lo, hi) = if !rev { (a, b) } else { (b, a) };
                    if need_hydro {
                        let (lnpr, alph) = eval_gphpre_layer_fast(
                            lo,
                            hi,
                            is_top,
                            lo <= top_pressure,
                            top_pressure,
                        );
                        scratch.lnpr[lj] = lnpr;
                        scratch.alph[lj] = alph;
                    }
                    if !bounds.has_bounds {
                        scratch.w[lj] = hi - lo;
                    } else if let Some(w) = bounds.weight(lj, lo, hi, 0.0, f64::INFINITY) {
                        scratch.w[lj] = w;
                        scratch.bound_err[lj] = 0;
                    } else {
                        scratch.w[lj] = 0.0;
                        scratch.bound_err[lj] = 1;
                        any_err = true;
                    }
                }
            }
        }
    }
    any_err
}

struct ScalarTileCtx<'a> {
    k_start: usize,
    chunk_levels: usize,
    n_inner: usize,
    skipna: bool,
    values_chunk: ColInputSlice<'a>,
    p_nd_chunk: Option<ColInputSlice<'a>>,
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
) {
    let tile_cols = tile.acc0.len();
    let bounds = TileBounds::slice(ctx.p_top, ctx.p_bottom, ctx.ps_opt, col_start, tile_cols);
    for lj in 0..tile_cols {
        if !ctx.skipna && tile.nan0[lj] != 0 {
            continue;
        }
        let j = col_start + lj;
        let v_col =
            ctx.values_chunk
                .row_as_f64(j * ctx.chunk_levels, ctx.chunk_levels, &mut scratch.v0);
        let p_col = ctx.p_nd_chunk.map(|s| {
            s.row_as_f64(
                j * (ctx.chunk_levels + 1),
                ctx.chunk_levels + 1,
                &mut scratch.p0,
            )
        });
        for lk in 0..ctx.chunk_levels {
            let k_glob = ctx.k_start + lk;
            let (lo, hi, col_top, col_bot, _, _) = ctx
                .cview
                .bounds_and_hydro_at_col(k_glob, lk, j, p_col, false, 0.0);
            let Some(w) = bounds.weight(lj, lo, hi, col_top, col_bot) else {
                tile.nan0[lj] = 1;
                break;
            };
            if w > 0.0 {
                let v = v_col[lk];
                if v.is_finite() {
                    tile.acc0[lj] += v * w;
                    tile.any0[lj] = 1;
                } else if !ctx.skipna {
                    tile.nan0[lj] = 1;
                    break;
                }
            }
        }
    }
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
    for lk in 0..ctx.chunk_levels {
        let k_glob = ctx.k_start + lk;
        let row_off = base + lk * ctx.n_inner;
        let any_err = eval_tile_level(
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
            0.0,
            scratch,
        );
        let v_row = ctx
            .values_chunk
            .row_as_f64(row_off, tile_cols, &mut scratch.v0);
        let w_row = &scratch.w[..tile_cols];
        for lj in 0..tile_cols {
            if !ctx.skipna && tile.nan0[lj] != 0 {
                continue;
            }
            if any_err && scratch.bound_err[lj] != 0 {
                tile.nan0[lj] = 1;
                continue;
            }
            let w = w_row[lj];
            if w > 0.0 {
                let v = v_row[lj];
                if v.is_finite() {
                    tile.acc0[lj] += v * w;
                    tile.any0[lj] = 1;
                } else if !ctx.skipna {
                    tile.nan0[lj] = 1;
                }
            }
        }
    }
}

struct SeamTileCtx<'a> {
    chunk_levels: usize,
    n_inner: usize,
    direction: StreamDirection,
    has_curr: bool,
    is_first_deferred: bool,
    skipna: bool,
    p_is_1d: bool,
    values_chunk: ColInputSlice<'a>,
    p_chunk: ColInputSlice<'a>,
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
            .row_as_f64(off, ctx.chunk_levels, &mut scratch.v0);
        let p_col = if ctx.p_is_1d {
            ctx.p1d_slice
        } else {
            ctx.p_chunk
                .row_as_f64(off, ctx.chunk_levels, &mut scratch.p0)
        };
        let mut col_has_curr = ctx.has_curr;
        let mut col_first_def = ctx.is_first_deferred;
        let mut p_prev = tile.p_prev[lj];
        let mut p_curr = tile.p_curr[lj];
        let mut v_curr = tile.v_curr[lj];
        let mut a0 = tile.acc0[lj];
        let mut y0 = tile.any0[lj];
        let mut n0 = tile.nan0[lj];

        for step_i in 0..ctx.chunk_levels {
            let lk = match ctx.direction {
                StreamDirection::TopDown => step_i,
                StreamDirection::BottomUp => ctx.chunk_levels - 1 - step_i,
            };
            let p_next = p_col[lk];
            let v_next = v_col[lk];
            if col_has_curr {
                step_full_pressure_col(
                    p_prev,
                    p_curr,
                    v_curr,
                    p_next,
                    col_first_def,
                    bounds,
                    lj,
                    ctx.skipna,
                    &mut a0,
                    &mut y0,
                    &mut n0,
                );
                p_prev = p_curr;
                col_first_def = false;
            }
            col_has_curr = true;
            p_curr = p_next;
            v_curr = v_next;
        }
        tile.p_prev[lj] = p_prev;
        tile.p_curr[lj] = p_curr;
        tile.v_curr[lj] = v_curr;
        tile.acc0[lj] = a0;
        tile.any0[lj] = y0;
        tile.nan0[lj] = n0;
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
    let mut tile_has_curr = ctx.has_curr;
    let mut tile_first_def = ctx.is_first_deferred;

    for step_i in 0..ctx.chunk_levels {
        let lk = match ctx.direction {
            StreamDirection::TopDown => step_i,
            StreamDirection::BottomUp => ctx.chunk_levels - 1 - step_i,
        };
        let row_off = base + lk * ctx.n_inner;
        let v_row = ctx
            .values_chunk
            .row_as_f64(row_off, tile_cols, &mut scratch.v0);
        let p_row = if ctx.p_is_1d {
            None
        } else {
            Some(ctx.p_chunk.row_as_f64(row_off, tile_cols, &mut scratch.p0))
        };
        let p_1d_val = if ctx.p_is_1d { ctx.p1d_slice[lk] } else { 0.0 };
        for lj in 0..tile_cols {
            let p_next = match p_row {
                Some(pr) => pr[lj],
                None => p_1d_val,
            };
            let v_next = v_row[lj];
            if tile_has_curr {
                let p_c = tile.p_curr[lj];
                step_full_pressure_col(
                    tile.p_prev[lj],
                    p_c,
                    tile.v_curr[lj],
                    p_next,
                    tile_first_def,
                    bounds,
                    lj,
                    ctx.skipna,
                    &mut tile.acc0[lj],
                    &mut tile.any0[lj],
                    &mut tile.nan0[lj],
                );
                tile.p_prev[lj] = p_c;
            }
            tile.p_curr[lj] = p_next;
            tile.v_curr[lj] = v_next;
        }
        if tile_has_curr {
            tile_first_def = false;
        }
        tile_has_curr = true;
    }
}

struct IvtTileCtx<'a> {
    k_start: usize,
    chunk_levels: usize,
    n_inner: usize,
    skipna: bool,
    q_chunk: ColInputSlice<'a>,
    u_chunk: ColInputSlice<'a>,
    v_chunk: ColInputSlice<'a>,
    p_nd_chunk: Option<ColInputSlice<'a>>,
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
) {
    let tile_cols = tile.acc0.len();
    let bounds = TileBounds::slice(ctx.p_top, ctx.p_bottom, ctx.ps_opt, col_start, tile_cols);
    let a1 = tile.acc1.as_deref_mut().expect("ivt acc1");
    let y1 = tile.any1.as_deref_mut().expect("ivt any1");
    let n1 = tile.nan1.as_deref_mut().expect("ivt nan1");
    for lj in 0..tile_cols {
        if !ctx.skipna && (tile.nan0[lj] != 0 || n1[lj] != 0) {
            continue;
        }
        let j = col_start + lj;
        let off = j * ctx.chunk_levels;
        let q_col = ctx
            .q_chunk
            .row_as_f64(off, ctx.chunk_levels, &mut scratch.v0);
        let u_col = ctx
            .u_chunk
            .row_as_f64(off, ctx.chunk_levels, &mut scratch.v1);
        let v_col = ctx
            .v_chunk
            .row_as_f64(off, ctx.chunk_levels, &mut scratch.v2);
        let p_col = ctx.p_nd_chunk.map(|s| {
            s.row_as_f64(
                j * (ctx.chunk_levels + 1),
                ctx.chunk_levels + 1,
                &mut scratch.p0,
            )
        });
        for lk in 0..ctx.chunk_levels {
            let k_glob = ctx.k_start + lk;
            let (lo, hi, col_top, col_bot, _, _) = ctx
                .cview
                .bounds_and_hydro_at_col(k_glob, lk, j, p_col, false, 0.0);
            let Some(w) = bounds.weight(lj, lo, hi, col_top, col_bot) else {
                tile.nan0[lj] = 1;
                n1[lj] = 1;
                break;
            };
            if w > 0.0 {
                ivt_step_col(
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
                );
                if !ctx.skipna && (tile.nan0[lj] != 0 || n1[lj] != 0) {
                    break;
                }
            }
        }
    }
}

#[inline(never)]
fn run_ivt_tile_strided(
    scratch: &mut TileScratch,
    (o, col_start, mut tile): (usize, usize, ColumnTile<'_>),
    ctx: &IvtTileCtx<'_>,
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
    let a1 = tile.acc1.as_deref_mut().expect("ivt acc1");
    let y1 = tile.any1.as_deref_mut().expect("ivt any1");
    let n1 = tile.nan1.as_deref_mut().expect("ivt nan1");
    for lk in 0..ctx.chunk_levels {
        let k_glob = ctx.k_start + lk;
        let row_off = base + lk * ctx.n_inner;
        let any_err = eval_tile_level(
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
            0.0,
            scratch,
        );
        let q_row = ctx.q_chunk.row_as_f64(row_off, tile_cols, &mut scratch.v0);
        let u_row = ctx.u_chunk.row_as_f64(row_off, tile_cols, &mut scratch.v1);
        let v_row = ctx.v_chunk.row_as_f64(row_off, tile_cols, &mut scratch.v2);
        let w_row = &scratch.w[..tile_cols];
        for lj in 0..tile_cols {
            if !ctx.skipna && (tile.nan0[lj] != 0 || n1[lj] != 0) {
                continue;
            }
            if any_err && scratch.bound_err[lj] != 0 {
                tile.nan0[lj] = 1;
                n1[lj] = 1;
                continue;
            }
            let w = w_row[lj];
            if w > 0.0 {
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
    t_chunk: ColInputSlice<'a>,
    q_chunk: Option<ColInputSlice<'a>>,
    phi_chunk: Option<ColInputSlice<'a>>,
    u_chunk: Option<ColInputSlice<'a>>,
    v_chunk: Option<ColInputSlice<'a>>,
    p_nd_chunk: Option<ColInputSlice<'a>>,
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
) {
    let tile_cols = tile.acc0.len();
    let bounds = TileBounds::slice(ctx.p_top, ctx.p_bottom, ctx.ps_opt, col_start, tile_cols);
    for lj in 0..tile_cols {
        let j = col_start + lj;
        let off = j * ctx.chunk_levels;
        let t_col = ctx
            .t_chunk
            .row_as_f64(off, ctx.chunk_levels, &mut scratch.v0);
        let q_col = ctx
            .q_chunk
            .map(|s| s.row_as_f64(off, ctx.chunk_levels, &mut scratch.v1));
        let phi_col = ctx
            .phi_chunk
            .map(|s| s.row_as_f64(off, ctx.chunk_levels, &mut scratch.v2));
        let u_col = ctx
            .u_chunk
            .map(|s| s.row_as_f64(off, ctx.chunk_levels, &mut scratch.v3));
        let v_col = ctx
            .v_chunk
            .map(|s| s.row_as_f64(off, ctx.chunk_levels, &mut scratch.v4));
        let p_col = ctx.p_nd_chunk.map(|s| {
            s.row_as_f64(
                j * (ctx.chunk_levels + 1),
                ctx.chunk_levels + 1,
                &mut scratch.p0,
            )
        });
        let mut phi_b = tile.phi_half.as_deref().map_or(0.0, |p| p[lj]);

        for step_i in 0..ctx.chunk_levels {
            let lk = if !ctx.reversed {
                ctx.chunk_levels - 1 - step_i
            } else {
                step_i
            };
            let k_glob = ctx.k_start + lk;
            let (lo, hi, col_top, col_bot, lnpr, alph) = ctx.cview.bounds_and_hydro_at_col(
                k_glob,
                lk,
                j,
                p_col,
                ctx.need_hydro,
                ctx.top_pressure,
            );
            let w_opt = bounds.weight(lj, lo, hi, col_top, col_bot);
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
                w_opt,
                lnpr,
                alph,
                tk,
                qk,
                ctx.has_q,
                phi_explicit,
                uv,
                Some(&mut phi_b),
                ctx.thermo,
                ctx.skipna,
            );
        }
        if let Some(ph) = tile.phi_half.as_deref_mut() {
            ph[lj] = phi_b;
        }
    }
}

#[inline(never)]
fn run_energy_tile_strided(
    scratch: &mut TileScratch,
    (o, col_start, mut tile): (usize, usize, ColumnTile<'_>),
    ctx: &EnergyTileCtx<'_>,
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
        let lk = if !ctx.reversed {
            ctx.chunk_levels - 1 - step_i
        } else {
            step_i
        };
        let k_glob = ctx.k_start + lk;
        let row_off = base + lk * ctx.n_inner;
        let any_err = eval_tile_level(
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
            ctx.top_pressure,
            scratch,
        );
        let t_row = ctx.t_chunk.row_as_f64(row_off, tile_cols, &mut scratch.v0);
        let q_row = ctx
            .q_chunk
            .map(|s| s.row_as_f64(row_off, tile_cols, &mut scratch.v1));
        let phi_row = ctx
            .phi_chunk
            .map(|s| s.row_as_f64(row_off, tile_cols, &mut scratch.v2));
        let u_row = ctx
            .u_chunk
            .map(|s| s.row_as_f64(row_off, tile_cols, &mut scratch.v3));
        let v_row = ctx
            .v_chunk
            .map(|s| s.row_as_f64(row_off, tile_cols, &mut scratch.v4));

        for lj in 0..tile_cols {
            let w_opt = if any_err && scratch.bound_err[lj] != 0 {
                None
            } else {
                Some(scratch.w[lj])
            };
            let (lnpr, alph) = if ctx.need_hydro {
                (scratch.lnpr[lj], scratch.alph[lj])
            } else {
                (0.0, 0.0)
            };
            let tk = t_row[lj];
            let qk = q_row.map_or(0.0, |qs| qs[lj]);
            let phi_explicit = phi_row.map(|pc| pc[lj]);
            let uv = match (u_row, v_row) {
                (Some(us), Some(vs)) => Some((us[lj], vs[lj])),
                _ => None,
            };
            energy_step_col(
                &mut tile,
                lj,
                w_opt,
                lnpr,
                alph,
                tk,
                qk,
                ctx.has_q,
                phi_explicit,
                uv,
                None,
                ctx.thermo,
                ctx.skipna,
            );
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn step_full_pressure_col(
    p_prev: f64,
    p_curr: f64,
    v_curr: f64,
    p_next: f64,
    is_first_deferred: bool,
    bounds: TileBounds<'_>,
    lj: usize,
    skipna: bool,
    acc0: &mut f64,
    any0: &mut u8,
    nan0: &mut u8,
) {
    let (e0, e1) = if is_first_deferred {
        let step_half = 0.5 * (p_next - p_curr);
        let e_outer = if p_next > p_curr {
            fmax_fast(0.0, p_curr - step_half)
        } else {
            p_curr - step_half
        };
        (e_outer, 0.5 * (p_curr + p_next))
    } else {
        (0.5 * (p_prev + p_curr), 0.5 * (p_curr + p_next))
    };
    let (lo, hi) = if e0 <= e1 { (e0, e1) } else { (e1, e0) };
    if skipna || *nan0 == 0 {
        let Some(w) = bounds.weight(lj, lo, hi, 0.0, f64::INFINITY) else {
            *nan0 = 1;
            return;
        };
        if w > 0.0 {
            if v_curr.is_finite() {
                *acc0 += v_curr * w;
                *any0 = 1;
            } else if !skipna {
                *nan0 = 1;
            }
        }
    }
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
) {
    let qu = qv * uv;
    let q_v = qv * vv;
    if qu.is_finite() {
        *acc0 += qu * w;
        *any0 = 1;
    } else if !skipna {
        *nan0 = 1;
    }
    if q_v.is_finite() {
        *acc1 += q_v * w;
        *any1 = 1;
    } else if !skipna {
        *nan1 = 1;
    }
}

#[allow(clippy::too_many_arguments)]
fn energy_step_col(
    tile: &mut ColumnTile<'_>,
    lj: usize,
    w_opt: Option<f64>,
    lnpr: f64,
    alph: f64,
    tk: f64,
    qk: f64,
    has_q: bool,
    phi_explicit: Option<f64>,
    uv: Option<(f64, f64)>,
    phi_b_reg: Option<&mut f64>,
    thermo: CustomThermo,
    skipna: bool,
) {
    let phi_k = match phi_explicit {
        Some(pk) => pk,
        None => {
            if !tk.is_finite() || (has_q && !qk.is_finite()) {
                f64::NAN
            } else {
                let r_moist = if has_q {
                    thermo.r_moist(qk)
                } else {
                    thermo.rd()
                };
                let rt = r_moist * tk;
                match phi_b_reg {
                    Some(phi_b) => {
                        let pk = *phi_b + alph * rt;
                        *phi_b += rt * lnpr;
                        pk
                    }
                    None => {
                        let ph = tile.phi_half.as_deref_mut().expect("phi_half");
                        let phi_b = ph[lj];
                        let pk = phi_b + alph * rt;
                        ph[lj] = phi_b + rt * lnpr;
                        pk
                    }
                }
            }
        }
    };

    let Some(w) = w_opt else {
        tile.nan0[lj] = 1;
        if let Some(n1) = tile.nan1.as_deref_mut() {
            n1[lj] = 1;
        }
        if let Some(n2) = tile.nan2.as_deref_mut() {
            n2[lj] = 1;
        }
        return;
    };

    if w > 0.0 {
        if tk.is_finite() && phi_k.is_finite() {
            let dse_k = thermo.cp_dry() * tk + phi_k;
            tile.acc0[lj] += dse_k * w;
            tile.any0[lj] = 1;
            if has_q {
                if qk.is_finite() {
                    if let (Some(a1), Some(y1)) =
                        (tile.acc1.as_deref_mut(), tile.any1.as_deref_mut())
                    {
                        a1[lj] += (dse_k + thermo.lv() * qk) * w;
                        y1[lj] = 1;
                    }
                } else if !skipna {
                    if let Some(n1) = tile.nan1.as_deref_mut() {
                        n1[lj] = 1;
                    }
                }
            }
        } else if !skipna {
            tile.nan0[lj] = 1;
            if let Some(n1) = tile.nan1.as_deref_mut() {
                n1[lj] = 1;
            }
        }
        if let Some((uk, vk)) = uv {
            let ke_k = 0.5 * (uk * uk + vk * vk);
            if ke_k.is_finite() {
                if let (Some(a2), Some(y2)) = (tile.acc2.as_deref_mut(), tile.any2.as_deref_mut()) {
                    a2[lj] += ke_k * w;
                    y2[lj] = 1;
                }
            } else if !skipna {
                if let Some(n2) = tile.nan2.as_deref_mut() {
                    n2[lj] = 1;
                }
            }
        }
    }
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
        merge_channel(
            &mut self.acc0,
            &mut self.any0,
            &mut self.nan0,
            &other.acc0,
            &other.any0,
            &other.nan0,
        );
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
