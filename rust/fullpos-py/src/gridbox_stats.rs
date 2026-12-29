//! PyO3 zero-copy bindings for ECMWF `MIR 1.30.2` `GridBoxStatistics` area-overlap
//! statistical reductions (`fullpos_horizontal::gridbox_stats`).

use fullpos_horizontal::gridbox_stats::{GridBoxStat, GridBoxStatsOptions};
use fullpos_horizontal::vector::ZeroAllocFloat;
use fullpos_horizontal::{
    apply_gridbox_stats_batch_with_mode_f32, apply_gridbox_stats_batch_with_mode_f64,
    apply_gridbox_stats_single_with_mode_f32, apply_gridbox_stats_single_with_mode_f64,
    ConservativeGrid, MissingValueMode,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::ffi::{
    borrow_nd_c_min_ndim, borrow_optional_bool_mask_nd, dispatch_f32_f64, into_pyarray_dyn,
    is_f32_ndarray, leading_count, value_err, BufND, FfiFloat,
};
use crate::horizontal::parse_conservative_grid;
use crate::{detach_scoped, error_to_py};

fn parse_missing_mode(mode: &str) -> PyResult<MissingValueMode> {
    let key = mode.trim().to_ascii_lowercase().replace('-', "_");
    match key.as_str() {
        "renormalize" => Ok(MissingValueMode::Renormalize),
        "missing_if_any" | "missing_if_any_missing" | "strict" => Ok(MissingValueMode::MissingIfAny),
        "missing_if_heaviest" | "missing_if_heaviest_missing" => {
            Ok(MissingValueMode::MissingIfHeaviest)
        }
        "missing_if_all" | "missing_if_all_missing" => Ok(MissingValueMode::MissingIfAll),
        "heaviest" => Ok(MissingValueMode::Heaviest),
        other => Err(PyValueError::new_err(format!(
            "unknown missing_mode {other:?}; expected 'renormalize', 'missing_if_all_missing', 'missing_if_any_missing', 'missing_if_heaviest_missing', 'heaviest', or 'strict'"
        ))),
    }
}

trait GridBoxStatsDispatch: FfiFloat + ZeroAllocFloat {
    fn single(
        v: &[Self],
        s: &ConservativeGrid,
        t: &ConservativeGrid,
        m: Option<&[bool]>,
        st: GridBoxStat,
        o: &GridBoxStatsOptions,
        mm: MissingValueMode,
    ) -> fullpos_core::Result<Vec<Self>>;
    #[allow(clippy::too_many_arguments)]
    fn batch(
        v: &[Self],
        nf: usize,
        s: &ConservativeGrid,
        t: &ConservativeGrid,
        m: Option<&[bool]>,
        st: GridBoxStat,
        o: &GridBoxStatsOptions,
        mm: MissingValueMode,
    ) -> fullpos_core::Result<Vec<Self>>;
}

impl GridBoxStatsDispatch for f32 {
    fn single(
        v: &[f32],
        s: &ConservativeGrid,
        t: &ConservativeGrid,
        m: Option<&[bool]>,
        st: GridBoxStat,
        o: &GridBoxStatsOptions,
        mm: MissingValueMode,
    ) -> fullpos_core::Result<Vec<f32>> {
        apply_gridbox_stats_single_with_mode_f32(v, s, t, m, st, o, mm)
    }
    fn batch(
        v: &[f32],
        nf: usize,
        s: &ConservativeGrid,
        t: &ConservativeGrid,
        m: Option<&[bool]>,
        st: GridBoxStat,
        o: &GridBoxStatsOptions,
        mm: MissingValueMode,
    ) -> fullpos_core::Result<Vec<f32>> {
        apply_gridbox_stats_batch_with_mode_f32(v, nf, s, t, m, st, o, mm)
    }
}

impl GridBoxStatsDispatch for f64 {
    fn single(
        v: &[f64],
        s: &ConservativeGrid,
        t: &ConservativeGrid,
        m: Option<&[bool]>,
        st: GridBoxStat,
        o: &GridBoxStatsOptions,
        mm: MissingValueMode,
    ) -> fullpos_core::Result<Vec<f64>> {
        apply_gridbox_stats_single_with_mode_f64(v, s, t, m, st, o, mm)
    }
    fn batch(
        v: &[f64],
        nf: usize,
        s: &ConservativeGrid,
        t: &ConservativeGrid,
        m: Option<&[bool]>,
        st: GridBoxStat,
        o: &GridBoxStatsOptions,
        mm: MissingValueMode,
    ) -> fullpos_core::Result<Vec<f64>> {
        apply_gridbox_stats_batch_with_mode_f64(v, nf, s, t, m, st, o, mm)
    }
}

#[allow(clippy::too_many_arguments)]
fn gridbox_statistics_typed<'py, T: GridBoxStatsDispatch>(
    py: Python<'py>,
    values: &Bound<'py, PyAny>,
    src: &ConservativeGrid,
    tgt: &ConservativeGrid,
    src_mask: Option<&Bound<'py, PyAny>>,
    stat: GridBoxStat,
    options: &GridBoxStatsOptions,
    missing_mode: MissingValueMode,
) -> PyResult<Bound<'py, PyAny>> {
    let val_b =
        borrow_nd_c_min_ndim::<T>(py, values, T::DTYPE_NAME, 1, "gridbox_statistics_batch")?;
    let shape = val_b.shape().to_vec();
    let n_src = src.npoints();
    let n_tgt = tgt.npoints();
    let ndim = shape.len();
    let np = shape[ndim - 1];
    if np != n_src {
        return Err(value_err(format!(
            "values trailing dimension {np} does not match source grid npoints {n_src}"
        )));
    }
    let val_s = val_b.as_slice();

    if ndim == 1 {
        let mask_b = borrow_optional_bool_mask_nd(py, src_mask, &[], 1, n_src, "src_mask")?;
        let mask_s = mask_b.as_ref().map(BufND::as_slice);
        let out = detach_scoped(py, || {
            T::single(val_s, src, tgt, mask_s, stat, options, missing_mode)
        })
        .map_err(error_to_py)?;
        return into_pyarray_dyn(py, out, &[n_tgt]);
    }

    let leading = &shape[..ndim - 1];
    let nfields = leading_count(leading, "gridbox_statistics_batch")?;
    let mask_b = borrow_optional_bool_mask_nd(py, src_mask, leading, nfields, n_src, "src_mask")?;
    let mask_s = mask_b.as_ref().map(BufND::as_slice);
    let mut out_shape = leading.to_vec();
    out_shape.push(n_tgt);

    let out = detach_scoped(py, || {
        T::batch(
            val_s,
            nfields,
            src,
            tgt,
            mask_s,
            stat,
            options,
            missing_mode,
        )
    })
    .map_err(error_to_py)?;
    into_pyarray_dyn(py, out, &out_shape)
}

/// ECMWF `MIR 1.30.2` `GridBoxStatistics`: cell-overlap statistical reductions over
/// `ConservativeGrid` footprints (all 13 `MIR` stats + unweighted/area-weighted `quantile`).
#[pyfunction]
#[pyo3(signature = (
    values,
    source_grid,
    target_grid,
    *,
    stat="mean",
    quantile=None,
    weighted_quantile=false,
    disambiguate_max=true,
    src_mask=None,
    missing_mode="renormalize"
))]
#[allow(clippy::too_many_arguments)]
fn gridbox_statistics_batch<'py>(
    py: Python<'py>,
    values: &Bound<'py, PyAny>,
    source_grid: &Bound<'py, PyAny>,
    target_grid: &Bound<'py, PyAny>,
    stat: &str,
    quantile: Option<f64>,
    weighted_quantile: bool,
    disambiguate_max: bool,
    src_mask: Option<&Bound<'py, PyAny>>,
    missing_mode: &str,
) -> PyResult<Bound<'py, PyAny>> {
    let parsed_stat = GridBoxStat::parse(stat).map_err(error_to_py)?;
    let options = GridBoxStatsOptions {
        quantile,
        weighted_quantile,
        disambiguate_max,
    };
    options.validate(parsed_stat).map_err(error_to_py)?;
    let miss_enum = parse_missing_mode(missing_mode)?;
    let src = parse_conservative_grid(py, source_grid)?;
    let tgt = parse_conservative_grid(py, target_grid)?;

    dispatch_f32_f64!(
        is_f32_ndarray(py, values),
        gridbox_statistics_typed,
        (
            py,
            values,
            &src,
            &tgt,
            src_mask,
            parsed_stat,
            &options,
            miss_enum,
        )
    )
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(gridbox_statistics_batch, m)?)?;
    Ok(())
}
