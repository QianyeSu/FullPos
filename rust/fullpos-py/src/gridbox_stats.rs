//! PyO3 zero-copy bindings for ECMWF `MIR 1.30.2` `GridBoxStatistics` area-overlap
//! statistical reductions (`fullpos_horizontal::gridbox_stats`).

use fullpos_horizontal::gridbox_stats::{
    apply_gridbox_stats_batch_with_mode, apply_gridbox_stats_single_with_mode, GridBoxStat,
    GridBoxStatsOptions,
};
use fullpos_horizontal::vector::ZeroAllocFloat;
use fullpos_horizontal::{ConservativeGrid, MissingValueMode};
use numpy::ndarray::{ArrayD, IxDyn};
use numpy::{
    dtype, Element, IntoPyArray, PyArrayDescrMethods, PyReadonlyArrayDyn, PyUntypedArray,
    PyUntypedArrayMethods,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::error_to_py;
use crate::horizontal::parse_conservative_grid;

enum BorrowedNdC<'py, T: Element> {
    ZeroCopy {
        arr: PyReadonlyArrayDyn<'py, T>,
        shape: Vec<usize>,
    },
    Owned {
        data: Vec<T>,
        shape: Vec<usize>,
    },
}

impl<'py, T: Element> BorrowedNdC<'py, T> {
    fn shape(&self) -> &[usize] {
        match self {
            Self::ZeroCopy { shape, .. } | Self::Owned { shape, .. } => shape,
        }
    }

    fn as_slice(&self) -> PyResult<&[T]> {
        match self {
            Self::ZeroCopy { arr, .. } => arr
                .as_slice()
                .map_err(|e| PyValueError::new_err(format!("input buffer error: {e}"))),
            Self::Owned { data, .. } => Ok(data.as_slice()),
        }
    }
}

fn is_f32_ndarray<'py>(py: Python<'py>, obj: &Bound<'py, PyAny>) -> bool {
    if let Ok(arr) = obj.cast::<PyUntypedArray>() {
        return arr.dtype().is_equiv_to(&dtype::<f32>(py));
    }
    false
}

fn borrow_nd_c<'py, T: Element + Copy>(
    py: Python<'py>,
    obj: &Bound<'py, PyAny>,
    dtype_name: &str,
    fn_name: &str,
) -> PyResult<BorrowedNdC<'py, T>> {
    if let Ok(arr) = obj.extract::<PyReadonlyArrayDyn<'py, T>>() {
        let shape = arr.shape().to_vec();
        if shape.is_empty() {
            return Err(PyValueError::new_err(format!(
                "{fn_name} expects at least a 1D array, got 0D"
            )));
        }
        if arr.is_c_contiguous() && arr.as_slice().is_ok() {
            return Ok(BorrowedNdC::ZeroCopy { arr, shape });
        }
        return Ok(BorrowedNdC::Owned {
            data: arr.as_array().iter().copied().collect(),
            shape,
        });
    }

    let np = py.import("numpy")?;
    let dt = np.getattr(dtype_name)?;
    let coerced = np.call_method1("ascontiguousarray", (obj, dt))?;
    let arr = coerced
        .extract::<PyReadonlyArrayDyn<'py, T>>()
        .map_err(|_| {
            PyValueError::new_err(format!(
                "{fn_name} values must be convertible to a {dtype_name} array"
            ))
        })?;
    let shape = arr.shape().to_vec();
    if shape.is_empty() {
        return Err(PyValueError::new_err(format!(
            "{fn_name} expects at least a 1D array, got 0D"
        )));
    }
    if arr.is_c_contiguous() && arr.as_slice().is_ok() {
        return Ok(BorrowedNdC::ZeroCopy { arr, shape });
    }
    Ok(BorrowedNdC::Owned {
        data: arr.as_array().iter().copied().collect(),
        shape,
    })
}

fn borrow_optional_bool_mask<'py>(
    py: Python<'py>,
    mask_obj: Option<&Bound<'py, PyAny>>,
    leading: &[usize],
    nfields: usize,
    n_src: usize,
) -> PyResult<Option<BorrowedNdC<'py, bool>>> {
    let Some(obj) = mask_obj.filter(|o| !o.is_none()) else {
        return Ok(None);
    };
    let borrowed = borrow_nd_c::<bool>(py, obj, "bool_", "src_mask")?;
    let m_shape = borrowed.shape();
    if m_shape == [n_src] {
        return Ok(Some(borrowed));
    }
    if !leading.is_empty() {
        if m_shape == [nfields, n_src] {
            return Ok(Some(borrowed));
        }
        if m_shape.len() == leading.len() + 1
            && &m_shape[..leading.len()] == leading
            && m_shape[leading.len()] == n_src
        {
            return Ok(Some(borrowed));
        }
    }
    Err(PyValueError::new_err(format!(
        "src_mask shape {m_shape:?} does not match ({n_src},) or ({nfields}, {n_src})"
    )))
}

fn into_pyarray_dyn<'py, T: Element>(
    py: Python<'py>,
    data: Vec<T>,
    shape: &[usize],
) -> PyResult<Bound<'py, PyAny>> {
    let arr = ArrayD::from_shape_vec(IxDyn(shape), data)
        .map_err(|err| PyValueError::new_err(format!("output shape {shape:?} error: {err}")))?;
    Ok(arr.into_pyarray(py).into_any())
}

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

fn leading_count(leading: &[usize]) -> PyResult<usize> {
    let mut nfields = 1_usize;
    for &d in leading {
        nfields = nfields.checked_mul(d).ok_or_else(|| {
            PyValueError::new_err("gridbox_statistics_batch leading dimensions overflow usize")
        })?;
    }
    Ok(nfields)
}

#[allow(clippy::too_many_arguments)]
fn gridbox_statistics_typed<'py, T: Element + ZeroAllocFloat>(
    py: Python<'py>,
    values: &Bound<'py, PyAny>,
    src: &ConservativeGrid,
    tgt: &ConservativeGrid,
    src_mask: Option<&Bound<'py, PyAny>>,
    stat: GridBoxStat,
    options: &GridBoxStatsOptions,
    missing_mode: MissingValueMode,
    dtype_name: &str,
) -> PyResult<Bound<'py, PyAny>> {
    let val_b = borrow_nd_c::<T>(py, values, dtype_name, "gridbox_statistics_batch")?;
    let shape = val_b.shape().to_vec();
    let n_src = src.npoints();
    let n_tgt = tgt.npoints();
    let ndim = shape.len();
    let np = shape[ndim - 1];
    if np != n_src {
        return Err(PyValueError::new_err(format!(
            "values trailing dimension {np} does not match source grid npoints {n_src}"
        )));
    }
    let val_s = val_b.as_slice()?;

    if ndim == 1 {
        let mask_b = borrow_optional_bool_mask(py, src_mask, &[], 1, n_src)?;
        let mask_s = mask_b.as_ref().map(|m| m.as_slice()).transpose()?;
        let out = py
            .detach(|| {
                apply_gridbox_stats_single_with_mode(
                    val_s,
                    src,
                    tgt,
                    mask_s,
                    stat,
                    options,
                    missing_mode,
                )
            })
            .map_err(error_to_py)?;
        return into_pyarray_dyn(py, out, &[n_tgt]);
    }

    let leading = &shape[..ndim - 1];
    let nfields = leading_count(leading)?;
    let mask_b = borrow_optional_bool_mask(py, src_mask, leading, nfields, n_src)?;
    let mask_s = mask_b.as_ref().map(|m| m.as_slice()).transpose()?;
    let mut out_shape = leading.to_vec();
    out_shape.push(n_tgt);

    let out = py
        .detach(|| {
            apply_gridbox_stats_batch_with_mode(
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

    if is_f32_ndarray(py, values) {
        gridbox_statistics_typed::<f32>(
            py,
            values,
            &src,
            &tgt,
            src_mask,
            parsed_stat,
            &options,
            miss_enum,
            "float32",
        )
    } else {
        gridbox_statistics_typed::<f64>(
            py,
            values,
            &src,
            &tgt,
            src_mask,
            parsed_stat,
            &options,
            miss_enum,
            "float64",
        )
    }
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(gridbox_statistics_batch, m)?)?;
    Ok(())
}
