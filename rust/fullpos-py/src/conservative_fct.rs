//! PyO3 zero-copy bindings for positive-definite flux-corrected (FCT / CAAS)
//! conservative remapping (`fullpos_horizontal::conservative_fct`).

use fullpos_horizontal::{
    apply_caas_filter_batch as rs_apply_caas_filter_batch,
    apply_conservative_fct_batch as rs_apply_conservative_fct_batch,
    apply_mass_weighted_conservative_fct_batch as rs_apply_mass_weighted_conservative_fct_batch,
    ExtremaBounds, MassWeightDpInput, MissingValueMode, PropertyPreservation,
    PropertyPreservationOptions, SlopeLimiter,
};
use numpy::ndarray::{ArrayD, IxDyn};
use numpy::{
    dtype, Element, IntoPyArray, PyArrayDescrMethods, PyReadonlyArrayDyn, PyUntypedArray,
    PyUntypedArrayMethods,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyTuple;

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

enum PyFloatNd<'py> {
    F32(BorrowedNdC<'py, f32>),
    F64(BorrowedNdC<'py, f64>),
}

#[derive(Clone, Copy)]
enum FloatSlice<'a> {
    F32(&'a [f32]),
    F64(&'a [f64]),
}

enum OwnedFloatVec {
    F32(Vec<f32>),
    F64(Vec<f64>),
}

impl<'py> PyFloatNd<'py> {
    fn shape(&self) -> &[usize] {
        match self {
            Self::F32(b) => b.shape(),
            Self::F64(b) => b.shape(),
        }
    }

    fn as_slice(&self) -> PyResult<FloatSlice<'_>> {
        match self {
            Self::F32(b) => b.as_slice().map(FloatSlice::F32),
            Self::F64(b) => b.as_slice().map(FloatSlice::F64),
        }
    }
}

fn borrow_float_nd<'py>(
    py: Python<'py>,
    obj: &Bound<'py, PyAny>,
    use_f32: bool,
    fn_name: &str,
) -> PyResult<PyFloatNd<'py>> {
    if use_f32 {
        borrow_nd_c::<f32>(py, obj, "float32", fn_name).map(PyFloatNd::F32)
    } else {
        borrow_nd_c::<f64>(py, obj, "float64", fn_name).map(PyFloatNd::F64)
    }
}

fn check_optional_matching_shape(
    s: &[usize],
    leading: &[usize],
    nfields: usize,
    n_pts: usize,
    arg_name: &str,
) -> PyResult<()> {
    if s == [n_pts] {
        return Ok(());
    }
    if !leading.is_empty()
        && (s == [nfields, n_pts]
            || (s.len() == leading.len() + 1
                && &s[..leading.len()] == leading
                && s[leading.len()] == n_pts))
    {
        return Ok(());
    }
    Err(PyValueError::new_err(format!(
        "{arg_name} shape {s:?} does not match ({n_pts},) or ({nfields}, {n_pts})"
    )))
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
    check_optional_matching_shape(borrowed.shape(), leading, nfields, n_src, "src_mask")?;
    Ok(Some(borrowed))
}

fn borrow_optional_f64_matching<'py>(
    py: Python<'py>,
    obj_opt: Option<&Bound<'py, PyAny>>,
    leading: &[usize],
    nfields: usize,
    n_pts: usize,
    arg_name: &str,
) -> PyResult<Option<BorrowedNdC<'py, f64>>> {
    let Some(obj) = obj_opt.filter(|o| !o.is_none()) else {
        return Ok(None);
    };
    let borrowed = borrow_nd_c::<f64>(py, obj, "float64", arg_name)?;
    check_optional_matching_shape(borrowed.shape(), leading, nfields, n_pts, arg_name)?;
    Ok(Some(borrowed))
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

fn into_pyarray_float_dyn<'py>(
    py: Python<'py>,
    data: OwnedFloatVec,
    shape: &[usize],
) -> PyResult<Bound<'py, PyAny>> {
    match data {
        OwnedFloatVec::F32(v) => into_pyarray_dyn(py, v, shape),
        OwnedFloatVec::F64(v) => into_pyarray_dyn(py, v, shape),
    }
}

fn parse_missing_mode(mode: &str) -> PyResult<MissingValueMode> {
    let key = mode.trim().to_ascii_lowercase().replace('-', "_");
    match key.as_str() {
        "renormalize" | "missing_if_all" | "missing_if_all_missing" => {
            Ok(MissingValueMode::Renormalize)
        }
        "missing_if_any" | "missing_if_any_missing" | "strict" => Ok(MissingValueMode::MissingIfAny),
        "missing_if_heaviest" | "missing_if_heaviest_missing" => {
            Ok(MissingValueMode::MissingIfHeaviest)
        }
        "heaviest" => Ok(MissingValueMode::Heaviest),
        other => Err(PyValueError::new_err(format!(
            "unknown missing_mode {other:?}; expected 'renormalize', 'missing_if_all_missing', 'missing_if_any_missing', 'missing_if_heaviest_missing', 'heaviest', or 'strict'"
        ))),
    }
}

fn parse_pp_options(
    property_preservation: Option<&str>,
    bounds: &str,
    min_val: Option<f64>,
    max_val: Option<f64>,
) -> PyResult<PropertyPreservationOptions> {
    let mode = match property_preservation {
        None => PropertyPreservation::None,
        Some(s) => PropertyPreservation::parse(s).map_err(error_to_py)?,
    };
    let bounds_enum = ExtremaBounds::parse(bounds).map_err(error_to_py)?;
    let opts = PropertyPreservationOptions {
        mode,
        bounds: bounds_enum,
        min_val,
        max_val,
    };
    opts.validate().map_err(error_to_py)?;
    Ok(opts)
}

fn leading_count(leading: &[usize], fn_name: &str) -> PyResult<usize> {
    let mut nfields = 1_usize;
    for &d in leading {
        nfields = nfields.checked_mul(d).ok_or_else(|| {
            PyValueError::new_err(format!("{fn_name} leading dimensions overflow usize"))
        })?;
    }
    Ok(nfields)
}

/// Conservative area-weighted remapping with CAAS or FCT property preservation.
#[pyfunction]
#[pyo3(signature = (
    values,
    source_grid,
    target_grid,
    *,
    order=2,
    limiter="barth_jespersen",
    property_preservation=None,
    bounds="local",
    min_val=None,
    max_val=None,
    src_mask=None,
    missing_mode="renormalize"
))]
#[allow(clippy::too_many_arguments)]
fn apply_conservative_fct_batch<'py>(
    py: Python<'py>,
    values: &Bound<'py, PyAny>,
    source_grid: &Bound<'py, PyAny>,
    target_grid: &Bound<'py, PyAny>,
    order: u8,
    limiter: &str,
    property_preservation: Option<&str>,
    bounds: &str,
    min_val: Option<f64>,
    max_val: Option<f64>,
    src_mask: Option<&Bound<'py, PyAny>>,
    missing_mode: &str,
) -> PyResult<Bound<'py, PyAny>> {
    let lim_enum = SlopeLimiter::parse(limiter).map_err(error_to_py)?;
    let miss_enum = parse_missing_mode(missing_mode)?;
    let opts = parse_pp_options(property_preservation, bounds, min_val, max_val)?;
    let src = parse_conservative_grid(py, source_grid)?;
    let tgt = parse_conservative_grid(py, target_grid)?;

    let val_b = borrow_float_nd(
        py,
        values,
        is_f32_ndarray(py, values),
        "apply_conservative_fct_batch",
    )?;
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
    let leading = &shape[..ndim - 1];
    let nfields = leading_count(leading, "apply_conservative_fct_batch")?;
    let mask_b = borrow_optional_bool_mask(py, src_mask, leading, nfields, n_src)?;
    let mask_s = mask_b.as_ref().map(|m| m.as_slice()).transpose()?;
    let mut out_shape = leading.to_vec();
    out_shape.push(n_tgt);

    let out = py
        .detach(|| match val_s {
            FloatSlice::F32(s) => rs_apply_conservative_fct_batch(
                s, nfields, &src, &tgt, order, lim_enum, mask_s, miss_enum, &opts,
            )
            .map(OwnedFloatVec::F32),
            FloatSlice::F64(s) => rs_apply_conservative_fct_batch(
                s, nfields, &src, &tgt, order, lim_enum, mask_s, miss_enum, &opts,
            )
            .map(OwnedFloatVec::F64),
        })
        .map_err(error_to_py)?;
    into_pyarray_float_dyn(py, out, &out_shape)
}

/// Fused mass-weighted conservative remapping with CAAS or FCT property preservation.
#[pyfunction]
#[pyo3(signature = (
    values,
    source_grid,
    target_grid,
    *,
    dp=None,
    sp=None,
    da=None,
    db=None,
    nlev=1,
    inner_stride=1,
    order=2,
    limiter="barth_jespersen",
    property_preservation=None,
    bounds="local",
    min_val=None,
    max_val=None,
    src_mask=None,
    missing_mode="renormalize",
    empty_error=false,
    empty_fill=f64::NAN,
    return_dp=false
))]
#[allow(clippy::too_many_arguments)]
fn conservative_mass_weighted_fct_batch<'py>(
    py: Python<'py>,
    values: &Bound<'py, PyAny>,
    source_grid: &Bound<'py, PyAny>,
    target_grid: &Bound<'py, PyAny>,
    dp: Option<&Bound<'py, PyAny>>,
    sp: Option<&Bound<'py, PyAny>>,
    da: Option<&Bound<'py, PyAny>>,
    db: Option<&Bound<'py, PyAny>>,
    nlev: usize,
    inner_stride: usize,
    order: u8,
    limiter: &str,
    property_preservation: Option<&str>,
    bounds: &str,
    min_val: Option<f64>,
    max_val: Option<f64>,
    src_mask: Option<&Bound<'py, PyAny>>,
    missing_mode: &str,
    empty_error: bool,
    empty_fill: f64,
    return_dp: bool,
) -> PyResult<Bound<'py, PyAny>> {
    let lim_enum = SlopeLimiter::parse(limiter).map_err(error_to_py)?;
    let miss_enum = parse_missing_mode(missing_mode)?;
    let opts = parse_pp_options(property_preservation, bounds, min_val, max_val)?;
    let src = parse_conservative_grid(py, source_grid)?;
    let tgt = parse_conservative_grid(py, target_grid)?;

    let use_f32 = is_f32_ndarray(py, values);
    let val_b = borrow_float_nd(py, values, use_f32, "conservative_mass_weighted_fct_batch")?;
    let shape = val_b.shape().to_vec();
    let n_src = src.npoints();
    let n_tgt = tgt.npoints();
    let (is_1d, nfields) = match *shape.as_slice() {
        [np] => {
            if np != n_src {
                return Err(PyValueError::new_err(format!(
                    "values length {np} does not match source grid npoints {n_src}"
                )));
            }
            (true, 1_usize)
        }
        [nf, np] => {
            if np != n_src {
                return Err(PyValueError::new_err(format!(
                    "values shape ({nf}, {np}) does not match source grid npoints {n_src}"
                )));
            }
            (false, nf)
        }
        _ => {
            return Err(PyValueError::new_err(format!(
                "conservative_mass_weighted_fct_batch expects 1D (n_src,) or 2D (nfields, n_src), got shape {shape:?}"
            )));
        }
    };
    let leading: &[usize] = if is_1d { &[] } else { &[nfields] };
    let mask_b = borrow_optional_bool_mask(py, src_mask, leading, nfields, n_src)?;
    let mask_s = mask_b.as_ref().map(|m| m.as_slice()).transpose()?;
    let val_s = val_b.as_slice()?;

    let (q_out, dp_out) = if let Some(dp_obj) = dp {
        let dp_b = borrow_float_nd(py, dp_obj, use_f32, "dp")?;
        let dp_shape = dp_b.shape();
        let shared = match *dp_shape {
            [np] if np == n_src => true,
            [nf, np] if !is_1d && nf == nfields && np == n_src => false,
            _ => {
                return Err(PyValueError::new_err(format!(
                    "dp shape {dp_shape:?} does not match values shape {shape:?}"
                )));
            }
        };
        let dp_s = dp_b.as_slice()?;
        py.detach(|| match (val_s, dp_s) {
            (FloatSlice::F32(qs), FloatSlice::F32(ds)) => {
                rs_apply_mass_weighted_conservative_fct_batch(
                    qs,
                    MassWeightDpInput::Explicit { dp: ds, shared },
                    nfields,
                    &src,
                    &tgt,
                    order,
                    lim_enum,
                    mask_s,
                    miss_enum,
                    empty_error,
                    empty_fill,
                    return_dp,
                    &opts,
                )
                .map(|(q, d)| (OwnedFloatVec::F32(q), d.map(OwnedFloatVec::F32)))
            }
            (FloatSlice::F64(qs), FloatSlice::F64(ds)) => {
                rs_apply_mass_weighted_conservative_fct_batch(
                    qs,
                    MassWeightDpInput::Explicit { dp: ds, shared },
                    nfields,
                    &src,
                    &tgt,
                    order,
                    lim_enum,
                    mask_s,
                    miss_enum,
                    empty_error,
                    empty_fill,
                    return_dp,
                    &opts,
                )
                .map(|(q, d)| (OwnedFloatVec::F64(q), d.map(OwnedFloatVec::F64)))
            }
            _ => unreachable!("values and dp share dtype"),
        })
        .map_err(error_to_py)?
    } else if let (Some(sp_obj), Some(da_obj), Some(db_obj)) = (sp, da, db) {
        let sp_b = borrow_float_nd(py, sp_obj, use_f32, "sp")?;
        let sp_shape = sp_b.shape();
        let n_sp_fields = match *sp_shape {
            [np] if np == n_src => 1_usize,
            [ns, np] if np == n_src && ns > 0 => ns,
            _ => {
                return Err(PyValueError::new_err(format!(
                    "sp shape {sp_shape:?} is incompatible with source npoints {n_src}"
                )));
            }
        };
        let da_b = borrow_nd_c::<f64>(py, da_obj, "float64", "da")?;
        if da_b.shape().len() != 1 {
            return Err(PyValueError::new_err("da must be 1D float64"));
        }
        let db_b = borrow_nd_c::<f64>(py, db_obj, "float64", "db")?;
        if db_b.shape().len() != 1 {
            return Err(PyValueError::new_err("db must be 1D float64"));
        }
        let sp_s = sp_b.as_slice()?;
        let da_s = da_b.as_slice()?;
        let db_s = db_b.as_slice()?;
        py.detach(|| match (val_s, sp_s) {
            (FloatSlice::F32(qs), FloatSlice::F32(sps)) => {
                rs_apply_mass_weighted_conservative_fct_batch(
                    qs,
                    MassWeightDpInput::HybridSp {
                        sp: sps,
                        n_sp_fields,
                        da: da_s,
                        db: db_s,
                        nlev,
                        inner_stride,
                    },
                    nfields,
                    &src,
                    &tgt,
                    order,
                    lim_enum,
                    mask_s,
                    miss_enum,
                    empty_error,
                    empty_fill,
                    return_dp,
                    &opts,
                )
                .map(|(q, d)| (OwnedFloatVec::F32(q), d.map(OwnedFloatVec::F32)))
            }
            (FloatSlice::F64(qs), FloatSlice::F64(sps)) => {
                rs_apply_mass_weighted_conservative_fct_batch(
                    qs,
                    MassWeightDpInput::HybridSp {
                        sp: sps,
                        n_sp_fields,
                        da: da_s,
                        db: db_s,
                        nlev,
                        inner_stride,
                    },
                    nfields,
                    &src,
                    &tgt,
                    order,
                    lim_enum,
                    mask_s,
                    miss_enum,
                    empty_error,
                    empty_fill,
                    return_dp,
                    &opts,
                )
                .map(|(q, d)| (OwnedFloatVec::F64(q), d.map(OwnedFloatVec::F64)))
            }
            _ => unreachable!("values and sp share dtype"),
        })
        .map_err(error_to_py)?
    } else {
        return Err(PyValueError::new_err(
            "conservative_mass_weighted_fct_batch requires either dp or (sp, da, db)",
        ));
    };

    let out_shape: Vec<usize> = if is_1d {
        vec![n_tgt]
    } else {
        vec![nfields, n_tgt]
    };
    let q_py = into_pyarray_float_dyn(py, q_out, &out_shape)?;
    if let Some(dp_vec) = dp_out {
        let dp_py = into_pyarray_float_dyn(py, dp_vec, &out_shape)?;
        Ok(PyTuple::new(py, [q_py, dp_py])?.into_any())
    } else {
        Ok(q_py)
    }
}

/// Standalone Clip-And-Assured-Sum (CAAS) mass-conserving bounds filter.
#[pyfunction]
#[pyo3(signature = (
    values,
    *,
    weights=None,
    bounds="global",
    min_val=None,
    max_val=None,
    lo=None,
    hi=None
))]
#[allow(clippy::too_many_arguments)]
fn caas_filter_batch<'py>(
    py: Python<'py>,
    values: &Bound<'py, PyAny>,
    weights: Option<&Bound<'py, PyAny>>,
    bounds: Option<&str>,
    min_val: Option<f64>,
    max_val: Option<f64>,
    lo: Option<&Bound<'py, PyAny>>,
    hi: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyAny>> {
    let use_global = match bounds {
        None => false,
        Some(s) => match s.trim().to_ascii_lowercase().replace('-', "_").as_str() {
            "global" => true,
            "none" | "off" | "explicit" => false,
            other => {
                return Err(PyValueError::new_err(format!(
                    "caas_filter bounds must be 'global', 'none', or None, got {other:?}"
                )));
            }
        },
    };
    PropertyPreservationOptions {
        mode: PropertyPreservation::Caas,
        bounds: ExtremaBounds::Global,
        min_val,
        max_val,
    }
    .validate()
    .map_err(error_to_py)?;

    let val_b = borrow_float_nd(py, values, is_f32_ndarray(py, values), "caas_filter_batch")?;
    let shape = val_b.shape().to_vec();
    let ndim = shape.len();
    let n_pts = shape[ndim - 1];
    let leading = &shape[..ndim - 1];
    let nfields = leading_count(leading, "caas_filter_batch")?;
    let val_s = val_b.as_slice()?;

    let w_b = borrow_optional_f64_matching(py, weights, leading, nfields, n_pts, "weights")?;
    let lo_b = borrow_optional_f64_matching(py, lo, leading, nfields, n_pts, "lo")?;
    let hi_b = borrow_optional_f64_matching(py, hi, leading, nfields, n_pts, "hi")?;

    let w_s = w_b.as_ref().map(|x| x.as_slice()).transpose()?;
    let lo_s = lo_b.as_ref().map(|x| x.as_slice()).transpose()?;
    let hi_s = hi_b.as_ref().map(|x| x.as_slice()).transpose()?;

    let out = py
        .detach(|| match val_s {
            FloatSlice::F32(s) => rs_apply_caas_filter_batch(
                s, nfields, n_pts, w_s, lo_s, hi_s, use_global, min_val, max_val,
            )
            .map(OwnedFloatVec::F32),
            FloatSlice::F64(s) => rs_apply_caas_filter_batch(
                s, nfields, n_pts, w_s, lo_s, hi_s, use_global, min_val, max_val,
            )
            .map(OwnedFloatVec::F64),
        })
        .map_err(error_to_py)?;
    into_pyarray_float_dyn(py, out, &shape)
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(apply_conservative_fct_batch, m)?)?;
    m.add_function(wrap_pyfunction!(conservative_mass_weighted_fct_batch, m)?)?;
    m.add_function(wrap_pyfunction!(caas_filter_batch, m)?)?;
    Ok(())
}
