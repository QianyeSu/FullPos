//! PyO3 zero-copy bindings for ECMWF `MIR` `FrameFilter` boundary ring extraction,
//! masking, expansion, and boundary index lookup (`fullpos_horizontal::frame`).

use fullpos_horizontal::frame::{
    frame_count_2d, frame_count_reduced, frame_expand_2d_batch, frame_expand_reduced_batch,
    frame_extract_2d_batch, frame_extract_reduced_batch, frame_indices_2d as rs_frame_indices_2d,
    frame_indices_reduced as rs_frame_indices_reduced, frame_mask_2d_batch,
    frame_mask_reduced_batch,
};
use fullpos_horizontal::vector::ZeroAllocFloat;
use numpy::ndarray::{ArrayD, IxDyn};
use numpy::{
    dtype, Element, IntoPyArray, PyArray1, PyArrayDescrMethods, PyReadonlyArray1,
    PyReadonlyArrayDyn, PyUntypedArray, PyUntypedArrayMethods,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::error_to_py;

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
    min_ndim: usize,
    fn_name: &str,
) -> PyResult<BorrowedNdC<'py, T>> {
    if let Ok(arr) = obj.extract::<PyReadonlyArrayDyn<'py, T>>() {
        let shape = arr.shape().to_vec();
        if shape.len() < min_ndim {
            return Err(PyValueError::new_err(format!(
                "{fn_name} expects at least a {min_ndim}D array, got {}D",
                shape.len()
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
    if shape.len() < min_ndim {
        return Err(PyValueError::new_err(format!(
            "{fn_name} expects at least a {min_ndim}D array, got {}D",
            shape.len()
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

fn into_pyarray_dyn<'py, T: Element>(
    py: Python<'py>,
    data: Vec<T>,
    shape: &[usize],
) -> PyResult<Bound<'py, PyAny>> {
    let arr = ArrayD::from_shape_vec(IxDyn(shape), data)
        .map_err(|err| PyValueError::new_err(format!("output shape {shape:?} error: {err}")))?;
    Ok(arr.into_pyarray(py).into_any())
}

fn parse_pos_usize(val: i64, name: &str) -> PyResult<usize> {
    if val <= 0 {
        return Err(PyValueError::new_err(format!(
            "{name} must be >= 1, got {val}"
        )));
    }
    usize::try_from(val).map_err(|_| PyValueError::new_err(format!("{name} {val} overflows usize")))
}

fn parse_pl(py: Python<'_>, pl_obj: &Bound<'_, PyAny>) -> PyResult<Vec<usize>> {
    let arr = if let Ok(existing) = pl_obj.extract::<PyReadonlyArray1<'_, i64>>() {
        existing
    } else {
        let np = py.import("numpy")?;
        let coerced = np.call_method1("ascontiguousarray", (pl_obj, "int64"))?;
        coerced
            .extract::<PyReadonlyArray1<'_, i64>>()
            .map_err(|_| {
                PyValueError::new_err("pl must be a 1D integer array of per-ring longitude counts")
            })?
    };
    let slice = arr.as_array();
    if slice.is_empty() {
        return Err(PyValueError::new_err("pl must not be empty"));
    }
    let mut out = Vec::with_capacity(slice.len());
    for (j, &v) in slice.iter().enumerate() {
        if v <= 0 {
            return Err(PyValueError::new_err(format!(
                "pl[{j}] must be positive, got {v}"
            )));
        }
        out.push(v as usize);
    }
    Ok(out)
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

fn vec_usize_to_i64(src: Vec<usize>, name: &str) -> PyResult<Vec<i64>> {
    let mut out = Vec::with_capacity(src.len());
    for v in src {
        let iv = i64::try_from(v)
            .map_err(|_| PyValueError::new_err(format!("{name} index {v} overflows int64")))?;
        out.push(iv);
    }
    Ok(out)
}

fn frame_mask_2d_typed<'py, T: Element + ZeroAllocFloat>(
    py: Python<'py>,
    values: &Bound<'py, PyAny>,
    frame: usize,
    fill_value: f64,
    dtype_name: &str,
) -> PyResult<Bound<'py, PyAny>> {
    let borrowed = borrow_nd_c::<T>(py, values, dtype_name, 2, "frame_mask_2d")?;
    let shape = borrowed.shape().to_vec();
    let ndim = shape.len();
    let ny = shape[ndim - 2];
    let nx = shape[ndim - 1];
    let nfields = leading_count(&shape[..ndim - 2], "frame_mask_2d")?;
    let in_slice = borrowed.as_slice()?;
    let fill = T::from_f64(fill_value);

    let out = py
        .detach(|| frame_mask_2d_batch(in_slice, nfields, ny, nx, frame, fill))
        .map_err(error_to_py)?;
    into_pyarray_dyn(py, out, &shape)
}

fn frame_extract_2d_typed<'py, T: Element + ZeroAllocFloat>(
    py: Python<'py>,
    values: &Bound<'py, PyAny>,
    frame: usize,
    dtype_name: &str,
) -> PyResult<Bound<'py, PyAny>> {
    let borrowed = borrow_nd_c::<T>(py, values, dtype_name, 2, "frame_extract_2d")?;
    let shape = borrowed.shape().to_vec();
    let ndim = shape.len();
    let ny = shape[ndim - 2];
    let nx = shape[ndim - 1];
    let nfields = leading_count(&shape[..ndim - 2], "frame_extract_2d")?;
    let n_frame = frame_count_2d(ny, nx, frame).map_err(error_to_py)?;
    let in_slice = borrowed.as_slice()?;

    let mut out_shape = shape[..ndim - 2].to_vec();
    out_shape.push(n_frame);

    let out = py
        .detach(|| frame_extract_2d_batch(in_slice, nfields, ny, nx, frame))
        .map_err(error_to_py)?;
    into_pyarray_dyn(py, out, &out_shape)
}

fn frame_expand_2d_typed<'py, T: Element + ZeroAllocFloat>(
    py: Python<'py>,
    values: &Bound<'py, PyAny>,
    ny: usize,
    nx: usize,
    frame: usize,
    fill_value: f64,
    dtype_name: &str,
) -> PyResult<Bound<'py, PyAny>> {
    let borrowed = borrow_nd_c::<T>(py, values, dtype_name, 1, "frame_expand_2d")?;
    let shape = borrowed.shape().to_vec();
    let ndim = shape.len();
    let n_frame = shape[ndim - 1];
    let expected_frame = frame_count_2d(ny, nx, frame).map_err(error_to_py)?;
    if n_frame != expected_frame {
        return Err(PyValueError::new_err(format!(
            "frame_expand_2d expected trailing dimension {expected_frame} for shape ({ny}, {nx}) and frame={frame}, got {n_frame}"
        )));
    }
    let nfields = leading_count(&shape[..ndim - 1], "frame_expand_2d")?;
    let in_slice = borrowed.as_slice()?;
    let fill = T::from_f64(fill_value);

    let mut out_shape = shape[..ndim - 1].to_vec();
    out_shape.push(ny);
    out_shape.push(nx);

    let out = py
        .detach(|| frame_expand_2d_batch(in_slice, nfields, ny, nx, frame, fill))
        .map_err(error_to_py)?;
    into_pyarray_dyn(py, out, &out_shape)
}

fn frame_mask_reduced_typed<'py, T: Element + ZeroAllocFloat>(
    py: Python<'py>,
    values: &Bound<'py, PyAny>,
    pl: &[usize],
    frame: usize,
    fill_value: f64,
    dtype_name: &str,
) -> PyResult<Bound<'py, PyAny>> {
    let borrowed = borrow_nd_c::<T>(py, values, dtype_name, 1, "frame_mask_reduced")?;
    let shape = borrowed.shape().to_vec();
    let ndim = shape.len();
    let nfields = leading_count(&shape[..ndim - 1], "frame_mask_reduced")?;
    let in_slice = borrowed.as_slice()?;
    let fill = T::from_f64(fill_value);

    let out = py
        .detach(|| frame_mask_reduced_batch(in_slice, nfields, pl, frame, fill))
        .map_err(error_to_py)?;
    into_pyarray_dyn(py, out, &shape)
}

fn frame_extract_reduced_typed<'py, T: Element + ZeroAllocFloat>(
    py: Python<'py>,
    values: &Bound<'py, PyAny>,
    pl: &[usize],
    frame: usize,
    dtype_name: &str,
) -> PyResult<Bound<'py, PyAny>> {
    let borrowed = borrow_nd_c::<T>(py, values, dtype_name, 1, "frame_extract_reduced")?;
    let shape = borrowed.shape().to_vec();
    let ndim = shape.len();
    let nfields = leading_count(&shape[..ndim - 1], "frame_extract_reduced")?;
    let n_frame = frame_count_reduced(pl, frame).map_err(error_to_py)?;
    let in_slice = borrowed.as_slice()?;

    let mut out_shape = shape[..ndim - 1].to_vec();
    out_shape.push(n_frame);

    let out = py
        .detach(|| frame_extract_reduced_batch(in_slice, nfields, pl, frame))
        .map_err(error_to_py)?;
    into_pyarray_dyn(py, out, &out_shape)
}

fn frame_expand_reduced_typed<'py, T: Element + ZeroAllocFloat>(
    py: Python<'py>,
    values: &Bound<'py, PyAny>,
    pl: &[usize],
    frame: usize,
    fill_value: f64,
    dtype_name: &str,
) -> PyResult<Bound<'py, PyAny>> {
    let borrowed = borrow_nd_c::<T>(py, values, dtype_name, 1, "frame_expand_reduced")?;
    let shape = borrowed.shape().to_vec();
    let ndim = shape.len();
    let nfields = leading_count(&shape[..ndim - 1], "frame_expand_reduced")?;
    let npoints: usize = pl.iter().sum();
    let in_slice = borrowed.as_slice()?;
    let fill = T::from_f64(fill_value);

    let mut out_shape = shape[..ndim - 1].to_vec();
    out_shape.push(npoints);

    let out = py
        .detach(|| frame_expand_reduced_batch(in_slice, nfields, pl, frame, fill))
        .map_err(error_to_py)?;
    into_pyarray_dyn(py, out, &out_shape)
}

/// Mask the interior of a 2D structured array `(..., ny, nx)` outside an outer `frame`-wide
/// boundary ring with `fill_value` (`NaN` by default).
#[pyfunction]
#[pyo3(signature = (values, frame, *, fill_value=f64::NAN))]
fn frame_mask_2d<'py>(
    py: Python<'py>,
    values: &Bound<'py, PyAny>,
    frame: i64,
    fill_value: f64,
) -> PyResult<Bound<'py, PyAny>> {
    let f = parse_pos_usize(frame, "frame")?;
    if is_f32_ndarray(py, values) {
        frame_mask_2d_typed::<f32>(py, values, f, fill_value, "float32")
    } else {
        frame_mask_2d_typed::<f64>(py, values, f, fill_value, "float64")
    }
}

/// Extract compact 1D boundary-ring values `(..., n_frame)` in row-major order from `(..., ny, nx)`.
#[pyfunction]
#[pyo3(signature = (values, frame))]
fn frame_extract_2d<'py>(
    py: Python<'py>,
    values: &Bound<'py, PyAny>,
    frame: i64,
) -> PyResult<Bound<'py, PyAny>> {
    let f = parse_pos_usize(frame, "frame")?;
    if is_f32_ndarray(py, values) {
        frame_extract_2d_typed::<f32>(py, values, f, "float32")
    } else {
        frame_extract_2d_typed::<f64>(py, values, f, "float64")
    }
}

/// Expand compact 1D boundary-ring values `(..., n_frame)` back to `(..., ny, nx)` with `fill_value`
/// in the interior.
#[pyfunction]
#[pyo3(signature = (values, ny, nx, frame, *, fill_value=f64::NAN))]
fn frame_expand_2d<'py>(
    py: Python<'py>,
    values: &Bound<'py, PyAny>,
    ny: i64,
    nx: i64,
    frame: i64,
    fill_value: f64,
) -> PyResult<Bound<'py, PyAny>> {
    let ny_u = parse_pos_usize(ny, "ny")?;
    let nx_u = parse_pos_usize(nx, "nx")?;
    let f = parse_pos_usize(frame, "frame")?;
    if is_f32_ndarray(py, values) {
        frame_expand_2d_typed::<f32>(py, values, ny_u, nx_u, f, fill_value, "float32")
    } else {
        frame_expand_2d_typed::<f64>(py, values, ny_u, nx_u, f, fill_value, "float64")
    }
}

/// Mask the interior of a reduced Gaussian array `(..., npoints)` outside an outer `frame`-ring
/// boundary with `fill_value`.
#[pyfunction]
#[pyo3(signature = (values, pl, frame, *, fill_value=f64::NAN))]
fn frame_mask_reduced<'py>(
    py: Python<'py>,
    values: &Bound<'py, PyAny>,
    pl: &Bound<'py, PyAny>,
    frame: i64,
    fill_value: f64,
) -> PyResult<Bound<'py, PyAny>> {
    let f = parse_pos_usize(frame, "frame")?;
    let pl_vec = parse_pl(py, pl)?;
    if is_f32_ndarray(py, values) {
        frame_mask_reduced_typed::<f32>(py, values, &pl_vec, f, fill_value, "float32")
    } else {
        frame_mask_reduced_typed::<f64>(py, values, &pl_vec, f, fill_value, "float64")
    }
}

/// Extract compact 1D boundary-ring values `(..., n_frame)` from a reduced Gaussian array
/// `(..., npoints)`.
#[pyfunction]
#[pyo3(signature = (values, pl, frame))]
fn frame_extract_reduced<'py>(
    py: Python<'py>,
    values: &Bound<'py, PyAny>,
    pl: &Bound<'py, PyAny>,
    frame: i64,
) -> PyResult<Bound<'py, PyAny>> {
    let f = parse_pos_usize(frame, "frame")?;
    let pl_vec = parse_pl(py, pl)?;
    if is_f32_ndarray(py, values) {
        frame_extract_reduced_typed::<f32>(py, values, &pl_vec, f, "float32")
    } else {
        frame_extract_reduced_typed::<f64>(py, values, &pl_vec, f, "float64")
    }
}

/// Expand compact 1D boundary-ring values `(..., n_frame)` back into a full reduced Gaussian
/// array `(..., npoints)` with `fill_value` in the interior.
#[pyfunction]
#[pyo3(signature = (values, pl, frame, *, fill_value=f64::NAN))]
fn frame_expand_reduced<'py>(
    py: Python<'py>,
    values: &Bound<'py, PyAny>,
    pl: &Bound<'py, PyAny>,
    frame: i64,
    fill_value: f64,
) -> PyResult<Bound<'py, PyAny>> {
    let f = parse_pos_usize(frame, "frame")?;
    let pl_vec = parse_pl(py, pl)?;
    if is_f32_ndarray(py, values) {
        frame_expand_reduced_typed::<f32>(py, values, &pl_vec, f, fill_value, "float32")
    } else {
        frame_expand_reduced_typed::<f64>(py, values, &pl_vec, f, fill_value, "float64")
    }
}

type FrameIndicesTuple<'py> = (
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<i64>>,
);

/// Return deterministic row-major boundary `(flat_index, row_index, col_index)` arrays for `(ny, nx)`.
#[pyfunction]
#[pyo3(signature = (ny, nx, frame))]
fn frame_indices_2d<'py>(
    py: Python<'py>,
    ny: i64,
    nx: i64,
    frame: i64,
) -> PyResult<FrameIndicesTuple<'py>> {
    let ny_u = parse_pos_usize(ny, "ny")?;
    let nx_u = parse_pos_usize(nx, "nx")?;
    let f = parse_pos_usize(frame, "frame")?;
    let (flat, rows, cols) = py
        .detach(|| rs_frame_indices_2d(ny_u, nx_u, f))
        .map_err(error_to_py)?;
    Ok((
        vec_usize_to_i64(flat, "flat")?.into_pyarray(py),
        vec_usize_to_i64(rows, "row")?.into_pyarray(py),
        vec_usize_to_i64(cols, "col")?.into_pyarray(py),
    ))
}

/// Return deterministic row-major boundary `(flat_index, ring_index, lon_index)` arrays for `pl`.
#[pyfunction]
#[pyo3(signature = (pl, frame))]
fn frame_indices_reduced<'py>(
    py: Python<'py>,
    pl: &Bound<'py, PyAny>,
    frame: i64,
) -> PyResult<FrameIndicesTuple<'py>> {
    let f = parse_pos_usize(frame, "frame")?;
    let pl_vec = parse_pl(py, pl)?;
    let (flat, rings, cols) = py
        .detach(|| rs_frame_indices_reduced(&pl_vec, f))
        .map_err(error_to_py)?;
    Ok((
        vec_usize_to_i64(flat, "flat")?.into_pyarray(py),
        vec_usize_to_i64(rings, "ring")?.into_pyarray(py),
        vec_usize_to_i64(cols, "lon")?.into_pyarray(py),
    ))
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(frame_mask_2d, m)?)?;
    m.add_function(wrap_pyfunction!(frame_extract_2d, m)?)?;
    m.add_function(wrap_pyfunction!(frame_expand_2d, m)?)?;
    m.add_function(wrap_pyfunction!(frame_mask_reduced, m)?)?;
    m.add_function(wrap_pyfunction!(frame_extract_reduced, m)?)?;
    m.add_function(wrap_pyfunction!(frame_expand_reduced, m)?)?;
    m.add_function(wrap_pyfunction!(frame_indices_2d, m)?)?;
    m.add_function(wrap_pyfunction!(frame_indices_reduced, m)?)?;
    Ok(())
}
