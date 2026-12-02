//! PyO3 bindings for all 18 vertical `_vertical_native` functions.
//!
//! Owned by the Phase 2 `vertical` worker. Signatures match `legacy/src/_vertical_native.c`
//! and `src/fullpos/_vertical/*.py` 1:1 (with optional `specific_humidity=None` added to
//! `theta_pressures` for CY49R1 moist-air potential temperature).
//!
//! Performance & memory invariants:
//! - Zero-copy input borrow for C-contiguous NumPy arrays (`Buf1D` / `Buf2D`).
//! - Native `f32` fast-path preserving `float32` outputs without full-grid `f64` copies.
//! - Zero-copy output transfer (`Array2::from_shape_vec(...).into_pyarray(py)`).
//! - Python GIL released (`py.detach(...)`) across all Rayon-tiled vertical kernels.

use numpy::ndarray::Array2;
use numpy::{
    Element, IntoPyArray, PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2,
    PyUntypedArray, PyUntypedArrayMethods,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyBool;

use crate::{error_to_py, extract_truthy};

enum Buf1D<'py, T: Element> {
    Borrowed(PyReadonlyArray1<'py, T>),
    Owned(Vec<T>),
}

impl<T: Element> Buf1D<'_, T> {
    #[inline]
    fn as_slice(&self) -> &[T] {
        match self {
            Self::Borrowed(ro) => ro
                .as_slice()
                .expect("Buf1D::Borrowed is guaranteed contiguous"),
            Self::Owned(v) => v.as_slice(),
        }
    }
}

enum Buf2D<'py, T: Element> {
    Borrowed(PyReadonlyArray2<'py, T>),
    Owned(Vec<T>),
}

impl<T: Element> Buf2D<'_, T> {
    #[inline]
    fn as_slice(&self) -> &[T] {
        match self {
            Self::Borrowed(ro) => ro
                .as_slice()
                .expect("Buf2D::Borrowed is guaranteed C-contiguous"),
            Self::Owned(v) => v.as_slice(),
        }
    }
}

#[inline]
fn is_f32_2d(obj: &Bound<'_, PyAny>) -> bool {
    obj.cast::<PyArray2<f32>>().is_ok()
}

#[inline]
fn is_f32_1d(obj: &Bound<'_, PyAny>) -> bool {
    obj.cast::<PyArray1<f32>>().is_ok()
}

fn extract_1d<'py, T: Element + Copy>(
    py: Python<'py>,
    obj: &Bound<'py, PyAny>,
    name: &str,
    dtype_name: &str,
) -> PyResult<Buf1D<'py, T>> {
    if let Ok(arr) = obj.cast::<PyArray1<T>>() {
        let ro = arr.readonly();
        if arr.is_c_contiguous() && ro.as_slice().is_ok() {
            return Ok(Buf1D::Borrowed(ro));
        }
        return Ok(Buf1D::Owned(ro.as_array().iter().copied().collect()));
    }
    if let Ok(untyped) = obj.cast::<PyUntypedArray>() {
        if untyped.ndim() != 1 {
            return Err(PyValueError::new_err(format!(
                "{name} must be a 1D array, got {}D",
                untyped.ndim()
            )));
        }
    }
    let np = py.import("numpy")?;
    let conv = np.call_method1("ascontiguousarray", (obj, dtype_name))?;
    let untyped = conv.cast::<PyUntypedArray>().map_err(|_| {
        PyValueError::new_err(format!("{name} could not be converted to a 1D {dtype_name} array"))
    })?;
    if untyped.ndim() != 1 {
        return Err(PyValueError::new_err(format!(
            "{name} must be a 1D array, got {}D",
            untyped.ndim()
        )));
    }
    let arr = conv.cast::<PyArray1<T>>()?;
    let ro = arr.readonly();
    if arr.is_c_contiguous() && ro.as_slice().is_ok() {
        Ok(Buf1D::Borrowed(ro))
    } else {
        Ok(Buf1D::Owned(ro.as_array().iter().copied().collect()))
    }
}

fn copy_2d_row_major<T: Element + Copy>(ro: &PyReadonlyArray2<'_, T>, rows: usize, cols: usize) -> Vec<T> {
    let view = ro.as_array();
    let mut v = Vec::with_capacity(rows * cols);
    for r in 0..rows {
        for c in 0..cols {
            v.push(view[[r, c]]);
        }
    }
    v
}

fn extract_2d<'py, T: Element + Copy>(
    py: Python<'py>,
    obj: &Bound<'py, PyAny>,
    name: &str,
    dtype_name: &str,
) -> PyResult<(usize, usize, Buf2D<'py, T>)> {
    if let Ok(arr) = obj.cast::<PyArray2<T>>() {
        let shape = arr.shape();
        let (rows, cols) = (shape[0], shape[1]);
        let ro = arr.readonly();
        // NOTE: rust-numpy's `ro.as_slice()` returns `Ok` for BOTH C- and F-contiguous
        // arrays; guard with `arr.is_c_contiguous()` so Fortran-ordered inputs are NEVER
        // borrowed in transposed storage order!
        if arr.is_c_contiguous() && ro.as_slice().is_ok() {
            return Ok((rows, cols, Buf2D::Borrowed(ro)));
        }
        return Ok((rows, cols, Buf2D::Owned(copy_2d_row_major(&ro, rows, cols))));
    }
    if let Ok(untyped) = obj.cast::<PyUntypedArray>() {
        if untyped.ndim() != 2 {
            return Err(PyValueError::new_err(format!(
                "{name} must be a 2D array with shape (ncol, nlev), got {}D",
                untyped.ndim()
            )));
        }
    }
    let np = py.import("numpy")?;
    let conv = np.call_method1("ascontiguousarray", (obj, dtype_name))?;
    let untyped = conv.cast::<PyUntypedArray>().map_err(|_| {
        PyValueError::new_err(format!("{name} could not be converted to a 2D {dtype_name} array"))
    })?;
    if untyped.ndim() != 2 {
        return Err(PyValueError::new_err(format!(
            "{name} must be a 2D array with shape (ncol, nlev), got {}D",
            untyped.ndim()
        )));
    }
    let arr = conv.cast::<PyArray2<T>>()?;
    let shape = arr.shape();
    let (rows, cols) = (shape[0], shape[1]);
    let ro = arr.readonly();
    if arr.is_c_contiguous() && ro.as_slice().is_ok() {
        Ok((rows, cols, Buf2D::Borrowed(ro)))
    } else {
        Ok((rows, cols, Buf2D::Owned(copy_2d_row_major(&ro, rows, cols))))
    }
}

fn vec_to_pyarray1<'py, T: Element>(
    py: Python<'py>,
    data: Vec<T>,
) -> Bound<'py, PyAny> {
    data.into_pyarray(py).into_any()
}

fn vec_to_pyarray2<'py, T: Element>(
    py: Python<'py>,
    data: Vec<T>,
    ncol: usize,
    nout: usize,
) -> PyResult<Bound<'py, PyAny>> {
    let arr = Array2::from_shape_vec((ncol, nout), data)
        .map_err(|e| PyValueError::new_err(format!("failed to shape ({ncol}, {nout}) array: {e}")))?;
    Ok(arr.into_pyarray(py).into_any())
}

fn check_same_2d(
    expected: (usize, usize),
    actual: (usize, usize),
    name: &str,
) -> PyResult<()> {
    if expected != actual {
        return Err(PyValueError::new_err(format!(
            "{name} must have shape ({}, {}), got ({}, {})",
            expected.0, expected.1, actual.0, actual.1
        )));
    }
    Ok(())
}

/// Interpolate scalar fields `(ncol, nlev)` to constant pressure levels with OpenIFS `PPQ`.
#[pyfunction]
#[pyo3(signature = (values, ak, bk, ps, levels))]
fn pressure_ppq<'py>(
    py: Python<'py>,
    values: &Bound<'py, PyAny>,
    ak: &Bound<'py, PyAny>,
    bk: &Bound<'py, PyAny>,
    ps: &Bound<'py, PyAny>,
    levels: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let ak_b = extract_1d::<f64>(py, ak, "ak", "float64")?;
    let bk_b = extract_1d::<f64>(py, bk, "bk", "float64")?;
    let ps_b = extract_1d::<f64>(py, ps, "ps", "float64")?;
    let lv_b = extract_1d::<f64>(py, levels, "levels", "float64")?;
    let ak_s = ak_b.as_slice();
    let bk_s = bk_b.as_slice();
    let ps_s = ps_b.as_slice();
    let lv_s = lv_b.as_slice();
    let nout = lv_s.len();

    if is_f32_2d(values) {
        let (ncol, nlev, v_b) = extract_2d::<f32>(py, values, "values", "float32")?;
        let v_s = v_b.as_slice();
        let out = py
            .detach(|| fullpos_vertical::pressure_ppq(v_s, ncol, nlev, ak_s, bk_s, ps_s, lv_s))
            .map_err(error_to_py)?;
        vec_to_pyarray2(py, out, ncol, nout)
    } else {
        let (ncol, nlev, v_b) = extract_2d::<f64>(py, values, "values", "float64")?;
        let v_s = v_b.as_slice();
        let out = py
            .detach(|| fullpos_vertical::pressure_ppq(v_s, ncol, nlev, ak_s, bk_s, ps_s, lv_s))
            .map_err(error_to_py)?;
        vec_to_pyarray2(py, out, ncol, nout)
    }
}

/// Interpolate temperature `(ncol, nlev)` to constant pressure levels with OpenIFS `PPT`.
#[pyfunction]
#[pyo3(signature = (values, ak, bk, ps, levels))]
fn pressure_ppt<'py>(
    py: Python<'py>,
    values: &Bound<'py, PyAny>,
    ak: &Bound<'py, PyAny>,
    bk: &Bound<'py, PyAny>,
    ps: &Bound<'py, PyAny>,
    levels: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let ak_b = extract_1d::<f64>(py, ak, "ak", "float64")?;
    let bk_b = extract_1d::<f64>(py, bk, "bk", "float64")?;
    let ps_b = extract_1d::<f64>(py, ps, "ps", "float64")?;
    let lv_b = extract_1d::<f64>(py, levels, "levels", "float64")?;
    let ak_s = ak_b.as_slice();
    let bk_s = bk_b.as_slice();
    let ps_s = ps_b.as_slice();
    let lv_s = lv_b.as_slice();
    let nout = lv_s.len();

    if is_f32_2d(values) {
        let (ncol, nlev, v_b) = extract_2d::<f32>(py, values, "values", "float32")?;
        let v_s = v_b.as_slice();
        let out = py
            .detach(|| fullpos_vertical::pressure_ppt(v_s, ncol, nlev, ak_s, bk_s, ps_s, lv_s))
            .map_err(error_to_py)?;
        vec_to_pyarray2(py, out, ncol, nout)
    } else {
        let (ncol, nlev, v_b) = extract_2d::<f64>(py, values, "values", "float64")?;
        let v_s = v_b.as_slice();
        let out = py
            .detach(|| fullpos_vertical::pressure_ppt(v_s, ncol, nlev, ak_s, bk_s, ps_s, lv_s))
            .map_err(error_to_py)?;
        vec_to_pyarray2(py, out, ncol, nout)
    }
}

/// Interpolate `(u, v)` winds `(ncol, nlev)` to constant pressure levels with OpenIFS `PPUV`.
#[pyfunction]
#[pyo3(signature = (u, v, ak, bk, ps, levels))]
fn pressure_ppuv<'py>(
    py: Python<'py>,
    u: &Bound<'py, PyAny>,
    v: &Bound<'py, PyAny>,
    ak: &Bound<'py, PyAny>,
    bk: &Bound<'py, PyAny>,
    ps: &Bound<'py, PyAny>,
    levels: &Bound<'py, PyAny>,
) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>)> {
    let ak_b = extract_1d::<f64>(py, ak, "ak", "float64")?;
    let bk_b = extract_1d::<f64>(py, bk, "bk", "float64")?;
    let ps_b = extract_1d::<f64>(py, ps, "ps", "float64")?;
    let lv_b = extract_1d::<f64>(py, levels, "levels", "float64")?;
    let ak_s = ak_b.as_slice();
    let bk_s = bk_b.as_slice();
    let ps_s = ps_b.as_slice();
    let lv_s = lv_b.as_slice();
    let nout = lv_s.len();

    if is_f32_2d(u) && is_f32_2d(v) {
        let (ncol, nlev, u_b) = extract_2d::<f32>(py, u, "u", "float32")?;
        let (vncol, vnlev, v_b) = extract_2d::<f32>(py, v, "v", "float32")?;
        check_same_2d((ncol, nlev), (vncol, vnlev), "v")?;
        let u_s = u_b.as_slice();
        let v_s = v_b.as_slice();
        let (uo, vo) = py
            .detach(|| fullpos_vertical::pressure_ppuv(u_s, v_s, ncol, nlev, ak_s, bk_s, ps_s, lv_s))
            .map_err(error_to_py)?;
        Ok((
            vec_to_pyarray2(py, uo, ncol, nout)?,
            vec_to_pyarray2(py, vo, ncol, nout)?,
        ))
    } else {
        let (ncol, nlev, u_b) = extract_2d::<f64>(py, u, "u", "float64")?;
        let (vncol, vnlev, v_b) = extract_2d::<f64>(py, v, "v", "float64")?;
        check_same_2d((ncol, nlev), (vncol, vnlev), "v")?;
        let u_s = u_b.as_slice();
        let v_s = v_b.as_slice();
        let (uo, vo) = py
            .detach(|| fullpos_vertical::pressure_ppuv(u_s, v_s, ncol, nlev, ak_s, bk_s, ps_s, lv_s))
            .map_err(error_to_py)?;
        Ok((
            vec_to_pyarray2(py, uo, ncol, nout)?,
            vec_to_pyarray2(py, vo, ncol, nout)?,
        ))
    }
}

/// Interpolate `(T, U, V, Q)` to per-column target pressures with OpenIFS CY49R1 `APACHE`.
///
/// Mirrors `legacy/src/_vertical_native.c`: the 9th positional argument may be either
/// `target_ps` (1D array or `None`) or a `bool` shortcut for `enable_lescale`.
#[pyfunction]
#[pyo3(signature = (t, u, v, q, ak, bk, ps, targets, target_ps=None, enable_lescale=None))]
#[allow(clippy::too_many_arguments)]
fn apache_column_pressure_tuvq<'py>(
    py: Python<'py>,
    t: &Bound<'py, PyAny>,
    u: &Bound<'py, PyAny>,
    v: &Bound<'py, PyAny>,
    q: &Bound<'py, PyAny>,
    ak: &Bound<'py, PyAny>,
    bk: &Bound<'py, PyAny>,
    ps: &Bound<'py, PyAny>,
    targets: &Bound<'py, PyAny>,
    target_ps: Option<&Bound<'py, PyAny>>,
    enable_lescale: Option<&Bound<'py, PyAny>>,
) -> PyResult<(
    Bound<'py, PyAny>,
    Bound<'py, PyAny>,
    Bound<'py, PyAny>,
    Bound<'py, PyAny>,
)> {
    let (effective_target_ps_obj, effective_lescale) = match target_ps {
        Some(obj) if obj.is_instance_of::<PyBool>() && enable_lescale.is_none() => {
            (None, obj.is_truthy()?)
        }
        Some(obj) if obj.is_none() => (None, extract_truthy(enable_lescale, false)?),
        other => (other, extract_truthy(enable_lescale, false)?),
    };

    let ak_b = extract_1d::<f64>(py, ak, "ak", "float64")?;
    let bk_b = extract_1d::<f64>(py, bk, "bk", "float64")?;
    let ps_b = extract_1d::<f64>(py, ps, "ps", "float64")?;
    let (tncol, nout, tgt_b) = extract_2d::<f64>(py, targets, "targets", "float64")?;
    let tps_b = match effective_target_ps_obj {
        Some(obj) => Some(extract_1d::<f64>(py, obj, "target_surface_pressure", "float64")?),
        None => None,
    };
    let ak_s = ak_b.as_slice();
    let bk_s = bk_b.as_slice();
    let ps_s = ps_b.as_slice();
    let tgt_s = tgt_b.as_slice();
    let tps_s = tps_b.as_ref().map(Buf1D::as_slice);

    let all_f32 = is_f32_2d(t) && is_f32_2d(u) && is_f32_2d(v) && is_f32_2d(q);
    if all_f32 {
        let (ncol, nlev, t_b) = extract_2d::<f32>(py, t, "t", "float32")?;
        let (uncol, unlev, u_b) = extract_2d::<f32>(py, u, "u", "float32")?;
        let (vncol, vnlev, v_b) = extract_2d::<f32>(py, v, "v", "float32")?;
        let (qncol, qnlev, q_b) = extract_2d::<f32>(py, q, "q", "float32")?;
        check_same_2d((ncol, nlev), (uncol, unlev), "u")?;
        check_same_2d((ncol, nlev), (vncol, vnlev), "v")?;
        check_same_2d((ncol, nlev), (qncol, qnlev), "q")?;
        if tncol != ncol {
            return Err(PyValueError::new_err(format!(
                "targets.shape[0] ({tncol}) must match t.shape[0] ({ncol})"
            )));
        }
        let t_s = t_b.as_slice();
        let u_s = u_b.as_slice();
        let v_s = v_b.as_slice();
        let q_s = q_b.as_slice();
        let res = py
            .detach(|| {
                fullpos_vertical::apache_column_pressure_tuvq(
                    ncol,
                    nlev,
                    nout,
                    t_s,
                    u_s,
                    v_s,
                    q_s,
                    ak_s,
                    bk_s,
                    ps_s,
                    tgt_s,
                    tps_s,
                    effective_lescale,
                )
            })
            .map_err(error_to_py)?;
        Ok((
            vec_to_pyarray2(py, res.temperature, ncol, nout)?,
            vec_to_pyarray2(py, res.u, ncol, nout)?,
            vec_to_pyarray2(py, res.v, ncol, nout)?,
            vec_to_pyarray2(py, res.q, ncol, nout)?,
        ))
    } else {
        let (ncol, nlev, t_b) = extract_2d::<f64>(py, t, "t", "float64")?;
        let (uncol, unlev, u_b) = extract_2d::<f64>(py, u, "u", "float64")?;
        let (vncol, vnlev, v_b) = extract_2d::<f64>(py, v, "v", "float64")?;
        let (qncol, qnlev, q_b) = extract_2d::<f64>(py, q, "q", "float64")?;
        check_same_2d((ncol, nlev), (uncol, unlev), "u")?;
        check_same_2d((ncol, nlev), (vncol, vnlev), "v")?;
        check_same_2d((ncol, nlev), (qncol, qnlev), "q")?;
        if tncol != ncol {
            return Err(PyValueError::new_err(format!(
                "targets.shape[0] ({tncol}) must match t.shape[0] ({ncol})"
            )));
        }
        let t_s = t_b.as_slice();
        let u_s = u_b.as_slice();
        let v_s = v_b.as_slice();
        let q_s = q_b.as_slice();
        let res = py
            .detach(|| {
                fullpos_vertical::apache_column_pressure_tuvq(
                    ncol,
                    nlev,
                    nout,
                    t_s,
                    u_s,
                    v_s,
                    q_s,
                    ak_s,
                    bk_s,
                    ps_s,
                    tgt_s,
                    tps_s,
                    effective_lescale,
                )
            })
            .map_err(error_to_py)?;
        Ok((
            vec_to_pyarray2(py, res.temperature, ncol, nout)?,
            vec_to_pyarray2(py, res.u, ncol, nout)?,
            vec_to_pyarray2(py, res.v, ncol, nout)?,
            vec_to_pyarray2(py, res.q, ncol, nout)?,
        ))
    }
}

/// Interpolate scalar fields `(ncol, nlev)` to per-column target pressures with OpenIFS `PPQ`.
#[pyfunction]
#[pyo3(signature = (values, ak, bk, ps, targets))]
fn column_pressure_ppq<'py>(
    py: Python<'py>,
    values: &Bound<'py, PyAny>,
    ak: &Bound<'py, PyAny>,
    bk: &Bound<'py, PyAny>,
    ps: &Bound<'py, PyAny>,
    targets: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let ak_b = extract_1d::<f64>(py, ak, "ak", "float64")?;
    let bk_b = extract_1d::<f64>(py, bk, "bk", "float64")?;
    let ps_b = extract_1d::<f64>(py, ps, "ps", "float64")?;
    let (tncol, nout, tgt_b) = extract_2d::<f64>(py, targets, "targets", "float64")?;

    let ak_s = ak_b.as_slice();
    let bk_s = bk_b.as_slice();
    let ps_s = ps_b.as_slice();
    let tgt_s = tgt_b.as_slice();

    if is_f32_2d(values) {
        let (ncol, nlev, v_b) = extract_2d::<f32>(py, values, "values", "float32")?;
        if tncol != ncol {
            return Err(PyValueError::new_err(format!(
                "targets.shape[0] ({tncol}) must match values.shape[0] ({ncol})"
            )));
        }
        let v_s = v_b.as_slice();
        let out = py
            .detach(|| {
                fullpos_vertical::column_pressure_ppq(v_s, ncol, nlev, nout, ak_s, bk_s, ps_s, tgt_s)
            })
            .map_err(error_to_py)?;
        vec_to_pyarray2(py, out, ncol, nout)
    } else {
        let (ncol, nlev, v_b) = extract_2d::<f64>(py, values, "values", "float64")?;
        if tncol != ncol {
            return Err(PyValueError::new_err(format!(
                "targets.shape[0] ({tncol}) must match values.shape[0] ({ncol})"
            )));
        }
        let v_s = v_b.as_slice();
        let out = py
            .detach(|| {
                fullpos_vertical::column_pressure_ppq(v_s, ncol, nlev, nout, ak_s, bk_s, ps_s, tgt_s)
            })
            .map_err(error_to_py)?;
        vec_to_pyarray2(py, out, ncol, nout)
    }
}

/// Interpolate temperature `(ncol, nlev)` to per-column target pressures with OpenIFS `PPT`.
#[pyfunction]
#[pyo3(signature = (values, ak, bk, ps, targets))]
fn column_pressure_ppt<'py>(
    py: Python<'py>,
    values: &Bound<'py, PyAny>,
    ak: &Bound<'py, PyAny>,
    bk: &Bound<'py, PyAny>,
    ps: &Bound<'py, PyAny>,
    targets: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let ak_b = extract_1d::<f64>(py, ak, "ak", "float64")?;
    let bk_b = extract_1d::<f64>(py, bk, "bk", "float64")?;
    let ps_b = extract_1d::<f64>(py, ps, "ps", "float64")?;
    let (tncol, nout, tgt_b) = extract_2d::<f64>(py, targets, "targets", "float64")?;
    let ak_s = ak_b.as_slice();
    let bk_s = bk_b.as_slice();
    let ps_s = ps_b.as_slice();
    let tgt_s = tgt_b.as_slice();

    if is_f32_2d(values) {
        let (ncol, nlev, v_b) = extract_2d::<f32>(py, values, "values", "float32")?;
        if tncol != ncol {
            return Err(PyValueError::new_err(format!(
                "targets.shape[0] ({tncol}) must match values.shape[0] ({ncol})"
            )));
        }
        let v_s = v_b.as_slice();
        let out = py
            .detach(|| {
                fullpos_vertical::column_pressure_ppt(v_s, ncol, nlev, nout, ak_s, bk_s, ps_s, tgt_s)
            })
            .map_err(error_to_py)?;
        vec_to_pyarray2(py, out, ncol, nout)
    } else {
        let (ncol, nlev, v_b) = extract_2d::<f64>(py, values, "values", "float64")?;
        if tncol != ncol {
            return Err(PyValueError::new_err(format!(
                "targets.shape[0] ({tncol}) must match values.shape[0] ({ncol})"
            )));
        }
        let v_s = v_b.as_slice();
        let out = py
            .detach(|| {
                fullpos_vertical::column_pressure_ppt(v_s, ncol, nlev, nout, ak_s, bk_s, ps_s, tgt_s)
            })
            .map_err(error_to_py)?;
        vec_to_pyarray2(py, out, ncol, nout)
    }
}

/// Interpolate `(u, v)` winds `(ncol, nlev)` to per-column target pressures with OpenIFS `PPUV`.
#[pyfunction]
#[pyo3(signature = (u, v, ak, bk, ps, targets))]
fn column_pressure_ppuv<'py>(
    py: Python<'py>,
    u: &Bound<'py, PyAny>,
    v: &Bound<'py, PyAny>,
    ak: &Bound<'py, PyAny>,
    bk: &Bound<'py, PyAny>,
    ps: &Bound<'py, PyAny>,
    targets: &Bound<'py, PyAny>,
) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>)> {
    let ak_b = extract_1d::<f64>(py, ak, "ak", "float64")?;
    let bk_b = extract_1d::<f64>(py, bk, "bk", "float64")?;
    let ps_b = extract_1d::<f64>(py, ps, "ps", "float64")?;
    let (tncol, nout, tgt_b) = extract_2d::<f64>(py, targets, "targets", "float64")?;
    let ak_s = ak_b.as_slice();
    let bk_s = bk_b.as_slice();
    let ps_s = ps_b.as_slice();
    let tgt_s = tgt_b.as_slice();

    if is_f32_2d(u) && is_f32_2d(v) {
        let (ncol, nlev, u_b) = extract_2d::<f32>(py, u, "u", "float32")?;
        let (vncol, vnlev, v_b) = extract_2d::<f32>(py, v, "v", "float32")?;
        check_same_2d((ncol, nlev), (vncol, vnlev), "v")?;
        if tncol != ncol {
            return Err(PyValueError::new_err(format!(
                "targets.shape[0] ({tncol}) must match u.shape[0] ({ncol})"
            )));
        }
        let u_s = u_b.as_slice();
        let v_s = v_b.as_slice();
        let (uo, vo) = py
            .detach(|| {
                fullpos_vertical::column_pressure_ppuv(
                    u_s, v_s, ncol, nlev, nout, ak_s, bk_s, ps_s, tgt_s,
                )
            })
            .map_err(error_to_py)?;
        Ok((
            vec_to_pyarray2(py, uo, ncol, nout)?,
            vec_to_pyarray2(py, vo, ncol, nout)?,
        ))
    } else {
        let (ncol, nlev, u_b) = extract_2d::<f64>(py, u, "u", "float64")?;
        let (vncol, vnlev, v_b) = extract_2d::<f64>(py, v, "v", "float64")?;
        check_same_2d((ncol, nlev), (vncol, vnlev), "v")?;
        if tncol != ncol {
            return Err(PyValueError::new_err(format!(
                "targets.shape[0] ({tncol}) must match u.shape[0] ({ncol})"
            )));
        }
        let u_s = u_b.as_slice();
        let v_s = v_b.as_slice();
        let (uo, vo) = py
            .detach(|| {
                fullpos_vertical::column_pressure_ppuv(
                    u_s, v_s, ncol, nlev, nout, ak_s, bk_s, ps_s, tgt_s,
                )
            })
            .map_err(error_to_py)?;
        Ok((
            vec_to_pyarray2(py, uo, ncol, nout)?,
            vec_to_pyarray2(py, vo, ncol, nout)?,
        ))
    }
}

/// Interpolate scalar fields `(ncol, nlev)` to target hybrid levels `(target_ak, target_bk)` with `PPQ`.
#[pyfunction]
#[pyo3(signature = (values, ak, bk, ps, target_ak, target_bk))]
fn hybrid_pressure_ppq<'py>(
    py: Python<'py>,
    values: &Bound<'py, PyAny>,
    ak: &Bound<'py, PyAny>,
    bk: &Bound<'py, PyAny>,
    ps: &Bound<'py, PyAny>,
    target_ak: &Bound<'py, PyAny>,
    target_bk: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let ak_b = extract_1d::<f64>(py, ak, "ak", "float64")?;
    let bk_b = extract_1d::<f64>(py, bk, "bk", "float64")?;
    let ps_b = extract_1d::<f64>(py, ps, "ps", "float64")?;
    let tak_b = extract_1d::<f64>(py, target_ak, "target_ak", "float64")?;
    let tbk_b = extract_1d::<f64>(py, target_bk, "target_bk", "float64")?;
    let ak_s = ak_b.as_slice();
    let bk_s = bk_b.as_slice();
    let ps_s = ps_b.as_slice();
    let tak_s = tak_b.as_slice();
    let tbk_s = tbk_b.as_slice();
    if tak_s.len() < 2 {
        return Err(PyValueError::new_err(
            "target hybrid coefficients must contain at least two half levels",
        ));
    }
    let nout = tak_s.len() - 1;

    if is_f32_2d(values) {
        let (ncol, nlev, v_b) = extract_2d::<f32>(py, values, "values", "float32")?;
        let v_s = v_b.as_slice();
        let out = py
            .detach(|| {
                fullpos_vertical::hybrid_pressure_ppq(v_s, ncol, nlev, ak_s, bk_s, ps_s, tak_s, tbk_s)
            })
            .map_err(error_to_py)?;
        vec_to_pyarray2(py, out, ncol, nout)
    } else {
        let (ncol, nlev, v_b) = extract_2d::<f64>(py, values, "values", "float64")?;
        let v_s = v_b.as_slice();
        let out = py
            .detach(|| {
                fullpos_vertical::hybrid_pressure_ppq(v_s, ncol, nlev, ak_s, bk_s, ps_s, tak_s, tbk_s)
            })
            .map_err(error_to_py)?;
        vec_to_pyarray2(py, out, ncol, nout)
    }
}

/// Interpolate temperature `(ncol, nlev)` to target hybrid levels `(target_ak, target_bk)` with `PPT`.
#[pyfunction]
#[pyo3(signature = (values, ak, bk, ps, target_ak, target_bk))]
fn hybrid_pressure_ppt<'py>(
    py: Python<'py>,
    values: &Bound<'py, PyAny>,
    ak: &Bound<'py, PyAny>,
    bk: &Bound<'py, PyAny>,
    ps: &Bound<'py, PyAny>,
    target_ak: &Bound<'py, PyAny>,
    target_bk: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let ak_b = extract_1d::<f64>(py, ak, "ak", "float64")?;
    let bk_b = extract_1d::<f64>(py, bk, "bk", "float64")?;
    let ps_b = extract_1d::<f64>(py, ps, "ps", "float64")?;
    let tak_b = extract_1d::<f64>(py, target_ak, "target_ak", "float64")?;
    let tbk_b = extract_1d::<f64>(py, target_bk, "target_bk", "float64")?;
    let ak_s = ak_b.as_slice();
    let bk_s = bk_b.as_slice();
    let ps_s = ps_b.as_slice();
    let tak_s = tak_b.as_slice();
    let tbk_s = tbk_b.as_slice();
    if tak_s.len() < 2 {
        return Err(PyValueError::new_err(
            "target hybrid coefficients must contain at least two half levels",
        ));
    }
    let nout = tak_s.len() - 1;

    if is_f32_2d(values) {
        let (ncol, nlev, v_b) = extract_2d::<f32>(py, values, "values", "float32")?;
        let v_s = v_b.as_slice();
        let out = py
            .detach(|| {
                fullpos_vertical::hybrid_pressure_ppt(v_s, ncol, nlev, ak_s, bk_s, ps_s, tak_s, tbk_s)
            })
            .map_err(error_to_py)?;
        vec_to_pyarray2(py, out, ncol, nout)
    } else {
        let (ncol, nlev, v_b) = extract_2d::<f64>(py, values, "values", "float64")?;
        let v_s = v_b.as_slice();
        let out = py
            .detach(|| {
                fullpos_vertical::hybrid_pressure_ppt(v_s, ncol, nlev, ak_s, bk_s, ps_s, tak_s, tbk_s)
            })
            .map_err(error_to_py)?;
        vec_to_pyarray2(py, out, ncol, nout)
    }
}

/// Interpolate `(u, v)` winds `(ncol, nlev)` to target hybrid levels `(target_ak, target_bk)` with `PPUV`.
#[pyfunction]
#[pyo3(signature = (u, v, ak, bk, ps, target_ak, target_bk))]
fn hybrid_pressure_ppuv<'py>(
    py: Python<'py>,
    u: &Bound<'py, PyAny>,
    v: &Bound<'py, PyAny>,
    ak: &Bound<'py, PyAny>,
    bk: &Bound<'py, PyAny>,
    ps: &Bound<'py, PyAny>,
    target_ak: &Bound<'py, PyAny>,
    target_bk: &Bound<'py, PyAny>,
) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>)> {
    let ak_b = extract_1d::<f64>(py, ak, "ak", "float64")?;
    let bk_b = extract_1d::<f64>(py, bk, "bk", "float64")?;
    let ps_b = extract_1d::<f64>(py, ps, "ps", "float64")?;
    let tak_b = extract_1d::<f64>(py, target_ak, "target_ak", "float64")?;
    let tbk_b = extract_1d::<f64>(py, target_bk, "target_bk", "float64")?;
    let ak_s = ak_b.as_slice();
    let bk_s = bk_b.as_slice();
    let ps_s = ps_b.as_slice();
    let tak_s = tak_b.as_slice();
    let tbk_s = tbk_b.as_slice();
    if tak_s.len() < 2 {
        return Err(PyValueError::new_err(
            "target hybrid coefficients must contain at least two half levels",
        ));
    }
    let nout = tak_s.len() - 1;

    if is_f32_2d(u) && is_f32_2d(v) {
        let (ncol, nlev, u_b) = extract_2d::<f32>(py, u, "u", "float32")?;
        let (vncol, vnlev, v_b) = extract_2d::<f32>(py, v, "v", "float32")?;
        check_same_2d((ncol, nlev), (vncol, vnlev), "v")?;
        let u_s = u_b.as_slice();
        let v_s = v_b.as_slice();
        let (uo, vo) = py
            .detach(|| {
                fullpos_vertical::hybrid_pressure_ppuv(
                    u_s, v_s, ncol, nlev, ak_s, bk_s, ps_s, tak_s, tbk_s,
                )
            })
            .map_err(error_to_py)?;
        Ok((
            vec_to_pyarray2(py, uo, ncol, nout)?,
            vec_to_pyarray2(py, vo, ncol, nout)?,
        ))
    } else {
        let (ncol, nlev, u_b) = extract_2d::<f64>(py, u, "u", "float64")?;
        let (vncol, vnlev, v_b) = extract_2d::<f64>(py, v, "v", "float64")?;
        check_same_2d((ncol, nlev), (vncol, vnlev), "v")?;
        let u_s = u_b.as_slice();
        let v_s = v_b.as_slice();
        let (uo, vo) = py
            .detach(|| {
                fullpos_vertical::hybrid_pressure_ppuv(
                    u_s, v_s, ncol, nlev, ak_s, bk_s, ps_s, tak_s, tbk_s,
                )
            })
            .map_err(error_to_py)?;
        Ok((
            vec_to_pyarray2(py, uo, ncol, nout)?,
            vec_to_pyarray2(py, vo, ncol, nout)?,
        ))
    }
}

/// Compute eta / integer model-level target pressures with OpenIFS `PPLETA`/`GPHPRE`.
#[pyfunction]
#[pyo3(signature = (ak, bk, ps, levels))]
fn eta_pressures<'py>(
    py: Python<'py>,
    ak: &Bound<'py, PyAny>,
    bk: &Bound<'py, PyAny>,
    ps: &Bound<'py, PyAny>,
    levels: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let ak_b = extract_1d::<f64>(py, ak, "ak", "float64")?;
    let bk_b = extract_1d::<f64>(py, bk, "bk", "float64")?;
    let ps_b = extract_1d::<f64>(py, ps, "ps", "float64")?;
    let lv_b = extract_1d::<f64>(py, levels, "levels", "float64")?;
    let ak_s = ak_b.as_slice();
    let bk_s = bk_b.as_slice();
    let ps_s = ps_b.as_slice();
    let lv_s = lv_b.as_slice();
    let ncol = ps_s.len();
    let nout = lv_s.len();

    let out = py
        .detach(|| fullpos_vertical::eta_pressures(ak_s, bk_s, ps_s, lv_s))
        .map_err(error_to_py)?;
    vec_to_pyarray2(py, out, ncol, nout)
}

/// Compute potential-temperature target pressures with OpenIFS `GPTET`/`PPLTETA`.
///
/// Accepts an optional 6th argument `specific_humidity` (`None` for dry-air `YOMCST::RKAPPA`,
/// or a `(ncol, nlev)` humidity array for CY49R1 moist-air `GPRCP` `kappa`).
#[pyfunction]
#[pyo3(signature = (temperature, ak, bk, ps, levels, specific_humidity=None))]
fn theta_pressures<'py>(
    py: Python<'py>,
    temperature: &Bound<'py, PyAny>,
    ak: &Bound<'py, PyAny>,
    bk: &Bound<'py, PyAny>,
    ps: &Bound<'py, PyAny>,
    levels: &Bound<'py, PyAny>,
    specific_humidity: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyAny>> {
    let (ncol, nlev, t_b) = extract_2d::<f64>(py, temperature, "temperature", "float64")?;
    let ak_b = extract_1d::<f64>(py, ak, "ak", "float64")?;
    let bk_b = extract_1d::<f64>(py, bk, "bk", "float64")?;
    let ps_b = extract_1d::<f64>(py, ps, "ps", "float64")?;
    let lv_b = extract_1d::<f64>(py, levels, "levels", "float64")?;
    let t_s = t_b.as_slice();
    let ak_s = ak_b.as_slice();
    let bk_s = bk_b.as_slice();
    let ps_s = ps_b.as_slice();
    let lv_s = lv_b.as_slice();
    let nout = lv_s.len();

    let q_b = match specific_humidity {
        Some(obj) if !obj.is_none() => {
            let (qncol, qnlev, qb) = extract_2d::<f64>(py, obj, "specific_humidity", "float64")?;
            check_same_2d((ncol, nlev), (qncol, qnlev), "specific_humidity")?;
            Some(qb)
        }
        _ => None,
    };
    let q_s = q_b.as_ref().map(Buf2D::as_slice);

    let out = py
        .detach(|| {
            fullpos_vertical::pplteta(t_s, q_s, ncol, nlev, ak_s, bk_s, ps_s, lv_s)
        })
        .map_err(error_to_py)?;
    vec_to_pyarray2(py, out, ncol, nout)
}

/// Compute isothermal target pressures with OpenIFS CY49R1 `PPLTW`/`FPPS`.
#[pyfunction]
#[pyo3(signature = (temperature, ak, bk, ps, levels))]
fn temperature_pressures<'py>(
    py: Python<'py>,
    temperature: &Bound<'py, PyAny>,
    ak: &Bound<'py, PyAny>,
    bk: &Bound<'py, PyAny>,
    ps: &Bound<'py, PyAny>,
    levels: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let (ncol, nlev, t_b) = extract_2d::<f64>(py, temperature, "temperature", "float64")?;
    let ak_b = extract_1d::<f64>(py, ak, "ak", "float64")?;
    let bk_b = extract_1d::<f64>(py, bk, "bk", "float64")?;
    let ps_b = extract_1d::<f64>(py, ps, "ps", "float64")?;
    let lv_b = extract_1d::<f64>(py, levels, "levels", "float64")?;
    let t_s = t_b.as_slice();
    let ak_s = ak_b.as_slice();
    let bk_s = bk_b.as_slice();
    let ps_s = ps_b.as_slice();
    let lv_s = lv_b.as_slice();
    let nout = lv_s.len();

    let out = py
        .detach(|| {
            fullpos_vertical::temperature_pressures(t_s, ncol, nlev, ak_s, bk_s, ps_s, lv_s)
        })
        .map_err(error_to_py)?;
    vec_to_pyarray2(py, out, ncol, nout)
}

/// Compute height-above-orography target pressures with OpenIFS `GPHPRE`/`GPGEO`/`FPPS`.
#[pyfunction]
#[pyo3(signature = (temperature, specific_humidity, ak, bk, ps, orography_geopotential, levels))]
#[allow(clippy::too_many_arguments)]
fn height_above_orography_pressures<'py>(
    py: Python<'py>,
    temperature: &Bound<'py, PyAny>,
    specific_humidity: Option<&Bound<'py, PyAny>>,
    ak: &Bound<'py, PyAny>,
    bk: &Bound<'py, PyAny>,
    ps: &Bound<'py, PyAny>,
    orography_geopotential: &Bound<'py, PyAny>,
    levels: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let (ncol, nlev, t_b) = extract_2d::<f64>(py, temperature, "temperature", "float64")?;
    let ak_b = extract_1d::<f64>(py, ak, "ak", "float64")?;
    let bk_b = extract_1d::<f64>(py, bk, "bk", "float64")?;
    let ps_b = extract_1d::<f64>(py, ps, "ps", "float64")?;
    let orog_b = extract_1d::<f64>(py, orography_geopotential, "orography_geopotential", "float64")?;
    let lv_b = extract_1d::<f64>(py, levels, "levels", "float64")?;
    let t_s = t_b.as_slice();
    let ak_s = ak_b.as_slice();
    let bk_s = bk_b.as_slice();
    let ps_s = ps_b.as_slice();
    let orog_s = orog_b.as_slice();
    let lv_s = lv_b.as_slice();
    let nout = lv_s.len();

    let q_b = match specific_humidity {
        Some(obj) if !obj.is_none() => {
            let (qncol, qnlev, qb) = extract_2d::<f64>(py, obj, "specific_humidity", "float64")?;
            check_same_2d((ncol, nlev), (qncol, qnlev), "specific_humidity")?;
            Some(qb)
        }
        _ => None,
    };
    let q_s = q_b.as_ref().map(Buf2D::as_slice);

    let out = py
        .detach(|| {
            fullpos_vertical::height_above_orography_pressures(
                t_s, q_s, ncol, nlev, ak_s, bk_s, ps_s, orog_s, lv_s,
            )
        })
        .map_err(error_to_py)?;
    vec_to_pyarray2(py, out, ncol, nout)
}

/// Compute height-above-mean-sea-level target pressures with OpenIFS `GPHPRE`/`GPGEO`/`FPPS`.
#[pyfunction]
#[pyo3(signature = (temperature, specific_humidity, ak, bk, ps, orography_geopotential, levels))]
#[allow(clippy::too_many_arguments)]
fn height_above_sea_pressures<'py>(
    py: Python<'py>,
    temperature: &Bound<'py, PyAny>,
    specific_humidity: Option<&Bound<'py, PyAny>>,
    ak: &Bound<'py, PyAny>,
    bk: &Bound<'py, PyAny>,
    ps: &Bound<'py, PyAny>,
    orography_geopotential: &Bound<'py, PyAny>,
    levels: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let (ncol, nlev, t_b) = extract_2d::<f64>(py, temperature, "temperature", "float64")?;
    let ak_b = extract_1d::<f64>(py, ak, "ak", "float64")?;
    let bk_b = extract_1d::<f64>(py, bk, "bk", "float64")?;
    let ps_b = extract_1d::<f64>(py, ps, "ps", "float64")?;
    let orog_b = extract_1d::<f64>(py, orography_geopotential, "orography_geopotential", "float64")?;
    let lv_b = extract_1d::<f64>(py, levels, "levels", "float64")?;
    let t_s = t_b.as_slice();
    let ak_s = ak_b.as_slice();
    let bk_s = bk_b.as_slice();
    let ps_s = ps_b.as_slice();
    let orog_s = orog_b.as_slice();
    let lv_s = lv_b.as_slice();
    let nout = lv_s.len();

    let q_b = match specific_humidity {
        Some(obj) if !obj.is_none() => {
            let (qncol, qnlev, qb) = extract_2d::<f64>(py, obj, "specific_humidity", "float64")?;
            check_same_2d((ncol, nlev), (qncol, qnlev), "specific_humidity")?;
            Some(qb)
        }
        _ => None,
    };
    let q_s = q_b.as_ref().map(Buf2D::as_slice);

    let out = py
        .detach(|| {
            fullpos_vertical::height_above_sea_pressures(
                t_s, q_s, ncol, nlev, ak_s, bk_s, ps_s, orog_s, lv_s,
            )
        })
        .map_err(error_to_py)?;
    vec_to_pyarray2(py, out, ncol, nout)
}

/// Compute potential-vorticity target pressures with OpenIFS `PPLTP`.
#[pyfunction]
#[pyo3(signature = (pv, ak, bk, ps, coriolis, levels))]
fn potential_vorticity_pressures<'py>(
    py: Python<'py>,
    pv: &Bound<'py, PyAny>,
    ak: &Bound<'py, PyAny>,
    bk: &Bound<'py, PyAny>,
    ps: &Bound<'py, PyAny>,
    coriolis: &Bound<'py, PyAny>,
    levels: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let (ncol, nlev, pv_b) = extract_2d::<f64>(py, pv, "pv", "float64")?;
    let ak_b = extract_1d::<f64>(py, ak, "ak", "float64")?;
    let bk_b = extract_1d::<f64>(py, bk, "bk", "float64")?;
    let ps_b = extract_1d::<f64>(py, ps, "ps", "float64")?;
    let cor_b = extract_1d::<f64>(py, coriolis, "coriolis", "float64")?;
    let lv_b = extract_1d::<f64>(py, levels, "levels", "float64")?;
    let pv_s = pv_b.as_slice();
    let ak_s = ak_b.as_slice();
    let bk_s = bk_b.as_slice();
    let ps_s = ps_b.as_slice();
    let cor_s = cor_b.as_slice();
    let lv_s = lv_b.as_slice();
    let nout = lv_s.len();

    let out = py
        .detach(|| {
            fullpos_vertical::potential_vorticity_pressures(
                pv_s, ncol, nlev, ak_s, bk_s, ps_s, cor_s, lv_s,
            )
        })
        .map_err(error_to_py)?;
    vec_to_pyarray2(py, out, ncol, nout)
}

/// Compute moist-air `kappa = R / Cp` from specific humidity with OpenIFS CY49R1 `GPRCP`.
#[pyfunction]
#[pyo3(signature = (q))]
fn gprcp_kappa<'py>(py: Python<'py>, q: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    if is_f32_2d(q) {
        let (ncol, nlev, q_b) = extract_2d::<f32>(py, q, "q", "float32")?;
        let q_s = q_b.as_slice();
        let out = py
            .detach(|| fullpos_vertical::gprcp_kappa(q_s, ncol, nlev))
            .map_err(error_to_py)?;
        vec_to_pyarray2(py, out, ncol, nlev)
    } else {
        let (ncol, nlev, q_b) = extract_2d::<f64>(py, q, "q", "float64")?;
        let q_s = q_b.as_slice();
        let out = py
            .detach(|| fullpos_vertical::gprcp_kappa(q_s, ncol, nlev))
            .map_err(error_to_py)?;
        vec_to_pyarray2(py, out, ncol, nlev)
    }
}

/// Diagnose model-level Ertel potential vorticity and potential temperature with OpenIFS CY49R1 `GPPVO`.
#[pyfunction]
#[pyo3(signature = (u, v, temperature, vort, tm, tl, spm, spl, kappa, ak, bk, ps, coriolis))]
#[allow(clippy::too_many_arguments)]
fn diagnose_potential_vorticity<'py>(
    py: Python<'py>,
    u: &Bound<'py, PyAny>,
    v: &Bound<'py, PyAny>,
    temperature: &Bound<'py, PyAny>,
    vort: &Bound<'py, PyAny>,
    tm: &Bound<'py, PyAny>,
    tl: &Bound<'py, PyAny>,
    spm: &Bound<'py, PyAny>,
    spl: &Bound<'py, PyAny>,
    kappa: &Bound<'py, PyAny>,
    ak: &Bound<'py, PyAny>,
    bk: &Bound<'py, PyAny>,
    ps: &Bound<'py, PyAny>,
    coriolis: &Bound<'py, PyAny>,
) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>)> {
    let ak_b = extract_1d::<f64>(py, ak, "ak", "float64")?;
    let bk_b = extract_1d::<f64>(py, bk, "bk", "float64")?;
    let ps_b = extract_1d::<f64>(py, ps, "ps", "float64")?;
    let cor_b = extract_1d::<f64>(py, coriolis, "coriolis", "float64")?;
    let ak_s = ak_b.as_slice();
    let bk_s = bk_b.as_slice();
    let ps_s = ps_b.as_slice();
    let cor_s = cor_b.as_slice();

    let all_f32 = is_f32_2d(u)
        && is_f32_2d(v)
        && is_f32_2d(temperature)
        && is_f32_2d(vort)
        && is_f32_2d(tm)
        && is_f32_2d(tl)
        && is_f32_2d(kappa)
        && is_f32_1d(spm)
        && is_f32_1d(spl);

    if all_f32 {
        let (ncol, nlev, u_b) = extract_2d::<f32>(py, u, "u", "float32")?;
        let (vncol, vnlev, v_b) = extract_2d::<f32>(py, v, "v", "float32")?;
        let (tncol, tnlev, t_b) = extract_2d::<f32>(py, temperature, "temperature", "float32")?;
        let (voncol, vonlev, vo_b) = extract_2d::<f32>(py, vort, "relative_vorticity", "float32")?;
        let (tmncol, tmnlev, tm_b) = extract_2d::<f32>(py, tm, "tm", "float32")?;
        let (tlncol, tlnlev, tl_b) = extract_2d::<f32>(py, tl, "tl", "float32")?;
        let (kncol, knlev, kap_b) = extract_2d::<f32>(py, kappa, "kappa", "float32")?;
        let spm_b = extract_1d::<f32>(py, spm, "spm", "float32")?;
        let spl_b = extract_1d::<f32>(py, spl, "spl", "float32")?;
        check_same_2d((ncol, nlev), (vncol, vnlev), "v")?;
        check_same_2d((ncol, nlev), (tncol, tnlev), "temperature")?;
        check_same_2d((ncol, nlev), (voncol, vonlev), "relative_vorticity")?;
        check_same_2d((ncol, nlev), (tmncol, tmnlev), "tm")?;
        check_same_2d((ncol, nlev), (tlncol, tlnlev), "tl")?;
        check_same_2d((ncol, nlev), (kncol, knlev), "kappa")?;
        let u_s = u_b.as_slice();
        let v_s = v_b.as_slice();
        let t_s = t_b.as_slice();
        let vo_s = vo_b.as_slice();
        let tm_s = tm_b.as_slice();
        let tl_s = tl_b.as_slice();
        let spm_s = spm_b.as_slice();
        let spl_s = spl_b.as_slice();
        let kap_s = kap_b.as_slice();

        let diag = py
            .detach(|| {
                fullpos_vertical::diagnose_potential_vorticity(
                    ncol, nlev, u_s, v_s, t_s, vo_s, tm_s, tl_s, spm_s, spl_s, kap_s, ak_s, bk_s,
                    ps_s, cor_s,
                )
            })
            .map_err(error_to_py)?;
        Ok((
            vec_to_pyarray2(py, diag.pv, ncol, nlev)?,
            vec_to_pyarray2(py, diag.theta, ncol, nlev)?,
        ))
    } else {
        let (ncol, nlev, u_b) = extract_2d::<f64>(py, u, "u", "float64")?;
        let (vncol, vnlev, v_b) = extract_2d::<f64>(py, v, "v", "float64")?;
        let (tncol, tnlev, t_b) = extract_2d::<f64>(py, temperature, "temperature", "float64")?;
        let (voncol, vonlev, vo_b) = extract_2d::<f64>(py, vort, "relative_vorticity", "float64")?;
        let (tmncol, tmnlev, tm_b) = extract_2d::<f64>(py, tm, "tm", "float64")?;
        let (tlncol, tlnlev, tl_b) = extract_2d::<f64>(py, tl, "tl", "float64")?;
        let (kncol, knlev, kap_b) = extract_2d::<f64>(py, kappa, "kappa", "float64")?;
        let spm_b = extract_1d::<f64>(py, spm, "spm", "float64")?;
        let spl_b = extract_1d::<f64>(py, spl, "spl", "float64")?;
        check_same_2d((ncol, nlev), (vncol, vnlev), "v")?;
        check_same_2d((ncol, nlev), (tncol, tnlev), "temperature")?;
        check_same_2d((ncol, nlev), (voncol, vonlev), "relative_vorticity")?;
        check_same_2d((ncol, nlev), (tmncol, tmnlev), "tm")?;
        check_same_2d((ncol, nlev), (tlncol, tlnlev), "tl")?;
        check_same_2d((ncol, nlev), (kncol, knlev), "kappa")?;
        let u_s = u_b.as_slice();
        let v_s = v_b.as_slice();
        let t_s = t_b.as_slice();
        let vo_s = vo_b.as_slice();
        let tm_s = tm_b.as_slice();
        let tl_s = tl_b.as_slice();
        let spm_s = spm_b.as_slice();
        let spl_s = spl_b.as_slice();
        let kap_s = kap_b.as_slice();

        let diag = py
            .detach(|| {
                fullpos_vertical::diagnose_potential_vorticity(
                    ncol, nlev, u_s, v_s, t_s, vo_s, tm_s, tl_s, spm_s, spl_s, kap_s, ak_s, bk_s,
                    ps_s, cor_s,
                )
            })
            .map_err(error_to_py)?;
        Ok((
            vec_to_pyarray2(py, diag.pv, ncol, nlev)?,
            vec_to_pyarray2(py, diag.theta, ncol, nlev)?,
        ))
    }
}

/// Diagnose geopotential `z` [m2 s-2] (or geopotential height `gh` [m] when `return_height=True`)
/// on constant pressure levels with OpenIFS CY49R1 `GPHPRE`/`GPRCP`/`GPGEO`/`CTSTAR`/`PPGEOP`.
#[pyfunction]
#[pyo3(signature = (temperature, ak, bk, ps, orography_geopotential, levels, specific_humidity=None, return_height=false))]
#[allow(clippy::too_many_arguments)]
fn pressure_ppgeop<'py>(
    py: Python<'py>,
    temperature: &Bound<'py, PyAny>,
    ak: &Bound<'py, PyAny>,
    bk: &Bound<'py, PyAny>,
    ps: &Bound<'py, PyAny>,
    orography_geopotential: &Bound<'py, PyAny>,
    levels: &Bound<'py, PyAny>,
    specific_humidity: Option<&Bound<'py, PyAny>>,
    return_height: bool,
) -> PyResult<Bound<'py, PyAny>> {
    let ak_b = extract_1d::<f64>(py, ak, "ak", "float64")?;
    let bk_b = extract_1d::<f64>(py, bk, "bk", "float64")?;
    let ps_b = extract_1d::<f64>(py, ps, "ps", "float64")?;
    let orog_b = extract_1d::<f64>(py, orography_geopotential, "orography_geopotential", "float64")?;
    let lv_b = extract_1d::<f64>(py, levels, "levels", "float64")?;
    let ak_s = ak_b.as_slice();
    let bk_s = bk_b.as_slice();
    let ps_s = ps_b.as_slice();
    let orog_s = orog_b.as_slice();
    let lv_s = lv_b.as_slice();
    let nout = lv_s.len();

    let use_f32 = is_f32_2d(temperature)
        && match specific_humidity {
            Some(obj) if !obj.is_none() => is_f32_2d(obj),
            _ => true,
        };

    if use_f32 {
        let (ncol, nlev, t_b) = extract_2d::<f32>(py, temperature, "temperature", "float32")?;
        let q_b = match specific_humidity {
            Some(obj) if !obj.is_none() => {
                let (qncol, qnlev, qb) = extract_2d::<f32>(py, obj, "specific_humidity", "float32")?;
                check_same_2d((ncol, nlev), (qncol, qnlev), "specific_humidity")?;
                Some(qb)
            }
            _ => None,
        };
        let t_s = t_b.as_slice();
        let q_s = q_b.as_ref().map(Buf2D::as_slice);
        let out = py
            .detach(|| {
                fullpos_vertical::pressure_ppgeop(
                    t_s, q_s, ncol, nlev, ak_s, bk_s, ps_s, orog_s, lv_s, return_height,
                )
            })
            .map_err(error_to_py)?;
        vec_to_pyarray2(py, out, ncol, nout)
    } else {
        let (ncol, nlev, t_b) = extract_2d::<f64>(py, temperature, "temperature", "float64")?;
        let q_b = match specific_humidity {
            Some(obj) if !obj.is_none() => {
                let (qncol, qnlev, qb) = extract_2d::<f64>(py, obj, "specific_humidity", "float64")?;
                check_same_2d((ncol, nlev), (qncol, qnlev), "specific_humidity")?;
                Some(qb)
            }
            _ => None,
        };
        let t_s = t_b.as_slice();
        let q_s = q_b.as_ref().map(Buf2D::as_slice);
        let out = py
            .detach(|| {
                fullpos_vertical::pressure_ppgeop(
                    t_s, q_s, ncol, nlev, ak_s, bk_s, ps_s, orog_s, lv_s, return_height,
                )
            })
            .map_err(error_to_py)?;
        vec_to_pyarray2(py, out, ncol, nout)
    }
}

/// Diagnose geopotential `z` [m2 s-2] (or geopotential height `gh` [m] when `return_height=True`)
/// on per-column target pressures `(ncol, nout)` with OpenIFS CY49R1 `PPGEOP`.
#[pyfunction]
#[pyo3(signature = (temperature, ak, bk, ps, orography_geopotential, targets, specific_humidity=None, return_height=false))]
#[allow(clippy::too_many_arguments)]
fn column_pressure_ppgeop<'py>(
    py: Python<'py>,
    temperature: &Bound<'py, PyAny>,
    ak: &Bound<'py, PyAny>,
    bk: &Bound<'py, PyAny>,
    ps: &Bound<'py, PyAny>,
    orography_geopotential: &Bound<'py, PyAny>,
    targets: &Bound<'py, PyAny>,
    specific_humidity: Option<&Bound<'py, PyAny>>,
    return_height: bool,
) -> PyResult<Bound<'py, PyAny>> {
    let ak_b = extract_1d::<f64>(py, ak, "ak", "float64")?;
    let bk_b = extract_1d::<f64>(py, bk, "bk", "float64")?;
    let ps_b = extract_1d::<f64>(py, ps, "ps", "float64")?;
    let orog_b = extract_1d::<f64>(py, orography_geopotential, "orography_geopotential", "float64")?;
    let (tncol, nout, tgt_b) = extract_2d::<f64>(py, targets, "targets", "float64")?;
    let ak_s = ak_b.as_slice();
    let bk_s = bk_b.as_slice();
    let ps_s = ps_b.as_slice();
    let orog_s = orog_b.as_slice();
    let tgt_s = tgt_b.as_slice();

    let use_f32 = is_f32_2d(temperature)
        && match specific_humidity {
            Some(obj) if !obj.is_none() => is_f32_2d(obj),
            _ => true,
        };

    if use_f32 {
        let (ncol, nlev, t_b) = extract_2d::<f32>(py, temperature, "temperature", "float32")?;
        if tncol != ncol {
            return Err(PyValueError::new_err(format!(
                "targets.shape[0] ({tncol}) must match temperature.shape[0] ({ncol})"
            )));
        }
        let q_b = match specific_humidity {
            Some(obj) if !obj.is_none() => {
                let (qncol, qnlev, qb) = extract_2d::<f32>(py, obj, "specific_humidity", "float32")?;
                check_same_2d((ncol, nlev), (qncol, qnlev), "specific_humidity")?;
                Some(qb)
            }
            _ => None,
        };
        let t_s = t_b.as_slice();
        let q_s = q_b.as_ref().map(Buf2D::as_slice);
        let out = py
            .detach(|| {
                fullpos_vertical::column_pressure_ppgeop(
                    t_s, q_s, ncol, nlev, nout, ak_s, bk_s, ps_s, orog_s, tgt_s, return_height,
                )
            })
            .map_err(error_to_py)?;
        vec_to_pyarray2(py, out, ncol, nout)
    } else {
        let (ncol, nlev, t_b) = extract_2d::<f64>(py, temperature, "temperature", "float64")?;
        if tncol != ncol {
            return Err(PyValueError::new_err(format!(
                "targets.shape[0] ({tncol}) must match temperature.shape[0] ({ncol})"
            )));
        }
        let q_b = match specific_humidity {
            Some(obj) if !obj.is_none() => {
                let (qncol, qnlev, qb) = extract_2d::<f64>(py, obj, "specific_humidity", "float64")?;
                check_same_2d((ncol, nlev), (qncol, qnlev), "specific_humidity")?;
                Some(qb)
            }
            _ => None,
        };
        let t_s = t_b.as_slice();
        let q_s = q_b.as_ref().map(Buf2D::as_slice);
        let out = py
            .detach(|| {
                fullpos_vertical::column_pressure_ppgeop(
                    t_s, q_s, ncol, nlev, nout, ak_s, bk_s, ps_s, orog_s, tgt_s, return_height,
                )
            })
            .map_err(error_to_py)?;
        vec_to_pyarray2(py, out, ncol, nout)
    }
}

/// Diagnose mean sea-level pressure (`msl` / `qnh`) [Pa] via OpenIFS CY49R1 `CTSTAR` + `PPPMER`.
#[pyfunction]
#[pyo3(signature = (ps, orography_geopotential, t_star, t0=None, bottom_level_pressure=None, qnh=false))]
fn diagnose_msl_pressure<'py>(
    py: Python<'py>,
    ps: &Bound<'py, PyAny>,
    orography_geopotential: &Bound<'py, PyAny>,
    t_star: &Bound<'py, PyAny>,
    t0: Option<&Bound<'py, PyAny>>,
    bottom_level_pressure: Option<&Bound<'py, PyAny>>,
    qnh: bool,
) -> PyResult<Bound<'py, PyAny>> {
    let pbot_b = match bottom_level_pressure {
        Some(obj) if !obj.is_none() => {
            Some(extract_1d::<f64>(py, obj, "bottom_level_pressure", "float64")?)
        }
        _ => None,
    };
    let pbot_s = pbot_b.as_ref().map(Buf1D::as_slice);

    let all_f32 = is_f32_1d(ps)
        && is_f32_1d(orography_geopotential)
        && is_f32_1d(t_star)
        && match t0 {
            Some(obj) if !obj.is_none() => is_f32_1d(obj),
            _ => true,
        };

    if all_f32 {
        let ps_b = extract_1d::<f32>(py, ps, "ps", "float32")?;
        let orog_b =
            extract_1d::<f32>(py, orography_geopotential, "orography_geopotential", "float32")?;
        let ts_b = extract_1d::<f32>(py, t_star, "t_star", "float32")?;
        let t0_b = match t0 {
            Some(obj) if !obj.is_none() => Some(extract_1d::<f32>(py, obj, "t0", "float32")?),
            _ => None,
        };
        let ps_s = ps_b.as_slice();
        let orog_s = orog_b.as_slice();
        let ts_s = ts_b.as_slice();
        let t0_s = t0_b.as_ref().map(Buf1D::as_slice);
        let out = py
            .detach(|| fullpos_vertical::diagnose_msl(ps_s, orog_s, ts_s, t0_s, pbot_s, qnh))
            .map_err(error_to_py)?;
        Ok(vec_to_pyarray1(py, out))
    } else {
        let ps_b = extract_1d::<f64>(py, ps, "ps", "float64")?;
        let orog_b =
            extract_1d::<f64>(py, orography_geopotential, "orography_geopotential", "float64")?;
        let ts_b = extract_1d::<f64>(py, t_star, "t_star", "float64")?;
        let t0_b = match t0 {
            Some(obj) if !obj.is_none() => Some(extract_1d::<f64>(py, obj, "t0", "float64")?),
            _ => None,
        };
        let ps_s = ps_b.as_slice();
        let orog_s = orog_b.as_slice();
        let ts_s = ts_b.as_slice();
        let t0_s = t0_b.as_ref().map(Buf1D::as_slice);
        let out = py
            .detach(|| fullpos_vertical::diagnose_msl(ps_s, orog_s, ts_s, t0_s, pbot_s, qnh))
            .map_err(error_to_py)?;
        Ok(vec_to_pyarray1(py, out))
    }
}

/// Diagnose relative humidity `(ncol, nlev)` via OpenIFS CY49R1 `GPRH` (`FOEEWM`/`FOEEWMO`).
///
/// Accepts EITHER `pressure` (1D `(nlev,)` constant pressure levels or 2D `(ncol, nlev)`
/// per-column pressures) OR hybrid `(ak, bk, ps)` (computing full-level pressures on the fly
/// inside cache-resident tiles without allocating a 3D pressure array).
#[pyfunction]
#[pyo3(signature = (temperature, specific_humidity, pressure=None, ak=None, bk=None, ps=None, water_only=false, clip=true, rh_min=0.0, rh_max=1.0))]
#[allow(clippy::too_many_arguments)]
fn diagnose_relative_humidity<'py>(
    py: Python<'py>,
    temperature: &Bound<'py, PyAny>,
    specific_humidity: &Bound<'py, PyAny>,
    pressure: Option<&Bound<'py, PyAny>>,
    ak: Option<&Bound<'py, PyAny>>,
    bk: Option<&Bound<'py, PyAny>>,
    ps: Option<&Bound<'py, PyAny>>,
    water_only: bool,
    clip: bool,
    rh_min: f64,
    rh_max: f64,
) -> PyResult<Bound<'py, PyAny>> {
    let has_pressure = matches!(pressure, Some(obj) if !obj.is_none());
    let has_hybrid = matches!(ak, Some(a) if !a.is_none())
        || matches!(bk, Some(b) if !b.is_none())
        || matches!(ps, Some(p) if !p.is_none());
    if has_pressure == has_hybrid {
        return Err(PyValueError::new_err(
            "diagnose_relative_humidity requires either `pressure` OR hybrid (`ak`, `bk`, `ps`), not both/neither",
        ));
    }

    let use_f32 = is_f32_2d(temperature) && is_f32_2d(specific_humidity);

    if has_hybrid {
        let ak_obj = ak.filter(|o| !o.is_none()).ok_or_else(|| {
            PyValueError::new_err("diagnose_relative_humidity requires ak, bk, and ps together")
        })?;
        let bk_obj = bk.filter(|o| !o.is_none()).ok_or_else(|| {
            PyValueError::new_err("diagnose_relative_humidity requires ak, bk, and ps together")
        })?;
        let ps_obj = ps.filter(|o| !o.is_none()).ok_or_else(|| {
            PyValueError::new_err("diagnose_relative_humidity requires ak, bk, and ps together")
        })?;
        let ak_b = extract_1d::<f64>(py, ak_obj, "ak", "float64")?;
        let bk_b = extract_1d::<f64>(py, bk_obj, "bk", "float64")?;
        let ps_b = extract_1d::<f64>(py, ps_obj, "ps", "float64")?;
        let ak_s = ak_b.as_slice();
        let bk_s = bk_b.as_slice();
        let ps_s = ps_b.as_slice();

        if use_f32 {
            let (ncol, nlev, t_b) = extract_2d::<f32>(py, temperature, "temperature", "float32")?;
            let (qncol, qnlev, q_b) =
                extract_2d::<f32>(py, specific_humidity, "specific_humidity", "float32")?;
            check_same_2d((ncol, nlev), (qncol, qnlev), "specific_humidity")?;
            let t_s = t_b.as_slice();
            let q_s = q_b.as_slice();
            let out = py
                .detach(|| {
                    fullpos_vertical::gprh_hybrid(
                        t_s, q_s, ncol, nlev, ak_s, bk_s, ps_s, water_only, clip, rh_min, rh_max,
                    )
                })
                .map_err(error_to_py)?;
            vec_to_pyarray2(py, out, ncol, nlev)
        } else {
            let (ncol, nlev, t_b) = extract_2d::<f64>(py, temperature, "temperature", "float64")?;
            let (qncol, qnlev, q_b) =
                extract_2d::<f64>(py, specific_humidity, "specific_humidity", "float64")?;
            check_same_2d((ncol, nlev), (qncol, qnlev), "specific_humidity")?;
            let t_s = t_b.as_slice();
            let q_s = q_b.as_slice();
            let out = py
                .detach(|| {
                    fullpos_vertical::gprh_hybrid(
                        t_s, q_s, ncol, nlev, ak_s, bk_s, ps_s, water_only, clip, rh_min, rh_max,
                    )
                })
                .map_err(error_to_py)?;
            vec_to_pyarray2(py, out, ncol, nlev)
        }
    } else {
        let p_obj = pressure.expect("has_pressure checked above");
        let p_ndim = if let Ok(untyped) = p_obj.cast::<PyUntypedArray>() {
            untyped.ndim()
        } else {
            let np = py.import("numpy")?;
            let conv = np.call_method1("asarray", (p_obj,))?;
            conv.cast::<PyUntypedArray>()
                .map_err(|_| PyValueError::new_err("pressure must be a 1D or 2D array"))?
                .ndim()
        };
        if p_ndim != 1 && p_ndim != 2 {
            return Err(PyValueError::new_err(format!(
                "pressure must be a 1D (nlev,) or 2D (ncol, nlev) array, got {p_ndim}D"
            )));
        }

        let p_1d_b;
        let p_2d_b;
        let (p_is_1d, p_2d_shape) = if p_ndim == 1 {
            p_1d_b = Some(extract_1d::<f64>(py, p_obj, "pressure", "float64")?);
            p_2d_b = None;
            (true, None)
        } else {
            let (pncol, pnlev, pb) = extract_2d::<f64>(py, p_obj, "pressure", "float64")?;
            p_1d_b = None;
            p_2d_b = Some(pb);
            (false, Some((pncol, pnlev)))
        };
        let p_s: &[f64] = if p_is_1d {
            p_1d_b.as_ref().unwrap().as_slice()
        } else {
            p_2d_b.as_ref().unwrap().as_slice()
        };

        if use_f32 {
            let (ncol, nlev, t_b) = extract_2d::<f32>(py, temperature, "temperature", "float32")?;
            let (qncol, qnlev, q_b) =
                extract_2d::<f32>(py, specific_humidity, "specific_humidity", "float32")?;
            check_same_2d((ncol, nlev), (qncol, qnlev), "specific_humidity")?;
            if let Some(pshape) = p_2d_shape {
                check_same_2d((ncol, nlev), pshape, "pressure")?;
            }
            let t_s = t_b.as_slice();
            let q_s = q_b.as_slice();
            let out = py
                .detach(|| {
                    fullpos_vertical::gprh(
                        t_s, q_s, p_s, ncol, nlev, p_is_1d, water_only, clip, rh_min, rh_max,
                    )
                })
                .map_err(error_to_py)?;
            vec_to_pyarray2(py, out, ncol, nlev)
        } else {
            let (ncol, nlev, t_b) = extract_2d::<f64>(py, temperature, "temperature", "float64")?;
            let (qncol, qnlev, q_b) =
                extract_2d::<f64>(py, specific_humidity, "specific_humidity", "float64")?;
            check_same_2d((ncol, nlev), (qncol, qnlev), "specific_humidity")?;
            if let Some(pshape) = p_2d_shape {
                check_same_2d((ncol, nlev), pshape, "pressure")?;
            }
            let t_s = t_b.as_slice();
            let q_s = q_b.as_slice();
            let out = py
                .detach(|| {
                    fullpos_vertical::gprh(
                        t_s, q_s, p_s, ncol, nlev, p_is_1d, water_only, clip, rh_min, rh_max,
                    )
                })
                .map_err(error_to_py)?;
            vec_to_pyarray2(py, out, ncol, nlev)
        }
    }
}

/// Register all 22 vertical `_vertical_native` functions onto `fullpos._fullpos_rs`.
pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(pressure_ppq, m)?)?;
    m.add_function(wrap_pyfunction!(pressure_ppt, m)?)?;
    m.add_function(wrap_pyfunction!(pressure_ppuv, m)?)?;
    m.add_function(wrap_pyfunction!(apache_column_pressure_tuvq, m)?)?;
    m.add_function(wrap_pyfunction!(column_pressure_ppq, m)?)?;
    m.add_function(wrap_pyfunction!(column_pressure_ppt, m)?)?;
    m.add_function(wrap_pyfunction!(column_pressure_ppuv, m)?)?;
    m.add_function(wrap_pyfunction!(hybrid_pressure_ppq, m)?)?;
    m.add_function(wrap_pyfunction!(hybrid_pressure_ppt, m)?)?;
    m.add_function(wrap_pyfunction!(hybrid_pressure_ppuv, m)?)?;
    m.add_function(wrap_pyfunction!(eta_pressures, m)?)?;
    m.add_function(wrap_pyfunction!(theta_pressures, m)?)?;
    m.add_function(wrap_pyfunction!(temperature_pressures, m)?)?;
    m.add_function(wrap_pyfunction!(height_above_orography_pressures, m)?)?;
    m.add_function(wrap_pyfunction!(height_above_sea_pressures, m)?)?;
    m.add_function(wrap_pyfunction!(potential_vorticity_pressures, m)?)?;
    m.add_function(wrap_pyfunction!(gprcp_kappa, m)?)?;
    m.add_function(wrap_pyfunction!(diagnose_potential_vorticity, m)?)?;
    m.add_function(wrap_pyfunction!(pressure_ppgeop, m)?)?;
    m.add_function(wrap_pyfunction!(column_pressure_ppgeop, m)?)?;
    m.add_function(wrap_pyfunction!(diagnose_msl_pressure, m)?)?;
    m.add_function(wrap_pyfunction!(diagnose_relative_humidity, m)?)?;
    Ok(())
}
