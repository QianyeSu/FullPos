//! PyO3 bindings for conservative pressure-thickness vertical remapping (`fullpos-vertical`).
//!
//! Exposes four GIL-released (`py.detach`), native `f32`/`f64`, zero-copy entry points
//! supporting both 2D `(ncol, nlev)` and 3D strided `(n_outer, nlev, n_inner)` layouts
//! without Python-side transpose copies:
//! - `vertical_conservative_remap_pressures`
//! - `vertical_conservative_remap_hybrid`
//! - `vertical_conservative_remap_hybrid_to_pressures`
//! - `vertical_conservative_remap_pressures_to_hybrid`

use fullpos_vertical::{
    conservative_remap_hybrid_to_hybrid_strided, conservative_remap_hybrid_to_pressures_strided,
    conservative_remap_pressures_strided, conservative_remap_pressures_to_hybrid_strided,
    ConservativeRemapConfig, ConservativeRemapMethod, OutOfBoundsPolicy,
};
use numpy::ndarray::{Array2, Array3};
use numpy::{
    Element, IntoPyArray, PyArray1, PyArray2, PyArray3, PyArrayMethods, PyReadonlyArray1,
    PyReadonlyArray2, PyReadonlyArray3, PyUntypedArray, PyUntypedArrayMethods,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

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

enum Buf2Or3D<'py, T: Element> {
    Borrowed2(PyReadonlyArray2<'py, T>),
    Borrowed3(PyReadonlyArray3<'py, T>),
    Owned(Vec<T>),
}

impl<T: Element> Buf2Or3D<'_, T> {
    #[inline]
    fn as_slice(&self) -> &[T] {
        match self {
            Self::Borrowed2(ro) => ro
                .as_slice()
                .expect("Buf2Or3D::Borrowed2 is guaranteed C-contiguous"),
            Self::Borrowed3(ro) => ro
                .as_slice()
                .expect("Buf2Or3D::Borrowed3 is guaranteed C-contiguous"),
            Self::Owned(v) => v.as_slice(),
        }
    }
}

enum Buf1Or2Or3D<'py, T: Element> {
    Borrowed1(PyReadonlyArray1<'py, T>),
    Borrowed2(PyReadonlyArray2<'py, T>),
    Borrowed3(PyReadonlyArray3<'py, T>),
    Owned(Vec<T>),
}

impl<T: Element> Buf1Or2Or3D<'_, T> {
    #[inline]
    fn as_slice(&self) -> &[T] {
        match self {
            Self::Borrowed1(ro) => ro
                .as_slice()
                .expect("Buf1Or2Or3D::Borrowed1 is guaranteed contiguous"),
            Self::Borrowed2(ro) => ro
                .as_slice()
                .expect("Buf1Or2Or3D::Borrowed2 is guaranteed C-contiguous"),
            Self::Borrowed3(ro) => ro
                .as_slice()
                .expect("Buf1Or2Or3D::Borrowed3 is guaranteed C-contiguous"),
            Self::Owned(v) => v.as_slice(),
        }
    }
}

#[inline]
fn is_f32_values(obj: &Bound<'_, PyAny>) -> bool {
    obj.cast::<PyArray2<f32>>().is_ok() || obj.cast::<PyArray3<f32>>().is_ok()
}

#[inline]
fn is_f32_pressures(obj: &Bound<'_, PyAny>) -> bool {
    obj.cast::<PyArray1<f32>>().is_ok()
        || obj.cast::<PyArray2<f32>>().is_ok()
        || obj.cast::<PyArray3<f32>>().is_ok()
}

fn copy_2d_row_major<T: Element + Copy>(
    ro: &PyReadonlyArray2<'_, T>,
    rows: usize,
    cols: usize,
) -> Vec<T> {
    let view = ro.as_array();
    let mut v = Vec::with_capacity(rows * cols);
    for r in 0..rows {
        for c in 0..cols {
            v.push(view[[r, c]]);
        }
    }
    v
}

fn copy_3d_row_major<T: Element + Copy>(
    ro: &PyReadonlyArray3<'_, T>,
    d0: usize,
    d1: usize,
    d2: usize,
) -> Vec<T> {
    let view = ro.as_array();
    let mut v = Vec::with_capacity(d0 * d1 * d2);
    for i0 in 0..d0 {
        for i1 in 0..d1 {
            for i2 in 0..d2 {
                v.push(view[[i0, i1, i2]]);
            }
        }
    }
    v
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
        PyValueError::new_err(format!(
            "{name} could not be converted to a 1D {dtype_name} array"
        ))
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

/// Extract 2D `(ncol, nlev)` (returned as `is_3d=false, n_outer=ncol, nlev, n_inner=1`)
/// or 3D `(n_outer, nlev, n_inner)` (`is_3d=true`).
fn extract_values_2d_or_3d<'py, T: Element + Copy>(
    py: Python<'py>,
    obj: &Bound<'py, PyAny>,
    name: &str,
    dtype_name: &str,
) -> PyResult<(bool, usize, usize, usize, Buf2Or3D<'py, T>)> {
    if let Ok(arr) = obj.cast::<PyArray2<T>>() {
        let s = arr.shape();
        let ro = arr.readonly();
        if arr.is_c_contiguous() && ro.as_slice().is_ok() {
            return Ok((false, s[0], s[1], 1, Buf2Or3D::Borrowed2(ro)));
        }
        return Ok((
            false,
            s[0],
            s[1],
            1,
            Buf2Or3D::Owned(copy_2d_row_major(&ro, s[0], s[1])),
        ));
    }
    if let Ok(arr) = obj.cast::<PyArray3<T>>() {
        let s = arr.shape();
        let ro = arr.readonly();
        if arr.is_c_contiguous() && ro.as_slice().is_ok() {
            return Ok((true, s[0], s[1], s[2], Buf2Or3D::Borrowed3(ro)));
        }
        return Ok((
            true,
            s[0],
            s[1],
            s[2],
            Buf2Or3D::Owned(copy_3d_row_major(&ro, s[0], s[1], s[2])),
        ));
    }
    let np = py.import("numpy")?;
    let conv = np.call_method1("ascontiguousarray", (obj, dtype_name))?;
    let untyped = conv.cast::<PyUntypedArray>().map_err(|_| {
        PyValueError::new_err(format!(
            "{name} could not be converted to a 2D or 3D {dtype_name} array"
        ))
    })?;
    match untyped.ndim() {
        2 => {
            let arr = conv.cast::<PyArray2<T>>()?;
            let s = arr.shape();
            let ro = arr.readonly();
            if arr.is_c_contiguous() && ro.as_slice().is_ok() {
                Ok((false, s[0], s[1], 1, Buf2Or3D::Borrowed2(ro)))
            } else {
                Ok((
                    false,
                    s[0],
                    s[1],
                    1,
                    Buf2Or3D::Owned(copy_2d_row_major(&ro, s[0], s[1])),
                ))
            }
        }
        3 => {
            let arr = conv.cast::<PyArray3<T>>()?;
            let s = arr.shape();
            let ro = arr.readonly();
            if arr.is_c_contiguous() && ro.as_slice().is_ok() {
                Ok((true, s[0], s[1], s[2], Buf2Or3D::Borrowed3(ro)))
            } else {
                Ok((
                    true,
                    s[0],
                    s[1],
                    s[2],
                    Buf2Or3D::Owned(copy_3d_row_major(&ro, s[0], s[1], s[2])),
                ))
            }
        }
        ndim => Err(PyValueError::new_err(format!(
            "{name} must be a 2D (ncol, nlev) or 3D (n_outer, nlev, n_inner) array, got {ndim}D"
        ))),
    }
}

/// Extract 1D `(n+1,)`, 2D `(ncol, n+1)`, or 3D `(n_outer, n+1, n_inner)` half-level pressures.
/// Returns `(ndim, d_outer, n_if, d_inner, buf)`.
fn extract_pressures_1_2_3d<'py, T: Element + Copy>(
    py: Python<'py>,
    obj: &Bound<'py, PyAny>,
    name: &str,
    dtype_name: &str,
) -> PyResult<(usize, usize, usize, usize, Buf1Or2Or3D<'py, T>)> {
    if let Ok(arr) = obj.cast::<PyArray1<T>>() {
        let n_if = arr.shape()[0];
        let ro = arr.readonly();
        if arr.is_c_contiguous() && ro.as_slice().is_ok() {
            return Ok((1, 1, n_if, 1, Buf1Or2Or3D::Borrowed1(ro)));
        }
        return Ok((
            1,
            1,
            n_if,
            1,
            Buf1Or2Or3D::Owned(ro.as_array().iter().copied().collect()),
        ));
    }
    if let Ok(arr) = obj.cast::<PyArray2<T>>() {
        let s = arr.shape();
        let ro = arr.readonly();
        if arr.is_c_contiguous() && ro.as_slice().is_ok() {
            return Ok((2, s[0], s[1], 1, Buf1Or2Or3D::Borrowed2(ro)));
        }
        return Ok((
            2,
            s[0],
            s[1],
            1,
            Buf1Or2Or3D::Owned(copy_2d_row_major(&ro, s[0], s[1])),
        ));
    }
    if let Ok(arr) = obj.cast::<PyArray3<T>>() {
        let s = arr.shape();
        let ro = arr.readonly();
        if arr.is_c_contiguous() && ro.as_slice().is_ok() {
            return Ok((3, s[0], s[1], s[2], Buf1Or2Or3D::Borrowed3(ro)));
        }
        return Ok((
            3,
            s[0],
            s[1],
            s[2],
            Buf1Or2Or3D::Owned(copy_3d_row_major(&ro, s[0], s[1], s[2])),
        ));
    }
    let np = py.import("numpy")?;
    let conv = np.call_method1("ascontiguousarray", (obj, dtype_name))?;
    let untyped = conv.cast::<PyUntypedArray>().map_err(|_| {
        PyValueError::new_err(format!(
            "{name} could not be converted to a 1D/2D/3D {dtype_name} array"
        ))
    })?;
    match untyped.ndim() {
        1 => {
            let arr = conv.cast::<PyArray1<T>>()?;
            let n_if = arr.shape()[0];
            let ro = arr.readonly();
            if arr.is_c_contiguous() && ro.as_slice().is_ok() {
                Ok((1, 1, n_if, 1, Buf1Or2Or3D::Borrowed1(ro)))
            } else {
                Ok((
                    1,
                    1,
                    n_if,
                    1,
                    Buf1Or2Or3D::Owned(ro.as_array().iter().copied().collect()),
                ))
            }
        }
        2 => {
            let arr = conv.cast::<PyArray2<T>>()?;
            let s = arr.shape();
            let ro = arr.readonly();
            if arr.is_c_contiguous() && ro.as_slice().is_ok() {
                Ok((2, s[0], s[1], 1, Buf1Or2Or3D::Borrowed2(ro)))
            } else {
                Ok((
                    2,
                    s[0],
                    s[1],
                    1,
                    Buf1Or2Or3D::Owned(copy_2d_row_major(&ro, s[0], s[1])),
                ))
            }
        }
        3 => {
            let arr = conv.cast::<PyArray3<T>>()?;
            let s = arr.shape();
            let ro = arr.readonly();
            if arr.is_c_contiguous() && ro.as_slice().is_ok() {
                Ok((3, s[0], s[1], s[2], Buf1Or2Or3D::Borrowed3(ro)))
            } else {
                Ok((
                    3,
                    s[0],
                    s[1],
                    s[2],
                    Buf1Or2Or3D::Owned(copy_3d_row_major(&ro, s[0], s[1], s[2])),
                ))
            }
        }
        ndim => Err(PyValueError::new_err(format!(
            "{name} must be a 1D, 2D, or 3D half-level pressure array, got {ndim}D"
        ))),
    }
}

fn vec_to_pyarray_out<'py, T: Element>(
    py: Python<'py>,
    data: Vec<T>,
    is_3d: bool,
    n_outer: usize,
    nout: usize,
    n_inner: usize,
) -> PyResult<Bound<'py, PyAny>> {
    if is_3d {
        let arr = Array3::from_shape_vec((n_outer, nout, n_inner), data).map_err(|e| {
            PyValueError::new_err(format!(
                "failed to shape ({n_outer}, {nout}, {n_inner}) array: {e}"
            ))
        })?;
        Ok(arr.into_pyarray(py).into_any())
    } else {
        let arr = Array2::from_shape_vec((n_outer, nout), data).map_err(|e| {
            PyValueError::new_err(format!("failed to shape ({n_outer}, {nout}) array: {e}"))
        })?;
        Ok(arr.into_pyarray(py).into_any())
    }
}

fn parse_config(
    method: &str,
    out_of_bounds: &str,
    positive_definite: bool,
) -> PyResult<ConservativeRemapConfig> {
    let m_norm = method.trim().to_ascii_lowercase();
    let remap_method = match m_norm.as_str() {
        "conservative" | "conservative_1st" | "piecewise_constant" | "first_order" | "1" => {
            ConservativeRemapMethod::PiecewiseConstant
        }
        "conservative_ppm" | "ppm" | "conservative_2nd" | "second_order" | "2" => {
            ConservativeRemapMethod::Ppm
        }
        _ => {
            return Err(PyValueError::new_err(format!(
                "method must be one of 'conservative', 'conservative_ppm', 'ppm', 'piecewise_constant'; got {method:?}"
            )));
        }
    };
    let oob_norm = out_of_bounds.trim().to_ascii_lowercase();
    let oob_policy = match oob_norm.as_str() {
        "renormalize" => OutOfBoundsPolicy::Renormalize,
        "nan" => OutOfBoundsPolicy::Nan,
        "clamp" => OutOfBoundsPolicy::Clamp,
        _ => {
            return Err(PyValueError::new_err(format!(
                "out_of_bounds must be one of 'renormalize', 'nan', 'clamp'; got {out_of_bounds:?}"
            )));
        }
    };
    Ok(ConservativeRemapConfig {
        method: remap_method,
        out_of_bounds: oob_policy,
        positive_definite,
    })
}

#[allow(clippy::too_many_arguments)]
fn validate_pressure_layout(
    p_ndim: usize,
    p_outer: usize,
    p_n_if: usize,
    p_inner: usize,
    val_is_3d: bool,
    val_outer: usize,
    val_inner: usize,
    expected_n_if: Option<usize>,
    name: &str,
) -> PyResult<(bool, usize)> {
    if p_n_if < 2 {
        return Err(PyValueError::new_err(format!(
            "{name} must contain at least 2 half-level interfaces, got {p_n_if}"
        )));
    }
    if let Some(exp) = expected_n_if {
        if p_n_if != exp {
            return Err(PyValueError::new_err(format!(
                "{name} must have {exp} half-level interfaces along the vertical axis, got {p_n_if}"
            )));
        }
    }
    if p_ndim == 1 {
        return Ok((true, p_n_if - 1));
    }
    let expected_ndim = if val_is_3d { 3 } else { 2 };
    if p_ndim != expected_ndim {
        return Err(PyValueError::new_err(format!(
            "{name} must be 1D or {expected_ndim}D matching values, got {p_ndim}D"
        )));
    }
    if p_outer != val_outer || p_inner != val_inner {
        return Err(PyValueError::new_err(format!(
            "{name} non-vertical shape ({p_outer}, {p_inner}) must match values ({val_outer}, {val_inner})"
        )));
    }
    Ok((false, p_n_if - 1))
}

/// Conservatively remap `(ncol, nlev)` or `(n_outer, nlev, n_inner)` profiles between explicit
/// half-level pressure interfaces.
#[pyfunction]
#[pyo3(signature = (
    values,
    p_half_src,
    p_half_tgt,
    method = "conservative_ppm",
    out_of_bounds = "renormalize",
    positive_definite = None,
))]
fn vertical_conservative_remap_pressures<'py>(
    py: Python<'py>,
    values: &Bound<'py, PyAny>,
    p_half_src: &Bound<'py, PyAny>,
    p_half_tgt: &Bound<'py, PyAny>,
    method: &str,
    out_of_bounds: &str,
    positive_definite: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyAny>> {
    let pos_def = extract_truthy(positive_definite, false)?;
    let cfg = parse_config(method, out_of_bounds, pos_def)?;
    let val_is_f32 = is_f32_values(values);
    let pres_both_f32 = is_f32_pressures(p_half_src) && is_f32_pressures(p_half_tgt);

    macro_rules! dispatch {
        ($vt:ty, $vname:expr, $pt:ty, $pname:expr) => {{
            let (is_3d, n_outer, nlev, n_inner, v_b) =
                extract_values_2d_or_3d::<$vt>(py, values, "values", $vname)?;
            let (sd, so, sn, si, s_b) =
                extract_pressures_1_2_3d::<$pt>(py, p_half_src, "p_half_src", $pname)?;
            let (td, to, tn, ti, t_b) =
                extract_pressures_1_2_3d::<$pt>(py, p_half_tgt, "p_half_tgt", $pname)?;
            let (s_1d, _) = validate_pressure_layout(
                sd,
                so,
                sn,
                si,
                is_3d,
                n_outer,
                n_inner,
                Some(nlev + 1),
                "p_half_src",
            )?;
            let (t_1d, nout) = validate_pressure_layout(
                td,
                to,
                tn,
                ti,
                is_3d,
                n_outer,
                n_inner,
                None,
                "p_half_tgt",
            )?;
            let (v_s, s_s, t_s) = (v_b.as_slice(), s_b.as_slice(), t_b.as_slice());
            let out = py
                .detach(|| {
                    conservative_remap_pressures_strided(
                        v_s, n_outer, nlev, n_inner, s_s, s_1d, t_s, nout, t_1d, cfg,
                    )
                })
                .map_err(error_to_py)?;
            vec_to_pyarray_out(py, out, is_3d, n_outer, nout, n_inner)
        }};
    }

    match (val_is_f32, pres_both_f32) {
        (true, true) => dispatch!(f32, "float32", f32, "float32"),
        (true, false) => dispatch!(f32, "float32", f64, "float64"),
        (false, true) => dispatch!(f64, "float64", f32, "float32"),
        (false, false) => dispatch!(f64, "float64", f64, "float64"),
    }
}

/// Conservatively remap hybrid `(ak_src, bk_src, ps_src)` directly to hybrid `(ak_tgt, bk_tgt, ps_tgt)`.
#[pyfunction]
#[pyo3(signature = (
    values,
    ak_src,
    bk_src,
    ps_src,
    ak_tgt,
    bk_tgt,
    ps_tgt = None,
    method = "conservative_ppm",
    out_of_bounds = "renormalize",
    positive_definite = None,
))]
#[allow(clippy::too_many_arguments)]
fn vertical_conservative_remap_hybrid<'py>(
    py: Python<'py>,
    values: &Bound<'py, PyAny>,
    ak_src: &Bound<'py, PyAny>,
    bk_src: &Bound<'py, PyAny>,
    ps_src: &Bound<'py, PyAny>,
    ak_tgt: &Bound<'py, PyAny>,
    bk_tgt: &Bound<'py, PyAny>,
    ps_tgt: Option<&Bound<'py, PyAny>>,
    method: &str,
    out_of_bounds: &str,
    positive_definite: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyAny>> {
    let pos_def = extract_truthy(positive_definite, false)?;
    let cfg = parse_config(method, out_of_bounds, pos_def)?;
    let ak_s_b = extract_1d::<f64>(py, ak_src, "ak_src", "float64")?;
    let bk_s_b = extract_1d::<f64>(py, bk_src, "bk_src", "float64")?;
    let ps_s_b = extract_1d::<f64>(py, ps_src, "ps_src", "float64")?;
    let ak_t_b = extract_1d::<f64>(py, ak_tgt, "ak_tgt", "float64")?;
    let bk_t_b = extract_1d::<f64>(py, bk_tgt, "bk_tgt", "float64")?;
    let ps_t_b = match ps_tgt {
        Some(obj) => Some(extract_1d::<f64>(py, obj, "ps_tgt", "float64")?),
        None => None,
    };

    let (ak_s, bk_s, ps_s) = (ak_s_b.as_slice(), bk_s_b.as_slice(), ps_s_b.as_slice());
    let (ak_t, bk_t) = (ak_t_b.as_slice(), bk_t_b.as_slice());
    let ps_t = ps_t_b.as_ref().map(Buf1D::as_slice);
    if ak_t.len() < 2 {
        return Err(PyValueError::new_err(
            "ak_tgt must contain at least 2 half-level interfaces",
        ));
    }
    let nout = ak_t.len() - 1;

    if is_f32_values(values) {
        let (is_3d, n_outer, nlev, n_inner, v_b) =
            extract_values_2d_or_3d::<f32>(py, values, "values", "float32")?;
        let v_s = v_b.as_slice();
        let out = py
            .detach(|| {
                conservative_remap_hybrid_to_hybrid_strided(
                    v_s, n_outer, nlev, n_inner, ak_s, bk_s, ps_s, ak_t, bk_t, ps_t, cfg,
                )
            })
            .map_err(error_to_py)?;
        vec_to_pyarray_out(py, out, is_3d, n_outer, nout, n_inner)
    } else {
        let (is_3d, n_outer, nlev, n_inner, v_b) =
            extract_values_2d_or_3d::<f64>(py, values, "values", "float64")?;
        let v_s = v_b.as_slice();
        let out = py
            .detach(|| {
                conservative_remap_hybrid_to_hybrid_strided(
                    v_s, n_outer, nlev, n_inner, ak_s, bk_s, ps_s, ak_t, bk_t, ps_t, cfg,
                )
            })
            .map_err(error_to_py)?;
        vec_to_pyarray_out(py, out, is_3d, n_outer, nout, n_inner)
    }
}

/// Conservatively remap hybrid `(ak_src, bk_src, ps_src)` directly to pressure-layer interfaces.
#[pyfunction]
#[pyo3(signature = (
    values,
    ak_src,
    bk_src,
    ps_src,
    p_half_tgt,
    method = "conservative_ppm",
    out_of_bounds = "renormalize",
    positive_definite = None,
))]
#[allow(clippy::too_many_arguments)]
fn vertical_conservative_remap_hybrid_to_pressures<'py>(
    py: Python<'py>,
    values: &Bound<'py, PyAny>,
    ak_src: &Bound<'py, PyAny>,
    bk_src: &Bound<'py, PyAny>,
    ps_src: &Bound<'py, PyAny>,
    p_half_tgt: &Bound<'py, PyAny>,
    method: &str,
    out_of_bounds: &str,
    positive_definite: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyAny>> {
    let pos_def = extract_truthy(positive_definite, false)?;
    let cfg = parse_config(method, out_of_bounds, pos_def)?;
    let ak_s_b = extract_1d::<f64>(py, ak_src, "ak_src", "float64")?;
    let bk_s_b = extract_1d::<f64>(py, bk_src, "bk_src", "float64")?;
    let ps_s_b = extract_1d::<f64>(py, ps_src, "ps_src", "float64")?;
    let (ak_s, bk_s, ps_s) = (ak_s_b.as_slice(), bk_s_b.as_slice(), ps_s_b.as_slice());

    let val_is_f32 = is_f32_values(values);
    let tgt_is_f32 = is_f32_pressures(p_half_tgt);

    macro_rules! dispatch {
        ($vt:ty, $vname:expr, $pt:ty, $pname:expr) => {{
            let (is_3d, n_outer, nlev, n_inner, v_b) =
                extract_values_2d_or_3d::<$vt>(py, values, "values", $vname)?;
            let (td, to, tn, ti, t_b) =
                extract_pressures_1_2_3d::<$pt>(py, p_half_tgt, "p_half_tgt", $pname)?;
            let (t_1d, nout) = validate_pressure_layout(
                td,
                to,
                tn,
                ti,
                is_3d,
                n_outer,
                n_inner,
                None,
                "p_half_tgt",
            )?;
            let (v_s, t_s) = (v_b.as_slice(), t_b.as_slice());
            let out = py
                .detach(|| {
                    conservative_remap_hybrid_to_pressures_strided(
                        v_s, n_outer, nlev, n_inner, ak_s, bk_s, ps_s, t_s, nout, t_1d, cfg,
                    )
                })
                .map_err(error_to_py)?;
            vec_to_pyarray_out(py, out, is_3d, n_outer, nout, n_inner)
        }};
    }

    match (val_is_f32, tgt_is_f32) {
        (true, true) => dispatch!(f32, "float32", f32, "float32"),
        (true, false) => dispatch!(f32, "float32", f64, "float64"),
        (false, true) => dispatch!(f64, "float64", f32, "float32"),
        (false, false) => dispatch!(f64, "float64", f64, "float64"),
    }
}

/// Conservatively remap explicit source pressure-layer interfaces directly to hybrid
/// `(ak_tgt, bk_tgt, ps_tgt)` with zero 3D intermediate pressure buffer.
#[pyfunction]
#[pyo3(signature = (
    values,
    p_half_src,
    ak_tgt,
    bk_tgt,
    ps_tgt,
    method = "conservative_ppm",
    out_of_bounds = "renormalize",
    positive_definite = None,
))]
#[allow(clippy::too_many_arguments)]
fn vertical_conservative_remap_pressures_to_hybrid<'py>(
    py: Python<'py>,
    values: &Bound<'py, PyAny>,
    p_half_src: &Bound<'py, PyAny>,
    ak_tgt: &Bound<'py, PyAny>,
    bk_tgt: &Bound<'py, PyAny>,
    ps_tgt: &Bound<'py, PyAny>,
    method: &str,
    out_of_bounds: &str,
    positive_definite: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyAny>> {
    let pos_def = extract_truthy(positive_definite, false)?;
    let cfg = parse_config(method, out_of_bounds, pos_def)?;
    let ak_t_b = extract_1d::<f64>(py, ak_tgt, "ak_tgt", "float64")?;
    let bk_t_b = extract_1d::<f64>(py, bk_tgt, "bk_tgt", "float64")?;
    let ps_t_b = extract_1d::<f64>(py, ps_tgt, "ps_tgt", "float64")?;
    let (ak_t, bk_t, ps_t) = (ak_t_b.as_slice(), bk_t_b.as_slice(), ps_t_b.as_slice());
    if ak_t.len() < 2 {
        return Err(PyValueError::new_err(
            "ak_tgt must contain at least 2 half-level interfaces",
        ));
    }
    let nout = ak_t.len() - 1;

    let val_is_f32 = is_f32_values(values);
    let src_is_f32 = is_f32_pressures(p_half_src);

    macro_rules! dispatch {
        ($vt:ty, $vname:expr, $pt:ty, $pname:expr) => {{
            let (is_3d, n_outer, nlev, n_inner, v_b) =
                extract_values_2d_or_3d::<$vt>(py, values, "values", $vname)?;
            let (sd, so, sn, si, s_b) =
                extract_pressures_1_2_3d::<$pt>(py, p_half_src, "p_half_src", $pname)?;
            let (s_1d, _) = validate_pressure_layout(
                sd,
                so,
                sn,
                si,
                is_3d,
                n_outer,
                n_inner,
                Some(nlev + 1),
                "p_half_src",
            )?;
            let (v_s, s_s) = (v_b.as_slice(), s_b.as_slice());
            let out = py
                .detach(|| {
                    conservative_remap_pressures_to_hybrid_strided(
                        v_s, n_outer, nlev, n_inner, s_s, s_1d, ak_t, bk_t, ps_t, cfg,
                    )
                })
                .map_err(error_to_py)?;
            vec_to_pyarray_out(py, out, is_3d, n_outer, nout, n_inner)
        }};
    }

    match (val_is_f32, src_is_f32) {
        (true, true) => dispatch!(f32, "float32", f32, "float32"),
        (true, false) => dispatch!(f32, "float32", f64, "float64"),
        (false, true) => dispatch!(f64, "float64", f32, "float32"),
        (false, false) => dispatch!(f64, "float64", f64, "float64"),
    }
}

/// Register conservative vertical remapping bindings on `fullpos._fullpos_rs`.
pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(vertical_conservative_remap_pressures, m)?)?;
    m.add_function(wrap_pyfunction!(vertical_conservative_remap_hybrid, m)?)?;
    m.add_function(wrap_pyfunction!(
        vertical_conservative_remap_hybrid_to_pressures,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        vertical_conservative_remap_pressures_to_hybrid,
        m
    )?)?;
    Ok(())
}
