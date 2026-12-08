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
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::ffi::{
    borrow_1_2_3d as extract_pressures_1_2_3d, borrow_1d as extract_1d,
    borrow_2d_or_3d as extract_values_2d_or_3d, into_pyarray_2d_or_3d as vec_to_pyarray_out,
    is_f32_ndim_range, Buf1D,
};
use crate::{error_to_py, extract_truthy};

#[inline]
fn is_f32_values(py: Python<'_>, obj: &Bound<'_, PyAny>) -> bool {
    is_f32_ndim_range(py, obj, 2, 3)
}

#[inline]
fn is_f32_pressures(py: Python<'_>, obj: &Bound<'_, PyAny>) -> bool {
    is_f32_ndim_range(py, obj, 1, 3)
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
    let val_is_f32 = is_f32_values(py, values);
    let pres_both_f32 = is_f32_pressures(py, p_half_src) && is_f32_pressures(py, p_half_tgt);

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

    if is_f32_values(py, values) {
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

    let val_is_f32 = is_f32_values(py, values);
    let tgt_is_f32 = is_f32_pressures(py, p_half_tgt);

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

    let val_is_f32 = is_f32_values(py, values);
    let src_is_f32 = is_f32_pressures(py, p_half_src);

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
