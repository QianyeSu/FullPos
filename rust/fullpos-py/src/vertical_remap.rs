//! PyO3 bindings for conservative pressure-thickness vertical remapping (`fullpos-vertical`).
//!
//! Exposes four GIL-released (`py.detach`), native `f32`/`f64`, zero-copy entry points
//! supporting both 2D `(ncol, nlev)` and 3D strided `(n_outer, nlev, n_inner)` layouts
//! without Python-side transpose copies:
//! - `vertical_conservative_remap_pressures`
//! - `vertical_conservative_remap_hybrid`
//! - `vertical_conservative_remap_hybrid_to_pressures`
//! - `vertical_conservative_remap_pressures_to_hybrid`

use fullpos_kernels::vertical::{
    conservative_remap_hybrid_to_hybrid_strided, conservative_remap_hybrid_to_pressures_strided,
    conservative_remap_pressures_strided, conservative_remap_pressures_to_hybrid_strided,
    VerticalFloatPair,
};
use fullpos_vertical::{
    ConservativeRemapConfig, ConservativeRemapMethod, OutOfBoundsPolicy, ZeroAllocFloat,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::ffi::{dispatch_f32_f64, extract_opt_1d_f64, FfiFloat};
use crate::vertical_io::{
    extract_1d, extract_pressures_1_2_3d, extract_values_2d_or_3d, is_f32_pressures, is_f32_values,
    vec_to_vertical_pyarray as vec_to_pyarray_out, Buf1D,
};
use crate::{detach_scoped, error_to_py, extract_truthy};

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

fn validate_ak_tgt(ak_t: &[f64]) -> PyResult<usize> {
    if ak_t.len() < 2 {
        return Err(PyValueError::new_err(
            "ak_tgt must contain at least 2 half-level interfaces",
        ));
    }
    Ok(ak_t.len() - 1)
}

fn run_remap_pressures<'py, V: FfiFloat + ZeroAllocFloat + VerticalFloatPair<P>, P: FfiFloat>(
    py: Python<'py>,
    values: &Bound<'py, PyAny>,
    p_half_src: &Bound<'py, PyAny>,
    p_half_tgt: &Bound<'py, PyAny>,
    cfg: ConservativeRemapConfig,
) -> PyResult<Bound<'py, PyAny>> {
    let (is_3d, n_outer, nlev, n_inner, v_b) =
        extract_values_2d_or_3d::<V>(py, values, "values", V::DTYPE_NAME)?;
    let (sd, so, sn, si, s_b) =
        extract_pressures_1_2_3d::<P>(py, p_half_src, "p_half_src", P::DTYPE_NAME)?;
    let (td, to, tn, ti, t_b) =
        extract_pressures_1_2_3d::<P>(py, p_half_tgt, "p_half_tgt", P::DTYPE_NAME)?;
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
    let (t_1d, nout) =
        validate_pressure_layout(td, to, tn, ti, is_3d, n_outer, n_inner, None, "p_half_tgt")?;
    let (v_s, s_s, t_s) = (v_b.as_slice(), s_b.as_slice(), t_b.as_slice());
    let out = detach_scoped(py, || {
        conservative_remap_pressures_strided(
            v_s, n_outer, nlev, n_inner, s_s, s_1d, t_s, nout, t_1d, cfg,
        )
    })
    .map_err(error_to_py)?;
    vec_to_pyarray_out(py, out, is_3d, n_outer, nout, n_inner)
}

#[allow(clippy::too_many_arguments)]
fn run_remap_hybrid<'py, V: FfiFloat + ZeroAllocFloat>(
    py: Python<'py>,
    values: &Bound<'py, PyAny>,
    ak_s: &[f64],
    bk_s: &[f64],
    ps_s: &[f64],
    ak_t: &[f64],
    bk_t: &[f64],
    ps_t: Option<&[f64]>,
    nout: usize,
    cfg: ConservativeRemapConfig,
) -> PyResult<Bound<'py, PyAny>> {
    let (is_3d, n_outer, nlev, n_inner, v_b) =
        extract_values_2d_or_3d::<V>(py, values, "values", V::DTYPE_NAME)?;
    let v_s = v_b.as_slice();
    let out = detach_scoped(py, || {
        conservative_remap_hybrid_to_hybrid_strided(
            v_s, n_outer, nlev, n_inner, ak_s, bk_s, ps_s, ak_t, bk_t, ps_t, cfg,
        )
    })
    .map_err(error_to_py)?;
    vec_to_pyarray_out(py, out, is_3d, n_outer, nout, n_inner)
}

#[allow(clippy::too_many_arguments)]
fn run_remap_hybrid_to_pressures<
    'py,
    V: FfiFloat + ZeroAllocFloat + VerticalFloatPair<P>,
    P: FfiFloat,
>(
    py: Python<'py>,
    values: &Bound<'py, PyAny>,
    ak_s: &[f64],
    bk_s: &[f64],
    ps_s: &[f64],
    p_half_tgt: &Bound<'py, PyAny>,
    cfg: ConservativeRemapConfig,
) -> PyResult<Bound<'py, PyAny>> {
    let (is_3d, n_outer, nlev, n_inner, v_b) =
        extract_values_2d_or_3d::<V>(py, values, "values", V::DTYPE_NAME)?;
    let (td, to, tn, ti, t_b) =
        extract_pressures_1_2_3d::<P>(py, p_half_tgt, "p_half_tgt", P::DTYPE_NAME)?;
    let (t_1d, nout) =
        validate_pressure_layout(td, to, tn, ti, is_3d, n_outer, n_inner, None, "p_half_tgt")?;
    let (v_s, t_s) = (v_b.as_slice(), t_b.as_slice());
    let out = detach_scoped(py, || {
        conservative_remap_hybrid_to_pressures_strided(
            v_s, n_outer, nlev, n_inner, ak_s, bk_s, ps_s, t_s, nout, t_1d, cfg,
        )
    })
    .map_err(error_to_py)?;
    vec_to_pyarray_out(py, out, is_3d, n_outer, nout, n_inner)
}

#[allow(clippy::too_many_arguments)]
fn run_remap_pressures_to_hybrid<
    'py,
    V: FfiFloat + ZeroAllocFloat + VerticalFloatPair<P>,
    P: FfiFloat,
>(
    py: Python<'py>,
    values: &Bound<'py, PyAny>,
    p_half_src: &Bound<'py, PyAny>,
    ak_t: &[f64],
    bk_t: &[f64],
    ps_t: &[f64],
    nout: usize,
    cfg: ConservativeRemapConfig,
) -> PyResult<Bound<'py, PyAny>> {
    let (is_3d, n_outer, nlev, n_inner, v_b) =
        extract_values_2d_or_3d::<V>(py, values, "values", V::DTYPE_NAME)?;
    let (sd, so, sn, si, s_b) =
        extract_pressures_1_2_3d::<P>(py, p_half_src, "p_half_src", P::DTYPE_NAME)?;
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
    let out = detach_scoped(py, || {
        conservative_remap_pressures_to_hybrid_strided(
            v_s, n_outer, nlev, n_inner, s_s, s_1d, ak_t, bk_t, ps_t, cfg,
        )
    })
    .map_err(error_to_py)?;
    vec_to_pyarray_out(py, out, is_3d, n_outer, nout, n_inner)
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
    dispatch_f32_f64!(val_is_f32, |V| {
        dispatch_f32_f64!(pres_both_f32, |P| {
            run_remap_pressures::<V, P>(py, values, p_half_src, p_half_tgt, cfg)
        })
    })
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
    let ps_t_b = extract_opt_1d_f64(py, ps_tgt, "ps_tgt")?;

    let (ak_s, bk_s, ps_s) = (ak_s_b.as_slice(), bk_s_b.as_slice(), ps_s_b.as_slice());
    let (ak_t, bk_t) = (ak_t_b.as_slice(), bk_t_b.as_slice());
    let ps_t = ps_t_b.as_ref().map(Buf1D::as_slice);
    let nout = validate_ak_tgt(ak_t)?;

    dispatch_f32_f64!(
        is_f32_values(py, values),
        run_remap_hybrid,
        (py, values, ak_s, bk_s, ps_s, ak_t, bk_t, ps_t, nout, cfg)
    )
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
    dispatch_f32_f64!(val_is_f32, |V| {
        dispatch_f32_f64!(tgt_is_f32, |P| {
            run_remap_hybrid_to_pressures::<V, P>(py, values, ak_s, bk_s, ps_s, p_half_tgt, cfg)
        })
    })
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
    let nout = validate_ak_tgt(ak_t)?;

    let val_is_f32 = is_f32_values(py, values);
    let src_is_f32 = is_f32_pressures(py, p_half_src);
    dispatch_f32_f64!(val_is_f32, |V| {
        dispatch_f32_f64!(src_is_f32, |P| {
            run_remap_pressures_to_hybrid::<V, P>(
                py, values, p_half_src, ak_t, bk_t, ps_t, nout, cfg,
            )
        })
    })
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
