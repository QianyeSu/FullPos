//! PyO3 bindings for all vertical `_vertical_native` functions.
//!
//! Signatures match the legacy C extension and `src/fullpos/_vertical/*.py` 1:1
//! (with optional `specific_humidity=None` added to `theta_pressures` for
//! CY49R1 moist-air potential temperature).
//!
//! Performance & memory invariants:
//! - Zero-copy input borrow for C-contiguous NumPy arrays via `crate::ffi`.
//! - Native `f32` fast-path preserving `float32` outputs without full-grid `f64` copies.
//! - Zero-copy output transfer via `crate::ffi::into_*`.
//! - Python GIL released (`detach_scoped`) across all Rayon-tiled vertical kernels.

use pyo3::prelude::*;
use pyo3::types::PyBool;

use crate::constants::extract_constants;
use crate::ffi::{
    borrow_1d, borrow_1d_or_2d, borrow_2d_c, borrow_float_1d, borrow_float_2d_c,
    borrow_float_2d_c_checked, borrow_float_nd_c, borrow_opt_2d_c_checked,
    borrow_opt_float_2d_c_checked, check_shape_2d, extract_mapping_items, extract_opt_f64,
    into_c_pyarray2, into_pyarray1, into_pyarray_float_1d, into_pyarray_float_2d,
    into_pyarray_float_dyn, is_auto_str, is_f32_ndarray, is_f32_ndim, unknown_key_err, value_err,
    Buf1D, Buf1Or2D, Buf2D, FloatBuf1D, FloatBuf2D, FloatSlice, OwnedFloatVec,
};
use crate::{detach_scoped, error_to_py, extract_truthy};

// ===========================================================================
// Out-of-line Validation & Marshaling Helpers
// ===========================================================================

#[inline(never)]
fn extract_hybrid_4<'py>(
    py: Python<'py>,
    ak: &Bound<'py, PyAny>,
    bk: &Bound<'py, PyAny>,
    ps: &Bound<'py, PyAny>,
    fourth: &Bound<'py, PyAny>,
    fourth_name: &str,
) -> PyResult<(
    Buf1D<'py, f64>,
    Buf1D<'py, f64>,
    Buf1D<'py, f64>,
    Buf1D<'py, f64>,
)> {
    Ok((
        borrow_1d::<f64>(py, ak, "ak", "float64")?,
        borrow_1d::<f64>(py, bk, "bk", "float64")?,
        borrow_1d::<f64>(py, ps, "ps", "float64")?,
        borrow_1d::<f64>(py, fourth, fourth_name, "float64")?,
    ))
}

#[inline(never)]
fn extract_column_targets<'py>(
    py: Python<'py>,
    ak: &Bound<'py, PyAny>,
    bk: &Bound<'py, PyAny>,
    ps: &Bound<'py, PyAny>,
    targets: &Bound<'py, PyAny>,
) -> PyResult<(
    Buf1D<'py, f64>,
    Buf1D<'py, f64>,
    Buf1D<'py, f64>,
    Buf2D<'py, f64>,
)> {
    Ok((
        borrow_1d::<f64>(py, ak, "ak", "float64")?,
        borrow_1d::<f64>(py, bk, "bk", "float64")?,
        borrow_1d::<f64>(py, ps, "ps", "float64")?,
        borrow_2d_c::<f64>(py, targets, "targets", "float64")?,
    ))
}

#[inline(never)]
fn extract_opt_1d_f64<'py>(
    py: Python<'py>,
    obj: Option<&Bound<'py, PyAny>>,
    name: &str,
) -> PyResult<Option<Buf1D<'py, f64>>> {
    match obj.filter(|o| !o.is_none()) {
        Some(o) => Ok(Some(borrow_1d::<f64>(py, o, name, "float64")?)),
        None => Ok(None),
    }
}

#[inline(never)]
fn extract_opt_float_1d<'py>(
    py: Python<'py>,
    obj: Option<&Bound<'py, PyAny>>,
    name: &str,
    use_f32: bool,
) -> PyResult<Option<FloatBuf1D<'py>>> {
    match obj.filter(|o| !o.is_none()) {
        Some(o) => Ok(Some(borrow_float_1d(py, o, name, use_f32)?)),
        None => Ok(None),
    }
}

#[inline(never)]
fn extract_hybrid_args<'py>(
    py: Python<'py>,
    ak: Option<&Bound<'py, PyAny>>,
    bk: Option<&Bound<'py, PyAny>>,
    ps: Option<&Bound<'py, PyAny>>,
    fn_name: &str,
) -> PyResult<(Buf1D<'py, f64>, Buf1D<'py, f64>, Buf1D<'py, f64>)> {
    let ak_obj = ak
        .filter(|o| !o.is_none())
        .ok_or_else(|| value_err(format!("{fn_name} requires ak, bk, and ps together")))?;
    let bk_obj = bk
        .filter(|o| !o.is_none())
        .ok_or_else(|| value_err(format!("{fn_name} requires ak, bk, and ps together")))?;
    let ps_obj = ps
        .filter(|o| !o.is_none())
        .ok_or_else(|| value_err(format!("{fn_name} requires ak, bk, and ps together")))?;
    Ok((
        borrow_1d::<f64>(py, ak_obj, "ak", "float64")?,
        borrow_1d::<f64>(py, bk_obj, "bk", "float64")?,
        borrow_1d::<f64>(py, ps_obj, "ps", "float64")?,
    ))
}

#[inline(never)]
fn check_targets_ncol(tncol: usize, ncol: usize, field_name: &str) -> PyResult<()> {
    if tncol != ncol {
        return Err(value_err(format!(
            "targets.shape[0] ({tncol}) must match {field_name}.shape[0] ({ncol})"
        )));
    }
    Ok(())
}

#[inline(never)]
fn require_target_hybrid_nout(tak: &[f64]) -> PyResult<usize> {
    if tak.len() < 2 {
        return Err(value_err(
            "target hybrid coefficients must contain at least two half levels".to_owned(),
        ));
    }
    Ok(tak.len() - 1)
}

#[inline(never)]
fn check_pressure_1d_or_2d(
    p_is_1d: bool,
    d0: usize,
    d1: usize,
    ncol: usize,
    nlev: usize,
) -> PyResult<()> {
    if p_is_1d {
        if d0 != nlev {
            return Err(value_err(format!(
                "1D pressure length ({d0}) must match nlev ({nlev})"
            )));
        }
        Ok(())
    } else {
        check_shape_2d((ncol, nlev), (d0, d1), "pressure")
    }
}

#[inline(never)]
fn extract_pressure_1d_or_2d<'py>(
    py: Python<'py>,
    obj: &Bound<'py, PyAny>,
) -> PyResult<(bool, usize, usize, Buf1Or2D<'py, f64>)> {
    let (is_2d, d0, d1, buf) = borrow_1d_or_2d::<f64>(py, obj, "pressure", "float64")?;
    Ok((!is_2d, d0, d1, buf))
}

#[inline(never)]
fn extract_validated_pressure_1d_or_2d<'py>(
    py: Python<'py>,
    pressure: &Bound<'py, PyAny>,
    ncol: usize,
    nlev: usize,
) -> PyResult<(bool, Buf1Or2D<'py, f64>)> {
    let (p_is_1d, d0, d1, buf) = extract_pressure_1d_or_2d(py, pressure)?;
    check_pressure_1d_or_2d(p_is_1d, d0, d1, ncol, nlev)?;
    Ok((p_is_1d, buf))
}

#[inline(never)]
fn check_pressure_or_hybrid_flag(
    pressure: Option<&Bound<'_, PyAny>>,
    ak: Option<&Bound<'_, PyAny>>,
    bk: Option<&Bound<'_, PyAny>>,
    ps: Option<&Bound<'_, PyAny>>,
    fn_name: &str,
) -> PyResult<bool> {
    let has_pressure = matches!(pressure, Some(o) if !o.is_none());
    let has_hybrid = matches!(ak, Some(a) if !a.is_none())
        || matches!(bk, Some(b) if !b.is_none())
        || matches!(ps, Some(p) if !p.is_none());
    if has_pressure == has_hybrid {
        return Err(value_err(format!(
            "{fn_name} requires either `pressure` OR hybrid (`ak`, `bk`, `ps`), not both/neither"
        )));
    }
    Ok(has_hybrid)
}

#[inline]
fn is_f32_opt_ndim(py: Python<'_>, obj: Option<&Bound<'_, PyAny>>, ndim: usize) -> bool {
    obj.filter(|o| !o.is_none())
        .is_none_or(|o| is_f32_ndim(py, o, ndim))
}

#[inline]
fn opt_1d_f32<'a>(buf: &'a Option<FloatBuf1D<'_>>) -> Option<&'a [f32]> {
    buf.as_ref().map(|b| b.as_slice().as_f32())
}

#[inline]
fn opt_1d_f64<'a>(buf: &'a Option<FloatBuf1D<'_>>) -> Option<&'a [f64]> {
    buf.as_ref().map(|b| b.as_slice().as_f64())
}

#[inline]
fn opt_2d_f32<'a>(buf: &'a Option<FloatBuf2D<'_>>) -> Option<&'a [f32]> {
    buf.as_ref().map(|b| b.as_slice().as_f32())
}

#[inline]
fn opt_2d_f64<'a>(buf: &'a Option<FloatBuf2D<'_>>) -> Option<&'a [f64]> {
    buf.as_ref().map(|b| b.as_slice().as_f64())
}

#[inline(never)]
fn pack_float_pair<'py>(
    py: Python<'py>,
    pair: (OwnedFloatVec, OwnedFloatVec),
    nrows: usize,
    ncols: usize,
) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>)> {
    Ok((
        into_pyarray_float_2d(py, pair.0, nrows, ncols)?,
        into_pyarray_float_2d(py, pair.1, nrows, ncols)?,
    ))
}

#[inline(never)]
fn pack_srh_triple<'py>(
    py: Python<'py>,
    triple: (OwnedFloatVec, OwnedFloatVec, OwnedFloatVec),
) -> (Bound<'py, PyAny>, Bound<'py, PyAny>, Bound<'py, PyAny>) {
    (
        into_pyarray_float_1d(py, triple.0),
        into_pyarray_float_1d(py, triple.1),
        into_pyarray_float_1d(py, triple.2),
    )
}

#[allow(clippy::type_complexity)]
#[inline(never)]
fn pack_tropopause_tuple<'py>(
    py: Python<'py>,
    level_index: Vec<i32>,
    pressure: OwnedFloatVec,
    temperature: OwnedFloatVec,
    geopotential: Option<OwnedFloatVec>,
) -> (
    Bound<'py, PyAny>,
    Bound<'py, PyAny>,
    Bound<'py, PyAny>,
    Option<Bound<'py, PyAny>>,
) {
    (
        into_pyarray1(py, level_index),
        into_pyarray_float_1d(py, pressure),
        into_pyarray_float_1d(py, temperature),
        geopotential.map(|g| into_pyarray_float_1d(py, g)),
    )
}

#[allow(clippy::too_many_arguments, clippy::type_complexity)]
#[inline(never)]
fn pack_cape_tuple<'py>(
    py: Python<'py>,
    cape: OwnedFloatVec,
    cin: OwnedFloatVec,
    lcl_level: Vec<i32>,
    lfc_level: Vec<i32>,
    el_level: Vec<i32>,
    lcl_pressure: OwnedFloatVec,
    lfc_pressure: OwnedFloatVec,
    el_pressure: OwnedFloatVec,
    tcvs: OwnedFloatVec,
    mlcape: OwnedFloatVec,
) -> (
    Bound<'py, PyAny>,
    Bound<'py, PyAny>,
    Bound<'py, PyAny>,
    Bound<'py, PyAny>,
    Bound<'py, PyAny>,
    Bound<'py, PyAny>,
    Bound<'py, PyAny>,
    Bound<'py, PyAny>,
    Bound<'py, PyAny>,
    Bound<'py, PyAny>,
) {
    (
        into_pyarray_float_1d(py, cape),
        into_pyarray_float_1d(py, cin),
        into_pyarray1(py, lcl_level),
        into_pyarray1(py, lfc_level),
        into_pyarray1(py, el_level),
        into_pyarray_float_1d(py, lcl_pressure),
        into_pyarray_float_1d(py, lfc_pressure),
        into_pyarray_float_1d(py, el_pressure),
        into_pyarray_float_1d(py, tcvs),
        into_pyarray_float_1d(py, mlcape),
    )
}

macro_rules! dispatch_float_vec {
    ($py:expr, $slice:expr, |$s:ident| $kernel:expr) => {
        match $slice {
            FloatSlice::F32($s) => {
                OwnedFloatVec::F32(detach_scoped($py, || $kernel).map_err(error_to_py)?)
            }
            FloatSlice::F64($s) => {
                OwnedFloatVec::F64(detach_scoped($py, || $kernel).map_err(error_to_py)?)
            }
        }
    };
}

macro_rules! dispatch_float_2vec {
    ($py:expr, $s1:expr, $s2:expr, |$a:ident, $b:ident| $kernel:expr) => {
        match ($s1, $s2) {
            (FloatSlice::F32($a), FloatSlice::F32($b)) => {
                OwnedFloatVec::F32(detach_scoped($py, || $kernel).map_err(error_to_py)?)
            }
            (FloatSlice::F64($a), FloatSlice::F64($b)) => {
                OwnedFloatVec::F64(detach_scoped($py, || $kernel).map_err(error_to_py)?)
            }
            _ => unreachable!("mismatched float buffer precision"),
        }
    };
}

macro_rules! dispatch_float_2pair {
    ($py:expr, $s1:expr, $s2:expr, |$a:ident, $b:ident| $kernel:expr) => {
        match ($s1, $s2) {
            (FloatSlice::F32($a), FloatSlice::F32($b)) => {
                let (o1, o2) = detach_scoped($py, || $kernel).map_err(error_to_py)?;
                (OwnedFloatVec::F32(o1), OwnedFloatVec::F32(o2))
            }
            (FloatSlice::F64($a), FloatSlice::F64($b)) => {
                let (o1, o2) = detach_scoped($py, || $kernel).map_err(error_to_py)?;
                (OwnedFloatVec::F64(o1), OwnedFloatVec::F64(o2))
            }
            _ => unreachable!("mismatched float buffer precision"),
        }
    };
}

macro_rules! dispatch_trop_result {
    ($py:expr, $use_f32:expr, $t_b:expr, $q_b:expr, |$t_s:ident, $q_s:ident| $kernel:expr) => {
        if $use_f32 {
            let $t_s = $t_b.as_slice().as_f32();
            let $q_s = opt_2d_f32(&$q_b);
            let r = detach_scoped($py, || $kernel).map_err(error_to_py)?;
            (
                r.level_index,
                OwnedFloatVec::F32(r.pressure),
                OwnedFloatVec::F32(r.temperature),
                r.geopotential.map(OwnedFloatVec::F32),
            )
        } else {
            let $t_s = $t_b.as_slice().as_f64();
            let $q_s = opt_2d_f64(&$q_b);
            let r = detach_scoped($py, || $kernel).map_err(error_to_py)?;
            (
                r.level_index,
                OwnedFloatVec::F64(r.pressure),
                OwnedFloatVec::F64(r.temperature),
                r.geopotential.map(OwnedFloatVec::F64),
            )
        }
    };
}

macro_rules! dispatch_cape_result {
    ($py:expr, $use_f32:expr, $t_b:expr, $q_b:expr, |$t_s:ident, $q_s:ident| $kernel:expr) => {
        if $use_f32 {
            let $t_s = $t_b.as_slice().as_f32();
            let $q_s = $q_b.as_slice().as_f32();
            let r = detach_scoped($py, || $kernel).map_err(error_to_py)?;
            pack_cape_tuple(
                $py,
                OwnedFloatVec::F32(r.cape),
                OwnedFloatVec::F32(r.cin),
                r.lcl_level,
                r.lfc_level,
                r.el_level,
                OwnedFloatVec::F32(r.lcl_pressure),
                OwnedFloatVec::F32(r.lfc_pressure),
                OwnedFloatVec::F32(r.el_pressure),
                OwnedFloatVec::F32(r.tcvs),
                OwnedFloatVec::F32(r.mlcape),
            )
        } else {
            let $t_s = $t_b.as_slice().as_f64();
            let $q_s = $q_b.as_slice().as_f64();
            let r = detach_scoped($py, || $kernel).map_err(error_to_py)?;
            pack_cape_tuple(
                $py,
                OwnedFloatVec::F64(r.cape),
                OwnedFloatVec::F64(r.cin),
                r.lcl_level,
                r.lfc_level,
                r.el_level,
                OwnedFloatVec::F64(r.lcl_pressure),
                OwnedFloatVec::F64(r.lfc_pressure),
                OwnedFloatVec::F64(r.el_pressure),
                OwnedFloatVec::F64(r.tcvs),
                OwnedFloatVec::F64(r.mlcape),
            )
        }
    };
}

// ===========================================================================
// Standard Vertical Interpolation Functions
// ===========================================================================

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
    let (ak_b, bk_b, ps_b, lv_b) = extract_hybrid_4(py, ak, bk, ps, levels, "levels")?;
    let (ak_s, bk_s, ps_s, lv_s) = (
        ak_b.as_slice(),
        bk_b.as_slice(),
        ps_b.as_slice(),
        lv_b.as_slice(),
    );
    let nout = lv_s.len();
    let v_b = borrow_float_2d_c(py, values, "values", is_f32_ndim(py, values, 2))?;
    let (ncol, nlev) = v_b.shape();
    let out = dispatch_float_vec!(py, v_b.as_slice(), |v_s| {
        fullpos_vertical::pressure_ppq(v_s, ncol, nlev, ak_s, bk_s, ps_s, lv_s)
    });
    into_pyarray_float_2d(py, out, ncol, nout)
}

/// Interpolate temperature `(ncol, nlev)` to constant pressure levels with OpenIFS `PPT`.
#[pyfunction]
#[pyo3(signature = (values, ak, bk, ps, levels, constants=None))]
#[allow(clippy::too_many_arguments)]
fn pressure_ppt<'py>(
    py: Python<'py>,
    values: &Bound<'py, PyAny>,
    ak: &Bound<'py, PyAny>,
    bk: &Bound<'py, PyAny>,
    ps: &Bound<'py, PyAny>,
    levels: &Bound<'py, PyAny>,
    constants: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyAny>> {
    let tc_opt = extract_constants(py, constants)?;
    let (ak_b, bk_b, ps_b, lv_b) = extract_hybrid_4(py, ak, bk, ps, levels, "levels")?;
    let (ak_s, bk_s, ps_s, lv_s) = (
        ak_b.as_slice(),
        bk_b.as_slice(),
        ps_b.as_slice(),
        lv_b.as_slice(),
    );
    let nout = lv_s.len();
    let v_b = borrow_float_2d_c(py, values, "values", is_f32_ndim(py, values, 2))?;
    let (ncol, nlev) = v_b.shape();
    let out = dispatch_float_vec!(py, v_b.as_slice(), |v_s| match tc_opt.as_ref() {
        Some(tc) => {
            fullpos_vertical::pressure_ppt_with_constants(
                v_s, ncol, nlev, ak_s, bk_s, ps_s, lv_s, tc,
            )
        }
        None => fullpos_vertical::pressure_ppt(v_s, ncol, nlev, ak_s, bk_s, ps_s, lv_s),
    });
    into_pyarray_float_2d(py, out, ncol, nout)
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
    let (ak_b, bk_b, ps_b, lv_b) = extract_hybrid_4(py, ak, bk, ps, levels, "levels")?;
    let (ak_s, bk_s, ps_s, lv_s) = (
        ak_b.as_slice(),
        bk_b.as_slice(),
        ps_b.as_slice(),
        lv_b.as_slice(),
    );
    let nout = lv_s.len();
    let use_f32 = is_f32_ndim(py, u, 2) && is_f32_ndim(py, v, 2);
    let u_b = borrow_float_2d_c(py, u, "u", use_f32)?;
    let (ncol, nlev) = u_b.shape();
    let v_b = borrow_float_2d_c_checked(py, v, "v", (ncol, nlev), use_f32)?;
    let pair = dispatch_float_2pair!(py, u_b.as_slice(), v_b.as_slice(), |u_s, v_s| {
        fullpos_vertical::pressure_ppuv(u_s, v_s, ncol, nlev, ak_s, bk_s, ps_s, lv_s)
    });
    pack_float_pair(py, pair, ncol, nout)
}

/// Interpolate `(T, U, V, Q)` to per-column target pressures with OpenIFS CY49R1 `APACHE`.
///
/// Mirrors `legacy/src/_vertical_native.c`: the 9th positional argument may be either
/// `target_ps` (1D array or `None`) or a `bool` shortcut for `enable_lescale`.
#[pyfunction]
#[pyo3(signature = (t, u, v, q, ak, bk, ps, targets, target_ps=None, enable_lescale=None, constants=None))]
#[allow(clippy::too_many_arguments)]
fn apache_pressure_interpolate<'py>(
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
    constants: Option<&Bound<'py, PyAny>>,
) -> PyResult<(
    Bound<'py, PyAny>,
    Bound<'py, PyAny>,
    Bound<'py, PyAny>,
    Bound<'py, PyAny>,
)> {
    let tc_opt = extract_constants(py, constants)?;
    let (effective_target_ps_obj, effective_lescale) = match target_ps {
        Some(obj) if obj.is_instance_of::<PyBool>() && enable_lescale.is_none() => {
            (None, obj.is_truthy()?)
        }
        Some(obj) if obj.is_none() => (None, extract_truthy(enable_lescale, false)?),
        other => (other, extract_truthy(enable_lescale, false)?),
    };

    let (ak_b, bk_b, ps_b, tgt_b) = extract_column_targets(py, ak, bk, ps, targets)?;
    let tps_b = extract_opt_1d_f64(py, effective_target_ps_obj, "target_surface_pressure")?;
    let (tncol, nout) = tgt_b.shape();
    let (ak_s, bk_s, ps_s, tgt_s) = (
        ak_b.as_slice(),
        bk_b.as_slice(),
        ps_b.as_slice(),
        tgt_b.as_slice(),
    );
    let tps_s = tps_b.as_ref().map(Buf1D::as_slice);

    let use_f32 = is_f32_ndim(py, t, 2)
        && is_f32_ndim(py, u, 2)
        && is_f32_ndim(py, v, 2)
        && is_f32_ndim(py, q, 2);
    let t_b = borrow_float_2d_c(py, t, "t", use_f32)?;
    let (ncol, nlev) = t_b.shape();
    let u_b = borrow_float_2d_c_checked(py, u, "u", (ncol, nlev), use_f32)?;
    let v_b = borrow_float_2d_c_checked(py, v, "v", (ncol, nlev), use_f32)?;
    let q_b = borrow_float_2d_c_checked(py, q, "q", (ncol, nlev), use_f32)?;
    check_targets_ncol(tncol, ncol, "t")?;

    let (to, uo, vo, qo) = if use_f32 {
        let (t_s, u_s, v_s, q_s) = (
            t_b.as_slice().as_f32(),
            u_b.as_slice().as_f32(),
            v_b.as_slice().as_f32(),
            q_b.as_slice().as_f32(),
        );
        let res = detach_scoped(py, || match tc_opt.as_ref() {
            Some(tc) => fullpos_vertical::apache_pressure_interpolate_with_constants(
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
                tc,
            ),
            None => fullpos_vertical::apache_pressure_interpolate(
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
            ),
        })
        .map_err(error_to_py)?;
        (
            OwnedFloatVec::F32(res.temperature),
            OwnedFloatVec::F32(res.u),
            OwnedFloatVec::F32(res.v),
            OwnedFloatVec::F32(res.q),
        )
    } else {
        let (t_s, u_s, v_s, q_s) = (
            t_b.as_slice().as_f64(),
            u_b.as_slice().as_f64(),
            v_b.as_slice().as_f64(),
            q_b.as_slice().as_f64(),
        );
        let res = detach_scoped(py, || match tc_opt.as_ref() {
            Some(tc) => fullpos_vertical::apache_pressure_interpolate_with_constants(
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
                tc,
            ),
            None => fullpos_vertical::apache_pressure_interpolate(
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
            ),
        })
        .map_err(error_to_py)?;
        (
            OwnedFloatVec::F64(res.temperature),
            OwnedFloatVec::F64(res.u),
            OwnedFloatVec::F64(res.v),
            OwnedFloatVec::F64(res.q),
        )
    };
    Ok((
        into_pyarray_float_2d(py, to, ncol, nout)?,
        into_pyarray_float_2d(py, uo, ncol, nout)?,
        into_pyarray_float_2d(py, vo, ncol, nout)?,
        into_pyarray_float_2d(py, qo, ncol, nout)?,
    ))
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
    let (ak_b, bk_b, ps_b, tgt_b) = extract_column_targets(py, ak, bk, ps, targets)?;
    let (tncol, nout) = tgt_b.shape();
    let (ak_s, bk_s, ps_s, tgt_s) = (
        ak_b.as_slice(),
        bk_b.as_slice(),
        ps_b.as_slice(),
        tgt_b.as_slice(),
    );
    let v_b = borrow_float_2d_c(py, values, "values", is_f32_ndim(py, values, 2))?;
    let (ncol, nlev) = v_b.shape();
    check_targets_ncol(tncol, ncol, "values")?;
    let out = dispatch_float_vec!(py, v_b.as_slice(), |v_s| {
        fullpos_vertical::column_pressure_ppq(v_s, ncol, nlev, nout, ak_s, bk_s, ps_s, tgt_s)
    });
    into_pyarray_float_2d(py, out, ncol, nout)
}

/// Interpolate temperature `(ncol, nlev)` to per-column target pressures with OpenIFS `PPT`.
#[pyfunction]
#[pyo3(signature = (values, ak, bk, ps, targets, constants=None))]
#[allow(clippy::too_many_arguments)]
fn column_pressure_ppt<'py>(
    py: Python<'py>,
    values: &Bound<'py, PyAny>,
    ak: &Bound<'py, PyAny>,
    bk: &Bound<'py, PyAny>,
    ps: &Bound<'py, PyAny>,
    targets: &Bound<'py, PyAny>,
    constants: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyAny>> {
    let tc_opt = extract_constants(py, constants)?;
    let (ak_b, bk_b, ps_b, tgt_b) = extract_column_targets(py, ak, bk, ps, targets)?;
    let (tncol, nout) = tgt_b.shape();
    let (ak_s, bk_s, ps_s, tgt_s) = (
        ak_b.as_slice(),
        bk_b.as_slice(),
        ps_b.as_slice(),
        tgt_b.as_slice(),
    );
    let v_b = borrow_float_2d_c(py, values, "values", is_f32_ndim(py, values, 2))?;
    let (ncol, nlev) = v_b.shape();
    check_targets_ncol(tncol, ncol, "values")?;
    let out = dispatch_float_vec!(py, v_b.as_slice(), |v_s| match tc_opt.as_ref() {
        Some(tc) => fullpos_vertical::column_pressure_ppt_with_constants(
            v_s, ncol, nlev, nout, ak_s, bk_s, ps_s, tgt_s, tc,
        ),
        None =>
            fullpos_vertical::column_pressure_ppt(v_s, ncol, nlev, nout, ak_s, bk_s, ps_s, tgt_s,),
    });
    into_pyarray_float_2d(py, out, ncol, nout)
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
    let (ak_b, bk_b, ps_b, tgt_b) = extract_column_targets(py, ak, bk, ps, targets)?;
    let (tncol, nout) = tgt_b.shape();
    let (ak_s, bk_s, ps_s, tgt_s) = (
        ak_b.as_slice(),
        bk_b.as_slice(),
        ps_b.as_slice(),
        tgt_b.as_slice(),
    );
    let use_f32 = is_f32_ndim(py, u, 2) && is_f32_ndim(py, v, 2);
    let u_b = borrow_float_2d_c(py, u, "u", use_f32)?;
    let (ncol, nlev) = u_b.shape();
    let v_b = borrow_float_2d_c_checked(py, v, "v", (ncol, nlev), use_f32)?;
    check_targets_ncol(tncol, ncol, "u")?;
    let pair = dispatch_float_2pair!(py, u_b.as_slice(), v_b.as_slice(), |u_s, v_s| {
        fullpos_vertical::column_pressure_ppuv(u_s, v_s, ncol, nlev, nout, ak_s, bk_s, ps_s, tgt_s)
    });
    pack_float_pair(py, pair, ncol, nout)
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
    let (ak_b, bk_b, ps_b, tak_b) = extract_hybrid_4(py, ak, bk, ps, target_ak, "target_ak")?;
    let tbk_b = borrow_1d::<f64>(py, target_bk, "target_bk", "float64")?;
    let (ak_s, bk_s, ps_s, tak_s, tbk_s) = (
        ak_b.as_slice(),
        bk_b.as_slice(),
        ps_b.as_slice(),
        tak_b.as_slice(),
        tbk_b.as_slice(),
    );
    let nout = require_target_hybrid_nout(tak_s)?;
    let v_b = borrow_float_2d_c(py, values, "values", is_f32_ndim(py, values, 2))?;
    let (ncol, nlev) = v_b.shape();
    let out = dispatch_float_vec!(py, v_b.as_slice(), |v_s| {
        fullpos_vertical::hybrid_pressure_ppq(v_s, ncol, nlev, ak_s, bk_s, ps_s, tak_s, tbk_s)
    });
    into_pyarray_float_2d(py, out, ncol, nout)
}

/// Interpolate temperature `(ncol, nlev)` to target hybrid levels `(target_ak, target_bk)` with `PPT`.
#[pyfunction]
#[pyo3(signature = (values, ak, bk, ps, target_ak, target_bk, constants=None))]
#[allow(clippy::too_many_arguments)]
fn hybrid_pressure_ppt<'py>(
    py: Python<'py>,
    values: &Bound<'py, PyAny>,
    ak: &Bound<'py, PyAny>,
    bk: &Bound<'py, PyAny>,
    ps: &Bound<'py, PyAny>,
    target_ak: &Bound<'py, PyAny>,
    target_bk: &Bound<'py, PyAny>,
    constants: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyAny>> {
    let tc_opt = extract_constants(py, constants)?;
    let (ak_b, bk_b, ps_b, tak_b) = extract_hybrid_4(py, ak, bk, ps, target_ak, "target_ak")?;
    let tbk_b = borrow_1d::<f64>(py, target_bk, "target_bk", "float64")?;
    let (ak_s, bk_s, ps_s, tak_s, tbk_s) = (
        ak_b.as_slice(),
        bk_b.as_slice(),
        ps_b.as_slice(),
        tak_b.as_slice(),
        tbk_b.as_slice(),
    );
    let nout = require_target_hybrid_nout(tak_s)?;
    let v_b = borrow_float_2d_c(py, values, "values", is_f32_ndim(py, values, 2))?;
    let (ncol, nlev) = v_b.shape();
    let out = dispatch_float_vec!(py, v_b.as_slice(), |v_s| match tc_opt.as_ref() {
        Some(tc) => fullpos_vertical::hybrid_pressure_ppt_with_constants(
            v_s, ncol, nlev, ak_s, bk_s, ps_s, tak_s, tbk_s, tc,
        ),
        None =>
            fullpos_vertical::hybrid_pressure_ppt(v_s, ncol, nlev, ak_s, bk_s, ps_s, tak_s, tbk_s,),
    });
    into_pyarray_float_2d(py, out, ncol, nout)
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
    let (ak_b, bk_b, ps_b, tak_b) = extract_hybrid_4(py, ak, bk, ps, target_ak, "target_ak")?;
    let tbk_b = borrow_1d::<f64>(py, target_bk, "target_bk", "float64")?;
    let (ak_s, bk_s, ps_s, tak_s, tbk_s) = (
        ak_b.as_slice(),
        bk_b.as_slice(),
        ps_b.as_slice(),
        tak_b.as_slice(),
        tbk_b.as_slice(),
    );
    let nout = require_target_hybrid_nout(tak_s)?;
    let use_f32 = is_f32_ndim(py, u, 2) && is_f32_ndim(py, v, 2);
    let u_b = borrow_float_2d_c(py, u, "u", use_f32)?;
    let (ncol, nlev) = u_b.shape();
    let v_b = borrow_float_2d_c_checked(py, v, "v", (ncol, nlev), use_f32)?;
    let pair = dispatch_float_2pair!(py, u_b.as_slice(), v_b.as_slice(), |u_s, v_s| {
        fullpos_vertical::hybrid_pressure_ppuv(u_s, v_s, ncol, nlev, ak_s, bk_s, ps_s, tak_s, tbk_s)
    });
    pack_float_pair(py, pair, ncol, nout)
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
    let (ak_b, bk_b, ps_b, lv_b) = extract_hybrid_4(py, ak, bk, ps, levels, "levels")?;
    let (ak_s, bk_s, ps_s, lv_s) = (
        ak_b.as_slice(),
        bk_b.as_slice(),
        ps_b.as_slice(),
        lv_b.as_slice(),
    );
    let ncol = ps_s.len();
    let nout = lv_s.len();
    let out = detach_scoped(py, || {
        fullpos_vertical::eta_pressures(ak_s, bk_s, ps_s, lv_s)
    })
    .map_err(error_to_py)?;
    into_c_pyarray2(py, out, ncol, nout)
}

/// Compute potential-temperature target pressures with OpenIFS `GPTET`/`PPLTETA`.
///
/// Accepts an optional 6th argument `specific_humidity` (`None` for dry-air `YOMCST::RKAPPA`,
/// or a `(ncol, nlev)` humidity array for CY49R1 moist-air `GPRCP` `kappa`).
#[pyfunction]
#[pyo3(signature = (temperature, ak, bk, ps, levels, specific_humidity=None, constants=None))]
#[allow(clippy::too_many_arguments)]
fn theta_pressures<'py>(
    py: Python<'py>,
    temperature: &Bound<'py, PyAny>,
    ak: &Bound<'py, PyAny>,
    bk: &Bound<'py, PyAny>,
    ps: &Bound<'py, PyAny>,
    levels: &Bound<'py, PyAny>,
    specific_humidity: Option<&Bound<'py, PyAny>>,
    constants: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyAny>> {
    let tc_opt = extract_constants(py, constants)?;
    let t_b = borrow_2d_c::<f64>(py, temperature, "temperature", "float64")?;
    let (ncol, nlev) = t_b.shape();
    let (ak_b, bk_b, ps_b, lv_b) = extract_hybrid_4(py, ak, bk, ps, levels, "levels")?;
    let q_b = borrow_opt_2d_c_checked::<f64>(
        py,
        specific_humidity,
        "specific_humidity",
        "float64",
        (ncol, nlev),
    )?;
    let (t_s, ak_s, bk_s, ps_s, lv_s) = (
        t_b.as_slice(),
        ak_b.as_slice(),
        bk_b.as_slice(),
        ps_b.as_slice(),
        lv_b.as_slice(),
    );
    let q_s = q_b.as_ref().map(Buf2D::as_slice);
    let nout = lv_s.len();
    let out = detach_scoped(py, || match tc_opt.as_ref() {
        Some(tc) => fullpos_vertical::pplteta_with_constants(
            t_s, q_s, ncol, nlev, ak_s, bk_s, ps_s, lv_s, tc,
        ),
        None => fullpos_vertical::pplteta(t_s, q_s, ncol, nlev, ak_s, bk_s, ps_s, lv_s),
    })
    .map_err(error_to_py)?;
    into_c_pyarray2(py, out, ncol, nout)
}

/// Compute isothermal target pressures with OpenIFS CY49R1 `PPLTW`/`FPPS`.
#[pyfunction]
#[pyo3(signature = (temperature, ak, bk, ps, levels, constants=None))]
#[allow(clippy::too_many_arguments)]
fn temperature_pressures<'py>(
    py: Python<'py>,
    temperature: &Bound<'py, PyAny>,
    ak: &Bound<'py, PyAny>,
    bk: &Bound<'py, PyAny>,
    ps: &Bound<'py, PyAny>,
    levels: &Bound<'py, PyAny>,
    constants: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyAny>> {
    let tc_opt = extract_constants(py, constants)?;
    let t_b = borrow_2d_c::<f64>(py, temperature, "temperature", "float64")?;
    let (ncol, nlev) = t_b.shape();
    let (ak_b, bk_b, ps_b, lv_b) = extract_hybrid_4(py, ak, bk, ps, levels, "levels")?;
    let (t_s, ak_s, bk_s, ps_s, lv_s) = (
        t_b.as_slice(),
        ak_b.as_slice(),
        bk_b.as_slice(),
        ps_b.as_slice(),
        lv_b.as_slice(),
    );
    let nout = lv_s.len();
    let out = detach_scoped(py, || match tc_opt.as_ref() {
        Some(tc) => fullpos_vertical::temperature_pressures_with_constants(
            t_s, ncol, nlev, ak_s, bk_s, ps_s, lv_s, tc,
        ),
        None => fullpos_vertical::temperature_pressures(t_s, ncol, nlev, ak_s, bk_s, ps_s, lv_s),
    })
    .map_err(error_to_py)?;
    into_c_pyarray2(py, out, ncol, nout)
}

/// Compute height-above-orography target pressures with OpenIFS `GPHPRE`/`GPGEO`/`FPPS`.
#[pyfunction]
#[pyo3(signature = (temperature, specific_humidity, ak, bk, ps, orography_geopotential, levels, constants=None))]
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
    constants: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyAny>> {
    let tc_opt = extract_constants(py, constants)?;
    let t_b = borrow_2d_c::<f64>(py, temperature, "temperature", "float64")?;
    let (ncol, nlev) = t_b.shape();
    let (ak_b, bk_b, ps_b, lv_b) = extract_hybrid_4(py, ak, bk, ps, levels, "levels")?;
    let orog_b = borrow_1d::<f64>(
        py,
        orography_geopotential,
        "orography_geopotential",
        "float64",
    )?;
    let q_b = borrow_opt_2d_c_checked::<f64>(
        py,
        specific_humidity,
        "specific_humidity",
        "float64",
        (ncol, nlev),
    )?;
    let (t_s, ak_s, bk_s, ps_s, orog_s, lv_s) = (
        t_b.as_slice(),
        ak_b.as_slice(),
        bk_b.as_slice(),
        ps_b.as_slice(),
        orog_b.as_slice(),
        lv_b.as_slice(),
    );
    let q_s = q_b.as_ref().map(Buf2D::as_slice);
    let nout = lv_s.len();
    let out = detach_scoped(py, || match tc_opt.as_ref() {
        Some(tc) => fullpos_vertical::height_above_orography_pressures_with_constants(
            t_s, q_s, ncol, nlev, ak_s, bk_s, ps_s, orog_s, lv_s, tc,
        ),
        None => fullpos_vertical::height_above_orography_pressures(
            t_s, q_s, ncol, nlev, ak_s, bk_s, ps_s, orog_s, lv_s,
        ),
    })
    .map_err(error_to_py)?;
    into_c_pyarray2(py, out, ncol, nout)
}

/// Compute height-above-mean-sea-level target pressures with OpenIFS `GPHPRE`/`GPGEO`/`FPPS`.
#[pyfunction]
#[pyo3(signature = (temperature, specific_humidity, ak, bk, ps, orography_geopotential, levels, constants=None))]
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
    constants: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyAny>> {
    let tc_opt = extract_constants(py, constants)?;
    let t_b = borrow_2d_c::<f64>(py, temperature, "temperature", "float64")?;
    let (ncol, nlev) = t_b.shape();
    let (ak_b, bk_b, ps_b, lv_b) = extract_hybrid_4(py, ak, bk, ps, levels, "levels")?;
    let orog_b = borrow_1d::<f64>(
        py,
        orography_geopotential,
        "orography_geopotential",
        "float64",
    )?;
    let q_b = borrow_opt_2d_c_checked::<f64>(
        py,
        specific_humidity,
        "specific_humidity",
        "float64",
        (ncol, nlev),
    )?;
    let (t_s, ak_s, bk_s, ps_s, orog_s, lv_s) = (
        t_b.as_slice(),
        ak_b.as_slice(),
        bk_b.as_slice(),
        ps_b.as_slice(),
        orog_b.as_slice(),
        lv_b.as_slice(),
    );
    let q_s = q_b.as_ref().map(Buf2D::as_slice);
    let nout = lv_s.len();
    let out = detach_scoped(py, || match tc_opt.as_ref() {
        Some(tc) => fullpos_vertical::height_above_sea_pressures_with_constants(
            t_s, q_s, ncol, nlev, ak_s, bk_s, ps_s, orog_s, lv_s, tc,
        ),
        None => fullpos_vertical::height_above_sea_pressures(
            t_s, q_s, ncol, nlev, ak_s, bk_s, ps_s, orog_s, lv_s,
        ),
    })
    .map_err(error_to_py)?;
    into_c_pyarray2(py, out, ncol, nout)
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
    let pv_b = borrow_2d_c::<f64>(py, pv, "pv", "float64")?;
    let (ncol, nlev) = pv_b.shape();
    let (ak_b, bk_b, ps_b, cor_b) = extract_hybrid_4(py, ak, bk, ps, coriolis, "coriolis")?;
    let lv_b = borrow_1d::<f64>(py, levels, "levels", "float64")?;
    let (pv_s, ak_s, bk_s, ps_s, cor_s, lv_s) = (
        pv_b.as_slice(),
        ak_b.as_slice(),
        bk_b.as_slice(),
        ps_b.as_slice(),
        cor_b.as_slice(),
        lv_b.as_slice(),
    );
    let nout = lv_s.len();
    let out = detach_scoped(py, || {
        fullpos_vertical::potential_vorticity_pressures(
            pv_s, ncol, nlev, ak_s, bk_s, ps_s, cor_s, lv_s,
        )
    })
    .map_err(error_to_py)?;
    into_c_pyarray2(py, out, ncol, nout)
}

/// Compute moist-air `kappa = R / Cp` from specific humidity with OpenIFS CY49R1 `GPRCP`.
#[pyfunction]
#[pyo3(signature = (q, constants=None))]
fn gprcp_kappa<'py>(
    py: Python<'py>,
    q: &Bound<'py, PyAny>,
    constants: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyAny>> {
    let tc_opt = extract_constants(py, constants)?;
    let q_b = borrow_float_2d_c(py, q, "q", is_f32_ndim(py, q, 2))?;
    let (ncol, nlev) = q_b.shape();
    let out = dispatch_float_vec!(py, q_b.as_slice(), |q_s| match tc_opt.as_ref() {
        Some(tc) => fullpos_vertical::gprcp_kappa_with_constants(q_s, ncol, nlev, tc),
        None => fullpos_vertical::gprcp_kappa(q_s, ncol, nlev),
    });
    into_pyarray_float_2d(py, out, ncol, nlev)
}

/// Diagnose model-level Ertel potential vorticity and potential temperature with OpenIFS CY49R1 `GPPVO`.
#[pyfunction]
#[pyo3(signature = (u, v, temperature, vort, tm, tl, spm, spl, kappa, ak, bk, ps, coriolis, constants=None))]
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
    constants: Option<&Bound<'py, PyAny>>,
) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>)> {
    let tc_opt = extract_constants(py, constants)?;
    let (ak_b, bk_b, ps_b, cor_b) = extract_hybrid_4(py, ak, bk, ps, coriolis, "coriolis")?;
    let (ak_s, bk_s, ps_s, cor_s) = (
        ak_b.as_slice(),
        bk_b.as_slice(),
        ps_b.as_slice(),
        cor_b.as_slice(),
    );

    let use_f32 = is_f32_ndim(py, u, 2)
        && is_f32_ndim(py, v, 2)
        && is_f32_ndim(py, temperature, 2)
        && is_f32_ndim(py, vort, 2)
        && is_f32_ndim(py, tm, 2)
        && is_f32_ndim(py, tl, 2)
        && is_f32_ndim(py, kappa, 2)
        && is_f32_ndim(py, spm, 1)
        && is_f32_ndim(py, spl, 1);

    let u_b = borrow_float_2d_c(py, u, "u", use_f32)?;
    let (ncol, nlev) = u_b.shape();
    let v_b = borrow_float_2d_c_checked(py, v, "v", (ncol, nlev), use_f32)?;
    let t_b = borrow_float_2d_c_checked(py, temperature, "temperature", (ncol, nlev), use_f32)?;
    let vo_b = borrow_float_2d_c_checked(py, vort, "relative_vorticity", (ncol, nlev), use_f32)?;
    let tm_b = borrow_float_2d_c_checked(py, tm, "tm", (ncol, nlev), use_f32)?;
    let tl_b = borrow_float_2d_c_checked(py, tl, "tl", (ncol, nlev), use_f32)?;
    let kap_b = borrow_float_2d_c_checked(py, kappa, "kappa", (ncol, nlev), use_f32)?;
    let spm_b = borrow_float_1d(py, spm, "spm", use_f32)?;
    let spl_b = borrow_float_1d(py, spl, "spl", use_f32)?;

    let pair = if use_f32 {
        let (u_s, v_s, t_s, vo_s, tm_s, tl_s, kap_s, spm_s, spl_s) = (
            u_b.as_slice().as_f32(),
            v_b.as_slice().as_f32(),
            t_b.as_slice().as_f32(),
            vo_b.as_slice().as_f32(),
            tm_b.as_slice().as_f32(),
            tl_b.as_slice().as_f32(),
            kap_b.as_slice().as_f32(),
            spm_b.as_slice().as_f32(),
            spl_b.as_slice().as_f32(),
        );
        let diag = detach_scoped(py, || match tc_opt.as_ref() {
            Some(tc) => fullpos_vertical::diagnose_potential_vorticity_with_constants(
                ncol, nlev, u_s, v_s, t_s, vo_s, tm_s, tl_s, spm_s, spl_s, kap_s, ak_s, bk_s, ps_s,
                cor_s, tc,
            ),
            None => fullpos_vertical::diagnose_potential_vorticity(
                ncol, nlev, u_s, v_s, t_s, vo_s, tm_s, tl_s, spm_s, spl_s, kap_s, ak_s, bk_s, ps_s,
                cor_s,
            ),
        })
        .map_err(error_to_py)?;
        (OwnedFloatVec::F32(diag.pv), OwnedFloatVec::F32(diag.theta))
    } else {
        let (u_s, v_s, t_s, vo_s, tm_s, tl_s, kap_s, spm_s, spl_s) = (
            u_b.as_slice().as_f64(),
            v_b.as_slice().as_f64(),
            t_b.as_slice().as_f64(),
            vo_b.as_slice().as_f64(),
            tm_b.as_slice().as_f64(),
            tl_b.as_slice().as_f64(),
            kap_b.as_slice().as_f64(),
            spm_b.as_slice().as_f64(),
            spl_b.as_slice().as_f64(),
        );
        let diag = detach_scoped(py, || match tc_opt.as_ref() {
            Some(tc) => fullpos_vertical::diagnose_potential_vorticity_with_constants(
                ncol, nlev, u_s, v_s, t_s, vo_s, tm_s, tl_s, spm_s, spl_s, kap_s, ak_s, bk_s, ps_s,
                cor_s, tc,
            ),
            None => fullpos_vertical::diagnose_potential_vorticity(
                ncol, nlev, u_s, v_s, t_s, vo_s, tm_s, tl_s, spm_s, spl_s, kap_s, ak_s, bk_s, ps_s,
                cor_s,
            ),
        })
        .map_err(error_to_py)?;
        (OwnedFloatVec::F64(diag.pv), OwnedFloatVec::F64(diag.theta))
    };
    pack_float_pair(py, pair, ncol, nlev)
}

/// Diagnose geopotential `z` [m2 s-2] (or geopotential height `gh` [m] when `return_height=True`)
/// on constant pressure levels with OpenIFS CY49R1 `GPHPRE`/`GPRCP`/`GPGEO`/`CTSTAR`/`PPGEOP`.
#[pyfunction]
#[pyo3(signature = (temperature, ak, bk, ps, orography_geopotential, levels, specific_humidity=None, return_height=false, constants=None))]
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
    constants: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyAny>> {
    let tc_opt = extract_constants(py, constants)?;
    let (ak_b, bk_b, ps_b, orog_b) = extract_hybrid_4(
        py,
        ak,
        bk,
        ps,
        orography_geopotential,
        "orography_geopotential",
    )?;
    let lv_b = borrow_1d::<f64>(py, levels, "levels", "float64")?;
    let (ak_s, bk_s, ps_s, orog_s, lv_s) = (
        ak_b.as_slice(),
        bk_b.as_slice(),
        ps_b.as_slice(),
        orog_b.as_slice(),
        lv_b.as_slice(),
    );
    let nout = lv_s.len();

    let use_f32 = is_f32_ndim(py, temperature, 2) && is_f32_opt_ndim(py, specific_humidity, 2);
    let t_b = borrow_float_2d_c(py, temperature, "temperature", use_f32)?;
    let (ncol, nlev) = t_b.shape();
    let q_b = borrow_opt_float_2d_c_checked(
        py,
        specific_humidity,
        "specific_humidity",
        (ncol, nlev),
        use_f32,
    )?;

    let out = if use_f32 {
        let t_s = t_b.as_slice().as_f32();
        let q_s = opt_2d_f32(&q_b);
        OwnedFloatVec::F32(
            detach_scoped(py, || match tc_opt.as_ref() {
                Some(tc) => fullpos_vertical::pressure_ppgeop_with_constants(
                    t_s,
                    q_s,
                    ncol,
                    nlev,
                    ak_s,
                    bk_s,
                    ps_s,
                    orog_s,
                    lv_s,
                    return_height,
                    tc,
                ),
                None => fullpos_vertical::pressure_ppgeop(
                    t_s,
                    q_s,
                    ncol,
                    nlev,
                    ak_s,
                    bk_s,
                    ps_s,
                    orog_s,
                    lv_s,
                    return_height,
                ),
            })
            .map_err(error_to_py)?,
        )
    } else {
        let t_s = t_b.as_slice().as_f64();
        let q_s = opt_2d_f64(&q_b);
        OwnedFloatVec::F64(
            detach_scoped(py, || match tc_opt.as_ref() {
                Some(tc) => fullpos_vertical::pressure_ppgeop_with_constants(
                    t_s,
                    q_s,
                    ncol,
                    nlev,
                    ak_s,
                    bk_s,
                    ps_s,
                    orog_s,
                    lv_s,
                    return_height,
                    tc,
                ),
                None => fullpos_vertical::pressure_ppgeop(
                    t_s,
                    q_s,
                    ncol,
                    nlev,
                    ak_s,
                    bk_s,
                    ps_s,
                    orog_s,
                    lv_s,
                    return_height,
                ),
            })
            .map_err(error_to_py)?,
        )
    };
    into_pyarray_float_2d(py, out, ncol, nout)
}

/// Diagnose geopotential `z` [m2 s-2] (or `gh` [m] when `return_height=True`)
/// on per-column target pressures `(ncol, nout)` with OpenIFS CY49R1 `PPGEOP`.
#[pyfunction]
#[pyo3(signature = (temperature, ak, bk, ps, orography_geopotential, targets, specific_humidity=None, return_height=false, constants=None))]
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
    constants: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyAny>> {
    let tc_opt = extract_constants(py, constants)?;
    let (ak_b, bk_b, ps_b, tgt_b) = extract_column_targets(py, ak, bk, ps, targets)?;
    let orog_b = borrow_1d::<f64>(
        py,
        orography_geopotential,
        "orography_geopotential",
        "float64",
    )?;
    let (tncol, nout) = tgt_b.shape();
    let (ak_s, bk_s, ps_s, orog_s, tgt_s) = (
        ak_b.as_slice(),
        bk_b.as_slice(),
        ps_b.as_slice(),
        orog_b.as_slice(),
        tgt_b.as_slice(),
    );

    let use_f32 = is_f32_ndim(py, temperature, 2) && is_f32_opt_ndim(py, specific_humidity, 2);
    let t_b = borrow_float_2d_c(py, temperature, "temperature", use_f32)?;
    let (ncol, nlev) = t_b.shape();
    check_targets_ncol(tncol, ncol, "temperature")?;
    let q_b = borrow_opt_float_2d_c_checked(
        py,
        specific_humidity,
        "specific_humidity",
        (ncol, nlev),
        use_f32,
    )?;

    let out = if use_f32 {
        let t_s = t_b.as_slice().as_f32();
        let q_s = opt_2d_f32(&q_b);
        OwnedFloatVec::F32(
            detach_scoped(py, || match tc_opt.as_ref() {
                Some(tc) => fullpos_vertical::column_pressure_ppgeop_with_constants(
                    t_s,
                    q_s,
                    ncol,
                    nlev,
                    nout,
                    ak_s,
                    bk_s,
                    ps_s,
                    orog_s,
                    tgt_s,
                    return_height,
                    tc,
                ),
                None => fullpos_vertical::column_pressure_ppgeop(
                    t_s,
                    q_s,
                    ncol,
                    nlev,
                    nout,
                    ak_s,
                    bk_s,
                    ps_s,
                    orog_s,
                    tgt_s,
                    return_height,
                ),
            })
            .map_err(error_to_py)?,
        )
    } else {
        let t_s = t_b.as_slice().as_f64();
        let q_s = opt_2d_f64(&q_b);
        OwnedFloatVec::F64(
            detach_scoped(py, || match tc_opt.as_ref() {
                Some(tc) => fullpos_vertical::column_pressure_ppgeop_with_constants(
                    t_s,
                    q_s,
                    ncol,
                    nlev,
                    nout,
                    ak_s,
                    bk_s,
                    ps_s,
                    orog_s,
                    tgt_s,
                    return_height,
                    tc,
                ),
                None => fullpos_vertical::column_pressure_ppgeop(
                    t_s,
                    q_s,
                    ncol,
                    nlev,
                    nout,
                    ak_s,
                    bk_s,
                    ps_s,
                    orog_s,
                    tgt_s,
                    return_height,
                ),
            })
            .map_err(error_to_py)?,
        )
    };
    into_pyarray_float_2d(py, out, ncol, nout)
}

/// Diagnose mean sea-level pressure (`msl` / `qnh`) [Pa] via OpenIFS CY49R1 `CTSTAR` + `PPPMER`.
#[pyfunction]
#[pyo3(signature = (ps, orography_geopotential, t_star, t0=None, bottom_level_pressure=None, qnh=false, constants=None))]
#[allow(clippy::too_many_arguments)]
fn diagnose_msl_pressure<'py>(
    py: Python<'py>,
    ps: &Bound<'py, PyAny>,
    orography_geopotential: &Bound<'py, PyAny>,
    t_star: &Bound<'py, PyAny>,
    t0: Option<&Bound<'py, PyAny>>,
    bottom_level_pressure: Option<&Bound<'py, PyAny>>,
    qnh: bool,
    constants: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyAny>> {
    let tc_opt = extract_constants(py, constants)?;
    let pbot_b = extract_opt_1d_f64(py, bottom_level_pressure, "bottom_level_pressure")?;
    let pbot_s = pbot_b.as_ref().map(Buf1D::as_slice);

    let use_f32 = is_f32_ndim(py, ps, 1)
        && is_f32_ndim(py, orography_geopotential, 1)
        && is_f32_ndim(py, t_star, 1)
        && is_f32_opt_ndim(py, t0, 1);

    let ps_b = borrow_float_1d(py, ps, "ps", use_f32)?;
    let orog_b = borrow_float_1d(
        py,
        orography_geopotential,
        "orography_geopotential",
        use_f32,
    )?;
    let ts_b = borrow_float_1d(py, t_star, "t_star", use_f32)?;
    let t0_b = extract_opt_float_1d(py, t0, "t0", use_f32)?;

    let out = if use_f32 {
        let (ps_s, orog_s, ts_s, t0_s) = (
            ps_b.as_slice().as_f32(),
            orog_b.as_slice().as_f32(),
            ts_b.as_slice().as_f32(),
            opt_1d_f32(&t0_b),
        );
        OwnedFloatVec::F32(
            detach_scoped(py, || match tc_opt.as_ref() {
                Some(tc) => fullpos_vertical::diagnose_msl_with_constants(
                    ps_s, orog_s, ts_s, t0_s, pbot_s, qnh, tc,
                ),
                None => fullpos_vertical::diagnose_msl(ps_s, orog_s, ts_s, t0_s, pbot_s, qnh),
            })
            .map_err(error_to_py)?,
        )
    } else {
        let (ps_s, orog_s, ts_s, t0_s) = (
            ps_b.as_slice().as_f64(),
            orog_b.as_slice().as_f64(),
            ts_b.as_slice().as_f64(),
            opt_1d_f64(&t0_b),
        );
        OwnedFloatVec::F64(
            detach_scoped(py, || match tc_opt.as_ref() {
                Some(tc) => fullpos_vertical::diagnose_msl_with_constants(
                    ps_s, orog_s, ts_s, t0_s, pbot_s, qnh, tc,
                ),
                None => fullpos_vertical::diagnose_msl(ps_s, orog_s, ts_s, t0_s, pbot_s, qnh),
            })
            .map_err(error_to_py)?,
        )
    };
    Ok(into_pyarray_float_1d(py, out))
}

/// Diagnose relative humidity via OpenIFS CY49R1 `GPRH` (using explicit `pressure` OR hybrid `(ak, bk, ps)`).
#[pyfunction]
#[pyo3(signature = (temperature, specific_humidity, pressure=None, ak=None, bk=None, ps=None, water_only=false, clip=true, rh_min=0.0, rh_max=1.0, constants=None))]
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
    constants: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyAny>> {
    let tc_opt = extract_constants(py, constants)?;
    let has_hybrid =
        check_pressure_or_hybrid_flag(pressure, ak, bk, ps, "diagnose_relative_humidity")?;
    let use_f32 = is_f32_ndim(py, temperature, 2) && is_f32_ndim(py, specific_humidity, 2);

    if has_hybrid {
        let (ak_b, bk_b, ps_b) = extract_hybrid_args(py, ak, bk, ps, "diagnose_relative_humidity")?;
        let (ak_s, bk_s, ps_s) = (ak_b.as_slice(), bk_b.as_slice(), ps_b.as_slice());
        let t_b = borrow_float_2d_c(py, temperature, "temperature", use_f32)?;
        let (ncol, nlev) = t_b.shape();
        let q_b = borrow_float_2d_c_checked(
            py,
            specific_humidity,
            "specific_humidity",
            (ncol, nlev),
            use_f32,
        )?;
        let out = dispatch_float_2vec!(py, t_b.as_slice(), q_b.as_slice(), |t_s, q_s| {
            match tc_opt.as_ref() {
                Some(tc) => fullpos_vertical::gprh_hybrid_with_constants(
                    t_s, q_s, ncol, nlev, ak_s, bk_s, ps_s, water_only, clip, rh_min, rh_max, tc,
                ),
                None => fullpos_vertical::gprh_hybrid(
                    t_s, q_s, ncol, nlev, ak_s, bk_s, ps_s, water_only, clip, rh_min, rh_max,
                ),
            }
        });
        into_pyarray_float_2d(py, out, ncol, nlev)
    } else {
        let (p_is_1d, d0, d1, p_buf) = extract_pressure_1d_or_2d(py, pressure.unwrap())?;
        let p_s = p_buf.as_slice();
        let t_b = borrow_float_2d_c(py, temperature, "temperature", use_f32)?;
        let (ncol, nlev) = t_b.shape();
        let q_b = borrow_float_2d_c_checked(
            py,
            specific_humidity,
            "specific_humidity",
            (ncol, nlev),
            use_f32,
        )?;
        check_pressure_1d_or_2d(p_is_1d, d0, d1, ncol, nlev)?;
        let out = dispatch_float_2vec!(py, t_b.as_slice(), q_b.as_slice(), |t_s, q_s| {
            match tc_opt.as_ref() {
                Some(tc) => fullpos_vertical::gprh_with_constants(
                    t_s, q_s, p_s, ncol, nlev, p_is_1d, water_only, clip, rh_min, rh_max, tc,
                ),
                None => fullpos_vertical::gprh(
                    t_s, q_s, p_s, ncol, nlev, p_is_1d, water_only, clip, rh_min, rh_max,
                ),
            }
        });
        into_pyarray_float_2d(py, out, ncol, nlev)
    }
}

// ===========================================================================
// OpenIFS CY49R1 Vertical Thermodynamic & Dynamic Diagnostics
// ===========================================================================

/// Search 1-based model level index matching target pressure(s) `para` via OpenIFS CY49R1 `SEAPRE`.
#[pyfunction]
#[pyo3(signature = (para, pstpre=None, ak=None, bk=None, ps_ref=None, constants=None))]
fn seapre_level_search<'py>(
    py: Python<'py>,
    para: &Bound<'py, PyAny>,
    pstpre: Option<&Bound<'py, PyAny>>,
    ak: Option<&Bound<'py, PyAny>>,
    bk: Option<&Bound<'py, PyAny>>,
    ps_ref: Option<f64>,
    constants: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyAny>> {
    let _tc_opt = extract_constants(py, constants)?;
    let para_b = borrow_1d::<f64>(py, para, "para", "float64")?;
    let para_s = para_b.as_slice();
    let has_pstpre = matches!(pstpre, Some(o) if !o.is_none());
    let has_hybrid = matches!(ak, Some(a) if !a.is_none()) || matches!(bk, Some(b) if !b.is_none());
    if has_pstpre == has_hybrid {
        return Err(value_err(
            "seapre_level_search requires either `pstpre` OR hybrid (`ak`, `bk`), not both/neither"
                .to_owned(),
        ));
    }
    if has_pstpre {
        let st_b = borrow_1d::<f64>(py, pstpre.unwrap(), "pstpre", "float64")?;
        let st_s = st_b.as_slice();
        let out = detach_scoped(py, || fullpos_vertical::seapre_batch(para_s, st_s))
            .map_err(error_to_py)?;
        Ok(into_pyarray1(py, out))
    } else {
        let ak_obj = ak
            .filter(|o| !o.is_none())
            .ok_or_else(|| value_err("seapre_level_search requires both ak and bk".to_owned()))?;
        let bk_obj = bk
            .filter(|o| !o.is_none())
            .ok_or_else(|| value_err("seapre_level_search requires both ak and bk".to_owned()))?;
        let ak_b = borrow_1d::<f64>(py, ak_obj, "ak", "float64")?;
        let bk_b = borrow_1d::<f64>(py, bk_obj, "bk", "float64")?;
        let (ak_s, bk_s) = (ak_b.as_slice(), bk_b.as_slice());
        let out = detach_scoped(py, || {
            fullpos_vertical::seapre_hybrid(para_s, ak_s, bk_s, ps_ref)
        })
        .map_err(error_to_py)?;
        Ok(into_pyarray1(py, out))
    }
}

const TROPOPAUSE_CONFIG_FIELDS: [&str; 9] = [
    "wmo_lapse_rate",
    "wmo_p_min_pa",
    "wmo_p_max_pa",
    "wmo_check_depth_m",
    "troplev_n2_threshold",
    "troplev_p_min_pa",
    "troplev_p_max_pa",
    "troplev_q_min",
    "troplev_q_lower",
];

#[inline(never)]
pub(crate) fn tropopause_config_from_opt(
    py: Python<'_>,
    obj: Option<&Bound<'_, PyAny>>,
) -> PyResult<fullpos_vertical::TropopauseConfig> {
    let def = fullpos_vertical::TropopauseConfig::default();
    let Some(val) = obj else {
        return Ok(def);
    };
    if val.is_none() || is_auto_str(val) {
        return Ok(def);
    }
    let items = extract_mapping_items(py, val, "TropopauseConfig")?;
    let mut cfg = def;
    for (k, v) in items {
        match k.as_str() {
            "wmo_lapse_rate" => {
                cfg.wmo_lapse_rate =
                    extract_opt_f64(Some(&v), "wmo_lapse_rate")?.unwrap_or(def.wmo_lapse_rate);
            }
            "wmo_p_min_pa" => {
                cfg.wmo_p_min_pa =
                    extract_opt_f64(Some(&v), "wmo_p_min_pa")?.unwrap_or(def.wmo_p_min_pa);
            }
            "wmo_p_max_pa" => {
                cfg.wmo_p_max_pa =
                    extract_opt_f64(Some(&v), "wmo_p_max_pa")?.unwrap_or(def.wmo_p_max_pa);
            }
            "wmo_check_depth_m" => {
                cfg.wmo_check_depth_m = extract_opt_f64(Some(&v), "wmo_check_depth_m")?
                    .unwrap_or(def.wmo_check_depth_m);
            }
            "troplev_n2_threshold" => {
                cfg.troplev_n2_threshold = extract_opt_f64(Some(&v), "troplev_n2_threshold")?
                    .unwrap_or(def.troplev_n2_threshold);
            }
            "troplev_p_min_pa" => {
                cfg.troplev_p_min_pa =
                    extract_opt_f64(Some(&v), "troplev_p_min_pa")?.unwrap_or(def.troplev_p_min_pa);
            }
            "troplev_p_max_pa" => {
                cfg.troplev_p_max_pa =
                    extract_opt_f64(Some(&v), "troplev_p_max_pa")?.unwrap_or(def.troplev_p_max_pa);
            }
            "troplev_q_min" => {
                cfg.troplev_q_min =
                    extract_opt_f64(Some(&v), "troplev_q_min")?.unwrap_or(def.troplev_q_min);
            }
            "troplev_q_lower" => {
                cfg.troplev_q_lower =
                    extract_opt_f64(Some(&v), "troplev_q_lower")?.unwrap_or(def.troplev_q_lower);
            }
            _ => {
                return Err(unknown_key_err(
                    "TropopauseConfig",
                    &k,
                    &TROPOPAUSE_CONFIG_FIELDS,
                ));
            }
        }
    }
    cfg.validate().map_err(error_to_py)?;
    Ok(cfg)
}

const CAPE_BOUNDS_FIELDS: [&str; 5] = ["t_min", "t_max", "q_min", "q_max", "min_deriv"];

#[inline(never)]
fn cape_bounds_from_opt(
    py: Python<'_>,
    obj: Option<&Bound<'_, PyAny>>,
) -> PyResult<fullpos_vertical::CapeBounds> {
    let def = fullpos_vertical::CapeBounds::from_runtime_config();
    let Some(val) = obj else {
        def.validate().map_err(error_to_py)?;
        return Ok(def);
    };
    if val.is_none() || is_auto_str(val) {
        def.validate().map_err(error_to_py)?;
        return Ok(def);
    }
    let items = extract_mapping_items(py, val, "CapeBounds")?;
    let mut bounds = def;
    for (k, v) in items {
        match k.as_str() {
            "t_min" => bounds.t_min = extract_opt_f64(Some(&v), "t_min")?.unwrap_or(def.t_min),
            "t_max" => bounds.t_max = extract_opt_f64(Some(&v), "t_max")?.unwrap_or(def.t_max),
            "q_min" => bounds.q_min = extract_opt_f64(Some(&v), "q_min")?.unwrap_or(def.q_min),
            "q_max" => bounds.q_max = extract_opt_f64(Some(&v), "q_max")?.unwrap_or(def.q_max),
            "min_deriv" => {
                bounds.min_deriv = extract_opt_f64(Some(&v), "min_deriv")?.unwrap_or(def.min_deriv);
            }
            _ => {
                return Err(unknown_key_err("CapeBounds", &k, &CAPE_BOUNDS_FIELDS));
            }
        }
    }
    bounds.validate().map_err(error_to_py)?;
    Ok(bounds)
}

/// Diagnose tropopause (`mode=0` OpenIFS `TROPLEV` thermal, `mode=1` `TROPLEV` humidity, `mode=2` WMO 2 K/km).
///
/// Returns `(level_index [int32], pressure, temperature, geopotential_or_None)`.
#[pyfunction]
#[pyo3(signature = (temperature, pressure=None, ak=None, bk=None, ps=None, specific_humidity=None, orography_geopotential=None, geopotential=None, mode=0, constants=None, config=None))]
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn diagnose_tropopause_pressure<'py>(
    py: Python<'py>,
    temperature: &Bound<'py, PyAny>,
    pressure: Option<&Bound<'py, PyAny>>,
    ak: Option<&Bound<'py, PyAny>>,
    bk: Option<&Bound<'py, PyAny>>,
    ps: Option<&Bound<'py, PyAny>>,
    specific_humidity: Option<&Bound<'py, PyAny>>,
    orography_geopotential: Option<&Bound<'py, PyAny>>,
    geopotential: Option<&Bound<'py, PyAny>>,
    mode: u8,
    constants: Option<&Bound<'py, PyAny>>,
    config: Option<&Bound<'py, PyAny>>,
) -> PyResult<(
    Bound<'py, PyAny>,
    Bound<'py, PyAny>,
    Bound<'py, PyAny>,
    Option<Bound<'py, PyAny>>,
)> {
    let tc_opt = extract_constants(py, constants)?;
    let trop_cfg = tropopause_config_from_opt(py, config)?;
    let has_hybrid =
        check_pressure_or_hybrid_flag(pressure, ak, bk, ps, "diagnose_tropopause_pressure")?;
    let use_f32 = is_f32_ndim(py, temperature, 2) && is_f32_opt_ndim(py, specific_humidity, 2);

    let (idx, p_out, t_out, g_out) = if has_hybrid {
        let (ak_b, bk_b, ps_b) =
            extract_hybrid_args(py, ak, bk, ps, "diagnose_tropopause_pressure")?;
        let orog_b = extract_opt_1d_f64(py, orography_geopotential, "orography_geopotential")?;
        let (ak_s, bk_s, ps_s) = (ak_b.as_slice(), bk_b.as_slice(), ps_b.as_slice());
        let orog_s = orog_b.as_ref().map(Buf1D::as_slice);
        let t_b = borrow_float_2d_c(py, temperature, "temperature", use_f32)?;
        let (ncol, nlev) = t_b.shape();
        let q_b = borrow_opt_float_2d_c_checked(
            py,
            specific_humidity,
            "specific_humidity",
            (ncol, nlev),
            use_f32,
        )?;
        dispatch_trop_result!(py, use_f32, t_b, q_b, |t_s, q_s| {
            fullpos_vertical::diagnose_tropopause_hybrid_with_config(
                t_s,
                q_s,
                ncol,
                nlev,
                ak_s,
                bk_s,
                ps_s,
                orog_s,
                mode,
                tc_opt.as_ref(),
                &trop_cfg,
            )
        })
    } else {
        let (p_is_1d, d0, d1, p_buf) = extract_pressure_1d_or_2d(py, pressure.unwrap())?;
        let p_s = p_buf.as_slice();
        let g_b = match geopotential.filter(|o| !o.is_none()) {
            Some(o) => Some(borrow_2d_c::<f64>(py, o, "geopotential", "float64")?),
            None => None,
        };
        let t_b = borrow_float_2d_c(py, temperature, "temperature", use_f32)?;
        let (ncol, nlev) = t_b.shape();
        check_pressure_1d_or_2d(p_is_1d, d0, d1, ncol, nlev)?;
        let q_b = borrow_opt_float_2d_c_checked(
            py,
            specific_humidity,
            "specific_humidity",
            (ncol, nlev),
            use_f32,
        )?;
        if let Some(gb) = &g_b {
            check_shape_2d((ncol, nlev), gb.shape(), "geopotential")?;
        }
        let g_s = g_b.as_ref().map(Buf2D::as_slice);
        dispatch_trop_result!(py, use_f32, t_b, q_b, |t_s, q_s| {
            fullpos_vertical::diagnose_tropopause_pressure_with_config(
                t_s,
                q_s,
                p_s,
                g_s,
                ncol,
                nlev,
                p_is_1d,
                mode,
                tc_opt.as_ref(),
                &trop_cfg,
            )
        })
    };
    Ok(pack_tropopause_tuple(py, idx, p_out, t_out, g_out))
}

/// Interpolate pressure vertical velocity `omega` (`dp/dt`) to constant pressure levels with `PPVVEL`.
#[pyfunction]
#[pyo3(signature = (vvel, ak, bk, ps, levels, omega_over_p=false))]
fn pressure_ppvvel<'py>(
    py: Python<'py>,
    vvel: &Bound<'py, PyAny>,
    ak: &Bound<'py, PyAny>,
    bk: &Bound<'py, PyAny>,
    ps: &Bound<'py, PyAny>,
    levels: &Bound<'py, PyAny>,
    omega_over_p: bool,
) -> PyResult<Bound<'py, PyAny>> {
    let (ak_b, bk_b, ps_b, lv_b) = extract_hybrid_4(py, ak, bk, ps, levels, "levels")?;
    let (ak_s, bk_s, ps_s, lv_s) = (
        ak_b.as_slice(),
        bk_b.as_slice(),
        ps_b.as_slice(),
        lv_b.as_slice(),
    );
    let nout = lv_s.len();
    let v_b = borrow_float_2d_c(py, vvel, "vvel", is_f32_ndim(py, vvel, 2))?;
    let (ncol, nlev) = v_b.shape();
    let out = dispatch_float_vec!(py, v_b.as_slice(), |v_s| {
        fullpos_vertical::pressure_ppvvel(v_s, ncol, nlev, ak_s, bk_s, ps_s, lv_s, omega_over_p)
    });
    into_pyarray_float_2d(py, out, ncol, nout)
}

/// Interpolate pressure vertical velocity `omega` to per-column target pressures `(ncol, nout)` with `PPVVEL`.
#[pyfunction]
#[pyo3(signature = (vvel, ak, bk, ps, targets, omega_over_p=false))]
fn column_pressure_ppvvel<'py>(
    py: Python<'py>,
    vvel: &Bound<'py, PyAny>,
    ak: &Bound<'py, PyAny>,
    bk: &Bound<'py, PyAny>,
    ps: &Bound<'py, PyAny>,
    targets: &Bound<'py, PyAny>,
    omega_over_p: bool,
) -> PyResult<Bound<'py, PyAny>> {
    let (ak_b, bk_b, ps_b, tgt_b) = extract_column_targets(py, ak, bk, ps, targets)?;
    let (tncol, nout) = tgt_b.shape();
    let (ak_s, bk_s, ps_s, tgt_s) = (
        ak_b.as_slice(),
        bk_b.as_slice(),
        ps_b.as_slice(),
        tgt_b.as_slice(),
    );
    let v_b = borrow_float_2d_c(py, vvel, "vvel", is_f32_ndim(py, vvel, 2))?;
    let (ncol, nlev) = v_b.shape();
    check_targets_ncol(tncol, ncol, "vvel")?;
    let out = dispatch_float_vec!(py, v_b.as_slice(), |v_s| {
        fullpos_vertical::column_pressure_ppvvel(
            v_s,
            ncol,
            nlev,
            nout,
            ak_s,
            bk_s,
            ps_s,
            tgt_s,
            omega_over_p,
        )
    });
    into_pyarray_float_2d(py, out, ncol, nout)
}

/// Convert hydrostatic vertical velocity `omega <-> w` via `w = -omega / (rho * g)`.
#[pyfunction]
#[pyo3(signature = (vvel, temperature, specific_humidity=None, pressure=None, ak=None, bk=None, ps=None, to_geometric_w=true, constants=None))]
#[allow(clippy::too_many_arguments)]
fn convert_vertical_velocity<'py>(
    py: Python<'py>,
    vvel: &Bound<'py, PyAny>,
    temperature: &Bound<'py, PyAny>,
    specific_humidity: Option<&Bound<'py, PyAny>>,
    pressure: Option<&Bound<'py, PyAny>>,
    ak: Option<&Bound<'py, PyAny>>,
    bk: Option<&Bound<'py, PyAny>>,
    ps: Option<&Bound<'py, PyAny>>,
    to_geometric_w: bool,
    constants: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyAny>> {
    let tc_opt = extract_constants(py, constants)?;
    let has_hybrid =
        check_pressure_or_hybrid_flag(pressure, ak, bk, ps, "convert_vertical_velocity")?;
    let use_f32 = is_f32_ndim(py, vvel, 2)
        && is_f32_ndim(py, temperature, 2)
        && is_f32_opt_ndim(py, specific_humidity, 2);

    if has_hybrid {
        let (ak_b, bk_b, ps_b) = extract_hybrid_args(py, ak, bk, ps, "convert_vertical_velocity")?;
        let (ak_s, bk_s, ps_s) = (ak_b.as_slice(), bk_b.as_slice(), ps_b.as_slice());
        let v_b = borrow_float_2d_c(py, vvel, "vvel", use_f32)?;
        let (ncol, nlev) = v_b.shape();
        let t_b = borrow_float_2d_c_checked(py, temperature, "temperature", (ncol, nlev), use_f32)?;
        let q_b = borrow_opt_float_2d_c_checked(
            py,
            specific_humidity,
            "specific_humidity",
            (ncol, nlev),
            use_f32,
        )?;
        let out = if use_f32 {
            let (v_s, t_s, q_s) = (
                v_b.as_slice().as_f32(),
                t_b.as_slice().as_f32(),
                opt_2d_f32(&q_b),
            );
            OwnedFloatVec::F32(
                detach_scoped(py, || match tc_opt.as_ref() {
                    Some(tc) => fullpos_vertical::convert_vertical_velocity_hybrid_with_constants(
                        v_s,
                        t_s,
                        q_s,
                        ncol,
                        nlev,
                        ak_s,
                        bk_s,
                        ps_s,
                        to_geometric_w,
                        tc,
                    ),
                    None => fullpos_vertical::convert_vertical_velocity_hybrid(
                        v_s,
                        t_s,
                        q_s,
                        ncol,
                        nlev,
                        ak_s,
                        bk_s,
                        ps_s,
                        to_geometric_w,
                    ),
                })
                .map_err(error_to_py)?,
            )
        } else {
            let (v_s, t_s, q_s) = (
                v_b.as_slice().as_f64(),
                t_b.as_slice().as_f64(),
                opt_2d_f64(&q_b),
            );
            OwnedFloatVec::F64(
                detach_scoped(py, || match tc_opt.as_ref() {
                    Some(tc) => fullpos_vertical::convert_vertical_velocity_hybrid_with_constants(
                        v_s,
                        t_s,
                        q_s,
                        ncol,
                        nlev,
                        ak_s,
                        bk_s,
                        ps_s,
                        to_geometric_w,
                        tc,
                    ),
                    None => fullpos_vertical::convert_vertical_velocity_hybrid(
                        v_s,
                        t_s,
                        q_s,
                        ncol,
                        nlev,
                        ak_s,
                        bk_s,
                        ps_s,
                        to_geometric_w,
                    ),
                })
                .map_err(error_to_py)?,
            )
        };
        into_pyarray_float_2d(py, out, ncol, nlev)
    } else {
        let (p_is_1d, d0, d1, p_buf) = extract_pressure_1d_or_2d(py, pressure.unwrap())?;
        let p_s = p_buf.as_slice();
        let v_b = borrow_float_2d_c(py, vvel, "vvel", use_f32)?;
        let (ncol, nlev) = v_b.shape();
        let t_b = borrow_float_2d_c_checked(py, temperature, "temperature", (ncol, nlev), use_f32)?;
        check_pressure_1d_or_2d(p_is_1d, d0, d1, ncol, nlev)?;
        let q_b = borrow_opt_float_2d_c_checked(
            py,
            specific_humidity,
            "specific_humidity",
            (ncol, nlev),
            use_f32,
        )?;
        let out = if use_f32 {
            let (v_s, t_s, q_s) = (
                v_b.as_slice().as_f32(),
                t_b.as_slice().as_f32(),
                opt_2d_f32(&q_b),
            );
            OwnedFloatVec::F32(
                detach_scoped(py, || match tc_opt.as_ref() {
                    Some(tc) => fullpos_vertical::convert_vertical_velocity_with_constants(
                        v_s,
                        t_s,
                        q_s,
                        p_s,
                        ncol,
                        nlev,
                        p_is_1d,
                        to_geometric_w,
                        tc,
                    ),
                    None => fullpos_vertical::convert_vertical_velocity(
                        v_s,
                        t_s,
                        q_s,
                        p_s,
                        ncol,
                        nlev,
                        p_is_1d,
                        to_geometric_w,
                    ),
                })
                .map_err(error_to_py)?,
            )
        } else {
            let (v_s, t_s, q_s) = (
                v_b.as_slice().as_f64(),
                t_b.as_slice().as_f64(),
                opt_2d_f64(&q_b),
            );
            OwnedFloatVec::F64(
                detach_scoped(py, || match tc_opt.as_ref() {
                    Some(tc) => fullpos_vertical::convert_vertical_velocity_with_constants(
                        v_s,
                        t_s,
                        q_s,
                        p_s,
                        ncol,
                        nlev,
                        p_is_1d,
                        to_geometric_w,
                        tc,
                    ),
                    None => fullpos_vertical::convert_vertical_velocity(
                        v_s,
                        t_s,
                        q_s,
                        p_s,
                        ncol,
                        nlev,
                        p_is_1d,
                        to_geometric_w,
                    ),
                })
                .map_err(error_to_py)?,
            )
        };
        into_pyarray_float_2d(py, out, ncol, nlev)
    }
}

/// Diagnose wet-bulb potential temperature `theta_w` [K] via OpenIFS CY49R1 `PPTHPW`.
#[pyfunction]
#[pyo3(signature = (temperature, specific_humidity, pressure=None, ak=None, bk=None, ps=None, ql=None, qi=None, lneige=true, nbiter=5, constants=None))]
#[allow(clippy::too_many_arguments)]
fn diagnose_wet_bulb_potential_temperature<'py>(
    py: Python<'py>,
    temperature: &Bound<'py, PyAny>,
    specific_humidity: &Bound<'py, PyAny>,
    pressure: Option<&Bound<'py, PyAny>>,
    ak: Option<&Bound<'py, PyAny>>,
    bk: Option<&Bound<'py, PyAny>>,
    ps: Option<&Bound<'py, PyAny>>,
    ql: Option<&Bound<'py, PyAny>>,
    qi: Option<&Bound<'py, PyAny>>,
    lneige: bool,
    nbiter: usize,
    constants: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyAny>> {
    let tc_opt = extract_constants(py, constants)?;
    let has_hybrid = check_pressure_or_hybrid_flag(
        pressure,
        ak,
        bk,
        ps,
        "diagnose_wet_bulb_potential_temperature",
    )?;
    let use_f32 = is_f32_ndim(py, temperature, 2)
        && is_f32_ndim(py, specific_humidity, 2)
        && is_f32_opt_ndim(py, ql, 2)
        && is_f32_opt_ndim(py, qi, 2);

    if has_hybrid {
        let (ak_b, bk_b, ps_b) =
            extract_hybrid_args(py, ak, bk, ps, "diagnose_wet_bulb_potential_temperature")?;
        let (ak_s, bk_s, ps_s) = (ak_b.as_slice(), bk_b.as_slice(), ps_b.as_slice());
        let t_b = borrow_float_2d_c(py, temperature, "temperature", use_f32)?;
        let (ncol, nlev) = t_b.shape();
        let q_b = borrow_float_2d_c_checked(
            py,
            specific_humidity,
            "specific_humidity",
            (ncol, nlev),
            use_f32,
        )?;
        let ql_b = borrow_opt_float_2d_c_checked(py, ql, "ql", (ncol, nlev), use_f32)?;
        let qi_b = borrow_opt_float_2d_c_checked(py, qi, "qi", (ncol, nlev), use_f32)?;
        let out = if use_f32 {
            let (t_s, q_s, ql_s, qi_s) = (
                t_b.as_slice().as_f32(),
                q_b.as_slice().as_f32(),
                opt_2d_f32(&ql_b),
                opt_2d_f32(&qi_b),
            );
            OwnedFloatVec::F32(
                detach_scoped(py, || match tc_opt.as_ref() {
                    Some(tc) => fullpos_vertical::ppthpw_hybrid_with_constants(
                        t_s, q_s, ql_s, qi_s, ncol, nlev, ak_s, bk_s, ps_s, lneige, nbiter, tc,
                    ),
                    None => fullpos_vertical::ppthpw_hybrid(
                        t_s, q_s, ql_s, qi_s, ncol, nlev, ak_s, bk_s, ps_s, lneige, nbiter,
                    ),
                })
                .map_err(error_to_py)?,
            )
        } else {
            let (t_s, q_s, ql_s, qi_s) = (
                t_b.as_slice().as_f64(),
                q_b.as_slice().as_f64(),
                opt_2d_f64(&ql_b),
                opt_2d_f64(&qi_b),
            );
            OwnedFloatVec::F64(
                detach_scoped(py, || match tc_opt.as_ref() {
                    Some(tc) => fullpos_vertical::ppthpw_hybrid_with_constants(
                        t_s, q_s, ql_s, qi_s, ncol, nlev, ak_s, bk_s, ps_s, lneige, nbiter, tc,
                    ),
                    None => fullpos_vertical::ppthpw_hybrid(
                        t_s, q_s, ql_s, qi_s, ncol, nlev, ak_s, bk_s, ps_s, lneige, nbiter,
                    ),
                })
                .map_err(error_to_py)?,
            )
        };
        into_pyarray_float_2d(py, out, ncol, nlev)
    } else {
        let (p_is_1d, d0, d1, p_buf) = extract_pressure_1d_or_2d(py, pressure.unwrap())?;
        let p_s = p_buf.as_slice();
        let t_b = borrow_float_2d_c(py, temperature, "temperature", use_f32)?;
        let (ncol, nlev) = t_b.shape();
        let q_b = borrow_float_2d_c_checked(
            py,
            specific_humidity,
            "specific_humidity",
            (ncol, nlev),
            use_f32,
        )?;
        check_pressure_1d_or_2d(p_is_1d, d0, d1, ncol, nlev)?;
        let ql_b = borrow_opt_float_2d_c_checked(py, ql, "ql", (ncol, nlev), use_f32)?;
        let qi_b = borrow_opt_float_2d_c_checked(py, qi, "qi", (ncol, nlev), use_f32)?;
        let out = if use_f32 {
            let (t_s, q_s, ql_s, qi_s) = (
                t_b.as_slice().as_f32(),
                q_b.as_slice().as_f32(),
                opt_2d_f32(&ql_b),
                opt_2d_f32(&qi_b),
            );
            OwnedFloatVec::F32(
                detach_scoped(py, || match tc_opt.as_ref() {
                    Some(tc) => fullpos_vertical::ppthpw_with_constants(
                        t_s, q_s, ql_s, qi_s, p_s, ncol, nlev, p_is_1d, lneige, nbiter, tc,
                    ),
                    None => fullpos_vertical::ppthpw(
                        t_s, q_s, ql_s, qi_s, p_s, ncol, nlev, p_is_1d, lneige, nbiter,
                    ),
                })
                .map_err(error_to_py)?,
            )
        } else {
            let (t_s, q_s, ql_s, qi_s) = (
                t_b.as_slice().as_f64(),
                q_b.as_slice().as_f64(),
                opt_2d_f64(&ql_b),
                opt_2d_f64(&qi_b),
            );
            OwnedFloatVec::F64(
                detach_scoped(py, || match tc_opt.as_ref() {
                    Some(tc) => fullpos_vertical::ppthpw_with_constants(
                        t_s, q_s, ql_s, qi_s, p_s, ncol, nlev, p_is_1d, lneige, nbiter, tc,
                    ),
                    None => fullpos_vertical::ppthpw(
                        t_s, q_s, ql_s, qi_s, p_s, ncol, nlev, p_is_1d, lneige, nbiter,
                    ),
                })
                .map_err(error_to_py)?,
            )
        };
        into_pyarray_float_2d(py, out, ncol, nlev)
    }
}

/// Diagnose CAPE, CIN, LCL, LFC, EL, TCVS, and MLCAPE via OpenIFS CY49R1 `FPCICA` / `FPCINCAPE`.
///
/// Returns 10-tuple `(cape, cin, lcl_level, lfc_level, el_level, lcl_pressure, lfc_pressure, el_pressure, tcvs, mlcape)`.
#[pyfunction]
#[pyo3(signature = (
    temperature,
    specific_humidity,
    pressure=None,
    ak=None,
    bk=None,
    ps=None,
    cape_type=2,
    ldmul=true,
    pentra=0.0,
    pmldep=5000.0,
    ncapeiter=5,
    ntcvim=1,
    gcapepsd=0.65,
    ncapepsd=None,
    ladae=false,
    gcapemin=1.0,
    gcinmax=0.0,
    gmiscinv=0.0,
    lneige=true,
    t_cls=None,
    p_cls=None,
    rh_cls=None,
    klevst=None,
    constants=None,
    bounds=None
))]
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn diagnose_cape_cin<'py>(
    py: Python<'py>,
    temperature: &Bound<'py, PyAny>,
    specific_humidity: &Bound<'py, PyAny>,
    pressure: Option<&Bound<'py, PyAny>>,
    ak: Option<&Bound<'py, PyAny>>,
    bk: Option<&Bound<'py, PyAny>>,
    ps: Option<&Bound<'py, PyAny>>,
    cape_type: i32,
    ldmul: bool,
    pentra: f64,
    pmldep: f64,
    ncapeiter: usize,
    ntcvim: usize,
    gcapepsd: f64,
    ncapepsd: Option<usize>,
    ladae: bool,
    gcapemin: f64,
    gcinmax: f64,
    gmiscinv: f64,
    lneige: bool,
    t_cls: Option<&Bound<'py, PyAny>>,
    p_cls: Option<&Bound<'py, PyAny>>,
    rh_cls: Option<&Bound<'py, PyAny>>,
    klevst: Option<i32>,
    constants: Option<&Bound<'py, PyAny>>,
    bounds: Option<&Bound<'py, PyAny>>,
) -> PyResult<(
    Bound<'py, PyAny>,
    Bound<'py, PyAny>,
    Bound<'py, PyAny>,
    Bound<'py, PyAny>,
    Bound<'py, PyAny>,
    Bound<'py, PyAny>,
    Bound<'py, PyAny>,
    Bound<'py, PyAny>,
    Bound<'py, PyAny>,
    Bound<'py, PyAny>,
)> {
    let tc_opt = extract_constants(py, constants)?;
    let cape_bounds = cape_bounds_from_opt(py, bounds)?;
    let has_hybrid = check_pressure_or_hybrid_flag(pressure, ak, bk, ps, "diagnose_cape_cin")?;

    let cfg = fullpos_vertical::CapeConfig {
        cape_type,
        ldmul,
        pentra,
        pmldep,
        ncapeiter,
        ntcvim,
        gcapepsd,
        ncapepsd,
        ladae,
        gcapemin,
        gcinmax,
        gmiscinv,
        lneige,
    };

    let has_cls = matches!(t_cls, Some(o) if !o.is_none())
        || matches!(p_cls, Some(o) if !o.is_none())
        || matches!(rh_cls, Some(o) if !o.is_none());
    let cls_bufs = if has_cls {
        let tc = t_cls.filter(|o| !o.is_none()).ok_or_else(|| {
            value_err("CLS mode requires t_cls, p_cls, and rh_cls together".to_owned())
        })?;
        let pc = p_cls.filter(|o| !o.is_none()).ok_or_else(|| {
            value_err("CLS mode requires t_cls, p_cls, and rh_cls together".to_owned())
        })?;
        let rc = rh_cls.filter(|o| !o.is_none()).ok_or_else(|| {
            value_err("CLS mode requires t_cls, p_cls, and rh_cls together".to_owned())
        })?;
        Some((
            borrow_1d::<f64>(py, tc, "t_cls", "float64")?,
            borrow_1d::<f64>(py, pc, "p_cls", "float64")?,
            borrow_1d::<f64>(py, rc, "rh_cls", "float64")?,
        ))
    } else {
        None
    };
    let cls_slices = cls_bufs
        .as_ref()
        .map(|(a, b, c)| (a.as_slice(), b.as_slice(), c.as_slice()));

    let use_f32 = is_f32_ndim(py, temperature, 2) && is_f32_ndim(py, specific_humidity, 2);

    if has_hybrid {
        if klevst.is_some() {
            return Err(value_err(
                "explicit `klevst` single-level fpcincape mode requires explicit `pressure`"
                    .to_owned(),
            ));
        }
        let (ak_b, bk_b, ps_b) = extract_hybrid_args(py, ak, bk, ps, "diagnose_cape_cin")?;
        let (ak_s, bk_s, ps_s) = (ak_b.as_slice(), bk_b.as_slice(), ps_b.as_slice());
        let t_b = borrow_float_2d_c(py, temperature, "temperature", use_f32)?;
        let (ncol, nlev) = t_b.shape();
        let q_b = borrow_float_2d_c_checked(
            py,
            specific_humidity,
            "specific_humidity",
            (ncol, nlev),
            use_f32,
        )?;
        Ok(dispatch_cape_result!(py, use_f32, t_b, q_b, |t_s, q_s| {
            fullpos_vertical::fpcica_hybrid_with_config_and_bounds(
                t_s,
                q_s,
                ncol,
                nlev,
                ak_s,
                bk_s,
                ps_s,
                cls_slices,
                &cfg,
                tc_opt.as_ref(),
                &cape_bounds,
            )
        }))
    } else {
        let (p_is_1d, d0, d1, p_buf) = extract_pressure_1d_or_2d(py, pressure.unwrap())?;
        let p_s = p_buf.as_slice();
        let t_b = borrow_float_2d_c(py, temperature, "temperature", use_f32)?;
        let (ncol, nlev) = t_b.shape();
        let q_b = borrow_float_2d_c_checked(
            py,
            specific_humidity,
            "specific_humidity",
            (ncol, nlev),
            use_f32,
        )?;
        check_pressure_1d_or_2d(p_is_1d, d0, d1, ncol, nlev)?;
        Ok(dispatch_cape_result!(py, use_f32, t_b, q_b, |t_s, q_s| {
            match klevst {
                Some(k) => fullpos_vertical::fpcincape_with_config_and_bounds(
                    t_s,
                    q_s,
                    p_s,
                    ncol,
                    nlev,
                    p_is_1d,
                    k,
                    &cfg,
                    tc_opt.as_ref(),
                    &cape_bounds,
                ),
                None => fullpos_vertical::fpcica_with_config_and_bounds(
                    t_s,
                    q_s,
                    p_s,
                    ncol,
                    nlev,
                    p_is_1d,
                    cls_slices,
                    &cfg,
                    tc_opt.as_ref(),
                    &cape_bounds,
                ),
            }
        }))
    }
}

/// Diagnose Storm-Relative Helicity (`FPSRH`) & storm motion (`FPSTRMM` / Bunkers / explicit).
///
/// Returns `(srh, storm_u, storm_v)`.
#[pyfunction]
#[pyo3(signature = (
    u,
    v,
    orography_geopotential,
    temperature=None,
    specific_humidity=None,
    ak=None,
    bk=None,
    ps=None,
    geopotential=None,
    pressure=None,
    delp_neg=None,
    top_height_m=3000.0,
    storm_motion="fpstrmm",
    storm_motion_height_m=6000.0,
    storm_u=None,
    storm_v=None,
    constants=None,
    storm_deviation=7.5
))]
#[allow(clippy::too_many_arguments)]
fn diagnose_srh<'py>(
    py: Python<'py>,
    u: &Bound<'py, PyAny>,
    v: &Bound<'py, PyAny>,
    orography_geopotential: &Bound<'py, PyAny>,
    temperature: Option<&Bound<'py, PyAny>>,
    specific_humidity: Option<&Bound<'py, PyAny>>,
    ak: Option<&Bound<'py, PyAny>>,
    bk: Option<&Bound<'py, PyAny>>,
    ps: Option<&Bound<'py, PyAny>>,
    geopotential: Option<&Bound<'py, PyAny>>,
    pressure: Option<&Bound<'py, PyAny>>,
    delp_neg: Option<&Bound<'py, PyAny>>,
    top_height_m: f64,
    storm_motion: &str,
    storm_motion_height_m: f64,
    storm_u: Option<&Bound<'py, PyAny>>,
    storm_v: Option<&Bound<'py, PyAny>>,
    constants: Option<&Bound<'py, PyAny>>,
    storm_deviation: f64,
) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>, Bound<'py, PyAny>)> {
    if !storm_deviation.is_finite() || storm_deviation < 0.0 {
        return Err(value_err(format!(
            "storm_deviation must be finite and >= 0.0, got {storm_deviation}"
        )));
    }
    let tc_opt = extract_constants(py, constants)?;
    let mode = match storm_motion.trim().to_ascii_lowercase().as_str() {
        "fpstrmm" | "mean" | "openifs" => fullpos_vertical::StormMotionMode::Fpstrmm {
            top_height_m: storm_motion_height_m,
        },
        "bunkers" | "bunkers_right" | "right" => fullpos_vertical::StormMotionMode::BunkersRight,
        "bunkers_left" | "left" => fullpos_vertical::StormMotionMode::BunkersLeft,
        "explicit" => fullpos_vertical::StormMotionMode::Explicit,
        other => {
            return Err(value_err(format!(
                "unsupported storm_motion {other:?} (expected 'fpstrmm', 'bunkers_right', 'bunkers_left', or 'explicit')"
            )));
        }
    };

    let orog_b = borrow_1d::<f64>(
        py,
        orography_geopotential,
        "orography_geopotential",
        "float64",
    )?;
    let su_b = extract_opt_1d_f64(py, storm_u, "storm_u")?;
    let sv_b = extract_opt_1d_f64(py, storm_v, "storm_v")?;
    let orog_s = orog_b.as_slice();
    let su_s = su_b.as_ref().map(Buf1D::as_slice);
    let sv_s = sv_b.as_ref().map(Buf1D::as_slice);

    let has_geop = matches!(geopotential, Some(o) if !o.is_none());
    let has_hybrid = matches!(ak, Some(a) if !a.is_none())
        || matches!(bk, Some(b) if !b.is_none())
        || matches!(ps, Some(p) if !p.is_none());
    if has_geop == has_hybrid {
        return Err(value_err(
            "diagnose_srh requires either `geopotential` OR hybrid (`temperature`, `ak`, `bk`, `ps`), not both/neither".to_owned(),
        ));
    }

    let use_f32 = is_f32_ndim(py, u, 2)
        && is_f32_ndim(py, v, 2)
        && is_f32_opt_ndim(py, temperature, 2)
        && is_f32_opt_ndim(py, specific_humidity, 2);

    let triple = if has_hybrid {
        let t_obj = temperature.filter(|o| !o.is_none()).ok_or_else(|| {
            value_err("diagnose_srh hybrid mode requires `temperature`".to_owned())
        })?;
        let (ak_b, bk_b, ps_b) = extract_hybrid_args(py, ak, bk, ps, "diagnose_srh")?;
        let (ak_s, bk_s, ps_s) = (ak_b.as_slice(), bk_b.as_slice(), ps_b.as_slice());
        let u_b = borrow_float_2d_c(py, u, "u", use_f32)?;
        let (ncol, nlev) = u_b.shape();
        let v_b = borrow_float_2d_c_checked(py, v, "v", (ncol, nlev), use_f32)?;
        let t_b = borrow_float_2d_c_checked(py, t_obj, "temperature", (ncol, nlev), use_f32)?;
        let q_b = borrow_opt_float_2d_c_checked(
            py,
            specific_humidity,
            "specific_humidity",
            (ncol, nlev),
            use_f32,
        )?;
        if use_f32 {
            let (u_s, v_s, t_s, q_s) = (
                u_b.as_slice().as_f32(),
                v_b.as_slice().as_f32(),
                t_b.as_slice().as_f32(),
                opt_2d_f32(&q_b),
            );
            let res = detach_scoped(py, || {
                fullpos_vertical::diagnose_srh_hybrid_with_options(
                    u_s,
                    v_s,
                    t_s,
                    q_s,
                    ncol,
                    nlev,
                    ak_s,
                    bk_s,
                    ps_s,
                    orog_s,
                    top_height_m,
                    mode,
                    su_s,
                    sv_s,
                    tc_opt.as_ref(),
                    storm_deviation,
                )
            })
            .map_err(error_to_py)?;
            (
                OwnedFloatVec::F32(res.srh),
                OwnedFloatVec::F32(res.storm_u),
                OwnedFloatVec::F32(res.storm_v),
            )
        } else {
            let (u_s, v_s, t_s, q_s) = (
                u_b.as_slice().as_f64(),
                v_b.as_slice().as_f64(),
                t_b.as_slice().as_f64(),
                opt_2d_f64(&q_b),
            );
            let res = detach_scoped(py, || {
                fullpos_vertical::diagnose_srh_hybrid_with_options(
                    u_s,
                    v_s,
                    t_s,
                    q_s,
                    ncol,
                    nlev,
                    ak_s,
                    bk_s,
                    ps_s,
                    orog_s,
                    top_height_m,
                    mode,
                    su_s,
                    sv_s,
                    tc_opt.as_ref(),
                    storm_deviation,
                )
            })
            .map_err(error_to_py)?;
            (
                OwnedFloatVec::F64(res.srh),
                OwnedFloatVec::F64(res.storm_u),
                OwnedFloatVec::F64(res.storm_v),
            )
        }
    } else {
        let g_b = borrow_2d_c::<f64>(py, geopotential.unwrap(), "geopotential", "float64")?;
        let (gn, gl) = g_b.shape();
        let p_b = borrow_opt_2d_c_checked::<f64>(py, pressure, "pressure", "float64", (gn, gl))?;
        let dp_b = borrow_opt_2d_c_checked::<f64>(py, delp_neg, "delp_neg", "float64", (gn, gl))?;
        let g_s = g_b.as_slice();
        let p_s = p_b.as_ref().map(Buf2D::as_slice);
        let dp_s = dp_b.as_ref().map(Buf2D::as_slice);
        let u_b = borrow_float_2d_c(py, u, "u", use_f32)?;
        let (ncol, nlev) = u_b.shape();
        let v_b = borrow_float_2d_c_checked(py, v, "v", (ncol, nlev), use_f32)?;
        check_shape_2d((ncol, nlev), (gn, gl), "geopotential")?;
        if use_f32 {
            let (u_s, v_s) = (u_b.as_slice().as_f32(), v_b.as_slice().as_f32());
            let res = detach_scoped(py, || {
                fullpos_vertical::diagnose_srh_geopotential_with_options(
                    u_s,
                    v_s,
                    g_s,
                    orog_s,
                    p_s,
                    dp_s,
                    ncol,
                    nlev,
                    top_height_m,
                    mode,
                    su_s,
                    sv_s,
                    tc_opt.as_ref(),
                    storm_deviation,
                )
            })
            .map_err(error_to_py)?;
            (
                OwnedFloatVec::F32(res.srh),
                OwnedFloatVec::F32(res.storm_u),
                OwnedFloatVec::F32(res.storm_v),
            )
        } else {
            let (u_s, v_s) = (u_b.as_slice().as_f64(), v_b.as_slice().as_f64());
            let res = detach_scoped(py, || {
                fullpos_vertical::diagnose_srh_geopotential_with_options(
                    u_s,
                    v_s,
                    g_s,
                    orog_s,
                    p_s,
                    dp_s,
                    ncol,
                    nlev,
                    top_height_m,
                    mode,
                    su_s,
                    sv_s,
                    tc_opt.as_ref(),
                    storm_deviation,
                )
            })
            .map_err(error_to_py)?;
            (
                OwnedFloatVec::F64(res.srh),
                OwnedFloatVec::F64(res.storm_u),
                OwnedFloatVec::F64(res.storm_v),
            )
        }
    };
    Ok(pack_srh_triple(py, triple))
}

/// Interpolate fields `(ncol, nlev)` to constant pressure levels with OpenIFS `PP2DINT`.
#[pyfunction]
#[pyo3(signature = (values, ak, bk, ps, levels, log_pressure=false))]
fn pressure_pp2dint<'py>(
    py: Python<'py>,
    values: &Bound<'py, PyAny>,
    ak: &Bound<'py, PyAny>,
    bk: &Bound<'py, PyAny>,
    ps: &Bound<'py, PyAny>,
    levels: &Bound<'py, PyAny>,
    log_pressure: bool,
) -> PyResult<Bound<'py, PyAny>> {
    let (ak_b, bk_b, ps_b, lv_b) = extract_hybrid_4(py, ak, bk, ps, levels, "levels")?;
    let (ak_s, bk_s, ps_s, lv_s) = (
        ak_b.as_slice(),
        bk_b.as_slice(),
        ps_b.as_slice(),
        lv_b.as_slice(),
    );
    let nout = lv_s.len();
    let v_b = borrow_float_2d_c(py, values, "values", is_f32_ndim(py, values, 2))?;
    let (ncol, nlev) = v_b.shape();
    let out = dispatch_float_vec!(py, v_b.as_slice(), |v_s| {
        fullpos_vertical::pressure_pp2dint(v_s, ncol, nlev, ak_s, bk_s, ps_s, lv_s, log_pressure)
    });
    into_pyarray_float_2d(py, out, ncol, nout)
}

/// Interpolate fields `(ncol, nlev)` to per-column target pressures `(ncol, nout)` with `PP2DINT`.
#[pyfunction]
#[pyo3(signature = (values, ak, bk, ps, targets, log_pressure=false))]
fn column_pressure_pp2dint<'py>(
    py: Python<'py>,
    values: &Bound<'py, PyAny>,
    ak: &Bound<'py, PyAny>,
    bk: &Bound<'py, PyAny>,
    ps: &Bound<'py, PyAny>,
    targets: &Bound<'py, PyAny>,
    log_pressure: bool,
) -> PyResult<Bound<'py, PyAny>> {
    let (ak_b, bk_b, ps_b, tgt_b) = extract_column_targets(py, ak, bk, ps, targets)?;
    let (tncol, nout) = tgt_b.shape();
    let (ak_s, bk_s, ps_s, tgt_s) = (
        ak_b.as_slice(),
        bk_b.as_slice(),
        ps_b.as_slice(),
        tgt_b.as_slice(),
    );
    let v_b = borrow_float_2d_c(py, values, "values", is_f32_ndim(py, values, 2))?;
    let (ncol, nlev) = v_b.shape();
    check_targets_ncol(tncol, ncol, "values")?;
    let out = dispatch_float_vec!(py, v_b.as_slice(), |v_s| {
        fullpos_vertical::column_pressure_pp2dint(
            v_s,
            ncol,
            nlev,
            nout,
            ak_s,
            bk_s,
            ps_s,
            tgt_s,
            log_pressure,
        )
    });
    into_pyarray_float_2d(py, out, ncol, nout)
}

/// Cap specific humidity at saturation (`FPSATURCAP`) on explicit 1D or 2D pressure levels.
#[pyfunction]
#[pyo3(signature = (temperature, specific_humidity, pressure, constants=None))]
fn cap_saturation_humidity<'py>(
    py: Python<'py>,
    temperature: &Bound<'py, PyAny>,
    specific_humidity: &Bound<'py, PyAny>,
    pressure: &Bound<'py, PyAny>,
    constants: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyAny>> {
    let tc_opt = extract_constants(py, constants)?;
    let use_f32 = is_f32_ndim(py, temperature, 2) && is_f32_ndim(py, specific_humidity, 2);
    let t_b = borrow_float_2d_c(py, temperature, "temperature", use_f32)?;
    let (ncol, nlev) = t_b.shape();
    let q_b = borrow_float_2d_c_checked(
        py,
        specific_humidity,
        "specific_humidity",
        (ncol, nlev),
        use_f32,
    )?;
    let (p_1d, p_b) = extract_validated_pressure_1d_or_2d(py, pressure, ncol, nlev)?;
    let p_s = p_b.as_slice();
    let out = dispatch_float_2vec!(py, t_b.as_slice(), q_b.as_slice(), |t_s, q_s| {
        match tc_opt.as_ref() {
            Some(tc) => fullpos_vertical::cap_saturation_humidity_with_constants(
                t_s, q_s, p_s, ncol, nlev, p_1d, tc,
            ),
            None => fullpos_vertical::cap_saturation_humidity(t_s, q_s, p_s, ncol, nlev, p_1d),
        }
    });
    into_pyarray_float_2d(py, out, ncol, nlev)
}

/// Cap specific humidity at saturation (`FPSATURCAP`) directly on hybrid `(ak, bk, ps)` model levels.
#[pyfunction]
#[pyo3(signature = (temperature, specific_humidity, ak, bk, ps, constants=None))]
#[allow(clippy::too_many_arguments)]
fn cap_saturation_humidity_hybrid<'py>(
    py: Python<'py>,
    temperature: &Bound<'py, PyAny>,
    specific_humidity: &Bound<'py, PyAny>,
    ak: &Bound<'py, PyAny>,
    bk: &Bound<'py, PyAny>,
    ps: &Bound<'py, PyAny>,
    constants: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyAny>> {
    let tc_opt = extract_constants(py, constants)?;
    let ak_b = borrow_1d::<f64>(py, ak, "ak", "float64")?;
    let bk_b = borrow_1d::<f64>(py, bk, "bk", "float64")?;
    let ps_b = borrow_1d::<f64>(py, ps, "ps", "float64")?;
    let (ak_s, bk_s, ps_s) = (ak_b.as_slice(), bk_b.as_slice(), ps_b.as_slice());

    let use_f32 = is_f32_ndim(py, temperature, 2) && is_f32_ndim(py, specific_humidity, 2);
    let t_b = borrow_float_2d_c(py, temperature, "temperature", use_f32)?;
    let (ncol, nlev) = t_b.shape();
    let q_b = borrow_float_2d_c_checked(
        py,
        specific_humidity,
        "specific_humidity",
        (ncol, nlev),
        use_f32,
    )?;
    let out = dispatch_float_2vec!(py, t_b.as_slice(), q_b.as_slice(), |t_s, q_s| {
        match tc_opt.as_ref() {
            Some(tc) => fullpos_vertical::cap_saturation_humidity_hybrid_with_constants(
                t_s, q_s, ncol, nlev, ak_s, bk_s, ps_s, tc,
            ),
            None => fullpos_vertical::cap_saturation_humidity_hybrid(
                t_s, q_s, ncol, nlev, ak_s, bk_s, ps_s,
            ),
        }
    });
    into_pyarray_float_2d(py, out, ncol, nlev)
}

/// Diagnose equivalent potential temperature (`GPEPT`) on explicit 1D or 2D pressure levels.
#[pyfunction]
#[pyo3(signature = (temperature, pressure, theta=None, lneige=true, constants=None))]
fn gpept<'py>(
    py: Python<'py>,
    temperature: &Bound<'py, PyAny>,
    pressure: &Bound<'py, PyAny>,
    theta: Option<&Bound<'py, PyAny>>,
    lneige: bool,
    constants: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyAny>> {
    let tc_opt = extract_constants(py, constants)?;
    let use_f32 = is_f32_ndim(py, temperature, 2) && is_f32_opt_ndim(py, theta, 2);
    let t_b = borrow_float_2d_c(py, temperature, "temperature", use_f32)?;
    let (ncol, nlev) = t_b.shape();
    let th_b = borrow_opt_float_2d_c_checked(py, theta, "theta", (ncol, nlev), use_f32)?;
    let (p_1d, p_b) = extract_validated_pressure_1d_or_2d(py, pressure, ncol, nlev)?;
    let p_s = p_b.as_slice();
    let out = if use_f32 {
        let (t_s, th_s) = (t_b.as_slice().as_f32(), opt_2d_f32(&th_b));
        OwnedFloatVec::F32(
            detach_scoped(py, || match tc_opt.as_ref() {
                Some(tc) => fullpos_vertical::gpept_with_constants(
                    t_s, p_s, th_s, ncol, nlev, p_1d, lneige, tc,
                ),
                None => fullpos_vertical::gpept(t_s, p_s, th_s, ncol, nlev, p_1d, lneige),
            })
            .map_err(error_to_py)?,
        )
    } else {
        let (t_s, th_s) = (t_b.as_slice().as_f64(), opt_2d_f64(&th_b));
        OwnedFloatVec::F64(
            detach_scoped(py, || match tc_opt.as_ref() {
                Some(tc) => fullpos_vertical::gpept_with_constants(
                    t_s, p_s, th_s, ncol, nlev, p_1d, lneige, tc,
                ),
                None => fullpos_vertical::gpept(t_s, p_s, th_s, ncol, nlev, p_1d, lneige),
            })
            .map_err(error_to_py)?,
        )
    };
    into_pyarray_float_2d(py, out, ncol, nlev)
}

/// Diagnose equivalent potential temperature (`GPEPT`) directly on hybrid `(ak, bk, ps)` model levels.
#[pyfunction]
#[pyo3(signature = (temperature, ak, bk, ps, theta=None, lneige=true, constants=None))]
#[allow(clippy::too_many_arguments)]
fn gpept_hybrid<'py>(
    py: Python<'py>,
    temperature: &Bound<'py, PyAny>,
    ak: &Bound<'py, PyAny>,
    bk: &Bound<'py, PyAny>,
    ps: &Bound<'py, PyAny>,
    theta: Option<&Bound<'py, PyAny>>,
    lneige: bool,
    constants: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyAny>> {
    let tc_opt = extract_constants(py, constants)?;
    let ak_b = borrow_1d::<f64>(py, ak, "ak", "float64")?;
    let bk_b = borrow_1d::<f64>(py, bk, "bk", "float64")?;
    let ps_b = borrow_1d::<f64>(py, ps, "ps", "float64")?;
    let (ak_s, bk_s, ps_s) = (ak_b.as_slice(), bk_b.as_slice(), ps_b.as_slice());

    let use_f32 = is_f32_ndim(py, temperature, 2) && is_f32_opt_ndim(py, theta, 2);
    let t_b = borrow_float_2d_c(py, temperature, "temperature", use_f32)?;
    let (ncol, nlev) = t_b.shape();
    let th_b = borrow_opt_float_2d_c_checked(py, theta, "theta", (ncol, nlev), use_f32)?;
    let out = if use_f32 {
        let (t_s, th_s) = (t_b.as_slice().as_f32(), opt_2d_f32(&th_b));
        OwnedFloatVec::F32(
            detach_scoped(py, || match tc_opt.as_ref() {
                Some(tc) => fullpos_vertical::gpept_hybrid_with_constants(
                    t_s, th_s, ncol, nlev, ak_s, bk_s, ps_s, lneige, tc,
                ),
                None => {
                    fullpos_vertical::gpept_hybrid(t_s, th_s, ncol, nlev, ak_s, bk_s, ps_s, lneige)
                }
            })
            .map_err(error_to_py)?,
        )
    } else {
        let (t_s, th_s) = (t_b.as_slice().as_f64(), opt_2d_f64(&th_b));
        OwnedFloatVec::F64(
            detach_scoped(py, || match tc_opt.as_ref() {
                Some(tc) => fullpos_vertical::gpept_hybrid_with_constants(
                    t_s, th_s, ncol, nlev, ak_s, bk_s, ps_s, lneige, tc,
                ),
                None => {
                    fullpos_vertical::gpept_hybrid(t_s, th_s, ncol, nlev, ak_s, bk_s, ps_s, lneige)
                }
            })
            .map_err(error_to_py)?,
        )
    };
    into_pyarray_float_2d(py, out, ncol, nlev)
}

/// Diagnose isobaric equivalent temperature (`GPIET`) on explicit 1D or 2D pressure levels.
#[pyfunction]
#[pyo3(signature = (temperature, specific_humidity, pressure, cp=None, lneige=true, constants=None))]
fn gpiet<'py>(
    py: Python<'py>,
    temperature: &Bound<'py, PyAny>,
    specific_humidity: &Bound<'py, PyAny>,
    pressure: &Bound<'py, PyAny>,
    cp: Option<&Bound<'py, PyAny>>,
    lneige: bool,
    constants: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyAny>> {
    let tc_opt = extract_constants(py, constants)?;
    let use_f32 = is_f32_ndim(py, temperature, 2)
        && is_f32_ndim(py, specific_humidity, 2)
        && is_f32_opt_ndim(py, cp, 2);
    let t_b = borrow_float_2d_c(py, temperature, "temperature", use_f32)?;
    let (ncol, nlev) = t_b.shape();
    let q_b = borrow_float_2d_c_checked(
        py,
        specific_humidity,
        "specific_humidity",
        (ncol, nlev),
        use_f32,
    )?;
    let cp_b = borrow_opt_float_2d_c_checked(py, cp, "cp", (ncol, nlev), use_f32)?;
    let (p_1d, p_b) = extract_validated_pressure_1d_or_2d(py, pressure, ncol, nlev)?;
    let p_s = p_b.as_slice();
    let out = if use_f32 {
        let (t_s, q_s, cp_s) = (
            t_b.as_slice().as_f32(),
            q_b.as_slice().as_f32(),
            opt_2d_f32(&cp_b),
        );
        OwnedFloatVec::F32(
            detach_scoped(py, || match tc_opt.as_ref() {
                Some(tc) => fullpos_vertical::gpiet_with_constants(
                    t_s, q_s, p_s, cp_s, ncol, nlev, p_1d, lneige, tc,
                ),
                None => fullpos_vertical::gpiet(t_s, q_s, p_s, cp_s, ncol, nlev, p_1d, lneige),
            })
            .map_err(error_to_py)?,
        )
    } else {
        let (t_s, q_s, cp_s) = (
            t_b.as_slice().as_f64(),
            q_b.as_slice().as_f64(),
            opt_2d_f64(&cp_b),
        );
        OwnedFloatVec::F64(
            detach_scoped(py, || match tc_opt.as_ref() {
                Some(tc) => fullpos_vertical::gpiet_with_constants(
                    t_s, q_s, p_s, cp_s, ncol, nlev, p_1d, lneige, tc,
                ),
                None => fullpos_vertical::gpiet(t_s, q_s, p_s, cp_s, ncol, nlev, p_1d, lneige),
            })
            .map_err(error_to_py)?,
        )
    };
    into_pyarray_float_2d(py, out, ncol, nlev)
}

/// Diagnose isobaric equivalent temperature (`GPIET`) directly on hybrid `(ak, bk, ps)` model levels.
#[pyfunction]
#[pyo3(signature = (temperature, specific_humidity, ak, bk, ps, cp=None, lneige=true, constants=None))]
#[allow(clippy::too_many_arguments)]
fn gpiet_hybrid<'py>(
    py: Python<'py>,
    temperature: &Bound<'py, PyAny>,
    specific_humidity: &Bound<'py, PyAny>,
    ak: &Bound<'py, PyAny>,
    bk: &Bound<'py, PyAny>,
    ps: &Bound<'py, PyAny>,
    cp: Option<&Bound<'py, PyAny>>,
    lneige: bool,
    constants: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyAny>> {
    let tc_opt = extract_constants(py, constants)?;
    let ak_b = borrow_1d::<f64>(py, ak, "ak", "float64")?;
    let bk_b = borrow_1d::<f64>(py, bk, "bk", "float64")?;
    let ps_b = borrow_1d::<f64>(py, ps, "ps", "float64")?;
    let (ak_s, bk_s, ps_s) = (ak_b.as_slice(), bk_b.as_slice(), ps_b.as_slice());

    let use_f32 = is_f32_ndim(py, temperature, 2)
        && is_f32_ndim(py, specific_humidity, 2)
        && is_f32_opt_ndim(py, cp, 2);
    let t_b = borrow_float_2d_c(py, temperature, "temperature", use_f32)?;
    let (ncol, nlev) = t_b.shape();
    let q_b = borrow_float_2d_c_checked(
        py,
        specific_humidity,
        "specific_humidity",
        (ncol, nlev),
        use_f32,
    )?;
    let cp_b = borrow_opt_float_2d_c_checked(py, cp, "cp", (ncol, nlev), use_f32)?;
    let out = if use_f32 {
        let (t_s, q_s, cp_s) = (
            t_b.as_slice().as_f32(),
            q_b.as_slice().as_f32(),
            opt_2d_f32(&cp_b),
        );
        OwnedFloatVec::F32(
            detach_scoped(py, || match tc_opt.as_ref() {
                Some(tc) => fullpos_vertical::gpiet_hybrid_with_constants(
                    t_s, q_s, cp_s, ncol, nlev, ak_s, bk_s, ps_s, lneige, tc,
                ),
                None => fullpos_vertical::gpiet_hybrid(
                    t_s, q_s, cp_s, ncol, nlev, ak_s, bk_s, ps_s, lneige,
                ),
            })
            .map_err(error_to_py)?,
        )
    } else {
        let (t_s, q_s, cp_s) = (
            t_b.as_slice().as_f64(),
            q_b.as_slice().as_f64(),
            opt_2d_f64(&cp_b),
        );
        OwnedFloatVec::F64(
            detach_scoped(py, || match tc_opt.as_ref() {
                Some(tc) => fullpos_vertical::gpiet_hybrid_with_constants(
                    t_s, q_s, cp_s, ncol, nlev, ak_s, bk_s, ps_s, lneige, tc,
                ),
                None => fullpos_vertical::gpiet_hybrid(
                    t_s, q_s, cp_s, ncol, nlev, ak_s, bk_s, ps_s, lneige,
                ),
            })
            .map_err(error_to_py)?,
        )
    };
    into_pyarray_float_2d(py, out, ncol, nlev)
}

/// Convert temperature <-> virtual temperature (`CTVTOT`) for arbitrary matching N-D arrays.
#[pyfunction]
#[pyo3(signature = (temperature, specific_humidity, to_virtual=true, constants=None))]
fn ctvtot<'py>(
    py: Python<'py>,
    temperature: &Bound<'py, PyAny>,
    specific_humidity: &Bound<'py, PyAny>,
    to_virtual: bool,
    constants: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyAny>> {
    let tc_opt = extract_constants(py, constants)?;
    let use_f32 = is_f32_ndarray(py, temperature) && is_f32_ndarray(py, specific_humidity);
    let t_b = borrow_float_nd_c(py, temperature, "temperature", use_f32)?;
    let q_b = borrow_float_nd_c(py, specific_humidity, "specific_humidity", use_f32)?;
    let t_shape = t_b.shape();
    let q_shape = q_b.shape();
    if t_shape != q_shape {
        return Err(value_err(format!(
            "specific_humidity shape {q_shape:?} must match temperature shape {t_shape:?}"
        )));
    }
    let out = dispatch_float_2vec!(py, t_b.as_slice(), q_b.as_slice(), |t_s, q_s| {
        match tc_opt.as_ref() {
            Some(tc) => fullpos_vertical::ctvtot_with_constants(t_s, q_s, to_virtual, tc),
            None => fullpos_vertical::ctvtot(t_s, q_s, to_virtual),
        }
    });
    into_pyarray_float_dyn(py, out, t_shape)
}

/// Register all 39 vertical `_vertical_native` functions onto `fullpos._fullpos_rs`.
pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(pressure_ppq, m)?)?;
    m.add_function(wrap_pyfunction!(pressure_ppt, m)?)?;
    m.add_function(wrap_pyfunction!(pressure_ppuv, m)?)?;
    m.add_function(wrap_pyfunction!(pressure_pp2dint, m)?)?;
    m.add_function(wrap_pyfunction!(apache_pressure_interpolate, m)?)?;
    m.add_function(wrap_pyfunction!(column_pressure_ppq, m)?)?;
    m.add_function(wrap_pyfunction!(column_pressure_ppt, m)?)?;
    m.add_function(wrap_pyfunction!(column_pressure_ppuv, m)?)?;
    m.add_function(wrap_pyfunction!(column_pressure_pp2dint, m)?)?;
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
    m.add_function(wrap_pyfunction!(seapre_level_search, m)?)?;
    m.add_function(wrap_pyfunction!(diagnose_tropopause_pressure, m)?)?;
    m.add_function(wrap_pyfunction!(pressure_ppvvel, m)?)?;
    m.add_function(wrap_pyfunction!(column_pressure_ppvvel, m)?)?;
    m.add_function(wrap_pyfunction!(convert_vertical_velocity, m)?)?;
    m.add_function(wrap_pyfunction!(
        diagnose_wet_bulb_potential_temperature,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(diagnose_cape_cin, m)?)?;
    m.add_function(wrap_pyfunction!(diagnose_srh, m)?)?;
    m.add_function(wrap_pyfunction!(cap_saturation_humidity, m)?)?;
    m.add_function(wrap_pyfunction!(cap_saturation_humidity_hybrid, m)?)?;
    m.add_function(wrap_pyfunction!(gpept, m)?)?;
    m.add_function(wrap_pyfunction!(gpept_hybrid, m)?)?;
    m.add_function(wrap_pyfunction!(gpiet, m)?)?;
    m.add_function(wrap_pyfunction!(gpiet_hybrid, m)?)?;
    m.add_function(wrap_pyfunction!(ctvtot, m)?)?;
    Ok(())
}
