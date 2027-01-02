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
    apply_f64_mapping_overrides, apply_f64_usize_mapping_overrides, borrow_1d, borrow_1d_or_2d,
    borrow_float_1d, borrow_float_2d_c, borrow_float_2d_c_checked, borrow_float_nd_c,
    borrow_opt_float_2d_c_checked, check_shape_2d, dispatch_f32_f64, dispatch_float_2pair,
    dispatch_float_2vec, dispatch_float_vec, extract_opt_1d_f64, extract_opt_float_1d,
    into_c_pyarray2, into_pyarray1, into_pyarray_float_1d, into_pyarray_float_2d,
    into_pyarray_float_dyn, is_f32_ndarray, is_f32_ndim, value_err, Buf1D, Buf1Or2D, FfiFloat,
    FloatBuf1D, FloatBuf2D, FloatSlice, OwnedFloatVec,
};
use crate::{detach_scoped, error_to_py, extract_truthy};

// ===========================================================================
// Out-of-line Validation & Marshaling Helpers
// ===========================================================================

trait FloatCast: FfiFloat {
    fn from_slice<'a>(s: FloatSlice<'a>) -> PyResult<&'a [Self]>;
    fn into_owned(v: Vec<Self>) -> OwnedFloatVec;

    #[inline]
    fn from_1d<'a>(b: &'a FloatBuf1D<'_>) -> PyResult<&'a [Self]> {
        Self::from_slice(b.as_slice())
    }

    #[inline]
    fn from_2d<'a>(b: &'a FloatBuf2D<'_>) -> PyResult<&'a [Self]> {
        Self::from_slice(b.as_slice())
    }

    #[inline]
    fn opt_1d<'a>(b: &'a Option<FloatBuf1D<'_>>) -> PyResult<Option<&'a [Self]>> {
        b.as_ref().map(Self::from_1d).transpose()
    }

    #[inline]
    fn opt_2d<'a>(b: &'a Option<FloatBuf2D<'_>>) -> PyResult<Option<&'a [Self]>> {
        b.as_ref().map(Self::from_2d).transpose()
    }
}

impl FloatCast for f32 {
    #[inline]
    fn from_slice<'a>(s: FloatSlice<'a>) -> PyResult<&'a [Self]> {
        s.as_f32().map_err(error_to_py)
    }

    #[inline]
    fn into_owned(v: Vec<Self>) -> OwnedFloatVec {
        OwnedFloatVec::F32(v)
    }
}

impl FloatCast for f64 {
    #[inline]
    fn from_slice<'a>(s: FloatSlice<'a>) -> PyResult<&'a [Self]> {
        s.as_f64().map_err(error_to_py)
    }

    #[inline]
    fn into_owned(v: Vec<Self>) -> OwnedFloatVec {
        OwnedFloatVec::F64(v)
    }
}

#[inline(never)]
fn extract_hybrid_3<'py>(
    py: Python<'py>,
    ak: &Bound<'py, PyAny>,
    bk: &Bound<'py, PyAny>,
    ps: &Bound<'py, PyAny>,
) -> PyResult<(Buf1D<'py, f64>, Buf1D<'py, f64>, Buf1D<'py, f64>)> {
    Ok((
        borrow_1d::<f64>(py, ak, "ak", "float64")?,
        borrow_1d::<f64>(py, bk, "bk", "float64")?,
        borrow_1d::<f64>(py, ps, "ps", "float64")?,
    ))
}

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
    let (ak_b, bk_b, ps_b) = extract_hybrid_3(py, ak, bk, ps)?;
    let fourth_b = borrow_1d::<f64>(py, fourth, fourth_name, "float64")?;
    Ok((ak_b, bk_b, ps_b, fourth_b))
}

#[inline(never)]
#[allow(clippy::type_complexity)]
fn extract_hybrid_targets<'py>(
    py: Python<'py>,
    ak: &Bound<'py, PyAny>,
    bk: &Bound<'py, PyAny>,
    ps: &Bound<'py, PyAny>,
    target_ak: &Bound<'py, PyAny>,
    target_bk: &Bound<'py, PyAny>,
) -> PyResult<(
    Buf1D<'py, f64>,
    Buf1D<'py, f64>,
    Buf1D<'py, f64>,
    Buf1D<'py, f64>,
    Buf1D<'py, f64>,
    usize,
)> {
    let (ak_b, bk_b, ps_b, tak_b) = extract_hybrid_4(py, ak, bk, ps, target_ak, "target_ak")?;
    let tbk_b = borrow_1d::<f64>(py, target_bk, "target_bk", "float64")?;
    let nout = require_target_hybrid_nout(tak_b.as_slice())?;
    Ok((ak_b, bk_b, ps_b, tak_b, tbk_b, nout))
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
    FloatBuf2D<'py>,
)> {
    let (ak_b, bk_b, ps_b) = extract_hybrid_3(py, ak, bk, ps)?;
    let tgt_b = borrow_float_2d_c(py, targets, "targets", is_f32_ndim(py, targets, 2))?;
    Ok((ak_b, bk_b, ps_b, tgt_b))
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
    extract_hybrid_3(py, ak_obj, bk_obj, ps_obj)
}

#[inline(never)]
fn borrow_2d_uv_with<'py>(
    py: Python<'py>,
    u: &Bound<'py, PyAny>,
    v: &Bound<'py, PyAny>,
    use_f32: bool,
) -> PyResult<(FloatBuf2D<'py>, FloatBuf2D<'py>, usize, usize)> {
    let u_b = borrow_float_2d_c(py, u, "u", use_f32)?;
    let (ncol, nlev) = u_b.shape();
    let v_b = borrow_float_2d_c_checked(py, v, "v", (ncol, nlev), use_f32)?;
    Ok((u_b, v_b, ncol, nlev))
}

#[inline(never)]
fn borrow_2d_uv<'py>(
    py: Python<'py>,
    u: &Bound<'py, PyAny>,
    v: &Bound<'py, PyAny>,
) -> PyResult<(FloatBuf2D<'py>, FloatBuf2D<'py>, usize, usize)> {
    let use_f32 = is_f32_ndim(py, u, 2) && is_f32_ndim(py, v, 2);
    borrow_2d_uv_with(py, u, v, use_f32)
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
fn extract_pressure_1d_or_2d_opt<'py>(
    py: Python<'py>,
    pressure: Option<&Bound<'py, PyAny>>,
) -> PyResult<(bool, usize, usize, Buf1Or2D<'py, f64>)> {
    let p_obj = pressure.filter(|o| !o.is_none()).ok_or_else(|| {
        value_err("pressure must be provided when hybrid coordinates are omitted".to_owned())
    })?;
    extract_pressure_1d_or_2d(py, p_obj)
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
fn all_f32_ndim(py: Python<'_>, objs: &[&Bound<'_, PyAny>], ndim: usize) -> bool {
    objs.iter().all(|o| is_f32_ndim(py, o, ndim))
}

#[inline]
fn all_f32_opt_ndim(py: Python<'_>, objs: &[Option<&Bound<'_, PyAny>>], ndim: usize) -> bool {
    objs.iter().all(|o| is_f32_opt_ndim(py, *o, ndim))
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
fn pack_srh_res<'py, T: FfiFloat>(
    py: Python<'py>,
    r: fullpos_vertical::SrhResult<T>,
) -> (Bound<'py, PyAny>, Bound<'py, PyAny>, Bound<'py, PyAny>) {
    (
        into_pyarray1(py, r.srh),
        into_pyarray1(py, r.storm_u),
        into_pyarray1(py, r.storm_v),
    )
}

#[allow(clippy::type_complexity)]
#[inline(never)]
fn pack_tropopause_res<'py, T: FfiFloat>(
    py: Python<'py>,
    r: fullpos_vertical::TropopauseResult<T>,
) -> (
    Bound<'py, PyAny>,
    Bound<'py, PyAny>,
    Bound<'py, PyAny>,
    Option<Bound<'py, PyAny>>,
) {
    (
        into_pyarray1(py, r.level_index),
        into_pyarray1(py, r.pressure),
        into_pyarray1(py, r.temperature),
        r.geopotential.map(|g| into_pyarray1(py, g)),
    )
}

#[allow(clippy::type_complexity)]
#[inline(never)]
fn pack_cape_res<'py, T: FfiFloat>(
    py: Python<'py>,
    r: fullpos_vertical::CapeCinResult<T>,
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
        into_pyarray1(py, r.cape),
        into_pyarray1(py, r.cin),
        into_pyarray1(py, r.lcl_level),
        into_pyarray1(py, r.lfc_level),
        into_pyarray1(py, r.el_level),
        into_pyarray1(py, r.lcl_pressure),
        into_pyarray1(py, r.lfc_pressure),
        into_pyarray1(py, r.el_pressure),
        into_pyarray1(py, r.tcvs),
        into_pyarray1(py, r.mlcape),
    )
}

macro_rules! call_tc {
    ($tc_opt:expr, $with_tc:path, $without_tc:path, ($($arg:expr),* $(,)?)) => {
        match $tc_opt {
            Some(tc) => $with_tc($($arg,)* tc),
            None => $without_tc($($arg),*),
        }
    };
    (detach $py:expr, $tc_opt:expr, $with_tc:path, $without_tc:path, ($($arg:expr),* $(,)?)) => {
        detach_scoped($py, || call_tc!($tc_opt, $with_tc, $without_tc, ($($arg),*)))
            .map_err(error_to_py)?
    };
}

macro_rules! pp_scalar_body {
    (
        $py:expr, $input:expr, $input_name:expr, $ak:expr, $bk:expr, $ps:expr, $levels:expr,
        |$v_s:ident, $ncol:ident, $nlev:ident, $ak_s:ident, $bk_s:ident, $ps_s:ident, $lv_s:ident| $kernel:expr
    ) => {{
        let (ak_b, bk_b, ps_b, lv_b) = extract_hybrid_4($py, $ak, $bk, $ps, $levels, "levels")?;
        let ($ak_s, $bk_s, $ps_s, $lv_s) = (
            ak_b.as_slice(),
            bk_b.as_slice(),
            ps_b.as_slice(),
            lv_b.as_slice(),
        );
        let nout = $lv_s.len();
        let v_b = borrow_float_2d_c($py, $input, $input_name, is_f32_ndim($py, $input, 2))?;
        let ($ncol, $nlev) = v_b.shape();
        let out = dispatch_float_vec!($py, v_b.as_slice(), |$v_s| $kernel);
        into_pyarray_float_2d($py, out, $ncol, nout)
    }};
}

macro_rules! column_pp_scalar_body {
    (
        $py:expr, $input:expr, $input_name:expr, $ak:expr, $bk:expr, $ps:expr, $targets:expr,
        |$v_s:ident, $ncol:ident, $nlev:ident, $nout:ident, $ak_s:ident, $bk_s:ident, $ps_s:ident, $tgt_s:ident| $kernel:expr
    ) => {{
        let (ak_b, bk_b, ps_b, tgt_b) = extract_column_targets($py, $ak, $bk, $ps, $targets)?;
        let (tncol, $nout) = tgt_b.shape();
        let ($ak_s, $bk_s, $ps_s, $tgt_s) = (
            ak_b.as_slice(),
            bk_b.as_slice(),
            ps_b.as_slice(),
            tgt_b.as_slice_ref(),
        );
        let v_b = borrow_float_2d_c($py, $input, $input_name, is_f32_ndim($py, $input, 2))?;
        let ($ncol, $nlev) = v_b.shape();
        check_targets_ncol(tncol, $ncol, $input_name)?;
        let out = dispatch_float_vec!($py, v_b.as_slice(), |$v_s| $kernel);
        into_pyarray_float_2d($py, out, $ncol, $nout)
    }};
}

macro_rules! hybrid_pp_scalar_body {
    (
        $py:expr, $input:expr, $ak:expr, $bk:expr, $ps:expr, $tak:expr, $tbk:expr,
        |$v_s:ident, $ncol:ident, $nlev:ident, $ak_s:ident, $bk_s:ident, $ps_s:ident, $tak_s:ident, $tbk_s:ident| $kernel:expr
    ) => {{
        let (ak_b, bk_b, ps_b, tak_b, tbk_b, nout) =
            extract_hybrid_targets($py, $ak, $bk, $ps, $tak, $tbk)?;
        let ($ak_s, $bk_s, $ps_s, $tak_s, $tbk_s) = (
            ak_b.as_slice(),
            bk_b.as_slice(),
            ps_b.as_slice(),
            tak_b.as_slice(),
            tbk_b.as_slice(),
        );
        let v_b = borrow_float_2d_c($py, $input, "values", is_f32_ndim($py, $input, 2))?;
        let ($ncol, $nlev) = v_b.shape();
        let out = dispatch_float_vec!($py, v_b.as_slice(), |$v_s| $kernel);
        into_pyarray_float_2d($py, out, $ncol, nout)
    }};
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
    pp_scalar_body!(
        py,
        values,
        "values",
        ak,
        bk,
        ps,
        levels,
        |v_s, ncol, nlev, ak_s, bk_s, ps_s, lv_s| {
            fullpos_vertical::pressure_ppq(v_s, ncol, nlev, ak_s, bk_s, ps_s, lv_s)
        }
    )
}

/// Interpolate temperature `(ncol, nlev)` to constant pressure levels with OpenIFS `PPT`.
#[pyfunction]
#[pyo3(signature = (values, ak, bk, ps, levels, constants=None, extrap_config=None))]
#[allow(clippy::too_many_arguments)]
fn pressure_ppt<'py>(
    py: Python<'py>,
    values: &Bound<'py, PyAny>,
    ak: &Bound<'py, PyAny>,
    bk: &Bound<'py, PyAny>,
    ps: &Bound<'py, PyAny>,
    levels: &Bound<'py, PyAny>,
    constants: Option<&Bound<'py, PyAny>>,
    extrap_config: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyAny>> {
    let tc_opt = extract_constants(py, constants)?;
    let extrap = pp_extrap_config_from_opt(py, extrap_config)?;
    pp_scalar_body!(
        py,
        values,
        "values",
        ak,
        bk,
        ps,
        levels,
        |v_s, ncol, nlev, ak_s, bk_s, ps_s, lv_s| {
            fullpos_vertical::pressure_ppt_with_config(
                v_s,
                ncol,
                nlev,
                ak_s,
                bk_s,
                ps_s,
                lv_s,
                tc_opt.as_ref(),
                &extrap,
            )
        }
    )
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
    let (u_b, v_b, ncol, nlev) = borrow_2d_uv(py, u, v)?;
    let pair = dispatch_float_2pair!(py, u_b.as_slice(), v_b.as_slice(), |u_s, v_s| {
        fullpos_vertical::pressure_ppuv(u_s, v_s, ncol, nlev, ak_s, bk_s, ps_s, lv_s)
    });
    pack_float_pair(py, pair, ncol, lv_s.len())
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
        tgt_b.as_slice_ref(),
    );
    let tps_s = tps_b.as_ref().map(Buf1D::as_slice);

    let use_f32 = all_f32_ndim(py, &[t, u, v, q], 2);
    let t_b = borrow_float_2d_c(py, t, "t", use_f32)?;
    let (ncol, nlev) = t_b.shape();
    let u_b = borrow_float_2d_c_checked(py, u, "u", (ncol, nlev), use_f32)?;
    let v_b = borrow_float_2d_c_checked(py, v, "v", (ncol, nlev), use_f32)?;
    let q_b = borrow_float_2d_c_checked(py, q, "q", (ncol, nlev), use_f32)?;
    check_targets_ncol(tncol, ncol, "t")?;

    let (to, uo, vo, qo) = dispatch_f32_f64!(use_f32, |T| {
        let (t_s, u_s, v_s, q_s) = (
            T::from_2d(&t_b)?,
            T::from_2d(&u_b)?,
            T::from_2d(&v_b)?,
            T::from_2d(&q_b)?,
        );
        let res = detach_scoped(py, || {
            fullpos_vertical::apache_pressure_interpolate_slices(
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
                tc_opt.as_ref(),
            )
        })
        .map_err(error_to_py)?;
        (
            T::into_owned(res.temperature),
            T::into_owned(res.u),
            T::into_owned(res.v),
            T::into_owned(res.q),
        )
    });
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
    column_pp_scalar_body!(
        py,
        values,
        "values",
        ak,
        bk,
        ps,
        targets,
        |v_s, ncol, nlev, nout, ak_s, bk_s, ps_s, tgt_s| {
            fullpos_vertical::column_pressure_ppq_slices(
                v_s, ncol, nlev, nout, ak_s, bk_s, ps_s, tgt_s,
            )
        }
    )
}

/// Interpolate temperature `(ncol, nlev)` to per-column target pressures with OpenIFS `PPT`.
#[pyfunction]
#[pyo3(signature = (values, ak, bk, ps, targets, constants=None, extrap_config=None))]
#[allow(clippy::too_many_arguments)]
fn column_pressure_ppt<'py>(
    py: Python<'py>,
    values: &Bound<'py, PyAny>,
    ak: &Bound<'py, PyAny>,
    bk: &Bound<'py, PyAny>,
    ps: &Bound<'py, PyAny>,
    targets: &Bound<'py, PyAny>,
    constants: Option<&Bound<'py, PyAny>>,
    extrap_config: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyAny>> {
    let tc_opt = extract_constants(py, constants)?;
    let extrap = pp_extrap_config_from_opt(py, extrap_config)?;
    column_pp_scalar_body!(
        py,
        values,
        "values",
        ak,
        bk,
        ps,
        targets,
        |v_s, ncol, nlev, nout, ak_s, bk_s, ps_s, tgt_s| {
            fullpos_vertical::column_pressure_ppt_with_config_slices(
                v_s,
                ncol,
                nlev,
                nout,
                ak_s,
                bk_s,
                ps_s,
                tgt_s,
                tc_opt.as_ref(),
                &extrap,
            )
        }
    )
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
        tgt_b.as_slice_ref(),
    );
    let (u_b, v_b, ncol, nlev) = borrow_2d_uv(py, u, v)?;
    check_targets_ncol(tncol, ncol, "u")?;
    let pair = dispatch_float_2pair!(py, u_b.as_slice(), v_b.as_slice(), |u_s, v_s| {
        fullpos_vertical::column_pressure_ppuv_slices(
            u_s, v_s, ncol, nlev, nout, ak_s, bk_s, ps_s, tgt_s,
        )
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
    hybrid_pp_scalar_body!(
        py,
        values,
        ak,
        bk,
        ps,
        target_ak,
        target_bk,
        |v_s, ncol, nlev, ak_s, bk_s, ps_s, tak_s, tbk_s| {
            fullpos_vertical::hybrid_pressure_ppq(v_s, ncol, nlev, ak_s, bk_s, ps_s, tak_s, tbk_s)
        }
    )
}

/// Interpolate temperature `(ncol, nlev)` to target hybrid levels `(target_ak, target_bk)` with `PPT`.
#[pyfunction]
#[pyo3(signature = (values, ak, bk, ps, target_ak, target_bk, constants=None, extrap_config=None))]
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
    extrap_config: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyAny>> {
    let tc_opt = extract_constants(py, constants)?;
    let extrap = pp_extrap_config_from_opt(py, extrap_config)?;
    hybrid_pp_scalar_body!(
        py,
        values,
        ak,
        bk,
        ps,
        target_ak,
        target_bk,
        |v_s, ncol, nlev, ak_s, bk_s, ps_s, tak_s, tbk_s| {
            fullpos_vertical::hybrid_pressure_ppt_with_config(
                v_s,
                ncol,
                nlev,
                ak_s,
                bk_s,
                ps_s,
                tak_s,
                tbk_s,
                tc_opt.as_ref(),
                &extrap,
            )
        }
    )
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
    let (ak_b, bk_b, ps_b, tak_b, tbk_b, nout) =
        extract_hybrid_targets(py, ak, bk, ps, target_ak, target_bk)?;
    let (ak_s, bk_s, ps_s, tak_s, tbk_s) = (
        ak_b.as_slice(),
        bk_b.as_slice(),
        ps_b.as_slice(),
        tak_b.as_slice(),
        tbk_b.as_slice(),
    );
    let (u_b, v_b, ncol, nlev) = borrow_2d_uv(py, u, v)?;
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
    let t_b = borrow_float_2d_c(
        py,
        temperature,
        "temperature",
        is_f32_ndim(py, temperature, 2),
    )?;
    let (ncol, nlev) = t_b.shape();
    let (ak_b, bk_b, ps_b, lv_b) = extract_hybrid_4(py, ak, bk, ps, levels, "levels")?;
    let q_f32 = specific_humidity.is_some_and(|o| is_f32_ndim(py, o, 2));
    let q_b = borrow_opt_float_2d_c_checked(
        py,
        specific_humidity,
        "specific_humidity",
        (ncol, nlev),
        q_f32,
    )?;
    let (ak_s, bk_s, ps_s, lv_s) = (
        ak_b.as_slice(),
        bk_b.as_slice(),
        ps_b.as_slice(),
        lv_b.as_slice(),
    );
    let t_s = t_b.as_slice_ref();
    let q_s = q_b.as_ref().map(FloatBuf2D::as_slice_ref);
    let nout = lv_s.len();
    let out = detach_scoped(py, || {
        fullpos_vertical::targets::pplteta_slices(
            t_s,
            q_s,
            ncol,
            nlev,
            ak_s,
            bk_s,
            ps_s,
            lv_s,
            tc_opt.as_ref(),
        )
    })
    .map_err(error_to_py)?;
    into_c_pyarray2(py, out, ncol, nout)
}

/// Compute isothermal target pressures with OpenIFS CY49R1 `PPLTW`/`FPPS`.
#[pyfunction]
#[pyo3(signature = (temperature, ak, bk, ps, levels, constants=None, extrap_config=None))]
#[allow(clippy::too_many_arguments)]
fn temperature_pressures<'py>(
    py: Python<'py>,
    temperature: &Bound<'py, PyAny>,
    ak: &Bound<'py, PyAny>,
    bk: &Bound<'py, PyAny>,
    ps: &Bound<'py, PyAny>,
    levels: &Bound<'py, PyAny>,
    constants: Option<&Bound<'py, PyAny>>,
    extrap_config: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyAny>> {
    let tc_opt = extract_constants(py, constants)?;
    let extrap = pp_extrap_config_from_opt(py, extrap_config)?;
    let t_b = borrow_float_2d_c(
        py,
        temperature,
        "temperature",
        is_f32_ndim(py, temperature, 2),
    )?;
    let (ncol, nlev) = t_b.shape();
    let (ak_b, bk_b, ps_b, lv_b) = extract_hybrid_4(py, ak, bk, ps, levels, "levels")?;
    let (ak_s, bk_s, ps_s, lv_s) = (
        ak_b.as_slice(),
        bk_b.as_slice(),
        ps_b.as_slice(),
        lv_b.as_slice(),
    );
    let t_s = t_b.as_slice_ref();
    let nout = lv_s.len();
    let out = detach_scoped(py, || {
        fullpos_vertical::targets::temperature_pressures_slices(
            t_s,
            ncol,
            nlev,
            ak_s,
            bk_s,
            ps_s,
            lv_s,
            tc_opt.as_ref(),
            &extrap,
        )
    })
    .map_err(error_to_py)?;
    into_c_pyarray2(py, out, ncol, nout)
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn height_pressures_impl<'py>(
    py: Python<'py>,
    temperature: &Bound<'py, PyAny>,
    specific_humidity: Option<&Bound<'py, PyAny>>,
    ak: &Bound<'py, PyAny>,
    bk: &Bound<'py, PyAny>,
    ps: &Bound<'py, PyAny>,
    orography_geopotential: &Bound<'py, PyAny>,
    levels: &Bound<'py, PyAny>,
    constants: Option<&Bound<'py, PyAny>>,
    extrap_config: Option<&Bound<'py, PyAny>>,
    above_sea: bool,
) -> PyResult<Bound<'py, PyAny>> {
    let tc_opt = extract_constants(py, constants)?;
    let extrap = pp_extrap_config_from_opt(py, extrap_config)?;
    let t_b = borrow_float_2d_c(
        py,
        temperature,
        "temperature",
        is_f32_ndim(py, temperature, 2),
    )?;
    let (ncol, nlev) = t_b.shape();
    let (ak_b, bk_b, ps_b, lv_b) = extract_hybrid_4(py, ak, bk, ps, levels, "levels")?;
    let orog_b = borrow_1d::<f64>(
        py,
        orography_geopotential,
        "orography_geopotential",
        "float64",
    )?;
    let q_f32 = specific_humidity.is_some_and(|o| is_f32_ndim(py, o, 2));
    let q_b = borrow_opt_float_2d_c_checked(
        py,
        specific_humidity,
        "specific_humidity",
        (ncol, nlev),
        q_f32,
    )?;
    let (ak_s, bk_s, ps_s, orog_s, lv_s) = (
        ak_b.as_slice(),
        bk_b.as_slice(),
        ps_b.as_slice(),
        orog_b.as_slice(),
        lv_b.as_slice(),
    );
    let t_s = t_b.as_slice_ref();
    let q_s = q_b.as_ref().map(FloatBuf2D::as_slice_ref);
    let nout = lv_s.len();
    let out = detach_scoped(py, || {
        fullpos_vertical::targets::fpps_slices(
            t_s,
            q_s,
            ncol,
            nlev,
            ak_s,
            bk_s,
            ps_s,
            orog_s,
            lv_s,
            above_sea,
            tc_opt.as_ref(),
            &extrap,
        )
    })
    .map_err(error_to_py)?;
    into_c_pyarray2(py, out, ncol, nout)
}

/// Compute height-above-orography target pressures with OpenIFS `GPHPRE`/`GPGEO`/`FPPS`.
#[pyfunction]
#[pyo3(signature = (temperature, specific_humidity, ak, bk, ps, orography_geopotential, levels, constants=None, extrap_config=None))]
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
    extrap_config: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyAny>> {
    height_pressures_impl(
        py,
        temperature,
        specific_humidity,
        ak,
        bk,
        ps,
        orography_geopotential,
        levels,
        constants,
        extrap_config,
        false,
    )
}

/// Compute height-above-mean-sea-level target pressures with OpenIFS `GPHPRE`/`GPGEO`/`FPPS`.
#[pyfunction]
#[pyo3(signature = (temperature, specific_humidity, ak, bk, ps, orography_geopotential, levels, constants=None, extrap_config=None))]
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
    extrap_config: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyAny>> {
    height_pressures_impl(
        py,
        temperature,
        specific_humidity,
        ak,
        bk,
        ps,
        orography_geopotential,
        levels,
        constants,
        extrap_config,
        true,
    )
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
    let pv_b = borrow_float_2d_c(py, pv, "pv", is_f32_ndim(py, pv, 2))?;
    let (ncol, nlev) = pv_b.shape();
    let (ak_b, bk_b, ps_b, cor_b) = extract_hybrid_4(py, ak, bk, ps, coriolis, "coriolis")?;
    let lv_b = borrow_1d::<f64>(py, levels, "levels", "float64")?;
    let (ak_s, bk_s, ps_s, cor_s, lv_s) = (
        ak_b.as_slice(),
        bk_b.as_slice(),
        ps_b.as_slice(),
        cor_b.as_slice(),
        lv_b.as_slice(),
    );
    let pv_s = pv_b.as_slice_ref();
    let nout = lv_s.len();
    let out = detach_scoped(py, || {
        fullpos_vertical::targets::ppltp_slices(pv_s, ncol, nlev, ak_s, bk_s, ps_s, cor_s, lv_s)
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
    let out = dispatch_float_vec!(py, q_b.as_slice(), |q_s| {
        call_tc!(
            tc_opt.as_ref(),
            fullpos_vertical::gprcp_kappa_with_constants,
            fullpos_vertical::gprcp_kappa,
            (q_s, ncol, nlev)
        )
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

    let use_f32 = all_f32_ndim(py, &[u, v, temperature, vort, tm, tl, kappa], 2)
        && all_f32_ndim(py, &[spm, spl], 1);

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

    let pair = dispatch_f32_f64!(use_f32, |T| {
        let (u_s, v_s, t_s, vo_s, tm_s, tl_s, kap_s, spm_s, spl_s) = (
            T::from_2d(&u_b)?,
            T::from_2d(&v_b)?,
            T::from_2d(&t_b)?,
            T::from_2d(&vo_b)?,
            T::from_2d(&tm_b)?,
            T::from_2d(&tl_b)?,
            T::from_2d(&kap_b)?,
            T::from_1d(&spm_b)?,
            T::from_1d(&spl_b)?,
        );
        let diag = call_tc!(
            detach py,
            tc_opt.as_ref(),
            fullpos_vertical::diagnose_potential_vorticity_with_constants,
            fullpos_vertical::diagnose_potential_vorticity,
            (
                ncol, nlev, u_s, v_s, t_s, vo_s, tm_s, tl_s, spm_s, spl_s, kap_s, ak_s, bk_s,
                ps_s, cor_s,
            )
        );
        (T::into_owned(diag.pv), T::into_owned(diag.theta))
    });
    pack_float_pair(py, pair, ncol, nlev)
}

/// Diagnose geopotential `z` [m2 s-2] (or geopotential height `gh` [m] when `return_height=True`)
/// on constant pressure levels with OpenIFS CY49R1 `GPHPRE`/`GPRCP`/`GPGEO`/`CTSTAR`/`PPGEOP`.
#[pyfunction]
#[pyo3(signature = (temperature, ak, bk, ps, orography_geopotential, levels, specific_humidity=None, return_height=false, constants=None, extrap_config=None))]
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
    extrap_config: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyAny>> {
    let tc_opt = extract_constants(py, constants)?;
    let extrap = pp_extrap_config_from_opt(py, extrap_config)?;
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

    let out = dispatch_f32_f64!(use_f32, |T| {
        let (t_s, q_s) = (T::from_2d(&t_b)?, T::opt_2d(&q_b)?);
        let res = detach_scoped(py, || {
            fullpos_vertical::pressure_ppgeop_with_config(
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
                tc_opt.as_ref(),
                &extrap,
            )
        })
        .map_err(error_to_py)?;
        T::into_owned(res)
    });
    into_pyarray_float_2d(py, out, ncol, nout)
}

/// Diagnose geopotential `z` [m2 s-2] (or `gh` [m] when `return_height=True`)
/// on per-column target pressures `(ncol, nout)` with OpenIFS CY49R1 `PPGEOP`.
#[pyfunction]
#[pyo3(signature = (temperature, ak, bk, ps, orography_geopotential, targets, specific_humidity=None, return_height=false, constants=None, extrap_config=None))]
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
    extrap_config: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyAny>> {
    let tc_opt = extract_constants(py, constants)?;
    let extrap = pp_extrap_config_from_opt(py, extrap_config)?;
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
        tgt_b.as_slice_ref(),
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

    let out = dispatch_f32_f64!(use_f32, |T| {
        let (t_s, q_s) = (T::from_2d(&t_b)?, T::opt_2d(&q_b)?);
        let res = detach_scoped(py, || {
            fullpos_vertical::column_pressure_ppgeop_with_config_slices(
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
                tc_opt.as_ref(),
                &extrap,
            )
        })
        .map_err(error_to_py)?;
        T::into_owned(res)
    });
    into_pyarray_float_2d(py, out, ncol, nout)
}

/// Diagnose mean sea-level pressure (`msl` / `qnh`) [Pa] via OpenIFS CY49R1 `CTSTAR` + `PPPMER`.
#[pyfunction]
#[pyo3(signature = (ps, orography_geopotential, t_star, t0=None, bottom_level_pressure=None, qnh=false, constants=None, extrap_config=None))]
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
    extrap_config: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyAny>> {
    let tc_opt = extract_constants(py, constants)?;
    let extrap = pp_extrap_config_from_opt(py, extrap_config)?;
    let pbot_b = extract_opt_1d_f64(py, bottom_level_pressure, "bottom_level_pressure")?;
    let pbot_s = pbot_b.as_ref().map(Buf1D::as_slice);

    let use_f32 =
        all_f32_ndim(py, &[ps, orography_geopotential, t_star], 1) && is_f32_opt_ndim(py, t0, 1);

    let ps_b = borrow_float_1d(py, ps, "ps", use_f32)?;
    let orog_b = borrow_float_1d(
        py,
        orography_geopotential,
        "orography_geopotential",
        use_f32,
    )?;
    let ts_b = borrow_float_1d(py, t_star, "t_star", use_f32)?;
    let t0_b = extract_opt_float_1d(py, t0, "t0", use_f32)?;

    let out = dispatch_f32_f64!(use_f32, |T| {
        let (ps_s, orog_s, ts_s, t0_s) = (
            T::from_1d(&ps_b)?,
            T::from_1d(&orog_b)?,
            T::from_1d(&ts_b)?,
            T::opt_1d(&t0_b)?,
        );
        let res = detach_scoped(py, || {
            fullpos_vertical::diagnose_msl_with_config(
                ps_s,
                orog_s,
                ts_s,
                t0_s,
                pbot_s,
                qnh,
                tc_opt.as_ref(),
                &extrap,
            )
        })
        .map_err(error_to_py)?;
        T::into_owned(res)
    });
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
    #[pyo3(from_py_with = crate::ffi::extract_strict_f64)] rh_min: f64,
    #[pyo3(from_py_with = crate::ffi::extract_strict_f64)] rh_max: f64,
    constants: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyAny>> {
    let tc_opt = extract_constants(py, constants)?;
    let has_hybrid =
        check_pressure_or_hybrid_flag(pressure, ak, bk, ps, "diagnose_relative_humidity")?;
    let use_f32 = all_f32_ndim(py, &[temperature, specific_humidity], 2);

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
            call_tc!(
                tc_opt.as_ref(),
                fullpos_vertical::gprh_hybrid_with_constants,
                fullpos_vertical::gprh_hybrid,
                (t_s, q_s, ncol, nlev, ak_s, bk_s, ps_s, water_only, clip, rh_min, rh_max)
            )
        });
        into_pyarray_float_2d(py, out, ncol, nlev)
    } else {
        let (p_is_1d, d0, d1, p_buf) = extract_pressure_1d_or_2d_opt(py, pressure)?;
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
            call_tc!(
                tc_opt.as_ref(),
                fullpos_vertical::gprh_with_constants,
                fullpos_vertical::gprh,
                (t_s, q_s, p_s, ncol, nlev, p_is_1d, water_only, clip, rh_min, rh_max)
            )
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
    ps_ref: Option<crate::ffi::StrictF64>,
    constants: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyAny>> {
    let ps_ref = ps_ref.map(|v| v.0);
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
    if let Some(st_obj) = pstpre.filter(|o| !o.is_none()) {
        let st_b = borrow_1d::<f64>(py, st_obj, "pstpre", "float64")?;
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

#[inline(never)]
pub(crate) fn tropopause_config_from_opt(
    py: Python<'_>,
    obj: Option<&Bound<'_, PyAny>>,
) -> PyResult<fullpos_vertical::TropopauseConfig> {
    let mut cfg = fullpos_vertical::TropopauseConfig::default();
    let _ = apply_f64_mapping_overrides(
        py,
        obj,
        "TropopauseConfig",
        &mut [
            ("wmo_lapse_rate", &mut cfg.wmo_lapse_rate),
            ("wmo_p_min_pa", &mut cfg.wmo_p_min_pa),
            ("wmo_p_max_pa", &mut cfg.wmo_p_max_pa),
            ("wmo_check_depth_m", &mut cfg.wmo_check_depth_m),
            ("troplev_n2_threshold", &mut cfg.troplev_n2_threshold),
            ("troplev_p_min_pa", &mut cfg.troplev_p_min_pa),
            ("troplev_p_max_pa", &mut cfg.troplev_p_max_pa),
            ("troplev_q_min", &mut cfg.troplev_q_min),
            ("troplev_q_lower", &mut cfg.troplev_q_lower),
            ("troplev_layer_depth_m", &mut cfg.troplev_layer_depth_m),
        ],
    )?;
    cfg.validate().map_err(error_to_py)?;
    Ok(cfg)
}

#[inline(never)]
fn cape_bounds_from_opt(
    py: Python<'_>,
    obj: Option<&Bound<'_, PyAny>>,
) -> PyResult<fullpos_vertical::CapeBounds> {
    let mut bounds = fullpos_vertical::CapeBounds::from_runtime_config();
    let _ = apply_f64_mapping_overrides(
        py,
        obj,
        "CapeBounds",
        &mut [
            ("t_min", &mut bounds.t_min),
            ("t_max", &mut bounds.t_max),
            ("q_min", &mut bounds.q_min),
            ("q_max", &mut bounds.q_max),
            ("min_deriv", &mut bounds.min_deriv),
        ],
    )?;
    bounds.validate().map_err(error_to_py)?;
    Ok(bounds)
}

#[inline(never)]
pub(crate) fn ppthpw_config_from_opt(
    py: Python<'_>,
    obj: Option<&Bound<'_, PyAny>>,
) -> PyResult<fullpos_vertical::PpThpwConfig> {
    let mut cfg = fullpos_vertical::PpThpwConfig::default();
    let _ = apply_f64_mapping_overrides(
        py,
        obj,
        "PpThpwConfig",
        &mut [
            ("zepsp", &mut cfg.zepsp),
            ("zepsrh", &mut cfg.zepsrh),
            ("ztmin", &mut cfg.ztmin),
            ("ztmax", &mut cfg.ztmax),
        ],
    )?;
    cfg.validate().map_err(error_to_py)?;
    Ok(cfg)
}

#[inline(never)]
pub(crate) fn bunkers_config_from_opt(
    py: Python<'_>,
    obj: Option<&Bound<'_, PyAny>>,
    mut cfg: fullpos_vertical::BunkersConfig,
) -> PyResult<fullpos_vertical::BunkersConfig> {
    let _ = apply_f64_usize_mapping_overrides(
        py,
        obj,
        "BunkersConfig",
        &mut [
            ("mean_bottom_m", &mut cfg.mean_bottom_m),
            ("mean_top_m", &mut cfg.mean_top_m),
            ("low_bottom_m", &mut cfg.low_bottom_m),
            ("low_top_m", &mut cfg.low_top_m),
            ("high_bottom_m", &mut cfg.high_bottom_m),
            ("high_top_m", &mut cfg.high_top_m),
            ("storm_deviation", &mut cfg.storm_deviation),
        ],
        &mut [
            ("mean_npts", &mut cfg.mean_npts),
            ("shear_npts", &mut cfg.shear_npts),
        ],
    )?;
    cfg.validate().map_err(error_to_py)?;
    Ok(cfg)
}

#[inline(never)]
pub(crate) fn pp_extrap_config_from_opt(
    py: Python<'_>,
    obj: Option<&Bound<'_, PyAny>>,
) -> PyResult<fullpos_vertical::PpExtrapConfig> {
    let mut cfg = fullpos_vertical::PpExtrapConfig::default();
    let _ = apply_f64_mapping_overrides(
        py,
        obj,
        "PpExtrapConfig",
        &mut [
            ("ppt_t_plateau_k", &mut cfg.ppt_t_plateau_k),
            ("ppt_orog_low_m", &mut cfg.ppt_orog_low_m),
            ("ppt_orog_high_m", &mut cfg.ppt_orog_high_m),
            ("ppgeop_t_max_k", &mut cfg.ppgeop_t_max_k),
            ("ppgeop_t_min_k", &mut cfg.ppgeop_t_min_k),
            ("qnh_t0_k", &mut cfg.qnh_t0_k),
            ("hextrap_m", &mut cfg.hextrap_m),
        ],
    )?;
    cfg.validate().map_err(error_to_py)?;
    Ok(cfg)
}

/// Diagnose tropopause (`mode=0` OpenIFS `TROPLEV` thermal, `mode=1` `TROPLEV` humidity, `mode=2` WMO 2 K/km, `mode=3` `TROPLEV` layer lower boundary, `mode=4` `TROPLEV` discrete WMO).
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
    #[pyo3(from_py_with = crate::ffi::extract_strict_u8)] mode: u8,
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

    if has_hybrid {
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
        Ok(dispatch_f32_f64!(use_f32, |T| {
            let (t_s, q_s) = (T::from_2d(&t_b)?, T::opt_2d(&q_b)?);
            let r = detach_scoped(py, || {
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
            .map_err(error_to_py)?;
            pack_tropopause_res(py, r)
        }))
    } else {
        let (p_is_1d, d0, d1, p_buf) = extract_pressure_1d_or_2d_opt(py, pressure)?;
        let p_s = p_buf.as_slice();
        let t_b = borrow_float_2d_c(
            py,
            temperature,
            "temperature",
            is_f32_ndim(py, temperature, 2),
        )?;
        let (ncol, nlev) = t_b.shape();
        check_pressure_1d_or_2d(p_is_1d, d0, d1, ncol, nlev)?;
        let q_f32 = specific_humidity.is_some_and(|o| is_f32_ndim(py, o, 2));
        let q_b = borrow_opt_float_2d_c_checked(
            py,
            specific_humidity,
            "specific_humidity",
            (ncol, nlev),
            q_f32,
        )?;
        let g_f32 = geopotential.is_some_and(|o| is_f32_ndim(py, o, 2));
        let g_b =
            borrow_opt_float_2d_c_checked(py, geopotential, "geopotential", (ncol, nlev), g_f32)?;
        let t_s = t_b.as_slice_ref();
        let q_s = q_b.as_ref().map(FloatBuf2D::as_slice_ref);
        let g_s = g_b.as_ref().map(FloatBuf2D::as_slice_ref);
        Ok(dispatch_f32_f64!(use_f32, |T| {
            let r = detach_scoped(py, || {
                fullpos_vertical::diagnostics::diagnose_tropopause_pressure_slices::<T>(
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
            .map_err(error_to_py)?;
            pack_tropopause_res(py, r)
        }))
    }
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
    pp_scalar_body!(
        py,
        vvel,
        "vvel",
        ak,
        bk,
        ps,
        levels,
        |v_s, ncol, nlev, ak_s, bk_s, ps_s, lv_s| {
            fullpos_vertical::pressure_ppvvel(v_s, ncol, nlev, ak_s, bk_s, ps_s, lv_s, omega_over_p)
        }
    )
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
    column_pp_scalar_body!(
        py,
        vvel,
        "vvel",
        ak,
        bk,
        ps,
        targets,
        |v_s, ncol, nlev, nout, ak_s, bk_s, ps_s, tgt_s| {
            fullpos_vertical::column_pressure_ppvvel_slices(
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
        }
    )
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
    let use_f32 =
        all_f32_ndim(py, &[vvel, temperature], 2) && is_f32_opt_ndim(py, specific_humidity, 2);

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
        let out = dispatch_f32_f64!(use_f32, |T| {
            let (v_s, t_s, q_s) = (T::from_2d(&v_b)?, T::from_2d(&t_b)?, T::opt_2d(&q_b)?);
            T::into_owned(call_tc!(
                detach py,
                tc_opt.as_ref(),
                fullpos_vertical::convert_vertical_velocity_hybrid_with_constants,
                fullpos_vertical::convert_vertical_velocity_hybrid,
                (v_s, t_s, q_s, ncol, nlev, ak_s, bk_s, ps_s, to_geometric_w)
            ))
        });
        into_pyarray_float_2d(py, out, ncol, nlev)
    } else {
        let (p_is_1d, d0, d1, p_buf) = extract_pressure_1d_or_2d_opt(py, pressure)?;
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
        let out = dispatch_f32_f64!(use_f32, |T| {
            let (v_s, t_s, q_s) = (T::from_2d(&v_b)?, T::from_2d(&t_b)?, T::opt_2d(&q_b)?);
            T::into_owned(call_tc!(
                detach py,
                tc_opt.as_ref(),
                fullpos_vertical::convert_vertical_velocity_with_constants,
                fullpos_vertical::convert_vertical_velocity,
                (v_s, t_s, q_s, p_s, ncol, nlev, p_is_1d, to_geometric_w)
            ))
        });
        into_pyarray_float_2d(py, out, ncol, nlev)
    }
}

/// Diagnose wet-bulb potential temperature `theta_w` [K] via OpenIFS CY49R1 `PPTHPW`.
#[pyfunction]
#[pyo3(signature = (temperature, specific_humidity, pressure=None, ak=None, bk=None, ps=None, ql=None, qi=None, lneige=true, nbiter=5, constants=None, config=None))]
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
    #[pyo3(from_py_with = crate::ffi::extract_strict_usize)] nbiter: usize,
    constants: Option<&Bound<'py, PyAny>>,
    config: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyAny>> {
    let tc_opt = extract_constants(py, constants)?;
    let thpw_cfg = ppthpw_config_from_opt(py, config)?;
    let has_hybrid = check_pressure_or_hybrid_flag(
        pressure,
        ak,
        bk,
        ps,
        "diagnose_wet_bulb_potential_temperature",
    )?;
    let use_f32 = all_f32_ndim(py, &[temperature, specific_humidity], 2)
        && all_f32_opt_ndim(py, &[ql, qi], 2);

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
        let out = dispatch_f32_f64!(use_f32, |T| {
            let (t_s, q_s, ql_s, qi_s) = (
                T::from_2d(&t_b)?,
                T::from_2d(&q_b)?,
                T::opt_2d(&ql_b)?,
                T::opt_2d(&qi_b)?,
            );
            let res = detach_scoped(py, || {
                fullpos_vertical::ppthpw_hybrid_with_config(
                    t_s,
                    q_s,
                    ql_s,
                    qi_s,
                    ncol,
                    nlev,
                    ak_s,
                    bk_s,
                    ps_s,
                    lneige,
                    nbiter,
                    &thpw_cfg,
                    tc_opt.as_ref(),
                )
            })
            .map_err(error_to_py)?;
            T::into_owned(res)
        });
        into_pyarray_float_2d(py, out, ncol, nlev)
    } else {
        let (p_is_1d, d0, d1, p_buf) = extract_pressure_1d_or_2d_opt(py, pressure)?;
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
        let out = dispatch_f32_f64!(use_f32, |T| {
            let (t_s, q_s, ql_s, qi_s) = (
                T::from_2d(&t_b)?,
                T::from_2d(&q_b)?,
                T::opt_2d(&ql_b)?,
                T::opt_2d(&qi_b)?,
            );
            let res = detach_scoped(py, || {
                fullpos_vertical::ppthpw_with_config(
                    t_s,
                    q_s,
                    ql_s,
                    qi_s,
                    p_s,
                    ncol,
                    nlev,
                    p_is_1d,
                    lneige,
                    nbiter,
                    &thpw_cfg,
                    tc_opt.as_ref(),
                )
            })
            .map_err(error_to_py)?;
            T::into_owned(res)
        });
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
    bounds=None,
    ladae_rh_factor=1.3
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
    #[pyo3(from_py_with = crate::ffi::extract_strict_i32)] cape_type: i32,
    ldmul: bool,
    #[pyo3(from_py_with = crate::ffi::extract_strict_f64)] pentra: f64,
    #[pyo3(from_py_with = crate::ffi::extract_strict_f64)] pmldep: f64,
    #[pyo3(from_py_with = crate::ffi::extract_strict_usize)] ncapeiter: usize,
    #[pyo3(from_py_with = crate::ffi::extract_strict_usize)] ntcvim: usize,
    #[pyo3(from_py_with = crate::ffi::extract_strict_f64)] gcapepsd: f64,
    ncapepsd: Option<crate::ffi::StrictUsize>,
    ladae: bool,
    #[pyo3(from_py_with = crate::ffi::extract_strict_f64)] gcapemin: f64,
    #[pyo3(from_py_with = crate::ffi::extract_strict_f64)] gcinmax: f64,
    #[pyo3(from_py_with = crate::ffi::extract_strict_f64)] gmiscinv: f64,
    lneige: bool,
    t_cls: Option<&Bound<'py, PyAny>>,
    p_cls: Option<&Bound<'py, PyAny>>,
    rh_cls: Option<&Bound<'py, PyAny>>,
    klevst: Option<crate::ffi::StrictI32>,
    constants: Option<&Bound<'py, PyAny>>,
    bounds: Option<&Bound<'py, PyAny>>,
    #[pyo3(from_py_with = crate::ffi::extract_strict_f64)] ladae_rh_factor: f64,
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
    let ncapepsd = ncapepsd.map(|v| v.0);
    let klevst = klevst.map(|v| v.0);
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
        ladae_rh_factor,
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

    let use_f32 = all_f32_ndim(py, &[temperature, specific_humidity], 2);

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
        Ok(dispatch_f32_f64!(use_f32, |T| {
            let (t_s, q_s) = (T::from_2d(&t_b)?, T::from_2d(&q_b)?);
            let r = detach_scoped(py, || {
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
            })
            .map_err(error_to_py)?;
            pack_cape_res(py, r)
        }))
    } else {
        let (p_is_1d, d0, d1, p_buf) = extract_pressure_1d_or_2d_opt(py, pressure)?;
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
        Ok(dispatch_f32_f64!(use_f32, |T| {
            let (t_s, q_s) = (T::from_2d(&t_b)?, T::from_2d(&q_b)?);
            let r = detach_scoped(py, || match klevst {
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
            })
            .map_err(error_to_py)?;
            pack_cape_res(py, r)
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
    storm_deviation=7.5,
    bunkers_config=None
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
    #[pyo3(from_py_with = crate::ffi::extract_strict_f64)] top_height_m: f64,
    storm_motion: &str,
    #[pyo3(from_py_with = crate::ffi::extract_strict_f64)] storm_motion_height_m: f64,
    storm_u: Option<&Bound<'py, PyAny>>,
    storm_v: Option<&Bound<'py, PyAny>>,
    constants: Option<&Bound<'py, PyAny>>,
    #[pyo3(from_py_with = crate::ffi::extract_strict_f64)] storm_deviation: f64,
    bunkers_config: Option<&Bound<'py, PyAny>>,
) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>, Bound<'py, PyAny>)> {
    let base_bunkers = fullpos_vertical::BunkersConfig {
        storm_deviation,
        ..fullpos_vertical::BunkersConfig::default()
    };
    let bunkers = bunkers_config_from_opt(py, bunkers_config, base_bunkers)?;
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

    let use_f32 =
        all_f32_ndim(py, &[u, v], 2) && all_f32_opt_ndim(py, &[temperature, specific_humidity], 2);

    let triple = if has_hybrid {
        let t_obj = temperature.filter(|o| !o.is_none()).ok_or_else(|| {
            value_err("diagnose_srh hybrid mode requires `temperature`".to_owned())
        })?;
        let (ak_b, bk_b, ps_b) = extract_hybrid_args(py, ak, bk, ps, "diagnose_srh")?;
        let (ak_s, bk_s, ps_s) = (ak_b.as_slice(), bk_b.as_slice(), ps_b.as_slice());
        let (u_b, v_b, ncol, nlev) = borrow_2d_uv_with(py, u, v, use_f32)?;
        let t_b = borrow_float_2d_c_checked(py, t_obj, "temperature", (ncol, nlev), use_f32)?;
        let q_b = borrow_opt_float_2d_c_checked(
            py,
            specific_humidity,
            "specific_humidity",
            (ncol, nlev),
            use_f32,
        )?;
        dispatch_f32_f64!(use_f32, |T| {
            let (u_s, v_s, t_s, q_s) = (
                T::from_2d(&u_b)?,
                T::from_2d(&v_b)?,
                T::from_2d(&t_b)?,
                T::opt_2d(&q_b)?,
            );
            let res = detach_scoped(py, || {
                fullpos_vertical::diagnose_srh_hybrid_with_bunkers(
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
                    &bunkers,
                )
            })
            .map_err(error_to_py)?;
            pack_srh_res(py, res)
        })
    } else {
        let g_obj = geopotential.filter(|o| !o.is_none()).ok_or_else(|| {
            value_err(
                "geopotential must be provided when hybrid coordinates are omitted".to_owned(),
            )
        })?;
        let u_b = borrow_float_2d_c(py, u, "u", is_f32_ndim(py, u, 2))?;
        let (ncol, nlev) = u_b.shape();
        let v_b = borrow_float_2d_c_checked(py, v, "v", (ncol, nlev), is_f32_ndim(py, v, 2))?;
        let g_b = borrow_float_2d_c_checked(
            py,
            g_obj,
            "geopotential",
            (ncol, nlev),
            is_f32_ndim(py, g_obj, 2),
        )?;
        let p_f32 = pressure.is_some_and(|o| is_f32_ndim(py, o, 2));
        let p_b = borrow_opt_float_2d_c_checked(py, pressure, "pressure", (ncol, nlev), p_f32)?;
        let dp_f32 = delp_neg.is_some_and(|o| is_f32_ndim(py, o, 2));
        let dp_b = borrow_opt_float_2d_c_checked(py, delp_neg, "delp_neg", (ncol, nlev), dp_f32)?;
        let u_s = u_b.as_slice_ref();
        let v_s = v_b.as_slice_ref();
        let g_s = g_b.as_slice_ref();
        let p_s = p_b.as_ref().map(FloatBuf2D::as_slice_ref);
        let dp_s = dp_b.as_ref().map(FloatBuf2D::as_slice_ref);
        dispatch_f32_f64!(use_f32, |T| {
            let res = detach_scoped(py, || {
                fullpos_vertical::diagnostics::diagnose_srh_geopotential_slices::<T>(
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
                    &bunkers,
                )
            })
            .map_err(error_to_py)?;
            pack_srh_res(py, res)
        })
    };
    Ok(triple)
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
    pp_scalar_body!(
        py,
        values,
        "values",
        ak,
        bk,
        ps,
        levels,
        |v_s, ncol, nlev, ak_s, bk_s, ps_s, lv_s| {
            fullpos_vertical::pressure_pp2dint(
                v_s,
                ncol,
                nlev,
                ak_s,
                bk_s,
                ps_s,
                lv_s,
                log_pressure,
            )
        }
    )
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
    column_pp_scalar_body!(
        py,
        values,
        "values",
        ak,
        bk,
        ps,
        targets,
        |v_s, ncol, nlev, nout, ak_s, bk_s, ps_s, tgt_s| {
            fullpos_vertical::column_pressure_pp2dint_slices(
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
        }
    )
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
    let use_f32 = all_f32_ndim(py, &[temperature, specific_humidity], 2);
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
        call_tc!(
            tc_opt.as_ref(),
            fullpos_vertical::cap_saturation_humidity_with_constants,
            fullpos_vertical::cap_saturation_humidity,
            (t_s, q_s, p_s, ncol, nlev, p_1d)
        )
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
    let (ak_b, bk_b, ps_b) = extract_hybrid_3(py, ak, bk, ps)?;
    let (ak_s, bk_s, ps_s) = (ak_b.as_slice(), bk_b.as_slice(), ps_b.as_slice());

    let use_f32 = all_f32_ndim(py, &[temperature, specific_humidity], 2);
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
        call_tc!(
            tc_opt.as_ref(),
            fullpos_vertical::cap_saturation_humidity_hybrid_with_constants,
            fullpos_vertical::cap_saturation_humidity_hybrid,
            (t_s, q_s, ncol, nlev, ak_s, bk_s, ps_s)
        )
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
    let out = dispatch_f32_f64!(use_f32, |T| {
        let (t_s, th_s) = (T::from_2d(&t_b)?, T::opt_2d(&th_b)?);
        T::into_owned(call_tc!(
            detach py,
            tc_opt.as_ref(),
            fullpos_vertical::gpept_with_constants,
            fullpos_vertical::gpept,
            (t_s, p_s, th_s, ncol, nlev, p_1d, lneige)
        ))
    });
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
    let (ak_b, bk_b, ps_b) = extract_hybrid_3(py, ak, bk, ps)?;
    let (ak_s, bk_s, ps_s) = (ak_b.as_slice(), bk_b.as_slice(), ps_b.as_slice());

    let use_f32 = is_f32_ndim(py, temperature, 2) && is_f32_opt_ndim(py, theta, 2);
    let t_b = borrow_float_2d_c(py, temperature, "temperature", use_f32)?;
    let (ncol, nlev) = t_b.shape();
    let th_b = borrow_opt_float_2d_c_checked(py, theta, "theta", (ncol, nlev), use_f32)?;
    let out = dispatch_f32_f64!(use_f32, |T| {
        let (t_s, th_s) = (T::from_2d(&t_b)?, T::opt_2d(&th_b)?);
        T::into_owned(call_tc!(
            detach py,
            tc_opt.as_ref(),
            fullpos_vertical::gpept_hybrid_with_constants,
            fullpos_vertical::gpept_hybrid,
            (t_s, th_s, ncol, nlev, ak_s, bk_s, ps_s, lneige)
        ))
    });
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
    let use_f32 =
        all_f32_ndim(py, &[temperature, specific_humidity], 2) && is_f32_opt_ndim(py, cp, 2);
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
    let out = dispatch_f32_f64!(use_f32, |T| {
        let (t_s, q_s, cp_s) = (T::from_2d(&t_b)?, T::from_2d(&q_b)?, T::opt_2d(&cp_b)?);
        T::into_owned(call_tc!(
            detach py,
            tc_opt.as_ref(),
            fullpos_vertical::gpiet_with_constants,
            fullpos_vertical::gpiet,
            (t_s, q_s, p_s, cp_s, ncol, nlev, p_1d, lneige)
        ))
    });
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
    let (ak_b, bk_b, ps_b) = extract_hybrid_3(py, ak, bk, ps)?;
    let (ak_s, bk_s, ps_s) = (ak_b.as_slice(), bk_b.as_slice(), ps_b.as_slice());

    let use_f32 =
        all_f32_ndim(py, &[temperature, specific_humidity], 2) && is_f32_opt_ndim(py, cp, 2);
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
    let out = dispatch_f32_f64!(use_f32, |T| {
        let (t_s, q_s, cp_s) = (T::from_2d(&t_b)?, T::from_2d(&q_b)?, T::opt_2d(&cp_b)?);
        T::into_owned(call_tc!(
            detach py,
            tc_opt.as_ref(),
            fullpos_vertical::gpiet_hybrid_with_constants,
            fullpos_vertical::gpiet_hybrid,
            (t_s, q_s, cp_s, ncol, nlev, ak_s, bk_s, ps_s, lneige)
        ))
    });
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
        call_tc!(
            tc_opt.as_ref(),
            fullpos_vertical::ctvtot_with_constants,
            fullpos_vertical::ctvtot,
            (t_s, q_s, to_virtual)
        )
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
