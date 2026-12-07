//! PyO3 bindings for OpenIFS CY49R1 `APACHE` `927` (`PORO1 != PORO2`) and `FPPS` terrain
//! surface-pressure correction (`fullpos-vertical`).
//!
//! Performance & memory invariants:
//! - Zero-copy C-contiguous input borrows (`Buf1D`, `Buf1Or2D`, `Buf2Or3D`).
//! - Native `f32`/`f64` precision preservation via `ZeroAllocFloat` (`calloc`).
//! - On-the-fly target hybrid `(ak_tgt, bk_tgt, target_ps)` and 1D constant `target_levels`
//!   (zero 3D `target_pressures` allocation).
//! - GIL released (`py.detach(...)`) across all Rayon-tiled kernels.
//! - Zero-copy output transfer (`Array2`/`Array3::from_shape_vec(...).into_pyarray(py)`).

use fullpos_vertical::{
    apache_remap_927_strided, apache_remap_927_strided_with_constants, fpps_terrain_ps_strided,
    fpps_terrain_ps_strided_with_constants, ApacheConfig, ApacheTarget, ThermodynamicConstants,
    ZeroAllocFloat,
};
use numpy::ndarray::{Array1, Array2, Array3};
use numpy::{
    Element, IntoPyArray, PyArray1, PyArray2, PyArray3, PyArrayMethods, PyReadonlyArray1,
    PyReadonlyArray2, PyReadonlyArray3, PyUntypedArray, PyUntypedArrayMethods,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::constants::extract_constants;
use crate::error_to_py;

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
                .expect("Buf1D::Borrowed is guaranteed C-contiguous"),
            Self::Owned(v) => v.as_slice(),
        }
    }
}

enum Buf1Or2D<'py, T: Element> {
    Borrowed1(PyReadonlyArray1<'py, T>),
    Borrowed2(PyReadonlyArray2<'py, T>),
    Owned(Vec<T>),
}

impl<T: Element> Buf1Or2D<'_, T> {
    #[inline]
    fn as_slice(&self) -> &[T] {
        match self {
            Self::Borrowed1(ro) => ro
                .as_slice()
                .expect("Buf1Or2D::Borrowed1 is guaranteed C-contiguous"),
            Self::Borrowed2(ro) => ro
                .as_slice()
                .expect("Buf1Or2D::Borrowed2 is guaranteed C-contiguous"),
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

#[inline]
fn is_f32_values(obj: &Bound<'_, PyAny>) -> bool {
    obj.cast::<PyArray2<f32>>().is_ok() || obj.cast::<PyArray3<f32>>().is_ok()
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

fn extract_1d_or_2d<'py, T: Element + Copy>(
    py: Python<'py>,
    obj: &Bound<'py, PyAny>,
    name: &str,
    dtype_name: &str,
) -> PyResult<(bool, usize, usize, Buf1Or2D<'py, T>)> {
    if let Ok(arr) = obj.cast::<PyArray1<T>>() {
        let len = arr.shape()[0];
        let ro = arr.readonly();
        if arr.is_c_contiguous() && ro.as_slice().is_ok() {
            return Ok((false, len, 1, Buf1Or2D::Borrowed1(ro)));
        }
        return Ok((
            false,
            len,
            1,
            Buf1Or2D::Owned(ro.as_array().iter().copied().collect()),
        ));
    }
    if let Ok(arr) = obj.cast::<PyArray2<T>>() {
        let s = arr.shape();
        let ro = arr.readonly();
        if arr.is_c_contiguous() && ro.as_slice().is_ok() {
            return Ok((true, s[0], s[1], Buf1Or2D::Borrowed2(ro)));
        }
        return Ok((
            true,
            s[0],
            s[1],
            Buf1Or2D::Owned(copy_2d_row_major(&ro, s[0], s[1])),
        ));
    }
    let np = py.import("numpy")?;
    let conv = np.call_method1("ascontiguousarray", (obj, dtype_name))?;
    let untyped = conv.cast::<PyUntypedArray>().map_err(|_| {
        PyValueError::new_err(format!(
            "{name} could not be converted to a 1D/2D {dtype_name} array"
        ))
    })?;
    match untyped.ndim() {
        1 => {
            let arr = conv.cast::<PyArray1<T>>()?;
            let len = arr.shape()[0];
            let ro = arr.readonly();
            if arr.is_c_contiguous() && ro.as_slice().is_ok() {
                Ok((false, len, 1, Buf1Or2D::Borrowed1(ro)))
            } else {
                Ok((
                    false,
                    len,
                    1,
                    Buf1Or2D::Owned(ro.as_array().iter().copied().collect()),
                ))
            }
        }
        2 => {
            let arr = conv.cast::<PyArray2<T>>()?;
            let s = arr.shape();
            let ro = arr.readonly();
            if arr.is_c_contiguous() && ro.as_slice().is_ok() {
                Ok((true, s[0], s[1], Buf1Or2D::Borrowed2(ro)))
            } else {
                Ok((
                    true,
                    s[0],
                    s[1],
                    Buf1Or2D::Owned(copy_2d_row_major(&ro, s[0], s[1])),
                ))
            }
        }
        nd => Err(PyValueError::new_err(format!(
            "{name} must be a 1D or 2D array, got {nd}D"
        ))),
    }
}

fn extract_2d_or_3d<'py, T: Element + Copy>(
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
        nd => Err(PyValueError::new_err(format!(
            "{name} must be a 2D or 3D array, got {nd}D"
        ))),
    }
}

fn vec_to_py_values<'py, T: Element>(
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

fn check_layout_match(
    expected: (bool, usize, usize, usize),
    actual: (bool, usize, usize, usize),
    name: &str,
) -> PyResult<()> {
    if expected != actual {
        return Err(PyValueError::new_err(format!(
            "{name} layout/shape (is_3d={}, {}, {}, {}) must match t (is_3d={}, {}, {}, {})",
            actual.0, actual.1, actual.2, actual.3, expected.0, expected.1, expected.2, expected.3
        )));
    }
    Ok(())
}

type Apache927PyReturn<'py> = (
    Bound<'py, PyAny>,
    Option<Bound<'py, PyAny>>,
    Option<Bound<'py, PyAny>>,
    Option<Bound<'py, PyAny>>,
    Vec<Bound<'py, PyAny>>,
);

#[allow(clippy::too_many_arguments)]
fn run_apache_927_typed<'py, T: Element + Copy + ZeroAllocFloat>(
    py: Python<'py>,
    dtype_name: &str,
    t: &Bound<'py, PyAny>,
    u: Option<&Bound<'py, PyAny>>,
    v: Option<&Bound<'py, PyAny>>,
    q: Option<&Bound<'py, PyAny>>,
    tracer_objs: &[Bound<'py, PyAny>],
    ak_s: &[f64],
    bk_s: &[f64],
    ps_s: &[f64],
    target: ApacheTarget<'_>,
    nout: usize,
    tps_s: Option<&[f64]>,
    oro1_s: Option<&[f64]>,
    oro2_s: Option<&[f64]>,
    pts1_s: Option<&[f64]>,
    pts2_s: Option<&[f64]>,
    config: ApacheConfig,
    tc_opt: Option<ThermodynamicConstants>,
) -> PyResult<Apache927PyReturn<'py>> {
    let (is_3d, n_outer, nlev, n_inner, t_b) = extract_2d_or_3d::<T>(py, t, "t", dtype_name)?;
    let expected = (is_3d, n_outer, nlev, n_inner);

    let u_b = match u {
        Some(obj) => {
            let (u3, uo, ul, ui, buf) = extract_2d_or_3d::<T>(py, obj, "u", dtype_name)?;
            check_layout_match(expected, (u3, uo, ul, ui), "u")?;
            Some(buf)
        }
        None => None,
    };
    let v_b = match v {
        Some(obj) => {
            let (v3, vo, vl, vi, buf) = extract_2d_or_3d::<T>(py, obj, "v", dtype_name)?;
            check_layout_match(expected, (v3, vo, vl, vi), "v")?;
            Some(buf)
        }
        None => None,
    };
    let q_b = match q {
        Some(obj) => {
            let (q3, qo, ql, qi, buf) = extract_2d_or_3d::<T>(py, obj, "q", dtype_name)?;
            check_layout_match(expected, (q3, qo, ql, qi), "q")?;
            Some(buf)
        }
        None => None,
    };

    let mut tr_bufs: Vec<Buf2Or3D<'py, T>> = Vec::with_capacity(tracer_objs.len());
    for (idx, obj) in tracer_objs.iter().enumerate() {
        let (tr3, tro, trl, tri, buf) =
            extract_2d_or_3d::<T>(py, obj, &format!("tracers[{idx}]"), dtype_name)?;
        check_layout_match(expected, (tr3, tro, trl, tri), &format!("tracers[{idx}]"))?;
        tr_bufs.push(buf);
    }

    let t_s = t_b.as_slice();
    let u_s = u_b.as_ref().map(Buf2Or3D::as_slice);
    let v_s = v_b.as_ref().map(Buf2Or3D::as_slice);
    let q_s = q_b.as_ref().map(Buf2Or3D::as_slice);
    let tr_slices: Vec<&[T]> = tr_bufs.iter().map(Buf2Or3D::as_slice).collect();

    let res = py
        .detach(|| match tc_opt.as_ref() {
            Some(tc) => apache_remap_927_strided_with_constants(
                n_outer, nlev, n_inner, nout, t_s, u_s, v_s, q_s, &tr_slices, ak_s, bk_s, ps_s,
                target, tps_s, oro1_s, oro2_s, pts1_s, pts2_s, config, tc,
            ),
            None => apache_remap_927_strided(
                n_outer, nlev, n_inner, nout, t_s, u_s, v_s, q_s, &tr_slices, ak_s, bk_s, ps_s,
                target, tps_s, oro1_s, oro2_s, pts1_s, pts2_s, config,
            ),
        })
        .map_err(error_to_py)?;

    let t_out = vec_to_py_values(py, res.temperature, is_3d, n_outer, nout, n_inner)?;
    let u_out = res
        .u
        .map(|buf| vec_to_py_values(py, buf, is_3d, n_outer, nout, n_inner))
        .transpose()?;
    let v_out = res
        .v
        .map(|buf| vec_to_py_values(py, buf, is_3d, n_outer, nout, n_inner))
        .transpose()?;
    let q_out = res
        .q
        .map(|buf| vec_to_py_values(py, buf, is_3d, n_outer, nout, n_inner))
        .transpose()?;
    let mut tr_outs = Vec::with_capacity(res.tracers.len());
    for buf in res.tracers {
        tr_outs.push(vec_to_py_values(py, buf, is_3d, n_outer, nout, n_inner)?);
    }
    Ok((t_out, u_out, v_out, q_out, tr_outs))
}

/// General OpenIFS CY49R1 `APACHE` `927` coupled vertical interpolation (`PORO1 != PORO2`).
#[pyfunction]
#[pyo3(signature = (
    t,
    ak,
    bk,
    ps,
    *,
    u=None,
    v=None,
    q=None,
    tracers=None,
    target_levels=None,
    target_pressures=None,
    target_ak=None,
    target_bk=None,
    target_ps=None,
    source_orography=None,
    target_orography=None,
    pts1=None,
    pts2=None,
    enable_lescale=true,
    pdpblc=0.0,
    use_ctstar=None,
    constants=None
))]
#[allow(clippy::too_many_arguments)]
fn apache_remap_927<'py>(
    py: Python<'py>,
    t: &Bound<'py, PyAny>,
    ak: &Bound<'py, PyAny>,
    bk: &Bound<'py, PyAny>,
    ps: &Bound<'py, PyAny>,
    u: Option<&Bound<'py, PyAny>>,
    v: Option<&Bound<'py, PyAny>>,
    q: Option<&Bound<'py, PyAny>>,
    tracers: Option<&Bound<'py, PyAny>>,
    target_levels: Option<&Bound<'py, PyAny>>,
    target_pressures: Option<&Bound<'py, PyAny>>,
    target_ak: Option<&Bound<'py, PyAny>>,
    target_bk: Option<&Bound<'py, PyAny>>,
    target_ps: Option<&Bound<'py, PyAny>>,
    source_orography: Option<&Bound<'py, PyAny>>,
    target_orography: Option<&Bound<'py, PyAny>>,
    pts1: Option<&Bound<'py, PyAny>>,
    pts2: Option<&Bound<'py, PyAny>>,
    enable_lescale: bool,
    pdpblc: f64,
    use_ctstar: Option<bool>,
    constants: Option<&Bound<'py, PyAny>>,
) -> PyResult<Apache927PyReturn<'py>> {
    if u.is_some() != v.is_some() {
        return Err(PyValueError::new_err(
            "u and v must either both be provided or both be None",
        ));
    }
    let tc_opt = extract_constants(py, constants)?;
    let ak_b = extract_1d::<f64>(py, ak, "ak", "float64")?;
    let bk_b = extract_1d::<f64>(py, bk, "bk", "float64")?;
    let (_, _, _, ps_b) = extract_1d_or_2d::<f64>(py, ps, "ps", "float64")?;
    let tps_b = match target_ps {
        Some(obj) => Some(extract_1d_or_2d::<f64>(py, obj, "target_ps", "float64")?.3),
        None => None,
    };
    let oro1_b = match source_orography {
        Some(obj) => Some(extract_1d_or_2d::<f64>(py, obj, "source_orography", "float64")?.3),
        None => None,
    };
    let oro2_b = match target_orography {
        Some(obj) => Some(extract_1d_or_2d::<f64>(py, obj, "target_orography", "float64")?.3),
        None => None,
    };
    let pts1_b = match pts1 {
        Some(obj) => Some(extract_1d_or_2d::<f64>(py, obj, "pts1", "float64")?.3),
        None => None,
    };
    let pts2_b = match pts2 {
        Some(obj) => Some(extract_1d_or_2d::<f64>(py, obj, "pts2", "float64")?.3),
        None => None,
    };

    let mode_count = usize::from(target_levels.is_some())
        + usize::from(target_pressures.is_some())
        + usize::from(target_ak.is_some() || target_bk.is_some());
    if mode_count != 1 {
        return Err(PyValueError::new_err(
            "specify exactly one of target_levels, target_pressures, or (target_ak, target_bk)",
        ));
    }

    let tlv_b = match target_levels {
        Some(obj) => Some(extract_1d::<f64>(py, obj, "target_levels", "float64")?),
        None => None,
    };
    let tp_b = match target_pressures {
        Some(obj) => Some(extract_2d_or_3d::<f64>(
            py,
            obj,
            "target_pressures",
            "float64",
        )?),
        None => None,
    };
    let tak_b = match (target_ak, target_bk) {
        (Some(a), Some(b)) => Some((
            extract_1d::<f64>(py, a, "target_ak", "float64")?,
            extract_1d::<f64>(py, b, "target_bk", "float64")?,
        )),
        (None, None) => None,
        _ => {
            return Err(PyValueError::new_err(
                "target_ak and target_bk must be provided together",
            ));
        }
    };

    let (target, nout): (ApacheTarget<'_>, usize) = if let Some(ref b) = tlv_b {
        let s = b.as_slice();
        (ApacheTarget::Constant(s), s.len())
    } else if let Some((_, _, nout_tp, _, ref b)) = tp_b {
        (ApacheTarget::PerColumn(b.as_slice()), nout_tp)
    } else if let Some((ref ak_t, ref bk_t)) = tak_b {
        let a_s = ak_t.as_slice();
        let b_s = bk_t.as_slice();
        if a_s.len() < 2 {
            return Err(PyValueError::new_err(
                "target_ak/target_bk must contain at least 2 half levels",
            ));
        }
        (ApacheTarget::Hybrid { ak: a_s, bk: b_s }, a_s.len() - 1)
    } else {
        unreachable!("validated mode_count == 1");
    };

    let mut tracer_objs: Vec<Bound<'py, PyAny>> = Vec::new();
    if let Some(seq) = tracers {
        for item in seq.try_iter()? {
            tracer_objs.push(item?);
        }
    }

    let all_f32 = is_f32_values(t)
        && u.map(is_f32_values).unwrap_or(true)
        && v.map(is_f32_values).unwrap_or(true)
        && q.map(is_f32_values).unwrap_or(true)
        && tracer_objs.iter().all(is_f32_values);

    let config = ApacheConfig {
        enable_lescale,
        pdpblc,
        use_ctstar: use_ctstar.unwrap_or(false),
    };

    let ak_s = ak_b.as_slice();
    let bk_s = bk_b.as_slice();
    let ps_s = ps_b.as_slice();
    let tps_s = tps_b.as_ref().map(Buf1Or2D::as_slice);
    let oro1_s = oro1_b.as_ref().map(Buf1Or2D::as_slice);
    let oro2_s = oro2_b.as_ref().map(Buf1Or2D::as_slice);
    let pts1_s = pts1_b.as_ref().map(Buf1Or2D::as_slice);
    let pts2_s = pts2_b.as_ref().map(Buf1Or2D::as_slice);

    if all_f32 {
        run_apache_927_typed::<f32>(
            py,
            "float32",
            t,
            u,
            v,
            q,
            &tracer_objs,
            ak_s,
            bk_s,
            ps_s,
            target,
            nout,
            tps_s,
            oro1_s,
            oro2_s,
            pts1_s,
            pts2_s,
            config,
            tc_opt,
        )
    } else {
        run_apache_927_typed::<f64>(
            py,
            "float64",
            t,
            u,
            v,
            q,
            &tracer_objs,
            ak_s,
            bk_s,
            ps_s,
            target,
            nout,
            tps_s,
            oro1_s,
            oro2_s,
            pts1_s,
            pts2_s,
            config,
            tc_opt,
        )
    }
}

/// Compute target surface pressure (`PEPS2`) via OpenIFS CY49R1 `GPHPRE` + `GPGEO` + `CTSTAR` + `FPPS`.
#[pyfunction]
#[pyo3(signature = (t, ak, bk, ps, source_orography, target_orography, q=None, *, constants=None))]
#[allow(clippy::too_many_arguments)]
fn fpps_terrain_ps<'py>(
    py: Python<'py>,
    t: &Bound<'py, PyAny>,
    ak: &Bound<'py, PyAny>,
    bk: &Bound<'py, PyAny>,
    ps: &Bound<'py, PyAny>,
    source_orography: &Bound<'py, PyAny>,
    target_orography: &Bound<'py, PyAny>,
    q: Option<&Bound<'py, PyAny>>,
    constants: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyAny>> {
    let tc_opt = extract_constants(py, constants)?;
    let ak_b = extract_1d::<f64>(py, ak, "ak", "float64")?;
    let bk_b = extract_1d::<f64>(py, bk, "bk", "float64")?;
    let (ps_2d, ps_d0, ps_d1, ps_b) = extract_1d_or_2d::<f64>(py, ps, "ps", "float64")?;
    let (_, _, _, oro1_b) =
        extract_1d_or_2d::<f64>(py, source_orography, "source_orography", "float64")?;
    let (_, _, _, oro2_b) =
        extract_1d_or_2d::<f64>(py, target_orography, "target_orography", "float64")?;

    let ak_s = ak_b.as_slice();
    let bk_s = bk_b.as_slice();
    let ps_s = ps_b.as_slice();
    let oro1_s = oro1_b.as_slice();
    let oro2_s = oro2_b.as_slice();

    let all_f32 = is_f32_values(t) && q.map(is_f32_values).unwrap_or(true);
    let out_vec = if all_f32 {
        let (is_3d, n_outer, nlev, n_inner, t_b) = extract_2d_or_3d::<f32>(py, t, "t", "float32")?;
        let q_b = match q {
            Some(obj) => {
                let (q3, qo, ql, qi, buf) = extract_2d_or_3d::<f32>(py, obj, "q", "float32")?;
                check_layout_match((is_3d, n_outer, nlev, n_inner), (q3, qo, ql, qi), "q")?;
                Some(buf)
            }
            None => None,
        };
        let t_s = t_b.as_slice();
        let q_s = q_b.as_ref().map(Buf2Or3D::as_slice);
        py.detach(|| match tc_opt.as_ref() {
            Some(tc) => fpps_terrain_ps_strided_with_constants(
                t_s, q_s, n_outer, nlev, n_inner, ak_s, bk_s, ps_s, oro1_s, oro2_s, tc,
            ),
            None => fpps_terrain_ps_strided(
                t_s, q_s, n_outer, nlev, n_inner, ak_s, bk_s, ps_s, oro1_s, oro2_s,
            ),
        })
        .map_err(error_to_py)?
    } else {
        let (is_3d, n_outer, nlev, n_inner, t_b) = extract_2d_or_3d::<f64>(py, t, "t", "float64")?;
        let q_b = match q {
            Some(obj) => {
                let (q3, qo, ql, qi, buf) = extract_2d_or_3d::<f64>(py, obj, "q", "float64")?;
                check_layout_match((is_3d, n_outer, nlev, n_inner), (q3, qo, ql, qi), "q")?;
                Some(buf)
            }
            None => None,
        };
        let t_s = t_b.as_slice();
        let q_s = q_b.as_ref().map(Buf2Or3D::as_slice);
        py.detach(|| match tc_opt.as_ref() {
            Some(tc) => fpps_terrain_ps_strided_with_constants(
                t_s, q_s, n_outer, nlev, n_inner, ak_s, bk_s, ps_s, oro1_s, oro2_s, tc,
            ),
            None => fpps_terrain_ps_strided(
                t_s, q_s, n_outer, nlev, n_inner, ak_s, bk_s, ps_s, oro1_s, oro2_s,
            ),
        })
        .map_err(error_to_py)?
    };

    if ps_2d {
        let arr = Array2::from_shape_vec((ps_d0, ps_d1), out_vec).map_err(|e| {
            PyValueError::new_err(format!("failed to shape ({ps_d0}, {ps_d1}) array: {e}"))
        })?;
        Ok(arr.into_pyarray(py).into_any())
    } else {
        let arr = Array1::from_vec(out_vec);
        Ok(arr.into_pyarray(py).into_any())
    }
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(apache_remap_927, m)?)?;
    m.add_function(wrap_pyfunction!(fpps_terrain_ps, m)?)?;
    Ok(())
}
