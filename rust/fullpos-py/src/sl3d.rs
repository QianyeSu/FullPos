//! PyO3 bindings for OpenIFS CY49R1 3D Semi-Lagrangian point and trajectory interpolation.
//!
//! Exposes GIL-released, Rayon-parallel, native `f32`/`f64` entry points:
//! - `sl3d_interpolate_pressure`
//! - `sl3d_interpolate_hybrid`
//! - `Sl3dPlan` (`from_pressure`, `from_hybrid`, `apply`) for zero-redundant-weight
//!   multi-variable Dataset interpolation.

use fullpos_core::FullposFloat;
use fullpos_vertical::{
    sl3d_interpolate_hybrid as rs_sl3d_interpolate_hybrid,
    sl3d_interpolate_hybrid_many as rs_sl3d_interpolate_hybrid_many,
    sl3d_interpolate_pressure as rs_sl3d_interpolate_pressure,
    sl3d_interpolate_pressure_many as rs_sl3d_interpolate_pressure_many, Sl3dBounds,
    Sl3dHorizontalGrid, Sl3dMethod, Sl3dPlan, Sl3dStencil,
};
use numpy::ndarray::{Array1, Array2};
use numpy::{
    Element, IntoPyArray, PyArray1, PyArray2, PyArray3, PyArray4, PyArrayDyn, PyArrayMethods,
    PyReadonlyArray1, PyReadonlyArrayDyn, PyUntypedArray, PyUntypedArrayMethods,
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

enum BufND<'py, T: Element> {
    Borrowed(PyReadonlyArrayDyn<'py, T>),
    Owned(Vec<T>),
}

impl<T: Element> BufND<'_, T> {
    #[inline]
    fn as_slice(&self) -> &[T] {
        match self {
            Self::Borrowed(ro) => ro
                .as_slice()
                .expect("BufND::Borrowed is guaranteed C-contiguous"),
            Self::Owned(v) => v.as_slice(),
        }
    }
}

#[inline]
fn is_f32_nd(obj: &Bound<'_, PyAny>) -> bool {
    obj.cast::<PyArray2<f32>>().is_ok()
        || obj.cast::<PyArray3<f32>>().is_ok()
        || obj.cast::<PyArray4<f32>>().is_ok()
        || obj.cast::<PyArray1<f32>>().is_ok()
        || obj.cast::<PyArrayDyn<f32>>().is_ok()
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

fn extract_nd<'py, T: Element + Copy>(
    py: Python<'py>,
    obj: &Bound<'py, PyAny>,
    name: &str,
    dtype_name: &str,
) -> PyResult<(Vec<usize>, BufND<'py, T>)> {
    if let Ok(arr) = obj.cast::<PyArrayDyn<T>>() {
        let shape = arr.shape().to_vec();
        let ro = arr.readonly();
        if arr.is_c_contiguous() && ro.as_slice().is_ok() {
            return Ok((shape, BufND::Borrowed(ro)));
        }
        return Ok((shape, BufND::Owned(ro.as_array().iter().copied().collect())));
    }
    let np = py.import("numpy")?;
    let conv = np.call_method1("ascontiguousarray", (obj, dtype_name))?;
    let arr = conv.cast::<PyArrayDyn<T>>().map_err(|_| {
        PyValueError::new_err(format!(
            "{name} could not be converted to a {dtype_name} array"
        ))
    })?;
    let shape = arr.shape().to_vec();
    let ro = arr.readonly();
    if arr.is_c_contiguous() && ro.as_slice().is_ok() {
        Ok((shape, BufND::Borrowed(ro)))
    } else {
        Ok((shape, BufND::Owned(ro.as_array().iter().copied().collect())))
    }
}

fn parse_data_shape(
    shape: &[usize],
    batch_fields: bool,
    npts_horiz: usize,
) -> PyResult<(usize, usize)> {
    if batch_fields {
        match shape.len() {
            3 => {
                if shape[2] != npts_horiz {
                    return Err(PyValueError::new_err(format!(
                        "batched packed data trailing dim {} does not match npts_horiz {npts_horiz}",
                        shape[2]
                    )));
                }
                Ok((shape[0], shape[1]))
            }
            4 => {
                if shape[2] * shape[3] != npts_horiz {
                    return Err(PyValueError::new_err(format!(
                        "batched regular data horizontal shape ({}, {}) does not match npts_horiz {npts_horiz}",
                        shape[2], shape[3]
                    )));
                }
                Ok((shape[0], shape[1]))
            }
            d => Err(PyValueError::new_err(format!(
                "batched data must be 3D (nbatch, nlev, npts) or 4D (nbatch, nlev, nlat, nlon), got {d}D"
            ))),
        }
    } else {
        match shape.len() {
            2 => {
                if shape[1] != npts_horiz {
                    return Err(PyValueError::new_err(format!(
                        "packed data trailing dim {} does not match npts_horiz {npts_horiz}",
                        shape[1]
                    )));
                }
                Ok((1, shape[0]))
            }
            3 => {
                if shape[1] * shape[2] != npts_horiz {
                    return Err(PyValueError::new_err(format!(
                        "regular data horizontal shape ({}, {}) does not match npts_horiz {npts_horiz}",
                        shape[1], shape[2]
                    )));
                }
                Ok((1, shape[0]))
            }
            d => Err(PyValueError::new_err(format!(
                "data must be 2D (nlev, npts) or 3D (nlev, nlat, nlon), got {d}D"
            ))),
        }
    }
}

fn parse_sp_shape(shape: &[usize], nbatch: usize, npts_horiz: usize) -> PyResult<bool> {
    match shape.len() {
        1 => {
            if shape[0] != npts_horiz {
                return Err(PyValueError::new_err(format!(
                    "1D sp length {} does not match npts_horiz {npts_horiz}",
                    shape[0]
                )));
            }
            Ok(true)
        }
        2 => {
            if shape[0] * shape[1] == npts_horiz {
                Ok(true)
            } else if shape[0] == nbatch && shape[1] == npts_horiz {
                Ok(false)
            } else {
                Err(PyValueError::new_err(format!(
                    "2D sp shape {:?} does not match npts_horiz {npts_horiz} or (nbatch={nbatch}, npts_horiz={npts_horiz})",
                    shape
                )))
            }
        }
        3 => {
            if shape[0] == nbatch && shape[1] * shape[2] == npts_horiz {
                Ok(false)
            } else {
                Err(PyValueError::new_err(format!(
                    "3D sp shape {:?} does not match (nbatch={nbatch}, npts_horiz={npts_horiz})",
                    shape
                )))
            }
        }
        d => Err(PyValueError::new_err(format!(
            "sp must be 1D, 2D, or 3D, got {d}D"
        ))),
    }
}

fn build_horiz_grid(
    py: Python<'_>,
    nloen: &Bound<'_, PyAny>,
    src_lats_rad: &Bound<'_, PyAny>,
    lon0_rad: f64,
    lat_reversed: bool,
) -> PyResult<Sl3dHorizontalGrid> {
    let nloen_b = extract_1d::<i32>(py, nloen, "nloen", "int32")?;
    let lats_b = extract_1d::<f64>(py, src_lats_rad, "src_lats_rad", "float64")?;
    let nloen_usize: Vec<usize> = nloen_b
        .as_slice()
        .iter()
        .enumerate()
        .map(|(i, &v)| {
            if v <= 0 {
                Err(PyValueError::new_err(format!(
                    "nloen[{i}] must be positive, got {v}"
                )))
            } else {
                Ok(v as usize)
            }
        })
        .collect::<PyResult<_>>()?;
    Sl3dHorizontalGrid::new(&nloen_usize, lats_b.as_slice(), lon0_rad, lat_reversed)
        .map_err(error_to_py)
}

fn out_to_py<'py, T: FullposFloat + Element>(
    py: Python<'py>,
    out: Vec<T>,
    batch_fields: bool,
    nbatch: usize,
    n_pts: usize,
) -> PyResult<Bound<'py, PyAny>> {
    if batch_fields {
        let arr = Array2::from_shape_vec((nbatch, n_pts), out)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(arr.into_pyarray(py).into_any())
    } else {
        Ok(Array1::from_vec(out).into_pyarray(py).into_any())
    }
}

fn resolve_method_and_stencil(
    method: &str,
    stencil: Option<&str>,
) -> PyResult<(Sl3dMethod, Sl3dStencil)> {
    let (m, default_s) = Sl3dMethod::parse_with_default_stencil(method).map_err(error_to_py)?;
    let s = match stencil {
        Some(st) => Sl3dStencil::parse(st).map_err(error_to_py)?,
        None => default_s,
    };
    Ok((m, s))
}

/// Reusable precomputed 3D Semi-Lagrangian stencil plan shared across Dataset variables.
#[pyclass(name = "Sl3dPlan", frozen)]
pub(crate) struct PySl3dPlan {
    inner: Sl3dPlan,
}

#[pymethods]
impl PySl3dPlan {
    #[staticmethod]
    #[pyo3(signature = (
        nloen,
        src_lats_rad,
        lon0_rad,
        lat_reversed,
        levels,
        target_lats_rad,
        target_lons_rad,
        target_levels,
        method = "cubic_qm",
        log_p = false,
        bounds = "clamp",
        stencil = None,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn from_pressure(
        py: Python<'_>,
        nloen: &Bound<'_, PyAny>,
        src_lats_rad: &Bound<'_, PyAny>,
        lon0_rad: f64,
        lat_reversed: bool,
        levels: &Bound<'_, PyAny>,
        target_lats_rad: &Bound<'_, PyAny>,
        target_lons_rad: &Bound<'_, PyAny>,
        target_levels: &Bound<'_, PyAny>,
        method: &str,
        log_p: bool,
        bounds: &str,
        stencil: Option<&str>,
    ) -> PyResult<Self> {
        let (method_e, stencil_e) = resolve_method_and_stencil(method, stencil)?;
        let bounds_e = Sl3dBounds::parse(bounds).map_err(error_to_py)?;
        let grid = build_horiz_grid(py, nloen, src_lats_rad, lon0_rad, lat_reversed)?;
        let levels_b = extract_1d::<f64>(py, levels, "levels", "float64")?;
        let qlat_b = extract_1d::<f64>(py, target_lats_rad, "target_lats_rad", "float64")?;
        let qlon_b = extract_1d::<f64>(py, target_lons_rad, "target_lons_rad", "float64")?;
        let qlev_b = extract_1d::<f64>(py, target_levels, "target_levels", "float64")?;
        let (lev_s, qlat_s, qlon_s, qlev_s) = (
            levels_b.as_slice(),
            qlat_b.as_slice(),
            qlon_b.as_slice(),
            qlev_b.as_slice(),
        );
        let inner = py
            .detach(|| {
                Sl3dPlan::from_pressure(
                    &grid, lev_s, qlat_s, qlon_s, qlev_s, method_e, stencil_e, log_p, bounds_e,
                )
            })
            .map_err(error_to_py)?;
        Ok(Self { inner })
    }

    #[staticmethod]
    #[pyo3(signature = (
        nloen,
        src_lats_rad,
        lon0_rad,
        lat_reversed,
        ak,
        bk,
        sp,
        nlev,
        target_lats_rad,
        target_lons_rad,
        target_levels,
        method = "cubic_qm",
        log_p = false,
        bounds = "clamp",
        stencil = None,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn from_hybrid(
        py: Python<'_>,
        nloen: &Bound<'_, PyAny>,
        src_lats_rad: &Bound<'_, PyAny>,
        lon0_rad: f64,
        lat_reversed: bool,
        ak: &Bound<'_, PyAny>,
        bk: &Bound<'_, PyAny>,
        sp: &Bound<'_, PyAny>,
        nlev: usize,
        target_lats_rad: &Bound<'_, PyAny>,
        target_lons_rad: &Bound<'_, PyAny>,
        target_levels: &Bound<'_, PyAny>,
        method: &str,
        log_p: bool,
        bounds: &str,
        stencil: Option<&str>,
    ) -> PyResult<Self> {
        let (method_e, stencil_e) = resolve_method_and_stencil(method, stencil)?;
        let bounds_e = Sl3dBounds::parse(bounds).map_err(error_to_py)?;
        let grid = build_horiz_grid(py, nloen, src_lats_rad, lon0_rad, lat_reversed)?;
        let ak_b = extract_1d::<f64>(py, ak, "ak", "float64")?;
        let bk_b = extract_1d::<f64>(py, bk, "bk", "float64")?;
        let qlat_b = extract_1d::<f64>(py, target_lats_rad, "target_lats_rad", "float64")?;
        let qlon_b = extract_1d::<f64>(py, target_lons_rad, "target_lons_rad", "float64")?;
        let qlev_b = extract_1d::<f64>(py, target_levels, "target_levels", "float64")?;

        let (sp_shape, sp_b) = extract_nd::<f64>(py, sp, "sp", "float64")?;
        let sp_shared = parse_sp_shape(&sp_shape, 1, grid.npts_horiz)?;
        if !sp_shared {
            return Err(PyValueError::new_err(
                "Sl3dPlan.from_hybrid requires a single 2D/1D surface pressure field",
            ));
        }
        let (ak_s, bk_s, sp_s, qlat_s, qlon_s, qlev_s) = (
            ak_b.as_slice(),
            bk_b.as_slice(),
            sp_b.as_slice(),
            qlat_b.as_slice(),
            qlon_b.as_slice(),
            qlev_b.as_slice(),
        );
        let inner = py
            .detach(|| {
                Sl3dPlan::from_hybrid(
                    &grid, ak_s, bk_s, sp_s, nlev, qlat_s, qlon_s, qlev_s, method_e, stencil_e,
                    log_p, bounds_e,
                )
            })
            .map_err(error_to_py)?;
        Ok(Self { inner })
    }

    #[pyo3(signature = (data, batch_fields = None))]
    fn apply<'py>(
        &self,
        py: Python<'py>,
        data: &Bound<'py, PyAny>,
        batch_fields: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let batched = extract_truthy(batch_fields, false)?;
        let npts_horiz = self.inner.npts_horiz();
        let n_pts = self.inner.n_pts();
        if is_f32_nd(data) {
            let (shape, buf) = extract_nd::<f32>(py, data, "data", "float32")?;
            let (nbatch, nlev) = parse_data_shape(&shape, batched, npts_horiz)?;
            if nlev != self.inner.nlev() {
                return Err(PyValueError::new_err(format!(
                    "data nlev {nlev} does not match plan nlev {}",
                    self.inner.nlev()
                )));
            }
            let s = buf.as_slice();
            let out = py
                .detach(|| self.inner.apply_batch(s, nbatch))
                .map_err(error_to_py)?;
            out_to_py(py, out, batched, nbatch, n_pts)
        } else {
            let (shape, buf) = extract_nd::<f64>(py, data, "data", "float64")?;
            let (nbatch, nlev) = parse_data_shape(&shape, batched, npts_horiz)?;
            if nlev != self.inner.nlev() {
                return Err(PyValueError::new_err(format!(
                    "data nlev {nlev} does not match plan nlev {}",
                    self.inner.nlev()
                )));
            }
            let s = buf.as_slice();
            let out = py
                .detach(|| self.inner.apply_batch(s, nbatch))
                .map_err(error_to_py)?;
            out_to_py(py, out, batched, nbatch, n_pts)
        }
    }

    #[getter]
    fn n_pts(&self) -> usize {
        self.inner.n_pts()
    }

    #[getter]
    fn nlev(&self) -> usize {
        self.inner.nlev()
    }

    #[getter]
    fn npts_horiz(&self) -> usize {
        self.inner.npts_horiz()
    }
}

/// 3D Semi-Lagrangian point/trajectory interpolation on pressure levels.
#[pyfunction]
#[pyo3(signature = (
    data,
    nloen,
    src_lats_rad,
    lon0_rad,
    lat_reversed,
    levels,
    target_lats_rad,
    target_lons_rad,
    target_levels,
    method = "cubic_qm",
    log_p = false,
    bounds = "clamp",
    batch_fields = None,
    stencil = None,
))]
#[allow(clippy::too_many_arguments)]
fn sl3d_interpolate_pressure<'py>(
    py: Python<'py>,
    data: &Bound<'py, PyAny>,
    nloen: &Bound<'py, PyAny>,
    src_lats_rad: &Bound<'py, PyAny>,
    lon0_rad: f64,
    lat_reversed: bool,
    levels: &Bound<'py, PyAny>,
    target_lats_rad: &Bound<'py, PyAny>,
    target_lons_rad: &Bound<'py, PyAny>,
    target_levels: &Bound<'py, PyAny>,
    method: &str,
    log_p: bool,
    bounds: &str,
    batch_fields: Option<&Bound<'py, PyAny>>,
    stencil: Option<&str>,
) -> PyResult<Bound<'py, PyAny>> {
    let batched = extract_truthy(batch_fields, false)?;
    let (method_e, stencil_e) = resolve_method_and_stencil(method, stencil)?;
    let bounds_e = Sl3dBounds::parse(bounds).map_err(error_to_py)?;
    let grid = build_horiz_grid(py, nloen, src_lats_rad, lon0_rad, lat_reversed)?;
    let levels_b = extract_1d::<f64>(py, levels, "levels", "float64")?;
    let qlat_b = extract_1d::<f64>(py, target_lats_rad, "target_lats_rad", "float64")?;
    let qlon_b = extract_1d::<f64>(py, target_lons_rad, "target_lons_rad", "float64")?;
    let qlev_b = extract_1d::<f64>(py, target_levels, "target_levels", "float64")?;
    let (lev_s, qlat_s, qlon_s, qlev_s) = (
        levels_b.as_slice(),
        qlat_b.as_slice(),
        qlon_b.as_slice(),
        qlev_b.as_slice(),
    );
    let n_pts = qlat_s.len();

    macro_rules! run_typed {
        ($t:ty, $dname:expr) => {{
            let (shape, buf) = extract_nd::<$t>(py, data, "data", $dname)?;
            let (nbatch, nlev) = parse_data_shape(&shape, batched, grid.npts_horiz)?;
            if nlev != lev_s.len() {
                return Err(PyValueError::new_err(format!(
                    "data nlev {nlev} does not match levels length {}",
                    lev_s.len()
                )));
            }
            let d_s = buf.as_slice();
            let out = py
                .detach(|| {
                    rs_sl3d_interpolate_pressure(
                        d_s, nbatch, &grid, lev_s, qlat_s, qlon_s, qlev_s, method_e, stencil_e,
                        log_p, bounds_e,
                    )
                })
                .map_err(error_to_py)?;
            out_to_py(py, out, batched, nbatch, n_pts)
        }};
    }

    if is_f32_nd(data) {
        run_typed!(f32, "float32")
    } else {
        run_typed!(f64, "float64")
    }
}

fn many_outs_to_py<'py, T: Element + Copy>(
    py: Python<'py>,
    outs: Vec<Vec<T>>,
    n_fields: usize,
    batched: bool,
    nbatch: usize,
    n_pts: usize,
) -> PyResult<Vec<Bound<'py, PyAny>>> {
    if !batched {
        return Ok(outs
            .into_iter()
            .map(|v| PyArray1::from_vec(py, v).into_any())
            .collect());
    }
    let mut result = Vec::with_capacity(n_fields);
    let mut iter = outs.into_iter();
    for _ in 0..n_fields {
        let mut flat = Vec::with_capacity(nbatch * n_pts);
        for _ in 0..nbatch {
            flat.extend_from_slice(&iter.next().expect("matching field slice count"));
        }
        let arr = Array2::from_shape_vec((nbatch, n_pts), flat)
            .map_err(|e| PyValueError::new_err(format!("output shape error: {e}")))?;
        result.push(arr.into_pyarray(py).into_any());
    }
    Ok(result)
}

/// Zero-plan fused multi-variable 3D interpolation on pressure levels.
#[pyfunction]
#[pyo3(signature = (
    fields,
    nloen,
    src_lats_rad,
    lon0_rad,
    lat_reversed,
    levels,
    target_lats_rad,
    target_lons_rad,
    target_levels,
    method = "cubic_qm",
    log_p = false,
    bounds = "clamp",
    batch_fields = None,
    stencil = None,
))]
#[allow(clippy::too_many_arguments)]
fn sl3d_interpolate_pressure_many<'py>(
    py: Python<'py>,
    fields: Vec<Bound<'py, PyAny>>,
    nloen: &Bound<'py, PyAny>,
    src_lats_rad: &Bound<'py, PyAny>,
    lon0_rad: f64,
    lat_reversed: bool,
    levels: &Bound<'py, PyAny>,
    target_lats_rad: &Bound<'py, PyAny>,
    target_lons_rad: &Bound<'py, PyAny>,
    target_levels: &Bound<'py, PyAny>,
    method: &str,
    log_p: bool,
    bounds: &str,
    batch_fields: Option<&Bound<'py, PyAny>>,
    stencil: Option<&str>,
) -> PyResult<Vec<Bound<'py, PyAny>>> {
    let batched = extract_truthy(batch_fields, false)?;
    let (method_e, stencil_e) = resolve_method_and_stencil(method, stencil)?;
    let bounds_e = Sl3dBounds::parse(bounds).map_err(error_to_py)?;
    let grid = build_horiz_grid(py, nloen, src_lats_rad, lon0_rad, lat_reversed)?;
    let levels_b = extract_1d::<f64>(py, levels, "levels", "float64")?;
    let qlat_b = extract_1d::<f64>(py, target_lats_rad, "target_lats_rad", "float64")?;
    let qlon_b = extract_1d::<f64>(py, target_lons_rad, "target_lons_rad", "float64")?;
    let qlev_b = extract_1d::<f64>(py, target_levels, "target_levels", "float64")?;
    if fields.is_empty() {
        return Ok(Vec::new());
    }
    let (lev_s, qlat_s, qlon_s, qlev_s) = (
        levels_b.as_slice(),
        qlat_b.as_slice(),
        qlon_b.as_slice(),
        qlev_b.as_slice(),
    );
    let n_pts = qlat_s.len();
    let n_fields = fields.len();

    macro_rules! run_typed_many {
        ($t:ty, $dname:expr) => {{
            let mut bufs = Vec::with_capacity(n_fields);
            let mut common_nbatch: Option<usize> = None;
            for f in &fields {
                let (shape, buf) = extract_nd::<$t>(py, f, "fields", $dname)?;
                let (nbatch, nlev) = parse_data_shape(&shape, batched, grid.npts_horiz)?;
                if nlev != lev_s.len() {
                    return Err(PyValueError::new_err(format!(
                        "data nlev {nlev} does not match levels length {}",
                        lev_s.len()
                    )));
                }
                if let Some(prev) = common_nbatch {
                    if prev != nbatch {
                        return Err(PyValueError::new_err(format!(
                            "all fields must have identical batch count ({prev} vs {nbatch})"
                        )));
                    }
                } else {
                    common_nbatch = Some(nbatch);
                }
                bufs.push(buf);
            }
            let nbatch = common_nbatch.unwrap_or(1);
            let field_len = lev_s.len() * grid.npts_horiz;
            let mut slices: Vec<&[$t]> = Vec::with_capacity(n_fields * nbatch);
            for b in &bufs {
                let s = b.as_slice();
                for bi in 0..nbatch {
                    slices.push(&s[bi * field_len..(bi + 1) * field_len]);
                }
            }
            let outs = py
                .detach(|| {
                    rs_sl3d_interpolate_pressure_many(
                        &slices, &grid, lev_s, qlat_s, qlon_s, qlev_s, method_e, stencil_e, log_p,
                        bounds_e,
                    )
                })
                .map_err(error_to_py)?;
            many_outs_to_py(py, outs, n_fields, batched, nbatch, n_pts)
        }};
    }

    if is_f32_nd(&fields[0]) {
        run_typed_many!(f32, "float32")
    } else {
        run_typed_many!(f64, "float64")
    }
}

/// Zero-plan fused multi-variable 3D interpolation on hybrid `(ak, bk, sp)` model levels.
#[pyfunction]
#[pyo3(signature = (
    fields,
    nloen,
    src_lats_rad,
    lon0_rad,
    lat_reversed,
    ak,
    bk,
    sp,
    target_lats_rad,
    target_lons_rad,
    target_levels,
    method = "cubic_qm",
    log_p = false,
    bounds = "clamp",
    batch_fields = None,
    stencil = None,
))]
#[allow(clippy::too_many_arguments)]
fn sl3d_interpolate_hybrid_many<'py>(
    py: Python<'py>,
    fields: Vec<Bound<'py, PyAny>>,
    nloen: &Bound<'py, PyAny>,
    src_lats_rad: &Bound<'py, PyAny>,
    lon0_rad: f64,
    lat_reversed: bool,
    ak: &Bound<'py, PyAny>,
    bk: &Bound<'py, PyAny>,
    sp: &Bound<'py, PyAny>,
    target_lats_rad: &Bound<'py, PyAny>,
    target_lons_rad: &Bound<'py, PyAny>,
    target_levels: &Bound<'py, PyAny>,
    method: &str,
    log_p: bool,
    bounds: &str,
    batch_fields: Option<&Bound<'py, PyAny>>,
    stencil: Option<&str>,
) -> PyResult<Vec<Bound<'py, PyAny>>> {
    let batched = extract_truthy(batch_fields, false)?;
    let (method_e, stencil_e) = resolve_method_and_stencil(method, stencil)?;
    let bounds_e = Sl3dBounds::parse(bounds).map_err(error_to_py)?;
    let grid = build_horiz_grid(py, nloen, src_lats_rad, lon0_rad, lat_reversed)?;
    let ak_b = extract_1d::<f64>(py, ak, "ak", "float64")?;
    let bk_b = extract_1d::<f64>(py, bk, "bk", "float64")?;
    let qlat_b = extract_1d::<f64>(py, target_lats_rad, "target_lats_rad", "float64")?;
    let qlon_b = extract_1d::<f64>(py, target_lons_rad, "target_lons_rad", "float64")?;
    let qlev_b = extract_1d::<f64>(py, target_levels, "target_levels", "float64")?;
    if fields.is_empty() {
        return Ok(Vec::new());
    }
    let (ak_s, bk_s, qlat_s, qlon_s, qlev_s) = (
        ak_b.as_slice(),
        bk_b.as_slice(),
        qlat_b.as_slice(),
        qlon_b.as_slice(),
        qlev_b.as_slice(),
    );
    let n_pts = qlat_s.len();
    let n_fields = fields.len();

    macro_rules! run_typed_many {
        ($t:ty, $dname:expr) => {{
            let mut bufs = Vec::with_capacity(n_fields);
            let mut common_nbatch: Option<usize> = None;
            let mut common_nlev: Option<usize> = None;
            for f in &fields {
                let (shape, buf) = extract_nd::<$t>(py, f, "fields", $dname)?;
                let (nbatch, nlev) = parse_data_shape(&shape, batched, grid.npts_horiz)?;
                if let Some(prev_l) = common_nlev {
                    if prev_l != nlev {
                        return Err(PyValueError::new_err(format!(
                            "all fields must have identical nlev ({prev_l} vs {nlev})"
                        )));
                    }
                } else {
                    common_nlev = Some(nlev);
                }
                if let Some(prev_b) = common_nbatch {
                    if prev_b != nbatch {
                        return Err(PyValueError::new_err(format!(
                            "all fields must have identical batch count ({prev_b} vs {nbatch})"
                        )));
                    }
                } else {
                    common_nbatch = Some(nbatch);
                }
                bufs.push(buf);
            }
            let nbatch = common_nbatch.unwrap_or(1);
            let nlev = common_nlev.unwrap_or(0);
            let (sp_shape, sp_b) = extract_nd::<$t>(py, sp, "sp", $dname)?;
            let sp_shared = parse_sp_shape(&sp_shape, nbatch, grid.npts_horiz)?;
            if !sp_shared {
                return Err(PyValueError::new_err(
                    "sl3d_interpolate_hybrid_many requires shared 2D/1D surface pressure `sp`",
                ));
            }
            let sp_s = sp_b.as_slice();
            let field_len = nlev * grid.npts_horiz;
            let mut slices: Vec<&[$t]> = Vec::with_capacity(n_fields * nbatch);
            for b in &bufs {
                let s = b.as_slice();
                for bi in 0..nbatch {
                    slices.push(&s[bi * field_len..(bi + 1) * field_len]);
                }
            }
            let outs = py
                .detach(|| {
                    rs_sl3d_interpolate_hybrid_many(
                        &slices, nlev, &grid, ak_s, bk_s, sp_s, qlat_s, qlon_s, qlev_s, method_e,
                        stencil_e, log_p, bounds_e,
                    )
                })
                .map_err(error_to_py)?;
            many_outs_to_py(py, outs, n_fields, batched, nbatch, n_pts)
        }};
    }

    if is_f32_nd(&fields[0]) {
        run_typed_many!(f32, "float32")
    } else {
        run_typed_many!(f64, "float64")
    }
}

/// 3D Semi-Lagrangian point/trajectory interpolation on hybrid `(ak, bk, sp)` model levels.
#[pyfunction]
#[pyo3(signature = (
    data,
    nloen,
    src_lats_rad,
    lon0_rad,
    lat_reversed,
    ak,
    bk,
    sp,
    target_lats_rad,
    target_lons_rad,
    target_levels,
    method = "cubic_qm",
    log_p = false,
    bounds = "clamp",
    batch_fields = None,
    stencil = None,
))]
#[allow(clippy::too_many_arguments)]
fn sl3d_interpolate_hybrid<'py>(
    py: Python<'py>,
    data: &Bound<'py, PyAny>,
    nloen: &Bound<'py, PyAny>,
    src_lats_rad: &Bound<'py, PyAny>,
    lon0_rad: f64,
    lat_reversed: bool,
    ak: &Bound<'py, PyAny>,
    bk: &Bound<'py, PyAny>,
    sp: &Bound<'py, PyAny>,
    target_lats_rad: &Bound<'py, PyAny>,
    target_lons_rad: &Bound<'py, PyAny>,
    target_levels: &Bound<'py, PyAny>,
    method: &str,
    log_p: bool,
    bounds: &str,
    batch_fields: Option<&Bound<'py, PyAny>>,
    stencil: Option<&str>,
) -> PyResult<Bound<'py, PyAny>> {
    let batched = extract_truthy(batch_fields, false)?;
    let (method_e, stencil_e) = resolve_method_and_stencil(method, stencil)?;
    let bounds_e = Sl3dBounds::parse(bounds).map_err(error_to_py)?;
    let grid = build_horiz_grid(py, nloen, src_lats_rad, lon0_rad, lat_reversed)?;
    let ak_b = extract_1d::<f64>(py, ak, "ak", "float64")?;
    let bk_b = extract_1d::<f64>(py, bk, "bk", "float64")?;
    let qlat_b = extract_1d::<f64>(py, target_lats_rad, "target_lats_rad", "float64")?;
    let qlon_b = extract_1d::<f64>(py, target_lons_rad, "target_lons_rad", "float64")?;
    let qlev_b = extract_1d::<f64>(py, target_levels, "target_levels", "float64")?;
    let (ak_s, bk_s, qlat_s, qlon_s, qlev_s) = (
        ak_b.as_slice(),
        bk_b.as_slice(),
        qlat_b.as_slice(),
        qlon_b.as_slice(),
        qlev_b.as_slice(),
    );
    let n_pts = qlat_s.len();

    macro_rules! run_typed {
        ($t:ty, $dname:expr) => {{
            let (shape, buf) = extract_nd::<$t>(py, data, "data", $dname)?;
            let (nbatch, nlev) = parse_data_shape(&shape, batched, grid.npts_horiz)?;
            let (sp_shape, sp_b) = extract_nd::<$t>(py, sp, "sp", $dname)?;
            let sp_shared = parse_sp_shape(&sp_shape, nbatch, grid.npts_horiz)?;
            let (d_s, sp_s) = (buf.as_slice(), sp_b.as_slice());
            let out = py
                .detach(|| {
                    rs_sl3d_interpolate_hybrid(
                        d_s, nbatch, nlev, &grid, ak_s, bk_s, sp_s, sp_shared, qlat_s, qlon_s,
                        qlev_s, method_e, stencil_e, log_p, bounds_e,
                    )
                })
                .map_err(error_to_py)?;
            out_to_py(py, out, batched, nbatch, n_pts)
        }};
    }

    if is_f32_nd(data) {
        run_typed!(f32, "float32")
    } else {
        run_typed!(f64, "float64")
    }
}

/// Register 3D Semi-Lagrangian bindings on `fullpos._fullpos_rs`.
pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PySl3dPlan>()?;
    m.add_function(wrap_pyfunction!(sl3d_interpolate_pressure, m)?)?;
    m.add_function(wrap_pyfunction!(sl3d_interpolate_pressure_many, m)?)?;
    m.add_function(wrap_pyfunction!(sl3d_interpolate_hybrid, m)?)?;
    m.add_function(wrap_pyfunction!(sl3d_interpolate_hybrid_many, m)?)?;
    Ok(())
}
