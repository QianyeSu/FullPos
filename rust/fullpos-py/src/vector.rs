//! PyO3 bindings for Pure-Rust 3D spherical Cartesian vector wind conversions,
//! curvilinear rotation cosines, and fused tiled CSR vector regridding (`MIR vector`).

use fullpos_horizontal::vector::ZeroAllocFloat;
use fullpos_horizontal::{
    apply_weights_csr_vector as rs_apply_weights_csr_vector,
    cartesian_3d_to_uv as rs_cartesian_3d_to_uv,
    curvilinear_rotation_angles as rs_curvilinear_rotation_angles,
    uv_to_cartesian_3d as rs_uv_to_cartesian_3d, MissingValueMode,
};
use numpy::ndarray::{Array2, ArrayD, IxDyn};
use numpy::{
    Element, IntoPyArray, PyArray1, PyReadonlyArray1, PyReadonlyArray2, PyReadonlyArrayDyn,
    PyUntypedArrayMethods,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyTuple;

use crate::error_to_py;

enum Borrowed1D<'py, T: Element> {
    ZeroCopy(PyReadonlyArray1<'py, T>),
    Owned(Vec<T>),
}

impl<'py, T: Element + Copy> Borrowed1D<'py, T> {
    fn as_slice(&self) -> &[T] {
        match self {
            Self::ZeroCopy(arr) => arr
                .as_slice()
                .expect("ZeroCopy 1D borrow verified C-contiguous"),
            Self::Owned(vec) => vec.as_slice(),
        }
    }
}

fn borrow_1d<'py, T: Element + Copy>(
    py: Python<'py>,
    obj: &Bound<'py, PyAny>,
    dtype_name: &str,
) -> PyResult<Borrowed1D<'py, T>> {
    if let Ok(arr) = obj.extract::<PyReadonlyArray1<'py, T>>() {
        if arr.is_c_contiguous() && arr.as_slice().is_ok() {
            return Ok(Borrowed1D::ZeroCopy(arr));
        }
        return Ok(Borrowed1D::Owned(arr.as_array().iter().copied().collect()));
    }
    let np = py.import("numpy")?;
    let coerced = np.call_method1("ascontiguousarray", (obj, dtype_name))?;
    let ndim: usize = coerced.getattr("ndim")?.extract()?;
    if ndim != 1 {
        return Err(PyValueError::new_err(format!(
            "expected 1D array, got {ndim}D"
        )));
    }
    let arr = coerced.extract::<PyReadonlyArray1<'py, T>>()?;
    if arr.is_c_contiguous() && arr.as_slice().is_ok() {
        Ok(Borrowed1D::ZeroCopy(arr))
    } else {
        Ok(Borrowed1D::Owned(arr.as_array().iter().copied().collect()))
    }
}

enum Borrowed2DC<'py, T: Element> {
    ZeroCopy {
        arr: PyReadonlyArray2<'py, T>,
        nrows: usize,
        ncols: usize,
    },
    Owned {
        data: Vec<T>,
        nrows: usize,
        ncols: usize,
    },
}

impl<'py, T: Element + Copy> Borrowed2DC<'py, T> {
    fn shape(&self) -> (usize, usize) {
        match self {
            Self::ZeroCopy { nrows, ncols, .. } | Self::Owned { nrows, ncols, .. } => {
                (*nrows, *ncols)
            }
        }
    }

    fn as_row_major_slice(&self) -> &[T] {
        match self {
            Self::ZeroCopy { arr, .. } => arr
                .as_slice()
                .expect("ZeroCopy 2D C borrow verified C-contiguous"),
            Self::Owned { data, .. } => data.as_slice(),
        }
    }
}

fn borrow_2d_c<'py, T: Element + Copy>(
    py: Python<'py>,
    obj: &Bound<'py, PyAny>,
    dtype_name: &str,
) -> PyResult<Borrowed2DC<'py, T>> {
    if let Ok(arr) = obj.extract::<PyReadonlyArray2<'py, T>>() {
        let shape = arr.shape();
        let (nrows, ncols) = (shape[0], shape[1]);
        if arr.is_c_contiguous() && arr.as_slice().is_ok() {
            return Ok(Borrowed2DC::ZeroCopy { arr, nrows, ncols });
        }
        return Ok(Borrowed2DC::Owned {
            data: arr.as_array().iter().copied().collect(),
            nrows,
            ncols,
        });
    }
    let np = py.import("numpy")?;
    let coerced = np.call_method1("ascontiguousarray", (obj, dtype_name))?;
    let ndim: usize = coerced.getattr("ndim")?.extract()?;
    if ndim != 2 {
        return Err(PyValueError::new_err(format!(
            "expected 2D array, got {ndim}D"
        )));
    }
    let arr = coerced.extract::<PyReadonlyArray2<'py, T>>()?;
    let shape = arr.shape();
    let (nrows, ncols) = (shape[0], shape[1]);
    if arr.is_c_contiguous() && arr.as_slice().is_ok() {
        Ok(Borrowed2DC::ZeroCopy { arr, nrows, ncols })
    } else {
        Ok(Borrowed2DC::Owned {
            data: arr.as_array().iter().copied().collect(),
            nrows,
            ncols,
        })
    }
}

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

impl<'py, T: Element + Copy> BorrowedNdC<'py, T> {
    fn shape(&self) -> &[usize] {
        match self {
            Self::ZeroCopy { shape, .. } | Self::Owned { shape, .. } => shape.as_slice(),
        }
    }

    fn as_slice(&self) -> &[T] {
        match self {
            Self::ZeroCopy { arr, .. } => arr
                .as_slice()
                .expect("ZeroCopy ND borrow verified C-contiguous"),
            Self::Owned { data, .. } => data.as_slice(),
        }
    }
}

fn borrow_nd_c<'py, T: Element + Copy>(
    py: Python<'py>,
    obj: &Bound<'py, PyAny>,
    dtype_name: &str,
) -> PyResult<BorrowedNdC<'py, T>> {
    if let Ok(arr) = obj.extract::<PyReadonlyArrayDyn<'py, T>>() {
        let shape = arr.shape().to_vec();
        if arr.is_c_contiguous() && arr.as_slice().is_ok() {
            return Ok(BorrowedNdC::ZeroCopy { arr, shape });
        }
        return Ok(BorrowedNdC::Owned {
            data: arr.as_array().iter().copied().collect(),
            shape,
        });
    }
    let np = py.import("numpy")?;
    let coerced = np.call_method1("ascontiguousarray", (obj, dtype_name))?;
    let arr = coerced.extract::<PyReadonlyArrayDyn<'py, T>>()?;
    let shape = arr.shape().to_vec();
    if arr.is_c_contiguous() && arr.as_slice().is_ok() {
        Ok(BorrowedNdC::ZeroCopy { arr, shape })
    } else {
        Ok(BorrowedNdC::Owned {
            data: arr.as_array().iter().copied().collect(),
            shape,
        })
    }
}

enum BorrowedBoolMask<'py> {
    ZeroCopy1D(PyReadonlyArray1<'py, bool>),
    ZeroCopy2D(PyReadonlyArray2<'py, bool>),
    Owned(Vec<bool>),
}

impl<'py> BorrowedBoolMask<'py> {
    fn as_slice(&self) -> &[bool] {
        match self {
            Self::ZeroCopy1D(arr) => arr
                .as_slice()
                .expect("ZeroCopy1D bool mask verified C-contiguous"),
            Self::ZeroCopy2D(arr) => arr
                .as_slice()
                .expect("ZeroCopy2D bool mask verified C-contiguous"),
            Self::Owned(v) => v.as_slice(),
        }
    }
}

fn borrow_optional_bool_mask<'py>(
    py: Python<'py>,
    obj: Option<&Bound<'py, PyAny>>,
    nfields: usize,
    n_src: usize,
) -> PyResult<Option<BorrowedBoolMask<'py>>> {
    let Some(val) = obj else {
        return Ok(None);
    };
    if val.is_none() {
        return Ok(None);
    }
    if let Ok(arr) = val.extract::<PyReadonlyArray1<'py, bool>>() {
        let len = arr.shape()[0];
        if len != n_src {
            return Err(PyValueError::new_err(format!(
                "src_mask must have length {n_src}, got {len}"
            )));
        }
        if arr.is_c_contiguous() && arr.as_slice().is_ok() {
            return Ok(Some(BorrowedBoolMask::ZeroCopy1D(arr)));
        }
        return Ok(Some(BorrowedBoolMask::Owned(
            arr.as_array().iter().copied().collect(),
        )));
    }
    if let Ok(arr) = val.extract::<PyReadonlyArray2<'py, bool>>() {
        if arr.shape() != [nfields, n_src] {
            return Err(PyValueError::new_err(format!(
                "src_mask must have shape ({nfields}, {n_src}), got {:?}",
                arr.shape()
            )));
        }
        if arr.is_c_contiguous() && arr.as_slice().is_ok() {
            return Ok(Some(BorrowedBoolMask::ZeroCopy2D(arr)));
        }
        return Ok(Some(BorrowedBoolMask::Owned(
            arr.as_array().iter().copied().collect(),
        )));
    }
    let np = py.import("numpy")?;
    let coerced = np.call_method1("ascontiguousarray", (val, "bool"))?;
    let ndim: usize = coerced.getattr("ndim")?.extract()?;
    if ndim == 1 {
        let arr = coerced.extract::<PyReadonlyArray1<'py, bool>>()?;
        let len = arr.shape()[0];
        if len != n_src {
            return Err(PyValueError::new_err(format!(
                "src_mask must have length {n_src}, got {len}"
            )));
        }
        Ok(Some(BorrowedBoolMask::Owned(
            arr.as_array().iter().copied().collect(),
        )))
    } else if ndim == 2 {
        let arr = coerced.extract::<PyReadonlyArray2<'py, bool>>()?;
        if arr.shape() != [nfields, n_src] {
            return Err(PyValueError::new_err(format!(
                "src_mask must have shape ({nfields}, {n_src}), got {:?}",
                arr.shape()
            )));
        }
        Ok(Some(BorrowedBoolMask::Owned(
            arr.as_array().iter().copied().collect(),
        )))
    } else {
        Err(PyValueError::new_err(format!(
            "src_mask must be 1D or 2D, got {ndim}D"
        )))
    }
}

fn is_f32_array(obj: &Bound<'_, PyAny>) -> bool {
    if obj.extract::<PyReadonlyArrayDyn<'_, f32>>().is_ok() {
        return true;
    }
    if let Ok(dt) = obj.getattr("dtype") {
        if let Ok(name) = dt.getattr("name").and_then(|n| n.extract::<String>()) {
            return name == "float32";
        }
    }
    false
}

fn parse_missing_value_mode(mode: &str) -> PyResult<MissingValueMode> {
    let key = mode.trim().to_ascii_lowercase().replace('-', "_");
    match key.as_str() {
        "renormalize" => Ok(MissingValueMode::Renormalize),
        "missing_if_any" | "missing_if_any_missing" => Ok(MissingValueMode::MissingIfAny),
        "missing_if_heaviest" | "missing_if_heaviest_missing" => {
            Ok(MissingValueMode::MissingIfHeaviest)
        }
        "missing_if_all" | "missing_if_all_missing" => Ok(MissingValueMode::MissingIfAll),
        "heaviest" => Ok(MissingValueMode::Heaviest),
        other => Err(PyValueError::new_err(format!(
            "unknown missing_mode {other:?}; expected 'renormalize', 'missing_if_all_missing', 'missing_if_any_missing', 'missing_if_heaviest_missing', or 'heaviest'"
        ))),
    }
}

fn into_c_pyarray_nd<'py, T: Element>(
    py: Python<'py>,
    data: Vec<T>,
    shape: &[usize],
) -> PyResult<Bound<'py, PyAny>> {
    let arr = ArrayD::from_shape_vec(IxDyn(shape), data)
        .map_err(|e| PyValueError::new_err(format!("failed to reshape output array: {e}")))?;
    Ok(arr.into_pyarray(py).into_any())
}

fn into_c_pyarray2<'py, T: Element>(
    py: Python<'py>,
    data: Vec<T>,
    nrows: usize,
    ncols: usize,
) -> PyResult<Bound<'py, PyAny>> {
    let arr = Array2::from_shape_vec((nrows, ncols), data)
        .map_err(|e| PyValueError::new_err(format!("failed to construct 2D output array: {e}")))?;
    Ok(arr.into_pyarray(py).into_any())
}

fn uv_to_cart_typed<'py, T: Element + ZeroAllocFloat>(
    py: Python<'py>,
    u: &Bound<'py, PyAny>,
    v: &Bound<'py, PyAny>,
    lats_rad: &[f64],
    lons_rad: &[f64],
    dtype_name: &str,
) -> PyResult<Bound<'py, PyTuple>> {
    let u_b = borrow_nd_c::<T>(py, u, dtype_name)?;
    let v_b = borrow_nd_c::<T>(py, v, dtype_name)?;
    let shape = u_b.shape().to_vec();
    if v_b.shape() != shape.as_slice() {
        return Err(PyValueError::new_err(format!(
            "u shape {shape:?} does not match v shape {:?}",
            v_b.shape()
        )));
    }
    if shape.is_empty() {
        return Err(PyValueError::new_err(
            "u and v must have at least 1 dimension",
        ));
    }
    let npts = *shape.last().unwrap();
    if npts != lats_rad.len() || npts != lons_rad.len() {
        return Err(PyValueError::new_err(format!(
            "trailing dimension {npts} does not match coordinate length {}",
            lats_rad.len()
        )));
    }
    let nfields = u_b
        .as_slice()
        .len()
        .checked_div(npts)
        .unwrap_or_else(|| shape[..shape.len() - 1].iter().product::<usize>().max(1));
    let u_s = u_b.as_slice();
    let v_s = v_b.as_slice();
    let (vx, vy, vz) = py
        .detach(|| rs_uv_to_cartesian_3d(u_s, v_s, lats_rad, lons_rad, nfields))
        .map_err(error_to_py)?;
    let vx_py = into_c_pyarray_nd(py, vx, &shape)?;
    let vy_py = into_c_pyarray_nd(py, vy, &shape)?;
    let vz_py = into_c_pyarray_nd(py, vz, &shape)?;
    PyTuple::new(py, [vx_py, vy_py, vz_py])
}

/// Convert local geographic `(u, v)` vectors at `(lats_rad, lons_rad)` into 3D
/// unit-sphere Cartesian components `(vx, vy, vz)` with native `f32`/`f64` precision.
#[pyfunction]
fn uv_to_cartesian_3d<'py>(
    py: Python<'py>,
    u: &Bound<'py, PyAny>,
    v: &Bound<'py, PyAny>,
    lats_rad: &Bound<'py, PyAny>,
    lons_rad: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyTuple>> {
    let lat_b = borrow_1d::<f64>(py, lats_rad, "float64")?;
    let lon_b = borrow_1d::<f64>(py, lons_rad, "float64")?;
    if is_f32_array(u) && is_f32_array(v) {
        uv_to_cart_typed::<f32>(py, u, v, lat_b.as_slice(), lon_b.as_slice(), "float32")
    } else {
        uv_to_cart_typed::<f64>(py, u, v, lat_b.as_slice(), lon_b.as_slice(), "float64")
    }
}

fn cart_to_uv_typed<'py, T: Element + ZeroAllocFloat>(
    py: Python<'py>,
    vx: &Bound<'py, PyAny>,
    vy: &Bound<'py, PyAny>,
    vz: &Bound<'py, PyAny>,
    lats_rad: &[f64],
    lons_rad: &[f64],
    dtype_name: &str,
) -> PyResult<Bound<'py, PyTuple>> {
    let vx_b = borrow_nd_c::<T>(py, vx, dtype_name)?;
    let vy_b = borrow_nd_c::<T>(py, vy, dtype_name)?;
    let vz_b = borrow_nd_c::<T>(py, vz, dtype_name)?;
    let shape = vx_b.shape().to_vec();
    if vy_b.shape() != shape.as_slice() || vz_b.shape() != shape.as_slice() {
        return Err(PyValueError::new_err(format!(
            "vx/vy/vz shapes must match: vx={shape:?}, vy={:?}, vz={:?}",
            vy_b.shape(),
            vz_b.shape()
        )));
    }
    if shape.is_empty() {
        return Err(PyValueError::new_err(
            "vx, vy, vz must have at least 1 dimension",
        ));
    }
    let npts = *shape.last().unwrap();
    if npts != lats_rad.len() || npts != lons_rad.len() {
        return Err(PyValueError::new_err(format!(
            "trailing dimension {npts} does not match coordinate length {}",
            lats_rad.len()
        )));
    }
    let nfields = vx_b
        .as_slice()
        .len()
        .checked_div(npts)
        .unwrap_or_else(|| shape[..shape.len() - 1].iter().product::<usize>().max(1));
    let vx_s = vx_b.as_slice();
    let vy_s = vy_b.as_slice();
    let vz_s = vz_b.as_slice();
    let (u, v) = py
        .detach(|| rs_cartesian_3d_to_uv(vx_s, vy_s, vz_s, lats_rad, lons_rad, nfields))
        .map_err(error_to_py)?;
    let u_py = into_c_pyarray_nd(py, u, &shape)?;
    let v_py = into_c_pyarray_nd(py, v, &shape)?;
    PyTuple::new(py, [u_py, v_py])
}

/// Project 3D unit-sphere Cartesian components `(vx, vy, vz)` back onto local
/// geographic `(u, v)` at `(lats_rad, lons_rad)` with native `f32`/`f64` precision.
#[pyfunction]
fn cartesian_3d_to_uv<'py>(
    py: Python<'py>,
    vx: &Bound<'py, PyAny>,
    vy: &Bound<'py, PyAny>,
    vz: &Bound<'py, PyAny>,
    lats_rad: &Bound<'py, PyAny>,
    lons_rad: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyTuple>> {
    let lat_b = borrow_1d::<f64>(py, lats_rad, "float64")?;
    let lon_b = borrow_1d::<f64>(py, lons_rad, "float64")?;
    if is_f32_array(vx) && is_f32_array(vy) && is_f32_array(vz) {
        cart_to_uv_typed::<f32>(
            py,
            vx,
            vy,
            vz,
            lat_b.as_slice(),
            lon_b.as_slice(),
            "float32",
        )
    } else {
        cart_to_uv_typed::<f64>(
            py,
            vx,
            vy,
            vz,
            lat_b.as_slice(),
            lon_b.as_slice(),
            "float64",
        )
    }
}

/// Compute `(cos_alpha, sin_alpha)` grid-azimuth rotation cosines for a 2D `(ny, nx)`
/// curvilinear grid using 3D spherical tangent differences.
#[pyfunction]
#[pyo3(signature = (lats_rad, lons_rad, periodic_x=false))]
fn curvilinear_rotation_angles<'py>(
    py: Python<'py>,
    lats_rad: &Bound<'py, PyAny>,
    lons_rad: &Bound<'py, PyAny>,
    periodic_x: bool,
) -> PyResult<Bound<'py, PyTuple>> {
    let lat_b = borrow_2d_c::<f64>(py, lats_rad, "float64")?;
    let lon_b = borrow_2d_c::<f64>(py, lons_rad, "float64")?;
    let (ny, nx) = lat_b.shape();
    if lon_b.shape() != (ny, nx) {
        return Err(PyValueError::new_err(format!(
            "lats_rad shape ({ny}, {nx}) must match lons_rad shape {:?}",
            lon_b.shape()
        )));
    }
    let lat_s = lat_b.as_row_major_slice();
    let lon_s = lon_b.as_row_major_slice();
    let (ca, sa) = py
        .detach(|| rs_curvilinear_rotation_angles(lat_s, lon_s, ny, nx, periodic_x))
        .map_err(error_to_py)?;
    PyTuple::new(
        py,
        [
            into_c_pyarray2(py, ca, ny, nx)?,
            into_c_pyarray2(py, sa, ny, nx)?,
        ],
    )
}

#[allow(clippy::too_many_arguments)]
fn csr_vector_apply_typed<'py, T: Element + ZeroAllocFloat>(
    py: Python<'py>,
    u: &Bound<'py, PyAny>,
    v: &Bound<'py, PyAny>,
    row_ptr: &[u64],
    col_idx: &[u32],
    weights: &[f64],
    n_src: usize,
    src_lats_rad: &[f64],
    src_lons_rad: &[f64],
    tgt_lats_rad: &[f64],
    tgt_lons_rad: &[f64],
    src_mask: Option<&Bound<'py, PyAny>>,
    missing_mode: MissingValueMode,
    src_rot: Option<(&[f64], &[f64])>,
    tgt_rot: Option<(&[f64], &[f64])>,
    dtype_name: &str,
) -> PyResult<Bound<'py, PyTuple>> {
    let u_ndim: usize = u.getattr("ndim")?.extract()?;
    let v_ndim: usize = v.getattr("ndim")?.extract()?;
    if u_ndim != v_ndim {
        return Err(PyValueError::new_err(format!(
            "u and v must have the same number of dimensions, got {u_ndim}D and {v_ndim}D"
        )));
    }
    let n_tgt = row_ptr.len().saturating_sub(1);

    if u_ndim == 1 {
        let u_b = borrow_1d::<T>(py, u, dtype_name)?;
        let v_b = borrow_1d::<T>(py, v, dtype_name)?;
        let u_s = u_b.as_slice();
        let v_s = v_b.as_slice();
        if u_s.len() != n_src || v_s.len() != n_src {
            return Err(PyValueError::new_err(format!(
                "expected length {n_src}, got u={} and v={}",
                u_s.len(),
                v_s.len()
            )));
        }
        let mask_b = borrow_optional_bool_mask(py, src_mask, 1, n_src)?;
        let mask_s = mask_b.as_ref().map(BorrowedBoolMask::as_slice);
        let (u_out, v_out) = py
            .detach(|| {
                rs_apply_weights_csr_vector(
                    row_ptr,
                    col_idx,
                    weights,
                    n_src,
                    src_lats_rad,
                    src_lons_rad,
                    tgt_lats_rad,
                    tgt_lons_rad,
                    u_s,
                    v_s,
                    1,
                    mask_s,
                    missing_mode,
                    src_rot,
                    tgt_rot,
                )
            })
            .map_err(error_to_py)?;
        return PyTuple::new(
            py,
            [
                PyArray1::from_vec(py, u_out).into_any(),
                PyArray1::from_vec(py, v_out).into_any(),
            ],
        );
    }

    if u_ndim == 2 {
        let u_b = borrow_2d_c::<T>(py, u, dtype_name)?;
        let v_b = borrow_2d_c::<T>(py, v, dtype_name)?;
        let (nfields, cols_u) = u_b.shape();
        let (nfields_v, cols_v) = v_b.shape();
        if (nfields, cols_u) != (nfields_v, cols_v) {
            return Err(PyValueError::new_err(format!(
                "u shape ({nfields}, {cols_u}) does not match v shape ({nfields_v}, {cols_v})"
            )));
        }
        if cols_u != n_src {
            return Err(PyValueError::new_err(format!(
                "expected trailing source dimension {n_src}, got {cols_u}"
            )));
        }
        let mask_b = borrow_optional_bool_mask(py, src_mask, nfields, n_src)?;
        let mask_s = mask_b.as_ref().map(BorrowedBoolMask::as_slice);
        let u_s = u_b.as_row_major_slice();
        let v_s = v_b.as_row_major_slice();
        let (u_out, v_out) = py
            .detach(|| {
                rs_apply_weights_csr_vector(
                    row_ptr,
                    col_idx,
                    weights,
                    n_src,
                    src_lats_rad,
                    src_lons_rad,
                    tgt_lats_rad,
                    tgt_lons_rad,
                    u_s,
                    v_s,
                    nfields,
                    mask_s,
                    missing_mode,
                    src_rot,
                    tgt_rot,
                )
            })
            .map_err(error_to_py)?;
        return PyTuple::new(
            py,
            [
                into_c_pyarray2(py, u_out, nfields, n_tgt)?,
                into_c_pyarray2(py, v_out, nfields, n_tgt)?,
            ],
        );
    }

    Err(PyValueError::new_err(format!(
        "apply_weights_csr_vector expects 1D or 2D arrays, got {u_ndim}D"
    )))
}

/// Fused target-row-tiled CSR 3D spherical vector regridding over in-memory or `mmap`
/// CSR buffers with coupled `(u, v)` validity masking and optional grid-azimuth rotation.
#[pyfunction]
#[pyo3(signature = (u, v, row_ptr, col_idx, weights, n_src, src_lats_rad, src_lons_rad, tgt_lats_rad, tgt_lons_rad, src_mask=None, missing_mode="missing_if_heaviest", src_cos_alpha=None, src_sin_alpha=None, tgt_cos_alpha=None, tgt_sin_alpha=None))]
#[allow(clippy::too_many_arguments)]
fn apply_weights_csr_vector<'py>(
    py: Python<'py>,
    u: &Bound<'py, PyAny>,
    v: &Bound<'py, PyAny>,
    row_ptr: &Bound<'py, PyAny>,
    col_idx: &Bound<'py, PyAny>,
    weights: &Bound<'py, PyAny>,
    n_src: usize,
    src_lats_rad: &Bound<'py, PyAny>,
    src_lons_rad: &Bound<'py, PyAny>,
    tgt_lats_rad: &Bound<'py, PyAny>,
    tgt_lons_rad: &Bound<'py, PyAny>,
    src_mask: Option<&Bound<'py, PyAny>>,
    missing_mode: &str,
    src_cos_alpha: Option<&Bound<'py, PyAny>>,
    src_sin_alpha: Option<&Bound<'py, PyAny>>,
    tgt_cos_alpha: Option<&Bound<'py, PyAny>>,
    tgt_sin_alpha: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyTuple>> {
    let rp_b = borrow_1d::<u64>(py, row_ptr, "uint64")?;
    let ci_b = borrow_1d::<u32>(py, col_idx, "uint32")?;
    let w_b = borrow_1d::<f64>(py, weights, "float64")?;
    let slat_b = borrow_1d::<f64>(py, src_lats_rad, "float64")?;
    let slon_b = borrow_1d::<f64>(py, src_lons_rad, "float64")?;
    let tlat_b = borrow_1d::<f64>(py, tgt_lats_rad, "float64")?;
    let tlon_b = borrow_1d::<f64>(py, tgt_lons_rad, "float64")?;
    let miss_enum = parse_missing_value_mode(missing_mode)?;

    let src_ca = match src_cos_alpha {
        Some(obj) if !obj.is_none() => Some(borrow_1d::<f64>(py, obj, "float64")?),
        _ => None,
    };
    let src_sa = match src_sin_alpha {
        Some(obj) if !obj.is_none() => Some(borrow_1d::<f64>(py, obj, "float64")?),
        _ => None,
    };
    if src_ca.is_some() != src_sa.is_some() {
        return Err(PyValueError::new_err(
            "src_cos_alpha and src_sin_alpha must both be provided or both None",
        ));
    }
    let src_rot = match (src_ca.as_ref(), src_sa.as_ref()) {
        (Some(c), Some(s)) => Some((c.as_slice(), s.as_slice())),
        _ => None,
    };

    let tgt_ca = match tgt_cos_alpha {
        Some(obj) if !obj.is_none() => Some(borrow_1d::<f64>(py, obj, "float64")?),
        _ => None,
    };
    let tgt_sa = match tgt_sin_alpha {
        Some(obj) if !obj.is_none() => Some(borrow_1d::<f64>(py, obj, "float64")?),
        _ => None,
    };
    if tgt_ca.is_some() != tgt_sa.is_some() {
        return Err(PyValueError::new_err(
            "tgt_cos_alpha and tgt_sin_alpha must both be provided or both None",
        ));
    }
    let tgt_rot = match (tgt_ca.as_ref(), tgt_sa.as_ref()) {
        (Some(c), Some(s)) => Some((c.as_slice(), s.as_slice())),
        _ => None,
    };

    if is_f32_array(u) && is_f32_array(v) {
        csr_vector_apply_typed::<f32>(
            py,
            u,
            v,
            rp_b.as_slice(),
            ci_b.as_slice(),
            w_b.as_slice(),
            n_src,
            slat_b.as_slice(),
            slon_b.as_slice(),
            tlat_b.as_slice(),
            tlon_b.as_slice(),
            src_mask,
            miss_enum,
            src_rot,
            tgt_rot,
            "float32",
        )
    } else {
        csr_vector_apply_typed::<f64>(
            py,
            u,
            v,
            rp_b.as_slice(),
            ci_b.as_slice(),
            w_b.as_slice(),
            n_src,
            slat_b.as_slice(),
            slon_b.as_slice(),
            tlat_b.as_slice(),
            tlon_b.as_slice(),
            src_mask,
            miss_enum,
            src_rot,
            tgt_rot,
            "float64",
        )
    }
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(uv_to_cartesian_3d, m)?)?;
    m.add_function(wrap_pyfunction!(cartesian_3d_to_uv, m)?)?;
    m.add_function(wrap_pyfunction!(curvilinear_rotation_angles, m)?)?;
    m.add_function(wrap_pyfunction!(apply_weights_csr_vector, m)?)?;
    Ok(())
}
