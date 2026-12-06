//! PyO3 zero-copy bindings for Pure-Rust Arakawa-C ocean staggered grid operators
//! and flux-conservative vector regridding (`fullpos-horizontal::ocean_cgrid`).

use fullpos_core::{HealpixGridSpec, HealpixOrder};
use fullpos_horizontal::vector::ZeroAllocFloat;
use fullpos_horizontal::{
    agrid_to_cgrid as rs_agrid_to_cgrid, cgrid_divergence as rs_cgrid_divergence,
    cgrid_to_agrid as rs_cgrid_to_agrid, cgrid_vorticity as rs_cgrid_vorticity,
    infer_cgrid_geometry as rs_infer_cgrid_geometry, regrid_cgrid_vector as rs_regrid_cgrid_vector,
    CGridRegridMethod, CGridTarget, CGridView, CoastlineMode, CoastlineSlip, ConservativeGrid,
    E3Slice, MissingValueMode, NorthFold, StaggerWeighting,
};
use numpy::ndarray::{Array2, ArrayD, IxDyn};
use numpy::{
    Element, IntoPyArray, PyReadonlyArray1, PyReadonlyArray2, PyReadonlyArrayDyn,
    PyUntypedArrayMethods,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyTuple};

use crate::error_to_py;

enum Borrowed1D<'py, T: Element> {
    ZeroCopy(PyReadonlyArray1<'py, T>),
    Owned(Vec<T>),
}

impl<T: Element + Copy> Borrowed1D<'_, T> {
    #[inline]
    fn as_slice(&self) -> &[T] {
        match self {
            Self::ZeroCopy(arr) => arr.as_slice().expect("ZeroCopy 1D verified"),
            Self::Owned(v) => v.as_slice(),
        }
    }
}

enum Borrowed2D<'py, T: Element> {
    ZeroCopy {
        arr: PyReadonlyArray2<'py, T>,
        ny: usize,
        nx: usize,
    },
    Owned {
        data: Vec<T>,
        ny: usize,
        nx: usize,
    },
}

impl<T: Element + Copy> Borrowed2D<'_, T> {
    #[inline]
    fn shape(&self) -> (usize, usize) {
        match self {
            Self::ZeroCopy { ny, nx, .. } | Self::Owned { ny, nx, .. } => (*ny, *nx),
        }
    }

    #[inline]
    fn as_slice(&self) -> &[T] {
        match self {
            Self::ZeroCopy { arr, .. } => arr.as_slice().expect("ZeroCopy 2D verified"),
            Self::Owned { data, .. } => data.as_slice(),
        }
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

impl<T: Element + Copy> BorrowedNdC<'_, T> {
    #[inline]
    fn shape(&self) -> &[usize] {
        match self {
            Self::ZeroCopy { shape, .. } | Self::Owned { shape, .. } => shape.as_slice(),
        }
    }

    #[inline]
    fn as_slice(&self) -> &[T] {
        match self {
            Self::ZeroCopy { arr, .. } => arr.as_slice().expect("ZeroCopy ND verified"),
            Self::Owned { data, .. } => data.as_slice(),
        }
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

fn borrow_2d<'py, T: Element + Copy>(
    py: Python<'py>,
    obj: &Bound<'py, PyAny>,
    dtype_name: &str,
    name: &str,
) -> PyResult<Borrowed2D<'py, T>> {
    if let Ok(arr) = obj.extract::<PyReadonlyArray2<'py, T>>() {
        let shape = arr.shape();
        let (ny, nx) = (shape[0], shape[1]);
        if arr.is_c_contiguous() && arr.as_slice().is_ok() {
            return Ok(Borrowed2D::ZeroCopy { arr, ny, nx });
        }
        return Ok(Borrowed2D::Owned {
            data: arr.as_array().iter().copied().collect(),
            ny,
            nx,
        });
    }
    let np = py.import("numpy")?;
    let coerced = np.call_method1("ascontiguousarray", (obj, dtype_name))?;
    let ndim: usize = coerced.getattr("ndim")?.extract()?;
    if ndim != 2 {
        return Err(PyValueError::new_err(format!(
            "{name} must be a 2D array, got {ndim}D"
        )));
    }
    let arr = coerced.extract::<PyReadonlyArray2<'py, T>>()?;
    let shape = arr.shape();
    let (ny, nx) = (shape[0], shape[1]);
    if arr.is_c_contiguous() && arr.as_slice().is_ok() {
        Ok(Borrowed2D::ZeroCopy { arr, ny, nx })
    } else {
        Ok(Borrowed2D::Owned {
            data: arr.as_array().iter().copied().collect(),
            ny,
            nx,
        })
    }
}

fn borrow_opt_2d<'py, T: Element + Copy>(
    py: Python<'py>,
    obj: Option<&Bound<'py, PyAny>>,
    dtype_name: &str,
    name: &str,
    expected: (usize, usize),
) -> PyResult<Option<Borrowed2D<'py, T>>> {
    let Some(val) = obj else {
        return Ok(None);
    };
    if val.is_none() {
        return Ok(None);
    }
    let b = borrow_2d::<T>(py, val, dtype_name, name)?;
    if b.shape() != expected {
        return Err(PyValueError::new_err(format!(
            "{name} shape {:?} does not match expected shape {expected:?}",
            b.shape()
        )));
    }
    Ok(Some(b))
}

fn borrow_2d_checked<'py, T: Element + Copy>(
    py: Python<'py>,
    obj: &Bound<'py, PyAny>,
    dtype_name: &str,
    name: &str,
    expected: (usize, usize),
) -> PyResult<Borrowed2D<'py, T>> {
    let b = borrow_2d::<T>(py, obj, dtype_name, name)?;
    if b.shape() != expected {
        return Err(PyValueError::new_err(format!(
            "{name} shape {:?} does not match expected shape {expected:?}",
            b.shape()
        )));
    }
    Ok(b)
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

fn borrow_opt_e3<'py>(
    py: Python<'py>,
    obj: Option<&Bound<'py, PyAny>>,
    shape_uv: &[usize],
    ny: usize,
    nx: usize,
    name: &str,
) -> PyResult<Option<BorrowedNdC<'py, f64>>> {
    let Some(val) = obj else {
        return Ok(None);
    };
    if val.is_none() {
        return Ok(None);
    }
    let b = borrow_nd_c::<f64>(py, val, "float64")?;
    let s = b.shape();
    if s != [ny, nx] && s != shape_uv {
        return Err(PyValueError::new_err(format!(
            "{name} shape {s:?} must match ({ny}, {nx}) or input shape {shape_uv:?}"
        )));
    }
    Ok(Some(b))
}

fn as_e3_slice<'a>(b: &'a Option<BorrowedNdC<'_, f64>>, ny: usize, nx: usize) -> E3Slice<'a> {
    match b {
        None => E3Slice::None,
        Some(arr) => {
            if arr.shape() == [ny, nx] {
                E3Slice::Surface(arr.as_slice())
            } else {
                E3Slice::Volume(arr.as_slice())
            }
        }
    }
}

fn into_pyarray_2d<'py, T: Element>(
    py: Python<'py>,
    data: Vec<T>,
    ny: usize,
    nx: usize,
) -> PyResult<Bound<'py, PyAny>> {
    let arr = Array2::from_shape_vec((ny, nx), data)
        .map_err(|e| PyValueError::new_err(format!("2D output shape ({ny}, {nx}) error: {e}")))?;
    Ok(arr.into_pyarray(py).into_any())
}

fn into_pyarray_nd<'py, T: Element>(
    py: Python<'py>,
    data: Vec<T>,
    shape: &[usize],
) -> PyResult<Bound<'py, PyAny>> {
    let arr = ArrayD::from_shape_vec(IxDyn(shape), data)
        .map_err(|e| PyValueError::new_err(format!("ND output shape {shape:?} error: {e}")))?;
    Ok(arr.into_pyarray(py).into_any())
}

fn check_uv_shapes(u_shape: &[usize], v_shape: &[usize], ny: usize, nx: usize) -> PyResult<usize> {
    if u_shape != v_shape {
        return Err(PyValueError::new_err(format!(
            "u shape {u_shape:?} does not match v shape {v_shape:?}"
        )));
    }
    if u_shape.len() < 2 || u_shape[u_shape.len() - 2..] != [ny, nx] {
        return Err(PyValueError::new_err(format!(
            "expected trailing horizontal shape ({ny}, {nx}), got {u_shape:?}"
        )));
    }
    let outer = &u_shape[..u_shape.len() - 2];
    let n_outer = outer
        .iter()
        .try_fold(1_usize, |acc, &d| acc.checked_mul(d))
        .ok_or_else(|| PyValueError::new_err("batch size overflows usize"))?;
    Ok(n_outer)
}

fn parse_missing_mode(mode: &str) -> PyResult<MissingValueMode> {
    let key = mode.trim().to_ascii_lowercase().replace('-', "_");
    match key.as_str() {
        "renormalize" | "missing_if_all" | "missing_if_all_missing" => {
            Ok(MissingValueMode::MissingIfAll)
        }
        "missing_if_any" | "missing_if_any_missing" => Ok(MissingValueMode::MissingIfAny),
        "missing_if_heaviest" | "missing_if_heaviest_missing" => {
            Ok(MissingValueMode::MissingIfHeaviest)
        }
        "heaviest" => Ok(MissingValueMode::Heaviest),
        other => Err(PyValueError::new_err(format!(
            "unknown missing_mode {other:?}"
        ))),
    }
}

fn parse_conservative_spec<'py>(
    py: Python<'py>,
    obj: &Bound<'py, PyAny>,
) -> PyResult<ConservativeGrid> {
    let dict = obj.cast::<PyDict>().map_err(|_| {
        PyValueError::new_err("tgt_spec must be a dict describing ConservativeGrid")
    })?;
    let kind: String = dict
        .get_item("kind")?
        .ok_or_else(|| PyValueError::new_err("tgt_spec requires 'kind'"))?
        .extract()?;
    match kind.trim().to_ascii_lowercase().as_str() {
        "healpix" => {
            let nside: usize = dict
                .get_item("nside")?
                .ok_or_else(|| PyValueError::new_err("healpix tgt_spec requires 'nside'"))?
                .extract()?;
            let order_str: String = match dict.get_item("order")? {
                Some(v) if !v.is_none() => v.extract()?,
                _ => "ring".to_string(),
            };
            let order = match order_str.trim().to_ascii_lowercase().as_str() {
                "ring" => HealpixOrder::Ring,
                "nested" | "nest" => HealpixOrder::Nested,
                other => {
                    return Err(PyValueError::new_err(format!(
                        "unknown HEALPix order {other:?}"
                    )))
                }
            };
            let hp = HealpixGridSpec::new(nside, order).map_err(error_to_py)?;
            Ok(ConservativeGrid::Healpix(hp))
        }
        "gaussian" | "gaussian_rings" => {
            let lats_obj = dict
                .get_item("lats_rad")?
                .ok_or_else(|| PyValueError::new_err("gaussian tgt_spec requires 'lats_rad'"))?;
            let nloen_obj = dict
                .get_item("nloen")?
                .ok_or_else(|| PyValueError::new_err("gaussian tgt_spec requires 'nloen'"))?;
            let lats_b = borrow_1d::<f64>(py, &lats_obj, "float64")?;
            let nloen_b = borrow_1d::<i64>(py, &nloen_obj, "int64")?;
            let nloen: Vec<usize> = nloen_b
                .as_slice()
                .iter()
                .map(|&v| {
                    usize::try_from(v).map_err(|_| PyValueError::new_err("nloen must be > 0"))
                })
                .collect::<PyResult<Vec<_>>>()?;
            let lon0_rad: f64 = match dict.get_item("lon0_rad")? {
                Some(v) if !v.is_none() => v.extract()?,
                _ => 0.0,
            };
            let lat_bounds_rad = match dict.get_item("lat_bounds_rad")?.filter(|v| !v.is_none()) {
                Some(b) => Some(borrow_1d::<f64>(py, &b, "float64")?.as_slice().to_vec()),
                None => None,
            };
            Ok(ConservativeGrid::GaussianRings {
                lats_rad: lats_b.as_slice().to_vec(),
                nloen,
                lon0_rad,
                lat_bounds_rad,
            })
        }
        "regular_ll" | "ll" | "regular_latlon" => {
            let lats_obj = dict
                .get_item("lats_rad")?
                .ok_or_else(|| PyValueError::new_err("regular_ll tgt_spec requires 'lats_rad'"))?;
            let lons_obj = dict
                .get_item("lons_rad")?
                .ok_or_else(|| PyValueError::new_err("regular_ll tgt_spec requires 'lons_rad'"))?;
            let lats_b = borrow_1d::<f64>(py, &lats_obj, "float64")?;
            let lons_b = borrow_1d::<f64>(py, &lons_obj, "float64")?;
            let lat_bounds_rad = match dict.get_item("lat_bounds_rad")?.filter(|v| !v.is_none()) {
                Some(b) => Some(borrow_1d::<f64>(py, &b, "float64")?.as_slice().to_vec()),
                None => None,
            };
            let lon_bounds_rad = match dict.get_item("lon_bounds_rad")?.filter(|v| !v.is_none()) {
                Some(b) => Some(borrow_1d::<f64>(py, &b, "float64")?.as_slice().to_vec()),
                None => None,
            };
            Ok(ConservativeGrid::RegularLatLon {
                lats_rad: lats_b.as_slice().to_vec(),
                lons_rad: lons_b.as_slice().to_vec(),
                lat_bounds_rad,
                lon_bounds_rad,
            })
        }
        other => Err(PyValueError::new_err(format!(
            "unknown ConservativeGrid kind {other:?}"
        ))),
    }
}

/// Infer missing `U`/`V`/`F` coordinates [radians], great-circle metrics [m], and masks.
#[pyfunction]
#[pyo3(signature = (
    t_lat_rad,
    t_lon_rad,
    u_lat_rad=None,
    u_lon_rad=None,
    v_lat_rad=None,
    v_lon_rad=None,
    f_lat_rad=None,
    f_lon_rad=None,
    e1t=None,
    e2t=None,
    e1u=None,
    e2u=None,
    e1v=None,
    e2v=None,
    e1f=None,
    e2f=None,
    tmask=None,
    umask=None,
    vmask=None,
    fmask=None,
    periodic_x=false,
    north_fold="none",
    radius=6_371_229.0
))]
#[allow(clippy::too_many_arguments)]
fn cgrid_infer_geometry<'py>(
    py: Python<'py>,
    t_lat_rad: &Bound<'py, PyAny>,
    t_lon_rad: &Bound<'py, PyAny>,
    u_lat_rad: Option<&Bound<'py, PyAny>>,
    u_lon_rad: Option<&Bound<'py, PyAny>>,
    v_lat_rad: Option<&Bound<'py, PyAny>>,
    v_lon_rad: Option<&Bound<'py, PyAny>>,
    f_lat_rad: Option<&Bound<'py, PyAny>>,
    f_lon_rad: Option<&Bound<'py, PyAny>>,
    e1t: Option<&Bound<'py, PyAny>>,
    e2t: Option<&Bound<'py, PyAny>>,
    e1u: Option<&Bound<'py, PyAny>>,
    e2u: Option<&Bound<'py, PyAny>>,
    e1v: Option<&Bound<'py, PyAny>>,
    e2v: Option<&Bound<'py, PyAny>>,
    e1f: Option<&Bound<'py, PyAny>>,
    e2f: Option<&Bound<'py, PyAny>>,
    tmask: Option<&Bound<'py, PyAny>>,
    umask: Option<&Bound<'py, PyAny>>,
    vmask: Option<&Bound<'py, PyAny>>,
    fmask: Option<&Bound<'py, PyAny>>,
    periodic_x: bool,
    north_fold: &str,
    radius: f64,
) -> PyResult<Bound<'py, PyDict>> {
    let t_la = borrow_2d::<f64>(py, t_lat_rad, "float64", "t_lat_rad")?;
    let (ny, nx) = t_la.shape();
    let t_lo = borrow_2d_checked::<f64>(py, t_lon_rad, "float64", "t_lon_rad", (ny, nx))?;
    let u_la = borrow_opt_2d::<f64>(py, u_lat_rad, "float64", "u_lat_rad", (ny, nx))?;
    let u_lo = borrow_opt_2d::<f64>(py, u_lon_rad, "float64", "u_lon_rad", (ny, nx))?;
    let v_la = borrow_opt_2d::<f64>(py, v_lat_rad, "float64", "v_lat_rad", (ny, nx))?;
    let v_lo = borrow_opt_2d::<f64>(py, v_lon_rad, "float64", "v_lon_rad", (ny, nx))?;
    let f_la = borrow_opt_2d::<f64>(py, f_lat_rad, "float64", "f_lat_rad", (ny, nx))?;
    let f_lo = borrow_opt_2d::<f64>(py, f_lon_rad, "float64", "f_lon_rad", (ny, nx))?;

    let b_e1t = borrow_opt_2d::<f64>(py, e1t, "float64", "e1t", (ny, nx))?;
    let b_e2t = borrow_opt_2d::<f64>(py, e2t, "float64", "e2t", (ny, nx))?;
    let b_e1u = borrow_opt_2d::<f64>(py, e1u, "float64", "e1u", (ny, nx))?;
    let b_e2u = borrow_opt_2d::<f64>(py, e2u, "float64", "e2u", (ny, nx))?;
    let b_e1v = borrow_opt_2d::<f64>(py, e1v, "float64", "e1v", (ny, nx))?;
    let b_e2v = borrow_opt_2d::<f64>(py, e2v, "float64", "e2v", (ny, nx))?;
    let b_e1f = borrow_opt_2d::<f64>(py, e1f, "float64", "e1f", (ny, nx))?;
    let b_e2f = borrow_opt_2d::<f64>(py, e2f, "float64", "e2f", (ny, nx))?;

    let b_tm = borrow_opt_2d::<bool>(py, tmask, "bool", "tmask", (ny, nx))?;
    let b_um = borrow_opt_2d::<bool>(py, umask, "bool", "umask", (ny, nx))?;
    let b_vm = borrow_opt_2d::<bool>(py, vmask, "bool", "vmask", (ny, nx))?;
    let b_fm = borrow_opt_2d::<bool>(py, fmask, "bool", "fmask", (ny, nx))?;

    let fold_enum = NorthFold::parse(north_fold).map_err(error_to_py)?;

    let s_t_la = t_la.as_slice();
    let s_t_lo = t_lo.as_slice();
    let s_u_la = u_la.as_ref().map(Borrowed2D::as_slice);
    let s_u_lo = u_lo.as_ref().map(Borrowed2D::as_slice);
    let s_v_la = v_la.as_ref().map(Borrowed2D::as_slice);
    let s_v_lo = v_lo.as_ref().map(Borrowed2D::as_slice);
    let s_f_la = f_la.as_ref().map(Borrowed2D::as_slice);
    let s_f_lo = f_lo.as_ref().map(Borrowed2D::as_slice);
    let s_e1t = b_e1t.as_ref().map(Borrowed2D::as_slice);
    let s_e2t = b_e2t.as_ref().map(Borrowed2D::as_slice);
    let s_e1u = b_e1u.as_ref().map(Borrowed2D::as_slice);
    let s_e2u = b_e2u.as_ref().map(Borrowed2D::as_slice);
    let s_e1v = b_e1v.as_ref().map(Borrowed2D::as_slice);
    let s_e2v = b_e2v.as_ref().map(Borrowed2D::as_slice);
    let s_e1f = b_e1f.as_ref().map(Borrowed2D::as_slice);
    let s_e2f = b_e2f.as_ref().map(Borrowed2D::as_slice);
    let s_tm = b_tm.as_ref().map(Borrowed2D::as_slice);
    let s_um = b_um.as_ref().map(Borrowed2D::as_slice);
    let s_vm = b_vm.as_ref().map(Borrowed2D::as_slice);
    let s_fm = b_fm.as_ref().map(Borrowed2D::as_slice);

    let geom = py
        .detach(|| {
            rs_infer_cgrid_geometry(
                ny, nx, s_t_la, s_t_lo, s_u_la, s_u_lo, s_v_la, s_v_lo, s_f_la, s_f_lo, s_e1t,
                s_e2t, s_e1u, s_e2u, s_e1v, s_e2v, s_e1f, s_e2f, s_tm, s_um, s_vm, s_fm,
                periodic_x, fold_enum, radius,
            )
        })
        .map_err(error_to_py)?;

    let out = PyDict::new(py);
    out.set_item("u_lat_rad", into_pyarray_2d(py, geom.u_lat_rad, ny, nx)?)?;
    out.set_item("u_lon_rad", into_pyarray_2d(py, geom.u_lon_rad, ny, nx)?)?;
    out.set_item("v_lat_rad", into_pyarray_2d(py, geom.v_lat_rad, ny, nx)?)?;
    out.set_item("v_lon_rad", into_pyarray_2d(py, geom.v_lon_rad, ny, nx)?)?;
    out.set_item("f_lat_rad", into_pyarray_2d(py, geom.f_lat_rad, ny, nx)?)?;
    out.set_item("f_lon_rad", into_pyarray_2d(py, geom.f_lon_rad, ny, nx)?)?;
    out.set_item("e1t", into_pyarray_2d(py, geom.e1t, ny, nx)?)?;
    out.set_item("e2t", into_pyarray_2d(py, geom.e2t, ny, nx)?)?;
    out.set_item("e1u", into_pyarray_2d(py, geom.e1u, ny, nx)?)?;
    out.set_item("e2u", into_pyarray_2d(py, geom.e2u, ny, nx)?)?;
    out.set_item("e1v", into_pyarray_2d(py, geom.e1v, ny, nx)?)?;
    out.set_item("e2v", into_pyarray_2d(py, geom.e2v, ny, nx)?)?;
    out.set_item("e1f", into_pyarray_2d(py, geom.e1f, ny, nx)?)?;
    out.set_item("e2f", into_pyarray_2d(py, geom.e2f, ny, nx)?)?;
    out.set_item("tmask", into_pyarray_2d(py, geom.tmask, ny, nx)?)?;
    out.set_item("umask", into_pyarray_2d(py, geom.umask, ny, nx)?)?;
    out.set_item("vmask", into_pyarray_2d(py, geom.vmask, ny, nx)?)?;
    out.set_item("fmask", into_pyarray_2d(py, geom.fmask, ny, nx)?)?;
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
fn cgrid_divergence_typed<'py, T: Element + ZeroAllocFloat>(
    py: Python<'py>,
    u: &Bound<'py, PyAny>,
    v: &Bound<'py, PyAny>,
    ny: usize,
    nx: usize,
    e1t: &[f64],
    e2t: &[f64],
    e2u: &[f64],
    e1v: &[f64],
    tmask: &[bool],
    umask: &[bool],
    vmask: &[bool],
    periodic_x: bool,
    north_fold: NorthFold,
    e3u: Option<&Bound<'py, PyAny>>,
    e3v: Option<&Bound<'py, PyAny>>,
    e3t: Option<&Bound<'py, PyAny>>,
    dtype_name: &str,
) -> PyResult<Bound<'py, PyAny>> {
    let ub = borrow_nd_c::<T>(py, u, dtype_name)?;
    let vb = borrow_nd_c::<T>(py, v, dtype_name)?;
    let shape = ub.shape().to_vec();
    let n_outer = check_uv_shapes(&shape, vb.shape(), ny, nx)?;
    let b_e3u = borrow_opt_e3(py, e3u, &shape, ny, nx, "e3u")?;
    let b_e3v = borrow_opt_e3(py, e3v, &shape, ny, nx, "e3v")?;
    let b_e3t = borrow_opt_e3(py, e3t, &shape, ny, nx, "e3t")?;

    let view = CGridView {
        ny,
        nx,
        periodic_x,
        north_fold,
        t_lat_rad: &[],
        t_lon_rad: &[],
        u_lat_rad: &[],
        u_lon_rad: &[],
        v_lat_rad: &[],
        v_lon_rad: &[],
        f_lat_rad: &[],
        f_lon_rad: &[],
        e1t,
        e2t,
        e1u: &[],
        e2u,
        e1v,
        e2v: &[],
        e1f: &[],
        e2f: &[],
        tmask,
        umask,
        vmask,
        fmask: &[],
    };
    let u_s = ub.as_slice();
    let v_s = vb.as_slice();
    let e3u_s = as_e3_slice(&b_e3u, ny, nx);
    let e3v_s = as_e3_slice(&b_e3v, ny, nx);
    let e3t_s = as_e3_slice(&b_e3t, ny, nx);

    let out = py
        .detach(|| rs_cgrid_divergence(u_s, v_s, n_outer, &view, e3u_s, e3v_s, e3t_s))
        .map_err(error_to_py)?;
    into_pyarray_nd(py, out, &shape)
}

/// Finite-volume `T`-cell divergence on an Arakawa-C staggered grid (`f32`/`f64`, Rayon-parallel).
#[pyfunction]
#[pyo3(signature = (u, v, e1t, e2t, e2u, e1v, tmask, umask, vmask, periodic_x=false, north_fold="none", e3u=None, e3v=None, e3t=None))]
#[allow(clippy::too_many_arguments)]
fn cgrid_divergence<'py>(
    py: Python<'py>,
    u: &Bound<'py, PyAny>,
    v: &Bound<'py, PyAny>,
    e1t: &Bound<'py, PyAny>,
    e2t: &Bound<'py, PyAny>,
    e2u: &Bound<'py, PyAny>,
    e1v: &Bound<'py, PyAny>,
    tmask: &Bound<'py, PyAny>,
    umask: &Bound<'py, PyAny>,
    vmask: &Bound<'py, PyAny>,
    periodic_x: bool,
    north_fold: &str,
    e3u: Option<&Bound<'py, PyAny>>,
    e3v: Option<&Bound<'py, PyAny>>,
    e3t: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyAny>> {
    let b_e1t = borrow_2d::<f64>(py, e1t, "float64", "e1t")?;
    let (ny, nx) = b_e1t.shape();
    let b_e2t = borrow_2d_checked::<f64>(py, e2t, "float64", "e2t", (ny, nx))?;
    let b_e2u = borrow_2d_checked::<f64>(py, e2u, "float64", "e2u", (ny, nx))?;
    let b_e1v = borrow_2d_checked::<f64>(py, e1v, "float64", "e1v", (ny, nx))?;
    let b_tm = borrow_2d_checked::<bool>(py, tmask, "bool", "tmask", (ny, nx))?;
    let b_um = borrow_2d_checked::<bool>(py, umask, "bool", "umask", (ny, nx))?;
    let b_vm = borrow_2d_checked::<bool>(py, vmask, "bool", "vmask", (ny, nx))?;
    let fold = NorthFold::parse(north_fold).map_err(error_to_py)?;

    if is_f32_array(u) && is_f32_array(v) {
        cgrid_divergence_typed::<f32>(
            py,
            u,
            v,
            ny,
            nx,
            b_e1t.as_slice(),
            b_e2t.as_slice(),
            b_e2u.as_slice(),
            b_e1v.as_slice(),
            b_tm.as_slice(),
            b_um.as_slice(),
            b_vm.as_slice(),
            periodic_x,
            fold,
            e3u,
            e3v,
            e3t,
            "float32",
        )
    } else {
        cgrid_divergence_typed::<f64>(
            py,
            u,
            v,
            ny,
            nx,
            b_e1t.as_slice(),
            b_e2t.as_slice(),
            b_e2u.as_slice(),
            b_e1v.as_slice(),
            b_tm.as_slice(),
            b_um.as_slice(),
            b_vm.as_slice(),
            periodic_x,
            fold,
            e3u,
            e3v,
            e3t,
            "float64",
        )
    }
}

#[allow(clippy::too_many_arguments)]
fn cgrid_vorticity_typed<'py, T: Element + ZeroAllocFloat>(
    py: Python<'py>,
    u: &Bound<'py, PyAny>,
    v: &Bound<'py, PyAny>,
    ny: usize,
    nx: usize,
    e1f: &[f64],
    e2f: &[f64],
    e1u: &[f64],
    e2v: &[f64],
    umask: &[bool],
    vmask: &[bool],
    fmask: &[bool],
    periodic_x: bool,
    north_fold: NorthFold,
    slip: CoastlineSlip,
    dtype_name: &str,
) -> PyResult<Bound<'py, PyAny>> {
    let ub = borrow_nd_c::<T>(py, u, dtype_name)?;
    let vb = borrow_nd_c::<T>(py, v, dtype_name)?;
    let shape = ub.shape().to_vec();
    let n_outer = check_uv_shapes(&shape, vb.shape(), ny, nx)?;
    let view = CGridView {
        ny,
        nx,
        periodic_x,
        north_fold,
        t_lat_rad: &[],
        t_lon_rad: &[],
        u_lat_rad: &[],
        u_lon_rad: &[],
        v_lat_rad: &[],
        v_lon_rad: &[],
        f_lat_rad: &[],
        f_lon_rad: &[],
        e1t: &[],
        e2t: &[],
        e1u,
        e2u: &[],
        e1v: &[],
        e2v,
        e1f,
        e2f,
        tmask: &[],
        umask,
        vmask,
        fmask,
    };
    let u_s = ub.as_slice();
    let v_s = vb.as_slice();
    let out = py
        .detach(|| rs_cgrid_vorticity(u_s, v_s, n_outer, &view, slip))
        .map_err(error_to_py)?;
    into_pyarray_nd(py, out, &shape)
}

/// Exact `F`-point Kelvin–Stokes relative vorticity on an Arakawa-C grid (`f32`/`f64`).
#[pyfunction]
#[pyo3(signature = (u, v, e1f, e2f, e1u, e2v, umask, vmask, fmask, periodic_x=false, north_fold="none", coastline="free_slip"))]
#[allow(clippy::too_many_arguments)]
fn cgrid_vorticity<'py>(
    py: Python<'py>,
    u: &Bound<'py, PyAny>,
    v: &Bound<'py, PyAny>,
    e1f: &Bound<'py, PyAny>,
    e2f: &Bound<'py, PyAny>,
    e1u: &Bound<'py, PyAny>,
    e2v: &Bound<'py, PyAny>,
    umask: &Bound<'py, PyAny>,
    vmask: &Bound<'py, PyAny>,
    fmask: &Bound<'py, PyAny>,
    periodic_x: bool,
    north_fold: &str,
    coastline: &str,
) -> PyResult<Bound<'py, PyAny>> {
    let b_e1f = borrow_2d::<f64>(py, e1f, "float64", "e1f")?;
    let (ny, nx) = b_e1f.shape();
    let b_e2f = borrow_2d_checked::<f64>(py, e2f, "float64", "e2f", (ny, nx))?;
    let b_e1u = borrow_2d_checked::<f64>(py, e1u, "float64", "e1u", (ny, nx))?;
    let b_e2v = borrow_2d_checked::<f64>(py, e2v, "float64", "e2v", (ny, nx))?;
    let b_um = borrow_2d_checked::<bool>(py, umask, "bool", "umask", (ny, nx))?;
    let b_vm = borrow_2d_checked::<bool>(py, vmask, "bool", "vmask", (ny, nx))?;
    let b_fm = borrow_2d_checked::<bool>(py, fmask, "bool", "fmask", (ny, nx))?;
    let fold = NorthFold::parse(north_fold).map_err(error_to_py)?;
    let slip = CoastlineSlip::parse(coastline).map_err(error_to_py)?;

    if is_f32_array(u) && is_f32_array(v) {
        cgrid_vorticity_typed::<f32>(
            py,
            u,
            v,
            ny,
            nx,
            b_e1f.as_slice(),
            b_e2f.as_slice(),
            b_e1u.as_slice(),
            b_e2v.as_slice(),
            b_um.as_slice(),
            b_vm.as_slice(),
            b_fm.as_slice(),
            periodic_x,
            fold,
            slip,
            "float32",
        )
    } else {
        cgrid_vorticity_typed::<f64>(
            py,
            u,
            v,
            ny,
            nx,
            b_e1f.as_slice(),
            b_e2f.as_slice(),
            b_e1u.as_slice(),
            b_e2v.as_slice(),
            b_um.as_slice(),
            b_vm.as_slice(),
            b_fm.as_slice(),
            periodic_x,
            fold,
            slip,
            "float64",
        )
    }
}

#[allow(clippy::too_many_arguments)]
fn cgrid_to_agrid_typed<'py, T: Element + ZeroAllocFloat>(
    py: Python<'py>,
    u: &Bound<'py, PyAny>,
    v: &Bound<'py, PyAny>,
    ny: usize,
    nx: usize,
    t_lat_rad: &[f64],
    t_lon_rad: &[f64],
    u_lat_rad: &[f64],
    u_lon_rad: &[f64],
    v_lat_rad: &[f64],
    v_lon_rad: &[f64],
    e1u: &[f64],
    e2u: &[f64],
    e1v: &[f64],
    e2v: &[f64],
    tmask: &[bool],
    umask: &[bool],
    vmask: &[bool],
    periodic_x: bool,
    north_fold: NorthFold,
    weighting: StaggerWeighting,
    coastline_mode: CoastlineMode,
    rotate_to_geographic: bool,
    e3u: Option<&Bound<'py, PyAny>>,
    e3v: Option<&Bound<'py, PyAny>>,
    dtype_name: &str,
) -> PyResult<Bound<'py, PyTuple>> {
    let ub = borrow_nd_c::<T>(py, u, dtype_name)?;
    let vb = borrow_nd_c::<T>(py, v, dtype_name)?;
    let shape = ub.shape().to_vec();
    let n_outer = check_uv_shapes(&shape, vb.shape(), ny, nx)?;
    let b_e3u = borrow_opt_e3(py, e3u, &shape, ny, nx, "e3u")?;
    let b_e3v = borrow_opt_e3(py, e3v, &shape, ny, nx, "e3v")?;

    let view = CGridView {
        ny,
        nx,
        periodic_x,
        north_fold,
        t_lat_rad,
        t_lon_rad,
        u_lat_rad,
        u_lon_rad,
        v_lat_rad,
        v_lon_rad,
        f_lat_rad: &[],
        f_lon_rad: &[],
        e1t: &[],
        e2t: &[],
        e1u,
        e2u,
        e1v,
        e2v,
        e1f: &[],
        e2f: &[],
        tmask,
        umask,
        vmask,
        fmask: &[],
    };
    let u_s = ub.as_slice();
    let v_s = vb.as_slice();
    let e3u_s = as_e3_slice(&b_e3u, ny, nx);
    let e3v_s = as_e3_slice(&b_e3v, ny, nx);
    let (uo, vo) = py
        .detach(|| {
            rs_cgrid_to_agrid(
                u_s,
                v_s,
                n_outer,
                &view,
                weighting,
                coastline_mode,
                rotate_to_geographic,
                e3u_s,
                e3v_s,
            )
        })
        .map_err(error_to_py)?;
    PyTuple::new(
        py,
        [
            into_pyarray_nd(py, uo, &shape)?,
            into_pyarray_nd(py, vo, &shape)?,
        ],
    )
}

/// Flux/metric-weighted Arakawa-C face-to-center `(U, V -> T)` vector reconstruction.
#[pyfunction]
#[pyo3(signature = (
    u,
    v,
    t_lat_rad,
    t_lon_rad,
    e1u,
    e2u,
    e1v,
    e2v,
    tmask,
    umask,
    vmask,
    periodic_x=false,
    north_fold="none",
    weighting="flux",
    coastline_mode="zero_flux",
    rotate_to_geographic=false,
    e3u=None,
    e3v=None,
    u_lat_rad=None,
    u_lon_rad=None,
    v_lat_rad=None,
    v_lon_rad=None
))]
#[allow(clippy::too_many_arguments)]
fn cgrid_to_agrid<'py>(
    py: Python<'py>,
    u: &Bound<'py, PyAny>,
    v: &Bound<'py, PyAny>,
    t_lat_rad: &Bound<'py, PyAny>,
    t_lon_rad: &Bound<'py, PyAny>,
    e1u: &Bound<'py, PyAny>,
    e2u: &Bound<'py, PyAny>,
    e1v: &Bound<'py, PyAny>,
    e2v: &Bound<'py, PyAny>,
    tmask: &Bound<'py, PyAny>,
    umask: &Bound<'py, PyAny>,
    vmask: &Bound<'py, PyAny>,
    periodic_x: bool,
    north_fold: &str,
    weighting: &str,
    coastline_mode: &str,
    rotate_to_geographic: bool,
    e3u: Option<&Bound<'py, PyAny>>,
    e3v: Option<&Bound<'py, PyAny>>,
    u_lat_rad: Option<&Bound<'py, PyAny>>,
    u_lon_rad: Option<&Bound<'py, PyAny>>,
    v_lat_rad: Option<&Bound<'py, PyAny>>,
    v_lon_rad: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyTuple>> {
    let b_tla = borrow_2d::<f64>(py, t_lat_rad, "float64", "t_lat_rad")?;
    let (ny, nx) = b_tla.shape();
    let b_tlo = borrow_2d_checked::<f64>(py, t_lon_rad, "float64", "t_lon_rad", (ny, nx))?;
    let b_ula = borrow_opt_2d::<f64>(py, u_lat_rad, "float64", "u_lat_rad", (ny, nx))?;
    let b_ulo = borrow_opt_2d::<f64>(py, u_lon_rad, "float64", "u_lon_rad", (ny, nx))?;
    let b_vla = borrow_opt_2d::<f64>(py, v_lat_rad, "float64", "v_lat_rad", (ny, nx))?;
    let b_vlo = borrow_opt_2d::<f64>(py, v_lon_rad, "float64", "v_lon_rad", (ny, nx))?;
    let b_e1u = borrow_2d_checked::<f64>(py, e1u, "float64", "e1u", (ny, nx))?;
    let b_e2u = borrow_2d_checked::<f64>(py, e2u, "float64", "e2u", (ny, nx))?;
    let b_e1v = borrow_2d_checked::<f64>(py, e1v, "float64", "e1v", (ny, nx))?;
    let b_e2v = borrow_2d_checked::<f64>(py, e2v, "float64", "e2v", (ny, nx))?;
    let b_tm = borrow_2d_checked::<bool>(py, tmask, "bool", "tmask", (ny, nx))?;
    let b_um = borrow_2d_checked::<bool>(py, umask, "bool", "umask", (ny, nx))?;
    let b_vm = borrow_2d_checked::<bool>(py, vmask, "bool", "vmask", (ny, nx))?;
    let fold = NorthFold::parse(north_fold).map_err(error_to_py)?;
    let wt = StaggerWeighting::parse(weighting).map_err(error_to_py)?;
    let cm = CoastlineMode::parse(coastline_mode).map_err(error_to_py)?;

    let ula_s = b_ula.as_ref().map_or(&[][..], Borrowed2D::as_slice);
    let ulo_s = b_ulo.as_ref().map_or(&[][..], Borrowed2D::as_slice);
    let vla_s = b_vla.as_ref().map_or(&[][..], Borrowed2D::as_slice);
    let vlo_s = b_vlo.as_ref().map_or(&[][..], Borrowed2D::as_slice);

    if is_f32_array(u) && is_f32_array(v) {
        cgrid_to_agrid_typed::<f32>(
            py,
            u,
            v,
            ny,
            nx,
            b_tla.as_slice(),
            b_tlo.as_slice(),
            ula_s,
            ulo_s,
            vla_s,
            vlo_s,
            b_e1u.as_slice(),
            b_e2u.as_slice(),
            b_e1v.as_slice(),
            b_e2v.as_slice(),
            b_tm.as_slice(),
            b_um.as_slice(),
            b_vm.as_slice(),
            periodic_x,
            fold,
            wt,
            cm,
            rotate_to_geographic,
            e3u,
            e3v,
            "float32",
        )
    } else {
        cgrid_to_agrid_typed::<f64>(
            py,
            u,
            v,
            ny,
            nx,
            b_tla.as_slice(),
            b_tlo.as_slice(),
            ula_s,
            ulo_s,
            vla_s,
            vlo_s,
            b_e1u.as_slice(),
            b_e2u.as_slice(),
            b_e1v.as_slice(),
            b_e2v.as_slice(),
            b_tm.as_slice(),
            b_um.as_slice(),
            b_vm.as_slice(),
            periodic_x,
            fold,
            wt,
            cm,
            rotate_to_geographic,
            e3u,
            e3v,
            "float64",
        )
    }
}

#[allow(clippy::too_many_arguments)]
fn agrid_to_cgrid_typed<'py, T: Element + ZeroAllocFloat>(
    py: Python<'py>,
    u: &Bound<'py, PyAny>,
    v: &Bound<'py, PyAny>,
    ny: usize,
    nx: usize,
    t_lat_rad: &[f64],
    t_lon_rad: &[f64],
    u_lat_rad: &[f64],
    u_lon_rad: &[f64],
    v_lat_rad: &[f64],
    v_lon_rad: &[f64],
    e1t: &[f64],
    e2t: &[f64],
    tmask: &[bool],
    umask: &[bool],
    vmask: &[bool],
    periodic_x: bool,
    north_fold: NorthFold,
    geographic: bool,
    weighting: StaggerWeighting,
    dry_value: f64,
    dtype_name: &str,
) -> PyResult<Bound<'py, PyTuple>> {
    let ub = borrow_nd_c::<T>(py, u, dtype_name)?;
    let vb = borrow_nd_c::<T>(py, v, dtype_name)?;
    let shape = ub.shape().to_vec();
    let n_outer = check_uv_shapes(&shape, vb.shape(), ny, nx)?;
    let view = CGridView {
        ny,
        nx,
        periodic_x,
        north_fold,
        t_lat_rad,
        t_lon_rad,
        u_lat_rad,
        u_lon_rad,
        v_lat_rad,
        v_lon_rad,
        f_lat_rad: &[],
        f_lon_rad: &[],
        e1t,
        e2t,
        e1u: &[],
        e2u: &[],
        e1v: &[],
        e2v: &[],
        e1f: &[],
        e2f: &[],
        tmask,
        umask,
        vmask,
        fmask: &[],
    };
    let u_s = ub.as_slice();
    let v_s = vb.as_slice();
    let (uo, vo) = py
        .detach(|| rs_agrid_to_cgrid(u_s, v_s, n_outer, &view, geographic, weighting, dry_value))
        .map_err(error_to_py)?;
    PyTuple::new(
        py,
        [
            into_pyarray_nd(py, uo, &shape)?,
            into_pyarray_nd(py, vo, &shape)?,
        ],
    )
}

/// 3D spherical metric/area-weighted `T`-center-to-staggered `(U, V)` face projection.
#[pyfunction]
#[pyo3(signature = (
    u,
    v,
    t_lat_rad,
    t_lon_rad,
    u_lat_rad,
    u_lon_rad,
    v_lat_rad,
    v_lon_rad,
    e1t,
    e2t,
    tmask,
    umask,
    vmask,
    periodic_x=false,
    north_fold="none",
    geographic=false,
    weighting="area",
    dry_value=f64::NAN
))]
#[allow(clippy::too_many_arguments)]
fn agrid_to_cgrid<'py>(
    py: Python<'py>,
    u: &Bound<'py, PyAny>,
    v: &Bound<'py, PyAny>,
    t_lat_rad: &Bound<'py, PyAny>,
    t_lon_rad: &Bound<'py, PyAny>,
    u_lat_rad: &Bound<'py, PyAny>,
    u_lon_rad: &Bound<'py, PyAny>,
    v_lat_rad: &Bound<'py, PyAny>,
    v_lon_rad: &Bound<'py, PyAny>,
    e1t: &Bound<'py, PyAny>,
    e2t: &Bound<'py, PyAny>,
    tmask: &Bound<'py, PyAny>,
    umask: &Bound<'py, PyAny>,
    vmask: &Bound<'py, PyAny>,
    periodic_x: bool,
    north_fold: &str,
    geographic: bool,
    weighting: &str,
    dry_value: f64,
) -> PyResult<Bound<'py, PyTuple>> {
    let b_tla = borrow_2d::<f64>(py, t_lat_rad, "float64", "t_lat_rad")?;
    let (ny, nx) = b_tla.shape();
    let b_tlo = borrow_2d_checked::<f64>(py, t_lon_rad, "float64", "t_lon_rad", (ny, nx))?;
    let b_ula = borrow_2d_checked::<f64>(py, u_lat_rad, "float64", "u_lat_rad", (ny, nx))?;
    let b_ulo = borrow_2d_checked::<f64>(py, u_lon_rad, "float64", "u_lon_rad", (ny, nx))?;
    let b_vla = borrow_2d_checked::<f64>(py, v_lat_rad, "float64", "v_lat_rad", (ny, nx))?;
    let b_vlo = borrow_2d_checked::<f64>(py, v_lon_rad, "float64", "v_lon_rad", (ny, nx))?;
    let b_e1t = borrow_2d_checked::<f64>(py, e1t, "float64", "e1t", (ny, nx))?;
    let b_e2t = borrow_2d_checked::<f64>(py, e2t, "float64", "e2t", (ny, nx))?;
    let b_tm = borrow_2d_checked::<bool>(py, tmask, "bool", "tmask", (ny, nx))?;
    let b_um = borrow_2d_checked::<bool>(py, umask, "bool", "umask", (ny, nx))?;
    let b_vm = borrow_2d_checked::<bool>(py, vmask, "bool", "vmask", (ny, nx))?;
    let fold = NorthFold::parse(north_fold).map_err(error_to_py)?;
    let wt = StaggerWeighting::parse(weighting).map_err(error_to_py)?;

    if is_f32_array(u) && is_f32_array(v) {
        agrid_to_cgrid_typed::<f32>(
            py,
            u,
            v,
            ny,
            nx,
            b_tla.as_slice(),
            b_tlo.as_slice(),
            b_ula.as_slice(),
            b_ulo.as_slice(),
            b_vla.as_slice(),
            b_vlo.as_slice(),
            b_e1t.as_slice(),
            b_e2t.as_slice(),
            b_tm.as_slice(),
            b_um.as_slice(),
            b_vm.as_slice(),
            periodic_x,
            fold,
            geographic,
            wt,
            dry_value,
            "float32",
        )
    } else {
        agrid_to_cgrid_typed::<f64>(
            py,
            u,
            v,
            ny,
            nx,
            b_tla.as_slice(),
            b_tlo.as_slice(),
            b_ula.as_slice(),
            b_ulo.as_slice(),
            b_vla.as_slice(),
            b_vlo.as_slice(),
            b_e1t.as_slice(),
            b_e2t.as_slice(),
            b_tm.as_slice(),
            b_um.as_slice(),
            b_vm.as_slice(),
            periodic_x,
            fold,
            geographic,
            wt,
            dry_value,
            "float64",
        )
    }
}

/// Flux-conservative / 3D-Cartesian staggered vector remapping (`C -> A` or `C -> C`).
#[pyfunction]
#[pyo3(signature = (
    u,
    v,
    src_t_lat_rad,
    src_t_lon_rad,
    src_u_lat_rad,
    src_u_lon_rad,
    src_v_lat_rad,
    src_v_lon_rad,
    src_f_lat_rad,
    src_f_lon_rad,
    src_e1t,
    src_e2t,
    src_e1u,
    src_e2u,
    src_e1v,
    src_e2v,
    src_tmask,
    src_umask,
    src_vmask,
    src_periodic_x,
    src_north_fold,
    target_kind,
    tgt_lats_rad,
    tgt_lons_rad,
    tgt_shape,
    tgt_spec=None,
    tgt_u_lat_rad=None,
    tgt_u_lon_rad=None,
    tgt_v_lat_rad=None,
    tgt_v_lon_rad=None,
    tgt_f_lat_rad=None,
    tgt_f_lon_rad=None,
    tgt_e1t=None,
    tgt_e2t=None,
    tgt_tmask=None,
    tgt_umask=None,
    tgt_vmask=None,
    tgt_periodic_x=false,
    tgt_north_fold="none",
    tgt_cos_alpha=None,
    tgt_sin_alpha=None,
    method="conservative",
    missing_mode="missing_if_all_missing",
    weighting="flux",
    coastline_mode="zero_flux",
    target_weighting="area",
    dry_value=f64::NAN,
    e3u=None,
    e3v=None,
    tgt_mask=None
))]
#[allow(clippy::too_many_arguments)]
fn regrid_cgrid_vector<'py>(
    py: Python<'py>,
    u: &Bound<'py, PyAny>,
    v: &Bound<'py, PyAny>,
    src_t_lat_rad: &Bound<'py, PyAny>,
    src_t_lon_rad: &Bound<'py, PyAny>,
    src_u_lat_rad: &Bound<'py, PyAny>,
    src_u_lon_rad: &Bound<'py, PyAny>,
    src_v_lat_rad: &Bound<'py, PyAny>,
    src_v_lon_rad: &Bound<'py, PyAny>,
    src_f_lat_rad: &Bound<'py, PyAny>,
    src_f_lon_rad: &Bound<'py, PyAny>,
    src_e1t: &Bound<'py, PyAny>,
    src_e2t: &Bound<'py, PyAny>,
    src_e1u: &Bound<'py, PyAny>,
    src_e2u: &Bound<'py, PyAny>,
    src_e1v: &Bound<'py, PyAny>,
    src_e2v: &Bound<'py, PyAny>,
    src_tmask: &Bound<'py, PyAny>,
    src_umask: &Bound<'py, PyAny>,
    src_vmask: &Bound<'py, PyAny>,
    src_periodic_x: bool,
    src_north_fold: &str,
    target_kind: &str,
    tgt_lats_rad: &Bound<'py, PyAny>,
    tgt_lons_rad: &Bound<'py, PyAny>,
    tgt_shape: Vec<usize>,
    tgt_spec: Option<&Bound<'py, PyAny>>,
    tgt_u_lat_rad: Option<&Bound<'py, PyAny>>,
    tgt_u_lon_rad: Option<&Bound<'py, PyAny>>,
    tgt_v_lat_rad: Option<&Bound<'py, PyAny>>,
    tgt_v_lon_rad: Option<&Bound<'py, PyAny>>,
    tgt_f_lat_rad: Option<&Bound<'py, PyAny>>,
    tgt_f_lon_rad: Option<&Bound<'py, PyAny>>,
    tgt_e1t: Option<&Bound<'py, PyAny>>,
    tgt_e2t: Option<&Bound<'py, PyAny>>,
    tgt_tmask: Option<&Bound<'py, PyAny>>,
    tgt_umask: Option<&Bound<'py, PyAny>>,
    tgt_vmask: Option<&Bound<'py, PyAny>>,
    tgt_periodic_x: bool,
    tgt_north_fold: &str,
    tgt_cos_alpha: Option<&Bound<'py, PyAny>>,
    tgt_sin_alpha: Option<&Bound<'py, PyAny>>,
    method: &str,
    missing_mode: &str,
    weighting: &str,
    coastline_mode: &str,
    target_weighting: &str,
    dry_value: f64,
    e3u: Option<&Bound<'py, PyAny>>,
    e3v: Option<&Bound<'py, PyAny>>,
    tgt_mask: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyTuple>> {
    let s_tla = borrow_2d::<f64>(py, src_t_lat_rad, "float64", "src_t_lat_rad")?;
    let (sy, sx) = s_tla.shape();
    let s_tlo = borrow_2d_checked::<f64>(py, src_t_lon_rad, "float64", "src_t_lon_rad", (sy, sx))?;
    let s_ula = borrow_2d_checked::<f64>(py, src_u_lat_rad, "float64", "src_u_lat_rad", (sy, sx))?;
    let s_ulo = borrow_2d_checked::<f64>(py, src_u_lon_rad, "float64", "src_u_lon_rad", (sy, sx))?;
    let s_vla = borrow_2d_checked::<f64>(py, src_v_lat_rad, "float64", "src_v_lat_rad", (sy, sx))?;
    let s_vlo = borrow_2d_checked::<f64>(py, src_v_lon_rad, "float64", "src_v_lon_rad", (sy, sx))?;
    let s_fla = borrow_2d_checked::<f64>(py, src_f_lat_rad, "float64", "src_f_lat_rad", (sy, sx))?;
    let s_flo = borrow_2d_checked::<f64>(py, src_f_lon_rad, "float64", "src_f_lon_rad", (sy, sx))?;
    let s_e1t = borrow_2d_checked::<f64>(py, src_e1t, "float64", "src_e1t", (sy, sx))?;
    let s_e2t = borrow_2d_checked::<f64>(py, src_e2t, "float64", "src_e2t", (sy, sx))?;
    let s_e1u = borrow_2d_checked::<f64>(py, src_e1u, "float64", "src_e1u", (sy, sx))?;
    let s_e2u = borrow_2d_checked::<f64>(py, src_e2u, "float64", "src_e2u", (sy, sx))?;
    let s_e1v = borrow_2d_checked::<f64>(py, src_e1v, "float64", "src_e1v", (sy, sx))?;
    let s_e2v = borrow_2d_checked::<f64>(py, src_e2v, "float64", "src_e2v", (sy, sx))?;
    let s_tm = borrow_2d_checked::<bool>(py, src_tmask, "bool", "src_tmask", (sy, sx))?;
    let s_um = borrow_2d_checked::<bool>(py, src_umask, "bool", "src_umask", (sy, sx))?;
    let s_vm = borrow_2d_checked::<bool>(py, src_vmask, "bool", "src_vmask", (sy, sx))?;
    let s_fold = NorthFold::parse(src_north_fold).map_err(error_to_py)?;

    let t_la_1d = borrow_1d::<f64>(py, tgt_lats_rad, "float64")?;
    let t_lo_1d = borrow_1d::<f64>(py, tgt_lons_rad, "float64")?;
    let n_tgt = t_la_1d.as_slice().len();
    if t_lo_1d.as_slice().len() != n_tgt {
        return Err(PyValueError::new_err(
            "tgt_lats_rad and tgt_lons_rad must have equal length",
        ));
    }
    let expected_tgt_prod = tgt_shape
        .iter()
        .try_fold(1_usize, |a, &b| a.checked_mul(b))
        .ok_or_else(|| PyValueError::new_err("tgt_shape overflows usize"))?;
    if expected_tgt_prod != n_tgt {
        return Err(PyValueError::new_err(format!(
            "tgt_shape {tgt_shape:?} product {expected_tgt_prod} does not match coordinate count {n_tgt}"
        )));
    }

    let method_enum = CGridRegridMethod::parse(method).map_err(error_to_py)?;
    let miss_enum = parse_missing_mode(missing_mode)?;
    let wt_enum = StaggerWeighting::parse(weighting).map_err(error_to_py)?;
    let cm_enum = CoastlineMode::parse(coastline_mode).map_err(error_to_py)?;
    let twt_enum = StaggerWeighting::parse(target_weighting).map_err(error_to_py)?;
    let t_fold = NorthFold::parse(tgt_north_fold).map_err(error_to_py)?;

    // Optional target A-grid mask (flattened)
    let b_tmask_a = match tgt_mask {
        Some(obj) if !obj.is_none() => {
            let b = borrow_nd_c::<bool>(py, obj, "bool")?;
            if b.as_slice().len() != n_tgt {
                return Err(PyValueError::new_err(format!(
                    "target_mask size {} does not match target grid size {n_tgt}",
                    b.as_slice().len()
                )));
            }
            Some(b)
        }
        _ => None,
    };

    // Optional target rotation cosines
    let b_tca = match tgt_cos_alpha {
        Some(obj) if !obj.is_none() => Some(borrow_1d::<f64>(py, obj, "float64")?),
        _ => None,
    };
    let b_tsa = match tgt_sin_alpha {
        Some(obj) if !obj.is_none() => Some(borrow_1d::<f64>(py, obj, "float64")?),
        _ => None,
    };
    if b_tca.is_some() != b_tsa.is_some() {
        return Err(PyValueError::new_err(
            "tgt_cos_alpha and tgt_sin_alpha must both be provided or both None",
        ));
    }

    // Optional target C-grid buffers
    let tk_norm = target_kind.trim().to_ascii_lowercase();
    let (ty, tx) = if tk_norm == "cgrid" || tk_norm == "curvilinear" {
        if tgt_shape.len() != 2 {
            return Err(PyValueError::new_err(format!(
                "target_kind={tk_norm:?} requires 2D tgt_shape, got {tgt_shape:?}"
            )));
        }
        (tgt_shape[0], tgt_shape[1])
    } else {
        (0, 0)
    };

    let t_ula = if tk_norm == "cgrid" {
        Some(borrow_2d_checked::<f64>(
            py,
            tgt_u_lat_rad
                .ok_or_else(|| PyValueError::new_err("cgrid target requires tgt_u_lat_rad"))?,
            "float64",
            "tgt_u_lat_rad",
            (ty, tx),
        )?)
    } else {
        None
    };
    let t_ulo = if tk_norm == "cgrid" {
        Some(borrow_2d_checked::<f64>(
            py,
            tgt_u_lon_rad
                .ok_or_else(|| PyValueError::new_err("cgrid target requires tgt_u_lon_rad"))?,
            "float64",
            "tgt_u_lon_rad",
            (ty, tx),
        )?)
    } else {
        None
    };
    let t_vla = if tk_norm == "cgrid" {
        Some(borrow_2d_checked::<f64>(
            py,
            tgt_v_lat_rad
                .ok_or_else(|| PyValueError::new_err("cgrid target requires tgt_v_lat_rad"))?,
            "float64",
            "tgt_v_lat_rad",
            (ty, tx),
        )?)
    } else {
        None
    };
    let t_vlo = if tk_norm == "cgrid" {
        Some(borrow_2d_checked::<f64>(
            py,
            tgt_v_lon_rad
                .ok_or_else(|| PyValueError::new_err("cgrid target requires tgt_v_lon_rad"))?,
            "float64",
            "tgt_v_lon_rad",
            (ty, tx),
        )?)
    } else {
        None
    };
    let t_fla = if tk_norm == "cgrid" {
        Some(borrow_2d_checked::<f64>(
            py,
            tgt_f_lat_rad
                .ok_or_else(|| PyValueError::new_err("cgrid target requires tgt_f_lat_rad"))?,
            "float64",
            "tgt_f_lat_rad",
            (ty, tx),
        )?)
    } else {
        None
    };
    let t_flo = if tk_norm == "cgrid" {
        Some(borrow_2d_checked::<f64>(
            py,
            tgt_f_lon_rad
                .ok_or_else(|| PyValueError::new_err("cgrid target requires tgt_f_lon_rad"))?,
            "float64",
            "tgt_f_lon_rad",
            (ty, tx),
        )?)
    } else {
        None
    };
    let t_e1t = if tk_norm == "cgrid" {
        Some(borrow_2d_checked::<f64>(
            py,
            tgt_e1t.ok_or_else(|| PyValueError::new_err("cgrid target requires tgt_e1t"))?,
            "float64",
            "tgt_e1t",
            (ty, tx),
        )?)
    } else {
        None
    };
    let t_e2t = if tk_norm == "cgrid" {
        Some(borrow_2d_checked::<f64>(
            py,
            tgt_e2t.ok_or_else(|| PyValueError::new_err("cgrid target requires tgt_e2t"))?,
            "float64",
            "tgt_e2t",
            (ty, tx),
        )?)
    } else {
        None
    };
    let t_tm = if tk_norm == "cgrid" {
        Some(borrow_2d_checked::<bool>(
            py,
            tgt_tmask.ok_or_else(|| PyValueError::new_err("cgrid target requires tgt_tmask"))?,
            "bool",
            "tgt_tmask",
            (ty, tx),
        )?)
    } else {
        None
    };
    let t_um = if tk_norm == "cgrid" {
        Some(borrow_2d_checked::<bool>(
            py,
            tgt_umask.ok_or_else(|| PyValueError::new_err("cgrid target requires tgt_umask"))?,
            "bool",
            "tgt_umask",
            (ty, tx),
        )?)
    } else {
        None
    };
    let t_vm = if tk_norm == "cgrid" {
        Some(borrow_2d_checked::<bool>(
            py,
            tgt_vmask.ok_or_else(|| PyValueError::new_err("cgrid target requires tgt_vmask"))?,
            "bool",
            "tgt_vmask",
            (ty, tx),
        )?)
    } else {
        None
    };

    let tgt_target = match tk_norm.as_str() {
        "cgrid" => CGridTarget::CGrid {
            grid: CGridView {
                ny: ty,
                nx: tx,
                periodic_x: tgt_periodic_x,
                north_fold: t_fold,
                t_lat_rad: t_la_1d.as_slice(),
                t_lon_rad: t_lo_1d.as_slice(),
                u_lat_rad: t_ula.as_ref().unwrap().as_slice(),
                u_lon_rad: t_ulo.as_ref().unwrap().as_slice(),
                v_lat_rad: t_vla.as_ref().unwrap().as_slice(),
                v_lon_rad: t_vlo.as_ref().unwrap().as_slice(),
                f_lat_rad: t_fla.as_ref().unwrap().as_slice(),
                f_lon_rad: t_flo.as_ref().unwrap().as_slice(),
                e1t: t_e1t.as_ref().unwrap().as_slice(),
                e2t: t_e2t.as_ref().unwrap().as_slice(),
                e1u: &[],
                e2u: &[],
                e1v: &[],
                e2v: &[],
                e1f: &[],
                e2f: &[],
                tmask: t_tm.as_ref().unwrap().as_slice(),
                umask: t_um.as_ref().unwrap().as_slice(),
                vmask: t_vm.as_ref().unwrap().as_slice(),
                fmask: &[],
            },
            weighting: twt_enum,
            dry_value,
        },
        "curvilinear" => {
            let rot = match (b_tca.as_ref(), b_tsa.as_ref()) {
                (Some(c), Some(s)) => Some((c.as_slice(), s.as_slice())),
                _ => None,
            };
            CGridTarget::CurvilinearA {
                lats_rad: t_la_1d.as_slice(),
                lons_rad: t_lo_1d.as_slice(),
                ny: ty,
                nx: tx,
                periodic_x: tgt_periodic_x,
                north_fold: t_fold,
                rot_cos_sin: rot,
            }
        }
        "conservative_spec" => {
            let spec_obj = tgt_spec.ok_or_else(|| {
                PyValueError::new_err("conservative_spec target requires tgt_spec")
            })?;
            let spec = parse_conservative_spec(py, spec_obj)?;
            CGridTarget::StructuredA {
                spec,
                lats_rad: t_la_1d.as_slice(),
                lons_rad: t_lo_1d.as_slice(),
            }
        }
        "points" => CGridTarget::PointsA {
            lats_rad: t_la_1d.as_slice(),
            lons_rad: t_lo_1d.as_slice(),
        },
        other => {
            return Err(PyValueError::new_err(format!(
                "unknown target_kind {other:?}"
            )));
        }
    };

    let src_view = CGridView {
        ny: sy,
        nx: sx,
        periodic_x: src_periodic_x,
        north_fold: s_fold,
        t_lat_rad: s_tla.as_slice(),
        t_lon_rad: s_tlo.as_slice(),
        u_lat_rad: s_ula.as_slice(),
        u_lon_rad: s_ulo.as_slice(),
        v_lat_rad: s_vla.as_slice(),
        v_lon_rad: s_vlo.as_slice(),
        f_lat_rad: s_fla.as_slice(),
        f_lon_rad: s_flo.as_slice(),
        e1t: s_e1t.as_slice(),
        e2t: s_e2t.as_slice(),
        e1u: s_e1u.as_slice(),
        e2u: s_e2u.as_slice(),
        e1v: s_e1v.as_slice(),
        e2v: s_e2v.as_slice(),
        e1f: &[],
        e2f: &[],
        tmask: s_tm.as_slice(),
        umask: s_um.as_slice(),
        vmask: s_vm.as_slice(),
        fmask: &[],
    };

    let tgt_mask_s = b_tmask_a.as_ref().map(BorrowedNdC::as_slice);

    if is_f32_array(u) && is_f32_array(v) {
        let ub = borrow_nd_c::<f32>(py, u, "float32")?;
        let vb = borrow_nd_c::<f32>(py, v, "float32")?;
        let in_shape = ub.shape().to_vec();
        let n_outer = check_uv_shapes(&in_shape, vb.shape(), sy, sx)?;
        let b_e3u = borrow_opt_e3(py, e3u, &in_shape, sy, sx, "e3u")?;
        let b_e3v = borrow_opt_e3(py, e3v, &in_shape, sy, sx, "e3v")?;
        let u_s = ub.as_slice();
        let v_s = vb.as_slice();
        let e3u_s = as_e3_slice(&b_e3u, sy, sx);
        let e3v_s = as_e3_slice(&b_e3v, sy, sx);
        let (uo, vo) = py
            .detach(|| {
                rs_regrid_cgrid_vector(
                    u_s,
                    v_s,
                    n_outer,
                    &src_view,
                    &tgt_target,
                    method_enum,
                    miss_enum,
                    wt_enum,
                    cm_enum,
                    e3u_s,
                    e3v_s,
                    tgt_mask_s,
                )
            })
            .map_err(error_to_py)?;
        let mut out_shape = in_shape[..in_shape.len() - 2].to_vec();
        out_shape.extend_from_slice(&tgt_shape);
        PyTuple::new(
            py,
            [
                into_pyarray_nd(py, uo, &out_shape)?,
                into_pyarray_nd(py, vo, &out_shape)?,
            ],
        )
    } else {
        let ub = borrow_nd_c::<f64>(py, u, "float64")?;
        let vb = borrow_nd_c::<f64>(py, v, "float64")?;
        let in_shape = ub.shape().to_vec();
        let n_outer = check_uv_shapes(&in_shape, vb.shape(), sy, sx)?;
        let b_e3u = borrow_opt_e3(py, e3u, &in_shape, sy, sx, "e3u")?;
        let b_e3v = borrow_opt_e3(py, e3v, &in_shape, sy, sx, "e3v")?;
        let u_s = ub.as_slice();
        let v_s = vb.as_slice();
        let e3u_s = as_e3_slice(&b_e3u, sy, sx);
        let e3v_s = as_e3_slice(&b_e3v, sy, sx);
        let (uo, vo) = py
            .detach(|| {
                rs_regrid_cgrid_vector(
                    u_s,
                    v_s,
                    n_outer,
                    &src_view,
                    &tgt_target,
                    method_enum,
                    miss_enum,
                    wt_enum,
                    cm_enum,
                    e3u_s,
                    e3v_s,
                    tgt_mask_s,
                )
            })
            .map_err(error_to_py)?;
        let mut out_shape = in_shape[..in_shape.len() - 2].to_vec();
        out_shape.extend_from_slice(&tgt_shape);
        PyTuple::new(
            py,
            [
                into_pyarray_nd(py, uo, &out_shape)?,
                into_pyarray_nd(py, vo, &out_shape)?,
            ],
        )
    }
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(cgrid_infer_geometry, m)?)?;
    m.add_function(wrap_pyfunction!(cgrid_divergence, m)?)?;
    m.add_function(wrap_pyfunction!(cgrid_vorticity, m)?)?;
    m.add_function(wrap_pyfunction!(cgrid_to_agrid, m)?)?;
    m.add_function(wrap_pyfunction!(agrid_to_cgrid, m)?)?;
    m.add_function(wrap_pyfunction!(regrid_cgrid_vector, m)?)?;
    Ok(())
}
