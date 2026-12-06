//! PyO3 bindings for Pure-Rust geographic bounding-box area cropping (`MIR area`)
//! and longitude convention shifting (`MIR shift`) across all FullPos grid families.

use fullpos_core::HealpixOrder;
use fullpos_horizontal::area::{
    crop_2d_bbox_batch, crop_indexed_1d_batch, crop_reduced_gaussian_batch, crop_regular_2d_batch,
    materialize_reduced_gaussian_crop_coords, plan_2d_bbox_crop, plan_healpix_crop,
    plan_indexed_1d_crop, plan_reduced_gaussian_crop, plan_reduced_subgrid_crop,
    plan_regular_2d_crop, roll_regular_longitude_batch, shift_reduced_gaussian_longitude_batch,
    wrap_longitudes_into, AreaBox, Bbox2DCropPlan, ZeroAllocFloat,
};
use numpy::ndarray::{ArrayD, IxDyn};
use numpy::{
    Element, IntoPyArray, PyArray1, PyReadonlyArray1, PyReadonlyArrayDyn, PyUntypedArrayMethods,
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

fn borrow_usize_1d(py: Python<'_>, obj: &Bound<'_, PyAny>, label: &str) -> PyResult<Vec<usize>> {
    if let Ok(arr) = obj.extract::<PyReadonlyArray1<'_, i64>>() {
        let mut out = Vec::with_capacity(arr.shape()[0]);
        for (idx, &v) in arr.as_array().iter().enumerate() {
            if v < 0 {
                return Err(PyValueError::new_err(format!(
                    "{label}[{idx}] must be non-negative, got {v}"
                )));
            }
            out.push(v as usize);
        }
        return Ok(out);
    }
    if let Ok(arr) = obj.extract::<PyReadonlyArray1<'_, i32>>() {
        let mut out = Vec::with_capacity(arr.shape()[0]);
        for (idx, &v) in arr.as_array().iter().enumerate() {
            if v < 0 {
                return Err(PyValueError::new_err(format!(
                    "{label}[{idx}] must be non-negative, got {v}"
                )));
            }
            out.push(v as usize);
        }
        return Ok(out);
    }
    let np = py.import("numpy")?;
    let coerced = np.call_method1("ascontiguousarray", (obj, "int64"))?;
    let arr = coerced.extract::<PyReadonlyArray1<'_, i64>>()?;
    let mut out = Vec::with_capacity(arr.shape()[0]);
    for (idx, &v) in arr.as_array().iter().enumerate() {
        if v < 0 {
            return Err(PyValueError::new_err(format!(
                "{label}[{idx}] must be non-negative, got {v}"
            )));
        }
        out.push(v as usize);
    }
    Ok(out)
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

fn into_c_pyarray_nd<'py, T: Element>(
    py: Python<'py>,
    data: Vec<T>,
    shape: &[usize],
) -> PyResult<Bound<'py, PyAny>> {
    let arr = ArrayD::from_shape_vec(IxDyn(shape), data)
        .map_err(|e| PyValueError::new_err(format!("failed to reshape output array: {e}")))?;
    Ok(arr.into_pyarray(py).into_any())
}

fn split_outer_tail_2d(shape: &[usize], nlat: usize, nlon: usize) -> PyResult<(Vec<usize>, usize)> {
    if shape.len() < 2 {
        return Err(PyValueError::new_err(format!(
            "expected at least 2D array ending in ({nlat}, {nlon}), got shape {shape:?}"
        )));
    }
    let nd = shape.len();
    if shape[nd - 2] != nlat || shape[nd - 1] != nlon {
        return Err(PyValueError::new_err(format!(
            "expected trailing horizontal shape ({nlat}, {nlon}), got {shape:?}"
        )));
    }
    let leading = shape[..nd - 2].to_vec();
    let n_outer: usize = leading.iter().copied().product::<usize>();
    Ok((leading, n_outer))
}

fn split_outer_tail_1d(shape: &[usize], npts: usize) -> PyResult<(Vec<usize>, usize)> {
    if shape.is_empty() {
        return Err(PyValueError::new_err(format!(
            "expected at least 1D array ending in ({npts},), got scalar"
        )));
    }
    let nd = shape.len();
    if shape[nd - 1] != npts {
        return Err(PyValueError::new_err(format!(
            "expected trailing horizontal size {npts}, got {shape:?}"
        )));
    }
    let leading = shape[..nd - 1].to_vec();
    let n_outer: usize = leading.iter().copied().product::<usize>();
    Ok((leading, n_outer))
}

fn crop_regular_2d_typed<'py, T: Element + ZeroAllocFloat>(
    py: Python<'py>,
    values: &Bound<'py, PyAny>,
    dtype_name: &str,
    lats: &[f64],
    lons: &[f64],
    area: AreaBox,
    return_coords: bool,
) -> PyResult<Py<PyAny>> {
    let vals_b = borrow_nd_c::<T>(py, values, dtype_name)?;
    let nlat = lats.len();
    let nlon = lons.len();
    let (leading, n_outer) = split_outer_tail_2d(vals_b.shape(), nlat, nlon)?;
    let vals_slice = vals_b.as_slice();

    let (out_vals, plan) = py
        .detach(|| -> fullpos_core::Result<_> {
            let plan = plan_regular_2d_crop(lats, lons, area)?;
            let out_vals = crop_regular_2d_batch(vals_slice, n_outer, nlat, nlon, &plan)?;
            Ok((out_vals, plan))
        })
        .map_err(error_to_py)?;

    let mut out_shape = leading;
    out_shape.push(plan.lat_indices.len());
    out_shape.push(plan.lon_indices.len());
    let arr_py = into_c_pyarray_nd(py, out_vals, &out_shape)?;
    if return_coords {
        let lats_py = PyArray1::from_vec(py, plan.out_lats).into_any();
        let lons_py = PyArray1::from_vec(py, plan.out_lons).into_any();
        Ok(PyTuple::new(py, [arr_py, lats_py, lons_py])?
            .into_any()
            .unbind())
    } else {
        Ok(PyTuple::new(
            py,
            [arr_py, py.None().into_bound(py), py.None().into_bound(py)],
        )?
        .into_any()
        .unbind())
    }
}

#[pyfunction]
#[pyo3(signature = (values, lats, lons, north, west, south, east, return_coords=true))]
#[allow(clippy::too_many_arguments)]
fn crop_regular_2d<'py>(
    py: Python<'py>,
    values: &Bound<'py, PyAny>,
    lats: &Bound<'py, PyAny>,
    lons: &Bound<'py, PyAny>,
    north: f64,
    west: f64,
    south: f64,
    east: f64,
    return_coords: bool,
) -> PyResult<Py<PyAny>> {
    let area = AreaBox::new(north, west, south, east).map_err(error_to_py)?;
    let lats_b = borrow_1d::<f64>(py, lats, "float64")?;
    let lons_b = borrow_1d::<f64>(py, lons, "float64")?;
    if is_f32_array(values) {
        crop_regular_2d_typed::<f32>(
            py,
            values,
            "float32",
            lats_b.as_slice(),
            lons_b.as_slice(),
            area,
            return_coords,
        )
    } else {
        crop_regular_2d_typed::<f64>(
            py,
            values,
            "float64",
            lats_b.as_slice(),
            lons_b.as_slice(),
            area,
            return_coords,
        )
    }
}

fn roll_regular_lon_typed<'py, T: Element + ZeroAllocFloat>(
    py: Python<'py>,
    values: &Bound<'py, PyAny>,
    dtype_name: &str,
    lons: &[f64],
    target_west: f64,
    return_coords: bool,
) -> PyResult<Py<PyAny>> {
    let vals_b = borrow_nd_c::<T>(py, values, dtype_name)?;
    let shape = vals_b.shape().to_vec();
    let nlon = lons.len();
    if shape.len() < 2 || shape[shape.len() - 1] != nlon {
        return Err(PyValueError::new_err(format!(
            "expected >=2D array with trailing lon dimension {nlon}, got shape {shape:?}"
        )));
    }
    let nlat = shape[shape.len() - 2];
    let n_outer: usize = shape[..shape.len() - 2].iter().copied().product::<usize>();
    let vals_slice = vals_b.as_slice();

    let (out_vals, out_lons) = py
        .detach(|| roll_regular_longitude_batch(vals_slice, n_outer, nlat, nlon, lons, target_west))
        .map_err(error_to_py)?;

    let arr_py = into_c_pyarray_nd(py, out_vals, &shape)?;
    if return_coords {
        let lons_py = PyArray1::from_vec(py, out_lons).into_any();
        Ok(PyTuple::new(py, [arr_py, lons_py])?.into_any().unbind())
    } else {
        Ok(PyTuple::new(py, [arr_py, py.None().into_bound(py)])?
            .into_any()
            .unbind())
    }
}

#[pyfunction]
#[pyo3(signature = (values, lons, target_west, return_coords=true))]
fn roll_regular_longitude<'py>(
    py: Python<'py>,
    values: &Bound<'py, PyAny>,
    lons: &Bound<'py, PyAny>,
    target_west: f64,
    return_coords: bool,
) -> PyResult<Py<PyAny>> {
    let lons_b = borrow_1d::<f64>(py, lons, "float64")?;
    if is_f32_array(values) {
        roll_regular_lon_typed::<f32>(
            py,
            values,
            "float32",
            lons_b.as_slice(),
            target_west,
            return_coords,
        )
    } else {
        roll_regular_lon_typed::<f64>(
            py,
            values,
            "float64",
            lons_b.as_slice(),
            target_west,
            return_coords,
        )
    }
}

#[allow(clippy::too_many_arguments)]
fn crop_reduced_gaussian_typed<'py, T: Element + ZeroAllocFloat>(
    py: Python<'py>,
    values: &Bound<'py, PyAny>,
    dtype_name: &str,
    ring_lats: &[f64],
    pl: &[usize],
    ring_first_lons: Option<&[f64]>,
    ring_dlons: Option<&[f64]>,
    area: AreaBox,
    return_coords: bool,
) -> PyResult<Py<PyAny>> {
    let npts_in: usize = pl.iter().sum();
    let vals_b = borrow_nd_c::<T>(py, values, dtype_name)?;
    let (leading, n_outer) = split_outer_tail_1d(vals_b.shape(), npts_in)?;
    let vals_slice = vals_b.as_slice();

    let (out_vals, pl_out, coords_opt) = py
        .detach(|| -> fullpos_core::Result<_> {
            let plan = match (ring_first_lons, ring_dlons) {
                (Some(fl), Some(dl)) => plan_reduced_subgrid_crop(ring_lats, pl, fl, dl, area)?,
                _ => plan_reduced_gaussian_crop(ring_lats, pl, ring_first_lons, area)?,
            };
            let out_vals = crop_reduced_gaussian_batch(vals_slice, n_outer, npts_in, &plan)?;
            let coords_opt = if return_coords {
                Some(materialize_reduced_gaussian_crop_coords(&plan))
            } else {
                None
            };
            Ok((out_vals, plan.pl_out, coords_opt))
        })
        .map_err(error_to_py)?;

    let out_npts: usize = pl_out.iter().sum();
    let mut out_shape = leading;
    out_shape.push(out_npts);
    let arr_py = into_c_pyarray_nd(py, out_vals, &out_shape)?;
    let pl_i64: Vec<i64> = pl_out.into_iter().map(|v| v as i64).collect();
    let pl_py = PyArray1::from_vec(py, pl_i64).into_any();
    if let Some((out_lats, out_lons)) = coords_opt {
        let lats_py = PyArray1::from_vec(py, out_lats).into_any();
        let lons_py = PyArray1::from_vec(py, out_lons).into_any();
        Ok(PyTuple::new(py, [arr_py, pl_py, lats_py, lons_py])?
            .into_any()
            .unbind())
    } else {
        Ok(PyTuple::new(
            py,
            [
                arr_py,
                pl_py,
                py.None().into_bound(py),
                py.None().into_bound(py),
            ],
        )?
        .into_any()
        .unbind())
    }
}

#[pyfunction]
#[pyo3(signature = (values, ring_lats, pl, north, west, south, east, ring_first_lons=None, ring_dlons=None, return_coords=true))]
#[allow(clippy::too_many_arguments)]
fn crop_reduced_gaussian<'py>(
    py: Python<'py>,
    values: &Bound<'py, PyAny>,
    ring_lats: &Bound<'py, PyAny>,
    pl: &Bound<'py, PyAny>,
    north: f64,
    west: f64,
    south: f64,
    east: f64,
    ring_first_lons: Option<&Bound<'py, PyAny>>,
    ring_dlons: Option<&Bound<'py, PyAny>>,
    return_coords: bool,
) -> PyResult<Py<PyAny>> {
    let area = AreaBox::new(north, west, south, east).map_err(error_to_py)?;
    let lats_b = borrow_1d::<f64>(py, ring_lats, "float64")?;
    let pl_vec = borrow_usize_1d(py, pl, "pl")?;
    let fl_b = match ring_first_lons {
        Some(obj) if !obj.is_none() => Some(borrow_1d::<f64>(py, obj, "float64")?),
        _ => None,
    };
    let dl_b = match ring_dlons {
        Some(obj) if !obj.is_none() => Some(borrow_1d::<f64>(py, obj, "float64")?),
        _ => None,
    };
    let fl_slice = fl_b.as_ref().map(|b| b.as_slice());
    let dl_slice = dl_b.as_ref().map(|b| b.as_slice());

    if is_f32_array(values) {
        crop_reduced_gaussian_typed::<f32>(
            py,
            values,
            "float32",
            lats_b.as_slice(),
            &pl_vec,
            fl_slice,
            dl_slice,
            area,
            return_coords,
        )
    } else {
        crop_reduced_gaussian_typed::<f64>(
            py,
            values,
            "float64",
            lats_b.as_slice(),
            &pl_vec,
            fl_slice,
            dl_slice,
            area,
            return_coords,
        )
    }
}

fn shift_reduced_gaussian_typed<'py, T: Element + ZeroAllocFloat>(
    py: Python<'py>,
    values: &Bound<'py, PyAny>,
    dtype_name: &str,
    pl: &[usize],
    ring_first_lons: Option<&[f64]>,
    target_west: f64,
    compute_coords: bool,
) -> PyResult<Py<PyAny>> {
    let npts: usize = pl.iter().sum();
    let vals_b = borrow_nd_c::<T>(py, values, dtype_name)?;
    let shape = vals_b.shape().to_vec();
    let (_, n_outer) = split_outer_tail_1d(&shape, npts)?;
    let vals_slice = vals_b.as_slice();

    let (out_vals, out_lons_opt) = py
        .detach(|| {
            shift_reduced_gaussian_longitude_batch(
                vals_slice,
                n_outer,
                npts,
                pl,
                ring_first_lons,
                target_west,
                compute_coords,
            )
        })
        .map_err(error_to_py)?;

    let arr_py = into_c_pyarray_nd(py, out_vals, &shape)?;
    if let Some(out_lons) = out_lons_opt {
        let lons_py = PyArray1::from_vec(py, out_lons).into_any();
        Ok(PyTuple::new(py, [arr_py, lons_py])?.into_any().unbind())
    } else {
        Ok(PyTuple::new(py, [arr_py, py.None().into_bound(py)])?
            .into_any()
            .unbind())
    }
}

#[pyfunction]
#[pyo3(signature = (values, pl, target_west, ring_first_lons=None, compute_coords=true))]
fn shift_reduced_gaussian_longitude<'py>(
    py: Python<'py>,
    values: &Bound<'py, PyAny>,
    pl: &Bound<'py, PyAny>,
    target_west: f64,
    ring_first_lons: Option<&Bound<'py, PyAny>>,
    compute_coords: bool,
) -> PyResult<Py<PyAny>> {
    let pl_vec = borrow_usize_1d(py, pl, "pl")?;
    let fl_b = match ring_first_lons {
        Some(obj) if !obj.is_none() => Some(borrow_1d::<f64>(py, obj, "float64")?),
        _ => None,
    };
    let fl_slice = fl_b.as_ref().map(|b| b.as_slice());

    if is_f32_array(values) {
        shift_reduced_gaussian_typed::<f32>(
            py,
            values,
            "float32",
            &pl_vec,
            fl_slice,
            target_west,
            compute_coords,
        )
    } else {
        shift_reduced_gaussian_typed::<f64>(
            py,
            values,
            "float64",
            &pl_vec,
            fl_slice,
            target_west,
            compute_coords,
        )
    }
}

#[allow(clippy::too_many_arguments)]
fn crop_healpix_typed<'py, T: Element + ZeroAllocFloat>(
    py: Python<'py>,
    values: &Bound<'py, PyAny>,
    dtype_name: &str,
    nside: usize,
    order: HealpixOrder,
    area: AreaBox,
    return_coords: bool,
) -> PyResult<Py<PyAny>> {
    let npts_in = 12 * nside * nside;
    let vals_b = borrow_nd_c::<T>(py, values, dtype_name)?;
    let (leading, n_outer) = split_outer_tail_1d(vals_b.shape(), npts_in)?;
    let vals_slice = vals_b.as_slice();

    let (out_vals, indices, out_lats, out_lons) = py
        .detach(|| -> fullpos_core::Result<_> {
            let (indices, lats, lons) = plan_healpix_crop(nside, order, area)?;
            let out_vals = crop_indexed_1d_batch(vals_slice, n_outer, npts_in, &indices)?;
            Ok((out_vals, indices, lats, lons))
        })
        .map_err(error_to_py)?;

    let mut out_shape = leading;
    out_shape.push(indices.len());
    let arr_py = into_c_pyarray_nd(py, out_vals, &out_shape)?;
    let idx_i64: Vec<i64> = indices.into_iter().map(|i| i as i64).collect();
    let idx_py = PyArray1::from_vec(py, idx_i64).into_any();
    if return_coords {
        let lats_py = PyArray1::from_vec(py, out_lats).into_any();
        let lons_py = PyArray1::from_vec(py, out_lons).into_any();
        Ok(PyTuple::new(py, [arr_py, lats_py, lons_py, idx_py])?
            .into_any()
            .unbind())
    } else {
        Ok(PyTuple::new(
            py,
            [
                arr_py,
                py.None().into_bound(py),
                py.None().into_bound(py),
                idx_py,
            ],
        )?
        .into_any()
        .unbind())
    }
}

#[pyfunction]
#[pyo3(signature = (values, nside, order, north, west, south, east, return_coords=true))]
#[allow(clippy::too_many_arguments)]
fn crop_healpix<'py>(
    py: Python<'py>,
    values: &Bound<'py, PyAny>,
    nside: usize,
    order: &str,
    north: f64,
    west: f64,
    south: f64,
    east: f64,
    return_coords: bool,
) -> PyResult<Py<PyAny>> {
    let area = AreaBox::new(north, west, south, east).map_err(error_to_py)?;
    let hp_order = HealpixOrder::parse(order).map_err(error_to_py)?;
    if is_f32_array(values) {
        crop_healpix_typed::<f32>(py, values, "float32", nside, hp_order, area, return_coords)
    } else {
        crop_healpix_typed::<f64>(py, values, "float64", nside, hp_order, area, return_coords)
    }
}

fn crop_indexed_1d_typed<'py, T: Element + ZeroAllocFloat>(
    py: Python<'py>,
    values: &Bound<'py, PyAny>,
    dtype_name: &str,
    lats: &[f64],
    lons: &[f64],
    area: AreaBox,
    return_coords: bool,
) -> PyResult<Py<PyAny>> {
    let npts_in = lats.len();
    let vals_b = borrow_nd_c::<T>(py, values, dtype_name)?;
    let (leading, n_outer) = split_outer_tail_1d(vals_b.shape(), npts_in)?;
    let vals_slice = vals_b.as_slice();

    let (out_vals, indices, out_lats, out_lons) = py
        .detach(|| -> fullpos_core::Result<_> {
            let (indices, lats_out, lons_out) = plan_indexed_1d_crop(lats, lons, area)?;
            let out_vals = crop_indexed_1d_batch(vals_slice, n_outer, npts_in, &indices)?;
            Ok((out_vals, indices, lats_out, lons_out))
        })
        .map_err(error_to_py)?;

    let mut out_shape = leading;
    out_shape.push(indices.len());
    let arr_py = into_c_pyarray_nd(py, out_vals, &out_shape)?;
    let idx_i64: Vec<i64> = indices.into_iter().map(|i| i as i64).collect();
    let idx_py = PyArray1::from_vec(py, idx_i64).into_any();
    if return_coords {
        let lats_py = PyArray1::from_vec(py, out_lats).into_any();
        let lons_py = PyArray1::from_vec(py, out_lons).into_any();
        Ok(PyTuple::new(py, [arr_py, lats_py, lons_py, idx_py])?
            .into_any()
            .unbind())
    } else {
        Ok(PyTuple::new(
            py,
            [
                arr_py,
                py.None().into_bound(py),
                py.None().into_bound(py),
                idx_py,
            ],
        )?
        .into_any()
        .unbind())
    }
}

#[pyfunction]
#[pyo3(signature = (values, lats, lons, north, west, south, east, return_coords=true))]
#[allow(clippy::too_many_arguments)]
fn crop_indexed_1d<'py>(
    py: Python<'py>,
    values: &Bound<'py, PyAny>,
    lats: &Bound<'py, PyAny>,
    lons: &Bound<'py, PyAny>,
    north: f64,
    west: f64,
    south: f64,
    east: f64,
    return_coords: bool,
) -> PyResult<Py<PyAny>> {
    let area = AreaBox::new(north, west, south, east).map_err(error_to_py)?;
    let lats_b = borrow_1d::<f64>(py, lats, "float64")?;
    let lons_b = borrow_1d::<f64>(py, lons, "float64")?;
    if is_f32_array(values) {
        crop_indexed_1d_typed::<f32>(
            py,
            values,
            "float32",
            lats_b.as_slice(),
            lons_b.as_slice(),
            area,
            return_coords,
        )
    } else {
        crop_indexed_1d_typed::<f64>(
            py,
            values,
            "float64",
            lats_b.as_slice(),
            lons_b.as_slice(),
            area,
            return_coords,
        )
    }
}

fn gather_indexed_1d_typed<'py, T: Element + ZeroAllocFloat>(
    py: Python<'py>,
    values: &Bound<'py, PyAny>,
    dtype_name: &str,
    npts_in: usize,
    indices: &[usize],
) -> PyResult<Bound<'py, PyAny>> {
    let vals_b = borrow_nd_c::<T>(py, values, dtype_name)?;
    let (leading, n_outer) = split_outer_tail_1d(vals_b.shape(), npts_in)?;
    let vals_slice = vals_b.as_slice();
    let out_vals = py
        .detach(|| crop_indexed_1d_batch(vals_slice, n_outer, npts_in, indices))
        .map_err(error_to_py)?;
    let mut out_shape = leading;
    out_shape.push(indices.len());
    into_c_pyarray_nd(py, out_vals, &out_shape)
}

#[pyfunction]
fn gather_indexed_1d<'py>(
    py: Python<'py>,
    values: &Bound<'py, PyAny>,
    npts_in: usize,
    indices: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let idx_vec = borrow_usize_1d(py, indices, "indices")?;
    if is_f32_array(values) {
        gather_indexed_1d_typed::<f32>(py, values, "float32", npts_in, &idx_vec)
    } else {
        gather_indexed_1d_typed::<f64>(py, values, "float64", npts_in, &idx_vec)
    }
}

#[allow(clippy::too_many_arguments)]
fn crop_2d_bbox_typed<'py, T: Element + ZeroAllocFloat>(
    py: Python<'py>,
    values: &Bound<'py, PyAny>,
    dtype_name: &str,
    lats_2d: &[f64],
    lons_2d: &[f64],
    ny: usize,
    nx: usize,
    area: AreaBox,
    periodic_x: bool,
    mask_outside: bool,
    return_coords: bool,
) -> PyResult<Py<PyAny>> {
    let vals_b = borrow_nd_c::<T>(py, values, dtype_name)?;
    let (leading, n_outer) = split_outer_tail_2d(vals_b.shape(), ny, nx)?;
    let vals_slice = vals_b.as_slice();

    let (out_vals, plan, out_lats_opt, out_lons_opt) = py
        .detach(|| -> fullpos_core::Result<_> {
            let plan = plan_2d_bbox_crop(lats_2d, lons_2d, ny, nx, area, periodic_x)?;
            let out_vals = crop_2d_bbox_batch(vals_slice, n_outer, ny, nx, &plan, mask_outside)?;
            let (lats_opt, lons_opt) = if return_coords {
                (
                    Some(crop_2d_bbox_batch(lats_2d, 1, ny, nx, &plan, false)?),
                    Some(crop_2d_bbox_batch(lons_2d, 1, ny, nx, &plan, false)?),
                )
            } else {
                (None, None)
            };
            Ok((out_vals, plan, lats_opt, lons_opt))
        })
        .map_err(error_to_py)?;

    let mut out_shape = leading;
    out_shape.push(plan.out_ny);
    out_shape.push(plan.out_nx);
    let arr_py = into_c_pyarray_nd(py, out_vals, &out_shape)?;

    let col_runs_py: Vec<(usize, usize)> = plan.col_runs;
    let runs_py = col_runs_py.into_pyobject(py)?;
    let mask_py = if mask_outside || return_coords {
        PyArray1::from_vec(py, plan.inside_mask).into_any()
    } else {
        py.None().into_bound(py)
    };
    let lats_py = match out_lats_opt {
        Some(v) => into_c_pyarray_nd(py, v, &[plan.out_ny, plan.out_nx])?,
        None => py.None().into_bound(py),
    };
    let lons_py = match out_lons_opt {
        Some(v) => into_c_pyarray_nd(py, v, &[plan.out_ny, plan.out_nx])?,
        None => py.None().into_bound(py),
    };
    Ok(PyTuple::new(
        py,
        [
            arr_py,
            plan.row_start.into_pyobject(py)?.into_any(),
            plan.row_end.into_pyobject(py)?.into_any(),
            runs_py.into_any(),
            lats_py,
            lons_py,
            mask_py,
        ],
    )?
    .into_any()
    .unbind())
}

#[pyfunction]
#[pyo3(signature = (values, lats_2d, lons_2d, north, west, south, east, periodic_x=false, mask_outside=false, return_coords=true))]
#[allow(clippy::too_many_arguments)]
fn crop_2d_bbox<'py>(
    py: Python<'py>,
    values: &Bound<'py, PyAny>,
    lats_2d: &Bound<'py, PyAny>,
    lons_2d: &Bound<'py, PyAny>,
    north: f64,
    west: f64,
    south: f64,
    east: f64,
    periodic_x: bool,
    mask_outside: bool,
    return_coords: bool,
) -> PyResult<Py<PyAny>> {
    let area = AreaBox::new(north, west, south, east).map_err(error_to_py)?;
    let lats_b = borrow_nd_c::<f64>(py, lats_2d, "float64")?;
    let lons_b = borrow_nd_c::<f64>(py, lons_2d, "float64")?;
    let lshape = lats_b.shape();
    if lshape.len() != 2 || lons_b.shape() != lshape {
        return Err(PyValueError::new_err(format!(
            "lats_2d and lons_2d must have matching 2D shape, got {:?} and {:?}",
            lshape,
            lons_b.shape()
        )));
    }
    let (ny, nx) = (lshape[0], lshape[1]);
    if is_f32_array(values) {
        crop_2d_bbox_typed::<f32>(
            py,
            values,
            "float32",
            lats_b.as_slice(),
            lons_b.as_slice(),
            ny,
            nx,
            area,
            periodic_x,
            mask_outside,
            return_coords,
        )
    } else {
        crop_2d_bbox_typed::<f64>(
            py,
            values,
            "float64",
            lats_b.as_slice(),
            lons_b.as_slice(),
            ny,
            nx,
            area,
            periodic_x,
            mask_outside,
            return_coords,
        )
    }
}

fn gather_2d_bbox_typed<'py, T: Element + ZeroAllocFloat>(
    py: Python<'py>,
    values: &Bound<'py, PyAny>,
    dtype_name: &str,
    ny: usize,
    nx: usize,
    plan: &Bbox2DCropPlan,
    mask_outside: bool,
) -> PyResult<Bound<'py, PyAny>> {
    let vals_b = borrow_nd_c::<T>(py, values, dtype_name)?;
    let (leading, n_outer) = split_outer_tail_2d(vals_b.shape(), ny, nx)?;
    let vals_slice = vals_b.as_slice();
    let out_vals = py
        .detach(|| crop_2d_bbox_batch(vals_slice, n_outer, ny, nx, plan, mask_outside))
        .map_err(error_to_py)?;
    let mut out_shape = leading;
    out_shape.push(plan.out_ny);
    out_shape.push(plan.out_nx);
    into_c_pyarray_nd(py, out_vals, &out_shape)
}

#[pyfunction]
#[pyo3(signature = (values, ny, nx, row_start, row_end, col_runs, inside_mask=None, mask_outside=false))]
#[allow(clippy::too_many_arguments)]
fn gather_2d_bbox<'py>(
    py: Python<'py>,
    values: &Bound<'py, PyAny>,
    ny: usize,
    nx: usize,
    row_start: usize,
    row_end: usize,
    col_runs: Vec<(usize, usize)>,
    inside_mask: Option<&Bound<'py, PyAny>>,
    mask_outside: bool,
) -> PyResult<Bound<'py, PyAny>> {
    let out_ny = row_end.saturating_sub(row_start);
    let out_nx: usize = col_runs.iter().map(|&(_, c)| c).sum();
    let mask_vec = if let Some(m_obj) = inside_mask.filter(|o| !o.is_none()) {
        let arr = m_obj.extract::<PyReadonlyArray1<'py, bool>>()?;
        arr.as_array().iter().copied().collect()
    } else {
        vec![true; out_ny * out_nx]
    };
    let plan = Bbox2DCropPlan {
        row_start,
        row_end,
        col_runs,
        out_ny,
        out_nx,
        inside_mask: mask_vec,
    };
    if is_f32_array(values) {
        gather_2d_bbox_typed::<f32>(py, values, "float32", ny, nx, &plan, mask_outside)
    } else {
        gather_2d_bbox_typed::<f64>(py, values, "float64", ny, nx, &plan, mask_outside)
    }
}

#[pyfunction]
fn wrap_longitudes<'py>(
    py: Python<'py>,
    lons: &Bound<'py, PyAny>,
    target_west: f64,
) -> PyResult<Bound<'py, PyAny>> {
    let lons_b = borrow_nd_c::<f64>(py, lons, "float64")?;
    let shape = lons_b.shape().to_vec();
    let slice = lons_b.as_slice();
    let out = py
        .detach(|| wrap_longitudes_into(slice, target_west))
        .map_err(error_to_py)?;
    into_c_pyarray_nd(py, out, &shape)
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(crop_regular_2d, m)?)?;
    m.add_function(wrap_pyfunction!(roll_regular_longitude, m)?)?;
    m.add_function(wrap_pyfunction!(crop_reduced_gaussian, m)?)?;
    m.add_function(wrap_pyfunction!(shift_reduced_gaussian_longitude, m)?)?;
    m.add_function(wrap_pyfunction!(crop_healpix, m)?)?;
    m.add_function(wrap_pyfunction!(crop_indexed_1d, m)?)?;
    m.add_function(wrap_pyfunction!(gather_indexed_1d, m)?)?;
    m.add_function(wrap_pyfunction!(crop_2d_bbox, m)?)?;
    m.add_function(wrap_pyfunction!(gather_2d_bbox, m)?)?;
    m.add_function(wrap_pyfunction!(wrap_longitudes, m)?)?;
    Ok(())
}
