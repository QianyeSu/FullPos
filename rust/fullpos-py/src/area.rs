//! PyO3 bindings for Pure-Rust geographic bounding-box area cropping (`MIR area`)
//! and longitude convention shifting (`MIR shift`) across all FullPos grid families.

use fullpos_core::HealpixOrder;
use fullpos_horizontal::area::{
    checked_col_runs_width, materialize_reduced_gaussian_crop_coords, plan_2d_bbox_crop,
    plan_healpix_crop, plan_indexed_1d_crop, plan_reduced_gaussian_crop, plan_reduced_subgrid_crop,
    plan_regular_2d_crop, wrap_longitudes_into, AreaBox, Bbox2DCropPlan, ReducedGaussianCropPlan,
    Regular2DCropPlan, ZeroAllocFloat,
};
use fullpos_horizontal::{
    crop_2d_bbox_batch_f32, crop_2d_bbox_batch_f64, crop_indexed_1d_batch_f32,
    crop_indexed_1d_batch_f64, crop_reduced_gaussian_batch_f32, crop_reduced_gaussian_batch_f64,
    crop_regular_2d_batch_f32, crop_regular_2d_batch_f64, roll_regular_longitude_batch_f32,
    roll_regular_longitude_batch_f64, shift_reduced_gaussian_longitude_batch_f32,
    shift_reduced_gaussian_longitude_batch_f64,
};
use numpy::{PyArray1, PyArrayMethods, PyReadonlyArray1, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyTuple;

use crate::ffi::{
    borrow_1d, borrow_nd_c, borrow_nonneg_usize_1d, dispatch_f32_f64, extract_opt_1d_f64,
    into_pyarray1, into_pyarray_dyn, is_f32_array, split_outer_tail_2d, value_err, FfiFloat,
};
use crate::{detach_scoped, error_to_py};

trait AreaDispatch: FfiFloat + ZeroAllocFloat {
    fn crop_regular_2d(
        v: &[Self],
        n: usize,
        ny: usize,
        nx: usize,
        p: &Regular2DCropPlan,
    ) -> fullpos_core::Result<Vec<Self>>;
    fn roll_regular_lon(
        v: &[Self],
        n: usize,
        ny: usize,
        nx: usize,
        lons: &[f64],
        w: f64,
    ) -> fullpos_core::Result<(Vec<Self>, Vec<f64>)>;
    fn crop_reduced_gaussian(
        v: &[Self],
        n: usize,
        npts: usize,
        p: &ReducedGaussianCropPlan,
    ) -> fullpos_core::Result<Vec<Self>>;
    fn shift_reduced_lon(
        v: &[Self],
        n: usize,
        npts: usize,
        pl: &[usize],
        fl: Option<&[f64]>,
        w: f64,
        cc: bool,
    ) -> fullpos_core::Result<(Vec<Self>, Option<Vec<f64>>)>;
    fn crop_indexed_1d(
        v: &[Self],
        n: usize,
        npts: usize,
        idx: &[usize],
    ) -> fullpos_core::Result<Vec<Self>>;
    fn crop_2d_bbox(
        v: &[Self],
        n: usize,
        ny: usize,
        nx: usize,
        p: &Bbox2DCropPlan,
        m: bool,
    ) -> fullpos_core::Result<Vec<Self>>;
}

macro_rules! impl_area_dispatch {
    ($T:ty, $cr:ident, $rr:ident, $cg:ident, $sg:ident, $ci:ident, $cb:ident) => {
        impl AreaDispatch for $T {
            fn crop_regular_2d(
                v: &[$T],
                n: usize,
                ny: usize,
                nx: usize,
                p: &Regular2DCropPlan,
            ) -> fullpos_core::Result<Vec<$T>> {
                $cr(v, n, ny, nx, p)
            }
            fn roll_regular_lon(
                v: &[$T],
                n: usize,
                ny: usize,
                nx: usize,
                lons: &[f64],
                w: f64,
            ) -> fullpos_core::Result<(Vec<$T>, Vec<f64>)> {
                $rr(v, n, ny, nx, lons, w)
            }
            fn crop_reduced_gaussian(
                v: &[$T],
                n: usize,
                npts: usize,
                p: &ReducedGaussianCropPlan,
            ) -> fullpos_core::Result<Vec<$T>> {
                $cg(v, n, npts, p)
            }
            fn shift_reduced_lon(
                v: &[$T],
                n: usize,
                npts: usize,
                pl: &[usize],
                fl: Option<&[f64]>,
                w: f64,
                cc: bool,
            ) -> fullpos_core::Result<(Vec<$T>, Option<Vec<f64>>)> {
                $sg(v, n, npts, pl, fl, w, cc)
            }
            fn crop_indexed_1d(
                v: &[$T],
                n: usize,
                npts: usize,
                idx: &[usize],
            ) -> fullpos_core::Result<Vec<$T>> {
                $ci(v, n, npts, idx)
            }
            fn crop_2d_bbox(
                v: &[$T],
                n: usize,
                ny: usize,
                nx: usize,
                p: &Bbox2DCropPlan,
                m: bool,
            ) -> fullpos_core::Result<Vec<$T>> {
                $cb(v, n, ny, nx, p, m)
            }
        }
    };
}

impl_area_dispatch!(
    f32,
    crop_regular_2d_batch_f32,
    roll_regular_longitude_batch_f32,
    crop_reduced_gaussian_batch_f32,
    shift_reduced_gaussian_longitude_batch_f32,
    crop_indexed_1d_batch_f32,
    crop_2d_bbox_batch_f32
);
impl_area_dispatch!(
    f64,
    crop_regular_2d_batch_f64,
    roll_regular_longitude_batch_f64,
    crop_reduced_gaussian_batch_f64,
    shift_reduced_gaussian_longitude_batch_f64,
    crop_indexed_1d_batch_f64,
    crop_2d_bbox_batch_f64
);

fn split_outer_tail_1d(shape: &[usize], npts: usize) -> PyResult<(Vec<usize>, usize)> {
    if shape.is_empty() {
        return Err(value_err(format!(
            "expected at least 1D array ending in ({npts},), got scalar"
        )));
    }
    let nd = shape.len();
    if shape[nd - 1] != npts {
        return Err(value_err(format!(
            "expected trailing horizontal size {npts}, got {shape:?}"
        )));
    }
    let leading = shape[..nd - 1].to_vec();
    let n_outer: usize = leading.iter().copied().product::<usize>();
    Ok((leading, n_outer))
}

fn run_tail_1d<'py, T: FfiFloat + ZeroAllocFloat, R: Send>(
    py: Python<'py>,
    values: &Bound<'py, PyAny>,
    npts_in: usize,
    op: impl FnOnce(&[T], usize) -> fullpos_core::Result<(Vec<T>, usize, R)> + Send,
) -> PyResult<(Bound<'py, PyAny>, R)> {
    let vals_b = borrow_nd_c::<T>(py, values, "values", T::DTYPE_NAME)?;
    let (leading, n_outer) = split_outer_tail_1d(vals_b.shape(), npts_in)?;
    let vals_slice = vals_b.as_slice();
    let (out_vals, out_npts, extra) =
        detach_scoped(py, || op(vals_slice, n_outer)).map_err(error_to_py)?;
    let mut out_shape = leading;
    out_shape.push(out_npts);
    let arr_py = into_pyarray_dyn(py, out_vals, &out_shape)?;
    Ok((arr_py, extra))
}

fn run_tail_2d<'py, T: FfiFloat + ZeroAllocFloat, R: Send>(
    py: Python<'py>,
    values: &Bound<'py, PyAny>,
    ny: usize,
    nx: usize,
    op: impl FnOnce(&[T], usize) -> fullpos_core::Result<(Vec<T>, usize, usize, R)> + Send,
) -> PyResult<(Bound<'py, PyAny>, R)> {
    let vals_b = borrow_nd_c::<T>(py, values, "values", T::DTYPE_NAME)?;
    let (leading, n_outer) = split_outer_tail_2d(vals_b.shape(), ny, nx)?;
    let vals_slice = vals_b.as_slice();
    let (out_vals, out_ny, out_nx, extra) =
        detach_scoped(py, || op(vals_slice, n_outer)).map_err(error_to_py)?;
    let mut out_shape = leading;
    out_shape.push(out_ny);
    out_shape.push(out_nx);
    let arr_py = into_pyarray_dyn(py, out_vals, &out_shape)?;
    Ok((arr_py, extra))
}

fn pack_crop_result<'py>(
    py: Python<'py>,
    arr_py: Bound<'py, PyAny>,
    coords: Option<(Vec<f64>, Vec<f64>)>,
    pl_out: Option<Vec<usize>>,
    indices: Option<Vec<usize>>,
) -> PyResult<Py<PyAny>> {
    let (lats_py, lons_py) = match coords {
        Some((lats, lons)) => (into_pyarray1(py, lats), into_pyarray1(py, lons)),
        None => (py.None().into_bound(py), py.None().into_bound(py)),
    };
    let tuple = match (pl_out, indices) {
        (Some(pl), None) => {
            let pl_i64: Vec<i64> = pl.into_iter().map(|v| v as i64).collect();
            PyTuple::new(py, [arr_py, into_pyarray1(py, pl_i64), lats_py, lons_py])?
        }
        (None, Some(idx)) => {
            let idx_i64: Vec<i64> = idx.into_iter().map(|i| i as i64).collect();
            PyTuple::new(py, [arr_py, lats_py, lons_py, into_pyarray1(py, idx_i64)])?
        }
        (None, None) => PyTuple::new(py, [arr_py, lats_py, lons_py])?,
        (Some(_), Some(_)) => unreachable!("crop result cannot carry both pl_out and indices"),
    };
    Ok(tuple.into_any().unbind())
}

fn pack_shift_result<'py>(
    py: Python<'py>,
    arr_py: Bound<'py, PyAny>,
    out_lons: Option<Vec<f64>>,
) -> PyResult<Py<PyAny>> {
    let lons_py = match out_lons {
        Some(v) => into_pyarray1(py, v),
        None => py.None().into_bound(py),
    };
    Ok(PyTuple::new(py, [arr_py, lons_py])?.into_any().unbind())
}

fn crop_regular_2d_typed<'py, T: AreaDispatch>(
    py: Python<'py>,
    values: &Bound<'py, PyAny>,
    lats: &[f64],
    lons: &[f64],
    area: AreaBox,
    return_coords: bool,
) -> PyResult<Py<PyAny>> {
    let (nlat, nlon) = (lats.len(), lons.len());
    let (arr_py, coords) = run_tail_2d::<T, _>(py, values, nlat, nlon, |vals_slice, n_outer| {
        let plan = plan_regular_2d_crop(lats, lons, area)?;
        let out_vals = T::crop_regular_2d(vals_slice, n_outer, nlat, nlon, &plan)?;
        let coords = return_coords.then_some((plan.out_lats, plan.out_lons));
        Ok((
            out_vals,
            plan.lat_indices.len(),
            plan.lon_indices.len(),
            coords,
        ))
    })?;
    pack_crop_result(py, arr_py, coords, None, None)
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
    let lats_b = borrow_1d::<f64>(py, lats, "lats", "float64")?;
    let lons_b = borrow_1d::<f64>(py, lons, "lons", "float64")?;
    dispatch_f32_f64!(
        is_f32_array(py, values),
        crop_regular_2d_typed,
        (
            py,
            values,
            lats_b.as_slice(),
            lons_b.as_slice(),
            area,
            return_coords,
        )
    )
}

fn roll_regular_lon_typed<'py, T: AreaDispatch>(
    py: Python<'py>,
    values: &Bound<'py, PyAny>,
    lons: &[f64],
    target_west: f64,
    return_coords: bool,
) -> PyResult<Py<PyAny>> {
    let vals_b = borrow_nd_c::<T>(py, values, "values", T::DTYPE_NAME)?;
    let shape = vals_b.shape().to_vec();
    let nlon = lons.len();
    if shape.len() < 2 || shape[shape.len() - 1] != nlon {
        return Err(value_err(format!(
            "expected >=2D array with trailing lon dimension {nlon}, got shape {shape:?}"
        )));
    }
    let nlat = shape[shape.len() - 2];
    let n_outer: usize = shape[..shape.len() - 2].iter().copied().product::<usize>();
    let vals_slice = vals_b.as_slice();

    let (out_vals, out_lons) = detach_scoped(py, || {
        T::roll_regular_lon(vals_slice, n_outer, nlat, nlon, lons, target_west)
    })
    .map_err(error_to_py)?;

    let arr_py = into_pyarray_dyn(py, out_vals, &shape)?;
    pack_shift_result(py, arr_py, return_coords.then_some(out_lons))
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
    let lons_b = borrow_1d::<f64>(py, lons, "lons", "float64")?;
    dispatch_f32_f64!(
        is_f32_array(py, values),
        roll_regular_lon_typed,
        (py, values, lons_b.as_slice(), target_west, return_coords)
    )
}

#[allow(clippy::too_many_arguments)]
fn crop_reduced_gaussian_typed<'py, T: AreaDispatch>(
    py: Python<'py>,
    values: &Bound<'py, PyAny>,
    ring_lats: &[f64],
    pl: &[usize],
    ring_first_lons: Option<&[f64]>,
    ring_dlons: Option<&[f64]>,
    area: AreaBox,
    return_coords: bool,
) -> PyResult<Py<PyAny>> {
    let npts_in: usize = pl.iter().sum();
    let (arr_py, (pl_out, coords_opt)) =
        run_tail_1d::<T, _>(py, values, npts_in, |vals_slice, n_outer| {
            let plan = match (ring_first_lons, ring_dlons) {
                (Some(fl), Some(dl)) => plan_reduced_subgrid_crop(ring_lats, pl, fl, dl, area)?,
                (None, Some(dl)) => {
                    let zero_fl = vec![0.0_f64; ring_lats.len()];
                    plan_reduced_subgrid_crop(ring_lats, pl, &zero_fl, dl, area)?
                }
                (_, None) => plan_reduced_gaussian_crop(ring_lats, pl, ring_first_lons, area)?,
            };
            let out_vals = T::crop_reduced_gaussian(vals_slice, n_outer, npts_in, &plan)?;
            let coords_opt = return_coords.then(|| materialize_reduced_gaussian_crop_coords(&plan));
            let out_npts: usize = plan.pl_out.iter().sum();
            Ok((out_vals, out_npts, (plan.pl_out, coords_opt)))
        })?;
    pack_crop_result(py, arr_py, coords_opt, Some(pl_out), None)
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
    let lats_b = borrow_1d::<f64>(py, ring_lats, "ring_lats", "float64")?;
    let pl_vec = borrow_nonneg_usize_1d(py, pl, "pl", true)?;
    let fl_b = extract_opt_1d_f64(py, ring_first_lons, "ring_first_lons")?;
    let dl_b = extract_opt_1d_f64(py, ring_dlons, "ring_dlons")?;
    dispatch_f32_f64!(
        is_f32_array(py, values),
        crop_reduced_gaussian_typed,
        (
            py,
            values,
            lats_b.as_slice(),
            &pl_vec,
            fl_b.as_ref().map(|b| b.as_slice()),
            dl_b.as_ref().map(|b| b.as_slice()),
            area,
            return_coords,
        )
    )
}

fn shift_reduced_gaussian_typed<'py, T: AreaDispatch>(
    py: Python<'py>,
    values: &Bound<'py, PyAny>,
    pl: &[usize],
    ring_first_lons: Option<&[f64]>,
    target_west: f64,
    compute_coords: bool,
) -> PyResult<Py<PyAny>> {
    let npts: usize = pl.iter().sum();
    let (arr_py, out_lons_opt) = run_tail_1d::<T, _>(py, values, npts, |vals_slice, n_outer| {
        let (out_vals, out_lons_opt) = T::shift_reduced_lon(
            vals_slice,
            n_outer,
            npts,
            pl,
            ring_first_lons,
            target_west,
            compute_coords,
        )?;
        Ok((out_vals, npts, out_lons_opt))
    })?;
    pack_shift_result(py, arr_py, out_lons_opt)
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
    let pl_vec = borrow_nonneg_usize_1d(py, pl, "pl", true)?;
    let fl_b = extract_opt_1d_f64(py, ring_first_lons, "ring_first_lons")?;
    dispatch_f32_f64!(
        is_f32_array(py, values),
        shift_reduced_gaussian_typed,
        (
            py,
            values,
            &pl_vec,
            fl_b.as_ref().map(|b| b.as_slice()),
            target_west,
            compute_coords,
        )
    )
}

fn run_indexed_crop_1d_typed<'py, T: AreaDispatch>(
    py: Python<'py>,
    values: &Bound<'py, PyAny>,
    npts_in: usize,
    return_coords: bool,
    plan_fn: impl FnOnce() -> fullpos_core::Result<(Vec<usize>, Vec<f64>, Vec<f64>)> + Send,
) -> PyResult<Py<PyAny>> {
    let (arr_py, (indices, coords)) =
        run_tail_1d::<T, _>(py, values, npts_in, |vals_slice, n_outer| {
            let (indices, out_lats, out_lons) = plan_fn()?;
            let out_vals = T::crop_indexed_1d(vals_slice, n_outer, npts_in, &indices)?;
            let out_npts = indices.len();
            let coords = return_coords.then_some((out_lats, out_lons));
            Ok((out_vals, out_npts, (indices, coords)))
        })?;
    pack_crop_result(py, arr_py, coords, None, Some(indices))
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
    dispatch_f32_f64!(is_f32_array(py, values), |T| {
        run_indexed_crop_1d_typed::<T>(py, values, 12 * nside * nside, return_coords, || {
            plan_healpix_crop(nside, hp_order, area)
        })
    })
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
    let lats_b = borrow_1d::<f64>(py, lats, "lats", "float64")?;
    let lons_b = borrow_1d::<f64>(py, lons, "lons", "float64")?;
    let (lats_s, lons_s) = (lats_b.as_slice(), lons_b.as_slice());
    dispatch_f32_f64!(is_f32_array(py, values), |T| {
        run_indexed_crop_1d_typed::<T>(py, values, lats_s.len(), return_coords, || {
            plan_indexed_1d_crop(lats_s, lons_s, area)
        })
    })
}

#[pyfunction]
fn gather_indexed_1d<'py>(
    py: Python<'py>,
    values: &Bound<'py, PyAny>,
    npts_in: usize,
    indices: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let idx_vec = borrow_nonneg_usize_1d(py, indices, "indices", true)?;
    dispatch_f32_f64!(is_f32_array(py, values), |T| {
        run_tail_1d::<T, _>(py, values, npts_in, |vals_slice, n_outer| {
            let out_vals =
                <T as AreaDispatch>::crop_indexed_1d(vals_slice, n_outer, npts_in, &idx_vec)?;
            Ok((out_vals, idx_vec.len(), ()))
        })
        .map(|(arr_py, ())| arr_py)
    })
}

#[allow(clippy::too_many_arguments)]
fn crop_2d_bbox_typed<'py, T: AreaDispatch>(
    py: Python<'py>,
    values: &Bound<'py, PyAny>,
    lats_2d: &[f64],
    lons_2d: &[f64],
    ny: usize,
    nx: usize,
    area: AreaBox,
    periodic_x: bool,
    mask_outside: bool,
    return_coords: bool,
) -> PyResult<Py<PyAny>> {
    let (arr_py, (plan, out_lats_opt, out_lons_opt)) =
        run_tail_2d::<T, _>(py, values, ny, nx, |vals_slice, n_outer| {
            let plan = plan_2d_bbox_crop(lats_2d, lons_2d, ny, nx, area, periodic_x)?;
            let out_vals = T::crop_2d_bbox(vals_slice, n_outer, ny, nx, &plan, mask_outside)?;
            let (lats_opt, lons_opt) = if return_coords {
                (
                    Some(crop_2d_bbox_batch_f64(lats_2d, 1, ny, nx, &plan, false)?),
                    Some(crop_2d_bbox_batch_f64(lons_2d, 1, ny, nx, &plan, false)?),
                )
            } else {
                (None, None)
            };
            let (out_ny, out_nx) = (plan.out_ny, plan.out_nx);
            Ok((out_vals, out_ny, out_nx, (plan, lats_opt, lons_opt)))
        })?;

    let runs_py = plan.col_runs.into_pyobject(py)?;
    let mask_py = if mask_outside || return_coords {
        PyArray1::from_vec(py, plan.inside_mask).into_any()
    } else {
        py.None().into_bound(py)
    };
    let opt_coord = |v: Option<Vec<f64>>| -> PyResult<Bound<'py, PyAny>> {
        match v {
            Some(buf) => into_pyarray_dyn(py, buf, &[plan.out_ny, plan.out_nx]),
            None => Ok(py.None().into_bound(py)),
        }
    };
    Ok(PyTuple::new(
        py,
        [
            arr_py,
            plan.row_start.into_pyobject(py)?.into_any(),
            plan.row_end.into_pyobject(py)?.into_any(),
            runs_py.into_any(),
            opt_coord(out_lats_opt)?,
            opt_coord(out_lons_opt)?,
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
    let lats_b = borrow_nd_c::<f64>(py, lats_2d, "lats_2d", "float64")?;
    let lons_b = borrow_nd_c::<f64>(py, lons_2d, "lons_2d", "float64")?;
    let lshape = lats_b.shape();
    if lshape.len() != 2 || lons_b.shape() != lshape {
        return Err(PyValueError::new_err(format!(
            "lats_2d and lons_2d must have matching 2D shape, got {:?} and {:?}",
            lshape,
            lons_b.shape()
        )));
    }
    let (ny, nx) = (lshape[0], lshape[1]);
    dispatch_f32_f64!(
        is_f32_array(py, values),
        crop_2d_bbox_typed,
        (
            py,
            values,
            lats_b.as_slice(),
            lons_b.as_slice(),
            ny,
            nx,
            area,
            periodic_x,
            mask_outside,
            return_coords,
        )
    )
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
    if row_start > row_end || row_end > ny {
        return Err(PyValueError::new_err(format!(
            "gather_2d_bbox invalid row range [{row_start}, {row_end}) for ny={ny}"
        )));
    }
    let out_ny = row_end - row_start;
    let out_nx = checked_col_runs_width(&col_runs, nx, "gather_2d_bbox").map_err(error_to_py)?;
    let out_frame_len = out_ny
        .checked_mul(out_nx)
        .ok_or_else(|| PyValueError::new_err("gather_2d_bbox output frame size overflows usize"))?;
    let mut effective_mask_outside = false;
    let mask_vec = if let Some(m_obj) = inside_mask.filter(|o| !o.is_none()) {
        let arr = m_obj.extract::<PyReadonlyArray1<'py, bool>>()?;
        if mask_outside {
            let mask_len = arr.shape()[0];
            if mask_len != out_frame_len {
                return Err(PyValueError::new_err(format!(
                    "gather_2d_bbox inside_mask length {mask_len} does not match out_ny * out_nx ({out_frame_len})"
                )));
            }
            effective_mask_outside = true;
            if crate::ffi::can_borrow_contiguous::<bool>(arr.as_untyped(), arr.is_c_contiguous()) {
                if let Ok(sl) = arr.as_slice() {
                    sl.to_vec()
                } else {
                    crate::ffi::copy_1d_c(py, &arr)
                }
            } else {
                crate::ffi::copy_1d_c(py, &arr)
            }
        } else {
            Vec::new()
        }
    } else {
        Vec::new()
    };
    let plan = Bbox2DCropPlan {
        row_start,
        row_end,
        col_runs,
        out_ny,
        out_nx,
        inside_mask: mask_vec,
    };
    dispatch_f32_f64!(is_f32_array(py, values), |T| {
        run_tail_2d::<T, _>(py, values, ny, nx, |vals_slice, n_outer| {
            let out_vals = <T as AreaDispatch>::crop_2d_bbox(
                vals_slice,
                n_outer,
                ny,
                nx,
                &plan,
                effective_mask_outside,
            )?;
            Ok((out_vals, plan.out_ny, plan.out_nx, ()))
        })
        .map(|(arr_py, ())| arr_py)
    })
}

#[pyfunction]
fn wrap_longitudes<'py>(
    py: Python<'py>,
    lons: &Bound<'py, PyAny>,
    target_west: f64,
) -> PyResult<Bound<'py, PyAny>> {
    let lons_b = borrow_nd_c::<f64>(py, lons, "lons", "float64")?;
    let shape = lons_b.shape().to_vec();
    let slice = lons_b.as_slice();
    let out =
        detach_scoped(py, || wrap_longitudes_into(slice, target_west)).map_err(error_to_py)?;
    into_pyarray_dyn(py, out, &shape)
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
