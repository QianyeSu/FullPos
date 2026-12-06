//! PyO3 bindings for Pure-Rust OpenIFS/ARPEGE full tilted & stretched Schmidt
//! conformal spherical harmonic transforms (`RSTRET` / `RLOCEN` / `RMUCEN`).

use fullpos_core::{nspec2_for_truncation, FullposError, FullposFloat, GaussianGridSpec};
use fullpos_spectral::{
    geographic_to_schmidt, schmidt_grid_coordinates, schmidt_map_factor_at_mu_comp,
    schmidt_map_factor_geo, schmidt_map_factor_per_lat, schmidt_rotate_winds_grid_into,
    schmidt_rotate_winds_into, schmidt_spectral_fit_into, schmidt_spectral_regrid_into,
    schmidt_spectral_regrid_vector_into, schmidt_spectral_synthesis_into, schmidt_to_geographic,
    stretched_map_factor_grid, sugaw, SchmidtParams, WindFrame,
};
use numpy::{
    dtype, Element, IntoPyArray, PyArray1, PyArrayDescrMethods, PyArrayDyn, PyArrayMethods,
    PyReadonlyArrayDyn, PyUntypedArray, PyUntypedArrayMethods,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

use crate::error_to_py;

fn is_f32_ndarray<'py>(py: Python<'py>, obj: &Bound<'py, PyAny>) -> bool {
    if let Ok(arr) = obj.cast::<PyUntypedArray>() {
        return arr.dtype().is_equiv_to(&dtype::<f32>(py));
    }
    false
}

fn parse_trunc(trunc: i64) -> PyResult<usize> {
    if trunc < 0 {
        return Err(error_to_py(FullposError::InvalidArgument(
            "trunc must be non-negative".to_string(),
        )));
    }
    usize::try_from(trunc).map_err(|_| {
        error_to_py(FullposError::InvalidArgument(format!(
            "trunc {trunc} overflows usize"
        )))
    })
}

fn borrow_c_slice<'a, T: Element>(
    arr: &Bound<'_, PyArrayDyn<T>>,
    ro: &'a PyReadonlyArrayDyn<'_, T>,
    name: &str,
) -> PyResult<&'a [T]> {
    if !arr.is_c_contiguous() {
        return Err(PyValueError::new_err(format!(
            "{name} must be C-contiguous"
        )));
    }
    ro.as_slice()
        .map_err(|e| PyValueError::new_err(format!("{name} must be C-contiguous: {e}")))
}

fn extract_grid_spec<'py>(
    py: Python<'py>,
    pl_obj: &Bound<'py, PyAny>,
    name: &str,
) -> PyResult<GaussianGridSpec> {
    if let Ok(arr32) = pl_obj.cast::<PyArray1<i32>>() {
        if arr32.is_c_contiguous() {
            let ro = arr32.readonly();
            let slice = ro
                .as_slice()
                .map_err(|e| PyValueError::new_err(format!("{name} must be contiguous: {e}")))?;
            return GaussianGridSpec::from_nloen_i32(slice).map_err(error_to_py);
        }
    }
    if let Ok(arr64) = pl_obj.cast::<PyArray1<i64>>() {
        if arr64.is_c_contiguous() {
            let ro = arr64.readonly();
            let slice = ro
                .as_slice()
                .map_err(|e| PyValueError::new_err(format!("{name} must be contiguous: {e}")))?;
            let mut nloen = Vec::with_capacity(slice.len());
            for (j, &v) in slice.iter().enumerate() {
                if v <= 0 {
                    return Err(error_to_py(FullposError::InvalidGrid(format!(
                        "{name}[{j}] must be positive, got {v}"
                    ))));
                }
                nloen.push(v as usize);
            }
            return GaussianGridSpec::from_nloen(nloen).map_err(error_to_py);
        }
    }
    let np = py.import("numpy")?;
    let int64_dtype = np.getattr("int64")?;
    let coerced = np.call_method1("ascontiguousarray", (pl_obj, int64_dtype))?;
    let arr = coerced
        .cast::<PyArrayDyn<i64>>()
        .map_err(|_| PyValueError::new_err(format!("{name} must be a 1D integer array")))?;
    if arr.ndim() != 1 {
        return Err(PyValueError::new_err(format!("{name} must be a 1D array")));
    }
    let ro = arr.readonly();
    let slice = borrow_c_slice(arr, &ro, name)?;
    let mut nloen = Vec::with_capacity(slice.len());
    for (j, &v) in slice.iter().enumerate() {
        if v <= 0 {
            return Err(error_to_py(FullposError::InvalidGrid(format!(
                "{name}[{j}] must be positive, got {v}"
            ))));
        }
        nloen.push(v as usize);
    }
    GaussianGridSpec::from_nloen(nloen).map_err(error_to_py)
}

fn coerce_c_array<'py, T: Element>(
    py: Python<'py>,
    obj: &Bound<'py, PyAny>,
    dtype_name: &str,
    name: &str,
) -> PyResult<Bound<'py, PyArrayDyn<T>>> {
    if let Ok(existing) = obj.cast::<PyArrayDyn<T>>() {
        if existing.is_c_contiguous() {
            return Ok(existing.clone());
        }
    }
    let np = py.import("numpy")?;
    let dt = np.getattr(dtype_name)?;
    let coerced = np.call_method1("ascontiguousarray", (obj, dt))?;
    let arr = coerced
        .cast::<PyArrayDyn<T>>()
        .map_err(|_| PyValueError::new_err(format!("{name} must be convertible to {dtype_name}")))?
        .clone();
    if !arr.is_c_contiguous() {
        return Err(PyValueError::new_err(format!(
            "{name} must be C-contiguous"
        )));
    }
    Ok(arr)
}

type NdExtract<'py, T> = (Bound<'py, PyArrayDyn<T>>, Vec<usize>, usize, usize);

fn extract_nd_trailing<'py, T: Element + FullposFloat>(
    py: Python<'py>,
    obj: &Bound<'py, PyAny>,
    dtype_name: &str,
    name: &str,
) -> PyResult<NdExtract<'py, T>> {
    if let Ok(untyped) = obj.cast::<PyUntypedArray>() {
        if untyped.ndim() < 1 {
            return Err(PyValueError::new_err(format!(
                "{name} must be at least 1D, got 0D"
            )));
        }
    }
    let arr = coerce_c_array::<T>(py, obj, dtype_name, name)?;
    let shape = arr.shape();
    if shape.is_empty() {
        return Err(PyValueError::new_err(format!("{name} must be at least 1D")));
    }
    let last = shape[shape.len() - 1];
    let leading = shape[..shape.len() - 1].to_vec();
    let mut nfields = 1_usize;
    for &d in &leading {
        nfields = nfields.checked_mul(d).ok_or_else(|| {
            PyValueError::new_err(format!("{name} leading shape overflows usize"))
        })?;
    }
    Ok((arr, leading, nfields, last))
}

fn into_nd_from_flat<'py, T: Element>(
    py: Python<'py>,
    data: Vec<T>,
    shape: &[usize],
) -> PyResult<Bound<'py, PyAny>> {
    let arr1 = data.into_pyarray(py);
    let reshaped = arr1.reshape(shape)?;
    Ok(reshaped.into_any())
}

// ---------------------------------------------------------------------------
// Coordinate & Map Factor Bindings
// ---------------------------------------------------------------------------

#[pyfunction]
#[pyo3(signature = (pl, *, rstret=1.0, lon_p=0.0, lat_p=90.0))]
fn schmidt_coordinates<'py>(
    py: Python<'py>,
    pl: &Bound<'py, PyAny>,
    rstret: f64,
    lon_p: f64,
    lat_p: f64,
) -> PyResult<Bound<'py, PyDict>> {
    let grid = extract_grid_spec(py, pl, "pl")?;
    let params = SchmidtParams::new(rstret, lon_p, lat_p).map_err(error_to_py)?;
    let coords = py
        .detach(|| schmidt_grid_coordinates(&grid, &params))
        .map_err(error_to_py)?;

    let dict = PyDict::new(py);
    dict.set_item("lon_geo", coords.lon_geo_deg.into_pyarray(py))?;
    dict.set_item("lat_geo", coords.lat_geo_deg.into_pyarray(py))?;
    dict.set_item("lon_comp", coords.lon_comp_deg.into_pyarray(py))?;
    dict.set_item("lat_comp", coords.lat_comp_deg.into_pyarray(py))?;
    dict.set_item("map_factor", coords.map_factor.into_pyarray(py))?;
    dict.set_item("cos_alpha", coords.cos_alpha.into_pyarray(py))?;
    dict.set_item("sin_alpha", coords.sin_alpha.into_pyarray(py))?;
    Ok(dict)
}

#[pyfunction]
#[pyo3(signature = (lon, lat, *, rstret=1.0, lon_p=0.0, lat_p=90.0, direction="comp_to_geo"))]
fn schmidt_transform_points<'py>(
    py: Python<'py>,
    lon: &Bound<'py, PyAny>,
    lat: &Bound<'py, PyAny>,
    rstret: f64,
    lon_p: f64,
    lat_p: f64,
    direction: &str,
) -> PyResult<Bound<'py, PyDict>> {
    let params = SchmidtParams::new(rstret, lon_p, lat_p).map_err(error_to_py)?;
    let lon_arr = coerce_c_array::<f64>(py, lon, "float64", "lon")?;
    let lat_arr = coerce_c_array::<f64>(py, lat, "float64", "lat")?;
    let shape = lon_arr.shape().to_vec();
    if lat_arr.shape() != shape.as_slice() {
        return Err(PyValueError::new_err(format!(
            "lon shape {shape:?} does not match lat shape {:?}",
            lat_arr.shape()
        )));
    }
    let dir_norm = direction.trim().to_ascii_lowercase();
    let comp_to_geo = match dir_norm.as_str() {
        "comp_to_geo" | "forward" => true,
        "geo_to_comp" | "inverse" => false,
        _ => {
            return Err(PyValueError::new_err(format!(
                "direction must be 'comp_to_geo' or 'geo_to_comp', got {direction:?}"
            )));
        }
    };

    let ro_lon = lon_arr.readonly();
    let ro_lat = lat_arr.readonly();
    let lon_s = borrow_c_slice(&lon_arr, &ro_lon, "lon")?;
    let lat_s = borrow_c_slice(&lat_arr, &ro_lat, "lat")?;

    let res = py
        .detach(|| {
            if comp_to_geo {
                schmidt_to_geographic(lon_s, lat_s, &params)
            } else {
                geographic_to_schmidt(lon_s, lat_s, &params)
            }
        })
        .map_err(error_to_py)?;

    let dict = PyDict::new(py);
    dict.set_item("lon", into_nd_from_flat(py, res.lon_deg, &shape)?)?;
    dict.set_item("lat", into_nd_from_flat(py, res.lat_deg, &shape)?)?;
    dict.set_item("map_factor", into_nd_from_flat(py, res.map_factor, &shape)?)?;
    dict.set_item("cos_alpha", into_nd_from_flat(py, res.cos_alpha, &shape)?)?;
    dict.set_item("sin_alpha", into_nd_from_flat(py, res.sin_alpha, &shape)?)?;
    Ok(dict)
}

#[pyfunction]
#[pyo3(signature = (pl, *, rstret=1.0, lon_p=0.0, lat_p=90.0, per_lat=false))]
fn schmidt_map_factor<'py>(
    py: Python<'py>,
    pl: &Bound<'py, PyAny>,
    rstret: f64,
    lon_p: f64,
    lat_p: f64,
    per_lat: bool,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let grid = extract_grid_spec(py, pl, "pl")?;
    let params = SchmidtParams::new(rstret, lon_p, lat_p).map_err(error_to_py)?;
    let gm = py
        .detach(|| {
            let quad = sugaw(grid.nlat)?;
            if per_lat {
                schmidt_map_factor_per_lat(&quad, &params)
            } else {
                stretched_map_factor_grid(&quad, &grid, params.rstret)
            }
        })
        .map_err(error_to_py)?;
    Ok(gm.into_pyarray(py))
}

#[pyfunction]
#[pyo3(signature = (lon, lat, *, rstret=1.0, lon_p=0.0, lat_p=90.0, coord_type="computational"))]
fn schmidt_map_factor_points<'py>(
    py: Python<'py>,
    lon: &Bound<'py, PyAny>,
    lat: &Bound<'py, PyAny>,
    rstret: f64,
    lon_p: f64,
    lat_p: f64,
    coord_type: &str,
) -> PyResult<Bound<'py, PyAny>> {
    let params = SchmidtParams::new(rstret, lon_p, lat_p).map_err(error_to_py)?;
    let lon_arr = coerce_c_array::<f64>(py, lon, "float64", "lon")?;
    let lat_arr = coerce_c_array::<f64>(py, lat, "float64", "lat")?;
    let shape = lon_arr.shape().to_vec();
    if lat_arr.shape() != shape.as_slice() {
        return Err(PyValueError::new_err(format!(
            "lon shape {shape:?} does not match lat shape {:?}",
            lat_arr.shape()
        )));
    }
    let ct = coord_type.trim().to_ascii_lowercase();
    let is_geo = match ct.as_str() {
        "geographic" | "geo" => true,
        "computational" | "comp" => false,
        _ => {
            return Err(PyValueError::new_err(format!(
                "coord_type must be 'computational' or 'geographic', got {coord_type:?}"
            )));
        }
    };
    let ro_lon = lon_arr.readonly();
    let ro_lat = lat_arr.readonly();
    let lon_s = borrow_c_slice(&lon_arr, &ro_lon, "lon")?;
    let lat_s = borrow_c_slice(&lat_arr, &ro_lat, "lat")?;
    let out = py
        .detach(|| {
            if is_geo {
                schmidt_map_factor_geo(lon_s, lat_s, &params)
            } else {
                Ok(lat_s
                    .iter()
                    .map(|&phi| {
                        schmidt_map_factor_at_mu_comp(phi.to_radians().sin(), params.rstret)
                    })
                    .collect())
            }
        })
        .map_err(error_to_py)?;
    into_nd_from_flat(py, out, &shape)
}

// ---------------------------------------------------------------------------
// Wind Rotation Bindings
// ---------------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
fn schmidt_rotate_winds_typed<'py, T: Element + FullposFloat>(
    py: Python<'py>,
    u: &Bound<'py, PyAny>,
    v: &Bound<'py, PyAny>,
    pl: Option<&Bound<'py, PyAny>>,
    params: SchmidtParams,
    cos_alpha: Option<&Bound<'py, PyAny>>,
    sin_alpha: Option<&Bound<'py, PyAny>>,
    map_factor: Option<&Bound<'py, PyAny>>,
    inverse: bool,
    scale_by_map_factor: bool,
    dtype_name: &str,
) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>)> {
    let (u_arr, leading, nfld, npts_u) = extract_nd_trailing::<T>(py, u, dtype_name, "u")?;
    let (v_arr, v_leading, v_nfld, npts_v) = extract_nd_trailing::<T>(py, v, dtype_name, "v")?;
    if v_leading != leading || v_nfld != nfld || npts_v != npts_u {
        return Err(PyValueError::new_err(format!(
            "u shape {:?} does not match v shape {:?}",
            u_arr.shape(),
            v_arr.shape()
        )));
    }

    let mut out_shape = leading;
    out_shape.push(npts_u);
    let out_u = PyArrayDyn::<T>::zeros(py, out_shape.as_slice(), false);
    let out_v = PyArrayDyn::<T>::zeros(py, out_shape.as_slice(), false);

    if nfld == 0 || npts_u == 0 {
        return Ok((out_u.into_any(), out_v.into_any()));
    }

    let ro_u = u_arr.readonly();
    let ro_v = v_arr.readonly();
    let u_s = borrow_c_slice(&u_arr, &ro_u, "u")?;
    let v_s = borrow_c_slice(&v_arr, &ro_v, "v")?;
    let mut rw_u = out_u.readwrite();
    let mut rw_v = out_v.readwrite();
    let out_u_s = rw_u
        .as_slice_mut()
        .map_err(|e| PyValueError::new_err(format!("out_u buffer error: {e}")))?;
    let out_v_s = rw_v
        .as_slice_mut()
        .map_err(|e| PyValueError::new_err(format!("out_v buffer error: {e}")))?;

    if let (Some(ca_obj), Some(sa_obj)) = (cos_alpha, sin_alpha) {
        let ca_arr = coerce_c_array::<f64>(py, ca_obj, "float64", "cos_alpha")?;
        let sa_arr = coerce_c_array::<f64>(py, sa_obj, "float64", "sin_alpha")?;
        let ro_ca = ca_arr.readonly();
        let ro_sa = sa_arr.readonly();
        let ca_s = borrow_c_slice(&ca_arr, &ro_ca, "cos_alpha")?;
        let sa_s = borrow_c_slice(&sa_arr, &ro_sa, "sin_alpha")?;
        let mf_arr = match map_factor {
            Some(mf_obj) => Some(coerce_c_array::<f64>(py, mf_obj, "float64", "map_factor")?),
            None => None,
        };
        let ro_mf = mf_arr.as_ref().map(|a| a.readonly());
        let mf_s = match (&mf_arr, &ro_mf) {
            (Some(a), Some(r)) => Some(borrow_c_slice(a, r, "map_factor")?),
            _ => None,
        };
        py.detach(|| {
            schmidt_rotate_winds_into(
                u_s,
                v_s,
                nfld,
                ca_s,
                sa_s,
                mf_s,
                inverse,
                scale_by_map_factor,
                out_u_s,
                out_v_s,
            )
        })
        .map_err(error_to_py)?;
    } else if let Some(pl_obj) = pl {
        let grid = extract_grid_spec(py, pl_obj, "pl")?;
        py.detach(|| {
            schmidt_rotate_winds_grid_into(
                u_s,
                v_s,
                nfld,
                &grid,
                &params,
                inverse,
                scale_by_map_factor,
                out_u_s,
                out_v_s,
            )
        })
        .map_err(error_to_py)?;
    } else {
        return Err(PyValueError::new_err(
            "provide either pl or (cos_alpha, sin_alpha)",
        ));
    }

    drop(rw_u);
    drop(rw_v);
    Ok((out_u.into_any(), out_v.into_any()))
}

#[pyfunction]
#[pyo3(signature = (u, v, *, pl=None, rstret=1.0, lon_p=0.0, lat_p=90.0, cos_alpha=None, sin_alpha=None, map_factor=None, inverse=false, scale_by_map_factor=false))]
#[allow(clippy::too_many_arguments)]
fn schmidt_rotate_winds<'py>(
    py: Python<'py>,
    u: &Bound<'py, PyAny>,
    v: &Bound<'py, PyAny>,
    pl: Option<&Bound<'py, PyAny>>,
    rstret: f64,
    lon_p: f64,
    lat_p: f64,
    cos_alpha: Option<&Bound<'py, PyAny>>,
    sin_alpha: Option<&Bound<'py, PyAny>>,
    map_factor: Option<&Bound<'py, PyAny>>,
    inverse: bool,
    scale_by_map_factor: bool,
) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>)> {
    let params = SchmidtParams::new(rstret, lon_p, lat_p).map_err(error_to_py)?;
    if is_f32_ndarray(py, u) && is_f32_ndarray(py, v) {
        schmidt_rotate_winds_typed::<f32>(
            py,
            u,
            v,
            pl,
            params,
            cos_alpha,
            sin_alpha,
            map_factor,
            inverse,
            scale_by_map_factor,
            "float32",
        )
    } else {
        schmidt_rotate_winds_typed::<f64>(
            py,
            u,
            v,
            pl,
            params,
            cos_alpha,
            sin_alpha,
            map_factor,
            inverse,
            scale_by_map_factor,
            "float64",
        )
    }
}

// ---------------------------------------------------------------------------
// Spectral Fit / Synthesis / Regrid Bindings
// ---------------------------------------------------------------------------

fn schmidt_fit_typed<'py, T: Element + FullposFloat>(
    py: Python<'py>,
    values: &Bound<'py, PyAny>,
    grid: GaussianGridSpec,
    trunc: usize,
    params: SchmidtParams,
    map_factor_power: i8,
    dtype_name: &str,
) -> PyResult<Bound<'py, PyAny>> {
    let (arr, leading, nfld, npts) = extract_nd_trailing::<T>(py, values, dtype_name, "values")?;
    if npts != grid.npoints {
        return Err(PyValueError::new_err(format!(
            "values has {npts} points per field, grid expects {}",
            grid.npoints
        )));
    }
    let nspec2 = nspec2_for_truncation(trunc).map_err(error_to_py)?;
    let mut out_shape = leading;
    out_shape.push(nspec2);
    let out = PyArrayDyn::<T>::zeros(py, out_shape.as_slice(), false);
    if nfld > 0 {
        let ro = arr.readonly();
        let in_s = borrow_c_slice(&arr, &ro, "values")?;
        let mut rw = out.readwrite();
        let out_s = rw
            .as_slice_mut()
            .map_err(|e| PyValueError::new_err(format!("output buffer error: {e}")))?;
        py.detach(|| {
            schmidt_spectral_fit_into(in_s, nfld, &grid, trunc, &params, map_factor_power, out_s)
        })
        .map_err(error_to_py)?;
    }
    Ok(out.into_any())
}

#[pyfunction]
#[pyo3(signature = (values, pl, trunc, *, rstret=1.0, lon_p=0.0, lat_p=90.0, map_factor_power=0))]
#[allow(clippy::too_many_arguments)]
fn schmidt_spectral_fit<'py>(
    py: Python<'py>,
    values: &Bound<'py, PyAny>,
    pl: &Bound<'py, PyAny>,
    trunc: i64,
    rstret: f64,
    lon_p: f64,
    lat_p: f64,
    map_factor_power: i8,
) -> PyResult<Bound<'py, PyAny>> {
    let grid = extract_grid_spec(py, pl, "pl")?;
    let trunc = parse_trunc(trunc)?;
    let params = SchmidtParams::new(rstret, lon_p, lat_p).map_err(error_to_py)?;
    if is_f32_ndarray(py, values) {
        schmidt_fit_typed::<f32>(py, values, grid, trunc, params, map_factor_power, "float32")
    } else {
        schmidt_fit_typed::<f64>(py, values, grid, trunc, params, map_factor_power, "float64")
    }
}

fn schmidt_synthesis_typed<'py, T: Element + FullposFloat>(
    py: Python<'py>,
    coefficients: &Bound<'py, PyAny>,
    grid: GaussianGridSpec,
    trunc: usize,
    params: SchmidtParams,
    map_factor_power: i8,
    dtype_name: &str,
) -> PyResult<Bound<'py, PyAny>> {
    let (arr, leading, nfld, cols) =
        extract_nd_trailing::<T>(py, coefficients, dtype_name, "coefficients")?;
    let nspec2 = nspec2_for_truncation(trunc).map_err(error_to_py)?;
    if cols != nspec2 {
        return Err(PyValueError::new_err(format!(
            "coefficients has {cols} values per field, truncation T{trunc} expects {nspec2}"
        )));
    }
    let mut out_shape = leading;
    out_shape.push(grid.npoints);
    let out = PyArrayDyn::<T>::zeros(py, out_shape.as_slice(), false);
    if nfld > 0 {
        let ro = arr.readonly();
        let in_s = borrow_c_slice(&arr, &ro, "coefficients")?;
        let mut rw = out.readwrite();
        let out_s = rw
            .as_slice_mut()
            .map_err(|e| PyValueError::new_err(format!("output buffer error: {e}")))?;
        py.detach(|| {
            schmidt_spectral_synthesis_into(
                in_s,
                nfld,
                &grid,
                trunc,
                &params,
                map_factor_power,
                out_s,
            )
        })
        .map_err(error_to_py)?;
    }
    Ok(out.into_any())
}

#[pyfunction]
#[pyo3(signature = (coefficients, pl, trunc, *, rstret=1.0, lon_p=0.0, lat_p=90.0, map_factor_power=0))]
#[allow(clippy::too_many_arguments)]
fn schmidt_spectral_synthesis<'py>(
    py: Python<'py>,
    coefficients: &Bound<'py, PyAny>,
    pl: &Bound<'py, PyAny>,
    trunc: i64,
    rstret: f64,
    lon_p: f64,
    lat_p: f64,
    map_factor_power: i8,
) -> PyResult<Bound<'py, PyAny>> {
    let grid = extract_grid_spec(py, pl, "pl")?;
    let trunc = parse_trunc(trunc)?;
    let params = SchmidtParams::new(rstret, lon_p, lat_p).map_err(error_to_py)?;
    if is_f32_ndarray(py, coefficients) {
        schmidt_synthesis_typed::<f32>(
            py,
            coefficients,
            grid,
            trunc,
            params,
            map_factor_power,
            "float32",
        )
    } else {
        schmidt_synthesis_typed::<f64>(
            py,
            coefficients,
            grid,
            trunc,
            params,
            map_factor_power,
            "float64",
        )
    }
}

#[allow(clippy::too_many_arguments)]
fn schmidt_regrid_typed<'py, T: Element + FullposFloat>(
    py: Python<'py>,
    values: &Bound<'py, PyAny>,
    src_grid: GaussianGridSpec,
    tgt_grid: GaussianGridSpec,
    trunc: usize,
    src_params: SchmidtParams,
    tgt_params: SchmidtParams,
    dtype_name: &str,
) -> PyResult<Bound<'py, PyAny>> {
    let (arr, leading, nfld, npts) = extract_nd_trailing::<T>(py, values, dtype_name, "values")?;
    if npts != src_grid.npoints {
        return Err(PyValueError::new_err(format!(
            "values has {npts} points per field, source grid expects {}",
            src_grid.npoints
        )));
    }
    let mut out_shape = leading;
    out_shape.push(tgt_grid.npoints);
    let out = PyArrayDyn::<T>::zeros(py, out_shape.as_slice(), false);
    if nfld > 0 {
        let ro = arr.readonly();
        let in_s = borrow_c_slice(&arr, &ro, "values")?;
        let mut rw = out.readwrite();
        let out_s = rw
            .as_slice_mut()
            .map_err(|e| PyValueError::new_err(format!("output buffer error: {e}")))?;
        py.detach(|| {
            schmidt_spectral_regrid_into(
                in_s,
                nfld,
                &src_grid,
                &src_params,
                &tgt_grid,
                &tgt_params,
                trunc,
                out_s,
            )
        })
        .map_err(error_to_py)?;
    }
    Ok(out.into_any())
}

#[pyfunction]
#[pyo3(signature = (values, src_pl, tgt_pl, trunc, *, src_rstret=1.0, src_lon_p=0.0, src_lat_p=90.0, tgt_rstret=1.0, tgt_lon_p=0.0, tgt_lat_p=90.0))]
#[allow(clippy::too_many_arguments)]
fn schmidt_spectral_regrid<'py>(
    py: Python<'py>,
    values: &Bound<'py, PyAny>,
    src_pl: &Bound<'py, PyAny>,
    tgt_pl: &Bound<'py, PyAny>,
    trunc: i64,
    src_rstret: f64,
    src_lon_p: f64,
    src_lat_p: f64,
    tgt_rstret: f64,
    tgt_lon_p: f64,
    tgt_lat_p: f64,
) -> PyResult<Bound<'py, PyAny>> {
    let src_grid = extract_grid_spec(py, src_pl, "src_pl")?;
    let tgt_grid = extract_grid_spec(py, tgt_pl, "tgt_pl")?;
    let trunc = parse_trunc(trunc)?;
    let src_params = SchmidtParams::new(src_rstret, src_lon_p, src_lat_p).map_err(error_to_py)?;
    let tgt_params = SchmidtParams::new(tgt_rstret, tgt_lon_p, tgt_lat_p).map_err(error_to_py)?;
    if is_f32_ndarray(py, values) {
        schmidt_regrid_typed::<f32>(
            py, values, src_grid, tgt_grid, trunc, src_params, tgt_params, "float32",
        )
    } else {
        schmidt_regrid_typed::<f64>(
            py, values, src_grid, tgt_grid, trunc, src_params, tgt_params, "float64",
        )
    }
}

#[allow(clippy::too_many_arguments)]
fn schmidt_regrid_vector_typed<'py, T: Element + FullposFloat>(
    py: Python<'py>,
    u: &Bound<'py, PyAny>,
    v: &Bound<'py, PyAny>,
    src_grid: GaussianGridSpec,
    tgt_grid: GaussianGridSpec,
    trunc: usize,
    src_params: SchmidtParams,
    tgt_params: SchmidtParams,
    src_frame: WindFrame,
    tgt_frame: WindFrame,
    dtype_name: &str,
) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>)> {
    let (u_arr, leading, nfld, npts_u) = extract_nd_trailing::<T>(py, u, dtype_name, "u")?;
    let (v_arr, v_leading, v_nfld, npts_v) = extract_nd_trailing::<T>(py, v, dtype_name, "v")?;
    if v_leading != leading || v_nfld != nfld || npts_v != npts_u {
        return Err(PyValueError::new_err(format!(
            "u shape {:?} does not match v shape {:?}",
            u_arr.shape(),
            v_arr.shape()
        )));
    }
    if npts_u != src_grid.npoints {
        return Err(PyValueError::new_err(format!(
            "u/v has {npts_u} points per field, source grid expects {}",
            src_grid.npoints
        )));
    }

    let mut out_shape = leading;
    out_shape.push(tgt_grid.npoints);
    let out_u = PyArrayDyn::<T>::zeros(py, out_shape.as_slice(), false);
    let out_v = PyArrayDyn::<T>::zeros(py, out_shape.as_slice(), false);
    if nfld > 0 {
        let ro_u = u_arr.readonly();
        let ro_v = v_arr.readonly();
        let u_s = borrow_c_slice(&u_arr, &ro_u, "u")?;
        let v_s = borrow_c_slice(&v_arr, &ro_v, "v")?;
        let mut rw_u = out_u.readwrite();
        let mut rw_v = out_v.readwrite();
        let out_u_s = rw_u
            .as_slice_mut()
            .map_err(|e| PyValueError::new_err(format!("out_u buffer error: {e}")))?;
        let out_v_s = rw_v
            .as_slice_mut()
            .map_err(|e| PyValueError::new_err(format!("out_v buffer error: {e}")))?;
        py.detach(|| {
            schmidt_spectral_regrid_vector_into(
                u_s,
                v_s,
                nfld,
                &src_grid,
                &src_params,
                &tgt_grid,
                &tgt_params,
                trunc,
                src_frame,
                tgt_frame,
                out_u_s,
                out_v_s,
            )
        })
        .map_err(error_to_py)?;
    }
    Ok((out_u.into_any(), out_v.into_any()))
}

#[pyfunction]
#[pyo3(signature = (u, v, src_pl, tgt_pl, trunc, *, src_rstret=1.0, src_lon_p=0.0, src_lat_p=90.0, tgt_rstret=1.0, tgt_lon_p=0.0, tgt_lat_p=90.0, src_frame="geographic", tgt_frame="geographic"))]
#[allow(clippy::too_many_arguments)]
fn schmidt_spectral_regrid_vector<'py>(
    py: Python<'py>,
    u: &Bound<'py, PyAny>,
    v: &Bound<'py, PyAny>,
    src_pl: &Bound<'py, PyAny>,
    tgt_pl: &Bound<'py, PyAny>,
    trunc: i64,
    src_rstret: f64,
    src_lon_p: f64,
    src_lat_p: f64,
    tgt_rstret: f64,
    tgt_lon_p: f64,
    tgt_lat_p: f64,
    src_frame: &str,
    tgt_frame: &str,
) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>)> {
    let src_grid = extract_grid_spec(py, src_pl, "src_pl")?;
    let tgt_grid = extract_grid_spec(py, tgt_pl, "tgt_pl")?;
    let trunc = parse_trunc(trunc)?;
    let src_params = SchmidtParams::new(src_rstret, src_lon_p, src_lat_p).map_err(error_to_py)?;
    let tgt_params = SchmidtParams::new(tgt_rstret, tgt_lon_p, tgt_lat_p).map_err(error_to_py)?;
    let sf = WindFrame::parse(src_frame).map_err(error_to_py)?;
    let tf = WindFrame::parse(tgt_frame).map_err(error_to_py)?;
    if is_f32_ndarray(py, u) && is_f32_ndarray(py, v) {
        schmidt_regrid_vector_typed::<f32>(
            py, u, v, src_grid, tgt_grid, trunc, src_params, tgt_params, sf, tf, "float32",
        )
    } else {
        schmidt_regrid_vector_typed::<f64>(
            py, u, v, src_grid, tgt_grid, trunc, src_params, tgt_params, sf, tf, "float64",
        )
    }
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(schmidt_coordinates, m)?)?;
    m.add_function(wrap_pyfunction!(schmidt_transform_points, m)?)?;
    m.add_function(wrap_pyfunction!(schmidt_map_factor, m)?)?;
    m.add_function(wrap_pyfunction!(schmidt_map_factor_points, m)?)?;
    m.add_function(wrap_pyfunction!(schmidt_rotate_winds, m)?)?;
    m.add_function(wrap_pyfunction!(schmidt_spectral_fit, m)?)?;
    m.add_function(wrap_pyfunction!(schmidt_spectral_synthesis, m)?)?;
    m.add_function(wrap_pyfunction!(schmidt_spectral_regrid, m)?)?;
    m.add_function(wrap_pyfunction!(schmidt_spectral_regrid_vector, m)?)?;
    Ok(())
}
