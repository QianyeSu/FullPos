//! PyO3 bindings for Pure-Rust ECMWF `MIR` `NablaFilter` / `Atlas` `fvm::Nabla`
//! spherical finite-volume differential operators (`nabla_gradient_batch`,
//! `nabla_divergence_batch`, `nabla_curl_batch`, `nabla_laplacian_batch`).

use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};

use fullpos_core::constants::RA;
use fullpos_core::{FullposFloat, HealpixGridSpec, HealpixOrder};
use fullpos_horizontal::{global_nabla_cache, FeMesh, NablaGrid, NablaOptions};
use numpy::ndarray::Array2;
use numpy::{
    Element, IntoPyArray, PyArray1, PyReadonlyArray1, PyReadonlyArray2, PyReadonlyArrayDyn,
    PyUntypedArrayMethods,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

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
            Self::Owned(v) => v.as_slice(),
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

fn is_f32_array(obj: &Bound<'_, PyAny>) -> bool {
    obj.extract::<PyReadonlyArrayDyn<'_, f32>>().is_ok()
}

fn borrow_optional_mask<'py>(
    py: Python<'py>,
    raw: Option<&Bound<'py, PyAny>>,
    nfields: usize,
    npoints: usize,
) -> PyResult<Option<BorrowedNdC<'py, bool>>> {
    let Some(obj) = raw.filter(|o| !o.is_none()) else {
        return Ok(None);
    };
    let mask_b = borrow_nd_c::<bool>(py, obj, "bool")?;
    let shape = mask_b.shape();
    let valid = match shape {
        [np] => *np == npoints,
        [nf, np] => *nf == nfields && *np == npoints,
        _ => false,
    };
    if !valid {
        return Err(PyValueError::new_err(format!(
            "src_mask shape {shape:?} must be ({npoints},) or ({nfields}, {npoints})"
        )));
    }
    Ok(Some(mask_b))
}

fn into_pyarray1<'py, T: Element>(py: Python<'py>, data: Vec<T>) -> Bound<'py, PyAny> {
    PyArray1::from_vec(py, data).into_any()
}

fn into_c_pyarray2<'py, T: Element>(
    py: Python<'py>,
    data: Vec<T>,
    nrows: usize,
    ncols: usize,
) -> PyResult<Bound<'py, PyAny>> {
    let arr = Array2::from_shape_vec((nrows, ncols), data).map_err(|err| {
        PyValueError::new_err(format!("output shape ({nrows}, {ncols}) error: {err}"))
    })?;
    Ok(arr.into_pyarray(py).into_any())
}

fn gauss_weights_cache() -> &'static Mutex<HashMap<usize, Vec<f64>>> {
    static CACHE: OnceLock<Mutex<HashMap<usize, Vec<f64>>>> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(HashMap::new()))
}

fn get_gauss_weights(py: Python<'_>, nlat: usize) -> PyResult<Vec<f64>> {
    {
        let guard = gauss_weights_cache()
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        if let Some(w) = guard.get(&nlat) {
            return Ok(w.clone());
        }
    }
    let quad = py
        .detach(|| fullpos_spectral::sugaw(nlat))
        .map_err(error_to_py)?;
    let w = quad.weights;
    {
        let mut guard = gauss_weights_cache()
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        if guard.len() >= 32 {
            guard.clear();
        }
        guard.insert(nlat, w.clone());
    }
    Ok(w)
}

fn extract_u32_2d(
    py: Python<'_>,
    obj: &Bound<'_, PyAny>,
    expected_cols: usize,
    name: &str,
) -> PyResult<Vec<u32>> {
    let np = py.import("numpy")?;
    let coerced = np.call_method1("ascontiguousarray", (obj, "uint32"))?;
    let arr = coerced.extract::<PyReadonlyArray2<'_, u32>>()?;
    let shape = arr.shape();
    if shape[1] != expected_cols {
        return Err(PyValueError::new_err(format!(
            "{name} must have shape (n_cells, {expected_cols}), got {shape:?}"
        )));
    }
    Ok(arr.as_slice()?.to_vec())
}

fn parse_nabla_grid(py: Python<'_>, spec: &Bound<'_, PyDict>) -> PyResult<NablaGrid> {
    let kind_obj = spec
        .get_item("kind")?
        .ok_or_else(|| PyValueError::new_err("grid_spec dict requires 'kind'"))?;
    let kind: String = kind_obj.extract()?;

    match kind.trim().to_ascii_lowercase().as_str() {
        "regular_gaussian" => {
            let lats_obj = spec
                .get_item("lats_rad")?
                .ok_or_else(|| PyValueError::new_err("regular_gaussian requires 'lats_rad'"))?;
            let nlon_obj = spec
                .get_item("nlon")?
                .ok_or_else(|| PyValueError::new_err("regular_gaussian requires 'nlon'"))?;
            let lats_rad = borrow_1d::<f64>(py, &lats_obj, "float64")?
                .as_slice()
                .to_vec();
            let nlon: usize = nlon_obj.extract()?;
            let lon0_rad: f64 = match spec.get_item("lon0_rad")?.filter(|v| !v.is_none()) {
                Some(v) => v.extract()?,
                None => 0.0,
            };
            let lat_bounds_rad = match spec.get_item("lat_bounds_rad")?.filter(|v| !v.is_none()) {
                Some(v) => Some(borrow_1d::<f64>(py, &v, "float64")?.as_slice().to_vec()),
                None => None,
            };
            if lat_bounds_rad.is_none() {
                let use_weights: bool = match spec
                    .get_item("use_gaussian_weights")?
                    .filter(|v| !v.is_none())
                {
                    Some(v) => v.is_truthy()?,
                    None => true,
                };
                if use_weights && lats_rad.len() >= 2 && lats_rad.len() % 2 == 0 {
                    let weights = get_gauss_weights(py, lats_rad.len())?;
                    let nloen = vec![nlon; lats_rad.len()];
                    return NablaGrid::from_gaussian_with_weights(
                        lats_rad, nloen, &weights, lon0_rad,
                    )
                    .map_err(error_to_py);
                }
            }
            Ok(NablaGrid::RegularGaussian {
                lats_rad,
                nlon,
                lon0_rad,
                lat_bounds_rad,
            })
        }
        "reduced_gaussian" | "gaussian" => {
            let lats_obj = spec
                .get_item("lats_rad")?
                .ok_or_else(|| PyValueError::new_err("reduced_gaussian requires 'lats_rad'"))?;
            let nloen_obj = spec
                .get_item("nloen")?
                .ok_or_else(|| PyValueError::new_err("reduced_gaussian requires 'nloen'"))?;
            let lats_rad = borrow_1d::<f64>(py, &lats_obj, "float64")?
                .as_slice()
                .to_vec();
            let nloen_i64 = borrow_1d::<i64>(py, &nloen_obj, "int64")?;
            let mut nloen = Vec::with_capacity(nloen_i64.as_slice().len());
            for (j, &n) in nloen_i64.as_slice().iter().enumerate() {
                if n <= 0 {
                    return Err(PyValueError::new_err(format!(
                        "nloen[{j}] must be positive, got {n}"
                    )));
                }
                nloen.push(n as usize);
            }
            let lon0_rad: f64 = match spec.get_item("lon0_rad")?.filter(|v| !v.is_none()) {
                Some(v) => v.extract()?,
                None => 0.0,
            };
            let lat_bounds_rad = match spec.get_item("lat_bounds_rad")?.filter(|v| !v.is_none()) {
                Some(v) => Some(borrow_1d::<f64>(py, &v, "float64")?.as_slice().to_vec()),
                None => None,
            };
            if lat_bounds_rad.is_none() {
                let use_weights: bool = match spec
                    .get_item("use_gaussian_weights")?
                    .filter(|v| !v.is_none())
                {
                    Some(v) => v.is_truthy()?,
                    None => true,
                };
                if use_weights && lats_rad.len() >= 2 && lats_rad.len() % 2 == 0 {
                    let weights = get_gauss_weights(py, lats_rad.len())?;
                    return NablaGrid::from_gaussian_with_weights(
                        lats_rad, nloen, &weights, lon0_rad,
                    )
                    .map_err(error_to_py);
                }
            }
            Ok(NablaGrid::ReducedGaussian {
                lats_rad,
                nloen,
                lon0_rad,
                lat_bounds_rad,
            })
        }
        "regular_ll" => {
            let lats_obj = spec
                .get_item("lats_rad")?
                .ok_or_else(|| PyValueError::new_err("regular_ll requires 'lats_rad'"))?;
            let lons_obj = spec
                .get_item("lons_rad")?
                .ok_or_else(|| PyValueError::new_err("regular_ll requires 'lons_rad'"))?;
            let lats_rad = borrow_1d::<f64>(py, &lats_obj, "float64")?
                .as_slice()
                .to_vec();
            let lons_rad = borrow_1d::<f64>(py, &lons_obj, "float64")?
                .as_slice()
                .to_vec();
            let lat_bounds_rad = match spec.get_item("lat_bounds_rad")?.filter(|v| !v.is_none()) {
                Some(v) => Some(borrow_1d::<f64>(py, &v, "float64")?.as_slice().to_vec()),
                None => None,
            };
            let lon_bounds_rad = match spec.get_item("lon_bounds_rad")?.filter(|v| !v.is_none()) {
                Some(v) => Some(borrow_1d::<f64>(py, &v, "float64")?.as_slice().to_vec()),
                None => None,
            };
            Ok(NablaGrid::RegularLatLon {
                lats_rad,
                lons_rad,
                lat_bounds_rad,
                lon_bounds_rad,
            })
        }
        "healpix" => {
            let nside_obj = spec
                .get_item("nside")?
                .ok_or_else(|| PyValueError::new_err("healpix requires 'nside'"))?;
            let nside: usize = nside_obj.extract()?;
            let order_str: String = match spec.get_item("order")?.filter(|v| !v.is_none()) {
                Some(v) => v.extract()?,
                None => "ring".to_string(),
            };
            let order = HealpixOrder::parse(&order_str).map_err(error_to_py)?;
            let hp = HealpixGridSpec::new(nside, order).map_err(error_to_py)?;
            Ok(NablaGrid::Healpix(hp))
        }
        "curvilinear" => {
            let lats_obj = spec
                .get_item("lats_rad")?
                .ok_or_else(|| PyValueError::new_err("curvilinear requires 'lats_rad'"))?;
            let lons_obj = spec
                .get_item("lons_rad")?
                .ok_or_else(|| PyValueError::new_err("curvilinear requires 'lons_rad'"))?;
            let ny: usize = spec
                .get_item("ny")?
                .ok_or_else(|| PyValueError::new_err("curvilinear requires 'ny'"))?
                .extract()?;
            let nx: usize = spec
                .get_item("nx")?
                .ok_or_else(|| PyValueError::new_err("curvilinear requires 'nx'"))?
                .extract()?;
            let periodic_x = match spec.get_item("periodic_x")?.filter(|v| !v.is_none()) {
                Some(v) => v.is_truthy()?,
                None => false,
            };
            let tripolar_north = match spec.get_item("tripolar_north")?.filter(|v| !v.is_none()) {
                Some(v) => v.is_truthy()?,
                None => false,
            };
            let lats_rad = borrow_1d::<f64>(py, &lats_obj, "float64")?
                .as_slice()
                .to_vec();
            let lons_rad = borrow_1d::<f64>(py, &lons_obj, "float64")?
                .as_slice()
                .to_vec();
            Ok(NablaGrid::Curvilinear {
                lats_rad,
                lons_rad,
                ny,
                nx,
                periodic_x,
                tripolar_north,
            })
        }
        "unstructured" => {
            let lats_obj = spec
                .get_item("lats_rad")?
                .ok_or_else(|| PyValueError::new_err("unstructured requires 'lats_rad'"))?;
            let lons_obj = spec
                .get_item("lons_rad")?
                .ok_or_else(|| PyValueError::new_err("unstructured requires 'lons_rad'"))?;
            let lats_rad = borrow_1d::<f64>(py, &lats_obj, "float64")?
                .as_slice()
                .to_vec();
            let lons_rad = borrow_1d::<f64>(py, &lons_obj, "float64")?
                .as_slice()
                .to_vec();

            let tris_opt = spec.get_item("triangles")?.filter(|v| !v.is_none());
            let quads_opt = spec.get_item("quads")?.filter(|v| !v.is_none());
            let off_opt = spec.get_item("cell_offsets")?.filter(|v| !v.is_none());
            let vert_opt = spec.get_item("cell_vertices")?.filter(|v| !v.is_none());

            if let (Some(off), Some(vert)) = (off_opt, vert_opt) {
                let offsets = borrow_1d::<u32>(py, &off, "uint32")?.as_slice().to_vec();
                let vertices = borrow_1d::<u32>(py, &vert, "uint32")?.as_slice().to_vec();
                let mesh = FeMesh::from_mixed(lats_rad, lons_rad, offsets, vertices)
                    .map_err(error_to_py)?;
                return Ok(NablaGrid::UnstructuredMesh(mesh));
            }
            if let (Some(t_obj), Some(q_obj)) = (tris_opt.as_ref(), quads_opt.as_ref()) {
                let t_flat = extract_u32_2d(py, t_obj, 3, "triangles")?;
                let q_flat = extract_u32_2d(py, q_obj, 4, "quads")?;
                let n_tri = t_flat.len() / 3;
                let n_quad = q_flat.len() / 4;
                let mut offsets = Vec::with_capacity(n_tri + n_quad + 1);
                let mut vertices = Vec::with_capacity(t_flat.len() + q_flat.len());
                offsets.push(0);
                for i in 0..n_tri {
                    let b = 3 * i;
                    vertices.extend_from_slice(&t_flat[b..b + 3]);
                    offsets.push(vertices.len() as u32);
                }
                for i in 0..n_quad {
                    let b = 4 * i;
                    vertices.extend_from_slice(&q_flat[b..b + 4]);
                    offsets.push(vertices.len() as u32);
                }
                let mesh = FeMesh::from_mixed(lats_rad, lons_rad, offsets, vertices)
                    .map_err(error_to_py)?;
                return Ok(NablaGrid::UnstructuredMesh(mesh));
            }
            if let Some(t_obj) = tris_opt {
                let t_flat = extract_u32_2d(py, &t_obj, 3, "triangles")?;
                let tris: Vec<[u32; 3]> = (0..t_flat.len() / 3)
                    .map(|i| [t_flat[3 * i], t_flat[3 * i + 1], t_flat[3 * i + 2]])
                    .collect();
                let mesh = FeMesh::from_triangles(lats_rad, lons_rad, tris).map_err(error_to_py)?;
                return Ok(NablaGrid::UnstructuredMesh(mesh));
            }
            if let Some(q_obj) = quads_opt {
                let q_flat = extract_u32_2d(py, &q_obj, 4, "quads")?;
                let quads: Vec<[u32; 4]> = (0..q_flat.len() / 4)
                    .map(|i| {
                        [
                            q_flat[4 * i],
                            q_flat[4 * i + 1],
                            q_flat[4 * i + 2],
                            q_flat[4 * i + 3],
                        ]
                    })
                    .collect();
                let mesh = FeMesh::from_quads(lats_rad, lons_rad, quads).map_err(error_to_py)?;
                return Ok(NablaGrid::UnstructuredMesh(mesh));
            }
            Ok(NablaGrid::UnstructuredPoints { lats_rad, lons_rad })
        }
        other => Err(PyValueError::new_err(format!(
            "unsupported nabla grid_spec kind {other:?}"
        ))),
    }
}

fn validate_batch_shape(shape: &[usize], npoints: usize, label: &str) -> PyResult<(usize, bool)> {
    match shape {
        [np] if *np == npoints => Ok((1_usize, true)),
        [nf, np] if *np == npoints => Ok((*nf, false)),
        _ => Err(PyValueError::new_err(format!(
            "{label} shape {shape:?} does not match grid npoints {npoints}"
        ))),
    }
}

fn gradient_typed<'py, T: Element + FullposFloat>(
    py: Python<'py>,
    values: &Bound<'py, PyAny>,
    grid: NablaGrid,
    src_mask: Option<&Bound<'py, PyAny>>,
    options: NablaOptions,
    dtype_name: &str,
) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>)> {
    let val_b = borrow_nd_c::<T>(py, values, dtype_name)?;
    let npoints = grid.npoints();
    let (nfields, is_1d) = validate_batch_shape(val_b.shape(), npoints, "values")?;
    let mask_b = borrow_optional_mask(py, src_mask, nfields, npoints)?;
    let mask_s = mask_b.as_ref().map(BorrowedNdC::as_slice);
    let val_s = val_b.as_slice();
    let (gx, gy) = py
        .detach(|| {
            let plan = global_nabla_cache().get_or_build(&grid)?;
            plan.gradient_batch(val_s, nfields, mask_s, options)
        })
        .map_err(error_to_py)?;
    if is_1d {
        Ok((into_pyarray1(py, gx), into_pyarray1(py, gy)))
    } else {
        Ok((
            into_c_pyarray2(py, gx, nfields, npoints)?,
            into_c_pyarray2(py, gy, nfields, npoints)?,
        ))
    }
}

#[allow(clippy::too_many_arguments)]
fn div_or_curl_typed<'py, T: Element + FullposFloat>(
    py: Python<'py>,
    u: &Bound<'py, PyAny>,
    v: &Bound<'py, PyAny>,
    grid: NablaGrid,
    src_mask: Option<&Bound<'py, PyAny>>,
    options: NablaOptions,
    curl_mode: bool,
    dtype_name: &str,
) -> PyResult<Bound<'py, PyAny>> {
    let u_b = borrow_nd_c::<T>(py, u, dtype_name)?;
    let v_b = borrow_nd_c::<T>(py, v, dtype_name)?;
    if v_b.shape() != u_b.shape() {
        return Err(PyValueError::new_err(format!(
            "u shape {:?} must match v shape {:?}",
            u_b.shape(),
            v_b.shape()
        )));
    }
    let npoints = grid.npoints();
    let (nfields, is_1d) = validate_batch_shape(u_b.shape(), npoints, "vector component")?;
    let mask_b = borrow_optional_mask(py, src_mask, nfields, npoints)?;
    let mask_s = mask_b.as_ref().map(BorrowedNdC::as_slice);
    let u_s = u_b.as_slice();
    let v_s = v_b.as_slice();
    let out = py
        .detach(|| {
            let plan = global_nabla_cache().get_or_build(&grid)?;
            if curl_mode {
                plan.curl_batch(u_s, v_s, nfields, mask_s, options)
            } else {
                plan.divergence_batch(u_s, v_s, nfields, mask_s, options)
            }
        })
        .map_err(error_to_py)?;
    if is_1d {
        Ok(into_pyarray1(py, out))
    } else {
        into_c_pyarray2(py, out, nfields, npoints)
    }
}

fn laplacian_typed<'py, T: Element + FullposFloat>(
    py: Python<'py>,
    values: &Bound<'py, PyAny>,
    grid: NablaGrid,
    src_mask: Option<&Bound<'py, PyAny>>,
    options: NablaOptions,
    dtype_name: &str,
) -> PyResult<Bound<'py, PyAny>> {
    let val_b = borrow_nd_c::<T>(py, values, dtype_name)?;
    let npoints = grid.npoints();
    let (nfields, is_1d) = validate_batch_shape(val_b.shape(), npoints, "values")?;
    let mask_b = borrow_optional_mask(py, src_mask, nfields, npoints)?;
    let mask_s = mask_b.as_ref().map(BorrowedNdC::as_slice);
    let val_s = val_b.as_slice();
    let out = py
        .detach(|| {
            let plan = global_nabla_cache().get_or_build(&grid)?;
            plan.laplacian_batch(val_s, nfields, mask_s, options)
        })
        .map_err(error_to_py)?;
    if is_1d {
        Ok(into_pyarray1(py, out))
    } else {
        into_c_pyarray2(py, out, nfields, npoints)
    }
}

/// Spherical finite-volume horizontal gradient `(df_dx, df_dy)` on any supported grid.
#[pyfunction]
#[pyo3(signature = (
    values,
    grid_spec,
    *,
    src_mask=None,
    poles_missing_values=false,
    radius=RA
))]
fn nabla_gradient_batch<'py>(
    py: Python<'py>,
    values: &Bound<'py, PyAny>,
    grid_spec: &Bound<'py, PyDict>,
    src_mask: Option<&Bound<'py, PyAny>>,
    poles_missing_values: bool,
    radius: f64,
) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>)> {
    let options = NablaOptions {
        radius,
        poles_missing_values,
    };
    options.validate().map_err(error_to_py)?;
    let grid = parse_nabla_grid(py, grid_spec)?;
    if is_f32_array(values) {
        gradient_typed::<f32>(py, values, grid, src_mask, options, "float32")
    } else {
        gradient_typed::<f64>(py, values, grid, src_mask, options, "float64")
    }
}

/// Spherical finite-volume horizontal divergence `div(u, v)` on any supported grid.
#[pyfunction]
#[pyo3(signature = (
    u,
    v,
    grid_spec,
    *,
    src_mask=None,
    poles_missing_values=false,
    radius=RA
))]
fn nabla_divergence_batch<'py>(
    py: Python<'py>,
    u: &Bound<'py, PyAny>,
    v: &Bound<'py, PyAny>,
    grid_spec: &Bound<'py, PyDict>,
    src_mask: Option<&Bound<'py, PyAny>>,
    poles_missing_values: bool,
    radius: f64,
) -> PyResult<Bound<'py, PyAny>> {
    let options = NablaOptions {
        radius,
        poles_missing_values,
    };
    options.validate().map_err(error_to_py)?;
    let grid = parse_nabla_grid(py, grid_spec)?;
    if is_f32_array(u) && is_f32_array(v) {
        div_or_curl_typed::<f32>(py, u, v, grid, src_mask, options, false, "float32")
    } else {
        div_or_curl_typed::<f64>(py, u, v, grid, src_mask, options, false, "float64")
    }
}

/// Spherical finite-volume vertical curl / relative vorticity `curl(u, v)` on any supported grid.
#[pyfunction]
#[pyo3(signature = (
    u,
    v,
    grid_spec,
    *,
    src_mask=None,
    poles_missing_values=false,
    radius=RA
))]
fn nabla_curl_batch<'py>(
    py: Python<'py>,
    u: &Bound<'py, PyAny>,
    v: &Bound<'py, PyAny>,
    grid_spec: &Bound<'py, PyDict>,
    src_mask: Option<&Bound<'py, PyAny>>,
    poles_missing_values: bool,
    radius: f64,
) -> PyResult<Bound<'py, PyAny>> {
    let options = NablaOptions {
        radius,
        poles_missing_values,
    };
    options.validate().map_err(error_to_py)?;
    let grid = parse_nabla_grid(py, grid_spec)?;
    if is_f32_array(u) && is_f32_array(v) {
        div_or_curl_typed::<f32>(py, u, v, grid, src_mask, options, true, "float32")
    } else {
        div_or_curl_typed::<f64>(py, u, v, grid, src_mask, options, true, "float64")
    }
}

/// Spherical finite-volume scalar Laplacian `nabla^2 f` on any supported grid.
#[pyfunction]
#[pyo3(signature = (
    values,
    grid_spec,
    *,
    src_mask=None,
    poles_missing_values=false,
    radius=RA
))]
fn nabla_laplacian_batch<'py>(
    py: Python<'py>,
    values: &Bound<'py, PyAny>,
    grid_spec: &Bound<'py, PyDict>,
    src_mask: Option<&Bound<'py, PyAny>>,
    poles_missing_values: bool,
    radius: f64,
) -> PyResult<Bound<'py, PyAny>> {
    let options = NablaOptions {
        radius,
        poles_missing_values,
    };
    options.validate().map_err(error_to_py)?;
    let grid = parse_nabla_grid(py, grid_spec)?;
    if is_f32_array(values) {
        laplacian_typed::<f32>(py, values, grid, src_mask, options, "float32")
    } else {
        laplacian_typed::<f64>(py, values, grid, src_mask, options, "float64")
    }
}

/// Register the 4 spherical finite-volume Nabla operators onto `fullpos._fullpos_rs`.
pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(nabla_gradient_batch, m)?)?;
    m.add_function(wrap_pyfunction!(nabla_divergence_batch, m)?)?;
    m.add_function(wrap_pyfunction!(nabla_curl_batch, m)?)?;
    m.add_function(wrap_pyfunction!(nabla_laplacian_batch, m)?)?;
    Ok(())
}
