//! PyO3 bindings for Pure-Rust 6-panel gnomonic Cubed-Sphere geometry,
//! watertight dual connectivity, and exact spherical conservative remapping.

use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};

use fullpos_core::constants::RA;
use fullpos_core::{FullposFloat, HealpixGridSpec, HealpixOrder};
use fullpos_horizontal::{
    apply_csr_batch, global_cubed_sphere_conservative_cache, ConservativeGrid, CubedSphereLayout,
    CubedSphereOrConservative, CubedSphereSpec, MissingValueMode,
};
use numpy::ndarray::{Array1, Array3, ArrayD, IxDyn, ShapeBuilder};
use numpy::{
    Element, IntoPyArray, PyArray1, PyReadonlyArray1, PyReadonlyArrayDyn, PyUntypedArrayMethods,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

use crate::error_to_py;
use crate::horizontal::parse_missing_value_mode;

struct Borrowed1D<'py, T: Element> {
    arr: Option<PyReadonlyArray1<'py, T>>,
    owned: Vec<T>,
}

impl<'py, T: Element + Copy> Borrowed1D<'py, T> {
    fn as_slice(&self) -> &[T] {
        if let Some(arr) = &self.arr {
            arr.as_slice()
                .expect("ZeroCopy 1D borrow verified C-contiguous")
        } else {
            self.owned.as_slice()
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
            return Ok(Borrowed1D {
                arr: Some(arr),
                owned: Vec::new(),
            });
        }
        return Ok(Borrowed1D {
            arr: None,
            owned: arr.as_array().iter().copied().collect(),
        });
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
        Ok(Borrowed1D {
            arr: Some(arr),
            owned: Vec::new(),
        })
    } else {
        Ok(Borrowed1D {
            arr: None,
            owned: arr.as_array().iter().copied().collect(),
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

fn into_c_pyarray3<'py, T: Element>(
    py: Python<'py>,
    data: Vec<T>,
    d0: usize,
    d1: usize,
    d2: usize,
) -> PyResult<Bound<'py, PyAny>> {
    let arr = Array3::from_shape_vec((d0, d1, d2).set_f(false), data)
        .map_err(|e| PyValueError::new_err(format!("shape ({d0}, {d1}, {d2}) error: {e}")))?;
    Ok(arr.into_pyarray(py).into_any())
}

fn into_c_pyarray_nd<'py, T: Element>(
    py: Python<'py>,
    data: Vec<T>,
    shape: &[usize],
) -> PyResult<Bound<'py, PyAny>> {
    let arr = ArrayD::from_shape_vec(IxDyn(shape), data)
        .map_err(|e| PyValueError::new_err(format!("output shape error: {e}")))?;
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

fn parse_cs_or_conservative_grid(
    py: Python<'_>,
    spec: &Bound<'_, PyDict>,
) -> PyResult<CubedSphereOrConservative> {
    let kind_obj = spec
        .get_item("kind")?
        .ok_or_else(|| PyValueError::new_err("grid_spec dict requires 'kind'"))?;
    let kind: String = kind_obj.extract()?;
    match kind.trim().to_ascii_lowercase().as_str() {
        "cubed_sphere" => {
            let n: usize = spec
                .get_item("n")?
                .ok_or_else(|| PyValueError::new_err("cubed_sphere requires 'n'"))?
                .extract()?;
            let layout_str: String = match spec.get_item("layout")?.filter(|v| !v.is_none()) {
                Some(v) => v.extract()?,
                None => "equiangular".to_string(),
            };
            let earth_radius: f64 = match spec.get_item("earth_radius")?.filter(|v| !v.is_none()) {
                Some(v) => v.extract()?,
                None => RA,
            };
            let layout = CubedSphereLayout::parse(&layout_str).map_err(error_to_py)?;
            let cs = CubedSphereSpec::new(n, layout, earth_radius).map_err(error_to_py)?;
            Ok(CubedSphereOrConservative::CubedSphere(cs))
        }
        "healpix" => {
            let nside: usize = spec
                .get_item("nside")?
                .ok_or_else(|| PyValueError::new_err("healpix requires 'nside'"))?
                .extract()?;
            let order_str: String = match spec.get_item("order")?.filter(|v| !v.is_none()) {
                Some(v) => v.extract()?,
                None => "ring".to_string(),
            };
            let order = HealpixOrder::parse(&order_str).map_err(error_to_py)?;
            let hp = HealpixGridSpec::new(nside, order).map_err(error_to_py)?;
            Ok(CubedSphereOrConservative::Conservative(
                ConservativeGrid::Healpix(hp),
            ))
        }
        "gaussian" => {
            let lats_obj = spec
                .get_item("lats_rad")?
                .ok_or_else(|| PyValueError::new_err("gaussian requires 'lats_rad'"))?;
            let nloen_obj = spec
                .get_item("nloen")?
                .ok_or_else(|| PyValueError::new_err("gaussian requires 'nloen'"))?;
            let lats_rad = borrow_1d::<f64>(py, &lats_obj, "float64")?
                .as_slice()
                .to_vec();
            let nloen_i64 = borrow_1d::<i64>(py, &nloen_obj, "int64")?;
            let mut nloen = Vec::with_capacity(nloen_i64.as_slice().len());
            for (j, &val) in nloen_i64.as_slice().iter().enumerate() {
                if val <= 0 {
                    return Err(PyValueError::new_err(format!(
                        "nloen[{j}] must be positive, got {val}"
                    )));
                }
                nloen.push(val as usize);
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
                    let w = get_gauss_weights(py, lats_rad.len())?;
                    return Ok(CubedSphereOrConservative::Conservative(
                        ConservativeGrid::from_gaussian_with_weights(lats_rad, nloen, &w, lon0_rad)
                            .map_err(error_to_py)?,
                    ));
                }
            }
            Ok(CubedSphereOrConservative::Conservative(
                ConservativeGrid::GaussianRings {
                    lats_rad,
                    nloen,
                    lon0_rad,
                    lat_bounds_rad,
                },
            ))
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
            Ok(CubedSphereOrConservative::Conservative(
                ConservativeGrid::RegularLatLon {
                    lats_rad,
                    lons_rad,
                    lat_bounds_rad,
                    lon_bounds_rad,
                },
            ))
        }
        other => Err(PyValueError::new_err(format!(
            "unsupported grid kind {other:?}"
        ))),
    }
}

/// Compute 6-panel gnomonic cubed-sphere center coordinates, corner coordinates, and exact cell areas.
#[pyfunction]
#[pyo3(signature = (n, layout="equiangular", earth_radius=RA))]
fn cubed_sphere_geometry<'py>(
    py: Python<'py>,
    n: usize,
    layout: &str,
    earth_radius: f64,
) -> PyResult<Bound<'py, PyDict>> {
    let layout_enum = CubedSphereLayout::parse(layout).map_err(error_to_py)?;
    let spec = CubedSphereSpec::new(n, layout_enum, earth_radius).map_err(error_to_py)?;
    let geom = py.detach(move || spec.geometry()).map_err(error_to_py)?;
    let np = n + 1;
    let dict = PyDict::new(py);
    dict.set_item("lats_deg", into_c_pyarray3(py, geom.lats_deg, 6, n, n)?)?;
    dict.set_item("lons_deg", into_c_pyarray3(py, geom.lons_deg, 6, n, n)?)?;
    dict.set_item("lats_rad", into_c_pyarray3(py, geom.lats_rad, 6, n, n)?)?;
    dict.set_item("lons_rad", into_c_pyarray3(py, geom.lons_rad, 6, n, n)?)?;
    dict.set_item(
        "corner_lats_deg",
        into_c_pyarray3(py, geom.corner_lats_deg, 6, np, np)?,
    )?;
    dict.set_item(
        "corner_lons_deg",
        into_c_pyarray3(py, geom.corner_lons_deg, 6, np, np)?,
    )?;
    dict.set_item(
        "cell_areas_sr",
        into_c_pyarray3(py, geom.cell_areas_sr, 6, n, n)?,
    )?;
    dict.set_item(
        "cell_areas_m2",
        into_c_pyarray3(py, geom.cell_areas_m2, 6, n, n)?,
    )?;
    Ok(dict)
}

/// Return exact spherical cell solid angles `(6, n, n)` [steradians] for a `CubedSphereGrid`.
#[pyfunction]
#[pyo3(signature = (n, layout="equiangular", earth_radius=RA))]
fn cubed_sphere_cell_areas_sr<'py>(
    py: Python<'py>,
    n: usize,
    layout: &str,
    earth_radius: f64,
) -> PyResult<Bound<'py, PyAny>> {
    let layout_enum = CubedSphereLayout::parse(layout).map_err(error_to_py)?;
    let spec = CubedSphereSpec::new(n, layout_enum, earth_radius).map_err(error_to_py)?;
    let areas = py.detach(move || spec.cell_areas_sr());
    into_c_pyarray3(py, areas, 6, n, n)
}

/// Return watertight 6-panel dual mesh CSR connectivity `(cell_offsets, cell_vertices)` over cell centers.
#[pyfunction]
#[pyo3(signature = (n, layout="equiangular", earth_radius=RA))]
fn cubed_sphere_dual_connectivity<'py>(
    py: Python<'py>,
    n: usize,
    layout: &str,
    earth_radius: f64,
) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>)> {
    let layout_enum = CubedSphereLayout::parse(layout).map_err(error_to_py)?;
    let spec = CubedSphereSpec::new(n, layout_enum, earth_radius).map_err(error_to_py)?;
    let (offsets, vertices) = py
        .detach(move || spec.dual_connectivity())
        .map_err(error_to_py)?;
    Ok((
        PyArray1::from_vec(py, offsets).into_any(),
        PyArray1::from_vec(py, vertices).into_any(),
    ))
}

/// Extract exact conservative CSR buffers `(row_ptr, col_idx, weights, (n_tgt, n_src))`
/// involving at least one `CubedSphere` grid.
#[pyfunction]
#[allow(clippy::type_complexity)]
fn csr_extract_cubed_sphere_conservative<'py>(
    py: Python<'py>,
    source_spec: &Bound<'py, PyDict>,
    target_spec: &Bound<'py, PyDict>,
) -> PyResult<(
    Bound<'py, PyAny>,
    Bound<'py, PyAny>,
    Bound<'py, PyAny>,
    (usize, usize),
)> {
    let src = parse_cs_or_conservative_grid(py, source_spec)?;
    let tgt = parse_cs_or_conservative_grid(py, target_spec)?;
    let csr = py
        .detach(move || global_cubed_sphere_conservative_cache().get_or_build(&src, &tgt))
        .map_err(error_to_py)?;
    let rp = Array1::from_vec(csr.row_ptr.clone())
        .into_pyarray(py)
        .into_any();
    let ci = Array1::from_vec(csr.col_idx.clone())
        .into_pyarray(py)
        .into_any();
    let ws = Array1::from_vec(csr.weights.clone())
        .into_pyarray(py)
        .into_any();
    Ok((rp, ci, ws, (csr.n_tgt, csr.n_src)))
}

fn apply_cs_cons_typed<'py, T: Element + FullposFloat>(
    py: Python<'py>,
    values: &Bound<'py, PyAny>,
    src: &CubedSphereOrConservative,
    tgt: &CubedSphereOrConservative,
    src_mask: Option<&Bound<'py, PyAny>>,
    missing_mode: MissingValueMode,
    dtype_name: &str,
) -> PyResult<Bound<'py, PyAny>> {
    let val_b = borrow_nd_c::<T>(py, values, dtype_name)?;
    let n_src = src.npoints();
    let n_tgt = tgt.npoints();
    let shape = val_b.shape().to_vec();
    let (nfields, out_shape): (usize, Vec<usize>) = match shape.as_slice() {
        [ns] if *ns == n_src => (1, vec![n_tgt]),
        [nf, ns] if *ns == n_src => (*nf, vec![*nf, n_tgt]),
        _ => {
            return Err(PyValueError::new_err(format!(
                "apply_cubed_sphere_conservative_batch expects (n_src={n_src},) or (nfields, {n_src}), got {shape:?}"
            )));
        }
    };

    let mask_b = match src_mask.filter(|o| !o.is_none()) {
        Some(obj) => {
            let mb = borrow_nd_c::<bool>(py, obj, "bool")?;
            let mshape = mb.shape();
            let ok = match mshape {
                [ns] => *ns == n_src,
                [nf, ns] => *nf == nfields && *ns == n_src,
                _ => false,
            };
            if !ok {
                return Err(PyValueError::new_err(format!(
                    "src_mask shape {mshape:?} must match ({n_src},) or ({nfields}, {n_src})"
                )));
            }
            Some(mb)
        }
        None => None,
    };

    if nfields == 0 {
        return into_c_pyarray_nd(py, Vec::<T>::new(), &out_shape);
    }

    let val_s = val_b.as_slice();
    let mask_s = mask_b.as_ref().map(BorrowedNdC::as_slice);
    let out = py
        .detach(|| {
            let csr = global_cubed_sphere_conservative_cache().get_or_build(src, tgt)?;
            apply_csr_batch(
                &csr.row_ptr,
                &csr.col_idx,
                &csr.weights,
                n_src,
                val_s,
                nfields,
                mask_s,
                missing_mode,
            )
        })
        .map_err(error_to_py)?;
    into_c_pyarray_nd(py, out, &out_shape)
}

/// Apply cached exact conservative CSR regridding involving a `CubedSphereGrid`.
#[pyfunction]
#[pyo3(signature = (values, source_spec, target_spec, src_mask=None, missing_mode="missing_if_all_missing"))]
fn apply_cubed_sphere_conservative_batch<'py>(
    py: Python<'py>,
    values: &Bound<'py, PyAny>,
    source_spec: &Bound<'py, PyDict>,
    target_spec: &Bound<'py, PyDict>,
    src_mask: Option<&Bound<'py, PyAny>>,
    missing_mode: &str,
) -> PyResult<Bound<'py, PyAny>> {
    let src = parse_cs_or_conservative_grid(py, source_spec)?;
    let tgt = parse_cs_or_conservative_grid(py, target_spec)?;
    let mode = parse_missing_value_mode(missing_mode)?;
    if values.extract::<PyReadonlyArrayDyn<'_, f32>>().is_ok() {
        apply_cs_cons_typed::<f32>(py, values, &src, &tgt, src_mask, mode, "float32")
    } else {
        apply_cs_cons_typed::<f64>(py, values, &src, &tgt, src_mask, mode, "float64")
    }
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(cubed_sphere_geometry, m)?)?;
    m.add_function(wrap_pyfunction!(cubed_sphere_cell_areas_sr, m)?)?;
    m.add_function(wrap_pyfunction!(cubed_sphere_dual_connectivity, m)?)?;
    m.add_function(wrap_pyfunction!(csr_extract_cubed_sphere_conservative, m)?)?;
    m.add_function(wrap_pyfunction!(apply_cubed_sphere_conservative_batch, m)?)?;
    Ok(())
}
