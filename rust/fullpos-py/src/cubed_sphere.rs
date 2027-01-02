//! PyO3 bindings for Pure-Rust 6-panel gnomonic Cubed-Sphere geometry,
//! watertight dual connectivity, and exact spherical conservative remapping.

use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};

use fullpos_core::constants::RA;
use fullpos_core::{HealpixGridSpec, HealpixOrder};
use fullpos_horizontal::{
    apply_csr_batch, global_cubed_sphere_conservative_cache, ConservativeGrid, CubedSphereLayout,
    CubedSphereOrConservative, CubedSphereSpec, MissingValueMode,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

use crate::ffi::{
    borrow_1d, borrow_nd_c, borrow_nonneg_usize_1d, borrow_opt_nd_c, dispatch_f32_f64,
    extract_opt_1d_f64, extract_opt_f64, extract_req_nonneg_usize, into_c_pyarray3, into_pyarray1,
    into_pyarray_dyn, is_f32_ndarray, value_err, BufND, FfiFloat,
};
use crate::horizontal::parse_missing_value_mode;
use crate::{detach_scoped, error_to_py};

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
    let quad = detach_scoped(py, || fullpos_spectral::sugaw(nlat)).map_err(error_to_py)?;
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
            let n_obj = spec
                .get_item("n")?
                .ok_or_else(|| PyValueError::new_err("cubed_sphere requires 'n'"))?;
            let n = extract_req_nonneg_usize(&n_obj, "n")?;
            let layout_str: String = match spec.get_item("layout")?.filter(|v| !v.is_none()) {
                Some(v) => v.extract()?,
                None => "equiangular".to_string(),
            };
            let earth_radius =
                extract_opt_f64(spec.get_item("earth_radius")?.as_ref(), "earth_radius")?
                    .unwrap_or(RA);
            let layout = CubedSphereLayout::parse(&layout_str).map_err(error_to_py)?;
            let cs = CubedSphereSpec::new(n, layout, earth_radius).map_err(error_to_py)?;
            Ok(CubedSphereOrConservative::CubedSphere(cs))
        }
        "healpix" => {
            let nside_obj = spec
                .get_item("nside")?
                .ok_or_else(|| PyValueError::new_err("healpix requires 'nside'"))?;
            let nside = extract_req_nonneg_usize(&nside_obj, "nside")?;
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
            let lats_rad = borrow_1d::<f64>(py, &lats_obj, "lats_rad", "float64")?
                .as_slice()
                .to_vec();
            let nloen = borrow_nonneg_usize_1d(py, &nloen_obj, "nloen", false)?;
            let lon0_rad =
                extract_opt_f64(spec.get_item("lon0_rad")?.as_ref(), "lon0_rad")?.unwrap_or(0.0);
            let lat_bounds_rad = extract_opt_1d_f64(
                py,
                spec.get_item("lat_bounds_rad")?.as_ref(),
                "lat_bounds_rad",
            )?
            .map(|b| b.as_slice().to_vec());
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
            let lats_rad = borrow_1d::<f64>(py, &lats_obj, "lats_rad", "float64")?
                .as_slice()
                .to_vec();
            let lons_rad = borrow_1d::<f64>(py, &lons_obj, "lons_rad", "float64")?
                .as_slice()
                .to_vec();
            let lat_bounds_rad = extract_opt_1d_f64(
                py,
                spec.get_item("lat_bounds_rad")?.as_ref(),
                "lat_bounds_rad",
            )?
            .map(|b| b.as_slice().to_vec());
            let lon_bounds_rad = extract_opt_1d_f64(
                py,
                spec.get_item("lon_bounds_rad")?.as_ref(),
                "lon_bounds_rad",
            )?
            .map(|b| b.as_slice().to_vec());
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
    n: crate::ffi::StrictUsize,
    layout: &str,
    #[pyo3(from_py_with = crate::ffi::extract_strict_f64)] earth_radius: f64,
) -> PyResult<Bound<'py, PyDict>> {
    let n = n.0;
    let layout_enum = CubedSphereLayout::parse(layout).map_err(error_to_py)?;
    let spec = CubedSphereSpec::new(n, layout_enum, earth_radius).map_err(error_to_py)?;
    let geom = detach_scoped(py, move || spec.geometry()).map_err(error_to_py)?;
    let np = n + 1;
    let dict = PyDict::new(py);
    for (key, buf, dim) in [
        ("lats_deg", geom.lats_deg, n),
        ("lons_deg", geom.lons_deg, n),
        ("lats_rad", geom.lats_rad, n),
        ("lons_rad", geom.lons_rad, n),
        ("corner_lats_deg", geom.corner_lats_deg, np),
        ("corner_lons_deg", geom.corner_lons_deg, np),
        ("cell_areas_sr", geom.cell_areas_sr, n),
        ("cell_areas_m2", geom.cell_areas_m2, n),
    ] {
        dict.set_item(key, into_c_pyarray3(py, buf, 6, dim, dim)?)?;
    }
    Ok(dict)
}

/// Return exact spherical cell solid angles `(6, n, n)` [steradians] for a `CubedSphereGrid`.
#[pyfunction]
#[pyo3(signature = (n, layout="equiangular", earth_radius=RA))]
fn cubed_sphere_cell_areas_sr<'py>(
    py: Python<'py>,
    n: crate::ffi::StrictUsize,
    layout: &str,
    #[pyo3(from_py_with = crate::ffi::extract_strict_f64)] earth_radius: f64,
) -> PyResult<Bound<'py, PyAny>> {
    let n = n.0;
    let layout_enum = CubedSphereLayout::parse(layout).map_err(error_to_py)?;
    let spec = CubedSphereSpec::new(n, layout_enum, earth_radius).map_err(error_to_py)?;
    let areas = detach_scoped(py, move || spec.cell_areas_sr());
    into_c_pyarray3(py, areas, 6, n, n)
}

/// Return watertight 6-panel dual mesh CSR connectivity `(cell_offsets, cell_vertices)` over cell centers.
#[pyfunction]
#[pyo3(signature = (n, layout="equiangular", earth_radius=RA))]
fn cubed_sphere_dual_connectivity<'py>(
    py: Python<'py>,
    n: crate::ffi::StrictUsize,
    layout: &str,
    #[pyo3(from_py_with = crate::ffi::extract_strict_f64)] earth_radius: f64,
) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>)> {
    let n = n.0;
    let layout_enum = CubedSphereLayout::parse(layout).map_err(error_to_py)?;
    let spec = CubedSphereSpec::new(n, layout_enum, earth_radius).map_err(error_to_py)?;
    let (offsets, vertices) =
        detach_scoped(py, move || spec.dual_connectivity()).map_err(error_to_py)?;
    Ok((into_pyarray1(py, offsets), into_pyarray1(py, vertices)))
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
    let csr = detach_scoped(py, move || {
        global_cubed_sphere_conservative_cache().get_or_build(&src, &tgt)
    })
    .map_err(error_to_py)?;
    let rp = into_pyarray1(py, csr.row_ptr.clone());
    let ci = into_pyarray1(py, csr.col_idx.clone());
    let ws = into_pyarray1(py, csr.weights.clone());
    Ok((rp, ci, ws, (csr.n_tgt, csr.n_src)))
}

fn apply_cs_cons_typed<'py, T: FfiFloat>(
    py: Python<'py>,
    values: &Bound<'py, PyAny>,
    src: &CubedSphereOrConservative,
    tgt: &CubedSphereOrConservative,
    src_mask: Option<&Bound<'py, PyAny>>,
    missing_mode: MissingValueMode,
) -> PyResult<Bound<'py, PyAny>> {
    let val_b = borrow_nd_c::<T>(py, values, "values", T::DTYPE_NAME)?;
    let n_src = src.npoints();
    let n_tgt = tgt.npoints();
    let shape = val_b.shape().to_vec();
    let (nfields, out_shape): (usize, Vec<usize>) = match shape.as_slice() {
        [ns] if *ns == n_src => (1, vec![n_tgt]),
        [nf, ns] if *ns == n_src => (*nf, vec![*nf, n_tgt]),
        _ => {
            return Err(value_err(format!(
                "apply_cubed_sphere_conservative_batch expects (n_src={n_src},) or (nfields, {n_src}), got {shape:?}"
            )));
        }
    };

    let mask_b = borrow_opt_nd_c::<bool>(py, src_mask, "src_mask", "bool")?;
    if let Some(mb) = &mask_b {
        let mshape = mb.shape();
        let ok = match mshape {
            [ns] => *ns == n_src,
            [nf, ns] => *nf == nfields && *ns == n_src,
            _ => false,
        };
        if !ok {
            return Err(value_err(format!(
                "src_mask shape {mshape:?} must match ({n_src},) or ({nfields}, {n_src})"
            )));
        }
    }

    if nfields == 0 {
        return into_pyarray_dyn(py, Vec::<T>::new(), &out_shape);
    }

    let val_s = val_b.as_slice();
    let mask_s = mask_b.as_ref().map(BufND::as_slice);
    let out = detach_scoped(py, || {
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
    into_pyarray_dyn(py, out, &out_shape)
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
    dispatch_f32_f64!(
        is_f32_ndarray(py, values),
        apply_cs_cons_typed,
        (py, values, &src, &tgt, src_mask, mode)
    )
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(cubed_sphere_geometry, m)?)?;
    m.add_function(wrap_pyfunction!(cubed_sphere_cell_areas_sr, m)?)?;
    m.add_function(wrap_pyfunction!(cubed_sphere_dual_connectivity, m)?)?;
    m.add_function(wrap_pyfunction!(csr_extract_cubed_sphere_conservative, m)?)?;
    m.add_function(wrap_pyfunction!(apply_cubed_sphere_conservative_batch, m)?)?;
    Ok(())
}
