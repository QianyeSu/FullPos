//! PyO3 bindings for Pure-Rust ECMWF `MIR` `NablaFilter` / `Atlas` `fvm::Nabla`
//! spherical finite-volume differential operators (`nabla_gradient_batch`,
//! `nabla_divergence_batch`, `nabla_curl_batch`, `nabla_laplacian_batch`).

use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};

use fullpos_core::constants::RA;
use fullpos_core::{HealpixGridSpec, HealpixOrder};
use fullpos_horizontal::{global_nabla_cache, FeMesh, NablaGrid, NablaOptions, NablaPlan};
use numpy::{PyReadonlyArray2, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

use crate::ffi::{
    borrow_1d, borrow_nd_c, borrow_nonneg_usize_1d, borrow_optional_bool_mask_batch,
    coerce_contiguous, dispatch_f32_f64, into_pyarray_1d_or_2d, is_f32_ndarray, BufBoolMask,
    FfiFloat,
};
use crate::{detach_scoped, error_to_py};

fn borrow_optional_mask<'py>(
    py: Python<'py>,
    raw: Option<&Bound<'py, PyAny>>,
    nfields: usize,
    npoints: usize,
) -> PyResult<Option<BufBoolMask<'py>>> {
    borrow_optional_bool_mask_batch(py, raw, nfields, npoints, "src_mask")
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

fn extract_u32_2d(
    py: Python<'_>,
    obj: &Bound<'_, PyAny>,
    expected_cols: usize,
    name: &str,
) -> PyResult<Vec<u32>> {
    let coerced = coerce_contiguous(py, obj, "uint32", false)?;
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
            let lats_rad = borrow_1d::<f64>(py, &lats_obj, "lats_rad", "float64")?
                .as_slice()
                .to_vec();
            let nlon: usize = nlon_obj.extract()?;
            let lon0_rad: f64 = match spec.get_item("lon0_rad")?.filter(|v| !v.is_none()) {
                Some(v) => v.extract()?,
                None => 0.0,
            };
            let lat_bounds_rad = match spec.get_item("lat_bounds_rad")?.filter(|v| !v.is_none()) {
                Some(v) => Some(
                    borrow_1d::<f64>(py, &v, "lat_bounds_rad", "float64")?
                        .as_slice()
                        .to_vec(),
                ),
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
            let lats_rad = borrow_1d::<f64>(py, &lats_obj, "lats_rad", "float64")?
                .as_slice()
                .to_vec();
            let nloen = borrow_nonneg_usize_1d(py, &nloen_obj, "nloen", false)?;
            let lon0_rad: f64 = match spec.get_item("lon0_rad")?.filter(|v| !v.is_none()) {
                Some(v) => v.extract()?,
                None => 0.0,
            };
            let lat_bounds_rad = match spec.get_item("lat_bounds_rad")?.filter(|v| !v.is_none()) {
                Some(v) => Some(
                    borrow_1d::<f64>(py, &v, "lat_bounds_rad", "float64")?
                        .as_slice()
                        .to_vec(),
                ),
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
            let lats_rad = borrow_1d::<f64>(py, &lats_obj, "lats_rad", "float64")?
                .as_slice()
                .to_vec();
            let lons_rad = borrow_1d::<f64>(py, &lons_obj, "lons_rad", "float64")?
                .as_slice()
                .to_vec();
            let lat_bounds_rad = match spec.get_item("lat_bounds_rad")?.filter(|v| !v.is_none()) {
                Some(v) => Some(
                    borrow_1d::<f64>(py, &v, "lat_bounds_rad", "float64")?
                        .as_slice()
                        .to_vec(),
                ),
                None => None,
            };
            let lon_bounds_rad = match spec.get_item("lon_bounds_rad")?.filter(|v| !v.is_none()) {
                Some(v) => Some(
                    borrow_1d::<f64>(py, &v, "lon_bounds_rad", "float64")?
                        .as_slice()
                        .to_vec(),
                ),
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
            let lats_rad = borrow_1d::<f64>(py, &lats_obj, "lats_rad", "float64")?
                .as_slice()
                .to_vec();
            let lons_rad = borrow_1d::<f64>(py, &lons_obj, "lons_rad", "float64")?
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
            let lats_rad = borrow_1d::<f64>(py, &lats_obj, "lats_rad", "float64")?
                .as_slice()
                .to_vec();
            let lons_rad = borrow_1d::<f64>(py, &lons_obj, "lons_rad", "float64")?
                .as_slice()
                .to_vec();

            let tris_opt = spec.get_item("triangles")?.filter(|v| !v.is_none());
            let quads_opt = spec.get_item("quads")?.filter(|v| !v.is_none());
            let off_opt = spec.get_item("cell_offsets")?.filter(|v| !v.is_none());
            let vert_opt = spec.get_item("cell_vertices")?.filter(|v| !v.is_none());

            if let (Some(off), Some(vert)) = (off_opt, vert_opt) {
                let offsets = borrow_1d::<u32>(py, &off, "cell_offsets", "uint32")?
                    .as_slice()
                    .to_vec();
                let vertices = borrow_1d::<u32>(py, &vert, "cell_vertices", "uint32")?
                    .as_slice()
                    .to_vec();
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

fn parse_nabla_args(
    py: Python<'_>,
    grid_spec: &Bound<'_, PyDict>,
    poles_missing_values: bool,
    radius: f64,
) -> PyResult<(NablaGrid, NablaOptions)> {
    let options = NablaOptions {
        radius,
        poles_missing_values,
    };
    options.validate().map_err(error_to_py)?;
    let grid = parse_nabla_grid(py, grid_spec)?;
    Ok((grid, options))
}

fn validate_batch_shape(shape: &[usize], npoints: usize, label: &str) -> PyResult<(usize, usize)> {
    match shape {
        [np] if *np == npoints => Ok((1_usize, 1)),
        [nf, np] if *np == npoints => Ok((*nf, 2)),
        _ => Err(PyValueError::new_err(format!(
            "{label} shape {shape:?} does not match grid npoints {npoints}"
        ))),
    }
}

trait NablaDispatch: FfiFloat {
    fn gradient(
        plan: &NablaPlan,
        v: &[Self],
        nf: usize,
        m: Option<&[bool]>,
        o: NablaOptions,
    ) -> fullpos_core::Result<(Vec<Self>, Vec<Self>)>;
    fn divergence(
        plan: &NablaPlan,
        u: &[Self],
        v: &[Self],
        nf: usize,
        m: Option<&[bool]>,
        o: NablaOptions,
    ) -> fullpos_core::Result<Vec<Self>>;
    fn curl(
        plan: &NablaPlan,
        u: &[Self],
        v: &[Self],
        nf: usize,
        m: Option<&[bool]>,
        o: NablaOptions,
    ) -> fullpos_core::Result<Vec<Self>>;
    fn laplacian(
        plan: &NablaPlan,
        v: &[Self],
        nf: usize,
        m: Option<&[bool]>,
        o: NablaOptions,
    ) -> fullpos_core::Result<Vec<Self>>;
}

macro_rules! impl_nabla_dispatch {
    ($T:ty, $g:ident, $d:ident, $c:ident, $l:ident) => {
        impl NablaDispatch for $T {
            fn gradient(
                p: &NablaPlan,
                v: &[$T],
                nf: usize,
                m: Option<&[bool]>,
                o: NablaOptions,
            ) -> fullpos_core::Result<(Vec<$T>, Vec<$T>)> {
                p.$g(v, nf, m, o)
            }
            fn divergence(
                p: &NablaPlan,
                u: &[$T],
                v: &[$T],
                nf: usize,
                m: Option<&[bool]>,
                o: NablaOptions,
            ) -> fullpos_core::Result<Vec<$T>> {
                p.$d(u, v, nf, m, o)
            }
            fn curl(
                p: &NablaPlan,
                u: &[$T],
                v: &[$T],
                nf: usize,
                m: Option<&[bool]>,
                o: NablaOptions,
            ) -> fullpos_core::Result<Vec<$T>> {
                p.$c(u, v, nf, m, o)
            }
            fn laplacian(
                p: &NablaPlan,
                v: &[$T],
                nf: usize,
                m: Option<&[bool]>,
                o: NablaOptions,
            ) -> fullpos_core::Result<Vec<$T>> {
                p.$l(v, nf, m, o)
            }
        }
    };
}

impl_nabla_dispatch!(
    f32,
    gradient_batch_f32,
    divergence_batch_f32,
    curl_batch_f32,
    laplacian_batch_f32
);
impl_nabla_dispatch!(
    f64,
    gradient_batch_f64,
    divergence_batch_f64,
    curl_batch_f64,
    laplacian_batch_f64
);

fn gradient_typed<'py, T: NablaDispatch>(
    py: Python<'py>,
    values: &Bound<'py, PyAny>,
    grid: NablaGrid,
    src_mask: Option<&Bound<'py, PyAny>>,
    options: NablaOptions,
) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>)> {
    let val_b = borrow_nd_c::<T>(py, values, "values", T::DTYPE_NAME)?;
    let npoints = grid.npoints();
    let (nfields, ndim) = validate_batch_shape(val_b.shape(), npoints, "values")?;
    let mask_b = borrow_optional_mask(py, src_mask, nfields, npoints)?;
    let mask_s = mask_b.as_ref().map(BufBoolMask::as_slice);
    let val_s = val_b.as_slice();
    let (gx, gy) = detach_scoped(py, || {
        let plan = global_nabla_cache().get_or_build(&grid)?;
        T::gradient(&plan, val_s, nfields, mask_s, options)
    })
    .map_err(error_to_py)?;
    Ok((
        into_pyarray_1d_or_2d(py, gx, ndim, nfields, npoints)?,
        into_pyarray_1d_or_2d(py, gy, ndim, nfields, npoints)?,
    ))
}

#[allow(clippy::too_many_arguments)]
fn div_or_curl_typed<'py, T: NablaDispatch>(
    py: Python<'py>,
    u: &Bound<'py, PyAny>,
    v: &Bound<'py, PyAny>,
    grid: NablaGrid,
    src_mask: Option<&Bound<'py, PyAny>>,
    options: NablaOptions,
    curl_mode: bool,
) -> PyResult<Bound<'py, PyAny>> {
    let u_b = borrow_nd_c::<T>(py, u, "u", T::DTYPE_NAME)?;
    let v_b = borrow_nd_c::<T>(py, v, "v", T::DTYPE_NAME)?;
    if v_b.shape() != u_b.shape() {
        return Err(PyValueError::new_err(format!(
            "u shape {:?} must match v shape {:?}",
            u_b.shape(),
            v_b.shape()
        )));
    }
    let npoints = grid.npoints();
    let (nfields, ndim) = validate_batch_shape(u_b.shape(), npoints, "vector component")?;
    let mask_b = borrow_optional_mask(py, src_mask, nfields, npoints)?;
    let mask_s = mask_b.as_ref().map(BufBoolMask::as_slice);
    let u_s = u_b.as_slice();
    let v_s = v_b.as_slice();
    let out = detach_scoped(py, || {
        let plan = global_nabla_cache().get_or_build(&grid)?;
        if curl_mode {
            T::curl(&plan, u_s, v_s, nfields, mask_s, options)
        } else {
            T::divergence(&plan, u_s, v_s, nfields, mask_s, options)
        }
    })
    .map_err(error_to_py)?;
    into_pyarray_1d_or_2d(py, out, ndim, nfields, npoints)
}

fn laplacian_typed<'py, T: NablaDispatch>(
    py: Python<'py>,
    values: &Bound<'py, PyAny>,
    grid: NablaGrid,
    src_mask: Option<&Bound<'py, PyAny>>,
    options: NablaOptions,
) -> PyResult<Bound<'py, PyAny>> {
    let val_b = borrow_nd_c::<T>(py, values, "values", T::DTYPE_NAME)?;
    let npoints = grid.npoints();
    let (nfields, ndim) = validate_batch_shape(val_b.shape(), npoints, "values")?;
    let mask_b = borrow_optional_mask(py, src_mask, nfields, npoints)?;
    let mask_s = mask_b.as_ref().map(BufBoolMask::as_slice);
    let val_s = val_b.as_slice();
    let out = detach_scoped(py, || {
        let plan = global_nabla_cache().get_or_build(&grid)?;
        T::laplacian(&plan, val_s, nfields, mask_s, options)
    })
    .map_err(error_to_py)?;
    into_pyarray_1d_or_2d(py, out, ndim, nfields, npoints)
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
    let (grid, options) = parse_nabla_args(py, grid_spec, poles_missing_values, radius)?;
    dispatch_f32_f64!(
        is_f32_ndarray(py, values),
        gradient_typed,
        (py, values, grid, src_mask, options)
    )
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
    let (grid, options) = parse_nabla_args(py, grid_spec, poles_missing_values, radius)?;
    dispatch_f32_f64!(
        is_f32_ndarray(py, u) && is_f32_ndarray(py, v),
        div_or_curl_typed,
        (py, u, v, grid, src_mask, options, false)
    )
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
    let (grid, options) = parse_nabla_args(py, grid_spec, poles_missing_values, radius)?;
    dispatch_f32_f64!(
        is_f32_ndarray(py, u) && is_f32_ndarray(py, v),
        div_or_curl_typed,
        (py, u, v, grid, src_mask, options, true)
    )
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
    let (grid, options) = parse_nabla_args(py, grid_spec, poles_missing_values, radius)?;
    dispatch_f32_f64!(
        is_f32_ndarray(py, values),
        laplacian_typed,
        (py, values, grid, src_mask, options)
    )
}

/// Register the 4 spherical finite-volume Nabla operators onto `fullpos._fullpos_rs`.
pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(nabla_gradient_batch, m)?)?;
    m.add_function(wrap_pyfunction!(nabla_divergence_batch, m)?)?;
    m.add_function(wrap_pyfunction!(nabla_curl_batch, m)?)?;
    m.add_function(wrap_pyfunction!(nabla_laplacian_batch, m)?)?;
    Ok(())
}
