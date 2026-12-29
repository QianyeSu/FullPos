//! PyO3 bindings for Pure-Rust OpenIFS/ARPEGE full tilted & stretched Schmidt
//! conformal spherical harmonic transforms (`RSTRET` / `RLOCEN` / `RMUCEN`).

use fullpos_core::{nspec2_for_truncation, FullposError, GaussianGridSpec};
use fullpos_spectral::{
    geographic_to_schmidt, schmidt_grid_coordinates, schmidt_map_factor_at_mu_comp,
    schmidt_map_factor_geo, schmidt_map_factor_per_lat, schmidt_rotate_winds_grid_into_f32,
    schmidt_rotate_winds_grid_into_f64, schmidt_rotate_winds_into_f32,
    schmidt_rotate_winds_into_f64, schmidt_spectral_fit_into_f32, schmidt_spectral_fit_into_f64,
    schmidt_spectral_regrid_into_f32, schmidt_spectral_regrid_into_f64,
    schmidt_spectral_regrid_vector_into_f32, schmidt_spectral_regrid_vector_into_f64,
    schmidt_spectral_synthesis_into_f32, schmidt_spectral_synthesis_into_f64,
    schmidt_to_geographic, stretched_map_factor_grid, sugaw, SchmidtParams, WindFrame,
};
use numpy::{IntoPyArray, PyArray1, PyArrayDyn, PyArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

use crate::ffi::{
    borrow_nd_c, borrow_nd_c_min_ndim, borrow_opt_nd_c, dispatch_f32_f64, extract_grid_spec,
    into_pyarray_dyn, is_f32_ndarray, leading_count, BufND, FfiFloat,
};
use crate::{detach_scoped, error_to_py};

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

type NdExtract<'py, T> = (BufND<'py, T>, Vec<usize>, usize, usize);

fn extract_nd_trailing<'py, T: FfiFloat>(
    py: Python<'py>,
    obj: &Bound<'py, PyAny>,
    name: &str,
) -> PyResult<NdExtract<'py, T>> {
    let buf = borrow_nd_c_min_ndim::<T>(py, obj, T::DTYPE_NAME, 1, name)?;
    let shape = buf.shape();
    let last = shape[shape.len() - 1];
    let leading = shape[..shape.len() - 1].to_vec();
    let nfields = leading_count(&leading, name)?;
    Ok((buf, leading, nfields, last))
}

fn run_dyn_into<'py, T: FfiFloat, F>(
    py: Python<'py>,
    out_shape: &[usize],
    _nfld: usize,
    op: F,
) -> PyResult<Bound<'py, PyAny>>
where
    F: FnOnce(&mut [T]) -> fullpos_core::Result<()> + Send,
{
    crate::ffi::check_numpy_shape_bytes::<T>(out_shape)?;
    let out = PyArrayDyn::<T>::zeros(py, out_shape, false);
    {
        let mut rw = out.readwrite();
        let out_s = rw
            .as_slice_mut()
            .map_err(|e| PyValueError::new_err(format!("output buffer error: {e}")))?;
        detach_scoped(py, || op(out_s)).map_err(error_to_py)?;
    }
    Ok(out.into_any())
}

fn run_dyn_pair_into<'py, T: FfiFloat, F>(
    py: Python<'py>,
    out_shape: &[usize],
    _nfld: usize,
    op: F,
) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>)>
where
    F: FnOnce(&mut [T], &mut [T]) -> fullpos_core::Result<()> + Send,
{
    crate::ffi::check_numpy_shape_bytes::<T>(out_shape)?;
    let out_u = PyArrayDyn::<T>::zeros(py, out_shape, false);
    let out_v = PyArrayDyn::<T>::zeros(py, out_shape, false);
    {
        let mut rw_u = out_u.readwrite();
        let mut rw_v = out_v.readwrite();
        let out_u_s = rw_u
            .as_slice_mut()
            .map_err(|e| PyValueError::new_err(format!("out_u buffer error: {e}")))?;
        let out_v_s = rw_v
            .as_slice_mut()
            .map_err(|e| PyValueError::new_err(format!("out_v buffer error: {e}")))?;
        detach_scoped(py, || op(out_u_s, out_v_s)).map_err(error_to_py)?;
    }
    Ok((out_u.into_any(), out_v.into_any()))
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
    let coords =
        detach_scoped(py, || schmidt_grid_coordinates(&grid, &params)).map_err(error_to_py)?;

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
    let lon_arr = borrow_nd_c::<f64>(py, lon, "lon", "float64")?;
    let lat_arr = borrow_nd_c::<f64>(py, lat, "lat", "float64")?;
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

    let lon_s = lon_arr.as_slice();
    let lat_s = lat_arr.as_slice();

    let res = detach_scoped(py, || {
        if comp_to_geo {
            schmidt_to_geographic(lon_s, lat_s, &params)
        } else {
            geographic_to_schmidt(lon_s, lat_s, &params)
        }
    })
    .map_err(error_to_py)?;

    let dict = PyDict::new(py);
    dict.set_item("lon", into_pyarray_dyn(py, res.lon_deg, &shape)?)?;
    dict.set_item("lat", into_pyarray_dyn(py, res.lat_deg, &shape)?)?;
    dict.set_item("map_factor", into_pyarray_dyn(py, res.map_factor, &shape)?)?;
    dict.set_item("cos_alpha", into_pyarray_dyn(py, res.cos_alpha, &shape)?)?;
    dict.set_item("sin_alpha", into_pyarray_dyn(py, res.sin_alpha, &shape)?)?;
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
    let gm = detach_scoped(py, || {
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
    let lon_arr = borrow_nd_c::<f64>(py, lon, "lon", "float64")?;
    let lat_arr = borrow_nd_c::<f64>(py, lat, "lat", "float64")?;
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
    let lon_s = lon_arr.as_slice();
    let lat_s = lat_arr.as_slice();
    let out = detach_scoped(py, || {
        if is_geo {
            schmidt_map_factor_geo(lon_s, lat_s, &params)
        } else {
            for (idx, (&lam, &phi)) in lon_s.iter().zip(lat_s.iter()).enumerate() {
                if !lam.is_finite() {
                    return Err(FullposError::InvalidArgument(format!(
                        "computational longitude[{idx}] must be finite, got {lam}"
                    )));
                }
                if !phi.is_finite() || !(-90.0_f64..=90.0_f64).contains(&phi) {
                    return Err(FullposError::InvalidArgument(format!(
                        "computational latitude[{idx}] must be finite and in [-90, 90], got {phi}"
                    )));
                }
            }
            if params.is_unstretched() {
                return Ok(vec![1.0_f64; lat_s.len()]);
            }
            Ok(lat_s
                .iter()
                .map(|&phi| schmidt_map_factor_at_mu_comp(phi.to_radians().sin(), params.rstret))
                .collect())
        }
    })
    .map_err(error_to_py)?;
    into_pyarray_dyn(py, out, &shape)
}

// ---------------------------------------------------------------------------
// Wind Rotation Bindings
// ---------------------------------------------------------------------------

trait SchmidtDispatch: FfiFloat {
    #[allow(clippy::too_many_arguments)]
    fn rotate_winds_into(
        u: &[Self],
        v: &[Self],
        nfld: usize,
        cos_alpha: &[f64],
        sin_alpha: &[f64],
        map_factor: Option<&[f64]>,
        inverse: bool,
        scale_by_map_factor: bool,
        out_u: &mut [Self],
        out_v: &mut [Self],
    ) -> fullpos_core::Result<()>;

    #[allow(clippy::too_many_arguments)]
    fn rotate_winds_grid_into(
        u: &[Self],
        v: &[Self],
        nfld: usize,
        grid: &GaussianGridSpec,
        params: &SchmidtParams,
        inverse: bool,
        scale_by_map_factor: bool,
        out_u: &mut [Self],
        out_v: &mut [Self],
    ) -> fullpos_core::Result<()>;

    fn spectral_fit_into(
        values: &[Self],
        nfld: usize,
        grid: &GaussianGridSpec,
        trunc: usize,
        params: &SchmidtParams,
        map_factor_power: i8,
        out: &mut [Self],
    ) -> fullpos_core::Result<()>;

    fn spectral_synthesis_into(
        coeffs: &[Self],
        nfld: usize,
        grid: &GaussianGridSpec,
        trunc: usize,
        params: &SchmidtParams,
        map_factor_power: i8,
        out: &mut [Self],
    ) -> fullpos_core::Result<()>;

    #[allow(clippy::too_many_arguments)]
    fn spectral_regrid_into(
        values: &[Self],
        nfld: usize,
        src_grid: &GaussianGridSpec,
        src_params: &SchmidtParams,
        tgt_grid: &GaussianGridSpec,
        tgt_params: &SchmidtParams,
        trunc: usize,
        out: &mut [Self],
    ) -> fullpos_core::Result<()>;

    #[allow(clippy::too_many_arguments)]
    fn spectral_regrid_vector_into(
        u: &[Self],
        v: &[Self],
        nfld: usize,
        src_grid: &GaussianGridSpec,
        src_params: &SchmidtParams,
        tgt_grid: &GaussianGridSpec,
        tgt_params: &SchmidtParams,
        trunc: usize,
        src_frame: WindFrame,
        tgt_frame: WindFrame,
        out_u: &mut [Self],
        out_v: &mut [Self],
    ) -> fullpos_core::Result<()>;
}

macro_rules! impl_schmidt_dispatch {
    ($T:ty, $rot:ident, $rotg:ident, $fit:ident, $synth:ident, $regrid:ident, $regridv:ident) => {
        impl SchmidtDispatch for $T {
            fn rotate_winds_into(
                u: &[Self],
                v: &[Self],
                nfld: usize,
                cos_alpha: &[f64],
                sin_alpha: &[f64],
                map_factor: Option<&[f64]>,
                inverse: bool,
                scale_by_map_factor: bool,
                out_u: &mut [Self],
                out_v: &mut [Self],
            ) -> fullpos_core::Result<()> {
                $rot(
                    u,
                    v,
                    nfld,
                    cos_alpha,
                    sin_alpha,
                    map_factor,
                    inverse,
                    scale_by_map_factor,
                    out_u,
                    out_v,
                )
            }

            fn rotate_winds_grid_into(
                u: &[Self],
                v: &[Self],
                nfld: usize,
                grid: &GaussianGridSpec,
                params: &SchmidtParams,
                inverse: bool,
                scale_by_map_factor: bool,
                out_u: &mut [Self],
                out_v: &mut [Self],
            ) -> fullpos_core::Result<()> {
                $rotg(
                    u,
                    v,
                    nfld,
                    grid,
                    params,
                    inverse,
                    scale_by_map_factor,
                    out_u,
                    out_v,
                )
            }

            fn spectral_fit_into(
                values: &[Self],
                nfld: usize,
                grid: &GaussianGridSpec,
                trunc: usize,
                params: &SchmidtParams,
                map_factor_power: i8,
                out: &mut [Self],
            ) -> fullpos_core::Result<()> {
                $fit(values, nfld, grid, trunc, params, map_factor_power, out)
            }

            fn spectral_synthesis_into(
                coeffs: &[Self],
                nfld: usize,
                grid: &GaussianGridSpec,
                trunc: usize,
                params: &SchmidtParams,
                map_factor_power: i8,
                out: &mut [Self],
            ) -> fullpos_core::Result<()> {
                $synth(coeffs, nfld, grid, trunc, params, map_factor_power, out)
            }

            fn spectral_regrid_into(
                values: &[Self],
                nfld: usize,
                src_grid: &GaussianGridSpec,
                src_params: &SchmidtParams,
                tgt_grid: &GaussianGridSpec,
                tgt_params: &SchmidtParams,
                trunc: usize,
                out: &mut [Self],
            ) -> fullpos_core::Result<()> {
                $regrid(
                    values, nfld, src_grid, src_params, tgt_grid, tgt_params, trunc, out,
                )
            }

            fn spectral_regrid_vector_into(
                u: &[Self],
                v: &[Self],
                nfld: usize,
                src_grid: &GaussianGridSpec,
                src_params: &SchmidtParams,
                tgt_grid: &GaussianGridSpec,
                tgt_params: &SchmidtParams,
                trunc: usize,
                src_frame: WindFrame,
                tgt_frame: WindFrame,
                out_u: &mut [Self],
                out_v: &mut [Self],
            ) -> fullpos_core::Result<()> {
                $regridv(
                    u, v, nfld, src_grid, src_params, tgt_grid, tgt_params, trunc, src_frame,
                    tgt_frame, out_u, out_v,
                )
            }
        }
    };
}

impl_schmidt_dispatch!(
    f32,
    schmidt_rotate_winds_into_f32,
    schmidt_rotate_winds_grid_into_f32,
    schmidt_spectral_fit_into_f32,
    schmidt_spectral_synthesis_into_f32,
    schmidt_spectral_regrid_into_f32,
    schmidt_spectral_regrid_vector_into_f32
);

impl_schmidt_dispatch!(
    f64,
    schmidt_rotate_winds_into_f64,
    schmidt_rotate_winds_grid_into_f64,
    schmidt_spectral_fit_into_f64,
    schmidt_spectral_synthesis_into_f64,
    schmidt_spectral_regrid_into_f64,
    schmidt_spectral_regrid_vector_into_f64
);

#[allow(clippy::too_many_arguments)]
fn schmidt_rotate_winds_typed<'py, T: SchmidtDispatch>(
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
) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>)> {
    let (u_arr, mut out_shape, nfld, npts_u) = extract_nd_trailing::<T>(py, u, "u")?;
    let (v_arr, v_leading, v_nfld, npts_v) = extract_nd_trailing::<T>(py, v, "v")?;
    if v_leading != out_shape || v_nfld != nfld || npts_v != npts_u {
        return Err(PyValueError::new_err(format!(
            "u shape {:?} does not match v shape {:?}",
            u_arr.shape(),
            v_arr.shape()
        )));
    }

    let has_pl = pl.is_some();
    let has_ca = cos_alpha.is_some();
    let has_sa = sin_alpha.is_some();
    if has_ca != has_sa {
        return Err(PyValueError::new_err(
            "cos_alpha and sin_alpha must be provided together",
        ));
    }
    if has_pl && has_ca {
        return Err(PyValueError::new_err(
            "provide either pl or (cos_alpha, sin_alpha), not both",
        ));
    }
    if !has_pl && !has_ca {
        return Err(PyValueError::new_err(
            "provide either pl or (cos_alpha, sin_alpha)",
        ));
    }

    out_shape.push(npts_u);
    let u_s = u_arr.as_slice();
    let v_s = v_arr.as_slice();

    if let (Some(ca_obj), Some(sa_obj)) = (cos_alpha, sin_alpha) {
        let ca_arr = borrow_nd_c::<f64>(py, ca_obj, "cos_alpha", "float64")?;
        let sa_arr = borrow_nd_c::<f64>(py, sa_obj, "sin_alpha", "float64")?;
        let ca_s = ca_arr.as_slice();
        let sa_s = sa_arr.as_slice();
        if npts_u != ca_s.len() {
            return Err(PyValueError::new_err(format!(
                "u/v has {npts_u} points per field, cos_alpha expects {}",
                ca_s.len()
            )));
        }
        let mf_arr = borrow_opt_nd_c::<f64>(py, map_factor, "map_factor", "float64")?;
        let mf_s = mf_arr.as_ref().map(BufND::as_slice);
        run_dyn_pair_into::<T, _>(py, out_shape.as_slice(), nfld, |out_u_s, out_v_s| {
            T::rotate_winds_into(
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
    } else if let Some(pl_obj) = pl {
        let grid = extract_grid_spec(py, pl_obj, "pl")?;
        if npts_u != grid.npoints {
            return Err(PyValueError::new_err(format!(
                "u/v has {npts_u} points per field, grid expects {}",
                grid.npoints
            )));
        }
        run_dyn_pair_into::<T, _>(py, out_shape.as_slice(), nfld, |out_u_s, out_v_s| {
            T::rotate_winds_grid_into(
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
    } else {
        Err(PyValueError::new_err(
            "provide either pl or (cos_alpha, sin_alpha)",
        ))
    }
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
    dispatch_f32_f64!(
        is_f32_ndarray(py, u) && is_f32_ndarray(py, v),
        schmidt_rotate_winds_typed,
        (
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
        )
    )
}

// ---------------------------------------------------------------------------
// Spectral Fit / Synthesis / Regrid Bindings
// ---------------------------------------------------------------------------

fn schmidt_fit_typed<'py, T: SchmidtDispatch>(
    py: Python<'py>,
    values: &Bound<'py, PyAny>,
    grid: GaussianGridSpec,
    trunc: usize,
    params: SchmidtParams,
    map_factor_power: i8,
) -> PyResult<Bound<'py, PyAny>> {
    let (arr, mut out_shape, nfld, npts) = extract_nd_trailing::<T>(py, values, "values")?;
    if npts != grid.npoints {
        return Err(PyValueError::new_err(format!(
            "values has {npts} points per field, grid expects {}",
            grid.npoints
        )));
    }
    let nspec2 = nspec2_for_truncation(trunc).map_err(error_to_py)?;
    out_shape.push(nspec2);
    let in_s = arr.as_slice();
    run_dyn_into::<T, _>(py, out_shape.as_slice(), nfld, |out_s| {
        T::spectral_fit_into(in_s, nfld, &grid, trunc, &params, map_factor_power, out_s)
    })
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
    dispatch_f32_f64!(
        is_f32_ndarray(py, values),
        schmidt_fit_typed,
        (py, values, grid, trunc, params, map_factor_power)
    )
}

fn schmidt_synthesis_typed<'py, T: SchmidtDispatch>(
    py: Python<'py>,
    coefficients: &Bound<'py, PyAny>,
    grid: GaussianGridSpec,
    trunc: usize,
    params: SchmidtParams,
    map_factor_power: i8,
) -> PyResult<Bound<'py, PyAny>> {
    let (arr, mut out_shape, nfld, cols) =
        extract_nd_trailing::<T>(py, coefficients, "coefficients")?;
    let nspec2 = nspec2_for_truncation(trunc).map_err(error_to_py)?;
    if cols != nspec2 {
        return Err(PyValueError::new_err(format!(
            "coefficients has {cols} values per field, truncation T{trunc} expects {nspec2}"
        )));
    }
    out_shape.push(grid.npoints);
    let in_s = arr.as_slice();
    run_dyn_into::<T, _>(py, out_shape.as_slice(), nfld, |out_s| {
        T::spectral_synthesis_into(in_s, nfld, &grid, trunc, &params, map_factor_power, out_s)
    })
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
    dispatch_f32_f64!(
        is_f32_ndarray(py, coefficients),
        schmidt_synthesis_typed,
        (py, coefficients, grid, trunc, params, map_factor_power)
    )
}

#[allow(clippy::too_many_arguments)]
fn schmidt_regrid_typed<'py, T: SchmidtDispatch>(
    py: Python<'py>,
    values: &Bound<'py, PyAny>,
    src_grid: GaussianGridSpec,
    tgt_grid: GaussianGridSpec,
    trunc: usize,
    src_params: SchmidtParams,
    tgt_params: SchmidtParams,
) -> PyResult<Bound<'py, PyAny>> {
    let (arr, mut out_shape, nfld, npts) = extract_nd_trailing::<T>(py, values, "values")?;
    if npts != src_grid.npoints {
        return Err(PyValueError::new_err(format!(
            "values has {npts} points per field, source grid expects {}",
            src_grid.npoints
        )));
    }
    out_shape.push(tgt_grid.npoints);
    let in_s = arr.as_slice();
    run_dyn_into::<T, _>(py, out_shape.as_slice(), nfld, |out_s| {
        T::spectral_regrid_into(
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
    dispatch_f32_f64!(
        is_f32_ndarray(py, values),
        schmidt_regrid_typed,
        (py, values, src_grid, tgt_grid, trunc, src_params, tgt_params)
    )
}

#[allow(clippy::too_many_arguments)]
fn schmidt_regrid_vector_typed<'py, T: SchmidtDispatch>(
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
) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>)> {
    let (u_arr, mut out_shape, nfld, npts_u) = extract_nd_trailing::<T>(py, u, "u")?;
    let (v_arr, v_leading, v_nfld, npts_v) = extract_nd_trailing::<T>(py, v, "v")?;
    if v_leading != out_shape || v_nfld != nfld || npts_v != npts_u {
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

    out_shape.push(tgt_grid.npoints);
    let u_s = u_arr.as_slice();
    let v_s = v_arr.as_slice();
    run_dyn_pair_into::<T, _>(py, out_shape.as_slice(), nfld, |out_u_s, out_v_s| {
        T::spectral_regrid_vector_into(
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
    dispatch_f32_f64!(
        is_f32_ndarray(py, u) && is_f32_ndarray(py, v),
        schmidt_regrid_vector_typed,
        (py, u, v, src_grid, tgt_grid, trunc, src_params, tgt_params, sf, tf,)
    )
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
