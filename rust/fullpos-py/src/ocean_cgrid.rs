//! PyO3 zero-copy bindings for Pure-Rust Arakawa-C ocean staggered grid operators
//! and flux-conservative vector regridding (`fullpos-horizontal::ocean_cgrid`).

use fullpos_core::{HealpixGridSpec, HealpixOrder};
use fullpos_horizontal::{
    agrid_to_cgrid as rs_agrid_to_cgrid, cgrid_divergence as rs_cgrid_divergence,
    cgrid_to_agrid as rs_cgrid_to_agrid, cgrid_vorticity as rs_cgrid_vorticity,
    infer_cgrid_geometry as rs_infer_cgrid_geometry, regrid_cgrid_vector as rs_regrid_cgrid_vector,
    CGridRegridMethod, CGridTarget, CGridView, CoastlineMode, CoastlineSlip, ConservativeGrid,
    E3Slice, MissingValueMode, NorthFold, StaggerWeighting,
};
use numpy::Element;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyTuple};

use crate::error_to_py;
use crate::ffi::{
    borrow_1d, borrow_2d_c, borrow_2d_c_checked, borrow_float_nd_c, borrow_nd_c,
    borrow_nonneg_usize_1d, borrow_opt_2d_c_checked, into_c_pyarray2, into_pyarray_float_dyn,
    is_f32_array, Buf2D, BufND, FloatSlice, OwnedFloatVec,
};

#[inline(never)]
fn borrow_opt_e3<'py>(
    py: Python<'py>,
    obj: Option<&Bound<'py, PyAny>>,
    shape_uv: &[usize],
    ny: usize,
    nx: usize,
    name: &str,
) -> PyResult<Option<BufND<'py, f64>>> {
    let Some(val) = obj.filter(|v| !v.is_none()) else {
        return Ok(None);
    };
    let b = borrow_nd_c::<f64>(py, val, name, "float64")?;
    let s = b.shape();
    if s != [ny, nx] && s != shape_uv {
        return Err(PyValueError::new_err(format!(
            "{name} shape {s:?} must match ({ny}, {nx}) or input shape {shape_uv:?}"
        )));
    }
    Ok(Some(b))
}

fn as_e3_slice<'a>(b: &'a Option<BufND<'_, f64>>, ny: usize, nx: usize) -> E3Slice<'a> {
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

#[inline(never)]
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
    outer
        .iter()
        .try_fold(1_usize, |acc, &d| acc.checked_mul(d))
        .ok_or_else(|| PyValueError::new_err("batch size overflows usize"))
}

fn borrow_uv_float<'py>(
    py: Python<'py>,
    u: &Bound<'py, PyAny>,
    v: &Bound<'py, PyAny>,
    ny: usize,
    nx: usize,
) -> PyResult<(
    crate::ffi::FloatBufND<'py>,
    crate::ffi::FloatBufND<'py>,
    Vec<usize>,
    usize,
)> {
    let use_f32 = is_f32_array(py, u) && is_f32_array(py, v);
    let ub = borrow_float_nd_c(py, u, "u", use_f32)?;
    let vb = borrow_float_nd_c(py, v, "v", use_f32)?;
    let shape = ub.shape().to_vec();
    let n_outer = check_uv_shapes(&shape, vb.shape(), ny, nx)?;
    Ok((ub, vb, shape, n_outer))
}

fn into_float_pair_tuple<'py>(
    py: Python<'py>,
    uo: OwnedFloatVec,
    vo: OwnedFloatVec,
    shape: &[usize],
) -> PyResult<Bound<'py, PyTuple>> {
    PyTuple::new(
        py,
        [
            into_pyarray_float_dyn(py, uo, shape)?,
            into_pyarray_float_dyn(py, vo, shape)?,
        ],
    )
}

#[inline(never)]
fn borrow_cgrid_req<'py, T: Element + Copy>(
    py: Python<'py>,
    opt: Option<&Bound<'py, PyAny>>,
    dtype_name: &str,
    name: &str,
    expected: (usize, usize),
) -> PyResult<Buf2D<'py, T>> {
    let obj = opt.ok_or_else(|| PyValueError::new_err(format!("cgrid target requires {name}")))?;
    borrow_2d_c_checked::<T>(py, obj, name, dtype_name, expected)
}

fn borrow_2d_batch<'py, T: Element + Copy, const N: usize>(
    py: Python<'py>,
    dtype_name: &str,
    expected: (usize, usize),
    items: [(&str, &Bound<'py, PyAny>); N],
) -> PyResult<[Buf2D<'py, T>; N]> {
    let mut out = Vec::with_capacity(N);
    for (name, obj) in items {
        out.push(borrow_2d_c_checked::<T>(
            py, obj, name, dtype_name, expected,
        )?);
    }
    Ok(out
        .try_into()
        .unwrap_or_else(|_| unreachable!("exact batch length")))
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

fn parse_conservative_spec(py: Python<'_>, obj: &Bound<'_, PyAny>) -> PyResult<ConservativeGrid> {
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
            let lats_b = borrow_1d::<f64>(py, &lats_obj, "lats_rad", "float64")?;
            let nloen = borrow_nonneg_usize_1d(py, &nloen_obj, "nloen", false)?;
            let lon0_rad: f64 = match dict.get_item("lon0_rad")? {
                Some(v) if !v.is_none() => v.extract()?,
                _ => 0.0,
            };
            let lat_bounds_rad = match dict.get_item("lat_bounds_rad")?.filter(|v| !v.is_none()) {
                Some(b) => Some(
                    borrow_1d::<f64>(py, &b, "lat_bounds_rad", "float64")?
                        .as_slice()
                        .to_vec(),
                ),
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
            let lats_b = borrow_1d::<f64>(py, &lats_obj, "lats_rad", "float64")?;
            let lons_b = borrow_1d::<f64>(py, &lons_obj, "lons_rad", "float64")?;
            let lat_bounds_rad = match dict.get_item("lat_bounds_rad")?.filter(|v| !v.is_none()) {
                Some(b) => Some(
                    borrow_1d::<f64>(py, &b, "lat_bounds_rad", "float64")?
                        .as_slice()
                        .to_vec(),
                ),
                None => None,
            };
            let lon_bounds_rad = match dict.get_item("lon_bounds_rad")?.filter(|v| !v.is_none()) {
                Some(b) => Some(
                    borrow_1d::<f64>(py, &b, "lon_bounds_rad", "float64")?
                        .as_slice()
                        .to_vec(),
                ),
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

fn set_2d_dict_items<'py, T: Element>(
    py: Python<'py>,
    out: &Bound<'py, PyDict>,
    ny: usize,
    nx: usize,
    items: impl IntoIterator<Item = (&'static str, Vec<T>)>,
) -> PyResult<()> {
    for (k, v) in items {
        out.set_item(k, into_c_pyarray2(py, v, ny, nx)?)?;
    }
    Ok(())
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
    let t_la = borrow_2d_c::<f64>(py, t_lat_rad, "t_lat_rad", "float64")?;
    let (ny, nx) = t_la.shape();
    let t_lo = borrow_2d_c_checked::<f64>(py, t_lon_rad, "t_lon_rad", "float64", (ny, nx))?;
    let u_la = borrow_opt_2d_c_checked::<f64>(py, u_lat_rad, "u_lat_rad", "float64", (ny, nx))?;
    let u_lo = borrow_opt_2d_c_checked::<f64>(py, u_lon_rad, "u_lon_rad", "float64", (ny, nx))?;
    let v_la = borrow_opt_2d_c_checked::<f64>(py, v_lat_rad, "v_lat_rad", "float64", (ny, nx))?;
    let v_lo = borrow_opt_2d_c_checked::<f64>(py, v_lon_rad, "v_lon_rad", "float64", (ny, nx))?;
    let f_la = borrow_opt_2d_c_checked::<f64>(py, f_lat_rad, "f_lat_rad", "float64", (ny, nx))?;
    let f_lo = borrow_opt_2d_c_checked::<f64>(py, f_lon_rad, "f_lon_rad", "float64", (ny, nx))?;

    let b_e1t = borrow_opt_2d_c_checked::<f64>(py, e1t, "e1t", "float64", (ny, nx))?;
    let b_e2t = borrow_opt_2d_c_checked::<f64>(py, e2t, "e2t", "float64", (ny, nx))?;
    let b_e1u = borrow_opt_2d_c_checked::<f64>(py, e1u, "e1u", "float64", (ny, nx))?;
    let b_e2u = borrow_opt_2d_c_checked::<f64>(py, e2u, "e2u", "float64", (ny, nx))?;
    let b_e1v = borrow_opt_2d_c_checked::<f64>(py, e1v, "e1v", "float64", (ny, nx))?;
    let b_e2v = borrow_opt_2d_c_checked::<f64>(py, e2v, "e2v", "float64", (ny, nx))?;
    let b_e1f = borrow_opt_2d_c_checked::<f64>(py, e1f, "e1f", "float64", (ny, nx))?;
    let b_e2f = borrow_opt_2d_c_checked::<f64>(py, e2f, "e2f", "float64", (ny, nx))?;

    let b_tm = borrow_opt_2d_c_checked::<bool>(py, tmask, "tmask", "bool", (ny, nx))?;
    let b_um = borrow_opt_2d_c_checked::<bool>(py, umask, "umask", "bool", (ny, nx))?;
    let b_vm = borrow_opt_2d_c_checked::<bool>(py, vmask, "vmask", "bool", (ny, nx))?;
    let b_fm = borrow_opt_2d_c_checked::<bool>(py, fmask, "fmask", "bool", (ny, nx))?;

    let fold_enum = NorthFold::parse(north_fold).map_err(error_to_py)?;

    let s_t_la = t_la.as_slice();
    let s_t_lo = t_lo.as_slice();
    let s_u_la = u_la.as_ref().map(Buf2D::as_slice);
    let s_u_lo = u_lo.as_ref().map(Buf2D::as_slice);
    let s_v_la = v_la.as_ref().map(Buf2D::as_slice);
    let s_v_lo = v_lo.as_ref().map(Buf2D::as_slice);
    let s_f_la = f_la.as_ref().map(Buf2D::as_slice);
    let s_f_lo = f_lo.as_ref().map(Buf2D::as_slice);
    let s_e1t = b_e1t.as_ref().map(Buf2D::as_slice);
    let s_e2t = b_e2t.as_ref().map(Buf2D::as_slice);
    let s_e1u = b_e1u.as_ref().map(Buf2D::as_slice);
    let s_e2u = b_e2u.as_ref().map(Buf2D::as_slice);
    let s_e1v = b_e1v.as_ref().map(Buf2D::as_slice);
    let s_e2v = b_e2v.as_ref().map(Buf2D::as_slice);
    let s_e1f = b_e1f.as_ref().map(Buf2D::as_slice);
    let s_e2f = b_e2f.as_ref().map(Buf2D::as_slice);
    let s_tm = b_tm.as_ref().map(Buf2D::as_slice);
    let s_um = b_um.as_ref().map(Buf2D::as_slice);
    let s_vm = b_vm.as_ref().map(Buf2D::as_slice);
    let s_fm = b_fm.as_ref().map(Buf2D::as_slice);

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
    set_2d_dict_items(
        py,
        &out,
        ny,
        nx,
        [
            ("u_lat_rad", geom.u_lat_rad),
            ("u_lon_rad", geom.u_lon_rad),
            ("v_lat_rad", geom.v_lat_rad),
            ("v_lon_rad", geom.v_lon_rad),
            ("f_lat_rad", geom.f_lat_rad),
            ("f_lon_rad", geom.f_lon_rad),
            ("e1t", geom.e1t),
            ("e2t", geom.e2t),
            ("e1u", geom.e1u),
            ("e2u", geom.e2u),
            ("e1v", geom.e1v),
            ("e2v", geom.e2v),
            ("e1f", geom.e1f),
            ("e2f", geom.e2f),
        ],
    )?;
    set_2d_dict_items(
        py,
        &out,
        ny,
        nx,
        [
            ("tmask", geom.tmask),
            ("umask", geom.umask),
            ("vmask", geom.vmask),
            ("fmask", geom.fmask),
        ],
    )?;
    Ok(out)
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
    let b_e1t = borrow_2d_c::<f64>(py, e1t, "e1t", "float64")?;
    let (ny, nx) = b_e1t.shape();
    let [b_e2t, b_e2u, b_e1v] = borrow_2d_batch::<f64, 3>(
        py,
        "float64",
        (ny, nx),
        [("e2t", e2t), ("e2u", e2u), ("e1v", e1v)],
    )?;
    let [b_tm, b_um, b_vm] = borrow_2d_batch::<bool, 3>(
        py,
        "bool",
        (ny, nx),
        [("tmask", tmask), ("umask", umask), ("vmask", vmask)],
    )?;
    let fold = NorthFold::parse(north_fold).map_err(error_to_py)?;

    let (ub, vb, shape, n_outer) = borrow_uv_float(py, u, v, ny, nx)?;
    let b_e3u = borrow_opt_e3(py, e3u, &shape, ny, nx, "e3u")?;
    let b_e3v = borrow_opt_e3(py, e3v, &shape, ny, nx, "e3v")?;
    let b_e3t = borrow_opt_e3(py, e3t, &shape, ny, nx, "e3t")?;

    let view = CGridView {
        ny,
        nx,
        periodic_x,
        north_fold: fold,
        t_lat_rad: &[],
        t_lon_rad: &[],
        u_lat_rad: &[],
        u_lon_rad: &[],
        v_lat_rad: &[],
        v_lon_rad: &[],
        f_lat_rad: &[],
        f_lon_rad: &[],
        e1t: b_e1t.as_slice(),
        e2t: b_e2t.as_slice(),
        e1u: &[],
        e2u: b_e2u.as_slice(),
        e1v: b_e1v.as_slice(),
        e2v: &[],
        e1f: &[],
        e2f: &[],
        tmask: b_tm.as_slice(),
        umask: b_um.as_slice(),
        vmask: b_vm.as_slice(),
        fmask: &[],
    };
    let e3u_s = as_e3_slice(&b_e3u, ny, nx);
    let e3v_s = as_e3_slice(&b_e3v, ny, nx);
    let e3t_s = as_e3_slice(&b_e3t, ny, nx);

    let (u_sl, v_sl) = (ub.as_slice(), vb.as_slice());
    let out = py
        .detach(|| match (u_sl, v_sl) {
            (FloatSlice::F32(us), FloatSlice::F32(vs)) => {
                rs_cgrid_divergence(us, vs, n_outer, &view, e3u_s, e3v_s, e3t_s)
                    .map(OwnedFloatVec::F32)
            }
            (FloatSlice::F64(us), FloatSlice::F64(vs)) => {
                rs_cgrid_divergence(us, vs, n_outer, &view, e3u_s, e3v_s, e3t_s)
                    .map(OwnedFloatVec::F64)
            }
            _ => unreachable!("borrow_uv_float ensures matching dtype"),
        })
        .map_err(error_to_py)?;
    into_pyarray_float_dyn(py, out, &shape)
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
    let b_e1f = borrow_2d_c::<f64>(py, e1f, "e1f", "float64")?;
    let (ny, nx) = b_e1f.shape();
    let [b_e2f, b_e1u, b_e2v] = borrow_2d_batch::<f64, 3>(
        py,
        "float64",
        (ny, nx),
        [("e2f", e2f), ("e1u", e1u), ("e2v", e2v)],
    )?;
    let [b_um, b_vm, b_fm] = borrow_2d_batch::<bool, 3>(
        py,
        "bool",
        (ny, nx),
        [("umask", umask), ("vmask", vmask), ("fmask", fmask)],
    )?;
    let fold = NorthFold::parse(north_fold).map_err(error_to_py)?;
    let slip = CoastlineSlip::parse(coastline).map_err(error_to_py)?;

    let (ub, vb, shape, n_outer) = borrow_uv_float(py, u, v, ny, nx)?;
    let view = CGridView {
        ny,
        nx,
        periodic_x,
        north_fold: fold,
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
        e1u: b_e1u.as_slice(),
        e2u: &[],
        e1v: &[],
        e2v: b_e2v.as_slice(),
        e1f: b_e1f.as_slice(),
        e2f: b_e2f.as_slice(),
        tmask: &[],
        umask: b_um.as_slice(),
        vmask: b_vm.as_slice(),
        fmask: b_fm.as_slice(),
    };

    let (u_sl, v_sl) = (ub.as_slice(), vb.as_slice());
    let out = py
        .detach(|| match (u_sl, v_sl) {
            (FloatSlice::F32(us), FloatSlice::F32(vs)) => {
                rs_cgrid_vorticity(us, vs, n_outer, &view, slip).map(OwnedFloatVec::F32)
            }
            (FloatSlice::F64(us), FloatSlice::F64(vs)) => {
                rs_cgrid_vorticity(us, vs, n_outer, &view, slip).map(OwnedFloatVec::F64)
            }
            _ => unreachable!("borrow_uv_float ensures matching dtype"),
        })
        .map_err(error_to_py)?;
    into_pyarray_float_dyn(py, out, &shape)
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
    let b_tla = borrow_2d_c::<f64>(py, t_lat_rad, "t_lat_rad", "float64")?;
    let (ny, nx) = b_tla.shape();
    let [b_tlo, b_e1u, b_e2u, b_e1v, b_e2v] = borrow_2d_batch::<f64, 5>(
        py,
        "float64",
        (ny, nx),
        [
            ("t_lon_rad", t_lon_rad),
            ("e1u", e1u),
            ("e2u", e2u),
            ("e1v", e1v),
            ("e2v", e2v),
        ],
    )?;
    let b_ula = borrow_opt_2d_c_checked::<f64>(py, u_lat_rad, "u_lat_rad", "float64", (ny, nx))?;
    let b_ulo = borrow_opt_2d_c_checked::<f64>(py, u_lon_rad, "u_lon_rad", "float64", (ny, nx))?;
    let b_vla = borrow_opt_2d_c_checked::<f64>(py, v_lat_rad, "v_lat_rad", "float64", (ny, nx))?;
    let b_vlo = borrow_opt_2d_c_checked::<f64>(py, v_lon_rad, "v_lon_rad", "float64", (ny, nx))?;
    let [b_tm, b_um, b_vm] = borrow_2d_batch::<bool, 3>(
        py,
        "bool",
        (ny, nx),
        [("tmask", tmask), ("umask", umask), ("vmask", vmask)],
    )?;
    let fold = NorthFold::parse(north_fold).map_err(error_to_py)?;
    let wt = StaggerWeighting::parse(weighting).map_err(error_to_py)?;
    let cm = CoastlineMode::parse(coastline_mode).map_err(error_to_py)?;

    let (ub, vb, shape, n_outer) = borrow_uv_float(py, u, v, ny, nx)?;
    let b_e3u = borrow_opt_e3(py, e3u, &shape, ny, nx, "e3u")?;
    let b_e3v = borrow_opt_e3(py, e3v, &shape, ny, nx, "e3v")?;

    let view = CGridView {
        ny,
        nx,
        periodic_x,
        north_fold: fold,
        t_lat_rad: b_tla.as_slice(),
        t_lon_rad: b_tlo.as_slice(),
        u_lat_rad: b_ula.as_ref().map_or(&[][..], Buf2D::as_slice),
        u_lon_rad: b_ulo.as_ref().map_or(&[][..], Buf2D::as_slice),
        v_lat_rad: b_vla.as_ref().map_or(&[][..], Buf2D::as_slice),
        v_lon_rad: b_vlo.as_ref().map_or(&[][..], Buf2D::as_slice),
        f_lat_rad: &[],
        f_lon_rad: &[],
        e1t: &[],
        e2t: &[],
        e1u: b_e1u.as_slice(),
        e2u: b_e2u.as_slice(),
        e1v: b_e1v.as_slice(),
        e2v: b_e2v.as_slice(),
        e1f: &[],
        e2f: &[],
        tmask: b_tm.as_slice(),
        umask: b_um.as_slice(),
        vmask: b_vm.as_slice(),
        fmask: &[],
    };
    let e3u_s = as_e3_slice(&b_e3u, ny, nx);
    let e3v_s = as_e3_slice(&b_e3v, ny, nx);

    let (u_sl, v_sl) = (ub.as_slice(), vb.as_slice());
    let (uo, vo) = py
        .detach(|| match (u_sl, v_sl) {
            (FloatSlice::F32(us), FloatSlice::F32(vs)) => rs_cgrid_to_agrid(
                us,
                vs,
                n_outer,
                &view,
                wt,
                cm,
                rotate_to_geographic,
                e3u_s,
                e3v_s,
            )
            .map(|(uo, vo)| (OwnedFloatVec::F32(uo), OwnedFloatVec::F32(vo))),
            (FloatSlice::F64(us), FloatSlice::F64(vs)) => rs_cgrid_to_agrid(
                us,
                vs,
                n_outer,
                &view,
                wt,
                cm,
                rotate_to_geographic,
                e3u_s,
                e3v_s,
            )
            .map(|(uo, vo)| (OwnedFloatVec::F64(uo), OwnedFloatVec::F64(vo))),
            _ => unreachable!("borrow_uv_float ensures matching dtype"),
        })
        .map_err(error_to_py)?;
    into_float_pair_tuple(py, uo, vo, &shape)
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
    let b_tla = borrow_2d_c::<f64>(py, t_lat_rad, "t_lat_rad", "float64")?;
    let (ny, nx) = b_tla.shape();
    let [b_tlo, b_ula, b_ulo, b_vla, b_vlo, b_e1t, b_e2t] = borrow_2d_batch::<f64, 7>(
        py,
        "float64",
        (ny, nx),
        [
            ("t_lon_rad", t_lon_rad),
            ("u_lat_rad", u_lat_rad),
            ("u_lon_rad", u_lon_rad),
            ("v_lat_rad", v_lat_rad),
            ("v_lon_rad", v_lon_rad),
            ("e1t", e1t),
            ("e2t", e2t),
        ],
    )?;
    let [b_tm, b_um, b_vm] = borrow_2d_batch::<bool, 3>(
        py,
        "bool",
        (ny, nx),
        [("tmask", tmask), ("umask", umask), ("vmask", vmask)],
    )?;
    let fold = NorthFold::parse(north_fold).map_err(error_to_py)?;
    let wt = StaggerWeighting::parse(weighting).map_err(error_to_py)?;

    let (ub, vb, shape, n_outer) = borrow_uv_float(py, u, v, ny, nx)?;
    let view = CGridView {
        ny,
        nx,
        periodic_x,
        north_fold: fold,
        t_lat_rad: b_tla.as_slice(),
        t_lon_rad: b_tlo.as_slice(),
        u_lat_rad: b_ula.as_slice(),
        u_lon_rad: b_ulo.as_slice(),
        v_lat_rad: b_vla.as_slice(),
        v_lon_rad: b_vlo.as_slice(),
        f_lat_rad: &[],
        f_lon_rad: &[],
        e1t: b_e1t.as_slice(),
        e2t: b_e2t.as_slice(),
        e1u: &[],
        e2u: &[],
        e1v: &[],
        e2v: &[],
        e1f: &[],
        e2f: &[],
        tmask: b_tm.as_slice(),
        umask: b_um.as_slice(),
        vmask: b_vm.as_slice(),
        fmask: &[],
    };

    let (u_sl, v_sl) = (ub.as_slice(), vb.as_slice());
    let (uo, vo) = py
        .detach(|| match (u_sl, v_sl) {
            (FloatSlice::F32(us), FloatSlice::F32(vs)) => {
                rs_agrid_to_cgrid(us, vs, n_outer, &view, geographic, wt, dry_value)
                    .map(|(uo, vo)| (OwnedFloatVec::F32(uo), OwnedFloatVec::F32(vo)))
            }
            (FloatSlice::F64(us), FloatSlice::F64(vs)) => {
                rs_agrid_to_cgrid(us, vs, n_outer, &view, geographic, wt, dry_value)
                    .map(|(uo, vo)| (OwnedFloatVec::F64(uo), OwnedFloatVec::F64(vo)))
            }
            _ => unreachable!("borrow_uv_float ensures matching dtype"),
        })
        .map_err(error_to_py)?;
    into_float_pair_tuple(py, uo, vo, &shape)
}

struct TargetCGridBufs<'py> {
    ula: Buf2D<'py, f64>,
    ulo: Buf2D<'py, f64>,
    vla: Buf2D<'py, f64>,
    vlo: Buf2D<'py, f64>,
    fla: Buf2D<'py, f64>,
    flo: Buf2D<'py, f64>,
    e1t: Buf2D<'py, f64>,
    e2t: Buf2D<'py, f64>,
    tm: Buf2D<'py, bool>,
    um: Buf2D<'py, bool>,
    vm: Buf2D<'py, bool>,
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
    let s_tla = borrow_2d_c::<f64>(py, src_t_lat_rad, "src_t_lat_rad", "float64")?;
    let (sy, sx) = s_tla.shape();
    let [s_tlo, s_ula, s_ulo, s_vla, s_vlo, s_fla, s_flo, s_e1t, s_e2t, s_e1u, s_e2u, s_e1v, s_e2v] =
        borrow_2d_batch::<f64, 13>(
            py,
            "float64",
            (sy, sx),
            [
                ("src_t_lon_rad", src_t_lon_rad),
                ("src_u_lat_rad", src_u_lat_rad),
                ("src_u_lon_rad", src_u_lon_rad),
                ("src_v_lat_rad", src_v_lat_rad),
                ("src_v_lon_rad", src_v_lon_rad),
                ("src_f_lat_rad", src_f_lat_rad),
                ("src_f_lon_rad", src_f_lon_rad),
                ("src_e1t", src_e1t),
                ("src_e2t", src_e2t),
                ("src_e1u", src_e1u),
                ("src_e2u", src_e2u),
                ("src_e1v", src_e1v),
                ("src_e2v", src_e2v),
            ],
        )?;
    let [s_tm, s_um, s_vm] = borrow_2d_batch::<bool, 3>(
        py,
        "bool",
        (sy, sx),
        [
            ("src_tmask", src_tmask),
            ("src_umask", src_umask),
            ("src_vmask", src_vmask),
        ],
    )?;
    let s_fold = NorthFold::parse(src_north_fold).map_err(error_to_py)?;

    let t_la_1d = borrow_1d::<f64>(py, tgt_lats_rad, "tgt_lats_rad", "float64")?;
    let t_lo_1d = borrow_1d::<f64>(py, tgt_lons_rad, "tgt_lons_rad", "float64")?;
    let n_tgt = t_la_1d.len();
    if t_lo_1d.len() != n_tgt {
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

    let b_tmask_a = match tgt_mask.filter(|o| !o.is_none()) {
        Some(obj) => {
            let b = borrow_nd_c::<bool>(py, obj, "tgt_mask", "bool")?;
            if b.as_slice().len() != n_tgt {
                return Err(PyValueError::new_err(format!(
                    "target_mask size {} does not match target grid size {n_tgt}",
                    b.as_slice().len()
                )));
            }
            Some(b)
        }
        None => None,
    };

    let b_tca = tgt_cos_alpha
        .filter(|o| !o.is_none())
        .map(|o| borrow_1d::<f64>(py, o, "tgt_cos_alpha", "float64"))
        .transpose()?;
    let b_tsa = tgt_sin_alpha
        .filter(|o| !o.is_none())
        .map(|o| borrow_1d::<f64>(py, o, "tgt_sin_alpha", "float64"))
        .transpose()?;
    if b_tca.is_some() != b_tsa.is_some() {
        return Err(PyValueError::new_err(
            "tgt_cos_alpha and tgt_sin_alpha must both be provided or both None",
        ));
    }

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

    let tgt_cg_bufs = if tk_norm == "cgrid" {
        Some(TargetCGridBufs {
            ula: borrow_cgrid_req::<f64>(py, tgt_u_lat_rad, "float64", "tgt_u_lat_rad", (ty, tx))?,
            ulo: borrow_cgrid_req::<f64>(py, tgt_u_lon_rad, "float64", "tgt_u_lon_rad", (ty, tx))?,
            vla: borrow_cgrid_req::<f64>(py, tgt_v_lat_rad, "float64", "tgt_v_lat_rad", (ty, tx))?,
            vlo: borrow_cgrid_req::<f64>(py, tgt_v_lon_rad, "float64", "tgt_v_lon_rad", (ty, tx))?,
            fla: borrow_cgrid_req::<f64>(py, tgt_f_lat_rad, "float64", "tgt_f_lat_rad", (ty, tx))?,
            flo: borrow_cgrid_req::<f64>(py, tgt_f_lon_rad, "float64", "tgt_f_lon_rad", (ty, tx))?,
            e1t: borrow_cgrid_req::<f64>(py, tgt_e1t, "float64", "tgt_e1t", (ty, tx))?,
            e2t: borrow_cgrid_req::<f64>(py, tgt_e2t, "float64", "tgt_e2t", (ty, tx))?,
            tm: borrow_cgrid_req::<bool>(py, tgt_tmask, "bool", "tgt_tmask", (ty, tx))?,
            um: borrow_cgrid_req::<bool>(py, tgt_umask, "bool", "tgt_umask", (ty, tx))?,
            vm: borrow_cgrid_req::<bool>(py, tgt_vmask, "bool", "tgt_vmask", (ty, tx))?,
        })
    } else {
        None
    };

    let tgt_target = match tk_norm.as_str() {
        "cgrid" => {
            let tg = tgt_cg_bufs.as_ref().unwrap();
            CGridTarget::CGrid {
                grid: CGridView {
                    ny: ty,
                    nx: tx,
                    periodic_x: tgt_periodic_x,
                    north_fold: t_fold,
                    t_lat_rad: t_la_1d.as_slice(),
                    t_lon_rad: t_lo_1d.as_slice(),
                    u_lat_rad: tg.ula.as_slice(),
                    u_lon_rad: tg.ulo.as_slice(),
                    v_lat_rad: tg.vla.as_slice(),
                    v_lon_rad: tg.vlo.as_slice(),
                    f_lat_rad: tg.fla.as_slice(),
                    f_lon_rad: tg.flo.as_slice(),
                    e1t: tg.e1t.as_slice(),
                    e2t: tg.e2t.as_slice(),
                    e1u: &[],
                    e2u: &[],
                    e1v: &[],
                    e2v: &[],
                    e1f: &[],
                    e2f: &[],
                    tmask: tg.tm.as_slice(),
                    umask: tg.um.as_slice(),
                    vmask: tg.vm.as_slice(),
                    fmask: &[],
                },
                weighting: twt_enum,
                dry_value,
            }
        }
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

    let tgt_mask_s = b_tmask_a.as_ref().map(BufND::as_slice);
    let (ub, vb, in_shape, n_outer) = borrow_uv_float(py, u, v, sy, sx)?;
    let b_e3u = borrow_opt_e3(py, e3u, &in_shape, sy, sx, "e3u")?;
    let b_e3v = borrow_opt_e3(py, e3v, &in_shape, sy, sx, "e3v")?;
    let e3u_s = as_e3_slice(&b_e3u, sy, sx);
    let e3v_s = as_e3_slice(&b_e3v, sy, sx);

    let (u_sl, v_sl) = (ub.as_slice(), vb.as_slice());
    let (uo, vo) = py
        .detach(|| match (u_sl, v_sl) {
            (FloatSlice::F32(us), FloatSlice::F32(vs)) => rs_regrid_cgrid_vector(
                us,
                vs,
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
            .map(|(uo, vo)| (OwnedFloatVec::F32(uo), OwnedFloatVec::F32(vo))),
            (FloatSlice::F64(us), FloatSlice::F64(vs)) => rs_regrid_cgrid_vector(
                us,
                vs,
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
            .map(|(uo, vo)| (OwnedFloatVec::F64(uo), OwnedFloatVec::F64(vo))),
            _ => unreachable!("borrow_uv_float ensures matching dtype"),
        })
        .map_err(error_to_py)?;

    let mut out_shape = in_shape[..in_shape.len() - 2].to_vec();
    out_shape.extend_from_slice(&tgt_shape);
    into_float_pair_tuple(py, uo, vo, &out_shape)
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
