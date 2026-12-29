//! PyO3 bindings for Pure-Rust 3D spherical Cartesian vector wind conversions,
//! curvilinear rotation cosines, and fused tiled CSR vector regridding (`MIR vector`).

use fullpos_horizontal::vector::ZeroAllocFloat;
use fullpos_horizontal::{
    apply_weights_csr_vector_f32, apply_weights_csr_vector_f64, cartesian_3d_to_uv_f32,
    cartesian_3d_to_uv_f64, curvilinear_rotation_angles as rs_curvilinear_rotation_angles,
    uv_to_cartesian_3d_f32, uv_to_cartesian_3d_f64, MissingValueMode,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyTuple;

use crate::ffi::{
    borrow_1d, borrow_2d_c, borrow_nd_c, borrow_optional_bool_mask_batch, dispatch_f32_f64,
    extract_opt_1d_f64, into_c_pyarray2, into_pyarray_1d_or_2d,
    into_pyarray_dyn as into_c_pyarray_nd, is_f32_array, Buf1D, Buf1Or2D, Buf2D, BufBoolMask,
    FfiFloat,
};
use crate::horizontal::parse_missing_value_mode;
use crate::{detach_scoped, error_to_py};

trait VectorDispatch: FfiFloat + ZeroAllocFloat {
    fn uv_to_cart(
        u: &[Self],
        v: &[Self],
        lats: &[f64],
        lons: &[f64],
        nf: usize,
    ) -> fullpos_core::Result<(Vec<Self>, Vec<Self>, Vec<Self>)>;
    fn cart_to_uv(
        vx: &[Self],
        vy: &[Self],
        vz: &[Self],
        lats: &[f64],
        lons: &[f64],
        nf: usize,
    ) -> fullpos_core::Result<(Vec<Self>, Vec<Self>)>;
    #[allow(clippy::too_many_arguments)]
    fn csr_vector(
        rp: &[u64],
        ci: &[u32],
        w: &[f64],
        n_src: usize,
        slat: &[f64],
        slon: &[f64],
        tlat: &[f64],
        tlon: &[f64],
        u: &[Self],
        v: &[Self],
        nf: usize,
        mask: Option<&[bool]>,
        mode: MissingValueMode,
        srot: Option<(&[f64], &[f64])>,
        trot: Option<(&[f64], &[f64])>,
    ) -> fullpos_core::Result<(Vec<Self>, Vec<Self>)>;
}

macro_rules! impl_vector_dispatch {
    ($T:ty, $u2c:ident, $c2u:ident, $csrv:ident) => {
        impl VectorDispatch for $T {
            fn uv_to_cart(
                u: &[$T],
                v: &[$T],
                lats: &[f64],
                lons: &[f64],
                nf: usize,
            ) -> fullpos_core::Result<(Vec<$T>, Vec<$T>, Vec<$T>)> {
                $u2c(u, v, lats, lons, nf)
            }
            fn cart_to_uv(
                vx: &[$T],
                vy: &[$T],
                vz: &[$T],
                lats: &[f64],
                lons: &[f64],
                nf: usize,
            ) -> fullpos_core::Result<(Vec<$T>, Vec<$T>)> {
                $c2u(vx, vy, vz, lats, lons, nf)
            }
            fn csr_vector(
                rp: &[u64],
                ci: &[u32],
                w: &[f64],
                n_src: usize,
                slat: &[f64],
                slon: &[f64],
                tlat: &[f64],
                tlon: &[f64],
                u: &[$T],
                v: &[$T],
                nf: usize,
                mask: Option<&[bool]>,
                mode: MissingValueMode,
                srot: Option<(&[f64], &[f64])>,
                trot: Option<(&[f64], &[f64])>,
            ) -> fullpos_core::Result<(Vec<$T>, Vec<$T>)> {
                $csrv(
                    rp, ci, w, n_src, slat, slon, tlat, tlon, u, v, nf, mask, mode, srot, trot,
                )
            }
        }
    };
}

impl_vector_dispatch!(
    f32,
    uv_to_cartesian_3d_f32,
    cartesian_3d_to_uv_f32,
    apply_weights_csr_vector_f32
);
impl_vector_dispatch!(
    f64,
    uv_to_cartesian_3d_f64,
    cartesian_3d_to_uv_f64,
    apply_weights_csr_vector_f64
);

fn borrow_optional_bool_mask<'py>(
    py: Python<'py>,
    obj: Option<&Bound<'py, PyAny>>,
    nfields: usize,
    n_src: usize,
) -> PyResult<Option<BufBoolMask<'py>>> {
    borrow_optional_bool_mask_batch(py, obj, nfields, n_src, "src_mask")
}

fn uv_to_cart_typed<'py, T: VectorDispatch>(
    py: Python<'py>,
    u: &Bound<'py, PyAny>,
    v: &Bound<'py, PyAny>,
    lats_rad: &[f64],
    lons_rad: &[f64],
) -> PyResult<Bound<'py, PyTuple>> {
    let u_b = borrow_nd_c::<T>(py, u, "u", T::DTYPE_NAME)?;
    let v_b = borrow_nd_c::<T>(py, v, "v", T::DTYPE_NAME)?;
    let shape = u_b.shape().to_vec();
    if v_b.shape() != shape.as_slice() {
        return Err(PyValueError::new_err(format!(
            "u shape {shape:?} does not match v shape {:?}",
            v_b.shape()
        )));
    }
    let Some(&npts) = shape.last() else {
        return Err(PyValueError::new_err(
            "u and v must have at least 1 dimension",
        ));
    };
    if npts != lats_rad.len() || npts != lons_rad.len() {
        return Err(PyValueError::new_err(format!(
            "trailing dimension {npts} does not match coordinate length {}",
            lats_rad.len()
        )));
    }
    let nfields = u_b
        .as_slice()
        .len()
        .checked_div(npts)
        .unwrap_or_else(|| shape[..shape.len() - 1].iter().product::<usize>().max(1));
    let u_s = u_b.as_slice();
    let v_s = v_b.as_slice();
    let (vx, vy, vz) = detach_scoped(py, || T::uv_to_cart(u_s, v_s, lats_rad, lons_rad, nfields))
        .map_err(error_to_py)?;
    let vx_py = into_c_pyarray_nd(py, vx, &shape)?;
    let vy_py = into_c_pyarray_nd(py, vy, &shape)?;
    let vz_py = into_c_pyarray_nd(py, vz, &shape)?;
    PyTuple::new(py, [vx_py, vy_py, vz_py])
}

/// Convert local geographic `(u, v)` vectors at `(lats_rad, lons_rad)` into 3D
/// unit-sphere Cartesian components `(vx, vy, vz)` with native `f32`/`f64` precision.
#[pyfunction]
fn uv_to_cartesian_3d<'py>(
    py: Python<'py>,
    u: &Bound<'py, PyAny>,
    v: &Bound<'py, PyAny>,
    lats_rad: &Bound<'py, PyAny>,
    lons_rad: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyTuple>> {
    let lat_b = borrow_1d::<f64>(py, lats_rad, "lats_rad", "float64")?;
    let lon_b = borrow_1d::<f64>(py, lons_rad, "lons_rad", "float64")?;
    dispatch_f32_f64!(
        is_f32_array(py, u) && is_f32_array(py, v),
        uv_to_cart_typed,
        (py, u, v, lat_b.as_slice(), lon_b.as_slice())
    )
}

fn cart_to_uv_typed<'py, T: VectorDispatch>(
    py: Python<'py>,
    vx: &Bound<'py, PyAny>,
    vy: &Bound<'py, PyAny>,
    vz: &Bound<'py, PyAny>,
    lats_rad: &[f64],
    lons_rad: &[f64],
) -> PyResult<Bound<'py, PyTuple>> {
    let vx_b = borrow_nd_c::<T>(py, vx, "vx", T::DTYPE_NAME)?;
    let vy_b = borrow_nd_c::<T>(py, vy, "vy", T::DTYPE_NAME)?;
    let vz_b = borrow_nd_c::<T>(py, vz, "vz", T::DTYPE_NAME)?;
    let shape = vx_b.shape().to_vec();
    if vy_b.shape() != shape.as_slice() || vz_b.shape() != shape.as_slice() {
        return Err(PyValueError::new_err(format!(
            "vx/vy/vz shapes must match: vx={shape:?}, vy={:?}, vz={:?}",
            vy_b.shape(),
            vz_b.shape()
        )));
    }
    let Some(&npts) = shape.last() else {
        return Err(PyValueError::new_err(
            "vx, vy, vz must have at least 1 dimension",
        ));
    };
    if npts != lats_rad.len() || npts != lons_rad.len() {
        return Err(PyValueError::new_err(format!(
            "trailing dimension {npts} does not match coordinate length {}",
            lats_rad.len()
        )));
    }
    let nfields = vx_b
        .as_slice()
        .len()
        .checked_div(npts)
        .unwrap_or_else(|| shape[..shape.len() - 1].iter().product::<usize>().max(1));
    let vx_s = vx_b.as_slice();
    let vy_s = vy_b.as_slice();
    let vz_s = vz_b.as_slice();
    let (u, v) = detach_scoped(py, || {
        T::cart_to_uv(vx_s, vy_s, vz_s, lats_rad, lons_rad, nfields)
    })
    .map_err(error_to_py)?;
    let u_py = into_c_pyarray_nd(py, u, &shape)?;
    let v_py = into_c_pyarray_nd(py, v, &shape)?;
    PyTuple::new(py, [u_py, v_py])
}

/// Project 3D unit-sphere Cartesian components `(vx, vy, vz)` back onto local
/// geographic `(u, v)` at `(lats_rad, lons_rad)` with native `f32`/`f64` precision.
#[pyfunction]
fn cartesian_3d_to_uv<'py>(
    py: Python<'py>,
    vx: &Bound<'py, PyAny>,
    vy: &Bound<'py, PyAny>,
    vz: &Bound<'py, PyAny>,
    lats_rad: &Bound<'py, PyAny>,
    lons_rad: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyTuple>> {
    let lat_b = borrow_1d::<f64>(py, lats_rad, "lats_rad", "float64")?;
    let lon_b = borrow_1d::<f64>(py, lons_rad, "lons_rad", "float64")?;
    dispatch_f32_f64!(
        is_f32_array(py, vx) && is_f32_array(py, vy) && is_f32_array(py, vz),
        cart_to_uv_typed,
        (py, vx, vy, vz, lat_b.as_slice(), lon_b.as_slice())
    )
}

/// Compute `(cos_alpha, sin_alpha)` grid-azimuth rotation cosines for a 2D `(ny, nx)`
/// curvilinear grid using 3D spherical tangent differences.
#[pyfunction]
#[pyo3(signature = (lats_rad, lons_rad, periodic_x=false))]
fn curvilinear_rotation_angles<'py>(
    py: Python<'py>,
    lats_rad: &Bound<'py, PyAny>,
    lons_rad: &Bound<'py, PyAny>,
    periodic_x: bool,
) -> PyResult<Bound<'py, PyTuple>> {
    let lat_b = borrow_2d_c::<f64>(py, lats_rad, "lats_rad", "float64")?;
    let lon_b = borrow_2d_c::<f64>(py, lons_rad, "lons_rad", "float64")?;
    let (ny, nx) = lat_b.shape();
    if lon_b.shape() != (ny, nx) {
        return Err(PyValueError::new_err(format!(
            "lats_rad shape ({ny}, {nx}) must match lons_rad shape {:?}",
            lon_b.shape()
        )));
    }
    let lat_s = lat_b.as_slice();
    let lon_s = lon_b.as_slice();
    let (ca, sa) = detach_scoped(py, || {
        rs_curvilinear_rotation_angles(lat_s, lon_s, ny, nx, periodic_x)
    })
    .map_err(error_to_py)?;
    PyTuple::new(
        py,
        [
            into_c_pyarray2(py, ca, ny, nx)?,
            into_c_pyarray2(py, sa, ny, nx)?,
        ],
    )
}

#[allow(clippy::too_many_arguments)]
fn csr_vector_apply_typed<'py, T: VectorDispatch>(
    py: Python<'py>,
    u: &Bound<'py, PyAny>,
    v: &Bound<'py, PyAny>,
    row_ptr: &[u64],
    col_idx: &[u32],
    weights: &[f64],
    n_src: usize,
    src_lats_rad: &[f64],
    src_lons_rad: &[f64],
    tgt_lats_rad: &[f64],
    tgt_lons_rad: &[f64],
    src_mask: Option<&Bound<'py, PyAny>>,
    missing_mode: MissingValueMode,
    src_rot: Option<(&[f64], &[f64])>,
    tgt_rot: Option<(&[f64], &[f64])>,
) -> PyResult<Bound<'py, PyTuple>> {
    let u_ndim: usize = u.getattr("ndim")?.extract()?;
    let v_ndim: usize = v.getattr("ndim")?.extract()?;
    if u_ndim != v_ndim {
        return Err(PyValueError::new_err(format!(
            "u and v must have the same number of dimensions, got {u_ndim}D and {v_ndim}D"
        )));
    }
    let n_tgt = row_ptr.len().saturating_sub(1);

    let (nfields, u_buf, v_buf) = match u_ndim {
        1 => {
            let u_b = borrow_1d::<T>(py, u, "u", T::DTYPE_NAME)?;
            let v_b = borrow_1d::<T>(py, v, "v", T::DTYPE_NAME)?;
            if u_b.len() != n_src || v_b.len() != n_src {
                return Err(PyValueError::new_err(format!(
                    "expected length {n_src}, got u={} and v={}",
                    u_b.len(),
                    v_b.len()
                )));
            }
            let to_buf = |b: Buf1D<'py, T>| match b {
                Buf1D::Borrowed(ro) => Buf1Or2D::Borrowed1(ro),
                Buf1D::Owned(v) => Buf1Or2D::Owned(v),
            };
            (1_usize, to_buf(u_b), to_buf(v_b))
        }
        2 => {
            let u_b = borrow_2d_c::<T>(py, u, "u", T::DTYPE_NAME)?;
            let v_b = borrow_2d_c::<T>(py, v, "v", T::DTYPE_NAME)?;
            let (nfields, cols_u) = u_b.shape();
            let (nfields_v, cols_v) = v_b.shape();
            if (nfields, cols_u) != (nfields_v, cols_v) {
                return Err(PyValueError::new_err(format!(
                    "u shape ({nfields}, {cols_u}) does not match v shape ({nfields_v}, {cols_v})"
                )));
            }
            if cols_u != n_src {
                return Err(PyValueError::new_err(format!(
                    "expected trailing source dimension {n_src}, got {cols_u}"
                )));
            }
            let to_buf = |b: Buf2D<'py, T>| match b {
                Buf2D::Borrowed { arr, .. } => Buf1Or2D::Borrowed2(arr),
                Buf2D::Owned { data, .. } => Buf1Or2D::Owned(data),
            };
            (nfields, to_buf(u_b), to_buf(v_b))
        }
        _ => {
            return Err(PyValueError::new_err(format!(
                "apply_weights_csr_vector expects 1D or 2D arrays, got {u_ndim}D"
            )));
        }
    };

    let mask_b = borrow_optional_bool_mask(py, src_mask, nfields, n_src)?;
    let mask_s = mask_b.as_ref().map(BufBoolMask::as_slice);
    let u_s = u_buf.as_slice();
    let v_s = v_buf.as_slice();
    let (u_out, v_out) = detach_scoped(py, || {
        T::csr_vector(
            row_ptr,
            col_idx,
            weights,
            n_src,
            src_lats_rad,
            src_lons_rad,
            tgt_lats_rad,
            tgt_lons_rad,
            u_s,
            v_s,
            nfields,
            mask_s,
            missing_mode,
            src_rot,
            tgt_rot,
        )
    })
    .map_err(error_to_py)?;
    PyTuple::new(
        py,
        [
            into_pyarray_1d_or_2d(py, u_out, u_ndim, nfields, n_tgt)?,
            into_pyarray_1d_or_2d(py, v_out, u_ndim, nfields, n_tgt)?,
        ],
    )
}

/// Fused target-row-tiled CSR 3D spherical vector regridding over in-memory or `mmap`
/// CSR buffers with coupled `(u, v)` validity masking and optional grid-azimuth rotation.
#[pyfunction]
#[pyo3(signature = (u, v, row_ptr, col_idx, weights, n_src, src_lats_rad, src_lons_rad, tgt_lats_rad, tgt_lons_rad, src_mask=None, missing_mode="missing_if_heaviest", src_cos_alpha=None, src_sin_alpha=None, tgt_cos_alpha=None, tgt_sin_alpha=None))]
#[allow(clippy::too_many_arguments)]
fn apply_weights_csr_vector<'py>(
    py: Python<'py>,
    u: &Bound<'py, PyAny>,
    v: &Bound<'py, PyAny>,
    row_ptr: &Bound<'py, PyAny>,
    col_idx: &Bound<'py, PyAny>,
    weights: &Bound<'py, PyAny>,
    n_src: usize,
    src_lats_rad: &Bound<'py, PyAny>,
    src_lons_rad: &Bound<'py, PyAny>,
    tgt_lats_rad: &Bound<'py, PyAny>,
    tgt_lons_rad: &Bound<'py, PyAny>,
    src_mask: Option<&Bound<'py, PyAny>>,
    missing_mode: &str,
    src_cos_alpha: Option<&Bound<'py, PyAny>>,
    src_sin_alpha: Option<&Bound<'py, PyAny>>,
    tgt_cos_alpha: Option<&Bound<'py, PyAny>>,
    tgt_sin_alpha: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyTuple>> {
    let rp_b = borrow_1d::<u64>(py, row_ptr, "row_ptr", "uint64")?;
    let ci_b = borrow_1d::<u32>(py, col_idx, "col_idx", "uint32")?;
    let w_b = borrow_1d::<f64>(py, weights, "weights", "float64")?;
    let slat_b = borrow_1d::<f64>(py, src_lats_rad, "src_lats_rad", "float64")?;
    let slon_b = borrow_1d::<f64>(py, src_lons_rad, "src_lons_rad", "float64")?;
    let tlat_b = borrow_1d::<f64>(py, tgt_lats_rad, "tgt_lats_rad", "float64")?;
    let tlon_b = borrow_1d::<f64>(py, tgt_lons_rad, "tgt_lons_rad", "float64")?;
    let miss_enum = parse_missing_value_mode(missing_mode)?;

    let src_ca = extract_opt_1d_f64(py, src_cos_alpha, "src_cos_alpha")?;
    let src_sa = extract_opt_1d_f64(py, src_sin_alpha, "src_sin_alpha")?;
    if src_ca.is_some() != src_sa.is_some() {
        return Err(PyValueError::new_err(
            "src_cos_alpha and src_sin_alpha must both be provided or both None",
        ));
    }
    let src_rot = match (src_ca.as_ref(), src_sa.as_ref()) {
        (Some(c), Some(s)) => Some((c.as_slice(), s.as_slice())),
        _ => None,
    };

    let tgt_ca = extract_opt_1d_f64(py, tgt_cos_alpha, "tgt_cos_alpha")?;
    let tgt_sa = extract_opt_1d_f64(py, tgt_sin_alpha, "tgt_sin_alpha")?;
    if tgt_ca.is_some() != tgt_sa.is_some() {
        return Err(PyValueError::new_err(
            "tgt_cos_alpha and tgt_sin_alpha must both be provided or both None",
        ));
    }
    let tgt_rot = match (tgt_ca.as_ref(), tgt_sa.as_ref()) {
        (Some(c), Some(s)) => Some((c.as_slice(), s.as_slice())),
        _ => None,
    };

    dispatch_f32_f64!(
        is_f32_array(py, u) && is_f32_array(py, v),
        csr_vector_apply_typed,
        (
            py,
            u,
            v,
            rp_b.as_slice(),
            ci_b.as_slice(),
            w_b.as_slice(),
            n_src,
            slat_b.as_slice(),
            slon_b.as_slice(),
            tlat_b.as_slice(),
            tlon_b.as_slice(),
            src_mask,
            miss_enum,
            src_rot,
            tgt_rot,
        )
    )
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(uv_to_cartesian_3d, m)?)?;
    m.add_function(wrap_pyfunction!(cartesian_3d_to_uv, m)?)?;
    m.add_function(wrap_pyfunction!(curvilinear_rotation_angles, m)?)?;
    m.add_function(wrap_pyfunction!(apply_weights_csr_vector, m)?)?;
    Ok(())
}
