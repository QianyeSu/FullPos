//! PyO3 bindings for general vertical mass-weighted column integrals (`fullpos-vertical`).
//!
//! Exposes four GIL-released (`py.detach`), native `f32`/`f64`, zero-copy entry points
//! supporting both 2D `(ncol, nlev)` and 3D strided `(n_outer, nlev, n_inner)` layouts:
//! - `column_integral`
//! - `diagnose_tcwv`
//! - `diagnose_ivt`
//! - `diagnose_column_energy`

use fullpos_kernels::vertical::{
    column_integral_strided_with_constants, diagnose_column_energy_strided_with_constants,
    diagnose_ivt_strided_with_constants, diagnose_tcwv_strided_with_constants,
};
use fullpos_vertical::{ColumnIntegralConfig, ThermodynamicConstants, ZeroAllocFloat};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::constants::extract_constants;
use crate::extract_truthy;
use crate::ffi::{dispatch_f32_f64, FfiFloat};
use crate::vertical_io::{
    extract_bound_arg, extract_values_2d_or_3d, extract_vertical_coord, is_f32_values,
    resolve_coord_kind, run_coord, validate_matching_shape, vec_to_collapsed_pyarray, Buf2Or3D,
    CoordKind,
};

#[inline(never)]
fn extract_matching<'py, T: FfiFloat>(
    py: Python<'py>,
    obj: &Bound<'py, PyAny>,
    name: &str,
    ref_shape: (bool, usize, usize, usize),
) -> PyResult<Buf2Or3D<'py, T>> {
    let (b3, bo, bl, bi, buf) = extract_values_2d_or_3d::<T>(py, obj, name, T::DTYPE_NAME)?;
    validate_matching_shape(
        name,
        ref_shape.0,
        ref_shape.1,
        ref_shape.2,
        ref_shape.3,
        b3,
        bo,
        bl,
        bi,
    )?;
    Ok(buf)
}

#[inline(never)]
fn extract_matching_opt<'py, T: FfiFloat>(
    py: Python<'py>,
    obj: Option<&Bound<'py, PyAny>>,
    name: &str,
    ref_shape: (bool, usize, usize, usize),
) -> PyResult<Option<Buf2Or3D<'py, T>>> {
    obj.map(|ob| extract_matching::<T>(py, ob, name, ref_shape))
        .transpose()
}

#[allow(clippy::too_many_arguments)]
fn run_scalar_integral<'py, T: FfiFloat + ZeroAllocFloat>(
    py: Python<'py>,
    values: &Bound<'py, PyAny>,
    val_name: &str,
    kind: &CoordKind,
    p_half: Option<&Bound<'py, PyAny>>,
    p_full: Option<&Bound<'py, PyAny>>,
    ak: Option<&Bound<'py, PyAny>>,
    bk: Option<&Bound<'py, PyAny>>,
    ps: Option<&Bound<'py, PyAny>>,
    p_top: Option<&Bound<'py, PyAny>>,
    p_bottom: Option<&Bound<'py, PyAny>>,
    cfg: ColumnIntegralConfig,
    is_tcwv: bool,
    tc: &ThermodynamicConstants,
) -> PyResult<Bound<'py, PyAny>> {
    let (is_3d, n_outer, nlev, n_inner, val_buf) =
        extract_values_2d_or_3d::<T>(py, values, val_name, T::DTYPE_NAME)?;
    let pt_buf = extract_bound_arg(py, p_top, is_3d, n_outer, n_inner, "p_top")?;
    let pb_buf = extract_bound_arg(py, p_bottom, is_3d, n_outer, n_inner, "p_bottom")?;
    let coord_data = extract_vertical_coord(
        py, kind, p_half, p_full, ak, bk, ps, is_3d, n_outer, nlev, n_inner, true, false,
    )?;
    let (val_s, pt_s, pb_s) = (val_buf.as_slice(), pt_buf.as_spec(), pb_buf.as_spec());
    let out = run_coord!(py, &coord_data, |c| {
        if is_tcwv {
            diagnose_tcwv_strided_with_constants::<T, _>(
                val_s, n_outer, nlev, n_inner, c, pt_s, pb_s, cfg.skipna, tc,
            )
        } else {
            column_integral_strided_with_constants::<T, _>(
                val_s, n_outer, nlev, n_inner, c, pt_s, pb_s, cfg, tc,
            )
        }
    })?;
    vec_to_collapsed_pyarray(py, out, is_3d, n_outer, n_inner)
}

#[allow(clippy::too_many_arguments)]
fn run_ivt<'py, T: FfiFloat + ZeroAllocFloat>(
    py: Python<'py>,
    q: &Bound<'py, PyAny>,
    u: &Bound<'py, PyAny>,
    v: &Bound<'py, PyAny>,
    kind: &CoordKind,
    p_half: Option<&Bound<'py, PyAny>>,
    p_full: Option<&Bound<'py, PyAny>>,
    ak: Option<&Bound<'py, PyAny>>,
    bk: Option<&Bound<'py, PyAny>>,
    ps: Option<&Bound<'py, PyAny>>,
    p_top: Option<&Bound<'py, PyAny>>,
    p_bottom: Option<&Bound<'py, PyAny>>,
    skipna_b: bool,
    tc: &ThermodynamicConstants,
) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>, Bound<'py, PyAny>)> {
    let (is_3d, n_outer, nlev, n_inner, q_buf) =
        extract_values_2d_or_3d::<T>(py, q, "q", T::DTYPE_NAME)?;
    let ref_shape = (is_3d, n_outer, nlev, n_inner);
    let u_buf = extract_matching::<T>(py, u, "u", ref_shape)?;
    let v_buf = extract_matching::<T>(py, v, "v", ref_shape)?;
    let pt_buf = extract_bound_arg(py, p_top, is_3d, n_outer, n_inner, "p_top")?;
    let pb_buf = extract_bound_arg(py, p_bottom, is_3d, n_outer, n_inner, "p_bottom")?;
    let coord_data = extract_vertical_coord(
        py, kind, p_half, p_full, ak, bk, ps, is_3d, n_outer, nlev, n_inner, true, false,
    )?;
    let (qs, us, vs) = (q_buf.as_slice(), u_buf.as_slice(), v_buf.as_slice());
    let (pt_s, pb_s) = (pt_buf.as_spec(), pb_buf.as_spec());
    let (iu, iv, im) = run_coord!(py, &coord_data, |c| {
        diagnose_ivt_strided_with_constants::<T, _>(
            qs, us, vs, n_outer, nlev, n_inner, c, pt_s, pb_s, skipna_b, tc,
        )
    })?;
    Ok((
        vec_to_collapsed_pyarray(py, iu, is_3d, n_outer, n_inner)?,
        vec_to_collapsed_pyarray(py, iv, is_3d, n_outer, n_inner)?,
        vec_to_collapsed_pyarray(py, im, is_3d, n_outer, n_inner)?,
    ))
}

#[allow(clippy::too_many_arguments)]
fn run_column_energy<'py, T: FfiFloat + ZeroAllocFloat>(
    py: Python<'py>,
    t: &Bound<'py, PyAny>,
    q: Option<&Bound<'py, PyAny>>,
    phi: Option<&Bound<'py, PyAny>>,
    u: Option<&Bound<'py, PyAny>>,
    v: Option<&Bound<'py, PyAny>>,
    orog: Option<&Bound<'py, PyAny>>,
    kind: &CoordKind,
    p_half: Option<&Bound<'py, PyAny>>,
    p_full: Option<&Bound<'py, PyAny>>,
    ak: Option<&Bound<'py, PyAny>>,
    bk: Option<&Bound<'py, PyAny>>,
    ps: Option<&Bound<'py, PyAny>>,
    p_top: Option<&Bound<'py, PyAny>>,
    p_bottom: Option<&Bound<'py, PyAny>>,
    skipna_b: bool,
    tc: &ThermodynamicConstants,
) -> PyResult<EnergyPyOutput<'py>> {
    let (is_3d, n_outer, nlev, n_inner, t_buf) =
        extract_values_2d_or_3d::<T>(py, t, "t", T::DTYPE_NAME)?;
    let ref_shape = (is_3d, n_outer, nlev, n_inner);
    let q_buf = extract_matching_opt::<T>(py, q, "q", ref_shape)?;
    let phi_buf = extract_matching_opt::<T>(py, phi, "phi", ref_shape)?;
    let u_buf = extract_matching_opt::<T>(py, u, "u", ref_shape)?;
    let v_buf = extract_matching_opt::<T>(py, v, "v", ref_shape)?;
    let orog_buf = extract_bound_arg(py, orog, is_3d, n_outer, n_inner, "orog")?;
    let pt_buf = extract_bound_arg(py, p_top, is_3d, n_outer, n_inner, "p_top")?;
    let pb_buf = extract_bound_arg(py, p_bottom, is_3d, n_outer, n_inner, "p_bottom")?;
    let coord_data = extract_vertical_coord(
        py, kind, p_half, p_full, ak, bk, ps, is_3d, n_outer, nlev, n_inner, true, false,
    )?;
    let t_s = t_buf.as_slice();
    let q_s = q_buf.as_ref().map(Buf2Or3D::as_slice);
    let phi_s = phi_buf.as_ref().map(Buf2Or3D::as_slice);
    let u_s = u_buf.as_ref().map(Buf2Or3D::as_slice);
    let v_s = v_buf.as_ref().map(Buf2Or3D::as_slice);
    let (orog_s, pt_s, pb_s) = (orog_buf.as_spec(), pt_buf.as_spec(), pb_buf.as_spec());
    let res = run_coord!(py, &coord_data, |c| {
        diagnose_column_energy_strided_with_constants::<T, _>(
            t_s, q_s, phi_s, u_s, v_s, orog_s, n_outer, nlev, n_inner, c, pt_s, pb_s, skipna_b, tc,
        )
    })?;
    let dse_py = vec_to_collapsed_pyarray(py, res.dse, is_3d, n_outer, n_inner)?;
    let mse_py = res
        .mse
        .map(|v| vec_to_collapsed_pyarray(py, v, is_3d, n_outer, n_inner))
        .transpose()?;
    let ke_py = res
        .ke
        .map(|v| vec_to_collapsed_pyarray(py, v, is_3d, n_outer, n_inner))
        .transpose()?;
    Ok((dse_py, mse_py, ke_py))
}

/// Generic strided column integral `(1/g) * integral_{p_top}^{p_bottom} X dp`.
#[pyfunction]
#[pyo3(signature = (
    values,
    *,
    p_half=None,
    p_full=None,
    ak=None,
    bk=None,
    ps=None,
    p_top=None,
    p_bottom=None,
    divide_by_g=None,
    skipna=None,
    constants=None
))]
#[allow(clippy::too_many_arguments)]
fn column_integral<'py>(
    py: Python<'py>,
    values: &Bound<'py, PyAny>,
    p_half: Option<&Bound<'py, PyAny>>,
    p_full: Option<&Bound<'py, PyAny>>,
    ak: Option<&Bound<'py, PyAny>>,
    bk: Option<&Bound<'py, PyAny>>,
    ps: Option<&Bound<'py, PyAny>>,
    p_top: Option<&Bound<'py, PyAny>>,
    p_bottom: Option<&Bound<'py, PyAny>>,
    divide_by_g: Option<&Bound<'py, PyAny>>,
    skipna: Option<&Bound<'py, PyAny>>,
    constants: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyAny>> {
    let kind = resolve_coord_kind(p_half, p_full, ak, bk)?;
    let tc = extract_constants(py, constants)?.unwrap_or_default();
    let cfg = ColumnIntegralConfig {
        divide_by_g: extract_truthy(divide_by_g, true)?,
        skipna: extract_truthy(skipna, false)?,
    };
    dispatch_f32_f64!(
        is_f32_values(py, values),
        run_scalar_integral,
        (
            py, values, "values", &kind, p_half, p_full, ak, bk, ps, p_top, p_bottom, cfg, false,
            &tc
        )
    )
}

/// Fused Total Column Water Vapor `TCWV = (1/g) * integral q dp` [`kg m-2`].
#[pyfunction]
#[pyo3(signature = (
    q,
    *,
    p_half=None,
    p_full=None,
    ak=None,
    bk=None,
    ps=None,
    p_top=None,
    p_bottom=None,
    skipna=None,
    constants=None
))]
#[allow(clippy::too_many_arguments)]
fn diagnose_tcwv<'py>(
    py: Python<'py>,
    q: &Bound<'py, PyAny>,
    p_half: Option<&Bound<'py, PyAny>>,
    p_full: Option<&Bound<'py, PyAny>>,
    ak: Option<&Bound<'py, PyAny>>,
    bk: Option<&Bound<'py, PyAny>>,
    ps: Option<&Bound<'py, PyAny>>,
    p_top: Option<&Bound<'py, PyAny>>,
    p_bottom: Option<&Bound<'py, PyAny>>,
    skipna: Option<&Bound<'py, PyAny>>,
    constants: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyAny>> {
    let kind = resolve_coord_kind(p_half, p_full, ak, bk)?;
    let tc = extract_constants(py, constants)?.unwrap_or_default();
    let cfg = ColumnIntegralConfig {
        divide_by_g: true,
        skipna: extract_truthy(skipna, false)?,
    };
    dispatch_f32_f64!(
        is_f32_values(py, q),
        run_scalar_integral,
        (py, q, "q", &kind, p_half, p_full, ak, bk, ps, p_top, p_bottom, cfg, true, &tc)
    )
}

/// Fused single-pass Integrated Vapor Transport `(ivt_u, ivt_v, ivt)` [`kg m-1 s-1`].
#[pyfunction]
#[pyo3(signature = (
    q,
    u,
    v,
    *,
    p_half=None,
    p_full=None,
    ak=None,
    bk=None,
    ps=None,
    p_top=None,
    p_bottom=None,
    skipna=None,
    constants=None
))]
#[allow(clippy::too_many_arguments)]
fn diagnose_ivt<'py>(
    py: Python<'py>,
    q: &Bound<'py, PyAny>,
    u: &Bound<'py, PyAny>,
    v: &Bound<'py, PyAny>,
    p_half: Option<&Bound<'py, PyAny>>,
    p_full: Option<&Bound<'py, PyAny>>,
    ak: Option<&Bound<'py, PyAny>>,
    bk: Option<&Bound<'py, PyAny>>,
    ps: Option<&Bound<'py, PyAny>>,
    p_top: Option<&Bound<'py, PyAny>>,
    p_bottom: Option<&Bound<'py, PyAny>>,
    skipna: Option<&Bound<'py, PyAny>>,
    constants: Option<&Bound<'py, PyAny>>,
) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>, Bound<'py, PyAny>)> {
    let kind = resolve_coord_kind(p_half, p_full, ak, bk)?;
    let tc = extract_constants(py, constants)?.unwrap_or_default();
    let skipna_b = extract_truthy(skipna, false)?;
    let all_f32 = [q, u, v].into_iter().all(|x| is_f32_values(py, x));
    dispatch_f32_f64!(
        all_f32,
        run_ivt,
        (py, q, u, v, &kind, p_half, p_full, ak, bk, ps, p_top, p_bottom, skipna_b, &tc)
    )
}

type EnergyPyOutput<'py> = (
    Bound<'py, PyAny>,
    Option<Bound<'py, PyAny>>,
    Option<Bound<'py, PyAny>>,
);

/// Fused single-pass Dry/Moist Static Energy and optional Kinetic Energy column integrals.
#[pyfunction]
#[pyo3(signature = (
    t,
    q=None,
    *,
    phi=None,
    u=None,
    v=None,
    orog=None,
    p_half=None,
    p_full=None,
    ak=None,
    bk=None,
    ps=None,
    p_top=None,
    p_bottom=None,
    skipna=None,
    constants=None
))]
#[allow(clippy::too_many_arguments)]
fn diagnose_column_energy<'py>(
    py: Python<'py>,
    t: &Bound<'py, PyAny>,
    q: Option<&Bound<'py, PyAny>>,
    phi: Option<&Bound<'py, PyAny>>,
    u: Option<&Bound<'py, PyAny>>,
    v: Option<&Bound<'py, PyAny>>,
    orog: Option<&Bound<'py, PyAny>>,
    p_half: Option<&Bound<'py, PyAny>>,
    p_full: Option<&Bound<'py, PyAny>>,
    ak: Option<&Bound<'py, PyAny>>,
    bk: Option<&Bound<'py, PyAny>>,
    ps: Option<&Bound<'py, PyAny>>,
    p_top: Option<&Bound<'py, PyAny>>,
    p_bottom: Option<&Bound<'py, PyAny>>,
    skipna: Option<&Bound<'py, PyAny>>,
    constants: Option<&Bound<'py, PyAny>>,
) -> PyResult<EnergyPyOutput<'py>> {
    let kind = resolve_coord_kind(p_half, p_full, ak, bk)?;
    let tc = extract_constants(py, constants)?.unwrap_or_default();
    let skipna_b = extract_truthy(skipna, false)?;
    if u.is_some() != v.is_some() {
        return Err(PyValueError::new_err(
            "u and v must both be provided together to compute kinetic energy",
        ));
    }
    let all_f32 = is_f32_values(py, t)
        && [q, phi, u, v]
            .into_iter()
            .flatten()
            .all(|x| is_f32_values(py, x));
    dispatch_f32_f64!(
        all_f32,
        run_column_energy,
        (
            py, t, q, phi, u, v, orog, &kind, p_half, p_full, ak, bk, ps, p_top, p_bottom,
            skipna_b, &tc
        )
    )
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(column_integral, m)?)?;
    m.add_function(wrap_pyfunction!(diagnose_tcwv, m)?)?;
    m.add_function(wrap_pyfunction!(diagnose_ivt, m)?)?;
    m.add_function(wrap_pyfunction!(diagnose_column_energy, m)?)?;
    Ok(())
}
