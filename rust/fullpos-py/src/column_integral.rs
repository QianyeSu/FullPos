//! PyO3 bindings for general vertical mass-weighted column integrals (`fullpos-vertical`).
//!
//! Exposes four GIL-released (`py.detach`), native `f32`/`f64`, zero-copy entry points
//! supporting both 2D `(ncol, nlev)` and 3D strided `(n_outer, nlev, n_inner)` layouts:
//! - `column_integral`
//! - `diagnose_tcwv`
//! - `diagnose_ivt`
//! - `diagnose_column_energy`

use fullpos_core::FullposFloat;
use fullpos_vertical::{
    column_integral_strided_with_constants, diagnose_column_energy_strided_with_constants,
    diagnose_ivt_strided_with_constants, diagnose_tcwv_strided_with_constants,
    ColumnIntegralConfig, ThermodynamicConstants, VerticalCoord,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::constants::extract_constants;
use crate::ffi::{
    borrow_float_2d_or_3d, into_pyarray_float_collapsed, FloatBuf2Or3D, FloatSlice, OwnedFloatVec,
};
use crate::vertical_io::{
    build_pressure_coord, extract_bound_arg, extract_vertical_coord, is_f32_values,
    resolve_coord_kind, validate_matching_shape, ExtractedCoord,
};
use crate::{detach_scoped, error_to_py, extract_truthy};

#[inline(never)]
fn extract_matching_float<'py>(
    py: Python<'py>,
    obj: &Bound<'py, PyAny>,
    name: &str,
    use_f32: bool,
    ref_shape: (bool, usize, usize, usize),
) -> PyResult<FloatBuf2Or3D<'py>> {
    let (b3, bo, bl, bi, buf) = borrow_float_2d_or_3d(py, obj, name, use_f32)?;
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
fn extract_matching_float_opt<'py>(
    py: Python<'py>,
    obj: Option<&Bound<'py, PyAny>>,
    name: &str,
    use_f32: bool,
    ref_shape: (bool, usize, usize, usize),
) -> PyResult<Option<FloatBuf2Or3D<'py>>> {
    let Some(ob) = obj else {
        return Ok(None);
    };
    Ok(Some(extract_matching_float(
        py, ob, name, use_f32, ref_shape,
    )?))
}

fn dispatch_coord<T, R>(
    py: Python<'_>,
    coord_data: &ExtractedCoord<'_>,
    run_hybrid: impl FnOnce(VerticalCoord<'_, f64>) -> fullpos_core::Result<R> + Send,
    run_pf32: impl FnOnce(VerticalCoord<'_, f32>) -> fullpos_core::Result<R> + Send,
    run_pf64: impl FnOnce(VerticalCoord<'_, f64>) -> fullpos_core::Result<R> + Send,
) -> PyResult<R>
where
    T: FullposFloat,
    R: Send,
{
    match coord_data {
        ExtractedCoord::Hybrid { ak, bk, ps } => {
            let (ak_s, bk_s, ps_s) = (ak.as_slice(), bk.as_slice(), ps.as_slice());
            detach_scoped(py, || {
                run_hybrid(VerticalCoord::Hybrid {
                    ak: ak_s,
                    bk: bk_s,
                    ps: ps_s,
                })
            })
            .map_err(error_to_py)
        }
        ExtractedCoord::PressuresF32 {
            is_full,
            is_1d,
            p,
            ps,
        } => {
            let p_s = p.as_slice();
            let ps_opt_s = ps.as_ref().map(|b| b.as_slice());
            detach_scoped(py, || {
                run_pf32(build_pressure_coord(*is_full, p_s, *is_1d, ps_opt_s))
            })
            .map_err(error_to_py)
        }
        ExtractedCoord::PressuresF64 {
            is_full,
            is_1d,
            p,
            ps,
        } => {
            let p_s = p.as_slice();
            let ps_opt_s = ps.as_ref().map(|b| b.as_slice());
            detach_scoped(py, || {
                run_pf64(build_pressure_coord(*is_full, p_s, *is_1d, ps_opt_s))
            })
            .map_err(error_to_py)
        }
    }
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
    let tc = extract_constants(py, constants)?.unwrap_or_else(ThermodynamicConstants::default);
    let cfg = ColumnIntegralConfig {
        divide_by_g: extract_truthy(divide_by_g, true)?,
        skipna: extract_truthy(skipna, false)?,
    };
    let val_f32 = is_f32_values(py, values);
    let (is_3d, n_outer, nlev, n_inner, val_buf) =
        borrow_float_2d_or_3d(py, values, "values", val_f32)?;
    let pt_buf = extract_bound_arg(py, p_top, is_3d, n_outer, n_inner, "p_top")?;
    let pb_buf = extract_bound_arg(py, p_bottom, is_3d, n_outer, n_inner, "p_bottom")?;
    let coord_data = extract_vertical_coord(
        py, &kind, p_half, p_full, ak, bk, ps, is_3d, n_outer, nlev, n_inner, true, false,
    )?;
    let (pt_s, pb_s) = (pt_buf.as_spec(), pb_buf.as_spec());

    let out = match val_buf.as_slice() {
        FloatSlice::F32(val_s) => dispatch_coord::<f32, _>(
            py,
            &coord_data,
            |c| {
                column_integral_strided_with_constants::<f32, f64>(
                    val_s, n_outer, nlev, n_inner, c, pt_s, pb_s, cfg, &tc,
                )
            },
            |c| {
                column_integral_strided_with_constants::<f32, f32>(
                    val_s, n_outer, nlev, n_inner, c, pt_s, pb_s, cfg, &tc,
                )
            },
            |c| {
                column_integral_strided_with_constants::<f32, f64>(
                    val_s, n_outer, nlev, n_inner, c, pt_s, pb_s, cfg, &tc,
                )
            },
        )
        .map(OwnedFloatVec::F32)?,
        FloatSlice::F64(val_s) => dispatch_coord::<f64, _>(
            py,
            &coord_data,
            |c| {
                column_integral_strided_with_constants::<f64, f64>(
                    val_s, n_outer, nlev, n_inner, c, pt_s, pb_s, cfg, &tc,
                )
            },
            |c| {
                column_integral_strided_with_constants::<f64, f32>(
                    val_s, n_outer, nlev, n_inner, c, pt_s, pb_s, cfg, &tc,
                )
            },
            |c| {
                column_integral_strided_with_constants::<f64, f64>(
                    val_s, n_outer, nlev, n_inner, c, pt_s, pb_s, cfg, &tc,
                )
            },
        )
        .map(OwnedFloatVec::F64)?,
    };
    into_pyarray_float_collapsed(py, out, is_3d, n_outer, n_inner)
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
    let tc = extract_constants(py, constants)?.unwrap_or_else(ThermodynamicConstants::default);
    let skipna_b = extract_truthy(skipna, false)?;
    let val_f32 = is_f32_values(py, q);
    let (is_3d, n_outer, nlev, n_inner, q_buf) = borrow_float_2d_or_3d(py, q, "q", val_f32)?;
    let pt_buf = extract_bound_arg(py, p_top, is_3d, n_outer, n_inner, "p_top")?;
    let pb_buf = extract_bound_arg(py, p_bottom, is_3d, n_outer, n_inner, "p_bottom")?;
    let coord_data = extract_vertical_coord(
        py, &kind, p_half, p_full, ak, bk, ps, is_3d, n_outer, nlev, n_inner, true, false,
    )?;
    let (pt_s, pb_s) = (pt_buf.as_spec(), pb_buf.as_spec());

    let out = match q_buf.as_slice() {
        FloatSlice::F32(q_s) => dispatch_coord::<f32, _>(
            py,
            &coord_data,
            |c| {
                diagnose_tcwv_strided_with_constants::<f32, f64>(
                    q_s, n_outer, nlev, n_inner, c, pt_s, pb_s, skipna_b, &tc,
                )
            },
            |c| {
                diagnose_tcwv_strided_with_constants::<f32, f32>(
                    q_s, n_outer, nlev, n_inner, c, pt_s, pb_s, skipna_b, &tc,
                )
            },
            |c| {
                diagnose_tcwv_strided_with_constants::<f32, f64>(
                    q_s, n_outer, nlev, n_inner, c, pt_s, pb_s, skipna_b, &tc,
                )
            },
        )
        .map(OwnedFloatVec::F32)?,
        FloatSlice::F64(q_s) => dispatch_coord::<f64, _>(
            py,
            &coord_data,
            |c| {
                diagnose_tcwv_strided_with_constants::<f64, f64>(
                    q_s, n_outer, nlev, n_inner, c, pt_s, pb_s, skipna_b, &tc,
                )
            },
            |c| {
                diagnose_tcwv_strided_with_constants::<f64, f32>(
                    q_s, n_outer, nlev, n_inner, c, pt_s, pb_s, skipna_b, &tc,
                )
            },
            |c| {
                diagnose_tcwv_strided_with_constants::<f64, f64>(
                    q_s, n_outer, nlev, n_inner, c, pt_s, pb_s, skipna_b, &tc,
                )
            },
        )
        .map(OwnedFloatVec::F64)?,
    };
    into_pyarray_float_collapsed(py, out, is_3d, n_outer, n_inner)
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
    let tc = extract_constants(py, constants)?.unwrap_or_else(ThermodynamicConstants::default);
    let skipna_b = extract_truthy(skipna, false)?;
    let all_f32 = is_f32_values(py, q) && is_f32_values(py, u) && is_f32_values(py, v);

    let (is_3d, n_outer, nlev, n_inner, q_buf) = borrow_float_2d_or_3d(py, q, "q", all_f32)?;
    let ref_shape = (is_3d, n_outer, nlev, n_inner);
    let u_buf = extract_matching_float(py, u, "u", all_f32, ref_shape)?;
    let v_buf = extract_matching_float(py, v, "v", all_f32, ref_shape)?;
    let pt_buf = extract_bound_arg(py, p_top, is_3d, n_outer, n_inner, "p_top")?;
    let pb_buf = extract_bound_arg(py, p_bottom, is_3d, n_outer, n_inner, "p_bottom")?;
    let coord_data = extract_vertical_coord(
        py, &kind, p_half, p_full, ak, bk, ps, is_3d, n_outer, nlev, n_inner, true, false,
    )?;
    let (pt_s, pb_s) = (pt_buf.as_spec(), pb_buf.as_spec());

    let (iu, iv, im) = match (q_buf.as_slice(), u_buf.as_slice(), v_buf.as_slice()) {
        (FloatSlice::F32(qs), FloatSlice::F32(us), FloatSlice::F32(vs)) => {
            let (iu, iv, im) = dispatch_coord::<f32, _>(
                py,
                &coord_data,
                |c| {
                    diagnose_ivt_strided_with_constants::<f32, f64>(
                        qs, us, vs, n_outer, nlev, n_inner, c, pt_s, pb_s, skipna_b, &tc,
                    )
                },
                |c| {
                    diagnose_ivt_strided_with_constants::<f32, f32>(
                        qs, us, vs, n_outer, nlev, n_inner, c, pt_s, pb_s, skipna_b, &tc,
                    )
                },
                |c| {
                    diagnose_ivt_strided_with_constants::<f32, f64>(
                        qs, us, vs, n_outer, nlev, n_inner, c, pt_s, pb_s, skipna_b, &tc,
                    )
                },
            )?;
            (
                OwnedFloatVec::F32(iu),
                OwnedFloatVec::F32(iv),
                OwnedFloatVec::F32(im),
            )
        }
        (FloatSlice::F64(qs), FloatSlice::F64(us), FloatSlice::F64(vs)) => {
            let (iu, iv, im) = dispatch_coord::<f64, _>(
                py,
                &coord_data,
                |c| {
                    diagnose_ivt_strided_with_constants::<f64, f64>(
                        qs, us, vs, n_outer, nlev, n_inner, c, pt_s, pb_s, skipna_b, &tc,
                    )
                },
                |c| {
                    diagnose_ivt_strided_with_constants::<f64, f32>(
                        qs, us, vs, n_outer, nlev, n_inner, c, pt_s, pb_s, skipna_b, &tc,
                    )
                },
                |c| {
                    diagnose_ivt_strided_with_constants::<f64, f64>(
                        qs, us, vs, n_outer, nlev, n_inner, c, pt_s, pb_s, skipna_b, &tc,
                    )
                },
            )?;
            (
                OwnedFloatVec::F64(iu),
                OwnedFloatVec::F64(iv),
                OwnedFloatVec::F64(im),
            )
        }
        _ => unreachable!("all_f32 ensures uniform dtype"),
    };
    Ok((
        into_pyarray_float_collapsed(py, iu, is_3d, n_outer, n_inner)?,
        into_pyarray_float_collapsed(py, iv, is_3d, n_outer, n_inner)?,
        into_pyarray_float_collapsed(py, im, is_3d, n_outer, n_inner)?,
    ))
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
    let tc = extract_constants(py, constants)?.unwrap_or_else(ThermodynamicConstants::default);
    let skipna_b = extract_truthy(skipna, false)?;
    if u.is_some() != v.is_some() {
        return Err(PyValueError::new_err(
            "u and v must both be provided together to compute kinetic energy",
        ));
    }
    let all_f32 = is_f32_values(py, t)
        && q.is_none_or(|x| is_f32_values(py, x))
        && phi.is_none_or(|x| is_f32_values(py, x))
        && u.is_none_or(|x| is_f32_values(py, x))
        && v.is_none_or(|x| is_f32_values(py, x));

    let (is_3d, n_outer, nlev, n_inner, t_buf) = borrow_float_2d_or_3d(py, t, "t", all_f32)?;
    let ref_shape = (is_3d, n_outer, nlev, n_inner);
    let q_buf = extract_matching_float_opt(py, q, "q", all_f32, ref_shape)?;
    let phi_buf = extract_matching_float_opt(py, phi, "phi", all_f32, ref_shape)?;
    let u_buf = extract_matching_float_opt(py, u, "u", all_f32, ref_shape)?;
    let v_buf = extract_matching_float_opt(py, v, "v", all_f32, ref_shape)?;
    let orog_buf = extract_bound_arg(py, orog, is_3d, n_outer, n_inner, "orog")?;
    let pt_buf = extract_bound_arg(py, p_top, is_3d, n_outer, n_inner, "p_top")?;
    let pb_buf = extract_bound_arg(py, p_bottom, is_3d, n_outer, n_inner, "p_bottom")?;
    let coord_data = extract_vertical_coord(
        py, &kind, p_half, p_full, ak, bk, ps, is_3d, n_outer, nlev, n_inner, true, false,
    )?;
    let (orog_s, pt_s, pb_s) = (orog_buf.as_spec(), pt_buf.as_spec(), pb_buf.as_spec());

    let (dse, mse, ke) = match t_buf.as_slice() {
        FloatSlice::F32(t_s) => {
            let q_s = q_buf.as_ref().map(|b| b.as_slice().as_f32());
            let phi_s = phi_buf.as_ref().map(|b| b.as_slice().as_f32());
            let u_s = u_buf.as_ref().map(|b| b.as_slice().as_f32());
            let v_s = v_buf.as_ref().map(|b| b.as_slice().as_f32());
            let res = dispatch_coord::<f32, _>(
                py,
                &coord_data,
                |c| {
                    diagnose_column_energy_strided_with_constants::<f32, f64>(
                        t_s, q_s, phi_s, u_s, v_s, orog_s, n_outer, nlev, n_inner, c, pt_s, pb_s,
                        skipna_b, &tc,
                    )
                },
                |c| {
                    diagnose_column_energy_strided_with_constants::<f32, f32>(
                        t_s, q_s, phi_s, u_s, v_s, orog_s, n_outer, nlev, n_inner, c, pt_s, pb_s,
                        skipna_b, &tc,
                    )
                },
                |c| {
                    diagnose_column_energy_strided_with_constants::<f32, f64>(
                        t_s, q_s, phi_s, u_s, v_s, orog_s, n_outer, nlev, n_inner, c, pt_s, pb_s,
                        skipna_b, &tc,
                    )
                },
            )?;
            (
                OwnedFloatVec::F32(res.dse),
                res.mse.map(OwnedFloatVec::F32),
                res.ke.map(OwnedFloatVec::F32),
            )
        }
        FloatSlice::F64(t_s) => {
            let q_s = q_buf.as_ref().map(|b| b.as_slice().as_f64());
            let phi_s = phi_buf.as_ref().map(|b| b.as_slice().as_f64());
            let u_s = u_buf.as_ref().map(|b| b.as_slice().as_f64());
            let v_s = v_buf.as_ref().map(|b| b.as_slice().as_f64());
            let res = dispatch_coord::<f64, _>(
                py,
                &coord_data,
                |c| {
                    diagnose_column_energy_strided_with_constants::<f64, f64>(
                        t_s, q_s, phi_s, u_s, v_s, orog_s, n_outer, nlev, n_inner, c, pt_s, pb_s,
                        skipna_b, &tc,
                    )
                },
                |c| {
                    diagnose_column_energy_strided_with_constants::<f64, f32>(
                        t_s, q_s, phi_s, u_s, v_s, orog_s, n_outer, nlev, n_inner, c, pt_s, pb_s,
                        skipna_b, &tc,
                    )
                },
                |c| {
                    diagnose_column_energy_strided_with_constants::<f64, f64>(
                        t_s, q_s, phi_s, u_s, v_s, orog_s, n_outer, nlev, n_inner, c, pt_s, pb_s,
                        skipna_b, &tc,
                    )
                },
            )?;
            (
                OwnedFloatVec::F64(res.dse),
                res.mse.map(OwnedFloatVec::F64),
                res.ke.map(OwnedFloatVec::F64),
            )
        }
    };
    let dse_py = into_pyarray_float_collapsed(py, dse, is_3d, n_outer, n_inner)?;
    let mse_py = mse
        .map(|v| into_pyarray_float_collapsed(py, v, is_3d, n_outer, n_inner))
        .transpose()?;
    let ke_py = ke
        .map(|v| into_pyarray_float_collapsed(py, v, is_3d, n_outer, n_inner))
        .transpose()?;
    Ok((dse_py, mse_py, ke_py))
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(column_integral, m)?)?;
    m.add_function(wrap_pyfunction!(diagnose_tcwv, m)?)?;
    m.add_function(wrap_pyfunction!(diagnose_ivt, m)?)?;
    m.add_function(wrap_pyfunction!(diagnose_column_energy, m)?)?;
    Ok(())
}
