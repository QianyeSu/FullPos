//! PyO3 bindings for general vertical mass-weighted column integrals (`fullpos-vertical`).
//!
//! Exposes four GIL-released (`py.detach`), native `f32`/`f64`, zero-copy entry points
//! supporting both 2D `(ncol, nlev)` and 3D strided `(n_outer, nlev, n_inner)` layouts:
//! - `column_integral`
//! - `diagnose_tcwv`
//! - `diagnose_ivt`
//! - `diagnose_column_energy`

use fullpos_vertical::{
    column_integral_strided, column_integral_strided_with_constants,
    diagnose_column_energy_strided, diagnose_column_energy_strided_with_constants,
    diagnose_ivt_strided, diagnose_ivt_strided_with_constants, diagnose_tcwv_strided,
    diagnose_tcwv_strided_with_constants, ColumnIntegralConfig, VerticalCoord,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::constants::extract_constants;
use crate::vertical_io::{
    build_pressure_coord, extract_bound_arg, extract_values_2d_or_3d, extract_vertical_coord,
    is_f32_values, resolve_coord_kind, validate_matching_shape, vec_to_collapsed_pyarray,
    ExtractedCoord,
};
use crate::{detach_scoped, error_to_py, extract_truthy};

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
    let tc_opt = extract_constants(py, constants)?;
    let cfg = ColumnIntegralConfig {
        divide_by_g: extract_truthy(divide_by_g, true)?,
        skipna: extract_truthy(skipna, false)?,
    };
    let val_f32 = is_f32_values(values);

    macro_rules! run_typed {
        ($T:ty, $dt_name:expr) => {{
            let (is_3d, n_outer, nlev, n_inner, val_buf) =
                extract_values_2d_or_3d::<$T>(py, values, "values", $dt_name)?;
            let pt_buf = extract_bound_arg(py, p_top, is_3d, n_outer, n_inner, "p_top")?;
            let pb_buf = extract_bound_arg(py, p_bottom, is_3d, n_outer, n_inner, "p_bottom")?;
            let val_s = val_buf.as_slice();
            let pt_s = pt_buf.as_spec();
            let pb_s = pb_buf.as_spec();
            let coord_data = extract_vertical_coord(
                py, &kind, p_half, p_full, ak, bk, ps, is_3d, n_outer, nlev, n_inner, true, false,
            )?;
            let out: Vec<$T> = match &coord_data {
                ExtractedCoord::Hybrid { ak, bk, ps } => {
                    let (ak_s, bk_s, ps_s) = (ak.as_slice(), bk.as_slice(), ps.as_slice());
                    detach_scoped(py, || {
                        let coord = VerticalCoord::Hybrid {
                            ak: ak_s,
                            bk: bk_s,
                            ps: ps_s,
                        };
                        match tc_opt.as_ref() {
                            Some(tc) => column_integral_strided_with_constants::<$T, f64>(
                                val_s, n_outer, nlev, n_inner, coord, pt_s, pb_s, cfg, tc,
                            ),
                            None => column_integral_strided::<$T, f64>(
                                val_s, n_outer, nlev, n_inner, coord, pt_s, pb_s, cfg,
                            ),
                        }
                    })
                    .map_err(error_to_py)?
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
                        let coord = build_pressure_coord(*is_full, p_s, *is_1d, ps_opt_s);
                        match tc_opt.as_ref() {
                            Some(tc) => column_integral_strided_with_constants::<$T, f32>(
                                val_s, n_outer, nlev, n_inner, coord, pt_s, pb_s, cfg, tc,
                            ),
                            None => column_integral_strided::<$T, f32>(
                                val_s, n_outer, nlev, n_inner, coord, pt_s, pb_s, cfg,
                            ),
                        }
                    })
                    .map_err(error_to_py)?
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
                        let coord = build_pressure_coord(*is_full, p_s, *is_1d, ps_opt_s);
                        match tc_opt.as_ref() {
                            Some(tc) => column_integral_strided_with_constants::<$T, f64>(
                                val_s, n_outer, nlev, n_inner, coord, pt_s, pb_s, cfg, tc,
                            ),
                            None => column_integral_strided::<$T, f64>(
                                val_s, n_outer, nlev, n_inner, coord, pt_s, pb_s, cfg,
                            ),
                        }
                    })
                    .map_err(error_to_py)?
                }
            };
            vec_to_collapsed_pyarray(py, out, is_3d, n_outer, n_inner)
        }};
    }

    if val_f32 {
        run_typed!(f32, "float32")
    } else {
        run_typed!(f64, "float64")
    }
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
    let tc_opt = extract_constants(py, constants)?;
    let skipna_b = extract_truthy(skipna, false)?;
    let val_f32 = is_f32_values(q);

    macro_rules! run_typed {
        ($T:ty, $dt_name:expr) => {{
            let (is_3d, n_outer, nlev, n_inner, q_buf) =
                extract_values_2d_or_3d::<$T>(py, q, "q", $dt_name)?;
            let pt_buf = extract_bound_arg(py, p_top, is_3d, n_outer, n_inner, "p_top")?;
            let pb_buf = extract_bound_arg(py, p_bottom, is_3d, n_outer, n_inner, "p_bottom")?;
            let q_s = q_buf.as_slice();
            let pt_s = pt_buf.as_spec();
            let pb_s = pb_buf.as_spec();
            let coord_data = extract_vertical_coord(
                py, &kind, p_half, p_full, ak, bk, ps, is_3d, n_outer, nlev, n_inner, true, false,
            )?;
            let out: Vec<$T> = match &coord_data {
                ExtractedCoord::Hybrid { ak, bk, ps } => {
                    let (ak_s, bk_s, ps_s) = (ak.as_slice(), bk.as_slice(), ps.as_slice());
                    detach_scoped(py, || {
                        let coord = VerticalCoord::Hybrid {
                            ak: ak_s,
                            bk: bk_s,
                            ps: ps_s,
                        };
                        match tc_opt.as_ref() {
                            Some(tc) => diagnose_tcwv_strided_with_constants::<$T, f64>(
                                q_s, n_outer, nlev, n_inner, coord, pt_s, pb_s, skipna_b, tc,
                            ),
                            None => diagnose_tcwv_strided::<$T, f64>(
                                q_s, n_outer, nlev, n_inner, coord, pt_s, pb_s, skipna_b,
                            ),
                        }
                    })
                    .map_err(error_to_py)?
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
                        let coord = build_pressure_coord(*is_full, p_s, *is_1d, ps_opt_s);
                        match tc_opt.as_ref() {
                            Some(tc) => diagnose_tcwv_strided_with_constants::<$T, f32>(
                                q_s, n_outer, nlev, n_inner, coord, pt_s, pb_s, skipna_b, tc,
                            ),
                            None => diagnose_tcwv_strided::<$T, f32>(
                                q_s, n_outer, nlev, n_inner, coord, pt_s, pb_s, skipna_b,
                            ),
                        }
                    })
                    .map_err(error_to_py)?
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
                        let coord = build_pressure_coord(*is_full, p_s, *is_1d, ps_opt_s);
                        match tc_opt.as_ref() {
                            Some(tc) => diagnose_tcwv_strided_with_constants::<$T, f64>(
                                q_s, n_outer, nlev, n_inner, coord, pt_s, pb_s, skipna_b, tc,
                            ),
                            None => diagnose_tcwv_strided::<$T, f64>(
                                q_s, n_outer, nlev, n_inner, coord, pt_s, pb_s, skipna_b,
                            ),
                        }
                    })
                    .map_err(error_to_py)?
                }
            };
            vec_to_collapsed_pyarray(py, out, is_3d, n_outer, n_inner)
        }};
    }

    if val_f32 {
        run_typed!(f32, "float32")
    } else {
        run_typed!(f64, "float64")
    }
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
    let tc_opt = extract_constants(py, constants)?;
    let skipna_b = extract_truthy(skipna, false)?;
    let all_f32 = is_f32_values(q) && is_f32_values(u) && is_f32_values(v);

    macro_rules! run_typed {
        ($T:ty, $dt_name:expr) => {{
            let (is_3d, n_outer, nlev, n_inner, q_buf) =
                extract_values_2d_or_3d::<$T>(py, q, "q", $dt_name)?;
            let (u3, uo, ul, ui, u_buf) = extract_values_2d_or_3d::<$T>(py, u, "u", $dt_name)?;
            let (v3, vo, vl, vi, v_buf) = extract_values_2d_or_3d::<$T>(py, v, "v", $dt_name)?;
            validate_matching_shape("u", is_3d, n_outer, nlev, n_inner, u3, uo, ul, ui)?;
            validate_matching_shape("v", is_3d, n_outer, nlev, n_inner, v3, vo, vl, vi)?;
            let pt_buf = extract_bound_arg(py, p_top, is_3d, n_outer, n_inner, "p_top")?;
            let pb_buf = extract_bound_arg(py, p_bottom, is_3d, n_outer, n_inner, "p_bottom")?;
            let (q_s, u_s, v_s) = (q_buf.as_slice(), u_buf.as_slice(), v_buf.as_slice());
            let (pt_s, pb_s) = (pt_buf.as_spec(), pb_buf.as_spec());
            let coord_data = extract_vertical_coord(
                py, &kind, p_half, p_full, ak, bk, ps, is_3d, n_outer, nlev, n_inner, true, false,
            )?;
            let (iu, iv, im) = match &coord_data {
                ExtractedCoord::Hybrid { ak, bk, ps } => {
                    let (ak_s, bk_s, ps_s) = (ak.as_slice(), bk.as_slice(), ps.as_slice());
                    detach_scoped(py, || {
                        let coord = VerticalCoord::Hybrid {
                            ak: ak_s,
                            bk: bk_s,
                            ps: ps_s,
                        };
                        match tc_opt.as_ref() {
                            Some(tc) => diagnose_ivt_strided_with_constants::<$T, f64>(
                                q_s, u_s, v_s, n_outer, nlev, n_inner, coord, pt_s, pb_s, skipna_b,
                                tc,
                            ),
                            None => diagnose_ivt_strided::<$T, f64>(
                                q_s, u_s, v_s, n_outer, nlev, n_inner, coord, pt_s, pb_s, skipna_b,
                            ),
                        }
                    })
                    .map_err(error_to_py)?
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
                        let coord = build_pressure_coord(*is_full, p_s, *is_1d, ps_opt_s);
                        match tc_opt.as_ref() {
                            Some(tc) => diagnose_ivt_strided_with_constants::<$T, f32>(
                                q_s, u_s, v_s, n_outer, nlev, n_inner, coord, pt_s, pb_s, skipna_b,
                                tc,
                            ),
                            None => diagnose_ivt_strided::<$T, f32>(
                                q_s, u_s, v_s, n_outer, nlev, n_inner, coord, pt_s, pb_s, skipna_b,
                            ),
                        }
                    })
                    .map_err(error_to_py)?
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
                        let coord = build_pressure_coord(*is_full, p_s, *is_1d, ps_opt_s);
                        match tc_opt.as_ref() {
                            Some(tc) => diagnose_ivt_strided_with_constants::<$T, f64>(
                                q_s, u_s, v_s, n_outer, nlev, n_inner, coord, pt_s, pb_s, skipna_b,
                                tc,
                            ),
                            None => diagnose_ivt_strided::<$T, f64>(
                                q_s, u_s, v_s, n_outer, nlev, n_inner, coord, pt_s, pb_s, skipna_b,
                            ),
                        }
                    })
                    .map_err(error_to_py)?
                }
            };
            Ok((
                vec_to_collapsed_pyarray(py, iu, is_3d, n_outer, n_inner)?,
                vec_to_collapsed_pyarray(py, iv, is_3d, n_outer, n_inner)?,
                vec_to_collapsed_pyarray(py, im, is_3d, n_outer, n_inner)?,
            ))
        }};
    }

    if all_f32 {
        run_typed!(f32, "float32")
    } else {
        run_typed!(f64, "float64")
    }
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
    let tc_opt = extract_constants(py, constants)?;
    let skipna_b = extract_truthy(skipna, false)?;
    if u.is_some() != v.is_some() {
        return Err(PyValueError::new_err(
            "u and v must both be provided together to compute kinetic energy",
        ));
    }
    let all_f32 = is_f32_values(t)
        && q.is_none_or(is_f32_values)
        && phi.is_none_or(is_f32_values)
        && u.is_none_or(is_f32_values)
        && v.is_none_or(is_f32_values);

    macro_rules! run_typed {
        ($T:ty, $dt_name:expr) => {{
            let (is_3d, n_outer, nlev, n_inner, t_buf) =
                extract_values_2d_or_3d::<$T>(py, t, "t", $dt_name)?;
            let q_buf = match q {
                Some(qb) => {
                    let (q3, qo, ql, qi, buf) =
                        extract_values_2d_or_3d::<$T>(py, qb, "q", $dt_name)?;
                    validate_matching_shape("q", is_3d, n_outer, nlev, n_inner, q3, qo, ql, qi)?;
                    Some(buf)
                }
                None => None,
            };
            let phi_buf = match phi {
                Some(pb) => {
                    let (p3, po, pl, pi, buf) =
                        extract_values_2d_or_3d::<$T>(py, pb, "phi", $dt_name)?;
                    validate_matching_shape("phi", is_3d, n_outer, nlev, n_inner, p3, po, pl, pi)?;
                    Some(buf)
                }
                None => None,
            };
            let u_buf = match u {
                Some(ub) => {
                    let (u3, uo, ul, ui, buf) =
                        extract_values_2d_or_3d::<$T>(py, ub, "u", $dt_name)?;
                    validate_matching_shape("u", is_3d, n_outer, nlev, n_inner, u3, uo, ul, ui)?;
                    Some(buf)
                }
                None => None,
            };
            let v_buf = match v {
                Some(vb) => {
                    let (v3, vo, vl, vi, buf) =
                        extract_values_2d_or_3d::<$T>(py, vb, "v", $dt_name)?;
                    validate_matching_shape("v", is_3d, n_outer, nlev, n_inner, v3, vo, vl, vi)?;
                    Some(buf)
                }
                None => None,
            };
            let orog_buf = extract_bound_arg(py, orog, is_3d, n_outer, n_inner, "orog")?;
            let pt_buf = extract_bound_arg(py, p_top, is_3d, n_outer, n_inner, "p_top")?;
            let pb_buf = extract_bound_arg(py, p_bottom, is_3d, n_outer, n_inner, "p_bottom")?;
            let t_s = t_buf.as_slice();
            let q_s = q_buf.as_ref().map(|b| b.as_slice());
            let phi_s = phi_buf.as_ref().map(|b| b.as_slice());
            let u_s = u_buf.as_ref().map(|b| b.as_slice());
            let v_s = v_buf.as_ref().map(|b| b.as_slice());
            let (orog_s, pt_s, pb_s) = (orog_buf.as_spec(), pt_buf.as_spec(), pb_buf.as_spec());
            let coord_data = extract_vertical_coord(
                py, &kind, p_half, p_full, ak, bk, ps, is_3d, n_outer, nlev, n_inner, true, false,
            )?;
            let res = match &coord_data {
                ExtractedCoord::Hybrid { ak, bk, ps } => {
                    let (ak_s, bk_s, ps_s) = (ak.as_slice(), bk.as_slice(), ps.as_slice());
                    detach_scoped(py, || {
                        let coord = VerticalCoord::Hybrid {
                            ak: ak_s,
                            bk: bk_s,
                            ps: ps_s,
                        };
                        match tc_opt.as_ref() {
                            Some(tc) => diagnose_column_energy_strided_with_constants::<$T, f64>(
                                t_s, q_s, phi_s, u_s, v_s, orog_s, n_outer, nlev, n_inner, coord,
                                pt_s, pb_s, skipna_b, tc,
                            ),
                            None => diagnose_column_energy_strided::<$T, f64>(
                                t_s, q_s, phi_s, u_s, v_s, orog_s, n_outer, nlev, n_inner, coord,
                                pt_s, pb_s, skipna_b,
                            ),
                        }
                    })
                    .map_err(error_to_py)?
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
                        let coord = build_pressure_coord(*is_full, p_s, *is_1d, ps_opt_s);
                        match tc_opt.as_ref() {
                            Some(tc) => diagnose_column_energy_strided_with_constants::<$T, f32>(
                                t_s, q_s, phi_s, u_s, v_s, orog_s, n_outer, nlev, n_inner, coord,
                                pt_s, pb_s, skipna_b, tc,
                            ),
                            None => diagnose_column_energy_strided::<$T, f32>(
                                t_s, q_s, phi_s, u_s, v_s, orog_s, n_outer, nlev, n_inner, coord,
                                pt_s, pb_s, skipna_b,
                            ),
                        }
                    })
                    .map_err(error_to_py)?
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
                        let coord = build_pressure_coord(*is_full, p_s, *is_1d, ps_opt_s);
                        match tc_opt.as_ref() {
                            Some(tc) => diagnose_column_energy_strided_with_constants::<$T, f64>(
                                t_s, q_s, phi_s, u_s, v_s, orog_s, n_outer, nlev, n_inner, coord,
                                pt_s, pb_s, skipna_b, tc,
                            ),
                            None => diagnose_column_energy_strided::<$T, f64>(
                                t_s, q_s, phi_s, u_s, v_s, orog_s, n_outer, nlev, n_inner, coord,
                                pt_s, pb_s, skipna_b,
                            ),
                        }
                    })
                    .map_err(error_to_py)?
                }
            };
            let dse_py = vec_to_collapsed_pyarray(py, res.dse, is_3d, n_outer, n_inner)?;
            let mse_py = match res.mse {
                Some(v) => Some(vec_to_collapsed_pyarray(py, v, is_3d, n_outer, n_inner)?),
                None => None,
            };
            let ke_py = match res.ke {
                Some(v) => Some(vec_to_collapsed_pyarray(py, v, is_3d, n_outer, n_inner)?),
                None => None,
            };
            Ok((dse_py, mse_py, ke_py))
        }};
    }

    if all_f32 {
        run_typed!(f32, "float32")
    } else {
        run_typed!(f64, "float64")
    }
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(column_integral, m)?)?;
    m.add_function(wrap_pyfunction!(diagnose_tcwv, m)?)?;
    m.add_function(wrap_pyfunction!(diagnose_ivt, m)?)?;
    m.add_function(wrap_pyfunction!(diagnose_column_energy, m)?)?;
    Ok(())
}
