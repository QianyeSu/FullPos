//! PyO3 bindings for OpenIFS CY50R1 surface-layer blending (`VDFVINT`, `VDFFBLEND`)
//! and supersaturation / cloud saturation adjustment (`CLOUD_SUPERSATCHECK`, `SUPSAT`, `CLOUD_SATADJ`).

use fullpos_core::ThermodynamicConstants;
use fullpos_physics::moist_thermo::MoistThermoConstants as RustMoistThermoConstants;
use fullpos_physics::supersat::{
    diagnose_cloud_satadj_batch_with_constants, diagnose_cloud_supersatcheck_batch_with_constants,
    diagnose_supsat_batch_with_constants, CloudSatAdjConstants as RustCloudSatAdjConstants,
    SupersatPhasePartition,
};
use fullpos_physics::surface_blending::{
    diagnose_blending_wind_batch_with_constants, diagnose_height_wind_batch_with_constants,
    HeightTarget, SurfaceBlendingConstants as RustSurfaceBlendingConstants,
};
use pyo3::prelude::*;
use pyo3::types::PyDict;

use crate::constants::extract_constants;
use crate::ffi::{dispatch_f32_f64, into_pyarray_dyn, is_f32_ndarray, value_err, BufND, FfiFloat};
use crate::{detach_scoped, error_to_py};

use super::{
    all_f32, borrow_2d_cols, borrow_opt_typed, borrow_req_typed, box_dict, extract_moist_constants,
    opt_slices_of, parse_enum_arg, slices_of,
};

define_py_constants!(
    SurfaceBlendingConstants,
    RustSurfaceBlendingConstants,
    parse_surface_blending_constants_mapping,
    extract_surface_blending_constants,
    "Immutable, validated OpenIFS CY50R1 `VDFVINT` / `VDFFBLEND` surface-blending constants.",
    [rplrg]
);

define_py_constants!(
    CloudSatAdjConstants,
    RustCloudSatAdjConstants,
    parse_cloud_satadj_constants_mapping,
    extract_cloud_satadj_constants,
    "Immutable, validated OpenIFS CY50R1 `CLOUD_SUPERSATCHECK` / `SUPSAT` / `CLOUD_SATADJ` constants.",
    [
        ramid,
        ramin,
        rlmin,
        rthomo,
        rkooptau,
        rkoop1,
        rkoop2,
        zepsec,
        min_t_k,
        sigma_rhc_thresh,
        koop_blend_weight,
        tanh_offset_k,
        tanh_scale_k,
        env_cond_denom_factor
    ]
);

fn parse_phase_partition(obj: Option<&Bound<'_, PyAny>>) -> PyResult<SupersatPhasePartition> {
    parse_enum_arg(
        obj,
        "phase_partition",
        SupersatPhasePartition::TanhMixedPhase,
        &[
            (1, SupersatPhasePartition::MixedPhase),
            (2, SupersatPhasePartition::HomoFreeze),
            (3, SupersatPhasePartition::TanhMixedPhase),
        ],
        &[
            ("mixed_phase", SupersatPhasePartition::MixedPhase),
            ("alfa", SupersatPhasePartition::MixedPhase),
            ("homo_freeze", SupersatPhasePartition::HomoFreeze),
            ("rthomo", SupersatPhasePartition::HomoFreeze),
            ("tanh_mixed_phase", SupersatPhasePartition::TanhMixedPhase),
            ("tanh", SupersatPhasePartition::TanhMixedPhase),
        ],
    )
}

fn try_extract_scalar_height(obj: &Bound<'_, PyAny>, name: &str) -> PyResult<Option<f64>> {
    crate::ffi::extract_scalar_f64_checked(obj, name)
}

fn borrow_height_target<'py, T: FfiFloat>(
    py: Python<'py>,
    obj: &Bound<'py, PyAny>,
    name: &str,
    ncol: usize,
) -> PyResult<(Option<f64>, Option<BufND<'py, T>>)> {
    if let Some(scalar) = try_extract_scalar_height(obj, name)? {
        return Ok((Some(scalar), None));
    }
    let mut bufs = borrow_opt_typed::<T>(py, &[(name, Some(obj))], &[ncol])?;
    Ok((None, bufs.pop().flatten()))
}

fn all_f32_with_target(
    py: Python<'_>,
    required: &[&Bound<'_, PyAny>],
    target: &Bound<'_, PyAny>,
    optional: &[Option<&Bound<'_, PyAny>>],
) -> bool {
    let target_ok = match try_extract_scalar_height(target, "height") {
        Ok(Some(_)) => true,
        _ => is_f32_ndarray(py, target),
    };
    target_ok && all_f32(py, required, optional)
}

fn borrow_half_pressure<'py, T: FfiFloat>(
    py: Python<'py>,
    half_pressure: &Bound<'py, PyAny>,
    nlev: usize,
    ncol: usize,
) -> PyResult<BufND<'py, T>> {
    let (ph_nlev, ph_ncol, mut ph_bufs) =
        borrow_2d_cols::<T>(py, &[("half_pressure", half_pressure)])?;
    if ph_nlev != nlev + 1 || ph_ncol != ncol {
        return Err(value_err(format!(
            "half_pressure shape ({ph_nlev}, {ph_ncol}) must match ({}, {ncol})",
            nlev + 1
        )));
    }
    Ok(ph_bufs.remove(0))
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn run_height_wind_typed<'py, T: FfiFloat>(
    py: Python<'py>,
    u: &Bound<'py, PyAny>,
    v: &Bound<'py, PyAny>,
    geopotential: &Bound<'py, PyAny>,
    height_m: &Bound<'py, PyAny>,
    bc: Option<RustSurfaceBlendingConstants>,
    tc: Option<ThermodynamicConstants>,
) -> PyResult<Bound<'py, PyDict>> {
    let (nlev, ncol, bufs) =
        borrow_2d_cols::<T>(py, &[("u", u), ("v", v), ("geopotential", geopotential)])?;
    let (h_scalar, h_buf) = borrow_height_target::<T>(py, height_m, "height_m", ncol)?;
    let s = slices_of(&bufs);
    let target = match (&h_scalar, &h_buf) {
        (Some(val), _) => HeightTarget::Scalar(*val),
        (None, Some(buf)) => HeightTarget::Column(buf.as_slice()),
        _ => unreachable!(),
    };
    let batch = detach_scoped(py, || {
        diagnose_height_wind_batch_with_constants(
            s[0],
            s[1],
            s[2],
            target,
            nlev,
            ncol,
            tc.as_ref(),
            bc.as_ref(),
        )
    })
    .map_err(error_to_py)?;
    box_dict(py, vec![("u_z", batch.u_z), ("v_z", batch.v_z)], &[ncol])
}

/// Interpolate `(u, v)` wind components at target height `height_m` [m] via CY50R1 `VDFVINT`.
#[pyfunction]
#[pyo3(signature = (u, v, geopotential, *, height_m=None, blending_constants=None, constants=None))]
#[inline(never)]
fn physics_diagnose_height_wind<'py>(
    py: Python<'py>,
    u: &Bound<'py, PyAny>,
    v: &Bound<'py, PyAny>,
    geopotential: &Bound<'py, PyAny>,
    height_m: Option<&Bound<'py, PyAny>>,
    blending_constants: Option<&Bound<'py, PyAny>>,
    constants: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyDict>> {
    let bc = extract_surface_blending_constants(py, blending_constants)?;
    let tc = extract_constants(py, constants)?;
    let default_h = 100.0_f64.into_pyobject(py)?;
    let h_obj = height_m.unwrap_or_else(|| default_h.as_any());
    let use_f32 = all_f32_with_target(py, &[u, v, geopotential], h_obj, &[]);
    dispatch_f32_f64!(
        use_f32,
        run_height_wind_typed,
        (py, u, v, geopotential, h_obj, bc, tc)
    )
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn run_blending_wind_typed<'py, T: FfiFloat>(
    py: Python<'py>,
    u: &Bound<'py, PyAny>,
    v: &Bound<'py, PyAny>,
    geopotential: &Bound<'py, PyAny>,
    blending_height: &Bound<'py, PyAny>,
    u_curr: Option<&Bound<'py, PyAny>>,
    v_curr: Option<&Bound<'py, PyAny>>,
    bc: Option<RustSurfaceBlendingConstants>,
    tc: Option<ThermodynamicConstants>,
) -> PyResult<Bound<'py, PyAny>> {
    let (nlev, ncol, bufs) =
        borrow_2d_cols::<T>(py, &[("u", u), ("v", v), ("geopotential", geopotential)])?;
    let (b_scalar, b_buf) =
        borrow_height_target::<T>(py, blending_height, "blending_height", ncol)?;
    let opt_bufs = borrow_opt_typed::<T>(py, &[("u_curr", u_curr), ("v_curr", v_curr)], &[ncol])?;
    let s = slices_of(&bufs);
    let o = opt_slices_of(&opt_bufs);
    let target = match (&b_scalar, &b_buf) {
        (Some(val), _) => HeightTarget::Scalar(*val),
        (None, Some(buf)) => HeightTarget::Column(buf.as_slice()),
        _ => unreachable!(),
    };
    let out = detach_scoped(py, || {
        diagnose_blending_wind_batch_with_constants(
            s[0],
            s[1],
            s[2],
            target,
            o[0],
            o[1],
            nlev,
            ncol,
            tc.as_ref(),
            bc.as_ref(),
        )
    })
    .map_err(error_to_py)?;
    into_pyarray_dyn(py, out, &[ncol])
}

/// Diagnose blending-height wind speed [m s-1] via OpenIFS CY50R1 `VDFFBLEND`.
#[pyfunction]
#[pyo3(signature = (
    u, v, geopotential, blending_height,
    *,
    u_curr=None,
    v_curr=None,
    blending_constants=None,
    constants=None
))]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn physics_diagnose_blending_wind<'py>(
    py: Python<'py>,
    u: &Bound<'py, PyAny>,
    v: &Bound<'py, PyAny>,
    geopotential: &Bound<'py, PyAny>,
    blending_height: &Bound<'py, PyAny>,
    u_curr: Option<&Bound<'py, PyAny>>,
    v_curr: Option<&Bound<'py, PyAny>>,
    blending_constants: Option<&Bound<'py, PyAny>>,
    constants: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyAny>> {
    let bc = extract_surface_blending_constants(py, blending_constants)?;
    let tc = extract_constants(py, constants)?;
    let use_f32 = all_f32_with_target(
        py,
        &[u, v, geopotential],
        blending_height,
        &[u_curr, v_curr],
    );
    dispatch_f32_f64!(
        use_f32,
        run_blending_wind_typed,
        (
            py,
            u,
            v,
            geopotential,
            blending_height,
            u_curr,
            v_curr,
            bc,
            tc
        )
    )
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn run_supersatcheck_typed<'py, T: FfiFloat>(
    py: Python<'py>,
    temperature: &Bound<'py, PyAny>,
    specific_humidity: &Bound<'py, PyAny>,
    cloud_frac: &Bound<'py, PyAny>,
    pressure: &Bound<'py, PyAny>,
    surface_pressure: &Bound<'py, PyAny>,
    dt: f64,
    partition: SupersatPhasePartition,
    cs: Option<RustCloudSatAdjConstants>,
    mc: Option<RustMoistThermoConstants>,
    tc: Option<ThermodynamicConstants>,
) -> PyResult<Bound<'py, PyDict>> {
    let (shape, bufs) = borrow_req_typed::<T>(
        py,
        &[
            ("temperature", temperature),
            ("specific_humidity", specific_humidity),
            ("cloud_frac", cloud_frac),
            ("pressure", pressure),
            ("surface_pressure", surface_pressure),
        ],
    )?;
    let s = slices_of(&bufs);
    let batch = detach_scoped(py, || {
        diagnose_cloud_supersatcheck_batch_with_constants(
            s[0],
            s[1],
            s[2],
            s[3],
            s[4],
            dt,
            partition,
            tc.as_ref(),
            mc.as_ref(),
            cs.as_ref(),
        )
    })
    .map_err(error_to_py)?;
    box_dict(
        py,
        vec![
            ("t_adj", batch.t_adj),
            ("q_adj", batch.q_adj),
            ("a_adj", batch.a_adj),
            ("ql_adj", batch.ql_adj),
            ("qi_adj", batch.qi_adj),
        ],
        &shape,
    )
}

/// Remove gridbox-mean supersaturation via OpenIFS CY50R1 `CLOUD_SUPERSATCHECK`.
#[pyfunction]
#[pyo3(signature = (
    temperature, specific_humidity, cloud_frac, pressure, surface_pressure,
    *,
    dt=900.0,
    phase_partition=None,
    cloud_constants=None,
    moist_constants=None,
    constants=None
))]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn physics_diagnose_cloud_supersatcheck<'py>(
    py: Python<'py>,
    temperature: &Bound<'py, PyAny>,
    specific_humidity: &Bound<'py, PyAny>,
    cloud_frac: &Bound<'py, PyAny>,
    pressure: &Bound<'py, PyAny>,
    surface_pressure: &Bound<'py, PyAny>,
    #[pyo3(from_py_with = crate::ffi::extract_strict_f64)] dt: f64,
    phase_partition: Option<&Bound<'py, PyAny>>,
    cloud_constants: Option<&Bound<'py, PyAny>>,
    moist_constants: Option<&Bound<'py, PyAny>>,
    constants: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyDict>> {
    let part = parse_phase_partition(phase_partition)?;
    let cs = extract_cloud_satadj_constants(py, cloud_constants)?;
    let mc = extract_moist_constants(py, moist_constants)?;
    let tc = extract_constants(py, constants)?;
    let use_f32 = all_f32(
        py,
        &[
            temperature,
            specific_humidity,
            cloud_frac,
            pressure,
            surface_pressure,
        ],
        &[],
    );
    dispatch_f32_f64!(
        use_f32,
        run_supersatcheck_typed,
        (
            py,
            temperature,
            specific_humidity,
            cloud_frac,
            pressure,
            surface_pressure,
            dt,
            part,
            cs,
            mc,
            tc
        )
    )
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn run_supsat_typed<'py, T: FfiFloat>(
    py: Python<'py>,
    temperature: &Bound<'py, PyAny>,
    specific_humidity: &Bound<'py, PyAny>,
    cloud_frac: &Bound<'py, PyAny>,
    pressure: &Bound<'py, PyAny>,
    half_pressure: &Bound<'py, PyAny>,
    pcen_t: Option<&Bound<'py, PyAny>>,
    pcen_q: Option<&Bound<'py, PyAny>>,
    pcen_a: Option<&Bound<'py, PyAny>>,
    pten_t: Option<&Bound<'py, PyAny>>,
    pten_q: Option<&Bound<'py, PyAny>>,
    pten_a: Option<&Bound<'py, PyAny>>,
    pten_ql: Option<&Bound<'py, PyAny>>,
    pten_qi: Option<&Bound<'py, PyAny>>,
    dt: f64,
    top_level: usize,
    partition: SupersatPhasePartition,
    cs: Option<RustCloudSatAdjConstants>,
    mc: Option<RustMoistThermoConstants>,
    tc: Option<ThermodynamicConstants>,
) -> PyResult<Bound<'py, PyDict>> {
    let (nlev, ncol, bufs) = borrow_2d_cols::<T>(
        py,
        &[
            ("temperature", temperature),
            ("specific_humidity", specific_humidity),
            ("cloud_frac", cloud_frac),
            ("pressure", pressure),
        ],
    )?;
    let ph_buf = borrow_half_pressure::<T>(py, half_pressure, nlev, ncol)?;
    let opt_bufs = borrow_opt_typed::<T>(
        py,
        &[
            ("pcen_t", pcen_t),
            ("pcen_q", pcen_q),
            ("pcen_a", pcen_a),
            ("pten_t", pten_t),
            ("pten_q", pten_q),
            ("pten_a", pten_a),
            ("pten_ql", pten_ql),
            ("pten_qi", pten_qi),
        ],
        &[nlev, ncol],
    )?;
    let s = slices_of(&bufs);
    let o = opt_slices_of(&opt_bufs);
    let ph_s = ph_buf.as_slice();
    let batch = detach_scoped(py, || {
        diagnose_supsat_batch_with_constants(
            s[0],
            s[1],
            s[2],
            s[3],
            ph_s,
            o[0],
            o[1],
            o[2],
            o[3],
            o[4],
            o[5],
            o[6],
            o[7],
            nlev,
            ncol,
            dt,
            top_level,
            partition,
            tc.as_ref(),
            mc.as_ref(),
            cs.as_ref(),
        )
    })
    .map_err(error_to_py)?;
    box_dict(
        py,
        vec![
            ("ptent", batch.ptent),
            ("ptenq", batch.ptenq),
            ("ptena", batch.ptena),
            ("ptenql", batch.ptenql),
            ("ptenqi", batch.ptenqi),
        ],
        &[nlev, ncol],
    )
}

/// Update column tendencies for supersaturation removal via OpenIFS CY50R1 `SUPSAT`.
#[pyfunction]
#[pyo3(signature = (
    temperature, specific_humidity, cloud_frac, pressure, half_pressure,
    *,
    pcen_t=None,
    pcen_q=None,
    pcen_a=None,
    pten_t=None,
    pten_q=None,
    pten_a=None,
    pten_ql=None,
    pten_qi=None,
    dt=900.0,
    top_level=0,
    phase_partition=None,
    cloud_constants=None,
    moist_constants=None,
    constants=None
))]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn physics_diagnose_supsat<'py>(
    py: Python<'py>,
    temperature: &Bound<'py, PyAny>,
    specific_humidity: &Bound<'py, PyAny>,
    cloud_frac: &Bound<'py, PyAny>,
    pressure: &Bound<'py, PyAny>,
    half_pressure: &Bound<'py, PyAny>,
    pcen_t: Option<&Bound<'py, PyAny>>,
    pcen_q: Option<&Bound<'py, PyAny>>,
    pcen_a: Option<&Bound<'py, PyAny>>,
    pten_t: Option<&Bound<'py, PyAny>>,
    pten_q: Option<&Bound<'py, PyAny>>,
    pten_a: Option<&Bound<'py, PyAny>>,
    pten_ql: Option<&Bound<'py, PyAny>>,
    pten_qi: Option<&Bound<'py, PyAny>>,
    #[pyo3(from_py_with = crate::ffi::extract_strict_f64)] dt: f64,
    #[pyo3(from_py_with = crate::ffi::extract_strict_usize)] top_level: usize,
    phase_partition: Option<&Bound<'py, PyAny>>,
    cloud_constants: Option<&Bound<'py, PyAny>>,
    moist_constants: Option<&Bound<'py, PyAny>>,
    constants: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyDict>> {
    let part = parse_phase_partition(phase_partition)?;
    let cs = extract_cloud_satadj_constants(py, cloud_constants)?;
    let mc = extract_moist_constants(py, moist_constants)?;
    let tc = extract_constants(py, constants)?;
    let use_f32 = all_f32(
        py,
        &[
            temperature,
            specific_humidity,
            cloud_frac,
            pressure,
            half_pressure,
        ],
        &[
            pcen_t, pcen_q, pcen_a, pten_t, pten_q, pten_a, pten_ql, pten_qi,
        ],
    );
    dispatch_f32_f64!(
        use_f32,
        run_supsat_typed,
        (
            py,
            temperature,
            specific_humidity,
            cloud_frac,
            pressure,
            half_pressure,
            pcen_t,
            pcen_q,
            pcen_a,
            pten_t,
            pten_q,
            pten_a,
            pten_ql,
            pten_qi,
            dt,
            top_level,
            part,
            cs,
            mc,
            tc
        )
    )
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn run_cloud_satadj_typed<'py, T: FfiFloat>(
    py: Python<'py>,
    pressure: &Bound<'py, PyAny>,
    half_pressure: &Bound<'py, PyAny>,
    temperature: &Bound<'py, PyAny>,
    specific_humidity: &Bound<'py, PyAny>,
    cloud_frac: &Bound<'py, PyAny>,
    q_liq: &Bound<'py, PyAny>,
    q_ice: &Bound<'py, PyAny>,
    cml_t: Option<&Bound<'py, PyAny>>,
    cml_q: Option<&Bound<'py, PyAny>>,
    cml_a: Option<&Bound<'py, PyAny>>,
    cml_l: Option<&Bound<'py, PyAny>>,
    cml_i: Option<&Bound<'py, PyAny>>,
    hrsw: Option<&Bound<'py, PyAny>>,
    hrlw: Option<&Bound<'py, PyAny>>,
    vdf_t: Option<&Bound<'py, PyAny>>,
    vdf_q: Option<&Bound<'py, PyAny>>,
    ludeli_q: Option<&Bound<'py, PyAny>>,
    ludeli_t: Option<&Bound<'py, PyAny>>,
    vervel: Option<&Bound<'py, PyAny>>,
    dt: f64,
    top_level: usize,
    cs: Option<RustCloudSatAdjConstants>,
    mc: Option<RustMoistThermoConstants>,
    tc: Option<ThermodynamicConstants>,
) -> PyResult<Bound<'py, PyDict>> {
    let (nlev, ncol, bufs) = borrow_2d_cols::<T>(
        py,
        &[
            ("pressure", pressure),
            ("temperature", temperature),
            ("specific_humidity", specific_humidity),
            ("cloud_frac", cloud_frac),
            ("q_liq", q_liq),
            ("q_ice", q_ice),
        ],
    )?;
    let ph_buf = borrow_half_pressure::<T>(py, half_pressure, nlev, ncol)?;
    let opt_bufs = borrow_opt_typed::<T>(
        py,
        &[
            ("cml_t", cml_t),
            ("cml_q", cml_q),
            ("cml_a", cml_a),
            ("cml_l", cml_l),
            ("cml_i", cml_i),
            ("hrsw", hrsw),
            ("hrlw", hrlw),
            ("vdf_t", vdf_t),
            ("vdf_q", vdf_q),
            ("ludeli_q", ludeli_q),
            ("ludeli_t", ludeli_t),
            ("vervel", vervel),
        ],
        &[nlev, ncol],
    )?;
    let s = slices_of(&bufs);
    let o = opt_slices_of(&opt_bufs);
    let ph_s = ph_buf.as_slice();
    let batch = detach_scoped(py, || {
        diagnose_cloud_satadj_batch_with_constants(
            s[0],
            ph_s,
            s[1],
            s[2],
            s[3],
            s[4],
            s[5],
            o[0],
            o[1],
            o[2],
            o[3],
            o[4],
            o[5],
            o[6],
            o[7],
            o[8],
            o[9],
            o[10],
            o[11],
            nlev,
            ncol,
            dt,
            top_level,
            tc.as_ref(),
            mc.as_ref(),
            cs.as_ref(),
        )
    })
    .map_err(error_to_py)?;
    box_dict(
        py,
        vec![
            ("ptend_loc_t", batch.ptend_loc_t),
            ("ptend_loc_q", batch.ptend_loc_q),
            ("ptend_loc_a", batch.ptend_loc_a),
            ("ptend_loc_l", batch.ptend_loc_l),
            ("ptend_loc_i", batch.ptend_loc_i),
        ],
        &[nlev, ncol],
    )
}

/// Diagnose prognostic cloud saturation adjustment tendencies via OpenIFS CY50R1 `CLOUD_SATADJ`.
#[pyfunction]
#[pyo3(signature = (
    pressure, half_pressure, temperature, specific_humidity, cloud_frac, q_liq, q_ice,
    *,
    cml_t=None,
    cml_q=None,
    cml_a=None,
    cml_l=None,
    cml_i=None,
    hrsw=None,
    hrlw=None,
    vdf_t=None,
    vdf_q=None,
    ludeli_q=None,
    ludeli_t=None,
    vervel=None,
    dt=900.0,
    top_level=0,
    cloud_constants=None,
    moist_constants=None,
    constants=None
))]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn physics_diagnose_cloud_satadj<'py>(
    py: Python<'py>,
    pressure: &Bound<'py, PyAny>,
    half_pressure: &Bound<'py, PyAny>,
    temperature: &Bound<'py, PyAny>,
    specific_humidity: &Bound<'py, PyAny>,
    cloud_frac: &Bound<'py, PyAny>,
    q_liq: &Bound<'py, PyAny>,
    q_ice: &Bound<'py, PyAny>,
    cml_t: Option<&Bound<'py, PyAny>>,
    cml_q: Option<&Bound<'py, PyAny>>,
    cml_a: Option<&Bound<'py, PyAny>>,
    cml_l: Option<&Bound<'py, PyAny>>,
    cml_i: Option<&Bound<'py, PyAny>>,
    hrsw: Option<&Bound<'py, PyAny>>,
    hrlw: Option<&Bound<'py, PyAny>>,
    vdf_t: Option<&Bound<'py, PyAny>>,
    vdf_q: Option<&Bound<'py, PyAny>>,
    ludeli_q: Option<&Bound<'py, PyAny>>,
    ludeli_t: Option<&Bound<'py, PyAny>>,
    vervel: Option<&Bound<'py, PyAny>>,
    #[pyo3(from_py_with = crate::ffi::extract_strict_f64)] dt: f64,
    #[pyo3(from_py_with = crate::ffi::extract_strict_usize)] top_level: usize,
    cloud_constants: Option<&Bound<'py, PyAny>>,
    moist_constants: Option<&Bound<'py, PyAny>>,
    constants: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyDict>> {
    let cs = extract_cloud_satadj_constants(py, cloud_constants)?;
    let mc = extract_moist_constants(py, moist_constants)?;
    let tc = extract_constants(py, constants)?;
    let use_f32 = all_f32(
        py,
        &[
            pressure,
            half_pressure,
            temperature,
            specific_humidity,
            cloud_frac,
            q_liq,
            q_ice,
        ],
        &[
            cml_t, cml_q, cml_a, cml_l, cml_i, hrsw, hrlw, vdf_t, vdf_q, ludeli_q, ludeli_t, vervel,
        ],
    );
    dispatch_f32_f64!(
        use_f32,
        run_cloud_satadj_typed,
        (
            py,
            pressure,
            half_pressure,
            temperature,
            specific_humidity,
            cloud_frac,
            q_liq,
            q_ice,
            cml_t,
            cml_q,
            cml_a,
            cml_l,
            cml_i,
            hrsw,
            hrlw,
            vdf_t,
            vdf_q,
            ludeli_q,
            ludeli_t,
            vervel,
            dt,
            top_level,
            cs,
            mc,
            tc
        )
    )
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<SurfaceBlendingConstants>()?;
    m.add_class::<CloudSatAdjConstants>()?;
    m.add_function(wrap_pyfunction!(physics_diagnose_height_wind, m)?)?;
    m.add_function(wrap_pyfunction!(physics_diagnose_blending_wind, m)?)?;
    m.add_function(wrap_pyfunction!(physics_diagnose_cloud_supersatcheck, m)?)?;
    m.add_function(wrap_pyfunction!(physics_diagnose_supsat, m)?)?;
    m.add_function(wrap_pyfunction!(physics_diagnose_cloud_satadj, m)?)?;
    Ok(())
}
