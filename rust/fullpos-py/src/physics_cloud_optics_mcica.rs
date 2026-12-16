//! Lean non-generic `f64`-core PyO3 bindings for OpenIFS CY50R1 Météo-France visibility,
//! `DPRECIPS_XFU` precipitation-type aggregation, ACRANEB/ACRANEB2 cloud optics,
//! and McICA stochastic cloud subcolumn generation.

use std::borrow::Cow;

use fullpos_physics::cloud_optics::{
    diagnose_ac_cloud_model2_batch_with_constants, diagnose_ac_cloud_model_batch_with_constants,
};
use fullpos_physics::mcica::{
    diagnose_mcica_clouds_batch_with_constants, diagnose_mcica_generator_batch_with_constants,
    tabulate_mcica_xcw_with_constants, McicaXcwTable, DEFAULT_MCICA_NMCI1, DEFAULT_MCICA_NMCI2,
};
use fullpos_physics::meteofrance_diag::{
    diagnose_dprecips_xfu_batch_with_constants,
    diagnose_hydrometeor_visibility_batch_with_constants, PrecipXfuStat,
};
use pyo3::prelude::*;
use pyo3::types::PyDict;

use crate::constants::extract_constants;
use crate::ffi::{
    borrow_float_1d, borrow_float_2d_c, borrow_float_2d_c_checked, borrow_float_nd_c,
    borrow_optional_bool_mask_1d, into_c_pyarray2, into_pyarray1, into_pyarray_dyn, is_f32_ndarray,
    parse_nonneg_usize, value_err, FloatBuf1D, FloatBuf2D, FloatBufND, FloatSlice,
};
use crate::{detach_scoped, error_to_py};

use super::physics_cloud_optics_constants::{
    extract_acraneb2_constants, extract_acraneb_constants, extract_mcica_constants,
    extract_mf_precip_constants, extract_mf_vis_constants,
};
use super::{all_f32, parse_enum_arg};

// ---------------------------------------------------------------------------
// Shared non-generic marshaling & f32<->f64 bridge helpers
// ---------------------------------------------------------------------------

#[inline(never)]
fn borrow_float_req_nd<'py>(
    py: Python<'py>,
    items: &[(&str, &Bound<'py, PyAny>)],
    use_f32: bool,
) -> PyResult<(Vec<usize>, Vec<FloatBufND<'py>>)> {
    let mut bufs = Vec::with_capacity(items.len());
    let mut expected_shape: Option<Vec<usize>> = None;
    for &(name, obj) in items {
        let buf = borrow_float_nd_c(py, obj, name, use_f32)?;
        match &expected_shape {
            None => expected_shape = Some(buf.shape().to_vec()),
            Some(exp) if buf.shape() != exp.as_slice() => {
                return Err(value_err(format!(
                    "{name} shape {:?} does not match expected shape {exp:?}",
                    buf.shape()
                )));
            }
            _ => {}
        }
        bufs.push(buf);
    }
    Ok((expected_shape.unwrap_or_default(), bufs))
}

#[inline(never)]
fn borrow_float_opt_nd<'py>(
    py: Python<'py>,
    obj: Option<&Bound<'py, PyAny>>,
    name: &str,
    expected_shape: &[usize],
    use_f32: bool,
) -> PyResult<Option<FloatBufND<'py>>> {
    let Some(val) = obj.filter(|v| !v.is_none()) else {
        return Ok(None);
    };
    let buf = borrow_float_nd_c(py, val, name, use_f32)?;
    if buf.shape() != expected_shape {
        return Err(value_err(format!(
            "{name} shape {:?} does not match expected shape {expected_shape:?}",
            buf.shape()
        )));
    }
    Ok(Some(buf))
}

#[inline(never)]
pub(super) fn borrow_float_2d_req<'py>(
    py: Python<'py>,
    items: &[(&str, &Bound<'py, PyAny>)],
    use_f32: bool,
) -> PyResult<(usize, usize, Vec<FloatBuf2D<'py>>)> {
    let mut bufs = Vec::with_capacity(items.len());
    let mut expected: Option<(usize, usize)> = None;
    for &(name, obj) in items {
        let buf = borrow_float_2d_c(py, obj, name, use_f32)?;
        let shp = buf.shape();
        match expected {
            None => expected = Some(shp),
            Some(exp) if shp != exp => {
                return Err(value_err(format!(
                    "{name} shape {shp:?} does not match expected shape {exp:?}"
                )));
            }
            _ => {}
        }
        bufs.push(buf);
    }
    let (nlev, ncol) = expected.unwrap_or((0, 0));
    Ok((nlev, ncol, bufs))
}

#[inline(never)]
pub(super) fn borrow_float_1d_checked<'py>(
    py: Python<'py>,
    obj: &Bound<'py, PyAny>,
    name: &str,
    expected_len: usize,
    use_f32: bool,
) -> PyResult<FloatBuf1D<'py>> {
    let buf = borrow_float_1d(py, obj, name, use_f32)?;
    let got = match buf.as_slice() {
        FloatSlice::F32(s) => s.len(),
        FloatSlice::F64(s) => s.len(),
    };
    if got != expected_len {
        return Err(value_err(format!(
            "{name} has {got} elements, expected {expected_len}"
        )));
    }
    Ok(buf)
}

#[inline(never)]
fn bufs_nd_to_f64<'a>(bufs: &'a [FloatBufND<'_>]) -> Vec<Cow<'a, [f64]>> {
    bufs.iter().map(|b| b.as_slice().as_f64_cow()).collect()
}

#[inline(never)]
pub(super) fn bufs_2d_to_f64<'a>(bufs: &'a [FloatBuf2D<'_>]) -> Vec<Cow<'a, [f64]>> {
    bufs.iter().map(|b| b.as_slice().as_f64_cow()).collect()
}

#[inline(never)]
pub(super) fn into_pyarray_f64_or_f32<'py>(
    py: Python<'py>,
    data: Vec<f64>,
    shape: &[usize],
    as_f32: bool,
) -> PyResult<Bound<'py, PyAny>> {
    if as_f32 {
        let out_f32: Vec<f32> = data.into_iter().map(|v| v as f32).collect();
        into_pyarray_dyn(py, out_f32, shape)
    } else {
        into_pyarray_dyn(py, data, shape)
    }
}

#[inline(never)]
pub(super) fn box_dict_f64_or_f32<'py>(
    py: Python<'py>,
    entries: Vec<(&str, Vec<f64>)>,
    shape: &[usize],
    as_f32: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let dict = PyDict::new(py);
    for (name, vec) in entries {
        dict.set_item(name, into_pyarray_f64_or_f32(py, vec, shape, as_f32)?)?;
    }
    Ok(dict)
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn box_mcica_dict<'py>(
    py: Python<'py>,
    kncldy: Vec<i32>,
    pliqwcin_s: Vec<f64>,
    picewcin_s: Vec<f64>,
    psnowcin_s: Vec<f64>,
    nx_loc: usize,
    nlev: usize,
    ncol: usize,
    as_f32: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let dict = PyDict::new(py);
    let shape_3d = [nx_loc, nlev, ncol];
    dict.set_item("kncldy", into_pyarray1(py, kncldy))?;
    dict.set_item(
        "pliqwcin_s",
        into_pyarray_f64_or_f32(py, pliqwcin_s, &shape_3d, as_f32)?,
    )?;
    dict.set_item(
        "picewcin_s",
        into_pyarray_f64_or_f32(py, picewcin_s, &shape_3d, as_f32)?,
    )?;
    dict.set_item(
        "psnowcin_s",
        into_pyarray_f64_or_f32(py, psnowcin_s, &shape_3d, as_f32)?,
    )?;
    Ok(dict)
}

// ---------------------------------------------------------------------------
// 7 Lean Non-Generic f64-Core PyO3 Entrypoints
// ---------------------------------------------------------------------------

fn parse_xfu_stat(obj: Option<&Bound<'_, PyAny>>) -> PyResult<PrecipXfuStat> {
    parse_enum_arg(
        obj,
        "stat",
        PrecipXfuStat::Frequent,
        &[(0, PrecipXfuStat::Frequent), (2, PrecipXfuStat::Severe)],
        &[
            ("0", PrecipXfuStat::Frequent),
            ("frequent", PrecipXfuStat::Frequent),
            ("freq", PrecipXfuStat::Frequent),
            ("2", PrecipXfuStat::Severe),
            ("severe", PrecipXfuStat::Severe),
            ("sev", PrecipXfuStat::Severe),
        ],
    )
}

#[inline(never)]
fn extract_opt_xcw(
    py: Python<'_>,
    xcw: Option<&Bound<'_, PyAny>>,
) -> PyResult<Option<McicaXcwTable>> {
    let Some(obj) = xcw.filter(|v| !v.is_none()) else {
        return Ok(None);
    };
    let buf = borrow_float_2d_c(py, obj, "xcw", is_f32_ndarray(py, obj))?;
    let (nmci1, nmci2) = buf.shape();
    let data = buf.as_slice().as_f64_cow().into_owned();
    McicaXcwTable::new(nmci1, nmci2, data)
        .map(Some)
        .map_err(error_to_py)
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn run_mcica_py<'py>(
    py: Python<'py>,
    items_2d: &[(&str, &Bound<'py, PyAny>)],
    pglat: &Bound<'py, PyAny>,
    pglon: &Bound<'py, PyAny>,
    nx_loc: i64,
    ldpph: bool,
    ldmaxran: bool,
    xcw: Option<&Bound<'py, PyAny>>,
    mcica_constants: Option<&Bound<'py, PyAny>>,
    thermo_constants: Option<&Bound<'py, PyAny>>,
    is_clouds_mode: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let n_sub = parse_nonneg_usize(nx_loc, "nx_loc")?;
    let mc = extract_mcica_constants(py, mcica_constants)?;
    let tc = if is_clouds_mode {
        extract_constants(py, thermo_constants)?
    } else {
        None
    };
    let xcw_tbl = extract_opt_xcw(py, xcw)?;
    let use_f32 = items_2d.iter().all(|(_, obj)| is_f32_ndarray(py, obj))
        && is_f32_ndarray(py, pglat)
        && is_f32_ndarray(py, pglon);
    let (nlev, ncol, bufs2d) = borrow_float_2d_req(py, items_2d, use_f32)?;
    let lat_buf = borrow_float_1d_checked(py, pglat, "pglat", ncol, use_f32)?;
    let lon_buf = borrow_float_1d_checked(py, pglon, "pglon", ncol, use_f32)?;
    let cows2d = bufs_2d_to_f64(&bufs2d);
    let lat_cow = lat_buf.as_slice().as_f64_cow();
    let lon_cow = lon_buf.as_slice().as_f64_cow();
    let res = detach_scoped(py, || {
        if is_clouds_mode {
            diagnose_mcica_clouds_batch_with_constants::<f64>(
                &cows2d[0],
                &cows2d[1],
                &cows2d[2],
                &cows2d[3],
                &cows2d[4],
                &cows2d[5],
                &lat_cow,
                &lon_cow,
                &cows2d[6],
                &cows2d[7],
                &cows2d[8],
                nlev,
                ncol,
                n_sub,
                ldpph,
                ldmaxran,
                xcw_tbl.as_ref(),
                mc.as_ref(),
                tc.as_ref(),
            )
        } else {
            diagnose_mcica_generator_batch_with_constants::<f64>(
                &cows2d[0],
                &cows2d[1],
                &cows2d[2],
                &cows2d[3],
                &cows2d[4],
                &lat_cow,
                &lon_cow,
                &cows2d[5],
                &cows2d[6],
                &cows2d[7],
                nlev,
                ncol,
                n_sub,
                ldpph,
                ldmaxran,
                xcw_tbl.as_ref(),
                mc.as_ref(),
            )
        }
    })
    .map_err(error_to_py)?;
    box_mcica_dict(
        py,
        res.kncldy,
        res.pliqwcin_s,
        res.picewcin_s,
        res.psnowcin_s,
        n_sub,
        nlev,
        ncol,
        use_f32,
    )
}

/// Diagnose Stoelinga–Warner (1999) hydrometeor visibility `[m]`.
#[pyfunction]
#[pyo3(signature = (
    rho, qr, qi, qs, qg,
    *,
    beta_cloud_km=None,
    visibility_constants=None
))]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn physics_diagnose_hydrometeor_visibility<'py>(
    py: Python<'py>,
    rho: &Bound<'py, PyAny>,
    qr: &Bound<'py, PyAny>,
    qi: &Bound<'py, PyAny>,
    qs: &Bound<'py, PyAny>,
    qg: &Bound<'py, PyAny>,
    beta_cloud_km: Option<&Bound<'py, PyAny>>,
    visibility_constants: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyAny>> {
    let vc = extract_mf_vis_constants(py, visibility_constants)?;
    let use_f32 = all_f32(py, &[rho, qr, qi, qs, qg], &[beta_cloud_km]);
    let (shape, bufs) = borrow_float_req_nd(
        py,
        &[("rho", rho), ("qr", qr), ("qi", qi), ("qs", qs), ("qg", qg)],
        use_f32,
    )?;
    let opt_bc = borrow_float_opt_nd(py, beta_cloud_km, "beta_cloud_km", &shape, use_f32)?;
    let cows = bufs_nd_to_f64(&bufs);
    let bc_cow = opt_bc.as_ref().map(|b| b.as_slice().as_f64_cow());
    let out = detach_scoped(py, || {
        diagnose_hydrometeor_visibility_batch_with_constants::<f64>(
            &cows[0],
            &cows[1],
            &cows[2],
            &cows[3],
            &cows[4],
            bc_cow.as_deref(),
            vc.as_ref(),
        )
    })
    .map_err(error_to_py)?;
    into_pyarray_f64_or_f32(py, out, &shape, use_f32)
}

/// Aggregate `(ndtprec, ncol)` precipitation-type diagnostics following `DPRECIPS_XFU`.
#[pyfunction]
#[pyo3(signature = (
    dprecips,
    *,
    stat=None,
    reset=true,
    precip_constants=None
))]
#[inline(never)]
fn physics_diagnose_dprecips_xfu<'py>(
    py: Python<'py>,
    dprecips: &Bound<'py, PyAny>,
    stat: Option<&Bound<'py, PyAny>>,
    reset: bool,
    precip_constants: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyAny>> {
    let eff_stat = parse_xfu_stat(stat)?;
    let pc = extract_mf_precip_constants(py, precip_constants)?;
    let use_f32 = all_f32(py, &[dprecips], &[]);
    let buf = borrow_float_2d_c(py, dprecips, "dprecips", use_f32)?;
    let (ndtprec, ncol) = buf.shape();
    let d_cow = buf.as_slice().as_f64_cow();
    let out = detach_scoped(py, || {
        diagnose_dprecips_xfu_batch_with_constants::<f64>(
            &d_cow,
            ndtprec,
            ncol,
            eff_stat,
            reset,
            pc.as_ref(),
        )
    })
    .map_err(error_to_py)?;
    into_pyarray_f64_or_f32(py, out, &[ncol], use_f32)
}

/// Compute OpenIFS CY50R1 ACRANEB (`AC_CLOUD_MODEL`) cloud optical properties.
#[pyfunction]
#[pyo3(signature = (
    pdelp, pneb, pqi, pql, pr, paprsf, pt,
    *,
    pepsneb=1.0e-12,
    constants=None,
    optics_constants=None
))]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn physics_diagnose_ac_cloud_model<'py>(
    py: Python<'py>,
    pdelp: &Bound<'py, PyAny>,
    pneb: &Bound<'py, PyAny>,
    pqi: &Bound<'py, PyAny>,
    pql: &Bound<'py, PyAny>,
    pr: &Bound<'py, PyAny>,
    paprsf: &Bound<'py, PyAny>,
    pt: &Bound<'py, PyAny>,
    pepsneb: f64,
    constants: Option<&Bound<'py, PyAny>>,
    optics_constants: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyDict>> {
    let tc = extract_constants(py, constants)?;
    let oc = extract_acraneb_constants(py, optics_constants)?;
    let use_f32 = all_f32(py, &[pdelp, pneb, pqi, pql, pr, paprsf, pt], &[]);
    let (nlev, ncol, bufs) = borrow_float_2d_req(
        py,
        &[
            ("pdelp", pdelp),
            ("pneb", pneb),
            ("pqi", pqi),
            ("pql", pql),
            ("pr", pr),
            ("paprsf", paprsf),
            ("pt", pt),
        ],
        use_f32,
    )?;
    let cows = bufs_2d_to_f64(&bufs);
    let res = detach_scoped(py, || {
        diagnose_ac_cloud_model_batch_with_constants::<f64>(
            &cows[0],
            &cows[1],
            &cows[2],
            &cows[3],
            &cows[4],
            &cows[5],
            &cows[6],
            pepsneb,
            nlev,
            ncol,
            tc.as_ref(),
            oc.as_ref(),
        )
    })
    .map_err(error_to_py)?;
    box_dict_f64_or_f32(
        py,
        vec![
            ("bsfsi", res.bsfsi),
            ("bsfsl", res.bsfsl),
            ("bsfti", res.bsfti),
            ("bsftl", res.bsftl),
            ("eoasi", res.eoasi),
            ("eoasl", res.eoasl),
            ("eoati", res.eoati),
            ("eoatl", res.eoatl),
            ("eodsi", res.eodsi),
            ("eodsl", res.eodsl),
            ("eodti", res.eodti),
            ("eodtl", res.eodtl),
            ("usai", res.usai),
            ("usal", res.usal),
            ("usbi", res.usbi),
            ("usbl", res.usbl),
        ],
        &[nlev, ncol],
        use_f32,
    )
}

/// Compute OpenIFS CY50R1 ACRANEB2 (`AC_CLOUD_MODEL2`) cloud optical properties.
#[pyfunction]
#[pyo3(signature = (
    pdelp, pneb, pqi, pql, pr, paprsf, pt, pdeosa,
    *,
    daylight_mask=None,
    constants=None,
    optics_constants=None
))]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn physics_diagnose_ac_cloud_model2<'py>(
    py: Python<'py>,
    pdelp: &Bound<'py, PyAny>,
    pneb: &Bound<'py, PyAny>,
    pqi: &Bound<'py, PyAny>,
    pql: &Bound<'py, PyAny>,
    pr: &Bound<'py, PyAny>,
    paprsf: &Bound<'py, PyAny>,
    pt: &Bound<'py, PyAny>,
    pdeosa: &Bound<'py, PyAny>,
    daylight_mask: Option<&Bound<'py, PyAny>>,
    constants: Option<&Bound<'py, PyAny>>,
    optics_constants: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyDict>> {
    let tc = extract_constants(py, constants)?;
    let oc = extract_acraneb2_constants(py, optics_constants)?;
    let use_f32 = all_f32(py, &[pdelp, pneb, pqi, pql, pr, paprsf, pt, pdeosa], &[]);
    let (nlev, ncol, bufs) = borrow_float_2d_req(
        py,
        &[
            ("pdelp", pdelp),
            ("pneb", pneb),
            ("pqi", pqi),
            ("pql", pql),
            ("pr", pr),
            ("paprsf", paprsf),
            ("pt", pt),
        ],
        use_f32,
    )?;
    let pdeosa_buf = borrow_float_2d_c_checked(py, pdeosa, "pdeosa", (nlev + 1, ncol), use_f32)?;
    let mask_buf = borrow_optional_bool_mask_1d(py, daylight_mask, ncol, "daylight_mask")?;
    let cows = bufs_2d_to_f64(&bufs);
    let deosa_cow = pdeosa_buf.as_slice().as_f64_cow();
    let mask_slice = mask_buf.as_ref().map(|m| m.as_slice());
    let res = detach_scoped(py, || {
        diagnose_ac_cloud_model2_batch_with_constants::<f64>(
            &cows[0],
            &cows[1],
            &cows[2],
            &cows[3],
            &cows[4],
            &cows[5],
            &cows[6],
            &deosa_cow,
            mask_slice,
            nlev,
            ncol,
            tc.as_ref(),
            oc.as_ref(),
        )
    })
    .map_err(error_to_py)?;
    box_dict_f64_or_f32(
        py,
        vec![
            ("bsfsi", res.bsfsi),
            ("bsfsl", res.bsfsl),
            ("bsfti", res.bsfti),
            ("bsftl", res.bsftl),
            ("eoasi", res.eoasi),
            ("eoasl", res.eoasl),
            ("eoati", res.eoati),
            ("eoatl", res.eoatl),
            ("eodsi", res.eodsi),
            ("eodsl", res.eodsl),
            ("eodti", res.eodti),
            ("eodtl", res.eodtl),
            ("eos_i_dir", res.eos_i_dir),
            ("eos_l_dir", res.eos_l_dir),
            ("usai", res.usai),
            ("usal", res.usal),
            ("usbi", res.usbi),
            ("usbl", res.usbl),
        ],
        &[nlev, ncol],
        use_f32,
    )
}

/// Tabulate the Raisanen–Barker McICA Gamma-PDF quantile table `XCW(nmci1, nmci2)`.
#[pyfunction]
#[pyo3(signature = (
    nmci1=DEFAULT_MCICA_NMCI1 as i64,
    nmci2=DEFAULT_MCICA_NMCI2 as i64,
    *,
    mcica_constants=None
))]
#[inline(never)]
fn physics_tabulate_mcica_xcw<'py>(
    py: Python<'py>,
    nmci1: i64,
    nmci2: i64,
    mcica_constants: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyAny>> {
    let n1 = parse_nonneg_usize(nmci1, "nmci1")?;
    let n2 = parse_nonneg_usize(nmci2, "nmci2")?;
    let mc = extract_mcica_constants(py, mcica_constants)?.unwrap_or_default();
    let tbl = detach_scoped(py, || tabulate_mcica_xcw_with_constants(n1, n2, &mc))
        .map_err(error_to_py)?;
    into_c_pyarray2(py, tbl.data, tbl.nmci1, tbl.nmci2)
}

/// Run OpenIFS CY50R1 `MCICA_CLD_GEN` stochastic cloud subcolumn generation.
#[pyfunction]
#[pyo3(signature = (
    pnua, pliqwcin, picewcin, psnowcin, prlc_cf, prlc_cw, pglat, pglon, psigma_qcw, pt, pap,
    *,
    nx_loc=150,
    ldpph=false,
    ldmaxran=true,
    xcw=None,
    mcica_constants=None,
    constants=None
))]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn physics_diagnose_mcica_clouds<'py>(
    py: Python<'py>,
    pnua: &Bound<'py, PyAny>,
    pliqwcin: &Bound<'py, PyAny>,
    picewcin: &Bound<'py, PyAny>,
    psnowcin: &Bound<'py, PyAny>,
    prlc_cf: &Bound<'py, PyAny>,
    prlc_cw: &Bound<'py, PyAny>,
    pglat: &Bound<'py, PyAny>,
    pglon: &Bound<'py, PyAny>,
    psigma_qcw: &Bound<'py, PyAny>,
    pt: &Bound<'py, PyAny>,
    pap: &Bound<'py, PyAny>,
    nx_loc: i64,
    ldpph: bool,
    ldmaxran: bool,
    xcw: Option<&Bound<'py, PyAny>>,
    mcica_constants: Option<&Bound<'py, PyAny>>,
    constants: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyDict>> {
    run_mcica_py(
        py,
        &[
            ("pnua", pnua),
            ("pliqwcin", pliqwcin),
            ("picewcin", picewcin),
            ("psnowcin", psnowcin),
            ("prlc_cf", prlc_cf),
            ("prlc_cw", prlc_cw),
            ("psigma_qcw", psigma_qcw),
            ("pt", pt),
            ("pap", pap),
        ],
        pglat,
        pglon,
        nx_loc,
        ldpph,
        ldmaxran,
        xcw,
        mcica_constants,
        constants,
        true,
    )
}

/// Run OpenIFS CY50R1 `MCICA_CLD_GENERATOR` stochastic cloud subcolumn generation.
#[pyfunction]
#[pyo3(signature = (
    pzf, pavg_cf, pavg_qlw, pavg_qiw, pavg_qsw, pglat, pglon, prlc_cf, prlc_cw, psigma_qcw,
    *,
    nx_loc=150,
    ldpph=false,
    ldmaxran=true,
    xcw=None,
    mcica_constants=None
))]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn physics_diagnose_mcica_generator<'py>(
    py: Python<'py>,
    pzf: &Bound<'py, PyAny>,
    pavg_cf: &Bound<'py, PyAny>,
    pavg_qlw: &Bound<'py, PyAny>,
    pavg_qiw: &Bound<'py, PyAny>,
    pavg_qsw: &Bound<'py, PyAny>,
    pglat: &Bound<'py, PyAny>,
    pglon: &Bound<'py, PyAny>,
    prlc_cf: &Bound<'py, PyAny>,
    prlc_cw: &Bound<'py, PyAny>,
    psigma_qcw: &Bound<'py, PyAny>,
    nx_loc: i64,
    ldpph: bool,
    ldmaxran: bool,
    xcw: Option<&Bound<'py, PyAny>>,
    mcica_constants: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyDict>> {
    run_mcica_py(
        py,
        &[
            ("pzf", pzf),
            ("pavg_cf", pavg_cf),
            ("pavg_qlw", pavg_qlw),
            ("pavg_qiw", pavg_qiw),
            ("pavg_qsw", pavg_qsw),
            ("prlc_cf", prlc_cf),
            ("prlc_cw", prlc_cw),
            ("psigma_qcw", psigma_qcw),
        ],
        pglat,
        pglon,
        nx_loc,
        ldpph,
        ldmaxran,
        xcw,
        mcica_constants,
        None,
        false,
    )
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(
        physics_diagnose_hydrometeor_visibility,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(physics_diagnose_dprecips_xfu, m)?)?;
    m.add_function(wrap_pyfunction!(physics_diagnose_ac_cloud_model, m)?)?;
    m.add_function(wrap_pyfunction!(physics_diagnose_ac_cloud_model2, m)?)?;
    m.add_function(wrap_pyfunction!(physics_diagnose_mcica_clouds, m)?)?;
    m.add_function(wrap_pyfunction!(physics_diagnose_mcica_generator, m)?)?;
    m.add_function(wrap_pyfunction!(physics_tabulate_mcica_xcw, m)?)?;
    Ok(())
}
