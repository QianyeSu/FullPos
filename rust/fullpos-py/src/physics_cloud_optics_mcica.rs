//! Native-precision (`f32`/`f64`) PyO3 bindings for OpenIFS CY50R1 Météo-France visibility,
//! `DPRECIPS_XFU` precipitation-type aggregation, ACRANEB/ACRANEB2 cloud optics,
//! and McICA stochastic cloud subcolumn generation.

use fullpos_core::thermo_constants::ThermodynamicConstants;
use fullpos_core::FullposFloat;
use fullpos_physics::cloud_optics::{
    diagnose_ac_cloud_model2_batch_with_constants, diagnose_ac_cloud_model_batch_with_constants,
    Acraneb2CloudOpticsConstants, AcranebCloudOpticsConstants,
};
use fullpos_physics::mcica::{
    diagnose_mcica_clouds_batch_with_constants, diagnose_mcica_generator_batch_with_constants,
    tabulate_mcica_xcw_with_constants, McicaConstants, McicaXcwTable, DEFAULT_MCICA_NMCI1,
    DEFAULT_MCICA_NMCI2,
};
use fullpos_physics::meteofrance_diag::{
    diagnose_dprecips_xfu_batch_with_constants,
    diagnose_hydrometeor_visibility_batch_with_constants, MeteoFrancePrecipConstants,
    MeteoFranceVisibilityConstants, PrecipXfuStat,
};
use numpy::Element;
use pyo3::prelude::*;
use pyo3::types::PyDict;

use crate::constants::extract_constants;
use crate::ffi::{
    borrow_float_2d_c, borrow_nd_c, borrow_optional_bool_mask_1d, dispatch_f32_f64,
    into_c_pyarray2, into_pyarray1, into_pyarray_dyn, is_f32_ndarray, parse_nonneg_usize,
    value_err, FfiFloat,
};
use crate::{detach_scoped, error_to_py};

use super::physics_cloud_optics_constants::{
    extract_acraneb2_constants, extract_acraneb_constants, extract_mcica_constants,
    extract_mf_precip_constants, extract_mf_vis_constants,
};
use super::{
    all_f32, borrow_2d_cols, borrow_opt_typed, borrow_req_one, borrow_req_typed, box_dict,
    opt_slices_of, parse_enum_arg, slices_of,
};

// ---------------------------------------------------------------------------
// Shared typed marshaling helpers
// ---------------------------------------------------------------------------

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn box_mcica_dict<'py, T: Element>(
    py: Python<'py>,
    kncldy: Vec<i32>,
    pliqwcin_s: Vec<T>,
    picewcin_s: Vec<T>,
    psnowcin_s: Vec<T>,
    nx_loc: usize,
    nlev: usize,
    ncol: usize,
) -> PyResult<Bound<'py, PyDict>> {
    let dict = PyDict::new(py);
    let shape_3d = [nx_loc, nlev, ncol];
    dict.set_item("kncldy", into_pyarray1(py, kncldy))?;
    dict.set_item("pliqwcin_s", into_pyarray_dyn(py, pliqwcin_s, &shape_3d)?)?;
    dict.set_item("picewcin_s", into_pyarray_dyn(py, picewcin_s, &shape_3d)?)?;
    dict.set_item("psnowcin_s", into_pyarray_dyn(py, psnowcin_s, &shape_3d)?)?;
    Ok(dict)
}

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

#[allow(clippy::too_many_arguments)]
fn run_mcica_typed<'py, T: FfiFloat + FullposFloat>(
    py: Python<'py>,
    items_2d: &[(&str, &Bound<'py, PyAny>)],
    pglat: &Bound<'py, PyAny>,
    pglon: &Bound<'py, PyAny>,
    n_sub: usize,
    ldpph: bool,
    ldmaxran: bool,
    xcw_tbl: Option<&McicaXcwTable>,
    mc: Option<&McicaConstants>,
    tc: Option<&ThermodynamicConstants>,
    is_clouds_mode: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let (nlev, ncol, bufs2d) = borrow_2d_cols::<T>(py, items_2d)?;
    let s2d = slices_of(&bufs2d);
    let lat_b = borrow_req_one::<T>(py, "pglat", pglat, &[ncol])?;
    let lon_b = borrow_req_one::<T>(py, "pglon", pglon, &[ncol])?;
    let lat = lat_b.as_slice();
    let lon = lon_b.as_slice();
    let res = detach_scoped(py, || {
        if is_clouds_mode {
            diagnose_mcica_clouds_batch_with_constants::<T>(
                s2d[0], s2d[1], s2d[2], s2d[3], s2d[4], s2d[5], lat, lon, s2d[6], s2d[7], s2d[8],
                nlev, ncol, n_sub, ldpph, ldmaxran, xcw_tbl, mc, tc,
            )
        } else {
            diagnose_mcica_generator_batch_with_constants::<T>(
                s2d[0], s2d[1], s2d[2], s2d[3], s2d[4], lat, lon, s2d[5], s2d[6], s2d[7], nlev,
                ncol, n_sub, ldpph, ldmaxran, xcw_tbl, mc,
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
    )
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn run_mcica_py<'py>(
    py: Python<'py>,
    items_2d: &[(&str, &Bound<'py, PyAny>)],
    pglat: &Bound<'py, PyAny>,
    pglon: &Bound<'py, PyAny>,
    nx_loc: crate::ffi::StrictI64,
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
    dispatch_f32_f64!(
        use_f32,
        run_mcica_typed,
        (
            py,
            items_2d,
            pglat,
            pglon,
            n_sub,
            ldpph,
            ldmaxran,
            xcw_tbl.as_ref(),
            mc.as_ref(),
            tc.as_ref(),
            is_clouds_mode
        )
    )
}

#[allow(clippy::too_many_arguments)]
fn run_hydrometeor_vis_typed<'py, T: FfiFloat + FullposFloat>(
    py: Python<'py>,
    rho: &Bound<'py, PyAny>,
    qr: &Bound<'py, PyAny>,
    qi: &Bound<'py, PyAny>,
    qs: &Bound<'py, PyAny>,
    qg: &Bound<'py, PyAny>,
    beta_cloud_km: Option<&Bound<'py, PyAny>>,
    vc: Option<&MeteoFranceVisibilityConstants>,
) -> PyResult<Bound<'py, PyAny>> {
    let (shape, bufs) = borrow_req_typed::<T>(
        py,
        &[("rho", rho), ("qr", qr), ("qi", qi), ("qs", qs), ("qg", qg)],
    )?;
    let opt_bc = borrow_opt_typed::<T>(py, &[("beta_cloud_km", beta_cloud_km)], &shape)?;
    let s = slices_of(&bufs);
    let bc = opt_slices_of(&opt_bc);
    let out = detach_scoped(py, || {
        diagnose_hydrometeor_visibility_batch_with_constants::<T>(
            s[0], s[1], s[2], s[3], s[4], bc[0], vc,
        )
    })
    .map_err(error_to_py)?;
    into_pyarray_dyn(py, out, &shape)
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
    dispatch_f32_f64!(
        use_f32,
        run_hydrometeor_vis_typed,
        (py, rho, qr, qi, qs, qg, beta_cloud_km, vc.as_ref())
    )
}

fn run_dprecips_xfu_typed<'py, T: FfiFloat + FullposFloat>(
    py: Python<'py>,
    dprecips: &Bound<'py, PyAny>,
    eff_stat: PrecipXfuStat,
    reset: bool,
    pc: Option<&MeteoFrancePrecipConstants>,
) -> PyResult<Bound<'py, PyAny>> {
    let (ndtprec, ncol, bufs) = borrow_2d_cols::<T>(py, &[("dprecips", dprecips)])?;
    let d_slice = bufs[0].as_slice();
    let out = detach_scoped(py, || {
        diagnose_dprecips_xfu_batch_with_constants::<T>(d_slice, ndtprec, ncol, eff_stat, reset, pc)
    })
    .map_err(error_to_py)?;
    into_pyarray_dyn(py, out, &[ncol])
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
    dispatch_f32_f64!(
        use_f32,
        run_dprecips_xfu_typed,
        (py, dprecips, eff_stat, reset, pc.as_ref())
    )
}

#[allow(clippy::too_many_arguments)]
fn run_ac_cloud_model_typed<'py, T: FfiFloat + FullposFloat>(
    py: Python<'py>,
    pdelp: &Bound<'py, PyAny>,
    pneb: &Bound<'py, PyAny>,
    pqi: &Bound<'py, PyAny>,
    pql: &Bound<'py, PyAny>,
    pr: &Bound<'py, PyAny>,
    paprsf: &Bound<'py, PyAny>,
    pt: &Bound<'py, PyAny>,
    pepsneb: f64,
    tc: Option<&ThermodynamicConstants>,
    oc: Option<&AcranebCloudOpticsConstants>,
) -> PyResult<Bound<'py, PyDict>> {
    let (nlev, ncol, bufs) = borrow_2d_cols::<T>(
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
    )?;
    let s = slices_of(&bufs);
    let res = detach_scoped(py, || {
        diagnose_ac_cloud_model_batch_with_constants::<T>(
            s[0], s[1], s[2], s[3], s[4], s[5], s[6], pepsneb, nlev, ncol, tc, oc,
        )
    })
    .map_err(error_to_py)?;
    box_dict(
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
    )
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
    #[pyo3(from_py_with = crate::ffi::extract_strict_f64)] pepsneb: f64,
    constants: Option<&Bound<'py, PyAny>>,
    optics_constants: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyDict>> {
    let tc = extract_constants(py, constants)?;
    let oc = extract_acraneb_constants(py, optics_constants)?;
    let use_f32 = all_f32(py, &[pdelp, pneb, pqi, pql, pr, paprsf, pt], &[]);
    dispatch_f32_f64!(
        use_f32,
        run_ac_cloud_model_typed,
        (
            py,
            pdelp,
            pneb,
            pqi,
            pql,
            pr,
            paprsf,
            pt,
            pepsneb,
            tc.as_ref(),
            oc.as_ref()
        )
    )
}

#[allow(clippy::too_many_arguments)]
fn run_ac_cloud_model2_typed<'py, T: FfiFloat + FullposFloat>(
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
    tc: Option<&ThermodynamicConstants>,
    oc: Option<&Acraneb2CloudOpticsConstants>,
) -> PyResult<Bound<'py, PyDict>> {
    let (nlev, ncol, bufs) = borrow_2d_cols::<T>(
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
    )?;
    let pdeosa_buf = borrow_nd_c::<T>(py, pdeosa, "pdeosa", T::DTYPE_NAME)?;
    if pdeosa_buf.shape() != [nlev + 1, ncol] {
        return Err(value_err(format!(
            "pdeosa shape {:?} does not match expected [{}, {ncol}]",
            pdeosa_buf.shape(),
            nlev + 1
        )));
    }
    let mask_buf = borrow_optional_bool_mask_1d(py, daylight_mask, ncol, "daylight_mask")?;
    let s = slices_of(&bufs);
    let deosa_slice = pdeosa_buf.as_slice();
    let mask_slice = mask_buf.as_ref().map(|m| m.as_slice());
    let res = detach_scoped(py, || {
        diagnose_ac_cloud_model2_batch_with_constants::<T>(
            s[0],
            s[1],
            s[2],
            s[3],
            s[4],
            s[5],
            s[6],
            deosa_slice,
            mask_slice,
            nlev,
            ncol,
            tc,
            oc,
        )
    })
    .map_err(error_to_py)?;
    box_dict(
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
    dispatch_f32_f64!(
        use_f32,
        run_ac_cloud_model2_typed,
        (
            py,
            pdelp,
            pneb,
            pqi,
            pql,
            pr,
            paprsf,
            pt,
            pdeosa,
            daylight_mask,
            tc.as_ref(),
            oc.as_ref()
        )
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
    #[pyo3(from_py_with = crate::ffi::extract_strict_i64)] nmci1: i64,
    #[pyo3(from_py_with = crate::ffi::extract_strict_i64)] nmci2: i64,
    mcica_constants: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyAny>> {
    let n1 = parse_nonneg_usize(crate::ffi::StrictI64(nmci1), "nmci1")?;
    let n2 = parse_nonneg_usize(crate::ffi::StrictI64(nmci2), "nmci2")?;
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
    #[pyo3(from_py_with = crate::ffi::extract_strict_i64)] nx_loc: i64,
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
        crate::ffi::StrictI64(nx_loc),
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
    #[pyo3(from_py_with = crate::ffi::extract_strict_i64)] nx_loc: i64,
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
        crate::ffi::StrictI64(nx_loc),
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
