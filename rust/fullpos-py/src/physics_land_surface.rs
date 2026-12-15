//! PyO3 bindings for OpenIFS CY50R1 land-surface & surface-energy-balance routines:
//! `VSFLX`, `VLAMSK`, `SURFSEB_CTL`, `VSURF`, `VEVAP`, `CANALB`, `SPPGUST`.

use fullpos_core::ThermodynamicConstants;
use fullpos_physics::land_surface::{
    diagnose_skin_conductivity_batch_with_constants,
    diagnose_surface_canopy_resistance_batch_with_constants,
    diagnose_surface_energy_balance_batch_with_constants,
    diagnose_surface_evap_partition_batch_with_constants,
    diagnose_surface_gust_batch_with_constants,
    diagnose_surface_kinematic_fluxes_batch_with_constants,
    diagnose_urban_canyon_albedo_batch_with_constants,
    LandSurfaceConstants as RustLandSurfaceConstants,
};
use fullpos_physics::moist_thermo::MoistThermoConstants as RustMoistThermoConstants;
use pyo3::prelude::*;
use pyo3::types::PyDict;

use crate::constants::extract_constants;
use crate::ffi::{borrow_1d, dispatch_f32_f64, into_pyarray_dyn, FfiFloat};
use crate::{detach_scoped, error_to_py};

use super::physics_convection::{borrow_opt_elem, borrow_req_elem};
use super::{
    all_f32, borrow_2d_cols, borrow_opt_typed, borrow_req_typed, box_dict, extract_moist_constants,
    opt_slices_of, slices_of,
};

define_py_constants!(
    LandSurfaceConstants,
    RustLandSurfaceConstants,
    parse_land_surface_constants_mapping,
    extract_land_surface_constants,
    "Immutable, validated OpenIFS CY50R1 land-surface, soil, canopy, and urban constants.",
    [
        rvtmp2,
        rsigma,
        rlstt,
        kappa,
        pbl_height_m,
        rugn,
        rugna,
        rugnb,
        rsalin,
        rh_ice_min_flk,
        rvtrsr_low,
        rvtrsr_high,
        rlhaero,
        rlhaeros,
        rho_cp_snow_canopy,
        rcepsw,
        rvlamsk_desert,
        rvlamsks_desert,
        rvlamsk_snow,
        rvlamsks_snow,
        zepsf3,
        vsurf_rva,
        rsnlarge,
        rsnlargesn,
        rsnlargewt,
        rsnsnow,
        rsnsnowhveg,
        rsnrttemp,
        zsnow_glacier,
        zsnow_sice,
        rsn_glacier_thresh,
        rqsncr,
        rhoci,
        rhoice,
        rsminz,
        fsntconda,
        fsntcondb,
        fsntcondc,
        rlambdamin,
        rlambdamax,
        rlambdaice,
        rlambdawat,
        rkerst1,
        rkerst2,
        rkerst3,
        rdaw1,
        rtf1,
        rtf2,
        rclu,
        rrsf1a,
        rrsf1b,
        rrsf1c,
        rwcap,
        rwpwp,
        rwsat,
        rlambdadry,
        rlamsat1,
        rvrsminb_default,
        bare_soil_wilt_floor,
        rurbtc,
        rurbres,
        urban_wall_albedo,
        urban_road_albedo,
        urban_canyon_hwr,
        urban_sky_scatter_frac,
        urban_tan_theta_floor
    ]
);

// ---------------------------------------------------------------------------
// 1. VSFLX — Surface Kinematic Fluxes
// ---------------------------------------------------------------------------

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn run_vsflx_typed<'py, T: FfiFloat>(
    py: Python<'py>,
    u: &Bound<'py, PyAny>,
    v: &Bound<'py, PyAny>,
    t: &Bound<'py, PyAny>,
    q: &Bound<'py, PyAny>,
    ps: &Bound<'py, PyAny>,
    cptgz_lev: &Bound<'py, PyAny>,
    cpts: &Bound<'py, PyAny>,
    qs: &Bound<'py, PyAny>,
    cfm: &Bound<'py, PyAny>,
    cfh: &Bound<'py, PyAny>,
    cfq: &Bound<'py, PyAny>,
    cair: &Bound<'py, PyAny>,
    csat: &Bound<'py, PyAny>,
    u_curr: Option<&Bound<'py, PyAny>>,
    v_curr: Option<&Bound<'py, PyAny>>,
    dt: f64,
    rvdifts: f64,
    ls: Option<RustLandSurfaceConstants>,
    tc: Option<ThermodynamicConstants>,
) -> PyResult<Bound<'py, PyDict>> {
    let (shape, req) = borrow_req_typed::<T>(
        py,
        &[
            ("u", u),
            ("v", v),
            ("t", t),
            ("q", q),
            ("ps", ps),
            ("cptgz_lev", cptgz_lev),
            ("cpts", cpts),
            ("qs", qs),
            ("cfm", cfm),
            ("cfh", cfh),
            ("cfq", cfq),
            ("cair", cair),
            ("csat", csat),
        ],
    )?;
    let opt = borrow_opt_typed::<T>(py, &[("u_curr", u_curr), ("v_curr", v_curr)], &shape)?;
    let s = slices_of(&req);
    let o = opt_slices_of(&opt);
    let batch = detach_scoped(py, || {
        diagnose_surface_kinematic_fluxes_batch_with_constants(
            s[0],
            s[1],
            s[2],
            s[3],
            s[4],
            s[5],
            s[6],
            s[7],
            s[8],
            s[9],
            s[10],
            s[11],
            s[12],
            o[0],
            o[1],
            dt,
            rvdifts,
            tc.as_ref(),
            ls.as_ref(),
        )
    })
    .map_err(error_to_py)?;
    box_dict(
        py,
        vec![
            ("kmfl", batch.kmfl),
            ("khfl", batch.khfl),
            ("kqfl", batch.kqfl),
        ],
        &shape,
    )
}

#[pyfunction]
#[pyo3(signature = (
    u, v, t, q, ps, cptgz_lev, cpts, qs, cfm, cfh, cfq, cair, csat,
    *,
    u_curr=None,
    v_curr=None,
    dt=900.0,
    rvdifts=1.5,
    land_constants=None,
    constants=None
))]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn physics_diagnose_surface_kinematic_fluxes<'py>(
    py: Python<'py>,
    u: &Bound<'py, PyAny>,
    v: &Bound<'py, PyAny>,
    t: &Bound<'py, PyAny>,
    q: &Bound<'py, PyAny>,
    ps: &Bound<'py, PyAny>,
    cptgz_lev: &Bound<'py, PyAny>,
    cpts: &Bound<'py, PyAny>,
    qs: &Bound<'py, PyAny>,
    cfm: &Bound<'py, PyAny>,
    cfh: &Bound<'py, PyAny>,
    cfq: &Bound<'py, PyAny>,
    cair: &Bound<'py, PyAny>,
    csat: &Bound<'py, PyAny>,
    u_curr: Option<&Bound<'py, PyAny>>,
    v_curr: Option<&Bound<'py, PyAny>>,
    dt: f64,
    rvdifts: f64,
    land_constants: Option<&Bound<'py, PyAny>>,
    constants: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyDict>> {
    let ls = extract_land_surface_constants(py, land_constants)?;
    let tc = extract_constants(py, constants)?;
    let use_f32 = all_f32(
        py,
        &[
            u, v, t, q, ps, cptgz_lev, cpts, qs, cfm, cfh, cfq, cair, csat,
        ],
        &[u_curr, v_curr],
    );
    dispatch_f32_f64!(
        use_f32,
        run_vsflx_typed,
        (
            py, u, v, t, q, ps, cptgz_lev, cpts, qs, cfm, cfh, cfq, cair, csat, u_curr, v_curr, dt,
            rvdifts, ls, tc
        )
    )
}

// ---------------------------------------------------------------------------
// 2. VLAMSK — Skin Conductivity
// ---------------------------------------------------------------------------

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn run_vlamsk_typed<'py, T: FfiFloat>(
    py: Python<'py>,
    tskm1m: &Bound<'py, PyAny>,
    tsrf: &Bound<'py, PyAny>,
    snm_top: &Bound<'py, PyAny>,
    snm_total: Option<&Bound<'py, PyAny>>,
    rsn_top: &Bound<'py, PyAny>,
    ldsice: &Bound<'py, PyAny>,
    ktvl: &Bound<'py, PyAny>,
    ktvh: &Bound<'py, PyAny>,
    wsa_top: Option<&Bound<'py, PyAny>>,
    ksoty: Option<&Bound<'py, PyAny>>,
    rvlamskl: Option<&Bound<'py, PyAny>>,
    rvlamsksl: Option<&Bound<'py, PyAny>>,
    rvlamskh: Option<&Bound<'py, PyAny>>,
    rvlamsksh: Option<&Bound<'py, PyAny>>,
    rlambdadrym: Option<&Bound<'py, PyAny>>,
    rwsatm: Option<&Bound<'py, PyAny>>,
    rlamsat1m: Option<&Bound<'py, PyAny>>,
    dt: f64,
    lsicoup: bool,
    leskti5: bool,
    leskti8: bool,
    ls: Option<RustLandSurfaceConstants>,
    tc: Option<ThermodynamicConstants>,
) -> PyResult<Bound<'py, PyAny>> {
    let (ntiles, ncol, tile_req) = borrow_2d_cols::<T>(py, &[("tskm1m", tskm1m), ("tsrf", tsrf)])?;
    let col_shape = [ncol];
    let col_req_f = borrow_req_elem::<T>(
        py,
        &[("snm_top", snm_top), ("rsn_top", rsn_top)],
        T::DTYPE_NAME,
        &col_shape,
    )?;
    let col_req_b = borrow_req_elem::<bool>(py, &[("ldsice", ldsice)], "bool", &col_shape)?;
    let col_req_u =
        borrow_req_elem::<u8>(py, &[("ktvl", ktvl), ("ktvh", ktvh)], "uint8", &col_shape)?;
    let col_opt_f = borrow_opt_elem::<T>(
        py,
        &[
            ("snm_total", snm_total),
            ("wsa_top", wsa_top),
            ("rvlamskl", rvlamskl),
            ("rvlamsksl", rvlamsksl),
            ("rvlamskh", rvlamskh),
            ("rvlamsksh", rvlamsksh),
            ("rlambdadrym", rlambdadrym),
            ("rwsatm", rwsatm),
            ("rlamsat1m", rlamsat1m),
        ],
        T::DTYPE_NAME,
        &col_shape,
    )?;
    let col_opt_u = borrow_opt_elem::<u8>(py, &[("ksoty", ksoty)], "uint8", &col_shape)?;
    let tr = slices_of(&tile_req);
    let cr = slices_of(&col_req_f);
    let cb = col_req_b[0].as_slice();
    let cu = slices_of(&col_req_u);
    let co = opt_slices_of(&col_opt_f);
    let ksoty_s = col_opt_u[0].as_ref().map(|b| b.as_slice());

    let out = detach_scoped(py, || {
        diagnose_skin_conductivity_batch_with_constants(
            tr[0],
            tr[1],
            cr[0],
            co[0],
            cr[1],
            cb,
            cu[0],
            cu[1],
            co[1],
            ksoty_s,
            co[2],
            co[3],
            co[4],
            co[5],
            co[6],
            co[7],
            co[8],
            ntiles,
            ncol,
            dt,
            lsicoup,
            leskti5,
            leskti8,
            tc.as_ref(),
            ls.as_ref(),
        )
    })
    .map_err(error_to_py)?;
    into_pyarray_dyn(py, out, &[ntiles, ncol])
}

#[pyfunction]
#[pyo3(signature = (
    tskm1m, tsrf, snm_top, rsn_top, ldsice, ktvl, ktvh,
    *,
    snm_total=None,
    wsa_top=None,
    ksoty=None,
    rvlamskl=None,
    rvlamsksl=None,
    rvlamskh=None,
    rvlamsksh=None,
    rlambdadrym=None,
    rwsatm=None,
    rlamsat1m=None,
    dt=900.0,
    lsicoup=false,
    leskti5=true,
    leskti8=true,
    land_constants=None,
    constants=None
))]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn physics_diagnose_skin_conductivity<'py>(
    py: Python<'py>,
    tskm1m: &Bound<'py, PyAny>,
    tsrf: &Bound<'py, PyAny>,
    snm_top: &Bound<'py, PyAny>,
    rsn_top: &Bound<'py, PyAny>,
    ldsice: &Bound<'py, PyAny>,
    ktvl: &Bound<'py, PyAny>,
    ktvh: &Bound<'py, PyAny>,
    snm_total: Option<&Bound<'py, PyAny>>,
    wsa_top: Option<&Bound<'py, PyAny>>,
    ksoty: Option<&Bound<'py, PyAny>>,
    rvlamskl: Option<&Bound<'py, PyAny>>,
    rvlamsksl: Option<&Bound<'py, PyAny>>,
    rvlamskh: Option<&Bound<'py, PyAny>>,
    rvlamsksh: Option<&Bound<'py, PyAny>>,
    rlambdadrym: Option<&Bound<'py, PyAny>>,
    rwsatm: Option<&Bound<'py, PyAny>>,
    rlamsat1m: Option<&Bound<'py, PyAny>>,
    dt: f64,
    lsicoup: bool,
    leskti5: bool,
    leskti8: bool,
    land_constants: Option<&Bound<'py, PyAny>>,
    constants: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyAny>> {
    let ls = extract_land_surface_constants(py, land_constants)?;
    let tc = extract_constants(py, constants)?;
    let use_f32 = all_f32(
        py,
        &[tskm1m, tsrf, snm_top, rsn_top],
        &[
            snm_total,
            wsa_top,
            rvlamskl,
            rvlamsksl,
            rvlamskh,
            rvlamsksh,
            rlambdadrym,
            rwsatm,
            rlamsat1m,
        ],
    );
    dispatch_f32_f64!(
        use_f32,
        run_vlamsk_typed,
        (
            py,
            tskm1m,
            tsrf,
            snm_top,
            snm_total,
            rsn_top,
            ldsice,
            ktvl,
            ktvh,
            wsa_top,
            ksoty,
            rvlamskl,
            rvlamsksl,
            rvlamskh,
            rvlamsksh,
            rlambdadrym,
            rwsatm,
            rlamsat1m,
            dt,
            lsicoup,
            leskti5,
            leskti8,
            ls,
            tc
        )
    )
}

// ---------------------------------------------------------------------------
// 3. SURFSEB_CTL — Surface Energy Balance
// ---------------------------------------------------------------------------

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn run_surfseb_typed<'py, T: FfiFloat>(
    py: Python<'py>,
    sskm1m: &Bound<'py, PyAny>,
    tskm1m: &Bound<'py, PyAny>,
    qskm1m: &Bound<'py, PyAny>,
    dqsdt: &Bound<'py, PyAny>,
    rhochu: &Bound<'py, PyAny>,
    rhocqu: &Bound<'py, PyAny>,
    alphal: &Bound<'py, PyAny>,
    alphas: &Bound<'py, PyAny>,
    ssrfl: &Bound<'py, PyAny>,
    frti: &Bound<'py, PyAny>,
    tsrf: &Bound<'py, PyAny>,
    lamsk: &Bound<'py, PyAny>,
    slrfl: &Bound<'py, PyAny>,
    tskrad: &Bound<'py, PyAny>,
    emis: &Bound<'py, PyAny>,
    asl: &Bound<'py, PyAny>,
    bsl: &Bound<'py, PyAny>,
    aql: &Bound<'py, PyAny>,
    bql: &Bound<'py, PyAny>,
    hlice: Option<&Bound<'py, PyAny>>,
    lelwdd: bool,
    lelwtl: bool,
    ls: Option<RustLandSurfaceConstants>,
    tc: Option<ThermodynamicConstants>,
) -> PyResult<Bound<'py, PyDict>> {
    let (ntiles, ncol, tile_req) = borrow_2d_cols::<T>(
        py,
        &[
            ("sskm1m", sskm1m),
            ("tskm1m", tskm1m),
            ("qskm1m", qskm1m),
            ("dqsdt", dqsdt),
            ("rhochu", rhochu),
            ("rhocqu", rhocqu),
            ("alphal", alphal),
            ("alphas", alphas),
            ("ssrfl", ssrfl),
            ("frti", frti),
            ("tsrf", tsrf),
            ("lamsk", lamsk),
        ],
    )?;
    let col_shape = [ncol];
    let col_req = borrow_req_elem::<T>(
        py,
        &[
            ("slrfl", slrfl),
            ("tskrad", tskrad),
            ("emis", emis),
            ("asl", asl),
            ("bsl", bsl),
            ("aql", aql),
            ("bql", bql),
        ],
        T::DTYPE_NAME,
        &col_shape,
    )?;
    let col_opt = borrow_opt_elem::<T>(py, &[("hlice", hlice)], T::DTYPE_NAME, &col_shape)?;
    let t = slices_of(&tile_req);
    let c = slices_of(&col_req);
    let hlice_s = col_opt[0].as_ref().map(|b| b.as_slice());

    let batch = detach_scoped(py, || {
        diagnose_surface_energy_balance_batch_with_constants(
            t[0],
            t[1],
            t[2],
            t[3],
            t[4],
            t[5],
            t[6],
            t[7],
            t[8],
            t[9],
            t[10],
            t[11],
            c[0],
            c[1],
            c[2],
            c[3],
            c[4],
            c[5],
            c[6],
            hlice_s,
            ntiles,
            ncol,
            lelwdd,
            lelwtl,
            tc.as_ref(),
            ls.as_ref(),
        )
    })
    .map_err(error_to_py)?;

    let tile_shape = [ntiles, ncol];
    let dict = box_dict(
        py,
        vec![
            ("js", batch.js),
            ("jq", batch.jq),
            ("ssk", batch.ssk),
            ("tsk", batch.tsk),
            ("ssh", batch.ssh),
            ("slh", batch.slh),
            ("str", batch.str),
            ("g0", batch.g0),
        ],
        &tile_shape,
    )?;
    dict.set_item("sl", into_pyarray_dyn(py, batch.sl, &col_shape)?)?;
    dict.set_item("ql", into_pyarray_dyn(py, batch.ql, &col_shape)?)?;
    Ok(dict)
}

#[pyfunction]
#[pyo3(signature = (
    sskm1m, tskm1m, qskm1m, dqsdt, rhochu, rhocqu, alphal, alphas, ssrfl, frti, tsrf, lamsk,
    slrfl, tskrad, emis, asl, bsl, aql, bql,
    *,
    hlice=None,
    lelwdd=false,
    lelwtl=false,
    land_constants=None,
    constants=None
))]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn physics_diagnose_surface_energy_balance<'py>(
    py: Python<'py>,
    sskm1m: &Bound<'py, PyAny>,
    tskm1m: &Bound<'py, PyAny>,
    qskm1m: &Bound<'py, PyAny>,
    dqsdt: &Bound<'py, PyAny>,
    rhochu: &Bound<'py, PyAny>,
    rhocqu: &Bound<'py, PyAny>,
    alphal: &Bound<'py, PyAny>,
    alphas: &Bound<'py, PyAny>,
    ssrfl: &Bound<'py, PyAny>,
    frti: &Bound<'py, PyAny>,
    tsrf: &Bound<'py, PyAny>,
    lamsk: &Bound<'py, PyAny>,
    slrfl: &Bound<'py, PyAny>,
    tskrad: &Bound<'py, PyAny>,
    emis: &Bound<'py, PyAny>,
    asl: &Bound<'py, PyAny>,
    bsl: &Bound<'py, PyAny>,
    aql: &Bound<'py, PyAny>,
    bql: &Bound<'py, PyAny>,
    hlice: Option<&Bound<'py, PyAny>>,
    lelwdd: bool,
    lelwtl: bool,
    land_constants: Option<&Bound<'py, PyAny>>,
    constants: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyDict>> {
    let ls = extract_land_surface_constants(py, land_constants)?;
    let tc = extract_constants(py, constants)?;
    let use_f32 = all_f32(
        py,
        &[
            sskm1m, tskm1m, qskm1m, dqsdt, rhochu, rhocqu, alphal, alphas, ssrfl, frti, tsrf,
            lamsk, slrfl, tskrad, emis, asl, bsl, aql, bql,
        ],
        &[hlice],
    );
    dispatch_f32_f64!(
        use_f32,
        run_surfseb_typed,
        (
            py, sskm1m, tskm1m, qskm1m, dqsdt, rhochu, rhocqu, alphal, alphas, ssrfl, frti, tsrf,
            lamsk, slrfl, tskrad, emis, asl, bsl, aql, bql, hlice, lelwdd, lelwtl, ls, tc
        )
    )
}

// ---------------------------------------------------------------------------
// 4. VSURF — Canopy & Bare-Soil Resistance (LEAGS = .FALSE.)
// ---------------------------------------------------------------------------

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn run_vsurf_typed<'py, T: FfiFloat>(
    py: Python<'py>,
    wsa_m1m: &Bound<'py, PyAny>,
    tsa_m1m: &Bound<'py, PyAny>,
    t_lev: &Bound<'py, PyAny>,
    q_lev: &Bound<'py, PyAny>,
    p_surf: &Bound<'py, PyAny>,
    tsk_m1m: &Bound<'py, PyAny>,
    srfd: &Bound<'py, PyAny>,
    raq: &Bound<'py, PyAny>,
    plail: &Bound<'py, PyAny>,
    plaih: &Bound<'py, PyAny>,
    frti_7: &Bound<'py, PyAny>,
    frti_8: &Bound<'py, PyAny>,
    frti_9: &Bound<'py, PyAny>,
    ktvl: &Bound<'py, PyAny>,
    ktvh: &Bound<'py, PyAny>,
    ksoty: &Bound<'py, PyAny>,
    soil_depths: Option<&Bound<'py, PyAny>>,
    rvcovl: Option<&Bound<'py, PyAny>>,
    rvcovh: Option<&Bound<'py, PyAny>>,
    rvhstrl: Option<&Bound<'py, PyAny>>,
    rvhstrh: Option<&Bound<'py, PyAny>>,
    rvrsminl: Option<&Bound<'py, PyAny>>,
    rvrsminh: Option<&Bound<'py, PyAny>>,
    rvrsminb: Option<&Bound<'py, PyAny>>,
    wetb_in: Option<&Bound<'py, PyAny>>,
    wetl_in: Option<&Bound<'py, PyAny>>,
    wetlu_in: Option<&Bound<'py, PyAny>>,
    weth_in: Option<&Bound<'py, PyAny>>,
    weths_in: Option<&Bound<'py, PyAny>>,
    tile: usize,
    leocsa: bool,
    levgen: bool,
    leurban: bool,
    ls: Option<RustLandSurfaceConstants>,
    mc: Option<RustMoistThermoConstants>,
    tc: Option<ThermodynamicConstants>,
) -> PyResult<Bound<'py, PyDict>> {
    let (klevs, ncol, lay_req) =
        borrow_2d_cols::<T>(py, &[("wsa_m1m", wsa_m1m), ("tsa_m1m", tsa_m1m)])?;
    let col_shape = [ncol];
    let col_req_f = borrow_req_elem::<T>(
        py,
        &[
            ("t_lev", t_lev),
            ("q_lev", q_lev),
            ("p_surf", p_surf),
            ("tsk_m1m", tsk_m1m),
            ("srfd", srfd),
            ("raq", raq),
            ("plail", plail),
            ("plaih", plaih),
            ("frti_7", frti_7),
            ("frti_8", frti_8),
            ("frti_9", frti_9),
        ],
        T::DTYPE_NAME,
        &col_shape,
    )?;
    let col_req_u = borrow_req_elem::<u8>(
        py,
        &[("ktvl", ktvl), ("ktvh", ktvh), ("ksoty", ksoty)],
        "uint8",
        &col_shape,
    )?;
    let soil_d = match soil_depths.filter(|v| !v.is_none()) {
        Some(obj) => Some(borrow_1d::<f64>(py, obj, "soil_depths", "float64")?),
        None => None,
    };
    let col_opt_f = borrow_opt_elem::<T>(
        py,
        &[
            ("rvcovl", rvcovl),
            ("rvcovh", rvcovh),
            ("rvhstrl", rvhstrl),
            ("rvhstrh", rvhstrh),
            ("rvrsminl", rvrsminl),
            ("rvrsminh", rvrsminh),
            ("rvrsminb", rvrsminb),
            ("wetb_in", wetb_in),
            ("wetl_in", wetl_in),
            ("wetlu_in", wetlu_in),
            ("weth_in", weth_in),
            ("weths_in", weths_in),
        ],
        T::DTYPE_NAME,
        &col_shape,
    )?;
    let l = slices_of(&lay_req);
    let f = slices_of(&col_req_f);
    let u = slices_of(&col_req_u);
    let o = opt_slices_of(&col_opt_f);
    let sd = soil_d.as_ref().map(|b| b.as_slice());

    let batch = detach_scoped(py, || {
        diagnose_surface_canopy_resistance_batch_with_constants(
            l[0],
            l[1],
            f[0],
            f[1],
            f[2],
            f[3],
            f[4],
            f[5],
            f[6],
            f[7],
            f[8],
            f[9],
            f[10],
            u[0],
            u[1],
            u[2],
            sd,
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
            klevs,
            ncol,
            tile,
            leocsa,
            levgen,
            leurban,
            tc.as_ref(),
            mc.as_ref(),
            ls.as_ref(),
        )
    })
    .map_err(error_to_py)?;

    box_dict(
        py,
        vec![
            ("qs", batch.qs),
            ("dqs_dt", batch.dqs_dt),
            ("qsam", batch.qsam),
            ("cpts", batch.cpts),
            ("wetb", batch.wetb),
            ("wetl", batch.wetl),
            ("wetlu", batch.wetlu),
            ("weth", batch.weth),
            ("weths", batch.weths),
        ],
        &col_shape,
    )
}

#[pyfunction]
#[pyo3(signature = (
    wsa_m1m, tsa_m1m, t_lev, q_lev, p_surf, tsk_m1m, srfd, raq, plail, plaih,
    frti_7, frti_8, frti_9, ktvl, ktvh, ksoty,
    *,
    soil_depths=None,
    rvcovl=None,
    rvcovh=None,
    rvhstrl=None,
    rvhstrh=None,
    rvrsminl=None,
    rvrsminh=None,
    rvrsminb=None,
    wetb_in=None,
    wetl_in=None,
    wetlu_in=None,
    weth_in=None,
    weths_in=None,
    tile=4,
    leocsa=false,
    levgen=true,
    leurban=true,
    land_constants=None,
    moist_constants=None,
    constants=None
))]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn physics_diagnose_surface_canopy_resistance<'py>(
    py: Python<'py>,
    wsa_m1m: &Bound<'py, PyAny>,
    tsa_m1m: &Bound<'py, PyAny>,
    t_lev: &Bound<'py, PyAny>,
    q_lev: &Bound<'py, PyAny>,
    p_surf: &Bound<'py, PyAny>,
    tsk_m1m: &Bound<'py, PyAny>,
    srfd: &Bound<'py, PyAny>,
    raq: &Bound<'py, PyAny>,
    plail: &Bound<'py, PyAny>,
    plaih: &Bound<'py, PyAny>,
    frti_7: &Bound<'py, PyAny>,
    frti_8: &Bound<'py, PyAny>,
    frti_9: &Bound<'py, PyAny>,
    ktvl: &Bound<'py, PyAny>,
    ktvh: &Bound<'py, PyAny>,
    ksoty: &Bound<'py, PyAny>,
    soil_depths: Option<&Bound<'py, PyAny>>,
    rvcovl: Option<&Bound<'py, PyAny>>,
    rvcovh: Option<&Bound<'py, PyAny>>,
    rvhstrl: Option<&Bound<'py, PyAny>>,
    rvhstrh: Option<&Bound<'py, PyAny>>,
    rvrsminl: Option<&Bound<'py, PyAny>>,
    rvrsminh: Option<&Bound<'py, PyAny>>,
    rvrsminb: Option<&Bound<'py, PyAny>>,
    wetb_in: Option<&Bound<'py, PyAny>>,
    wetl_in: Option<&Bound<'py, PyAny>>,
    wetlu_in: Option<&Bound<'py, PyAny>>,
    weth_in: Option<&Bound<'py, PyAny>>,
    weths_in: Option<&Bound<'py, PyAny>>,
    tile: usize,
    leocsa: bool,
    levgen: bool,
    leurban: bool,
    land_constants: Option<&Bound<'py, PyAny>>,
    moist_constants: Option<&Bound<'py, PyAny>>,
    constants: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyDict>> {
    let ls = extract_land_surface_constants(py, land_constants)?;
    let mc = extract_moist_constants(py, moist_constants)?;
    let tc = extract_constants(py, constants)?;
    let use_f32 = all_f32(
        py,
        &[
            wsa_m1m, tsa_m1m, t_lev, q_lev, p_surf, tsk_m1m, srfd, raq, plail, plaih, frti_7,
            frti_8, frti_9,
        ],
        &[
            rvcovl, rvcovh, rvhstrl, rvhstrh, rvrsminl, rvrsminh, rvrsminb, wetb_in, wetl_in,
            wetlu_in, weth_in, weths_in,
        ],
    );
    dispatch_f32_f64!(
        use_f32,
        run_vsurf_typed,
        (
            py,
            wsa_m1m,
            tsa_m1m,
            t_lev,
            q_lev,
            p_surf,
            tsk_m1m,
            srfd,
            raq,
            plail,
            plaih,
            frti_7,
            frti_8,
            frti_9,
            ktvl,
            ktvh,
            ksoty,
            soil_depths,
            rvcovl,
            rvcovh,
            rvhstrl,
            rvhstrh,
            rvrsminl,
            rvrsminh,
            rvrsminb,
            wetb_in,
            wetl_in,
            wetlu_in,
            weth_in,
            weths_in,
            tile,
            leocsa,
            levgen,
            leurban,
            ls,
            mc,
            tc
        )
    )
}

// ---------------------------------------------------------------------------
// 5. VEVAP — Evapotranspiration Efficiency Partitioning
// ---------------------------------------------------------------------------

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn run_vevap_typed<'py, T: FfiFloat>(
    py: Python<'py>,
    wlmx: &Bound<'py, PyAny>,
    t_lev: &Bound<'py, PyAny>,
    q_lev: &Bound<'py, PyAny>,
    p_surf: &Bound<'py, PyAny>,
    tsk_m1m: &Bound<'py, PyAny>,
    tsa_m1m: &Bound<'py, PyAny>,
    qs: &Bound<'py, PyAny>,
    cfq: &Bound<'py, PyAny>,
    wetb: &Bound<'py, PyAny>,
    wetl: &Bound<'py, PyAny>,
    wetlu: &Bound<'py, PyAny>,
    weth: &Bound<'py, PyAny>,
    weths: &Bound<'py, PyAny>,
    tile: usize,
    dt: f64,
    ls: Option<RustLandSurfaceConstants>,
    tc: Option<ThermodynamicConstants>,
) -> PyResult<Bound<'py, PyDict>> {
    let (shape, req) = borrow_req_typed::<T>(
        py,
        &[
            ("wlmx", wlmx),
            ("t_lev", t_lev),
            ("q_lev", q_lev),
            ("p_surf", p_surf),
            ("tsk_m1m", tsk_m1m),
            ("tsa_m1m", tsa_m1m),
            ("qs", qs),
            ("cfq", cfq),
            ("wetb", wetb),
            ("wetl", wetl),
            ("wetlu", wetlu),
            ("weth", weth),
            ("weths", weths),
        ],
    )?;
    let s = slices_of(&req);
    let batch = detach_scoped(py, || {
        diagnose_surface_evap_partition_batch_with_constants(
            s[0],
            s[1],
            s[2],
            s[3],
            s[4],
            s[5],
            s[6],
            s[7],
            s[8],
            s[9],
            s[10],
            s[11],
            s[12],
            tile,
            dt,
            tc.as_ref(),
            ls.as_ref(),
        )
    })
    .map_err(error_to_py)?;
    box_dict(
        py,
        vec![
            ("cpts", batch.cpts),
            ("csat", batch.csat),
            ("cair", batch.cair),
            ("cptsu", batch.cptsu),
            ("csatu", batch.csatu),
            ("cairu", batch.cairu),
            ("csnw", batch.csnw),
        ],
        &shape,
    )
}

#[pyfunction]
#[pyo3(signature = (
    wlmx, t_lev, q_lev, p_surf, tsk_m1m, tsa_m1m, qs, cfq, wetb, wetl, wetlu, weth, weths,
    *,
    tile=4,
    dt=900.0,
    land_constants=None,
    constants=None
))]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn physics_diagnose_surface_evap_partition<'py>(
    py: Python<'py>,
    wlmx: &Bound<'py, PyAny>,
    t_lev: &Bound<'py, PyAny>,
    q_lev: &Bound<'py, PyAny>,
    p_surf: &Bound<'py, PyAny>,
    tsk_m1m: &Bound<'py, PyAny>,
    tsa_m1m: &Bound<'py, PyAny>,
    qs: &Bound<'py, PyAny>,
    cfq: &Bound<'py, PyAny>,
    wetb: &Bound<'py, PyAny>,
    wetl: &Bound<'py, PyAny>,
    wetlu: &Bound<'py, PyAny>,
    weth: &Bound<'py, PyAny>,
    weths: &Bound<'py, PyAny>,
    tile: usize,
    dt: f64,
    land_constants: Option<&Bound<'py, PyAny>>,
    constants: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyDict>> {
    let ls = extract_land_surface_constants(py, land_constants)?;
    let tc = extract_constants(py, constants)?;
    let use_f32 = all_f32(
        py,
        &[
            wlmx, t_lev, q_lev, p_surf, tsk_m1m, tsa_m1m, qs, cfq, wetb, wetl, wetlu, weth, weths,
        ],
        &[],
    );
    dispatch_f32_f64!(
        use_f32,
        run_vevap_typed,
        (
            py, wlmx, t_lev, q_lev, p_surf, tsk_m1m, tsa_m1m, qs, cfq, wetb, wetl, wetlu, weth,
            weths, tile, dt, ls, tc
        )
    )
}

// ---------------------------------------------------------------------------
// 6. CANALB — Urban Canyon Albedo
// ---------------------------------------------------------------------------

#[inline(never)]
fn run_canalb_typed<'py, T: FfiFloat>(
    py: Python<'py>,
    mu0: &Bound<'py, PyAny>,
    wall_albedo: Option<&Bound<'py, PyAny>>,
    road_albedo: Option<&Bound<'py, PyAny>>,
    canyon_hwr: Option<&Bound<'py, PyAny>>,
    ls: Option<RustLandSurfaceConstants>,
) -> PyResult<Bound<'py, PyAny>> {
    let (shape, req) = borrow_req_typed::<T>(py, &[("mu0", mu0)])?;
    let opt = borrow_opt_typed::<T>(
        py,
        &[
            ("wall_albedo", wall_albedo),
            ("road_albedo", road_albedo),
            ("canyon_hwr", canyon_hwr),
        ],
        &shape,
    )?;
    let mu0_s = req[0].as_slice();
    let o = opt_slices_of(&opt);
    let out = detach_scoped(py, || {
        diagnose_urban_canyon_albedo_batch_with_constants(mu0_s, o[0], o[1], o[2], ls.as_ref())
    })
    .map_err(error_to_py)?;
    into_pyarray_dyn(py, out, &shape)
}

#[pyfunction]
#[pyo3(signature = (
    mu0,
    *,
    wall_albedo=None,
    road_albedo=None,
    canyon_hwr=None,
    land_constants=None
))]
#[inline(never)]
fn physics_diagnose_urban_canyon_albedo<'py>(
    py: Python<'py>,
    mu0: &Bound<'py, PyAny>,
    wall_albedo: Option<&Bound<'py, PyAny>>,
    road_albedo: Option<&Bound<'py, PyAny>>,
    canyon_hwr: Option<&Bound<'py, PyAny>>,
    land_constants: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyAny>> {
    let ls = extract_land_surface_constants(py, land_constants)?;
    let use_f32 = all_f32(py, &[mu0], &[wall_albedo, road_albedo, canyon_hwr]);
    dispatch_f32_f64!(
        use_f32,
        run_canalb_typed,
        (py, mu0, wall_albedo, road_albedo, canyon_hwr, ls)
    )
}

// ---------------------------------------------------------------------------
// 7. SPPGUST — 10 m Wind Gust
// ---------------------------------------------------------------------------

#[inline(never)]
fn run_sppgust_typed<'py, T: FfiFloat>(
    py: Python<'py>,
    z0m: &Bound<'py, PyAny>,
    buom: &Bound<'py, PyAny>,
    ustar: &Bound<'py, PyAny>,
    u10m: &Bound<'py, PyAny>,
    v10m: &Bound<'py, PyAny>,
    ls: Option<RustLandSurfaceConstants>,
) -> PyResult<Bound<'py, PyAny>> {
    let (shape, req) = borrow_req_typed::<T>(
        py,
        &[
            ("z0m", z0m),
            ("buom", buom),
            ("ustar", ustar),
            ("u10m", u10m),
            ("v10m", v10m),
        ],
    )?;
    let s = slices_of(&req);
    let out = detach_scoped(py, || {
        diagnose_surface_gust_batch_with_constants(s[0], s[1], s[2], s[3], s[4], ls.as_ref())
    })
    .map_err(error_to_py)?;
    into_pyarray_dyn(py, out, &shape)
}

#[pyfunction]
#[pyo3(signature = (z0m, buom, ustar, u10m, v10m, *, land_constants=None))]
#[inline(never)]
fn physics_diagnose_surface_gust<'py>(
    py: Python<'py>,
    z0m: &Bound<'py, PyAny>,
    buom: &Bound<'py, PyAny>,
    ustar: &Bound<'py, PyAny>,
    u10m: &Bound<'py, PyAny>,
    v10m: &Bound<'py, PyAny>,
    land_constants: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyAny>> {
    let ls = extract_land_surface_constants(py, land_constants)?;
    let use_f32 = all_f32(py, &[z0m, buom, ustar, u10m, v10m], &[]);
    dispatch_f32_f64!(
        use_f32,
        run_sppgust_typed,
        (py, z0m, buom, ustar, u10m, v10m, ls)
    )
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<LandSurfaceConstants>()?;
    m.add_function(wrap_pyfunction!(
        physics_diagnose_surface_kinematic_fluxes,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(physics_diagnose_skin_conductivity, m)?)?;
    m.add_function(wrap_pyfunction!(
        physics_diagnose_surface_energy_balance,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        physics_diagnose_surface_canopy_resistance,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        physics_diagnose_surface_evap_partition,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(physics_diagnose_urban_canyon_albedo, m)?)?;
    m.add_function(wrap_pyfunction!(physics_diagnose_surface_gust, m)?)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use fullpos_physics::land_surface::{
        diagnose_surface_gust_point, DEFAULT_KAPPA, DEFAULT_PBL_HEIGHT_M, DEFAULT_RUGN,
    };
    use fullpos_vertical::weather::wind_gust_turbulent_term;

    #[test]
    fn sppgust_matches_vertical_weather_turbulent_gust_term() {
        let cases = [
            (0.05, -0.004, 0.45, 7.5, -3.2),
            (0.01, 0.0, 0.25, 0.0, 5.0),
            (0.10, 0.002, 0.30, 4.0, 3.0),
            (0.02, 0.015, 0.20, -6.0, 8.0),
        ];
        for &(z0m, buom, ustar, u10m, v10m) in &cases {
            let g_land = diagnose_surface_gust_point(z0m, buom, ustar, u10m, v10m).unwrap();
            let spd10 = u10m.hypot(v10m);
            let zeta = -DEFAULT_KAPPA * DEFAULT_PBL_HEIGHT_M * buom / (ustar * ustar * ustar);
            let g_vert = wind_gust_turbulent_term(spd10, ustar, zeta, DEFAULT_RUGN);
            assert!(
                (g_land - g_vert).abs() <= 1e-15,
                "mismatch for ({z0m}, {buom}, {ustar}): land={g_land} vert={g_vert}"
            );
        }
    }
}
