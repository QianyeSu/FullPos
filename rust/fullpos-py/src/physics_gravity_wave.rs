//! PyO3 bindings for Pure-Rust ECMWF OpenIFS CY49R1 subgrid-scale orographic (SSO)
//! and spectral non-orographic gravity wave drag (`SUGWD`, `SUGWWMS`, `GWSETUP`,
//! `GWPROFIL`, `GWDRAG`, `GWDRAG_WMS`, `GWDRAG_WMSS`).

use std::collections::HashSet;

use fullpos_core::ThermodynamicConstants;
use fullpos_physics::gravity_wave::orographic::{
    diagnose_sso_drag_batch_with_constants, diagnose_sso_profile_batch_with_constants,
    diagnose_sso_setup_batch_with_constants,
};
use fullpos_physics::gravity_wave::spectral::{
    diagnose_spectral_gwd_batch_with_constants,
    diagnose_spectral_gwd_simplified_batch_with_constants,
};
use fullpos_physics::gravity_wave::{
    compute_gwd_levels_from_pressure, GravityWaveConfig as RustGravityWaveConfig,
    GravityWaveConstants as RustGravityWaveConstants, GwdLevels as RustGwdLevels,
};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyDict, PyMapping, PyTuple};

use crate::constants::extract_constants;
use crate::ffi::{
    borrow_1d, dispatch_f32_f64, extract_mapping_items, extract_opt_1d_f64, extract_opt_f64,
    extract_opt_u64, type_name_str, unknown_key_err, value_err, FfiFloat,
};
use crate::{detach_scoped, error_to_py};

use super::physics_convection::{borrow_req_elem, parse_idx_arg, set_arrays};
use super::{
    all_f32, borrow_2d_cols, borrow_opt_typed, box_dict, extract_opt_bool, opt_slices_of, slices_of,
};

fn extract_opt_i32_gw(obj: Option<&Bound<'_, PyAny>>, field: &str) -> PyResult<Option<i32>> {
    let Some(val) = obj.filter(|v| !v.is_none()) else {
        return Ok(None);
    };
    if val.is_instance_of::<PyBool>() {
        return Err(PyTypeError::new_err(format!(
            "{field} must be an int, got bool"
        )));
    }
    let v: i64 = val.extract().map_err(|_| {
        PyTypeError::new_err(format!(
            "{field} must be an int, got {}",
            type_name_str(val)
        ))
    })?;
    i32::try_from(v)
        .map(Some)
        .map_err(|_| PyValueError::new_err(format!("{field} value {v} out of i32 range")))
}

fn extract_opt_usize_gw(obj: Option<&Bound<'_, PyAny>>, field: &str) -> PyResult<Option<usize>> {
    let Some(val) = obj.filter(|v| !v.is_none()) else {
        return Ok(None);
    };
    let u = extract_opt_u64(Some(val), field)?
        .ok_or_else(|| PyTypeError::new_err(format!("{field} must be a non-negative integer")))?;
    usize::try_from(u)
        .map(Some)
        .map_err(|_| PyValueError::new_err(format!("{field} exceeds usize::MAX")))
}

const GWD_ALL_FIELDS: &[&str] = &[
    "gkdrag",
    "gkwake",
    "grcrit",
    "gfrcrit",
    "gvsec",
    "gssec",
    "gtsec",
    "grfplm",
    "gtenlim",
    "sso_active_hstd_min_m",
    "breaking_nu_crit",
    "sugwd_zpr_pa",
    "sugwd_zsigt",
    "sugwd_zplim_high_res_pa",
    "sugwd_zplim_low_res_pa",
    "zcimax",
    "zcimin_operational",
    "zcimin_simplified",
    "zgam",
    "zdxa",
    "zdxb",
    "rlpdrag",
    "gfluxlaun",
    "gfluxlaun2",
    "gfluxlaun3",
    "gcstar",
    "gmstar_l1",
    "gmstar_l2",
    "gmstar_l3",
    "gptwo",
    "gtphygwwms",
    "ggaussa",
    "ggaussb1",
    "ggaussb2",
    "ggaussb3",
    "gcoeff",
    "zlaunchp1",
    "zlaunchp2",
    "zlaunchp3",
    "rplrg",
    "ndiff_strato",
    "nlaunchlev",
    "nslope",
    "ngauss",
    "lrdiff_strato",
    "ldiag_strato",
    "lphylin",
    "lozpr",
    "lgacalc",
    "lgsatl",
    "lgindl",
];

fn gwd_f64_mut<'a>(
    c: &'a mut RustGravityWaveConstants,
    key: &str,
) -> Option<(&'static str, &'a mut f64)> {
    match key {
        "gkdrag" => Some(("gkdrag", &mut c.gkdrag)),
        "gkwake" => Some(("gkwake", &mut c.gkwake)),
        "grcrit" => Some(("grcrit", &mut c.grcrit)),
        "gfrcrit" => Some(("gfrcrit", &mut c.gfrcrit)),
        "gvsec" => Some(("gvsec", &mut c.gvsec)),
        "gssec" => Some(("gssec", &mut c.gssec)),
        "gtsec" => Some(("gtsec", &mut c.gtsec)),
        "grfplm" => Some(("grfplm", &mut c.grfplm)),
        "gtenlim" => Some(("gtenlim", &mut c.gtenlim)),
        "sso_active_hstd_min_m" => Some(("sso_active_hstd_min_m", &mut c.sso_active_hstd_min_m)),
        "breaking_nu_crit" => Some(("breaking_nu_crit", &mut c.breaking_nu_crit)),
        "sugwd_zpr_pa" => Some(("sugwd_zpr_pa", &mut c.sugwd_zpr_pa)),
        "sugwd_zsigt" => Some(("sugwd_zsigt", &mut c.sugwd_zsigt)),
        "sugwd_zplim_high_res_pa" => {
            Some(("sugwd_zplim_high_res_pa", &mut c.sugwd_zplim_high_res_pa))
        }
        "sugwd_zplim_low_res_pa" => Some(("sugwd_zplim_low_res_pa", &mut c.sugwd_zplim_low_res_pa)),
        "zcimax" => Some(("zcimax", &mut c.zcimax)),
        "zcimin_operational" => Some(("zcimin_operational", &mut c.zcimin_operational)),
        "zcimin_simplified" => Some(("zcimin_simplified", &mut c.zcimin_simplified)),
        "zgam" => Some(("zgam", &mut c.zgam)),
        "zdxa" => Some(("zdxa", &mut c.zdxa)),
        "zdxb" => Some(("zdxb", &mut c.zdxb)),
        "rlpdrag" => Some(("rlpdrag", &mut c.rlpdrag)),
        "gfluxlaun" => Some(("gfluxlaun", &mut c.gfluxlaun)),
        "gfluxlaun2" => Some(("gfluxlaun2", &mut c.gfluxlaun2)),
        "gfluxlaun3" => Some(("gfluxlaun3", &mut c.gfluxlaun3)),
        "gcstar" => Some(("gcstar", &mut c.gcstar)),
        "gmstar_l1" => Some(("gmstar_l1", &mut c.gmstar_l1)),
        "gmstar_l2" => Some(("gmstar_l2", &mut c.gmstar_l2)),
        "gmstar_l3" => Some(("gmstar_l3", &mut c.gmstar_l3)),
        "gptwo" => Some(("gptwo", &mut c.gptwo)),
        "gtphygwwms" => Some(("gtphygwwms", &mut c.gtphygwwms)),
        "ggaussa" => Some(("ggaussa", &mut c.ggaussa)),
        "ggaussb1" => Some(("ggaussb1", &mut c.ggaussb1)),
        "ggaussb2" => Some(("ggaussb2", &mut c.ggaussb2)),
        "ggaussb3" => Some(("ggaussb3", &mut c.ggaussb3)),
        "gcoeff" => Some(("gcoeff", &mut c.gcoeff)),
        "zlaunchp1" => Some(("zlaunchp1", &mut c.zlaunchp1)),
        "zlaunchp2" => Some(("zlaunchp2", &mut c.zlaunchp2)),
        "zlaunchp3" => Some(("zlaunchp3", &mut c.zlaunchp3)),
        "rplrg" => Some(("rplrg", &mut c.rplrg)),
        _ => None,
    }
}

fn gwd_usize_mut<'a>(
    c: &'a mut RustGravityWaveConstants,
    key: &str,
) -> Option<(&'static str, &'a mut usize)> {
    match key {
        "ndiff_strato" => Some(("ndiff_strato", &mut c.ndiff_strato)),
        "nlaunchlev" => Some(("nlaunchlev", &mut c.nlaunchlev)),
        _ => None,
    }
}

fn gwd_i32_mut<'a>(
    c: &'a mut RustGravityWaveConstants,
    key: &str,
) -> Option<(&'static str, &'a mut i32)> {
    match key {
        "nslope" => Some(("nslope", &mut c.nslope)),
        "ngauss" => Some(("ngauss", &mut c.ngauss)),
        _ => None,
    }
}

fn gwd_bool_mut<'a>(
    c: &'a mut RustGravityWaveConstants,
    key: &str,
) -> Option<(&'static str, &'a mut bool)> {
    match key {
        "lrdiff_strato" => Some(("lrdiff_strato", &mut c.lrdiff_strato)),
        "ldiag_strato" => Some(("ldiag_strato", &mut c.ldiag_strato)),
        "lphylin" => Some(("lphylin", &mut c.lphylin)),
        "lozpr" => Some(("lozpr", &mut c.lozpr)),
        "lgacalc" => Some(("lgacalc", &mut c.lgacalc)),
        "lgsatl" => Some(("lgsatl", &mut c.lgsatl)),
        "lgindl" => Some(("lgindl", &mut c.lgindl)),
        _ => None,
    }
}

fn gwd_fields_to_dict<'py>(
    py: Python<'py>,
    c: &RustGravityWaveConstants,
    only_overrides: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let mut copy_c = *c;
    let mut def = RustGravityWaveConstants::default();
    let d = PyDict::new(py);
    for &key in GWD_ALL_FIELDS {
        if let Some((_, slot)) = gwd_f64_mut(&mut copy_c, key) {
            let (_, dslot) = gwd_f64_mut(&mut def, key).expect("known f64 field");
            if !only_overrides || *slot != *dslot {
                d.set_item(key, *slot)?;
            }
        } else if let Some((_, slot)) = gwd_usize_mut(&mut copy_c, key) {
            let (_, dslot) = gwd_usize_mut(&mut def, key).expect("known usize field");
            if !only_overrides || *slot != *dslot {
                d.set_item(key, *slot)?;
            }
        } else if let Some((_, slot)) = gwd_i32_mut(&mut copy_c, key) {
            let (_, dslot) = gwd_i32_mut(&mut def, key).expect("known i32 field");
            if !only_overrides || *slot != *dslot {
                d.set_item(key, *slot)?;
            }
        } else if let Some((_, slot)) = gwd_bool_mut(&mut copy_c, key) {
            let (_, dslot) = gwd_bool_mut(&mut def, key).expect("known bool field");
            if !only_overrides || *slot != *dslot {
                d.set_item(key, *slot)?;
            }
        }
    }
    Ok(d)
}

fn set_gwd_field(
    inner: &mut RustGravityWaveConstants,
    key: &str,
    val: Option<&Bound<'_, PyAny>>,
) -> PyResult<&'static str> {
    if let Some((canon, slot)) = gwd_f64_mut(inner, key) {
        if let Some(parsed) = extract_opt_f64(val, canon)? {
            *slot = parsed;
        }
        return Ok(canon);
    }
    if let Some((canon, slot)) = gwd_usize_mut(inner, key) {
        if let Some(parsed) = extract_opt_usize_gw(val, canon)? {
            *slot = parsed;
        }
        return Ok(canon);
    }
    if let Some((canon, slot)) = gwd_i32_mut(inner, key) {
        if let Some(parsed) = extract_opt_i32_gw(val, canon)? {
            *slot = parsed;
        }
        return Ok(canon);
    }
    if let Some((canon, slot)) = gwd_bool_mut(inner, key) {
        if let Some(parsed) = extract_opt_bool(val, canon)? {
            *slot = parsed;
        }
        return Ok(canon);
    }
    Err(unknown_key_err("GravityWaveConstants", key, GWD_ALL_FIELDS))
}

fn parse_gwd_constants_mapping(
    py: Python<'_>,
    mapping: &Bound<'_, PyAny>,
) -> PyResult<RustGravityWaveConstants> {
    let items = extract_mapping_items(py, mapping, "GravityWaveConstants")?;
    let mut seen: HashSet<&'static str> = HashSet::with_capacity(GWD_ALL_FIELDS.len());
    let mut inner = RustGravityWaveConstants::default();
    for (k, v) in items {
        let canon = set_gwd_field(&mut inner, &k, Some(&v))?;
        if !seen.insert(canon) {
            return Err(PyValueError::new_err(format!(
                "duplicate GravityWaveConstants field {k:?}"
            )));
        }
    }
    inner.validate().map_err(error_to_py)?;
    Ok(inner)
}

fn apply_gwd_kwargs(
    mut inner: RustGravityWaveConstants,
    pairs: &[(&str, Option<&Bound<'_, PyAny>>)],
) -> PyResult<PyGravityWaveConstants> {
    for &(name, opt) in pairs {
        if opt.is_some() {
            set_gwd_field(&mut inner, name, opt)?;
        }
    }
    inner.validate().map_err(error_to_py)?;
    Ok(PyGravityWaveConstants { inner })
}

/// Immutable, validated OpenIFS CY49R1 SSO (`YOEGWD`) and spectral (`YOEGWWMS`) GWD constants.
#[pyclass(name = "GravityWaveConstants", frozen, module = "fullpos._fullpos_rs")]
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct PyGravityWaveConstants {
    pub(crate) inner: RustGravityWaveConstants,
}

macro_rules! impl_gwd_getters {
    (
        f64s: [$($f:ident),+ $(,)?],
        usizes: [$($u:ident),+ $(,)?],
        i32s: [$($i:ident),+ $(,)?],
        bools: [$($b:ident),+ $(,)?],
        methods => { $($methods:tt)* }
    ) => {
        #[pymethods]
        impl PyGravityWaveConstants {
            $(#[getter] fn $f(&self) -> f64 { self.inner.$f })+
            $(#[getter] fn $u(&self) -> usize { self.inner.$u })+
            $(#[getter] fn $i(&self) -> i32 { self.inner.$i })+
            $(#[getter] fn $b(&self) -> bool { self.inner.$b })+
            $($methods)*
        }
    };
}

impl_gwd_getters!(
    f64s: [
        gkdrag, gkwake, grcrit, gfrcrit, gvsec, gssec, gtsec, grfplm, gtenlim,
        sso_active_hstd_min_m, breaking_nu_crit, sugwd_zpr_pa, sugwd_zsigt,
        sugwd_zplim_high_res_pa, sugwd_zplim_low_res_pa, zcimax, zcimin_operational,
        zcimin_simplified, zgam, zdxa, zdxb, rlpdrag,
        gfluxlaun, gfluxlaun2, gfluxlaun3, gcstar, gmstar_l1, gmstar_l2, gmstar_l3, gptwo,
        gtphygwwms, ggaussa, ggaussb1, ggaussb2, ggaussb3, gcoeff, zlaunchp1, zlaunchp2,
        zlaunchp3, rplrg,
    ],
    usizes: [ndiff_strato, nlaunchlev],
    i32s: [nslope, ngauss],
    bools: [lrdiff_strato, ldiag_strato, lphylin, lozpr, lgacalc, lgsatl, lgindl],
    methods => {
        #[new]
        #[pyo3(signature = (
            *,
            gkdrag=None, gkwake=None, grcrit=None, gfrcrit=None, gvsec=None, gssec=None,
            gtsec=None, grfplm=None, gtenlim=None, sso_active_hstd_min_m=None,
            breaking_nu_crit=None, sugwd_zpr_pa=None, sugwd_zsigt=None,
            sugwd_zplim_high_res_pa=None, sugwd_zplim_low_res_pa=None, zcimax=None,
            zcimin_operational=None, zcimin_simplified=None, zgam=None, zdxa=None, zdxb=None,
            rlpdrag=None, gfluxlaun=None,
            gfluxlaun2=None, gfluxlaun3=None, gcstar=None, gmstar_l1=None, gmstar_l2=None,
            gmstar_l3=None, gptwo=None, gtphygwwms=None, ggaussa=None, ggaussb1=None,
            ggaussb2=None, ggaussb3=None, gcoeff=None, zlaunchp1=None, zlaunchp2=None,
            zlaunchp3=None, rplrg=None, ndiff_strato=None, nlaunchlev=None, nslope=None,
            ngauss=None, lrdiff_strato=None, ldiag_strato=None, lphylin=None, lozpr=None,
            lgacalc=None, lgsatl=None, lgindl=None
        ))]
        #[allow(clippy::too_many_arguments)]
        fn new(
            gkdrag: Option<&Bound<'_, PyAny>>, gkwake: Option<&Bound<'_, PyAny>>,
            grcrit: Option<&Bound<'_, PyAny>>, gfrcrit: Option<&Bound<'_, PyAny>>,
            gvsec: Option<&Bound<'_, PyAny>>, gssec: Option<&Bound<'_, PyAny>>,
            gtsec: Option<&Bound<'_, PyAny>>, grfplm: Option<&Bound<'_, PyAny>>,
            gtenlim: Option<&Bound<'_, PyAny>>,
            sso_active_hstd_min_m: Option<&Bound<'_, PyAny>>,
            breaking_nu_crit: Option<&Bound<'_, PyAny>>,
            sugwd_zpr_pa: Option<&Bound<'_, PyAny>>,
            sugwd_zsigt: Option<&Bound<'_, PyAny>>,
            sugwd_zplim_high_res_pa: Option<&Bound<'_, PyAny>>,
            sugwd_zplim_low_res_pa: Option<&Bound<'_, PyAny>>,
            zcimax: Option<&Bound<'_, PyAny>>,
            zcimin_operational: Option<&Bound<'_, PyAny>>,
            zcimin_simplified: Option<&Bound<'_, PyAny>>,
            zgam: Option<&Bound<'_, PyAny>>,
            zdxa: Option<&Bound<'_, PyAny>>,
            zdxb: Option<&Bound<'_, PyAny>>,
            rlpdrag: Option<&Bound<'_, PyAny>>,
            gfluxlaun: Option<&Bound<'_, PyAny>>, gfluxlaun2: Option<&Bound<'_, PyAny>>,
            gfluxlaun3: Option<&Bound<'_, PyAny>>, gcstar: Option<&Bound<'_, PyAny>>,
            gmstar_l1: Option<&Bound<'_, PyAny>>, gmstar_l2: Option<&Bound<'_, PyAny>>,
            gmstar_l3: Option<&Bound<'_, PyAny>>, gptwo: Option<&Bound<'_, PyAny>>,
            gtphygwwms: Option<&Bound<'_, PyAny>>, ggaussa: Option<&Bound<'_, PyAny>>,
            ggaussb1: Option<&Bound<'_, PyAny>>, ggaussb2: Option<&Bound<'_, PyAny>>,
            ggaussb3: Option<&Bound<'_, PyAny>>, gcoeff: Option<&Bound<'_, PyAny>>,
            zlaunchp1: Option<&Bound<'_, PyAny>>, zlaunchp2: Option<&Bound<'_, PyAny>>,
            zlaunchp3: Option<&Bound<'_, PyAny>>, rplrg: Option<&Bound<'_, PyAny>>,
            ndiff_strato: Option<&Bound<'_, PyAny>>, nlaunchlev: Option<&Bound<'_, PyAny>>,
            nslope: Option<&Bound<'_, PyAny>>, ngauss: Option<&Bound<'_, PyAny>>,
            lrdiff_strato: Option<&Bound<'_, PyAny>>, ldiag_strato: Option<&Bound<'_, PyAny>>,
            lphylin: Option<&Bound<'_, PyAny>>, lozpr: Option<&Bound<'_, PyAny>>,
            lgacalc: Option<&Bound<'_, PyAny>>, lgsatl: Option<&Bound<'_, PyAny>>,
            lgindl: Option<&Bound<'_, PyAny>>,
        ) -> PyResult<Self> {
            apply_gwd_kwargs(
                RustGravityWaveConstants::default(),
                &[
                    ("gkdrag", gkdrag), ("gkwake", gkwake), ("grcrit", grcrit),
                    ("gfrcrit", gfrcrit), ("gvsec", gvsec), ("gssec", gssec),
                    ("gtsec", gtsec), ("grfplm", grfplm), ("gtenlim", gtenlim),
                    ("sso_active_hstd_min_m", sso_active_hstd_min_m),
                    ("breaking_nu_crit", breaking_nu_crit),
                    ("sugwd_zpr_pa", sugwd_zpr_pa),
                    ("sugwd_zsigt", sugwd_zsigt),
                    ("sugwd_zplim_high_res_pa", sugwd_zplim_high_res_pa),
                    ("sugwd_zplim_low_res_pa", sugwd_zplim_low_res_pa),
                    ("zcimax", zcimax),
                    ("zcimin_operational", zcimin_operational),
                    ("zcimin_simplified", zcimin_simplified),
                    ("zgam", zgam),
                    ("zdxa", zdxa),
                    ("zdxb", zdxb),
                    ("rlpdrag", rlpdrag), ("gfluxlaun", gfluxlaun), ("gfluxlaun2", gfluxlaun2),
                    ("gfluxlaun3", gfluxlaun3), ("gcstar", gcstar), ("gmstar_l1", gmstar_l1),
                    ("gmstar_l2", gmstar_l2), ("gmstar_l3", gmstar_l3), ("gptwo", gptwo),
                    ("gtphygwwms", gtphygwwms), ("ggaussa", ggaussa), ("ggaussb1", ggaussb1),
                    ("ggaussb2", ggaussb2), ("ggaussb3", ggaussb3), ("gcoeff", gcoeff),
                    ("zlaunchp1", zlaunchp1), ("zlaunchp2", zlaunchp2), ("zlaunchp3", zlaunchp3),
                    ("rplrg", rplrg), ("ndiff_strato", ndiff_strato), ("nlaunchlev", nlaunchlev),
                    ("nslope", nslope), ("ngauss", ngauss), ("lrdiff_strato", lrdiff_strato),
                    ("ldiag_strato", ldiag_strato), ("lphylin", lphylin), ("lozpr", lozpr),
                    ("lgacalc", lgacalc), ("lgsatl", lgsatl), ("lgindl", lgindl),
                ],
            )
        }

        #[classmethod]
        fn from_mapping(
            cls: &Bound<'_, pyo3::types::PyType>,
            mapping: &Bound<'_, PyAny>,
        ) -> PyResult<Self> {
            Ok(Self {
                inner: parse_gwd_constants_mapping(cls.py(), mapping)?,
            })
        }

        #[getter]
        fn is_default(&self) -> bool {
            self.inner.is_default()
        }

        fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
            gwd_fields_to_dict(py, &self.inner, false)
        }

        fn overrides<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
            gwd_fields_to_dict(py, &self.inner, true)
        }

        #[pyo3(signature = (
            *,
            gkdrag=None, gkwake=None, grcrit=None, gfrcrit=None, gvsec=None, gssec=None,
            gtsec=None, grfplm=None, gtenlim=None, sso_active_hstd_min_m=None,
            breaking_nu_crit=None, sugwd_zpr_pa=None, sugwd_zsigt=None,
            sugwd_zplim_high_res_pa=None, sugwd_zplim_low_res_pa=None, zcimax=None,
            zcimin_operational=None, zcimin_simplified=None, zgam=None, zdxa=None, zdxb=None,
            rlpdrag=None, gfluxlaun=None,
            gfluxlaun2=None, gfluxlaun3=None, gcstar=None, gmstar_l1=None, gmstar_l2=None,
            gmstar_l3=None, gptwo=None, gtphygwwms=None, ggaussa=None, ggaussb1=None,
            ggaussb2=None, ggaussb3=None, gcoeff=None, zlaunchp1=None, zlaunchp2=None,
            zlaunchp3=None, rplrg=None, ndiff_strato=None, nlaunchlev=None, nslope=None,
            ngauss=None, lrdiff_strato=None, ldiag_strato=None, lphylin=None, lozpr=None,
            lgacalc=None, lgsatl=None, lgindl=None
        ))]
        #[allow(clippy::too_many_arguments)]
        fn replace(
            &self,
            gkdrag: Option<&Bound<'_, PyAny>>, gkwake: Option<&Bound<'_, PyAny>>,
            grcrit: Option<&Bound<'_, PyAny>>, gfrcrit: Option<&Bound<'_, PyAny>>,
            gvsec: Option<&Bound<'_, PyAny>>, gssec: Option<&Bound<'_, PyAny>>,
            gtsec: Option<&Bound<'_, PyAny>>, grfplm: Option<&Bound<'_, PyAny>>,
            gtenlim: Option<&Bound<'_, PyAny>>,
            sso_active_hstd_min_m: Option<&Bound<'_, PyAny>>,
            breaking_nu_crit: Option<&Bound<'_, PyAny>>,
            sugwd_zpr_pa: Option<&Bound<'_, PyAny>>,
            sugwd_zsigt: Option<&Bound<'_, PyAny>>,
            sugwd_zplim_high_res_pa: Option<&Bound<'_, PyAny>>,
            sugwd_zplim_low_res_pa: Option<&Bound<'_, PyAny>>,
            zcimax: Option<&Bound<'_, PyAny>>,
            zcimin_operational: Option<&Bound<'_, PyAny>>,
            zcimin_simplified: Option<&Bound<'_, PyAny>>,
            zgam: Option<&Bound<'_, PyAny>>,
            zdxa: Option<&Bound<'_, PyAny>>,
            zdxb: Option<&Bound<'_, PyAny>>,
            rlpdrag: Option<&Bound<'_, PyAny>>,
            gfluxlaun: Option<&Bound<'_, PyAny>>, gfluxlaun2: Option<&Bound<'_, PyAny>>,
            gfluxlaun3: Option<&Bound<'_, PyAny>>, gcstar: Option<&Bound<'_, PyAny>>,
            gmstar_l1: Option<&Bound<'_, PyAny>>, gmstar_l2: Option<&Bound<'_, PyAny>>,
            gmstar_l3: Option<&Bound<'_, PyAny>>, gptwo: Option<&Bound<'_, PyAny>>,
            gtphygwwms: Option<&Bound<'_, PyAny>>, ggaussa: Option<&Bound<'_, PyAny>>,
            ggaussb1: Option<&Bound<'_, PyAny>>, ggaussb2: Option<&Bound<'_, PyAny>>,
            ggaussb3: Option<&Bound<'_, PyAny>>, gcoeff: Option<&Bound<'_, PyAny>>,
            zlaunchp1: Option<&Bound<'_, PyAny>>, zlaunchp2: Option<&Bound<'_, PyAny>>,
            zlaunchp3: Option<&Bound<'_, PyAny>>, rplrg: Option<&Bound<'_, PyAny>>,
            ndiff_strato: Option<&Bound<'_, PyAny>>, nlaunchlev: Option<&Bound<'_, PyAny>>,
            nslope: Option<&Bound<'_, PyAny>>, ngauss: Option<&Bound<'_, PyAny>>,
            lrdiff_strato: Option<&Bound<'_, PyAny>>, ldiag_strato: Option<&Bound<'_, PyAny>>,
            lphylin: Option<&Bound<'_, PyAny>>, lozpr: Option<&Bound<'_, PyAny>>,
            lgacalc: Option<&Bound<'_, PyAny>>, lgsatl: Option<&Bound<'_, PyAny>>,
            lgindl: Option<&Bound<'_, PyAny>>,
        ) -> PyResult<Self> {
            apply_gwd_kwargs(
                self.inner,
                &[
                    ("gkdrag", gkdrag), ("gkwake", gkwake), ("grcrit", grcrit),
                    ("gfrcrit", gfrcrit), ("gvsec", gvsec), ("gssec", gssec),
                    ("gtsec", gtsec), ("grfplm", grfplm), ("gtenlim", gtenlim),
                    ("sso_active_hstd_min_m", sso_active_hstd_min_m),
                    ("breaking_nu_crit", breaking_nu_crit),
                    ("sugwd_zpr_pa", sugwd_zpr_pa),
                    ("sugwd_zsigt", sugwd_zsigt),
                    ("sugwd_zplim_high_res_pa", sugwd_zplim_high_res_pa),
                    ("sugwd_zplim_low_res_pa", sugwd_zplim_low_res_pa),
                    ("zcimax", zcimax),
                    ("zcimin_operational", zcimin_operational),
                    ("zcimin_simplified", zcimin_simplified),
                    ("zgam", zgam),
                    ("zdxa", zdxa),
                    ("zdxb", zdxb),
                    ("rlpdrag", rlpdrag), ("gfluxlaun", gfluxlaun), ("gfluxlaun2", gfluxlaun2),
                    ("gfluxlaun3", gfluxlaun3), ("gcstar", gcstar), ("gmstar_l1", gmstar_l1),
                    ("gmstar_l2", gmstar_l2), ("gmstar_l3", gmstar_l3), ("gptwo", gptwo),
                    ("gtphygwwms", gtphygwwms), ("ggaussa", ggaussa), ("ggaussb1", ggaussb1),
                    ("ggaussb2", ggaussb2), ("ggaussb3", ggaussb3), ("gcoeff", gcoeff),
                    ("zlaunchp1", zlaunchp1), ("zlaunchp2", zlaunchp2), ("zlaunchp3", zlaunchp3),
                    ("rplrg", rplrg), ("ndiff_strato", ndiff_strato), ("nlaunchlev", nlaunchlev),
                    ("nslope", nslope), ("ngauss", ngauss), ("lrdiff_strato", lrdiff_strato),
                    ("ldiag_strato", ldiag_strato), ("lphylin", lphylin), ("lozpr", lozpr),
                    ("lgacalc", lgacalc), ("lgsatl", lgsatl), ("lgindl", lgindl),
                ],
            )
        }

        fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
            if self.inner.is_default() {
                return Ok("GravityWaveConstants()".to_string());
            }
            let ov = gwd_fields_to_dict(py, &self.inner, true)?;
            let mut parts = Vec::with_capacity(ov.len());
            for (k, v) in ov.iter() {
                let ks: String = k.extract()?;
                let vs: String = v.repr()?.extract()?;
                parts.push(format!("{ks}={vs}"));
            }
            Ok(format!("GravityWaveConstants({})", parts.join(", ")))
        }

        fn __eq__(&self, other: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
            let py = other.py();
            if let Ok(rhs) = other.extract::<PyRef<'_, Self>>() {
                Ok((self.inner == rhs.inner)
                    .into_pyobject(py)?
                    .to_owned()
                    .into_any()
                    .unbind())
            } else {
                Ok(py.NotImplemented())
            }
        }

        fn __reduce__<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyTuple>> {
            let py = slf.py();
            let from_mapping = slf.get_type().getattr("from_mapping")?;
            let args = PyTuple::new(py, [slf.borrow().to_dict(py)?.into_any()])?;
            PyTuple::new(py, [from_mapping, args.into_any()])
        }
    }
);

/// Diagnostic configuration for subgrid gravity-wave stress and breaking.
#[pyclass(name = "GravityWaveConfig", frozen, module = "fullpos._fullpos_rs")]
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct PyGravityWaveConfig {
    pub(crate) inner: RustGravityWaveConfig,
}

impl PyGravityWaveConfig {
    fn validate_inner(inner: &RustGravityWaveConfig) -> PyResult<()> {
        inner.to_gwd_constants().validate().map_err(error_to_py)
    }
}

fn parse_gwd_config_mapping(
    py: Python<'_>,
    mapping: &Bound<'_, PyAny>,
) -> PyResult<RustGravityWaveConfig> {
    const FIELDS: &[&str] = &["include_non_orographic", "critical_froude"];
    let items = extract_mapping_items(py, mapping, "GravityWaveConfig")?;
    let mut seen: HashSet<&'static str> = HashSet::with_capacity(FIELDS.len());
    let mut inner = RustGravityWaveConfig::default();
    for (k, v) in items {
        match k.as_str() {
            "include_non_orographic" => {
                if !seen.insert("include_non_orographic") {
                    return Err(PyValueError::new_err(format!(
                        "duplicate GravityWaveConfig field {k:?}"
                    )));
                }
                if let Some(b) = extract_opt_bool(Some(&v), "include_non_orographic")? {
                    inner.include_non_orographic = b;
                }
            }
            "critical_froude" => {
                if !seen.insert("critical_froude") {
                    return Err(PyValueError::new_err(format!(
                        "duplicate GravityWaveConfig field {k:?}"
                    )));
                }
                if let Some(f) = extract_opt_f64(Some(&v), "critical_froude")? {
                    inner.critical_froude = f;
                }
            }
            _ => return Err(unknown_key_err("GravityWaveConfig", &k, FIELDS)),
        }
    }
    PyGravityWaveConfig::validate_inner(&inner)?;
    Ok(inner)
}

#[pymethods]
impl PyGravityWaveConfig {
    #[new]
    #[pyo3(signature = (*, include_non_orographic=None, critical_froude=None))]
    fn new(
        include_non_orographic: Option<&Bound<'_, PyAny>>,
        critical_froude: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let mut inner = RustGravityWaveConfig::default();
        if let Some(b) = extract_opt_bool(include_non_orographic, "include_non_orographic")? {
            inner.include_non_orographic = b;
        }
        if let Some(f) = extract_opt_f64(critical_froude, "critical_froude")? {
            inner.critical_froude = f;
        }
        Self::validate_inner(&inner)?;
        Ok(Self { inner })
    }

    #[classmethod]
    fn from_mapping(
        cls: &Bound<'_, pyo3::types::PyType>,
        mapping: &Bound<'_, PyAny>,
    ) -> PyResult<Self> {
        Ok(Self {
            inner: parse_gwd_config_mapping(cls.py(), mapping)?,
        })
    }

    #[getter]
    fn include_non_orographic(&self) -> bool {
        self.inner.include_non_orographic
    }
    #[getter]
    fn critical_froude(&self) -> f64 {
        self.inner.critical_froude
    }
    #[getter]
    fn is_default(&self) -> bool {
        self.inner == RustGravityWaveConfig::default()
    }

    fn to_gwd_constants(&self) -> PyGravityWaveConstants {
        PyGravityWaveConstants {
            inner: self.inner.to_gwd_constants(),
        }
    }

    fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        d.set_item("include_non_orographic", self.inner.include_non_orographic)?;
        d.set_item("critical_froude", self.inner.critical_froude)?;
        Ok(d)
    }

    fn overrides<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let def = RustGravityWaveConfig::default();
        let d = PyDict::new(py);
        if self.inner.include_non_orographic != def.include_non_orographic {
            d.set_item("include_non_orographic", self.inner.include_non_orographic)?;
        }
        if self.inner.critical_froude != def.critical_froude {
            d.set_item("critical_froude", self.inner.critical_froude)?;
        }
        Ok(d)
    }

    #[pyo3(signature = (*, include_non_orographic=None, critical_froude=None))]
    fn replace(
        &self,
        include_non_orographic: Option<&Bound<'_, PyAny>>,
        critical_froude: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let mut inner = self.inner;
        if let Some(b) = extract_opt_bool(include_non_orographic, "include_non_orographic")? {
            inner.include_non_orographic = b;
        }
        if let Some(f) = extract_opt_f64(critical_froude, "critical_froude")? {
            inner.critical_froude = f;
        }
        Self::validate_inner(&inner)?;
        Ok(Self { inner })
    }

    fn __repr__(&self) -> String {
        if self.is_default() {
            return "GravityWaveConfig()".to_string();
        }
        let def = RustGravityWaveConfig::default();
        let mut parts = Vec::new();
        if self.inner.include_non_orographic != def.include_non_orographic {
            parts.push(format!(
                "include_non_orographic={}",
                if self.inner.include_non_orographic {
                    "True"
                } else {
                    "False"
                }
            ));
        }
        if self.inner.critical_froude != def.critical_froude {
            parts.push(format!("critical_froude={:?}", self.inner.critical_froude));
        }
        format!("GravityWaveConfig({})", parts.join(", "))
    }

    fn __eq__(&self, other: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        let py = other.py();
        if let Ok(rhs) = other.extract::<PyRef<'_, Self>>() {
            Ok((self.inner == rhs.inner)
                .into_pyobject(py)?
                .to_owned()
                .into_any()
                .unbind())
        } else {
            Ok(py.NotImplemented())
        }
    }

    fn __reduce__<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyTuple>> {
        let py = slf.py();
        let from_mapping = slf.get_type().getattr("from_mapping")?;
        let args = PyTuple::new(py, [slf.borrow().to_dict(py)?.into_any()])?;
        PyTuple::new(py, [from_mapping, args.into_any()])
    }
}

/// 0-based vertical level indices matching OpenIFS CY49R1 `SUGWD` and `SUGWWMS`.
#[pyclass(name = "GwdLevels", frozen, module = "fullpos._fullpos_rs")]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct PyGwdLevels {
    pub(crate) inner: RustGwdLevels,
}

const GWD_LEVELS_FIELDS: &[&str] = &["nktopg", "ngwdtop", "ngwdlim", "nlaunch", "nlaunchl"];

fn parse_nlaunchl_arg(obj: &Bound<'_, PyAny>) -> PyResult<[usize; 3]> {
    if obj.is_instance_of::<PyMapping>()
        || obj.extract::<&str>().is_ok()
        || obj.extract::<&[u8]>().is_ok()
    {
        return Err(PyTypeError::new_err(
            "nlaunchl must be a 3-element sequence of non-negative integers",
        ));
    }
    let iter = obj.try_iter().map_err(|_| {
        PyTypeError::new_err(format!(
            "nlaunchl must be a 3-element sequence of non-negative integers, got {}",
            type_name_str(obj)
        ))
    })?;
    let mut vals = Vec::with_capacity(4);
    for item in iter {
        vals.push(parse_idx_arg(&item?, "nlaunchl")?);
    }
    if vals.len() != 3 {
        return Err(PyValueError::new_err(format!(
            "nlaunchl must have exactly 3 elements, got {}",
            vals.len()
        )));
    }
    Ok([vals[0], vals[1], vals[2]])
}

fn parse_gwd_levels_mapping(py: Python<'_>, mapping: &Bound<'_, PyAny>) -> PyResult<RustGwdLevels> {
    let items = extract_mapping_items(py, mapping, "GwdLevels")?;
    let mut seen: HashSet<&'static str> = HashSet::with_capacity(GWD_LEVELS_FIELDS.len());
    let mut inner = RustGwdLevels::default();
    let mut has_nlaunch = false;
    let mut has_nlaunchl = false;
    for (k, v) in items {
        let canon = match k.as_str() {
            "nktopg" => {
                inner.nktopg = parse_idx_arg(&v, "nktopg")?;
                "nktopg"
            }
            "ngwdtop" => {
                inner.ngwdtop = parse_idx_arg(&v, "ngwdtop")?;
                "ngwdtop"
            }
            "ngwdlim" => {
                inner.ngwdlim = parse_idx_arg(&v, "ngwdlim")?;
                "ngwdlim"
            }
            "nlaunch" => {
                inner.nlaunch = parse_idx_arg(&v, "nlaunch")?;
                has_nlaunch = true;
                "nlaunch"
            }
            "nlaunchl" => {
                inner.nlaunchl = parse_nlaunchl_arg(&v)?;
                has_nlaunchl = true;
                "nlaunchl"
            }
            _ => return Err(unknown_key_err("GwdLevels", &k, GWD_LEVELS_FIELDS)),
        };
        if !seen.insert(canon) {
            return Err(PyValueError::new_err(format!(
                "duplicate GwdLevels field {k:?}"
            )));
        }
    }
    if has_nlaunchl && !has_nlaunch {
        inner.nlaunch = inner.nlaunchl[0];
    }
    Ok(inner)
}

#[pymethods]
impl PyGwdLevels {
    #[new]
    #[pyo3(signature = (*, nktopg=None, ngwdtop=None, ngwdlim=None, nlaunch=None, nlaunchl=None))]
    fn new(
        nktopg: Option<&Bound<'_, PyAny>>,
        ngwdtop: Option<&Bound<'_, PyAny>>,
        ngwdlim: Option<&Bound<'_, PyAny>>,
        nlaunch: Option<&Bound<'_, PyAny>>,
        nlaunchl: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let nl_arr = nlaunchl
            .filter(|v| !v.is_none())
            .map(parse_nlaunchl_arg)
            .transpose()?;
        let nlaunch_opt = extract_opt_usize_gw(nlaunch, "nlaunch")?;
        let inner = RustGwdLevels {
            nktopg: extract_opt_usize_gw(nktopg, "nktopg")?.unwrap_or(0),
            ngwdtop: extract_opt_usize_gw(ngwdtop, "ngwdtop")?.unwrap_or(0),
            ngwdlim: extract_opt_usize_gw(ngwdlim, "ngwdlim")?.unwrap_or(0),
            nlaunch: nlaunch_opt.unwrap_or_else(|| nl_arr.map_or(0, |a| a[0])),
            nlaunchl: nl_arr.unwrap_or([0, 0, 0]),
        };
        Ok(Self { inner })
    }

    #[classmethod]
    fn from_mapping(
        cls: &Bound<'_, pyo3::types::PyType>,
        mapping: &Bound<'_, PyAny>,
    ) -> PyResult<Self> {
        Ok(Self {
            inner: parse_gwd_levels_mapping(cls.py(), mapping)?,
        })
    }

    #[getter]
    fn nktopg(&self) -> usize {
        self.inner.nktopg
    }
    #[getter]
    fn ngwdtop(&self) -> usize {
        self.inner.ngwdtop
    }
    #[getter]
    fn ngwdlim(&self) -> usize {
        self.inner.ngwdlim
    }
    #[getter]
    fn nlaunch(&self) -> usize {
        self.inner.nlaunch
    }
    #[getter]
    fn nlaunchl(&self) -> (usize, usize, usize) {
        (
            self.inner.nlaunchl[0],
            self.inner.nlaunchl[1],
            self.inner.nlaunchl[2],
        )
    }

    fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        d.set_item("nktopg", self.inner.nktopg)?;
        d.set_item("ngwdtop", self.inner.ngwdtop)?;
        d.set_item("ngwdlim", self.inner.ngwdlim)?;
        d.set_item("nlaunch", self.inner.nlaunch)?;
        d.set_item("nlaunchl", self.nlaunchl())?;
        Ok(d)
    }

    #[pyo3(signature = (*, nktopg=None, ngwdtop=None, ngwdlim=None, nlaunch=None, nlaunchl=None))]
    fn replace(
        &self,
        nktopg: Option<&Bound<'_, PyAny>>,
        ngwdtop: Option<&Bound<'_, PyAny>>,
        ngwdlim: Option<&Bound<'_, PyAny>>,
        nlaunch: Option<&Bound<'_, PyAny>>,
        nlaunchl: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let mut inner = self.inner;
        if let Some(v) = extract_opt_usize_gw(nktopg, "nktopg")? {
            inner.nktopg = v;
        }
        if let Some(v) = extract_opt_usize_gw(ngwdtop, "ngwdtop")? {
            inner.ngwdtop = v;
        }
        if let Some(v) = extract_opt_usize_gw(ngwdlim, "ngwdlim")? {
            inner.ngwdlim = v;
        }
        if let Some(v) = extract_opt_usize_gw(nlaunch, "nlaunch")? {
            inner.nlaunch = v;
        }
        if let Some(v) = nlaunchl.filter(|v| !v.is_none()) {
            inner.nlaunchl = parse_nlaunchl_arg(v)?;
        }
        Ok(Self { inner })
    }

    fn __repr__(&self) -> String {
        format!(
            "GwdLevels(nktopg={}, ngwdtop={}, ngwdlim={}, nlaunch={}, nlaunchl=({}, {}, {}))",
            self.inner.nktopg,
            self.inner.ngwdtop,
            self.inner.ngwdlim,
            self.inner.nlaunch,
            self.inner.nlaunchl[0],
            self.inner.nlaunchl[1],
            self.inner.nlaunchl[2],
        )
    }

    fn __eq__(&self, other: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        let py = other.py();
        if let Ok(rhs) = other.extract::<PyRef<'_, Self>>() {
            Ok((self.inner == rhs.inner)
                .into_pyobject(py)?
                .to_owned()
                .into_any()
                .unbind())
        } else {
            Ok(py.NotImplemented())
        }
    }

    fn __reduce__<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyTuple>> {
        let py = slf.py();
        let from_mapping = slf.get_type().getattr("from_mapping")?;
        let args = PyTuple::new(py, [slf.borrow().to_dict(py)?.into_any()])?;
        PyTuple::new(py, [from_mapping, args.into_any()])
    }
}

fn extract_gwd_constants(
    py: Python<'_>,
    obj: Option<&Bound<'_, PyAny>>,
) -> PyResult<Option<RustGravityWaveConstants>> {
    let Some(val) = obj.filter(|v| !v.is_none()) else {
        return Ok(None);
    };
    if let Ok(cfg) = val.extract::<PyRef<'_, PyGravityWaveConfig>>() {
        let gc = cfg.inner.to_gwd_constants();
        return Ok((!gc.is_default()).then_some(gc));
    }
    if let Ok(bound) = val.extract::<PyRef<'_, PyGravityWaveConstants>>() {
        return Ok((!bound.inner.is_default()).then_some(bound.inner));
    }
    let parsed = parse_gwd_constants_mapping(py, val)?;
    Ok((!parsed.is_default()).then_some(parsed))
}

fn extract_gwd_levels(
    py: Python<'_>,
    obj: Option<&Bound<'_, PyAny>>,
) -> PyResult<Option<RustGwdLevels>> {
    let Some(val) = obj.filter(|v| !v.is_none()) else {
        return Ok(None);
    };
    if let Ok(bound) = val.extract::<PyRef<'_, PyGwdLevels>>() {
        return Ok(Some(bound.inner));
    }
    Ok(Some(parse_gwd_levels_mapping(py, val)?))
}

#[allow(clippy::too_many_arguments)]
fn run_sso_setup_typed<'py, T: FfiFloat>(
    py: Python<'py>,
    t: &Bound<'py, PyAny>,
    u: &Bound<'py, PyAny>,
    v: &Bound<'py, PyAny>,
    p: &Bound<'py, PyAny>,
    p_h: &Bound<'py, PyAny>,
    geom: &Bound<'py, PyAny>,
    phstd: &Bound<'py, PyAny>,
    pgamma: &Bound<'py, PyAny>,
    ptheta: &Bound<'py, PyAny>,
    _psig: Option<&Bound<'py, PyAny>>,
    ld_gwd: Option<&Bound<'py, PyAny>>,
    levels: Option<RustGwdLevels>,
    tc: Option<ThermodynamicConstants>,
    gc: Option<RustGravityWaveConstants>,
) -> PyResult<Bound<'py, PyDict>> {
    let (nlev, ncol, full) = borrow_2d_cols::<T>(
        py,
        &[("t", t), ("u", u), ("v", v), ("p", p), ("geom", geom)],
    )?;
    let half = borrow_req_elem::<T>(py, &[("p_h", p_h)], T::DTYPE_NAME, &[nlev + 1, ncol])?;
    let sfc = borrow_req_elem::<T>(
        py,
        &[("phstd", phstd), ("pgamma", pgamma), ("ptheta", ptheta)],
        T::DTYPE_NAME,
        &[ncol],
    )?;
    let ld_opt = ld_gwd
        .filter(|x| !x.is_none())
        .map(|x| borrow_req_elem::<bool>(py, &[("ld_gwd", x)], "bool", &[ncol]))
        .transpose()?;
    let (fs, hs, ss) = (slices_of(&full), slices_of(&half), slices_of(&sfc));
    let ld_s = ld_opt.as_ref().map(|v| v[0].as_slice());
    let res = detach_scoped(py, || {
        diagnose_sso_setup_batch_with_constants(
            hs[0],
            fs[3],
            fs[1],
            fs[2],
            fs[0],
            fs[4],
            ss[0],
            ss[2],
            ss[1],
            ld_s,
            levels,
            nlev,
            ncol,
            tc.as_ref(),
            gc.as_ref(),
        )
    })
    .map_err(error_to_py)?;

    let d = PyDict::new(py);
    set_arrays(
        py,
        &d,
        vec![
            ("kkcrith", res.kkcrith),
            ("kcrit", res.kcrit),
            ("kkenvh", res.kkenvh),
            ("kknu", res.kknu),
            ("kknu2", res.kknu2),
        ],
        &[ncol],
    )?;
    set_arrays(
        py,
        &d,
        vec![
            ("rho", res.rho),
            ("ri", res.ri),
            ("stab", res.stab),
            ("tau", res.tau),
            ("vph", res.vph),
            ("psi", res.psi),
        ],
        &[nlev + 1, ncol],
    )?;
    set_arrays(py, &d, vec![("zdep", res.zdep)], &[nlev, ncol])?;
    set_arrays(
        py,
        &d,
        vec![
            ("ulow", res.ulow),
            ("vlow", res.vlow),
            ("nu", res.nu),
            ("d1", res.d1),
            ("d2", res.d2),
            ("dmod", res.dmod),
            ("gamma_eff", res.gamma_eff),
        ],
        &[ncol],
    )?;
    Ok(d)
}

#[allow(clippy::too_many_arguments)]
fn run_sso_profile_typed<'py, T: FfiFloat>(
    py: Python<'py>,
    p_h: &Bound<'py, PyAny>,
    rho: &Bound<'py, PyAny>,
    stab: &Bound<'py, PyAny>,
    vph: &Bound<'py, PyAny>,
    ri: &Bound<'py, PyAny>,
    tau_init: &Bound<'py, PyAny>,
    dmod: &Bound<'py, PyAny>,
    psig: &Bound<'py, PyAny>,
    phstd: &Bound<'py, PyAny>,
    kkcrith: &Bound<'py, PyAny>,
    kcrit: &Bound<'py, PyAny>,
    kkenvh: &Bound<'py, PyAny>,
    kknu: &Bound<'py, PyAny>,
    kknu2: &Bound<'py, PyAny>,
    ld_gwd: Option<&Bound<'py, PyAny>>,
    gc: Option<RustGravityWaveConstants>,
) -> PyResult<Bound<'py, PyDict>> {
    let (n_half, ncol, half) = borrow_2d_cols::<T>(
        py,
        &[
            ("p_h", p_h),
            ("rho", rho),
            ("stab", stab),
            ("vph", vph),
            ("ri", ri),
            ("tau_init", tau_init),
        ],
    )?;
    if n_half < 4 {
        return Err(value_err(format!(
            "diagnose_sso_profile requires n_half >= 4 (nlev >= 3), got {n_half}"
        )));
    }
    let nlev = n_half - 1;
    let sfc_f = borrow_req_elem::<T>(
        py,
        &[("dmod", dmod), ("psig", psig), ("phstd", phstd)],
        T::DTYPE_NAME,
        &[ncol],
    )?;
    let sfc_u = borrow_req_elem::<u32>(
        py,
        &[
            ("kkcrith", kkcrith),
            ("kcrit", kcrit),
            ("kkenvh", kkenvh),
            ("kknu", kknu),
            ("kknu2", kknu2),
        ],
        "uint32",
        &[ncol],
    )?;
    let ld_opt = ld_gwd
        .filter(|x| !x.is_none())
        .map(|x| borrow_req_elem::<bool>(py, &[("ld_gwd", x)], "bool", &[ncol]))
        .transpose()?;
    let (hs, sf, su) = (slices_of(&half), slices_of(&sfc_f), slices_of(&sfc_u));
    let ld_s = ld_opt.as_ref().map(|v| v[0].as_slice());
    let res = detach_scoped(py, || {
        diagnose_sso_profile_batch_with_constants(
            hs[0],
            hs[1],
            hs[2],
            hs[3],
            hs[4],
            hs[5],
            sf[0],
            sf[1],
            sf[2],
            su[0],
            su[1],
            su[2],
            su[3],
            su[4],
            ld_s,
            nlev,
            ncol,
            gc.as_ref(),
        )
    })
    .map_err(error_to_py)?;
    box_dict(py, vec![("tau", res.tau)], &[n_half, ncol])
}

#[allow(clippy::too_many_arguments)]
fn run_sso_drag_typed<'py, T: FfiFloat>(
    py: Python<'py>,
    p_h: &Bound<'py, PyAny>,
    p: &Bound<'py, PyAny>,
    geom: &Bound<'py, PyAny>,
    t: &Bound<'py, PyAny>,
    u: &Bound<'py, PyAny>,
    v: &Bound<'py, PyAny>,
    phstd: &Bound<'py, PyAny>,
    pgamma: &Bound<'py, PyAny>,
    ptheta: &Bound<'py, PyAny>,
    psig: &Bound<'py, PyAny>,
    levels: Option<RustGwdLevels>,
    tc: Option<ThermodynamicConstants>,
    gc: Option<RustGravityWaveConstants>,
) -> PyResult<Bound<'py, PyDict>> {
    let (nlev, ncol, full) = borrow_2d_cols::<T>(
        py,
        &[("p", p), ("geom", geom), ("t", t), ("u", u), ("v", v)],
    )?;
    let half = borrow_req_elem::<T>(py, &[("p_h", p_h)], T::DTYPE_NAME, &[nlev + 1, ncol])?;
    let sfc = borrow_req_elem::<T>(
        py,
        &[
            ("phstd", phstd),
            ("pgamma", pgamma),
            ("ptheta", ptheta),
            ("psig", psig),
        ],
        T::DTYPE_NAME,
        &[ncol],
    )?;
    let (fs, hs, ss) = (slices_of(&full), slices_of(&half), slices_of(&sfc));
    let res = detach_scoped(py, || {
        diagnose_sso_drag_batch_with_constants(
            hs[0],
            fs[0],
            fs[1],
            fs[2],
            fs[3],
            fs[4],
            ss[0],
            ss[1],
            ss[2],
            ss[3],
            levels,
            nlev,
            ncol,
            tc.as_ref(),
            gc.as_ref(),
        )
    })
    .map_err(error_to_py)?;

    let d = PyDict::new(py);
    set_arrays(
        py,
        &d,
        vec![
            ("soteu", res.soteu),
            ("sotev", res.sotev),
            ("sobeta", res.sobeta),
        ],
        &[nlev, ncol],
    )?;
    set_arrays(py, &d, vec![("tau", res.tau)], &[nlev + 1, ncol])?;
    set_arrays(
        py,
        &d,
        vec![
            ("kkenvh", res.kkenvh),
            ("kkcrith", res.kkcrith),
            ("kcrit", res.kcrit),
        ],
        &[ncol],
    )?;
    set_arrays(py, &d, vec![("ldgwd", res.ldgwd)], &[ncol])?;
    Ok(d)
}

#[allow(clippy::too_many_arguments)]
fn run_spectral_gwd_typed<'py, T: FfiFloat>(
    py: Python<'py>,
    t: &Bound<'py, PyAny>,
    u: &Bound<'py, PyAny>,
    v: &Bound<'py, PyAny>,
    p: &Bound<'py, PyAny>,
    p_h: &Bound<'py, PyAny>,
    geom: &Bound<'py, PyAny>,
    lat: &Bound<'py, PyAny>,
    gaw: &Bound<'py, PyAny>,
    precip: Option<&Bound<'py, PyAny>>,
    stpreh: Option<&Bound<'py, PyAny>>,
    stphi: Option<&Bound<'py, PyAny>>,
    sttem: Option<&Bound<'py, PyAny>>,
    levels: Option<RustGwdLevels>,
    klaunch: Option<usize>,
    ptstep: Option<f64>,
    tc: Option<ThermodynamicConstants>,
    gc: Option<RustGravityWaveConstants>,
) -> PyResult<Bound<'py, PyDict>> {
    let (nlev, ncol, full) = borrow_2d_cols::<T>(
        py,
        &[("t", t), ("u", u), ("v", v), ("p", p), ("geom", geom)],
    )?;
    let half = borrow_req_elem::<T>(py, &[("p_h", p_h)], T::DTYPE_NAME, &[nlev + 1, ncol])?;
    let sfc = borrow_req_elem::<T>(py, &[("lat", lat), ("gaw", gaw)], T::DTYPE_NAME, &[ncol])?;
    let precip_opt = borrow_opt_typed::<T>(py, &[("precip", precip)], &[ncol])?;
    let std_bufs = match (
        stpreh.filter(|x| !x.is_none()),
        stphi.filter(|x| !x.is_none()),
        sttem.filter(|x| !x.is_none()),
    ) {
        (Some(sh), Some(sp), Some(st)) => Some((
            borrow_req_elem::<T>(py, &[("stpreh", sh)], T::DTYPE_NAME, &[nlev + 1])?,
            borrow_req_elem::<T>(py, &[("stphi", sp), ("sttem", st)], T::DTYPE_NAME, &[nlev])?,
        )),
        (None, None, None) => None,
        _ => {
            return Err(value_err(
                "stpreh, stphi, and sttem must all be provided or omitted".to_string(),
            ))
        }
    };
    let (fs, hs, ss, pr_opt) = (
        slices_of(&full),
        slices_of(&half),
        slices_of(&sfc),
        opt_slices_of(&precip_opt),
    );
    let std_slices = std_bufs
        .as_ref()
        .map(|(sh, sp_st)| (sh[0].as_slice(), sp_st[0].as_slice(), sp_st[1].as_slice()));

    let res = detach_scoped(py, || {
        diagnose_spectral_gwd_batch_with_constants(
            fs[0],
            fs[1],
            fs[2],
            fs[3],
            hs[0],
            fs[4],
            ss[0],
            ss[1],
            pr_opt[0],
            std_slices,
            nlev,
            ncol,
            levels,
            klaunch,
            ptstep,
            tc.as_ref(),
            gc.as_ref(),
        )
    })
    .map_err(error_to_py)?;

    let d = PyDict::new(py);
    set_arrays(
        py,
        &d,
        vec![("tenu", res.tenu), ("tenv", res.tenv)],
        &[nlev, ncol],
    )?;
    set_arrays(
        py,
        &d,
        vec![("flux_u", res.flux_u), ("flux_v", res.flux_v)],
        &[nlev + 1, ncol],
    )?;
    Ok(d)
}

#[allow(clippy::too_many_arguments)]
fn run_spectral_gwd_simplified_typed<'py, T: FfiFloat>(
    py: Python<'py>,
    t: &Bound<'py, PyAny>,
    u: &Bound<'py, PyAny>,
    v: &Bound<'py, PyAny>,
    p: &Bound<'py, PyAny>,
    p_h: &Bound<'py, PyAny>,
    geom: &Bound<'py, PyAny>,
    lat: &Bound<'py, PyAny>,
    gaw: &Bound<'py, PyAny>,
    levels: Option<RustGwdLevels>,
    ptstep: Option<f64>,
    tc: Option<ThermodynamicConstants>,
    gc: Option<RustGravityWaveConstants>,
) -> PyResult<Bound<'py, PyDict>> {
    let (nlev, ncol, full) = borrow_2d_cols::<T>(
        py,
        &[("t", t), ("u", u), ("v", v), ("p", p), ("geom", geom)],
    )?;
    let half = borrow_req_elem::<T>(py, &[("p_h", p_h)], T::DTYPE_NAME, &[nlev + 1, ncol])?;
    let sfc = borrow_req_elem::<T>(py, &[("lat", lat), ("gaw", gaw)], T::DTYPE_NAME, &[ncol])?;
    let (fs, hs, ss) = (slices_of(&full), slices_of(&half), slices_of(&sfc));

    let res = detach_scoped(py, || {
        diagnose_spectral_gwd_simplified_batch_with_constants(
            fs[0],
            fs[1],
            fs[2],
            fs[3],
            hs[0],
            fs[4],
            ss[0],
            ss[1],
            nlev,
            ncol,
            levels,
            ptstep,
            tc.as_ref(),
            gc.as_ref(),
        )
    })
    .map_err(error_to_py)?;

    let d = PyDict::new(py);
    set_arrays(
        py,
        &d,
        vec![("tenu", res.tenu), ("tenv", res.tenv)],
        &[nlev, ncol],
    )?;
    set_arrays(
        py,
        &d,
        vec![("flux_u", res.flux_u), ("flux_v", res.flux_v)],
        &[nlev + 1, ncol],
    )?;
    Ok(d)
}

/// Compute 0-based `GwdLevels` from a top-down reference pressure profile `p_ref` [Pa].
#[pyfunction]
#[pyo3(signature = (p_ref, *, pvah=None, pvbh=None, gwd_constants=None))]
fn physics_compute_gwd_levels_from_pressure(
    py: Python<'_>,
    p_ref: &Bound<'_, PyAny>,
    pvah: Option<&Bound<'_, PyAny>>,
    pvbh: Option<&Bound<'_, PyAny>>,
    gwd_constants: Option<&Bound<'_, PyAny>>,
) -> PyResult<PyGwdLevels> {
    let p_buf = borrow_1d::<f64>(py, p_ref, "p_ref", "float64")?;
    let pvah_buf = extract_opt_1d_f64(py, pvah, "pvah")?;
    let pvbh_buf = extract_opt_1d_f64(py, pvbh, "pvbh")?;
    let gc = extract_gwd_constants(py, gwd_constants)?;
    let inner = compute_gwd_levels_from_pressure(
        p_buf.as_slice(),
        pvah_buf.as_ref().map(|b| b.as_slice()),
        pvbh_buf.as_ref().map(|b| b.as_slice()),
        gc.as_ref(),
    )
    .map_err(error_to_py)?;
    Ok(PyGwdLevels { inner })
}

/// Diagnose OpenIFS CY49R1 `GWSETUP` subgrid-scale orographic setup across `(nlev, ncol)` columns.
#[pyfunction]
#[pyo3(signature = (
    t, u, v, p, p_h, geom, phstd, pgamma, ptheta, psig=None,
    *, ld_gwd=None, levels=None, constants=None, gwd_constants=None
))]
#[allow(clippy::too_many_arguments)]
fn physics_diagnose_sso_setup<'py>(
    py: Python<'py>,
    t: &Bound<'py, PyAny>,
    u: &Bound<'py, PyAny>,
    v: &Bound<'py, PyAny>,
    p: &Bound<'py, PyAny>,
    p_h: &Bound<'py, PyAny>,
    geom: &Bound<'py, PyAny>,
    phstd: &Bound<'py, PyAny>,
    pgamma: &Bound<'py, PyAny>,
    ptheta: &Bound<'py, PyAny>,
    psig: Option<&Bound<'py, PyAny>>,
    ld_gwd: Option<&Bound<'py, PyAny>>,
    levels: Option<&Bound<'py, PyAny>>,
    constants: Option<&Bound<'py, PyAny>>,
    gwd_constants: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyDict>> {
    let lvl = extract_gwd_levels(py, levels)?;
    let tc = extract_constants(py, constants)?;
    let gc = extract_gwd_constants(py, gwd_constants)?;
    let use_f32 = all_f32(py, &[t, u, v, p, p_h, geom, phstd, pgamma, ptheta], &[psig]);
    dispatch_f32_f64!(
        use_f32,
        run_sso_setup_typed,
        (py, t, u, v, p, p_h, geom, phstd, pgamma, ptheta, psig, ld_gwd, lvl, tc, gc)
    )
}

/// Diagnose OpenIFS CY49R1 `GWPROFIL` gravity-wave vertical stress profile across `(nlev + 1, ncol)`.
#[pyfunction]
#[pyo3(signature = (
    p_h, rho, stab, vph, ri, tau_init, dmod, psig, phstd,
    kkcrith, kcrit, kkenvh, kknu, kknu2,
    *, ld_gwd=None, gwd_constants=None
))]
#[allow(clippy::too_many_arguments)]
fn physics_diagnose_sso_profile<'py>(
    py: Python<'py>,
    p_h: &Bound<'py, PyAny>,
    rho: &Bound<'py, PyAny>,
    stab: &Bound<'py, PyAny>,
    vph: &Bound<'py, PyAny>,
    ri: &Bound<'py, PyAny>,
    tau_init: &Bound<'py, PyAny>,
    dmod: &Bound<'py, PyAny>,
    psig: &Bound<'py, PyAny>,
    phstd: &Bound<'py, PyAny>,
    kkcrith: &Bound<'py, PyAny>,
    kcrit: &Bound<'py, PyAny>,
    kkenvh: &Bound<'py, PyAny>,
    kknu: &Bound<'py, PyAny>,
    kknu2: &Bound<'py, PyAny>,
    ld_gwd: Option<&Bound<'py, PyAny>>,
    gwd_constants: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyDict>> {
    let gc = extract_gwd_constants(py, gwd_constants)?;
    let use_f32 = all_f32(
        py,
        &[p_h, rho, stab, vph, ri, tau_init, dmod, psig, phstd],
        &[],
    );
    dispatch_f32_f64!(
        use_f32,
        run_sso_profile_typed,
        (
            py, p_h, rho, stab, vph, ri, tau_init, dmod, psig, phstd, kkcrith, kcrit, kkenvh, kknu,
            kknu2, ld_gwd, gc
        )
    )
}

/// Diagnose OpenIFS CY49R1 `GWDRAG` subgrid-scale orographic gravity-wave drag and blocking.
#[pyfunction]
#[pyo3(signature = (
    p_h, p, geom, t, u, v, phstd, pgamma, ptheta, psig,
    *, levels=None, constants=None, gwd_constants=None
))]
#[allow(clippy::too_many_arguments)]
fn physics_diagnose_sso_drag<'py>(
    py: Python<'py>,
    p_h: &Bound<'py, PyAny>,
    p: &Bound<'py, PyAny>,
    geom: &Bound<'py, PyAny>,
    t: &Bound<'py, PyAny>,
    u: &Bound<'py, PyAny>,
    v: &Bound<'py, PyAny>,
    phstd: &Bound<'py, PyAny>,
    pgamma: &Bound<'py, PyAny>,
    ptheta: &Bound<'py, PyAny>,
    psig: &Bound<'py, PyAny>,
    levels: Option<&Bound<'py, PyAny>>,
    constants: Option<&Bound<'py, PyAny>>,
    gwd_constants: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyDict>> {
    let lvl = extract_gwd_levels(py, levels)?;
    let tc = extract_constants(py, constants)?;
    let gc = extract_gwd_constants(py, gwd_constants)?;
    let use_f32 = all_f32(
        py,
        &[p_h, p, geom, t, u, v, phstd, pgamma, ptheta, psig],
        &[],
    );
    dispatch_f32_f64!(
        use_f32,
        run_sso_drag_typed,
        (py, p_h, p, geom, t, u, v, phstd, pgamma, ptheta, psig, lvl, tc, gc)
    )
}

/// Diagnose OpenIFS CY49R1 `GWDRAG_WMS` operational 32-bin spectral non-orographic GWD.
#[pyfunction]
#[pyo3(signature = (
    t, u, v, p, p_h, geom, lat, gaw,
    *, precip=None, stpreh=None, stphi=None, sttem=None,
    levels=None, klaunch=None, ptstep=None, constants=None, gwd_constants=None
))]
#[allow(clippy::too_many_arguments)]
fn physics_diagnose_spectral_gwd<'py>(
    py: Python<'py>,
    t: &Bound<'py, PyAny>,
    u: &Bound<'py, PyAny>,
    v: &Bound<'py, PyAny>,
    p: &Bound<'py, PyAny>,
    p_h: &Bound<'py, PyAny>,
    geom: &Bound<'py, PyAny>,
    lat: &Bound<'py, PyAny>,
    gaw: &Bound<'py, PyAny>,
    precip: Option<&Bound<'py, PyAny>>,
    stpreh: Option<&Bound<'py, PyAny>>,
    stphi: Option<&Bound<'py, PyAny>>,
    sttem: Option<&Bound<'py, PyAny>>,
    levels: Option<&Bound<'py, PyAny>>,
    klaunch: Option<&Bound<'py, PyAny>>,
    ptstep: Option<&Bound<'py, PyAny>>,
    constants: Option<&Bound<'py, PyAny>>,
    gwd_constants: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyDict>> {
    let lvl = extract_gwd_levels(py, levels)?;
    let kl = extract_opt_usize_gw(klaunch, "klaunch")?;
    let dt = extract_opt_f64(ptstep, "ptstep")?;
    let tc = extract_constants(py, constants)?;
    let gc = extract_gwd_constants(py, gwd_constants)?;
    let use_f32 = all_f32(
        py,
        &[t, u, v, p, p_h, geom, lat, gaw],
        &[precip, stpreh, stphi, sttem],
    );
    dispatch_f32_f64!(
        use_f32,
        run_spectral_gwd_typed,
        (py, t, u, v, p, p_h, geom, lat, gaw, precip, stpreh, stphi, sttem, lvl, kl, dt, tc, gc)
    )
}

/// Diagnose OpenIFS CY49R1 `GWDRAG_WMSS` simplified 20-bin spectral non-orographic GWD.
#[pyfunction]
#[pyo3(signature = (
    t, u, v, p, p_h, geom, lat, gaw,
    *, levels=None, ptstep=None, constants=None, gwd_constants=None
))]
#[allow(clippy::too_many_arguments)]
fn physics_diagnose_spectral_gwd_simplified<'py>(
    py: Python<'py>,
    t: &Bound<'py, PyAny>,
    u: &Bound<'py, PyAny>,
    v: &Bound<'py, PyAny>,
    p: &Bound<'py, PyAny>,
    p_h: &Bound<'py, PyAny>,
    geom: &Bound<'py, PyAny>,
    lat: &Bound<'py, PyAny>,
    gaw: &Bound<'py, PyAny>,
    levels: Option<&Bound<'py, PyAny>>,
    ptstep: Option<&Bound<'py, PyAny>>,
    constants: Option<&Bound<'py, PyAny>>,
    gwd_constants: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyDict>> {
    let lvl = extract_gwd_levels(py, levels)?;
    let dt = extract_opt_f64(ptstep, "ptstep")?;
    let tc = extract_constants(py, constants)?;
    let gc = extract_gwd_constants(py, gwd_constants)?;
    let use_f32 = all_f32(py, &[t, u, v, p, p_h, geom, lat, gaw], &[]);
    dispatch_f32_f64!(
        use_f32,
        run_spectral_gwd_simplified_typed,
        (py, t, u, v, p, p_h, geom, lat, gaw, lvl, dt, tc, gc)
    )
}

pub(crate) fn register_physics_gravity_wave(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyGravityWaveConstants>()?;
    m.add_class::<PyGravityWaveConfig>()?;
    m.add_class::<PyGwdLevels>()?;
    m.add_function(wrap_pyfunction!(
        physics_compute_gwd_levels_from_pressure,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(physics_diagnose_sso_setup, m)?)?;
    m.add_function(wrap_pyfunction!(physics_diagnose_sso_profile, m)?)?;
    m.add_function(wrap_pyfunction!(physics_diagnose_sso_drag, m)?)?;
    m.add_function(wrap_pyfunction!(physics_diagnose_spectral_gwd, m)?)?;
    m.add_function(wrap_pyfunction!(
        physics_diagnose_spectral_gwd_simplified,
        m
    )?)?;
    Ok(())
}
