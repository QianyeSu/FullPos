//! PyO3 bindings for OpenIFS CY50R1 EQSAM4clim aerosol thermodynamics and
//! aerosol/gas dry deposition + gravitational settling diagnostics.

use fullpos_core::ThermodynamicConstants;
use fullpos_physics::aerosol_deposition::{
    diagnose_aerosol_dry_deposition_velocity_batch_with_constants,
    diagnose_aerosol_gravitational_settling_batch_with_constants,
    diagnose_drydep_laminar_resistance_batch_with_constants,
    diagnose_drydep_season_landuse_batch_with_constants,
    diagnose_drydep_surface_resistance_batch_with_constants,
    diagnose_eqsam4clim_batch_with_constants, diagnose_eqsam4clim_ifs_batch_with_constants,
    diagnose_gas_dry_deposition_velocity_batch_with_constants, AerosolDryDepScheme,
    DryDepSeasonScheme, DryDepositionConstants as RustDryDepositionConstants,
    Eqsam4ClimConstants as RustEqsam4ClimConstants, GasDryDepScheme, LaminarResScheme,
    SurfResScheme,
};
use numpy::Element;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyTuple};

use crate::constants::extract_constants;
use crate::ffi::{
    borrow_nd_c, dispatch_f32_f64, extract_mapping_items, extract_opt_f64, into_pyarray_dyn,
    unknown_key_err, value_err, BufND, FfiFloat,
};
use crate::{detach_scoped, error_to_py};

use super::{
    all_f32, borrow_2d_cols, borrow_opt_typed, borrow_req_typed, box_dict, opt_slices_of,
    parse_enum_arg, slices_of,
};

#[inline(never)]
fn aerdep_to_dict<'py>(
    py: Python<'py>,
    fields: &[&'static str],
    vals: &[f64],
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    for (&name, &val) in fields.iter().zip(vals.iter()) {
        d.set_item(name, val)?;
    }
    Ok(d)
}

#[inline(never)]
fn aerdep_overrides<'py>(
    py: Python<'py>,
    fields: &[&'static str],
    vals: &[f64],
    defs: &[f64],
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    for ((&name, &val), &dval) in fields.iter().zip(vals.iter()).zip(defs.iter()) {
        if val != dval {
            d.set_item(name, val)?;
        }
    }
    Ok(d)
}

#[inline(never)]
fn aerdep_repr(
    cls_name: &str,
    is_default: bool,
    fields: &[&'static str],
    vals: &[f64],
    defs: &[f64],
) -> String {
    if is_default {
        return format!("{cls_name}()");
    }
    let mut parts = Vec::new();
    for ((&name, &val), &dval) in fields.iter().zip(vals.iter()).zip(defs.iter()) {
        if val != dval {
            parts.push(format!("{name}={val:?}"));
        }
    }
    format!("{cls_name}({})", parts.join(", "))
}

#[inline(never)]
fn aerdep_parse_mapping(
    py: Python<'_>,
    cls_name: &str,
    mapping: &Bound<'_, PyAny>,
    fields: &[&'static str],
    vals: &mut [f64],
) -> PyResult<()> {
    let items = extract_mapping_items(py, mapping, cls_name)?;
    let mut seen = vec![false; fields.len()];
    for (k, v) in items {
        let Some(idx) = fields.iter().position(|&f| f == k.as_str()) else {
            return Err(unknown_key_err(cls_name, &k, fields));
        };
        if seen[idx] {
            return Err(PyValueError::new_err(format!(
                "duplicate {cls_name} field {k:?}"
            )));
        }
        seen[idx] = true;
        if let Some(parsed) = extract_opt_f64(Some(&v), fields[idx])? {
            vals[idx] = parsed;
        }
    }
    Ok(())
}

#[inline(never)]
fn aerdep_apply_kwargs(
    fields: &[&'static str],
    opts: &[Option<&Bound<'_, PyAny>>],
    vals: &mut [f64],
) -> PyResult<()> {
    for ((&name, opt), slot) in fields.iter().zip(opts.iter().copied()).zip(vals.iter_mut()) {
        if let Some(v) = extract_opt_f64(opt, name)? {
            *slot = v;
        }
    }
    Ok(())
}

macro_rules! define_aerdep_constants {
    ($PyName:ident, $RustName:ident, $extract_fn:ident, $doc:literal, [$($field:ident),+ $(,)?]) => {
        #[pyclass(frozen, module = "fullpos._fullpos_rs")]
        #[doc = $doc]
        #[derive(Debug, Clone, Copy, PartialEq)]
        pub(crate) struct $PyName {
            pub(crate) inner: $RustName,
        }

        impl $PyName {
            const FIELDS: &'static [&'static str] = &[$(stringify!($field)),+];

            fn to_arr(c: &$RustName) -> [f64; Self::FIELDS.len()] {
                [$(c.$field),+]
            }

            fn from_arr(vals: &[f64; Self::FIELDS.len()]) -> PyResult<$RustName> {
                let mut inner = $RustName::default();
                let mut i = 0usize;
                $(
                    inner.$field = vals[i];
                    i += 1;
                )+
                let _ = i;
                inner.validate().map_err(error_to_py)?;
                Ok(inner)
            }
        }

        pub(crate) fn $extract_fn(
            py: Python<'_>,
            obj: Option<&Bound<'_, PyAny>>,
        ) -> PyResult<Option<$RustName>> {
            let Some(val) = obj.filter(|v| !v.is_none()) else {
                return Ok(None);
            };
            if let Ok(bound) = val.extract::<PyRef<'_, $PyName>>() {
                return Ok((!bound.inner.is_default()).then_some(bound.inner));
            }
            let mut vals = $PyName::to_arr(&$RustName::default());
            aerdep_parse_mapping(py, stringify!($PyName), val, $PyName::FIELDS, &mut vals)?;
            let parsed = $PyName::from_arr(&vals)?;
            Ok((!parsed.is_default()).then_some(parsed))
        }

        #[pymethods]
        impl $PyName {
            #[new]
            #[pyo3(signature = (*, $($field = None),+))]
            #[allow(clippy::too_many_arguments)]
            fn new($($field: Option<&Bound<'_, PyAny>>),+) -> PyResult<Self> {
                let mut vals = Self::to_arr(&$RustName::default());
                aerdep_apply_kwargs(Self::FIELDS, &[$($field),+], &mut vals)?;
                Ok(Self {
                    inner: Self::from_arr(&vals)?,
                })
            }

            #[classmethod]
            fn from_mapping(
                cls: &Bound<'_, pyo3::types::PyType>,
                mapping: &Bound<'_, PyAny>,
            ) -> PyResult<Self> {
                let mut vals = Self::to_arr(&$RustName::default());
                aerdep_parse_mapping(
                    cls.py(),
                    stringify!($PyName),
                    mapping,
                    Self::FIELDS,
                    &mut vals,
                )?;
                Ok(Self {
                    inner: Self::from_arr(&vals)?,
                })
            }

            $(
                #[getter]
                fn $field(&self) -> f64 {
                    self.inner.$field
                }
            )+

            #[getter]
            fn is_default(&self) -> bool {
                self.inner.is_default()
            }

            fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
                aerdep_to_dict(py, Self::FIELDS, &Self::to_arr(&self.inner))
            }

            fn overrides<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
                let def = $RustName::default();
                aerdep_overrides(
                    py,
                    Self::FIELDS,
                    &Self::to_arr(&self.inner),
                    &Self::to_arr(&def),
                )
            }

            #[pyo3(signature = (*, $($field = None),+))]
            #[allow(clippy::too_many_arguments)]
            fn replace(&self, $($field: Option<&Bound<'_, PyAny>>),+) -> PyResult<Self> {
                let mut vals = Self::to_arr(&self.inner);
                aerdep_apply_kwargs(Self::FIELDS, &[$($field),+], &mut vals)?;
                Ok(Self {
                    inner: Self::from_arr(&vals)?,
                })
            }

            fn __repr__(&self) -> String {
                let def = $RustName::default();
                aerdep_repr(
                    stringify!($PyName),
                    self.inner.is_default(),
                    Self::FIELDS,
                    &Self::to_arr(&self.inner),
                    &Self::to_arr(&def),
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
    };
}

define_aerdep_constants!(
    Eqsam4ClimConstants,
    RustEqsam4ClimConstants,
    extract_eqsam4clim_constants,
    "Immutable, validated OpenIFS CY50R1 `AER_EQSAM4CLIM` / `AER_EQSAM4CLIM_IFS` constants.",
    [
        r_gas_eqsam,
        p_atm,
        t_ref,
        rh_min,
        rh_max,
        tinyx,
        water_min_ph,
        pm_min_gf,
        ph_min,
        ph_max,
        mw_h2o,
        rho_h2o,
        r_gas_ifs,
        m_air_ifs,
        avogadro_ifs,
        d_molec_hno3,
        gamma_hno3,
        tau_max,
        npart_min,
        cloud_frac_min,
        precip_cov_min,
        rho_om,
        rho_soa,
        rho_water,
        rmmd_ni1,
        rho_ni1,
        rmmd_ss1,
        rmmd_ss2,
        rmmd_ss3,
        rho_ss,
        rmmd_dd1,
        rmmd_dd2,
        rmmd_dd3,
        rho_dd,
        hso4_rhd_x2,
        keq_acl_ref,
        keq_acl_t1,
        keq_acl_t2,
        keq_ano_ref,
        keq_ano_t1,
        keq_ano_t2,
        keq_acl_wet_factor,
        kw_ref,
        kw_t1,
        kw_t2,
        ph_neutral,
        ph_hplus_scale,
        ph_oh_scale,
        mw_nh3,
        mw_hno3,
        mw_nh4,
        mw_no3,
        mw_dust,
        mw_caco3,
        mw_ca,
        mw_nacl,
        mw_na,
        mw_om,
        mw_bc,
        mw_cl,
        mw_so4,
        ss_cl_frac,
        ss_na_frac,
        ss_ca_frac,
        ss_mg_frac,
        dust_na_frac,
        dust_k_frac,
        dust_mg_frac,
        om_bc_k_frac,
        fuchs_sutugin_alpha
    ]
);

define_aerdep_constants!(
    DryDepositionConstants,
    RustDryDepositionConstants,
    extract_drydep_constants,
    "Immutable, validated OpenIFS CY50R1 dry-deposition and settling constants.",
    [
        pprmax,
        rsmax,
        ppkarman,
        ppinvi,
        ppdimoh2o,
        pprand,
        zlusw,
        zgss_w,
        zeps2,
        min_tile_frac,
        wet_veg_thresh,
        zdair,
        xm_air,
        rad_air,
        rad_gas,
        avogadro,
        h_plus,
        hno3_r_min,
        tcor_t_thresh,
        tcor_t_min,
        tcor_t_ref,
        tcor_t_ref_gc_v2,
        tcor_scale,
        rad2deg_ddr,
        lat_trop_deg,
        cunningham_a,
        cunningham_b,
        cunningham_c,
        visc_ref,
        visc_suth,
        visc_t_ref,
        visc_num,
        air_mol_mass,
        rebound_rho_min,
        rebound_ustar_min,
        rebound_diam_min,
        dust_rebound_default,
        em20_eb_coeff,
        em20_eb_exp,
        em20_eim_coeff,
        em20_eim_exp,
        em20_ein_coeff,
        em20_ein_exp,
        zhang01_ein_coeff,
        zhang01_eim_exp,
        vdep_max_res_zh14,
        zh14_fine_diam_max,
        zh14_lai_exp_coeff,
        zh14_coarse_diam_max,
        zh14_vds_min,
        henry_t_ref,
        nh3_ka1_ref,
        nh3_ka1_exp,
        nh3_kw_ref,
        nh3_kw_exp,
        rmes_reactivity_coeff,
        rmes_henry_coeff,
        rlu_henry_coeff,
        zluow_coeff,
        zluprod_henry_coeff,
        zdc_scale,
        zdc_rad_num,
        zdc_rad_offset,
        biofit_lai_min,
        biofit_lai_max,
        biofit_suncos_min,
        biofit_cfrac,
        biofit_min,
        gc_v2_lu_fallback,
        gc_v2_res_inf,
        gc_v2_t_min_stom,
        gc_v2_t_max_stom,
        gc_v2_t_num_stom,
        gc_v2_t0_stom,
        gc_v2_t1_stom,
        gc_v2_gfac_fallback,
        mw_h2o_gc,
        gc_v2_rmes_henry_div,
        gc_v2_nonveg_stom,
        gc_v2_o3_water_max,
        gc_v2_rc_max
    ]
);

#[inline(never)]
fn borrow_elem_shaped<'py, E: Element + Copy>(
    py: Python<'py>,
    obj: &Bound<'py, PyAny>,
    name: &str,
    dtype_name: &str,
    expected_shape: &[usize],
) -> PyResult<BufND<'py, E>> {
    let buf = borrow_nd_c::<E>(py, obj, name, dtype_name)?;
    if buf.shape() != expected_shape {
        return Err(value_err(format!(
            "{name} shape {:?} does not match expected shape {expected_shape:?}",
            buf.shape()
        )));
    }
    Ok(buf)
}

#[inline(never)]
fn borrow_opt_elem_shaped<'py, E: Element + Copy>(
    py: Python<'py>,
    obj: Option<&Bound<'py, PyAny>>,
    name: &str,
    dtype_name: &str,
    expected_shape: &[usize],
) -> PyResult<Option<BufND<'py, E>>> {
    let Some(v) = obj.filter(|x| !x.is_none()) else {
        return Ok(None);
    };
    borrow_elem_shaped(py, v, name, dtype_name, expected_shape).map(Some)
}

fn parse_aer_drydep_scheme(obj: Option<&Bound<'_, PyAny>>) -> PyResult<AerosolDryDepScheme> {
    parse_enum_arg(
        obj,
        "scheme",
        AerosolDryDepScheme::Zhang01,
        &[
            (1, AerosolDryDepScheme::Zhang01),
            (2, AerosolDryDepScheme::Zhang14),
            (3, AerosolDryDepScheme::Emerson20),
        ],
        &[
            ("zhang01", AerosolDryDepScheme::Zhang01),
            ("zhang_01", AerosolDryDepScheme::Zhang01),
            ("zhang2001", AerosolDryDepScheme::Zhang01),
            ("aer_drydepvel", AerosolDryDepScheme::Zhang01),
            ("zhang14", AerosolDryDepScheme::Zhang14),
            ("zhang_14", AerosolDryDepScheme::Zhang14),
            ("zhang2014", AerosolDryDepScheme::Zhang14),
            ("aer_drydepvelzh14", AerosolDryDepScheme::Zhang14),
            ("emerson20", AerosolDryDepScheme::Emerson20),
            ("emerson_20", AerosolDryDepScheme::Emerson20),
            ("emerson2020", AerosolDryDepScheme::Emerson20),
            ("aer_drydepvelem20", AerosolDryDepScheme::Emerson20),
        ],
    )
}

fn parse_season_scheme(obj: Option<&Bound<'_, PyAny>>) -> PyResult<DryDepSeasonScheme> {
    parse_enum_arg(
        obj,
        "scheme",
        DryDepSeasonScheme::Wesely,
        &[
            (1, DryDepSeasonScheme::Wesely),
            (2, DryDepSeasonScheme::Zhang),
            (3, DryDepSeasonScheme::ZhangOne),
        ],
        &[
            ("wesely", DryDepSeasonScheme::Wesely),
            ("ddr_we_season", DryDepSeasonScheme::Wesely),
            ("zhang", DryDepSeasonScheme::Zhang),
            ("ddr_zh_season", DryDepSeasonScheme::Zhang),
            ("zhang_one", DryDepSeasonScheme::ZhangOne),
            ("zhangone", DryDepSeasonScheme::ZhangOne),
            ("ddr_zh_seasonone", DryDepSeasonScheme::ZhangOne),
        ],
    )
}

fn parse_laminar_scheme(obj: Option<&Bound<'_, PyAny>>) -> PyResult<LaminarResScheme> {
    parse_enum_arg(
        obj,
        "scheme",
        LaminarResScheme::Wesely,
        &[
            (1, LaminarResScheme::Wesely),
            (2, LaminarResScheme::GeosChem),
        ],
        &[
            ("wesely", LaminarResScheme::Wesely),
            ("ddr_laminar_res", LaminarResScheme::Wesely),
            ("geos_chem", LaminarResScheme::GeosChem),
            ("geoschem", LaminarResScheme::GeosChem),
            ("gc", LaminarResScheme::GeosChem),
            ("ddr_laminar_res_gc", LaminarResScheme::GeosChem),
        ],
    )
}

fn parse_surf_scheme(obj: Option<&Bound<'_, PyAny>>) -> PyResult<SurfResScheme> {
    parse_enum_arg(
        obj,
        "scheme",
        SurfResScheme::Wesely,
        &[
            (1, SurfResScheme::Wesely),
            (2, SurfResScheme::GeosChem),
            (3, SurfResScheme::GeosChemV2),
        ],
        &[
            ("wesely", SurfResScheme::Wesely),
            ("ddr_surf_res1", SurfResScheme::Wesely),
            ("geos_chem", SurfResScheme::GeosChem),
            ("geoschem", SurfResScheme::GeosChem),
            ("gc", SurfResScheme::GeosChem),
            ("ddr_surf_res_gc", SurfResScheme::GeosChem),
            ("geos_chem_v2", SurfResScheme::GeosChemV2),
            ("geoschem_v2", SurfResScheme::GeosChemV2),
            ("gc_v2", SurfResScheme::GeosChemV2),
            ("ddr_surf_res_gc_v2", SurfResScheme::GeosChemV2),
        ],
    )
}

fn parse_gas_scheme(obj: Option<&Bound<'_, PyAny>>) -> PyResult<GasDryDepScheme> {
    parse_enum_arg(
        obj,
        "scheme",
        GasDryDepScheme::Wesely,
        &[(1, GasDryDepScheme::Wesely), (2, GasDryDepScheme::GeosChem)],
        &[
            ("wesely", GasDryDepScheme::Wesely),
            ("wsl", GasDryDepScheme::Wesely),
            ("depvel_wsl", GasDryDepScheme::Wesely),
            ("geos_chem", GasDryDepScheme::GeosChem),
            ("geoschem", GasDryDepScheme::GeosChem),
            ("gc", GasDryDepScheme::GeosChem),
            ("depvel_gc", GasDryDepScheme::GeosChem),
        ],
    )
}

// ---------------------------------------------------------------------------
// 1. `AER_EQSAM4CLIM`
// ---------------------------------------------------------------------------

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn run_eqsam4clim_typed<'py, T: FfiFloat>(
    py: Python<'py>,
    pressure: &Bound<'py, PyAny>,
    temperature: &Bound<'py, PyAny>,
    rh: &Bound<'py, PyAny>,
    nh4: Option<&Bound<'py, PyAny>>,
    na: Option<&Bound<'py, PyAny>>,
    k: Option<&Bound<'py, PyAny>>,
    ca: Option<&Bound<'py, PyAny>>,
    mg: Option<&Bound<'py, PyAny>>,
    so4: Option<&Bound<'py, PyAny>>,
    hso4: Option<&Bound<'py, PyAny>>,
    no3: Option<&Bound<'py, PyAny>>,
    cl: Option<&Bound<'py, PyAny>>,
    cloud_water: Option<&Bound<'py, PyAny>>,
    rain_water: Option<&Bound<'py, PyAny>>,
    aer_water_in: Option<&Bound<'py, PyAny>>,
    dry_diameter: Option<&Bound<'py, PyAny>>,
    ec: Option<RustEqsam4ClimConstants>,
    tc: Option<ThermodynamicConstants>,
) -> PyResult<Bound<'py, PyDict>> {
    let (shape, req) = borrow_req_typed::<T>(
        py,
        &[
            ("pressure", pressure),
            ("temperature", temperature),
            ("rh", rh),
        ],
    )?;
    let opt = borrow_opt_typed::<T>(
        py,
        &[
            ("nh4", nh4),
            ("na", na),
            ("k", k),
            ("ca", ca),
            ("mg", mg),
            ("so4", so4),
            ("hso4", hso4),
            ("no3", no3),
            ("cl", cl),
            ("cloud_water", cloud_water),
            ("rain_water", rain_water),
            ("aer_water_in", aer_water_in),
            ("dry_diameter", dry_diameter),
        ],
        &shape,
    )?;
    let r = slices_of(&req);
    let o = opt_slices_of(&opt);
    let b = detach_scoped(py, || {
        diagnose_eqsam4clim_batch_with_constants(
            r[0],
            r[1],
            r[2],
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
            o[12],
            tc.as_ref(),
            ec.as_ref(),
        )
    })
    .map_err(error_to_py)?;
    box_dict(
        py,
        vec![
            ("aer_water", b.aer_water),
            ("total_water", b.total_water),
            ("hno3_gas", b.hno3_gas),
            ("hcl_gas", b.hcl_gas),
            ("nh3_gas", b.nh3_gas),
            ("h2so4_gas", b.h2so4_gas),
            ("nh4_aq", b.nh4_aq),
            ("nh4_solid", b.nh4_solid),
            ("no3_aq", b.no3_aq),
            ("no3_solid", b.no3_solid),
            ("no3_na", b.no3_na),
            ("no3_ca", b.no3_ca),
            ("no3_other", b.no3_other),
            ("pm_dry_umol", b.pm_dry_umol),
            ("pm_aq_umol", b.pm_aq_umol),
            ("pm_dry_ug", b.pm_dry_ug),
            ("pm_total_ug", b.pm_total_ug),
            ("wet_density", b.wet_density),
            ("volume", b.volume),
            ("ph", b.ph),
            ("aer_ph", b.aer_ph),
            ("cloud_ph", b.cloud_ph),
            ("rain_ph", b.rain_ph),
            ("h_plus", b.h_plus),
            ("growth_factor", b.growth_factor),
            ("domain", b.domain),
        ],
        &shape,
    )
}

/// Evaluate OpenIFS CY50R1 `AER_EQSAM4CLIM` thermodynamic aerosol equilibrium.
#[pyfunction]
#[pyo3(signature = (
    pressure, temperature, rh,
    *,
    nh4=None, na=None, k=None, ca=None, mg=None,
    so4=None, hso4=None, no3=None, cl=None,
    cloud_water=None, rain_water=None, aer_water_in=None, dry_diameter=None,
    eqsam_constants=None, constants=None
))]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn physics_diagnose_eqsam4clim<'py>(
    py: Python<'py>,
    pressure: &Bound<'py, PyAny>,
    temperature: &Bound<'py, PyAny>,
    rh: &Bound<'py, PyAny>,
    nh4: Option<&Bound<'py, PyAny>>,
    na: Option<&Bound<'py, PyAny>>,
    k: Option<&Bound<'py, PyAny>>,
    ca: Option<&Bound<'py, PyAny>>,
    mg: Option<&Bound<'py, PyAny>>,
    so4: Option<&Bound<'py, PyAny>>,
    hso4: Option<&Bound<'py, PyAny>>,
    no3: Option<&Bound<'py, PyAny>>,
    cl: Option<&Bound<'py, PyAny>>,
    cloud_water: Option<&Bound<'py, PyAny>>,
    rain_water: Option<&Bound<'py, PyAny>>,
    aer_water_in: Option<&Bound<'py, PyAny>>,
    dry_diameter: Option<&Bound<'py, PyAny>>,
    eqsam_constants: Option<&Bound<'py, PyAny>>,
    constants: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyDict>> {
    let ec = extract_eqsam4clim_constants(py, eqsam_constants)?;
    let tc = extract_constants(py, constants)?;
    let use_f32 = all_f32(
        py,
        &[pressure, temperature, rh],
        &[
            nh4,
            na,
            k,
            ca,
            mg,
            so4,
            hso4,
            no3,
            cl,
            cloud_water,
            rain_water,
            aer_water_in,
            dry_diameter,
        ],
    );
    dispatch_f32_f64!(
        use_f32,
        run_eqsam4clim_typed,
        (
            py,
            pressure,
            temperature,
            rh,
            nh4,
            na,
            k,
            ca,
            mg,
            so4,
            hso4,
            no3,
            cl,
            cloud_water,
            rain_water,
            aer_water_in,
            dry_diameter,
            ec,
            tc
        )
    )
}

// ---------------------------------------------------------------------------
// 2. `AER_EQSAM4CLIM_IFS`
// ---------------------------------------------------------------------------

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn run_eqsam4clim_ifs_typed<'py, T: FfiFloat>(
    py: Python<'py>,
    pressure: &Bound<'py, PyAny>,
    temperature: &Bound<'py, PyAny>,
    rho: &Bound<'py, PyAny>,
    dz: &Bound<'py, PyAny>,
    dp: &Bound<'py, PyAny>,
    rh: &Bound<'py, PyAny>,
    so4: &Bound<'py, PyAny>,
    no3_1: &Bound<'py, PyAny>,
    no3_2: &Bound<'py, PyAny>,
    nh4: &Bound<'py, PyAny>,
    nh3: &Bound<'py, PyAny>,
    hno3: &Bound<'py, PyAny>,
    dust1: Option<&Bound<'py, PyAny>>,
    dust2: Option<&Bound<'py, PyAny>>,
    dust3: Option<&Bound<'py, PyAny>>,
    om1: Option<&Bound<'py, PyAny>>,
    om2: Option<&Bound<'py, PyAny>>,
    bc1: Option<&Bound<'py, PyAny>>,
    bc2: Option<&Bound<'py, PyAny>>,
    soa1: Option<&Bound<'py, PyAny>>,
    soa2: Option<&Bound<'py, PyAny>>,
    ss1: Option<&Bound<'py, PyAny>>,
    ss2: Option<&Bound<'py, PyAny>>,
    ss3: Option<&Bound<'py, PyAny>>,
    ql: Option<&Bound<'py, PyAny>>,
    cloud_frac: Option<&Bound<'py, PyAny>>,
    precip_cov: Option<&Bound<'py, PyAny>>,
    flxr: Option<&Bound<'py, PyAny>>,
    flxs: Option<&Bound<'py, PyAny>>,
    flxrc: Option<&Bound<'py, PyAny>>,
    flxsc: Option<&Bound<'py, PyAny>>,
    aer_ph_in: Option<&Bound<'py, PyAny>>,
    cloud_ph_in: Option<&Bound<'py, PyAny>>,
    rain_ph_in: Option<&Bound<'py, PyAny>>,
    k_trop: Option<&Bound<'py, PyAny>>,
    frac_ca1: Option<&Bound<'py, PyAny>>,
    frac_ca2: Option<&Bound<'py, PyAny>>,
    dt: f64,
    trop_offset: usize,
    ec: Option<RustEqsam4ClimConstants>,
    tc: Option<ThermodynamicConstants>,
) -> PyResult<Bound<'py, PyDict>> {
    let (nlev, ncol, req) = borrow_2d_cols::<T>(
        py,
        &[
            ("pressure", pressure),
            ("temperature", temperature),
            ("rho", rho),
            ("dz", dz),
            ("dp", dp),
            ("rh", rh),
            ("so4", so4),
            ("no3_1", no3_1),
            ("no3_2", no3_2),
            ("nh4", nh4),
            ("nh3", nh3),
            ("hno3", hno3),
        ],
    )?;
    let full_opt = borrow_opt_typed::<T>(
        py,
        &[
            ("dust1", dust1),
            ("dust2", dust2),
            ("dust3", dust3),
            ("om1", om1),
            ("om2", om2),
            ("bc1", bc1),
            ("bc2", bc2),
            ("soa1", soa1),
            ("soa2", soa2),
            ("ss1", ss1),
            ("ss2", ss2),
            ("ss3", ss3),
            ("ql", ql),
            ("cloud_frac", cloud_frac),
            ("precip_cov", precip_cov),
            ("aer_ph_in", aer_ph_in),
            ("cloud_ph_in", cloud_ph_in),
            ("rain_ph_in", rain_ph_in),
        ],
        &[nlev, ncol],
    )?;
    let half_opt = borrow_opt_typed::<T>(
        py,
        &[
            ("flxr", flxr),
            ("flxs", flxs),
            ("flxrc", flxrc),
            ("flxsc", flxsc),
        ],
        &[nlev + 1, ncol],
    )?;
    let sfc_opt = borrow_opt_typed::<T>(
        py,
        &[("frac_ca1", frac_ca1), ("frac_ca2", frac_ca2)],
        &[ncol],
    )?;
    let kt_opt = borrow_opt_elem_shaped::<u32>(py, k_trop, "k_trop", "uint32", &[ncol])?;

    let r = slices_of(&req);
    let fo = opt_slices_of(&full_opt);
    let ho = opt_slices_of(&half_opt);
    let so = opt_slices_of(&sfc_opt);
    let kt_slice = kt_opt.as_ref().map(BufND::as_slice);

    let b = detach_scoped(py, || {
        diagnose_eqsam4clim_ifs_batch_with_constants(
            r[0],
            r[1],
            r[2],
            r[3],
            r[4],
            r[5],
            r[6],
            r[7],
            r[8],
            r[9],
            r[10],
            r[11],
            fo[0],
            fo[1],
            fo[2],
            fo[3],
            fo[4],
            fo[5],
            fo[6],
            fo[7],
            fo[8],
            fo[9],
            fo[10],
            fo[11],
            fo[12],
            fo[13],
            fo[14],
            ho[0],
            ho[1],
            ho[2],
            ho[3],
            fo[15],
            fo[16],
            fo[17],
            kt_slice,
            so[0],
            so[1],
            dt,
            trop_offset,
            nlev,
            ncol,
            tc.as_ref(),
            ec.as_ref(),
        )
    })
    .map_err(error_to_py)?;

    let d = box_dict(
        py,
        vec![
            ("ptno3_1", b.ptno3_1),
            ("ptno3_2", b.ptno3_2),
            ("ptnh4", b.ptnh4),
            ("ptnh3", b.ptnh3),
            ("pthno3", b.pthno3),
            ("paerph", b.paerph),
            ("pcloudph", b.pcloudph),
            ("prainph", b.prainph),
            ("paerwat", b.paerwat),
        ],
        &[nlev, ncol],
    )?;
    for (k, v) in [
        ("pfno3_1", b.pfno3_1),
        ("pfno3_2", b.pfno3_2),
        ("pfnh4", b.pfnh4),
        ("pad", b.pad),
    ] {
        d.set_item(k, into_pyarray_dyn(py, v, &[ncol])?)?;
    }
    Ok(d)
}

/// Evaluate OpenIFS CY50R1 `AER_EQSAM4CLIM_IFS` single-timestep column tendencies.
#[pyfunction]
#[pyo3(signature = (
    pressure, temperature, rho, dz, dp, rh, so4, no3_1, no3_2, nh4, nh3, hno3,
    *,
    dust1=None, dust2=None, dust3=None,
    om1=None, om2=None, bc1=None, bc2=None, soa1=None, soa2=None,
    ss1=None, ss2=None, ss3=None,
    ql=None, cloud_frac=None, precip_cov=None,
    flxr=None, flxs=None, flxrc=None, flxsc=None,
    aer_ph_in=None, cloud_ph_in=None, rain_ph_in=None,
    k_trop=None, frac_ca1=None, frac_ca2=None,
    dt=900.0, trop_offset=10,
    eqsam_constants=None, constants=None
))]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn physics_diagnose_eqsam4clim_ifs<'py>(
    py: Python<'py>,
    pressure: &Bound<'py, PyAny>,
    temperature: &Bound<'py, PyAny>,
    rho: &Bound<'py, PyAny>,
    dz: &Bound<'py, PyAny>,
    dp: &Bound<'py, PyAny>,
    rh: &Bound<'py, PyAny>,
    so4: &Bound<'py, PyAny>,
    no3_1: &Bound<'py, PyAny>,
    no3_2: &Bound<'py, PyAny>,
    nh4: &Bound<'py, PyAny>,
    nh3: &Bound<'py, PyAny>,
    hno3: &Bound<'py, PyAny>,
    dust1: Option<&Bound<'py, PyAny>>,
    dust2: Option<&Bound<'py, PyAny>>,
    dust3: Option<&Bound<'py, PyAny>>,
    om1: Option<&Bound<'py, PyAny>>,
    om2: Option<&Bound<'py, PyAny>>,
    bc1: Option<&Bound<'py, PyAny>>,
    bc2: Option<&Bound<'py, PyAny>>,
    soa1: Option<&Bound<'py, PyAny>>,
    soa2: Option<&Bound<'py, PyAny>>,
    ss1: Option<&Bound<'py, PyAny>>,
    ss2: Option<&Bound<'py, PyAny>>,
    ss3: Option<&Bound<'py, PyAny>>,
    ql: Option<&Bound<'py, PyAny>>,
    cloud_frac: Option<&Bound<'py, PyAny>>,
    precip_cov: Option<&Bound<'py, PyAny>>,
    flxr: Option<&Bound<'py, PyAny>>,
    flxs: Option<&Bound<'py, PyAny>>,
    flxrc: Option<&Bound<'py, PyAny>>,
    flxsc: Option<&Bound<'py, PyAny>>,
    aer_ph_in: Option<&Bound<'py, PyAny>>,
    cloud_ph_in: Option<&Bound<'py, PyAny>>,
    rain_ph_in: Option<&Bound<'py, PyAny>>,
    k_trop: Option<&Bound<'py, PyAny>>,
    frac_ca1: Option<&Bound<'py, PyAny>>,
    frac_ca2: Option<&Bound<'py, PyAny>>,
    dt: f64,
    trop_offset: usize,
    eqsam_constants: Option<&Bound<'py, PyAny>>,
    constants: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyDict>> {
    let ec = extract_eqsam4clim_constants(py, eqsam_constants)?;
    let tc = extract_constants(py, constants)?;
    let use_f32 = all_f32(
        py,
        &[
            pressure,
            temperature,
            rho,
            dz,
            dp,
            rh,
            so4,
            no3_1,
            no3_2,
            nh4,
            nh3,
            hno3,
        ],
        &[
            dust1,
            dust2,
            dust3,
            om1,
            om2,
            bc1,
            bc2,
            soa1,
            soa2,
            ss1,
            ss2,
            ss3,
            ql,
            cloud_frac,
            precip_cov,
            flxr,
            flxs,
            flxrc,
            flxsc,
            aer_ph_in,
            cloud_ph_in,
            rain_ph_in,
            frac_ca1,
            frac_ca2,
        ],
    );
    dispatch_f32_f64!(
        use_f32,
        run_eqsam4clim_ifs_typed,
        (
            py,
            pressure,
            temperature,
            rho,
            dz,
            dp,
            rh,
            so4,
            no3_1,
            no3_2,
            nh4,
            nh3,
            hno3,
            dust1,
            dust2,
            dust3,
            om1,
            om2,
            bc1,
            bc2,
            soa1,
            soa2,
            ss1,
            ss2,
            ss3,
            ql,
            cloud_frac,
            precip_cov,
            flxr,
            flxs,
            flxrc,
            flxsc,
            aer_ph_in,
            cloud_ph_in,
            rain_ph_in,
            k_trop,
            frac_ca1,
            frac_ca2,
            dt,
            trop_offset,
            ec,
            tc
        )
    )
}

// ---------------------------------------------------------------------------
// 3. `AER_VGRAV`
// ---------------------------------------------------------------------------

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn run_vgrav_typed<'py, T: FfiFloat>(
    py: Python<'py>,
    diameter: &Bound<'py, PyAny>,
    sigma: &Bound<'py, PyAny>,
    dvisc: &Bound<'py, PyAny>,
    mfpa: &Bound<'py, PyAny>,
    rho_p: &Bound<'py, PyAny>,
    moment: i32,
    dc: Option<RustDryDepositionConstants>,
    tc: Option<ThermodynamicConstants>,
) -> PyResult<Bound<'py, PyAny>> {
    let (shape, bufs) = borrow_req_typed::<T>(
        py,
        &[
            ("diameter", diameter),
            ("sigma", sigma),
            ("dvisc", dvisc),
            ("mfpa", mfpa),
            ("rho_p", rho_p),
        ],
    )?;
    let s = slices_of(&bufs);
    let out = detach_scoped(py, || {
        diagnose_aerosol_gravitational_settling_batch_with_constants(
            s[0],
            s[1],
            s[2],
            s[3],
            s[4],
            moment,
            tc.as_ref(),
            dc.as_ref(),
        )
    })
    .map_err(error_to_py)?;
    into_pyarray_dyn(py, out, &shape)
}

/// Evaluate OpenIFS CY50R1 `AER_VGRAV` gravitational settling velocity [m s-1].
#[pyfunction]
#[pyo3(signature = (diameter, sigma, dvisc, mfpa, rho_p, *, moment=3, drydep_constants=None, constants=None))]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn physics_diagnose_aerosol_gravitational_settling<'py>(
    py: Python<'py>,
    diameter: &Bound<'py, PyAny>,
    sigma: &Bound<'py, PyAny>,
    dvisc: &Bound<'py, PyAny>,
    mfpa: &Bound<'py, PyAny>,
    rho_p: &Bound<'py, PyAny>,
    moment: i32,
    drydep_constants: Option<&Bound<'py, PyAny>>,
    constants: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyAny>> {
    let dc = extract_drydep_constants(py, drydep_constants)?;
    let tc = extract_constants(py, constants)?;
    let use_f32 = all_f32(py, &[diameter, sigma, dvisc, mfpa, rho_p], &[]);
    dispatch_f32_f64!(
        use_f32,
        run_vgrav_typed,
        (py, diameter, sigma, dvisc, mfpa, rho_p, moment, dc, tc)
    )
}

// ---------------------------------------------------------------------------
// 4. `AER_DRYDEPVEL` / `AER_DRYDEPVELEM20` / `AER_DRYDEPVELZH14`
// ---------------------------------------------------------------------------

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn run_aer_drydep_typed<'py, T: FfiFloat>(
    py: Python<'py>,
    season_we: &Bound<'py, PyAny>,
    veg_zh: &Bound<'py, PyAny>,
    rho_p: &Bound<'py, PyAny>,
    wet_diameter: &Bound<'py, PyAny>,
    sigma: &Bound<'py, PyAny>,
    z0m: &Bound<'py, PyAny>,
    ustar: &Bound<'py, PyAny>,
    temperature: &Bound<'py, PyAny>,
    rho_air: &Bound<'py, PyAny>,
    veg_ifs: Option<&Bound<'py, PyAny>>,
    lai: Option<&Bound<'py, PyAny>>,
    dust_rebound: Option<&Bound<'py, PyAny>>,
    ra: Option<&Bound<'py, PyAny>>,
    scheme: AerosolDryDepScheme,
    dc: Option<RustDryDepositionConstants>,
    tc: Option<ThermodynamicConstants>,
) -> PyResult<Bound<'py, PyDict>> {
    let (shape, req) = borrow_req_typed::<T>(
        py,
        &[
            ("rho_p", rho_p),
            ("wet_diameter", wet_diameter),
            ("sigma", sigma),
            ("z0m", z0m),
            ("ustar", ustar),
            ("temperature", temperature),
            ("rho_air", rho_air),
        ],
    )?;
    let season_b = borrow_elem_shaped::<i32>(py, season_we, "season_we", "int32", &shape)?;
    let veg_zh_b = borrow_elem_shaped::<i32>(py, veg_zh, "veg_zh", "int32", &shape)?;
    let veg_ifs_b = borrow_opt_elem_shaped::<i32>(py, veg_ifs, "veg_ifs", "int32", &shape)?;
    let opt = borrow_opt_typed::<T>(
        py,
        &[("lai", lai), ("dust_rebound", dust_rebound), ("ra", ra)],
        &shape,
    )?;
    let r = slices_of(&req);
    let o = opt_slices_of(&opt);
    let season_s = season_b.as_slice();
    let veg_zh_s = veg_zh_b.as_slice();
    let veg_ifs_s = veg_ifs_b.as_ref().map(BufND::as_slice);
    let batch = detach_scoped(py, || {
        diagnose_aerosol_dry_deposition_velocity_batch_with_constants(
            season_s,
            veg_zh_s,
            r[0],
            r[1],
            r[2],
            r[3],
            r[4],
            r[5],
            r[6],
            veg_ifs_s,
            o[0],
            o[1],
            o[2],
            scheme,
            tc.as_ref(),
            dc.as_ref(),
        )
    })
    .map_err(error_to_py)?;
    box_dict(
        py,
        vec![
            ("surface_resistance", batch.surface_resistance),
            ("deposition_velocity", batch.deposition_velocity),
        ],
        &shape,
    )
}

/// Evaluate OpenIFS CY50R1 aerosol dry-deposition resistance & velocity.
#[pyfunction]
#[pyo3(signature = (
    season_we, veg_zh, rho_p, wet_diameter, sigma, z0m, ustar, temperature, rho_air,
    *,
    veg_ifs=None, lai=None, dust_rebound=None, ra=None, scheme=None,
    drydep_constants=None, constants=None
))]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn physics_diagnose_aerosol_dry_deposition_velocity<'py>(
    py: Python<'py>,
    season_we: &Bound<'py, PyAny>,
    veg_zh: &Bound<'py, PyAny>,
    rho_p: &Bound<'py, PyAny>,
    wet_diameter: &Bound<'py, PyAny>,
    sigma: &Bound<'py, PyAny>,
    z0m: &Bound<'py, PyAny>,
    ustar: &Bound<'py, PyAny>,
    temperature: &Bound<'py, PyAny>,
    rho_air: &Bound<'py, PyAny>,
    veg_ifs: Option<&Bound<'py, PyAny>>,
    lai: Option<&Bound<'py, PyAny>>,
    dust_rebound: Option<&Bound<'py, PyAny>>,
    ra: Option<&Bound<'py, PyAny>>,
    scheme: Option<&Bound<'py, PyAny>>,
    drydep_constants: Option<&Bound<'py, PyAny>>,
    constants: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyDict>> {
    let sch = parse_aer_drydep_scheme(scheme)?;
    let dc = extract_drydep_constants(py, drydep_constants)?;
    let tc = extract_constants(py, constants)?;
    let use_f32 = all_f32(
        py,
        &[rho_p, wet_diameter, sigma, z0m, ustar, temperature, rho_air],
        &[lai, dust_rebound, ra],
    );
    dispatch_f32_f64!(
        use_f32,
        run_aer_drydep_typed,
        (
            py,
            season_we,
            veg_zh,
            rho_p,
            wet_diameter,
            sigma,
            z0m,
            ustar,
            temperature,
            rho_air,
            veg_ifs,
            lai,
            dust_rebound,
            ra,
            sch,
            dc,
            tc
        )
    )
}

// ---------------------------------------------------------------------------
// 5. `DDR_WE_SEASON` / `DDR_ZH_SEASON` / `DDR_ZH_SEASONONE`
// ---------------------------------------------------------------------------

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn run_season_typed<'py, T: FfiFloat>(
    py: Python<'py>,
    lat: &Bound<'py, PyAny>,
    tile: &Bound<'py, PyAny>,
    veg_ifs: &Bound<'py, PyAny>,
    month: i32,
    day: i32,
    scheme: DryDepSeasonScheme,
    dc: Option<RustDryDepositionConstants>,
) -> PyResult<Bound<'py, PyDict>> {
    let (shape, req) = borrow_req_typed::<T>(py, &[("lat", lat)])?;
    let tile_b = borrow_elem_shaped::<i32>(py, tile, "tile", "int32", &shape)?;
    let veg_b = borrow_elem_shaped::<i32>(py, veg_ifs, "veg_ifs", "int32", &shape)?;
    let lat_s = req[0].as_slice();
    let tile_s = tile_b.as_slice();
    let veg_s = veg_b.as_slice();
    let b = detach_scoped(py, || {
        diagnose_drydep_season_landuse_batch_with_constants(
            lat_s,
            tile_s,
            veg_s,
            month,
            day,
            scheme,
            dc.as_ref(),
        )
    })
    .map_err(error_to_py)?;
    box_dict(
        py,
        vec![("season", b.season), ("veg_type", b.veg_type)],
        &shape,
    )
}

/// Evaluate OpenIFS CY50R1 `DDR_WE_SEASON` / `DDR_ZH_SEASON` / `DDR_ZH_SEASONONE`.
#[pyfunction]
#[pyo3(signature = (lat, tile, veg_ifs, *, month=6, day=15, scheme=None, drydep_constants=None))]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn physics_diagnose_drydep_season_landuse<'py>(
    py: Python<'py>,
    lat: &Bound<'py, PyAny>,
    tile: &Bound<'py, PyAny>,
    veg_ifs: &Bound<'py, PyAny>,
    month: i32,
    day: i32,
    scheme: Option<&Bound<'py, PyAny>>,
    drydep_constants: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyDict>> {
    let sch = parse_season_scheme(scheme)?;
    let dc = extract_drydep_constants(py, drydep_constants)?;
    let use_f32 = all_f32(py, &[lat], &[]);
    dispatch_f32_f64!(
        use_f32,
        run_season_typed,
        (py, lat, tile, veg_ifs, month, day, sch, dc)
    )
}

// ---------------------------------------------------------------------------
// 6. `DDR_LAMINAR_RES` / `DDR_LAMINAR_RES_GC`
// ---------------------------------------------------------------------------

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn run_laminar_typed<'py, T: FfiFloat>(
    py: Python<'py>,
    ustar: &Bound<'py, PyAny>,
    diffusivity_ratio: &Bound<'py, PyAny>,
    ts: Option<&Bound<'py, PyAny>>,
    pressure: Option<&Bound<'py, PyAny>>,
    molar_mass: Option<&Bound<'py, PyAny>>,
    scheme: LaminarResScheme,
    dc: Option<RustDryDepositionConstants>,
    tc: Option<ThermodynamicConstants>,
) -> PyResult<Bound<'py, PyAny>> {
    let (shape, req) = borrow_req_typed::<T>(
        py,
        &[("ustar", ustar), ("diffusivity_ratio", diffusivity_ratio)],
    )?;
    let opt = borrow_opt_typed::<T>(
        py,
        &[
            ("ts", ts),
            ("pressure", pressure),
            ("molar_mass", molar_mass),
        ],
        &shape,
    )?;
    let r = slices_of(&req);
    let o = opt_slices_of(&opt);
    let out = detach_scoped(py, || {
        diagnose_drydep_laminar_resistance_batch_with_constants(
            r[0],
            r[1],
            o[0],
            o[1],
            o[2],
            scheme,
            tc.as_ref(),
            dc.as_ref(),
        )
    })
    .map_err(error_to_py)?;
    into_pyarray_dyn(py, out, &shape)
}

/// Evaluate OpenIFS CY50R1 `DDR_LAMINAR_RES` or `DDR_LAMINAR_RES_GC`.
#[pyfunction]
#[pyo3(signature = (
    ustar, diffusivity_ratio,
    *,
    ts=None, pressure=None, molar_mass=None, scheme=None,
    drydep_constants=None, constants=None
))]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn physics_diagnose_drydep_laminar_resistance<'py>(
    py: Python<'py>,
    ustar: &Bound<'py, PyAny>,
    diffusivity_ratio: &Bound<'py, PyAny>,
    ts: Option<&Bound<'py, PyAny>>,
    pressure: Option<&Bound<'py, PyAny>>,
    molar_mass: Option<&Bound<'py, PyAny>>,
    scheme: Option<&Bound<'py, PyAny>>,
    drydep_constants: Option<&Bound<'py, PyAny>>,
    constants: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyAny>> {
    let sch = parse_laminar_scheme(scheme)?;
    let dc = extract_drydep_constants(py, drydep_constants)?;
    let tc = extract_constants(py, constants)?;
    let use_f32 = all_f32(py, &[ustar, diffusivity_ratio], &[ts, pressure, molar_mass]);
    dispatch_f32_f64!(
        use_f32,
        run_laminar_typed,
        (
            py,
            ustar,
            diffusivity_ratio,
            ts,
            pressure,
            molar_mass,
            sch,
            dc,
            tc
        )
    )
}

// ---------------------------------------------------------------------------
// 7. `DDR_SURF_RES1` / `DDR_SURF_RES_GC` / `DDR_SURF_RES_GC_V2`
// ---------------------------------------------------------------------------

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn run_surf_res_typed<'py, T: FfiFloat>(
    py: Python<'py>,
    ts: &Bound<'py, PyAny>,
    solar_rad: &Bound<'py, PyAny>,
    rsto: &Bound<'py, PyAny>,
    tile: &Bound<'py, PyAny>,
    tile_nowet: &Bound<'py, PyAny>,
    veg_type: &Bound<'py, PyAny>,
    species: &str,
    henry: f64,
    henry_exp: f64,
    diffusivity_ratio: f64,
    reactivity: f64,
    season_we: Option<&Bound<'py, PyAny>>,
    lai: Option<&Bound<'py, PyAny>>,
    cos_sza: Option<&Bound<'py, PyAny>>,
    molar_mass: f64,
    pressure: Option<&Bound<'py, PyAny>>,
    kchem_drydep: i32,
    scheme: SurfResScheme,
    dc: Option<RustDryDepositionConstants>,
    tc: Option<ThermodynamicConstants>,
) -> PyResult<Bound<'py, PyAny>> {
    let (shape, req) =
        borrow_req_typed::<T>(py, &[("ts", ts), ("solar_rad", solar_rad), ("rsto", rsto)])?;
    let tile_b = borrow_elem_shaped::<i32>(py, tile, "tile", "int32", &shape)?;
    let tnw_b = borrow_elem_shaped::<i32>(py, tile_nowet, "tile_nowet", "int32", &shape)?;
    let veg_b = borrow_elem_shaped::<i32>(py, veg_type, "veg_type", "int32", &shape)?;
    let sea_b = borrow_opt_elem_shaped::<i32>(py, season_we, "season_we", "int32", &shape)?;
    let opt = borrow_opt_typed::<T>(
        py,
        &[("lai", lai), ("cos_sza", cos_sza), ("pressure", pressure)],
        &shape,
    )?;
    let r = slices_of(&req);
    let o = opt_slices_of(&opt);
    let tile_s = tile_b.as_slice();
    let tnw_s = tnw_b.as_slice();
    let veg_s = veg_b.as_slice();
    let sea_s = sea_b.as_ref().map(BufND::as_slice);
    let out = detach_scoped(py, || {
        diagnose_drydep_surface_resistance_batch_with_constants(
            r[0],
            r[1],
            r[2],
            tile_s,
            tnw_s,
            veg_s,
            species,
            henry,
            henry_exp,
            diffusivity_ratio,
            reactivity,
            sea_s,
            o[0],
            o[1],
            molar_mass,
            o[2],
            kchem_drydep,
            scheme,
            tc.as_ref(),
            dc.as_ref(),
        )
    })
    .map_err(error_to_py)?;
    into_pyarray_dyn(py, out, &shape)
}

/// Evaluate OpenIFS CY50R1 `DDR_SURF_RES1`, `DDR_SURF_RES_GC`, or `DDR_SURF_RES_GC_V2`.
#[pyfunction]
#[pyo3(signature = (
    ts, solar_rad, rsto, tile, tile_nowet, veg_type,
    *,
    species="O3",
    henry=0.01,
    henry_exp=2300.0,
    diffusivity_ratio=1.6,
    reactivity=1.0,
    season_we=None,
    lai=None,
    cos_sza=None,
    molar_mass=0.048,
    pressure=None,
    kchem_drydep=3,
    scheme=None,
    drydep_constants=None,
    constants=None
))]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn physics_diagnose_drydep_surface_resistance<'py>(
    py: Python<'py>,
    ts: &Bound<'py, PyAny>,
    solar_rad: &Bound<'py, PyAny>,
    rsto: &Bound<'py, PyAny>,
    tile: &Bound<'py, PyAny>,
    tile_nowet: &Bound<'py, PyAny>,
    veg_type: &Bound<'py, PyAny>,
    species: &str,
    henry: f64,
    henry_exp: f64,
    diffusivity_ratio: f64,
    reactivity: f64,
    season_we: Option<&Bound<'py, PyAny>>,
    lai: Option<&Bound<'py, PyAny>>,
    cos_sza: Option<&Bound<'py, PyAny>>,
    molar_mass: f64,
    pressure: Option<&Bound<'py, PyAny>>,
    kchem_drydep: i32,
    scheme: Option<&Bound<'py, PyAny>>,
    drydep_constants: Option<&Bound<'py, PyAny>>,
    constants: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyAny>> {
    let sch = parse_surf_scheme(scheme)?;
    let dc = extract_drydep_constants(py, drydep_constants)?;
    let tc = extract_constants(py, constants)?;
    let use_f32 = all_f32(py, &[ts, solar_rad, rsto], &[lai, cos_sza, pressure]);
    dispatch_f32_f64!(
        use_f32,
        run_surf_res_typed,
        (
            py,
            ts,
            solar_rad,
            rsto,
            tile,
            tile_nowet,
            veg_type,
            species,
            henry,
            henry_exp,
            diffusivity_ratio,
            reactivity,
            season_we,
            lai,
            cos_sza,
            molar_mass,
            pressure,
            kchem_drydep,
            sch,
            dc,
            tc
        )
    )
}

// ---------------------------------------------------------------------------
// 8. `DEPVEL_WSL` / `DEPVEL_GC`
// ---------------------------------------------------------------------------

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn run_gas_drydep_typed<'py, T: FfiFloat>(
    py: Python<'py>,
    tile_fracs: &Bound<'py, PyAny>,
    lat: &Bound<'py, PyAny>,
    pcvl: &Bound<'py, PyAny>,
    pcvh: &Bound<'py, PyAny>,
    plail: &Bound<'py, PyAny>,
    plaih: &Bound<'py, PyAny>,
    ktvl: &Bound<'py, PyAny>,
    ktvh: &Bound<'py, PyAny>,
    pcrl: &Bound<'py, PyAny>,
    pcrh: &Bound<'py, PyAny>,
    pcrhs: &Bound<'py, PyAny>,
    ts: &Bound<'py, PyAny>,
    solar_rad: &Bound<'py, PyAny>,
    kclev: &Bound<'py, PyAny>,
    ustar: &Bound<'py, PyAny>,
    pressure: Option<&Bound<'py, PyAny>>,
    cos_sza: Option<&Bound<'py, PyAny>>,
    month: i32,
    species: &str,
    henry: f64,
    henry_exp: f64,
    diffusivity_ratio: f64,
    reactivity: f64,
    molar_mass: f64,
    kchem_drydep: i32,
    scheme: GasDryDepScheme,
    dc: Option<RustDryDepositionConstants>,
    tc: Option<ThermodynamicConstants>,
) -> PyResult<Bound<'py, PyAny>> {
    let (ktiles, ncol, tf_bufs) = borrow_2d_cols::<T>(py, &[("tile_fracs", tile_fracs)])?;
    let sfc_shape = [ncol];
    let lat_b = borrow_elem_shaped::<T>(py, lat, "lat", T::DTYPE_NAME, &sfc_shape)?;
    let pcvl_b = borrow_elem_shaped::<T>(py, pcvl, "pcvl", T::DTYPE_NAME, &sfc_shape)?;
    let pcvh_b = borrow_elem_shaped::<T>(py, pcvh, "pcvh", T::DTYPE_NAME, &sfc_shape)?;
    let plail_b = borrow_elem_shaped::<T>(py, plail, "plail", T::DTYPE_NAME, &sfc_shape)?;
    let plaih_b = borrow_elem_shaped::<T>(py, plaih, "plaih", T::DTYPE_NAME, &sfc_shape)?;
    let ktvl_b = borrow_elem_shaped::<u32>(py, ktvl, "ktvl", "uint32", &sfc_shape)?;
    let ktvh_b = borrow_elem_shaped::<u32>(py, ktvh, "ktvh", "uint32", &sfc_shape)?;
    let pcrl_b = borrow_elem_shaped::<T>(py, pcrl, "pcrl", T::DTYPE_NAME, &sfc_shape)?;
    let pcrh_b = borrow_elem_shaped::<T>(py, pcrh, "pcrh", T::DTYPE_NAME, &sfc_shape)?;
    let pcrhs_b = borrow_elem_shaped::<T>(py, pcrhs, "pcrhs", T::DTYPE_NAME, &sfc_shape)?;
    let ts_b = borrow_elem_shaped::<T>(py, ts, "ts", T::DTYPE_NAME, &sfc_shape)?;
    let fso_b = borrow_elem_shaped::<T>(py, solar_rad, "solar_rad", T::DTYPE_NAME, &sfc_shape)?;
    let kc_b = borrow_elem_shaped::<T>(py, kclev, "kclev", T::DTYPE_NAME, &sfc_shape)?;
    let ust_b = borrow_elem_shaped::<T>(py, ustar, "ustar", T::DTYPE_NAME, &sfc_shape)?;
    let opt = borrow_opt_typed::<T>(
        py,
        &[("pressure", pressure), ("cos_sza", cos_sza)],
        &sfc_shape,
    )?;
    let o = opt_slices_of(&opt);
    let tf_s = tf_bufs[0].as_slice();
    let lat_s = lat_b.as_slice();
    let pcvl_s = pcvl_b.as_slice();
    let pcvh_s = pcvh_b.as_slice();
    let plail_s = plail_b.as_slice();
    let plaih_s = plaih_b.as_slice();
    let ktvl_s = ktvl_b.as_slice();
    let ktvh_s = ktvh_b.as_slice();
    let pcrl_s = pcrl_b.as_slice();
    let pcrh_s = pcrh_b.as_slice();
    let pcrhs_s = pcrhs_b.as_slice();
    let ts_s = ts_b.as_slice();
    let fso_s = fso_b.as_slice();
    let kc_s = kc_b.as_slice();
    let ust_s = ust_b.as_slice();

    let out = detach_scoped(py, || {
        diagnose_gas_dry_deposition_velocity_batch_with_constants(
            tf_s,
            lat_s,
            pcvl_s,
            pcvh_s,
            plail_s,
            plaih_s,
            ktvl_s,
            ktvh_s,
            pcrl_s,
            pcrh_s,
            pcrhs_s,
            ts_s,
            fso_s,
            kc_s,
            ust_s,
            o[0],
            o[1],
            month,
            species,
            henry,
            henry_exp,
            diffusivity_ratio,
            reactivity,
            molar_mass,
            kchem_drydep,
            scheme,
            ktiles,
            ncol,
            tc.as_ref(),
            dc.as_ref(),
        )
    })
    .map_err(error_to_py)?;
    into_pyarray_dyn(py, out, &sfc_shape)
}

/// Evaluate OpenIFS CY50R1 `DEPVEL_WSL` or `DEPVEL_GC` gas dry-deposition velocity [m s-1].
#[pyfunction]
#[pyo3(signature = (
    tile_fracs, lat, pcvl, pcvh, plail, plaih, ktvl, ktvh,
    pcrl, pcrh, pcrhs, ts, solar_rad, kclev, ustar,
    *,
    pressure=None,
    cos_sza=None,
    month=6,
    species="O3",
    henry=0.01,
    henry_exp=2300.0,
    diffusivity_ratio=1.6,
    reactivity=1.0,
    molar_mass=0.048,
    kchem_drydep=2,
    scheme=None,
    drydep_constants=None,
    constants=None
))]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn physics_diagnose_gas_dry_deposition_velocity<'py>(
    py: Python<'py>,
    tile_fracs: &Bound<'py, PyAny>,
    lat: &Bound<'py, PyAny>,
    pcvl: &Bound<'py, PyAny>,
    pcvh: &Bound<'py, PyAny>,
    plail: &Bound<'py, PyAny>,
    plaih: &Bound<'py, PyAny>,
    ktvl: &Bound<'py, PyAny>,
    ktvh: &Bound<'py, PyAny>,
    pcrl: &Bound<'py, PyAny>,
    pcrh: &Bound<'py, PyAny>,
    pcrhs: &Bound<'py, PyAny>,
    ts: &Bound<'py, PyAny>,
    solar_rad: &Bound<'py, PyAny>,
    kclev: &Bound<'py, PyAny>,
    ustar: &Bound<'py, PyAny>,
    pressure: Option<&Bound<'py, PyAny>>,
    cos_sza: Option<&Bound<'py, PyAny>>,
    month: i32,
    species: &str,
    henry: f64,
    henry_exp: f64,
    diffusivity_ratio: f64,
    reactivity: f64,
    molar_mass: f64,
    kchem_drydep: i32,
    scheme: Option<&Bound<'py, PyAny>>,
    drydep_constants: Option<&Bound<'py, PyAny>>,
    constants: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyAny>> {
    let sch = parse_gas_scheme(scheme)?;
    let dc = extract_drydep_constants(py, drydep_constants)?;
    let tc = extract_constants(py, constants)?;
    let use_f32 = all_f32(
        py,
        &[
            tile_fracs, lat, pcvl, pcvh, plail, plaih, pcrl, pcrh, pcrhs, ts, solar_rad, kclev,
            ustar,
        ],
        &[pressure, cos_sza],
    );
    dispatch_f32_f64!(
        use_f32,
        run_gas_drydep_typed,
        (
            py,
            tile_fracs,
            lat,
            pcvl,
            pcvh,
            plail,
            plaih,
            ktvl,
            ktvh,
            pcrl,
            pcrh,
            pcrhs,
            ts,
            solar_rad,
            kclev,
            ustar,
            pressure,
            cos_sza,
            month,
            species,
            henry,
            henry_exp,
            diffusivity_ratio,
            reactivity,
            molar_mass,
            kchem_drydep,
            sch,
            dc,
            tc
        )
    )
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Eqsam4ClimConstants>()?;
    m.add_class::<DryDepositionConstants>()?;
    m.add_function(wrap_pyfunction!(physics_diagnose_eqsam4clim, m)?)?;
    m.add_function(wrap_pyfunction!(physics_diagnose_eqsam4clim_ifs, m)?)?;
    m.add_function(wrap_pyfunction!(
        physics_diagnose_aerosol_gravitational_settling,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        physics_diagnose_aerosol_dry_deposition_velocity,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(physics_diagnose_drydep_season_landuse, m)?)?;
    m.add_function(wrap_pyfunction!(
        physics_diagnose_drydep_laminar_resistance,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        physics_diagnose_drydep_surface_resistance,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        physics_diagnose_gas_dry_deposition_velocity,
        m
    )?)?;
    Ok(())
}
