//! PyO3 bindings for Pure-Rust ECMWF OpenIFS CY49R1 cloud overlap, cloud base/levels,
//! precipitation type, meteorological visibility, and coupled marine sea-fog diagnostics.

use std::collections::HashSet;

use fullpos_core::streaming::StreamingAccumulator;
use fullpos_core::ThermodynamicConstants;
use fullpos_physics::clouds_fog::{
    CloudFogConstants as RustCloudFogConstants, CloudOverlapScheme, DecorrLatMode,
    IcingConstants as RustIcingConstants, SeaFogBatch,
    StreamingCloudBaseAccumulator as RsStreamingCloudBaseAccumulator,
    StreamingCloudCoverAccumulator as RsStreamingCloudCoverAccumulator,
    StreamingSeaFogAccumulator as RsStreamingSeaFogAccumulator, VisibilityAlgorithm,
    VisibilityBatch, VisibilityThresholds as RustVisibilityThresholds,
};
use fullpos_physics::moist_thermo::MoistThermoConstants as RustMoistThermoConstants;
use numpy::Element;
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyTuple};

use crate::constants::extract_constants;
use crate::ffi::{
    borrow_nd_c, dispatch_f32_f64, extract_mapping_items, extract_opt_f64, extract_opt_u64,
    into_pyarray1, into_pyarray_dyn, type_name_str, unknown_key_err, value_err, BufND,
};
use crate::physics_dispatch::PhysicsDispatch;
use crate::{detach_scoped, error_to_py};

use super::physics_aerosol::{extract_aerosol_model, PyAerosolModel};
use super::{
    all_f32, borrow_2d_cols, borrow_opt_typed, borrow_req_one, borrow_req_typed, box_dict,
    extract_moist_constants, opt_slices_of, parse_enum_arg, slices_of, DualStreamAcc,
};

define_py_constants!(
    CloudFogConstants,
    RustCloudFogConstants,
    parse_cloud_fog_constants_mapping,
    extract_cloud_fog_constants,
    "Immutable, validated OpenIFS CY49R1 cloud overlap, cloud base/levels, precip type, visibility, and sea-fog constants.",
    [
        retahb,
        retamb,
        repsec,
        repclc,
        rdecorr_cf_km,
        decolat1_intercept_km,
        decolat1_slope_km_deg,
        rcadecor_km,
        rcbdecor_km,
        rbase0_m,
        cbase_cc_min,
        cbase_cwc_min,
        ceiling_cc_min,
        twetb_p_min_pa,
        precip_min_flux,
        precip_warm_rain_frac_min,
        precip_warm_sleet_frac_min,
        precip_toprfz_drizzle_frac_max,
        precip_toprfz_pellet_frac_min,
        precip_cold_rain_frac_thresh,
        ztw1,
        ztw2,
        ztw3,
        ztw4,
        ztw5,
        contrast_threshold,
        zlogneta,
        rayleigh_vis_max_m,
        obsfit_nd_liq_cm3,
        obsfit_gultepe_scale,
        obsfit_gultepe_exp,
        obsfit_ice_coeff,
        obsfit_snow_coeff,
        obsfit_snow_exp,
        obsfit_rain_coeff,
        obsfit_rain_exp,
        ifsrad_re_liq_um,
        ifsrad_de_ice_um,
        ifsrad_re_rain_um,
        ifsrad_de_snow_um,
        ifsrad_rsaswa,
        ifsrad_rsaswb,
        ifsrad_rsfua0,
        ifsrad_rsfua1,
        ifsrad_k_liq,
        ifsrad_k_ice,
        ifsrad_k_rain,
        ifsrad_k_snow,
        dense_fog_vis_m,
        fog_vis_m,
        mist_vis_m,
        fog_ql_min_kg_kg,
        fog_cc_min,
        fog_top_max_z_m,
        fog_rh_min,
        fog_t_td_max_k,
        fog_sst_inversion_k,
        lifted_stratus_max_base_m
    ]
);

define_py_constants!(
    IcingConstants,
    RustIcingConstants,
    parse_icing_constants_mapping,
    extract_icing_constants,
    "Immutable, validated OpenIFS CY50R1 `FPICING` aviation icing index constants.",
    [
        t_zero_c_k,
        t1_c,
        t2_c,
        t3_c,
        t4_c,
        rh_min_pct,
        eps_c,
        alpha1,
        alpha2,
        alpha3,
        beta1,
        beta2,
        beta3,
        gamma1,
        gamma2,
        gamma3,
        max_raw_index,
        output_scale
    ]
);

/// Koschmieder visibility regime thresholds [m] and visual contrast threshold.
#[pyclass(frozen, module = "fullpos._fullpos_rs")]
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct VisibilityThresholds {
    pub(crate) inner: RustVisibilityThresholds,
}

impl VisibilityThresholds {
    fn validate_inner(inner: &RustVisibilityThresholds) -> PyResult<()> {
        inner
            .to_cloud_fog_constants()
            .validate()
            .map_err(error_to_py)
    }

    fn apply_kwargs(
        mut inner: RustVisibilityThresholds,
        dense_fog_m: Option<&Bound<'_, PyAny>>,
        fog_m: Option<&Bound<'_, PyAny>>,
        mist_m: Option<&Bound<'_, PyAny>>,
        contrast_threshold: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        for (name, opt, slot) in [
            ("dense_fog_m", dense_fog_m, &mut inner.dense_fog_m),
            ("fog_m", fog_m, &mut inner.fog_m),
            ("mist_m", mist_m, &mut inner.mist_m),
            (
                "contrast_threshold",
                contrast_threshold,
                &mut inner.contrast_threshold,
            ),
        ] {
            if let Some(v) = extract_opt_f64(opt, name)? {
                *slot = v;
            }
        }
        Self::validate_inner(&inner)?;
        Ok(Self { inner })
    }
}

fn parse_visibility_thresholds_mapping(
    py: Python<'_>,
    mapping: &Bound<'_, PyAny>,
) -> PyResult<RustVisibilityThresholds> {
    const FIELDS: &[&str] = &["dense_fog_m", "fog_m", "mist_m", "contrast_threshold"];
    let items = extract_mapping_items(py, mapping, "VisibilityThresholds")?;
    let mut seen: HashSet<&'static str> = HashSet::with_capacity(FIELDS.len());
    let mut inner = RustVisibilityThresholds::default();
    for (k, v) in items {
        let (canon, slot): (&'static str, &mut f64) = match k.as_str() {
            "dense_fog_m" => ("dense_fog_m", &mut inner.dense_fog_m),
            "fog_m" => ("fog_m", &mut inner.fog_m),
            "mist_m" => ("mist_m", &mut inner.mist_m),
            "contrast_threshold" => ("contrast_threshold", &mut inner.contrast_threshold),
            _ => return Err(unknown_key_err("VisibilityThresholds", &k, FIELDS)),
        };
        if !seen.insert(canon) {
            return Err(PyValueError::new_err(format!(
                "duplicate VisibilityThresholds field {k:?}"
            )));
        }
        if let Some(parsed) = extract_opt_f64(Some(&v), canon)? {
            *slot = parsed;
        }
    }
    VisibilityThresholds::validate_inner(&inner)?;
    Ok(inner)
}

#[pymethods]
impl VisibilityThresholds {
    #[new]
    #[pyo3(signature = (*, dense_fog_m=None, fog_m=None, mist_m=None, contrast_threshold=None))]
    fn new(
        dense_fog_m: Option<&Bound<'_, PyAny>>,
        fog_m: Option<&Bound<'_, PyAny>>,
        mist_m: Option<&Bound<'_, PyAny>>,
        contrast_threshold: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        Self::apply_kwargs(
            RustVisibilityThresholds::default(),
            dense_fog_m,
            fog_m,
            mist_m,
            contrast_threshold,
        )
    }

    #[classmethod]
    fn from_mapping(
        cls: &Bound<'_, pyo3::types::PyType>,
        mapping: &Bound<'_, PyAny>,
    ) -> PyResult<Self> {
        Ok(Self {
            inner: parse_visibility_thresholds_mapping(cls.py(), mapping)?,
        })
    }

    #[getter]
    fn dense_fog_m(&self) -> f64 {
        self.inner.dense_fog_m
    }
    #[getter]
    fn fog_m(&self) -> f64 {
        self.inner.fog_m
    }
    #[getter]
    fn mist_m(&self) -> f64 {
        self.inner.mist_m
    }
    #[getter]
    fn contrast_threshold(&self) -> f64 {
        self.inner.contrast_threshold
    }
    #[getter]
    fn is_default(&self) -> bool {
        self.inner == RustVisibilityThresholds::default()
    }

    fn to_cloud_fog_constants(&self) -> CloudFogConstants {
        CloudFogConstants {
            inner: self.inner.to_cloud_fog_constants(),
        }
    }

    fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        d.set_item("dense_fog_m", self.inner.dense_fog_m)?;
        d.set_item("fog_m", self.inner.fog_m)?;
        d.set_item("mist_m", self.inner.mist_m)?;
        d.set_item("contrast_threshold", self.inner.contrast_threshold)?;
        Ok(d)
    }

    fn overrides<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let def = RustVisibilityThresholds::default();
        let d = PyDict::new(py);
        for (name, val, dval) in [
            ("dense_fog_m", self.inner.dense_fog_m, def.dense_fog_m),
            ("fog_m", self.inner.fog_m, def.fog_m),
            ("mist_m", self.inner.mist_m, def.mist_m),
            (
                "contrast_threshold",
                self.inner.contrast_threshold,
                def.contrast_threshold,
            ),
        ] {
            if val != dval {
                d.set_item(name, val)?;
            }
        }
        Ok(d)
    }

    #[pyo3(signature = (*, dense_fog_m=None, fog_m=None, mist_m=None, contrast_threshold=None))]
    fn replace(
        &self,
        dense_fog_m: Option<&Bound<'_, PyAny>>,
        fog_m: Option<&Bound<'_, PyAny>>,
        mist_m: Option<&Bound<'_, PyAny>>,
        contrast_threshold: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        Self::apply_kwargs(self.inner, dense_fog_m, fog_m, mist_m, contrast_threshold)
    }

    fn __repr__(&self) -> String {
        if self.is_default() {
            return "VisibilityThresholds()".to_string();
        }
        let def = RustVisibilityThresholds::default();
        let mut parts = Vec::new();
        for (name, val, dval) in [
            ("dense_fog_m", self.inner.dense_fog_m, def.dense_fog_m),
            ("fog_m", self.inner.fog_m, def.fog_m),
            ("mist_m", self.inner.mist_m, def.mist_m),
            (
                "contrast_threshold",
                self.inner.contrast_threshold,
                def.contrast_threshold,
            ),
        ] {
            if val != dval {
                parts.push(format!("{name}={val:?}"));
            }
        }
        format!("VisibilityThresholds({})", parts.join(", "))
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

fn extract_cloud_fog_or_thresholds(
    py: Python<'_>,
    obj: Option<&Bound<'_, PyAny>>,
) -> PyResult<Option<RustCloudFogConstants>> {
    if let Some(val) = obj.filter(|v| !v.is_none()) {
        if let Ok(vt) = val.extract::<PyRef<'_, VisibilityThresholds>>() {
            let cfc = vt.inner.to_cloud_fog_constants();
            return Ok((!cfc.is_default()).then_some(cfc));
        }
    }
    extract_cloud_fog_constants(py, obj)
}

fn parse_nonneg_idx(obj: &Bound<'_, PyAny>, name: &str) -> PyResult<usize> {
    let val = extract_opt_u64(Some(obj), name)?
        .ok_or_else(|| PyTypeError::new_err(format!("{name} must be a non-negative integer")))?;
    usize::try_from(val).map_err(|_| PyValueError::new_err(format!("{name} exceeds usize::MAX")))
}

fn parse_acc_f32(dtype: Option<&Bound<'_, PyAny>>) -> PyResult<bool> {
    let Some(obj) = dtype.filter(|v| !v.is_none()) else {
        return Ok(false);
    };
    let name: String = if let Ok(s) = obj.extract::<String>() {
        s
    } else if let Ok(attr) = obj.getattr("name") {
        attr.extract()?
    } else {
        return Err(PyTypeError::new_err(format!(
            "dtype must be 'float32' or 'float64', got {}",
            type_name_str(obj)
        )));
    };
    match name.trim().to_ascii_lowercase().as_str() {
        "float32" | "f32" => Ok(true),
        "float64" | "f64" => Ok(false),
        other => Err(PyValueError::new_err(format!(
            "unsupported dtype {other:?}; expected 'float32' or 'float64'"
        ))),
    }
}

fn parse_cloud_overlap_scheme(obj: Option<&Bound<'_, PyAny>>) -> PyResult<CloudOverlapScheme> {
    parse_enum_arg(
        obj,
        "scheme",
        CloudOverlapScheme::MaximumRandom,
        &[
            (0, CloudOverlapScheme::MaximumRandom),
            (1, CloudOverlapScheme::Maximum),
            (2, CloudOverlapScheme::Random),
            (3, CloudOverlapScheme::GeneralizedExponential),
        ],
        &[
            ("0", CloudOverlapScheme::MaximumRandom),
            ("maximum_random", CloudOverlapScheme::MaximumRandom),
            ("max_ran", CloudOverlapScheme::MaximumRandom),
            ("maxran", CloudOverlapScheme::MaximumRandom),
            ("1", CloudOverlapScheme::Maximum),
            ("maximum", CloudOverlapScheme::Maximum),
            ("max", CloudOverlapScheme::Maximum),
            ("2", CloudOverlapScheme::Random),
            ("random", CloudOverlapScheme::Random),
            ("ran", CloudOverlapScheme::Random),
            ("3", CloudOverlapScheme::GeneralizedExponential),
            (
                "generalized_exponential",
                CloudOverlapScheme::GeneralizedExponential,
            ),
            ("exp_ran", CloudOverlapScheme::GeneralizedExponential),
            (
                "exponential_random",
                CloudOverlapScheme::GeneralizedExponential,
            ),
            ("gen_exp", CloudOverlapScheme::GeneralizedExponential),
        ],
    )
}

fn parse_decorr_lat_mode(obj: Option<&Bound<'_, PyAny>>) -> PyResult<DecorrLatMode> {
    parse_enum_arg(
        obj,
        "decorr_lat_mode",
        DecorrLatMode::Constant,
        &[
            (0, DecorrLatMode::Constant),
            (1, DecorrLatMode::LinearLat),
            (2, DecorrLatMode::CosineSqLat),
        ],
        &[
            ("0", DecorrLatMode::Constant),
            ("constant", DecorrLatMode::Constant),
            ("const", DecorrLatMode::Constant),
            ("1", DecorrLatMode::LinearLat),
            ("linear_lat", DecorrLatMode::LinearLat),
            ("linear", DecorrLatMode::LinearLat),
            ("2", DecorrLatMode::CosineSqLat),
            ("cosine_sq_lat", DecorrLatMode::CosineSqLat),
            ("cosine_sq", DecorrLatMode::CosineSqLat),
            ("cos2", DecorrLatMode::CosineSqLat),
            ("cosine_squared", DecorrLatMode::CosineSqLat),
        ],
    )
}

fn parse_visibility_algorithm(obj: Option<&Bound<'_, PyAny>>) -> PyResult<VisibilityAlgorithm> {
    parse_enum_arg(
        obj,
        "algorithm",
        VisibilityAlgorithm::ObsFit,
        &[
            (0, VisibilityAlgorithm::ObsFit),
            (1, VisibilityAlgorithm::IfsRad),
        ],
        &[
            ("0", VisibilityAlgorithm::ObsFit),
            ("obs_fit", VisibilityAlgorithm::ObsFit),
            ("obsfit", VisibilityAlgorithm::ObsFit),
            ("obs", VisibilityAlgorithm::ObsFit),
            ("1", VisibilityAlgorithm::IfsRad),
            ("ifs_rad", VisibilityAlgorithm::IfsRad),
            ("ifsrad", VisibilityAlgorithm::IfsRad),
            ("ifs", VisibilityAlgorithm::IfsRad),
        ],
    )
}
fn borrow_chunk_slice<'py, T: PhysicsDispatch>(
    py: Python<'py>,
    obj: &Bound<'py, PyAny>,
    name: &str,
    cl: usize,
    ncol: usize,
) -> PyResult<BufND<'py, T>> {
    let buf = borrow_nd_c::<T>(py, obj, name, T::DTYPE_NAME)?;
    let sh = buf.shape();
    if sh.len() < 2 || sh[0] != cl || sh[1..].iter().product::<usize>() != ncol {
        return Err(value_err(format!(
            "{name} chunk shape {sh:?} does not match ({cl}, {ncol})"
        )));
    }
    Ok(buf)
}

fn borrow_chunk_list<'py, T: PhysicsDispatch>(
    py: Python<'py>,
    items: &[(&str, &Bound<'py, PyAny>)],
    cl: usize,
    ncol: usize,
) -> PyResult<Vec<BufND<'py, T>>> {
    items
        .iter()
        .map(|&(nm, ob)| borrow_chunk_slice::<T>(py, ob, nm, cl, ncol))
        .collect()
}

fn visibility_batch_to_py<'py, T: Element>(
    py: Python<'py>,
    res: VisibilityBatch<T>,
    shape: &[usize],
) -> PyResult<Bound<'py, PyDict>> {
    let d = box_dict(
        py,
        vec![
            ("vis_all", res.vis_all),
            ("vis_aer", res.vis_aer),
            ("vis_cld", res.vis_cld),
            ("ext_hydrometeor", res.ext_hydrometeor),
            ("ext_rayleigh", res.ext_rayleigh),
        ],
        shape,
    )?;
    d.set_item("vis_regime", into_pyarray_dyn(py, res.vis_regime, shape)?)?;
    Ok(d)
}

fn sea_fog_batch_to_py<'py, T: Element>(
    py: Python<'py>,
    res: SeaFogBatch<T>,
    ncol: usize,
) -> PyResult<Bound<'py, PyDict>> {
    let d = box_dict(
        py,
        vec![
            ("vis_all_sfc", res.vis_all_sfc),
            ("vis_cld_sfc", res.vis_cld_sfc),
            ("ql_sfc", res.ql_sfc),
            ("cc_sfc", res.cc_sfc),
            ("fog_base_z_m", res.fog_base_z_m),
            ("fog_top_z_m", res.fog_top_z_m),
            ("fog_depth_m", res.fog_depth_m),
            ("fog_lwp_kg_m2", res.fog_lwp_kg_m2),
            ("rh_sfc", res.rh_sfc),
            ("t_td_sfc_k", res.t_td_sfc_k),
            ("t_sfc_minus_sst_k", res.t_sfc_minus_sst_k),
        ],
        &[ncol],
    )?;
    d.set_item("sea_fog_regime", into_pyarray1(py, res.sea_fog_regime))?;
    Ok(d)
}

#[allow(clippy::too_many_arguments)]
fn init_cloud_cover_acc<T: PhysicsDispatch>(
    py: Python<'_>,
    nlev: usize,
    ncol: usize,
    p_sfc: &Bound<'_, PyAny>,
    scheme: CloudOverlapScheme,
    decorr_lat_mode: DecorrLatMode,
    lat_rad: Option<&Bound<'_, PyAny>>,
    tc: Option<&ThermodynamicConstants>,
    cf: Option<&RustCloudFogConstants>,
) -> PyResult<RsStreamingCloudCoverAccumulator<T>> {
    let ps_b = borrow_req_one::<T>(py, "p_sfc", p_sfc, &[ncol])?;
    let lat_b = borrow_opt_typed::<T>(py, &[("lat_rad", lat_rad)], &[ncol])?;
    T::streaming_cloud_cover_new(
        nlev,
        ncol,
        ps_b.as_slice(),
        scheme,
        decorr_lat_mode,
        lat_b[0].as_ref().map(BufND::as_slice),
        tc,
        cf,
    )
    .map_err(error_to_py)
}

#[allow(clippy::too_many_arguments)]
fn feed_cloud_cover_acc<T: PhysicsDispatch>(
    py: Python<'_>,
    acc: &mut RsStreamingCloudCoverAccumulator<T>,
    ncol: usize,
    p_half_top: &Bound<'_, PyAny>,
    cc: &Bound<'_, PyAny>,
    p_mid: Option<&Bound<'_, PyAny>>,
    t: Option<&Bound<'_, PyAny>>,
    ks: usize,
    ke: usize,
) -> PyResult<bool> {
    let cl = ke.saturating_sub(ks);
    let ph = borrow_chunk_slice::<T>(py, p_half_top, "p_half_top", cl, ncol)?;
    let cc_b = borrow_chunk_slice::<T>(py, cc, "cc", cl, ncol)?;
    let pm_b = p_mid
        .filter(|v| !v.is_none())
        .map(|v| borrow_chunk_slice::<T>(py, v, "p_mid", cl, ncol))
        .transpose()?;
    let t_b = t
        .filter(|v| !v.is_none())
        .map(|v| borrow_chunk_slice::<T>(py, v, "t", cl, ncol))
        .transpose()?;
    let ph_s = ph.as_slice();
    let cc_s = cc_b.as_slice();
    let pm_s = pm_b.as_ref().map(BufND::as_slice);
    let t_s = t_b.as_ref().map(BufND::as_slice);
    detach_scoped(py, || {
        T::streaming_cloud_cover_feed_chunk(acc, ph_s, cc_s, pm_s, t_s, ks, ke)
    })
    .map_err(error_to_py)
}

/// Top-down streaming accumulator for CY49R1 `CLDPP` total/high/mid/low cloud cover.
#[pyclass(
    name = "StreamingCloudCoverAccumulator",
    module = "fullpos._fullpos_rs"
)]
pub(crate) struct StreamingCloudCoverAccumulator {
    inner:
        DualStreamAcc<RsStreamingCloudCoverAccumulator<f32>, RsStreamingCloudCoverAccumulator<f64>>,
    nlev: usize,
    ncol: usize,
}

impl_dual_stream_acc_common!(
    StreamingCloudCoverAccumulator,
    "top_down",
    |self, py, consume| {
        match_dual!(&mut self.inner, |acc| {
            let res =
                detach_scoped(py, || acc.finalize_with_consume(consume)).map_err(error_to_py)?;
            box_dict(
                py,
                vec![
                    ("tcc", res.tcc),
                    ("hcc", res.hcc),
                    ("mcc", res.mcc),
                    ("lcc", res.lcc),
                ],
                &[self.ncol],
            )
        })
    },
    {
        #[new]
        #[pyo3(signature = (nlev, ncol, p_sfc, *, scheme=None, decorr_lat_mode=None, lat_rad=None, constants=None, cloud_fog_constants=None, dtype=None))]
        #[allow(clippy::too_many_arguments)]
        fn new(
            py: Python<'_>,
            nlev: &Bound<'_, PyAny>,
            ncol: &Bound<'_, PyAny>,
            p_sfc: &Bound<'_, PyAny>,
            scheme: Option<&Bound<'_, PyAny>>,
            decorr_lat_mode: Option<&Bound<'_, PyAny>>,
            lat_rad: Option<&Bound<'_, PyAny>>,
            constants: Option<&Bound<'_, PyAny>>,
            cloud_fog_constants: Option<&Bound<'_, PyAny>>,
            dtype: Option<&Bound<'_, PyAny>>,
        ) -> PyResult<Self> {
            let nlev_u = parse_nonneg_idx(nlev, "nlev")?;
            let ncol_u = parse_nonneg_idx(ncol, "ncol")?;
            let scheme_e = parse_cloud_overlap_scheme(scheme)?;
            let dmode_e = parse_decorr_lat_mode(decorr_lat_mode)?;
            let use_f32 = parse_acc_f32(dtype)?;
            let tc = extract_constants(py, constants)?;
            let cf = extract_cloud_fog_or_thresholds(py, cloud_fog_constants)?;
            let inner = if use_f32 {
                DualStreamAcc::F32(init_cloud_cover_acc::<f32>(
                    py,
                    nlev_u,
                    ncol_u,
                    p_sfc,
                    scheme_e,
                    dmode_e,
                    lat_rad,
                    tc.as_ref(),
                    cf.as_ref(),
                )?)
            } else {
                DualStreamAcc::F64(init_cloud_cover_acc::<f64>(
                    py,
                    nlev_u,
                    ncol_u,
                    p_sfc,
                    scheme_e,
                    dmode_e,
                    lat_rad,
                    tc.as_ref(),
                    cf.as_ref(),
                )?)
            };
            Ok(Self {
                inner,
                nlev: nlev_u,
                ncol: ncol_u,
            })
        }

        #[pyo3(signature = (p_half_top, cc, k_start, k_stop, *, p_mid=None, t=None))]
        #[allow(clippy::too_many_arguments)]
        fn feed_chunk(
            &mut self,
            py: Python<'_>,
            p_half_top: &Bound<'_, PyAny>,
            cc: &Bound<'_, PyAny>,
            k_start: &Bound<'_, PyAny>,
            k_stop: &Bound<'_, PyAny>,
            p_mid: Option<&Bound<'_, PyAny>>,
            t: Option<&Bound<'_, PyAny>>,
        ) -> PyResult<bool> {
            let ks = parse_nonneg_idx(k_start, "k_start")?;
            let ke = parse_nonneg_idx(k_stop, "k_stop")?;
            match_dual!(&mut self.inner, |acc| feed_cloud_cover_acc(
                py, acc, self.ncol, p_half_top, cc, p_mid, t, ks, ke
            ))
        }
    }
);

fn init_cloud_base_acc<T: PhysicsDispatch>(
    py: Python<'_>,
    nlev: usize,
    ncol: usize,
    cbase_conv_m: Option<&Bound<'_, PyAny>>,
    tc: Option<&ThermodynamicConstants>,
    cf: Option<&RustCloudFogConstants>,
) -> PyResult<RsStreamingCloudBaseAccumulator<T>> {
    let mut acc = T::streaming_cloud_base_new(nlev, ncol, tc, cf).map_err(error_to_py)?;
    if let Some(cb) = cbase_conv_m.filter(|v| !v.is_none()) {
        let b = borrow_req_one::<T>(py, "cbase_conv_m", cb, &[ncol])?;
        T::streaming_cloud_base_set_convective_base(&mut acc, b.as_slice()).map_err(error_to_py)?;
    }
    Ok(acc)
}

#[allow(clippy::too_many_arguments)]
fn feed_cloud_base_acc<T: PhysicsDispatch>(
    py: Python<'_>,
    acc: &mut RsStreamingCloudBaseAccumulator<T>,
    ncol: usize,
    p: &Bound<'_, PyAny>,
    t: &Bound<'_, PyAny>,
    q: &Bound<'_, PyAny>,
    ql: &Bound<'_, PyAny>,
    qi: &Bound<'_, PyAny>,
    cc: &Bound<'_, PyAny>,
    geom: &Bound<'_, PyAny>,
    ks: usize,
    ke: usize,
) -> PyResult<bool> {
    let cl = ke.saturating_sub(ks);
    let bufs = borrow_chunk_list::<T>(
        py,
        &[
            ("p", p),
            ("t", t),
            ("q", q),
            ("ql", ql),
            ("qi", qi),
            ("cc", cc),
            ("geom", geom),
        ],
        cl,
        ncol,
    )?;
    let s = slices_of(&bufs);
    detach_scoped(py, || {
        T::streaming_cloud_base_feed_chunk(acc, s[0], s[1], s[2], s[3], s[4], s[5], s[6], ks, ke)
    })
    .map_err(error_to_py)
}

/// Bottom-up streaming accumulator for CY49R1 `DIAG_CLOUDS` cloud base, ceiling, and wet-bulb levels.
#[pyclass(
    name = "StreamingCloudBaseLevelsAccumulator",
    module = "fullpos._fullpos_rs"
)]
pub(crate) struct StreamingCloudBaseLevelsAccumulator {
    inner:
        DualStreamAcc<RsStreamingCloudBaseAccumulator<f32>, RsStreamingCloudBaseAccumulator<f64>>,
    nlev: usize,
    ncol: usize,
}

impl_dual_stream_acc_common!(
    StreamingCloudBaseLevelsAccumulator,
    "bottom_up",
    |self, py, consume| {
        match_dual!(&mut self.inner, |acc| {
            let res =
                detach_scoped(py, || acc.finalize_with_consume(consume)).map_err(error_to_py)?;
            box_dict(
                py,
                vec![
                    ("cbase_m", res.cbase_m),
                    ("ceiling_m", res.ceiling_m),
                    ("zero_deg_level_m", res.zero_deg_level_m),
                    ("minus10_deg_level_m", res.minus10_deg_level_m),
                    ("twetb_0c_level_m", res.twetb_0c_level_m),
                    ("twetb_1c_level_m", res.twetb_1c_level_m),
                ],
                &[self.ncol],
            )
        })
    },
    {
        #[new]
        #[pyo3(signature = (nlev, ncol, *, cbase_conv_m=None, constants=None, cloud_fog_constants=None, dtype=None))]
        fn new(
            py: Python<'_>,
            nlev: &Bound<'_, PyAny>,
            ncol: &Bound<'_, PyAny>,
            cbase_conv_m: Option<&Bound<'_, PyAny>>,
            constants: Option<&Bound<'_, PyAny>>,
            cloud_fog_constants: Option<&Bound<'_, PyAny>>,
            dtype: Option<&Bound<'_, PyAny>>,
        ) -> PyResult<Self> {
            let nlev_u = parse_nonneg_idx(nlev, "nlev")?;
            let ncol_u = parse_nonneg_idx(ncol, "ncol")?;
            let use_f32 = parse_acc_f32(dtype)?;
            let tc = extract_constants(py, constants)?;
            let cf = extract_cloud_fog_or_thresholds(py, cloud_fog_constants)?;
            let inner = if use_f32 {
                DualStreamAcc::F32(init_cloud_base_acc::<f32>(
                    py,
                    nlev_u,
                    ncol_u,
                    cbase_conv_m,
                    tc.as_ref(),
                    cf.as_ref(),
                )?)
            } else {
                DualStreamAcc::F64(init_cloud_base_acc::<f64>(
                    py,
                    nlev_u,
                    ncol_u,
                    cbase_conv_m,
                    tc.as_ref(),
                    cf.as_ref(),
                )?)
            };
            Ok(Self {
                inner,
                nlev: nlev_u,
                ncol: ncol_u,
            })
        }

        fn set_convective_base(
            &mut self,
            py: Python<'_>,
            cbase_conv_m: &Bound<'_, PyAny>,
        ) -> PyResult<()> {
            match &mut self.inner {
                DualStreamAcc::F32(acc) => {
                    let b = borrow_req_one::<f32>(py, "cbase_conv_m", cbase_conv_m, &[self.ncol])?;
                    acc.set_convective_base_f32(b.as_slice())
                        .map_err(error_to_py)
                }
                DualStreamAcc::F64(acc) => {
                    let b = borrow_req_one::<f64>(py, "cbase_conv_m", cbase_conv_m, &[self.ncol])?;
                    acc.set_convective_base_f64(b.as_slice())
                        .map_err(error_to_py)
                }
            }
        }

        #[allow(clippy::too_many_arguments)]
        fn feed_chunk(
            &mut self,
            py: Python<'_>,
            p: &Bound<'_, PyAny>,
            t: &Bound<'_, PyAny>,
            q: &Bound<'_, PyAny>,
            ql: &Bound<'_, PyAny>,
            qi: &Bound<'_, PyAny>,
            cc: &Bound<'_, PyAny>,
            geom: &Bound<'_, PyAny>,
            k_start: &Bound<'_, PyAny>,
            k_stop: &Bound<'_, PyAny>,
        ) -> PyResult<bool> {
            let ks = parse_nonneg_idx(k_start, "k_start")?;
            let ke = parse_nonneg_idx(k_stop, "k_stop")?;
            match_dual!(&mut self.inner, |acc| feed_cloud_base_acc(
                py, acc, self.ncol, p, t, q, ql, qi, cc, geom, ks, ke
            ))
        }
    }
);

#[allow(clippy::too_many_arguments)]
fn init_sea_fog_acc<T: PhysicsDispatch>(
    py: Python<'_>,
    nlev: usize,
    ncol: usize,
    alg: VisibilityAlgorithm,
    sst: Option<&Bound<'_, PyAny>>,
    aer_ext_sfc: Option<&Bound<'_, PyAny>>,
    eis: Option<&Bound<'_, PyAny>>,
    tc: Option<&ThermodynamicConstants>,
    mc: Option<&RustMoistThermoConstants>,
    cf: Option<&RustCloudFogConstants>,
) -> PyResult<RsStreamingSeaFogAccumulator<T>> {
    let mut acc = T::streaming_sea_fog_new(nlev, ncol, alg, tc, mc, cf).map_err(error_to_py)?;
    let b = borrow_opt_typed::<T>(
        py,
        &[("sst", sst), ("aer_ext_sfc", aer_ext_sfc), ("eis", eis)],
        &[ncol],
    )?;
    let s = opt_slices_of(&b);
    T::streaming_sea_fog_set_surface_context(&mut acc, s[0], s[1], s[2]).map_err(error_to_py)?;
    Ok(acc)
}

#[allow(clippy::too_many_arguments)]
fn feed_sea_fog_acc<T: PhysicsDispatch>(
    py: Python<'_>,
    acc: &mut RsStreamingSeaFogAccumulator<T>,
    ncol: usize,
    t: &Bound<'_, PyAny>,
    q: &Bound<'_, PyAny>,
    p: &Bound<'_, PyAny>,
    geom: &Bound<'_, PyAny>,
    ql: &Bound<'_, PyAny>,
    qi: &Bound<'_, PyAny>,
    qr: &Bound<'_, PyAny>,
    qs: &Bound<'_, PyAny>,
    cc: &Bound<'_, PyAny>,
    dp: Option<&Bound<'_, PyAny>>,
    ks: usize,
    ke: usize,
) -> PyResult<bool> {
    let cl = ke.saturating_sub(ks);
    let bufs = borrow_chunk_list::<T>(
        py,
        &[
            ("t", t),
            ("q", q),
            ("p", p),
            ("geom", geom),
            ("ql", ql),
            ("qi", qi),
            ("qr", qr),
            ("qs", qs),
            ("cc", cc),
        ],
        cl,
        ncol,
    )?;
    let dp_b = dp
        .filter(|v| !v.is_none())
        .map(|v| borrow_chunk_slice::<T>(py, v, "dp", cl, ncol))
        .transpose()?;
    let s = slices_of(&bufs);
    let dp_s = dp_b.as_ref().map(BufND::as_slice);
    detach_scoped(py, || {
        T::streaming_sea_fog_feed_chunk(
            acc, s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7], s[8], dp_s, ks, ke,
        )
    })
    .map_err(error_to_py)
}

/// Bottom-up streaming accumulator for coupled 4-layer marine sea-fog diagnostics.
#[pyclass(name = "StreamingSeaFogAccumulator", module = "fullpos._fullpos_rs")]
pub(crate) struct StreamingSeaFogAccumulator {
    inner: DualStreamAcc<RsStreamingSeaFogAccumulator<f32>, RsStreamingSeaFogAccumulator<f64>>,
    nlev: usize,
    ncol: usize,
}

impl_dual_stream_acc_common!(
    StreamingSeaFogAccumulator,
    "bottom_up",
    |self, py, consume| {
        match_dual!(&mut self.inner, |acc| {
            let res =
                detach_scoped(py, || acc.finalize_with_consume(consume)).map_err(error_to_py)?;
            sea_fog_batch_to_py(py, res, self.ncol)
        })
    },
    {
        #[new]
        #[pyo3(signature = (nlev, ncol, *, algorithm=None, sst=None, aer_ext_sfc=None, eis=None, constants=None, moist_constants=None, cloud_fog_constants=None, dtype=None))]
        #[allow(clippy::too_many_arguments)]
        fn new(
            py: Python<'_>,
            nlev: &Bound<'_, PyAny>,
            ncol: &Bound<'_, PyAny>,
            algorithm: Option<&Bound<'_, PyAny>>,
            sst: Option<&Bound<'_, PyAny>>,
            aer_ext_sfc: Option<&Bound<'_, PyAny>>,
            eis: Option<&Bound<'_, PyAny>>,
            constants: Option<&Bound<'_, PyAny>>,
            moist_constants: Option<&Bound<'_, PyAny>>,
            cloud_fog_constants: Option<&Bound<'_, PyAny>>,
            dtype: Option<&Bound<'_, PyAny>>,
        ) -> PyResult<Self> {
            let nlev_u = parse_nonneg_idx(nlev, "nlev")?;
            let ncol_u = parse_nonneg_idx(ncol, "ncol")?;
            let alg = parse_visibility_algorithm(algorithm)?;
            let use_f32 = parse_acc_f32(dtype)?;
            let tc = extract_constants(py, constants)?;
            let mc = extract_moist_constants(py, moist_constants)?;
            let cf = extract_cloud_fog_or_thresholds(py, cloud_fog_constants)?;
            let inner = if use_f32 {
                DualStreamAcc::F32(init_sea_fog_acc::<f32>(
                    py,
                    nlev_u,
                    ncol_u,
                    alg,
                    sst,
                    aer_ext_sfc,
                    eis,
                    tc.as_ref(),
                    mc.as_ref(),
                    cf.as_ref(),
                )?)
            } else {
                DualStreamAcc::F64(init_sea_fog_acc::<f64>(
                    py,
                    nlev_u,
                    ncol_u,
                    alg,
                    sst,
                    aer_ext_sfc,
                    eis,
                    tc.as_ref(),
                    mc.as_ref(),
                    cf.as_ref(),
                )?)
            };
            Ok(Self {
                inner,
                nlev: nlev_u,
                ncol: ncol_u,
            })
        }

        #[pyo3(signature = (*, sst=None, aer_ext_sfc=None, eis=None))]
        fn set_surface_context(
            &mut self,
            py: Python<'_>,
            sst: Option<&Bound<'_, PyAny>>,
            aer_ext_sfc: Option<&Bound<'_, PyAny>>,
            eis: Option<&Bound<'_, PyAny>>,
        ) -> PyResult<()> {
            match &mut self.inner {
                DualStreamAcc::F32(acc) => {
                    let b = borrow_opt_typed::<f32>(
                        py,
                        &[("sst", sst), ("aer_ext_sfc", aer_ext_sfc), ("eis", eis)],
                        &[self.ncol],
                    )?;
                    let s = opt_slices_of(&b);
                    acc.set_surface_context_f32(s[0], s[1], s[2])
                        .map_err(error_to_py)
                }
                DualStreamAcc::F64(acc) => {
                    let b = borrow_opt_typed::<f64>(
                        py,
                        &[("sst", sst), ("aer_ext_sfc", aer_ext_sfc), ("eis", eis)],
                        &[self.ncol],
                    )?;
                    let s = opt_slices_of(&b);
                    acc.set_surface_context_f64(s[0], s[1], s[2])
                        .map_err(error_to_py)
                }
            }
        }

        #[pyo3(signature = (t, q, p, geom, ql, qi, qr, qs, cc, k_start, k_stop, *, dp=None))]
        #[allow(clippy::too_many_arguments)]
        fn feed_chunk(
            &mut self,
            py: Python<'_>,
            t: &Bound<'_, PyAny>,
            q: &Bound<'_, PyAny>,
            p: &Bound<'_, PyAny>,
            geom: &Bound<'_, PyAny>,
            ql: &Bound<'_, PyAny>,
            qi: &Bound<'_, PyAny>,
            qr: &Bound<'_, PyAny>,
            qs: &Bound<'_, PyAny>,
            cc: &Bound<'_, PyAny>,
            k_start: &Bound<'_, PyAny>,
            k_stop: &Bound<'_, PyAny>,
            dp: Option<&Bound<'_, PyAny>>,
        ) -> PyResult<bool> {
            let ks = parse_nonneg_idx(k_start, "k_start")?;
            let ke = parse_nonneg_idx(k_stop, "k_stop")?;
            match_dual!(&mut self.inner, |acc| feed_sea_fog_acc(
                py, acc, self.ncol, t, q, p, geom, ql, qi, qr, qs, cc, dp, ks, ke
            ))
        }
    }
);

// ---------------------------------------------------------------------------
// Typed batch runners
// ---------------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
fn run_cloud_cover_typed<'py, T: PhysicsDispatch>(
    py: Python<'py>,
    p_half: &Bound<'py, PyAny>,
    cc: &Bound<'py, PyAny>,
    scheme: CloudOverlapScheme,
    decorr_lat_mode: DecorrLatMode,
    p_mid: Option<&Bound<'py, PyAny>>,
    t: Option<&Bound<'py, PyAny>>,
    lat_rad: Option<&Bound<'py, PyAny>>,
    tc: Option<ThermodynamicConstants>,
    cf: Option<RustCloudFogConstants>,
) -> PyResult<Bound<'py, PyDict>> {
    let (nlev, ncol, bufs) = borrow_2d_cols::<T>(py, &[("cc", cc)])?;
    let ph_b = borrow_nd_c::<T>(py, p_half, "p_half", T::DTYPE_NAME)?;
    if ph_b.shape() != [nlev + 1, ncol] {
        return Err(value_err(format!(
            "p_half shape {:?} does not match ({}, {ncol})",
            ph_b.shape(),
            nlev + 1
        )));
    }
    let opt3 = borrow_opt_typed::<T>(py, &[("p_mid", p_mid), ("t", t)], &[nlev, ncol])?;
    let opt1 = borrow_opt_typed::<T>(py, &[("lat_rad", lat_rad)], &[ncol])?;
    let (cc_s, ph_s) = (bufs[0].as_slice(), ph_b.as_slice());
    let (pm_s, t_s, lat_s) = (
        opt3[0].as_ref().map(BufND::as_slice),
        opt3[1].as_ref().map(BufND::as_slice),
        opt1[0].as_ref().map(BufND::as_slice),
    );
    let res = detach_scoped(py, || {
        T::diagnose_cloud_cover_batch_with_constants(
            ph_s,
            cc_s,
            nlev,
            ncol,
            scheme,
            decorr_lat_mode,
            pm_s,
            t_s,
            lat_s,
            tc.as_ref(),
            cf.as_ref(),
        )
    })
    .map_err(error_to_py)?;
    box_dict(
        py,
        vec![
            ("tcc", res.tcc),
            ("hcc", res.hcc),
            ("mcc", res.mcc),
            ("lcc", res.lcc),
        ],
        &[ncol],
    )
}

#[allow(clippy::too_many_arguments)]
fn run_cloud_base_typed<'py, T: PhysicsDispatch>(
    py: Python<'py>,
    p: &Bound<'py, PyAny>,
    t: &Bound<'py, PyAny>,
    q: &Bound<'py, PyAny>,
    ql: &Bound<'py, PyAny>,
    qi: &Bound<'py, PyAny>,
    cc: &Bound<'py, PyAny>,
    geom: &Bound<'py, PyAny>,
    cbase_conv_m: Option<&Bound<'py, PyAny>>,
    tc: Option<ThermodynamicConstants>,
    cf: Option<RustCloudFogConstants>,
) -> PyResult<Bound<'py, PyDict>> {
    let (nlev, ncol, bufs) = borrow_2d_cols::<T>(
        py,
        &[
            ("p", p),
            ("t", t),
            ("q", q),
            ("ql", ql),
            ("qi", qi),
            ("cc", cc),
            ("geom", geom),
        ],
    )?;
    let opt = borrow_opt_typed::<T>(py, &[("cbase_conv_m", cbase_conv_m)], &[ncol])?;
    let s = slices_of(&bufs);
    let cb_s = opt[0].as_ref().map(BufND::as_slice);
    let res = detach_scoped(py, || {
        T::diagnose_cloud_base_and_levels_batch_with_constants(
            s[0],
            s[1],
            s[2],
            s[3],
            s[4],
            s[5],
            s[6],
            nlev,
            ncol,
            cb_s,
            tc.as_ref(),
            cf.as_ref(),
        )
    })
    .map_err(error_to_py)?;
    box_dict(
        py,
        vec![
            ("cbase_m", res.cbase_m),
            ("ceiling_m", res.ceiling_m),
            ("zero_deg_level_m", res.zero_deg_level_m),
            ("minus10_deg_level_m", res.minus10_deg_level_m),
            ("twetb_0c_level_m", res.twetb_0c_level_m),
            ("twetb_1c_level_m", res.twetb_1c_level_m),
        ],
        &[ncol],
    )
}

#[allow(clippy::too_many_arguments)]
fn run_precip_type_typed<'py, T: PhysicsDispatch>(
    py: Python<'py>,
    fplcl: &Bound<'py, PyAny>,
    fplcn: &Bound<'py, PyAny>,
    fplsl: &Bound<'py, PyAny>,
    fplsn: &Bound<'py, PyAny>,
    rainfrac_toprfz: &Bound<'py, PyAny>,
    t2m: &Bound<'py, PyAny>,
    tc: Option<ThermodynamicConstants>,
    cf: Option<RustCloudFogConstants>,
) -> PyResult<Bound<'py, PyDict>> {
    let (shape, bufs) = borrow_req_typed::<T>(
        py,
        &[
            ("fplcl", fplcl),
            ("fplcn", fplcn),
            ("fplsl", fplsl),
            ("fplsn", fplsn),
            ("rainfrac_toprfz", rainfrac_toprfz),
            ("t2m", t2m),
        ],
    )?;
    let s = slices_of(&bufs);
    let res = detach_scoped(py, || {
        T::diagnose_precip_type_batch_with_constants(
            s[0],
            s[1],
            s[2],
            s[3],
            s[4],
            s[5],
            tc.as_ref(),
            cf.as_ref(),
        )
    })
    .map_err(error_to_py)?;
    let d = box_dict(
        py,
        vec![("freezing_rain_flux", res.freezing_rain_flux)],
        &shape,
    )?;
    d.set_item(
        "precip_type",
        into_pyarray_dyn(py, res.precip_type, &shape)?,
    )?;
    Ok(d)
}

#[allow(clippy::too_many_arguments)]
fn run_visibility_typed<'py, T: PhysicsDispatch>(
    py: Python<'py>,
    p: &Bound<'py, PyAny>,
    t: &Bound<'py, PyAny>,
    ql: &Bound<'py, PyAny>,
    qi: &Bound<'py, PyAny>,
    qr: &Bound<'py, PyAny>,
    qs: &Bound<'py, PyAny>,
    aer_ext: Option<&Bound<'py, PyAny>>,
    algorithm: VisibilityAlgorithm,
    tc: Option<ThermodynamicConstants>,
    cf: Option<RustCloudFogConstants>,
) -> PyResult<Bound<'py, PyDict>> {
    let (shape, bufs) = borrow_req_typed::<T>(
        py,
        &[
            ("p", p),
            ("t", t),
            ("ql", ql),
            ("qi", qi),
            ("qr", qr),
            ("qs", qs),
        ],
    )?;
    let opt = borrow_opt_typed::<T>(py, &[("aer_ext", aer_ext)], &shape)?;
    let s = slices_of(&bufs);
    let aer_s = opt[0].as_ref().map(BufND::as_slice);
    let res = detach_scoped(py, || {
        T::diagnose_visibility_batch_with_constants(
            s[0],
            s[1],
            s[2],
            s[3],
            s[4],
            s[5],
            aer_s,
            algorithm,
            tc.as_ref(),
            cf.as_ref(),
        )
    })
    .map_err(error_to_py)?;
    visibility_batch_to_py(py, res, &shape)
}

#[allow(clippy::too_many_arguments)]
fn run_visibility_model_typed<'py, T: PhysicsDispatch>(
    py: Python<'py>,
    p: &Bound<'py, PyAny>,
    t: &Bound<'py, PyAny>,
    ql: &Bound<'py, PyAny>,
    qi: &Bound<'py, PyAny>,
    qr: &Bound<'py, PyAny>,
    qs: &Bound<'py, PyAny>,
    rh: &Bound<'py, PyAny>,
    aer_mass_conc: &Bound<'py, PyAny>,
    algorithm: VisibilityAlgorithm,
    model: &PyAerosolModel,
    tc: Option<ThermodynamicConstants>,
    cf: Option<RustCloudFogConstants>,
) -> PyResult<Bound<'py, PyDict>> {
    let (shape, bufs) = borrow_req_typed::<T>(
        py,
        &[
            ("p", p),
            ("t", t),
            ("ql", ql),
            ("qi", qi),
            ("qr", qr),
            ("qs", qs),
            ("rh", rh),
            ("aer_mass_conc", aer_mass_conc),
        ],
    )?;
    let s = slices_of(&bufs);
    let tc_ref = tc.as_ref();
    let cf_ref = cf.as_ref();
    let res = detach_scoped(py, || match model {
        PyAerosolModel::Zero(mdl) => {
            T::diagnose_visibility_with_zero_aerosol_model_batch_with_constants(
                s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7], algorithm, mdl, tc_ref, cf_ref,
            )
        }
        PyAerosolModel::Cams(mdl) => {
            T::diagnose_visibility_with_cams_aerosol_model_batch_with_constants(
                s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7], algorithm, mdl, tc_ref, cf_ref,
            )
        }
    })
    .map_err(error_to_py)?;
    visibility_batch_to_py(py, res, &shape)
}

#[allow(clippy::too_many_arguments)]
fn run_sea_fog_typed<'py, T: PhysicsDispatch>(
    py: Python<'py>,
    t: &Bound<'py, PyAny>,
    q: &Bound<'py, PyAny>,
    p: &Bound<'py, PyAny>,
    geom: &Bound<'py, PyAny>,
    ql: &Bound<'py, PyAny>,
    qi: &Bound<'py, PyAny>,
    qr: &Bound<'py, PyAny>,
    qs: &Bound<'py, PyAny>,
    cc: &Bound<'py, PyAny>,
    p_half_or_dp: Option<&Bound<'py, PyAny>>,
    sst: Option<&Bound<'py, PyAny>>,
    aer_ext_sfc: Option<&Bound<'py, PyAny>>,
    eis: Option<&Bound<'py, PyAny>>,
    algorithm: VisibilityAlgorithm,
    tc: Option<ThermodynamicConstants>,
    mc: Option<RustMoistThermoConstants>,
    cf: Option<RustCloudFogConstants>,
) -> PyResult<Bound<'py, PyDict>> {
    let (nlev, ncol, bufs) = borrow_2d_cols::<T>(
        py,
        &[
            ("t", t),
            ("q", q),
            ("p", p),
            ("geom", geom),
            ("ql", ql),
            ("qi", qi),
            ("qr", qr),
            ("qs", qs),
            ("cc", cc),
        ],
    )?;
    let ph_dp_b = p_half_or_dp
        .filter(|v| !v.is_none())
        .map(|v| -> PyResult<BufND<'py, T>> {
            let b = borrow_nd_c::<T>(py, v, "p_half_or_dp", T::DTYPE_NAME)?;
            let sh = b.shape();
            if sh != [nlev, ncol] && sh != [nlev + 1, ncol] {
                return Err(value_err(format!(
                    "p_half_or_dp shape {sh:?} must match ({nlev}, {ncol}) or ({}, {ncol})",
                    nlev + 1
                )));
            }
            Ok(b)
        })
        .transpose()?;
    let opt2 = borrow_opt_typed::<T>(
        py,
        &[("sst", sst), ("aer_ext_sfc", aer_ext_sfc), ("eis", eis)],
        &[ncol],
    )?;
    let s = slices_of(&bufs);
    let ph_dp_s = ph_dp_b.as_ref().map(BufND::as_slice);
    let s2 = opt_slices_of(&opt2);
    let res = detach_scoped(py, || {
        T::diagnose_sea_fog_batch_with_constants(
            s[0],
            s[1],
            s[2],
            s[3],
            s[4],
            s[5],
            s[6],
            s[7],
            s[8],
            nlev,
            ncol,
            ph_dp_s,
            s2[0],
            s2[1],
            s2[2],
            algorithm,
            tc.as_ref(),
            mc.as_ref(),
            cf.as_ref(),
        )
    })
    .map_err(error_to_py)?;
    sea_fog_batch_to_py(py, res, ncol)
}

// ---------------------------------------------------------------------------
// Public PyO3 entry points
// ---------------------------------------------------------------------------

/// Diagnose CY49R1 `CLDPP` total, high, mid, and low cloud cover.
#[pyfunction]
#[pyo3(signature = (p_half, cc, *, scheme=None, decorr_lat_mode=None, p_mid=None, t=None, lat_rad=None, constants=None, cloud_fog_constants=None))]
#[allow(clippy::too_many_arguments)]
fn physics_diagnose_cloud_cover<'py>(
    py: Python<'py>,
    p_half: &Bound<'py, PyAny>,
    cc: &Bound<'py, PyAny>,
    scheme: Option<&Bound<'py, PyAny>>,
    decorr_lat_mode: Option<&Bound<'py, PyAny>>,
    p_mid: Option<&Bound<'py, PyAny>>,
    t: Option<&Bound<'py, PyAny>>,
    lat_rad: Option<&Bound<'py, PyAny>>,
    constants: Option<&Bound<'py, PyAny>>,
    cloud_fog_constants: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyDict>> {
    let scheme_e = parse_cloud_overlap_scheme(scheme)?;
    let dmode_e = parse_decorr_lat_mode(decorr_lat_mode)?;
    let tc = extract_constants(py, constants)?;
    let cf = extract_cloud_fog_or_thresholds(py, cloud_fog_constants)?;
    let use_f32 = all_f32(py, &[p_half, cc], &[p_mid, t, lat_rad]);
    dispatch_f32_f64!(
        use_f32,
        run_cloud_cover_typed,
        (py, p_half, cc, scheme_e, dmode_e, p_mid, t, lat_rad, tc, cf)
    )
}

/// Diagnose CY49R1 `DIAG_CLOUDS` cloud base, ceiling, freezing, and wet-bulb levels.
#[pyfunction]
#[pyo3(signature = (p, t, q, ql, qi, cc, geom, *, cbase_conv_m=None, constants=None, cloud_fog_constants=None))]
#[allow(clippy::too_many_arguments)]
fn physics_diagnose_cloud_base_and_levels<'py>(
    py: Python<'py>,
    p: &Bound<'py, PyAny>,
    t: &Bound<'py, PyAny>,
    q: &Bound<'py, PyAny>,
    ql: &Bound<'py, PyAny>,
    qi: &Bound<'py, PyAny>,
    cc: &Bound<'py, PyAny>,
    geom: &Bound<'py, PyAny>,
    cbase_conv_m: Option<&Bound<'py, PyAny>>,
    constants: Option<&Bound<'py, PyAny>>,
    cloud_fog_constants: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyDict>> {
    let tc = extract_constants(py, constants)?;
    let cf = extract_cloud_fog_or_thresholds(py, cloud_fog_constants)?;
    let use_f32 = all_f32(py, &[p, t, q, ql, qi, cc, geom], &[cbase_conv_m]);
    dispatch_f32_f64!(
        use_f32,
        run_cloud_base_typed,
        (py, p, t, q, ql, qi, cc, geom, cbase_conv_m, tc, cf)
    )
}

/// Diagnose CY49R1 `DIAG_CLOUDS` WMO code table 4.201 precipitation type and freezing-rain flux.
#[pyfunction]
#[pyo3(signature = (fplcl, fplcn, fplsl, fplsn, rainfrac_toprfz, t2m, *, constants=None, cloud_fog_constants=None))]
#[allow(clippy::too_many_arguments)]
fn physics_diagnose_precip_type<'py>(
    py: Python<'py>,
    fplcl: &Bound<'py, PyAny>,
    fplcn: &Bound<'py, PyAny>,
    fplsl: &Bound<'py, PyAny>,
    fplsn: &Bound<'py, PyAny>,
    rainfrac_toprfz: &Bound<'py, PyAny>,
    t2m: &Bound<'py, PyAny>,
    constants: Option<&Bound<'py, PyAny>>,
    cloud_fog_constants: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyDict>> {
    let tc = extract_constants(py, constants)?;
    let cf = extract_cloud_fog_or_thresholds(py, cloud_fog_constants)?;
    let use_f32 = all_f32(py, &[fplcl, fplcn, fplsl, fplsn, rainfrac_toprfz, t2m], &[]);
    dispatch_f32_f64!(
        use_f32,
        run_precip_type_typed,
        (py, fplcl, fplcn, fplsl, fplsn, rainfrac_toprfz, t2m, tc, cf)
    )
}

/// Diagnose CY49R1 `RADVIS` meteorological visibility with optional aerosol extinction `aer_ext`.
#[pyfunction]
#[pyo3(signature = (p, t, ql, qi, qr, qs, *, aer_ext=None, algorithm=None, constants=None, cloud_fog_constants=None))]
#[allow(clippy::too_many_arguments)]
fn physics_diagnose_visibility<'py>(
    py: Python<'py>,
    p: &Bound<'py, PyAny>,
    t: &Bound<'py, PyAny>,
    ql: &Bound<'py, PyAny>,
    qi: &Bound<'py, PyAny>,
    qr: &Bound<'py, PyAny>,
    qs: &Bound<'py, PyAny>,
    aer_ext: Option<&Bound<'py, PyAny>>,
    algorithm: Option<&Bound<'py, PyAny>>,
    constants: Option<&Bound<'py, PyAny>>,
    cloud_fog_constants: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyDict>> {
    let alg = parse_visibility_algorithm(algorithm)?;
    let tc = extract_constants(py, constants)?;
    let cf = extract_cloud_fog_or_thresholds(py, cloud_fog_constants)?;
    let use_f32 = all_f32(py, &[p, t, ql, qi, qr, qs], &[aer_ext]);
    dispatch_f32_f64!(
        use_f32,
        run_visibility_typed,
        (py, p, t, ql, qi, qr, qs, aer_ext, alg, tc, cf)
    )
}

/// Diagnose CY49R1 `RADVIS` meteorological visibility with inline hygroscopic aerosol extinction model.
#[pyfunction]
#[pyo3(signature = (p, t, ql, qi, qr, qs, rh, aer_mass_conc, *, algorithm=None, aerosol_model=None, constants=None, cloud_fog_constants=None))]
#[allow(clippy::too_many_arguments)]
fn physics_diagnose_visibility_with_aerosol_model<'py>(
    py: Python<'py>,
    p: &Bound<'py, PyAny>,
    t: &Bound<'py, PyAny>,
    ql: &Bound<'py, PyAny>,
    qi: &Bound<'py, PyAny>,
    qr: &Bound<'py, PyAny>,
    qs: &Bound<'py, PyAny>,
    rh: &Bound<'py, PyAny>,
    aer_mass_conc: &Bound<'py, PyAny>,
    algorithm: Option<&Bound<'py, PyAny>>,
    aerosol_model: Option<&Bound<'py, PyAny>>,
    constants: Option<&Bound<'py, PyAny>>,
    cloud_fog_constants: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyDict>> {
    let alg = parse_visibility_algorithm(algorithm)?;
    let model = extract_aerosol_model(py, aerosol_model)?;
    let tc = extract_constants(py, constants)?;
    let cf = extract_cloud_fog_or_thresholds(py, cloud_fog_constants)?;
    let use_f32 = all_f32(py, &[p, t, ql, qi, qr, qs, rh, aer_mass_conc], &[]);
    dispatch_f32_f64!(
        use_f32,
        run_visibility_model_typed,
        (
            py,
            p,
            t,
            ql,
            qi,
            qr,
            qs,
            rh,
            aer_mass_conc,
            alg,
            &model,
            tc,
            cf
        )
    )
}

/// Diagnose coupled 4-layer marine sea-fog regimes and boundary-layer LWP/depth.
#[pyfunction]
#[pyo3(signature = (t, q, p, geom, ql, qi, qr, qs, cc, *, p_half_or_dp=None, sst=None, aer_ext_sfc=None, eis=None, algorithm=None, constants=None, moist_constants=None, cloud_fog_constants=None))]
#[allow(clippy::too_many_arguments)]
fn physics_diagnose_sea_fog<'py>(
    py: Python<'py>,
    t: &Bound<'py, PyAny>,
    q: &Bound<'py, PyAny>,
    p: &Bound<'py, PyAny>,
    geom: &Bound<'py, PyAny>,
    ql: &Bound<'py, PyAny>,
    qi: &Bound<'py, PyAny>,
    qr: &Bound<'py, PyAny>,
    qs: &Bound<'py, PyAny>,
    cc: &Bound<'py, PyAny>,
    p_half_or_dp: Option<&Bound<'py, PyAny>>,
    sst: Option<&Bound<'py, PyAny>>,
    aer_ext_sfc: Option<&Bound<'py, PyAny>>,
    eis: Option<&Bound<'py, PyAny>>,
    algorithm: Option<&Bound<'py, PyAny>>,
    constants: Option<&Bound<'py, PyAny>>,
    moist_constants: Option<&Bound<'py, PyAny>>,
    cloud_fog_constants: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyDict>> {
    let alg = parse_visibility_algorithm(algorithm)?;
    let tc = extract_constants(py, constants)?;
    let mc = extract_moist_constants(py, moist_constants)?;
    let cf = extract_cloud_fog_or_thresholds(py, cloud_fog_constants)?;
    let use_f32 = all_f32(
        py,
        &[t, q, p, geom, ql, qi, qr, qs, cc],
        &[p_half_or_dp, sst, aer_ext_sfc, eis],
    );
    dispatch_f32_f64!(
        use_f32,
        run_sea_fog_typed,
        (
            py,
            t,
            q,
            p,
            geom,
            ql,
            qi,
            qr,
            qs,
            cc,
            p_half_or_dp,
            sst,
            aer_ext_sfc,
            eis,
            alg,
            tc,
            mc,
            cf
        )
    )
}

#[inline(never)]
fn run_icing_typed<'py, T: PhysicsDispatch>(
    py: Python<'py>,
    temperature: &Bound<'py, PyAny>,
    relative_humidity: &Bound<'py, PyAny>,
    rh_in_percent: bool,
    ic: Option<RustIcingConstants>,
) -> PyResult<Bound<'py, PyAny>> {
    let (shape, bufs) = borrow_req_typed::<T>(
        py,
        &[
            ("temperature", temperature),
            ("relative_humidity", relative_humidity),
        ],
    )?;
    let s = slices_of(&bufs);
    let out = detach_scoped(py, || {
        T::diagnose_icing_batch_with_constants(s[0], s[1], rh_in_percent, ic.as_ref())
    })
    .map_err(error_to_py)?;
    into_pyarray_dyn(py, out, &shape)
}

/// Diagnose OpenIFS CY50R1 `FPICING` aviation icing index (`[0, 100]`).
#[pyfunction]
#[pyo3(signature = (temperature, relative_humidity, rh_in_percent=false, icing_constants=None))]
#[inline(never)]
fn physics_diagnose_icing<'py>(
    py: Python<'py>,
    temperature: &Bound<'py, PyAny>,
    relative_humidity: &Bound<'py, PyAny>,
    rh_in_percent: bool,
    icing_constants: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyAny>> {
    let ic = extract_icing_constants(py, icing_constants)?;
    let use_f32 = all_f32(py, &[temperature, relative_humidity], &[]);
    dispatch_f32_f64!(
        use_f32,
        run_icing_typed,
        (py, temperature, relative_humidity, rh_in_percent, ic)
    )
}

pub(crate) fn register_physics_clouds_fog(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<CloudFogConstants>()?;
    m.add_class::<IcingConstants>()?;
    m.add_class::<VisibilityThresholds>()?;
    m.add_class::<StreamingCloudCoverAccumulator>()?;
    m.add_class::<StreamingCloudBaseLevelsAccumulator>()?;
    m.add_class::<StreamingSeaFogAccumulator>()?;
    m.add_function(wrap_pyfunction!(physics_diagnose_cloud_cover, m)?)?;
    m.add_function(wrap_pyfunction!(physics_diagnose_cloud_base_and_levels, m)?)?;
    m.add_function(wrap_pyfunction!(physics_diagnose_precip_type, m)?)?;
    m.add_function(wrap_pyfunction!(physics_diagnose_visibility, m)?)?;
    m.add_function(wrap_pyfunction!(
        physics_diagnose_visibility_with_aerosol_model,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(physics_diagnose_sea_fog, m)?)?;
    m.add_function(wrap_pyfunction!(physics_diagnose_icing, m)?)?;
    Ok(())
}
