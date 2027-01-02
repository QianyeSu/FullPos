//! PyO3 constant bundles for OpenIFS CY50R1 Météo-France visibility/precip,
//! ACRANEB/ACRANEB2 cloud optics, and McICA subcolumn generation.

use fullpos_physics::cloud_optics::{
    Acraneb2CloudOpticsConstants as RustAcraneb2CloudOpticsConstants,
    AcranebCloudOpticsConstants as RustAcranebCloudOpticsConstants,
};
use fullpos_physics::mcica::McicaConstants as RustMcicaConstants;
use fullpos_physics::meteofrance_diag::{
    MeteoFrancePrecipConstants as RustMeteoFrancePrecipConstants,
    MeteoFranceVisibilityConstants as RustMeteoFranceVisibilityConstants,
};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyTuple};

use crate::const_desc::{
    const_ref_to_py, py_const_eq_opt, py_const_overrides_mixed, py_const_parse_kwargs_mixed,
    py_const_parse_mapping_mixed, py_const_reduce, py_const_repr_mixed, py_const_to_dict_mixed,
    ConstKind, ConstOwned, ConstRef,
};
use crate::error_to_py;

// ---------------------------------------------------------------------------
// 1. MeteoFranceVisibilityConstants (all-f64 with arome() / arpege() presets)
// ---------------------------------------------------------------------------

define_py_constants!(
    MeteoFranceVisibilityConstants,
    RustMeteoFranceVisibilityConstants,
    parse_mf_vis_mapping,
    extract_mf_vis_constants,
    "Immutable, validated Météo-France `TDVISI` (`SUDVISI`) visibility constants.",
    [
        hvisi,
        coef_cm1,
        coef_cm2,
        coef_cm3,
        coef_cm4,
        coef_rm1,
        coef_rm2,
        coef_im1,
        coef_im2,
        coef_sm1,
        coef_sm2,
        coef_gm1,
        coef_gm2,
        koschmieder_contrast,
        visibility_min_m,
        visibility_max_m,
        clear_air_beta_km,
    ];
    #[classmethod]
    fn arome(_cls: &Bound<'_, pyo3::types::PyType>) -> Self {
        Self {
            inner: RustMeteoFranceVisibilityConstants::arome(),
        }
    }

    #[classmethod]
    fn arpege(_cls: &Bound<'_, pyo3::types::PyType>) -> Self {
        Self {
            inner: RustMeteoFranceVisibilityConstants::arpege(),
        }
    }
);

// ---------------------------------------------------------------------------
// 2-5. Mixed-type constant bundles via static descriptor tables
// ---------------------------------------------------------------------------

macro_rules! mixed_kind {
    (f64) => {
        ConstKind::F64
    };
    (i32) => {
        ConstKind::I32
    };
    (u16) => {
        ConstKind::U16
    };
    (bool) => {
        ConstKind::Bool
    };
    (u16x11) => {
        ConstKind::U16Arr11
    };
    (vec2) => {
        ConstKind::F64Arr2
    };
    (mat2x3) => {
        ConstKind::Mat2x3
    };
    (mat2x4) => {
        ConstKind::Mat2x4
    };
    (mat2x6) => {
        ConstKind::Mat2x6
    };
}

macro_rules! mixed_ref_expr {
    (f64, $v:expr) => {
        ConstRef::F64(*$v)
    };
    (i32, $v:expr) => {
        ConstRef::I32(*$v)
    };
    (u16, $v:expr) => {
        ConstRef::U16(*$v)
    };
    (bool, $v:expr) => {
        ConstRef::Bool(*$v)
    };
    (u16x11, $v:expr) => {
        ConstRef::U16Arr11($v)
    };
    (vec2, $v:expr) => {
        ConstRef::F64Slice($v)
    };
    (mat2x3, $v:expr) => {
        ConstRef::Mat2(&$v[0], &$v[1])
    };
    (mat2x4, $v:expr) => {
        ConstRef::Mat2(&$v[0], &$v[1])
    };
    (mat2x6, $v:expr) => {
        ConstRef::Mat2(&$v[0], &$v[1])
    };
}

macro_rules! mixed_set_stmt {
    (f64, $dst:expr, $val:expr) => {
        if let ConstOwned::F64(x) = $val {
            $dst = x;
        }
    };
    (i32, $dst:expr, $val:expr) => {
        if let ConstOwned::I32(x) = $val {
            $dst = x;
        }
    };
    (u16, $dst:expr, $val:expr) => {
        if let ConstOwned::U16(x) = $val {
            $dst = x;
        }
    };
    (bool, $dst:expr, $val:expr) => {
        if let ConstOwned::Bool(x) = $val {
            $dst = x;
        }
    };
    (u16x11, $dst:expr, $val:expr) => {
        if let ConstOwned::U16Arr11(x) = $val {
            $dst = x;
        }
    };
    (vec2, $dst:expr, $val:expr) => {
        if let ConstOwned::F64Arr2(x) = $val {
            $dst = x;
        }
    };
    (mat2x3, $dst:expr, $val:expr) => {
        if let ConstOwned::Mat2x3(x) = $val {
            $dst = x;
        }
    };
    (mat2x4, $dst:expr, $val:expr) => {
        if let ConstOwned::Mat2x4(x) = $val {
            $dst = x;
        }
    };
    (mat2x6, $dst:expr, $val:expr) => {
        if let ConstOwned::Mat2x6(x) = $val {
            $dst = x;
        }
    };
}

macro_rules! define_mixed_py_constants {
    (
        $PyName:ident,
        $RustName:ident,
        $parse_fn:ident,
        $extract_fn:ident,
        $doc:literal,
        [$($field:ident : $tag:ident),+ $(,)?]
    ) => {
        #[doc = $doc]
        #[pyclass(frozen, module = "fullpos._fullpos_rs")]
        #[derive(Debug, Clone, Copy, PartialEq)]
        pub(crate) struct $PyName {
            pub(crate) inner: $RustName,
        }

        impl $PyName {
            const NAMES: &'static [&'static str] = &[$(stringify!($field)),+];
            const KINDS: &'static [ConstKind] = &[$(mixed_kind!($tag)),+];

            fn to_refs(c: &$RustName) -> [ConstRef<'_>; Self::NAMES.len()] {
                [$(mixed_ref_expr!($tag, &c.$field)),+]
            }

            fn set_field(c: &mut $RustName, idx: usize, val: ConstOwned) {
                let mut i = 0usize;
                $(
                    if idx == i {
                        mixed_set_stmt!($tag, c.$field, val);
                        return;
                    }
                    i += 1;
                )+
                let _ = i;
            }

            fn apply_kwargs(
                mut inner: $RustName,
                kwargs: Option<&Bound<'_, PyDict>>,
            ) -> PyResult<Self> {
                py_const_parse_kwargs_mixed(
                    stringify!($PyName),
                    kwargs,
                    Self::NAMES,
                    Self::KINDS,
                    &mut |i, val| Self::set_field(&mut inner, i, val),
                )?;
                inner.validate().map_err(error_to_py)?;
                Ok(Self { inner })
            }
        }

        pub(crate) fn $parse_fn(
            py: Python<'_>,
            mapping: &Bound<'_, PyAny>,
        ) -> PyResult<$RustName> {
            let mut inner = $RustName::default();
            py_const_parse_mapping_mixed(
                py,
                stringify!($PyName),
                mapping,
                $PyName::NAMES,
                $PyName::KINDS,
                &mut |i, val| $PyName::set_field(&mut inner, i, val),
            )?;
            inner.validate().map_err(error_to_py)?;
            Ok(inner)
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
            let parsed = $parse_fn(py, val)?;
            Ok((!parsed.is_default()).then_some(parsed))
        }

        #[pymethods]
        impl $PyName {
            #[new]
            #[pyo3(signature = (**kwargs))]
            fn new(kwargs: Option<&Bound<'_, PyDict>>) -> PyResult<Self> {
                Self::apply_kwargs($RustName::default(), kwargs)
            }

            #[classmethod]
            fn from_mapping(
                cls: &Bound<'_, pyo3::types::PyType>,
                mapping: &Bound<'_, PyAny>,
            ) -> PyResult<Self> {
                Ok(Self {
                    inner: $parse_fn(cls.py(), mapping)?,
                })
            }

            $(
                #[getter]
                fn $field<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
                    const_ref_to_py(py, mixed_ref_expr!($tag, &self.inner.$field))
                }
            )+

            #[getter]
            fn is_default(&self) -> bool {
                self.inner.is_default()
            }

            fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
                py_const_to_dict_mixed(py, Self::NAMES, &Self::to_refs(&self.inner))
            }

            fn overrides<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
                let def = $RustName::default();
                py_const_overrides_mixed(
                    py,
                    Self::NAMES,
                    &Self::to_refs(&self.inner),
                    &Self::to_refs(&def),
                )
            }

            #[pyo3(signature = (**kwargs))]
            fn replace(&self, kwargs: Option<&Bound<'_, PyDict>>) -> PyResult<Self> {
                Self::apply_kwargs(self.inner, kwargs)
            }

            fn __repr__(&self) -> String {
                let def = $RustName::default();
                py_const_repr_mixed(
                    stringify!($PyName),
                    self.inner.is_default(),
                    Self::NAMES,
                    &Self::to_refs(&self.inner),
                    &Self::to_refs(&def),
                )
            }

            fn __eq__(&self, other: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
                let eq = other
                    .extract::<PyRef<'_, Self>>()
                    .ok()
                    .map(|rhs| self.inner == rhs.inner);
                py_const_eq_opt(other.py(), eq)
            }

            fn __reduce__<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyTuple>> {
                let d = slf.borrow().to_dict(slf.py())?;
                py_const_reduce(&slf.get_type(), d)
            }
        }
    };
}

define_mixed_py_constants!(
    MeteoFrancePrecipConstants,
    RustMeteoFrancePrecipConstants,
    parse_mf_precip_mapping,
    extract_mf_precip_constants,
    "Immutable, validated Météo-France `TDPRECIPS` and `DPRECIPS_XFU` constants.",
    [
        hdprecips: f64,
        hdclwc: f64,
        rdhail1: f64,
        rdhail2: f64,
        rdseuil1: f64,
        rdseuil2: f64,
        rdseuil3: f64,
        rdseuil4: f64,
        rdseuil5: f64,
        rdclwc: f64,
        rprecseuil: f64,
        rhtop: f64,
        rtpw: f64,
        rawarm: f64,
        rawarm2: f64,
        racold: f64,
        racold2: f64,
        min_precip_frac: f64,
        intermittent_frac: f64,
        hail_code: u16,
        severity_order: u16x11,
    ]
);

define_mixed_py_constants!(
    AcranebCloudOpticsConstants,
    RustAcranebCloudOpticsConstants,
    parse_acraneb_mapping,
    extract_acraneb_constants,
    "Immutable, validated OpenIFS CY50R1 `AC_CLOUD_MODEL` (`NRAY == 1`) constants.",
    [
        eoasi: f64,
        eoasn: f64,
        eoati: f64,
        eoatn: f64,
        eodsi: f64,
        eodsn: f64,
        eodti: f64,
        eodtn: f64,
        bsfsi: f64,
        bsfsn: f64,
        bsfti: f64,
        bsftn: f64,
        usai: f64,
        usan: f64,
        usbi: f64,
        usbn: f64,
        fcm_del_a: vec2,
        fcm_del_d: vec2,
        fcm_mu_a: vec2,
        fcm_mu_d: vec2,
        fcm_n_i: f64,
        fcm_n_l: f64,
        rexp_neb: f64,
        fcm_p_ai: mat2x4,
        fcm_p_al: mat2x4,
        fcm_p_di: mat2x4,
        fcm_p_dl: mat2x4,
        fcm_p_gi: mat2x4,
        fcm_p_gl: mat2x4,
        fcm_q_ai: mat2x3,
        fcm_q_al: mat2x3,
        fcm_q_di: mat2x3,
        fcm_q_dl: mat2x3,
        fcm_q_gi: mat2x3,
        fcm_q_gl: mat2x3,
        lclsatur: bool,
        lrnumx: bool,
        eps_tau: f64,
    ]
);

define_mixed_py_constants!(
    Acraneb2CloudOpticsConstants,
    RustAcraneb2CloudOpticsConstants,
    parse_acraneb2_mapping,
    extract_acraneb2_constants,
    "Immutable, validated OpenIFS CY50R1 `AC_CLOUD_MODEL2` (`NRAY == 2`) constants.",
    [
        eoasi: f64,
        eoasn: f64,
        eoati: f64,
        eoatn: f64,
        eodsi: f64,
        eodsn: f64,
        eodti: f64,
        eodtn: f64,
        bsfsi: f64,
        bsfsn: f64,
        bsfti: f64,
        bsftn: f64,
        usai: f64,
        usan: f64,
        usbi: f64,
        usbn: f64,
        fcm_iwc2de: mat2x6,
        fcm_lwc2re: mat2x6,
        fcm_ai: f64,
        fcm_al: f64,
        fcm_b_ai: f64,
        fcm_b_al: f64,
        fcm_b_bi: f64,
        fcm_b_bl: f64,
        fcm_del_ai: f64,
        fcm_del_al: f64,
        fcm_del_di: f64,
        fcm_del_dl: f64,
        fcm_mu_ai: f64,
        fcm_mu_al: f64,
        fcm_mu_di: f64,
        fcm_mu_dl: f64,
        fcm_nu_ai: f64,
        fcm_nu_al: f64,
        fcm_nu_di: f64,
        fcm_nu_dl: f64,
        fcm_p_ai: mat2x4,
        fcm_p_al: mat2x4,
        fcm_p_di: mat2x4,
        fcm_p_dl: mat2x4,
        fcm_p_gi: mat2x4,
        fcm_p_gl: mat2x4,
        fcm_q_ai: mat2x3,
        fcm_q_al: mat2x3,
        fcm_q_di: mat2x3,
        fcm_q_dl: mat2x3,
        fcm_q_gi: mat2x3,
        fcm_q_gl: mat2x3,
        lclsatur: bool,
        ztrli: f64,
    ]
);

define_mixed_py_constants!(
    McicaConstants,
    RustMcicaConstants,
    parse_mcica_mapping,
    extract_mcica_constants,
    "Immutable, validated OpenIFS CY50R1 McICA stochastic cloud generator constants.",
    [
        cut: f64,
        m2km: f64,
        rplrg: f64,
        seed_lon_scale: f64,
        seed_lat_scale: f64,
        sigma_scale: f64,
        sigma_offset: f64,
        nindat: i32,
        nsssss: i32,
        nstep: i32,
        tstep: f64,
    ]
);

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<MeteoFranceVisibilityConstants>()?;
    m.add_class::<MeteoFrancePrecipConstants>()?;
    m.add_class::<AcranebCloudOpticsConstants>()?;
    m.add_class::<Acraneb2CloudOpticsConstants>()?;
    m.add_class::<McicaConstants>()?;
    Ok(())
}
