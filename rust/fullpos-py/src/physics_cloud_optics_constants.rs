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
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyBytes, PyDict, PyString, PyTuple};

use crate::error_to_py;
use crate::ffi::{
    extract_mapping_items, extract_opt_f64, extract_opt_f64_array, extract_req_f64, is_auto_str,
    type_name_str, unknown_key_err,
};

use super::extract_opt_bool;

// ---------------------------------------------------------------------------
// Shared non-generic mixed-type field parsing & Python conversion helpers
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
enum MixedKind {
    F64,
    I32,
    U16,
    Bool,
    U16Arr11,
    Vec2,
    Mat2x3,
    Mat2x4,
    Mat2x6,
}

#[derive(Clone, Copy)]
enum MixedRef<'a> {
    F64(f64),
    I32(i32),
    U16(u16),
    Bool(bool),
    U16Arr11(&'a [u16; 11]),
    Vec2(&'a [f64; 2]),
    Mat2(&'a [f64], &'a [f64]),
}

enum MixedOwned {
    F64(f64),
    I32(i32),
    U16(u16),
    Bool(bool),
    U16Arr11([u16; 11]),
    Vec2([f64; 2]),
    Mat2x3([[f64; 3]; 2]),
    Mat2x4([[f64; 4]; 2]),
    Mat2x6([[f64; 6]; 2]),
}

struct MixedFieldSpec<T: 'static> {
    kind: MixedKind,
    get: fn(&T) -> MixedRef<'_>,
    set: fn(&mut T, MixedOwned),
}

#[inline(never)]
fn extract_opt_int_bounded(
    obj: Option<&Bound<'_, PyAny>>,
    field: &str,
    lo: i128,
    hi: i128,
) -> PyResult<Option<i128>> {
    let Some(val) = obj else {
        return Ok(None);
    };
    if val.is_none() || is_auto_str(val) {
        return Ok(None);
    }
    if val.is_instance_of::<PyBool>() {
        return Err(PyTypeError::new_err(format!(
            "{field} must be an integer, got bool"
        )));
    }
    let v: i128 = val.extract().map_err(|_| {
        PyTypeError::new_err(format!(
            "{field} must be an integer, got {}",
            type_name_str(val)
        ))
    })?;
    if v < lo || v > hi {
        return Err(PyValueError::new_err(format!(
            "{field} must be in {lo}..={hi}, got {v}"
        )));
    }
    Ok(Some(v))
}

#[inline(never)]
fn extract_opt_u16_array11(
    obj: Option<&Bound<'_, PyAny>>,
    field: &str,
) -> PyResult<Option<[u16; 11]>> {
    let Some(val) = obj else {
        return Ok(None);
    };
    if val.is_none() || is_auto_str(val) {
        return Ok(None);
    }
    if val.is_instance_of::<PyString>()
        || val.is_instance_of::<PyBytes>()
        || val.is_instance_of::<PyDict>()
    {
        return Err(PyTypeError::new_err(format!(
            "{field} must be an 11-element integer sequence, got {}",
            type_name_str(val)
        )));
    }
    let iter = val.try_iter().map_err(|_| {
        PyTypeError::new_err(format!(
            "{field} must be an 11-element integer sequence, got {}",
            type_name_str(val)
        ))
    })?;
    let mut vals = Vec::with_capacity(11);
    for item in iter {
        let item = item?;
        let v = extract_opt_int_bounded(Some(&item), field, 0, i128::from(u16::MAX))?
            .ok_or_else(|| PyTypeError::new_err(format!("{field} element must be an integer")))?;
        vals.push(v as u16);
    }
    if vals.len() != 11 {
        return Err(PyValueError::new_err(format!(
            "{field} must have 11 elements, got {}",
            vals.len()
        )));
    }
    let mut arr = [0u16; 11];
    arr.copy_from_slice(&vals);
    Ok(Some(arr))
}

#[inline(never)]
fn extract_opt_f64_mat2_flat(
    obj: Option<&Bound<'_, PyAny>>,
    field: &str,
    cols: usize,
) -> PyResult<Option<Vec<f64>>> {
    let Some(val) = obj else {
        return Ok(None);
    };
    if val.is_none() || is_auto_str(val) {
        return Ok(None);
    }
    if val.is_instance_of::<PyString>()
        || val.is_instance_of::<PyBytes>()
        || val.is_instance_of::<PyDict>()
    {
        return Err(PyTypeError::new_err(format!(
            "{field} must be a 2x{cols} float sequence, got {}",
            type_name_str(val)
        )));
    }
    let outer_iter = val.try_iter().map_err(|_| {
        PyTypeError::new_err(format!(
            "{field} must be a 2x{cols} float sequence, got {}",
            type_name_str(val)
        ))
    })?;
    let mut flat = Vec::with_capacity(2 * cols);
    let mut row_count = 0usize;
    for row_obj in outer_iter {
        let row_obj = row_obj?;
        if row_obj.is_instance_of::<PyString>()
            || row_obj.is_instance_of::<PyBytes>()
            || row_obj.is_instance_of::<PyDict>()
        {
            return Err(PyTypeError::new_err(format!(
                "{field} row must be a {cols}-element float sequence, got {}",
                type_name_str(&row_obj)
            )));
        }
        let inner_iter = row_obj.try_iter().map_err(|_| {
            PyTypeError::new_err(format!(
                "{field} row must be a {cols}-element float sequence, got {}",
                type_name_str(&row_obj)
            ))
        })?;
        let mut col_count = 0usize;
        for elem in inner_iter {
            let elem = elem?;
            flat.push(extract_req_f64(&elem, field)?);
            col_count += 1;
        }
        if col_count != cols {
            return Err(PyValueError::new_err(format!(
                "{field}[{row_count}] must have {cols} elements, got {col_count}"
            )));
        }
        row_count += 1;
    }
    if row_count != 2 {
        return Err(PyValueError::new_err(format!(
            "{field} must have 2 rows, got {row_count}"
        )));
    }
    Ok(Some(flat))
}

fn copy_mat2<const C: usize>(flat: &[f64]) -> [[f64; C]; 2] {
    let mut out = [[0.0_f64; C]; 2];
    out[0].copy_from_slice(&flat[..C]);
    out[1].copy_from_slice(&flat[C..(2 * C)]);
    out
}

#[inline(never)]
fn mat2_to_py<'py>(py: Python<'py>, row0: &[f64], row1: &[f64]) -> PyResult<Bound<'py, PyTuple>> {
    let t0 = PyTuple::new(py, row0)?;
    let t1 = PyTuple::new(py, row1)?;
    PyTuple::new(py, [t0, t1])
}

#[inline(never)]
fn extract_opt_mixed(
    opt: Option<&Bound<'_, PyAny>>,
    name: &str,
    kind: MixedKind,
) -> PyResult<Option<MixedOwned>> {
    match kind {
        MixedKind::F64 => Ok(extract_opt_f64(opt, name)?.map(MixedOwned::F64)),
        MixedKind::I32 => {
            Ok(
                extract_opt_int_bounded(opt, name, i128::from(i32::MIN), i128::from(i32::MAX))?
                    .map(|v| MixedOwned::I32(v as i32)),
            )
        }
        MixedKind::U16 => Ok(extract_opt_int_bounded(opt, name, 0, i128::from(u16::MAX))?
            .map(|v| MixedOwned::U16(v as u16))),
        MixedKind::Bool => Ok(extract_opt_bool(opt, name)?.map(MixedOwned::Bool)),
        MixedKind::U16Arr11 => Ok(extract_opt_u16_array11(opt, name)?.map(MixedOwned::U16Arr11)),
        MixedKind::Vec2 => Ok(extract_opt_f64_array::<2>(opt, name)?.map(MixedOwned::Vec2)),
        MixedKind::Mat2x3 => {
            Ok(extract_opt_f64_mat2_flat(opt, name, 3)?.map(|f| MixedOwned::Mat2x3(copy_mat2(&f))))
        }
        MixedKind::Mat2x4 => {
            Ok(extract_opt_f64_mat2_flat(opt, name, 4)?.map(|f| MixedOwned::Mat2x4(copy_mat2(&f))))
        }
        MixedKind::Mat2x6 => {
            Ok(extract_opt_f64_mat2_flat(opt, name, 6)?.map(|f| MixedOwned::Mat2x6(copy_mat2(&f))))
        }
    }
}

#[inline(never)]
fn mixed_ref_to_py<'py>(py: Python<'py>, val: MixedRef<'_>) -> PyResult<Bound<'py, PyAny>> {
    match val {
        MixedRef::F64(v) => Ok(v.into_pyobject(py)?.into_any()),
        MixedRef::I32(v) => Ok(v.into_pyobject(py)?.into_any()),
        MixedRef::U16(v) => Ok(v.into_pyobject(py)?.into_any()),
        MixedRef::Bool(v) => Ok(v.into_pyobject(py)?.to_owned().into_any()),
        MixedRef::U16Arr11(a) => Ok(PyTuple::new(py, *a)?.into_any()),
        MixedRef::Vec2(a) => Ok(PyTuple::new(py, *a)?.into_any()),
        MixedRef::Mat2(r0, r1) => Ok(mat2_to_py(py, r0, r1)?.into_any()),
    }
}

fn mixed_ref_eq(a: MixedRef<'_>, b: MixedRef<'_>) -> bool {
    match (a, b) {
        (MixedRef::F64(x), MixedRef::F64(y)) => x == y,
        (MixedRef::I32(x), MixedRef::I32(y)) => x == y,
        (MixedRef::U16(x), MixedRef::U16(y)) => x == y,
        (MixedRef::Bool(x), MixedRef::Bool(y)) => x == y,
        (MixedRef::U16Arr11(x), MixedRef::U16Arr11(y)) => x == y,
        (MixedRef::Vec2(x), MixedRef::Vec2(y)) => x == y,
        (MixedRef::Mat2(x0, x1), MixedRef::Mat2(y0, y1)) => x0 == y0 && x1 == y1,
        _ => false,
    }
}

#[inline(never)]
fn parse_mixed_mapping_dyn(
    py: Python<'_>,
    cls_name: &str,
    mapping: &Bound<'_, PyAny>,
    names: &[&'static str],
    get_kind: &dyn Fn(usize) -> MixedKind,
    set_field: &mut dyn FnMut(usize, MixedOwned),
) -> PyResult<()> {
    let items = extract_mapping_items(py, mapping, cls_name)?;
    let mut seen = vec![false; names.len()];
    for (k, v) in items {
        let Some(idx) = names.iter().position(|&f| f == k.as_str()) else {
            return Err(unknown_key_err(cls_name, &k, names));
        };
        if seen[idx] {
            return Err(PyValueError::new_err(format!(
                "duplicate {cls_name} field {k:?}"
            )));
        }
        seen[idx] = true;
        if let Some(parsed) = extract_opt_mixed(Some(&v), names[idx], get_kind(idx))? {
            set_field(idx, parsed);
        }
    }
    Ok(())
}

#[inline(never)]
fn apply_mixed_kwargs_dyn(
    names: &[&'static str],
    get_kind: &dyn Fn(usize) -> MixedKind,
    opts: &[Option<&Bound<'_, PyAny>>],
    set_field: &mut dyn FnMut(usize, MixedOwned),
) -> PyResult<()> {
    for (idx, (&name, &opt)) in names.iter().zip(opts.iter()).enumerate() {
        if let Some(val) = extract_opt_mixed(opt, name, get_kind(idx))? {
            set_field(idx, val);
        }
    }
    Ok(())
}

#[inline(never)]
fn mixed_to_dict_dyn<'py, 'a, 'b>(
    py: Python<'py>,
    names: &[&'static str],
    only_overrides: bool,
    get_cur: &dyn Fn(usize) -> MixedRef<'a>,
    get_def: &dyn Fn(usize) -> MixedRef<'b>,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    for (idx, &name) in names.iter().enumerate() {
        let val = get_cur(idx);
        if !only_overrides || !mixed_ref_eq(val, get_def(idx)) {
            d.set_item(name, mixed_ref_to_py(py, val)?)?;
        }
    }
    Ok(d)
}

#[inline(never)]
fn mixed_repr_dyn<'a, 'b>(
    cls_name: &str,
    is_default: bool,
    names: &[&'static str],
    get_cur: &dyn Fn(usize) -> MixedRef<'a>,
    get_def: &dyn Fn(usize) -> MixedRef<'b>,
) -> String {
    if is_default {
        return format!("{cls_name}()");
    }
    let mut parts = Vec::new();
    for (idx, &name) in names.iter().enumerate() {
        let cur = get_cur(idx);
        if mixed_ref_eq(cur, get_def(idx)) {
            continue;
        }
        let part = match cur {
            MixedRef::F64(v) => format!("{name}={v:?}"),
            MixedRef::I32(v) => format!("{name}={v}"),
            MixedRef::U16(v) => format!("{name}={v}"),
            MixedRef::Bool(v) => format!("{name}={v:?}"),
            MixedRef::U16Arr11(a) => format!("{name}={a:?}"),
            MixedRef::Vec2(a) => format!("{name}={a:?}"),
            MixedRef::Mat2(r0, r1) => format!("{name}=[{r0:?}, {r1:?}]"),
        };
        parts.push(part);
    }
    format!("{cls_name}({})", parts.join(", "))
}

#[inline(never)]
fn build_reduce<'py>(
    slf: &Bound<'py, PyAny>,
    dict: Bound<'py, PyDict>,
) -> PyResult<Bound<'py, PyTuple>> {
    let py = slf.py();
    let from_mapping = slf.get_type().getattr("from_mapping")?;
    let args = PyTuple::new(py, [dict.into_any()])?;
    PyTuple::new(py, [from_mapping, args.into_any()])
}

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
        MixedKind::F64
    };
    (i32) => {
        MixedKind::I32
    };
    (u16) => {
        MixedKind::U16
    };
    (bool) => {
        MixedKind::Bool
    };
    (u16x11) => {
        MixedKind::U16Arr11
    };
    (vec2) => {
        MixedKind::Vec2
    };
    (mat2x3) => {
        MixedKind::Mat2x3
    };
    (mat2x4) => {
        MixedKind::Mat2x4
    };
    (mat2x6) => {
        MixedKind::Mat2x6
    };
}

macro_rules! mixed_ref_expr {
    (f64, $v:expr) => {
        MixedRef::F64(*$v)
    };
    (i32, $v:expr) => {
        MixedRef::I32(*$v)
    };
    (u16, $v:expr) => {
        MixedRef::U16(*$v)
    };
    (bool, $v:expr) => {
        MixedRef::Bool(*$v)
    };
    (u16x11, $v:expr) => {
        MixedRef::U16Arr11($v)
    };
    (vec2, $v:expr) => {
        MixedRef::Vec2($v)
    };
    (mat2x3, $v:expr) => {
        MixedRef::Mat2(&$v[0], &$v[1])
    };
    (mat2x4, $v:expr) => {
        MixedRef::Mat2(&$v[0], &$v[1])
    };
    (mat2x6, $v:expr) => {
        MixedRef::Mat2(&$v[0], &$v[1])
    };
}

macro_rules! mixed_set_stmt {
    (f64, $dst:expr, $val:expr) => {
        if let MixedOwned::F64(x) = $val {
            $dst = x;
        }
    };
    (i32, $dst:expr, $val:expr) => {
        if let MixedOwned::I32(x) = $val {
            $dst = x;
        }
    };
    (u16, $dst:expr, $val:expr) => {
        if let MixedOwned::U16(x) = $val {
            $dst = x;
        }
    };
    (bool, $dst:expr, $val:expr) => {
        if let MixedOwned::Bool(x) = $val {
            $dst = x;
        }
    };
    (u16x11, $dst:expr, $val:expr) => {
        if let MixedOwned::U16Arr11(x) = $val {
            $dst = x;
        }
    };
    (vec2, $dst:expr, $val:expr) => {
        if let MixedOwned::Vec2(x) = $val {
            $dst = x;
        }
    };
    (mat2x3, $dst:expr, $val:expr) => {
        if let MixedOwned::Mat2x3(x) = $val {
            $dst = x;
        }
    };
    (mat2x4, $dst:expr, $val:expr) => {
        if let MixedOwned::Mat2x4(x) = $val {
            $dst = x;
        }
    };
    (mat2x6, $dst:expr, $val:expr) => {
        if let MixedOwned::Mat2x6(x) = $val {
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
            const SPECS: &'static [MixedFieldSpec<$RustName>] = &[$(
                MixedFieldSpec {
                    kind: mixed_kind!($tag),
                    get: {
                        fn get(c: &$RustName) -> MixedRef<'_> {
                            mixed_ref_expr!($tag, &c.$field)
                        }
                        get
                    },
                    set: {
                        fn set(c: &mut $RustName, val: MixedOwned) {
                            mixed_set_stmt!($tag, c.$field, val);
                        }
                        set
                    },
                }
            ),+];

            fn apply_kwargs(
                mut inner: $RustName,
                opts: &[Option<&Bound<'_, PyAny>>],
            ) -> PyResult<Self> {
                apply_mixed_kwargs_dyn(
                    Self::NAMES,
                    &|i| Self::SPECS[i].kind,
                    opts,
                    &mut |i, val| (Self::SPECS[i].set)(&mut inner, val),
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
            parse_mixed_mapping_dyn(
                py,
                stringify!($PyName),
                mapping,
                $PyName::NAMES,
                &|i| $PyName::SPECS[i].kind,
                &mut |i, val| ($PyName::SPECS[i].set)(&mut inner, val),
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
            #[pyo3(signature = (*, $($field = None),+))]
            #[allow(clippy::too_many_arguments)]
            fn new($($field: Option<&Bound<'_, PyAny>>),+) -> PyResult<Self> {
                Self::apply_kwargs($RustName::default(), &[$($field),+])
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
                    mixed_ref_to_py(py, mixed_ref_expr!($tag, &self.inner.$field))
                }
            )+

            #[getter]
            fn is_default(&self) -> bool {
                self.inner.is_default()
            }

            fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
                let def = $RustName::default();
                mixed_to_dict_dyn(
                    py,
                    Self::NAMES,
                    false,
                    &|i| (Self::SPECS[i].get)(&self.inner),
                    &|i| (Self::SPECS[i].get)(&def),
                )
            }

            fn overrides<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
                let def = $RustName::default();
                mixed_to_dict_dyn(
                    py,
                    Self::NAMES,
                    true,
                    &|i| (Self::SPECS[i].get)(&self.inner),
                    &|i| (Self::SPECS[i].get)(&def),
                )
            }

            #[pyo3(signature = (*, $($field = None),+))]
            #[allow(clippy::too_many_arguments)]
            fn replace(&self, $($field: Option<&Bound<'_, PyAny>>),+) -> PyResult<Self> {
                Self::apply_kwargs(self.inner, &[$($field),+])
            }

            fn __repr__(&self) -> String {
                let def = $RustName::default();
                mixed_repr_dyn(
                    stringify!($PyName),
                    self.inner.is_default(),
                    Self::NAMES,
                    &|i| (Self::SPECS[i].get)(&self.inner),
                    &|i| (Self::SPECS[i].get)(&def),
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
                let d = slf.borrow().to_dict(slf.py())?;
                build_reduce(slf.as_any(), d)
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
