//! Shared `#[inline(never)]` descriptor-table parsers and lifecycle helpers for `*Constants`
//! PyO3 wrapper classes.
//!
//! Centralizes `**kwargs` parsing (`TypeError` on unknown keyword), `from_mapping` parsing
//! (`FullposArgumentError`/`ValueError` on unknown or duplicate keys), `to_dict`, `overrides`,
//! `__repr__`, `__eq__`, and `__reduce__` across all 28 `*Constants` PyO3 wrappers so each
//! wrapper emits minimal `.text`.

use pyo3::exceptions::PyTypeError;
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyDict, PyTuple, PyType};

use crate::argument_err;
use crate::ffi::{extract_mapping_items, extract_opt_f64, unknown_key_err};

// ---------------------------------------------------------------------------
// Shared error, equality, and pickle helpers
// ---------------------------------------------------------------------------

/// Build a Python `TypeError` matching CPython's unexpected keyword argument message.
#[inline(never)]
pub(crate) fn unexpected_kwarg_err(cls_name: &str, key: &str) -> PyErr {
    PyTypeError::new_err(format!(
        "{cls_name}() got an unexpected keyword argument {key:?}"
    ))
}

/// Convert `Option<bool>` equality result into Python `bool` or `NotImplemented`.
#[inline(never)]
pub(crate) fn py_const_eq_opt(py: Python<'_>, eq: Option<bool>) -> PyResult<Py<PyAny>> {
    match eq {
        Some(b) => Ok(PyBool::new(py, b).to_owned().into_any().unbind()),
        None => Ok(py.NotImplemented()),
    }
}

/// Build the `(cls.from_mapping, (dict,))` tuple returned by `__reduce__`.
#[inline(never)]
pub(crate) fn py_const_reduce<'py>(
    cls: &Bound<'py, PyType>,
    dict: Bound<'py, PyDict>,
) -> PyResult<Bound<'py, PyTuple>> {
    let py = cls.py();
    let from_mapping = cls.getattr("from_mapping")?;
    let args = PyTuple::new(py, [dict.into_any()])?;
    PyTuple::new(py, [from_mapping, args.into_any()])
}

// ---------------------------------------------------------------------------
// Pure-f64 shared helpers (no monomorphization across structs)
// ---------------------------------------------------------------------------

/// Parse `**kwargs` into a flat `f64` value slice, raising `TypeError` on unknown keys.
#[inline(never)]
pub(crate) fn py_const_parse_kwargs_f64(
    cls_name: &str,
    kwargs: Option<&Bound<'_, PyDict>>,
    fields: &[&'static str],
    vals: &mut [f64],
) -> PyResult<()> {
    let Some(dict) = kwargs else {
        return Ok(());
    };
    for (k_obj, v_obj) in dict.iter() {
        let k: String = k_obj.extract()?;
        let Some(idx) = fields.iter().position(|&f| f == k.as_str()) else {
            return Err(unexpected_kwarg_err(cls_name, &k));
        };
        if let Some(parsed) = extract_opt_f64(Some(&v_obj), fields[idx])? {
            vals[idx] = parsed;
        }
    }
    Ok(())
}

/// Parse a Python mapping into a flat `f64` value slice, raising `ValueError` on unknown or
/// duplicate keys.
#[inline(never)]
pub(crate) fn py_const_parse_mapping_f64(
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
            return Err(argument_err(format!("duplicate {cls_name} field {k:?}")));
        }
        seen[idx] = true;
        if let Some(parsed) = extract_opt_f64(Some(&v), fields[idx])? {
            vals[idx] = parsed;
        }
    }
    Ok(())
}

/// Build a `{field: value}` dict for a pure-`f64` constants struct.
#[inline(never)]
pub(crate) fn py_const_to_dict_f64<'py>(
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

/// Build a `{field: value}` dict of non-default fields for a pure-`f64` constants struct.
#[inline(never)]
pub(crate) fn py_const_overrides_f64<'py>(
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

/// Format `__repr__` for a pure-`f64` constants struct showing only non-default overrides.
#[inline(never)]
pub(crate) fn py_const_repr_f64(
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

// ---------------------------------------------------------------------------
// Mixed-type descriptor-table helpers (non-generic, #[inline(never)])
// ---------------------------------------------------------------------------

#[cfg(feature = "physics")]
mod mixed {
    use pyo3::prelude::*;
    use pyo3::types::{PyBool, PyBytes, PyDict, PyInt, PyString, PyTuple};

    use crate::ffi::{
        extract_mapping_items, extract_opt_f64, extract_opt_f64_array, extract_req_f64,
        is_auto_str, try_extract_scalar_i128, type_name_str, unknown_key_err,
    };
    use crate::{argument_err, type_err};

    use super::unexpected_kwarg_err;

    /// Runtime field type tag for mixed-type `*Constants` structs.
    #[derive(Clone, Copy)]
    pub(crate) enum ConstKind {
        F64,
        Bool,
        U8,
        U16,
        I32,
        Usize,
        F64Arr2,
        F64Arr3,
        F64Arr5,
        U16Arr11,
        Mat2x3,
        Mat2x4,
        Mat2x6,
    }

    /// Borrowed field value reference for `to_dict`, `overrides`, and `__repr__`.
    #[derive(Clone, Copy)]
    pub(crate) enum ConstRef<'a> {
        F64(f64),
        Bool(bool),
        U8(u8),
        U16(u16),
        I32(i32),
        Usize(usize),
        F64Slice(&'a [f64]),
        U16Arr11(&'a [u16; 11]),
        Mat2(&'a [f64], &'a [f64]),
    }

    /// Owned parsed field value returned by `extract_opt_const`.
    pub(crate) enum ConstOwned {
        F64(f64),
        Bool(bool),
        U8(u8),
        U16(u16),
        I32(i32),
        Usize(usize),
        F64Arr2([f64; 2]),
        F64Arr3([f64; 3]),
        F64Arr5([f64; 5]),
        U16Arr11([u16; 11]),
        Mat2x3([[f64; 3]; 2]),
        Mat2x4([[f64; 4]; 2]),
        Mat2x6([[f64; 6]; 2]),
    }

    /// Extract an optional Python `bool` or `numpy.bool_`.
    #[inline(never)]
    pub(crate) fn extract_opt_bool(
        obj: Option<&Bound<'_, PyAny>>,
        field: &str,
    ) -> PyResult<Option<bool>> {
        let Some(val) = obj.filter(|v| !v.is_none()) else {
            return Ok(None);
        };
        if val.is_instance_of::<PyBool>() {
            return val.extract::<bool>().map(Some);
        }
        if val
            .get_type()
            .name()
            .is_ok_and(|name| name.to_string_lossy() == "bool_")
        {
            return val.is_truthy().map(Some);
        }
        Err(type_err(format!(
            "{field} must be a bool, got {}",
            type_name_str(val)
        )))
    }

    #[inline(never)]
    fn int_range_err(field: &str, lo: i128, hi: i128, val: &impl std::fmt::Display) -> PyErr {
        argument_err(format!("{field} must be in {lo}..={hi}, got {val}"))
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
        let Some(v) = try_extract_scalar_i128(val)? else {
            if !val.is_instance_of::<PyBool>() && val.is_instance_of::<PyInt>() {
                return Err(int_range_err(field, lo, hi, val));
            }
            return Err(type_err(format!(
                "{field} must be an integer, got {}",
                type_name_str(val)
            )));
        };
        if v < lo || v > hi {
            return Err(int_range_err(field, lo, hi, &v));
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
            return Err(type_err(format!(
                "{field} must be an 11-element integer sequence, got {}",
                type_name_str(val)
            )));
        }
        let iter = val.try_iter().map_err(|_| {
            type_err(format!(
                "{field} must be an 11-element integer sequence, got {}",
                type_name_str(val)
            ))
        })?;
        let mut vals = Vec::with_capacity(11);
        for item in iter {
            let item = item?;
            let v = extract_opt_int_bounded(Some(&item), field, 0, i128::from(u16::MAX))?
                .ok_or_else(|| type_err(format!("{field} element must be an integer")))?;
            let elem =
                u16::try_from(v).map_err(|_| int_range_err(field, 0, i128::from(u16::MAX), &v))?;
            vals.push(elem);
        }
        if vals.len() != 11 {
            return Err(argument_err(format!(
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
            return Err(type_err(format!(
                "{field} must be a 2x{cols} float sequence, got {}",
                type_name_str(val)
            )));
        }
        let outer_iter = val.try_iter().map_err(|_| {
            type_err(format!(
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
                return Err(type_err(format!(
                    "{field} row must be a {cols}-element float sequence, got {}",
                    type_name_str(&row_obj)
                )));
            }
            let inner_iter = row_obj.try_iter().map_err(|_| {
                type_err(format!(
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
                return Err(argument_err(format!(
                    "{field}[{row_count}] must have {cols} elements, got {col_count}"
                )));
            }
            row_count += 1;
        }
        if row_count != 2 {
            return Err(argument_err(format!(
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
    fn mat2_to_py<'py>(
        py: Python<'py>,
        row0: &[f64],
        row1: &[f64],
    ) -> PyResult<Bound<'py, PyTuple>> {
        let t0 = PyTuple::new(py, row0)?;
        let t1 = PyTuple::new(py, row1)?;
        PyTuple::new(py, [t0, t1])
    }

    #[inline(never)]
    fn extract_opt_const(
        opt: Option<&Bound<'_, PyAny>>,
        name: &str,
        kind: ConstKind,
    ) -> PyResult<Option<ConstOwned>> {
        match kind {
            ConstKind::F64 => Ok(extract_opt_f64(opt, name)?.map(ConstOwned::F64)),
            ConstKind::Bool => Ok(extract_opt_bool(opt, name)?.map(ConstOwned::Bool)),
            ConstKind::U8 => {
                let Some(v) = extract_opt_int_bounded(opt, name, 0, i128::from(u8::MAX))? else {
                    return Ok(None);
                };
                let parsed =
                    u8::try_from(v).map_err(|_| int_range_err(name, 0, i128::from(u8::MAX), &v))?;
                Ok(Some(ConstOwned::U8(parsed)))
            }
            ConstKind::U16 => {
                let Some(v) = extract_opt_int_bounded(opt, name, 0, i128::from(u16::MAX))? else {
                    return Ok(None);
                };
                let parsed = u16::try_from(v)
                    .map_err(|_| int_range_err(name, 0, i128::from(u16::MAX), &v))?;
                Ok(Some(ConstOwned::U16(parsed)))
            }
            ConstKind::I32 => {
                let Some(v) =
                    extract_opt_int_bounded(opt, name, i128::from(i32::MIN), i128::from(i32::MAX))?
                else {
                    return Ok(None);
                };
                let parsed = i32::try_from(v).map_err(|_| {
                    int_range_err(name, i128::from(i32::MIN), i128::from(i32::MAX), &v)
                })?;
                Ok(Some(ConstOwned::I32(parsed)))
            }
            ConstKind::Usize => {
                let Some(v) = extract_opt_int_bounded(opt, name, 0, usize::MAX as i128)? else {
                    return Ok(None);
                };
                let parsed = usize::try_from(v)
                    .map_err(|_| int_range_err(name, 0, usize::MAX as i128, &v))?;
                Ok(Some(ConstOwned::Usize(parsed)))
            }
            ConstKind::F64Arr2 => {
                Ok(extract_opt_f64_array::<2>(opt, name)?.map(ConstOwned::F64Arr2))
            }
            ConstKind::F64Arr3 => {
                Ok(extract_opt_f64_array::<3>(opt, name)?.map(ConstOwned::F64Arr3))
            }
            ConstKind::F64Arr5 => {
                Ok(extract_opt_f64_array::<5>(opt, name)?.map(ConstOwned::F64Arr5))
            }
            ConstKind::U16Arr11 => {
                Ok(extract_opt_u16_array11(opt, name)?.map(ConstOwned::U16Arr11))
            }
            ConstKind::Mat2x3 => {
                Ok(extract_opt_f64_mat2_flat(opt, name, 3)?
                    .map(|f| ConstOwned::Mat2x3(copy_mat2(&f))))
            }
            ConstKind::Mat2x4 => {
                Ok(extract_opt_f64_mat2_flat(opt, name, 4)?
                    .map(|f| ConstOwned::Mat2x4(copy_mat2(&f))))
            }
            ConstKind::Mat2x6 => {
                Ok(extract_opt_f64_mat2_flat(opt, name, 6)?
                    .map(|f| ConstOwned::Mat2x6(copy_mat2(&f))))
            }
        }
    }

    #[inline(never)]
    pub(crate) fn const_ref_to_py<'py>(
        py: Python<'py>,
        val: ConstRef<'_>,
    ) -> PyResult<Bound<'py, PyAny>> {
        match val {
            ConstRef::F64(v) => Ok(v.into_pyobject(py)?.into_any()),
            ConstRef::Bool(v) => Ok(v.into_pyobject(py)?.to_owned().into_any()),
            ConstRef::U8(v) => Ok(v.into_pyobject(py)?.into_any()),
            ConstRef::U16(v) => Ok(v.into_pyobject(py)?.into_any()),
            ConstRef::I32(v) => Ok(v.into_pyobject(py)?.into_any()),
            ConstRef::Usize(v) => Ok(v.into_pyobject(py)?.into_any()),
            ConstRef::F64Slice(a) => Ok(PyTuple::new(py, a)?.into_any()),
            ConstRef::U16Arr11(a) => Ok(PyTuple::new(py, *a)?.into_any()),
            ConstRef::Mat2(r0, r1) => Ok(mat2_to_py(py, r0, r1)?.into_any()),
        }
    }

    fn const_ref_eq(a: ConstRef<'_>, b: ConstRef<'_>) -> bool {
        match (a, b) {
            (ConstRef::F64(x), ConstRef::F64(y)) => x == y,
            (ConstRef::Bool(x), ConstRef::Bool(y)) => x == y,
            (ConstRef::U8(x), ConstRef::U8(y)) => x == y,
            (ConstRef::U16(x), ConstRef::U16(y)) => x == y,
            (ConstRef::I32(x), ConstRef::I32(y)) => x == y,
            (ConstRef::Usize(x), ConstRef::Usize(y)) => x == y,
            (ConstRef::F64Slice(x), ConstRef::F64Slice(y)) => x == y,
            (ConstRef::U16Arr11(x), ConstRef::U16Arr11(y)) => x == y,
            (ConstRef::Mat2(x0, x1), ConstRef::Mat2(y0, y1)) => x0 == y0 && x1 == y1,
            _ => false,
        }
    }

    fn const_ref_repr(val: ConstRef<'_>) -> String {
        match val {
            ConstRef::F64(v) => format!("{v:?}"),
            ConstRef::Bool(v) => {
                if v {
                    "True".to_string()
                } else {
                    "False".to_string()
                }
            }
            ConstRef::U8(v) => format!("{v}"),
            ConstRef::U16(v) => format!("{v}"),
            ConstRef::I32(v) => format!("{v}"),
            ConstRef::Usize(v) => format!("{v}"),
            ConstRef::F64Slice(a) => format!("{a:?}"),
            ConstRef::U16Arr11(a) => format!("{a:?}"),
            ConstRef::Mat2(r0, r1) => format!("[{r0:?}, {r1:?}]"),
        }
    }

    /// Parse `**kwargs` for a mixed-type constants struct, raising `TypeError` on unknown keys.
    #[inline(never)]
    pub(crate) fn py_const_parse_kwargs_mixed(
        cls_name: &str,
        kwargs: Option<&Bound<'_, PyDict>>,
        fields: &[&'static str],
        kinds: &[ConstKind],
        set: &mut dyn FnMut(usize, ConstOwned),
    ) -> PyResult<()> {
        let Some(dict) = kwargs else {
            return Ok(());
        };
        for (k_obj, v_obj) in dict.iter() {
            let k: String = k_obj.extract()?;
            let Some(idx) = fields.iter().position(|&f| f == k.as_str()) else {
                return Err(unexpected_kwarg_err(cls_name, &k));
            };
            if let Some(parsed) = extract_opt_const(Some(&v_obj), fields[idx], kinds[idx])? {
                set(idx, parsed);
            }
        }
        Ok(())
    }

    /// Parse a Python mapping for a mixed-type constants struct, raising `ValueError` on unknown
    /// or duplicate keys.
    #[inline(never)]
    pub(crate) fn py_const_parse_mapping_mixed(
        py: Python<'_>,
        cls_name: &str,
        mapping: &Bound<'_, PyAny>,
        fields: &[&'static str],
        kinds: &[ConstKind],
        set: &mut dyn FnMut(usize, ConstOwned),
    ) -> PyResult<()> {
        let items = extract_mapping_items(py, mapping, cls_name)?;
        let mut seen = vec![false; fields.len()];
        for (k, v) in items {
            let Some(idx) = fields.iter().position(|&f| f == k.as_str()) else {
                return Err(unknown_key_err(cls_name, &k, fields));
            };
            if seen[idx] {
                return Err(argument_err(format!("duplicate {cls_name} field {k:?}")));
            }
            seen[idx] = true;
            if let Some(parsed) = extract_opt_const(Some(&v), fields[idx], kinds[idx])? {
                set(idx, parsed);
            }
        }
        Ok(())
    }

    /// Build a `{field: value}` dict for a mixed-type constants struct.
    #[inline(never)]
    pub(crate) fn py_const_to_dict_mixed<'py>(
        py: Python<'py>,
        fields: &[&'static str],
        vals: &[ConstRef<'_>],
    ) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        for (&name, &val) in fields.iter().zip(vals.iter()) {
            d.set_item(name, const_ref_to_py(py, val)?)?;
        }
        Ok(d)
    }

    /// Build a `{field: value}` dict of non-default fields for a mixed-type constants struct.
    #[inline(never)]
    pub(crate) fn py_const_overrides_mixed<'py>(
        py: Python<'py>,
        fields: &[&'static str],
        vals: &[ConstRef<'_>],
        defs: &[ConstRef<'_>],
    ) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        for ((&name, &val), &dval) in fields.iter().zip(vals.iter()).zip(defs.iter()) {
            if !const_ref_eq(val, dval) {
                d.set_item(name, const_ref_to_py(py, val)?)?;
            }
        }
        Ok(d)
    }

    /// Format `__repr__` for a mixed-type constants struct showing only non-default overrides.
    #[inline(never)]
    pub(crate) fn py_const_repr_mixed(
        cls_name: &str,
        is_default: bool,
        fields: &[&'static str],
        vals: &[ConstRef<'_>],
        defs: &[ConstRef<'_>],
    ) -> String {
        if is_default {
            return format!("{cls_name}()");
        }
        let mut parts = Vec::new();
        for ((&name, &val), &dval) in fields.iter().zip(vals.iter()).zip(defs.iter()) {
            if !const_ref_eq(val, dval) {
                parts.push(format!("{name}={}", const_ref_repr(val)));
            }
        }
        format!("{cls_name}({})", parts.join(", "))
    }
}

#[cfg(feature = "physics")]
pub(crate) use mixed::*;
