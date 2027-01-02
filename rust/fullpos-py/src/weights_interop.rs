//! PyO3 zero-copy bindings for 1-based COO <-> 0-based CSR sparse weight conversions
//! (`fullpos_horizontal::weights_interop`).

use fullpos_horizontal::vector::ZeroAllocFloat;
use fullpos_horizontal::{
    canonicalize_csr_rows as rs_canonicalize_csr_rows, coo_1based_to_csr as rs_coo_1based_to_csr,
    csr_to_coo_1based as rs_csr_to_coo_1based, CsrWeights, OneBasedIndex,
};
use numpy::{
    dtype, Element, IntoPyArray, PyArrayDescrMethods, PyUntypedArray, PyUntypedArrayMethods,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyTuple;

use crate::ffi::{borrow_1d, dispatch_f32_f64, ensure_int_1d_obj, is_f32_ndim, Buf1D, FfiFloat};
use crate::{detach_scoped, error_to_py};

enum BorrowedIndex1D<'py> {
    I32(Buf1D<'py, i32>),
    I64(Buf1D<'py, i64>),
    U32(Buf1D<'py, u32>),
    U64(Buf1D<'py, u64>),
}

fn borrow_index_1d<'py>(
    py: Python<'py>,
    obj: &Bound<'py, PyAny>,
    label: &str,
) -> PyResult<BorrowedIndex1D<'py>> {
    let Some(checked) = ensure_int_1d_obj(py, obj, label)? else {
        return Ok(BorrowedIndex1D::I64(Buf1D::Owned(Vec::new())));
    };
    let arr = checked.cast::<PyUntypedArray>()?;
    let dt = arr.dtype();
    if dt.is_equiv_to(&dtype::<i32>(py)) {
        return Ok(BorrowedIndex1D::I32(borrow_1d::<i32>(
            py, &checked, label, "int32",
        )?));
    }
    if dt.is_equiv_to(&dtype::<i64>(py)) {
        return Ok(BorrowedIndex1D::I64(borrow_1d::<i64>(
            py, &checked, label, "int64",
        )?));
    }
    if dt.is_equiv_to(&dtype::<u32>(py)) {
        return Ok(BorrowedIndex1D::U32(borrow_1d::<u32>(
            py, &checked, label, "uint32",
        )?));
    }
    if dt.is_equiv_to(&dtype::<u64>(py)) {
        return Ok(BorrowedIndex1D::U64(borrow_1d::<u64>(
            py, &checked, label, "uint64",
        )?));
    }
    Ok(BorrowedIndex1D::I64(borrow_1d::<i64>(
        py, &checked, label, "int64",
    )?))
}

fn csr_to_py_tuple<'py>(py: Python<'py>, csr: CsrWeights) -> PyResult<Bound<'py, PyTuple>> {
    let row_ptr = csr.row_ptr.into_pyarray(py);
    let col_idx = csr.col_idx.into_pyarray(py);
    let weights = csr.weights.into_pyarray(py);
    let shape = PyTuple::new(py, [csr.n_tgt, csr.n_src])?;
    PyTuple::new(
        py,
        [
            row_ptr.into_any(),
            col_idx.into_any(),
            weights.into_any(),
            shape.into_any(),
        ],
    )
}

fn coo_to_csr_with_col_and_weight<'py, R: OneBasedIndex, W: FfiFloat + ZeroAllocFloat>(
    py: Python<'py>,
    row_slice: &[R],
    col_b: &BorrowedIndex1D<'py>,
    w_slice: &[W],
    n_tgt: usize,
    n_src: usize,
) -> PyResult<CsrWeights> {
    let res = match col_b {
        BorrowedIndex1D::I32(c) => {
            let col_slice = c.as_slice();
            detach_scoped(py, || {
                rs_coo_1based_to_csr(row_slice, col_slice, w_slice, n_tgt, n_src)
            })
        }
        BorrowedIndex1D::I64(c) => {
            let col_slice = c.as_slice();
            detach_scoped(py, || {
                rs_coo_1based_to_csr(row_slice, col_slice, w_slice, n_tgt, n_src)
            })
        }
        BorrowedIndex1D::U32(c) => {
            let col_slice = c.as_slice();
            detach_scoped(py, || {
                rs_coo_1based_to_csr(row_slice, col_slice, w_slice, n_tgt, n_src)
            })
        }
        BorrowedIndex1D::U64(c) => {
            let col_slice = c.as_slice();
            detach_scoped(py, || {
                rs_coo_1based_to_csr(row_slice, col_slice, w_slice, n_tgt, n_src)
            })
        }
    };
    res.map_err(error_to_py)
}

fn coo_to_csr_typed<'py, W: FfiFloat + ZeroAllocFloat>(
    py: Python<'py>,
    row_b: &BorrowedIndex1D<'py>,
    col_b: &BorrowedIndex1D<'py>,
    weights_obj: &Bound<'py, PyAny>,
    n_tgt: usize,
    n_src: usize,
) -> PyResult<Bound<'py, PyTuple>> {
    let w_b = borrow_1d::<W>(py, weights_obj, "weights", W::DTYPE_NAME)?;
    let w_s = w_b.as_slice();
    let csr = match row_b {
        BorrowedIndex1D::I32(r) => {
            coo_to_csr_with_col_and_weight(py, r.as_slice(), col_b, w_s, n_tgt, n_src)?
        }
        BorrowedIndex1D::I64(r) => {
            coo_to_csr_with_col_and_weight(py, r.as_slice(), col_b, w_s, n_tgt, n_src)?
        }
        BorrowedIndex1D::U32(r) => {
            coo_to_csr_with_col_and_weight(py, r.as_slice(), col_b, w_s, n_tgt, n_src)?
        }
        BorrowedIndex1D::U64(r) => {
            coo_to_csr_with_col_and_weight(py, r.as_slice(), col_b, w_s, n_tgt, n_src)?
        }
    };
    csr_to_py_tuple(py, csr)
}

/// Convert 1-based COO `(row_1based, col_1based, weights)` arrays into sorted,
/// duplicate-coalesced 0-based CSR `(row_ptr, col_idx, weights, (n_tgt, n_src))`.
#[pyfunction]
#[pyo3(signature = (row_1based, col_1based, weights, n_tgt, n_src))]
fn coo_1based_to_csr<'py>(
    py: Python<'py>,
    row_1based: &Bound<'py, PyAny>,
    col_1based: &Bound<'py, PyAny>,
    weights: &Bound<'py, PyAny>,
    n_tgt: crate::ffi::StrictUsize,
    n_src: crate::ffi::StrictUsize,
) -> PyResult<Bound<'py, PyTuple>> {
    let n_tgt = n_tgt.0;
    let n_src = n_src.0;
    let row_b = borrow_index_1d(py, row_1based, "row_1based")?;
    let col_b = borrow_index_1d(py, col_1based, "col_1based")?;
    dispatch_f32_f64!(
        is_f32_ndim(py, weights, 1),
        coo_to_csr_typed,
        (py, &row_b, &col_b, weights, n_tgt, n_src)
    )
}

fn csr_to_coo_typed<'py, I: OneBasedIndex + Element>(
    py: Python<'py>,
    rp: &[u64],
    ci: &[u32],
    n_src: usize,
) -> PyResult<Bound<'py, PyTuple>> {
    let (row_1, col_1) =
        detach_scoped(py, || rs_csr_to_coo_1based::<I, I>(rp, ci, n_src)).map_err(error_to_py)?;
    PyTuple::new(
        py,
        [
            row_1.into_pyarray(py).into_any(),
            col_1.into_pyarray(py).into_any(),
        ],
    )
}

/// Convert 0-based CSR `(row_ptr, col_idx)` into 1-based COO `(row_1based, col_1based)`.
#[pyfunction]
#[pyo3(signature = (row_ptr, col_idx, n_src, index_dtype="int32"))]
fn csr_to_coo_1based<'py>(
    py: Python<'py>,
    row_ptr: &Bound<'py, PyAny>,
    col_idx: &Bound<'py, PyAny>,
    n_src: crate::ffi::StrictUsize,
    index_dtype: &str,
) -> PyResult<Bound<'py, PyTuple>> {
    let n_src = n_src.0;
    let rp_b = borrow_1d::<u64>(py, row_ptr, "row_ptr", "uint64")?;
    let ci_b = borrow_1d::<u32>(py, col_idx, "col_idx", "uint32")?;
    let rp = rp_b.as_slice();
    let ci = ci_b.as_slice();
    match index_dtype.trim().to_ascii_lowercase().as_str() {
        "int32" | "i4" => csr_to_coo_typed::<i32>(py, rp, ci, n_src),
        "int64" | "i8" => csr_to_coo_typed::<i64>(py, rp, ci, n_src),
        "uint32" | "u4" => csr_to_coo_typed::<u32>(py, rp, ci, n_src),
        "uint64" | "u8" => csr_to_coo_typed::<u64>(py, rp, ci, n_src),
        other => Err(PyValueError::new_err(format!(
            "unsupported index_dtype {other:?}; expected 'int32', 'int64', 'uint32', or 'uint64'"
        ))),
    }
}

/// Sort columns within each CSR row and sum duplicate `(row, col)` entries of a 0-based CSR
/// triplet, returning new canonical `(row_ptr, col_idx, weights)` arrays.
#[pyfunction]
#[pyo3(signature = (row_ptr, col_idx, weights))]
fn finalize_csr_rows<'py>(
    py: Python<'py>,
    row_ptr: &Bound<'py, PyAny>,
    col_idx: &Bound<'py, PyAny>,
    weights: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyTuple>> {
    let rp_b = borrow_1d::<u64>(py, row_ptr, "row_ptr", "uint64")?;
    let ci_b = borrow_1d::<u32>(py, col_idx, "col_idx", "uint32")?;
    let w_b = borrow_1d::<f64>(py, weights, "weights", "float64")?;
    let rp = rp_b.as_slice().to_vec();
    let ci = ci_b.as_slice().to_vec();
    let w = w_b.as_slice().to_vec();
    let (rp, ci, w) =
        detach_scoped(py, || rs_canonicalize_csr_rows(rp, ci, w)).map_err(error_to_py)?;
    PyTuple::new(
        py,
        [
            rp.into_pyarray(py).into_any(),
            ci.into_pyarray(py).into_any(),
            w.into_pyarray(py).into_any(),
        ],
    )
}

/// Register sparse weight interoperability functions on `fullpos._fullpos_rs`.
pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(coo_1based_to_csr, m)?)?;
    m.add_function(wrap_pyfunction!(finalize_csr_rows, m)?)?;
    m.add_function(wrap_pyfunction!(csr_to_coo_1based, m)?)?;
    Ok(())
}
