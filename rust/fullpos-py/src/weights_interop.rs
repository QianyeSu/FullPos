//! PyO3 zero-copy bindings for 1-based COO <-> 0-based CSR sparse weight conversions
//! (`fullpos_horizontal::weights_interop`).

use fullpos_horizontal::vector::ZeroAllocFloat;
use fullpos_horizontal::{
    coo_1based_to_csr as rs_coo_1based_to_csr, csr_to_coo_1based as rs_csr_to_coo_1based,
    CsrWeights, OneBasedIndex,
};
use numpy::{
    dtype, Element, IntoPyArray, PyArrayDescrMethods, PyUntypedArray, PyUntypedArrayMethods,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyTuple;

use crate::ffi::{borrow_1d, is_f32_ndim, Buf1D};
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
    if let Ok(arr) = obj.cast::<PyUntypedArray>() {
        if arr.ndim() != 1 {
            return Err(PyValueError::new_err(format!(
                "{label} must be a 1D array, got {}D",
                arr.ndim()
            )));
        }
        let dt = arr.dtype();
        if dt.is_equiv_to(&dtype::<i32>(py)) {
            return Ok(BorrowedIndex1D::I32(borrow_1d::<i32>(
                py, obj, label, "int32",
            )?));
        }
        if dt.is_equiv_to(&dtype::<i64>(py)) {
            return Ok(BorrowedIndex1D::I64(borrow_1d::<i64>(
                py, obj, label, "int64",
            )?));
        }
        if dt.is_equiv_to(&dtype::<u32>(py)) {
            return Ok(BorrowedIndex1D::U32(borrow_1d::<u32>(
                py, obj, label, "uint32",
            )?));
        }
        if dt.is_equiv_to(&dtype::<u64>(py)) {
            return Ok(BorrowedIndex1D::U64(borrow_1d::<u64>(
                py, obj, label, "uint64",
            )?));
        }
        if dt.is_equiv_to(&dtype::<f32>(py))
            || dt.is_equiv_to(&dtype::<f64>(py))
            || dt.is_equiv_to(&dtype::<bool>(py))
        {
            return Err(PyValueError::new_err(format!(
                "{label} must be an integer index array"
            )));
        }
    }
    Ok(BorrowedIndex1D::I64(borrow_1d::<i64>(
        py, obj, label, "int64",
    )?))
}

fn is_f32_1d(py: Python<'_>, obj: &Bound<'_, PyAny>) -> bool {
    is_f32_ndim(py, obj, 1)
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

fn coo_to_csr_with_col_and_weight<'py, R: OneBasedIndex, W: Element + ZeroAllocFloat>(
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

fn coo_to_csr_typed<'py, W: Element + ZeroAllocFloat>(
    py: Python<'py>,
    row_b: &BorrowedIndex1D<'py>,
    col_b: &BorrowedIndex1D<'py>,
    weights_obj: &Bound<'py, PyAny>,
    dtype_name: &str,
    n_tgt: usize,
    n_src: usize,
) -> PyResult<Bound<'py, PyTuple>> {
    let w_b = borrow_1d::<W>(py, weights_obj, "weights", dtype_name)?;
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
    n_tgt: usize,
    n_src: usize,
) -> PyResult<Bound<'py, PyTuple>> {
    let row_b = borrow_index_1d(py, row_1based, "row_1based")?;
    let col_b = borrow_index_1d(py, col_1based, "col_1based")?;
    if is_f32_1d(py, weights) {
        coo_to_csr_typed::<f32>(py, &row_b, &col_b, weights, "float32", n_tgt, n_src)
    } else {
        coo_to_csr_typed::<f64>(py, &row_b, &col_b, weights, "float64", n_tgt, n_src)
    }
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
    n_src: usize,
    index_dtype: &str,
) -> PyResult<Bound<'py, PyTuple>> {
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

/// Register sparse weight interoperability functions on `fullpos._fullpos_rs`.
pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(coo_1based_to_csr, m)?)?;
    m.add_function(wrap_pyfunction!(csr_to_coo_1based, m)?)?;
    Ok(())
}
