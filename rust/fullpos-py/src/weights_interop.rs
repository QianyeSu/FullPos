//! PyO3 zero-copy bindings for 1-based COO <-> 0-based CSR sparse weight conversions
//! (`fullpos_horizontal::weights_interop`).

use fullpos_horizontal::{
    canonicalize_csr_rows as rs_canonicalize_csr_rows, coo_1based_to_csr_f32,
    coo_1based_to_csr_f64, csr_to_coo_1based_i32, csr_to_coo_1based_i64, csr_to_coo_1based_u32,
    csr_to_coo_1based_u64, CsrWeights, OneBasedIndexSlice,
};
use numpy::{
    dtype, Element, IntoPyArray, PyArrayDescrMethods, PyUntypedArray, PyUntypedArrayMethods,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyTuple;

use crate::ffi::{borrow_1d, ensure_int_1d_obj, is_f32_ndim, Buf1D, FfiFloat};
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

impl BorrowedIndex1D<'_> {
    fn as_one_based_slice(&self) -> OneBasedIndexSlice<'_> {
        match self {
            Self::I32(b) => OneBasedIndexSlice::I32(b.as_slice()),
            Self::I64(b) => OneBasedIndexSlice::I64(b.as_slice()),
            Self::U32(b) => OneBasedIndexSlice::U32(b.as_slice()),
            Self::U64(b) => OneBasedIndexSlice::U64(b.as_slice()),
        }
    }
}

fn coo_to_csr_typed<'py, W: FfiFloat>(
    py: Python<'py>,
    row_b: &BorrowedIndex1D<'py>,
    col_b: &BorrowedIndex1D<'py>,
    weights_obj: &Bound<'py, PyAny>,
    n_tgt: usize,
    n_src: usize,
    kernel: fn(
        OneBasedIndexSlice<'_>,
        OneBasedIndexSlice<'_>,
        &[W],
        usize,
        usize,
    ) -> fullpos_core::Result<CsrWeights>,
) -> PyResult<Bound<'py, PyTuple>> {
    let w_b = borrow_1d::<W>(py, weights_obj, "weights", W::DTYPE_NAME)?;
    let w_s = w_b.as_slice();
    let row_s = row_b.as_one_based_slice();
    let col_s = col_b.as_one_based_slice();
    let csr = detach_scoped(py, || kernel(row_s, col_s, w_s, n_tgt, n_src)).map_err(error_to_py)?;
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
    if is_f32_ndim(py, weights, 1) {
        coo_to_csr_typed::<f32>(
            py,
            &row_b,
            &col_b,
            weights,
            n_tgt,
            n_src,
            coo_1based_to_csr_f32,
        )
    } else {
        coo_to_csr_typed::<f64>(
            py,
            &row_b,
            &col_b,
            weights,
            n_tgt,
            n_src,
            coo_1based_to_csr_f64,
        )
    }
}

fn csr_to_coo_typed<'py, I: Element + Send>(
    py: Python<'py>,
    rp: &[u64],
    ci: &[u32],
    n_src: usize,
    kernel: fn(&[u64], &[u32], usize) -> fullpos_core::Result<(Vec<I>, Vec<I>)>,
) -> PyResult<Bound<'py, PyTuple>> {
    let (row_1, col_1) = detach_scoped(py, || kernel(rp, ci, n_src)).map_err(error_to_py)?;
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
        "int32" | "i4" => csr_to_coo_typed::<i32>(py, rp, ci, n_src, csr_to_coo_1based_i32),
        "int64" | "i8" => csr_to_coo_typed::<i64>(py, rp, ci, n_src, csr_to_coo_1based_i64),
        "uint32" | "u4" => csr_to_coo_typed::<u32>(py, rp, ci, n_src, csr_to_coo_1based_u32),
        "uint64" | "u8" => csr_to_coo_typed::<u64>(py, rp, ci, n_src, csr_to_coo_1based_u64),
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
