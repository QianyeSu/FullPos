"""Regression tests for the FullposError hierarchy, exports, PyO3 mapping, and recovery hints."""

from __future__ import annotations

import subprocess
import sys

import numpy as np
import pytest
import xarray as xr

import fullpos
import fullpos.api as fp_api
import fullpos.errors as fp_errors
from fullpos import (
    FullposArgumentError,
    FullposBackendError,
    FullposDimensionError,
    FullposError,
    FullposGridError,
    FullposNotImplementedError,
    FullposNumericalError,
    FullposTypeError,
    FullposValueError,
    Regridder,
)
from fullpos.errors import format_error_message
from fullpos.grids import from_grid_spec, infer_grid_from_attrs, parse_grid, regular_latlon_grid
from fullpos.vertical import ThermodynamicConstants

ALL_ERROR_NAMES = (
    "FullposError",
    "FullposValueError",
    "FullposArgumentError",
    "FullposDimensionError",
    "FullposGridError",
    "FullposTypeError",
    "FullposNumericalError",
    "FullposNotImplementedError",
    "FullposBackendError",
)


def test_top_level_and_api_exports() -> None:
    assert fullpos.errors is fp_errors
    for name in ALL_ERROR_NAMES:
        err_cls = getattr(fp_errors, name)
        assert getattr(fullpos, name) is err_cls
        with pytest.warns(DeprecationWarning, match=f"from fullpos import {name}"):
            assert getattr(fp_api, name) is err_cls
        assert name in fullpos.__all__
        assert name not in fp_api.__all__
        assert name in fp_errors.__all__


def test_error_hierarchy_and_builtin_compatibility() -> None:
    assert issubclass(FullposError, Exception)

    assert issubclass(FullposValueError, FullposError)
    assert issubclass(FullposValueError, ValueError)

    for sub in (FullposArgumentError, FullposDimensionError, FullposGridError):
        assert issubclass(sub, FullposValueError)
        assert issubclass(sub, FullposError)
        assert issubclass(sub, ValueError)

    assert issubclass(FullposTypeError, FullposError)
    assert issubclass(FullposTypeError, TypeError)

    assert issubclass(FullposNumericalError, FullposError)
    assert issubclass(FullposNumericalError, RuntimeError)

    assert issubclass(FullposBackendError, FullposError)
    assert issubclass(FullposBackendError, RuntimeError)

    assert issubclass(FullposNotImplementedError, FullposError)
    assert issubclass(FullposNotImplementedError, NotImplementedError)


def test_format_error_message_and_hint_kwarg() -> None:
    assert format_error_message("bad grid") == "bad grid"
    assert format_error_message("bad grid", hint=None) == "bad grid"
    assert format_error_message("bad grid", hint="   ") == "bad grid"
    assert (
        format_error_message("bad grid", hint="Use 'O320'.")
        == "bad grid. Hint: Use 'O320'."
    )
    assert (
        format_error_message("bad grid.", hint="Use 'O320'.")
        == "bad grid. Hint: Use 'O320'."
    )

    err = FullposGridError("unknown grid", hint="Try 'O320' or 'LL0.25'.")
    assert isinstance(err, ValueError)
    assert isinstance(err, FullposError)
    assert str(err) == "unknown grid. Hint: Try 'O320' or 'LL0.25'."

    multi = FullposArgumentError("msg", 42, hint="check arg")
    assert multi.args == ("msg. Hint: check arg", 42)

    hint_only = FullposError(hint="Use 'O320'.")
    assert str(hint_only) == "Hint: Use 'O320'."
    assert hint_only.args == ("Hint: Use 'O320'.",)

    blank_hint = FullposError(hint="   ")
    assert blank_hint.args == ()


def test_pyo3_error_mapping_and_builtin_catch() -> None:
    from fullpos import _fullpos_rs
    from fullpos.vertical import StreamingColumnIntegralAccumulator, verderfe

    # InvalidGrid -> FullposGridError (and ValueError)
    pl_bad = np.array([20, 12, 12, 20], dtype=np.int64)
    with pytest.raises(FullposGridError, match="non-decreasing") as grid_exc:
        _fullpos_rs.fit(np.zeros(int(pl_bad.sum()), dtype=np.float64), pl_bad, 7)
    assert isinstance(grid_exc.value, (FullposValueError, FullposError, ValueError))

    # DimensionMismatch / len_mismatch_err -> FullposDimensionError (and ValueError)
    pl_ok = np.array([12, 20, 20, 12], dtype=np.int64)
    with pytest.raises(FullposDimensionError, match="expected 64") as dim_exc:
        _fullpos_rs.synthesis_into(
            np.zeros(20, dtype=np.float64),
            pl_ok,
            3,
            np.zeros(5, dtype=np.float64),
        )
    assert isinstance(dim_exc.value, (FullposValueError, FullposError, ValueError))

    # InvalidArgument -> FullposArgumentError (and ValueError)
    with pytest.raises(FullposArgumentError, match="num_threads") as arg_exc:
        _fullpos_rs.set_scoped_threads(0)
    assert isinstance(arg_exc.value, (FullposValueError, FullposError, ValueError))

    # NumericalError -> FullposNumericalError (and RuntimeError)
    pin_nan = np.array([[1.0, np.nan, 3.0, 4.0]], dtype=np.float64)
    delph = np.ones((1, 3), dtype=np.float64)
    rdelpf = np.ones((1, 4), dtype=np.float64)
    deta_ratio = np.ones(3, dtype=np.float64)
    with pytest.raises(FullposNumericalError, match="must be finite") as num_exc:
        verderfe(pin_nan, delph, rdelpf, deta_ratio)
    assert isinstance(num_exc.value, (FullposError, RuntimeError))

    # NotImplemented -> FullposNotImplementedError (and NotImplementedError)
    acc = StreamingColumnIntegralAccumulator.full_pressure_chunked("ivt", ncol=2, nlev=3)
    with pytest.raises(FullposNotImplementedError, match="not yet implemented") as ni_exc:
        acc.update_ivt(
            0,
            2,
            np.ones((2, 2), dtype=np.float64),
            np.ones((2, 2), dtype=np.float64),
            np.ones((2, 2), dtype=np.float64),
            p_chunk=np.array([[10000.0, 10000.0], [50000.0, 50000.0]], dtype=np.float64),
        )
    assert isinstance(ni_exc.value, (FullposError, NotImplementedError))

    # Migrated FFI helpers: ensure_int_1d_obj (ndim & dtype), borrow_mut_c_array, ndim checks
    with pytest.raises(FullposDimensionError, match="must be a 1D array"):
        _fullpos_rs.fit(np.zeros(64, dtype=np.float64), np.zeros((2, 2), dtype=np.int64), 3)
    with pytest.raises(FullposArgumentError, match="must be an integer array"):
        _fullpos_rs.fit(np.zeros(64, dtype=np.float64), np.array([12.0, 20.0, 20.0, 12.0]), 3)
    with pytest.raises(FullposArgumentError, match="C-contiguous"):
        _fullpos_rs.synthesis_into(
            np.zeros(20, dtype=np.float64),
            pl_ok,
            3,
            np.zeros(128, dtype=np.float64)[::2],
        )

    # FFI unknown_key_err -> FullposArgumentError (and ValueError)
    with pytest.raises(FullposArgumentError, match="unknown") as key_exc:
        ThermodynamicConstants.from_mapping({"not_a_field": 1.0})
    assert isinstance(key_exc.value, ValueError)

    # FFI PyTypeError helpers -> FullposTypeError (and TypeError)
    with pytest.raises(FullposTypeError, match="finite float") as type_exc:
        ThermodynamicConstants.from_mapping({"g": "invalid"})  # type: ignore[dict-item]
    assert isinstance(type_exc.value, (FullposError, TypeError))

    with pytest.raises(FullposTypeError, match="keys must be str"):
        ThermodynamicConstants.from_mapping({1: 9.8})  # type: ignore[dict-item]


def test_pyo3_falls_back_when_errors_module_unavailable() -> None:
    code = (
        "import sys, numpy as np\n"
        "sys.modules['fullpos.errors'] = None\n"
        "import fullpos._fullpos_rs as rs\n"
        "try:\n"
        "    rs.set_scoped_threads(0)\n"
        "except ValueError as exc:\n"
        "    assert type(exc) is ValueError, f'expected raw ValueError, got {type(exc)}'\n"
        "    assert 'num_threads' in str(exc)\n"
        "else:\n"
        "    raise AssertionError('expected ValueError')\n"
        "pl_bad = np.array([20, 12, 12, 20], dtype=np.int64)\n"
        "try:\n"
        "    rs.fit(np.zeros(int(pl_bad.sum()), dtype=np.float64), pl_bad, 7)\n"
        "except ValueError as exc:\n"
        "    assert type(exc) is ValueError, f'expected raw ValueError, got {type(exc)}'\n"
        "    assert 'non-decreasing' in str(exc)\n"
        "else:\n"
        "    raise AssertionError('expected ValueError')\n"
        "print('FALLBACK_OK')\n"
    )
    proc = subprocess.run(
        [sys.executable, "-B", "-c", code],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "FALLBACK_OK" in proc.stdout


def test_python_validators_raise_typed_errors_with_hints() -> None:
    # grids.py
    with pytest.raises(FullposGridError, match="Hint:"):
        parse_grid("Z99")
    with pytest.raises(FullposGridError, match="Hint:"):
        regular_latlon_grid(resolution=-1.0)
    with pytest.raises(FullposGridError, match="Hint:"):
        infer_grid_from_attrs({})
    with pytest.raises(FullposGridError, match="Hint:"):
        from_grid_spec(123)  # type: ignore[arg-type]

    # interpolation/regridder.py
    with pytest.raises(FullposGridError, match="Hint:"):
        Regridder("O4", "LL1.0", method="spectral")
    with pytest.raises(FullposArgumentError, match="Hint:"):
        Regridder("O4", "O8", method="bilinear", monotonic=True, shape_preserving=False)
    with pytest.raises(FullposTypeError, match="Hint:"):
        Regridder("O4", "O8", method="linear", bogus_kwarg=1)

    # _physics/_dispatch.py
    from fullpos._physics._dispatch import _normalize_axis, _resolve_column_primary, _validate_integer_cast

    with pytest.raises(FullposTypeError, match="Hint:"):
        _validate_integer_cast(np.array([1.5]), np.dtype(np.uint8))
    with pytest.raises(FullposDimensionError, match="Hint:"):
        _normalize_axis(0, 0)
    with pytest.raises(FullposArgumentError, match="Hint:"):
        _normalize_axis(5, 2)
    with pytest.raises(FullposTypeError, match="Hint:"):
        _resolve_column_primary(xr.Dataset(), vertical_dim=None, axis=0, operator="test_op")

    # xarray_accessor.py
    fullpos.register_xarray_accessor()
    ds = xr.Dataset({"foo": (("level", "x"), np.ones((3, 4), dtype=np.float64))})
    with pytest.raises(FullposDimensionError, match="Hint:"):
        ds.fp.plan_worker_pool(task_count=2, level_dim="nonexistent")
    with pytest.raises(FullposArgumentError, match="Hint:"):
        ds.fp.streaming_budget(
            du=np.ones(4),
            dv=None,
            u_var="foo",
            v_var="foo",
            q_var="foo",
            t_var="foo",
        )


def test_error_imports_preserve_lazy_startup() -> None:
    code = (
        "import sys\n"
        "import fullpos\n"
        "from fullpos import FullposError, FullposGridError, FullposDimensionError\n"
        "from fullpos.api import FullposArgumentError, FullposTypeError\n"
        "import fullpos.errors\n"
        "for heavy in ('numpy', 'xarray', 'pandas', 'dask', 'fullpos._fullpos_rs'):\n"
        "    assert heavy not in sys.modules, f'{heavy} leaked on error import'\n"
        "assert issubclass(FullposGridError, (FullposError, ValueError))\n"
        "assert issubclass(FullposArgumentError, (FullposError, ValueError))\n"
        "assert issubclass(FullposTypeError, (FullposError, TypeError))\n"
        "print('LAZY_OK')\n"
    )
    proc = subprocess.run(
        [sys.executable, "-B", "-c", code],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "LAZY_OK" in proc.stdout
