"""Regression tests for the FullposError hierarchy, exports, PyO3 mapping, and recovery hints."""

from __future__ import annotations

import subprocess
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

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
    ThermodynamicConstants,
    horizontal_interpolate,
    regular_latlon_grid,
    spectral as spectral_mod,
    spectral_filter_fused,
)
from fullpos.errors import format_error_message
from fullpos.filters import spectral as filter_spectral_mod
from fullpos.grids import (
    classic_reduced_grid_from_pl,
    from_grid_spec,
    healpix_grid,
    infer_grid_from_attrs,
    parse_grid,
)
from fullpos.interpolation import _weights as weights_mod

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
        assert getattr(fp_api, name) is err_cls
        assert name in fullpos.__all__
        assert name in fp_api.__all__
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
    from fullpos import StreamingColumnIntegralAccumulator, _fullpos_rs, verderfe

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

    # InvalidArgument -> FullposArgumentError (and FullposValueError, ValueError)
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
    acc = StreamingColumnIntegralAccumulator.full_pressure_chunked(
        "ivt", ncol=2, nlev=3
    )
    with pytest.raises(
        FullposNotImplementedError, match="not yet implemented"
    ) as ni_exc:
        acc.update_ivt(
            0,
            2,
            np.ones((2, 2), dtype=np.float64),
            np.ones((2, 2), dtype=np.float64),
            np.ones((2, 2), dtype=np.float64),
            p_chunk=np.array(
                [[10000.0, 10000.0], [50000.0, 50000.0]], dtype=np.float64
            ),
        )
    assert isinstance(ni_exc.value, (FullposError, NotImplementedError))

    # Migrated FFI helpers: ensure_int_1d_obj (ndim & dtype), borrow_mut_c_array, ndim checks
    with pytest.raises(FullposDimensionError, match="must be a 1D array"):
        _fullpos_rs.fit(
            np.zeros(64, dtype=np.float64), np.zeros((2, 2), dtype=np.int64), 3
        )
    with pytest.raises(FullposArgumentError, match="must be an integer array"):
        _fullpos_rs.fit(
            np.zeros(64, dtype=np.float64), np.array([12.0, 20.0, 20.0, 12.0]), 3
        )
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
    from fullpos._physics._dispatch import (
        _normalize_axis,
        _resolve_column_primary,
        _validate_integer_cast,
    )

    with pytest.raises(FullposTypeError, match="Hint:"):
        _validate_integer_cast(np.array([1.5]), np.dtype(np.uint8))
    with pytest.raises(FullposDimensionError, match="Hint:"):
        _normalize_axis(0, 0)
    with pytest.raises(FullposArgumentError, match="Hint:"):
        _normalize_axis(5, 2)
    with pytest.raises(FullposTypeError, match="Hint:"):
        _resolve_column_primary(
            xr.Dataset(), vertical_dim=None, axis=0, operator="test_op"
        )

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
        "from fullpos import (\n"
        "    FullposArgumentError,\n"
        "    FullposBackendError,\n"
        "    FullposDimensionError,\n"
        "    FullposError,\n"
        "    FullposGridError,\n"
        "    FullposNotImplementedError,\n"
        "    FullposNumericalError,\n"
        "    FullposTypeError,\n"
        "    FullposValueError,\n"
        ")\n"
        "from fullpos.api import FullposArgumentError as ApiArgError, FullposTypeError as ApiTypeError\n"
        "import fullpos.errors\n"
        "for heavy in ('numpy', 'xarray', 'pandas', 'dask', 'fullpos._fullpos_rs'):\n"
        "    assert heavy not in sys.modules, f'{heavy} leaked on error import'\n"
        "assert ApiArgError is FullposArgumentError\n"
        "assert ApiTypeError is FullposTypeError\n"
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


@pytest.mark.parametrize(
    "caller_exc",
    [
        ValueError("bad value"),
        TypeError("bad type"),
        FullposValueError("bad fullpos value"),
        FullposArgumentError("bad fullpos arg"),
        FullposGridError("bad grid"),
        FullposDimensionError("bad dims"),
        FullposTypeError("bad fullpos type"),
        FullposNumericalError("non-finite input"),
        FullposNotImplementedError("not implemented yet"),
    ],
)
def test_call_ectrans_tracked_passes_through_caller_errors(
    caller_exc: Exception,
) -> None:
    spectral_mod._call_ectrans_tracked(lambda: None, err_msg="init")

    def _fail() -> None:
        raise caller_exc

    with pytest.raises(type(caller_exc)) as exc_info:
        spectral_mod._call_ectrans_tracked(_fail, err_msg="backend failed")
    assert exc_info.value is caller_exc
    with spectral_mod._NATIVE_STATUS_LOCK:
        assert spectral_mod._NATIVE_LAST_OK is True
        assert spectral_mod._NATIVE_FAILURE is None


def test_call_ectrans_tracked_wraps_backend_failures_with_root_cause() -> None:
    root = RuntimeError("internal FFT failure")

    def _fail() -> None:
        raise root

    with pytest.raises(FullposBackendError) as exc_info:
        spectral_mod._call_ectrans_tracked(_fail, err_msg="backend failed")
    assert isinstance(exc_info.value, FullposError)
    assert isinstance(exc_info.value, RuntimeError)
    assert "backend failed: internal FFT failure" in str(exc_info.value)
    assert exc_info.value.__cause__ is root

    direct = FullposBackendError("direct backend fault")

    def _fail_direct() -> None:
        raise direct

    with pytest.raises(FullposBackendError) as direct_info:
        spectral_mod._call_ectrans_tracked(_fail_direct, err_msg="backend failed")
    assert direct_info.value is direct
    with spectral_mod._NATIVE_STATUS_LOCK:
        assert spectral_mod._NATIVE_LAST_OK is False
        assert spectral_mod._NATIVE_FAILURE is direct

    spectral_mod._call_ectrans_tracked(lambda: None, err_msg="reset")


def test_call_ectrans_tracked_concurrent_status_updates_no_torn_state() -> None:
    errors: list[str] = []
    stop_event = threading.Event()
    barrier = threading.Barrier(5)

    def _ok_worker() -> None:
        barrier.wait()
        for _ in range(200):
            spectral_mod._call_ectrans_tracked(lambda: 42, err_msg="ok")

    def _fail_worker() -> None:
        barrier.wait()
        for i in range(200):
            try:
                spectral_mod._call_ectrans_tracked(
                    lambda idx=i: (_ for _ in ()).throw(RuntimeError(f"err-{idx}")),
                    err_msg="boom",
                )
            except FullposBackendError:
                pass

    def _reader() -> None:
        barrier.wait()
        while not stop_event.is_set():
            with spectral_mod._NATIVE_STATUS_LOCK:
                ok = spectral_mod._NATIVE_LAST_OK
                failure = spectral_mod._NATIVE_FAILURE
            if ok and failure is not None:
                errors.append(f"torn state: ok=True with failure={failure!r}")

    threads = [
        threading.Thread(target=_ok_worker),
        threading.Thread(target=_ok_worker),
        threading.Thread(target=_fail_worker),
        threading.Thread(target=_fail_worker),
    ]
    reader = threading.Thread(target=_reader)
    for t in threads:
        t.start()
    reader.start()
    for t in threads:
        t.join()
    stop_event.set()
    reader.join()

    # Reset cleanly to a known good state so subsequent tests see healthy status.
    spectral_mod._call_ectrans_tracked(lambda: None, err_msg="reset")
    assert not errors, "; ".join(errors)


def test_fused_spectral_filter_propagates_caller_errors_and_wraps_backend_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    grid = parse_grid("F8")
    data = np.zeros((grid.nlat, grid.work_nlon), dtype=np.float64)

    # 1. Native invalid grid raises FullposGridError directly on spectral_filter_fused
    bad_grid = classic_reduced_grid_from_pl(2, [20, 6, 6, 20])
    with pytest.raises(FullposGridError, match="non-decreasing"):
        spectral_filter_fused(
            np.zeros(bad_grid.size, dtype=np.float64), grid=bad_grid, ntrunc=3
        )

    # 2. Caller TypeError / NumericalError / direct BackendError pass through unwrapped
    def _raise_type_error(*_args: object, **_kwargs: object) -> object:
        raise FullposTypeError("unsupported dtype")

    monkeypatch.setattr(
        filter_spectral_mod,
        "_import_native_filter_backend",
        lambda: SimpleNamespace(spectral_filter_fused=_raise_type_error),
    )
    with pytest.raises(FullposTypeError, match="unsupported dtype"):
        spectral_filter_fused(data, grid=grid, ntrunc=7)

    num_err = FullposNumericalError("non-finite input")

    def _raise_numerical(*_args: object, **_kwargs: object) -> object:
        raise num_err

    monkeypatch.setattr(
        filter_spectral_mod,
        "_import_native_filter_backend",
        lambda: SimpleNamespace(spectral_filter_fused=_raise_numerical),
    )
    with pytest.raises(FullposNumericalError, match="non-finite input") as num_info:
        spectral_filter_fused(data, grid=grid, ntrunc=7)
    assert num_info.value is num_err

    direct_backend_err = FullposBackendError("direct fused fault")

    def _raise_direct_backend(*_args: object, **_kwargs: object) -> object:
        raise direct_backend_err

    monkeypatch.setattr(
        filter_spectral_mod,
        "_import_native_filter_backend",
        lambda: SimpleNamespace(spectral_filter_fused=_raise_direct_backend),
    )
    with pytest.raises(FullposBackendError, match="direct fused fault") as direct_info:
        spectral_filter_fused(data, grid=grid, ntrunc=7)
    assert direct_info.value is direct_backend_err

    # 3. Genuine backend RuntimeError wraps into FullposBackendError with root cause in message
    root = RuntimeError("fused kernel fault")

    def _raise_runtime(*_args: object, **_kwargs: object) -> object:
        raise root

    monkeypatch.setattr(
        filter_spectral_mod,
        "_import_native_filter_backend",
        lambda: SimpleNamespace(spectral_filter_fused=_raise_runtime),
    )
    with pytest.raises(FullposBackendError, match="fused kernel fault") as exc_info:
        spectral_filter_fused(data, grid=grid, ntrunc=7)
    assert exc_info.value.__cause__ is root


def test_interpolation_not_implemented_raises_fullpos_subclass(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    hp = healpix_grid(4)
    vals = np.ones(hp.size, dtype=np.float64)
    mask = np.ones(hp.size, dtype=bool)
    with pytest.raises(FullposNotImplementedError) as exc_hp:
        horizontal_interpolate(
            vals,
            source_grid=hp,
            target_grid="F4",
            source_mask=mask,
        )
    assert isinstance(exc_hp.value, FullposError)
    assert isinstance(exc_hp.value, NotImplementedError)

    monkeypatch.setattr(weights_mod.sys, "byteorder", "big")
    with pytest.raises(FullposNotImplementedError) as exc_save:
        weights_mod.write_fpw(
            tmp_path / "dummy.fpw",
            source_grid=parse_grid("F4"),
            target_grid=parse_grid("F4"),
            method="bilinear",
            method_kwargs={},
            polar_mode="symmetric",
            missing_policy="error",
            nonlinear=None,
            n_src=1,
            n_tgt=1,
            row_ptr=np.array([0, 1], dtype=np.uint64),
            col_idx=np.array([0], dtype=np.uint32),
            weights=np.array([1.0], dtype=np.float64),
            fullpos_version=fullpos.__version__,
        )
    assert isinstance(exc_save.value, FullposError)
    assert isinstance(exc_save.value, NotImplementedError)

    with pytest.raises(FullposNotImplementedError) as exc_load:
        weights_mod.read_fpw(tmp_path / "dummy.fpw")
    assert isinstance(exc_load.value, FullposError)
    assert isinstance(exc_load.value, NotImplementedError)
