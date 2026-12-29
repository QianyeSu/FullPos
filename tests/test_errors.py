from __future__ import annotations

import subprocess
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import fullpos
from fullpos import (
    FullposBackendError,
    FullposDimensionError,
    FullposError,
    FullposGridError,
    FullposNotImplementedError,
    FullposNumericalError,
    FullposTypeError,
    FullposValueError,
    StreamingColumnIntegralAccumulator,
    horizontal_interpolate,
    spectral_filter_fused,
)
from fullpos import errors as errors_mod
from fullpos import spectral as spectral_mod
from fullpos.filters import spectral as filter_spectral_mod
from fullpos.grids import classic_reduced_grid_from_pl, healpix_grid, parse_grid
from fullpos.interpolation import _weights as weights_mod


ALL_ERROR_CLASSES = (
    FullposError,
    FullposValueError,
    FullposGridError,
    FullposDimensionError,
    FullposTypeError,
    FullposNumericalError,
    FullposNotImplementedError,
    FullposBackendError,
)


def test_top_level_exports_and_all() -> None:
    for cls in ALL_ERROR_CLASSES:
        name = cls.__name__
        assert getattr(fullpos, name) is cls
        assert getattr(errors_mod, name) is cls
        assert name in fullpos.__all__
        assert name in errors_mod.__all__


def test_top_level_error_imports_stay_lazy() -> None:
    code = (
        "import sys\n"
        "from fullpos import (\n"
        "    FullposError,\n"
        "    FullposValueError,\n"
        "    FullposGridError,\n"
        "    FullposDimensionError,\n"
        "    FullposTypeError,\n"
        "    FullposNumericalError,\n"
        "    FullposBackendError,\n"
        "    FullposNotImplementedError,\n"
        ")\n"
        "assert 'fullpos._fullpos_rs' not in sys.modules\n"
        "assert 'numpy' not in sys.modules\n"
    )
    proc = subprocess.run(
        [sys.executable, "-B", "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"


@pytest.mark.parametrize(
    ("cls", "expected_bases"),
    [
        (FullposError, (Exception,)),
        (FullposValueError, (FullposError, ValueError)),
        (FullposGridError, (FullposValueError, FullposError, ValueError)),
        (FullposDimensionError, (FullposValueError, FullposError, ValueError)),
        (FullposTypeError, (FullposError, TypeError)),
        (FullposNumericalError, (FullposError, RuntimeError)),
        (FullposNotImplementedError, (FullposError, NotImplementedError)),
        (FullposBackendError, (FullposError, RuntimeError)),
    ],
)
def test_dual_inheritance_hierarchy(cls: type[Exception], expected_bases: tuple[type[Exception], ...]) -> None:
    err = cls("sample diagnostic")
    for base in expected_bases:
        assert issubclass(cls, base)
        assert isinstance(err, base)


def test_pyo3_error_mapping_all_five_rust_variants() -> None:
    from fullpos import _fullpos_rs

    # 1. InvalidArgument -> FullposValueError (and FullposError, ValueError)
    pl_ok = np.array([8, 8], dtype=np.int64)
    with pytest.raises(FullposValueError) as exc_arg:
        _fullpos_rs.fit(np.zeros(16, dtype=np.float64), pl_ok, -1)
    assert isinstance(exc_arg.value, FullposError)
    assert isinstance(exc_arg.value, ValueError)

    # 2. InvalidGrid -> FullposGridError (and FullposValueError, FullposError, ValueError)
    pl_bad = np.array([20, 12, 12, 20], dtype=np.int64)
    with pytest.raises(FullposGridError, match="non-decreasing") as exc_grid:
        _fullpos_rs.fit(np.zeros(int(pl_bad.sum()), dtype=np.float64), pl_bad, 7)
    assert isinstance(exc_grid.value, FullposValueError)
    assert isinstance(exc_grid.value, FullposError)
    assert isinstance(exc_grid.value, ValueError)

    # 3. DimensionMismatch -> FullposDimensionError (and FullposValueError, FullposError, ValueError)
    with pytest.raises(FullposDimensionError, match="dimension mismatch") as exc_dim:
        _fullpos_rs.solve_spherical_poisson(np.zeros(5, dtype=np.float64), pl_ok, 1)
    assert isinstance(exc_dim.value, FullposValueError)
    assert isinstance(exc_dim.value, FullposError)
    assert isinstance(exc_dim.value, ValueError)

    # 4. NumericalError -> FullposNumericalError (and FullposError, RuntimeError)
    rhs = np.zeros(16, dtype=np.float64)
    rhs[0] = np.nan
    with pytest.raises(FullposNumericalError, match="non-finite") as exc_num:
        _fullpos_rs.solve_spherical_poisson(rhs, pl_ok, 1)
    assert isinstance(exc_num.value, FullposError)
    assert isinstance(exc_num.value, RuntimeError)

    # 5. NotImplemented -> FullposNotImplementedError (and FullposError, NotImplementedError)
    acc = StreamingColumnIntegralAccumulator.full_pressure_chunked(
        "ivt",
        ncol=2,
        nlev=2,
    )
    with pytest.raises(FullposNotImplementedError, match="not yet implemented") as exc_ni:
        acc.update_ivt(
            0,
            2,
            np.ones((2, 2), dtype=np.float64),
            np.ones((2, 2), dtype=np.float64),
            np.ones((2, 2), dtype=np.float64),
            p_chunk=np.array([50_000.0, 100_000.0], dtype=np.float64),
        )
    assert isinstance(exc_ni.value, FullposError)
    assert isinstance(exc_ni.value, NotImplementedError)


@pytest.mark.parametrize(
    "caller_exc",
    [
        ValueError("bad value"),
        TypeError("bad type"),
        FullposValueError("bad fullpos value"),
        FullposGridError("bad grid"),
        FullposDimensionError("bad dims"),
        FullposTypeError("bad fullpos type"),
        FullposNotImplementedError("not implemented yet"),
    ],
)
def test_call_ectrans_tracked_passes_through_caller_errors(caller_exc: Exception) -> None:
    def _fail() -> None:
        raise caller_exc

    with pytest.raises(type(caller_exc)) as exc_info:
        spectral_mod._call_ectrans_tracked(_fail, err_msg="backend failed")
    assert exc_info.value is caller_exc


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
            if (not ok) and failure is None:
                # Only possible before the very first call; ignore if untouched.
                pass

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
        spectral_filter_fused(np.zeros(bad_grid.size, dtype=np.float64), grid=bad_grid, ntrunc=3)

    # 2. Caller TypeError / NotImplementedError pass through unwrapped
    def _raise_type_error(*_args: object, **_kwargs: object) -> object:
        raise FullposTypeError("unsupported dtype")

    monkeypatch.setattr(
        filter_spectral_mod,
        "_import_native_filter_backend",
        lambda: SimpleNamespace(spectral_filter_fused=_raise_type_error),
    )
    with pytest.raises(FullposTypeError, match="unsupported dtype"):
        spectral_filter_fused(data, grid=grid, ntrunc=7)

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
