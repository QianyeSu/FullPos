"""Tests for typed FullPos warnings and narrowed native fallback catches."""

from __future__ import annotations

import subprocess
import sys
import types
import warnings
from typing import Any

import numpy as np
import pytest

import fullpos as fp
import fullpos.grids as grids_mod
import fullpos.interpolation.conservative as conservative_mod
import fullpos.interpolation.regridder as regridder_mod
import fullpos.spectral as spectral_mod
import fullpos.xarray_accessor as accessor_mod
from fullpos.errors import (
    FullposBackendError,
    FullposFallbackWarning,
    FullposOptionWarning,
    FullposWarning,
)


def test_warning_hierarchy_and_lazy_exports() -> None:
    assert issubclass(FullposWarning, UserWarning)
    assert issubclass(FullposOptionWarning, FullposWarning)
    assert issubclass(FullposFallbackWarning, FullposWarning)

    import fullpos.api as fp_api

    for name, cls in (
        ("FullposWarning", FullposWarning),
        ("FullposOptionWarning", FullposOptionWarning),
        ("FullposFallbackWarning", FullposFallbackWarning),
    ):
        assert name in fp.__all__
        assert getattr(fp, name) is cls
        assert name in fp_api.__all__
        assert getattr(fp_api, name) is cls

    # Preserve PEP 562 lazy import boundary when importing fullpos and warning classes
    code = (
        "import sys\n"
        "import fullpos\n"
        "assert 'numpy' not in sys.modules\n"
        "assert 'fullpos._fullpos_rs' not in sys.modules\n"
        "from fullpos import FullposWarning, FullposOptionWarning, FullposFallbackWarning\n"
        "assert issubclass(FullposOptionWarning, FullposWarning)\n"
        "assert issubclass(FullposFallbackWarning, FullposWarning)\n"
        "assert 'numpy' not in sys.modules\n"
        "assert 'fullpos._fullpos_rs' not in sys.modules\n"
    )
    proc = subprocess.run(
        [sys.executable, "-B", "-c", code], capture_output=True, text=True
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout


def test_warnings_can_be_silenced_or_promoted_with_filterwarnings(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _dummy_target(x: Any, *, chunk_size: Any = "auto") -> Any:
        return (x, chunk_size)

    monkeypatch.setattr(accessor_mod, "_get_fn", lambda _m, _a: _dummy_target)
    monkeypatch.setattr(
        accessor_mod, "_get_fn_params", lambda _m, _a, _fn: {"x", "chunk_size"}
    )

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("ignore", FullposOptionWarning)
        accessor_mod._call_op(".dummy", "dummy_op", "val", auto_stream=True)
    assert caught == []

    with warnings.catch_warnings():
        warnings.simplefilter("error", FullposOptionWarning)
        with pytest.raises(FullposOptionWarning):
            accessor_mod._call_op(".dummy", "dummy_op", "val", auto_stream=True)

    # Same for FullposFallbackWarning
    def _missing_fn(_name: str) -> Any:
        raise ImportError("simulated missing native extension")

    monkeypatch.setattr(conservative_mod, "_load_native_fn", _missing_fn)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("ignore", FullposFallbackWarning)
        profile = conservative_mod._build_horiz_operator_profile(
            "conservative", n_src=16, n_tgt=8, itemsize=8
        )
    assert caught == []
    assert profile.fixed_table_bytes == max(8 * 48, 16 * 8)

    with warnings.catch_warnings():
        warnings.simplefilter("error", FullposFallbackWarning)
        with pytest.raises(FullposFallbackWarning):
            conservative_mod._build_horiz_operator_profile(
                "conservative", n_src=16, n_tgt=8, itemsize=8
            )


def test_call_op_warns_on_unsupported_auto_stream(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _target(x: Any, *, chunk_size: Any = "auto") -> tuple[Any, Any]:
        return (x, chunk_size)

    monkeypatch.setattr(accessor_mod, "_get_fn", lambda _m, _a: _target)
    monkeypatch.setattr(
        accessor_mod, "_get_fn_params", lambda _m, _a, _fn: {"x", "chunk_size"}
    )

    with pytest.warns(FullposOptionWarning, match="auto_stream") as record:
        out = accessor_mod._call_op(
            ".dummy", "dummy_target", "payload", auto_stream=True
        )

    assert out == ("payload", "auto")
    assert len(record) == 1
    assert record[0].filename == __file__


def test_call_op_warns_on_ignored_integer_chunks_and_unsupported_type(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _target(x: Any, *, chunk_size: Any = "auto") -> tuple[Any, Any]:
        return (x, chunk_size)

    monkeypatch.setattr(accessor_mod, "_get_fn", lambda _m, _a: _target)
    monkeypatch.setattr(
        accessor_mod, "_get_fn_params", lambda _m, _a, _fn: {"x", "chunk_size"}
    )

    # Integer chunks when chunk_size is already explicit (not "auto")
    with pytest.warns(FullposOptionWarning, match="chunk_size") as rec_int:
        out = accessor_mod._call_op(
            ".dummy",
            "dummy_target",
            "payload",
            chunk_size=4,
            forward_chunk_size=True,
            chunks=8,
        )
    assert out == ("payload", 4)
    assert rec_int[0].filename == __file__

    # Integer chunks when chunk_size == "auto" and forwarded -> applied with no warning
    with warnings.catch_warnings(record=True) as rec_ok:
        warnings.simplefilter("always")
        out_ok = accessor_mod._call_op(
            ".dummy",
            "dummy_target",
            "payload",
            chunk_size="auto",
            forward_chunk_size=True,
            chunks=8,
        )
    assert out_ok == ("payload", 8)
    assert rec_ok == []

    # Unsupported chunks types (bool, list)
    for bad_chunks, type_name in ((True, "bool"), ([4, 4], "list")):
        with pytest.warns(FullposOptionWarning, match=type_name) as rec_bad:
            accessor_mod._call_op(
                ".dummy",
                "dummy_target",
                "payload",
                forward_chunk_size=True,
                chunks=bad_chunks,
            )
        assert rec_bad[0].filename == __file__


def test_fp_spectral_regrid_eager_chunks_emits_option_warning(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    xr = pytest.importorskip("xarray")
    fp.register_xarray_accessor()

    da = xr.DataArray(
        np.ones((2, 8, 16), dtype=np.float64),
        dims=("level", "lat", "lon"),
        coords={
            "level": [0, 1],
            "lat": np.linspace(80, -80, 8),
            "lon": np.linspace(0, 337.5, 16),
        },
        name="t",
    )

    sentinel = da * 2.0

    def _fake_spectral_regrid(arr: Any, **kwargs: Any) -> Any:
        assert arr is da
        assert "chunks" not in kwargs
        return sentinel

    monkeypatch.setattr(accessor_mod, "_get_fn", lambda _m, _a: _fake_spectral_regrid)
    monkeypatch.setattr(
        accessor_mod,
        "_get_fn_params",
        lambda _m, _a, _fn: {
            "values",
            "source_grid",
            "target_grid",
            "missing_value",
            "ntrunc",
            "chunk_size",
            "missing_policy",
            "nonlinear",
            "keep_attrs",
        },
    )

    with pytest.warns(FullposOptionWarning, match="Dask-backed.*chunk_size") as record:
        res = da.fp.spectral_regrid("F4", chunks={"lat": 4})

    xr.testing.assert_identical(res, sentinel)
    assert len(record) == 1
    assert record[0].filename == __file__


def test_fp_dask_chunks_misspelled_dim_warns_and_applies_valid_keys(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    xr = pytest.importorskip("xarray")
    pytest.importorskip("dask.array")
    fp.register_xarray_accessor()

    da = xr.DataArray(
        np.ones((4, 8, 16), dtype=np.float64),
        dims=("level", "lat", "lon"),
    ).chunk({"level": 2})

    received: dict[str, Any] = {}

    def _fake_spectral_regrid(arr: Any, **kwargs: Any) -> Any:
        received["arr"] = arr
        return arr

    monkeypatch.setattr(accessor_mod, "_get_fn", lambda _m, _a: _fake_spectral_regrid)
    monkeypatch.setattr(
        accessor_mod,
        "_get_fn_params",
        lambda _m, _a, _fn: {
            "values",
            "source_grid",
            "target_grid",
            "missing_value",
            "ntrunc",
            "chunk_size",
            "missing_policy",
            "nonlinear",
            "keep_attrs",
        },
    )

    with pytest.warns(FullposOptionWarning) as record:
        res = da.fp.spectral_regrid("F4", chunks={"level": 1, "latt": 4})

    assert len(record) == 1
    msg = str(record[0].message)
    assert "latt" in msg
    assert "level" in msg and "lat" in msg and "lon" in msg
    assert record[0].filename == __file__
    # Valid key "level": 1 was still applied
    assert received["arr"].chunks[0] == (1, 1, 1, 1)
    assert res is received["arr"]


def test_gaussian_latitudes_missing_and_failing_native_emit_fallback_warning(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    nodes, _ = np.polynomial.legendre.leggauss(12)
    expected = np.rad2deg(np.arcsin(nodes))[::-1]

    # Case 1: Missing attribute on _ectrans
    fake_ectrans_missing = types.SimpleNamespace()
    monkeypatch.setitem(sys.modules, "fullpos._ectrans", fake_ectrans_missing)
    monkeypatch.setattr(fp, "_ectrans", fake_ectrans_missing, raising=False)
    grids_mod._gaussian_latitudes_ecmwf_ro.cache_clear()

    with pytest.warns(FullposFallbackWarning, match="unavailable") as rec_missing:
        lats = grids_mod.gaussian_latitudes(12)
    np.testing.assert_allclose(lats, expected, rtol=1e-13, atol=1e-13)
    assert len(rec_missing) == 1
    assert rec_missing[0].filename == __file__

    # Cached hit does NOT re-emit warning
    with warnings.catch_warnings(record=True) as rec_cached:
        warnings.simplefilter("always")
        lats_again = grids_mod.gaussian_latitudes(12)
    np.testing.assert_allclose(lats_again, expected, rtol=1e-13, atol=1e-13)
    assert rec_cached == []

    # Case 2: Loaded native symbol raises unexpected RuntimeError
    def _boom(_nlat: int) -> np.ndarray:
        raise RuntimeError("sugaw convergence failed")

    fake_ectrans_boom = types.SimpleNamespace(gaussian_latitudes_ecmwf=_boom)
    monkeypatch.setitem(sys.modules, "fullpos._ectrans", fake_ectrans_boom)
    monkeypatch.setattr(fp, "_ectrans", fake_ectrans_boom, raising=False)
    grids_mod._gaussian_latitudes_ecmwf_ro.cache_clear()

    with pytest.warns(FullposFallbackWarning) as rec_boom:
        lats_boom = grids_mod.gaussian_latitudes(12)
    np.testing.assert_allclose(lats_boom, expected, rtol=1e-13, atol=1e-13)
    assert len(rec_boom) == 1
    msg = str(rec_boom[0].message)
    assert "RuntimeError" in msg
    assert "sugaw convergence failed" in msg
    assert rec_boom[0].filename == __file__

    grids_mod._gaussian_latitudes_ecmwf_ro.cache_clear()


def test_regridder_spectral_probe_fallbacks_emit_warning(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rg = regridder_mod.Regridder("F8", "O8", method="linear")

    # Case 1: Native backend missing (FullposBackendError)
    def _missing_backend() -> Any:
        raise FullposBackendError("native backend absent")

    monkeypatch.setattr(spectral_mod, "_import_native_backend", _missing_backend)
    with pytest.warns(FullposFallbackWarning, match="FullposBackendError") as rec_miss:
        prof = rg.operator_cost_profile(itemsize=8, n_active_fields=2)
    assert prof.name == "regridder_spectral"
    assert prof.fixed_table_bytes > 0
    assert rec_miss[0].filename == __file__

    # Case 2: Native symbol returns None
    monkeypatch.setattr(
        spectral_mod, "_import_native_backend", lambda: types.SimpleNamespace()
    )
    monkeypatch.setattr(
        spectral_mod, "_resolve_spectral_native_fn", lambda _ec, _name: None
    )
    with pytest.warns(FullposFallbackWarning, match="unavailable") as rec_none:
        prof2 = rg.operator_cost_profile(itemsize=8, n_active_fields=2)
    assert prof2.fixed_table_bytes == prof.fixed_table_bytes
    assert rec_none[0].filename == __file__

    # Case 3: Native symbol raises unexpected RuntimeError
    def _probe_boom(_pl: Any, _ntrunc: int) -> int:
        raise RuntimeError("plan probe overflow")

    monkeypatch.setattr(
        spectral_mod, "_resolve_spectral_native_fn", lambda _ec, _name: _probe_boom
    )
    with pytest.warns(FullposFallbackWarning) as rec_err:
        prof3 = rg.operator_cost_profile(itemsize=8, n_active_fields=2)
    assert prof3.fixed_table_bytes == prof.fixed_table_bytes
    msg = str(rec_err[0].message)
    assert "RuntimeError" in msg
    assert "plan probe overflow" in msg
    assert rec_err[0].filename == __file__


def test_regridder_horizontal_probe_fallbacks_emit_warning(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rg = regridder_mod.Regridder("F8", "O8", method="bilinear")
    expected_bytes = max(int(rg.target_grid.size) * 48, int(rg.source_grid.size) * 8)

    # Case 1: Missing symbol (AttributeError)
    def _missing_rs(_name: str) -> Any:
        raise AttributeError("no horizontal_plan_footprint_bytes")

    monkeypatch.setattr(regridder_mod, "_load_rs_fn", _missing_rs)
    with pytest.warns(FullposFallbackWarning, match="AttributeError") as rec_miss:
        prof = rg.operator_cost_profile(itemsize=8)
    assert prof.name == "regridder_bilinear"
    assert prof.fixed_table_bytes == expected_bytes
    assert rec_miss[0].filename == __file__

    # Case 2: Loaded symbol raises ValueError
    def _horiz_boom(*_args: Any, **_kwargs: Any) -> int:
        raise ValueError("bad grid stats")

    monkeypatch.setattr(regridder_mod, "_load_rs_fn", lambda _name: _horiz_boom)
    with pytest.warns(FullposFallbackWarning) as rec_err:
        prof2 = rg.operator_cost_profile(itemsize=8)
    assert prof2.fixed_table_bytes == expected_bytes
    msg = str(rec_err[0].message)
    assert "ValueError" in msg
    assert "bad grid stats" in msg
    assert rec_err[0].filename == __file__


def test_conservative_probe_fallbacks_emit_warning(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    expected_bytes = max(32 * 48, 64 * 8)

    # Case 1: Missing native extension (ImportError, KeyError, FullposBackendError)
    for exc_cls, exc_msg in (
        (ImportError, "no _fullpos_rs"),
        (KeyError, "horizontal_plan_footprint_bytes"),
        (FullposBackendError, "native backend absent"),
    ):

        def _missing_native(
            _name: str, _cls: type[Exception] = exc_cls, _msg: str = exc_msg
        ) -> Any:
            raise _cls(_msg)

        monkeypatch.setattr(conservative_mod, "_load_native_fn", _missing_native)
        with pytest.warns(FullposFallbackWarning, match=exc_cls.__name__) as rec_miss:
            prof = conservative_mod._build_horiz_operator_profile(
                "conservative", n_src=64, n_tgt=32, itemsize=8
            )
        assert prof.name == "conservative"
        assert prof.fixed_table_bytes == expected_bytes
        assert rec_miss[0].filename == __file__

    # Case 2: Loaded native probe raises RuntimeError
    def _probe_boom(*_args: Any, **_kwargs: Any) -> int:
        raise RuntimeError("conservative probe crash")

    monkeypatch.setattr(conservative_mod, "_load_native_fn", lambda _name: _probe_boom)
    with pytest.warns(FullposFallbackWarning) as rec_err:
        prof2 = conservative_mod._build_horiz_operator_profile(
            "conservative", n_src=64, n_tgt=32, itemsize=8
        )
    assert prof2.fixed_table_bytes == expected_bytes
    msg = str(rec_err[0].message)
    assert "RuntimeError" in msg
    assert "conservative probe crash" in msg
    assert rec_err[0].filename == __file__
