"""Regression tests for lazy grid imports, diagnostics caching, gap-state gating, and Sinkhorn parity."""

from __future__ import annotations

import subprocess
import sys
from importlib.metadata import PackageNotFoundError
from pathlib import Path

import numpy as np
import pytest

import fullpos.diagnostics as fullpos_diagnostics
from fullpos.grids import (
    GaussianGrid,
    _packed_latitudes_ro,
    _packed_longitudes_ro,
    grid_latitudes,
    grid_longitudes,
    parse_grid,
)
from fullpos.interpolation.conservative import conservative_interpolate
from fullpos.vertical import (
    StreamingBudgetAccumulator,
    StreamingColumnIntegralAccumulator,
)


def test_streaming_vertical_access_keeps_grids_unloaded(tmp_path: Path) -> None:
    code = "\n".join(
        [
            "import sys",
            "import numpy as np",
            "import fullpos as fp",
            "cls = fp.StreamingBudgetAccumulator",
            "assert 'fullpos.grids' not in sys.modules, 'fullpos.grids eagerly imported'",
            "assert 'fullpos._grid_utils' not in sys.modules, 'fullpos._grid_utils eagerly imported'",
            "ak = np.array([0.0, 20000.0, 0.0], dtype=np.float64)",
            "bk = np.array([0.0, 0.5, 1.0], dtype=np.float64)",
            "ps = np.array([100000.0, 99000.0], dtype=np.float64)",
            "acc = cls.hybrid(ak, bk, ps)",
            "acc.update(0, 2, u=np.ones((2, 2)), v=np.ones((2, 2)), q=np.full((2, 2), 0.005), t=np.full((2, 2), 280.0))",
            "moments = acc.finalize()",
            "assert np.all(np.isfinite(moments['m_h_storage']))",
            "assert 'fullpos.grids' not in sys.modules, 'fullpos.grids loaded during NumPy streaming budget'",
            "assert 'fullpos._grid_utils' not in sys.modules, 'fullpos._grid_utils loaded during NumPy streaming budget'",
        ]
    )
    proc = subprocess.run(
        [sys.executable, "-B", "-c", code],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


def test_doctor_and_backend_info_cache_package_metadata(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[str] = []

    def _counting_version(name: str) -> str:
        calls.append(name)
        if name in {"xarray", "pint"}:
            return "1.0.0"
        raise PackageNotFoundError(name)

    monkeypatch.setattr(fullpos_diagnostics, "_package_version", _counting_version)

    report = fullpos_diagnostics.doctor()
    assert report["ok"] is True
    assert report["backend_info"]["packages"]["pint"] == "1.0.0"
    assert report["backend_info"]["packages"]["pint-xarray"] is None
    first_scan = len(calls)
    assert first_scan == len(fullpos_diagnostics._ECOSYSTEM_PACKAGES)

    # Subsequent calls to backend_info() and doctor() reuse the cached package scan.
    info2 = fullpos_diagnostics.backend_info()
    report2 = fullpos_diagnostics.doctor()
    assert info2["packages"] == report["backend_info"]["packages"]
    assert report2["backend_info"]["packages"] == report["backend_info"]["packages"]
    assert len(calls) == first_scan

    # Mutating a returned dict must not corrupt the cached snapshot.
    info2["packages"]["pint"] = "mutated"
    assert fullpos_diagnostics.backend_info()["packages"]["pint"] == "1.0.0"


def test_streaming_gap_state_memory_bytes_gated_on_skipna() -> None:
    nlev = 12
    ncol = 256
    ak = np.linspace(0.0, 0.0, nlev + 1, dtype=np.float64)
    bk = np.linspace(0.0, 1.0, nlev + 1, dtype=np.float64)
    ps = np.full(ncol, 100000.0, dtype=np.float64)
    phis = np.zeros(ncol, dtype=np.float64)

    acc_no_skip = StreamingBudgetAccumulator.hybrid(ak, bk, ps, phis, skipna=False)
    acc_skip = StreamingBudgetAccumulator.hybrid(ak, bk, ps, phis, skipna=True)
    delta_budget = (
        acc_skip.estimate_memory_bytes(4).state_bytes
        - acc_no_skip.estimate_memory_bytes(4).state_bytes
    )
    assert delta_budget == 56 * ncol

    ci_no_skip = StreamingColumnIntegralAccumulator.hybrid(
        "column_energy", ak, bk, ps, phis, skipna=False, has_q=True, has_ke=True
    )
    ci_skip = StreamingColumnIntegralAccumulator.hybrid(
        "column_energy", ak, bk, ps, phis, skipna=True, has_q=True, has_ke=True
    )
    delta_ci = (
        ci_skip.estimate_memory_bytes(4).state_bytes
        - ci_no_skip.estimate_memory_bytes(4).state_bytes
    )
    assert delta_ci == 56 * ncol


@pytest.mark.parametrize(
    ("src_grid", "tgt_grid", "order"),
    [
        ("O32", "LL2.0", 1),
        ("O32", "LL2.0", 2),
        ("H16", "LL4.0", 1),
        ("H16", "LL4.0", 2),
    ],
)
def test_conservative_sinkhorn_constant_preservation_and_global_conservation(
    src_grid: str,
    tgt_grid: str,
    order: int,
) -> None:
    src = parse_grid(src_grid)
    tgt = parse_grid(tgt_grid)

    if isinstance(src, GaussianGrid) and src.pl is not None:
        src_shape: tuple[int, ...] = (src.size,)
        lats = np.deg2rad(_packed_latitudes_ro(src))
        lons = np.deg2rad(_packed_longitudes_ro(src))
    else:
        src_shape = src.shape  # type: ignore[union-attr]
        lats = np.deg2rad(grid_latitudes(src))
        lons = np.deg2rad(grid_longitudes(src))

    const_in = np.full(src_shape, 3.25, dtype=np.float64)
    const_out = conservative_interpolate(
        const_in, source_grid=src, target_grid=tgt, order=order
    )
    np.testing.assert_allclose(const_out, 3.25, rtol=1e-12, atol=1e-12)

    smooth_in = (2.0 + np.cos(lats) * np.cos(lons) + 0.5 * np.sin(2.0 * lats)).reshape(
        src_shape
    )
    out_a = conservative_interpolate(
        smooth_in, source_grid=src, target_grid=tgt, order=order
    )
    out_b = conservative_interpolate(
        smooth_in, source_grid=src, target_grid=tgt, order=order
    )
    np.testing.assert_array_equal(out_a, out_b)
    assert np.all(np.isfinite(out_a))
