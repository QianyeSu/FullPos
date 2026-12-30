"""Tests for Issue #106 operator wiring, slab buffer reuse, and multi-field CSR/plan batching."""

from __future__ import annotations

import subprocess
import sys
import types
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import fullpos as fp
import fullpos.interpolation.regridder as regridder_mod
import fullpos.spectral as spectral_mod
from fullpos._grid_utils import _horizontal_shape as _grid_shape
from fullpos._resource_budget import OperatorCostProfile, resource_budget
from fullpos.grids import parse_grid
from fullpos.spectral import (
    iter_spectral_synthesis_slabs,
    iter_spectral_wind_synthesis_slabs,
    spectral_fit,
    spectral_synthesis,
    spectral_vordiv,
    spectral_wind_synthesis,
)


def _build_hybrid_levels(nlev: int = 9) -> tuple[np.ndarray, np.ndarray]:
    ak = np.zeros(nlev + 1, dtype=np.float64)
    bk = np.zeros(nlev + 1, dtype=np.float64)
    for k in range(nlev + 1):
        eta = k / nlev
        if k <= 2:
            ak[k] = 100.0 + eta * 12_000.0
            bk[k] = 0.0
        else:
            sig = (k - 2) / (nlev - 2)
            ak[k] = 2_500.0 * (1.0 - sig)
            bk[k] = 0.5 * sig + 0.5 * sig * sig
    ak[0] = 0.0
    bk[0] = 0.0
    ak[-1] = 0.0
    bk[-1] = 1.0
    return ak, bk


def _make_scalar_coeffs(grid: str, nlev: int, *, dtype: Any = np.float64) -> np.ndarray:
    g = parse_grid(grid)
    rng = np.random.default_rng(42)
    field = rng.normal(250.0, 10.0, size=(nlev, *_grid_shape(g))).astype(dtype)
    return spectral_fit(field, grid=g)


def _make_vordiv_coeffs(
    grid: str,
    nlev: int,
    *,
    dtype: Any = np.float64,
) -> tuple[np.ndarray, np.ndarray]:
    g = parse_grid(grid)
    rng = np.random.default_rng(123)
    u = rng.normal(3.0, 5.0, size=(nlev, *_grid_shape(g))).astype(dtype)
    v = rng.normal(-2.0, 4.0, size=(nlev, *_grid_shape(g))).astype(dtype)
    vor, div = spectral_vordiv(u, v, grid=g)
    return vor.astype(dtype), div.astype(dtype)


def test_lazy_exports_issue_106() -> None:
    code = (
        "import sys\n"
        "import fullpos\n"
        "assert 'numpy' not in sys.modules\n"
        "assert 'fullpos._fullpos_rs' not in sys.modules\n"
        "for sym in (\n"
        "    'OperatorCostProfile',\n"
        "    'HardwareSnapshot',\n"
        "    'DataFootprint',\n"
        "    'probe_hardware_snapshot',\n"
        "    'plan_dynamic_batch_size',\n"
        "):\n"
        "    assert sym in fullpos.__all__, sym\n"
        "    assert hasattr(fullpos, sym), sym\n"
    )
    proc = subprocess.run(
        [sys.executable, "-B", "-c", code], capture_output=True, text=True
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout


def test_spectral_operator_cost_profile_wiring_and_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    coeffs = _make_scalar_coeffs("F8", 5, dtype=np.float64)
    vor, div = _make_vordiv_coeffs("O8", 5, dtype=np.float64)
    for var in (
        "FULLPOS_MAX_MEM_BYTES",
        "FULLPOS_MIN_CHUNK_BYTES",
        "FULLPOS_SLAB_TARGET_BYTES",
        "FULLPOS_SLAB_LEVELS",
    ):
        monkeypatch.delenv(var, raising=False)

    seen_ops: list[OperatorCostProfile | None] = []
    orig_resolve = spectral_mod.resolve_slab_chunk_size

    def _spy_resolve(*args: Any, **kwargs: Any) -> int:
        seen_ops.append(kwargs.get("operator"))
        return orig_resolve(*args, **kwargs)

    monkeypatch.setattr(spectral_mod, "resolve_slab_chunk_size", _spy_resolve)

    _ = spectral_synthesis(coeffs, grid="F8", chunk_size="auto")
    _ = spectral_wind_synthesis(vor, div, grid="O8", chunk_size="auto")
    assert len(seen_ops) == 0

    _ = list(iter_spectral_synthesis_slabs(coeffs, grid="F8", chunk_size="auto"))
    _ = list(iter_spectral_wind_synthesis_slabs(vor, div, grid="O8", chunk_size="auto"))
    assert len(seen_ops) == 2

    with resource_budget(max_mem="1GiB"):
        _ = spectral_synthesis(coeffs, grid="F8", chunk_size="auto")
        _ = spectral_wind_synthesis(vor, div, grid="O8", chunk_size="auto")

    assert len(seen_ops) == 4
    assert {op.name for op in seen_ops if op is not None} == {
        "iter_spectral_synthesis_slabs",
        "iter_spectral_wind_synthesis_slabs",
        "spectral_synthesis",
        "spectral_wind_synthesis",
    }
    for op in seen_ops:
        assert isinstance(op, OperatorCostProfile)
        assert op.fixed_table_bytes > 0
        assert op.scratch_bytes_per_unit > 0
        assert op.optimal_min_batch == 16
        assert op.optimal_max_batch == 64

    # Analytic fallback when spectral_plan_footprint_bytes is absent
    monkeypatch.setattr(
        spectral_mod, "_resolve_spectral_native_fn", lambda _ec, _name: None
    )
    pl = np.full(16, 32, dtype=np.int32)
    op_fb = spectral_mod._spectral_operator_cost_profile(
        types.SimpleNamespace(),
        parse_grid("F8"),
        pl,
        15,
        name="fallback_test",
        n_active_fields=1,
    )
    assert op_fb.fixed_table_bytes > 0
    assert op_fb.optimal_min_batch == 16
    assert op_fb.optimal_max_batch == 64


@pytest.mark.parametrize("grid", ["F8", "O8"])
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("bottom_up", [False, True])
def test_spectral_reuse_buffer_parity(
    grid: str,
    dtype: Any,
    bottom_up: bool,
) -> None:
    nlev = 7
    g = parse_grid(grid)
    coeffs = _make_scalar_coeffs(grid, nlev, dtype=dtype)
    ref = spectral_synthesis(coeffs, grid=g, chunk_size=None)

    fresh_slabs = list(
        iter_spectral_synthesis_slabs(
            coeffs, grid=g, chunk_size=3, bottom_up=bottom_up, reuse_buffer=False
        )
    )
    assert len(fresh_slabs) == 3
    assert fresh_slabs[0][2].base is not fresh_slabs[1][2].base

    reused_ranges: list[tuple[int, int]] = []
    reused_parts: list[np.ndarray] = []
    seen_ptrs: list[int] = []
    for k0, k1, slab in iter_spectral_synthesis_slabs(
        coeffs, grid=g, chunk_size=3, bottom_up=bottom_up, reuse_buffer=True
    ):
        assert slab.dtype == np.dtype(dtype)
        assert slab.flags.c_contiguous
        reused_ranges.append((k0, k1))
        seen_ptrs.append(slab.ctypes.data)
        reused_parts.append(slab.copy())

    assert len(set(seen_ptrs)) == 1
    assert reused_ranges == [(s, e) for s, e, _ in fresh_slabs]
    order = reversed(reused_parts) if bottom_up else reused_parts
    recon = np.concatenate(list(order), axis=0)
    tol = 1e-13 if dtype == np.float64 else 1e-6
    np.testing.assert_allclose(recon, ref, rtol=tol, atol=tol)

    # Explicit preallocated out buffer
    explicit_out = np.empty((3, *_grid_shape(g)), dtype=dtype)
    for k0, k1, slab in iter_spectral_synthesis_slabs(
        coeffs, grid=g, chunk_size=3, bottom_up=bottom_up, out=explicit_out
    ):
        assert np.shares_memory(slab, explicit_out)
        assert slab.shape == (k1 - k0, *_grid_shape(g))

    # Wind synthesis reuse_buffer parity
    vor, div = _make_vordiv_coeffs(grid, nlev, dtype=dtype)
    u_ref, v_ref = spectral_wind_synthesis(vor, div, grid=g, chunk_size=None)
    u_parts: list[np.ndarray] = []
    v_parts: list[np.ndarray] = []
    u_ptrs: list[int] = []
    v_ptrs: list[int] = []
    for _k0, _k1, u_slab, v_slab in iter_spectral_wind_synthesis_slabs(
        vor, div, grid=g, chunk_size=3, bottom_up=bottom_up, reuse_buffer=True
    ):
        assert u_slab.dtype == np.dtype(dtype)
        assert v_slab.dtype == np.dtype(dtype)
        u_ptrs.append(u_slab.ctypes.data)
        v_ptrs.append(v_slab.ctypes.data)
        u_parts.append(u_slab.copy())
        v_parts.append(v_slab.copy())

    assert len(set(u_ptrs)) == 1
    assert len(set(v_ptrs)) == 1
    u_recon = np.concatenate(list(reversed(u_parts) if bottom_up else u_parts), axis=0)
    v_recon = np.concatenate(list(reversed(v_parts) if bottom_up else v_parts), axis=0)
    np.testing.assert_allclose(u_recon, u_ref, rtol=tol, atol=tol)
    np.testing.assert_allclose(v_recon, v_ref, rtol=tol, atol=tol)


def test_spectral_reuse_buffer_fallback_when_into_absent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    coeffs = _make_scalar_coeffs("F8", 5, dtype=np.float64)
    vor, div = _make_vordiv_coeffs("F8", 5, dtype=np.float64)
    ref = spectral_synthesis(coeffs, grid="F8", chunk_size=None)
    u_ref, v_ref = spectral_wind_synthesis(vor, div, grid="F8", chunk_size=None)

    orig_resolve = spectral_mod._resolve_spectral_native_fn
    monkeypatch.setattr(
        spectral_mod,
        "_resolve_spectral_native_fn",
        lambda ec, name: (
            None
            if name in ("synthesis_into", "vordiv_synthesis_into")
            else orig_resolve(ec, name)
        ),
    )

    ptrs: list[int] = []
    parts: list[np.ndarray] = []
    for _k0, _k1, slab in iter_spectral_synthesis_slabs(
        coeffs, grid="F8", chunk_size=2, reuse_buffer=True
    ):
        ptrs.append(slab.ctypes.data)
        parts.append(slab.copy())
    assert len(set(ptrs)) == 1
    np.testing.assert_allclose(
        np.concatenate(parts, axis=0), ref, rtol=1e-13, atol=1e-13
    )

    u_parts: list[np.ndarray] = []
    v_parts: list[np.ndarray] = []
    for _k0, _k1, u_s, v_s in iter_spectral_wind_synthesis_slabs(
        vor, div, grid="F8", chunk_size=2, reuse_buffer=True
    ):
        u_parts.append(u_s.copy())
        v_parts.append(v_s.copy())
    np.testing.assert_allclose(
        np.concatenate(u_parts, axis=0), u_ref, rtol=1e-13, atol=1e-13
    )
    np.testing.assert_allclose(
        np.concatenate(v_parts, axis=0), v_ref, rtol=1e-13, atol=1e-13
    )


def test_regridder_operator_cost_profile_and_wiring(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    rg_bilin = fp.Regridder("O8", "F12", method="bilinear")
    op_bilin = rg_bilin.operator_cost_profile(8, n_active_fields=3)
    assert isinstance(op_bilin, OperatorCostProfile)
    assert op_bilin.fixed_table_bytes > 0
    assert op_bilin.scratch_bytes_per_unit > 0
    assert op_bilin.optimal_min_batch == 16
    assert op_bilin.optimal_max_batch == 64

    fpw_path = tmp_path / "test.fpw"
    rg_bilin.save_weights(fpw_path)
    rg_fpw = fp.Regridder.from_weights(fpw_path)
    op_fpw = rg_fpw.operator_cost_profile(4)
    expected_csr_bytes = (
        rg_fpw._fpw.row_ptr.nbytes
        + rg_fpw._fpw.col_idx.nbytes
        + rg_fpw._fpw.weights.nbytes  # type: ignore[union-attr]
    )
    assert op_fpw.fixed_table_bytes == expected_csr_bytes
    rg_fpw.close()

    rg_spec = fp.Regridder("O8", "F12", method="linear")
    op_spec = rg_spec.operator_cost_profile(4)
    assert op_spec.fixed_table_bytes > 0

    seen_ops: list[OperatorCostProfile | None] = []
    orig_resolve = regridder_mod.resolve_slab_chunk_size

    def _spy_resolve(*args: Any, **kwargs: Any) -> int:
        seen_ops.append(kwargs.get("operator"))
        return orig_resolve(*args, **kwargs)

    monkeypatch.setattr(regridder_mod, "resolve_slab_chunk_size", _spy_resolve)
    arr = np.zeros((5, parse_grid("O8").size), dtype=np.float64)
    _ = list(rg_bilin.iter_regrid_slabs(arr, chunk_size="auto"))
    assert len(seen_ops) == 1
    assert isinstance(seen_ops[0], OperatorCostProfile)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("bottom_up", [False, True])
def test_regridder_reuse_buffer_and_multi_field_ivt_parity(
    dtype: Any,
    bottom_up: bool,
    tmp_path: Path,
) -> None:
    nlev = 9
    g_src = parse_grid("O8")
    g_tgt = parse_grid("F16")
    ak, bk = _build_hybrid_levels(nlev)

    vor, div = _make_vordiv_coeffs("O8", nlev, dtype=dtype)
    q_coeffs = _make_scalar_coeffs("O8", nlev, dtype=dtype)
    u_src, v_src = spectral_wind_synthesis(vor, div, grid=g_src, chunk_size=None)
    q_src = (
        np.abs(spectral_synthesis(q_coeffs, grid=g_src, chunk_size=None)).astype(dtype)
        * 1e-4
    )

    rng = np.random.default_rng(77)
    ps = (100_000.0 + 2_000.0 * rng.normal(size=_grid_shape(g_tgt))).astype(np.float64)

    rg = fp.Regridder(g_src, g_tgt, method="bilinear")
    fpw_path = tmp_path / "bilin.fpw"
    rg.save_weights(fpw_path)
    rg_fpw = fp.Regridder.from_weights(fpw_path)

    u_ref = rg.regrid_values(u_src, chunk_size=None)
    v_ref = rg.regrid_values(v_src, chunk_size=None)
    q_ref = rg.regrid_values(q_src, chunk_size=None)
    tol = 1e-12 if dtype == np.float64 else 1e-5

    for active_rg in (rg, rg_fpw):
        # 1. Single-field iter_regrid_slabs with reuse_buffer=True
        ptrs: list[int] = []
        parts: list[np.ndarray] = []
        for _k0, _k1, slab in active_rg.iter_regrid_slabs(
            q_src, chunk_size=4, bottom_up=bottom_up, reuse_buffer=True
        ):
            assert slab.dtype == np.dtype(dtype)
            ptrs.append(slab.ctypes.data)
            parts.append(slab.copy())
        assert len(set(ptrs)) == 1
        q_recon = np.concatenate(list(reversed(parts) if bottom_up else parts), axis=0)
        np.testing.assert_allclose(q_recon, q_ref, rtol=tol, atol=tol)

        # 2. regrid_fields_batch parity (chunked and monolithic)
        for cs in (None, 4):
            u_b, v_b, q_b = active_rg.regrid_fields_batch(
                [u_src, v_src, q_src], chunk_size=cs
            )
            np.testing.assert_allclose(u_b, u_ref, rtol=tol, atol=tol)
            np.testing.assert_allclose(v_b, v_ref, rtol=tol, atol=tol)
            np.testing.assert_allclose(q_b, q_ref, rtol=tol, atol=tol)

        # 3. iter_regrid_fields_slabs -> StreamingColumnIntegralAccumulator.hybrid("ivt")
        ref_uq, ref_vq, ref_ivt = fp.diagnose_ivt(
            q_ref,
            u_ref,
            v_ref,
            hybrid_coefficients=(ak, bk),
            surface_pressure=ps,
            axis=0,
        )
        acc = fp.StreamingColumnIntegralAccumulator.hybrid(
            "ivt", ak, bk, ps, input_itemsize=q_ref.dtype.itemsize
        )
        batch_ptrs: list[int] = []
        for k0, k1, (u_s, v_s, q_s) in active_rg.iter_regrid_fields_slabs(
            [u_src, v_src, q_src], chunk_size=4, bottom_up=bottom_up, reuse_buffer=True
        ):
            batch_ptrs.append(u_s.ctypes.data)
            acc.update_ivt(k0, k1, q_s, u_s, v_s)
        assert len(set(batch_ptrs)) == 1
        got_uq, got_vq, got_ivt = acc.finalize(consume=True)
        tgt_shape = _grid_shape(g_tgt)
        ivt_tol = 1e-11 if dtype == np.float64 else 1e-4
        np.testing.assert_allclose(
            got_uq.reshape(tgt_shape), ref_uq, rtol=ivt_tol, atol=ivt_tol
        )
        np.testing.assert_allclose(
            got_vq.reshape(tgt_shape), ref_vq, rtol=ivt_tol, atol=ivt_tol
        )
        np.testing.assert_allclose(
            got_ivt.reshape(tgt_shape), ref_ivt, rtol=ivt_tol, atol=ivt_tol
        )

    rg_fpw.close()


def test_regrid_fields_batch_axis_spectral_and_validation() -> None:
    g_src = parse_grid("F8")
    g_tgt = parse_grid("F12")
    rng = np.random.default_rng(11)
    u = rng.normal(size=(4, *_grid_shape(g_src))).astype(np.float64)
    v = rng.normal(size=(4, *_grid_shape(g_src))).astype(np.float64)

    # Regular-to-regular bilinear with moved axis=(0, 1)
    rg_bilin = fp.Regridder(g_src, g_tgt, method="bilinear")
    u_t = np.moveaxis(u, 0, -1)
    v_t = np.moveaxis(v, 0, -1)
    u_out_t, v_out_t = rg_bilin.regrid_fields_batch(
        [u_t, v_t], axis=(0, 1), chunk_size=2
    )
    np.testing.assert_allclose(
        u_out_t, rg_bilin.regrid_values(u_t, axis=(0, 1), chunk_size=None)
    )
    np.testing.assert_allclose(
        v_out_t, rg_bilin.regrid_values(v_t, axis=(0, 1), chunk_size=None)
    )

    # 2D single-level batch
    u2_out, v2_out = rg_bilin.regrid_fields_batch([u[0], v[0]])
    np.testing.assert_allclose(u2_out, rg_bilin.regrid_values(u[0]))
    np.testing.assert_allclose(v2_out, rg_bilin.regrid_values(v[0]))

    # Spectral linear method (float64 input -> float32 output parity)
    rg_spec = fp.Regridder(g_src, g_tgt, method="linear")
    u_sp, v_sp = rg_spec.regrid_fields_batch([u, v], chunk_size=2)
    assert u_sp.dtype == np.float32
    assert v_sp.dtype == np.float32
    np.testing.assert_allclose(
        u_sp, rg_spec.regrid_values(u, chunk_size=None), rtol=1e-6, atol=1e-6
    )
    np.testing.assert_allclose(
        v_sp, rg_spec.regrid_values(v, chunk_size=None), rtol=1e-6, atol=1e-6
    )

    with pytest.raises(ValueError, match="empty"):
        rg_bilin.regrid_fields_batch([])
    with pytest.raises(ValueError, match="identical non-horizontal"):
        rg_bilin.regrid_fields_batch([u, v[:3]])
