"""Regression and AST verification tests for centralized Dask map_blocks runtime context capture."""

from __future__ import annotations

import ast
import concurrent.futures
import multiprocessing.pool
import pathlib
import pickle
import subprocess
import sys
import threading
import types
from typing import Any
from unittest.mock import MagicMock

import cloudpickle
import dask
import dask.array as da
import numpy as np
import pytest
import xarray as xr

import fullpos as fp
from fullpos._resource_budget import (
    DaskRuntimeContext,
    PlannerPolicy,
    ResourceBudget,
    _pool_has_concurrent_thread,
    active_num_threads,
    active_rayon_threads,
    capture_dask_runtime_context,
    get_active_resource_budget,
    map_blocks_with_context,
    resource_budget,
    scoped_threads,
    wrap_dask_block_callable,
)
from fullpos.grids import GaussianGrid, parse_grid
from fullpos.interpolation.xarray import regrid_data_array
from fullpos.physics import diagnose_satur

SCHEDULERS = ("synchronous", "threads")


def _top_level_identity_block(block: np.ndarray, *, offset: float = 0.0) -> np.ndarray:
    return block + offset


def _top_level_block_info_fn(block: np.ndarray, block_info: Any = None) -> np.ndarray:
    assert isinstance(block_info, dict)
    assert get_active_resource_budget() is not None
    assert active_num_threads() == 1
    return block + 1.0


def _top_level_raising_block(block: np.ndarray) -> np.ndarray:
    assert get_active_resource_budget() is not None
    assert active_num_threads() == 1
    raise RuntimeError("intentional worker failure")


@pytest.mark.parametrize("scheduler", SCHEDULERS)
def test_diagnose_satur_lazy_propagates_budget_and_threads(
    monkeypatch: pytest.MonkeyPatch, scheduler: str
) -> None:
    import fullpos._physics._dispatch as dispatch_mod

    lock = threading.Lock()
    observed: list[tuple[int | None, ResourceBudget | None, int]] = []
    orig_exec = dispatch_mod._execute_slabbed_arrays

    def _spy_exec(*args: Any, **kwargs: Any) -> Any:
        with lock:
            observed.append(
                (
                    active_num_threads(),
                    get_active_resource_budget(),
                    active_rayon_threads(),
                )
            )
        return orig_exec(*args, **kwargs)

    monkeypatch.setattr(dispatch_mod, "_execute_slabbed_arrays", _spy_exec)

    p = da.from_array(np.full((4, 6), 85000.0, dtype=np.float64), chunks=(2, 6))
    t = da.from_array(np.full((4, 6), 280.0, dtype=np.float64), chunks=(2, 6))

    with resource_budget(max_mem="64KB", num_threads=1):
        lazy_out = diagnose_satur(p, t)

    assert get_active_resource_budget() is None
    assert active_num_threads() is None

    with dask.config.set(scheduler=scheduler):
        result = lazy_out.compute()

    assert result.shape == (4, 6)
    assert len(observed) >= 1
    for obs_threads, obs_budget, obs_rayon in observed:
        assert obs_threads == 1
        assert obs_rayon == 1
        assert obs_budget is not None
        assert obs_budget.max_mem == "64KB"

    assert get_active_resource_budget() is None
    assert active_num_threads() is None


@pytest.mark.parametrize("scheduler", SCHEDULERS)
def test_xarray_accessor_diagnose_satur_propagates_explicit_budget_and_threads(
    monkeypatch: pytest.MonkeyPatch, scheduler: str
) -> None:
    import fullpos._physics._dispatch as dispatch_mod

    fp.register_xarray_accessor()

    lock = threading.Lock()
    observed: list[tuple[int | None, ResourceBudget | None]] = []
    orig_exec = dispatch_mod._execute_slabbed_arrays

    def _spy_exec(*args: Any, **kwargs: Any) -> Any:
        with lock:
            observed.append((active_num_threads(), get_active_resource_budget()))
        return orig_exec(*args, **kwargs)

    monkeypatch.setattr(dispatch_mod, "_execute_slabbed_arrays", _spy_exec)

    ds = xr.Dataset(
        {
            "p": (
                ("time", "x"),
                da.from_array(
                    np.full((4, 6), 85000.0, dtype=np.float64), chunks=(2, 6)
                ),
            ),
            "t": (
                ("time", "x"),
                da.from_array(np.full((4, 6), 280.0, dtype=np.float64), chunks=(2, 6)),
            ),
        }
    )

    lazy_out = ds.fp.diagnose_satur(
        pressure="p", temperature="t", max_mem="64KB", num_threads=1
    )
    assert get_active_resource_budget() is None

    with dask.config.set(scheduler=scheduler):
        result = lazy_out.compute()

    assert result.shape == (4, 6)
    assert len(observed) >= 1
    for obs_threads, obs_budget in observed:
        assert obs_threads == 1
        assert obs_budget is not None
        assert obs_budget.max_mem == "64KB"


@pytest.mark.parametrize("scheduler", SCHEDULERS)
def test_regrid_data_array_lazy_propagates_budget_and_threads(
    monkeypatch: pytest.MonkeyPatch, scheduler: str
) -> None:
    import fullpos.interpolation.xarray as xr_interp_mod

    lock = threading.Lock()
    observed: list[tuple[int | None, ResourceBudget | None, int | None]] = []
    orig_regrid = xr_interp_mod.spectral_regrid_chunks

    def _spy_regrid(*args: Any, **kwargs: Any) -> Any:
        with lock:
            observed.append(
                (
                    active_num_threads(),
                    get_active_resource_budget(),
                    kwargs.get("num_threads"),
                )
            )
        return orig_regrid(*args, **kwargs)

    monkeypatch.setattr(xr_interp_mod, "spectral_regrid_chunks", _spy_regrid)

    src_grid = parse_grid("F4")
    tgt_grid = parse_grid("F4")
    assert isinstance(src_grid, GaussianGrid)
    assert isinstance(tgt_grid, GaussianGrid)
    arr = da.from_array(
        np.ones((4, src_grid.nlat, src_grid.work_nlon), dtype=np.float64),
        chunks=(2, src_grid.nlat, src_grid.work_nlon),
    )
    da_obj = xr.DataArray(arr, dims=("time", "latitude", "longitude"))

    with resource_budget(max_mem="64KB", num_threads=1):
        lazy_out = regrid_data_array(da_obj, source_grid=src_grid, target_grid=tgt_grid)

    assert get_active_resource_budget() is None

    with dask.config.set(scheduler=scheduler):
        result = lazy_out.compute()

    assert result.shape == (4, tgt_grid.nlat, tgt_grid.work_nlon)
    assert len(observed) >= 1
    for obs_threads, obs_budget, arg_threads in observed:
        assert obs_threads == 1
        assert arg_threads == 1
        assert obs_budget is not None
        assert obs_budget.max_mem == "64KB"

    # Also verify explicit max_mem and num_threads override outer context.
    observed.clear()
    with resource_budget(max_mem="128KB", num_threads=2):
        lazy_override = regrid_data_array(
            da_obj,
            source_grid=src_grid,
            target_grid=tgt_grid,
            max_mem="64KB",
            num_threads=1,
        )

    with dask.config.set(scheduler=scheduler):
        lazy_override.compute()

    assert len(observed) >= 1
    for obs_threads, obs_budget, arg_threads in observed:
        assert obs_threads == 1
        assert arg_threads == 1
        assert obs_budget is not None
        assert obs_budget.max_mem == "64KB"


@pytest.mark.parametrize("scheduler", SCHEDULERS)
def test_nabla_divergence_lazy_propagates_budget_and_threads(
    monkeypatch: pytest.MonkeyPatch, scheduler: str
) -> None:
    import fullpos.operators as operators_mod

    lock = threading.Lock()
    observed: list[tuple[int | None, ResourceBudget | None, int | None]] = []
    orig_slabs = operators_mod._run_nabla_slabs

    def _spy_slabs(*args: Any, **kwargs: Any) -> Any:
        with lock:
            observed.append(
                (
                    active_num_threads(),
                    get_active_resource_budget(),
                    kwargs.get("num_threads"),
                )
            )
        return orig_slabs(*args, **kwargs)

    monkeypatch.setattr(operators_mod, "_run_nabla_slabs", _spy_slabs)

    grid = parse_grid("LL30")
    shape = (4, grid.nlat, grid.nlon)
    u = da.from_array(
        np.ones(shape, dtype=np.float64), chunks=(2, grid.nlat, grid.nlon)
    )
    v = da.from_array(
        np.zeros(shape, dtype=np.float64), chunks=(2, grid.nlat, grid.nlon)
    )

    with resource_budget(max_mem="64KB", num_threads=1):
        lazy_out = fp.nabla_divergence(u, v, grid=grid)

    assert get_active_resource_budget() is None

    with dask.config.set(scheduler=scheduler):
        result = lazy_out.compute()

    assert result.shape == shape
    assert len(observed) >= 1
    for obs_threads, obs_budget, arg_threads in observed:
        assert obs_threads == 1
        assert arg_threads == 1
        assert obs_budget is not None
        assert obs_budget.max_mem == "64KB"


@pytest.mark.parametrize("scheduler", SCHEDULERS)
def test_spectral_filter_lazy_propagates_budget_and_threads(
    monkeypatch: pytest.MonkeyPatch, scheduler: str
) -> None:
    import fullpos.filters.spectral as spec_filter_mod

    lock = threading.Lock()
    observed: list[tuple[int | None, ResourceBudget | None]] = []
    orig_fn = spec_filter_mod._fused_diagonal_chunks

    def _spy_fn(*args: Any, **kwargs: Any) -> Any:
        with lock:
            observed.append((active_num_threads(), get_active_resource_budget()))
        return orig_fn(*args, **kwargs)

    monkeypatch.setattr(spec_filter_mod, "_fused_diagonal_chunks", _spy_fn)

    grid = parse_grid("F4")
    assert isinstance(grid, GaussianGrid)
    shape = (4, grid.nlat, grid.work_nlon)
    arr = da.from_array(
        np.ones(shape, dtype=np.float64), chunks=(2, grid.nlat, grid.work_nlon)
    )

    with resource_budget(max_mem="64KB", num_threads=1):
        lazy_out = fp.spectral_filter(arr, grid=grid, ntrunc=3)

    assert get_active_resource_budget() is None

    with dask.config.set(scheduler=scheduler):
        result = lazy_out.compute()

    assert result.shape == shape
    assert len(observed) >= 1
    for obs_threads, obs_budget in observed:
        assert obs_threads == 1
        assert obs_budget is not None
        assert obs_budget.max_mem == "64KB"


@pytest.mark.parametrize("scheduler", SCHEDULERS)
def test_regridder_regrid_values_lazy_propagates_budget_and_threads(
    monkeypatch: pytest.MonkeyPatch, scheduler: str
) -> None:
    import fullpos.interpolation.regridder as regridder_mod

    lock = threading.Lock()
    observed: list[tuple[int | None, ResourceBudget | None, int | None]] = []
    orig_block = regridder_mod._lazy_regrid_block

    def _spy_block(*args: Any, **kwargs: Any) -> Any:
        with lock:
            observed.append(
                (
                    active_num_threads(),
                    get_active_resource_budget(),
                    kwargs.get("num_threads"),
                )
            )
        return orig_block(*args, **kwargs)

    monkeypatch.setattr(regridder_mod, "_lazy_regrid_block", _spy_block)

    src_grid = parse_grid("LL30")
    tgt_grid = parse_grid("LL45")
    rg = fp.Regridder(src_grid, tgt_grid, method="linear")
    arr = da.from_array(
        np.ones((4, src_grid.nlat, src_grid.nlon), dtype=np.float64),
        chunks=(2, src_grid.nlat, src_grid.nlon),
    )

    with resource_budget(max_mem="64KB", num_threads=1):
        lazy_out = rg.regrid_values(arr)

    assert get_active_resource_budget() is None

    with dask.config.set(scheduler=scheduler):
        result = lazy_out.compute()

    assert result.shape == (4, tgt_grid.nlat, tgt_grid.nlon)
    assert len(observed) >= 1
    for obs_threads, obs_budget, arg_threads in observed:
        assert obs_threads == 1
        assert arg_threads == 1
        assert obs_budget is not None
        assert obs_budget.max_mem == "64KB"


def test_wrapped_callable_and_context_pickle_and_cloudpickle_roundtrip() -> None:
    with resource_budget(
        max_mem="64KB",
        num_threads=1,
        policy=PlannerPolicy(auto_budget_ratio=0.4),
    ):
        ctx = capture_dask_runtime_context()
        wrapped = wrap_dask_block_callable(_top_level_identity_block, context=ctx)
        wrapped_info = wrap_dask_block_callable(_top_level_block_info_fn, context=ctx)

    assert isinstance(ctx, DaskRuntimeContext)
    assert ctx.budget is not None
    assert ctx.budget.max_mem == "64KB"
    assert ctx.num_threads == 1

    for ser in (pickle, cloudpickle):
        restored_ctx = ser.loads(ser.dumps(ctx))
        assert restored_ctx == ctx

        restored_fn = ser.loads(ser.dumps(wrapped))
        out = restored_fn(np.array([1.0, 2.0]), offset=3.0)
        np.testing.assert_allclose(out, np.array([4.0, 5.0]))

        restored_info = ser.loads(ser.dumps(wrapped_info))
        assert dask.utils.has_keyword(restored_info, "block_info")

    # Verify block_info injection works end-to-end through map_blocks_with_context.
    x = da.from_array(np.zeros((4,), dtype=np.float64), chunks=(2,))
    with resource_budget(max_mem="64KB", num_threads=1):
        y = map_blocks_with_context(_top_level_block_info_fn, x, dtype=np.float64)

    with dask.config.set(scheduler="synchronous"):
        np.testing.assert_allclose(y.compute(), np.ones((4,), dtype=np.float64))


@pytest.mark.parametrize("scheduler", SCHEDULERS)
def test_worker_contextvar_restored_after_compute_and_on_exception(
    scheduler: str,
) -> None:
    x = da.from_array(np.ones((4,), dtype=np.float64), chunks=(2,))

    with resource_budget(max_mem="64KB", num_threads=1):
        ok_graph = map_blocks_with_context(
            _top_level_identity_block, x, dtype=np.float64
        )
        err_graph = map_blocks_with_context(
            _top_level_raising_block, x, dtype=np.float64
        )

    # Prior state is None.
    assert get_active_resource_budget() is None
    assert active_num_threads() is None

    with dask.config.set(scheduler=scheduler):
        ok_graph.compute()
    assert get_active_resource_budget() is None
    assert active_num_threads() is None

    # Prior state is restored even when a worker block raises an exception.
    with resource_budget(max_mem="256KB", num_threads=2):
        with pytest.raises(RuntimeError, match="intentional worker failure"):
            with dask.config.set(scheduler=scheduler):
                err_graph.compute()
        outer_budget = get_active_resource_budget()
        assert outer_budget is not None
        assert outer_budget.max_mem == "256KB"
        assert active_num_threads() == 2

    assert get_active_resource_budget() is None
    assert active_num_threads() is None


def test_explicit_override_precedence_in_capture() -> None:
    with resource_budget(max_mem="128KB", num_threads=2):
        ctx = capture_dask_runtime_context(max_mem="64KB", num_threads=1)
        assert ctx.budget is not None
        assert ctx.budget.max_mem == "64KB"
        assert ctx.num_threads == 1

    with scoped_threads(1):
        ctx_threads_only = capture_dask_runtime_context()
        assert ctx_threads_only.num_threads == 1


def _is_context_fallback_shim(node: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    return any(
        isinstance(sub, ast.Constant) and sub.value == "map_blocks_with_context"
        for sub in ast.walk(node)
    )


def test_all_map_blocks_route_through_centralized_wrapper() -> None:
    src_root = pathlib.Path(__file__).resolve().parents[1] / "src" / "fullpos"
    allowed_file = src_root / "_resource_budget.py"
    violations: list[str] = []

    def _visit(node: ast.AST, *, rel: pathlib.Path, in_shim: bool) -> None:
        next_in_shim = in_shim
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            next_in_shim = in_shim or _is_context_fallback_shim(node)
        elif isinstance(node, ast.Call) and not in_shim:
            fn = node.func
            call_name = (
                fn.attr
                if isinstance(fn, ast.Attribute)
                else (fn.id if isinstance(fn, ast.Name) else "")
            )
            if call_name == "map_blocks":
                violations.append(f"{rel}:{node.lineno}")
        for child in ast.iter_child_nodes(node):
            _visit(child, rel=rel, in_shim=next_in_shim)

    for py_path in sorted(src_root.rglob("*.py")):
        if py_path == allowed_file:
            continue
        tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
        _visit(tree, rel=py_path.relative_to(src_root), in_shim=False)

    assert not violations, (
        "Direct map_blocks() calls found outside _resource_budget.map_blocks_with_context: "
        + ", ".join(violations)
    )


def test_resource_budget_module_does_not_import_dask_eagerly() -> None:
    code = (
        "import sys; "
        "import fullpos._resource_budget as rb; "
        "rb.capture_dask_runtime_context(); "
        "assert 'dask' not in sys.modules, 'dask was imported eagerly'"
    )
    proc = subprocess.run(
        [sys.executable, "-B", "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


def test_default_dask_threads_auto_scopes_to_single_rayon_thread(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("FULLPOS_NUM_THREADS", raising=False)
    monkeypatch.delenv("SKYBORN_NUM_THREADS", raising=False)
    monkeypatch.delenv("FULLPOS_DASK_AUTO_THREADS", raising=False)

    default_rayon = active_rayon_threads()
    n_chunks = max(2, default_rayon)
    barrier = threading.Barrier(n_chunks)
    lock = threading.Lock()
    observed_threads: list[tuple[int | None, int, int]] = []
    observed_sync: list[tuple[int | None, int, int]] = []

    def _probe_block(
        block: np.ndarray, *, target_list: list[Any], sync_barrier: bool = False
    ) -> np.ndarray:
        if sync_barrier:
            barrier.wait(timeout=10.0)
        with lock:
            target_list.append(
                (active_num_threads(), active_rayon_threads(), threading.get_ident())
            )
        return block + 1.0

    meta = np.empty((0, 0), dtype=np.float64)
    x = da.from_array(np.zeros((n_chunks * 2, 4), dtype=np.float64), chunks=(2, 4))
    y_thr = map_blocks_with_context(
        _probe_block,
        x,
        target_list=observed_threads,
        sync_barrier=default_rayon > 1,
        dtype=np.float64,
        meta=meta,
    )
    y_sync = map_blocks_with_context(
        _probe_block,
        x,
        target_list=observed_sync,
        sync_barrier=False,
        dtype=np.float64,
        meta=meta,
    )

    with dask.config.set(scheduler="threads"):
        out_thr = y_thr.compute()
    np.testing.assert_allclose(out_thr, np.ones((n_chunks * 2, 4), dtype=np.float64))
    assert len(observed_threads) == n_chunks
    if default_rayon > 1:
        worker_tids = {tid for _, _, tid in observed_threads}
        assert len(worker_tids) == n_chunks
        for obs_num, obs_rayon, _ in observed_threads:
            assert obs_num == 1
            assert obs_rayon == 1

    # Synchronous and single-threaded schedulers preserve full Rayon parallelism.
    for sched in ("synchronous", "single-threaded"):
        observed_sync.clear()
        with dask.config.set(scheduler=sched):
            out_sync = y_sync.compute()
        np.testing.assert_allclose(
            out_sync, np.ones((n_chunks * 2, 4), dtype=np.float64)
        )
        assert len(observed_sync) == n_chunks
        for obs_num, obs_rayon, _ in observed_sync:
            assert obs_num is None
            assert obs_rayon == default_rayon

    assert active_num_threads() is None
    assert active_rayon_threads() == default_rayon


def test_dask_auto_threads_opt_out_and_precedence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("FULLPOS_NUM_THREADS", raising=False)
    monkeypatch.delenv("SKYBORN_NUM_THREADS", raising=False)
    monkeypatch.delenv("FULLPOS_DASK_AUTO_THREADS", raising=False)

    default_rayon = active_rayon_threads()
    lock = threading.Lock()
    observed: list[tuple[int | None, int]] = []

    def _probe_block(block: np.ndarray) -> np.ndarray:
        with lock:
            observed.append((active_num_threads(), active_rayon_threads()))
        return block + 1.0

    meta = np.empty((0, 0), dtype=np.float64)
    x = da.from_array(np.zeros((4, 4), dtype=np.float64), chunks=(2, 4))

    # 1. FULLPOS_DASK_AUTO_THREADS=0 disables auto-scoping.
    monkeypatch.setenv("FULLPOS_DASK_AUTO_THREADS", "0")
    y_opt_out = map_blocks_with_context(_probe_block, x, dtype=np.float64, meta=meta)
    with dask.config.set(scheduler="threads"):
        y_opt_out.compute()
    assert len(observed) == 2
    for obs_num, obs_rayon in observed:
        assert obs_num is None
        assert obs_rayon == default_rayon

    # 2. Explicit FULLPOS_NUM_THREADS overrides auto-scoping even when auto-scoping is enabled.
    monkeypatch.delenv("FULLPOS_DASK_AUTO_THREADS", raising=False)
    observed.clear()
    y_default_graph = map_blocks_with_context(
        _probe_block, x, dtype=np.float64, meta=meta
    )
    monkeypatch.setenv("FULLPOS_NUM_THREADS", "2")
    with dask.config.set(scheduler="threads"):
        y_default_graph.compute()
    assert len(observed) == 2
    for obs_num, obs_rayon in observed:
        assert obs_num == 2
        assert obs_rayon == 2

    # 3. Active resource_budget(num_threads=2) and scoped_threads(2) override auto-scoping.
    monkeypatch.delenv("FULLPOS_NUM_THREADS", raising=False)
    for cm in (resource_budget(num_threads=2), scoped_threads(2)):
        observed.clear()
        with cm:
            y_scoped = map_blocks_with_context(
                _probe_block, x, dtype=np.float64, meta=meta
            )
        with dask.config.set(scheduler="threads"):
            y_scoped.compute()
        assert len(observed) == 2
        for obs_num, obs_rayon in observed:
            assert obs_num == 2
            assert obs_rayon == 2

    assert active_num_threads() is None
    assert active_rayon_threads() == default_rayon


def test_dask_distributed_worker_nthreads_detection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    distributed = pytest.importorskip("distributed")
    monkeypatch.delenv("FULLPOS_NUM_THREADS", raising=False)
    monkeypatch.delenv("SKYBORN_NUM_THREADS", raising=False)
    monkeypatch.delenv("FULLPOS_DASK_AUTO_THREADS", raising=False)

    default_rayon = active_rayon_threads()

    def _probe_rayon(block: np.ndarray) -> np.ndarray:
        return np.full_like(block, float(active_rayon_threads()))

    x = da.from_array(np.zeros((4, 2), dtype=np.float64), chunks=(2, 2))
    y = map_blocks_with_context(_probe_rayon, x, dtype=np.float64)

    with distributed.Client(
        n_workers=1, threads_per_worker=1, processes=False
    ) as _client_1t:
        out_1t = y.compute()
    np.testing.assert_allclose(out_1t, float(default_rayon))

    with distributed.Client(
        n_workers=1, threads_per_worker=2, processes=False
    ) as _client_2t:
        out_2t = y.compute()
    np.testing.assert_allclose(out_2t, 1.0)


def test_dask_synchronous_vs_threads_parity_regrid_vertical_physics(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("FULLPOS_NUM_THREADS", raising=False)
    monkeypatch.delenv("SKYBORN_NUM_THREADS", raising=False)
    monkeypatch.delenv("FULLPOS_DASK_AUTO_THREADS", raising=False)

    rng = np.random.default_rng(42)

    # 1. Regridding parity (bilinear + spectral)
    src_ll = parse_grid("LL30")
    tgt_ll = parse_grid("LL45")
    rg = fp.Regridder(src_ll, tgt_ll, method="linear")
    arr_ll = da.from_array(
        rng.normal(280.0, 10.0, size=(4, src_ll.nlat, src_ll.nlon)),
        chunks=(1, src_ll.nlat, src_ll.nlon),
    )
    lazy_regrid = rg.regrid_values(arr_ll)
    regrid_sync = lazy_regrid.compute(scheduler="synchronous")
    regrid_thr = lazy_regrid.compute(scheduler="threads")
    np.testing.assert_allclose(
        regrid_thr, regrid_sync, rtol=1e-11, atol=1e-12, equal_nan=True
    )

    # 2. Vertical interpolation parity (hybrid -> pressure)
    nlev = 6
    ak = np.array(
        [0.0, 2000.0, 8000.0, 15000.0, 12000.0, 4000.0, 0.0], dtype=np.float64
    )
    bk = np.array([0.0, 0.0, 0.05, 0.25, 0.55, 0.85, 1.0], dtype=np.float64)
    t_vals = np.broadcast_to(
        np.linspace(215.0, 292.0, nlev)[None, :, None], (4, nlev, 12)
    ) + rng.normal(0.0, 0.5, size=(4, nlev, 12))
    sp_vals = 101325.0 + rng.normal(0.0, 500.0, size=(4, 12))
    t_da = xr.DataArray(
        da.from_array(t_vals, chunks=(1, nlev, 12)),
        dims=("time", "hybrid", "x"),
    )
    sp_da = xr.DataArray(
        da.from_array(sp_vals, chunks=(1, 12)),
        dims=("time", "x"),
    )
    lazy_vert = fp.vertical_interpolate(
        t_da,
        target="pressure",
        levels=np.array([50000.0, 70000.0, 85000.0], dtype=np.float64),
        hybrid_coefficients=(ak, bk),
        surface_pressure=sp_da,
    )
    vert_sync = lazy_vert.compute(scheduler="synchronous").values
    vert_thr = lazy_vert.compute(scheduler="threads").values
    np.testing.assert_allclose(
        vert_thr, vert_sync, rtol=1e-11, atol=1e-12, equal_nan=True
    )

    # 3. Physics diagnostics parity (diagnose_satur)
    p_da = da.from_array(rng.uniform(30000.0, 100000.0, size=(8, 16)), chunks=(2, 16))
    temp_da = da.from_array(rng.uniform(230.0, 305.0, size=(8, 16)), chunks=(2, 16))
    lazy_phys = diagnose_satur(p_da, temp_da)
    phys_sync = lazy_phys.compute(scheduler="synchronous")
    phys_thr = lazy_phys.compute(scheduler="threads")
    np.testing.assert_allclose(
        phys_thr, phys_sync, rtol=1e-11, atol=1e-12, equal_nan=True
    )


def test_dask_custom_threadpool_auto_scoping(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("FULLPOS_NUM_THREADS", raising=False)
    monkeypatch.delenv("SKYBORN_NUM_THREADS", raising=False)
    monkeypatch.delenv("FULLPOS_DASK_AUTO_THREADS", raising=False)

    default_rayon = active_rayon_threads()
    lock = threading.Lock()
    observed: list[tuple[int | None, int]] = []

    def _probe_block(block: np.ndarray) -> np.ndarray:
        with lock:
            observed.append((active_num_threads(), active_rayon_threads()))
        return block + 1.0

    meta = np.empty((0, 0), dtype=np.float64)
    x = da.from_array(np.zeros((8, 4), dtype=np.float64), chunks=(2, 4))
    y = map_blocks_with_context(_probe_block, x, dtype=np.float64, meta=meta)

    pool_cases: tuple[tuple[Any, int, bool], ...] = (
        (multiprocessing.pool.ThreadPool, 4, True),
        (multiprocessing.pool.ThreadPool, 1, False),
        (concurrent.futures.ThreadPoolExecutor, 2, True),
        (concurrent.futures.ThreadPoolExecutor, 1, False),
    )
    for pool_cls, n_workers, expect_scoped in pool_cases:
        observed.clear()
        pool = pool_cls(n_workers)
        try:
            with dask.config.set(pool=pool):
                out = y.compute(scheduler="threads")
        finally:
            if hasattr(pool, "close"):
                pool.close()
                pool.join()
            else:
                pool.shutdown()

        np.testing.assert_allclose(out, np.ones((8, 4), dtype=np.float64))
        assert len(observed) == 4
        if expect_scoped and default_rayon > 1:
            for obs_num, obs_rayon in observed:
                assert obs_num == 1
                assert obs_rayon == 1
        elif not expect_scoped:
            for obs_num, obs_rayon in observed:
                assert obs_num is None
                assert obs_rayon == default_rayon

    assert active_num_threads() is None
    assert active_rayon_threads() == default_rayon


def test_pool_thread_membership_guards_non_iterable_and_wrapped_pools() -> None:
    curr = threading.current_thread()
    assert _pool_has_concurrent_thread(None, curr) is None
    assert (
        _pool_has_concurrent_thread(
            types.SimpleNamespace(_threads=123, _pool="not-a-thread-list"),
            curr,
        )
        is None
    )
    assert _pool_has_concurrent_thread(MagicMock(), curr) is None

    for n_workers, expected in ((2, True), (1, False)):
        tp = multiprocessing.pool.ThreadPool(n_workers)
        try:
            pool_threads = getattr(tp, "_pool", ())
            wrapper = types.SimpleNamespace(pool=tp, _max_workers=len(pool_threads))

            def _check_wrapped(w: Any = wrapper) -> bool | None:
                return _pool_has_concurrent_thread(w, threading.current_thread())

            assert tp.apply(_check_wrapped) is expected
        finally:
            tp.close()
            tp.join()
