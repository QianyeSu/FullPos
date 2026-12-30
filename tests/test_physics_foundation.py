"""Foundation tests for ``fullpos.physics`` dispatch, lazy isolation, and CI routing."""

from __future__ import annotations

import importlib.util
import pathlib
import subprocess
import sys
from typing import Any

import numpy as np
import pytest
import xarray as xr

import fullpos
import fullpos._resource_budget as rb_mod
import fullpos.physics as fp_physics
import fullpos.xarray_accessor as xa
from fullpos._resource_budget import ResourceBudget, active_num_threads, resource_budget
from fullpos._xarray_compat import is_dask_xarray

sys.dont_write_bytecode = True

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
FAST_VERIFY_PATH = REPO_ROOT / "tools" / "fast_verify.py"


def _load_fast_verify() -> Any:
    spec = importlib.util.spec_from_file_location("fast_verify", FAST_VERIFY_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["fast_verify"] = mod
    spec.loader.exec_module(mod)
    return mod


def _has_physics_native() -> bool:
    try:
        import fullpos._fullpos_rs as rs
    except ImportError:
        return False
    return hasattr(rs, "physics_capabilities") and "physics" in rs.backend_info()


def test_physics_lazy_import_isolation() -> None:
    repo_src = REPO_ROOT / "src"
    code = f"""
import sys
sys.path.insert(0, {str(repo_src)!r})

import fullpos
assert "fullpos.physics" not in sys.modules
assert "fullpos._physics" not in sys.modules

import fullpos.physics as phys
blocked = sorted(
    {{"numpy", "xarray", "pandas", "dask", "scipy", "fullpos._fullpos_rs", "fullpos.xarray_accessor"}}
    & set(sys.modules)
)
assert not blocked, f"Unexpected eager imports on import fullpos.physics: {{blocked}}"
assert fullpos.physics is phys
for sym in ("physics_capabilities", "run_pointwise_slabbed", "run_column_streamed", "ThermodynamicConstants"):
    assert sym in phys.__all__

fn = phys.run_pointwise_slabbed
assert callable(fn)
blocked_after = sorted({{"xarray", "pandas", "dask", "fullpos._fullpos_rs"}} & set(sys.modules))
assert not blocked_after, f"Unexpected optional imports on resolving dispatch helper: {{blocked_after}}"
"""
    proc = subprocess.run(
        [sys.executable, "-B", "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout


def test_accessor_physics_capabilities_delegation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fullpos.register_xarray_accessor()
    monkeypatch.setattr(xa, "_FN_CACHE", {})
    sentinel = {
        "crate": "fullpos-physics",
        "openifs_cycle": "CY49R1",
        "enabled": True,
        "precisions": ["float32", "float64"],
        "modules": ["moist_thermo"],
    }
    monkeypatch.setattr(fp_physics, "physics_capabilities", lambda: sentinel)

    da = xr.DataArray(np.ones((2, 3), dtype=np.float32), dims=("y", "x"))
    ds = xr.Dataset({"t": da})
    assert da.fp.physics_capabilities() is sentinel
    assert ds.fp.physics_capabilities() is sentinel


@pytest.mark.skipif(
    not _has_physics_native(),
    reason="compiled fullpos._fullpos_rs extension with physics feature not available",
)
def test_native_physics_capabilities_and_backend_info() -> None:
    import fullpos._fullpos_rs as rs

    info = rs.backend_info()
    assert info["physics"] is True

    caps = fp_physics.physics_capabilities()
    assert caps["crate"] == "fullpos-physics"
    assert caps["enabled"] is True
    assert caps["openifs_cycle"] == "CY50R1"
    assert caps["precisions"] == ["float32", "float64"]
    assert "moist_thermo" in caps["modules"]
    assert {"cloud_optics", "mcica", "meteofrance_diag", "turbulence_edr"}.issubset(
        set(caps["modules"])
    )

    fullpos.register_xarray_accessor()
    da = xr.DataArray(np.ones((2, 2), dtype=np.float64), dims=("y", "x"))
    ds = xr.Dataset({"t": da})
    assert da.fp.physics_capabilities() == caps
    assert ds.fp.physics_capabilities() == caps


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_pointwise_slabbed_dtype_and_budget_slabbing(
    dtype: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    if not _has_physics_native():
        monkeypatch.setattr(rb_mod, "_set_rust_scoped_threads", lambda _n: None)

    arr = np.arange(8 * 16, dtype=dtype).reshape((8, 16))
    extra = np.ones((8, 16), dtype=dtype) * dtype(2.0)
    calls: list[tuple[tuple[int, ...], int | None]] = []

    def _kernel(x: np.ndarray, y: np.ndarray) -> np.ndarray:
        calls.append((x.shape, active_num_threads()))
        return (x * dtype(0.5) + y).astype(x.dtype, copy=False)

    with resource_budget(max_mem=4096):
        out = fp_physics.run_pointwise_slabbed(
            arr,
            extra_inputs=(extra,),
            kernel=_kernel,
            operator="pointwise_test",
            history_op="fullpos pointwise_test",
            num_threads=1,
        )

    assert isinstance(out, np.ndarray)
    assert out.dtype == np.dtype(dtype)
    assert out.shape == arr.shape
    assert len(calls) > 1
    assert all(threads == 1 for _, threads in calls)
    np.testing.assert_allclose(out, arr * dtype(0.5) + extra)


def test_pointwise_slabbed_coerces_integer_and_supports_tuple_outputs() -> None:
    int_arr = np.arange(12, dtype=np.int32).reshape((3, 4))

    def _dual_kernel(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return x + 1.0, x * 2.0

    with resource_budget(max_mem=256):
        out_a, out_b = fp_physics.run_pointwise_slabbed(
            int_arr,
            kernel=_dual_kernel,
            operator="dual_test",
            history_op="fullpos dual_test",
        )

    assert out_a.dtype == np.float64
    assert out_b.dtype == np.float64
    np.testing.assert_allclose(out_a, int_arr.astype(np.float64) + 1.0)
    np.testing.assert_allclose(out_b, int_arr.astype(np.float64) * 2.0)


def test_pointwise_slabbed_dataarray_coords_history_and_constants(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _FakeConstants:
        is_default = False

        @staticmethod
        def overrides() -> dict[str, float]:
            return {"rd": 288.0}

    if not _has_physics_native():
        import fullpos._physics._dispatch as dispatch_mod

        monkeypatch.setattr(
            dispatch_mod, "coerce_constants", lambda _c: _FakeConstants()
        )

    lat = np.linspace(-30.0, 30.0, 4)
    lon = np.linspace(0.0, 90.0, 6)
    da = xr.DataArray(
        np.full((4, 6), 280.0, dtype=np.float32),
        dims=("latitude", "longitude"),
        coords={"latitude": lat, "longitude": lon},
        attrs={"units": "K", "history": "prior step"},
        name="temperature",
    )
    extra = xr.DataArray(
        np.full((6, 4), 2.0, dtype=np.float32),
        dims=("longitude", "latitude"),
        coords={"longitude": lon, "latitude": lat},
    )

    out = fp_physics.run_pointwise_slabbed(
        da,
        extra_inputs=(extra,),
        kernel=lambda t, d: t + d,
        operator="thermo_shift",
        history_op="fullpos thermo_shift",
        constants={"rd": 288.0},
        budget=ResourceBudget(max_mem=512),
    )

    assert isinstance(out, xr.DataArray)
    assert out.dtype == np.float32
    assert out.dims == da.dims
    assert out.name == "temperature"
    np.testing.assert_allclose(out.coords["latitude"].values, lat)
    np.testing.assert_allclose(out.coords["longitude"].values, lon)
    np.testing.assert_allclose(out.values, np.full((4, 6), 282.0, dtype=np.float32))
    history_lines = out.attrs["history"].splitlines()
    assert "fullpos thermo_shift" in history_lines[0]
    assert "constants(" in history_lines[0]
    assert "rd=288" in history_lines[0]
    assert history_lines[1] == "prior step"


@pytest.mark.skipif(
    not _has_physics_native(),
    reason="compiled fullpos._fullpos_rs extension with physics feature not available",
)
def test_pointwise_slabbed_native_thermodynamic_constants() -> None:
    da = xr.DataArray(
        np.full((2, 3), 280.0, dtype=np.float64),
        dims=("latitude", "longitude"),
        attrs={"units": "K"},
    )
    consts = fp_physics.ThermodynamicConstants(rd=288.5)
    out = fp_physics.run_pointwise_slabbed(
        da,
        kernel=lambda t: t + consts.rd,
        operator="thermo_const_native",
        history_op="fullpos thermo_const_native",
        constants=consts,
    )
    np.testing.assert_allclose(out.values, np.full((2, 3), 568.5, dtype=np.float64))
    assert "constants(" in out.attrs["history"]
    assert "rd=288.5" in out.attrs["history"]


def test_pointwise_slabbed_dask_lazy_execution() -> None:
    if importlib.util.find_spec("dask") is None:
        pytest.skip("dask not installed")

    da = xr.DataArray(
        np.arange(24, dtype=np.float32).reshape((4, 6)),
        dims=("y", "x"),
        coords={"y": np.arange(4), "x": np.arange(6)},
        attrs={"units": "K"},
    ).chunk({"y": 2, "x": 3})

    lazy_out = fp_physics.run_pointwise_slabbed(
        da,
        kernel=lambda x: x * np.float32(3.0),
        operator="lazy_scale",
        history_op="fullpos lazy_scale",
    )
    assert isinstance(lazy_out, xr.DataArray)
    assert is_dask_xarray(lazy_out)
    assert lazy_out.dtype == np.float32
    computed = lazy_out.compute()
    np.testing.assert_allclose(computed.values, da.values * np.float32(3.0))
    assert "fullpos lazy_scale" in computed.attrs["history"]


def test_pointwise_slabbed_rejects_mismatched_shape() -> None:
    a = np.ones((2, 3), dtype=np.float64)
    b = np.ones((2, 4), dtype=np.float64)
    with pytest.raises(ValueError, match="does not match primary shape"):
        fp_physics.run_pointwise_slabbed(
            a,
            extra_inputs=(b,),
            kernel=lambda x, y: x + y,
            operator="bad_shape",
            history_op="fullpos bad_shape",
        )


def test_column_streamed_mock_accumulator_contract(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    if not _has_physics_native():
        monkeypatch.setattr(rb_mod, "_set_rust_scoped_threads", lambda _n: None)

    class _MockColumnAccumulator:
        def __init__(self, shape_no_v: tuple[int, ...], nlev: int) -> None:
            self.ncol = int(np.prod(shape_no_v))
            self.nlev = nlev
            self.ranges: list[tuple[int, int]] = []
            self.threads: list[int | None] = []
            self.estimated_steps: list[int] = []
            self.consumed = False
            self.acc = np.zeros(shape_no_v, dtype=np.float64)

        def estimate_memory_bytes(self, chunk_levels: int) -> dict[str, int]:
            self.estimated_steps.append(chunk_levels)
            return {
                "state_bytes": self.ncol * 8,
                "tile_scratch_bytes": 64,
                "nlev": self.nlev,
                "per_level_input_bytes": self.ncol * 8,
            }

        def update(self, k_start: int, k_stop: int, chunk: xr.DataArray) -> bool:
            self.ranges.append((k_start, k_stop))
            self.threads.append(active_num_threads())
            self.acc += np.asarray(chunk.values).sum(axis=chunk.dims.index("level"))
            return False

        def finalize(self, consume: bool = False) -> np.ndarray:
            assert consume is True
            self.consumed = True
            return self.acc

    data = np.arange(2 * 6 * 3, dtype=np.float64).reshape((2, 6, 3))
    da = xr.DataArray(
        data,
        dims=("time", "level", "x"),
        coords={"time": [0, 1], "level": np.arange(6), "x": [10.0, 20.0, 30.0]},
        attrs={"units": "kg m-2"},
        name="col_sum",
    )
    created: list[_MockColumnAccumulator] = []

    def _make_acc(
        block: xr.DataArray, _sel: dict[str, slice]
    ) -> _MockColumnAccumulator:
        shape_no_v = tuple(block.sizes[d] for d in block.dims if d != "level")
        acc = _MockColumnAccumulator(shape_no_v, block.sizes["level"])
        created.append(acc)
        return acc

    out = fp_physics.run_column_streamed(
        da,
        make_accumulator=_make_acc,
        feed_chunk=lambda acc, chunk, ks, ke: acc.update(ks, ke, chunk),
        vertical_dim="level",
        direction="bottom_up",
        chunks={"time": 1, "level": 2},
        operator="mock_column",
        history_op="fullpos mock_column",
        num_threads=1,
        estimate_memory_bytes=lambda acc, step: acc.estimate_memory_bytes(step),
    )

    assert len(created) == 2
    for acc in created:
        assert acc.consumed is True
        assert acc.estimated_steps == [2]
        assert acc.ranges == [(4, 6), (2, 4), (0, 2)]
        assert acc.threads == [1, 1, 1]

    assert isinstance(out, xr.DataArray)
    assert out.dims == ("time", "x")
    assert out.name == "col_sum"
    np.testing.assert_allclose(out.coords["time"].values, [0, 1])
    np.testing.assert_allclose(out.coords["x"].values, [10.0, 20.0, 30.0])
    np.testing.assert_allclose(out.values, data.sum(axis=1))
    assert "fullpos mock_column" in out.attrs["history"]


def test_column_streamed_early_exit_numpy() -> None:
    seen_ranges: list[tuple[int, int]] = []

    class _EarlyExitAcc:
        def __init__(self) -> None:
            self.out = np.zeros((3,), dtype=np.float64)

        def update(self, ks: int, ke: int, chunk: np.ndarray) -> bool:
            seen_ranges.append((ks, ke))
            self.out += chunk.sum(axis=0)
            return ks == 0 and ke == 2

        def finalize(self, consume: bool = False) -> np.ndarray:
            assert consume is True
            return self.out

    arr = np.ones((5, 3), dtype=np.float64)
    res = fp_physics.run_column_streamed(
        arr,
        make_accumulator=_EarlyExitAcc,
        feed_chunk=lambda acc, chunk, ks, ke: acc.update(ks, ke, chunk),
        axis=0,
        direction="top_down",
        chunks=2,
    )

    assert seen_ranges == [(0, 2)]
    np.testing.assert_allclose(res, np.full((3,), 2.0))


def test_fast_verify_routes_fullpos_physics_and_core() -> None:
    fast_verify = _load_fast_verify()
    assert "fullpos-physics" in fast_verify.PURE_RUST_CRATES
    assert "fullpos-physics" in fast_verify.CRATE_DEPENDENTS["fullpos-core"]
    assert fast_verify.CRATE_DEPENDENTS["fullpos-physics"] == (
        "fullpos-physics",
        "fullpos-py",
    )

    physics_plan = fast_verify.build_verification_plan(
        ["rust/fullpos-physics/src/execution.rs"],
        event_name="pull_request",
        repo_private=False,
        input_full_matrix=False,
        pr_has_full_ci_label=False,
    )
    assert physics_plan.tier == "L2"
    assert physics_plan.rust_quality is True
    assert physics_plan.rust_test is True
    assert physics_plan.type_check is False
    assert physics_plan.python_test is True
    assert physics_plan.rust_crates == ("fullpos-physics",)
    assert physics_plan.rust_test_args == "-p fullpos-physics"
    assert physics_plan.clippy_targets == ("fullpos-physics",)

    core_plan = fast_verify.build_verification_plan(
        ["rust/fullpos-core/src/thermo.rs"],
        event_name="pull_request",
        repo_private=False,
        input_full_matrix=False,
        pr_has_full_ci_label=False,
    )
    assert core_plan.tier == "L2"
    assert "fullpos-physics" in core_plan.rust_crates
    assert core_plan.rust_test_args == "--workspace --exclude fullpos-py"

    py_plan = fast_verify.build_verification_plan(
        ["src/fullpos/physics.py"],
        event_name="pull_request",
        repo_private=False,
        input_full_matrix=False,
        pr_has_full_ci_label=False,
    )
    assert py_plan.tier == "L1"
    assert py_plan.rust_quality is False
    assert py_plan.rust_test is False
    assert py_plan.type_check is True
    assert py_plan.python_test is True
