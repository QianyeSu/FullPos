"""Deterministic gate unit tests and opt-in OpenIFS benchmark integration test."""

from __future__ import annotations

import os
import pathlib
import sys

import numpy as np
import pytest

sys.dont_write_bytecode = True

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
TOOLS_DIR = REPO_ROOT / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import bench_openifs_parity as bench  # noqa: E402


def test_parity_gate_passing_and_failing_thresholds() -> None:
    ref = np.array([1.0, 2.0, np.nan, -4.0], dtype=np.float64)
    ok_actual = np.array([1.0, 2.0 + 1e-12, np.nan, -4.0], dtype=np.float64)
    res_ok = bench.evaluate_parity_gate(
        ok_actual, ref, rtol=1e-11, atol=1e-12, equal_nan=True
    )
    assert res_ok.passed is True
    assert res_ok.status == "pass"
    assert res_ok.nan_mismatch_count == 0
    assert res_ok.max_abs_err <= 2e-12

    bad_actual = np.array([1.0, 2.0 + 1e-6, np.nan, -4.0], dtype=np.float64)
    res_bad = bench.evaluate_parity_gate(
        bad_actual, ref, rtol=1e-11, atol=1e-12, equal_nan=True
    )
    assert res_bad.passed is False
    assert res_bad.status == "fail"
    assert res_bad.max_abs_err >= 9e-7

    nan_mismatch = np.array([1.0, 2.0, 0.0, -4.0], dtype=np.float64)
    res_nan = bench.evaluate_parity_gate(
        nan_mismatch, ref, rtol=1e-11, atol=1e-12, equal_nan=True
    )
    assert res_nan.passed is False
    assert res_nan.nan_mismatch_count == 1

    res_skip = bench.evaluate_parity_gate(ok_actual, None)
    assert res_skip.passed is True
    assert res_skip.status == "skipped"


def test_fortran_speed_gate_thresholds() -> None:
    res_pass = bench.evaluate_fortran_speed_gate(0.95, 1.0, max_fortran_ratio=1.25)
    assert res_pass.passed is True
    assert res_pass.status == "pass"
    assert res_pass.ratio == pytest.approx(0.95)

    res_fail = bench.evaluate_fortran_speed_gate(1.30, 1.0, max_fortran_ratio=1.25)
    assert res_fail.passed is False
    assert res_fail.status == "fail"
    assert res_fail.ratio == pytest.approx(1.30)

    res_skip = bench.evaluate_fortran_speed_gate(1.30, None, max_fortran_ratio=1.25)
    assert res_skip.passed is True
    assert res_skip.status == "skipped"


def test_thread_scaling_gate_n_outer_one_thresholds() -> None:
    res_pass = bench.evaluate_thread_scaling_gate(
        4.0, 1.5, num_threads=4, min_thread_speedup=1.5, n_outer=1
    )
    assert res_pass.passed is True
    assert res_pass.status == "pass"
    assert res_pass.n_outer == 1
    assert res_pass.speedup == pytest.approx(4.0 / 1.5)

    res_fail = bench.evaluate_thread_scaling_gate(
        1.2, 1.0, num_threads=4, min_thread_speedup=1.5, n_outer=1
    )
    assert res_fail.passed is False
    assert res_fail.status == "fail"

    res_skip = bench.evaluate_thread_scaling_gate(
        1.2, None, num_threads=1, min_thread_speedup=1.5, n_outer=1
    )
    assert res_skip.passed is True
    assert res_skip.status == "skipped"

    res_sub = bench.evaluate_thread_scaling_gate(
        0.005,
        0.006,
        num_threads=8,
        min_thread_speedup=1.5,
        n_outer=1,
        min_1t_seconds=0.02,
    )
    assert res_sub.passed is True
    assert "sub-20ms" in res_sub.status

    res_base = bench.evaluate_thread_scaling_gate(
        8.0, 2.0, num_threads=52, min_thread_speedup=1.5, n_outer=1, base_threads=13
    )
    assert res_base.passed is True
    assert res_base.base_threads == 13
    assert res_base.speedup == pytest.approx(4.0)


def test_auto_slab_gate_overhead_and_rss_tracking() -> None:
    res_pass = bench.evaluate_auto_slab_gate(
        1.20,
        1.00,
        max_auto_overhead=1.35,
        rss_delta_auto_bytes=2 * 1024 * 1024,
        rss_delta_none_bytes=8 * 1024 * 1024,
    )
    assert res_pass.passed is True
    assert res_pass.status == "pass"
    assert res_pass.overhead_ratio == pytest.approx(1.20)
    assert res_pass.rss_delta_auto_bytes == 2 * 1024 * 1024

    res_fail = bench.evaluate_auto_slab_gate(
        1.50,
        1.00,
        max_auto_overhead=1.35,
        rss_delta_auto_bytes=1024,
        rss_delta_none_bytes=1024,
    )
    assert res_fail.passed is False
    assert res_fail.status == "fail"

    res_auto_sub = bench.evaluate_auto_slab_gate(
        0.015, 0.005, max_auto_overhead=1.35, min_none_seconds=0.02
    )
    assert res_auto_sub.passed is True
    assert "sub-20ms" in res_auto_sub.status

    synth = bench.build_synthetic_inputs(6, 8, 16, "float32")
    non_contig = [
        k
        for k, v in synth.items()
        if isinstance(v, np.ndarray) and not v.flags.c_contiguous
    ]
    assert non_contig == []


def test_cli_parser_and_kernel_dispatch_sanity() -> None:
    parser = bench.build_parser()
    args = parser.parse_args(
        [
            "--smoke",
            "--no-fortran",
            "--single-thread",
            "--check",
            "--group",
            "vertical",
            "--reps",
            "2",
            "--max-1t-seconds",
            "15",
        ]
    )
    assert args.smoke is True
    assert args.no_fortran is True
    assert args.single_thread is True
    assert args.check is True
    assert args.group == ["vertical"]
    assert args.reps == 2
    assert args.max_1t_seconds == 15.0

    selected = bench._parse_kernels(["gpcty,sim_refl", "nabla_gradient"])
    assert selected == ("gpcty", "sim_refl", "nabla_gradient")
    assert set(bench._parse_groups(["ocean,spectral"])) == {"ocean", "spectral"}

    registered_groups = {spec.group for spec in bench.KERNEL_REGISTRY}
    assert registered_groups == {
        "vertical",
        "horizontal",
        "spectral",
        "ocean",
        "physics",
    }

    registered_physics_submodules = {
        spec.physics_submodule
        for spec in bench.KERNEL_REGISTRY
        if spec.group == "physics" and spec.physics_submodule is not None
    }
    assert registered_physics_submodules == set(bench.PHYSICS_SUBMODULES)
    assert len(registered_physics_submodules) == 17
    assert len(bench.ALL_KERNELS) == len(bench.KERNEL_REGISTRY)

    summary = bench.run_benchmark(
        mode="smoke",
        shape=bench.SMOKE_SHAPE,
        dtype_str="float32",
        kernels=("nabla_gradient",),
        threads=1,
        single_thread=True,
        openifs_src=None,
        no_fortran=True,
        grib_path=None,
        max_fortran_ratio=1.25,
        min_thread_speedup=1.5,
        max_auto_overhead=100.0,
        parity_rtol=None,
        parity_atol=None,
    )
    assert summary.all_passed is True
    assert len(summary.results) == 1
    assert summary.results[0].kernel == "nabla_gradient"
    assert summary.results[0].parity.passed is True
    assert "nabla_gradient" in summary.to_markdown()


@pytest.mark.openifs_bench
@pytest.mark.skipif(
    os.environ.get("FULLPOS_RUN_OPENIFS_BENCH") != "1",
    reason="Set FULLPOS_RUN_OPENIFS_BENCH=1 to run the OpenIFS parity & speed benchmark",
)
def test_openifs_bench_smoke_integration() -> None:
    summary = bench.run_benchmark(
        mode="smoke",
        shape=bench.SMOKE_SHAPE,
        dtype_str="float32",
        kernels=bench.ALL_KERNELS,
        threads=1,
        single_thread=True,
        openifs_src=None,
        no_fortran=True,
        grib_path=None,
        max_fortran_ratio=1.25,
        min_thread_speedup=1.5,
        max_auto_overhead=100.0,
        parity_rtol=None,
        parity_atol=None,
    )
    assert summary.all_passed is True
    assert all(r.parity.passed for r in summary.results)
    assert len(summary.results) == len(bench.ALL_KERNELS)


def test_describe_openifs_shim_requirements_reports_missing_deps(
    tmp_path: pathlib.Path,
) -> None:
    report = bench.describe_openifs_shim_requirements(None)
    assert set(report) == {"sim_refl", "gpcty", "ac_cloud_model", "diag_turb"}
    for entry in report.values():
        assert entry["ready"] is False
        assert entry["error"] is None
        assert entry["required_count"] > 0
        assert any(p.endswith("parkind1.F90") for p in entry["missing"])
    assert any(p.endswith("codetools.f90") for p in report["gpcty"]["missing"])

    empty_report = bench.describe_openifs_shim_requirements(tmp_path)
    assert all(entry["ready"] is False for entry in empty_report.values())
    assert bench.main(["--check-fortran-shims"]) == 0
    assert bench.main(["--check-fortran-shims", "--check"]) == 1
