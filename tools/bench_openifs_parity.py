#!/usr/bin/env python3
"""OpenIFS Fortran vs FullPos Rust parity, thread-scaling, and auto-slab benchmark harness."""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import pathlib
from dataclasses import asdict, dataclass

try:
    import resource
except ImportError:  # pragma: no cover - Windows
    resource = None  # type: ignore[assignment]
import sys
import tempfile
import time
from collections.abc import Callable
from typing import Any

sys.dont_write_bytecode = True

_TOOLS_DIR = pathlib.Path(__file__).resolve().parent
if str(_TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(_TOOLS_DIR))

from bench_openifs_kernels import (  # noqa: E402
    ALL_KERNELS,
    DEFAULT_F320_SHAPE,
    KERNEL_ALIASES,
    KERNEL_BY_NAME,
    KERNEL_GROUPS,
    KERNEL_REGISTRY,
    PHYSICS_SUBMODULES as PHYSICS_SUBMODULES,
    SMOKE_SHAPE,
    CompiledFortranLib,
    build_synthetic_inputs,
    compile_openifs_bench_libs,
    describe_openifs_shim_requirements,
    load_grib_inputs,
    prepare_kernel_inputs,
    run_kernel_once,
    run_openifs_fortran_kernel,
)

_PARITY_CHUNK_ELEMS: int = 4_194_304


@dataclass(frozen=True)
class ParityGateResult:
    """Numerical parity regression gate outcome."""

    passed: bool
    status: str
    max_abs_err: float
    max_rel_err: float
    rtol: float
    atol: float
    nan_mismatch_count: int
    reference_kind: str


@dataclass(frozen=True)
class FortranSpeedGateResult:
    """Rust vs OpenIFS Fortran execution-time ratio gate outcome."""

    passed: bool
    status: str
    t_rust_s: float
    t_fortran_s: float | None
    ratio: float | None
    max_fortran_ratio: float


@dataclass(frozen=True)
class ThreadScalingGateResult:
    """Single-timestep (n_outer=1) base -> NT thread scaling gate outcome."""

    passed: bool
    status: str
    n_outer: int
    num_threads: int
    t_1t_s: float
    t_nt_s: float | None
    speedup: float | None
    min_thread_speedup: float
    base_threads: int = 1


@dataclass(frozen=True)
class AutoSlabGateResult:
    """Auto-slab vs monolithic overhead and peak RSS delta gate outcome."""

    passed: bool
    status: str
    t_auto_s: float | None
    t_none_s: float | None
    overhead_ratio: float | None
    max_auto_overhead: float
    rss_delta_auto_bytes: int
    rss_delta_none_bytes: int


@dataclass(frozen=True)
class KernelBenchmarkResult:
    """Aggregated benchmark and 4-gate outcome for a single kernel."""

    kernel: str
    group: str
    shape: tuple[int, ...]
    dtype: str
    parity: ParityGateResult
    fortran_speed: FortranSpeedGateResult
    thread_scaling: ThreadScalingGateResult
    auto_slab: AutoSlabGateResult
    passed: bool


@dataclass(frozen=True)
class BenchmarkSummary:
    """Full harness summary across all selected kernels."""

    mode: str
    shape: tuple[int, int, int]
    dtype: str
    threads: int
    fortran_available: bool
    results: tuple[KernelBenchmarkResult, ...]
    all_passed: bool

    def to_dict(self) -> dict[str, Any]:
        """Serialize summary to a JSON-compatible dictionary."""
        return {
            "mode": self.mode,
            "shape": list(self.shape),
            "dtype": self.dtype,
            "threads": self.threads,
            "fortran_available": self.fortran_available,
            "all_passed": self.all_passed,
            "results": [asdict(r) for r in self.results],
        }

    def to_markdown(self) -> str:
        """Render a concise Markdown table summarizing all 4 regression gates."""
        lines = [
            f"### OpenIFS vs FullPos Benchmark ({self.mode}, shape={self.shape}, "
            f"dtype={self.dtype}, threads={self.threads}, fortran={self.fortran_available})",
            "",
            "| Group | Kernel | Base (s) | NT (s) | Base->NT | Auto/None | Rust/Fortran | Parity | RSS Delta (auto) | Overall |",
            "| :--- | :--- | ---: | ---: | :--- | :--- | :--- | :--- | ---: | :--- |",
        ]
        for r in self.results:
            t1_val = r.thread_scaling.t_1t_s
            if math.isfinite(t1_val) and t1_val > 0.0:
                t1_str = (
                    f"{t1_val:.4f} ({r.thread_scaling.base_threads}T)"
                    if r.thread_scaling.base_threads > 1
                    else f"{t1_val:.4f}"
                )
            else:
                t1_str = "-"
            nt_val = r.thread_scaling.t_nt_s
            nt_str = (
                f"{nt_val:.4f}"
                if nt_val is not None and math.isfinite(nt_val)
                else (
                    f"{r.auto_slab.t_none_s:.4f}"
                    if r.auto_slab.t_none_s is not None
                    else "-"
                )
            )
            t_str = (
                f"{r.thread_scaling.status} ({r.thread_scaling.speedup:.2f}x)"
                if r.thread_scaling.speedup is not None
                else r.thread_scaling.status
            )
            a_str = (
                f"{r.auto_slab.status} ({r.auto_slab.overhead_ratio:.2f}x)"
                if r.auto_slab.overhead_ratio is not None
                else r.auto_slab.status
            )
            f_str = (
                f"{r.fortran_speed.status} ({r.fortran_speed.ratio:.2f}x, F={r.fortran_speed.t_fortran_s:.4f}s)"
                if r.fortran_speed.ratio is not None
                and r.fortran_speed.t_fortran_s is not None
                else r.fortran_speed.status
            )
            p_str = (
                f"{r.parity.status} ({r.parity.reference_kind}: abs={r.parity.max_abs_err:.2e}, rel={r.parity.max_rel_err:.2e})"
                if r.parity.status != "skipped"
                else "skipped"
            )
            rss_mb = r.auto_slab.rss_delta_auto_bytes / (1024.0 * 1024.0)
            overall = "PASS" if r.passed else "FAIL"
            lines.append(
                f"| `{r.group}` | `{r.kernel}` | {t1_str} | {nt_str} | {t_str} | {a_str} | {f_str} | {p_str} | {rss_mb:+.2f} MiB | {overall} |"
            )
        lines.append("")
        lines.append(
            f"Overall gate status: **{'PASS' if self.all_passed else 'FAIL'}**"
        )
        return "\n".join(lines)


def _flatten_arrays(obj: Any) -> list[Any]:
    """Flatten an array, tuple/list of arrays, or dict of arrays into a list."""
    import numpy as np

    if obj is None:
        return []
    if isinstance(obj, dict):
        out: list[Any] = []
        for k in sorted(obj):
            val = obj[k]
            if isinstance(val, (np.ndarray, list, tuple, dict)) or hasattr(
                val, "shape"
            ):
                arr = np.asarray(val)
                if arr.ndim >= 1 and arr.size > 0:
                    out.append(arr)
        return out
    if isinstance(obj, (tuple, list)):
        out = []
        for item in obj:
            out.extend(_flatten_arrays(item))
        return out
    return [np.asarray(obj)]


def evaluate_parity_gate(
    actual: Any,
    reference: Any,
    *,
    rtol: float = 1e-11,
    atol: float = 1e-12,
    equal_nan: bool = True,
    reference_kind: str = "openifs_fortran",
) -> ParityGateResult:
    """Evaluate numerical parity gate between actual and reference array outputs."""
    import numpy as np

    if reference is None:
        return ParityGateResult(
            passed=True,
            status="skipped",
            max_abs_err=0.0,
            max_rel_err=0.0,
            rtol=float(rtol),
            atol=float(atol),
            nan_mismatch_count=0,
            reference_kind="none",
        )

    actual_list = _flatten_arrays(actual)
    ref_list = _flatten_arrays(reference)
    if len(actual_list) != len(ref_list) or not actual_list:
        return ParityGateResult(
            passed=False,
            status="fail",
            max_abs_err=float("inf"),
            max_rel_err=float("inf"),
            rtol=float(rtol),
            atol=float(atol),
            nan_mismatch_count=0,
            reference_kind=reference_kind,
        )

    max_abs = 0.0
    max_rel = 0.0
    nan_mismatches = 0
    all_ok = True
    eff_rtol = float(rtol)
    eff_atol = float(atol)

    for a_raw, r_raw in zip(actual_list, ref_list, strict=False):
        a_arr = np.asarray(a_raw)
        r_arr = np.asarray(r_raw)
        if a_arr.shape != r_arr.shape:
            return ParityGateResult(
                passed=False,
                status="fail",
                max_abs_err=float("inf"),
                max_rel_err=float("inf"),
                rtol=eff_rtol,
                atol=eff_atol,
                nan_mismatch_count=0,
                reference_kind=reference_kind,
            )
        a_v = a_arr.reshape(-1)
        r_v = r_arr.reshape(-1)
        total = int(a_v.size)
        for start in range(0, total, _PARITY_CHUNK_ELEMS):
            stop = min(total, start + _PARITY_CHUNK_ELEMS)
            a_c = a_v[start:stop]
            r_c = r_v[start:stop]
            if a_c.dtype == r_c.dtype and np.array_equal(a_c, r_c, equal_nan=equal_nan):
                continue

            a_f = np.asarray(a_c, dtype=np.float64)
            r_f = np.asarray(r_c, dtype=np.float64)
            a_nan = np.isnan(a_f)
            r_nan = np.isnan(r_f)
            if equal_nan:
                mismatch = int(np.sum(a_nan != r_nan))
                nan_mismatches += mismatch
                if mismatch > 0:
                    all_ok = False
                valid = ~(a_nan | r_nan)
            else:
                any_nan = a_nan | r_nan
                mismatch = int(np.sum(any_nan))
                nan_mismatches += mismatch
                if mismatch > 0:
                    all_ok = False
                valid = ~any_nan

            if bool(np.any(valid)):
                diff = np.where(valid, np.abs(a_f - r_f), 0.0)
                tol = eff_atol + eff_rtol * np.where(valid, np.abs(r_f), 0.0)
                if not bool(np.all((~valid) | (diff <= tol))):
                    all_ok = False
                local_abs = float(np.max(diff))
                denom = np.where(valid, np.maximum(np.abs(r_f), 1e-30), 1.0)
                local_rel = float(np.max(diff / denom))
                max_abs = max(max_abs, local_abs)
                max_rel = max(max_rel, local_rel)

    return ParityGateResult(
        passed=all_ok,
        status="pass" if all_ok else "fail",
        max_abs_err=max_abs,
        max_rel_err=max_rel,
        rtol=eff_rtol,
        atol=eff_atol,
        nan_mismatch_count=nan_mismatches,
        reference_kind=reference_kind,
    )


def evaluate_fortran_speed_gate(
    t_rust_s: float,
    t_fortran_s: float | None,
    *,
    max_fortran_ratio: float = 1.25,
) -> FortranSpeedGateResult:
    """Evaluate Rust vs OpenIFS Fortran speed ratio gate: t_rust / t_fortran <= max_fortran_ratio."""
    if t_fortran_s is None or t_fortran_s <= 0.0 or not math.isfinite(t_rust_s):
        return FortranSpeedGateResult(
            passed=True,
            status="skipped",
            t_rust_s=float(t_rust_s),
            t_fortran_s=t_fortran_s,
            ratio=None,
            max_fortran_ratio=float(max_fortran_ratio),
        )
    ratio = float(t_rust_s) / float(t_fortran_s)
    passed = ratio <= float(max_fortran_ratio)
    return FortranSpeedGateResult(
        passed=passed,
        status="pass" if passed else "fail",
        t_rust_s=float(t_rust_s),
        t_fortran_s=float(t_fortran_s),
        ratio=ratio,
        max_fortran_ratio=float(max_fortran_ratio),
    )


def evaluate_thread_scaling_gate(
    t_1t_s: float,
    t_nt_s: float | None,
    *,
    num_threads: int,
    min_thread_speedup: float = 1.5,
    n_outer: int = 1,
    min_1t_seconds: float = 0.0,
    base_threads: int = 1,
) -> ThreadScalingGateResult:
    """Evaluate single-timestep (n_outer=1) base -> NT thread scaling gate."""
    if num_threads <= base_threads or t_nt_s is None or t_nt_s <= 0.0:
        return ThreadScalingGateResult(
            passed=True,
            status="skipped",
            n_outer=int(n_outer),
            num_threads=int(num_threads),
            t_1t_s=float(t_1t_s),
            t_nt_s=t_nt_s,
            speedup=None,
            min_thread_speedup=float(min_thread_speedup),
            base_threads=int(base_threads),
        )
    speedup = float(t_1t_s) / float(t_nt_s)
    if min_1t_seconds > 0.0 and float(t_1t_s) < float(min_1t_seconds):
        return ThreadScalingGateResult(
            passed=True,
            status="pass (sub-20ms)",
            n_outer=int(n_outer),
            num_threads=int(num_threads),
            t_1t_s=float(t_1t_s),
            t_nt_s=float(t_nt_s),
            speedup=speedup,
            min_thread_speedup=float(min_thread_speedup),
            base_threads=int(base_threads),
        )
    passed = speedup >= float(min_thread_speedup)
    return ThreadScalingGateResult(
        passed=passed,
        status="pass" if passed else "fail",
        n_outer=int(n_outer),
        num_threads=int(num_threads),
        t_1t_s=float(t_1t_s),
        t_nt_s=float(t_nt_s),
        speedup=speedup,
        min_thread_speedup=float(min_thread_speedup),
        base_threads=int(base_threads),
    )


def evaluate_auto_slab_gate(
    t_auto_s: float | None,
    t_none_s: float | None,
    *,
    max_auto_overhead: float = 1.35,
    rss_delta_auto_bytes: int = 0,
    rss_delta_none_bytes: int = 0,
    min_none_seconds: float = 0.0,
) -> AutoSlabGateResult:
    """Evaluate chunk_size='auto' vs monolithic overhead gate and RSS delta."""
    if t_auto_s is None or t_none_s is None or t_none_s <= 0.0:
        return AutoSlabGateResult(
            passed=True,
            status="skipped",
            t_auto_s=t_auto_s,
            t_none_s=t_none_s,
            overhead_ratio=None,
            max_auto_overhead=float(max_auto_overhead),
            rss_delta_auto_bytes=int(rss_delta_auto_bytes),
            rss_delta_none_bytes=int(rss_delta_none_bytes),
        )
    ratio = float(t_auto_s) / float(t_none_s)
    if min_none_seconds > 0.0 and float(t_none_s) < float(min_none_seconds):
        return AutoSlabGateResult(
            passed=True,
            status="pass (sub-20ms)",
            t_auto_s=float(t_auto_s),
            t_none_s=float(t_none_s),
            overhead_ratio=ratio,
            max_auto_overhead=float(max_auto_overhead),
            rss_delta_auto_bytes=int(rss_delta_auto_bytes),
            rss_delta_none_bytes=int(rss_delta_none_bytes),
        )
    passed = ratio <= float(max_auto_overhead)
    return AutoSlabGateResult(
        passed=passed,
        status="pass" if passed else "fail",
        t_auto_s=float(t_auto_s),
        t_none_s=float(t_none_s),
        overhead_ratio=ratio,
        max_auto_overhead=float(max_auto_overhead),
        rss_delta_auto_bytes=int(rss_delta_auto_bytes),
        rss_delta_none_bytes=int(rss_delta_none_bytes),
    )


def _current_rss_bytes() -> int:
    """Return current resident RSS in bytes via /proc/self/status on Linux, else ru_maxrss."""
    status_path = pathlib.Path("/proc/self/status")
    if status_path.is_file():
        try:
            for line in status_path.read_text(encoding="utf-8").splitlines():
                if line.startswith("VmRSS:"):
                    parts = line.split()
                    if len(parts) >= 2:
                        return int(parts[1]) * 1024
        except OSError:
            pass
    if resource is None:
        return 0
    raw = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    if sys.platform == "darwin":
        return raw
    return raw * 1024


def _time_call(
    fn: Callable[..., Any], *args: Any, reps: int = 1, **kwargs: Any
) -> tuple[Any, float, int]:
    """Execute fn `reps` times, returning (last_result, min_elapsed_seconds, max_rss_delta)."""
    best_dt = float("inf")
    max_rss = 0
    out: Any = None
    for _ in range(max(1, reps)):
        gc.collect()
        rss_before = _current_rss_bytes()
        t0 = time.perf_counter()
        out = fn(*args, **kwargs)
        dt = time.perf_counter() - t0
        rss_after = _current_rss_bytes()
        best_dt = min(best_dt, dt)
        max_rss = max(max_rss, max(0, rss_after - rss_before))
    return out, best_dt, max_rss


def _warmup_fullpos(eff_threads: int) -> None:
    """Pre-warm lazy submodule imports and Rayon thread pool once outside kernel timings."""
    import importlib

    import numpy as np

    import fullpos as fp
    import fullpos.physics as fpp
    from fullpos.grids import parse_grid

    for mod_name in (
        "fullpos.vertical",
        "fullpos.surface",
        "fullpos.regridder",
        "fullpos.spectral",
        "fullpos.mass_correction",
        "fullpos.ocean",
        "fullpos.ocean_cgrid",
        "fullpos.physics",
    ):
        importlib.import_module(mod_name)

    with fp.scoped_threads(eff_threads):
        w_p = np.full((2, 4, 2), 50000.0, dtype=np.float32)
        w_t = np.full((2, 4, 2), 270.0, dtype=np.float32)
        _ = fpp.diagnose_satur(w_p, w_t)
        _ = fp.nabla_gradient(np.zeros((4, 8), dtype=np.float32), grid=parse_grid("F2"))
        del w_p, w_t


def _format_live_line(
    idx: int, total: int, eff_threads: int, res: KernelBenchmarkResult
) -> str:
    """Format one concise single-line progress summary for stderr streaming."""
    ts = res.thread_scaling
    base_str = (
        f"{ts.t_1t_s:.4f}s" if math.isfinite(ts.t_1t_s) and ts.t_1t_s > 0.0 else "-"
    )
    nt_s = ts.t_nt_s if ts.t_nt_s is not None else (res.auto_slab.t_none_s or 0.0)
    sp_str = f"{ts.speedup:.2f}x" if ts.speedup is not None else ts.status
    auto_str = (
        f"{res.auto_slab.overhead_ratio:.2f}x"
        if res.auto_slab.overhead_ratio is not None
        else res.auto_slab.status
    )
    f_str = (
        f"{res.fortran_speed.ratio:.2f}x(F={res.fortran_speed.t_fortran_s:.3f}s)"
        if res.fortran_speed.ratio is not None
        and res.fortran_speed.t_fortran_s is not None
        else res.fortran_speed.status
    )
    rss_mb = res.auto_slab.rss_delta_auto_bytes / (1024.0 * 1024.0)
    overall = "PASS" if res.passed else "FAIL"
    return (
        f"[{idx:02d}/{total:02d}] {res.group}/{res.kernel} | "
        f"base({ts.base_threads}T)={base_str} NT({eff_threads}T)={nt_s:.4f}s ({sp_str}) | "
        f"auto/none={auto_str} | fortran={f_str} | "
        f"parity={res.parity.status}({res.parity.max_abs_err:.2e}) | "
        f"rss={rss_mb:+.1f}MiB | {overall}"
    )


def run_benchmark(
    *,
    mode: str,
    shape: tuple[int, int, int],
    dtype_str: str,
    kernels: tuple[str, ...],
    threads: int,
    single_thread: bool,
    openifs_src: pathlib.Path | None,
    no_fortran: bool,
    grib_path: pathlib.Path | None,
    max_fortran_ratio: float,
    min_thread_speedup: float,
    max_auto_overhead: float,
    parity_rtol: float | None,
    parity_atol: float | None,
    reps: int = 1,
    max_1t_seconds: float | None = None,
    json_out: pathlib.Path | None = None,
) -> BenchmarkSummary:
    """Execute the configured benchmark suite and evaluate all 4 regression gates."""
    nlev, nlat, nlon = shape
    if grib_path is not None:
        inputs = load_grib_inputs(grib_path, dtype_str)
        nlev, nlat, nlon = inputs["nlev"], inputs["nlat"], inputs["nlon"]
    else:
        inputs = build_synthetic_inputs(nlev, nlat, nlon, dtype_str)

    eff_rtol = (
        parity_rtol
        if parity_rtol is not None
        else (5e-4 if dtype_str == "float32" else 1e-11)
    )
    eff_atol = (
        parity_atol
        if parity_atol is not None
        else (1e-5 if dtype_str == "float32" else 1e-12)
    )
    eff_threads = 1 if single_thread else threads

    _warmup_fullpos(eff_threads)

    jsonl_path: pathlib.Path | None = None
    if json_out is not None:
        jsonl_path = json_out.with_suffix(".jsonl")
        jsonl_path.parent.mkdir(parents=True, exist_ok=True)
        jsonl_path.write_text("", encoding="utf-8")

    fortran_available = False
    libs: dict[str, CompiledFortranLib] = {}
    total_kernels = len(kernels)
    with tempfile.TemporaryDirectory(
        prefix="openifs_bench_", ignore_cleanup_errors=True
    ) as tmp_dir:
        if not no_fortran and openifs_src is not None:
            libs = compile_openifs_bench_libs(openifs_src, pathlib.Path(tmp_dir))
            fortran_available = bool(libs)

        results: list[KernelBenchmarkResult] = []
        for idx, kernel in enumerate(kernels, start=1):
            spec = KERNEL_BY_NAME[KERNEL_ALIASES.get(kernel, kernel)]
            extras = prepare_kernel_inputs(spec.name, inputs)

            out_none, t_none_nt, rss_none = _time_call(
                run_kernel_once,
                spec.name,
                inputs,
                extras=extras,
                reps=reps,
                num_threads=eff_threads,
                auto_slab=False,
            )
            out_auto, t_auto_nt, rss_auto = _time_call(
                run_kernel_once,
                spec.name,
                inputs,
                extras=extras,
                reps=reps,
                num_threads=eff_threads,
                auto_slab=True,
            )
            auto_parity = evaluate_parity_gate(
                out_auto,
                out_none,
                rtol=eff_rtol,
                atol=eff_atol,
                equal_nan=True,
                reference_kind="auto_vs_monolithic",
            )
            del out_auto
            gc.collect()

            t_base = float("nan")
            t_nt_for_gate: float | None = (
                t_none_nt if (not single_thread and threads > 1) else None
            )
            base_parity: ParityGateResult | None = None
            skip_base = (
                max_1t_seconds is not None
                and t_nt_for_gate is not None
                and t_nt_for_gate > max_1t_seconds
            )
            if not single_thread and threads > 1 and not skip_base:
                if max_1t_seconds is not None and t_none_nt > 0.5 and threads >= 8:
                    base_t = max(1, threads // 4)
                else:
                    base_t = 1
                out_base, t_base, _ = _time_call(
                    run_kernel_once,
                    spec.name,
                    inputs,
                    extras=extras,
                    reps=1,
                    num_threads=base_t,
                    auto_slab=False,
                )
                base_parity = evaluate_parity_gate(
                    out_base,
                    out_none,
                    rtol=eff_rtol,
                    atol=eff_atol,
                    equal_nan=True,
                    reference_kind=f"{base_t}t_vs_nt",
                )
                del out_base
                gc.collect()
            else:
                base_t = 1

            thread_scaling = evaluate_thread_scaling_gate(
                t_base if math.isfinite(t_base) else 0.0,
                t_nt_for_gate if not skip_base else None,
                num_threads=base_t if (single_thread or skip_base) else threads,
                min_thread_speedup=min_thread_speedup,
                n_outer=1,
                min_1t_seconds=0.02,
                base_threads=base_t,
            )

            f_parity: ParityGateResult | None = None
            fortran_speed = evaluate_fortran_speed_gate(
                t_none_nt,
                None,
                max_fortran_ratio=max_fortran_ratio,
            )
            if spec.fortran_shim is not None and spec.fortran_shim in libs:
                f_res = run_openifs_fortran_kernel(
                    spec.name, inputs, libs, num_threads=eff_threads, reps=reps
                )
                if f_res is not None:
                    f_out, t_fortran_s, f_threads = f_res
                    f_parity = evaluate_parity_gate(
                        out_none,
                        f_out,
                        rtol=eff_rtol,
                        atol=eff_atol,
                        equal_nan=True,
                        reference_kind="openifs_fortran",
                    )
                    del f_out
                    gc.collect()
                    rust_cmp_s = (
                        t_base
                        if (f_threads == base_t and math.isfinite(t_base))
                        else (t_none_nt if f_threads == eff_threads else float("nan"))
                    )
                    fortran_speed = evaluate_fortran_speed_gate(
                        rust_cmp_s,
                        t_fortran_s if math.isfinite(rust_cmp_s) else None,
                        max_fortran_ratio=max_fortran_ratio,
                    )

            parity = auto_parity
            if not auto_parity.passed:
                parity = auto_parity
            elif base_parity is not None and not base_parity.passed:
                parity = base_parity
            elif f_parity is not None:
                parity = f_parity

            auto_slab = evaluate_auto_slab_gate(
                t_auto_nt,
                t_none_nt,
                max_auto_overhead=max_auto_overhead,
                rss_delta_auto_bytes=rss_auto,
                rss_delta_none_bytes=rss_none,
                min_none_seconds=0.02,
            )

            del out_none, extras
            gc.collect()

            passed = (
                parity.passed
                and fortran_speed.passed
                and thread_scaling.passed
                and auto_slab.passed
            )
            res = KernelBenchmarkResult(
                kernel=spec.name,
                group=spec.group,
                shape=(nlev, nlat, nlon),
                dtype=dtype_str,
                parity=parity,
                fortran_speed=fortran_speed,
                thread_scaling=thread_scaling,
                auto_slab=auto_slab,
                passed=passed,
            )
            results.append(res)
            print(
                _format_live_line(idx, total_kernels, eff_threads, res),
                file=sys.stderr,
                flush=True,
            )
            if jsonl_path is not None:
                with jsonl_path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(asdict(res)) + "\n")
                    fh.flush()

    all_passed = all(r.passed for r in results)
    return BenchmarkSummary(
        mode=mode,
        shape=(nlev, nlat, nlon),
        dtype=dtype_str,
        threads=1 if single_thread else threads,
        fortran_available=fortran_available,
        results=tuple(results),
        all_passed=all_passed,
    )


def _parse_groups(raw: list[str] | None) -> tuple[str, ...]:
    if not raw:
        return KERNEL_GROUPS
    selected: list[str] = []
    for item in raw:
        for tok in item.split(","):
            name = tok.strip().lower()
            if not name:
                continue
            if name == "all":
                return KERNEL_GROUPS
            if name not in KERNEL_GROUPS:
                raise ValueError(
                    f"Unsupported group {name!r}; expected one of {KERNEL_GROUPS}"
                )
            if name not in selected:
                selected.append(name)
    return tuple(selected) if selected else KERNEL_GROUPS


def _parse_kernels(
    raw: list[str] | None, *, groups: tuple[str, ...] = KERNEL_GROUPS
) -> tuple[str, ...]:
    group_set = set(groups)
    if not raw:
        return tuple(spec.name for spec in KERNEL_REGISTRY if spec.group in group_set)
    selected: list[str] = []
    for item in raw:
        for tok in item.split(","):
            name = tok.strip()
            if not name:
                continue
            if name == "all":
                return tuple(
                    spec.name for spec in KERNEL_REGISTRY if spec.group in group_set
                )
            resolved = KERNEL_ALIASES.get(name, name)
            if resolved not in KERNEL_BY_NAME:
                raise ValueError(
                    f"Unsupported kernel {name!r}; expected one of {ALL_KERNELS}"
                )
            if resolved not in selected:
                selected.append(resolved)
    return tuple(selected)


def build_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser for the OpenIFS vs FullPos benchmark harness."""
    parser = argparse.ArgumentParser(description=__doc__)
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument(
        "--synthetic",
        action="store_true",
        help="Run synthetic F320 (137x640x1280, float32) benchmark (default).",
    )
    mode_group.add_argument(
        "--smoke",
        action="store_true",
        help="Run fast synthetic smoke benchmark (12x32x64, float32).",
    )
    mode_group.add_argument(
        "--grib",
        type=pathlib.Path,
        default=None,
        help="Read-only GRIB2 input path (decoded via gribx.GribIndex.from_bytes()).",
    )
    parser.add_argument(
        "--dtype",
        choices=("float32", "float64"),
        default="float32",
        help="Floating-point dtype for synthetic inputs (default: float32).",
    )
    parser.add_argument(
        "--openifs-src",
        type=pathlib.Path,
        default=None,
        help="Optional path to OpenIFS source tree for Fortran speed & parity comparison.",
    )
    parser.add_argument(
        "--no-fortran",
        action="store_true",
        help="Skip OpenIFS Fortran compilation and speed comparison.",
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=min(8, os.cpu_count() or 4),
        help="Rayon thread count for NT scaling measurement.",
    )
    parser.add_argument(
        "--single-thread",
        action="store_true",
        help="Run single-threaded only (skips 1T -> NT scaling gate).",
    )
    parser.add_argument(
        "--group",
        nargs="+",
        default=None,
        help=f"Kernel groups to run (default: all). Choices: all, {', '.join(KERNEL_GROUPS)}",
    )
    parser.add_argument(
        "--kernels",
        nargs="+",
        default=None,
        help=f"Subset of kernels to run (default: all). Choices: {', '.join(ALL_KERNELS)}",
    )
    parser.add_argument(
        "--reps",
        type=int,
        default=1,
        help="Number of timing repetitions per kernel configuration (default: 1).",
    )
    parser.add_argument(
        "--max-1t-seconds",
        type=float,
        default=None,
        help="Optional budget cap (seconds) for skipping heavy 1T calls during full sweeps.",
    )
    parser.add_argument(
        "--json-out",
        type=pathlib.Path,
        default=None,
        help="Optional output path for JSON summary.",
    )
    parser.add_argument(
        "--check-fortran-shims",
        action="store_true",
        help="Print JSON readiness and missing upstream file manifest for optional live Fortran shims, then exit.",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Exit non-zero if any regression gate fails.",
    )
    parser.add_argument("--max-fortran-ratio", type=float, default=1.25)
    parser.add_argument("--min-thread-speedup", type=float, default=1.5)
    parser.add_argument("--max-auto-overhead", type=float, default=1.35)
    parser.add_argument("--parity-rtol", type=float, default=None)
    parser.add_argument("--parity-atol", type=float, default=None)
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.check_fortran_shims:
        report = describe_openifs_shim_requirements(args.openifs_src)
        print(json.dumps(report, indent=2))
        if args.check and not all(entry["ready"] for entry in report.values()):
            return 1
        return 0
    groups = _parse_groups(args.group)
    kernels = _parse_kernels(args.kernels, groups=groups)

    if args.grib is not None:
        mode = "grib"
        shape = SMOKE_SHAPE
    elif args.smoke:
        mode = "smoke"
        shape = SMOKE_SHAPE
    else:
        mode = "synthetic"
        shape = DEFAULT_F320_SHAPE

    summary = run_benchmark(
        mode=mode,
        shape=shape,
        dtype_str=args.dtype,
        kernels=kernels,
        threads=max(1, int(args.threads)),
        single_thread=bool(args.single_thread),
        openifs_src=args.openifs_src,
        no_fortran=bool(args.no_fortran),
        grib_path=args.grib,
        max_fortran_ratio=float(args.max_fortran_ratio),
        min_thread_speedup=float(args.min_thread_speedup),
        max_auto_overhead=float(args.max_auto_overhead),
        parity_rtol=args.parity_rtol,
        parity_atol=args.parity_atol,
        reps=max(1, int(args.reps)),
        max_1t_seconds=args.max_1t_seconds,
        json_out=args.json_out,
    )

    print(summary.to_markdown())
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(
            json.dumps(summary.to_dict(), indent=2) + "\n", encoding="utf-8"
        )

    if args.check and not summary.all_passed:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
