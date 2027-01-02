#!/usr/bin/env python3
"""Opt-in extended spectral, streaming, adversarial, and release-diff verifier."""

from __future__ import annotations

import argparse
import json
import pathlib
import subprocess
import sys
import tempfile
import time
from typing import Any

sys.dont_write_bytecode = True

import numpy as np  # noqa: E402

import fullpos as fp  # noqa: E402
from fullpos import _fullpos_rs as rs  # noqa: E402
from fullpos.grids import GaussianGrid, parse_grid  # noqa: E402


def _zero_invalid_modes(arr: np.ndarray, trunc: int, *, is_wind: bool) -> np.ndarray:
    for m in range(trunc + 1):
        n_deg = trunc + 1 - m
        if m == 0:
            arr[..., 1 : 2 * n_deg : 2] = 0
            if is_wind:
                arr[..., 0:2] = 0
    return arr


def _hybrid_table(nlev: int) -> tuple[np.ndarray, np.ndarray]:
    eta = np.linspace(0.0, 1.0, nlev + 1, dtype=np.float64)
    ak = 22_000.0 * eta * (1.0 - eta) ** 1.35
    bk = eta**3.2
    ak[0] = ak[-1] = 0.0
    bk[0] = 0.0
    bk[-1] = 1.0
    return ak, bk


def _pl_for_grid(name: str) -> np.ndarray:
    grid = parse_grid(name)
    if not isinstance(grid, GaussianGrid):
        raise TypeError(
            f"Expected GaussianGrid for {name!r}, got {type(grid).__name__}"
        )
    if grid.pl is not None:
        return np.asarray(grid.pl, dtype=np.int64)
    return np.full(grid.nlat, grid.work_nlon, dtype=np.int64)


def _record(checks: list[dict[str, Any]], name: str, ok: bool, **metrics: Any) -> None:
    checks.append({"name": name, "passed": bool(ok), **metrics})


def _run_spectral_checks(
    checks: list[dict[str, Any]], *, high_res: bool, threads: int
) -> None:
    cases = (
        [("F480", 479), ("F480", 639), ("F480", 959), ("O480", 479), ("N320", 639)]
        if high_res
        else [("F64", 64), ("F64", 85), ("O64", 64)]
    )
    for grid_name, trunc in cases:
        pl = _pl_for_grid(grid_name)
        npts = int(pl.sum())
        nspec2 = (trunc + 1) * (trunc + 2)
        for dtype in (np.float64, np.float32):
            dt_tag = "f64" if dtype is np.float64 else "f32"
            rng = np.random.default_rng(100 + trunc)
            s = _zero_invalid_modes(
                rng.standard_normal((1, nspec2)).astype(dtype), trunc, is_wind=False
            )
            vo = _zero_invalid_modes(
                (1e-5 * rng.standard_normal((1, nspec2))).astype(dtype),
                trunc,
                is_wind=True,
            )
            dv = _zero_invalid_modes(
                (1e-5 * rng.standard_normal((1, nspec2))).astype(dtype),
                trunc,
                is_wind=True,
            )
            sf = np.empty((1, npts), dtype=dtype)
            uf = np.empty_like(sf)
            vf = np.empty_like(sf)
            sr = np.empty_like(sf)
            ur = np.empty_like(sf)
            vr = np.empty_like(sf)
            t0 = time.perf_counter()
            with fp.scoped_threads(threads):
                rs.inv_trans_scalar_wind_into(s, vo, dv, pl, trunc, sf, uf, vf)
                rs.synthesis_into(s, pl, trunc, sr)
                rs.vordiv_synthesis_into(vo, dv, pl, trunc, ur, vr)
            dt_s = time.perf_counter() - t0
            bit_eq = bool(
                np.array_equal(sf, sr)
                and np.array_equal(uf, ur)
                and np.array_equal(vf, vr)
            )
            _record(
                checks,
                f"spectral_fused_{grid_name}_T{trunc}_{dt_tag}",
                bit_eq,
                bit_eq=bit_eq,
                wall_s=round(dt_s, 4),
            )


def _run_streaming_checks(
    checks: list[dict[str, Any]], *, high_res: bool, threads: int
) -> None:
    nlev = 137 if high_res else 24
    nlat, nlon = (64, 128) if high_res else (16, 32)
    ncol = nlat * nlon
    ak, bk = _hybrid_table(nlev)
    rng = np.random.default_rng(1371)
    ps = (98_000.0 + 3_000.0 * rng.standard_normal(ncol)).astype(np.float64)
    u = rng.standard_normal((nlev, ncol)).astype(np.float64)
    v = rng.standard_normal((nlev, ncol)).astype(np.float64)
    q = np.clip(0.006 * rng.random((nlev, ncol)), 0.0, 0.03).astype(np.float64)
    t = (255.0 + 15.0 * rng.standard_normal((nlev, ncol))).astype(np.float64)

    with fp.scoped_threads(threads):
        acc = rs.StreamingBudgetAccumulator.hybrid(ak, bk, ps, input_itemsize=8)
        for k1 in range(nlev, 0, -8):
            k0 = max(0, k1 - 8)
            acc.update(
                k0,
                k1,
                np.ascontiguousarray(u[k0:k1].T),
                np.ascontiguousarray(v[k0:k1].T),
                np.ascontiguousarray(q[k0:k1].T),
                np.ascontiguousarray(t[k0:k1].T),
            )
        out = acc.finalize(consume=True)
    p_half = ak[:, None] + bk[:, None] * ps[None, :]
    dp = np.diff(p_half, axis=0)
    exact_dry = np.sum((1.0 - q) * dp, axis=0) / 9.80665
    rel_dry = float(np.max(np.abs(out["m_dry"] - exact_dry) / exact_dry))
    _record(
        checks,
        f"streaming_budget_L{nlev}_dry_mass",
        rel_dry < 1e-13,
        max_rel_err=rel_dry,
    )


def _dump_diff_snapshot(
    out_path: pathlib.Path, *, high_res: bool, threads: int
) -> None:
    rng = np.random.default_rng(2026)
    src_name, tgt_name = ("N320", "F480") if high_res else ("N16", "F16")
    g_src = parse_grid(src_name)
    if not isinstance(g_src, GaussianGrid):
        raise TypeError(
            f"Expected GaussianGrid for {src_name!r}, got {type(g_src).__name__}"
        )
    q_src = np.clip(
        0.008 + 0.005 * rng.standard_normal((int(g_src.nlat), int(g_src.work_nlon))),
        1e-6,
        0.03,
    )
    rg = fp.Regridder(src_name, tgt_name, method="bilinear")
    with fp.scoped_threads(threads):
        q_out = rg(q_src)
    nlev = 137 if high_res else 16
    ncol = 4096 if high_res else 256
    ak, bk = _hybrid_table(nlev)
    ps = (98_000.0 + 3_000.0 * rng.standard_normal(ncol)).astype(np.float64)
    u = rng.standard_normal((nlev, ncol)).astype(np.float64)
    v = rng.standard_normal((nlev, ncol)).astype(np.float64)
    q = np.clip(0.006 * rng.random((nlev, ncol)), 0.0, 0.03).astype(np.float64)
    t = (255.0 + 15.0 * rng.standard_normal((nlev, ncol))).astype(np.float64)
    with fp.scoped_threads(threads):
        acc = rs.StreamingBudgetAccumulator.hybrid(ak, bk, ps, input_itemsize=8)
        for k1 in range(nlev, 0, -8):
            k0 = max(0, k1 - 8)
            acc.update(
                k0,
                k1,
                np.ascontiguousarray(u[k0:k1].T),
                np.ascontiguousarray(v[k0:k1].T),
                np.ascontiguousarray(q[k0:k1].T),
                np.ascontiguousarray(t[k0:k1].T),
            )
        bud = acc.finalize(consume=True)
    np.savez(out_path, q_out=q_out, m_dry=bud["m_dry"], m_q=bud["m_q"])


def _run_diff_against_python(
    checks: list[dict[str, Any]],
    ref_python: str,
    *,
    high_res: bool,
    threads: int,
) -> None:
    script = pathlib.Path(__file__).resolve()
    with tempfile.TemporaryDirectory(prefix="fullpos_diff_") as td:
        cand_npz = pathlib.Path(td) / "cand.npz"
        ref_npz = pathlib.Path(td) / "ref.npz"
        _dump_diff_snapshot(cand_npz, high_res=high_res, threads=threads)
        cmd = [
            ref_python,
            "-B",
            str(script),
            "--snapshot-out",
            str(ref_npz),
            "--threads",
            str(threads),
        ]
        if high_res:
            cmd.append("--high-res")
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            _record(
                checks,
                "release_diff",
                False,
                error=proc.stderr.strip()[-300:],
            )
            return
        with np.load(cand_npz) as cand, np.load(ref_npz) as ref:
            for key in ("q_out", "m_dry", "m_q"):
                diff = np.abs(cand[key] - ref[key])
                max_abs = float(np.nanmax(diff))
                denom = float(np.linalg.norm(ref[key]))
                rel_l2 = float(np.linalg.norm(diff) / denom) if denom > 0 else max_abs
                _record(
                    checks,
                    f"release_diff_{key}",
                    rel_l2 <= 1e-11,
                    max_abs=max_abs,
                    rel_l2=rel_l2,
                    bit_eq=bool(np.array_equal(cand[key], ref[key], equal_nan=True)),
                )


def _format_markdown(checks: list[dict[str, Any]]) -> str:
    lines = [
        "| Check | Status | Details |",
        "| :--- | :--- | :--- |",
    ]
    for entry in checks:
        status = "PASS" if entry["passed"] else "FAIL"
        details = ", ".join(
            f"{k}={v:.3e}" if isinstance(v, float) else f"{k}={v}"
            for k, v in entry.items()
            if k not in ("name", "passed")
        )
        lines.append(f"| `{entry['name']}` | {status} | {details} |")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run opt-in extended spectral, streaming, and differential parity checks."
    )
    parser.add_argument(
        "--high-res",
        action="store_true",
        help="Run F480/O480/N320 and 137-level configurations.",
    )
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument(
        "--compare-python",
        type=str,
        default=None,
        help="Optional Python executable with a reference FullPos release installed.",
    )
    parser.add_argument("--json-out", type=pathlib.Path, default=None)
    parser.add_argument("--snapshot-out", type=pathlib.Path, default=None)
    args = parser.parse_args(argv)

    threads = max(1, int(args.threads))
    if args.snapshot_out is not None:
        _dump_diff_snapshot(args.snapshot_out, high_res=args.high_res, threads=threads)
        return 0

    checks: list[dict[str, Any]] = []
    _run_spectral_checks(checks, high_res=args.high_res, threads=threads)
    _run_streaming_checks(checks, high_res=args.high_res, threads=threads)
    if args.compare_python is not None:
        _run_diff_against_python(
            checks, args.compare_python, high_res=args.high_res, threads=threads
        )

    print(_format_markdown(checks))
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(checks, indent=2) + "\n", encoding="utf-8")
    return 0 if all(c["passed"] for c in checks) else 1


if __name__ == "__main__":
    raise SystemExit(main())
