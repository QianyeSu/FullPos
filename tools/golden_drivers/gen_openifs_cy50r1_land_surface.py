#!/usr/bin/env python3
"""Generate version-pinned official OpenIFS CY50R1 Golden Reference fixtures
for VSFLX, VLAMSK, SURFSEB_CTL, VSURF (LEAGS=.FALSE.), VEVAP, CANALB, and SPPGUST.

Compiles unmodified OpenIFS CY50R1 source routines together with
``openifs_cy50r1_land_surface_shim.F90`` inside a temporary build directory,
executes all diagnostic cases, and emits
``tests/fixtures/golden/openifs_cy50r1_land_surface_v1.json``.
"""

from __future__ import annotations

import argparse
import ctypes
import pathlib
import shutil
import subprocess
import sys
import tempfile
import urllib.request
from typing import Any

import numpy as np

sys.dont_write_bytecode = True

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
TOOLS_DIR = REPO_ROOT / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from golden_reference import (  # noqa: E402
    GOLDEN_SCHEMA_VERSION,
    write_golden_fixture,
)

OPENIFS_REPO = "https://github.com/Adehill/openifs"
OPENIFS_VERSION = "CY50R1"
OPENIFS_COMMIT = "19586bc5de41a2713a6f112bae071336b8792e0d"
RAW_BASE_URL = f"https://raw.githubusercontent.com/Adehill/openifs/{OPENIFS_COMMIT}"

DRIVER_DIR = pathlib.Path(__file__).resolve().parent
SHIM_PATH = DRIVER_DIR / "openifs_cy50r1_land_surface_shim.F90"
DEFAULT_OUT_DIR = REPO_ROOT / "tests" / "fixtures" / "golden"

UPSTREAM_PARKIND = "ifs-source/surf/offline/driver/parkind1.F90"

UPSTREAM_YOS_SRCS: tuple[str, ...] = (
    "ifs-source/ifsaux/module/yos_nampars1.F90",
    "ifs-source/surf/module/yos_dim.F90",
    "ifs-source/surf/module/yos_cst.F90",
    "ifs-source/surf/module/yos_thf.F90",
    "ifs-source/surf/module/yos_exc.F90",
    "ifs-source/surf/module/yos_excs.F90",
    "ifs-source/surf/module/yos_flake.F90",
    "ifs-source/surf/module/yos_soil.F90",
    "ifs-source/surf/module/yos_veg.F90",
    "ifs-source/surf/module/yos_urb.F90",
    "ifs-source/surf/module/yos_ags.F90",
    "ifs-source/surf/module/yos_agf.F90",
    "ifs-source/surf/module/yos_bvoc.F90",
    "ifs-source/ifsaux/module/yomsurf_ssdp_mod.F90",
)

UPSTREAM_SURF_SRCS: tuple[str, ...] = (
    "ifs-source/surf/module/cptave_mod.F90",
    "ifs-source/surf/module/srfrootfr_mod.F90",
    "ifs-source/surf/module/suscst_mod.F90",
    "ifs-source/surf/module/susthf_mod.F90",
    "ifs-source/surf/module/sussoil_mod.F90",
    "ifs-source/surf/module/susveg_mod.F90",
    "ifs-source/surf/module/suvexc_mod.F90",
    "ifs-source/surf/module/suvexcs_mod.F90",
    "ifs-source/surf/module/susflake_mod.F90",
    "ifs-source/surf/module/susurb_mod.F90",
    "ifs-source/surf/offline/driver/rdnml_params.F90",
    "ifs-source/surf/module/sussurf_params.F90",
    "ifs-source/surf/module/susdp_dflt_ctl_mod.F90",
    "ifs-source/surf/module/susdp_deriv_ctl_mod.F90",
    "ifs-source/surf/module/vsflx_mod.F90",
    "ifs-source/surf/module/vlamsk_mod.F90",
    "ifs-source/surf/module/surfseb_ctl_mod.F90",
    "ifs-source/surf/module/vsurf_mod.F90",
    "ifs-source/surf/module/vevap_mod.F90",
    "ifs-source/surf/module/canalb_mod.F90",
    "ifs-source/surf/module/sppgust_mod.F90",
)

UPSTREAM_HEADERS: tuple[str, ...] = (
    "ifs-source/surf/function/fcsttre.h",
    "ifs-source/surf/function/fcsurf.h",
    "ifs-source/surf/function/fcsvdfs.h",
    "ifs-source/surf/offline/namelist/namparsnow.h",
    "ifs-source/surf/offline/namelist/namparsoil.h",
    "ifs-source/surf/offline/namelist/namparveg.h",
    "ifs-source/surf/offline/namelist/namparags.h",
    "ifs-source/surf/offline/namelist/namparflake.h",
    "ifs-source/surf/offline/namelist/namparexc.h",
    "ifs-source/surf/offline/namelist/namparurb.h",
)

ALL_UPSTREAM_PATHS: tuple[str, ...] = (
    (UPSTREAM_PARKIND,) + UPSTREAM_YOS_SRCS + UPSTREAM_SURF_SRCS + UPSTREAM_HEADERS
)


def _resolve_upstream(root: pathlib.Path, rel: str) -> pathlib.Path:
    nested = root / rel
    if nested.is_file():
        return nested
    flat = root / pathlib.Path(rel).name
    if flat.is_file():
        return flat
    return nested


def fetch_upstream_tree(dest_root: pathlib.Path) -> None:
    """Download pinned CY50R1 upstream files directly without proxy."""
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    for rel in ALL_UPSTREAM_PATHS:
        target = dest_root / rel
        if target.is_file() and target.stat().st_size > 0:
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        url = f"{RAW_BASE_URL}/{rel}"
        last_err: Exception | None = None
        for _ in range(3):
            try:
                with opener.open(url, timeout=30) as resp:
                    target.write_bytes(resp.read())
                last_err = None
                break
            except Exception as err:
                last_err = err
        if last_err is not None:
            raise last_err


def _compile_unit(
    fc: str,
    src: pathlib.Path,
    obj: pathlib.Path,
    *,
    include_dirs: list[pathlib.Path],
    mod_dir: pathlib.Path,
) -> None:
    cmd: list[str] = [
        fc,
        "-O2",
        "-fPIC",
        "-ffree-form",
        "-ffree-line-length-none",
        f"-J{mod_dir}",
        f"-I{mod_dir}",
    ]
    for inc in include_dirs:
        cmd.append(f"-I{inc}")
    cmd.extend(["-c", str(src), "-o", str(obj)])
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(
            f"Compilation failed for {src.name}:\nCMD: {' '.join(cmd)}\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )


def _compile_shared(
    openifs_root: pathlib.Path,
    build_dir: pathlib.Path,
    *,
    fc: str,
) -> pathlib.Path:
    for rel in ALL_UPSTREAM_PATHS:
        p = _resolve_upstream(openifs_root, rel)
        if not p.is_file():
            raise FileNotFoundError(f"Missing pinned CY50R1 upstream file: {p}")

    shim_text = SHIM_PATH.read_text(encoding="utf-8")
    early_part, rest = shim_text.split(
        "! === SPLIT_CY50R1_LS_MID_STUBS ===", maxsplit=1
    )
    mid_part, wrap_part = rest.split("! === SPLIT_CY50R1_LS_WRAPPERS ===", maxsplit=1)

    build_dir.mkdir(parents=True, exist_ok=True)
    early_src = build_dir / "cy50r1_ls_early_stubs.F90"
    mid_src = build_dir / "cy50r1_ls_mid_stubs.F90"
    wrap_src = build_dir / "cy50r1_ls_wrappers.F90"
    early_src.write_text(early_part, encoding="utf-8")
    mid_src.write_text(mid_part, encoding="utf-8")
    wrap_src.write_text(wrap_part, encoding="utf-8")

    inc_dirs = list(
        {_resolve_upstream(openifs_root, h).parent.resolve() for h in UPSTREAM_HEADERS}
    )
    mod_dir = build_dir / "mod"
    mod_dir.mkdir(parents=True, exist_ok=True)

    ordered_srcs: list[pathlib.Path] = [
        _resolve_upstream(openifs_root, UPSTREAM_PARKIND),
        early_src,
    ]
    ordered_srcs.extend(_resolve_upstream(openifs_root, r) for r in UPSTREAM_YOS_SRCS)
    ordered_srcs.append(mid_src)
    ordered_srcs.extend(_resolve_upstream(openifs_root, r) for r in UPSTREAM_SURF_SRCS)
    ordered_srcs.append(wrap_src)

    objs: list[pathlib.Path] = []
    for idx, src in enumerate(ordered_srcs):
        obj = build_dir / f"{idx:02d}_{src.stem}.o"
        _compile_unit(fc, src, obj, include_dirs=inc_dirs, mod_dir=mod_dir)
        objs.append(obj)

    so_path = build_dir / "libcy50r1_land_surface.so"
    link_cmd = [fc, "-shared", "-fPIC", "-o", str(so_path), *[str(o) for o in objs]]
    proc = subprocess.run(link_cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(
            f"Shared library link failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    return so_path


def _p_d(arr: np.ndarray) -> ctypes.c_void_p:
    assert arr.dtype == np.float64 and arr.flags.c_contiguous
    return arr.ctypes.data_as(ctypes.c_void_p)


def _p_i(arr: np.ndarray) -> ctypes.c_void_p:
    assert arr.dtype == np.int32 and arr.flags.c_contiguous
    return arr.ctypes.data_as(ctypes.c_void_p)


def _bind_library(so_path: pathlib.Path) -> ctypes.CDLL:
    lib = ctypes.CDLL(str(so_path))
    vp = ctypes.c_void_p
    ci = ctypes.c_int
    cd = ctypes.c_double

    lib.cy50r1_ls_vsflx.argtypes = [ci, cd, cd, *([vp] * 18)]
    lib.cy50r1_ls_vsflx.restype = None

    lib.cy50r1_ls_vlamsk.argtypes = [ci, ci, cd, ci, ci, ci, *([vp] * 10)]
    lib.cy50r1_ls_vlamsk.restype = None

    lib.cy50r1_ls_surfseb.argtypes = [ci, ci, ci, ci, *([vp] * 32)]
    lib.cy50r1_ls_surfseb.restype = None

    lib.cy50r1_ls_vsurf.argtypes = [ci, ci, ci, ci, ci, ci, *([vp] * 25)]
    lib.cy50r1_ls_vsurf.restype = None

    lib.cy50r1_ls_vevap.argtypes = [ci, ci, cd, *([vp] * 20)]
    lib.cy50r1_ls_vevap.restype = None

    lib.cy50r1_ls_canalb.argtypes = [ci, vp, vp]
    lib.cy50r1_ls_canalb.restype = None

    lib.cy50r1_ls_sppgust.argtypes = [ci, *([vp] * 6)]
    lib.cy50r1_ls_sppgust.restype = None

    return lib


def _to_list(arr: np.ndarray) -> Any:
    return arr.tolist()


def _build_vsflx_case(lib: ctypes.CDLL) -> dict[str, Any]:
    ncol = 4
    dt = 900.0
    rvdifts = 1.5
    u = np.array([6.5, -4.0, 12.2, 0.8], dtype=np.float64)
    v = np.array([-3.1, 7.2, 1.5, -0.5], dtype=np.float64)
    t = np.array([292.0, 278.5, 301.2, 260.4], dtype=np.float64)
    q = np.array([0.011, 0.0045, 0.017, 0.0012], dtype=np.float64)
    ps = np.array([101325.0, 98500.0, 100200.0, 85000.0], dtype=np.float64)
    cptgz_lev = np.array([293500.0, 280000.0, 302800.0, 262000.0], dtype=np.float64)
    cpts = np.array([295100.0, 279000.0, 305500.0, 261000.0], dtype=np.float64)
    qs = np.array([0.014, 0.0052, 0.022, 0.0014], dtype=np.float64)
    cfm = np.array([0.016, 0.011, 0.022, 0.008], dtype=np.float64)
    cfh = np.array([0.013, 0.009, 0.019, 0.007], dtype=np.float64)
    cfq = np.array([0.012, 0.0085, 0.017, 0.006], dtype=np.float64)
    cair = np.array([0.88, 1.0, 0.72, 0.95], dtype=np.float64)
    csat = np.array([0.85, 1.0, 0.68, 0.92], dtype=np.float64)
    u_curr = np.array([0.4, -0.25, 0.0, 0.1], dtype=np.float64)
    v_curr = np.array([-0.2, 0.3, 0.0, -0.05], dtype=np.float64)

    kmfl = np.empty(ncol, dtype=np.float64)
    khfl = np.empty(ncol, dtype=np.float64)
    kqfl = np.empty(ncol, dtype=np.float64)
    lib.cy50r1_ls_vsflx(
        ncol,
        dt,
        rvdifts,
        _p_d(u),
        _p_d(v),
        _p_d(t),
        _p_d(q),
        _p_d(ps),
        _p_d(cptgz_lev),
        _p_d(cpts),
        _p_d(qs),
        _p_d(cfm),
        _p_d(cfh),
        _p_d(cfq),
        _p_d(cair),
        _p_d(csat),
        _p_d(u_curr),
        _p_d(v_curr),
        _p_d(kmfl),
        _p_d(khfl),
        _p_d(kqfl),
    )
    return {
        "ncol": ncol,
        "dt": dt,
        "rvdifts": rvdifts,
        "u": _to_list(u),
        "v": _to_list(v),
        "t": _to_list(t),
        "q": _to_list(q),
        "ps": _to_list(ps),
        "cptgz_lev": _to_list(cptgz_lev),
        "cpts": _to_list(cpts),
        "qs": _to_list(qs),
        "cfm": _to_list(cfm),
        "cfh": _to_list(cfh),
        "cfq": _to_list(cfq),
        "cair": _to_list(cair),
        "csat": _to_list(csat),
        "u_curr": _to_list(u_curr),
        "v_curr": _to_list(v_curr),
        "golden": {
            "kmfl": _to_list(kmfl),
            "khfl": _to_list(khfl),
            "kqfl": _to_list(kqfl),
        },
    }


def _build_vlamsk_case(lib: ctypes.CDLL) -> dict[str, Any]:
    ntiles = 10
    ncol = 4
    dt = 900.0
    tskm1m = np.array(
        [
            [290.0, 274.0, 271.5, 280.0],
            [270.0, 271.0, 260.0, 268.0],
            [286.0, 276.0, 270.5, 275.0],
            [284.0, 278.0, 272.0, 274.0],
            [271.0, 273.5, 265.0, 266.0],
            [285.0, 277.0, 271.0, 275.0],
            [270.0, 274.0, 264.0, 267.0],
            [288.0, 281.0, 269.0, 278.0],
            [289.0, 279.0, 271.0, 282.0],
            [291.0, 283.0, 273.0, 284.0],
        ],
        dtype=np.float64,
    )
    tsrf = np.array(
        [
            [289.5, 274.0, 271.5, 280.0],
            [271.0, 270.0, 262.0, 269.0],
            [288.0, 275.0, 271.5, 273.5],
            [286.0, 275.0, 272.2, 273.0],
            [272.0, 273.0, 267.0, 268.0],
            [287.0, 274.0, 272.0, 273.5],
            [271.5, 272.0, 266.0, 265.0],
            [290.0, 273.5, 270.0, 273.0],
            [288.5, 279.5, 271.5, 281.0],
            [290.0, 282.0, 274.0, 283.0],
        ],
        dtype=np.float64,
    )
    snm_top = np.array([15.0, 45.0, 8.0, 9500.0], dtype=np.float64)
    rsn_top = np.array([150.0, 240.0, 120.0, 350.0], dtype=np.float64)
    wsa_top = np.array([0.28, 0.34, 0.18, 0.42], dtype=np.float64)
    ldsice = np.array([0, 0, 1, 0], dtype=np.int32)
    ktvl = np.array([2, 7, 1, 16], dtype=np.int32)
    ktvh = np.array([3, 6, 1, 19], dtype=np.int32)
    ksoty = np.array([2, 4, 1, 5], dtype=np.int32)

    golden: dict[str, Any] = {}
    for label, lsicoup, leskti5, leskti8 in (
        ("modern", 1, 1, 1),
        ("legacy", 0, 0, 0),
    ):
        lamsk = np.empty((ntiles, ncol), dtype=np.float64)
        lib.cy50r1_ls_vlamsk(
            ncol,
            ntiles,
            dt,
            lsicoup,
            leskti5,
            leskti8,
            _p_i(ldsice),
            _p_i(ktvl),
            _p_i(ktvh),
            _p_i(ksoty),
            _p_d(tskm1m),
            _p_d(tsrf),
            _p_d(snm_top),
            _p_d(rsn_top),
            _p_d(wsa_top),
            _p_d(lamsk),
        )
        golden[label] = {
            "lsicoup": bool(lsicoup),
            "leskti5": bool(leskti5),
            "leskti8": bool(leskti8),
            "lamsk": _to_list(lamsk),
        }

    return {
        "ntiles": ntiles,
        "ncol": ncol,
        "dt": dt,
        "tskm1m": _to_list(tskm1m),
        "tsrf": _to_list(tsrf),
        "snm_top": _to_list(snm_top),
        "rsn_top": _to_list(rsn_top),
        "wsa_top": _to_list(wsa_top),
        "ldsice": [bool(x) for x in ldsice.tolist()],
        "ktvl": ktvl.tolist(),
        "ktvh": ktvh.tolist(),
        "ksoty": ksoty.tolist(),
        "golden": golden,
    }


def _build_surfseb_case(lib: ctypes.CDLL) -> dict[str, Any]:
    ntiles = 10
    ncol = 3
    rcpd = 1004.7088578330674
    tskm1m = np.full((ntiles, ncol), 286.0, dtype=np.float64)
    tskm1m += (
        np.linspace(-3.0, 5.0, ntiles)[:, None] + np.array([0.0, -6.0, 4.0])[None, :]
    )
    sskm1m = rcpd * tskm1m
    qskm1m = np.full((ntiles, ncol), 0.010, dtype=np.float64)
    dqsdt = np.full((ntiles, ncol), 6.5e-4, dtype=np.float64)
    rhochu = np.full((ntiles, ncol), 0.024, dtype=np.float64)
    rhocqu = np.full((ntiles, ncol), 0.021, dtype=np.float64)
    alphal = np.full((ntiles, ncol), 0.92, dtype=np.float64)
    alphas = np.full((ntiles, ncol), 0.85, dtype=np.float64)
    ssrfl = np.linspace(120.0, 480.0, ntiles * ncol, dtype=np.float64).reshape(
        ntiles, ncol
    )
    frti = np.zeros((ntiles, ncol), dtype=np.float64)
    frti[:, 0] = np.array([0.0, 0.0, 0.05, 0.45, 0.0, 0.25, 0.0, 0.15, 0.0, 0.10])
    frti[:, 1] = np.array([0.0, 0.0, 0.0, 0.0, 0.4, 0.0, 0.4, 0.0, 0.2, 0.0])
    frti[:, 2] = np.array([0.8, 0.2, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    tsrf = tskm1m - 1.5
    lamsk = np.array([1e8, 58.0, 20.0, 12.0, 7.0, 18.0, 20.0, 15.0, 1e8, 35.0])[:, None]
    lamsk = np.broadcast_to(lamsk, (ntiles, ncol)).copy()

    slrfl = np.array([-82.0, -55.0, -95.0], dtype=np.float64)
    tskrad = np.array([287.0, 273.0, 289.0], dtype=np.float64)
    emis = np.array([0.98, 0.99, 0.97], dtype=np.float64)
    asl = np.array([0.018, 0.015, 0.022], dtype=np.float64)
    bsl = np.array([285000.0, 272000.0, 291000.0], dtype=np.float64)
    aql = np.array([0.012, 0.010, 0.014], dtype=np.float64)
    bql = np.array([0.0085, 0.0055, 0.0110], dtype=np.float64)
    hlice = np.array([0.0, 0.08, 0.0], dtype=np.float64)
    ktvl = np.array([2, 7, 1], dtype=np.int32)
    ktvh = np.array([3, 6, 1], dtype=np.int32)

    golden: dict[str, Any] = {}
    for label, lelwdd, lelwtl in (("rad_false", 0, 0), ("rad_true", 1, 1)):
        js = np.empty((ntiles, ncol), dtype=np.float64)
        jq = np.empty((ntiles, ncol), dtype=np.float64)
        ssk = np.empty((ntiles, ncol), dtype=np.float64)
        tsk = np.empty((ntiles, ncol), dtype=np.float64)
        ssh = np.empty((ntiles, ncol), dtype=np.float64)
        slh = np.empty((ntiles, ncol), dtype=np.float64)
        str_out = np.empty((ntiles, ncol), dtype=np.float64)
        g0 = np.empty((ntiles, ncol), dtype=np.float64)
        sl = np.empty(ncol, dtype=np.float64)
        ql = np.empty(ncol, dtype=np.float64)

        lib.cy50r1_ls_surfseb(
            ncol,
            ntiles,
            lelwdd,
            lelwtl,
            _p_i(ktvl),
            _p_i(ktvh),
            _p_d(sskm1m),
            _p_d(tskm1m),
            _p_d(qskm1m),
            _p_d(dqsdt),
            _p_d(rhochu),
            _p_d(rhocqu),
            _p_d(alphal),
            _p_d(alphas),
            _p_d(ssrfl),
            _p_d(frti),
            _p_d(tsrf),
            _p_d(lamsk),
            _p_d(slrfl),
            _p_d(tskrad),
            _p_d(emis),
            _p_d(asl),
            _p_d(bsl),
            _p_d(aql),
            _p_d(bql),
            _p_d(hlice),
            _p_d(js),
            _p_d(jq),
            _p_d(ssk),
            _p_d(tsk),
            _p_d(ssh),
            _p_d(slh),
            _p_d(str_out),
            _p_d(g0),
            _p_d(sl),
            _p_d(ql),
        )
        golden[label] = {
            "lelwdd": bool(lelwdd),
            "lelwtl": bool(lelwtl),
            "js": _to_list(js),
            "jq": _to_list(jq),
            "ssk": _to_list(ssk),
            "tsk": _to_list(tsk),
            "ssh": _to_list(ssh),
            "slh": _to_list(slh),
            "str": _to_list(str_out),
            "g0": _to_list(g0),
            "sl": _to_list(sl),
            "ql": _to_list(ql),
        }

    return {
        "ntiles": ntiles,
        "ncol": ncol,
        "sskm1m": _to_list(sskm1m),
        "tskm1m": _to_list(tskm1m),
        "qskm1m": _to_list(qskm1m),
        "dqsdt": _to_list(dqsdt),
        "rhochu": _to_list(rhochu),
        "rhocqu": _to_list(rhocqu),
        "alphal": _to_list(alphal),
        "alphas": _to_list(alphas),
        "ssrfl": _to_list(ssrfl),
        "frti": _to_list(frti),
        "tsrf": _to_list(tsrf),
        "lamsk": _to_list(lamsk),
        "slrfl": _to_list(slrfl),
        "tskrad": _to_list(tskrad),
        "emis": _to_list(emis),
        "asl": _to_list(asl),
        "bsl": _to_list(bsl),
        "aql": _to_list(aql),
        "bql": _to_list(bql),
        "hlice": _to_list(hlice),
        "golden": golden,
    }


def _build_vsurf_case(lib: ctypes.CDLL) -> dict[str, Any]:
    klevs = 4
    ncol = 4
    wsa_m1m = np.array(
        [
            [0.26, 0.14, 0.35, 0.22],
            [0.28, 0.18, 0.36, 0.24],
            [0.30, 0.21, 0.38, 0.26],
            [0.32, 0.25, 0.40, 0.28],
        ],
        dtype=np.float64,
    )
    tsa_m1m = np.array(
        [
            [291.0, 273.5, 270.0, 285.0],
            [290.0, 274.5, 272.0, 284.0],
            [288.0, 275.0, 273.0, 283.0],
            [286.0, 276.0, 274.0, 282.0],
        ],
        dtype=np.float64,
    )
    t_lev = np.array([290.5, 278.0, 274.0, 286.0], dtype=np.float64)
    q_lev = np.array([0.0095, 0.0040, 0.0030, 0.0080], dtype=np.float64)
    p_surf = np.array([101200.0, 96000.0, 99000.0, 100500.0], dtype=np.float64)
    tsk_m1m = np.array([293.0, 280.0, 275.5, 288.0], dtype=np.float64)
    srfd = np.array([480.0, 180.0, 0.0, 320.0], dtype=np.float64)
    raq = np.array([32.0, 48.0, 60.0, 38.0], dtype=np.float64)
    plail = np.array([2.4, 1.1, 0.0, 1.8], dtype=np.float64)
    plaih = np.array([3.6, 2.0, 1.5, 0.0], dtype=np.float64)
    frti_7 = np.array([0.05, 0.20, 0.50, 0.0], dtype=np.float64)
    frti_8 = np.array([0.20, 0.35, 0.10, 0.15], dtype=np.float64)
    frti_9 = np.array([0.0, 0.10, 0.0, 0.05], dtype=np.float64)
    ktvl = np.array([2, 7, 1, 13], dtype=np.int32)
    ktvh = np.array([3, 6, 19, 1], dtype=np.int32)
    ksoty = np.array([2, 4, 3, 1], dtype=np.int32)

    qs = np.empty(ncol, dtype=np.float64)
    dqs_dt = np.empty(ncol, dtype=np.float64)
    qsam = np.empty(ncol, dtype=np.float64)
    cpts = np.empty(ncol, dtype=np.float64)

    golden: dict[str, Any] = {}
    # First run tile 4 to obtain computed Jarvis-Stewart resistances, then run tiles 6, 7, 8, 10, 1.
    saved_res: dict[str, np.ndarray] = {}
    specs = (
        ("tile4_levgen", 4, 0, 1, 1),
        ("tile6_levgen", 6, 0, 1, 1),
        ("tile7_nolevgen", 7, 0, 0, 0),
        ("tile8_levgen", 8, 0, 1, 1),
        ("tile10_urban", 10, 0, 1, 1),
        ("tile1_saline", 1, 1, 1, 1),
    )
    for label, tile, leocsa, levgen, leurban in specs:
        if tile == 4:
            wetb = np.zeros(ncol, dtype=np.float64)
            wetl = np.zeros(ncol, dtype=np.float64)
            wetlu = np.zeros(ncol, dtype=np.float64)
            weth = np.zeros(ncol, dtype=np.float64)
            weths = np.zeros(ncol, dtype=np.float64)
        else:
            wetb = saved_res["wetb"].copy()
            wetl = saved_res["wetl"].copy()
            wetlu = saved_res["wetlu"].copy()
            weth = saved_res["weth"].copy()
            weths = saved_res["weths"].copy()

        lib.cy50r1_ls_vsurf(
            ncol,
            klevs,
            tile,
            leocsa,
            levgen,
            leurban,
            _p_i(ktvl),
            _p_i(ktvh),
            _p_i(ksoty),
            _p_d(wsa_m1m),
            _p_d(tsa_m1m),
            _p_d(t_lev),
            _p_d(q_lev),
            _p_d(p_surf),
            _p_d(tsk_m1m),
            _p_d(srfd),
            _p_d(raq),
            _p_d(plail),
            _p_d(plaih),
            _p_d(frti_7),
            _p_d(frti_8),
            _p_d(frti_9),
            _p_d(qs),
            _p_d(dqs_dt),
            _p_d(qsam),
            _p_d(cpts),
            _p_d(wetb),
            _p_d(wetl),
            _p_d(wetlu),
            _p_d(weth),
            _p_d(weths),
        )
        if tile == 4:
            saved_res = {
                "wetb": wetb.copy(),
                "wetl": wetl.copy(),
                "wetlu": wetlu.copy(),
                "weth": weth.copy(),
                "weths": weths.copy(),
            }
        golden[label] = {
            "tile": tile,
            "leocsa": bool(leocsa),
            "levgen": bool(levgen),
            "leurban": bool(leurban),
            "qs": _to_list(qs),
            "dqs_dt": _to_list(dqs_dt),
            "qsam": _to_list(qsam),
            "cpts": _to_list(cpts),
            "wetb": _to_list(wetb),
            "wetl": _to_list(wetl),
            "wetlu": _to_list(wetlu),
            "weth": _to_list(weth),
            "weths": _to_list(weths),
        }

    return {
        "klevs": klevs,
        "ncol": ncol,
        "wsa_m1m": _to_list(wsa_m1m),
        "tsa_m1m": _to_list(tsa_m1m),
        "t_lev": _to_list(t_lev),
        "q_lev": _to_list(q_lev),
        "p_surf": _to_list(p_surf),
        "tsk_m1m": _to_list(tsk_m1m),
        "srfd": _to_list(srfd),
        "raq": _to_list(raq),
        "plail": _to_list(plail),
        "plaih": _to_list(plaih),
        "frti_7": _to_list(frti_7),
        "frti_8": _to_list(frti_8),
        "frti_9": _to_list(frti_9),
        "ktvl": ktvl.tolist(),
        "ktvh": ktvh.tolist(),
        "ksoty": ksoty.tolist(),
        "seed_resistances": {k: _to_list(v) for k, v in saved_res.items()},
        "golden": golden,
    }


def _build_vevap_case(lib: ctypes.CDLL) -> dict[str, Any]:
    ncol = 4
    dt = 900.0
    wlmx = np.array([1.2e-4, 5.0e-4, 2.0e-3, 1.0e-5], dtype=np.float64)
    t_lev = np.array([290.0, 279.0, 271.0, 298.0], dtype=np.float64)
    q_lev = np.array([0.0085, 0.0045, 0.0038, 0.012], dtype=np.float64)
    p_surf = np.array([101000.0, 98500.0, 99500.0, 100500.0], dtype=np.float64)
    tsk_m1m = np.array([292.0, 281.0, 270.0, 302.0], dtype=np.float64)
    tsa_m1m = np.array([290.0, 278.0, 272.0, 297.0], dtype=np.float64)
    qs = np.array([0.0135, 0.0068, 0.0032, 0.024], dtype=np.float64)
    cfq = np.array([0.022, 0.015, 0.018, 0.025], dtype=np.float64)
    wetb = np.array([110.0, 85.0, 240.0, 150.0], dtype=np.float64)
    wetl = np.array([95.0, 120.0, 300.0, 80.0], dtype=np.float64)
    wetlu = np.array([65.0, 75.0, 180.0, 55.0], dtype=np.float64)
    weth = np.array([140.0, 160.0, 350.0, 110.0], dtype=np.float64)
    weths = np.array([180.0, 200.0, 0.5, 140.0], dtype=np.float64)

    golden: dict[str, Any] = {}
    for tile in (3, 4, 6, 7, 8, 10):
        cpts = np.empty(ncol, dtype=np.float64)
        csat = np.empty(ncol, dtype=np.float64)
        cair = np.empty(ncol, dtype=np.float64)
        cptsu = np.empty(ncol, dtype=np.float64)
        csatu = np.empty(ncol, dtype=np.float64)
        cairu = np.empty(ncol, dtype=np.float64)
        csnw = np.empty(ncol, dtype=np.float64)
        lib.cy50r1_ls_vevap(
            ncol,
            tile,
            dt,
            _p_d(wlmx),
            _p_d(t_lev),
            _p_d(q_lev),
            _p_d(p_surf),
            _p_d(tsk_m1m),
            _p_d(tsa_m1m),
            _p_d(qs),
            _p_d(cfq),
            _p_d(wetb),
            _p_d(wetl),
            _p_d(wetlu),
            _p_d(weth),
            _p_d(weths),
            _p_d(cpts),
            _p_d(csat),
            _p_d(cair),
            _p_d(cptsu),
            _p_d(csatu),
            _p_d(cairu),
            _p_d(csnw),
        )
        golden[f"tile_{tile}"] = {
            "tile": tile,
            "cpts": _to_list(cpts),
            "csat": _to_list(csat),
            "cair": _to_list(cair),
            "cptsu": _to_list(cptsu),
            "csatu": _to_list(csatu),
            "cairu": _to_list(cairu),
            "csnw": _to_list(csnw),
        }

    return {
        "ncol": ncol,
        "dt": dt,
        "wlmx": _to_list(wlmx),
        "t_lev": _to_list(t_lev),
        "q_lev": _to_list(q_lev),
        "p_surf": _to_list(p_surf),
        "tsk_m1m": _to_list(tsk_m1m),
        "tsa_m1m": _to_list(tsa_m1m),
        "qs": _to_list(qs),
        "cfq": _to_list(cfq),
        "wetb": _to_list(wetb),
        "wetl": _to_list(wetl),
        "wetlu": _to_list(wetlu),
        "weth": _to_list(weth),
        "weths": _to_list(weths),
        "golden": golden,
    }


def _build_canalb_case(lib: ctypes.CDLL) -> dict[str, Any]:
    mu0 = np.array([0.0, 0.02, 0.15, 0.45, 0.80, 1.0], dtype=np.float64)
    out = np.empty(mu0.size, dtype=np.float64)
    lib.cy50r1_ls_canalb(mu0.size, _p_d(mu0), _p_d(out))
    return {
        "mu0": _to_list(mu0),
        "golden": {"canalb": _to_list(out)},
    }


def _build_sppgust_case(lib: ctypes.CDLL) -> dict[str, Any]:
    z0m = np.array([0.05, 0.02, 0.10, 0.03, 0.08], dtype=np.float64)
    buom = np.array([-0.005, 0.0, 0.001, 0.006, 0.02], dtype=np.float64)
    ustar = np.array([0.42, 0.30, 0.35, 0.25, 0.18], dtype=np.float64)
    u10m = np.array([7.0, 4.5, -5.0, 3.2, -1.5], dtype=np.float64)
    v10m = np.array([-2.5, 3.0, 4.0, -4.1, 2.2], dtype=np.float64)
    gust = np.empty(z0m.size, dtype=np.float64)
    lib.cy50r1_ls_sppgust(
        z0m.size,
        _p_d(z0m),
        _p_d(buom),
        _p_d(ustar),
        _p_d(u10m),
        _p_d(v10m),
        _p_d(gust),
    )
    return {
        "z0m": _to_list(z0m),
        "buom": _to_list(buom),
        "ustar": _to_list(ustar),
        "u10m": _to_list(u10m),
        "v10m": _to_list(v10m),
        "golden": {"gust": _to_list(gust)},
    }


def _compiler_id(fc: str) -> str:
    proc = subprocess.run(
        [fc, "--version"], capture_output=True, text=True, check=False
    )
    first_line = (proc.stdout or proc.stderr or "").splitlines()[0:1]
    return first_line[0].strip() if first_line else "gfortran"


def _build_fixture(lib: ctypes.CDLL, *, compiler_or_env: str) -> dict[str, Any]:
    return {
        "provenance": {
            "schema_version": GOLDEN_SCHEMA_VERSION,
            "upstream_repo": OPENIFS_REPO,
            "upstream_version": OPENIFS_VERSION,
            "upstream_commit_sha": OPENIFS_COMMIT,
            "routine_or_api": "VSFLX,VLAMSK,SURFSEB_CTL,VSURF,VEVAP,CANALB,SPPGUST",
            "compiler_or_env": compiler_or_env,
            "generated_by": "tools/golden_drivers/gen_openifs_cy50r1_land_surface.py",
            "precision": "f64",
        },
        "cases": {
            "vsflx": _build_vsflx_case(lib),
            "vlamsk": _build_vlamsk_case(lib),
            "surfseb_ctl": _build_surfseb_case(lib),
            "vsurf": _build_vsurf_case(lib),
            "vevap": _build_vevap_case(lib),
            "canalb": _build_canalb_case(lib),
            "sppgust": _build_sppgust_case(lib),
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--openifs-dir", type=pathlib.Path, default=None)
    parser.add_argument("--out-dir", type=pathlib.Path, default=DEFAULT_OUT_DIR)
    parser.add_argument(
        "--fc", type=str, default=shutil.which("gfortran") or "gfortran"
    )
    args = parser.parse_args(argv)

    with tempfile.TemporaryDirectory(
        prefix="cy50r1_ls_", ignore_cleanup_errors=True
    ) as tmp:
        tmp_path = pathlib.Path(tmp)
        openifs_root = args.openifs_dir or (tmp_path / "openifs")
        if args.openifs_dir is None:
            fetch_upstream_tree(openifs_root)
        so_path = _compile_shared(openifs_root, tmp_path / "build", fc=args.fc)
        lib = _bind_library(so_path)
        payload = _build_fixture(lib, compiler_or_env=_compiler_id(args.fc))

    out_path = args.out_dir / "openifs_cy50r1_land_surface_v1.json"
    write_golden_fixture(out_path, payload, repo_root=REPO_ROOT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
