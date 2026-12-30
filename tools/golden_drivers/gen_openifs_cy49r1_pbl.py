#!/usr/bin/env python3
"""Generate version-pinned official OpenIFS CY49R1 PBL Golden fixtures.

Compiles unmodified ECMWF OpenIFS CY49R1 PBL routines (VDFDPBL, VDFEIS,
VDFTOFDC, DUCTDIA, DIAG_TURB) plus VDFHGHTN PRI/PKHVFL reference formulas
together with ``openifs_cy49r1_pbl_shim.F90`` inside a temporary build
directory, executes all diagnostic cases, and emits
``tests/fixtures/golden/openifs_cy49r1_physics_pbl_v1.json``.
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

OPENIFS_REPO = "https://github.com/ecmwf-ifs/openifs"
OPENIFS_VERSION = "CY49R1"
OPENIFS_COMMIT = "cd4484bf471c6fb55c4c58e22846e837df9e9190"
RAW_BASE_URL = f"https://raw.githubusercontent.com/ecmwf-ifs/openifs/{OPENIFS_COMMIT}"

DRIVER_DIR = pathlib.Path(__file__).resolve().parent
SHIM_PATH = DRIVER_DIR / "openifs_cy49r1_pbl_shim.F90"
INCLUDE_CY49R1_DIR = DRIVER_DIR / "include_cy49r1"
DEFAULT_OUT_DIR = REPO_ROOT / "tests" / "fixtures" / "golden"

UPSTREAM_PARKIND = "ifs-source/contrib/fiat/src/parkind/parkind1.F90"

UPSTREAM_MODULE_SRCS: tuple[str, ...] = (
    "ifs-source/arpifs/module/yomdyncore.F90",
    "ifs-source/arpifs/module/yomcst.F90",
    "ifs-source/arpifs/module/yoethf.F90",
    "ifs-source/arpifs/module/parphy.F90",
    "ifs-source/arpifs/module/yoephy.F90",
    "ifs-source/arpifs/module/yoevdf.F90",
    "ifs-source/arpifs/module/yoecumf.F90",
)

UPSTREAM_PHYSICS_SRCS: tuple[str, ...] = (
    "ifs-source/arpifs/phys_ec/suvdf.F90",
    "ifs-source/arpifs/phys_ec/vdfdpbl.F90",
    "ifs-source/arpifs/phys_ec/vdfeis.F90",
    "ifs-source/arpifs/phys_ec/vdftofdc.F90",
    "ifs-source/arpifs/phys_ec/ductdia.F90",
    "ifs-source/arpifs/phys_ec/diag_turb.F90",
)

UPSTREAM_HEADERS: tuple[str, ...] = (
    "ifs-source/arpifs/function/fcttrm.func.h",
    "ifs-source/arpifs/function/fcttre.func.h",
    "ifs-source/arpifs/namelist/namvdf.nam.h",
    "ifs-source/surf/interface/surf_inq.h",
)

ALL_UPSTREAM_PATHS: tuple[str, ...] = (
    (UPSTREAM_PARKIND,)
    + UPSTREAM_MODULE_SRCS
    + UPSTREAM_PHYSICS_SRCS
    + UPSTREAM_HEADERS
)

RG = 9.80665
_R = 6.022_136_7e23 * 1.380_658e-23
_RD = 1_000.0 * _R / 28.9644
_RV = 1_000.0 * _R / 18.0153
CP_D = 3.5 * _RD
RETV = _RV / _RD - 1.0


def fetch_upstream_tree(dest_root: pathlib.Path) -> None:
    """Download the pinned CY49R1 upstream files directly without proxy."""
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    for rel in ALL_UPSTREAM_PATHS:
        target = dest_root / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        url = f"{RAW_BASE_URL}/{rel}"
        with opener.open(url, timeout=30) as resp:
            target.write_bytes(resp.read())


def _compile_unit(
    fc: str,
    src: pathlib.Path,
    obj: pathlib.Path,
    *,
    include_dirs: list[pathlib.Path],
    mod_dir: pathlib.Path,
) -> None:
    cmd: list[str] = [fc, "-O2", "-fPIC", f"-J{mod_dir}", f"-I{mod_dir}"]
    for inc in include_dirs:
        cmd.append(f"-I{inc}")
    if src.suffix == ".F":
        cmd.append("-ffixed-form")
    elif src.suffix in {".F90", ".f90"}:
        cmd.extend(["-ffree-form", "-ffree-line-length-none"])
    cmd.extend(["-c", str(src), "-o", str(obj)])
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(
            f"Compilation failed for {src.name}:\nCMD: {' '.join(cmd)}\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )


def _compile_cy49r1_pbl_shared(
    openifs_root: pathlib.Path,
    build_dir: pathlib.Path,
    *,
    fc: str,
) -> pathlib.Path:
    for rel in ALL_UPSTREAM_PATHS:
        p = openifs_root / rel
        if not p.is_file():
            raise FileNotFoundError(f"Missing pinned CY49R1 upstream file: {p}")

    shim_text = SHIM_PATH.read_text(encoding="utf-8")
    marker = "! === SPLIT_CY49R1_WRAPPERS ==="
    if shim_text.count(marker) != 1:
        raise ValueError(f"Expected single {marker!r} marker in {SHIM_PATH}")
    stubs_src_text, wrappers_src_text = shim_text.split(marker, maxsplit=1)

    build_dir.mkdir(parents=True, exist_ok=True)
    stubs_src = build_dir / "cy49r1_pbl_stubs.F90"
    wrappers_src = build_dir / "cy49r1_pbl_wrappers.F90"
    stubs_src.write_text(stubs_src_text, encoding="utf-8")
    wrappers_src.write_text(wrappers_src_text, encoding="utf-8")

    mod_dir = build_dir / "mod"
    obj_dir = build_dir / "obj"
    mod_dir.mkdir(parents=True, exist_ok=True)
    obj_dir.mkdir(parents=True, exist_ok=True)

    include_dirs = [
        INCLUDE_CY49R1_DIR,
        openifs_root / "ifs-source" / "arpifs" / "function",
        openifs_root / "ifs-source" / "arpifs" / "namelist",
        openifs_root / "ifs-source" / "surf" / "interface",
    ]

    units: list[pathlib.Path] = [
        openifs_root / UPSTREAM_PARKIND,
        stubs_src,
        *(openifs_root / rel for rel in UPSTREAM_MODULE_SRCS),
        *(openifs_root / rel for rel in UPSTREAM_PHYSICS_SRCS),
        wrappers_src,
    ]

    objs: list[pathlib.Path] = []
    for idx, src in enumerate(units):
        obj = obj_dir / f"{idx:03d}_{src.stem}.o"
        _compile_unit(
            fc,
            src,
            obj,
            include_dirs=include_dirs,
            mod_dir=mod_dir,
        )
        objs.append(obj)

    so_path = build_dir / "libopenifs_cy49r1_pbl_golden.so"
    link_cmd = [
        fc,
        "-shared",
        "-O2",
        *(str(o) for o in objs),
        "-o",
        str(so_path),
        "-lm",
    ]
    proc = subprocess.run(link_cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(
            f"Shared library link failed:\nSTDERR:\n{proc.stderr}\nSTDOUT:\n{proc.stdout}"
        )
    return so_path


def _bind_library(so_path: pathlib.Path) -> ctypes.CDLL:
    lib = ctypes.CDLL(str(so_path))
    c_dp = ctypes.POINTER(ctypes.c_double)
    c_ip = ctypes.POINTER(ctypes.c_int)
    c_i = ctypes.c_int

    lib.cy49r1_pbl_init_constants_c.argtypes = []
    lib.cy49r1_vdfdpbl_c.argtypes = [
        c_i,
        c_i,
        c_dp,
        c_dp,
        c_dp,
        c_dp,
        c_dp,
        c_dp,
        c_dp,
        c_dp,
        c_dp,
    ]
    lib.cy49r1_vdfeis_c.argtypes = [
        c_i,
        c_i,
        c_i,
        c_i,
        c_i,
        c_dp,
        c_dp,
        c_dp,
        c_dp,
        c_dp,
        c_dp,
    ]
    lib.cy49r1_vdftofdc_c.argtypes = [
        c_i,
        c_i,
        c_dp,
        c_dp,
        c_dp,
        c_dp,
        c_dp,
    ]
    lib.cy49r1_ductdia_c.argtypes = [
        c_i,
        c_i,
        c_dp,
        c_dp,
        c_dp,
        c_dp,
        c_dp,
        c_dp,
        c_dp,
        c_dp,
        c_dp,
        c_dp,
    ]
    lib.cy49r1_diag_turb_c.argtypes = [
        c_i,
        c_i,
        c_i,
        c_i,
        c_i,
        c_i,
        c_i,
        c_ip,
        c_dp,
        c_dp,
        c_dp,
        c_dp,
        c_dp,
        c_dp,
        c_dp,
        c_dp,
        c_dp,
        c_dp,
        c_dp,
    ]
    lib.cy49r1_vdfhghtn_ri_khvfl_c.argtypes = [
        c_i,
        c_i,
        c_dp,
        c_dp,
        c_dp,
        c_dp,
        c_dp,
        c_dp,
        c_dp,
        c_dp,
        c_dp,
    ]

    lib.cy49r1_pbl_init_constants_c()
    return lib


def _f64(arr: Any) -> np.ndarray:
    return np.ascontiguousarray(arr, dtype=np.float64)


def _i32(arr: Any) -> np.ndarray:
    return np.ascontiguousarray(arr, dtype=np.int32)


def _ptr_f64(arr: np.ndarray) -> Any:
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double))


def _ptr_i32(arr: np.ndarray) -> Any:
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int))


def _build_vdfdpbl_cases(lib: ctypes.CDLL) -> dict[str, Any]:
    # 6 columns x 12 levels (level 0 = TOA, level 11 = lowest model level):
    # 0: stable nocturnal inversion (low BLH)
    # 1: neutral mechanical BLH (~750 m)
    # 2: strong convective BLH (>1500 m)
    # 3: shallow marine BLH (~450 m)
    # 4: well-mixed fallback ZPARZI = 1000 m (zrilev <= 0.25 everywhere)
    # 5: calm wind triggering REPDU2 = 0.01 floor
    z_m = _f64(
        [
            3500.0,
            2600.0,
            1900.0,
            1400.0,
            1000.0,
            750.0,
            550.0,
            400.0,
            280.0,
            160.0,
            60.0,
            10.0,
        ]
    )
    nlev = int(z_m.size)
    ncol = 6
    geom = _f64(np.repeat(z_m[:, None] * RG, ncol, axis=1))

    u = np.zeros((nlev, ncol), dtype=np.float64)
    v = np.zeros((nlev, ncol), dtype=np.float64)
    t = np.zeros((nlev, ncol), dtype=np.float64)
    q = np.zeros((nlev, ncol), dtype=np.float64)

    # Col 0: stable nocturnal
    t[:, 0] = np.array(
        [
            258.0,
            264.0,
            269.0,
            272.5,
            275.0,
            276.8,
            278.0,
            278.8,
            279.2,
            277.5,
            274.5,
            272.0,
        ]
    )
    q[:, 0] = np.full(nlev, 0.003)
    u[:, 0] = np.linspace(12.0, 3.5, nlev)
    v[:, 0] = np.linspace(4.0, 1.0, nlev)

    # Col 1: neutral mechanical up to 750 m, inversion above
    t[:, 1] = 288.0 - 0.00976 * z_m
    t[z_m > 750.0, 1] += 4.5 + 0.003 * (z_m[z_m > 750.0] - 750.0)
    q[:, 1] = np.where(z_m > 750.0, 0.003, 0.008)
    u[:, 1] = np.linspace(14.0, 8.0, nlev)
    v[:, 1] = np.linspace(5.0, 3.0, nlev)

    # Col 2: strong convective BLH (~1800 m)
    t[:, 2] = 301.0 - 0.00976 * z_m
    t[-1, 2] = 302.6
    t[-2, 2] = 301.0
    t[z_m > 1800.0, 2] += 5.5 + 0.003 * (z_m[z_m > 1800.0] - 1800.0)
    q[:, 2] = np.where(z_m > 1800.0, 0.004, 0.015)
    q[-1, 2] = 0.0165
    u[:, 2] = np.full(nlev, 4.5)
    v[:, 2] = np.full(nlev, 2.0)

    # Col 3: shallow marine (~450 m)
    t[:, 3] = 294.0 - 0.00976 * z_m
    t[-1, 3] = 294.4
    t[z_m > 450.0, 3] += 4.2 + 0.0035 * (z_m[z_m > 450.0] - 450.0)
    q[:, 3] = np.where(z_m > 450.0, 0.004, 0.014)
    u[:, 3] = np.full(nlev, 6.5)
    v[:, 3] = np.full(nlev, -2.5)

    # Col 4: fallback ZPARZI = 1000 m (weakly unstable / high wind throughout column)
    t[:, 4] = 295.0 - 0.0102 * z_m
    q[:, 4] = np.full(nlev, 0.010)
    u[:, 4] = np.full(nlev, 18.0)
    v[:, 4] = np.full(nlev, 9.0)

    # Col 5: calm wind (u^2 + v^2 < REPDU2) with weak stratification
    t[:, 5] = 285.0 - 0.0065 * z_m
    q[:, 5] = np.full(nlev, 0.006)
    u[:, 5] = np.full(nlev, 0.02)
    v[:, 5] = np.full(nlev, 0.01)

    u = _f64(u)
    v = _f64(v)
    t = _f64(t)
    q = _f64(q)
    kmfl = _f64([0.04, 0.18, 0.12, 0.10, 0.40, 0.002])
    khfl = _f64([0.025, 0.0, -0.18, -0.05, -0.02, 0.005])
    kqfl = _f64([0.0, 0.0, -8.0e-5, -5.0e-5, -1.0e-5, 0.0])
    pdhpbl = _f64(np.zeros(ncol))

    lib.cy49r1_vdfdpbl_c(
        ncol,
        nlev,
        _ptr_f64(u),
        _ptr_f64(v),
        _ptr_f64(t),
        _ptr_f64(q),
        _ptr_f64(geom),
        _ptr_f64(kmfl),
        _ptr_f64(khfl),
        _ptr_f64(kqfl),
        _ptr_f64(pdhpbl),
    )

    return {
        "nlev": nlev,
        "ncol": ncol,
        "u": u.tolist(),
        "v": v.tolist(),
        "t": t.tolist(),
        "q": q.tolist(),
        "geom": geom.tolist(),
        "kmfl": kmfl.tolist(),
        "khfl": khfl.tolist(),
        "kqfl": kqfl.tolist(),
        "golden": {"pdhpbl": pdhpbl.tolist()},
    }


def _build_vdfeis_cases(lib: ctypes.CDLL) -> dict[str, Any]:
    # 6 columns x 6 levels (0-based k_upper=2 -> 700 hPa, k_mid=3 -> 850 hPa, k_sfc=5 -> 1000 hPa)
    # 1-based Fortran indices: NJKT6 = 3, NJKT4 = 4, KLEV = 6
    p_levels = np.array(
        [25_000.0, 50_000.0, 70_000.0, 85_000.0, 92_500.0, 100_000.0], dtype=np.float64
    )
    z_levels = np.array(
        [10_500.0, 5_600.0, 3_050.0, 1_500.0, 760.0, 100.0], dtype=np.float64
    )
    nlev = int(p_levels.size)
    ncol = 6

    p = _f64(np.repeat(p_levels[:, None], ncol, axis=1))
    geom = _f64(np.repeat(z_levels[:, None] * RG, ncol, axis=1))

    # Profiles: warm Sc (EIS > 5), cold Sc (EIS > 5), shallow Cu, deep convective, dry floor, trade-wind
    t = _f64(
        [
            [225.0, 218.0, 232.0, 235.0, 228.0, 230.0],
            [258.0, 245.0, 263.0, 260.0, 258.0, 262.0],
            [286.0, 266.0, 281.5, 276.0, 278.0, 284.0],  # 700 hPa (NJKT6=3)
            [286.5, 266.5, 289.0, 290.0, 286.0, 287.5],  # 850 hPa (NJKT4=4)
            [284.0, 264.0, 293.5, 296.0, 290.0, 290.5],
            [288.0, 268.0, 299.0, 302.0, 295.0, 295.0],  # sfc (KLEV=6)
        ]
    )
    q = _f64(
        [
            [0.0002, 0.0001, 0.0004, 0.0006, 0.0001, 0.0003],
            [0.0010, 0.0004, 0.0020, 0.0030, 0.0003, 0.0015],
            [0.0020, 0.0008, 0.0040, 0.0060, 0.0005, 0.0030],
            [0.0040, 0.0015, 0.0090, 0.0120, 0.0008, 0.0070],
            [0.0080, 0.0020, 0.0130, 0.0160, 0.0002, 0.0100],
            [
                0.0100,
                0.0022,
                0.0160,
                0.0200,
                0.00005,
                0.0120,
            ],  # col 4 exercises eis_q_min=1e-4
        ]
    )
    lcl_given = _f64([420.0, 310.0, 680.0, 550.0, 2400.0, 790.0])

    njkt4 = 4
    njkt6 = 3
    golden: dict[str, list[float]] = {}
    for ldclcomp, label in ((1, "ldclcomp_true"), (0, "ldclcomp_false")):
        peis = _f64(np.zeros(ncol))
        lib.cy49r1_vdfeis_c(
            ncol,
            nlev,
            njkt4,
            njkt6,
            ldclcomp,
            _ptr_f64(t),
            _ptr_f64(q),
            _ptr_f64(p),
            _ptr_f64(geom),
            _ptr_f64(lcl_given),
            _ptr_f64(peis),
        )
        golden[label] = peis.tolist()

    return {
        "nlev": nlev,
        "ncol": ncol,
        "k_upper_0idx": njkt6 - 1,
        "k_mid_0idx": njkt4 - 1,
        "t": t.tolist(),
        "q": q.tolist(),
        "p": p.tolist(),
        "geom": geom.tolist(),
        "lcl": lcl_given.tolist(),
        "golden": golden,
    }


def _build_vdftofdc_cases(lib: ctypes.CDLL) -> dict[str, Any]:
    # 5 columns x 10 levels spanning z > 5000 m, z == 4999/5001 boundary,
    # calm wind (REPDU2), sigflt=0, and strong orography.
    z_m = _f64(
        [8000.0, 6200.0, 5001.0, 4999.0, 3500.0, 2200.0, 1200.0, 600.0, 200.0, 30.0]
    )
    nlev = int(z_m.size)
    ncol = 5
    geom = _f64(np.repeat(z_m[:, None] * RG, ncol, axis=1))

    u = np.zeros((nlev, ncol), dtype=np.float64)
    v = np.zeros((nlev, ncol), dtype=np.float64)

    u[:, 0] = np.linspace(18.0, 6.0, nlev)
    v[:, 0] = np.linspace(6.0, -2.0, nlev)

    u[:, 1] = np.linspace(32.0, 14.0, nlev)
    v[:, 1] = np.linspace(-10.0, 8.0, nlev)

    u[:, 2] = np.full(nlev, 0.02)
    v[:, 2] = np.full(nlev, 0.01)

    u[:, 3] = np.full(nlev, 22.0)
    v[:, 3] = np.full(nlev, -11.0)

    u[:, 4] = np.linspace(15.0, 5.0, nlev)
    v[:, 4] = np.linspace(-4.0, 3.0, nlev)

    u = _f64(u)
    v = _f64(v)
    sigflt = _f64([50.0, 350.0, 80.0, 0.0, 120.0])
    ptofdc = _f64(np.zeros((nlev, ncol)))

    lib.cy49r1_vdftofdc_c(
        ncol,
        nlev,
        _ptr_f64(u),
        _ptr_f64(v),
        _ptr_f64(geom),
        _ptr_f64(sigflt),
        _ptr_f64(ptofdc),
    )

    return {
        "nlev": nlev,
        "ncol": ncol,
        "u": u.tolist(),
        "v": v.tolist(),
        "geom": geom.tolist(),
        "sigflt": sigflt.tolist(),
        "golden": {"ptofdc": ptofdc.tolist()},
    }


def _build_ductdia_cases(lib: ctypes.CDLL) -> dict[str, Any]:
    # 5 columns x 14 levels:
    # 0: surface duct (ITLBOT == KLEV -> PZTLBOT = 0.0, PZDCBOT = 0.0)
    # 1: elevated duct with ZM_SURF < ZM_MIN -> interpolated PZDCBOT > 0
    # 2: elevated duct with ZM_SURF >= ZM_MIN -> PZDCBOT = 0.0, PZTLBOT > 0
    # 3: no duct -> -1.0 sentinels
    # 4: strong trapping gradient strictly above 2500 m -> ignored (-1.0 sentinels)
    z_m = _f64(
        [
            3400.0,
            2900.0,
            2700.0,
            2300.0,
            1800.0,
            1400.0,
            1100.0,
            850.0,
            650.0,
            450.0,
            280.0,
            160.0,
            80.0,
            20.0,
        ]
    )
    nlev = int(z_m.size)
    ncol = 5
    geom = _f64(np.repeat(z_m[:, None] * RG, ncol, axis=1))
    p_base = 101_325.0 * np.exp(-z_m / 8400.0)
    p = _f64(np.repeat(p_base[:, None], ncol, axis=1))

    t = np.repeat((290.0 - 0.0065 * z_m)[:, None], ncol, axis=1)
    q = np.repeat((0.010 * np.exp(-z_m / 3000.0))[:, None], ncol, axis=1)

    # Col 0: surface duct (sharp q drop right above lowest level 20 m -> 80 m -> 160 m)
    q[:, 0] = np.array(
        [
            0.003,
            0.0035,
            0.004,
            0.0045,
            0.005,
            0.0055,
            0.006,
            0.0065,
            0.007,
            0.0073,
            0.0075,
            0.0076,
            0.0100,
            0.0185,
        ]
    )

    # Col 1: elevated duct (650 m..850 m) with ZM_SURF < ZM_MIN
    # Moderate q below 650 m so M increases smoothly with height, then steep drop 650->850 m
    # that leaves ZM_MIN > ZM_SURF.
    q[:, 1] = np.array(
        [
            0.003,
            0.0033,
            0.0036,
            0.004,
            0.0043,
            0.0046,
            0.0048,
            0.0050,
            0.0135,
            0.0138,
            0.0140,
            0.0142,
            0.0144,
            0.0145,
        ]
    )

    # Col 2: elevated duct (450 m..650 m) with ZM_SURF >= ZM_MIN -> PZDCBOT = 0.0, PZTLBOT > 0
    # High q near surface (0.019 -> 0.018 at 450 m) keeps dN/dz > -0.157 below 450 m while
    # ensuring a sharp drop at 450->650 m (0.018 -> 0.001) pulls ZM_MIN below ZM_SURF.
    q[:, 2] = np.array(
        [
            0.0005,
            0.0006,
            0.0007,
            0.0008,
            0.0009,
            0.0010,
            0.0010,
            0.0010,
            0.0010,
            0.0180,
            0.0183,
            0.0186,
            0.0188,
            0.0190,
        ]
    )

    # Col 3: no duct (smooth profile already set)

    # Col 4: trapping gradient strictly above 2500 m (2700 -> 2900 m)
    q[:, 4] = np.array(
        [
            0.0010,
            0.0012,
            0.0140,
            0.0135,
            0.0125,
            0.0118,
            0.0110,
            0.0105,
            0.0100,
            0.0096,
            0.0092,
            0.0089,
            0.0087,
            0.0085,
        ]
    )

    t = _f64(t)
    q = _f64(q)
    prefrac = _f64(np.zeros((nlev, ncol)))
    pdndz_min = _f64(np.zeros(ncol))
    pdndz_avg = _f64(np.zeros(ncol))
    pzdcbot = _f64(np.zeros(ncol))
    pztlbot = _f64(np.zeros(ncol))
    pztltop = _f64(np.zeros(ncol))

    lib.cy49r1_ductdia_c(
        ncol,
        nlev,
        _ptr_f64(t),
        _ptr_f64(q),
        _ptr_f64(p),
        _ptr_f64(geom),
        _ptr_f64(prefrac),
        _ptr_f64(pdndz_min),
        _ptr_f64(pdndz_avg),
        _ptr_f64(pzdcbot),
        _ptr_f64(pztlbot),
        _ptr_f64(pztltop),
    )

    return {
        "nlev": nlev,
        "ncol": ncol,
        "t": t.tolist(),
        "q": q.tolist(),
        "p": p.tolist(),
        "geom": geom.tolist(),
        "golden": {
            "prefrac": prefrac.tolist(),
            "pdndz_min": pdndz_min.tolist(),
            "pdndz_avg": pdndz_avg.tolist(),
            "pzdcbot": pzdcbot.tolist(),
            "pztlbot": pztlbot.tolist(),
            "pztltop": pztltop.tolist(),
        },
    }


def _build_diag_turb_cases(lib: ctypes.CDLL) -> dict[str, Any]:
    # 4 columns x 10 levels, 1-based Fortran bounds: NJKT1=2, NJKT5=8, NJKT8=2, KLAUNCH=7
    # 0-based equivalents: k_top=1, k_heat_top=1, k_heat_bot=7, k_launch=6
    nlev = 10
    ncol = 4
    njkt1 = 2
    njkt5 = 8
    njkt8 = 2
    klaunch = 7

    p_half_1d = np.linspace(10_000.0, 101_325.0, nlev + 1, dtype=np.float64)
    paph = _f64(np.repeat(p_half_1d[:, None], ncol, axis=1))
    ktype = _i32([1, 0, 1, 1])

    u = _f64(np.repeat(np.linspace(28.0, 6.0, nlev)[:, None], ncol, axis=1))
    v = _f64(np.repeat(np.linspace(-8.0, 3.0, nlev)[:, None], ncol, axis=1))
    tend_udif = _f64(
        [
            [-1.0e-4, -4.0e-5, -6.0e-5, -2.5e-1],
            [-2.0e-4, -6.0e-5, -8.0e-5, -3.0e-1],
            [-3.0e-4, -8.0e-5, -1.0e-4, -4.0e-1],
            [-4.0e-4, -9.0e-5, -1.2e-4, -5.0e-1],
            [-5.0e-4, -1.0e-4, -1.5e-4, -6.0e-1],
            [-6.0e-4, -1.2e-4, -1.8e-4, -7.0e-1],
            [-4.0e-4, -8.0e-5, -1.0e-4, -5.0e-1],
            [-2.0e-4, -4.0e-5, -6.0e-5, -3.0e-1],
            [-1.0e-4, -2.0e-5, -3.0e-5, -2.0e-1],
            [-5.0e-5, -1.0e-5, -2.0e-5, -1.0e-1],
        ]
    )
    tend_vdif = _f64(0.35 * tend_udif)
    pdisscu = _f64(
        [
            [0.0, 0.0, 0.0, 0.0],
            [0.01, 0.0, 0.005, 0.2],
            [0.02, 0.0, 0.01, 0.3],
            [0.03, 0.0, 0.015, 0.4],
            [0.04, 0.0, 0.02, 0.5],
            [0.03, 0.0, 0.015, 0.4],
            [0.02, 0.0, 0.01, 0.3],
            [0.01, 0.0, 0.005, 0.2],
            [0.005, 0.0, 0.002, 0.1],
            [0.0, 0.0, 0.0, 0.0],
        ]
    )
    # Col 0 & 3: strong heating (ZHEAT > 2); Col 1: ktype=0; Col 2: weak heating (ZHEAT < 2)
    tend_t = _f64(
        [
            [0.0, 0.0, 0.0, 0.0],
            [2.0e-4, 2.0e-4, 1.0e-7, 5.0e-4],
            [3.0e-4, 3.0e-4, 1.5e-7, 6.0e-4],
            [4.0e-4, 4.0e-4, 2.0e-7, 7.0e-4],
            [5.0e-4, 5.0e-4, 2.5e-7, 8.0e-4],
            [4.0e-4, 4.0e-4, 2.0e-7, 7.0e-4],
            [3.0e-4, 3.0e-4, 1.5e-7, 6.0e-4],
            [2.0e-4, 2.0e-4, 1.0e-7, 5.0e-4],
            [1.0e-4, 1.0e-4, 5.0e-8, 2.0e-4],
            [0.0, 0.0, 0.0, 0.0],
        ]
    )
    tenogw_u = _f64(0.25 * tend_udif)
    tenogw_v = _f64(0.25 * tend_vdif)

    golden: dict[str, dict[str, list[list[float]]]] = {}
    for legwwms, label in ((0, "legwwms_false"), (1, "legwwms_true")):
        pedrp1 = _f64(np.zeros((nlev, ncol)))
        pedrp2 = _f64(np.zeros((nlev, ncol)))
        lib.cy49r1_diag_turb_c(
            ncol,
            nlev,
            legwwms,
            klaunch,
            njkt1,
            njkt5,
            njkt8,
            _ptr_i32(ktype),
            _ptr_f64(paph),
            _ptr_f64(u),
            _ptr_f64(v),
            _ptr_f64(tend_udif),
            _ptr_f64(tend_vdif),
            _ptr_f64(tend_t),
            _ptr_f64(pdisscu),
            _ptr_f64(tenogw_u),
            _ptr_f64(tenogw_v),
            _ptr_f64(pedrp1),
            _ptr_f64(pedrp2),
        )
        golden[label] = {
            "pedrp1": pedrp1.tolist(),
            "pedrp2": pedrp2.tolist(),
        }

    return {
        "nlev": nlev,
        "ncol": ncol,
        "k_top_0idx": njkt8 - 1,
        "k_launch_0idx": klaunch - 1,
        "k_heat_top_0idx": njkt1 - 1,
        "k_heat_bot_0idx": njkt5 - 1,
        "ktype": ktype.tolist(),
        "paph": paph.tolist(),
        "u": u.tolist(),
        "v": v.tolist(),
        "tend_udif": tend_udif.tolist(),
        "tend_vdif": tend_vdif.tolist(),
        "tend_t": tend_t.tolist(),
        "pdisscu": pdisscu.tolist(),
        "tenogw_u": tenogw_u.tolist(),
        "tenogw_v": tenogw_v.tolist(),
        "golden": golden,
    }


def _build_vdfhghtn_cases(lib: ctypes.CDLL) -> dict[str, Any]:
    # 5 columns x 8 levels:
    # 0: unstable convective (pkhvfl < 0)
    # 1: neutral layer (d(cptgz)=0, dq=0 -> pri=0)
    # 2: strongly stable inversion
    # 3: calm shear (du^2 + dv^2 < REPDU2)
    # 4: moisture-dominated surface buoyancy flux
    z_m = _f64([2200.0, 1600.0, 1100.0, 700.0, 400.0, 200.0, 80.0, 15.0])
    nlev = int(z_m.size)
    ncol = 5
    geom = _f64(np.repeat(z_m[:, None] * RG, ncol, axis=1))

    t = np.zeros((nlev, ncol), dtype=np.float64)
    q = np.zeros((nlev, ncol), dtype=np.float64)
    u = np.zeros((nlev, ncol), dtype=np.float64)
    v = np.zeros((nlev, ncol), dtype=np.float64)

    t[:, 0] = 299.0 - 0.011 * z_m
    q[:, 0] = 0.016 - 3.0e-6 * z_m
    u[:, 0] = np.linspace(12.0, 4.0, nlev)
    v[:, 0] = np.linspace(4.0, 1.5, nlev)

    t[:, 1] = 288.0 - (z_m * RG) / (CP_D * (1.0 + RETV * 0.008))
    q[:, 1] = np.full(nlev, 0.008)
    u[:, 1] = np.linspace(14.0, 7.0, nlev)
    v[:, 1] = np.linspace(-5.0, -2.0, nlev)

    t[:, 2] = 272.0 + 0.004 * z_m
    q[:, 2] = np.linspace(0.002, 0.005, nlev)
    u[:, 2] = np.linspace(10.0, 3.0, nlev)
    v[:, 2] = np.linspace(3.0, 1.0, nlev)

    t[:, 3] = 282.0 - 0.005 * z_m
    q[:, 3] = np.linspace(0.004, 0.007, nlev)
    u[:, 3] = np.full(nlev, 1.5)
    v[:, 3] = np.full(nlev, -0.8)

    t[:, 4] = 295.0 - 0.008 * z_m
    q[:, 4] = np.linspace(0.005, 0.015, nlev)
    u[:, 4] = np.linspace(9.0, 3.0, nlev)
    v[:, 4] = np.linspace(2.0, 0.5, nlev)

    u = _f64(u)
    v = _f64(v)
    t = _f64(t)
    q = _f64(q)
    khfl = _f64([-0.22, 0.0, 0.03, 0.01, 0.002])
    kqfl = _f64([-9.0e-5, 0.0, 0.0, -1.0e-5, -4.0e-5])

    pri = _f64(np.zeros((nlev, ncol)))
    pkhvfl = _f64(np.zeros(ncol))
    lib.cy49r1_vdfhghtn_ri_khvfl_c(
        ncol,
        nlev,
        _ptr_f64(u),
        _ptr_f64(v),
        _ptr_f64(t),
        _ptr_f64(q),
        _ptr_f64(geom),
        _ptr_f64(khfl),
        _ptr_f64(kqfl),
        _ptr_f64(pri),
        _ptr_f64(pkhvfl),
    )

    return {
        "nlev": nlev,
        "ncol": ncol,
        "u": u.tolist(),
        "v": v.tolist(),
        "t": t.tolist(),
        "q": q.tolist(),
        "geom": geom.tolist(),
        "khfl": khfl.tolist(),
        "kqfl": kqfl.tolist(),
        "golden": {
            "pri": pri.tolist(),
            "pkhvfl": pkhvfl.tolist(),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--openifs-root",
        type=pathlib.Path,
        default=None,
        help="Path to unmodified ECMWF OpenIFS CY49R1 source checkout.",
    )
    parser.add_argument(
        "--fetch-upstream",
        action="store_true",
        help="Fetch the pinned official OpenIFS CY49R1 files via HTTPS into a temporary directory.",
    )
    parser.add_argument(
        "--out-dir",
        type=pathlib.Path,
        default=DEFAULT_OUT_DIR,
        help="Output directory for Golden JSON fixture.",
    )
    parser.add_argument(
        "--fc",
        default="gfortran",
        help="Fortran compiler executable (default: gfortran).",
    )
    parser.add_argument(
        "--compiler-env",
        default="gfortran / IEEE-754 float64",
        help="Sanitized compiler_or_env provenance string.",
    )
    args = parser.parse_args()

    if not args.openifs_root and not args.fetch_upstream:
        parser.error("Specify --openifs-root PATH or --fetch-upstream")

    tmp_path = pathlib.Path(tempfile.mkdtemp(prefix="cy49r1_pbl_build_"))
    try:
        if args.openifs_root is not None:
            openifs_root = args.openifs_root.resolve()
        else:
            openifs_root = tmp_path / "openifs_src"
            fetch_upstream_tree(openifs_root)

        so_path = _compile_cy49r1_pbl_shared(
            openifs_root, tmp_path / "build", fc=args.fc
        )
        lib = _bind_library(so_path)

        payload: dict[str, Any] = {
            "provenance": {
                "schema_version": GOLDEN_SCHEMA_VERSION,
                "upstream_repo": OPENIFS_REPO,
                "upstream_version": OPENIFS_VERSION,
                "upstream_commit_sha": OPENIFS_COMMIT,
                "routine_or_api": "VDFDPBL,VDFEIS,VDFTOFDC,DUCTDIA,DIAG_TURB,VDFHGHTN_RI",
                "compiler_or_env": args.compiler_env,
                "generated_by": "tools/golden_drivers/gen_openifs_cy49r1_pbl.py",
            },
            "cases": {
                "vdfdpbl": _build_vdfdpbl_cases(lib),
                "vdfeis": _build_vdfeis_cases(lib),
                "vdftofdc": _build_vdftofdc_cases(lib),
                "ductdia": _build_ductdia_cases(lib),
                "diag_turb": _build_diag_turb_cases(lib),
                "vdfhghtn": _build_vdfhghtn_cases(lib),
            },
        }

        write_golden_fixture(
            args.out_dir / "openifs_cy49r1_physics_pbl_v1.json",
            payload,
            repo_root=REPO_ROOT,
        )
    finally:
        shutil.rmtree(tmp_path, ignore_errors=True)


if __name__ == "__main__":
    main()
