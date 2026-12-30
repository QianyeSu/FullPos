#!/usr/bin/env python3
"""Generate version-pinned official OpenIFS CY50R1 Golden Reference fixtures
for VDFVINT, VDFFBLEND, CLOUD_SUPERSATCHECK, SUPSAT, and CLOUD_SATADJ.

Compiles unmodified OpenIFS CY50R1 source routines together with
``openifs_cy50r1_supersat_blending_shim.F90`` inside a temporary build directory,
executes all diagnostic cases, and emits
``tests/fixtures/golden/openifs_cy50r1_supersat_blending_v1.json``.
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
SHIM_PATH = DRIVER_DIR / "openifs_cy50r1_supersat_blending_shim.F90"
DEFAULT_OUT_DIR = REPO_ROOT / "tests" / "fixtures" / "golden"

UPSTREAM_PARKIND = "ifs-source/surf/offline/driver/parkind1.F90"

UPSTREAM_MODULE_SRCS: tuple[str, ...] = (
    "ifs-source/arpifs/module/yomdyncore.F90",
    "ifs-source/arpifs/module/yomcst.F90",
    "ifs-source/arpifs/module/yoethf.F90",
    "ifs-source/arpifs/module/yoephli.F90",
    "ifs-source/arpifs/module/yomsta.F90",
    "ifs-source/arpifs/module/yomdimv.F90",
    "ifs-source/arpifs/module/yomphy2.F90",
    "ifs-source/arpifs/module/yoecumf.F90",
    "ifs-source/arpifs/module/yoecldp.F90",
)

UPSTREAM_PHYSICS_SRCS: tuple[str, ...] = (
    "ifs-source/arpifs/phys_ec/sucldp.F90",
    "ifs-source/arpifs/phys_ec/vdfvint.F90",
    "ifs-source/arpifs/phys_ec/vdffblend.F90",
    "ifs-source/arpifs/phys_ec/cloud_supersatcheck.F90",
    "ifs-source/arpifs/phys_ec/supsat.F90",
    "ifs-source/arpifs/phys_ec/cloud_satadj.F90",
)

UPSTREAM_HEADERS: tuple[str, ...] = (
    "ifs-source/arpifs/function/fcttrm.func.h",
    "ifs-source/arpifs/function/fcttre.func.h",
    "ifs-source/arpifs/function/fccld.func.h",
    "ifs-source/arpifs/namelist/namcldp.nam.h",
)

ALL_UPSTREAM_PATHS: tuple[str, ...] = (
    (UPSTREAM_PARKIND,)
    + UPSTREAM_MODULE_SRCS
    + UPSTREAM_PHYSICS_SRCS
    + UPSTREAM_HEADERS
)

RG = 9.80665

_ABOR1_INTFB_H = """\
INTERFACE
SUBROUTINE ABOR1(CDTEXT)
CHARACTER(LEN=*), INTENT(IN) :: CDTEXT
END SUBROUTINE ABOR1
END INTERFACE
"""

_POSNAM_INTFB_H = """\
INTERFACE
SUBROUTINE POSNAM(KULNAM, CDNAML)
USE PARKIND1, ONLY : JPIM
INTEGER(KIND=JPIM), INTENT(IN) :: KULNAM
CHARACTER(LEN=*), INTENT(IN) :: CDNAML
END SUBROUTINE POSNAM
END INTERFACE
"""

_CLOUD_SUPERSATCHECK_INTFB_H = """\
INTERFACE
SUBROUTINE CLOUD_SUPERSATCHECK(YDECLDP, KIDIA, KFDIA, KLON, KLEV, KFTLIQICE, &
 & PTSPHY, PT, PQ, PA, PP, PSURF, PT_ADJ, PQ_ADJ, PA_ADJ, PL_ADJ, PI_ADJ)
USE PARKIND1, ONLY : JPIM, JPRB
USE YOECLDP, ONLY : TECLDP
TYPE(TECLDP), INTENT(IN) :: YDECLDP
INTEGER(KIND=JPIM), INTENT(IN) :: KIDIA, KFDIA, KLON, KLEV, KFTLIQICE
REAL(KIND=JPRB), INTENT(IN) :: PTSPHY
REAL(KIND=JPRB), INTENT(IN) :: PT(KLON), PQ(KLON), PA(KLON), PP(KLON), PSURF(KLON)
REAL(KIND=JPRB), INTENT(OUT) :: PT_ADJ(KLON), PQ_ADJ(KLON), PA_ADJ(KLON)
REAL(KIND=JPRB), INTENT(OUT) :: PL_ADJ(KLON), PI_ADJ(KLON)
END SUBROUTINE CLOUD_SUPERSATCHECK
END INTERFACE
"""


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
        p = openifs_root / rel
        if not p.is_file():
            raise FileNotFoundError(f"Missing pinned CY50R1 upstream file: {p}")

    shim_text = SHIM_PATH.read_text(encoding="utf-8")
    split_wrappers = "! === SPLIT_CY50R1_SB_WRAPPERS ==="
    stubs_src_text, wrappers_src_text = shim_text.split(split_wrappers, maxsplit=1)
    late_marker = "MODULE TYPE_MODEL"
    early_stubs_text, late_stubs_text = stubs_src_text.split(late_marker, maxsplit=1)
    late_stubs_text = late_marker + late_stubs_text

    build_dir.mkdir(parents=True, exist_ok=True)
    early_stubs_src = build_dir / "cy50r1_early_stubs.F90"
    late_stubs_src = build_dir / "cy50r1_late_stubs.F90"
    wrappers_src = build_dir / "cy50r1_sb_wrappers.F90"
    early_stubs_src.write_text(early_stubs_text, encoding="utf-8")
    late_stubs_src.write_text(late_stubs_text, encoding="utf-8")
    wrappers_src.write_text(wrappers_src_text, encoding="utf-8")

    gen_inc_dir = build_dir / "include"
    gen_inc_dir.mkdir(parents=True, exist_ok=True)
    (gen_inc_dir / "abor1.intfb.h").write_text(_ABOR1_INTFB_H, encoding="utf-8")
    (gen_inc_dir / "posnam.intfb.h").write_text(_POSNAM_INTFB_H, encoding="utf-8")
    (gen_inc_dir / "cloud_supersatcheck.intfb.h").write_text(
        _CLOUD_SUPERSATCHECK_INTFB_H, encoding="utf-8"
    )

    mod_dir = build_dir / "mod"
    obj_dir = build_dir / "obj"
    mod_dir.mkdir(parents=True, exist_ok=True)
    obj_dir.mkdir(parents=True, exist_ok=True)

    include_dirs = [
        gen_inc_dir,
        openifs_root / "ifs-source" / "arpifs" / "function",
        openifs_root / "ifs-source" / "arpifs" / "namelist",
    ]

    units: list[pathlib.Path] = [
        openifs_root / UPSTREAM_PARKIND,
        early_stubs_src,
        *(openifs_root / rel for rel in UPSTREAM_MODULE_SRCS),
        late_stubs_src,
        *(openifs_root / rel for rel in UPSTREAM_PHYSICS_SRCS),
        wrappers_src,
    ]

    objs: list[pathlib.Path] = []
    for idx, src in enumerate(units):
        obj = obj_dir / f"{idx:03d}_{src.stem}.o"
        _compile_unit(fc, src, obj, include_dirs=include_dirs, mod_dir=mod_dir)
        objs.append(obj)

    so_path = build_dir / "libopenifs_cy50r1_sb_golden.so"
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
            f"Link failed:\nSTDERR:\n{proc.stderr}\nSTDOUT:\n{proc.stdout}"
        )
    return so_path


def _bind_library(so_path: pathlib.Path) -> ctypes.CDLL:
    lib = ctypes.CDLL(str(so_path))
    c_dp = ctypes.POINTER(ctypes.c_double)
    c_ip = ctypes.POINTER(ctypes.c_int)
    c_i = ctypes.c_int
    c_d = ctypes.c_double

    lib.cy50r1_vdfvint_c.argtypes = [c_i, c_i, c_dp, c_dp, c_dp, c_d, c_dp, c_dp]
    lib.cy50r1_vdfvint_c.restype = None

    lib.cy50r1_vdffblend_c.argtypes = [
        c_i,
        c_i,
        c_dp,
        c_dp,
        c_dp,
        c_dp,
        c_dp,
        c_dp,
        c_dp,
    ]
    lib.cy50r1_vdffblend_c.restype = None

    lib.cy50r1_cloud_supersatcheck_c.argtypes = [
        c_i,
        c_i,
        c_d,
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
    lib.cy50r1_cloud_supersatcheck_c.restype = None

    lib.cy50r1_supsat_c.argtypes = [
        c_i,
        c_i,
        c_i,
        c_d,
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
        c_dp,
        c_dp,
    ]
    lib.cy50r1_supsat_c.restype = None

    lib.cy50r1_cloud_satadj_c.argtypes = [
        c_i,
        c_i,
        c_i,
        c_ip,
        c_i,
        c_d,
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
        c_dp,
        c_dp,
        c_dp,
    ]
    lib.cy50r1_cloud_satadj_c.restype = None
    return lib


def _ptr(arr: np.ndarray) -> Any:
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double))


def _f64(data: Any) -> np.ndarray:
    return np.ascontiguousarray(data, dtype=np.float64)


def _to_list(arr: np.ndarray) -> list[Any]:
    return np.asarray(arr, dtype=np.float64).tolist()


def _build_vdfvint_case(lib: ctypes.CDLL) -> dict[str, Any]:
    nlev, ncol = 5, 6
    z_col = np.array([500.0, 220.0, 120.0, 50.0, 10.0], dtype=np.float64)
    # Vary surface elevation / scale slightly per column to test boundary & out-of-range
    scales = np.array([1.0, 1.0, 0.5, 2.5, 0.08, 1.0], dtype=np.float64)
    geop = _f64(z_col[:, None] * scales[None, :] * RG)
    u = _f64(
        np.array(
            [
                [18.0, 14.0, 10.0, 6.0, 2.0],
                [-12.0, -9.0, -6.0, -3.0, -1.0],
                [8.5, 7.0, 5.5, 4.0, 2.5],
                [15.0, 12.0, 9.0, 6.0, 3.0],
                [4.0, 3.0, 2.0, 1.0, 0.5],
                [20.0, 16.0, 12.0, 8.0, 4.0],
            ]
        ).T
    )
    v = _f64(
        np.array(
            [
                [6.0, 5.0, 4.0, 3.0, 1.0],
                [9.0, 7.0, 5.0, 3.0, 1.5],
                [-4.5, -3.5, -2.5, -1.5, -0.5],
                [-2.0, -1.0, 0.0, 1.0, 2.0],
                [2.0, 1.5, 1.0, 0.5, 0.25],
                [-10.0, -8.0, -6.0, -4.0, -2.0],
            ]
        ).T
    )

    golden: dict[str, Any] = {}
    for label, pzz in (("h_10m", 10.0), ("h_100m", 100.0), ("h_260m", 260.0)):
        u_z = np.full(ncol, np.nan, dtype=np.float64)
        v_z = np.full(ncol, np.nan, dtype=np.float64)
        lib.cy50r1_vdfvint_c(
            ncol, nlev, _ptr(u), _ptr(v), _ptr(geop), float(pzz), _ptr(u_z), _ptr(v_z)
        )
        golden[label] = {"pzz": pzz, "u_z": _to_list(u_z), "v_z": _to_list(v_z)}

    return {
        "nlev": nlev,
        "ncol": ncol,
        "u": _to_list(u),
        "v": _to_list(v),
        "geopotential": _to_list(geop),
        "golden": golden,
    }


def _build_vdffblend_case(lib: ctypes.CDLL) -> dict[str, Any]:
    nlev, ncol = 5, 6
    z_col = np.array([350.0, 180.0, 80.0, 35.0, 12.0], dtype=np.float64)
    geop = _f64(z_col[:, None] * np.array([1.0, 1.0, 1.2, 0.8, 1.0, 1.0])[None, :] * RG)
    u = _f64(
        np.array(
            [
                [14.0, 11.0, 8.0, 5.0, 2.0],
                [-10.0, -8.0, -6.0, -4.0, -2.0],
                [6.0, 5.0, 4.0, 3.0, 1.5],
                [9.0, 7.0, 5.0, 3.5, 2.0],
                [0.0, 0.0, 0.0, 0.0, 0.0],
                [12.0, 10.0, 8.0, 6.0, 4.0],
            ]
        ).T
    )
    v = _f64(
        np.array(
            [
                [5.0, 4.0, 3.0, 2.0, 1.0],
                [8.0, 6.0, 4.0, 2.0, 1.0],
                [-3.0, -2.5, -2.0, -1.0, -0.5],
                [1.0, 0.5, 0.0, -0.5, -1.0],
                [0.0, 0.0, 0.0, 0.0, 0.0],
                [-6.0, -5.0, -4.0, -3.0, -2.0],
            ]
        ).T
    )
    pblend = _f64([40.0, 5.0, 12.0 * 1.2, 200.0, 20.0, 400.0])
    u_curr = _f64([0.6, -0.3, 0.0, 1.2, 0.0, -0.5])
    v_curr = _f64([-0.4, 0.5, 0.0, -0.8, 0.0, 0.25])
    zeros = np.zeros(ncol, dtype=np.float64)

    fb_with_curr = np.full(ncol, np.nan, dtype=np.float64)
    fb_no_curr = np.full(ncol, np.nan, dtype=np.float64)
    lib.cy50r1_vdffblend_c(
        ncol,
        nlev,
        _ptr(u),
        _ptr(v),
        _ptr(geop),
        _ptr(u_curr),
        _ptr(v_curr),
        _ptr(pblend),
        _ptr(fb_with_curr),
    )
    lib.cy50r1_vdffblend_c(
        ncol,
        nlev,
        _ptr(u),
        _ptr(v),
        _ptr(geop),
        _ptr(zeros),
        _ptr(zeros),
        _ptr(pblend),
        _ptr(fb_no_curr),
    )
    return {
        "nlev": nlev,
        "ncol": ncol,
        "u": _to_list(u),
        "v": _to_list(v),
        "geopotential": _to_list(geop),
        "blending_height": _to_list(pblend),
        "u_curr": _to_list(u_curr),
        "v_curr": _to_list(v_curr),
        "golden_with_currents": _to_list(fb_with_curr),
        "golden_zero_currents": _to_list(fb_no_curr),
    }


def _build_cloud_supersatcheck_case(lib: ctypes.CDLL) -> dict[str, Any]:
    t = _f64([285.0, 280.0, 273.16, 260.0, 245.0, 236.0, 220.0, 150.0])
    q = _f64([0.002, 0.012, 0.008, 0.004, 0.0018, 0.0006, 0.00025, 0.00005])
    a = _f64([0.1, 0.3, 0.0, 0.25, 0.5, 0.75, 0.2, 1.0])
    p = _f64([92000.0, 90000.0, 80000.0, 65000.0, 50000.0, 38000.0, 25000.0, 15000.0])
    ps = _f64([101325.0] * 8)
    dt = 900.0
    n = len(t)

    golden: dict[str, Any] = {}
    for kft in (1, 2, 3):
        t_adj = np.empty(n, dtype=np.float64)
        q_adj = np.empty(n, dtype=np.float64)
        a_adj = np.empty(n, dtype=np.float64)
        ql_adj = np.empty(n, dtype=np.float64)
        qi_adj = np.empty(n, dtype=np.float64)
        lib.cy50r1_cloud_supersatcheck_c(
            n,
            kft,
            dt,
            _ptr(t),
            _ptr(q),
            _ptr(a),
            _ptr(p),
            _ptr(ps),
            _ptr(t_adj),
            _ptr(q_adj),
            _ptr(a_adj),
            _ptr(ql_adj),
            _ptr(qi_adj),
        )
        golden[f"kftliqice_{kft}"] = {
            "t_adj": _to_list(t_adj),
            "q_adj": _to_list(q_adj),
            "a_adj": _to_list(a_adj),
            "ql_adj": _to_list(ql_adj),
            "qi_adj": _to_list(qi_adj),
        }

    return {
        "dt": dt,
        "t": _to_list(t),
        "q": _to_list(q),
        "a": _to_list(a),
        "p": _to_list(p),
        "ps": _to_list(ps),
        "golden": golden,
    }


def _build_supsat_case(lib: ctypes.CDLL) -> dict[str, Any]:
    nlev, ncol = 6, 4
    dt = 900.0
    p = _f64(
        np.array(
            [
                [15000.0, 18000.0, 20000.0, 12000.0],
                [28000.0, 30000.0, 32000.0, 25000.0],
                [45000.0, 48000.0, 50000.0, 42000.0],
                [65000.0, 68000.0, 70000.0, 62000.0],
                [85000.0, 87000.0, 88000.0, 82000.0],
                [98000.0, 99000.0, 99500.0, 96000.0],
            ]
        )
    )
    p_h = _f64(
        np.array(
            [
                [5000.0, 6000.0, 7000.0, 4000.0],
                [21000.0, 24000.0, 26000.0, 18000.0],
                [36000.0, 39000.0, 41000.0, 33000.0],
                [55000.0, 58000.0, 60000.0, 52000.0],
                [75000.0, 77500.0, 79000.0, 72000.0],
                [92000.0, 93500.0, 94000.0, 89000.0],
                [101325.0, 101000.0, 100500.0, 99000.0],
            ]
        )
    )
    t = _f64(
        np.array(
            [
                [215.0, 218.0, 222.0, 212.0],
                [232.0, 236.0, 240.0, 228.0],
                [252.0, 255.0, 258.0, 248.0],
                [268.0, 271.0, 274.0, 265.0],
                [282.0, 285.0, 287.0, 279.0],
                [291.0, 293.0, 295.0, 289.0],
            ]
        )
    )
    q = _f64(
        np.array(
            [
                [0.0002, 0.0003, 0.0001, 0.00025],
                [0.0005, 0.0008, 0.0004, 0.0007],
                [0.0022, 0.0025, 0.0012, 0.0028],
                [0.0048, 0.0052, 0.0030, 0.0055],
                [0.0110, 0.0125, 0.0060, 0.0105],
                [0.0160, 0.0170, 0.0100, 0.0155],
            ]
        )
    )
    a = _f64(
        np.array(
            [
                [0.1, 0.3, 0.0, 0.2],
                [0.2, 0.5, 0.1, 0.4],
                [0.3, 0.6, 0.2, 0.7],
                [0.4, 0.7, 0.3, 0.8],
                [0.2, 0.5, 0.4, 0.6],
                [0.1, 0.2, 0.0, 0.3],
            ]
        )
    )
    pcen_t = _f64(np.full((nlev, ncol), -1.5e-4))
    pcen_q = _f64(np.full((nlev, ncol), 4.0e-7))
    pcen_a = _f64(np.full((nlev, ncol), 2.0e-5))
    pten_t_in = _f64(np.full((nlev, ncol), -0.5e-4))
    pten_q_in = _f64(np.full((nlev, ncol), 2.0e-7))
    pten_a_in = _f64(np.full((nlev, ncol), 1.0e-5))
    pten_ql_in = _f64(np.full((nlev, ncol), 1.0e-8))
    pten_qi_in = _f64(np.full((nlev, ncol), 0.5e-8))

    golden: dict[str, Any] = {}
    for ncldtop in (1, 2):
        ot = pten_t_in.copy()
        oq = pten_q_in.copy()
        oa = pten_a_in.copy()
        ol = pten_ql_in.copy()
        oi = pten_qi_in.copy()
        lib.cy50r1_supsat_c(
            ncol,
            nlev,
            ncldtop,
            dt,
            _ptr(t),
            _ptr(q),
            _ptr(a),
            _ptr(p),
            _ptr(p_h),
            _ptr(pcen_t),
            _ptr(pcen_q),
            _ptr(pcen_a),
            _ptr(ot),
            _ptr(oq),
            _ptr(oa),
            _ptr(ol),
            _ptr(oi),
        )
        golden[f"ncldtop_{ncldtop}"] = {
            "ncldtop": ncldtop,
            "ptent": _to_list(ot),
            "ptenq": _to_list(oq),
            "ptena": _to_list(oa),
            "ptenql": _to_list(ol),
            "ptenqi": _to_list(oi),
        }

    return {
        "nlev": nlev,
        "ncol": ncol,
        "dt": dt,
        "t": _to_list(t),
        "q": _to_list(q),
        "a": _to_list(a),
        "p": _to_list(p),
        "p_h": _to_list(p_h),
        "pcen_t": _to_list(pcen_t),
        "pcen_q": _to_list(pcen_q),
        "pcen_a": _to_list(pcen_a),
        "pten_t_in": _to_list(pten_t_in),
        "pten_q_in": _to_list(pten_q_in),
        "pten_a_in": _to_list(pten_a_in),
        "pten_ql_in": _to_list(pten_ql_in),
        "pten_qi_in": _to_list(pten_qi_in),
        "golden": golden,
    }


def _build_cloud_satadj_case(lib: ctypes.CDLL) -> dict[str, Any]:
    nlev, ncol = 6, 4
    dt = 900.0
    p = _f64(
        np.array(
            [
                [15000.0, 18000.0, 20000.0, 12000.0],
                [28000.0, 30000.0, 32000.0, 25000.0],
                [45000.0, 48000.0, 50000.0, 42000.0],
                [65000.0, 68000.0, 70000.0, 62000.0],
                [85000.0, 87000.0, 88000.0, 82000.0],
                [97000.0, 98000.0, 98500.0, 95000.0],
            ]
        )
    )
    p_h = _f64(
        np.array(
            [
                [5000.0, 6000.0, 7000.0, 4000.0],
                [21000.0, 24000.0, 26000.0, 18000.0],
                [36000.0, 39000.0, 41000.0, 33000.0],
                [55000.0, 58000.0, 60000.0, 52000.0],
                [75000.0, 77500.0, 79000.0, 72000.0],
                [92000.0, 93500.0, 94000.0, 89000.0],
                [101325.0, 101000.0, 100500.0, 99000.0],
            ]
        )
    )
    t = _f64(
        np.array(
            [
                [215.0, 220.0, 225.0, 212.0],
                [232.0, 236.0, 242.0, 228.0],
                [252.0, 255.0, 260.0, 248.0],
                [268.0, 272.0, 276.0, 264.0],
                [281.0, 284.0, 286.0, 278.0],
                [290.0, 292.0, 294.0, 287.0],
            ]
        )
    )
    q = _f64(
        np.array(
            [
                [0.00015, 0.0002, 0.00008, 0.00018],
                [0.00045, 0.0006, 0.0003, 0.0005],
                [0.0019, 0.0021, 0.0010, 0.0023],
                [0.0044, 0.0049, 0.0022, 0.0047],
                [0.0102, 0.0110, 0.0055, 0.0095],
                [0.0145, 0.0158, 0.0090, 0.0138],
            ]
        )
    )
    a = _f64(
        np.array(
            [
                [0.15, 0.4, 0.05, 0.25],
                [0.25, 0.6, 0.2, 0.5],
                [0.35, 0.7, 0.3, 0.75],
                [0.45, 0.8, 0.4, 0.85],
                [0.3, 0.5, 0.5, 0.65],
                [0.2, 0.3, 0.25, 0.4],
            ]
        )
    )
    ql = _f64(
        np.array(
            [
                [0.0, 0.0, 0.0, 0.0],
                [0.0, 1.0e-5, 0.0, 0.0],
                [8.0e-5, 1.2e-4, 5.0e-5, 1.0e-4],
                [1.8e-4, 2.5e-4, 8.0e-5, 2.0e-4],
                [3.0e-4, 3.5e-4, 1.5e-4, 2.5e-4],
                [2.0e-4, 1.0e-4, 5.0e-5, 1.2e-4],
            ]
        )
    )
    qi = _f64(
        np.array(
            [
                [5.0e-5, 8.0e-5, 2.0e-5, 6.0e-5],
                [9.0e-5, 1.2e-4, 4.0e-5, 1.0e-4],
                [1.0e-4, 1.5e-4, 6.0e-5, 1.2e-4],
                [4.0e-5, 2.0e-5, 1.0e-5, 5.0e-5],
                [0.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 0.0],
            ]
        )
    )
    cml_t = _f64(np.full((nlev, ncol), -4.0e-5))
    cml_q = _f64(np.full((nlev, ncol), 1.5e-7))
    cml_a = _f64(np.full((nlev, ncol), 1.0e-5))
    cml_l = _f64(np.full((nlev, ncol), 2.0e-8))
    cml_i = _f64(np.full((nlev, ncol), 1.0e-8))
    hrsw = _f64(np.full((nlev, ncol), 1.2e-5))
    hrlw = _f64(np.full((nlev, ncol), -2.5e-5))
    vdf_t = _f64(np.full((nlev, ncol), -3.0e-5))
    vdf_q = _f64(np.full((nlev, ncol), 2.0e-7))
    # Alternate ascent (negative omega) and subsidence (positive omega)
    vervel = _f64(
        np.array(
            [
                [-0.15, -0.30, 0.25, -0.40],
                [-0.35, -0.60, 0.45, -0.55],
                [-0.50, -0.80, 0.65, -0.75],
                [-0.60, -0.90, 0.80, -0.85],
                [-0.45, -0.70, 0.55, -0.65],
                [-0.25, -0.40, 0.30, -0.35],
            ]
        )
    )
    ludeli = np.zeros((4, nlev, ncol), dtype=np.float64)
    ludeli[2, :, :] = 1.5e-5
    ludeli[3, :, :] = -2.0e-2
    ludeli = _f64(ludeli)

    ktype = np.zeros(ncol, dtype=np.int32)
    zeros = _f64(np.zeros((nlev, ncol)))

    golden: dict[str, Any] = {}
    for ncldtop in (1, 2):
        ot = np.empty((nlev, ncol), dtype=np.float64)
        oq = np.empty((nlev, ncol), dtype=np.float64)
        oa = np.empty((nlev, ncol), dtype=np.float64)
        ol = np.empty((nlev, ncol), dtype=np.float64)
        oi = np.empty((nlev, ncol), dtype=np.float64)
        lib.cy50r1_cloud_satadj_c(
            ncol,
            nlev,
            ncldtop,
            ktype.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
            0,
            dt,
            _ptr(p),
            _ptr(p_h),
            _ptr(t),
            _ptr(q),
            _ptr(a),
            _ptr(ql),
            _ptr(qi),
            _ptr(cml_t),
            _ptr(cml_q),
            _ptr(cml_a),
            _ptr(cml_l),
            _ptr(cml_i),
            _ptr(hrsw),
            _ptr(hrlw),
            _ptr(vdf_t),
            _ptr(vdf_q),
            _ptr(zeros),
            _ptr(zeros),
            _ptr(ludeli),
            _ptr(vervel),
            _ptr(ot),
            _ptr(oq),
            _ptr(oa),
            _ptr(ol),
            _ptr(oi),
        )
        golden[f"ncldtop_{ncldtop}"] = {
            "ncldtop": ncldtop,
            "ptend_loc_t": _to_list(ot),
            "ptend_loc_q": _to_list(oq),
            "ptend_loc_a": _to_list(oa),
            "ptend_loc_l": _to_list(ol),
            "ptend_loc_i": _to_list(oi),
        }

    return {
        "nlev": nlev,
        "ncol": ncol,
        "dt": dt,
        "p": _to_list(p),
        "p_h": _to_list(p_h),
        "t": _to_list(t),
        "q": _to_list(q),
        "a": _to_list(a),
        "ql": _to_list(ql),
        "qi": _to_list(qi),
        "cml_t": _to_list(cml_t),
        "cml_q": _to_list(cml_q),
        "cml_a": _to_list(cml_a),
        "cml_l": _to_list(cml_l),
        "cml_i": _to_list(cml_i),
        "hrsw": _to_list(hrsw),
        "hrlw": _to_list(hrlw),
        "vdf_t": _to_list(vdf_t),
        "vdf_q": _to_list(vdf_q),
        "ludeli_q": _to_list(ludeli[2]),
        "ludeli_t": _to_list(ludeli[3]),
        "vervel": _to_list(vervel),
        "golden": golden,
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
            "routine_or_api": "VDFVINT,VDFFBLEND,CLOUD_SUPERSATCHECK,SUPSAT,CLOUD_SATADJ",
            "compiler_or_env": compiler_or_env,
            "generated_by": "tools/golden_drivers/gen_openifs_cy50r1_supersat_blending.py",
            "precision": "f64",
        },
        "cases": {
            "vdfvint": _build_vdfvint_case(lib),
            "vdffblend": _build_vdffblend_case(lib),
            "cloud_supersatcheck": _build_cloud_supersatcheck_case(lib),
            "supsat": _build_supsat_case(lib),
            "cloud_satadj": _build_cloud_satadj_case(lib),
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
        prefix="cy50r1_sb_", ignore_cleanup_errors=True
    ) as tmp:
        tmp_path = pathlib.Path(tmp)
        openifs_root = args.openifs_dir or (tmp_path / "openifs")
        if args.openifs_dir is None:
            fetch_upstream_tree(openifs_root)
        so_path = _compile_shared(openifs_root, tmp_path / "build", fc=args.fc)
        lib = _bind_library(so_path)
        payload = _build_fixture(lib, compiler_or_env=_compiler_id(args.fc))

    out_path = args.out_dir / "openifs_cy50r1_supersat_blending_v1.json"
    write_golden_fixture(out_path, payload)
    print(f"Wrote {out_path} ({out_path.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
