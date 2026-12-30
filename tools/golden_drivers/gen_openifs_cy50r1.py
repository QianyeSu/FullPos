#!/usr/bin/env python3
"""Generate version-pinned official OpenIFS CY50R1 Golden Reference fixtures.

Compiles unmodified OpenIFS CY50R1 routines (TROPLEV, FPEDRD_LL, LAQMLIMITER,
FPICING, VDFEXCU) plus SUEDRD and SUVDFS setup routines together with
``openifs_cy50r1_shim.F90`` inside a temporary build directory, executes all
diagnostic cases, and emits ``tests/fixtures/golden/openifs_cy50r1_upgrades_v1.json``.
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
SHIM_PATH = DRIVER_DIR / "openifs_cy50r1_shim.F90"
DEFAULT_OUT_DIR = REPO_ROOT / "tests" / "fixtures" / "golden"

UPSTREAM_PARKIND = "ifs-source/surf/offline/driver/parkind1.F90"

UPSTREAM_MODULE_SRCS: tuple[str, ...] = (
    "ifs-source/ifsaux/module/yos_nampars1.F90",
    "ifs-source/arpifs/module/yomdyncore.F90",
    "ifs-source/arpifs/module/yomcst.F90",
    "ifs-source/arpifs/module/parphy.F90",
    "ifs-source/arpifs/module/yoephy.F90",
    "ifs-source/arpifs/module/yoegwd.F90",
    "ifs-source/arpifs/module/yoevdfs.F90",
    "ifs-source/arpifs/module/types_fpcat.F90",
    "ifs-source/arpifs/module/yomcver.F90",
    "ifs-source/arpifs/module/yomvert.F90",
)

UPSTREAM_PHYSICS_SRCS: tuple[str, ...] = (
    "ifs-source/arpifs/phys_ec/suvdfs.F90",
    "ifs-source/arpifs/setup/suedrd.F90",
    "ifs-source/arpifs/pp_obs/troplev.F90",
    "ifs-source/arpifs/pp_obs/fpedrd_ll.F90",
    "ifs-source/arpifs/interpol/laqmlimiter.F90",
    "ifs-source/arpifs/fullpos/fpicing.F90",
    "ifs-source/arpifs/phys_ec/vdfexcu.F90",
)

UPSTREAM_HEADERS: tuple[str, ...] = (
    "ifs-source/arpifs/function/fcttrm.func.h",
    "ifs-source/arpifs/function/fcvdfs.func.h",
    "ifs-source/arpifs/namelist/namcver.nam.h",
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
CP_D = 3.5 * _RD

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

_TROPLEV_INTFB_H = """\
INTERFACE
SUBROUTINE TROPLEV(KPROMA, KSTART, KPROF, KFLEV, KTROPTYPE, PT, PQ, PRESF, KLTROP)
USE PARKIND1, ONLY : JPIM, JPRB
INTEGER(KIND=JPIM), INTENT(IN) :: KPROMA, KSTART, KPROF, KFLEV, KTROPTYPE
REAL(KIND=JPRB), INTENT(IN) :: PT(KPROMA, KFLEV), PQ(KPROMA, KFLEV), PRESF(KPROMA, KFLEV)
INTEGER(KIND=JPIM), INTENT(OUT) :: KLTROP(KPROMA)
END SUBROUTINE TROPLEV
END INTERFACE
"""


def fetch_upstream_tree(dest_root: pathlib.Path) -> None:
    """Download the pinned CY50R1 upstream files directly without proxy."""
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


def _compile_cy50r1_shared(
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
    marker = "! === SPLIT_CY50R1_WRAPPERS ==="
    if shim_text.count(marker) != 1:
        raise ValueError(f"Expected single {marker!r} marker in {SHIM_PATH}")
    stubs_src_text, wrappers_src_text = shim_text.split(marker, maxsplit=1)

    build_dir.mkdir(parents=True, exist_ok=True)
    stubs_src = build_dir / "cy50r1_stubs.F90"
    wrappers_src = build_dir / "cy50r1_wrappers.F90"
    stubs_src.write_text(stubs_src_text, encoding="utf-8")
    wrappers_src.write_text(wrappers_src_text, encoding="utf-8")

    gen_inc_dir = build_dir / "include"
    gen_inc_dir.mkdir(parents=True, exist_ok=True)
    (gen_inc_dir / "abor1.intfb.h").write_text(_ABOR1_INTFB_H, encoding="utf-8")
    (gen_inc_dir / "posnam.intfb.h").write_text(_POSNAM_INTFB_H, encoding="utf-8")
    (gen_inc_dir / "troplev.intfb.h").write_text(_TROPLEV_INTFB_H, encoding="utf-8")

    mod_dir = build_dir / "mod"
    obj_dir = build_dir / "obj"
    mod_dir.mkdir(parents=True, exist_ok=True)
    obj_dir.mkdir(parents=True, exist_ok=True)

    include_dirs = [
        gen_inc_dir,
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

    so_path = build_dir / "libopenifs_cy50r1_golden.so"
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
    c_d = ctypes.c_double

    lib.cy50r1_init_constants_c.argtypes = []
    lib.cy50r1_troplev_c.argtypes = [
        c_i,
        c_i,
        c_i,
        c_dp,
        c_dp,
        c_dp,
        c_ip,
    ]
    lib.cy50r1_fpedrd_ll_c.argtypes = [
        c_i,
        c_i,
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
    ]
    lib.cy50r1_laqmlimiter_c.argtypes = [
        c_i,
        c_i,
        c_i,
        c_i,
        c_i,
        c_i,
        c_dp,
        c_ip,
        c_dp,
        c_dp,
    ]
    lib.cy50r1_fpicing_c.argtypes = [
        c_i,
        c_i,
        c_i,
        c_dp,
        c_dp,
        c_dp,
    ]
    lib.cy50r1_vdfexcu_c.argtypes = [
        c_i,
        c_i,
        c_i,
        c_i,
        c_d,
        c_d,
        c_d,
        c_ip,
        c_ip,
        c_ip,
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
        c_ip,
    ]

    lib.cy50r1_init_constants_c()
    return lib


def _f64(arr: Any) -> np.ndarray:
    return np.ascontiguousarray(arr, dtype=np.float64)


def _i32(arr: Any) -> np.ndarray:
    return np.ascontiguousarray(arr, dtype=np.int32)


def _ptr_f64(arr: np.ndarray) -> Any:
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double))


def _ptr_i32(arr: np.ndarray) -> Any:
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int))


def _build_troplev_cases(lib: ctypes.CDLL) -> dict[str, Any]:
    # 6 columns x 44 levels (L60/L137-like UTLS resolution ~350-600 m across 70-500 hPa):
    # Col 0: Polar winter (low tropopause ~300 hPa)
    # Col 1: Mid-latitude standard (tropopause ~220 hPa)
    # Col 2: Tropical high cold-point (tropopause ~100 hPa)
    # Col 3: Tropical double-tropopause (thin ~260 hPa inversion < 2 km deep, true tropopause ~105 hPa)
    # Col 4: Moist tropospheric inversion (stability hit at ~250 hPa where q > 3e-6, but q_below <= 5e-6)
    # Col 5: Fallback column (steep cooling everywhere in 70-500 hPa -> hits PRESF > 5e4 fallback)
    p_1d = np.array(
        [
            1000.0,
            2000.0,
            3500.0,
            5000.0,
            6500.0,
            7200.0,
            8000.0,
            8800.0,
            9500.0,
            10200.0,
            11000.0,
            12000.0,
            13000.0,
            14200.0,
            15500.0,
            17000.0,
            18500.0,
            20000.0,
            21500.0,
            23000.0,
            24500.0,
            26000.0,
            27500.0,
            29000.0,
            30500.0,
            32500.0,
            35000.0,
            37500.0,
            40000.0,
            43000.0,
            46000.0,
            49000.0,
            52000.0,
            56000.0,
            60000.0,
            65000.0,
            70000.0,
            76000.0,
            82000.0,
            88000.0,
            92000.0,
            95500.0,
            98000.0,
            100000.0,
        ],
        dtype=np.float64,
    )
    nlev = int(p_1d.size)
    ncol = 6
    presf = _f64(np.repeat(p_1d[:, None], ncol, axis=1))
    z_approx = -7300.0 * np.log(p_1d / 100_000.0)

    t = np.zeros((nlev, ncol), dtype=np.float64)
    q = np.zeros((nlev, ncol), dtype=np.float64)

    # Col 0: Polar (tropopause at ~30,500 Pa, z ~ 8.7 km)
    z0 = 8650.0
    t[:, 0] = np.where(
        z_approx <= z0, 270.0 - 0.0068 * z_approx, 211.0 + 0.0012 * (z_approx - z0)
    )
    q[:, 0] = np.where(p_1d >= 30500.0, 1.2e-5 * (p_1d / 30500.0) ** 3, 1.5e-6)

    # Col 1: Mid-latitude (tropopause at ~21,500 Pa, z ~ 11.2 km)
    z1 = 11200.0
    t[:, 1] = np.where(
        z_approx <= z1, 288.0 - 0.0067 * z_approx, 213.0 + 0.0018 * (z_approx - z1)
    )
    q[:, 1] = np.where(p_1d >= 21500.0, 1.5e-5 * (p_1d / 21500.0) ** 3, 1.8e-6)

    # Col 2: Tropical high (tropopause at ~10,200 Pa, z ~ 16.7 km)
    z2 = 16650.0
    t[:, 2] = np.where(
        z_approx <= z2, 302.0 - 0.0066 * z_approx, 192.0 + 0.0032 * (z_approx - z2)
    )
    q[:, 2] = np.where(p_1d >= 10200.0, 1.0e-5 * (p_1d / 10200.0) ** 3, 1.2e-6)

    # Col 3: Tropical double-tropopause:
    # - Thick (>= 2 km) isothermal/weakly stable lower tropopause layer at ~215-260 hPa
    #   followed by renewed steep cooling (-7.5 K/km) up to ~102 hPa, then stratospheric warming.
    # - Top-down stability (KTROPTYPE=1) finds upper tropopause (~102 hPa);
    #   bottom-up WMO (KTROPTYPE=4) stops at the >=2 km lower tropopause (~260 hPa);
    #   humidity (KTROPTYPE=2) triggers at ~142 hPa.
    t[:, 3] = 301.0 - 0.0068 * z_approx
    # Isothermal shelf between 26,000 Pa and 17,000 Pa (~10.2 km to ~13.3 km, > 2 km thick)
    mask_shelf = (p_1d <= 26000.0) & (p_1d >= 17000.0)
    t_shelf = 301.0 - 0.0068 * z_approx[p_1d == 26000.0][0]
    t[mask_shelf, 3] = t_shelf
    # Above 17,000 Pa up to 10,200 Pa: resume steep cooling (-7.5 K/km), then warm above 10,200 Pa
    mask_mid = (p_1d < 17000.0) & (p_1d >= 10200.0)
    z_170 = z_approx[p_1d == 17000.0][0]
    t[mask_mid, 3] = t_shelf - 0.0075 * (z_approx[mask_mid] - z_170)
    mask_strat3 = p_1d < 10200.0
    z_102 = z_approx[p_1d == 10200.0][0]
    t_102 = t_shelf - 0.0075 * (z_102 - z_170)
    t[mask_strat3, 3] = t_102 + 0.0030 * (z_approx[mask_strat3] - z_102)
    q[:, 3] = np.where(p_1d >= 14200.0, 1.4e-5 * (p_1d / 14200.0) ** 2.5, 1.4e-6)

    # Col 4: Divergent KTROPTYPE=1, 2, 3 column:
    # - Upper stability hit at ~200 hPa where q = 2.0e-6 (dry, so KTROPTYPE=2,3 skip it)
    # - Moist layer around ~260 hPa where q = 4.2e-6 (>3e-6) and q(k+2) = 5.5e-6 (>5e-6),
    #   so KTROPTYPE=2 triggers at ~260 hPa while ZSTAB <= RKAPPA there
    # - Lower stability + moist layer around ~325 hPa where ZSTAB > RKAPPA and q(600m below) > 5e-6,
    #   so KTROPTYPE=3 triggers at ~325 hPa (distinct from both KTROPTYPE=1 and KTROPTYPE=2!).
    t[:, 4] = 288.0 - 0.0062 * z_approx
    # Above 20,000 Pa: warm stratosphere (stability tropopause at 20,000 Pa)
    z_200 = z_approx[p_1d == 20000.0][0]
    t[p_1d < 20000.0, 4] = (288.0 - 0.0062 * z_200) + 0.0018 * (
        z_approx[p_1d < 20000.0] - z_200
    )
    # Steep tropospheric lapse below 32,500 Pa so ZSTAB > RKAPPA at 32,500 Pa
    z_325 = z_approx[p_1d == 32500.0][0]
    t_325 = 288.0 - 0.0062 * z_325
    t[p_1d > 32500.0, 4] = t_325 - 0.0085 * (z_approx[p_1d > 32500.0] - z_325)
    q[:, 4] = np.where(p_1d >= 26000.0, 4.2e-6 * (p_1d / 26000.0) ** 2.2, 2.0e-6)

    # Col 5: Fallback column (-3.0 K/km everywhere -> ZSTAB < RKAPPA AND ZDTDZ <= -2 K/km; dry q=1e-6)
    # Triggers PRESF > 5e4 fallback (KLTROP = JLEV - 1 = 32) across all 4 KTROPTYPE modes.
    t[:, 5] = 285.0 - 0.0030 * z_approx
    q[:, 5] = np.full(nlev, 1.0e-6)

    t = _f64(t)
    q = _f64(q)

    golden: dict[str, list[int]] = {}
    for ktroptype in (1, 2, 3, 4):
        kltrop = _i32(np.zeros(ncol))
        lib.cy50r1_troplev_c(
            ncol,
            nlev,
            ktroptype,
            _ptr_f64(t),
            _ptr_f64(q),
            _ptr_f64(presf),
            _ptr_i32(kltrop),
        )
        golden[f"ktroptype_{ktroptype}"] = kltrop.tolist()

    return {
        "nlev": nlev,
        "ncol": ncol,
        "t": t.tolist(),
        "q": q.tolist(),
        "presf": presf.tolist(),
        "golden": golden,
    }


def _build_fpedrd_ll_cases(lib: ctypes.CDLL) -> dict[str, Any]:
    # 8 height levels (< 3010 m and >= 3010 m including exact 3010.0 m boundary) x 4 columns:
    # Col 0: zero/calm
    # Col 1: moderate turbulence
    # Col 2: strong shear/convective
    # Col 3: negative values testing MAX(PF, 0.0) clamping mixed with positive values
    pxlev = _f64([50.0, 300.0, 1000.0, 2500.0, 3009.9, 3010.0, 3500.0, 5000.0])
    nlev = int(pxlev.size)
    ncol = 4

    wnd = _f64(
        [
            [0.0, 8.0, 22.0, -2.0],
            [0.0, 10.5, 26.0, 6.0],
            [0.0, 12.0, 30.0, -0.5],
            [0.0, 13.5, 34.0, 11.0],
            [0.0, 14.0, 36.0, 12.5],
            [0.0, 15.0, 38.0, 14.0],
            [0.0, 16.0, 40.0, 15.0],
            [0.0, 18.0, 42.0, 16.0],
        ]
    )
    edr = _f64(
        [
            [0.0, 0.05, 0.35, 0.04],
            [0.0, 0.08, 0.45, -0.10],
            [0.0, 0.12, 0.55, 0.09],
            [0.0, 0.16, 0.65, 0.12],
            [0.0, 0.20, 0.80, -0.02],
            [0.0, 0.22, 0.85, 0.18],
            [0.0, 0.25, 0.90, 0.20],
            [0.0, 0.30, 0.95, 0.25],
        ]
    )
    tke = _f64(
        [
            [0.0, 0.20, 2.00, 0.15],
            [0.0, 0.45, 3.10, 0.30],
            [0.0, 0.80, 4.20, -0.50],
            [0.0, 1.20, 5.40, 0.60],
            [0.0, 1.50, 6.00, 0.75],
            [0.0, 1.60, 6.20, 0.80],
            [0.0, 1.80, 6.50, 0.90],
            [0.0, 2.00, 7.00, 1.00],
        ]
    )

    configs = (
        ("default_H", 1, 1, 1, 1, 1),
        ("default_P", 0, 1, 1, 1, 1),
        ("wnd_only_H", 1, 1, 0, 0, 1),
        ("no_convert_H", 1, 1, 1, 1, 0),
    )
    golden: dict[str, list[list[float]]] = {}
    for label, is_h, c_wnd, c_edr, c_tke, conv in configs:
        pedrdc = _f64(np.zeros((nlev, ncol)))
        lib.cy50r1_fpedrd_ll_c(
            ncol,
            nlev,
            is_h,
            c_wnd,
            c_edr,
            c_tke,
            conv,
            _ptr_f64(pxlev),
            _ptr_f64(tke),
            _ptr_f64(wnd),
            _ptr_f64(edr),
            _ptr_f64(pedrdc),
        )
        golden[label] = pedrdc.tolist()

    return {
        "nlev": nlev,
        "ncol": ncol,
        "pxlev": pxlev.tolist(),
        "wnd": wnd.tolist(),
        "edr": edr.tolist(),
        "tke": tke.tolist(),
        "golden": golden,
    }


def _run_laqmlimiter_grid(
    lib: ctypes.CDLL,
    vetah: np.ndarray,
    pxf_in: np.ndarray,
    stencil_8: np.ndarray,
) -> dict[str, Any]:
    # stencil_8 has shape (nlev, ncol, 8) -> maps directly to disjoint PXSL cells
    nlev, ncol = pxf_in.shape
    assert vetah.size == nlev + 1
    assert stencil_8.shape == (nlev, ncol, 8)

    kslb1 = 2 * nlev * ncol + 4
    kfldn = 1
    kfldx = 5
    pxsl = np.zeros(kslb1 * (kfldx - kfldn + 1), dtype=np.float64)
    kl0 = np.zeros((4, nlev, ncol), dtype=np.int32)

    for k in range(nlev):
        for j in range(ncol):
            base1 = 2 * (k * ncol + j)
            kl0[1, k, j] = base1
            kl0[2, k, j] = base1 + 2 * kslb1
            s = stencil_8[k, j]
            pxsl[base1 + kslb1] = s[0]  # ZF111
            pxsl[base1 + 1 + kslb1] = s[1]  # ZF211
            pxsl[base1 + 2 * kslb1] = s[2]  # ZF112
            pxsl[base1 + 1 + 2 * kslb1] = s[3]  # ZF212
            pxsl[base1 + 3 * kslb1] = s[4]  # ZF121
            pxsl[base1 + 1 + 3 * kslb1] = s[5]  # ZF221
            pxsl[base1 + 4 * kslb1] = s[6]  # ZF122
            pxsl[base1 + 1 + 4 * kslb1] = s[7]  # ZF222

    kl0 = _i32(kl0)
    pxsl = _f64(pxsl)
    vetah = _f64(vetah)
    zmin = _f64(np.min(stencil_8, axis=2))
    zmax = _f64(np.max(stencil_8, axis=2))

    golden: dict[str, list[list[float]]] = {}
    for ldqm3dcons, label in ((0, "ldqm3dcons_false"), (1, "ldqm3dcons_true")):
        pxf = _f64(pxf_in.copy())
        lib.cy50r1_laqmlimiter_c(
            ncol,
            nlev,
            kslb1,
            kfldn,
            kfldx,
            ldqm3dcons,
            _ptr_f64(vetah),
            _ptr_i32(kl0),
            _ptr_f64(pxsl),
            _ptr_f64(pxf),
        )
        golden[label] = pxf.tolist()

    return {
        "nlev": nlev,
        "ncol": ncol,
        "vetah": vetah.tolist(),
        "pxf": pxf_in.tolist(),
        "zmin": zmin.tolist(),
        "zmax": zmax.tolist(),
        "golden": golden,
    }


def _build_laqmlimiter_cases(lib: ctypes.CDLL) -> dict[str, Any]:
    # Case 1: Heterogeneous L137-like VETAH grid (12 levels x 5 columns)
    vetah_het = np.array(
        [
            0.0,
            0.004,
            0.012,
            0.028,
            0.058,
            0.110,
            0.190,
            0.310,
            0.460,
            0.620,
            0.770,
            0.900,
            1.0,
        ],
        dtype=np.float64,
    )
    nlev, ncol = 12, 5
    zmin = np.full((nlev, ncol), 1.0, dtype=np.float64)
    zmax = np.full((nlev, ncol), 5.0, dtype=np.float64)
    for k in range(nlev):
        zmin[k, :] += 0.1 * k
        zmax[k, :] += 0.1 * k

    pxf = 0.5 * (zmin + zmax)
    # Col 0: positive surplus overshoot at top levels, absorbed by lower headroom
    pxf[1, 0] = zmax[1, 0] + 1.4
    pxf[2, 0] = zmax[2, 0] + 0.8
    pxf[4, 0] = zmax[4, 0] - 1.2
    # Col 1: negative deficit undershoot at upper levels, absorbed by lower headroom
    pxf[2, 1] = zmin[2, 1] - 1.6
    pxf[3, 1] = zmin[3, 1] - 0.9
    pxf[6, 1] = zmin[6, 1] + 1.5
    # Col 2: alternating surplus and deficit
    pxf[1, 2] = zmax[1, 2] + 1.1
    pxf[3, 2] = zmin[3, 2] - 2.2
    pxf[7, 2] = zmax[7, 2] + 0.9
    pxf[9, 2] = zmin[9, 2] + 1.0
    # Col 3: boundary saturation all the way down to bottom level (k = nlev - 1)
    pxf[:, 3] = zmax[:, 3] + 0.5
    # Col 4: strictly within [zmin, zmax] everywhere

    rng = np.random.default_rng(501)
    stencil_het = np.empty((nlev, ncol, 8), dtype=np.float64)
    for k in range(nlev):
        for j in range(ncol):
            pts = rng.uniform(zmin[k, j], zmax[k, j], size=8)
            pts[0] = zmin[k, j]
            pts[7] = zmax[k, j]
            stencil_het[k, j] = pts

    # Case 2: Uniform VETAH grid (6 levels x 3 columns)
    vetah_uni = np.linspace(0.0, 1.0, 7, dtype=np.float64)
    nlev_u, ncol_u = 6, 3
    zmin_u = np.full((nlev_u, ncol_u), -2.0, dtype=np.float64)
    zmax_u = np.full((nlev_u, ncol_u), 4.0, dtype=np.float64)
    pxf_u = np.array(
        [
            [5.2, -3.5, 1.0],
            [3.0, -1.0, 5.5],
            [2.0, 0.5, -2.8],
            [1.5, 1.0, 1.0],
            [1.0, 1.5, 2.0],
            [0.5, 2.0, 0.5],
        ],
        dtype=np.float64,
    )
    stencil_uni = np.empty((nlev_u, ncol_u, 8), dtype=np.float64)
    for k in range(nlev_u):
        for j in range(ncol_u):
            pts = rng.uniform(zmin_u[k, j], zmax_u[k, j], size=8)
            pts[0] = zmin_u[k, j]
            pts[7] = zmax_u[k, j]
            stencil_uni[k, j] = pts

    return {
        "heterogeneous": _run_laqmlimiter_grid(lib, vetah_het, pxf, stencil_het),
        "uniform": _run_laqmlimiter_grid(lib, vetah_uni, pxf_u, stencil_uni),
    }


def _build_fpicing_cases(lib: ctypes.CDLL) -> dict[str, Any]:
    # Sweep all 3 temperature bands [0,-5], (-5,-15], (-15,-21], exact boundaries -5.0
    # and -5.0 - 2e-6, warm/cold out-of-bounds, and RH < 80% / RH = 80% / RH = 100% clamp.
    t_celsius = np.array(
        [
            2.0,
            0.0,
            -2.5,
            -5.0,
            -5.0 - 2.0e-6,
            -5.1,
            -10.0,
            -15.0,
            -15.0 - 2.0e-6,
            -15.1,
            -18.0,
            -21.0,
            -21.0 - 2.0e-6,
            -25.0,
            -35.0,
            -0.001,
        ],
        dtype=np.float64,
    )
    rh_frac_1d = np.array([0.50, 0.799, 0.80, 0.85, 0.92, 1.00, 1.15], dtype=np.float64)
    nlev = int(t_celsius.size)
    ncol = int(rh_frac_1d.size)

    t_k = _f64(np.repeat((t_celsius + 273.15)[:, None], ncol, axis=1))
    rh_frac = _f64(np.repeat(rh_frac_1d[None, :], nlev, axis=0))
    rh_pct = _f64(rh_frac * 100.0)

    golden: dict[str, list[list[float]]] = {}
    for ldfprh100_flag, rh_in, label in (
        (-1, rh_frac, "ldfprh100_omitted"),
        (0, rh_frac, "ldfprh100_false"),
        (1, rh_pct, "ldfprh100_true"),
    ):
        pice = _f64(np.zeros((nlev, ncol)))
        lib.cy50r1_fpicing_c(
            ncol,
            nlev,
            ldfprh100_flag,
            _ptr_f64(t_k),
            _ptr_f64(rh_in),
            _ptr_f64(pice),
        )
        golden[label] = pice.tolist()

    return {
        "nlev": nlev,
        "ncol": ncol,
        "t": t_k.tolist(),
        "rh_fraction": rh_frac.tolist(),
        "rh_percent": rh_pct.tolist(),
        "golden": golden,
    }


def _build_vdfexcu_dataset(
    lib: ctypes.CDLL,
    *,
    p_half_1d: np.ndarray,
    p_full_1d: np.ndarray,
    configs: tuple[tuple[str, int, int, float, float], ...],
) -> dict[str, Any]:
    # 5 columns covering:
    # Col 0: Stratocumulus (KPBLTYPE=2) with decoupled KCBASE > KCTOP + 1 and strong LW cooling
    # Col 1: Dry convective mixed layer (KPBLTYPE=1) with PKHVFL < 0
    # Col 2: Stable boundary layer (KPBLTYPE=0) with PKHVFL > 0 (exercises ZPBLHEIGHT loop)
    # Col 3: Shallow cumulus (KPBLTYPE=3) with mixed stability and Ri transitions
    # Col 4: Calm/weak jump at inversion (exercises ZDU2 < REPDU2 and ZDTV <= 1e-3 -> ZKH=0)
    nlev = int(p_full_1d.size)
    assert p_half_1d.size == nlev + 1
    ncol = 5

    paphm1 = _f64(np.repeat(p_half_1d[:, None], ncol, axis=1))
    papm1 = _f64(np.repeat(p_full_1d[:, None], ncol, axis=1))

    z_full = 7300.0 * np.log(100_000.0 / p_full_1d)
    z_half = np.where(
        p_half_1d < 100_000.0, 7300.0 * np.log(100_000.0 / p_half_1d), 0.0
    )
    z_half[-1] = 0.0
    geom1 = _f64(np.repeat((z_full * RG)[:, None], ncol, axis=1))
    geoh = _f64(np.repeat((z_half * RG)[:, None], ncol, axis=1))

    t = np.zeros((nlev, ncol), dtype=np.float64)
    q = np.zeros((nlev, ncol), dtype=np.float64)
    u = np.zeros((nlev, ncol), dtype=np.float64)
    v = np.zeros((nlev, ncol), dtype=np.float64)
    pri = np.zeros((nlev, ncol), dtype=np.float64)
    hrlw = np.zeros((nlev, ncol), dtype=np.float64)
    hrsw = np.zeros((nlev, ncol), dtype=np.float64)

    # Tropopause around ~20,000 Pa (levels where p_full < 20,000 Pa increase in T with height)
    t_base = np.where(
        p_full_1d >= 20_000.0,
        290.0 - 0.0066 * z_full,
        212.0 + 0.0022 * (z_full - 11_750.0),
    )
    for j in range(ncol):
        t[:, j] = t_base + (j - 2) * 1.5
        q[:, j] = np.where(
            p_full_1d >= 20_000.0, 0.012 * (p_full_1d / 100_000.0) ** 2.2, 1.5e-6
        )
        u[:, j] = 8.0 + 18.0 * (1.0 - p_full_1d / 100_000.0) + 1.5 * j
        v[:, j] = -3.0 + 6.0 * (1.0 - p_full_1d / 100_000.0) - 0.8 * j

    # Col 0: Stratocumulus inversion near level KINV = nlev - 3 (so IINV = nlev - 4 >= 2)
    kinv_arr = _i32([nlev - 3, nlev - 4, nlev - 2, nlev - 3, nlev - 3])
    kcbase_arr = _i32([nlev - 1, nlev - 1, nlev, nlev - 1, nlev])
    kctop_arr = _i32([nlev - 4, nlev - 4, nlev, nlev - 4, nlev])
    kpbltype_arr = _i32([2, 1, 0, 3, 0])

    # Enhance inversion jump in T across IINV = kinv - 1 (1-based) for Col 0 and Col 1
    for j in (0, 1, 3):
        iinv0 = int(kinv_arr[j]) - 2  # 0-based upper level JK-1
        t[: iinv0 + 1, j] += 3.5

    # Col 0 Sc LW radiative cooling jump at IINV
    iinv_col0 = int(kinv_arr[0]) - 1  # 1-based IINV
    hrlw[iinv_col0 - 1, 0] = -4.5e-4
    hrlw[iinv_col0 - 2, 0] = -1.5e-4
    hrsw[iinv_col0 - 1, 0] = 0.5e-4

    # Col 2 stable boundary layer: cool near surface so Ri_b > 0.25 triggers within lower levels
    t[-4:, 2] -= np.array([0.0, 1.5, 3.5, 6.0])
    u[:, 2] = np.linspace(14.0, 4.0, nlev)
    v[:, 2] = np.linspace(4.0, 1.0, nlev)

    # Col 4 calm shear & near-isothermal inversion (ZDTV <= 1e-3 at IINV)
    u[:, 4] = np.full(nlev, 0.02)
    v[:, 4] = np.full(nlev, 0.01)
    iinv4_1b = int(kinv_arr[4]) - 1
    # Make CPTGZ(JK-1) - CPTGZ(JK) and Q equal across IINV so ZDTV == 0 <= 1e-3
    t[iinv4_1b - 2, 4] = (
        t[iinv4_1b - 1, 4] - (geom1[iinv4_1b - 2, 4] - geom1[iinv4_1b - 1, 4]) / CP_D
    )
    q[iinv4_1b - 2, 4] = q[iinv4_1b - 1, 4]

    # Richardson number PRI:
    # - Stable (> 0.25) in stratosphere (p_full < 25,000 Pa) and Col 2 stable PBL
    # - Weakly stable (0 < Ri <= 0.25) in mid-troposphere (25,000..70,000 Pa)
    # - Unstable (Ri < 0) in convective PBL for Col 0, 1, 3
    for k in range(nlev):
        if p_full_1d[k] < 25_000.0:
            pri[k, :] = 1.8
        elif p_full_1d[k] < 70_000.0:
            pri[k, :] = 0.15
        else:
            pri[k, 0] = -0.45
            pri[k, 1] = -0.80
            pri[k, 2] = 0.65
            pri[k, 3] = -0.25
            pri[k, 4] = 0.40
    # Ensure Col 3 has an extra stable transition layer > 0.25 just below tropopause too
    pri[(p_full_1d >= 20_000.0) & (p_full_1d < 25_000.0), 3] = 0.20

    cptgz = _f64(CP_D * t + geom1)
    z0mm = _f64([0.001, 0.15, 0.25, 0.02, 0.10])
    gelat = _f64([0.55, 0.78, 1.15, 0.25, -0.45])
    kmfl = _f64([0.12, 0.18, 0.04, 0.10, 0.02])
    khfl = _f64([-0.02, -0.18, 0.03, -0.08, 0.01])
    kqfl = _f64([-6.0e-5, -7.0e-5, 0.0, -5.0e-5, 0.0])
    khvfl = _f64([-0.04, -0.20, 0.03, -0.10, 0.01])
    zinv = _f64([900.0, 1400.0, 350.0, 1100.0, 600.0])
    zcldbase = _f64([600.0, 1200.0, 0.0, 750.0, 0.0])
    plam = 150.0

    t = _f64(t)
    q = _f64(q)
    u = _f64(u)
    v = _f64(v)
    pri = _f64(pri)
    hrlw = _f64(hrlw)
    hrsw = _f64(hrsw)

    golden: dict[str, Any] = {}
    for label, lrdiff, ndiff, trop_diff, upper_pa in configs:
        pcfm = _f64(np.zeros((nlev, ncol)))
        pcfh = _f64(np.zeros((nlev, ncol)))
        pkm = _f64(np.zeros((nlev, ncol)))
        pkh = _f64(np.zeros((nlev, ncol)))
        iklevtrop = _i32(np.zeros(ncol))
        lib.cy50r1_vdfexcu_c(
            ncol,
            nlev,
            lrdiff,
            ndiff,
            float(trop_diff),
            float(upper_pa),
            float(plam),
            _ptr_i32(kinv_arr),
            _ptr_i32(kcbase_arr),
            _ptr_i32(kctop_arr),
            _ptr_i32(kpbltype_arr),
            _ptr_f64(z0mm),
            _ptr_f64(hrlw),
            _ptr_f64(hrsw),
            _ptr_f64(u),
            _ptr_f64(v),
            _ptr_f64(t),
            _ptr_f64(q),
            _ptr_f64(paphm1),
            _ptr_f64(papm1),
            _ptr_f64(geom1),
            _ptr_f64(geoh),
            _ptr_f64(gelat),
            _ptr_f64(cptgz),
            _ptr_f64(kmfl),
            _ptr_f64(khfl),
            _ptr_f64(kqfl),
            _ptr_f64(khvfl),
            _ptr_f64(zinv),
            _ptr_f64(pri),
            _ptr_f64(zcldbase),
            _ptr_f64(pcfm),
            _ptr_f64(pcfh),
            _ptr_f64(pkm),
            _ptr_f64(pkh),
            _ptr_i32(iklevtrop),
        )
        golden[label] = {
            "lrdiff_strato": bool(lrdiff),
            "ndiff_strato": int(ndiff),
            "trop_press_diff_pa": float(trop_diff),
            "rdiff_strato_upper_pa": float(upper_pa),
            "pcfm": pcfm.tolist(),
            "pcfh": pcfh.tolist(),
            "pkm": pkm.tolist(),
            "pkh": pkh.tolist(),
            "iklevtrop_1idx": iklevtrop.tolist(),
        }

    return {
        "nlev": nlev,
        "ncol": ncol,
        "plam": float(plam),
        "kinv_1idx": kinv_arr.tolist(),
        "kcbase_1idx": kcbase_arr.tolist(),
        "kctop_1idx": kctop_arr.tolist(),
        "kpbltype": kpbltype_arr.tolist(),
        "z0mm": z0mm.tolist(),
        "hrlw": hrlw.tolist(),
        "hrsw": hrsw.tolist(),
        "u": u.tolist(),
        "v": v.tolist(),
        "t": t.tolist(),
        "q": q.tolist(),
        "paphm1": paphm1.tolist(),
        "papm1": papm1.tolist(),
        "geom1": geom1.tolist(),
        "geoh": geoh.tolist(),
        "gelat": gelat.tolist(),
        "cptgz": cptgz.tolist(),
        "kmfl": kmfl.tolist(),
        "khfl": khfl.tolist(),
        "kqfl": kqfl.tolist(),
        "khvfl": khvfl.tolist(),
        "zinv": zinv.tolist(),
        "pri": pri.tolist(),
        "zcldbase": zcldbase.tolist(),
        "golden": golden,
    }


def _build_vdfexcu_cases(lib: ctypes.CDLL) -> dict[str, Any]:
    # (a) Exact integer-Pa full/half pressures covering NDIFF_STRATO = 0, 1, 2
    p_half_int = np.array(
        [
            100.0,
            500.0,
            900.0,
            1100.0,
            1500.0,
            3000.0,
            6000.0,
            10000.0,
            15000.0,
            18500.0,
            19200.0,
            20000.0,
            25000.0,
            35000.0,
            50000.0,
            65000.0,
            78000.0,
            86000.0,
            91000.0,
            95000.0,
            97500.0,
            99000.0,
            100000.0,
        ],
        dtype=np.float64,
    )
    p_full_int = 0.5 * (p_half_int[:-1] + p_half_int[1:])
    # Verify exact integers
    assert np.all(p_full_int == np.floor(p_full_int))

    int_configs = (
        ("ndiff0", 0, 0, 2000.0, 1000.0),
        ("ndiff1", 1, 1, 2000.0, 1000.0),
        ("ndiff2_upper1000", 1, 2, 2000.0, 1000.0),
        ("ndiff2_upper0", 1, 2, 2000.0, 0.0),
    )
    case_int = _build_vdfexcu_dataset(
        lib, p_half_1d=p_half_int, p_full_1d=p_full_int, configs=int_configs
    )

    # (b) Fractional-Pa hybrid L137-like profile explicitly capturing untouched
    # vdfexcu.F90:188 `INTEGER(KIND=JPRB)::PTROP` truncation behavior!
    # At tropopause full level p_full[7] = 19388.85 Pa, INTEGER(KIND=JPRB) truncates to 19388 Pa,
    # whereas un-truncated float is 19388.85 Pa; half-level 19388.40 Pa sits strictly between them,
    # and half-level 18400.35 Pa sits inside [PTROP - 2000, PTROP] quadratic blend!
    p_half_frac = np.array(
        [
            100.25,
            650.40,
            1050.60,
            2500.80,
            7000.30,
            13000.50,
            18400.35,
            19388.40,
            19389.30,
            21500.20,
            24500.60,
            35000.75,
            55000.40,
            75000.25,
            88000.65,
            95000.30,
            98500.80,
            100125.40,
        ],
        dtype=np.float64,
    )
    p_full_frac = 0.5 * (p_half_frac[:-1] + p_half_frac[1:])
    # Level k=7 (1-based 8) has (19388.40 + 19389.30)/2 = 19388.85 -> PTROP truncated to 19388!
    frac_configs = (
        ("ndiff1", 1, 1, 2000.0, 1000.0),
        ("ndiff2_upper1000", 1, 2, 2000.0, 1000.0),
    )
    case_frac = _build_vdfexcu_dataset(
        lib, p_half_1d=p_half_frac, p_full_1d=p_full_frac, configs=frac_configs
    )

    return {
        "integer_pa": case_int,
        "fractional_ptrop": case_frac,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--openifs-root",
        type=pathlib.Path,
        default=None,
        help="Path to unmodified OpenIFS CY50R1 source checkout.",
    )
    parser.add_argument(
        "--fetch-upstream",
        action="store_true",
        help="Fetch the pinned official OpenIFS CY50R1 files via HTTPS into a temporary directory.",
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

    tmp_path = pathlib.Path(tempfile.mkdtemp(prefix="cy50r1_build_"))
    try:
        if args.openifs_root is not None:
            openifs_root = args.openifs_root.resolve()
        else:
            openifs_root = tmp_path / "openifs_src"
            fetch_upstream_tree(openifs_root)

        so_path = _compile_cy50r1_shared(openifs_root, tmp_path / "build", fc=args.fc)
        lib = _bind_library(so_path)

        payload: dict[str, Any] = {
            "provenance": {
                "schema_version": GOLDEN_SCHEMA_VERSION,
                "upstream_repo": OPENIFS_REPO,
                "upstream_version": OPENIFS_VERSION,
                "upstream_commit_sha": OPENIFS_COMMIT,
                "routine_or_api": "TROPLEV,FPEDRD_LL,LAQMLIMITER,FPICING,VDFEXCU",
                "compiler_or_env": args.compiler_env,
                "generated_by": "tools/golden_drivers/gen_openifs_cy50r1.py",
            },
            "cases": {
                "troplev": _build_troplev_cases(lib),
                "fpedrd_ll": _build_fpedrd_ll_cases(lib),
                "laqmlimiter": _build_laqmlimiter_cases(lib),
                "fpicing": _build_fpicing_cases(lib),
                "vdfexcu": _build_vdfexcu_cases(lib),
            },
        }

        write_golden_fixture(
            args.out_dir / "openifs_cy50r1_upgrades_v1.json",
            payload,
            repo_root=REPO_ROOT,
        )
    finally:
        shutil.rmtree(tmp_path, ignore_errors=True)


if __name__ == "__main__":
    main()
