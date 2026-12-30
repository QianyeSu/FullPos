#!/usr/bin/env python3
"""Generate version-pinned official OpenIFS CY50R1 Golden Reference fixtures
for SUDVISI, SUDPRECIPS, SUPHY3, DPRECIPS_XFU, AC_CLOUD_MODEL, and AC_CLOUD_MODEL2.

Compiles unmodified OpenIFS CY50R1 source routines together with
``openifs_cy50r1_cloud_precip_shim.F90`` inside a temporary build directory,
executes all diagnostic cases, and emits
``tests/fixtures/golden/openifs_cy50r1_cloud_precip_v1.json``.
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
SHIM_PATH = DRIVER_DIR / "openifs_cy50r1_cloud_precip_shim.F90"
DEFAULT_OUT_DIR = REPO_ROOT / "tests" / "fixtures" / "golden"

UPSTREAM_PARKIND = "ifs-source/surf/offline/driver/parkind1.F90"

UPSTREAM_MODULE_SRCS: tuple[str, ...] = (
    "ifs-source/arpifs/module/yomdyncore.F90",
    "ifs-source/arpifs/module/yomcst.F90",
    "ifs-source/arpifs/module/yomdvisi.F90",
    "ifs-source/arpifs/module/yomdprecips.F90",
    "ifs-source/arpifs/module/yomarphy.F90",
    "ifs-source/arpifs/module/yomcape.F90",
    "ifs-source/arpifs/module/yomdwet.F90",
    "ifs-source/arpifs/module/yomphy.F90",
    "ifs-source/arpifs/module/yomphy3.F90",
)

UPSTREAM_PHYSICS_SRCS: tuple[str, ...] = (
    "ifs-source/arpifs/phys_dmn/sudvisi.F90",
    "ifs-source/arpifs/phys_dmn/sudprecips.F90",
    "ifs-source/arpifs/phys_dmn/suphy3.F90",
    "ifs-source/arpifs/phys_dmn/dprecips_xfu.F90",
    "ifs-source/arpifs/phys_radi/ac_cloud_model.F90",
    "ifs-source/arpifs/phys_radi/ac_cloud_model2.F90",
)

UPSTREAM_HEADERS: tuple[str, ...] = (
    "ifs-source/arpifs/function/fcttrm.func.h",
    "ifs-source/arpifs/namelist/namdvisi.nam.h",
    "ifs-source/arpifs/namelist/namdprecips.nam.h",
    "ifs-source/arpifs/namelist/namphy3.nam.h",
)

ALL_UPSTREAM_PATHS: tuple[str, ...] = (
    (UPSTREAM_PARKIND,)
    + UPSTREAM_MODULE_SRCS
    + UPSTREAM_PHYSICS_SRCS
    + UPSTREAM_HEADERS
)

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

_SUDVISI_INTFB_H = """\
INTERFACE
SUBROUTINE SUDVISI(YDPHY, YDARPHY, KULOUT)
USE PARKIND1, ONLY : JPIM
USE YOMPHY, ONLY : TPHY
USE YOMARPHY, ONLY : TARPHY
TYPE(TPHY), INTENT(INOUT), TARGET :: YDPHY
TYPE(TARPHY), INTENT(INOUT), TARGET :: YDARPHY
INTEGER(KIND=JPIM), INTENT(IN) :: KULOUT
END SUBROUTINE SUDVISI
END INTERFACE
"""

_SUDPRECIPS_INTFB_H = """\
INTERFACE
SUBROUTINE SUDPRECIPS(YDPHY, YDRIP, KULOUT)
USE PARKIND1, ONLY : JPIM
USE YOMPHY, ONLY : TPHY
USE YOMRIP, ONLY : TRIP
TYPE(TPHY), INTENT(INOUT), TARGET :: YDPHY
TYPE(TRIP), INTENT(INOUT), TARGET :: YDRIP
INTEGER(KIND=JPIM), INTENT(IN) :: KULOUT
END SUBROUTINE SUDPRECIPS
END INTERFACE
"""

_SUPHY3_INTFB_H = """\
INTERFACE
SUBROUTINE SUPHY3(YDPHY, YDPHY3, KULOUT)
USE PARKIND1, ONLY : JPIM
USE YOMPHY, ONLY : TPHY
USE YOMPHY3, ONLY : TPHY3
TYPE(TPHY), INTENT(IN) :: YDPHY
TYPE(TPHY3), TARGET, INTENT(INOUT) :: YDPHY3
INTEGER(KIND=JPIM), INTENT(IN) :: KULOUT
END SUBROUTINE SUPHY3
END INTERFACE
"""

_DPRECIPS_XFU_INTFB_H = """\
INTERFACE
SUBROUTINE DPRECIPS_XFU(KIDIA, KFDIA, KLON, KDTPREC, KSTATS, PDPRECIPS, PXPTYPE, LDRESET)
USE PARKIND1, ONLY : JPIM, JPRB
INTEGER(KIND=JPIM), INTENT(IN) :: KIDIA, KFDIA, KLON, KDTPREC, KSTATS
REAL(KIND=JPRB), INTENT(IN) :: PDPRECIPS(KLON, KDTPREC)
REAL(KIND=JPRB), INTENT(INOUT) :: PXPTYPE(KLON)
LOGICAL, INTENT(IN) :: LDRESET
END SUBROUTINE DPRECIPS_XFU
END INTERFACE
"""

_AC_CLOUD_MODEL_INTFB_H = """\
INTERFACE
SUBROUTINE AC_CLOUD_MODEL(YDPHY, YDPHY3, KIDIA, KFDIA, KLON, KTDIA, KLEV, &
 & PEPSNEB, PDELP, PNEB, PQI, PQL, PR, PAPRSF, PT, &
 & PBSFSI, PBSFSL, PBSFTI, PBSFTL, PEOASI, PEOASL, PEOATI, PEOATL, &
 & PEODSI, PEODSL, PEODTI, PEODTL, PUSAI, PUSAL, PUSBI, PUSBL)
USE PARKIND1, ONLY : JPIM, JPRB
USE YOMPHY, ONLY : TPHY
USE YOMPHY3, ONLY : TPHY3
TYPE(TPHY), INTENT(IN) :: YDPHY
TYPE(TPHY3), INTENT(IN) :: YDPHY3
INTEGER(KIND=JPIM), INTENT(IN) :: KIDIA, KFDIA, KLON, KTDIA, KLEV
REAL(KIND=JPRB), INTENT(IN) :: PEPSNEB
REAL(KIND=JPRB), INTENT(IN) :: PDELP(KLON, KLEV), PNEB(KLON, KLEV)
REAL(KIND=JPRB), INTENT(IN) :: PQI(KLON, KLEV), PQL(KLON, KLEV)
REAL(KIND=JPRB), INTENT(IN) :: PR(KLON, KLEV), PAPRSF(KLON, KLEV), PT(KLON, KLEV)
REAL(KIND=JPRB), INTENT(OUT) :: PBSFSI(KLON, KLEV), PBSFSL(KLON, KLEV)
REAL(KIND=JPRB), INTENT(OUT) :: PBSFTI(KLON, KLEV), PBSFTL(KLON, KLEV)
REAL(KIND=JPRB), INTENT(OUT) :: PEOASI(KLON, KLEV), PEOASL(KLON, KLEV)
REAL(KIND=JPRB), INTENT(OUT) :: PEOATI(KLON, KLEV), PEOATL(KLON, KLEV)
REAL(KIND=JPRB), INTENT(OUT) :: PEODSI(KLON, KLEV), PEODSL(KLON, KLEV)
REAL(KIND=JPRB), INTENT(OUT) :: PEODTI(KLON, KLEV), PEODTL(KLON, KLEV)
REAL(KIND=JPRB), INTENT(OUT) :: PUSAI(KLON, KLEV), PUSAL(KLON, KLEV)
REAL(KIND=JPRB), INTENT(OUT) :: PUSBI(KLON, KLEV), PUSBL(KLON, KLEV)
END SUBROUTINE AC_CLOUD_MODEL
END INTERFACE
"""

_AC_CLOUD_MODEL2_INTFB_H = """\
INTERFACE
SUBROUTINE AC_CLOUD_MODEL2(YDPHY, YDPHY3, KIDIA, KFDIA, KLON, KTDIA, KLEV, &
 & KJN, KIIDIA, KIFDIA, KAUCR, PDELP, PNEB, PQI, PQL, PR, PAPRSF, PT, PDEOSA, &
 & PBSFSI, PBSFSL, PBSFTI, PBSFTL, PEOASI, PEOASL, PEOATI, PEOATL, &
 & PEODSI, PEODSL, PEODTI, PEODTL, PEOSIDIR, PEOSLDIR, PUSAI, PUSAL, PUSBI, PUSBL)
USE PARKIND1, ONLY : JPIM, JPRB
USE YOMPHY, ONLY : TPHY
USE YOMPHY3, ONLY : TPHY3
TYPE(TPHY), INTENT(IN) :: YDPHY
TYPE(TPHY3), INTENT(IN) :: YDPHY3
INTEGER(KIND=JPIM), INTENT(IN) :: KIDIA, KFDIA, KLON, KTDIA, KLEV
INTEGER(KIND=JPIM), INTENT(IN) :: KJN, KIIDIA(KJN), KIFDIA(KJN), KAUCR
REAL(KIND=JPRB), INTENT(IN) :: PDELP(KLON, KLEV), PNEB(KLON, KLEV)
REAL(KIND=JPRB), INTENT(IN) :: PQI(KLON, KLEV), PQL(KLON, KLEV)
REAL(KIND=JPRB), INTENT(IN) :: PR(KLON, KLEV), PAPRSF(KLON, KLEV), PT(KLON, KLEV)
REAL(KIND=JPRB), INTENT(IN) :: PDEOSA(KLON, 0:KLEV)
REAL(KIND=JPRB), INTENT(OUT) :: PBSFSI(KLON, KLEV), PBSFSL(KLON, KLEV)
REAL(KIND=JPRB), INTENT(OUT) :: PBSFTI(KLON, KLEV), PBSFTL(KLON, KLEV)
REAL(KIND=JPRB), INTENT(OUT) :: PEOASI(KLON, KLEV), PEOASL(KLON, KLEV)
REAL(KIND=JPRB), INTENT(OUT) :: PEOATI(KLON, KLEV), PEOATL(KLON, KLEV)
REAL(KIND=JPRB), INTENT(OUT) :: PEODSI(KLON, KLEV), PEODSL(KLON, KLEV)
REAL(KIND=JPRB), INTENT(OUT) :: PEODTI(KLON, KLEV), PEODTL(KLON, KLEV)
REAL(KIND=JPRB), INTENT(OUT) :: PEOSIDIR(KLON, KLEV), PEOSLDIR(KLON, KLEV)
REAL(KIND=JPRB), INTENT(OUT) :: PUSAI(KLON, KLEV), PUSAL(KLON, KLEV)
REAL(KIND=JPRB), INTENT(OUT) :: PUSBI(KLON, KLEV), PUSBL(KLON, KLEV)
END SUBROUTINE AC_CLOUD_MODEL2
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
    split_marker = "! === SPLIT_CY50R1_CP_WRAPPERS ==="
    if shim_text.count(split_marker) != 1:
        raise ValueError(f"Expected single {split_marker!r} marker in {SHIM_PATH}")
    stubs_src_text, wrappers_src_text = shim_text.split(split_marker, maxsplit=1)

    build_dir.mkdir(parents=True, exist_ok=True)
    stubs_src = build_dir / "cy50r1_cp_stubs.F90"
    wrappers_src = build_dir / "cy50r1_cp_wrappers.F90"
    stubs_src.write_text(stubs_src_text, encoding="utf-8")
    wrappers_src.write_text(wrappers_src_text, encoding="utf-8")

    gen_inc_dir = build_dir / "include"
    gen_inc_dir.mkdir(parents=True, exist_ok=True)
    for name, body in (
        ("abor1.intfb.h", _ABOR1_INTFB_H),
        ("posnam.intfb.h", _POSNAM_INTFB_H),
        ("sudvisi.intfb.h", _SUDVISI_INTFB_H),
        ("sudprecips.intfb.h", _SUDPRECIPS_INTFB_H),
        ("suphy3.intfb.h", _SUPHY3_INTFB_H),
        ("dprecips_xfu.intfb.h", _DPRECIPS_XFU_INTFB_H),
        ("ac_cloud_model.intfb.h", _AC_CLOUD_MODEL_INTFB_H),
        ("ac_cloud_model2.intfb.h", _AC_CLOUD_MODEL2_INTFB_H),
    ):
        (gen_inc_dir / name).write_text(body, encoding="utf-8")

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
        stubs_src,
        *(openifs_root / rel for rel in UPSTREAM_MODULE_SRCS),
        *(openifs_root / rel for rel in UPSTREAM_PHYSICS_SRCS),
        wrappers_src,
    ]

    objs: list[pathlib.Path] = []
    for idx, src in enumerate(units):
        obj = obj_dir / f"{idx:03d}_{src.stem}.o"
        _compile_unit(fc, src, obj, include_dirs=include_dirs, mod_dir=mod_dir)
        objs.append(obj)

    so_path = build_dir / "libopenifs_cy50r1_cp_golden.so"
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

    lib.cy50r1_sudvisi_defaults_c.argtypes = [c_i, c_dp]
    lib.cy50r1_sudvisi_defaults_c.restype = None

    lib.cy50r1_sudprecips_defaults_c.argtypes = [c_dp]
    lib.cy50r1_sudprecips_defaults_c.restype = None

    lib.cy50r1_dprecips_xfu_c.argtypes = [c_i, c_i, c_i, c_i, c_dp, c_dp]
    lib.cy50r1_dprecips_xfu_c.restype = None

    lib.cy50r1_ac_cloud_model_c.argtypes = [
        c_i,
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
        *([c_dp] * 16),
    ]
    lib.cy50r1_ac_cloud_model_c.restype = None

    lib.cy50r1_ac_cloud_model2_c.argtypes = [
        c_i,
        c_i,
        c_i,
        c_i,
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
        *([c_dp] * 18),
    ]
    lib.cy50r1_ac_cloud_model2_c.restype = None
    return lib


def _ptr(arr: np.ndarray) -> Any:
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double))


def _iptr(arr: np.ndarray) -> Any:
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int))


def _f64(data: Any) -> np.ndarray:
    return np.ascontiguousarray(data, dtype=np.float64)


def _to_list(arr: np.ndarray) -> list[Any]:
    return np.asarray(arr, dtype=np.float64).tolist()


def _build_sudvisi_defaults(lib: ctypes.CDLL) -> dict[str, Any]:
    keys = (
        "hvisi",
        "coef_cm1",
        "coef_cm2",
        "coef_cm3",
        "coef_cm4",
        "coef_rm1",
        "coef_rm2",
        "coef_im1",
        "coef_im2",
        "coef_sm1",
        "coef_sm2",
        "coef_gm1",
        "coef_gm2",
    )
    out: dict[str, Any] = {}
    for label, lmpa in (("arome", 1), ("arpege", 0)):
        buf = np.zeros(13, dtype=np.float64)
        lib.cy50r1_sudvisi_defaults_c(lmpa, _ptr(buf))
        out[label] = {k: float(v) for k, v in zip(keys, buf, strict=True)}
    return out


def _build_sudprecips_defaults(lib: ctypes.CDLL) -> dict[str, float]:
    keys = (
        "hdprecips",
        "hdclwc",
        "rdhail1",
        "rdhail2",
        "rdseuil1",
        "rdseuil2",
        "rdseuil3",
        "rdseuil4",
        "rdseuil5",
        "rdclwc",
        "rprecseuil",
        "rhtop",
        "rtpw",
        "rawarm",
        "rawarm2",
        "racold",
        "racold2",
    )
    buf = np.zeros(17, dtype=np.float64)
    lib.cy50r1_sudprecips_defaults_c(_ptr(buf))
    return {k: float(v) for k, v in zip(keys, buf, strict=True)}


def _build_dprecips_xfu_case(lib: ctypes.CDLL) -> dict[str, Any]:
    # (ndtprec=12, ncol=10): rows are time steps, cols are stations
    # 0: all dry (0) -> 0
    # 1: <1/12 rain (0 steps? no, trace with ndtprec=24? Here ndtprec=12 -> int(12/12)=1,
    #    so test <1/12 with ndtprec=24 in a second case; here col 1 has 1 rain step (=1, not <1)
    # 2: tie between rain(1, 5x) and wet snow(6, 5x) -> INDPTYPE puts 6 after 1 -> 6 -> 206
    # 3: 10 steps rain(1) + 2 dry -> 10 >= int(12*5/6)=10 -> continuous rain (1)
    # 4: 9 steps drizzle(11) + 3 dry -> 9 < 10 -> intermittent drizzle remaps to 201
    # 5: 2 steps moist snow(193) + 10 dry -> 2 < 10 -> 213
    # 6: 1 step hail(10) + 5 steps rain(1) -> severe=10 (not remapped), frequent=1->201
    # 7: 4 steps freezing drizzle(12) + 8 dry -> 12 (not remapped)
    # 8: 6 steps sleet(7) + 4 steps dry snow(5) + 2 dry -> frequent=7->207, severe=5->205? No: INDTOT=10 >= 10 -> 7 and 5!
    # 9: 3 steps ice pellets(8) + 2 steps graupel(9) + 1 step freezing rain(3) -> frequent=8, severe=3
    cols12 = [
        [0] * 12,
        [1] + [0] * 11,
        [1] * 5 + [6] * 5 + [0] * 2,
        [1] * 10 + [0] * 2,
        [11] * 9 + [0] * 3,
        [193] * 2 + [0] * 10,
        [10] + [1] * 5 + [0] * 6,
        [12] * 4 + [0] * 8,
        [7] * 6 + [5] * 4 + [0] * 2,
        [8] * 3 + [9] * 2 + [3] + [0] * 6,
    ]
    arr12 = _f64(np.array(cols12, dtype=np.float64).T)

    # Second array: ndtprec=24, ncol=4 to test int(24/12)=2 suppression & hail exception
    cols24 = [
        [1] + [0] * 23,  # INDTOT=1 < 2 -> suppressed to 0
        [10] + [0] * 23,  # INDTOT=1 < 2, but hail(10) is NOT suppressed -> 10
        [5] * 19 + [0] * 5,  # INDTOT=19 < int(24*5/6)=20 -> 205
        [5] * 20 + [0] * 4,  # INDTOT=20 >= 20 -> 5
    ]
    arr24 = _f64(np.array(cols24, dtype=np.float64).T)

    # Third array: ndtprec=6, ncol=2 (all dry edge case when ndtprec < 12)
    cols6 = [
        [0] * 6,
        [11] * 6,
    ]
    arr6 = _f64(np.array(cols6, dtype=np.float64).T)

    def _run(arr: np.ndarray, kstats: int, reset: int) -> list[float]:
        ndtprec, ncol = arr.shape
        out = np.full(ncol, 999.0, dtype=np.float64)
        lib.cy50r1_dprecips_xfu_c(ncol, ndtprec, kstats, reset, _ptr(arr), _ptr(out))
        return _to_list(out)

    return {
        "n12": {
            "ndtprec": 12,
            "ncol": 10,
            "dprecips": _to_list(arr12),
            "frequent_reset": _run(arr12, 0, 1),
            "frequent_noreset": _run(arr12, 0, 0),
            "severe_reset": _run(arr12, 2, 1),
            "severe_noreset": _run(arr12, 2, 0),
        },
        "n24": {
            "ndtprec": 24,
            "ncol": 4,
            "dprecips": _to_list(arr24),
            "frequent_reset": _run(arr24, 0, 1),
            "severe_reset": _run(arr24, 2, 1),
        },
        "n6": {
            "ndtprec": 6,
            "ncol": 2,
            "dprecips": _to_list(arr6),
            "frequent_reset": _run(arr6, 0, 1),
            "severe_reset": _run(arr6, 2, 1),
        },
    }


def _cloud_profile_inputs() -> tuple[
    int,
    int,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    nlev, ncol = 6, 5
    paprsf = _f64(
        np.array([15000.0, 30000.0, 50000.0, 70000.0, 85000.0, 96000.0])[:, None]
        * np.ones((1, ncol))
    )
    pdelp = _f64(
        np.array([12000.0, 15000.0, 18000.0, 16000.0, 12000.0, 7000.0])[:, None]
        * np.ones((1, ncol))
    )
    pt = _f64(
        np.array([218.0, 236.0, 255.0, 270.0, 281.0, 288.0])[:, None]
        * np.ones((1, ncol))
    )
    pr = _f64(np.full((nlev, ncol), 287.0597, dtype=np.float64))
    # Col 0: clear sky
    # Col 1: liquid-only low/mid cloud
    # Col 2: ice-only upper cloud
    # Col 3: mixed-layer multi-level cloud
    # Col 4: thick mixed liquid+ice convective cloud
    pneb = _f64(
        np.array(
            [
                [0.0, 0.0, 0.75, 0.45, 0.90],
                [0.0, 0.0, 0.55, 0.65, 0.95],
                [0.0, 0.30, 0.0, 0.80, 1.00],
                [0.0, 0.85, 0.0, 0.50, 0.85],
                [0.0, 0.60, 0.0, 0.25, 0.70],
                [0.0, 0.15, 0.0, 0.0, 0.40],
            ]
        )
    )
    pqi = _f64(
        np.array(
            [
                [0.0, 0.0, 4.5e-5, 3.0e-5, 1.2e-4],
                [0.0, 0.0, 2.5e-5, 6.0e-5, 2.0e-4],
                [0.0, 0.0, 0.0, 4.0e-5, 1.5e-4],
                [0.0, 0.0, 0.0, 1.0e-5, 5.0e-5],
                [0.0, 0.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 0.0, 0.0],
            ]
        )
    )
    pql = _f64(
        np.array(
            [
                [0.0, 0.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 1.0e-5, 4.0e-5],
                [0.0, 4.0e-5, 0.0, 8.0e-5, 2.2e-4],
                [0.0, 1.8e-4, 0.0, 1.2e-4, 3.5e-4],
                [0.0, 1.2e-4, 0.0, 6.0e-5, 2.5e-4],
                [0.0, 3.0e-5, 0.0, 0.0, 1.0e-4],
            ]
        )
    )
    pdeosa = _f64(
        np.array(
            [
                [0.0, 0.0, 0.0, 0.0, 0.0],
                [0.02, 0.03, 0.04, 0.05, 0.08],
                [0.05, 0.07, 0.09, 0.12, 0.18],
                [0.09, 0.12, 0.15, 0.20, 0.30],
                [0.14, 0.18, 0.22, 0.30, 0.45],
                [0.20, 0.25, 0.30, 0.42, 0.62],
                [0.28, 0.34, 0.40, 0.56, 0.80],
            ]
        )
    )
    return nlev, ncol, pdelp, pneb, pqi, pql, pr, paprsf, pt, pdeosa


def _build_ac_cloud_model_case(lib: ctypes.CDLL) -> dict[str, Any]:
    nlev, ncol, pdelp, pneb, pqi, pql, pr, paprsf, pt, _ = _cloud_profile_inputs()
    pepsneb = 1.0e-12
    out_names = (
        "bsfsi",
        "bsfsl",
        "bsfti",
        "bsftl",
        "eoasi",
        "eoasl",
        "eoati",
        "eoatl",
        "eodsi",
        "eodsl",
        "eodti",
        "eodtl",
        "usai",
        "usal",
        "usbi",
        "usbl",
    )

    modes: dict[str, Any] = {}
    for label, lclsatur, lrnumx in (
        ("satur_rnumx", 1, 1),
        ("satur_rand", 1, 0),
        ("nosatur", 0, 1),
    ):
        outs = [np.full((nlev, ncol), np.nan, dtype=np.float64) for _ in out_names]
        lib.cy50r1_ac_cloud_model_c(
            ncol,
            nlev,
            lclsatur,
            lrnumx,
            pepsneb,
            _ptr(pdelp),
            _ptr(pneb),
            _ptr(pqi),
            _ptr(pql),
            _ptr(pr),
            _ptr(paprsf),
            _ptr(pt),
            *(_ptr(a) for a in outs),
        )
        modes[label] = {
            "lclsatur": bool(lclsatur),
            "lrnumx": bool(lrnumx),
            "outputs": {k: _to_list(a) for k, a in zip(out_names, outs, strict=True)},
        }

    return {
        "nlev": nlev,
        "ncol": ncol,
        "pepsneb": pepsneb,
        "pdelp": _to_list(pdelp),
        "pneb": _to_list(pneb),
        "pqi": _to_list(pqi),
        "pql": _to_list(pql),
        "pr": _to_list(pr),
        "paprsf": _to_list(paprsf),
        "pt": _to_list(pt),
        "modes": modes,
    }


def _build_ac_cloud_model2_case(lib: ctypes.CDLL) -> dict[str, Any]:
    nlev, ncol, pdelp, pneb, pqi, pql, pr, paprsf, pt, pdeosa = _cloud_profile_inputs()
    out_names = (
        "bsfsi",
        "bsfsl",
        "bsfti",
        "bsftl",
        "eoasi",
        "eoasl",
        "eoati",
        "eoatl",
        "eodsi",
        "eodsl",
        "eodti",
        "eodtl",
        "eos_i_dir",
        "eos_l_dir",
        "usai",
        "usal",
        "usbi",
        "usbl",
    )

    modes: dict[str, Any] = {}
    configs = (
        ("all_daylight", 1, [True, True, True, True, True], [1], [5]),
        ("mixed_daylight", 1, [True, True, False, True, False], [1, 4], [2, 4]),
        ("nosatur", 0, [True, True, True, True, True], [1], [5]),
    )
    for label, lclsatur, mask, kiidia, kifdia in configs:
        ii = np.ascontiguousarray(kiidia, dtype=np.int32)
        ifd = np.ascontiguousarray(kifdia, dtype=np.int32)
        outs = [np.full((nlev, ncol), np.nan, dtype=np.float64) for _ in out_names]
        lib.cy50r1_ac_cloud_model2_c(
            ncol,
            nlev,
            lclsatur,
            len(kiidia),
            _iptr(ii),
            _iptr(ifd),
            _ptr(pdelp),
            _ptr(pneb),
            _ptr(pqi),
            _ptr(pql),
            _ptr(pr),
            _ptr(paprsf),
            _ptr(pt),
            _ptr(pdeosa),
            *(_ptr(a) for a in outs),
        )
        modes[label] = {
            "lclsatur": bool(lclsatur),
            "daylight_mask": mask,
            "outputs": {k: _to_list(a) for k, a in zip(out_names, outs, strict=True)},
        }

    return {
        "nlev": nlev,
        "ncol": ncol,
        "pdelp": _to_list(pdelp),
        "pneb": _to_list(pneb),
        "pqi": _to_list(pqi),
        "pql": _to_list(pql),
        "pr": _to_list(pr),
        "paprsf": _to_list(paprsf),
        "pt": _to_list(pt),
        "pdeosa": _to_list(pdeosa),
        "modes": modes,
    }


def _compiler_env(fc: str) -> str:
    proc = subprocess.run(
        [fc, "--version"], capture_output=True, text=True, check=False
    )
    first_line = proc.stdout.splitlines()[0].strip() if proc.stdout else fc
    return f"{first_line} (-O2 -fPIC, JPRB=REAL64)"


def build_payload(
    *,
    openifs_root: pathlib.Path | None,
    fc: str,
) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(
        prefix="openifs_cy50r1_cp_",
        ignore_cleanup_errors=True,
    ) as tmp:
        tmp_path = pathlib.Path(tmp)
        src_root = openifs_root if openifs_root is not None else tmp_path / "openifs"
        if openifs_root is None:
            fetch_upstream_tree(src_root)
        so_path = _compile_shared(src_root, tmp_path / "build", fc=fc)
        lib = _bind_library(so_path)
        cases = {
            "sudvisi_defaults": _build_sudvisi_defaults(lib),
            "sudprecips_defaults": _build_sudprecips_defaults(lib),
            "dprecips_xfu": _build_dprecips_xfu_case(lib),
            "ac_cloud_model": _build_ac_cloud_model_case(lib),
            "ac_cloud_model2": _build_ac_cloud_model2_case(lib),
        }

    return {
        "provenance": {
            "schema_version": GOLDEN_SCHEMA_VERSION,
            "upstream_repo": OPENIFS_REPO,
            "upstream_version": OPENIFS_VERSION,
            "upstream_commit_sha": OPENIFS_COMMIT,
            "routine_or_api": (
                "SUDVISI, SUDPRECIPS, SUPHY3, DPRECIPS_XFU, AC_CLOUD_MODEL, AC_CLOUD_MODEL2"
            ),
            "compiler_or_env": _compiler_env(fc),
            "generated_by": "tools/golden_drivers/gen_openifs_cy50r1_cloud_precip.py",
        },
        "cases": cases,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--openifs-root",
        type=pathlib.Path,
        default=None,
        help="Optional local OpenIFS CY50R1 checkout (otherwise fetched from GitHub).",
    )
    parser.add_argument(
        "--out-dir",
        type=pathlib.Path,
        default=DEFAULT_OUT_DIR,
        help="Destination directory for the Golden JSON fixture.",
    )
    parser.add_argument(
        "--fc",
        default=shutil.which("gfortran") or "gfortran",
        help="Fortran compiler executable (default: gfortran).",
    )
    args = parser.parse_args(argv)

    payload = build_payload(openifs_root=args.openifs_root, fc=args.fc)
    out_path = args.out_dir / "openifs_cy50r1_cloud_precip_v1.json"
    write_golden_fixture(out_path, payload, repo_root=REPO_ROOT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
