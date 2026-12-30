#!/usr/bin/env python3
"""Generate version-pinned official OpenIFS CY50R1 McICA Golden Reference fixtures
for SETRAN, RANDOM_NUMBERS_MIX, MCICA_CLD_GENERATOR, and MCICA_CLD_GEN.

Compiles unmodified OpenIFS CY50R1 source routines together with
``openifs_cy50r1_mcica_shim.F90`` inside a temporary build directory,
executes all diagnostic cases, and emits
``tests/fixtures/golden/openifs_cy50r1_mcica_v1.json``.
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
SHIM_PATH = DRIVER_DIR / "openifs_cy50r1_mcica_shim.F90"
DEFAULT_OUT_DIR = REPO_ROOT / "tests" / "fixtures" / "golden"

UPSTREAM_PARKIND = "ifs-source/surf/offline/driver/parkind1.F90"

UPSTREAM_MODULE_SRCS: tuple[str, ...] = (
    "ifs-source/arpifs/module/yomdyncore.F90",
    "ifs-source/arpifs/module/yomcst.F90",
    "ifs-source/arpifs/module/yomct3.F90",
    "ifs-source/arpifs/module/yomrip0.F90",
    "ifs-source/arpifs/module/yoe_mcica.F90",
    "ifs-source/algor/module/random_numbers_mix.F90",
)

UPSTREAM_PHYSICS_SRCS: tuple[str, ...] = (
    "ifs-source/openifs/var/setran.F90",
    "ifs-source/arpifs/phys_radi/mcica_cld_generator.F90",
    "ifs-source/arpifs/phys_radi/mcica_cld_gen.F90",
)

UPSTREAM_HEADERS: tuple[str, ...] = (
    "ifs-source/arpifs/function/fcttim.func.h",
    "ifs-source/arpifs/function/fcttrm.func.h",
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

_SETRAN_INTFB_H = """\
INTERFACE
SUBROUTINE SETRAN (KCONSEED,YD_RANDOM_STREAM,KOUTSEED,LDRESEED,LDABSTIME,PTSTEP)
USE PARKIND1, ONLY : JPIM, JPRB
USE RANDOM_NUMBERS_MIX, ONLY : RANDOMNUMBERSTREAM
INTEGER(KIND=JPIM),       INTENT(IN)              :: KCONSEED
LOGICAL,                  INTENT(IN),    OPTIONAL :: LDRESEED
LOGICAL,                  INTENT(IN),    OPTIONAL :: LDABSTIME
REAL(KIND=JPRB),          INTENT(IN),    OPTIONAL :: PTSTEP
TYPE(RANDOMNUMBERSTREAM), INTENT(INOUT), OPTIONAL :: YD_RANDOM_STREAM
INTEGER(KIND=JPIM),       INTENT(OUT),   OPTIONAL :: KOUTSEED
END SUBROUTINE SETRAN
END INTERFACE
"""

_MCICA_CLD_GENERATOR_INTFB_H = """\
INTERFACE
SUBROUTINE MCICA_CLD_GENERATOR &
  &( YDEMCICA,YDRIP,PZF    , PAVG_CF, PAVG_QLW, PAVG_QIW, PAVG_QSW, PGLAT, PGLON, &
  &  PRLC_CF, PRLC_CW, PSIGMA_QCW, &
  &  KLON   , KIDIA   , KFDIA      , KLEV    , KNX_LOC , &
  &  LDPPH     , LDMAXRAN       , &
  &  PICEWCIN_S, PSNOWCIN_S, PLIQWCIN_S     , KNCLDY)
USE PARKIND1, ONLY : JPIM, JPRB
USE YOE_MCICA, ONLY : TEMCICA
USE YOMRIP, ONLY : TRIP
TYPE(TEMCICA)      ,INTENT(IN) :: YDEMCICA
TYPE(TRIP)         ,INTENT(IN) :: YDRIP
INTEGER(KIND=JPIM), INTENT(IN) :: KNX_LOC
LOGICAL, INTENT(IN) :: LDPPH, LDMAXRAN
INTEGER(KIND=JPIM), INTENT(IN) :: KLON, KIDIA, KFDIA, KLEV
REAL(KIND=JPRB), INTENT(IN) :: PZF(KLON,KLEV), PAVG_CF(KLON,KLEV)
REAL(KIND=JPRB), INTENT(IN) :: PAVG_QLW(KLON,KLEV), PAVG_QIW(KLON,KLEV), PAVG_QSW(KLON,KLEV)
REAL(KIND=JPRB), INTENT(IN) :: PSIGMA_QCW(KLON,KLEV), PRLC_CF(KLON,KLEV), PRLC_CW(KLON,KLEV)
REAL(KIND=JPRB), INTENT(IN) :: PGLAT(KLON), PGLON(KLON)
REAL(KIND=JPRB),INTENT(OUT) :: PICEWCIN_S(KLON,KLEV,KNX_LOC)
REAL(KIND=JPRB),INTENT(OUT) :: PSNOWCIN_S(KLON,KLEV,KNX_LOC)
REAL(KIND=JPRB),INTENT(OUT) :: PLIQWCIN_S(KLON,KLEV,KNX_LOC)
INTEGER(KIND=JPIM), INTENT(OUT) :: KNCLDY(KLON)
END SUBROUTINE MCICA_CLD_GENERATOR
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
    split_wrappers = "! === SPLIT_CY50R1_MCICA_WRAPPERS ==="
    stubs_src_text, wrappers_src_text = shim_text.split(split_wrappers, maxsplit=1)

    build_dir.mkdir(parents=True, exist_ok=True)
    stubs_src = build_dir / "cy50r1_mcica_stubs.F90"
    wrappers_src = build_dir / "cy50r1_mcica_wrappers.F90"
    stubs_src.write_text(stubs_src_text, encoding="utf-8")
    wrappers_src.write_text(wrappers_src_text, encoding="utf-8")

    gen_inc_dir = build_dir / "include"
    gen_inc_dir.mkdir(parents=True, exist_ok=True)
    (gen_inc_dir / "abor1.intfb.h").write_text(_ABOR1_INTFB_H, encoding="utf-8")
    (gen_inc_dir / "posnam.intfb.h").write_text(_POSNAM_INTFB_H, encoding="utf-8")
    (gen_inc_dir / "setran.intfb.h").write_text(_SETRAN_INTFB_H, encoding="utf-8")
    (gen_inc_dir / "mcica_cld_generator.intfb.h").write_text(
        _MCICA_CLD_GENERATOR_INTFB_H, encoding="utf-8"
    )

    mod_dir = build_dir / "mod"
    obj_dir = build_dir / "obj"
    mod_dir.mkdir(parents=True, exist_ok=True)
    obj_dir.mkdir(parents=True, exist_ok=True)

    include_dirs = [
        gen_inc_dir,
        openifs_root / "ifs-source" / "arpifs" / "function",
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

    so_path = build_dir / "libopenifs_cy50r1_mcica_golden.so"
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

    lib.cy50r1_setran_rng_c.argtypes = [
        c_i,
        c_i,
        c_i,
        c_i,
        c_d,
        c_d,
        c_i,
        c_i,
        c_ip,
        c_i,
        c_i,
        c_i,
        c_dp,
        c_dp,
        c_dp,
    ]
    lib.cy50r1_setran_rng_c.restype = None

    lib.cy50r1_mcica_cld_generator_c.argtypes = [
        c_i,
        c_i,
        c_i,
        c_d,
        c_i,
        c_i,
        c_dp,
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
        c_dp,
        c_dp,
        c_dp,
        c_dp,
        c_dp,
        c_dp,
        c_dp,
        c_ip,
    ]
    lib.cy50r1_mcica_cld_generator_c.restype = None

    lib.cy50r1_mcica_cld_gen_c.argtypes = [
        c_i,
        c_i,
        c_i,
        c_d,
        c_d,
        c_i,
        c_i,
        c_dp,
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
        c_dp,
        c_dp,
        c_dp,
        c_dp,
        c_dp,
        c_ip,
        c_dp,
        c_dp,
        c_dp,
    ]
    lib.cy50r1_mcica_cld_gen_c.restype = None
    return lib


def _ptr(arr: np.ndarray) -> Any:
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double))


def _iptr(arr: np.ndarray) -> Any:
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int))


def _f64(data: Any) -> np.ndarray:
    return np.ascontiguousarray(data, dtype=np.float64)


def _to_list(arr: np.ndarray) -> list[Any]:
    return np.asarray(arr, dtype=np.float64).tolist()


def _build_setran_rng_cases(lib: ctypes.CDLL) -> list[dict[str, Any]]:
    configs: list[dict[str, Any]] = [
        {
            "name": "epoch_default",
            "kconseed": 0,
            "nindat": 20200101,
            "nsssss": 0,
            "nstep": 0,
            "tstep": 1800.0,
            "ldreseed": False,
            "ldabstime": False,
            "rtimst": 0.0,
        },
        {
            "name": "mid_forecast_positive",
            "kconseed": 123456,
            "nindat": 20200101,
            "nsssss": 43200,
            "nstep": 12,
            "tstep": 900.0,
            "ldreseed": False,
            "ldabstime": False,
            "rtimst": 0.0,
        },
        {
            "name": "negative_conseed_jan_feb",
            "kconseed": -1620000,
            "nindat": 19990215,
            "nsssss": 21600,
            "nstep": 48,
            "tstep": 1800.0,
            "ldreseed": False,
            "ldabstime": False,
            "rtimst": 0.0,
        },
        {
            "name": "reseed_leap_day",
            "kconseed": 42,
            "nindat": 20240229,
            "nsssss": 3600,
            "nstep": 7,
            "tstep": 1200.0,
            "ldreseed": True,
            "ldabstime": False,
            "rtimst": 0.0,
        },
        {
            "name": "abstime_mode",
            "kconseed": 98765,
            "nindat": 20200101,
            "nsssss": 0,
            "nstep": 5,
            "tstep": 900.0,
            "ldreseed": False,
            "ldabstime": True,
            "rtimst": 631152000.0,
        },
    ]

    n1, n2, n3 = 32, 600, 16
    results: list[dict[str, Any]] = []
    for cfg in configs:
        outseed = ctypes.c_int(0)
        x1 = np.zeros(n1, dtype=np.float64)
        x2 = np.zeros(n2, dtype=np.float64)
        x3 = np.zeros(n3, dtype=np.float64)
        lib.cy50r1_setran_rng_c(
            int(cfg["kconseed"]),
            int(cfg["nindat"]),
            int(cfg["nsssss"]),
            int(cfg["nstep"]),
            float(cfg["tstep"]),
            float(cfg["rtimst"]),
            1 if cfg["ldreseed"] else 0,
            1 if cfg["ldabstime"] else 0,
            ctypes.byref(outseed),
            n1,
            n2,
            n3,
            _ptr(x1),
            _ptr(x2),
            _ptr(x3),
        )
        results.append(
            {
                **cfg,
                "n1": n1,
                "n2_skip": n2,
                "n3": n3,
                "golden_iseed": int(outseed.value),
                "golden_x1": _to_list(x1),
                "golden_x3": _to_list(x3),
            }
        )
    return results


def _make_synthetic_xcw(nmci1: int, nmci2: int) -> np.ndarray:
    """Deterministic smooth synthetic XCW(nmci1, nmci2) table for compact Golden testing."""
    q = (np.arange(nmci1, dtype=np.float64) + 0.5) / float(nmci1)
    sigma = 0.075 + 0.025 * (np.arange(1, nmci2 + 1, dtype=np.float64))
    # Smooth positive log-normal-like quantile shape centered near unit mean
    z = np.sqrt(2.0) * (2.0 * q[:, None] - 1.0)
    s = np.log1p(sigma[None, :] ** 2)
    xcw = np.exp(np.sqrt(s) * z - 0.5 * s)
    return _f64(xcw)


def _build_mcica_cases(lib: ctypes.CDLL) -> dict[str, Any]:
    nlev, ncol, nx_loc = 6, 4, 10
    nindat, nsssss, nstep = 20200615, 43200, 16
    tstep, rplrg = 1800.0, 1.0
    nmci1, nmci2 = 24, 36
    xcw_row = _make_synthetic_xcw(nmci1, nmci2)
    xcw_col = np.asfortranarray(xcw_row, dtype=np.float64)

    # Top layer (k=0) kept clear (pnua=0) so Fortran I_TOP >= 2 avoids OOB JK-1=0 reads.
    pnua = _f64(
        [
            [0.0, 0.0, 0.0, 0.0],
            [0.35, 0.60, 0.0, 0.0],
            [0.75, 0.0, 0.45, 0.0],
            [0.50, 0.0, 0.0, 0.0],
            [0.80, 0.85, 0.0, 0.0],
            [0.25, 0.30, 0.0, 0.0],
        ]
    )
    pliqwcin = _f64(
        [
            [0.0, 0.0, 0.0, 0.0],
            [1.0e-5, 2.0e-5, 0.0, 0.0],
            [8.0e-5, 0.0, 1.2e-4, 0.0],
            [1.5e-4, 0.0, 0.0, 0.0],
            [2.4e-4, 3.0e-4, 0.0, 0.0],
            [1.1e-4, 1.8e-4, 0.0, 0.0],
        ]
    )
    picewcin = _f64(
        [
            [0.0, 0.0, 0.0, 0.0],
            [4.0e-5, 7.0e-5, 0.0, 0.0],
            [6.0e-5, 0.0, 3.0e-5, 0.0],
            [2.0e-5, 0.0, 0.0, 0.0],
            [5.0e-6, 1.0e-5, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
        ]
    )
    psnowcin = _f64(
        [
            [0.0, 0.0, 0.0, 0.0],
            [5.0e-6, 1.0e-5, 0.0, 0.0],
            [1.5e-5, 0.0, 8.0e-6, 0.0],
            [3.0e-5, 0.0, 0.0, 0.0],
            [2.0e-5, 4.0e-5, 0.0, 0.0],
            [1.0e-5, 1.5e-5, 0.0, 0.0],
        ]
    )
    prlc_cf = _f64(np.full((nlev, ncol), 2.0, dtype=np.float64))
    prlc_cf[:, 2] = 1.5
    prlc_cw = _f64(np.full((nlev, ncol), 1.0, dtype=np.float64))
    prlc_cw[:, 2] = 0.8
    psigma_qcw = _f64(
        [
            [0.5, 0.5, 0.5, 0.5],
            [0.25, 0.40, 0.55, 0.30],
            [0.50, 0.65, 0.75, 0.30],
            [0.70, 0.80, 0.45, 0.30],
            [0.85, 0.90, 0.60, 0.30],
            [0.35, 0.55, 0.50, 0.30],
        ]
    )
    pt = _f64(
        [
            [210.0, 205.0, 215.0, 212.0],
            [225.0, 222.0, 228.0, 224.0],
            [248.0, 252.0, 244.0, 246.0],
            [268.0, 272.0, 262.0, 265.0],
            [282.0, 286.0, 276.0, 279.0],
            [292.0, 297.0, 284.0, 288.0],
        ]
    )
    pap = _f64(
        [
            [15000.0, 14000.0, 16000.0, 15500.0],
            [28000.0, 27000.0, 29000.0, 28500.0],
            [45000.0, 44000.0, 46000.0, 45500.0],
            [65000.0, 64000.0, 66000.0, 65500.0],
            [85000.0, 84000.0, 86000.0, 85500.0],
            [97500.0, 97000.0, 98000.0, 97200.0],
        ]
    )
    pglat = _f64([45.25, -5.5, 72.0, -60.0])
    pglon = _f64([12.75, -120.125, 179.5, 0.0])

    # Layer depth PZF (km) for standalone MCICA_CLD_GENERATOR test
    pzf = _f64(
        [
            [2.4, 2.5, 2.3, 2.4],
            [1.9, 2.0, 1.8, 1.9],
            [1.6, 1.7, 1.5, 1.6],
            [1.3, 1.4, 1.2, 1.3],
            [0.9, 1.0, 0.85, 0.9],
            [0.0, 0.0, 0.0, 0.0],
        ]
    )
    # In-cloud water content (g/m^3) for standalone MCICA_CLD_GENERATOR
    pavg_qlw = _f64(pliqwcin * 1000.0)
    pavg_qiw = _f64(picewcin * 1000.0)
    pavg_qsw = _f64(psnowcin * 1000.0)

    modes = [
        ("pph_maxran", True, True),
        ("pph_gen", True, False),
        ("var_gen", False, False),
    ]

    cld_gen_golden: dict[str, Any] = {}
    generator_golden: dict[str, Any] = {}

    for label, ldpph, ldmaxran in modes:
        kncldy = np.zeros(ncol, dtype=np.int32)
        liq_s = np.zeros((nx_loc, nlev, ncol), dtype=np.float64)
        ice_s = np.zeros((nx_loc, nlev, ncol), dtype=np.float64)
        snw_s = np.zeros((nx_loc, nlev, ncol), dtype=np.float64)
        lib.cy50r1_mcica_cld_gen_c(
            nindat,
            nsssss,
            nstep,
            tstep,
            rplrg,
            nmci1,
            nmci2,
            _ptr(xcw_col),
            ncol,
            nlev,
            nx_loc,
            1 if ldpph else 0,
            1 if ldmaxran else 0,
            _ptr(pnua),
            _ptr(pliqwcin),
            _ptr(picewcin),
            _ptr(psnowcin),
            _ptr(prlc_cf),
            _ptr(prlc_cw),
            _ptr(pglat),
            _ptr(pglon),
            _ptr(psigma_qcw),
            _ptr(pt),
            _ptr(pap),
            _iptr(kncldy),
            _ptr(liq_s),
            _ptr(ice_s),
            _ptr(snw_s),
        )
        cld_gen_golden[label] = {
            "ldpph": ldpph,
            "ldmaxran": ldmaxran,
            "kncldy": [int(v) for v in kncldy],
            "pliqwcin_s": _to_list(liq_s),
            "picewcin_s": _to_list(ice_s),
            "psnowcin_s": _to_list(snw_s),
        }

        kncldy_g = np.zeros(ncol, dtype=np.int32)
        liq_sg = np.zeros((nx_loc, nlev, ncol), dtype=np.float64)
        ice_sg = np.zeros((nx_loc, nlev, ncol), dtype=np.float64)
        snw_sg = np.zeros((nx_loc, nlev, ncol), dtype=np.float64)
        lib.cy50r1_mcica_cld_generator_c(
            nindat,
            nsssss,
            nstep,
            tstep,
            nmci1,
            nmci2,
            _ptr(xcw_col),
            ncol,
            nlev,
            nx_loc,
            1 if ldpph else 0,
            1 if ldmaxran else 0,
            _ptr(pzf),
            _ptr(pnua),
            _ptr(pavg_qlw),
            _ptr(pavg_qiw),
            _ptr(pavg_qsw),
            _ptr(pglat),
            _ptr(pglon),
            _ptr(prlc_cf),
            _ptr(prlc_cw),
            _ptr(psigma_qcw),
            _ptr(ice_sg),
            _ptr(snw_sg),
            _ptr(liq_sg),
            _iptr(kncldy_g),
        )
        generator_golden[label] = {
            "ldpph": ldpph,
            "ldmaxran": ldmaxran,
            "kncldy": [int(v) for v in kncldy_g],
            "pliqwcin_s": _to_list(liq_sg),
            "picewcin_s": _to_list(ice_sg),
            "psnowcin_s": _to_list(snw_sg),
        }

    return {
        "nlev": nlev,
        "ncol": ncol,
        "nx_loc": nx_loc,
        "nindat": nindat,
        "nsssss": nsssss,
        "nstep": nstep,
        "tstep": tstep,
        "rplrg": rplrg,
        "nmci1": nmci1,
        "nmci2": nmci2,
        "xcw": _to_list(xcw_row),
        "pnua": _to_list(pnua),
        "pliqwcin": _to_list(pliqwcin),
        "picewcin": _to_list(picewcin),
        "psnowcin": _to_list(psnowcin),
        "pavg_qlw": _to_list(pavg_qlw),
        "pavg_qiw": _to_list(pavg_qiw),
        "pavg_qsw": _to_list(pavg_qsw),
        "pzf": _to_list(pzf),
        "prlc_cf": _to_list(prlc_cf),
        "prlc_cw": _to_list(prlc_cw),
        "psigma_qcw": _to_list(psigma_qcw),
        "pt": _to_list(pt),
        "pap": _to_list(pap),
        "pglat": _to_list(pglat),
        "pglon": _to_list(pglon),
        "mcica_cld_gen": cld_gen_golden,
        "mcica_cld_generator": generator_golden,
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
            "routine_or_api": "SETRAN,RANDOM_NUMBERS_MIX,MCICA_CLD_GENERATOR,MCICA_CLD_GEN",
            "compiler_or_env": compiler_or_env,
            "generated_by": "tools/golden_drivers/gen_openifs_cy50r1_mcica.py",
            "precision": "f64",
        },
        "cases": {
            "setran_rng": _build_setran_rng_cases(lib),
            "mcica": _build_mcica_cases(lib),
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
        prefix="cy50r1_mcica_", ignore_cleanup_errors=True
    ) as tmp:
        tmp_path = pathlib.Path(tmp)
        openifs_root = args.openifs_dir or (tmp_path / "openifs")
        if args.openifs_dir is None:
            fetch_upstream_tree(openifs_root)
        so_path = _compile_shared(openifs_root, tmp_path / "build", fc=args.fc)
        lib = _bind_library(so_path)
        payload = _build_fixture(lib, compiler_or_env=_compiler_id(args.fc))

    out_path = args.out_dir / "openifs_cy50r1_mcica_v1.json"
    write_golden_fixture(out_path, payload, repo_root=REPO_ROOT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
