#!/usr/bin/env python3
"""Generate version-pinned official OpenIFS CY49R1 convection Golden fixtures.

Compiles unmodified ECMWF OpenIFS CY49R1 convection, CAPE/CIN, plume ascent,
EDMF PBL type, and lightning/lightning-NOx routines (SUCUMF, SATUR, CUADJTQ,
CUADJTQS, CUANCAPE2, CUININ, CUBASEN, CUBASMCN, CUENTR, CUASCN, CUCCDIA,
VDFEIS, VDFHGHTN, CULIGHT, CULINOX) together with
``openifs_cy49r1_convection_shim.F90`` inside a temporary build directory,
executes all diagnostic cases, and emits
``tests/fixtures/golden/openifs_cy49r1_physics_convection_v1.json``.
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
SHIM_PATH = DRIVER_DIR / "openifs_cy49r1_convection_shim.F90"
INCLUDE_CY49R1_DIR = DRIVER_DIR / "include_cy49r1"
DEFAULT_OUT_DIR = REPO_ROOT / "tests" / "fixtures" / "golden"

UPSTREAM_PARKIND = "ifs-source/contrib/fiat/src/parkind/parkind1.F90"

UPSTREAM_MODULE_SRCS: tuple[str, ...] = (
    "ifs-source/arpifs/module/yomdyncore.F90",
    "ifs-source/arpifs/module/yomcst.F90",
    "ifs-source/arpifs/module/yoethf.F90",
    "ifs-source/arpifs/module/yoephli.F90",
    "ifs-source/arpifs/module/parphy.F90",
    "ifs-source/arpifs/module/yoephy.F90",
    "ifs-source/arpifs/module/yoevdf.F90",
    "ifs-source/arpifs/module/yoecumf.F90",
    "ifs-source/arpifs/module/yoecldp.F90",
    "ifs-source/arpifs/module/yomchem.F90",
    "ifs-source/arpifs/module/yomsta.F90",
    "ifs-source/arpifs/module/yomdimv.F90",
)

UPSTREAM_PHYSICS_SRCS: tuple[str, ...] = (
    "ifs-source/arpifs/phys_ec/sucumf.F90",
    "ifs-source/arpifs/phys_ec/satur.F90",
    "ifs-source/arpifs/phys_ec/cuadjtq.F90",
    "ifs-source/arpifs/phys_ec/cuadjtqs.F90",
    "ifs-source/arpifs/phys_ec/cuancape2.F90",
    "ifs-source/arpifs/phys_ec/cuinin.F90",
    "ifs-source/arpifs/phys_ec/cubasen.F90",
    "ifs-source/arpifs/phys_ec/cubasmcn.F90",
    "ifs-source/arpifs/phys_ec/cuentr.F90",
    "ifs-source/arpifs/phys_ec/cuascn.F90",
    "ifs-source/arpifs/phys_ec/cuccdia.F90",
    "ifs-source/arpifs/phys_ec/vdfeis.F90",
    "ifs-source/arpifs/phys_ec/vdfhghtn.F90",
    "ifs-source/arpifs/phys_ec/culight.F90",
    "ifs-source/arpifs/phys_ec/culinox.F90",
)

UPSTREAM_HEADERS: tuple[str, ...] = (
    "ifs-source/arpifs/function/fcttrm.func.h",
    "ifs-source/arpifs/function/fcttre.func.h",
    "ifs-source/arpifs/function/cuadjtq.func.h",
    "ifs-source/arpifs/namelist/namcumf.nam.h",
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
RVTMP2 = (4.0 * _RV) / CP_D - 1.0

_SATUR_INTFB_H = """\
INTERFACE
SUBROUTINE SATUR(YDTHF, YDCST, KIDIA, KFDIA, KLON, KTDIA, KLEV, LDPHYLIN, &
  & PAPRSF, PT, PQSAT, KFLAG)
  USE PARKIND1, ONLY : JPIM, JPRB
  USE YOMCST, ONLY : TCST
  USE YOETHF, ONLY : TTHF
  TYPE(TTHF), INTENT(IN) :: YDTHF
  TYPE(TCST), INTENT(IN) :: YDCST
  INTEGER(KIND=JPIM), INTENT(IN) :: KIDIA, KFDIA, KLON, KTDIA, KLEV, KFLAG
  LOGICAL, INTENT(IN) :: LDPHYLIN
  REAL(KIND=JPRB), INTENT(IN) :: PAPRSF(KLON, KLEV), PT(KLON, KLEV)
  REAL(KIND=JPRB), INTENT(OUT) :: PQSAT(KLON, KLEV)
END SUBROUTINE SATUR
END INTERFACE
"""

_CUADJTQ_INTFB_H = """\
INTERFACE
SUBROUTINE CUADJTQ(YDTHF, YDCST, YDEPHLI, KIDIA, KFDIA, KLON, KLEV, KK, &
  & PSP, PT, PQ, LDFLAG, KCALL, LDOFLAG)
  USE PARKIND1, ONLY : JPIM, JPRB
  USE YOMCST, ONLY : TCST
  USE YOETHF, ONLY : TTHF
  USE YOEPHLI, ONLY : TEPHLI
  TYPE(TTHF), INTENT(IN) :: YDTHF
  TYPE(TCST), INTENT(IN) :: YDCST
  TYPE(TEPHLI), INTENT(IN) :: YDEPHLI
  INTEGER(KIND=JPIM), INTENT(IN) :: KLON, KLEV, KIDIA, KFDIA, KK, KCALL
  REAL(KIND=JPRB), INTENT(IN) :: PSP(KLON)
  REAL(KIND=JPRB), INTENT(INOUT) :: PT(KLON, KLEV), PQ(KLON, KLEV)
  LOGICAL, INTENT(IN) :: LDFLAG(KLON)
  LOGICAL, OPTIONAL, INTENT(IN) :: LDOFLAG(KLON)
END SUBROUTINE CUADJTQ
END INTERFACE
"""

_CUADJTQS_INTFB_H = """\
INTERFACE
SUBROUTINE CUADJTQS(YDTHF, YDCST, KIDIA, KFDIA, KLON, KLEV, KK, &
  & PSP, PT, PQ, LDFLAG, KCALL)
  USE PARKIND1, ONLY : JPIM, JPRB
  USE YOMCST, ONLY : TCST
  USE YOETHF, ONLY : TTHF
  TYPE(TTHF), INTENT(IN) :: YDTHF
  TYPE(TCST), INTENT(IN) :: YDCST
  INTEGER(KIND=JPIM), INTENT(IN) :: KLON, KLEV, KIDIA, KFDIA, KK, KCALL
  REAL(KIND=JPRB), INTENT(IN) :: PSP(KLON)
  REAL(KIND=JPRB), INTENT(INOUT) :: PT(KLON, KLEV), PQ(KLON, KLEV)
  LOGICAL, INTENT(IN) :: LDFLAG(KLON)
END SUBROUTINE CUADJTQS
END INTERFACE
"""

_CUININ_INTFB_H = """\
INTERFACE
SUBROUTINE CUININ(YDCST, YDTHF, YDEPHLI, YDECUMF, KIDIA, KFDIA, KLON, KLEV, &
  & PTEN, PQEN, PQSEN, PUEN, PVEN, PGEO, PAPH, KLAB, &
  & PTENH, PQENH, PQSENH, PGEOH, PTU, PQU, PTD, PQD, PUU, PVU, PUD, PVD, PLU)
  USE PARKIND1, ONLY : JPIM, JPRB
  USE YOMCST, ONLY : TCST
  USE YOETHF, ONLY : TTHF
  USE YOEPHLI, ONLY : TEPHLI
  USE YOECUMF, ONLY : TECUMF
  TYPE(TCST), INTENT(IN) :: YDCST
  TYPE(TTHF), INTENT(IN) :: YDTHF
  TYPE(TEPHLI), INTENT(IN) :: YDEPHLI
  TYPE(TECUMF), INTENT(IN) :: YDECUMF
  INTEGER(KIND=JPIM), INTENT(IN) :: KLON, KLEV, KIDIA, KFDIA
  REAL(KIND=JPRB), INTENT(IN) :: PTEN(KLON, KLEV), PQEN(KLON, KLEV), PQSEN(KLON, KLEV)
  REAL(KIND=JPRB), INTENT(IN) :: PUEN(KLON, KLEV), PVEN(KLON, KLEV)
  REAL(KIND=JPRB), INTENT(IN) :: PGEO(KLON, KLEV), PAPH(KLON, KLEV+1), PGEOH(KLON, KLEV+1)
  INTEGER(KIND=JPIM), INTENT(OUT) :: KLAB(KLON, KLEV)
  REAL(KIND=JPRB), INTENT(INOUT) :: PTENH(KLON, KLEV), PQSENH(KLON, KLEV)
  REAL(KIND=JPRB), INTENT(OUT) :: PQENH(KLON, KLEV)
  REAL(KIND=JPRB), INTENT(OUT) :: PTU(KLON, KLEV), PQU(KLON, KLEV)
  REAL(KIND=JPRB), INTENT(OUT) :: PTD(KLON, KLEV), PQD(KLON, KLEV)
  REAL(KIND=JPRB), INTENT(OUT) :: PUU(KLON, KLEV), PVU(KLON, KLEV)
  REAL(KIND=JPRB), INTENT(OUT) :: PUD(KLON, KLEV), PVD(KLON, KLEV), PLU(KLON, KLEV)
END SUBROUTINE CUININ
END INTERFACE
"""

_CUBASEN_INTFB_H = """\
INTERFACE
SUBROUTINE CUBASEN(PPLDARE, PPLRG, YDTHF, YDCST, YDEPHLI, YDECLDP, YDECUMF, YDSPP_CONFIG, &
  & KIDIA, KFDIA, KLON, KLEV, KINDEX, LDMIXS, LDLAND, LDTDKMF, &
  & PTENH, PQENH, PGEOH, PAPH, PQHFL, PAHFS, PTENQA, PGP2DSPP, PKMFL, &
  & PTEN, PQEN, PQSEN, PGEO, PTU, PQU, PLU, PWU2H, PWUBASE, &
  & KLAB, LDCUM, LDSC, KCBOT, KBOTSC, KCTOP, KDPL, PCAPE)
  USE PARKIND1, ONLY : JPIM, JPRB
  USE YOMCST, ONLY : TCST
  USE YOETHF, ONLY : TTHF
  USE YOEPHLI, ONLY : TEPHLI
  USE YOECLDP, ONLY : TECLDP
  USE YOECUMF, ONLY : TECUMF
  USE SPP_MOD, ONLY : TSPP_CONFIG
  REAL(KIND=JPRB), INTENT(IN) :: PPLDARE, PPLRG
  TYPE(TTHF), INTENT(IN) :: YDTHF
  TYPE(TCST), INTENT(IN) :: YDCST
  TYPE(TEPHLI), INTENT(IN) :: YDEPHLI
  TYPE(TECLDP), INTENT(IN) :: YDECLDP
  TYPE(TECUMF), INTENT(IN) :: YDECUMF
  TYPE(TSPP_CONFIG), INTENT(IN) :: YDSPP_CONFIG
  INTEGER(KIND=JPIM), INTENT(IN) :: KLON, KLEV, KIDIA, KFDIA, KINDEX
  LOGICAL, INTENT(IN) :: LDMIXS, LDLAND(KLON), LDTDKMF
  REAL(KIND=JPRB), INTENT(IN) :: PTENH(KLON, KLEV), PQENH(KLON, KLEV), PTENQA(KLON, KLEV)
  REAL(KIND=JPRB), INTENT(IN) :: PGEOH(KLON, KLEV+1), PAPH(KLON, KLEV+1)
  REAL(KIND=JPRB), INTENT(IN) :: PQHFL(KLON, KLEV+1), PAHFS(KLON, KLEV+1)
  REAL(KIND=JPRB), INTENT(IN) :: PGP2DSPP(KLON, YDSPP_CONFIG%SM%NRFTOTAL), PKMFL(KLON)
  REAL(KIND=JPRB), INTENT(IN) :: PTEN(KLON, KLEV), PQEN(KLON, KLEV), PQSEN(KLON, KLEV), PGEO(KLON, KLEV)
  REAL(KIND=JPRB), INTENT(INOUT) :: PTU(KLON, KLEV), PQU(KLON, KLEV), PLU(KLON, KLEV), PWU2H(KLON, KLEV)
  REAL(KIND=JPRB), INTENT(OUT) :: PWUBASE(KLON), PCAPE(KLON)
  INTEGER(KIND=JPIM), INTENT(INOUT) :: KLAB(KLON, KLEV), KCBOT(KLON)
  LOGICAL, INTENT(INOUT) :: LDCUM(KLON)
  LOGICAL, INTENT(OUT) :: LDSC(KLON)
  INTEGER(KIND=JPIM), INTENT(OUT) :: KBOTSC(KLON), KCTOP(KLON), KDPL(KLON)
END SUBROUTINE CUBASEN
END INTERFACE
"""

_CUBASMCN_INTFB_H = """\
INTERFACE
SUBROUTINE CUBASMCN(YDCST, YDECUMF, KIDIA, KFDIA, KLON, KLEV, KK, &
  & PTEN, PQEN, PQSEN, PVERVEL, PGEO, PGEOH, LDCUM, KTYPE, KLAB, &
  & KCBOT, PMFU, PMFUB, PLRAIN, PTU, PQU, PLU, PMFUS, PMFUQ, PMFUL, PDMFUP)
  USE PARKIND1, ONLY : JPIM, JPRB
  USE YOMCST, ONLY : TCST
  USE YOECUMF, ONLY : TECUMF
  TYPE(TCST), INTENT(IN) :: YDCST
  TYPE(TECUMF), INTENT(IN) :: YDECUMF
  INTEGER(KIND=JPIM), INTENT(IN) :: KLON, KLEV, KIDIA, KFDIA, KK
  REAL(KIND=JPRB), INTENT(IN) :: PTEN(KLON, KLEV), PQEN(KLON, KLEV), PQSEN(KLON, KLEV)
  REAL(KIND=JPRB), INTENT(IN) :: PVERVEL(KLON, KLEV), PGEO(KLON, KLEV), PGEOH(KLON, KLEV+1)
  LOGICAL, INTENT(IN) :: LDCUM(KLON)
  INTEGER(KIND=JPIM), INTENT(OUT) :: KTYPE(KLON), KCBOT(KLON)
  INTEGER(KIND=JPIM), INTENT(INOUT) :: KLAB(KLON, KLEV)
  REAL(KIND=JPRB), INTENT(OUT) :: PMFU(KLON, KLEV), PMFUB(KLON), PLRAIN(KLON, KLEV)
  REAL(KIND=JPRB), INTENT(OUT) :: PTU(KLON, KLEV), PQU(KLON, KLEV), PLU(KLON, KLEV)
  REAL(KIND=JPRB), INTENT(OUT) :: PMFUS(KLON, KLEV), PMFUQ(KLON, KLEV), PMFUL(KLON, KLEV), PDMFUP(KLON, KLEV)
END SUBROUTINE CUBASMCN
END INTERFACE
"""

_CUENTR_INTFB_H = """\
INTERFACE
SUBROUTINE CUENTR(YDCST, YDECUMF, YDSPP_CONFIG, KIDIA, KFDIA, KLON, KLEV, &
  & KK, KCBOT, KTYPE, LDCUM, LDWORK, PQSEN, PAPH, PGEOH, PMFU, PGP2DSPP, PDMFEN, PDMFDE)
  USE PARKIND1, ONLY : JPIM, JPRB
  USE YOMCST, ONLY : TCST
  USE YOECUMF, ONLY : TECUMF
  USE SPP_MOD, ONLY : TSPP_CONFIG
  TYPE(TCST), INTENT(IN) :: YDCST
  TYPE(TECUMF), INTENT(IN) :: YDECUMF
  TYPE(TSPP_CONFIG), INTENT(IN) :: YDSPP_CONFIG
  INTEGER(KIND=JPIM), INTENT(IN) :: KLON, KLEV, KIDIA, KFDIA, KK
  INTEGER(KIND=JPIM), INTENT(IN) :: KCBOT(KLON), KTYPE(KLON)
  LOGICAL, INTENT(IN) :: LDCUM(KLON), LDWORK
  REAL(KIND=JPRB), INTENT(IN) :: PQSEN(KLON, KLEV), PAPH(KLON, KLEV+1), PGEOH(KLON, KLEV+1)
  REAL(KIND=JPRB), INTENT(IN) :: PMFU(KLON, KLEV), PGP2DSPP(KLON, YDSPP_CONFIG%SM%NRFTOTAL)
  REAL(KIND=JPRB), INTENT(OUT) :: PDMFEN(KLON), PDMFDE(KLON)
END SUBROUTINE CUENTR
END INTERFACE
"""

_VDFEIS_INTFB_H = """\
INTERFACE
SUBROUTINE VDFEIS(YDECUMF, KIDIA, KFDIA, KLON, KLEV, LDCLCOMP, &
  & PT, PQ, PAP, PGEO, PLCL, PEIS)
  USE PARKIND1, ONLY : JPIM, JPRB
  USE YOECUMF, ONLY : TECUMF
  TYPE(TECUMF), INTENT(IN) :: YDECUMF
  INTEGER(KIND=JPIM), INTENT(IN) :: KLON, KLEV, KIDIA, KFDIA
  LOGICAL, INTENT(IN) :: LDCLCOMP
  REAL(KIND=JPRB), INTENT(IN) :: PT(KLON, KLEV), PQ(KLON, KLEV)
  REAL(KIND=JPRB), INTENT(IN) :: PAP(KLON, KLEV), PGEO(KLON, KLEV), PLCL(KLON)
  REAL(KIND=JPRB), INTENT(OUT) :: PEIS(KLON)
END SUBROUTINE VDFEIS
END INTERFACE
"""


def fetch_upstream_tree(dest_root: pathlib.Path) -> None:
    """Download the pinned CY49R1 upstream files directly without proxy."""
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


def _compile_cy49r1_convection_shared(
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
    stubs_src = build_dir / "cy49r1_convection_stubs.F90"
    wrappers_src = build_dir / "cy49r1_convection_wrappers.F90"
    stubs_src.write_text(stubs_src_text, encoding="utf-8")
    wrappers_src.write_text(wrappers_src_text, encoding="utf-8")

    gen_inc_dir = build_dir / "include"
    gen_inc_dir.mkdir(parents=True, exist_ok=True)
    for fname, body in (
        ("satur.intfb.h", _SATUR_INTFB_H),
        ("cuadjtq.intfb.h", _CUADJTQ_INTFB_H),
        ("cuadjtqs.intfb.h", _CUADJTQS_INTFB_H),
        ("cuinin.intfb.h", _CUININ_INTFB_H),
        ("cubasen.intfb.h", _CUBASEN_INTFB_H),
        ("cubasmcn.intfb.h", _CUBASMCN_INTFB_H),
        ("cuentr.intfb.h", _CUENTR_INTFB_H),
        ("vdfeis.intfb.h", _VDFEIS_INTFB_H),
    ):
        (gen_inc_dir / fname).write_text(body, encoding="utf-8")

    mod_dir = build_dir / "mod"
    obj_dir = build_dir / "obj"
    mod_dir.mkdir(parents=True, exist_ok=True)
    obj_dir.mkdir(parents=True, exist_ok=True)

    include_dirs = [
        gen_inc_dir,
        INCLUDE_CY49R1_DIR,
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
        _compile_unit(
            fc,
            src,
            obj,
            include_dirs=include_dirs,
            mod_dir=mod_dir,
        )
        objs.append(obj)

    so_path = build_dir / "libopenifs_cy49r1_convection_golden.so"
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

    lib.cy49r1_convection_init_constants_c.argtypes = []
    lib.cy49r1_convection_set_stpre_c.argtypes = [c_i, c_dp, c_ip]
    lib.cy49r1_get_convection_constants_c.argtypes = [c_dp, c_ip]
    lib.cy49r1_satur_c.argtypes = [c_i, c_i, c_i, c_i, c_i, c_dp, c_dp, c_dp]
    lib.cy49r1_cuancape2_c.argtypes = [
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
        c_dp,
        c_dp,
    ]
    lib.cy49r1_cuinin_c.argtypes = [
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
    ]
    lib.cy49r1_cubasen_c.argtypes = [
        c_i,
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
        c_dp,
        c_dp,
        c_dp,
        c_dp,
        c_dp,
        c_dp,
        c_ip,
        c_ip,
        c_ip,
        c_ip,
        c_ip,
        c_ip,
        c_ip,
        c_dp,
    ]
    lib.cy49r1_vdfhghtn_c.argtypes = [
        c_i,
        c_i,
        c_d,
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
        c_ip,
        c_ip,
        c_ip,
        c_dp,
        c_dp,
        c_dp,
        c_ip,
    ]
    lib.cy49r1_cuascn_c.argtypes = [
        c_i,
        c_i,
        c_i,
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
        c_dp,
        c_dp,
        c_dp,
        c_dp,
        c_dp,
        c_dp,
        c_dp,
        c_dp,
        c_ip,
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
        c_ip,
        c_ip,
        c_ip,
        c_ip,
        c_dp,
        c_dp,
        c_dp,
    ]
    lib.cy49r1_cuccdia_c.argtypes = [
        c_i,
        c_i,
        c_i,
        c_i,
        c_i,
        c_i,
        c_i,
        c_ip,
        c_ip,
        c_ip,
        c_dp,
        c_dp,
        c_dp,
        c_dp,
        c_dp,
        c_ip,
        c_ip,
    ]
    lib.cy49r1_culight_c.argtypes = [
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
        c_ip,
        c_dp,
        c_dp,
        c_dp,
        c_dp,
        c_dp,
        c_dp,
        c_dp,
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
    ]
    lib.cy49r1_culinox_c.argtypes = [
        c_i,
        c_i,
        c_i,
        c_d,
        c_dp,
        c_dp,
        c_dp,
        c_dp,
        c_ip,
        c_ip,
        c_dp,
        c_ip,
        c_dp,
        c_dp,
        c_dp,
        c_dp,
    ]

    lib.cy49r1_convection_init_constants_c()
    return lib


def _f64(arr: Any) -> np.ndarray:
    return np.ascontiguousarray(arr, dtype=np.float64)


def _i32(arr: Any) -> np.ndarray:
    return np.ascontiguousarray(arr, dtype=np.int32)


def _ptr_f64(arr: np.ndarray) -> Any:
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double))


def _ptr_i32(arr: np.ndarray) -> Any:
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int))


def _set_stpre(lib: ctypes.CDLL, stpre: np.ndarray) -> dict[str, int]:
    st = _f64(stpre)
    njkt = _i32(np.zeros(8))
    lib.cy49r1_convection_set_stpre_c(int(st.size), _ptr_f64(st), _ptr_i32(njkt))
    return {f"njkt{i + 1}": int(njkt[i]) for i in range(8)}


def _satur_q(
    lib: ctypes.CDLL, pap: np.ndarray, pt: np.ndarray, kflag: int = 1
) -> np.ndarray:
    nlev, ncol = pap.shape
    qs = _f64(np.zeros((nlev, ncol)))
    lib.cy49r1_satur_c(
        ncol, nlev, 1, kflag, 0, _ptr_f64(pap), _ptr_f64(pt), _ptr_f64(qs)
    )
    return qs


def _hydrostatic_z_half(
    paph: np.ndarray, pt: np.ndarray, pq: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Compute hydrostatic full- and half-level heights (m) from surface z=0."""
    nlev, ncol = pt.shape
    z_half = np.zeros((nlev + 1, ncol), dtype=np.float64)
    z_full = np.zeros((nlev, ncol), dtype=np.float64)
    for jk in range(nlev - 1, -1, -1):
        tv = pt[jk] * (1.0 + RETV * pq[jk])
        dz = (_RD * tv / RG) * np.log(paph[jk + 1] / paph[jk])
        z_half[jk] = z_half[jk + 1] + dz
        z_full[jk] = 0.5 * (z_half[jk] + z_half[jk + 1])
    return z_full, z_half


def _make_standard_grid(nlev: int = 18) -> tuple[np.ndarray, np.ndarray]:
    """Return monotonic (p_half[nlev+1], p_full[nlev]) spanning 1000 Pa .. 101325 Pa."""
    p_half = np.array(
        [
            1000.0,
            3500.0,
            7500.0,
            12500.0,
            20000.0,
            30000.0,
            38000.0,
            46000.0,
            54000.0,
            62000.0,
            70000.0,
            77000.0,
            83000.0,
            88000.0,
            92000.0,
            95500.0,
            98500.0,
            100300.0,
            101325.0,
        ],
        dtype=np.float64,
    )
    assert p_half.size == nlev + 1
    p_full = 0.5 * (p_half[:-1] + p_half[1:])
    return p_half, p_full


def _build_constants_payload(lib: ctypes.CDLL) -> dict[str, Any]:
    out_vals = _f64(np.zeros(28))
    out_flags = _i32(np.zeros(12))
    lib.cy49r1_get_convection_constants_c(_ptr_f64(out_vals), _ptr_i32(out_flags))
    _, p_full = _make_standard_grid(18)
    njkt_18 = _set_stpre(lib, p_full)
    return {
        "entrorg": float(out_vals[0]),
        "entr_rh": float(out_vals[1]),
        "entshalp": float(out_vals[2]),
        "detrpen": float(out_vals[3]),
        "entstpc1": float(out_vals[4]),
        "entstpc2": float(out_vals[5]),
        "entstpc3": float(out_vals[6]),
        "entrdd": float(out_vals[7]),
        "rmfdeps": float(out_vals[8]),
        "rprcon": float(out_vals[9]),
        "rmfcmin": float(out_vals[10]),
        "rmflia": float(out_vals[11]),
        "rmfcfl": float(out_vals[12]),
        "rdepths": float(out_vals[13]),
        "rmincin": float(out_vals[14]),
        "rlmin": float(out_vals[15]),
        "reisthsc": float(out_vals[16]),
        "rchem_linox_scaling": float(out_vals[17]),
        "rticecu": float(out_vals[18]),
        "rtbercu": float(out_vals[19]),
        "rtwat_rticecu_r": float(out_vals[20]),
        "rtice": float(out_vals[21]),
        "rtwat": float(out_vals[22]),
        "ra": float(out_vals[23]),
        "rnavo": float(out_vals[24]),
        "rdayi": float(out_vals[25]),
        "rpi": float(out_vals[26]),
        "rg": float(out_vals[27]),
        "lmfpen": bool(out_flags[0]),
        "lmfscv": bool(out_flags[1]),
        "lmfmid": bool(out_flags[2]),
        "lmfdd": bool(out_flags[3]),
        "lmfglac": bool(out_flags[4]),
        "lscvliq": bool(out_flags[5]),
        "lmfwetb": bool(out_flags[6]),
        "lphylin": bool(out_flags[7]),
        "lchem_cshape": bool(out_flags[8]),
        "nlimode": int(out_flags[9]),
        "nradfr": int(out_flags[10]),
        "njkt_18lev_p_ref": p_full.tolist(),
        "njkt_18lev": njkt_18,
    }


def _build_cuancape2_cases(lib: ctypes.CDLL) -> dict[str, Any]:
    # 4 columns x 18 levels:
    # 0: tropical_unstable (high surface MUCAPE & MLCAPE, low CIN)
    # 1: elevated_convection (cool dry boundary layer + warm moist elevated layer near 800 hPa)
    # 2: strongly_capped_cin (warm moist boundary layer + strong 850-770 hPa inversion cap)
    # 3: dry_stable (zero CAPE across all parcels)
    nlev, ncol = 18, 4
    p_half_1d, p_full_1d = _make_standard_grid(nlev)
    njkt = _set_stpre(lib, p_full_1d)
    paph = _f64(np.repeat(p_half_1d[:, None], ncol, axis=1))
    pap = _f64(np.repeat(p_full_1d[:, None], ncol, axis=1))

    # Base standard-atmosphere-like temperature on log(p)
    ln_ratio = np.log(101325.0 / p_full_1d)
    t = np.zeros((nlev, ncol), dtype=np.float64)
    q = np.zeros((nlev, ncol), dtype=np.float64)

    # Col 0: tropical unstable
    t[:, 0] = np.maximum(
        198.0,
        302.5
        - 52.0 * ln_ratio
        + 4.0 * np.exp(-(((p_full_1d - 95000.0) / 12000.0) ** 2)),
    )
    t[:4, 0] = np.array([218.0, 206.0, 200.0, 206.0])
    # Col 1: elevated convection (cold dry surface, warm moist peak at 830 hPa)
    t[:, 1] = np.maximum(205.0, 286.0 - 49.0 * ln_ratio)
    t[11:14, 1] += np.array([2.5, 5.5, 4.0])
    t[15:, 1] -= np.array([3.0, 6.0, 8.0])
    # Col 2: strongly capped CIN (warm moist surface, sharp warm cap at 850-770 hPa, steep above)
    t[:, 2] = np.maximum(202.0, 301.0 - 54.0 * ln_ratio)
    t[10:14, 2] += np.array([2.0, 7.5, 8.5, 4.0])
    # Col 3: dry stable
    t[:, 3] = np.maximum(212.0, 280.0 - 34.0 * ln_ratio)
    t = _f64(t)

    qs = _satur_q(lib, pap, t, kflag=2)
    rh = np.zeros((nlev, ncol), dtype=np.float64)
    rh[:, 0] = np.where(
        p_full_1d >= 85000.0, 0.86, np.where(p_full_1d >= 40000.0, 0.65, 0.25)
    )
    rh[:, 1] = np.where((p_full_1d <= 86000.0) & (p_full_1d >= 74000.0), 0.90, 0.35)
    rh[15:, 1] = 0.30
    rh[:, 2] = np.where(
        p_full_1d >= 90000.0, 0.88, np.where(p_full_1d >= 50000.0, 0.45, 0.20)
    )
    rh[:, 3] = 0.20
    q = _f64(np.clip(rh * qs, 1.0e-6, 0.035))

    golden: dict[str, Any] = {}
    for lphylin_int, key in ((0, "nonlinear"), (1, "linear")):
        pcape = _f64(np.zeros((4, ncol)))
        pcin = _f64(np.zeros((3, ncol)))
        ppdepl = _f64(np.zeros(ncol))
        lib.cy49r1_cuancape2_c(
            ncol,
            nlev,
            lphylin_int,
            njkt["njkt1"],
            njkt["njkt2"],
            njkt["njkt4"],
            _ptr_f64(pap),
            _ptr_f64(paph),
            _ptr_f64(t),
            _ptr_f64(q),
            _ptr_f64(pcape),
            _ptr_f64(pcin),
            _ptr_f64(ppdepl),
        )
        golden[key] = {
            "cape_thetae": pcape[0].tolist(),
            "mucape": pcape[1].tolist(),
            "mlcape_50": pcape[2].tolist(),
            "mlcape_100": pcape[3].tolist(),
            "mucin": pcin[0].tolist(),
            "mlcin_50": pcin[1].tolist(),
            "mlcin_100": pcin[2].tolist(),
            "p_depl": ppdepl.tolist(),
        }

    # Sanity assertions: all 4 regimes behave distinctly
    assert golden["nonlinear"]["mucape"][0] > 500.0
    assert golden["nonlinear"]["mucape"][1] > golden["nonlinear"]["mlcape_50"][1] + 50.0
    assert golden["nonlinear"]["p_depl"][1] < 90000.0
    assert golden["nonlinear"]["mucin"][2] > 20.0
    assert golden["nonlinear"]["mucape"][3] == 0.0

    return {
        "nlev": nlev,
        "ncol": ncol,
        "regimes": [
            "tropical_unstable",
            "elevated_convection",
            "strongly_capped_cin",
            "dry_stable",
        ],
        "njkt1": njkt["njkt1"],
        "njkt2": njkt["njkt2"],
        "njkt4": njkt["njkt4"],
        "pap": pap.tolist(),
        "paph": paph.tolist(),
        "pt": t.tolist(),
        "pq": q.tolist(),
        "golden": golden,
    }


def _build_cuinin_cubasen_cases(lib: ctypes.CDLL) -> dict[str, Any]:
    # 5 columns x 18 levels:
    # 0: deep_convective_land
    # 1: deep_convective_ocean
    # 2: shallow_cumulus
    # 3: stratocumulus_capped
    # 4: stable_column
    nlev, ncol = 18, 5
    p_half_1d, p_full_1d = _make_standard_grid(nlev)
    njkt = _set_stpre(lib, p_full_1d)
    paph = _f64(np.repeat(p_half_1d[:, None], ncol, axis=1))
    pap = _f64(np.repeat(p_full_1d[:, None], ncol, axis=1))

    ln_ratio = np.log(101325.0 / p_full_1d)
    t = np.zeros((nlev, ncol), dtype=np.float64)
    # 0: deep land (superadiabatic near sfc, unstable aloft)
    t[:, 0] = np.maximum(200.0, 303.0 - 52.0 * ln_ratio)
    t[-1, 0] += 1.5
    # 1: deep ocean
    t[:, 1] = np.maximum(200.0, 301.0 - 50.5 * ln_ratio)
    t[-1, 1] += 1.0
    # 2: shallow cumulus (well-mixed humid BL up to ~800 hPa, capped above 760 hPa)
    t[:, 2] = np.maximum(205.0, 297.0 - 50.0 * ln_ratio)
    t[11:, 2] = 298.0 - 78.0 * ln_ratio[11:]
    t[:11, 2] += 11.0
    # 3: stratocumulus (cool moist BL up to ~880 hPa, sharp inversion lid above 870 hPa)
    t[:, 3] = np.maximum(208.0, 289.0 - 42.0 * ln_ratio)
    t[13:, 3] = 291.0 - 78.0 * ln_ratio[13:]
    t[:13, 3] += 11.0
    # 4: stable column
    t[:, 4] = np.maximum(215.0, 278.0 - 30.0 * ln_ratio)
    t = _f64(t)

    qs = _satur_q(lib, pap, t, kflag=1)
    rh = np.zeros((nlev, ncol), dtype=np.float64)
    rh[:, 0] = np.where(p_full_1d >= 85000.0, 0.85, 0.65)
    rh[:, 1] = np.where(p_full_1d >= 85000.0, 0.88, 0.70)
    rh[:, 2] = np.where(p_full_1d >= 77000.0, 0.88, 0.30)
    rh[:, 3] = np.where(p_full_1d >= 88000.0, 0.91, 0.25)
    rh[:, 4] = 0.30
    q = _f64(np.clip(rh * qs, 1.0e-6, 0.03))
    qs_sat = _satur_q(lib, pap, t, kflag=1)

    z_full, z_half = _hydrostatic_z_half(paph, t, q)
    pgeo = _f64(z_full * RG)
    pgeoh = _f64(z_half * RG)
    u = _f64(np.linspace(15.0, 4.0, nlev)[:, None] * np.ones((1, ncol)))
    v = _f64(np.linspace(-4.0, 2.0, nlev)[:, None] * np.ones((1, ncol)))

    ldland = _i32([1, 0, 0, 0, 1])
    pqhfl = _f64(np.zeros((nlev + 1, ncol)))
    pahfs = _f64(np.zeros((nlev + 1, ncol)))
    # Upward surface fluxes are negative in IFS CUBASEN
    pqhfl[-1, :] = [-8.0e-5, -7.0e-5, -4.5e-5, -3.0e-5, 1.0e-6]
    pahfs[-1, :] = [-180.0, -90.0, -75.0, -55.0, 25.0]
    ptenqa = _f64(np.zeros((nlev, ncol)))
    ptenqa[-3:, 0] = 2.0e-7
    pkmfl = _f64([0.25, 0.18, 0.12, 0.10, 0.02])

    # Run CUININ
    klab_ini = _i32(np.zeros((nlev, ncol)))
    ptenh = _f64(np.zeros((nlev, ncol)))
    pqenh = _f64(np.zeros((nlev, ncol)))
    pqsenh = _f64(np.zeros((nlev, ncol)))
    ptu_i = _f64(np.zeros((nlev, ncol)))
    pqu_i = _f64(np.zeros((nlev, ncol)))
    ptd_i = _f64(np.zeros((nlev, ncol)))
    pqd_i = _f64(np.zeros((nlev, ncol)))
    puu_i = _f64(np.zeros((nlev, ncol)))
    pvu_i = _f64(np.zeros((nlev, ncol)))
    pud_i = _f64(np.zeros((nlev, ncol)))
    pvd_i = _f64(np.zeros((nlev, ncol)))
    plu_i = _f64(np.zeros((nlev, ncol)))

    lib.cy49r1_cuinin_c(
        ncol,
        nlev,
        0,
        njkt["njkt2"],
        _ptr_f64(t),
        _ptr_f64(q),
        _ptr_f64(qs_sat),
        _ptr_f64(u),
        _ptr_f64(v),
        _ptr_f64(pgeo),
        _ptr_f64(paph),
        _ptr_f64(pgeoh),
        _ptr_i32(klab_ini),
        _ptr_f64(ptenh),
        _ptr_f64(pqenh),
        _ptr_f64(pqsenh),
        _ptr_f64(ptu_i),
        _ptr_f64(pqu_i),
        _ptr_f64(ptd_i),
        _ptr_f64(pqd_i),
        _ptr_f64(puu_i),
        _ptr_f64(pvu_i),
        _ptr_f64(pud_i),
        _ptr_f64(pvd_i),
        _ptr_f64(plu_i),
    )

    cubasen_golden: dict[str, Any] = {}
    for kindex_val, ldmixs_int, mode_key in (
        (njkt["njkt1"], 0, "ldmixs_false"),
        (njkt["njkt1"], 1, "ldmixs_true"),
        (nlev, 0, "kindex_klev_ldmixs_false"),
        (nlev, 1, "kindex_klev_ldmixs_true"),
    ):
        ptu = _f64(ptu_i.copy())
        pqu = _f64(pqu_i.copy())
        plu = _f64(plu_i.copy())
        pwu2h = _f64(np.zeros((nlev, ncol)))
        pwubase = _f64(np.zeros(ncol))
        klab = _i32(klab_ini.copy())
        ldcum = _i32(np.zeros(ncol))
        ldsc = _i32(np.zeros(ncol))
        kcbot = _i32(np.zeros(ncol))
        kbotsc = _i32(np.zeros(ncol))
        kctop = _i32(np.zeros(ncol))
        kdpl = _i32(np.zeros(ncol))
        pcape = _f64(np.zeros(ncol))

        lib.cy49r1_cubasen_c(
            ncol,
            nlev,
            0,
            ldmixs_int,
            0,
            kindex_val,
            njkt["njkt2"],
            njkt["njkt6"],
            _ptr_i32(ldland),
            _ptr_f64(ptenh),
            _ptr_f64(pqenh),
            _ptr_f64(pgeoh),
            _ptr_f64(paph),
            _ptr_f64(pqhfl),
            _ptr_f64(pahfs),
            _ptr_f64(ptenqa),
            _ptr_f64(pkmfl),
            _ptr_f64(t),
            _ptr_f64(q),
            _ptr_f64(qs_sat),
            _ptr_f64(pgeo),
            _ptr_f64(ptu),
            _ptr_f64(pqu),
            _ptr_f64(plu),
            _ptr_f64(pwu2h),
            _ptr_f64(pwubase),
            _ptr_i32(klab),
            _ptr_i32(ldcum),
            _ptr_i32(ldsc),
            _ptr_i32(kcbot),
            _ptr_i32(kbotsc),
            _ptr_i32(kctop),
            _ptr_i32(kdpl),
            _ptr_f64(pcape),
        )
        cubasen_golden[mode_key] = {
            "ptu": ptu.tolist(),
            "pqu": pqu.tolist(),
            "plu": plu.tolist(),
            "pwu2h": pwu2h.tolist(),
            "pwubase": pwubase.tolist(),
            "klab": klab.tolist(),
            "ldcum": [bool(x) for x in ldcum.tolist()],
            "ldsc": [bool(x) for x in ldsc.tolist()],
            "kcbot_1idx": kcbot.tolist(),
            "kbotsc_1idx": kbotsc.tolist(),
            "kctop_1idx": kctop.tolist(),
            "kdpl_1idx": kdpl.tolist(),
            "pcape": pcape.tolist(),
        }

    assert cubasen_golden["ldmixs_false"]["ldcum"][0] is True
    assert cubasen_golden["ldmixs_false"]["ldcum"][1] is True
    assert cubasen_golden["ldmixs_false"]["ldcum"][2] is True
    assert cubasen_golden["ldmixs_false"]["ldsc"][3] is True
    assert cubasen_golden["ldmixs_false"]["ldcum"][4] is False

    return {
        "nlev": nlev,
        "ncol": ncol,
        "regimes": [
            "deep_convective_land",
            "deep_convective_ocean",
            "shallow_cumulus",
            "stratocumulus_capped",
            "stable_column",
        ],
        "njkt1": njkt["njkt1"],
        "njkt2": njkt["njkt2"],
        "njkt6": njkt["njkt6"],
        "kindex_1idx": njkt["njkt1"],
        "ldland": [bool(x) for x in ldland.tolist()],
        "pten": t.tolist(),
        "pqen": q.tolist(),
        "pqsen": qs_sat.tolist(),
        "puen": u.tolist(),
        "pven": v.tolist(),
        "pgeo": pgeo.tolist(),
        "pgeoh": pgeoh.tolist(),
        "paph": paph.tolist(),
        "pqhfl": pqhfl.tolist(),
        "pahfs": pahfs.tolist(),
        "ptenqa": ptenqa.tolist(),
        "pkmfl": pkmfl.tolist(),
        "cuinin_golden": {
            "ptenh": ptenh.tolist(),
            "pqenh": pqenh.tolist(),
            "pqsenh": pqsenh.tolist(),
            "klab": klab_ini.tolist(),
            "ptu": ptu_i.tolist(),
            "pqu": pqu_i.tolist(),
            "puu": puu_i.tolist(),
            "pvu": pvu_i.tolist(),
        },
        "cubasen_golden": cubasen_golden,
    }


def _build_vdfhghtn_cases(lib: ctypes.CDLL) -> dict[str, Any]:
    # 4 columns x 18 levels targeting ALL 4 PBL regimes:
    # 0: kpbltype = 0 (stable PBL: pkhvfl >= 0)
    # 1: kpbltype = 1 (dry convective PBL: pkhvfl < 0, no cloud below parcel top)
    # 2: kpbltype = 2 (stratocumulus PBL: cloudy, EIS > 5 K, depth <= 200 hPa)
    # 3: kpbltype = 3 (cumulus PBL: cloudy, EIS <= 5 K or depth > 200 hPa)
    nlev, ncol = 18, 4
    p_half_1d, p_full_1d = _make_standard_grid(nlev)
    njkt = _set_stpre(lib, p_full_1d)
    paph = _f64(np.repeat(p_half_1d[:, None], ncol, axis=1))
    pap = _f64(np.repeat(p_full_1d[:, None], ncol, axis=1))

    ln_ratio = np.log(101325.0 / p_full_1d)
    t = np.zeros((nlev, ncol), dtype=np.float64)
    # Col 0: stable nocturnal
    t[:, 0] = np.maximum(215.0, 282.0 - 34.0 * ln_ratio)
    t[-2:, 0] -= np.array([2.5, 5.0])
    # Col 1: dry convective (warm dry BL, deep inversion)
    t[:, 1] = np.maximum(210.0, 298.0 - 44.0 * ln_ratio)
    t[-4:, 1] += np.array([0.8, 1.5, 2.2, 3.5])
    # Col 2: stratocumulus (cool moist BL capped by sharp strong inversion near 880 hPa -> high EIS > 5)
    t[:, 2] = np.maximum(210.0, 287.0 - 38.0 * ln_ratio)
    t[:13, 2] += 10.0
    t[13:, 2] += np.array([0.0, 0.6, 1.2, 1.8, 2.5])
    # Col 3: cumulus (warm moist BL, weak upper stability -> PEIS <= 5 K or depth > 200 hPa)
    t[:, 3] = np.maximum(200.0, 303.0 - 58.0 * ln_ratio)
    t[-1, 3] += 1.6
    t = _f64(t)

    qs = _satur_q(lib, pap, t, kflag=1)
    rh = np.zeros((nlev, ncol), dtype=np.float64)
    rh[:, 0] = 0.45
    rh[:, 1] = 0.22
    rh[:, 2] = np.where(p_full_1d >= 88000.0, 0.90, 0.25)
    rh[:, 3] = np.where(p_full_1d >= 85000.0, 0.87, 0.55)
    q = _f64(np.clip(rh * qs, 1.0e-6, 0.03))

    z_full, z_half = _hydrostatic_z_half(paph, t, q)
    pgeom1 = _f64(z_full * RG)
    pgeoh = _f64(z_half * RG)
    pcptgz = _f64(pgeom1 + t * CP_D * (1.0 + RVTMP2 * q))
    pslgsm1 = _f64(pcptgz.copy())
    pqe = _f64(np.zeros((nlev, ncol)))
    u = _f64(np.linspace(14.0, 5.0, nlev)[:, None] * np.ones((1, ncol)))
    v = _f64(np.linspace(4.0, 1.5, nlev)[:, None] * np.ones((1, ncol)))
    pblh = _f64([150.0, 1400.0, 750.0, 650.0])
    pkmfl = _f64([0.04, 0.18, 0.14, 0.16])
    pkhfl = _f64([0.03, -0.18, -0.06, -0.12])
    pkqfl = _f64([0.0, -1.0e-5, -4.5e-5, -7.5e-5])
    ldland = _i32([1, 1, 0, 0])
    ptmst = 900.0

    pkhvfl = _f64(np.zeros(ncol))
    pmflx = _f64(np.zeros((nlev + 1, ncol)))
    pslguh = _f64(np.zeros((nlev + 1, ncol)))
    pqtuh = _f64(np.zeros((nlev + 1, ncol)))
    puuh = _f64(np.zeros((nlev + 1, ncol)))
    pvuh = _f64(np.zeros((nlev + 1, ncol)))
    pzinv = _f64(np.zeros(ncol))
    kinv = _i32(np.zeros(ncol))
    kcldbase = _i32(np.zeros(ncol))
    kcldtop = _i32(np.zeros(ncol))
    pzcldbase = _f64(np.zeros(ncol))
    pri = _f64(np.zeros((nlev, ncol)))
    peis = _f64(np.zeros(ncol))
    kpbltype = _i32(np.zeros(ncol))

    lib.cy49r1_vdfhghtn_c(
        ncol,
        nlev,
        ptmst,
        _ptr_i32(ldland),
        _ptr_f64(t),
        _ptr_f64(q),
        _ptr_f64(pslgsm1),
        _ptr_f64(u),
        _ptr_f64(v),
        _ptr_f64(pcptgz),
        _ptr_f64(pqe),
        _ptr_f64(paph),
        _ptr_f64(pap),
        _ptr_f64(pgeom1),
        _ptr_f64(pgeoh),
        _ptr_f64(pblh),
        _ptr_f64(pkmfl),
        _ptr_f64(pkhfl),
        _ptr_f64(pkqfl),
        _ptr_f64(pkhvfl),
        _ptr_f64(pmflx),
        _ptr_f64(pslguh),
        _ptr_f64(pqtuh),
        _ptr_f64(puuh),
        _ptr_f64(pvuh),
        _ptr_f64(pzinv),
        _ptr_i32(kinv),
        _ptr_i32(kcldbase),
        _ptr_i32(kcldtop),
        _ptr_f64(pzcldbase),
        _ptr_f64(pri),
        _ptr_f64(peis),
        _ptr_i32(kpbltype),
    )

    assert kpbltype.tolist() == [0, 1, 2, 3], (
        f"Expected [0,1,2,3], got {kpbltype.tolist()}"
    )

    return {
        "nlev": nlev,
        "ncol": ncol,
        "ptmst": ptmst,
        "njkt": njkt,
        "ldland": [bool(x) for x in ldland.tolist()],
        "ptm1": t.tolist(),
        "pqm1": q.tolist(),
        "pslgsm1": pslgsm1.tolist(),
        "pum1": u.tolist(),
        "pvm1": v.tolist(),
        "pcptgz": pcptgz.tolist(),
        "pqe": pqe.tolist(),
        "paphm1": paph.tolist(),
        "papm1": pap.tolist(),
        "pgeom1": pgeom1.tolist(),
        "pgeoh": pgeoh.tolist(),
        "pblh": pblh.tolist(),
        "pkmfl": pkmfl.tolist(),
        "pkhfl": pkhfl.tolist(),
        "pkqfl": pkqfl.tolist(),
        "golden": {
            "kpbltype": kpbltype.tolist(),
            "pzinv": pzinv.tolist(),
            "pzcldbase": pzcldbase.tolist(),
            "kinv_1idx": kinv.tolist(),
            "kcldbase_1idx": kcldbase.tolist(),
            "kcldtop_1idx": kcldtop.tolist(),
            "pkhvfl": pkhvfl.tolist(),
            "peis": peis.tolist(),
            "pmflx": pmflx.tolist(),
            "pslguh": pslguh.tolist(),
            "pqtuh": pqtuh.tolist(),
            "puuh": puuh.tolist(),
            "pvuh": pvuh.tolist(),
            "pri": pri.tolist(),
        },
    }


def _build_cuascn_cuccdia_cases(lib: ctypes.CDLL) -> dict[str, Any]:
    # 4 columns x 18 levels:
    # 0: ktype = 1 (deep penetrative convection, land)
    # 1: ktype = 2 (shallow convection, ocean)
    # 2: ktype = 3 (mid-level convection triggered via CUBASMCN: ldcum=False on entry, RH > 80% & omega < 0)
    # 3: ktype = 0 (inactive: ldcum=False, dry, omega > 0)
    nlev, ncol = 18, 4
    p_half_1d, p_full_1d = _make_standard_grid(nlev)
    njkt = _set_stpre(lib, p_full_1d)
    paph = _f64(np.repeat(p_half_1d[:, None], ncol, axis=1))
    pap = _f64(np.repeat(p_full_1d[:, None], ncol, axis=1))

    ln_ratio = np.log(101325.0 / p_full_1d)
    t = np.zeros((nlev, ncol), dtype=np.float64)
    t[:, 0] = np.maximum(200.0, 303.0 - 52.0 * ln_ratio)
    t[-1, 0] += 1.5
    t[:, 1] = np.maximum(205.0, 297.0 - 50.0 * ln_ratio)
    t[11:, 1] = 298.0 - 78.0 * ln_ratio[11:]
    t[:11, 1] += 11.0
    # Col 2: mid-level conditionally unstable above 700 hPa
    t[:, 2] = np.maximum(202.0, 294.0 - 51.0 * ln_ratio)
    # Col 3: stable
    t[:, 3] = np.maximum(214.0, 280.0 - 32.0 * ln_ratio)
    t = _f64(t)

    qs = _satur_q(lib, pap, t, kflag=1)
    rh = np.zeros((nlev, ncol), dtype=np.float64)
    rh[:, 0] = np.where(p_full_1d >= 85000.0, 0.86, 0.65)
    rh[:, 1] = np.where(p_full_1d >= 77000.0, 0.88, 0.30)
    rh[:, 2] = np.where((p_full_1d <= 78000.0) & (p_full_1d >= 50000.0), 0.88, 0.45)
    rh[:, 3] = 0.25
    q = _f64(np.clip(rh * qs, 1.0e-6, 0.03))
    qs_sat = _satur_q(lib, pap, t, kflag=1)

    z_full, z_half = _hydrostatic_z_half(paph, t, q)
    pgeo = _f64(z_full * RG)
    pgeoh = _f64(z_half * RG)
    u = _f64(np.linspace(14.0, 3.0, nlev)[:, None] * np.ones((1, ncol)))
    v = _f64(np.linspace(-3.0, 2.0, nlev)[:, None] * np.ones((1, ncol)))
    plitot = _f64(np.zeros((nlev, ncol)))
    plcrit_aer = _f64(np.full((nlev, ncol), 3.0e-4))
    pvervel = _f64(np.zeros((nlev, ncol)))
    pvervel[:, 0] = -0.3
    pvervel[:, 1] = -0.05
    pvervel[:, 2] = -0.6
    pvervel[:, 3] = 0.2
    ldland = _i32([1, 0, 1, 0])

    # Initialize from CUININ + CUBASEN
    klab_ini = _i32(np.zeros((nlev, ncol)))
    ptenh = _f64(np.zeros((nlev, ncol)))
    pqenh = _f64(np.zeros((nlev, ncol)))
    pqsenh = _f64(np.zeros((nlev, ncol)))
    ptu_i = _f64(np.zeros((nlev, ncol)))
    pqu_i = _f64(np.zeros((nlev, ncol)))
    ptd_i = _f64(np.zeros((nlev, ncol)))
    pqd_i = _f64(np.zeros((nlev, ncol)))
    puu_i = _f64(np.zeros((nlev, ncol)))
    pvu_i = _f64(np.zeros((nlev, ncol)))
    pud_i = _f64(np.zeros((nlev, ncol)))
    pvd_i = _f64(np.zeros((nlev, ncol)))
    plu_i = _f64(np.zeros((nlev, ncol)))

    lib.cy49r1_cuinin_c(
        ncol,
        nlev,
        0,
        njkt["njkt2"],
        _ptr_f64(t),
        _ptr_f64(q),
        _ptr_f64(qs_sat),
        _ptr_f64(u),
        _ptr_f64(v),
        _ptr_f64(pgeo),
        _ptr_f64(paph),
        _ptr_f64(pgeoh),
        _ptr_i32(klab_ini),
        _ptr_f64(ptenh),
        _ptr_f64(pqenh),
        _ptr_f64(pqsenh),
        _ptr_f64(ptu_i),
        _ptr_f64(pqu_i),
        _ptr_f64(ptd_i),
        _ptr_f64(pqd_i),
        _ptr_f64(puu_i),
        _ptr_f64(pvu_i),
        _ptr_f64(pud_i),
        _ptr_f64(pvd_i),
        _ptr_f64(plu_i),
    )

    pqhfl_b = _f64(np.zeros((nlev + 1, ncol)))
    pahfs_b = _f64(np.zeros((nlev + 1, ncol)))
    pqhfl_b[-1, :] = [-8.0e-5, -5.0e-5, 0.0, 0.0]
    pahfs_b[-1, :] = [-180.0, -80.0, 0.0, 0.0]
    ptenqa_b = _f64(np.zeros((nlev, ncol)))
    pkmfl_b = _f64([0.25, 0.14, 0.05, 0.02])

    pwu2h_b = _f64(np.zeros((nlev, ncol)))
    pwubase_b = _f64(np.zeros(ncol))
    ldcum_b = _i32(np.zeros(ncol))
    ldsc_b = _i32(np.zeros(ncol))
    kcbot_b = _i32(np.zeros(ncol))
    kbotsc_b = _i32(np.zeros(ncol))
    kctop0_b = _i32(np.zeros(ncol))
    kdpl_b = _i32(np.zeros(ncol))
    pcape_b = _f64(np.zeros(ncol))

    lib.cy49r1_cubasen_c(
        ncol,
        nlev,
        0,
        0,
        0,
        njkt["njkt1"],
        njkt["njkt2"],
        njkt["njkt6"],
        _ptr_i32(ldland),
        _ptr_f64(ptenh),
        _ptr_f64(pqenh),
        _ptr_f64(pgeoh),
        _ptr_f64(paph),
        _ptr_f64(pqhfl_b),
        _ptr_f64(pahfs_b),
        _ptr_f64(ptenqa_b),
        _ptr_f64(pkmfl_b),
        _ptr_f64(t),
        _ptr_f64(q),
        _ptr_f64(qs_sat),
        _ptr_f64(pgeo),
        _ptr_f64(ptu_i),
        _ptr_f64(pqu_i),
        _ptr_f64(plu_i),
        _ptr_f64(pwu2h_b),
        _ptr_f64(pwubase_b),
        _ptr_i32(klab_ini),
        _ptr_i32(ldcum_b),
        _ptr_i32(ldsc_b),
        _ptr_i32(kcbot_b),
        _ptr_i32(kbotsc_b),
        _ptr_i32(kctop0_b),
        _ptr_i32(kdpl_b),
        _ptr_f64(pcape_b),
    )

    assert ldcum_b[0] == 1 and ldcum_b[1] == 1, (
        f"Expected deep+shallow cubasen triggers, got {ldcum_b.tolist()}"
    )
    # Force Col 2 into mid-level onset mode (ldcum=False on CUASCN entry) and set KTYPE / PMFU
    ldcum_in = _i32([1, 1, 0, 0])
    ktype_in = _i32([1, 2, 0, 0])
    pmfub_in = _f64([0.08, 0.04, 0.0, 0.0])
    pmfu_in = _f64(np.zeros((nlev, ncol)))
    for jl in (0, 1):
        kb = int(kcbot_b[jl]) - 1
        pmfu_in[kb:, jl] = pmfub_in[jl]
    plrain_in = _f64(np.zeros((nlev, ncol)))
    ptsphy = 900.0

    # Snapshot exact inputs passed to CUASCN
    cuascn_inputs = {
        "ptsphy": ptsphy,
        "ptenh": ptenh.tolist(),
        "pqenh": pqenh.tolist(),
        "puen": u.tolist(),
        "pven": v.tolist(),
        "pten": t.tolist(),
        "pqen": q.tolist(),
        "pqsen": qs_sat.tolist(),
        "plitot": plitot.tolist(),
        "pgeo": pgeo.tolist(),
        "pgeoh": pgeoh.tolist(),
        "pap": pap.tolist(),
        "paph": paph.tolist(),
        "pvervel": pvervel.tolist(),
        "pwubase": pwubase_b.tolist(),
        "plcrit_aer": plcrit_aer.tolist(),
        "ldland": [bool(x) for x in ldland.tolist()],
        "ldcum_in": [bool(x) for x in ldcum_in.tolist()],
        "ktype_in": ktype_in.tolist(),
        "klab_in": klab_ini.tolist(),
        "ptu_in": ptu_i.tolist(),
        "pqu_in": pqu_i.tolist(),
        "plu_in": plu_i.tolist(),
        "plrain_in": plrain_in.tolist(),
        "pmfu_in": pmfu_in.tolist(),
        "pmfub_in": pmfub_in.tolist(),
        "kcbot_in_1idx": kcbot_b.tolist(),
        "kctop0_in_1idx": kctop0_b.tolist(),
        "kdpl_in_1idx": kdpl_b.tolist(),
    }

    cuascn_golden: dict[str, Any] = {}
    default_out: dict[str, Any] = {}
    for lmfglac_int, label in ((1, "lmfglac_true"), (0, "lmfglac_false")):
        ptenh_w = _f64(ptenh.copy())
        pqenh_w = _f64(pqenh.copy())
        ldcum_w = _i32(ldcum_in.copy())
        ktype_w = _i32(ktype_in.copy())
        klab_w = _i32(klab_ini.copy())
        lscvflag = _i32(np.zeros(ncol))
        ptu_w = _f64(ptu_i.copy())
        pqu_w = _f64(pqu_i.copy())
        plu_w = _f64(plu_i.copy())
        plrain_w = _f64(plrain_in.copy())
        pmfu_w = _f64(pmfu_in.copy())
        pmfub_w = _f64(pmfub_in.copy())
        plglac = _f64(np.zeros((nlev, ncol)))
        pmfus = _f64(np.zeros((nlev, ncol)))
        pmfuq = _f64(np.zeros((nlev, ncol)))
        pmful = _f64(np.zeros((nlev, ncol)))
        plude = _f64(np.zeros((nlev, ncol)))
        pludeli = _f64(np.zeros((2, nlev, ncol)))
        pdmfup = _f64(np.zeros((nlev, ncol)))
        pdmfen = _f64(np.zeros((nlev, ncol)))
        kcbot_w = _i32(kcbot_b.copy())
        kctop_w = _i32(np.zeros(ncol))
        kctop0_w = _i32(kctop0_b.copy())
        pmfude_rate = _f64(np.zeros((nlev, ncol)))
        pkineu = _f64(np.zeros((nlev, ncol)))
        pwmean = _f64(np.zeros(ncol))

        lib.cy49r1_cuascn_c(
            ncol,
            nlev,
            0,
            0,
            lmfglac_int,
            1,
            1,
            ptsphy,
            _ptr_f64(ptenh_w),
            _ptr_f64(pqenh_w),
            _ptr_f64(u),
            _ptr_f64(v),
            _ptr_f64(t),
            _ptr_f64(q),
            _ptr_f64(qs_sat),
            _ptr_f64(plitot),
            _ptr_f64(pgeo),
            _ptr_f64(pgeoh),
            _ptr_f64(pap),
            _ptr_f64(paph),
            _ptr_f64(pvervel),
            _ptr_f64(pwubase_b),
            _ptr_f64(plcrit_aer),
            _ptr_i32(ldland),
            _ptr_i32(ldcum_w),
            _ptr_i32(ktype_w),
            _ptr_i32(klab_w),
            _ptr_i32(lscvflag),
            _ptr_f64(ptu_w),
            _ptr_f64(pqu_w),
            _ptr_f64(plu_w),
            _ptr_f64(plrain_w),
            _ptr_f64(pmfu_w),
            _ptr_f64(pmfub_w),
            _ptr_f64(plglac),
            _ptr_f64(pmfus),
            _ptr_f64(pmfuq),
            _ptr_f64(pmful),
            _ptr_f64(plude),
            _ptr_f64(pludeli),
            _ptr_f64(pdmfup),
            _ptr_f64(pdmfen),
            _ptr_i32(kcbot_w),
            _ptr_i32(kctop_w),
            _ptr_i32(kctop0_w),
            _ptr_i32(kdpl_b),
            _ptr_f64(pmfude_rate),
            _ptr_f64(pkineu),
            _ptr_f64(pwmean),
        )
        cuascn_golden[label] = {
            "ldcum": [bool(x) for x in ldcum_w.tolist()],
            "ktype": ktype_w.tolist(),
            "klab": klab_w.tolist(),
            "lscvflag": [bool(x) for x in lscvflag.tolist()],
            "kcbot_1idx": kcbot_w.tolist(),
            "kctop_1idx": kctop_w.tolist(),
            "ptu": ptu_w.tolist(),
            "pqu": pqu_w.tolist(),
            "plu": plu_w.tolist(),
            "plrain": plrain_w.tolist(),
            "pmfu": pmfu_w.tolist(),
            "pmfus": pmfus.tolist(),
            "pmfuq": pmfuq.tolist(),
            "pmful": pmful.tolist(),
            "plude": plude.tolist(),
            "pdmfup": pdmfup.tolist(),
            "pdmfen": pdmfen.tolist(),
            "pmfude_rate": pmfude_rate.tolist(),
            "pkineu": pkineu.tolist(),
            "pwmean": pwmean.tolist(),
        }
        if lmfglac_int == 1:
            default_out = {
                "pqu": pqu_w,
                "plu": plu_w,
                "pmfu": pmfu_w,
                "kcbot": kcbot_w,
                "kctop": kctop_w,
                "ldcum": ldcum_w,
                "prain": _f64(np.sum(pdmfup, axis=0)),
                "ktype": ktype_w,
            }

    assert default_out["ktype"].tolist() == [1, 2, 3, 0], (
        f"Expected CUASCN ktype [1,2,3,0], got {default_out['ktype'].tolist()}"
    )

    # CUCCDIA on default CUASCN outputs (single-step overwrite nradfr=1 & multi-step nradfr=4)
    cuccdia_golden: dict[str, Any] = {}
    for nradfr, kstep, key in ((1, 0, "nradfr_1"), (4, 0, "nradfr_4_kstep_0")):
        parprc = _f64([0.001, 0.001, 0.001, 0.001])
        ktopc = _i32([nlev, nlev, nlev, nlev])
        kbasec = _i32([1, 1, 1, 1])
        lib.cy49r1_cuccdia_c(
            ncol,
            nlev,
            0,
            1,
            1,
            nradfr,
            kstep,
            _ptr_i32(default_out["kcbot"]),
            _ptr_i32(default_out["kctop"]),
            _ptr_i32(default_out["ldcum"]),
            _ptr_f64(default_out["pqu"]),
            _ptr_f64(default_out["plu"]),
            _ptr_f64(default_out["pmfu"]),
            _ptr_f64(default_out["prain"]),
            _ptr_f64(parprc),
            _ptr_i32(ktopc),
            _ptr_i32(kbasec),
        )
        cuccdia_golden[key] = {
            "parprc": parprc.tolist(),
            "ktopc_1idx": ktopc.tolist(),
            "kbasec_1idx": kbasec.tolist(),
        }

    return {
        "nlev": nlev,
        "ncol": ncol,
        "njkt": njkt,
        "cuascn_inputs": cuascn_inputs,
        "cuascn_golden": cuascn_golden,
        "cuccdia_inputs": {
            "prain": default_out["prain"].tolist(),
            "parprc_init": [0.001, 0.001, 0.001, 0.001],
            "ktopc_init_1idx": [nlev, nlev, nlev, nlev],
            "kbasec_init_1idx": [1, 1, 1, 1],
        },
        "cuccdia_golden": cuccdia_golden,
    }


def _build_culight_culinox_cases(lib: ctypes.CDLL) -> dict[str, Any]:
    # 22 levels from ~21.5 km down to surface (~1 km spacing through 0..18 km)
    # so Ott et al. (2010) 1 km bins and TM5 C-shape (klev >= 11) are cleanly resolved.
    # 6 columns:
    # 0: tropics_continental (lat = 5 deg, land = True, deep active storm)
    # 1: tropics_marine (lat = -8 deg, land = False, active storm)
    # 2: midlat_land (lat = 45 deg, land = True, pcdepth in (5.5, 14) km)
    # 3: subtrop_ocean (lat = 27 deg, land = False, deep cold cloud > 14 km)
    # 4: elevated_base_inactive (cbase > 4 km -> ldlinox = False)
    # 5: non_convective (ldcum = False -> ldlinox = False)
    nlev, ncol = 22, 6
    z_half_1d = np.array(
        [
            22000.0,
            19500.0,
            17500.0,
            16500.0,
            15500.0,
            14500.0,
            13500.0,
            12500.0,
            11500.0,
            10500.0,
            9500.0,
            8500.0,
            7500.0,
            6500.0,
            5500.0,
            4500.0,
            3500.0,
            2500.0,
            1700.0,
            1000.0,
            500.0,
            180.0,
            0.0,
        ],
        dtype=np.float64,
    )
    assert z_half_1d.size == nlev + 1
    z_full_1d = 0.5 * (z_half_1d[:-1] + z_half_1d[1:])
    p_half_1d = 101325.0 * np.exp(-z_half_1d / 7400.0)
    p_full_1d = 0.5 * (p_half_1d[:-1] + p_half_1d[1:])
    _set_stpre(lib, p_full_1d)

    paph = _f64(np.repeat(p_half_1d[:, None], ncol, axis=1))
    pap = _f64(np.repeat(p_full_1d[:, None], ncol, axis=1))
    paphi = _f64(np.repeat((z_half_1d * RG)[:, None], ncol, axis=1))
    paphif = _f64(np.repeat((z_full_1d * RG)[:, None], ncol, axis=1))

    # Temperature profiles spanning >0C near surface to < -25C aloft
    t_sfc = np.array([302.0, 300.0, 294.0, 299.0, 296.0, 285.0])
    lapse = np.array([0.0064, 0.0064, 0.0066, 0.0063, 0.0065, 0.0060])
    pt = _f64(np.maximum(198.0, t_sfc[None, :] - lapse[None, :] * z_full_1d[:, None]))

    pgaw = _f64([1.5e-5, 2.0e-5, 1.2e-5, 1.8e-5, 1.5e-5, 1.5e-5])
    pgelat = _f64(np.deg2rad([5.0, -8.0, 45.0, 27.0, 12.0, 50.0]))
    ldland = _i32([1, 0, 1, 0, 1, 1])
    ldcum = _i32([1, 1, 1, 1, 1, 0])
    # 1-based Fortran indices: level 1 = 20.75 km, level 22 = 90 m
    kcbot = _i32([20, 20, 19, 20, 14, 20])  # col 4 base at ~5 km (> 4 km)
    kctop = _i32(
        [3, 4, 7, 2, 6, 12]
    )  # col 2 top ~13 km (pcdepth in (5.5,14)), col 3 top ~17 km (>14)
    pcape = _f64([2200.0, 1100.0, 1400.0, 1800.0, 800.0, 0.0])

    plu = np.zeros((nlev, ncol), dtype=np.float64)
    pmfu = np.zeros((nlev, ncol), dtype=np.float64)
    pfplcl = np.zeros((nlev + 1, ncol), dtype=np.float64)
    pfplcn = np.zeros((nlev + 1, ncol), dtype=np.float64)
    pqpfroz = np.zeros((nlev, ncol), dtype=np.float64)

    for jl in range(ncol):
        if ldcum[jl] == 0:
            continue
        kt = int(kctop[jl]) - 1
        kb = int(kcbot[jl]) - 1
        for jk in range(kt, kb + 1):
            frac = (kb - jk + 1) / max(kb - kt + 1, 1)
            plu[jk, jl] = 1.6e-3 * np.sin(np.pi * frac) + 2.0e-4
            pmfu[jk, jl] = 0.06 * np.sin(np.pi * frac) + 0.015
            pqpfroz[jk, jl] = 9.0e-4 * max(
                0.0, 1.0 - max(pt[jk, jl] - 250.0, 0.0) / 23.16
            )
        # Precipitation fluxes at half levels (increase downward from kctop)
        rain_sfc = [1.8e-3, 1.1e-3, 9.5e-4, 1.5e-3, 4.0e-4, 0.0][jl]
        snow_aloft = [1.4e-3, 9.0e-4, 8.0e-4, 1.2e-3, 3.0e-4, 0.0][jl]
        for jk in range(kt, nlev + 1):
            depth_frac = (jk - kt) / max(nlev - kt, 1)
            pfplcl[jk, jl] = rain_sfc * depth_frac
            pfplcn[jk, jl] = snow_aloft * np.sin(np.pi * min(1.0, depth_frac * 1.1))

    plu = _f64(plu)
    pmfu = _f64(pmfu)
    pfplcl = _f64(pfplcl)
    pfplcn = _f64(pfplcn)
    pqpfroz = _f64(pqpfroz)

    def run_culight(nlimode: int, lmfpen: int, lmfglac: int) -> dict[str, Any]:
        ldlinox = _i32(np.zeros(ncol))
        pligh_tot = _f64(np.zeros(ncol))
        pligh_ctg = _f64(np.zeros(ncol))
        pctoph = _f64(np.zeros(ncol))
        pprecmx = _f64(np.zeros(ncol))
        pice = _f64(np.zeros(ncol))
        pcdepth = _f64(np.zeros(ncol))
        pwmfu = _f64(np.zeros(ncol))
        pcharge = _f64(np.zeros(ncol))

        lib.cy49r1_culight_c(
            ncol,
            nlev,
            nlimode,
            lmfpen,
            lmfglac,
            _ptr_f64(pgaw),
            _ptr_f64(pgelat),
            _ptr_f64(pap),
            _ptr_f64(paph),
            _ptr_f64(paphi),
            _ptr_f64(paphif),
            _ptr_i32(ldland),
            _ptr_f64(pt),
            _ptr_f64(plu),
            _ptr_f64(pmfu),
            _ptr_f64(pcape),
            _ptr_f64(pfplcl),
            _ptr_f64(pfplcn),
            _ptr_f64(pqpfroz),
            _ptr_i32(ldcum),
            _ptr_i32(kcbot),
            _ptr_i32(kctop),
            _ptr_i32(ldlinox),
            _ptr_f64(pligh_tot),
            _ptr_f64(pligh_ctg),
            _ptr_f64(pctoph),
            _ptr_f64(pprecmx),
            _ptr_f64(pice),
            _ptr_f64(pcdepth),
            _ptr_f64(pwmfu),
            _ptr_f64(pcharge),
        )
        return {
            "ldlinox": [bool(x) for x in ldlinox.tolist()],
            "pligh_tot": pligh_tot.tolist(),
            "pligh_ctg": pligh_ctg.tolist(),
            "pctoph": pctoph.tolist(),
            "pprecmx": pprecmx.tolist(),
            "pice": pice.tolist(),
            "pcdepth": pcdepth.tolist(),
            "pwmfu": pwmfu.tolist(),
            "pcharge": pcharge.tolist(),
        }

    culight_golden: dict[str, Any] = {}
    for mode in range(1, 9):
        culight_golden[f"mode_{mode}_lmfpen_true"] = run_culight(mode, 1, 1)
    culight_golden["mode_6_lmfpen_false"] = run_culight(6, 0, 1)
    culight_golden["mode_1_lmfglac_false"] = run_culight(1, 1, 0)

    # Check active modes produced non-zero flashes & inactive cols 4,5 are False
    for mode in range(1, 9):
        res_m = culight_golden[f"mode_{mode}_lmfpen_true"]
        assert res_m["ldlinox"][:4] == [True, True, True, True]
        assert res_m["ldlinox"][4:] == [False, False]
        assert res_m["pligh_tot"][0] > 0.0, f"Mode {mode} col 0 produced 0 flashes"

    # Run CULINOX using mode 6 outputs across Ott2010 (all 4 regimes) and Tm5CShape
    mode6 = culight_golden["mode_6_lmfpen_true"]
    ldlinox_in = _i32([1 if x else 0 for x in mode6["ldlinox"]])
    pligh_tot_in = _f64(mode6["pligh_tot"])
    pligh_ctg_in = _f64(mode6["pligh_ctg"])

    culinox_golden: dict[str, Any] = {}
    scaling = 2.5
    for cshape_int, key in ((0, "ott2010"), (1, "tm5_cshape")):
        pnoemi = _f64(np.zeros((nlev, ncol)))
        pnoemi2d = _f64(np.zeros(ncol))
        lib.cy49r1_culinox_c(
            ncol,
            nlev,
            cshape_int,
            scaling,
            _ptr_f64(pgelat),
            _ptr_f64(paph),
            _ptr_f64(paphi),
            _ptr_f64(paphif),
            _ptr_i32(ldland),
            _ptr_i32(ldlinox_in),
            _ptr_f64(pt),
            _ptr_i32(kctop),
            _ptr_f64(pligh_tot_in),
            _ptr_f64(pligh_ctg_in),
            _ptr_f64(pnoemi),
            _ptr_f64(pnoemi2d),
        )
        culinox_golden[key] = {
            "pnoemi": pnoemi.tolist(),
            "pnoemi2d": pnoemi2d.tolist(),
        }

    # Verify all 4 Ott regimes + inactive cols
    assert all(x > 0.0 for x in culinox_golden["ott2010"]["pnoemi2d"][:4])
    assert culinox_golden["ott2010"]["pnoemi2d"][4:] == [0.0, 0.0]
    assert all(x > 0.0 for x in culinox_golden["tm5_cshape"]["pnoemi2d"][:4])

    return {
        "nlev": nlev,
        "ncol": ncol,
        "regimes": [
            "tropics_continental",
            "tropics_marine",
            "midlat_land",
            "subtrop_ocean",
            "elevated_base_inactive",
            "non_convective",
        ],
        "pgaw": pgaw.tolist(),
        "pgelat": pgelat.tolist(),
        "pap": pap.tolist(),
        "paph": paph.tolist(),
        "paphi": paphi.tolist(),
        "paphif": paphif.tolist(),
        "ldland": [bool(x) for x in ldland.tolist()],
        "pt": pt.tolist(),
        "plu": plu.tolist(),
        "pmfu": pmfu.tolist(),
        "pcape": pcape.tolist(),
        "pfplcl": pfplcl.tolist(),
        "pfplcn": pfplcn.tolist(),
        "pqpfroz": pqpfroz.tolist(),
        "ldcum": [bool(x) for x in ldcum.tolist()],
        "kcbot_1idx": kcbot.tolist(),
        "kctop_1idx": kctop.tolist(),
        "culight_golden": culight_golden,
        "culinox_scaling": scaling,
        "culinox_golden": culinox_golden,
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
        "--print-upstream-paths",
        action="store_true",
        help="Print pinned upstream relative paths and exit.",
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

    if args.print_upstream_paths:
        for rel in ALL_UPSTREAM_PATHS:
            print(rel)
        return

    if not args.openifs_root and not args.fetch_upstream:
        parser.error("Specify --openifs-root PATH or --fetch-upstream")

    tmp_path = pathlib.Path(tempfile.mkdtemp(prefix="cy49r1_conv_build_"))
    try:
        if args.openifs_root is not None:
            openifs_root = args.openifs_root.resolve()
        else:
            openifs_root = tmp_path / "openifs_src"
            fetch_upstream_tree(openifs_root)

        so_path = _compile_cy49r1_convection_shared(
            openifs_root, tmp_path / "build", fc=args.fc
        )
        lib = _bind_library(so_path)

        payload: dict[str, Any] = {
            "provenance": {
                "schema_version": GOLDEN_SCHEMA_VERSION,
                "upstream_repo": OPENIFS_REPO,
                "upstream_version": OPENIFS_VERSION,
                "upstream_commit_sha": OPENIFS_COMMIT,
                "routine_or_api": (
                    "SUCUMF,SATUR,CUADJTQ,CUADJTQS,CUANCAPE2,CUININ,"
                    "CUBASEN,CUBASMCN,CUENTR,CUASCN,CUCCDIA,VDFEIS,VDFHGHTN,"
                    "CULIGHT,CULINOX"
                ),
                "compiler_or_env": args.compiler_env,
                "generated_by": "tools/golden_drivers/gen_openifs_cy49r1_convection.py",
            },
            "cases": {
                "constants": _build_constants_payload(lib),
                "cuancape2": _build_cuancape2_cases(lib),
                "cuinin_cubasen": _build_cuinin_cubasen_cases(lib),
                "vdfhghtn": _build_vdfhghtn_cases(lib),
                "cuascn_cuccdia": _build_cuascn_cuccdia_cases(lib),
                "culight_culinox": _build_culight_culinox_cases(lib),
            },
        }

        write_golden_fixture(
            args.out_dir / "openifs_cy49r1_physics_convection_v1.json",
            payload,
            repo_root=REPO_ROOT,
        )
    finally:
        shutil.rmtree(tmp_path, ignore_errors=True)


if __name__ == "__main__":
    main()
