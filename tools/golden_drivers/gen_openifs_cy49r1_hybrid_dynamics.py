#!/usr/bin/env python3
"""Generate version-pinned official OpenIFS CY49R1 Hybrid Dynamics & GPMASSCOR Golden fixtures.

Compiles unmodified ECMWF OpenIFS CY49R1 routines (GPHPRE, GPGRXYB, GPGRGEO,
GPGRP, GPCTY, GPPWC, GPTCO3, GPMASSCOR) together with
``openifs_cy49r1_hybrid_dynamics_shim.F90`` inside a temporary build directory,
executes all diagnostic cases, and emits
``tests/fixtures/golden/openifs_cy49r1_hybrid_dynamics_v1.json``.
"""

from __future__ import annotations

import argparse
import ctypes
import math
import pathlib
import re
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
SHIM_PATH = DRIVER_DIR / "openifs_cy49r1_hybrid_dynamics_shim.F90"
INCLUDE_CY49R1_DIR = DRIVER_DIR / "include_cy49r1"
DEFAULT_OUT_DIR = REPO_ROOT / "tests" / "fixtures" / "golden"

UPSTREAM_PARKIND = "ifs-source/contrib/fiat/src/parkind/parkind1.F90"

UPSTREAM_MODULE_SRCS: tuple[str, ...] = (
    "ifs-source/arpifs/module/codetools.f90",
    "ifs-source/arpifs/module/yomdyncore.F90",
    "ifs-source/arpifs/module/yomcst.F90",
)

UPSTREAM_ADIAB_SRCS: tuple[str, ...] = (
    "ifs-source/arpifs/adiab/gphpre.F90",
    "ifs-source/arpifs/adiab/gpgrxyb.F90",
    "ifs-source/arpifs/adiab/gpgrgeo.F90",
    "ifs-source/arpifs/adiab/gpgrp.F90",
    "ifs-source/arpifs/adiab/gpcty.F90",
    "ifs-source/arpifs/adiab/gppwc.F90",
    "ifs-source/arpifs/adiab/gptco3.F90",
    "ifs-source/arpifs/adiab/gpmasscor.F90",
)

UPSTREAM_HEADERS: tuple[str, ...] = ("ifs-source/arpifs/function/fcttrm.func.h",)

ALL_UPSTREAM_PATHS: tuple[str, ...] = (
    (UPSTREAM_PARKIND,) + UPSTREAM_MODULE_SRCS + UPSTREAM_ADIAB_SRCS + UPSTREAM_HEADERS
)

_GENERATED_INTFBS: dict[str, str] = {
    "gpnorm1.intfb.h": """\
INTERFACE
SUBROUTINE GPNORM1(YDGEOMETRY,PGP,KFIELDS,LDLEVELS,CDLABEL,PNORMS)
USE GEOMETRY_MOD , ONLY : GEOMETRY
USE PARKIND1     , ONLY : JPIM, JPRB
TYPE(GEOMETRY)    ,INTENT(IN)    :: YDGEOMETRY
INTEGER(KIND=JPIM),INTENT(IN)    :: KFIELDS
REAL(KIND=JPRB)   ,INTENT(IN)    :: PGP(YDGEOMETRY%YRDIM%NPROMA,KFIELDS,YDGEOMETRY%YRDIM%NGPBLKS)
LOGICAL           ,INTENT(IN)    :: LDLEVELS
CHARACTER(LEN=*)  ,INTENT(IN),OPTIONAL :: CDLABEL
REAL(KIND=JPRB), INTENT(OUT), OPTIONAL :: PNORMS(3,KFIELDS)
END SUBROUTINE GPNORM1
END INTERFACE
""",
    "speree.intfb.h": """\
INTERFACE
SUBROUTINE SPEREE(YDGEOMETRY,KFLSUR,KFIELD,PSPEC,PREEL,PREELL,PREELM)
USE GEOMETRY_MOD , ONLY : GEOMETRY
USE PARKIND1 , ONLY : JPIM, JPRB
TYPE(GEOMETRY)    ,INTENT(IN)    :: YDGEOMETRY
INTEGER(KIND=JPIM),INTENT(IN)    :: KFLSUR
INTEGER(KIND=JPIM),INTENT(IN)    :: KFIELD
REAL(KIND=JPRB)   ,INTENT(IN)    :: PSPEC(KFLSUR,YDGEOMETRY%YRDIM%NSPEC2)
REAL(KIND=JPRB)   ,INTENT(OUT)   :: PREEL(YDGEOMETRY%YRGEM%NGPTOT,KFIELD,1)
REAL(KIND=JPRB),OPTIONAL,INTENT(OUT) :: PREELL(YDGEOMETRY%YRGEM%NGPTOT,KFIELD,1)
REAL(KIND=JPRB),OPTIONAL,INTENT(OUT) :: PREELM(YDGEOMETRY%YRGEM%NGPTOT,KFIELD,1)
END SUBROUTINE SPEREE
END INTERFACE
""",
    "reespe.intfb.h": """\
INTERFACE
SUBROUTINE REESPE(YDGEOMETRY,KFLSUR,KFIELD,PSPEC,PREEL)
USE GEOMETRY_MOD , ONLY : GEOMETRY
USE PARKIND1 , ONLY : JPIM, JPRB
TYPE(GEOMETRY)    ,INTENT(IN)    :: YDGEOMETRY
INTEGER(KIND=JPIM),INTENT(IN)    :: KFLSUR
INTEGER(KIND=JPIM),INTENT(IN)    :: KFIELD
REAL(KIND=JPRB)   ,INTENT(OUT)   :: PSPEC(KFLSUR,YDGEOMETRY%YRDIM%NSPEC2)
REAL(KIND=JPRB)   ,INTENT(IN)    :: PREEL(YDGEOMETRY%YRGEM%NGPTOT,KFIELD,1)
END SUBROUTINE REESPE
END INTERFACE
""",
    "gpgrxyb.intfb.h": """\
INTERFACE
SUBROUTINE GPGRXYB(KPROMA,KD,KF,KFLEV,LDCOEF,YDVAB,YDCVER,PREL,PREM,PXYB,PXYBDER,&
                 & PDELP, PLNPR, PRDELP, PALPH, PRTGR, PRPRE, PRPP,&
                 & PCOEFD_DER, PLNPRL_DER, PLNPRM_DER, PCOEFA_DER,&
                 & PCOEFAPL_DER, PALPHPLL_DER, PALPHPLM_DER, PALPHL_DER, PALPHM_DER)
USE PARKIND1  , ONLY : JPIM, JPRB
USE YOMCVER   , ONLY : TCVER
USE YOMVERT   , ONLY : TVAB
USE INTDYN_MOD, ONLY : YYTXYB, YYTXYBDER
INTEGER(KIND=JPIM),INTENT(IN)    :: KPROMA, KFLEV, KD, KF
LOGICAL           ,INTENT(IN)    :: LDCOEF
TYPE(TVAB)        ,INTENT(IN)    :: YDVAB
TYPE(TCVER)       ,INTENT(IN)    :: YDCVER
REAL(KIND=JPRB)   ,INTENT(IN)    :: PREL(KPROMA), PREM(KPROMA)
REAL(KIND=JPRB),TARGET,OPTIONAL,INTENT(IN) :: PXYB(KPROMA,KFLEV,YYTXYB%NDIM)
REAL(KIND=JPRB),TARGET,OPTIONAL,INTENT(OUT):: PXYBDER(KPROMA,KFLEV,YYTXYBDER%NDIM)
REAL(KIND=JPRB),TARGET,OPTIONAL,INTENT(IN) :: PDELP(KPROMA,KFLEV), PLNPR(KPROMA,KFLEV), PRDELP(KPROMA,KFLEV), PALPH(KPROMA,KFLEV)
REAL(KIND=JPRB),TARGET,OPTIONAL,INTENT(IN) :: PRTGR(KPROMA,KFLEV), PRPRE(KPROMA,KFLEV), PRPP(KPROMA,KFLEV)
REAL(KIND=JPRB),TARGET,OPTIONAL,INTENT(OUT) :: PCOEFD_DER(KPROMA,KFLEV), PLNPRL_DER(KPROMA,KFLEV), PLNPRM_DER(KPROMA,KFLEV)
REAL(KIND=JPRB),TARGET,OPTIONAL,INTENT(OUT) :: PCOEFA_DER(KPROMA,KFLEV), PCOEFAPL_DER(KPROMA,KFLEV), PALPHPLL_DER(KPROMA,KFLEV)
REAL(KIND=JPRB),TARGET,OPTIONAL,INTENT(OUT) :: PALPHPLM_DER(KPROMA,KFLEV), PALPHL_DER(KPROMA,KFLEV), PALPHM_DER(KPROMA,KFLEV)
END SUBROUTINE GPGRXYB
END INTERFACE
""",
    "gpgrgeo.intfb.h": """\
INTERFACE
SUBROUTINE GPGRGEO(YDGEOMETRY,KPROMA,KD,KF,KFLEV,PRT,PRTL,PRTM,PLNPR,PALPH,PXYBDER,&
                 & POROGL,POROGM,PHIFL,PHIFM,PHIHL,PHIHM,LDNHEE,PRNHPPI,PQCHAL,PQCHAM,&
                 & PNH1L,PNH1M,PLNPRL_DER,PLNPRM_DER,PALPHL_DER,PALPHM_DER)
USE GEOMETRY_MOD , ONLY : GEOMETRY
USE PARKIND1     , ONLY : JPIM, JPRB
USE INTDYN_MOD   , ONLY : YYTXYBDER
TYPE(GEOMETRY),    INTENT(IN)    :: YDGEOMETRY
INTEGER(KIND=JPIM),INTENT(IN)    :: KPROMA, KFLEV, KD, KF
REAL(KIND=JPRB)   ,INTENT(IN)    :: PRT(KPROMA,KFLEV), PRTL(KPROMA,KFLEV), PRTM(KPROMA,KFLEV)
REAL(KIND=JPRB)   ,INTENT(IN)    :: PLNPR(KPROMA,KFLEV), PALPH(KPROMA,KFLEV)
REAL(KIND=JPRB),OPTIONAL,INTENT(IN),TARGET :: PXYBDER(KPROMA,KFLEV,YYTXYBDER%NDIM)
REAL(KIND=JPRB)   ,INTENT(IN)    :: POROGL(KPROMA), POROGM(KPROMA)
REAL(KIND=JPRB)   ,INTENT(OUT)   :: PHIFL(KPROMA,KFLEV), PHIFM(KPROMA,KFLEV)
REAL(KIND=JPRB)   ,INTENT(OUT)   :: PHIHL(KPROMA,0:KFLEV), PHIHM(KPROMA,0:KFLEV)
LOGICAL,OPTIONAL,INTENT(IN)      :: LDNHEE
REAL(KIND=JPRB),OPTIONAL,INTENT(IN)  :: PRNHPPI(KPROMA,KFLEV), PQCHAL(KPROMA,KFLEV), PQCHAM(KPROMA,KFLEV)
REAL(KIND=JPRB),OPTIONAL,INTENT(OUT) :: PNH1L(KPROMA,KFLEV), PNH1M(KPROMA,KFLEV)
REAL(KIND=JPRB),OPTIONAL,INTENT(IN),TARGET :: PLNPRL_DER(KPROMA,KFLEV), PLNPRM_DER(KPROMA,KFLEV)
REAL(KIND=JPRB),OPTIONAL,INTENT(IN),TARGET :: PALPHL_DER(KPROMA,KFLEV), PALPHM_DER(KPROMA,KFLEV)
END SUBROUTINE GPGRGEO
END INTERFACE
""",
    "gpgrp.intfb.h": """\
INTERFACE
SUBROUTINE GPGRP(YDGEOMETRY,KST,KEND,PRT,PRTL,PRTM,PREL,PREM,PRTGR,PALPH,PXYBDER,&
               & PHIHL,PHIHM,PHIFL,PHIFM,PSGRTL,PSGRTM,PALPHPLL_DER,PALPHPLM_DER)
USE GEOMETRY_MOD , ONLY : GEOMETRY
USE PARKIND1     , ONLY : JPIM, JPRB
USE INTDYN_MOD   , ONLY : YYTXYBDER
TYPE(GEOMETRY)    ,INTENT(IN)    :: YDGEOMETRY
INTEGER(KIND=JPIM),INTENT(IN)    :: KST, KEND
REAL(KIND=JPRB)   ,INTENT(IN)    :: PRT(YDGEOMETRY%YRDIM%NPROMA,YDGEOMETRY%YRDIMV%NFLEVG)
REAL(KIND=JPRB)   ,INTENT(IN)    :: PRTL(YDGEOMETRY%YRDIM%NPROMA,YDGEOMETRY%YRDIMV%NFLEVG)
REAL(KIND=JPRB)   ,INTENT(IN)    :: PRTM(YDGEOMETRY%YRDIM%NPROMA,YDGEOMETRY%YRDIMV%NFLEVG)
REAL(KIND=JPRB)   ,INTENT(IN)    :: PREL(YDGEOMETRY%YRDIM%NPROMA), PREM(YDGEOMETRY%YRDIM%NPROMA)
REAL(KIND=JPRB)   ,INTENT(IN)    :: PRTGR(YDGEOMETRY%YRDIM%NPROMA,YDGEOMETRY%YRDIMV%NFLEVG)
REAL(KIND=JPRB)   ,INTENT(IN)    :: PALPH(YDGEOMETRY%YRDIM%NPROMA,YDGEOMETRY%YRDIMV%NFLEVG)
REAL(KIND=JPRB)   ,INTENT(IN), OPTIONAL, TARGET :: PXYBDER(YDGEOMETRY%YRDIM%NPROMA,YDGEOMETRY%YRDIMV%NFLEVG,YYTXYBDER%NDIM)
REAL(KIND=JPRB)   ,INTENT(IN)    :: PHIHL(YDGEOMETRY%YRDIM%NPROMA,0:YDGEOMETRY%YRDIMV%NFLEVG)
REAL(KIND=JPRB)   ,INTENT(IN)    :: PHIHM(YDGEOMETRY%YRDIM%NPROMA,0:YDGEOMETRY%YRDIMV%NFLEVG)
REAL(KIND=JPRB)   ,INTENT(IN)    :: PHIFL(YDGEOMETRY%YRDIM%NPROMA,YDGEOMETRY%YRDIMV%NFLEVG)
REAL(KIND=JPRB)   ,INTENT(IN)    :: PHIFM(YDGEOMETRY%YRDIM%NPROMA,YDGEOMETRY%YRDIMV%NFLEVG)
REAL(KIND=JPRB)   ,INTENT(OUT)   :: PSGRTL(YDGEOMETRY%YRDIM%NPROMA,YDGEOMETRY%YRDIMV%NFLEVG)
REAL(KIND=JPRB)   ,INTENT(OUT)   :: PSGRTM(YDGEOMETRY%YRDIM%NPROMA,YDGEOMETRY%YRDIMV%NFLEVG)
REAL(KIND=JPRB)   ,INTENT(IN), OPTIONAL, TARGET :: PALPHPLL_DER(YDGEOMETRY%YRDIM%NPROMA,YDGEOMETRY%YRDIMV%NFLEVG)
REAL(KIND=JPRB)   ,INTENT(IN), OPTIONAL, TARGET :: PALPHPLM_DER(YDGEOMETRY%YRDIM%NPROMA,YDGEOMETRY%YRDIMV%NFLEVG)
END SUBROUTINE GPGRP
END INTERFACE
""",
    "gpcty.intfb.h": """\
INTERFACE
SUBROUTINE GPCTY(YDVFE,YDCVER,KPROMA,KD,KF,KFLEV,LDRUBC,YDVAB,YDVETA,&
               & PU,PV,PD,PEVT,PXYB,PSPL,PSPM,PRPREF,PCTY,PDPHYCTY,&
               & PDELP,PLNPR,PRDELP,PALPH,PRTGR,PRPRE,PRPP,&
               & PEVEL,PVVEL,PPSDIV,PPSDVBC,PDIVDP)
USE YOMVERT   , ONLY : TVFE, TVAB, TVETA
USE PARKIND1  , ONLY : JPIM, JPRB
USE YOMCVER   , ONLY : TCVER
USE INTDYN_MOD, ONLY : YYTCTY, YYTXYB
TYPE(TVFE)        ,INTENT(IN)    :: YDVFE
TYPE(TCVER)       ,INTENT(IN)    :: YDCVER
INTEGER(KIND=JPIM),INTENT(IN)    :: KPROMA, KFLEV, KD, KF
LOGICAL           ,INTENT(IN)    :: LDRUBC
TYPE(TVAB)        ,INTENT(IN)    :: YDVAB
TYPE(TVETA)       ,INTENT(IN)    :: YDVETA
REAL(KIND=JPRB)   ,INTENT(IN)    :: PU(KPROMA,KFLEV), PV(KPROMA,KFLEV), PD(KPROMA,KFLEV), PEVT(KPROMA)
REAL(KIND=JPRB),TARGET,OPTIONAL,INTENT(IN)  :: PXYB(KPROMA,KFLEV,YYTXYB%NDIM)
REAL(KIND=JPRB)   ,INTENT(IN)    :: PSPL(KPROMA), PSPM(KPROMA), PRPREF(KPROMA,KFLEV)
REAL(KIND=JPRB),TARGET,OPTIONAL,INTENT(OUT) :: PCTY(KPROMA,0:KFLEV,YYTCTY%NDIM)
REAL(KIND=JPRB),OPTIONAL,INTENT(IN) :: PDPHYCTY(KPROMA,KFLEV)
REAL(KIND=JPRB),TARGET,OPTIONAL,INTENT(IN)  :: PDELP(KPROMA,KFLEV), PLNPR(KPROMA,KFLEV), PRDELP(KPROMA,KFLEV), PALPH(KPROMA,KFLEV)
REAL(KIND=JPRB),TARGET,OPTIONAL,INTENT(IN)  :: PRTGR(KPROMA,KFLEV), PRPRE(KPROMA,KFLEV), PRPP(KPROMA,KFLEV)
REAL(KIND=JPRB),TARGET,OPTIONAL,INTENT(OUT) :: PEVEL(KPROMA,0:KFLEV), PVVEL(KPROMA,0:KFLEV), PPSDIV(KPROMA,0:KFLEV)
REAL(KIND=JPRB),TARGET,OPTIONAL,INTENT(OUT) :: PPSDVBC(KPROMA,0:KFLEV), PDIVDP(KPROMA,0:KFLEV)
END SUBROUTINE GPCTY
END INTERFACE
""",
    "gppwc.intfb.h": """\
INTERFACE
SUBROUTINE GPPWC(KPROMA,KSTART,KPROF,KFLEV,PWCH,PQ,PRXP)
USE PARKIND1 , ONLY : JPIM, JPRB
INTEGER(KIND=JPIM),INTENT(IN)    :: KPROMA, KFLEV, KSTART, KPROF
REAL(KIND=JPRB)   ,INTENT(OUT)   :: PWCH(KPROMA,0:KFLEV)
REAL(KIND=JPRB)   ,INTENT(IN)    :: PQ(KPROMA,KFLEV)
REAL(KIND=JPRB)   ,INTENT(IN)    :: PRXP(KPROMA,0:KFLEV)
END SUBROUTINE GPPWC
END INTERFACE
""",
    "gptco3.intfb.h": """\
INTERFACE
SUBROUTINE GPTCO3(KPROMA,KSTART,KPROF,KFLEV,PDELP,PO3,PDTCO3)
USE PARKIND1 , ONLY : JPIM, JPRB
INTEGER(KIND=JPIM),INTENT(IN)    :: KPROMA, KFLEV, KSTART, KPROF
REAL(KIND=JPRB)   ,INTENT(IN)    :: PDELP(KPROMA,KFLEV), PO3(KPROMA,KFLEV)
REAL(KIND=JPRB)   ,INTENT(OUT)   :: PDTCO3(KPROMA)
END SUBROUTINE GPTCO3
END INTERFACE
""",
    "gpmasscor.intfb.h": """\
INTERFACE
SUBROUTINE GPMASSCOR(YDGEOMETRY,YGFL,YDDYN,KGPMASCOR,PGPF,YDSP,PGMASS0,PGMASSI,PGMASSINC)
USE GEOMETRY_MOD       , ONLY : GEOMETRY
USE PARKIND1           , ONLY : JPIM , JPRB
USE YOM_YGFL           , ONLY : TYPE_GFLD
USE YOMDYN             , ONLY : TDYN
USE SPECTRAL_FIELDS_MOD, ONLY : SPECTRAL_FIELD
TYPE(GEOMETRY)      ,INTENT(IN)    :: YDGEOMETRY
TYPE(TDYN)          ,INTENT(IN)    :: YDDYN
TYPE(TYPE_GFLD)     ,INTENT(IN)    :: YGFL
INTEGER(KIND=JPIM)  ,INTENT(IN)    :: KGPMASCOR
REAL(KIND=JPRB)     ,INTENT(IN)    :: PGMASS0, PGMASSI
REAL(KIND=JPRB)     ,INTENT(INOUT) :: PGMASSINC
REAL(KIND=JPRB)     ,INTENT(INOUT) :: PGPF(YDGEOMETRY%YRGEM%NGPTOT)
TYPE(SPECTRAL_FIELD),INTENT(INOUT) :: YDSP
END SUBROUTINE GPMASSCOR
END INTERFACE
""",
}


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


def _compiler_summary(fc: str) -> str:
    res = subprocess.run([fc, "--version"], capture_output=True, text=True, check=False)
    first_line = (res.stdout or res.stderr or "gfortran").splitlines()[0].strip()
    m = re.search(r"(\d+\.\d+\.\d+)", first_line)
    ver = m.group(1) if m else first_line
    return f"{pathlib.Path(fc).name} {ver} -O2 -fPIC -ffree-line-length-none"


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


def _compile_cy49r1_hybrid_dynamics_shared(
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
    stubs_src = build_dir / "cy49r1_hd_stubs.F90"
    wrappers_src = build_dir / "cy49r1_hd_wrappers.F90"
    stubs_src.write_text(stubs_src_text, encoding="utf-8")
    wrappers_src.write_text(wrappers_src_text, encoding="utf-8")

    gen_inc_dir = build_dir / "include"
    gen_inc_dir.mkdir(parents=True, exist_ok=True)
    for fname, body in _GENERATED_INTFBS.items():
        (gen_inc_dir / fname).write_text(body, encoding="utf-8")

    mod_dir = build_dir / "mod"
    obj_dir = build_dir / "obj"
    mod_dir.mkdir(parents=True, exist_ok=True)
    obj_dir.mkdir(parents=True, exist_ok=True)

    include_dirs = [
        gen_inc_dir,
        INCLUDE_CY49R1_DIR,
        openifs_root / "ifs-source" / "arpifs" / "function",
    ]

    units: list[pathlib.Path] = [
        openifs_root / UPSTREAM_PARKIND,
        stubs_src,
        *(openifs_root / rel for rel in UPSTREAM_MODULE_SRCS),
        *(openifs_root / rel for rel in UPSTREAM_ADIAB_SRCS),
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

    so_path = build_dir / "libopenifs_cy49r1_hybrid_dynamics_golden.so"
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
    c_i = ctypes.c_int
    c_d = ctypes.c_double

    lib.cy49r1_hd_init_constants_c.argtypes = [c_dp]
    lib.cy49r1_hd_gphpre_gpgrxyb_c.argtypes = [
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
    ]
    lib.cy49r1_hd_gpgrgeo_gpgrp_c.argtypes = [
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
        c_dp,
        c_dp,
        c_dp,
        c_dp,
        c_dp,
        c_dp,
        c_dp,
    ]
    lib.cy49r1_hd_gpcty_c.argtypes = [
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
        c_dp,
    ]
    lib.cy49r1_hd_gppwc_gptco3_c.argtypes = [
        c_i,
        c_i,
        c_dp,
        c_dp,
        c_dp,
        c_dp,
        c_dp,
        c_dp,
    ]
    lib.cy49r1_hd_init_f8_c.argtypes = [c_dp, c_dp]
    lib.cy49r1_hd_gpmasscor_c.argtypes = [
        c_i,
        c_d,
        c_d,
        c_d,
        c_d,
        c_dp,
        c_dp,
        c_dp,
        c_dp,
        c_dp,
        c_dp,
    ]
    return lib


def _f64(arr: Any) -> np.ndarray:
    return np.ascontiguousarray(arr, dtype=np.float64)


def _ptr(arr: np.ndarray) -> Any:
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double))


def _hybrid_l19_ptop0() -> tuple[np.ndarray, np.ndarray]:
    """L19 hybrid (VAH, VBH) with p_top = 0 Pa (IFIRST = 2)."""
    p_half = np.array(
        [
            0.0,
            200.0,
            600.0,
            1400.0,
            2800.0,
            5000.0,
            8000.0,
            12000.0,
            17500.0,
            24500.0,
            33000.0,
            42500.0,
            52500.0,
            62500.0,
            72000.0,
            80500.0,
            88000.0,
            94000.0,
            98500.0,
            101325.0,
        ],
        dtype=np.float64,
    )
    ps_ref = 101325.0
    vbh = (np.maximum(0.0, p_half - 5000.0) / (ps_ref - 5000.0)) ** 1.35
    vbh[-1] = 1.0
    vah = np.maximum(0.0, p_half - ps_ref * vbh)
    vah[0] = 0.0
    vah[-1] = 0.0
    return _f64(vah), _f64(vbh)


def _hybrid_l15_ptop100() -> tuple[np.ndarray, np.ndarray]:
    """L15 hybrid (VAH, VBH) with p_top = 100 Pa > TOPPRES (IFIRST = 1)."""
    p_half = np.array(
        [
            100.0,
            500.0,
            1500.0,
            3500.0,
            7000.0,
            12000.0,
            19000.0,
            28000.0,
            39000.0,
            51000.0,
            64000.0,
            76000.0,
            86500.0,
            95000.0,
            99000.0,
            101325.0,
        ],
        dtype=np.float64,
    )
    ps_ref = 101325.0
    vbh = (np.maximum(0.0, p_half - 4000.0) / (ps_ref - 4000.0)) ** 1.25
    vbh[-1] = 1.0
    vah = np.maximum(0.0, p_half - ps_ref * vbh)
    vah[0] = 100.0
    vah[-1] = 0.0
    return _f64(vah), _f64(vbh)


def _run_gpgrxyb(
    lib: ctypes.CDLL,
    vah: np.ndarray,
    vbh: np.ndarray,
    ps: np.ndarray,
    prel: np.ndarray,
    prem: np.ndarray,
    *,
    ndlnpr: int,
    laprxpk: bool,
) -> dict[str, Any]:
    kflev = int(vah.size - 1)
    kproma = int(ps.size)
    presh = _f64(np.zeros((kflev + 1, kproma)))
    presf = _f64(np.zeros((kflev, kproma)))
    pxyb = _f64(np.zeros((7, kflev, kproma)))
    pxybder = _f64(np.zeros((9, kflev, kproma)))
    lib.cy49r1_hd_gphpre_gpgrxyb_c(
        kproma,
        kflev,
        ndlnpr,
        1 if laprxpk else 0,
        _ptr(vah),
        _ptr(vbh),
        _ptr(ps),
        _ptr(prel),
        _ptr(prem),
        _ptr(presh),
        _ptr(presf),
        _ptr(pxyb),
        _ptr(pxybder),
    )
    xyb_names = ("delp", "rdelp", "lnpr", "alph", "rtgr", "rpre", "rpp")
    der_names = (
        "lnprl",
        "lnprm",
        "alphl",
        "alphm",
        "alphpll",
        "alphplm",
        "coefd",
        "coefa",
        "coefapl",
    )
    return {
        "klev": kflev,
        "ncol": kproma,
        "ndlnpr": ndlnpr,
        "laprxpk": laprxpk,
        "vah": vah.tolist(),
        "vbh": vbh.tolist(),
        "ps": ps.tolist(),
        "prel": prel.tolist(),
        "prem": prem.tolist(),
        "presh": presh.tolist(),
        "presf": presf.tolist(),
        **{name: pxyb[idx].tolist() for idx, name in enumerate(xyb_names)},
        **{name: pxybder[idx].tolist() for idx, name in enumerate(der_names)},
    }


def _build_gpgrxyb_cases(lib: ctypes.CDLL) -> dict[str, Any]:
    vah19, vbh19 = _hybrid_l19_ptop0()
    vah15, vbh15 = _hybrid_l15_ptop100()
    ps = _f64([55000.0, 101325.0, 96500.0])
    prel = _f64([-1.5e-3, 8.0e-4, -2.2e-3])
    prem = _f64([1.1e-3, -6.5e-4, 1.7e-3])
    return {
        "l19_ptop0_ndlnpr0": _run_gpgrxyb(
            lib, vah19, vbh19, ps, prel, prem, ndlnpr=0, laprxpk=True
        ),
        "l19_ptop0_ndlnpr1": _run_gpgrxyb(
            lib, vah19, vbh19, ps, prel, prem, ndlnpr=1, laprxpk=True
        ),
        "l15_ptop100_ndlnpr0": _run_gpgrxyb(
            lib, vah15, vbh15, ps, prel, prem, ndlnpr=0, laprxpk=True
        ),
    }


def _build_gpgrgeo_gpgrp_cases(
    lib: ctypes.CDLL, cst: dict[str, float]
) -> dict[str, Any]:
    rg = cst["rg"]
    rd = cst["rd"]
    rv = 1000.0 * (6.0221367e23 * 1.380658e-23) / 18.0153
    retv = rv / rd - 1.0

    results: dict[str, Any] = {}
    for label, (vah, vbh) in (
        ("ifirst2_l19_ptop0", _hybrid_l19_ptop0()),
        ("ifirst1_l15_ptop100", _hybrid_l15_ptop100()),
    ):
        kflev = int(vah.size - 1)
        ncol = 3
        eta = np.linspace(0.02, 0.98, kflev)

        # Col 0: isothermal zero-PGF over steep mountain slope
        t_iso = 260.0
        phi_s0 = rg * 3500.0
        porogl_0 = 0.08
        porogm_0 = -0.05
        ps_0 = 101325.0 * math.exp(-phi_s0 / (rd * t_iso))
        prel_0 = -(ps_0 / (rd * t_iso)) * porogl_0
        prem_0 = -(ps_0 / (rd * t_iso)) * porogm_0

        # Col 1: baroclinic midlatitude frontal slope
        ps_1 = 100200.0
        porogl_1 = -0.015
        porogm_1 = 0.020
        prel_1 = -1.2e-3
        prem_1 = 9.0e-4

        # Col 2: moist tropical profile
        ps_2 = 101100.0
        porogl_2 = 0.002
        porogm_2 = -0.001
        prel_2 = 3.5e-4
        prem_2 = -2.5e-4

        ps = _f64([ps_0, ps_1, ps_2])
        prel = _f64([prel_0, prel_1, prel_2])
        prem = _f64([prem_0, prem_1, prem_2])
        porogl = _f64([porogl_0, porogl_1, porogl_2])
        porogm = _f64([porogm_0, porogm_1, porogm_2])

        prt = _f64(np.zeros((kflev, ncol)))
        prtl = _f64(np.zeros((kflev, ncol)))
        prtm = _f64(np.zeros((kflev, ncol)))

        # Col 0: exact constant RT, grad(RT) = 0
        prt[:, 0] = rd * t_iso

        # Col 1: dry baroclinic frontal thermal wind shear
        t_midlat = (
            215.0 + 70.0 * (eta**1.4) + 18.0 * np.exp(-(((eta - 0.15) / 0.12) ** 2))
        )
        prt[:, 1] = rd * t_midlat
        prtl[:, 1] = rd * (-1.4e-5 * np.sin(math.pi * eta) - 0.6e-5)
        prtm[:, 1] = rd * (2.2e-5 * (0.4 - eta))

        # Col 2: moist tropical profile (R = Rd * (1 + retv * q))
        t_trop = (
            196.0 + 105.0 * (eta**1.6) + 25.0 * np.exp(-(((eta - 0.10) / 0.10) ** 2))
        )
        q_trop = 0.018 * (eta**3.2) + 2.5e-6
        r_trop = rd * (1.0 + retv * q_trop)
        dt_dx = 3.0e-6 * np.sin(2.0 * math.pi * eta)
        dt_dy = -4.0e-6 * eta
        dq_dx = -1.5e-9 * (eta**2.5)
        dq_dy = 2.0e-9 * (eta**2.5)
        prt[:, 2] = r_trop * t_trop
        prtl[:, 2] = r_trop * dt_dx + t_trop * rd * retv * dq_dx
        prtm[:, 2] = r_trop * dt_dy + t_trop * rd * retv * dq_dy

        presh = _f64(np.zeros((kflev + 1, ncol)))
        presf = _f64(np.zeros((kflev, ncol)))
        pxyb = _f64(np.zeros((7, kflev, ncol)))
        pxybder = _f64(np.zeros((9, kflev, ncol)))
        phihl = _f64(np.zeros((kflev + 1, ncol)))
        phihm = _f64(np.zeros((kflev + 1, ncol)))
        phifl = _f64(np.zeros((kflev, ncol)))
        phifm = _f64(np.zeros((kflev, ncol)))
        psgrtl = _f64(np.zeros((kflev, ncol)))
        psgrtm = _f64(np.zeros((kflev, ncol)))

        lib.cy49r1_hd_gpgrgeo_gpgrp_c(
            ncol,
            kflev,
            0,
            _ptr(vah),
            _ptr(vbh),
            _ptr(ps),
            _ptr(prel),
            _ptr(prem),
            _ptr(porogl),
            _ptr(porogm),
            _ptr(prt),
            _ptr(prtl),
            _ptr(prtm),
            _ptr(presh),
            _ptr(presf),
            _ptr(pxyb),
            _ptr(pxybder),
            _ptr(phihl),
            _ptr(phihm),
            _ptr(phifl),
            _ptr(phifm),
            _ptr(psgrtl),
            _ptr(psgrtm),
        )

        iso_max_pgf = float(
            max(np.max(np.abs(psgrtl[:, 0])), np.max(np.abs(psgrtm[:, 0])))
        )
        assert iso_max_pgf < 1e-13, (
            f"{label}: isothermal zero-PGF exceeded 1e-13: {iso_max_pgf}"
        )

        results[label] = {
            "klev": kflev,
            "ncol": ncol,
            "ndlnpr": 0,
            "regimes": [
                "isothermal_steep_slope",
                "baroclinic_midlat_front",
                "moist_tropical",
            ],
            "vah": vah.tolist(),
            "vbh": vbh.tolist(),
            "ps": ps.tolist(),
            "prel": prel.tolist(),
            "prem": prem.tolist(),
            "porogl": porogl.tolist(),
            "porogm": porogm.tolist(),
            "prt": prt.tolist(),
            "prtl": prtl.tolist(),
            "prtm": prtm.tolist(),
            "lnpr": pxyb[2].tolist(),
            "alph": pxyb[3].tolist(),
            "rtgr": pxyb[4].tolist(),
            "lnprl": pxybder[0].tolist(),
            "lnprm": pxybder[1].tolist(),
            "alphl": pxybder[2].tolist(),
            "alphm": pxybder[3].tolist(),
            "alphpll": pxybder[4].tolist(),
            "alphplm": pxybder[5].tolist(),
            "phihl": phihl.tolist(),
            "phihm": phihm.tolist(),
            "phifl": phifl.tolist(),
            "phifm": phifm.tolist(),
            "psgrtl": psgrtl.tolist(),
            "psgrtm": psgrtm.tolist(),
            "isothermal_zero_pgf_max": iso_max_pgf,
        }
    return results


def _build_gpcty_cases(lib: ctypes.CDLL) -> dict[str, Any]:
    vah, vbh = _hybrid_l19_ptop0()
    kflev = int(vah.size - 1)
    ncol = 3
    eta = np.linspace(0.02, 0.98, kflev)

    ps = _f64([101200.0, 82000.0, 98500.0])
    pspl = _f64([1.1e-3, -2.4e-3, 6.0e-4])
    pspm = _f64([-8.0e-4, 1.5e-3, 1.2e-3])
    pevt = _f64([4.5e-3, -6.0e-3, 2.0e-3])

    pu = _f64(
        np.column_stack(
            [
                22.0 * np.sin(math.pi * eta) + 4.0,
                -18.0 * eta + 25.0 * np.exp(-(((eta - 0.35) / 0.18) ** 2)),
                10.0 * np.cos(1.5 * math.pi * eta),
            ]
        )
    )
    pv = _f64(
        np.column_stack(
            [
                -8.0 * np.cos(math.pi * eta),
                14.0 * np.sin(2.0 * math.pi * eta),
                -6.0 * (eta - 0.5),
            ]
        )
    )
    pd = _f64(
        np.column_stack(
            [
                1.8e-5 * np.cos(math.pi * eta),
                -2.5e-5 * np.sin(2.0 * math.pi * eta),
                1.2e-5 * (2.0 * eta - 1.0),
            ]
        )
    )
    dphycty = _f64(
        np.column_stack(
            [
                2.5e-6 * np.exp(-(((eta - 0.75) / 0.15) ** 2)),
                -1.8e-6 * np.exp(-(((eta - 0.60) / 0.20) ** 2)),
                1.1e-6 * np.sin(math.pi * eta),
            ]
        )
    )

    variants: dict[str, Any] = {}
    for name, ldrubc, has_dphy in (
        ("standard_ldrubc_false", False, False),
        ("nonzero_rubc_pevt", True, False),
        ("nonzero_dphycty", False, True),
    ):
        presh = _f64(np.zeros((kflev + 1, ncol)))
        presf = _f64(np.zeros((kflev, ncol)))
        pxyb = _f64(np.zeros((7, kflev, ncol)))
        pcty = _f64(np.zeros((5, kflev + 1, ncol)))
        lib.cy49r1_hd_gpcty_c(
            ncol,
            kflev,
            0,
            1 if ldrubc else 0,
            1 if has_dphy else 0,
            _ptr(vah),
            _ptr(vbh),
            _ptr(ps),
            _ptr(pspl),
            _ptr(pspm),
            _ptr(pevt),
            _ptr(pu),
            _ptr(pv),
            _ptr(pd),
            _ptr(dphycty),
            _ptr(presh),
            _ptr(presf),
            _ptr(pxyb),
            _ptr(pcty),
        )
        evel = pcty[0]
        assert np.allclose(evel[-1], 0.0, atol=1e-13)
        if ldrubc:
            assert np.allclose(evel[0], pevt, atol=1e-13)
        else:
            assert np.allclose(evel[0], 0.0, atol=1e-13)
        variants[name] = {
            "ldrubc": ldrubc,
            "has_dphycty": has_dphy,
            "evel": evel.tolist(),
            "vvel": pcty[1, 1:, :].tolist(),
            "psdiv": pcty[2].tolist(),
            "psdvbc": pcty[3].tolist(),
            "divdp": pcty[4, 1:, :].tolist(),
        }

    # Recompute pressure metadata once (identical across the 3 variants)
    presh = _f64(np.zeros((kflev + 1, ncol)))
    presf = _f64(np.zeros((kflev, ncol)))
    pxyb = _f64(np.zeros((7, kflev, ncol)))
    pcty = _f64(np.zeros((5, kflev + 1, ncol)))
    lib.cy49r1_hd_gpcty_c(
        ncol,
        kflev,
        0,
        0,
        0,
        _ptr(vah),
        _ptr(vbh),
        _ptr(ps),
        _ptr(pspl),
        _ptr(pspm),
        _ptr(pevt),
        _ptr(pu),
        _ptr(pv),
        _ptr(pd),
        _ptr(dphycty),
        _ptr(presh),
        _ptr(presf),
        _ptr(pxyb),
        _ptr(pcty),
    )

    return {
        "klev": kflev,
        "ncol": ncol,
        "ndlnpr": 0,
        "vah": vah.tolist(),
        "vbh": vbh.tolist(),
        "ps": ps.tolist(),
        "pspl": pspl.tolist(),
        "pspm": pspm.tolist(),
        "pevt": pevt.tolist(),
        "pu": pu.tolist(),
        "pv": pv.tolist(),
        "pd": pd.tolist(),
        "dphycty": dphycty.tolist(),
        "presh": presh.tolist(),
        "presf": presf.tolist(),
        "delp": pxyb[0].tolist(),
        "rdelp": pxyb[1].tolist(),
        "lnpr": pxyb[2].tolist(),
        "alph": pxyb[3].tolist(),
        "rtgr": pxyb[4].tolist(),
        "variants": variants,
    }


def _build_gppwc_gptco3_cases(lib: ctypes.CDLL) -> dict[str, Any]:
    vah, vbh = _hybrid_l19_ptop0()
    kflev = int(vah.size - 1)
    ncol = 3
    ps = _f64([101000.0, 100500.0, 99500.0])
    zeros = _f64(np.zeros(ncol))
    presh = _f64(np.zeros((kflev + 1, ncol)))
    presf = _f64(np.zeros((kflev, ncol)))
    pxyb = _f64(np.zeros((7, kflev, ncol)))
    pxybder = _f64(np.zeros((9, kflev, ncol)))
    lib.cy49r1_hd_gphpre_gpgrxyb_c(
        ncol,
        kflev,
        0,
        1,
        _ptr(vah),
        _ptr(vbh),
        _ptr(ps),
        _ptr(zeros),
        _ptr(zeros),
        _ptr(presh),
        _ptr(presf),
        _ptr(pxyb),
        _ptr(pxybder),
    )
    delp = _f64(pxyb[0])
    ln_p_hpa = np.log(np.maximum(presf / 100.0, 1.0))

    # Tropical, midlatitude, polar moisture & ozone mixing ratios (kg kg-1)
    pq = _f64(
        np.column_stack(
            [
                0.019 * (presf[:, 0] / ps[0]) ** 3.2 + 2.5e-6,
                0.008 * (presf[:, 1] / ps[1]) ** 3.6 + 2.5e-6,
                0.0016 * (presf[:, 2] / ps[2]) ** 4.0 + 2.5e-6,
            ]
        )
    )
    po3 = _f64(
        np.column_stack(
            [
                9.5e-6 * np.exp(-(((ln_p_hpa[:, 0] - math.log(15.0)) / 1.1) ** 2))
                + 4.0e-8,
                8.5e-6 * np.exp(-(((ln_p_hpa[:, 1] - math.log(35.0)) / 1.2) ** 2))
                + 6.0e-8,
                7.8e-6 * np.exp(-(((ln_p_hpa[:, 2] - math.log(55.0)) / 1.25) ** 2))
                + 5.0e-8,
            ]
        )
    )

    pwch = _f64(np.zeros((kflev + 1, ncol)))
    pdtco3 = _f64(np.zeros(ncol))
    lib.cy49r1_hd_gppwc_gptco3_c(
        ncol,
        kflev,
        _ptr(presh),
        _ptr(delp),
        _ptr(pq),
        _ptr(po3),
        _ptr(pwch),
        _ptr(pdtco3),
    )

    assert np.all(pwch[0] == 0.0)
    assert np.all(np.diff(pwch, axis=0) >= 0.0)
    assert np.all(pdtco3 > 0.0)

    return {
        "klev": kflev,
        "ncol": ncol,
        "regimes": ["tropical", "midlatitude", "polar"],
        "presh": presh.tolist(),
        "delp": delp.tolist(),
        "pq": pq.tolist(),
        "po3": po3.tolist(),
        "pwch": pwch.tolist(),
        "pdtco3": pdtco3.tolist(),
    }


def _build_gpmasscor_cases(lib: ctypes.CDLL, cst: dict[str, float]) -> dict[str, Any]:
    """Build F8 Gaussian grid analytical Y_2^0 + Y_3^2 GPMASSCOR golden cases."""
    nlat, nlon, trunc = 16, 32, 15
    ngptot = nlat * nlon
    nspec2 = (trunc + 1) * (trunc + 2)

    nodes, weights = np.polynomial.legendre.leggauss(nlat)
    mu = _f64(nodes[::-1])
    gw = _f64(0.5 * weights[::-1])
    assert abs(float(np.sum(gw)) - 1.0) < 1e-14
    lib.cy49r1_hd_init_f8_c(_ptr(mu), _ptr(gw))

    lam = 2.0 * math.pi * np.arange(nlon, dtype=np.float64) / float(nlon)
    # IFS-normalized spherical harmonics: 0.5 * int_{-1}^1 [P_n^m]^2 dmu = 1
    p20 = 0.5 * math.sqrt(5.0) * (3.0 * mu * mu - 1.0)
    p32 = 0.5 * math.sqrt(105.0 / 2.0) * mu * (1.0 - mu * mu)

    y20 = np.repeat(p20[:, None], nlon, axis=1).reshape(ngptot)
    y32_cos = (2.0 * p32[:, None] * np.cos(2.0 * lam)[None, :]).reshape(ngptot)
    y32_sin = (2.0 * p32[:, None] * np.sin(2.0 * lam)[None, :]).reshape(ngptot)

    lnsp_in = _f64(math.log(101325.0) + 0.03 * y20 - 0.015 * y32_cos + 0.008 * y32_sin)
    orog_in = _f64(3000.0 + 4000.0 * y20 + 2500.0 * y32_cos - 1200.0 * y32_sin)

    ps_in = np.exp(lnsp_in).reshape(nlat, nlon)
    pgmass0 = float(np.sum(gw * np.mean(ps_in, axis=1)))
    pgmassi = pgmass0 - 350.0
    pgmassinc_in = math.log(pgmass0 / pgmassi)
    rcmslp0 = 1.0
    rtsur = 288.15

    modes: dict[str, Any] = {}
    for kgpmascor, mode_name in ((0, "proportional"), (1, "weighted")):
        lnsp_io = _f64(lnsp_in.copy())
        pgmassinc_io = _f64([pgmassinc_in])
        sp_in_out = _f64(np.zeros(nspec2))
        sp_out = _f64(np.zeros(nspec2))
        ps_mean_out = _f64(np.zeros(2))
        lib.cy49r1_hd_gpmasscor_c(
            kgpmascor,
            rcmslp0,
            rtsur,
            pgmass0,
            pgmassi,
            _ptr(pgmassinc_io),
            _ptr(lnsp_io),
            _ptr(orog_in),
            _ptr(sp_in_out),
            _ptr(sp_out),
            _ptr(ps_mean_out),
        )
        assert abs(float(ps_mean_out[0]) - pgmass0) / pgmass0 < 1e-13
        assert abs(float(ps_mean_out[1]) - pgmassi) / pgmassi < 1e-11
        assert abs(float(pgmassinc_io[0])) < 1e-15
        modes[mode_name] = {
            "kgpmascor": kgpmascor,
            "lnsp_out": lnsp_io.tolist(),
            "ps_mean_before": float(ps_mean_out[0]),
            "ps_mean_after": float(ps_mean_out[1]),
            "pgmassinc_out": float(pgmassinc_io[0]),
        }

    # Verify analytical spectral coefficients match REESPE output cleanly
    assert abs(float(sp_in_out[0]) - math.log(101325.0)) < 1e-12
    return {
        "grid_name": "F8",
        "nlat": nlat,
        "nlon": nlon,
        "trunc": trunc,
        "rcmslp0": rcmslp0,
        "rtsur": rtsur,
        "ra": cst["ra"],
        "rd": cst["rd"],
        "pgmass0": pgmass0,
        "pgmassi": pgmassi,
        "pgmassinc_in": pgmassinc_in,
        "lnsp_in": lnsp_in.tolist(),
        "orog_in": orog_in.tolist(),
        "modes": modes,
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
        default=None,
        help="Sanitized compiler_or_env provenance string.",
    )
    args = parser.parse_args()

    if args.print_upstream_paths:
        for rel in ALL_UPSTREAM_PATHS:
            print(rel)
        return

    if not args.openifs_root and not args.fetch_upstream:
        parser.error("Specify --openifs-root PATH or --fetch-upstream")

    tmp_path = pathlib.Path(tempfile.mkdtemp(prefix="cy49r1_hd_build_"))
    try:
        if args.openifs_root is not None:
            openifs_root = args.openifs_root.resolve()
        else:
            openifs_root = tmp_path / "openifs_src"
            fetch_upstream_tree(openifs_root)

        so_path = _compile_cy49r1_hybrid_dynamics_shared(
            openifs_root, tmp_path / "build", fc=args.fc
        )
        lib = _bind_library(so_path)

        cst_arr = _f64(np.zeros(5))
        lib.cy49r1_hd_init_constants_c(_ptr(cst_arr))
        cst = {
            "rg": float(cst_arr[0]),
            "rd": float(cst_arr[1]),
            "rcvd": float(cst_arr[2]),
            "ra": float(cst_arr[3]),
            "rpi": float(cst_arr[4]),
            "toppres": 0.1,
            "rhydr0_ndlnpr0": math.log(2.0),
            "rtsur": 288.15,
            "rcmslp0": 1.0,
        }

        compiler_env = args.compiler_env or _compiler_summary(args.fc)
        payload: dict[str, Any] = {
            "provenance": {
                "schema_version": GOLDEN_SCHEMA_VERSION,
                "upstream_repo": OPENIFS_REPO,
                "upstream_version": OPENIFS_VERSION,
                "upstream_commit_sha": OPENIFS_COMMIT,
                "routine_or_api": "GPHPRE,GPGRXYB,GPGRGEO,GPGRP,GPCTY,GPPWC,GPTCO3,GPMASSCOR",
                "compiler_or_env": compiler_env,
                "generated_by": "tools/golden_drivers/gen_openifs_cy49r1_hybrid_dynamics.py",
            },
            "cases": {
                "constants": cst,
                "gpgrxyb": _build_gpgrxyb_cases(lib),
                "gpgrgeo_gpgrp": _build_gpgrgeo_gpgrp_cases(lib, cst),
                "gpcty": _build_gpcty_cases(lib),
                "gppwc_gptco3": _build_gppwc_gptco3_cases(lib),
                "gpmasscor": _build_gpmasscor_cases(lib, cst),
            },
        }

        write_golden_fixture(
            args.out_dir / "openifs_cy49r1_hybrid_dynamics_v1.json",
            payload,
            repo_root=REPO_ROOT,
        )
    finally:
        shutil.rmtree(tmp_path, ignore_errors=True)


if __name__ == "__main__":
    main()
