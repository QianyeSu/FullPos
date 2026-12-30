#!/usr/bin/env python3
"""Generate version-pinned OpenIFS CY49R1 Golden Reference fixtures for stretched spectral filtering and tilted Schmidt transforms.

Compiles unmodified ECMWF OpenIFS CY49R1 routines (``FPFILTER``, ``CPFPFILTER``,
``SPOS``, ``DILAT_MAPPING``, ``DILAT_CALC``, ``DILAT_DEVIATION``, ``SULFI``,
``MXMAOP``, ``SGEMMX``, ``SUGEM2``, ``YOMFPFILTERS``, ``YOMCST``, ``YOMDYNCORE``)
linked against compiled unmodified ECMWF ``ecTrans 1.0.0`` + ``fiat 1.0.0`` and
``openifs_cy49r1_stretched_spectral_shim.F90``, executes every stretched filter
and tilted/stretched Schmidt geometry & spectral transform case, and emits
``tests/fixtures/golden/openifs_cy49r1_stretched_spectral_v1.json``.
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
DRIVER_DIR = pathlib.Path(__file__).resolve().parent
for _p in (TOOLS_DIR, DRIVER_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from gen_ectrans_spectral import (  # noqa: E402
    UPSTREAM_COMMIT_SHA as ECTRANS_COMMIT,
    EctransContext,
    _bind_ectrans,
    _compile_ectrans_shared,
)
from golden_reference import (  # noqa: E402
    GOLDEN_SCHEMA_VERSION,
    write_golden_fixture,
)

OPENIFS_REPO = "https://github.com/ecmwf-ifs/openifs"
OPENIFS_VERSION = "CY49R1"
OPENIFS_COMMIT = "cd4484bf471c6fb55c4c58e22846e837df9e9190"
RAW_BASE_URL = f"https://raw.githubusercontent.com/ecmwf-ifs/openifs/{OPENIFS_COMMIT}"

SHIM_PATH = DRIVER_DIR / "openifs_cy49r1_stretched_spectral_shim.F90"
DEFAULT_ECTRANS_CONTRIB = REPO_ROOT / "extern" / "fullpos" / "upstream" / "contrib"
DEFAULT_UPSTREAM_ARPIFS = REPO_ROOT / "extern" / "fullpos" / "upstream" / "arpifs"
DEFAULT_OUT_DIR = REPO_ROOT / "tests" / "fixtures" / "golden"

UPSTREAM_CY49R1_MODS: tuple[str, ...] = (
    "ifs-source/arpifs/module/yomdyncore.F90",
    "ifs-source/arpifs/module/yomcst.F90",
    "ifs-source/arpifs/module/yomfpfilters.F90",
    "ifs-source/algor/module/dilatation_mod.F90",
)

UPSTREAM_CY49R1_SRCS: tuple[str, ...] = (
    "ifs-source/algor/internal/linalg/sgemmx.F90",
    "ifs-source/algor/external/linalg/mxmaop.F90",
    "ifs-source/arpifs/fullpos/fpfilter.F90",
    "ifs-source/arpifs/setup/sulfi.F90",
    "ifs-source/arpifs/fullpos/cpfpfilter.F90",
    "ifs-source/arpifs/fullpos/spos.F90",
    "ifs-source/arpifs/setup/sugem2.F90",
)

UPSTREAM_CY49R1_HEADERS: tuple[str, ...] = (
    "ifs-source/algor/interface/mxmaop.h",
    "ifs-source/arpifs/function/fcttrm.func.h",
)

ALL_UPSTREAM_CY49R1_PATHS: tuple[str, ...] = (
    UPSTREAM_CY49R1_MODS + UPSTREAM_CY49R1_SRCS + UPSTREAM_CY49R1_HEADERS
)

_GENERATED_STUB_MODS = """\
MODULE YOMLUN
  USE PARKIND1, ONLY : JPIM
  IMPLICIT NONE
  SAVE
  INTEGER(KIND=JPIM) :: NULOUT = 72
  INTEGER(KIND=JPIM) :: NULNAM = 71
  INTEGER(KIND=JPIM) :: NULDILA = 73
  INTEGER(KIND=JPIM) :: NULCONT = 74
END MODULE YOMLUN

MODULE YOMFPC
  USE PARKIND1, ONLY : JPIM
  IMPLICIT NONE
  SAVE
  LOGICAL :: LALLOFP = .FALSE.
END MODULE YOMFPC

MODULE YOMMP0
  USE PARKIND1, ONLY : JPIM
  IMPLICIT NONE
  SAVE
  INTEGER(KIND=JPIM) :: NPRTRV = 1
  INTEGER(KIND=JPIM) :: NPRTRW = 1
  INTEGER(KIND=JPIM) :: MYSETW = 1
  INTEGER(KIND=JPIM) :: MYSETV = 1
  INTEGER(KIND=JPIM) :: MY_REGION_EW = 1
  LOGICAL :: LOUTPUT = .FALSE.
END MODULE YOMMP0

MODULE TYPE_FPRQDYNS
  USE PARKIND1, ONLY : JPIM
  IMPLICIT NONE
  SAVE
  TYPE TYPE_FPRQDYN
    INTEGER(KIND=JPIM) :: NFPSPD = 0
    INTEGER(KIND=JPIM) :: NFPSPB = 0
    INTEGER(KIND=JPIM) :: NFPOSDYN = 0
    INTEGER(KIND=JPIM), ALLOCATABLE :: NFPTRDYN(:)
    INTEGER(KIND=JPIM), ALLOCATABLE :: ISF(:)
    INTEGER(KIND=JPIM), ALLOCATABLE :: ILEV(:)
    INTEGER(KIND=JPIM), ALLOCATABLE :: ISET(:,:)
    INTEGER(KIND=JPIM), ALLOCATABLE :: ISPD(:,:)
    INTEGER(KIND=JPIM), ALLOCATABLE :: IDOM(:,:)
    INTEGER(KIND=JPIM), ALLOCATABLE :: IDMP(:,:,:)
  END TYPE TYPE_FPRQDYN
END MODULE TYPE_FPRQDYNS

MODULE GEOMETRY_MOD
  USE PARKIND1, ONLY : JPIM, JPRB, JPRD
  IMPLICIT NONE
  SAVE

  TYPE TDIM
    INTEGER(KIND=JPIM) :: NDGENL = 0
    INTEGER(KIND=JPIM) :: NDGLG = 0
    INTEGER(KIND=JPIM) :: NDLON = 0
    INTEGER(KIND=JPIM) :: NGPBLKS = 1
    INTEGER(KIND=JPIM) :: NPROMA = 0
    INTEGER(KIND=JPIM) :: NSMAX = 0
    INTEGER(KIND=JPIM) :: NCMAX = 0
    INTEGER(KIND=JPIM) :: NUMP = 0
    INTEGER(KIND=JPIM) :: NSPEC2 = 0
  END TYPE TDIM

  TYPE TDIMV
    INTEGER(KIND=JPIM) :: NFLEVG = 1
  END TYPE TDIMV

  TYPE TLAP
    INTEGER(KIND=JPIM), ALLOCATABLE :: MYMS(:)
  END TYPE TLAP

  TYPE TCSGLEG
    REAL(KIND=JPRD), ALLOCATABLE :: RMU(:)
    REAL(KIND=JPRB), ALLOCATABLE :: RW(:)
    REAL(KIND=JPRB), ALLOCATABLE :: RSQM2(:)
  END TYPE TCSGLEG

  TYPE TGEM
    INTEGER(KIND=JPIM) :: NGPTOT = 0
    INTEGER(KIND=JPIM) :: NSTTYP = 1
    INTEGER(KIND=JPIM), ALLOCATABLE :: NLOENG(:)
    INTEGER(KIND=JPIM), ALLOCATABLE :: NSTAGP(:)
    REAL(KIND=JPRB) :: RC2M1 = 0.0_JPRB
    REAL(KIND=JPRB) :: RC2P1 = 2.0_JPRB
    REAL(KIND=JPRB) :: RLOCEN = 0.0_JPRB
    REAL(KIND=JPRB) :: RMUCEN = 1.0_JPRB
    REAL(KIND=JPRB) :: RSTRET = 1.0_JPRB
    REAL(KIND=JPRB) :: SLHDP = 0.0_JPRB
  END TYPE TGEM

  TYPE TMP
    INTEGER(KIND=JPIM) :: NPTRFLOFF = 0
    INTEGER(KIND=JPIM), ALLOCATABLE :: MYLATS(:)
    INTEGER(KIND=JPIM), ALLOCATABLE :: NONL(:,:)
    INTEGER(KIND=JPIM), ALLOCATABLE :: NSTA(:,:)
  END TYPE TMP

  TYPE TGSGEOM_NB
    REAL(KIND=JPRB), POINTER :: RCORI(:) => NULL()
    REAL(KIND=JPRB), POINTER :: RCORIC(:) => NULL()
    REAL(KIND=JPRB), POINTER :: GEMU(:) => NULL()
    REAL(KIND=JPRB), POINTER :: GSQM2(:) => NULL()
    REAL(KIND=JPRB), POINTER :: GELAM(:) => NULL()
    REAL(KIND=JPRB), POINTER :: GELAT(:) => NULL()
    REAL(KIND=JPRB), POINTER :: GECLO(:) => NULL()
    REAL(KIND=JPRB), POINTER :: GESLO(:) => NULL()
    REAL(KIND=JPRB), POINTER :: GM(:) => NULL()
    REAL(KIND=JPRB), POINTER :: GMAPPA(:) => NULL()
    REAL(KIND=JPRB), POINTER :: GOMVRL(:) => NULL()
    REAL(KIND=JPRB), POINTER :: GOMVRM(:) => NULL()
    REAL(KIND=JPRB), POINTER :: GNORDL(:) => NULL()
    REAL(KIND=JPRB), POINTER :: GNORDM(:) => NULL()
    REAL(KIND=JPRB), POINTER :: GNORDLCL(:) => NULL()
    REAL(KIND=JPRB), POINTER :: GNORDMCL(:) => NULL()
    REAL(KIND=JPRB), POINTER :: GNORDMCM(:) => NULL()
    REAL(KIND=JPRB), POINTER :: GAW(:) => NULL()
    INTEGER(KIND=JPIM), POINTER :: NGPLAT(:) => NULL()
    INTEGER(KIND=JPIM), POINTER :: NUNIQUEGP(:) => NULL()
    REAL(KIND=JPRB), POINTER :: GEXCO(:) => NULL()
    REAL(KIND=JPRB), POINTER :: GEYCO(:) => NULL()
    REAL(KIND=JPRB), POINTER :: GEZCO(:) => NULL()
  END TYPE TGSGEOM_NB

  TYPE TGSGEOM_B
    REAL(KIND=JPRB), ALLOCATABLE :: RCORI(:,:)
    REAL(KIND=JPRB), ALLOCATABLE :: RCORIC(:,:)
    REAL(KIND=JPRB), ALLOCATABLE :: GEMU(:,:)
    REAL(KIND=JPRB), ALLOCATABLE :: GSQM2(:,:)
    REAL(KIND=JPRB), ALLOCATABLE :: GELAM(:,:)
    REAL(KIND=JPRB), ALLOCATABLE :: GELAT(:,:)
    REAL(KIND=JPRB), ALLOCATABLE :: GECLO(:,:)
    REAL(KIND=JPRB), ALLOCATABLE :: GESLO(:,:)
    REAL(KIND=JPRB), ALLOCATABLE :: GM(:,:)
    REAL(KIND=JPRB), ALLOCATABLE :: GMAPPA(:,:)
    REAL(KIND=JPRB), ALLOCATABLE :: GOMVRL(:,:)
    REAL(KIND=JPRB), ALLOCATABLE :: GOMVRM(:,:)
    REAL(KIND=JPRB), ALLOCATABLE :: GNORDL(:,:)
    REAL(KIND=JPRB), ALLOCATABLE :: GNORDM(:,:)
    REAL(KIND=JPRB), ALLOCATABLE :: GNORDLCL(:,:)
    REAL(KIND=JPRB), ALLOCATABLE :: GNORDMCL(:,:)
    REAL(KIND=JPRB), ALLOCATABLE :: GNORDMCM(:,:)
    REAL(KIND=JPRB), ALLOCATABLE :: GAW(:,:)
    INTEGER(KIND=JPIM), ALLOCATABLE :: NGPLAT(:,:)
    INTEGER(KIND=JPIM), ALLOCATABLE :: NUNIQUEGP(:,:)
    REAL(KIND=JPRB), ALLOCATABLE :: GEXCO(:,:)
    REAL(KIND=JPRB), ALLOCATABLE :: GEYCO(:,:)
    REAL(KIND=JPRB), ALLOCATABLE :: GEZCO(:,:)
  END TYPE TGSGEOM_B

  TYPE TGSGEOM
    REAL(KIND=JPRB), POINTER :: RCORI(:) => NULL()
    REAL(KIND=JPRB), POINTER :: RCORIC(:) => NULL()
    REAL(KIND=JPRB), POINTER :: GEMU(:) => NULL()
    REAL(KIND=JPRB), POINTER :: GSQM2(:) => NULL()
    REAL(KIND=JPRB), POINTER :: GELAM(:) => NULL()
    REAL(KIND=JPRB), POINTER :: GELAT(:) => NULL()
    REAL(KIND=JPRB), POINTER :: GECLO(:) => NULL()
    REAL(KIND=JPRB), POINTER :: GESLO(:) => NULL()
    REAL(KIND=JPRB), POINTER :: GM(:) => NULL()
    REAL(KIND=JPRB), POINTER :: GMAPPA(:) => NULL()
    REAL(KIND=JPRB), POINTER :: GOMVRL(:) => NULL()
    REAL(KIND=JPRB), POINTER :: GOMVRM(:) => NULL()
    REAL(KIND=JPRB), POINTER :: GNORDL(:) => NULL()
    REAL(KIND=JPRB), POINTER :: GNORDM(:) => NULL()
    REAL(KIND=JPRB), POINTER :: GNORDLCL(:) => NULL()
    REAL(KIND=JPRB), POINTER :: GNORDMCL(:) => NULL()
    REAL(KIND=JPRB), POINTER :: GNORDMCM(:) => NULL()
    REAL(KIND=JPRB), POINTER :: GAW(:) => NULL()
    INTEGER(KIND=JPIM), POINTER :: NGPLAT(:) => NULL()
    INTEGER(KIND=JPIM), POINTER :: NUNIQUEGP(:) => NULL()
    REAL(KIND=JPRB), POINTER :: GEXCO(:) => NULL()
    REAL(KIND=JPRB), POINTER :: GEYCO(:) => NULL()
    REAL(KIND=JPRB), POINTER :: GEZCO(:) => NULL()
  END TYPE TGSGEOM

  TYPE TCSGEOM_NB
    REAL(KIND=JPRB), POINTER :: RCOLON(:) => NULL()
    REAL(KIND=JPRB), POINTER :: RSILON(:) => NULL()
    REAL(KIND=JPRB), POINTER :: RINDX(:) => NULL()
    REAL(KIND=JPRB), POINTER :: RINDY(:) => NULL()
    REAL(KIND=JPRB), POINTER :: RATATH(:) => NULL()
    REAL(KIND=JPRB), POINTER :: RATATX(:) => NULL()
  END TYPE TCSGEOM_NB

  TYPE TCSGEOM_B
    REAL(KIND=JPRB), ALLOCATABLE :: RCOLON(:,:)
    REAL(KIND=JPRB), ALLOCATABLE :: RSILON(:,:)
    REAL(KIND=JPRB), ALLOCATABLE :: RINDX(:,:)
    REAL(KIND=JPRB), ALLOCATABLE :: RINDY(:,:)
    REAL(KIND=JPRB), ALLOCATABLE :: RATATH(:,:)
    REAL(KIND=JPRB), ALLOCATABLE :: RATATX(:,:)
  END TYPE TCSGEOM_B

  TYPE TCSGEOM
    REAL(KIND=JPRB), POINTER :: RCOLON(:) => NULL()
    REAL(KIND=JPRB), POINTER :: RSILON(:) => NULL()
    REAL(KIND=JPRB), POINTER :: RINDX(:) => NULL()
    REAL(KIND=JPRB), POINTER :: RINDY(:) => NULL()
    REAL(KIND=JPRB), POINTER :: RATATH(:) => NULL()
    REAL(KIND=JPRB), POINTER :: RATATX(:) => NULL()
  END TYPE TCSGEOM

  TYPE TDUMMY
    INTEGER(KIND=JPIM) :: IDUMMY = 0
  END TYPE TDUMMY

  TYPE GEOMETRY
    TYPE(TDIM) :: YRDIM
    TYPE(TDIMV) :: YRDIMV
    TYPE(TLAP) :: YRLAP
    TYPE(TCSGLEG) :: YRCSGLEG
    TYPE(TGEM) :: YRGEM
    TYPE(TMP) :: YRMP
    TYPE(TDUMMY) :: YRVAB
    TYPE(TDUMMY) :: YRVETA
    TYPE(TDUMMY) :: YRVFE
    TYPE(TDUMMY) :: YRSTA
    TYPE(TDUMMY) :: YSPGEOM
    TYPE(TGSGEOM_NB) :: YRGSGEOM_NB
    TYPE(TGSGEOM_B) :: YRGSGEOM_B
    TYPE(TGSGEOM), ALLOCATABLE :: YRGSGEOM(:)
    TYPE(TCSGEOM_NB) :: YRCSGEOM_NB
    TYPE(TCSGEOM_B) :: YRCSGEOM_B
    TYPE(TCSGEOM), ALLOCATABLE :: YRCSGEOM(:)
  END TYPE GEOMETRY
END MODULE GEOMETRY_MOD
"""

_GENERATED_INTFBS: dict[str, str] = {
    "posnam.intfb.h": """\
INTERFACE
SUBROUTINE POSNAM(KULNAM,CDNAML)
USE PARKIND1 , ONLY : JPIM
INTEGER(KIND=JPIM),INTENT(IN) :: KULNAM
CHARACTER(LEN=*),INTENT(IN) :: CDNAML
END SUBROUTINE POSNAM
END INTERFACE
""",
    "fpfilter.intfb.h": """\
INTERFACE
SUBROUTINE FPFILTER(KFPCMAX,KFPDOM,LDFPFIL,KFMAX,PSEL,PBED,PLTF,LDBED,PFPFIL)
USE PARKIND1 , ONLY : JPIM, JPRB
INTEGER(KIND=JPIM),INTENT(IN) :: KFPCMAX, KFPDOM
LOGICAL,INTENT(IN) :: LDFPFIL(KFPDOM), LDBED
INTEGER(KIND=JPIM),INTENT(IN) :: KFMAX(KFPDOM)
REAL(KIND=JPRB),INTENT(IN) :: PSEL(KFPDOM), PBED, PLTF
REAL(KIND=JPRB),ALLOCATABLE,INTENT(OUT) :: PFPFIL(:,:)
END SUBROUTINE FPFILTER
END INTERFACE
""",
    "sulfi.intfb.h": """\
INTERFACE
SUBROUTINE SULFI(KULOUT,KNMAX,KNCMAX,PSTRET,KFACTD)
USE PARKIND1 , ONLY : JPIM, JPRB
INTEGER(KIND=JPIM),INTENT(IN) :: KULOUT, KNMAX, KNCMAX
REAL(KIND=JPRB),INTENT(IN) :: PSTRET
INTEGER(KIND=JPIM),INTENT(OUT) :: KFACTD
END SUBROUTINE SULFI
END INTERFACE
""",
    "set2pe.intfb.h": """\
INTERFACE
SUBROUTINE SET2PE(KPE,KPRGPNS,KPRGPEW,KPRTRW,KPRTRV)
USE PARKIND1 , ONLY : JPIM
INTEGER(KIND=JPIM),INTENT(OUT) :: KPE
INTEGER(KIND=JPIM),INTENT(IN) :: KPRGPNS, KPRGPEW, KPRTRW, KPRTRV
END SUBROUTINE SET2PE
END INTERFACE
""",
    "updtrans.intfb.h": """\
INTERFACE
SUBROUTINE UPDTRANS(KRESOL,LDETRANS)
USE PARKIND1 , ONLY : JPIM
INTEGER(KIND=JPIM),INTENT(IN) :: KRESOL
LOGICAL,INTENT(OUT) :: LDETRANS
END SUBROUTINE UPDTRANS
END INTERFACE
""",
    "etrans_inq.h": """\
INTERFACE
SUBROUTINE ETRANS_INQ(KRESOL,KNVALUE)
USE PARKIND1 , ONLY : JPIM
INTEGER(KIND=JPIM),INTENT(IN),OPTIONAL :: KRESOL
INTEGER(KIND=JPIM),INTENT(OUT),OPTIONAL :: KNVALUE(:)
END SUBROUTINE ETRANS_INQ
END INTERFACE
""",
    "cpfpfilter.intfb.h": """\
INTERFACE
SUBROUTINE CPFPFILTER(YDGEOMETRY,CDDILA,CDCONT,KFPDOM,KFPCMAX,PSEL,KFMAX,PBED,PLTF,LDBED,KCMAX,PSTRET,PMAXDEV,LDFPFIL,PFPFIL,PFPMAT)
USE PARKIND1 , ONLY : JPIM, JPRB
USE GEOMETRY_MOD , ONLY : GEOMETRY
TYPE(GEOMETRY),INTENT(IN) :: YDGEOMETRY
CHARACTER(LEN=*),INTENT(IN) :: CDDILA, CDCONT
INTEGER(KIND=JPIM),INTENT(IN) :: KFPDOM, KFPCMAX
REAL(KIND=JPRB),INTENT(IN) :: PSEL(KFPDOM), PBED, PLTF, PSTRET, PMAXDEV
INTEGER(KIND=JPIM),INTENT(IN) :: KFMAX(KFPDOM)
LOGICAL,INTENT(IN) :: LDBED, LDFPFIL(KFPDOM)
INTEGER(KIND=JPIM),INTENT(OUT) :: KCMAX(KFPDOM)
REAL(KIND=JPRB),ALLOCATABLE,INTENT(OUT) :: PFPFIL(:,:), PFPMAT(:,:)
END SUBROUTINE CPFPFILTER
END INTERFACE
""",
    "spos.intfb.h": """\
INTERFACE
SUBROUTINE SPOS(YDQTYPE,YDFPFILTERS,KRESOL,KSPEC2,PSPBFP,LDACTIVE)
USE PARKIND1 , ONLY : JPIM, JPRB
USE YOMFPFILTERS , ONLY : TFPFILTERS
USE TYPE_FPRQDYNS , ONLY : TYPE_FPRQDYN
TYPE(TYPE_FPRQDYN),INTENT(IN) :: YDQTYPE
TYPE(TFPFILTERS),INTENT(IN) :: YDFPFILTERS
INTEGER(KIND=JPIM),INTENT(IN) :: KRESOL, KSPEC2
REAL(KIND=JPRB),INTENT(INOUT) :: PSPBFP(YDQTYPE%NFPSPB,KSPEC2)
LOGICAL,INTENT(OUT) :: LDACTIVE
END SUBROUTINE SPOS
END INTERFACE
""",
    "sugem2.intfb.h": """\
INTERFACE
SUBROUTINE SUGEM2(YDGEOMETRY)
USE GEOMETRY_MOD , ONLY : GEOMETRY
TYPE(GEOMETRY),INTENT(INOUT) :: YDGEOMETRY
END SUBROUTINE SUGEM2
END INTERFACE
""",
}


def _fetch_upstream_cy49r1(dest_root: pathlib.Path) -> None:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    for rel in ALL_UPSTREAM_CY49R1_PATHS:
        target = dest_root / rel
        if target.exists():
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        url = f"{RAW_BASE_URL}/{rel}"
        with opener.open(url, timeout=30) as resp:
            target.write_bytes(resp.read())


def _resolve_cy49r1_source(
    rel: str,
    *,
    openifs_root: pathlib.Path | None,
    fallback_arpifs: pathlib.Path | None,
) -> pathlib.Path:
    if openifs_root is not None:
        cand = openifs_root / rel
        if cand.exists():
            return cand
        stripped = rel.removeprefix("ifs-source/")
        cand2 = openifs_root / stripped
        if cand2.exists():
            return cand2
    if fallback_arpifs is not None and rel.startswith("ifs-source/arpifs/"):
        sub = rel.removeprefix("ifs-source/arpifs/")
        cand3 = fallback_arpifs / sub
        if cand3.exists():
            return cand3
    raise FileNotFoundError(
        f"Missing OpenIFS CY49R1 source {rel}; supply --openifs-root or --fetch-upstream"
    )


def _compiler_summary(fc: str) -> str:
    res = subprocess.run([fc, "--version"], capture_output=True, text=True, check=False)
    first_line = (res.stdout or res.stderr or "gfortran").splitlines()[0].strip()
    m = re.search(r"(\d+\.\d+\.\d+)", first_line)
    ver = m.group(1) if m else first_line
    return f"{pathlib.Path(fc).name} {ver} -O2 -fPIC -ffree-line-length-none"


def _compile_cy49r1_shared(
    *,
    ec_build_dir: pathlib.Path,
    ec_so_path: pathlib.Path,
    ectrans_contrib: pathlib.Path,
    openifs_root: pathlib.Path | None,
    fallback_arpifs: pathlib.Path | None,
    build_dir: pathlib.Path,
    fc: str,
    lapack_libs: list[str],
) -> pathlib.Path:
    mod_dir = build_dir / "mod"
    obj_dir = build_dir / "obj"
    inc_dir = build_dir / "include"
    mod_dir.mkdir(parents=True, exist_ok=True)
    obj_dir.mkdir(parents=True, exist_ok=True)
    inc_dir.mkdir(parents=True, exist_ok=True)

    for fname, content in _GENERATED_INTFBS.items():
        (inc_dir / fname).write_text(content, encoding="utf-8")

    for hdr_rel in UPSTREAM_CY49R1_HEADERS:
        hdr_src = _resolve_cy49r1_source(
            hdr_rel,
            openifs_root=openifs_root,
            fallback_arpifs=fallback_arpifs,
        )
        shutil.copy2(hdr_src, inc_dir / hdr_src.name)

    ec_mod = ec_build_dir / "mod"
    ec_inc = ec_build_dir / "include"
    fiat_inc = ectrans_contrib / "fiat" / "src" / "fiat" / "include" / "fiat"
    trans_inc = ectrans_contrib / "ectrans" / "src" / "trans" / "include" / "ectrans"
    inc_dirs = [inc_dir, ec_inc, fiat_inc, trans_inc, mod_dir, ec_mod]

    stub_mods_src = build_dir / "cy49r1_stub_mods.F90"
    stub_mods_src.write_text(_GENERATED_STUB_MODS, encoding="utf-8")

    ordered_srcs: list[pathlib.Path] = [stub_mods_src]
    for rel in UPSTREAM_CY49R1_MODS:
        ordered_srcs.append(
            _resolve_cy49r1_source(
                rel, openifs_root=openifs_root, fallback_arpifs=fallback_arpifs
            )
        )
    for rel in UPSTREAM_CY49R1_SRCS:
        ordered_srcs.append(
            _resolve_cy49r1_source(
                rel, openifs_root=openifs_root, fallback_arpifs=fallback_arpifs
            )
        )
    ordered_srcs.append(SHIM_PATH)

    objs: list[str] = []
    for idx, src in enumerate(ordered_srcs):
        obj = obj_dir / f"cy49r1_{idx:02d}_{src.stem}.o"
        cmd = [
            fc,
            "-O2",
            "-fPIC",
            "-ffree-line-length-none",
            f"-J{mod_dir}",
            *(f"-I{d}" for d in inc_dirs),
            "-c",
            str(src),
            "-o",
            str(obj),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            raise RuntimeError(
                f"CY49R1 compile failed for {src.name}:\n{proc.stderr}\n{proc.stdout}"
            )
        objs.append(str(obj))

    so_path = build_dir / "libopenifs_cy49r1_stretched_spectral.so"
    link_cmd = [
        fc,
        "-shared",
        "-o",
        str(so_path),
        *objs,
        str(ec_so_path),
        "-Wl,-rpath,$ORIGIN/../build_ec",
        f"-Wl,-rpath,{ec_so_path.parent}",
        *lapack_libs,
        "-lm",
    ]
    proc = subprocess.run(link_cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"CY49R1 link failed:\n{proc.stderr}")
    return so_path


def _bind_cy49r1(so_path: pathlib.Path) -> ctypes.CDLL:
    lib = ctypes.CDLL(str(so_path))
    c_int = ctypes.c_int
    c_double = ctypes.c_double
    c_int_p = ctypes.POINTER(c_int)
    c_dbl_p = ctypes.POINTER(c_double)

    lib.cy49r1_stretched_filter_spos_c.argtypes = [
        c_int,
        c_int,
        c_int_p,
        c_int,
        c_int,
        c_int,
        c_int,
        c_double,
        c_double,
        c_double,
        c_double,
        c_double,
        c_dbl_p,
        c_dbl_p,
        c_dbl_p,
        c_int_p,
        c_dbl_p,
        c_dbl_p,
        c_int_p,
        c_dbl_p,
    ]
    lib.cy49r1_stretched_filter_spos_c.restype = None

    lib.cy49r1_sugem2_nsttyp2_c.argtypes = [
        c_int,
        c_int,
        c_int,
        c_int_p,
        c_double,
        c_double,
        c_double,
        c_dbl_p,
        c_dbl_p,
        c_dbl_p,
        c_dbl_p,
        c_dbl_p,
        c_dbl_p,
    ]
    lib.cy49r1_sugem2_nsttyp2_c.restype = None
    return lib


def _fortran_col_blocks_to_row_major(pfpmat_flat: np.ndarray, nsmax: int) -> np.ndarray:
    """Convert Fortran column-major per-wavenumber ``PFPMAT`` blocks to FullPos row-major."""
    out = np.empty_like(pfpmat_flat)
    off = 0
    for m in range(nsmax + 1):
        n_deg = nsmax + 1 - m
        cnt = n_deg * n_deg
        blk_f = pfpmat_flat[off : off + cnt].reshape((n_deg, n_deg), order="F")
        out[off : off + cnt] = np.ascontiguousarray(blk_f).ravel()
        off += cnt
    return out


def _stretched_resolve_icmax(nsmax: int, rstret: float) -> int:
    rho = (rstret + 1.0) / (rstret - 1.0)
    margin = min(512, max(8, int(math.ceil(14.0 * math.log(10.0) / math.log(rho)))))
    min_icmax = int(math.ceil(float(nsmax) * rstret))
    return min_icmax + margin


def _build_stretched_filter_cases(
    ec_lib: ctypes.CDLL, cy_lib: ctypes.CDLL
) -> dict[str, Any]:
    grid_name = "F8"
    nlat, nlon, nsmax = 16, 32, 7
    nloen = np.full(nlat, nlon, dtype=np.int32)
    ctx = EctransContext(ec_lib, nloen, nsmax)
    try:
        mu_s2n, _ = np.polynomial.legendre.leggauss(nlat)
        lat_r = np.arcsin(mu_s2n[::-1])[:, None]
        lon_r = (np.arange(nlon, dtype=np.float64) * (2.0 * math.pi / nlon))[None, :]
        gp_base = (
            280.0
            + 6.5 * np.sin(lat_r)
            + 4.0 * np.cos(lat_r) ** 2 * np.cos(2.0 * lon_r - 0.35)
            + 2.8 * (np.cos(lat_r) ** 3 * np.sin(lat_r)) * np.sin(3.0 * lon_r + 0.6)
            + 1.6 * (np.cos(lat_r) ** 5) * np.cos(5.0 * lon_r - 0.9)
            + 0.9 * np.sin(7.0 * lat_r) * np.sin(lon_r + 0.2)
        )
        gp_in = np.ascontiguousarray(gp_base[None, :, :], dtype=np.float64)
        spec_in = ctx.dir_scalar(gp_in.reshape(1, -1))
        # Ensure grid input matches exact T7 bandlimit (`INV_TRANS(DIR_TRANS(gp))`).
        gp_in_exact = ctx.inv_scalar(spec_in).reshape(1, nlat, nlon)
    finally:
        ctx.close()

    specs: list[dict[str, Any]] = [
        {
            "key": "gaussian_c24",
            "rstret": 2.4,
            "filter_kind": "gaussian",
            "cutoff": 5,
            "selectivity": 1.0,
            "low_pass_exponent": 1.0,
            "gaussian_exponent": 1.0,
            "ldbed": 0,
        },
        {
            "key": "lowpass_c24",
            "rstret": 2.4,
            "filter_kind": "low_pass",
            "cutoff": 5,
            "selectivity": 1.2,
            "low_pass_exponent": 1.0,
            "gaussian_exponent": 1.0,
            "ldbed": 1,
        },
        {
            "key": "gaussian_c35",
            "rstret": 3.5,
            "filter_kind": "gaussian",
            "cutoff": 5,
            "selectivity": 1.0,
            "low_pass_exponent": 1.0,
            "gaussian_exponent": 2.0,
            "ldbed": 0,
        },
        {
            "key": "lowpass_c35",
            "rstret": 3.5,
            "filter_kind": "low_pass",
            "cutoff": 5,
            "selectivity": 1.1,
            "low_pass_exponent": 1.5,
            "gaussian_exponent": 1.0,
            "ldbed": 1,
        },
    ]

    cases: dict[str, Any] = {
        "grid": grid_name,
        "nsmax": nsmax,
        "nlat": nlat,
        "nlon": nlon,
        "input_gp": gp_in_exact.tolist(),
        "input_spec": spec_in.tolist(),
        "runs": {},
    }

    for cfg in specs:
        rstret = float(cfg["rstret"])
        kfpcmax = _stretched_resolve_icmax(nsmax, rstret)
        if kfpcmax % 2 == 0:
            kfpcmax += 1
        gp_out = np.zeros((1, nlat * nlon), dtype=np.float64)
        spec_out = np.zeros_like(spec_in)
        icmax_c = ctypes.c_int(0)
        prof_buf = np.zeros(kfpcmax + 16, dtype=np.float64)
        mat_len = ((nsmax + 1) * (nsmax + 2) * (2 * nsmax + 3)) // 6
        pfpmat_f = np.zeros(mat_len + 16, dtype=np.float64)
        pfpmat_len_c = ctypes.c_int(0)
        zmax_c = ctypes.c_double(0.0)

        cy_lib.cy49r1_stretched_filter_spos_c(
            nsmax,
            nlat,
            nloen.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
            1,
            kfpcmax,
            int(cfg["cutoff"]),
            int(cfg["ldbed"]),
            float(cfg["selectivity"]),
            float(cfg["low_pass_exponent"]),
            float(cfg["gaussian_exponent"]),
            rstret,
            1.0e-8,
            spec_in.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            gp_out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            spec_out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            ctypes.byref(icmax_c),
            prof_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            pfpmat_f.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            ctypes.byref(pfpmat_len_c),
            ctypes.byref(zmax_c),
        )
        icmax = int(icmax_c.value)
        pfpmat_len = int(pfpmat_len_c.value)
        assert pfpmat_len == mat_len
        packed_row = _fortran_col_blocks_to_row_major(pfpmat_f[:pfpmat_len], nsmax)
        cases["runs"][cfg["key"]] = {
            "rstret": rstret,
            "filter_kind": cfg["filter_kind"],
            "cutoff": int(cfg["cutoff"]),
            "selectivity": float(cfg["selectivity"]),
            "low_pass_exponent": float(cfg["low_pass_exponent"]),
            "gaussian_exponent": float(cfg["gaussian_exponent"]),
            "kfpcmax": int(kfpcmax),
            "icmax": icmax,
            "dilat_deviation": float(zmax_c.value),
            "profile": prof_buf[: icmax + 1].tolist(),
            "packed_blocks": packed_row.tolist(),
            "spos_spec": spec_out.tolist(),
            "spos_gp": gp_out.reshape(1, nlat, nlon).tolist(),
        }
    return cases


def _analytic_sh_field(lon_deg: np.ndarray, lat_deg: np.ndarray) -> np.ndarray:
    lo, la = np.deg2rad(lon_deg), np.deg2rad(lat_deg)
    mu = np.sin(la)
    c = np.cos(la)
    return (
        285.0
        + 4.5 * mu
        + 3.0 * c * np.cos(lo - 0.4)
        + 2.2 * c * mu * np.sin(lo + 0.7)
        + 1.4 * (c * c) * np.cos(2.0 * lo - 0.25)
    )


def _analytic_sh_winds_vordiv(
    lon_deg: np.ndarray, lat_deg: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Low-degree geographic streamfunction/potential wind + exact analytic vor/div."""
    lo, la = np.deg2rad(lon_deg), np.deg2rad(lat_deg)
    mu = np.sin(la)
    c = np.cos(la)
    a = 6371229.0
    # psi = a * (U0 * mu + U1 * c * cos(lo) + U2 * c * mu * sin(lo - 0.3))
    # chi = a * (D1 * mu + D2 * c * sin(lo + 0.5))
    u0, u1, u2 = 12.0, 5.0, 4.0
    d1, d2 = 2.5, 3.0
    dpsi_dlam = a * (-u1 * c * np.sin(lo) + u2 * c * mu * np.cos(lo - 0.3))
    dpsi_dlat = a * (
        u0 * c - u1 * mu * np.cos(lo) + u2 * (c * c - mu * mu) * np.sin(lo - 0.3)
    )
    dchi_dlam = a * (d2 * c * np.cos(lo + 0.5))
    dchi_dlat = a * (d1 * c - d2 * mu * np.sin(lo + 0.5))
    u_geo = (-dpsi_dlat + np.where(c > 1e-12, dchi_dlam / c, 0.0)) / a
    v_geo = (dchi_dlat + np.where(c > 1e-12, dpsi_dlam / c, 0.0)) / a
    # Spherical harmonic eigenvalues: -n(n+1)/a^2 -> lap(psi)/a? Here psi/a is deg 1..2
    vor = (
        2.0 * u0 * mu + 2.0 * u1 * c * np.cos(lo) + 6.0 * u2 * c * mu * np.sin(lo - 0.3)
    ) / a
    div = (-2.0 * d1 * mu - 2.0 * d2 * c * np.sin(lo + 0.5)) / a
    return u_geo, v_geo, vor, div


def _build_tilted_schmidt_cases(
    ec_lib: ctypes.CDLL, cy_lib: ctypes.CDLL
) -> dict[str, Any]:
    grid_name = "F8"
    nlat, nlon, nsmax = 16, 32, 7
    nloen = np.full(nlat, nlon, dtype=np.int32)
    ngptot = nlat * nlon

    configs: list[dict[str, Any]] = [
        {"key": "nh_c24", "rstret": 2.4, "lon_p": 23.5, "lat_p": 40.0},
        {"key": "sh_c35", "rstret": 3.5, "lon_p": 215.0, "lat_p": -38.0},
    ]

    ctx_f8 = EctransContext(ec_lib, nloen, nsmax)

    try:
        mu_f8, _ = np.polynomial.legendre.leggauss(nlat)
        lat_std_f8 = np.broadcast_to(
            np.degrees(np.arcsin(mu_f8[::-1]))[:, None], (nlat, nlon)
        )
        lon_std_f8 = np.broadcast_to(
            (np.arange(nlon, dtype=np.float64) * (360.0 / nlon))[None, :], (nlat, nlon)
        )

        f_std_f8 = _analytic_sh_field(lon_std_f8, lat_std_f8)
        u_std_f8, v_std_f8, _, _ = _analytic_sh_winds_vordiv(lon_std_f8, lat_std_f8)
        gp_comp = (
            275.0
            + 3.5 * np.sin(np.deg2rad(lat_std_f8))
            + 2.1
            * np.cos(np.deg2rad(lat_std_f8))
            * np.cos(np.deg2rad(lon_std_f8) - 0.5)
            + 1.3
            * np.cos(np.deg2rad(lat_std_f8)) ** 2
            * np.sin(2.0 * np.deg2rad(lon_std_f8))
        )[None, :, :]
        ec_fit_p0 = ctx_f8.dir_scalar(gp_comp.reshape(1, -1))

        # Pure T7 SO(3) Wigner-D reference via compiled ecTrans on F8
        rng = np.random.default_rng(601)
        spec_so3_src = np.zeros((1, ctx_f8.nspec2), dtype=np.float64)
        pos = 0
        for m in range(nsmax + 1):
            for n in range(m, nsmax + 1):
                scale = 1.0 / (1.0 + 0.5 * n * n)
                spec_so3_src[0, pos] = scale * rng.normal()
                if m > 0:
                    spec_so3_src[0, pos + 1] = scale * rng.normal()
                pos += 2
        gp_so3_std = ctx_f8.inv_scalar(spec_so3_src).reshape(1, nlat, nlon)

        out_cases: dict[str, Any] = {
            "grid": grid_name,
            "nsmax": nsmax,
            "nlat": nlat,
            "nlon": nlon,
            "std_scalar_gp": f_std_f8[None, :, :].tolist(),
            "std_u_geo": u_std_f8[None, :, :].tolist(),
            "std_v_geo": v_std_f8[None, :, :].tolist(),
            "comp_scalar_gp": gp_comp.tolist(),
            "ec_fit_p0": ec_fit_p0.tolist(),
            "so3_src_gp": gp_so3_std.tolist(),
            "so3_src_spec": spec_so3_src.tolist(),
            "configs": {},
        }

        from scipy.special import (
            lpmv,  # only used inside driver to sample exact SH on rotated coords
        )

        def _eval_sh_grid(
            spec: np.ndarray, lon_deg: np.ndarray, lat_deg: np.ndarray
        ) -> np.ndarray:
            mu = np.sin(np.deg2rad(lat_deg))
            lam = np.deg2rad(lon_deg)
            total = np.zeros_like(mu, dtype=np.float64)
            p = 0
            for m in range(nsmax + 1):
                cosm = np.cos(m * lam)
                sinm = np.sin(m * lam)
                for n in range(m, nsmax + 1):
                    norm = math.sqrt(
                        (2 * n + 1) * math.factorial(n - m) / math.factorial(n + m)
                    )
                    pnm = norm * ((-1.0) ** m) * lpmv(m, n, mu)
                    ar = spec[0, p]
                    ai = spec[0, p + 1]
                    if m == 0:
                        total += ar * pnm
                    else:
                        total += 2.0 * (ar * cosm - ai * sinm) * pnm
                    p += 2
            return total

        for cfg in configs:
            rstret = float(cfg["rstret"])
            lon_p_deg = float(cfg["lon_p"])
            lat_p_deg = float(cfg["lat_p"])

            gelam = np.zeros(ngptot, dtype=np.float64)
            gelat = np.zeros(ngptot, dtype=np.float64)
            gm = np.zeros(ngptot, dtype=np.float64)
            gnordm = np.zeros(ngptot, dtype=np.float64)
            gnordl = np.zeros(ngptot, dtype=np.float64)
            gaw = np.zeros(ngptot, dtype=np.float64)

            cy_lib.cy49r1_sugem2_nsttyp2_c(
                nsmax,
                nlat,
                nlon,
                nloen.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                rstret,
                math.radians(lon_p_deg),
                math.sin(math.radians(lat_p_deg)),
                gelam.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                gelat.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                gm.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                gnordm.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                gnordl.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                gaw.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            )

            shift = nlon // 2
            if abs(lat_p_deg - 90.0) <= 1e-12 and abs(lon_p_deg) <= 1e-12:
                shift_eff = 0
            else:
                shift_eff = shift
            lon_geo_sugem = np.roll(
                np.degrees(gelam).reshape(nlat, nlon) % 360.0, shift_eff, axis=1
            )
            lat_geo_sugem = np.roll(
                np.degrees(gelat).reshape(nlat, nlon), shift_eff, axis=1
            )
            map_factor = np.roll(gm.reshape(nlat, nlon), shift_eff, axis=1)
            cos_alpha = np.roll(gnordm.reshape(nlat, nlon), shift_eff, axis=1)
            sin_alpha = np.roll(gnordl.reshape(nlat, nlon), shift_eff, axis=1)

            ec_fit_p1 = ctx_f8.dir_scalar(
                (gp_comp / map_factor[None, :, :]).reshape(1, -1)
            )

            u_geo_t, v_geo_t, _, _ = _analytic_sh_winds_vordiv(
                lon_geo_sugem, lat_geo_sugem
            )
            u_comp_scaled = (u_geo_t * cos_alpha + v_geo_t * sin_alpha) / map_factor
            v_comp_scaled = (-u_geo_t * sin_alpha + v_geo_t * cos_alpha) / map_factor
            vor_red_sp, div_red_sp = ctx_f8.dir_vordiv(
                u_comp_scaled[None, :, :], v_comp_scaled[None, :, :]
            )

            # Tier 1 target (rstret=cfg.rstret, untilted pole lat_p=90) exact grid evaluation
            gelam_t1 = np.zeros(ngptot, dtype=np.float64)
            gelat_t1 = np.zeros(ngptot, dtype=np.float64)
            gm_t1 = np.zeros(ngptot, dtype=np.float64)
            gnordm_t1 = np.zeros(ngptot, dtype=np.float64)
            gnordl_t1 = np.zeros(ngptot, dtype=np.float64)
            gaw_t1 = np.zeros(ngptot, dtype=np.float64)
            cy_lib.cy49r1_sugem2_nsttyp2_c(
                nsmax,
                nlat,
                nlon,
                nloen.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                rstret,
                0.0,
                1.0,
                gelam_t1.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                gelat_t1.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                gm_t1.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                gnordm_t1.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                gnordl_t1.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                gaw_t1.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            )
            lon_t1 = np.degrees(gelam_t1).reshape(nlat, nlon) % 360.0
            lat_t1 = np.degrees(gelat_t1).reshape(nlat, nlon)
            tier1_exact = _analytic_sh_field(lon_t1, lat_t1)[None, :, :]

            # Tier 2 (pure rotation, rstret=1.0) SO(3) Wigner-D via SUGEM2 NSTTYP=2 + ecTrans DIR_TRANS
            gelam_t2 = np.zeros(ngptot, dtype=np.float64)
            gelat_t2 = np.zeros(ngptot, dtype=np.float64)
            gm_t2 = np.zeros(ngptot, dtype=np.float64)
            gnordm_t2 = np.zeros(ngptot, dtype=np.float64)
            gnordl_t2 = np.zeros(ngptot, dtype=np.float64)
            gaw_t2 = np.zeros(ngptot, dtype=np.float64)
            cy_lib.cy49r1_sugem2_nsttyp2_c(
                nsmax,
                nlat,
                nlon,
                nloen.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                1.0,
                math.radians(lon_p_deg),
                math.sin(math.radians(lat_p_deg)),
                gelam_t2.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                gelat_t2.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                gm_t2.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                gnordm_t2.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                gnordl_t2.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                gaw_t2.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            )
            lon_t2 = np.roll(
                np.degrees(gelam_t2).reshape(nlat, nlon) % 360.0, shift, axis=1
            )
            lat_t2 = np.roll(np.degrees(gelat_t2).reshape(nlat, nlon), shift, axis=1)
            so3_rot_gp = _eval_sh_grid(spec_so3_src, lon_t2, lat_t2)[None, :, :]
            so3_rot_spec = ctx_f8.dir_scalar(so3_rot_gp.reshape(1, -1))

            # Tier 3 (std -> tilted+stretched) exact target scalar values
            tier3_scalar_exact = _analytic_sh_field(lon_geo_sugem, lat_geo_sugem)[
                None, :, :
            ]

            out_cases["configs"][cfg["key"]] = {
                "rstret": rstret,
                "lon_p": lon_p_deg,
                "lat_p": lat_p_deg,
                "sugem2_lon_geo": lon_geo_sugem.tolist(),
                "sugem2_lat_geo": lat_geo_sugem.tolist(),
                "sugem2_map_factor": map_factor.tolist(),
                "sugem2_cos_alpha": cos_alpha.tolist(),
                "sugem2_sin_alpha": sin_alpha.tolist(),
                "ec_fit_p1": ec_fit_p1.tolist(),
                "u_geo_target": u_geo_t[None, :, :].tolist(),
                "v_geo_target": v_geo_t[None, :, :].tolist(),
                "ec_vor_reduced_spec": vor_red_sp.tolist(),
                "ec_div_reduced_spec": div_red_sp.tolist(),
                "tier1_scalar_exact": tier1_exact.tolist(),
                "tier2_so3_rot_spec": so3_rot_spec.tolist(),
                "tier3_scalar_exact": tier3_scalar_exact.tolist(),
            }
        return out_cases
    finally:
        ctx_f8.close()


def generate_fixture(
    *,
    openifs_root: pathlib.Path | None,
    ectrans_contrib: pathlib.Path,
    fallback_arpifs: pathlib.Path | None,
    fetch_upstream: bool,
    out_dir: pathlib.Path,
    fc: str,
    cc: str,
    cxx: str,
    lapack_libs: list[str],
    ec_build_dir: pathlib.Path | None = None,
) -> pathlib.Path:
    with tempfile.TemporaryDirectory(prefix="fullpos_cy49r1_stret_") as tmp:
        tmp_path = pathlib.Path(tmp)
        resolved_openifs = openifs_root
        if fetch_upstream:
            fetch_dir = tmp_path / "openifs_src"
            _fetch_upstream_cy49r1(fetch_dir)
            resolved_openifs = fetch_dir

        ec_build = ec_build_dir if ec_build_dir is not None else (tmp_path / "build_ec")
        ec_so_existing = ec_build / "libectrans_oracle.so"
        if ec_build_dir is not None and ec_so_existing.exists():
            ec_so = ec_so_existing
            ec_ver = (
                (ectrans_contrib / "ectrans" / "VERSION")
                .read_text(encoding="utf-8")
                .strip()
            )
            fiat_ver = (
                (ectrans_contrib / "fiat" / "VERSION")
                .read_text(encoding="utf-8")
                .strip()
            )
        else:
            ec_so, ec_ver, fiat_ver = _compile_ectrans_shared(
                ectrans_contrib,
                ec_build,
                fc=fc,
                cc=cc,
                cxx=cxx,
                lapack_libs=lapack_libs,
            )
        cy_build = tmp_path / "build_cy"
        cy_so = _compile_cy49r1_shared(
            ec_build_dir=ec_build,
            ec_so_path=ec_so,
            ectrans_contrib=ectrans_contrib,
            openifs_root=resolved_openifs,
            fallback_arpifs=fallback_arpifs,
            build_dir=cy_build,
            fc=fc,
            lapack_libs=lapack_libs,
        )
        ec_lib = _bind_ectrans(ec_so)
        cy_lib = _bind_cy49r1(cy_so)

        stretched_filters = _build_stretched_filter_cases(ec_lib, cy_lib)
        tilted_schmidt = _build_tilted_schmidt_cases(ec_lib, cy_lib)
        ec_lib.trans_finalize()

        provenance_base = {
            "schema_version": GOLDEN_SCHEMA_VERSION,
            "upstream_repo": (
                f"{OPENIFS_REPO} (OpenIFS {OPENIFS_VERSION} + ecTrans {ec_ver} + fiat {fiat_ver})"
            ),
            "upstream_version": OPENIFS_VERSION,
            "upstream_commit_sha": f"{OPENIFS_COMMIT}+{ECTRANS_COMMIT}",
            "compiler_or_env": _compiler_summary(fc),
            "generated_by": "tools/golden_drivers/gen_openifs_cy49r1_stretched_spectral.py",
        }

        filters_payload = {
            "provenance": {
                **provenance_base,
                "routine_or_api": (
                    "FPFILTER, CPFPFILTER, SPOS, DILAT_MAPPING, DILAT_CALC, "
                    "DILAT_DEVIATION, SETUP_TRANS, DIR_TRANS, INV_TRANS"
                ),
            },
            "cases": stretched_filters,
        }
        schmidt_payload = {
            "provenance": {
                **provenance_base,
                "routine_or_api": (
                    "SUGEM2 (NSTTYP=1/2), SETUP_TRANS, DIR_TRANS, INV_TRANS"
                ),
            },
            "cases": tilted_schmidt,
        }
        filters_path = out_dir / "openifs_cy49r1_stretched_filters_v1.json"
        schmidt_path = out_dir / "openifs_cy49r1_schmidt_tilted_v1.json"
        n_f = write_golden_fixture(filters_path, filters_payload, repo_root=REPO_ROOT)
        n_s = write_golden_fixture(schmidt_path, schmidt_payload, repo_root=REPO_ROOT)
        print(f"Wrote {filters_path} ({n_f} bytes)")
        print(f"Wrote {schmidt_path} ({n_s} bytes)")
        return filters_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--openifs-root", type=pathlib.Path, default=None)
    parser.add_argument(
        "--ectrans-root", type=pathlib.Path, default=DEFAULT_ECTRANS_CONTRIB
    )
    parser.add_argument(
        "--arpifs-root", type=pathlib.Path, default=DEFAULT_UPSTREAM_ARPIFS
    )
    parser.add_argument("--fetch-upstream", action="store_true")
    parser.add_argument("--out-dir", type=pathlib.Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--fc", default="gfortran")
    parser.add_argument("--cc", default="gcc")
    parser.add_argument("--cxx", default="g++")
    parser.add_argument("--lapack-libs", nargs="+", default=["-llapack", "-lblas"])
    parser.add_argument("--ec-build-dir", type=pathlib.Path, default=None)
    args = parser.parse_args(argv)

    generate_fixture(
        openifs_root=args.openifs_root,
        ectrans_contrib=args.ectrans_root,
        fallback_arpifs=args.arpifs_root,
        fetch_upstream=args.fetch_upstream,
        out_dir=args.out_dir,
        fc=args.fc,
        cc=args.cc,
        cxx=args.cxx,
        lapack_libs=args.lapack_libs,
        ec_build_dir=args.ec_build_dir,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
