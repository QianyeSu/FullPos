#!/usr/bin/env python3
"""Generate version-pinned official OpenIFS CY50R1 physics Golden Reference fixtures.

Compiles unmodified OpenIFS CY50R1 physics routines (COS_SZA,
LIQUID_EFFECTIVE_RADIUS, ICE_EFFECTIVE_RADIUS, AER_CLD, AER_CLCLD, CUDLFSN,
CUDDRAFN, CUPDRA, AER_SSALT_TACTIC, AER_DUST_TACTIC, SUCUMF, SUCUMF2, CUADJTQ,
CUADJTQS, SU_AERP, SU_AEROP) together with ``openifs_cy50r1_physics_shim.F90``
inside a temporary build directory, executes all diagnostic cases, and emits
``tests/fixtures/golden/openifs_cy50r1_physics_v1.json``.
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
SHIM_PATH = DRIVER_DIR / "openifs_cy50r1_physics_shim.F90"
DEFAULT_OUT_DIR = REPO_ROOT / "tests" / "fixtures" / "golden"

UPSTREAM_PARKIND = "ifs-source/surf/offline/driver/parkind1.F90"

UPSTREAM_MODULE_SRCS: tuple[str, ...] = (
    "ifs-source/arpifs/module/yomdyncore.F90",
    "ifs-source/arpifs/module/yomcst.F90",
    "ifs-source/arpifs/module/yoethf.F90",
    "ifs-source/arpifs/module/yoephli.F90",
    "ifs-source/arpifs/module/yomsta.F90",
    "ifs-source/arpifs/module/yomdimv.F90",
    "ifs-source/arpifs/module/yoecumf.F90",
    "ifs-source/arpifs/module/yoecumf2.F90",
    "ifs-source/arpifs/module/yomcumfs.F90",
    "ifs-source/arpifs/module/yoecldp.F90",
    "ifs-source/arpifs/module/yoerdu.F90",
    "ifs-source/arpifs/module/yoerip.F90",
    "ifs-source/arpifs/module/yompertpar.F90",
    "ifs-source/arpifs/module/yoe_aerodiag.F90",
    "ifs-source/arpifs/module/yoeaeratm.F90",
    "ifs-source/arpifs/module/yoeaersrc.F90",
    "ifs-source/arpifs/module/yoeaersnk.F90",
    "ifs-source/arpifs/module/yoeaerlid.F90",
    "ifs-source/arpifs/module/yoeaermap.F90",
    "ifs-source/arpifs/module/yoeaervol.F90",
    "ifs-source/arpifs/module/yoedbug.F90",
    "ifs-source/arpifs/module/yoeaerop.F90",
    "ifs-source/arpifs/module/model_physics_aerosol_mod.F90",
)

UPSTREAM_PHYSICS_SRCS: tuple[str, ...] = (
    "ifs-source/arpifs/phys_ec/sucumf.F90",
    "ifs-source/arpifs/phys_ec/sucumf2.F90",
    "ifs-source/arpifs/phys_ec/cuadjtq.F90",
    "ifs-source/arpifs/phys_ec/cuadjtqs.F90",
    "ifs-source/arpifs/phys_ec/cudlfsn.F90",
    "ifs-source/arpifs/phys_ec/cuddrafn.F90",
    "ifs-source/arpifs/phys_ec/cupdra.F90",
    "ifs-source/arpifs/phys_ec/cos_sza.F90",
    "ifs-source/arpifs/phys_radi/liquid_effective_radius.F90",
    "ifs-source/arpifs/phys_radi/ice_effective_radius.F90",
    "ifs-source/arpifs/phys_ec/aer_cld.F90",
    "ifs-source/arpifs/phys_ec/aer_clcld.F90",
    "ifs-source/arpifs/phys_ec/su_aerp.F90",
    "ifs-source/arpifs/phys_ec/su_aerop.F90",
    "ifs-source/arpifs/phys_ec/aer_ssalt_tactic.F90",
    "ifs-source/arpifs/phys_ec/aer_dust_tactic.F90",
)

UPSTREAM_HEADERS: tuple[str, ...] = (
    "ifs-source/arpifs/function/fcttrm.func.h",
    "ifs-source/arpifs/function/fcttre.func.h",
    "ifs-source/arpifs/function/fccld.func.h",
    "ifs-source/arpifs/function/cuadjtq.func.h",
    "ifs-source/arpifs/namelist/namcumf.nam.h",
    "ifs-source/arpifs/namelist/namcumfs.nam.h",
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

_CUADJTQ_INTFB_H = """\
INTERFACE
SUBROUTINE CUADJTQ(YDTHF, YDCST, YDEPHLI, KIDIA, KFDIA, KLON, KLEV, KK, PSP, PT, PQ, LDFLAG, KCALL, LDOZ)
USE PARKIND1, ONLY : JPIM, JPRB
USE YOMCST, ONLY : TCST
USE YOETHF, ONLY : TTHF
USE YOEPHLI, ONLY : TEPHLI
TYPE(TTHF), INTENT(IN) :: YDTHF
TYPE(TCST), INTENT(IN) :: YDCST
TYPE(TEPHLI), INTENT(IN) :: YDEPHLI
INTEGER(KIND=JPIM), INTENT(IN) :: KLON, KLEV, KIDIA, KFDIA, KK, KCALL
LOGICAL, INTENT(IN) :: LDFLAG(KLON)
LOGICAL, OPTIONAL, INTENT(IN) :: LDOZ
REAL(KIND=JPRB), INTENT(IN) :: PSP(KLON)
REAL(KIND=JPRB), INTENT(INOUT) :: PT(KLON, KLEV), PQ(KLON, KLEV)
END SUBROUTINE CUADJTQ
END INTERFACE
"""

_CUADJTQS_INTFB_H = """\
INTERFACE
SUBROUTINE CUADJTQS(YDTHF, YDCST, KIDIA, KFDIA, KLON, KLEV, KK, PSP, PT, PQ, LDFLAG, KCALL)
USE PARKIND1, ONLY : JPIM, JPRB
USE YOMCST, ONLY : TCST
USE YOETHF, ONLY : TTHF
TYPE(TTHF), INTENT(IN) :: YDTHF
TYPE(TCST), INTENT(IN) :: YDCST
INTEGER(KIND=JPIM), INTENT(IN) :: KLON, KLEV, KIDIA, KFDIA, KK, KCALL
LOGICAL, INTENT(IN) :: LDFLAG(KLON)
REAL(KIND=JPRB), INTENT(IN) :: PSP(KLON)
REAL(KIND=JPRB), INTENT(INOUT) :: PT(KLON, KLEV), PQ(KLON, KLEV)
END SUBROUTINE CUADJTQS
END INTERFACE
"""

_RADACT_INTFB_H = """\
INTERFACE
SUBROUTINE RADACT(YDEAERD, YDERAD, YDEAERSNK, YDRIP, YDSPP_CONFIG, &
    & KIDIA, KFDIA, KLON, KLEV, KRINT, KDLON, KDLONP2, KSHIFT, KCF, &
    & PAPRS, PGELAM, PSIN, PCLON, PSLON, PTH, PQ, PQS, PECPO3, &
    & PAER, PAERO, POZON, PPERT)
USE PARKIND1, ONLY : JPIM, JPRB
USE YOMRIP, ONLY : TRIP
USE YOEAERD, ONLY : TEAERD
USE YOERAD, ONLY : TERAD
USE YOEAERSNK, ONLY : TEAERSNK
USE SPP_MOD, ONLY : TSPP_CONFIG
TYPE(TEAERD), INTENT(IN) :: YDEAERD
TYPE(TERAD), INTENT(IN) :: YDERAD
TYPE(TEAERSNK), INTENT(IN) :: YDEAERSNK
TYPE(TRIP), INTENT(IN) :: YDRIP
TYPE(TSPP_CONFIG), INTENT(IN) :: YDSPP_CONFIG
INTEGER(KIND=JPIM), INTENT(IN) :: KIDIA, KFDIA, KLON, KLEV
INTEGER(KIND=JPIM), INTENT(IN) :: KRINT, KDLON, KDLONP2, KSHIFT, KCF
REAL(KIND=JPRB), INTENT(IN) :: PAPRS(KLON, KLEV+1), PGELAM(KLON), PSIN(KLON)
REAL(KIND=JPRB), INTENT(IN) :: PCLON(KLON), PSLON(KLON), PTH(KLON, KLEV+1)
REAL(KIND=JPRB), INTENT(IN) :: PQ(KLON, KLEV), PQS(KLON, KLEV), PECPO3(KLON, KLEV)
REAL(KIND=JPRB), INTENT(OUT) :: PAER(KLON, 6, KLEV)
REAL(KIND=JPRB), INTENT(OUT) :: PAERO(KLON, KLEV, 12), POZON(KLON, KLEV)
REAL(KIND=JPRB), OPTIONAL, INTENT(IN) :: PPERT(KLON, *)
END SUBROUTINE RADACT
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


def _compile_cy50r1_physics_shared(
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
    marker = "! === SPLIT_CY50R1_PHYSICS_WRAPPERS ==="
    if shim_text.count(marker) != 1:
        raise ValueError(f"Expected single {marker!r} marker in {SHIM_PATH}")
    stubs_src_text, wrappers_src_text = shim_text.split(marker, maxsplit=1)

    build_dir.mkdir(parents=True, exist_ok=True)
    stubs_src = build_dir / "cy50r1_physics_stubs.F90"
    wrappers_src = build_dir / "cy50r1_physics_wrappers.F90"
    stubs_src.write_text(stubs_src_text, encoding="utf-8")
    wrappers_src.write_text(wrappers_src_text, encoding="utf-8")

    gen_inc_dir = build_dir / "include"
    gen_inc_dir.mkdir(parents=True, exist_ok=True)
    (gen_inc_dir / "abor1.intfb.h").write_text(_ABOR1_INTFB_H, encoding="utf-8")
    (gen_inc_dir / "posnam.intfb.h").write_text(_POSNAM_INTFB_H, encoding="utf-8")
    (gen_inc_dir / "cuadjtq.intfb.h").write_text(_CUADJTQ_INTFB_H, encoding="utf-8")
    (gen_inc_dir / "cuadjtqs.intfb.h").write_text(_CUADJTQS_INTFB_H, encoding="utf-8")
    (gen_inc_dir / "radact.intfb.h").write_text(_RADACT_INTFB_H, encoding="utf-8")

    mod_dir = build_dir / "mod"
    obj_dir = build_dir / "obj"
    mod_dir.mkdir(parents=True, exist_ok=True)
    obj_dir.mkdir(parents=True, exist_ok=True)

    include_dirs = [
        gen_inc_dir,
        openifs_root / "ifs-source" / "arpifs" / "function",
        openifs_root / "ifs-source" / "arpifs" / "namelist",
    ]

    # Note: stubs_src depends on YOECLDP, YOEAERATM, MODEL_PHYSICS_AEROSOL_MOD, etc.,
    # whereas some upstream modules (yomdyncore, yomcst, yoethf, yoecldp, etc.) depend on YOMHOOK/YOMLUN.
    # Order: parkind1 -> early_mods -> stubs? Wait: stubs defines YOMHOOK/YOMLUN, while TYPE_MODEL needs YOECLDP!
    # We split stubs only if needed, OR put stubs after parkind1 — wait: TYPE_MODEL in stubs needs MODEL_PHYSICS_AEROSOL_MOD!
    # So split stubs into infrastructure (before modules) and TYPE_MODEL/RADACT (after modules) if needed!
    # Actually: let's check if any compiled module uses TYPE_MODEL — none do! Only AER_CLCLD uses TYPE_MODEL!
    # Wait: stubs_src USEs MODEL_PHYSICS_AEROSOL_MOD in TYPE_MODEL, which hasn't been compiled yet if stubs_src is before modules!
    # Solution: split stubs on "! === SPLIT_CY50R1_LATE_STUBS ===" or compile two small stub files!
    late_marker = "MODULE TYPE_MODEL"
    early_stubs_text, late_stubs_text = stubs_src_text.split(late_marker, maxsplit=1)
    late_stubs_text = late_marker + late_stubs_text
    early_stubs_src = build_dir / "cy50r1_early_stubs.F90"
    late_stubs_src = build_dir / "cy50r1_late_stubs.F90"
    early_stubs_src.write_text(early_stubs_text, encoding="utf-8")
    late_stubs_src.write_text(late_stubs_text, encoding="utf-8")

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
        _compile_unit(
            fc,
            src,
            obj,
            include_dirs=include_dirs,
            mod_dir=mod_dir,
        )
        objs.append(obj)

    so_path = build_dir / "libopenifs_cy50r1_physics_golden.so"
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

    lib.cy50r1_physics_init_c.argtypes = []
    lib.cy50r1_physics_set_stpre_c.argtypes = [c_i, c_dp]
    lib.cy50r1_cos_sza_c.argtypes = [
        c_i,
        c_i,
        c_i,
        c_i,
        c_d,
        c_d,
        c_d,
        c_d,
        c_d,
        c_d,
        c_d,
        c_dp,
        c_dp,
        c_dp,
    ]
    lib.cy50r1_liquid_effective_radius_c.argtypes = [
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
    ]
    lib.cy50r1_ice_effective_radius_c.argtypes = [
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
    lib.cy50r1_aer_cld_c.argtypes = [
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
    ]
    lib.cy50r1_aer_clcld_c.argtypes = [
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
        c_dp,
        c_dp,
        c_dp,
        c_dp,
    ]
    lib.cy50r1_cudlfsn_c.argtypes = [
        c_i,
        c_i,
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
        c_ip,
        c_ip,
    ]
    lib.cy50r1_downdraft_c.argtypes = [
        c_i,
        c_i,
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
        c_ip,
        c_ip,
    ]
    lib.cy50r1_cupdra_c.argtypes = [
        c_i,
        c_i,
        c_i,
        c_i,
        c_ip,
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
        c_ip,
        c_ip,
        c_ip,
        c_ip,
        c_ip,
        c_ip,
        c_ip,
    ]
    lib.cy50r1_aer_ssalt_tactic_c.argtypes = [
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
    lib.cy50r1_aer_dust_tactic_c.argtypes = [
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
    ]

    lib.cy50r1_physics_init_c()
    return lib


def _f64(arr: Any) -> np.ndarray:
    return np.ascontiguousarray(arr, dtype=np.float64)


def _i32(arr: Any) -> np.ndarray:
    return np.ascontiguousarray(arr, dtype=np.int32)


def _ptr_f64(arr: np.ndarray) -> Any:
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double))


def _ptr_i32(arr: np.ndarray) -> Any:
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int))


def _build_cos_sza_cases(lib: ctypes.CDLL) -> dict[str, Any]:
    lat_deg = np.array(
        [-89.9, -68.0, -35.0, 0.0, 23.5, 52.0, 78.0, 89.9], dtype=np.float64
    )
    lon_deg = np.array(
        [0.0, 45.0, 110.0, 180.0, 235.0, 290.0, 330.0, 15.0], dtype=np.float64
    )
    pgemu = _f64(np.sin(np.deg2rad(lat_deg)))
    pgelam = _f64(np.deg2rad(lon_deg))
    ncol = int(pgemu.size)

    decl = np.deg2rad(18.5)
    codec = float(np.cos(decl))
    sidec = float(np.sin(decl))
    tstep = 900.0
    nradfr = 4
    rwsovr = 1.25
    rwsovrm = 1.32

    golden: dict[str, list[float]] = {}
    for avg in (0, 1):
        for rad in (0, 1):
            pmu0 = _f64(np.zeros(ncol))
            lib.cy50r1_cos_sza_c(
                ncol,
                avg,
                rad,
                nradfr,
                tstep,
                rwsovr,
                codec,
                sidec,
                rwsovrm,
                codec,
                sidec,
                _ptr_f64(pgemu),
                _ptr_f64(pgelam),
                _ptr_f64(pmu0),
            )
            golden[f"avg{avg}_rad{rad}"] = pmu0.tolist()

    return {
        "ncol": ncol,
        "tstep": tstep,
        "nradfr": nradfr,
        "rwsovr": rwsovr,
        "rwsovrm": rwsovrm,
        "codec": codec,
        "sidec": sidec,
        "pgemu": pgemu.tolist(),
        "pgelam": pgelam.tolist(),
        "golden": golden,
    }


def _build_effective_radius_cases(lib: ctypes.CDLL) -> dict[str, Any]:
    nlev, ncol = 4, 5
    p_1d = np.array([22000.0, 45000.0, 75000.0, 92000.0], dtype=np.float64)
    pressure = _f64(np.repeat(p_1d[:, None], ncol, axis=1))
    temperature = _f64(
        np.array(
            [
                [218.0, 224.0, 230.0, 215.0, 235.0],
                [248.0, 252.0, 256.0, 245.0, 260.0],
                [271.0, 274.0, 278.0, 268.0, 280.0],
                [285.0, 288.0, 292.0, 282.0, 295.0],
            ]
        )
    )
    cloud_frac = _f64(
        np.array(
            [
                [0.0, 0.25, 0.70, 0.90, 0.0005],
                [0.15, 0.45, 0.85, 0.60, 0.30],
                [0.40, 0.80, 0.95, 0.50, 0.0],
                [0.65, 0.90, 0.35, 0.20, 0.55],
            ]
        )
    )
    q_liq = _f64(
        np.array(
            [
                [0.0, 1.0e-5, 4.0e-5, 0.0, 1.0e-4],
                [5.0e-5, 1.5e-4, 3.0e-4, 2.0e-4, 8.0e-5],
                [2.0e-4, 4.0e-4, 6.0e-4, 1.0e-4, 0.0],
                [3.5e-4, 5.0e-4, 1.2e-4, 6.0e-5, 2.5e-4],
            ]
        )
    )
    q_rain = _f64(q_liq * 0.25)
    q_ice = _f64(
        np.array(
            [
                [0.0, 2.0e-5, 8.0e-5, 1.5e-4, 1.0e-5],
                [3.0e-5, 9.0e-5, 2.0e-4, 1.0e-4, 4.0e-5],
                [0.0, 1.0e-5, 2.0e-5, 0.0, 0.0],
                [0.0, 0.0, 0.0, 0.0, 0.0],
            ]
        )
    )
    q_snow = _f64(q_ice * 0.4)
    land_frac = _f64([0.0, 0.2, 0.5, 0.85, 1.0])
    ccn_land = _f64([350.0, 500.0, 650.0, 900.0, 1200.0])
    ccn_sea = _f64([35.0, 55.0, 80.0, 110.0, 140.0])
    pgemu = _f64([0.0, 0.35, -0.60, 0.85, -0.95])

    liq_gold: dict[str, list[list[float]]] = {}
    for nradlp, lccnl, lccno, label in (
        (0, 1, 1, "nradlp0"),
        (1, 1, 1, "nradlp1"),
        (2, 1, 1, "nradlp2_ccn_fields"),
        (2, 0, 0, "nradlp2_ccn_const"),
    ):
        re_liq = _f64(np.zeros((nlev, ncol)))
        lib.cy50r1_liquid_effective_radius_c(
            ncol,
            nlev,
            nradlp,
            lccnl,
            lccno,
            _ptr_f64(pressure),
            _ptr_f64(temperature),
            _ptr_f64(cloud_frac),
            _ptr_f64(q_liq),
            _ptr_f64(q_rain),
            _ptr_f64(land_frac),
            _ptr_f64(ccn_land),
            _ptr_f64(ccn_sea),
            _ptr_f64(re_liq),
        )
        liq_gold[label] = re_liq.tolist()

    ice_gold: dict[str, list[list[float]]] = {}
    for nradip, nminice, label in (
        (0, 0, "nradip0"),
        (1, 0, "nradip1"),
        (2, 0, "nradip2"),
        (3, 0, "nradip3_const_min"),
        (3, 1, "nradip3_lat_min"),
    ):
        re_ice = _f64(np.zeros((nlev, ncol)))
        lib.cy50r1_ice_effective_radius_c(
            ncol,
            nlev,
            nradip,
            nminice,
            _ptr_f64(pressure),
            _ptr_f64(temperature),
            _ptr_f64(cloud_frac),
            _ptr_f64(q_ice),
            _ptr_f64(q_snow),
            _ptr_f64(pgemu),
            _ptr_f64(re_ice),
        )
        ice_gold[label] = re_ice.tolist()

    return {
        "nlev": nlev,
        "ncol": ncol,
        "pressure": pressure.tolist(),
        "temperature": temperature.tolist(),
        "cloud_frac": cloud_frac.tolist(),
        "q_liq": q_liq.tolist(),
        "q_rain": q_rain.tolist(),
        "q_ice": q_ice.tolist(),
        "q_snow": q_snow.tolist(),
        "land_frac": land_frac.tolist(),
        "ccn_land": ccn_land.tolist(),
        "ccn_sea": ccn_sea.tolist(),
        "pgemu": pgemu.tolist(),
        "golden_liquid": liq_gold,
        "golden_ice": ice_gold,
    }


def _build_aer_cld_cases(lib: ctypes.CDLL) -> dict[str, Any]:
    nlev, ncol, kactaero = 4, 4, 12
    paph_1d = np.array([15000.0, 28000.0, 55000.0, 82000.0, 100000.0], dtype=np.float64)
    pap_1d = 0.5 * (paph_1d[:-1] + paph_1d[1:])
    paph = _f64(np.repeat(paph_1d[:, None], ncol, axis=1))
    pap = _f64(np.repeat(pap_1d[:, None], ncol, axis=1))

    pt = _f64(
        np.array(
            [
                [215.0, 222.0, 228.0, 235.0],
                [232.0, 240.0, 250.0, 258.0],
                [262.0, 268.0, 274.0, 278.0],
                [282.0, 286.0, 290.0, 294.0],
            ]
        )
    )
    pq = _f64(
        np.array(
            [
                [1.2e-5, 2.5e-5, 4.0e-5, 6.0e-5],
                [8.0e-5, 1.5e-4, 3.0e-4, 5.0e-4],
                [2.0e-3, 3.5e-3, 5.0e-3, 7.0e-3],
                [8.0e-3, 1.0e-2, 1.2e-2, 1.5e-2],
            ]
        )
    )
    # Saturation proxy matching reasonable tropical/midlat values
    pqsat = _f64(pq * 1.18 + 1.0e-5)
    pl = _f64(
        np.array(
            [
                [0.0, 0.0, 0.0, 0.0],
                [1.0e-5, 3.0e-5, 6.0e-5, 0.0],
                [1.5e-4, 3.0e-4, 4.5e-4, 2.0e-4],
                [3.0e-4, 5.0e-4, 2.0e-4, 1.0e-4],
            ]
        )
    )
    pi = _f64(
        np.array(
            [
                [2.0e-5, 6.0e-5, 1.2e-4, 4.0e-5],
                [4.0e-5, 8.0e-5, 2.0e-5, 0.0],
                [0.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 0.0],
            ]
        )
    )
    pa = _f64(
        np.array(
            [
                [0.25, 0.60, 0.85, 0.40],
                [0.35, 0.55, 0.70, 0.20],
                [0.50, 0.80, 0.90, 0.45],
                [0.65, 0.75, 0.40, 0.0],
            ]
        )
    )

    rng = np.random.default_rng(5173)
    paero = _f64(rng.uniform(1.0e-12, 5.0e-9, size=(kactaero, nlev, ncol)))
    # Zero out Col 3 aerosol to exercise background CCN fallback
    paero[:, :, 3] = 0.0

    plcrit = _f64(np.zeros((nlev, ncol)))
    picrit = _f64(np.zeros((nlev, ncol)))
    pre_liq = _f64(np.zeros((nlev, ncol)))
    pre_ice = _f64(np.zeros((nlev, ncol)))
    pccn = _f64(np.zeros((nlev, ncol)))
    pnice = _f64(np.zeros((nlev, ncol)))
    lib.cy50r1_aer_cld_c(
        ncol,
        nlev,
        kactaero,
        _ptr_f64(paero),
        _ptr_f64(pt),
        _ptr_f64(pap),
        _ptr_f64(pl),
        _ptr_f64(pi),
        _ptr_f64(pa),
        _ptr_f64(plcrit),
        _ptr_f64(picrit),
        _ptr_f64(pre_liq),
        _ptr_f64(pre_ice),
        _ptr_f64(pccn),
        _ptr_f64(pnice),
    )

    qaer = _f64(rng.uniform(1.0e-5, 8.0e-3, size=(nlev, 6, ncol)))
    pgelam = _f64([0.1, 1.2, 2.5, 4.1])
    pgemu = _f64([-0.5, 0.1, 0.45, 0.8])
    pclon = _f64(np.cos(pgelam))
    pslon = _f64(np.sin(pgelam))

    plcrit2 = _f64(np.zeros((nlev, ncol)))
    picrit2 = _f64(np.zeros((nlev, ncol)))
    pre_liq2 = _f64(np.zeros((nlev, ncol)))
    pre_ice2 = _f64(np.zeros((nlev, ncol)))
    pccn2 = _f64(np.zeros((nlev, ncol)))
    pnice2 = _f64(np.zeros((nlev, ncol)))
    lib.cy50r1_aer_clcld_c(
        ncol,
        nlev,
        900.0,
        _ptr_f64(pt),
        _ptr_f64(pq),
        _ptr_f64(pqsat),
        _ptr_f64(paph),
        _ptr_f64(pap),
        _ptr_f64(pgelam),
        _ptr_f64(pgemu),
        _ptr_f64(pclon),
        _ptr_f64(pslon),
        _ptr_f64(pl),
        _ptr_f64(pi),
        _ptr_f64(pa),
        _ptr_f64(qaer),
        _ptr_f64(plcrit2),
        _ptr_f64(picrit2),
        _ptr_f64(pre_liq2),
        _ptr_f64(pre_ice2),
        _ptr_f64(pccn2),
        _ptr_f64(pnice2),
    )

    return {
        "nlev": nlev,
        "ncol": ncol,
        "kactaero": kactaero,
        "paph": paph.tolist(),
        "pap": pap.tolist(),
        "pt": pt.tolist(),
        "pq": pq.tolist(),
        "pqsat": pqsat.tolist(),
        "pl": pl.tolist(),
        "pi": pi.tolist(),
        "pa": pa.tolist(),
        "paero": paero.tolist(),
        "qaer": qaer.tolist(),
        "aer_cld_golden": {
            "plcrit_aer": plcrit.tolist(),
            "picrit_aer": picrit.tolist(),
            "pre_liq": pre_liq.tolist(),
            "pre_ice": pre_ice.tolist(),
            "pccn": pccn.tolist(),
            "pnice": pnice.tolist(),
        },
        "aer_clcld_golden": {
            "plcrit_aer": plcrit2.tolist(),
            "picrit_aer": picrit2.tolist(),
            "pre_liq": pre_liq2.tolist(),
            "pre_ice": pre_ice2.tolist(),
            "pccn": pccn2.tolist(),
            "pnice": pnice2.tolist(),
        },
    }


def _build_downdraft_and_cupdra_cases(lib: ctypes.CDLL) -> dict[str, Any]:
    nlev, ncol = 12, 4
    p_half_1d = np.linspace(5000.0, 100000.0, nlev + 1, dtype=np.float64)
    p_full_1d = 0.5 * (p_half_1d[:-1] + p_half_1d[1:])
    stpre = _f64(p_full_1d)
    lib.cy50r1_physics_set_stpre_c(nlev, _ptr_f64(stpre))

    paph = _f64(np.repeat(p_half_1d[:, None], ncol, axis=1))
    z_full = 7400.0 * np.log(100000.0 / p_full_1d)
    z_half = np.where(p_half_1d < 100000.0, 7400.0 * np.log(100000.0 / p_half_1d), 0.0)
    z_half[-1] = 0.0
    pgeo = _f64(np.repeat((z_full * RG)[:, None], ncol, axis=1))
    pgeoh = _f64(np.repeat((z_half * RG)[:, None], ncol, axis=1))

    pten = np.zeros((nlev, ncol), dtype=np.float64)
    pqen = np.zeros((nlev, ncol), dtype=np.float64)
    p_norm = p_full_1d / 100000.0
    for j in range(ncol):
        if j == 2:
            # Sub-freezing column for CUPDRA glaciation (plglac) & precipitation fallout (pqprcv)
            pten[:, j] = 215.0 + 62.0 * p_norm
        else:
            pten[:, j] = 298.0 - 0.0068 * z_full - 1.5 * j
        pqen[:, j] = 0.017 * np.exp(-z_full / 2400.0) * (1.0 - 0.1 * j)

    p_full_2d = np.repeat(p_full_1d[:, None], ncol, axis=1)
    es = 611.21 * np.exp(17.502 * (pten - 273.16) / (pten - 32.19))
    pqsen = np.minimum(0.5, es / p_full_2d)
    pqsen = pqsen / (1.0 - RETV * pqsen)

    # Subsaturated environment (~50% RH) and cool/moist updraft so LFS wet-bulb mixture
    # triggers genuine negative buoyancy (lddraf = True) on columns 0 and 1.
    pqen = _f64(0.50 * pqsen)
    ptenh = np.zeros((nlev, ncol), dtype=np.float64)
    pqenh = np.zeros((nlev, ncol), dtype=np.float64)
    ptenh[0, :] = pten[0, :]
    pqenh[0, :] = pqen[0, :]
    ptenh[1:, :] = 0.5 * (pten[:-1, :] + pten[1:, :])
    pqenh[1:, :] = 0.5 * (pqen[:-1, :] + pqen[1:, :])

    ptu = _f64(ptenh - 3.5)
    pqu = _f64(pqsen.copy())
    pmfu = np.zeros((nlev, ncol), dtype=np.float64)
    for k in range(2, nlev):
        pmfu[k, :] = 0.25 * np.sin(np.pi * (k - 1) / float(nlev - 1)) + 0.12
    pmfub = _f64([0.20, 0.18, 0.10, 0.0])
    prfl_in = _f64([5.0e-3, 5.0e-3, 0.0, 0.0])

    kcbot = _i32([11, 10, 11, 12])
    kctop = _i32([3, 4, 5, 12])
    ktype = _i32([1, 2, 1, 0])
    ldcum = _i32([1, 1, 1, 0])

    pten = _f64(pten)
    pqen = _f64(pqen)
    ptenh = _f64(ptenh)
    pqenh = _f64(pqenh)
    pqsen = _f64(pqsen)
    pmfu = _f64(pmfu)

    prfl_lfs = _f64(prfl_in.copy())
    ptd_lfs = _f64(np.zeros((nlev, ncol)))
    pqd_lfs = _f64(np.zeros((nlev, ncol)))
    pmfd_lfs = _f64(np.zeros((nlev, ncol)))
    pmfds_lfs = _f64(np.zeros((nlev, ncol)))
    pmfdq_lfs = _f64(np.zeros((nlev, ncol)))
    pdmfdep_lfs = _f64(np.zeros((nlev, ncol)))
    kdtop_lfs = _i32(np.zeros(ncol))
    lddraf_lfs = _i32(np.zeros(ncol))

    lib.cy50r1_cudlfsn_c(
        ncol,
        nlev,
        _ptr_i32(kcbot),
        _ptr_i32(kctop),
        _ptr_i32(ktype),
        _ptr_i32(ldcum),
        _ptr_f64(ptenh),
        _ptr_f64(pqenh),
        _ptr_f64(pten),
        _ptr_f64(pqsen),
        _ptr_f64(pgeo),
        _ptr_f64(pgeoh),
        _ptr_f64(paph),
        _ptr_f64(ptu),
        _ptr_f64(pqu),
        _ptr_f64(pmfub),
        _ptr_f64(prfl_lfs),
        _ptr_f64(ptd_lfs),
        _ptr_f64(pqd_lfs),
        _ptr_f64(pmfd_lfs),
        _ptr_f64(pmfds_lfs),
        _ptr_f64(pmfdq_lfs),
        _ptr_f64(pdmfdep_lfs),
        _ptr_i32(kdtop_lfs),
        _ptr_i32(lddraf_lfs),
    )

    prfl_out = _f64(prfl_in.copy())
    ptd = _f64(np.zeros((nlev, ncol)))
    pqd = _f64(np.zeros((nlev, ncol)))
    pmfd = _f64(np.zeros((nlev, ncol)))
    pmfds = _f64(np.zeros((nlev, ncol)))
    pmfdq = _f64(np.zeros((nlev, ncol)))
    pdmfdep = _f64(np.zeros((nlev, ncol)))
    pdmfde = _f64(np.zeros((nlev, ncol)))
    pmfdde_rate = _f64(np.zeros((nlev, ncol)))
    pkined = _f64(np.zeros((nlev, ncol)))
    kdtop = _i32(np.zeros(ncol))
    lddraf = _i32(np.zeros(ncol))

    lib.cy50r1_downdraft_c(
        ncol,
        nlev,
        _ptr_i32(kcbot),
        _ptr_i32(kctop),
        _ptr_i32(ktype),
        _ptr_i32(ldcum),
        _ptr_f64(ptenh),
        _ptr_f64(pqenh),
        _ptr_f64(pten),
        _ptr_f64(pqsen),
        _ptr_f64(pgeo),
        _ptr_f64(pgeoh),
        _ptr_f64(paph),
        _ptr_f64(ptu),
        _ptr_f64(pqu),
        _ptr_f64(pmfub),
        _ptr_f64(pmfu),
        _ptr_f64(prfl_out),
        _ptr_f64(ptd),
        _ptr_f64(pqd),
        _ptr_f64(pmfd),
        _ptr_f64(pmfds),
        _ptr_f64(pmfdq),
        _ptr_f64(pdmfdep),
        _ptr_f64(pdmfde),
        _ptr_f64(pmfdde_rate),
        _ptr_f64(pkined),
        _ptr_i32(kdtop),
        _ptr_i32(lddraf),
    )

    # CUPDRA test case (plume ascent from JKSTART = nlev)
    psenh = _f64(
        CP_D * np.vstack([ptenh, pten[-1:, :] + 0.5])
        + np.vstack([pgeoh[:-1, :], np.zeros((1, ncol))])
    )
    ptu_c = _f64(ptenh.copy())
    pqu_c = _f64(pqenh.copy())
    ptu_c[-1, 0] += 1.8
    pqu_c[-1, 0] += 0.008
    ptu_c[-1, 1] += 1.8
    pqu_c[-1, 1] += 0.004
    ptu_c[-1, 2] += 2.8
    pqu_c[-1, 2] = float(pqsen[-1, 2]) * 1.40
    plu_c = _f64(np.zeros((nlev, ncol)))
    plu_c[-1, 2] = 6.5e-3
    pwu2h_c = _f64(np.zeros((nlev, ncol)))
    pwu2h_c[-1, 0] = 1.2
    pwu2h_c[-1, 1] = 1.2
    pwu2h_c[-1, 2] = 8.0
    psuh_c = _f64(psenh[:nlev, :].copy())
    psuh_c[-1, 0] += CP_D * 1.8
    psuh_c[-1, 1] += CP_D * 1.8
    psuh_c[-1, 2] += CP_D * 2.8
    pbuoh_c = _f64(np.zeros((nlev, ncol)))
    plglac_c = _f64(np.zeros((nlev, ncol)))
    pqprcv_c = _f64(np.zeros((nlev, ncol)))
    pcape_c = _f64(np.zeros(ncol))
    klab_c = _i32(np.zeros((nlev, ncol)))
    klab_c[-1, :3] = 1
    ldgo = _i32([1, 1, 1, 0])
    ldcum_c = _i32(np.zeros(ncol))
    ldsc_c = _i32(np.zeros(ncol))
    kcbot_c = _i32(np.full(ncol, nlev))
    kbotsc_c = _i32(np.full(ncol, nlev))
    kctop_c = _i32(np.full(ncol, nlev))
    kstup_c = _i32(np.full(ncol, nlev))

    lib.cy50r1_cupdra_c(
        ncol,
        nlev,
        nlev - 1,
        nlev - 1,
        _ptr_i32(ldgo),
        0,
        1,
        _ptr_f64(pqenh),
        _ptr_f64(pgeo),
        _ptr_f64(pgeoh),
        _ptr_f64(paph),
        _ptr_f64(pqsen),
        _ptr_f64(psenh),
        _ptr_f64(ptu_c),
        _ptr_f64(pqu_c),
        _ptr_f64(plu_c),
        _ptr_f64(pwu2h_c),
        _ptr_f64(psuh_c),
        _ptr_f64(pbuoh_c),
        _ptr_f64(plglac_c),
        _ptr_f64(pqprcv_c),
        _ptr_f64(pcape_c),
        _ptr_i32(klab_c),
        _ptr_i32(ldcum_c),
        _ptr_i32(ldsc_c),
        _ptr_i32(kcbot_c),
        _ptr_i32(kbotsc_c),
        _ptr_i32(kctop_c),
        _ptr_i32(kstup_c),
    )

    return {
        "nlev": nlev,
        "ncol": ncol,
        "stpre": stpre.tolist(),
        "paph": paph.tolist(),
        "pgeo": pgeo.tolist(),
        "pgeoh": pgeoh.tolist(),
        "pten": pten.tolist(),
        "pqen": pqen.tolist(),
        "ptenh": ptenh.tolist(),
        "pqenh": pqenh.tolist(),
        "pqsen": pqsen.tolist(),
        "ptu": ptu.tolist(),
        "pqu": pqu.tolist(),
        "pmfu": pmfu.tolist(),
        "pmfub": pmfub.tolist(),
        "prfl_in": prfl_in.tolist(),
        "kcbot_1idx": kcbot.tolist(),
        "kctop_1idx": kctop.tolist(),
        "ktype": ktype.tolist(),
        "ldcum": ldcum.tolist(),
        "lfs_golden": {
            "prfl_out": prfl_lfs.tolist(),
            "ptd": ptd_lfs.tolist(),
            "pqd": pqd_lfs.tolist(),
            "pmfd": pmfd_lfs.tolist(),
            "pmfds": pmfds_lfs.tolist(),
            "pmfdq": pmfdq_lfs.tolist(),
            "pdmfdep": pdmfdep_lfs.tolist(),
            "kdtop_1idx": [
                int(k) if int(d) != 0 else -1
                for k, d in zip(kdtop_lfs.tolist(), lddraf_lfs.tolist(), strict=False)
            ],
            "lddraf": lddraf_lfs.tolist(),
        },
        "downdraft_golden": {
            "prfl_out": prfl_out.tolist(),
            "ptd": ptd.tolist(),
            "pqd": pqd.tolist(),
            "pmfd": pmfd.tolist(),
            "pmfds": pmfds.tolist(),
            "pmfdq": pmfdq.tolist(),
            "pdmfdep": pdmfdep.tolist(),
            "pdmfde": pdmfde.tolist(),
            "pmfdde_rate": pmfdde_rate.tolist(),
            "pkined": pkined.tolist(),
            "kdtop_1idx": kdtop.tolist(),
            "lddraf": lddraf.tolist(),
        },
        "cupdra_golden": {
            "ptu": ptu_c.tolist(),
            "pqu": pqu_c.tolist(),
            "plu": plu_c.tolist(),
            "pwu2h": pwu2h_c.tolist(),
            "psuh": psuh_c.tolist(),
            "pbuoh": pbuoh_c.tolist(),
            "plglac": plglac_c.tolist(),
            "pqprcv": pqprcv_c.tolist(),
            "pcape": pcape_c.tolist(),
            "klab": klab_c.tolist(),
            "llgo_on": ldgo.tolist(),
            "ldcum": ldcum_c.tolist(),
            "ldsc": ldsc_c.tolist(),
            "kcbot_1idx": kcbot_c.tolist(),
            "kbotsc_1idx": kbotsc_c.tolist(),
            "kctop_1idx": kctop_c.tolist(),
            "kstup_1idx": kstup_c.tolist(),
        },
    }


def _build_tactic_cases(lib: ctypes.CDLL) -> dict[str, Any]:
    ncol_ss = 5
    pci = _f64([0.0, 0.25, 0.0, 0.85, 0.0])
    plsm = _f64([0.0, 0.0, 0.6, 0.0, 1.0])
    pclk = _f64([0.0, 0.0, 0.2, 0.0, 0.0])
    pwind_ss = _f64([2.0, 8.5, 14.0, 22.0, 18.0])
    psst = _f64([274.0, 285.0, 296.0, 272.0, 290.0])
    prh = _f64([0.65, 0.80, 0.90, 0.75, 0.50])

    ssalt_gold: dict[str, list[list[float]]] = {}
    for ldsst, rh80, label in (
        (0, 0, "no_sst_dry"),
        (0, 1, "no_sst_rh80"),
        (1, 0, "sst_dry"),
        (1, 1, "sst_rh80"),
    ):
        pflxss = _f64(np.zeros((3, ncol_ss)))
        lib.cy50r1_aer_ssalt_tactic_c(
            ncol_ss,
            ldsst,
            rh80,
            _ptr_f64(pci),
            _ptr_f64(plsm),
            _ptr_f64(pclk),
            _ptr_f64(pwind_ss),
            _ptr_f64(psst),
            _ptr_f64(prh),
            _ptr_f64(pflxss),
        )
        ssalt_gold[label] = pflxss.tolist()

    ncol_dd, ktiles = 5, 8
    pfrti = np.zeros((ktiles, ncol_dd), dtype=np.float64)
    pfrti[7, :] = np.array([1.0, 0.95, 0.80, 0.60, 1.0])  # Tile 8 (bare soil)
    pfrti = _f64(pfrti)
    plsm_dd = _f64([1.0, 1.0, 1.0, 1.0, 0.0])
    psns = _f64([0.0, 0.0, 0.05, 0.0, 0.0])
    # Sand and Clay percentages [0, 100] expected by OpenIFS CY50R1 AER_DUST_TACTIC
    paerdep = _f64([85.0, 40.0, 15.0, 50.0, 80.0])
    paerscc = _f64([5.0, 32.0, 45.0, 15.0, 10.0])
    pz0m = _f64([0.001, 0.005, 0.015, 0.002, 0.001])
    pwind_dd = _f64([14.0, 12.0, 9.5, 4.0, 16.0])
    prhos = _f64([1.18, 1.20, 1.22, 1.21, 1.20])
    pws1 = _f64([0.02, 0.12, 0.20, 0.05, 0.0])

    dust_gold: dict[str, list[list[float]]] = {}
    for nddust, label in ((2, "nddust2"), (4, "nddust4")):
        pflxdust = _f64(np.zeros((3, ncol_dd)))
        lib.cy50r1_aer_dust_tactic_c(
            ncol_dd,
            ktiles,
            nddust,
            _ptr_f64(pfrti),
            _ptr_f64(plsm_dd),
            _ptr_f64(psns),
            _ptr_f64(paerdep),
            _ptr_f64(paerscc),
            _ptr_f64(pz0m),
            _ptr_f64(pwind_dd),
            _ptr_f64(prhos),
            _ptr_f64(pws1),
            _ptr_f64(pflxdust),
        )
        dust_gold[label] = pflxdust.tolist()

    return {
        "ssalt": {
            "ncol": ncol_ss,
            "pci": pci.tolist(),
            "plsm": plsm.tolist(),
            "pclk": pclk.tolist(),
            "pwind": pwind_ss.tolist(),
            "psst": psst.tolist(),
            "prh": prh.tolist(),
            "golden": ssalt_gold,
        },
        "dust": {
            "ncol": ncol_dd,
            "ktiles": ktiles,
            "pfrti": pfrti.tolist(),
            "plsm": plsm_dd.tolist(),
            "psns": psns.tolist(),
            "paerdep": paerdep.tolist(),
            "paerscc": paerscc.tolist(),
            "pz0m": pz0m.tolist(),
            "pwind": pwind_dd.tolist(),
            "prhos": prhos.tolist(),
            "pws1": pws1.tolist(),
            "golden": dust_gold,
        },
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
        help="Fetch pinned official OpenIFS CY50R1 files via HTTPS into a temporary directory.",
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

    tmp_path = pathlib.Path(tempfile.mkdtemp(prefix="cy50r1_physics_build_"))
    try:
        if args.openifs_root is not None:
            openifs_root = args.openifs_root.resolve()
        else:
            openifs_root = tmp_path / "openifs_src"
            fetch_upstream_tree(openifs_root)

        so_path = _compile_cy50r1_physics_shared(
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
                    "COS_SZA,LIQUID_EFFECTIVE_RADIUS,ICE_EFFECTIVE_RADIUS,"
                    "AER_CLD,AER_CLCLD,CUDLFSN,CUDDRAFN,CUPDRA,"
                    "AER_SSALT_TACTIC,AER_DUST_TACTIC"
                ),
                "compiler_or_env": args.compiler_env,
                "generated_by": "tools/golden_drivers/gen_openifs_cy50r1_physics.py",
            },
            "cases": {
                "cos_sza": _build_cos_sza_cases(lib),
                "effective_radius": _build_effective_radius_cases(lib),
                "aer_cld": _build_aer_cld_cases(lib),
                "downdraft_cupdra": _build_downdraft_and_cupdra_cases(lib),
                "tactic": _build_tactic_cases(lib),
            },
        }

        write_golden_fixture(
            args.out_dir / "openifs_cy50r1_physics_v1.json",
            payload,
            repo_root=REPO_ROOT,
        )
    finally:
        shutil.rmtree(tmp_path, ignore_errors=True)


if __name__ == "__main__":
    main()
