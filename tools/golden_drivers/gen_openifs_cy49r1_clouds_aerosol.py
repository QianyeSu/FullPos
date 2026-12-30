#!/usr/bin/env python3
"""Generate version-pinned official OpenIFS CY49R1 clouds, visibility, and aerosol Golden fixtures.

Compiles unmodified ECMWF OpenIFS CY49R1 visibility, cloud overlap, cloud
diagnostics, sea-salt emission, and aerosol optics routines (RADVIS, SUSRTCOP,
CLDPP, CLOUD_OVERLAP_DECORR_LEN, RADIATION_CLOUD_COVER, SUCLD, DIAG_CLOUDS,
AER_SSALT, AER_SSALT_GRYTHE, AER_SSALT_ALBERT, SU_AERP, AER_RAD, SU_AEROP,
SATUR) together with ``openifs_cy49r1_clouds_aerosol_shim.F90`` inside a
temporary build directory, executes all diagnostic cases, and emits
``tests/fixtures/golden/openifs_cy49r1_physics_clouds_aerosol_v1.json``.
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
SHIM_PATH = DRIVER_DIR / "openifs_cy49r1_clouds_aerosol_shim.F90"
INCLUDE_CY49R1_DIR = DRIVER_DIR / "include_cy49r1"
DEFAULT_OUT_DIR = REPO_ROOT / "tests" / "fixtures" / "golden"

UPSTREAM_PARKIND = "ifs-source/contrib/fiat/src/parkind/parkind1.F90"

UPSTREAM_MODULE_SRCS: tuple[str, ...] = (
    "ifs-source/arpifs/module/yomdyncore.F90",
    "ifs-source/arpifs/module/yomcst.F90",
    "ifs-source/arpifs/module/yoethf.F90",
    "ifs-source/arpifs/module/yoephli.F90",
    "ifs-source/arpifs/module/yoecumf.F90",
    "ifs-source/arpifs/module/yoesrtcop.F90",
    "ifs-source/arpifs/module/yoecld.F90",
    "ifs-source/radiation/module/radiation_cloud_cover.F90",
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
    "ifs-source/arpifs/phys_ec/satur.F90",
    "ifs-source/arpifs/phys_radi/susrtcop.F90",
    "ifs-source/arpifs/phys_radi/radvis.F90",
    "ifs-source/arpifs/phys_ec/sucld.F90",
    "ifs-source/arpifs/phys_radi/cloud_overlap_decorr_len.F90",
    "ifs-source/arpifs/phys_ec/cldpp.F90",
    "ifs-source/arpifs/phys_ec/diag_clouds.F90",
    "ifs-source/arpifs/phys_ec/su_aerp.F90",
    "ifs-source/arpifs/phys_ec/su_aerop.F90",
    "ifs-source/arpifs/phys_ec/aer_ssalt.F90",
    "ifs-source/arpifs/phys_ec/aer_ssalt_grythe.F90",
    "ifs-source/arpifs/phys_ec/aer_ssalt_albert.F90",
    "ifs-source/arpifs/phys_ec/aer_rad.F90",
)

UPSTREAM_HEADERS: tuple[str, ...] = (
    "ifs-source/arpifs/function/fcttrm.func.h",
    "ifs-source/arpifs/function/fcttre.func.h",
    "ifs-source/arpifs/function/fcttim.func.h",
)

ALL_UPSTREAM_PATHS: tuple[str, ...] = (
    (UPSTREAM_PARKIND,)
    + UPSTREAM_MODULE_SRCS
    + UPSTREAM_PHYSICS_SRCS
    + UPSTREAM_HEADERS
)

RG = 9.80665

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

_SETRAN_INTFB_H = """\
INTERFACE
SUBROUTINE SETRAN(KSEED, YDSTREAM)
  USE PARKIND1, ONLY : JPIM
  USE RANDOM_NUMBERS_MIX, ONLY : RANDOMNUMBERSTREAM
  INTEGER(KIND=JPIM), INTENT(IN) :: KSEED
  TYPE(RANDOMNUMBERSTREAM), INTENT(OUT) :: YDSTREAM
END SUBROUTINE SETRAN
END INTERFACE
"""

_DECORR_INTFB_H = """\
INTERFACE
SUBROUTINE CLOUD_OVERLAP_DECORR_LEN(YDECLD, KIDIA, KFDIA, KLON, PGEMU, KDECOLAT, &
  & PDECORR_LEN_EDGES_KM, PDECORR_LEN_WATER_KM, PDECORR_LEN_RATIO)
  USE PARKIND1, ONLY : JPIM, JPRB
  USE YOECLD, ONLY : TECLD
  TYPE(TECLD), INTENT(IN) :: YDECLD
  INTEGER(KIND=JPIM), INTENT(IN) :: KIDIA, KFDIA, KLON, KDECOLAT
  REAL(KIND=JPRB), INTENT(IN) :: PGEMU(KLON)
  REAL(KIND=JPRB), INTENT(OUT) :: PDECORR_LEN_EDGES_KM(KLON)
  REAL(KIND=JPRB), INTENT(OUT), OPTIONAL :: PDECORR_LEN_WATER_KM(KLON)
  REAL(KIND=JPRB), INTENT(OUT), OPTIONAL :: PDECORR_LEN_RATIO
END SUBROUTINE CLOUD_OVERLAP_DECORR_LEN
END INTERFACE
"""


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


def _compile_cy49r1_clouds_aerosol_shared(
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
    stubs_src = build_dir / "cy49r1_clouds_aerosol_stubs.F90"
    wrappers_src = build_dir / "cy49r1_clouds_aerosol_wrappers.F90"
    stubs_src.write_text(stubs_src_text, encoding="utf-8")
    wrappers_src.write_text(wrappers_src_text, encoding="utf-8")

    gen_inc_dir = build_dir / "include"
    gen_inc_dir.mkdir(parents=True, exist_ok=True)
    (gen_inc_dir / "satur.intfb.h").write_text(_SATUR_INTFB_H, encoding="utf-8")
    (gen_inc_dir / "setran.intfb.h").write_text(_SETRAN_INTFB_H, encoding="utf-8")
    (gen_inc_dir / "cloud_overlap_decorr_len.intfb.h").write_text(
        _DECORR_INTFB_H, encoding="utf-8"
    )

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

    so_path = build_dir / "libopenifs_cy49r1_clouds_aerosol_golden.so"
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

    lib.cy49r1_clouds_aerosol_init_constants_c.argtypes = []
    lib.cy49r1_radvis_obsfit_c.argtypes = [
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
    ]
    lib.cy49r1_radvis_ifsrad_c.argtypes = [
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
    lib.cy49r1_get_radvis_ifsrad_coeffs_c.argtypes = [c_dp, c_dp, c_dp, c_dp]
    lib.cy49r1_cldpp_c.argtypes = [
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
        c_dp,
        c_dp,
        c_dp,
        c_dp,
        c_dp,
        c_dp,
        c_dp,
        c_dp,
    ]
    lib.cy49r1_cloud_overlap_decorr_len_c.argtypes = [c_i, c_i, c_dp, c_dp, c_dp]
    lib.cy49r1_diag_clouds_c.argtypes = [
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
    lib.cy49r1_get_ssalt_constants_c.argtypes = [c_i, c_dp, c_dp, c_dp]
    lib.cy49r1_aer_ssalt_c.argtypes = [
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
    lib.cy49r1_aer_rad_c.argtypes = [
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
    ]

    lib.cy49r1_clouds_aerosol_init_constants_c()
    return lib


def _f64(arr: Any) -> np.ndarray:
    return np.ascontiguousarray(arr, dtype=np.float64)


def _i32(arr: Any) -> np.ndarray:
    return np.ascontiguousarray(arr, dtype=np.int32)


def _ptr_f64(arr: np.ndarray) -> Any:
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double))


def _ptr_i32(arr: np.ndarray) -> Any:
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int))


def _build_radvis_cases(lib: ctypes.CDLL) -> dict[str, Any]:
    # 8 regimes at lowest model level (klev=3, index 2):
    # 0: clear_air
    # 1: mist
    # 2: fog
    # 3: dense_sea_fog
    # 4: ice_fog
    # 5: rain
    # 6: snow
    # 7: high_aerosol_extinction
    ncol = 8
    nlev = 3
    labels = [
        "clear_air",
        "mist",
        "fog",
        "dense_sea_fog",
        "ice_fog",
        "rain",
        "snow",
        "high_aerosol_extinction",
    ]
    p_sfc = np.array(
        [
            101_325.0,
            101_000.0,
            101_300.0,
            101_500.0,
            98_000.0,
            100_000.0,
            99_000.0,
            101_325.0,
        ]
    )
    t_sfc = np.array([288.0, 283.0, 281.0, 285.0, 248.0, 286.0, 270.0, 295.0])
    cc_sfc = np.array([0.0, 0.25, 0.90, 1.0, 0.85, 0.80, 0.95, 0.05])
    ql_sfc = np.array([0.0, 1.0e-5, 8.0e-5, 4.5e-4, 0.0, 1.0e-5, 0.0, 0.0])
    qi_sfc = np.array([0.0, 0.0, 0.0, 0.0, 2.0e-4, 0.0, 2.0e-5, 0.0])
    qr_sfc = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 3.0e-4, 0.0, 0.0])
    qs_sfc = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 2.5e-4, 0.0])
    aer_ext = _f64([0.0, 2.0e-4, 5.0e-5, 1.0e-4, 2.0e-5, 3.0e-5, 2.0e-5, 2.5e-3])

    p = _f64(np.vstack([0.85 * p_sfc, 0.95 * p_sfc, p_sfc]))
    t = _f64(np.vstack([t_sfc - 10.0, t_sfc - 3.0, t_sfc]))
    cc = _f64(np.vstack([np.zeros(ncol), 0.5 * cc_sfc, cc_sfc]))
    ql = _f64(np.vstack([np.zeros(ncol), 0.2 * ql_sfc, ql_sfc]))
    qi = _f64(np.vstack([np.zeros(ncol), 0.2 * qi_sfc, qi_sfc]))
    qr = _f64(np.vstack([np.zeros(ncol), 0.2 * qr_sfc, qr_sfc]))
    qs = _f64(np.vstack([np.zeros(ncol), 0.2 * qs_sfc, qs_sfc]))

    rsaswa10 = ctypes.c_double()
    rsaswb10 = ctypes.c_double()
    rsfua010 = ctypes.c_double()
    rsfua110 = ctypes.c_double()
    lib.cy49r1_get_radvis_ifsrad_coeffs_c(
        ctypes.byref(rsaswa10),
        ctypes.byref(rsaswb10),
        ctypes.byref(rsfua010),
        ctypes.byref(rsfua110),
    )

    obs_all = _f64(np.zeros(ncol))
    obs_aer = _f64(np.zeros(ncol))
    obs_cld = _f64(np.zeros(ncol))
    lib.cy49r1_radvis_obsfit_c(
        ncol,
        nlev,
        _ptr_f64(p),
        _ptr_f64(t),
        _ptr_f64(cc),
        _ptr_f64(ql),
        _ptr_f64(qi),
        _ptr_f64(qr),
        _ptr_f64(qs),
        _ptr_f64(aer_ext),
        _ptr_f64(obs_all),
        _ptr_f64(obs_aer),
        _ptr_f64(obs_cld),
    )

    ifs_all = _f64(np.zeros(ncol))
    ifs_aer = _f64(np.zeros(ncol))
    ifs_cld = _f64(np.zeros(ncol))
    lib.cy49r1_radvis_ifsrad_c(
        ncol,
        nlev,
        _ptr_f64(p),
        _ptr_f64(t),
        _ptr_f64(ql),
        _ptr_f64(qi),
        _ptr_f64(qr),
        _ptr_f64(qs),
        _ptr_f64(aer_ext),
        _ptr_f64(ifs_all),
        _ptr_f64(ifs_aer),
        _ptr_f64(ifs_cld),
    )

    return {
        "nlev": nlev,
        "ncol": ncol,
        "regimes": labels,
        "p": p.tolist(),
        "t": t.tolist(),
        "cc": cc.tolist(),
        "ql": ql.tolist(),
        "qi": qi.tolist(),
        "qr": qr.tolist(),
        "qs": qs.tolist(),
        "aer_ext": aer_ext.tolist(),
        "yoesrtcop_jsw10": {
            "rsaswa": float(rsaswa10.value),
            "rsaswb": float(rsaswb10.value),
            "rsfua0": float(rsfua010.value),
            "rsfua1": float(rsfua110.value),
        },
        "golden": {
            "obsfit": {
                "pvisall": obs_all.tolist(),
                "pvisaer": obs_aer.tolist(),
                "pviscld": obs_cld.tolist(),
            },
            "ifsrad": {
                "pvisall": ifs_all.tolist(),
                "pvisaer": ifs_aer.tolist(),
                "pviscld": ifs_cld.tolist(),
            },
        },
    }


def _build_cldpp_cases(lib: ctypes.CDLL) -> dict[str, Any]:
    # 6 columns x 9 levels spanning high (zeta < 0.45), mid (0.45 <= zeta <= 0.80), low (zeta > 0.80):
    # 0: clear sky
    # 1: separated multi-layer clouds (high + mid + low separated by clear layers)
    # 2: continuous frontal deck
    # 3: overcast mid-level layer (1.0) + partial high/low
    # 4: boundary clouds straddling RETAHB=0.45 and RETAMB=0.80
    # 5: patchy cirrus + shallow marine cumulus at high latitude
    nlev = 9
    ncol = 6
    p_half_1d = np.array(
        [
            0.0,
            12_000.0,
            24_000.0,
            38_000.0,
            52_000.0,
            68_000.0,
            80_000.0,
            89_000.0,
            96_000.0,
            101_325.0,
        ],
        dtype=np.float64,
    )
    p_full_1d = 0.5 * (p_half_1d[:-1] + p_half_1d[1:])
    paph = _f64(np.repeat(p_half_1d[:, None], ncol, axis=1))
    pap = _f64(np.repeat(p_full_1d[:, None], ncol, axis=1))
    t_1d = np.array(
        [210.0, 224.0, 242.0, 258.0, 270.0, 278.0, 284.0, 289.0, 293.0],
        dtype=np.float64,
    )
    t = _f64(np.repeat(t_1d[:, None], ncol, axis=1))

    pa = _f64(
        [
            [0.0, 0.35, 0.20, 0.40, 0.60, 0.30],
            [0.0, 0.55, 0.45, 0.30, 0.50, 0.20],
            [0.0, 0.00, 0.70, 0.00, 0.35, 0.00],
            [0.0, 0.60, 0.85, 1.00, 0.25, 0.15],
            [0.0, 0.40, 0.90, 0.75, 0.55, 0.00],
            [0.0, 0.00, 0.80, 0.00, 0.45, 0.10],
            [0.0, 0.50, 0.65, 0.45, 0.30, 0.40],
            [0.0, 0.70, 0.50, 0.60, 0.20, 0.55],
            [0.0, 0.25, 0.30, 0.20, 0.10, 0.35],
        ]
    )
    pl = _f64(np.where(pap > 60_000.0, 8.0e-5 * pa, 1.0e-5 * pa))
    pi = _f64(np.where(pap <= 60_000.0, 4.0e-5 * pa, 0.0))
    lat_rad = _f64([-1.25, -0.70, 0.0, 0.45, 0.95, 1.35])
    lon_rad = _f64([0.0, 0.5, 1.0, 1.5, 2.0, 2.5])

    def run_cldpp(
        lusepre2017: int, nmcica: int, ndecolat: int, ioverlap: int
    ) -> dict[str, Any]:
        pch = _f64(np.zeros(ncol))
        pcl = _f64(np.zeros(ncol))
        pcm = _f64(np.zeros(ncol))
        pct = _f64(np.zeros(ncol))
        pclc = _f64(np.zeros((nlev, ncol)))
        pqiwp = _f64(np.zeros((nlev, ncol)))
        pqlwp = _f64(np.zeros((nlev, ncol)))
        lib.cy49r1_cldpp_c(
            ncol,
            nlev,
            lusepre2017,
            nmcica,
            ndecolat,
            ioverlap,
            _ptr_f64(paph),
            _ptr_f64(pap),
            _ptr_f64(pa),
            _ptr_f64(pl),
            _ptr_f64(pi),
            _ptr_f64(t),
            _ptr_f64(lat_rad),
            _ptr_f64(lon_rad),
            _ptr_f64(pch),
            _ptr_f64(pcl),
            _ptr_f64(pcm),
            _ptr_f64(pct),
            _ptr_f64(pclc),
            _ptr_f64(pqiwp),
            _ptr_f64(pqlwp),
        )
        return {
            "pct": pct.tolist(),
            "pch": pch.tolist(),
            "pcm": pcm.tolist(),
            "pcl": pcl.tolist(),
        }

    golden: dict[str, Any] = {
        "pre2017_max_ran": run_cldpp(1, 0, 2, 0),
        "ecrad_max_ran": run_cldpp(0, 0, 2, 0),
    }
    for ndecolat in (0, 1, 2):
        golden[f"ecrad_exp_ran_ndecolat_{ndecolat}"] = run_cldpp(0, 0, ndecolat, 1)
        golden[f"ecrad_exp_exp_ndecolat_{ndecolat}"] = run_cldpp(0, 0, ndecolat, 2)

    sin_lat = _f64(np.sin(lat_rad))
    decorr_golden: dict[str, dict[str, list[float]]] = {}
    for ndecolat in (0, 1, 2):
        edges_km = _f64(np.zeros(ncol))
        water_km = _f64(np.zeros(ncol))
        lib.cy49r1_cloud_overlap_decorr_len_c(
            ncol, ndecolat, _ptr_f64(sin_lat), _ptr_f64(edges_km), _ptr_f64(water_km)
        )
        decorr_golden[f"ndecolat_{ndecolat}"] = {
            "edges_km": edges_km.tolist(),
            "water_km": water_km.tolist(),
        }

    return {
        "nlev": nlev,
        "ncol": ncol,
        "paph": paph.tolist(),
        "pap": pap.tolist(),
        "pa": pa.tolist(),
        "pl": pl.tolist(),
        "pi": pi.tolist(),
        "t": t.tolist(),
        "lat_rad": lat_rad.tolist(),
        "sin_lat": sin_lat.tolist(),
        "decorr_len_golden": decorr_golden,
        "golden": golden,
    }


def _build_diag_clouds_cases(lib: ctypes.CDLL) -> dict[str, Any]:
    # Part A: cloud base, aviation ceiling, 0C/-10C levels, 0C/1C wet-bulb levels (6 cols x 10 levels)
    nlev = 10
    ncol = 6
    njkt2, njkt4, njkt5, njkt6 = 2, 7, 5, 6

    p_half_1d = np.array(
        [
            4_000.0,
            12_000.0,
            22_000.0,
            34_000.0,
            48_000.0,
            62_000.0,
            75_000.0,
            86_000.0,
            94_000.0,
            98_500.0,
            101_325.0,
        ],
        dtype=np.float64,
    )
    p_full_1d = 0.5 * (p_half_1d[:-1] + p_half_1d[1:])
    z_half_1d = np.array(
        [
            22_000.0,
            15_000.0,
            11_200.0,
            8_200.0,
            5_800.0,
            3_900.0,
            2_400.0,
            1_350.0,
            650.0,
            240.0,
            0.0,
        ],
        dtype=np.float64,
    )
    z_full_1d = 0.5 * (z_half_1d[:-1] + z_half_1d[1:])

    paph = _f64(np.repeat(p_half_1d[:, None], ncol, axis=1))
    pap = _f64(np.repeat(p_full_1d[:, None], ncol, axis=1))
    pgeoh = _f64(np.repeat((z_half_1d * RG)[:, None], ncol, axis=1))
    pgeo = _f64(np.repeat((z_full_1d * RG)[:, None], ncol, axis=1))

    # Profiles (level 0=TOA .. level 9=lowest model level):
    # 0: warm tropical convective (LDCUM=1, KCBOT=8, KCTOP=3, deep crossing 0C & -10C)
    # 1: mid-lat frontal (LDCUM=0, stratiform base + ceiling >= 0.5)
    # 2: polar sub-freezing (T <= 270 K everywhere -> P0DEGL=0, PM10DEGL crossing)
    # 3: clear dry column (no cloud -> RBASE0 = 25000 m)
    # 4: shallow marine fog/stratus (cloud at JK=9=KLEV-1)
    # 5: melting-layer isothermal near 0C/1C wet bulb
    t_sfc = np.array([300.0, 286.0, 268.0, 294.0, 281.0, 275.5])
    lapse = np.array([0.0064, 0.0065, 0.0055, 0.0075, 0.0060, 0.0045])
    pt = np.maximum(205.0, t_sfc[None, :] - lapse[None, :] * z_full_1d[:, None])
    pt[-1, 5] = 276.0
    pt[-2, 5] = 274.2
    pt[-3, 5] = 272.5
    pt[-4, 5] = 269.0
    pt = _f64(pt)

    rh_cols = np.array(
        [
            [0.2, 0.3, 0.6, 0.85, 0.90, 0.92, 0.95, 0.88, 0.82, 0.80],
            [0.1, 0.2, 0.3, 0.50, 0.85, 0.95, 0.96, 0.90, 0.70, 0.65],
            [0.2, 0.3, 0.5, 0.75, 0.88, 0.90, 0.85, 0.75, 0.65, 0.60],
            [0.05, 0.05, 0.1, 0.15, 0.20, 0.25, 0.30, 0.35, 0.35, 0.30],
            [0.1, 0.1, 0.15, 0.20, 0.25, 0.30, 0.45, 0.80, 0.98, 0.99],
            [0.1, 0.2, 0.3, 0.55, 0.75, 0.90, 0.96, 0.97, 0.94, 0.92],
        ],
        dtype=np.float64,
    ).T
    es = 611.21 * np.exp(17.502 * (pt - 273.16) / (pt - 32.19))
    pq = _f64(
        np.clip(
            rh_cols * 0.62198 * es / np.maximum(pap - 0.378 * es, 100.0), 1e-6, 0.03
        )
    )

    pa = _f64(
        [
            [0.0, 0.0, 0.10, 0.00, 0.00, 0.00],
            [0.0, 0.0, 0.20, 0.00, 0.00, 0.00],
            [0.35, 0.0, 0.40, 0.00, 0.00, 0.00],
            [0.65, 0.15, 0.55, 0.00, 0.00, 0.00],
            [0.70, 0.45, 0.70, 0.00, 0.00, 0.25],
            [0.60, 0.80, 0.50, 0.00, 0.00, 0.60],
            [0.30, 0.85, 0.10, 0.00, 0.00, 0.75],
            [0.15, 0.40, 0.00, 0.00, 0.10, 0.55],
            [0.02, 0.05, 0.00, 0.00, 0.90, 0.20],
            [0.00, 0.00, 0.00, 0.00, 0.95, 0.05],
        ]
    )
    pl = _f64(np.where(pt > 268.0, 4.0e-5 * pa, 0.0))
    pi = _f64(np.where(pt <= 268.0, 2.5e-5 * pa, 0.0))

    ldcum = _i32([1, 0, 0, 0, 0, 1])
    kcbot = _i32([9, 7, 6, 9, 9, 8])  # 1-based Fortran indices
    kctop = _i32([3, 5, 4, 8, 8, 5])

    zeros_flux = _f64(np.zeros((nlev + 1, ncol)))
    zeros_col = _f64(np.zeros(ncol))
    pcbase = _f64(np.zeros(ncol))
    pcbasea = _f64(np.zeros(ncol))
    pctopc = _f64(np.zeros(ncol))
    p0degl = _f64(np.zeros(ncol))
    pm10degl = _f64(np.zeros(ncol))
    pconvind = _f64(np.zeros((2, ncol)))
    pprectype_a = _f64(np.zeros(ncol))
    pfzra_a = _f64(np.zeros(ncol))
    pztwetb = _f64(np.zeros((2, ncol)))

    lib.cy49r1_diag_clouds_c(
        ncol,
        nlev,
        1,
        njkt2,
        njkt4,
        njkt5,
        njkt6,
        _ptr_i32(ldcum),
        _ptr_i32(kcbot),
        _ptr_i32(kctop),
        _ptr_f64(pap),
        _ptr_f64(paph),
        _ptr_f64(pgeo),
        _ptr_f64(pgeoh),
        _ptr_f64(pt),
        _ptr_f64(pq),
        _ptr_f64(pl),
        _ptr_f64(pi),
        _ptr_f64(pa),
        _ptr_f64(zeros_flux),
        _ptr_f64(zeros_flux),
        _ptr_f64(zeros_flux),
        _ptr_f64(zeros_flux),
        _ptr_f64(zeros_col),
        _ptr_f64(t_sfc),
        _ptr_f64(t_sfc - 2.0),
        _ptr_f64(pcbase),
        _ptr_f64(pcbasea),
        _ptr_f64(pctopc),
        _ptr_f64(p0degl),
        _ptr_f64(pm10degl),
        _ptr_f64(pconvind),
        _ptr_f64(pprectype_a),
        _ptr_f64(pfzra_a),
        _ptr_f64(pztwetb),
    )

    # Part B: WMO 4.201 precipitation type across all branches (12 points, minimal nlev=3)
    p_ncol = 12
    p_nlev = 3
    p_pap = _f64(
        np.repeat(np.array([[50_000.0], [85_000.0], [99_000.0]]), p_ncol, axis=1)
    )
    p_paph = _f64(
        np.repeat(
            np.array([[40_000.0], [70_000.0], [92_000.0], [101_325.0]]), p_ncol, axis=1
        )
    )
    p_pgeo = _f64(
        np.repeat(
            np.array([[5_500.0 * RG], [1_500.0 * RG], [100.0 * RG]]), p_ncol, axis=1
        )
    )
    p_pgeoh = _f64(
        np.repeat(
            np.array([[7_000.0 * RG], [3_000.0 * RG], [700.0 * RG], [0.0]]),
            p_ncol,
            axis=1,
        )
    )
    p_pt = _f64(np.full((p_nlev, p_ncol), 275.0))
    p_pq = _f64(np.full((p_nlev, p_ncol), 0.004))
    p_zero3 = _f64(np.zeros((p_nlev, p_ncol)))

    pfplcl = np.zeros((p_nlev + 1, p_ncol), dtype=np.float64)
    pfplcn = np.zeros((p_nlev + 1, p_ncol), dtype=np.float64)
    pfplsl = np.zeros((p_nlev + 1, p_ncol), dtype=np.float64)
    pfplsn = np.zeros((p_nlev + 1, p_ncol), dtype=np.float64)

    # 0: no precip (0)
    # 1: T>0, rainfrac>0.8 -> rain (1)
    # 2: T>0, 0.2<rainfrac<=0.8 -> sleet (7)
    # 3: T>0, rainfrac<=0.2 -> wet snow (6)
    # 4: T<=0, toprfz<0.01, rainfrac<0.01 -> dry snow (5)
    # 5: T<=0, toprfz<0.01, 0.01<=rainfrac<0.5 -> dry snow (5)
    # 6: T<=0, toprfz<0.01, rainfrac>=0.5 -> freezing drizzle (12)
    # 7: T<=0, 0.01<=toprfz<0.2, rainfrac>=0.5 -> freezing rain (3)
    # 8: T<=0, 0.2<=toprfz<0.8, rainfrac<=0.5 -> ice pellets (8)
    # 9: T<=0, 0.2<=toprfz<0.8, rainfrac>0.5 -> freezing rain (3)
    # 10: T<=0, toprfz>=0.8, rainfrac<=0.5 -> ice pellets (8)
    # 11: T<=0, toprfz>=0.8, rainfrac>0.5 -> freezing rain (3)
    pfplsl[-1, :] = np.array(
        [2e-11, 9e-4, 5e-4, 1e-4, 0.0, 2e-4, 6e-4, 7e-4, 4e-4, 8e-4, 3e-4, 9e-4]
    )
    pfplcl[-1, :] = np.array(
        [0.0, 1e-4, 0.0, 0.0, 0.0, 0.0, 1e-4, 0.0, 0.0, 1e-4, 0.0, 0.0]
    )
    pfplsn[-1, :] = np.array(
        [2e-11, 5e-5, 5e-4, 8e-4, 9e-4, 7e-4, 2e-4, 3e-4, 6e-4, 1e-4, 7e-4, 1e-4]
    )
    pfplcn[-1, :] = np.array(
        [0.0, 0.0, 0.0, 1e-4, 1e-4, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    )
    pfplcl = _f64(pfplcl)
    pfplcn = _f64(pfplcn)
    pfplsl = _f64(pfplsl)
    pfplsn = _f64(pfplsn)

    prainfrac_toprfz = _f64(
        [0.0, 0.9, 0.5, 0.1, 0.0, 0.005, 0.005, 0.10, 0.45, 0.55, 0.90, 0.95]
    )
    p2t = _f64(
        [
            280.0,
            278.0,
            274.5,
            273.8,
            268.0,
            271.0,
            270.0,
            271.5,
            269.0,
            271.0,
            267.0,
            270.5,
        ]
    )
    p2d = _f64(p2t - 1.5)

    p_ldcum = _i32(np.zeros(p_ncol))
    p_kidx = _i32(np.ones(p_ncol))
    p_cbase = _f64(np.zeros(p_ncol))
    p_cbasea = _f64(np.zeros(p_ncol))
    p_ctopc = _f64(np.zeros(p_ncol))
    p_0degl = _f64(np.zeros(p_ncol))
    p_m10degl = _f64(np.zeros(p_ncol))
    p_convind = _f64(np.zeros((2, p_ncol)))
    pprectype_b = _f64(np.zeros(p_ncol))
    pfzra_b = _f64(np.zeros(p_ncol))
    p_ztwetb = _f64(np.zeros((2, p_ncol)))

    lib.cy49r1_diag_clouds_c(
        p_ncol,
        p_nlev,
        0,
        1,
        2,
        2,
        2,
        _ptr_i32(p_ldcum),
        _ptr_i32(p_kidx),
        _ptr_i32(p_kidx),
        _ptr_f64(p_pap),
        _ptr_f64(p_paph),
        _ptr_f64(p_pgeo),
        _ptr_f64(p_pgeoh),
        _ptr_f64(p_pt),
        _ptr_f64(p_pq),
        _ptr_f64(p_zero3),
        _ptr_f64(p_zero3),
        _ptr_f64(p_zero3),
        _ptr_f64(pfplcl),
        _ptr_f64(pfplcn),
        _ptr_f64(pfplsl),
        _ptr_f64(pfplsn),
        _ptr_f64(prainfrac_toprfz),
        _ptr_f64(p2t),
        _ptr_f64(p2d),
        _ptr_f64(p_cbase),
        _ptr_f64(p_cbasea),
        _ptr_f64(p_ctopc),
        _ptr_f64(p_0degl),
        _ptr_f64(p_m10degl),
        _ptr_f64(p_convind),
        _ptr_f64(pprectype_b),
        _ptr_f64(pfzra_b),
        _ptr_f64(p_ztwetb),
    )

    return {
        "levels_and_base": {
            "nlev": nlev,
            "ncol": ncol,
            "njkt2_0idx": njkt2 - 1,
            "ldcum": ldcum.tolist(),
            "kcbot_0idx": (kcbot - 1).tolist(),
            "kctop_0idx": (kctop - 1).tolist(),
            "pap": pap.tolist(),
            "paph": paph.tolist(),
            "pgeo": pgeo.tolist(),
            "pgeoh": pgeoh.tolist(),
            "pt": pt.tolist(),
            "pq": pq.tolist(),
            "pl": pl.tolist(),
            "pi": pi.tolist(),
            "pa": pa.tolist(),
            "golden": {
                "pcbase": pcbase.tolist(),
                "pcbasea": pcbasea.tolist(),
                "pctopc": pctopc.tolist(),
                "p0degl": p0degl.tolist(),
                "pm10degl": pm10degl.tolist(),
                "pztwetb_0c": pztwetb[0].tolist(),
                "pztwetb_1c": pztwetb[1].tolist(),
            },
        },
        "precip_type": {
            "ncol": p_ncol,
            "pfplcl_sfc": pfplcl[-1].tolist(),
            "pfplcn_sfc": pfplcn[-1].tolist(),
            "pfplsl_sfc": pfplsl[-1].tolist(),
            "pfplsn_sfc": pfplsn[-1].tolist(),
            "prainfrac_toprfz": prainfrac_toprfz.tolist(),
            "p2t": p2t.tolist(),
            "p2d": p2d.tolist(),
            "golden": {
                "pprectype": [int(round(v)) for v in pprectype_b.tolist()],
                "pfzra": pfzra_b.tolist(),
            },
        },
    }


def _build_aer_ssalt_cases(lib: ctypes.CDLL) -> dict[str, Any]:
    # 6 surface points:
    # 0: open ocean moderate wind
    # 1: open ocean gale wind, warm tropical SST
    # 2: polar ocean partial sea ice
    # 3: freshwater lake (lsm=0, lake=0.8 -> 0)
    # 4: coastal fractional lsm (0 < lsm < 1 -> ZOCEA != 1 -> 0)
    # 5: pure land (lsm=1 -> 0)
    ncol = 6
    pci = _f64([0.0, 0.0, 0.6, 0.0, 0.0, 0.0])
    plsm = _f64([0.0, 0.0, 0.0, 0.0, 0.3, 1.0])
    pclk = _f64([0.0, 0.0, 0.0, 0.8, 0.0, 0.0])
    pwind = _f64([8.5, 20.0, 12.0, 10.0, 10.0, 15.0])
    psst = _f64([292.0, 302.0, 273.5, 288.0, 290.0, 295.0])
    prh = _f64([0.80, 0.85, 0.75, 0.70, 0.80, 0.50])

    constants: dict[str, Any] = {}
    golden: dict[str, Any] = {}
    for rh80_flag, mode_label in ((1, "rh80_true"), (0, "rh80_false")):
        zssflx3 = _f64(np.zeros(3))
        rss_rh80 = ctypes.c_double()
        rss_dry = ctypes.c_double()
        lib.cy49r1_get_ssalt_constants_c(
            rh80_flag, _ptr_f64(zssflx3), ctypes.byref(rss_rh80), ctypes.byref(rss_dry)
        )
        constants[mode_label] = {
            "zssflx3": zssflx3.tolist(),
            "rss_rh80_massfac": float(rss_rh80.value),
            "rss_dry_massfac": float(rss_dry.value),
        }

        mode_out: dict[str, list[list[float]]] = {}
        for scheme_id, scheme_name in (
            (0, "gong"),
            (1, "grythe2014"),
            (2, "albert2016"),
        ):
            pflxss = _f64(np.zeros((3, ncol)))
            lib.cy49r1_aer_ssalt_c(
                ncol,
                scheme_id,
                rh80_flag,
                _ptr_f64(pci),
                _ptr_f64(plsm),
                _ptr_f64(pclk),
                _ptr_f64(pwind),
                _ptr_f64(psst),
                _ptr_f64(prh),
                _ptr_f64(pflxss),
            )
            mode_out[scheme_name] = pflxss.tolist()
        golden[mode_label] = mode_out

    return {
        "ncol": ncol,
        "pci": pci.tolist(),
        "plsm": plsm.tolist(),
        "pclk": pclk.tolist(),
        "pwind": pwind.tolist(),
        "psst": psst.tolist(),
        "prh": prh.tolist(),
        "constants": constants,
        "golden": golden,
    }


def _build_aer_rad_cases(lib: ctypes.CDLL) -> dict[str, Any]:
    # 11 standard IFS aerosol species:
    # 0..2: ss1, ss2, ss3
    # 3..5: dd1, dd2, dd3
    # 6..7: om_phil, om_phob
    # 8..9: bc_phil, bc_phob
    # 10:   su (SO4)
    # 4 columns x 4 levels covering low RH (~15%), moderate RH (~55%), high RH (~82%), very high RH (~92%):
    nlev = 4
    ncol = 4
    nspec = 11
    species_names = [
        "ss1",
        "ss2",
        "ss3",
        "dd1",
        "dd2",
        "dd3",
        "om_phil",
        "om_phob",
        "bc_phil",
        "bc_phob",
        "su",
    ]
    p_half_1d = np.array(
        [20_000.0, 50_000.0, 80_000.0, 95_000.0, 101_325.0], dtype=np.float64
    )
    p_full_1d = 0.5 * (p_half_1d[:-1] + p_half_1d[1:])
    paph = _f64(np.repeat(p_half_1d[:, None], ncol, axis=1))
    pap = _f64(np.repeat(p_full_1d[:, None], ncol, axis=1))
    pt = _f64(
        [
            [235.0, 240.0, 242.0, 238.0],
            [268.0, 272.0, 275.0, 270.0],
            [284.0, 287.0, 290.0, 286.0],
            [291.0, 294.0, 297.0, 293.0],
        ]
    )

    # Target RH across columns/levels (~15%, ~55%, ~82%, ~92%) using KFLAG=2 liquid/ice formula
    rh_target = np.array(
        [
            [0.15, 0.35, 0.65, 0.90],
            [0.15, 0.55, 0.82, 0.92],
            [0.15, 0.55, 0.82, 0.93],
            [0.15, 0.55, 0.82, 0.92],
        ],
        dtype=np.float64,
    )
    es_w = 611.21 * np.exp(17.502 * (pt - 273.16) / (pt - 32.19))
    es_i = 611.21 * np.exp(22.587 * (pt - 273.16) / (pt + 0.7))
    alfa = np.clip((pt - 250.16) / 23.0, 0.0, 1.0)
    es = alfa * es_w + (1.0 - alfa) * es_i
    qs = np.minimum(es / pap, 0.5)
    qs = qs / (1.0 - (461.51 / 287.058 - 1.0) * qs)
    pq = _f64(rh_target * qs)

    paero = np.zeros((nspec, nlev, ncol), dtype=np.float64)
    # Col 0: desert dust + hydrophobic BC/OM (low RH)
    paero[3, :, 0] = [1e-9, 5e-9, 2e-8, 3e-8]
    paero[4, :, 0] = [2e-9, 1e-8, 4e-8, 6e-8]
    paero[5, :, 0] = [5e-10, 5e-9, 3e-8, 5e-8]
    paero[7, :, 0] = [1e-10, 5e-10, 2e-9, 4e-9]
    paero[9, :, 0] = [5e-11, 2e-10, 1e-9, 2e-9]

    # Col 1: marine sea salt + sulfate (moderate RH)
    paero[0, :, 1] = [1e-10, 1e-9, 5e-9, 8e-9]
    paero[1, :, 1] = [5e-10, 5e-9, 3e-8, 5e-8]
    paero[2, :, 1] = [1e-10, 2e-9, 2e-8, 4e-8]
    paero[10, :, 1] = [5e-10, 2e-9, 6e-9, 1e-8]

    # Col 2: polluted urban/biomass (OM phil/phob + BC phil/phob + SU, high RH 82%)
    paero[6, :, 2] = [1e-9, 5e-9, 1.5e-8, 2.5e-8]
    paero[7, :, 2] = [5e-10, 2e-9, 8e-9, 1.2e-8]
    paero[8, :, 2] = [2e-10, 1e-9, 4e-9, 6e-9]
    paero[9, :, 2] = [1e-10, 5e-10, 2e-9, 3e-9]
    paero[10, :, 2] = [1e-9, 4e-9, 1.2e-8, 2.0e-8]

    # Col 3: all 11 species active at high RH (~92%)
    for s in range(nspec):
        paero[s, :, 3] = np.array([2e-10, 1e-9, 4e-9, 8e-9]) * (1.0 + 0.25 * s)
    paero = _f64(paero)

    golden: dict[str, Any] = {}
    for rh80_flag, mode_label in ((1, "rh80_true"), (0, "rh80_false")):
        ptauaer = _f64(np.zeros((nlev, 8, ncol)))
        pomgaer = _f64(np.zeros((nlev, 8, ncol)))
        pasyaer = _f64(np.zeros((nlev, 8, ncol)))
        lib.cy49r1_aer_rad_c(
            ncol,
            nlev,
            rh80_flag,
            _ptr_f64(pap),
            _ptr_f64(paph),
            _ptr_f64(pq),
            _ptr_f64(pt),
            _ptr_f64(paero),
            _ptr_f64(ptauaer),
            _ptr_f64(pomgaer),
            _ptr_f64(pasyaer),
        )
        # Types 0..4 correspond to IFS ITYP 1..5 (SS, DD, OM, BC, SU).
        tau5 = ptauaer[:, :5, :]
        omg5 = pomgaer[:, :5, :]
        asy5 = pasyaer[:, :5, :]
        total_tau = np.sum(tau5, axis=1)
        total_omg_num = np.sum(tau5 * omg5, axis=1)
        total_asy_num = np.sum(tau5 * omg5 * asy5, axis=1)
        total_ssa = np.where(
            total_tau > 0.0, total_omg_num / np.maximum(total_tau, 1e-30), 0.0
        )
        total_asy = np.where(
            total_omg_num > 0.0, total_asy_num / np.maximum(total_omg_num, 1e-30), 0.0
        )
        golden[mode_label] = {
            "ptauaer_types": tau5.tolist(),
            "pomgaer_types": omg5.tolist(),
            "pasyaer_types": asy5.tolist(),
            "layer_aod_550": total_tau.tolist(),
            "layer_ssa_550": total_ssa.tolist(),
            "layer_asy_550": total_asy.tolist(),
            "total_aod_550": np.sum(total_tau, axis=0).tolist(),
        }

    return {
        "nlev": nlev,
        "ncol": ncol,
        "species_names": species_names,
        "pap": pap.tolist(),
        "paph": paph.tolist(),
        "pq": pq.tolist(),
        "pt": pt.tolist(),
        "paero": paero.tolist(),
        "golden": golden,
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

    tmp_path = pathlib.Path(tempfile.mkdtemp(prefix="cy49r1_clouds_aerosol_build_"))
    try:
        if args.openifs_root is not None:
            openifs_root = args.openifs_root.resolve()
        else:
            openifs_root = tmp_path / "openifs_src"
            fetch_upstream_tree(openifs_root)

        so_path = _compile_cy49r1_clouds_aerosol_shared(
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
                    "RADVIS,SUSRTCOP,CLDPP,CLOUD_OVERLAP_DECORR_LEN,"
                    "DIAG_CLOUDS,AER_SSALT,AER_SSALT_GRYTHE,AER_SSALT_ALBERT,"
                    "SU_AERP,AER_RAD,SU_AEROP"
                ),
                "compiler_or_env": args.compiler_env,
                "generated_by": "tools/golden_drivers/gen_openifs_cy49r1_clouds_aerosol.py",
            },
            "cases": {
                "radvis": _build_radvis_cases(lib),
                "cldpp": _build_cldpp_cases(lib),
                "diag_clouds": _build_diag_clouds_cases(lib),
                "aer_ssalt": _build_aer_ssalt_cases(lib),
                "aer_rad": _build_aer_rad_cases(lib),
            },
        }

        write_golden_fixture(
            args.out_dir / "openifs_cy49r1_physics_clouds_aerosol_v1.json",
            payload,
            repo_root=REPO_ROOT,
        )
    finally:
        shutil.rmtree(tmp_path, ignore_errors=True)


if __name__ == "__main__":
    main()
