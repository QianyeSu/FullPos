#!/usr/bin/env python3
"""Generate version-pinned official OpenIFS CY49R1 Gravity Wave Drag Golden fixtures.

Compiles unmodified ECMWF OpenIFS CY49R1 Subgrid Orographic (SUGWD, GWSETUP,
GWPROFIL, GWDRAG) and Spectral Non-Orographic (SUGWWMS, GWDRAG_WMS,
GWDRAG_WMSS) Fortran routines together with
``openifs_cy49r1_gravity_wave_shim.F90`` inside a temporary build directory,
executes all diagnostic cases, and emits
``tests/fixtures/golden/openifs_cy49r1_physics_gravity_wave_v1.json``.
"""

from __future__ import annotations

import argparse
import ctypes
import math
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
SHIM_PATH = DRIVER_DIR / "openifs_cy49r1_gravity_wave_shim.F90"
INCLUDE_CY49R1_DIR = DRIVER_DIR / "include_cy49r1"
DEFAULT_OUT_DIR = REPO_ROOT / "tests" / "fixtures" / "golden"

UPSTREAM_PARKIND = "ifs-source/contrib/fiat/src/parkind/parkind1.F90"

UPSTREAM_MODULE_SRCS: tuple[str, ...] = (
    "ifs-source/arpifs/module/yomdyncore.F90",
    "ifs-source/arpifs/module/yomcst.F90",
    "ifs-source/arpifs/module/yomsta.F90",
    "ifs-source/arpifs/module/yomdimv.F90",
    "ifs-source/arpifs/module/yomct0.F90",
    "ifs-source/arpifs/module/yoephli.F90",
    "ifs-source/arpifs/module/yoephy.F90",
    "ifs-source/arpifs/module/yoegwd.F90",
    "ifs-source/arpifs/module/yoegwwms.F90",
)

UPSTREAM_PHYSICS_SRCS: tuple[str, ...] = (
    "ifs-source/arpifs/phys_ec/sugwd.F90",
    "ifs-source/arpifs/phys_ec/gwsetup.F90",
    "ifs-source/arpifs/phys_ec/gwprofil.F90",
    "ifs-source/arpifs/phys_ec/gwdrag.F90",
    "ifs-source/arpifs/phys_ec/sugwwms.F90",
    "ifs-source/arpifs/phys_ec/gwdrag_wms.F90",
    "ifs-source/arpifs/phys_ec/gwdrag_wmss.F90",
)

UPSTREAM_HEADERS: tuple[str, ...] = (
    "ifs-source/arpifs/function/fcttrm.func.h",
    "ifs-source/arpifs/namelist/namgwd.nam.h",
    "ifs-source/arpifs/namelist/namgwwms.nam.h",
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

_GWSETUP_INTFB_H = """\
INTERFACE
SUBROUTINE GWSETUP(YDEGWD, KIDIA, KFDIA, KLON, KLEV, LDGWD, &
  & KKCRITH, KCRIT, KKENVH, KKNU, KKNU2, &
  & PAPHM1, PAPM1, PUM1, PVM1, PTM1, PGEOM1, PHSTD, &
  & PRHO, PRI, PSTAB, PTAU, PVPH, PPSI, PZDEP, PULOW, PVLOW, &
  & PTHETA, PGAMMA, PNU, PD1, PD2, PDMOD)
  USE PARKIND1, ONLY : JPIM, JPRB
  USE YOEGWD, ONLY : TEGWD
  TYPE(TEGWD), INTENT(INOUT) :: YDEGWD
  INTEGER(KIND=JPIM), INTENT(IN) :: KLON, KLEV, KIDIA, KFDIA
  LOGICAL, INTENT(IN) :: LDGWD(KLON)
  INTEGER(KIND=JPIM), INTENT(OUT) :: KKCRITH(KLON), KCRIT(KLON), KKENVH(KLON)
  INTEGER(KIND=JPIM), INTENT(OUT) :: KKNU(KLON), KKNU2(KLON)
  REAL(KIND=JPRB), INTENT(IN) :: PAPHM1(KLON, 0:KLEV), PAPM1(KLON, KLEV)
  REAL(KIND=JPRB), INTENT(IN) :: PUM1(KLON, KLEV), PVM1(KLON, KLEV)
  REAL(KIND=JPRB), INTENT(IN) :: PTM1(KLON, KLEV), PGEOM1(KLON, KLEV), PHSTD(KLON)
  REAL(KIND=JPRB), INTENT(OUT) :: PRHO(KLON, KLEV+1), PRI(KLON, KLEV+1)
  REAL(KIND=JPRB), INTENT(OUT) :: PSTAB(KLON, KLEV+1), PTAU(KLON, KLEV+1)
  REAL(KIND=JPRB), INTENT(OUT) :: PVPH(KLON, KLEV+1), PPSI(KLON, KLEV+1)
  REAL(KIND=JPRB), INTENT(OUT) :: PZDEP(KLON, KLEV)
  REAL(KIND=JPRB), INTENT(OUT) :: PULOW(KLON), PVLOW(KLON)
  REAL(KIND=JPRB), INTENT(IN) :: PTHETA(KLON)
  REAL(KIND=JPRB), INTENT(INOUT) :: PGAMMA(KLON)
  REAL(KIND=JPRB), INTENT(OUT) :: PNU(KLON), PD1(KLON), PD2(KLON), PDMOD(KLON)
END SUBROUTINE GWSETUP
END INTERFACE
"""

_GWPROFIL_INTFB_H = """\
INTERFACE
SUBROUTINE GWPROFIL(YDEPHLI, YDEGWD, KIDIA, KFDIA, KLON, KLEV, LDGWD, &
  & KKCRITH, KCRIT, KKENVH, KKNU, KKNU2, &
  & PAPHM1, PRHO, PSTAB, PVPH, PRI, PTAU, PDMOD, PSIG, PHSTD)
  USE PARKIND1, ONLY : JPIM, JPRB
  USE YOEGWD, ONLY : TEGWD
  USE YOEPHLI, ONLY : TEPHLI
  TYPE(TEPHLI), INTENT(INOUT) :: YDEPHLI
  TYPE(TEGWD), INTENT(INOUT) :: YDEGWD
  INTEGER(KIND=JPIM), INTENT(IN) :: KLON, KLEV, KIDIA, KFDIA
  LOGICAL, INTENT(IN) :: LDGWD(KLON)
  INTEGER(KIND=JPIM), INTENT(IN) :: KKCRITH(KLON), KCRIT(KLON), KKENVH(KLON)
  INTEGER(KIND=JPIM), INTENT(IN) :: KKNU(KLON), KKNU2(KLON)
  REAL(KIND=JPRB), INTENT(IN) :: PAPHM1(KLON, 0:KLEV)
  REAL(KIND=JPRB), INTENT(IN) :: PRHO(KLON, KLEV+1), PSTAB(KLON, KLEV+1)
  REAL(KIND=JPRB), INTENT(IN) :: PVPH(KLON, KLEV+1), PRI(KLON, KLEV+1)
  REAL(KIND=JPRB), INTENT(INOUT) :: PTAU(KLON, KLEV+1)
  REAL(KIND=JPRB), INTENT(IN) :: PDMOD(KLON), PSIG(KLON), PHSTD(KLON)
END SUBROUTINE GWPROFIL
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


def _compile_cy49r1_gwd_shared(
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
    stubs_src = build_dir / "cy49r1_gwd_stubs.F90"
    wrappers_src = build_dir / "cy49r1_gwd_wrappers.F90"
    stubs_src.write_text(stubs_src_text, encoding="utf-8")
    wrappers_src.write_text(wrappers_src_text, encoding="utf-8")

    gen_inc_dir = build_dir / "include"
    gen_inc_dir.mkdir(parents=True, exist_ok=True)
    for fname, body in (
        ("gwsetup.intfb.h", _GWSETUP_INTFB_H),
        ("gwprofil.intfb.h", _GWPROFIL_INTFB_H),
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

    so_path = build_dir / "libopenifs_cy49r1_gwd_golden.so"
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

    lib.cy49r1_gwd_init_constants_c.argtypes = [c_dp]
    lib.cy49r1_gwd_setup_levels_c.argtypes = [
        c_i,
        c_d,
        c_dp,
        c_dp,
        c_dp,
        c_dp,
        c_dp,
        c_dp,
        c_i,
        c_i,
        c_i,
        c_ip,
        c_dp,
        c_ip,
        c_dp,
        c_ip,
    ]
    lib.cy49r1_gwsetup_c.argtypes = [
        c_i,
        c_i,
        c_i,
        c_ip,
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
    ]
    lib.cy49r1_gwprofil_c.argtypes = [
        c_i,
        c_i,
        c_ip,
        c_ip,
        c_ip,
        c_ip,
        c_ip,
        c_ip,
        c_d,
        c_d,
        c_d,
        c_d,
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
    ]
    lib.cy49r1_gwdrag_c.argtypes = [
        c_i,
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
        c_d,
        c_d,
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
    lib.cy49r1_gwdrag_wms_c.argtypes = [
        c_i,
        c_i,
        c_i,
        c_i,
        c_d,
        c_d,
        c_d,
        c_d,
        c_d,
        c_i,
        c_i,
        c_i,
        c_d,
        c_d,
        c_d,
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
        c_dp,
    ]
    lib.cy49r1_gwdrag_wmss_c.argtypes = [
        c_i,
        c_i,
        c_i,
        c_d,
        c_d,
        c_d,
        c_i,
        c_i,
        c_d,
        c_d,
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
    ]
    return lib


def _f64(arr: Any) -> np.ndarray:
    return np.ascontiguousarray(arr, dtype=np.float64)


def _i32(arr: Any) -> np.ndarray:
    return np.ascontiguousarray(arr, dtype=np.int32)


def _ptr_f64(arr: np.ndarray) -> Any:
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double))


def _ptr_i32(arr: np.ndarray) -> Any:
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int))


def _std_atmosphere_temperature(p_pa: np.ndarray) -> np.ndarray:
    """Simple smooth standard-atmosphere temperature profile (K) vs pressure (Pa)."""
    ln_p = np.log(np.maximum(p_pa, 0.1))
    # Troposphere-like cooling up to ~200 hPa, stratosphere warming up to ~1 hPa, mesosphere cooling above.
    t_trop = 288.15 - 70.0 * np.clip(
        (np.log(101325.0) - ln_p) / np.log(101325.0 / 20000.0), 0.0, 1.0
    )
    strat_bump = 52.0 * np.exp(-(((ln_p - np.log(100.0)) / 1.8) ** 2))
    return np.maximum(195.0, t_trop + strat_bump)


def _hydrostatic_geopotential(p_half_1d: np.ndarray, t_full: np.ndarray) -> np.ndarray:
    """Compute hydrostatic full-level geopotential (m2 s-2) from p_half and T."""
    nlev, ncol = t_full.shape
    phi_half = np.zeros((nlev + 1, ncol), dtype=np.float64)
    phi_full = np.zeros((nlev, ncol), dtype=np.float64)
    for jk in range(nlev - 1, -1, -1):
        p_top = max(float(p_half_1d[jk]), 0.1)
        p_bot = float(p_half_1d[jk + 1])
        dphi = _RD * t_full[jk] * math.log(p_bot / p_top)
        phi_half[jk] = phi_half[jk + 1] + dphi
        phi_full[jk] = 0.5 * (phi_half[jk] + phi_half[jk + 1])
    return _f64(phi_full)


def _hybrid_grid_22() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return 22-level hybrid (pvah, pvbh, p_half_sfc, p_full_sfc) covering < 9.9 Pa to 101325 Pa."""
    p_half = np.array(
        [
            0.0,
            4.0,
            9.0,
            20.0,
            45.0,
            100.0,
            250.0,
            600.0,
            1400.0,
            3000.0,
            6000.0,
            11000.0,
            18000.0,
            28000.0,
            40000.0,
            53000.0,
            66000.0,
            77000.0,
            86000.0,
            93000.0,
            97500.0,
            100000.0,
            101325.0,
        ],
        dtype=np.float64,
    )
    # Pure pressure above ~60 hPa, smooth transition to pure sigma near surface.
    ps_ref = 101325.0
    pvbh = (np.maximum(0.0, p_half - 6000.0) / (ps_ref - 6000.0)) ** 1.35
    pvbh[-1] = 1.0
    pvah = np.maximum(0.0, p_half - ps_ref * pvbh)
    pvah[0] = 0.0
    pvah[-1] = 0.0
    p_half_sfc = _f64(pvah + ps_ref * pvbh)
    p_full_sfc = _f64(0.5 * (p_half_sfc[:-1] + p_half_sfc[1:]))
    return _f64(pvah), _f64(pvbh), p_half_sfc, p_full_sfc


def _spectral_grid_20() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return 20-level pressure grid (pvah, pvbh, p_half, p_full) from 0.5 Pa to 101325 Pa."""
    p_half = np.array(
        [
            0.5,
            2.0,
            5.0,
            12.0,
            30.0,
            75.0,
            180.0,
            420.0,
            950.0,
            2100.0,
            4500.0,
            9000.0,
            16000.0,
            26000.0,
            38000.0,
            51000.0,
            65000.0,
            78000.0,
            89000.0,
            97000.0,
            101325.0,
        ],
        dtype=np.float64,
    )
    ps_ref = 101325.0
    pvbh = (np.maximum(0.0, p_half - 4500.0) / (ps_ref - 4500.0)) ** 1.3
    pvbh[-1] = 1.0
    pvah = np.maximum(0.0, p_half - ps_ref * pvbh)
    pvah[-1] = 0.0
    p_half_sfc = _f64(pvah + ps_ref * pvbh)
    p_full_sfc = _f64(0.5 * (p_half_sfc[:-1] + p_half_sfc[1:]))
    return _f64(pvah), _f64(pvbh), p_half_sfc, p_full_sfc


def _run_setup_levels(
    lib: ctypes.CDLL,
    pvah: np.ndarray,
    pvbh: np.ndarray,
    p_ref: np.ndarray,
    p_half_ref: np.ndarray,
    *,
    tstep: float = 900.0,
    lephys: bool = True,
    nlaunchlev: int = 1,
    nslope: int = 1,
) -> dict[str, Any]:
    klev = int(p_ref.size)
    t_std = _std_atmosphere_temperature(p_ref)[:, None]
    phi_std = _hydrostatic_geopotential(p_half_ref, t_std)[:, 0]

    int_out = _i32(np.zeros(10))
    gwd_real = _f64(np.zeros(9))
    gwd_flag = _i32(np.zeros(2))
    wms_real = _f64(np.zeros(16))
    wms_flag = _i32(np.zeros(4))

    lib.cy49r1_gwd_setup_levels_c(
        klev,
        float(tstep),
        _ptr_f64(_f64(p_ref)),
        _ptr_f64(_f64(phi_std)),
        _ptr_f64(_f64(t_std[:, 0])),
        _ptr_f64(_f64(p_half_ref)),
        _ptr_f64(_f64(pvah)),
        _ptr_f64(_f64(pvbh)),
        1 if lephys else 0,
        int(nlaunchlev),
        int(nslope),
        _ptr_i32(int_out),
        _ptr_f64(gwd_real),
        _ptr_i32(gwd_flag),
        _ptr_f64(wms_real),
        _ptr_i32(wms_flag),
    )

    return {
        "klev": klev,
        "lephys": lephys,
        "nktopg_1b": int(int_out[0]),
        "ngwdtop_1b": int(int_out[1]),
        "ngwdlim_1b": int(int_out[2]),
        "ndiff_strato": int(int_out[3]),
        "nlaunch_1b": int(int_out[4]),
        "nlaunchl_1b": [int(x) for x in int_out[5:8].tolist()],
        "nlaunchlev": int(int_out[8]),
        "nslope": int(int_out[9]),
        "gfrcrit": float(gwd_real[0]),
        "grcrit": float(gwd_real[1]),
        "gkdrag": float(gwd_real[2]),
        "gkwake": float(gwd_real[3]),
        "gssec": float(gwd_real[4]),
        "gtsec": float(gwd_real[5]),
        "gvsec": float(gwd_real[6]),
        "gtenlim": float(gwd_real[7]),
        "grfplm": float(gwd_real[8]),
        "lrdiff_strato": bool(gwd_flag[0]),
        "ldiag_strato": bool(gwd_flag[1]),
        "gfluxlaun": float(wms_real[0]),
        "gfluxlaunl": [float(x) for x in wms_real[1:4].tolist()],
        "gmstar_l": [float(x) for x in wms_real[4:7].tolist()],
        "gcstar": float(wms_real[7]),
        "gptwo": float(wms_real[8]),
        "gtphygwwms": float(wms_real[9]),
        "ggaussa": float(wms_real[10]),
        "ggaussb": [float(x) for x in wms_real[11:14].tolist()],
        "gcoeff": float(wms_real[14]),
        "ngauss": int(round(float(wms_real[15]))),
        "lozpr": bool(wms_flag[0]),
        "lgacalc": bool(wms_flag[1]),
        "lgsatl": bool(wms_flag[2]),
        "lgindl": bool(wms_flag[3]),
    }


def _build_constants_payload(lib: ctypes.CDLL) -> dict[str, Any]:
    cst_out = _f64(np.zeros(6))
    lib.cy49r1_gwd_init_constants_c(_ptr_f64(cst_out))

    pvah22, pvbh22, p_half22, p_full22 = _hybrid_grid_22()
    pvah20, pvbh20, p_half20, p_full20 = _spectral_grid_20()

    lev22 = _run_setup_levels(lib, pvah22, pvbh22, p_full22, p_half22, lephys=True)
    lev22_nophys = _run_setup_levels(
        lib, pvah22, pvbh22, p_full22, p_half22, lephys=False
    )
    lev20 = _run_setup_levels(lib, pvah20, pvbh20, p_full20, p_half20, lephys=True)
    lev20_multi = _run_setup_levels(
        lib, pvah20, pvbh20, p_full20, p_half20, lephys=True, nlaunchlev=3, nslope=1
    )

    assert lev22["ngwdtop_1b"] == 2
    assert lev22["ngwdlim_1b"] > 1
    assert lev22_nophys["ngwdlim_1b"] == 0
    assert lev22["nktopg_1b"] < 22

    return {
        "yomcst": {
            "rg": float(cst_out[0]),
            "rd": float(cst_out[1]),
            "rcpd": float(cst_out[2]),
            "rpi": float(cst_out[3]),
            "ra": float(cst_out[4]),
            "rhour": float(cst_out[5]),
        },
        "sugwd_defaults": {
            "gfrcrit": lev22["gfrcrit"],
            "grcrit": lev22["grcrit"],
            "gkdrag": lev22["gkdrag"],
            "gkwake": lev22["gkwake"],
            "gssec": lev22["gssec"],
            "gtsec": lev22["gtsec"],
            "gvsec": lev22["gvsec"],
            "gtenlim": lev22["gtenlim"],
            "grfplm": lev22["grfplm"],
            "ndiff_strato": lev22["ndiff_strato"],
            "lrdiff_strato": lev22["lrdiff_strato"],
            "ldiag_strato": lev22["ldiag_strato"],
        },
        "sugwwms_defaults": {
            "nlaunchlev": lev20["nlaunchlev"],
            "gfluxlaun": lev20["gfluxlaun"],
            "gfluxlaunl": lev20["gfluxlaunl"],
            "gmstar_l": lev20["gmstar_l"],
            "gcstar": lev20["gcstar"],
            "nslope": lev20["nslope"],
            "gptwo": lev20["gptwo"],
            "lozpr": lev20["lozpr"],
            "ngauss": lev20["ngauss"],
            "ggaussa": lev20["ggaussa"],
            "ggaussb": lev20["ggaussb"],
            "gcoeff": lev20["gcoeff"],
            "lgacalc": lev20["lgacalc"],
            "lgsatl": lev20["lgsatl"],
            "lgindl": lev20["lgindl"],
            "gtphygwwms": lev20["gtphygwwms"],
        },
        "levels_22": {
            "pvah": pvah22.tolist(),
            "pvbh": pvbh22.tolist(),
            "p_ref": p_full22.tolist(),
            "nktopg_1b": lev22["nktopg_1b"],
            "ngwdtop_1b": lev22["ngwdtop_1b"],
            "ngwdlim_1b": lev22["ngwdlim_1b"],
            "ngwdlim_1b_lephys_false": lev22_nophys["ngwdlim_1b"],
            "nlaunch_1b": lev22["nlaunch_1b"],
            "nlaunchl_1b": lev22["nlaunchl_1b"],
        },
        "levels_20": {
            "pvah": pvah20.tolist(),
            "pvbh": pvbh20.tolist(),
            "p_ref": p_full20.tolist(),
            "nktopg_1b": lev20["nktopg_1b"],
            "ngwdtop_1b": lev20["ngwdtop_1b"],
            "ngwdlim_1b": lev20["ngwdlim_1b"],
            "nlaunch_1b": lev20["nlaunch_1b"],
            "nlaunchl_1b": lev20["nlaunchl_1b"],
            "multi_launch_nslope1": {
                "gfluxlaunl": lev20_multi["gfluxlaunl"],
                "gmstar_l": lev20_multi["gmstar_l"],
            },
        },
    }


def _build_sso_cases(lib: ctypes.CDLL, const_payload: dict[str, Any]) -> dict[str, Any]:
    """Build multi-regime SSO (GWSETUP, GWPROFIL, GWDRAG) cases on 22 levels x 6 columns."""
    pvah, pvbh, p_half_1d, p_full_1d = _hybrid_grid_22()
    nlev = int(p_full_1d.size)
    ncol = 6

    lev_info = const_payload["levels_22"]
    nktopg_1b = int(lev_info["nktopg_1b"])
    ngwdtop_1b = int(lev_info["ngwdtop_1b"])
    ngwdlim_1b = int(lev_info["ngwdlim_1b"])
    gwd_def = const_payload["sugwd_defaults"]

    # Slightly varied surface pressure per column so hybrid pressure varies realistically.
    ps_cols = np.array(
        [101200.0, 99500.0, 100800.0, 98500.0, 101325.0, 100200.0], dtype=np.float64
    )
    paph = _f64(pvah[:, None] + pvbh[:, None] * ps_cols[None, :])
    pap = _f64(0.5 * (paph[:-1, :] + paph[1:, :]))

    t_base = _std_atmosphere_temperature(p_full_1d)
    pt = np.repeat(t_base[:, None], ncol, axis=1)
    # Col 0: high static stability in lower troposphere for strong blocking (PNU > GFRCRIT).
    pt[14:, 0] += np.linspace(0.0, -8.0, nlev - 14)
    # Col 1: weaker stability aloft around levels 8..13 to promote wave breaking (Ri_w < GRCRIT).
    pt[7:13, 1] += np.array([0.0, 1.0, 2.0, 4.0, 7.0, 11.0])
    # Col 5: strong upper-level temperature gradient.
    pt[:8, 5] += np.linspace(12.0, 0.0, 8)
    pt = _f64(pt)

    # Approximate geopotential from standard half-level pressure column.
    pgeo = _hydrostatic_geopotential(p_half_1d, pt)

    pu = np.zeros((nlev, ncol), dtype=np.float64)
    pv = np.zeros((nlev, ncol), dtype=np.float64)

    # Col 0: steep high-mountain blocked flow (moderate low-level wind, very large PHSTD=1200 m).
    pu[:, 0] = np.linspace(26.0, 6.5, nlev)
    pv[:, 0] = np.linspace(8.0, 3.2, nlev)

    # Col 1: aloft wave breaking (unblocked: PHSTD=140 m, strong low-level wind -> pnu < GFRCRIT, breaking aloft).
    pu[:, 1] = np.concatenate(
        [
            np.linspace(45.0, 26.0, 12),
            np.linspace(26.0, 28.0, nlev - 12),
        ]
    )
    pv[:, 1] = np.linspace(8.0, 4.0, nlev)

    # Col 2: critical-level wind reversal with nonzero surface stress (PHSTD=160 m, u_low~26 -> kcrit > 1 zeroes nonzero ptau).
    pu[:, 2] = np.concatenate(
        [
            np.linspace(-25.0, -5.0, 11),
            np.array([0.0, 6.0, 14.0, 20.0, 24.0, 26.0, 27.0, 27.5, 28.0, 28.0, 28.0]),
        ]
    )
    pv[:, 2] = np.linspace(-3.0, 2.0, nlev)

    # Col 3: near-zero zonal flow (|PULOW| < GVSEC = 0.10), pure meridional flow + tiny gamma.
    pu[:, 3] = np.full(nlev, 0.03)
    pv[:, 3] = np.linspace(14.0, 7.5, nlev)

    # Col 4: flat/ocean (PHSTD = 25.0 <= 50.0 -> inactive).
    pu[:, 4] = np.linspace(20.0, 8.0, nlev)
    pv[:, 4] = np.linspace(5.0, -2.0, nlev)

    # Col 5: strong stratospheric limiter (|psoteu| clamped to GTENLIM) & GRFPLM top-layer adjustment.
    pu[:, 5] = np.concatenate(
        [
            np.array([6.0, 8.0, 10.0, 12.0, 14.0, 17.0, 21.0, 25.0, 29.0, 32.0]),
            np.linspace(34.0, 36.0, nlev - 10),
        ]
    )
    pv[:, 5] = np.linspace(2.0, 5.0, nlev)

    pu = _f64(pu)
    pv = _f64(pv)

    phstd = _f64([1200.0, 140.0, 160.0, 450.0, 25.0, 220.0])
    pgamma_in = _f64([0.35, 0.60, 0.80, 0.0, 0.50, 0.55])
    ptheta = _f64([0.60, -0.40, 0.20, 0.50, 0.00, 0.10])
    psig = _f64([0.05, 0.08, 0.05, 0.03, 0.001, 0.12])
    ldgwd = _i32([1 if x > 50.0 else 0 for x in phstd])

    # 1. Standalone GWSETUP
    pgamma_setup = pgamma_in.copy()
    kkcrith = _i32(np.zeros(ncol))
    kcrit = _i32(np.zeros(ncol))
    kkenvh = _i32(np.zeros(ncol))
    kknu = _i32(np.zeros(ncol))
    kknu2 = _i32(np.zeros(ncol))
    prho = _f64(np.zeros((nlev + 1, ncol)))
    pri = _f64(np.zeros((nlev + 1, ncol)))
    pstab = _f64(np.zeros((nlev + 1, ncol)))
    ptau_init = _f64(np.zeros((nlev + 1, ncol)))
    pvph = _f64(np.zeros((nlev + 1, ncol)))
    ppsi = _f64(np.zeros((nlev + 1, ncol)))
    pzdep = _f64(np.zeros((nlev, ncol)))
    pulow = _f64(np.zeros(ncol))
    pvlow = _f64(np.zeros(ncol))
    pnu = _f64(np.zeros(ncol))
    pd1 = _f64(np.zeros(ncol))
    pd2 = _f64(np.zeros(ncol))
    pdmod = _f64(np.zeros(ncol))

    lib.cy49r1_gwsetup_c(
        ncol,
        nlev,
        nktopg_1b,
        _ptr_i32(ldgwd),
        gwd_def["gkdrag"],
        gwd_def["gkwake"],
        gwd_def["grcrit"],
        gwd_def["gfrcrit"],
        gwd_def["gvsec"],
        gwd_def["gssec"],
        gwd_def["gtsec"],
        _ptr_f64(paph),
        _ptr_f64(pap),
        _ptr_f64(pu),
        _ptr_f64(pv),
        _ptr_f64(pt),
        _ptr_f64(pgeo),
        _ptr_f64(phstd),
        _ptr_f64(ptheta),
        _ptr_f64(pgamma_setup),
        _ptr_i32(kkcrith),
        _ptr_i32(kcrit),
        _ptr_i32(kkenvh),
        _ptr_i32(kknu),
        _ptr_i32(kknu2),
        _ptr_f64(prho),
        _ptr_f64(pri),
        _ptr_f64(pstab),
        _ptr_f64(ptau_init),
        _ptr_f64(pvph),
        _ptr_f64(ppsi),
        _ptr_f64(pzdep),
        _ptr_f64(pulow),
        _ptr_f64(pvlow),
        _ptr_f64(pnu),
        _ptr_f64(pd1),
        _ptr_f64(pd2),
        _ptr_f64(pdmod),
    )

    # Compute surface stress tau_sfc matching GWDRAG:228-236 for standalone GWPROFIL input.
    ptau_in = ptau_init.copy()
    for jl in range(ncol):
        if ldgwd[jl]:
            zblock = float(pgeo[kkenvh[jl] - 1, jl] / RG)
            zstd = float(phstd[jl])
            zeff = max(0.0, 3.0 * zstd - zblock) * 2.0
            ptau_in[nlev, jl] = (
                gwd_def["gkdrag"]
                * float(prho[nlev, jl])
                * float(psig[jl])
                * (zeff**2)
                / 9.0
                / zstd
                * float(pvph[nlev, jl])
                * float(pdmod[jl])
                * math.sqrt(float(pstab[nlev, jl]))
            )

    # 2. Standalone GWPROFIL (LPHYLIN = False and True)
    ptau_nl = ptau_in.copy()
    lib.cy49r1_gwprofil_c(
        ncol,
        nlev,
        _ptr_i32(ldgwd),
        _ptr_i32(kkcrith),
        _ptr_i32(kcrit),
        _ptr_i32(kkenvh),
        _ptr_i32(kknu),
        _ptr_i32(kknu2),
        gwd_def["gkdrag"],
        gwd_def["grcrit"],
        gwd_def["gssec"],
        gwd_def["gtsec"],
        0,
        0.15,
        _ptr_f64(paph),
        _ptr_f64(prho),
        _ptr_f64(pstab),
        _ptr_f64(pvph),
        _ptr_f64(pri),
        _ptr_f64(ptau_nl),
        _ptr_f64(pdmod),
        _ptr_f64(psig),
        _ptr_f64(phstd),
    )

    ptau_lin = ptau_in.copy()
    lib.cy49r1_gwprofil_c(
        ncol,
        nlev,
        _ptr_i32(ldgwd),
        _ptr_i32(kkcrith),
        _ptr_i32(kcrit),
        _ptr_i32(kkenvh),
        _ptr_i32(kknu),
        _ptr_i32(kknu2),
        gwd_def["gkdrag"],
        gwd_def["grcrit"],
        gwd_def["gssec"],
        gwd_def["gtsec"],
        1,
        0.12,
        _ptr_f64(paph),
        _ptr_f64(prho),
        _ptr_f64(pstab),
        _ptr_f64(pvph),
        _ptr_f64(pri),
        _ptr_f64(ptau_lin),
        _ptr_f64(pdmod),
        _ptr_f64(psig),
        _ptr_f64(phstd),
    )

    # 3. Full GWDRAG across LPHYLIN = False, LPHYLIN = True (RLPDRAG=0.0), LPHYLIN = True (RLPDRAG=0.15)
    gwdrag_golden: dict[str, Any] = {}
    for label, lphylin_int, rlpdrag in (
        ("lphylin_false", 0, 0.15),
        ("lphylin_true_rlpdrag_0", 1, 0.0),
        ("lphylin_true_rlpdrag_015", 1, 0.15),
    ):
        pgamma_tmp = pgamma_in.copy()
        psoteu = _f64(np.zeros((nlev, ncol)))
        psotev = _f64(np.zeros((nlev, ncol)))
        psobeta = _f64(np.zeros((nlev, ncol)))
        lib.cy49r1_gwdrag_c(
            ncol,
            nlev,
            nktopg_1b,
            ngwdtop_1b,
            ngwdlim_1b,
            gwd_def["gkdrag"],
            gwd_def["gkwake"],
            gwd_def["grcrit"],
            gwd_def["gfrcrit"],
            gwd_def["gvsec"],
            gwd_def["gssec"],
            gwd_def["gtsec"],
            gwd_def["grfplm"],
            gwd_def["gtenlim"],
            lphylin_int,
            rlpdrag,
            _ptr_f64(paph),
            _ptr_f64(pap),
            _ptr_f64(pgeo),
            _ptr_f64(pt),
            _ptr_f64(pu),
            _ptr_f64(pv),
            _ptr_f64(phstd),
            _ptr_f64(pgamma_tmp),
            _ptr_f64(ptheta),
            _ptr_f64(psig),
            _ptr_f64(psoteu),
            _ptr_f64(psotev),
            _ptr_f64(psobeta),
        )
        gwdrag_golden[label] = {
            "psoteu": psoteu.tolist(),
            "psotev": psotev.tolist(),
            "psobeta": psobeta.tolist(),
            "pgamma_out": pgamma_tmp.tolist(),
        }

    # Verify multi-regime coverage!
    assert kkenvh[0] < nlev, f"Expected blocked flow in col 0, got kkenvh={kkenvh[0]}"
    assert pnu[0] > gwd_def["gfrcrit"], f"Expected PNU > GFRCRIT in col 0, got {pnu[0]}"
    assert float(ptau_in[nlev, 1]) > 0.0, "Expected nonzero ptau_sfc in col 1"
    assert float(ptau_in[nlev, 2]) > 0.0, "Expected nonzero ptau_sfc in col 2"
    assert kcrit[2] > 1, f"Expected critical level in col 2, got kcrit={kcrit[2]}"
    assert abs(float(pulow[3])) < gwd_def["gvsec"], "Expected |PULOW| < GVSEC in col 3"
    assert float(pgamma_setup[3]) == gwd_def["gtsec"], (
        "Expected PGAMMA clamped to GTSEC"
    )
    assert np.all(np.asarray(gwdrag_golden["lphylin_false"]["psoteu"])[:, 4] == 0.0)
    assert np.all(np.asarray(gwdrag_golden["lphylin_false"]["psobeta"])[:, 4] == 0.0)
    assert (
        float(np.max(np.asarray(gwdrag_golden["lphylin_false"]["psobeta"])[:, 0])) > 0.0
    )
    assert np.all(np.asarray(gwdrag_golden["lphylin_true_rlpdrag_0"]["psoteu"]) == 0.0)
    assert (
        float(
            np.max(np.asarray(gwdrag_golden["lphylin_true_rlpdrag_0"]["psobeta"])[:, 0])
        )
        > 0.0
    )
    assert np.all(ptau_nl[: kcrit[2], 2] == 0.0)
    assert float(ptau_nl[3, 1]) < float(ptau_in[nlev, 1])

    return {
        "nlev": nlev,
        "ncol": ncol,
        "regimes": [
            "blocked_high_mountain",
            "aloft_wave_breaking",
            "critical_level_reversal",
            "near_zero_ulow_small_gamma",
            "flat_ocean_inactive",
            "strat_limiter_and_grfplm",
        ],
        "nktopg_1b": nktopg_1b,
        "ngwdtop_1b": ngwdtop_1b,
        "ngwdlim_1b": ngwdlim_1b,
        "pvah": pvah.tolist(),
        "pvbh": pvbh.tolist(),
        "paph": paph.tolist(),
        "pap": pap.tolist(),
        "pgeo": pgeo.tolist(),
        "pt": pt.tolist(),
        "pu": pu.tolist(),
        "pv": pv.tolist(),
        "phstd": phstd.tolist(),
        "pgamma": pgamma_in.tolist(),
        "ptheta": ptheta.tolist(),
        "psig": psig.tolist(),
        "gwsetup_golden": {
            "kkcrith_1b": kkcrith.tolist(),
            "kcrit_1b": kcrit.tolist(),
            "kkenvh_1b": kkenvh.tolist(),
            "kknu_1b": kknu.tolist(),
            "kknu2_1b": kknu2.tolist(),
            "prho": prho.tolist(),
            "pri": pri.tolist(),
            "pstab": pstab.tolist(),
            "pvph": pvph.tolist(),
            "ppsi": ppsi.tolist(),
            "pzdep": pzdep.tolist(),
            "pulow": pulow.tolist(),
            "pvlow": pvlow.tolist(),
            "pgamma_out": pgamma_setup.tolist(),
            "pnu": pnu.tolist(),
            "pd1": pd1.tolist(),
            "pd2": pd2.tolist(),
            "pdmod": pdmod.tolist(),
            "ptau_sfc": ptau_in[nlev].tolist(),
        },
        "gwprofil_golden": {
            "ptau_in": ptau_in.tolist(),
            "lphylin_false": ptau_nl.tolist(),
            "lphylin_true_rlpdrag_012": ptau_lin.tolist(),
        },
        "gwdrag_golden": gwdrag_golden,
    }


def _build_spectral_cases(
    lib: ctypes.CDLL, const_payload: dict[str, Any]
) -> dict[str, Any]:
    """Build multi-latitude/regime spectral GWD (GWDRAG_WMS & GWDRAG_WMSS) cases."""
    _, _, p_half_1d, p_full_1d = _spectral_grid_20()
    nlev = int(p_full_1d.size)
    ncol = 5

    lev20 = const_payload["levels_20"]
    nlaunch_1b = int(lev20["nlaunch_1b"])
    wms_def = const_payload["sugwwms_defaults"]
    gssec = float(const_payload["sugwd_defaults"]["gssec"])

    t_std = _std_atmosphere_temperature(p_full_1d)
    stphi = _hydrostatic_geopotential(p_half_1d, t_std[:, None])[:, 0]

    ps_cols = np.array(
        [101100.0, 100500.0, 99800.0, 101500.0, 101325.0], dtype=np.float64
    )
    paph = np.repeat(p_half_1d[:, None], ncol, axis=1)
    paph[-1, :] = ps_cols
    paph = _f64(paph)
    pap = _f64(0.5 * (paph[:-1, :] + paph[1:, :]))

    pt = np.repeat(t_std[:, None], ncol, axis=1)
    pt[:, 0] += np.linspace(-3.0, 10.0, nlev)
    pt[:, 2] += np.linspace(-6.0, -2.0, nlev)
    pt[:, 3] += np.linspace(-10.0, -12.0, nlev)
    pt = _f64(pt)
    pgeo = _hydrostatic_geopotential(p_half_1d, pt)

    # Rich multi-regime vertical wind profiles (strong QBO, winter jets, critical-level shear)
    z_idx = np.linspace(0.0, 1.0, nlev)
    pu = np.zeros((nlev, ncol), dtype=np.float64)
    pv = np.zeros((nlev, ncol), dtype=np.float64)
    # Col 0: Tropical QBO-like oscillatory shear
    pu[:, 0] = 35.0 * np.sin(2.5 * np.pi * z_idx) - 8.0
    pv[:, 0] = 12.0 * np.cos(1.8 * np.pi * z_idx)
    # Col 1: Midlatitude NH strong westerly mesospheric/stratospheric jet
    pu[:, 1] = 55.0 * np.exp(-(((z_idx - 0.25) / 0.22) ** 2)) + 8.0 * (1.0 - z_idx)
    pv[:, 1] = 15.0 * np.sin(np.pi * z_idx) - 5.0
    # Col 2: Midlatitude SH winter jet with wind reversal near tropopause
    pu[:, 2] = -60.0 * np.exp(-(((z_idx - 0.20) / 0.20) ** 2)) + 18.0 * z_idx
    pv[:, 2] = -10.0 * np.cos(2.0 * np.pi * z_idx)
    # Col 3: Polar vortex shear
    pu[:, 3] = 45.0 * (1.0 - 1.3 * z_idx)
    pv[:, 3] = 20.0 * (0.5 - z_idx)
    # Col 4: Equatorial calm/weak winds
    pu[:, 4] = 4.0 * np.sin(np.pi * z_idx)
    pv[:, 4] = -3.0 * np.cos(np.pi * z_idx)
    pu = _f64(pu)
    pv = _f64(pv)

    lat_deg = np.array([2.0, 45.0, -50.0, 75.0, 0.0], dtype=np.float64)
    pgelat = _f64(np.deg2rad(lat_deg))
    # Col 1 (1e-6) -> ZDX ~ 22.5 km (< 29 km scaling); Col 4 (1e-8) -> ZDX ~ 2.26 km (ATAN >= 1 -> ZDXS=0)
    pgaw = _f64([1.0e-4, 1.0e-6, 5.0e-5, 2.0e-5, 1.0e-8])
    pprecip = _f64([4.0e-4, 8.0e-5, 1.5e-4, 1.0e-5, 0.0])
    ptstep = 900.0

    wms_variants: list[tuple[str, dict[str, Any]]] = [
        (
            "default_ngauss2_lozpr_true",
            dict(
                ngauss=2,
                lozpr=True,
                nslope=1,
                gptwo=2.0,
                lgsatl=False,
                lgindl=False,
                lgacalc=False,
            ),
        ),
        (
            "ngauss1_precip",
            dict(
                ngauss=1,
                lozpr=True,
                nslope=1,
                gptwo=2.0,
                lgsatl=False,
                lgindl=False,
                lgacalc=False,
            ),
        ),
        (
            "ngauss3_uniform",
            dict(
                ngauss=3,
                lozpr=True,
                nslope=1,
                gptwo=2.0,
                lgsatl=False,
                lgindl=False,
                lgacalc=False,
            ),
        ),
        (
            "ngauss4_sh50s",
            dict(
                ngauss=4,
                lozpr=True,
                nslope=1,
                gptwo=2.0,
                lgsatl=False,
                lgindl=False,
                lgacalc=False,
            ),
        ),
        (
            "lozpr_false",
            dict(
                ngauss=2,
                lozpr=False,
                nslope=1,
                gptwo=2.0,
                lgsatl=False,
                lgindl=False,
                lgacalc=False,
            ),
        ),
        (
            "nslope_0",
            dict(
                ngauss=2,
                lozpr=True,
                nslope=0,
                gptwo=2.0,
                lgsatl=False,
                lgindl=False,
                lgacalc=False,
            ),
        ),
        (
            "nslope_neg1",
            dict(
                ngauss=2,
                lozpr=True,
                nslope=-1,
                gptwo=2.0,
                lgsatl=False,
                lgindl=False,
                lgacalc=False,
            ),
        ),
        (
            "nslope_2_lgsatl_true",
            dict(
                ngauss=2,
                lozpr=True,
                nslope=2,
                gptwo=2.0,
                lgsatl=True,
                lgindl=False,
                lgacalc=False,
            ),
        ),
        (
            "gptwo_3",
            dict(
                ngauss=2,
                lozpr=True,
                nslope=1,
                gptwo=3.0,
                lgsatl=False,
                lgindl=False,
                lgacalc=False,
            ),
        ),
        (
            "lgsatl_true",
            dict(
                ngauss=2,
                lozpr=True,
                nslope=1,
                gptwo=2.0,
                lgsatl=True,
                lgindl=False,
                lgacalc=False,
            ),
        ),
        (
            "lgindl_true",
            dict(
                ngauss=2,
                lozpr=True,
                nslope=1,
                gptwo=2.0,
                lgsatl=False,
                lgindl=True,
                lgacalc=False,
            ),
        ),
        (
            "lgacalc_true",
            dict(
                ngauss=2,
                lozpr=True,
                nslope=1,
                gptwo=2.0,
                lgsatl=False,
                lgindl=False,
                lgacalc=True,
            ),
        ),
        (
            "gptwo3_nslopeneg1_lgacalc_lgindl",
            dict(
                ngauss=1,
                lozpr=True,
                nslope=-1,
                gptwo=3.0,
                lgsatl=False,
                lgindl=True,
                lgacalc=True,
            ),
        ),
    ]

    wms_golden: dict[str, Any] = {}
    for name, cfg in wms_variants:
        ptenu = _f64(np.zeros((nlev, ncol)))
        ptenv = _f64(np.zeros((nlev, ncol)))
        pfluxu = _f64(np.zeros((nlev + 1, ncol)))
        pfluxv = _f64(np.zeros((nlev + 1, ncol)))
        lib.cy49r1_gwdrag_wms_c(
            ncol,
            nlev,
            1,
            nlaunch_1b,
            ptstep,
            wms_def["gfluxlaun"],
            wms_def["gmstar_l"][0],
            wms_def["gcstar"],
            cfg["gptwo"],
            cfg["nslope"],
            1 if cfg["lozpr"] else 0,
            cfg["ngauss"],
            wms_def["ggaussa"],
            wms_def["ggaussb"][0],
            wms_def["gcoeff"],
            1 if cfg["lgacalc"] else 0,
            1 if cfg["lgsatl"] else 0,
            1 if cfg["lgindl"] else 0,
            gssec,
            _ptr_f64(_f64(p_half_1d)),
            _ptr_f64(_f64(stphi)),
            _ptr_f64(_f64(t_std)),
            _ptr_f64(pt),
            _ptr_f64(pu),
            _ptr_f64(pv),
            _ptr_f64(pap),
            _ptr_f64(paph),
            _ptr_f64(pgeo),
            _ptr_f64(pgelat),
            _ptr_f64(pgaw),
            _ptr_f64(pprecip),
            _ptr_f64(ptenu),
            _ptr_f64(ptenv),
            _ptr_f64(pfluxu),
            _ptr_f64(pfluxv),
        )
        assert float(np.max(np.abs(ptenu[:, :4]))) > 0.0, f"Zero ptenu in {name}"
        assert np.all(ptenu[:, 4] == 0.0), (
            f"Expected zero ptenu for ZDX <= 2.35 km col 4 in {name}"
        )
        assert np.all(ptenu[nlaunch_1b:, :] == 0.0), (
            f"Expected zero tendency below launch in {name}"
        )
        wms_golden[name] = {
            "config": cfg,
            "ptenu": ptenu.tolist(),
            "ptenv": ptenv.tolist(),
            "pfluxu": pfluxu.tolist(),
            "pfluxv": pfluxv.tolist(),
        }

    # GWDRAG_WMSS (20-bin simplified)
    wmss_golden: dict[str, Any] = {}
    for name, lozpr in (("lozpr_true", True), ("lozpr_false", False)):
        ptenu = _f64(np.zeros((nlev, ncol)))
        ptenv = _f64(np.zeros((nlev, ncol)))
        pfluxu = _f64(np.zeros((nlev + 1, ncol)))
        pfluxv = _f64(np.zeros((nlev + 1, ncol)))
        lib.cy49r1_gwdrag_wmss_c(
            ncol,
            nlev,
            nlaunch_1b,
            ptstep,
            wms_def["gfluxlaun"],
            wms_def["gcstar"],
            1 if lozpr else 0,
            2,
            wms_def["ggaussa"],
            wms_def["ggaussb"][0],
            gssec,
            _ptr_f64(pt),
            _ptr_f64(pu),
            _ptr_f64(pv),
            _ptr_f64(pap),
            _ptr_f64(paph),
            _ptr_f64(pgeo),
            _ptr_f64(pgelat),
            _ptr_f64(pgaw),
            _ptr_f64(ptenu),
            _ptr_f64(ptenv),
            _ptr_f64(pfluxu),
            _ptr_f64(pfluxv),
        )
        assert float(np.max(np.abs(ptenu[:, :4]))) > 0.0, f"Zero ptenu in wmss {name}"
        assert np.all(ptenu[:, 4] == 0.0)
        assert np.all(ptenu[nlaunch_1b:, :] == 0.0)
        wmss_golden[name] = {
            "lozpr": lozpr,
            "ptenu": ptenu.tolist(),
            "ptenv": ptenv.tolist(),
            "pfluxu": pfluxu.tolist(),
            "pfluxv": pfluxv.tolist(),
        }

    return {
        "nlev": nlev,
        "ncol": ncol,
        "regimes": [
            "tropical_qbo",
            "midlat_nh_fine_dx",
            "midlat_sh_jet",
            "polar_vortex",
            "equatorial_ultrafine_zero_zdxs",
        ],
        "nlaunch_1b": nlaunch_1b,
        "klaunch": 1,
        "ptstep": ptstep,
        "stpreh": p_half_1d.tolist(),
        "stphi": stphi.tolist(),
        "sttem": t_std.tolist(),
        "paph": paph.tolist(),
        "pap": pap.tolist(),
        "pgeo": pgeo.tolist(),
        "pt": pt.tolist(),
        "pu": pu.tolist(),
        "pv": pv.tolist(),
        "pgelat": pgelat.tolist(),
        "pgaw": pgaw.tolist(),
        "pprecip": pprecip.tolist(),
        "gwdrag_wms_golden": wms_golden,
        "gwdrag_wmss_golden": wmss_golden,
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

    tmp_path = pathlib.Path(tempfile.mkdtemp(prefix="cy49r1_gwd_build_"))
    try:
        if args.openifs_root is not None:
            openifs_root = args.openifs_root.resolve()
        else:
            openifs_root = tmp_path / "openifs_src"
            fetch_upstream_tree(openifs_root)

        so_path = _compile_cy49r1_gwd_shared(
            openifs_root, tmp_path / "build", fc=args.fc
        )
        lib = _bind_library(so_path)

        const_payload = _build_constants_payload(lib)
        sso_payload = _build_sso_cases(lib, const_payload)
        spectral_payload = _build_spectral_cases(lib, const_payload)

        payload: dict[str, Any] = {
            "provenance": {
                "schema_version": GOLDEN_SCHEMA_VERSION,
                "upstream_repo": OPENIFS_REPO,
                "upstream_version": OPENIFS_VERSION,
                "upstream_commit_sha": OPENIFS_COMMIT,
                "routine_or_api": (
                    "SUGWD,GWSETUP,GWPROFIL,GWDRAG,SUGWWMS,GWDRAG_WMS,GWDRAG_WMSS"
                ),
                "compiler_or_env": args.compiler_env,
                "generated_by": "tools/golden_drivers/gen_openifs_cy49r1_gravity_wave.py",
            },
            "cases": {
                "constants": const_payload,
                "sso": sso_payload,
                "spectral": spectral_payload,
            },
        }

        write_golden_fixture(
            args.out_dir / "openifs_cy49r1_physics_gravity_wave_v1.json",
            payload,
            repo_root=REPO_ROOT,
        )
    finally:
        shutil.rmtree(tmp_path, ignore_errors=True)


if __name__ == "__main__":
    main()
