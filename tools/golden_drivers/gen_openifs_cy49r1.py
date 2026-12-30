#!/usr/bin/env python3
"""Generate version-pinned official OpenIFS CY49R1 Golden Reference fixtures.

Compiles unmodified ECMWF OpenIFS CY49R1 Fortran routines directly from an
upstream source tree (or fetches the exact pinned commit via HTTPS) together
with ``openifs_cy49r1_shim.F90`` inside a temporary build directory, executes
every vertical post-processing, wind-gust, and regular-horizontal-interpolation
chain, and emits compact schema-v1 Golden Reference JSON fixtures for offline CI.
"""

from __future__ import annotations

import argparse
import ctypes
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
SHIM_PATH = DRIVER_DIR / "openifs_cy49r1_shim.F90"
INCLUDE_CY49R1_DIR = DRIVER_DIR / "include_cy49r1"
DEFAULT_OUT_DIR = REPO_ROOT / "tests" / "fixtures" / "golden"

UPSTREAM_PARKIND = "ifs-source/contrib/fiat/src/parkind/parkind1.F90"

UPSTREAM_MODULE_SRCS: tuple[str, ...] = (
    "ifs-source/arpifs/module/codetools.f90",
    "ifs-source/arpifs/module/yomdyncore.F90",
    "ifs-source/arpifs/module/yomcst.F90",
    "ifs-source/arpifs/module/yoethf.F90",
    "ifs-source/arpifs/module/yomcape.F90",
    "ifs-source/arpifs/module/yomtoph.F90",
    "ifs-source/arpifs/module/yomlsforc.F90",
    "ifs-source/arpifs/module/yomppvi.F90",
    "ifs-source/surf/module/yos_cst.F90",
    "ifs-source/surf/module/yos_exc.F90",
    "ifs-source/surf/module/yos_excs.F90",
    "ifs-source/surf/module/sppgust_mod.F90",
)

UPSTREAM_PHYSICS_SRCS: tuple[str, ...] = (
    "ifs-source/ifsaux/support/isrchflt.F",
    "ifs-source/arpifs/adiab/gphpre.F90",
    "ifs-source/arpifs/adiab/gpgeo.F90",
    "ifs-source/arpifs/adiab/gptet.F90",
    "ifs-source/arpifs/adiab/gprcp.F90",
    "ifs-source/arpifs/adiab/gprh.F90",
    "ifs-source/arpifs/adiab/gppvo.F90",
    "ifs-source/arpifs/pp_obs/ctstar.F90",
    "ifs-source/arpifs/pp_obs/ppinit.F90",
    "ifs-source/arpifs/pp_obs/ppflev.F90",
    "ifs-source/arpifs/pp_obs/ppintp.F90",
    "ifs-source/arpifs/pp_obs/ppitpq.F90",
    "ifs-source/arpifs/pp_obs/ppsta.F90",
    "ifs-source/arpifs/pp_obs/ppq.F90",
    "ifs-source/arpifs/pp_obs/ppt.F90",
    "ifs-source/arpifs/pp_obs/ppt_old.F90",
    "ifs-source/arpifs/pp_obs/ppuv.F90",
    "ifs-source/arpifs/pp_obs/ppgeop.F90",
    "ifs-source/arpifs/pp_obs/pppmer.F90",
    "ifs-source/arpifs/pp_obs/troplev.F90",
    "ifs-source/arpifs/pp_obs/ppthpw.F90",
    "ifs-source/arpifs/pp_obs/ppltw.F90",
    "ifs-source/arpifs/pp_obs/ppleta.F90",
    "ifs-source/arpifs/pp_obs/pplteta.F90",
    "ifs-source/arpifs/pp_obs/ppltp.F90",
    "ifs-source/arpifs/pp_obs/apache.F90",
    "ifs-source/arpifs/pp_obs/pp2dint.F90",
    "ifs-source/arpifs/fullpos/fpcincape.F90",
    "ifs-source/arpifs/fullpos/fpps.F90",
    "ifs-source/arpifs/fullpos/fpview.F90",
    "ifs-source/arpifs/interpol/suhow1.F90",
    "ifs-source/arpifs/interpol/suhow2.F90",
    "ifs-source/arpifs/interpol/suhox1.F90",
    "ifs-source/arpifs/interpol/fpint4.F90",
    "ifs-source/arpifs/interpol/fpint12.F90",
)

UPSTREAM_HEADERS: tuple[str, ...] = (
    "ifs-source/arpifs/function/fcttrm.func.h",
    "ifs-source/arpifs/function/fcttre.func.h",
    "ifs-source/arpifs/function/fctast.func.h",
    "ifs-source/arpifs/function/fcttim.func.h",
    "ifs-source/surf/function/fcsvdfs.h",
    "ifs-source/ifsaux/include/isrchfge.body.h",
    "ifs-source/ifsaux/include/isrchfge.decl.h",
    "ifs-source/ifsaux/include/isrchfltpv.body.h",
    "ifs-source/ifsaux/include/isrchfltpv.decl.h",
)

ALL_UPSTREAM_PATHS: tuple[str, ...] = (
    (UPSTREAM_PARKIND,)
    + UPSTREAM_MODULE_SRCS
    + UPSTREAM_PHYSICS_SRCS
    + UPSTREAM_HEADERS
)


def _fetch_upstream_tree(dest_root: pathlib.Path) -> None:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    for rel in ALL_UPSTREAM_PATHS:
        target = dest_root / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        url = f"{RAW_BASE_URL}/{rel}"
        with opener.open(url, timeout=30) as resp:
            target.write_bytes(resp.read())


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


def _compile_cy49r1_shared(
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
    stubs_src = build_dir / "cy49r1_stubs.F90"
    wrappers_src = build_dir / "cy49r1_wrappers.F90"
    stubs_src.write_text(stubs_src_text, encoding="utf-8")
    wrappers_src.write_text(wrappers_src_text, encoding="utf-8")

    mod_dir = build_dir / "mod"
    obj_dir = build_dir / "obj"
    mod_dir.mkdir(parents=True, exist_ok=True)
    obj_dir.mkdir(parents=True, exist_ok=True)

    include_dirs = [
        INCLUDE_CY49R1_DIR,
        openifs_root / "ifs-source" / "arpifs" / "function",
        openifs_root / "ifs-source" / "surf" / "function",
        openifs_root / "ifs-source" / "ifsaux" / "include",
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

    so_path = build_dir / "libopenifs_cy49r1_golden.so"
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

    lib.cy49r1_init_constants_c.argtypes = []
    lib.cy49r1_pp_pressure_chain_c.argtypes = [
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
    ]
    lib.cy49r1_troplev_c.argtypes = [c_i, c_i, c_dp, c_dp, c_dp, c_dp, c_dp, c_ip, c_ip]
    lib.cy49r1_fpcincape_c.argtypes = [
        c_i,
        c_i,
        c_i,
        c_d,
        c_d,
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
    ]
    lib.cy49r1_ppthpw_c.argtypes = [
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
    lib.cy49r1_ppltw_c.argtypes = [
        c_i,
        c_i,
        c_dp,
        c_dp,
        c_dp,
        c_dp,
        c_dp,
        c_dp,
        c_d,
        c_dp,
    ]
    lib.cy49r1_ppleta_c.argtypes = [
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
    lib.cy49r1_pplteta_c.argtypes = [
        c_i,
        c_i,
        c_dp,
        c_dp,
        c_dp,
        c_dp,
        c_dp,
        c_d,
        c_dp,
        c_dp,
    ]
    lib.cy49r1_ppltp_c.argtypes = [
        c_i,
        c_i,
        c_d,
        c_i,
        c_i,
        c_i,
        c_dp,
        c_dp,
        c_dp,
        c_dp,
        c_d,
        c_dp,
        c_dp,
        c_dp,
        c_dp,
    ]
    lib.cy49r1_fpps_c.argtypes = [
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
    lib.cy49r1_apache_c.argtypes = [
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
    ]
    lib.cy49r1_gppvo_c.argtypes = [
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
    lib.cy49r1_sppgust_c.argtypes = [c_i, c_dp, c_dp, c_dp, c_dp, c_dp, c_d, c_d, c_dp]
    lib.cy49r1_horiz_regular_c.argtypes = [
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
    lib.cy49r1_init_constants_c()
    return lib


def _f64(arr: np.ndarray) -> np.ndarray:
    return np.asfortranarray(arr, dtype=np.float64)


def _ptr_f64(arr: np.ndarray) -> Any:
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double))


def _ptr_i32(arr: np.ndarray) -> Any:
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int))


def _hybrid_l31() -> tuple[np.ndarray, np.ndarray]:
    nlev = 31
    k = np.arange(nlev + 1, dtype=np.float64)
    s = np.maximum(0.0, k - 10.0) / float(nlev - 10)
    ak = np.where(k <= 10, 100.0 + (k / 10.0) * 18_000.0, 18_100.0 * (1.0 - s))
    bk = np.where(k <= 10, 0.0, s)
    ak[0] = 0.0
    bk[0] = 0.0
    ak[-1] = 0.0
    bk[-1] = 1.0
    return np.ascontiguousarray(ak, dtype=np.float64), np.ascontiguousarray(
        bk, dtype=np.float64
    )


def _build_vertical_case(lib: ctypes.CDLL) -> dict[str, Any]:
    ncol, nlev = 6, 31
    ak, bk = _hybrid_l31()
    g0 = 9.80665

    ps = np.array(
        [101_325.0, 82_500.0, 104_500.0, 99_800.0, 100_800.0, 96_000.0],
        dtype=np.float64,
    )
    orog = np.array([20.0, 1_800.0, 0.0, 150.0, 80.0, 420.0], dtype=np.float64) * g0

    p_half = ak[None, :] + bk[None, :] * ps[:, None]
    p_mid = 0.5 * (p_half[:, :-1] + p_half[:, 1:])
    sig = np.clip(p_mid / ps[:, None], 1.0e-4, 1.0)

    # Base troposphere + stratosphere temperature profile [ncol, nlev] (top=0 .. surface=nlev-1)
    t = np.where(sig > 0.22, 212.0 + 82.0 * (sig - 0.22), 212.0 + 18.0 * (0.22 - sig))
    # Col 0: warm/moist convective profile (active CAPE & freezing level)
    t[0] = np.where(
        sig[0] > 0.20, 214.0 + 92.0 * (sig[0] - 0.20), 214.0 + 15.0 * (0.20 - sig[0])
    )
    # Col 1: cold polar subfreezing column
    t[1] = np.where(
        sig[1] > 0.28, 206.0 + 46.0 * (sig[1] - 0.28), 206.0 + 12.0 * (0.28 - sig[1])
    )
    # Col 3: stratospheric inversion blip for TROPLEV safeguard check
    t[3, 18] -= 5.5

    q = 0.016 * (sig**2.6)
    q[0] = 0.020 * (sig[0] ** 2.2)  # moist boundary layer -> positive CAPE
    q[1] = 0.0  # completely dry column
    q[2] = 0.011 * (sig[2] ** 3.0)

    ql = np.zeros_like(q)
    qi = np.zeros_like(q)
    ql[0, 20:26] = 2.0e-4
    qi[0, 10:18] = 1.0e-4

    u = (
        6.0
        + 26.0 * np.exp(-(((sig - 0.24) / 0.14) ** 2))
        + 0.8 * np.arange(ncol)[:, None]
    )
    v = -4.0 + 11.0 * np.sin(np.pi * sig) + 0.5 * np.arange(ncol)[:, None]

    # Monotone PV and theta reference inputs for PPLTP / PPLTETA / GPPVO
    coriolis = np.array(
        [1.0e-4, 1.2e-4, 0.9e-4, 1.1e-4, 0.8e-4, -1.0e-4], dtype=np.float64
    )
    vor = 1.5e-5 * (sig - 0.35)
    ptm = 2.0e-6 * np.ones_like(t)
    ptl = -1.5e-6 * np.ones_like(t)
    pspm = np.array(
        [8.0e-3, -6.0e-3, 5.0e-3, 4.0e-3, -7.0e-3, 3.0e-3], dtype=np.float64
    )
    pspl = np.array(
        [-4.0e-3, 5.0e-3, -3.0e-3, 6.0e-3, 2.0e-3, -5.0e-3], dtype=np.float64
    )

    # Monotone potential vorticity (in PVU*1e-6, strictly decreasing from TOA to surface)
    pv_mono = np.broadcast_to(
        np.linspace(12.0e-6, 0.1e-6, nlev)[None, :], (ncol, nlev)
    ).copy()
    pv_mono[5] = -pv_mono[5]  # negative hemisphere test for sign(coriolis) handling

    # Prepare Fortran-ordered mirrors (shape (ncol, nlev) in F-order = (kproma, klev))
    ak_f = _f64(ak)
    bk_f = _f64(bk)
    ps_f = _f64(ps)
    orog_f = _f64(orog)
    t_f = _f64(t)
    q_f = _f64(q)
    ql_f = _f64(ql)
    qi_f = _f64(qi)
    u_f = _f64(u)
    v_f = _f64(v)

    plev = np.array(
        [100_000.0, 85_000.0, 50_000.0, 25_000.0, 10_000.0], dtype=np.float64
    )
    nplev = plev.size
    plev_f = _f64(plev)
    pqpp = _f64(np.zeros((ncol, nplev)))
    ptpp = _f64(np.zeros((ncol, nplev)))
    ptpp_dry = _f64(np.zeros((ncol, nplev)))
    pupp = _f64(np.zeros((ncol, nplev)))
    pvpp = _f64(np.zeros((ncol, nplev)))
    pzpp = _f64(np.zeros((ncol, nplev)))
    pmsl = _f64(np.zeros(ncol))
    pqnh = _f64(np.zeros(ncol))

    lib.cy49r1_pp_pressure_chain_c(
        ncol,
        nlev,
        nplev,
        _ptr_f64(ak_f),
        _ptr_f64(bk_f),
        _ptr_f64(ps_f),
        _ptr_f64(orog_f),
        _ptr_f64(t_f),
        _ptr_f64(q_f),
        _ptr_f64(u_f),
        _ptr_f64(v_f),
        _ptr_f64(plev_f),
        _ptr_f64(pqpp),
        _ptr_f64(ptpp),
        _ptr_f64(ptpp_dry),
        _ptr_f64(pupp),
        _ptr_f64(pvpp),
        _ptr_f64(pzpp),
        _ptr_f64(pmsl),
        _ptr_f64(pqnh),
    )

    kltrop_th = np.zeros(ncol, dtype=np.int32)
    kltrop_hu = np.zeros(ncol, dtype=np.int32)
    lib.cy49r1_troplev_c(
        ncol,
        nlev,
        _ptr_f64(ak_f),
        _ptr_f64(bk_f),
        _ptr_f64(ps_f),
        _ptr_f64(t_f),
        _ptr_f64(q_f),
        _ptr_i32(kltrop_th),
        _ptr_i32(kltrop_hu),
    )

    cape = _f64(np.zeros(ncol))
    cin = _f64(np.zeros(ncol))
    klcl = np.zeros(ncol, dtype=np.int32)
    kfcl = np.zeros(ncol, dtype=np.int32)
    klnb = np.zeros(ncol, dtype=np.int32)
    lib.cy49r1_fpcincape_c(
        ncol,
        nlev,
        nlev,
        0.0,
        5000.0,
        _ptr_f64(ak_f),
        _ptr_f64(bk_f),
        _ptr_f64(ps_f),
        _ptr_f64(t_f),
        _ptr_f64(q_f),
        _ptr_f64(cape),
        _ptr_f64(cin),
        _ptr_i32(klcl),
        _ptr_i32(kfcl),
        _ptr_i32(klnb),
    )

    thpw = _f64(np.zeros((ncol, nlev)))
    lib.cy49r1_ppthpw_c(
        ncol,
        nlev,
        _ptr_f64(ak_f),
        _ptr_f64(bk_f),
        _ptr_f64(ps_f),
        _ptr_f64(t_f),
        _ptr_f64(q_f),
        _ptr_f64(ql_f),
        _ptr_f64(qi_f),
        _ptr_f64(thpw),
    )

    # PPLTW (dry, PORO=0) + FPPS -> temperature_pressures at 273.15 K
    zero_vec = _f64(np.zeros(ncol))
    zero_3d = _f64(np.zeros((ncol, nlev)))
    pxtemp = 273.15
    ppltw_geo = _f64(np.zeros(ncol))
    lib.cy49r1_ppltw_c(
        ncol,
        nlev,
        _ptr_f64(ak_f),
        _ptr_f64(bk_f),
        _ptr_f64(ps_f),
        _ptr_f64(zero_vec),
        _ptr_f64(t_f),
        _ptr_f64(zero_3d),
        pxtemp,
        _ptr_f64(ppltw_geo),
    )
    ppltw_pres = _f64(np.zeros((ncol, 1)))
    ppltw_geo_2d = _f64(ppltw_geo[:, None])
    lib.cy49r1_fpps_c(
        ncol,
        nlev,
        1,
        _ptr_f64(ak_f),
        _ptr_f64(bk_f),
        _ptr_f64(ps_f),
        _ptr_f64(zero_vec),
        _ptr_f64(ppltw_geo_2d),
        _ptr_f64(t_f),
        _ptr_f64(zero_3d),
        _ptr_f64(ppltw_pres),
    )

    # PPLETA
    eta_levels = np.array([1.0, 5.0, 14.0, 22.0, 31.0], dtype=np.float64)
    eta_f = _f64(eta_levels)
    eta_presf = _f64(np.zeros((ncol, eta_levels.size)))
    eta_preshb = _f64(np.zeros((ncol, eta_levels.size)))
    eta_presht = _f64(np.zeros((ncol, eta_levels.size)))
    lib.cy49r1_ppleta_c(
        ncol,
        nlev,
        eta_levels.size,
        _ptr_f64(ak_f),
        _ptr_f64(bk_f),
        _ptr_f64(eta_f),
        _ptr_f64(ps_f),
        _ptr_f64(eta_presf),
        _ptr_f64(eta_preshb),
        _ptr_f64(eta_presht),
    )

    # PPLTETA at theta = 320 K (moist q and dry q=0)
    theta_target = 320.0
    theta_pres = _f64(np.zeros(ncol))
    theta_lnp = _f64(np.zeros(ncol))
    lib.cy49r1_pplteta_c(
        ncol,
        nlev,
        _ptr_f64(ak_f),
        _ptr_f64(bk_f),
        _ptr_f64(ps_f),
        _ptr_f64(t_f),
        _ptr_f64(q_f),
        theta_target,
        _ptr_f64(theta_pres),
        _ptr_f64(theta_lnp),
    )

    # PPLTP at 2 PVU (pvcap=1e-10, kiterpv=1, ldisopv=False, ldcp=False)
    pv_target = 2.0e-6
    pv_f = _f64(pv_mono)
    cori_f = _f64(coriolis)
    pv_pres = _f64(np.zeros(ncol))
    pv_lnp = _f64(np.zeros(ncol))
    pv_cp2d = _f64(np.zeros(ncol))
    lib.cy49r1_ppltp_c(
        ncol,
        nlev,
        1.0e-10,
        1,
        0,
        0,
        _ptr_f64(ak_f),
        _ptr_f64(bk_f),
        _ptr_f64(ps_f),
        _ptr_f64(pv_f),
        pv_target,
        _ptr_f64(cori_f),
        _ptr_f64(pv_pres),
        _ptr_f64(pv_lnp),
        _ptr_f64(pv_cp2d),
    )

    # FPPS terrain adjustment + APACHE (PORO1 != PORO2, LESCALE=False and LESCALE=True)
    orog2 = np.array([550.0, 950.0, 250.0, 1_100.0, 0.0, 750.0], dtype=np.float64) * g0
    orog2_f = _f64(orog2)
    ps_terrain = _f64(np.zeros((ncol, 1)))
    lib.cy49r1_fpps_c(
        ncol,
        nlev,
        1,
        _ptr_f64(ak_f),
        _ptr_f64(bk_f),
        _ptr_f64(ps_f),
        _ptr_f64(orog_f),
        _ptr_f64(orog2_f[:, None]),
        _ptr_f64(t_f),
        _ptr_f64(q_f),
        _ptr_f64(ps_terrain),
    )
    ps2_f = _f64(ps_terrain[:, 0])
    apache_out: dict[str, Any] = {}
    for lescale_flag, label in ((0, "lescale_false"), (1, "lescale_true")):
        pt2 = _f64(np.zeros((ncol, nplev)))
        pu2 = _f64(np.zeros((ncol, nplev)))
        pv2 = _f64(np.zeros((ncol, nplev)))
        pq2 = _f64(np.zeros((ncol, nplev)))
        lib.cy49r1_apache_c(
            ncol,
            nlev,
            nplev,
            lescale_flag,
            17500.0,
            _ptr_f64(ak_f),
            _ptr_f64(bk_f),
            _ptr_f64(ps_f),
            _ptr_f64(orog_f),
            _ptr_f64(orog2_f),
            _ptr_f64(t_f),
            _ptr_f64(u_f),
            _ptr_f64(v_f),
            _ptr_f64(q_f),
            _ptr_f64(ps2_f),
            _ptr_f64(plev_f),
            _ptr_f64(pt2),
            _ptr_f64(pu2),
            _ptr_f64(pv2),
            _ptr_f64(pq2),
        )
        apache_out[label] = {
            "t": np.ascontiguousarray(pt2).tolist(),
            "u": np.ascontiguousarray(pu2).tolist(),
            "v": np.ascontiguousarray(pv2).tolist(),
            "q": np.ascontiguousarray(pq2).tolist(),
        }

    # GPPVO
    vor_f = _f64(vor)
    ptm_f = _f64(ptm)
    ptl_f = _f64(ptl)
    pspm_f = _f64(pspm)
    pspl_f = _f64(pspl)
    gppvo_pvo = _f64(np.zeros((ncol, nlev)))
    gppvo_teta = _f64(np.zeros((ncol, nlev)))
    lib.cy49r1_gppvo_c(
        ncol,
        nlev,
        _ptr_f64(ak_f),
        _ptr_f64(bk_f),
        _ptr_f64(ps_f),
        _ptr_f64(cori_f),
        _ptr_f64(vor_f),
        _ptr_f64(u_f),
        _ptr_f64(v_f),
        _ptr_f64(t_f),
        _ptr_f64(q_f),
        _ptr_f64(ptm_f),
        _ptr_f64(ptl_f),
        _ptr_f64(pspm_f),
        _ptr_f64(pspl_f),
        _ptr_f64(gppvo_pvo),
        _ptr_f64(gppvo_teta),
    )

    # SPPGUST (CY49R1 ZUGN=7.20, RKAP=0.4, RPARZI=1000.0)
    # Match FullPos zeta = pbl_height / obukhov_length via PBUOM = -(u_star^3) / (0.4 * obukhov_length)
    n_gust = 8
    z0m = np.array([0.03, 0.15, 0.50, 0.01, 0.25, 0.80, 0.05, 0.10], dtype=np.float64)
    u10 = np.array([8.0, 12.0, 5.0, 15.0, -7.0, 10.0, 0.0, 3.5], dtype=np.float64)
    v10 = np.array([6.0, -5.0, 0.0, 8.0, 4.0, -9.0, 0.0, -2.5], dtype=np.float64)
    ustar = np.array([0.45, 0.65, 0.30, 0.80, 0.40, 0.55, 0.15, 0.25], dtype=np.float64)
    obukhov = np.array(
        [-50.0, -20.0, -200.0, 1.0e12, 100.0, -10.0, -100.0, 40.0], dtype=np.float64
    )
    pbuom = -(ustar**3) / (0.4 * obukhov)
    pbuom[3] = 0.0  # neutral
    pgust = _f64(np.zeros(n_gust))
    lib.cy49r1_sppgust_c(
        n_gust,
        _ptr_f64(_f64(z0m)),
        _ptr_f64(_f64(pbuom)),
        _ptr_f64(_f64(ustar)),
        _ptr_f64(_f64(u10)),
        _ptr_f64(_f64(v10)),
        1000.0,
        0.4,
        _ptr_f64(pgust),
    )

    return {
        "l31_columns": {
            "ncol": ncol,
            "nlev": nlev,
            "ak": ak.tolist(),
            "bk": bk.tolist(),
            "ps": ps.tolist(),
            "orog_geopotential": orog.tolist(),
            "target_orog_geopotential": orog2.tolist(),
            "t": t.tolist(),
            "q": q.tolist(),
            "ql": ql.tolist(),
            "qi": qi.tolist(),
            "u": u.tolist(),
            "v": v.tolist(),
            "plevs_pa": plev.tolist(),
            "eta_levels": eta_levels.tolist(),
            "theta_target_k": theta_target,
            "pv_target_pvu": pv_target,
            "isotherm_temp_k": pxtemp,
            "coriolis": coriolis.tolist(),
            "vor": vor.tolist(),
            "ptm": ptm.tolist(),
            "ptl": ptl.tolist(),
            "pspm": pspm.tolist(),
            "pspl": pspl.tolist(),
            "pv_monotone": pv_mono.tolist(),
            "golden": {
                "ppq": np.ascontiguousarray(pqpp).tolist(),
                "ppt": np.ascontiguousarray(ptpp_dry).tolist(),
                "ppt_moist_orog": np.ascontiguousarray(ptpp).tolist(),
                "ppu": np.ascontiguousarray(pupp).tolist(),
                "ppv": np.ascontiguousarray(pvpp).tolist(),
                "ppgeop": np.ascontiguousarray(pzpp).tolist(),
                "pppmer_msl": np.ascontiguousarray(pmsl).tolist(),
                "pppmer_qnh": np.ascontiguousarray(pqnh).tolist(),
                "troplev_thermal_1idx": kltrop_th.tolist(),
                "troplev_humidity_1idx": kltrop_hu.tolist(),
                "fpcincape": {
                    "cape": np.ascontiguousarray(cape).tolist(),
                    "cin": np.ascontiguousarray(cin).tolist(),
                    "klcl_1idx": klcl.tolist(),
                    "kfcl_1idx": kfcl.tolist(),
                    "klnb_1idx": klnb.tolist(),
                },
                "ppthpw": np.ascontiguousarray(thpw).tolist(),
                "ppltw_geo": np.ascontiguousarray(ppltw_geo).tolist(),
                "ppltw_pres": np.ascontiguousarray(ppltw_pres[:, 0]).tolist(),
                "ppleta_presf": np.ascontiguousarray(eta_presf).tolist(),
                "pplteta_pres": np.ascontiguousarray(theta_pres).tolist(),
                "ppltp_pres": np.ascontiguousarray(pv_pres).tolist(),
                "fpps_ps2": np.ascontiguousarray(ps2_f).tolist(),
                "apache": apache_out,
                "gppvo_pv": np.ascontiguousarray(gppvo_pvo).tolist(),
                "gppvo_theta": np.ascontiguousarray(gppvo_teta).tolist(),
            },
        },
        "sppgust_10m": {
            "n": n_gust,
            "c_ugn": 7.20,
            "rkap": 0.4,
            "pbl_height": 1000.0,
            "z0m": z0m.tolist(),
            "u10": u10.tolist(),
            "v10": v10.tolist(),
            "u_star": ustar.tolist(),
            "obukhov_length": obukhov.tolist(),
            "pbuom": pbuom.tolist(),
            "golden_gust": np.ascontiguousarray(pgust).tolist(),
        },
    }


def _build_horizontal_case(lib: ctypes.CDLL) -> dict[str, Any]:
    ndglg, ndlon = 16, 32  # F8 regular Gaussian grid
    nodes, _ = np.polynomial.legendre.leggauss(ndglg)
    gauss_lat_rad = np.ascontiguousarray(np.arcsin(nodes)[::-1], dtype=np.float64)
    gauss_lat_deg = np.rad2deg(gauss_lat_rad)
    src_lon_deg = np.arange(ndlon, dtype=np.float64) * (360.0 / ndlon)
    src_lon_rad = np.deg2rad(src_lon_deg)

    lat2d = gauss_lat_rad[:, None]
    lon2d = src_lon_rad[None, :]
    src_field = (
        280.0
        + 25.0 * (np.cos(lat2d) ** 2)
        + 12.0 * np.sin(2.0 * lat2d) * np.cos(lon2d)
        + 6.0 * np.cos(lat2d) * np.sin(2.0 * lon2d - 0.4)
        + 3.5 * np.exp(-((lat2d - 0.3) ** 2) / 0.15) * np.cos(3.0 * lon2d)
    )

    # LL30.0 target coordinates (cell-centered regular 30-deg grid: 6 x 12)
    tgt_lats_deg = np.array([75.0, 45.0, 15.0, -15.0, -45.0, -75.0], dtype=np.float64)
    tgt_lons_deg = np.arange(0.0, 360.0, 30.0, dtype=np.float64)
    nlat_out, nlon_out = tgt_lats_deg.size, tgt_lons_deg.size
    glat, glon = np.meshgrid(
        np.deg2rad(tgt_lats_deg), np.deg2rad(tgt_lons_deg), indexing="ij"
    )
    plat_flat = _f64(glat.ravel())
    plon_flat = _f64(glon.ravel())
    kend = int(plat_flat.size)

    # PSRC in Fortran has shape (NDLON, NDGLG), so transpose src_field [nlat, nlon] before _f64!
    psrc_f = _f64(src_field.T)
    platin_f = _f64(gauss_lat_rad)
    pout_bil = _f64(np.zeros(kend))
    pout_q12 = _f64(np.zeros(kend))
    pout_mono = _f64(np.zeros(kend))

    lib.cy49r1_horiz_regular_c(
        ndglg,
        ndlon,
        kend,
        _ptr_f64(platin_f),
        _ptr_f64(psrc_f),
        _ptr_f64(plat_flat),
        _ptr_f64(plon_flat),
        _ptr_f64(pout_bil),
        _ptr_f64(pout_q12),
        _ptr_f64(pout_mono),
    )

    return {
        "f8_to_ll30": {
            "source_grid": "F8",
            "target_grid": "LL30.0",
            "src_nlat": ndglg,
            "src_nlon": ndlon,
            "tgt_nlat": nlat_out,
            "tgt_nlon": nlon_out,
            "src_lats_deg": gauss_lat_deg.tolist(),
            "src_lons_deg": src_lon_deg.tolist(),
            "tgt_lats_deg": tgt_lats_deg.tolist(),
            "tgt_lons_deg": tgt_lons_deg.tolist(),
            "src_field": src_field.tolist(),
            "golden_fpint4_bilinear": np.ascontiguousarray(pout_bil)
            .reshape(nlat_out, nlon_out)
            .tolist(),
            "golden_fpint12_quadratic12": np.ascontiguousarray(pout_q12)
            .reshape(nlat_out, nlon_out)
            .tolist(),
            "golden_fpint12_quasimonotone": np.ascontiguousarray(pout_mono)
            .reshape(nlat_out, nlon_out)
            .tolist(),
        }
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
        "--out-dir",
        type=pathlib.Path,
        default=DEFAULT_OUT_DIR,
        help="Output directory for Golden JSON fixtures.",
    )
    parser.add_argument(
        "--fc",
        default="gfortran",
        help="Fortran compiler executable (default: gfortran).",
    )
    args = parser.parse_args()

    if not args.openifs_root and not args.fetch_upstream:
        parser.error("Specify --openifs-root PATH or --fetch-upstream")

    compiler_env = _compiler_summary(args.fc)
    tmp_path = pathlib.Path(tempfile.mkdtemp(prefix="cy49r1_build_"))
    try:
        if args.openifs_root is not None:
            openifs_root = args.openifs_root.resolve()
        else:
            openifs_root = tmp_path / "openifs_src"
            _fetch_upstream_tree(openifs_root)

        so_path = _compile_cy49r1_shared(openifs_root, tmp_path / "build", fc=args.fc)
        lib = _bind_library(so_path)

        base_prov = {
            "schema_version": GOLDEN_SCHEMA_VERSION,
            "upstream_repo": OPENIFS_REPO,
            "upstream_version": OPENIFS_VERSION,
            "upstream_commit_sha": OPENIFS_COMMIT,
            "compiler_or_env": compiler_env,
            "generated_by": "tools/golden_drivers/gen_openifs_cy49r1.py",
        }

        vert_payload = {
            "provenance": {
                **base_prov,
                "routine_or_api": (
                    "GPHPRE,GPRCP,CTSTAR,PPINIT,PPFLEV,PPQ,PPT,PPUV,PPGEOP,PPPMER,"
                    "TROPLEV,FPCINCAPE,PPTHPW,PPLTW,PPLETA,PPLTETA,PPLTP,FPPS,APACHE,"
                    "GPPVO,SPPGUST"
                ),
            },
            "cases": _build_vertical_case(lib),
        }
        horiz_payload = {
            "provenance": {
                **base_prov,
                "routine_or_api": "SUHOW1,SUHOW2,SUHOX1,FPINT4,FPINT12",
            },
            "cases": _build_horizontal_case(lib),
        }

        write_golden_fixture(
            args.out_dir / "openifs_cy49r1_vertical_v1.json",
            vert_payload,
            repo_root=REPO_ROOT,
        )
        write_golden_fixture(
            args.out_dir / "openifs_cy49r1_horizontal_v1.json",
            horiz_payload,
            repo_root=REPO_ROOT,
        )
    finally:
        # ctypes keeps the shared library mapped on NFS until exit; ignore busy .nfs* unlinks
        shutil.rmtree(tmp_path, ignore_errors=True)


if __name__ == "__main__":
    main()
