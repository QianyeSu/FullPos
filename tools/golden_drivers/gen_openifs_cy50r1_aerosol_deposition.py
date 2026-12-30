#!/usr/bin/env python3
"""Compile OpenIFS CY50R1 Fortran routines via gfortran and emit golden JSON.

Generates ``tests/fixtures/golden/openifs_cy50r1_aerosol_deposition_v1.json`` from
unmodified pinned OpenIFS CY50R1 sources (Adehill/openifs at commit
``19586bc5de41a2713a6f112bae071336b8792e0d``). Upstream ``.F90`` files stay outside
git and may be passed via ``--openifs-root`` or fetched transiently into a temporary
directory.
"""

from __future__ import annotations

import argparse
import ctypes
import os
import shutil
import subprocess
import sys
import tempfile
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_REPO_ROOT / "tools"))

from golden_reference import (  # noqa: E402
    GOLDEN_SCHEMA_VERSION,
    load_golden_fixture,
    write_golden_fixture,
)

OPENIFS_REPO = "https://github.com/Adehill/openifs"
OPENIFS_VERSION = "CY50R1"
OPENIFS_COMMIT = "19586bc5de41a2713a6f112bae071336b8792e0d"
RAW_BASE = f"https://raw.githubusercontent.com/Adehill/openifs/{OPENIFS_COMMIT}"

UPSTREAM_PARKIND = "ifs-source/surf/offline/driver/parkind1.F90"
UPSTREAM_HEADERS = ("ifs-source/arpifs/function/fcttim.func.h",)
UPSTREAM_MODULE_SRCS = (
    "ifs-source/arpifs/module/yoe_aerodiag.F90",
    "ifs-source/arpifs/module/drydep_par.F90",
    "ifs-source/arpifs/module/drydep_par_gc.F90",
    "ifs-source/arpifs/module/yoeaeratm.F90",
    "ifs-source/arpifs/module/yoeaersnk.F90",
)
UPSTREAM_PHYSICS_SRCS = (
    "ifs-source/arpifs/phys_ec/aer_dcoff.F90",
    "ifs-source/arpifs/phys_ec/aer_eqsam4clim.F90",
    "ifs-source/arpifs/phys_ec/aer_eqsam4clim_ifs.F90",
    "ifs-source/arpifs/phys_ec/aer_vgrav.F90",
    "ifs-source/arpifs/phys_ec/aer_drydepvel.F90",
    "ifs-source/arpifs/phys_ec/aer_drydepvelem20.F90",
    "ifs-source/arpifs/phys_ec/aer_drydepvelzh14.F90",
    "ifs-source/arpifs/phys_ec/ddr_we_season.F90",
    "ifs-source/arpifs/phys_ec/ddr_zh_season.F90",
    "ifs-source/arpifs/phys_ec/ddr_zh_seasonone.F90",
    "ifs-source/arpifs/phys_ec/ddr_laminar_res.F90",
    "ifs-source/arpifs/phys_ec/ddr_laminar_res_gc.F90",
    "ifs-source/arpifs/phys_ec/ddr_surf_res1.F90",
    "ifs-source/arpifs/phys_ec/ddr_surf_res_gc.F90",
    "ifs-source/arpifs/phys_ec/ddr_surf_res_gc_v2.F90",
    "ifs-source/arpifs/phys_ec/depvel_wsl.F90",
    "ifs-source/arpifs/phys_ec/depvel_gc.F90",
)
ALL_UPSTREAM_PATHS = (
    UPSTREAM_PARKIND,
    *UPSTREAM_HEADERS,
    *UPSTREAM_MODULE_SRCS,
    *UPSTREAM_PHYSICS_SRCS,
)

STUB_INCLUDES = (
    "abor1.intfb.h",
    "posnam.intfb.h",
    "namcompo.nam.h",
    "namcst.nam.h",
    "namrip0.nam.h",
    "aer_dcoff.intfb.h",
    "aer_drydepvel.intfb.h",
    "aer_drydepvelem20.intfb.h",
    "aer_drydepvelzh14.intfb.h",
    "aer_eqsam4clim.intfb.h",
    "aer_vgrav.intfb.h",
    "ddr_laminar_res.intfb.h",
    "ddr_laminar_res_gc.intfb.h",
    "ddr_surf_res1.intfb.h",
    "ddr_surf_res_gc.intfb.h",
    "ddr_surf_res_gc_v2.intfb.h",
    "ddr_we_season.intfb.h",
    "ddr_zh_season.intfb.h",
    "ddr_zh_seasonone.intfb.h",
)

SHIM_PATH = (
    Path(__file__).resolve().with_name("openifs_cy50r1_aerosol_deposition_shim.F90")
)
DEFAULT_OUT_PATH = (
    _REPO_ROOT
    / "tests"
    / "fixtures"
    / "golden"
    / "openifs_cy50r1_aerosol_deposition_v1.json"
)


def _fetch_upstream(dst_root: Path) -> None:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    for rel in ALL_UPSTREAM_PATHS:
        target = dst_root / rel
        if target.is_file():
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        url = f"{RAW_BASE}/{rel}"
        with opener.open(url, timeout=30) as resp:
            target.write_bytes(resp.read())


def _compile_unit(
    fc: str,
    src: Path,
    obj: Path,
    *,
    include_dirs: list[Path],
    mod_dir: Path,
) -> None:
    cmd = [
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


def _compile_shared(openifs_root: Path, build_dir: Path, *, fc: str) -> Path:
    for rel in ALL_UPSTREAM_PATHS:
        p = openifs_root / rel
        if not p.is_file():
            raise FileNotFoundError(f"Missing pinned CY50R1 upstream file: {p}")

    shim_text = SHIM_PATH.read_text(encoding="utf-8")
    split_wrappers = "! === SPLIT_CY50R1_AERDEP_WRAPPERS ==="
    stubs_src_text, wrappers_src_text = shim_text.split(split_wrappers, maxsplit=1)
    late_marker = "MODULE TYPE_MODEL"
    early_stubs_text, late_stubs_text = stubs_src_text.split(late_marker, maxsplit=1)
    late_stubs_text = late_marker + late_stubs_text

    build_dir.mkdir(parents=True, exist_ok=True)
    early_stubs_src = build_dir / "cy50r1_early_stubs.F90"
    late_stubs_src = build_dir / "cy50r1_late_stubs.F90"
    wrappers_src = build_dir / "cy50r1_aerdep_wrappers.F90"
    early_stubs_src.write_text(early_stubs_text, encoding="utf-8")
    late_stubs_src.write_text(late_stubs_text, encoding="utf-8")
    wrappers_src.write_text(wrappers_src_text, encoding="utf-8")

    gen_inc_dir = build_dir / "include"
    gen_inc_dir.mkdir(parents=True, exist_ok=True)
    for inc_name in STUB_INCLUDES:
        (gen_inc_dir / inc_name).write_text("", encoding="utf-8")

    mod_dir = build_dir / "mod"
    obj_dir = build_dir / "obj"
    mod_dir.mkdir(parents=True, exist_ok=True)
    obj_dir.mkdir(parents=True, exist_ok=True)

    include_dirs = [
        gen_inc_dir,
        openifs_root / "ifs-source" / "arpifs" / "function",
    ]
    units: list[Path] = [
        openifs_root / UPSTREAM_PARKIND,
        early_stubs_src,
        *(openifs_root / rel for rel in UPSTREAM_MODULE_SRCS),
        late_stubs_src,
        *(openifs_root / rel for rel in UPSTREAM_PHYSICS_SRCS),
        wrappers_src,
    ]

    objs: list[Path] = []
    for idx, src in enumerate(units):
        obj = obj_dir / f"{idx:03d}_{src.stem}.o"
        _compile_unit(fc, src, obj, include_dirs=include_dirs, mod_dir=mod_dir)
        objs.append(obj)

    so_path = build_dir / "libopenifs_cy50r1_aerdep_golden.so"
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


def _bind_library(so_path: Path) -> ctypes.CDLL:
    lib = ctypes.CDLL(str(so_path))
    c_dp = ctypes.POINTER(ctypes.c_double)
    c_ip = ctypes.POINTER(ctypes.c_int)
    c_i = ctypes.c_int
    c_d = ctypes.c_double
    c_cp = ctypes.c_char_p

    lib.cy50r1_aer_eqsam4clim_c.argtypes = [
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
    ]
    lib.cy50r1_aer_eqsam4clim_ifs_c.argtypes = [
        c_i,
        c_i,
        c_ip,
        c_d,
        *(c_dp for _ in range(41)),
    ]
    lib.cy50r1_aer_vgrav_c.argtypes = [c_i, c_d, c_d, c_d, c_d, c_d, c_dp]
    lib.cy50r1_aer_drydepvel_c.argtypes = [
        c_i,
        c_i,
        c_i,
        c_i,
        *(c_d for _ in range(9)),
        c_dp,
    ]
    lib.cy50r1_ddr_season_c.argtypes = [
        c_i,
        c_i,
        c_i,
        c_i,
        c_dp,
        c_ip,
        c_ip,
        c_ip,
        c_ip,
    ]
    lib.cy50r1_ddr_laminar_res_c.argtypes = [
        c_i,
        c_i,
        c_dp,
        c_dp,
        c_dp,
        c_dp,
        c_dp,
        c_dp,
    ]
    lib.cy50r1_ddr_surf_res_c.argtypes = [
        c_i,
        c_i,
        c_i,
        c_i,
        c_cp,
        c_d,
        c_d,
        c_d,
        c_d,
        c_dp,
        c_d,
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
    ]
    lib.cy50r1_depvel_c.argtypes = [
        c_i,
        c_i,
        c_i,
        c_i,
        c_i,
        c_i,
        c_cp,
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
    ]
    for fn in (
        lib.cy50r1_aer_eqsam4clim_c,
        lib.cy50r1_aer_eqsam4clim_ifs_c,
        lib.cy50r1_aer_vgrav_c,
        lib.cy50r1_aer_drydepvel_c,
        lib.cy50r1_ddr_season_c,
        lib.cy50r1_ddr_laminar_res_c,
        lib.cy50r1_ddr_surf_res_c,
        lib.cy50r1_depvel_c,
    ):
        fn.restype = None
    return lib


def _dp(arr: np.ndarray) -> Any:
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double))


def _ip(arr: np.ndarray) -> Any:
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int))


def _f64(data: Any) -> np.ndarray:
    return np.ascontiguousarray(data, dtype=np.float64)


def _i32(data: Any) -> np.ndarray:
    return np.ascontiguousarray(data, dtype=np.int32)


def _ff64(data: Any) -> np.ndarray:
    return np.asfortranarray(data, dtype=np.float64)


def _build_eqsam4clim_case(lib: ctypes.CDLL) -> dict[str, Any]:
    points = [
        # (P, T, RH, nh4, na, k, ca, mg, so4, hso4, no3, cl, ql, pr, wh2o_in, dd)
        (
            101325.0,
            293.15,
            0.85,
            8e-8,
            5e-9,
            1e-9,
            2e-9,
            1e-9,
            3e-8,
            0.0,
            6e-8,
            5e-9,
            0.0,
            0.0,
            0.0,
            2e-7,
        ),
        (
            95000.0,
            285.0,
            0.35,
            1e-8,
            0.0,
            0.0,
            0.0,
            0.0,
            4e-8,
            0.0,
            5e-8,
            0.0,
            0.0,
            0.0,
            0.0,
            1.5e-7,
        ),
        (
            85000.0,
            278.0,
            0.72,
            1.2e-7,
            2e-8,
            3e-9,
            8e-9,
            4e-9,
            4e-8,
            1e-9,
            9e-8,
            2e-8,
            2e-4,
            5e-5,
            1e-10,
            3e-7,
        ),
        (
            100000.0,
            300.0,
            0.92,
            4e-8,
            1.5e-7,
            2e-9,
            1e-8,
            1e-8,
            2e-8,
            0.0,
            3e-8,
            1.4e-7,
            0.0,
            0.0,
            0.0,
            5e-7,
        ),
        (
            70000.0,
            260.0,
            0.65,
            2e-8,
            0.0,
            0.0,
            1.5e-8,
            0.0,
            2.5e-8,
            0.0,
            4e-8,
            0.0,
            1e-4,
            0.0,
            0.0,
            2.5e-7,
        ),
        (
            50000.0,
            245.0,
            0.50,
            5e-9,
            0.0,
            0.0,
            0.0,
            0.0,
            1e-8,
            0.0,
            2e-9,
            0.0,
            0.0,
            0.0,
            0.0,
            1e-7,
        ),
        (
            101325.0,
            290.0,
            0.78,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            1e-12,
            0.0,
            1e-12,
            0.0,
            0.0,
            0.0,
            0.0,
            2e-7,
        ),
        (
            98000.0,
            288.0,
            0.88,
            6e-8,
            1e-8,
            5e-9,
            2e-8,
            5e-9,
            3.5e-8,
            0.0,
            5e-8,
            1e-8,
            3e-4,
            2e-4,
            0.0,
            4e-7,
        ),
    ]
    names = [
        "aer_water",
        "total_water",
        "hno3_gas",
        "hcl_gas",
        "nh3_gas",
        "h2so4_gas",
        "nh4_aq",
        "nh4_solid",
        "no3_aq",
        "no3_solid",
        "no3_na",
        "no3_ca",
        "no3_other",
        "pm_dry_umol",
        "pm_aq_umol",
        "pm_dry_ug",
        "pm_total_ug",
        "wet_density",
        "volume",
        "ph",
        "aer_ph",
        "cloud_ph",
        "rain_ph",
        "h_plus",
        "growth_factor",
        "domain",
    ]
    out: dict[str, list[float]] = {k: [] for k in names}
    cols: dict[str, list[float]] = {
        k: []
        for k in (
            "pressure",
            "temperature",
            "rh",
            "nh4",
            "na",
            "k",
            "ca",
            "mg",
            "so4",
            "hso4",
            "no3",
            "cl",
            "cloud_water",
            "rain_water",
            "aer_water_in",
            "dry_diameter",
        )
    }
    for row in points:
        (pp, tt, rh, nh4, na, kk, ca, mg, so4, hso4, no3, cl, plp, prp, wh_in, dd) = row
        for key, val in zip(cols, row, strict=False):
            cols[key].append(val)
        wh = _f64([wh_in])
        ypa = _f64([nh4, na, kk, ca, mg])
        yps = np.zeros(5, dtype=np.float64)
        yma = _f64([so4, hso4, no3, cl])
        yms = np.zeros(4, dtype=np.float64)
        yg = np.zeros(4, dtype=np.float64)
        lskip = ctypes.c_int(0)
        scalars = [ctypes.c_double(0.0) for _ in range(17)]
        lib.cy50r1_aer_eqsam4clim_c(
            pp,
            tt,
            rh,
            plp,
            prp,
            dd,
            _dp(wh),
            _dp(ypa),
            _dp(yps),
            _dp(yma),
            _dp(yms),
            _dp(yg),
            ctypes.byref(lskip),
            *(ctypes.byref(s) for s in scalars),
        )
        (
            xad,
            xspm,
            xapm,
            xpms,
            xpmt,
            xrho,
            xvol,
            xph,
            xhp,
            xgf,
            n2na,
            n2ca,
            n2oth,
            aph,
            cph,
            rph,
            awat,
        ) = [s.value for s in scalars]
        vals = {
            "aer_water": float(awat),
            "total_water": float(wh[0]),
            "hno3_gas": float(yg[0]),
            "hcl_gas": float(yg[1]),
            "nh3_gas": float(yg[2]),
            "h2so4_gas": float(yg[3]),
            "nh4_aq": float(ypa[0]),
            "nh4_solid": float(yps[0]),
            "no3_aq": float(yma[2]),
            "no3_solid": float(yms[2]),
            "no3_na": float(n2na),
            "no3_ca": float(n2ca),
            "no3_other": float(n2oth),
            "pm_dry_umol": float(xspm),
            "pm_aq_umol": float(xapm),
            "pm_dry_ug": float(xpms),
            "pm_total_ug": float(xpmt),
            "wet_density": float(xrho),
            "volume": float(xvol),
            "ph": float(xph),
            "aer_ph": float(aph),
            "cloud_ph": float(cph),
            "rain_ph": float(rph),
            "h_plus": float(xhp),
            "growth_factor": float(xgf),
            "domain": float(xad),
        }
        for k, v in vals.items():
            out[k].append(v)
    return {"inputs": cols, "outputs": out}


def _build_eqsam4clim_ifs_case(lib: ctypes.CDLL) -> dict[str, Any]:
    ncol, nlev = 2, 14
    dt = 900.0
    k_trop_py = _i32([0, 1])
    klevtrop_f = _i32(k_trop_py + 1)

    p_col = np.linspace(10000.0, 100000.0, nlev)
    pressure = np.vstack([p_col, p_col * 0.98])
    temperature = np.vstack(
        [np.linspace(215.0, 295.0, nlev), np.linspace(218.0, 288.0, nlev)]
    )
    rho = pressure / (287.058 * temperature)
    dz = np.full((ncol, nlev), 900.0, dtype=np.float64)
    dp = np.full((ncol, nlev), 6500.0, dtype=np.float64)
    rh = np.vstack([np.linspace(0.25, 0.88, nlev), np.linspace(0.35, 0.76, nlev)])

    prof = np.linspace(0.2, 1.5, nlev)
    so4 = np.vstack([1.8e-9 * prof, 1.2e-9 * prof])
    no3_1 = np.vstack([1.1e-9 * prof, 0.7e-9 * prof])
    no3_2 = np.vstack([0.6e-9 * prof, 0.5e-9 * prof])
    nh4 = np.vstack([1.5e-9 * prof, 0.9e-9 * prof])
    nh3 = np.vstack([1.0e-9 * prof, 0.8e-9 * prof])
    hno3 = np.vstack([0.8e-9 * prof, 0.6e-9 * prof])
    dust1 = np.vstack([2e-9 * prof, 4e-9 * prof])
    dust2 = np.vstack([5e-9 * prof, 8e-9 * prof])
    dust3 = np.vstack([2e-9 * prof, 3e-9 * prof])
    om1 = np.vstack([1e-9 * prof, 0.8e-9 * prof])
    om2 = np.vstack([2e-9 * prof, 1.5e-9 * prof])
    bc1 = np.full((ncol, nlev), 2e-10, dtype=np.float64)
    bc2 = np.full((ncol, nlev), 3e-10, dtype=np.float64)
    soa1 = np.vstack([5e-10 * prof, 3e-10 * prof])
    soa2 = np.vstack([4e-10 * prof, 2e-10 * prof])
    ss1 = np.vstack([2e-9 * prof, 1e-10 * prof])
    ss2 = np.vstack([6e-9 * prof, 2e-10 * prof])
    ss3 = np.vstack([4e-9 * prof, 1e-10 * prof])
    ql = np.zeros((ncol, nlev), dtype=np.float64)
    ql[0, 10:13] = 2e-4
    qi = np.zeros((ncol, nlev), dtype=np.float64)
    cloud_frac = np.zeros((ncol, nlev), dtype=np.float64)
    cloud_frac[0, 10:13] = 0.6
    precip_cov = np.zeros((ncol, nlev), dtype=np.float64)
    precip_cov[0, 11:] = 0.4
    flxr = np.zeros((ncol, nlev + 1), dtype=np.float64)
    flxr[0, 11:] = 5e-5
    flxs = np.zeros((ncol, nlev + 1), dtype=np.float64)
    flxrc = np.zeros((ncol, nlev + 1), dtype=np.float64)
    flxsc = np.zeros((ncol, nlev + 1), dtype=np.float64)
    frac_ca1 = _f64([0.04, 0.08])
    frac_ca2 = _f64([0.05, 0.07])
    aer_ph_in = np.full((ncol, nlev), 4.5, dtype=np.float64)
    cloud_ph_in = np.full((ncol, nlev), 5.2, dtype=np.float64)
    rain_ph_in = np.full((ncol, nlev), 5.6, dtype=np.float64)

    f_in = [
        _ff64(a)
        for a in (
            pressure,
            so4,
            no3_1,
            no3_2,
            nh4,
            nh3,
            hno3,
            dust1,
            dust2,
            dust3,
            om1,
            om2,
            bc1,
            bc2,
            soa1,
            soa2,
            ss1,
            ss2,
            ss3,
            rho,
            dz,
            rh,
            temperature,
            dp,
        )
    ]
    f_ca = [_f64(frac_ca1), _f64(frac_ca2)]
    f_cl = [
        _ff64(a) for a in (ql, qi, flxr, flxs, flxrc, flxsc, cloud_frac, precip_cov)
    ]

    ptno3_1 = np.zeros((ncol, nlev), dtype=np.float64, order="F")
    ptno3_2 = np.zeros((ncol, nlev), dtype=np.float64, order="F")
    ptnh4 = np.zeros((ncol, nlev), dtype=np.float64, order="F")
    pthno3 = np.zeros((ncol, nlev), dtype=np.float64, order="F")
    ptnh3 = np.zeros((ncol, nlev), dtype=np.float64, order="F")
    pfno3_1 = np.zeros(ncol, dtype=np.float64)
    pfno3_2 = np.zeros(ncol, dtype=np.float64)
    pfnh4 = np.zeros(ncol, dtype=np.float64)
    paerph = _ff64(aer_ph_in)
    pcloudph = _ff64(cloud_ph_in)
    prainph = _ff64(rain_ph_in)
    paerwat = np.zeros((ncol, nlev), dtype=np.float64, order="F")
    pad = np.zeros(ncol, dtype=np.float64)

    lib.cy50r1_aer_eqsam4clim_ifs_c(
        ncol,
        nlev,
        _ip(klevtrop_f),
        dt,
        *(_dp(a) for a in (*f_in, *f_ca, *f_cl)),
        _dp(ptno3_1),
        _dp(ptno3_2),
        _dp(ptnh4),
        _dp(pthno3),
        _dp(ptnh3),
        _dp(pfno3_1),
        _dp(pfno3_2),
        _dp(pfnh4),
        _dp(paerph),
        _dp(pcloudph),
        _dp(prainph),
        _dp(paerwat),
        _dp(pad),
    )

    return {
        "inputs": {
            "dt": dt,
            "k_trop": k_trop_py.tolist(),
            "pressure": pressure.tolist(),
            "temperature": temperature.tolist(),
            "rho": rho.tolist(),
            "dz": dz.tolist(),
            "dp": dp.tolist(),
            "rh": rh.tolist(),
            "so4": so4.tolist(),
            "no3_1": no3_1.tolist(),
            "no3_2": no3_2.tolist(),
            "nh4": nh4.tolist(),
            "nh3": nh3.tolist(),
            "hno3": hno3.tolist(),
            "dust1": dust1.tolist(),
            "dust2": dust2.tolist(),
            "dust3": dust3.tolist(),
            "om1": om1.tolist(),
            "om2": om2.tolist(),
            "bc1": bc1.tolist(),
            "bc2": bc2.tolist(),
            "soa1": soa1.tolist(),
            "soa2": soa2.tolist(),
            "ss1": ss1.tolist(),
            "ss2": ss2.tolist(),
            "ss3": ss3.tolist(),
            "ql": ql.tolist(),
            "cloud_frac": cloud_frac.tolist(),
            "precip_cov": precip_cov.tolist(),
            "flxr": flxr.tolist(),
            "flxs": flxs.tolist(),
            "flxrc": flxrc.tolist(),
            "flxsc": flxsc.tolist(),
            "frac_ca1": frac_ca1.tolist(),
            "frac_ca2": frac_ca2.tolist(),
            "aer_ph_in": aer_ph_in.tolist(),
            "cloud_ph_in": cloud_ph_in.tolist(),
            "rain_ph_in": rain_ph_in.tolist(),
        },
        "outputs": {
            "ptno3_1": np.asarray(ptno3_1).tolist(),
            "ptno3_2": np.asarray(ptno3_2).tolist(),
            "ptnh4": np.asarray(ptnh4).tolist(),
            "ptnh3": np.asarray(ptnh3).tolist(),
            "pthno3": np.asarray(pthno3).tolist(),
            "pfno3_1": pfno3_1.tolist(),
            "pfno3_2": pfno3_2.tolist(),
            "pfnh4": pfnh4.tolist(),
            "paerph": np.asarray(paerph).tolist(),
            "pcloudph": np.asarray(pcloudph).tolist(),
            "prainph": np.asarray(prainph).tolist(),
            "paerwat": np.asarray(paerwat).tolist(),
            "pad": pad.tolist(),
        },
    }


def _build_vgrav_case(lib: ctypes.CDLL) -> dict[str, Any]:
    cases = [
        (0, 2e-7, 1.6, 1.8e-5, 6.6e-8, 1760.0),
        (3, 2e-7, 1.6, 1.8e-5, 6.6e-8, 1760.0),
        (0, 2.5e-6, 2.0, 1.75e-5, 7.2e-8, 2600.0),
        (3, 2.5e-6, 2.0, 1.75e-5, 7.2e-8, 2600.0),
        (3, 1.2e-5, 1.8, 1.85e-5, 6.8e-8, 1182.7),
        (0, 5e-8, 1.5, 1.65e-5, 8.5e-8, 1500.0),
    ]
    out = []
    for kik, dp, sg, dv, mfp, rp in cases:
        v = ctypes.c_double(0.0)
        lib.cy50r1_aer_vgrav_c(kik, dp, sg, dv, mfp, rp, ctypes.byref(v))
        out.append(float(v.value))
    return {
        "moment": [c[0] for c in cases],
        "diameter": [c[1] for c in cases],
        "sigma": [c[2] for c in cases],
        "dvisc": [c[3] for c in cases],
        "mfpa": [c[4] for c in cases],
        "rho_p": [c[5] for c in cases],
        "v_grav": out,
    }


def _build_aer_drydepvel_case(lib: ctypes.CDLL) -> dict[str, Any]:
    samples = [
        # (season_we, veg_ifs, veg_zh, lai, rho_p, wet_d, sigma, z0m, ustar, T, rho_air, dust_rebound)
        (1, 3, 1, 4.2, 1760.0, 3.5e-7, 1.6, 0.8, 0.45, 290.0, 1.2, 0.2),
        (2, 5, 4, 2.5, 2600.0, 2.4e-6, 2.0, 0.4, 0.55, 285.0, 1.22, 0.5),
        (3, 8, 8, 0.1, 2600.0, 6.0e-6, 2.0, 0.02, 0.35, 302.0, 1.15, 1.0),
        (4, 15, 14, 0.0, 1182.7, 1.5e-6, 1.9, 0.001, 0.30, 280.0, 1.25, 0.0),
        (5, 12, 12, 0.0, 1800.0, 3.0e-7, 1.6, 0.005, 0.25, 260.0, 1.32, 0.0),
        (1, 6, 3, 5.5, 1760.0, 1.0e-5, 2.0, 1.1, 0.65, 298.0, 1.18, 0.7),
    ]
    schemes = {}
    for code, name in [(1, "zhang01"), (2, "zhang14"), (3, "emerson20")]:
        res = []
        for s in samples:
            vr = ctypes.c_double(0.0)
            lib.cy50r1_aer_drydepvel_c(code, *s, ctypes.byref(vr))
            res.append(float(vr.value))
        schemes[name] = res
    keys = [
        "season_we",
        "veg_ifs",
        "veg_zh",
        "lai",
        "rho_p",
        "wet_diameter",
        "sigma",
        "z0m",
        "ustar",
        "temperature",
        "rho_air",
        "dust_rebound",
    ]
    return {
        "inputs": {k: [s[i] for s in samples] for i, k in enumerate(keys)},
        "surface_resistance": schemes,
    }


def _build_season_case(lib: ctypes.CDLL) -> dict[str, Any]:
    lat_deg = np.array(
        [-75.0, -45.0, -25.0, -5.0, 12.0, 35.0, 52.0, 72.0], dtype=np.float64
    )
    lat = _f64(np.deg2rad(lat_deg))
    tile = _i32([2, 4, 8, 6, 1, 4, 5, 7])
    veg = _i32([12, 2, 8, 6, 15, 1, 7, 3])
    n = len(lat)
    out: dict[str, Any] = {}
    for code, name in [(1, "wesely"), (2, "zhang"), (3, "zhang_one")]:
        for month, day in [(1, 15), (4, 15), (7, 15), (10, 15)]:
            sea = np.zeros(n, dtype=np.int32)
            vg = np.zeros(n, dtype=np.int32)
            lib.cy50r1_ddr_season_c(
                code, n, month, day, _dp(lat), _ip(tile), _ip(veg), _ip(sea), _ip(vg)
            )
            out[f"{name}_m{month:02d}_d{day:02d}"] = {
                "month": month,
                "day": day,
                "season": sea.tolist(),
                "veg_type": vg.tolist(),
            }
    return {
        "inputs": {"lat": lat.tolist(), "tile": tile.tolist(), "veg_ifs": veg.tolist()},
        "schemes": out,
    }


def _build_laminar_case(lib: ctypes.CDLL) -> dict[str, Any]:
    ustar = _f64([0.1, 0.25, 0.45, 0.7, 1.1, 0.35])
    dimo = _f64([1.6, 2.0, 1.3, 1.9, 1.1, 1.8])
    ts = _f64([270.0, 285.0, 295.0, 305.0, 278.0, 290.0])
    pres = _f64([101325.0, 98000.0, 90000.0, 100500.0, 85000.0, 95000.0])
    molar = _f64([0.048, 0.064, 0.017, 0.063, 0.030, 0.046])
    n = len(ustar)
    rb_w = np.zeros(n, dtype=np.float64)
    rb_g = np.zeros(n, dtype=np.float64)
    lib.cy50r1_ddr_laminar_res_c(
        1, n, _dp(ustar), _dp(dimo), _dp(ts), _dp(pres), _dp(molar), _dp(rb_w)
    )
    lib.cy50r1_ddr_laminar_res_c(
        2, n, _dp(ustar), _dp(dimo), _dp(ts), _dp(pres), _dp(molar), _dp(rb_g)
    )
    return {
        "inputs": {
            "ustar": ustar.tolist(),
            "diffusivity_ratio": dimo.tolist(),
            "ts": ts.tolist(),
            "pressure": pres.tolist(),
            "molar_mass": molar.tolist(),
        },
        "wesely": rb_w.tolist(),
        "geos_chem": rb_g.tolist(),
    }


def _build_surf_res_case(lib: ctypes.CDLL) -> dict[str, Any]:
    ts = _f64([292.0, 276.0, 265.0, 298.0, 285.0, 270.0, 305.0, 288.0])
    fso = _f64([520.0, 80.0, 0.0, 750.0, 320.0, 120.0, 650.0, 410.0])
    rsto = _f64([140.0, 260.0, 0.0, 110.0, 190.0, 0.0, 350.0, 160.0])
    tile = _i32([4, 3, 5, 6, 1, 2, 8, 7])
    tile_nw = _i32([4, 4, 5, 6, 1, 2, 8, 7])
    sea_we = _i32([1, 2, 3, 1, 1, 4, 5, 3])
    veg = _i32([2, 4, 1, 6, 11, 1, 8, 3])
    lai = _f64([3.2, 4.1, 0.5, 5.8, 0.0, 0.0, 0.2, 2.8])
    csza = _f64([0.85, 0.35, -0.2, 0.95, 0.65, 0.25, 0.80, 0.55])
    pres = _f64(
        [101325.0, 99000.0, 95000.0, 100500.0, 101325.0, 88000.0, 97000.0, 93000.0]
    )
    itm = _f64([1.0 if t not in (1, 9) else 0.0 for t in tile])
    n = len(ts)

    species_specs = [
        ("O3", 0.01, 2300.0, 1.6, 1.0, 0.048),
        ("SO2", 1.0e5, 3100.0, 1.9, 0.0, 0.064),
        ("HNO3", 1.0e14, 0.0, 1.9, 0.0, 0.063),
        ("NH3", 1.0e5, 4100.0, 1.0, 0.0, 0.017),
    ]
    variants = [
        ("wesely", 1, 1),
        ("geos_chem", 2, 2),
        ("geos_chem_v2_k3", 3, 3),
        ("geos_chem_v2_k4", 3, 4),
    ]
    results: dict[str, Any] = {}
    for sp, hen, hexp, dimo, react, mw in species_specs:
        sp_b = sp.encode("ascii")
        sp_out: dict[str, list[float]] = {}
        for vname, code, kchem in variants:
            wrc = np.zeros(n, dtype=np.float64)
            lib.cy50r1_ddr_surf_res_c(
                code,
                kchem,
                n,
                len(sp_b),
                sp_b,
                hen,
                hexp,
                dimo,
                react,
                _dp(csza),
                mw,
                _dp(pres),
                _dp(ts),
                _dp(itm),
                _dp(fso),
                _dp(rsto),
                _ip(tile),
                _ip(tile_nw),
                _ip(sea_we),
                _ip(veg),
                _dp(lai),
                _dp(wrc),
            )
            sp_out[vname] = wrc.tolist()
        results[sp] = {
            "henry": hen,
            "henry_exp": hexp,
            "diffusivity_ratio": dimo,
            "reactivity": react,
            "molar_mass": mw,
            "rc": sp_out,
        }
    return {
        "inputs": {
            "ts": ts.tolist(),
            "solar_rad": fso.tolist(),
            "rsto": rsto.tolist(),
            "tile": tile.tolist(),
            "tile_nowet": tile_nw.tolist(),
            "season_we": sea_we.tolist(),
            "veg_type": veg.tolist(),
            "lai": lai.tolist(),
            "cos_sza": csza.tolist(),
            "pressure": pres.tolist(),
        },
        "species": results,
    }


def _build_depvel_case(lib: ctypes.CDLL) -> dict[str, Any]:
    # 5 columns x 8 IFS tiles
    pfrti = np.array(
        [
            [0.95, 0.0, 0.0, 0.05, 0.0, 0.0, 0.0, 0.0],  # water dom
            [0.0, 0.0, 0.65, 0.25, 0.0, 0.10, 0.0, 0.0],  # wet skin dom
            [0.0, 0.0, 0.05, 0.70, 0.0, 0.20, 0.0, 0.05],  # low veg dom
            [0.0, 0.0, 0.05, 0.15, 0.0, 0.75, 0.05, 0.0],  # high veg dom
            [0.0, 0.15, 0.0, 0.0, 0.25, 0.0, 0.0, 0.60],  # bare soil + snow mix
        ],
        dtype=np.float64,
    )
    lat = _f64(np.deg2rad([10.0, 48.0, 52.0, -12.0, 66.0]))
    pcvl = _f64([0.05, 0.60, 0.75, 0.20, 0.15])
    pcvh = _f64([0.0, 0.20, 0.15, 0.75, 0.05])
    plail = _f64([0.0, 2.5, 3.2, 1.5, 0.4])
    plaih = _f64([0.0, 4.0, 4.5, 5.8, 1.0])
    ktvl = _i32([15, 1, 2, 7, 9])
    ktvh = _i32([15, 3, 5, 6, 4])
    pcrl = _f64([0.0, 120.0, 150.0, 210.0, 300.0])
    pcrh = _f64([0.0, 180.0, 220.0, 130.0, 250.0])
    pcrhs = _f64([0.0, 350.0, 400.0, 500.0, 450.0])
    ts = _f64([296.0, 286.0, 290.0, 299.0, 270.0])
    fso = _f64([480.0, 210.0, 600.0, 720.0, 90.0])
    kclev = _f64([0.02, 0.015, 0.03, 0.04, 0.008])
    ustar = _f64([0.35, 0.28, 0.45, 0.55, 0.22])
    pres = _f64([101325.0, 99500.0, 100500.0, 98000.0, 94000.0])
    csza = _f64([0.82, 0.45, 0.88, 0.92, 0.20])
    month = 6
    n, ntiles = pfrti.shape
    pfrti_f = _ff64(pfrti)

    runs = [
        ("wesely_k1", 1, 1, "O3", 0.01, 2300.0, 1.6, 1.0, 0.048),
        ("geos_chem_k2_o3", 2, 2, "O3", 0.01, 2300.0, 1.6, 1.0, 0.048),
        ("geos_chem_k3_o3", 2, 3, "O3", 0.01, 2300.0, 1.6, 1.0, 0.048),
        ("geos_chem_k4_so2", 2, 4, "SO2", 1.0e5, 3100.0, 1.9, 0.0, 0.064),
        ("geos_chem_k3_hno3", 2, 3, "HNO3", 1.0e14, 0.0, 1.9, 0.0, 0.063),
    ]
    out: dict[str, Any] = {}
    for label, scheme_code, kchem, sp, hen, hexp, dimo, react, mw in runs:
        sp_b = sp.encode("ascii")
        vdep = np.zeros(n, dtype=np.float64)
        lib.cy50r1_depvel_c(
            scheme_code,
            kchem,
            n,
            ntiles,
            month,
            len(sp_b),
            sp_b,
            hen,
            hexp,
            dimo,
            react,
            mw,
            _dp(pfrti_f),
            _dp(lat),
            _dp(pcvl),
            _dp(pcvh),
            _dp(plail),
            _dp(plaih),
            _ip(ktvl),
            _ip(ktvh),
            _dp(pcrl),
            _dp(pcrh),
            _dp(pcrhs),
            _dp(ts),
            _dp(fso),
            _dp(kclev),
            _dp(ustar),
            _dp(pres),
            _dp(csza),
            _dp(vdep),
        )
        out[label] = {
            "scheme": "wesely" if scheme_code == 1 else "geos_chem",
            "kchem_drydep": kchem,
            "species": sp,
            "henry": hen,
            "henry_exp": hexp,
            "diffusivity_ratio": dimo,
            "reactivity": react,
            "molar_mass": mw,
            "v_dep": vdep.tolist(),
        }
    return {
        "inputs": {
            "month": month,
            "tile_fracs": pfrti.tolist(),
            "lat": lat.tolist(),
            "pcvl": pcvl.tolist(),
            "pcvh": pcvh.tolist(),
            "plail": plail.tolist(),
            "plaih": plaih.tolist(),
            "ktvl": ktvl.tolist(),
            "ktvh": ktvh.tolist(),
            "pcrl": pcrl.tolist(),
            "pcrh": pcrh.tolist(),
            "pcrhs": pcrhs.tolist(),
            "ts": ts.tolist(),
            "solar_rad": fso.tolist(),
            "kclev": kclev.tolist(),
            "ustar": ustar.tolist(),
            "pressure": pres.tolist(),
            "cos_sza": csza.tolist(),
        },
        "cases": out,
    }


def _build_payload(lib: ctypes.CDLL, fc: str) -> dict[str, Any]:
    proc = subprocess.run(
        [fc, "--version"], capture_output=True, text=True, check=False
    )
    fc_ver = (proc.stdout.splitlines() or [fc])[0].strip()
    return {
        "provenance": {
            "schema_version": GOLDEN_SCHEMA_VERSION,
            "upstream_repo": OPENIFS_REPO,
            "upstream_version": OPENIFS_VERSION,
            "upstream_commit_sha": OPENIFS_COMMIT,
            "routine_or_api": (
                "AER_EQSAM4CLIM, AER_EQSAM4CLIM_IFS, AER_VGRAV, "
                "AER_DRYDEPVEL/ZH14/EM20, DDR_WE/ZH/ZH_ONE_SEASON, "
                "DDR_LAMINAR_RES/GC, DDR_SURF_RES1/GC/GC_V2, DEPVEL_WSL/GC"
            ),
            "compiler_or_env": fc_ver,
            "generated_by": "tools/golden_drivers/gen_openifs_cy50r1_aerosol_deposition.py",
            "precision": "f64",
        },
        "cases": {
            "eqsam4clim": _build_eqsam4clim_case(lib),
            "eqsam4clim_ifs": _build_eqsam4clim_ifs_case(lib),
            "vgrav": _build_vgrav_case(lib),
            "aerosol_drydepvel": _build_aer_drydepvel_case(lib),
            "season_landuse": _build_season_case(lib),
            "laminar_res": _build_laminar_case(lib),
            "surf_res": _build_surf_res_case(lib),
            "gas_drydep": _build_depvel_case(lib),
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--openifs-root", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT_PATH)
    parser.add_argument("--fc", default=os.environ.get("FC", "gfortran"))
    parser.add_argument("--build-dir", type=Path, default=None)
    parser.add_argument("--keep-build", action="store_true")
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args(argv)

    if args.verify_only:
        load_golden_fixture(args.out)
        print(f"Verified golden fixture: {args.out}")
        return 0

    tmp_ctx: tempfile.TemporaryDirectory[str] | None = None
    if args.build_dir is not None:
        build_dir = args.build_dir
    else:
        tmp_ctx = tempfile.TemporaryDirectory(prefix="fullpos_aerdep_golden_")
        build_dir = Path(tmp_ctx.name)

    try:
        if args.openifs_root is not None:
            openifs_root = args.openifs_root
        else:
            openifs_root = build_dir / "openifs_src"
            _fetch_upstream(openifs_root)
        so_path = _compile_shared(openifs_root, build_dir, fc=args.fc)
        lib = _bind_library(so_path)
        payload = _build_payload(lib, args.fc)
        nbytes = write_golden_fixture(args.out, payload, repo_root=_REPO_ROOT)
        print(f"Wrote golden fixture {args.out} ({nbytes} bytes)")
    finally:
        if tmp_ctx is not None and not args.keep_build:
            tmp_ctx.cleanup()
        elif args.build_dir is not None and not args.keep_build and build_dir.exists():
            shutil.rmtree(build_dir, ignore_errors=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
