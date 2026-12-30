#!/usr/bin/env python3
"""Generate version-pinned official OpenIFS CY50R1 core Golden Reference fixtures.

Compiles unmodified OpenIFS CY50R1 routines (VERDERFE, VERINTS, TRIDIA, GPPRS0D,
FPHOR12, LAITLIF, LAITLI, FCGENERALIZED_GAMMA) plus SETUP_CLMICST and
SETUP_CONSTANTS together with ``openifs_cy50r1_core_shim.F90`` inside a temporary
build directory, executes all diagnostic cases, and emits
``tests/fixtures/golden/openifs_cy50r1_core_v1.json``.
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
SHIM_PATH = DRIVER_DIR / "openifs_cy50r1_core_shim.F90"
DEFAULT_OUT_DIR = REPO_ROOT / "tests" / "fixtures" / "golden"

UPSTREAM_PARKIND = "ifs-source/surf/offline/driver/parkind1.F90"

UPSTREAM_MODULE_SRCS: tuple[str, ...] = (
    "ifs-source/arpifs/module/yomdyncore.F90",
    "ifs-source/arpifs/module/yomcst.F90",
    "ifs-source/arpifs/module/yomclmicst.F90",
)

UPSTREAM_CORE_SRCS: tuple[str, ...] = (
    "ifs-source/arpifs/utility/fcgeneralized_gamma.F90",
    "ifs-source/algor/external/linalg/tridia.F90",
    "ifs-source/arpifs/utility/verderfe.F90",
    "ifs-source/arpifs/utility/verints.F90",
    "ifs-source/arpifs/adiab/gpprs0d.F90",
    "ifs-source/arpifs/adiab/gppsimrx.F90",
    "ifs-source/arpifs/fullpos/fphor12.F90",
    "ifs-source/arpifs/interpol/laitli.F90",
    "ifs-source/arpifs/interpol/laitlif.F90",
)

UPSTREAM_HEADERS: tuple[str, ...] = (
    "ifs-source/algor/interface/tridia.h",
    "ifs-source/arpifs/function/fcttrm.func.h",
)

ALL_UPSTREAM_PATHS: tuple[str, ...] = (
    (UPSTREAM_PARKIND,) + UPSTREAM_MODULE_SRCS + UPSTREAM_CORE_SRCS + UPSTREAM_HEADERS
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

_LAITLI_INTFB_H = """\
INTERFACE
SUBROUTINE LAITLI(KSLB1,KPROMA,KST,KEND,KFLEV,KFLDN,KFLDX,PDLAT,PDLO,KL0,PDVER,PXSL,PXF,LDADD)
USE PARKIND1, ONLY : JPIM, JPRB
INTEGER(KIND=JPIM), INTENT(IN) :: KSLB1, KPROMA, KST, KEND, KFLEV, KFLDN, KFLDX
INTEGER(KIND=JPIM), INTENT(IN) :: KL0(KPROMA, KFLEV, 1:2)
LOGICAL, INTENT(IN), OPTIONAL :: LDADD
REAL(KIND=JPRB), INTENT(IN) :: PDLAT(KPROMA, KFLEV), PDLO(KPROMA, KFLEV, 1:2), PDVER(KPROMA, KFLEV)
REAL(KIND=JPRB), INTENT(IN) :: PXSL(KSLB1*(KFLDX-KFLDN+1))
REAL(KIND=JPRB), INTENT(INOUT) :: PXF(KPROMA, KFLEV)
END SUBROUTINE LAITLI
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
    if src.name == "yomclmicst.F90":
        cmd.append("-fdefault-real-8")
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


def _compile_cy50r1_core_shared(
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
    marker = "! === SPLIT_CY50R1_CORE_WRAPPERS ==="
    if shim_text.count(marker) != 1:
        raise ValueError(f"Expected single {marker!r} marker in {SHIM_PATH}")
    stubs_src_text, wrappers_src_text = shim_text.split(marker, maxsplit=1)

    build_dir.mkdir(parents=True, exist_ok=True)
    stubs_src = build_dir / "cy50r1_core_stubs.F90"
    wrappers_src = build_dir / "cy50r1_core_wrappers.F90"
    stubs_src.write_text(stubs_src_text, encoding="utf-8")
    wrappers_src.write_text(wrappers_src_text, encoding="utf-8")

    gen_inc_dir = build_dir / "include"
    gen_inc_dir.mkdir(parents=True, exist_ok=True)
    (gen_inc_dir / "abor1.intfb.h").write_text(_ABOR1_INTFB_H, encoding="utf-8")
    (gen_inc_dir / "posnam.intfb.h").write_text(_POSNAM_INTFB_H, encoding="utf-8")
    (gen_inc_dir / "laitli.intfb.h").write_text(_LAITLI_INTFB_H, encoding="utf-8")

    mod_dir = build_dir / "mod"
    obj_dir = build_dir / "obj"
    mod_dir.mkdir(parents=True, exist_ok=True)
    obj_dir.mkdir(parents=True, exist_ok=True)

    include_dirs = [
        gen_inc_dir,
        openifs_root / "ifs-source" / "algor" / "interface",
        openifs_root / "ifs-source" / "arpifs" / "function",
    ]

    units: list[pathlib.Path] = [
        openifs_root / UPSTREAM_PARKIND,
        stubs_src,
        *(openifs_root / rel for rel in UPSTREAM_MODULE_SRCS),
        *(openifs_root / rel for rel in UPSTREAM_CORE_SRCS),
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

    so_path = build_dir / "libopenifs_cy50r1_core_golden.so"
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

    lib.cy50r1_core_init_c.argtypes = []
    lib.cy50r1_verderfe_c.argtypes = [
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
    ]
    lib.cy50r1_verints_c.argtypes = [
        c_i,
        c_i,
        c_i,
        c_dp,
        c_dp,
        c_dp,
    ]
    lib.cy50r1_gpprs0d_c.argtypes = [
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
    ]
    lib.cy50r1_gppsimrx_c.argtypes = [
        c_i,
        c_i,
        c_d,
        c_dp,
        c_dp,
        c_dp,
        c_dp,
    ]
    lib.cy50r1_fphor12_c.argtypes = [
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
    lib.cy50r1_laitlif_c.argtypes = [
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
    ]
    lib.cy50r1_core_init_c()
    return lib


def _f64(arr: Any) -> np.ndarray:
    return np.ascontiguousarray(arr, dtype=np.float64)


def _i32(arr: Any) -> np.ndarray:
    return np.ascontiguousarray(arr, dtype=np.int32)


def _ptr_f64(arr: np.ndarray) -> Any:
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double))


def _ptr_i32(arr: np.ndarray) -> Any:
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int))


def _build_verderfe_cases(lib: ctypes.CDLL) -> dict[str, Any]:
    nlev, ncol = 10, 4
    eta = np.array(
        [0.0, 0.02, 0.06, 0.12, 0.22, 0.35, 0.50, 0.65, 0.80, 0.92, 1.0],
        dtype=np.float64,
    )
    deta = np.diff(eta)
    deta_ratio = _f64(deta / np.mean(deta))

    ps = np.array([101325.0, 98500.0, 85000.0, 102400.0], dtype=np.float64)
    p_half = eta[:, None] * ps[None, :]
    delph = _f64(np.diff(p_half, axis=0))

    rdelpf = np.zeros((nlev + 1, ncol), dtype=np.float64)
    rdelpf[0, :] = 1.0 / (0.5 * delph[0, :])
    rdelpf[1:nlev, :] = 1.0 / (0.5 * (delph[:-1, :] + delph[1:, :]))
    rdelpf[nlev, :] = 1.0 / (0.5 * delph[nlev - 1, :])
    rdelpf = _f64(rdelpf)

    pin = np.zeros((nlev + 1, ncol), dtype=np.float64)
    for j in range(ncol):
        pin[:, j] = np.sin((j + 1) * 1.3 * eta) + 0.25 * eta + 0.1 * j
    pin = _f64(pin)
    pcorr = _f64([1.0, 0.85, 1.15, 0.5])

    pout_seq = _f64(np.zeros((nlev + 1, ncol)))
    lib.cy50r1_verderfe_c(
        ncol,
        nlev,
        0,
        0,
        _ptr_f64(deta_ratio),
        _ptr_f64(delph),
        _ptr_f64(rdelpf),
        _ptr_f64(pin),
        _ptr_f64(pcorr),
        _ptr_f64(pout_seq),
    )

    pout_par_corr = _f64(np.zeros((nlev + 1, ncol)))
    lib.cy50r1_verderfe_c(
        ncol,
        nlev,
        1,
        1,
        _ptr_f64(deta_ratio),
        _ptr_f64(delph),
        _ptr_f64(rdelpf),
        _ptr_f64(pin),
        _ptr_f64(pcorr),
        _ptr_f64(pout_par_corr),
    )

    return {
        "nlev": nlev,
        "ncol": ncol,
        "deta_ratio": deta_ratio.tolist(),
        "delph": delph.tolist(),
        "rdelpf": rdelpf.tolist(),
        "pin": pin.tolist(),
        "pcorr": pcorr.tolist(),
        "golden": {
            "default": pout_seq.tolist(),
            "parallel_pcorr": pout_par_corr.tolist(),
        },
    }


def _build_verints_cases(lib: ctypes.CDLL) -> dict[str, Any]:
    nlev = 10
    nlevin = nlev + 2
    nlevout = nlev + 1
    ncol = 5

    # Construct a deterministic VFE integration matrix (nlevout, nlevin)
    # Note Fortran PINTE(KLEVOUT, KLEVIN) -> C shape (nlevin, nlevout)
    rng = np.random.default_rng(5017)
    pinte_c_order = np.zeros((nlevin, nlevout), dtype=np.float64)
    weights = np.linspace(0.05, 0.14, nlevin)
    weights /= weights.sum()
    for row in range(nlevout):
        frac = (row + 1) / float(nlevout)
        pinte_c_order[:, row] = (
            weights * frac * (1.0 + 0.05 * np.sin(np.arange(nlevin) + row))
        )
    pinte_c_order = _f64(pinte_c_order)

    pin = _f64(rng.uniform(-2.0, 5.0, size=(nlevin, ncol)))
    pouts = _f64(np.zeros(ncol))
    lib.cy50r1_verints_c(
        ncol,
        nlevin,
        nlevout,
        _ptr_f64(pinte_c_order),
        _ptr_f64(pin),
        _ptr_f64(pouts),
    )

    # Store PINTE in logical (KLEVOUT, KLEVIN) shape for Python readability
    pinte_logical = np.ascontiguousarray(pinte_c_order.T)
    return {
        "nlevin": nlevin,
        "nlevout": nlevout,
        "ncol": ncol,
        "pinte": pinte_logical.tolist(),
        "pin": pin.tolist(),
        "golden_pouts": pouts.tolist(),
    }


def _build_reflectivity_and_fphor12_cases(lib: ctypes.CDLL) -> dict[str, Any]:
    nlev, ncol = 8, 6
    presf_1d = np.array(
        [25000.0, 35000.0, 50000.0, 65000.0, 78000.0, 88000.0, 95000.0, 100000.0]
    )
    presf = _f64(np.repeat(presf_1d[:, None], ncol, axis=1))
    t_base = np.array([235.0, 248.0, 260.0, 268.0, 274.5, 281.0, 286.0, 290.0])
    t = _f64(np.repeat(t_base[:, None], ncol, axis=1) + np.arange(ncol)[None, :] * 0.5)
    q = _f64(np.repeat((0.012 * (presf_1d / 100000.0) ** 2.5)[:, None], ncol, axis=1))
    r_moist = _f64(287.0597 * (1.0 + 0.607768 * q))

    qclc = np.zeros((nlev, ncol), dtype=np.float64)
    qclr = np.zeros((nlev, ncol), dtype=np.float64)
    qcli = np.zeros((nlev, ncol), dtype=np.float64)
    qcls = np.zeros((nlev, ncol), dtype=np.float64)
    qclg = np.zeros((nlev, ncol), dtype=np.float64)

    # Col 0: clear sky (all zero)
    # Col 1: rain only
    qclr[4:, 1] = np.array([2.0e-4, 6.0e-4, 1.2e-3, 8.0e-4])
    # Col 2: ice + snow
    qcli[:4, 2] = np.array([4.0e-5, 1.2e-4, 2.5e-4, 1.5e-4])
    qcls[1:6, 2] = np.array([8.0e-5, 3.0e-4, 5.0e-4, 4.0e-4, 1.0e-4])
    # Col 3: graupel across melting layer (T < RTT and T > RTT)
    qclg[2:7, 3] = np.array([1.0e-4, 4.0e-4, 9.0e-4, 6.0e-4, 2.0e-4])
    # Col 4: convective mixed all hydrometeors
    qclc[3:7, 4] = 3.0e-4
    qclr[4:, 4] = 1.5e-3
    qcli[:4, 4] = 2.0e-4
    qcls[1:5, 4] = 6.0e-4
    qclg[2:6, 4] = 8.0e-4
    # Col 5: ultra-trace below RXRTMIN thresholds
    qclr[:, 5] = 1.0e-12
    qcli[:, 5] = 1.0e-12
    qcls[:, 5] = 1.0e-17
    qclg[:, 5] = 1.0e-17

    qclc, qclr, qcli, qcls, qclg = (
        _f64(qclc),
        _f64(qclr),
        _f64(qcli),
        _f64(qcls),
        _f64(qclg),
    )

    sim_mmh = _f64(np.zeros((nlev, ncol)))
    sim_dbz = _f64(np.zeros((nlev, ncol)))
    lib.cy50r1_gpprs0d_c(
        ncol,
        nlev,
        1,
        1,
        1,
        _ptr_f64(t),
        _ptr_f64(r_moist),
        _ptr_f64(presf),
        _ptr_f64(q),
        _ptr_f64(qclc),
        _ptr_f64(qclr),
        _ptr_f64(qcli),
        _ptr_f64(qcls),
        _ptr_f64(qclg),
        _ptr_f64(sim_mmh),
        _ptr_f64(sim_dbz),
    )

    # Straddling and above-top GPPSIMRX cases (POROG + RG * PHSIMR >= lowest model level)
    pgeo = _f64(
        np.repeat(
            (9.80665 * 7400.0 * np.log(100000.0 / presf_1d))[:, None], ncol, axis=1
        )
    )
    orog = _f64([0.0, 1200.0, 4000.0, 2500.0, 600.0, 120000.0])
    phsimr = 3500.0
    gppsimrx_mmh = _f64(np.zeros(ncol))
    gppsimrx_dbz = _f64(np.zeros(ncol))
    lib.cy50r1_gppsimrx_c(
        ncol,
        nlev,
        phsimr,
        _ptr_f64(sim_mmh),
        _ptr_f64(pgeo),
        _ptr_f64(orog),
        _ptr_f64(gppsimrx_mmh),
    )
    lib.cy50r1_gppsimrx_c(
        ncol,
        nlev,
        phsimr,
        _ptr_f64(sim_dbz),
        _ptr_f64(pgeo),
        _ptr_f64(orog),
        _ptr_f64(gppsimrx_dbz),
    )

    # Also test FPHOR12 KORR=4 positivity clamping (Sim Ref Max / PBL height post-interp overshoot)
    raw_overshoot = _f64([-1.25, -1.0e-9, 0.0, 4.5, -0.3, 18.2])
    clamped = _f64(raw_overshoot.copy())
    zeros = _f64(np.zeros(ncol))
    ones = _f64(np.ones(ncol))
    lib.cy50r1_fphor12_c(
        ncol,
        4,
        _ptr_f64(zeros),
        _ptr_f64(ones),
        _ptr_f64(zeros),
        _ptr_f64(ones),
        _ptr_f64(ones),
        _ptr_f64(zeros),
        _ptr_f64(clamped),
    )

    return {
        "nlev": nlev,
        "ncol": ncol,
        "t": t.tolist(),
        "r_moist": r_moist.tolist(),
        "presf": presf.tolist(),
        "q": q.tolist(),
        "qclc": qclc.tolist(),
        "qclr": qclr.tolist(),
        "qcli": qcli.tolist(),
        "qcls": qcls.tolist(),
        "qclg": qclg.tolist(),
        "golden_sim_mmh": sim_mmh.tolist(),
        "golden_sim_dbz": sim_dbz.tolist(),
        "golden_sim_ref_max_mmh": np.max(sim_mmh, axis=0).tolist(),
        "golden_sim_ref_max_dbz": np.max(sim_dbz, axis=0).tolist(),
        "pgeo": pgeo.tolist(),
        "orog": orog.tolist(),
        "phsimr": phsimr,
        "golden_gppsimrx_mmh": gppsimrx_mmh.tolist(),
        "golden_gppsimrx_dbz": gppsimrx_dbz.tolist(),
        "fphor12_raw": raw_overshoot.tolist(),
        "fphor12_korr4_clamped": clamped.tolist(),
    }


def _build_laitlif_cases(lib: ctypes.CDLL) -> dict[str, Any]:
    lat_step, lon_step = 30.0, 30.0
    lats_deg = np.arange(-90.0, 90.0 + 1.0e-9, lat_step, dtype=np.float64)
    lons_deg = np.arange(0.0, 360.0 - 1.0e-9, lon_step, dtype=np.float64)
    nlat, nlon = int(lats_deg.size), int(lons_deg.size)
    lats_rad = np.deg2rad(lats_deg)
    lons_rad = np.deg2rad(lons_deg)
    levels = np.array([200.0, 400.0, 600.0, 800.0], dtype=np.float64)
    nlev_src = int(levels.size)

    grid_field = _f64(
        260.0
        + 12.0 * np.sin(2.0 * lats_rad)[None, :, None]
        + 7.0 * np.cos(3.0 * lons_rad)[None, None, :]
        + 0.03 * levels[:, None, None]
        + 1.0e-4 * (levels - 400.0)[:, None, None] ** 2
    )

    qlat_deg = _f64([[12.0, -41.0, 48.0], [-18.0, 37.0, -52.0]])
    qlon_deg = _f64([[42.0, 165.0, 287.0], [95.0, 218.0, 341.0]])
    qlev = _f64([[310.0, 520.0, 460.0], [630.0, 370.0, 740.0]])
    stddis_u = _f64([[0.80, 1.25, 0.90], [1.10, 0.75, 1.30]])
    stddis_v = _f64([[0.75, 1.20, 0.85], [1.15, 0.95, 1.05]])
    stddis_w = _f64([[0.70, 1.30, 0.95], [0.85, 1.20, 0.80]])

    nlev, ncol = qlev.shape
    kslb1 = 4 * nlev * ncol + 8
    pxsl = np.zeros((nlev + 2, kslb1), dtype=np.float64)
    kl0 = np.zeros((4, nlev, ncol), dtype=np.int32)
    wdlat = np.zeros((nlev, ncol), dtype=np.float64)
    wdlo1 = np.zeros((nlev, ncol), dtype=np.float64)
    wdlo2 = np.zeros((nlev, ncol), dtype=np.float64)
    wdver = np.zeros((nlev, ncol), dtype=np.float64)
    wdlamad = np.zeros((nlev, ncol), dtype=np.float64)
    wdlomad1 = np.zeros((nlev, ncol), dtype=np.float64)
    wdlomad2 = np.zeros((nlev, ncol), dtype=np.float64)
    wdvermad = np.zeros((nlev, ncol), dtype=np.float64)

    lat0 = float(lats_rad[0])
    dlat = float(lats_rad[1] - lats_rad[0])
    lon0 = float(lons_rad[0])
    dlon = float(lons_rad[1] - lons_rad[0])

    for k in range(nlev):
        for j in range(ncol):
            j_real = (float(np.deg2rad(qlat_deg[k, j])) - lat0) / dlat
            j0 = max(0, min(nlat - 2, int(np.floor(j_real))))
            j1 = j0 + 1
            wlat = j_real - j0

            i_real = ((float(np.deg2rad(qlon_deg[k, j])) - lon0) % (2.0 * np.pi)) / dlon
            i0 = int(np.floor(i_real)) % nlon
            i1 = (i0 + 1) % nlon
            wlon = i_real - np.floor(i_real)

            k0 = max(
                0,
                min(
                    nlev_src - 2,
                    int(np.searchsorted(levels, qlev[k, j], side="right") - 1),
                ),
            )
            k1 = k0 + 1
            wver = (float(qlev[k, j]) - float(levels[k0])) / (
                float(levels[k1]) - float(levels[k0])
            )

            wdlat[k, j] = wlat
            wdlo1[k, j] = wlon
            wdlo2[k, j] = wlon
            wdver[k, j] = wver
            wdlamad[k, j] = wlat * float(stddis_v[k, j]) + 0.5 * (
                1.0 - float(stddis_v[k, j])
            )
            wdlomad1[k, j] = wlon * float(stddis_u[k, j]) + 0.5 * (
                1.0 - float(stddis_u[k, j])
            )
            wdlomad2[k, j] = wdlomad1[k, j]
            wdvermad[k, j] = 0.5 + (wver - 0.5) * float(stddis_w[k, j])

            base1 = 4 * (k * ncol + j)
            kl0[1, k, j] = base1 + k * kslb1
            kl0[2, k, j] = base1 + k * kslb1 + 2
            pxsl[k + 1, base1] = grid_field[k0, j0, i0]
            pxsl[k + 1, base1 + 1] = grid_field[k0, j0, i1]
            pxsl[k + 1, base1 + 2] = grid_field[k0, j1, i0]
            pxsl[k + 1, base1 + 3] = grid_field[k0, j1, i1]
            pxsl[k + 2, base1] = grid_field[k1, j0, i0]
            pxsl[k + 2, base1 + 1] = grid_field[k1, j0, i1]
            pxsl[k + 2, base1 + 2] = grid_field[k1, j1, i0]
            pxsl[k + 2, base1 + 3] = grid_field[k1, j1, i1]

    kl0 = _i32(kl0)
    pxsl = _f64(pxsl)
    pout_init = _f64([[1.25, -0.75, 2.50], [-1.50, 0.85, 3.10]])

    golden: dict[str, list[list[float]]] = {}
    for ldcomad in (0, 1):
        for ldadd in (0, 1):
            for ld2d in (0, 1):
                label = f"comad{ldcomad}_add{ldadd}_2d{ld2d}"
                pout = _f64(pout_init.copy())
                lib.cy50r1_laitlif_c(
                    ncol,
                    nlev,
                    kslb1,
                    ldcomad,
                    1,
                    ldadd,
                    1,
                    ld2d,
                    _ptr_i32(kl0),
                    _ptr_f64(wdlat),
                    _ptr_f64(wdlo1),
                    _ptr_f64(wdlo2),
                    _ptr_f64(wdver),
                    _ptr_f64(wdlamad),
                    _ptr_f64(wdlomad1),
                    _ptr_f64(wdlomad2),
                    _ptr_f64(wdvermad),
                    _ptr_f64(pxsl),
                    _ptr_f64(pout),
                )
                golden[label] = pout.tolist()

    return {
        "nlev": nlev,
        "ncol": ncol,
        "lat_step": lat_step,
        "lon_step": lon_step,
        "levels": levels.tolist(),
        "grid_field": grid_field.tolist(),
        "qlat_deg": qlat_deg.tolist(),
        "qlon_deg": qlon_deg.tolist(),
        "qlev": qlev.tolist(),
        "stddis_u": stddis_u.tolist(),
        "stddis_v": stddis_v.tolist(),
        "stddis_w": stddis_w.tolist(),
        "pout_init": pout_init.tolist(),
        "golden": golden,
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

    tmp_path = pathlib.Path(tempfile.mkdtemp(prefix="cy50r1_core_build_"))
    try:
        if args.openifs_root is not None:
            openifs_root = args.openifs_root.resolve()
        else:
            openifs_root = tmp_path / "openifs_src"
            fetch_upstream_tree(openifs_root)

        so_path = _compile_cy50r1_core_shared(
            openifs_root, tmp_path / "build", fc=args.fc
        )
        lib = _bind_library(so_path)

        payload: dict[str, Any] = {
            "provenance": {
                "schema_version": GOLDEN_SCHEMA_VERSION,
                "upstream_repo": OPENIFS_REPO,
                "upstream_version": OPENIFS_VERSION,
                "upstream_commit_sha": OPENIFS_COMMIT,
                "routine_or_api": "VERDERFE,VERINTS,GPPRS0D,FPHOR12,LAITLIF",
                "compiler_or_env": args.compiler_env,
                "generated_by": "tools/golden_drivers/gen_openifs_cy50r1_core.py",
            },
            "cases": {
                "verderfe": _build_verderfe_cases(lib),
                "verints": _build_verints_cases(lib),
                "reflectivity_fphor12": _build_reflectivity_and_fphor12_cases(lib),
                "laitlif": _build_laitlif_cases(lib),
            },
        }

        write_golden_fixture(
            args.out_dir / "openifs_cy50r1_core_v1.json",
            payload,
            repo_root=REPO_ROOT,
        )
    finally:
        shutil.rmtree(tmp_path, ignore_errors=True)


if __name__ == "__main__":
    main()
