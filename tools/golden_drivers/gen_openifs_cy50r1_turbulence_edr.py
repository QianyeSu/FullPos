#!/usr/bin/env python3
"""Generate version-pinned official OpenIFS CY50R1 Golden fixtures for Issue #346.

Compiles unmodified OpenIFS CY50R1 routines (`DIAG_TURB`, `TYPES_FPCAT`,
`SUEDRD`, `FPEDRD_LL`) together with ``openifs_cy50r1_turbulence_edr_shim.F90``
inside a temporary build directory, executes all upper-level CAT/MWT and 3-layer
EDR calibration cases, and emits
``tests/fixtures/golden/openifs_cy50r1_turbulence_edr_v1.json``.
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
SHIM_PATH = DRIVER_DIR / "openifs_cy50r1_turbulence_edr_shim.F90"
DEFAULT_OUT_DIR = REPO_ROOT / "tests" / "fixtures" / "golden"

UPSTREAM_PARKIND = "ifs-source/surf/offline/driver/parkind1.F90"

UPSTREAM_MODULE_SRCS: tuple[str, ...] = (
    "ifs-source/ifsaux/module/yos_nampars1.F90",
    "ifs-source/arpifs/module/yomdyncore.F90",
    "ifs-source/arpifs/module/yomcst.F90",
    "ifs-source/arpifs/module/parphy.F90",
    "ifs-source/arpifs/module/yoephy.F90",
    "ifs-source/arpifs/module/yoecumf.F90",
    "ifs-source/arpifs/module/types_fpcat.F90",
)

UPSTREAM_PHYSICS_SRCS: tuple[str, ...] = (
    "ifs-source/arpifs/setup/suedrd.F90",
    "ifs-source/arpifs/pp_obs/fpedrd_ll.F90",
    "ifs-source/arpifs/phys_ec/diag_turb.F90",
)

UPSTREAM_HEADERS: tuple[str, ...] = (
    "ifs-source/arpifs/function/fcttrm.func.h",
    "ifs-source/surf/interface/surf_inq.h",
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


def fetch_upstream_tree(dest_root: pathlib.Path) -> None:
    """Download the pinned CY50R1 upstream files directly without proxy."""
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
    marker = "! === SPLIT_CY50R1_WRAPPERS ==="
    if shim_text.count(marker) != 1:
        raise ValueError(f"Expected single {marker!r} marker in {SHIM_PATH}")
    stubs_src_text, wrappers_src_text = shim_text.split(marker, maxsplit=1)

    build_dir.mkdir(parents=True, exist_ok=True)
    stubs_src = build_dir / "cy50r1_turb_edr_stubs.F90"
    wrappers_src = build_dir / "cy50r1_turb_edr_wrappers.F90"
    stubs_src.write_text(stubs_src_text, encoding="utf-8")
    wrappers_src.write_text(wrappers_src_text, encoding="utf-8")

    gen_inc_dir = build_dir / "include"
    gen_inc_dir.mkdir(parents=True, exist_ok=True)
    (gen_inc_dir / "abor1.intfb.h").write_text(_ABOR1_INTFB_H, encoding="utf-8")
    (gen_inc_dir / "posnam.intfb.h").write_text(_POSNAM_INTFB_H, encoding="utf-8")

    mod_dir = build_dir / "mod"
    obj_dir = build_dir / "obj"
    mod_dir.mkdir(parents=True, exist_ok=True)
    obj_dir.mkdir(parents=True, exist_ok=True)

    include_dirs = [
        gen_inc_dir,
        openifs_root / "ifs-source" / "arpifs" / "function",
        openifs_root / "ifs-source" / "surf" / "interface",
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

    so_path = build_dir / "libopenifs_cy50r1_turb_edr_golden.so"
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

    lib.cy50r1_turb_edr_init_c.argtypes = []
    lib.cy50r1_diag_turb_c.argtypes = [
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
    ]
    lib.cy50r1_diag_turb_variants_c.argtypes = [
        c_i,
        c_i,
        c_i,
        c_i,
        c_i,
        c_i,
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
    lib.cy50r1_fpedrd_ll_c.argtypes = [
        c_i,
        c_i,
        c_dp,
        c_dp,
        c_dp,
        c_dp,
        c_dp,
    ]
    lib.cy50r1_suedrd_multilayer_c.argtypes = [
        c_i,
        c_i,
        c_i,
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
    ]
    lib.cy50r1_turb_edr_init_c()
    return lib


def _f64(arr: Any) -> np.ndarray:
    return np.ascontiguousarray(arr, dtype=np.float64)


def _i32(arr: Any) -> np.ndarray:
    return np.ascontiguousarray(arr, dtype=np.int32)


def _ptr_f64(arr: np.ndarray) -> Any:
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double))


def _ptr_i32(arr: np.ndarray) -> Any:
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int))


def _build_diag_turb_cases(lib: ctypes.CDLL) -> dict[str, Any]:
    nlev = 10
    ncol = 4
    njkt1 = 2
    njkt3 = 8
    njkt4 = 9
    njkt5 = 8
    njkt8 = 2
    klaunch = 7

    p_full_1d = np.linspace(12_000.0, 98_000.0, nlev, dtype=np.float64)
    p_half_1d = np.linspace(10_000.0, 101_325.0, nlev + 1, dtype=np.float64)
    z_m = 7300.0 * np.log(101_325.0 / p_full_1d)
    rg = 9.80665

    pap = _f64(np.repeat(p_full_1d[:, None], ncol, axis=1))
    paph = _f64(np.repeat(p_half_1d[:, None], ncol, axis=1))
    pgeo = _f64(np.repeat((z_m * rg)[:, None], ncol, axis=1))
    ktype = _i32([1, 0, 1, 1])

    porog = _f64([2200.0, 500.0, 3400.0, 1500.0])
    porogstd = _f64([120.0, 5.0, 200.0, 40.0])

    u = _f64(
        np.repeat(np.linspace(38.0, 7.0, nlev)[:, None], ncol, axis=1)
        + np.array([0.0, 3.0, -2.0, 5.0])[None, :]
    )
    v = _f64(
        np.repeat(np.linspace(-10.0, 4.0, nlev)[:, None], ncol, axis=1)
        + np.array([1.0, -2.0, 3.0, -1.5])[None, :]
    )
    t = _f64(
        np.repeat((215.0 + 0.0065 * (float(np.max(z_m)) - z_m))[:, None], ncol, axis=1)
        + np.array([0.0, -2.0, 3.0, 1.0])[None, :]
    )
    tend_udif = _f64(
        [
            [-1.0e-4, -4.0e-5, -6.0e-5, -2.5e-1],
            [-2.0e-4, -6.0e-5, -8.0e-5, -3.0e-1],
            [-3.0e-4, -8.0e-5, -1.0e-4, -4.0e-1],
            [-4.0e-4, -9.0e-5, -1.2e-4, -5.0e-1],
            [-5.0e-4, -1.0e-4, -1.5e-4, -6.0e-1],
            [-6.0e-4, -1.2e-4, -1.8e-4, -7.0e-1],
            [-4.0e-4, -8.0e-5, -1.0e-4, -5.0e-1],
            [-2.0e-4, -4.0e-5, -6.0e-5, -3.0e-1],
            [-1.0e-4, -2.0e-5, -3.0e-5, -2.0e-1],
            [-5.0e-5, -1.0e-5, -2.0e-5, -1.0e-1],
        ]
    )
    tend_vdif = _f64(0.35 * tend_udif)
    disscu = _f64(
        [
            [0.0, 0.0, 0.0, 0.0],
            [0.01, 0.0, 0.005, 0.2],
            [0.02, 0.0, 0.01, 0.3],
            [0.03, 0.0, 0.015, 0.4],
            [0.04, 0.0, 0.02, 0.5],
            [0.03, 0.0, 0.015, 0.4],
            [0.02, 0.0, 0.01, 0.3],
            [0.01, 0.0, 0.005, 0.2],
            [0.005, 0.0, 0.002, 0.1],
            [0.0, 0.0, 0.0, 0.0],
        ]
    )
    tend_t = _f64(
        [
            [0.0, 0.0, 0.0, 0.0],
            [2.0e-4, 2.0e-4, 1.0e-7, 5.0e-4],
            [3.0e-4, 3.0e-4, 1.5e-7, 6.0e-4],
            [4.0e-4, 4.0e-4, 2.0e-7, 7.0e-4],
            [5.0e-4, 5.0e-4, 2.5e-7, 8.0e-4],
            [4.0e-4, 4.0e-4, 2.0e-7, 7.0e-4],
            [3.0e-4, 3.0e-4, 1.5e-7, 6.0e-4],
            [2.0e-4, 2.0e-4, 1.0e-7, 5.0e-4],
            [1.0e-4, 1.0e-4, 5.0e-8, 2.0e-4],
            [0.0, 0.0, 0.0, 0.0],
        ]
    )
    tenogw_u = _f64(0.25 * tend_udif)
    tenogw_v = _f64(0.25 * tend_vdif)

    dtdx = _f64(
        np.full((nlev, ncol), 1.5e-5) * np.array([1.0, -0.8, 1.6, 0.5])[None, :]
    )
    dtdy = _f64(
        np.full((nlev, ncol), -1.2e-5) * np.array([1.0, 1.1, -1.3, 0.7])[None, :]
    )
    dudx = _f64(
        np.full((nlev, ncol), 2.5e-5) * np.array([1.0, 0.5, -1.2, 1.4])[None, :]
    )
    dvdx = _f64(
        np.full((nlev, ncol), -1.8e-5) * np.array([1.0, -0.7, 0.9, 1.2])[None, :]
    )
    vor = _f64(np.full((nlev, ncol), 3.0e-5) * np.array([1.0, 0.4, 1.1, -0.9])[None, :])
    div = _f64(
        np.full((nlev, ncol), -0.9e-5) * np.array([1.0, 1.2, -0.6, 0.8])[None, :]
    )
    ri = _f64(np.repeat(np.array([[0.3, 0.8, 2.0, 0.15]]), nlev, axis=0))

    direct_golden: dict[str, dict[str, list[list[float]]]] = {}
    for legwwms, label in ((0, "legwwms_false"), (1, "legwwms_true")):
        p1 = _f64(np.zeros((nlev, ncol)))
        p2 = _f64(np.zeros((nlev, ncol)))
        lib.cy50r1_diag_turb_c(
            ncol,
            nlev,
            legwwms,
            klaunch,
            njkt1,
            njkt5,
            njkt8,
            _ptr_i32(ktype),
            _ptr_f64(paph),
            _ptr_f64(u),
            _ptr_f64(v),
            _ptr_f64(tend_udif),
            _ptr_f64(tend_vdif),
            _ptr_f64(tend_t),
            _ptr_f64(disscu),
            _ptr_f64(tenogw_u),
            _ptr_f64(tenogw_v),
            _ptr_f64(p1),
            _ptr_f64(p2),
        )
        direct_golden[label] = {"pedrp1": p1.tolist(), "pedrp2": p2.tolist()}

    variant_specs = (
        ("ko2024_tco1279_base", 0, 0, 0, 0, 0, 0),
        ("ko2024_tco1279_gwd", 0, 0, 0, 0, 0, 1),
        ("ko2024_tco1279_sevturb", 0, 0, 0, 0, 1, 1),
        ("ko2024_tco639_gwd", 0, 1, 0, 0, 0, 1),
        ("sharman2017_tco1279_gwd", 1, 0, 0, 0, 0, 1),
        ("sharman2017_tco639_base", 1, 1, 0, 0, 0, 0),
        ("ko2024_tco1279_ellrod_only", 0, 0, 1, 0, 0, 0),
        ("ko2024_tco1279_f3d_gwd", 0, 0, 1, 1, 0, 1),
    )
    variants_golden: dict[str, Any] = {}
    for label, clim, res, ellr, f3d, sev, legw in variant_specs:
        p1 = _f64(np.zeros((nlev, ncol)))
        p2 = _f64(np.zeros((nlev, ncol)))
        el1 = _f64(np.zeros((nlev, ncol)))
        eel = _f64(np.zeros((nlev, ncol)))
        f3a = _f64(np.zeros((nlev, ncol)))
        lib.cy50r1_diag_turb_variants_c(
            ncol,
            nlev,
            clim,
            res,
            ellr,
            f3d,
            sev,
            legw,
            klaunch,
            njkt1,
            njkt3,
            njkt4,
            njkt5,
            njkt8,
            _ptr_i32(ktype),
            _ptr_f64(porog),
            _ptr_f64(porogstd),
            _ptr_f64(pap),
            _ptr_f64(paph),
            _ptr_f64(pgeo),
            _ptr_f64(t),
            _ptr_f64(u),
            _ptr_f64(v),
            _ptr_f64(dtdx),
            _ptr_f64(dtdy),
            _ptr_f64(dudx),
            _ptr_f64(dvdx),
            _ptr_f64(vor),
            _ptr_f64(div),
            _ptr_f64(disscu),
            _ptr_f64(tend_udif),
            _ptr_f64(tend_vdif),
            _ptr_f64(tend_t),
            _ptr_f64(ri),
            _ptr_f64(tenogw_u),
            _ptr_f64(tenogw_v),
            _ptr_f64(p1),
            _ptr_f64(p2),
            _ptr_f64(el1),
            _ptr_f64(eel),
            _ptr_f64(f3a),
        )
        entry: dict[str, Any] = {"pedrp1": p1.tolist(), "pedrp2": p2.tolist()}
        if ellr:
            entry["ellrod1"] = el1.tolist()
            entry["edr_ellrod"] = eel.tolist()
        if f3d:
            entry["f3d_abs"] = f3a.tolist()
        variants_golden[label] = entry

    # Cross-check direct unmodified DIAG_TURB against Ko2024+TCo1279 variant
    np.testing.assert_allclose(
        variants_golden["ko2024_tco1279_base"]["pedrp1"],
        direct_golden["legwwms_false"]["pedrp1"],
        rtol=0.0,
        atol=0.0,
    )
    np.testing.assert_allclose(
        variants_golden["ko2024_tco1279_gwd"]["pedrp1"],
        direct_golden["legwwms_true"]["pedrp1"],
        rtol=0.0,
        atol=0.0,
    )
    np.testing.assert_allclose(
        variants_golden["ko2024_tco1279_gwd"]["pedrp2"],
        direct_golden["legwwms_true"]["pedrp2"],
        rtol=0.0,
        atol=0.0,
    )

    return {
        "nlev": nlev,
        "ncol": ncol,
        "k_top_0idx": njkt8 - 1,
        "k_launch_0idx": klaunch - 1,
        "k_heat_top_0idx": njkt1 - 1,
        "k_heat_bot_0idx": njkt5 - 1,
        "k_950_0idx": njkt4 - 1,
        "k_850_0idx": njkt3 - 1,
        "ktype": ktype.tolist(),
        "porog": porog.tolist(),
        "porogstd": porogstd.tolist(),
        "pap": pap.tolist(),
        "paph": paph.tolist(),
        "pgeo": pgeo.tolist(),
        "t": t.tolist(),
        "u": u.tolist(),
        "v": v.tolist(),
        "dtdx": dtdx.tolist(),
        "dtdy": dtdy.tolist(),
        "dudx": dudx.tolist(),
        "dvdx": dvdx.tolist(),
        "vor": vor.tolist(),
        "div": div.tolist(),
        "ri": ri.tolist(),
        "tend_udif": tend_udif.tolist(),
        "tend_vdif": tend_vdif.tolist(),
        "tend_t": tend_t.tolist(),
        "disscu": disscu.tolist(),
        "tenogw_u": tenogw_u.tolist(),
        "tenogw_v": tenogw_v.tolist(),
        "direct_golden": direct_golden,
        "variants_golden": variants_golden,
    }


def _build_suedrd_multilayer_cases(lib: ctypes.CDLL) -> dict[str, Any]:
    # 12 pressure levels covering:
    # - above PPRESH (5000, 7169) -> weight 0
    # - exact PPRESH (7170) -> pure HIGH
    # - pure HIGH (20000, 44069)
    # - HIGH <-> MEDIUM transition band (45319, 46569, 47819)
    # - pure MEDIUM (55000, 67186)
    # - MEDIUM <-> LOW transition band (69686)
    # - pure LOW (85000)
    p_1d = _f64(
        [
            5000.0,
            7169.0,
            7170.0,
            20000.0,
            44069.0,
            45319.0,
            46569.0,
            47819.0,
            55000.0,
            67186.0,
            69686.0,
            85000.0,
        ]
    )
    nlev = int(p_1d.size)
    ncol = 4
    pres_2d = _f64(np.repeat(p_1d[:, None], ncol, axis=1))
    # Vary col 3 pressure slightly to verify 2D pressure support too
    pres_2d[3, 3] = 25000.0
    pres_2d[8, 3] = 60000.0

    rng = np.random.default_rng(346)
    dfr = _f64(rng.uniform(0.0, 2.0e-4, size=(nlev, ncol)))
    edr = _f64(rng.uniform(0.0, 0.6, size=(nlev, ncol)))
    tke = _f64(rng.uniform(0.0, 4.5, size=(nlev, ncol)))
    invritw = _f64(rng.uniform(0.0, 3.0, size=(nlev, ncol)))
    vvsq = _f64(rng.uniform(0.0, 1.5, size=(nlev, ncol)))
    wnd = _f64(rng.uniform(2.0, 55.0, size=(nlev, ncol)))
    dut = _f64(rng.uniform(0.0, 80.0, size=(nlev, ncol)))
    # Inject non-positive inputs in col 2 to verify MAX(x, 0) clamping
    dfr[3, 2] = -0.1
    edr[11, 2] = -0.05
    tke[6, 2] = -1.0
    wnd[11, 2] = -3.0

    def _run(
        flags: tuple[int, int, int, int, int, int, int], p_arr: np.ndarray
    ) -> dict[str, Any]:
        edrdc = _f64(np.zeros((nlev, ncol)))
        eh = _f64(np.zeros(ncol))
        em = _f64(np.zeros(ncol))
        el = _f64(np.zeros(ncol))
        lib.cy50r1_suedrd_multilayer_c(
            ncol,
            nlev,
            *flags,
            _ptr_f64(p_arr),
            _ptr_f64(dfr),
            _ptr_f64(edr),
            _ptr_f64(tke),
            _ptr_f64(invritw),
            _ptr_f64(vvsq),
            _ptr_f64(wnd),
            _ptr_f64(dut),
            _ptr_f64(edrdc),
            _ptr_f64(eh),
            _ptr_f64(em),
            _ptr_f64(el),
        )
        return {
            "edrdc": edrdc.tolist(),
            "edrdc_high": eh.tolist(),
            "edrdc_medium": em.tolist(),
            "edrdc_low": el.tolist(),
        }

    golden = {
        "all_7_indices": _run((1, 1, 1, 1, 1, 1, 1), pres_2d),
        "low_subset_edr_tke_wnd": _run((0, 1, 1, 0, 0, 1, 0), pres_2d),
        "uniform_1d_p_all_7": _run(
            (1, 1, 1, 1, 1, 1, 1), _f64(np.repeat(p_1d[:, None], ncol, axis=1))
        ),
    }

    # Verify pure LOW layer matches unmodified FPEDRD_LL bit-for-bit!
    pxlev_ll = _f64(
        np.full(nlev, 500.0)
    )  # < 3010 m so FPEDRD_LL is active at every level
    edrdc_ll = _f64(np.zeros((nlev, ncol)))
    lib.cy50r1_fpedrd_ll_c(
        ncol,
        nlev,
        _ptr_f64(pxlev_ll),
        _ptr_f64(tke),
        _ptr_f64(wnd),
        _ptr_f64(edr),
        _ptr_f64(edrdc_ll),
    )
    low_row = np.asarray(golden["low_subset_edr_tke_wnd"]["edrdc"], dtype=np.float64)[
        11
    ]
    np.testing.assert_allclose(low_row, edrdc_ll[11], rtol=0.0, atol=0.0)

    return {
        "nlev": nlev,
        "ncol": ncol,
        "p_1d": p_1d.tolist(),
        "pres_2d": pres_2d.tolist(),
        "dfr": dfr.tolist(),
        "edr": edr.tolist(),
        "tke": tke.tolist(),
        "invritw": invritw.tolist(),
        "vvsq": vvsq.tolist(),
        "wnd": wnd.tolist(),
        "dut": dut.tolist(),
        "fpedrd_ll_low_row": edrdc_ll[11].tolist(),
        "golden": golden,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--openifs-root",
        type=pathlib.Path,
        default=None,
        help="Path to unmodified ECMWF OpenIFS CY50R1 source checkout.",
    )
    parser.add_argument(
        "--fetch-upstream",
        action="store_true",
        help="Fetch the pinned official OpenIFS CY50R1 files via HTTPS into a temporary directory.",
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

    tmp_path = pathlib.Path(tempfile.mkdtemp(prefix="cy50r1_turb_edr_"))
    try:
        if args.openifs_root is not None:
            openifs_root = args.openifs_root.resolve()
        else:
            openifs_root = tmp_path / "openifs_src"
            fetch_upstream_tree(openifs_root)

        so_path = _compile_shared(openifs_root, tmp_path / "build", fc=args.fc)
        lib = _bind_library(so_path)

        payload: dict[str, Any] = {
            "provenance": {
                "schema_version": GOLDEN_SCHEMA_VERSION,
                "upstream_repo": OPENIFS_REPO,
                "upstream_version": OPENIFS_VERSION,
                "upstream_commit_sha": OPENIFS_COMMIT,
                "routine_or_api": "DIAG_TURB,TYPES_FPCAT,SUEDRD,FPEDRD_LL",
                "compiler_or_env": args.compiler_env,
                "generated_by": "tools/golden_drivers/gen_openifs_cy50r1_turbulence_edr.py",
            },
            "cases": {
                "diag_turb": _build_diag_turb_cases(lib),
                "suedrd_multilayer": _build_suedrd_multilayer_cases(lib),
            },
        }

        write_golden_fixture(
            args.out_dir / "openifs_cy50r1_turbulence_edr_v1.json",
            payload,
            repo_root=REPO_ROOT,
        )
    finally:
        shutil.rmtree(tmp_path, ignore_errors=True)


if __name__ == "__main__":
    main()
