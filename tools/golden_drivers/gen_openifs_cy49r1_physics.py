#!/usr/bin/env python3
"""Generate version-pinned official OpenIFS CY49R1 thermo & surface-layer Golden fixtures.

Compiles unmodified ECMWF OpenIFS CY49R1 physics routines (SATUR, CUADJTQ,
VEXCS, VUPDZ0, SPPCFL, VOSKIN) together with ``openifs_cy49r1_physics_shim.F90``
inside a temporary build directory, executes all diagnostic cases, and emits
``tests/fixtures/golden/openifs_cy49r1_physics_thermo_surface_v1.json``.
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
SHIM_PATH = DRIVER_DIR / "openifs_cy49r1_physics_shim.F90"
INCLUDE_CY49R1_DIR = DRIVER_DIR / "include_cy49r1"
DEFAULT_OUT_DIR = REPO_ROOT / "tests" / "fixtures" / "golden"

UPSTREAM_PARKIND = "ifs-source/contrib/fiat/src/parkind/parkind1.F90"

UPSTREAM_MODULE_SRCS: tuple[str, ...] = (
    "ifs-source/arpifs/module/yomdyncore.F90",
    "ifs-source/arpifs/module/yomcst.F90",
    "ifs-source/arpifs/module/yoethf.F90",
    "ifs-source/arpifs/module/yoephli.F90",
    "ifs-source/surf/module/yos_cst.F90",
    "ifs-source/surf/module/yos_thf.F90",
    "ifs-source/surf/module/yos_exc.F90",
    "ifs-source/surf/module/yos_excs.F90",
    "ifs-source/surf/module/yos_veg.F90",
    "ifs-source/surf/module/yos_flake.F90",
    "ifs-source/surf/module/yos_urb.F90",
    "ifs-source/surf/module/suvexcs_mod.F90",
    "ifs-source/surf/module/suvexc_mod.F90",
)

UPSTREAM_PHYSICS_SRCS: tuple[str, ...] = (
    "ifs-source/arpifs/phys_ec/satur.F90",
    "ifs-source/arpifs/phys_ec/cuadjtq.F90",
    "ifs-source/surf/module/vexcs_mod.F90",
    "ifs-source/surf/module/vupdz0_mod.F90",
    "ifs-source/surf/module/sppcfl_mod.F90",
    "ifs-source/surf/module/voskin_mod.F90",
)

UPSTREAM_HEADERS: tuple[str, ...] = (
    "ifs-source/arpifs/function/fcttrm.func.h",
    "ifs-source/arpifs/function/fcttre.func.h",
    "ifs-source/arpifs/function/cuadjtq.func.h",
    "ifs-source/surf/function/fcsvdfs.h",
    "ifs-source/surf/function/fcz0.h",
    "ifs-source/surf/function/fcz0wn.h",
)

ALL_UPSTREAM_PATHS: tuple[str, ...] = (
    (UPSTREAM_PARKIND,)
    + UPSTREAM_MODULE_SRCS
    + UPSTREAM_PHYSICS_SRCS
    + UPSTREAM_HEADERS
)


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


def _compile_cy49r1_physics_shared(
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
    stubs_src = build_dir / "cy49r1_physics_stubs.F90"
    wrappers_src = build_dir / "cy49r1_physics_wrappers.F90"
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

    so_path = build_dir / "libopenifs_cy49r1_physics_golden.so"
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

    lib.cy49r1_physics_init_constants_c.argtypes = []
    lib.cy49r1_satur_c.argtypes = [c_i, c_i, c_i, c_dp, c_dp, c_dp]
    lib.cy49r1_cuadjtq_c.argtypes = [c_i, c_i, c_i, c_ip, c_ip, c_dp, c_dp, c_dp]
    lib.cy49r1_vexcs_c.argtypes = [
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
        c_dp,
    ]
    lib.cy49r1_vupdz0_sea_c.argtypes = [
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
    lib.cy49r1_sppcfl_c.argtypes = [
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
        c_dp,
        c_dp,
        c_dp,
        c_dp,
        c_dp,
        c_dp,
    ]
    lib.cy49r1_voskin_c.argtypes = [
        c_i,
        c_d,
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
    ]

    lib.cy49r1_physics_init_constants_c()
    return lib


def _f64(arr: Any) -> np.ndarray:
    return np.ascontiguousarray(arr, dtype=np.float64)


def _i32(arr: Any) -> np.ndarray:
    return np.ascontiguousarray(arr, dtype=np.int32)


def _ptr_f64(arr: np.ndarray) -> Any:
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double))


def _ptr_i32(arr: np.ndarray) -> Any:
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int))


def _build_satur_cases(lib: ctypes.CDLL) -> dict[str, Any]:
    # Cold ice (210-240 K), mixed phase (252-272 K), warm (280-310 K), low & high pressures,
    # plus low-p / warm-T point triggering the ZQMAX=0.5 saturation clamp.
    pressure = _f64(
        [
            10_000.0,
            25_000.0,
            50_000.0,
            60_000.0,
            70_000.0,
            85_000.0,
            92_500.0,
            100_000.0,
            101_325.0,
            105_000.0,
            5_000.0,
            20_000.0,
        ]
    )
    temperature = _f64(
        [
            210.0,
            220.0,
            240.0,
            252.0,
            260.0,
            268.0,
            272.0,
            280.0,
            295.0,
            300.0,
            305.0,
            262.5,
        ]
    )
    n = int(pressure.size)
    outputs: dict[str, list[float]] = {}
    for kflag, flag_name in ((1, "convection"), (2, "cloud")):
        for ldphylin, lin_name in ((0, "nonlinear"), (1, "linear")):
            pqsat = _f64(np.zeros(n))
            lib.cy49r1_satur_c(
                n,
                kflag,
                ldphylin,
                _ptr_f64(pressure),
                _ptr_f64(temperature),
                _ptr_f64(pqsat),
            )
            outputs[f"{flag_name}_{lin_name}"] = pqsat.tolist()
    return {
        "n": n,
        "pressure_pa": pressure.tolist(),
        "temperature_k": temperature.tolist(),
        "golden": outputs,
    }


def _run_cuadjtq(
    lib: ctypes.CDLL,
    kcall: int,
    ldphylin: int,
    p: np.ndarray,
    t: np.ndarray,
    q: np.ndarray,
    *,
    ldoflag_val: int = 0,
) -> tuple[list[float], list[float]]:
    n = int(p.size)
    ldflag = _i32(np.ones(n))
    ldoflag = _i32(np.full(n, ldoflag_val))
    t_out = t.copy()
    q_out = q.copy()
    lib.cy49r1_cuadjtq_c(
        n,
        kcall,
        ldphylin,
        _ptr_i32(ldflag),
        _ptr_i32(ldoflag),
        _ptr_f64(p),
        _ptr_f64(t_out),
        _ptr_f64(q_out),
    )
    return t_out.tolist(), q_out.tolist()


def _build_cuadjtq_cases(lib: ctypes.CDLL) -> dict[str, Any]:
    # 8 parcels: 4 supersaturated (ice, mixed, warm, low-p) & 4 subsaturated (ice, mixed, warm, surface)
    pressure = _f64(
        [
            25_000.0,
            65_000.0,
            85_000.0,
            50_000.0,
            30_000.0,
            70_000.0,
            92_500.0,
            101_325.0,
        ]
    )
    temperature = _f64(
        [
            225.0,
            260.0,
            292.0,
            268.0,
            230.0,
            262.0,
            285.0,
            302.0,
        ]
    )
    specific_humidity = _f64(
        [
            0.0008,  # supersaturated ice
            0.0045,  # supersaturated mixed
            0.0220,  # supersaturated warm
            0.0080,  # supersaturated mid-trop mixed
            0.00005,  # subsaturated ice
            0.0004,  # subsaturated mixed
            0.0030,  # subsaturated warm
            0.0100,  # subsaturated warm surface
        ]
    )
    n = int(pressure.size)

    nonlinear: dict[str, dict[str, list[float]]] = {}
    for kcall in (0, 1, 2, 3, 4, 5):
        t_adj, q_adj = _run_cuadjtq(
            lib, kcall, 0, pressure, temperature, specific_humidity
        )
        nonlinear[f"kcall_{kcall}"] = {"t": t_adj, "q": q_adj}

    for ldo_val, suffix in ((0, "water_false"), (1, "water_true")):
        t_adj, q_adj = _run_cuadjtq(
            lib, 6, 0, pressure, temperature, specific_humidity, ldoflag_val=ldo_val
        )
        nonlinear[f"kcall_6_{suffix}"] = {"t": t_adj, "q": q_adj}

    linear: dict[str, dict[str, list[float]]] = {}
    for kcall in (0, 1, 2, 4):
        t_adj, q_adj = _run_cuadjtq(
            lib, kcall, 1, pressure, temperature, specific_humidity
        )
        linear[f"kcall_{kcall}"] = {"t": t_adj, "q": q_adj}

    return {
        "n": n,
        "pressure_pa": pressure.tolist(),
        "temperature_k": temperature.tolist(),
        "specific_humidity": specific_humidity.tolist(),
        "golden_nonlinear": nonlinear,
        "golden_linear": linear,
    }


def _build_vexcs_cases(lib: ctypes.CDLL) -> dict[str, Any]:
    # 6 regimes:
    # 0: strong unstable convective (buom > 0)
    # 1: moderate unstable
    # 2: near-neutral
    # 3: moderately stable (0 < zeta < 5)
    # 4: very stable (zeta > 5, exercising RCHBHDL=5.0 nocturnal limiter)
    # 5: nonzero ocean current (ucurr, vcurr)
    u = _f64([2.0, 5.0, 8.0, 6.0, 2.2, 7.5])
    v = _f64([1.0, -2.0, 3.0, 2.0, 1.0, -4.0])
    t = _f64([296.0, 290.0, 285.0, 276.0, 268.0, 294.0])
    q = _f64([0.015, 0.010, 0.007, 0.004, 0.002, 0.013])
    ps = _f64([101_325.0, 100_800.0, 100_000.0, 101_000.0, 102_000.0, 101_200.0])
    geomlev = _f64([100.0, 120.0, 150.0, 200.0, 250.0, 100.0])
    cp_d = 1004.709_038_774_521_2
    cptgzlev = cp_d * t + geomlev
    cpts = _f64(
        [
            cp_d * 302.0,  # strong unstable: surface warmer than lowest level
            cp_d * 292.0,  # moderate unstable
            cp_d * 285.0 + geomlev[2],  # neutral
            cp_d * 273.5,  # moderately stable
            cp_d * 260.5,  # very stable inversion -> zeta > 5
            cp_d * 296.5,  # unstable with ocean current
        ]
    )
    qsam = _f64([0.020, 0.012, 0.007, 0.003, 0.001, 0.016])
    z0m = _f64([0.0005, 0.01, 0.05, 0.02, 0.005, 0.0004])
    z0h = _f64([0.0001, 0.002, 0.01, 0.005, 0.001, 0.0001])
    z0q = _f64([0.0001, 0.002, 0.01, 0.005, 0.001, 0.0001])
    buom = _f64([3.0e-3, 4.0e-4, 0.0, -2.0e-4, -3.0e-4, 1.0e-3])
    ucurr = _f64([0.0, 0.0, 0.0, 0.0, 0.0, 0.8])
    vcurr = _f64([0.0, 0.0, 0.0, 0.0, 0.0, -0.5])
    init_zdl_guess = _f64([-1.5, -0.4, 0.0, 0.8, 9.0, -0.6])

    n = int(u.size)
    kitt = 3
    modes: dict[str, dict[str, list[float]]] = {}
    for ldinit, label in ((1, "ldinit_true"), (0, "ldinit_false")):
        pzdl = init_zdl_guess.copy() if ldinit == 0 else _f64(np.zeros(n))
        pcfm = _f64(np.zeros(n))
        pcfh = _f64(np.zeros(n))
        pcfq = _f64(np.zeros(n))
        pkh = _f64(np.zeros(n))
        pkc = _f64(np.zeros(n))
        lib.cy49r1_vexcs_c(
            n,
            kitt,
            ldinit,
            _ptr_f64(u),
            _ptr_f64(v),
            _ptr_f64(t),
            _ptr_f64(q),
            _ptr_f64(ps),
            _ptr_f64(geomlev),
            _ptr_f64(cptgzlev),
            _ptr_f64(cpts),
            _ptr_f64(qsam),
            _ptr_f64(z0m),
            _ptr_f64(z0h),
            _ptr_f64(z0q),
            _ptr_f64(buom),
            _ptr_f64(ucurr),
            _ptr_f64(vcurr),
            _ptr_f64(pzdl),
            _ptr_f64(pcfm),
            _ptr_f64(pcfh),
            _ptr_f64(pcfq),
            _ptr_f64(pkh),
            _ptr_f64(pkc),
        )
        modes[label] = {
            "pzdl": pzdl.tolist(),
            "pcfm": pcfm.tolist(),
            "pcfh": pcfh.tolist(),
            "pcfq": pcfq.tolist(),
            "pkh": pkh.tolist(),
            "pkc": pkc.tolist(),
        }

    return {
        "n": n,
        "kitt": kitt,
        "pbl_height_m": 1000.0,
        "u": u.tolist(),
        "v": v.tolist(),
        "t": t.tolist(),
        "q": q.tolist(),
        "ps": ps.tolist(),
        "geomlev": geomlev.tolist(),
        "cptgzlev": cptgzlev.tolist(),
        "cpts": cpts.tolist(),
        "qsam": qsam.tolist(),
        "z0m": z0m.tolist(),
        "z0h": z0h.tolist(),
        "z0q": z0q.tolist(),
        "buom": buom.tolist(),
        "ucurr": ucurr.tolist(),
        "vcurr": vcurr.tolist(),
        "init_zdl": init_zdl_guess.tolist(),
        "golden": modes,
    }


def _build_vupdz0_cases(lib: ctypes.CDLL) -> dict[str, Any]:
    # 6 ocean tile (JTILE=1) cases spanning unstable convective, neutral, stable, calm, high-wind
    rg = 9.80665
    z_m = _f64([10.0, 15.0, 10.0, 20.0, 10.0, 12.0])
    geomlev = _f64(z_m * rg)
    u = _f64([3.0, 7.0, 10.0, 5.0, 0.2, 18.0])
    v = _f64([1.5, -3.0, 4.0, -2.0, 0.1, -7.0])
    t = _f64([298.0, 292.0, 288.0, 280.0, 285.0, 295.0])
    q = _f64([0.016, 0.011, 0.008, 0.005, 0.007, 0.014])
    ps = _f64([101_325.0, 101_000.0, 100_500.0, 102_000.0, 101_500.0, 99_500.0])
    sshf = _f64([-180.0, -40.0, 0.0, 35.0, 5.0, -80.0])
    slhf = _f64([-250.0, -120.0, 0.0, 10.0, 0.0, -300.0])
    ewss = _f64([0.02, 0.15, 0.30, 0.08, 1.0e-5, 0.85])
    nsss = _f64([0.01, -0.08, 0.20, -0.04, 0.0, -0.45])
    charnock = _f64([0.018, 0.018, 0.018, 0.018, 0.018, 0.025])
    charnock_hq = _f64([0.018, 0.018, 0.018, 0.018, 0.018, 0.032])
    ucurr = _f64(np.zeros(6))
    vcurr = _f64(np.zeros(6))

    n = int(t.size)
    outputs: dict[str, dict[str, list[float]]] = {}
    for lwcou2w, label in ((0, "diffusive"), (1, "sea_state")):
        pz0m = _f64(np.zeros(n))
        pz0h = _f64(np.zeros(n))
        pz0q = _f64(np.zeros(n))
        pbuom = _f64(np.zeros(n))
        pzdl = _f64(np.zeros(n))
        lib.cy49r1_vupdz0_sea_c(
            n,
            lwcou2w,
            _ptr_f64(u),
            _ptr_f64(v),
            _ptr_f64(t),
            _ptr_f64(q),
            _ptr_f64(ps),
            _ptr_f64(geomlev),
            _ptr_f64(ewss),
            _ptr_f64(nsss),
            _ptr_f64(sshf),
            _ptr_f64(slhf),
            _ptr_f64(t),
            _ptr_f64(charnock),
            _ptr_f64(charnock_hq),
            _ptr_f64(ucurr),
            _ptr_f64(vcurr),
            _ptr_f64(pz0m),
            _ptr_f64(pz0h),
            _ptr_f64(pz0q),
            _ptr_f64(pbuom),
            _ptr_f64(pzdl),
        )
        outputs[label] = {
            "pbuomti": pbuom.tolist(),
            "pzdlti": pzdl.tolist(),
            "pz0mti": pz0m.tolist(),
            "pz0hti": pz0h.tolist(),
            "pz0qti": pz0q.tolist(),
        }

    return {
        "n": n,
        "sshf": sshf.tolist(),
        "slhf": slhf.tolist(),
        "ewss": ewss.tolist(),
        "nsss": nsss.tolist(),
        "t": t.tolist(),
        "q": q.tolist(),
        "ps": ps.tolist(),
        "z_m": z_m.tolist(),
        "charnock": charnock.tolist(),
        "charnock_hq": charnock_hq.tolist(),
        "golden": outputs,
    }


def _build_sppcfl_cases(lib: ctypes.CDLL) -> dict[str, Any]:
    # 6 points spanning strong unstable, moderate unstable, neutral,
    # weakly stable, moderately stable, and very stable (zdl > 5 + KNMI limiter)
    rg = 9.80665
    cp_d = 1004.709_038_774_521_2
    rvtmp2 = 4.0 * 461.524_993_308_387_9 / cp_d - 1.0
    u = _f64([4.0, 7.0, 10.0, 6.0, 4.5, 3.0])
    v = _f64([2.0, -3.5, 4.0, -1.5, 2.0, -1.0])
    q = _f64([0.011, 0.0085, 0.0065, 0.0045, 0.0030, 0.0026])
    qsa = _f64([0.014, 0.010, 0.0070, 0.0040, 0.0025, 0.0018])
    z_m = _f64([25.0, 30.0, 20.0, 25.0, 30.0, 35.0])
    geomlev = _f64(z_m * rg)
    t_lev = _f64([297.0, 291.0, 286.0, 280.0, 275.0, 268.0])
    t_surf = _f64([301.5, 293.0, 286.0, 278.5, 271.0, 261.0])
    cptgzlev = _f64(cp_d * t_lev * (1.0 + rvtmp2 * q) + geomlev)
    cpts = _f64(cp_d * t_surf * (1.0 + rvtmp2 * qsa))
    ps = _f64([101_325.0, 100_800.0, 100_000.0, 101_200.0, 101_800.0, 102_200.0])
    z0m = _f64([0.001, 0.02, 0.05, 0.03, 0.01, 0.005])
    z0ms = _f64([0.001, 0.02, 0.05, 0.03, 0.01, 0.005])
    z0h = _f64([0.0002, 0.004, 0.01, 0.006, 0.002, 0.001])
    z0q = _f64([0.0002, 0.004, 0.01, 0.006, 0.002, 0.001])
    zdl = _f64([-1.8, -0.35, -1.0e-4, 0.40, 2.50, 7.50])
    zdl_wind = _f64([-1.8, -0.35, -1.0e-4, 0.40, 2.50, 8.00])
    ucurr = _f64([0.0, 0.0, 0.0, 0.0, 0.0, 0.6])
    vcurr = _f64([0.0, 0.0, 0.0, 0.0, 0.0, -0.4])
    pblend = _f64(z_m)
    fblend = _f64(np.sqrt((u - ucurr) ** 2 + (v - vcurr) ** 2))

    n = int(u.size)
    pu10 = _f64(np.zeros(n))
    pv10 = _f64(np.zeros(n))
    p10nu = _f64(np.zeros(n))
    p10nv = _f64(np.zeros(n))
    pust = _f64(np.zeros(n))
    pt2 = _f64(np.zeros(n))
    pd2 = _f64(np.zeros(n))
    pq2 = _f64(np.zeros(n))

    lib.cy49r1_sppcfl_c(
        n,
        1,
        _ptr_f64(u),
        _ptr_f64(v),
        _ptr_f64(q),
        _ptr_f64(geomlev),
        _ptr_f64(cpts),
        _ptr_f64(cptgzlev),
        _ptr_f64(ps),
        _ptr_f64(z0m),
        _ptr_f64(zdl_wind),
        _ptr_f64(z0ms),
        _ptr_f64(z0h),
        _ptr_f64(z0q),
        _ptr_f64(zdl),
        _ptr_f64(qsa),
        _ptr_f64(pblend),
        _ptr_f64(fblend),
        _ptr_f64(ucurr),
        _ptr_f64(vcurr),
        _ptr_f64(pu10),
        _ptr_f64(pv10),
        _ptr_f64(p10nu),
        _ptr_f64(p10nv),
        _ptr_f64(pust),
        _ptr_f64(pt2),
        _ptr_f64(pd2),
        _ptr_f64(pq2),
    )

    return {
        "n": n,
        "u": u.tolist(),
        "v": v.tolist(),
        "q": q.tolist(),
        "geomlev": geomlev.tolist(),
        "cpts": cpts.tolist(),
        "cptgzlev": cptgzlev.tolist(),
        "ps": ps.tolist(),
        "z0m": z0m.tolist(),
        "zdl_wind": zdl_wind.tolist(),
        "z0ms": z0ms.tolist(),
        "z0h": z0h.tolist(),
        "z0q": z0q.tolist(),
        "zdl": zdl.tolist(),
        "qsa": qsa.tolist(),
        "pblend": pblend.tolist(),
        "fblend": fblend.tolist(),
        "ucurr": ucurr.tolist(),
        "vcurr": vcurr.tolist(),
        "golden": {
            "pu10": pu10.tolist(),
            "pv10": pv10.tolist(),
            "p10nu": p10nu.tolist(),
            "p10nv": p10nv.tolist(),
            "pust": pust.tolist(),
            "pt2": pt2.tolist(),
            "pd2": pd2.tolist(),
            "pq2": pq2.tolist(),
        },
    }


def _build_voskin_cases(lib: ctypes.CDLL) -> dict[str, Any]:
    # 6 ocean skin points:
    # 0: daytime heating (high ssr -> warm layer)
    # 1: daytime decaying warm layer (ZDSST > 0 and ZSRD < 0, stable ZDL > 0)
    # 2: nighttime cooling (slr negative -> cool skin)
    # 3: high wind nighttime cooling
    # 4: cold polar SST near freezing
    # 5: strong afternoon heating with gentle wind & Langmuir Stokes drift
    dt_seconds = 3600.0
    ssr = _f64([750.0, 40.0, 0.0, 0.0, 120.0, 520.0])
    slr = _f64([-55.0, -75.0, -85.0, -60.0, -45.0, -65.0])
    sshf = _f64([-10.0, -25.0, -30.0, -45.0, -15.0, -12.0])
    slhf = _f64([-60.0, -110.0, -120.0, -180.0, -40.0, -85.0])
    ewss = _f64([-0.02, -0.05, -0.08, -0.35, -0.10, -0.04])
    nsss = _f64([-0.01, 0.02, -0.04, -0.15, 0.03, -0.02])
    u = _f64([2.0, 3.5, 5.0, 14.0, 6.0, 3.0])
    v = _f64([1.0, -1.5, -2.0, 6.0, -2.0, 1.5])
    sst = _f64([299.0, 299.0, 296.0, 294.0, 273.5, 298.0])
    t_skin_prev = _f64([298.8, 300.2, 295.7, 293.8, 273.3, 298.9])
    u_stokes = _f64([0.08, 0.12, 0.10, 0.25, 0.05, 0.15])
    v_stokes = _f64([0.03, -0.04, 0.02, 0.10, -0.02, 0.06])
    n = int(ssr.size)

    configs: dict[str, list[float]] = {}
    for wa, co, la, label in (
        (1, 1, 0, "warm_and_cool_no_langmuir"),
        (1, 1, 1, "warm_and_cool_langmuir"),
        (0, 1, 0, "cool_skin_only"),
    ):
        ptsk = _f64(np.zeros(n))
        lib.cy49r1_voskin_c(
            n,
            dt_seconds,
            wa,
            co,
            la,
            _ptr_f64(ssr),
            _ptr_f64(slr),
            _ptr_f64(sshf),
            _ptr_f64(slhf),
            _ptr_f64(ewss),
            _ptr_f64(nsss),
            _ptr_f64(u),
            _ptr_f64(v),
            _ptr_f64(t_skin_prev),
            _ptr_f64(sst),
            _ptr_f64(u_stokes),
            _ptr_f64(v_stokes),
            _ptr_f64(ptsk),
        )
        configs[label] = ptsk.tolist()

    return {
        "n": n,
        "dt_seconds": dt_seconds,
        "ssr": ssr.tolist(),
        "slr": slr.tolist(),
        "sshf": sshf.tolist(),
        "slhf": slhf.tolist(),
        "ewss": ewss.tolist(),
        "nsss": nsss.tolist(),
        "u": u.tolist(),
        "v": v.tolist(),
        "t_skin_prev": t_skin_prev.tolist(),
        "sst": sst.tolist(),
        "u_stokes": u_stokes.tolist(),
        "v_stokes": v_stokes.tolist(),
        "golden": configs,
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

    tmp_path = pathlib.Path(tempfile.mkdtemp(prefix="cy49r1_phys_build_"))
    try:
        if args.openifs_root is not None:
            openifs_root = args.openifs_root.resolve()
        else:
            openifs_root = tmp_path / "openifs_src"
            fetch_upstream_tree(openifs_root)

        so_path = _compile_cy49r1_physics_shared(
            openifs_root, tmp_path / "build", fc=args.fc
        )
        lib = _bind_library(so_path)

        payload: dict[str, Any] = {
            "provenance": {
                "schema_version": GOLDEN_SCHEMA_VERSION,
                "upstream_repo": OPENIFS_REPO,
                "upstream_version": OPENIFS_VERSION,
                "upstream_commit_sha": OPENIFS_COMMIT,
                "routine_or_api": "SATUR,CUADJTQ,VEXCS,VUPDZ0,SPPCFL,VOSKIN",
                "compiler_or_env": args.compiler_env,
                "generated_by": "tools/golden_drivers/gen_openifs_cy49r1_physics.py",
            },
            "cases": {
                "satur": _build_satur_cases(lib),
                "cuadjtq": _build_cuadjtq_cases(lib),
                "vexcs": _build_vexcs_cases(lib),
                "vupdz0_sea": _build_vupdz0_cases(lib),
                "sppcfl": _build_sppcfl_cases(lib),
                "voskin": _build_voskin_cases(lib),
            },
        }

        write_golden_fixture(
            args.out_dir / "openifs_cy49r1_physics_thermo_surface_v1.json",
            payload,
            repo_root=REPO_ROOT,
        )
    finally:
        shutil.rmtree(tmp_path, ignore_errors=True)


if __name__ == "__main__":
    main()
