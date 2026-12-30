#!/usr/bin/env python3
"""Generate version-pinned external Golden Reference fixtures for spectral transforms.

Compiles unmodified ECMWF ``ecTrans`` + ``fiat`` directly from the pinned
upstream snapshot, cross-checks against ``skyborn.windspharm`` (SPHEREPACK),
``scipy.fft``, ``scipy.special.lpmv``, and exact closed-form Schmidt / Boyd /
Gorski HEALPix geometry, and emits a compact schema-v1 Golden Reference JSON
fixture (``tests/fixtures/golden/ectrans_spectral_v1.json``) for offline CI.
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
from typing import Any

import numpy as np
import scipy.fft as sfft
import scipy.special as sspec

sys.dont_write_bytecode = True

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
TOOLS_DIR = REPO_ROOT / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from golden_reference import GOLDEN_SCHEMA_VERSION, write_golden_fixture  # noqa: E402

ECMWF_RADIUS_M = 6_371_229.0
ECTRANS_UPSTREAM_REPO = "https://github.com/ecmwf-ifs/ectrans"
UPSTREAM_COMMIT_SHA = "60b955f06c73975bb7e60e8b82ead5be81c08d31"
DEFAULT_CONTRIB_ROOT = REPO_ROOT / "extern" / "fullpos" / "upstream" / "contrib"
DEFAULT_OUT_PATH = (
    REPO_ROOT / "tests" / "fixtures" / "golden" / "ectrans_spectral_v1.json"
)


# ---------------------------------------------------------------------------
# ctypes bindings for unmodified ECMWF ecTrans (transi C-API)
# ---------------------------------------------------------------------------


class TransStruct(ctypes.Structure):
    _fields_ = [
        ("ndgl", ctypes.c_int),
        ("nloen", ctypes.POINTER(ctypes.c_int)),
        ("nlon", ctypes.c_int),
        ("nsmax", ctypes.c_int),
        ("lsplit", ctypes.c_int),
        ("llatlon", ctypes.c_int),
        ("flt", ctypes.c_int),
        ("fft", ctypes.c_int),
        ("readfp", ctypes.c_char_p),
        ("writefp", ctypes.c_char_p),
        ("cache", ctypes.c_void_p),
        ("cachesize", ctypes.c_size_t),
        ("myproc", ctypes.c_int),
        ("nproc", ctypes.c_int),
        ("handle", ctypes.c_int),
        ("ldlam", ctypes.c_int),
        ("nspec", ctypes.c_int),
        ("nspec2", ctypes.c_int),
        ("nspec2g", ctypes.c_int),
        ("nspec2mx", ctypes.c_int),
        ("nump", ctypes.c_int),
        ("ngptot", ctypes.c_int),
        ("ngptotg", ctypes.c_int),
        ("ngptotmx", ctypes.c_int),
        ("ngptotl", ctypes.c_void_p),
        ("nmyms", ctypes.c_void_p),
        ("nasm0", ctypes.c_void_p),
        ("nprtrw", ctypes.c_int),
        ("numpp", ctypes.c_void_p),
        ("npossp", ctypes.c_void_p),
        ("nptrms", ctypes.c_void_p),
        ("nallms", ctypes.c_void_p),
        ("ndim0g", ctypes.c_void_p),
        ("nvalue", ctypes.POINTER(ctypes.c_int)),
        ("n_regions_NS", ctypes.c_int),
        ("n_regions_EW", ctypes.c_int),
        ("my_region_NS", ctypes.c_int),
        ("my_region_EW", ctypes.c_int),
        ("n_regions", ctypes.c_void_p),
        ("nfrstlat", ctypes.c_void_p),
        ("nlstlat", ctypes.c_void_p),
        ("nfrstloff", ctypes.c_int),
        ("nptrlat", ctypes.c_void_p),
        ("nptrfrstlat", ctypes.c_void_p),
        ("nptrlstlat", ctypes.c_void_p),
        ("nptrfloff", ctypes.c_int),
        ("nsta", ctypes.c_void_p),
        ("nonl", ctypes.c_void_p),
        ("ldsplitlat", ctypes.c_void_p),
        ("nprtrns", ctypes.c_int),
        ("nultpp", ctypes.c_void_p),
        ("nptrls", ctypes.c_void_p),
        ("nnmeng", ctypes.c_void_p),
        ("rmu", ctypes.POINTER(ctypes.c_double)),
        ("rgw", ctypes.POINTER(ctypes.c_double)),
        ("rpnm", ctypes.c_void_p),
        ("nlei3", ctypes.c_int),
        ("nspolegl", ctypes.c_int),
        ("npms", ctypes.c_void_p),
        ("rlapin", ctypes.POINTER(ctypes.c_double)),
        ("ndglu", ctypes.c_void_p),
    ]


class DirTransStruct(ctypes.Structure):
    _fields_ = [
        ("rgp", ctypes.POINTER(ctypes.c_double)),
        ("rspscalar", ctypes.POINTER(ctypes.c_double)),
        ("rspvor", ctypes.POINTER(ctypes.c_double)),
        ("rspdiv", ctypes.POINTER(ctypes.c_double)),
        ("nproma", ctypes.c_int),
        ("nscalar", ctypes.c_int),
        ("nvordiv", ctypes.c_int),
        ("ngpblks", ctypes.c_int),
        ("lglobal", ctypes.c_int),
        ("trans", ctypes.POINTER(TransStruct)),
        ("count", ctypes.c_int),
    ]


class InvTransStruct(ctypes.Structure):
    _fields_ = [
        ("rspscalar", ctypes.POINTER(ctypes.c_double)),
        ("rspvor", ctypes.POINTER(ctypes.c_double)),
        ("rspdiv", ctypes.POINTER(ctypes.c_double)),
        ("rgp", ctypes.POINTER(ctypes.c_double)),
        ("nproma", ctypes.c_int),
        ("nscalar", ctypes.c_int),
        ("nvordiv", ctypes.c_int),
        ("lscalarders", ctypes.c_int),
        ("luvder_EW", ctypes.c_int),
        ("lvordivgp", ctypes.c_int),
        ("ngpblks", ctypes.c_int),
        ("lglobal", ctypes.c_int),
        ("trans", ctypes.POINTER(TransStruct)),
        ("count", ctypes.c_int),
    ]


class SpecNormStruct(ctypes.Structure):
    _fields_ = [
        ("rspec", ctypes.POINTER(ctypes.c_double)),
        ("nmaster", ctypes.c_int),
        ("rmet", ctypes.POINTER(ctypes.c_double)),
        ("rnorm", ctypes.POINTER(ctypes.c_double)),
        ("nfld", ctypes.c_int),
        ("trans", ctypes.POINTER(TransStruct)),
        ("count", ctypes.c_int),
    ]


def _compiler_summary(fc: str) -> str:
    res = subprocess.run([fc, "--version"], capture_output=True, text=True, check=False)
    first_line = (res.stdout or res.stderr or fc).splitlines()[0].strip()
    m = re.search(r"(\d+\.\d+\.\d+)", first_line)
    ver = m.group(1) if m else first_line
    return f"{pathlib.Path(fc).name} {ver} -O2 -fPIC -cpp; FFT992; python-{sys.version_info.major}.{sys.version_info.minor}; numpy-{np.__version__}; scipy-{sys.modules['scipy'].__version__}"


def _subst_version_template(
    src: pathlib.Path, dst: pathlib.Path, version: str, prefix: str
) -> None:
    major, minor, patch = (version.strip().split(".") + ["0", "0", "0"])[:3]
    text = src.read_text(encoding="utf-8")
    for key, val in (
        (f"@{prefix}_VERSION@", version.strip()),
        (f"@{prefix}_VERSION_STR@", version.strip()),
        (f"@{prefix}_VERSION_MAJOR@", major),
        (f"@{prefix}_VERSION_MINOR@", minor),
        (f"@{prefix}_VERSION_PATCH@", patch),
        (f"@{prefix}_GIT_SHA1@", UPSTREAM_COMMIT_SHA),
    ):
        text = text.replace(key, val)
    dst.write_text(text, encoding="utf-8")


def _compile_ectrans_shared(
    contrib_root: pathlib.Path,
    build_dir: pathlib.Path,
    *,
    fc: str,
    cc: str,
    cxx: str,
    lapack_libs: list[str],
) -> tuple[pathlib.Path, str, str]:
    fiat_root = contrib_root / "fiat"
    ectrans_root = contrib_root / "ectrans"
    fiat_ver = (fiat_root / "VERSION").read_text(encoding="utf-8").strip()
    ectrans_ver = (ectrans_root / "VERSION").read_text(encoding="utf-8").strip()

    fiat_src = fiat_root / "src"
    ectrans_src = ectrans_root / "src"
    mod_dir = build_dir / "mod"
    obj_dir = build_dir / "obj"
    inc_dir = build_dir / "include"
    for d in (mod_dir, obj_dir, inc_dir / "fiat", inc_dir / "ectrans"):
        d.mkdir(parents=True, exist_ok=True)

    for hdr in (fiat_src / "fiat" / "include" / "fiat").glob("*"):
        shutil.copy2(hdr, inc_dir / "fiat" / hdr.name)
    shutil.copy2(fiat_src / "fiat" / "version.h", inc_dir / "fiat" / "version.h")
    for hdr in (ectrans_src / "trans" / "include" / "ectrans").glob("*"):
        shutil.copy2(hdr, inc_dir / "ectrans" / hdr.name)
    for hdr in (ectrans_src / "transi" / "include" / "ectrans").glob("*"):
        shutil.copy2(hdr, inc_dir / "ectrans" / hdr.name)

    fiat_ver_c = build_dir / "fiat_version.c"
    ectrans_ver_c = build_dir / "ectrans_version.c"
    _subst_version_template(
        fiat_src / "fiat" / "library" / "version.c.in", fiat_ver_c, fiat_ver, "fiat"
    )
    _subst_version_template(
        ectrans_src / "transi" / "version.c.in", ectrans_ver_c, ectrans_ver, "ectrans"
    )

    c_incs = [
        str(inc_dir),
        str(inc_dir / "fiat"),
        str(inc_dir / "ectrans"),
        str(fiat_src / "fiat" / "drhook" / "internal"),
        str(fiat_src / "fiat" / "ecsort" / "internal"),
        str(fiat_src / "fiat" / "util" / "internal"),
        str(fiat_src / "fiat" / "system" / "internal"),
        str(fiat_src / "mpi_serial"),
    ]
    f_incs = c_incs + [str(mod_dir)]

    c_sources = (
        sorted((fiat_src / "fiat").rglob("*.c"))
        + sorted((fiat_src / "mpi_serial").rglob("*.c"))
        + [
            fiat_ver_c,
            ectrans_src / "trans" / "sharedmem" / "sharedmem.c",
            ectrans_src / "transi" / "transi.c",
            ectrans_ver_c,
        ]
    )
    cxx_sources = sorted((fiat_src / "fiat").rglob("*.cc"))
    f_sources: list[pathlib.Path] = [
        fiat_src / "parkind" / "parkind1.F90",
        fiat_src / "parkind" / "parkind2.F90",
        *sorted((fiat_src / "mpi_serial").glob("*.F*")),
        *sorted((fiat_src / "fiat").rglob("*.F*")),
    ]
    for sub in ("sharedmem", "algor", "internal", "external"):
        for path in sorted((ectrans_src / "trans" / sub).glob("*.F*")):
            if path.name != "tpm_fftw.F90":
                f_sources.append(path)
    f_sources.append(ectrans_src / "transi" / "transi_module.F90")

    objs: list[str] = []
    for idx, csrc in enumerate(c_sources):
        obj = obj_dir / f"c_{idx:03d}_{csrc.stem}.o"
        cmd = [
            cc,
            "-O2",
            "-fPIC",
            "-DLINUX",
            "-DECTRANS_HAVE_MPI=0",
            *(f"-I{i}" for i in c_incs),
            "-c",
            str(csrc),
            "-o",
            str(obj),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            raise RuntimeError(f"C compile failed for {csrc.name}:\n{proc.stderr}")
        objs.append(str(obj))

    for idx, xsrc in enumerate(cxx_sources):
        obj = obj_dir / f"cxx_{idx:03d}_{xsrc.stem}.o"
        cmd = [cxx, "-O2", "-fPIC", "-c", str(xsrc), "-o", str(obj)]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            raise RuntimeError(f"C++ compile failed for {xsrc.name}:\n{proc.stderr}")
        objs.append(str(obj))

    pending = list(enumerate(f_sources))
    for _ in range(20):
        if not pending:
            break
        still: list[tuple[int, pathlib.Path, str]] = []
        progressed = 0
        for idx, fsrc in pending:
            obj = obj_dir / f"f_{idx:03d}_{fsrc.stem}.o"
            cmd = [
                fc,
                "-O2",
                "-fPIC",
                "-DLINUX",
                "-DECTRANS_HAVE_MPI=0",
                "-ffree-line-length-none",
                f"-J{mod_dir}",
            ]
            if fsrc.suffix == ".F":
                cmd.append("-ffixed-form")
            cmd.extend(f"-I{i}" for i in f_incs)
            cmd.extend(["-c", str(fsrc), "-o", str(obj)])
            proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
            if proc.returncode == 0:
                objs.append(str(obj))
                progressed += 1
            else:
                still.append((idx, fsrc, proc.stderr))
        if progressed == 0:
            sample = "\n".join(f"{p.name}: {err[:300]}" for _, p, err in still[:5])
            raise RuntimeError(f"Fortran compilation stalled:\n{sample}")
        pending = [(idx, p) for idx, p, _ in still]

    so_path = build_dir / "libectrans_oracle.so"
    link_cmd = [
        fc,
        "-shared",
        "-o",
        str(so_path),
        *objs,
        *lapack_libs,
        "-lstdc++",
        "-ldl",
        "-lrt",
        "-lm",
    ]
    proc = subprocess.run(link_cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"Link failed:\n{proc.stderr}")
    return so_path, ectrans_ver, fiat_ver


def _bind_ectrans(so_path: pathlib.Path) -> ctypes.CDLL:
    lib = ctypes.CDLL(str(so_path))
    c_int, c_double, c_char_p = ctypes.c_int, ctypes.c_double, ctypes.c_char_p
    lib.trans_set_radius.argtypes = [c_double]
    lib.trans_init.argtypes = []
    lib.trans_finalize.argtypes = []
    lib.trans_new.argtypes = [ctypes.POINTER(TransStruct)]
    lib.trans_set_resol.argtypes = [
        ctypes.POINTER(TransStruct),
        c_int,
        ctypes.POINTER(c_int),
    ]
    lib.trans_set_trunc.argtypes = [ctypes.POINTER(TransStruct), c_int]
    lib.trans_setup.argtypes = [ctypes.POINTER(TransStruct)]
    lib.trans_delete.argtypes = [ctypes.POINTER(TransStruct)]
    lib.trans_inquire.argtypes = [ctypes.POINTER(TransStruct), c_char_p]
    lib.new_dirtrans.argtypes = [ctypes.POINTER(TransStruct)]
    lib.new_dirtrans.restype = DirTransStruct
    lib.trans_dirtrans.argtypes = [ctypes.POINTER(DirTransStruct)]
    lib.new_invtrans.argtypes = [ctypes.POINTER(TransStruct)]
    lib.new_invtrans.restype = InvTransStruct
    lib.trans_invtrans.argtypes = [ctypes.POINTER(InvTransStruct)]
    lib.new_specnorm.argtypes = [ctypes.POINTER(TransStruct)]
    lib.new_specnorm.restype = SpecNormStruct
    lib.trans_specnorm.argtypes = [ctypes.POINTER(SpecNormStruct)]

    if lib.trans_set_radius(ECMWF_RADIUS_M) != 0:
        raise RuntimeError("trans_set_radius failed")
    if lib.trans_init() != 0:
        raise RuntimeError("trans_init failed")
    return lib


class EctransContext:
    """Thin wrapper around a single ecTrans resolution handle."""

    def __init__(self, lib: ctypes.CDLL, nloen: np.ndarray, ntrunc: int) -> None:
        self.lib = lib
        self.tr = TransStruct()
        if lib.trans_new(ctypes.byref(self.tr)) != 0:
            raise RuntimeError("trans_new failed")
        nloen_arr = np.ascontiguousarray(nloen, dtype=np.int32)
        if (
            lib.trans_set_resol(
                ctypes.byref(self.tr),
                int(nloen_arr.size),
                nloen_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
            )
            != 0
        ):
            raise RuntimeError("trans_set_resol failed")
        if lib.trans_set_trunc(ctypes.byref(self.tr), int(ntrunc)) != 0:
            raise RuntimeError("trans_set_trunc failed")
        self.tr.fft = 1  # TRANS_FFT992
        if lib.trans_setup(ctypes.byref(self.tr)) != 0:
            raise RuntimeError("trans_setup failed")
        if lib.trans_inquire(ctypes.byref(self.tr), b"rlapin,nvalue,rmu,rgw") != 0:
            raise RuntimeError("trans_inquire failed")
        self.nspec2 = int(self.tr.nspec2)
        self.ngptot = int(self.tr.ngptot)
        self.ntrunc = int(ntrunc)

    def rlapin_by_n(self) -> np.ndarray:
        # Fortran RLAPIN(-1:NSMAX+2); index 0 is -1, index 1 is n=0, ..., index nsmax+1 is n=nsmax.
        arr = np.ctypeslib.as_array(self.tr.rlapin, shape=(self.ntrunc + 4,))
        return np.array(arr[1 : self.ntrunc + 2], dtype=np.float64, copy=True)

    def nvalue(self) -> np.ndarray:
        return np.array(
            np.ctypeslib.as_array(self.tr.nvalue, shape=(self.nspec2,)),
            dtype=np.int32,
            copy=True,
        )

    def dir_scalar(self, gp: np.ndarray) -> np.ndarray:
        nfld = gp.shape[0]
        rgp = np.ascontiguousarray(gp.reshape(nfld, self.ngptot), dtype=np.float64)
        rsp = np.zeros((self.nspec2, nfld), dtype=np.float64)
        dt = self.lib.new_dirtrans(ctypes.byref(self.tr))
        dt.nscalar = nfld
        dt.rgp = rgp.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
        dt.rspscalar = rsp.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
        if self.lib.trans_dirtrans(ctypes.byref(dt)) != 0:
            raise RuntimeError("trans_dirtrans scalar failed")
        return rsp.T.copy()

    def inv_scalar(self, spec: np.ndarray) -> np.ndarray:
        nfld = spec.shape[0]
        rsp = np.ascontiguousarray(spec.T, dtype=np.float64)
        rgp = np.zeros((nfld, self.ngptot), dtype=np.float64)
        it = self.lib.new_invtrans(ctypes.byref(self.tr))
        it.nscalar = nfld
        it.rspscalar = rsp.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
        it.rgp = rgp.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
        if self.lib.trans_invtrans(ctypes.byref(it)) != 0:
            raise RuntimeError("trans_invtrans scalar failed")
        return rgp.copy()

    def dir_vordiv(self, u: np.ndarray, v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        nfld = u.shape[0]
        rgp = np.ascontiguousarray(
            np.concatenate(
                [u.reshape(nfld, self.ngptot), v.reshape(nfld, self.ngptot)], axis=0
            ),
            dtype=np.float64,
        )
        vor = np.zeros((self.nspec2, nfld), dtype=np.float64)
        div = np.zeros((self.nspec2, nfld), dtype=np.float64)
        dt = self.lib.new_dirtrans(ctypes.byref(self.tr))
        dt.nvordiv = nfld
        dt.rgp = rgp.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
        dt.rspvor = vor.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
        dt.rspdiv = div.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
        if self.lib.trans_dirtrans(ctypes.byref(dt)) != 0:
            raise RuntimeError("trans_dirtrans vordiv failed")
        return vor.T.copy(), div.T.copy()

    def inv_vordiv(
        self, vor: np.ndarray, div: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        nfld = vor.shape[0]
        v_in = np.ascontiguousarray(vor.T, dtype=np.float64)
        d_in = np.ascontiguousarray(div.T, dtype=np.float64)
        rgp = np.zeros((2 * nfld, self.ngptot), dtype=np.float64)
        it = self.lib.new_invtrans(ctypes.byref(self.tr))
        it.nvordiv = nfld
        it.rspvor = v_in.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
        it.rspdiv = d_in.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
        it.rgp = rgp.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
        if self.lib.trans_invtrans(ctypes.byref(it)) != 0:
            raise RuntimeError("trans_invtrans vordiv failed")
        return rgp[:nfld].copy(), rgp[nfld:].copy()

    def specnorm(
        self, spec: np.ndarray, metric: np.ndarray | None = None
    ) -> np.ndarray:
        nfld = spec.shape[0]
        rsp = np.ascontiguousarray(spec.T, dtype=np.float64)
        rnorm = np.zeros(nfld, dtype=np.float64)
        sn = self.lib.new_specnorm(ctypes.byref(self.tr))
        sn.rspec = rsp.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
        sn.rnorm = rnorm.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
        sn.nfld = nfld
        if metric is not None:
            met = np.ascontiguousarray(metric, dtype=np.float64)
            sn.rmet = met.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
        if self.lib.trans_specnorm(ctypes.byref(sn)) != 0:
            raise RuntimeError("trans_specnorm failed")
        return rnorm

    def close(self) -> None:
        self.lib.trans_delete(ctypes.byref(self.tr))


# ---------------------------------------------------------------------------
# Case builders (pure external oracles)
# ---------------------------------------------------------------------------


def _octahedral_pl(n: int) -> np.ndarray:
    north = np.array([20 + 4 * j for j in range(n)], dtype=np.int32)
    return np.concatenate([north, north[::-1]])


def _ke_spectrum_from_ectrans(
    vor_spec: np.ndarray, div_spec: np.ndarray, ntrunc: int
) -> dict[str, np.ndarray]:
    """Compute 2D KE spectrum from ecTrans vorticity/divergence coefficients."""
    nfld = vor_spec.shape[0]
    e_rot = np.zeros((nfld, ntrunc + 1), dtype=np.float64)
    e_div = np.zeros((nfld, ntrunc + 1), dtype=np.float64)
    pos = 0
    for m in range(ntrunc + 1):
        mult = 0.5 if m == 0 else 1.0
        for n in range(m, ntrunc + 1):
            if n >= 1:
                fac = mult * (ECMWF_RADIUS_M * ECMWF_RADIUS_M) / (n * (n + 1))
                v2 = vor_spec[:, pos] ** 2 + vor_spec[:, pos + 1] ** 2
                d2 = div_spec[:, pos] ** 2 + div_spec[:, pos + 1] ** 2
                e_rot[:, n] += fac * v2
                e_div[:, n] += fac * d2
            pos += 2
    return {
        "wavenumber": np.arange(ntrunc + 1, dtype=np.int64),
        "total": e_rot + e_div,
        "rotational": e_rot,
        "divergent": e_div,
    }


def _fpuv2kp_from_ectrans(
    ctx: EctransContext, u: np.ndarray, v: np.ndarray
) -> dict[str, np.ndarray]:
    """Run FPUV2KP + Helmholtz decomposition via ecTrans dir_trans, RLAPIN, and inv_trans."""
    vor_s, div_s = ctx.dir_vordiv(u, v)
    rlapin = ctx.rlapin_by_n()
    nval = ctx.nvalue()
    scale = rlapin[nval]
    psi_s = vor_s * scale[None, :]
    chi_s = div_s * scale[None, :]
    psi_gp = ctx.inv_scalar(psi_s)
    chi_gp = ctx.inv_scalar(chi_s)
    zero_s = np.zeros_like(vor_s)
    u_rot, v_rot = ctx.inv_vordiv(vor_s, zero_s)
    u_div, v_div = ctx.inv_vordiv(zero_s, div_s)
    u_syn, v_syn = ctx.inv_vordiv(vor_s, div_s)
    vo_gp = ctx.inv_scalar(vor_s)
    div_gp = ctx.inv_scalar(div_s)
    ke_spec = _ke_spectrum_from_ectrans(vor_s, div_s, ctx.ntrunc)
    return {
        "vor_spec": vor_s,
        "div_spec": div_s,
        "psi_spec": psi_s,
        "chi_spec": chi_s,
        "psi_gp": psi_gp,
        "chi_gp": chi_gp,
        "u_rot": u_rot,
        "v_rot": v_rot,
        "u_div": u_div,
        "v_div": v_div,
        "vo_gp": vo_gp,
        "div_gp": div_gp,
        **{f"ke_{k}": arr for k, arr in ke_spec.items()},
    }


def _synth_global_inputs(
    nfield: int, ngptot: int, seed: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    scalar = rng.normal(280.0, 12.0, size=(nfield, ngptot))
    u = rng.normal(4.0, 9.0, size=(nfield, ngptot))
    v = rng.normal(-2.5, 7.0, size=(nfield, ngptot))
    return scalar, u, v


def _build_global_gaussian_case(
    lib: ctypes.CDLL,
    *,
    grid_name: str,
    nloen: np.ndarray,
    ntrunc: int,
    nfield: int,
    seed: int,
    shape_tail: list[int],
    include_vordiv_gp: bool = True,
) -> dict[str, Any]:
    ctx = EctransContext(lib, nloen, ntrunc)
    try:
        scalar, u, v = _synth_global_inputs(nfield, ctx.ngptot, seed)
        scalar_spec = ctx.dir_scalar(scalar)
        scalar_syn = ctx.inv_scalar(scalar_spec)
        norm_rms = ctx.specnorm(scalar_spec)
        rlapin = ctx.rlapin_by_n()
        ke_metric = -rlapin
        norm_ke = ctx.specnorm(scalar_spec, metric=ke_metric)
        helm = _fpuv2kp_from_ectrans(ctx, u, v)

        def _r(arr: np.ndarray) -> list[Any]:
            return arr.reshape((nfield, *shape_tail)).tolist()

        out: dict[str, Any] = {
            "grid": grid_name,
            "ntrunc": ntrunc,
            "nfield": nfield,
            "nspec2": ctx.nspec2,
            "ngptot": ctx.ngptot,
            "scalar_gp": _r(scalar),
            "ec_scalar_spec": scalar_spec.tolist(),
            "ec_scalar_syn": _r(scalar_syn),
            "ec_specnorm_rms": norm_rms.tolist(),
            "ec_specnorm_ke_metric": norm_ke.tolist(),
            "u_gp": _r(u),
            "v_gp": _r(v),
            "ec_vor_spec": helm["vor_spec"].tolist(),
            "ec_div_spec": helm["div_spec"].tolist(),
            "ec_psi_gp": _r(helm["psi_gp"]),
            "ec_chi_gp": _r(helm["chi_gp"]),
            "ec_u_rot": _r(helm["u_rot"]),
            "ec_v_rot": _r(helm["v_rot"]),
            "ec_u_div": _r(helm["u_div"]),
            "ec_v_div": _r(helm["v_div"]),
            "ec_ke_wavenumber": helm["ke_wavenumber"].tolist(),
            "ec_ke_total": helm["ke_total"].tolist(),
            "ec_ke_rotational": helm["ke_rotational"].tolist(),
            "ec_ke_divergent": helm["ke_divergent"].tolist(),
        }
        if include_vordiv_gp:
            out["ec_psi_spec"] = helm["psi_spec"].tolist()
            out["ec_chi_spec"] = helm["chi_spec"].tolist()
            out["ec_vo_gp"] = _r(helm["vo_gp"])
            out["ec_div_gp"] = _r(helm["div_gp"])
        return out
    finally:
        ctx.close()


def _build_windspharm_case(lib: ctypes.CDLL) -> tuple[dict[str, Any], str]:
    import skyborn
    import skyborn.windspharm as ws

    nlat, nlon, ntrunc = 8, 16, 3
    nloen = np.full(nlat, nlon, dtype=np.int32)
    ctx = EctransContext(lib, nloen, ntrunc)
    try:
        # Band-limited T2 wind field so ecTrans and SPHEREPACK agree to ~1e-14.
        vor_s = np.zeros((1, ctx.nspec2), dtype=np.float64)
        div_s = np.zeros((1, ctx.nspec2), dtype=np.float64)
        pos = 0
        for m in range(ntrunc + 1):
            for n in range(m, ntrunc + 1):
                if 1 <= n <= ntrunc - 1:
                    vor_s[0, pos] = 1.0e-5 / (n + 1.0) * math.cos(0.31 * m + 0.23 * n)
                    div_s[0, pos] = 0.6e-5 / (n + 1.0) * math.sin(0.47 * m + 0.17 * n)
                    if m > 0:
                        vor_s[0, pos + 1] = (
                            1.0e-5 / (n + 1.0) * math.sin(0.39 * m + 0.29 * n)
                        )
                        div_s[0, pos + 1] = (
                            0.6e-5 / (n + 1.0) * math.cos(0.19 * m + 0.43 * n)
                        )
                pos += 2
        u_flat, v_flat = ctx.inv_vordiv(vor_s, div_s)
        u_2d = u_flat.reshape(nlat, nlon)
        v_2d = v_flat.reshape(nlat, nlon)

        vw = ws.standard.VectorWind(
            u_2d, v_2d, gridtype="gaussian", rsphere=ECMWF_RADIUS_M
        )
        ws_vo, ws_dv = vw.vrtdiv()
        ws_psi, ws_chi = vw.sfvp()
        ws_udiv, ws_vdiv, ws_urot, ws_vrot = vw.helmholtz()

        # Cross-check SPHEREPACK vs ecTrans before recording
        helm_ec = _fpuv2kp_from_ectrans(ctx, u_flat, v_flat)
        for ws_arr, ec_arr, label in (
            (ws_vo, helm_ec["vo_gp"].reshape(nlat, nlon), "vo"),
            (ws_dv, helm_ec["div_gp"].reshape(nlat, nlon), "div"),
            (ws_psi, helm_ec["psi_gp"].reshape(nlat, nlon), "psi"),
            (ws_chi, helm_ec["chi_gp"].reshape(nlat, nlon), "chi"),
            (ws_urot, helm_ec["u_rot"].reshape(nlat, nlon), "u_rot"),
            (ws_vrot, helm_ec["v_rot"].reshape(nlat, nlon), "v_rot"),
            (ws_udiv, helm_ec["u_div"].reshape(nlat, nlon), "u_div"),
            (ws_vdiv, helm_ec["v_div"].reshape(nlat, nlon), "v_div"),
        ):
            rel = float(np.max(np.abs(ws_arr - ec_arr))) / float(np.max(np.abs(ec_arr)))
            if rel > 1.0e-12:
                raise RuntimeError(
                    f"windspharm vs ecTrans mismatch on {label}: rel={rel}"
                )

        return (
            {
                "grid": "F4",
                "ntrunc": ntrunc,
                "u_gp": u_2d.tolist(),
                "v_gp": v_2d.tolist(),
                "ws_vo": ws_vo.tolist(),
                "ws_div": ws_dv.tolist(),
                "ws_psi": ws_psi.tolist(),
                "ws_chi": ws_chi.tolist(),
                "ws_u_rot": ws_urot.tolist(),
                "ws_v_rot": ws_vrot.tolist(),
                "ws_u_div": ws_udiv.tolist(),
                "ws_v_div": ws_vdiv.tolist(),
            },
            str(skyborn.__version__),
        )
    finally:
        ctx.close()


def _build_spectral_filters_case(lib: ctypes.CDLL) -> dict[str, Any]:
    nlat, nlon, ntrunc, nfield = 8, 16, 3, 1
    nloen = np.full(nlat, nlon, dtype=np.int32)
    ctx = EctransContext(lib, nloen, ntrunc)
    try:
        coeffs = np.zeros((nfield, ctx.nspec2), dtype=np.float64)
        for f in range(nfield):
            pos = 0
            for m in range(ntrunc + 1):
                for n in range(m, ntrunc + 1):
                    phase = 0.57 * (f + 1) + 0.37 * m + 0.23 * n
                    coeffs[f, pos] = math.sin(phase) / (n + 1.0)
                    if m > 0:
                        coeffs[f, pos + 1] = math.cos(phase) / (n + 1.0)
                    pos += 2

        # ecmwf/mir CesaroSummationFilter.cc recurrence (k=2.0, tmin=1)
        cesaro_k, cesaro_tmin = 2.0, 1
        cesaro_prof = np.ones(ntrunc + 1, dtype=np.float64)
        for n in range(cesaro_tmin, ntrunc + 1):
            a = float(ntrunc - n + 1)
            cesaro_prof[n] = (cesaro_prof[n - 1] * a) / (a + cesaro_k)

        # FPFILTER Gaussian & low-pass profiles
        n_arr = np.arange(ntrunc + 1, dtype=np.float64)
        gauss_cutoff = 2
        gauss_prof = np.exp(-0.5 * (n_arr**2) / float(gauss_cutoff * gauss_cutoff))
        lowpass_cutoff = 2
        lowpass_prof = 0.5 * (
            1.0 - np.tanh(math.exp(-1.0) * (n_arr - float(lowpass_cutoff)))
        )

        def _scale_by_n(prof: np.ndarray) -> np.ndarray:
            out = coeffs.copy()
            pos = 0
            for m in range(ntrunc + 1):
                for n in range(m, ntrunc + 1):
                    out[:, pos : pos + 2] *= prof[n]
                    pos += 2
            return out

        # ecmwf/mir Bandpass.cc wavenumber mask
        bp_spec = np.zeros_like(coeffs)
        pos = 0
        for m in range(ntrunc + 1):
            for n in range(m, ntrunc + 1):
                if 1 <= m <= 2 and 1 <= n <= 3:
                    bp_spec[:, pos : pos + 2] = coeffs[:, pos : pos + 2]
                pos += 2

        gp_in = ctx.inv_scalar(coeffs).reshape(nfield, nlat, nlon)
        gp_cesaro = ctx.inv_scalar(_scale_by_n(cesaro_prof)).reshape(nfield, nlat, nlon)
        gp_bandpass = ctx.inv_scalar(bp_spec).reshape(nfield, nlat, nlon)
        gp_gauss = ctx.inv_scalar(_scale_by_n(gauss_prof)).reshape(nfield, nlat, nlon)
        gp_lowpass = ctx.inv_scalar(_scale_by_n(lowpass_prof)).reshape(
            nfield, nlat, nlon
        )

        return {
            "grid": "F4",
            "ntrunc": ntrunc,
            "nfield": nfield,
            "cesaro_k": cesaro_k,
            "cesaro_tmin": cesaro_tmin,
            "cesaro_profile": cesaro_prof.tolist(),
            "bandpass_bounds": {"min_m": 1, "max_m": 2, "min_n": 1, "max_n": 3},
            "gaussian_cutoff": gauss_cutoff,
            "lowpass_cutoff": lowpass_cutoff,
            "input_spec": coeffs.tolist(),
            "input_gp": gp_in.tolist(),
            "ec_cesaro_gp": gp_cesaro.tolist(),
            "ec_bandpass_gp": gp_bandpass.tolist(),
            "ec_gaussian_gp": gp_gauss.tolist(),
            "ec_lowpass_gp": gp_lowpass.tolist(),
        }
    finally:
        ctx.close()


def _ezone_extend_1d(arr: np.ndarray, e_width: int, method: str) -> np.ndarray:
    n = arr.shape[-1]
    out = np.empty(arr.shape[:-1] + (n + e_width,), dtype=np.float64)
    out[..., :n] = arr
    if e_width == 0:
        return out
    f_l = arr[..., 0]
    f_r = arr[..., n - 1]
    slope_r = 1.5 * arr[..., n - 1] - 2.0 * arr[..., n - 2] + 0.5 * arr[..., n - 3]
    slope_l = -1.5 * arr[..., 0] + 2.0 * arr[..., 1] - 0.5 * arr[..., 2]
    span = float(e_width + 1)
    for k in range(e_width):
        t = (k + 1) / span
        om_t = 1.0 - t
        if method == "boyd":
            z = 2.0 * (2.0 * t - 1.0) / math.sqrt(4.0 * t * om_t)
            w = 0.5 * math.erfc(-z)
            b0, a1, b1 = w, (1.0 - w) * span * t, -w * span * om_t
        elif method == "boyd_tanh":
            z = 2.0 * (2.0 * t - 1.0) / math.sqrt(4.0 * t * om_t)
            w = 0.5 * (1.0 + math.tanh(z))
            b0, a1, b1 = w, (1.0 - w) * span * t, -w * span * om_t
        elif method == "spline":
            b0 = t * t * (3.0 - 2.0 * t)
            a1 = span * t * om_t * om_t
            b1 = -span * t * t * om_t
        elif method == "cosine":
            w = math.sin(0.5 * math.pi * t) ** 2
            b0, a1, b1 = w, (1.0 - w) * span * t, -w * span * om_t
        else:
            raise ValueError(f"unknown ezone method {method}")
        out[..., n + k] = f_r + b0 * (f_l - f_r) + a1 * slope_r + b1 * slope_l
    return out


def _lam_ellipse_modes(
    nx: int, ny: int, dx: float, dy: float, nmsmax: int, nsmax: int
) -> list[tuple[int, int, int, float, float, bool]]:
    exwn = 2.0 * math.pi / (nx * dx)
    eywn = 2.0 * math.pi / (ny * dy)
    nx_even = nx % 2 == 0
    ny_even = ny % 2 == 0
    modes: list[tuple[int, int, int, float, float, bool]] = []
    for m in range(nmsmax + 1):
        max_n = 0
        for n in range(nsmax + 1):
            if (m * nsmax) ** 2 + (n * nmsmax) ** 2 <= (nmsmax * nsmax) ** 2:
                max_n = n
        self_conj = (m == 0) or (nx_even and 2 * m == nx)
        kx = 0.0 if (nx_even and 2 * m == nx) else m * exwn
        n_pos = min(max_n, ny // 2)
        for nu in range(n_pos + 1):
            is_nyq_y = ny_even and 2 * nu == ny
            ky = 0.0 if is_nyq_y else nu * eywn
            is_real = self_conj and (nu == 0 or is_nyq_y)
            modes.append((m, nu, nu, kx, ky, is_real))
        if not self_conj:
            n_neg = min(max_n, (ny - 1) // 2)
            for yb in range(ny - n_neg, ny):
                ns = yb - ny
                modes.append((m, ns, yb, kx, ns * eywn, False))
    return modes


def _lam_unfold_and_ifft(
    spec: np.ndarray,
    modes: list[tuple[int, int, int, float, float, bool]],
    nx: int,
    ny: int,
) -> np.ndarray:
    nfld = spec.shape[0]
    fhat = np.zeros((nfld, ny, nx), dtype=np.complex128)
    for idx, (m, _ns, yb, _kx, _ky, _is_real) in enumerate(modes):
        c = spec[:, 2 * idx] + 1j * spec[:, 2 * idx + 1]
        fhat[:, yb, m] = c
        if not (m == 0 or (nx % 2 == 0 and 2 * m == nx)):
            fhat[:, (ny - yb) % ny, nx - m] = np.conj(c)
        elif yb != 0 and not (ny % 2 == 0 and 2 * yb == ny):
            fhat[:, ny - yb, m] = np.conj(c)
    return np.real(sfft.ifft2(fhat * (nx * ny), axes=(-2, -1)))


def _build_lam_case() -> dict[str, Any]:
    ny_ci, nx_ci, ey, ex = 5, 6, 3, 4
    rng = np.random.default_rng(2026)
    ci_input = rng.normal(285.0, 6.0, size=(1, ny_ci, nx_ci))
    ezone_outputs: dict[str, Any] = {}
    for method in ("boyd", "boyd_tanh", "spline", "cosine"):
        x_ext = _ezone_extend_1d(ci_input, ex, method)
        xy_ext = np.swapaxes(
            _ezone_extend_1d(np.swapaxes(x_ext, -2, -1), ey, method), -2, -1
        )
        ezone_outputs[method] = xy_ext.tolist()

    ny, nx = ny_ci + ey, nx_ci + ex
    dx, dy = 2500.0, 3000.0
    nmsmax, nsmax = 4, 3
    modes = _lam_ellipse_modes(nx, ny, dx, dy, nmsmax, nsmax)
    nspec2 = 2 * len(modes)

    u_gp = np.asarray(ezone_outputs["boyd"], dtype=np.float64)
    v_ci = rng.normal(-3.0, 4.0, size=(1, ny_ci, nx_ci))
    v_gp = np.swapaxes(
        _ezone_extend_1d(
            np.swapaxes(_ezone_extend_1d(v_ci, ex, "boyd"), -2, -1), ey, "boyd"
        ),
        -2,
        -1,
    )

    def _fit_scipy(gp: np.ndarray) -> np.ndarray:
        fhat = sfft.fft2(gp, axes=(-2, -1)) / (nx * ny)
        out = np.zeros((gp.shape[0], nspec2), dtype=np.float64)
        for idx, (m, _ns, yb, _kx, _ky, is_real) in enumerate(modes):
            c = fhat[:, yb, m]
            out[:, 2 * idx] = c.real
            out[:, 2 * idx + 1] = 0.0 if is_real else c.imag
        return out

    u_spec = _fit_scipy(u_gp)
    v_spec = _fit_scipy(v_gp)
    u_syn = _lam_unfold_and_ifft(u_spec, modes, nx, ny)

    du_dx_spec = np.zeros_like(u_spec)
    du_dy_spec = np.zeros_like(u_spec)
    vor_spec = np.zeros_like(u_spec)
    div_spec = np.zeros_like(u_spec)
    u_rec_spec = np.zeros_like(u_spec)
    v_rec_spec = np.zeros_like(v_spec)
    u_filt_spec = np.zeros_like(u_spec)

    cutoff = 0.6
    for idx, (m, ns, _yb, kx, ky, _is_real) in enumerate(modes):
        cu = u_spec[:, 2 * idx] + 1j * u_spec[:, 2 * idx + 1]
        cv = v_spec[:, 2 * idx] + 1j * v_spec[:, 2 * idx + 1]
        cdx = 1j * kx * cu
        cdy = 1j * ky * cu
        du_dx_spec[:, 2 * idx], du_dx_spec[:, 2 * idx + 1] = cdx.real, cdx.imag
        du_dy_spec[:, 2 * idx], du_dy_spec[:, 2 * idx + 1] = cdy.real, cdy.imag

        cvor = 1j * kx * cv - 1j * ky * cu
        cdiv = 1j * kx * cu + 1j * ky * cv
        vor_spec[:, 2 * idx], vor_spec[:, 2 * idx + 1] = cvor.real, cvor.imag
        div_spec[:, 2 * idx], div_spec[:, 2 * idx + 1] = cdiv.real, cdiv.imag

        k2 = kx * kx + ky * ky
        if k2 > 0.0:
            cu_rec = (-1j * kx * cdiv + 1j * ky * cvor) / k2
            cv_rec = (-1j * ky * cdiv - 1j * kx * cvor) / k2
            u_rec_spec[:, 2 * idx], u_rec_spec[:, 2 * idx + 1] = (
                cu_rec.real,
                cu_rec.imag,
            )
            v_rec_spec[:, 2 * idx], v_rec_spec[:, 2 * idx + 1] = (
                cv_rec.real,
                cv_rec.imag,
            )

        r = math.hypot(m / float(nmsmax), abs(ns) / float(nsmax))
        w_g = math.exp(-((r / cutoff) ** 2))
        cf = cu * w_g
        u_filt_spec[:, 2 * idx], u_filt_spec[:, 2 * idx + 1] = cf.real, cf.imag

    mean_u = u_spec[:, 0].copy()
    mean_v = v_spec[:, 0].copy()
    u_rec_spec[:, 0] = mean_u
    v_rec_spec[:, 0] = mean_v

    du_dx = _lam_unfold_and_ifft(du_dx_spec, modes, nx, ny)
    du_dy = _lam_unfold_and_ifft(du_dy_spec, modes, nx, ny)
    u_gauss_filtered = _lam_unfold_and_ifft(u_filt_spec, modes, nx, ny)

    # Parseval RMS from elliptic spectrum
    rms = np.sqrt(np.mean(u_syn * u_syn, axis=(-2, -1)))

    return {
        "ci_ny": ny_ci,
        "ci_nx": nx_ci,
        "ey": ey,
        "ex": ex,
        "ny": ny,
        "nx": nx,
        "dx": dx,
        "dy": dy,
        "nmsmax": nmsmax,
        "nsmax": nsmax,
        "nspec2": nspec2,
        "ci_input": ci_input.tolist(),
        "ezone": ezone_outputs,
        "u_gp": u_gp.tolist(),
        "v_gp": v_gp.tolist(),
        "ref_u_spec": u_spec.tolist(),
        "ref_v_spec": v_spec.tolist(),
        "ref_u_syn": u_syn.tolist(),
        "ref_du_dx": du_dx.tolist(),
        "ref_du_dy": du_dy.tolist(),
        "ref_du_dx_spec": du_dx_spec.tolist(),
        "ref_du_dy_spec": du_dy_spec.tolist(),
        "ref_vor_spec": vor_spec.tolist(),
        "ref_div_spec": div_spec.tolist(),
        "ref_mean_u": mean_u.tolist(),
        "ref_mean_v": mean_v.tolist(),
        "ref_u_rec_spec": u_rec_spec.tolist(),
        "ref_v_rec_spec": v_rec_spec.tolist(),
        "ref_u_gauss_filtered": u_gauss_filtered.tolist(),
        "ref_u_rms": rms.tolist(),
        "ref_u_mean": mean_u.tolist(),
    }


def _build_schmidt_case(lib: ctypes.CDLL) -> dict[str, Any]:
    nlat, nlon, ntrunc = 8, 16, 3
    rstret, lon_p_deg, lat_p_deg = 2.4, 2.0, 46.0
    nloen = np.full(nlat, nlon, dtype=np.int32)
    ctx = EctransContext(lib, nloen, ntrunc)
    try:
        mu_s2n, _ = np.polynomial.legendre.leggauss(nlat)
        mu_p = np.broadcast_to(mu_s2n[::-1][:, None], (nlat, nlon))
        lam_p = np.broadcast_to(
            (np.arange(nlon, dtype=np.float64) * (2.0 * math.pi / nlon))[None, :],
            (nlat, nlon),
        )
        c = rstret
        c2 = c * c
        one_p, one_m = 1.0 + mu_p, 1.0 - mu_p
        map_factor = 0.5 * (c * one_p + one_m / c)
        denom = c2 * one_p + one_m
        mu_tilt = (c2 * one_p - one_m) / denom
        cos_tilt = 2.0 * c * np.sqrt(one_p * one_m) / denom

        sin_p = math.sin(math.radians(lat_p_deg))
        cos_p = math.cos(math.radians(lat_p_deg))
        lon_p = math.radians(lon_p_deg)
        sin_l, cos_l = math.sin(lon_p), math.cos(lon_p)
        rot = np.array(
            [
                [sin_p * cos_l, sin_p * sin_l, -cos_p],
                [-sin_l, cos_l, 0.0],
                [cos_p * cos_l, cos_p * sin_l, sin_p],
            ]
        )
        cl, sl = np.cos(lam_p), np.sin(lam_p)
        vt = np.stack([cos_tilt * cl, cos_tilt * sl, mu_tilt], axis=0)
        vg = np.einsum("ji,jkl->ikl", rot, vt)
        lat_geo = np.degrees(np.arctan2(vg[2], np.hypot(vg[0], vg[1])))
        lon_geo = np.degrees(np.arctan2(vg[1], vg[0])) % 360.0

        e_lon_t = np.einsum(
            "ji,jkl->ikl", rot, np.stack([-sl, cl, np.zeros_like(cl)], axis=0)
        )
        lon_g_r, lat_g_r = np.radians(lon_geo), np.radians(lat_geo)
        e_lon_g = np.stack(
            [-np.sin(lon_g_r), np.cos(lon_g_r), np.zeros_like(lon_g_r)], axis=0
        )
        e_lat_g = np.stack(
            [
                -np.sin(lat_g_r) * np.cos(lon_g_r),
                -np.sin(lat_g_r) * np.sin(lon_g_r),
                np.cos(lat_g_r),
            ],
            axis=0,
        )
        cos_alpha = np.sum(e_lon_t * e_lon_g, axis=0)
        sin_alpha = np.sum(e_lon_t * e_lat_g, axis=0)

        # Computational-sphere fit/synthesis via ecTrans + exact M^p scaling
        rng = np.random.default_rng(88)
        gp_input = rng.normal(280.0, 5.0, size=(1, nlat, nlon))
        ec_fit_p0 = ctx.dir_scalar(gp_input.reshape(1, -1))
        ec_fit_p1 = ctx.dir_scalar((gp_input / map_factor[None, :, :]).reshape(1, -1))
        ec_syn_p1 = (
            ctx.inv_scalar(ec_fit_p1).reshape(1, nlat, nlon) * map_factor[None, :, :]
        )

        # Smooth deg <= 3 geographic spherical harmonic test for schmidt_spectral_regrid
        def _analytic_sh(lon_d: np.ndarray, lat_d: np.ndarray) -> np.ndarray:
            lo, la = np.deg2rad(lon_d), np.deg2rad(lat_d)
            mu = np.sin(la)
            cla = np.cos(la)
            return (
                285.0
                + 4.5 * mu
                + 3.0 * cla * np.cos(lo - 0.4)
                + 2.2 * cla * mu * np.sin(lo + 0.7)
                + 1.5 * (cla**2 * mu) * np.cos(2.0 * lo - 0.3)
            )

        lon_std = np.broadcast_to(
            (np.arange(nlon, dtype=np.float64) * (360.0 / nlon))[None, :], (nlat, nlon)
        )
        lat_std = np.broadcast_to(
            np.degrees(np.arcsin(mu_s2n[::-1]))[:, None], (nlat, nlon)
        )
        f_std = _analytic_sh(lon_std, lat_std)
        f_tilt = _analytic_sh(lon_geo, lat_geo)

        return {
            "grid": "F4",
            "ntrunc": ntrunc,
            "rstret": rstret,
            "lon_p": lon_p_deg,
            "lat_p": lat_p_deg,
            "ref_lon_geo": lon_geo.tolist(),
            "ref_lat_geo": lat_geo.tolist(),
            "ref_map_factor": map_factor.tolist(),
            "ref_cos_alpha": cos_alpha.tolist(),
            "ref_sin_alpha": sin_alpha.tolist(),
            "gp_input": gp_input.tolist(),
            "ec_schmidt_fit_p0": ec_fit_p0.tolist(),
            "ec_schmidt_fit_p1": ec_fit_p1.tolist(),
            "ec_schmidt_syn_p1": ec_syn_p1.tolist(),
            "regrid_std_gp": f_std[None, :, :].tolist(),
            "regrid_tilted_exact": f_tilt[None, :, :].tolist(),
        }
    finally:
        ctx.close()


def _gorski_healpix_ring_latlon(nside: int) -> tuple[np.ndarray, np.ndarray]:
    npix = 12 * nside * nside
    ncap = 2 * nside * (nside - 1)
    lats = np.empty(npix, dtype=np.float64)
    lons = np.empty(npix, dtype=np.float64)
    for p in range(npix):
        if p < ncap:
            ph = 0.5 * (p + 1)
            iring = int(math.floor(math.sqrt(ph - math.sqrt(math.floor(ph))))) + 1
            iphi = (p + 1) - 2 * iring * (iring - 1)
            z = 1.0 - (iring * iring) / (3.0 * nside * nside)
            phi = (iphi - 0.5) * (math.pi / (2.0 * iring))
        elif p < npix - ncap:
            ip = p - ncap
            iring = ip // (4 * nside) + nside
            iphi = (ip % (4 * nside)) + 1
            fodd = 0.5 * (1 + ((iring + nside) % 2))
            z = (2 * nside - iring) * (2.0 / (3.0 * nside))
            phi = (iphi - fodd) * (math.pi / (2.0 * nside))
        else:
            ip = npix - p
            ph = 0.5 * ip
            iring = int(math.floor(math.sqrt(ph - math.sqrt(math.floor(ph))))) + 1
            iphi = 4 * iring + 1 - (ip - 2 * iring * (iring - 1))
            z = -1.0 + (iring * iring) / (3.0 * nside * nside)
            phi = (iphi - 0.5) * (math.pi / (2.0 * iring))
        lats[p] = math.degrees(math.asin(z))
        lons[p] = math.degrees(phi) % 360.0
    return lats, lons


def _gorski_nest2ring(nside: int, ipnest: int) -> int:
    jrll = (2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4)
    jpll = (1, 3, 5, 7, 0, 2, 4, 6, 1, 3, 5, 7)
    npface = nside * nside
    ncap = 2 * nside * (nside - 1)
    npix = 12 * npface
    face = ipnest // npface
    ipf = ipnest % npface
    ix, iy, bit, v = 0, 0, 0, ipf
    while v:
        ix |= (v & 1) << bit
        v >>= 1
        iy |= (v & 1) << bit
        v >>= 1
        bit += 1
    jrt, jpt = ix + iy, ix - iy
    jr = jrll[face] * nside - jrt - 1
    if jr < nside:
        nr = jr
        n_before = 2 * nr * (nr - 1)
        kshift = 0
    elif jr > 3 * nside:
        nr = 4 * nside - jr
        n_before = npix - 2 * (nr + 1) * nr
        kshift = 0
    else:
        nr = nside
        n_before = ncap + (jr - nside) * 4 * nside
        kshift = (jr - nside) & 1
    jp = (jpll[face] * nr + jpt + 1 + kshift) // 2
    if jp > 4 * nside:
        jp -= 4 * nside
    if jp < 1:
        jp += 4 * nside
    return n_before + jp - 1


def _build_healpix_case() -> dict[str, Any]:
    nside, ntrunc, nfield = 4, 4, 1
    npix = 12 * nside * nside
    nspec2 = (ntrunc + 1) * (ntrunc + 2)
    coeffs = np.zeros((nfield, nspec2), dtype=np.float64)
    for f in range(nfield):
        pos = 0
        for m in range(ntrunc + 1):
            for n in range(m, ntrunc + 1):
                phase = 0.43 * (f + 1) + 0.37 * m + 0.61 * n
                coeffs[f, pos] = 0.4 * math.cos(phase) / (n + 1.0)
                if m > 0:
                    coeffs[f, pos + 1] = 0.3 * math.sin(0.8 * phase) / (n + 1.0)
                pos += 2

    lats_deg, lons_deg = _gorski_healpix_ring_latlon(nside)
    mu = np.sin(np.deg2rad(lats_deg))
    lon_r = np.deg2rad(lons_deg)

    ring_gp = np.zeros((nfield, npix), dtype=np.float64)
    pos = 0
    for m in range(ntrunc + 1):
        fm_r = np.zeros((nfield, npix), dtype=np.float64)
        fm_i = np.zeros((nfield, npix), dtype=np.float64)
        for n in range(m, ntrunc + 1):
            norm = math.sqrt(
                (2 * n + 1) * math.factorial(n - m) / math.factorial(n + m)
            )
            pnm = ((-1) ** m) * norm * sspec.lpmv(m, n, mu)
            fm_r += coeffs[:, pos : pos + 1] * pnm[None, :]
            fm_i += coeffs[:, pos + 1 : pos + 2] * pnm[None, :]
            pos += 2
        if m == 0:
            ring_gp += fm_r
        else:
            ring_gp += 2.0 * (
                fm_r * np.cos(m * lon_r)[None, :] - fm_i * np.sin(m * lon_r)[None, :]
            )

    ring_idx = np.array(
        [_gorski_nest2ring(nside, i) for i in range(npix)], dtype=np.int64
    )
    nest_gp = ring_gp[:, ring_idx]

    return {
        "nside": nside,
        "ring_grid": f"H{nside}",
        "nested_grid": f"HN{nside}",
        "ntrunc": ntrunc,
        "nfield": nfield,
        "npix": npix,
        "coeffs": coeffs.tolist(),
        "ref_lats_deg": lats_deg.tolist(),
        "ref_lons_deg": lons_deg.tolist(),
        "ref_ring_gp": ring_gp.tolist(),
        "ref_nested_gp": nest_gp.tolist(),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--contrib-root", type=pathlib.Path, default=DEFAULT_CONTRIB_ROOT
    )
    parser.add_argument("--out", type=pathlib.Path, default=DEFAULT_OUT_PATH)
    parser.add_argument("--fc", default="gfortran")
    parser.add_argument("--cc", default="gcc")
    parser.add_argument("--cxx", default="g++")
    parser.add_argument("--lapack-libs", default="-llapack,-lopenblas")
    args = parser.parse_args()

    lapack_libs = [tok.strip() for tok in args.lapack_libs.split(",") if tok.strip()]
    tmp_dir = pathlib.Path(tempfile.mkdtemp(prefix="ectrans_golden_"))
    try:
        so_path, ectrans_ver, fiat_ver = _compile_ectrans_shared(
            args.contrib_root.resolve(),
            tmp_dir / "build",
            fc=args.fc,
            cc=args.cc,
            cxx=args.cxx,
            lapack_libs=lapack_libs,
        )
        lib = _bind_ectrans(so_path)
        try:
            f4_nloen = np.full(8, 16, dtype=np.int32)
            o4_nloen = _octahedral_pl(4)
            windspharm_case, skyborn_ver = _build_windspharm_case(lib)

            payload: dict[str, Any] = {
                "provenance": {
                    "schema_version": GOLDEN_SCHEMA_VERSION,
                    "upstream_repo": (
                        f"{ECTRANS_UPSTREAM_REPO} (ecTrans {ectrans_ver} + fiat {fiat_ver}; "
                        f"skyborn.windspharm {skyborn_ver}; scipy.fft & scipy.special)"
                    ),
                    "upstream_version": f"ecTrans-{ectrans_ver}",
                    "upstream_commit_sha": UPSTREAM_COMMIT_SHA,
                    "routine_or_api": (
                        "SETUP_TRANS, DIR_TRANS, INV_TRANS, SPECNORM, TRANS_INQ (ecTrans transi); "
                        "skyborn.windspharm.standard.VectorWind; scipy.fft.fft2/ifft2; "
                        "scipy.special.lpmv; Boyd/Hermite/Davies E-zone; Schmidt conformal mapping"
                    ),
                    "compiler_or_env": f"{_compiler_summary(args.fc)}; skyborn-{skyborn_ver}",
                    "generated_by": "tools/golden_drivers/gen_ectrans_spectral.py",
                },
                "cases": {
                    "global_gaussian": {
                        "f4_t3_batched": _build_global_gaussian_case(
                            lib,
                            grid_name="F4",
                            nloen=f4_nloen,
                            ntrunc=3,
                            nfield=2,
                            seed=101,
                            shape_tail=[8, 16],
                        ),
                        "o4_t3_reduced": _build_global_gaussian_case(
                            lib,
                            grid_name="O4",
                            nloen=o4_nloen,
                            ntrunc=3,
                            nfield=1,
                            seed=202,
                            shape_tail=[int(o4_nloen.sum())],
                            include_vordiv_gp=False,
                        ),
                        "f4_t5_superlinear": _build_global_gaussian_case(
                            lib,
                            grid_name="F4",
                            nloen=f4_nloen,
                            ntrunc=5,
                            nfield=1,
                            seed=303,
                            shape_tail=[8, 16],
                            include_vordiv_gp=False,
                        ),
                    },
                    "windspharm_helmholtz": windspharm_case,
                    "spectral_filters": _build_spectral_filters_case(lib),
                    "lam_biperiodic": _build_lam_case(),
                    "schmidt_stretched": _build_schmidt_case(lib),
                    "healpix_sh": _build_healpix_case(),
                },
            }
            write_golden_fixture(args.out, payload, repo_root=REPO_ROOT, indent=None)
        finally:
            lib.trans_finalize()
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
