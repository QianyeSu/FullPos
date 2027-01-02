#!/usr/bin/env python3
"""Kernel registry, synthetic/GRIB input builders, and OpenIFS Fortran shims."""

from __future__ import annotations

import ctypes
import importlib.util
import inspect
import pathlib
import shutil
import subprocess
import sys
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

sys.dont_write_bytecode = True

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
GOLDEN_DRIVERS_DIR = REPO_ROOT / "tools" / "golden_drivers"

DEFAULT_F320_SHAPE: tuple[int, int, int] = (137, 640, 1280)
SMOKE_SHAPE: tuple[int, int, int] = (12, 32, 64)
DEFAULT_FORTRAN_NPROMA: int = 64

KERNEL_GROUPS: tuple[str, ...] = (
    "vertical",
    "horizontal",
    "spectral",
    "ocean",
    "physics",
)

PHYSICS_SUBMODULES: tuple[str, ...] = (
    "moist_thermo",
    "surface_layer",
    "pbl",
    "clouds_fog",
    "aerosol",
    "convection",
    "gravity_wave",
    "eddy_diffusivity",
    "radiation_microphysics",
    "surface_blending",
    "supersat",
    "land_surface",
    "aerosol_deposition",
    "cloud_optics",
    "mcica",
    "meteofrance_diag",
    "turbulence_edr",
)


@dataclass(frozen=True)
class KernelSpec:
    """Metadata for a single registered benchmark kernel."""

    name: str
    group: str
    physics_submodule: str | None = None
    fortran_shim: str | None = None


KERNEL_REGISTRY: tuple[KernelSpec, ...] = (
    # Vertical (11)
    KernelSpec("gpcty", "vertical", fortran_shim="gpcty"),
    KernelSpec("vertical_velocity_omega", "vertical"),
    KernelSpec("vertical_velocity_sigma_dot", "vertical"),
    KernelSpec("column_cumsum", "vertical"),
    KernelSpec("mass_streamfunction", "vertical"),
    KernelSpec("vertical_interp_pressure", "vertical"),
    KernelSpec("vertical_conservative_remap", "vertical"),
    KernelSpec("vertical_integral", "vertical"),
    KernelSpec("vfe_verderfe", "vertical"),
    KernelSpec("hybrid_pgf", "vertical"),
    KernelSpec("weather_diag", "vertical"),
    # Horizontal (7)
    KernelSpec("regrid_bilinear", "horizontal"),
    KernelSpec("conservative_interp", "horizontal"),
    KernelSpec("caas_filter", "horizontal"),
    KernelSpec("nabla_gradient", "horizontal"),
    KernelSpec("sim_refl", "horizontal", fortran_shim="sim_refl"),
    KernelSpec("surface_achmt", "horizontal"),
    KernelSpec("sl3d_interp", "horizontal"),
    # Spectral (3)
    KernelSpec("spectral_synthesis", "spectral"),
    KernelSpec("helmholtz_decomp", "spectral"),
    KernelSpec("gpmasscor", "spectral"),
    # Ocean (2)
    KernelSpec("ocean_vertical", "ocean"),
    KernelSpec("ocean_cgrid", "ocean"),
    # Physics — all 17 fullpos.physics submodules (21)
    KernelSpec("satur", "physics", "moist_thermo"),
    KernelSpec("screen_level", "physics", "surface_layer"),
    KernelSpec("pbl_height", "physics", "pbl"),
    KernelSpec("visibility", "physics", "clouds_fog"),
    KernelSpec("cloud_cover", "physics", "clouds_fog"),
    KernelSpec("aerosol_optics_550nm", "physics", "aerosol"),
    KernelSpec("cape_cin", "physics", "convection"),
    KernelSpec("lightning", "physics", "convection"),
    KernelSpec("sso_drag", "physics", "gravity_wave"),
    KernelSpec("eddy_diffusivity", "physics", "eddy_diffusivity"),
    KernelSpec("cos_sza", "physics", "radiation_microphysics"),
    KernelSpec("blending_wind", "physics", "surface_blending"),
    KernelSpec("cloud_satadj", "physics", "supersat"),
    KernelSpec("surface_energy_balance", "physics", "land_surface"),
    KernelSpec("eqsam4clim", "physics", "aerosol_deposition"),
    KernelSpec("aerosol_dry_dep", "physics", "aerosol_deposition"),
    KernelSpec(
        "ac_cloud_model", "physics", "cloud_optics", fortran_shim="ac_cloud_model"
    ),
    KernelSpec("mcica_clouds", "physics", "mcica"),
    KernelSpec("hydrometeor_visibility", "physics", "meteofrance_diag"),
    KernelSpec("dprecips_xfu", "physics", "meteofrance_diag"),
    KernelSpec(
        "upper_level_edr", "physics", "turbulence_edr", fortran_shim="diag_turb"
    ),
)

KERNEL_BY_NAME: dict[str, KernelSpec] = {spec.name: spec for spec in KERNEL_REGISTRY}
ALL_KERNELS: tuple[str, ...] = tuple(spec.name for spec in KERNEL_REGISTRY)
KERNEL_ALIASES: dict[str, str] = {
    "vertical_velocity": "vertical_velocity_omega",
}


@dataclass(frozen=True)
class CompiledFortranLib:
    """Loaded OpenIFS Fortran C-ABI shared library and optional OpenMP driver."""

    shim_name: str
    lib: ctypes.CDLL
    omp_driver: ctypes.CDLL | None = None


_OMP_DRIVER_C = r"""
#include <stddef.h>
#include <stdint.h>
#ifdef _OPENMP
#include <omp.h>
#endif

typedef void (*gpprs0d_fn)(
    int klon, int klev, int lduconv, int ldsrec, int ldsredbc,
    const double* pt, const double* pr, const double* presf, const double* pq,
    const double* pqclc, const double* pqclr, const double* pqcli,
    const double* pqcls, const double* pqclg,
    double* psimrfc, double* psimrfcdb);

typedef void (*gppsimrx_fn)(
    int klon, int klev, double phsimr,
    const double* psimr, const double* pgeo, const double* porog, double* psimrx);

typedef void (*gpcty_fn)(
    int kproma, int kflev, int ndlnpr, int ldrubc, int has_dphycty,
    const double* vah, const double* vbh, const double* ps,
    const double* pspl, const double* pspm, const double* pevt,
    const double* pu, const double* pv, const double* pd, const double* pdphycty,
    double* presh, double* presf, double* pxyb, double* pcty);

typedef void (*diag_turb_fn)(
    int klon, int klev, int legwwms, int klaunch, int njkt1, int njkt5, int njkt8,
    const int* ktype, const double* paph, const double* pu, const double* pv,
    const double* ptend_udif, const double* ptend_vdif, const double* ptend_t,
    const double* pdisscu, const double* ptenogw_u, const double* ptenogw_v,
    double* pedrp1, double* pedrp2);

void bench_omp_sim_refl(
    void* gpprs0d_sym, void* gppsimrx_sym,
    int nblocks, int nproma, int nlev, double phsimr, int nthreads,
    const double* pt, const double* pr, const double* presf, const double* pq,
    const double* pqclc, const double* pqclr, const double* pqcli,
    const double* pqcls, const double* pqclg,
    const double* pgeo, const double* porog,
    double* psimr, double* psredb, double* psimrx) {
    gpprs0d_fn f_prs0d = (gpprs0d_fn)gpprs0d_sym;
    gppsimrx_fn f_simrx = (gppsimrx_fn)gppsimrx_sym;
    size_t stride3d = (size_t)nlev * (size_t)nproma;
    size_t stride2d = (size_t)nproma;
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) num_threads(nthreads)
#endif
    for (int b = 0; b < nblocks; b++) {
        size_t o3 = (size_t)b * stride3d;
        size_t o2 = (size_t)b * stride2d;
        f_prs0d(
            nproma, nlev, 1, 1, 1,
            pt + o3, pr + o3, presf + o3, pq + o3,
            pqclc + o3, pqclr + o3, pqcli + o3, pqcls + o3, pqclg + o3,
            psimr + o3, psredb + o3);
        f_simrx(
            nproma, nlev, phsimr,
            psimr + o3, pgeo + o3, porog + o2, psimrx + o2);
    }
}

void bench_omp_gpcty(
    void* gpcty_sym,
    int nblocks, int nproma, int kflev, int nthreads,
    const double* vah, const double* vbh,
    const double* ps, const double* pspl, const double* pspm, const double* pevt,
    const double* pu, const double* pv, const double* pd, const double* pdphycty,
    double* presh, double* presf, double* pxyb, double* pcty) {
    gpcty_fn f_gpcty = (gpcty_fn)gpcty_sym;
    size_t s2 = (size_t)nproma;
    size_t sf = (size_t)kflev * (size_t)nproma;
    size_t sh = (size_t)(kflev + 1) * (size_t)nproma;
    size_t sxyb = (size_t)7 * (size_t)kflev * (size_t)nproma;
    size_t scty = (size_t)5 * (size_t)(kflev + 1) * (size_t)nproma;
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) num_threads(nthreads)
#endif
    for (int b = 0; b < nblocks; b++) {
        size_t ob = (size_t)b;
        f_gpcty(
            nproma, kflev, 0, 0, 0,
            vah, vbh,
            ps + ob * s2, pspl + ob * s2, pspm + ob * s2, pevt + ob * s2,
            pu + ob * sf, pv + ob * sf, pd + ob * sf, pdphycty + ob * sf,
            presh + ob * sh, presf + ob * sf, pxyb + ob * sxyb, pcty + ob * scty);
    }
}

void bench_omp_diag_turb(
    void* diag_turb_sym,
    int nblocks, int nproma, int klev, int klaunch, int njkt1, int njkt5, int njkt8,
    int nthreads,
    const int* ktype, const double* paph, const double* pu, const double* pv,
    const double* ptend_udif, const double* ptend_vdif, const double* ptend_t,
    const double* pdisscu, const double* ptenogw_u, const double* ptenogw_v,
    double* pedrp1, double* pedrp2) {
    diag_turb_fn f_turb = (diag_turb_fn)diag_turb_sym;
    size_t s2 = (size_t)nproma;
    size_t sf = (size_t)klev * (size_t)nproma;
    size_t sh = (size_t)(klev + 1) * (size_t)nproma;
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) num_threads(nthreads)
#endif
    for (int b = 0; b < nblocks; b++) {
        size_t ob = (size_t)b;
        f_turb(
            nproma, klev, 0, klaunch, njkt1, njkt5, njkt8,
            ktype + ob * s2, paph + ob * sh, pu + ob * sf, pv + ob * sf,
            ptend_udif + ob * sf, ptend_vdif + ob * sf, ptend_t + ob * sf,
            pdisscu + ob * sf, ptenogw_u + ob * sf, ptenogw_v + ob * sf,
            pedrp1 + ob * sf, pedrp2 + ob * sf);
    }
}
"""


def call_with_threads(
    fn: Callable[..., Any],
    *args: Any,
    num_threads: int | None = None,
    **kwargs: Any,
) -> Any:
    """Invoke a FullPos kernel passing num_threads if accepted or via scoped_threads."""
    import fullpos as fp

    if num_threads is None:
        return fn(*args, **kwargs)
    params = inspect.signature(fn).parameters
    if "num_threads" in params:
        return fn(*args, num_threads=num_threads, **kwargs)
    with fp.scoped_threads(num_threads):
        return fn(*args, **kwargs)


def build_synthetic_inputs(
    nlev: int,
    nlat: int,
    nlon: int,
    dtype_str: str,
    *,
    grid_override: Any = None,
) -> dict[str, Any]:
    """Build deterministic atmospheric & oceanic inputs for all benchmark kernels."""
    import numpy as np

    from fullpos.grids import parse_grid, regular_latlon_grid

    dt = np.float32 if dtype_str == "float32" else np.float64
    rng = np.random.default_rng(42)

    if grid_override is not None:
        grid = grid_override
    else:
        n_gauss = max(2, nlat // 2)
        if nlat == 2 * n_gauss and nlon == 4 * n_gauss:
            grid = parse_grid(f"F{n_gauss}")
        else:
            grid = regular_latlon_grid(lat_step=180.0 / nlat, lon_step=360.0 / nlon)

    lat_deg = np.linspace(-89.0, 89.0, nlat, dtype=np.float64)[:, None]
    lon_deg = np.linspace(0.0, 360.0, nlon, endpoint=False, dtype=np.float64)[None, :]
    lat_r = np.deg2rad(lat_deg)
    lon_r = np.deg2rad(lon_deg)

    eta = np.linspace(0.0, 1.0, nlev + 1, dtype=np.float64)
    ak = (10000.0 * eta * (1.0 - eta) ** 1.5).astype(np.float64)
    ak[0] = 0.0
    ak[-1] = 0.0
    bk = (eta**2).astype(np.float64)
    bk[0] = 0.0
    bk[-1] = 1.0

    lat_rad_2d = np.ascontiguousarray(np.broadcast_to(lat_r, (nlat, nlon)), dtype=dt)
    lon_rad_2d = np.ascontiguousarray(np.broadcast_to(lon_r, (nlat, nlon)), dtype=dt)

    sp = np.ascontiguousarray(
        np.broadcast_to(
            101325.0 - 1500.0 * np.cos(2.0 * lat_r) + 200.0 * np.sin(lon_r),
            (nlat, nlon),
        ),
        dtype=dt,
    )
    lnsp = np.ascontiguousarray(np.log(sp.astype(np.float64)), dtype=dt)
    orog = np.ascontiguousarray(
        np.broadcast_to(
            1500.0 * (np.cos(lat_r) ** 2) * np.cos(2.0 * lon_r), (nlat, nlon)
        ),
        dtype=dt,
    )
    prel = np.ascontiguousarray(
        np.broadcast_to(-1.0e-5 * np.sin(lon_r) * np.cos(lat_r), (nlat, nlon)),
        dtype=dt,
    )
    prem = np.ascontiguousarray(
        np.broadcast_to(1.0e-5 * np.sin(2.0 * lat_r), (nlat, nlon)), dtype=dt
    )

    sigma_full = 0.5 * (eta[:-1] + eta[1:])
    pres_full = np.ascontiguousarray(
        (ak[:-1] + ak[1:]) * 0.5
        + ((bk[:-1] + bk[1:]) * 0.5)[None, None, :] * sp.astype(np.float64)[..., None],
        dtype=dt,
    )
    pres_half = np.ascontiguousarray(
        ak[None, None, :] + bk[None, None, :] * sp.astype(np.float64)[..., None],
        dtype=dt,
    )
    pdelp = np.ascontiguousarray(
        np.maximum(np.diff(pres_half, axis=-1), dt(1.0)), dtype=dt
    )

    temp = np.ascontiguousarray(
        np.broadcast_to(
            210.0 + 80.0 * sigma_full[None, None, :] + 10.0 * np.cos(lat_r)[..., None],
            (nlat, nlon, nlev),
        ),
        dtype=dt,
    )
    u: np.ndarray[Any, Any] = np.ascontiguousarray(
        np.broadcast_to(
            15.0 * np.sin(2.0 * lat_r)[..., None] * (0.2 + sigma_full[None, None, :]),
            (nlat, nlon, nlev),
        ),
        dtype=dt,
    )
    v: np.ndarray[Any, Any] = np.ascontiguousarray(
        np.broadcast_to(
            5.0
            * np.cos(lat_r)[..., None]
            * np.sin(lon_r)[..., None]
            * sigma_full[None, None, :],
            (nlat, nlon, nlev),
        ),
        dtype=dt,
    )
    div = np.ascontiguousarray(
        np.broadcast_to(
            1.0e-6 * np.sin(2.0 * lat_r)[..., None] * np.cos(lon_r)[..., None],
            (nlat, nlon, nlev),
        ),
        dtype=dt,
    )
    q: np.ndarray[Any, Any] = np.ascontiguousarray(
        np.broadcast_to(
            0.015 * (sigma_full[None, None, :] ** 2) * (np.cos(lat_r)[..., None] ** 2),
            (nlat, nlon, nlev),
        ).clip(1e-6, 0.03),
        dtype=dt,
    )

    ql = np.ascontiguousarray(
        np.broadcast_to(
            1e-4 * np.exp(-((sigma_full - 0.7) ** 2) / 0.04), (nlat, nlon, nlev)
        ),
        dtype=dt,
    )
    qi = np.ascontiguousarray(
        np.broadcast_to(
            5e-5 * np.exp(-((sigma_full - 0.35) ** 2) / 0.04), (nlat, nlon, nlev)
        ),
        dtype=dt,
    )
    qr = np.ascontiguousarray(
        np.broadcast_to(
            2e-5 * np.exp(-((sigma_full - 0.8) ** 2) / 0.05), (nlat, nlon, nlev)
        ),
        dtype=dt,
    )
    qs = np.ascontiguousarray(
        np.broadcast_to(
            3e-5 * np.exp(-((sigma_full - 0.45) ** 2) / 0.05), (nlat, nlon, nlev)
        ),
        dtype=dt,
    )
    qg = np.ascontiguousarray(
        np.broadcast_to(
            1e-5 * np.exp(-((sigma_full - 0.6) ** 2) / 0.05), (nlat, nlon, nlev)
        ),
        dtype=dt,
    )
    pneb = np.ascontiguousarray(
        np.broadcast_to(
            0.4 * np.exp(-((sigma_full - 0.6) ** 2) / 0.08), (nlat, nlon, nlev)
        ).clip(0.0, 1.0),
        dtype=dt,
    )
    pr = np.ascontiguousarray(dt(287.0) * (dt(1.0) + dt(0.608) * q), dtype=dt)
    geopot = np.ascontiguousarray(
        287.0
        * 250.0
        * np.log(101325.0 / np.maximum(pres_full.astype(np.float64), 1.0)),
        dtype=dt,
    )
    geopot_half = np.ascontiguousarray(
        287.0
        * 250.0
        * np.log(101325.0 / np.maximum(pres_half.astype(np.float64), 1.0)),
        dtype=dt,
    )

    tud = np.ascontiguousarray(dt(-1.0e-4) * u, dtype=dt)
    tvd = np.ascontiguousarray(dt(-1.0e-4) * v, dtype=dt)
    ugw = np.ascontiguousarray(dt(-5.0e-5) * u, dtype=dt)
    vgw = np.ascontiguousarray(dt(-5.0e-5) * v, dtype=dt)
    dcu = np.full((nlat, nlon, nlev), dt(1.0e-4), dtype=dt)

    scalar_2d = np.ascontiguousarray(
        280.0
        + 20.0 * np.cos(lat_r)
        + 5.0 * np.sin(lon_r)
        + 0.5 * rng.standard_normal((nlat, nlon)),
        dtype=dt,
    )

    return {
        "grid": grid,
        "nlev": nlev,
        "nlat": nlat,
        "nlon": nlon,
        "dtype": dt,
        "lat_rad_2d": lat_rad_2d,
        "lon_rad_2d": lon_rad_2d,
        "ak": ak,
        "bk": bk,
        "sp": sp,
        "lnsp": lnsp,
        "orog": orog,
        "prel": prel,
        "prem": prem,
        "pres_full": pres_full,
        "pres_half": pres_half,
        "pdelp": pdelp,
        "temp": temp,
        "u": u,
        "v": v,
        "div": div,
        "q": q,
        "ql": ql,
        "qi": qi,
        "qr": qr,
        "qs": qs,
        "qg": qg,
        "pneb": pneb,
        "pr": pr,
        "geopot": geopot,
        "geopot_half": geopot_half,
        "tud": tud,
        "tvd": tvd,
        "ugw": ugw,
        "vgw": vgw,
        "dcu": dcu,
        "scalar_2d": scalar_2d,
        "temp_sfc": np.ascontiguousarray(temp[..., -1], dtype=dt),
        "q_sfc": np.ascontiguousarray(q[..., -1], dtype=dt),
        "u_sfc": np.ascontiguousarray(u[..., -1], dtype=dt),
        "v_sfc": np.ascontiguousarray(v[..., -1], dtype=dt),
        "geopot_sfc": np.ascontiguousarray(geopot[..., -1], dtype=dt),
    }


def load_grib_inputs(grib_path: pathlib.Path, dtype_str: str) -> dict[str, Any]:
    """Load GRIB2 fields read-only via gribx.GribIndex.from_bytes() with zero .idx sidecars."""
    import gribx
    import numpy as np

    from fullpos.grids import GaussianGrid, parse_grid

    raw = grib_path.read_bytes()
    idx = gribx.GribIndex.from_bytes(raw)
    if len(idx) == 0:
        raise ValueError(f"GRIB file contains no messages: {grib_path}")

    grid_spec = idx.grid_spec(0)
    grid: Any = None
    if isinstance(grid_spec, dict):
        if grid_spec.get("grid_type") == "regular_gg" and "N" in grid_spec:
            grid = parse_grid(f"F{int(grid_spec['N'])}")
        elif grid_spec.get("grid_type") == "reduced_gg" and "pl" in grid_spec:
            pl_tuple = tuple(int(v) for v in grid_spec["pl"])
            n_val = int(grid_spec.get("N", len(pl_tuple) // 2))
            grid = GaussianGrid(
                name=str(grid_spec.get("grid_name", f"O{n_val}")),
                n=n_val,
                kind="reduced_gg",
                nlat=len(pl_tuple),
                work_nlon=max(pl_tuple),
                pl=pl_tuple,
            )
        nlat = int(grid_spec.get("nj", 32))
        nlon = int(grid_spec.get("ni", 64))
    else:
        nlat, nlon = 32, 64

    decode_fn = getattr(idx, "values", None) or getattr(idx, "decode", None)
    first_vals = np.asarray(decode_fn(0)) if callable(decode_fn) else None
    if first_vals is not None and first_vals.ndim == 2:
        nlat, nlon = first_vals.shape

    inputs = build_synthetic_inputs(
        SMOKE_SHAPE[0], nlat, nlon, dtype_str, grid_override=grid
    )
    if first_vals is not None and first_vals.shape == (nlat, nlon):
        inputs["scalar_2d"] = first_vals.astype(inputs["dtype"])
    return inputs


def prepare_kernel_inputs(kernel: str, inputs: dict[str, Any]) -> dict[str, Any]:
    """Pre-compute per-kernel derived arrays and zero-copy DataArrays outside the timer."""
    import numpy as np
    import xarray as xr

    import fullpos as fp
    from fullpos.grids import regular_latlon_grid

    eff = KERNEL_ALIASES.get(kernel, kernel)
    nlev, nlat, nlon, dt = (
        inputs["nlev"],
        inputs["nlat"],
        inputs["nlon"],
        inputs["dtype"],
    )
    extras: dict[str, Any] = {}

    if eff == "gpcty":
        extras["primary_da"] = xr.DataArray(inputs["u"], dims=("lat", "lon", "hybrid"))
    elif eff == "mass_streamfunction":
        extras["v_lev_first"] = np.ascontiguousarray(np.moveaxis(inputs["v"], -1, 0))
        extras["target_p"] = np.linspace(
            10000.0, 100000.0, min(10, nlev), dtype=np.float64
        )
    elif eff == "vertical_interp_pressure":
        extras["levels"] = np.linspace(10000.0, 95000.0, min(8, nlev), dtype=np.float64)
        extras["t_da"] = xr.DataArray(inputs["temp"], dims=("lat", "lon", "hybrid"))
        extras["sp_da"] = xr.DataArray(inputs["sp"], dims=("lat", "lon"))
    elif eff == "vertical_conservative_remap":
        extras["tgt_edges"] = np.linspace(
            0.0, 101325.0, min(8, nlev) + 1, dtype=np.float64
        )
    elif eff == "vfe_verderfe":
        pin = np.linspace(0.0, 1.0, nlev + 1, dtype=dt)
        extras["pin"] = np.ascontiguousarray(
            np.broadcast_to(pin, (nlat, nlon, nlev + 1)), dtype=dt
        )
        extras["rdelpf"] = (
            1.0
            / np.maximum(
                np.diff(
                    inputs["pres_full"], axis=-1, prepend=dt(0.0), append=dt(101325.0)
                ),
                dt(1.0),
            )
        ).astype(dt)
        extras["deta_ratio"] = np.ones(nlev, dtype=np.float64)
    elif eff == "hybrid_pgf":
        extras["tl"] = np.zeros((nlat, nlon, nlev), dtype=dt)
        extras["tm"] = np.zeros((nlat, nlon, nlev), dtype=dt)
        extras["orogl"] = np.zeros((nlat, nlon), dtype=dt)
        extras["orogm"] = np.zeros((nlat, nlon), dtype=dt)
        extras["primary_da"] = xr.DataArray(
            inputs["temp"], dims=("lat", "lon", "hybrid")
        )
    elif eff == "weather_diag":
        extras["t_da"] = xr.DataArray(inputs["temp"], dims=("lat", "lon", "hybrid"))
        extras["p_da"] = xr.DataArray(
            inputs["pres_full"], dims=("lat", "lon", "hybrid")
        )
    elif eff in ("regrid_bilinear", "conservative_interp"):
        extras["tgt_grid"] = regular_latlon_grid(
            lat_step=180.0 / max(4, nlat // 2),
            lon_step=360.0 / max(8, nlon // 2),
        )
    elif eff == "surface_achmt":
        extras["ts"] = (inputs["temp_sfc"] + dt(1.0)).astype(dt)
        extras["qs"] = (inputs["q_sfc"] * dt(1.05)).astype(dt)
        extras["z0m"] = np.full((nlat, nlon), dt(0.05), dtype=dt)
        extras["z0h"] = np.full((nlat, nlon), dt(0.01), dtype=dt)
    elif eff == "sl3d_interp":
        npts = (
            min(100_000, nlat * nlon)
            if (nlat * nlon) >= 100_000
            else min(256, nlat * nlon)
        )
        extras["qlat"] = np.linspace(-60.0, 60.0, npts, dtype=np.float64)
        extras["qlon"] = np.linspace(0.0, 350.0, npts, dtype=np.float64)
        extras["qlev"] = np.linspace(20000.0, 90000.0, npts, dtype=np.float64)
        extras["temp_lev_first"] = np.ascontiguousarray(
            np.moveaxis(inputs["temp"], -1, 0)
        )
    elif eff == "ocean_vertical":
        extras["src_z"] = np.linspace(5.0, 4000.0, nlev, dtype=np.float64)
        extras["tgt_z"] = np.linspace(10.0, 3500.0, min(8, nlev), dtype=np.float64)
    elif eff == "ocean_cgrid":
        extras["cgrid"] = fp.ArakawaCGrid(
            t_lat=np.rad2deg(inputs["lat_rad_2d"]).astype(np.float64),
            t_lon=np.rad2deg(inputs["lon_rad_2d"]).astype(np.float64),
        )
    elif eff == "screen_level":
        extras["f290k"] = np.full((nlat, nlon), dt(290000.0), dtype=dt)
        extras["f292k"] = np.full((nlat, nlon), dt(292000.0), dtype=dt)
        extras["f005"] = np.full((nlat, nlon), dt(0.05), dtype=dt)
        extras["f01"] = np.full((nlat, nlon), dt(0.1), dtype=dt)
        extras["f002"] = np.full((nlat, nlon), dt(0.02), dtype=dt)
        extras["f001"] = np.full((nlat, nlon), dt(0.01), dtype=dt)
        extras["qs"] = (inputs["q_sfc"] * dt(1.05)).astype(dt)
    elif eff == "aerosol_optics_550nm":
        aer_mmr = np.full((nlat, nlon, nlev), dt(1.0e-8), dtype=dt)
        extras["species"] = [aer_mmr] * 11
        extras["primary_da"] = xr.DataArray(
            inputs["pres_full"], dims=("lat", "lon", "hybrid")
        )
    elif eff == "cape_cin":
        extras["primary_da"] = xr.DataArray(
            inputs["pres_full"], dims=("lat", "lon", "hybrid")
        )
    elif eff == "lightning":
        extras["zeros_3d"] = np.zeros((nlat, nlon, nlev), dtype=dt)
        extras["zeros_h"] = np.zeros((nlat, nlon, nlev + 1), dtype=dt)
        extras["ones_2d"] = np.ones((nlat, nlon), dtype=dt)
        extras["f500_2d"] = np.full((nlat, nlon), dt(500.0), dtype=dt)
        extras["ldcum"] = np.ones((nlat, nlon), dtype=bool)
        extras["ldland"] = np.ones((nlat, nlon), dtype=bool)
        extras["kcbot"] = np.full((nlat, nlon), max(1, nlev - 2), dtype=np.int32)
        extras["kctop"] = np.full((nlat, nlon), max(0, nlev // 3), dtype=np.int32)
    elif eff == "sso_drag":
        extras["f150"] = np.full((nlat, nlon), dt(150.0), dtype=dt)
        extras["f05"] = np.full((nlat, nlon), dt(0.5), dtype=dt)
        extras["f02"] = np.full((nlat, nlon), dt(0.2), dtype=dt)
        extras["f002"] = np.full((nlat, nlon), dt(0.02), dtype=dt)
        extras["primary_da"] = xr.DataArray(
            inputs["pres_full"], dims=("lat", "lon", "hybrid")
        )
    elif eff == "eddy_diffusivity":
        extras["cptgz"] = (dt(1004.0) * inputs["temp"] + inputs["geopot"]).astype(dt)
        extras["k_int"] = np.full((nlat, nlon), max(1, nlev - 2), dtype=np.int32)
        extras["pbl_type"] = np.ones((nlat, nlon), dtype=np.int32)
        extras["f005"] = np.full((nlat, nlon), dt(0.05), dtype=dt)
        extras["f01"] = np.full((nlat, nlon), dt(0.1), dtype=dt)
        extras["f10"] = np.full((nlat, nlon), dt(10.0), dtype=dt)
        extras["f1e4"] = np.full((nlat, nlon), dt(1.0e-4), dtype=dt)
        extras["primary_da"] = xr.DataArray(inputs["u"], dims=("lat", "lon", "hybrid"))
    elif eff == "cos_sza":
        extras["sin_lat_2d"] = np.sin(inputs["lat_rad_2d"]).astype(dt)
    elif eff == "blending_wind":
        extras["pbl_h"] = dt(40.0)
        extras["primary_da"] = xr.DataArray(inputs["u"], dims=("lat", "lon", "hybrid"))
    elif eff == "cloud_satadj":
        extras["primary_da"] = xr.DataArray(
            inputs["pres_full"], dims=("lat", "lon", "hybrid")
        )
    elif eff == "surface_energy_balance":
        ntiles = 8
        t_3d = np.ascontiguousarray(
            np.broadcast_to(inputs["temp_sfc"][..., None], (nlat, nlon, ntiles)),
            dtype=dt,
        )
        ones_t = np.ones((nlat, nlon, ntiles), dtype=dt)
        extras["f290k_t"] = (dt(290000.0) * ones_t).astype(dt)
        extras["t_3d"] = t_3d
        extras["f001_t"] = (dt(0.01) * ones_t).astype(dt)
        extras["f1e3_t"] = (dt(1.0e-3) * ones_t).astype(dt)
        extras["f10_t"] = (dt(10.0) * ones_t).astype(dt)
        extras["ones_t"] = ones_t
        extras["f200_t"] = (dt(200.0) * ones_t).astype(dt)
        extras["frti"] = np.full((nlat, nlon, ntiles), dt(1.0 / ntiles), dtype=dt)
        extras["f5_t"] = (dt(5.0) * ones_t).astype(dt)
        extras["f300_2d"] = np.full((nlat, nlon), dt(300.0), dtype=dt)
        extras["f098_2d"] = np.full((nlat, nlon), dt(0.98), dtype=dt)
        extras["ones_2d"] = np.ones((nlat, nlon), dtype=dt)
        extras["f290k_2d"] = np.full((nlat, nlon), dt(290000.0), dtype=dt)
        extras["f001_2d"] = np.full((nlat, nlon), dt(0.01), dtype=dt)
        extras["primary_da"] = xr.DataArray(
            extras["f290k_t"], dims=("lat", "lon", "tile")
        )
        extras["t_3d_da"] = xr.DataArray(extras["t_3d"], dims=("lat", "lon", "tile"))
    elif eff == "eqsam4clim":
        extras["rh"] = np.full((nlat, nlon, nlev), dt(0.75), dtype=dt)
        extras["ion"] = np.full((nlat, nlon, nlev), dt(1.0e-8), dtype=dt)
    elif eff == "aerosol_dry_dep":
        extras["season_we"] = np.ones((nlat, nlon), dtype=np.int32)
        extras["veg_zh"] = np.ones((nlat, nlon), dtype=np.int32)
        extras["f1800"] = np.full((nlat, nlon), dt(1800.0), dtype=dt)
        extras["f2e7"] = np.full((nlat, nlon), dt(2.0e-7), dtype=dt)
        extras["f18"] = np.full((nlat, nlon), dt(1.8), dtype=dt)
        extras["f005"] = np.full((nlat, nlon), dt(0.05), dtype=dt)
        extras["f03"] = np.full((nlat, nlon), dt(0.3), dtype=dt)
        extras["f12"] = np.full((nlat, nlon), dt(1.2), dtype=dt)
    elif eff == "ac_cloud_model":
        extras["primary_da"] = xr.DataArray(
            inputs["pdelp"], dims=("lat", "lon", "hybrid")
        )
    elif eff == "mcica_clouds":
        extras["pneb_h"] = (inputs["pneb"] * dt(0.5)).astype(dt)
        extras["ql_h"] = (inputs["ql"] * dt(0.5)).astype(dt)
        extras["f05_3d"] = np.full((nlat, nlon, nlev), dt(0.5), dtype=dt)
        extras["primary_da"] = xr.DataArray(
            inputs["pneb"], dims=("lat", "lon", "hybrid")
        )
    elif eff == "hydrometeor_visibility":
        extras["rho"] = (inputs["pres_full"] / (dt(287.0) * inputs["temp"])).astype(dt)
    elif eff == "dprecips_xfu":
        extras["codes"] = np.ones((min(4, nlev), nlat, nlon), dtype=np.int32)
    elif eff == "upper_level_edr":
        extras["primary_da"] = xr.DataArray(inputs["u"], dims=("lat", "lon", "hybrid"))

    return extras


def _import_golden_module(module_name: str) -> Any:
    path = GOLDEN_DRIVERS_DIR / f"{module_name}.py"
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load golden driver module {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _compile_omp_driver(build_dir: pathlib.Path) -> ctypes.CDLL | None:
    cc = shutil.which("gcc") or shutil.which("cc")
    if cc is None:
        return None
    src = build_dir / "openifs_omp_driver.c"
    so_path = build_dir / "libopenifs_omp_driver.so"
    src.write_text(_OMP_DRIVER_C, encoding="utf-8")
    proc = subprocess.run(
        [
            cc,
            "-O3",
            "-std=gnu99",
            "-fopenmp",
            "-fPIC",
            "-shared",
            str(src),
            "-o",
            str(so_path),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0 or not so_path.is_file():
        print(
            f"[bench_openifs] warning: C OpenMP driver build failed ({cc}): {proc.stderr.strip()}",
            file=sys.stderr,
        )
        return None
    lib = ctypes.CDLL(str(so_path))
    c_vp = ctypes.c_void_p
    c_i = ctypes.c_int
    c_d = ctypes.c_double
    c_dp = ctypes.POINTER(ctypes.c_double)
    c_ip = ctypes.POINTER(ctypes.c_int)

    lib.bench_omp_sim_refl.argtypes = [
        c_vp,
        c_vp,
        c_i,
        c_i,
        c_i,
        c_d,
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
    ]
    lib.bench_omp_sim_refl.restype = None

    lib.bench_omp_gpcty.argtypes = [
        c_vp,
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
    ]
    lib.bench_omp_gpcty.restype = None

    lib.bench_omp_diag_turb.argtypes = [
        c_vp,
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
    ]
    lib.bench_omp_diag_turb.restype = None
    return lib


_FORTRAN_SHIM_SPECS: tuple[tuple[str, str, str, bool], ...] = (
    ("sim_refl", "gen_openifs_cy50r1_core", "_compile_cy50r1_core_shared", True),
    (
        "gpcty",
        "gen_openifs_cy49r1_hybrid_dynamics",
        "_compile_cy49r1_hybrid_dynamics_shared",
        False,
    ),
    ("ac_cloud_model", "gen_openifs_cy50r1_cloud_precip", "_compile_shared", True),
    ("diag_turb", "gen_openifs_cy50r1_turbulence_edr", "_compile_shared", True),
)


def describe_openifs_shim_requirements(
    openifs_src: pathlib.Path | None,
) -> dict[str, dict[str, Any]]:
    """Inspect required upstream Fortran sources for all optional live shims.

    Reports per-shim readiness and any missing relative paths (for example
    ``parkind1.F90`` or ``codetools.f90``) when ``openifs_src`` is incomplete or
    omitted.
    """
    report: dict[str, dict[str, Any]] = {}
    for shim_name, mod_name, _fn_name, _zero_init in _FORTRAN_SHIM_SPECS:
        try:
            mod = _import_golden_module(mod_name)
            required = tuple(str(rel) for rel in getattr(mod, "ALL_UPSTREAM_PATHS", ()))
        except (ImportError, OSError) as exc:
            report[shim_name] = {
                "module": mod_name,
                "ready": False,
                "required_count": 0,
                "missing": [],
                "error": str(exc),
            }
            continue
        if openifs_src is None or not openifs_src.is_dir():
            missing = list(required)
        else:
            missing = [rel for rel in required if not (openifs_src / rel).is_file()]
        report[shim_name] = {
            "module": mod_name,
            "ready": bool(
                openifs_src is not None and openifs_src.is_dir() and not missing
            ),
            "required_count": len(required),
            "missing": missing,
            "error": None,
        }
    return report


def compile_openifs_bench_libs(
    openifs_src: pathlib.Path | None,
    build_dir: pathlib.Path,
    *,
    fc: str = "gfortran",
) -> dict[str, CompiledFortranLib]:
    """Compile OpenIFS CY49R1/CY50R1 Fortran shims via tools/golden_drivers/ builders."""
    if openifs_src is None or not openifs_src.is_dir() or shutil.which(fc) is None:
        return {}
    build_dir.mkdir(parents=True, exist_ok=True)
    omp_driver = _compile_omp_driver(build_dir)
    libs: dict[str, CompiledFortranLib] = {}

    for shim_name, mod_name, fn_name, zero_init in _FORTRAN_SHIM_SPECS:
        try:
            mod = _import_golden_module(mod_name)
            compile_fn = getattr(mod, fn_name)
            so_path = compile_fn(openifs_src, build_dir / f"build_{shim_name}", fc=fc)
            cdll = mod._bind_library(so_path)
            if not zero_init and shim_name == "gpcty":
                import numpy as np

                vals = np.array(
                    [9.80665, 287.0, 287.0 * (1.0 / 0.622 - 1.0), 1004.0],
                    dtype=np.float64,
                )
                cdll.cy49r1_hd_init_constants_c(
                    vals.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
                )
            libs[shim_name] = CompiledFortranLib(
                shim_name=shim_name, lib=cdll, omp_driver=omp_driver
            )
        except (FileNotFoundError, RuntimeError, OSError, ImportError) as exc:
            print(
                f"[bench_openifs] info: skipping Fortran {shim_name}: {exc}",
                file=sys.stderr,
            )

    return libs


def _pack_nproma_3d(arr: Any, nproma: int) -> Any:
    """Pack (nlat, nlon, nlev) -> contiguous (nblocks, nlev, nproma) float64."""
    import numpy as np

    nlat, nlon, nlev = arr.shape
    ncol = nlat * nlon
    nblocks = (ncol + nproma - 1) // nproma
    ncol_pad = nblocks * nproma
    flat = np.moveaxis(np.asarray(arr, dtype=np.float64), -1, 0).reshape((nlev, ncol))
    if ncol_pad == ncol:
        return np.ascontiguousarray(
            np.transpose(flat.reshape((nlev, nblocks, nproma)), (1, 0, 2))
        )
    padded = np.empty((nlev, ncol_pad), dtype=np.float64)
    padded[:, :ncol] = flat
    padded[:, ncol:] = flat[:, :1]
    return np.ascontiguousarray(
        np.transpose(padded.reshape((nlev, nblocks, nproma)), (1, 0, 2))
    )


def _pack_nproma_2d(arr: Any, nproma: int, dtype: Any = None) -> Any:
    """Pack (nlat, nlon) -> contiguous (nblocks, nproma)."""
    import numpy as np

    eff_dt = np.float64 if dtype is None else dtype
    nlat, nlon = arr.shape
    ncol = nlat * nlon
    nblocks = (ncol + nproma - 1) // nproma
    ncol_pad = nblocks * nproma
    flat = np.asarray(arr, dtype=eff_dt).reshape((ncol,))
    if ncol_pad == ncol:
        return np.ascontiguousarray(flat.reshape((nblocks, nproma)))
    padded = np.empty((ncol_pad,), dtype=eff_dt)
    padded[:ncol] = flat
    padded[ncol:] = flat[0]
    return np.ascontiguousarray(padded.reshape((nblocks, nproma)))


def _unpack_nproma_3d(
    packed: Any, nlat: int, nlon: int, nlev: int, nproma: int, out_dt: Any
) -> Any:
    import numpy as np

    nblocks = packed.shape[0]
    ncol = nlat * nlon
    # (nblocks, nlev, nproma) -> (nlev, nblocks * nproma)
    flat = np.transpose(packed, (1, 0, 2)).reshape((nlev, nblocks * nproma))[:, :ncol]
    return np.ascontiguousarray(
        np.moveaxis(flat.reshape((nlev, nlat, nlon)), 0, -1), dtype=out_dt
    )


def _unpack_nproma_2d(packed: Any, nlat: int, nlon: int, out_dt: Any) -> Any:
    import numpy as np

    ncol = nlat * nlon
    return np.ascontiguousarray(
        packed.reshape((-1,))[:ncol].reshape((nlat, nlon)), dtype=out_dt
    )


def _c_sym_addr(cdll: ctypes.CDLL, name: str) -> int:
    fn = getattr(cdll, name)
    return ctypes.cast(fn, ctypes.c_void_p).value or 0


def run_openifs_fortran_kernel(
    kernel: str,
    inputs: dict[str, Any],
    libs: dict[str, CompiledFortranLib],
    *,
    num_threads: int = 1,
    reps: int = 1,
) -> tuple[Any, float, int] | None:
    """Run compiled OpenIFS Fortran kernel on NPROMA blocks and return (outputs, best_s, threads_used)."""
    import time

    import numpy as np

    spec = KERNEL_BY_NAME.get(KERNEL_ALIASES.get(kernel, kernel))
    if spec is None or spec.fortran_shim is None:
        return None
    bundle = libs.get(spec.fortran_shim)
    if bundle is None:
        return None

    nlev, nlat, nlon, out_dt = (
        inputs["nlev"],
        inputs["nlat"],
        inputs["nlon"],
        inputs["dtype"],
    )
    ncol = nlat * nlon
    nproma = DEFAULT_FORTRAN_NPROMA if ncol >= DEFAULT_FORTRAN_NPROMA else ncol
    nblocks = (ncol + nproma - 1) // nproma
    c_dp = ctypes.POINTER(ctypes.c_double)
    c_ip = ctypes.POINTER(ctypes.c_int)
    omp = bundle.omp_driver
    cdll = bundle.lib
    eff_threads = max(1, int(num_threads))

    if spec.fortran_shim == "sim_refl":
        pt = _pack_nproma_3d(inputs["temp"], nproma)
        pr = _pack_nproma_3d(inputs["pr"], nproma)
        presf = _pack_nproma_3d(inputs["pres_full"], nproma)
        pq = _pack_nproma_3d(inputs["q"], nproma)
        pql = _pack_nproma_3d(inputs["ql"], nproma)
        pqr = _pack_nproma_3d(inputs["qr"], nproma)
        pqi = _pack_nproma_3d(inputs["qi"], nproma)
        pqs = _pack_nproma_3d(inputs["qs"], nproma)
        pqg = _pack_nproma_3d(inputs["qg"], nproma)
        pgeo = _pack_nproma_3d(inputs["geopot"], nproma)
        porog = _pack_nproma_2d(inputs["orog"], nproma)
        simr = np.empty((nblocks, nlev, nproma), dtype=np.float64)
        sredb = np.empty((nblocks, nlev, nproma), dtype=np.float64)
        simrx = np.empty((nblocks, nproma), dtype=np.float64)
        phsimr = 4000.0

        sym_prs0d = _c_sym_addr(cdll, "cy50r1_gpprs0d_c")
        sym_simrx = _c_sym_addr(cdll, "cy50r1_gppsimrx_c")

        def _invoke() -> None:
            if omp is not None and nblocks > 1:
                omp.bench_omp_sim_refl(
                    sym_prs0d,
                    sym_simrx,
                    nblocks,
                    nproma,
                    nlev,
                    phsimr,
                    eff_threads,
                    pt.ctypes.data_as(c_dp),
                    pr.ctypes.data_as(c_dp),
                    presf.ctypes.data_as(c_dp),
                    pq.ctypes.data_as(c_dp),
                    pql.ctypes.data_as(c_dp),
                    pqr.ctypes.data_as(c_dp),
                    pqi.ctypes.data_as(c_dp),
                    pqs.ctypes.data_as(c_dp),
                    pqg.ctypes.data_as(c_dp),
                    pgeo.ctypes.data_as(c_dp),
                    porog.ctypes.data_as(c_dp),
                    simr.ctypes.data_as(c_dp),
                    sredb.ctypes.data_as(c_dp),
                    simrx.ctypes.data_as(c_dp),
                )
            else:
                for b in range(nblocks):
                    cdll.cy50r1_gpprs0d_c(
                        nproma,
                        nlev,
                        1,
                        1,
                        1,
                        pt[b].ctypes.data_as(c_dp),
                        pr[b].ctypes.data_as(c_dp),
                        presf[b].ctypes.data_as(c_dp),
                        pq[b].ctypes.data_as(c_dp),
                        pql[b].ctypes.data_as(c_dp),
                        pqr[b].ctypes.data_as(c_dp),
                        pqi[b].ctypes.data_as(c_dp),
                        pqs[b].ctypes.data_as(c_dp),
                        pqg[b].ctypes.data_as(c_dp),
                        simr[b].ctypes.data_as(c_dp),
                        sredb[b].ctypes.data_as(c_dp),
                    )
                    cdll.cy50r1_gppsimrx_c(
                        nproma,
                        nlev,
                        phsimr,
                        simr[b].ctypes.data_as(c_dp),
                        pgeo[b].ctypes.data_as(c_dp),
                        porog[b].ctypes.data_as(c_dp),
                        simrx[b].ctypes.data_as(c_dp),
                    )

        best_dt = float("inf")
        for _ in range(max(1, reps)):
            t0 = time.perf_counter()
            _invoke()
            best_dt = min(best_dt, time.perf_counter() - t0)
        used_t = eff_threads if (omp is not None and nblocks > 1) else 1
        out = {
            "simr": _unpack_nproma_3d(simr, nlat, nlon, nlev, nproma, out_dt),
            "sredb": _unpack_nproma_3d(sredb, nlat, nlon, nlev, nproma, out_dt),
            "sim_ref_max": _unpack_nproma_2d(simrx, nlat, nlon, out_dt),
        }
        return out, best_dt, used_t

    if spec.fortran_shim == "gpcty":
        vah = np.ascontiguousarray(inputs["ak"], dtype=np.float64)
        vbh = np.ascontiguousarray(inputs["bk"], dtype=np.float64)
        ps = _pack_nproma_2d(inputs["sp"], nproma)
        pspl = _pack_nproma_2d(inputs["prel"], nproma)
        pspm = _pack_nproma_2d(inputs["prem"], nproma)
        pevt = np.zeros((nblocks, nproma), dtype=np.float64)
        pu = _pack_nproma_3d(inputs["u"], nproma)
        pv = _pack_nproma_3d(inputs["v"], nproma)
        pd = _pack_nproma_3d(inputs["div"], nproma)
        pdphy = np.zeros((nblocks, nlev, nproma), dtype=np.float64)
        presh = np.empty((nblocks, nlev + 1, nproma), dtype=np.float64)
        presf = np.empty((nblocks, nlev, nproma), dtype=np.float64)
        pxyb = np.empty((nblocks, 7, nlev, nproma), dtype=np.float64)
        pcty = np.empty((nblocks, 5, nlev + 1, nproma), dtype=np.float64)
        sym_gpcty = _c_sym_addr(cdll, "cy49r1_hd_gpcty_c")

        def _invoke() -> None:
            if omp is not None and nblocks > 1:
                omp.bench_omp_gpcty(
                    sym_gpcty,
                    nblocks,
                    nproma,
                    nlev,
                    eff_threads,
                    vah.ctypes.data_as(c_dp),
                    vbh.ctypes.data_as(c_dp),
                    ps.ctypes.data_as(c_dp),
                    pspl.ctypes.data_as(c_dp),
                    pspm.ctypes.data_as(c_dp),
                    pevt.ctypes.data_as(c_dp),
                    pu.ctypes.data_as(c_dp),
                    pv.ctypes.data_as(c_dp),
                    pd.ctypes.data_as(c_dp),
                    pdphy.ctypes.data_as(c_dp),
                    presh.ctypes.data_as(c_dp),
                    presf.ctypes.data_as(c_dp),
                    pxyb.ctypes.data_as(c_dp),
                    pcty.ctypes.data_as(c_dp),
                )
            else:
                for b in range(nblocks):
                    cdll.cy49r1_hd_gpcty_c(
                        nproma,
                        nlev,
                        0,
                        0,
                        0,
                        vah.ctypes.data_as(c_dp),
                        vbh.ctypes.data_as(c_dp),
                        ps[b].ctypes.data_as(c_dp),
                        pspl[b].ctypes.data_as(c_dp),
                        pspm[b].ctypes.data_as(c_dp),
                        pevt[b].ctypes.data_as(c_dp),
                        pu[b].ctypes.data_as(c_dp),
                        pv[b].ctypes.data_as(c_dp),
                        pd[b].ctypes.data_as(c_dp),
                        pdphy[b].ctypes.data_as(c_dp),
                        presh[b].ctypes.data_as(c_dp),
                        presf[b].ctypes.data_as(c_dp),
                        pxyb[b].ctypes.data_as(c_dp),
                        pcty[b].ctypes.data_as(c_dp),
                    )

        best_dt = float("inf")
        for _ in range(max(1, reps)):
            t0 = time.perf_counter()
            _invoke()
            best_dt = min(best_dt, time.perf_counter() - t0)
        used_t = eff_threads if (omp is not None and nblocks > 1) else 1
        # Unpack CY49R1 PCTY fields matching FullPos diagnose_gpcty outputs
        out = {
            "evel": _unpack_nproma_3d(pcty[:, 0], nlat, nlon, nlev + 1, nproma, out_dt),
            "vvel": _unpack_nproma_3d(pcty[:, 1, 1:], nlat, nlon, nlev, nproma, out_dt),
            "omega": _unpack_nproma_3d(
                pcty[:, 1, 1:] * presf, nlat, nlon, nlev, nproma, out_dt
            ),
            "psdiv": _unpack_nproma_3d(
                pcty[:, 2], nlat, nlon, nlev + 1, nproma, out_dt
            ),
            "psdvbc": _unpack_nproma_3d(
                pcty[:, 3], nlat, nlon, nlev + 1, nproma, out_dt
            ),
            "divdp": _unpack_nproma_3d(
                pcty[:, 4, 1:], nlat, nlon, nlev, nproma, out_dt
            ),
            "dps_dt": _unpack_nproma_2d(-pcty[:, 3, nlev], nlat, nlon, out_dt),
        }
        return out, best_dt, used_t

    if spec.fortran_shim == "ac_cloud_model":
        # OpenIFS ac_cloud_model shim uses Fortran scratch-unit namelist I/O; keep single-threaded.
        pdelp = _pack_nproma_3d(inputs["pdelp"], nproma)
        pneb = _pack_nproma_3d(inputs["pneb"], nproma)
        pqi = _pack_nproma_3d(inputs["qi"], nproma)
        pql = _pack_nproma_3d(inputs["ql"], nproma)
        pr = _pack_nproma_3d(inputs["pr"], nproma)
        paprsf = _pack_nproma_3d(inputs["pres_full"], nproma)
        pt = _pack_nproma_3d(inputs["temp"], nproma)
        out_names = (
            "bsfsi",
            "bsfsl",
            "bsfti",
            "bsftl",
            "eoasi",
            "eoasl",
            "eoati",
            "eoatl",
            "eodsi",
            "eodsl",
            "eodti",
            "eodtl",
            "usai",
            "usal",
            "usbi",
            "usbl",
        )
        outs = [np.empty((nblocks, nlev, nproma), dtype=np.float64) for _ in out_names]
        best_dt = float("inf")
        for _ in range(max(1, reps)):
            t0 = time.perf_counter()
            for b in range(nblocks):
                cdll.cy50r1_ac_cloud_model_c(
                    nproma,
                    nlev,
                    1,
                    1,
                    1.0e-12,
                    pdelp[b].ctypes.data_as(c_dp),
                    pneb[b].ctypes.data_as(c_dp),
                    pqi[b].ctypes.data_as(c_dp),
                    pql[b].ctypes.data_as(c_dp),
                    pr[b].ctypes.data_as(c_dp),
                    paprsf[b].ctypes.data_as(c_dp),
                    pt[b].ctypes.data_as(c_dp),
                    *(arr[b].ctypes.data_as(c_dp) for arr in outs),
                )
            best_dt = min(best_dt, time.perf_counter() - t0)
        return (
            {
                key: _unpack_nproma_3d(arr, nlat, nlon, nlev, nproma, out_dt)
                for key, arr in zip(out_names, outs, strict=False)
            },
            best_dt,
            1,
        )

    if spec.fortran_shim == "diag_turb":
        ktype = np.zeros((nblocks, nproma), dtype=np.int32)
        paph = _pack_nproma_3d(inputs["pres_half"], nproma)
        pu = _pack_nproma_3d(inputs["u"], nproma)
        pv = _pack_nproma_3d(inputs["v"], nproma)
        tud = _pack_nproma_3d(inputs["tud"], nproma)
        tvd = _pack_nproma_3d(inputs["tvd"], nproma)
        tend_t = np.zeros((nblocks, nlev, nproma), dtype=np.float64)
        dcu = _pack_nproma_3d(inputs["dcu"], nproma)
        ugw = _pack_nproma_3d(inputs["ugw"], nproma)
        vgw = _pack_nproma_3d(inputs["vgw"], nproma)
        pedrp1 = np.empty((nblocks, nlev, nproma), dtype=np.float64)
        pedrp2 = np.empty((nblocks, nlev, nproma), dtype=np.float64)
        sym_turb = _c_sym_addr(cdll, "cy50r1_diag_turb_c")
        klaunch, njkt1, njkt5, njkt8 = max(1, nlev - 2), 1, 1, 1

        def _invoke() -> None:
            if omp is not None and nblocks > 1:
                omp.bench_omp_diag_turb(
                    sym_turb,
                    nblocks,
                    nproma,
                    nlev,
                    klaunch,
                    njkt1,
                    njkt5,
                    njkt8,
                    eff_threads,
                    ktype.ctypes.data_as(c_ip),
                    paph.ctypes.data_as(c_dp),
                    pu.ctypes.data_as(c_dp),
                    pv.ctypes.data_as(c_dp),
                    tud.ctypes.data_as(c_dp),
                    tvd.ctypes.data_as(c_dp),
                    tend_t.ctypes.data_as(c_dp),
                    dcu.ctypes.data_as(c_dp),
                    ugw.ctypes.data_as(c_dp),
                    vgw.ctypes.data_as(c_dp),
                    pedrp1.ctypes.data_as(c_dp),
                    pedrp2.ctypes.data_as(c_dp),
                )
            else:
                for b in range(nblocks):
                    cdll.cy50r1_diag_turb_c(
                        nproma,
                        nlev,
                        0,
                        klaunch,
                        njkt1,
                        njkt5,
                        njkt8,
                        ktype[b].ctypes.data_as(c_ip),
                        paph[b].ctypes.data_as(c_dp),
                        pu[b].ctypes.data_as(c_dp),
                        pv[b].ctypes.data_as(c_dp),
                        tud[b].ctypes.data_as(c_dp),
                        tvd[b].ctypes.data_as(c_dp),
                        tend_t[b].ctypes.data_as(c_dp),
                        dcu[b].ctypes.data_as(c_dp),
                        ugw[b].ctypes.data_as(c_dp),
                        vgw[b].ctypes.data_as(c_dp),
                        pedrp1[b].ctypes.data_as(c_dp),
                        pedrp2[b].ctypes.data_as(c_dp),
                    )

        best_dt = float("inf")
        for _ in range(max(1, reps)):
            t0 = time.perf_counter()
            _invoke()
            best_dt = min(best_dt, time.perf_counter() - t0)
        used_t = eff_threads if (omp is not None and nblocks > 1) else 1
        out = {
            "edr_cat": _unpack_nproma_3d(pedrp1, nlat, nlon, nlev, nproma, out_dt),
            "edr_mwt": _unpack_nproma_3d(pedrp2, nlat, nlon, nlev, nproma, out_dt),
        }
        return out, best_dt, used_t

    return None


def _run_vertical_kernel(
    kernel: str,
    inputs: dict[str, Any],
    extras: dict[str, Any],
    *,
    num_threads: int | None,
    auto_slab: bool | None,
) -> Any:
    import fullpos as fp

    stream_kw = True if auto_slab is True else False
    chunks_lat = {"lat": max(1, inputs["nlat"] // 4)} if auto_slab is True else None

    if kernel == "gpcty":
        u_in = extras["primary_da"] if auto_slab is True else inputs["u"]
        return call_with_threads(
            fp.diagnose_gpcty,
            u_in,
            inputs["v"],
            inputs["div"],
            inputs["prel"],
            inputs["prem"],
            ak=inputs["ak"],
            bk=inputs["bk"],
            surface_pressure=inputs["sp"],
            chunks=chunks_lat,
            num_threads=num_threads,
        )
    if kernel == "vertical_velocity_omega":
        return call_with_threads(
            fp.vertical_velocity,
            inputs["div"],
            u=inputs["u"],
            v=inputs["v"],
            grid=inputs["grid"],
            hybrid_coefficients=(inputs["ak"], inputs["bk"]),
            surface_pressure=inputs["sp"],
            output="omega",
            auto_stream=stream_kw if auto_slab is not None else None,
            num_threads=num_threads,
        )
    if kernel == "vertical_velocity_sigma_dot":
        return call_with_threads(
            fp.vertical_velocity,
            inputs["div"],
            hybrid_coefficients=(inputs["ak"], inputs["bk"]),
            surface_pressure=inputs["sp"],
            output="sigma_dot",
            auto_stream=stream_kw if auto_slab is not None else None,
            num_threads=num_threads,
        )
    if kernel == "column_cumsum":
        return call_with_threads(
            fp.column_cumsum,
            inputs["q"],
            hybrid_coefficients=(inputs["ak"], inputs["bk"]),
            surface_pressure=inputs["sp"],
            auto_stream=stream_kw if auto_slab is not None else None,
            num_threads=num_threads,
        )
    if kernel == "mass_streamfunction":
        return call_with_threads(
            fp.mass_streamfunction,
            extras["v_lev_first"],
            grid=inputs["grid"],
            hybrid_coefficients=(inputs["ak"], inputs["bk"]),
            surface_pressure=inputs["sp"],
            target_pressures=extras["target_p"],
            vertical_axis=0,
            auto_stream=stream_kw if auto_slab is not None else None,
            num_threads=num_threads,
        )
    if kernel == "vertical_interp_pressure":
        out_da = call_with_threads(
            fp.vertical_interpolate,
            extras["t_da"],
            target="pressure",
            levels=extras["levels"],
            hybrid_coefficients=(inputs["ak"], inputs["bk"]),
            surface_pressure=extras["sp_da"],
            chunks=chunks_lat,
            auto_stream=stream_kw if auto_slab is not None else None,
            num_threads=num_threads,
        )
        return out_da.values
    if kernel == "vertical_conservative_remap":
        return call_with_threads(
            fp.vertical_conservative_remap,
            inputs["q"],
            hybrid_coefficients=(inputs["ak"], inputs["bk"]),
            surface_pressure=inputs["sp"],
            target_half_pressures=extras["tgt_edges"],
            auto_stream=stream_kw if auto_slab is not None else None,
            num_threads=num_threads,
        )
    if kernel == "vertical_integral":
        tcwv = call_with_threads(
            fp.diagnose_tcwv,
            inputs["q"],
            hybrid_coefficients=(inputs["ak"], inputs["bk"]),
            surface_pressure=inputs["sp"],
            auto_stream=stream_kw if auto_slab is not None else None,
            num_threads=num_threads,
        )
        ivt_u, ivt_v, ivt = call_with_threads(
            fp.diagnose_ivt,
            inputs["q"],
            inputs["u"],
            inputs["v"],
            hybrid_coefficients=(inputs["ak"], inputs["bk"]),
            surface_pressure=inputs["sp"],
            auto_stream=stream_kw if auto_slab is not None else None,
            num_threads=num_threads,
        )
        return {"tcwv": tcwv, "ivt_u": ivt_u, "ivt_v": ivt_v, "ivt": ivt}
    if kernel == "vfe_verderfe":
        ncol = inputs["nlat"] * inputs["nlon"]
        chunks_vfe = max(1, ncol // 4) if auto_slab is True else ncol
        return call_with_threads(
            fp.verderfe,
            extras["pin"],
            inputs["pdelp"],
            extras["rdelpf"],
            extras["deta_ratio"],
            chunks=chunks_vfe,
            num_threads=num_threads,
        )
    if kernel == "hybrid_pgf":
        t_in = extras["primary_da"] if auto_slab is True else inputs["temp"]
        return call_with_threads(
            fp.diagnose_pressure_gradient_force,
            t_in,
            extras["tl"],
            extras["tm"],
            inputs["prel"],
            inputs["prem"],
            extras["orogl"],
            extras["orogm"],
            ak=inputs["ak"],
            bk=inputs["bk"],
            surface_pressure=inputs["sp"],
            q=inputs["q"],
            chunks=chunks_lat,
            num_threads=num_threads,
        )
    if kernel == "weather_diag":
        gust = call_with_threads(
            fp.diagnose_wind_gust,
            inputs["u_sfc"],
            inputs["v_sfc"],
            auto_stream=stream_kw if auto_slab is not None else None,
            num_threads=num_threads,
        )
        ptype = call_with_threads(
            fp.diagnose_precipitation_type,
            inputs["temp"],
            ak=inputs["ak"],
            bk=inputs["bk"],
            surface_pressure=inputs["sp"],
            auto_stream=stream_kw if auto_slab is not None else None,
            num_threads=num_threads,
        )
        trop = call_with_threads(
            fp.diagnose_tropopause,
            extras["t_da"],
            pressure=extras["p_da"],
            auto_stream=stream_kw if auto_slab is not None else None,
            num_threads=num_threads,
        )
        return {"gust": gust, "ptype": ptype, "trop_p": trop["pressure"].values}
    raise ValueError(f"Unknown vertical kernel: {kernel!r}")


def _run_horizontal_spectral_ocean_kernel(
    kernel: str,
    inputs: dict[str, Any],
    extras: dict[str, Any],
    *,
    num_threads: int | None,
    auto_slab: bool | None,
) -> Any:
    import fullpos as fp

    chunk_kw = "auto" if auto_slab is True else None
    eff_chunk = chunk_kw if auto_slab is not None else "auto"

    if kernel == "regrid_bilinear":
        return call_with_threads(
            fp.horizontal_interpolate,
            inputs["scalar_2d"],
            source_grid=inputs["grid"],
            target_grid=extras["tgt_grid"],
            method="bilinear",
            chunk_size=eff_chunk,
            num_threads=num_threads,
        )
    if kernel == "conservative_interp":
        return call_with_threads(
            fp.conservative_interpolate,
            inputs["scalar_2d"],
            source_grid=inputs["grid"],
            target_grid=extras["tgt_grid"],
            chunk_size=eff_chunk,
            num_threads=num_threads,
        )
    if kernel == "caas_filter":
        return call_with_threads(
            fp.caas_filter,
            inputs["scalar_2d"],
            grid=inputs["grid"],
            bounds="global",
            chunk_size=eff_chunk,
            num_threads=num_threads,
        )
    if kernel == "nabla_gradient":
        return call_with_threads(
            fp.nabla_gradient,
            inputs["scalar_2d"],
            grid=inputs["grid"],
            chunk_size=eff_chunk,
            num_threads=num_threads,
        )
    if kernel == "sim_refl":
        sim_out = call_with_threads(
            fp.diagnose_simulated_reflectivity,
            inputs["temp"],
            inputs["pres_full"],
            specific_humidity=inputs["q"],
            cloud_liquid=inputs["ql"],
            rain=inputs["qr"],
            cloud_ice=inputs["qi"],
            snow=inputs["qs"],
            graupel=inputs["qg"],
            chunk_size=eff_chunk,
            num_threads=num_threads,
        )
        sim_max = call_with_threads(
            fp.diagnose_sim_ref_max,
            sim_out["simr"],
            geopotential=inputs["geopot"],
            orography=inputs["orog"],
            chunk_size=eff_chunk,
            num_threads=num_threads,
        )
        return {
            "simr": sim_out["simr"],
            "sredb": sim_out["sredb"],
            "sim_ref_max": sim_max,
        }
    if kernel == "surface_achmt":
        return call_with_threads(
            fp.diagnose_surface_achmt,
            inputs["temp_sfc"],
            inputs["q_sfc"],
            inputs["u_sfc"],
            inputs["v_sfc"],
            extras["ts"],
            extras["qs"],
            extras["z0m"],
            extras["z0h"],
            p_surf=inputs["sp"],
            chunk_size=eff_chunk,
            num_threads=num_threads,
        )
    if kernel == "sl3d_interp":
        return call_with_threads(
            fp.interpolate_3d_points,
            extras["temp_lev_first"],
            extras["qlat"],
            extras["qlon"],
            extras["qlev"],
            source_grid=inputs["grid"],
            hybrid_coefficients=(inputs["ak"], inputs["bk"]),
            surface_pressure=inputs["sp"],
            num_threads=num_threads,
        )
    if kernel == "spectral_synthesis":
        coeffs = call_with_threads(
            fp.spectral_fit,
            inputs["scalar_2d"],
            grid=inputs["grid"],
            chunk_size=eff_chunk,
            num_threads=num_threads,
        )
        return call_with_threads(
            fp.spectral_synthesis,
            coeffs,
            grid=inputs["grid"],
            chunk_size=eff_chunk,
            num_threads=num_threads,
        )
    if kernel == "helmholtz_decomp":
        return call_with_threads(
            fp.helmholtz_decomposition,
            inputs["u_sfc"],
            inputs["v_sfc"],
            grid=inputs["grid"],
            chunk_size=eff_chunk,
            num_threads=num_threads,
        )
    if kernel == "gpmasscor":
        return call_with_threads(
            fp.diagnose_gpmasscor,
            inputs["lnsp"],
            grid=inputs["grid"],
            orog=inputs["orog"],
            mass_target=101000.0,
            mode="weighted",
            chunk_size=eff_chunk,
            num_threads=num_threads,
        )
    if kernel == "ocean_vertical":
        return call_with_threads(
            fp.ocean_vertical_interpolate,
            inputs["temp"],
            target="depth",
            source_depth=extras["src_z"],
            levels=extras["tgt_z"],
            chunk_size=eff_chunk,
            num_threads=num_threads,
        )
    if kernel == "ocean_cgrid":
        div_out = call_with_threads(
            fp.cgrid_divergence,
            inputs["u_sfc"],
            inputs["v_sfc"],
            grid=extras["cgrid"],
            chunk_size=eff_chunk,
            num_threads=num_threads,
        )
        vort_out = call_with_threads(
            fp.cgrid_vorticity,
            inputs["u_sfc"],
            inputs["v_sfc"],
            grid=extras["cgrid"],
            chunk_size=eff_chunk,
            num_threads=num_threads,
        )
        return {"cgrid_div": div_out, "cgrid_vort": vort_out}
    raise ValueError(f"Unknown kernel: {kernel!r}")


def _run_physics_kernel(
    kernel: str,
    inputs: dict[str, Any],
    extras: dict[str, Any],
    *,
    num_threads: int | None,
    auto_slab: bool | None,
) -> Any:
    import fullpos.physics as fpp

    nlev, nlat = inputs["nlev"], inputs["nlat"]
    stream_kw = True if auto_slab is True else False
    chunks_pt = "auto" if auto_slab is True else nlat
    chunks_lat = {"lat": max(1, nlat // 4)} if auto_slab is True else None

    if kernel == "satur":
        return call_with_threads(
            fpp.diagnose_satur,
            inputs["pres_full"],
            inputs["temp"],
            chunks=chunks_pt,
            num_threads=num_threads,
        )
    if kernel == "screen_level":
        return call_with_threads(
            fpp.diagnose_screen_level,
            inputs["u_sfc"],
            inputs["v_sfc"],
            inputs["q_sfc"],
            inputs["geopot_sfc"],
            extras["f290k"],
            extras["f292k"],
            inputs["sp"],
            extras["f005"],
            extras["f01"],
            extras["f002"],
            extras["f001"],
            extras["f001"],
            extras["f01"],
            extras["qs"],
            chunks=chunks_pt,
            num_threads=num_threads,
        )
    if kernel == "pbl_height":
        return call_with_threads(
            fpp.diagnose_pbl_height,
            inputs["u"],
            inputs["v"],
            inputs["temp"],
            inputs["q"],
            inputs["geopot"],
            auto_stream=stream_kw if auto_slab is not None else None,
            num_threads=num_threads,
        )
    if kernel == "visibility":
        return call_with_threads(
            fpp.diagnose_visibility,
            inputs["pres_full"],
            inputs["temp"],
            inputs["ql"],
            inputs["qi"],
            inputs["qr"],
            inputs["qs"],
            chunks=chunks_pt,
            num_threads=num_threads,
        )
    if kernel == "cloud_cover":
        return call_with_threads(
            fpp.diagnose_cloud_cover,
            inputs["pres_half"],
            inputs["pneb"],
            auto_stream=stream_kw if auto_slab is not None else None,
            num_threads=num_threads,
        )
    if kernel == "aerosol_optics_550nm":
        p_in = extras["primary_da"] if auto_slab is True else inputs["pres_full"]
        return call_with_threads(
            fpp.diagnose_aerosol_optics_550nm,
            p_in,
            inputs["pdelp"],
            inputs["temp"],
            inputs["q"],
            species=extras["species"],
            chunks=chunks_lat,
            num_threads=num_threads,
        )
    if kernel == "cape_cin":
        p_in = extras["primary_da"] if auto_slab is True else inputs["pres_full"]
        return call_with_threads(
            fpp.diagnose_cape_cin,
            p_in,
            inputs["pres_half"],
            inputs["temp"],
            inputs["q"],
            chunks=chunks_lat,
            num_threads=num_threads,
        )
    if kernel == "lightning":
        return call_with_threads(
            fpp.diagnose_lightning,
            inputs["pres_full"],
            inputs["pres_half"],
            inputs["geopot_half"],
            inputs["geopot"],
            inputs["temp"],
            extras["zeros_3d"],
            extras["zeros_3d"],
            extras["zeros_h"],
            extras["zeros_h"],
            extras["ones_2d"],
            extras["f500_2d"],
            extras["ldcum"],
            extras["ldland"],
            extras["kcbot"],
            extras["kctop"],
            auto_stream=stream_kw if auto_slab is not None else None,
            num_threads=num_threads,
        )
    if kernel == "sso_drag":
        p_in = extras["primary_da"] if auto_slab is True else inputs["pres_full"]
        return call_with_threads(
            fpp.diagnose_sso_drag,
            inputs["pres_half"],
            p_in,
            inputs["geopot"],
            inputs["temp"],
            inputs["u"],
            inputs["v"],
            extras["f150"],
            extras["f05"],
            extras["f02"],
            extras["f002"],
            chunks=chunks_lat,
            num_threads=num_threads,
        )
    if kernel == "eddy_diffusivity":
        u_in = extras["primary_da"] if auto_slab is True else inputs["u"]
        return call_with_threads(
            fpp.diagnose_eddy_diffusivity,
            u_in,
            inputs["v"],
            inputs["temp"],
            inputs["q"],
            inputs["pres_full"],
            inputs["geopot"],
            extras["cptgz"],
            inputs["pres_half"],
            inputs["geopot_half"],
            extras["f005"],
            extras["f01"],
            extras["f10"],
            extras["f1e4"],
            extras["f10"],
            k_inv=extras["k_int"],
            k_cbase=extras["k_int"],
            k_ctop=extras["k_int"],
            pbl_type=extras["pbl_type"],
            chunks=chunks_lat,
            num_threads=num_threads,
        )
    if kernel == "cos_sza":
        return call_with_threads(
            fpp.diagnose_cos_sza,
            extras["sin_lat_2d"],
            inputs["lon_rad_2d"],
            sin_decl=0.2,
            cos_decl=0.98,
            solar_time_rad=0.0,
            chunks=chunks_pt,
            num_threads=num_threads,
        )
    if kernel == "blending_wind":
        u_in = extras["primary_da"] if auto_slab is True else inputs["u"]
        return call_with_threads(
            fpp.diagnose_blending_wind,
            u_in,
            inputs["v"],
            inputs["geopot"],
            extras["pbl_h"],
            chunks=chunks_lat,
            num_threads=num_threads,
        )
    if kernel == "cloud_satadj":
        p_in = extras["primary_da"] if auto_slab is True else inputs["pres_full"]
        return call_with_threads(
            fpp.diagnose_cloud_satadj,
            p_in,
            inputs["pres_half"],
            inputs["temp"],
            inputs["q"],
            inputs["pneb"],
            inputs["ql"],
            inputs["qi"],
            chunks=chunks_lat,
            num_threads=num_threads,
        )
    if kernel == "surface_energy_balance":
        p0_in = extras["primary_da"] if auto_slab is True else extras["f290k_t"]
        t_in = extras["t_3d_da"] if auto_slab is True else extras["t_3d"]
        tile_dim_kw = "tile" if auto_slab is True else None
        return call_with_threads(
            fpp.diagnose_surface_energy_balance,
            p0_in,
            t_in,
            extras["f001_t"],
            extras["f1e3_t"],
            extras["f10_t"],
            extras["f10_t"],
            extras["ones_t"],
            extras["ones_t"],
            extras["f200_t"],
            extras["frti"],
            extras["t_3d"],
            extras["f5_t"],
            extras["f300_2d"],
            inputs["temp_sfc"],
            extras["f098_2d"],
            extras["ones_2d"],
            extras["f290k_2d"],
            extras["ones_2d"],
            extras["f001_2d"],
            tile_dim=tile_dim_kw,
            chunks=chunks_lat,
            num_threads=num_threads,
        )
    if kernel == "eqsam4clim":
        return call_with_threads(
            fpp.diagnose_eqsam4clim,
            inputs["pres_full"],
            inputs["temp"],
            extras["rh"],
            nh4=extras["ion"],
            na=extras["ion"],
            so4=extras["ion"],
            no3=extras["ion"],
            cl=extras["ion"],
            chunks=chunks_pt,
            num_threads=num_threads,
        )
    if kernel == "aerosol_dry_dep":
        return call_with_threads(
            fpp.diagnose_aerosol_dry_deposition_velocity,
            extras["season_we"],
            extras["veg_zh"],
            extras["f1800"],
            extras["f2e7"],
            extras["f18"],
            extras["f005"],
            extras["f03"],
            inputs["temp_sfc"],
            extras["f12"],
            chunks=chunks_pt,
            num_threads=num_threads,
        )
    if kernel == "ac_cloud_model":
        dp_in = extras["primary_da"] if auto_slab is True else inputs["pdelp"]
        return call_with_threads(
            fpp.diagnose_ac_cloud_model,
            dp_in,
            inputs["pneb"],
            inputs["qi"],
            inputs["ql"],
            inputs["pr"],
            inputs["pres_full"],
            inputs["temp"],
            chunks=chunks_lat,
            num_threads=num_threads,
        )
    if kernel == "mcica_clouds":
        pneb_in = extras["primary_da"] if auto_slab is True else inputs["pneb"]
        return call_with_threads(
            fpp.diagnose_mcica_clouds,
            pneb_in,
            inputs["ql"],
            inputs["qi"],
            inputs["qs"],
            extras["pneb_h"],
            extras["ql_h"],
            inputs["lat_rad_2d"],
            inputs["lon_rad_2d"],
            extras["f05_3d"],
            inputs["temp"],
            inputs["pres_full"],
            nx_loc=12,
            chunks=chunks_lat,
            num_threads=num_threads,
        )
    if kernel == "hydrometeor_visibility":
        return call_with_threads(
            fpp.diagnose_hydrometeor_visibility,
            extras["rho"],
            inputs["qr"],
            inputs["qi"],
            inputs["qs"],
            inputs["qg"],
            chunks=chunks_pt,
            num_threads=num_threads,
        )
    if kernel == "dprecips_xfu":
        chunks_dp = "auto" if auto_slab is True else min(4, nlev)
        return call_with_threads(
            fpp.diagnose_dprecips_xfu,
            extras["codes"],
            axis=0,
            chunks=chunks_dp,
            num_threads=num_threads,
        )
    if kernel == "upper_level_edr":
        u_in = extras["primary_da"] if auto_slab is True else inputs["u"]
        return call_with_threads(
            fpp.diagnose_upper_level_edr,
            u_in,
            inputs["v"],
            inputs["tud"],
            inputs["tvd"],
            inputs["ugw"],
            inputs["vgw"],
            inputs["dcu"],
            chunks=chunks_lat,
            num_threads=num_threads,
        )
    raise ValueError(f"Unknown physics kernel: {kernel!r}")


def run_kernel_once(
    kernel: str,
    inputs: dict[str, Any],
    *,
    extras: dict[str, Any] | None = None,
    num_threads: int | None = None,
    auto_slab: bool | None = None,
) -> Any:
    """Dispatch one FullPos kernel execution by registered name."""
    eff_name = KERNEL_ALIASES.get(kernel, kernel)
    spec = KERNEL_BY_NAME.get(eff_name)
    if spec is None:
        raise ValueError(f"Unknown kernel: {kernel!r}")
    eff_extras = (
        extras if extras is not None else prepare_kernel_inputs(eff_name, inputs)
    )
    if spec.group == "vertical":
        return _run_vertical_kernel(
            eff_name, inputs, eff_extras, num_threads=num_threads, auto_slab=auto_slab
        )
    if spec.group == "physics":
        return _run_physics_kernel(
            eff_name, inputs, eff_extras, num_threads=num_threads, auto_slab=auto_slab
        )
    return _run_horizontal_spectral_ocean_kernel(
        eff_name, inputs, eff_extras, num_threads=num_threads, auto_slab=auto_slab
    )
