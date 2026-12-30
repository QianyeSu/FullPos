from __future__ import annotations

import platform
import sys
from collections.abc import Callable
from functools import lru_cache
from importlib.metadata import PackageNotFoundError, version as _package_version

import numpy as np

from . import __version__
from .regridder import Regridder
from .spectral import native_backend_status
from .vertical import vertical_capabilities

_ECOSYSTEM_PACKAGES: tuple[str, ...] = (
    "xarray",
    "dask",
    "zarr",
    "gribx",
    "scipy",
    "netCDF4",
    "h5netcdf",
    "pint",
    "pint-xarray",
)


@lru_cache(maxsize=4)
def _cached_installed_package_versions(
    lookup_fn: Callable[[str], str],
) -> tuple[tuple[str, str | None], ...]:
    versions: list[tuple[str, str | None]] = []
    for pkg in _ECOSYSTEM_PACKAGES:
        try:
            versions.append((pkg, lookup_fn(pkg)))
        except PackageNotFoundError:
            versions.append((pkg, None))
    return tuple(versions)


def _installed_package_versions() -> dict[str, str | None]:
    """Return installed versions for key ecosystem packages without importing them."""
    return dict(_cached_installed_package_versions(_package_version))


def backend_info() -> dict:
    """Return runtime diagnostics for the active fullpos backend."""

    info: dict[str, object] = {
        "fullpos": __version__,
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "numpy": np.__version__,
        "packages": _installed_package_versions(),
    }
    info.update(native_backend_status())
    return info


def capabilities() -> dict:
    """Return a compact status summary for the current public feature set."""

    info = backend_info()
    return {
        "backend": info["backend"],
        "spectral": {
            "regrid": "native",
            "fit": "native",
            "synthesis": "native",
            "helmholtz_decomposition": "native",
            "streamfunction_velocity_potential": "native",
            "fpuv2kp": "native",
            "spectral_norms": "native",
            "kinetic_energy_spectrum": "native",
        },
        "filtering": {
            "spectral_filter": "native",
            "generic_spectral_filter": "native",
            "cesaro_summation_filter": "native",
            "bandpass_spectral_filter": "native",
            "filter_matrix_io": "native",
        },
        "horizontal": {
            "regular_gaussian": "native",
            "reduced_gaussian": "native_special_cases",
            "requires_spectral_regrid_before_user_level_interpolation": True,
        },
        "vertical": vertical_capabilities(),
        "runtime": info,
    }


def doctor() -> dict:
    """Run lightweight runtime checks for the required native backend."""

    info = backend_info()
    standalone = bool(info.get("standalone")) and bool(info.get("native_available"))
    standalone_note = (
        "standalone Pure-Rust extension (no external native libraries required)"
    )
    checks = [
        _check(
            "native prefix exists",
            standalone or bool(info["native_prefix_exists"]),
            info["native_prefix"]
            if info["native_prefix_exists"]
            else (standalone_note if standalone else info["native_prefix"]),
        ),
        _check(
            "native module importable",
            bool(info["native_available"]),
            info.get("import_error"),
        ),
        _check(
            "native runtime directory exists",
            standalone or bool(info["native_runtime_dir_exists"]),
            info["native_runtime_dir"]
            if info["native_runtime_dir_exists"]
            else (standalone_note if standalone else info["native_runtime_dir"]),
        ),
        _check(
            "required native libraries present",
            standalone or bool(info["required_native_libraries_present"]),
            standalone_note if standalone else _missing_libraries(info),
        ),
        _check(
            "external runtime libraries present",
            standalone or bool(info["external_runtime_libraries_present"]),
            standalone_note if standalone else _missing_external_libraries(info),
        ),
    ]
    checks.append(_native_smoke_check())
    info.update(native_backend_status())
    ok = all(check["ok"] for check in checks)
    return {"ok": ok, "backend_info": info, "checks": checks}


def _native_smoke_check() -> dict:
    try:
        values = np.ones((8, 16), dtype=np.float32)
        out = Regridder("N4", "N4", chunk_size=1).regrid_values(values)
        ok = out.shape == (8, 16) and bool(np.isfinite(out).all())
        detail = f"shape={out.shape}, finite={bool(np.isfinite(out).all())}"
    except Exception as exc:
        ok = False
        detail = f"{type(exc).__name__}: {exc}"
    return _check("native smoke regrid N4 -> N4", ok, detail)


def _missing_libraries(info: dict) -> str:
    missing = [
        name
        for name, present in info.get("required_native_libraries", {}).items()
        if not present
    ]
    if not missing:
        return "all required native libraries present"
    return "missing: " + ", ".join(missing)


def _missing_external_libraries(info: dict) -> str:
    libraries = info.get("external_runtime_libraries", {})
    if not libraries:
        return "no external runtime library list for this platform yet"
    missing = [name for name, path in libraries.items() if path is None]
    if not missing:
        return "all external runtime libraries found"
    return "missing: " + ", ".join(missing)


def _check(name: str, ok: bool, detail=None) -> dict:
    return {"name": name, "ok": bool(ok), "detail": detail}
