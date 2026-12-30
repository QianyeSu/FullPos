from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path
from typing import Any

_NATIVE_LIB_STEMS = (
    "transi_dp",
    "trans_dp",
    "fiat",
    "parkind_dp",
    "parkind_sp",
)
_WINDOWS_EXTERNAL_RUNTIME_LIBRARY_CANDIDATES = {
    # MSYS2 packages typically ship the OpenBLAS runtime as libopenblas.dll.
    # Keep openblas.dll as a fallback for other toolchain layouts.
    "openblas.dll": ("openblas.dll", "libopenblas.dll"),
    "libgfortran-5.dll": ("libgfortran-5.dll",),
    "libgomp-1.dll": ("libgomp-1.dll",),
    "libstdc++-6.dll": ("libstdc++-6.dll",),
    "libwinpthread-1.dll": ("libwinpthread-1.dll",),
    "libgcc_s_seh-1.dll": ("libgcc_s_seh-1.dll",),
}


def native_runtime_dir() -> Path:
    """Return the platform-specific directory containing native runtime libraries."""
    prefix = native_prefix()
    if sys.platform == "win32":
        return prefix / "bin"
    return prefix / "lib"


def native_prefix() -> Path:
    """Return the active native ECTRANS/FIAT runtime prefix.

    Resolution order is:

    1. ``FULLPOS_NATIVE_PREFIX`` for explicit local overrides.
    2. The wheel-bundled ``fullpos/_native`` prefix when present.
    3. The prefix recorded by Meson at build time.
    4. The source-tree development prefix.
    """
    override = os.environ.get("FULLPOS_NATIVE_PREFIX")
    if override:
        return Path(override)
    bundled = _bundled_native_prefix()
    if bundled is not None:
        return bundled
    configured = _configured_native_prefix()
    if configured:
        return configured
    root = Path(__file__).resolve().parents[2]
    return root / "extern" / "fullpos" / "local"


def native_library_names() -> tuple[str, ...]:
    """Return native library filenames required by the package runtime."""
    return native_library_names_for_platform()


def native_library_status() -> dict[str, bool]:
    """Return whether each required native library exists in the runtime directory."""
    directory = native_runtime_dir()
    return {name: (directory / name).exists() for name in native_library_names()}


def external_runtime_library_names() -> tuple[str, ...]:
    """Return external toolchain runtime libraries checked by diagnostics."""
    if sys.platform == "win32":
        return tuple(_WINDOWS_EXTERNAL_RUNTIME_LIBRARY_CANDIDATES)
    # Linux/macOS names are toolchain-dependent; keep this explicit until those builds exist.
    return ()


def external_runtime_library_status() -> dict[str, str | None]:
    """Return discovered paths for external runtime libraries."""
    if sys.platform != "win32":
        return {}
    status: dict[str, str | None] = {}
    for (
        canonical_name,
        candidates,
    ) in _WINDOWS_EXTERNAL_RUNTIME_LIBRARY_CANDIDATES.items():
        path = None
        for candidate in candidates:
            path = _find_runtime_library(candidate)
            if path is not None:
                break
        status[canonical_name] = path
    return status


_ADDED_RUNTIME_DIRS: set[str] = set()
_DLL_DIR_HANDLES: list[object] = []
_NATIVE_MODULE: Any = None


def add_native_runtime_dir() -> None:
    """Add the native runtime directory to Windows DLL search paths when needed."""
    if sys.platform != "win32" or not hasattr(os, "add_dll_directory"):
        return
    directory = native_runtime_dir()
    key = str(directory)
    if key in _ADDED_RUNTIME_DIRS:
        return
    if directory.exists():
        _DLL_DIR_HANDLES.append(os.add_dll_directory(key))
        _ADDED_RUNTIME_DIRS.add(key)


def get_native_module() -> Any:
    """Return the cached ``fullpos._fullpos_rs`` native extension module."""
    global _NATIVE_MODULE
    if _NATIVE_MODULE is None:
        add_native_runtime_dir()
        from . import _fullpos_rs

        _NATIVE_MODULE = _fullpos_rs
    return _NATIVE_MODULE


def load_native_fn(name: str) -> Any:
    """Load and return the named symbol from ``fullpos._fullpos_rs``."""
    return getattr(get_native_module(), name)


def native_runtime_info() -> dict:
    """Return runtime path and native library availability diagnostics."""
    prefix = native_prefix()
    directory = native_runtime_dir()
    libraries = native_library_status()
    external_libraries = external_runtime_library_status()
    return {
        "native_runtime_platform": sys.platform,
        "native_prefix": str(prefix),
        "native_prefix_exists": prefix.exists(),
        "native_runtime_dir": str(directory),
        "native_runtime_dir_exists": directory.exists(),
        "required_native_libraries": libraries,
        "required_native_libraries_present": all(libraries.values()),
        "external_runtime_libraries": external_libraries,
        "external_runtime_libraries_present": all(
            path is not None for path in external_libraries.values()
        ),
    }


def _configured_native_prefix() -> Path | None:
    try:
        from ._build_config import NATIVE_PREFIX
    except Exception:
        return None
    if not NATIVE_PREFIX:
        return None
    return Path(_normalize_configured_path(NATIVE_PREFIX))


def _bundled_native_prefix() -> Path | None:
    prefix = Path(__file__).resolve().parent / "_native"
    directory = prefix / ("bin" if sys.platform == "win32" else "lib")
    if not directory.exists():
        return None
    if any((directory / name).exists() for name in native_library_names_for_platform()):
        return prefix
    return None


def _normalize_configured_path(path: str) -> str:
    # Meson-python currently writes Windows paths into a generated Python string.
    # If backslashes were not escaped, sequences such as \f become control chars.
    return str(path).replace("\x0c", "\\f")


def _find_runtime_library(name: str) -> str | None:
    for directory in _runtime_search_dirs():
        candidate = directory / name
        if candidate.exists():
            return str(candidate)
    found = shutil.which(name)
    if found is not None:
        return found
    for directory in _path_entries():
        candidate = directory / name
        if candidate.exists():
            return str(candidate)
    return None


def _path_entries() -> list[Path]:
    entries = [
        Path(entry) for entry in os.environ.get("PATH", "").split(os.pathsep) if entry
    ]
    if sys.platform == "win32":
        entries.append(Path(sys.prefix) / "Library" / "bin")
    return entries


def _runtime_search_dirs() -> list[Path]:
    package_dir = Path(__file__).resolve().parent
    site_dir = package_dir.parent
    candidates = [
        native_runtime_dir(),
        package_dir / ".libs",
        package_dir / ".dylibs",
        site_dir / "fullpos.libs",
        site_dir / "fullpos.dylibs",
    ]
    seen: set[Path] = set()
    out: list[Path] = []
    for candidate in candidates:
        resolved = candidate.resolve() if candidate.exists() else candidate
        if resolved not in seen:
            seen.add(resolved)
            out.append(candidate)
    return out


def native_library_names_for_platform() -> tuple[str, ...]:
    """Return native library filenames for the current platform without path lookup."""
    if sys.platform == "win32":
        return tuple(f"lib{name}.dll" for name in _NATIVE_LIB_STEMS)
    if sys.platform == "darwin":
        return tuple(f"lib{name}.dylib" for name in _NATIVE_LIB_STEMS)
    return tuple(f"lib{name}.so" for name in _NATIVE_LIB_STEMS)
