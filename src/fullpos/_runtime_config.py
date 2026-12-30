"""Process-wide runtime configuration and cache management for ``fullpos``.

All imports at module top level are pure Python stdlib so ``import fullpos``
remains lightweight and never eagerly loads ``_fullpos_rs`` or array libraries.
"""

from __future__ import annotations

import math
import numbers
import re
import sys
import threading
from collections.abc import Mapping
from dataclasses import asdict, dataclass, fields, replace as dc_replace
from typing import Any

_MEM_SPEC_RE = re.compile(r"^\s*([0-9]+(?:\.[0-9]+)?)\s*([a-zA-Z]*)\s*$")
_MEM_UNITS: dict[str, int] = {
    "": 1,
    "b": 1,
    "k": 1024,
    "kb": 1024,
    "kib": 1024,
    "m": 1024**2,
    "mb": 1024**2,
    "mib": 1024**2,
    "g": 1024**3,
    "gb": 1024**3,
    "gib": 1024**3,
    "t": 1024**4,
    "tb": 1024**4,
    "tib": 1024**4,
}
_RUNTIME_CONFIG_LOCK = threading.RLock()


def parse_memory_size_bytes(raw: Any, *, name: str = "bytes") -> int:
    """Parse an integer byte count or memory size string (e.g. ``'512MB'``, ``'2GiB'``)."""
    if isinstance(raw, bool):
        raise ValueError(
            f"{name} must be a positive byte count or memory size string, got {raw!r}"
        )
    if isinstance(raw, numbers.Integral):
        out = int(raw)
        if out <= 0:
            raise ValueError(f"{name} must be >= 1, got {raw!r}")
        return out
    if isinstance(raw, str):
        trimmed = raw.strip()
        if not trimmed:
            raise ValueError(f"{name} string must not be empty")
        match = _MEM_SPEC_RE.match(trimmed)
        if match is None:
            raise ValueError(f"invalid memory size specification for {name}: {raw!r}")
        val = float(match.group(1))
        unit = match.group(2).lower()
        mult = _MEM_UNITS.get(unit)
        if mult is None:
            raise ValueError(f"unsupported unit {unit!r} in {name}={raw!r}")
        out = int(val * mult)
        if out <= 0:
            raise ValueError(f"{name} must be >= 1, got {raw!r}")
        return out
    raise ValueError(
        f"{name} must be an integer or memory size string, got {type(raw).__name__!r}"
    )


@dataclass(frozen=True, slots=True)
class RuntimeConfig:
    """Snapshot of all 57 runtime-tunable parameters in ``fullpos-core``."""

    # --- Plan & thread-pool LRU cache limits ---
    spectral_plan_cache_size: int = 4
    lam_plan_cache_size: int = 4
    healpix_spectral_cache_size: int = 4
    stretched_filter_cache_size: int = 8
    horizontal_plan_cache_size: int = 8
    fe_plan_cache_size: int = 4
    nabla_plan_cache_size: int = 4
    healpix_coord_cache_size: int = 4
    thread_pool_cache_size: int = 8
    spectral_cache_max_bytes: int = 2 * 1024 * 1024 * 1024
    horizontal_cache_max_bytes: int = 1024 * 1024 * 1024

    # --- Spectral scratch & algorithm limits ---
    fourier_scratch_bytes: int = 384 * 1024 * 1024
    max_fields_per_chunk: int = 32
    schmidt_tier3_max_trunc: int = 800

    # --- Parallel & cache tile sizes ---
    vertical_tile_cols: int = 256
    stream_tile_cols: int = 256
    rh_tile_cols: int = 256
    strided_tile_cols: int = 128
    apache_strided_tile_cols: int = 64
    weather_sub_tile_cols: int = 64
    gust_chunk_size: int = 4096
    ftinv_lat_tile: int = 4
    legendre_setup_lat_tile: int = 32
    schmidt_point_tile: int = 16
    lam_row_tile: int = 4
    horizontal_target_tile_size: int = 4096
    fe_target_tile_size: int = 4096
    fe_build_tile_size: int = 1024
    voronoi_target_tile_size: int = 4096
    nabla_tile_size: int = 4096
    gridbox_target_tile_size: int = 4096
    fct_l1_subtile: int = 64
    vector_tile_size: int = 2048
    cgrid_tile_pts: int = 2048

    # --- Numerical tolerances, iteration caps & physical guards ---
    cape_t_min: float = 150.0
    cape_t_max: float = 400.0
    cape_q_min: float = 1.0e-7
    cape_q_max: float = 1.0 - 1.0e-7
    cape_min_deriv: float = 1000.0
    saturation_q_max: float = 0.5
    top_pressure_pa: float = 0.1
    fe_epsilon: float = 1.0e-15
    fe_max_epsilon_attempts: int = 10
    fe_quad_newton_max_iters: int = 12
    mir_351_tol_rad: float = 2.0e-6 * (math.pi / 180.0)
    conservative_max_iters: int = 4096
    schmidt_pole_tol_deg: float = 1.0e-11
    schmidt_pole_cos_tol: float = 1.0e-12
    nabla_pole_tol_rad: float = 1.0e-7
    area_lat_tol: float = 1.0e-11
    area_lon_tol: float = 1.0e-11
    area_seam_tol: float = 1.0e-9
    knn_distance_tolerance_m: float = 1.0
    weno_eps: float = 1.0e-6
    healpix_polar_zero_trim_eps: float = 1.0e-300
    unit_stretch_tol: float = 100.0 * sys.float_info.epsilon
    weight_prune_epsilon: float = 1.0e-10

    def to_dict(self) -> dict[str, int | float]:
        """Return a plain dictionary representation of all configuration fields."""
        return asdict(self)

    def replace(self, /, **changes: Any) -> RuntimeConfig:
        """Return a copy of this configuration with selected fields replaced."""
        return dc_replace(self, **changes)


_DEFAULT_RUNTIME_CONFIG = RuntimeConfig()
_RUNTIME_FIELDS = {f.name: f for f in fields(RuntimeConfig)}
_INT_FIELD_NAMES = frozenset(
    name
    for name, val in _DEFAULT_RUNTIME_CONFIG.to_dict().items()
    if isinstance(val, int) and not isinstance(val, bool)
)
_FLOAT_FIELD_NAMES = frozenset(_RUNTIME_FIELDS) - _INT_FIELD_NAMES
_MEM_BYTE_FIELD_NAMES = frozenset(
    {"fourier_scratch_bytes", "spectral_cache_max_bytes", "horizontal_cache_max_bytes"}
)


def _normalize_runtime_updates(
    config: RuntimeConfig | Mapping[str, Any] | None,
    kwargs: Mapping[str, Any],
) -> dict[str, int | float]:
    merged: dict[str, Any] = {}
    if config is not None:
        if isinstance(config, RuntimeConfig):
            merged.update(config.to_dict())
        elif isinstance(config, Mapping):
            unknown = set(config) - set(_RUNTIME_FIELDS)
            if unknown:
                raise ValueError(f"Unknown RuntimeConfig field(s): {sorted(unknown)}")
            merged.update(config)
        else:
            raise TypeError(
                f"config must be a RuntimeConfig, Mapping, or None; got {type(config).__name__!r}"
            )
    if kwargs:
        unknown_kw = set(kwargs) - set(_RUNTIME_FIELDS)
        if unknown_kw:
            raise ValueError(f"Unknown RuntimeConfig field(s): {sorted(unknown_kw)}")
        merged.update(kwargs)

    out: dict[str, int | float] = {}
    for key, val in merged.items():
        if val is None or (isinstance(val, str) and val.strip().lower() == "auto"):
            out[key] = getattr(_DEFAULT_RUNTIME_CONFIG, key)
        elif key in _INT_FIELD_NAMES:
            if key in _MEM_BYTE_FIELD_NAMES and isinstance(val, str):
                out[key] = parse_memory_size_bytes(val, name=key)
            elif isinstance(val, bool) or not isinstance(val, numbers.Integral):
                raise ValueError(f"RuntimeConfig.{key} must be an integer, got {val!r}")
            else:
                out[key] = int(val)
        else:
            if isinstance(val, bool) or not isinstance(val, numbers.Real):
                raise ValueError(
                    f"RuntimeConfig.{key} must be a finite real number, got {val!r}"
                )
            fval = float(val)
            if not math.isfinite(fval):
                raise ValueError(f"RuntimeConfig.{key} must be finite, got {val!r}")
            out[key] = fval
    return out


def _runtime_config_from_mapping(raw: Mapping[str, Any]) -> RuntimeConfig:
    kwargs: dict[str, Any] = dict(raw)
    return RuntimeConfig(**kwargs)


def get_runtime_config() -> RuntimeConfig:
    """Return a snapshot of the active process-wide :class:`RuntimeConfig`."""
    from .native import add_native_runtime_dir

    add_native_runtime_dir()
    from . import _fullpos_rs

    return _runtime_config_from_mapping(_fullpos_rs.get_runtime_config())


def set_runtime_config(
    config: RuntimeConfig | Mapping[str, Any] | None = None,
    **kwargs: Any,
) -> RuntimeConfig:
    """Apply runtime configuration updates and return the resulting :class:`RuntimeConfig`.

    Accepts a :class:`RuntimeConfig`, a mapping of field overrides, and/or
    keyword arguments. Passing ``"auto"`` or ``None`` for any field resets that
    field to its calibrated default. Memory size strings such as ``"512MB"``
    are accepted for ``fourier_scratch_bytes``, ``spectral_cache_max_bytes``,
    and ``horizontal_cache_max_bytes``.
    """
    updates = _normalize_runtime_updates(config, kwargs)
    from .native import add_native_runtime_dir

    add_native_runtime_dir()
    from . import _fullpos_rs

    return _runtime_config_from_mapping(_fullpos_rs.set_runtime_config(updates))


def reset_runtime_config() -> RuntimeConfig:
    """Restore all runtime configuration parameters to their calibrated defaults."""
    from .native import add_native_runtime_dir

    add_native_runtime_dir()
    from . import _fullpos_rs

    return _runtime_config_from_mapping(_fullpos_rs.reset_runtime_config())


class runtime_config:
    """Nestable, thread-safe context manager scoping :func:`set_runtime_config`.

    Guarded by a re-entrant lock (:class:`threading.RLock`) so nested blocks on
    the same thread compose cleanly and the previous snapshot is always restored
    on exit, even when an exception is raised.
    """

    __slots__ = ("_prev_stack", "_updates")

    def __init__(
        self,
        config: RuntimeConfig | Mapping[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        self._updates = _normalize_runtime_updates(config, kwargs)
        self._prev_stack: list[RuntimeConfig] = []

    def __enter__(self) -> RuntimeConfig:
        _RUNTIME_CONFIG_LOCK.acquire()
        try:
            prev = get_runtime_config()
            updated = set_runtime_config(self._updates)
            self._prev_stack.append(prev)
            return updated
        except BaseException:
            _RUNTIME_CONFIG_LOCK.release()
            raise

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        try:
            if self._prev_stack:
                prev = self._prev_stack.pop()
                set_runtime_config(prev)
        finally:
            _RUNTIME_CONFIG_LOCK.release()


def clear_caches(*, include_thread_pools: bool = False) -> None:
    """Clear cached native horizontal/spectral plans (and optionally Rayon thread pools)."""
    from .native import add_native_runtime_dir

    add_native_runtime_dir()
    from . import _fullpos_rs

    _fullpos_rs.clear_caches(include_thread_pools=bool(include_thread_pools))
    from .grids import clear_grid_caches

    clear_grid_caches()


def cached_memory_bytes() -> dict[str, int]:
    """Return estimated cached memory footprints (in bytes) across Rust plan caches."""
    from .native import add_native_runtime_dir

    add_native_runtime_dir()
    from . import _fullpos_rs

    fn = getattr(_fullpos_rs, "cached_memory_bytes", None)
    if fn is None:
        return {"spectral_bytes": 0, "horizontal_bytes": 0, "total_bytes": 0}
    return {str(k): int(v) for k, v in fn().items()}


__all__ = [
    "RuntimeConfig",
    "cached_memory_bytes",
    "clear_caches",
    "get_runtime_config",
    "parse_memory_size_bytes",
    "reset_runtime_config",
    "runtime_config",
    "set_runtime_config",
]
