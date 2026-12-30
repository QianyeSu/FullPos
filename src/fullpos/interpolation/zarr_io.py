"""Cloud-native Zarr v3 and Icechunk out-of-core streaming regridding bridge.

Provides chunk-aligned, bounded-memory streaming regridding across all
``FullPos`` grid families and ``Regridder`` methods (including ``.fpw``
read-only ``mmap`` weights, 3D Cartesian ``vector_pairs``, and optional
per-chunk ``vertical_fn`` post-processing).

Optional dependencies (``zarr``, ``icechunk``, ``dask``) are imported strictly
on demand so importing ``fullpos`` or resolving symbols via PEP 562 never
triggers eager heavy imports.
"""

from __future__ import annotations

import contextlib
import errno
import html
import importlib.util
import math
import os
import re
import shutil
import stat
import sys
import tempfile
import uuid
import warnings
from collections.abc import Callable, Iterator, Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, overload

import numpy as np

from .._grid_utils import (
    _referenced_grid_mapping_names,
    _strip_grid_mapping_coords,
    is_grid_mapping_coord,
)
from .._resource_budget import (
    active_num_threads,
    coerce_planner_policy,
    get_active_resource_budget,
    resolve_budget_value,
    resolve_planner_policy_dict,
    resolve_slab_chunk_size,
    resource_budget,
    scoped_threads,
    unwrap_memory_estimate,
)
from .._xarray_compat import (
    import_xarray,
    is_dask_array,
    is_dask_xarray,
    is_dataarray,
    is_dataset,
    is_xarray,
)
from ..grids import parse_grid
from ..metadata import (
    append_history,
    clear_grid_grib_attrs,
    format_regrid_history,
    infer_source_grid,
    resolve_source_grid,
    update_target_grid_attrs,
)

if TYPE_CHECKING:
    import xarray as xr

    from .regridder import Regridder


_DEFAULT_STREAM_BATCH_SIZE = 64
_UNSET = object()
_MEM_SPEC_RE = re.compile(r"^\s*([0-9]+(?:\.[0-9]+)?)\s*([a-zA-Z]*)\s*$")
_STALE_ZARR_ENCODING_KEYS: frozenset[str] = frozenset(
    {
        "chunks",
        "preferred_chunks",
        "shards",
        "source",
        "original_shape",
    }
)
_PROTECTED_VERTICAL_DIMS: frozenset[str] = frozenset(
    {
        "hybrid",
        "model_level",
        "ml",
        "lev",
        "ilev",
        "level",
        "eta",
        "pressure",
        "plev",
        "isobaricInPa",
        "isobaricInhPa",
        "height",
        "altitude",
        "z",
        "z_t",
        "z_l",
        "deptht",
        "depthu",
        "depthv",
        "depthw",
        "depth",
        "depth_w",
        "olevel",
        "s_rho",
        "s_w",
        "sigma",
        "isopycnal",
        "sigma_theta",
        "rho",
        "vertical",
        "vert",
    }
)
_VERTICAL_STANDARD_NAMES: frozenset[str] = frozenset(
    {
        "atmosphere_hybrid_sigma_pressure_coordinate",
        "depth",
        "ocean_s_coordinate",
        "sea_water_sigma_theta",
    }
)


def _is_vertical_dim(src_ds: xr.Dataset, dim: str) -> bool:
    """Return ``True`` if ``dim`` is a vertical axis that ``vertical_fn`` must receive whole."""
    if dim in _PROTECTED_VERTICAL_DIMS:
        return True
    if dim in src_ds.coords:
        attrs = src_ds.coords[dim].attrs
        if str(attrs.get("axis", "")).upper() == "Z":
            return True
        if str(attrs.get("positive", "")).lower() in ("down", "up"):
            return True
        if "formula_terms" in attrs:
            return True
        if str(attrs.get("standard_name", "")).lower() in _VERTICAL_STANDARD_NAMES:
            return True
    return False


_CACHED_RS_PLANNER = None


def _import_rs_planner():
    """Import ``fullpos._fullpos_rs`` lazily so PEP 562 module imports stay light."""
    global _CACHED_RS_PLANNER
    if _CACHED_RS_PLANNER is not None:
        return _CACHED_RS_PLANNER
    from .. import _fullpos_rs

    _CACHED_RS_PLANNER = _fullpos_rs
    return _fullpos_rs


def _probe_live_memory() -> dict[str, Any]:
    """Internal live memory probe hook (patchable in tests)."""
    return dict(_import_rs_planner().probe_system_memory())


def _probe_rust_cache_bytes() -> int:
    """Return live Rust spectral/horizontal cache footprint in bytes, or 0 if unavailable."""
    try:
        rs_planner = _import_rs_planner()
    except ImportError:
        return 0
    cached_fn = getattr(rs_planner, "cached_memory_bytes", None)
    if cached_fn is None:
        return 0
    try:
        info = cached_fn()
        if isinstance(info, Mapping):
            return max(0, int(info.get("total_bytes", 0) or 0))
    except Exception:
        return 0
    return 0


def _read_rayon_env_threads() -> int | None:
    raw = os.environ.get("RAYON_NUM_THREADS")
    if raw is None:
        return None
    trimmed = raw.strip()
    if not trimmed:
        return None
    try:
        parsed = int(trimmed)
    except ValueError:
        return None
    return parsed if parsed > 0 else None


@contextlib.contextmanager
def _plan_execution_context(
    plan: StreamRegridPlan | None,
    num_threads: int | None = None,
    *,
    single_process: bool = True,
) -> Iterator[None]:
    """Apply ``plan`` budget/vertical-chunk/thread limits for streaming execution.

    Standalone single-process callers apply ``plan.single_process_rayon_threads``
    (recovering all allocated logical CPUs when ``plan.num_workers > 1`` without
    an external worker pool) while honoring explicit ``num_threads``, active outer
    ``scoped_threads`` / ``resource_budget``, ``FULLPOS_NUM_THREADS``, and
    ``RAYON_NUM_THREADS``. Multi-process callers (``single_process=False``) apply
    ``plan.rayon_threads_per_worker``.
    """
    caller_threads = active_num_threads(num_threads)
    if plan is None:
        with scoped_threads(caller_threads):
            yield
        return
    if caller_threads is not None:
        eff_threads = caller_threads
    elif single_process:
        plan_threads = int(
            getattr(plan, "single_process_rayon_threads", None)
            or plan.rayon_threads_per_worker
        )
        rayon_env = _read_rayon_env_threads()
        eff_threads = max(
            1,
            min(plan_threads, rayon_env) if rayon_env is not None else plan_threads,
        )
    else:
        eff_threads = max(1, int(plan.rayon_threads_per_worker))
    with resource_budget(plan), scoped_threads(eff_threads):
        yield


def _step_rss_governor(
    rs_planner: Any,
    plan: StreamRegridPlan,
    *,
    cur_batch: list[int],
    align_chunks: list[int],
    outer_shape: list[int],
    baseline_rss: int,
    current_rss: int,
    available_bytes: int,
    cur_est_ws: int,
    allow_coalesce: bool,
    pareto_cap: int | None,
    step_start: int,
) -> list[int] | None:
    """Invoke ``adjust_batch_window`` and record non-hold adjustments on ``plan``."""
    plan_policy = coerce_planner_policy(getattr(plan, "policy", None))
    adj = rs_planner.adjust_batch_window(
        cur_batch,
        align_chunks,
        outer_shape,
        baseline_rss,
        current_rss,
        available_bytes,
        int(plan.budget_bytes),
        cur_est_ws,
        allow_coalesce,
        pareto_cap,
        int(plan.num_workers),
        int(plan.extra_private_bytes),
        int(plan.shared_mmap_bytes),
        policy=None if plan_policy is None else plan_policy.to_dict(),
    )
    if adj["action"] != "hold":
        plan.governor_history.append({"step_start": step_start, **adj})
        return [max(1, int(x)) for x in adj["next_batch"]]
    return None


def probe_system_memory() -> dict[str, Any]:
    """Probe OS, cgroup v1/v2, HPC scheduler memory limits, and live process RSS.

    Returns
    -------
    dict
        Dictionary with keys ``total_bytes``, ``available_bytes``,
        ``process_rss_bytes``, ``cgroup_limit_bytes``, ``cgroup_usage_bytes``,
        ``scheduler_limit_bytes``, ``logical_cpus``, and ``probe_source``.
    """
    return _probe_live_memory()


def _parse_max_mem_bytes(
    max_mem: int | float | str | None,
    *,
    available_bytes: int | None = None,
) -> int | None:
    """Normalize ``max_mem`` (``"auto"``, bytes, fraction, or size string) into bytes."""
    if max_mem is None:
        return None
    if isinstance(max_mem, bool):
        raise ValueError(
            f"max_mem must be 'auto', positive bytes, fraction, or size string, got {max_mem!r}"
        )
    if isinstance(max_mem, str):
        raw = max_mem.strip()
        if not raw:
            raise ValueError("max_mem string must not be empty")
        if raw.lower() == "auto":
            return None
        match = _MEM_SPEC_RE.match(raw)
        if match is None:
            raise ValueError(f"invalid max_mem specification: {max_mem!r}")
        val = float(match.group(1))
        unit = match.group(2).lower()
        mult_map = {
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
        if unit not in mult_map:
            raise ValueError(f"unsupported max_mem unit {unit!r} in {max_mem!r}")
        out = int(val * mult_map[unit])
        if out <= 0:
            raise ValueError(f"max_mem must be positive, got {max_mem!r}")
        return out
    if isinstance(max_mem, (int, np.integer)):
        out = int(max_mem)
        if out <= 0:
            raise ValueError(f"max_mem must be positive, got {max_mem!r}")
        return out
    if isinstance(max_mem, (float, np.floating)):
        fval = float(max_mem)
        if not math.isfinite(fval) or fval <= 0.0:
            raise ValueError(f"max_mem must be finite and positive, got {max_mem!r}")
        if fval <= 1.0:
            avail = (
                int(_probe_live_memory()["available_bytes"])
                if available_bytes is None
                else int(available_bytes)
            )
            return max(1, int(avail * fval))
        return max(1, int(fval))
    raise TypeError(f"unsupported max_mem type: {type(max_mem).__name__}")


def _parse_stream_batch_size(batch_size: int | str | None) -> int | None:
    """Normalize ``batch_size`` (``'auto'`` / ``None`` -> dynamic, else positive int)."""
    if batch_size is None:
        return None
    if isinstance(batch_size, str):
        if batch_size.strip().lower() == "auto":
            return None
        raise ValueError(
            f"batch_size must be 'auto' or a positive integer, got {batch_size!r}"
        )
    if isinstance(batch_size, bool) or int(batch_size) <= 0:
        raise ValueError(
            f"batch_size must be 'auto' or a positive integer, got {batch_size!r}"
        )
    return int(batch_size)


def _parse_positive_int_opt(val: int | None, name: str) -> int | None:
    if val is None:
        return None
    if isinstance(val, bool) or not isinstance(val, (int, np.integer)) or int(val) <= 0:
        raise ValueError(f"{name} must be a positive integer, got {val!r}")
    return int(val)


def _parse_nonneg_int(val: int, name: str) -> int:
    if isinstance(val, bool) or not isinstance(val, (int, np.integer)) or int(val) < 0:
        raise ValueError(f"{name} must be a non-negative integer, got {val!r}")
    return int(val)


def _extract_source_outer_chunks(
    src_ds: xr.Dataset,
    stream_dims: tuple[str, ...],
    candidates: Sequence[str],
) -> list[int] | None:
    """Inspect source Zarr/Dask outer chunk sizes without reading data."""
    if not stream_dims:
        return None
    best_chunks: dict[str, int] | None = None
    best_hits = 0

    for name in list(candidates) + [n for n in src_ds.data_vars if n not in candidates]:
        if name not in src_ds.data_vars:
            continue
        da = src_ds[name]
        dim_map: dict[str, int] = {}
        chunksizes = getattr(da, "chunksizes", None) if is_dask_xarray(da) else None
        if chunksizes:
            for d, cs in chunksizes.items():
                if cs:
                    dim_map[str(d)] = max(1, int(cs[0]))
        else:
            enc_chunks = da.encoding.get("preferred_chunks") or da.encoding.get(
                "chunks"
            )
            if isinstance(enc_chunks, Mapping):
                for d, c in enc_chunks.items():
                    if c is not None and int(c) > 0:
                        dim_map[str(d)] = int(c)
            elif isinstance(enc_chunks, (tuple, list)) and len(enc_chunks) == da.ndim:
                for d, c in zip(da.dims, enc_chunks, strict=False):
                    if c is not None and int(c) > 0:
                        dim_map[str(d)] = int(c)
        hits = sum(1 for d in stream_dims if d in dim_map)
        if hits > best_hits:
            best_hits = hits
            best_chunks = dim_map
            if hits == len(stream_dims):
                break

    if not best_chunks or best_hits == 0:
        return None
    return [
        min(int(src_ds.sizes[d]), best_chunks.get(d, max(1, int(src_ds.sizes[d]))))
        if int(src_ds.sizes[d]) > 0
        else 1
        for d in stream_dims
    ]


def _fmt_bytes(val: int) -> str:
    if val >= 1024**3:
        return f"{val / (1024**3):.2f} GiB ({val:,} B)"
    if val >= 1024**2:
        return f"{val / (1024**2):.2f} MiB ({val:,} B)"
    if val >= 1024:
        return f"{val / 1024:.1f} KiB ({val:,} B)"
    return f"{val} B"


def _render_plan_html_card(title: str, rows: list[tuple[str, str]]) -> str:
    tr_html = "".join(
        f"<tr><th style='text-align:left;padding:4px 8px;'>{html.escape(k)}</th>"
        f"<td style='padding:4px 8px;'>{v}</td></tr>"
        for k, v in rows
    )
    return (
        "<div style='font-family:sans-serif;border:1px solid #d0d7de;"
        "border-radius:6px;padding:8px;display:inline-block;'>"
        f"<strong>{html.escape(title)}</strong>"
        f"<table style='border-collapse:collapse;margin-top:6px;'>{tr_html}</table>"
        "</div>"
    )


def _is_auto_chunk(raw: Any) -> bool:
    """Return ``True`` for the string sentinel ``"auto"`` (case/whitespace-insensitive)."""
    return isinstance(raw, str) and raw.strip().lower() == "auto"


def _normalize_chunks_spec(chunks: Any) -> Any:
    """Normalize ``chunks="auto"`` / per-dim ``"auto"`` entries to planner-owned sizing.

    ``"auto"`` (whole spec) becomes ``None``; ``{"time": "auto"}`` entries are dropped so
    those dims stay auto-sized within budget. A mapping that only contained ``"auto"``
    entries collapses to ``None``.
    """
    if isinstance(chunks, str):
        if _is_auto_chunk(chunks):
            return None
        raise ValueError(f"invalid chunks specification: {chunks!r}")
    if isinstance(chunks, Mapping) and any(_is_auto_chunk(v) for v in chunks.values()):
        kept = {k: v for k, v in chunks.items() if not _is_auto_chunk(v)}
        return kept or None
    return chunks


def _coerce_dim_chunk_val(
    raw: Any, dim_size: int, *, dim_name: str | None = None
) -> int:
    if raw in (-1, None) or _is_auto_chunk(raw):
        return max(1, int(dim_size))
    if isinstance(raw, bool) or int(raw) <= 0:
        label = f" for dim {dim_name!r}" if dim_name is not None else ""
        raise ValueError(f"chunk size{label} must be positive or -1, got {raw!r}")
    val = int(raw)
    return max(1, min(val, int(dim_size)) if dim_size > 0 else val)


def _resolve_chunk_tuple(
    raw_chunks: tuple[Any, ...],
    shape: tuple[int, ...],
    *,
    check_split: bool = False,
) -> tuple[list[int], bool]:
    out: list[int] = []
    has_split = False
    for raw, sz in zip(raw_chunks, shape, strict=False):
        c = _coerce_dim_chunk_val(raw, sz)
        if check_split and sz > 0 and c < int(sz):
            has_split = True
        out.append(c)
    return out, has_split


def _resolve_target_chunk_spec(
    chunks: Any,
    stream_dims: tuple[str, ...],
    stream_shape: tuple[int, ...],
    target_dims: tuple[str, ...],
    target_shape: tuple[int, ...],
    *,
    explicit_batch_size: int | None = None,
) -> tuple[list[int] | None, list[int] | None, int | None, bool]:
    """Split user ``chunks`` into `(target_outer, target_horiz, int_chunks, dim0_inherited)`."""
    if chunks is None:
        return None, None, None, False
    if isinstance(chunks, bool):
        raise ValueError(f"chunks must not be a bool, got {chunks!r}")
    chunks = _normalize_chunks_spec(chunks)
    if chunks is None:
        return None, None, None, False
    if isinstance(chunks, (int, np.integer)):
        c_int = int(chunks)
        if c_int <= 0:
            raise ValueError(f"chunks must be positive, got {chunks!r}")
        return None, None, c_int, False
    if isinstance(chunks, Mapping):
        outer_out: list[int] | None = None
        dim0_inherited = False
        if any(d in chunks for d in stream_dims):
            outer_out = []
            for idx, (d, sz) in enumerate(zip(stream_dims, stream_shape, strict=False)):
                if d in chunks:
                    c = _coerce_dim_chunk_val(chunks[d], sz, dim_name=d)
                elif idx == 0 and explicit_batch_size is not None:
                    c = (
                        min(explicit_batch_size, int(sz))
                        if sz > 0
                        else explicit_batch_size
                    )
                    dim0_inherited = True
                elif explicit_batch_size is None:
                    # Omitted outer dims remain auto-sized within budget.
                    c = 0
                else:
                    c = max(1, int(sz))
                outer_out.append(max(0, c))
        horiz_out: list[int] | None = None
        if any(d in chunks for d in target_dims):
            cand_horiz: list[int] = []
            has_split = False
            for d, sz in zip(target_dims, target_shape, strict=False):
                c = (
                    _coerce_dim_chunk_val(chunks[d], sz, dim_name=d)
                    if d in chunks
                    else max(1, int(sz))
                )
                if sz > 0 and c < int(sz):
                    has_split = True
                cand_horiz.append(max(1, c))
            if has_split:
                horiz_out = cand_horiz
        return outer_out, horiz_out, None, dim0_inherited
    if isinstance(chunks, tuple):
        if len(chunks) == len(stream_dims):
            outer_t, _ = _resolve_chunk_tuple(chunks, stream_shape)
            return outer_t, None, None, False
        if len(chunks) == len(stream_dims) + len(target_dims):
            outer_t, _ = _resolve_chunk_tuple(chunks[: len(stream_dims)], stream_shape)
            horiz_t, has_split = _resolve_chunk_tuple(
                chunks[len(stream_dims) :], target_shape, check_split=True
            )
            return outer_t, (horiz_t if has_split else None), None, False
        raise ValueError(
            f"chunks tuple length {len(chunks)} does not match outer dims {stream_dims}"
        )
    raise TypeError(f"unsupported chunks specification: {type(chunks).__name__}")


@dataclass
class StreamRegridPlan:
    """Inspectable Rust-core out-of-core streaming and rechunking execution plan.

    Produced by :func:`plan_stream_regrid` with zero output store writes; captures
    the OS/cgroup memory probe, swap-safe ``budget_bytes``, selected execution
    ``strategy`` (``"direct_single_pass"``, ``"zarr_v3_sharded"``, or
    ``"two_stage_temp_store"``), aligned batch/read/write/shard chunk geometry, and
    recommended ``num_workers`` x ``rayon_threads_per_worker`` concurrency.
    """

    probe_source: str
    total_bytes: int
    available_bytes: int
    process_rss_bytes: int
    budget_bytes: int
    logical_cpus: int
    strategy: str
    batch_sizes: dict[str, int]
    read_chunks: dict[str, int]
    write_chunks: dict[str, int]
    shard_chunks: dict[str, int] | None
    temp_stages: list[dict[str, Any]]
    estimated_working_set_bytes: int
    total_io_ops: int
    pareto_cap_bytes: int = 0
    per_plane_bytes: int = 0
    governor_history: list[dict[str, Any]] = field(default_factory=list)
    num_workers: int = 1
    rayon_threads_per_worker: int = 1
    single_process_rayon_threads: int = 1
    prefetch_buffers: int = 1
    extra_private_bytes: int = 0
    shared_mmap_bytes: int = 0
    rust_cache_bytes: int = 0
    vertical_chunk_levels: int | None = None
    clamp_low_ram: bool = True
    oversubscribed: bool = False
    warnings: list[str] = field(default_factory=list)
    policy: Any = None
    _exec_source: Any = field(default=None, repr=False)
    _exec_kwargs: dict[str, Any] = field(default_factory=dict, repr=False)

    def execute(
        self,
        output_store: Any = _UNSET,
        **overrides: Any,
    ) -> xr.DataArray | xr.Dataset:
        """Execute this bound plan via :func:`stream_regrid`, optionally overriding ``output_store`` or options."""
        if self._exec_source is None:
            raise RuntimeError("StreamRegridPlan is not bound to a source object")
        kw = dict(self._exec_kwargs)
        if output_store is not _UNSET:
            kw["output_store"] = output_store
        kw.update(overrides)
        return stream_regrid(self._exec_source, **kw)

    def __repr__(self) -> str:
        return (
            f"StreamRegridPlan(strategy={self.strategy!r}, "
            f"probe_source={self.probe_source!r}, "
            f"available_bytes={self.available_bytes}, "
            f"budget_bytes={self.budget_bytes}, "
            f"num_workers={self.num_workers}, "
            f"rayon_threads_per_worker={self.rayon_threads_per_worker}, "
            f"batch_sizes={self.batch_sizes!r}, "
            f"read_chunks={self.read_chunks!r}, "
            f"write_chunks={self.write_chunks!r}, "
            f"shard_chunks={self.shard_chunks!r}, "
            f"temp_stages={len(self.temp_stages)}, "
            f"estimated_working_set_bytes={self.estimated_working_set_bytes}, "
            f"total_io_ops={self.total_io_ops})"
        )

    def _repr_html_(self) -> str:
        rows = [
            ("Strategy", f"<code>{html.escape(self.strategy)}</code>"),
            ("Memory Probe", f"<code>{html.escape(self.probe_source)}</code>"),
            ("Available RAM", html.escape(_fmt_bytes(self.available_bytes))),
            ("Working-Set Budget", html.escape(_fmt_bytes(self.budget_bytes))),
            (
                "Est. Working Set",
                html.escape(_fmt_bytes(self.estimated_working_set_bytes)),
            ),
            ("Logical CPUs", str(self.logical_cpus)),
            (
                "Workers x Rayon Threads",
                f"{self.num_workers} x {self.rayon_threads_per_worker}",
            ),
            ("Batch Sizes", f"<code>{html.escape(repr(self.batch_sizes))}</code>"),
            ("Read Chunks", f"<code>{html.escape(repr(self.read_chunks))}</code>"),
            ("Write Chunks", f"<code>{html.escape(repr(self.write_chunks))}</code>"),
            ("Shard Chunks", f"<code>{html.escape(repr(self.shard_chunks))}</code>"),
            ("Temp Stages", str(len(self.temp_stages))),
            ("Estimated I/O Ops", f"{self.total_io_ops:,}"),
        ]
        return _render_plan_html_card("FullPos StreamRegridPlan", rows)


def configure_worker_env(env_map: Mapping[str, str]) -> None:
    """Apply ``env_map`` (``RAYON_NUM_THREADS``, ``OMP_NUM_THREADS``, etc.) inside a spawned worker."""
    for key, val in env_map.items():
        os.environ[str(key)] = str(val)


@dataclass(frozen=True, slots=True)
class CooperativeLedgerSnapshot:
    """Snapshot of active cooperative reservations on the current host."""

    ledger_dir: Path
    active_leases: int
    reserved_bytes: int
    reserved_cpus: int
    cleaned_stale: int = 0


_MAX_LEASE_RESERVED_BYTES = 1 << 50  # 1 PiB sanity cap per host ledger
_MAX_LEASE_RESERVED_CPUS = 1 << 20  # 1M CPUs sanity cap per host ledger


def _posix_geteuid() -> int | None:
    if sys.platform == "win32":
        return None
    geteuid = getattr(os, "geteuid", None)
    if geteuid is None:
        return None
    return int(geteuid())


def _is_junction(path: Path) -> bool:
    isjunction = getattr(os.path, "isjunction", None)
    if isjunction is None:
        return False
    try:
        return bool(isjunction(path))
    except OSError:
        return False


def _is_sole_member_user_private_group(uid: int, gid: int) -> bool:
    if sys.platform == "win32":
        return False
    import grp
    import pwd

    try:
        pw = pwd.getpwuid(uid)
        gr = grp.getgrgid(gid)
    except (KeyError, OSError):
        return False
    return (
        pw.pw_gid == gid
        and gr.gr_name == pw.pw_name
        and all(member == pw.pw_name for member in gr.gr_mem)
    )


_POSIX_DIR_FD_SUPPORTED: bool = (
    hasattr(os, "O_DIRECTORY")
    and os.open in os.supports_dir_fd
    and os.unlink in os.supports_dir_fd
    and os.stat in os.supports_dir_fd
    and os.listdir in os.supports_fd
)


def _supports_posix_dir_fd() -> bool:
    return sys.platform != "win32" and _POSIX_DIR_FD_SUPPORTED


def _is_safe_xdg_runtime_dir(path: Path, uid: int) -> bool:
    try:
        st = os.lstat(path)
    except OSError:
        return False
    if stat.S_ISLNK(st.st_mode) or not stat.S_ISDIR(st.st_mode):
        return False
    if st.st_uid != uid:
        return False
    if stat.S_IMODE(st.st_mode) != 0o700:
        return False
    return os.access(path, os.W_OK | os.X_OK)


def default_cooperative_ledger_dir(
    ledger_dir: str | os.PathLike[str] | None = None,
) -> Path:
    """Resolve the cooperative host-lease directory.

    Explicit ``ledger_dir`` arguments and ``FULLPOS_HOST_LEDGER_DIR`` overrides are
    honored as provided and validated before use (must be a real directory—not a
    symlink or Windows junction—owned by the effective user on POSIX, with
    owner-only write access or a sole-member user private group under
    ``umask 0002``). Otherwise, on POSIX the default directory is scoped by
    effective UID (preferring a user-owned ``0700`` ``XDG_RUNTIME_DIR``, then
    ``/dev/shm/fullpos_host_ledger_<uid>`` on Linux, or
    ``<tempdir>/fullpos_host_ledger_<uid>``).
    """
    if ledger_dir is not None:
        return Path(ledger_dir)
    env_dir = os.environ.get("FULLPOS_HOST_LEDGER_DIR", "").strip()
    if env_dir:
        return Path(env_dir)
    uid = _posix_geteuid()
    dir_name = (
        f"fullpos_host_ledger_{uid}" if uid is not None else "fullpos_host_ledger"
    )
    if uid is not None:
        xdg_dir = os.environ.get("XDG_RUNTIME_DIR", "").strip()
        if xdg_dir:
            xdg_path = Path(xdg_dir)
            if _is_safe_xdg_runtime_dir(xdg_path, uid):
                return xdg_path / dir_name
    if (
        sys.platform.startswith("linux")
        and Path("/dev/shm").is_dir()
        and os.access("/dev/shm", os.W_OK)
    ):
        return Path("/dev/shm") / dir_name
    return Path(tempfile.gettempdir()) / dir_name


def _validate_ledger_dir_stat(ledger_dir: Path, st: os.stat_result) -> str | None:
    if stat.S_ISLNK(st.st_mode) or not stat.S_ISDIR(st.st_mode):
        return (
            f"Cooperative ledger path {ledger_dir} must be a real directory, "
            "not a symlink, junction, or file."
        )
    uid = _posix_geteuid()
    if uid is not None:
        if st.st_uid != uid:
            return f"Cooperative ledger directory {ledger_dir} is owned by UID {st.st_uid}, expected {uid}."
        if st.st_mode & stat.S_IWOTH:
            return (
                f"Cooperative ledger directory {ledger_dir} has unsafe group/world-writable "
                f"permissions ({oct(stat.S_IMODE(st.st_mode))}); expected owner-only write access."
            )
        if (st.st_mode & stat.S_IWGRP) and not _is_sole_member_user_private_group(
            uid, st.st_gid
        ):
            return (
                f"Cooperative ledger directory {ledger_dir} has unsafe group/world-writable "
                f"permissions ({oct(stat.S_IMODE(st.st_mode))}); expected owner-only write access "
                "(or a sole-member user private group)."
            )
    return None


def _open_validated_ledger_dir_fd(
    ledger_dir: Path,
    *,
    create: bool,
    warn: bool = True,
) -> int | None:
    """Open and ``fstat``-validate ``ledger_dir`` with ``O_RDONLY | O_DIRECTORY | O_NOFOLLOW``.

    Returns an open directory file descriptor pinned to the validated inode so
    subsequent ``os.listdir`` / ``os.stat`` / ``os.open`` / ``os.unlink`` calls
    cannot race with parent-directory swaps.
    """
    if _is_junction(ledger_dir):
        reason = (
            f"Cooperative ledger path {ledger_dir} must be a real directory, "
            "not a symlink, junction, or file."
        )
        if create:
            raise PermissionError(reason)
        if warn:
            warnings.warn(
                f"Skipping untrusted cooperative ledger directory: {reason}",
                UserWarning,
                stacklevel=3,
            )
        return None

    dir_flags = (
        os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0)
    )
    try:
        dir_fd = os.open(ledger_dir, dir_flags)
    except FileNotFoundError:
        if not create:
            return None
        try:
            ledger_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
            dir_fd = os.open(ledger_dir, dir_flags)
        except OSError as exc:
            raise PermissionError(
                f"Cannot create or open cooperative ledger directory {ledger_dir}: {exc}"
            ) from exc
    except OSError as exc:
        if exc.errno in (errno.ELOOP, errno.ENOTDIR) or isinstance(
            exc, NotADirectoryError
        ):
            reason = (
                f"Cooperative ledger path {ledger_dir} must be a real directory, "
                "not a symlink, junction, or file."
            )
        else:
            reason = f"Cannot inspect cooperative ledger directory {ledger_dir}: {exc}"
        if create:
            raise PermissionError(reason) from exc
        if warn:
            warnings.warn(
                f"Skipping untrusted cooperative ledger directory: {reason}",
                UserWarning,
                stacklevel=3,
            )
        return None

    try:
        st = os.fstat(dir_fd)
    except OSError as exc:
        os.close(dir_fd)
        if create:
            raise PermissionError(
                f"Cannot inspect cooperative ledger directory {ledger_dir}: {exc}"
            ) from exc
        if warn:
            warnings.warn(
                f"Skipping unreadable cooperative ledger directory {ledger_dir}: {exc}",
                UserWarning,
                stacklevel=3,
            )
        return None

    dir_reason = _validate_ledger_dir_stat(ledger_dir, st)
    if dir_reason is not None:
        os.close(dir_fd)
        if create:
            raise PermissionError(dir_reason)
        if warn:
            warnings.warn(
                f"Skipping untrusted cooperative ledger directory: {dir_reason}",
                UserWarning,
                stacklevel=3,
            )
        return None
    return dir_fd


def _validate_cooperative_ledger_dir(ledger_dir: Path, *, create: bool) -> bool:
    """Validate (and optionally create with ``0700``) a cooperative ledger directory.

    On POSIX, verifies that ``ledger_dir`` is a real directory (not a symlink),
    owned by ``os.geteuid()``, and not world-writable or shared-group-writable
    (group write is permitted only for a sole-member user private group under
    ``umask 0002``). On Windows (Python 3.12+), also rejects NTFS junctions via
    ``os.path.isjunction``. When ``create=True``, raises :class:`PermissionError`
    if the directory is untrusted or cannot be created; when ``create=False``,
    emits a :class:`UserWarning` and returns ``False`` so callers skip the
    untrusted directory safely.
    """
    if _is_junction(ledger_dir):
        reason: str | None = (
            f"Cooperative ledger path {ledger_dir} must be a real directory, "
            "not a symlink, junction, or file."
        )
        if create:
            raise PermissionError(reason)
        warnings.warn(
            f"Skipping untrusted cooperative ledger directory: {reason}",
            UserWarning,
            stacklevel=3,
        )
        return False

    try:
        st = os.lstat(ledger_dir)
    except FileNotFoundError:
        if not create:
            return False
        try:
            ledger_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
            st = os.lstat(ledger_dir)
        except OSError as exc:
            raise PermissionError(
                f"Cannot create or inspect cooperative ledger directory {ledger_dir}: {exc}"
            ) from exc
        if _is_junction(ledger_dir):
            raise PermissionError(
                f"Cooperative ledger path {ledger_dir} must be a real directory, "
                "not a symlink, junction, or file."
            ) from None
    except OSError as exc:
        if create:
            raise PermissionError(
                f"Cannot inspect cooperative ledger directory {ledger_dir}: {exc}"
            ) from exc
        warnings.warn(
            f"Skipping unreadable cooperative ledger directory {ledger_dir}: {exc}",
            UserWarning,
            stacklevel=3,
        )
        return False

    reason = _validate_ledger_dir_stat(ledger_dir, st)
    if reason is not None:
        if create:
            raise PermissionError(reason)
        warnings.warn(
            f"Skipping untrusted cooperative ledger directory: {reason}",
            UserWarning,
            stacklevel=3,
        )
        return False
    return True


def _try_lock_fd_nb(fd: int) -> bool:
    if sys.platform == "win32":
        import msvcrt

        try:
            os.lseek(fd, 0, os.SEEK_SET)
            msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
            return True
        except OSError:
            return False
    import fcntl

    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return True
    except OSError:
        return False


def _unlock_fd(fd: int) -> None:
    if sys.platform == "win32":
        import msvcrt

        try:
            os.lseek(fd, 0, os.SEEK_SET)
            msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
        except OSError:
            pass
        return
    import fcntl

    try:
        fcntl.flock(fd, fcntl.LOCK_UN)
    except OSError:
        pass


_LEASE_NAME_RE = re.compile(r"^lease\.(\d+)\.(\d+)\.(\d+)\.[0-9a-f]+\.lock$")


class CooperativeHostLease:
    """Cross-platform OS file-lock lease for multi-process host RAM/CPU accounting.

    Uses ``fcntl.flock`` on POSIX and ``msvcrt.locking`` on Windows so the kernel
    automatically releases the lease even if the owning process terminates abnormally.
    """

    def __init__(
        self,
        *,
        reserved_bytes: int = 0,
        workers: int = 1,
        threads_per_worker: int = 1,
        ledger_dir: str | os.PathLike[str] | None = None,
    ) -> None:
        self.reserved_bytes = _parse_nonneg_int(reserved_bytes, "reserved_bytes")
        self.workers = _parse_positive_int_opt(workers, "workers") or 1
        self.threads_per_worker = (
            _parse_positive_int_opt(threads_per_worker, "threads_per_worker") or 1
        )
        self.reserved_cpus = self.workers * self.threads_per_worker
        self.pid = os.getpid()
        self.ledger_dir = default_cooperative_ledger_dir(ledger_dir)
        token = uuid.uuid4().hex[:12]
        self.path = self.ledger_dir / (
            f"lease.{self.pid}.{self.reserved_bytes}.{self.reserved_cpus}.{token}.lock"
        )
        self._fd: int | None = None
        self.acquire()

    def acquire(self) -> CooperativeHostLease:
        """Acquire the OS-backed non-blocking exclusive lease file.

        Validates ``self.ledger_dir`` ownership/permissions on POSIX (creating it
        with mode ``0o700`` when missing) and creates the lease file exclusively
        with ``O_CREAT | O_EXCL | O_RDWR`` (plus ``O_NOFOLLOW`` on POSIX) and
        mode ``0o600``.
        """
        if self._fd is not None:
            return self
        flags = os.O_CREAT | os.O_EXCL | os.O_RDWR
        if sys.platform != "win32":
            flags |= getattr(os, "O_NOFOLLOW", 0)
        dir_fd: int | None = None
        if _supports_posix_dir_fd():
            dir_fd = _open_validated_ledger_dir_fd(self.ledger_dir, create=True)
            assert dir_fd is not None
            try:
                fd = os.open(self.path.name, flags, 0o600, dir_fd=dir_fd)
            except BaseException:
                os.close(dir_fd)
                raise
        else:
            _validate_cooperative_ledger_dir(self.ledger_dir, create=True)
            fd = os.open(self.path, flags, 0o600)
        try:
            st = os.fstat(fd)
            if not stat.S_ISREG(st.st_mode):
                raise PermissionError(
                    f"Cooperative lease path {self.path} is not a regular file."
                )
            uid = _posix_geteuid()
            if uid is not None and st.st_uid != uid:
                raise PermissionError(
                    f"Cooperative lease file {self.path} is owned by UID {st.st_uid}, expected {uid}."
                )
            payload = (
                f"pid={self.pid}\n"
                f"reserved_bytes={self.reserved_bytes}\n"
                f"reserved_cpus={self.reserved_cpus}\n"
            ).encode("ascii")
            if sys.platform == "win32":
                os.lseek(fd, 0, os.SEEK_SET)
                os.write(fd, payload)
                os.lseek(fd, 0, os.SEEK_SET)
            if not _try_lock_fd_nb(fd):
                raise RuntimeError(f"failed to lock cooperative lease file {self.path}")
            if sys.platform != "win32":
                os.write(fd, payload)
            self._fd = fd
        except BaseException:
            os.close(fd)
            try:
                if dir_fd is not None:
                    os.unlink(self.path.name, dir_fd=dir_fd)
                else:
                    self.path.unlink(missing_ok=True)
            except OSError:
                pass
            raise
        finally:
            if dir_fd is not None:
                try:
                    os.close(dir_fd)
                except OSError:
                    pass
        return self

    def release(self) -> None:
        """Release the OS lock and remove the lease file."""
        fd = self._fd
        self._fd = None
        if fd is not None:
            try:
                _unlock_fd(fd)
            finally:
                try:
                    os.close(fd)
                except OSError:
                    pass
            if _supports_posix_dir_fd():
                dir_fd = _open_validated_ledger_dir_fd(
                    self.ledger_dir, create=False, warn=False
                )
                if dir_fd is not None:
                    try:
                        os.unlink(self.path.name, dir_fd=dir_fd)
                    except OSError:
                        pass
                    finally:
                        try:
                            os.close(dir_fd)
                        except OSError:
                            pass
            else:
                try:
                    self.path.unlink(missing_ok=True)
                except OSError:
                    pass

    @property
    def active(self) -> bool:
        return self._fd is not None

    def __enter__(self) -> CooperativeHostLease:
        return self.acquire()

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.release()

    def __del__(self) -> None:
        self.release()


def read_cooperative_ledger(
    ledger_dir: str | os.PathLike[str] | None = None,
    *,
    exclude_path: Path | None = None,
) -> CooperativeLedgerSnapshot:
    """Inspect active host leases and unlink stale lockfiles from crashed processes.

    Validates the ledger directory via ``os.lstat`` (skipping symlinked, wrong-owner,
    or group/world-writable directories on POSIX) and rejects symlinked, non-regular,
    or wrong-owner lease entries using ``O_NOFOLLOW | O_NONBLOCK`` and ``os.fstat``
    even when an explicit ``ledger_dir`` or ``FULLPOS_HOST_LEDGER_DIR`` is provided.

    Attempts a non-blocking exclusive lock on each validated ``lease.<pid>.*.lock``
    file: if the lock succeeds, the owning process is dead and the file is pruned;
    otherwise its bounded reserved bytes and CPUs are tallied into
    :class:`CooperativeLedgerSnapshot`.
    """
    resolved = default_cooperative_ledger_dir(ledger_dir)
    dir_fd: int | None = None
    if _supports_posix_dir_fd():
        dir_fd = _open_validated_ledger_dir_fd(resolved, create=False)
        if dir_fd is None:
            return CooperativeLedgerSnapshot(
                ledger_dir=resolved,
                active_leases=0,
                reserved_bytes=0,
                reserved_cpus=0,
                cleaned_stale=0,
            )
    elif not _validate_cooperative_ledger_dir(resolved, create=False):
        return CooperativeLedgerSnapshot(
            ledger_dir=resolved,
            active_leases=0,
            reserved_bytes=0,
            reserved_cpus=0,
            cleaned_stale=0,
        )
    uid = _posix_geteuid()
    open_flags = os.O_RDWR
    if sys.platform != "win32":
        open_flags |= getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    active = 0
    total_bytes = 0
    total_cpus = 0
    cleaned = 0
    try:
        try:
            if dir_fd is not None:
                entry_names = os.listdir(dir_fd)
            else:
                entry_names = [entry.name for entry in resolved.iterdir()]
        except OSError:
            entry_names = []
        for entry_name in entry_names:
            m = _LEASE_NAME_RE.match(entry_name)
            if m is None:
                continue
            entry = resolved / entry_name
            if exclude_path is not None and entry == exclude_path:
                continue
            raw_bytes_str = m.group(2)
            raw_cpus_str = m.group(3)
            if len(raw_bytes_str) > 20 or len(raw_cpus_str) > 10:
                continue
            res_bytes = int(raw_bytes_str)
            res_cpus = int(raw_cpus_str)
            if (
                res_bytes < 0
                or res_bytes > _MAX_LEASE_RESERVED_BYTES
                or res_cpus < 0
                or res_cpus > _MAX_LEASE_RESERVED_CPUS
            ):
                continue
            try:
                if dir_fd is not None:
                    entry_st = os.stat(entry_name, dir_fd=dir_fd, follow_symlinks=False)
                else:
                    if _is_junction(entry):
                        continue
                    entry_st = os.lstat(entry)
            except OSError:
                continue
            if stat.S_ISLNK(entry_st.st_mode) or not stat.S_ISREG(entry_st.st_mode):
                continue
            if uid is not None and entry_st.st_uid != uid:
                continue
            try:
                if dir_fd is not None:
                    fd = os.open(entry_name, open_flags, dir_fd=dir_fd)
                else:
                    fd = os.open(entry, open_flags)
            except OSError:
                # Cannot open for write lock test (e.g., symlink race with O_NOFOLLOW or Windows open conflict)
                if sys.platform == "win32":
                    active += 1
                    total_bytes = min(
                        total_bytes + res_bytes, _MAX_LEASE_RESERVED_BYTES
                    )
                    total_cpus = min(total_cpus + res_cpus, _MAX_LEASE_RESERVED_CPUS)
                continue
            try:
                st = os.fstat(fd)
                if not stat.S_ISREG(st.st_mode):
                    continue
                if uid is not None and st.st_uid != uid:
                    continue
                if _try_lock_fd_nb(fd):
                    _unlock_fd(fd)
                    os.close(fd)
                    fd = -1
                    try:
                        if dir_fd is not None:
                            os.unlink(entry_name, dir_fd=dir_fd)
                        else:
                            entry.unlink(missing_ok=True)
                    except OSError:
                        pass
                    cleaned += 1
                else:
                    active += 1
                    total_bytes = min(
                        total_bytes + res_bytes, _MAX_LEASE_RESERVED_BYTES
                    )
                    total_cpus = min(total_cpus + res_cpus, _MAX_LEASE_RESERVED_CPUS)
            finally:
                if fd >= 0:
                    try:
                        os.close(fd)
                    except OSError:
                        pass
    finally:
        if dir_fd is not None:
            try:
                os.close(dir_fd)
            except OSError:
                pass
    return CooperativeLedgerSnapshot(
        ledger_dir=resolved,
        active_leases=active,
        reserved_bytes=total_bytes,
        reserved_cpus=total_cpus,
        cleaned_stale=cleaned,
    )


@dataclass(frozen=True, slots=True)
class WorkerPoolPlan:
    """Inspectable multi-worker process and Rayon thread-pool sizing plan.

    Guards against RSS duplication and OS swap on personal machines (``<= 32 GiB``
    RAM clamps ``num_workers = 1`` and caps ``vertical_chunk_levels`` when
    ``clamp_low_ram=True``), prevents ``num_workers * RAYON_NUM_THREADS`` CPU
    oversubscription, and supplies :meth:`env_guard` / :meth:`executor_kwargs` to
    apply thread caps safely before spawning workers.
    """

    probe_source: str
    total_bytes: int
    available_bytes: int
    logical_cpus: int
    num_workers: int
    rayon_threads_per_worker: int
    per_worker_budget_bytes: int
    estimated_total_rss_bytes: int
    vertical_chunk_levels: int | None
    task_count: int | None
    waves: int | None
    oversubscribed: bool
    low_ram_clamped: bool
    env_recommendations: dict[str, str]
    warnings: tuple[str, ...] = ()
    physical_cpus: int = 1
    numa_nodes: int = 1
    numa_aligned: bool = True
    shared_mmap_bytes: int = 0
    prefetch_buffers: int = 1
    storage_chunk_levels: int | None = None
    cooperative_ledger_dir: str | None = None
    ledger_reserved_bytes: int = 0
    ledger_reserved_cpus: int = 0
    clamp_low_ram: bool = True
    policy: Any = None

    def acquire_lease(
        self,
        ledger_dir: str | os.PathLike[str] | None = None,
    ) -> CooperativeHostLease:
        """Acquire a :class:`CooperativeHostLease` reflecting this plan's resource footprint."""
        target_dir = (
            ledger_dir if ledger_dir is not None else self.cooperative_ledger_dir
        )
        return CooperativeHostLease(
            reserved_bytes=self.estimated_total_rss_bytes,
            workers=self.num_workers,
            threads_per_worker=self.rayon_threads_per_worker,
            ledger_dir=target_dir,
        )

    def worker_env(self, base_env: Mapping[str, str] | None = None) -> dict[str, str]:
        """Return an environment mapping with recommended worker/thread caps applied."""
        merged = dict(base_env) if base_env is not None else {}
        merged.update(self.env_recommendations)
        return merged

    def apply_env(self) -> dict[str, str | None]:
        """Apply ``env_recommendations`` to ``os.environ`` and return prior values."""
        previous: dict[str, str | None] = {}
        for key, val in self.env_recommendations.items():
            previous[key] = os.environ.get(key)
            os.environ[key] = val
        return previous

    @contextlib.contextmanager
    def env_guard(self) -> Iterator[WorkerPoolPlan]:
        """Temporarily apply ``env_recommendations`` to ``os.environ`` around worker spawning.

        Ensures spawned ``ProcessPoolExecutor`` children inherit ``RAYON_NUM_THREADS``,
        ``OMP_NUM_THREADS="1"``, and ``OPENBLAS_NUM_THREADS="1"`` before initializing
        native thread pools, then restores prior parent environment values on exit.
        """
        previous = self.apply_env()
        try:
            yield self
        finally:
            for key, old_val in previous.items():
                if old_val is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = old_val

    def executor_kwargs(self, *, mp_context: Any = None) -> dict[str, Any]:
        """Return ``ProcessPoolExecutor`` kwargs enforcing ``spawn`` and thread-cap initialization.

        Defaults to ``multiprocessing.get_context("spawn")`` (never ``fork``, which
        corrupts initialized Rayon pools) with ``initializer=configure_worker_env``.
        """
        if mp_context is None:
            import multiprocessing as mp

            mp_context = mp.get_context("spawn")
        return {
            "max_workers": self.num_workers,
            "mp_context": mp_context,
            "initializer": configure_worker_env,
            "initargs": (dict(self.env_recommendations),),
        }

    def __repr__(self) -> str:
        return (
            f"WorkerPoolPlan(num_workers={self.num_workers}, "
            f"rayon_threads_per_worker={self.rayon_threads_per_worker}, "
            f"per_worker_budget_bytes={self.per_worker_budget_bytes}, "
            f"estimated_total_rss_bytes={self.estimated_total_rss_bytes}, "
            f"vertical_chunk_levels={self.vertical_chunk_levels!r}, "
            f"task_count={self.task_count!r}, waves={self.waves!r}, "
            f"low_ram_clamped={self.low_ram_clamped}, "
            f"oversubscribed={self.oversubscribed})"
        )

    def _repr_html_(self) -> str:
        rows = [
            ("Memory Probe", f"<code>{html.escape(self.probe_source)}</code>"),
            (
                "Workers x Rayon Threads",
                f"{self.num_workers} x {self.rayon_threads_per_worker}",
            ),
            (
                "Per-Worker Budget",
                html.escape(_fmt_bytes(self.per_worker_budget_bytes)),
            ),
            ("Est. Total RSS", html.escape(_fmt_bytes(self.estimated_total_rss_bytes))),
            ("Vertical Chunk Levels", html.escape(repr(self.vertical_chunk_levels))),
            ("Task Count / Waves", f"{self.task_count!r} / {self.waves!r}"),
            ("Low-RAM Clamped", str(self.low_ram_clamped)),
            ("Oversubscribed", str(self.oversubscribed)),
            (
                "Env Recommendations",
                f"<code>{html.escape(repr(self.env_recommendations))}</code>",
            ),
        ]
        return _render_plan_html_card("FullPos WorkerPoolPlan", rows)


def _resolve_cooperative_ledger_arg(
    cooperative_ledger: bool | str | os.PathLike[str] | CooperativeHostLease | None,
    budget: Any = None,
) -> bool | str | os.PathLike[str] | CooperativeHostLease | None:
    if cooperative_ledger is False:
        return None
    if cooperative_ledger is not None:
        return cooperative_ledger
    if budget is not None and budget.cooperative_ledger is not None:
        if budget.cooperative_ledger is False:
            return None
        return budget.cooperative_ledger
    for env_name in ("FULLPOS_COOPERATIVE_LEASES", "SKYBORN_COOPERATIVE_LEASES"):
        raw = os.environ.get(env_name, "").strip().lower()
        if raw in {"1", "true", "yes", "on"}:
            return True
    return None


def _resolve_max_mem_with_budget(
    max_mem: int | float | str | None,
    *,
    available_bytes: int,
    budget: Any = None,
) -> int | None:
    if max_mem is not None and not (
        isinstance(max_mem, str) and max_mem.strip().lower() == "auto"
    ):
        return _parse_max_mem_bytes(max_mem, available_bytes=available_bytes)
    if budget is not None and budget.max_mem is not None:
        return _parse_max_mem_bytes(budget.max_mem, available_bytes=available_bytes)
    env_raw = os.environ.get("FULLPOS_MAX_MEM_BYTES", "").strip()
    if env_raw:
        return _parse_max_mem_bytes(env_raw, available_bytes=available_bytes)
    return None


def plan_worker_pool(
    task_count: int | None = None,
    per_worker_base_bytes: int = 0,
    extra_private_bytes: int | None = None,
    per_task_bytes: int = 0,
    min_worker_budget_bytes: int | None = None,
    max_workers: int | None = None,
    threads_per_worker: int | None = None,
    total_levels: int | None = None,
    per_level_bytes: int | None = None,
    max_mem: int | float | str | None = "auto",
    mem_info_override: Mapping[str, Any] | None = None,
    *,
    shared_mmap_bytes: int | None = None,
    storage_chunk_levels: int | None = None,
    prefetch_buffers: int | None = None,
    prefer_physical_cores: bool | None = None,
    clamp_low_ram: bool | None = None,
    cooperative_ledger: bool
    | str
    | os.PathLike[str]
    | CooperativeHostLease
    | None = None,
    accumulator: Any = None,
    state_bytes: int | None = None,
    per_level_input_bytes: int | None = None,
    tile_scratch_bytes: int | None = None,
    policy: Any = None,
) -> WorkerPoolPlan:
    """Compute a swap-safe multi-process worker pool and Rayon thread-cap plan.

    Probes host/cgroup/HPC scheduler memory and CPU limits, deducts active peer
    reservations when ``cooperative_ledger`` is enabled, extracts per-worker memory
    footprints automatically when ``accumulator`` is passed, and resolves overrides
    with precedence ``explicit param > active resource_budget > env vars > auto-planner``.
    """
    budget = get_active_resource_budget()
    eff_task_count = (
        None
        if task_count is None
        else _parse_positive_int_opt(task_count, "task_count")
    )
    eff_base = (
        0
        if per_worker_base_bytes == 0
        else _parse_nonneg_int(per_worker_base_bytes, "per_worker_base_bytes")
    )
    raw_extra = resolve_budget_value(
        extra_private_bytes, budget, "extra_private_bytes", 0
    )
    eff_extra = (
        0 if raw_extra == 0 else _parse_nonneg_int(raw_extra, "extra_private_bytes")
    )
    raw_shared = resolve_budget_value(shared_mmap_bytes, budget, "shared_mmap_bytes", 0)
    eff_shared_mmap = (
        0 if raw_shared == 0 else _parse_nonneg_int(raw_shared, "shared_mmap_bytes")
    )
    eff_per_task = (
        0
        if per_task_bytes == 0
        else _parse_nonneg_int(per_task_bytes, "per_task_bytes")
    )
    eff_min_budget = (
        None
        if min_worker_budget_bytes is None
        else _parse_positive_int_opt(min_worker_budget_bytes, "min_worker_budget_bytes")
    )
    raw_mw = resolve_budget_value(max_workers, budget, "num_workers")
    eff_max_workers = (
        None if raw_mw is None else _parse_positive_int_opt(raw_mw, "max_workers")
    )
    raw_threads = resolve_budget_value(threads_per_worker, budget, "threads_per_worker")
    eff_threads = (
        None
        if raw_threads is None
        else _parse_positive_int_opt(raw_threads, "threads_per_worker")
    )
    eff_total_levels = (
        None
        if total_levels is None
        else _parse_positive_int_opt(total_levels, "total_levels")
    )
    eff_per_level = (
        None
        if per_level_bytes is None
        else _parse_positive_int_opt(per_level_bytes, "per_level_bytes")
    )
    eff_state_bytes = (
        None if state_bytes is None else _parse_nonneg_int(state_bytes, "state_bytes")
    )
    eff_per_level_input = (
        None
        if per_level_input_bytes is None
        else _parse_nonneg_int(per_level_input_bytes, "per_level_input_bytes")
    )
    eff_tile_scratch = (
        None
        if tile_scratch_bytes is None
        else _parse_nonneg_int(tile_scratch_bytes, "tile_scratch_bytes")
    )
    if accumulator is not None:
        est = unwrap_memory_estimate(accumulator.estimate_memory_bytes(1))
        if eff_state_bytes is None:
            eff_state_bytes = est["state_bytes"]
        if eff_per_level_input is None:
            eff_per_level_input = est["per_level_input_bytes"]
        if eff_tile_scratch is None:
            eff_tile_scratch = est["tile_scratch_bytes"]
        if eff_total_levels is None and est["nlev"] > 0:
            eff_total_levels = est["nlev"]
    if (
        eff_per_level is None
        and eff_per_level_input is not None
        and eff_per_level_input > 0
    ):
        eff_per_level = eff_per_level_input
    raw_sc = resolve_budget_value(storage_chunk_levels, budget, "storage_chunk_levels")
    eff_storage_chunk = (
        None
        if raw_sc is None
        else _parse_positive_int_opt(raw_sc, "storage_chunk_levels")
    )
    raw_prefetch = resolve_budget_value(prefetch_buffers, budget, "prefetch_buffers")
    eff_prefetch = (
        1
        if raw_prefetch is None
        else (_parse_positive_int_opt(raw_prefetch, "prefetch_buffers") or 1)
    )
    eff_prefer_phys = bool(
        resolve_budget_value(
            prefer_physical_cores, budget, "prefer_physical_cores", False
        )
    )
    eff_clamp_low_ram = bool(
        resolve_budget_value(clamp_low_ram, budget, "clamp_low_ram", True)
    )
    policy_obj, policy_dict = resolve_planner_policy_dict(policy, budget)
    eff_ledger = _resolve_cooperative_ledger_arg(cooperative_ledger, budget)

    ledger_dir_str: str | None = None
    ledger_res_bytes = 0
    ledger_res_cpus = 0
    extra_ledger_warnings: list[str] = []
    if eff_ledger not in (None, False):
        live_mem: Any = (
            dict(mem_info_override)
            if mem_info_override is not None
            else _probe_live_memory()
        )
        if isinstance(eff_ledger, CooperativeHostLease):
            snap = read_cooperative_ledger(
                eff_ledger.ledger_dir,
                exclude_path=eff_ledger.path,
            )
        elif eff_ledger is True:
            snap = read_cooperative_ledger(None)
        elif isinstance(eff_ledger, (str, os.PathLike)):
            snap = read_cooperative_ledger(eff_ledger)
        else:
            raise TypeError(
                f"cooperative_ledger must be bool, path, or CooperativeHostLease, got {type(eff_ledger).__name__}"
            )
        ledger_dir_str = str(snap.ledger_dir)
        ledger_res_bytes = snap.reserved_bytes
        ledger_res_cpus = snap.reserved_cpus
        if ledger_res_bytes > 0:
            orig_avail = int(live_mem["available_bytes"])
            if ledger_res_bytes >= orig_avail:
                extra_ledger_warnings.append(
                    f"Cooperative host ledger reservations ({ledger_res_bytes} B) meet or exceed available RAM ({orig_avail} B)."
                )
            live_mem["available_bytes"] = max(1, orig_avail - ledger_res_bytes)
        if ledger_res_cpus > 0:
            orig_lcpu = int(live_mem.get("logical_cpus", 1))
            orig_pcpu = int(live_mem.get("physical_cpus", orig_lcpu))
            live_mem["logical_cpus"] = max(1, orig_lcpu - ledger_res_cpus)
            live_mem["physical_cpus"] = max(
                1,
                min(
                    live_mem["logical_cpus"],
                    orig_pcpu - min(max(0, orig_pcpu - 1), ledger_res_cpus),
                ),
            )
            if (
                "allocation_cpus" in live_mem
                and live_mem["allocation_cpus"] is not None
            ):
                live_mem["allocation_cpus"] = max(
                    1, int(live_mem["allocation_cpus"]) - ledger_res_cpus
                )
    elif mem_info_override is not None:
        live_mem = (
            mem_info_override
            if isinstance(mem_info_override, dict)
            else dict(mem_info_override)
        )
    else:
        live_mem = None

    need_max_mem = (
        (
            max_mem is not None
            and not (isinstance(max_mem, str) and max_mem.strip().lower() == "auto")
        )
        or (budget is not None and budget.max_mem is not None)
        or bool(os.environ.get("FULLPOS_MAX_MEM_BYTES", "").strip())
    )
    if need_max_mem:
        avail_for_parse = (
            int(live_mem["available_bytes"])
            if live_mem is not None
            else int(_probe_live_memory()["available_bytes"])
        )
        explicit_max_mem = _resolve_max_mem_with_budget(
            max_mem,
            available_bytes=avail_for_parse,
            budget=budget,
        )
    else:
        explicit_max_mem = None

    rs_planner = _import_rs_planner()
    raw = rs_planner.plan_worker_pool(
        eff_task_count,
        eff_base,
        eff_extra,
        eff_per_task,
        eff_min_budget,
        eff_max_workers,
        eff_threads,
        eff_total_levels,
        eff_per_level,
        explicit_max_mem,
        live_mem,
        eff_shared_mmap,
        eff_storage_chunk,
        eff_prefetch,
        eff_prefer_phys,
        eff_clamp_low_ram,
        eff_state_bytes,
        eff_per_level_input,
        eff_tile_scratch,
        policy=policy_dict,
    )
    raw_warns = raw["warnings"]
    if extra_ledger_warnings or raw_warns:
        warn_list: tuple[str, ...] = tuple(
            [*extra_ledger_warnings, *(str(w) for w in raw_warns)]
        )
    else:
        warn_list = ()
    oversub = bool(raw["oversubscribed"])
    if oversub:
        for w in warn_list:
            if "Oversubscription" in w or "RAYON_NUM_THREADS" in w:
                warnings.warn(w, UserWarning, stacklevel=2)

    return WorkerPoolPlan(
        probe_source=str(raw["probe_source"]),
        total_bytes=int(raw["total_bytes"]),
        available_bytes=int(raw["available_bytes"]),
        logical_cpus=int(raw["logical_cpus"]),
        num_workers=int(raw["num_workers"]),
        rayon_threads_per_worker=int(raw["rayon_threads_per_worker"]),
        per_worker_budget_bytes=int(raw["per_worker_budget_bytes"]),
        estimated_total_rss_bytes=int(raw["estimated_total_rss_bytes"]),
        vertical_chunk_levels=raw["vertical_chunk_levels"],
        task_count=raw["task_count"],
        waves=raw["waves"],
        oversubscribed=oversub,
        low_ram_clamped=bool(raw["low_ram_clamped"]),
        env_recommendations=raw["env_recommendations"],
        warnings=warn_list,
        physical_cpus=int(raw["physical_cpus"]),
        numa_nodes=int(raw["numa_nodes"]),
        numa_aligned=bool(raw["numa_aligned"]),
        shared_mmap_bytes=int(raw["shared_mmap_bytes"]),
        prefetch_buffers=int(raw["prefetch_buffers"]),
        storage_chunk_levels=raw["storage_chunk_levels"],
        cooperative_ledger_dir=ledger_dir_str,
        ledger_reserved_bytes=ledger_res_bytes,
        ledger_reserved_cpus=ledger_res_cpus,
        clamp_low_ram=eff_clamp_low_ram,
        policy=policy_obj,
    )


def _import_zarr():
    """Import ``zarr`` lazily or raise an actionable ``ImportError``."""
    try:
        import zarr

        return zarr
    except ImportError as exc:  # pragma: no cover - exercised when zarr is absent
        raise ImportError(
            "Zarr I/O requires the optional 'zarr' package (e.g. 'pip install \"zarr>=3\"')."
        ) from exc


def _has_dask_array() -> bool:
    """Return ``True`` if ``dask.array`` is importable without importing it."""
    return importlib.util.find_spec("dask.array") is not None


def _optional_chunked_array_mod() -> Any:
    """Lazily import ``dask.array`` when available, otherwise return ``None``."""
    if not _has_dask_array():
        return None
    import dask.array as mod

    return mod


def _is_icechunk_session(obj: Any) -> bool:
    """Return ``True`` for real or duck-typed Icechunk ``Session`` objects."""
    if obj is None or isinstance(obj, (str, os.PathLike)) or is_xarray(obj):
        return False
    if not hasattr(obj, "store"):
        return False
    if callable(getattr(obj, "commit", None)) or hasattr(obj, "snapshot_id"):
        return True
    return hasattr(obj, "read_only") and not hasattr(obj, "path")


def _is_icechunk_repository(obj: Any) -> bool:
    """Return ``True`` for real or duck-typed Icechunk ``Repository`` objects."""
    if obj is None or isinstance(obj, (str, os.PathLike)) or is_xarray(obj):
        return False
    return (
        hasattr(obj, "readonly_session")
        and hasattr(obj, "writable_session")
        and not hasattr(obj, "store")
    )


def _is_zarr_group(obj: Any) -> bool:
    """Return ``True`` for ``zarr.Group``-like objects carrying ``.store`` and ``.path``."""
    if obj is None or isinstance(obj, (str, os.PathLike)) or is_xarray(obj):
        return False
    if _is_icechunk_session(obj):
        return False
    return hasattr(obj, "store") and hasattr(obj, "path")


def _open_icechunk_session(repo: Any, *, writable: bool, branch: str = "main"):
    """Open a read-only or writable session from an Icechunk ``Repository``."""
    method_name = "writable_session" if writable else "readonly_session"
    opener = getattr(repo, method_name)
    try:
        return opener(branch=branch)
    except TypeError:
        return opener(branch)


def _zarr_major_version(zarr_mod: Any) -> int:
    raw = str(getattr(zarr_mod, "__version__", "2")).split(".", 1)[0]
    digits = "".join(ch for ch in raw if ch.isdigit())
    return int(digits) if digits else 2


def _resolve_zarr_format(zarr_mod: Any, zarr_format: int | None) -> int:
    major = _zarr_major_version(zarr_mod)
    if zarr_format is None:
        return 3 if major >= 3 else 2
    if isinstance(zarr_format, bool):
        raise ValueError(f"zarr_format must be 2, 3, or None, got {zarr_format!r}")
    fmt = int(zarr_format)
    if fmt not in (2, 3):
        raise ValueError(f"zarr_format must be 2, 3, or None, got {zarr_format!r}")
    if fmt == 3 and major < 3:
        warnings.warn(
            "zarr<3 is installed; falling back from zarr_format=3 to zarr_format=2",
            UserWarning,
            stacklevel=3,
        )
        return 2
    return fmt


def _path_has_zarr_store(path: Path) -> bool:
    if not path.exists():
        return False
    if path.is_file():
        return True
    return any(
        (path / marker).exists()
        for marker in ("zarr.json", ".zgroup", ".zarray", ".zmetadata")
    )


def _sanitize_zarr_attrs(attrs: Mapping[str, Any]) -> dict[str, Any]:
    """Convert NumPy scalars/arrays in attribute dicts into JSON-safe Python objects."""
    clean: dict[str, Any] = {}
    for key, val in attrs.items():
        if isinstance(val, np.ndarray):
            clean[str(key)] = val.tolist()
        elif isinstance(val, np.generic):
            clean[str(key)] = val.item()
        else:
            clean[str(key)] = val
    return clean


def _strip_stale_zarr_encoding(enc: Mapping[str, Any] | None) -> dict[str, Any]:
    if not enc:
        return {}
    return {k: v for k, v in enc.items() if k not in _STALE_ZARR_ENCODING_KEYS}


def _resolve_batch_size(
    batch_size: int | None,
    *,
    chunks: Any = None,
    fallback: int | None = None,
) -> int:
    if batch_size is not None:
        if isinstance(batch_size, bool) or int(batch_size) <= 0:
            raise ValueError(
                f"batch_size must be a positive integer, got {batch_size!r}"
            )
        return int(batch_size)
    if isinstance(chunks, int) and not isinstance(chunks, bool):
        if int(chunks) <= 0:
            raise ValueError(f"chunks must be positive, got {chunks!r}")
        return int(chunks)
    if fallback is not None:
        if isinstance(fallback, bool) or int(fallback) <= 0:
            raise ValueError(f"chunk_size must be a positive integer, got {fallback!r}")
        return int(fallback)
    return _DEFAULT_STREAM_BATCH_SIZE


def _resolve_outer_chunk_sizes(
    dims: tuple[str, ...],
    shape: tuple[int, ...],
    *,
    chunks: Any = None,
    batch_size: int | None = None,
    default_batch: int = _DEFAULT_STREAM_BATCH_SIZE,
    outermost_only: bool = False,
) -> tuple[int, ...]:
    """Choose bounded outer chunk sizes along ``dims`` for streaming/Zarr encoding."""
    if not dims:
        return ()

    if isinstance(chunks, bool):
        raise ValueError(f"chunks must not be a bool, got {chunks!r}")
    if isinstance(chunks, str):
        chunks = _normalize_chunks_spec(chunks)
    elif chunks is not None and not isinstance(
        chunks, (int, np.integer, Mapping, tuple)
    ):
        raise TypeError(f"unsupported chunks specification: {type(chunks).__name__}")
    elif isinstance(chunks, (int, np.integer)) and int(chunks) <= 0:
        raise ValueError(f"chunks must be positive, got {chunks!r}")

    if isinstance(chunks, Mapping):
        resolved: list[int] = []
        for idx, (dim, size) in enumerate(zip(dims, shape, strict=False)):
            if dim in chunks and not _is_auto_chunk(chunks[dim]):
                c = _coerce_dim_chunk_val(chunks[dim], size, dim_name=dim)
            elif batch_size is not None and idx == 0:
                eff = _resolve_batch_size(batch_size, fallback=default_batch)
                c = min(eff, int(size)) if size > 0 else eff
            else:
                c = max(1, int(size))
            resolved.append(max(1, c))
        return tuple(resolved)

    if isinstance(chunks, tuple):
        if outermost_only:
            # Only the leading entry drives the outer batch window; callers validate the
            # full tuple length against the planned stream dims (see ``_stream_in_memory``).
            if not chunks:
                raise ValueError("chunks tuple must not be empty")
            c0 = _coerce_dim_chunk_val(chunks[0], int(shape[0]), dim_name=dims[0])
            tail = tuple(max(1, int(sz)) for sz in shape[1:])
            return (max(1, c0), *tail)
        if len(chunks) != len(dims):
            raise ValueError(
                f"chunks tuple length {len(chunks)} does not match outer dims {dims}"
            )
        out_t, _ = _resolve_chunk_tuple(chunks, shape)
        return tuple(out_t)

    eff_batch = _resolve_batch_size(batch_size, chunks=chunks, fallback=default_batch)
    if outermost_only:
        c0 = min(eff_batch, int(shape[0])) if shape[0] > 0 else eff_batch
        tail = tuple(max(1, int(sz)) for sz in shape[1:])
        return (max(1, c0), *tail)

    # Walk inner-to-outer so total planes per chunk box stays <= eff_batch.
    remaining = eff_batch
    rev_chunks: list[int] = []
    for size in reversed(shape):
        sz = int(size)
        if sz == 0:
            c = max(1, remaining)
        elif remaining <= 1:
            c = 1
        else:
            c = min(sz, remaining)
            remaining = max(1, remaining // c)
        rev_chunks.append(max(1, c))
    return tuple(reversed(rev_chunks))


def _iter_dim_slices(
    shape: tuple[int, ...],
    chunk_sizes: tuple[int, ...],
) -> Iterator[tuple[slice, ...]]:
    """Yield rectangular ``slice`` boxes covering ``shape`` in ``chunk_sizes`` steps."""
    if not shape:
        yield ()
        return
    if any(int(sz) == 0 for sz in shape):
        return

    def _recurse(axis: int) -> Iterator[tuple[slice, ...]]:
        dim_len = int(shape[axis])
        step = max(1, int(chunk_sizes[axis]))
        if axis == len(shape) - 1:
            for start in range(0, dim_len, step):
                yield (slice(start, min(start + step, dim_len)),)
            return
        for start in range(0, dim_len, step):
            head = (slice(start, min(start + step, dim_len)),)
            for tail in _recurse(axis + 1):
                yield head + tail

    yield from _recurse(0)


def _normalize_vector_pairs(ds: xr.Dataset, vector_pairs: Any) -> list[tuple[str, str]]:
    """Validate and normalize ``vector_pairs`` against ``ds.data_vars``."""
    if vector_pairs is None:
        return []
    if isinstance(vector_pairs, Mapping):
        raw_pairs = list(vector_pairs.items())
    else:
        raw_pairs = list(vector_pairs)

    pairs: list[tuple[str, str]] = []
    seen: set[str] = set()
    for item in raw_pairs:
        if (
            isinstance(item, (str, bytes))
            or not isinstance(item, Sequence)
            or len(item) != 2
        ):
            raise ValueError(
                f"vector_pairs entries must be 2-tuples (u_name, v_name), got {item!r}"
            )
        u_name, v_name = str(item[0]), str(item[1])
        if u_name == v_name:
            raise ValueError(
                f"vector pair components must be distinct, got ({u_name!r}, {v_name!r})"
            )
        for comp in (u_name, v_name):
            if comp not in ds.data_vars:
                raise KeyError(f"vector component {comp!r} not found in dataset")
            if comp in seen:
                raise ValueError(
                    f"variable {comp!r} appears in more than one vector pair"
                )
            seen.add(comp)
        pairs.append((u_name, v_name))
    return pairs


def _unwrap_zarr_input_target(
    source: Any,
    *,
    source_group: str | None = None,
) -> tuple[Any, str | None, Any]:
    """Unwrap a Zarr path/Store/Group or Icechunk Repository/Session into ``(store_like, group_path, session)``."""
    eff_group = source_group
    opened_session = None
    if _is_icechunk_repository(source):
        opened_session = _open_icechunk_session(source, writable=False)
        open_target = opened_session.store
    elif _is_icechunk_session(source):
        open_target = source.store
    elif _is_zarr_group(source):
        open_target = source.store
        if eff_group is None:
            raw_path = str(getattr(source, "path", "")).strip("/")
            eff_group = raw_path or None
    elif isinstance(source, (str, os.PathLike)):
        open_target = os.fspath(source)
    else:
        open_target = source
    return open_target, eff_group, opened_session


def _resolve_input_source(
    source: Any,
    *,
    source_group: str | None = None,
    consolidated: bool | None = None,
) -> tuple[xr.DataArray | xr.Dataset, bool, Any]:
    """Resolve an xarray object, Zarr path/Store/Group, or Icechunk Session/Repository."""
    if is_xarray(source):
        return source, False, None

    _import_zarr()
    xr = import_xarray()
    eff_consolidated = consolidated
    if (
        _is_icechunk_repository(source) or _is_icechunk_session(source)
    ) and eff_consolidated is None:
        eff_consolidated = False

    if isinstance(source, (str, os.PathLike)):
        raw_str = os.fspath(source)
        if "://" not in raw_str and not Path(raw_str).exists():
            raise FileNotFoundError(f"source Zarr store does not exist: {raw_str}")
        if eff_consolidated is None and "://" not in raw_str:
            p = Path(raw_str)
            zjson = p / "zarr.json"
            if zjson.is_file() and not (p / ".zmetadata").is_file():
                try:
                    import json

                    meta = json.loads(zjson.read_text(encoding="utf-8"))
                    if "consolidated_metadata" not in meta:
                        eff_consolidated = False
                except Exception:
                    pass

    open_target, eff_group, opened_session = _unwrap_zarr_input_target(
        source, source_group=source_group
    )

    def _open_store(cons_val: bool | None):
        bkw: dict[str, Any] = {}
        if eff_group is not None:
            bkw["group"] = eff_group
        if cons_val is not None:
            bkw["consolidated"] = cons_val
        try:
            return xr.open_dataset(
                open_target,
                engine="zarr",
                chunks=None,
                cache=False,
                backend_kwargs=bkw or None,
            )
        except TypeError:
            return xr.open_zarr(open_target, chunks=None, **bkw)

    try:
        try:
            ds = _open_store(eff_consolidated)
        except Exception:
            if eff_consolidated is None:
                ds = _open_store(False)
            else:
                raise
    except Exception:
        if opened_session is not None and hasattr(opened_session, "close"):
            with contextlib.suppress(Exception):
                opened_session.close()
        raise
    return ds, True, opened_session


def _resolve_output_target(
    output_store: Any,
    *,
    target_group: str | None = None,
    zarr_format: int | None = 3,
    mode: str = "w",
    overwrite: bool = False,
    consolidated: bool | None = None,
) -> dict[str, Any]:
    """Validate and resolve a Zarr / Icechunk output target."""
    if _is_icechunk_session(output_store) and getattr(output_store, "read_only", False):
        raise PermissionError(
            "cannot write to a read-only Icechunk session; pass a writable session or Repository"
        )
    zarr_mod = _import_zarr()
    zarr_major = _zarr_major_version(zarr_mod)
    eff_format = _resolve_zarr_format(zarr_mod, zarr_format)
    eff_consolidated = (
        False if (consolidated is None and eff_format == 3) else consolidated
    )
    eff_group = target_group
    eff_mode = "w" if overwrite else str(mode)
    session_to_commit = None
    auto_commit = False
    repo_ref = None

    if _is_icechunk_repository(output_store):
        repo_ref = output_store
        session_to_commit = _open_icechunk_session(output_store, writable=True)
        dst_store = session_to_commit.store
        auto_commit = True
        if eff_consolidated is None:
            eff_consolidated = False
    elif _is_icechunk_session(output_store):
        if getattr(output_store, "read_only", False):
            raise PermissionError(
                "cannot write to a read-only Icechunk session; pass a writable session or Repository"
            )
        session_to_commit = output_store
        dst_store = output_store.store
        if eff_consolidated is None:
            eff_consolidated = False
    elif _is_zarr_group(output_store):
        dst_store = output_store.store
        if eff_group is None:
            raw_path = str(getattr(output_store, "path", "")).strip("/")
            eff_group = raw_path or None
    elif isinstance(output_store, (str, os.PathLike)):
        out_path = Path(os.fspath(output_store))
        if not overwrite and eff_mode != "a" and _path_has_zarr_store(out_path):
            raise FileExistsError(
                f"output store already exists: {out_path}; pass overwrite=True to replace it"
            )
        dst_store = os.fspath(out_path)
    else:
        dst_store = output_store

    return {
        "zarr_mod": zarr_mod,
        "zarr_major": zarr_major,
        "zarr_format": eff_format,
        "consolidated": eff_consolidated,
        "group": eff_group,
        "mode": eff_mode,
        "store": dst_store,
        "session": session_to_commit,
        "auto_commit": auto_commit,
        "repo": repo_ref,
    }


def _infer_dataset_source_grid(ds: xr.Dataset, candidates: Sequence[str]):
    """Infer source grid from the first gridded candidate variable in ``ds``."""
    last_exc: Exception | None = None
    for name in candidates:
        da = ds[name]
        try:
            return infer_source_grid(da)
        except ValueError as exc:
            last_exc = exc
    for da in ds.data_vars.values():
        try:
            return infer_source_grid(da)
        except ValueError as exc:
            last_exc = exc
    if last_exc is not None:
        raise last_exc
    raise ValueError(
        "source_grid is required when it cannot be inferred from dataset variables"
    )


def _resolve_regridder_for_source(
    source_obj: xr.DataArray | xr.Dataset,
    *,
    regridder: Regridder | None,
    target_grid: Any,
    source_grid: Any,
    candidates: Sequence[str],
    method: str,
    ntrunc: int | None,
    chunk_size: int | Literal["auto"] | None,
    missing_policy: str,
    nonlinear: str | None,
    polar_mode: str,
    missing_value: Any,
    method_kwargs: dict[str, Any],
) -> Regridder:
    from .regridder import Regridder

    if regridder is not None:
        if not isinstance(regridder, Regridder):
            raise TypeError(
                f"regridder must be a fullpos.Regridder instance, got {type(regridder).__name__}"
            )
        if target_grid is not None and parse_grid(target_grid) != regridder.target_grid:
            raise ValueError(
                "target_grid conflicts with regridder.target_grid; omit target_grid when reusing a Regridder"
            )
        return regridder

    if target_grid is None:
        raise ValueError("target_grid or regridder is required")

    if source_grid is None and is_dataset(source_obj):
        src_grid = _infer_dataset_source_grid(source_obj, candidates)
    else:
        src_grid = resolve_source_grid(source_obj, source_grid)

    return Regridder(
        src_grid,
        target_grid,
        ntrunc=ntrunc,
        chunk_size=chunk_size,
        missing_policy=missing_policy,
        nonlinear=nonlinear,
        method=method,
        polar_mode=polar_mode,
        missing_value=missing_value,
        **method_kwargs,
    )


def _select_dataset_plan(
    ds: xr.Dataset,
    regridder: Regridder,
    *,
    variables: Sequence[str] | None,
    vector_pairs: Any,
    skip_non_horizontal: bool,
) -> tuple[
    list[str],
    list[tuple[str, str]],
    list[str],
    dict[str, tuple[tuple[str, ...], list[str]]],
]:
    """Classify dataset variables into scalar horizontal, vector pairs, and non-horizontal."""
    from .regridder import _extract_da_horiz_dims, _has_horizontal_dims_for_grid

    pairs = _normalize_vector_pairs(ds, vector_pairs)
    pair_vars = {name for pair in pairs for name in pair}

    if variables is None:
        selected = [str(name) for name in ds.data_vars]
    else:
        selected = []
        seen_sel: set[str] = set()
        for v in [*variables, *(name for pair in pairs for name in pair)]:
            name_str = str(v)
            if name_str not in seen_sel:
                selected.append(name_str)
                seen_sel.add(name_str)

    missing = [name for name in selected if name not in ds.data_vars]
    if missing:
        raise KeyError(f"variables not found in dataset: {missing}")

    horiz_specs: dict[str, tuple[tuple[str, ...], list[str]]] = {}
    scalar_vars: list[str] = []
    non_horiz_vars: list[str] = []
    referenced = _referenced_grid_mapping_names(ds)

    for name in selected:
        da = ds[name]
        if not _has_horizontal_dims_for_grid(da, regridder.source_grid):
            if name in pair_vars:
                raise ValueError(
                    f"vector component {name!r} does not have horizontal dimensions matching "
                    f"source grid {regridder.source_shape}"
                )
            if variables is None and skip_non_horizontal:
                if not is_grid_mapping_coord(name, da, referenced_names=referenced):
                    non_horiz_vars.append(name)
                continue
            raise ValueError(
                f"variable {name!r} does not have horizontal dimensions matching "
                f"source grid {regridder.source_shape}"
            )
        horiz_specs[name] = _extract_da_horiz_dims(da, regridder.source_grid)
        if name not in pair_vars:
            scalar_vars.append(name)

    if variables is None and skip_non_horizontal:
        for var_name, da in ds.data_vars.items():
            var_name_str = str(var_name)
            if var_name_str not in horiz_specs and var_name_str not in non_horiz_vars:
                if not is_grid_mapping_coord(
                    var_name_str, da, referenced_names=referenced
                ):
                    non_horiz_vars.append(var_name_str)

    return scalar_vars, pairs, non_horiz_vars, horiz_specs


def _ordered_outer_dims(
    horiz_specs: Mapping[str, tuple[tuple[str, ...], list[str]]],
) -> list[str]:
    ordered: list[str] = []
    seen: set[str] = set()
    for _, leading_dims in horiz_specs.values():
        for dim in leading_dims:
            if dim not in seen:
                ordered.append(dim)
                seen.add(dim)
    return ordered


def _output_work_dtype(
    src_da: xr.DataArray, pair_da: xr.DataArray | None = None
) -> np.dtype:
    if pair_da is None:
        return (
            np.dtype(np.float32)
            if np.dtype(src_da.dtype) == np.float32
            else np.dtype(np.float64)
        )
    if np.dtype(src_da.dtype) == np.float32 and np.dtype(pair_da.dtype) == np.float32:
        return np.dtype(np.float32)
    return np.dtype(np.float64)


def _infer_transposed_horiz_layouts(
    src_ds: xr.Dataset,
    source_shape: tuple[int, ...],
    horiz_specs: Mapping[str, tuple[tuple[str, ...], list[str]]] | None = None,
) -> dict[tuple[int, ...], tuple[tuple[int, ...], tuple[str, ...]]]:
    """Map transposed horizontal shapes in ``src_ds`` to ``(perm_to_canonical, v_hdims)``."""
    layouts: dict[tuple[int, ...], tuple[tuple[int, ...], tuple[str, ...]]] = {}
    hndim = len(source_shape)
    if horiz_specs is not None:
        for name, (hdims, _) in horiz_specs.items():
            if name not in src_ds.data_vars:
                continue
            v_dims = tuple(str(d) for d in src_ds[name].dims)
            v_hdims = tuple(d for d in v_dims if d in hdims)
            if len(v_hdims) != len(hdims) or v_hdims == hdims:
                continue
            v_hshape = tuple(int(src_ds[name].sizes[d]) for d in v_hdims)
            if v_hshape != source_shape and v_hshape not in layouts:
                perm = tuple(v_hdims.index(d) for d in hdims)
                layouts[v_hshape] = (perm, v_hdims)
    elif hndim == 2 and source_shape[0] != source_shape[1]:
        rev_shape = (source_shape[1], source_shape[0])
        for v in src_ds.data_vars.values():
            if v.ndim >= 2 and tuple(int(s) for s in v.shape[-2:]) == rev_shape:
                v_hdims = (str(v.dims[-2]), str(v.dims[-1]))
                layouts[rev_shape] = ((1, 0), v_hdims)
                break
    return layouts


def _slice_src_mask_for_region(
    src_mask: Any,
    region_dict: Mapping[str, slice],
    *,
    src_ds: xr.Dataset,
    outer_dims: Sequence[str],
    source_shape: tuple[int, ...],
    horiz_specs: Mapping[str, tuple[tuple[str, ...], list[str]]] | None = None,
) -> Any:
    """Slice and align a per-field ``src_mask`` to match a streamed ``region_dict`` window."""
    if src_mask is None:
        return None
    n_src = int(math.prod(source_shape))
    if is_dataarray(src_mask):
        if not region_dict:
            return src_mask
        isel_map = {d: sl for d, sl in region_dict.items() if d in src_mask.dims}
        return src_mask.isel(isel_map) if isel_map else src_mask

    m_arr = (
        src_mask
        if (_has_dask_array() and hasattr(src_mask, "chunks"))
        else np.asarray(src_mask)
    )
    m_shape = tuple(int(s) for s in m_arr.shape)
    if m_shape == source_shape or m_shape == (n_src,):
        return src_mask

    transposed_layouts = _infer_transposed_horiz_layouts(
        src_ds, source_shape, horiz_specs
    )
    if m_shape in transposed_layouts:
        perm, _ = transposed_layouts[m_shape]
        return (
            m_arr.transpose(*perm)
            if hasattr(m_arr, "chunks")
            else np.transpose(m_arr, perm)
        )

    matching_dim_orders = {
        tuple(str(d) for d in v.dims)
        for v in src_ds.data_vars.values()
        if tuple(int(s) for s in v.shape) == m_shape
        and (not region_dict or not set(region_dict).isdisjoint(str(d) for d in v.dims))
    }
    if len(matching_dim_orders) == 1:
        matched_dims = next(iter(matching_dim_orders))
        sliced = (
            m_arr[tuple(region_dict.get(d, slice(None)) for d in matched_dims)]
            if region_dict
            else m_arr
        )
        xr_mod = import_xarray()
        return xr_mod.DataArray(sliced, dims=matched_dims)

    if not region_dict:
        return src_mask

    hndim = len(source_shape)
    h_perm: tuple[int, ...] | None = None
    if len(m_shape) > hndim and m_shape[-hndim:] == source_shape:
        mask_lead = m_shape[:-hndim]
        h_slices = (slice(None),) * hndim
    elif len(m_shape) > hndim and m_shape[-hndim:] in transposed_layouts:
        mask_lead = m_shape[:-hndim]
        h_slices = (slice(None),) * hndim
        raw_perm = transposed_layouts[m_shape[-hndim:]][0]
        lead_n = len(mask_lead)
        h_perm = (*range(lead_n), *(lead_n + p for p in raw_perm))
    elif len(m_shape) > 1 and m_shape[-1] == n_src:
        mask_lead = m_shape[:-1]
        h_slices = (slice(None),)
    else:
        return src_mask

    def _finish_sliced(arr_in: Any) -> Any:
        if h_perm is None:
            return arr_in
        return (
            arr_in.transpose(*h_perm)
            if hasattr(arr_in, "chunks")
            else np.transpose(arr_in, h_perm)
        )

    outer_tuple = tuple(outer_dims)
    if (
        len(mask_lead) <= len(outer_tuple)
        and tuple(int(src_ds.sizes[d]) for d in outer_tuple[: len(mask_lead)])
        == mask_lead
    ):
        lead_slices = tuple(
            region_dict.get(d, slice(None)) for d in outer_tuple[: len(mask_lead)]
        )
        return _finish_sliced(m_arr[lead_slices + h_slices])

    matching_dims = [
        d
        for d in outer_tuple
        if d in region_dict and int(src_ds.sizes[d]) == mask_lead[0]
    ]
    if len(mask_lead) == 1 and len(matching_dims) == 1:
        return _finish_sliced(m_arr[(region_dict[matching_dims[0]],) + h_slices])
    return src_mask


def _regrid_one_dataset_chunk(
    ds_chunk: xr.Dataset,
    regridder: Regridder,
    *,
    scalar_vars: Sequence[str],
    vector_pairs: Sequence[tuple[str, str]],
    non_horiz_vars: Sequence[str],
    keep_attrs: bool,
    rotate_from_grid: bool,
    rotate_to_grid: bool,
    src_mask: Any,
    chunk_size: int | Literal["auto"] | None,
    include_non_horiz: bool = True,
) -> xr.Dataset:
    """Regrid scalar variables and vector pairs in one concrete ``xr.Dataset`` chunk."""
    xr = import_xarray()
    out = xr.Dataset()

    for name in scalar_vars:
        if name in ds_chunk.data_vars:
            da = ds_chunk[name]
            eff_rg = (
                regridder
                if src_mask is None
                else regridder._clone_with_src_mask(src_mask)
            )
            out[name] = eff_rg.regrid_data_array(
                da,
                keep_attrs=keep_attrs,
                chunk_size=chunk_size,
            )

    for u_name, v_name in vector_pairs:
        if u_name in ds_chunk.data_vars and v_name in ds_chunk.data_vars:
            u_out, v_out = regridder.apply_vector(
                ds_chunk[u_name],
                ds_chunk[v_name],
                rotate_from_grid=rotate_from_grid,
                rotate_to_grid=rotate_to_grid,
                src_mask=src_mask,
                keep_attrs=keep_attrs,
                chunk_size=chunk_size,
            )
            out[u_name] = u_out
            out[v_name] = v_out

    if include_non_horiz:
        referenced = _referenced_grid_mapping_names(ds_chunk)
        for name in non_horiz_vars:
            if name in ds_chunk.data_vars:
                out[name] = _strip_grid_mapping_coords(
                    ds_chunk[name], referenced_names=referenced
                )

    return out


def _compute_var_shards(
    out_dims: tuple[str, ...],
    out_shape: tuple[int, ...],
    var_chunks: tuple[int, ...],
    shard_chunk_map: Mapping[str, int] | None,
) -> tuple[int, ...] | None:
    if shard_chunk_map is None:
        return None
    shards_out: list[int] = []
    for dim, sz, c in zip(out_dims, out_shape, var_chunks, strict=False):
        raw_s = shard_chunk_map.get(dim, sz)
        s_target = max(c, int(raw_s))
        mult = max(1, (s_target + c - 1) // c)
        shards_out.append(mult * c)
    return tuple(shards_out)


def _merge_cf_time_encoding(
    da: Any,
    user_enc: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """Preserve or seed lossless CF encoding for datetime64/timedelta64 variables."""
    dt = np.dtype(da.dtype)
    merged = _strip_stale_zarr_encoding(user_enc)
    if dt.kind not in ("M", "m"):
        return merged
    da_enc = getattr(da, "encoding", None) or {}
    unit_code = np.datetime_data(dt)[0]
    fine_unit = unit_code in ("ms", "us", "ns", "ps", "fs", "as")
    if dt.kind == "M":
        default_units = (
            "nanoseconds since 1970-01-01 00:00:00"
            if fine_unit
            else "seconds since 1970-01-01 00:00:00"
        )
        defaults: dict[str, Any] = {
            "units": da_enc.get("units", default_units),
            "calendar": da_enc.get("calendar", "proleptic_gregorian"),
            "dtype": da_enc.get("dtype", np.dtype("int64")),
        }
        for k, v in defaults.items():
            merged.setdefault(k, v)
    else:
        default_units = "nanoseconds" if fine_unit else "seconds"
        if "units" in merged and "dtype" not in merged:
            merged["dtype"] = da_enc.get("dtype", np.dtype("int64"))
        elif "dtype" in merged and "units" not in merged:
            merged["units"] = da_enc.get("units", default_units)
        merged["_fullpos_timedelta_units"] = str(
            merged.get("units") or da_enc.get("units", default_units)
        )
        merged["_fullpos_timedelta_dtype"] = np.dtype(
            merged.get("dtype") or da_enc.get("dtype", np.dtype("int64"))
        )
    return merged


def _attach_stream_template_var(
    tpl: xr.Dataset,
    clean_encoding: dict[str, dict[str, Any]],
    streamed_vars: list[str],
    *,
    name: str,
    dims: tuple[str, ...],
    shape: tuple[int, ...],
    chunks: tuple[int, ...],
    dtype: np.dtype,
    attrs: dict[str, Any],
    user_encoding: Mapping[str, Any] | None,
    da_mod: Any,
    shards: tuple[int, ...] | None = None,
    da: Any = None,
) -> None:
    streamed_vars.append(name)
    raw_user_enc = user_encoding.get(name) if user_encoding else None
    var_enc = (
        _merge_cf_time_encoding(da, raw_user_enc)
        if da is not None
        else _strip_stale_zarr_encoding(raw_user_enc)
    )
    var_enc["chunks"] = chunks
    if shards is not None:
        var_enc["shards"] = shards
    clean_encoding[name] = var_enc
    if da_mod is not None:
        dask_chunks = shards if shards is not None else chunks
        tpl[name] = (dims, da_mod.empty(shape, chunks=dask_chunks, dtype=dtype), attrs)
    else:
        clean_encoding[name]["_fullpos_shape"] = shape
        clean_encoding[name]["_fullpos_dtype"] = dtype
        clean_encoding[name]["_fullpos_dims"] = dims
        clean_encoding[name]["_fullpos_attrs"] = attrs


def _build_template_dataset(
    src_ds: xr.Dataset,
    regridder: Regridder,
    *,
    scalar_vars: Sequence[str],
    vector_pairs: Sequence[tuple[str, str]],
    non_horiz_vars: Sequence[str],
    horiz_specs: Mapping[str, tuple[tuple[str, ...], list[str]]],
    stream_dims: tuple[str, ...],
    stream_chunk_map: Mapping[str, int],
    keep_attrs: bool,
    rotate_to_grid: bool,
    chunk_size: int | Literal["auto"] | None,
    user_encoding: Mapping[str, Any] | None,
    write_chunk_map: Mapping[str, int] | None = None,
    shard_chunk_map: Mapping[str, int] | None = None,
    src_mask: Any = None,
) -> tuple[xr.Dataset, dict[str, dict[str, Any]], list[str]]:
    """Build a zero-allocation template ``xr.Dataset`` for Zarr metadata initialization."""
    xr = import_xarray()
    da_mod = _optional_chunked_array_mod()

    selected_all = list(scalar_vars) + [n for pair in vector_pairs for n in pair]
    ds_attrs = clear_grid_grib_attrs(src_ds.attrs) if keep_attrs else {}
    ds_attrs = update_target_grid_attrs(ds_attrs, regridder.target_grid)
    ds_attrs = append_history(
        ds_attrs,
        format_regrid_history(
            source_grid=regridder.source_grid,
            target_grid=regridder.target_grid,
            method=regridder.method
            if not vector_pairs
            else f"{regridder.method}:stream",
            ntrunc=regridder.ntrunc,
            chunk_size=chunk_size,
            variables=selected_all,
        ),
    )
    tpl = xr.Dataset(attrs=ds_attrs)

    src_hnames = set(regridder.source_dims) | {
        "values",
        "latitude",
        "longitude",
        "lat",
        "lon",
        "y",
        "x",
    }
    for hdims, _ in horiz_specs.values():
        src_hnames.update(hdims)

    referenced = _referenced_grid_mapping_names(src_ds)
    for cname, coord in src_ds.coords.items():
        if not set(coord.dims).isdisjoint(src_hnames):
            continue
        if coord.ndim == 0 and is_grid_mapping_coord(
            cname, coord, referenced_names=referenced
        ):
            continue
        var = getattr(coord, "variable", coord)
        tpl.coords[cname] = (var.dims, np.asarray(var.values), dict(var.attrs))

    for tname, tval in regridder.target_coords.items():
        tpl.coords[tname] = tval

    pair_lookup: dict[str, str] = {}
    for u_name, v_name in vector_pairs:
        pair_lookup[u_name] = v_name
        pair_lookup[v_name] = u_name

    target_shape = regridder.target_shape
    target_dims = regridder.target_dims
    stream_set = set(stream_dims)
    clean_encoding: dict[str, dict[str, Any]] = {}
    streamed_vars: list[str] = []

    def _var_chunks(
        out_dims: tuple[str, ...], out_shape: tuple[int, ...]
    ) -> tuple[int, ...]:
        chunks_out: list[int] = []
        for dim, sz in zip(out_dims, out_shape, strict=False):
            if write_chunk_map is not None and dim in write_chunk_map:
                c = max(1, int(write_chunk_map[dim]))
                chunks_out.append(min(c, int(sz)) if sz > 0 else c)
            elif dim in target_dims:
                chunks_out.append(max(1, int(sz)))
            elif dim in stream_chunk_map:
                chunks_out.append(max(1, int(stream_chunk_map[dim])))
            else:
                chunks_out.append(max(1, int(sz)))
        return tuple(chunks_out)

    for name in selected_all:
        src_da = src_ds[name]
        _, leading_dims = horiz_specs[name]
        out_dims = (*leading_dims, *target_dims)
        leading_shape = tuple(int(src_da.sizes[d]) for d in leading_dims)
        out_shape = leading_shape + target_shape
        pair_mate = src_ds[pair_lookup[name]] if name in pair_lookup else None
        out_dtype = _output_work_dtype(src_da, pair_mate)
        is_vector = name in pair_lookup

        if is_vector:
            hist = format_regrid_history(
                source_grid=regridder.source_grid,
                target_grid=regridder.target_grid,
                method=f"{regridder.method}:vector_3d",
                ntrunc=regridder.ntrunc,
                chunk_size=chunk_size,
            )
            attrs = regridder._build_vector_da_attrs(
                src_da.attrs,
                keep_attrs=keep_attrs,
                rotate_to_grid=rotate_to_grid,
                hist_entry=hist,
            )
        else:
            attrs = regridder._build_scalar_da_attrs(
                src_da.attrs,
                keep_attrs=keep_attrs,
                chunk_size=chunk_size,
            )

        var_chunks = _var_chunks(out_dims, out_shape)
        if not stream_set.intersection(leading_dims):
            # Static horizontal variable (e.g. 2D orography or 2D vector pair) — written once during init.
            if is_vector:
                var_enc = _strip_stale_zarr_encoding(
                    user_encoding.get(name) if user_encoding else None
                )
                if var_enc:
                    clean_encoding[name] = var_enc
                continue
            static_mask = _slice_src_mask_for_region(
                src_mask,
                {},
                src_ds=src_ds,
                outer_dims=stream_dims,
                source_shape=regridder.source_shape,
                horiz_specs=horiz_specs,
            )
            eff_rg = (
                regridder
                if static_mask is None
                else regridder._clone_with_src_mask(static_mask)
            )
            regridded_static = eff_rg.regrid_data_array(
                src_da, keep_attrs=keep_attrs, chunk_size=chunk_size
            )
            tpl[name] = (out_dims, np.asarray(regridded_static.values), attrs)
            var_enc = _strip_stale_zarr_encoding(
                user_encoding.get(name) if user_encoding else None
            )
            if var_enc:
                clean_encoding[name] = var_enc
            continue

        var_shards = _compute_var_shards(
            out_dims, out_shape, var_chunks, shard_chunk_map
        )
        _attach_stream_template_var(
            tpl,
            clean_encoding,
            streamed_vars,
            name=name,
            dims=out_dims,
            shape=out_shape,
            chunks=var_chunks,
            dtype=out_dtype,
            attrs=attrs,
            user_encoding=user_encoding,
            da_mod=da_mod,
            shards=var_shards,
            da=src_da,
        )

    for name in non_horiz_vars:
        da_nh = _strip_grid_mapping_coords(src_ds[name], referenced_names=referenced)
        nh_dims = tuple(da_nh.dims)
        nh_shape = tuple(int(s) for s in da_nh.shape)
        nh_dtype = np.dtype(da_nh.dtype)
        nh_attrs = dict(da_nh.attrs) if keep_attrs else {}
        if stream_set.intersection(nh_dims):
            _attach_stream_template_var(
                tpl,
                clean_encoding,
                streamed_vars,
                name=name,
                dims=nh_dims,
                shape=nh_shape,
                chunks=_var_chunks(nh_dims, nh_shape),
                dtype=nh_dtype,
                attrs=nh_attrs,
                user_encoding=user_encoding,
                da_mod=da_mod,
                da=da_nh,
            )
        else:
            tpl[name] = (nh_dims, np.asarray(da_nh.values), nh_attrs)
            var_enc = _merge_cf_time_encoding(
                da_nh, user_encoding.get(name) if user_encoding else None
            )
            if var_enc:
                clean_encoding[name] = var_enc

    return tpl, clean_encoding, streamed_vars


def _build_template_from_sample(
    sample_ds: xr.Dataset,
    src_ds: xr.Dataset,
    *,
    stream_dims: tuple[str, ...],
    stream_chunk_map: Mapping[str, int],
    user_encoding: Mapping[str, Any] | None,
    write_chunk_map: Mapping[str, int] | None = None,
    shard_chunk_map: Mapping[str, int] | None = None,
    chunks: Any = None,
) -> tuple[xr.Dataset, dict[str, dict[str, Any]], list[str]]:
    """Build a full-shape lazy template from a post-``vertical_fn`` sample chunk."""
    xr = import_xarray()
    da_mod = _optional_chunked_array_mod()

    tpl = xr.Dataset(attrs=dict(sample_ds.attrs))
    stream_set = set(stream_dims)

    for cname, coord in sample_ds.coords.items():
        if not stream_set.intersection(coord.dims):
            var = getattr(coord, "variable", coord)
            tpl.coords[cname] = (var.dims, np.asarray(var.values), dict(var.attrs))
        elif cname in src_ds.coords:
            svar = getattr(src_ds.coords[cname], "variable", src_ds.coords[cname])
            tpl.coords[cname] = (svar.dims, np.asarray(svar.values), dict(svar.attrs))

    for d in stream_dims:
        if d not in tpl.coords and d in src_ds.coords:
            svar = getattr(src_ds.coords[d], "variable", src_ds.coords[d])
            tpl.coords[d] = (svar.dims, np.asarray(svar.values), dict(svar.attrs))

    clean_encoding: dict[str, dict[str, Any]] = {}
    streamed_vars: list[str] = []
    chunk_mapping = chunks if isinstance(chunks, Mapping) else None

    for name, sda in sample_ds.data_vars.items():
        name_s = str(name)
        dims = tuple(str(d) for d in sda.dims)
        full_shape = tuple(
            int(src_ds.sizes[d]) if d in stream_set else int(sda.sizes[d]) for d in dims
        )
        dtype = np.dtype(sda.dtype)
        attrs = dict(sda.attrs)

        def _dim_chunk(d: str, sz: int) -> int:
            if write_chunk_map is not None and d in write_chunk_map:
                return min(max(1, int(write_chunk_map[d])), max(1, int(sz)))
            if chunk_mapping is not None and d in chunk_mapping:
                return _coerce_dim_chunk_val(chunk_mapping[d], sz, dim_name=d)
            if d in stream_chunk_map:
                return max(1, int(stream_chunk_map[d]))
            return max(1, int(sz))

        chunks_out = tuple(
            _dim_chunk(d, sz) for d, sz in zip(dims, full_shape, strict=False)
        )
        shards_out = _compute_var_shards(dims, full_shape, chunks_out, shard_chunk_map)
        if not stream_set.intersection(dims):
            tpl[name_s] = (dims, np.asarray(sda.values), attrs)
            raw_user_enc = user_encoding.get(name_s) if user_encoding else None
            var_enc = _merge_cf_time_encoding(sda, raw_user_enc)
            if chunks_out != full_shape or shards_out is not None:
                var_enc["chunks"] = chunks_out
                if shards_out is not None:
                    var_enc["shards"] = shards_out
            if var_enc:
                clean_encoding[name_s] = var_enc
            continue

        _attach_stream_template_var(
            tpl,
            clean_encoding,
            streamed_vars,
            name=name_s,
            dims=dims,
            shape=full_shape,
            chunks=chunks_out,
            dtype=dtype,
            attrs=attrs,
            user_encoding=user_encoding,
            da_mod=da_mod,
            shards=shards_out,
            da=sda,
        )

    return tpl, clean_encoding, streamed_vars


def _initialize_zarr_store(
    tpl: xr.Dataset,
    clean_encoding: dict[str, dict[str, Any]],
    streamed_vars: Sequence[str],
    target_info: dict[str, Any],
) -> None:
    """Initialize Zarr group, coordinates, attributes, and chunked target arrays ONCE."""
    zarr_mod = target_info["zarr_mod"]
    zarr_major = target_info["zarr_major"]
    eff_format = target_info["zarr_format"]
    eff_consolidated = target_info["consolidated"]
    eff_group = target_info["group"]
    eff_mode = target_info["mode"]
    dst_store = target_info["store"]

    zarr_kw: dict[str, Any] = {}
    if zarr_major >= 3:
        zarr_kw["zarr_format"] = eff_format

    xarray_enc = {
        k: {ek: ev for ek, ev in v.items() if not ek.startswith("_fullpos_")}
        for k, v in clean_encoding.items()
        if k in tpl.data_vars
    }

    if _has_dask_array():
        to_zarr_kw: dict[str, Any] = {
            "mode": eff_mode,
            "compute": False,
            **zarr_kw,
        }
        if eff_group is not None:
            to_zarr_kw["group"] = eff_group
        if eff_consolidated is not None:
            to_zarr_kw["consolidated"] = eff_consolidated
        if xarray_enc:
            to_zarr_kw["encoding"] = xarray_enc
        tpl.to_zarr(dst_store, **to_zarr_kw)
    else:
        # Pure-NumPy/xarray fallback when dask is absent: write coords/static vars, then create empty arrays.
        # Force consolidated=False during init so Zarr v2 does not write a stale .zmetadata before streamed_vars are created.
        init_kw: dict[str, Any] = {"mode": eff_mode, "consolidated": False, **zarr_kw}
        if eff_group is not None:
            init_kw["group"] = eff_group
        if xarray_enc:
            init_kw["encoding"] = xarray_enc
        tpl.to_zarr(dst_store, **init_kw)

        grp = zarr_mod.open_group(dst_store, mode="a", path=eff_group)
        for name in streamed_vars:
            meta = clean_encoding.get(name, {})
            shape = meta["_fullpos_shape"]
            orig_dtype = np.dtype(meta["_fullpos_dtype"])
            target_dtype = np.dtype(
                meta.get("dtype", meta.get("_fullpos_timedelta_dtype", orig_dtype))
            )
            dims = meta["_fullpos_dims"]
            chunks = meta["chunks"]
            attrs = _sanitize_zarr_attrs(meta.get("_fullpos_attrs", {}))
            for cf_k in ("scale_factor", "add_offset", "calendar", "units"):
                if cf_k in meta and cf_k not in attrs:
                    attrs[cf_k] = _sanitize_zarr_attrs({cf_k: meta[cf_k]})[cf_k]
            if orig_dtype.kind == "m":
                if "units" not in attrs and "_fullpos_timedelta_units" in meta:
                    attrs["units"] = str(meta["_fullpos_timedelta_units"])
                attrs.setdefault("dtype", str(orig_dtype))
            if (
                eff_format == 3
                and "_FillValue" in meta
                and meta["_FillValue"] is not None
                and "_FillValue" not in attrs
            ):
                fv_clean = _sanitize_zarr_attrs({"_FillValue": meta["_FillValue"]})[
                    "_FillValue"
                ]
                if not (isinstance(fv_clean, float) and np.isnan(fv_clean)):
                    attrs["_FillValue"] = fv_clean
            attrs["_ARRAY_DIMENSIONS"] = list(dims)
            if "fill_value" in meta:
                fill_kw: dict[str, Any] = {"fill_value": meta["fill_value"]}
            elif "_FillValue" in meta:
                fill_kw = {"fill_value": meta["_FillValue"]}
            elif target_dtype.kind == "f":
                fill_kw = {"fill_value": float("nan")}
            elif eff_format == 2:
                fill_kw = {"fill_value": None}
            else:
                fill_kw = {}

            if zarr_major >= 3:
                create_kw: dict[str, Any] = {
                    "shape": shape,
                    "chunks": chunks,
                    "dtype": target_dtype,
                    "attributes": attrs,
                    "overwrite": True,
                    **fill_kw,
                }
                if eff_format == 3:
                    create_kw["dimension_names"] = list(dims)
                for opt_key in (
                    "compressors",
                    "filters",
                    "serializer",
                    "shards",
                    "codecs",
                ):
                    if opt_key in meta:
                        create_kw[opt_key] = meta[opt_key]
                grp.create_array(name, **create_kw)
            else:
                v2_kw: dict[str, Any] = {
                    "shape": shape,
                    "chunks": chunks,
                    "dtype": target_dtype,
                    "overwrite": True,
                    **fill_kw,
                }
                for opt_key in ("compressor", "filters"):
                    if opt_key in meta:
                        v2_kw[opt_key] = meta[opt_key]
                arr_obj = grp.create_dataset(name, **v2_kw)
                arr_obj.attrs.update(attrs)

    if hasattr(zarr_mod, "open_group"):
        try:
            open_mode = "r+" if zarr_major >= 3 else "a"
            target_info["write_group"] = zarr_mod.open_group(
                dst_store,
                mode=open_mode,
                path=eff_group,
            )
        except Exception:
            target_info["write_group"] = None
    target_info["encoding"] = clean_encoding


_CF_TRANSFORM_ENCODING_KEYS: frozenset[str] = frozenset(
    {"scale_factor", "add_offset", "calendar", "units"}
)


def _can_direct_zarr_write(
    name: str,
    src_dtype: np.dtype,
    write_grp: Any,
    *,
    encoding: Mapping[str, Any] | None = None,
    da: Any = None,
) -> bool:
    """Return ``True`` only when writing raw array bytes directly bypasses no CF packing."""
    if write_grp is None or name not in write_grp:
        return False
    dt = np.dtype(src_dtype)
    if dt.kind in ("M", "m", "O", "U", "S"):
        return False
    if np.dtype(write_grp[name].dtype) != dt:
        return False
    var_enc = encoding.get(name) if isinstance(encoding, Mapping) else None
    if isinstance(var_enc, Mapping):
        if not _CF_TRANSFORM_ENCODING_KEYS.isdisjoint(var_enc):
            return False
        if "dtype" in var_enc and np.dtype(var_enc["dtype"]) != dt:
            return False
    if da is not None:
        for src_map in (getattr(da, "encoding", None), getattr(da, "attrs", None)):
            if isinstance(src_map, Mapping) and (
                "scale_factor" in src_map or "add_offset" in src_map
            ):
                return False
    return True


def _zarr_write_payload(
    payload: xr.Dataset,
    dst_info: Mapping[str, Any],
    *,
    region: Mapping[str, slice],
) -> None:
    write_kw: dict[str, Any] = {"region": dict(region)}
    if dst_info["group"] is not None:
        write_kw["group"] = dst_info["group"]
    if dst_info["consolidated"] is not None:
        write_kw["consolidated"] = dst_info["consolidated"]
    payload.to_zarr(dst_info["store"], **write_kw)


def _is_known_zero_size(shape: Sequence[Any], size: Any = None) -> bool:
    """Return ``True`` only when all dimensions are known and the array has zero elements."""
    has_unknown = any(
        isinstance(sz, (float, np.floating)) and math.isnan(sz) for sz in shape
    ) or (isinstance(size, (float, np.floating)) and math.isnan(size))
    return not has_unknown and (size == 0 or any(sz == 0 for sz in shape))


def _materialize_dataarray_values(
    data_arrays: Sequence[xr.DataArray],
) -> list[np.ndarray]:
    """Materialize a sequence of DataArrays, batching Dask-backed arrays in one ``dask.compute`` call."""
    results: list[np.ndarray | None] = [None] * len(data_arrays)
    dask_indices: list[int] = []
    dask_items: list[Any] = []
    for idx, da in enumerate(data_arrays):
        raw = da.data
        if is_dask_array(raw):
            if _is_known_zero_size(da.shape, da.size):
                results[idx] = np.empty(da.shape, dtype=da.dtype)
            else:
                dask_indices.append(idx)
                dask_items.append(raw)
        else:
            results[idx] = np.asarray(da.values)
    if dask_items:
        import dask

        computed = dask.compute(*dask_items)
        for idx, arr in zip(dask_indices, computed, strict=False):
            results[idx] = np.asarray(arr)
    return [arr for arr in results if arr is not None]


def _write_zarr_region_chunk(
    chunk_ds: xr.Dataset,
    region_dict: dict[str, slice],
    target_info: dict[str, Any],
) -> None:
    """Write concrete chunk variables directly into the opened Zarr group (with ``to_zarr`` fallback)."""
    write_grp = target_info.get("write_group")
    target_enc = target_info.get("encoding")
    active_vars: list[tuple[str, xr.DataArray]] = []

    for name, da in chunk_ds.data_vars.items():
        name_s = str(name)
        if _is_known_zero_size(da.shape, da.size):
            continue
        if not any(d in region_dict for d in da.dims):
            continue
        active_vars.append((name_s, da))

    if not active_vars:
        return

    materialized_arrays = _materialize_dataarray_values([da for _, da in active_vars])
    materialized_map = {
        name_s: arr
        for (name_s, _), arr in zip(active_vars, materialized_arrays, strict=False)
    }
    fallback_vars: list[str] = []

    for name_s, da in active_vars:
        if write_grp is not None and _can_direct_zarr_write(
            name_s,
            da.dtype,
            write_grp,
            encoding=target_enc,
            da=da,
        ):
            sub_slices = tuple(region_dict.get(str(d), slice(None)) for d in da.dims)
            write_grp[name_s][sub_slices] = materialized_map[name_s]
        else:
            fallback_vars.append(name_s)

    if not fallback_vars:
        return

    xr = import_xarray()
    by_region_dims: dict[tuple[str, ...], list[str]] = {}
    for name in fallback_vars:
        da = chunk_ds[name]
        sub_dims = tuple(d for d in region_dict if d in da.dims)
        if sub_dims:
            by_region_dims.setdefault(sub_dims, []).append(name)

    for sub_dims, var_names in by_region_dims.items():
        sub_region = {d: region_dict[d] for d in sub_dims}
        payload = xr.Dataset(
            {
                name: (
                    tuple(chunk_ds[name].dims),
                    materialized_map[name],
                )
                for name in var_names
            }
        )
        _zarr_write_payload(payload, target_info, region=sub_region)


def _finalize_zarr_target(
    target_info: dict[str, Any],
    *,
    commit_message: str | None,
) -> xr.Dataset:
    """Consolidate metadata (if requested on v2), commit Icechunk session, and reopen lazily."""
    xr = import_xarray()
    zarr_mod = target_info["zarr_mod"]
    eff_format = target_info["zarr_format"]
    eff_consolidated = target_info["consolidated"]
    eff_group = target_info["group"]
    session = target_info["session"]
    auto_commit = target_info["auto_commit"]

    if (
        eff_format == 2
        and eff_consolidated is True
        and hasattr(zarr_mod, "consolidate_metadata")
    ):
        zarr_mod.consolidate_metadata(target_info["store"])

    if session is not None and (commit_message is not None or auto_commit):
        msg = commit_message if commit_message is not None else "fullpos stream_regrid"
        session.commit(msg)

    read_store = target_info["store"]
    if auto_commit and target_info["repo"] is not None:
        ro_session = _open_icechunk_session(target_info["repo"], writable=False)
        read_store = ro_session.store

    open_kw: dict[str, Any] = {"chunks": None, "cache": False}
    bkw: dict[str, Any] = {}
    if eff_group is not None:
        bkw["group"] = eff_group
    bkw["consolidated"] = False if eff_format == 3 else eff_consolidated
    try:
        return xr.open_dataset(read_store, engine="zarr", backend_kwargs=bkw, **open_kw)
    except TypeError:
        return xr.open_zarr(read_store, chunks=None, **bkw)
    except Exception:
        bkw["consolidated"] = False
        try:
            return xr.open_dataset(
                read_store, engine="zarr", backend_kwargs=bkw, **open_kw
            )
        except TypeError:
            return xr.open_zarr(read_store, chunks=None, **bkw)


def _sub_chunks_for_stream_slice(
    chunks: Any,
    stream_dim: str,
    plan_batches: Mapping[str, int] | None,
) -> Any:
    """Resolve inner chunk spec after slicing ``stream_dim`` for an eager batch."""
    if isinstance(chunks, Mapping):
        inner = {k: v for k, v in chunks.items() if k != stream_dim}
        return inner or None
    if chunks is None and plan_batches:
        inner = {d: v for d, v in plan_batches.items() if d != stream_dim}
        return inner or None
    return None


def _stream_in_memory(
    src_obj: xr.DataArray | xr.Dataset,
    regridder: Regridder,
    *,
    was_dataarray: bool,
    opened_from_store: bool,
    variables: Sequence[str] | None,
    skip_non_horizontal: bool,
    scalar_vars: Sequence[str],
    vector_pairs: Sequence[tuple[str, str]],
    non_horiz_vars: Sequence[str],
    horiz_specs: Mapping[str, tuple[tuple[str, ...], list[str]]],
    chunks: Any,
    batch_size: int | None,
    vertical_fn: Any,
    keep_attrs: bool,
    rotate_from_grid: bool,
    rotate_to_grid: bool,
    src_mask: Any,
    chunk_size: int | Literal["auto"] | None,
    plan: StreamRegridPlan | None = None,
    explicit_batch_size: int | None = None,
    num_threads: int | None = None,
    has_accumulator: bool = False,
) -> xr.DataArray | xr.Dataset:
    """Execute bounded chunk streaming in memory when ``output_store is None``.

    Applies ``plan.vertical_chunk_levels`` and ``plan.single_process_rayon_threads``
    (via :func:`resource_budget` and :func:`scoped_threads`, honoring explicit
    ``num_threads``, outer ``scoped_threads``, and ``RAYON_NUM_THREADS``) and runs
    the closed-loop RSS governor (`adjust_batch_window`) for both
    ``vertical_fn is None`` and ``vertical_fn is not None`` eager batches.
    """
    from .regridder import _is_dask_xarray

    with _plan_execution_context(plan, num_threads):
        xr_mod = import_xarray()

        def _run_monolithic_chunked() -> xr.DataArray | xr.Dataset:
            eff_chunks = chunks
            eff_batch = batch_size
            if (
                eff_chunks is None
                and eff_batch is None
                and plan is not None
                and plan.batch_sizes
            ):
                eff_chunks = dict(plan.batch_sizes)
            out = regridder.apply_chunked(
                src_obj,
                chunks=eff_chunks,
                batch_size=eff_batch,
                keep_attrs=keep_attrs,
                variables=variables,
                skip_non_horizontal=skip_non_horizontal,
                vector_pairs=vector_pairs or None,
                rotate_from_grid=rotate_from_grid,
                rotate_to_grid=rotate_to_grid,
                src_mask=src_mask,
                chunk_size=chunk_size,
            )
            if opened_from_store and not _is_dask_xarray(out):
                return out.load()
            return out

        if vertical_fn is None and _is_dask_xarray(src_obj) and not opened_from_store:
            return _run_monolithic_chunked()

        src_ds: xr.Dataset
        if is_dataarray(src_obj):
            src_ds = src_obj.to_dataset(name=str(src_obj.name or "data"))
        elif is_dataset(src_obj):
            src_ds = src_obj
        else:
            raise TypeError("source must be an xarray.DataArray or xarray.Dataset")
        outer_dims = _ordered_outer_dims(horiz_specs)
        stream_outer_dims = (
            [d for d in outer_dims if not _is_vertical_dim(src_ds, d)]
            if (vertical_fn is not None and not has_accumulator)
            else list(outer_dims)
        )
        eff_cs = chunk_size
        if not stream_outer_dims or any(int(src_ds.sizes[d]) == 0 for d in outer_dims):
            if vertical_fn is None:
                return _run_monolithic_chunked()
            sub_in = src_ds.load() if opened_from_store else src_ds
            eff_mask = _slice_src_mask_for_region(
                src_mask,
                {},
                src_ds=src_ds,
                outer_dims=outer_dims,
                source_shape=regridder.source_shape,
                horiz_specs=horiz_specs,
            )
            regridded = _regrid_one_dataset_chunk(
                sub_in,
                regridder,
                scalar_vars=scalar_vars,
                vector_pairs=vector_pairs,
                non_horiz_vars=non_horiz_vars,
                keep_attrs=keep_attrs,
                rotate_from_grid=rotate_from_grid,
                rotate_to_grid=rotate_to_grid,
                src_mask=eff_mask,
                chunk_size=eff_cs,
            )
            arg = regridded[src_obj.name or "data"] if was_dataarray else regridded
            return vertical_fn(arg)

        stream_dim = stream_outer_dims[0]
        dim_len = int(src_ds.sizes[stream_dim])
        if (
            plan is not None
            and stream_dim in plan.batch_sizes
            and explicit_batch_size is None
            and (chunks is None or isinstance(chunks, Mapping))
        ):
            step = max(1, int(plan.batch_sizes[stream_dim]))
        else:
            step_chunks = chunks
            if isinstance(chunks, tuple):
                # Mirror ``_resolve_target_chunk_spec``: one entry per planned stream dim,
                # optionally followed by one entry per target horizontal dim.
                plan_dims = (
                    tuple(plan.batch_sizes)
                    if plan is not None
                    else tuple(stream_outer_dims)
                )
                valid_lens = (
                    len(plan_dims),
                    len(plan_dims) + len(regridder.target_dims),
                )
                if len(chunks) not in valid_lens:
                    raise ValueError(
                        f"chunks tuple length {len(chunks)} does not match outer dims {plan_dims}"
                    )
                t_idx = plan_dims.index(stream_dim) if stream_dim in plan_dims else 0
                step_chunks = (chunks[t_idx],)
            step = _resolve_outer_chunk_sizes(
                (stream_dim,),
                (dim_len,),
                chunks=step_chunks,
                batch_size=batch_size,
                default_batch=eff_cs
                if isinstance(eff_cs, int)
                else _DEFAULT_STREAM_BATCH_SIZE,
                outermost_only=True,
            )[0]

        static_ds: xr.Dataset | None = None
        dyn_scalars: list[str] = list(scalar_vars)
        dyn_pairs: list[tuple[str, str]] = list(vector_pairs)
        dyn_non_horiz: list[str] = list(non_horiz_vars)
        dyn_vars: list[str] = []
        sub_chunks = _sub_chunks_for_stream_slice(
            chunks, stream_dim, plan.batch_sizes if plan is not None else None
        )
        if vertical_fn is None and not was_dataarray:
            dyn_scalars = [v for v in scalar_vars if stream_dim in src_ds[v].dims]
            dyn_pairs = [
                (u, v)
                for u, v in vector_pairs
                if stream_dim in src_ds[u].dims or stream_dim in src_ds[v].dims
            ]
            dyn_non_horiz = [v for v in non_horiz_vars if stream_dim in src_ds[v].dims]
            static_scalars = [v for v in scalar_vars if v not in dyn_scalars]
            static_pairs = [(u, v) for u, v in vector_pairs if (u, v) not in dyn_pairs]
            static_non_horiz = [v for v in non_horiz_vars if v not in dyn_non_horiz]
            dyn_vars = [
                *dyn_scalars,
                *(n for pair in dyn_pairs for n in pair),
                *dyn_non_horiz,
            ]
            if not dyn_vars:
                return _run_monolithic_chunked()
            if static_scalars or static_pairs or static_non_horiz:
                static_names = [
                    *static_scalars,
                    *(n for pair in static_pairs for n in pair),
                    *static_non_horiz,
                ]
                static_in = src_ds[static_names]
                if opened_from_store:
                    static_in = static_in.load()
                static_mask = _slice_src_mask_for_region(
                    src_mask,
                    {},
                    src_ds=src_ds,
                    outer_dims=outer_dims,
                    source_shape=regridder.source_shape,
                    horiz_specs=horiz_specs,
                )
                static_ds = _regrid_one_dataset_chunk(
                    static_in,
                    regridder,
                    scalar_vars=static_scalars,
                    vector_pairs=static_pairs,
                    non_horiz_vars=static_non_horiz,
                    keep_attrs=keep_attrs,
                    rotate_from_grid=rotate_from_grid,
                    rotate_to_grid=rotate_to_grid,
                    src_mask=static_mask,
                    chunk_size=eff_cs,
                )

        rs_planner = _import_rs_planner() if plan is not None else None
        baseline_rss = int(plan.process_rss_bytes) if plan is not None else 0
        per_plane = (
            max(1, int(plan.per_plane_bytes))
            if plan is not None and plan.per_plane_bytes > 0
            else 1
        )
        pareto_cap = (
            int(plan.pareto_cap_bytes)
            if plan is not None and plan.pareto_cap_bytes > 0
            else None
        )
        results: list[Any] = []
        start = 0
        while start < dim_len:
            stop = min(start + max(1, step), dim_len)
            sub_mask = _slice_src_mask_for_region(
                src_mask,
                {stream_dim: slice(start, stop)},
                src_ds=src_ds,
                outer_dims=outer_dims,
                source_shape=regridder.source_shape,
                horiz_specs=horiz_specs,
            )
            if vertical_fn is None:
                if was_dataarray:
                    sub_da = src_obj.isel({stream_dim: slice(start, stop)})
                    if opened_from_store:
                        sub_da = sub_da.load()
                    proc_chunk: Any = regridder.apply_chunked(
                        sub_da,
                        chunks=sub_chunks,
                        batch_size=None,
                        keep_attrs=keep_attrs,
                        src_mask=sub_mask,
                        chunk_size=eff_cs,
                    )
                    del sub_da
                else:
                    sub_in = src_ds[dyn_vars]
                    if stream_dim in sub_in.dims:
                        sub_in = sub_in.isel({stream_dim: slice(start, stop)})
                    if opened_from_store:
                        sub_in = sub_in.load()
                    proc_chunk = regridder.apply_chunked(
                        sub_in,
                        chunks=sub_chunks,
                        batch_size=None,
                        keep_attrs=keep_attrs,
                        variables=dyn_vars if variables is not None else None,
                        skip_non_horizontal=skip_non_horizontal,
                        vector_pairs=dyn_pairs or None,
                        rotate_from_grid=rotate_from_grid,
                        rotate_to_grid=rotate_to_grid,
                        src_mask=sub_mask,
                        chunk_size=eff_cs,
                    )
                    del sub_in
            else:
                sub_ds = src_ds.isel({stream_dim: slice(start, stop)})
                if opened_from_store:
                    sub_ds = sub_ds.load()
                regridded = _regrid_one_dataset_chunk(
                    sub_ds,
                    regridder,
                    scalar_vars=scalar_vars,
                    vector_pairs=vector_pairs,
                    non_horiz_vars=non_horiz_vars,
                    keep_attrs=keep_attrs,
                    rotate_from_grid=rotate_from_grid,
                    rotate_to_grid=rotate_to_grid,
                    src_mask=sub_mask,
                    chunk_size=eff_cs,
                )
                arg = regridded[src_obj.name or "data"] if was_dataarray else regridded
                proc_chunk = vertical_fn(arg)
                del sub_ds, regridded
            results.append(proc_chunk)
            live_mem = (
                _probe_live_memory()
                if (
                    stop < dim_len
                    and plan is not None
                    and rs_planner is not None
                    and explicit_batch_size is None
                )
                else None
            )
            start = stop

            if live_mem is not None and plan is not None and rs_planner is not None:
                cur_est_ws = max(1, int(step)) * per_plane
                next_batch = _step_rss_governor(
                    rs_planner,
                    plan,
                    cur_batch=[step],
                    align_chunks=[1],
                    outer_shape=[dim_len],
                    baseline_rss=baseline_rss,
                    current_rss=int(live_mem["process_rss_bytes"]),
                    available_bytes=int(live_mem["available_bytes"]),
                    cur_est_ws=cur_est_ws,
                    allow_coalesce=chunks is None,
                    pareto_cap=pareto_cap,
                    step_start=start,
                )
                if next_batch is not None:
                    step = next_batch[0]

        if len(results) == 1:
            combined = results[0]
        elif is_dataset(results[0]):
            combined = xr_mod.concat(
                results, dim=stream_dim, data_vars="minimal", coords="minimal"
            )
        else:
            combined = xr_mod.concat(results, dim=stream_dim, coords="minimal")
        if vertical_fn is None and not was_dataarray and static_ds is not None:
            for sv in static_ds.data_vars:
                combined[sv] = static_ds[sv]
            for cname, coord in static_ds.coords.items():
                if cname not in combined.coords:
                    combined.coords[cname] = getattr(coord, "variable", coord)
        return combined


def _compute_stream_plan(
    src_obj: xr.DataArray | xr.Dataset,
    src_ds: xr.Dataset,
    rg: Regridder,
    *,
    scalar_vars: Sequence[str],
    vector_pairs: Sequence[tuple[str, str]],
    horiz_specs: Mapping[str, tuple[tuple[str, ...], list[str]]],
    candidate_vars: Sequence[str],
    chunks: Any,
    batch_size: int | str | None,
    max_mem: int | float | str | None,
    vertical_fn: Any,
    zarr_format: int | None,
    zarr_v3_sharding_available: bool,
    num_workers: int | None = None,
    extra_private_bytes: int = 0,
    shared_mmap_bytes: int | None = None,
    total_levels: int | None = None,
    per_level_bytes: int | None = None,
    storage_chunk_levels: int | None = None,
    prefetch_buffers: int = 1,
    clamp_low_ram: bool | None = None,
    memory_estimate: Any = None,
    accumulator: Any = None,
    policy: Any = None,
    chunk_size: int | Literal["auto"] | None = "auto",
    exec_source: Any = None,
    exec_kwargs: dict[str, Any] | None = None,
) -> tuple[StreamRegridPlan, tuple[str, ...], tuple[int, ...], int | None, int | None]:
    """Compute a ``StreamRegridPlan`` via the Rust planner without touching output storage."""
    chunks = _normalize_chunks_spec(chunks)
    outer_dims = tuple(_ordered_outer_dims(horiz_specs))
    if vertical_fn is not None:
        if accumulator is not None:
            # Slab-accumulating vertical_fn streams all outer dims (including vertical).
            stream_dims: tuple[str, ...] = outer_dims
        else:
            stream_candidates = tuple(
                d for d in outer_dims if not _is_vertical_dim(src_ds, d)
            )
            if isinstance(chunks, Mapping):
                explicit_dims = tuple(
                    d
                    for d in stream_candidates
                    if d in chunks
                    and chunks[d] not in (-1, None)
                    and not _is_auto_chunk(chunks[d])
                )
                stream_dims = (
                    explicit_dims
                    if explicit_dims
                    else ((stream_candidates[0],) if stream_candidates else ())
                )
            elif stream_candidates:
                stream_dims = (stream_candidates[0],)
            else:
                stream_dims = ()
    else:
        stream_dims = outer_dims

    stream_shape = tuple(int(src_ds.sizes[d]) for d in stream_dims)
    explicit_batch_size = _parse_stream_batch_size(batch_size)
    target_outer_chunks, target_horiz_chunks, chunks_int, dim0_inherited = (
        _resolve_target_chunk_spec(
            chunks,
            stream_dims,
            stream_shape,
            rg.target_dims,
            rg.target_shape,
            explicit_batch_size=explicit_batch_size,
        )
    )
    if explicit_batch_size is None and chunks_int is not None:
        explicit_batch_size = chunks_int

    source_outer_chunks = _extract_source_outer_chunks(
        src_ds, stream_dims, candidate_vars
    )
    rs_planner = _import_rs_planner()
    budget = get_active_resource_budget()
    live_mem = _probe_live_memory()
    explicit_max_mem = _resolve_max_mem_with_budget(
        max_mem,
        available_bytes=int(live_mem["available_bytes"]),
        budget=budget,
    )

    selected_all = list(scalar_vars) + [n for pair in vector_pairs for n in pair]
    max_itemsize = max(
        (_output_work_dtype(src_ds[v]).itemsize for v in selected_all), default=8
    )
    num_concurrent = max(1, len(selected_all))
    horiz_src_elements = max(1, int(np.prod(rg.source_shape)))
    horiz_tgt_shape = [max(1, int(s)) for s in rg.target_shape]

    raw_nw = resolve_budget_value(num_workers, budget, "num_workers")
    eff_num_workers = _parse_positive_int_opt(raw_nw, "num_workers")
    raw_extra_p = resolve_budget_value(
        extra_private_bytes,
        budget,
        "extra_private_bytes",
        0,
        is_default=(not extra_private_bytes),
    )
    eff_extra_private = _parse_nonneg_int(raw_extra_p, "extra_private_bytes")
    fpw = getattr(rg, "_fpw", None)
    default_mmap = int(fpw.mmap_nbytes) if (fpw is not None and fpw.mmap_enabled) else 0
    eff_rust_cache_bytes = _probe_rust_cache_bytes()
    raw_shared = resolve_budget_value(
        shared_mmap_bytes, budget, "shared_mmap_bytes", default_mmap
    )
    eff_shared_mmap = _parse_nonneg_int(raw_shared, "shared_mmap_bytes")
    eff_total_levels = _parse_positive_int_opt(total_levels, "total_levels")
    eff_per_level_bytes = _parse_positive_int_opt(per_level_bytes, "per_level_bytes")
    raw_sc = resolve_budget_value(storage_chunk_levels, budget, "storage_chunk_levels")
    eff_storage_chunk = _parse_positive_int_opt(raw_sc, "storage_chunk_levels")
    raw_pf = resolve_budget_value(
        prefetch_buffers,
        budget,
        "prefetch_buffers",
        1,
        is_default=(prefetch_buffers == 1),
    )
    eff_prefetch = _parse_positive_int_opt(raw_pf, "prefetch_buffers") or 1
    eff_clamp_low_ram = bool(
        resolve_budget_value(clamp_low_ram, budget, "clamp_low_ram", True)
    )
    policy_obj, policy_dict = resolve_planner_policy_dict(policy, budget)
    est_state_bytes = 0
    est_tile_scratch_bytes = 0
    if accumulator is not None:
        memory_estimate = accumulator.estimate_memory_bytes(1)
    if memory_estimate is not None:
        est = unwrap_memory_estimate(memory_estimate)
        est_state_bytes = max(0, int(est["state_bytes"]))
        est_tile_scratch_bytes = max(0, int(est["tile_scratch_bytes"]))
        eff_extra_private += est_state_bytes + est_tile_scratch_bytes
        if eff_total_levels is None:
            eff_total_levels = max(1, est["nlev"])
        if eff_per_level_bytes is None:
            eff_per_level_bytes = max(1, est["per_level_input_bytes"])

    raw_plan = rs_planner.plan_streaming_rechunk(
        list(stream_shape),
        horiz_src_elements,
        horiz_tgt_shape,
        int(max_itemsize),
        int(num_concurrent),
        source_outer_chunks,
        target_outer_chunks,
        target_horiz_chunks,
        explicit_batch_size,
        explicit_max_mem,
        bool(zarr_v3_sharding_available),
        vertical_fn is not None,
        bool(dim0_inherited),
        live_mem,
        eff_num_workers,
        eff_extra_private,
        eff_total_levels,
        eff_per_level_bytes,
        eff_shared_mmap,
        eff_storage_chunk,
        eff_prefetch,
        policy=policy_dict,
        state_bytes=est_state_bytes,
        tile_scratch_bytes=est_tile_scratch_bytes,
    )

    full_dims = (*stream_dims, *rg.target_dims)
    batch_sizes_map = dict(
        zip(stream_dims, (int(x) for x in raw_plan["batch_sizes"]), strict=False)
    )
    read_chunks_map = dict(
        zip(full_dims, (int(x) for x in raw_plan["read_chunks"]), strict=False)
    )
    write_chunks_map = dict(
        zip(full_dims, (int(x) for x in raw_plan["write_chunks"]), strict=False)
    )
    shard_chunks_map = (
        dict(zip(full_dims, (int(x) for x in raw_plan["shard_chunks"]), strict=False))
        if raw_plan["shard_chunks"] is not None
        else None
    )
    temp_stages = [{**dict(st), "dims": full_dims} for st in raw_plan["temp_stages"]]

    vertical_chunk_levels = (
        int(raw_plan["vertical_chunk_levels"])
        if raw_plan.get("vertical_chunk_levels") is not None
        else None
    )
    if (
        accumulator is not None
        and isinstance(chunk_size, str)
        and chunk_size.strip().lower() == "auto"
    ):
        nlev_slab = (
            eff_total_levels
            if eff_total_levels is not None
            else (stream_shape[-1] if stream_shape else 1)
        )
        ncol_slab = max(horiz_src_elements, int(np.prod(horiz_tgt_shape)))
        slab_k = resolve_slab_chunk_size(
            nlev_slab,
            ncol_slab,
            int(max_itemsize),
            n_active_fields=max(1, int(num_concurrent)),
            chunk_size=chunk_size,
            budget=budget,
            policy=policy_obj,
        )
        effective_vert = (
            min(slab_k, vertical_chunk_levels)
            if vertical_chunk_levels is not None
            else slab_k
        )
        vertical_chunk_levels = effective_vert
        if explicit_batch_size is None and stream_dims:
            vert_dim = next(
                (d for d in reversed(stream_dims) if _is_vertical_dim(src_ds, d)),
                stream_dims[-1],
            )
            vert_explicit = isinstance(chunks, tuple) or (
                isinstance(chunks, Mapping)
                and vert_dim in chunks
                and chunks[vert_dim] not in (-1, None)
                and not _is_auto_chunk(chunks[vert_dim])
            )
            if not vert_explicit:
                batch_sizes_map[vert_dim] = max(
                    1, min(batch_sizes_map[vert_dim], effective_vert)
                )

    plan = StreamRegridPlan(
        probe_source=str(raw_plan["probe_source"]),
        total_bytes=int(raw_plan["total_bytes"]),
        available_bytes=int(raw_plan["available_bytes"]),
        process_rss_bytes=int(raw_plan["process_rss_bytes"]),
        budget_bytes=int(raw_plan["budget_bytes"]),
        logical_cpus=int(raw_plan["logical_cpus"]),
        strategy=str(raw_plan["strategy"]),
        batch_sizes=batch_sizes_map,
        read_chunks=read_chunks_map,
        write_chunks=write_chunks_map,
        shard_chunks=shard_chunks_map,
        temp_stages=temp_stages,
        estimated_working_set_bytes=int(raw_plan["estimated_working_set_bytes"]),
        total_io_ops=int(raw_plan["total_io_ops"]),
        pareto_cap_bytes=int(raw_plan["pareto_cap_bytes"]),
        per_plane_bytes=int(raw_plan["per_plane_bytes"]),
        num_workers=int(raw_plan["num_workers"]),
        rayon_threads_per_worker=int(raw_plan["rayon_threads_per_worker"]),
        single_process_rayon_threads=int(
            raw_plan.get(
                "single_process_rayon_threads",
                raw_plan["rayon_threads_per_worker"],
            )
        ),
        prefetch_buffers=int(raw_plan.get("prefetch_buffers", eff_prefetch)),
        extra_private_bytes=int(raw_plan["extra_private_bytes"]),
        shared_mmap_bytes=int(raw_plan.get("shared_mmap_bytes", eff_shared_mmap)),
        rust_cache_bytes=eff_rust_cache_bytes,
        vertical_chunk_levels=vertical_chunk_levels,
        clamp_low_ram=eff_clamp_low_ram,
        oversubscribed=bool(raw_plan["oversubscribed"]),
        warnings=list(raw_plan["warnings"]),
        policy=policy_obj,
        _exec_source=exec_source,
        _exec_kwargs=exec_kwargs or {},
    )
    if plan.oversubscribed:
        for warn_msg in plan.warnings:
            warnings.warn(warn_msg, UserWarning, stacklevel=3)
    return plan, stream_dims, stream_shape, explicit_batch_size, explicit_max_mem


def _write_rechunk_block(
    rs_planner: Any,
    xr_mod: Any,
    *,
    block: np.ndarray,
    box_slices: tuple[slice, ...],
    var_chunks: tuple[int, ...],
    var_dims: tuple[str, ...],
    name_s: str,
    direct_ok: bool,
    write_grp: Any,
    dst_info: Mapping[str, Any],
) -> None:
    """Write a consolidated rechunk block in one batched slice assignment."""
    del rs_planner, var_chunks
    if direct_ok:
        assert write_grp is not None
        write_grp[name_s][box_slices] = block
        return

    sub_region = dict(zip(var_dims, box_slices, strict=False))
    _zarr_write_payload(
        xr_mod.Dataset({name_s: (var_dims, block)}), dst_info, region=sub_region
    )


@dataclass(frozen=True, slots=True)
class _StreamExecCtx:
    """Bundled execution parameters shared across direct and two-stage Zarr streaming."""

    src_obj: xr.DataArray | xr.Dataset
    src_ds: xr.Dataset
    rg: Regridder
    was_dataarray: bool
    da_var_name: str | None
    opened_from_store: bool
    scalar_vars: Sequence[str]
    pairs: Sequence[tuple[str, str]]
    non_horiz_vars: Sequence[str]
    horiz_specs: Mapping[str, tuple[tuple[str, ...], list[str]]]
    stream_dims: tuple[str, ...]
    stream_shape: tuple[int, ...]
    plan: StreamRegridPlan
    explicit_batch_size: int | None
    explicit_max_mem: int | None
    chunks: Any
    vertical_fn: Any
    keep_attrs: bool
    rotate_from_grid: bool
    rotate_to_grid: bool
    src_mask: Any
    eff_cs: int | Literal["auto"] | None
    encoding: Mapping[str, Any] | None
    commit_message: str | None
    num_threads: int | None = None


def _stream_to_zarr_direct(
    ctx: _StreamExecCtx,
    target_info: dict[str, Any],
    *,
    batch_size_map: Mapping[str, int],
    write_chunk_map: Mapping[str, int],
    shard_chunk_map: Mapping[str, int] | None,
    encoding: Mapping[str, Any] | None = _UNSET,  # type: ignore[assignment]
    commit_message: str | None = _UNSET,  # type: ignore[assignment]
) -> xr.Dataset:
    """Execute single-pass (direct or Zarr v3 sharded) streaming into ``target_info``.

    Applies ``plan.vertical_chunk_levels`` and ``plan.single_process_rayon_threads``
    (via :func:`resource_budget` and :func:`scoped_threads`, honoring explicit
    ``num_threads``, outer ``scoped_threads``, and ``RAYON_NUM_THREADS``) around
    all horizontal regridding and ``vertical_fn`` stages, overlapping slab reads,
    main-thread Rayon compute, and ordered write-behind within ``plan.budget_bytes``.
    """
    src_ds = ctx.src_ds
    rg = ctx.rg
    was_dataarray = ctx.was_dataarray
    da_var_name = ctx.da_var_name
    opened_from_store = ctx.opened_from_store
    scalar_vars = ctx.scalar_vars
    pairs = ctx.pairs
    non_horiz_vars = ctx.non_horiz_vars
    horiz_specs = ctx.horiz_specs
    stream_dims = ctx.stream_dims
    stream_shape = ctx.stream_shape
    plan = ctx.plan
    explicit_batch_size = ctx.explicit_batch_size
    explicit_max_mem = ctx.explicit_max_mem
    chunks = ctx.chunks
    vertical_fn = ctx.vertical_fn
    keep_attrs = ctx.keep_attrs
    rotate_from_grid = ctx.rotate_from_grid
    rotate_to_grid = ctx.rotate_to_grid
    src_mask = ctx.src_mask
    eff_cs = ctx.eff_cs
    eff_encoding = ctx.encoding if encoding is _UNSET else encoding
    eff_commit_message = (
        ctx.commit_message if commit_message is _UNSET else commit_message
    )

    with _plan_execution_context(plan, ctx.num_threads):
        zero_dims = {
            d for d, sz in zip(stream_dims, stream_shape, strict=False) if sz == 0
        }
        nonempty_dims = tuple(
            d for d, sz in zip(stream_dims, stream_shape, strict=False) if sz > 0
        )
        nonempty_shape = tuple(int(src_ds.sizes[d]) for d in nonempty_dims)
        nonempty_set = set(nonempty_dims)
        stream_chunk_map = {d: int(batch_size_map.get(d, 1)) for d in stream_dims}

        def _run_governed_loop(
            read_region: Callable[[dict[str, slice]], Any],
            compute_region: Callable[[Any], xr.Dataset | None],
            write_region: Callable[[xr.Dataset, dict[str, slice]], None],
        ) -> None:
            if not nonempty_dims:
                return
            rs_planner = _import_rs_planner()
            baseline_rss = int(plan.process_rss_bytes)
            cur_batch = [max(1, int(batch_size_map.get(d, 1))) for d in nonempty_dims]
            if shard_chunk_map is not None:
                align_chunks = [
                    max(1, int(shard_chunk_map.get(d, write_chunk_map.get(d, 1))))
                    for d in nonempty_dims
                ]
            else:
                align_chunks = [
                    max(1, int(write_chunk_map.get(d, 1))) for d in nonempty_dims
                ]

            allow_coalesce = (
                explicit_batch_size is None
                and (chunks is None or isinstance(chunks, Mapping))
                and plan.strategy != "zarr_v3_sharded"
            )
            enable_governor = (
                explicit_batch_size is None or explicit_max_mem is not None
            )
            per_plane = (
                max(1, int(plan.per_plane_bytes))
                if plan.per_plane_bytes > 0
                else max(
                    1,
                    int(plan.estimated_working_set_bytes)
                    // max(1, int(np.prod(cur_batch))),
                )
            )
            pareto_cap = (
                int(plan.pareto_cap_bytes)
                if plan.pareto_cap_bytes > 0
                else int(plan.budget_bytes)
            )
            plan_prefetch = max(1, int(getattr(plan, "prefetch_buffers", 1)))
            budget_bytes = max(1, int(plan.budget_bytes))
            peak_rss_box = [0]
            min_avail_box = [0]

            def _sample_peak() -> None:
                if not enable_governor:
                    return
                lm = _probe_live_memory()
                peak_rss_box[0] = max(peak_rss_box[0], int(lm["process_rss_bytes"]))
                av = int(lm["available_bytes"])
                min_avail_box[0] = (
                    av if min_avail_box[0] == 0 else min(min_avail_box[0], av)
                )

            def _is_single_slab(batch: Sequence[int]) -> bool:
                return all(
                    max(1, int(b)) >= int(sz)
                    for b, sz in zip(batch, nonempty_shape, strict=False)
                )

            def _pipeline_enabled(batch: Sequence[int], shrunk: bool) -> bool:
                if _is_single_slab(batch):
                    return False
                slab_ws = max(1, int(np.prod(batch)) * per_plane)
                if plan_prefetch == 1:
                    return (not shrunk) and (2 * slab_ws <= budget_bytes)
                return (not shrunk) and (slab_ws <= budget_bytes)

            dim0_len = nonempty_shape[0]
            start0 = 0
            shrunk_under_pressure = False
            read_exec: ThreadPoolExecutor | None = None
            write_exec: ThreadPoolExecutor | None = None
            read_fut: Future[Any] | None = None
            read_fut_region: dict[str, slice] | None = None
            pending_write: Future[None] | None = None

            def _ensure_executors() -> tuple[ThreadPoolExecutor, ThreadPoolExecutor]:
                nonlocal read_exec, write_exec
                if read_exec is None:
                    read_exec = ThreadPoolExecutor(
                        max_workers=1, thread_name_prefix="fullpos-zarr-read"
                    )
                if write_exec is None:
                    write_exec = ThreadPoolExecutor(
                        max_workers=1, thread_name_prefix="fullpos-zarr-write"
                    )
                return read_exec, write_exec

            def _drain_pending(*, suppress_errors: bool = False) -> None:
                nonlocal read_fut, read_fut_region, pending_write
                write_err: BaseException | None = None
                if pending_write is not None:
                    fut_w = pending_write
                    pending_write = None
                    try:
                        fut_w.result()
                    except BaseException as exc:
                        if not suppress_errors:
                            write_err = exc
                if read_fut is not None:
                    fut_r = read_fut
                    read_fut = None
                    read_fut_region = None
                    if suppress_errors or write_err is not None:
                        fut_r.cancel()
                        with contextlib.suppress(BaseException):
                            fut_r.result()
                    else:
                        fut_r.result()
                if write_err is not None:
                    raise write_err

            try:
                while start0 < dim0_len:
                    peak_rss_box[0] = 0
                    min_avail_box[0] = 0
                    step0 = min(max(1, cur_batch[0]), dim0_len - start0)
                    sl0 = slice(start0, start0 + step0)
                    tail_list: list[tuple[slice, ...]] = (
                        [()]
                        if len(nonempty_dims) == 1
                        else list(
                            _iter_dim_slices(nonempty_shape[1:], tuple(cur_batch[1:]))
                        )
                    )
                    use_pipeline = _pipeline_enabled(cur_batch, shrunk_under_pressure)
                    if not use_pipeline:
                        _drain_pending()
                        for tail_slices in tail_list:
                            region_dict = dict(
                                zip(nonempty_dims, (sl0, *tail_slices), strict=False)
                            )
                            loaded = read_region(region_dict)
                            chunk_out = compute_region(loaded)
                            del loaded
                            if chunk_out is not None:
                                write_region(chunk_out, region_dict)
                                _sample_peak()
                                del chunk_out
                    else:
                        r_exec, w_exec = _ensure_executors()
                        n_tails = len(tail_list)
                        for idx, tail_slices in enumerate(tail_list):
                            region_dict = dict(
                                zip(nonempty_dims, (sl0, *tail_slices), strict=False)
                            )
                            if idx + 1 < n_tails:
                                next_region: dict[str, slice] | None = dict(
                                    zip(
                                        nonempty_dims,
                                        (sl0, *tail_list[idx + 1]),
                                        strict=False,
                                    )
                                )
                            elif start0 + step0 < dim0_len:
                                next_start0 = start0 + step0
                                next_step0 = min(
                                    max(1, cur_batch[0]), dim0_len - next_start0
                                )
                                next_sl0 = slice(next_start0, next_start0 + next_step0)
                                next_tail0: tuple[slice, ...] = (
                                    ()
                                    if len(nonempty_dims) == 1
                                    else tuple(
                                        slice(
                                            0,
                                            min(
                                                max(1, cur_batch[k]),
                                                nonempty_shape[k],
                                            ),
                                        )
                                        for k in range(1, len(nonempty_dims))
                                    )
                                )
                                next_region = dict(
                                    zip(
                                        nonempty_dims,
                                        (next_sl0, *next_tail0),
                                        strict=False,
                                    )
                                )
                            else:
                                next_region = None

                            if read_fut is not None and read_fut_region == region_dict:
                                fut_r = read_fut
                                read_fut = None
                                read_fut_region = None
                                loaded = fut_r.result()
                            else:
                                if read_fut is not None:
                                    fut_r = read_fut
                                    read_fut = None
                                    read_fut_region = None
                                    fut_r.result()
                                loaded = read_region(region_dict)

                            if next_region is not None:
                                read_fut_region = next_region
                                read_fut = r_exec.submit(read_region, next_region)

                            chunk_out = compute_region(loaded)
                            del loaded
                            if chunk_out is not None:
                                _sample_peak()
                                if pending_write is not None:
                                    fut_w = pending_write
                                    pending_write = None
                                    fut_w.result()
                                pending_write = w_exec.submit(
                                    write_region, chunk_out, region_dict
                                )
                                del chunk_out

                    start0 += step0
                    if start0 < dim0_len and enable_governor:
                        if peak_rss_box[0] == 0:
                            _sample_peak()
                        inflight_mult = (
                            2 if (use_pipeline and plan_prefetch == 1) else 1
                        )
                        cur_est_ws = max(
                            1, int(np.prod(cur_batch)) * per_plane * inflight_mult
                        )
                        next_batch = _step_rss_governor(
                            rs_planner,
                            plan,
                            cur_batch=cur_batch,
                            align_chunks=align_chunks,
                            outer_shape=list(nonempty_shape),
                            baseline_rss=baseline_rss,
                            current_rss=peak_rss_box[0],
                            available_bytes=min_avail_box[0],
                            cur_est_ws=cur_est_ws,
                            allow_coalesce=allow_coalesce,
                            pareto_cap=pareto_cap,
                            step_start=start0,
                        )
                        if next_batch is not None:
                            _drain_pending()
                            if (
                                plan.governor_history
                                and plan.governor_history[-1].get("action") == "shrink"
                            ):
                                shrunk_under_pressure = True
                            cur_batch = next_batch

                _drain_pending()
            except BaseException:
                _drain_pending(suppress_errors=True)
                raise
            finally:
                if read_exec is not None:
                    read_exec.shutdown(wait=True, cancel_futures=True)
                if write_exec is not None:
                    write_exec.shutdown(wait=True, cancel_futures=True)

        def _write_region_chunk(
            chunk_out: xr.Dataset, region_dict: dict[str, slice]
        ) -> None:
            _write_zarr_region_chunk(chunk_out, region_dict, target_info)

        if vertical_fn is None:
            tpl, clean_encoding, streamed_vars = _build_template_dataset(
                src_ds,
                rg,
                scalar_vars=scalar_vars,
                vector_pairs=pairs,
                non_horiz_vars=non_horiz_vars,
                horiz_specs=horiz_specs,
                stream_dims=stream_dims,
                stream_chunk_map=stream_chunk_map,
                keep_attrs=keep_attrs,
                rotate_to_grid=rotate_to_grid,
                chunk_size=eff_cs,
                user_encoding=eff_encoding,
                write_chunk_map=write_chunk_map,
                shard_chunk_map=shard_chunk_map,
                src_mask=src_mask,
            )
            stream_set = set(stream_dims)
            static_vec_mask = _slice_src_mask_for_region(
                src_mask,
                {},
                src_ds=src_ds,
                outer_dims=stream_dims,
                source_shape=rg.source_shape,
                horiz_specs=horiz_specs,
            )
            static_vec_outputs: list[tuple[str, xr.DataArray]] = []
            for u_name, v_name in pairs:
                _, u_lead = horiz_specs[u_name]
                if not stream_set.intersection(u_lead):
                    u_out, v_out = rg.apply_vector(
                        src_ds[u_name],
                        src_ds[v_name],
                        rotate_from_grid=rotate_from_grid,
                        rotate_to_grid=rotate_to_grid,
                        src_mask=static_vec_mask,
                        keep_attrs=keep_attrs,
                        chunk_size=eff_cs,
                    )
                    static_vec_outputs.append((u_name, u_out))
                    static_vec_outputs.append((v_name, v_out))
            if static_vec_outputs:
                materialized_vecs = _materialize_dataarray_values(
                    [da for _, da in static_vec_outputs]
                )
                for (name, da_out), arr in zip(
                    static_vec_outputs, materialized_vecs, strict=False
                ):
                    tpl[name] = (da_out.dims, arr, dict(da_out.attrs))

            _initialize_zarr_store(tpl, clean_encoding, streamed_vars, target_info)
            del tpl

            def _read_region_no_vfn(
                region_dict: dict[str, slice],
            ) -> (
                tuple[
                    xr.Dataset,
                    Any,
                    list[str],
                    list[tuple[str, str]],
                    list[str],
                ]
                | None
            ):
                active_vars: list[str] = []
                active_scalars: list[str] = []
                active_pairs: list[tuple[str, str]] = []
                active_non_horiz: list[str] = []

                def _is_active_for_region(var_dims: Sequence[str]) -> bool:
                    vset = set(var_dims)
                    if zero_dims.intersection(vset):
                        return False
                    if not vset.intersection(nonempty_set):
                        return False
                    for d, sl in region_dict.items():
                        if d not in vset and sl.start != 0:
                            return False
                    return True

                for name in scalar_vars:
                    if _is_active_for_region(tuple(str(d) for d in src_ds[name].dims)):
                        active_scalars.append(name)
                        active_vars.append(name)
                for u_name, v_name in pairs:
                    if _is_active_for_region(
                        tuple(str(d) for d in src_ds[u_name].dims)
                    ):
                        active_pairs.append((u_name, v_name))
                        active_vars.extend((u_name, v_name))
                for name in non_horiz_vars:
                    if _is_active_for_region(tuple(str(d) for d in src_ds[name].dims)):
                        active_non_horiz.append(name)
                        active_vars.append(name)

                if not active_vars:
                    return None

                sub_ds = src_ds[active_vars].isel(
                    {
                        d: sl
                        for d, sl in region_dict.items()
                        if d in src_ds[active_vars].dims
                    }
                )
                sub_ds = sub_ds.load()
                sub_mask = _slice_src_mask_for_region(
                    src_mask,
                    region_dict,
                    src_ds=src_ds,
                    outer_dims=stream_dims,
                    source_shape=rg.source_shape,
                    horiz_specs=horiz_specs,
                )
                return (
                    sub_ds,
                    sub_mask,
                    active_scalars,
                    active_pairs,
                    active_non_horiz,
                )

            def _compute_region_no_vfn(loaded: Any) -> xr.Dataset | None:
                if loaded is None:
                    return None
                (
                    sub_ds,
                    sub_mask,
                    active_scalars,
                    active_pairs,
                    active_non_horiz,
                ) = loaded
                return _regrid_one_dataset_chunk(
                    sub_ds,
                    rg,
                    scalar_vars=active_scalars,
                    vector_pairs=active_pairs,
                    non_horiz_vars=active_non_horiz,
                    keep_attrs=keep_attrs,
                    rotate_from_grid=rotate_from_grid,
                    rotate_to_grid=rotate_to_grid,
                    src_mask=sub_mask,
                    chunk_size=eff_cs,
                )

            _run_governed_loop(
                _read_region_no_vfn,
                _compute_region_no_vfn,
                _write_region_chunk,
            )
        else:

            def _eval_vfn(sub_in: xr.Dataset, sub_mask: Any) -> xr.Dataset:
                regridded = _regrid_one_dataset_chunk(
                    sub_in,
                    rg,
                    scalar_vars=scalar_vars,
                    vector_pairs=pairs,
                    non_horiz_vars=non_horiz_vars,
                    keep_attrs=keep_attrs,
                    rotate_from_grid=rotate_from_grid,
                    rotate_to_grid=rotate_to_grid,
                    src_mask=sub_mask,
                    chunk_size=eff_cs,
                )
                arg = regridded[da_var_name] if was_dataarray else regridded
                proc = vertical_fn(arg)
                if is_dataarray(proc):
                    proc = proc.to_dataset(name=proc.name or da_var_name or "data")
                return proc

            def _init_from_sample(proc_ds: xr.Dataset) -> None:
                tpl, clean_encoding, streamed_vars = _build_template_from_sample(
                    proc_ds,
                    src_ds,
                    stream_dims=stream_dims,
                    stream_chunk_map=stream_chunk_map,
                    user_encoding=eff_encoding,
                    write_chunk_map=write_chunk_map,
                    shard_chunk_map=shard_chunk_map,
                    chunks=chunks if encoding is _UNSET else None,
                )
                _initialize_zarr_store(tpl, clean_encoding, streamed_vars, target_info)

            if not nonempty_dims:
                static_mask = _slice_src_mask_for_region(
                    src_mask,
                    {},
                    src_ds=src_ds,
                    outer_dims=stream_dims,
                    source_shape=rg.source_shape,
                    horiz_specs=horiz_specs,
                )
                proc0 = _eval_vfn(
                    src_ds.load() if opened_from_store else src_ds, static_mask
                )
                _init_from_sample(proc0)
            else:
                initialized = False

                def _read_region_vfn(
                    region_dict: dict[str, slice],
                ) -> tuple[xr.Dataset, Any]:
                    sub_ds = src_ds.isel(
                        {d: sl for d, sl in region_dict.items() if d in src_ds.dims}
                    ).load()
                    sub_mask = _slice_src_mask_for_region(
                        src_mask,
                        region_dict,
                        src_ds=src_ds,
                        outer_dims=stream_dims,
                        source_shape=rg.source_shape,
                        horiz_specs=horiz_specs,
                    )
                    return (sub_ds, sub_mask)

                def _compute_region_vfn(loaded: Any) -> xr.Dataset:
                    nonlocal initialized
                    sub_ds, sub_mask = loaded
                    proc = _eval_vfn(sub_ds, sub_mask)
                    if not initialized:
                        _init_from_sample(proc)
                        initialized = True
                    return proc

                _run_governed_loop(
                    _read_region_vfn,
                    _compute_region_vfn,
                    _write_region_chunk,
                )

        return _finalize_zarr_target(target_info, commit_message=eff_commit_message)


def _execute_two_stage_rechunk(
    ctx: _StreamExecCtx,
    target_info: dict[str, Any],
    *,
    output_store: Any,
    temp_store: Any,
) -> xr.Dataset:
    """Execute automatic multi-stage out-of-core rechunking via bounded ``temp_store`` stages.

    Applies ``plan.vertical_chunk_levels`` and ``plan.single_process_rayon_threads``
    (via :func:`resource_budget` and :func:`scoped_threads`, honoring explicit
    ``num_threads``, outer ``scoped_threads``, and ``RAYON_NUM_THREADS``) across
    both Stage 1 (including ``vertical_fn``) and Stage 2 Rayon tile repacking.
    """
    plan = ctx.plan
    rg = ctx.rg
    stream_dims = ctx.stream_dims
    keep_attrs = ctx.keep_attrs
    encoding = ctx.encoding
    commit_message = ctx.commit_message

    with _plan_execution_context(plan, ctx.num_threads):
        zarr_mod = target_info["zarr_mod"]
        zarr_major = target_info["zarr_major"]
        eff_format = target_info["zarr_format"]
        rs_planner = _import_rs_planner()
        xr_mod = import_xarray()

        temp_dir_obj: tempfile.TemporaryDirectory[str] | None = None
        if temp_store is not None:
            stage1_store = temp_store
        else:
            if isinstance(output_store, (str, os.PathLike)) and "://" not in os.fspath(
                output_store
            ):
                parent = Path(os.fspath(output_store)).resolve().parent
                parent.mkdir(parents=True, exist_ok=True)
                temp_dir_obj = tempfile.TemporaryDirectory(
                    prefix=".fullpos_tmp_", dir=str(parent)
                )
            else:
                temp_dir_obj = tempfile.TemporaryDirectory(prefix="fullpos_tmp_")
            stage1_store = Path(temp_dir_obj.name) / "stage1.zarr"

        open_datasets_to_close: list[Any] = []
        try:
            stage1_target = _resolve_output_target(
                stage1_store,
                target_group=None,
                zarr_format=eff_format,
                mode="w",
                overwrite=True,
                consolidated=False,
            )
            stage1_write_map = dict(plan.read_chunks)
            for td, ts in zip(rg.target_dims, rg.target_shape, strict=False):
                stage1_write_map[td] = max(1, int(ts))

            stage1_ds = _stream_to_zarr_direct(
                ctx,
                stage1_target,
                batch_size_map=plan.batch_sizes,
                write_chunk_map=stage1_write_map,
                shard_chunk_map=None,
                encoding=None,
                commit_message=None,
            )
            if hasattr(stage1_ds, "close"):
                stage1_ds.close()

            rechunk_stages = list(plan.temp_stages[1:])
            if not rechunk_stages:
                rechunk_stages = [
                    {
                        "dims": tuple(plan.write_chunks),
                        "read_chunks": [
                            plan.write_chunks[d] for d in plan.write_chunks
                        ],
                        "write_chunks": [
                            plan.write_chunks[d] for d in plan.write_chunks
                        ],
                        "working_set_bytes": int(plan.budget_bytes),
                        "io_ops": int(plan.total_io_ops),
                    }
                ]

            da_mod = _optional_chunked_array_mod()
            target_dim_set = set(rg.target_dims)
            stream_dim_set = set(stream_dims)
            stage_budget = max(1, int(plan.budget_bytes))

            cur_src_store: Any = stage1_store
            final_out_ds: xr.Dataset | None = None

            for st_idx, st in enumerate(rechunk_stages):
                is_last = st_idx == len(rechunk_stages) - 1
                st_dims = tuple(st.get("dims", tuple(plan.write_chunks)))
                st_write_map = dict(
                    zip(st_dims, (int(x) for x in st["write_chunks"]), strict=False)
                )
                st_read_map = dict(
                    zip(st_dims, (int(x) for x in st["read_chunks"]), strict=False)
                )

                if is_last:
                    cur_dst_info = target_info
                    cur_encoding = encoding
                else:
                    if temp_dir_obj is None:
                        temp_dir_obj = tempfile.TemporaryDirectory(
                            prefix="fullpos_tmp_"
                        )
                    mid_store = Path(temp_dir_obj.name) / f"stage_mid_{st_idx + 1}.zarr"
                    cur_dst_info = _resolve_output_target(
                        mid_store,
                        target_group=None,
                        zarr_format=eff_format,
                        mode="w",
                        overwrite=True,
                        consolidated=False,
                    )
                    cur_encoding = None

                cur_src_ds, _, cur_session = _resolve_input_source(
                    cur_src_store, consolidated=False
                )
                open_datasets_to_close.append(cur_src_ds)
                if cur_session is not None:
                    open_datasets_to_close.append(cur_session)
                    cur_src_store_like, cur_src_group = cur_session.store, None
                else:
                    cur_src_store_like, cur_src_group, _ = _unwrap_zarr_input_target(
                        cur_src_store
                    )
                cur_src_grp = zarr_mod.open_group(
                    cur_src_store_like, mode="r", path=cur_src_group
                )

                tpl = xr_mod.Dataset(attrs=dict(cur_src_ds.attrs))
                for cname, coord in cur_src_ds.coords.items():
                    var = getattr(coord, "variable", coord)
                    tpl.coords[cname] = (
                        var.dims,
                        np.asarray(var.values),
                        dict(var.attrs),
                    )

                clean_encoding: dict[str, dict[str, Any]] = {}
                streamed_vars: list[str] = []

                extra_chunk_map: Mapping[str, Any] | None = (
                    ctx.chunks
                    if (is_last and isinstance(ctx.chunks, Mapping))
                    else None
                )
                extra_chunk_dims = (
                    set(extra_chunk_map) if extra_chunk_map is not None else set()
                )

                for name, da in cur_src_ds.data_vars.items():
                    name_s = str(name)
                    dims = tuple(str(d) for d in da.dims)
                    shape = tuple(int(s) for s in da.shape)
                    dtype = np.dtype(da.dtype)
                    attrs = dict(da.attrs) if keep_attrs else {}
                    needs_rechunk = not any(s == 0 for s in shape) and bool(
                        set(dims) & (target_dim_set | stream_dim_set | extra_chunk_dims)
                    )
                    if not needs_rechunk:
                        tpl[name_s] = (dims, np.asarray(da.values), attrs)
                        var_enc = _merge_cf_time_encoding(
                            da, cur_encoding.get(name_s) if cur_encoding else None
                        )
                        if var_enc:
                            clean_encoding[name_s] = var_enc
                        continue

                    def _stage2_dim_chunk(
                        d: str,
                        sz: int,
                        *,
                        _st_write_map: dict[str, int] = st_write_map,
                        _extra_chunk_map: Mapping[str, Any] | None = extra_chunk_map,
                    ) -> int:
                        if sz <= 0:
                            return 1
                        if d in _st_write_map:
                            return min(max(1, int(_st_write_map[d])), int(sz))
                        if _extra_chunk_map is not None and d in _extra_chunk_map:
                            return _coerce_dim_chunk_val(
                                _extra_chunk_map[d], sz, dim_name=d
                            )
                        return max(1, int(sz))

                    var_chunks = tuple(
                        _stage2_dim_chunk(d, sz)
                        for d, sz in zip(dims, shape, strict=False)
                    )
                    _attach_stream_template_var(
                        tpl,
                        clean_encoding,
                        streamed_vars,
                        name=name_s,
                        dims=dims,
                        shape=shape,
                        chunks=var_chunks,
                        dtype=dtype,
                        attrs=attrs,
                        user_encoding=cur_encoding,
                        da_mod=da_mod,
                        da=da,
                    )

                _initialize_zarr_store(tpl, clean_encoding, streamed_vars, cur_dst_info)
                del tpl

                write_grp = cur_dst_info.get("write_group")
                for name_s in streamed_vars:
                    arr_in = cur_src_grp[name_s]
                    var_da = cur_src_ds[name_s]
                    var_dims = tuple(str(d) for d in var_da.dims)
                    var_shape = tuple(int(s) for s in arr_in.shape)
                    if any(s == 0 for s in var_shape):
                        continue
                    var_chunks = clean_encoding[name_s]["chunks"]
                    itemsize = max(
                        1,
                        int(np.dtype(arr_in.dtype).itemsize),
                        int(np.dtype(var_da.dtype).itemsize),
                    )

                    planned_box = [
                        min(max(1, int(st_read_map.get(d, wc))), sz)
                        for d, wc, sz in zip(
                            var_dims, var_chunks, var_shape, strict=False
                        )
                    ]
                    box_input = (
                        [
                            min(b, c)
                            for b, c in zip(planned_box, var_chunks, strict=False)
                        ]
                        if int(np.prod(planned_box)) * itemsize > stage_budget
                        else planned_box
                    )
                    read_box = tuple(
                        int(x)
                        for x in rs_planner.consolidate_chunks(
                            list(var_shape),
                            box_input,
                            itemsize,
                            stage_budget,
                            None,
                            None,
                        )
                    )

                    direct_ok = (
                        write_grp is not None
                        and np.dtype(arr_in.dtype) == np.dtype(var_da.dtype)
                        and _can_direct_zarr_write(
                            name_s,
                            var_da.dtype,
                            write_grp,
                            encoding=cur_encoding,
                            da=var_da,
                        )
                    )
                    for box_slices in _iter_dim_slices(var_shape, read_box):
                        if direct_ok:
                            block = np.asarray(arr_in[box_slices])
                        else:
                            block = np.asarray(
                                var_da.isel(
                                    dict(zip(var_dims, box_slices, strict=False))
                                ).values
                            )
                        _write_rechunk_block(
                            rs_planner,
                            xr_mod,
                            block=block,
                            box_slices=box_slices,
                            var_chunks=var_chunks,
                            var_dims=var_dims,
                            name_s=name_s,
                            direct_ok=direct_ok,
                            write_grp=write_grp,
                            dst_info=cur_dst_info,
                        )
                        del block

                if (
                    zarr_major >= 3
                    and (
                        cur_session is not None
                        or isinstance(cur_src_store, (str, os.PathLike))
                    )
                    and hasattr(cur_src_grp, "store")
                ):
                    with contextlib.suppress(Exception):
                        cur_src_grp.store.close()
                if hasattr(cur_src_ds, "close"):
                    with contextlib.suppress(Exception):
                        cur_src_ds.close()

                if is_last:
                    final_out_ds = _finalize_zarr_target(
                        cur_dst_info, commit_message=commit_message
                    )
                else:
                    if (
                        zarr_major >= 3
                        and write_grp is not None
                        and hasattr(write_grp, "store")
                    ):
                        with contextlib.suppress(Exception):
                            write_grp.store.close()
                    cur_src_store = cur_dst_info["store"]

            assert final_out_ds is not None
            return final_out_ds
        finally:
            for ds_open in open_datasets_to_close:
                if hasattr(ds_open, "close"):
                    with contextlib.suppress(Exception):
                        ds_open.close()
            if temp_dir_obj is not None:
                try:
                    temp_dir_obj.cleanup()
                except Exception:
                    shutil.rmtree(temp_dir_obj.name, ignore_errors=True)


@contextlib.contextmanager
def _open_resolved_stream_source(
    source: Any,
    *,
    source_group: str | None,
    group: str | None,
    target_grid: Any,
    regridder: Regridder | None,
    source_grid: Any,
    method: str,
    ntrunc: int | None,
    chunk_size: int | Literal["auto"] | None,
    missing_policy: str,
    nonlinear: str | None,
    polar_mode: str,
    missing_value: Any,
    variables: Sequence[str] | None,
    vector_pairs: Any,
    skip_non_horizontal: bool,
    src_mask: Any = None,
    method_kwargs: dict[str, Any],
) -> Iterator[
    tuple[
        xr.DataArray | xr.Dataset,
        xr.Dataset,
        bool,
        str | None,
        bool,
        list[str],
        Regridder,
        list[str],
        list[tuple[str, str]],
        list[str],
        dict[str, tuple[tuple[str, ...], list[str]]],
    ]
]:
    eff_source_group = source_group if source_group is not None else group
    src_obj, opened_from_store, opened_session = _resolve_input_source(
        source,
        source_group=eff_source_group,
        consolidated=None,
    )
    try:
        was_dataarray = is_dataarray(src_obj)
        da_var_name: str | None = str(src_obj.name or "data") if was_dataarray else None
        src_ds: xr.Dataset
        if was_dataarray:
            assert da_var_name is not None
            src_ds = src_obj.to_dataset(name=da_var_name)
        elif is_dataset(src_obj):
            src_ds = src_obj
        else:
            raise TypeError("source must be an xarray.DataArray or xarray.Dataset")

        candidate_vars = (
            [str(v) for v in src_ds.data_vars]
            if variables is None
            else [str(v) for v in variables if str(v) in src_ds.data_vars]
        )
        rg = _resolve_regridder_for_source(
            src_obj,
            regridder=regridder,
            target_grid=target_grid,
            source_grid=source_grid,
            candidates=candidate_vars,
            method=method,
            ntrunc=ntrunc,
            chunk_size=chunk_size,
            missing_policy=missing_policy,
            nonlinear=nonlinear,
            polar_mode=polar_mode,
            missing_value=missing_value,
            method_kwargs=method_kwargs,
        )
        scalar_vars, pairs, non_horiz_vars, horiz_specs = _select_dataset_plan(
            src_ds,
            rg,
            variables=variables,
            vector_pairs=vector_pairs,
            skip_non_horizontal=skip_non_horizontal,
        )
        if src_mask is not None and scalar_vars:
            rg._validate_src_mask_supported()
        yield (
            src_obj,
            src_ds,
            was_dataarray,
            da_var_name,
            opened_from_store,
            candidate_vars,
            rg,
            scalar_vars,
            pairs,
            non_horiz_vars,
            horiz_specs,
        )
    finally:
        if opened_from_store and hasattr(src_obj, "close"):
            with contextlib.suppress(Exception):
                src_obj.close()
        if opened_session is not None and hasattr(opened_session, "close"):
            with contextlib.suppress(Exception):
                opened_session.close()


def plan_stream_regrid(
    source: Any,
    *,
    target_grid: Any = None,
    regridder: Regridder | None = None,
    source_grid: Any = None,
    method: str = "linear",
    ntrunc: int | None = None,
    chunk_size: int | Literal["auto"] | None = "auto",
    missing_policy: str = "error",
    nonlinear: str | None = None,
    polar_mode: str = "legacy",
    missing_value: Any = None,
    chunks: Any = None,
    batch_size: int | str | None = "auto",
    max_mem: int | float | str | None = "auto",
    variables: Sequence[str] | None = None,
    vector_pairs: Any = None,
    vertical_fn: Any = None,
    output_store: Any = None,
    zarr_format: int | None = 3,
    mode: str = "w",
    overwrite: bool = False,
    consolidated: bool | None = None,
    commit_message: str | None = None,
    keep_attrs: bool = True,
    skip_non_horizontal: bool = True,
    rotate_from_grid: bool = False,
    rotate_to_grid: bool = False,
    src_mask: Any = None,
    group: str | None = None,
    source_group: str | None = None,
    target_group: str | None = None,
    encoding: Mapping[str, Any] | None = None,
    temp_store: Any = None,
    num_workers: int | None = None,
    num_threads: int | None = None,
    extra_private_bytes: int = 0,
    shared_mmap_bytes: int | None = None,
    total_levels: int | None = None,
    per_level_bytes: int | None = None,
    storage_chunk_levels: int | None = None,
    prefetch_buffers: int = 1,
    clamp_low_ram: bool | None = None,
    memory_estimate: Any = None,
    accumulator: Any = None,
    policy: Any = None,
    **method_kwargs: Any,
) -> StreamRegridPlan:
    """Compute a memory-adaptive streaming and rechunking plan without executing I/O.

    Inspects input store chunk geometry and live OS/cgroup/scheduler RAM via the
    Rust planner, chooses ``"direct_single_pass"``, ``"zarr_v3_sharded"``, or
    ``"two_stage_temp_store"`` within ``max_mem``, and returns a runnable
    :class:`StreamRegridPlan` (see :meth:`StreamRegridPlan.execute`).
    """
    chunks = _normalize_chunks_spec(chunks)
    with _open_resolved_stream_source(
        source,
        source_group=source_group,
        group=group,
        target_grid=target_grid,
        regridder=regridder,
        source_grid=source_grid,
        method=method,
        ntrunc=ntrunc,
        chunk_size=chunk_size,
        missing_policy=missing_policy,
        nonlinear=nonlinear,
        polar_mode=polar_mode,
        missing_value=missing_value,
        variables=variables,
        vector_pairs=vector_pairs,
        skip_non_horizontal=skip_non_horizontal,
        src_mask=src_mask,
        method_kwargs=method_kwargs,
    ) as (
        src_obj,
        src_ds,
        _,
        _,
        _,
        candidate_vars,
        rg,
        scalar_vars,
        pairs,
        _,
        horiz_specs,
    ):
        if zarr_format is None or int(zarr_format) == 3:
            if importlib.util.find_spec("zarr") is not None:
                zarr_mod = _import_zarr()
                sharding_ok = (
                    _resolve_zarr_format(zarr_mod, zarr_format) == 3
                    and _zarr_major_version(zarr_mod) >= 3
                )
            else:
                sharding_ok = True
        else:
            sharding_ok = False

        exec_kwargs: dict[str, Any] = {
            "target_grid": target_grid,
            "regridder": rg,
            "source_grid": source_grid,
            "method": method,
            "ntrunc": ntrunc,
            "chunk_size": chunk_size,
            "missing_policy": missing_policy,
            "nonlinear": nonlinear,
            "polar_mode": polar_mode,
            "missing_value": missing_value,
            "chunks": chunks,
            "batch_size": batch_size,
            "max_mem": max_mem,
            "variables": variables,
            "vector_pairs": vector_pairs,
            "vertical_fn": vertical_fn,
            "output_store": output_store,
            "zarr_format": zarr_format,
            "mode": mode,
            "overwrite": overwrite,
            "consolidated": consolidated,
            "commit_message": commit_message,
            "keep_attrs": keep_attrs,
            "skip_non_horizontal": skip_non_horizontal,
            "rotate_from_grid": rotate_from_grid,
            "rotate_to_grid": rotate_to_grid,
            "src_mask": src_mask,
            "group": group,
            "source_group": source_group,
            "target_group": target_group,
            "encoding": encoding,
            "temp_store": temp_store,
            "num_workers": num_workers,
            "num_threads": num_threads,
            "extra_private_bytes": extra_private_bytes,
            "shared_mmap_bytes": shared_mmap_bytes,
            "total_levels": total_levels,
            "per_level_bytes": per_level_bytes,
            "storage_chunk_levels": storage_chunk_levels,
            "prefetch_buffers": prefetch_buffers,
            "clamp_low_ram": clamp_low_ram,
            "memory_estimate": memory_estimate,
            "accumulator": accumulator,
            "policy": policy,
            **method_kwargs,
        }
        with scoped_threads(num_threads):
            plan, _, _, _, _ = _compute_stream_plan(
                src_obj,
                src_ds,
                rg,
                scalar_vars=scalar_vars,
                vector_pairs=pairs,
                horiz_specs=horiz_specs,
                candidate_vars=candidate_vars,
                chunks=chunks,
                batch_size=batch_size,
                max_mem=max_mem,
                vertical_fn=vertical_fn,
                zarr_format=zarr_format,
                zarr_v3_sharding_available=sharding_ok,
                num_workers=num_workers,
                extra_private_bytes=extra_private_bytes,
                shared_mmap_bytes=shared_mmap_bytes,
                total_levels=total_levels,
                per_level_bytes=per_level_bytes,
                storage_chunk_levels=storage_chunk_levels,
                prefetch_buffers=prefetch_buffers,
                clamp_low_ram=clamp_low_ram,
                memory_estimate=memory_estimate,
                accumulator=accumulator,
                policy=policy,
                chunk_size=chunk_size,
                exec_source=source,
                exec_kwargs=exec_kwargs,
            )
        return plan


@overload
def stream_regrid(
    source: xr.DataArray,
    *,
    target_grid: Any = None,
    regridder: Regridder | None = None,
    source_grid: Any = None,
    method: str = "linear",
    ntrunc: int | None = None,
    chunk_size: int | Literal["auto"] | None = "auto",
    missing_policy: str = "error",
    nonlinear: str | None = None,
    polar_mode: str = "legacy",
    missing_value: Any = None,
    chunks: Any = None,
    batch_size: int | str | None = "auto",
    max_mem: int | float | str | None = "auto",
    variables: Sequence[str] | None = None,
    vector_pairs: Any = None,
    vertical_fn: Any = None,
    output_store: None = None,
    zarr_format: int | None = 3,
    mode: str = "w",
    overwrite: bool = False,
    consolidated: bool | None = None,
    commit_message: str | None = None,
    keep_attrs: bool = True,
    skip_non_horizontal: bool = True,
    rotate_from_grid: bool = False,
    rotate_to_grid: bool = False,
    src_mask: Any = None,
    group: str | None = None,
    source_group: str | None = None,
    target_group: str | None = None,
    encoding: Mapping[str, Any] | None = None,
    temp_store: Any = None,
    num_workers: int | None = None,
    num_threads: int | None = None,
    extra_private_bytes: int = 0,
    shared_mmap_bytes: int | None = None,
    total_levels: int | None = None,
    per_level_bytes: int | None = None,
    storage_chunk_levels: int | None = None,
    prefetch_buffers: int = 1,
    clamp_low_ram: bool | None = None,
    memory_estimate: Any = None,
    accumulator: Any = None,
    policy: Any = None,
    **method_kwargs: Any,
) -> xr.DataArray: ...


@overload
def stream_regrid(
    source: xr.DataArray,
    *,
    target_grid: Any = None,
    regridder: Regridder | None = None,
    source_grid: Any = None,
    method: str = "linear",
    ntrunc: int | None = None,
    chunk_size: int | Literal["auto"] | None = "auto",
    missing_policy: str = "error",
    nonlinear: str | None = None,
    polar_mode: str = "legacy",
    missing_value: Any = None,
    chunks: Any = None,
    batch_size: int | str | None = "auto",
    max_mem: int | float | str | None = "auto",
    variables: Sequence[str] | None = None,
    vector_pairs: Any = None,
    vertical_fn: Any = None,
    output_store: str | os.PathLike[str] | Mapping[Any, Any],
    zarr_format: int | None = 3,
    mode: str = "w",
    overwrite: bool = False,
    consolidated: bool | None = None,
    commit_message: str | None = None,
    keep_attrs: bool = True,
    skip_non_horizontal: bool = True,
    rotate_from_grid: bool = False,
    rotate_to_grid: bool = False,
    src_mask: Any = None,
    group: str | None = None,
    source_group: str | None = None,
    target_group: str | None = None,
    encoding: Mapping[str, Any] | None = None,
    temp_store: Any = None,
    num_workers: int | None = None,
    num_threads: int | None = None,
    extra_private_bytes: int = 0,
    shared_mmap_bytes: int | None = None,
    total_levels: int | None = None,
    per_level_bytes: int | None = None,
    storage_chunk_levels: int | None = None,
    prefetch_buffers: int = 1,
    clamp_low_ram: bool | None = None,
    memory_estimate: Any = None,
    accumulator: Any = None,
    policy: Any = None,
    **method_kwargs: Any,
) -> xr.Dataset: ...


@overload
def stream_regrid(
    source: xr.Dataset | str | os.PathLike[str] | Mapping[Any, Any],
    *,
    target_grid: Any = None,
    regridder: Regridder | None = None,
    source_grid: Any = None,
    method: str = "linear",
    ntrunc: int | None = None,
    chunk_size: int | Literal["auto"] | None = "auto",
    missing_policy: str = "error",
    nonlinear: str | None = None,
    polar_mode: str = "legacy",
    missing_value: Any = None,
    chunks: Any = None,
    batch_size: int | str | None = "auto",
    max_mem: int | float | str | None = "auto",
    variables: Sequence[str] | None = None,
    vector_pairs: Any = None,
    vertical_fn: Any = None,
    output_store: Any = None,
    zarr_format: int | None = 3,
    mode: str = "w",
    overwrite: bool = False,
    consolidated: bool | None = None,
    commit_message: str | None = None,
    keep_attrs: bool = True,
    skip_non_horizontal: bool = True,
    rotate_from_grid: bool = False,
    rotate_to_grid: bool = False,
    src_mask: Any = None,
    group: str | None = None,
    source_group: str | None = None,
    target_group: str | None = None,
    encoding: Mapping[str, Any] | None = None,
    temp_store: Any = None,
    num_workers: int | None = None,
    num_threads: int | None = None,
    extra_private_bytes: int = 0,
    shared_mmap_bytes: int | None = None,
    total_levels: int | None = None,
    per_level_bytes: int | None = None,
    storage_chunk_levels: int | None = None,
    prefetch_buffers: int = 1,
    clamp_low_ram: bool | None = None,
    memory_estimate: Any = None,
    accumulator: Any = None,
    policy: Any = None,
    **method_kwargs: Any,
) -> xr.Dataset: ...


@overload
def stream_regrid(
    source: Any,
    *,
    target_grid: Any = None,
    regridder: Regridder | None = None,
    source_grid: Any = None,
    method: str = "linear",
    ntrunc: int | None = None,
    chunk_size: int | Literal["auto"] | None = "auto",
    missing_policy: str = "error",
    nonlinear: str | None = None,
    polar_mode: str = "legacy",
    missing_value: Any = None,
    chunks: Any = None,
    batch_size: int | str | None = "auto",
    max_mem: int | float | str | None = "auto",
    variables: Sequence[str] | None = None,
    vector_pairs: Any = None,
    vertical_fn: Any = None,
    output_store: Any = None,
    zarr_format: int | None = 3,
    mode: str = "w",
    overwrite: bool = False,
    consolidated: bool | None = None,
    commit_message: str | None = None,
    keep_attrs: bool = True,
    skip_non_horizontal: bool = True,
    rotate_from_grid: bool = False,
    rotate_to_grid: bool = False,
    src_mask: Any = None,
    group: str | None = None,
    source_group: str | None = None,
    target_group: str | None = None,
    encoding: Mapping[str, Any] | None = None,
    temp_store: Any = None,
    num_workers: int | None = None,
    num_threads: int | None = None,
    extra_private_bytes: int = 0,
    shared_mmap_bytes: int | None = None,
    total_levels: int | None = None,
    per_level_bytes: int | None = None,
    storage_chunk_levels: int | None = None,
    prefetch_buffers: int = 1,
    clamp_low_ram: bool | None = None,
    memory_estimate: Any = None,
    accumulator: Any = None,
    policy: Any = None,
    **method_kwargs: Any,
) -> xr.DataArray | xr.Dataset: ...


def stream_regrid(
    source: Any,
    *,
    target_grid: Any = None,
    regridder: Regridder | None = None,
    source_grid: Any = None,
    method: str = "linear",
    ntrunc: int | None = None,
    chunk_size: int | Literal["auto"] | None = "auto",
    missing_policy: str = "error",
    nonlinear: str | None = None,
    polar_mode: str = "legacy",
    missing_value: Any = None,
    chunks: Any = None,
    batch_size: int | str | None = "auto",
    max_mem: int | float | str | None = "auto",
    variables: Sequence[str] | None = None,
    vector_pairs: Any = None,
    vertical_fn: Any = None,
    output_store: Any = None,
    zarr_format: int | None = 3,
    mode: str = "w",
    overwrite: bool = False,
    consolidated: bool | None = None,
    commit_message: str | None = None,
    keep_attrs: bool = True,
    skip_non_horizontal: bool = True,
    rotate_from_grid: bool = False,
    rotate_to_grid: bool = False,
    src_mask: Any = None,
    group: str | None = None,
    source_group: str | None = None,
    target_group: str | None = None,
    encoding: Mapping[str, Any] | None = None,
    temp_store: Any = None,
    num_workers: int | None = None,
    num_threads: int | None = None,
    extra_private_bytes: int = 0,
    shared_mmap_bytes: int | None = None,
    total_levels: int | None = None,
    per_level_bytes: int | None = None,
    storage_chunk_levels: int | None = None,
    prefetch_buffers: int = 1,
    clamp_low_ram: bool | None = None,
    memory_estimate: Any = None,
    accumulator: Any = None,
    policy: Any = None,
    **method_kwargs: Any,
) -> xr.DataArray | xr.Dataset:
    """Stream out-of-core horizontal (and optional vertical) regridding over xarray, Zarr v3, or Icechunk.

    Plans swap-safe outer batch windows via :func:`plan_stream_regrid`, adapts batch
    sizes online via a closed-loop RSS governor, streams scalar and coupled
    ``vector_pairs`` directly into memory, Zarr v3 sharded stores, or two-stage
    temporary rechunking stores, and commits Icechunk sessions atomically.
    """
    eff_target_group = target_group if target_group is not None else group
    chunks = _normalize_chunks_spec(chunks)

    with _open_resolved_stream_source(
        source,
        source_group=source_group,
        group=group,
        target_grid=target_grid,
        regridder=regridder,
        source_grid=source_grid,
        method=method,
        ntrunc=ntrunc,
        chunk_size=chunk_size,
        missing_policy=missing_policy,
        nonlinear=nonlinear,
        polar_mode=polar_mode,
        missing_value=missing_value,
        variables=variables,
        vector_pairs=vector_pairs,
        skip_non_horizontal=skip_non_horizontal,
        src_mask=src_mask,
        method_kwargs=method_kwargs,
    ) as (
        src_obj,
        src_ds,
        was_dataarray,
        da_var_name,
        opened_from_store,
        candidate_vars,
        rg,
        scalar_vars,
        pairs,
        non_horiz_vars,
        horiz_specs,
    ):
        target_info = (
            _resolve_output_target(
                output_store,
                target_group=eff_target_group,
                zarr_format=zarr_format,
                mode=mode,
                overwrite=overwrite,
                consolidated=consolidated,
            )
            if output_store is not None
            else None
        )

        sharding_ok = bool(
            target_info is not None
            and target_info["zarr_format"] == 3
            and target_info["zarr_major"] >= 3
        )
        with scoped_threads(num_threads):
            plan, stream_dims, stream_shape, explicit_batch_size, explicit_max_mem = (
                _compute_stream_plan(
                    src_obj,
                    src_ds,
                    rg,
                    scalar_vars=scalar_vars,
                    vector_pairs=pairs,
                    horiz_specs=horiz_specs,
                    candidate_vars=candidate_vars,
                    chunks=chunks,
                    batch_size=batch_size,
                    max_mem=max_mem,
                    vertical_fn=vertical_fn,
                    zarr_format=zarr_format,
                    zarr_v3_sharding_available=sharding_ok,
                    num_workers=num_workers,
                    extra_private_bytes=extra_private_bytes,
                    shared_mmap_bytes=shared_mmap_bytes,
                    total_levels=total_levels,
                    per_level_bytes=per_level_bytes,
                    storage_chunk_levels=storage_chunk_levels,
                    prefetch_buffers=prefetch_buffers,
                    clamp_low_ram=clamp_low_ram,
                    memory_estimate=memory_estimate,
                    accumulator=accumulator,
                    policy=policy,
                    chunk_size=chunk_size,
                )
            )

            is_auto_cs = (
                isinstance(chunk_size, str) and chunk_size.strip().lower() == "auto"
            )
            eff_cs: int | Literal["auto"] | None = (
                rg.chunk_size if (regridder is not None and is_auto_cs) else chunk_size
            )
            if (
                accumulator is not None
                and isinstance(eff_cs, str)
                and eff_cs.strip().lower() == "auto"
                and plan.vertical_chunk_levels is not None
            ):
                eff_cs = max(1, int(plan.vertical_chunk_levels))

            if target_info is None:
                return _stream_in_memory(
                    src_obj,
                    rg,
                    was_dataarray=was_dataarray,
                    opened_from_store=opened_from_store,
                    variables=variables,
                    skip_non_horizontal=skip_non_horizontal,
                    scalar_vars=scalar_vars,
                    vector_pairs=pairs,
                    non_horiz_vars=non_horiz_vars,
                    horiz_specs=horiz_specs,
                    chunks=chunks,
                    batch_size=explicit_batch_size,
                    vertical_fn=vertical_fn,
                    keep_attrs=keep_attrs,
                    rotate_from_grid=rotate_from_grid,
                    rotate_to_grid=rotate_to_grid,
                    src_mask=src_mask,
                    chunk_size=eff_cs,
                    plan=plan,
                    explicit_batch_size=explicit_batch_size,
                    num_threads=num_threads,
                    has_accumulator=(accumulator is not None),
                )

            exec_ctx = _StreamExecCtx(
                src_obj=src_obj,
                src_ds=src_ds,
                rg=rg,
                was_dataarray=was_dataarray,
                da_var_name=da_var_name,
                opened_from_store=opened_from_store,
                scalar_vars=scalar_vars,
                pairs=pairs,
                non_horiz_vars=non_horiz_vars,
                horiz_specs=horiz_specs,
                stream_dims=stream_dims,
                stream_shape=stream_shape,
                plan=plan,
                explicit_batch_size=explicit_batch_size,
                explicit_max_mem=explicit_max_mem,
                chunks=chunks,
                vertical_fn=vertical_fn,
                keep_attrs=keep_attrs,
                rotate_from_grid=rotate_from_grid,
                rotate_to_grid=rotate_to_grid,
                src_mask=src_mask,
                eff_cs=eff_cs,
                encoding=encoding,
                commit_message=commit_message,
                num_threads=num_threads,
            )
            if plan.strategy == "two_stage_temp_store":
                return _execute_two_stage_rechunk(
                    exec_ctx,
                    target_info,
                    output_store=output_store,
                    temp_store=temp_store,
                )

            return _stream_to_zarr_direct(
                exec_ctx,
                target_info,
                batch_size_map=plan.batch_sizes,
                write_chunk_map=plan.write_chunks,
                shard_chunk_map=plan.shard_chunks,
            )


def regrid_zarr(
    source_store: Any,
    target_store: Any,
    *,
    target_grid: Any = None,
    regridder: Regridder | None = None,
    source_grid: Any = None,
    method: str = "linear",
    ntrunc: int | None = None,
    chunk_size: int | Literal["auto"] | None = "auto",
    missing_policy: str = "error",
    nonlinear: str | None = None,
    polar_mode: str = "legacy",
    missing_value: Any = None,
    chunks: Any = None,
    batch_size: int | str | None = "auto",
    max_mem: int | float | str | None = "auto",
    variables: Sequence[str] | None = None,
    vector_pairs: Any = None,
    vertical_fn: Any = None,
    zarr_format: int | None = 3,
    mode: str = "w",
    overwrite: bool = False,
    consolidated: bool | None = None,
    commit_message: str | None = None,
    keep_attrs: bool = True,
    skip_non_horizontal: bool = True,
    rotate_from_grid: bool = False,
    rotate_to_grid: bool = False,
    src_mask: Any = None,
    source_group: str | None = None,
    target_group: str | None = None,
    encoding: Mapping[str, Any] | None = None,
    temp_store: Any = None,
    num_workers: int | None = None,
    num_threads: int | None = None,
    extra_private_bytes: int = 0,
    shared_mmap_bytes: int | None = None,
    total_levels: int | None = None,
    per_level_bytes: int | None = None,
    storage_chunk_levels: int | None = None,
    prefetch_buffers: int = 1,
    clamp_low_ram: bool | None = None,
    memory_estimate: Any = None,
    accumulator: Any = None,
    policy: Any = None,
    **method_kwargs: Any,
) -> xr.Dataset:
    """Regrid a Zarr v3 / Icechunk store out-of-core into ``target_store``.

    High-level store-to-store entry point delegating to :func:`stream_regrid`.
    """
    if target_store is None:
        raise ValueError("target_store is required")
    return stream_regrid(
        source_store,
        target_grid=target_grid,
        regridder=regridder,
        source_grid=source_grid,
        method=method,
        ntrunc=ntrunc,
        chunk_size=chunk_size,
        missing_policy=missing_policy,
        nonlinear=nonlinear,
        polar_mode=polar_mode,
        missing_value=missing_value,
        chunks=chunks,
        batch_size=batch_size,
        max_mem=max_mem,
        variables=variables,
        vector_pairs=vector_pairs,
        vertical_fn=vertical_fn,
        output_store=target_store,
        zarr_format=zarr_format,
        mode=mode,
        overwrite=overwrite,
        consolidated=consolidated,
        commit_message=commit_message,
        keep_attrs=keep_attrs,
        skip_non_horizontal=skip_non_horizontal,
        rotate_from_grid=rotate_from_grid,
        rotate_to_grid=rotate_to_grid,
        src_mask=src_mask,
        source_group=source_group,
        target_group=target_group,
        encoding=encoding,
        temp_store=temp_store,
        num_workers=num_workers,
        num_threads=num_threads,
        extra_private_bytes=extra_private_bytes,
        shared_mmap_bytes=shared_mmap_bytes,
        total_levels=total_levels,
        per_level_bytes=per_level_bytes,
        storage_chunk_levels=storage_chunk_levels,
        prefetch_buffers=prefetch_buffers,
        clamp_low_ram=clamp_low_ram,
        memory_estimate=memory_estimate,
        accumulator=accumulator,
        policy=policy,
        **method_kwargs,
    )


__all__ = [
    "CooperativeHostLease",
    "CooperativeLedgerSnapshot",
    "StreamRegridPlan",
    "WorkerPoolPlan",
    "configure_worker_env",
    "plan_stream_regrid",
    "plan_worker_pool",
    "probe_system_memory",
    "read_cooperative_ledger",
    "regrid_zarr",
    "stream_regrid",
]
