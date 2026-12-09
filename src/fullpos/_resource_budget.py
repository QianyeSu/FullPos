"""Thread- and async-safe ``contextvars``-backed resource budget scoping."""

from __future__ import annotations

import contextvars
import numbers
import os
from collections.abc import Mapping
from dataclasses import asdict, dataclass, fields
import math
from typing import Any

from ._runtime_config import parse_memory_size_bytes

_ACTIVE_RESOURCE_BUDGET: contextvars.ContextVar[ResourceBudget | None] = (
    contextvars.ContextVar("fullpos_active_resource_budget", default=None)
)

_THREAD_ENV_NAMES: tuple[str, ...] = ("FULLPOS_NUM_THREADS", "SKYBORN_NUM_THREADS")


def _parse_positive_threads(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, numbers.Integral) or int(value) <= 0:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    return int(value)


def _read_env_num_threads() -> int | None:
    for env_name in _THREAD_ENV_NAMES:
        raw = os.environ.get(env_name)
        if raw is None:
            continue
        trimmed = raw.strip()
        if not trimmed:
            continue
        try:
            parsed = int(trimmed)
        except ValueError as exc:
            raise ValueError(f"{env_name} must be a positive integer, got {trimmed!r}") from exc
        if parsed <= 0:
            raise ValueError(f"{env_name} must be a positive integer, got {trimmed!r}")
        return parsed
    return None


_PLANNER_RATIO_FIELDS: tuple[str, ...] = (
    "node_headroom_ratio",
    "auto_budget_ratio",
    "high_watermark_ratio",
    "spike_budget_ratio",
    "batch_coalesce_ratio",
    "vertical_grow_ratio",
)
_PLANNER_BYTES_FIELDS: frozenset[str] = frozenset(
    {
        "low_ram_ceiling_bytes",
        "ultra_low_ram_ceiling_bytes",
        "worker_min_budget_bytes",
        "knee_cap_bytes",
        "knee_cap_per_cpu_bytes",
        "knee_cap_min_bytes",
        "knee_cap_max_bytes",
    }
)
_PLANNER_POLICY_ALIASES: dict[str, str] = {
    "spike_ratio": "spike_budget_ratio",
    "grow_ratio": "vertical_grow_ratio",
}


@dataclass(frozen=True, slots=True)
class PlannerPolicy:
    """Tunable ratios and byte thresholds for streaming/worker planning and RSS governors."""

    node_headroom_ratio: float = 0.70
    auto_budget_ratio: float = 0.50
    high_watermark_ratio: float = 0.80
    spike_multiplier: float = 2.0
    spike_budget_ratio: float = 0.45
    batch_coalesce_ratio: float = 0.25
    vertical_grow_ratio: float = 0.35
    low_ram_ceiling_bytes: int = 32 * 1024**3
    ultra_low_ram_ceiling_bytes: int = 4 * 1024**3
    worker_min_budget_bytes: int = 64 * 1024**2
    knee_cap_bytes: int | None = None
    knee_cap_per_cpu_bytes: int = 8 * 1024**2
    knee_cap_min_bytes: int = 64 * 1024**2
    knee_cap_max_bytes: int = 256 * 1024**2

    def __post_init__(self) -> None:
        for name in _PLANNER_RATIO_FIELDS:
            val = getattr(self, name)
            if isinstance(val, bool) or not isinstance(val, numbers.Real):
                raise ValueError(f"PlannerPolicy.{name} must be a real number, got {val!r}")
            r = float(val)
            if not math.isfinite(r) or r <= 0.0 or r > 1.0:
                raise ValueError(f"PlannerPolicy.{name} must lie in (0.0, 1.0], got {r}")
        if isinstance(self.spike_multiplier, bool) or not isinstance(self.spike_multiplier, numbers.Real):
            raise ValueError(
                f"PlannerPolicy.spike_multiplier must be a real number, got {self.spike_multiplier!r}"
            )
        sm = float(self.spike_multiplier)
        if not math.isfinite(sm) or sm <= 0.0:
            raise ValueError(
                f"PlannerPolicy.spike_multiplier must be finite and > 0.0, got {sm}"
            )
        for name in (
            "low_ram_ceiling_bytes",
            "ultra_low_ram_ceiling_bytes",
            "worker_min_budget_bytes",
            "knee_cap_per_cpu_bytes",
            "knee_cap_min_bytes",
            "knee_cap_max_bytes",
        ):
            bval = getattr(self, name)
            if isinstance(bval, bool) or not isinstance(bval, numbers.Integral):
                raise ValueError(f"PlannerPolicy.{name} must be an integer, got {bval!r}")
        if self.low_ram_ceiling_bytes < 0:
            raise ValueError(
                f"PlannerPolicy.low_ram_ceiling_bytes must be >= 0, got {self.low_ram_ceiling_bytes}"
            )
        if self.ultra_low_ram_ceiling_bytes < 0:
            raise ValueError(
                f"PlannerPolicy.ultra_low_ram_ceiling_bytes must be >= 0, got {self.ultra_low_ram_ceiling_bytes}"
            )
        if self.worker_min_budget_bytes <= 0:
            raise ValueError("PlannerPolicy.worker_min_budget_bytes must be >= 1")
        if self.knee_cap_bytes is not None:
            if isinstance(self.knee_cap_bytes, bool) or not isinstance(
                self.knee_cap_bytes, numbers.Integral
            ):
                raise ValueError(
                    f"PlannerPolicy.knee_cap_bytes must be an integer or None, got {self.knee_cap_bytes!r}"
                )
            if self.knee_cap_bytes <= 0:
                raise ValueError("PlannerPolicy.knee_cap_bytes must be >= 1 when set")
        if self.knee_cap_per_cpu_bytes <= 0:
            raise ValueError("PlannerPolicy.knee_cap_per_cpu_bytes must be >= 1")
        if self.knee_cap_min_bytes <= 0:
            raise ValueError("PlannerPolicy.knee_cap_min_bytes must be >= 1")
        if self.knee_cap_max_bytes < self.knee_cap_min_bytes:
            raise ValueError(
                f"PlannerPolicy.knee_cap_max_bytes ({self.knee_cap_max_bytes}) must be >= knee_cap_min_bytes ({self.knee_cap_min_bytes})"
            )

    def to_dict(self) -> dict[str, Any]:
        """Return a plain dictionary representation matching ``fullpos_core::planner::PlannerPolicy``."""
        return asdict(self)


_DEFAULT_PLANNER_POLICY = PlannerPolicy()
_PLANNER_POLICY_FIELDS = frozenset(f.name for f in fields(PlannerPolicy))


def coerce_planner_policy(
    policy: PlannerPolicy | Mapping[str, Any] | str | None,
) -> PlannerPolicy | None:
    """Normalize ``policy`` (``None`` / ``'auto'`` / :class:`PlannerPolicy` / mapping) into :class:`PlannerPolicy`."""
    if policy is None:
        return None
    if isinstance(policy, PlannerPolicy):
        return policy
    if isinstance(policy, str):
        if policy.strip().lower() == "auto":
            return _DEFAULT_PLANNER_POLICY
        raise ValueError(f"policy string must be 'auto', got {policy!r}")
    if isinstance(policy, Mapping):
        resolved: dict[str, Any] = {}
        for raw_key, raw_val in policy.items():
            key = _PLANNER_POLICY_ALIASES.get(raw_key, raw_key)
            if key not in _PLANNER_POLICY_FIELDS:
                raise ValueError(f"Unknown PlannerPolicy field: {raw_key!r}")
            if key in resolved:
                raise ValueError(f"Duplicate PlannerPolicy field specified via alias: {raw_key!r}")
            if raw_val is None or (isinstance(raw_val, str) and raw_val.strip().lower() == "auto"):
                resolved[key] = getattr(_DEFAULT_PLANNER_POLICY, key)
            elif key in _PLANNER_BYTES_FIELDS:
                if isinstance(raw_val, str):
                    resolved[key] = parse_memory_size_bytes(raw_val, name=f"PlannerPolicy.{key}")
                elif isinstance(raw_val, bool) or not isinstance(raw_val, numbers.Integral):
                    raise ValueError(f"PlannerPolicy.{key} must be an integer or size string, got {raw_val!r}")
                else:
                    resolved[key] = int(raw_val)
            else:
                if isinstance(raw_val, bool) or not isinstance(raw_val, numbers.Real):
                    raise ValueError(f"PlannerPolicy.{key} must be a real number, got {raw_val!r}")
                resolved[key] = float(raw_val)
        return PlannerPolicy(**resolved)
    raise TypeError(
        f"policy must be a PlannerPolicy, Mapping, 'auto', or None; got {type(policy).__name__!r}"
    )


@dataclass(frozen=True, slots=True)
class ResourceBudget:
    """Resolved scoped overrides active inside ``with fullpos.resource_budget(...):``."""

    max_mem: int | float | str | None = None
    num_workers: int | None = None
    threads_per_worker: int | None = None
    shared_mmap_bytes: int | None = None
    extra_private_bytes: int | None = None
    clamp_low_ram: bool | None = None
    prefer_physical_cores: bool | None = None
    storage_chunk_levels: int | None = None
    prefetch_buffers: int | None = None
    vertical_chunk_levels: int | None = None
    cooperative_ledger: bool | str | os.PathLike[str] | Any | None = None
    policy: PlannerPolicy | None = None

    @property
    def max_threads(self) -> int | None:
        return self.threads_per_worker

    @property
    def num_threads(self) -> int | None:
        return self.threads_per_worker


def get_active_resource_budget() -> ResourceBudget | None:
    """Return the currently active :class:`ResourceBudget` or ``None``."""
    return _ACTIVE_RESOURCE_BUDGET.get()


def resolve_budget_value(
    explicit: Any,
    budget: ResourceBudget | None,
    attr: str,
    default: Any = None,
    *,
    is_default: bool = False,
) -> Any:
    """Resolve an option with ``explicit > active ResourceBudget > default`` precedence."""
    if not is_default and explicit is not None:
        return explicit
    if budget is not None:
        bval = getattr(budget, attr, None)
        if bval is not None:
            return bval
    return explicit if (is_default and explicit is not None) else default


def resolve_planner_policy_dict(
    explicit_policy: Any,
    budget: ResourceBudget | None = None,
) -> tuple[PlannerPolicy | None, dict[str, Any] | None]:
    """Resolve ``policy`` with ``explicit > ResourceBudget`` precedence into ``(policy_obj, dict)``."""
    eff = resolve_budget_value(explicit_policy, budget, "policy")
    obj = coerce_planner_policy(eff)
    return obj, (None if obj is None else obj.to_dict())


def unwrap_memory_estimate(est: Any) -> dict[str, int]:
    """Normalize a native ``StreamingMemoryEstimate`` or mapping into plain integer byte fields."""
    if isinstance(est, Mapping):
        return {
            "state_bytes": int(est["state_bytes"]),
            "tile_scratch_bytes": int(est["tile_scratch_bytes"]),
            "nlev": int(est["nlev"]),
            "per_level_input_bytes": int(est["per_level_input_bytes"]),
        }
    return {
        "state_bytes": int(est.state_bytes),
        "tile_scratch_bytes": int(est.tile_scratch_bytes),
        "nlev": int(est.nlev),
        "per_level_input_bytes": int(est.per_level_input_bytes),
    }


def _extract_from_plan_or_mapping(obj: Any) -> dict[str, Any]:
    if obj is None:
        return {}
    if isinstance(obj, ResourceBudget):
        return {
            "max_mem": obj.max_mem,
            "num_workers": obj.num_workers,
            "threads_per_worker": obj.threads_per_worker,
            "shared_mmap_bytes": obj.shared_mmap_bytes,
            "extra_private_bytes": obj.extra_private_bytes,
            "clamp_low_ram": obj.clamp_low_ram,
            "prefer_physical_cores": obj.prefer_physical_cores,
            "storage_chunk_levels": obj.storage_chunk_levels,
            "prefetch_buffers": obj.prefetch_buffers,
            "vertical_chunk_levels": obj.vertical_chunk_levels,
            "cooperative_ledger": obj.cooperative_ledger,
            "policy": obj.policy,
        }
    getter = obj.get if isinstance(obj, Mapping) else lambda k: getattr(obj, k, None)
    out: dict[str, Any] = {}
    max_mem_val = getter("max_mem")
    est_rss_val = getter("estimated_total_rss_bytes")
    budget_bytes_val = getter("budget_bytes")
    nw_val = getter("num_workers")
    if max_mem_val is not None:
        out["max_mem"] = max_mem_val
    elif est_rss_val is not None:
        out["max_mem"] = int(est_rss_val)
    elif budget_bytes_val is not None:
        nw = int(nw_val or 1)
        out["max_mem"] = int(budget_bytes_val) * max(1, nw)
    if nw_val is not None:
        out["num_workers"] = int(nw_val)
    for tkey in ("num_threads", "threads_per_worker", "max_threads", "rayon_threads_per_worker"):
        tval = getter(tkey)
        if tval is not None:
            out["threads_per_worker"] = int(tval)
            break
    for key in (
        "shared_mmap_bytes",
        "extra_private_bytes",
        "storage_chunk_levels",
        "prefetch_buffers",
        "vertical_chunk_levels",
    ):
        val = getter(key)
        if val is not None:
            out[key] = int(val)
    for bkey in ("clamp_low_ram", "prefer_physical_cores"):
        bval = getter(bkey)
        if bval is not None:
            out[bkey] = bool(bval)
    if getter("cooperative_ledger") is not None:
        out["cooperative_ledger"] = getter("cooperative_ledger")
    elif getter("cooperative_ledger_dir") is not None:
        out["cooperative_ledger"] = getter("cooperative_ledger_dir")
    if getter("policy") is not None:
        out["policy"] = coerce_planner_policy(getter("policy"))
    return out


class resource_budget:
    """Nestable ``contextvars`` context manager for overriding planner/streaming budgets.

    Accepts a duck-typed plan/mapping (e.g. :class:`WorkerPoolPlan`,
    :class:`StreamRegridPlan`, or ``dict``) and/or explicit keyword overrides
    applying precedence:
    ``explicit per-call param > active resource_budget > env vars > auto-planner``.
    """

    def __init__(
        self,
        plan_or_budget: Any = None,
        *,
        max_mem: int | float | str | None = None,
        num_workers: int | None = None,
        max_threads: int | None = None,
        num_threads: int | None = None,
        threads_per_worker: int | None = None,
        shared_mmap_bytes: int | None = None,
        extra_private_bytes: int | None = None,
        clamp_low_ram: bool | None = None,
        prefer_physical_cores: bool | None = None,
        storage_chunk_levels: int | None = None,
        prefetch_buffers: int | None = None,
        vertical_chunk_levels: int | None = None,
        cooperative_ledger: bool | str | os.PathLike[str] | Any | None = None,
        policy: PlannerPolicy | Mapping[str, Any] | str | None = None,
    ) -> None:
        parent = get_active_resource_budget()
        base: dict[str, Any] = _extract_from_plan_or_mapping(parent)
        base.update({k: v for k, v in _extract_from_plan_or_mapping(plan_or_budget).items() if v is not None})

        raw_threads = (
            num_threads
            if num_threads is not None
            else (threads_per_worker if threads_per_worker is not None else max_threads)
        )
        eff_threads = (
            _parse_positive_threads(raw_threads, "num_threads") if raw_threads is not None else None
        )
        explicit: dict[str, Any] = {
            "max_mem": max_mem,
            "num_workers": int(num_workers) if num_workers is not None else None,
            "threads_per_worker": eff_threads,
            "shared_mmap_bytes": int(shared_mmap_bytes) if shared_mmap_bytes is not None else None,
            "extra_private_bytes": int(extra_private_bytes) if extra_private_bytes is not None else None,
            "clamp_low_ram": bool(clamp_low_ram) if clamp_low_ram is not None else None,
            "prefer_physical_cores": bool(prefer_physical_cores) if prefer_physical_cores is not None else None,
            "storage_chunk_levels": int(storage_chunk_levels) if storage_chunk_levels is not None else None,
            "prefetch_buffers": int(prefetch_buffers) if prefetch_buffers is not None else None,
            "vertical_chunk_levels": int(vertical_chunk_levels) if vertical_chunk_levels is not None else None,
            "cooperative_ledger": cooperative_ledger,
            "policy": coerce_planner_policy(policy) if policy is not None else None,
        }
        for k, v in explicit.items():
            if v is not None:
                base[k] = v
        if base.get("threads_per_worker") is not None:
            base["threads_per_worker"] = _parse_positive_threads(
                base["threads_per_worker"], "num_threads"
            )

        self.budget = ResourceBudget(
            max_mem=base.get("max_mem"),
            num_workers=base.get("num_workers"),
            threads_per_worker=base.get("threads_per_worker"),
            shared_mmap_bytes=base.get("shared_mmap_bytes"),
            extra_private_bytes=base.get("extra_private_bytes"),
            clamp_low_ram=base.get("clamp_low_ram"),
            prefer_physical_cores=base.get("prefer_physical_cores"),
            storage_chunk_levels=base.get("storage_chunk_levels"),
            prefetch_buffers=base.get("prefetch_buffers"),
            vertical_chunk_levels=base.get("vertical_chunk_levels"),
            cooperative_ledger=base.get("cooperative_ledger"),
            policy=base.get("policy"),
        )
        self._token: contextvars.Token[ResourceBudget | None] | None = None
        self._has_prev_rust_threads = False
        self._prev_rust_threads: int | None = None

    def __enter__(self) -> ResourceBudget:
        self._token = _ACTIVE_RESOURCE_BUDGET.set(self.budget)
        try:
            eff = active_num_threads()
            if eff is not None:
                self._prev_rust_threads = _set_rust_scoped_threads(eff)
                self._has_prev_rust_threads = True
        except BaseException:
            _ACTIVE_RESOURCE_BUDGET.reset(self._token)
            self._token = None
            self._has_prev_rust_threads = False
            self._prev_rust_threads = None
            raise
        return self.budget

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        try:
            if self._has_prev_rust_threads:
                _set_rust_scoped_threads(self._prev_rust_threads)
        finally:
            self._has_prev_rust_threads = False
            self._prev_rust_threads = None
            if self._token is not None:
                _ACTIVE_RESOURCE_BUDGET.reset(self._token)
                self._token = None


def _set_rust_scoped_threads(n: int | None) -> int | None:
    from . import _fullpos_rs

    return _fullpos_rs.set_scoped_threads(n)


def active_num_threads(num_threads: int | None = None) -> int | None:
    """Resolve effective scoped Rayon threads using 4-level precedence.

    Precedence:
    ``explicit num_threads > active resource_budget > FULLPOS_NUM_THREADS / SKYBORN_NUM_THREADS > None``.
    """
    if num_threads is not None:
        return _parse_positive_threads(num_threads, "num_threads")
    budget = get_active_resource_budget()
    if budget is not None and budget.threads_per_worker is not None:
        return _parse_positive_threads(budget.threads_per_worker, "num_threads")
    return _read_env_num_threads()


def active_rayon_threads() -> int:
    """Return the effective Rayon thread count on the calling thread."""
    from . import _fullpos_rs

    eff = active_num_threads()
    if eff is not None:
        prev = _fullpos_rs.set_scoped_threads(eff)
        try:
            return int(_fullpos_rs.active_rayon_threads())
        finally:
            _fullpos_rs.set_scoped_threads(prev)
    return int(_fullpos_rs.active_rayon_threads())


class scoped_threads:
    """Context manager synchronizing Python thread-count scope into Rust Rayon."""

    __slots__ = ("_budget_token", "_has_prev_rust", "_num_threads", "_prev_rust")

    def __init__(self, num_threads: int | None = None) -> None:
        self._num_threads = (
            None if num_threads is None else _parse_positive_threads(num_threads, "num_threads")
        )
        self._budget_token: contextvars.Token[ResourceBudget | None] | None = None
        self._has_prev_rust = False
        self._prev_rust: int | None = None

    def __enter__(self) -> int | None:
        eff = active_num_threads(self._num_threads)
        if self._num_threads is not None:
            parent = get_active_resource_budget()
            base = _extract_from_plan_or_mapping(parent)
            base["threads_per_worker"] = self._num_threads
            self._budget_token = _ACTIVE_RESOURCE_BUDGET.set(ResourceBudget(**base))
        if eff is not None:
            try:
                self._prev_rust = _set_rust_scoped_threads(eff)
                self._has_prev_rust = True
            except BaseException:
                if self._budget_token is not None:
                    _ACTIVE_RESOURCE_BUDGET.reset(self._budget_token)
                    self._budget_token = None
                self._has_prev_rust = False
                self._prev_rust = None
                raise
        return eff

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        try:
            if self._has_prev_rust:
                _set_rust_scoped_threads(self._prev_rust)
        finally:
            self._has_prev_rust = False
            self._prev_rust = None
            if self._budget_token is not None:
                _ACTIVE_RESOURCE_BUDGET.reset(self._budget_token)
                self._budget_token = None


__all__ = [
    "PlannerPolicy",
    "ResourceBudget",
    "active_num_threads",
    "active_rayon_threads",
    "coerce_planner_policy",
    "get_active_resource_budget",
    "resolve_budget_value",
    "resolve_planner_policy_dict",
    "resource_budget",
    "scoped_threads",
    "unwrap_memory_estimate",
]
