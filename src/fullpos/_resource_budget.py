"""Thread- and async-safe ``contextvars``-backed resource budget scoping."""

from __future__ import annotations

import contextvars
import math
import numbers
import os
import sys
import threading
from collections.abc import Callable, Collection, Mapping
from contextlib import nullcontext
from dataclasses import dataclass, fields
from typing import Any, Literal

from ._runtime_config import parse_memory_size_bytes

_ACTIVE_RESOURCE_BUDGET: contextvars.ContextVar[ResourceBudget | None] = (
    contextvars.ContextVar("fullpos_active_resource_budget", default=None)
)

_THREAD_ENV_NAMES: tuple[str, ...] = ("FULLPOS_NUM_THREADS", "SKYBORN_NUM_THREADS")
_DASK_AUTO_THREADS_ENV = "FULLPOS_DASK_AUTO_THREADS"
_FALSY_ENV_VALUES: frozenset[str] = frozenset({"0", "false", "no", "off"})


def _parse_positive_threads(value: Any, name: str) -> int:
    if (
        isinstance(value, bool)
        or not isinstance(value, numbers.Integral)
        or int(value) <= 0
    ):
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
            raise ValueError(
                f"{env_name} must be a positive integer, got {trimmed!r}"
            ) from exc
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
    "slab_budget_fraction",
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
        "slab_min_chunk_bytes",
        "slab_target_bytes",
    }
)
_PLANNER_INT_FIELDS: frozenset[str] = frozenset(
    {
        "slab_min_levels",
        "slab_max_levels",
    }
)
_RUST_PLANNER_POLICY_FIELDS: tuple[str, ...] = (
    "node_headroom_ratio",
    "auto_budget_ratio",
    "high_watermark_ratio",
    "spike_multiplier",
    "spike_budget_ratio",
    "batch_coalesce_ratio",
    "vertical_grow_ratio",
    "low_ram_ceiling_bytes",
    "ultra_low_ram_ceiling_bytes",
    "worker_min_budget_bytes",
    "knee_cap_bytes",
    "knee_cap_per_cpu_bytes",
    "knee_cap_min_bytes",
    "knee_cap_max_bytes",
)
_PLANNER_POLICY_ALIASES: dict[str, str] = {
    "spike_ratio": "spike_budget_ratio",
    "grow_ratio": "vertical_grow_ratio",
}


def _parse_slab_bytes(value: Any, name: str) -> int:
    if isinstance(value, str):
        return parse_memory_size_bytes(value, name=name)
    if isinstance(value, bool) or not isinstance(value, numbers.Integral):
        raise ValueError(f"{name} must be an integer or size string, got {value!r}")
    out = int(value)
    if out <= 0:
        raise ValueError(f"{name} must be >= 1, got {value!r}")
    return out


def _parse_slab_ratio(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise ValueError(f"{name} must be a real number, got {value!r}")
    r = float(value)
    if not math.isfinite(r) or r <= 0.0 or r > 1.0:
        raise ValueError(f"{name} must lie in (0.0, 1.0], got {r}")
    return r


def _parse_positive_int(value: Any, name: str) -> int:
    if (
        isinstance(value, bool)
        or not isinstance(value, numbers.Integral)
        or int(value) <= 0
    ):
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    return int(value)


def _read_env_memory_bytes(env_name: str) -> int | None:
    raw = os.environ.get(env_name)
    if raw is None:
        return None
    trimmed = raw.strip()
    if not trimmed:
        return None
    return parse_memory_size_bytes(trimmed, name=env_name)


def _read_env_positive_int(env_name: str) -> int | None:
    raw = os.environ.get(env_name)
    if raw is None:
        return None
    trimmed = raw.strip()
    if not trimmed:
        return None
    try:
        parsed = int(trimmed)
    except ValueError as exc:
        raise ValueError(
            f"{env_name} must be a positive integer, got {trimmed!r}"
        ) from exc
    if parsed <= 0:
        raise ValueError(f"{env_name} must be a positive integer, got {trimmed!r}")
    return parsed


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
    slab_min_chunk_bytes: int = 256 * 1024 * 1024
    slab_target_bytes: int = 256 * 1024 * 1024
    slab_budget_fraction: float = 0.25
    slab_min_levels: int = 4
    slab_max_levels: int = 64

    def __post_init__(self) -> None:
        for name in _PLANNER_RATIO_FIELDS:
            val = getattr(self, name)
            if isinstance(val, bool) or not isinstance(val, numbers.Real):
                raise ValueError(
                    f"PlannerPolicy.{name} must be a real number, got {val!r}"
                )
            r = float(val)
            if not math.isfinite(r) or r <= 0.0 or r > 1.0:
                raise ValueError(
                    f"PlannerPolicy.{name} must lie in (0.0, 1.0], got {r}"
                )
        if isinstance(self.spike_multiplier, bool) or not isinstance(
            self.spike_multiplier, numbers.Real
        ):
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
            "slab_min_chunk_bytes",
            "slab_target_bytes",
            "slab_min_levels",
            "slab_max_levels",
        ):
            bval = getattr(self, name)
            if isinstance(bval, bool) or not isinstance(bval, numbers.Integral):
                raise ValueError(
                    f"PlannerPolicy.{name} must be an integer, got {bval!r}"
                )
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
        if self.slab_min_chunk_bytes <= 0:
            raise ValueError("PlannerPolicy.slab_min_chunk_bytes must be >= 1")
        if self.slab_target_bytes <= 0:
            raise ValueError("PlannerPolicy.slab_target_bytes must be >= 1")
        if self.slab_min_levels <= 0:
            raise ValueError("PlannerPolicy.slab_min_levels must be >= 1")
        if self.slab_max_levels < self.slab_min_levels:
            raise ValueError(
                f"PlannerPolicy.slab_max_levels ({self.slab_max_levels}) must be >= slab_min_levels ({self.slab_min_levels})"
            )

    def to_dict(self) -> dict[str, Any]:
        """Return a plain dictionary representation matching ``fullpos_core::planner::PlannerPolicy``."""
        return {name: getattr(self, name) for name in _RUST_PLANNER_POLICY_FIELDS}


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
                raise ValueError(
                    f"Duplicate PlannerPolicy field specified via alias: {raw_key!r}"
                )
            if raw_val is None or (
                isinstance(raw_val, str) and raw_val.strip().lower() == "auto"
            ):
                resolved[key] = getattr(_DEFAULT_PLANNER_POLICY, key)
            elif key in _PLANNER_BYTES_FIELDS:
                if isinstance(raw_val, str):
                    resolved[key] = parse_memory_size_bytes(
                        raw_val, name=f"PlannerPolicy.{key}"
                    )
                elif isinstance(raw_val, bool) or not isinstance(
                    raw_val, numbers.Integral
                ):
                    raise ValueError(
                        f"PlannerPolicy.{key} must be an integer or size string, got {raw_val!r}"
                    )
                else:
                    resolved[key] = int(raw_val)
            elif key in _PLANNER_INT_FIELDS:
                resolved[key] = _parse_positive_int(raw_val, f"PlannerPolicy.{key}")
            else:
                if isinstance(raw_val, bool) or not isinstance(raw_val, numbers.Real):
                    raise ValueError(
                        f"PlannerPolicy.{key} must be a real number, got {raw_val!r}"
                    )
                resolved[key] = float(raw_val)
        return PlannerPolicy(**resolved)
    raise TypeError(
        f"policy must be a PlannerPolicy, Mapping, 'auto', or None; got {type(policy).__name__!r}"
    )


def _validate_max_mem_spec(raw_max_mem: Any) -> None:
    """Validate a ``max_mem`` specification without probing host memory."""
    if raw_max_mem is None:
        return
    if isinstance(raw_max_mem, bool):
        raise ValueError(
            f"max_mem must be 'auto', positive bytes, fraction, or size string, got {raw_max_mem!r}"
        )
    if isinstance(raw_max_mem, str):
        trimmed = raw_max_mem.strip()
        if not trimmed:
            raise ValueError("max_mem string must not be empty")
        if trimmed.lower() == "auto":
            return
        parse_memory_size_bytes(trimmed, name="max_mem")
        return
    if isinstance(raw_max_mem, numbers.Integral):
        if int(raw_max_mem) <= 0:
            raise ValueError(f"max_mem must be positive, got {raw_max_mem!r}")
        return
    if isinstance(raw_max_mem, numbers.Real):
        fval = float(raw_max_mem)
        if not math.isfinite(fval) or fval <= 0.0:
            raise ValueError(
                f"max_mem must be finite and positive, got {raw_max_mem!r}"
            )
        return
    raise TypeError(f"unsupported max_mem type: {type(raw_max_mem).__name__}")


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
    slab_min_chunk_bytes: int | None = None
    slab_target_bytes: int | None = None
    slab_budget_fraction: float | None = None
    slab_min_levels: int | None = None
    slab_max_levels: int | None = None

    def __post_init__(self) -> None:
        _validate_max_mem_spec(self.max_mem)
        for attr, parser, label in (
            ("num_workers", _parse_positive_int, "num_workers"),
            ("threads_per_worker", _parse_positive_threads, "num_threads"),
            ("shared_mmap_bytes", _validate_non_negative_int, "shared_mmap_bytes"),
            ("extra_private_bytes", _validate_non_negative_int, "extra_private_bytes"),
            ("storage_chunk_levels", _parse_positive_int, "storage_chunk_levels"),
            ("prefetch_buffers", _parse_positive_int, "prefetch_buffers"),
            ("vertical_chunk_levels", _parse_positive_int, "vertical_chunk_levels"),
            (
                "slab_min_chunk_bytes",
                _parse_slab_bytes,
                "ResourceBudget.slab_min_chunk_bytes",
            ),
            (
                "slab_target_bytes",
                _parse_slab_bytes,
                "ResourceBudget.slab_target_bytes",
            ),
            (
                "slab_budget_fraction",
                _parse_slab_ratio,
                "ResourceBudget.slab_budget_fraction",
            ),
            ("slab_min_levels", _parse_positive_int, "ResourceBudget.slab_min_levels"),
            ("slab_max_levels", _parse_positive_int, "ResourceBudget.slab_max_levels"),
        ):
            val = getattr(self, attr)
            if val is not None:
                object.__setattr__(self, attr, parser(val, label))
        if (
            self.slab_min_levels is not None
            and self.slab_max_levels is not None
            and self.slab_max_levels < self.slab_min_levels
        ):
            raise ValueError(
                f"ResourceBudget.slab_max_levels ({self.slab_max_levels}) must be >= slab_min_levels ({self.slab_min_levels})"
            )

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
            "slab_min_chunk_bytes": obj.slab_min_chunk_bytes,
            "slab_target_bytes": obj.slab_target_bytes,
            "slab_budget_fraction": obj.slab_budget_fraction,
            "slab_min_levels": obj.slab_min_levels,
            "slab_max_levels": obj.slab_max_levels,
        }
    getter = obj.get if isinstance(obj, Mapping) else lambda k: getattr(obj, k, None)
    out: dict[str, Any] = {}
    max_mem_val = getter("max_mem")
    est_rss_val = getter("estimated_total_rss_bytes")
    budget_bytes_val = getter("budget_bytes")
    nw_val = getter("num_workers")
    if max_mem_val is not None:
        _validate_max_mem_spec(max_mem_val)
        out["max_mem"] = max_mem_val
    elif est_rss_val is not None:
        out["max_mem"] = _parse_positive_int(est_rss_val, "estimated_total_rss_bytes")
    elif budget_bytes_val is not None:
        nw = _parse_positive_int(nw_val, "num_workers") if nw_val is not None else 1
        out["max_mem"] = _parse_positive_int(budget_bytes_val, "budget_bytes") * nw
    if nw_val is not None:
        out["num_workers"] = _parse_positive_int(nw_val, "num_workers")
    for tkey in (
        "num_threads",
        "threads_per_worker",
        "max_threads",
        "rayon_threads_per_worker",
    ):
        tval = getter(tkey)
        if tval is not None:
            out["threads_per_worker"] = _parse_positive_threads(tval, tkey)
            break
    for key in (
        "storage_chunk_levels",
        "prefetch_buffers",
        "vertical_chunk_levels",
        "slab_min_levels",
        "slab_max_levels",
    ):
        val = getter(key)
        if val is not None:
            out[key] = _parse_positive_int(val, key)
    for key in ("shared_mmap_bytes", "extra_private_bytes"):
        val = getter(key)
        if val is not None:
            out[key] = _validate_non_negative_int(val, key)
    for bkey_mem in ("slab_min_chunk_bytes", "slab_target_bytes"):
        mval = getter(bkey_mem)
        if mval is not None:
            out[bkey_mem] = _parse_slab_bytes(mval, bkey_mem)
    if getter("slab_budget_fraction") is not None:
        out["slab_budget_fraction"] = _parse_slab_ratio(
            getter("slab_budget_fraction"), "slab_budget_fraction"
        )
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
        slab_min_chunk_bytes: int | str | None = None,
        slab_target_bytes: int | str | None = None,
        slab_budget_fraction: float | None = None,
        slab_min_levels: int | None = None,
        slab_max_levels: int | None = None,
    ) -> None:
        parent = get_active_resource_budget()
        base: dict[str, Any] = _extract_from_plan_or_mapping(parent)
        base.update(
            {
                k: v
                for k, v in _extract_from_plan_or_mapping(plan_or_budget).items()
                if v is not None
            }
        )

        raw_threads = (
            num_threads
            if num_threads is not None
            else (threads_per_worker if threads_per_worker is not None else max_threads)
        )
        eff_threads = (
            _parse_positive_threads(raw_threads, "num_threads")
            if raw_threads is not None
            else None
        )
        _validate_max_mem_spec(max_mem)
        explicit: dict[str, Any] = {
            "max_mem": max_mem,
            "num_workers": _parse_positive_int(num_workers, "num_workers")
            if num_workers is not None
            else None,
            "threads_per_worker": eff_threads,
            "shared_mmap_bytes": (
                _validate_non_negative_int(shared_mmap_bytes, "shared_mmap_bytes")
                if shared_mmap_bytes is not None
                else None
            ),
            "extra_private_bytes": (
                _validate_non_negative_int(extra_private_bytes, "extra_private_bytes")
                if extra_private_bytes is not None
                else None
            ),
            "clamp_low_ram": bool(clamp_low_ram) if clamp_low_ram is not None else None,
            "prefer_physical_cores": bool(prefer_physical_cores)
            if prefer_physical_cores is not None
            else None,
            "storage_chunk_levels": (
                _parse_positive_int(storage_chunk_levels, "storage_chunk_levels")
                if storage_chunk_levels is not None
                else None
            ),
            "prefetch_buffers": (
                _parse_positive_int(prefetch_buffers, "prefetch_buffers")
                if prefetch_buffers is not None
                else None
            ),
            "vertical_chunk_levels": (
                _parse_positive_int(vertical_chunk_levels, "vertical_chunk_levels")
                if vertical_chunk_levels is not None
                else None
            ),
            "cooperative_ledger": cooperative_ledger,
            "policy": coerce_planner_policy(policy) if policy is not None else None,
            "slab_min_chunk_bytes": (
                _parse_slab_bytes(slab_min_chunk_bytes, "slab_min_chunk_bytes")
                if slab_min_chunk_bytes is not None
                else None
            ),
            "slab_target_bytes": (
                _parse_slab_bytes(slab_target_bytes, "slab_target_bytes")
                if slab_target_bytes is not None
                else None
            ),
            "slab_budget_fraction": (
                _parse_slab_ratio(slab_budget_fraction, "slab_budget_fraction")
                if slab_budget_fraction is not None
                else None
            ),
            "slab_min_levels": (
                _parse_positive_int(slab_min_levels, "slab_min_levels")
                if slab_min_levels is not None
                else None
            ),
            "slab_max_levels": (
                _parse_positive_int(slab_max_levels, "slab_max_levels")
                if slab_max_levels is not None
                else None
            ),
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
            slab_min_chunk_bytes=base.get("slab_min_chunk_bytes"),
            slab_target_bytes=base.get("slab_target_bytes"),
            slab_budget_fraction=base.get("slab_budget_fraction"),
            slab_min_levels=base.get("slab_min_levels"),
            slab_max_levels=base.get("slab_max_levels"),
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
    from .native import add_native_runtime_dir

    add_native_runtime_dir()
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
    from .native import add_native_runtime_dir

    add_native_runtime_dir()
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
            None
            if num_threads is None
            else _parse_positive_threads(num_threads, "num_threads")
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


def _probe_available_bytes() -> int:
    try:
        from .native import add_native_runtime_dir

        add_native_runtime_dir()
        from . import _fullpos_rs

        return int(_fullpos_rs.probe_system_memory()["available_bytes"])
    except ImportError:
        if hasattr(os, "sysconf"):
            try:
                page_size = int(os.sysconf("SC_PAGE_SIZE"))
                avail_pages = int(os.sysconf("SC_AVPHYS_PAGES"))
                if page_size > 0 and avail_pages > 0:
                    return page_size * avail_pages
            except (OSError, ValueError):
                pass
        raise


def _validate_non_negative_int(value: Any, name: str) -> int:
    if (
        isinstance(value, bool)
        or not isinstance(value, numbers.Integral)
        or int(value) < 0
    ):
        raise ValueError(f"{name} must be a non-negative integer, got {value!r}")
    return int(value)


def _floor_pow2(value: int) -> int:
    return (1 << (value.bit_length() - 1)) if value >= 1 else 1


def _align_batch_to_storage_chunk(
    k_pow2: int,
    storage_chunk: int | None,
    k_min: int,
    k_cap: int,
) -> int:
    k = max(1, min(k_cap, k_pow2))
    if storage_chunk is None or storage_chunk <= 0:
        return k
    s = int(storage_chunk)
    if s <= k:
        aligned = (k // s) * s
        return max(1, min(k_cap, aligned))
    limit = min(s, k)
    floor_req = min(k_min, k)
    for d in range(limit, floor_req - 1, -1):
        if s % d == 0:
            return d
    return k


@dataclass(frozen=True, slots=True)
class HardwareSnapshot:
    """Host/container memory and worker concurrency snapshot for dynamic batch planning."""

    total_bytes: int | None
    available_bytes: int | None
    process_rss_bytes: int | None
    cpu_count: int
    num_workers: int
    per_worker_available_bytes: int | None
    source: str

    def __post_init__(self) -> None:
        if self.total_bytes is not None:
            object.__setattr__(
                self,
                "total_bytes",
                _validate_non_negative_int(
                    self.total_bytes, "HardwareSnapshot.total_bytes"
                ),
            )
        if self.available_bytes is not None:
            object.__setattr__(
                self,
                "available_bytes",
                _validate_non_negative_int(
                    self.available_bytes, "HardwareSnapshot.available_bytes"
                ),
            )
        if self.process_rss_bytes is not None:
            object.__setattr__(
                self,
                "process_rss_bytes",
                _validate_non_negative_int(
                    self.process_rss_bytes, "HardwareSnapshot.process_rss_bytes"
                ),
            )
        object.__setattr__(
            self,
            "cpu_count",
            _parse_positive_int(self.cpu_count, "HardwareSnapshot.cpu_count"),
        )
        object.__setattr__(
            self,
            "num_workers",
            _parse_positive_int(self.num_workers, "HardwareSnapshot.num_workers"),
        )
        if self.per_worker_available_bytes is not None:
            object.__setattr__(
                self,
                "per_worker_available_bytes",
                _parse_positive_int(
                    self.per_worker_available_bytes,
                    "HardwareSnapshot.per_worker_available_bytes",
                ),
            )
        if not isinstance(self.source, str) or not self.source.strip():
            raise ValueError(
                f"HardwareSnapshot.source must be a non-empty string, got {self.source!r}"
            )


@dataclass(frozen=True, slots=True)
class OperatorCostProfile:
    """Memory and optimal batch-size profile for a numerical operator."""

    name: str
    fixed_table_bytes: int = 0
    scratch_bytes_per_unit: int = 0
    output_state_bytes: int = 0
    optimal_min_batch: int = 16
    optimal_max_batch: int = 64
    batch_axis_kind: Literal["level", "time", "point", "field"] = "level"

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError(
                f"OperatorCostProfile.name must be a non-empty string, got {self.name!r}"
            )
        object.__setattr__(
            self,
            "fixed_table_bytes",
            _validate_non_negative_int(
                self.fixed_table_bytes, "OperatorCostProfile.fixed_table_bytes"
            ),
        )
        object.__setattr__(
            self,
            "scratch_bytes_per_unit",
            _validate_non_negative_int(
                self.scratch_bytes_per_unit,
                "OperatorCostProfile.scratch_bytes_per_unit",
            ),
        )
        object.__setattr__(
            self,
            "output_state_bytes",
            _validate_non_negative_int(
                self.output_state_bytes, "OperatorCostProfile.output_state_bytes"
            ),
        )
        object.__setattr__(
            self,
            "optimal_min_batch",
            _parse_positive_int(
                self.optimal_min_batch, "OperatorCostProfile.optimal_min_batch"
            ),
        )
        object.__setattr__(
            self,
            "optimal_max_batch",
            _parse_positive_int(
                self.optimal_max_batch, "OperatorCostProfile.optimal_max_batch"
            ),
        )
        if self.optimal_max_batch < self.optimal_min_batch:
            raise ValueError(
                f"OperatorCostProfile.optimal_max_batch ({self.optimal_max_batch}) must be >= "
                f"optimal_min_batch ({self.optimal_min_batch})"
            )
        if self.batch_axis_kind not in ("level", "time", "point", "field"):
            raise ValueError(
                "OperatorCostProfile.batch_axis_kind must be one of "
                f"'level', 'time', 'point', 'field'; got {self.batch_axis_kind!r}"
            )


@dataclass(frozen=True, slots=True)
class DataFootprint:
    """Data geometry, active fields, contiguity, and storage chunk layout."""

    n_units: int
    cols_per_unit: int
    itemsize: int
    n_active_fields: int = 1
    is_contiguous: bool = True
    storage_chunk_units: int | None = None
    shared_grid_fields: int = 1

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "n_units", _parse_positive_int(self.n_units, "DataFootprint.n_units")
        )
        object.__setattr__(
            self,
            "cols_per_unit",
            _parse_positive_int(self.cols_per_unit, "DataFootprint.cols_per_unit"),
        )
        object.__setattr__(
            self,
            "itemsize",
            _parse_positive_int(self.itemsize, "DataFootprint.itemsize"),
        )
        object.__setattr__(
            self,
            "n_active_fields",
            _parse_positive_int(self.n_active_fields, "DataFootprint.n_active_fields"),
        )
        object.__setattr__(self, "is_contiguous", bool(self.is_contiguous))
        if self.storage_chunk_units is not None:
            object.__setattr__(
                self,
                "storage_chunk_units",
                _parse_positive_int(
                    self.storage_chunk_units, "DataFootprint.storage_chunk_units"
                ),
            )
        object.__setattr__(
            self,
            "shared_grid_fields",
            _parse_positive_int(
                self.shared_grid_fields, "DataFootprint.shared_grid_fields"
            ),
        )


def probe_hardware_snapshot(
    budget: ResourceBudget | None = None,
    *,
    policy: PlannerPolicy | None = None,
) -> HardwareSnapshot:
    """Probe system memory/CPU topology and compute per-worker available headroom."""
    eff_budget = budget if budget is not None else get_active_resource_budget()
    explicit_policy = coerce_planner_policy(policy)
    eff_policy = (
        explicit_policy
        or (eff_budget.policy if eff_budget is not None else None)
        or _DEFAULT_PLANNER_POLICY
    )
    num_workers = (
        max(1, int(eff_budget.num_workers))
        if eff_budget is not None and eff_budget.num_workers is not None
        else 1
    )

    total_bytes: int | None = None
    available_bytes: int | None = None
    process_rss_bytes: int | None = None
    cpu_count = max(1, int(os.cpu_count() or 1))
    source = "python_fallback"
    info: Any = None
    try:
        from .native import add_native_runtime_dir

        add_native_runtime_dir()
        from . import _fullpos_rs

        info = _fullpos_rs.probe_system_memory()
    except Exception:
        info = None

    if isinstance(info, Mapping):
        raw_total = info.get("total_bytes")
        raw_avail = info.get("available_bytes")
        raw_rss = info.get("process_rss_bytes")
        raw_cpus = info.get("logical_cpus")
        total_bytes = int(raw_total) if raw_total is not None else None
        available_bytes = int(raw_avail) if raw_avail is not None else None
        process_rss_bytes = int(raw_rss) if raw_rss is not None else None
        if raw_cpus is not None and int(raw_cpus) > 0:
            cpu_count = int(raw_cpus)
        raw_source = info.get("probe_source")
        source = str(raw_source) if raw_source else "fullpos_rs"
    else:
        try:
            available_bytes = int(_probe_available_bytes())
            source = "python_probe_fallback"
        except Exception:
            available_bytes = None
            source = "python_cpu_only"

    host_per_worker: int | None = None
    if available_bytes is not None:
        host_headroom = max(
            1, int(available_bytes * float(eff_policy.node_headroom_ratio))
        )
        host_per_worker = max(1, host_headroom // num_workers)

    budget_per_worker = _resolve_per_worker_budget_bytes(eff_budget)
    if host_per_worker is not None and budget_per_worker is not None:
        per_worker_available_bytes: int | None = min(host_per_worker, budget_per_worker)
    elif budget_per_worker is not None:
        per_worker_available_bytes = budget_per_worker
    else:
        per_worker_available_bytes = host_per_worker

    return HardwareSnapshot(
        total_bytes=total_bytes,
        available_bytes=available_bytes,
        process_rss_bytes=process_rss_bytes,
        cpu_count=cpu_count,
        num_workers=num_workers,
        per_worker_available_bytes=per_worker_available_bytes,
        source=source,
    )


def _resolve_per_worker_budget_bytes(eff_budget: ResourceBudget | None) -> int | None:
    raw_max_mem: Any = None
    if eff_budget is not None and eff_budget.max_mem is not None:
        raw_max_mem = eff_budget.max_mem
    else:
        env_raw = os.environ.get("FULLPOS_MAX_MEM_BYTES", "").strip()
        if env_raw:
            raw_max_mem = env_raw
    if raw_max_mem is None:
        return None
    if isinstance(raw_max_mem, bool):
        raise ValueError(
            f"max_mem must be 'auto', positive bytes, fraction, or size string, got {raw_max_mem!r}"
        )
    if isinstance(raw_max_mem, str):
        trimmed = raw_max_mem.strip()
        if not trimmed:
            raise ValueError("max_mem string must not be empty")
        if trimmed.lower() == "auto":
            return None
        total_bytes = parse_memory_size_bytes(trimmed, name="max_mem")
    elif isinstance(raw_max_mem, numbers.Integral):
        total_bytes = int(raw_max_mem)
        if total_bytes <= 0:
            raise ValueError(f"max_mem must be positive, got {raw_max_mem!r}")
    elif isinstance(raw_max_mem, numbers.Real):
        fval = float(raw_max_mem)
        if not math.isfinite(fval) or fval <= 0.0:
            raise ValueError(
                f"max_mem must be finite and positive, got {raw_max_mem!r}"
            )
        if fval <= 1.0:
            avail = _probe_available_bytes()
            total_bytes = max(1, int(avail * fval))
        else:
            total_bytes = max(1, int(fval))
    else:
        raise TypeError(f"unsupported max_mem type: {type(raw_max_mem).__name__}")
    nw = (
        max(1, int(eff_budget.num_workers))
        if eff_budget is not None and eff_budget.num_workers is not None
        else 1
    )
    return max(1, total_bytes // nw)


def _resolve_slab_knob(
    attr: str,
    explicit_policy: PlannerPolicy | None,
    eff_budget: ResourceBudget | None,
    env_value: Any,
) -> Any:
    """Resolve one slab-chunking knob with ``policy > budget > budget.policy > env > default``."""
    if explicit_policy is not None:
        return getattr(explicit_policy, attr)
    if eff_budget is not None:
        bval = getattr(eff_budget, attr, None)
        if bval is not None:
            return bval
        if eff_budget.policy is not None:
            return getattr(eff_budget.policy, attr)
    if env_value is not None:
        return env_value
    return getattr(_DEFAULT_PLANNER_POLICY, attr)


def _validate_chunk_size_arg(
    chunk_size: int | Literal["auto"] | None, n_units: int
) -> int | None:
    if chunk_size is None:
        return n_units
    if isinstance(chunk_size, bool):
        raise ValueError(
            f"chunk_size must be a positive integer, 'auto', or None; got {chunk_size!r}"
        )
    if isinstance(chunk_size, numbers.Integral):
        explicit_k = int(chunk_size)
        if explicit_k <= 0:
            raise ValueError(
                f"chunk_size must be a positive integer, 'auto', or None; got {chunk_size!r}"
            )
        return explicit_k
    if not (isinstance(chunk_size, str) and chunk_size.strip().lower() == "auto"):
        raise ValueError(
            f"chunk_size must be a positive integer, 'auto', or None; got {chunk_size!r}"
        )
    return None


def plan_dynamic_batch_size(
    data: DataFootprint,
    *,
    operator: OperatorCostProfile | None = None,
    chunk_size: int | Literal["auto"] | None = "auto",
    budget: ResourceBudget | None = None,
    policy: PlannerPolicy | None = None,
    hardware: HardwareSnapshot | None = None,
) -> int:
    """Solve 3-pillar Hardware x Operator x Data dynamic batch size ``K``.

    Precedence:
    ``explicit int chunk_size > None (n_units) > explicit policy/budget/env slab_target_bytes > FULLPOS_SLAB_LEVELS > 3-pillar Pareto solver``.
    """
    eff_nlev = data.n_units
    validated = _validate_chunk_size_arg(chunk_size, eff_nlev)
    if validated is not None:
        return validated

    eff_budget = budget if budget is not None else get_active_resource_budget()
    explicit_policy = coerce_planner_policy(policy)
    budget_policy = eff_budget.policy if eff_budget is not None else None
    eff_policy = explicit_policy or budget_policy or _DEFAULT_PLANNER_POLICY

    eff_fields = max(data.n_active_fields, data.shared_grid_fields)
    base_unit_bytes = max(1, data.cols_per_unit * data.itemsize * eff_fields)
    copy_overhead = 0 if data.is_contiguous else base_unit_bytes
    scratch_per_unit = (
        max(0, operator.scratch_bytes_per_unit) if operator is not None else 0
    )
    per_unit_working_bytes = base_unit_bytes + scratch_per_unit + copy_overhead
    total_bytes = eff_nlev * base_unit_bytes
    total_working_bytes = eff_nlev * per_unit_working_bytes

    env_min_chunk_bytes = _read_env_memory_bytes("FULLPOS_MIN_CHUNK_BYTES")
    eff_min_chunk_bytes = int(
        _resolve_slab_knob(
            "slab_min_chunk_bytes",
            explicit_policy,
            eff_budget,
            env_min_chunk_bytes,
        )
    )
    eff_budget_fraction = float(
        _resolve_slab_knob("slab_budget_fraction", explicit_policy, eff_budget, None)
    )

    per_worker_budget = _resolve_per_worker_budget_bytes(eff_budget)
    hw_avail: int | None
    if hardware is not None:
        hw_avail = hardware.per_worker_available_bytes
        if hw_avail is None and hardware.available_bytes is not None:
            hw_headroom = max(
                1, int(hardware.available_bytes * float(eff_policy.node_headroom_ratio))
            )
            hw_avail = max(1, hw_headroom // max(1, hardware.num_workers))
    elif operator is not None:
        hw_avail = probe_hardware_snapshot(
            eff_budget, policy=eff_policy
        ).per_worker_available_bytes
    else:
        hw_avail = None

    if hw_avail is not None and per_worker_budget is not None:
        eff_avail: int | None = min(hw_avail, per_worker_budget)
    elif per_worker_budget is not None:
        eff_avail = per_worker_budget
    else:
        eff_avail = hw_avail

    if total_bytes <= eff_min_chunk_bytes:
        if eff_avail is None:
            return eff_nlev
        fixed_table = max(0, operator.fixed_table_bytes) if operator is not None else 0
        output_state = (
            max(0, operator.output_state_bytes) if operator is not None else 0
        )
        monolithic_need = total_working_bytes + fixed_table + output_state
        if monolithic_need <= int(eff_avail * eff_budget_fraction):
            return eff_nlev

    eff_storage_chunk = (
        data.storage_chunk_units
        if data.storage_chunk_units is not None
        else (eff_budget.storage_chunk_levels if eff_budget is not None else None)
    )
    env_target_bytes = _read_env_memory_bytes("FULLPOS_SLAB_TARGET_BYTES")
    env_fixed_levels = _read_env_positive_int("FULLPOS_SLAB_LEVELS")
    is_point_axis = operator is not None and operator.batch_axis_kind == "point"
    explicit_max_levels = (
        (
            explicit_policy is not None
            and explicit_policy.slab_max_levels
            != _DEFAULT_PLANNER_POLICY.slab_max_levels
        )
        or (eff_budget is not None and eff_budget.slab_max_levels is not None)
        or (
            budget_policy is not None
            and budget_policy.slab_max_levels != _DEFAULT_PLANNER_POLICY.slab_max_levels
        )
    )
    has_explicit_budget_or_env = (
        explicit_policy is not None
        or budget_policy is not None
        or per_worker_budget is not None
        or (
            eff_budget is not None
            and (
                eff_budget.max_mem is not None
                or eff_budget.slab_min_chunk_bytes is not None
                or eff_budget.slab_target_bytes is not None
                or eff_budget.slab_budget_fraction is not None
                or eff_budget.slab_min_levels is not None
                or eff_budget.slab_max_levels is not None
            )
        )
        or env_min_chunk_bytes is not None
        or env_target_bytes is not None
        or (env_fixed_levels is not None and not is_point_axis)
    )
    if (
        not has_explicit_budget_or_env
        and eff_storage_chunk is None
        and eff_avail is not None
        and operator is not None
        and operator.optimal_max_batch >= eff_nlev
    ):
        monolithic_need = (
            total_working_bytes
            + max(0, operator.fixed_table_bytes)
            + max(0, operator.output_state_bytes)
        )
        if monolithic_need <= int(eff_avail * eff_budget_fraction):
            return eff_nlev

    eff_min_levels = int(
        _resolve_slab_knob("slab_min_levels", explicit_policy, eff_budget, None)
    )
    if is_point_axis and not explicit_max_levels:
        eff_max_levels = max(
            eff_nlev,
            eff_min_levels,
            operator.optimal_max_batch if operator is not None else eff_nlev,
        )
    else:
        eff_max_levels = int(
            _resolve_slab_knob("slab_max_levels", explicit_policy, eff_budget, None)
        )
    if eff_max_levels < eff_min_levels:
        raise ValueError(
            f"slab_max_levels ({eff_max_levels}) must be >= slab_min_levels ({eff_min_levels})"
        )

    headroom: int | None = None
    if eff_avail is not None:
        if operator is not None:
            headroom = max(
                per_unit_working_bytes,
                int(eff_avail * eff_budget_fraction)
                - max(0, operator.fixed_table_bytes // 4)
                - max(0, operator.output_state_bytes),
            )
        else:
            headroom = max(per_unit_working_bytes, int(eff_avail * eff_budget_fraction))
        k_mem = max(1, headroom // per_unit_working_bytes)
    else:
        k_mem = eff_nlev

    op_max = operator.optimal_max_batch if operator is not None else eff_max_levels
    k_upper = max(1, min(eff_nlev, eff_max_levels, op_max, k_mem))
    k_floor = min(eff_min_levels, k_upper)

    has_explicit_target = (
        (
            explicit_policy is not None
            and explicit_policy.slab_target_bytes
            != _DEFAULT_PLANNER_POLICY.slab_target_bytes
        )
        or (eff_budget is not None and eff_budget.slab_target_bytes is not None)
        or (
            budget_policy is not None
            and budget_policy.slab_target_bytes
            != _DEFAULT_PLANNER_POLICY.slab_target_bytes
        )
        or env_target_bytes is not None
    )
    eff_target_bytes = int(
        _resolve_slab_knob(
            "slab_target_bytes",
            explicit_policy,
            eff_budget,
            env_target_bytes,
        )
    )
    if has_explicit_target:
        eff_target = eff_target_bytes
        if per_worker_budget is not None:
            eff_target = min(eff_target, int(per_worker_budget * eff_budget_fraction))
        if headroom is not None:
            eff_target = min(eff_target, headroom)
        k_pow2 = _floor_pow2(eff_target // per_unit_working_bytes)
        clamped = min(k_upper, max(k_floor, k_pow2))
        return _align_batch_to_storage_chunk(
            clamped, eff_storage_chunk, k_floor, k_upper
        )

    has_budget_levels = eff_budget is not None and (
        eff_budget.slab_min_levels is not None or eff_budget.slab_max_levels is not None
    )
    if explicit_policy is None and not has_budget_levels and budget_policy is None:
        if env_fixed_levels is not None and not is_point_axis:
            return max(1, min(eff_nlev, env_fixed_levels))

    if operator is not None:
        fixed_table = max(0, operator.fixed_table_bytes)
        if fixed_table > eff_target_bytes:
            base_pareto = min(
                4 * eff_target_bytes,
                int(math.isqrt(fixed_table * 2 * eff_target_bytes)),
            )
        else:
            base_pareto = eff_target_bytes
        if eff_avail is not None and headroom is not None:
            ram_scale = min(1.0, float(eff_avail) / float(12 * 1024**3))
            pareto_bytes = min(
                headroom,
                max(per_unit_working_bytes, int(base_pareto * ram_scale)),
            )
            min_batch_bytes = operator.optimal_min_batch * per_unit_working_bytes
            if eff_avail >= 16 * 1024**3 and min_batch_bytes <= headroom // 8:
                pareto_bytes = min(headroom, max(pareto_bytes, min_batch_bytes))
        else:
            pareto_bytes = base_pareto
        k_pow2 = _floor_pow2(pareto_bytes // per_unit_working_bytes)
        clamped = min(k_upper, max(k_floor, k_pow2))
        return _align_batch_to_storage_chunk(
            clamped, eff_storage_chunk, k_floor, k_upper
        )

    eff_target = (
        min(eff_target_bytes, headroom) if headroom is not None else eff_target_bytes
    )
    k_pow2 = _floor_pow2(eff_target // per_unit_working_bytes)
    clamped = min(k_upper, max(k_floor, k_pow2))
    return _align_batch_to_storage_chunk(clamped, eff_storage_chunk, k_floor, k_upper)


def resolve_slab_chunk_size(
    nlev: int,
    ncol: int,
    itemsize: int,
    *,
    n_active_fields: int = 1,
    chunk_size: int | Literal["auto"] | None = "auto",
    budget: ResourceBudget | None = None,
    policy: PlannerPolicy | None = None,
    operator: OperatorCostProfile | None = None,
    storage_chunk_levels: int | None = None,
    hardware: HardwareSnapshot | None = None,
) -> int:
    """Resolve effective vertical slab chunk depth ``K`` from array footprint and active budget.

    Precedence:
    ``explicit int chunk_size > None (monolithic nlev) > active resource_budget / PlannerPolicy > env vars > runtime defaults``.
    """
    eff_nlev = max(1, int(nlev))
    validated = _validate_chunk_size_arg(chunk_size, eff_nlev)
    if validated is not None:
        return validated

    if operator is not None or storage_chunk_levels is not None or hardware is not None:
        return plan_dynamic_batch_size(
            DataFootprint(
                n_units=eff_nlev,
                cols_per_unit=max(1, int(ncol)),
                itemsize=max(1, int(itemsize)),
                n_active_fields=max(1, int(n_active_fields)),
                storage_chunk_units=storage_chunk_levels,
            ),
            operator=operator,
            chunk_size=chunk_size,
            budget=budget,
            policy=policy,
            hardware=hardware,
        )

    eff_budget = budget if budget is not None else get_active_resource_budget()
    explicit_policy = coerce_planner_policy(policy)
    budget_policy = eff_budget.policy if eff_budget is not None else None

    env_min_chunk_bytes = _read_env_memory_bytes("FULLPOS_MIN_CHUNK_BYTES")
    eff_min_chunk_bytes = int(
        _resolve_slab_knob(
            "slab_min_chunk_bytes",
            explicit_policy,
            eff_budget,
            env_min_chunk_bytes,
        )
    )
    bytes_per_level = (
        max(1, int(ncol)) * max(1, int(itemsize)) * max(1, int(n_active_fields))
    )
    total_bytes = eff_nlev * bytes_per_level
    per_worker_budget = _resolve_per_worker_budget_bytes(eff_budget)
    eff_budget_fraction = float(
        _resolve_slab_knob("slab_budget_fraction", explicit_policy, eff_budget, None)
    )
    if total_bytes <= eff_min_chunk_bytes:
        if per_worker_budget is None or total_bytes <= int(
            per_worker_budget * eff_budget_fraction
        ):
            return eff_nlev

    has_budget_levels = eff_budget is not None and (
        eff_budget.slab_min_levels is not None or eff_budget.slab_max_levels is not None
    )
    if explicit_policy is None and not has_budget_levels and budget_policy is None:
        fixed_env_levels = _read_env_positive_int("FULLPOS_SLAB_LEVELS")
        if fixed_env_levels is not None:
            return max(1, min(eff_nlev, fixed_env_levels))

    eff_min_levels = int(
        _resolve_slab_knob("slab_min_levels", explicit_policy, eff_budget, None)
    )
    eff_max_levels = int(
        _resolve_slab_knob("slab_max_levels", explicit_policy, eff_budget, None)
    )
    if eff_max_levels < eff_min_levels:
        raise ValueError(
            f"slab_max_levels ({eff_max_levels}) must be >= slab_min_levels ({eff_min_levels})"
        )

    eff_target_bytes = int(
        _resolve_slab_knob(
            "slab_target_bytes",
            explicit_policy,
            eff_budget,
            _read_env_memory_bytes("FULLPOS_SLAB_TARGET_BYTES"),
        )
    )

    if per_worker_budget is not None:
        eff_target = min(eff_target_bytes, int(per_worker_budget * eff_budget_fraction))
    else:
        eff_target = eff_target_bytes

    raw_k = eff_target // bytes_per_level
    k_pow2 = _floor_pow2(raw_k)
    floor_levels = eff_min_levels
    if per_worker_budget is not None:
        k_budget = int(per_worker_budget * eff_budget_fraction) // bytes_per_level
        floor_levels = min(floor_levels, max(1, k_budget))
    clamped = min(eff_max_levels, max(floor_levels, k_pow2))
    return max(1, min(eff_nlev, clamped))


_EXPLICIT_SLAB_BUDGET_ATTRS: tuple[str, ...] = (
    "max_mem",
    "slab_target_bytes",
    "slab_min_chunk_bytes",
    "slab_budget_fraction",
    "slab_min_levels",
    "slab_max_levels",
    "storage_chunk_levels",
    "policy",
)
_EXPLICIT_SLAB_ENV_VARS: tuple[str, ...] = (
    "FULLPOS_MAX_MEM_BYTES",
    "FULLPOS_MIN_CHUNK_BYTES",
    "FULLPOS_SLAB_TARGET_BYTES",
    "FULLPOS_SLAB_LEVELS",
)


def has_explicit_slab_override(
    budget: ResourceBudget | None = None,
    policy: PlannerPolicy | Mapping[str, Any] | str | None = None,
) -> bool:
    """Return True if an explicit/active budget, non-default policy, or slab env var is set."""
    eff_policy = coerce_planner_policy(policy)
    if eff_policy is not None and any(
        getattr(eff_policy, f.name) != getattr(_DEFAULT_PLANNER_POLICY, f.name)
        for f in fields(PlannerPolicy)
    ):
        return True
    eff_budget = budget if budget is not None else get_active_resource_budget()
    if eff_budget is not None and any(
        getattr(eff_budget, attr, None) is not None
        for attr in _EXPLICIT_SLAB_BUDGET_ATTRS
    ):
        return True
    return any(bool(os.environ.get(var, "").strip()) for var in _EXPLICIT_SLAB_ENV_VARS)


def can_monolithic_auto_slab(
    *arrays: Any,
    nfield: int,
    work_dtype: Any = None,
    chunk_size: int | Literal["auto"] | None,
    work_mult: int = 3,
    extra_bytes: int = 0,
    inputs_contiguous: bool | None = None,
    est_input_bytes: int | None = None,
    budget: ResourceBudget | None = None,
    policy: PlannerPolicy | Mapping[str, Any] | str | None = None,
    probe_hw: Any = None,
) -> bool:
    """Return True when ``chunk_size='auto'`` can safely dispatch monolithically in RAM."""
    if not (isinstance(chunk_size, str) and chunk_size.strip().lower() == "auto"):
        return False
    if nfield <= 1:
        return True
    if arrays:
        if work_dtype is None or not all(
            arr.flags.c_contiguous and arr.dtype == work_dtype for arr in arrays
        ):
            return False
    elif not inputs_contiguous:
        return False
    if has_explicit_slab_override(budget=budget, policy=policy):
        return False
    hw_probe = probe_hardware_snapshot if probe_hw is None else probe_hw
    hw = hw_probe(budget)
    avail = hw.per_worker_available_bytes
    if avail is not None:
        if avail <= 0:
            return False
        raw_bytes = (
            sum(int(arr.nbytes) for arr in arrays)
            if arrays
            else max(0, int(est_input_bytes or 0))
        )
        est_bytes = raw_bytes * max(1, int(work_mult)) + max(0, int(extra_bytes))
        if est_bytes > int(avail * 0.5):
            return False
    return True


@dataclass(frozen=True, slots=True)
class DaskRuntimeContext:
    """Pickleable snapshot of active FullPos runtime budget and thread settings."""

    budget: ResourceBudget | None = None
    num_threads: int | None = None

    def __dask_tokenize__(self) -> tuple[Any, ...]:
        return (DaskRuntimeContext, self.budget, self.num_threads)


def capture_dask_runtime_context(
    *,
    num_threads: int | None = None,
    budget: ResourceBudget | None = None,
    max_mem: int | float | str | None = None,
    policy: PlannerPolicy | Mapping[str, Any] | str | None = None,
) -> DaskRuntimeContext:
    """Capture active ``ResourceBudget`` and effective ``num_threads`` at graph-build time."""
    if budget is None and max_mem is None and policy is None:
        captured_budget = get_active_resource_budget()
    else:
        captured_budget = resource_budget(budget, max_mem=max_mem, policy=policy).budget

    if num_threads is not None:
        eff_threads: int | None = _parse_positive_threads(num_threads, "num_threads")
    elif captured_budget is not None and captured_budget.threads_per_worker is not None:
        eff_threads = _parse_positive_threads(
            captured_budget.threads_per_worker, "num_threads"
        )
    else:
        eff_threads = active_num_threads()

    return DaskRuntimeContext(budget=captured_budget, num_threads=eff_threads)


def _block_auto_threads_enabled() -> bool:
    """Return True unless ``FULLPOS_DASK_AUTO_THREADS`` explicitly disables auto-scoping."""
    raw = os.environ.get(_DASK_AUTO_THREADS_ENV)
    if raw is None:
        return True
    return raw.strip().lower() not in _FALSY_ENV_VALUES


def _pool_max_workers(pool: Any) -> int | None:
    for candidate in (
        pool,
        getattr(pool, "pool", None),
        getattr(pool, "_pool", None),
    ):
        if candidate is None:
            continue
        max_workers = getattr(candidate, "_max_workers", None)
        if isinstance(max_workers, int) and not isinstance(max_workers, bool):
            return max_workers
        processes = getattr(candidate, "_processes", None)
        if isinstance(processes, int) and not isinstance(processes, bool):
            return processes
    return None


def _thread_container_contains(container: Any, curr: threading.Thread) -> bool:
    if not isinstance(container, Collection) or isinstance(
        container, (str, bytes, Mapping)
    ):
        return False
    try:
        return curr in container
    except Exception:
        return False


def _pool_has_concurrent_thread(pool: Any, curr: threading.Thread) -> bool | None:
    if pool is None:
        return None
    inner = getattr(pool, "pool", None)
    inner_priv = getattr(pool, "_pool", None)
    containers = (
        getattr(pool, "_threads", None),
        inner_priv,
        getattr(inner, "_threads", None) if inner is not None else None,
        getattr(inner, "_pool", None) if inner is not None else None,
        getattr(inner_priv, "_threads", None) if inner_priv is not None else None,
        getattr(inner_priv, "_pool", None) if inner_priv is not None else None,
    )
    matched = any(
        _thread_container_contains(container, curr) for container in containers
    )
    if not matched:
        for candidate in (pool, inner, inner_priv):
            prefix = getattr(candidate, "_thread_name_prefix", None)
            if (
                isinstance(prefix, str)
                and prefix
                and curr.name.startswith(f"{prefix}_")
            ):
                matched = True
                break
    if matched:
        mw = _pool_max_workers(pool)
        return True if mw is None else mw > 1
    return None


def _is_concurrent_worker_thread() -> bool:
    """Detect whether the current block is running on a multi-threaded worker.

    Uses ``sys.modules`` inspection only so ``dask`` and ``distributed`` are never
    imported eagerly.
    """
    dist_mod = sys.modules.get("distributed")
    if dist_mod is not None:
        get_worker = getattr(dist_mod, "get_worker", None)
        if callable(get_worker):
            try:
                worker = get_worker()
            except Exception:
                worker = None
            if worker is not None:
                state = getattr(worker, "state", None)
                nthreads = getattr(state, "nthreads", None)
                if nthreads is None:
                    nthreads = getattr(worker, "nthreads", None)
                if isinstance(nthreads, int) and not isinstance(nthreads, bool):
                    return nthreads > 1
                return False

    curr = threading.current_thread()
    if curr is threading.main_thread():
        return False

    dask_threaded = sys.modules.get("dask.threaded")
    if dask_threaded is not None:
        matched = _pool_has_concurrent_thread(
            getattr(dask_threaded, "default_pool", None), curr
        )
        if matched is not None:
            return matched

        pools_lock = getattr(dask_threaded, "pools_lock", None)
        pools = getattr(dask_threaded, "pools", None)
        if pools is not None:
            try:
                lock_ctx: Any = pools_lock if pools_lock is not None else nullcontext()
                with lock_ctx:
                    pool_list = [
                        p for per_thread in pools.values() for p in per_thread.values()
                    ]
            except Exception:
                pool_list = []
            for pool in pool_list:
                matched = _pool_has_concurrent_thread(pool, curr)
                if matched is not None:
                    return matched

    dask_mod = sys.modules.get("dask")
    if dask_mod is not None:
        dask_config = getattr(dask_mod, "config", None)
        if dask_config is not None:
            sched = dask_config.get("scheduler", None)
            if sched in ("synchronous", "single-threaded"):
                return False
            matched = _pool_has_concurrent_thread(dask_config.get("pool", None), curr)
            if matched is not None:
                return matched

    return curr.name.startswith("ThreadPoolExecutor-")


class _ContextAwareBlockCallable:
    """Top-level pickleable wrapper that restores FullPos runtime context inside Dask blocks."""

    __slots__ = ("__wrapped__", "_context", "_func")

    def __init__(self, func: Callable[..., Any], context: DaskRuntimeContext) -> None:
        self._func = func
        self._context = context
        self.__wrapped__ = func

    @property
    def __name__(self) -> str:
        return str(getattr(self._func, "__name__", type(self._func).__name__))

    def __reduce__(self) -> tuple[Any, ...]:
        return (_ContextAwareBlockCallable, (self._func, self._context))

    def __dask_tokenize__(self) -> tuple[Any, ...]:
        return (_ContextAwareBlockCallable, self._func, self._context)

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        ctx = self._context
        eff_threads = ctx.num_threads
        if eff_threads is None:
            runtime_threads = active_num_threads()
            if runtime_threads is not None:
                eff_threads = runtime_threads
            elif _block_auto_threads_enabled() and _is_concurrent_worker_thread():
                eff_threads = 1
        if ctx.budget is None and eff_threads is None:
            return self._func(*args, **kwargs)
        budget_ctx: Any = (
            resource_budget(ctx.budget) if ctx.budget is not None else nullcontext()
        )
        thread_ctx: Any = (
            scoped_threads(eff_threads) if eff_threads is not None else nullcontext()
        )
        with budget_ctx, thread_ctx:
            return self._func(*args, **kwargs)


def wrap_dask_block_callable(
    func: Callable[..., Any],
    context: DaskRuntimeContext | None = None,
    *,
    num_threads: int | None = None,
    budget: ResourceBudget | None = None,
    max_mem: int | float | str | None = None,
    policy: PlannerPolicy | Mapping[str, Any] | str | None = None,
) -> _ContextAwareBlockCallable:
    """Wrap ``func`` so Dask workers execute it with the captured FullPos runtime context."""
    ctx = (
        context
        if context is not None
        else capture_dask_runtime_context(
            num_threads=num_threads,
            budget=budget,
            max_mem=max_mem,
            policy=policy,
        )
    )
    return _ContextAwareBlockCallable(func, ctx)


def map_blocks_with_context(
    func: Callable[..., Any],
    *args: Any,
    context: DaskRuntimeContext | None = None,
    context_num_threads: int | None = None,
    context_budget: ResourceBudget | None = None,
    context_max_mem: int | float | str | None = None,
    context_policy: PlannerPolicy | Mapping[str, Any] | str | None = None,
    **kwargs: Any,
) -> Any:
    """Invoke ``dask.array.map_blocks`` while propagating active FullPos budget and threads."""
    import dask.array as da

    eff_num_threads = (
        context_num_threads
        if context_num_threads is not None
        else kwargs.get("num_threads")
    )
    wrapped = wrap_dask_block_callable(
        func,
        context=context,
        num_threads=eff_num_threads,
        budget=context_budget,
        max_mem=context_max_mem,
        policy=context_policy,
    )
    return da.map_blocks(wrapped, *args, **kwargs)


__all__ = [
    "DaskRuntimeContext",
    "DataFootprint",
    "HardwareSnapshot",
    "OperatorCostProfile",
    "PlannerPolicy",
    "ResourceBudget",
    "active_num_threads",
    "active_rayon_threads",
    "can_monolithic_auto_slab",
    "capture_dask_runtime_context",
    "coerce_planner_policy",
    "get_active_resource_budget",
    "has_explicit_slab_override",
    "map_blocks_with_context",
    "plan_dynamic_batch_size",
    "probe_hardware_snapshot",
    "resolve_budget_value",
    "resolve_planner_policy_dict",
    "resolve_slab_chunk_size",
    "resource_budget",
    "scoped_threads",
    "unwrap_memory_estimate",
    "wrap_dask_block_callable",
]
