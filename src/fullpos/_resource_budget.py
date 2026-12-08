"""Thread- and async-safe ``contextvars``-backed resource budget scoping."""

from __future__ import annotations

import contextvars
import os
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

_ACTIVE_RESOURCE_BUDGET: contextvars.ContextVar[ResourceBudget | None] = (
    contextvars.ContextVar("fullpos_active_resource_budget", default=None)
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

    @property
    def max_threads(self) -> int | None:
        return self.threads_per_worker


def get_active_resource_budget() -> ResourceBudget | None:
    """Return the currently active :class:`ResourceBudget` or ``None``."""
    return _ACTIVE_RESOURCE_BUDGET.get()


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
        }
    if isinstance(obj, Mapping):
        out: dict[str, Any] = {}
        if obj.get("max_mem") is not None:
            out["max_mem"] = obj["max_mem"]
        elif obj.get("estimated_total_rss_bytes") is not None:
            out["max_mem"] = int(obj["estimated_total_rss_bytes"])
        elif obj.get("budget_bytes") is not None:
            nw = int(obj.get("num_workers") or 1)
            out["max_mem"] = int(obj["budget_bytes"]) * max(1, nw)
        if obj.get("num_workers") is not None:
            out["num_workers"] = int(obj["num_workers"])
        tpw = obj.get("threads_per_worker", obj.get("max_threads", obj.get("rayon_threads_per_worker")))
        if tpw is not None:
            out["threads_per_worker"] = int(tpw)
        for key in (
            "shared_mmap_bytes",
            "extra_private_bytes",
            "storage_chunk_levels",
            "prefetch_buffers",
            "vertical_chunk_levels",
        ):
            if obj.get(key) is not None:
                out[key] = int(obj[key])
        for bkey in ("clamp_low_ram", "prefer_physical_cores"):
            if obj.get(bkey) is not None:
                out[bkey] = bool(obj[bkey])
        if obj.get("cooperative_ledger") is not None:
            out["cooperative_ledger"] = obj["cooperative_ledger"]
        elif obj.get("cooperative_ledger_dir") is not None:
            out["cooperative_ledger"] = obj["cooperative_ledger_dir"]
        return out

    # Duck-typed WorkerPoolPlan / StreamRegridPlan / custom plan objects
    out = {}
    if getattr(obj, "estimated_total_rss_bytes", None) is not None:
        out["max_mem"] = int(obj.estimated_total_rss_bytes)
    elif getattr(obj, "budget_bytes", None) is not None:
        nw = int(getattr(obj, "num_workers", 1) or 1)
        out["max_mem"] = int(obj.budget_bytes) * max(1, nw)
    if getattr(obj, "num_workers", None) is not None:
        out["num_workers"] = int(obj.num_workers)
    tpw = getattr(obj, "rayon_threads_per_worker", getattr(obj, "threads_per_worker", None))
    if tpw is not None:
        out["threads_per_worker"] = int(tpw)
    for key in (
        "shared_mmap_bytes",
        "extra_private_bytes",
        "storage_chunk_levels",
        "prefetch_buffers",
        "vertical_chunk_levels",
    ):
        val = getattr(obj, key, None)
        if val is not None:
            out[key] = int(val)
    for bkey in ("clamp_low_ram", "prefer_physical_cores"):
        bval = getattr(obj, bkey, None)
        if bval is not None:
            out[bkey] = bool(bval)
    if getattr(obj, "cooperative_ledger_dir", None) is not None:
        out["cooperative_ledger"] = obj.cooperative_ledger_dir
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
        threads_per_worker: int | None = None,
        shared_mmap_bytes: int | None = None,
        extra_private_bytes: int | None = None,
        clamp_low_ram: bool | None = None,
        prefer_physical_cores: bool | None = None,
        storage_chunk_levels: int | None = None,
        prefetch_buffers: int | None = None,
        vertical_chunk_levels: int | None = None,
        cooperative_ledger: bool | str | os.PathLike[str] | Any | None = None,
    ) -> None:
        parent = get_active_resource_budget()
        base: dict[str, Any] = _extract_from_plan_or_mapping(parent)
        base.update({k: v for k, v in _extract_from_plan_or_mapping(plan_or_budget).items() if v is not None})

        eff_threads = threads_per_worker if threads_per_worker is not None else max_threads
        explicit: dict[str, Any] = {
            "max_mem": max_mem,
            "num_workers": int(num_workers) if num_workers is not None else None,
            "threads_per_worker": int(eff_threads) if eff_threads is not None else None,
            "shared_mmap_bytes": int(shared_mmap_bytes) if shared_mmap_bytes is not None else None,
            "extra_private_bytes": int(extra_private_bytes) if extra_private_bytes is not None else None,
            "clamp_low_ram": bool(clamp_low_ram) if clamp_low_ram is not None else None,
            "prefer_physical_cores": bool(prefer_physical_cores) if prefer_physical_cores is not None else None,
            "storage_chunk_levels": int(storage_chunk_levels) if storage_chunk_levels is not None else None,
            "prefetch_buffers": int(prefetch_buffers) if prefetch_buffers is not None else None,
            "vertical_chunk_levels": int(vertical_chunk_levels) if vertical_chunk_levels is not None else None,
            "cooperative_ledger": cooperative_ledger,
        }
        for k, v in explicit.items():
            if v is not None:
                base[k] = v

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
        )
        self._token: contextvars.Token[ResourceBudget | None] | None = None

    def __enter__(self) -> ResourceBudget:
        self._token = _ACTIVE_RESOURCE_BUDGET.set(self.budget)
        return self.budget

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if self._token is not None:
            _ACTIVE_RESOURCE_BUDGET.reset(self._token)
            self._token = None


__all__ = [
    "ResourceBudget",
    "get_active_resource_budget",
    "resource_budget",
]
