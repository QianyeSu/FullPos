"""Shared DRY vertical streaming dispatch and budget-aware slabbing helpers.

Coordinates ``StreamingVerticalInterpAccumulator``, ``AdaptiveVerticalChunker``,
``OperatorCostProfile``, and ``resolve_slab_chunk_size`` across the vertical
interpolation targets, conservative remapping, and diagnostics without importing
``xarray``, ``pandas``, or ``dask`` at module import time.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import nullcontext
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

from .._column_layout import pack_vertical_2d, stitch_target_into, unpack_vertical_2d
from .._resource_budget import (
    _DEFAULT_PLANNER_POLICY,
    DataFootprint,
    OperatorCostProfile,
    PlannerPolicy,
    ResourceBudget,
    _resolve_per_worker_budget_bytes,
    active_num_threads,
    coerce_planner_policy,
    get_active_resource_budget,
    plan_dynamic_batch_size,
    resolve_budget_value,
    resolve_planner_policy_dict,
    resolve_slab_chunk_size,
    scoped_threads,
)
from .._units import convert_to_si
from .._xarray_compat import (
    import_xarray,
    is_dataarray,
    is_dataset,
    is_xarray,
    lazy_chunks,
)
from ..errors import FullposDimensionError
from ..metadata import append_history
from ..native import load_native_fn
from ._common import align_labeled_dataarray, pressure_coord_in_pa
from ._hybrid import (
    _HYBRID_DIM_CANDIDATES,
    _find_hybrid_dim,
    _find_surface_pressure_in_dataset,
    _find_wind_pair_names,
    _hybrid_aux_var_names,
    _normalize_surface_pressure,
    _resolve_hybrid_coeffs_from_context,
    _select_hybrid_coefficients_for_levels,
    validate_hybrid_ab_tolerant,
)
from ._lazy_blocks import (
    SHAREABLE_LAZY_TP_KINDS,
    TargetPressureSpec,
    has_lazy_input,
    infer_lazy_non_v_chunks,
    lazy_target_pressure_spec_key,
    map_lazy_geopotential_interp,
    map_lazy_scalar_interp,
    map_lazy_target_pressures,
    map_lazy_wind_pair_interp,
)
from ._shape_utils import (
    dim_sizes_equal as _dim_sizes_equal,
    is_unknown_size as _is_unknown_size,
    shape_has_unknown as _shape_has_unknown,
    shapes_equal as _shapes_equal,
)
from .common import build_vertical_coords
from .constants import format_history_with_constants

if TYPE_CHECKING:
    import xarray as xr

_AUTO_CHUNK_ELEMENTS = 4_000_000
_AUTO_CHUNK_TARGET_COLS = 65_536
_TP_CACHE_MAX_BYTES = 128 * 1024 * 1024
_PRESSURE_DIM_CANDIDATES: tuple[str, ...] = (
    "pressure",
    "plev",
    "isobaricInPa",
    "isobaricInhPa",
)
_HEIGHT_DIM_CANDIDATES: tuple[str, ...] = (
    "height",
    "altitude",
    "z",
    "level",
    "lev",
)


@dataclass(frozen=True, slots=True)
class VerticalStreamPlan:
    """Resolved vertical streaming + horizontal slabbing execution plan."""

    should_stream: bool
    v_chunk_levels: int | None
    lead_chunks: dict[str, int] | None
    storage_chunk_levels: int | None
    planned_chunk_levels: int


def _prod(dims: Sequence[int]) -> int:
    out = 1
    for d in dims:
        out *= int(d)
    return out


def _probe_system_memory_safe() -> dict[str, Any] | None:
    try:
        return dict(load_native_fn("probe_system_memory")())
    except Exception:
        return None


def parse_chunks_arg(
    chunks: Any,
    vdim: str | None,
) -> tuple[int | None, dict[str, int] | None]:
    """Validate and split ``chunks`` into ``(v_chunk_explicit, lead_chunks)``."""
    if chunks is None:
        return None, None
    if isinstance(chunks, bool):
        raise ValueError("chunks must be a positive integer or mapping, not bool")
    if isinstance(chunks, int):
        iv = int(chunks)
        if iv <= 0:
            raise ValueError("chunk sizes must be positive")
        return iv, None
    if isinstance(chunks, Mapping):
        v_chunk_explicit: int | None = None
        lead: dict[str, int] = {}
        for k, v in chunks.items():
            if v is None or v == -1:
                continue
            if isinstance(v, bool):
                raise ValueError("chunk sizes must be positive integers, not bool")
            iv = int(v)
            if iv <= 0:
                raise ValueError("chunk sizes must be positive")
            ks = str(k)
            if vdim is not None and ks == vdim:
                v_chunk_explicit = iv
            else:
                lead[ks] = iv
        return v_chunk_explicit, (lead or None)
    raise TypeError(
        f"chunks must be a mapping, int, or None; got {type(chunks).__name__!r}"
    )


def resolve_leading_chunks_arg(
    chunks: Any,
    dims: Sequence[Any],
    *,
    vdim: str | None = None,
    exclude_dims: Sequence[str] = (),
    label: str = "input",
) -> dict[str, int] | None:
    """Validate ``chunks`` and resolve an explicit leading-dimension chunk map."""
    if chunks is None:
        return None
    dim_strs = tuple(str(d) for d in dims)
    if isinstance(chunks, bool):
        raise ValueError(
            f"{label} chunks must be a mapping or positive integer, not bool"
        )
    if isinstance(chunks, Mapping):
        unknown = {str(k) for k in chunks} - set(dim_strs)
        if unknown:
            raise ValueError(
                f"chunks contains dimensions not present in {label}: {sorted(unknown)}"
            )
    v_chunk_explicit, lead_chunks = parse_chunks_arg(chunks, vdim)
    excluded = {str(d) for d in exclude_dims}
    if vdim is not None:
        excluded.add(str(vdim))
    if isinstance(chunks, int):
        assert v_chunk_explicit is not None
        eligible = [d for d in dim_strs if d not in excluded]
        return {eligible[0]: v_chunk_explicit} if eligible else None
    if lead_chunks is None:
        return None
    filtered = {k: v for k, v in lead_chunks.items() if k not in excluded}
    return filtered or None


def _detect_lazy_vertical_chunks(
    arrays: Sequence[Any],
    vdim: str,
) -> tuple[bool, int | None]:
    """Return ``(has_multi_vertical_dask_chunks, storage_chunk_levels)``."""
    has_lazy_v = False
    storage_chunk_levels: int | None = None
    for arr in arrays:
        if arr is None:
            continue
        da_chunks = lazy_chunks(arr)
        dims = getattr(arr, "dims", ())
        if da_chunks is None or vdim not in dims:
            continue
        v_chunks = da_chunks[dims.index(vdim)]
        if v_chunks:
            sc = max(1, int(v_chunks[0]))
            storage_chunk_levels = (
                sc if storage_chunk_levels is None else min(storage_chunk_levels, sc)
            )
            if len(v_chunks) > 1:
                has_lazy_v = True
    return has_lazy_v, storage_chunk_levels


def build_vertical_operator_profile(
    *,
    name: str,
    ncol: int,
    nlev: int,
    nout: int,
    itemsize: int,
    n_input_fields: int = 1,
    n_output_fields: int = 1,
    has_seam: bool = True,
    has_hydro: bool = False,
) -> OperatorCostProfile:
    """Build an :class:`OperatorCostProfile` for vertical streaming operators."""
    eff_ncol = max(1, int(ncol))
    eff_nlev = max(1, int(nlev))
    eff_nout = max(1, int(nout))
    eff_item = max(1, int(itemsize))
    eff_in = max(1, int(n_input_fields))
    eff_out = max(1, int(n_output_fields))
    fixed_table_bytes = (eff_nlev + 1) * 16 + eff_ncol * 8
    scratch_bytes_per_unit = max(1, eff_ncol * eff_in * eff_item)
    seam_bytes = (3 * eff_in * eff_ncol * 8) if has_seam else 0
    hydro_bytes = (eff_ncol * 16) if has_hydro else 0
    output_state_bytes = max(
        0, eff_ncol * eff_nout * eff_item * eff_out + seam_bytes + hydro_bytes
    )
    return OperatorCostProfile(
        name=name,
        fixed_table_bytes=fixed_table_bytes,
        scratch_bytes_per_unit=scratch_bytes_per_unit,
        output_state_bytes=output_state_bytes,
        optimal_min_batch=16,
        optimal_max_batch=max(64, eff_nlev),
        batch_axis_kind="level",
    )


def estimate_vertical_interp_memory(
    *,
    ncol: int,
    nlev: int,
    nout: int,
    chunk_levels: int,
    itemsize: int,
    n_input_fields: int = 1,
    n_output_fields: int = 1,
    has_seam: bool = True,
    has_hydro: bool = False,
) -> dict[str, int]:
    """Estimate pre-flight resident state, input slab, and peak bytes."""
    op = build_vertical_operator_profile(
        name="vertical_estimate",
        ncol=ncol,
        nlev=nlev,
        nout=nout,
        itemsize=itemsize,
        n_input_fields=n_input_fields,
        n_output_fields=n_output_fields,
        has_seam=has_seam,
        has_hydro=has_hydro,
    )
    per_level_input_bytes = op.scratch_bytes_per_unit
    per_chunk_input_bytes = max(1, int(chunk_levels)) * per_level_input_bytes
    state_bytes = op.output_state_bytes + op.fixed_table_bytes
    return {
        "state_bytes": state_bytes,
        "per_level_input_bytes": per_level_input_bytes,
        "per_chunk_input_bytes": per_chunk_input_bytes,
        "peak_bytes": state_bytes + per_chunk_input_bytes,
    }


def resolve_numpy_column_slab_size(
    ncol: int,
    nlev: int,
    itemsize: int,
    *,
    name: str,
    n_fields: int = 1,
    chunks: Any = None,
    explicit_batch: int | None = None,
    scratch_per_col_level: int = 8,
    state_bytes_per_col: int = 64,
    budget: ResourceBudget | None = None,
    policy: PlannerPolicy | Mapping[str, Any] | str | None = None,
) -> int:
    """Resolve column/element slab size for pure-NumPy and mapping entry points.

    Honors explicit integer (or mapping) ``chunks`` and/or ``explicit_batch``, and
    otherwise plans a memory-bounded batch size against the active ``ResourceBudget``.
    """
    explicit_chunk, lead_chunks = parse_chunks_arg(chunks, None)
    if explicit_chunk is None and lead_chunks:
        explicit_chunk = min(lead_chunks.values())
    eff_ncol = max(1, int(ncol))
    eff_explicit: int | None = None
    if explicit_chunk is not None and explicit_batch is not None:
        eff_explicit = min(max(1, int(explicit_chunk)), max(1, int(explicit_batch)))
    elif explicit_chunk is not None:
        eff_explicit = max(1, int(explicit_chunk))
    elif explicit_batch is not None:
        eff_explicit = max(1, int(explicit_batch))
    if eff_explicit is not None:
        return min(eff_ncol, eff_explicit)

    eff_budget = budget if budget is not None else get_active_resource_budget()
    explicit_policy = coerce_planner_policy(policy)
    op = OperatorCostProfile(
        name=name,
        scratch_bytes_per_unit=(
            max(1, int(nlev))
            * max(0, int(scratch_per_col_level))
            * max(1, int(n_fields))
        ),
        output_state_bytes=max(0, int(state_bytes_per_col)),
        optimal_min_batch=1,
        optimal_max_batch=eff_ncol,
        batch_axis_kind="point",
    )
    return int(
        plan_dynamic_batch_size(
            DataFootprint(
                n_units=eff_ncol,
                cols_per_unit=max(1, int(nlev)),
                itemsize=max(1, int(itemsize)),
                n_active_fields=max(1, int(n_fields)),
            ),
            operator=op,
            chunk_size="auto",
            budget=eff_budget,
            policy=explicit_policy,
        )
    )


def resolve_column_slab_size(
    ncol: int,
    nlev: int,
    itemsize: int,
    *,
    name: str,
    n_fields: int = 1,
    fixed_table_bytes: int = 0,
    scratch_per_col_bytes: int = 0,
    output_state_bytes: int = 0,
    chunk_size: int | Literal["auto"] | None = "auto",
    budget: ResourceBudget | None = None,
    policy: PlannerPolicy | Mapping[str, Any] | str | None = None,
) -> int:
    """Resolve dynamic column slab size using ``OperatorCostProfile`` and ``resolve_slab_chunk_size``."""
    eff_ncol = max(1, int(ncol))
    eff_nlev = max(1, int(nlev))
    eff_item = max(1, int(itemsize))
    eff_fields = max(1, int(n_fields))
    eff_budget = budget if budget is not None else get_active_resource_budget()
    explicit_policy = coerce_planner_policy(policy)

    op = OperatorCostProfile(
        name=name,
        fixed_table_bytes=max(0, int(fixed_table_bytes)),
        scratch_bytes_per_unit=max(0, int(scratch_per_col_bytes)),
        output_state_bytes=max(0, int(output_state_bytes)),
        optimal_min_batch=1,
        optimal_max_batch=max(64, eff_ncol),
        batch_axis_kind="point",
    )
    return int(
        resolve_slab_chunk_size(
            eff_ncol,
            eff_nlev,
            eff_item,
            n_active_fields=eff_fields,
            chunk_size=chunk_size,
            budget=eff_budget,
            policy=explicit_policy,
            operator=op,
        )
    )


def resolve_leading_slab_chunks(
    obj: Any,
    *,
    exclude_dims: Sequence[str],
    vdim: str | None = None,
    nout: int | None = None,
    n_fields: int = 1,
    itemsize: int | None = None,
    bk0: float | None = None,
    vertical_streaming_supported: bool = True,
    explicit_chunks: dict[str, int] | None = None,
    budget: ResourceBudget | None = None,
    policy: PlannerPolicy | Mapping[str, Any] | str | None = None,
    force_stream: bool = False,
) -> dict[str, int] | None:
    """Choose budget-bounded leading-dimension chunks without splitting excluded dims."""
    obj_sizes = getattr(obj, "shape", None)
    if obj_sizes is None:
        obj_sizes = tuple(obj.sizes.values()) if hasattr(obj, "sizes") else ()
    if _shape_has_unknown(obj_sizes) or _is_unknown_size(getattr(obj, "size", 0)):
        raise FullposDimensionError(
            f"cannot plan leading slabs for Dask input with unknown (nan) chunk sizes "
            f"{tuple(obj_sizes)!r}; call .compute_chunk_sizes() on the input first"
        )
    if explicit_chunks is not None:
        return explicit_chunks
    excluded = set(exclude_dims)
    leading_dims = [str(dim) for dim in obj.dims if str(dim) not in excluded]
    if not leading_dims:
        return None

    eff_budget = budget if budget is not None else get_active_resource_budget()
    explicit_policy = coerce_planner_policy(policy)
    policy_obj, _ = resolve_planner_policy_dict(explicit_policy, eff_budget)
    eff_policy = policy_obj if policy_obj is not None else _DEFAULT_PLANNER_POLICY
    per_worker_budget = _resolve_per_worker_budget_bytes(eff_budget)

    nlev = (
        max(1, int(obj.sizes[vdim])) if (vdim is not None and vdim in obj.dims) else 1
    )
    eff_nout = max(1, int(nout)) if nout is not None else nlev
    total_size = int(getattr(obj, "size", 0))
    ncol = max(1, total_size // nlev) if total_size > 0 else 0
    if ncol <= 1:
        return None
    eff_item = (
        int(itemsize)
        if itemsize is not None
        else max(1, int(getattr(getattr(obj, "dtype", None), "itemsize", 8)))
    )
    eff_fields = max(1, int(n_fields))

    if vertical_streaming_supported:
        # Output state + seam + a modest vertical slab working set per column.
        bytes_per_col = max(
            1,
            (eff_nout + 3 * eff_fields) * max(eff_item, 8)
            + min(nlev, 16) * eff_fields * eff_item,
        )
    else:
        # Full-column monolithic operators hold all nlev levels simultaneously.
        bytes_per_col = max(1, nlev * max(eff_item, 8) * max(3, eff_fields))

    full_working_bytes = ncol * bytes_per_col
    target_cols: int | None = None
    if total_size > _AUTO_CHUNK_ELEMENTS and bk0 == 0.0:
        target_cols = _AUTO_CHUNK_TARGET_COLS

    if per_worker_budget is not None:
        allowed_bytes = max(
            bytes_per_col,
            int(per_worker_budget * float(eff_policy.slab_budget_fraction)),
        )
        if full_working_bytes > allowed_bytes:
            budget_cols = max(1, allowed_bytes // bytes_per_col)
            target_cols = (
                budget_cols if target_cols is None else min(target_cols, budget_cols)
            )

    if eff_budget is not None or explicit_policy is not None:
        if (
            eff_budget is not None
            and eff_budget.vertical_chunk_levels is not None
            and not vertical_streaming_supported
        ):
            v_levels = max(1, int(eff_budget.vertical_chunk_levels))
            if v_levels < nlev:
                v_cols = max(1, (ncol * v_levels) // nlev)
                target_cols = (
                    v_cols if target_cols is None else min(target_cols, v_cols)
                )

        eff_min_bytes = int(
            resolve_budget_value(
                None
                if explicit_policy is None
                else explicit_policy.slab_min_chunk_bytes,
                eff_budget,
                "slab_min_chunk_bytes",
                eff_policy.slab_min_chunk_bytes,
            )
        )
        eff_target_bytes = int(
            resolve_budget_value(
                None if explicit_policy is None else explicit_policy.slab_target_bytes,
                eff_budget,
                "slab_target_bytes",
                eff_policy.slab_target_bytes,
            )
        )
        if (
            explicit_policy is not None
            or (
                eff_budget is not None
                and (
                    eff_budget.policy is not None
                    or eff_budget.slab_min_chunk_bytes is not None
                    or eff_budget.slab_target_bytes is not None
                )
            )
        ) and full_working_bytes > eff_min_bytes:
            p_cols = max(1, eff_target_bytes // bytes_per_col)
            target_cols = p_cols if target_cols is None else min(target_cols, p_cols)

        clamp_low = (
            True
            if (eff_budget is None or eff_budget.clamp_low_ram is None)
            else bool(eff_budget.clamp_low_ram)
        )
        if clamp_low and eff_policy.low_ram_ceiling_bytes > 0:
            if explicit_policy is not None or (
                eff_budget is not None and eff_budget.policy is not None
            ):
                low_cap = max(
                    bytes_per_col,
                    int(
                        eff_policy.low_ram_ceiling_bytes
                        * float(eff_policy.slab_budget_fraction)
                    ),
                )
                if full_working_bytes > low_cap:
                    cap_cols = max(1, low_cap // bytes_per_col)
                    target_cols = (
                        cap_cols if target_cols is None else min(target_cols, cap_cols)
                    )
            if total_size > _AUTO_CHUNK_ELEMENTS:
                probe = _probe_system_memory_safe()
                if (
                    probe is not None
                    and int(probe.get("total_bytes", 0))
                    <= eff_policy.low_ram_ceiling_bytes
                ):
                    low_cols = _AUTO_CHUNK_TARGET_COLS
                    if (
                        int(probe.get("available_bytes", 0))
                        <= eff_policy.ultra_low_ram_ceiling_bytes
                    ):
                        low_cols = max(1, _AUTO_CHUNK_TARGET_COLS // 2)
                    target_cols = (
                        low_cols if target_cols is None else min(target_cols, low_cols)
                    )

    if target_cols is None or target_cols >= ncol:
        if not force_stream:
            return None
        for dim_str in leading_dims:
            size = int(obj.sizes[dim_str])
            if size > 1:
                return {dim_str: max(1, size // 2)}
        return None

    auto: dict[str, int] = {}
    remaining_inner = 1
    for dim_str in obj.dims:
        d_name = str(dim_str)
        if d_name != vdim and d_name in excluded:
            remaining_inner *= int(obj.sizes[dim_str])
    for dim_str in reversed(leading_dims):
        size = int(obj.sizes[dim_str])
        if size * remaining_inner <= target_cols:
            remaining_inner *= size
        else:
            auto[dim_str] = max(1, target_cols // remaining_inner)
            remaining_inner *= auto[dim_str]
    return auto or None


def resolve_interp_streaming_plan(
    obj: Any,
    *,
    vdim: str,
    chunks: Any,
    auto_stream: bool | None = None,
    n_fields: int = 1,
    n_output_fields: int = 1,
    nout: int = 1,
    extra_arrays: Sequence[Any] = (),
    operator_name: str = "vertical_interp",
    bk0: float | None = None,
    has_seam: bool = True,
    has_hydro: bool = False,
    allow_vertical_stream: bool = True,
) -> VerticalStreamPlan:
    """Decide whether to stream vertically and/or slab horizontally."""
    obj_sizes = getattr(obj, "shape", None)
    if obj_sizes is None:
        obj_sizes = tuple(obj.sizes.values()) if hasattr(obj, "sizes") else ()
    if _shape_has_unknown(obj_sizes) or _is_unknown_size(getattr(obj, "size", 0)):
        raise FullposDimensionError(
            f"{operator_name}: cannot plan streaming execution for Dask input with unknown "
            f"(nan) chunk sizes {tuple(obj_sizes)!r}; call .compute_chunk_sizes() on the input first"
        )
    v_chunk_explicit, lead_chunks = parse_chunks_arg(chunks, vdim)
    has_lazy_v, storage_chunk_levels = _detect_lazy_vertical_chunks(
        (obj, *extra_arrays), vdim
    )
    nlev = max(1, int(obj.sizes[vdim])) if vdim in obj.dims else 1
    total_size = int(getattr(obj, "size", 0))
    ncol = max(1, total_size // nlev) if total_size > 0 else 0
    itemsize = max(1, int(getattr(getattr(obj, "dtype", None), "itemsize", 8)))

    budget = get_active_resource_budget()
    policy_obj, _ = resolve_planner_policy_dict(None, budget)
    eff_policy = policy_obj if policy_obj is not None else _DEFAULT_PLANNER_POLICY
    per_worker_budget = _resolve_per_worker_budget_bytes(budget)

    op_profile = build_vertical_operator_profile(
        name=operator_name,
        ncol=ncol,
        nlev=nlev,
        nout=nout,
        itemsize=itemsize,
        n_input_fields=n_fields,
        n_output_fields=n_output_fields,
        has_seam=has_seam,
        has_hydro=has_hydro,
    )
    planned_k = resolve_slab_chunk_size(
        nlev,
        ncol,
        itemsize,
        n_active_fields=n_fields,
        chunk_size="auto",
        budget=budget,
        operator=op_profile,
        storage_chunk_levels=storage_chunk_levels,
    )

    if not allow_vertical_stream or auto_stream is False or nlev <= 1 or ncol == 0:
        # ``ncol == 0`` always takes the monolithic path so empty input is handled identically
        # for every ``auto_stream`` mode.
        should_stream = False
    elif auto_stream is True:
        should_stream = True
    else:
        should_stream = bool(
            has_lazy_v
            or (v_chunk_explicit is not None and v_chunk_explicit < nlev)
            or (planned_k < nlev)
        )
        if not should_stream and per_worker_budget is not None:
            est = estimate_vertical_interp_memory(
                ncol=ncol,
                nlev=nlev,
                nout=nout,
                chunk_levels=nlev,
                itemsize=itemsize,
                n_input_fields=n_fields,
                n_output_fields=n_output_fields,
                has_seam=has_seam,
                has_hydro=has_hydro,
            )
            threshold = max(
                1, int(per_worker_budget * float(eff_policy.high_watermark_ratio))
            )
            if est["peak_bytes"] > threshold:
                should_stream = True

    if (
        not should_stream
        and lead_chunks is None
        and isinstance(chunks, int)
        and hasattr(obj, "dims")
    ):
        lead_chunks = resolve_leading_chunks_arg(
            chunks, obj.dims, vdim=vdim, label="input"
        )

    if lead_chunks is None and auto_stream is not False:
        eff_bk0 = (
            None
            if (auto_stream is None and not should_stream and planned_k >= nlev)
            else bk0
        )
        lead_chunks = resolve_leading_slab_chunks(
            obj,
            exclude_dims=(vdim,),
            vdim=vdim,
            nout=nout,
            n_fields=n_fields,
            itemsize=itemsize,
            bk0=eff_bk0,
            vertical_streaming_supported=allow_vertical_stream,
        )

    eff_v_chunk = v_chunk_explicit if should_stream else None
    if should_stream and eff_v_chunk is None:
        if (
            has_lazy_v
            and storage_chunk_levels is not None
            and storage_chunk_levels < nlev
        ):
            eff_v_chunk = min(planned_k, storage_chunk_levels)
        elif planned_k < nlev:
            eff_v_chunk = planned_k

    return VerticalStreamPlan(
        should_stream=should_stream,
        v_chunk_levels=eff_v_chunk,
        lead_chunks=lead_chunks,
        storage_chunk_levels=storage_chunk_levels,
        planned_chunk_levels=planned_k,
    )


def iter_vertical_ranges(
    accumulator: Any,
    *,
    nlev: int,
    direction: str = "bottom_up",
    plan: VerticalStreamPlan | None = None,
    explicit_chunk_levels: int | None = None,
    storage_chunk_levels: int | None = None,
) -> Iterator[tuple[int, int]]:
    """Yield ``(k_start, k_stop)`` slices planned via ``AdaptiveVerticalChunker``."""
    from .streaming import AdaptiveVerticalChunker

    sc = (
        storage_chunk_levels
        if storage_chunk_levels is not None
        else (plan.storage_chunk_levels if plan is not None else None)
    )
    chunker = AdaptiveVerticalChunker.from_accumulator(
        accumulator,
        direction=direction,
        storage_chunk_levels=sc,
    )
    eff_explicit = (
        explicit_chunk_levels
        if explicit_chunk_levels is not None
        else (plan.v_chunk_levels if plan is not None else None)
    )
    if eff_explicit is not None:
        chunker.chunk_levels = min(nlev, max(1, int(eff_explicit)))
    elif plan is not None and plan.planned_chunk_levels < chunker.chunk_levels:
        chunker.chunk_levels = min(nlev, max(1, int(plan.planned_chunk_levels)))

    threads = getattr(chunker, "rayon_threads_per_worker", None)
    ctx = (
        scoped_threads(threads)
        if active_num_threads() is None and threads is not None
        else nullcontext()
    )
    with ctx:
        yield from chunker


def extract_chunk_strided(
    block: xr.DataArray,
    vdim: str,
    dtype: np.dtype,
) -> np.ndarray:
    """Extract a ``(n_outer, cl, n_inner)`` or ``(ncol, cl)`` chunk preserving ``dtype``."""
    v_axis = block.dims.index(vdim)
    raw = block.data if isinstance(block.data, np.ndarray) else np.asarray(block.values)
    outer = _prod(raw.shape[:v_axis])
    inner = _prod(raw.shape[v_axis + 1 :])
    cl = raw.shape[v_axis]
    contig = (
        raw
        if (raw.dtype == dtype and raw.flags.c_contiguous)
        else np.ascontiguousarray(raw, dtype=dtype)
    )
    if inner == 1:
        return contig.reshape((outer, cl))
    return contig.reshape((outer, cl, inner))


def unflatten_strided_output(
    native: np.ndarray,
    outer_shape: tuple[int, ...],
    inner_shape: tuple[int, ...],
    nout: int,
    out_dtype: np.dtype,
) -> np.ndarray:
    """Restore `(ncol, nout)` accumulator output to `outer_shape + (nout,) + inner_shape`."""
    arr = (
        native
        if (isinstance(native, np.ndarray) and native.dtype == out_dtype)
        else np.asarray(native, dtype=out_dtype)
    )
    n_outer = _prod(outer_shape)
    n_inner = _prod(inner_shape)
    if n_inner == 1:
        return arr.reshape(outer_shape + (nout,) + inner_shape)
    moved = np.moveaxis(arr.reshape((n_outer, n_inner, nout)), -1, 1)
    return moved.reshape(outer_shape + (nout,) + inner_shape)


def _stream_interp_block(
    *,
    mode: str,
    ak: np.ndarray,
    bk: np.ndarray,
    ps_flat: np.ndarray,
    target_pressures: np.ndarray,
    f0_block: xr.DataArray,
    f1_block: xr.DataArray | None,
    hybrid_dim: str,
    work_dtype: np.dtype,
    plan: VerticalStreamPlan,
    orog_flat: np.ndarray | None = None,
    constants: Any = None,
    extrap_config: dict[str, Any] | None = None,
) -> Any:
    """Stream one horizontal slab bottom-up into ``StreamingVerticalInterpAccumulator``."""
    from ._level_order import hybrid_levels_reversed
    from .streaming import StreamingVerticalInterpAccumulator

    nlev = int(f0_block.sizes[hybrid_dim])
    is_rev = hybrid_levels_reversed(ak, bk, ps_flat)
    ak_eff = np.asarray(ak[::-1] if is_rev else ak, dtype=np.float64)
    bk_eff = np.asarray(bk[::-1] if is_rev else bk, dtype=np.float64)
    if (
        mode != "ppgeop"
        and ak_eff.size > 0
        and float(ak_eff[0]) == 0.0
        and float(bk_eff[0]) == 0.0
    ):
        # Match compute_pp_pressures_col's PP_PRESSURE_FLOOR (0.1 Pa) at top half-level.
        ak_eff = ak_eff.copy()
        ak_eff[0] = 0.1
        if (
            ak_eff.size > 1
            and float(bk_eff[1]) == 0.0
            and 0.0 < float(ak_eff[1]) <= ak_eff[0]
        ):
            # Keep the half-level pressures strictly increasing.
            ak_eff[0] = 0.5 * float(ak_eff[1])

    if extrap_config is not None:
        acc = StreamingVerticalInterpAccumulator.hybrid(
            mode,
            ak_eff,
            bk_eff,
            ps_flat,
            target_pressures,
            orog=orog_flat,
            extrapolate=True,
            constants=constants,
            input_itemsize=work_dtype.itemsize,
            extrap_config=extrap_config,
        )
    else:
        acc = StreamingVerticalInterpAccumulator.hybrid(
            mode,
            ak_eff,
            bk_eff,
            ps_flat,
            target_pressures,
            orog=orog_flat,
            extrapolate=True,
            constants=constants,
            input_itemsize=work_dtype.itemsize,
        )
    for ks, ke in iter_vertical_ranges(
        acc, nlev=nlev, direction="bottom_up", plan=plan
    ):
        if is_rev:
            sl = {hybrid_dim: slice(nlev - ke, nlev - ks)}
            rev_sel = {hybrid_dim: slice(None, None, -1)}
            b0 = extract_chunk_strided(
                f0_block.isel(sl).isel(rev_sel), hybrid_dim, work_dtype
            )
            b1 = (
                extract_chunk_strided(
                    f1_block.isel(sl).isel(rev_sel), hybrid_dim, work_dtype
                )
                if f1_block is not None
                else None
            )
        else:
            sl = {hybrid_dim: slice(ks, ke)}
            b0 = extract_chunk_strided(f0_block.isel(sl), hybrid_dim, work_dtype)
            b1 = (
                extract_chunk_strided(f1_block.isel(sl), hybrid_dim, work_dtype)
                if f1_block is not None
                else None
            )
        acc.update(ks, ke, b0, b1)
    return acc.finalize(consume=True)


def resolve_auto_chunks_for_vertical(
    obj: Any,
    *,
    hybrid_dim: str | None = None,
    vdim: str | None = None,
    chunks: dict[str, int] | None = None,
    bk0: float = 0.0,
    n_fields: int = 3,
    vertical_streaming_supported: bool = False,
    force_stream: bool = False,
) -> dict[str, int] | None:
    """Choose a memory-bounded leading-dimension chunk plan for vertical operators."""
    eff_dim = hybrid_dim if hybrid_dim is not None else vdim
    if eff_dim is None:
        raise ValueError("either hybrid_dim or vdim must be provided")
    return resolve_leading_slab_chunks(
        obj,
        exclude_dims=(eff_dim,),
        vdim=eff_dim,
        n_fields=n_fields,
        bk0=bk0,
        vertical_streaming_supported=vertical_streaming_supported,
        explicit_chunks=chunks,
        force_stream=force_stream,
    )


def leading_chunk_selections(
    obj: xr.DataArray,
    *,
    hybrid_dim: str | None = None,
    vertical_dim: str | None = None,
    dim_name: str | None = None,
    chunks: dict[str, int] | None = None,
) -> Iterator[dict[str, slice]]:
    """Yield leading-dimension selections without splitting the vertical column."""
    if chunks is None:
        yield {}
        return
    unknown = set(chunks) - set(obj.dims)
    if unknown:
        raise ValueError(
            f"chunks contains dimensions not present in object: {sorted(unknown)}"
        )
    for size in chunks.values():
        if size is None or size == -1:
            continue
        if isinstance(size, bool) or int(size) <= 0:
            raise ValueError("chunk sizes must be positive")
    exclude_dim = (
        hybrid_dim
        if hybrid_dim is not None
        else (vertical_dim if vertical_dim is not None else dim_name)
    )
    chunked = []
    for dim in obj.dims:
        if dim == exclude_dim or dim not in chunks:
            continue
        raw_step = chunks[dim]
        if raw_step is None or raw_step == -1:
            continue
        if _is_unknown_size(obj.sizes[dim]):
            raise FullposDimensionError(
                f"cannot slice leading chunks along dimension {dim!r} with unknown (nan) Dask "
                "chunk size; call .compute_chunk_sizes() on the input first"
            )
        size = int(obj.sizes[dim])
        step = int(raw_step)
        if step >= size:
            continue
        chunked.append(
            (
                dim,
                [
                    slice(start, min(start + step, size))
                    for start in range(0, size, step)
                ],
            )
        )
    if not chunked:
        yield {}
        return
    selections: list[dict[str, slice]] = [{}]
    for dim, slices in chunked:
        selections = [
            dict(sel, **{str(dim): slc}) for sel in selections for slc in slices
        ]
    yield from selections


def slice_aligned(obj: Any, selection: dict[str, slice]) -> Any:
    """Select the matching block from ``obj`` for one leading-dimension chunk."""
    if obj is None or not selection or not is_dataarray(obj):
        return obj
    sub = {d: s for d, s in selection.items() if d in obj.dims}
    return obj.isel(sub) if sub else obj


def view_nd_strided_3d(
    arr: np.ndarray,
    axis: int,
    work_dtype: np.dtype[Any] | type[np.floating[Any]],
) -> tuple[np.ndarray, tuple[int, ...], tuple[int, ...], int]:
    """Zero-copy 3D ``(n_outer, nlev, n_inner)`` C-contiguous view for any vertical axis."""
    ndim = arr.ndim
    if ndim == 0:
        raise ValueError("input array must be at least 1D")
    norm_axis = axis + ndim if axis < 0 else axis
    if norm_axis < 0 or norm_axis >= ndim:
        raise ValueError(f"axis {axis} is out of bounds for array of dimension {ndim}")
    outer_shape = arr.shape[:norm_axis]
    nlev = arr.shape[norm_axis]
    inner_shape = arr.shape[norm_axis + 1 :]
    n_outer = _prod(outer_shape)
    n_inner = _prod(inner_shape)
    target_dtype = np.dtype(work_dtype)
    contig = (
        arr
        if (arr.dtype == target_dtype and arr.flags.c_contiguous)
        else np.ascontiguousarray(arr, dtype=target_dtype)
    )
    return contig.reshape((n_outer, nlev, n_inner)), outer_shape, inner_shape, norm_axis


def view_da_strided_3d(
    obj: xr.DataArray,
    vdim: str,
    dtype: np.dtype[Any] | type[np.floating[Any]],
) -> tuple[np.ndarray, tuple[int, ...], tuple[int, ...]]:
    """Return ``(view_3d, outer_shape, inner_shape)`` for DataArray ``obj`` along ``vdim``."""
    v_axis = obj.dims.index(vdim)
    raw = obj.data if isinstance(obj.data, np.ndarray) else np.asarray(obj.values)
    view_3d, outer_shape, inner_shape, _ = view_nd_strided_3d(raw, v_axis, dtype)
    return view_3d, outer_shape, inner_shape


def detect_vertical_dim(
    obj: xr.DataArray,
    explicit: str | None = None,
    *,
    allow_height_dims: bool = False,
    allow_single_dim: bool = False,
    dim_kwarg_name: str = "vertical_dim",
) -> str:
    """Detect the vertical dimension on ``obj`` from ``explicit``, hybrid attrs, or known names."""
    if explicit is not None:
        if explicit not in obj.dims:
            raise ValueError(
                f"{dim_kwarg_name} {explicit!r} not found in DataArray dimensions {obj.dims}"
            )
        return explicit
    hdim = _find_hybrid_dim(obj)
    if hdim is not None:
        return hdim
    candidates = (
        (*_HYBRID_DIM_CANDIDATES, *_PRESSURE_DIM_CANDIDATES, *_HEIGHT_DIM_CANDIDATES)
        if allow_height_dims
        else _PRESSURE_DIM_CANDIDATES
    )
    for candidate in candidates:
        if candidate in obj.dims:
            return candidate
    if allow_single_dim and getattr(obj, "ndim", 0) == 1:
        return str(obj.dims[0])
    raise ValueError(
        f"could not infer vertical dimension from {obj.dims}; pass {dim_kwarg_name}=... explicitly"
    )


def native_float_dtype(obj: Any) -> np.dtype[Any]:
    """Preserve float32 for zero-copy FFI column widening; promote other dtypes to float64."""
    return (
        np.dtype(np.float32)
        if getattr(obj, "dtype", None) == np.float32
        else np.dtype(np.float64)
    )


def flatten_hybrid_columns(
    obj: xr.DataArray,
    hybrid_dim: str,
    *,
    dtype: np.dtype[Any] | type[np.floating[Any]] = np.float64,
) -> np.ndarray:
    """Pack hybrid columns into the 2-D C-contiguous layout expected by native FULLPOS."""
    h_axis = obj.dims.index(hybrid_dim)
    raw = obj.data if isinstance(obj.data, np.ndarray) else np.asarray(obj.values)
    return pack_vertical_2d(raw, h_axis, dtype, "col_lev")


def flatten_surface_columns(ps: xr.DataArray) -> np.ndarray:
    """Pack a surface field into the 1-D C-contiguous float64 layout expected by native FULLPOS."""
    raw = ps.data if isinstance(ps.data, np.ndarray) else np.asarray(ps.values)
    if raw.dtype == np.float64 and raw.flags.c_contiguous:
        return raw.reshape(-1)
    return np.ascontiguousarray(raw, dtype=np.float64).reshape(-1)


def unflatten_output_columns(
    native: np.ndarray,
    source_block: xr.DataArray,
    hybrid_dim: str,
    nlevels: int,
) -> np.ndarray:
    """Restore native output columns to the original xarray dimension order without xarray round-trips."""
    h_axis = source_block.dims.index(hybrid_dim)
    shape_other = tuple(s for i, s in enumerate(source_block.shape) if i != h_axis)
    arr = native if isinstance(native, np.ndarray) else np.asarray(native)
    if arr.ndim != 2 or arr.shape[1] != nlevels:
        arr = arr.reshape((math.prod(shape_other), nlevels))
    return unpack_vertical_2d(arr, shape_other, h_axis, "col_lev")


def output_selection(
    selection: dict[str, slice],
    obj: xr.DataArray,
    *,
    hybrid_dim: str,
    nlevels: int,
) -> tuple[slice, ...]:
    """Build the output indexer for one leading-dimension selection."""
    return tuple(
        slice(0, nlevels) if dim == hybrid_dim else selection.get(str(dim), slice(None))
        for dim in obj.dims
    )


def validate_same_coords(
    a: xr.DataArray, b: xr.DataArray, *, label: str = "u and v"
) -> None:
    """Require paired arrays to share identical 1-D coordinate values."""
    a_coords = a.coords
    b_coords = b.coords
    for dim in a.dims:
        if dim in a_coords and dim in b_coords and a_coords[dim].ndim == 1:
            av = a_coords[dim].values
            bv = b_coords[dim].values
            if av is bv and np.issubdtype(av.dtype, np.integer):
                continue
            if not np.array_equal(av, bv):
                raise ValueError(f"{label} coordinate {dim!r} must match")


def validate_matching_field(
    field: Any,
    reference: xr.DataArray,
    *,
    name: str,
    ref_label: str,
    validate_hybrid: bool = False,
    chunks: Any = None,
) -> None:
    """Validate that ``field`` is a DataArray matching ``reference`` dims, shape, and coords."""
    if not is_dataarray(field):
        raise TypeError(f"{name} must be an xarray.DataArray")
    if validate_hybrid:
        validate_hybrid_data_array(field, chunks=chunks, variable_name=name)
    if field.dims != reference.dims or not _shapes_equal(field.shape, reference.shape):
        raise ValueError(f"{name} must match {ref_label} dimensions and shape")
    validate_same_coords(reference, field, label=f"{ref_label} and {name}")


def is_temperature_name(name: str, obj: xr.DataArray) -> bool:
    """Detect temperature-like variables so native PPT can be selected."""
    short = str(name or obj.attrs.get("GRIB_shortName", "") or obj.name or "").lower()
    return short in {"t", "temperature"}


class TargetPressureCache:
    """Bounded per-Dataset cache mapping chunk selection slices and lazy grids to target pressures."""

    __slots__ = ("_entries", "_lazy_entries", "_max_bytes", "_nbytes", "_share_lazy_tp")

    def __init__(
        self,
        max_bytes: int | Callable[[], int] | None = None,
        *,
        share_lazy_tp: bool = False,
    ) -> None:
        self._entries: dict[
            tuple[tuple[str, int | None, int | None, int | None], ...], np.ndarray
        ] = {}
        self._lazy_entries: dict[Any, Any] = {}
        self._max_bytes: int | Callable[[], int] | None = max_bytes
        self._nbytes: int = 0
        self._share_lazy_tp: bool = bool(share_lazy_tp)

    @property
    def share_lazy_tp(self) -> bool:
        """Whether lazy Dask dispatchers should share one target-pressure graph."""
        return self._share_lazy_tp

    def set_lazy_sharing(self, enabled: bool) -> None:
        """Enable or disable shared lazy Dask target-pressure caching on this cache."""
        self._share_lazy_tp = bool(enabled)

    def get_or_build_lazy(
        self,
        key: Any,
        build_fn: Callable[[], Any],
    ) -> Any:
        """Return cached lazy Dask target-pressure array for ``key``, or build and cache it."""
        cached = self._lazy_entries.get(key)
        if cached is not None:
            return cached
        arr = build_fn()
        self._lazy_entries[key] = arr
        return arr

    def get_or_compute(
        self,
        selection: dict[str, slice],
        compute_fn: Callable[[], np.ndarray],
    ) -> np.ndarray:
        """Return cached target pressures for ``selection`` slices, or compute and admit within cap."""
        key = (
            tuple((k, v.start, v.stop, v.step) for k, v in selection.items())
            if selection
            else ()
        )
        cached = self._entries.get(key)
        if cached is not None:
            return cached
        arr = compute_fn()
        cap = (
            int(self._max_bytes())
            if callable(self._max_bytes)
            else (
                _TP_CACHE_MAX_BYTES if self._max_bytes is None else int(self._max_bytes)
            )
        )
        per_worker_budget = _resolve_per_worker_budget_bytes(
            get_active_resource_budget()
        )
        max_bytes = (
            min(cap, max(0, per_worker_budget // 4))
            if per_worker_budget is not None
            else cap
        )
        if self._nbytes + arr.nbytes <= max_bytes:
            self._entries[key] = arr
            self._nbytes += arr.nbytes
        return arr


def validate_hybrid_data_array(
    obj: xr.DataArray,
    *,
    chunks: Any = None,
    variable_name: str | None = None,
) -> str:
    """Check that ``obj`` exposes a supported hybrid dimension and valid ``chunks``."""
    hybrid_dim = _find_hybrid_dim(obj)
    if chunks is not None:
        if isinstance(chunks, bool):
            raise ValueError("chunks must be a mapping or positive integer, not bool")
        if isinstance(chunks, int):
            if int(chunks) <= 0:
                raise ValueError("chunk sizes must be positive")
        elif isinstance(chunks, Mapping):
            unknown = set(chunks) - set(obj.dims)
            if unknown:
                raise ValueError(
                    f"chunks contains dimensions not present in object: {sorted(unknown)}"
                )
            for size in chunks.values():
                if size is None or size == -1:
                    continue
                if isinstance(size, bool) or int(size) <= 0:
                    raise ValueError("chunk sizes must be positive")
        else:
            raise TypeError(
                f"chunks must be a mapping, int, or None; got {type(chunks).__name__!r}"
            )
    if hybrid_dim is None:
        label = "data array" if variable_name is None else f"variable {variable_name!r}"
        raise ValueError(
            f"{label} does not have a supported hybrid/model-level dimension"
        )
    return hybrid_dim


def align_surface_pressure(
    reference: xr.DataArray,
    surface_pressure: xr.DataArray,
) -> xr.DataArray:
    """Align surface pressure to the horizontal grid used by the target field."""
    hybrid_dim = _find_hybrid_dim(reference)
    target_dims = tuple(str(dim) for dim in reference.dims if dim != hybrid_dim)
    required_dims = ("time",) if "time" in reference.dims else ()
    return align_labeled_dataarray(
        reference,
        surface_pressure,
        target_dims=target_dims,
        name="surface_pressure",
        allow_broadcast=False,
        required_dims=required_dims,
    )


def resolve_surface_pressure(
    reference: xr.DataArray,
    *,
    surface_pressure: Any,
    dataset: Any = None,
    vertical_dim: str | None = None,
) -> xr.DataArray:
    """Resolve and align the surface-pressure field required by native interpolation."""
    ps = surface_pressure
    if ps is None and dataset is not None and is_dataset(dataset):
        ps = _find_surface_pressure_in_dataset(dataset, vertical_dim=vertical_dim)
    if ps is None:
        raise ValueError(
            "surface_pressure is required for pressure interpolation; pass sp/lnsp as an xarray.DataArray"
        )
    ps = _normalize_surface_pressure(ps)
    return align_surface_pressure(reference, ps)


def validate_hybrid_target_request(
    values: Any,
    *,
    target_label: str,
    variables: Sequence[str] | None = None,
    chunks: dict[str, int] | int | None = None,
    surface_pressure: Any = None,
    allow_derived: bool = True,
    allow_surface_z_override: bool = False,
    check_surface_pressure_type: bool = False,
) -> tuple[xr.DataArray, tuple[str, ...] | None]:
    """Validate xarray inputs before hybrid vertical-target interpolation."""
    if is_dataset(values):
        if allow_derived:
            from .diagnostics import _split_dataset_variables

            reference, selected, _derived = _split_dataset_variables(
                values,
                variables=variables,
                chunks=chunks,  # type: ignore[arg-type]
                allow_surface_z_override=allow_surface_z_override,
            )
        else:
            if variables is None:
                aux_names = _hybrid_aux_var_names(values)
                sel_list = [
                    str(k)
                    for k, da in values.data_vars.items()
                    if str(k) not in aux_names and _find_hybrid_dim(da) is not None
                ]
                if not sel_list:
                    sel_list = [
                        str(k) for k in values.data_vars if str(k) not in aux_names
                    ]
            else:
                sel_list = [str(v) for v in variables]
            missing = [name for name in sel_list if name not in values.data_vars]
            if missing:
                raise KeyError(f"variables not found in dataset: {missing}")
            for name in sel_list:
                validate_hybrid_data_array(
                    values[name], chunks=chunks, variable_name=name
                )
            reference = values[sel_list[0]]
            selected = tuple(sel_list)
    elif is_dataarray(values):
        validate_hybrid_data_array(values, chunks=chunks)
        reference = values
        selected = None
    else:
        raise TypeError(
            f"{target_label} interpolation currently requires xarray DataArray or Dataset input"
        )

    if (
        check_surface_pressure_type
        and surface_pressure is not None
        and is_xarray(values)
        and not is_dataarray(surface_pressure)
    ):
        raise TypeError(
            "surface_pressure must be an xarray.DataArray when values is xarray"
        )
    return reference, selected


def resolve_hybrid_target_geometry(
    values: Any,
    reference: xr.DataArray,
    *,
    hybrid_coefficients: Any = None,
    surface_pressure: Any = None,
    coeff_label: str = "hybrid coefficients",
) -> tuple[str, np.ndarray, np.ndarray, xr.DataArray]:
    """Resolve ``(hybrid_dim, ak, bk, surface_pressure)`` for a validated hybrid target request."""
    hybrid_dim = _find_hybrid_dim(reference)
    if hybrid_dim is None:
        raise ValueError(
            "data array does not have a supported hybrid/model-level dimension"
        )
    expected_half_levels = int(reference.sizes[hybrid_dim]) + 1
    ds_ctx = values if is_dataset(values) else None
    resolved = _resolve_hybrid_coeffs_from_context(
        reference,
        hybrid_coefficients=hybrid_coefficients,
        dataset=ds_ctx,
        expected_half_levels=expected_half_levels,
    )
    if resolved is None:
        raise ValueError(
            "hybrid coefficients are required; pass hybrid_coefficients=... or use a GRIB-backed / CF hybrid Dataset"
        )
    ak, bk = _select_hybrid_coefficients_for_levels(
        reference,
        hybrid_dim=hybrid_dim,
        ak=resolved[0],
        bk=resolved[1],
        expected_half_levels=expected_half_levels,
    )
    if ak.size != expected_half_levels or bk.size != expected_half_levels:
        raise ValueError(
            f"{coeff_label} do not match the input hybrid dimension: "
            f"expected {expected_half_levels} half levels, got {ak.size} A and {bk.size} B values"
        )
    ps = resolve_surface_pressure(
        reference,
        surface_pressure=surface_pressure,
        dataset=ds_ctx,
        vertical_dim=hybrid_dim,
    )
    return hybrid_dim, ak, bk, ps


def resolve_vertical_dataset_selection(
    values: Any,
    *,
    vertical_dim: str | None = None,
    variables: Sequence[str] | None = None,
    exclude_aux: bool = True,
    match_any_vertical_candidate: bool = False,
) -> tuple[bool, xr.DataArray, tuple[str, ...], str]:
    """Resolve ``(is_dataset, reference, selected_vars, vertical_dim)`` for column operators."""
    is_ds = is_dataset(values)
    if is_ds:
        if variables is None:
            aux_names = _hybrid_aux_var_names(values) if exclude_aux else frozenset()
            if vertical_dim is not None:
                selected = tuple(
                    str(n)
                    for n, da in values.data_vars.items()
                    if str(n) not in aux_names and vertical_dim in da.dims
                )
            elif match_any_vertical_candidate:
                v_cands = (*_HYBRID_DIM_CANDIDATES, *_PRESSURE_DIM_CANDIDATES)
                selected = tuple(
                    str(n)
                    for n, da in values.data_vars.items()
                    if str(n) not in aux_names and any(c in da.dims for c in v_cands)
                )
            else:
                selected = tuple(
                    str(n)
                    for n, da in values.data_vars.items()
                    if str(n) not in aux_names
                    and (
                        _find_hybrid_dim(da) is not None
                        or any(c in da.dims for c in _PRESSURE_DIM_CANDIDATES)
                    )
                )
            if not selected:
                raise ValueError(
                    "Dataset contains no variables with a recognized vertical dimension; "
                    "pass variables=... and/or vertical_dim=..."
                )
        else:
            selected = tuple(str(v) for v in variables)
            missing = [v for v in selected if v not in values.data_vars]
            if missing:
                raise KeyError(f"variables not found in dataset: {missing}")
            if not selected:
                raise ValueError("variables must contain at least one variable name")
        reference = values[selected[0]]
    else:
        selected = ()
        assert is_dataarray(values)
        reference = values

    vdim = detect_vertical_dim(reference, vertical_dim)
    if is_ds:
        for name in selected:
            da = values[name]
            if vdim not in da.dims:
                raise ValueError(
                    f"dataset variable {name!r} does not contain vertical dimension {vdim!r}"
                )
            if not _dim_sizes_equal(da.sizes[vdim], reference.sizes[vdim]):
                raise ValueError(
                    f"dataset variable {name!r} has {vdim}={da.sizes[vdim]}, expected {reference.sizes[vdim]}"
                )
    return is_ds, reference, selected, vdim


def _validate_empty_hybrid_dispatch_block(
    ak: np.ndarray,
    bk: np.ndarray,
    ps_flat: np.ndarray,
    *,
    nlev: int,
    nout: int,
    lazy_spec: TargetPressureSpec | None = None,
) -> None:
    if nlev < 2:
        raise ValueError(f"vertical PP interpolation requires nlev >= 2, got {nlev}")
    if nout < 1:
        raise ValueError(f"vertical PP interpolation requires nout >= 1, got {nout}")
    validate_hybrid_ab_tolerant(ak, bk, ps_flat)
    if lazy_spec is not None and lazy_spec.kind in {
        "model_level_hybrid",
        "model_level_column",
    }:
        assert lazy_spec.target_ak is not None and lazy_spec.target_bk is not None
        validate_hybrid_ab_tolerant(lazy_spec.target_ak, lazy_spec.target_bk, ps_flat)


def _resolve_shared_lazy_target_pressures(
    reference_obj: xr.DataArray,
    *,
    v_axis: int,
    surface_pressure: xr.DataArray,
    ak: np.ndarray,
    bk: np.ndarray,
    nout: int,
    spec: TargetPressureSpec,
    aux_items: Sequence[tuple[Any, bool]],
    tp_cache: TargetPressureCache | None,
    lazy_target_pressures: Any = None,
) -> Any | None:
    """Resolve or build a shared lazy Dask target-pressure array when caching is active."""
    if lazy_target_pressures is not None:
        return lazy_target_pressures
    if (
        tp_cache is None
        or not tp_cache.share_lazy_tp
        or spec.kind not in SHAREABLE_LAZY_TP_KINDS
    ):
        return None
    non_v_chunks = infer_lazy_non_v_chunks(
        reference_obj,
        v_axis,
        ((surface_pressure, False), *aux_items),
    )
    if non_v_chunks is None:
        return None
    ak_arr = np.ascontiguousarray(ak)
    bk_arr = np.ascontiguousarray(bk)
    key = (
        int(v_axis),
        tuple(str(d) for d in reference_obj.dims),
        non_v_chunks,
        int(nout),
        lazy_target_pressure_spec_key(spec),
        (ak_arr.shape, str(ak_arr.dtype), ak_arr.tobytes()),
        (bk_arr.shape, str(bk_arr.dtype), bk_arr.tobytes()),
        id(surface_pressure),
        tuple((id(item), bool(has_v)) for item, has_v in aux_items),
    )
    return tp_cache.get_or_build_lazy(
        key,
        lambda: map_lazy_target_pressures(
            reference_obj=reference_obj,
            v_axis=v_axis,
            surface_pressure=surface_pressure,
            ak=ak,
            bk=bk,
            nout=nout,
            spec=spec,
            aux_items=aux_items,
        ),
    )


def dispatch_scalar_interp(
    obj: xr.DataArray,
    *,
    hybrid_dim: str,
    ak: np.ndarray,
    bk: np.ndarray,
    surface_pressure: xr.DataArray,
    nout: int,
    mode: str,
    monolithic_fn: Callable[
        [xr.DataArray, xr.DataArray, dict[str, slice], np.ndarray, np.dtype[Any]],
        np.ndarray,
    ],
    target_pressures_fn: Callable[
        [dict[str, slice], xr.DataArray, np.ndarray], np.ndarray
    ],
    chunks: Any,
    auto_stream: bool | None = None,
    constants: Any = None,
    extra_arrays: Sequence[Any] = (),
    bk0: float | None = None,
    operator_name: str = "vertical_interp",
    leading_chunk_selections_fn: Callable[..., Iterable[dict[str, slice]]]
    | None = None,
    lazy_spec: TargetPressureSpec | None = None,
    lazy_aux: Sequence[tuple[Any, bool]] = (),
    lazy_kernel_name: str | None = None,
    lazy_constants: Any = None,
    tp_cache: TargetPressureCache | None = None,
    lazy_target_pressures: Any = None,
) -> Any:
    """Shared scalar vertical-interpolation dispatcher (monolithic, streaming, or lazy Dask)."""
    work_dtype = (
        np.dtype(np.float32) if obj.dtype == np.float32 else np.dtype(np.float64)
    )
    if lazy_spec is not None and has_lazy_input(
        obj, surface_pressure, *(item for item, _ in lazy_aux)
    ):
        v_axis = obj.dims.index(hybrid_dim)
        shared_tp = _resolve_shared_lazy_target_pressures(
            obj,
            v_axis=v_axis,
            surface_pressure=surface_pressure,
            ak=ak,
            bk=bk,
            nout=nout,
            spec=lazy_spec,
            aux_items=lazy_aux,
            tp_cache=tp_cache,
            lazy_target_pressures=lazy_target_pressures,
        )
        k_name = lazy_kernel_name or (
            "column_pressure_ppt" if mode == "ppt" else "column_pressure_ppq"
        )
        return map_lazy_scalar_interp(
            obj,
            v_axis=v_axis,
            surface_pressure=surface_pressure,
            ak=ak,
            bk=bk,
            nout=nout,
            work_dtype=work_dtype,
            kernel_name=k_name,
            spec=lazy_spec,
            aux_items=lazy_aux,
            constants=lazy_constants,
            target_pressures=shared_tp,
        )
    plan = resolve_interp_streaming_plan(
        obj,
        vdim=hybrid_dim,
        chunks=chunks,
        auto_stream=auto_stream,
        n_fields=1,
        n_output_fields=1,
        nout=nout,
        extra_arrays=extra_arrays,
        operator_name=operator_name,
        bk0=bk0,
    )
    out_shape = tuple(nout if dim == hybrid_dim else obj.sizes[dim] for dim in obj.dims)
    sel_fn = (
        leading_chunk_selections
        if leading_chunk_selections_fn is None
        else leading_chunk_selections_fn
    )
    selections = list(sel_fn(obj, hybrid_dim=hybrid_dim, chunks=plan.lead_chunks))
    single_chunk = len(selections) == 1
    out_values = None if single_chunk else np.empty(out_shape, dtype=work_dtype)

    for selection in selections:
        block = obj.isel(selection) if selection else obj
        ps_block = slice_aligned(surface_pressure, selection)
        ps_flat = flatten_surface_columns(ps_block)
        if block.size == 0:
            _validate_empty_hybrid_dispatch_block(
                ak,
                bk,
                ps_flat,
                nlev=int(block.sizes[hybrid_dim]),
                nout=int(nout),
                lazy_spec=lazy_spec,
            )
            unflat = np.empty(
                tuple(
                    nout if dim == hybrid_dim else block.sizes[dim]
                    for dim in block.dims
                ),
                dtype=work_dtype,
            )
        else:
            if plan.should_stream:
                tgt_p = target_pressures_fn(selection, ps_block, ps_flat)
                native = _stream_interp_block(
                    mode=mode,
                    ak=ak,
                    bk=bk,
                    ps_flat=ps_flat,
                    target_pressures=tgt_p,
                    f0_block=block,
                    f1_block=None,
                    hybrid_dim=hybrid_dim,
                    work_dtype=work_dtype,
                    plan=plan,
                    constants=constants,
                )
            else:
                native = monolithic_fn(block, ps_block, selection, ps_flat, work_dtype)
            unflat = unflatten_output_columns(native, block, hybrid_dim, nout)
        if single_chunk:
            out_values = unflat
        else:
            assert out_values is not None
            target = output_selection(
                selection, obj, hybrid_dim=hybrid_dim, nlevels=nout
            )
            stitch_target_into(out_values, unflat, target)

    assert out_values is not None
    return out_values


def dispatch_wind_pair_interp(
    u: xr.DataArray,
    v: xr.DataArray,
    *,
    hybrid_dim: str,
    ak: np.ndarray,
    bk: np.ndarray,
    surface_pressure: xr.DataArray,
    nout: int,
    monolithic_fn: Callable[
        [
            xr.DataArray,
            xr.DataArray,
            xr.DataArray,
            dict[str, slice],
            np.ndarray,
            np.dtype[Any],
        ],
        tuple[np.ndarray, np.ndarray],
    ],
    target_pressures_fn: Callable[
        [dict[str, slice], xr.DataArray, np.ndarray], np.ndarray
    ],
    chunks: Any,
    auto_stream: bool | None = None,
    extra_arrays: Sequence[Any] = (),
    bk0: float | None = None,
    operator_name: str = "vertical_interp_ppuv",
    leading_chunk_selections_fn: Callable[..., Iterable[dict[str, slice]]]
    | None = None,
    lazy_spec: TargetPressureSpec | None = None,
    lazy_aux: Sequence[tuple[Any, bool]] = (),
    lazy_kernel_name: str | None = None,
    tp_cache: TargetPressureCache | None = None,
    lazy_target_pressures: Any = None,
) -> tuple[Any, Any]:
    """Shared wind-pair ``PPUV`` dispatcher (monolithic, streaming, or lazy Dask)."""
    work_dtype = (
        np.dtype(np.float32)
        if (u.dtype == np.float32 and v.dtype == np.float32)
        else np.dtype(np.float64)
    )
    if lazy_spec is not None and has_lazy_input(
        u, v, surface_pressure, *(item for item, _ in lazy_aux)
    ):
        v_axis = u.dims.index(hybrid_dim)
        shared_tp = _resolve_shared_lazy_target_pressures(
            u,
            v_axis=v_axis,
            surface_pressure=surface_pressure,
            ak=ak,
            bk=bk,
            nout=nout,
            spec=lazy_spec,
            aux_items=lazy_aux,
            tp_cache=tp_cache,
            lazy_target_pressures=lazy_target_pressures,
        )
        return map_lazy_wind_pair_interp(
            u,
            v,
            v_axis=v_axis,
            surface_pressure=surface_pressure,
            ak=ak,
            bk=bk,
            nout=nout,
            work_dtype=work_dtype,
            kernel_name=lazy_kernel_name or "column_pressure_ppuv",
            spec=lazy_spec,
            aux_items=lazy_aux,
            target_pressures=shared_tp,
        )
    plan = resolve_interp_streaming_plan(
        u,
        vdim=hybrid_dim,
        chunks=chunks,
        auto_stream=auto_stream,
        n_fields=2,
        n_output_fields=2,
        nout=nout,
        extra_arrays=(v, *extra_arrays),
        operator_name=operator_name,
        bk0=bk0,
    )
    out_shape = tuple(nout if dim == hybrid_dim else u.sizes[dim] for dim in u.dims)
    sel_fn = (
        leading_chunk_selections
        if leading_chunk_selections_fn is None
        else leading_chunk_selections_fn
    )
    selections = list(sel_fn(u, hybrid_dim=hybrid_dim, chunks=plan.lead_chunks))
    single_chunk = len(selections) == 1
    u_values = None if single_chunk else np.empty(out_shape, dtype=work_dtype)
    v_values = None if single_chunk else np.empty(out_shape, dtype=work_dtype)

    for selection in selections:
        u_block = u.isel(selection) if selection else u
        v_block = v.isel(selection) if selection else v
        ps_block = slice_aligned(surface_pressure, selection)
        ps_flat = flatten_surface_columns(ps_block)
        if u_block.size == 0:
            _validate_empty_hybrid_dispatch_block(
                ak,
                bk,
                ps_flat,
                nlev=int(u_block.sizes[hybrid_dim]),
                nout=int(nout),
                lazy_spec=lazy_spec,
            )
            block_out_shape = tuple(
                nout if dim == hybrid_dim else u_block.sizes[dim]
                for dim in u_block.dims
            )
            u_unflat = np.empty(block_out_shape, dtype=work_dtype)
            v_unflat = np.empty(block_out_shape, dtype=work_dtype)
        else:
            if plan.should_stream:
                tgt_p = target_pressures_fn(selection, ps_block, ps_flat)
                u_native, v_native = _stream_interp_block(
                    mode="ppuv",
                    ak=ak,
                    bk=bk,
                    ps_flat=ps_flat,
                    target_pressures=tgt_p,
                    f0_block=u_block,
                    f1_block=v_block,
                    hybrid_dim=hybrid_dim,
                    work_dtype=work_dtype,
                    plan=plan,
                )
            else:
                u_native, v_native = monolithic_fn(
                    u_block, v_block, ps_block, selection, ps_flat, work_dtype
                )
            u_unflat = unflatten_output_columns(u_native, u_block, hybrid_dim, nout)
            v_unflat = unflatten_output_columns(v_native, v_block, hybrid_dim, nout)
        if single_chunk:
            u_values = u_unflat
            v_values = v_unflat
        else:
            assert u_values is not None and v_values is not None
            target = output_selection(selection, u, hybrid_dim=hybrid_dim, nlevels=nout)
            stitch_target_into(u_values, u_unflat, target)
            stitch_target_into(v_values, v_unflat, target)

    assert u_values is not None and v_values is not None
    return u_values, v_values


def dispatch_geopotential_interp(
    temperature: xr.DataArray,
    *,
    specific_humidity: xr.DataArray | None,
    surface_pressure: xr.DataArray,
    orography_geopotential: xr.DataArray,
    ak: np.ndarray,
    bk: np.ndarray,
    hybrid_dim: str,
    nout: int,
    height: bool,
    out_dtype: np.dtype[Any],
    monolithic_fn: Callable[
        [
            xr.DataArray,
            xr.DataArray | None,
            xr.DataArray,
            xr.DataArray,
            dict[str, slice],
        ],
        np.ndarray,
    ],
    target_pressures_fn: Callable[
        [
            dict[str, slice],
            xr.DataArray,
            xr.DataArray,
            xr.DataArray | None,
            xr.DataArray,
        ],
        np.ndarray,
    ],
    chunks: Any,
    auto_stream: bool | None = None,
    constants: Any = None,
    operator_name: str = "diagnose_geopotential",
    leading_chunk_selections_fn: Callable[..., Iterable[dict[str, slice]]]
    | None = None,
    extrap_config: dict[str, Any] | None = None,
    lazy_spec: TargetPressureSpec | None = None,
    lazy_aux: Sequence[tuple[Any, bool]] = (),
    lazy_kernel_name: str = "column_pressure_ppgeop",
    tp_cache: TargetPressureCache | None = None,
    lazy_target_pressures: Any = None,
) -> Any:
    """Shared ``PPGEOP`` dispatcher (monolithic, streaming, or lazy Dask)."""
    if lazy_spec is not None and has_lazy_input(
        temperature,
        specific_humidity,
        surface_pressure,
        orography_geopotential,
        *(item for item, _ in lazy_aux),
    ):
        v_axis = temperature.dims.index(hybrid_dim)
        shared_tp = _resolve_shared_lazy_target_pressures(
            temperature,
            v_axis=v_axis,
            surface_pressure=surface_pressure,
            ak=ak,
            bk=bk,
            nout=nout,
            spec=lazy_spec,
            aux_items=lazy_aux,
            tp_cache=tp_cache,
            lazy_target_pressures=lazy_target_pressures,
        )
        return map_lazy_geopotential_interp(
            temperature,
            specific_humidity=specific_humidity,
            surface_pressure=surface_pressure,
            orography_geopotential=orography_geopotential,
            v_axis=v_axis,
            ak=ak,
            bk=bk,
            nout=nout,
            height=height,
            out_dtype=out_dtype,
            kernel_name=lazy_kernel_name,
            spec=lazy_spec,
            aux_items=lazy_aux,
            constants=constants,
            extrap_config=extrap_config,
            target_pressures=shared_tp,
        )
    from .constants import gravity_for_constants

    has_q = specific_humidity is not None
    plan = resolve_interp_streaming_plan(
        temperature,
        vdim=hybrid_dim,
        chunks=chunks,
        auto_stream=auto_stream,
        n_fields=2 if has_q else 1,
        n_output_fields=1,
        nout=nout,
        extra_arrays=(specific_humidity,) if has_q else (),
        operator_name=operator_name,
        has_hydro=True,
        allow_vertical_stream=True,
    )
    out_shape = tuple(
        nout if dim == hybrid_dim else temperature.sizes[dim]
        for dim in temperature.dims
    )
    sel_fn = (
        leading_chunk_selections
        if leading_chunk_selections_fn is None
        else leading_chunk_selections_fn
    )
    selections = list(
        sel_fn(temperature, hybrid_dim=hybrid_dim, chunks=plan.lead_chunks)
    )
    single_chunk = len(selections) == 1
    out_values = None if single_chunk else np.empty(out_shape, dtype=out_dtype)
    g_val = gravity_for_constants(constants)

    for selection in selections:
        t_block = temperature.isel(selection) if selection else temperature
        q_block = (
            specific_humidity.isel(selection)
            if (specific_humidity is not None and selection)
            else specific_humidity
        )
        ps_block = slice_aligned(surface_pressure, selection)
        orog_block = slice_aligned(orography_geopotential, selection)
        if t_block.size == 0:
            _validate_empty_hybrid_dispatch_block(
                ak,
                bk,
                flatten_surface_columns(ps_block),
                nlev=int(t_block.sizes[hybrid_dim]),
                nout=int(nout),
                lazy_spec=lazy_spec,
            )
            unflat = np.empty(
                tuple(
                    nout if dim == hybrid_dim else t_block.sizes[dim]
                    for dim in t_block.dims
                ),
                dtype=out_dtype,
            )
        else:
            if plan.should_stream:
                tgt_p = target_pressures_fn(
                    selection, t_block, ps_block, q_block, orog_block
                )
                ps_flat = flatten_surface_columns(ps_block)
                native = _stream_interp_block(
                    mode="ppgeop",
                    ak=ak,
                    bk=bk,
                    ps_flat=ps_flat,
                    target_pressures=tgt_p,
                    f0_block=t_block,
                    f1_block=q_block,
                    hybrid_dim=hybrid_dim,
                    work_dtype=out_dtype,
                    plan=plan,
                    orog_flat=flatten_surface_columns(orog_block),
                    constants=constants,
                    extrap_config=extrap_config,
                )
                if height:
                    native = (np.asarray(native, dtype=np.float64) / g_val).astype(
                        out_dtype, copy=False
                    )
            else:
                native = monolithic_fn(
                    t_block, q_block, ps_block, orog_block, selection
                )
            unflat = unflatten_output_columns(native, t_block, hybrid_dim, nout)
        if single_chunk:
            out_values = unflat
        else:
            assert out_values is not None
            target = output_selection(
                selection, temperature, hybrid_dim=hybrid_dim, nlevels=nout
            )
            stitch_target_into(out_values, unflat, target)

    assert out_values is not None
    return out_values


def wrap_vertical_target_output(
    template: xr.DataArray,
    values: np.ndarray,
    dims: tuple[str, ...],
    target_dim: str,
    target_levels: Any,
    *,
    vertical_target: str | None = None,
    extra_attrs: Mapping[str, Any] | None = None,
    history_line: str | None = None,
    constants: Any = None,
    keep_attrs: bool = True,
) -> xr.DataArray:
    """Attach coordinates, FULLPOS metadata, and optional history after vertical interpolation."""
    coords = build_vertical_coords(template, dims, target_dim, target_levels)
    attrs = dict(template.attrs) if keep_attrs else {}
    attrs["vertical_target"] = (
        vertical_target if vertical_target is not None else target_dim
    )
    attrs["vertical_backend"] = "FULLPOS"
    if extra_attrs:
        attrs.update(extra_attrs)
    if keep_attrs and history_line:
        attrs = append_history(
            attrs,
            format_history_with_constants(history_line, constants),
        )
    xr_mod = import_xarray()
    return xr_mod.DataArray(
        values, dims=dims, coords=coords, attrs=attrs, name=template.name
    )


def apply_column_pressure_scalar(
    obj: xr.DataArray,
    *,
    hybrid_dim: str,
    ak: np.ndarray,
    bk: np.ndarray,
    surface_pressure: xr.DataArray,
    target_dim: str,
    levels: Any,
    target_pressures_fn: Callable[
        [dict[str, slice], xr.DataArray, np.ndarray], np.ndarray
    ],
    get_native: Callable[[], Any],
    chunks: Any = None,
    variable_name: str = "",
    keep_attrs: bool = True,
    tp_cache: TargetPressureCache | None = None,
    constants: Any = None,
    history_constants: Any = None,
    auto_stream: bool | None = None,
    is_temp: bool | None = None,
    extra_arrays: Sequence[Any] = (),
    bk0: float | None = None,
    operator_prefix: str | None = None,
    extra_attrs: Mapping[str, Any] | None = None,
    history_line: str | None = None,
    vertical_target: str | None = None,
    kernel: Any = None,
    ppt_kernel_name: str = "column_pressure_ppt",
    ppq_kernel_name: str = "column_pressure_ppq",
    monolithic_fn: Callable[
        [xr.DataArray, xr.DataArray, dict[str, slice], np.ndarray, np.dtype[Any]],
        np.ndarray,
    ]
    | None = None,
    leading_chunk_selections_fn: Callable[..., Iterable[dict[str, slice]]]
    | None = None,
    lazy_spec: TargetPressureSpec | None = None,
    lazy_aux: Sequence[tuple[Any, bool]] = (),
    lazy_kernel_name: str | None = None,
) -> xr.DataArray:
    """Shared driver for scalar vertical interpolation via native column-pressure or hybrid kernels."""
    eff_history_constants = (
        history_constants if history_constants is not None else constants
    )
    eff_temp = (
        is_temperature_name(variable_name, obj) if is_temp is None else bool(is_temp)
    )
    if eff_temp:
        obj, _ = convert_to_si(
            obj,
            "temperature",
            name=variable_name or str(obj.name or "temperature"),
        )
    mode = "ppt" if eff_temp else "ppq"
    nout = int(np.asarray(levels).size)
    out_dims = tuple(target_dim if dim == hybrid_dim else str(dim) for dim in obj.dims)

    def _get_tp(
        sel: dict[str, slice], ps_b: xr.DataArray, ps_f: np.ndarray
    ) -> np.ndarray:
        if tp_cache is not None:

            def _compute_tp() -> np.ndarray:
                return target_pressures_fn(sel, ps_b, ps_f)

            return tp_cache.get_or_compute(sel, _compute_tp)
        return target_pressures_fn(sel, ps_b, ps_f)

    mono_fn: Callable[
        [xr.DataArray, xr.DataArray, dict[str, slice], np.ndarray, np.dtype[Any]],
        np.ndarray,
    ]
    if monolithic_fn is None:
        native_mod = get_native()
        resolved_kernel = (
            kernel
            if kernel is not None
            else getattr(native_mod, ppt_kernel_name if eff_temp else ppq_kernel_name)
        )
        native_constants = constants if eff_temp else None

        def _default_mono(
            block: xr.DataArray,
            ps_b: xr.DataArray,
            sel: dict[str, slice],
            ps_f: np.ndarray,
            dt: np.dtype[Any],
        ) -> np.ndarray:
            tp = _get_tp(sel, ps_b, ps_f)
            flat = flatten_hybrid_columns(block, hybrid_dim, dtype=dt)
            if native_constants is not None:
                return resolved_kernel(
                    flat, ak, bk, ps_f, tp, constants=native_constants
                )
            return resolved_kernel(flat, ak, bk, ps_f, tp)

        mono_fn = _default_mono
    else:
        mono_fn = monolithic_fn

    out_values = dispatch_scalar_interp(
        obj,
        hybrid_dim=hybrid_dim,
        ak=ak,
        bk=bk,
        surface_pressure=surface_pressure,
        nout=nout,
        mode=mode,
        monolithic_fn=mono_fn,
        target_pressures_fn=_get_tp,
        chunks=chunks,
        auto_stream=auto_stream,
        constants=eff_history_constants,
        extra_arrays=extra_arrays,
        bk0=bk0,
        operator_name=f"{operator_prefix or target_dim}_{mode}",
        leading_chunk_selections_fn=leading_chunk_selections_fn,
        lazy_spec=lazy_spec,
        lazy_aux=lazy_aux,
        lazy_kernel_name=(
            lazy_kernel_name
            if lazy_kernel_name is not None
            else (ppt_kernel_name if eff_temp else ppq_kernel_name)
        ),
        lazy_constants=constants if eff_temp else None,
        tp_cache=tp_cache,
    )
    return wrap_vertical_target_output(
        obj,
        out_values,
        out_dims,
        target_dim,
        levels,
        vertical_target=vertical_target,
        extra_attrs=extra_attrs,
        history_line=history_line,
        constants=eff_history_constants,
        keep_attrs=keep_attrs,
    )


def apply_column_pressure_wind_pair(
    u: xr.DataArray,
    v: xr.DataArray,
    *,
    hybrid_dim: str,
    ak: np.ndarray,
    bk: np.ndarray,
    surface_pressure: xr.DataArray,
    target_dim: str,
    levels: Any,
    target_pressures_fn: Callable[
        [dict[str, slice], xr.DataArray, np.ndarray], np.ndarray
    ],
    get_native: Callable[[], Any],
    chunks: Any = None,
    keep_attrs: bool = True,
    tp_cache: TargetPressureCache | None = None,
    constants: Any = None,
    auto_stream: bool | None = None,
    extra_arrays: Sequence[Any] = (),
    bk0: float | None = None,
    operator_name: str | None = None,
    extra_attrs: Mapping[str, Any] | None = None,
    history_line: str | None = None,
    vertical_target: str | None = None,
    ppuv_kernel_name: str = "column_pressure_ppuv",
    monolithic_fn: Callable[
        [
            xr.DataArray,
            xr.DataArray,
            xr.DataArray,
            dict[str, slice],
            np.ndarray,
            np.dtype[Any],
        ],
        tuple[np.ndarray, np.ndarray],
    ]
    | None = None,
    leading_chunk_selections_fn: Callable[..., Iterable[dict[str, slice]]]
    | None = None,
    lazy_spec: TargetPressureSpec | None = None,
    lazy_aux: Sequence[tuple[Any, bool]] = (),
    lazy_kernel_name: str | None = None,
) -> tuple[xr.DataArray, xr.DataArray]:
    """Shared driver for paired ``(u, v)`` wind interpolation via native ``PPUV`` kernels."""
    if u.dims != v.dims or not _shapes_equal(u.shape, v.shape):
        raise ValueError(
            "u and v variables must have matching dimensions and shapes for FULLPOS PPUV"
        )
    validate_same_coords(u, v)
    out_dims = tuple(target_dim if dim == hybrid_dim else str(dim) for dim in u.dims)
    nout = int(np.asarray(levels).size)

    def _get_tp(
        sel: dict[str, slice], ps_b: xr.DataArray, ps_f: np.ndarray
    ) -> np.ndarray:
        if tp_cache is not None:

            def _compute_tp() -> np.ndarray:
                return target_pressures_fn(sel, ps_b, ps_f)

            return tp_cache.get_or_compute(sel, _compute_tp)
        return target_pressures_fn(sel, ps_b, ps_f)

    mono_fn: Callable[
        [
            xr.DataArray,
            xr.DataArray,
            xr.DataArray,
            dict[str, slice],
            np.ndarray,
            np.dtype[Any],
        ],
        tuple[np.ndarray, np.ndarray],
    ]
    if monolithic_fn is None:
        ppuv_fn = getattr(get_native(), ppuv_kernel_name)

        def _default_mono(
            u_b: xr.DataArray,
            v_b: xr.DataArray,
            ps_b: xr.DataArray,
            sel: dict[str, slice],
            ps_f: np.ndarray,
            dt: np.dtype[Any],
        ) -> tuple[np.ndarray, np.ndarray]:
            return ppuv_fn(
                flatten_hybrid_columns(u_b, hybrid_dim, dtype=dt),
                flatten_hybrid_columns(v_b, hybrid_dim, dtype=dt),
                ak,
                bk,
                ps_f,
                _get_tp(sel, ps_b, ps_f),
            )

        mono_fn = _default_mono
    else:
        mono_fn = monolithic_fn

    u_values, v_values = dispatch_wind_pair_interp(
        u,
        v,
        hybrid_dim=hybrid_dim,
        ak=ak,
        bk=bk,
        surface_pressure=surface_pressure,
        nout=nout,
        monolithic_fn=mono_fn,
        target_pressures_fn=_get_tp,
        chunks=chunks,
        auto_stream=auto_stream,
        extra_arrays=extra_arrays,
        bk0=bk0,
        operator_name=operator_name or f"{target_dim}_ppuv",
        leading_chunk_selections_fn=leading_chunk_selections_fn,
        lazy_spec=lazy_spec,
        lazy_aux=lazy_aux,
        lazy_kernel_name=lazy_kernel_name
        if lazy_kernel_name is not None
        else ppuv_kernel_name,
        tp_cache=tp_cache,
    )
    return (
        wrap_vertical_target_output(
            u,
            u_values,
            out_dims,
            target_dim,
            levels,
            vertical_target=vertical_target,
            extra_attrs=extra_attrs,
            history_line=history_line,
            constants=constants,
            keep_attrs=keep_attrs,
        ),
        wrap_vertical_target_output(
            v,
            v_values,
            out_dims,
            target_dim,
            levels,
            vertical_target=vertical_target,
            extra_attrs=extra_attrs,
            history_line=history_line,
            constants=constants,
            keep_attrs=keep_attrs,
        ),
    )


def dispatch_vertical_target_dataset(
    values: xr.Dataset,
    *,
    selected: tuple[str, ...],
    hybrid_dim: str,
    ak: np.ndarray,
    bk: np.ndarray,
    surface_pressure: xr.DataArray,
    interpolate_scalar: Callable[
        [xr.DataArray, str, TargetPressureCache], xr.DataArray
    ],
    interpolate_wind_pair: Callable[
        [xr.DataArray, xr.DataArray, TargetPressureCache],
        tuple[xr.DataArray, xr.DataArray],
    ],
    history_line: str,
    constants: Any = None,
    keep_attrs: bool = True,
    allow_derived: bool = True,
    explicit_variables: bool = False,
    allow_surface_z_override: bool = False,
    precomputed_outputs: Mapping[str, xr.DataArray] | None = None,
    derive_geopotential: Callable[[str, TargetPressureCache], xr.DataArray]
    | None = None,
    derive_rh_inputs: Callable[[], tuple[xr.DataArray, xr.DataArray]] | None = None,
    interpolate_rh: Callable[[xr.DataArray, TargetPressureCache], xr.DataArray]
    | None = None,
    rh_native_path: str | Callable[[xr.DataArray], str] = "GPRH + PPINIT/PPFLEV/PPQ",
    chunks: Any = None,
    auto_stream: bool | None = None,
    tp_cache: TargetPressureCache | None = None,
) -> xr.Dataset:
    """Shared Dataset driver coordinating wind pairs, derived POS variables, and scalars."""
    xr_mod = import_xarray()
    cache = tp_cache if tp_cache is not None else TargetPressureCache()
    derived: set[str]
    if allow_derived:
        from .diagnostics import (
            _compute_derived_rh_model_levels,
            _derived_var_names,
            _finalize_derived_rh_output,
        )

        derived = _derived_var_names(
            values,
            selected,
            explicit_variables=explicit_variables,
            allow_surface_z_override=allow_surface_z_override,
        )
    else:
        derived = set()

    source_selected = tuple(name for name in selected if name not in derived)
    outputs: dict[str, xr.DataArray] = {}
    used: set[str] = set()
    if precomputed_outputs:
        for name in source_selected:
            if name in precomputed_outputs:
                outputs[name] = precomputed_outputs[name]
                used.add(name)

    wind_pair = _find_wind_pair_names(source_selected, used=used)
    wind_names = set(wind_pair) if wind_pair is not None else set()
    chain_count = 1 if wind_pair is not None else 0
    has_rh_chain = False
    for name in selected:
        if name in used or name in wind_names:
            continue
        if name in derived and name not in {"z", "gh"}:
            if not has_rh_chain:
                has_rh_chain = True
                chain_count += 1
        else:
            chain_count += 1
    if chain_count > 1:
        cache.set_lazy_sharing(True)

    if wind_pair is not None:
        u_cand, v_cand = wind_pair
        u_out, v_out = interpolate_wind_pair(values[u_cand], values[v_cand], cache)
        outputs[u_cand] = u_out
        outputs[v_cand] = v_out
        used.update((u_cand, v_cand))

    rh_interp_cache: xr.DataArray | None = None
    for name in selected:
        if name in used:
            continue
        if name in derived:
            if name in {"z", "gh"}:
                if derive_geopotential is None:
                    raise ValueError(
                        f"derived variable {name!r} is not supported for this target"
                    )
                outputs[name] = derive_geopotential(name, cache)
            else:
                if rh_interp_cache is None:
                    if derive_rh_inputs is None or interpolate_rh is None:
                        raise ValueError(
                            f"derived variable {name!r} is not supported for this target"
                        )
                    temp_da, hum_da = derive_rh_inputs()
                    rh_ml = _compute_derived_rh_model_levels(
                        temperature=temp_da,
                        specific_humidity=hum_da,
                        surface_pressure=surface_pressure,
                        ak=ak,
                        bk=bk,
                        hybrid_dim=hybrid_dim,
                        chunks=chunks,
                        auto_stream=auto_stream,
                        keep_attrs=keep_attrs,
                        constants=constants,
                    )
                    rh_interp_cache = interpolate_rh(rh_ml, cache)
                path_str = (
                    rh_native_path(rh_interp_cache)
                    if callable(rh_native_path)
                    else rh_native_path
                )
                outputs[name] = _finalize_derived_rh_output(
                    rh_interp_cache,
                    var_name=name,
                    native_path=path_str,
                )
            used.add(name)
            continue
        outputs[name] = interpolate_scalar(values[name], name, cache)

    out = construct_dataset_nan_safe(
        xr_mod,
        outputs,
        attrs=dict(values.attrs) if keep_attrs else {},
    )
    if keep_attrs:
        out.attrs = append_history(
            out.attrs,
            format_history_with_constants(history_line, constants),
        )
    return out


def construct_dataset_nan_safe(
    xr_mod: Any,
    data_vars: Mapping[str, xr.DataArray],
    *,
    attrs: Mapping[str, Any] | None = None,
) -> xr.Dataset:
    """Build an ``xarray.Dataset`` safely even when multiple DataArrays share ``nan`` chunk sizes."""
    if len(data_vars) <= 1 or not any(
        _shape_has_unknown(da.shape) for da in data_vars.values()
    ):
        return xr_mod.Dataset(data_vars, attrs=dict(attrs) if attrs is not None else {})

    variables: dict[Any, Any] = {}
    coord_names: set[Any] = set()
    dims: dict[Any, Any] = {}
    indexes: dict[Any, Any] = {}
    for name, da in data_vars.items():
        variables[name] = xr_mod.Variable(da.dims, da.data, dict(da.attrs))
        for dim, size in zip(da.dims, da.shape, strict=False):
            if dim in dims:
                if not _dim_sizes_equal(dims[dim], size):
                    raise ValueError(
                        f"conflicting sizes for dimension {dim!r}: {size} vs {dims[dim]}"
                    )
            else:
                dims[dim] = size
        for cname, cda in da.coords.items():
            if cname not in variables:
                variables[cname] = xr_mod.Variable(cda.dims, cda.data, dict(cda.attrs))
                coord_names.add(cname)
        da_indexes = getattr(da, "xindexes", None)
        if da_indexes is not None:
            for iname, idx in da_indexes.items():
                if iname not in indexes:
                    indexes[iname] = idx
    return xr_mod.Dataset._construct_direct(
        variables,
        coord_names=coord_names,
        dims=dims,
        attrs=dict(attrs) if attrs is not None else {},
        indexes=indexes or None,
    )


def dispatch_request_dataset(
    values: xr.Dataset,
    *,
    request: Any,
    selected: tuple[str, ...],
    interpolate_data_array: Callable[..., xr.DataArray],
    interpolate_wind_pair: Callable[..., tuple[xr.DataArray, xr.DataArray]],
    interpolate_rh: Callable[[xr.DataArray, TargetPressureCache], xr.DataArray],
    derive_geopotential: Callable[[str, TargetPressureCache], xr.DataArray],
    derive_rh_inputs: Callable[[], tuple[xr.DataArray, xr.DataArray]],
    history_line: str,
    rh_native_path: str,
    constants: Any,
    chunks: Any,
    keep_attrs: bool,
    auto_stream: bool | None,
    explicit_variables: bool,
    allow_surface_z_override: bool,
    tp_cache: TargetPressureCache | None = None,
) -> xr.Dataset:
    """Shared Dataset dispatcher binding a validated vertical-target request."""
    return dispatch_vertical_target_dataset(
        values,
        selected=selected,
        hybrid_dim=request.hybrid_dim,
        ak=request.ak,
        bk=request.bk,
        surface_pressure=request.surface_pressure,
        interpolate_scalar=lambda da, name, cache: interpolate_data_array(
            da,
            request=request,
            chunks=chunks,
            variable_name=name,
            keep_attrs=keep_attrs,
            tp_cache=cache,
            constants=constants,
            auto_stream=auto_stream,
        ),
        interpolate_wind_pair=lambda u_da, v_da, cache: interpolate_wind_pair(
            u_da,
            v_da,
            request=request,
            chunks=chunks,
            keep_attrs=keep_attrs,
            tp_cache=cache,
            constants=constants,
            auto_stream=auto_stream,
        ),
        history_line=history_line,
        constants=constants,
        keep_attrs=keep_attrs,
        allow_derived=True,
        explicit_variables=explicit_variables,
        allow_surface_z_override=allow_surface_z_override,
        derive_geopotential=derive_geopotential,
        derive_rh_inputs=derive_rh_inputs,
        interpolate_rh=interpolate_rh,
        rh_native_path=rh_native_path,
        chunks=chunks,
        auto_stream=auto_stream,
        tp_cache=tp_cache,
    )


def is_streaming_dataarray(da: Any) -> bool:
    """Return ``True`` when ``da`` is a lazy/Dask-backed DataArray."""
    if not is_dataarray(da):
        return False
    if lazy_chunks(da) is not None:
        return True
    var = getattr(da, "variable", None)
    return var is not None and getattr(var, "_in_memory", True) is False


__all__ = [
    "TargetPressureCache",
    "VerticalStreamPlan",
    "align_surface_pressure",
    "apply_column_pressure_scalar",
    "apply_column_pressure_wind_pair",
    "build_vertical_operator_profile",
    "construct_dataset_nan_safe",
    "detect_vertical_dim",
    "dispatch_geopotential_interp",
    "dispatch_request_dataset",
    "dispatch_scalar_interp",
    "dispatch_vertical_target_dataset",
    "dispatch_wind_pair_interp",
    "estimate_vertical_interp_memory",
    "extract_chunk_strided",
    "flatten_hybrid_columns",
    "native_float_dtype",
    "flatten_surface_columns",
    "is_streaming_dataarray",
    "is_temperature_name",
    "iter_vertical_ranges",
    "leading_chunk_selections",
    "output_selection",
    "parse_chunks_arg",
    "pressure_coord_in_pa",
    "resolve_auto_chunks_for_vertical",
    "resolve_hybrid_target_geometry",
    "resolve_interp_streaming_plan",
    "resolve_leading_chunks_arg",
    "resolve_leading_slab_chunks",
    "resolve_surface_pressure",
    "resolve_vertical_dataset_selection",
    "slice_aligned",
    "unflatten_output_columns",
    "unflatten_strided_output",
    "validate_hybrid_data_array",
    "validate_hybrid_target_request",
    "validate_matching_field",
    "validate_same_coords",
    "view_da_strided_3d",
    "view_nd_strided_3d",
    "wrap_vertical_target_output",
]
