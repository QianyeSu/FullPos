"""OpenIFS CY50R1 Vertical Finite Element (VFE) operators (``VERDERFE`` / ``VERINTS``).

Supports ``float32`` / ``float64`` NumPy arrays, ``xarray.DataArray`` objects,
lazy Dask arrays, and dynamic planner budgeting (``budget`` / ``policy``) via
:mod:`fullpos._vertical._stream_dispatch` without eagerly importing ``xarray``
or ``dask``.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from contextlib import nullcontext
from typing import TYPE_CHECKING, Any, Literal, Union

import numpy as np

from .._resource_budget import (
    PlannerPolicy,
    ResourceBudget,
    coerce_planner_policy,
    map_blocks_with_context,
    resource_budget,
    scoped_threads,
)
from .._xarray_compat import (
    import_xarray,
    is_dask_array,
    is_dask_xarray,
    is_dataarray,
    is_dataset,
)
from ..metadata import append_history
from ..native import load_native_fn
from ._common import align_labeled_dataarray
from ._stream_dispatch import resolve_column_slab_size

if TYPE_CHECKING:
    import xarray as xr

    from .._fullpos_rs import VfeConfig as VfeConfig

VfeConfigLike = Union["VfeConfig", Mapping[str, Any], None]

__all__ = [
    "VfeConfig",
    "VfeConfigLike",
    "coerce_vfe_config",
    "verderfe",
    "verints",
]

_VFE_HALF_DIM_CANDIDATES: tuple[str, ...] = (
    "half_level",
    "level_half",
    "p_half",
    "p_h",
    "ilev",
    "ph_lev",
    "level",
    "lev",
    "hybrid",
    "eta",
)
_VFE_FULL_DIM_CANDIDATES: tuple[str, ...] = (
    "level",
    "lev",
    "hybrid",
    "eta",
    "full_level",
    "half_level",
    "ilev",
)


def __getattr__(name: str) -> Any:
    if name == "VfeConfig":
        val = load_native_fn("VfeConfig")
        globals()[name] = val
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def coerce_vfe_config(config: VfeConfigLike) -> VfeConfig | None:
    """Normalize ``config`` to a validated native :class:`VfeConfig` or ``None`` for defaults."""
    if config is None:
        return None
    cls = load_native_fn("VfeConfig")
    if isinstance(config, cls):
        return None if config.is_default else config
    if isinstance(config, Mapping):
        resolved = cls.from_mapping(config)
        return None if resolved.is_default else resolved
    raise TypeError(
        f"config must be a VfeConfig instance, a mapping, or None; got {type(config).__name__!r}"
    )


def _format_vfe_history(base_op: str, resolved_cfg: Any) -> str:
    if resolved_cfg is None or resolved_cfg.is_default:
        return base_op
    ov = resolved_cfg.overrides()
    if not ov:
        return base_op
    items = ", ".join(f"{k}={v!r}" for k, v in ov.items())
    return f"{base_op} config({items})"


def _opt_dim_size(size: Any) -> int | None:
    """Return integer dimension length or ``None`` for unknown Dask chunk sizes."""
    if isinstance(size, (float, np.floating)) and math.isnan(float(size)):
        return None
    return int(size)


def _raw_opt_shape(arr: Any) -> tuple[int | None, ...]:
    """Return ``arr.shape`` normalized so unknown Dask extents become ``None``."""
    return tuple(_opt_dim_size(s) for s in arr.shape)


def _opt_shapes_compatible(
    actual: tuple[int | None, ...],
    expected: tuple[int | None, ...],
) -> bool:
    """Check shape equality while treating unknown (``None``) extents as compatible."""
    if len(actual) != len(expected):
        return False
    return all(
        a is None or e is None or a == e for a, e in zip(actual, expected, strict=True)
    )


def _resolve_vfe_axis(
    obj: Any,
    *,
    vertical_dim: str | None,
    half_level_dim: str | None,
    axis: int,
    prefer_half: bool,
    op_name: str,
) -> tuple[str | None, int, tuple[str, ...], tuple[int | None, ...]]:
    if is_dataset(obj):
        raise TypeError(f"{op_name} expects an array or xarray.DataArray, not Dataset")
    if getattr(obj, "ndim", 0) < 1:
        raise ValueError(f"{op_name} requires at least 1D input")
    if is_dataarray(obj):
        vdim: str | None = (
            half_level_dim
            if (prefer_half and half_level_dim is not None)
            else vertical_dim
        )
        if vdim is None:
            cands = (
                _VFE_HALF_DIM_CANDIDATES if prefer_half else _VFE_FULL_DIM_CANDIDATES
            )
            for cand in cands:
                if cand in obj.dims:
                    vdim = cand
                    break
        if vdim is None:
            v_axis = axis if axis >= 0 else axis + obj.ndim
            if v_axis < 0 or v_axis >= obj.ndim:
                raise ValueError(f"axis {axis} out of bounds for {obj.ndim}D DataArray")
            vdim = str(obj.dims[v_axis])
        else:
            if vdim not in obj.dims:
                raise ValueError(
                    f"vertical dim {vdim!r} not found in DataArray dims {obj.dims!r}"
                )
            v_axis = obj.dims.index(vdim)
        spatial_dims = tuple(str(d) for d in obj.dims if str(d) != vdim)
        spatial_shape = tuple(_opt_dim_size(obj.sizes[d]) for d in spatial_dims)
        return vdim, v_axis, spatial_dims, spatial_shape

    ndim = int(obj.ndim)
    v_axis = axis if axis >= 0 else axis + ndim
    if v_axis < 0 or v_axis >= ndim:
        raise ValueError(f"axis {axis} out of bounds for {ndim}D array")
    shape = _raw_opt_shape(obj)
    return None, v_axis, (), shape[:v_axis] + shape[v_axis + 1 :]


def _raw_array(obj: Any) -> Any:
    if is_dataarray(obj):
        return obj.data
    if is_dask_array(obj):
        return obj
    return np.asarray(obj)


def _is_lazy_any(obj: Any) -> bool:
    if obj is None:
        return False
    if is_dataarray(obj):
        return is_dask_xarray(obj)
    return is_dask_array(obj)


def _resolve_work_dtype(arrays: Sequence[Any]) -> np.dtype[Any]:
    dtypes = [
        np.dtype(getattr(a, "dtype", np.float64)) for a in arrays if a is not None
    ]
    if dtypes and all(dt == np.dtype(np.float32) for dt in dtypes):
        return np.dtype(np.float32)
    return np.dtype(np.float64)


def _to_col_lev(arr: np.ndarray, v_axis: int, dtype: np.dtype[Any]) -> np.ndarray:
    ax = v_axis + arr.ndim if v_axis < 0 else v_axis
    moved = arr if ax == arr.ndim - 1 else np.moveaxis(arr, ax, -1)
    n_v = moved.shape[-1]
    ncol = moved.size // max(1, n_v)
    contig = (
        moved
        if (moved.dtype == dtype and moved.flags.c_contiguous)
        else np.ascontiguousarray(moved, dtype=dtype)
    )
    return contig.reshape((ncol, n_v))


def _to_lev_col(arr: np.ndarray, dtype: np.dtype[Any]) -> np.ndarray:
    n_v = arr.shape[0]
    ncol = arr.size // max(1, n_v)
    contig = (
        arr
        if (arr.dtype == dtype and arr.flags.c_contiguous)
        else np.ascontiguousarray(arr, dtype=dtype)
    )
    return contig.reshape((n_v, ncol))


def _use_axis_first(arr: np.ndarray, ax: int, dtype: np.dtype[Any]) -> bool:
    return (
        ax == 0
        and arr.ndim >= 2
        and not (arr.dtype == dtype and np.moveaxis(arr, 0, -1).flags.c_contiguous)
    )


def _from_col_lev(
    arr_2d: np.ndarray, spatial_shape: tuple[int, ...], v_axis: int
) -> np.ndarray:
    reshaped = arr_2d.reshape((*spatial_shape, arr_2d.shape[1]))
    ax = v_axis + reshaped.ndim if v_axis < 0 else v_axis
    return reshaped if ax == reshaped.ndim - 1 else np.moveaxis(reshaped, -1, ax)


def _align_verderfe_aux(
    val: Any,
    *,
    is_primary_da: bool,
    primary: Any,
    vdim: str | None,
    v_axis: int,
    expected_vlen: int,
    spatial_shape: tuple[int | None, ...],
    spatial_dims: tuple[str, ...],
    name: str,
) -> tuple[Any, bool]:
    """Validate and align ``delph`` / ``rdelpf`` (shared 1D profile or matching N-D field)."""
    if is_primary_da and is_dataarray(val):
        val_dims = tuple(str(d) for d in val.dims)
        if val.ndim == 1:
            if val_dims[0] in spatial_dims:
                raise ValueError(
                    f"{name} 1D dim {val_dims[0]!r} collides with spatial dims {spatial_dims!r}"
                )
        else:
            if val.ndim != primary.ndim or vdim is None:
                raise ValueError(
                    f"{name} dims {val_dims!r} do not match expected spatial dims {spatial_dims!r} "
                    "plus a vertical dim"
                )
            other_vdims = [d for d in val_dims if d not in spatial_dims]
            if len(other_vdims) != 1 or set(val_dims) != set(
                (*spatial_dims, other_vdims[0])
            ):
                raise ValueError(
                    f"{name} dims {val_dims!r} do not match expected spatial dims {spatial_dims!r} "
                    "plus a vertical dim"
                )
            target_dims = tuple(
                other_vdims[0] if str(d) == vdim else str(d) for d in primary.dims
            )
            val = align_labeled_dataarray(
                primary,
                val,
                target_dims=target_dims,
                name=name,
                allow_broadcast=False,
                align_dims=spatial_dims,
            )

    raw = _raw_array(val)
    if getattr(raw, "ndim", -1) == 1 and _opt_dim_size(raw.shape[0]) == expected_vlen:
        return (raw, True)
    expected_shape: tuple[int | None, ...] = (
        *spatial_shape[:v_axis],
        expected_vlen,
        *spatial_shape[v_axis:],
    )
    if not _opt_shapes_compatible(_raw_opt_shape(raw), expected_shape):
        raise ValueError(
            f"{name} shape {tuple(raw.shape)!r} does not match expected {expected_shape!r} "
            f"or 1D profile ({expected_vlen},)"
        )
    return (raw, False)


def _align_pcorr(
    pcorr: Any,
    *,
    is_primary_da: bool,
    primary: Any = None,
    spatial_dims: tuple[str, ...],
    spatial_shape: tuple[int | None, ...],
    work_dtype: np.dtype[Any],
) -> tuple[Any, bool]:
    """Return ``(normalized_pcorr_or_None, is_scalar)``."""
    if pcorr is None:
        return None, False
    if isinstance(pcorr, (bool, np.bool_)):
        raise TypeError("pcorr must not be a boolean")
    if isinstance(pcorr, (int, float, np.number)):
        return np.asarray([float(pcorr)], dtype=work_dtype), True
    if is_primary_da and is_dataarray(pcorr) and pcorr.ndim > 0:
        if primary is not None and is_dataarray(primary):
            pcorr = align_labeled_dataarray(
                primary,
                pcorr,
                target_dims=spatial_dims,
                name="pcorr",
                allow_broadcast=False,
            )
        else:
            pcorr_dims = tuple(str(d) for d in pcorr.dims)
            if len(pcorr_dims) != len(spatial_dims) or set(pcorr_dims) != set(
                spatial_dims
            ):
                raise ValueError(
                    f"pcorr dims {pcorr_dims!r} do not match expected spatial dims {spatial_dims!r}"
                )
            if pcorr_dims != spatial_dims:
                pcorr = pcorr.transpose(*spatial_dims)
    raw = _raw_array(pcorr)
    raw_dtype = getattr(raw, "dtype", None)
    if raw_dtype is not None and np.dtype(raw_dtype) == np.dtype(np.bool_):
        raise TypeError("pcorr must not have boolean dtype")
    if getattr(raw, "ndim", 0) == 0:
        if is_dask_array(raw):
            return raw, True
        return np.asarray([float(np.asarray(raw).item())], dtype=work_dtype), True
    if not _opt_shapes_compatible(_raw_opt_shape(raw), spatial_shape):
        raise ValueError(
            f"pcorr shape {tuple(raw.shape)!r} does not match spatial shape {spatial_shape!r}"
        )
    return raw, False


def _wrap_da_output(
    template: xr.DataArray,
    data: Any,
    *,
    drop_vdim: str | None,
    out_name: str,
    long_name: str,
    units: str | None,
    keep_attrs: bool,
    history_entry: str,
) -> xr.DataArray:
    xr_mod = import_xarray()
    if drop_vdim is not None:
        dims = tuple(str(d) for d in template.dims if str(d) != drop_vdim)
        coords = {
            k: v
            for k, v in template.coords.items()
            if drop_vdim not in v.dims and all(str(cd) in dims for cd in v.dims)
        }
    else:
        dims = tuple(str(d) for d in template.dims)
        coords = dict(template.coords)

    attrs: dict[str, Any] = {}
    if keep_attrs:
        attrs = dict(template.attrs)
        attrs["long_name"] = long_name
        if units is not None:
            attrs["units"] = units
        attrs = append_history(attrs, history_entry)
    return xr_mod.DataArray(data, dims=dims, coords=coords, name=out_name, attrs=attrs)


def _resolve_explicit_col_chunk(chunks: Any, vdim: str | None) -> int | Literal["auto"]:
    if chunks is None:
        return "auto"
    if isinstance(chunks, bool):
        raise ValueError(
            "chunks must be a positive integer, mapping, or None, not bool"
        )
    if isinstance(chunks, int):
        if chunks <= 0:
            raise ValueError(f"chunks must be positive, got {chunks}")
        return int(chunks)
    if isinstance(chunks, Mapping):
        prod = 1
        found = False
        for k, v in chunks.items():
            if v is None or v == -1:
                continue
            if (
                isinstance(v, bool)
                or not isinstance(v, (int, np.integer))
                or int(v) <= 0
            ):
                raise ValueError(
                    f"chunk size for {k!r} must be a positive integer, got {v!r}"
                )
            if vdim is None or str(k) != vdim:
                prod *= int(v)
                found = True
        return prod if found else "auto"
    raise TypeError(
        f"chunks must be an int, mapping, or None; got {type(chunks).__name__!r}"
    )


def _resolve_planner_args(
    budget: ResourceBudget | None,
    policy: PlannerPolicy | Mapping[str, Any] | str | None,
) -> tuple[ResourceBudget | None, PlannerPolicy | None]:
    eff_policy = coerce_planner_policy(policy)
    if budget is None and eff_policy is not None:
        eff_budget: ResourceBudget | None = ResourceBudget(policy=eff_policy)
    else:
        eff_budget = budget
    return eff_budget, eff_policy


def _enter_planner_ctx(
    eff_budget: ResourceBudget | None,
    num_threads: int | None,
) -> tuple[Any, Any]:
    b_ctx = resource_budget(eff_budget) if eff_budget is not None else nullcontext()
    t_ctx = scoped_threads(num_threads) if num_threads is not None else nullcontext()
    return b_ctx, t_ctx


def _run_verderfe_block(
    native_fn: Any,
    deta_arr: np.ndarray,
    delph_blk: np.ndarray,
    delph_shared: bool,
    rdelpf_blk: np.ndarray,
    rdelpf_shared: bool,
    pin_blk: np.ndarray,
    pcorr_blk: np.ndarray | None,
    pcorr_scalar: bool,
    v_axis: int,
    nlev: int,
    work_dtype: np.dtype[Any],
    resolved_cfg: Any,
    batch_cols: int,
) -> np.ndarray:
    ax = v_axis + pin_blk.ndim if v_axis < 0 else v_axis
    spatial_shape = pin_blk.shape[:ax] + pin_blk.shape[ax + 1 :]
    axis_first = _use_axis_first(pin_blk, ax, work_dtype)
    pin_2d = (
        _to_lev_col(pin_blk, work_dtype)
        if axis_first
        else _to_col_lev(pin_blk, ax, work_dtype)
    )
    ncol = pin_2d.shape[1] if axis_first else pin_2d.shape[0]
    if ncol == 0:
        return np.empty(pin_blk.shape, dtype=work_dtype)
    nh = nlev + 1

    def _prep_aux(blk: np.ndarray, shared: bool) -> np.ndarray:
        if shared:
            return np.ascontiguousarray(blk, dtype=work_dtype).reshape(-1)
        return (
            _to_lev_col(blk, work_dtype)
            if axis_first
            else _to_col_lev(blk, ax, work_dtype)
        )

    delph_in = _prep_aux(delph_blk, delph_shared)
    rdelpf_in = _prep_aux(rdelpf_blk, rdelpf_shared)
    if pcorr_blk is None:
        pcorr_in = None
    elif pcorr_scalar:
        val = float(np.asarray(pcorr_blk, dtype=work_dtype).reshape(-1)[0])
        pcorr_in = np.full(min(ncol, batch_cols), val, dtype=work_dtype)
    else:
        pcorr_in = np.ascontiguousarray(pcorr_blk, dtype=work_dtype).reshape(-1)

    if batch_cols >= ncol:
        out_2d = native_fn(
            deta_arr,
            delph_in,
            rdelpf_in,
            pin_2d,
            pcorr=pcorr_in,
            config=resolved_cfg,
            axis_first=axis_first,
        )
        return (
            np.asarray(out_2d, dtype=work_dtype).reshape(pin_blk.shape)
            if axis_first
            else _from_col_lev(out_2d, spatial_shape, ax)
        )

    out_2d = np.empty((nh, ncol) if axis_first else (ncol, nh), dtype=work_dtype)
    for c0 in range(0, ncol, batch_cols):
        c1 = min(ncol, c0 + batch_cols)
        if axis_first:
            dp_c = (
                delph_in if delph_shared else np.ascontiguousarray(delph_in[:, c0:c1])
            )
            rd_c = (
                rdelpf_in
                if rdelpf_shared
                else np.ascontiguousarray(rdelpf_in[:, c0:c1])
            )
            pin_c = np.ascontiguousarray(pin_2d[:, c0:c1])
        else:
            dp_c = delph_in if delph_shared else delph_in[c0:c1]
            rd_c = rdelpf_in if rdelpf_shared else rdelpf_in[c0:c1]
            pin_c = pin_2d[c0:c1]
        if pcorr_in is None:
            pc_c = None
        elif pcorr_scalar:
            pc_c = pcorr_in[: c1 - c0]
        else:
            pc_c = pcorr_in[c0:c1]
        res_c = native_fn(
            deta_arr,
            dp_c,
            rd_c,
            pin_c,
            pcorr=pc_c,
            config=resolved_cfg,
            axis_first=axis_first,
        )
        if axis_first:
            out_2d[:, c0:c1] = res_c
        else:
            out_2d[c0:c1] = res_c
    return (
        out_2d.reshape(pin_blk.shape)
        if axis_first
        else _from_col_lev(out_2d, spatial_shape, ax)
    )


def _run_verints_block(
    native_fn: Any,
    pinte_arr: np.ndarray,
    pin_blk: np.ndarray,
    v_axis: int,
    work_dtype: np.dtype[Any],
    resolved_cfg: Any,
    batch_cols: int,
) -> np.ndarray:
    ax = v_axis + pin_blk.ndim if v_axis < 0 else v_axis
    spatial_shape = pin_blk.shape[:ax] + pin_blk.shape[ax + 1 :]
    axis_first = _use_axis_first(pin_blk, ax, work_dtype)
    pin_2d = (
        _to_lev_col(pin_blk, work_dtype)
        if axis_first
        else _to_col_lev(pin_blk, ax, work_dtype)
    )
    ncol = pin_2d.shape[1] if axis_first else pin_2d.shape[0]
    if ncol == 0:
        return np.empty(spatial_shape, dtype=work_dtype)
    if batch_cols >= ncol:
        out_1d = native_fn(
            pinte_arr, pin_2d, config=resolved_cfg, axis_first=axis_first
        )
    else:
        out_1d = np.empty((ncol,), dtype=work_dtype)
        for c0 in range(0, ncol, batch_cols):
            c1 = min(ncol, c0 + batch_cols)
            pin_c = (
                np.ascontiguousarray(pin_2d[:, c0:c1]) if axis_first else pin_2d[c0:c1]
            )
            out_1d[c0:c1] = native_fn(
                pinte_arr, pin_c, config=resolved_cfg, axis_first=axis_first
            )
    return np.asarray(out_1d, dtype=work_dtype).reshape(spatial_shape)


def verderfe(
    pin: Any,
    delph: Any,
    rdelpf: Any,
    deta_ratio: Any,
    *,
    pcorr: Any = None,
    config: VfeConfigLike = None,
    vertical_dim: str | None = None,
    half_level_dim: str | None = None,
    axis: int = -1,
    chunks: Any = None,
    budget: ResourceBudget | None = None,
    policy: PlannerPolicy | Mapping[str, Any] | str | None = None,
    num_threads: int | None = None,
    keep_attrs: bool = True,
) -> Any:
    """Compute OpenIFS CY50R1 ``VERDERFE`` compatible finite-element vertical derivative.

    Parameters
    ----------
    pin:
        Input half-level field of length ``nlev + 1`` along ``axis`` / ``half_level_dim``.
    delph:
        Full-level hydrostatic pressure thickness ``delta_prehyd`` of length ``nlev`` along
        the vertical axis (either matching ``pin`` spatial shape or 1D ``(nlev,)``).
    rdelpf:
        Half-level reciprocal pressure spacing ``1 / delta_prehyd`` of length ``nlev + 1``
        (either matching ``pin`` spatial shape or 1D ``(nlev + 1,)``).
    deta_ratio:
        1D ``delta_eta_d / delta_eta_i`` ratios at full levels (length ``nlev``).
    pcorr:
        Optional bottom sub-diagonal correction factor (scalar or spatial array matching
        non-vertical dimensions of ``pin``).
    config:
        Optional :class:`VfeConfig` or mapping overriding VFE knobs.
    vertical_dim, half_level_dim, axis:
        Vertical axis selector for ``xarray.DataArray`` and NumPy/Dask inputs.
    chunks:
        Optional explicit column slab size or chunk mapping.
    budget, policy:
        Optional :class:`ResourceBudget` and :class:`PlannerPolicy` routed through
        :func:`fullpos._vertical._stream_dispatch.resolve_column_slab_size`.
    num_threads:
        Optional scoped Rayon thread count.
    keep_attrs:
        Preserve CF attributes and append history when ``pin`` is an ``xarray.DataArray``.
    """
    resolved_cfg = coerce_vfe_config(config)
    is_da = is_dataarray(pin)
    vdim, v_axis, spatial_dims, spatial_shape = _resolve_vfe_axis(
        pin,
        vertical_dim=vertical_dim,
        half_level_dim=half_level_dim,
        axis=axis,
        prefer_half=True,
        op_name="verderfe",
    )
    nh_opt = _opt_dim_size(pin.shape[v_axis])
    if nh_opt is None:
        raise ValueError("verderfe requires a known vertical dimension size")
    nh = nh_opt
    if nh < 2:
        raise ValueError(
            f"verderfe requires at least 2 half levels (nlev >= 1), got {nh}"
        )
    nlev = nh - 1

    deta_raw = _raw_array(deta_ratio)
    if getattr(deta_raw, "ndim", -1) != 1 or _raw_opt_shape(deta_raw) != (nlev,):
        raise ValueError(
            f"deta_ratio must be 1D of length {nlev}, got shape {tuple(deta_raw.shape)!r}"
        )

    delph_raw, delph_shared = _align_verderfe_aux(
        delph,
        is_primary_da=is_da,
        primary=pin,
        vdim=vdim,
        v_axis=v_axis,
        expected_vlen=nlev,
        spatial_shape=spatial_shape,
        spatial_dims=spatial_dims,
        name="delph",
    )
    rdelpf_raw, rdelpf_shared = _align_verderfe_aux(
        rdelpf,
        is_primary_da=is_da,
        primary=pin,
        vdim=vdim,
        v_axis=v_axis,
        expected_vlen=nh,
        spatial_shape=spatial_shape,
        spatial_dims=spatial_dims,
        name="rdelpf",
    )

    pin_raw = _raw_array(pin)
    float_check = [pin_raw, delph_raw, rdelpf_raw]
    if pcorr is not None and not isinstance(pcorr, (int, float, np.number, bool)):
        pcorr_check = _raw_array(pcorr)
        if getattr(pcorr_check, "ndim", 0) > 0:
            float_check.append(pcorr_check)
    work_dtype = _resolve_work_dtype(float_check)
    pcorr_raw, pcorr_scalar = _align_pcorr(
        pcorr,
        is_primary_da=is_da,
        primary=pin,
        spatial_dims=spatial_dims,
        spatial_shape=spatial_shape,
        work_dtype=work_dtype,
    )

    known_spatial = [s for s in spatial_shape if s is not None]
    ncol = max(1, 0 if 0 in known_spatial else math.prod(known_spatial))
    chunk_arg = _resolve_explicit_col_chunk(chunks, vdim)
    eff_budget, eff_policy = _resolve_planner_args(budget, policy)
    batch_cols = resolve_column_slab_size(
        ncol,
        nh,
        work_dtype.itemsize,
        name="vfe_verderfe",
        n_fields=3,
        fixed_table_bytes=(nh + nlev) * 8,
        scratch_per_col_bytes=nh * 16 + nlev * 8,
        output_state_bytes=0,
        chunk_size=chunk_arg,
        budget=eff_budget,
        policy=eff_policy,
    )
    native_fn = load_native_fn("vfe_verderfe")

    has_lazy = (
        _is_lazy_any(pin)
        or _is_lazy_any(delph)
        or _is_lazy_any(rdelpf)
        or _is_lazy_any(deta_ratio)
        or _is_lazy_any(pcorr)
    )
    if has_lazy:
        import dask
        import dask.array as lazy_da

        pin_d = (
            pin_raw
            if is_dask_array(pin_raw)
            else lazy_da.from_array(np.asarray(pin_raw), chunks=pin_raw.shape)
        )
        if len(pin_d.chunks[v_axis]) > 1:
            pin_d = pin_d.rechunk({v_axis: -1})
        sp_chunks = pin_d.chunks[:v_axis] + pin_d.chunks[v_axis + 1 :]
        sp_grid = tuple(len(c) for c in sp_chunks)

        def _has_nan_chunks(arr: Any) -> bool:
            return is_dask_array(arr) and any(
                math.isnan(c) for dc in arr.chunks for c in dc
            )

        has_unknown_spatial = (
            any(math.isnan(c) for dc in sp_chunks for c in dc)
            or (not delph_shared and _has_nan_chunks(delph_raw))
            or (not rdelpf_shared and _has_nan_chunks(rdelpf_raw))
            or (
                pcorr_raw is not None
                and not pcorr_scalar
                and _has_nan_chunks(pcorr_raw)
            )
        )

        if has_unknown_spatial:
            pin_ind = tuple(range(pin_d.ndim))
            sp_inds = tuple(i for i in pin_ind if i != v_axis)
            bw_args: list[Any] = [pin_d, pin_ind]
            next_dummy = pin_d.ndim
            contracted_flags: dict[str, bool] = {}

            def _add_1d_or_eager(key: str, arr: Any, full_axis: bool) -> Any:
                nonlocal next_dummy
                if is_dask_array(arr):
                    arr_d = (
                        arr.rechunk({0: -1})
                        if full_axis and len(arr.chunks[0]) > 1
                        else arr
                    )
                    idx = len(bw_args) // 2
                    ax_id = next_dummy
                    next_dummy += 1
                    bw_args.extend([arr_d, (ax_id,)])
                    contracted_flags[key] = True
                    return ("arg", idx)
                return ("val", np.asarray(arr))

            def _add_nd_or_shared(key: str, arr: Any, shared: bool) -> Any:
                nonlocal next_dummy
                if shared:
                    return _add_1d_or_eager(key, arr, True)
                if is_dask_array(arr):
                    arr_d = (
                        arr.rechunk({v_axis: -1})
                        if len(arr.chunks[v_axis]) > 1
                        else arr
                    )
                    idx = len(bw_args) // 2
                    ax_id = next_dummy
                    next_dummy += 1
                    bw_args.extend(
                        [arr_d, (*sp_inds[:v_axis], ax_id, *sp_inds[v_axis:])]
                    )
                    contracted_flags[key] = True
                    return ("arg", idx)
                if not all(n == 1 for n in sp_grid):
                    raise ValueError(
                        f"cannot align eager N-D {key} with multi-chunk unknown-size Dask pin"
                    )
                return ("val", np.asarray(arr))

            deta_spec = _add_1d_or_eager("deta", deta_raw, True)
            delph_spec = _add_nd_or_shared("delph", delph_raw, delph_shared)
            rdelpf_spec = _add_nd_or_shared("rdelpf", rdelpf_raw, rdelpf_shared)

            if pcorr_raw is None:
                pcorr_spec: tuple[str, Any] = ("val", None)
            elif pcorr_scalar:
                if is_dask_array(pcorr_raw):
                    idx = len(bw_args) // 2
                    bw_args.extend([pcorr_raw, ()])
                    pcorr_spec = ("arg", idx)
                else:
                    pcorr_spec = ("val", np.asarray(pcorr_raw))
            elif is_dask_array(pcorr_raw):
                idx = len(bw_args) // 2
                bw_args.extend([pcorr_raw, sp_inds])
                pcorr_spec = ("arg", idx)
            else:
                if not all(n == 1 for n in sp_grid):
                    raise ValueError(
                        "cannot align eager N-D pcorr with multi-chunk unknown-size Dask pin"
                    )
                pcorr_spec = ("val", np.asarray(pcorr_raw))

            def _extract(
                spec: tuple[str, Any], key: str, pos_args: tuple[Any, ...]
            ) -> Any:
                kind, payload = spec
                if kind == "val":
                    return payload
                blk = pos_args[int(payload)]
                if contracted_flags.get(key, False) and isinstance(blk, list):
                    blk = blk[0]
                return np.asarray(blk)

            def _bw_verderfe(*blk_args: Any) -> np.ndarray:
                p_blk = np.asarray(blk_args[0])
                deta_local = np.ascontiguousarray(
                    _extract(deta_spec, "deta", blk_args), dtype=np.float64
                )
                dp_blk = _extract(delph_spec, "delph", blk_args)
                rd_blk = _extract(rdelpf_spec, "rdelpf", blk_args)
                pc_blk = _extract(pcorr_spec, "pcorr", blk_args)
                b_ctx, t_ctx = _enter_planner_ctx(eff_budget, num_threads)
                with b_ctx, t_ctx:
                    return _run_verderfe_block(
                        native_fn,
                        deta_local,
                        dp_blk,
                        delph_shared,
                        rd_blk,
                        rdelpf_shared,
                        p_blk,
                        pc_blk,
                        pcorr_scalar,
                        v_axis,
                        nlev,
                        work_dtype,
                        resolved_cfg,
                        batch_cols,
                    )

            out_meta = np.empty((0,) * pin_d.ndim, dtype=work_dtype)
            out_arr: Any = lazy_da.blockwise(
                _bw_verderfe,
                pin_ind,
                *bw_args,
                adjust_chunks={v_axis: nh},
                dtype=work_dtype,
                meta=out_meta,
            )
        else:
            full_chunks = (*sp_chunks[:v_axis], (nlev,), *sp_chunks[v_axis:])
            half_chunks = (*sp_chunks[:v_axis], (nh,), *sp_chunks[v_axis:])

            def _prep_nd(
                arr: Any, shared: bool, target_chunks: tuple[tuple[int, ...], ...]
            ) -> Any:
                if shared:
                    return None
                da_arr = (
                    arr
                    if is_dask_array(arr)
                    else lazy_da.from_array(np.asarray(arr), chunks=target_chunks)
                )
                if da_arr.chunks != target_chunks:
                    da_arr = da_arr.rechunk(target_chunks)
                return da_arr.to_delayed()

            def _prep_shared_1d(arr: Any) -> Any:
                if is_dask_array(arr):
                    arr_1d = arr.rechunk({0: -1}) if len(arr.chunks[0]) > 1 else arr
                    return arr_1d.to_delayed()[0]
                return np.asarray(arr)

            d_pin = pin_d.to_delayed()
            d_deta = _prep_shared_1d(deta_raw)
            d_delph = _prep_nd(delph_raw, delph_shared, full_chunks)
            d_delph_shared = _prep_shared_1d(delph_raw) if delph_shared else None
            d_rdelpf = _prep_nd(rdelpf_raw, rdelpf_shared, half_chunks)
            d_rdelpf_shared = _prep_shared_1d(rdelpf_raw) if rdelpf_shared else None

            pcorr_shared_arg: Any = None
            if pcorr_raw is None:
                d_pcorr = None
            elif pcorr_scalar:
                d_pcorr = None
                pcorr_shared_arg = (
                    pcorr_raw.to_delayed()[()]
                    if is_dask_array(pcorr_raw)
                    else np.asarray(pcorr_raw)
                )
            else:
                d_pcorr = (
                    (
                        pcorr_raw
                        if is_dask_array(pcorr_raw)
                        else lazy_da.from_array(np.asarray(pcorr_raw), chunks=sp_chunks)
                    )
                    .rechunk(sp_chunks)
                    .to_delayed()
                )

            out_grid = np.empty((*sp_grid[:v_axis], 1, *sp_grid[v_axis:]), dtype=object)

            def _run_delayed(
                p_blk: Any,
                dp_blk: Any,
                rd_blk: Any,
                dr_blk: Any,
                pc_blk: Any,
            ) -> np.ndarray:
                deta_local = np.ascontiguousarray(np.asarray(dr_blk), dtype=np.float64)
                b_ctx, t_ctx = _enter_planner_ctx(eff_budget, num_threads)
                with b_ctx, t_ctx:
                    return _run_verderfe_block(
                        native_fn,
                        deta_local,
                        np.asarray(dp_blk),
                        delph_shared,
                        np.asarray(rd_blk),
                        rdelpf_shared,
                        np.asarray(p_blk),
                        None if pc_blk is None else np.asarray(pc_blk),
                        pcorr_scalar,
                        v_axis,
                        nlev,
                        work_dtype,
                        resolved_cfg,
                        batch_cols,
                    )

            for sp_idx in np.ndindex(*sp_grid):
                idx_3d = (*sp_idx[:v_axis], 0, *sp_idx[v_axis:])
                blk_sp = tuple(
                    int(sp_chunks[i][sp_idx[i]]) for i in range(len(sp_grid))
                )
                blk_shape = (*blk_sp[:v_axis], nh, *blk_sp[v_axis:])
                dp_arg = d_delph_shared if delph_shared else d_delph[idx_3d]
                rd_arg = d_rdelpf_shared if rdelpf_shared else d_rdelpf[idx_3d]
                if d_pcorr is None:
                    pc_arg = pcorr_shared_arg
                else:
                    pc_arg = d_pcorr[()] if d_pcorr.ndim == 0 else d_pcorr[sp_idx]
                delayed_tile = dask.delayed(_run_delayed)(
                    d_pin[idx_3d],
                    dp_arg,
                    rd_arg,
                    d_deta,
                    pc_arg,
                )
                out_grid[idx_3d] = lazy_da.from_delayed(
                    delayed_tile, shape=blk_shape, dtype=work_dtype
                )

            out_arr = (
                out_grid.item()
                if out_grid.ndim == 0
                else lazy_da.block(out_grid.tolist())
            )
    else:
        deta_arr = np.ascontiguousarray(np.asarray(deta_raw), dtype=np.float64)
        b_ctx, t_ctx = _enter_planner_ctx(eff_budget, num_threads)
        with b_ctx, t_ctx:
            out_arr = _run_verderfe_block(
                native_fn,
                deta_arr,
                np.asarray(delph_raw),
                delph_shared,
                np.asarray(rdelpf_raw),
                rdelpf_shared,
                np.asarray(pin_raw),
                None if pcorr_raw is None else np.asarray(pcorr_raw),
                pcorr_scalar,
                v_axis,
                nlev,
                work_dtype,
                resolved_cfg,
                batch_cols,
            )

    if not is_da:
        return out_arr
    return _wrap_da_output(
        pin,
        out_arr,
        drop_vdim=None,
        out_name=str(pin.name or "verderfe"),
        long_name="Compatible VFE vertical derivative (VERDERFE)",
        units=pin.attrs.get("units") if keep_attrs else None,
        keep_attrs=keep_attrs,
        history_entry=_format_vfe_history("fullpos verderfe", resolved_cfg),
    )


def verints(
    pin: Any,
    pinte: Any,
    *,
    config: VfeConfigLike = None,
    vertical_dim: str | None = None,
    axis: int = -1,
    chunks: Any = None,
    budget: ResourceBudget | None = None,
    policy: PlannerPolicy | Mapping[str, Any] | str | None = None,
    num_threads: int | None = None,
    keep_attrs: bool = True,
) -> Any:
    """Compute OpenIFS CY50R1 ``VERINTS`` full vertical integral in VFE discretization.

    Parameters
    ----------
    pin:
        Input vertical field of length ``klevin`` along ``axis`` / ``vertical_dim``.
    pinte:
        2D ``(klevout, klevin)`` VFE integration matrix (or 1D ``(klevin,)`` weight vector).
    config:
        Optional :class:`VfeConfig` or mapping (``pinte_row`` selects row of ``pinte``,
        defaulting to the terminal row ``klevout - 1``).
    vertical_dim, axis:
        Vertical axis selector for ``xarray.DataArray`` and NumPy/Dask inputs.
    chunks:
        Optional explicit column slab size or chunk mapping.
    budget, policy:
        Optional :class:`ResourceBudget` and :class:`PlannerPolicy` routed through
        :func:`fullpos._vertical._stream_dispatch.resolve_column_slab_size`.
    num_threads:
        Optional scoped Rayon thread count.
    keep_attrs:
        Preserve CF attributes and append history when ``pin`` is an ``xarray.DataArray``.
    """
    resolved_cfg = coerce_vfe_config(config)
    is_da = is_dataarray(pin)
    vdim, v_axis, _spatial_dims, spatial_shape = _resolve_vfe_axis(
        pin,
        vertical_dim=vertical_dim,
        half_level_dim=None,
        axis=axis,
        prefer_half=False,
        op_name="verints",
    )
    klevin_opt = _opt_dim_size(pin.shape[v_axis])
    if klevin_opt is None:
        raise ValueError("verints requires a known vertical dimension size")
    klevin = klevin_opt
    if klevin < 1:
        raise ValueError(f"verints requires klevin >= 1, got {klevin}")

    pinte_raw = np.ascontiguousarray(np.asarray(_raw_array(pinte)), dtype=np.float64)
    if pinte_raw.ndim == 1:
        pinte_arr: np.ndarray = pinte_raw.reshape((1, int(pinte_raw.shape[0])))
    elif pinte_raw.ndim == 2:
        pinte_arr = pinte_raw
    else:
        raise ValueError(f"pinte must be 1D or 2D, got {pinte_raw.ndim}D")
    pinte_shape = tuple(int(s) for s in pinte_arr.shape)
    if len(pinte_shape) != 2 or pinte_shape[1] != klevin or pinte_shape[0] < 1:
        raise ValueError(
            f"pinte shape {pinte_shape!r} incompatible with klevin={klevin}"
        )

    pin_raw = _raw_array(pin)
    work_dtype = _resolve_work_dtype([pin_raw])
    known_spatial = [s for s in spatial_shape if s is not None]
    ncol = max(1, 0 if 0 in known_spatial else math.prod(known_spatial))
    chunk_arg = _resolve_explicit_col_chunk(chunks, vdim)
    eff_budget, eff_policy = _resolve_planner_args(budget, policy)
    batch_cols = resolve_column_slab_size(
        ncol,
        klevin,
        work_dtype.itemsize,
        name="vfe_verints",
        n_fields=1,
        fixed_table_bytes=pinte_arr.size * 8,
        scratch_per_col_bytes=klevin * 8,
        output_state_bytes=0,
        chunk_size=chunk_arg,
        budget=eff_budget,
        policy=eff_policy,
    )
    native_fn = load_native_fn("vfe_verints")

    if _is_lazy_any(pin):
        import dask.array as lazy_da

        pin_d = (
            pin_raw
            if is_dask_array(pin_raw)
            else lazy_da.from_array(np.asarray(pin_raw), chunks=pin_raw.shape)
        )
        if len(pin_d.chunks[v_axis]) > 1:
            pin_d = pin_d.rechunk({v_axis: -1})
        out_chunks = pin_d.chunks[:v_axis] + pin_d.chunks[v_axis + 1 :]
        out_meta = np.empty((0,) * len(spatial_shape), dtype=work_dtype)

        def _map_fn(blk: np.ndarray) -> np.ndarray:
            b_ctx, t_ctx = _enter_planner_ctx(eff_budget, num_threads)
            with b_ctx, t_ctx:
                return _run_verints_block(
                    native_fn,
                    pinte_arr,
                    np.asarray(blk),
                    v_axis,
                    work_dtype,
                    resolved_cfg,
                    batch_cols,
                )

        out_arr: Any = map_blocks_with_context(
            _map_fn,
            pin_d,
            context_num_threads=num_threads,
            context_budget=eff_budget,
            context_policy=eff_policy,
            dtype=work_dtype,
            drop_axis=[v_axis],
            chunks=out_chunks,
            meta=out_meta,
        )
    else:
        b_ctx, t_ctx = _enter_planner_ctx(eff_budget, num_threads)
        with b_ctx, t_ctx:
            out_arr = _run_verints_block(
                native_fn,
                pinte_arr,
                np.asarray(pin_raw),
                v_axis,
                work_dtype,
                resolved_cfg,
                batch_cols,
            )

    if not is_da:
        return out_arr
    return _wrap_da_output(
        pin,
        out_arr,
        drop_vdim=vdim,
        out_name=f"{pin.name}_verints" if pin.name else "verints",
        long_name="Full VFE vertical integral (VERINTS)",
        units=pin.attrs.get("units") if keep_attrs else None,
        keep_attrs=keep_attrs,
        history_entry=_format_vfe_history("fullpos verints", resolved_cfg),
    )
