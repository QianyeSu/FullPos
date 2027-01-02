"""Continuity-equation vertical velocity (``vertical_velocity``) and
zero-3D cross-chunk ``StreamingVerticalVelocityAccumulator``.

Supports pressure coordinates (``omega = -integral div dp``), hybrid/sigma
coordinates (OpenIFS ``GPCTY`` continuity integrating ``div + u.grad(ln ps)``
with optional surface-pressure tendency ``dlnps_dt``), precomputed divergence
or raw horizontal wind ``(u, v)`` + ``grid`` (spectral divergence on
``GaussianGrid`` and finite-volume ``nabla_divergence`` / ``nabla_gradient``
across all 7 FullPos grid families), and ``output = "omega" | "w" | "sigma_dot"``.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

import numpy as np

from .._grid_utils import (
    RegularGridOrient,
    _chunk_slices,
    _resolve_regular_grid_orient,
    _validate_regular_coord_alignment,
)
from .._resource_budget import resolve_slab_chunk_size, scoped_threads
from .._xarray_compat import (
    import_xarray,
    is_dask_array,
    is_dataarray,
    is_dataset,
    is_xarray,
)
from ..grids import GaussianGrid, parse_grid
from ..metadata import append_history, infer_source_grid
from ..operators import _grid_horiz_shape, nabla_divergence, nabla_gradient
from ..spectral import spectral_synthesis, spectral_vordiv
from ._common import (
    align_nd_da_canonical,
    align_surface_da_canonical,
    extract_non_vertical_horiz_dims,
    normalize_pressure_input,
    normalize_surface_pressure_to_pa,
    pressure_to_pa_obj,
)
from ._level_order import hybrid_levels_reversed, pressure_levels_reversed
from ._shape_utils import dim_sizes_equal, shape_has_unknown
from ._stream_dispatch import is_streaming_dataarray, resolve_leading_chunks_arg
from .column_cumsum import _build_cumsum_da_coords, _iter_nd_non_vertical_slices
from .column_integral import (
    _align_matching_da,
    _auto_lead_chunks_for_budget,
    _build_coord_kwargs_for_selection,
    _clean_surface_attrs,
    _detect_vertical_dim,
    _flatten_surface,
    _iter_adaptive_vertical_ranges,
    _leading_chunk_selections,
    _native_col_fn,
    _normalize_da_surface_field,
    _parse_hybrid_coeffs,
    _prepare_surface_field,
    _prod,
    _resolve_coord_kwargs,
    _resolve_da_coord_mode,
    _resolve_eager_streaming_plan,
    _resolve_vertical_streaming_plan,
    _slice_aligned,
    _view_da_strided_3d,
    _view_nd_strided_3d,
)
from .constants import (
    ThermodynamicConstantsLike,
    coerce_constants,
    format_history_with_constants,
)

if TYPE_CHECKING:
    import xarray as xr

_OUTPUT_META: dict[str, tuple[str, str, str]] = {
    "omega": ("omega", "Pa s-1", "vertical velocity (omega)"),
    "w": ("w", "m s-1", "vertical velocity"),
    "sigma_dot": ("sigma_dot", "s-1", "hybrid vertical velocity (d(eta)/dt)"),
}


def _normalize_vvel_output(output: str) -> str:
    norm = str(output).strip().lower().replace("-", "_")
    if norm in {"sigmadot", "etadot", "eta_dot"}:
        norm = "sigma_dot"
    if norm not in _OUTPUT_META:
        raise ValueError(f"output must be 'omega', 'w', or 'sigma_dot', got {output!r}")
    return norm


def _normalize_level_location(level_location: str) -> str:
    norm = str(level_location).strip().lower()
    if norm not in {"full", "half"}:
        raise ValueError(
            f"level_location must be 'full' or 'half', got {level_location!r}"
        )
    return norm


def _resolve_grid_for_vvel(grid: Any, reference_da: Any = None):
    if grid is not None:
        return parse_grid(grid)
    if reference_da is not None and is_dataarray(reference_da):
        try:
            return parse_grid(infer_source_grid(reference_da))
        except Exception as exc:
            raise ValueError(
                "could not infer grid from DataArray; pass grid=..."
            ) from exc
    raise ValueError(
        "grid is required when computing divergence or gradients from (u, v)"
    )


def _resolve_vvel_work_dtype(*arrays: Any) -> np.dtype[Any]:
    for arr in arrays:
        if arr is None:
            continue
        dtype = getattr(arr, "dtype", None)
        if dtype is None:
            dtype = np.asarray(arr).dtype
        if np.dtype(dtype) != np.float32:
            return np.dtype(np.float64)
    return np.dtype(np.float32)


def _find_horiz_axes(
    shape: tuple[int, ...],
    v_axis: int,
    horiz_shape: tuple[int, ...],
) -> tuple[int, ...]:
    ndim = len(shape)
    hndim = len(horiz_shape)
    npoints = _prod(horiz_shape)
    if v_axis < ndim - hndim and shape[-hndim:] == horiz_shape:
        return tuple(range(ndim - hndim, ndim))
    if v_axis < ndim - 1 and shape[-1] == npoints:
        return (ndim - 1,)
    if v_axis >= hndim and shape[v_axis - hndim : v_axis] == horiz_shape:
        return tuple(range(v_axis - hndim, v_axis))
    if v_axis >= 1 and shape[v_axis - 1] == npoints:
        return (v_axis - 1,)
    for start in range(0, ndim - hndim + 1):
        axes = tuple(range(start, start + hndim))
        if v_axis not in axes and shape[start : start + hndim] == horiz_shape:
            return axes
    for ax in range(ndim):
        if ax != v_axis and shape[ax] == npoints:
            return (ax,)
    raise ValueError(
        f"cannot locate horizontal axes for grid shape {horiz_shape} (npoints={npoints}) "
        f"in array shape {shape} with vertical axis {v_axis}"
    )


def _find_horiz_dims_da(
    da: xr.DataArray,
    vdim: str,
    horiz_shape: tuple[int, ...],
    *,
    grid: Any = None,
) -> tuple[str, ...]:
    try:
        hdims, _ = extract_non_vertical_horiz_dims(
            da,
            vdim=vdim,
            expected_shape=horiz_shape,
            grid=grid,
            allow_flat_npoints=True,
        )
        return hdims
    except ValueError:
        pass
    hndim = len(horiz_shape)
    non_v = [str(d) for d in da.dims if str(d) != vdim]
    for start in range(0, len(non_v) - hndim + 1):
        cand = tuple(non_v[start : start + hndim])
        if tuple(da.sizes[d] for d in cand) == horiz_shape:
            return cand
    raise ValueError(
        f"DataArray dims {da.dims} shape {da.shape} do not match grid horizontal shape {horiz_shape}"
    )


def _compute_divergence_from_uv(
    u_arr: np.ndarray,
    v_arr: np.ndarray,
    *,
    grid_obj,
    h_axes: tuple[int, ...],
    ntrunc: int | None,
) -> np.ndarray:
    if isinstance(grid_obj, GaussianGrid):
        axis_arg: int | tuple[int, ...] = h_axes[0] if len(h_axes) == 1 else h_axes
        _vor, div_spec = spectral_vordiv(
            u_arr,
            v_arr,
            grid=grid_obj,
            ntrunc=ntrunc,
            axis=axis_arg,
        )
        # spectral_vordiv collapses h_axes into last dim (-1); spectral_synthesis restores trailing hdims
        div_vals = spectral_synthesis(div_spec, grid=grid_obj, ntrunc=ntrunc, axis=-1)
        expected_hndim = len(_grid_horiz_shape(grid_obj))
        lead_ndim = div_vals.ndim - expected_hndim
        if h_axes != tuple(range(lead_ndim, div_vals.ndim)):
            perm_src = list(range(lead_ndim))
            inv_map: list[int] = []
            # Reinsert synthesized hdims back into original h_axes slots
            out_order = [0] * div_vals.ndim
            h_slot_set = set(h_axes)
            lead_it = iter(perm_src)
            h_it = iter(range(lead_ndim, div_vals.ndim))
            for i in range(div_vals.ndim):
                out_order[i] = next(h_it) if i in h_slot_set else next(lead_it)
            _ = inv_map
            div_vals = np.transpose(div_vals, out_order)
        return div_vals
    if ntrunc is not None:
        raise ValueError(
            f"ntrunc is only valid for GaussianGrid, got {type(grid_obj).__name__}"
        )
    axis_arg = h_axes[0] if len(h_axes) == 1 else h_axes
    return nabla_divergence(u_arr, v_arr, grid=grid_obj, axis=axis_arg)


def _compute_divergence_from_uv_da(
    u_da: xr.DataArray,
    v_da: xr.DataArray,
    *,
    grid_obj,
    vdim: str,
    ntrunc: int | None,
    keep_attrs: bool,
    xr_mod,
) -> xr.DataArray:
    horiz_shape = _grid_horiz_shape(grid_obj)
    hdims = _find_horiz_dims_da(u_da, vdim, horiz_shape, grid=grid_obj)
    _validate_regular_coord_alignment(
        u_da, v_da, hdims, ref_label="u", other_label="v", grid=grid_obj
    )
    if isinstance(grid_obj, GaussianGrid):
        lead_dims = tuple(str(d) for d in u_da.dims if str(d) not in hdims)
        ordered_dims = (*lead_dims, *hdims)
        u_ord = (
            u_da
            if tuple(str(d) for d in u_da.dims) == ordered_dims
            else u_da.transpose(*ordered_dims)
        )
        v_ord = (
            v_da
            if tuple(str(d) for d in v_da.dims) == ordered_dims
            else v_da.transpose(*ordered_dims)
        )
        orient = _resolve_regular_grid_orient(u_ord, hdims, grid_obj)
        h_axes = tuple(range(len(lead_dims), len(ordered_dims)))
        axis_arg: int | tuple[int, ...] = h_axes[0] if len(h_axes) == 1 else h_axes
        u_arr = np.asarray(u_ord.values)
        v_arr = np.asarray(v_ord.values)
        lead_shape = tuple(int(u_ord.sizes[d]) for d in lead_dims)
        caller_hshape = tuple(int(u_ord.sizes[d]) for d in hdims)
        if orient.is_identity:
            _vor, div_spec = spectral_vordiv(
                u_arr,
                v_arr,
                grid=grid_obj,
                ntrunc=ntrunc,
                axis=axis_arg,
            )
            div_vals = spectral_synthesis(
                div_spec, grid=grid_obj, ntrunc=ntrunc, axis=-1
            )
        elif not lead_shape:
            work_dtype = (
                np.dtype(np.float32)
                if (u_arr.dtype == np.float32 and v_arr.dtype == np.float32)
                else np.dtype(np.float64)
            )
            u_in = orient.to_canonical_into(
                u_arr, np.empty(horiz_shape, dtype=work_dtype)
            )
            v_in = orient.to_canonical_into(
                v_arr, np.empty(horiz_shape, dtype=work_dtype)
            )
            _vor, div_spec = spectral_vordiv(
                u_in,
                v_in,
                grid=grid_obj,
                ntrunc=ntrunc,
                axis=axis_arg,
                chunk_size=None,
            )
            div_canon = spectral_synthesis(
                div_spec, grid=grid_obj, ntrunc=ntrunc, axis=-1, chunk_size=None
            )
            div_vals = np.empty(caller_hshape, dtype=div_canon.dtype)
            orient.from_canonical_into(div_canon, div_vals)
        else:
            n_fields = math.prod(lead_shape)
            work_dtype = (
                np.dtype(np.float32)
                if (u_arr.dtype == np.float32 and v_arr.dtype == np.float32)
                else np.dtype(np.float64)
            )
            if n_fields == 0:
                div_vals = np.empty((*lead_shape, *caller_hshape), dtype=work_dtype)
            else:
                slab_k = resolve_slab_chunk_size(
                    n_fields,
                    grid_obj.size,
                    work_dtype.itemsize,
                    n_active_fields=3,
                )
                u_buf = np.empty((slab_k, *horiz_shape), dtype=work_dtype)
                v_buf = np.empty((slab_k, *horiz_shape), dtype=work_dtype)
                div_out: np.ndarray | None = None
                slab_h_axes: int | tuple[int, ...] = (
                    1 if len(horiz_shape) == 1 else (1, 2)
                )
                for start, stop in _chunk_slices(n_fields, slab_k):
                    k = stop - start
                    u_slab = orient.extract_slab_into(
                        u_arr, start, stop, lead_shape=lead_shape, out=u_buf[:k]
                    )
                    v_slab = orient.extract_slab_into(
                        v_arr, start, stop, lead_shape=lead_shape, out=v_buf[:k]
                    )
                    _vor, div_spec = spectral_vordiv(
                        u_slab,
                        v_slab,
                        grid=grid_obj,
                        ntrunc=ntrunc,
                        axis=slab_h_axes,
                        chunk_size=None,
                    )
                    div_canon = spectral_synthesis(
                        div_spec,
                        grid=grid_obj,
                        ntrunc=ntrunc,
                        axis=-1,
                        chunk_size=None,
                    )
                    if div_out is None:
                        div_out = np.empty(
                            (n_fields, *caller_hshape), dtype=div_canon.dtype
                        )
                    orient.from_canonical_into(div_canon, div_out[start:stop])
                assert div_out is not None
                div_vals = div_out.reshape((*lead_shape, *caller_hshape))
        coords = {
            str(k): (c.dims, c.values, dict(c.attrs))
            for k, c in u_ord.coords.items()
            if all(str(cd) in ordered_dims for cd in c.dims)
        }
        attrs = _clean_surface_attrs(u_da.attrs, keep_attrs=keep_attrs)
        attrs["units"] = "s-1"
        attrs["long_name"] = "divergence"
        out_da = xr_mod.DataArray(
            div_vals,
            dims=ordered_dims,
            coords=coords,
            attrs=attrs,
            name="divergence",
        )
        if tuple(str(d) for d in u_da.dims) != ordered_dims:
            out_da = out_da.transpose(*(str(d) for d in u_da.dims))
        return out_da
    if ntrunc is not None:
        raise ValueError(
            f"ntrunc is only valid for GaussianGrid, got {type(grid_obj).__name__}"
        )
    h_axes = tuple(u_da.dims.index(d) for d in hdims)
    axis_arg = h_axes[0] if len(h_axes) == 1 else h_axes
    return nabla_divergence(
        u_da, v_da, grid=grid_obj, axis=axis_arg, keep_attrs=keep_attrs
    )


def _resolve_lnps_gradient(
    ps_field: Any,
    *,
    grid_obj,
    v_axis: int,
    h_axes: tuple[int, ...],
    other_shape: tuple[int, ...],
    work_dtype: np.dtype[Any],
    grad_lnps_cached: tuple[np.ndarray, np.ndarray] | None = None,
    orient: RegularGridOrient | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Horizontal gradient ``(d ln ps / dx, d ln ps / dy)`` in ``work_dtype``."""
    if grad_lnps_cached is not None:
        gx, gy = grad_lnps_cached
        if gx.dtype != work_dtype or gy.dtype != work_dtype:
            gx = np.asarray(gx, dtype=work_dtype)
            gy = np.asarray(gy, dtype=work_dtype)
        return gx, gy
    horiz_shape = _grid_horiz_shape(grid_obj)
    ps_arr = np.asarray(ps_field, dtype=np.float64)
    if ps_arr.ndim == 0 or float(np.nanmax(ps_arr) - np.nanmin(ps_arr)) == 0.0:
        zeros = np.zeros(
            ps_arr.shape if ps_arr.ndim > 0 else horiz_shape, dtype=work_dtype
        )
        return zeros, zeros
    if ps_arr.shape == other_shape:
        ps_h_axes = tuple(ax if ax < v_axis else ax - 1 for ax in h_axes)
    else:
        ps_h_axes = _find_horiz_axes(ps_arr.shape, ps_arr.ndim, horiz_shape)
    if orient is not None and not orient.is_identity:
        lead_axes = tuple(i for i in range(ps_arr.ndim) if i not in ps_h_axes)
        perm = lead_axes + ps_h_axes
        inv_perm = tuple(int(v) for v in np.argsort(perm))
        ps_c = orient.to_canonical(np.transpose(ps_arr, perm))
        tail_axes = tuple(range(len(lead_axes), ps_c.ndim))
        gx_c, gy_c = nabla_gradient(np.log(ps_c), grid=grid_obj, axis=tail_axes)
        gx_64 = np.transpose(orient.from_canonical(gx_c), inv_perm)
        gy_64 = np.transpose(orient.from_canonical(gy_c), inv_perm)
    else:
        axis_arg: int | tuple[int, ...] = (
            ps_h_axes[0] if len(ps_h_axes) == 1 else ps_h_axes
        )
        gx_64, gy_64 = nabla_gradient(np.log(ps_arr), grid=grid_obj, axis=axis_arg)
    return np.asarray(gx_64, dtype=work_dtype), np.asarray(gy_64, dtype=work_dtype)


def _compute_u_grad_lnps(
    u_arr: np.ndarray,
    v_arr: np.ndarray,
    ps_field: Any,
    *,
    grid_obj,
    v_axis: int,
    h_axes: tuple[int, ...],
    grad_lnps_cached: tuple[np.ndarray, np.ndarray] | None = None,
) -> tuple[np.ndarray, tuple[np.ndarray, np.ndarray]]:
    hndim = len(h_axes)
    u_view = np.asarray(u_arr)
    v_view = np.asarray(v_arr)
    work_dtype = _resolve_vvel_work_dtype(u_view, v_view)
    other_shape = u_view.shape[:v_axis] + u_view.shape[v_axis + 1 :]
    gx, gy = _resolve_lnps_gradient(
        ps_field,
        grid_obj=grid_obj,
        v_axis=v_axis,
        h_axes=h_axes,
        other_shape=other_shape,
        work_dtype=work_dtype,
        grad_lnps_cached=grad_lnps_cached,
    )

    if gx.ndim == u_view.ndim - 1:
        gx_b = np.expand_dims(gx, axis=v_axis)
        gy_b = np.expand_dims(gy, axis=v_axis)
    elif gx.ndim == hndim:
        bshape = [1] * u_view.ndim
        for i, ax in enumerate(h_axes):
            bshape[ax] = gx.shape[i]
        gx_b = gx.reshape(bshape)
        gy_b = gy.reshape(bshape)
    else:
        gx_b = gx
        gy_b = gy

    if u_view.dtype != work_dtype:
        u_view = np.asarray(u_view, dtype=work_dtype)
    if v_view.dtype != work_dtype:
        v_view = np.asarray(v_view, dtype=work_dtype)
    u_grad = np.multiply(u_view, gx_b)
    if v_view.ndim >= 2 and v_view.shape[v_axis] > 1 and gy.shape == other_shape:
        buf = np.empty(gy.shape, dtype=work_dtype)
        for lk in range(v_view.shape[v_axis]):
            v_sl = tuple(lk if d == v_axis else slice(None) for d in range(v_view.ndim))
            np.multiply(v_view[v_sl], gy, out=buf)
            u_grad[v_sl] += buf
    else:
        u_grad += np.multiply(v_view, gy_b)
    return u_grad, (gx, gy)


def _grad_lnps_columns(
    ps_field: Any,
    *,
    grid_obj,
    v_axis: int,
    h_axes: tuple[int, ...],
    shape: tuple[int, ...],
    work_dtype: np.dtype[Any],
    orient: RegularGridOrient | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """``(d ln ps / dx, d ln ps / dy)`` as flat ``float64`` per-column vectors.

    Columns follow the non-vertical dimensions of ``shape`` (outer then inner), the same
    order as the flattened surface pressure, so the native kernel can fuse ``u * gx + v * gy``
    without a 3-D ``u_grad_lnps`` array.
    """
    other_shape = shape[:v_axis] + shape[v_axis + 1 :]
    gx, gy = _resolve_lnps_gradient(
        ps_field,
        grid_obj=grid_obj,
        v_axis=v_axis,
        h_axes=h_axes,
        other_shape=other_shape,
        work_dtype=work_dtype,
        orient=orient,
    )
    out: list[np.ndarray] = []
    for g in (gx, gy):
        if g.shape != other_shape:
            if g.ndim == len(h_axes):
                bshape = [1] * len(other_shape)
                for i, ax in enumerate(h_axes):
                    bshape[ax if ax < v_axis else ax - 1] = g.shape[i]
                g = g.reshape(bshape)
            g = np.broadcast_to(g, other_shape)
        out.append(np.ascontiguousarray(g, dtype=np.float64).reshape(-1))
    return out[0], out[1]


def _da_columns(field: Any, ref_da: Any, vdim: str) -> np.ndarray | None:
    """Flatten a DataArray lying on the non-vertical dims of ``ref_da`` to ``float64`` columns.

    Returns ``None`` when ``field`` is not defined on a subset of those dimensions with matching
    sizes (the caller then keeps the unfused path).
    """
    other_dims = tuple(d for d in ref_da.dims if d != vdim)
    if not set(field.dims) <= set(other_dims):
        return None
    if shape_has_unknown(ref_da.shape) or shape_has_unknown(field.shape):
        return None
    if any(not dim_sizes_equal(field.sizes[d], ref_da.sizes[d]) for d in field.dims):
        return None
    ordered = field.transpose(*[d for d in other_dims if d in field.dims])
    shape = tuple(int(ref_da.sizes[d]) if d in field.dims else 1 for d in other_dims)
    full = tuple(int(ref_da.sizes[d]) for d in other_dims)
    vals = np.broadcast_to(np.asarray(ordered.values).reshape(shape), full)
    return np.ascontiguousarray(vals, dtype=np.float64).reshape(-1)


def _single_pass_stream_supported(
    *,
    output: str,
    dlnps_dt: Any,
    p_1d: Any,
    hybrid_reversed: bool = False,
) -> bool:
    """Whether the single-pass accumulator can reproduce the monolithic result.

    The accumulator emits slabs along the physical top-to-bottom column pass,
    which needs ``dlnps_dt`` up front for ``sigma_dot`` and ascending 1-D
    pressure coordinates (hybrid coordinates support both top-down and
    reversed bottom-up ordering natively). Other inputs are routed to the
    column-wise monolithic kernel (NumPy: whole array; xarray: bounded
    leading-dimension chunks), so an explicit ``auto_stream=True`` is honoured
    only when the accumulator can reproduce it.
    """
    _ = hybrid_reversed
    if output == "sigma_dot" and dlnps_dt is None:
        return False
    if p_1d is not None:
        if pressure_levels_reversed(p_1d):
            return False
    return True


def _flip_vvel_3d_inputs(
    div_3d: np.ndarray,
    ug_3d: np.ndarray | None,
    fused_kw: dict[str, Any],
    t_3d: np.ndarray | None,
    q_3d: np.ndarray | None,
) -> tuple[
    np.ndarray, np.ndarray | None, dict[str, Any], np.ndarray | None, np.ndarray | None
]:
    """Reverse vertical axis (axis=1) of 3-D ``(n_outer, nlev, n_inner)`` continuity inputs."""
    div_rev = np.ascontiguousarray(div_3d[:, ::-1, :])
    ug_rev = None if ug_3d is None else np.ascontiguousarray(ug_3d[:, ::-1, :])
    if "u" in fused_kw:
        fused_rev = dict(fused_kw)
        fused_rev["u"] = np.ascontiguousarray(fused_kw["u"][:, ::-1, :])
        fused_rev["v"] = np.ascontiguousarray(fused_kw["v"][:, ::-1, :])
    else:
        fused_rev = fused_kw
    t_rev = None if t_3d is None else np.ascontiguousarray(t_3d[:, ::-1, :])
    q_rev = None if q_3d is None else np.ascontiguousarray(q_3d[:, ::-1, :])
    return div_rev, ug_rev, fused_rev, t_rev, q_rev


def _flatten_surface_dlnps_dt(
    val: Any,
    other_shape: tuple[int, ...],
    ncol: int,
) -> np.ndarray | None:
    if val is None:
        return None
    if is_dataarray(val):
        val = align_surface_da_canonical(val, other_shape)
        raw = np.asarray(val.values, dtype=np.float64)
    else:
        raw = np.asarray(val, dtype=np.float64)
    if raw.ndim == 0:
        return np.full((ncol,), float(raw), dtype=np.float64)
    prep = _prepare_surface_field(raw, other_shape, ncol, "dlnps_dt")
    if isinstance(prep, float):
        return np.full((ncol,), prep, dtype=np.float64)
    return np.ascontiguousarray(prep, dtype=np.float64).reshape(-1)


def vertical_velocity(
    div=None,
    *,
    u=None,
    v=None,
    grid=None,
    ntrunc: int | None = None,
    u_grad_lnps=None,
    dlnps_dt=None,
    temperature=None,
    specific_humidity=None,
    pressure=None,
    half_pressures=None,
    hybrid_coefficients=None,
    surface_pressure=None,
    output: str = "omega",
    level_location: str = "full",
    skipna: bool = False,
    axis: int = -1,
    vertical_dim: str | None = None,
    chunks: dict[str, int] | int | None = None,
    auto_stream: bool | None = None,
    keep_attrs: bool = True,
    constants: ThermodynamicConstantsLike = None,
    num_threads: int | None = None,
):
    """Diagnose vertical velocity (``omega``, ``w``, or ``sigma_dot``) from continuity.

    Integrates horizontal divergence (or computes divergence and surface-pressure
    advection directly from ``(u, v)`` and ``grid``) using FullPos cumulative
    column integration (:func:`column_cumsum` / OpenIFS ``GPCTY`` continuity):

    - Pressure coordinates: ``omega(p) = -integral_0^p div dp``.
    - Hybrid/sigma coordinates: ``omega = (B * p_s * u.grad(ln p_s)) - integral_0^eta div d(p)
      + ...`` following the exact OpenIFS ``GPCTY`` vertical discretization.
    """
    with scoped_threads(num_threads):
        return _vertical_velocity_impl(
            div=div,
            u=u,
            v=v,
            grid=grid,
            ntrunc=ntrunc,
            u_grad_lnps=u_grad_lnps,
            dlnps_dt=dlnps_dt,
            temperature=temperature,
            specific_humidity=specific_humidity,
            pressure=pressure,
            half_pressures=half_pressures,
            hybrid_coefficients=hybrid_coefficients,
            surface_pressure=surface_pressure,
            output=output,
            level_location=level_location,
            skipna=skipna,
            axis=axis,
            vertical_dim=vertical_dim,
            chunks=chunks,
            auto_stream=auto_stream,
            keep_attrs=keep_attrs,
            constants=constants,
        )


def _vertical_velocity_impl(
    div=None,
    *,
    u=None,
    v=None,
    grid=None,
    ntrunc: int | None = None,
    u_grad_lnps=None,
    dlnps_dt=None,
    temperature=None,
    specific_humidity=None,
    pressure=None,
    half_pressures=None,
    hybrid_coefficients=None,
    surface_pressure=None,
    output: str = "omega",
    level_location: str = "full",
    skipna: bool = False,
    axis: int = -1,
    vertical_dim: str | None = None,
    chunks: dict[str, int] | int | None = None,
    auto_stream: bool | None = None,
    keep_attrs: bool = True,
    constants: ThermodynamicConstantsLike = None,
):
    eff_out = _normalize_vvel_output(output)
    eff_loc = _normalize_level_location(level_location)
    tc = coerce_constants(constants)
    out_name, out_units, out_long_name = _OUTPUT_META[eff_out]

    # Unpack Dataset convenience input
    ds_ctx = None
    if is_dataset(div):
        ds_ctx = div
        for cand in ("div", "divergence", "d"):
            if cand in ds_ctx.data_vars:
                div = ds_ctx[cand]
                if u is None and v is None and u_grad_lnps is None and grid is not None:
                    u_ds = next(
                        (ds_ctx[c] for c in ("u", "U", "ua") if c in ds_ctx.data_vars),
                        None,
                    )
                    v_ds = next(
                        (ds_ctx[c] for c in ("v", "V", "va") if c in ds_ctx.data_vars),
                        None,
                    )
                    if u_ds is not None and v_ds is not None:
                        u = u_ds
                        v = v_ds
                break
        else:
            u_ds = (
                None
                if u is not None
                else next(
                    (ds_ctx[c] for c in ("u", "U", "ua") if c in ds_ctx.data_vars), None
                )
            )
            v_ds = (
                None
                if v is not None
                else next(
                    (ds_ctx[c] for c in ("v", "V", "va") if c in ds_ctx.data_vars), None
                )
            )
            if u is None and v is None and u_ds is not None and v_ds is not None:
                u = u_ds
                v = v_ds
                div = None
            else:
                raise KeyError(
                    "Dataset must contain divergence ('div'/'divergence'/'d') or ('u', 'v')"
                )
        if temperature is None:
            for cand in ("temperature", "t", "T", "ta"):
                if cand in ds_ctx.data_vars:
                    temperature = ds_ctx[cand]
                    break
        if specific_humidity is None:
            for cand in ("specific_humidity", "q", "Q", "hus"):
                if cand in ds_ctx.data_vars:
                    specific_humidity = ds_ctx[cand]
                    break
        if u_grad_lnps is None and "u_grad_lnps" in ds_ctx.data_vars:
            u_grad_lnps = ds_ctx["u_grad_lnps"]
        if dlnps_dt is None and "dlnps_dt" in ds_ctx.data_vars:
            dlnps_dt = ds_ctx["dlnps_dt"]

    if div is None and (u is None or v is None):
        raise ValueError("provide either precomputed div or both u and v")

    if is_xarray(div) or is_xarray(u) or is_xarray(v):
        xr_mod = import_xarray()
        if div is None:
            if not is_dataarray(u) or not is_dataarray(v):
                raise TypeError(
                    "u and v must both be xarray.DataArray when using xarray inputs"
                )
            vdim = _detect_vertical_dim(u, vertical_dim)
            grid_obj = _resolve_grid_for_vvel(grid, u)
            ref_da = u
        else:
            if not is_dataarray(div):
                raise TypeError("div must be an xarray.DataArray or NumPy array")
            ref_da = div
            vdim = _detect_vertical_dim(ref_da, vertical_dim)
            grid_obj = None

        coord_mode, ak, bk, ps, p_1d, p_obj, p_vdim = _resolve_da_coord_mode(
            ref_da,
            vertical_dim=vdim,
            pressure=pressure,
            half_pressures=half_pressures,
            hybrid_coefficients=hybrid_coefficients,
            surface_pressure=surface_pressure,
            ds_context=ds_ctx,
            xr_mod=xr_mod,
        )
        if (
            div is not None
            and coord_mode == "hybrid"
            and u_grad_lnps is None
            and u is not None
            and v is not None
        ):
            grid_obj = _resolve_grid_for_vvel(grid, ref_da)

        if div is None:
            v = _align_matching_da(v, u, vdim, "v", xr_mod)
        elif u is not None and v is not None:
            u = _align_matching_da(u, ref_da, vdim, "u", xr_mod)
            v = _align_matching_da(v, ref_da, vdim, "v", xr_mod)

        noncanonical_regular = False
        if grid_obj is not None:
            ref_hdims = _find_horiz_dims_da(
                ref_da, vdim, _grid_horiz_shape(grid_obj), grid=grid_obj
            )
            if is_dataarray(u) and is_dataarray(v):
                _validate_regular_coord_alignment(
                    u, v, ref_hdims, ref_label="u", other_label="v", grid=grid_obj
                )
            if is_dataarray(ps):
                _validate_regular_coord_alignment(
                    ref_da,
                    ps,
                    ref_hdims,
                    ref_label="input",
                    other_label="surface_pressure",
                    grid=grid_obj,
                )
            if is_dataarray(temperature):
                _validate_regular_coord_alignment(
                    ref_da,
                    temperature,
                    ref_hdims,
                    ref_label="input",
                    other_label="temperature",
                    grid=grid_obj,
                )
            noncanonical_regular = not _resolve_regular_grid_orient(
                ref_da, ref_hdims, grid_obj
            ).is_identity

        n_3d_fields = (
            (2 if div is None else 1)
            + int(u_grad_lnps is not None)
            + int(temperature is not None)
            + int(specific_humidity is not None)
        )
        should_stream, v_chunk_explicit, lead_chunks, storage_chunk_levels = (
            _resolve_vertical_streaming_plan(
                ref_da,
                vdim=vdim,
                chunks=chunks,
                auto_stream=auto_stream,
                n_3d_fields=n_3d_fields,
                include_output_3d=True,
            )
        )
        is_rev_hybrid = False
        if coord_mode == "hybrid":
            assert ak is not None and bk is not None
            ps_probe: np.ndarray | None
            if ps is None:
                ps_probe = None
            elif is_dataarray(ps):
                ps_data = getattr(ps, "data", None)
                ps_mag = getattr(ps_data, "magnitude", None)
                ps_is_lazy = (
                    is_streaming_dataarray(ps)
                    or is_dask_array(ps_data)
                    or is_dask_array(ps_mag)
                )
                ps_probe = (
                    None if ps_is_lazy else np.asarray(ps.values, dtype=np.float64)
                )
            elif is_dask_array(ps) or is_dask_array(getattr(ps, "magnitude", None)):
                ps_probe = None
            else:
                ps_probe = np.asarray(ps, dtype=np.float64)
            is_rev_hybrid = hybrid_levels_reversed(ak, bk, ps_probe)

        can_stream = (
            should_stream
            and not noncanonical_regular
            and (coord_mode == "hybrid" or p_1d)
            and _single_pass_stream_supported(
                output=eff_out,
                dlnps_dt=dlnps_dt,
                p_1d=None if coord_mode == "hybrid" else p_obj,
                hybrid_reversed=is_rev_hybrid,
            )
        )
        if is_rev_hybrid and not can_stream:
            assert ak is not None and bk is not None
            ak = ak[::-1].copy()
            bk = bk[::-1].copy()
        need_stream_grid = (div is None) or (
            coord_mode == "hybrid"
            and u_grad_lnps is None
            and u is not None
            and v is not None
        )
        if (
            can_stream
            and need_stream_grid
            and grid_obj is not None
            and lead_chunks is not None
        ):
            hdims = set(
                _find_horiz_dims_da(
                    ref_da, vdim, _grid_horiz_shape(grid_obj), grid=grid_obj
                )
            )
            lead_chunks = {
                k: v for k, v in lead_chunks.items() if k not in hdims
            } or None
        if not can_stream and lead_chunks is None and chunks is not None:
            lead_chunks = resolve_leading_chunks_arg(
                chunks, ref_da.dims, vdim=vdim, label="input"
            )
        if should_stream and not can_stream and lead_chunks is None:
            lead_chunks = _auto_lead_chunks_for_budget(
                ref_da,
                vdim=vdim,
                n_3d_fields=n_3d_fields,
                include_output_3d=True,
                auto_stream=auto_stream,
            )

        if div is None and not can_stream:
            assert u is not None and v is not None and grid_obj is not None
            div_da = _compute_divergence_from_uv_da(
                u,
                v,
                grid_obj=grid_obj,
                vdim=vdim,
                ntrunc=ntrunc,
                keep_attrs=keep_attrs,
                xr_mod=xr_mod,
            )
        else:
            div_da = ref_da

        fused_da: tuple[Any, Any, Any, Any] | None = None
        # Auto-compute u.grad(ln ps) in eager hybrid mode if (u, v) were supplied and u_grad_lnps is None
        if (
            not can_stream
            and coord_mode == "hybrid"
            and u_grad_lnps is None
            and u is not None
            and v is not None
        ):
            assert ps is not None
            if grid_obj is None:
                grid_obj = _resolve_grid_for_vvel(
                    grid, u if is_dataarray(u) else div_da
                )
            ps_da = (
                ps
                if is_dataarray(ps)
                else _normalize_da_surface_field(
                    ps, div_da, vdim, "surface_pressure", xr_mod
                )
            )
            lnps_da = xr_mod.DataArray(
                np.log(np.asarray(ps_da.values, dtype=np.float64)),
                dims=ps_da.dims,
                coords=ps_da.coords,
            )
            horiz_shape = _grid_horiz_shape(grid_obj)
            ps_hdims = _find_horiz_dims_da(lnps_da, vdim, horiz_shape, grid=grid_obj)
            ps_haxes = tuple(lnps_da.dims.index(d) for d in ps_hdims)
            axis_arg: int | tuple[int, ...] = (
                ps_haxes[0] if len(ps_haxes) == 1 else ps_haxes
            )
            gx_da, gy_da = nabla_gradient(
                lnps_da, grid=grid_obj, axis=axis_arg, keep_attrs=False
            )
            ug_dtype = _resolve_vvel_work_dtype(div_da, u, v)
            if ug_dtype == np.float32:
                gx_da = gx_da.astype(np.float32, copy=False)
                gy_da = gy_da.astype(np.float32, copy=False)
            if all(_da_columns(g, div_da, vdim) is not None for g in (gx_da, gy_da)):
                fused_da = (u, v, gx_da, gy_da)
            else:
                u_grad_lnps = u * gx_da + v * gy_da

        ug_da = (
            _align_matching_da(u_grad_lnps, div_da, vdim, "u_grad_lnps", xr_mod)
            if u_grad_lnps is not None
            else None
        )
        dt_da = (
            _normalize_da_surface_field(dlnps_dt, div_da, vdim, "dlnps_dt", xr_mod)
            if dlnps_dt is not None
            else None
        )
        t_da = (
            _align_matching_da(temperature, div_da, vdim, "temperature", xr_mod)
            if temperature is not None
            else None
        )
        q_da = (
            _align_matching_da(
                specific_humidity, div_da, vdim, "specific_humidity", xr_mod
            )
            if specific_humidity is not None
            else None
        )

        out_dtype = _resolve_vvel_work_dtype(
            div_da,
            ug_da,
            t_da,
            q_da,
            *(() if (ug_da is not None or u is None or v is None) else (u, v)),
        )
        out_nlev = div_da.sizes[vdim] + (1 if eff_loc == "half" else 0)
        out_vdim = vdim if eff_loc == "full" else f"{vdim}_half"
        out_dims, out_coords = _build_cumsum_da_coords(
            div_da, vdim, out_vdim, out_nlev, p_1d, p_obj, coord_mode
        )
        out_shape = tuple(
            out_nlev if d == out_vdim else div_da.sizes[d] for d in out_dims
        )
        v_pos = div_da.dims.index(vdim)
        selections = list(
            _leading_chunk_selections(div_da, vertical_dim=vdim, chunks=lead_chunks)
        )
        single_chunk = len(selections) == 1
        out_arr: np.ndarray | None = (
            np.empty(out_shape, dtype=out_dtype)
            if (can_stream or not single_chunk)
            else None
        )
        fn = _native_col_fn("vertical_velocity_continuity")

        for sel in selections:
            sub_div = div_da.isel(sel) if sel else div_da
            if can_stream:
                assert out_arr is not None
                block_v_axis = sub_div.dims.index(vdim)
                ps_sel = _slice_aligned(ps, sel)
                dt_sel = _slice_aligned(dt_da, sel)
                ug_sel = _slice_aligned(ug_da, sel)
                t_sel = _slice_aligned(t_da, sel)
                q_sel = _slice_aligned(q_da, sel)
                need_stream_uv_grad = (
                    div is not None
                    and coord_mode == "hybrid"
                    and ug_sel is None
                    and u is not None
                    and v is not None
                )
                acc_coord_kw: dict[str, Any]
                if coord_mode == "hybrid":
                    acc_coord_kw = {"hybrid_coefficients": (ak, bk)}
                elif coord_mode == "p_half":
                    acc_coord_kw = {
                        "half_pressures": np.asarray(p_obj, dtype=np.float64)
                    }
                else:
                    acc_coord_kw = {"pressure": np.asarray(p_obj, dtype=np.float64)}
                acc = StreamingVerticalVelocityAccumulator(
                    sub_div.shape,
                    axis=block_v_axis,
                    grid=grid_obj if (div is None or need_stream_uv_grad) else None,
                    ntrunc=ntrunc,
                    dlnps_dt=dt_sel,
                    **acc_coord_kw,
                    surface_pressure=ps_sel,
                    output=eff_out,
                    level_location=eff_loc,
                    skipna=bool(skipna),
                    dtype=out_dtype,
                    constants=tc,
                )
                need_sub_uv = (
                    (div is None or need_stream_uv_grad)
                    and u is not None
                    and v is not None
                )
                sub_u = (u.isel(sel) if sel else u) if need_sub_uv else None
                sub_v = (v.isel(sel) if sel else v) if need_sub_uv else None
                out_view = (
                    out_arr
                    if single_chunk
                    else out_arr[
                        tuple(sel.get(str(d), slice(None)) for d in div_da.dims)
                    ]
                )
                stream_dir = "bottom_up" if is_rev_hybrid else "top_down"
                v_cursor = out_nlev if is_rev_hybrid else 0
                for k_start, k_stop in _iter_adaptive_vertical_ranges(
                    acc,
                    nlev=int(sub_div.sizes[vdim]),
                    direction=stream_dir,
                    explicit_chunk_levels=v_chunk_explicit,
                    storage_chunk_levels=storage_chunk_levels,
                ):
                    vslice = {vdim: slice(k_start, k_stop)}
                    ug_c = ug_sel.isel(vslice) if ug_sel is not None else None
                    t_c = t_sel.isel(vslice) if t_sel is not None else None
                    q_c = q_sel.isel(vslice) if q_sel is not None else None
                    if div is None:
                        assert sub_u is not None and sub_v is not None
                        piece = acc.update(
                            u_chunk=sub_u.isel(vslice),
                            v_chunk=sub_v.isel(vslice),
                            u_grad_lnps_chunk=ug_c,
                            temperature_chunk=t_c,
                            specific_humidity_chunk=q_c,
                            k_start=k_start,
                            k_stop=k_stop,
                        )
                    else:
                        piece = acc.update(
                            sub_div.isel(vslice),
                            u_chunk=sub_u.isel(vslice)
                            if (need_stream_uv_grad and sub_u is not None)
                            else None,
                            v_chunk=sub_v.isel(vslice)
                            if (need_stream_uv_grad and sub_v is not None)
                            else None,
                            u_grad_lnps_chunk=ug_c,
                            temperature_chunk=t_c,
                            specific_humidity_chunk=q_c,
                            k_start=k_start,
                            k_stop=k_stop,
                        )
                    p_len = int(piece.shape[block_v_axis])
                    if stream_dir == "top_down":
                        v_slice = slice(v_cursor, v_cursor + p_len)
                        v_cursor += p_len
                    else:
                        v_slice = slice(v_cursor - p_len, v_cursor)
                        v_cursor -= p_len
                    out_sl = tuple(
                        v_slice if i == block_v_axis else slice(None)
                        for i in range(out_view.ndim)
                    )
                    np.copyto(out_view[out_sl], piece)
                continue

            div_3d, outer_s, inner_s = _view_da_strided_3d(sub_div, vdim, out_dtype)
            ncol = _prod(outer_s) * _prod(inner_s)
            ug_3d = (
                _view_da_strided_3d(_slice_aligned(ug_da, sel), vdim, out_dtype)[0]
                if ug_da is not None
                else None
            )
            fused_kw: dict[str, Any] = {}
            if fused_da is not None:
                f_u, f_v, f_gx, f_gy = fused_da
                f_u = _align_matching_da(f_u, div_da, vdim, "u", xr_mod)
                f_v = _align_matching_da(f_v, div_da, vdim, "v", xr_mod)
                sel_h = {d: i for d, i in sel.items() if d in f_gx.dims}
                gx_sub = f_gx.isel(sel_h) if sel_h else f_gx
                gy_sub = f_gy.isel(sel_h) if sel_h else f_gy
                gx_cols = _da_columns(gx_sub, sub_div, vdim)
                gy_cols = _da_columns(gy_sub, sub_div, vdim)
                assert gx_cols is not None and gy_cols is not None
                fused_kw = {
                    "u": _view_da_strided_3d(_slice_aligned(f_u, sel), vdim, out_dtype)[
                        0
                    ],
                    "v": _view_da_strided_3d(_slice_aligned(f_v, sel), vdim, out_dtype)[
                        0
                    ],
                    "grad_lnps_x": gx_cols,
                    "grad_lnps_y": gy_cols,
                }
            t_3d = (
                _view_da_strided_3d(_slice_aligned(t_da, sel), vdim, out_dtype)[0]
                if t_da is not None
                else None
            )
            q_3d = (
                _view_da_strided_3d(_slice_aligned(q_da, sel), vdim, out_dtype)[0]
                if q_da is not None
                else None
            )
            dt_sel = _slice_aligned(dt_da, sel)
            dt_flat = _flatten_surface(dt_sel)
            if isinstance(dt_flat, float):
                dt_flat = np.full((ncol,), dt_flat, dtype=np.float64)

            coord_kw = _build_coord_kwargs_for_selection(
                coord_mode,
                ak,
                bk,
                ps,
                p_1d,
                p_obj,
                p_vdim,
                sel,
            )
            if is_rev_hybrid:
                div_3d, ug_3d, fused_kw, t_3d, q_3d = _flip_vvel_3d_inputs(
                    div_3d, ug_3d, fused_kw, t_3d, q_3d
                )
            res = fn(
                div_3d,
                u_grad_lnps=ug_3d,
                **fused_kw,
                dlnps_dt=dt_flat,
                temperature=t_3d,
                specific_humidity=q_3d,
                **coord_kw,
                output=eff_out,
                level_location=eff_loc,
                skipna=bool(skipna),
                constants=tc,
            )
            res_nd: np.ndarray = np.asarray(res, dtype=out_dtype).reshape(
                outer_s + (out_nlev,) + inner_s
            )
            if is_rev_hybrid:
                res_nd = np.ascontiguousarray(np.flip(res_nd, axis=len(outer_s)))
            moved = (
                res_nd
                if len(outer_s) == v_pos
                else np.moveaxis(res_nd, len(outer_s), v_pos)
            )
            if single_chunk:
                out_arr = moved
            else:
                assert out_arr is not None
                out_view = out_arr[
                    tuple(sel.get(str(d), slice(None)) for d in div_da.dims)
                ]
                np.copyto(out_view, moved)

        assert out_arr is not None

        hist = format_history_with_constants(
            f"fullpos vertical_velocity output={eff_out} level_location={eff_loc} skipna={bool(skipna)}",
            tc,
        )
        attrs = _clean_surface_attrs(div_da.attrs, keep_attrs=keep_attrs)
        attrs["vertical_backend"] = "FULLPOS"
        attrs["units"] = out_units
        attrs["long_name"] = out_long_name
        if keep_attrs:
            attrs = append_history(attrs, hist)
        return xr_mod.DataArray(
            out_arr,
            dims=out_dims,
            coords=out_coords,
            attrs=attrs,
            name=out_name,
        )

    # NumPy path
    surface_pressure = normalize_surface_pressure_to_pa(
        surface_pressure, allow_lnsp=True, update_attrs=True
    )
    grid_obj = parse_grid(grid) if grid is not None else None
    if div is None:
        if grid_obj is None:
            raise ValueError("grid is required when computing divergence from (u, v)")
        u_arr = np.asarray(u)
        v_arr = np.asarray(v)
        if u_arr.shape != v_arr.shape:
            raise ValueError(f"u shape {u_arr.shape} must match v shape {v_arr.shape}")
        base_arr = u_arr
        base_dtype = _resolve_vvel_work_dtype(
            u_arr, v_arr, u_grad_lnps, temperature, specific_humidity
        )
    else:
        div_arr = np.asarray(div)
        base_arr = div_arr
        base_dtype = _resolve_vvel_work_dtype(
            div_arr,
            u_grad_lnps,
            temperature,
            specific_humidity,
            *(
                (u, v)
                if (u_grad_lnps is None and u is not None and v is not None)
                else ()
            ),
        )
    if base_arr.ndim == 0:
        raise ValueError("input array must be at least 1D")
    norm_axis = axis + base_arr.ndim if axis < 0 else axis
    if norm_axis < 0 or norm_axis >= base_arr.ndim:
        raise ValueError(
            f"axis {axis} is out of bounds for array of dimension {base_arr.ndim}"
        )

    n_3d_fields_np = (
        (2 if div is None else 1)
        + int(u_grad_lnps is not None)
        + int(temperature is not None)
        + int(specific_humidity is not None)
    )
    should_stream, v_chunk_explicit = _resolve_eager_streaming_plan(
        base_arr.shape,
        axis=norm_axis,
        itemsize=base_dtype.itemsize,
        chunks=chunks,
        auto_stream=auto_stream,
        n_3d_fields=n_3d_fields_np,
        include_output_3d=True,
    )
    if should_stream:
        streamed = _stream_vertical_velocity(
            div=None if div is None else div_arr,
            u=u_arr if div is None else u,
            v=v_arr if div is None else v,
            grid_obj=grid_obj,
            ntrunc=ntrunc,
            u_grad_lnps=u_grad_lnps,
            dlnps_dt=dlnps_dt,
            temperature=temperature,
            specific_humidity=specific_humidity,
            pressure=pressure,
            half_pressures=half_pressures,
            hybrid_coefficients=hybrid_coefficients,
            surface_pressure=surface_pressure,
            output=eff_out,
            level_location=eff_loc,
            skipna=skipna,
            norm_axis=norm_axis,
            work_dtype=base_dtype,
            v_chunk_explicit=v_chunk_explicit,
            constants=tc,
        )
        if streamed is not None:
            return streamed

    fused_src: tuple[np.ndarray, np.ndarray, int, tuple[int, ...]] | None = None
    if div is None:
        assert grid_obj is not None
        h_axes = _find_horiz_axes(u_arr.shape, norm_axis, _grid_horiz_shape(grid_obj))
        div_arr = _compute_divergence_from_uv(
            u_arr, v_arr, grid_obj=grid_obj, h_axes=h_axes, ntrunc=ntrunc
        )
        if (
            u_grad_lnps is None
            and hybrid_coefficients is not None
            and surface_pressure is not None
        ):
            fused_src = (u_arr, v_arr, norm_axis, h_axes)
    else:
        if (
            u_grad_lnps is None
            and u is not None
            and v is not None
            and grid_obj is not None
            and hybrid_coefficients is not None
            and surface_pressure is not None
        ):
            u_arr = np.asarray(u)
            v_arr = np.asarray(v)
            norm_v = axis + u_arr.ndim if axis < 0 else axis
            h_axes = _find_horiz_axes(u_arr.shape, norm_v, _grid_horiz_shape(grid_obj))
            fused_src = (u_arr, v_arr, norm_v, h_axes)

    work_dtype = _resolve_vvel_work_dtype(
        div_arr,
        *(() if fused_src is None else (fused_src[0], fused_src[1])),
        u_grad_lnps,
        temperature,
        specific_humidity,
    )
    div_3d, outer_shape, inner_shape, norm_axis = _view_nd_strided_3d(
        div_arr, axis, work_dtype
    )
    nlev = div_3d.shape[1]
    other_shape = outer_shape + inner_shape
    ncol = _prod(outer_shape) * _prod(inner_shape)

    def _align_matching(arr_like, label: str):
        if arr_like is None:
            return None
        a = np.asarray(arr_like)
        if a.shape != div_arr.shape:
            raise ValueError(
                f"{label} shape {a.shape} must match div shape {div_arr.shape}"
            )
        return _view_nd_strided_3d(a, norm_axis, work_dtype)[0]

    ug_3d = _align_matching(u_grad_lnps, "u_grad_lnps")
    fused_kw = {}
    if fused_src is not None:
        f_u, f_v, f_axis, f_haxes = fused_src
        if f_u.shape != div_arr.shape or f_v.shape != div_arr.shape:
            raise ValueError(
                f"u/v shape {f_u.shape} must match div shape {div_arr.shape}"
            )
        gx_cols, gy_cols = _grad_lnps_columns(
            surface_pressure,
            grid_obj=grid_obj,
            v_axis=f_axis,
            h_axes=f_haxes,
            shape=f_u.shape,
            work_dtype=work_dtype,
        )
        fused_kw = {
            "u": _view_nd_strided_3d(f_u, norm_axis, work_dtype)[0],
            "v": _view_nd_strided_3d(f_v, norm_axis, work_dtype)[0],
            "grad_lnps_x": gx_cols,
            "grad_lnps_y": gy_cols,
        }
    t_3d = _align_matching(temperature, "temperature")
    q_3d = _align_matching(specific_humidity, "specific_humidity")
    dt_flat = _flatten_surface_dlnps_dt(dlnps_dt, other_shape, ncol)

    coord_kw, _, _ = _resolve_coord_kwargs(
        pressure=pressure,
        half_pressures=half_pressures,
        hybrid_coefficients=hybrid_coefficients,
        surface_pressure=surface_pressure,
        p_top=None,
        p_bottom=None,
        outer_shape=outer_shape,
        inner_shape=inner_shape,
        norm_axis=norm_axis,
        nlev=nlev,
    )
    is_rev_hybrid_np = False
    if "ak" in coord_kw and "bk" in coord_kw:
        is_rev_hybrid_np = hybrid_levels_reversed(
            coord_kw["ak"], coord_kw["bk"], coord_kw.get("ps")
        )
        if is_rev_hybrid_np:
            coord_kw["ak"] = coord_kw["ak"][::-1].copy()
            coord_kw["bk"] = coord_kw["bk"][::-1].copy()
            div_3d, ug_3d, fused_kw, t_3d, q_3d = _flip_vvel_3d_inputs(
                div_3d, ug_3d, fused_kw, t_3d, q_3d
            )
    out = _native_col_fn("vertical_velocity_continuity")(
        div_3d,
        u_grad_lnps=ug_3d,
        **fused_kw,
        dlnps_dt=dt_flat,
        temperature=t_3d,
        specific_humidity=q_3d,
        **coord_kw,
        output=eff_out,
        level_location=eff_loc,
        skipna=bool(skipna),
        constants=tc,
    )
    out_nlev = nlev + 1 if eff_loc == "half" else nlev
    out_arr_np: np.ndarray = np.asarray(out).reshape(
        outer_shape + (out_nlev,) + inner_shape
    )
    if is_rev_hybrid_np:
        out_arr_np = np.ascontiguousarray(np.flip(out_arr_np, axis=len(outer_shape)))
    return out_arr_np


def _stream_vertical_velocity(
    *,
    div: np.ndarray | None,
    u: Any,
    v: Any,
    grid_obj: Any,
    ntrunc: int | None,
    u_grad_lnps: Any,
    dlnps_dt: Any,
    temperature: Any,
    specific_humidity: Any,
    pressure: Any,
    half_pressures: Any,
    hybrid_coefficients: Any,
    surface_pressure: Any,
    output: str,
    level_location: str,
    skipna: bool,
    norm_axis: int,
    work_dtype: np.dtype,
    v_chunk_explicit: int | None,
    constants: Any,
) -> np.ndarray | None:
    """Stream NumPy ``vertical_velocity`` over vertical slabs (or columns for N-D p)."""
    base_arr = np.asarray(u) if div is None else div
    base_shape = base_arr.shape
    outer_shape = base_shape[:norm_axis]
    nlev = int(base_shape[norm_axis])
    inner_shape = base_shape[norm_axis + 1 :]
    other_shape = outer_shape + inner_shape
    out_nlev = nlev + 1 if level_location == "half" else nlev
    out_shape = outer_shape + (out_nlev,) + inner_shape

    mode_count = sum(
        x is not None for x in (pressure, half_pressures, hybrid_coefficients)
    )
    if mode_count != 1:
        raise ValueError(
            "specify exactly one of pressure, half_pressures, or hybrid_coefficients"
        )
    surface_pressure = align_surface_da_canonical(
        normalize_surface_pressure_to_pa(
            surface_pressure, allow_lnsp=True, update_attrs=True
        ),
        other_shape,
        grid=grid_obj,
    )
    dlnps_dt = align_surface_da_canonical(dlnps_dt, other_shape, grid=grid_obj)
    p_is_nd = False
    p_raw: Any = None
    if hybrid_coefficients is None:
        p_norm = normalize_pressure_input(
            half_pressures if half_pressures is not None else pressure
        )
        p_raw = p_norm if is_dataarray(p_norm) else np.asarray(p_norm)
        p_is_nd = p_raw.ndim > 1

    def _validate_opt_nd(arr_like: Any, label: str) -> np.ndarray | None:
        if arr_like is None:
            return None
        aligned = align_nd_da_canonical(
            arr_like,
            other_shape=other_shape,
            norm_axis=norm_axis,
            expected_v_size=nlev,
            grid=grid_obj,
        )
        a = np.asarray(aligned.values if is_dataarray(aligned) else aligned)
        if a.shape != base_shape:
            raise ValueError(
                f"{label} shape {a.shape} must match div shape {base_shape}"
            )
        return a

    ug_arr = _validate_opt_nd(u_grad_lnps, "u_grad_lnps")
    t_arr = _validate_opt_nd(temperature, "temperature")
    q_arr = _validate_opt_nd(specific_humidity, "specific_humidity")

    if not p_is_nd:
        is_rev_hybrid_s = False
        if hybrid_coefficients is not None:
            ak_s, bk_s = _parse_hybrid_coeffs(hybrid_coefficients)
            ps_probe_s: np.ndarray | None
            if surface_pressure is None:
                ps_probe_s = None
            elif is_dataarray(surface_pressure):
                ps_s_data = getattr(surface_pressure, "data", None)
                ps_s_mag = getattr(ps_s_data, "magnitude", None)
                ps_s_lazy = (
                    is_streaming_dataarray(surface_pressure)
                    or is_dask_array(ps_s_data)
                    or is_dask_array(ps_s_mag)
                )
                ps_probe_s = (
                    None
                    if ps_s_lazy
                    else np.asarray(surface_pressure.values, dtype=np.float64)
                )
            elif is_dask_array(surface_pressure) or is_dask_array(
                getattr(surface_pressure, "magnitude", None)
            ):
                ps_probe_s = None
            else:
                ps_probe_s = np.asarray(surface_pressure, dtype=np.float64)
            is_rev_hybrid_s = hybrid_levels_reversed(ak_s, bk_s, ps_probe_s)
        if not _single_pass_stream_supported(
            output=output,
            dlnps_dt=dlnps_dt,
            p_1d=None if hybrid_coefficients is not None else p_raw,
            hybrid_reversed=is_rev_hybrid_s,
        ):
            return None
        need_uv_grad = (
            div is not None
            and hybrid_coefficients is not None
            and surface_pressure is not None
            and ug_arr is None
            and u is not None
            and v is not None
            and grid_obj is not None
        )
        u_np = (
            np.asarray(u)
            if div is None
            else (_validate_opt_nd(u, "u") if need_uv_grad else None)
        )
        v_np = (
            np.asarray(v)
            if div is None
            else (_validate_opt_nd(v, "v") if need_uv_grad else None)
        )
        acc = StreamingVerticalVelocityAccumulator(
            base_shape,
            axis=norm_axis,
            grid=grid_obj if (div is None or need_uv_grad) else None,
            ntrunc=ntrunc,
            pressure=p_raw
            if (hybrid_coefficients is None and half_pressures is None)
            else pressure,
            half_pressures=p_raw
            if (hybrid_coefficients is None and half_pressures is not None)
            else half_pressures,
            hybrid_coefficients=hybrid_coefficients,
            surface_pressure=surface_pressure,
            dlnps_dt=dlnps_dt,
            output=output,
            level_location=level_location,
            skipna=skipna,
            dtype=work_dtype,
            constants=constants,
        )
        out_arr = np.empty(out_shape, dtype=work_dtype)
        stream_dir_np = "bottom_up" if is_rev_hybrid_s else "top_down"
        v_cursor = out_nlev if is_rev_hybrid_s else 0
        for k_start, k_stop in _iter_adaptive_vertical_ranges(
            acc,
            nlev=nlev,
            direction=stream_dir_np,
            explicit_chunk_levels=v_chunk_explicit,
        ):
            v_sl = (slice(None),) * norm_axis + (slice(k_start, k_stop),)
            ug_c = ug_arr[v_sl] if ug_arr is not None else None
            t_c = t_arr[v_sl] if t_arr is not None else None
            q_c = q_arr[v_sl] if q_arr is not None else None
            if div is None:
                assert u_np is not None and v_np is not None
                piece = acc.update(
                    u_chunk=u_np[v_sl],
                    v_chunk=v_np[v_sl],
                    u_grad_lnps_chunk=ug_c,
                    temperature_chunk=t_c,
                    specific_humidity_chunk=q_c,
                    k_start=k_start,
                    k_stop=k_stop,
                )
            else:
                piece = acc.update(
                    div[v_sl],
                    u_chunk=u_np[v_sl] if (need_uv_grad and u_np is not None) else None,
                    v_chunk=v_np[v_sl] if (need_uv_grad and v_np is not None) else None,
                    u_grad_lnps_chunk=ug_c,
                    temperature_chunk=t_c,
                    specific_humidity_chunk=q_c,
                    k_start=k_start,
                    k_stop=k_stop,
                )
            p_len = int(piece.shape[norm_axis])
            if stream_dir_np == "top_down":
                v_slice = slice(v_cursor, v_cursor + p_len)
                v_cursor += p_len
            else:
                v_slice = slice(v_cursor - p_len, v_cursor)
                v_cursor -= p_len
            out_sl = tuple(
                v_slice if i == norm_axis else slice(None) for i in range(out_arr.ndim)
            )
            np.copyto(out_arr[out_sl], piece)
        return out_arr

    if div is None:
        return None

    is_half = half_pressures is not None
    expected_p = nlev + 1 if is_half else nlev
    p_name = "half_pressures" if is_half else "pressure"
    p_arr = align_nd_da_canonical(
        p_raw,
        other_shape=other_shape,
        norm_axis=norm_axis,
        expected_v_size=expected_p,
        grid=grid_obj,
    )
    if p_arr.ndim != base_arr.ndim:
        raise ValueError(
            f"{p_name} must be 1D or have the same ndim ({base_arr.ndim}) as values, got {p_arr.ndim}D"
        )
    p_other = tuple(s for i, s in enumerate(p_arr.shape) if i != norm_axis)
    if p_other != other_shape:
        raise ValueError(
            f"{p_name} non-vertical shape {p_other} must match values non-vertical shape {other_shape}"
        )
    if p_arr.shape[norm_axis] != expected_p:
        raise ValueError(
            f"{p_name} axis {norm_axis} size {p_arr.shape[norm_axis]} must equal {expected_p}"
        )

    def _slice_surf(val: Any, sl_nd: tuple[slice, ...], label: str) -> Any:
        if val is None or np.ndim(val) == 0:
            return val
        aligned = align_surface_da_canonical(val, other_shape, grid=grid_obj)
        s_arr = np.asarray(aligned.values if is_dataarray(aligned) else aligned)
        if s_arr.shape != other_shape:
            raise ValueError(
                f"{label} shape {s_arr.shape} must match non-vertical shape {other_shape}"
            )
        sl_other = sl_nd[:norm_axis] + sl_nd[norm_axis + 1 :]
        return s_arr[sl_other]

    n_fields = (
        2 + int(ug_arr is not None) + int(t_arr is not None) + int(q_arr is not None)
    )
    bytes_per_col = max(1, nlev * work_dtype.itemsize * n_fields)
    slices = _iter_nd_non_vertical_slices(base_shape, norm_axis, bytes_per_col)
    if len(slices) == 1:
        return None

    out_arr = np.empty(out_shape, dtype=work_dtype)
    fn = _native_col_fn("vertical_velocity_continuity")
    for sl_nd in slices:
        sub_3d, s_outer, s_inner, _ = _view_nd_strided_3d(
            div[sl_nd], norm_axis, work_dtype
        )
        s_other = s_outer + s_inner
        s_ncol = _prod(s_other)
        p_sub = np.asarray(p_arr[sl_nd])
        ug_3d = (
            None
            if ug_arr is None
            else _view_nd_strided_3d(ug_arr[sl_nd], norm_axis, work_dtype)[0]
        )
        t_3d = (
            None
            if t_arr is None
            else _view_nd_strided_3d(t_arr[sl_nd], norm_axis, work_dtype)[0]
        )
        q_3d = (
            None
            if q_arr is None
            else _view_nd_strided_3d(q_arr[sl_nd], norm_axis, work_dtype)[0]
        )
        dt_flat = _flatten_surface_dlnps_dt(
            _slice_surf(dlnps_dt, sl_nd, "dlnps_dt"), s_other, s_ncol
        )
        coord_kw, _, _ = _resolve_coord_kwargs(
            pressure=None if is_half else p_sub,
            half_pressures=p_sub if is_half else None,
            hybrid_coefficients=None,
            surface_pressure=_slice_surf(surface_pressure, sl_nd, "surface_pressure"),
            p_top=None,
            p_bottom=None,
            outer_shape=s_outer,
            inner_shape=s_inner,
            norm_axis=norm_axis,
            nlev=nlev,
        )
        res = fn(
            sub_3d,
            u_grad_lnps=ug_3d,
            dlnps_dt=dt_flat,
            temperature=t_3d,
            specific_humidity=q_3d,
            **coord_kw,
            output=output,
            level_location=level_location,
            skipna=bool(skipna),
            constants=constants,
        )
        out_arr[sl_nd] = np.asarray(res, dtype=work_dtype).reshape(
            s_outer + (out_nlev,) + s_inner
        )
    return out_arr


class StreamingVerticalVelocityAccumulator:
    """Zero-3D cross-chunk continuity vertical velocity accumulator.

    Streams top-down across contiguous vertical chunks ``[k_start, k_stop)``
    of either precomputed divergence ``div_chunk`` or raw ``(u_chunk, v_chunk)``.
    """

    def __init__(
        self,
        shape: tuple[int, ...],
        *,
        axis: int = -1,
        grid=None,
        ntrunc: int | None = None,
        pressure=None,
        half_pressures=None,
        hybrid_coefficients=None,
        surface_pressure=None,
        dlnps_dt=None,
        output: str = "omega",
        level_location: str = "full",
        skipna: bool = False,
        dtype: Any = np.float64,
        constants: ThermodynamicConstantsLike = None,
    ) -> None:
        shape_t = tuple(int(s) for s in shape)
        ndim = len(shape_t)
        if ndim == 0:
            raise ValueError("shape must have at least 1 dimension")
        norm_axis = axis + ndim if axis < 0 else axis
        if norm_axis < 0 or norm_axis >= ndim:
            raise ValueError(f"axis {axis} out of bounds for {ndim}D shape {shape_t}")

        self._shape = shape_t
        self._axis = norm_axis
        self._outer_shape = shape_t[:norm_axis]
        self._nlev = shape_t[norm_axis]
        self._inner_shape = shape_t[norm_axis + 1 :]
        self._n_outer = _prod(self._outer_shape)
        self._n_inner = _prod(self._inner_shape)
        self._was_1d = ndim == 1
        self._output = _normalize_vvel_output(output)
        self._level_location = _normalize_level_location(level_location)
        self._skipna = bool(skipna)
        self._dtype = np.dtype(dtype)
        if self._dtype not in (np.dtype(np.float32), np.dtype(np.float64)):
            raise ValueError(f"dtype must be float32 or float64, got {self._dtype}")
        self._constants = coerce_constants(constants)
        self._grid = parse_grid(grid) if grid is not None else None
        self._ntrunc = ntrunc
        self._h_axes = (
            _find_horiz_axes(shape_t, norm_axis, _grid_horiz_shape(self._grid))
            if self._grid is not None
            else None
        )
        self._is_hybrid = hybrid_coefficients is not None
        self._lnps_grad_cached: tuple[np.ndarray, np.ndarray] | None = None
        self._lnps_grad_orient: RegularGridOrient | None = None
        self._ps_orient: RegularGridOrient | None = None

        other_shape = self._outer_shape + self._inner_shape
        ncol = self._n_outer * self._n_inner

        def _unwrap(v):
            if v is not None and is_dataarray(v):
                v = align_surface_da_canonical(v, other_shape, grid=self._grid)
                return np.asarray(v.values)
            return v

        def _unwrap_coord(v):
            if v is not None and is_dataarray(v):
                return pressure_to_pa_obj(
                    v, dim_name=str(v.dims[0]) if v.ndim == 1 else None
                )
            return v

        sp_norm = normalize_surface_pressure_to_pa(
            surface_pressure, allow_lnsp=True, update_attrs=True
        )
        if (
            sp_norm is not None
            and is_dataarray(sp_norm)
            and self._grid is not None
            and self._h_axes is not None
        ):
            sp_aligned = align_surface_da_canonical(
                sp_norm, other_shape, grid=self._grid
            )
            horiz_shape = _grid_horiz_shape(self._grid)
            ps_h_axes = (
                tuple(ax if ax < self._axis else ax - 1 for ax in self._h_axes)
                if sp_aligned.shape == other_shape
                else _find_horiz_axes(sp_aligned.shape, sp_aligned.ndim, horiz_shape)
            )
            if len(ps_h_axes) == 2:
                ps_hdims = tuple(str(sp_aligned.dims[ax]) for ax in ps_h_axes)
                self._ps_orient = _resolve_regular_grid_orient(
                    sp_aligned, ps_hdims, self._grid
                )
            sp_val: Any = np.asarray(sp_aligned.values)
        else:
            sp_val = _unwrap(sp_norm)
        self._ps_raw = None if sp_val is None else np.asarray(sp_val, dtype=np.float64)
        dt_val = _unwrap(dlnps_dt)
        p_val = _unwrap_coord(pressure)
        ph_val = _unwrap_coord(half_pressures)

        mode_count = sum(x is not None for x in (p_val, ph_val, hybrid_coefficients))
        if mode_count != 1:
            raise ValueError(
                "specify exactly one of pressure, half_pressures, or hybrid_coefficients"
            )
        ps_arg = _prepare_surface_field(sp_val, other_shape, ncol, "surface_pressure")
        dt_arg = _flatten_surface_dlnps_dt(dt_val, other_shape, ncol)

        coord_kw: dict[str, Any]
        if hybrid_coefficients is not None:
            if ps_arg is None:
                raise ValueError(
                    "surface_pressure is required when hybrid_coefficients is provided"
                )
            ak, bk = _parse_hybrid_coeffs(hybrid_coefficients)
            coord_kw = {"ak": ak, "bk": bk, "ps": ps_arg}
        elif ph_val is not None:
            p_raw = np.asarray(ph_val, dtype=np.float64)
            if p_raw.ndim != 1:
                raise ValueError(
                    f"half_pressures must be 1D for StreamingVerticalVelocityAccumulator, got {p_raw.ndim}D shape {p_raw.shape}"
                )
            if p_raw.size != self._nlev + 1:
                raise ValueError(
                    f"half_pressures length {p_raw.size} must equal nlev + 1 ({self._nlev + 1})"
                )
            coord_kw = {
                "p_half": np.ascontiguousarray(p_raw, dtype=np.float64),
                "ps": ps_arg,
            }
        else:
            p_raw = np.asarray(p_val, dtype=np.float64)
            if p_raw.ndim != 1:
                raise ValueError(
                    f"pressure must be 1D for StreamingVerticalVelocityAccumulator, got {p_raw.ndim}D shape {p_raw.shape}"
                )
            if p_raw.size != self._nlev:
                raise ValueError(
                    f"pressure length {p_raw.size} must equal nlev ({self._nlev})"
                )
            coord_kw = {
                "p_full": np.ascontiguousarray(p_raw, dtype=np.float64),
                "ps": ps_arg,
            }

        rs_cls = _native_col_fn("StreamingVerticalVelocityAccumulator")
        self._native = rs_cls(
            self._n_outer,
            self._nlev,
            self._n_inner,
            **coord_kw,
            dlnps_dt=dt_arg,
            output=self._output,
            level_location=self._level_location,
            skipna=self._skipna,
            dtype=self._dtype.name,
            is_3d=True,
            constants=self._constants,
        )

    def estimate_memory_bytes(self, chunk_levels: int = 1) -> dict[str, int]:
        """Return pre-flight memory footprint breakdown [bytes] for ``chunk_levels``."""
        return dict(self._native.estimate_memory_bytes(int(chunk_levels)))

    def _to_chunk_3d(
        self,
        arr_like,
        label: str,
        expected_levels: int | None = None,
        *,
        dtype: np.dtype | None = None,
    ) -> tuple[np.ndarray, int]:
        eff_dtype = self._dtype if dtype is None else dtype
        raw = arr_like.values if is_dataarray(arr_like) else np.asarray(arr_like)
        arr = (
            raw
            if (raw.dtype == eff_dtype and raw.flags.c_contiguous)
            else np.ascontiguousarray(raw, dtype=eff_dtype)
        )
        if arr.ndim != len(self._shape):
            raise ValueError(
                f"{label} ndim {arr.ndim} does not match expected {len(self._shape)}"
            )
        chunk_levels = int(arr.shape[self._axis])
        if expected_levels is not None and chunk_levels != expected_levels:
            raise ValueError(
                f"{label} vertical chunk size {chunk_levels} does not match {expected_levels}"
            )
        if (
            arr.shape[: self._axis] != self._outer_shape
            or arr.shape[self._axis + 1 :] != self._inner_shape
        ):
            raise ValueError(
                f"{label} non-vertical dims {arr.shape} do not match {self._shape}"
            )
        return arr.reshape((self._n_outer, chunk_levels, self._n_inner)), chunk_levels

    def update(
        self,
        div_chunk=None,
        *,
        u_chunk=None,
        v_chunk=None,
        u_grad_lnps_chunk=None,
        temperature_chunk=None,
        specific_humidity_chunk=None,
        k_start: int | None = None,
        k_stop: int | None = None,
    ) -> np.ndarray:
        """Ingest contiguous vertical chunk ``[k_start, k_stop)`` and emit vertical velocity slice."""
        target_dtype = self._dtype
        if target_dtype == np.dtype(np.float32):
            for maybe_chunk in (
                div_chunk,
                u_chunk,
                v_chunk,
                u_grad_lnps_chunk,
                temperature_chunk,
                specific_humidity_chunk,
            ):
                if maybe_chunk is None:
                    continue
                raw_chunk = (
                    maybe_chunk.values
                    if is_dataarray(maybe_chunk)
                    else np.asarray(maybe_chunk)
                )
                if np.result_type(target_dtype, raw_chunk.dtype) == np.dtype(
                    np.float64
                ):
                    target_dtype = np.dtype(np.float64)
                    break

        u_raw: np.ndarray | None = None
        v_raw: np.ndarray | None = None
        orient: RegularGridOrient | None = None

        def _resolve_chunk_orient(u_obj: Any, v_obj: Any) -> RegularGridOrient | None:
            assert self._grid is not None and self._h_axes is not None
            u_is_da = is_dataarray(u_obj)
            v_is_da = is_dataarray(v_obj)
            if not (u_is_da or v_is_da):
                return None
            ref_da = u_obj if u_is_da else v_obj
            hdims = tuple(str(ref_da.dims[ax]) for ax in self._h_axes)
            if u_is_da and v_is_da:
                _validate_regular_coord_alignment(
                    u_obj,
                    v_obj,
                    hdims,
                    ref_label="u",
                    other_label="v",
                    grid=self._grid,
                )
            return _resolve_regular_grid_orient(ref_da, hdims, self._grid)

        if div_chunk is None:
            if u_chunk is None or v_chunk is None:
                raise ValueError("provide div_chunk or both u_chunk and v_chunk")
            if self._grid is None or self._h_axes is None:
                raise ValueError(
                    "grid must be passed to StreamingVerticalVelocityAccumulator when passing (u_chunk, v_chunk)"
                )
            u_raw = np.asarray(u_chunk.values if is_dataarray(u_chunk) else u_chunk)
            v_raw = np.asarray(v_chunk.values if is_dataarray(v_chunk) else v_chunk)
            orient = _resolve_chunk_orient(u_chunk, v_chunk)
            if orient is not None and not orient.is_identity:
                other_axes = tuple(
                    i for i in range(u_raw.ndim) if i not in self._h_axes
                )
                perm = other_axes + self._h_axes
                inv_perm = tuple(int(v) for v in np.argsort(perm))
                u_t = orient.to_canonical(np.transpose(u_raw, perm))
                v_t = orient.to_canonical(np.transpose(v_raw, perm))
                tail_axes = tuple(range(len(other_axes), u_t.ndim))
                div_t = _compute_divergence_from_uv(
                    u_t,
                    v_t,
                    grid_obj=self._grid,
                    h_axes=tail_axes,
                    ntrunc=self._ntrunc,
                )
                div_nd = np.transpose(orient.from_canonical(div_t), inv_perm)
            else:
                div_nd = _compute_divergence_from_uv(
                    u_raw,
                    v_raw,
                    grid_obj=self._grid,
                    h_axes=self._h_axes,
                    ntrunc=self._ntrunc,
                )
            div_3d, chunk_levels = self._to_chunk_3d(
                div_nd, "div_chunk", dtype=target_dtype
            )
        else:
            div_3d, chunk_levels = self._to_chunk_3d(
                div_chunk, "div_chunk", dtype=target_dtype
            )
            if (
                u_grad_lnps_chunk is None
                and u_chunk is not None
                and v_chunk is not None
                and self._is_hybrid
                and self._ps_raw is not None
            ):
                if self._grid is None or self._h_axes is None:
                    raise ValueError(
                        "grid must be passed to StreamingVerticalVelocityAccumulator when passing (u_chunk, v_chunk)"
                    )
                u_raw = np.asarray(u_chunk.values if is_dataarray(u_chunk) else u_chunk)
                v_raw = np.asarray(v_chunk.values if is_dataarray(v_chunk) else v_chunk)
                orient = _resolve_chunk_orient(u_chunk, v_chunk)

        fused_kw: dict[str, Any] = {}
        grad_pair: tuple[np.ndarray, np.ndarray] | None = None
        grad_orient: RegularGridOrient | None = None
        if (
            u_grad_lnps_chunk is None
            and u_raw is not None
            and v_raw is not None
            and self._is_hybrid
            and self._ps_raw is not None
        ):
            assert self._grid is not None and self._h_axes is not None
            if (
                self._ps_orient is not None
                and orient is not None
                and self._ps_orient != orient
            ):
                raise ValueError(
                    "surface_pressure and u/v have mismatched regular horizontal coordinate orientation"
                )
            grad_orient = self._ps_orient if self._ps_orient is not None else orient
            if (
                target_dtype == self._dtype
                and self._lnps_grad_cached is not None
                and self._lnps_grad_orient == grad_orient
            ):
                grad_pair = self._lnps_grad_cached
            else:
                grad_pair = _grad_lnps_columns(
                    self._ps_raw,
                    grid_obj=self._grid,
                    v_axis=self._axis,
                    h_axes=self._h_axes,
                    shape=self._shape,
                    work_dtype=target_dtype,
                    orient=grad_orient,
                )
            gx_cols, gy_cols = grad_pair
            u_3d, _ = self._to_chunk_3d(
                u_raw, "u_chunk", chunk_levels, dtype=target_dtype
            )
            v_3d, _ = self._to_chunk_3d(
                v_raw, "v_chunk", chunk_levels, dtype=target_dtype
            )
            fused_kw = {
                "u_chunk": u_3d,
                "v_chunk": v_3d,
                "grad_lnps_x": gx_cols,
                "grad_lnps_y": gy_cols,
            }

        ug_3d = (
            None
            if u_grad_lnps_chunk is None
            else self._to_chunk_3d(
                u_grad_lnps_chunk, "u_grad_lnps_chunk", chunk_levels, dtype=target_dtype
            )[0]
        )
        t_3d = (
            None
            if temperature_chunk is None
            else self._to_chunk_3d(
                temperature_chunk, "temperature_chunk", chunk_levels, dtype=target_dtype
            )[0]
        )
        q_3d = (
            None
            if specific_humidity_chunk is None
            else self._to_chunk_3d(
                specific_humidity_chunk,
                "specific_humidity_chunk",
                chunk_levels,
                dtype=target_dtype,
            )[0]
        )

        out = self._native.update(
            div_3d,
            u_grad_lnps_chunk=ug_3d,
            **fused_kw,
            temperature_chunk=t_3d,
            specific_humidity_chunk=q_3d,
            k_start=k_start,
            k_stop=k_stop,
        )
        if target_dtype != self._dtype:
            self._dtype = target_dtype
            self._lnps_grad_cached = grad_pair
            self._lnps_grad_orient = grad_orient
        elif grad_pair is not None and (
            self._lnps_grad_cached is None or self._lnps_grad_orient != grad_orient
        ):
            self._lnps_grad_cached = grad_pair
            self._lnps_grad_orient = grad_orient
        out_arr = np.asarray(out)
        out_nlev = int(out_arr.shape[1])
        return out_arr.reshape(self._outer_shape + (out_nlev,) + self._inner_shape)

    def finalize(self, consume: bool = False) -> np.ndarray:
        """Return column-integrated surface pressure tendency ``dp_s/dt`` [``Pa s-1``]."""
        out = np.asarray(self._native.finalize(consume=bool(consume)))
        if self._was_1d:
            return out.reshape(())
        return out.reshape(self._outer_shape + self._inner_shape)

    def reset(self) -> None:
        """Reset internal 2D accumulator state in place without freeing buffers."""
        self._native.reset()

    @property
    def steps_done(self) -> int:
        return int(self._native.steps_done)

    @property
    def nlev(self) -> int:
        return int(self._native.nlev)


__all__ = [
    "StreamingVerticalVelocityAccumulator",
    "vertical_velocity",
]
