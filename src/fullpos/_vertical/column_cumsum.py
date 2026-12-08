"""Cumulative pressure-weighted vertical integration (``column_cumsum``) and
zero-3D cross-chunk ``StreamingColumnCumsumAccumulator``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from .._resource_budget import scoped_threads
from .._xarray_compat import import_xarray, is_dataarray, is_dataset, is_xarray
from ..metadata import append_history
from .column_integral import (
    _VERTICAL_DIM_CANDIDATES,
    _align_xr_pressure,
    _build_coord_kwargs_for_selection,
    _build_shared_ds_coords,
    _clean_surface_attrs,
    _coefficients_from_grib_pv,
    _detect_vertical_dim,
    _flatten_surface,
    _iter_adaptive_vertical_ranges,
    _leading_chunk_selections,
    _native_col_fn,
    _normalize_xr_surface_field,
    _parse_hybrid_coeffs,
    _prepare_numpy_surface_field,
    _prod,
    _resolve_numpy_coord_kwargs,
    _resolve_vertical_streaming_plan,
    _resolve_xr_coord_mode,
    _select_hybrid_subset,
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


def _normalize_direction(direction: str) -> str:
    norm = str(direction).strip().lower().replace("-", "_")
    if norm not in {"top_down", "bottom_up"}:
        raise ValueError(f"direction must be 'top_down' or 'bottom_up', got {direction!r}")
    return norm


def _normalize_level_location(level_location: str) -> str:
    norm = str(level_location).strip().lower()
    if norm not in {"full", "half"}:
        raise ValueError(f"level_location must be 'full' or 'half', got {level_location!r}")
    return norm


def _build_cumsum_da_coords(
    template: xr.DataArray,
    vertical_dim: str,
    out_vdim: str,
    out_nlev: int,
    p_1d: bool,
    p_obj: Any,
    coord_mode: str,
) -> tuple[tuple[str, ...], dict[str, Any]]:
    dims = tuple(out_vdim if str(d) == vertical_dim else str(d) for d in template.dims)
    coords: dict[str, Any] = {}
    for d in template.dims:
        d_str = str(d)
        if d_str == vertical_dim:
            if out_vdim == vertical_dim and vertical_dim in template.coords:
                c = template.coords[vertical_dim]
                if c.ndim == 1 and c.size == out_nlev:
                    coords[vertical_dim] = (c.dims, c.values, dict(c.attrs))
            elif coord_mode == "p_half" and p_1d and p_obj is not None:
                arr = np.asarray(p_obj)
                if arr.size == out_nlev:
                    coords[out_vdim] = ((out_vdim,), arr, {"units": "Pa"})
            continue
        if d_str in template.coords and template.coords[d_str].ndim == 1:
            c = template.coords[d_str]
            coords[d_str] = (c.dims, c.values, dict(c.attrs))
    for name, coord in template.coords.items():
        name_str = str(name)
        if name_str in coords:
            continue
        if vertical_dim in coord.dims:
            if out_vdim == vertical_dim and coord.sizes[vertical_dim] == out_nlev:
                coords[name_str] = (coord.dims, coord.values, dict(coord.attrs))
            continue
        if all(str(cd) in dims for cd in coord.dims):
            coords[name_str] = (coord.dims, coord.values, dict(coord.attrs))
    return dims, coords


def _run_column_cumsum_da_values(
    da: xr.DataArray,
    *,
    vertical_dim: str,
    coord_mode: str,
    ak: np.ndarray | None,
    bk: np.ndarray | None,
    ps,
    p_1d: bool,
    p_obj,
    p_vdim: str | None,
    pt_da,
    pb_da,
    direction: str,
    level_location: str,
    divide_by_g: bool,
    skipna: bool,
    chunks: Any,
    auto_stream: bool | None = None,
    keep_attrs: bool,
    history_entry: str,
    constants=None,
) -> tuple[tuple[str, ...], np.ndarray, dict[str, Any]]:
    out_dtype = np.dtype(np.float32) if da.dtype == np.float32 else np.dtype(np.float64)
    nlev = da.sizes[vertical_dim]
    out_nlev = nlev + 1 if level_location == "half" else nlev
    out_vdim = vertical_dim if level_location == "full" else f"{vertical_dim}_half"
    out_dims = tuple(out_vdim if str(d) == vertical_dim else str(d) for d in da.dims)
    out_shape = tuple(out_nlev if str(d) == out_vdim else da.sizes[d] for d in out_dims)

    should_stream, v_chunk_explicit, lead_chunks, storage_chunk_levels = (
        _resolve_vertical_streaming_plan(
            da,
            vdim=vertical_dim,
            chunks=chunks,
            auto_stream=auto_stream,
        )
    )
    can_stream = should_stream and (coord_mode == "hybrid" or p_1d)
    selections = list(_leading_chunk_selections(da, vertical_dim=vertical_dim, chunks=lead_chunks))
    single_chunk = len(selections) == 1
    out_values = None if single_chunk else np.empty(out_shape, dtype=out_dtype)

    fn = _native_col_fn("column_cumsum")
    for selection in selections:
        block = da.isel(selection) if selection else da
        if can_stream:
            block_v_axis = block.dims.index(vertical_dim)
            ps_sel = _slice_aligned(ps, selection)
            pt_sel = _slice_aligned(pt_da, selection)
            pb_sel = _slice_aligned(pb_da, selection)
            acc_coord_kw: dict[str, Any]
            if coord_mode == "hybrid":
                acc_coord_kw = {"hybrid_coefficients": (ak, bk)}
            elif coord_mode == "p_half":
                acc_coord_kw = {"half_pressures": np.asarray(p_obj, dtype=np.float64)}
            else:
                acc_coord_kw = {"pressure": np.asarray(p_obj, dtype=np.float64)}
            acc = StreamingColumnCumsumAccumulator(
                block.shape,
                axis=block_v_axis,
                **acc_coord_kw,
                surface_pressure=ps_sel,
                p_top=pt_sel,
                p_bottom=pb_sel,
                direction=direction,
                level_location=level_location,
                divide_by_g=bool(divide_by_g),
                skipna=bool(skipna),
                dtype=out_dtype,
                constants=constants,
            )
            pieces: list[np.ndarray] = []
            for k_start, k_stop in _iter_adaptive_vertical_ranges(
                acc,
                nlev=int(block.sizes[vertical_dim]),
                direction=direction,
                explicit_chunk_levels=v_chunk_explicit,
                storage_chunk_levels=storage_chunk_levels,
            ):
                sub_block = block.isel({vertical_dim: slice(k_start, k_stop)})
                pieces.append(acc.update(sub_block, k_start=k_start, k_stop=k_stop))
            if direction == "bottom_up":
                pieces.reverse()
            unflat = pieces[0] if len(pieces) == 1 else np.concatenate(pieces, axis=block_v_axis)
        else:
            vals_3d, outer_shape, inner_shape = _view_da_strided_3d(block, vertical_dim, out_dtype)
            coord_kw = _build_coord_kwargs_for_selection(
                coord_mode, ak, bk, ps, p_1d, p_obj, p_vdim, selection
            )
            pt_arg = _flatten_surface(_slice_aligned(pt_da, selection))
            pb_arg = _flatten_surface(_slice_aligned(pb_da, selection))
            native = fn(
                vals_3d,
                **coord_kw,
                p_top=pt_arg,
                p_bottom=pb_arg,
                direction=direction,
                level_location=level_location,
                divide_by_g=bool(divide_by_g),
                skipna=bool(skipna),
                constants=constants,
            )
            unflat = np.asarray(native).reshape(outer_shape + (out_nlev,) + inner_shape)
        if single_chunk:
            out_values = unflat
        else:
            assert out_values is not None
            idx = tuple(
                slice(None) if d == out_vdim else selection.get(d, slice(None))
                for d in out_dims
            )
            out_values[idx] = unflat

    assert out_values is not None
    attrs: dict[str, Any] = dict(_clean_surface_attrs(da.attrs, keep_attrs=keep_attrs))
    attrs["vertical_backend"] = "FULLPOS"
    attrs["vertical_cumsum_direction"] = direction
    attrs["vertical_level_location"] = level_location
    if keep_attrs:
        attrs = append_history(attrs, history_entry)
    return out_dims, out_values, attrs


def column_cumsum(
    values,
    pressure=None,
    *,
    half_pressures=None,
    hybrid_coefficients=None,
    surface_pressure=None,
    p_top=None,
    p_bottom=None,
    direction: str = "top_down",
    level_location: str = "full",
    divide_by_g: bool = True,
    skipna: bool = False,
    axis: int = -1,
    vertical_dim: str | None = None,
    variables=None,
    chunks: dict[str, int] | int | None = None,
    auto_stream: bool | None = None,
    keep_attrs: bool = True,
    constants: ThermodynamicConstantsLike = None,
    num_threads: int | None = None,
):
    """Compute cumulative pressure-weighted vertical integral along the column.

    Supports ``direction="top_down"`` (``0 -> k``) and ``direction="bottom_up"``
    (``nlev - 1 -> k``), returning either inclusive full-layer cumulative integrals
    (``level_location="full"``, length ``nlev``) or half-level boundary integrals
    starting at ``0.0`` (``level_location="half"``, length ``nlev + 1``).
    """
    with scoped_threads(num_threads):
        return _column_cumsum_impl(
            values,
            pressure=pressure,
            half_pressures=half_pressures,
            hybrid_coefficients=hybrid_coefficients,
            surface_pressure=surface_pressure,
            p_top=p_top,
            p_bottom=p_bottom,
            direction=direction,
            level_location=level_location,
            divide_by_g=divide_by_g,
            skipna=skipna,
            axis=axis,
            vertical_dim=vertical_dim,
            variables=variables,
            chunks=chunks,
            auto_stream=auto_stream,
            keep_attrs=keep_attrs,
            constants=constants,
        )


def _column_cumsum_impl(
    values,
    pressure=None,
    *,
    half_pressures=None,
    hybrid_coefficients=None,
    surface_pressure=None,
    p_top=None,
    p_bottom=None,
    direction: str = "top_down",
    level_location: str = "full",
    divide_by_g: bool = True,
    skipna: bool = False,
    axis: int = -1,
    vertical_dim: str | None = None,
    variables=None,
    chunks: dict[str, int] | int | None = None,
    auto_stream: bool | None = None,
    keep_attrs: bool = True,
    constants: ThermodynamicConstantsLike = None,
):
    eff_dir = _normalize_direction(direction)
    eff_loc = _normalize_level_location(level_location)
    tc = coerce_constants(constants)

    if is_xarray(values):
        xr_mod = import_xarray()
        is_ds = is_dataset(values)
        if is_ds:
            if variables is None:
                if vertical_dim is not None:
                    selected = tuple(
                        str(n) for n, da in values.data_vars.items() if vertical_dim in da.dims
                    )
                else:
                    selected = tuple(
                        str(n)
                        for n, da in values.data_vars.items()
                        if any(c in da.dims for c in _VERTICAL_DIM_CANDIDATES)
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

        vdim = _detect_vertical_dim(reference, vertical_dim)
        if is_ds:
            for name in selected:
                da = values[name]
                if vdim not in da.dims:
                    raise ValueError(
                        f"dataset variable {name!r} does not contain vertical dimension {vdim!r}"
                    )
                if da.sizes[vdim] != reference.sizes[vdim]:
                    raise ValueError(
                        f"dataset variable {name!r} has {vdim}={da.sizes[vdim]}, expected {reference.sizes[vdim]}"
                    )

        coord_mode, ak, bk, ps, p_1d, p_obj, p_vdim = _resolve_xr_coord_mode(
            reference,
            vertical_dim=vdim,
            pressure=pressure,
            half_pressures=half_pressures,
            hybrid_coefficients=hybrid_coefficients,
            surface_pressure=surface_pressure,
            ds_context=values if is_ds else None,
            xr_mod=xr_mod,
        )
        pt_da = _normalize_xr_surface_field(p_top, reference, vdim, "p_top", xr_mod)
        pb_da = _normalize_xr_surface_field(p_bottom, reference, vdim, "p_bottom", xr_mod)
        hist = format_history_with_constants(
            f"fullpos column_cumsum direction={eff_dir} level_location={eff_loc} "
            f"divide_by_g={bool(divide_by_g)} skipna={bool(skipna)}",
            tc,
        )

        if not is_ds:
            out_nlev = reference.sizes[vdim] + (1 if eff_loc == "half" else 0)
            out_vdim = vdim if eff_loc == "full" else f"{vdim}_half"
            out_dims, out_coords = _build_cumsum_da_coords(
                reference, vdim, out_vdim, out_nlev, p_1d, p_obj, coord_mode
            )
            _, out_arr, var_attrs = _run_column_cumsum_da_values(
                reference,
                vertical_dim=vdim,
                coord_mode=coord_mode,
                ak=ak,
                bk=bk,
                ps=ps,
                p_1d=p_1d,
                p_obj=p_obj,
                p_vdim=p_vdim,
                pt_da=pt_da,
                pb_da=pb_da,
                direction=eff_dir,
                level_location=eff_loc,
                divide_by_g=divide_by_g,
                skipna=skipna,
                chunks=chunks,
                auto_stream=auto_stream,
                keep_attrs=keep_attrs,
                history_entry=hist,
                constants=tc,
            )
            return xr_mod.DataArray(
                out_arr,
                dims=out_dims,
                coords=out_coords,
                attrs=var_attrs,
                name=reference.name,
            )

        out_vdim = vdim if eff_loc == "full" else f"{vdim}_half"
        all_out_dims = list(
            dict.fromkeys(
                out_vdim if str(d) == vdim else str(d)
                for name in selected
                for d in values[name].dims
            )
        )
        shared_coords = _build_shared_ds_coords(values, vdim, tuple(all_out_dims), xr_mod)
        if eff_loc == "full" and vdim in values.coords and values.coords[vdim].ndim == 1:
            c = values.coords[vdim]
            shared_coords[vdim] = xr_mod.IndexVariable(c.dims, c.values, dict(c.attrs))
        data_vars: dict[str, Any] = {}
        for name in selected:
            da = values[name]
            da_ps = (
                _normalize_xr_surface_field(
                    ps, da, vdim, "surface_pressure", xr_mod, allow_lnsp=False
                )
                if (ps is not None and da.dims != reference.dims)
                else ps
            )
            da_p_obj = p_obj
            if not p_1d and da.dims != reference.dims:
                exp_n = da.sizes[vdim] + (1 if coord_mode == "p_half" else 0)
                _, da_p_obj, _ = _align_xr_pressure(
                    p_obj, da, vdim, exp_n, "pressure", xr_mod
                )
            da_pt = (
                _normalize_xr_surface_field(pt_da, da, vdim, "p_top", xr_mod)
                if (pt_da is not None and da.dims != reference.dims)
                else pt_da
            )
            da_pb = (
                _normalize_xr_surface_field(pb_da, da, vdim, "p_bottom", xr_mod)
                if (pb_da is not None and da.dims != reference.dims)
                else pb_da
            )
            out_dims, out_arr, var_attrs = _run_column_cumsum_da_values(
                da,
                vertical_dim=vdim,
                coord_mode=coord_mode,
                ak=ak,
                bk=bk,
                ps=da_ps,
                p_1d=p_1d,
                p_obj=da_p_obj,
                p_vdim=p_vdim,
                pt_da=da_pt,
                pb_da=da_pb,
                direction=eff_dir,
                level_location=eff_loc,
                divide_by_g=divide_by_g,
                skipna=skipna,
                chunks=chunks,
                auto_stream=auto_stream,
                keep_attrs=keep_attrs,
                history_entry=hist,
                constants=tc,
            )
            data_vars[name] = xr_mod.Variable(out_dims, out_arr, var_attrs)
        ds_attrs = _clean_surface_attrs(values.attrs, keep_attrs=keep_attrs)
        ds_attrs["vertical_backend"] = "FULLPOS"
        if keep_attrs:
            ds_attrs = append_history(ds_attrs, hist)
        return xr_mod.Dataset(data_vars, coords=shared_coords, attrs=ds_attrs)

    arr = np.asarray(values)
    work_dtype = np.dtype(np.float32) if arr.dtype == np.float32 else np.dtype(np.float64)
    vals_3d, outer_shape, inner_shape, norm_axis = _view_nd_strided_3d(arr, axis, work_dtype)
    nlev = vals_3d.shape[1]
    coord_kw, pt_arg, pb_arg = _resolve_numpy_coord_kwargs(
        pressure=pressure,
        half_pressures=half_pressures,
        hybrid_coefficients=hybrid_coefficients,
        surface_pressure=surface_pressure,
        p_top=p_top,
        p_bottom=p_bottom,
        outer_shape=outer_shape,
        inner_shape=inner_shape,
        norm_axis=norm_axis,
        nlev=nlev,
    )
    out = _native_col_fn("column_cumsum")(
        vals_3d,
        **coord_kw,
        p_top=pt_arg,
        p_bottom=pb_arg,
        direction=eff_dir,
        level_location=eff_loc,
        divide_by_g=bool(divide_by_g),
        skipna=bool(skipna),
        constants=tc,
    )
    out_nlev = nlev + 1 if eff_loc == "half" else nlev
    return np.asarray(out).reshape(outer_shape + (out_nlev,) + inner_shape)


class StreamingColumnCumsumAccumulator:
    """Zero-3D cross-chunk cumulative vertical integration accumulator.

    Carries a compact 2D running-sum buffer across contiguous vertical chunks
    ``[k_start, k_stop)`` in ``"top_down"`` or ``"bottom_up"`` order.
    """

    def __init__(
        self,
        shape: tuple[int, ...],
        *,
        axis: int = -1,
        pressure=None,
        half_pressures=None,
        hybrid_coefficients=None,
        surface_pressure=None,
        p_top=None,
        p_bottom=None,
        direction: str = "top_down",
        level_location: str = "full",
        divide_by_g: bool = True,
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
        self._direction = _normalize_direction(direction)
        self._level_location = _normalize_level_location(level_location)
        self._divide_by_g = bool(divide_by_g)
        self._skipna = bool(skipna)
        self._dtype = np.dtype(dtype)
        if self._dtype not in (np.dtype(np.float32), np.dtype(np.float64)):
            raise ValueError(f"dtype must be float32 or float64, got {self._dtype}")
        self._constants = coerce_constants(constants)

        other_shape = self._outer_shape + self._inner_shape
        ncol = self._n_outer * self._n_inner

        def _unwrap_xr(v):
            if v is not None and is_dataarray(v):
                return np.asarray(v.values)
            return v

        sp_val = _unwrap_xr(surface_pressure)
        pt_val = _unwrap_xr(p_top)
        pb_val = _unwrap_xr(p_bottom)
        p_val = _unwrap_xr(pressure)
        ph_val = _unwrap_xr(half_pressures)

        mode_count = sum(x is not None for x in (p_val, ph_val, hybrid_coefficients))
        if mode_count != 1:
            raise ValueError(
                "specify exactly one of pressure, half_pressures, or hybrid_coefficients"
            )
        pt_arg = _prepare_numpy_surface_field(pt_val, other_shape, ncol, "p_top")
        pb_arg = _prepare_numpy_surface_field(pb_val, other_shape, ncol, "p_bottom")
        ps_arg = _prepare_numpy_surface_field(sp_val, other_shape, ncol, "surface_pressure")

        coord_kw: dict[str, Any]
        if hybrid_coefficients is not None:
            if ps_arg is None:
                raise ValueError(
                    "surface_pressure is required when hybrid_coefficients is provided"
                )
            ak, bk = _parse_hybrid_coeffs(hybrid_coefficients)
            coord_kw = {"ak": ak, "bk": bk, "ps": ps_arg}
        elif ph_val is not None:
            p_arr = np.ascontiguousarray(np.asarray(ph_val, dtype=np.float64)).reshape(-1)
            coord_kw = {"p_half": p_arr, "ps": ps_arg}
        else:
            p_arr = np.ascontiguousarray(np.asarray(p_val, dtype=np.float64)).reshape(-1)
            coord_kw = {"p_full": p_arr, "ps": ps_arg}

        rs_cls = _native_col_fn("StreamingColumnCumsumAccumulator")
        self._native = rs_cls(
            self._n_outer,
            self._nlev,
            self._n_inner,
            **coord_kw,
            p_top=pt_arg,
            p_bottom=pb_arg,
            direction=self._direction,
            level_location=self._level_location,
            divide_by_g=self._divide_by_g,
            skipna=self._skipna,
            dtype=self._dtype.name,
            is_3d=True,
            constants=self._constants,
        )

    def estimate_memory_bytes(self, chunk_levels: int = 1) -> dict[str, int]:
        """Return pre-flight memory footprint breakdown [bytes] for ``chunk_levels``."""
        return dict(self._native.estimate_memory_bytes(int(chunk_levels)))

    def update(
        self,
        chunk,
        *,
        k_start: int | None = None,
        k_stop: int | None = None,
    ) -> np.ndarray:
        """Ingest contiguous vertical chunk ``[k_start, k_stop)`` and emit cumulative slice."""
        raw = chunk.values if is_dataarray(chunk) else np.asarray(chunk)
        arr = (
            raw
            if (raw.dtype == self._dtype and raw.flags.c_contiguous)
            else np.ascontiguousarray(raw, dtype=self._dtype)
        )
        if arr.ndim != len(self._shape):
            raise ValueError(
                f"chunk ndim {arr.ndim} does not match expected {len(self._shape)}"
            )
        chunk_levels = int(arr.shape[self._axis])
        if arr.shape[: self._axis] != self._outer_shape or arr.shape[self._axis + 1 :] != self._inner_shape:
            raise ValueError(
                f"chunk shape {arr.shape} non-vertical dims do not match {self._shape}"
            )
        view_3d = arr.reshape((self._n_outer, chunk_levels, self._n_inner))
        out = self._native.update(view_3d, k_start=k_start, k_stop=k_stop)
        out_arr = np.asarray(out)
        out_nlev = int(out_arr.shape[1])
        return out_arr.reshape(self._outer_shape + (out_nlev,) + self._inner_shape)

    def finalize(self, consume: bool = False) -> np.ndarray:
        """Return final 2D column total matching ``column_integral``."""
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
    "StreamingColumnCumsumAccumulator",
    "column_cumsum",
]
