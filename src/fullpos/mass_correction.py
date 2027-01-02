"""Global spherical Poisson inversion, horizontal spectral flux divergence,
and OpenIFS CY49R1 ``GPMASSCOR`` surface-pressure mass conservation."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from functools import lru_cache
from typing import TYPE_CHECKING, Any, Literal, Union

import numpy as np

from ._grid_utils import (
    _IDENTITY_ORIENT,
    _chunk_slices,
    _horizontal_shape,
    _move_horizontal_to_end_inv_perm,
    _native_pl,
    _resolve_regular_grid_orient,
    _validate_regular_coord_alignment,
)
from ._physics._dispatch import (
    _extract_eager_array,
    _has_lazy_storage,
    _resolve_work_dtype,
)
from ._resource_budget import (
    _validate_chunk_size_arg,
    map_blocks_with_context,
    resolve_slab_chunk_size,
    scoped_threads,
)
from ._spectral_common import _default_fit_ntrunc, _nspec2_from_ntrunc
from ._xarray_compat import import_xarray, is_dask_array, is_dataarray
from .grids import GaussianGrid, RegularLatLonGrid, parse_grid
from .metadata import append_history, resolve_source_grid
from .native import load_native_fn
from .spectral import _can_monolithic_auto_slab

if TYPE_CHECKING:
    from ._fullpos_rs import MassCorrectionConstants as MassCorrectionConstants

MassCorrectionConstantsLike = Union[
    "MassCorrectionConstants", Mapping[str, float], None
]

__all__ = [
    "MassCorrectionConstants",
    "MassCorrectionConstantsLike",
    "coerce_mass_correction_constants",
    "diagnose_gpmasscor",
    "solve_spherical_poisson",
    "spectral_flux_divergence",
]

_MASS_CORR_FIELD_ATTRS: dict[str, dict[str, str]] = {
    "chi": {"units": "1", "long_name": "Spherical Poisson potential"},
    "grad_chi_u": {
        "units": "1",
        "long_name": "Zonal gradient of spherical Poisson potential",
    },
    "grad_chi_v": {
        "units": "1",
        "long_name": "Meridional gradient of spherical Poisson potential",
    },
    "div": {"units": "1", "long_name": "Horizontal spherical flux divergence"},
    "lnsp_corrected": {
        "units": "1",
        "long_name": "Mass-conserving logarithm of surface pressure",
    },
    "ps_corrected": {"units": "Pa", "long_name": "Mass-conserving surface pressure"},
    "delta_ps": {
        "units": "Pa",
        "long_name": "Surface pressure mass correction increment",
    },
    "weights": {
        "units": "m-1",
        "long_name": "Laplacian-weighted GPMASSCOR weight field",
    },
}


def __getattr__(name: str) -> Any:
    if name == "MassCorrectionConstants":
        val = load_native_fn("MassCorrectionConstants")
        globals()[name] = val
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def coerce_mass_correction_constants(
    constants: MassCorrectionConstantsLike,
) -> MassCorrectionConstants | None:
    """Normalize ``constants`` to a validated native :class:`MassCorrectionConstants` or ``None``."""
    if constants is None:
        return None
    cls = load_native_fn("MassCorrectionConstants")
    if isinstance(constants, cls):
        return None if constants.is_default else constants
    if isinstance(constants, Mapping):
        resolved = cls.from_mapping(constants)
        return None if resolved.is_default else resolved
    raise TypeError(
        "constants must be a MassCorrectionConstants instance, a mapping, or None; "
        f"got {type(constants).__name__!r}"
    )


def _resolve_spectral_grid(primary: Any, grid: Any) -> GaussianGrid | RegularLatLonGrid:
    if grid is None:
        if not is_dataarray(primary):
            raise ValueError("grid is required for non-DataArray inputs")
        resolved = parse_grid(resolve_source_grid(primary, None))
    elif isinstance(grid, (GaussianGrid, RegularLatLonGrid)):
        resolved = grid
    elif is_dataarray(primary) and isinstance(grid, str):
        resolved = parse_grid(resolve_source_grid(primary, grid))
    else:
        resolved = parse_grid(grid)
    if isinstance(resolved, GaussianGrid):
        return resolved
    if isinstance(resolved, RegularLatLonGrid):
        lats = resolved.lat_values()
        lons = resolved.lon_values()
        if resolved.nlat < 4 or resolved.nlon < 8:
            raise ValueError(
                f"global RegularLatLonGrid requires at least 4x8 points, got {resolved.nlat}x{resolved.nlon}"
            )
        lat_span = float(abs(lats[-1] - lats[0]))
        lon_span = float(abs(lons[-1] - lons[0]))
        if lat_span < 160.0 or lon_span < 330.0:
            raise ValueError(
                "global spherical spectral diagnostics require a global RegularLatLonGrid, "
                f"got span lat={lat_span:.1f}, lon={lon_span:.1f}"
            )
        return resolved
    raise ValueError(
        f"spherical spectral diagnostics require GaussianGrid or global RegularLatLonGrid, got {type(resolved).__name__!r}"
    )


@lru_cache(maxsize=16)
def _cached_gaussian_bridge(
    nlat: int,
    nlon: int,
    latitudes: tuple[float, ...] | None,
    longitudes: tuple[float, ...] | None,
    lat_step: float | None,
    lon_step: float | None,
    name: str,
    kind: str = "regular_ll",
) -> tuple[Any, Any, GaussianGrid]:
    from .interpolation.regridder import Regridder

    ll_grid = RegularLatLonGrid(
        name=name,
        nlat=nlat,
        nlon=nlon,
        lat_step=lat_step,
        lon_step=lon_step,
        latitudes=latitudes,
        longitudes=longitudes,
        kind=kind,
    )
    n_gauss = max(4, (nlat + 1) // 2)
    gg = parse_grid(f"F{n_gauss}")
    assert isinstance(gg, GaussianGrid)
    fwd = Regridder(ll_grid, gg, method="bilinear")
    bwd = Regridder(gg, ll_grid, method="bilinear")
    return fwd, bwd, gg


def _get_bridge(ll_grid: RegularLatLonGrid) -> tuple[Any, Any, GaussianGrid]:
    return _cached_gaussian_bridge(
        ll_grid.nlat,
        ll_grid.nlon,
        ll_grid.latitudes,
        ll_grid.longitudes,
        ll_grid.lat_step,
        ll_grid.lon_step,
        ll_grid.name,
        ll_grid.kind,
    )


def _resolve_spectral_plan_params(
    resolved_grid: GaussianGrid | RegularLatLonGrid,
    ntrunc: int | None,
) -> tuple[GaussianGrid, int, tuple[Any, Any] | None]:
    if isinstance(resolved_grid, GaussianGrid):
        trunc = _default_fit_ntrunc(resolved_grid, ntrunc)
        return resolved_grid, trunc, None
    fwd, bwd, gg = _get_bridge(resolved_grid)
    trunc = _default_fit_ntrunc(gg, ntrunc)
    return gg, trunc, (fwd, bwd)


def _resolve_horiz_da_dims(
    da: Any, grid: GaussianGrid | RegularLatLonGrid
) -> tuple[tuple[str, ...], list[str]]:
    from .interpolation._grid_utils import _extract_da_horiz_dims

    return _extract_da_horiz_dims(da, grid)


def _resolve_effective_chunk_size(
    nfield: int,
    work_dtype: np.dtype[Any],
    npoints: int,
    trunc: int,
    chunk_size: int | Literal["auto"] | None,
    *,
    name: str,
    n_active_fields: int,
) -> int | None:
    if chunk_size is None:
        return None
    if isinstance(chunk_size, int) and not isinstance(chunk_size, bool):
        if chunk_size <= 0:
            raise ValueError("chunk_size must be positive or None")
        return int(chunk_size)
    if str(chunk_size).strip().lower() != "auto":
        raise ValueError(
            f"chunk_size must be positive int, 'auto', or None, got {chunk_size!r}"
        )
    from ._resource_budget import OperatorCostProfile

    nspec2 = _nspec2_from_ntrunc(trunc)
    profile = OperatorCostProfile(
        name=name,
        fixed_table_bytes=max(4096, npoints * 16 + nspec2 * 8),
        scratch_bytes_per_unit=max(
            1024, (npoints + nspec2) * work_dtype.itemsize * n_active_fields
        ),
        output_state_bytes=0,
        optimal_min_batch=8,
        optimal_max_batch=64,
        batch_axis_kind="level",
    )
    resolved = resolve_slab_chunk_size(
        nfield,
        npoints,
        work_dtype.itemsize,
        n_active_fields=n_active_fields,
        chunk_size="auto",
        operator=profile,
    )
    return int(resolved) if resolved is not None else None


def _align_horiz_input(
    primary: Any,
    item: Any,
    *,
    is_da: bool,
    target_dims: tuple[str, ...],
    hdims: tuple[str, ...],
    orig_shape: tuple[Any, ...],
    perm: tuple[int, ...] | None,
    orig_horiz_shape: tuple[Any, ...],
    spatial_perm: tuple[int, ...] | None,
    name: str,
    allow_spatial_only: bool = False,
    grid: Any = None,
) -> Any:
    if item is None:
        return None
    if is_da and is_dataarray(item):
        _validate_regular_coord_alignment(
            primary, item, hdims, ref_label="primary", other_label=name, grid=grid
        )
        if item.dims == target_dims:
            return item
        if set(item.dims) == set(target_dims):
            return item.transpose(*target_dims)
        if allow_spatial_only and hdims and set(item.dims) == set(hdims):
            return item if item.dims == hdims else item.transpose(*hdims)
        if allow_spatial_only and set(item.dims).issubset(set(target_dims)):
            xr_mod = import_xarray()
            _, bc = xr_mod.broadcast(primary, item)
            return bc.transpose(*target_dims)
        raise ValueError(f"{name} dims {item.dims!r} incompatible with {target_dims!r}")
    if is_dask_array(item) or (is_dataarray(item) and is_dask_array(item.data)):
        raw = item.data if is_dataarray(item) else item
        if tuple(raw.shape) == orig_shape:
            return raw.transpose(perm) if perm is not None else raw
        if allow_spatial_only and tuple(raw.shape) == orig_horiz_shape:
            return raw.transpose(spatial_perm) if spatial_perm is not None else raw
        raise ValueError(
            f"{name} shape {tuple(raw.shape)!r} does not match {orig_shape!r}"
        )
    arr = _extract_eager_array(item)
    if arr.shape == orig_shape:
        return np.transpose(arr, perm) if perm is not None else arr
    if allow_spatial_only and arr.shape == orig_horiz_shape:
        return np.transpose(arr, spatial_perm) if spatial_perm is not None else arr
    raise ValueError(f"{name} shape {arr.shape!r} does not match {orig_shape!r}")


def _run_horiz_batch_op(
    primary: Any,
    extra_items: Sequence[tuple[str, Any]],
    *,
    grid: Any,
    axis: int | tuple[int, ...],
    chunk_size: int | Literal["auto"] | None,
    num_threads: int | None,
    keep_attrs: bool,
    op_name: str,
    n_active_fields: int,
    horiz_outputs: Sequence[str],
    scalar_outputs: Sequence[str],
    kernel: Callable[
        [dict[str, np.ndarray], GaussianGrid | RegularLatLonGrid, np.dtype[Any]],
        dict[str, np.ndarray],
    ],
    constants: Any = None,
    allow_spatial_only_names: tuple[str, ...] = (),
    scalar_inputs: Sequence[tuple[str, Any]] = (),
) -> dict[str, Any]:
    resolved_grid = _resolve_spectral_grid(primary, grid)
    horiz_shape = _horizontal_shape(resolved_grid)
    horiz_ndim = len(horiz_shape)
    is_da = is_dataarray(primary)

    if is_da:
        hdims, leading_dims = _resolve_horiz_da_dims(primary, resolved_grid)
        target_dims = (*leading_dims, *hdims)
        orig_shape = tuple(int(s) for s in primary.shape)
        perm = (
            None
            if primary.dims == target_dims
            else tuple(primary.dims.index(d) for d in target_dims)
        )
        orig_hdims = tuple(d for d in primary.dims if d in hdims)
        orig_horiz_shape = tuple(int(primary.sizes[d]) for d in orig_hdims)
        spatial_perm = (
            None if orig_hdims == hdims else tuple(orig_hdims.index(d) for d in hdims)
        )
        primary_view: Any = primary if perm is None else primary.transpose(*target_dims)
        aligned_items: list[tuple[str, Any]] = [
            ("primary", primary_view),
            *[
                (
                    name,
                    _align_horiz_input(
                        primary_view,
                        val,
                        is_da=True,
                        target_dims=target_dims,
                        hdims=hdims,
                        orig_shape=orig_shape,
                        perm=perm,
                        orig_horiz_shape=orig_horiz_shape,
                        spatial_perm=spatial_perm,
                        name=name,
                        allow_spatial_only=(name in allow_spatial_only_names),
                        grid=resolved_grid,
                    ),
                )
                for name, val in extra_items
            ],
        ]
        orient = _resolve_regular_grid_orient(primary_view, hdims, resolved_grid)
        inv_perm: tuple[int, ...] | None = None
        leading_shape: tuple[Any, ...] = tuple(
            int(primary_view.sizes[d]) for d in leading_dims
        )
    else:
        raw_prim = primary.data if is_dataarray(primary) else primary
        p_arr = (
            raw_prim if _has_lazy_storage(raw_prim) else _extract_eager_array(raw_prim)
        )
        p_moved, raw_lead, inv_perm = _move_horizontal_to_end_inv_perm(
            p_arr, horiz_shape, axis
        )
        leading_shape = tuple(
            s if (isinstance(s, float) and math.isnan(s)) else int(s) for s in raw_lead
        )
        aligned_items = [("primary", p_moved)]
        for name, val in extra_items:
            if val is None:
                aligned_items.append((name, None))
            elif is_dataarray(val):
                v_hdims, v_lead_dims = _resolve_horiz_da_dims(val, resolved_grid)
                v_target = (*v_lead_dims, *v_hdims)
                v_t = val if val.dims == v_target else val.transpose(*v_target)
                v_arr = (
                    v_t.data
                    if _has_lazy_storage(v_t.data)
                    else _extract_eager_array(v_t.data)
                )
                if (
                    name in allow_spatial_only_names
                    and not v_lead_dims
                    and tuple(v_arr.shape) == horiz_shape
                    and leading_shape
                ):
                    aligned_items.append((name, v_arr))
                else:
                    v_lead: tuple[Any, ...] = tuple(
                        int(v_t.sizes[d]) for d in v_lead_dims
                    )
                    if v_lead != leading_shape:
                        raise ValueError(
                            f"{name} leading shape {v_lead!r} does not match {leading_shape!r}"
                        )
                    aligned_items.append((name, v_arr))
            else:
                v_arr = val if _has_lazy_storage(val) else _extract_eager_array(val)
                if (
                    name in allow_spatial_only_names
                    and tuple(v_arr.shape) == horiz_shape
                    and leading_shape
                ):
                    aligned_items.append((name, v_arr))
                else:
                    v_moved, raw_v_lead, _ = _move_horizontal_to_end_inv_perm(
                        v_arr, horiz_shape, axis
                    )
                    v_lead = tuple(
                        s if (isinstance(s, float) and math.isnan(s)) else int(s)
                        for s in raw_v_lead
                    )
                    if v_lead != leading_shape:
                        raise ValueError(
                            f"{name} leading shape {v_lead!r} does not match {leading_shape!r}"
                        )
                    aligned_items.append((name, v_moved))
        leading_dims = []
        hdims = ()
        orient = _IDENTITY_ORIENT

    work_dtype: Any = _resolve_work_dtype(
        [val for _, val in aligned_items if val is not None]
    )
    has_lazy = any(
        _has_lazy_storage(val) for _, val in aligned_items if val is not None
    ) or any(_has_lazy_storage(sval) for _, sval in scalar_inputs if sval is not None)
    npoints = int(math.prod(horiz_shape))
    scalar_arrays: dict[str, np.ndarray | None] = (
        {}
        if has_lazy
        else {
            sname: (np.asarray(sval, dtype=np.float64) if sval is not None else None)
            for sname, sval in scalar_inputs
        }
    )

    def _run_eager_chunk(
        chunk_map: dict[str, np.ndarray],
        scalar_map: dict[str, np.ndarray] | None = None,
    ) -> dict[str, np.ndarray]:
        p_chunk = chunk_map["primary"]
        lead = p_chunk.shape[:-horiz_ndim]
        nfld = int(math.prod(lead)) if lead else 1
        flat_in: dict[str, np.ndarray] = {}
        for k, arr in chunk_map.items():
            dt = work_dtype
            arr_o = orient.to_canonical(arr)
            c_arr = (
                arr_o
                if (arr_o.dtype == dt and arr_o.flags.c_contiguous)
                else np.ascontiguousarray(arr_o, dtype=dt)
            )
            if k in allow_spatial_only_names and c_arr.shape == horiz_shape:
                flat_in[k] = c_arr.reshape(npoints)
            else:
                flat_in[k] = (
                    c_arr.reshape(nfld, npoints) if lead else c_arr.reshape(npoints)
                )
        if scalar_map:
            for sk, sv in scalar_map.items():
                flat_in[f"__{sk}"] = sv
        with scoped_threads(num_threads):
            raw = kernel(flat_in, resolved_grid, work_dtype)
        out: dict[str, np.ndarray] = {}
        for k in horiz_outputs:
            if k in raw:
                out[k] = orient.from_canonical(
                    np.asarray(raw[k]).reshape(*lead, *horiz_shape)
                )
        for k in scalar_outputs:
            if k in raw:
                s_arr = np.asarray(raw[k], dtype=np.float64)
                out[k] = s_arr.reshape(lead) if lead else s_arr.reshape(())
        return out

    res_map: dict[str, Any]
    if has_lazy:
        import dask.array as lazy_da

        full_ndim = len(leading_shape) + horiz_ndim
        n_lead = len(leading_shape)

        def _norm_chunks(
            rc: tuple[tuple[Any, ...], ...],
        ) -> tuple[tuple[Any, ...], ...]:
            return tuple(
                tuple(
                    x if (isinstance(x, float) and math.isnan(x)) else int(x) for x in c
                )
                for c in rc
            )

        def _has_unknown_chunks(chunk_tuple: tuple[tuple[Any, ...], ...]) -> bool:
            return any(
                isinstance(sz, float) and math.isnan(sz)
                for dc in chunk_tuple
                for sz in dc
            )

        def _lazy_backing(val: Any) -> Any:
            if is_dataarray(val):
                return val.data if is_dask_array(val.data) else None
            return val if is_dask_array(val) else None

        lead_chunks_opt: tuple[tuple[Any, ...], ...] | None = None
        for _, cand in aligned_items:
            d_cand = _lazy_backing(cand)
            if d_cand is None or d_cand.ndim != full_ndim:
                continue
            cand_lead = _norm_chunks(d_cand.chunks[:n_lead])
            if lead_chunks_opt is None or (
                _has_unknown_chunks(lead_chunks_opt)
                and not _has_unknown_chunks(cand_lead)
            ):
                lead_chunks_opt = cand_lead
            if not _has_unknown_chunks(lead_chunks_opt):
                break
        if lead_chunks_opt is None and n_lead > 0:
            for _, sval in scalar_inputs:
                if sval is None:
                    continue
                s_work_cand = sval
                if (
                    is_dataarray(s_work_cand)
                    and leading_dims
                    and set(s_work_cand.dims) == set(leading_dims)
                    and tuple(s_work_cand.dims) != tuple(leading_dims)
                ):
                    s_work_cand = s_work_cand.transpose(*leading_dims)
                d_scand = _lazy_backing(s_work_cand)
                if d_scand is None or d_scand.ndim != n_lead:
                    continue
                if (
                    tuple(
                        s if (isinstance(s, float) and math.isnan(s)) else int(s)
                        for s in d_scand.shape
                    )
                    != leading_shape
                ):
                    continue
                cand_lead = _norm_chunks(d_scand.chunks)
                if lead_chunks_opt is None or (
                    _has_unknown_chunks(lead_chunks_opt)
                    and not _has_unknown_chunks(cand_lead)
                ):
                    lead_chunks_opt = cand_lead
                if not _has_unknown_chunks(lead_chunks_opt):
                    break
        lead_chunks: tuple[tuple[Any, ...], ...] = (
            lead_chunks_opt
            if lead_chunks_opt is not None
            else tuple((int(s),) for s in leading_shape)
        )
        horiz_chunks = tuple((int(s),) for s in horiz_shape)
        target_chunks_full = (*lead_chunks, *horiz_chunks)
        sp_chunks = target_chunks_full

        lazy_inputs: list[Any] = []
        dask_slots: list[int] = []
        captured: dict[int, Any] = {}
        for idx, (_, val) in enumerate(aligned_items):
            if val is None:
                dask_slots.append(-1)
                captured[idx] = None
                continue
            d_arr = _lazy_backing(val)
            if d_arr is not None:
                rechunk_spec: dict[int, Any] = {}
                if d_arr.ndim == full_ndim:
                    for ax in range(n_lead):
                        if d_arr.chunks[ax] != lead_chunks[
                            ax
                        ] and not _has_unknown_chunks((lead_chunks[ax],)):
                            rechunk_spec[ax] = lead_chunks[ax]
                    h_start = n_lead
                else:
                    h_start = max(0, d_arr.ndim - horiz_ndim)
                for ax in range(h_start, d_arr.ndim):
                    if len(d_arr.chunks[ax]) > 1:
                        rechunk_spec[ax] = -1
                if rechunk_spec:
                    d_arr = d_arr.rechunk(rechunk_spec)
                dask_slots.append(len(lazy_inputs))
                lazy_inputs.append(d_arr)
            elif idx == 0:
                p_eager = _extract_eager_array(val)
                p_dask = lazy_da.from_array(p_eager, chunks=target_chunks_full)
                dask_slots.append(len(lazy_inputs))
                lazy_inputs.append(p_dask)
            else:
                dask_slots.append(-1)
                captured[idx] = _extract_eager_array(val)

        scalar_dask_slots: dict[str, int] = {}
        eager_scalar_arrays: dict[str, np.ndarray] = {}
        for sname, sval in scalar_inputs:
            if sval is None:
                continue
            s_aligned = sval
            if (
                is_dataarray(s_aligned)
                and leading_dims
                and set(s_aligned.dims) == set(leading_dims)
                and tuple(s_aligned.dims) != tuple(leading_dims)
            ):
                s_aligned = s_aligned.transpose(*leading_dims)
            d_sarr = _lazy_backing(s_aligned)
            if d_sarr is None:
                eager_scalar_arrays[sname] = np.asarray(s_aligned, dtype=np.float64)
                continue
            s_known_shape = all(
                not (isinstance(d, float) and math.isnan(d)) for d in d_sarr.shape
            )
            if d_sarr.ndim == 0:
                d_sexp = d_sarr[(None,) * full_ndim]
            elif (
                s_known_shape and int(math.prod(int(d) for d in d_sarr.shape)) <= 1
            ) or n_lead == 0:
                rechunk_all = {
                    ax: -1 for ax in range(d_sarr.ndim) if len(d_sarr.chunks[ax]) > 1
                }
                d_s1 = d_sarr.rechunk(rechunk_all) if rechunk_all else d_sarr
                d_sexp = d_s1.reshape((1,) * full_ndim)
            elif d_sarr.ndim == n_lead:
                s_rechunk: dict[int, Any] = {}
                for ax in range(n_lead):
                    if d_sarr.chunks[ax] != lead_chunks[ax] and not _has_unknown_chunks(
                        (lead_chunks[ax],)
                    ):
                        s_rechunk[ax] = lead_chunks[ax]
                d_s1 = d_sarr.rechunk(s_rechunk) if s_rechunk else d_sarr
                d_sexp = d_s1[(slice(None),) * n_lead + (None,) * horiz_ndim]
            elif (
                d_sarr.ndim == 1
                and n_lead >= 2
                and s_known_shape
                and all(isinstance(d, int) for d in leading_shape)
                and int(d_sarr.shape[0]) == math.prod(leading_shape)
            ):
                d_s1 = (
                    d_sarr.rechunk({0: -1}) if len(d_sarr.chunks[0]) > 1 else d_sarr
                ).reshape(leading_shape)
                s_rechunk = {
                    ax: lead_chunks[ax]
                    for ax in range(n_lead)
                    if d_s1.chunks[ax] != lead_chunks[ax]
                    and not _has_unknown_chunks((lead_chunks[ax],))
                }
                if s_rechunk:
                    d_s1 = d_s1.rechunk(s_rechunk)
                d_sexp = d_s1[(slice(None),) * n_lead + (None,) * horiz_ndim]
            else:
                rechunk_all = {
                    ax: -1 for ax in range(d_sarr.ndim) if len(d_sarr.chunks[ax]) > 1
                }
                d_s1 = d_sarr.rechunk(rechunk_all) if rechunk_all else d_sarr
                d_sexp = d_s1.reshape((-1,))[
                    (None,) * n_lead + (slice(None),) + (None,) * max(0, horiz_ndim - 1)
                ]
            scalar_dask_slots[sname] = len(lazy_inputs)
            lazy_inputs.append(d_sexp)

        def _slice_captured_block(
            arr_c: np.ndarray,
            locs: Sequence[tuple[Any, Any]] | None,
            chunk_loc: Sequence[int] | None,
            blk_shape: tuple[int, ...],
        ) -> np.ndarray:
            if arr_c.ndim != len(target_chunks_full):
                return np.asarray(arr_c)
            if (
                locs
                and len(locs) == arr_c.ndim
                and not any(
                    (isinstance(lo, float) and math.isnan(lo))
                    or (isinstance(hi, float) and math.isnan(hi))
                    for lo, hi in locs
                )
            ):
                return np.asarray(
                    arr_c[tuple(slice(int(lo), int(hi)) for lo, hi in locs)]
                )
            if chunk_loc is not None and len(chunk_loc) == arr_c.ndim:
                slices: list[slice] = []
                for ax in range(arr_c.ndim):
                    d_len, b_len, n_chk = (
                        int(arr_c.shape[ax]),
                        int(blk_shape[ax]),
                        len(sp_chunks[ax]),
                    )
                    if n_chk == 1 or d_len == b_len:
                        slices.append(slice(None))
                    elif d_len % n_chk == 0 and (d_len // n_chk) == b_len:
                        step = d_len // n_chk
                        slices.append(
                            slice(
                                int(chunk_loc[ax]) * step,
                                (int(chunk_loc[ax]) + 1) * step,
                            )
                        )
                    else:
                        raise ValueError(
                            f"cannot align eager array length {d_len} across {n_chk} unknown chunks on axis {ax}"
                        )
                return np.asarray(arr_c[tuple(slices)])
            return np.asarray(arr_c)

        def _slice_scalar_block(
            s_arr: np.ndarray,
            locs: Sequence[tuple[Any, Any]] | None,
            chunk_loc: Sequence[int] | None,
            blk_lead: tuple[int, ...],
        ) -> np.ndarray:
            if s_arr.size <= 1 or not n_lead:
                return s_arr.reshape(-1)
            s_work = s_arr
            if (
                s_work.ndim == 1
                and n_lead >= 2
                and all(isinstance(d, int) for d in leading_shape)
                and s_work.size == math.prod(leading_shape)
            ):
                s_work = s_work.reshape(leading_shape)
            lead_locs = locs[:n_lead] if locs and len(locs) >= n_lead else None
            if lead_locs and not any(
                (isinstance(lo, float) and math.isnan(lo))
                or (isinstance(hi, float) and math.isnan(hi))
                for lo, hi in lead_locs
            ):
                if s_work.ndim == n_lead:
                    return np.asarray(
                        s_work[tuple(slice(int(lo), int(hi)) for lo, hi in lead_locs)],
                        dtype=np.float64,
                    ).reshape(-1)
                if s_work.ndim == 1 and n_lead == 1:
                    return np.asarray(
                        s_work[int(lead_locs[0][0]) : int(lead_locs[0][1])],
                        dtype=np.float64,
                    )
            if chunk_loc is not None and len(chunk_loc) >= n_lead:
                if s_work.ndim == n_lead:
                    slices: list[slice] = []
                    for ax in range(n_lead):
                        d_len, b_len, n_chk = (
                            int(s_work.shape[ax]),
                            int(blk_lead[ax]),
                            len(lead_chunks[ax]),
                        )
                        if n_chk == 1 or d_len == b_len:
                            slices.append(slice(None))
                        elif d_len % n_chk == 0 and (d_len // n_chk) == b_len:
                            step = d_len // n_chk
                            slices.append(
                                slice(
                                    int(chunk_loc[ax]) * step,
                                    (int(chunk_loc[ax]) + 1) * step,
                                )
                            )
                        else:
                            raise ValueError(
                                f"cannot align scalar array length {d_len} across {n_chk} unknown chunks on axis {ax}"
                            )
                    return np.asarray(s_work[tuple(slices)], dtype=np.float64).reshape(
                        -1
                    )
                if s_work.ndim == 1 and n_lead == 1:
                    step = int(blk_lead[0])
                    c0 = int(chunk_loc[0])
                    if (
                        s_work.shape[0] % len(lead_chunks[0]) == 0
                        and (s_work.shape[0] // len(lead_chunks[0])) == step
                    ):
                        return np.asarray(
                            s_work[c0 * step : (c0 + 1) * step], dtype=np.float64
                        )
            return s_work.reshape(-1)

        def _pack_horiz(
            *blocks: np.ndarray, block_info: dict[Any, Any] | None = None
        ) -> np.ndarray:
            bi = block_info or {}
            info0 = bi.get(0) or {}
            locs = info0.get("array-location")
            chunk_loc = info0.get("chunk-location")
            blk0 = np.asarray(blocks[0])
            blk_shape = tuple(int(s) for s in blk0.shape)
            cmap: dict[str, np.ndarray] = {}
            for idx, (name, _) in enumerate(aligned_items):
                slot = dask_slots[idx]
                if slot >= 0:
                    cmap[name] = np.asarray(blocks[slot])
                elif captured[idx] is not None:
                    cmap[name] = _slice_captured_block(
                        captured[idx], locs, chunk_loc, blk_shape
                    )
            smap: dict[str, np.ndarray] = {
                sk: _slice_scalar_block(sv, locs, chunk_loc, blk_shape[:n_lead])
                for sk, sv in eager_scalar_arrays.items()
            }
            for sk, slot in scalar_dask_slots.items():
                smap[sk] = np.asarray(blocks[slot], dtype=np.float64).reshape(-1)
            evaluated = _run_eager_chunk(cmap, smap)
            box = np.empty((1,) * len(target_chunks_full), dtype=object)
            box[(0,) * len(target_chunks_full)] = evaluated
            return box

        pack_chunks = tuple((1,) * len(dc) for dc in target_chunks_full)
        packed = map_blocks_with_context(
            _pack_horiz,
            *lazy_inputs,
            context_num_threads=num_threads,
            dtype=object,
            chunks=pack_chunks,
            meta=np.empty((1,) * len(target_chunks_full), dtype=object),
        )
        res_map = {}
        drop_horiz = list(range(n_lead, len(target_chunks_full)))
        for k in horiz_outputs:
            res_map[k] = map_blocks_with_context(
                lambda blk, _k=k: blk.item()[_k],
                packed,
                context_num_threads=num_threads,
                dtype=work_dtype,
                chunks=target_chunks_full,
                meta=np.empty((0,) * len(target_chunks_full), dtype=work_dtype),
            )
        for k in scalar_outputs:
            res_map[k] = map_blocks_with_context(
                lambda blk, _k=k: blk.item()[_k],
                packed,
                context_num_threads=num_threads,
                dtype=np.float64,
                drop_axis=drop_horiz,
                chunks=lead_chunks,
                meta=np.empty((0,) * n_lead, dtype=np.float64),
            )
    else:
        eager_map = {
            name: _extract_eager_array(val)
            for name, val in aligned_items
            if val is not None
        }
        p_eager = eager_map["primary"]
        lead = p_eager.shape[:-horiz_ndim]
        nfld = int(math.prod(lead)) if lead else 1
        work_mult = 6 if isinstance(resolved_grid, RegularLatLonGrid) else 3
        if (
            nfld <= 1
            or chunk_size is None
            or (
                isinstance(chunk_size, int)
                and not isinstance(chunk_size, bool)
                and chunk_size >= nfld
            )
        ):
            _validate_chunk_size_arg(chunk_size, max(1, nfld))
            eff_chunk: int | None = None
        elif _can_monolithic_auto_slab(
            *eager_map.values(),
            nfield=nfld,
            work_dtype=work_dtype,
            chunk_size=chunk_size,
            work_mult=work_mult,
        ):
            eff_chunk = None
        else:
            eff_chunk = _resolve_effective_chunk_size(
                nfld,
                work_dtype,
                npoints,
                _default_fit_ntrunc(
                    resolved_grid
                    if isinstance(resolved_grid, GaussianGrid)
                    else _get_bridge(resolved_grid)[2],
                    None,
                ),
                chunk_size,
                name=op_name,
                n_active_fields=n_active_fields,
            )
        if nfld <= 1 or eff_chunk is None or eff_chunk >= nfld:
            smap_full = {
                sk: sv.reshape(-1) for sk, sv in scalar_arrays.items() if sv is not None
            }
            res_map = _run_eager_chunk(eager_map, smap_full)
        else:
            flat_eager = {
                k: (
                    arr
                    if (k in allow_spatial_only_names and arr.shape == horiz_shape)
                    else arr.reshape(nfld, *horiz_shape)
                )
                for k, arr in eager_map.items()
            }
            flat_scalars = {
                sk: (sv.reshape(1) if sv.size <= 1 else sv.reshape(nfld))
                for sk, sv in scalar_arrays.items()
                if sv is not None
            }
            accum: dict[str, np.ndarray] = {}
            for start, stop in _chunk_slices(nfld, eff_chunk):
                sub = {
                    k: (
                        arr
                        if (k in allow_spatial_only_names and arr.shape == horiz_shape)
                        else arr[start:stop]
                    )
                    for k, arr in flat_eager.items()
                }
                sub_s = {
                    sk: (sv if sv.size == 1 else sv[start:stop])
                    for sk, sv in flat_scalars.items()
                }
                part = _run_eager_chunk(sub, sub_s)
                for k, v in part.items():
                    if k not in accum:
                        accum[k] = (
                            np.empty((nfld, *horiz_shape), dtype=v.dtype)
                            if k in horiz_outputs
                            else np.empty((nfld,), dtype=v.dtype)
                        )
                    accum[k][start:stop] = v
            res_map = {
                k: (
                    v.reshape(*lead, *horiz_shape)
                    if k in horiz_outputs
                    else v.reshape(lead)
                )
                for k, v in accum.items()
            }

    if not is_da:
        if inv_perm is not None:
            for k in horiz_outputs:
                if k in res_map:
                    res_map[k] = res_map[k].transpose(*inv_perm)
        return res_map

    xr_mod = import_xarray()
    assert is_dataarray(primary)
    primary_v = aligned_items[0][1]
    out_ds_dims = tuple(str(d) for d in primary_v.dims)
    out_coords = {
        str(cn): coord
        for cn, coord in primary_v.coords.items()
        if {str(cd) for cd in coord.dims}.issubset(set(out_ds_dims))
    }
    lead_coords = {
        str(cn): coord
        for cn, coord in primary_v.coords.items()
        if {str(cd) for cd in coord.dims}.issubset(set(leading_dims))
    }
    base_attrs = dict(primary_v.attrs) if keep_attrs else {}
    if keep_attrs:
        hist_line = f"fullpos {op_name}"
        if constants is not None and not constants.is_default:
            ov = constants.overrides()
            if ov:
                hist_line += (
                    " constants("
                    + ", ".join(f"{k}={v:.12g}" for k, v in ov.items())
                    + ")"
                )
        base_attrs = append_history(base_attrs, hist_line)

    wrapped: dict[str, Any] = {}
    for k, val in res_map.items():
        if k in horiz_outputs:
            attrs_k = dict(base_attrs)
            if keep_attrs and k in _MASS_CORR_FIELD_ATTRS:
                attrs_k.update(_MASS_CORR_FIELD_ATTRS[k])
            da_out = xr_mod.DataArray(
                val, dims=out_ds_dims, coords=out_coords, attrs=attrs_k, name=k
            )
            if primary.dims != target_dims:
                da_out = da_out.transpose(*primary.dims)
            wrapped[k] = da_out
        else:
            wrapped[k] = xr_mod.DataArray(
                val,
                dims=tuple(leading_dims),
                coords=lead_coords,
                attrs={},
                name=k,
            )
    return wrapped


def _eval_poisson_kernel(
    flat_in: dict[str, np.ndarray],
    resolved_grid: GaussianGrid | RegularLatLonGrid,
    work_dtype: np.dtype[Any],
    *,
    ntrunc: int | None,
    include_chi: bool,
    resolved_mc: Any,
) -> dict[str, np.ndarray]:
    gg, trunc, bridge = _resolve_spectral_plan_params(resolved_grid, ntrunc)
    native_fn = load_native_fn("solve_spherical_poisson")
    rhs = flat_in["primary"]
    if bridge is not None:
        assert isinstance(resolved_grid, RegularLatLonGrid)
        fwd, bwd = bridge
        rhs_2d = (
            rhs.reshape(-1, resolved_grid.nlat, resolved_grid.nlon)
            if rhs.ndim == 2
            else rhs.reshape(resolved_grid.nlat, resolved_grid.nlon)
        )
        rhs_gg = np.asarray(fwd.regrid_values(rhs_2d, axis=-1), dtype=work_dtype)
        rhs_arg = (
            rhs_gg.reshape(-1, gg.size) if rhs.ndim == 2 else rhs_gg.reshape(gg.size)
        )
        raw = native_fn(
            rhs_arg,
            _native_pl(gg),
            trunc,
            include_chi=include_chi,
            constants=resolved_mc,
        )
        gu_gg = np.asarray(raw["grad_chi_u"]).reshape(*rhs_gg.shape)
        gv_gg = np.asarray(raw["grad_chi_v"]).reshape(*rhs_gg.shape)
        gu_ll, gv_ll = bwd.apply_vector(gu_gg, gv_gg, axis=-1)
        out: dict[str, np.ndarray] = {
            "grad_chi_u": np.asarray(gu_ll, dtype=work_dtype),
            "grad_chi_v": np.asarray(gv_ll, dtype=work_dtype),
            "global_mean_rhs": np.asarray(raw["global_mean_rhs"], dtype=np.float64),
        }
        if include_chi and "chi" in raw:
            chi_gg = np.asarray(raw["chi"]).reshape(*rhs_gg.shape)
            out["chi"] = np.asarray(
                bwd.regrid_values(chi_gg, axis=-1), dtype=work_dtype
            )
        return out
    return native_fn(
        rhs, _native_pl(gg), trunc, include_chi=include_chi, constants=resolved_mc
    )


def solve_spherical_poisson(
    rhs: Any,
    *,
    grid: Any = None,
    ntrunc: int | None = None,
    include_chi: bool = True,
    constants: MassCorrectionConstantsLike = None,
    axis: int | tuple[int, ...] = -1,
    chunk_size: int | Literal["auto"] | None = "auto",
    num_threads: int | None = None,
    keep_attrs: bool = True,
) -> dict[str, Any]:
    """Solve ``nabla^2 chi = rhs'`` globally on a Gaussian or global RegularLatLon grid."""
    resolved_mc = coerce_mass_correction_constants(constants)
    horiz_outs = (
        ("grad_chi_u", "grad_chi_v", "chi")
        if include_chi
        else ("grad_chi_u", "grad_chi_v")
    )
    return _run_horiz_batch_op(
        rhs,
        (),
        grid=grid,
        axis=axis,
        chunk_size=chunk_size,
        num_threads=num_threads,
        keep_attrs=keep_attrs,
        op_name="solve_spherical_poisson",
        n_active_fields=4 if include_chi else 3,
        horiz_outputs=horiz_outs,
        scalar_outputs=("global_mean_rhs",),
        kernel=lambda fl, rg, wd: _eval_poisson_kernel(
            fl,
            rg,
            wd,
            ntrunc=ntrunc,
            include_chi=bool(include_chi),
            resolved_mc=resolved_mc,
        ),
        constants=resolved_mc,
    )


def _eval_flux_div_kernel(
    flat_in: dict[str, np.ndarray],
    resolved_grid: GaussianGrid | RegularLatLonGrid,
    work_dtype: np.dtype[Any],
    *,
    ntrunc: int | None,
    resolved_mc: Any,
) -> dict[str, np.ndarray]:
    gg, trunc, bridge = _resolve_spectral_plan_params(resolved_grid, ntrunc)
    native_fn = load_native_fn("spectral_flux_divergence")
    fx, fy = flat_in["primary"], flat_in["fy"]
    if bridge is not None:
        assert isinstance(resolved_grid, RegularLatLonGrid)
        fwd, bwd = bridge
        sh_in = (
            (-1, resolved_grid.nlat, resolved_grid.nlon)
            if fx.ndim == 2
            else (resolved_grid.nlat, resolved_grid.nlon)
        )
        fx_gg, fy_gg = fwd.apply_vector(fx.reshape(sh_in), fy.reshape(sh_in), axis=-1)
        fx_arg = (
            np.asarray(fx_gg, dtype=work_dtype).reshape(-1, gg.size)
            if fx.ndim == 2
            else np.asarray(fx_gg, dtype=work_dtype).reshape(gg.size)
        )
        fy_arg = (
            np.asarray(fy_gg, dtype=work_dtype).reshape(-1, gg.size)
            if fy.ndim == 2
            else np.asarray(fy_gg, dtype=work_dtype).reshape(gg.size)
        )
        div_gg = np.asarray(
            native_fn(fx_arg, fy_arg, _native_pl(gg), trunc, constants=resolved_mc),
            dtype=work_dtype,
        ).reshape(*np.asarray(fx_gg).shape)
        return {"div": np.asarray(bwd.regrid_values(div_gg, axis=-1), dtype=work_dtype)}
    return {"div": native_fn(fx, fy, _native_pl(gg), trunc, constants=resolved_mc)}


def spectral_flux_divergence(
    fx: Any,
    fy: Any,
    *,
    grid: Any = None,
    ntrunc: int | None = None,
    constants: MassCorrectionConstantsLike = None,
    axis: int | tuple[int, ...] = -1,
    chunk_size: int | Literal["auto"] | None = "auto",
    num_threads: int | None = None,
    keep_attrs: bool = True,
) -> Any:
    """Compute horizontal spherical flux divergence ``nabla . (fx, fy)``."""
    resolved_mc = coerce_mass_correction_constants(constants)
    out = _run_horiz_batch_op(
        fx,
        (("fy", fy),),
        grid=grid,
        axis=axis,
        chunk_size=chunk_size,
        num_threads=num_threads,
        keep_attrs=keep_attrs,
        op_name="spectral_flux_divergence",
        n_active_fields=3,
        horiz_outputs=("div",),
        scalar_outputs=(),
        kernel=lambda fl, rg, wd: _eval_flux_div_kernel(
            fl, rg, wd, ntrunc=ntrunc, resolved_mc=resolved_mc
        ),
        constants=resolved_mc,
    )
    return out["div"]


def _eval_gpmasscor_kernel(
    flat_in: dict[str, np.ndarray],
    resolved_grid: GaussianGrid | RegularLatLonGrid,
    work_dtype: np.dtype[Any],
    *,
    mass_target: Any,
    mass_current: Any,
    mode: str | int,
    ntrunc: int | None,
    resolved_mc: Any,
    orog_gg_cache: dict[str, np.ndarray],
) -> dict[str, np.ndarray]:
    gg, trunc, bridge = _resolve_spectral_plan_params(resolved_grid, ntrunc)
    native_fn = load_native_fn("gpmasscor_surface_pressure")
    lnsp = flat_in["primary"]
    orog = flat_in.get("orog")
    mt_arr = flat_in.get("__mass_target")
    if mt_arr is None:
        mt_arr = np.asarray(mass_target, dtype=np.float64)
    mc_arr = flat_in.get("__mass_current")
    if mc_arr is None and mass_current is not None:
        mc_arr = np.asarray(mass_current, dtype=np.float64)

    if bridge is None:
        return native_fn(
            lnsp,
            _native_pl(gg),
            trunc,
            mt_arr,
            orog=orog,
            mass_current=mc_arr,
            mode=mode,
            constants=resolved_mc,
        )

    assert isinstance(resolved_grid, RegularLatLonGrid)
    fwd, bwd = bridge
    is_batched = lnsp.ndim == 2
    sh_ll = (
        (-1, resolved_grid.nlat, resolved_grid.nlon)
        if is_batched
        else (resolved_grid.nlat, resolved_grid.nlon)
    )
    lnsp_gg = fwd.regrid_values(lnsp.reshape(sh_ll), axis=-1)
    if orog is None:
        orog_arg = None
    elif orog.ndim == 1:
        cached = orog_gg_cache.get("spatial")
        if cached is None:
            re_orog = fwd.regrid_values(
                orog.reshape(resolved_grid.nlat, resolved_grid.nlon), axis=-1
            )
            cached = np.ascontiguousarray(re_orog, dtype=work_dtype).reshape(gg.size)
            orog_gg_cache["spatial"] = cached
        orog_arg = cached
    else:
        orog_gg = fwd.regrid_values(orog.reshape(sh_ll), axis=-1)
        orog_arg = np.asarray(orog_gg, dtype=work_dtype).reshape(-1, gg.size)
    sh_flat = (-1, gg.size) if is_batched else (gg.size,)
    raw = native_fn(
        np.asarray(lnsp_gg, dtype=work_dtype).reshape(sh_flat),
        _native_pl(gg),
        trunc,
        mt_arr,
        orog=orog_arg,
        mass_current=mc_arr,
        mode=mode,
        constants=resolved_mc,
    )
    sh_gg = np.asarray(lnsp_gg).shape
    dp_ll = np.asarray(
        bwd.regrid_values(np.asarray(raw["delta_ps"]).reshape(sh_gg), axis=-1),
        dtype=np.float64,
    ).reshape(lnsp.shape)
    ps_old = np.exp(np.asarray(lnsp, dtype=np.float64))
    ps_new = ps_old + dp_ll
    if np.any(ps_new <= 0.0) or not np.all(np.isfinite(ps_new)):
        raise ValueError(
            "GPMASSCOR produced non-positive surface pressure on target grid"
        )
    out: dict[str, np.ndarray] = {
        "ps_corrected": np.asarray(ps_new, dtype=work_dtype),
        "lnsp_corrected": np.asarray(np.log(ps_new), dtype=work_dtype),
        "delta_ps": np.asarray(dp_ll, dtype=work_dtype),
    }
    if "weights" in raw:
        w_ll = bwd.regrid_values(np.asarray(raw["weights"]).reshape(sh_gg), axis=-1)
        out["weights"] = np.asarray(w_ll, dtype=work_dtype)
    for k in (
        "mass_current",
        "mass_target",
        "dm",
        "dm_ratio_pct",
        "max_diff_pct",
        "rms_diff_pct",
    ):
        out[k] = np.asarray(raw[k], dtype=np.float64)
    return out


def diagnose_gpmasscor(
    lnsp: Any,
    *,
    grid: Any = None,
    orog: Any = None,
    mass_target: Any,
    mass_current: Any = None,
    mode: str | int = "weighted",
    ntrunc: int | None = None,
    constants: MassCorrectionConstantsLike = None,
    axis: int | tuple[int, ...] = -1,
    chunk_size: int | Literal["auto"] | None = "auto",
    num_threads: int | None = None,
    keep_attrs: bool = True,
) -> dict[str, Any]:
    """Apply OpenIFS CY49R1 ``GPMASSCOR`` global surface-pressure mass conservation."""
    resolved_mc = coerce_mass_correction_constants(constants)
    mode_norm = (
        str(mode).strip().lower()
        if not isinstance(mode, int)
        else ("proportional" if mode == 0 else "weighted")
    )
    horiz_outs = ["lnsp_corrected", "ps_corrected", "delta_ps"]
    if mode_norm in ("weighted", "1", "kgpmascor1"):
        horiz_outs.append("weights")
    orog_gg_cache: dict[str, np.ndarray] = {}
    return _run_horiz_batch_op(
        lnsp,
        (("orog", orog),),
        grid=grid,
        axis=axis,
        chunk_size=chunk_size,
        num_threads=num_threads,
        keep_attrs=keep_attrs,
        op_name="diagnose_gpmasscor",
        n_active_fields=6,
        horiz_outputs=horiz_outs,
        scalar_outputs=(
            "mass_current",
            "mass_target",
            "dm",
            "dm_ratio_pct",
            "max_diff_pct",
            "rms_diff_pct",
        ),
        kernel=lambda fl, rg, wd: _eval_gpmasscor_kernel(
            fl,
            rg,
            wd,
            mass_target=mass_target,
            mass_current=mass_current,
            mode=mode,
            ntrunc=ntrunc,
            resolved_mc=resolved_mc,
            orog_gg_cache=orog_gg_cache,
        ),
        constants=resolved_mc,
        allow_spatial_only_names=("orog",),
        scalar_inputs=(("mass_target", mass_target), ("mass_current", mass_current)),
    )
