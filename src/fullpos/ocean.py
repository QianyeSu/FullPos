"""Native ocean vertical coordinate interpolation and seawater density diagnostics.

Provides Pure-Rust, column-tiled (Rayon-parallel, native ``float32``/``float64``,
zero full-grid scratch allocation) ocean vertical coordinate kernels for ERA6 and
modern ocean reanalyses/models (``NEMO``/``ORCA``, ``ORAS5``, ``GLORYS``, ``ROMS``,
``MOM6``, ``CMIP6``):

- :func:`ocean_potential_density` — TEOS-10 75-term rational polynomial
  (Roquet et al. 2015), UNESCO 1983 EOS-80, and Jackett & McDougall (1995)
  potential-temperature EOS-80 density ``rho`` or potential density anomaly
  ``sigma_0``, ``sigma_2``, ``sigma_4`` [kg m-3].
- :func:`ocean_vertical_interpolate` — unified vertical remapping across:

  - ``target="depth"`` (``z`` / ``z*``): linear, monotone Fritsch–Carlson
    ``pchip``, and exact ``conservative`` layer-thickness remapping (supporting
    partial bottom cells ``e3t`` and conserving column heat/salt content to
    ``< 1e-13``).
  - ``target="sigma"`` (terrain-following ``sigma`` / ROMS & NEMO ``s``):
    on-the-fly terrain-following depth construction (``vtransform=1 | 2``) with
    linear, ``pchip``, or ``conservative`` remapping.
  - ``target="isopycnal"`` (``sigma_theta`` / ``sigma_0``, ``sigma_2``, ``sigma_4``):
    remap ocean tracers and depth ``z`` onto target potential-density surfaces
    with configurable mixed-layer inversion handling
    (``"first_crossing" | "deepest_crossing" | "monotone_envelope"``), surface
    outcropping, seafloor incropping, and strict bathymetry ``NaN`` masking.

- :func:`ocean_sigma_to_depth` — compute physical depths for ROMS/NEMO
  terrain-following ``s``-coordinate grids.

All public functions accept NumPy arrays (arbitrary axis order, native
``float32``/``float64``) and ``xarray.DataArray`` / ``xarray.Dataset`` inputs,
preserving 2D curvilinear horizontal coordinates (e.g. ORCA ``latitude`` /
``longitude``), CF-1.8 ``grid_mapping`` / CRS metadata, and CDO-style
``history``.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Sequence
from typing import TYPE_CHECKING, Any, Literal, TypeVar, cast, overload

import numpy as np

if TYPE_CHECKING:
    import xarray as xr

from ._column_layout import pack_vertical_2d, unpack_vertical_2d
from ._resource_budget import (
    OperatorCostProfile,
    map_blocks_with_context,
    resolve_slab_chunk_size,
    scoped_threads,
)
from ._xarray_compat import (
    import_xarray,
    is_dask_array,
    is_dask_xarray,
    is_dataarray,
    is_dataset,
)
from .metadata import append_history, finalize_attrs
from .native import get_native_module

_OceanFieldT = TypeVar(
    "_OceanFieldT",
    "xr.DataArray",
    "xr.Dataset",
    "np.ndarray[Any, Any]",
)

_OCEAN_VERTICAL_DIM_CANDIDATES: tuple[str, ...] = (
    "deptht",
    "depthu",
    "depthv",
    "depthw",
    "depth",
    "olevel",
    "lev",
    "z",
    "z_t",
    "z_l",
    "s_rho",
    "s_w",
    "sigma",
    "isopycnal",
    "sigma_theta",
    "rho",
    "level",
)

_TEMP_VAR_CANDIDATES: tuple[str, ...] = (
    "ct",
    "thetao",
    "votemper",
    "temperature",
    "temp",
    "to",
    "t",
)

_SAL_VAR_CANDIDATES: tuple[str, ...] = (
    "sa",
    "so",
    "vosaline",
    "salinity",
    "sal",
    "s",
)

_TARGET_ALIASES: dict[str, str] = {
    "depth": "depth",
    "z": "depth",
    "z_star": "depth",
    "z*": "depth",
    "sigma": "sigma",
    "s": "sigma",
    "s_coordinate": "sigma",
    "terrain_following": "sigma",
    "isopycnal": "isopycnal",
    "sigma_theta": "isopycnal",
    "density": "isopycnal",
    "sigma0": "isopycnal",
    "sigma2": "isopycnal",
    "sigma4": "isopycnal",
}

_TARGET_PREF_DEFAULTS: dict[str, float] = {
    "sigma0": 0.0,
    "sigma2": 2000.0,
    "sigma4": 4000.0,
}

__all__ = [
    "ArakawaCGrid",
    "agrid_to_cgrid",
    "cgrid_divergence",
    "cgrid_to_agrid",
    "cgrid_vorticity",
    "ocean_potential_density",
    "ocean_sigma_to_depth",
    "ocean_vertical_interpolate",
    "regrid_staggered_vector",
]


def _get_native() -> Any:
    return get_native_module()


def _normalize_target(target: str) -> tuple[str, float | None]:
    key = str(target).strip().lower()
    canonical = _TARGET_ALIASES.get(key)
    if canonical is None:
        raise ValueError(
            f"unknown ocean vertical target {target!r}; expected 'depth', 'isopycnal', or 'sigma'"
        )
    return canonical, _TARGET_PREF_DEFAULTS.get(key)


def _normalize_method(method: str) -> str:
    key = str(method).strip().lower()
    if key in {"linear"}:
        return "linear"
    if key in {"pchip", "cubic_hermite", "monotone_cubic"}:
        return "pchip"
    if key in {"conservative", "thickness_conservative"}:
        return "conservative"
    raise ValueError(
        f"unknown ocean vertical method {method!r}; expected 'linear', 'pchip', or 'conservative'"
    )


def _normalize_positive(positive: str | bool | None) -> bool | None:
    if positive is None:
        return None
    if isinstance(positive, bool):
        return positive
    key = str(positive).strip().lower()
    if key == "auto":
        return None
    if key == "down":
        return True
    if key == "up":
        return False
    raise ValueError(f"positive must be 'auto', 'down', or 'up', got {positive!r}")


def _infer_positive_from_da(obj: Any) -> bool | None:
    if not is_dataarray(obj):
        return None
    pos = obj.attrs.get("positive")
    if isinstance(pos, str):
        lc = pos.strip().lower()
        if lc == "down":
            return True
        if lc == "up":
            return False
    return None


def _detect_ocean_vertical_dim(obj: Any, dim: str | None) -> str:
    dims = tuple(obj.dims)
    if dim is not None:
        if dim not in dims:
            raise ValueError(f"vertical dim {dim!r} not found in dimensions {dims}")
        return dim
    for candidate in _OCEAN_VERTICAL_DIM_CANDIDATES:
        if candidate in dims:
            return candidate
    coords = getattr(obj, "coords", {})
    for d in dims:
        c = coords.get(d)
        if c is None:
            continue
        axis_attr = str(c.attrs.get("axis", "")).upper()
        pos_attr = str(c.attrs.get("positive", "")).lower()
        if axis_attr == "Z" or pos_attr in {"down", "up"}:
            return d
    raise ValueError(
        f"could not infer ocean vertical dimension from {dims}; specify dim=... explicitly"
    )


def _resolve_da_or_array(
    raw: Any,
    *,
    dataset: Any | None = None,
    expected_dims: tuple[str, ...] | None = None,
    vdim: str | None = None,
    allow_dask: bool = False,
) -> tuple[Any, Any | None]:
    """Extract a NumPy (or Dask) array (aligning xarray dims when available) and optional DataArray."""
    obj = raw
    if isinstance(raw, str):
        if dataset is None:
            raise ValueError(
                f"string field reference {raw!r} requires an xarray.Dataset input"
            )
        if raw in dataset.data_vars:
            obj = dataset[raw]
        elif raw in dataset.coords:
            obj = dataset.coords[raw]
        else:
            raise ValueError(f"variable or coordinate {raw!r} not found in Dataset")
    if is_dataarray(obj):
        if expected_dims is not None and obj.ndim > 1:
            present = tuple(d for d in expected_dims if d in obj.dims)
            if len(present) < obj.ndim:
                extras = [d for d in obj.dims if d not in expected_dims]
                if len(extras) == 1:
                    extra_dim = str(extras[0])
                    if (
                        vdim is not None
                        and vdim in expected_dims
                        and vdim not in obj.dims
                    ):
                        present = tuple(
                            extra_dim if d == vdim else d
                            for d in expected_dims
                            if d in obj.dims or d == vdim
                        )
                    else:
                        missing = [d for d in expected_dims if d not in obj.dims]
                        if len(missing) == 1:
                            present = tuple(
                                extra_dim if d == missing[0] else d
                                for d in expected_dims
                                if d in obj.dims or d == missing[0]
                            )
            if len(present) == obj.ndim and tuple(obj.dims) != present:
                obj = obj.transpose(*present)
        if allow_dask and is_dask_array(obj.data):
            return obj.data, obj
        return np.asarray(obj.values), obj
    if allow_dask and is_dask_array(obj):
        return obj, None
    return np.asarray(obj), None


def _as_dask_array(val: Any, dask_da: Any) -> Any:
    raw = val.data if is_dataarray(val) else val
    return raw if is_dask_array(raw) else dask_da.from_array(np.asarray(raw))


def _make_aux_pair(
    arr: Any | None,
    da_opt: Any | None,
    fallback_dims: tuple[str, ...],
    vdim: str,
) -> tuple[Any, tuple[str, ...]] | None:
    if arr is None:
        return None
    if da_opt is not None:
        return (arr, tuple(str(d) for d in da_opt.dims))
    if arr.ndim == 1 and vdim in fallback_dims:
        return (arr, (vdim,))
    return (arr, fallback_dims[-arr.ndim :] if arr.ndim > 0 else ())


def _locate_template_vdim(tmpl: Any, vdim: str, nlev: int) -> str:
    """Return the vertical dim name of a multi-D density/T/S template for 1D ``values``."""
    dims = tuple(str(d) for d in tmpl.dims)
    if vdim in dims:
        return vdim
    try:
        cand = _detect_ocean_vertical_dim(tmpl, None)
    except ValueError:
        cand = None
    if cand is not None and int(tmpl.sizes[cand]) == nlev:
        return cand
    same_len = [d for d in dims if int(tmpl.sizes[d]) == nlev]
    if len(same_len) == 1:
        return same_len[0]
    raise ValueError(
        f"could not locate the vertical dimension of {dims} matching 1D values along "
        f"{vdim!r} (length {nlev}); give the field a recognizable vertical dim name"
    )


def _rename_vdim_da(da: Any, old: str, new: str) -> Any:
    """Rename vertical dim ``old`` -> ``new`` on a DataArray view (no data copy)."""
    if da is None or old == new or old not in da.dims or new in da.dims:
        return da
    if new in da.coords:
        da = da.drop_vars(new)
    return da.rename({old: new})


def _effective_positive_down(
    positive_down: bool | None, src_z_arr: Any | None, src_e_arr: Any | None
) -> bool:
    """Effective depth orientation: explicit/attr value, else inferred from source depth/edges."""
    return _infer_eff_pos_down(
        positive_down,
        None if src_z_arr is None else (src_z_arr, ()),
        None if src_e_arr is None else (src_e_arr, ()),
    )


def _resolve_ocean_aux_bundle(
    *,
    dataset: Any | None,
    v_dims: tuple[str, ...],
    horiz_dims: tuple[str, ...],
    src_z_input: Any,
    target_depth: Any,
    source_edges: Any,
    target_edges: Any,
    source_thickness: Any,
    target_thickness: Any,
    bathymetry: Any,
    ssh: Any,
    pos_down: bool | None,
) -> tuple[dict[str, tuple[Any, Any | None]], bool | None]:
    vdim_cand = next((d for d in v_dims if d not in horiz_dims), None)
    resolved: dict[str, tuple[Any, Any | None]] = {}
    for key, val, exp_dims, vd in (
        ("src_z", src_z_input, v_dims, vdim_cand),
        ("dst_z", target_depth, v_dims, vdim_cand),
        ("src_e", source_edges, v_dims, vdim_cand),
        ("dst_e", target_edges, v_dims, vdim_cand),
        ("src_th", source_thickness, v_dims, vdim_cand),
        ("dst_th", target_thickness, v_dims, vdim_cand),
        ("bathy", bathymetry, horiz_dims, None),
        ("ssh", ssh, horiz_dims, None),
    ):
        resolved[key] = (
            _resolve_da_or_array(
                val,
                dataset=dataset,
                expected_dims=exp_dims,
                vdim=vd,
                allow_dask=True,
            )
            if val is not None
            else (None, None)
        )
    if pos_down is None:
        pos_down = _infer_positive_from_da(resolved["src_z"][1])
    return resolved, pos_down


def _resolve_target_coord_vals(
    levels_arr: np.ndarray | None,
    dst_z_arr: Any | None,
    dst_e_arr: Any | None,
    nout: int,
) -> np.ndarray | None:
    if levels_arr is not None and levels_arr.ndim == 1 and levels_arr.size == nout:
        return levels_arr
    if dst_z_arr is not None and dst_z_arr.ndim == 1 and dst_z_arr.size == nout:
        if is_dask_array(dst_z_arr):
            return None
        return np.asarray(dst_z_arr)
    if dst_e_arr is not None and dst_e_arr.ndim == 1 and dst_e_arr.size == nout + 1:
        if is_dask_array(dst_e_arr):
            return None
        de_np = np.asarray(dst_e_arr)
        return 0.5 * (de_np[:-1] + de_np[1:])
    if levels_arr is not None and levels_arr.ndim == 1 and levels_arr.size == nout + 1:
        return 0.5 * (levels_arr[:-1] + levels_arr[1:])
    return None


def _align_lazy_aux_to_base(
    darr: Any,
    arr_dims: tuple[str, ...],
    base_dims: tuple[str, ...],
    base_chunks: tuple[tuple[int, ...], ...],
    vdim: str | None,
    *,
    v_chunk_target: Any = -1,
) -> tuple[Any, tuple[int, ...]]:
    """Expand/rechunk a Dask auxiliary array to match ``base_dims`` without forced vertical merges when avoidable."""
    axis_map = {d: i for i, d in enumerate(arr_dims)}
    perm = [axis_map[d] for d in base_dims if d in axis_map]
    if perm != list(range(len(perm))):
        darr = darr.transpose(*perm)
    idx_tuples: list[Any] = []
    squeeze_axes: list[int] = []
    for bi, d in enumerate(base_dims):
        if d in axis_map:
            idx_tuples.append(slice(None))
        else:
            idx_tuples.append(None)
            squeeze_axes.append(bi)
    expanded = darr[tuple(idx_tuples)]
    target_chunks: dict[int, Any] = {}
    for bi, d in enumerate(base_dims):
        if d not in axis_map:
            continue
        if d == vdim:
            if v_chunk_target is None:
                continue
            if v_chunk_target == -1:
                if len(expanded.chunks[bi]) > 1:
                    target_chunks[bi] = -1
            elif expanded.chunks[bi] != v_chunk_target:
                target_chunks[bi] = v_chunk_target
        elif expanded.shape[bi] != 1 and expanded.chunks[bi] != base_chunks[bi]:
            target_chunks[bi] = base_chunks[bi]
    if target_chunks:
        expanded = expanded.rechunk(target_chunks)
    return expanded, tuple(squeeze_axes)


def _slice_aux_for_block(
    arr: np.ndarray,
    arr_dims: tuple[str, ...],
    base_dims: tuple[str, ...],
    loc: tuple[tuple[int, int], ...],
    vdim: str | None,
) -> np.ndarray:
    """Slice a NumPy auxiliary array along a Dask block's non-vertical ``array-location``."""
    base_map = {d: i for i, d in enumerate(base_dims)}
    sl: list[slice] = []
    for idx, d in enumerate(arr_dims):
        if d == vdim or arr.shape[idx] == 1:
            sl.append(slice(None))
        elif d in base_map:
            start, stop = loc[base_map[d]]
            sl.append(slice(start, stop))
        else:
            sl.append(slice(None))
    return arr[tuple(sl)]


def _edges_from_thickness(
    thickness: np.ndarray,
    axis: int,
    *,
    surface_offset: np.ndarray | float = 0.0,
    positive_down: bool = True,
) -> np.ndarray:
    """Build monotonic cell interface edges ``(..., nlev + 1, ...)`` from layer thicknesses."""
    arr = np.asarray(thickness)
    dtype = np.float32 if arr.dtype == np.float32 else np.float64
    ax = axis % arr.ndim
    nlev = arr.shape[ax]
    if nlev < 1:
        raise ValueError("thickness array must have at least 1 vertical level")
    out_shape = list(arr.shape)
    out_shape[ax] = nlev + 1
    edges = np.empty(out_shape, dtype=dtype)

    sl_top: list[int | slice] = [slice(None)] * arr.ndim
    sl_top[ax] = 0
    sl_rest: list[int | slice] = [slice(None)] * arr.ndim
    sl_rest[ax] = slice(1, None)

    off_arr = np.asarray(surface_offset, dtype=dtype)
    base: np.ndarray[Any, Any]
    if off_arr.ndim == 0:
        edges[tuple(sl_top)] = off_arr
        base = off_arr
    else:
        base_shape = list(arr.shape)
        base_shape[ax] = 1
        base = np.broadcast_to(off_arr, [d for i, d in enumerate(arr.shape) if i != ax])
        edges[tuple(sl_top)] = base
        base = base.reshape(base_shape)

    zero_val = dtype(0.0)
    base_f64: np.ndarray[Any, Any] = np.asarray(base, dtype=np.float64)
    if arr.ndim == 1 or arr.size <= 1_048_576:
        dz = np.where(np.isfinite(arr), np.maximum(arr, zero_val), zero_val)
        csum: np.ndarray[Any, Any] = np.cumsum(dz, axis=ax, dtype=np.float64)
        edges[tuple(sl_rest)] = (
            base_f64 + csum if positive_down else base_f64 - csum
        ).astype(dtype, copy=False)
    else:
        outer_ax = 0 if ax != 0 else 1
        outer_len = arr.shape[outer_ax]
        slice_elems = max(1, arr.size // max(1, outer_len))
        step = max(1, 524_288 // slice_elems)
        for i0 in range(0, outer_len, step):
            i1 = min(outer_len, i0 + step)
            sl_in: list[slice] = [slice(None)] * arr.ndim
            sl_in[outer_ax] = slice(i0, i1)
            sub = arr[tuple(sl_in)]
            dz_sub = np.where(np.isfinite(sub), np.maximum(sub, zero_val), zero_val)
            csum_sub = np.cumsum(dz_sub, axis=ax, dtype=np.float64)
            if base_f64.ndim == 0:
                b_sub = base_f64
            else:
                sl_b: list[slice] = [slice(None)] * arr.ndim
                sl_b[outer_ax] = slice(i0, i1)
                b_sub = base_f64[tuple(sl_b)]
            sl_out = list(sl_in)
            sl_out[ax] = slice(1, None)
            edges[tuple(sl_out)] = (
                b_sub + csum_sub if positive_down else b_sub - csum_sub
            ).astype(dtype, copy=False)
    return edges


def _edges_from_centers(
    centers: np.ndarray,
    axis: int,
    *,
    positive_down: bool | None = None,
) -> np.ndarray:
    """Construct cell interface edges ``(..., nlev + 1, ...)`` from cell centers."""
    arr = np.asarray(centers)
    dtype = np.float32 if arr.dtype == np.float32 else np.float64
    ax = axis % arr.ndim
    nlev = arr.shape[ax]
    if nlev < 2:
        raise ValueError(
            "method='conservative' with a single vertical level requires explicit "
            "source_edges/target_edges or source_thickness/target_thickness"
        )
    out_shape = list(arr.shape)
    out_shape[ax] = nlev + 1
    edges = np.empty(out_shape, dtype=dtype)

    def _sl(idx: int | slice) -> tuple[slice | int, ...]:
        s: list[slice | int] = [slice(None)] * arr.ndim
        s[ax] = idx
        return tuple(s)

    if arr.ndim == 1 or arr.size <= 1_048_576:
        arr_f64 = np.asarray(arr, dtype=np.float64)
        mids = 0.5 * (arr_f64[_sl(slice(0, -1))] + arr_f64[_sl(slice(1, None))])
        edges[_sl(slice(1, -1))] = mids.astype(dtype, copy=False)
    else:
        outer_ax = 0 if ax != 0 else 1
        outer_len = arr.shape[outer_ax]
        slice_elems = max(1, arr.size // max(1, outer_len))
        step = max(1, 524_288 // slice_elems)
        for i0 in range(0, outer_len, step):
            i1 = min(outer_len, i0 + step)
            sl0: list[slice] = [slice(None)] * arr.ndim
            sl0[outer_ax] = slice(i0, i1)
            sl0[ax] = slice(0, -1)
            sl1 = list(sl0)
            sl1[ax] = slice(1, None)
            sl_m = list(sl0)
            sl_m[ax] = slice(1, -1)
            a0 = np.asarray(arr[tuple(sl0)], dtype=np.float64)
            a1 = np.asarray(arr[tuple(sl1)], dtype=np.float64)
            edges[tuple(sl_m)] = (0.5 * (a0 + a1)).astype(dtype, copy=False)

    first = np.asarray(arr[_sl(0)], dtype=np.float64)
    second = np.asarray(arr[_sl(1)], dtype=np.float64)
    last = np.asarray(arr[_sl(-1)], dtype=np.float64)
    prev_last = np.asarray(arr[_sl(-2)], dtype=np.float64)

    top_ext = first - 0.5 * (second - first)
    bot_ext = last + 0.5 * (last - prev_last)

    # Infer positive-downward if not specified.
    if positive_down is None:
        if arr.ndim == 1 or arr.size <= 1_048_576:
            finite = np.asarray(arr, dtype=np.float64)
            finite = finite[np.isfinite(finite)]
            if finite.size == 0:
                pos_down = True
            else:
                pos_down = _is_positive_down_minmax(
                    float(finite.min()), float(finite.max())
                )
        else:
            f_min = math.inf
            f_max = -math.inf
            has_finite = False
            outer_ax = 0 if ax != 0 else 1
            outer_len = arr.shape[outer_ax]
            step = max(1, 524_288 // max(1, arr.size // max(1, outer_len)))
            for i0 in range(0, outer_len, step):
                i1 = min(outer_len, i0 + step)
                sl_f: list[slice] = [slice(None)] * arr.ndim
                sl_f[outer_ax] = slice(i0, i1)
                sub = arr[tuple(sl_f)]
                mask_f = np.isfinite(sub)
                if np.any(mask_f):
                    has_finite = True
                    vals_f = sub[mask_f]
                    f_min = min(f_min, float(vals_f.min()))
                    f_max = max(f_max, float(vals_f.max()))
            if not has_finite:
                pos_down = True
            else:
                pos_down = _is_positive_down_minmax(f_min, f_max)
    else:
        pos_down = positive_down

    # Clamp sea-surface interface to z = 0 when first level lies just below the surface.
    if pos_down:
        top_ext = np.where(
            (first >= 0.0) & (second > first) & (top_ext < 0.0), 0.0, top_ext
        )
        bot_ext = np.where(
            (last >= 0.0) & (prev_last > last) & (bot_ext < 0.0), 0.0, bot_ext
        )
    else:
        top_ext = np.where(
            (first <= 0.0) & (second < first) & (top_ext > 0.0), 0.0, top_ext
        )
        bot_ext = np.where(
            (last <= 0.0) & (prev_last < last) & (bot_ext > 0.0), 0.0, bot_ext
        )

    edges[_sl(0)] = top_ext.astype(dtype, copy=False)
    edges[_sl(-1)] = bot_ext.astype(dtype, copy=False)
    return edges


def _build_ocean_coords(
    source: Any,
    old_vdim: str,
    new_vdim: str,
    target_coord_values: np.ndarray | None,
    target_coord_attrs: dict[str, Any],
    nout: int,
    *,
    is_dataarray_template: bool = True,
) -> dict[str, Any]:
    """Preserve non-vertical 1D, 2D curvilinear (ORCA), and 0-D CF-1.8 CRS coordinates."""
    coords: dict[str, Any] = {}
    if target_coord_values is not None and target_coord_values.ndim == 1:
        coords[new_vdim] = (new_vdim, target_coord_values, dict(target_coord_attrs))
    else:
        coords[new_vdim] = (
            new_vdim,
            np.arange(nout, dtype=np.int64),
            dict(target_coord_attrs),
        )

    dim_map = (
        {d: (new_vdim if d == old_vdim else d) for d in source.dims}
        if is_dataarray_template
        else None
    )
    for name, coord in source.coords.items():
        if name == old_vdim or name == new_vdim or old_vdim in coord.dims:
            continue
        if dim_map is not None:
            if not all(d in dim_map for d in coord.dims):
                continue
            mapped_dims = tuple(dim_map[d] for d in coord.dims)
        else:
            mapped_dims = tuple(coord.dims)
        coords[name] = (mapped_dims, coord.values, dict(coord.attrs))
    return coords


def _target_coord_attrs(
    target: str,
    *,
    positive_down: bool | None,
    p_ref: float,
    eos: str,
) -> dict[str, Any]:
    if target == "depth":
        return {
            "standard_name": "depth",
            "long_name": "Depth",
            "units": "m",
            "axis": "Z",
            "positive": "down" if (positive_down is None or positive_down) else "up",
        }
    if target == "sigma":
        return {
            "standard_name": "ocean_s_coordinate",
            "long_name": "Terrain-following ocean sigma/s coordinate",
            "axis": "Z",
        }
    return {
        "standard_name": "sea_water_sigma_theta",
        "long_name": "Potential density anomaly",
        "units": "kg m-3",
        "axis": "Z",
        "reference_pressure_dbar": float(p_ref),
        "equation_of_state": str(eos).lower(),
    }


def _run_leading_axis_slabs(
    *,
    op_name: str,
    out_shape: tuple[int, ...],
    out_dtype: np.dtype[Any],
    n_active_fields: int,
    chunk_size: int | Literal["auto"] | None,
    num_threads: int | None,
    slice_fn: Callable[[int, int], Any],
    fixed_table_bytes: int = 0,
    slab_axis: int = 0,
) -> np.ndarray:
    """Execute an array kernel monolithically or slabbed along ``slab_axis`` under ``ResourceBudget``."""
    if len(out_shape) == 0 or 0 in out_shape:
        resolve_slab_chunk_size(
            1,
            1,
            out_dtype.itemsize,
            n_active_fields=max(1, int(n_active_fields)),
            chunk_size=chunk_size,
        )
        with scoped_threads(num_threads):
            return np.asarray(
                slice_fn(0, int(out_shape[slab_axis]) if out_shape else 0)
            )

    n_units = int(out_shape[slab_axis])
    cols_per_unit = max(1, math.prod(out_shape) // n_units)
    op_profile = OperatorCostProfile(
        name=op_name,
        fixed_table_bytes=max(0, int(fixed_table_bytes)),
        scratch_bytes_per_unit=max(1, cols_per_unit * out_dtype.itemsize),
        output_state_bytes=0,
        optimal_min_batch=1,
        optimal_max_batch=max(1, n_units),
        batch_axis_kind="level",
    )
    eff_k = resolve_slab_chunk_size(
        n_units,
        cols_per_unit,
        out_dtype.itemsize,
        n_active_fields=max(1, int(n_active_fields)),
        chunk_size=chunk_size,
        operator=op_profile,
    )
    if eff_k >= n_units:
        with scoped_threads(num_threads):
            return np.asarray(slice_fn(0, n_units))

    out = np.empty(out_shape, dtype=out_dtype)
    prefix = (slice(None),) * slab_axis
    with scoped_threads(num_threads):
        for start in range(0, n_units, eff_k):
            stop = min(n_units, start + eff_k)
            out[prefix + (slice(start, stop),)] = slice_fn(start, stop)
    return out


def _ocean_potential_density(
    t_arr: np.ndarray,
    s_arr: np.ndarray,
    p_arg: np.ndarray | None,
    p_ref_val: float,
    eos: str,
    anomaly: bool,
    *,
    chunk_size: int | Literal["auto"] | None,
    num_threads: int | None,
) -> np.ndarray:
    orig_shape = t_arr.shape
    out_dtype = np.dtype(
        np.float32
        if (
            t_arr.dtype == np.float32
            and s_arr.dtype == np.float32
            and (p_arg is None or p_arg.dtype == np.float32)
        )
        else np.float64
    )
    # Collapse leading singleton dims for "auto" so e.g. (1, nz, ny, nx) can slab along nz.
    work_shape = orig_shape
    collapsed = False
    if (
        isinstance(chunk_size, str)
        and chunk_size.strip().lower() == "auto"
        and len(orig_shape) > 1
        and orig_shape[0] == 1
        and 0 not in orig_shape
    ):
        first_non_one = next((i for i, sz in enumerate(orig_shape) if sz > 1), None)
        if first_non_one is not None and first_non_one > 0:
            work_shape = orig_shape[first_non_one:]
            t_arr = t_arr.reshape(work_shape)
            s_arr = s_arr.reshape(work_shape)
            if p_arg is not None:
                p_arg = p_arg.reshape(work_shape)
            collapsed = True

    n_fields = 3 + (1 if p_arg is not None else 0)
    native = _get_native()

    def _run_slice(start: int, stop: int) -> np.ndarray:
        if len(work_shape) == 0 or (start == 0 and stop == work_shape[0]):
            return np.asarray(
                native.ocean_potential_density(
                    t_arr,
                    s_arr,
                    p_arg,
                    p_ref_val,
                    eos,
                    bool(anomaly),
                )
            )
        return np.asarray(
            native.ocean_potential_density(
                t_arr[start:stop],
                s_arr[start:stop],
                None if p_arg is None else p_arg[start:stop],
                p_ref_val,
                eos,
                bool(anomaly),
            )
        )

    out = _run_leading_axis_slabs(
        op_name="ocean_potential_density",
        out_shape=work_shape,
        out_dtype=out_dtype,
        n_active_fields=n_fields,
        chunk_size=chunk_size,
        num_threads=num_threads,
        slice_fn=_run_slice,
    )
    return out.reshape(orig_shape) if collapsed else out


def _prenormalize_sigma_and_cs(
    s_np: np.ndarray,
    cs_np: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Pre-normalize ``s_levels`` (and ``cs``) to ``[-1, 0]`` before slabbing along ``axis=0``."""
    s_f64 = np.asarray(s_np, dtype=np.float64)
    if s_f64.ndim != 1 or s_f64.size == 0 or not np.all(np.isfinite(s_f64)):
        return s_np, cs_np
    min_s = float(np.min(s_f64))
    max_s = float(np.max(s_f64))
    unit_down = min_s >= -1.0e-12 and max_s <= 1.0 + 1.0e-12 and max_s > 0.0
    unit_up = min_s >= -1.0 - 1.0e-12 and max_s <= 1.0e-12
    if not unit_down and not unit_up:
        return s_np, cs_np
    if unit_down:
        if cs_np is not None:
            cs_f64 = np.asarray(cs_np, dtype=np.float64)
            if (
                cs_f64.ndim != 1
                or cs_f64.size != s_f64.size
                or not np.all(np.isfinite(cs_f64))
            ):
                return s_np, cs_np
            cs_norm: np.ndarray | None = -np.abs(np.asarray(cs_np))
        else:
            cs_norm = None
        s_norm = -np.asarray(s_np)
        if np.any(s_norm > 0.0):
            s_norm = np.where(s_norm > 0.0, s_norm.dtype.type(0.0), s_norm)
        return s_norm, cs_norm
    if max_s > 0.0:
        s_arr = np.asarray(s_np)
        return np.where(s_arr > 0.0, s_arr.dtype.type(0.0), s_arr), cs_np
    return s_np, cs_np


def _ocean_sigma_to_depth(
    s_np: np.ndarray,
    b_np: np.ndarray,
    z_np: np.ndarray | None,
    cs_np: np.ndarray | None,
    hc: float,
    vtransform: int,
    pos_down: bool,
    axis: int,
    *,
    chunk_size: int | Literal["auto"] | None,
    num_threads: int | None,
) -> np.ndarray:
    if z_np is not None and b_np.shape != z_np.shape:
        b_np, z_np = np.broadcast_arrays(b_np, z_np)
    s_work, cs_work = _prenormalize_sigma_and_cs(s_np, cs_np)
    horiz_shape = b_np.shape
    out_ndim = len(horiz_shape) + 1
    ax = axis % out_ndim
    nlev = int(s_work.size)
    out_shape = tuple(horiz_shape[:ax]) + (nlev,) + tuple(horiz_shape[ax:])
    out_dtype = np.dtype(
        np.float32
        if (b_np.dtype == np.float32 and (z_np is None or z_np.dtype == np.float32))
        else np.float64
    )
    native = _get_native()

    slab_axis = 0
    slice_sigma = ax == 0 and nlev > 1
    if ax == 0 and nlev == 1 and len(horiz_shape) >= 1 and horiz_shape[0] > 1:
        if isinstance(chunk_size, str) and chunk_size.strip().lower() == "auto":
            slab_axis = 1

    def _run_slice(start: int, stop: int) -> np.ndarray:
        if 0 in out_shape or (start == 0 and stop == out_shape[slab_axis]):
            return np.asarray(
                native.ocean_sigma_to_depth(
                    s_work,
                    b_np,
                    z_np,
                    cs_work,
                    float(hc),
                    int(vtransform),
                    bool(pos_down),
                    int(axis),
                )
            )
        if slice_sigma:
            return np.asarray(
                native.ocean_sigma_to_depth(
                    s_work[start:stop],
                    b_np,
                    z_np,
                    None if cs_work is None else cs_work[start:stop],
                    float(hc),
                    int(vtransform),
                    bool(pos_down),
                    int(axis),
                )
            )
        b_sl = b_np[start:stop] if b_np.shape == horiz_shape else b_np
        z_sl = (
            None
            if z_np is None
            else (z_np[start:stop] if z_np.shape == horiz_shape else z_np)
        )
        return np.asarray(
            native.ocean_sigma_to_depth(
                s_work,
                b_sl,
                z_sl,
                cs_work,
                float(hc),
                int(vtransform),
                bool(pos_down),
                int(axis),
            )
        )

    return _run_leading_axis_slabs(
        op_name="ocean_sigma_to_depth",
        out_shape=out_shape,
        out_dtype=out_dtype,
        n_active_fields=2 + (1 if z_np is not None else 0),
        chunk_size=chunk_size,
        num_threads=num_threads,
        slice_fn=_run_slice,
        slab_axis=slab_axis,
    )


@overload
def ocean_potential_density(
    temperature: xr.DataArray,
    salinity: xr.DataArray,
    *,
    pressure: Any = None,
    p_ref: float = 0.0,
    eos: str = "teos10",
    anomaly: bool = True,
    keep_attrs: bool = True,
    chunk_size: int | Literal["auto"] | None = "auto",
    num_threads: int | None = None,
) -> xr.DataArray: ...


@overload
def ocean_potential_density(
    temperature: np.ndarray[Any, Any],
    salinity: np.ndarray[Any, Any],
    *,
    pressure: Any = None,
    p_ref: float = 0.0,
    eos: str = "teos10",
    anomaly: bool = True,
    keep_attrs: bool = True,
    chunk_size: int | Literal["auto"] | None = "auto",
    num_threads: int | None = None,
) -> np.ndarray[Any, Any]: ...


def ocean_potential_density(
    temperature: Any,
    salinity: Any,
    *,
    pressure: Any = None,
    p_ref: float = 0.0,
    eos: str = "teos10",
    anomaly: bool = True,
    keep_attrs: bool = True,
    chunk_size: int | Literal["auto"] | None = "auto",
    num_threads: int | None = None,
) -> Any:
    """Compute seawater density ``rho`` or potential density anomaly ``sigma`` [kg m-3].

    Executes on the Pure-Rust Rayon-parallel kernel in ``fullpos._fullpos_rs`` with
    native ``float32`` / ``float64`` precision and zero full-grid scratch allocations.

    Parameters
    ----------
    temperature : ndarray or xarray.DataArray
        Conservative Temperature ``CT`` [deg C] for ``eos="teos10"``, in-situ or
        potential temperature ``T`` [deg C] for ``eos="eos80"``, or surface-referenced
        potential temperature ``theta_0`` [deg C] for ``eos="jm95"``.
    salinity : ndarray or xarray.DataArray
        Absolute Salinity ``SA`` [g kg-1] for ``eos="teos10"`` or Practical Salinity
        ``S`` [psu] for ``eos="eos80"`` / ``"jm95"``.
    pressure : float, ndarray, or xarray.DataArray, optional
        Sea pressure [dbar]. When omitted, evaluates potential density at constant
        reference pressure ``p_ref`` (e.g., ``0.0`` for ``sigma_0``, ``2000.0`` for
        ``sigma_2``, ``4000.0`` for ``sigma_4``).
    p_ref : float, default 0.0
        Reference sea pressure [dbar] used when ``pressure is None``.
    eos : {"teos10", "eos80", "jm95"}, default "teos10"
        Equation of state:
        - ``"teos10"``: Roquet et al. (2015) 75-term TEOS-10 rational polynomial.
        - ``"eos80"``: UNESCO 1983 (Fofonoff & Millard 1983) EOS-80.
        - ``"jm95"``: Jackett & McDougall (1995) potential-temperature EOS-80.
    anomaly : bool, default True
        If ``True``, return density anomaly ``sigma = rho - 1000`` [kg m-3];
        if ``False``, return full seawater density ``rho`` [kg m-3].
    keep_attrs : bool, default True
        Preserve compatible attributes (such as CF-1.8 ``grid_mapping``) on
        ``xarray.DataArray`` outputs.

    Returns
    -------
    ndarray or xarray.DataArray
        Seawater density or potential density anomaly in [kg m-3], preserving
        input precision (``float32`` / ``float64``) and ``xarray`` coordinates.
    """
    is_xr = is_dataarray(temperature) or is_dataarray(salinity)
    attrs_source = (
        temperature
        if is_dataarray(temperature)
        else (salinity if is_dataarray(salinity) else None)
    )
    template = attrs_source
    coord_sources: list[Any] = []

    has_dask_input = (
        is_dask_xarray(temperature)
        or is_dask_xarray(salinity)
        or is_dask_array(temperature)
        or is_dask_array(salinity)
        or (
            pressure is not None
            and (is_dask_xarray(pressure) or is_dask_array(pressure))
        )
    )

    p_ref_val = float(p_ref)
    p_is_scalar = pressure is None or np.ndim(pressure) == 0
    if not p_is_scalar:
        p_raw = pressure
    else:
        p_raw = None
        if pressure is not None:
            p_ref_val = float(np.asarray(pressure).item())

    if is_xr:
        if (
            is_dataarray(temperature)
            and is_dataarray(salinity)
            and salinity.ndim == temperature.ndim
            and salinity.dims != temperature.dims
        ):
            # Renamed single-axis compatibility (e.g. ``depth`` vs ``deptht``).
            sal_extra = [d for d in salinity.dims if d not in temperature.dims]
            tmpl_missing = [d for d in temperature.dims if d not in salinity.dims]
            if (
                len(sal_extra) == 1
                and len(tmpl_missing) == 1
                and salinity.sizes[sal_extra[0]] == temperature.sizes[tmpl_missing[0]]
            ):
                old_dim, new_dim = sal_extra[0], tmpl_missing[0]
                if old_dim in salinity.coords and new_dim in temperature.coords:
                    salinity = salinity.drop_vars([old_dim])
                salinity = salinity.rename({old_dim: new_dim})

        da_inputs: list[tuple[str, Any]] = []
        if is_dataarray(temperature):
            da_inputs.append(("t", temperature))
        if is_dataarray(salinity):
            da_inputs.append(("s", salinity))
        if p_raw is not None and is_dataarray(p_raw):
            da_inputs.append(("p", p_raw))

        if len(da_inputs) >= 2:
            xr = import_xarray()
            ordered = sorted(da_inputs, key=lambda item: -item[1].ndim)
            bcast_das = xr.broadcast(*(da for _, da in ordered))
            bcast_map = {k: da for (k, _), da in zip(ordered, bcast_das, strict=False)}
            if "t" in bcast_map:
                temperature = bcast_map["t"]
            if "s" in bcast_map:
                salinity = bcast_map["s"]
            if "p" in bcast_map:
                p_raw = bcast_map["p"]
            template = bcast_das[0]
            coord_sources = [bcast_map[k] for k in ("t", "s", "p") if k in bcast_map]
        else:
            template = da_inputs[0][1]
            coord_sources = [template]

    if has_dask_input:
        import dask.array as dask_da

        to_bcast = [
            _as_dask_array(temperature, dask_da),
            _as_dask_array(salinity, dask_da),
        ]
        if p_raw is not None:
            to_bcast.append(_as_dask_array(p_raw, dask_da))
        bcast = dask_da.broadcast_arrays(*to_bcast)
        t_dask, s_dask = bcast[0], bcast[1]
        p_dask = bcast[2] if p_raw is not None else None
        out_dtype = (
            np.float32
            if (
                np.dtype(t_dask.dtype) == np.float32
                and np.dtype(s_dask.dtype) == np.float32
                and (p_dask is None or np.dtype(p_dask.dtype) == np.float32)
            )
            else np.float64
        )
        p_arg: Any = p_dask

        def _density_block(
            tb: np.ndarray, sb: np.ndarray, *pb: np.ndarray
        ) -> np.ndarray:
            return _ocean_potential_density(
                np.asarray(tb),
                np.asarray(sb),
                None if not pb else np.asarray(pb[0]),
                p_ref_val,
                eos,
                bool(anomaly),
                chunk_size=chunk_size,
                num_threads=num_threads,
            )

        if p_dask is not None:
            out = map_blocks_with_context(
                _density_block,
                t_dask,
                s_dask,
                p_dask,
                context_num_threads=num_threads,
                dtype=out_dtype,
            )
        else:
            out = map_blocks_with_context(
                _density_block,
                t_dask,
                s_dask,
                context_num_threads=num_threads,
                dtype=out_dtype,
            )
    else:
        t_arr = np.asarray(
            temperature.values if is_dataarray(temperature) else temperature
        )
        s_arr = np.asarray(salinity.values if is_dataarray(salinity) else salinity)
        if t_arr.shape != s_arr.shape:
            t_arr, s_arr = np.broadcast_arrays(t_arr, s_arr)

        p_arg = None
        if p_raw is not None:
            p_np = np.asarray(p_raw.values if is_dataarray(p_raw) else p_raw)
            if p_np.shape != t_arr.shape:
                p_np = np.broadcast_to(p_np, t_arr.shape)
            p_arg = p_np

        out = _ocean_potential_density(
            t_arr,
            s_arr,
            p_arg,
            p_ref_val,
            eos,
            bool(anomaly),
            chunk_size=chunk_size,
            num_threads=num_threads,
        )

    if not is_xr:
        return out

    assert template is not None and attrs_source is not None
    xr = import_xarray()
    updates: dict[str, Any] = {}
    if anomaly:
        if p_arg is None and p_ref_val == 0.0:
            name = "sigma0"
            updates["standard_name"] = "sea_water_sigma_theta"
            updates["long_name"] = "Potential density anomaly referenced to 0 dbar"
        elif p_arg is None and p_ref_val == 2000.0:
            name = "sigma2"
            updates["standard_name"] = "sea_water_sigma_theta"
            updates["long_name"] = "Potential density anomaly referenced to 2000 dbar"
        elif p_arg is None and p_ref_val == 4000.0:
            name = "sigma4"
            updates["standard_name"] = "sea_water_sigma_theta"
            updates["long_name"] = "Potential density anomaly referenced to 4000 dbar"
        else:
            name = "sigma"
            updates["standard_name"] = (
                "sea_water_sigma_theta" if p_arg is None else "sea_water_sigma_t"
            )
            updates["long_name"] = "Seawater density anomaly"
    else:
        name = "rho"
        updates["standard_name"] = (
            "sea_water_potential_density" if p_arg is None else "sea_water_density"
        )
        updates["long_name"] = (
            "Seawater potential density" if p_arg is None else "Seawater density"
        )

    updates["units"] = "kg m-3"
    updates["equation_of_state"] = str(eos).lower()
    if p_arg is None:
        updates["reference_pressure_dbar"] = p_ref_val
    attrs = finalize_attrs(
        attrs_source.attrs,
        keep_attrs=keep_attrs,
        drop_attrs=("standard_name", "long_name", "units"),
        updates=updates,
        history_entry=(
            f"fullpos ocean_potential_density eos={str(eos).lower()} "
            f"p_ref={p_ref_val:g} anomaly={bool(anomaly)}"
        ),
    )

    coords: dict[Any, Any] = {}
    for src_da in coord_sources:
        for k, c in src_da.coords.items():
            if k not in coords:
                coords[k] = (tuple(c.dims), c.values, dict(c.attrs))
    return xr.DataArray(out, dims=template.dims, coords=coords, attrs=attrs, name=name)


def ocean_sigma_to_depth(
    s_levels: Any,
    bathymetry: Any,
    *,
    ssh: Any = None,
    cs: Any = None,
    hc: float = 0.0,
    vtransform: int = 2,
    positive: str = "down",
    axis: int = 0,
    keep_attrs: bool = True,
    chunk_size: int | Literal["auto"] | None = "auto",
    num_threads: int | None = None,
) -> Any:
    """Compute physical ocean depths from terrain-following ``sigma`` / ROMS ``s``-coordinates.

    Supports both simple linear sigma (``cs=None``) and stretched ROMS/NEMO
    ``s``-coordinates (``vtransform=2`` Shchepetkin & McWilliams 2005 default, or
    ``vtransform=1`` Song & Haidvogel 1994) for ``s_levels`` in ``[-1, 0]`` or ``[0, 1]``.
    """
    pos_down = _normalize_positive(positive)
    if pos_down is None:
        pos_down = True

    is_xr = is_dataarray(bathymetry) or is_dataarray(ssh)
    s_np = np.asarray(s_levels.values if is_dataarray(s_levels) else s_levels)
    cs_np = None if cs is None else np.asarray(cs.values if is_dataarray(cs) else cs)

    bathy_in: Any = bathymetry
    ssh_in: Any = ssh
    template: Any = (
        ssh
        if (
            is_dataarray(ssh)
            and (not is_dataarray(bathymetry) or ssh.ndim > bathymetry.ndim)
        )
        else bathymetry
    )
    if is_dataarray(bathymetry) and is_dataarray(ssh):
        b_dims = tuple(str(d) for d in bathymetry.dims)
        s_dims = tuple(str(d) for d in ssh.dims)

        def _align_da_to(da: Any, target_dims: tuple[str, ...]) -> Any:
            d_names = tuple(str(d) for d in da.dims)
            present = tuple(d for d in target_dims if d in d_names)
            if d_names != present:
                da = da.transpose(*present)
            raw = da.data if is_dask_xarray(da) else np.asarray(da.values)
            if len(present) < len(target_dims):
                idx = tuple(slice(None) if d in d_names else None for d in target_dims)
                return raw[idx]
            return raw

        if set(s_dims).issubset(b_dims):
            template = bathymetry
            ssh_in = _align_da_to(ssh, b_dims)
        elif set(b_dims).issubset(s_dims):
            template = ssh
            bathy_in = _align_da_to(bathymetry, s_dims)
        elif set(b_dims) & set(s_dims):
            xr = import_xarray()
            bathy_in, ssh_in = xr.broadcast(bathymetry, ssh)
            template = bathy_in

    has_dask = (
        is_dask_xarray(bathy_in)
        or is_dask_array(bathy_in)
        or (ssh_in is not None and (is_dask_xarray(ssh_in) or is_dask_array(ssh_in)))
    )

    if has_dask:
        import dask.array as dask_da

        b_dask = _as_dask_array(bathy_in, dask_da)
        if ssh_in is not None:
            z_dask_in = _as_dask_array(ssh_in, dask_da)
            b_dask, z_dask = dask_da.broadcast_arrays(b_dask, z_dask_in)
        else:
            z_dask = None

        out_ndim = b_dask.ndim + 1
        ax = axis % out_ndim
        out_chunks = (
            tuple(b_dask.chunks[:ax]) + ((int(s_np.size),),) + tuple(b_dask.chunks[ax:])
        )
        out_dtype = (
            np.float32
            if (
                np.dtype(b_dask.dtype) == np.float32
                and (z_dask is None or np.dtype(z_dask.dtype) == np.float32)
            )
            else np.float64
        )

        def _sigma_block(bb: np.ndarray, *zb: np.ndarray) -> np.ndarray:
            return _ocean_sigma_to_depth(
                s_np,
                np.asarray(bb),
                None if not zb else np.asarray(zb[0]),
                cs_np,
                float(hc),
                int(vtransform),
                bool(pos_down),
                int(axis),
                chunk_size=chunk_size,
                num_threads=num_threads,
            )

        if z_dask is not None:
            out = map_blocks_with_context(
                _sigma_block,
                b_dask,
                z_dask,
                context_num_threads=num_threads,
                new_axis=ax,
                chunks=out_chunks,
                dtype=out_dtype,
            )
        else:
            out = map_blocks_with_context(
                _sigma_block,
                b_dask,
                context_num_threads=num_threads,
                new_axis=ax,
                chunks=out_chunks,
                dtype=out_dtype,
            )
    else:
        b_np = np.asarray(bathy_in.values if is_dataarray(bathy_in) else bathy_in)
        z_np = (
            None
            if ssh_in is None
            else np.asarray(ssh_in.values if is_dataarray(ssh_in) else ssh_in)
        )
        if z_np is not None and b_np.shape != z_np.shape:
            b_np, z_np = np.broadcast_arrays(b_np, z_np)

        out = _ocean_sigma_to_depth(
            s_np,
            b_np,
            z_np,
            cs_np,
            float(hc),
            int(vtransform),
            bool(pos_down),
            int(axis),
            chunk_size=chunk_size,
            num_threads=num_threads,
        )

    if not is_xr:
        return out

    xr = import_xarray()
    vdim = (
        s_levels.dims[0] if (is_dataarray(s_levels) and s_levels.ndim == 1) else "sigma"
    )
    out_ndim = template.ndim + 1
    ax = axis % out_ndim
    out_dims = tuple(template.dims[:ax]) + (vdim,) + tuple(template.dims[ax:])
    coords: dict[Any, Any] = {
        k: (tuple(c.dims), c.values, dict(c.attrs)) for k, c in template.coords.items()
    }
    coords[vdim] = (vdim, s_np, {"standard_name": "ocean_s_coordinate", "axis": "Z"})
    attrs = finalize_attrs(
        None,
        keep_attrs=keep_attrs,
        updates={
            "standard_name": "depth",
            "long_name": "Physical depth of terrain-following sigma/s levels",
            "units": "m",
            "positive": "down" if pos_down else "up",
        },
        history_entry=f"fullpos ocean_sigma_to_depth vtransform={int(vtransform)}",
    )
    return xr.DataArray(out, dims=out_dims, coords=coords, attrs=attrs, name="depth")


def _auto_detect_dataset_ts(ds: Any, vdim: str) -> tuple[Any, Any]:
    temp_da = None
    sal_da = None
    for name in _TEMP_VAR_CANDIDATES:
        if name in ds.data_vars and vdim in ds[name].dims:
            temp_da = ds[name]
            break
    for name in _SAL_VAR_CANDIDATES:
        if name in ds.data_vars and vdim in ds[name].dims:
            sal_da = ds[name]
            break
    if temp_da is None or sal_da is None:
        raise ValueError(
            "target='isopycnal' requires density=... or (temperature=..., salinity=...) "
            "(could not auto-detect temperature and salinity variables in Dataset)"
        )
    return temp_da, sal_da


def _interpolate_core(
    values_arr: np.ndarray,
    *,
    target_kind: str,
    method_kind: str,
    axis: int,
    levels_arr: np.ndarray | None,
    src_z_arr: np.ndarray | None,
    dst_z_arr: np.ndarray | None,
    src_edges_arr: np.ndarray | None,
    dst_edges_arr: np.ndarray | None,
    src_thick_arr: np.ndarray | None,
    dst_thick_arr: np.ndarray | None,
    density_arr: np.ndarray | None,
    bathy_arr: np.ndarray | None,
    ssh_arr: np.ndarray | None,
    cs_arr: np.ndarray | None,
    hc: float,
    vtransform: int,
    positive_down: bool | None,
    inversion_mode: str,
    extrapolate: str,
) -> np.ndarray:
    native = _get_native()

    if target_kind == "isopycnal":
        if method_kind == "conservative":
            raise ValueError(
                "method='conservative' is supported for target='depth' and target='sigma'; "
                "use method='linear' or 'pchip' for target='isopycnal'"
            )
        if density_arr is None:
            raise ValueError(
                "target='isopycnal' requires density=... or (temperature=..., salinity=...)"
            )
        target_sig = dst_z_arr if dst_z_arr is not None else levels_arr
        if target_sig is None:
            raise ValueError(
                "target='isopycnal' requires target sigma levels via levels=..."
            )
        return native.ocean_vertical_interp_isopycnal(
            values_arr,
            density_arr,
            target_sig,
            int(axis),
            method_kind,
            inversion_mode,
            extrapolate,
        )

    if target_kind == "sigma":
        if bathy_arr is not None and (
            levels_arr is not None or dst_edges_arr is not None
        ):
            s_arg = (
                dst_edges_arr
                if (method_kind == "conservative" and dst_edges_arr is not None)
                else levels_arr
            )
            if s_arg is None:
                raise ValueError(
                    "target='sigma' requires levels=... (or target_edges=... for conservative)"
                )
            if method_kind == "conservative":
                if src_edges_arr is not None:
                    se = src_edges_arr
                elif src_thick_arr is not None:
                    se = _edges_from_thickness(
                        src_thick_arr,
                        axis=0 if src_thick_arr.ndim == 1 else axis,
                        surface_offset=0.0
                        if ssh_arr is None
                        else (
                            -ssh_arr
                            if (positive_down is None or positive_down)
                            else ssh_arr
                        ),
                        positive_down=True if positive_down is None else positive_down,
                    )
                elif src_z_arr is not None:
                    se = _edges_from_centers(
                        src_z_arr,
                        axis=0 if src_z_arr.ndim == 1 else axis,
                        positive_down=positive_down,
                    )
                else:
                    raise ValueError(
                        "method='conservative' requires source_edges=..., source_thickness=..., or source_depth=..."
                    )
                # If caller passed cell-center s_levels instead of nout+1 s_edges, construct edges.
                if dst_edges_arr is None and s_arg.ndim == 1 and s_arg.size >= 2:

                    def _sigma_edges_and_clip(arr: np.ndarray) -> np.ndarray:
                        pos_down = (
                            float(np.min(arr)) >= -1.0e-12 and float(np.max(arr)) > 0.0
                        )
                        edges = _edges_from_centers(arr, axis=0, positive_down=pos_down)
                        lo, hi = (0.0, 1.0) if pos_down else (-1.0, 0.0)
                        return np.clip(
                            edges, edges.dtype.type(lo), edges.dtype.type(hi)
                        )

                    s_edges = _sigma_edges_and_clip(s_arg)
                    if (
                        cs_arr is not None
                        and cs_arr.ndim == 1
                        and cs_arr.size == s_arg.size
                    ):
                        cs_arr = _sigma_edges_and_clip(cs_arr)
                    s_arg = s_edges
                return native.ocean_vertical_interp_sigma(
                    values_arr,
                    se,
                    s_arg,
                    bathy_arr,
                    int(axis),
                    "conservative",
                    extrapolate,
                    ssh_arr,
                    cs_arr,
                    float(hc),
                    int(vtransform),
                    positive_down,
                )
            if src_z_arr is None:
                raise ValueError("target='sigma' requires source_depth=...")
            return native.ocean_vertical_interp_sigma(
                values_arr,
                src_z_arr,
                s_arg,
                bathy_arr,
                int(axis),
                method_kind,
                extrapolate,
                ssh_arr,
                cs_arr,
                float(hc),
                int(vtransform),
                positive_down,
            )
        # Fall through to explicit target_depth / target_edges when precomputed sigma depths are provided.
        if dst_z_arr is None and dst_edges_arr is None and dst_thick_arr is None:
            raise ValueError(
                "target='sigma' requires either (levels=..., bathymetry=...) or precomputed target_depth=..."
            )

    # target == "depth" (or target == "sigma" with precomputed target_depth/target_edges)
    if method_kind == "conservative":
        if src_edges_arr is not None:
            se = src_edges_arr
        elif src_thick_arr is not None:
            se = _edges_from_thickness(
                src_thick_arr,
                axis=0 if src_thick_arr.ndim == 1 else axis,
                positive_down=True if positive_down is None else positive_down,
            )
        elif src_z_arr is not None:
            se = _edges_from_centers(
                src_z_arr,
                axis=0 if src_z_arr.ndim == 1 else axis,
                positive_down=positive_down,
            )
        else:
            raise ValueError(
                "method='conservative' requires source_edges=..., source_thickness=..., or source_depth=..."
            )

        if dst_edges_arr is not None:
            de = dst_edges_arr
        elif dst_thick_arr is not None:
            de = _edges_from_thickness(
                dst_thick_arr,
                axis=0 if dst_thick_arr.ndim == 1 else axis,
                positive_down=True if positive_down is None else positive_down,
            )
        else:
            centers = dst_z_arr if dst_z_arr is not None else levels_arr
            if centers is None:
                raise ValueError(
                    "method='conservative' requires target_edges=..., target_thickness=..., target_depth=..., or levels=..."
                )
            de = _edges_from_centers(
                centers,
                axis=0 if centers.ndim == 1 else axis,
                positive_down=positive_down,
            )
        return native.ocean_conservative_remap_depth(
            values_arr,
            se,
            de,
            int(axis),
            bathy_arr,
            positive_down,
        )

    if src_z_arr is None:
        raise ValueError(f"target={target_kind!r} requires source_depth=...")
    dst_arg = dst_z_arr if dst_z_arr is not None else levels_arr
    if dst_arg is None:
        raise ValueError(
            f"target={target_kind!r} requires levels=... or target_depth=..."
        )
    return native.ocean_vertical_interp_depth(
        values_arr,
        src_z_arr,
        dst_arg,
        int(axis),
        method_kind,
        extrapolate,
        bathy_arr,
        positive_down,
    )


def _infer_interp_nout(
    *,
    target_kind: str,
    method_kind: str,
    axis: int,
    vdim: str | None = None,
    base_ndim: int | None = None,
    levels_arr: np.ndarray | None,
    src_z: Any | None,
    dst_z: Any | None,
    src_e: Any | None,
    dst_e: Any | None,
    src_th: Any | None,
    dst_th: Any | None,
    dens: Any | None,
    bathy: Any | None,
) -> int:
    """Determine vertical output dimension size and eagerly validate required args."""

    def _entry_arr(entry: Any | None) -> Any | None:
        return entry[0] if isinstance(entry, tuple) else entry

    def _dim_len(entry: Any, ax: int) -> int:
        if isinstance(entry, tuple):
            arr, dims = entry
            if vdim is not None and vdim in dims:
                return int(arr.shape[dims.index(vdim)])
        else:
            arr = entry
        if arr.ndim == 1:
            return int(arr.shape[0])
        if base_ndim is not None and arr.ndim < base_ndim:
            adj_ax = ax - (base_ndim - arr.ndim)
            if 0 <= adj_ax < arr.ndim:
                return int(arr.shape[adj_ax])
        return int(arr.shape[ax])

    if target_kind == "isopycnal":
        if method_kind == "conservative":
            raise ValueError(
                "method='conservative' is supported for target='depth' and target='sigma'; "
                "use method='linear' or 'pchip' for target='isopycnal'"
            )
        if _entry_arr(dens) is None:
            raise ValueError(
                "target='isopycnal' requires density=... or (temperature=..., salinity=...)"
            )
        target_sig = dst_z if _entry_arr(dst_z) is not None else levels_arr
        if _entry_arr(target_sig) is None:
            raise ValueError(
                "target='isopycnal' requires target sigma levels via levels=..."
            )
        return _dim_len(target_sig, axis)

    if target_kind == "sigma":
        if _entry_arr(bathy) is not None and (
            levels_arr is not None or _entry_arr(dst_e) is not None
        ):
            dst_e_arr = _entry_arr(dst_e)
            s_arg = (
                dst_e
                if (method_kind == "conservative" and dst_e_arr is not None)
                else levels_arr
            )
            if _entry_arr(s_arg) is None:
                raise ValueError(
                    "target='sigma' requires levels=... (or target_edges=... for conservative)"
                )
            if method_kind == "conservative":
                if (
                    _entry_arr(src_e) is None
                    and _entry_arr(src_th) is None
                    and _entry_arr(src_z) is None
                ):
                    raise ValueError(
                        "method='conservative' requires source_edges=..., source_thickness=..., or source_depth=..."
                    )
                if dst_e_arr is not None and not (
                    dst_e_arr.ndim == 1 and dst_e_arr.size >= 2
                ):
                    return _dim_len(dst_e, axis) - 1
                if dst_e_arr is not None:
                    return int(dst_e_arr.size) - 1
                return (
                    int(levels_arr.size)
                    if levels_arr is not None
                    else _dim_len(s_arg, axis)
                )
            if _entry_arr(src_z) is None:
                raise ValueError("target='sigma' requires source_depth=...")
            return _dim_len(s_arg, axis)
        if (
            _entry_arr(dst_z) is None
            and _entry_arr(dst_e) is None
            and _entry_arr(dst_th) is None
        ):
            raise ValueError(
                "target='sigma' requires either (levels=..., bathymetry=...) or precomputed target_depth=..."
            )

    if method_kind == "conservative":
        if (
            _entry_arr(src_e) is None
            and _entry_arr(src_th) is None
            and _entry_arr(src_z) is None
        ):
            raise ValueError(
                "method='conservative' requires source_edges=..., source_thickness=..., or source_depth=..."
            )
        if _entry_arr(dst_e) is not None:
            return _dim_len(dst_e, axis) - 1
        if _entry_arr(dst_th) is not None:
            return _dim_len(dst_th, axis)
        centers = dst_z if _entry_arr(dst_z) is not None else levels_arr
        if _entry_arr(centers) is None:
            raise ValueError(
                "method='conservative' requires target_edges=..., target_thickness=..., target_depth=..., or levels=..."
            )
        return _dim_len(centers, axis)

    if _entry_arr(src_z) is None:
        raise ValueError(f"target={target_kind!r} requires source_depth=...")
    dst_arg = dst_z if _entry_arr(dst_z) is not None else levels_arr
    if _entry_arr(dst_arg) is None:
        raise ValueError(
            f"target={target_kind!r} requires levels=... or target_depth=..."
        )
    return _dim_len(dst_arg, axis)


def _is_positive_down_minmax(min_v: float, max_v: float) -> bool:
    """Match Rust ``infer_positive_down`` heuristic from finite min/max depth values."""
    return not (min_v < 0.0 and (max_v <= 0.0 or abs(max_v) < abs(min_v)))


def _infer_positive_down_arr(arr: np.ndarray) -> bool:
    """Match Rust ``infer_positive_down`` heuristic on a sampled coordinate array."""
    flat = np.asarray(arr, dtype=np.float64).ravel()
    if flat.size == 0:
        return True
    step = max(1, flat.size // 2048)
    sample = flat[::step]
    finite = sample[np.isfinite(sample)]
    if finite.size == 0 and step > 1:
        finite = flat[np.isfinite(flat)]
    if finite.size == 0:
        return True
    return _is_positive_down_minmax(float(finite.min()), float(finite.max()))


def _infer_positive_down_delayed(c_arr: Any, lazy_mod: Any) -> Any:
    """Return a ``dask.delayed`` bool inferring ``positive_down`` lazily across a Dask array."""
    import dask

    if c_arr.ndim <= 1 or c_arr.size <= 65536:
        return dask.delayed(_infer_positive_down_arr)(c_arr)

    def _blk_minmax(blk: np.ndarray) -> np.ndarray:
        arr = np.asarray(blk, dtype=np.float64).ravel()
        step = max(1, arr.size // 2048)
        sample = arr[::step]
        finite = sample[np.isfinite(sample)]
        if finite.size == 0 and step > 1:
            finite = arr[np.isfinite(arr)]
        out_shape = (1,) * blk.ndim + (2,)
        if finite.size == 0:
            return np.array([math.inf, -math.inf], dtype=np.float64).reshape(out_shape)
        return np.array(
            [float(finite.min()), float(finite.max())], dtype=np.float64
        ).reshape(out_shape)

    def _reduce_minmax(pairs: np.ndarray) -> bool:
        mins = pairs[..., 0]
        maxs = pairs[..., 1]
        finite_mins = mins[np.isfinite(mins)]
        finite_maxs = maxs[np.isfinite(maxs)]
        if finite_mins.size == 0 or finite_maxs.size == 0:
            return True
        return _is_positive_down_minmax(
            float(finite_mins.min()), float(finite_maxs.max())
        )

    out_chunks = tuple((1,) * len(c) for c in c_arr.chunks) + ((2,),)
    pairs_d = map_blocks_with_context(
        _blk_minmax,
        c_arr,
        chunks=out_chunks,
        new_axis=c_arr.ndim,
        dtype=np.float64,
    )
    return dask.delayed(_reduce_minmax)(pairs_d)


def _ocean_interp_cost_profile(
    *,
    name: str,
    nlev: int,
    ncol: int,
    nout: int,
    itemsize: int,
    n_active_fields: int,
    is_pchip: bool = False,
    is_conservative: bool = False,
) -> OperatorCostProfile:
    per_col_state = max(1, nout) * (16 if is_conservative else 9) + (
        80 if is_pchip else 40
    )
    return OperatorCostProfile(
        name=name,
        fixed_table_bytes=max(0, int(ncol) * 8),
        scratch_bytes_per_unit=max(
            1, int(ncol) * max(1, int(itemsize)) * max(1, int(n_active_fields))
        ),
        output_state_bytes=max(0, int(ncol) * per_col_state),
        optimal_min_batch=1,
        optimal_max_batch=max(64, int(nlev)),
        batch_axis_kind="level",
    )


def _plan_ocean_interp_slab_k(
    *,
    nlev: int,
    ncol: int,
    nout: int,
    itemsize: int,
    n_active_fields: int,
    target_kind: str,
    method_kind: str,
    chunk_size: int | Literal["auto"] | None,
) -> int:
    op_profile = _ocean_interp_cost_profile(
        name=f"ocean_vertical_interpolate_{target_kind}_{method_kind}",
        nlev=nlev,
        ncol=ncol,
        nout=nout,
        itemsize=itemsize,
        n_active_fields=n_active_fields,
        is_pchip=(method_kind == "pchip"),
        is_conservative=(method_kind == "conservative"),
    )
    return resolve_slab_chunk_size(
        max(1, int(nlev)),
        max(1, int(ncol)),
        max(1, int(itemsize)),
        n_active_fields=max(1, int(n_active_fields)),
        chunk_size=chunk_size,
        operator=op_profile,
    )


def _can_use_ocean_stream_accumulator(
    *,
    target_kind: str,
    method_kind: str,
    extrapolate: str,
    density_anomaly: bool,
    has_src_z: bool,
    src_z_ndim: int,
    has_src_e: bool,
    has_src_th: bool,
    has_dst: bool,
    has_dens: bool,
    has_ts: bool,
    eff_pos_down: bool,
    auto_stream: bool | None,
) -> bool:
    if auto_stream is False:
        return False
    if target_kind == "depth":
        if not has_dst:
            return False
        if method_kind == "conservative":
            return has_src_e or has_src_th or (has_src_z and src_z_ndim == 1)
        if method_kind in ("linear", "pchip"):
            if not has_src_z:
                return False
            if extrapolate == "clamp" and not eff_pos_down:
                return False
            return True
        return False
    if target_kind == "isopycnal":
        return (
            method_kind == "linear"
            and bool(density_anomaly)
            and extrapolate == "nan"
            and (not has_dens)
            and has_ts
            and has_dst
        )
    return False


def _should_stream_isopycnal_direct(
    *objs: Any,
    vdim: str | None,
    axis_hint: int | None = None,
    method_kind: str,
    density_anomaly: bool,
    extrapolate: str,
    auto_stream: bool | None,
    chunk_size: int | Literal["auto"] | None,
    nout: int = 1,
) -> bool:
    if not (
        method_kind == "linear"
        and bool(density_anomaly)
        and extrapolate == "nan"
        and auto_stream is not False
    ):
        return False
    if auto_stream is True:
        return True
    ref_obj: Any = None
    ref_raw: Any = None
    for obj in objs:
        if obj is None:
            continue
        raw = obj.data if is_dataarray(obj) else obj
        if is_dask_array(raw):
            v_ax = (
                obj.dims.index(vdim)
                if (is_dataarray(obj) and vdim in obj.dims)
                else axis_hint
            )
            if v_ax is not None and 0 <= v_ax < raw.ndim and len(raw.chunks[v_ax]) > 1:
                return True
        if ref_raw is None or getattr(raw, "ndim", 0) > getattr(ref_raw, "ndim", 0):
            ref_obj = obj
            ref_raw = raw
    if ref_obj is None or ref_raw is None:
        return False
    if getattr(ref_raw, "ndim", 0) == 0:
        return False
    v_ax = (
        ref_obj.dims.index(vdim)
        if (is_dataarray(ref_obj) and vdim in ref_obj.dims)
        else axis_hint
    )
    if v_ax is None or v_ax < 0 or v_ax >= ref_raw.ndim:
        return False
    nlev = int(ref_raw.shape[v_ax])
    if nlev <= 1:
        return False
    ncol = max(1, math.prod(int(s) for s in ref_raw.shape) // nlev)
    itemsize = max(1, int(np.dtype(ref_raw.dtype).itemsize))
    eff_k = _plan_ocean_interp_slab_k(
        nlev=nlev,
        ncol=ncol,
        nout=max(1, int(nout)),
        itemsize=itemsize,
        n_active_fields=3,
        target_kind="isopycnal",
        method_kind=method_kind,
        chunk_size=chunk_size,
    )
    return eff_k < nlev


def _canon_vertical_dim_entry(
    entry: tuple[Any, tuple[str, ...]] | None,
    base_dims: tuple[str, ...],
    vdim: str | None,
) -> tuple[Any, tuple[str, ...]] | None:
    """Rename and transpose a multi-D auxiliary into canonical ``base_dims`` order.

    Auxiliary coordinates such as ``source_edges`` or ``target_depth`` may name their
    vertical dimension differently from the primary field (e.g. ``depth_w`` vs ``deptht``)
    and/or present axes in a transposed order relative to ``base_dims``.
    """
    if entry is None or vdim is None:
        return entry
    arr, dims = entry
    if np.ndim(arr) <= 1 or len(dims) != np.ndim(arr):
        return entry
    if vdim not in dims:
        extras = [d for d in dims if d not in base_dims]
        if len(extras) != 1:
            return entry
        dims = tuple(vdim if d == extras[0] else d for d in dims)
    target_dims = tuple(d for d in base_dims if d in dims)
    if len(target_dims) == len(dims) and dims != target_dims:
        perm = [dims.index(d) for d in target_dims]
        arr = arr.transpose(*perm) if is_dask_array(arr) else np.transpose(arr, perm)
        dims = target_dims
    return arr, dims


def _extract_acc_slab(
    arr: np.ndarray,
    arr_dims: tuple[str, ...],
    base_dims: tuple[str, ...],
    vdim: str | None,
    k_start: int,
    k_stop: int,
    outer_shape: tuple[int, ...],
    inner_shape: tuple[int, ...],
    *,
    broadcast_1d: bool = False,
) -> np.ndarray:
    """Extract a ``[k_start:k_stop)`` slab shaped ``(n_outer, cl, n_inner)`` (or 1D)."""
    cl = int(k_stop) - int(k_start)
    n_outer = max(1, math.prod(outer_shape))
    n_inner = max(1, math.prod(inner_shape))
    if (
        arr.ndim == 1
        and vdim is not None
        and (arr_dims == (vdim,) or arr_dims[0] not in base_dims)
    ):
        sl_1d = np.asarray(arr[k_start:k_stop])
        if not broadcast_1d:
            return sl_1d
        work_dt = (
            np.dtype(np.float32) if sl_1d.dtype == np.float32 else np.dtype(np.float64)
        )
        bcast = np.broadcast_to(
            np.asarray(sl_1d, dtype=work_dt).reshape((1, cl, 1)),
            (n_outer, cl, n_inner),
        )
        return np.ascontiguousarray(bcast)

    if vdim is not None and vdim in arr_dims:
        v_pos = arr_dims.index(vdim)
        arr_sl = arr[(slice(None),) * v_pos + (slice(k_start, k_stop),)]
    else:
        arr_sl = arr

    axis_map = {d: i for i, d in enumerate(arr_dims)}
    perm = [axis_map[d] for d in base_dims if d in axis_map]
    if perm != list(range(len(perm))):
        arr_sl = np.transpose(arr_sl, perm)
    idx_tuples: list[Any] = [slice(None) if d in axis_map else None for d in base_dims]
    expanded = arr_sl[tuple(idx_tuples)]
    target_shape = (*outer_shape, cl, *inner_shape)
    if expanded.shape != target_shape:
        expanded = np.broadcast_to(expanded, target_shape)
    return np.asarray(expanded).reshape((n_outer, cl, n_inner))


def _prepare_acc_dst_coords(
    *,
    method_kind: str,
    levels_arr: np.ndarray | None,
    dst_z: tuple[Any, tuple[str, ...]] | None,
    dst_e: tuple[Any, tuple[str, ...]] | None,
    dst_th: tuple[Any, tuple[str, ...]] | None,
    base_dims: tuple[str, ...],
    vdim: str | None,
    outer_shape: tuple[int, ...],
    inner_shape: tuple[int, ...],
    eff_pos_down: bool,
) -> tuple[np.ndarray, int]:
    def _to_2d(arr: np.ndarray, dims: tuple[str, ...], n_vert: int) -> np.ndarray:
        if arr.ndim == 1:
            return np.ascontiguousarray(arr, dtype=np.float64)
        ax_d = (
            dims.index(vdim) if (vdim is not None and vdim in dims) else (arr.ndim - 1)
        )
        arr_m = np.moveaxis(arr, ax_d, -1)
        non_v_dims = tuple(d for d in dims if d != vdim)
        base_non_v = tuple(d for d in base_dims if d != vdim)
        ax_map = {d: i for i, d in enumerate(non_v_dims)}
        perm = [ax_map[d] for d in base_non_v if d in ax_map]
        if perm != list(range(len(perm))):
            arr_m = np.transpose(arr_m, (*perm, len(non_v_dims)))
        idx_t = [slice(None) if d in ax_map else None for d in base_non_v] + [
            slice(None)
        ]
        exp = np.broadcast_to(arr_m[tuple(idx_t)], (*outer_shape, *inner_shape, n_vert))
        return pack_vertical_2d(exp, -1, np.float64, layout="col_lev")

    if method_kind == "conservative":
        if dst_e is not None:
            de_arr = np.asarray(
                dst_e[0].compute() if is_dask_array(dst_e[0]) else dst_e[0]
            )
            de_dims = dst_e[1]
            n_edges = (
                de_arr.shape[0]
                if de_arr.ndim == 1
                else de_arr.shape[
                    de_dims.index(vdim) if (vdim and vdim in de_dims) else -1
                ]
            )
            return _to_2d(de_arr, de_dims, n_edges), n_edges - 1
        if dst_th is not None:
            dth_arr = np.asarray(
                dst_th[0].compute() if is_dask_array(dst_th[0]) else dst_th[0]
            )
            dth_dims = dst_th[1]
            dth_ax = (
                0
                if dth_arr.ndim == 1
                else (dth_dims.index(vdim) if (vdim and vdim in dth_dims) else -1)
            )
            de_arr = _edges_from_thickness(
                dth_arr, axis=dth_ax, positive_down=eff_pos_down
            )
            return _to_2d(de_arr, dth_dims, de_arr.shape[dth_ax]), de_arr.shape[
                dth_ax
            ] - 1
        centers_entry: tuple[Any, tuple[str, ...]] | None = (
            dst_z
            if dst_z is not None
            else (
                (levels_arr, (vdim,) if vdim is not None else ("_v",))
                if levels_arr is not None
                else None
            )
        )
        assert centers_entry is not None
        c_raw_any: Any = centers_entry[0]
        c_arr = np.asarray(
            c_raw_any.compute() if is_dask_array(c_raw_any) else c_raw_any
        )
        c_dims = centers_entry[1]
        c_ax = (
            0
            if c_arr.ndim == 1
            else (c_dims.index(vdim) if (vdim and vdim in c_dims) else -1)
        )
        de_arr = _edges_from_centers(c_arr, axis=c_ax, positive_down=eff_pos_down)
        return _to_2d(de_arr, c_dims, de_arr.shape[c_ax]), de_arr.shape[c_ax] - 1

    dst_entry: tuple[Any, tuple[str, ...]] | None = (
        dst_z
        if dst_z is not None
        else (
            (levels_arr, (vdim,) if vdim is not None else ("_v",))
            if levels_arr is not None
            else None
        )
    )
    assert dst_entry is not None
    d_raw_any: Any = dst_entry[0]
    d_arr = np.asarray(d_raw_any.compute() if is_dask_array(d_raw_any) else d_raw_any)
    d_dims = dst_entry[1]
    n_out = (
        d_arr.shape[0]
        if d_arr.ndim == 1
        else d_arr.shape[d_dims.index(vdim) if (vdim and vdim in d_dims) else -1]
    )
    return _to_2d(d_arr, d_dims, n_out), n_out


def _prepare_bathy_flat(
    bathy_arr: np.ndarray | None,
    bathy_dims: tuple[str, ...],
    base_dims: tuple[str, ...],
    vdim: str | None,
    outer_shape: tuple[int, ...],
    inner_shape: tuple[int, ...],
) -> np.ndarray | None:
    if bathy_arr is None:
        return None
    base_non_v = tuple(d for d in base_dims if d != vdim)
    ax_map = {d: i for i, d in enumerate(bathy_dims)}
    perm = [ax_map[d] for d in base_non_v if d in ax_map]
    arr = np.transpose(bathy_arr, perm) if perm != list(range(len(perm))) else bathy_arr
    idx_t = [slice(None) if d in ax_map else None for d in base_non_v]
    bcast = np.broadcast_to(arr[tuple(idx_t)], (*outer_shape, *inner_shape))
    return np.ascontiguousarray(bcast, dtype=np.float64).ravel()


def _create_ocean_accumulator(
    *,
    target_kind: str,
    method_kind: str,
    extrapolate: str,
    eos: str,
    p_ref_val: float,
    inversion_mode: str,
    ncol: int,
    nlev: int,
    dst_coords: np.ndarray,
    bathy_flat: np.ndarray | None,
    eff_pos_down: bool,
    itemsize: int,
) -> Any:
    from ._vertical.streaming import StreamingOceanVerticalAccumulator

    acc_mode = (
        "conservative"
        if (target_kind == "depth" and method_kind == "conservative")
        else target_kind
    )
    return StreamingOceanVerticalAccumulator.create(
        acc_mode,
        ncol,
        nlev,
        dst_coords,
        bottom_depth=bathy_flat,
        positive_down=eff_pos_down,
        method=method_kind if acc_mode == "depth" else "linear",
        extrapolate=extrapolate,
        eos=eos,
        p_ref=p_ref_val,
        inversion_mode=inversion_mode,
        input_itemsize=itemsize,
    )


def _compute_thickness_edges_slab(
    th_slab: np.ndarray,
    cum_dz: np.ndarray | None,
    eff_pos_down: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """Convert a ``(n_outer, cl, n_inner)`` thickness slab into ``(n_outer, cl + 1, n_inner)`` edges."""
    n_outer, cl, n_inner = th_slab.shape
    if cum_dz is None:
        cum_dz = np.zeros((n_outer, n_inner), dtype=np.float64)
    dz = np.where(
        np.isfinite(th_slab),
        np.maximum(th_slab.astype(np.float64, copy=False), 0.0),
        0.0,
    )
    edges = np.empty((n_outer, cl + 1, n_inner), dtype=np.float64)
    edges[:, 0, :] = cum_dz
    csum = np.cumsum(dz, axis=1, dtype=np.float64)
    if eff_pos_down:
        edges[:, 1:, :] = cum_dz[:, None, :] + csum
    else:
        edges[:, 1:, :] = cum_dz[:, None, :] - csum
    return edges, edges[:, -1, :].copy()


def _finalize_ocean_acc_output(
    acc: Any,
    outer_shape: tuple[int, ...],
    inner_shape: tuple[int, ...],
    axis: int,
    nout: int,
    out_dtype: np.dtype[Any],
    *,
    target_kind: str = "",
    method_kind: str = "",
    extrapolate: str = "nan",
    eff_pos_down: bool = True,
    dst_coords: np.ndarray | None = None,
    bathy_flat: np.ndarray | None = None,
) -> np.ndarray:
    out_2d = acc.finalize(consume=True)
    if (
        extrapolate == "clamp"
        and target_kind == "depth"
        and method_kind != "conservative"
        and bathy_flat is not None
        and dst_coords is not None
    ):
        dst_2d = dst_coords[None, :] if dst_coords.ndim == 1 else dst_coords
        h_2d = bathy_flat[:, None]
        eps4 = 4.0 * float(np.finfo(np.float64).eps)
        if eff_pos_down:
            tol = eps4 * np.abs(h_2d)
            below = (
                (~np.isfinite(dst_2d)) | (~np.isfinite(h_2d)) | (dst_2d > h_2d + tol)
            )
        else:
            floor_z = np.where(h_2d > 0.0, -h_2d, h_2d)
            tol = eps4 * np.abs(floor_z)
            below = (
                (~np.isfinite(dst_2d)) | (~np.isfinite(h_2d)) | (dst_2d < floor_z - tol)
            )
        if np.any(below):
            out_2d = np.where(below, np.nan, out_2d)
    if not outer_shape and not inner_shape:
        res = out_2d.reshape((nout,))
        return np.ascontiguousarray(res, dtype=out_dtype)
    if out_2d.dtype != out_dtype:
        out_2d = pack_vertical_2d(out_2d, 1, out_dtype, layout="col_lev")
    return unpack_vertical_2d(
        out_2d, (*outer_shape, *inner_shape), axis, layout="col_lev"
    )


def _infer_eff_pos_down(
    positive_down: bool | None,
    src_z: tuple[Any, tuple[str, ...]] | None,
    src_e: tuple[Any, tuple[str, ...]] | None,
) -> bool:
    if positive_down is not None:
        return bool(positive_down)
    if src_z is not None and not is_dask_array(src_z[0]):
        return _infer_positive_down_arr(np.asarray(src_z[0]))
    if src_e is not None and not is_dask_array(src_e[0]):
        return _infer_positive_down_arr(np.asarray(src_e[0]))
    return True


def _entry_permits_f32(
    entry: tuple[Any, tuple[str, ...]] | None, *, allow_1d: bool
) -> bool:
    if entry is None:
        return True
    arr_e, _ = entry
    if allow_1d and np.ndim(arr_e) == 1:
        return True
    return np.dtype(arr_e.dtype) == np.float32


def _resolve_ocean_out_dtype(
    v_data: np.ndarray,
    *,
    src_z: tuple[Any, tuple[str, ...]] | None = None,
    dst_z: tuple[Any, tuple[str, ...]] | None = None,
    src_e: tuple[Any, tuple[str, ...]] | None = None,
    dst_e: tuple[Any, tuple[str, ...]] | None = None,
    src_th: tuple[Any, tuple[str, ...]] | None = None,
    dst_th: tuple[Any, tuple[str, ...]] | None = None,
    dens: tuple[Any, tuple[str, ...]] | None = None,
    temp: tuple[Any, tuple[str, ...]] | None = None,
    sal: tuple[Any, tuple[str, ...]] | None = None,
    bathy: tuple[Any, tuple[str, ...]] | None = None,
    ssh: tuple[Any, tuple[str, ...]] | None = None,
) -> np.dtype[Any]:
    """Promote output dtype to float64 whenever any active multi-D auxiliary input is not float32."""
    use_f32 = (
        np.dtype(v_data.dtype) == np.float32
        and _entry_permits_f32(src_z, allow_1d=True)
        and _entry_permits_f32(dst_z, allow_1d=True)
        and _entry_permits_f32(src_e, allow_1d=True)
        and _entry_permits_f32(dst_e, allow_1d=True)
        and _entry_permits_f32(src_th, allow_1d=True)
        and _entry_permits_f32(dst_th, allow_1d=True)
        and _entry_permits_f32(dens, allow_1d=False)
        and _entry_permits_f32(temp, allow_1d=False)
        and _entry_permits_f32(sal, allow_1d=False)
        and _entry_permits_f32(bathy, allow_1d=False)
        and _entry_permits_f32(ssh, allow_1d=False)
    )
    return np.dtype(np.float32) if use_f32 else np.dtype(np.float64)


def _stream_ocean(
    *,
    v_data: np.ndarray,
    v_dims: tuple[str, ...],
    v_is_1d: bool,
    base_shape: tuple[int, ...],
    base_dims: tuple[str, ...],
    vdim: str | None,
    axis: int,
    target_kind: str,
    method_kind: str,
    levels_arr: np.ndarray | None,
    src_z: tuple[np.ndarray, tuple[str, ...]] | None,
    dst_z: tuple[Any, tuple[str, ...]] | None,
    src_e: tuple[np.ndarray, tuple[str, ...]] | None,
    dst_e: tuple[Any, tuple[str, ...]] | None,
    src_th: tuple[np.ndarray, tuple[str, ...]] | None,
    dst_th: tuple[Any, tuple[str, ...]] | None,
    temp: tuple[np.ndarray, tuple[str, ...]] | None,
    sal: tuple[np.ndarray, tuple[str, ...]] | None,
    bathy: tuple[np.ndarray, tuple[str, ...]] | None,
    p_ref_val: float,
    eos: str,
    positive_down: bool | None,
    inversion_mode: str,
    extrapolate: str,
    step_k: int,
    num_threads: int | None,
) -> np.ndarray:
    outer_shape = base_shape[:axis]
    nlev = int(base_shape[axis])
    inner_shape = base_shape[axis + 1 :]
    n_outer = max(1, math.prod(outer_shape))
    n_inner = max(1, math.prod(inner_shape))
    ncol = n_outer * n_inner
    out_dtype = _resolve_ocean_out_dtype(
        v_data,
        src_z=src_z,
        dst_z=dst_z,
        src_e=src_e,
        dst_e=dst_e,
        src_th=src_th,
        dst_th=dst_th,
        temp=temp,
        sal=sal,
        bathy=bathy,
    )

    eff_pos_down = _infer_eff_pos_down(positive_down, src_z, src_e)

    dst_coords, nout = _prepare_acc_dst_coords(
        method_kind=method_kind,
        levels_arr=levels_arr,
        dst_z=dst_z,
        dst_e=dst_e,
        dst_th=dst_th,
        base_dims=base_dims,
        vdim=vdim,
        outer_shape=outer_shape,
        inner_shape=inner_shape,
        eff_pos_down=eff_pos_down,
    )
    bathy_flat = (
        _prepare_bathy_flat(
            bathy[0], bathy[1], base_dims, vdim, outer_shape, inner_shape
        )
        if bathy is not None
        else None
    )

    src_e_1d: np.ndarray | None = None
    if (
        method_kind == "conservative"
        and src_e is None
        and src_th is None
        and src_z is not None
    ):
        src_e_1d = _edges_from_centers(src_z[0], axis=0, positive_down=eff_pos_down)
    elif (
        method_kind == "conservative"
        and src_e is None
        and src_th is not None
        and src_th[0].ndim == 1
    ):
        src_e_1d = _edges_from_thickness(src_th[0], axis=0, positive_down=eff_pos_down)

    acc = _create_ocean_accumulator(
        target_kind=target_kind,
        method_kind=method_kind,
        extrapolate=extrapolate,
        eos=eos,
        p_ref_val=p_ref_val,
        inversion_mode=inversion_mode,
        ncol=ncol,
        nlev=nlev,
        dst_coords=dst_coords,
        bathy_flat=bathy_flat,
        eff_pos_down=eff_pos_down,
        itemsize=out_dtype.itemsize,
    )
    cum_dz: np.ndarray | None = None

    with scoped_threads(num_threads):
        for k_start in range(0, nlev, max(1, int(step_k))):
            k_stop = min(nlev, k_start + max(1, int(step_k)))
            v_slab = _extract_acc_slab(
                v_data,
                (vdim,) if (v_is_1d and vdim is not None) else v_dims,
                base_dims,
                vdim,
                k_start,
                k_stop,
                outer_shape,
                inner_shape,
                broadcast_1d=True,
            )
            if method_kind == "conservative":
                if src_e is not None:
                    coord_slab = _extract_acc_slab(
                        src_e[0],
                        src_e[1],
                        base_dims,
                        vdim,
                        k_start,
                        k_stop + 1,
                        outer_shape,
                        inner_shape,
                    )
                elif src_e_1d is not None:
                    coord_slab = np.asarray(src_e_1d[k_start : k_stop + 1])
                else:
                    assert src_th is not None
                    th_slab = _extract_acc_slab(
                        src_th[0],
                        src_th[1],
                        base_dims,
                        vdim,
                        k_start,
                        k_stop,
                        outer_shape,
                        inner_shape,
                    )
                    coord_slab, cum_dz = _compute_thickness_edges_slab(
                        th_slab, cum_dz, eff_pos_down
                    )
            elif target_kind == "isopycnal":
                if bathy is not None and src_z is not None:
                    coord_slab = _extract_acc_slab(
                        src_z[0],
                        src_z[1],
                        base_dims,
                        vdim,
                        k_start,
                        k_stop,
                        outer_shape,
                        inner_shape,
                    )
                else:
                    coord_slab = np.arange(k_start, k_stop, dtype=np.float64)
            else:
                assert src_z is not None
                coord_slab = _extract_acc_slab(
                    src_z[0],
                    src_z[1],
                    base_dims,
                    vdim,
                    k_start,
                    k_stop,
                    outer_shape,
                    inner_shape,
                )

            t_slab = (
                _extract_acc_slab(
                    temp[0],
                    temp[1],
                    base_dims,
                    vdim,
                    k_start,
                    k_stop,
                    outer_shape,
                    inner_shape,
                    broadcast_1d=True,
                )
                if temp is not None
                else None
            )
            s_slab = (
                _extract_acc_slab(
                    sal[0],
                    sal[1],
                    base_dims,
                    vdim,
                    k_start,
                    k_stop,
                    outer_shape,
                    inner_shape,
                    broadcast_1d=True,
                )
                if sal is not None
                else None
            )
            acc.update(k_start, k_stop, v_slab, coord_slab, temp=t_slab, sal=s_slab)

        return _finalize_ocean_acc_output(
            acc,
            outer_shape,
            inner_shape,
            axis,
            nout,
            out_dtype,
            target_kind=target_kind,
            method_kind=method_kind,
            extrapolate=extrapolate,
            eff_pos_down=eff_pos_down,
            dst_coords=dst_coords,
            bathy_flat=bathy_flat,
        )


def _ocean_stream_tile_init(
    tile_shape: tuple[int, ...],
    axis: int,
    nlev: int,
    cfg: dict[str, Any],
    bathy_blk: np.ndarray | None,
    dst_blk: np.ndarray | None,
    num_threads: int | None,
    eff_pos_down: bool = True,
) -> dict[str, Any]:
    eff_pos = bool(eff_pos_down)
    outer_shape = tile_shape[:axis]
    inner_shape = tile_shape[axis + 1 :]
    ncol = max(1, math.prod(outer_shape) * math.prod(inner_shape))
    if bathy_blk is not None:
        b_arr = np.asarray(bathy_blk, dtype=np.float64)
        bathy_flat: np.ndarray | None = np.ascontiguousarray(
            np.broadcast_to(b_arr, (*outer_shape, *inner_shape))
        ).ravel()
    else:
        bathy_flat = None
    dst_mode = cfg.get("dst_mode", "direct")
    if dst_blk is not None:
        d_arr = np.asarray(dst_blk)
        if d_arr.ndim == 1:
            if dst_mode == "thickness":
                dst_coords = np.ascontiguousarray(
                    _edges_from_thickness(d_arr, axis=0, positive_down=eff_pos),
                    dtype=np.float64,
                )
            elif dst_mode == "centers":
                dst_coords = np.ascontiguousarray(
                    _edges_from_centers(d_arr, axis=0, positive_down=eff_pos),
                    dtype=np.float64,
                )
            else:
                dst_coords = np.ascontiguousarray(d_arr, dtype=np.float64)
        else:
            d_ax = cfg["dst_ax"]
            if dst_mode == "thickness":
                d_arr = _edges_from_thickness(d_arr, axis=d_ax, positive_down=eff_pos)
            elif dst_mode == "centers":
                d_arr = _edges_from_centers(d_arr, axis=d_ax, positive_down=eff_pos)
            d_moved = np.moveaxis(d_arr, d_ax, -1)
            n_v = d_moved.shape[-1]
            bcast = np.broadcast_to(d_moved, (*outer_shape, *inner_shape, n_v))
            dst_coords = pack_vertical_2d(bcast, -1, np.float64, layout="col_lev")
    else:
        dst_coords = cfg["dst_coords_fixed"]

    with scoped_threads(num_threads):
        acc = _create_ocean_accumulator(
            target_kind=cfg["target_kind"],
            method_kind=cfg["method_kind"],
            extrapolate=cfg["extrapolate"],
            eos=cfg["eos"],
            p_ref_val=cfg["p_ref_val"],
            inversion_mode=cfg["inversion_mode"],
            ncol=ncol,
            nlev=nlev,
            dst_coords=dst_coords,
            bathy_flat=bathy_flat,
            eff_pos_down=eff_pos,
            itemsize=cfg["itemsize"],
        )
    return {
        "acc": acc,
        "cum_dz": None,
        "bathy_flat": bathy_flat,
        "dst_coords": dst_coords,
        "target_kind": cfg["target_kind"],
        "method_kind": cfg["method_kind"],
        "extrapolate": cfg["extrapolate"],
        "eff_pos_down": eff_pos,
    }


def _ocean_stream_tile_step(
    state: dict[str, Any],
    k_start: int,
    k_stop: int,
    v_blk: np.ndarray,
    coord_blk: np.ndarray | None,
    temp_blk: np.ndarray | None,
    sal_blk: np.ndarray | None,
    *,
    axis: int,
    tile_non_v_shape: tuple[int, ...],
    sub_k: int,
    cfg: dict[str, Any],
    num_threads: int | None,
    src_e_1d: np.ndarray | None = None,
) -> dict[str, Any]:
    acc = state["acc"]
    cum_dz = state["cum_dz"]
    outer_shape = tile_non_v_shape[:axis]
    inner_shape = tile_non_v_shape[axis:]
    n_outer = max(1, math.prod(outer_shape))
    n_inner = max(1, math.prod(inner_shape))
    cl_total = int(k_stop) - int(k_start)
    v_arr = np.asarray(v_blk)
    if cfg["v_is_1d"]:
        v_work: np.ndarray | None = None
        v_1d_slice = v_arr
    else:
        v_work = v_arr.reshape((n_outer, cl_total, n_inner))
        v_1d_slice = None

    def _norm_blk(
        blk: np.ndarray | None, extra: int = 0, *, force_3d: bool = False
    ) -> np.ndarray | None:
        if blk is None:
            return None
        b = np.asarray(blk)
        if b.ndim == 1 and b.shape[0] == cl_total + extra and not force_3d:
            return b
        if b.ndim == 1 and force_3d:
            b = b.reshape((1, cl_total + extra, 1))
        return np.broadcast_to(
            b, (*outer_shape, cl_total + extra, *inner_shape)
        ).reshape((n_outer, cl_total + extra, n_inner))

    c_norm = _norm_blk(
        coord_blk,
        extra=1
        if (cfg["method_kind"] == "conservative" and not cfg["src_th_edges"])
        else 0,
    )
    t_norm = _norm_blk(temp_blk, force_3d=True)
    s_norm = _norm_blk(sal_blk, force_3d=True)

    step = max(1, int(sub_k))
    with scoped_threads(num_threads):
        for off in range(0, cl_total, step):
            sub_len = min(step, cl_total - off)
            sk0 = k_start + off
            sk1 = sk0 + sub_len
            if v_1d_slice is not None:
                dt = (
                    np.dtype(np.float32)
                    if v_1d_slice.dtype == np.float32
                    else np.dtype(np.float64)
                )
                vs = np.ascontiguousarray(
                    np.broadcast_to(
                        np.asarray(v_1d_slice[off : off + sub_len], dtype=dt).reshape(
                            (1, sub_len, 1)
                        ),
                        (n_outer, sub_len, n_inner),
                    )
                )
            else:
                assert v_work is not None
                vs = v_work[:, off : off + sub_len, :]

            if cfg["method_kind"] == "conservative":
                if cfg["src_th_edges"]:
                    assert c_norm is not None
                    th_sub = (
                        c_norm[:, off : off + sub_len, :]
                        if c_norm.ndim == 3
                        else np.broadcast_to(
                            c_norm[off : off + sub_len].reshape((1, sub_len, 1)),
                            (n_outer, sub_len, n_inner),
                        )
                    )
                    cs, cum_dz = _compute_thickness_edges_slab(
                        th_sub, cum_dz, state["eff_pos_down"]
                    )
                elif c_norm is not None:
                    cs = (
                        c_norm[off : off + sub_len + 1]
                        if c_norm.ndim == 1
                        else c_norm[:, off : off + sub_len + 1, :]
                    )
                else:
                    eff_src_e_1d = src_e_1d if src_e_1d is not None else cfg["src_e_1d"]
                    cs = np.asarray(eff_src_e_1d[sk0 : sk1 + 1])
            elif cfg["target_kind"] == "isopycnal":
                if c_norm is not None:
                    cs = (
                        c_norm[off : off + sub_len]
                        if c_norm.ndim == 1
                        else c_norm[:, off : off + sub_len, :]
                    )
                else:
                    cs = np.arange(sk0, sk1, dtype=np.float64)
            else:
                assert c_norm is not None
                cs = (
                    c_norm[off : off + sub_len]
                    if c_norm.ndim == 1
                    else c_norm[:, off : off + sub_len, :]
                )

            ts = None if t_norm is None else t_norm[:, off : off + sub_len, :]
            ss = None if s_norm is None else s_norm[:, off : off + sub_len, :]
            acc.update(sk0, sk1, vs, cs, temp=ts, sal=ss)

    state["cum_dz"] = cum_dz
    return state


def _ocean_stream_tile_finalize(
    state: dict[str, Any],
    tile_non_v_shape: tuple[int, ...],
    axis: int,
    nout: int,
    out_dtype: np.dtype[Any],
    num_threads: int | None,
) -> np.ndarray:
    outer_shape = tile_non_v_shape[:axis]
    inner_shape = tile_non_v_shape[axis:]
    with scoped_threads(num_threads):
        return _finalize_ocean_acc_output(
            state["acc"],
            outer_shape,
            inner_shape,
            axis,
            nout,
            out_dtype,
            target_kind=state["target_kind"],
            method_kind=state["method_kind"],
            extrapolate=state["extrapolate"],
            eff_pos_down=state["eff_pos_down"],
            dst_coords=state["dst_coords"],
            bathy_flat=state["bathy_flat"],
        )


def _align_sliced_to_dims(
    arr: np.ndarray,
    arr_dims: tuple[str, ...],
    target_dims: tuple[str, ...],
) -> np.ndarray:
    """Transpose and insert singleton axes so a sliced NumPy array matches ``target_dims``."""
    a_map = {d: i for i, d in enumerate(arr_dims)}
    perm = [a_map[d] for d in target_dims if d in a_map]
    if perm != list(range(len(perm))):
        arr = np.transpose(arr, perm)
    return arr[tuple(slice(None) if d in a_map else None for d in target_dims)]


def _stream_ocean_lazy_vertical(
    *,
    dask_da: Any,
    base_dask: Any,
    base_dims: tuple[str, ...],
    vdim: str | None,
    axis: int,
    v_is_1d: bool,
    v_1d_arg: Any,
    nout: int,
    out_dtype: np.dtype[Any],
    target_kind: str,
    method_kind: str,
    levels_arr: np.ndarray | None,
    src_z: tuple[Any, tuple[str, ...]] | None,
    dst_z: tuple[Any, tuple[str, ...]] | None,
    src_e: tuple[Any, tuple[str, ...]] | None,
    dst_e: tuple[Any, tuple[str, ...]] | None,
    src_th: tuple[Any, tuple[str, ...]] | None,
    dst_th: tuple[Any, tuple[str, ...]] | None,
    temp: tuple[Any, tuple[str, ...]] | None,
    sal: tuple[Any, tuple[str, ...]] | None,
    bathy: tuple[Any, tuple[str, ...]] | None,
    p_ref_val: float,
    eos: str,
    positive_down: bool | None,
    inversion_mode: str,
    extrapolate: str,
    sub_k: int,
    num_threads: int | None,
) -> Any:
    """Stream vertically-chunked Dask arrays via ``StreamingOceanVerticalAccumulator`` without ``rechunk({axis: -1})``."""
    import dask

    v_chunks = base_dask.chunks[axis]
    non_v_chunks = base_dask.chunks[:axis] + base_dask.chunks[axis + 1 :]
    non_v_numblocks = tuple(len(c) for c in non_v_chunks)
    non_v_dims = base_dims[:axis] + base_dims[axis + 1 :]

    pos_down_is_delayed = False
    if positive_down is not None:
        eff_pos_down_arg: Any = bool(positive_down)
    else:
        pos_coord_entry = src_z if src_z is not None else src_e
        if pos_coord_entry is not None:
            c_arr = pos_coord_entry[0]
            if not is_dask_array(c_arr):
                eff_pos_down_arg = _infer_positive_down_arr(np.asarray(c_arr))
            else:
                eff_pos_down_arg = _infer_positive_down_delayed(c_arr, dask_da)
                pos_down_is_delayed = True
        else:
            eff_pos_down_arg = True

    def _align_non_v_only(
        arr: Any,
        arr_dims: tuple[str, ...],
        *,
        keep_v: bool = True,
        v_target: Any = None,
    ) -> tuple[Any, tuple[int, ...]]:
        if keep_v:
            return _align_lazy_aux_to_base(
                arr,
                arr_dims,
                base_dims,
                base_dask.chunks,
                vdim,
                v_chunk_target=v_target,
            )
        return _align_lazy_aux_to_base(
            arr, arr_dims, non_v_dims, non_v_chunks, None, v_chunk_target=None
        )

    # Prepare dst_coords (fixed 1D/NumPy, lazy 1D Dask, or per-tile Dask/NumPy).
    dst_dask_aligned: Any = None
    dst_sq_axes: tuple[int, ...] = ()
    dst_np_entry: tuple[np.ndarray, tuple[str, ...]] | None = None
    dst_coords_fixed: np.ndarray | None = None
    dst_1d_arg: Any = None
    dst_mode = "direct"
    dst_ax = axis

    if method_kind == "conservative":
        if dst_e is not None and dst_e[0].ndim > 1 and any(d != vdim for d in dst_e[1]):
            dst_mode = "edges"
            if is_dask_array(dst_e[0]):
                dst_dask_aligned, dst_sq_axes = _align_non_v_only(
                    dst_e[0], dst_e[1], v_target=-1
                )
            else:
                dst_np_entry = (np.asarray(dst_e[0]), dst_e[1])
        elif (
            dst_th is not None
            and dst_th[0].ndim > 1
            and any(d != vdim for d in dst_th[1])
        ):
            dst_mode = "thickness"
            if is_dask_array(dst_th[0]):
                dst_dask_aligned, dst_sq_axes = _align_non_v_only(
                    dst_th[0], dst_th[1], v_target=-1
                )
            else:
                dst_np_entry = (np.asarray(dst_th[0]), dst_th[1])
        elif (
            dst_e is None
            and dst_th is None
            and dst_z is not None
            and dst_z[0].ndim > 1
            and any(d != vdim for d in dst_z[1])
        ):
            dst_mode = "centers"
            if is_dask_array(dst_z[0]):
                dst_dask_aligned, dst_sq_axes = _align_non_v_only(
                    dst_z[0], dst_z[1], v_target=-1
                )
            else:
                dst_np_entry = (np.asarray(dst_z[0]), dst_z[1])
        elif dst_e is not None:
            dst_mode = "edges"
            if is_dask_array(dst_e[0]):
                dst_1d_arg = dst_e[0]
            else:
                dst_coords_fixed = np.ascontiguousarray(dst_e[0], dtype=np.float64)
        elif dst_th is not None:
            dst_mode = "thickness"
            if is_dask_array(dst_th[0]) or pos_down_is_delayed:
                dst_1d_arg = (
                    dst_th[0] if is_dask_array(dst_th[0]) else np.asarray(dst_th[0])
                )
            else:
                dst_coords_fixed = np.ascontiguousarray(
                    _edges_from_thickness(
                        np.asarray(dst_th[0]),
                        axis=0,
                        positive_down=bool(eff_pos_down_arg),
                    ),
                    dtype=np.float64,
                )
        else:
            dst_mode = "centers"
            c_raw_any: Any = dst_z[0] if dst_z is not None else levels_arr
            assert c_raw_any is not None
            if is_dask_array(c_raw_any) or pos_down_is_delayed:
                dst_1d_arg = (
                    c_raw_any if is_dask_array(c_raw_any) else np.asarray(c_raw_any)
                )
            else:
                dst_coords_fixed = np.ascontiguousarray(
                    _edges_from_centers(
                        np.asarray(c_raw_any),
                        axis=0,
                        positive_down=bool(eff_pos_down_arg),
                    ),
                    dtype=np.float64,
                )
    else:
        if (
            dst_z is not None
            and dst_z[0].ndim > 1
            and is_dask_array(dst_z[0])
            and any(d != vdim for d in dst_z[1])
        ):
            dst_dask_aligned, dst_sq_axes = _align_non_v_only(
                dst_z[0], dst_z[1], v_target=-1
            )
        else:
            dst_entry: tuple[Any, tuple[str, ...]] | None = (
                dst_z
                if dst_z is not None
                else (
                    (levels_arr, (vdim,) if vdim is not None else ("_v",))
                    if levels_arr is not None
                    else None
                )
            )
            assert dst_entry is not None
            d_raw_any: Any = dst_entry[0]
            if is_dask_array(d_raw_any):
                dst_1d_arg = d_raw_any
            else:
                d_raw = np.asarray(d_raw_any)
                if d_raw.ndim == 1:
                    dst_coords_fixed = np.ascontiguousarray(d_raw, dtype=np.float64)
                else:
                    dst_np_entry = (d_raw, dst_entry[1])

    # Prepare bathy (Dask or NumPy)
    bathy_dask_aligned: Any = None
    bathy_sq_axes: tuple[int, ...] = ()
    bathy_np_entry: tuple[np.ndarray, tuple[str, ...]] | None = None
    if bathy is not None:
        if is_dask_array(bathy[0]):
            bathy_dask_aligned, bathy_sq_axes = _align_non_v_only(
                bathy[0], bathy[1], keep_v=False
            )
        else:
            bathy_np_entry = (np.asarray(bathy[0]), bathy[1])

    # Prepare vertical source coord / thickness / temp / sal
    src_e_1d: np.ndarray | None = None
    src_e_1d_delayed: Any = None
    src_th_edges = False
    coord_entry: tuple[Any, tuple[str, ...]] | None = None
    if method_kind == "conservative":
        if src_e is not None:
            coord_entry = src_e
        elif src_th is not None:
            if (
                src_th[0].ndim == 1
                and not is_dask_array(src_th[0])
                and not pos_down_is_delayed
            ):
                src_e_1d = _edges_from_thickness(
                    np.asarray(src_th[0]), axis=0, positive_down=bool(eff_pos_down_arg)
                )
            else:
                src_th_edges = True
                coord_entry = src_th
        elif src_z is not None:
            if is_dask_array(src_z[0]) or pos_down_is_delayed:
                src_e_1d_delayed = dask.delayed(_edges_from_centers)(
                    src_z[0], axis=0, positive_down=eff_pos_down_arg
                )
            else:
                src_e_1d = _edges_from_centers(
                    np.asarray(src_z[0]), axis=0, positive_down=bool(eff_pos_down_arg)
                )
    elif target_kind == "isopycnal":
        if bathy is not None and src_z is not None:
            coord_entry = src_z
    else:
        coord_entry = src_z

    def _prep_vert_aux(
        entry: tuple[Any, tuple[str, ...]] | None, *, is_edges: bool = False
    ) -> tuple[Any, tuple[int, ...], Any, np.ndarray | None, tuple[str, ...] | None]:
        if entry is None:
            return None, (), None, None, None
        arr, dims = entry
        if arr.ndim == 1 and (
            not any(d != vdim for d in dims) or dims[0] not in base_dims
        ):
            if is_dask_array(arr):
                if is_edges:
                    return arr, (), None, None, None
                al_1d = arr if arr.chunks[0] == v_chunks else arr.rechunk({0: v_chunks})
                return al_1d, (), al_1d.to_delayed(), None, None
            return None, (), None, np.asarray(arr), dims
        if is_dask_array(arr):
            v_tgt = None if is_edges else v_chunks
            al, sq = _align_non_v_only(arr, dims, keep_v=True, v_target=v_tgt)
            grid = None if is_edges else al.to_delayed()
            return al, sq, grid, None, None
        return None, (), None, np.asarray(arr), dims

    coord_al, coord_sq, coord_grid, coord_np, coord_dims = _prep_vert_aux(
        coord_entry, is_edges=(method_kind == "conservative" and src_e is not None)
    )
    temp_al, temp_sq, temp_grid, temp_np, temp_dims = _prep_vert_aux(temp)
    sal_al, sal_sq, sal_grid, sal_np, sal_dims = _prep_vert_aux(sal)

    v_1d_grid: Any = None
    if v_is_1d and is_dask_array(v_1d_arg):
        v_1d_rechunked = (
            v_1d_arg
            if v_1d_arg.chunks[0] == v_chunks
            else v_1d_arg.rechunk({0: v_chunks})
        )
        v_1d_grid = v_1d_rechunked.to_delayed()

    base_grid = base_dask.to_delayed()
    dst_grid = dst_dask_aligned.to_delayed() if dst_dask_aligned is not None else None
    bathy_grid = (
        bathy_dask_aligned.to_delayed() if bathy_dask_aligned is not None else None
    )
    if dst_1d_arg is not None and is_dask_array(dst_1d_arg):
        dst_1d_arg = dask.delayed(np.asarray)(dst_1d_arg)

    cfg = {
        "target_kind": target_kind,
        "method_kind": method_kind,
        "extrapolate": extrapolate,
        "eos": eos,
        "p_ref_val": p_ref_val,
        "inversion_mode": inversion_mode,
        "itemsize": out_dtype.itemsize,
        "v_is_1d": v_is_1d,
        "dst_ax": dst_ax,
        "dst_mode": dst_mode,
        "dst_coords_fixed": dst_coords_fixed,
        "src_th_edges": src_th_edges,
        "src_e_1d": src_e_1d,
    }

    # Build coordinate bounds for each non-vertical chunk index
    nv_offsets: list[list[tuple[int, int]]] = []
    for c_tuple in non_v_chunks:
        offs: list[tuple[int, int]] = []
        pos = 0
        for sz in c_tuple:
            offs.append((pos, pos + sz))
            pos += sz
        nv_offsets.append(offs)

    tile_grid = np.empty(non_v_numblocks if non_v_numblocks else (), dtype=object)
    iter_indices = list(np.ndindex(*non_v_numblocks)) if non_v_numblocks else [()]
    for nv_idx in iter_indices:
        nv_shape = tuple(c[i] for c, i in zip(non_v_chunks, nv_idx, strict=False))
        nv_loc_list = [nv_offsets[d][i] for d, i in enumerate(nv_idx)]
        full_loc_prefix = tuple(nv_loc_list[:axis])
        full_loc_suffix = tuple(nv_loc_list[axis:])
        tile_shape = nv_shape[:axis] + (int(base_dask.shape[axis]),) + nv_shape[axis:]
        tile_out_shape = nv_shape[:axis] + (nout,) + nv_shape[axis:]

        if bathy_grid is not None:
            b_idx = tuple(
                0 if bathy_dask_aligned.chunks[d] == (1,) else nv_idx[d]
                for d in range(len(nv_idx))
            )
            bathy_blk_arg = bathy_grid[b_idx]
        elif bathy_np_entry is not None:
            b_sl = _slice_aux_for_block(
                bathy_np_entry[0],
                bathy_np_entry[1],
                non_v_dims,
                tuple(nv_loc_list),
                None,
            )
            bathy_blk_arg = _align_sliced_to_dims(b_sl, bathy_np_entry[1], non_v_dims)
        else:
            bathy_blk_arg = None

        if dst_grid is not None:
            d_idx_list = [
                0
                if dst_dask_aligned.chunks[d if d < axis else d + 1] == (1,)
                else nv_idx[d]
                for d in range(len(nv_idx))
            ]
            d_idx = tuple(d_idx_list[:axis]) + (0,) + tuple(d_idx_list[axis:])
            dst_blk_arg = dst_grid[d_idx]
            cfg_tile = cfg
        elif dst_np_entry is not None:
            loc_dst = (
                full_loc_prefix
                + (
                    (
                        0,
                        dst_np_entry[0].shape[0] if dst_np_entry[0].ndim == 1 else nout,
                    ),
                )
                + full_loc_suffix
            )
            d_sliced = _slice_aux_for_block(
                dst_np_entry[0], dst_np_entry[1], base_dims, loc_dst, vdim
            )
            dst_blk_arg = _align_sliced_to_dims(d_sliced, dst_np_entry[1], base_dims)
            cfg_tile = dict(cfg, dst_ax=axis)
        elif dst_1d_arg is not None:
            dst_blk_arg = dst_1d_arg
            cfg_tile = cfg
        else:
            dst_blk_arg = None
            cfg_tile = cfg

        acc_state = dask.delayed(_ocean_stream_tile_init)(
            tile_shape,
            axis,
            int(base_dask.shape[axis]),
            cfg_tile,
            bathy_blk_arg,
            dst_blk_arg,
            num_threads,
            eff_pos_down_arg,
        )

        def _blk_for_chunk(
            grid: Any,
            darr: Any,
            np_arr: np.ndarray | None,
            np_dims: tuple[str, ...] | None,
            kb: int,
            ks: int,
            ke: int,
            extra: int = 0,
            *,
            _nv_idx: tuple[int, ...] = nv_idx,
            _nv_loc_list: list[tuple[int, int]] = nv_loc_list,
            _full_loc_prefix: tuple[tuple[int, int], ...] = full_loc_prefix,
            _full_loc_suffix: tuple[tuple[int, int], ...] = full_loc_suffix,
        ) -> Any:
            if grid is not None:
                if darr.ndim == 1:
                    return grid[kb]
                b_idx = tuple(
                    0 if darr.chunks[d if d < axis else d + 1] == (1,) else _nv_idx[d]
                    for d in range(len(_nv_idx))
                )
                return grid[b_idx[:axis] + (kb,) + b_idx[axis:]]
            if darr is not None:
                if darr.ndim == 1:
                    sub = darr[ks : ke + extra].rechunk({0: -1})
                    return sub.to_delayed().ravel()[0]
                # Rechunk only the single chunk slice of src_edges `[ks:ke+1]` on this tile.
                sl = tuple(
                    slice(None)
                    if darr.chunks[d if d < axis else d + 1] == (1,)
                    else slice(*_nv_loc_list[d])
                    for d in range(len(_nv_idx))
                )
                full_sl = sl[:axis] + (slice(ks, ke + extra),) + sl[axis:]
                sub = darr[full_sl].rechunk({axis: -1})
                return sub.to_delayed().ravel()[0]
            if np_arr is not None and np_dims is not None:
                if np_arr.ndim == 1 and (
                    not any(d != vdim for d in np_dims) or np_dims[0] not in base_dims
                ):
                    return np.asarray(np_arr[ks : ke + extra])
                loc = _full_loc_prefix + ((ks, ke + extra),) + _full_loc_suffix
                sl_np = _slice_aux_for_block(np_arr, np_dims, base_dims, loc, None)
                return _align_sliced_to_dims(sl_np, np_dims, base_dims)
            return None

        k_start = 0
        for kb, k_len in enumerate(v_chunks):
            k_stop = k_start + k_len
            if v_is_1d:
                if v_1d_grid is not None:
                    v_blk_d = v_1d_grid[kb]
                else:
                    assert v_1d_arg is not None
                    v_blk_d = np.asarray(v_1d_arg[k_start:k_stop])
            else:
                v_blk_d = base_grid[nv_idx[:axis] + (kb,) + nv_idx[axis:]]
            c_blk_d = _blk_for_chunk(
                coord_grid,
                coord_al,
                coord_np,
                coord_dims,
                kb,
                k_start,
                k_stop,
                extra=1
                if (
                    method_kind == "conservative"
                    and not src_th_edges
                    and src_e is not None
                )
                else 0,
            )
            t_blk_d = _blk_for_chunk(
                temp_grid, temp_al, temp_np, temp_dims, kb, k_start, k_stop
            )
            s_blk_d = _blk_for_chunk(
                sal_grid, sal_al, sal_np, sal_dims, kb, k_start, k_stop
            )
            acc_state = dask.delayed(_ocean_stream_tile_step)(
                acc_state,
                k_start,
                k_stop,
                v_blk_d,
                c_blk_d,
                t_blk_d,
                s_blk_d,
                axis=axis,
                tile_non_v_shape=nv_shape,
                sub_k=sub_k,
                cfg=cfg_tile,
                num_threads=num_threads,
                src_e_1d=src_e_1d_delayed,
            )
            k_start = k_stop

        out_tile_d = dask.delayed(_ocean_stream_tile_finalize)(
            acc_state, nv_shape, axis, nout, out_dtype, num_threads
        )
        tile_arr = dask_da.from_delayed(
            out_tile_d, shape=tile_out_shape, dtype=out_dtype
        )
        if non_v_numblocks:
            tile_grid[nv_idx] = tile_arr
        else:
            return tile_arr

    # Concatenate non-vertical tiles back into a single lazy Dask array.
    cur = tile_grid
    for dim_i in range(len(non_v_numblocks) - 1, -1, -1):
        real_ax = dim_i if dim_i < axis else dim_i + 1
        outer_shape_cur = cur.shape[:-1]
        next_arr = np.empty(outer_shape_cur if outer_shape_cur else (), dtype=object)
        if outer_shape_cur:
            for idx in np.ndindex(*outer_shape_cur):
                next_arr[idx] = dask_da.concatenate(list(cur[idx]), axis=real_ax)
        else:
            return dask_da.concatenate(list(cur), axis=real_ax)
        cur = next_arr
    return cur.item()


def _is_1d_isopycnal_input(
    v_data: Any,
    target_kind: str,
    dens: tuple[Any, tuple[str, ...]] | None,
    temp: tuple[Any, tuple[str, ...]] | None,
    sal: tuple[Any, tuple[str, ...]] | None,
) -> bool:
    return (
        target_kind == "isopycnal"
        and v_data.ndim == 1
        and (
            (dens is not None and dens[0].ndim > 1)
            or (temp is not None and temp[0].ndim > 1)
            or (sal is not None and sal[0].ndim > 1)
        )
    )


def _execute_ocean_interp_unit(
    *,
    v_data: np.ndarray,
    v_dims: tuple[str, ...],
    v_is_1d: bool,
    base_shape: tuple[int, ...],
    base_dims: tuple[str, ...],
    vdim: str | None,
    axis: int,
    nout: int,
    itemsize: int,
    can_acc: bool,
    target_kind: str,
    method_kind: str,
    levels_arr: np.ndarray | None,
    src_z: tuple[np.ndarray, tuple[str, ...]] | None,
    dst_z: tuple[Any, tuple[str, ...]] | None,
    src_e: tuple[np.ndarray, tuple[str, ...]] | None,
    dst_e: tuple[Any, tuple[str, ...]] | None,
    src_th: tuple[np.ndarray, tuple[str, ...]] | None,
    dst_th: tuple[Any, tuple[str, ...]] | None,
    dens: tuple[np.ndarray, tuple[str, ...]] | None,
    temp: tuple[np.ndarray, tuple[str, ...]] | None,
    sal: tuple[np.ndarray, tuple[str, ...]] | None,
    bathy: tuple[np.ndarray, tuple[str, ...]] | None,
    ssh: tuple[np.ndarray, tuple[str, ...]] | None,
    cs_arr: np.ndarray | None,
    hc: float,
    vtransform: int,
    positive_down: bool | None,
    inversion_mode: str,
    extrapolate: str,
    p_ref_val: float,
    eos: str,
    density_anomaly: bool,
    auto_stream: bool | None,
    chunk_size: int | Literal["auto"] | None,
    num_threads: int | None,
) -> np.ndarray:
    nlev = int(base_shape[axis])
    ncol = max(1, math.prod(base_shape) // max(1, nlev))
    n_fields = (
        3 if (target_kind == "isopycnal" and dens is None and temp is not None) else 2
    )
    eff_k = _plan_ocean_interp_slab_k(
        nlev=nlev,
        ncol=ncol,
        nout=nout,
        itemsize=itemsize,
        n_active_fields=n_fields,
        target_kind=target_kind,
        method_kind=method_kind,
        chunk_size=chunk_size,
    )
    if can_acc and ncol > 0 and nlev > 0 and (auto_stream is True or eff_k < nlev):
        step_k = eff_k
        if auto_stream is True and eff_k >= nlev and nlev > 1:
            if isinstance(chunk_size, str) and chunk_size.strip().lower() == "auto":
                step_k = max(1, min(16, nlev // 2))
        return _stream_ocean(
            v_data=v_data,
            v_dims=v_dims,
            v_is_1d=v_is_1d,
            base_shape=base_shape,
            base_dims=base_dims,
            vdim=vdim,
            axis=axis,
            target_kind=target_kind,
            method_kind=method_kind,
            levels_arr=levels_arr,
            src_z=src_z,
            dst_z=dst_z,
            src_e=src_e,
            dst_e=dst_e,
            src_th=src_th,
            dst_th=dst_th,
            temp=temp,
            sal=sal,
            bathy=bathy,
            p_ref_val=p_ref_val,
            eos=eos,
            positive_down=positive_down,
            inversion_mode=inversion_mode,
            extrapolate=extrapolate,
            step_k=step_k,
            num_threads=num_threads,
        )

    dens_arr = None if dens is None else dens[0]
    if (
        target_kind == "isopycnal"
        and dens_arr is None
        and temp is not None
        and sal is not None
    ):
        dens_arr = ocean_potential_density(
            temp[0],
            sal[0],
            p_ref=p_ref_val,
            eos=eos,
            anomaly=density_anomaly,
            chunk_size=chunk_size,
            num_threads=num_threads,
        )
    with scoped_threads(num_threads):
        return _interpolate_core(
            v_data,
            target_kind=target_kind,
            method_kind=method_kind,
            axis=axis,
            levels_arr=levels_arr,
            src_z_arr=None if src_z is None else src_z[0],
            dst_z_arr=None if dst_z is None else dst_z[0],
            src_edges_arr=None if src_e is None else src_e[0],
            dst_edges_arr=None if dst_e is None else dst_e[0],
            src_thick_arr=None if src_th is None else src_th[0],
            dst_thick_arr=None if dst_th is None else dst_th[0],
            density_arr=dens_arr,
            bathy_arr=None if bathy is None else bathy[0],
            ssh_arr=None if ssh is None else ssh[0],
            cs_arr=cs_arr,
            hc=hc,
            vtransform=vtransform,
            positive_down=positive_down,
            inversion_mode=inversion_mode,
            extrapolate=extrapolate,
        )


def _interpolate_chunked(
    v_data: Any,
    v_dims: tuple[str, ...],
    *,
    vdim: str | None,
    axis: int,
    target_kind: str,
    method_kind: str,
    levels_arr: np.ndarray | None,
    src_z: tuple[Any, tuple[str, ...]] | None,
    dst_z: tuple[Any, tuple[str, ...]] | None,
    src_e: tuple[Any, tuple[str, ...]] | None,
    dst_e: tuple[Any, tuple[str, ...]] | None,
    src_th: tuple[Any, tuple[str, ...]] | None,
    dst_th: tuple[Any, tuple[str, ...]] | None,
    dens: tuple[Any, tuple[str, ...]] | None,
    temp: tuple[Any, tuple[str, ...]] | None = None,
    sal: tuple[Any, tuple[str, ...]] | None = None,
    bathy: tuple[Any, tuple[str, ...]] | None,
    ssh: tuple[Any, tuple[str, ...]] | None,
    cs_arr: np.ndarray | None,
    hc: float,
    vtransform: int,
    positive_down: bool | None,
    inversion_mode: str,
    extrapolate: str,
    p_ref_val: float = 0.0,
    eos: str = "teos10",
    density_anomaly: bool = True,
    auto_stream: bool | None = None,
    chunk_size: int | Literal["auto"] | None = "auto",
    num_threads: int | None = None,
) -> Any:
    """Dispatch vertical interpolation on NumPy, streaming accumulator, or lazy Dask."""
    if target_kind == "isopycnal":
        bathy = None
    base_dims = v_dims
    for _ref in (dens, temp, sal):
        if _ref is not None and np.ndim(_ref[0]) > np.ndim(v_data):
            base_dims = _ref[1]
    src_z = _canon_vertical_dim_entry(src_z, base_dims, vdim)
    dst_z = _canon_vertical_dim_entry(dst_z, base_dims, vdim)
    src_e = _canon_vertical_dim_entry(src_e, base_dims, vdim)
    dst_e = _canon_vertical_dim_entry(dst_e, base_dims, vdim)
    src_th = _canon_vertical_dim_entry(src_th, base_dims, vdim)
    dst_th = _canon_vertical_dim_entry(dst_th, base_dims, vdim)
    dens = _canon_vertical_dim_entry(dens, base_dims, vdim)
    temp = _canon_vertical_dim_entry(temp, base_dims, vdim)
    sal = _canon_vertical_dim_entry(sal, base_dims, vdim)
    aux_entries: dict[str, tuple[Any, tuple[str, ...]] | None] = {
        "src_z": src_z,
        "dst_z": dst_z,
        "src_e": src_e,
        "dst_e": dst_e,
        "src_th": src_th,
        "dst_th": dst_th,
        "dens": dens,
        "temp": temp,
        "sal": sal,
        "bathy": bathy,
        "ssh": ssh,
    }
    has_dask = is_dask_array(v_data) or any(
        item is not None and is_dask_array(item[0]) for item in aux_entries.values()
    )

    eff_pos_down = _infer_eff_pos_down(positive_down, src_z, src_e)

    can_acc = _can_use_ocean_stream_accumulator(
        target_kind=target_kind,
        method_kind=method_kind,
        extrapolate=extrapolate,
        density_anomaly=density_anomaly,
        has_src_z=(src_z is not None),
        src_z_ndim=0 if src_z is None else int(src_z[0].ndim),
        has_src_e=(src_e is not None),
        has_src_th=(src_th is not None),
        has_dst=(
            dst_z is not None
            or dst_e is not None
            or dst_th is not None
            or levels_arr is not None
        ),
        has_dens=(dens is not None),
        has_ts=(temp is not None and sal is not None),
        eff_pos_down=eff_pos_down,
        auto_stream=auto_stream,
    )

    def _infer_nout() -> int:
        return _infer_interp_nout(
            target_kind=target_kind,
            method_kind=method_kind,
            axis=axis,
            vdim=vdim,
            base_ndim=len(base_dims),
            levels_arr=levels_arr,
            src_z=src_z,
            dst_z=dst_z,
            src_e=src_e,
            dst_e=dst_e,
            src_th=src_th,
            dst_th=dst_th,
            dens=(
                None
                if dens is None and temp is None
                else (dens if dens is not None else temp)
            ),
            bathy=bathy,
        )

    if not has_dask:
        v_np = np.asarray(v_data)
        nout_est = _infer_nout()
        v_is_1d_np = _is_1d_isopycnal_input(v_np, target_kind, dens, temp, sal)
        if v_is_1d_np:
            if dens is not None:
                base_shape_np = tuple(int(s) for s in dens[0].shape)
                base_dims_np = dens[1]
            else:
                assert temp is not None and sal is not None
                base_shape_np = np.broadcast_shapes(temp[0].shape, sal[0].shape)
                base_dims_np = temp[1] if temp[0].ndim >= sal[0].ndim else sal[1]
        else:
            base_shape_np = tuple(int(s) for s in v_np.shape)
            base_dims_np = v_dims

        return _execute_ocean_interp_unit(
            v_data=v_np,
            v_dims=v_dims,
            v_is_1d=v_is_1d_np,
            base_shape=base_shape_np,
            base_dims=base_dims_np,
            vdim=vdim,
            axis=axis,
            nout=nout_est,
            itemsize=max(1, int(np.dtype(v_np.dtype).itemsize)),
            can_acc=can_acc,
            target_kind=target_kind,
            method_kind=method_kind,
            levels_arr=levels_arr,
            src_z=None if src_z is None else (np.asarray(src_z[0]), src_z[1]),
            dst_z=None if dst_z is None else (np.asarray(dst_z[0]), dst_z[1]),
            src_e=None if src_e is None else (np.asarray(src_e[0]), src_e[1]),
            dst_e=None if dst_e is None else (np.asarray(dst_e[0]), dst_e[1]),
            src_th=None if src_th is None else (np.asarray(src_th[0]), src_th[1]),
            dst_th=None if dst_th is None else (np.asarray(dst_th[0]), dst_th[1]),
            dens=None if dens is None else (np.asarray(dens[0]), dens[1]),
            temp=None if temp is None else (np.asarray(temp[0]), temp[1]),
            sal=None if sal is None else (np.asarray(sal[0]), sal[1]),
            bathy=None if bathy is None else (np.asarray(bathy[0]), bathy[1]),
            ssh=None if ssh is None else (np.asarray(ssh[0]), ssh[1]),
            cs_arr=cs_arr,
            hc=hc,
            vtransform=vtransform,
            positive_down=positive_down,
            inversion_mode=inversion_mode,
            extrapolate=extrapolate,
            p_ref_val=p_ref_val,
            eos=eos,
            density_anomaly=density_anomaly,
            auto_stream=auto_stream,
            chunk_size=chunk_size,
            num_threads=num_threads,
        )

    import dask.array as dask_da

    v_is_1d = _is_1d_isopycnal_input(v_data, target_kind, dens, temp, sal)
    if v_is_1d:
        if dens is not None:
            base_raw, base_dims = dens
        else:
            assert temp is not None and sal is not None
            base_raw, base_dims = temp if temp[0].ndim >= sal[0].ndim else sal
        v_1d_arg: Any = v_data if is_dask_array(v_data) else np.asarray(v_data)
    else:
        base_raw, base_dims = v_data, v_dims
        v_1d_arg = None

    base_dask = (
        base_raw
        if is_dask_array(base_raw)
        else dask_da.from_array(np.asarray(base_raw))
    )
    nout = _infer_nout()
    out_dtype = _resolve_ocean_out_dtype(
        v_data,
        src_z=src_z,
        dst_z=dst_z,
        src_e=src_e,
        dst_e=dst_e,
        src_th=src_th,
        dst_th=dst_th,
        dens=dens,
        temp=temp,
        sal=sal,
        bathy=bathy,
        ssh=ssh,
    )

    def _has_vert_chunks(entry: tuple[Any, tuple[str, ...]] | None) -> bool:
        if entry is None or not is_dask_array(entry[0]):
            return False
        arr_d, d_names = entry
        if vdim is None or vdim not in d_names:
            return False
        return len(arr_d.chunks[d_names.index(vdim)]) > 1

    has_v_chunks = (
        len(base_dask.chunks[axis]) > 1
        or _has_vert_chunks(src_z)
        or _has_vert_chunks(temp)
        or _has_vert_chunks(sal)
    )
    if can_acc and has_v_chunks and auto_stream is not False:
        if len(base_dask.chunks[axis]) == 1:
            for entry in (temp, sal, src_z):
                if _has_vert_chunks(entry):
                    assert entry is not None and vdim is not None
                    v_ax_e = entry[1].index(vdim)
                    base_dask = base_dask.rechunk({axis: entry[0].chunks[v_ax_e]})
                    break
        nlev_d = int(base_dask.shape[axis])
        tile_cols_est = max(
            1, math.prod(c[0] for i, c in enumerate(base_dask.chunks) if i != axis)
        )
        eff_k_tile = _plan_ocean_interp_slab_k(
            nlev=nlev_d,
            ncol=tile_cols_est,
            nout=nout,
            itemsize=out_dtype.itemsize,
            n_active_fields=3 if (target_kind == "isopycnal" and dens is None) else 2,
            target_kind=target_kind,
            method_kind=method_kind,
            chunk_size=chunk_size,
        )
        return _stream_ocean_lazy_vertical(
            dask_da=dask_da,
            base_dask=base_dask,
            base_dims=base_dims,
            vdim=vdim,
            axis=axis,
            v_is_1d=v_is_1d,
            v_1d_arg=v_1d_arg,
            nout=nout,
            out_dtype=out_dtype,
            target_kind=target_kind,
            method_kind=method_kind,
            levels_arr=levels_arr,
            src_z=src_z,
            dst_z=dst_z,
            src_e=src_e,
            dst_e=dst_e,
            src_th=src_th,
            dst_th=dst_th,
            temp=temp,
            sal=sal,
            bathy=bathy,
            p_ref_val=p_ref_val,
            eos=eos,
            positive_down=positive_down,
            inversion_mode=inversion_mode,
            extrapolate=extrapolate,
            sub_k=eff_k_tile,
            num_threads=num_threads,
        )

    # Non-streamable mode with multi-chunk vertical axis: merge vertical axis only here.
    if len(base_dask.chunks[axis]) > 1:
        base_dask = base_dask.rechunk({axis: -1})
    out_chunks = tuple(
        (nout,) if i == axis else c for i, c in enumerate(base_dask.chunks)
    )

    dask_names: list[str] = []
    dask_arrays: list[Any] = []
    dask_squeeze: list[tuple[int, ...]] = []
    dask_dims: list[tuple[str, ...]] = []
    np_fixed: dict[str, np.ndarray] = {}
    np_sliced: dict[str, tuple[np.ndarray, tuple[str, ...]]] = {}

    def _expand_1d_lazy(arr_1d: Any) -> tuple[Any, tuple[int, ...]]:
        arr_1c = arr_1d.rechunk((-1,)) if len(arr_1d.chunks[0]) > 1 else arr_1d
        idx_t = tuple(
            slice(None) if bi == axis else None for bi in range(base_dask.ndim)
        )
        sq = tuple(bi for bi in range(base_dask.ndim) if bi != axis)
        return arr_1c[idx_t], sq

    v_1d_is_dask = v_is_1d and is_dask_array(v_1d_arg)
    if v_1d_is_dask:
        v_1d_exp, v_1d_sq = _expand_1d_lazy(v_1d_arg)
        dask_names.append("__v_1d__")
        dask_arrays.append(v_1d_exp)
        dask_squeeze.append(v_1d_sq)
        dask_dims.append(v_dims)

    for key, entry in aux_entries.items():
        if entry is None:
            continue
        if v_is_1d and (
            (dens is not None and key == "dens")
            or (dens is None and key in ("temp", "sal") and base_raw is entry[0])
        ):
            continue
        arr, dims = entry
        has_non_vert = any(d != vdim for d in dims) and (
            arr.ndim > 1 or dims[0] in base_dims
        )
        if not has_non_vert:
            if is_dask_array(arr):
                aligned_1d, sq_1d = _expand_1d_lazy(arr)
                dask_names.append(key)
                dask_arrays.append(aligned_1d)
                dask_squeeze.append(sq_1d)
                dask_dims.append(dims)
            else:
                np_fixed[key] = np.asarray(arr)
        elif is_dask_array(arr):
            aligned, sq_axes = _align_lazy_aux_to_base(
                arr, dims, base_dims, base_dask.chunks, vdim
            )
            dask_names.append(key)
            dask_arrays.append(aligned)
            dask_squeeze.append(sq_axes)
            dask_dims.append(
                tuple(d for bi, d in enumerate(base_dims) if bi not in sq_axes)
            )
        else:
            np_sliced[key] = (np.asarray(arr), dims)

    def _block_interp(
        base_blk: np.ndarray, *extra_blks: np.ndarray, block_info: Any = None
    ) -> np.ndarray:
        loc: tuple[tuple[int, int], ...] = block_info[0]["array-location"]
        resolved: dict[str, np.ndarray | None] = {k: None for k in aux_entries}
        resolved_dims: dict[str, tuple[str, ...]] = {
            k: (base_dims if v is None else v[1]) for k, v in aux_entries.items()
        }
        resolved.update(np_fixed)
        for k, (arr_np, arr_dims) in np_sliced.items():
            resolved[k] = _slice_aux_for_block(arr_np, arr_dims, base_dims, loc, vdim)
        v_1d_blk: np.ndarray | None = None
        for k, blk, sq_axes, post_dims in zip(
            dask_names, extra_blks, dask_squeeze, dask_dims, strict=False
        ):
            b_np = np.asarray(blk)
            if sq_axes:
                b_np = np.squeeze(b_np, axis=sq_axes)
            if k == "__v_1d__":
                v_1d_blk = b_np
            else:
                resolved[k] = b_np
                resolved_dims[k] = post_dims

        if v_is_1d:
            vals_blk = v_1d_blk if v_1d_is_dask else np.asarray(v_1d_arg)
            assert vals_blk is not None
            if dens is not None:
                resolved["dens"] = np.asarray(base_blk)
                resolved_dims["dens"] = base_dims
            elif temp is not None and base_raw is temp[0]:
                resolved["temp"] = np.asarray(base_blk)
                resolved_dims["temp"] = base_dims
            else:
                resolved["sal"] = np.asarray(base_blk)
                resolved_dims["sal"] = base_dims
        else:
            vals_blk = np.asarray(base_blk)

        def _pair_for(key: str) -> tuple[np.ndarray, tuple[str, ...]] | None:
            arr_v = resolved[key]
            return None if arr_v is None else (arr_v, resolved_dims[key])

        return _execute_ocean_interp_unit(
            v_data=vals_blk,
            v_dims=v_dims,
            v_is_1d=v_is_1d,
            base_shape=tuple(int(s) for s in base_blk.shape),
            base_dims=base_dims,
            vdim=vdim,
            axis=axis,
            nout=nout,
            itemsize=out_dtype.itemsize,
            can_acc=can_acc,
            target_kind=target_kind,
            method_kind=method_kind,
            levels_arr=levels_arr,
            src_z=_pair_for("src_z"),
            dst_z=_pair_for("dst_z"),
            src_e=_pair_for("src_e"),
            dst_e=_pair_for("dst_e"),
            src_th=_pair_for("src_th"),
            dst_th=_pair_for("dst_th"),
            dens=_pair_for("dens"),
            temp=_pair_for("temp"),
            sal=_pair_for("sal"),
            bathy=_pair_for("bathy"),
            ssh=_pair_for("ssh"),
            cs_arr=cs_arr,
            hc=hc,
            vtransform=vtransform,
            positive_down=positive_down,
            inversion_mode=inversion_mode,
            extrapolate=extrapolate,
            p_ref_val=p_ref_val,
            eos=eos,
            density_anomaly=density_anomaly,
            auto_stream=auto_stream,
            chunk_size=chunk_size,
            num_threads=num_threads,
        )

    return map_blocks_with_context(
        _block_interp,
        base_dask,
        *dask_arrays,
        context_num_threads=num_threads,
        chunks=out_chunks,
        dtype=out_dtype,
        meta=np.empty((), dtype=out_dtype),
    )


def ocean_vertical_interpolate(
    values: _OceanFieldT,
    *,
    target: str = "depth",
    levels: Any = None,
    source_depth: Any = None,
    target_depth: Any = None,
    source_edges: Any = None,
    target_edges: Any = None,
    source_thickness: Any = None,
    target_thickness: Any = None,
    density: Any = None,
    temperature: Any = None,
    salinity: Any = None,
    p_ref: float | None = None,
    eos: str = "teos10",
    density_anomaly: bool = True,
    bathymetry: Any = None,
    ssh: Any = None,
    cs: Any = None,
    hc: float = 0.0,
    vtransform: int = 2,
    positive: str | bool | None = "auto",
    method: str = "linear",
    inversion_mode: str = "first_crossing",
    extrapolate: str = "nan",
    dim: str | None = None,
    axis: int = -1,
    target_dim: str | None = None,
    variables: Sequence[str] | None = None,
    include_depth: bool = False,
    keep_attrs: bool = True,
    auto_stream: bool | None = None,
    chunk_size: int | Literal["auto"] | None = "auto",
    num_threads: int | None = None,
) -> _OceanFieldT:
    """Interpolate ocean fields across depth (``z``/``z*``), terrain-following (``sigma``/``s``),
    and potential-density (``isopycnal``) vertical coordinates.

    Parameters
    ----------
    values : ndarray, xarray.DataArray, or xarray.Dataset
        Input ocean tracer(s) (or depth coordinate for ``target="isopycnal"``).
    target : {"depth", "isopycnal", "sigma"}, default "depth"
        Target vertical coordinate family (aliases ``"z"``, ``"z*"``, ``"s"``,
        ``"sigma_theta"``, ``"sigma0"``, ``"sigma2"``, ``"sigma4"`` are accepted).
    levels : array_like, optional
        1D target coordinate values (depths in [m], dimensionless ``sigma``/``s``
        levels in ``[-1, 0]`` or ``[0, 1]``, or target potential densities in [kg m-3]).
    source_depth : array_like, xarray.DataArray, or str, optional
        Source depth coordinate (1D ``(nlev,)``, spatial ``(nlev, ...)``, or full ND).
        Automatically inferred from the vertical coordinate on ``xarray`` inputs when omitted.
    target_depth : array_like, xarray.DataArray, or str, optional
        Explicit 1D or ND target depth array (e.g. precomputed ``z*`` or NEMO/ROMS ``s``-depths).
    source_edges, target_edges : array_like or xarray.DataArray, optional
        Cell interface depths ``[z_{k-1/2}, z_{k+1/2}]`` (length ``nlev + 1`` / ``nout + 1``)
        for ``method="conservative"``.
    source_thickness, target_thickness : array_like or xarray.DataArray, optional
        Layer thicknesses (e.g., NEMO ``e3t`` with partial bottom cells) used to build
        exact cell interfaces for ``method="conservative"``.
    density : array_like, xarray.DataArray, or str, optional
        Potential density field for ``target="isopycnal"``. When omitted, computed
        automatically from ``(temperature, salinity)`` via :func:`ocean_potential_density`.
    temperature, salinity : array_like, xarray.DataArray, or str, optional
        Temperature and salinity inputs used to diagnose potential density when
        ``target="isopycnal"`` and ``density is None``.
    p_ref : float, optional
        Reference sea pressure [dbar] when diagnosing potential density (defaults to
        ``0.0`` for ``sigma0``/``isopycnal``, ``2000.0`` for ``sigma2``, ``4000.0`` for ``sigma4``).
    eos : {"teos10", "eos80", "jm95"}, default "teos10"
        Equation of state used when diagnosing potential density automatically.
    density_anomaly : bool, default True
        Whether auto-diagnosed density uses anomaly ``sigma = rho - 1000`` [kg m-3].
    bathymetry : array_like, xarray.DataArray, or str, optional
        Positive seafloor depth ``H`` [m] for strict seafloor masking and on-the-fly
        ``target="sigma"`` coordinate construction. Applies to
        ``target="depth"`` and ``target="sigma"``; ignored for ``target="isopycnal"``.
    ssh : array_like, xarray.DataArray, or str, optional
        Free-surface height ``zeta`` [m] for ``target="sigma"`` (default ``0``).
    cs : array_like, optional
        1D ROMS/NEMO vertical stretching curve ``C(s)`` for ``target="sigma"``.
    hc : float, default 0.0
        Critical depth ``h_c`` [m] for stretched ``target="sigma"`` coordinates.
    vtransform : {1, 2}, default 2
        ROMS vertical transformation equation (``2``: Shchepetkin & McWilliams 2005;
        ``1``: Song & Haidvogel 1994).
    positive : {"auto", "down", "up"}, default "auto"
        Depth sign convention (honors CF ``positive`` attribute on ``xarray`` coordinates).
    method : {"linear", "pchip", "conservative"}, default "linear"
        Vertical interpolation/remapping kernel.
    inversion_mode : {"first_crossing", "deepest_crossing", "monotone_envelope"}, default "first_crossing"
        Mixed-layer density inversion policy for ``target="isopycnal"``.
    extrapolate : {"nan", "clamp"}, default "nan"
        Behavior outside the wet ocean column (outcrops, incrops, below seafloor).
    dim : str, optional
        Vertical dimension name for ``xarray`` inputs (auto-detected when omitted).
    axis : int, default -1
        Vertical axis index for NumPy array inputs.
    target_dim : str, optional
        Output vertical dimension name for ``xarray`` outputs (defaults to
        ``"depth"``, ``"sigma"``, or ``"isopycnal"``).
    variables : sequence of str, optional
        Subset of ``xarray.Dataset`` variables to interpolate.
    include_depth : bool, default False
        When ``True`` on ``xarray.Dataset`` with ``target="isopycnal"``, also remap
        depth ``z`` onto the target isopycnal surfaces as variable ``"depth"``.
    keep_attrs : bool, default True
        Preserve variable/dataset attributes (including CF-1.8 ``grid_mapping``).

    Returns
    -------
    ndarray, xarray.DataArray, or xarray.Dataset
        Vertically remapped ocean field(s) preserving native ``float32``/``float64``
        precision and ``xarray`` coordinates/metadata.
    """
    target_kind, target_pref_default = _normalize_target(target)
    method_kind = _normalize_method(method)
    pos_down = _normalize_positive(positive)
    p_ref_val = (
        float(p_ref)
        if p_ref is not None
        else (target_pref_default if target_pref_default is not None else 0.0)
    )

    # ------------------------------------------------------------------
    # Fast pure-NumPy path (never imports xarray!)
    # ------------------------------------------------------------------
    if not is_dataarray(values) and not is_dataset(values):

        def _coerce_lazy_or_array(val: Any) -> Any:
            if val is None:
                return None
            return val if is_dask_array(val) else np.asarray(val)

        v_data = values if is_dask_array(values) else np.asarray(values)
        if v_data.ndim == 0:
            raise ValueError("values must be at least 1D")

        levels_arr = None if levels is None else np.asarray(levels)
        src_z_data = _coerce_lazy_or_array(source_depth)
        dst_z_data = _coerce_lazy_or_array(target_depth)
        src_e_data = _coerce_lazy_or_array(source_edges)
        dst_e_data = _coerce_lazy_or_array(target_edges)
        src_th_data = _coerce_lazy_or_array(source_thickness)
        dst_th_data = _coerce_lazy_or_array(target_thickness)
        bathy_data = _coerce_lazy_or_array(bathymetry)
        ssh_data = _coerce_lazy_or_array(ssh)
        cs_arr = None if cs is None else np.asarray(cs)

        dens_data: Any | None = None
        temp_data_raw: Any | None = None
        sal_data_raw: Any | None = None
        if target_kind == "isopycnal":
            if density is not None:
                dens_data = _coerce_lazy_or_array(density)
            elif temperature is not None and salinity is not None:
                temp_data_raw = _coerce_lazy_or_array(temperature)
                sal_data_raw = _coerce_lazy_or_array(salinity)
                raw_rank = max(v_data.ndim, temp_data_raw.ndim, sal_data_raw.ndim)
                ax_hint = axis % raw_rank
                nout_hint = 1 if levels_arr is None else int(levels_arr.size)
                if not _should_stream_isopycnal_direct(
                    v_data,
                    temp_data_raw,
                    sal_data_raw,
                    vdim=None,
                    axis_hint=ax_hint,
                    method_kind=method_kind,
                    density_anomaly=density_anomaly,
                    extrapolate=extrapolate,
                    auto_stream=auto_stream,
                    chunk_size=chunk_size,
                    nout=nout_hint,
                ):
                    dens_data = ocean_potential_density(
                        temp_data_raw,
                        sal_data_raw,
                        p_ref=p_ref_val,
                        eos=eos,
                        anomaly=density_anomaly,
                        chunk_size=chunk_size,
                        num_threads=num_threads,
                    )
            else:
                raise ValueError(
                    "target='isopycnal' requires density=... or (temperature=..., salinity=...)"
                )

        # Resolve axis against whichever of values / density / T / S has higher rank (for 1D depth -> isopycnal)
        rank_candidates = [v_data.ndim]
        if target_kind == "isopycnal":
            if dens_data is not None:
                rank_candidates.append(dens_data.ndim)
            if temp_data_raw is not None:
                rank_candidates.append(temp_data_raw.ndim)
            if sal_data_raw is not None:
                rank_candidates.append(sal_data_raw.ndim)
        base_ndim = max(rank_candidates)
        ax = axis % base_ndim
        full_dims = tuple(f"_dim_{i}" for i in range(base_ndim))
        vdim_raw = full_dims[ax]

        non_v_dims_raw = tuple(d for d in full_dims if d != vdim_raw)

        def _raw_pair(
            arr: Any | None, *, is_horiz: bool = False
        ) -> tuple[Any, tuple[str, ...]] | None:
            if arr is None:
                return None
            if is_horiz:
                if arr.ndim == 0:
                    return (arr, ())
                if arr.ndim <= len(non_v_dims_raw):
                    return (arr, non_v_dims_raw[len(non_v_dims_raw) - arr.ndim :])
                return (arr, full_dims[max(0, base_ndim - arr.ndim) :])
            if arr.ndim == 1:
                return (arr, (vdim_raw,))
            return (arr, full_dims[base_ndim - arr.ndim :])

        return cast(
            _OceanFieldT,
            _interpolate_chunked(
                v_data,
                full_dims[base_ndim - v_data.ndim :],
                vdim=vdim_raw,
                axis=ax,
                target_kind=target_kind,
                method_kind=method_kind,
                levels_arr=levels_arr,
                src_z=_raw_pair(src_z_data),
                dst_z=_raw_pair(dst_z_data),
                src_e=_raw_pair(src_e_data),
                dst_e=_raw_pair(dst_e_data),
                src_th=_raw_pair(src_th_data),
                dst_th=_raw_pair(dst_th_data),
                dens=_raw_pair(dens_data),
                temp=_raw_pair(temp_data_raw),
                sal=_raw_pair(sal_data_raw),
                bathy=_raw_pair(bathy_data, is_horiz=True),
                ssh=_raw_pair(ssh_data, is_horiz=True),
                cs_arr=cs_arr,
                hc=hc,
                vtransform=vtransform,
                positive_down=pos_down,
                inversion_mode=inversion_mode,
                extrapolate=extrapolate,
                p_ref_val=p_ref_val,
                eos=eos,
                density_anomaly=density_anomaly,
                auto_stream=auto_stream,
                chunk_size=chunk_size,
                num_threads=num_threads,
            ),
        )

    # ------------------------------------------------------------------
    # xarray.DataArray / xarray.Dataset path
    # ------------------------------------------------------------------
    xr = import_xarray()
    new_vdim = target_dim or target_kind

    def _history_entry(vars_used: Iterable[str] | None = None) -> str:
        parts = [
            "fullpos ocean_vertical_interpolate",
            f"target={target_kind}",
            f"method={method_kind}",
        ]
        if target_kind == "isopycnal":
            parts.append(f"inversion_mode={inversion_mode}")
        if extrapolate != "nan":
            parts.append(f"extrapolate={extrapolate}")
        if vars_used is not None:
            vlist = list(vars_used)
            if vlist:
                parts.append("variables=" + ",".join(vlist))
        return " ".join(parts)

    if is_dataarray(values):
        vdim = _detect_ocean_vertical_dim(values, dim)
        v_dims = tuple(str(d) for d in values.dims)
        ax = v_dims.index(vdim)

        src_z_input = source_depth
        if src_z_input is None and target_kind != "isopycnal" and vdim in values.coords:
            src_z_input = values.coords[vdim]

        horiz_dims = tuple(d for d in v_dims if d != vdim)
        aux_map, pos_down = _resolve_ocean_aux_bundle(
            dataset=None,
            v_dims=v_dims,
            horiz_dims=horiz_dims,
            src_z_input=src_z_input,
            target_depth=target_depth,
            source_edges=source_edges,
            target_edges=target_edges,
            source_thickness=source_thickness,
            target_thickness=target_thickness,
            bathymetry=bathymetry,
            ssh=ssh,
            pos_down=pos_down,
        )
        levels_arr = (
            None
            if levels is None
            else np.asarray(levels.values if is_dataarray(levels) else levels)
        )
        cs_arr = (
            None if cs is None else np.asarray(cs.values if is_dataarray(cs) else cs)
        )

        dens_arr: Any = None
        dens_da: Any | None = None
        temp_arr: Any = None
        temp_da: Any | None = None
        sal_arr: Any = None
        sal_da: Any | None = None
        if target_kind == "isopycnal":
            if density is not None:
                dens_arr, dens_da = _resolve_da_or_array(
                    density, expected_dims=v_dims, vdim=vdim, allow_dask=True
                )
            elif temperature is not None and salinity is not None:
                nout_hint = 1 if levels_arr is None else int(levels_arr.size)
                if _should_stream_isopycnal_direct(
                    values,
                    temperature,
                    salinity,
                    vdim=vdim,
                    axis_hint=ax,
                    method_kind=method_kind,
                    density_anomaly=density_anomaly,
                    extrapolate=extrapolate,
                    auto_stream=auto_stream,
                    chunk_size=chunk_size,
                    nout=nout_hint,
                ):
                    temp_arr, temp_da = _resolve_da_or_array(
                        temperature, expected_dims=v_dims, vdim=vdim, allow_dask=True
                    )
                    sal_arr, sal_da = _resolve_da_or_array(
                        salinity,
                        expected_dims=(
                            tuple(str(d) for d in temp_da.dims)
                            if temp_da is not None
                            else v_dims
                        ),
                        vdim=vdim,
                        allow_dask=True,
                    )
                else:
                    dens_da = ocean_potential_density(
                        temperature,
                        salinity,
                        p_ref=p_ref_val,
                        eos=eos,
                        anomaly=density_anomaly,
                        chunk_size=chunk_size,
                        num_threads=num_threads,
                    )
                    dens_arr, dens_da = _resolve_da_or_array(
                        dens_da, expected_dims=v_dims, vdim=vdim, allow_dask=True
                    )
            else:
                raise ValueError(
                    "target='isopycnal' requires density=... or (temperature=..., salinity=...)"
                )

        # Support remapping a 1D depth DataArray against a multi-D density or T/S DataArray!
        template = values
        out_dims_base = v_dims
        tmpl_cand = (
            dens_da
            if dens_da is not None
            else (
                temp_da
                if (
                    temp_da is not None
                    and (sal_da is None or temp_da.ndim >= sal_da.ndim)
                )
                else sal_da
            )
        )
        if (
            target_kind == "isopycnal"
            and tmpl_cand is not None
            and tmpl_cand.ndim > values.ndim
        ):
            tmpl_vdim = _locate_template_vdim(tmpl_cand, vdim, int(values.shape[ax]))
            if tmpl_vdim != vdim:
                dens_da = _rename_vdim_da(dens_da, tmpl_vdim, vdim)
                temp_da = _rename_vdim_da(temp_da, tmpl_vdim, vdim)
                sal_da = _rename_vdim_da(sal_da, tmpl_vdim, vdim)
                tmpl_cand = _rename_vdim_da(tmpl_cand, tmpl_vdim, vdim)
            template = tmpl_cand
            out_dims_base = tuple(str(d) for d in tmpl_cand.dims)
            ax = out_dims_base.index(vdim)

        raw_out = _interpolate_chunked(
            values.data,
            v_dims,
            vdim=vdim,
            axis=ax,
            target_kind=target_kind,
            method_kind=method_kind,
            levels_arr=levels_arr,
            src_z=_make_aux_pair(*aux_map["src_z"], out_dims_base, vdim),
            dst_z=_make_aux_pair(*aux_map["dst_z"], out_dims_base, vdim),
            src_e=_make_aux_pair(*aux_map["src_e"], out_dims_base, vdim),
            dst_e=_make_aux_pair(*aux_map["dst_e"], out_dims_base, vdim),
            src_th=_make_aux_pair(*aux_map["src_th"], out_dims_base, vdim),
            dst_th=_make_aux_pair(*aux_map["dst_th"], out_dims_base, vdim),
            dens=_make_aux_pair(dens_arr, dens_da, out_dims_base, vdim),
            temp=_make_aux_pair(temp_arr, temp_da, out_dims_base, vdim),
            sal=_make_aux_pair(sal_arr, sal_da, out_dims_base, vdim),
            bathy=_make_aux_pair(*aux_map["bathy"], horiz_dims, vdim),
            ssh=_make_aux_pair(*aux_map["ssh"], horiz_dims, vdim),
            cs_arr=cs_arr,
            hc=hc,
            vtransform=vtransform,
            positive_down=pos_down,
            inversion_mode=inversion_mode,
            extrapolate=extrapolate,
            p_ref_val=p_ref_val,
            eos=eos,
            density_anomaly=density_anomaly,
            auto_stream=auto_stream,
            chunk_size=chunk_size,
            num_threads=num_threads,
        )

        out_dims = tuple(new_vdim if d == vdim else d for d in out_dims_base)
        nout = raw_out.shape[ax]
        target_coord_vals = _resolve_target_coord_vals(
            levels_arr, aux_map["dst_z"][0], aux_map["dst_e"][0], nout
        )

        t_attrs = _target_coord_attrs(
            target_kind,
            positive_down=_effective_positive_down(
                pos_down, aux_map["src_z"][0], aux_map["src_e"][0]
            ),
            p_ref=p_ref_val,
            eos=eos,
        )
        coords = _build_ocean_coords(
            template,
            vdim,
            new_vdim,
            target_coord_vals,
            t_attrs,
            nout,
            is_dataarray_template=True,
        )
        out_attrs = dict(values.attrs) if keep_attrs else {}
        out_attrs = append_history(out_attrs, _history_entry())
        return cast(
            _OceanFieldT,
            xr.DataArray(
                raw_out, dims=out_dims, coords=coords, attrs=out_attrs, name=values.name
            ),
        )

    # ------------------------------------------------------------------
    # xarray.Dataset path
    # ------------------------------------------------------------------
    ds = values
    vdim = _detect_ocean_vertical_dim(ds, dim)

    excluded_aux: set[str] = set()
    for aux in (source_depth, source_edges, source_thickness, density):
        if isinstance(aux, str):
            excluded_aux.add(aux)

    if variables is not None:
        selected = tuple(str(v) for v in variables)
        for name in selected:
            if name not in ds.data_vars:
                raise ValueError(f"requested variable {name!r} not found in Dataset")
    else:
        vertical_vars = [name for name, da in ds.data_vars.items() if vdim in da.dims]
        filtered = [name for name in vertical_vars if name not in excluded_aux]
        selected = tuple(
            str(name) for name in (filtered if filtered else vertical_vars)
        )
        if not selected:
            raise ValueError(
                f"Dataset contains no variables along vertical dimension {vdim!r}"
            )

    # Pre-resolve shared auxiliary inputs once across all selected variables.
    ref_da = ds[selected[0]]
    ref_dims = tuple(str(d) for d in ref_da.dims)
    horiz_dims = tuple(d for d in ref_dims if d != vdim)

    src_z_input = source_depth
    if src_z_input is None and vdim in ds.coords:
        src_z_input = ds.coords[vdim]
    aux_map, pos_down = _resolve_ocean_aux_bundle(
        dataset=ds,
        v_dims=ref_dims,
        horiz_dims=horiz_dims,
        src_z_input=src_z_input,
        target_depth=target_depth,
        source_edges=source_edges,
        target_edges=target_edges,
        source_thickness=source_thickness,
        target_thickness=target_thickness,
        bathymetry=bathymetry,
        ssh=ssh,
        pos_down=pos_down,
    )
    src_z_arr, src_z_da = aux_map["src_z"]
    dst_z_arr, dst_z_da = aux_map["dst_z"]
    src_e_arr, src_e_da = aux_map["src_e"]
    dst_e_arr, dst_e_da = aux_map["dst_e"]
    src_th_arr, src_th_da = aux_map["src_th"]
    dst_th_arr, dst_th_da = aux_map["dst_th"]
    bathy_arr, bathy_da = aux_map["bathy"]
    ssh_arr, ssh_da = aux_map["ssh"]
    levels_arr = (
        None
        if levels is None
        else np.asarray(levels.values if is_dataarray(levels) else levels)
    )
    cs_arr = None if cs is None else np.asarray(cs.values if is_dataarray(cs) else cs)

    dens_da_shared: Any | None = None
    ts_in_pair: tuple[Any, Any] | None = None
    if target_kind == "isopycnal":
        if density is not None:
            if isinstance(density, str):
                dens_da_shared = (
                    ds[density] if density in ds.data_vars else ds.coords[density]
                )
            else:
                dens_da_shared = density
        else:
            if temperature is not None and salinity is not None:
                t_in = ds[temperature] if isinstance(temperature, str) else temperature
                s_in = ds[salinity] if isinstance(salinity, str) else salinity
            else:
                t_in, s_in = _auto_detect_dataset_ts(ds, vdim)
            ts_in_pair = (t_in, s_in)
            nout_hint = 1 if levels_arr is None else int(levels_arr.size)
            if not _should_stream_isopycnal_direct(
                ref_da,
                t_in,
                s_in,
                vdim=vdim,
                axis_hint=ref_dims.index(vdim),
                method_kind=method_kind,
                density_anomaly=density_anomaly,
                extrapolate=extrapolate,
                auto_stream=auto_stream,
                chunk_size=chunk_size,
                nout=nout_hint,
            ):
                dens_da_shared = ocean_potential_density(
                    t_in,
                    s_in,
                    p_ref=p_ref_val,
                    eos=eos,
                    anomaly=density_anomaly,
                    chunk_size=chunk_size,
                    num_threads=num_threads,
                )

    out_vars: dict[str, Any] = {}
    nout_final: int | None = None

    for name in selected:
        da = ds[name]
        if vdim not in da.dims:
            da_out = da.copy(deep=False)
            if not keep_attrs:
                da_out.attrs = {}
            out_vars[name] = da_out
            continue
        da_dims: tuple[str, ...] = tuple(str(d) for d in da.dims)
        ax = da_dims.index(vdim)
        da_horiz_dims = tuple(d for d in da_dims if d != vdim)

        def _resolve_var_aux(
            val: Any,
            cached: tuple[Any, Any | None],
            exp_dims: tuple[str, ...],
        ) -> tuple[Any, Any | None]:
            if val is None or exp_dims == ref_dims:
                return cached
            return _resolve_da_or_array(
                val, dataset=ds, expected_dims=exp_dims, vdim=vdim, allow_dask=True
            )

        var_src_z, var_src_z_da = _resolve_var_aux(
            src_z_input, (src_z_arr, src_z_da), da_dims
        )
        var_dst_z, var_dst_z_da = _resolve_var_aux(
            target_depth, (dst_z_arr, dst_z_da), da_dims
        )
        var_src_e, var_src_e_da = _resolve_var_aux(
            source_edges, (src_e_arr, src_e_da), da_dims
        )
        var_dst_e, var_dst_e_da = _resolve_var_aux(
            target_edges, (dst_e_arr, dst_e_da), da_dims
        )
        var_src_th, var_src_th_da = _resolve_var_aux(
            source_thickness, (src_th_arr, src_th_da), da_dims
        )
        var_dst_th, var_dst_th_da = _resolve_var_aux(
            target_thickness, (dst_th_arr, dst_th_da), da_dims
        )
        var_dens, var_dens_da = (
            _resolve_da_or_array(
                dens_da_shared,
                dataset=ds,
                expected_dims=da_dims,
                vdim=vdim,
                allow_dask=True,
            )
            if dens_da_shared is not None
            else (None, None)
        )
        var_temp, var_temp_da = (
            _resolve_da_or_array(
                ts_in_pair[0],
                dataset=ds,
                expected_dims=da_dims,
                vdim=vdim,
                allow_dask=True,
            )
            if (dens_da_shared is None and ts_in_pair is not None)
            else (None, None)
        )
        var_sal, var_sal_da = (
            _resolve_da_or_array(
                ts_in_pair[1],
                dataset=ds,
                expected_dims=da_dims,
                vdim=vdim,
                allow_dask=True,
            )
            if (dens_da_shared is None and ts_in_pair is not None)
            else (None, None)
        )
        var_bathy, var_bathy_da = (
            _resolve_da_or_array(
                bathymetry, dataset=ds, expected_dims=da_horiz_dims, allow_dask=True
            )
            if bathymetry is not None
            else (bathy_arr, bathy_da)
        )
        var_ssh, var_ssh_da = (
            _resolve_da_or_array(
                ssh, dataset=ds, expected_dims=da_horiz_dims, allow_dask=True
            )
            if ssh is not None
            else (ssh_arr, ssh_da)
        )

        raw_out = _interpolate_chunked(
            da.data,
            da_dims,
            vdim=vdim,
            axis=ax,
            target_kind=target_kind,
            method_kind=method_kind,
            levels_arr=levels_arr,
            src_z=_make_aux_pair(var_src_z, var_src_z_da, da_dims, vdim),
            dst_z=_make_aux_pair(var_dst_z, var_dst_z_da, da_dims, vdim),
            src_e=_make_aux_pair(var_src_e, var_src_e_da, da_dims, vdim),
            dst_e=_make_aux_pair(var_dst_e, var_dst_e_da, da_dims, vdim),
            src_th=_make_aux_pair(var_src_th, var_src_th_da, da_dims, vdim),
            dst_th=_make_aux_pair(var_dst_th, var_dst_th_da, da_dims, vdim),
            dens=_make_aux_pair(var_dens, var_dens_da, da_dims, vdim),
            temp=_make_aux_pair(var_temp, var_temp_da, da_dims, vdim),
            sal=_make_aux_pair(var_sal, var_sal_da, da_dims, vdim),
            bathy=_make_aux_pair(var_bathy, var_bathy_da, da_horiz_dims, vdim),
            ssh=_make_aux_pair(var_ssh, var_ssh_da, da_horiz_dims, vdim),
            cs_arr=cs_arr,
            hc=hc,
            vtransform=vtransform,
            positive_down=pos_down,
            inversion_mode=inversion_mode,
            extrapolate=extrapolate,
            p_ref_val=p_ref_val,
            eos=eos,
            density_anomaly=density_anomaly,
            auto_stream=auto_stream,
            chunk_size=chunk_size,
            num_threads=num_threads,
        )
        nout_final = raw_out.shape[ax]
        out_dims = tuple(new_vdim if d == vdim else d for d in da_dims)
        var_attrs = dict(da.attrs) if keep_attrs else {}
        out_vars[name] = (out_dims, raw_out, var_attrs)

    eff_pos_down_attr = _effective_positive_down(pos_down, src_z_arr, src_e_arr)

    # Optionally remap depth `z` onto target isopycnals as `"depth"`.
    if (
        include_depth
        and target_kind == "isopycnal"
        and src_z_arr is not None
        and (dens_da_shared is not None or ts_in_pair is not None)
    ):

        def _canon_to_ref(obj: Any) -> tuple[Any, tuple[str, ...]]:
            """Resolve ``obj`` and rename/transpose it into dataset-canonical ``ref_dims`` order."""
            arr_c, da_c = _resolve_da_or_array(
                obj, dataset=ds, expected_dims=ref_dims, vdim=vdim, allow_dask=True
            )
            if da_c is None:
                return arr_c, ref_dims[-arr_c.ndim :] if arr_c.ndim > 0 else ()
            entry = _canon_vertical_dim_entry(
                (arr_c, tuple(str(d) for d in da_c.dims)), ref_dims, vdim
            )
            assert entry is not None
            return entry

        if dens_da_shared is not None:
            d_arr, d_dims = _canon_to_ref(dens_da_shared)
            d_pair: tuple[Any, tuple[str, ...]] | None = (d_arr, d_dims)
            t_pair_z: tuple[Any, tuple[str, ...]] | None = None
            s_pair_z: tuple[Any, tuple[str, ...]] | None = None
        else:
            assert ts_in_pair is not None
            zt_arr, d_dims = _canon_to_ref(ts_in_pair[0])
            zs_arr, zs_dims = _canon_to_ref(ts_in_pair[1])
            d_pair = None
            t_pair_z = (zt_arr, d_dims)
            s_pair_z = (zs_arr, zs_dims)
        d_ax = d_dims.index(vdim)
        z_src_in_arr, z_src_in_da = (
            _resolve_da_or_array(
                src_z_input,
                dataset=ds,
                expected_dims=d_dims,
                vdim=vdim,
                allow_dask=True,
            )
            if (src_z_input is not None and d_dims != ref_dims)
            else (src_z_arr, src_z_da)
        )
        z_dst_z_arr, z_dst_z_da = (
            _resolve_da_or_array(
                target_depth,
                dataset=ds,
                expected_dims=d_dims,
                vdim=vdim,
                allow_dask=True,
            )
            if (target_depth is not None and d_dims != ref_dims)
            else (dst_z_arr, dst_z_da)
        )
        z_in_dims = (
            tuple(str(d) for d in z_src_in_da.dims)
            if z_src_in_da is not None
            else ((vdim,) if z_src_in_arr.ndim == 1 else d_dims)
        )
        z_on_iso = _interpolate_chunked(
            z_src_in_arr,
            z_in_dims,
            vdim=vdim,
            axis=d_ax,
            target_kind="isopycnal",
            method_kind=method_kind,
            levels_arr=levels_arr,
            src_z=None,
            dst_z=_make_aux_pair(z_dst_z_arr, z_dst_z_da, d_dims, vdim),
            src_e=None,
            dst_e=None,
            src_th=None,
            dst_th=None,
            dens=d_pair,
            temp=t_pair_z,
            sal=s_pair_z,
            bathy=None,
            ssh=None,
            cs_arr=None,
            hc=hc,
            vtransform=vtransform,
            positive_down=pos_down,
            inversion_mode=inversion_mode,
            extrapolate=extrapolate,
            p_ref_val=p_ref_val,
            eos=eos,
            density_anomaly=density_anomaly,
            auto_stream=auto_stream,
            chunk_size=chunk_size,
            num_threads=num_threads,
        )
        nout_final = z_on_iso.shape[d_ax]
        z_dims = tuple(new_vdim if d == vdim else d for d in d_dims)
        z_attrs = (
            {
                "standard_name": "depth",
                "long_name": "Depth of isopycnal surface",
                "units": "m",
                "positive": "down" if eff_pos_down_attr else "up",
            }
            if keep_attrs
            else {}
        )
        if keep_attrs and "grid_mapping" in ref_da.attrs:
            z_attrs["grid_mapping"] = ref_da.attrs["grid_mapping"]
        out_vars["depth"] = (z_dims, z_on_iso, z_attrs)

    # Preserve any referenced CF-1.8 0-D grid_mapping data_vars in the Dataset.
    if keep_attrs:
        gm_names: set[str] = set()
        for v in out_vars.values():
            v_attrs = v[2] if isinstance(v, tuple) else getattr(v, "attrs", {})
            gm = v_attrs.get("grid_mapping")
            if isinstance(gm, str):
                gm_names.add(gm)
        for gm in gm_names:
            if gm in ds.data_vars and gm not in out_vars and ds[gm].ndim == 0:
                out_vars[gm] = ds[gm].copy(deep=False)

    assert nout_final is not None
    target_coord_vals = _resolve_target_coord_vals(
        levels_arr, dst_z_arr, dst_e_arr, nout_final
    )

    t_attrs = _target_coord_attrs(
        target_kind, positive_down=eff_pos_down_attr, p_ref=p_ref_val, eos=eos
    )
    ds_coords = _build_ocean_coords(
        ds,
        vdim,
        new_vdim,
        target_coord_vals,
        t_attrs,
        nout_final,
        is_dataarray_template=False,
    )
    ds_attrs = dict(ds.attrs) if keep_attrs else {}
    ds_attrs = append_history(ds_attrs, _history_entry(out_vars.keys()))
    return cast(_OceanFieldT, xr.Dataset(out_vars, coords=ds_coords, attrs=ds_attrs))


from .ocean_cgrid import (  # noqa: E402
    ArakawaCGrid,
    agrid_to_cgrid,
    cgrid_divergence,
    cgrid_to_agrid,
    cgrid_vorticity,
    regrid_staggered_vector,
)
