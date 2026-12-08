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

from collections.abc import Iterable, Sequence
from typing import TYPE_CHECKING, Any, overload

import numpy as np

if TYPE_CHECKING:
    import xarray as xr

from ._resource_budget import scoped_threads
from ._xarray_compat import (
    import_xarray,
    is_dask_array,
    is_dask_xarray,
    is_dataarray,
    is_dataset,
)
from .metadata import append_history
from .native import add_native_runtime_dir

_NATIVE_MOD: Any = None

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
    global _NATIVE_MOD
    if _NATIVE_MOD is None:
        add_native_runtime_dir()
        from . import _fullpos_rs

        _NATIVE_MOD = _fullpos_rs
    return _NATIVE_MOD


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
    allow_dask: bool = False,
) -> tuple[Any, Any | None]:
    """Extract a NumPy (or Dask) array (aligning xarray dims when available) and optional DataArray."""
    obj = raw
    if isinstance(raw, str):
        if dataset is None:
            raise ValueError(f"string field reference {raw!r} requires an xarray.Dataset input")
        if raw in dataset.data_vars:
            obj = dataset[raw]
        elif raw in dataset.coords:
            obj = dataset.coords[raw]
        else:
            raise ValueError(f"variable or coordinate {raw!r} not found in Dataset")
    if is_dataarray(obj):
        if expected_dims is not None and obj.ndim > 1:
            present = tuple(d for d in expected_dims if d in obj.dims)
            if len(present) == obj.ndim and tuple(obj.dims) != present:
                obj = obj.transpose(*present)
        if allow_dask and is_dask_array(obj.data):
            return obj.data, obj
        return np.asarray(obj.values), obj
    if allow_dask and is_dask_array(obj):
        return obj, None
    return np.asarray(obj), None


def _align_dask_aux_to_base(
    darr: Any,
    arr_dims: tuple[str, ...],
    base_dims: tuple[str, ...],
    base_chunks: tuple[tuple[int, ...], ...],
    vdim: str | None,
) -> tuple[Any, tuple[int, ...]]:
    """Expand/rechunk a Dask auxiliary array to match ``base_dims`` for ``map_blocks``."""
    axis_map = {d: i for i, d in enumerate(arr_dims)}
    perm = [axis_map[d] for d in base_dims if d in axis_map]
    if perm != list(range(len(perm))):
        darr = darr.transpose(*perm)
    idx_tuples: list[Any] = []
    squeeze_axes: list[int] = []
    target_chunks: dict[int, Any] = {}
    for bi, d in enumerate(base_dims):
        if d in axis_map:
            idx_tuples.append(slice(None))
            if d == vdim:
                target_chunks[bi] = -1
            else:
                target_chunks[bi] = base_chunks[bi]
        else:
            idx_tuples.append(None)
            squeeze_axes.append(bi)
    expanded = darr[tuple(idx_tuples)]
    if target_chunks:
        expanded = expanded.rechunk(target_chunks)
    return expanded, tuple(squeeze_axes)


def _slice_numpy_aux_for_block(
    arr: np.ndarray,
    arr_dims: tuple[str, ...],
    base_dims: tuple[str, ...],
    loc: tuple[tuple[int, int], ...],
    vdim: str | None,
) -> np.ndarray:
    """Slice a NumPy auxiliary array along a Dask block's non-vertical ``array-location``."""
    base_map = {d: i for i, d in enumerate(base_dims)}
    sl: list[slice] = []
    for d in arr_dims:
        if d == vdim:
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
    dz = np.where(np.isfinite(arr), np.maximum(arr, 0.0), 0.0)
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

    csum: np.ndarray[Any, Any] = np.cumsum(dz, axis=ax, dtype=np.float64)
    base_f64: np.ndarray[Any, Any] = np.asarray(base, dtype=np.float64)
    if positive_down:
        edges[tuple(sl_rest)] = (base_f64 + csum).astype(dtype, copy=False)
    else:
        edges[tuple(sl_rest)] = (base_f64 - csum).astype(dtype, copy=False)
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
    arr_f64 = np.asarray(arr, dtype=np.float64)
    out_shape = list(arr.shape)
    out_shape[ax] = nlev + 1
    edges = np.empty(out_shape, dtype=np.float64)

    def _sl(idx: int | slice) -> tuple[slice | int, ...]:
        s: list[slice | int] = [slice(None)] * arr.ndim
        s[ax] = idx
        return tuple(s)

    mids = 0.5 * (arr_f64[_sl(slice(0, -1))] + arr_f64[_sl(slice(1, None))])
    edges[_sl(slice(1, -1))] = mids

    top_ext = arr_f64[_sl(0)] - 0.5 * (arr_f64[_sl(1)] - arr_f64[_sl(0)])
    bot_ext = arr_f64[_sl(-1)] + 0.5 * (arr_f64[_sl(-1)] - arr_f64[_sl(-2)])

    # Infer positive-downward if not specified.
    if positive_down is None:
        finite = arr_f64[np.isfinite(arr_f64)]
        if finite.size == 0:
            pos_down = True
        else:
            pos_down = not (float(finite.min()) < -1.0 and abs(float(finite.max())) < abs(float(finite.min())))
    else:
        pos_down = positive_down

    # Clamp sea-surface interface to z = 0 when first level lies just below the surface.
    first = arr_f64[_sl(0)]
    second = arr_f64[_sl(1)]
    if pos_down:
        top_ext = np.where((first >= 0.0) & (second > first) & (top_ext < 0.0), 0.0, top_ext)
        bot_ext = np.where((arr_f64[_sl(-1)] >= 0.0) & (arr_f64[_sl(-2)] > arr_f64[_sl(-1)]) & (bot_ext < 0.0), 0.0, bot_ext)
    else:
        top_ext = np.where((first <= 0.0) & (second < first) & (top_ext > 0.0), 0.0, top_ext)
        bot_ext = np.where((arr_f64[_sl(-1)] <= 0.0) & (arr_f64[_sl(-2)] < arr_f64[_sl(-1)]) & (bot_ext > 0.0), 0.0, bot_ext)

    edges[_sl(0)] = top_ext
    edges[_sl(-1)] = bot_ext
    return edges.astype(dtype, copy=False)


def _build_ocean_coords(
    template: Any,
    out_dims: tuple[str, ...],
    old_vdim: str,
    new_vdim: str,
    target_coord_values: np.ndarray | None,
    target_coord_attrs: dict[str, Any],
    nout: int,
) -> dict[str, Any]:
    """Preserve non-vertical 1D, 2D curvilinear (ORCA), and 0-D CF-1.8 CRS coordinates."""
    coords: dict[str, Any] = {}
    dim_map = {d: (new_vdim if d == old_vdim else d) for d in template.dims}

    if target_coord_values is not None and target_coord_values.ndim == 1:
        coords[new_vdim] = (new_vdim, target_coord_values, dict(target_coord_attrs))
    else:
        coords[new_vdim] = (new_vdim, np.arange(nout, dtype=np.int64), dict(target_coord_attrs))

    for name, coord in template.coords.items():
        if name == old_vdim or name == new_vdim:
            continue
        if old_vdim in coord.dims:
            continue
        if all(d in dim_map for d in coord.dims):
            mapped_dims = tuple(dim_map[d] for d in coord.dims)
            coords[name] = (mapped_dims, coord.values, dict(coord.attrs))
    return coords


def _collect_dataset_coords(
    ds: Any,
    old_vdim: str,
    new_vdim: str,
    target_coord_values: np.ndarray | None,
    target_coord_attrs: dict[str, Any],
    nout: int,
) -> dict[str, Any]:
    """Preserve Dataset-level coordinates (including 2D curvilinear & 0-D CRS) cleanly."""
    coords: dict[str, Any] = {}
    if target_coord_values is not None and target_coord_values.ndim == 1:
        coords[new_vdim] = (new_vdim, target_coord_values, dict(target_coord_attrs))
    else:
        coords[new_vdim] = (new_vdim, np.arange(nout, dtype=np.int64), dict(target_coord_attrs))

    for name, coord in ds.coords.items():
        if name == old_vdim or name == new_vdim:
            continue
        if old_vdim in coord.dims:
            continue
        coords[name] = (tuple(coord.dims), coord.values, dict(coord.attrs))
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
    template = temperature if is_dataarray(temperature) else (salinity if is_dataarray(salinity) else None)

    has_dask_input = (
        is_dask_xarray(temperature)
        or is_dask_xarray(salinity)
        or is_dask_array(temperature)
        or is_dask_array(salinity)
        or (pressure is not None and (is_dask_xarray(pressure) or is_dask_array(pressure)))
    )

    if (
        is_dataarray(salinity)
        and template is not None
        and salinity is not template
        and salinity.ndim == template.ndim
        and set(salinity.dims) == set(template.dims)
        and salinity.dims != template.dims
    ):
        salinity = salinity.transpose(*template.dims)

    p_ref_val = float(p_ref)
    p_is_scalar = pressure is None or np.ndim(pressure) == 0
    if not p_is_scalar:
        p_raw = pressure
        if (
            is_dataarray(p_raw)
            and template is not None
            and set(p_raw.dims).issubset(set(template.dims))
            and p_raw.dims != template.dims
        ):
            xr = import_xarray()
            _, p_raw = xr.broadcast(template, p_raw)
    else:
        p_raw = None
        if pressure is not None:
            p_ref_val = float(np.asarray(pressure).item())

    if has_dask_input:
        import dask.array as dask_da

        t_raw = temperature.data if is_dataarray(temperature) else temperature
        s_raw = salinity.data if is_dataarray(salinity) else salinity
        to_bcast = [
            t_raw if is_dask_array(t_raw) else dask_da.from_array(np.asarray(t_raw)),
            s_raw if is_dask_array(s_raw) else dask_da.from_array(np.asarray(s_raw)),
        ]
        if p_raw is not None:
            p_data = p_raw.data if is_dataarray(p_raw) else p_raw
            to_bcast.append(p_data if is_dask_array(p_data) else dask_da.from_array(np.asarray(p_data)))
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

        def _density_block(tb: np.ndarray, sb: np.ndarray, *pb: np.ndarray) -> np.ndarray:
            with scoped_threads(num_threads):
                return _get_native().ocean_potential_density(
                    np.asarray(tb),
                    np.asarray(sb),
                    None if not pb else np.asarray(pb[0]),
                    p_ref_val,
                    eos,
                    bool(anomaly),
                )

        if p_dask is not None:
            out = dask_da.map_blocks(_density_block, t_dask, s_dask, p_dask, dtype=out_dtype)
        else:
            out = dask_da.map_blocks(_density_block, t_dask, s_dask, dtype=out_dtype)
    else:
        t_arr = np.asarray(temperature.values if is_dataarray(temperature) else temperature)
        s_arr = np.asarray(salinity.values if is_dataarray(salinity) else salinity)
        if t_arr.shape != s_arr.shape:
            t_arr, s_arr = np.broadcast_arrays(t_arr, s_arr)

        p_arg = None
        if p_raw is not None:
            p_np = np.asarray(p_raw.values if is_dataarray(p_raw) else p_raw)
            if p_np.shape != t_arr.shape:
                p_np = np.broadcast_to(p_np, t_arr.shape)
            p_arg = p_np

        native = _get_native()
        with scoped_threads(num_threads):
            out = native.ocean_potential_density(
                t_arr,
                s_arr,
                p_arg,
                p_ref_val,
                eos,
                bool(anomaly),
            )

    if not is_xr:
        return out

    assert template is not None
    xr = import_xarray()
    attrs = dict(template.attrs) if keep_attrs else {}
    # Remove stale temperature/salinity-specific attrs before setting density metadata.
    for stale in ("standard_name", "long_name", "units"):
        attrs.pop(stale, None)

    if anomaly:
        if p_arg is None and p_ref_val == 0.0:
            name = "sigma0"
            attrs["standard_name"] = "sea_water_sigma_theta"
            attrs["long_name"] = "Potential density anomaly referenced to 0 dbar"
        elif p_arg is None and p_ref_val == 2000.0:
            name = "sigma2"
            attrs["standard_name"] = "sea_water_sigma_theta"
            attrs["long_name"] = "Potential density anomaly referenced to 2000 dbar"
        elif p_arg is None and p_ref_val == 4000.0:
            name = "sigma4"
            attrs["standard_name"] = "sea_water_sigma_theta"
            attrs["long_name"] = "Potential density anomaly referenced to 4000 dbar"
        else:
            name = "sigma"
            attrs["standard_name"] = "sea_water_sigma_theta" if p_arg is None else "sea_water_sigma_t"
            attrs["long_name"] = "Seawater density anomaly"
    else:
        name = "rho"
        attrs["standard_name"] = "sea_water_potential_density" if p_arg is None else "sea_water_density"
        attrs["long_name"] = "Seawater potential density" if p_arg is None else "Seawater density"

    attrs["units"] = "kg m-3"
    attrs["equation_of_state"] = str(eos).lower()
    if p_arg is None:
        attrs["reference_pressure_dbar"] = p_ref_val
    attrs = append_history(
        attrs,
        f"fullpos ocean_potential_density eos={str(eos).lower()} p_ref={p_ref_val:g} anomaly={bool(anomaly)}",
    )

    coords: dict[Any, Any] = {
        k: (tuple(c.dims), c.values, dict(c.attrs))
        for k, c in template.coords.items()
    }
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

    has_dask = (
        is_dask_xarray(bathymetry)
        or is_dask_array(bathymetry)
        or (ssh is not None and (is_dask_xarray(ssh) or is_dask_array(ssh)))
    )

    if has_dask:
        import dask.array as dask_da

        b_raw = bathymetry.data if is_dataarray(bathymetry) else bathymetry
        b_dask = b_raw if is_dask_array(b_raw) else dask_da.from_array(np.asarray(b_raw))
        if ssh is not None:
            z_raw = ssh.data if is_dataarray(ssh) else ssh
            z_dask_in = z_raw if is_dask_array(z_raw) else dask_da.from_array(np.asarray(z_raw))
            b_dask, z_dask = dask_da.broadcast_arrays(b_dask, z_dask_in)
        else:
            z_dask = None

        out_ndim = b_dask.ndim + 1
        ax = axis % out_ndim
        out_chunks = tuple(b_dask.chunks[:ax]) + ((int(s_np.size),),) + tuple(b_dask.chunks[ax:])
        out_dtype = (
            np.float32
            if (
                np.dtype(b_dask.dtype) == np.float32
                and (z_dask is None or np.dtype(z_dask.dtype) == np.float32)
            )
            else np.float64
        )

        def _sigma_block(bb: np.ndarray, *zb: np.ndarray) -> np.ndarray:
            with scoped_threads(num_threads):
                return _get_native().ocean_sigma_to_depth(
                    s_np,
                    np.asarray(bb),
                    None if not zb else np.asarray(zb[0]),
                    cs_np,
                    float(hc),
                    int(vtransform),
                    bool(pos_down),
                    int(axis),
                )

        if z_dask is not None:
            out = dask_da.map_blocks(
                _sigma_block, b_dask, z_dask, new_axis=ax, chunks=out_chunks, dtype=out_dtype
            )
        else:
            out = dask_da.map_blocks(
                _sigma_block, b_dask, new_axis=ax, chunks=out_chunks, dtype=out_dtype
            )
    else:
        b_np = np.asarray(bathymetry.values if is_dataarray(bathymetry) else bathymetry)
        z_np = None if ssh is None else np.asarray(ssh.values if is_dataarray(ssh) else ssh)

        native = _get_native()
        with scoped_threads(num_threads):
            out = native.ocean_sigma_to_depth(
                s_np,
                b_np,
                z_np,
                cs_np,
                float(hc),
                int(vtransform),
                bool(pos_down),
                int(axis),
            )

    if not is_xr:
        return out

    xr = import_xarray()
    template = ssh if (is_dataarray(ssh) and (not is_dataarray(bathymetry) or ssh.ndim >= bathymetry.ndim)) else bathymetry
    vdim = s_levels.dims[0] if (is_dataarray(s_levels) and s_levels.ndim == 1) else "sigma"
    out_ndim = template.ndim + 1
    ax = axis % out_ndim
    out_dims = tuple(template.dims[:ax]) + (vdim,) + tuple(template.dims[ax:])
    coords: dict[Any, Any] = {
        k: (tuple(c.dims), c.values, dict(c.attrs))
        for k, c in template.coords.items()
    }
    coords[vdim] = (vdim, s_np, {"standard_name": "ocean_s_coordinate", "axis": "Z"})
    if keep_attrs:
        attrs = {
            "standard_name": "depth",
            "long_name": "Physical depth of terrain-following sigma/s levels",
            "units": "m",
            "positive": "down" if pos_down else "up",
        }
    else:
        attrs = {}
    attrs = append_history(attrs, f"fullpos ocean_sigma_to_depth vtransform={int(vtransform)}")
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


def _interpolate_numpy_core(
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
            raise ValueError("target='isopycnal' requires target sigma levels via levels=...")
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
        if bathy_arr is not None and (levels_arr is not None or dst_edges_arr is not None):
            s_arg = dst_edges_arr if (method_kind == "conservative" and dst_edges_arr is not None) else levels_arr
            if s_arg is None:
                raise ValueError("target='sigma' requires levels=... (or target_edges=... for conservative)")
            if method_kind == "conservative":
                if src_edges_arr is not None:
                    se = src_edges_arr
                elif src_thick_arr is not None:
                    se = _edges_from_thickness(
                        src_thick_arr,
                        axis=0 if src_thick_arr.ndim == 1 else axis,
                        surface_offset=0.0 if ssh_arr is None else (-ssh_arr if (positive_down is None or positive_down) else ssh_arr),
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
                    s_edges = _edges_from_centers(s_arg, axis=0, positive_down=(float(np.max(s_arg)) > 0.0))
                    # Clamp sigma endpoints cleanly to [-1, 0] or [0, 1]
                    if float(np.max(s_arg)) > 0.0:
                        s_edges = np.clip(s_edges, 0.0, 1.0)
                    else:
                        s_edges = np.clip(s_edges, -1.0, 0.0)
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
        raise ValueError(f"target={target_kind!r} requires levels=... or target_depth=...")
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
    def _dim_len(arr: Any, ax: int) -> int:
        return int(arr.shape[0] if arr.ndim == 1 else arr.shape[ax])

    if target_kind == "isopycnal":
        if method_kind == "conservative":
            raise ValueError(
                "method='conservative' is supported for target='depth' and target='sigma'; "
                "use method='linear' or 'pchip' for target='isopycnal'"
            )
        if dens is None:
            raise ValueError(
                "target='isopycnal' requires density=... or (temperature=..., salinity=...)"
            )
        target_sig = dst_z if dst_z is not None else levels_arr
        if target_sig is None:
            raise ValueError("target='isopycnal' requires target sigma levels via levels=...")
        return _dim_len(target_sig, axis)

    if target_kind == "sigma":
        if bathy is not None and (levels_arr is not None or dst_e is not None):
            s_arg = dst_e if (method_kind == "conservative" and dst_e is not None) else levels_arr
            if s_arg is None:
                raise ValueError("target='sigma' requires levels=... (or target_edges=... for conservative)")
            if method_kind == "conservative":
                if src_e is None and src_th is None and src_z is None:
                    raise ValueError(
                        "method='conservative' requires source_edges=..., source_thickness=..., or source_depth=..."
                    )
                if dst_e is not None and not (dst_e.ndim == 1 and dst_e.size >= 2):
                    return _dim_len(dst_e, axis) - 1
                if dst_e is not None:
                    return int(dst_e.size) - 1
                return int(levels_arr.size) if levels_arr is not None else _dim_len(s_arg, axis)
            if src_z is None:
                raise ValueError("target='sigma' requires source_depth=...")
            return _dim_len(s_arg, axis)
        if dst_z is None and dst_e is None and dst_th is None:
            raise ValueError(
                "target='sigma' requires either (levels=..., bathymetry=...) or precomputed target_depth=..."
            )

    if method_kind == "conservative":
        if src_e is None and src_th is None and src_z is None:
            raise ValueError(
                "method='conservative' requires source_edges=..., source_thickness=..., or source_depth=..."
            )
        if dst_e is not None:
            return _dim_len(dst_e, axis) - 1
        if dst_th is not None:
            return _dim_len(dst_th, axis)
        centers = dst_z if dst_z is not None else levels_arr
        if centers is None:
            raise ValueError(
                "method='conservative' requires target_edges=..., target_thickness=..., target_depth=..., or levels=..."
            )
        return _dim_len(centers, axis)

    if src_z is None:
        raise ValueError(f"target={target_kind!r} requires source_depth=...")
    dst_arg = dst_z if dst_z is not None else levels_arr
    if dst_arg is None:
        raise ValueError(f"target={target_kind!r} requires levels=... or target_depth=...")
    return _dim_len(dst_arg, axis)


def _interpolate_dask_or_numpy(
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
    bathy: tuple[Any, tuple[str, ...]] | None,
    ssh: tuple[Any, tuple[str, ...]] | None,
    cs_arr: np.ndarray | None,
    hc: float,
    vtransform: int,
    positive_down: bool | None,
    inversion_mode: str,
    extrapolate: str,
    num_threads: int | None,
) -> Any:
    """Dispatch vertical interpolation eagerly on NumPy or lazily via ``dask.array.map_blocks``."""
    aux_entries: dict[str, tuple[Any, tuple[str, ...]] | None] = {
        "src_z": src_z,
        "dst_z": dst_z,
        "src_e": src_e,
        "dst_e": dst_e,
        "src_th": src_th,
        "dst_th": dst_th,
        "dens": dens,
        "bathy": bathy,
        "ssh": ssh,
    }
    has_dask = is_dask_array(v_data) or any(
        item is not None and is_dask_array(item[0]) for item in aux_entries.values()
    )
    if not has_dask:
        with scoped_threads(num_threads):
            return _interpolate_numpy_core(
                np.asarray(v_data),
                target_kind=target_kind,
                method_kind=method_kind,
                axis=axis,
                levels_arr=levels_arr,
                src_z_arr=None if src_z is None else np.asarray(src_z[0]),
                dst_z_arr=None if dst_z is None else np.asarray(dst_z[0]),
                src_edges_arr=None if src_e is None else np.asarray(src_e[0]),
                dst_edges_arr=None if dst_e is None else np.asarray(dst_e[0]),
                src_thick_arr=None if src_th is None else np.asarray(src_th[0]),
                dst_thick_arr=None if dst_th is None else np.asarray(dst_th[0]),
                density_arr=None if dens is None else np.asarray(dens[0]),
                bathy_arr=None if bathy is None else np.asarray(bathy[0]),
                ssh_arr=None if ssh is None else np.asarray(ssh[0]),
                cs_arr=cs_arr,
                hc=hc,
                vtransform=vtransform,
                positive_down=positive_down,
                inversion_mode=inversion_mode,
                extrapolate=extrapolate,
            )

    import dask.array as dask_da

    v_is_1d = (
        target_kind == "isopycnal"
        and dens is not None
        and v_data.ndim == 1
        and dens[0].ndim > 1
    )
    if v_is_1d:
        assert dens is not None
        base_raw, base_dims = dens
        v_1d_np: np.ndarray | None = np.asarray(v_data.compute() if is_dask_array(v_data) else v_data)
    else:
        base_raw, base_dims = v_data, v_dims
        v_1d_np = None

    base_dask = base_raw if is_dask_array(base_raw) else dask_da.from_array(np.asarray(base_raw))
    base_dask = base_dask.rechunk({axis: -1})
    nout = _infer_interp_nout(
        target_kind=target_kind,
        method_kind=method_kind,
        axis=axis,
        levels_arr=levels_arr,
        src_z=None if src_z is None else src_z[0],
        dst_z=None if dst_z is None else dst_z[0],
        src_e=None if src_e is None else src_e[0],
        dst_e=None if dst_e is None else dst_e[0],
        src_th=None if src_th is None else src_th[0],
        dst_th=None if dst_th is None else dst_th[0],
        dens=None if dens is None else dens[0],
        bathy=None if bathy is None else bathy[0],
    )
    out_chunks = tuple((nout,) if i == axis else c for i, c in enumerate(base_dask.chunks))
    out_dtype = np.float32 if np.dtype(v_data.dtype) == np.float32 else np.float64

    dask_names: list[str] = []
    dask_arrays: list[Any] = []
    dask_squeeze: list[tuple[int, ...]] = []
    np_fixed: dict[str, np.ndarray] = {}
    np_sliced: dict[str, tuple[np.ndarray, tuple[str, ...]]] = {}

    for key, entry in aux_entries.items():
        if entry is None:
            continue
        if v_is_1d and key == "dens":
            continue
        arr, dims = entry
        has_non_vert = any(d != vdim for d in dims)
        if not has_non_vert:
            np_fixed[key] = np.asarray(arr.compute() if is_dask_array(arr) else arr)
        elif is_dask_array(arr):
            aligned, sq_axes = _align_dask_aux_to_base(arr, dims, base_dims, base_dask.chunks, vdim)
            dask_names.append(key)
            dask_arrays.append(aligned)
            dask_squeeze.append(sq_axes)
        else:
            np_sliced[key] = (np.asarray(arr), dims)

    def _block_interp(base_blk: np.ndarray, *extra_blks: np.ndarray, block_info: Any = None) -> np.ndarray:
        loc: tuple[tuple[int, int], ...] = block_info[0]["array-location"]
        resolved: dict[str, np.ndarray | None] = {k: None for k in aux_entries}
        resolved.update(np_fixed)
        for k, (arr_np, arr_dims) in np_sliced.items():
            resolved[k] = _slice_numpy_aux_for_block(arr_np, arr_dims, base_dims, loc, vdim)
        for k, blk, sq_axes in zip(dask_names, extra_blks, dask_squeeze):
            b_np = np.asarray(blk)
            if sq_axes:
                b_np = np.squeeze(b_np, axis=sq_axes)
            resolved[k] = b_np

        if v_is_1d:
            assert v_1d_np is not None
            vals_blk = v_1d_np
            resolved["dens"] = np.asarray(base_blk)
        else:
            vals_blk = np.asarray(base_blk)

        with scoped_threads(num_threads):
            return _interpolate_numpy_core(
                vals_blk,
                target_kind=target_kind,
                method_kind=method_kind,
                axis=axis,
                levels_arr=levels_arr,
                src_z_arr=resolved["src_z"],
                dst_z_arr=resolved["dst_z"],
                src_edges_arr=resolved["src_e"],
                dst_edges_arr=resolved["dst_e"],
                src_thick_arr=resolved["src_th"],
                dst_thick_arr=resolved["dst_th"],
                density_arr=resolved["dens"],
                bathy_arr=resolved["bathy"],
                ssh_arr=resolved["ssh"],
                cs_arr=cs_arr,
                hc=hc,
                vtransform=vtransform,
                positive_down=positive_down,
                inversion_mode=inversion_mode,
                extrapolate=extrapolate,
            )

    return dask_da.map_blocks(
        _block_interp,
        base_dask,
        *dask_arrays,
        chunks=out_chunks,
        dtype=out_dtype,
        meta=np.empty((), dtype=out_dtype),
    )


@overload
def ocean_vertical_interpolate(
    values: xr.DataArray,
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
    num_threads: int | None = None,
) -> xr.DataArray: ...


@overload
def ocean_vertical_interpolate(
    values: xr.Dataset,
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
    num_threads: int | None = None,
) -> xr.Dataset: ...


@overload
def ocean_vertical_interpolate(
    values: np.ndarray[Any, Any],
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
    num_threads: int | None = None,
) -> np.ndarray[Any, Any]: ...


def ocean_vertical_interpolate(
    values: Any,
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
    num_threads: int | None = None,
) -> Any:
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
        ``target="sigma"`` coordinate construction.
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
        v_data = values if is_dask_array(values) else np.asarray(values)
        if v_data.ndim == 0:
            raise ValueError("values must be at least 1D")

        levels_arr = None if levels is None else np.asarray(levels)
        src_z_data = None if source_depth is None else (source_depth if is_dask_array(source_depth) else np.asarray(source_depth))
        dst_z_data = None if target_depth is None else (target_depth if is_dask_array(target_depth) else np.asarray(target_depth))
        src_e_data = None if source_edges is None else (source_edges if is_dask_array(source_edges) else np.asarray(source_edges))
        dst_e_data = None if target_edges is None else (target_edges if is_dask_array(target_edges) else np.asarray(target_edges))
        src_th_data = None if source_thickness is None else (source_thickness if is_dask_array(source_thickness) else np.asarray(source_thickness))
        dst_th_data = None if target_thickness is None else (target_thickness if is_dask_array(target_thickness) else np.asarray(target_thickness))
        bathy_data = None if bathymetry is None else (bathymetry if is_dask_array(bathymetry) else np.asarray(bathymetry))
        ssh_data = None if ssh is None else (ssh if is_dask_array(ssh) else np.asarray(ssh))
        cs_arr = None if cs is None else np.asarray(cs)

        dens_data: Any | None = None
        if target_kind == "isopycnal":
            if density is not None:
                dens_data = density if is_dask_array(density) else np.asarray(density)
            elif temperature is not None and salinity is not None:
                dens_data = ocean_potential_density(
                    temperature,
                    salinity,
                    p_ref=p_ref_val,
                    eos=eos,
                    anomaly=density_anomaly,
                    num_threads=num_threads,
                )
            else:
                raise ValueError(
                    "target='isopycnal' requires density=... or (temperature=..., salinity=...)"
                )

        # Resolve axis against whichever of values / density has higher rank (for 1D depth -> isopycnal)
        base_ndim = (
            max(v_data.ndim, dens_data.ndim)
            if (target_kind == "isopycnal" and dens_data is not None)
            else v_data.ndim
        )
        ax = axis % base_ndim
        full_dims = tuple(f"_dim_{i}" for i in range(base_ndim))
        vdim_raw = full_dims[ax]

        def _raw_pair(arr: Any | None, *, is_horiz: bool = False) -> tuple[Any, tuple[str, ...]] | None:
            if arr is None:
                return None
            if arr.ndim == 1 and arr.shape[0] != base_ndim and not is_horiz:
                return (arr, (vdim_raw,))
            if arr.ndim == 1 and is_horiz:
                return (arr, (full_dims[-1],))
            return (arr, full_dims[base_ndim - arr.ndim :])

        return _interpolate_dask_or_numpy(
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
            bathy=_raw_pair(bathy_data, is_horiz=True),
            ssh=_raw_pair(ssh_data, is_horiz=True),
            cs_arr=cs_arr,
            hc=hc,
            vtransform=vtransform,
            positive_down=pos_down,
            inversion_mode=inversion_mode,
            extrapolate=extrapolate,
            num_threads=num_threads,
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

        src_z_arr, src_z_da = (
            _resolve_da_or_array(src_z_input, expected_dims=v_dims, allow_dask=True)
            if src_z_input is not None
            else (None, None)
        )
        if pos_down is None:
            pos_down = _infer_positive_from_da(src_z_da)

        levels_arr = None if levels is None else np.asarray(levels.values if is_dataarray(levels) else levels)
        dst_z_arr, dst_z_da = (
            _resolve_da_or_array(target_depth, expected_dims=v_dims, allow_dask=True)
            if target_depth is not None
            else (None, None)
        )
        src_e_arr, src_e_da = (
            _resolve_da_or_array(source_edges, expected_dims=v_dims, allow_dask=True)
            if source_edges is not None
            else (None, None)
        )
        dst_e_arr, dst_e_da = (
            _resolve_da_or_array(target_edges, expected_dims=v_dims, allow_dask=True)
            if target_edges is not None
            else (None, None)
        )
        src_th_arr, src_th_da = (
            _resolve_da_or_array(source_thickness, expected_dims=v_dims, allow_dask=True)
            if source_thickness is not None
            else (None, None)
        )
        dst_th_arr, dst_th_da = (
            _resolve_da_or_array(target_thickness, expected_dims=v_dims, allow_dask=True)
            if target_thickness is not None
            else (None, None)
        )
        horiz_dims = tuple(d for d in v_dims if d != vdim)
        bathy_arr, bathy_da = (
            _resolve_da_or_array(bathymetry, expected_dims=horiz_dims, allow_dask=True)
            if bathymetry is not None
            else (None, None)
        )
        ssh_arr, ssh_da = (
            _resolve_da_or_array(ssh, expected_dims=horiz_dims, allow_dask=True)
            if ssh is not None
            else (None, None)
        )
        cs_arr = None if cs is None else np.asarray(cs.values if is_dataarray(cs) else cs)

        dens_arr: Any = None
        dens_da: Any | None = None
        if target_kind == "isopycnal":
            if density is not None:
                dens_arr, dens_da = _resolve_da_or_array(density, expected_dims=v_dims, allow_dask=True)
            elif temperature is not None and salinity is not None:
                dens_da = ocean_potential_density(
                    temperature,
                    salinity,
                    p_ref=p_ref_val,
                    eos=eos,
                    anomaly=density_anomaly,
                    num_threads=num_threads,
                )
                dens_arr, dens_da = _resolve_da_or_array(dens_da, expected_dims=v_dims, allow_dask=True)
            else:
                raise ValueError(
                    "target='isopycnal' requires density=... or (temperature=..., salinity=...)"
                )

        # Support remapping a 1D depth DataArray against a multi-D density DataArray!
        template = values
        out_dims_base = v_dims
        if target_kind == "isopycnal" and dens_da is not None and dens_da.ndim > values.ndim:
            template = dens_da
            out_dims_base = tuple(str(d) for d in dens_da.dims)
            ax = out_dims_base.index(vdim)

        def _da_pair(arr: Any | None, da_opt: Any | None, fallback_dims: tuple[str, ...]) -> tuple[Any, tuple[str, ...]] | None:
            if arr is None:
                return None
            if da_opt is not None:
                return (arr, tuple(str(d) for d in da_opt.dims))
            if arr.ndim == 1 and vdim in fallback_dims and arr.shape[0] != len(fallback_dims):
                return (arr, (vdim,))
            return (arr, fallback_dims[-arr.ndim :] if arr.ndim > 0 else ())

        raw_out = _interpolate_dask_or_numpy(
            values.data,
            v_dims,
            vdim=vdim,
            axis=ax,
            target_kind=target_kind,
            method_kind=method_kind,
            levels_arr=levels_arr,
            src_z=_da_pair(src_z_arr, src_z_da, out_dims_base),
            dst_z=_da_pair(dst_z_arr, dst_z_da, out_dims_base),
            src_e=_da_pair(src_e_arr, src_e_da, out_dims_base),
            dst_e=_da_pair(dst_e_arr, dst_e_da, out_dims_base),
            src_th=_da_pair(src_th_arr, src_th_da, out_dims_base),
            dst_th=_da_pair(dst_th_arr, dst_th_da, out_dims_base),
            dens=_da_pair(dens_arr, dens_da, out_dims_base),
            bathy=_da_pair(bathy_arr, bathy_da, horiz_dims),
            ssh=_da_pair(ssh_arr, ssh_da, horiz_dims),
            cs_arr=cs_arr,
            hc=hc,
            vtransform=vtransform,
            positive_down=pos_down,
            inversion_mode=inversion_mode,
            extrapolate=extrapolate,
            num_threads=num_threads,
        )

        out_dims = tuple(new_vdim if d == vdim else d for d in out_dims_base)
        nout = raw_out.shape[ax]
        target_coord_vals: np.ndarray | None = None
        if levels_arr is not None and levels_arr.ndim == 1 and levels_arr.size == nout:
            target_coord_vals = levels_arr
        elif dst_z_arr is not None and dst_z_arr.ndim == 1 and dst_z_arr.size == nout:
            target_coord_vals = np.asarray(dst_z_arr.compute() if is_dask_array(dst_z_arr) else dst_z_arr)
        elif dst_e_arr is not None and dst_e_arr.ndim == 1 and dst_e_arr.size == nout + 1:
            de_np = np.asarray(dst_e_arr.compute() if is_dask_array(dst_e_arr) else dst_e_arr)
            target_coord_vals = 0.5 * (de_np[:-1] + de_np[1:])
        elif levels_arr is not None and levels_arr.ndim == 1 and levels_arr.size == nout + 1:
            target_coord_vals = 0.5 * (levels_arr[:-1] + levels_arr[1:])

        t_attrs = _target_coord_attrs(
            target_kind, positive_down=pos_down, p_ref=p_ref_val, eos=eos
        )
        coords = _build_ocean_coords(
            template, out_dims, vdim, new_vdim, target_coord_vals, t_attrs, nout
        )
        out_attrs = dict(values.attrs) if keep_attrs else {}
        out_attrs = append_history(out_attrs, _history_entry())
        return xr.DataArray(raw_out, dims=out_dims, coords=coords, attrs=out_attrs, name=values.name)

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
        selected = tuple(str(name) for name in (filtered if filtered else vertical_vars))
        if not selected:
            raise ValueError(f"Dataset contains no variables along vertical dimension {vdim!r}")

    # Pre-resolve shared auxiliary inputs once across all selected variables.
    ref_da = ds[selected[0]]
    ref_dims = tuple(str(d) for d in ref_da.dims)
    horiz_dims = tuple(d for d in ref_dims if d != vdim)

    src_z_input = source_depth
    if src_z_input is None and vdim in ds.coords:
        src_z_input = ds.coords[vdim]
    src_z_arr, src_z_da = (
        _resolve_da_or_array(src_z_input, dataset=ds, expected_dims=ref_dims, allow_dask=True)
        if src_z_input is not None
        else (None, None)
    )
    if pos_down is None:
        pos_down = _infer_positive_from_da(src_z_da)

    levels_arr = None if levels is None else np.asarray(levels.values if is_dataarray(levels) else levels)
    dst_z_arr, dst_z_da = (
        _resolve_da_or_array(target_depth, dataset=ds, expected_dims=ref_dims, allow_dask=True)
        if target_depth is not None
        else (None, None)
    )
    src_e_arr, src_e_da = (
        _resolve_da_or_array(source_edges, dataset=ds, expected_dims=ref_dims, allow_dask=True)
        if source_edges is not None
        else (None, None)
    )
    dst_e_arr, dst_e_da = (
        _resolve_da_or_array(target_edges, dataset=ds, expected_dims=ref_dims, allow_dask=True)
        if target_edges is not None
        else (None, None)
    )
    src_th_arr, src_th_da = (
        _resolve_da_or_array(source_thickness, dataset=ds, expected_dims=ref_dims, allow_dask=True)
        if source_thickness is not None
        else (None, None)
    )
    dst_th_arr, dst_th_da = (
        _resolve_da_or_array(target_thickness, dataset=ds, expected_dims=ref_dims, allow_dask=True)
        if target_thickness is not None
        else (None, None)
    )
    bathy_arr, bathy_da = (
        _resolve_da_or_array(bathymetry, dataset=ds, expected_dims=horiz_dims, allow_dask=True)
        if bathymetry is not None
        else (None, None)
    )
    ssh_arr, ssh_da = (
        _resolve_da_or_array(ssh, dataset=ds, expected_dims=horiz_dims, allow_dask=True)
        if ssh is not None
        else (None, None)
    )
    cs_arr = None if cs is None else np.asarray(cs.values if is_dataarray(cs) else cs)

    dens_da_shared: Any | None = None
    if target_kind == "isopycnal":
        if density is not None:
            if isinstance(density, str):
                dens_da_shared = ds[density] if density in ds.data_vars else ds.coords[density]
            else:
                dens_da_shared = density
        elif temperature is not None and salinity is not None:
            t_in = ds[temperature] if isinstance(temperature, str) else temperature
            s_in = ds[salinity] if isinstance(salinity, str) else salinity
            dens_da_shared = ocean_potential_density(
                t_in, s_in, p_ref=p_ref_val, eos=eos, anomaly=density_anomaly, num_threads=num_threads
            )
        else:
            t_in, s_in = _auto_detect_dataset_ts(ds, vdim)
            dens_da_shared = ocean_potential_density(
                t_in, s_in, p_ref=p_ref_val, eos=eos, anomaly=density_anomaly, num_threads=num_threads
            )

    out_vars: dict[str, Any] = {}
    nout_final: int | None = None

    def _ds_pair(arr: Any | None, da_opt: Any | None, fallback_dims: tuple[str, ...]) -> tuple[Any, tuple[str, ...]] | None:
        if arr is None:
            return None
        if da_opt is not None:
            return (arr, tuple(str(d) for d in da_opt.dims))
        if arr.ndim == 1 and vdim in fallback_dims and arr.shape[0] != len(fallback_dims):
            return (arr, (vdim,))
        return (arr, fallback_dims[-arr.ndim :] if arr.ndim > 0 else ())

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

        var_src_z, var_src_z_da = (
            _resolve_da_or_array(src_z_input, dataset=ds, expected_dims=da_dims, allow_dask=True)
            if src_z_input is not None
            else (src_z_arr, src_z_da)
        )
        var_dens, var_dens_da = (
            _resolve_da_or_array(dens_da_shared, dataset=ds, expected_dims=da_dims, allow_dask=True)
            if dens_da_shared is not None
            else (None, None)
        )
        var_bathy, var_bathy_da = (
            _resolve_da_or_array(bathymetry, dataset=ds, expected_dims=da_horiz_dims, allow_dask=True)
            if bathymetry is not None
            else (bathy_arr, bathy_da)
        )
        var_ssh, var_ssh_da = (
            _resolve_da_or_array(ssh, dataset=ds, expected_dims=da_horiz_dims, allow_dask=True)
            if ssh is not None
            else (ssh_arr, ssh_da)
        )

        raw_out = _interpolate_dask_or_numpy(
            da.data,
            da_dims,
            vdim=vdim,
            axis=ax,
            target_kind=target_kind,
            method_kind=method_kind,
            levels_arr=levels_arr,
            src_z=_ds_pair(var_src_z, var_src_z_da, da_dims),
            dst_z=_ds_pair(dst_z_arr, dst_z_da, da_dims),
            src_e=_ds_pair(src_e_arr, src_e_da, da_dims),
            dst_e=_ds_pair(dst_e_arr, dst_e_da, da_dims),
            src_th=_ds_pair(src_th_arr, src_th_da, da_dims),
            dst_th=_ds_pair(dst_th_arr, dst_th_da, da_dims),
            dens=_ds_pair(var_dens, var_dens_da, da_dims),
            bathy=_ds_pair(var_bathy, var_bathy_da, da_horiz_dims),
            ssh=_ds_pair(var_ssh, var_ssh_da, da_horiz_dims),
            cs_arr=cs_arr,
            hc=hc,
            vtransform=vtransform,
            positive_down=pos_down,
            inversion_mode=inversion_mode,
            extrapolate=extrapolate,
            num_threads=num_threads,
        )
        nout_final = raw_out.shape[ax]
        out_dims = tuple(new_vdim if d == vdim else d for d in da_dims)
        var_attrs = dict(da.attrs) if keep_attrs else {}
        out_vars[name] = (out_dims, raw_out, var_attrs)

    # Optionally remap depth `z` onto target isopycnals as `"depth"`.
    if include_depth and target_kind == "isopycnal" and src_z_arr is not None and dens_da_shared is not None:
        d_dims: tuple[str, ...] = tuple(str(d) for d in dens_da_shared.dims) if is_dataarray(dens_da_shared) else ref_dims
        d_ax = d_dims.index(vdim)
        d_arr = dens_da_shared.data if (is_dataarray(dens_da_shared) and is_dask_array(dens_da_shared.data)) else (
            dens_da_shared if is_dask_array(dens_da_shared) else np.asarray(dens_da_shared.values if is_dataarray(dens_da_shared) else dens_da_shared)
        )
        z_in_dims = tuple(str(d) for d in src_z_da.dims) if src_z_da is not None else (
            (vdim,) if src_z_arr.ndim == 1 else d_dims
        )
        z_on_iso = _interpolate_dask_or_numpy(
            src_z_arr,
            z_in_dims,
            vdim=vdim,
            axis=d_ax,
            target_kind="isopycnal",
            method_kind=method_kind,
            levels_arr=levels_arr,
            src_z=None,
            dst_z=_ds_pair(dst_z_arr, dst_z_da, d_dims),
            src_e=None,
            dst_e=None,
            src_th=None,
            dst_th=None,
            dens=(d_arr, d_dims),
            bathy=None,
            ssh=None,
            cs_arr=None,
            hc=hc,
            vtransform=vtransform,
            positive_down=pos_down,
            inversion_mode=inversion_mode,
            extrapolate=extrapolate,
            num_threads=num_threads,
        )
        nout_final = z_on_iso.shape[d_ax]
        z_dims = tuple(new_vdim if d == vdim else d for d in d_dims)
        z_attrs = (
            {
                "standard_name": "depth",
                "long_name": "Depth of isopycnal surface",
                "units": "m",
                "positive": "down" if (pos_down is None or pos_down) else "up",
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
    target_coord_vals = None
    if levels_arr is not None and levels_arr.ndim == 1 and levels_arr.size == nout_final:
        target_coord_vals = levels_arr
    elif dst_z_arr is not None and dst_z_arr.ndim == 1 and dst_z_arr.size == nout_final:
        target_coord_vals = np.asarray(dst_z_arr.compute() if is_dask_array(dst_z_arr) else dst_z_arr)
    elif dst_e_arr is not None and dst_e_arr.ndim == 1 and dst_e_arr.size == nout_final + 1:
        de_np = np.asarray(dst_e_arr.compute() if is_dask_array(dst_e_arr) else dst_e_arr)
        target_coord_vals = 0.5 * (de_np[:-1] + de_np[1:])
    elif levels_arr is not None and levels_arr.ndim == 1 and levels_arr.size == nout_final + 1:
        target_coord_vals = 0.5 * (levels_arr[:-1] + levels_arr[1:])

    t_attrs = _target_coord_attrs(
        target_kind, positive_down=pos_down, p_ref=p_ref_val, eos=eos
    )
    ds_coords = _collect_dataset_coords(
        ds, vdim, new_vdim, target_coord_vals, t_attrs, nout_final
    )
    ds_attrs = dict(ds.attrs) if keep_attrs else {}
    ds_attrs = append_history(ds_attrs, _history_entry(out_vars.keys()))
    return xr.Dataset(out_vars, coords=ds_coords, attrs=ds_attrs)


from .ocean_cgrid import (  # noqa: E402
    ArakawaCGrid,
    agrid_to_cgrid,
    cgrid_divergence,
    cgrid_to_agrid,
    cgrid_vorticity,
    regrid_staggered_vector,
)
