"""Full tilted and stretched Schmidt conformal spherical harmonic transforms
(``RSTRET`` / ``RLOCEN`` / ``RMUCEN``, ARPEGE / OpenIFS variable-resolution geometry).

Provides Pure-Rust accelerated coordinate transforms, conformal Jacobian map factors,
unitary wind basis rotations, spectral fit/synthesis, and scalar/vector spectral
regridding between arbitrary Gaussian grids and tilted/stretched Schmidt poles:

- :func:`schmidt_coordinates` — computational ``(lon', lat')`` <-> geographic
  ``(lon, lat)`` mapping, conformal map factor ``M``, and local compass rotation
  ``(cos_alpha, sin_alpha)``.
- :func:`schmidt_map_factor` — conformal Jacobian map factor ``M`` on computational
  Gaussian grids or arbitrary geographic/computational coordinates.
- :func:`schmidt_rotate_winds` — unitary wind rotation between geographic ``(u, v)``
  and computational ``(u', v')`` components (with optional ``M`` scaling).
- :func:`schmidt_spectral_fit` / :func:`schmidt_spectral_synthesis` — spherical harmonic
  transforms on tilted/stretched Gaussian grids with optional ``M^p`` scaling.
- :func:`schmidt_spectral_regrid` / :func:`schmidt_spectral_regrid_vector` — scalar
  and vector wind spectral regridding across arbitrary ``(grid, rstret, lon_p, lat_p)``
  configurations.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any, overload

import numpy as np

from ._grid_utils import (
    _horizontal_shape,
    _leading_coords,
    _move_horizontal_from_end,
    _move_horizontal_to_end,
    _native_pl,
)
from ._spectral_common import (
    _ensure_grid as _ensure_spectral_grid,
    _infer_ntrunc_from_nspec2,
    _normalize_missing_policy,
)
from ._xarray_compat import import_xarray, is_dataarray
from .grids import GaussianGrid
from .metadata import append_history
from .native import add_native_runtime_dir

if TYPE_CHECKING:
    import xarray as xr

_NATIVE_FN_CACHE: dict[str, Any] = {}

_SCHMIDT_ATTR_KEYS: frozenset[str] = frozenset(
    {
        "fullpos_schmidt_rstret",
        "fullpos_schmidt_lon_p",
        "fullpos_schmidt_lat_p",
        "fullpos_grid",
    }
)

_PREFERRED_2D_DIMS: tuple[tuple[str, str], ...] = (
    ("latitude", "longitude"),
    ("lat", "lon"),
    ("y", "x"),
)

_PREFERRED_1D_DIMS: tuple[str, ...] = ("values", "point", "cell", "ncells")


def _load_native_fn(name: str):
    cached = _NATIVE_FN_CACHE.get(name)
    if cached is not None:
        return cached
    add_native_runtime_dir()
    from . import _fullpos_rs

    fn = getattr(_fullpos_rs, name)
    _NATIVE_FN_CACHE[name] = fn
    return fn


def _ensure_grid(grid: str | GaussianGrid) -> GaussianGrid:
    return _ensure_spectral_grid(grid, context="Schmidt transforms")


def _validate_schmidt_params(rstret: float, lon_p: float, lat_p: float) -> tuple[float, float, float]:
    c = float(rstret)
    lp = float(lon_p)
    latp = float(lat_p)
    if not math.isfinite(c) or c < 1.0:
        raise ValueError(f"rstret must be finite and >= 1.0, got {rstret!r}")
    if not math.isfinite(lp):
        raise ValueError(f"lon_p must be finite, got {lon_p!r}")
    if not math.isfinite(latp) or latp < -90.0 or latp > 90.0:
        raise ValueError(f"lat_p must be finite and in [-90, 90], got {lat_p!r}")
    return c, lp, latp


def _is_same_schmidt(
    c1: float,
    lon1: float,
    lat1: float,
    c2: float,
    lon2: float,
    lat2: float,
) -> bool:
    if abs(c1 - c2) > 1.0e-12:
        return False
    if abs(lat1 - 90.0) <= 1.0e-11 and abs(lat2 - 90.0) <= 1.0e-11:
        dlon = ((lon1 - lon2) % 360.0 + 180.0) % 360.0 - 180.0
        return abs(dlon) <= 1.0e-11
    dlon = ((lon1 - lon2) % 360.0 + 180.0) % 360.0 - 180.0
    return abs(lat1 - lat2) <= 1.0e-11 and abs(dlon) <= 1.0e-11


def _is_untilted_zero_lon(lon_p: float, lat_p: float) -> bool:
    dlon = (lon_p % 360.0 + 180.0) % 360.0 - 180.0
    return abs(90.0 - lat_p) <= 1.0e-11 and abs(dlon) <= 1.0e-11


def _resolve_schmidt_from_attrs(
    obj: Any,
    rstret: float | None,
    lon_p: float | None,
    lat_p: float | None,
) -> tuple[float, float, float]:
    attrs = getattr(obj, "attrs", {}) if is_dataarray(obj) else {}
    c = float(attrs.get("fullpos_schmidt_rstret", 1.0) if rstret is None else rstret)
    lp = float(attrs.get("fullpos_schmidt_lon_p", 0.0) if lon_p is None else lon_p)
    latp = float(attrs.get("fullpos_schmidt_lat_p", 90.0) if lat_p is None else lat_p)
    return _validate_schmidt_params(c, lp, latp)


def _check_missing(arr: np.ndarray, missing_policy: str) -> None:
    policy = _normalize_missing_policy(missing_policy)
    if policy == "error" and not np.isfinite(arr).all():
        missing_count = int(arr.size - np.isfinite(arr).sum())
        raise ValueError(
            "spectral transform requires finite input; "
            f"found {missing_count} non-finite value(s) out of {arr.size}. "
            "Pass missing_policy='ignore' only to propagate non-finite values."
        )


def _detect_da_horizontal_axes(da: Any, grid: GaussianGrid) -> tuple[int, ...]:
    dims = tuple(str(d) for d in da.dims)
    shape = da.shape
    if grid.is_reduced:
        for cand in _PREFERRED_1D_DIMS:
            if cand in dims:
                ax = dims.index(cand)
                if shape[ax] == grid.size:
                    return (ax,)
        for ax, sz in enumerate(shape):
            if sz == grid.size:
                return (ax,)
        raise ValueError(
            f"DataArray dims {dims} with shape {shape} has no axis matching {grid.name} size {grid.size}"
        )

    expected = (grid.nlat, grid.work_nlon)
    for yd, xd in _PREFERRED_2D_DIMS:
        if yd in dims and xd in dims:
            ya, xa = dims.index(yd), dims.index(xd)
            if (shape[ya], shape[xa]) == expected:
                return (ya, xa)
    if len(shape) >= 2 and shape[-2:] == expected:
        return (len(shape) - 2, len(shape) - 1)
    raise ValueError(
        f"DataArray dims {dims} with shape {shape} do not match {grid.name} shape {expected}"
    )


def _prepare_grid_array(
    values: Any,
    grid: GaussianGrid,
    *,
    axis: int | tuple[int, ...] | None,
    missing_policy: str,
) -> tuple[np.ndarray, tuple[int, ...], tuple[int, ...], np.dtype, tuple[int, ...], Any | None]:
    da = values if is_dataarray(values) else None
    arr = np.asarray(da.values if da is not None else values)
    expected_shape = _horizontal_shape(grid)
    if axis is None:
        if da is not None:
            resolved_axes = _detect_da_horizontal_axes(da, grid)
            use_axis: int | tuple[int, ...] = resolved_axes[0] if len(resolved_axes) == 1 else resolved_axes
        else:
            use_axis = -1 if grid.is_reduced else (-2, -1)
    else:
        use_axis = axis

    moved, leading_shape, orig_axes = _move_horizontal_to_end(arr, expected_shape, use_axis)
    if orig_axes is None:
        h_ndim = len(expected_shape)
        orig_axes = tuple(range(arr.ndim - h_ndim, arr.ndim))

    work_dtype = np.dtype(np.float32) if moved.dtype == np.float32 else np.dtype(np.float64)
    if moved.dtype != work_dtype or not moved.flags.c_contiguous:
        moved_c = np.ascontiguousarray(moved, dtype=work_dtype)
    else:
        moved_c = moved

    _check_missing(moved_c, missing_policy)
    flat = moved_c.reshape(leading_shape + (grid.size,))
    return flat, leading_shape, orig_axes, work_dtype, expected_shape, da


def _build_schmidt_target_da(
    data_np: np.ndarray,
    *,
    template: Any,
    orig_axes: tuple[int, ...],
    source_horizontal_ndim: int,
    target_grid: GaussianGrid,
    rstret: float,
    lon_p: float,
    lat_p: float,
    history_msg: str,
    name_suffix: str = "",
) -> xr.DataArray:
    xr = import_xarray()
    target_shape = _horizontal_shape(target_grid)
    # Place target horizontal dims where source horizontal dims were.
    out_arr = _move_horizontal_from_end(data_np, target_shape, orig_axes, source_horizontal_ndim)

    src_dims = [str(d) for d in template.dims]
    src_axes_set = set(orig_axes)
    leading_dims = [d for i, d in enumerate(src_dims) if i not in src_axes_set]
    coords = _leading_coords(template, leading_dims)

    coords_native = _load_native_fn("schmidt_coordinates")(
        _native_pl(target_grid),
        rstret=rstret,
        lon_p=lon_p,
        lat_p=lat_p,
    )
    lat_geo = np.asarray(coords_native["lat_geo"], dtype=np.float64)
    lon_geo = np.asarray(coords_native["lon_geo"], dtype=np.float64)

    untilted = _is_untilted_zero_lon(lon_p, lat_p)
    target_dims: tuple[str, ...]
    if target_grid.is_reduced:
        # Preserve packed dim name if it was already a grid point dim, else "values".
        if (
            len(orig_axes) == 1
            and src_dims[orig_axes[0]] in _PREFERRED_1D_DIMS
            and src_dims[orig_axes[0]] not in leading_dims
        ):
            pdim = src_dims[orig_axes[0]]
        else:
            pdim = "values"
        target_dims = (pdim,)
        coords[pdim] = np.arange(target_grid.size, dtype=np.int64)
        coords["latitude"] = (
            (pdim,),
            lat_geo,
            {"units": "degrees_north", "standard_name": "latitude", "long_name": "latitude"},
        )
        coords["longitude"] = (
            (pdim,),
            lon_geo,
            {"units": "degrees_east", "standard_name": "longitude", "long_name": "longitude"},
        )
    elif untilted:
        target_dims = ("latitude", "longitude")
        lat_1d = lat_geo.reshape(target_grid.nlat, target_grid.work_nlon)[:, 0].copy()
        lon_1d = lon_geo.reshape(target_grid.nlat, target_grid.work_nlon)[0, :].copy()
        coords["latitude"] = (
            ("latitude",),
            lat_1d,
            {"units": "degrees_north", "standard_name": "latitude", "long_name": "latitude"},
        )
        coords["longitude"] = (
            ("longitude",),
            lon_1d,
            {"units": "degrees_east", "standard_name": "longitude", "long_name": "longitude"},
        )
    else:
        target_dims = ("y", "x")
        lat_comp = np.asarray(coords_native["lat_comp"], dtype=np.float64).reshape(
            target_grid.nlat, target_grid.work_nlon
        )[:, 0].copy()
        lon_comp = np.asarray(coords_native["lon_comp"], dtype=np.float64).reshape(
            target_grid.nlat, target_grid.work_nlon
        )[0, :].copy()
        coords["y"] = (
            ("y",),
            lat_comp,
            {"units": "degrees_north", "long_name": "computational Schmidt latitude"},
        )
        coords["x"] = (
            ("x",),
            lon_comp,
            {"units": "degrees_east", "long_name": "computational Schmidt longitude"},
        )
        coords["latitude"] = (
            ("y", "x"),
            lat_geo.reshape(target_grid.nlat, target_grid.work_nlon),
            {"units": "degrees_north", "standard_name": "latitude", "long_name": "latitude"},
        )
        coords["longitude"] = (
            ("y", "x"),
            lon_geo.reshape(target_grid.nlat, target_grid.work_nlon),
            {"units": "degrees_east", "standard_name": "longitude", "long_name": "longitude"},
        )

    # Reconstruct dim list matching `_move_horizontal_from_end` ordering.
    insert_at = min(orig_axes)
    out_dims: list[str] = []
    inserted = False
    for idx, dname in enumerate(src_dims):
        if idx == insert_at:
            out_dims.extend(target_dims)
            inserted = True
        if idx not in src_axes_set:
            out_dims.append(dname)
    if not inserted:
        out_dims.extend(target_dims)

    attrs = {k: v for k, v in template.attrs.items() if k not in _SCHMIDT_ATTR_KEYS}
    attrs["fullpos_grid"] = target_grid.name
    attrs["fullpos_schmidt_rstret"] = float(rstret)
    attrs["fullpos_schmidt_lon_p"] = float(lon_p)
    attrs["fullpos_schmidt_lat_p"] = float(lat_p)
    attrs = append_history(attrs, history_msg)

    da_name = template.name
    if da_name and name_suffix:
        da_name = f"{da_name}{name_suffix}"
    return xr.DataArray(out_arr, dims=out_dims, coords=coords, attrs=attrs, name=da_name)


def schmidt_map_factor(
    grid: str | GaussianGrid | None = None,
    *,
    rstret: float = 1.0,
    lon_p: float = 0.0,
    lat_p: float = 90.0,
    lon: Any = None,
    lat: Any = None,
    coord_type: str = "computational",
    per_lat: bool = False,
) -> np.ndarray:
    """Return the Schmidt conformal Jacobian map factor ``M`` (``RSTRET >= 1.0``).

    When ``grid`` is supplied (and ``lon``/``lat`` are ``None``), evaluates ``M(mu')``
    on the computational Gaussian grid (shape ``(nlat,)`` when ``per_lat=True``,
    ``(nlat, nlon)`` for regular ``F*`` grids, or ``(npoints,)`` for reduced
    ``O*``/``N*`` grids). Matches :func:`fullpos.spectral.stretched_map_factor`
    identically when ``lat_p == 90.0``.

    When ``lon`` and ``lat`` arrays (in degrees) are supplied instead of ``grid``,
    evaluates ``M`` pointwise in either ``coord_type="computational"`` or
    ``coord_type="geographic"`` coordinates.
    """
    c, lp, latp = _validate_schmidt_params(rstret, lon_p, lat_p)
    if grid is not None and (lon is not None or lat is not None):
        raise ValueError("specify either grid or (lon, lat), not both")

    if grid is not None:
        g = _ensure_grid(grid)
        fn = _load_native_fn("schmidt_map_factor")
        gm = np.asarray(
            fn(_native_pl(g), rstret=c, lon_p=lp, lat_p=latp, per_lat=bool(per_lat)),
            dtype=np.float64,
        )
        if per_lat or g.is_reduced:
            return gm
        return gm.reshape((g.nlat, g.work_nlon))

    if lon is None or lat is None:
        raise ValueError("must provide either grid or both lon and lat")
    lon_arr, lat_arr = np.broadcast_arrays(np.asarray(lon, dtype=np.float64), np.asarray(lat, dtype=np.float64))
    fn_pts = _load_native_fn("schmidt_map_factor_points")
    out = fn_pts(
        np.ascontiguousarray(lon_arr, dtype=np.float64),
        np.ascontiguousarray(lat_arr, dtype=np.float64),
        rstret=c,
        lon_p=lp,
        lat_p=latp,
        coord_type=str(coord_type),
    )
    return np.asarray(out, dtype=np.float64)


def schmidt_coordinates(
    grid: str | GaussianGrid | None = None,
    *,
    rstret: float = 1.0,
    lon_p: float = 0.0,
    lat_p: float = 90.0,
    lon: Any = None,
    lat: Any = None,
    direction: str = "comp_to_geo",
    as_dataset: bool = False,
) -> dict[str, np.ndarray] | xr.Dataset:
    """Compute tilted/stretched Schmidt conformal coordinates, map factor ``M``,
    and local wind compass rotation ``(cos_alpha, sin_alpha)``.

    - **Grid mode** (``grid`` provided): returns geographic ``("lon_geo", "lat_geo")``,
      computational ``("lon_comp", "lat_comp")``, ``"map_factor"``, ``"cos_alpha"``,
      and ``"sin_alpha"`` shaped as ``(nlat, nlon)`` for regular Gaussian grids or
      ``(npoints,)`` for reduced grids (or an ``xarray.Dataset`` when ``as_dataset=True``).
    - **Pointwise mode** (``lon`` and ``lat`` arrays in degrees provided): maps between
      computational and geographic coordinates according to ``direction``
      (``"comp_to_geo"`` or ``"geo_to_comp"``), returning ``("lon", "lat",
      "map_factor", "cos_alpha", "sin_alpha")``.
    """
    c, lp, latp = _validate_schmidt_params(rstret, lon_p, lat_p)
    if grid is not None and (lon is not None or lat is not None):
        raise ValueError("specify either grid or (lon, lat), not both")

    if grid is not None:
        g = _ensure_grid(grid)
        fn = _load_native_fn("schmidt_coordinates")
        raw = fn(_native_pl(g), rstret=c, lon_p=lp, lat_p=latp)
        shape = _horizontal_shape(g)
        result = {
            k: np.asarray(v, dtype=np.float64).reshape(shape)
            for k, v in raw.items()
        }
        if not as_dataset:
            return result
        xr = import_xarray()
        dims = ("values",) if g.is_reduced else ("y", "x")
        data_vars = {
            "lon_geo": (dims, result["lon_geo"], {"units": "degrees_east", "standard_name": "longitude"}),
            "lat_geo": (dims, result["lat_geo"], {"units": "degrees_north", "standard_name": "latitude"}),
            "lon_comp": (dims, result["lon_comp"], {"units": "degrees_east", "long_name": "computational Schmidt longitude"}),
            "lat_comp": (dims, result["lat_comp"], {"units": "degrees_north", "long_name": "computational Schmidt latitude"}),
            "map_factor": (dims, result["map_factor"], {"units": "1", "long_name": "Schmidt conformal map factor"}),
            "cos_alpha": (dims, result["cos_alpha"], {"units": "1", "long_name": "cosine of local compass rotation"}),
            "sin_alpha": (dims, result["sin_alpha"], {"units": "1", "long_name": "sine of local compass rotation"}),
        }
        attrs = {
            "fullpos_grid": g.name,
            "fullpos_schmidt_rstret": c,
            "fullpos_schmidt_lon_p": lp,
            "fullpos_schmidt_lat_p": latp,
        }
        return xr.Dataset(data_vars=data_vars, attrs=attrs)

    if lon is None or lat is None:
        raise ValueError("must provide either grid or both lon and lat")
    lon_arr, lat_arr = np.broadcast_arrays(np.asarray(lon, dtype=np.float64), np.asarray(lat, dtype=np.float64))
    fn_pts = _load_native_fn("schmidt_transform_points")
    raw = fn_pts(
        np.ascontiguousarray(lon_arr, dtype=np.float64),
        np.ascontiguousarray(lat_arr, dtype=np.float64),
        rstret=c,
        lon_p=lp,
        lat_p=latp,
        direction=str(direction),
    )
    return {k: np.asarray(v, dtype=np.float64) for k, v in raw.items()}


@overload
def schmidt_rotate_winds(
    u: xr.DataArray,
    v: xr.DataArray,
    *,
    grid: str | GaussianGrid | None = None,
    rstret: float = 1.0,
    lon_p: float = 0.0,
    lat_p: float = 90.0,
    lon: Any = None,
    lat: Any = None,
    coord_type: str = "computational",
    inverse: bool = False,
    direction: str | None = None,
    scale_by_map_factor: bool = False,
    axis: int | tuple[int, ...] | None = None,
) -> tuple[xr.DataArray, xr.DataArray]: ...


@overload
def schmidt_rotate_winds(
    u: np.ndarray[Any, Any],
    v: np.ndarray[Any, Any],
    *,
    grid: str | GaussianGrid | None = None,
    rstret: float = 1.0,
    lon_p: float = 0.0,
    lat_p: float = 90.0,
    lon: Any = None,
    lat: Any = None,
    coord_type: str = "computational",
    inverse: bool = False,
    direction: str | None = None,
    scale_by_map_factor: bool = False,
    axis: int | tuple[int, ...] | None = None,
) -> tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]: ...


def schmidt_rotate_winds(
    u: np.ndarray | xr.DataArray,
    v: np.ndarray | xr.DataArray,
    *,
    grid: str | GaussianGrid | None = None,
    rstret: float = 1.0,
    lon_p: float = 0.0,
    lat_p: float = 90.0,
    lon: Any = None,
    lat: Any = None,
    coord_type: str = "computational",
    inverse: bool = False,
    direction: str | None = None,
    scale_by_map_factor: bool = False,
    axis: int | tuple[int, ...] | None = None,
) -> tuple[np.ndarray | xr.DataArray, np.ndarray | xr.DataArray]:
    """Rotate horizontal wind pair ``(u, v)`` between geographic and computational Schmidt frames.

    When ``inverse=False`` (or ``direction="geo_to_comp"``): rotates geographic
    ``(u, v)`` into computational ``(u', v')`` (``u' = cos*u + sin*v``,
    ``v' = -sin*u + cos*v``). When ``inverse=True`` (or ``direction="comp_to_geo"``):
    rotates computational ``(u', v')`` back to geographic ``(u, v)``.
    Set ``scale_by_map_factor=True`` to also convert between physical winds and
    reduced computational winds ``(u'/M, v'/M)``.
    """
    c, lp, latp = _validate_schmidt_params(rstret, lon_p, lat_p)
    if direction is not None:
        dnorm = str(direction).strip().lower()
        if dnorm in {"geo_to_comp", "forward"}:
            use_inverse = False
        elif dnorm in {"comp_to_geo", "inverse"}:
            use_inverse = True
        else:
            raise ValueError(
                f"direction must be 'geo_to_comp' or 'comp_to_geo', got {direction!r}"
            )
    else:
        use_inverse = bool(inverse)

    fn = _load_native_fn("schmidt_rotate_winds")

    if grid is not None:
        if lon is not None or lat is not None:
            raise ValueError("specify either grid or (lon, lat), not both")
        g = _ensure_grid(grid)
        u_flat, u_lead, u_axes, u_dt, u_hshape, u_da = _prepare_grid_array(
            u, g, axis=axis, missing_policy="ignore"
        )
        v_flat, v_lead, v_axes, v_dt, _, _ = _prepare_grid_array(
            v, g, axis=axis, missing_policy="ignore"
        )
        if u_lead != v_lead or u_axes != v_axes:
            raise ValueError(f"u leading shape {u_lead} does not match v leading shape {v_lead}")
        work_dtype = np.dtype(np.float32) if (u_dt == np.float32 and v_dt == np.float32) else np.dtype(np.float64)
        if u_flat.dtype != work_dtype:
            u_flat = np.ascontiguousarray(u_flat, dtype=work_dtype)
        if v_flat.dtype != work_dtype:
            v_flat = np.ascontiguousarray(v_flat, dtype=work_dtype)

        uo_flat, vo_flat = fn(
            u_flat,
            v_flat,
            pl=_native_pl(g),
            rstret=c,
            lon_p=lp,
            lat_p=latp,
            inverse=use_inverse,
            scale_by_map_factor=bool(scale_by_map_factor),
        )
        uo = np.asarray(uo_flat, dtype=work_dtype).reshape(u_lead + u_hshape)
        vo = np.asarray(vo_flat, dtype=work_dtype).reshape(u_lead + u_hshape)
        uo_restored = _move_horizontal_from_end(uo, u_hshape, u_axes, len(u_hshape))
        vo_restored = _move_horizontal_from_end(vo, u_hshape, u_axes, len(u_hshape))

        if is_dataarray(u) and is_dataarray(v):
            xr = import_xarray()
            msg = f"schmidt_rotate_winds(grid={g.name}, rstret={c}, lon_p={lp}, lat_p={latp}, inverse={use_inverse})"
            u_attrs = append_history(dict(u.attrs), msg)
            v_attrs = append_history(dict(v.attrs), msg)
            return (
                xr.DataArray(uo_restored, dims=u.dims, coords=u.coords, attrs=u_attrs, name=u.name),
                xr.DataArray(vo_restored, dims=v.dims, coords=v.coords, attrs=v_attrs, name=v.name),
            )
        return uo_restored, vo_restored

    if lon is None or lat is None:
        raise ValueError("must provide either grid or both lon and lat")
    pt_dir = "comp_to_geo" if str(coord_type).strip().lower() in {"computational", "comp"} else "geo_to_comp"
    pts = schmidt_coordinates(rstret=c, lon_p=lp, lat_p=latp, lon=lon, lat=lat, direction=pt_dir)
    ca = np.ascontiguousarray(pts["cos_alpha"], dtype=np.float64)
    sa = np.ascontiguousarray(pts["sin_alpha"], dtype=np.float64)
    mf = np.ascontiguousarray(pts["map_factor"], dtype=np.float64)

    u_arr = np.asarray(u.values if is_dataarray(u) else u)
    v_arr = np.asarray(v.values if is_dataarray(v) else v)
    if u_arr.shape != v_arr.shape:
        raise ValueError(f"u shape {u_arr.shape} does not match v shape {v_arr.shape}")
    pt_shape = ca.shape
    pt_ndim = len(pt_shape)
    if u_arr.ndim < pt_ndim or u_arr.shape[-pt_ndim:] != pt_shape:
        raise ValueError(f"u/v trailing shape must match coordinate shape {pt_shape}, got {u_arr.shape}")
    work_dtype = np.dtype(np.float32) if (u_arr.dtype == np.float32 and v_arr.dtype == np.float32) else np.dtype(np.float64)
    u_lead = u_arr.shape[: u_arr.ndim - pt_ndim]
    u_in = np.ascontiguousarray(u_arr, dtype=work_dtype).reshape(u_lead + (ca.size,))
    v_in = np.ascontiguousarray(v_arr, dtype=work_dtype).reshape(u_lead + (ca.size,))

    uo_flat, vo_flat = fn(
        u_in,
        v_in,
        cos_alpha=ca.reshape(-1),
        sin_alpha=sa.reshape(-1),
        map_factor=mf.reshape(-1),
        inverse=use_inverse,
        scale_by_map_factor=bool(scale_by_map_factor),
    )
    uo = np.asarray(uo_flat, dtype=work_dtype).reshape(u_arr.shape)
    vo = np.asarray(vo_flat, dtype=work_dtype).reshape(v_arr.shape)
    if is_dataarray(u) and is_dataarray(v):
        xr = import_xarray()
        return (
            xr.DataArray(uo, dims=u.dims, coords=u.coords, attrs=dict(u.attrs), name=u.name),
            xr.DataArray(vo, dims=v.dims, coords=v.coords, attrs=dict(v.attrs), name=v.name),
        )
    return uo, vo


@overload
def schmidt_spectral_fit(
    values: xr.DataArray,
    *,
    grid: str | GaussianGrid,
    ntrunc: int | None = None,
    rstret: float | None = None,
    lon_p: float | None = None,
    lat_p: float | None = None,
    map_factor_power: int = 0,
    axis: int | tuple[int, ...] | None = None,
    missing_policy: str = "error",
) -> xr.DataArray: ...


@overload
def schmidt_spectral_fit(
    values: np.ndarray[Any, Any],
    *,
    grid: str | GaussianGrid,
    ntrunc: int | None = None,
    rstret: float | None = None,
    lon_p: float | None = None,
    lat_p: float | None = None,
    map_factor_power: int = 0,
    axis: int | tuple[int, ...] | None = None,
    missing_policy: str = "error",
) -> np.ndarray[Any, Any]: ...


def schmidt_spectral_fit(
    values: np.ndarray | xr.DataArray,
    *,
    grid: str | GaussianGrid,
    ntrunc: int | None = None,
    rstret: float | None = None,
    lon_p: float | None = None,
    lat_p: float | None = None,
    map_factor_power: int = 0,
    axis: int | tuple[int, ...] | None = None,
    missing_policy: str = "error",
) -> np.ndarray | xr.DataArray:
    """Fit grid-point scalar field(s) on a Schmidt Gaussian grid to ``(..., nspec2)`` spectra.

    When ``rstret``/``lon_p``/``lat_p`` are ``None`` and ``values`` is an
    ``xarray.DataArray``, parameters are inherited from ``fullpos_schmidt_*``
    attributes (defaulting to ``rstret=1.0, lon_p=0.0, lat_p=90.0``). When
    ``map_factor_power != 0``, grid values are divided by ``M(mu')**map_factor_power``
    prior to fitting (e.g., ``map_factor_power=1`` for reduced computational
    variables).

    ``ntrunc=None`` defaults to ``grid.n - 1``; explicit ``ntrunc`` may extend up
    to the Gaussian transform limit ``min(nlat - 1, max_nlon // 2 - 1)``.
    For ``xarray.DataArray`` inputs, replaces horizontal dims with ``"spectral"``
    and records ``fullpos_schmidt_*`` and CF ``history`` attributes.
    """
    g = _ensure_grid(grid)
    from .spectral import _default_fit_ntrunc

    c, lp, latp = _resolve_schmidt_from_attrs(values, rstret, lon_p, lat_p)
    trunc = _default_fit_ntrunc(g, ntrunc)
    p_pow = int(map_factor_power)
    if abs(p_pow) > 127:
        raise ValueError(f"map_factor_power out of range: {map_factor_power}")

    flat, leading_shape, orig_axes, work_dtype, _, da = _prepare_grid_array(
        values, g, axis=axis, missing_policy=missing_policy
    )
    fn = _load_native_fn("schmidt_spectral_fit")
    coeffs_flat = np.asarray(
        fn(
            flat,
            _native_pl(g),
            trunc,
            rstret=c,
            lon_p=lp,
            lat_p=latp,
            map_factor_power=p_pow,
        ),
        dtype=work_dtype,
    )
    if da is None:
        # Place spectral axis at min(orig_axes) if moved, else trailing.
        out_nd = coeffs_flat.reshape(leading_shape + (coeffs_flat.shape[-1],))
        return _move_horizontal_from_end(out_nd, (coeffs_flat.shape[-1],), orig_axes, len(_horizontal_shape(g)))

    xr = import_xarray()
    src_dims = [str(d) for d in da.dims]
    src_axes_set = set(orig_axes)
    leading_dims = [d for i, d in enumerate(src_dims) if i not in src_axes_set]
    coords = _leading_coords(da, leading_dims)
    out_nd = coeffs_flat.reshape(leading_shape + (coeffs_flat.shape[-1],))
    out_arr = _move_horizontal_from_end(out_nd, (coeffs_flat.shape[-1],), orig_axes, len(_horizontal_shape(g)))
    insert_at = min(orig_axes)
    out_dims: list[str] = []
    inserted = False
    for idx, dname in enumerate(src_dims):
        if idx == insert_at:
            out_dims.append("spectral")
            inserted = True
        if idx not in src_axes_set:
            out_dims.append(dname)
    if not inserted:
        out_dims.append("spectral")
    attrs = dict(da.attrs)
    attrs["fullpos_grid"] = g.name
    attrs["fullpos_ntrunc"] = trunc
    attrs["fullpos_schmidt_rstret"] = c
    attrs["fullpos_schmidt_lon_p"] = lp
    attrs["fullpos_schmidt_lat_p"] = latp
    attrs = append_history(
        attrs,
        f"schmidt_spectral_fit(grid={g.name}, ntrunc={trunc}, rstret={c}, lon_p={lp}, lat_p={latp})",
    )
    return xr.DataArray(out_arr, dims=out_dims, coords=coords, attrs=attrs, name=da.name)


@overload
def schmidt_spectral_synthesis(
    coefficients: xr.DataArray,
    *,
    grid: str | GaussianGrid,
    ntrunc: int | None = None,
    rstret: float | None = None,
    lon_p: float | None = None,
    lat_p: float | None = None,
    map_factor_power: int = 0,
    axis: int = -1,
) -> xr.DataArray: ...


@overload
def schmidt_spectral_synthesis(
    coefficients: np.ndarray[Any, Any],
    *,
    grid: str | GaussianGrid,
    ntrunc: int | None = None,
    rstret: float | None = None,
    lon_p: float | None = None,
    lat_p: float | None = None,
    map_factor_power: int = 0,
    axis: int = -1,
) -> np.ndarray[Any, Any]: ...


def schmidt_spectral_synthesis(
    coefficients: np.ndarray | xr.DataArray,
    *,
    grid: str | GaussianGrid,
    ntrunc: int | None = None,
    rstret: float | None = None,
    lon_p: float | None = None,
    lat_p: float | None = None,
    map_factor_power: int = 0,
    axis: int = -1,
) -> np.ndarray | xr.DataArray:
    """Synthesize ``(..., nspec2)`` spectra onto a tilted/stretched Schmidt Gaussian grid.

    Inverse of :func:`schmidt_spectral_fit`. Infers ``ntrunc`` from the spectral
    axis length ``nspec2`` when ``ntrunc=None`` (validated against ``grid``'s
    Gaussian transform limit) and multiplies synthesized values by
    ``M(mu')**map_factor_power`` when ``map_factor_power != 0``. For
    ``xarray.DataArray`` inputs, detects the ``"spectral"`` dimension by name
    when ``axis=-1`` and attaches geographic and computational coordinates.
    """
    g = _ensure_grid(grid)
    c, lp, latp = _resolve_schmidt_from_attrs(coefficients, rstret, lon_p, lat_p)
    da = coefficients if is_dataarray(coefficients) else None
    arr = np.asarray(da.values if da is not None else coefficients)
    if arr.ndim == 0:
        raise ValueError("coefficients must have at least one dimension")

    if da is not None and axis == -1 and "spectral" in da.dims:
        ax = da.dims.index("spectral")
    else:
        ax = int(axis) + arr.ndim if int(axis) < 0 else int(axis)
    if ax < 0 or ax >= arr.ndim:
        raise ValueError("axis is out of bounds")

    moved = arr if ax == arr.ndim - 1 else np.moveaxis(arr, ax, -1)
    work_dtype = np.dtype(np.float32) if moved.dtype == np.float32 else np.dtype(np.float64)
    if moved.dtype != work_dtype or not moved.flags.c_contiguous:
        moved = np.ascontiguousarray(moved, dtype=work_dtype)
    lead_shape = moved.shape[:-1]
    coeff_count = moved.shape[-1]
    from .spectral import _max_gaussian_ntrunc

    trunc = _infer_ntrunc_from_nspec2(coeff_count) if ntrunc is None else int(ntrunc)
    max_trunc = _max_gaussian_ntrunc(g)
    if trunc < 0 or trunc > max_trunc:
        raise ValueError(f"ntrunc must be between 0 and {max_trunc}, got {trunc}")
    expected_spec = (trunc + 1) * (trunc + 2)
    if coeff_count != expected_spec:
        raise ValueError(f"coefficients have {coeff_count} values, T{trunc} expects {expected_spec}")

    p_pow = int(map_factor_power)
    if abs(p_pow) > 127:
        raise ValueError(f"map_factor_power out of range: {map_factor_power}")

    fn = _load_native_fn("schmidt_spectral_synthesis")
    out_flat = np.asarray(
        fn(
            moved,
            _native_pl(g),
            trunc,
            rstret=c,
            lon_p=lp,
            lat_p=latp,
            map_factor_power=p_pow,
        ),
        dtype=work_dtype,
    )
    hshape = _horizontal_shape(g)
    out_nd = out_flat.reshape(lead_shape + hshape)

    if da is None:
        return _move_horizontal_from_end(out_nd, hshape, (ax,), 1)

    return _build_schmidt_target_da(
        out_nd,
        template=da,
        orig_axes=(ax,),
        source_horizontal_ndim=1,
        target_grid=g,
        rstret=c,
        lon_p=lp,
        lat_p=latp,
        history_msg=f"schmidt_spectral_synthesis(grid={g.name}, ntrunc={trunc}, rstret={c}, lon_p={lp}, lat_p={latp})",
    )


@overload
def schmidt_spectral_regrid(
    values: xr.DataArray,
    *,
    source_grid: str | GaussianGrid,
    target_grid: str | GaussianGrid,
    src_rstret: float | None = None,
    src_lon_p: float | None = None,
    src_lat_p: float | None = None,
    tgt_rstret: float = 1.0,
    tgt_lon_p: float = 0.0,
    tgt_lat_p: float = 90.0,
    ntrunc: int | None = None,
    axis: int | tuple[int, ...] | None = None,
    missing_policy: str = "error",
) -> xr.DataArray: ...


@overload
def schmidt_spectral_regrid(
    values: np.ndarray[Any, Any],
    *,
    source_grid: str | GaussianGrid,
    target_grid: str | GaussianGrid,
    src_rstret: float | None = None,
    src_lon_p: float | None = None,
    src_lat_p: float | None = None,
    tgt_rstret: float = 1.0,
    tgt_lon_p: float = 0.0,
    tgt_lat_p: float = 90.0,
    ntrunc: int | None = None,
    axis: int | tuple[int, ...] | None = None,
    missing_policy: str = "error",
) -> np.ndarray[Any, Any]: ...


def schmidt_spectral_regrid(
    values: np.ndarray | xr.DataArray,
    *,
    source_grid: str | GaussianGrid,
    target_grid: str | GaussianGrid,
    src_rstret: float | None = None,
    src_lon_p: float | None = None,
    src_lat_p: float | None = None,
    tgt_rstret: float = 1.0,
    tgt_lon_p: float = 0.0,
    tgt_lat_p: float = 90.0,
    ntrunc: int | None = None,
    axis: int | tuple[int, ...] | None = None,
    missing_policy: str = "error",
) -> np.ndarray | xr.DataArray:
    """Regrid scalar field(s) spectrally between two arbitrary Schmidt Gaussian grids.

    Dispatches across four exact Pure-Rust tiers: identical Schmidt config
    (zero-overhead ``SpectralPlan``), shared pole with different ``rstret`` (1D
    ring Legendre + ``FTINV``), unstretched source (exact ``SO(3)`` Wigner-``D``
    rotation), and general tilted/stretched source-to-target (de-stretch to
    ``T_geo`` + Wigner-``D`` rotation or blocked 3-term Legendre evaluation).

    ``ntrunc=None`` defaults to ``min(src.n - 1, tgt.n - 1)`` when configurations
    match, or ``src.n - 1`` otherwise; explicit ``ntrunc`` is bounded by the
    Gaussian transform limit (``min(src_max, tgt_max)`` for identical configs,
    else ``src_max``). Preserves ``float32``/``float64`` precision and
    ``xarray.DataArray`` coordinates/history.
    """
    src_g = _ensure_grid(source_grid)
    tgt_g = _ensure_grid(target_grid)
    c1, lp1, latp1 = _resolve_schmidt_from_attrs(values, src_rstret, src_lon_p, src_lat_p)
    c2, lp2, latp2 = _validate_schmidt_params(tgt_rstret, tgt_lon_p, tgt_lat_p)

    from .spectral import _max_gaussian_ntrunc

    same_cfg = _is_same_schmidt(c1, lp1, latp1, c2, lp2, latp2)
    if ntrunc is None:
        trunc = min(src_g.n - 1, tgt_g.n - 1) if same_cfg else (src_g.n - 1)
    else:
        trunc = int(ntrunc)
        src_max = _max_gaussian_ntrunc(src_g)
        tgt_max = _max_gaussian_ntrunc(tgt_g)
        max_allowed = min(src_max, tgt_max) if same_cfg else src_max
        if trunc < 0 or trunc > max_allowed:
            raise ValueError(f"ntrunc must be between 0 and {max_allowed}, got {ntrunc}")

    flat, lead_shape, orig_axes, work_dtype, src_hshape, da = _prepare_grid_array(
        values, src_g, axis=axis, missing_policy=missing_policy
    )
    fn = _load_native_fn("schmidt_spectral_regrid")
    out_flat = np.asarray(
        fn(
            flat,
            _native_pl(src_g),
            _native_pl(tgt_g),
            trunc,
            src_rstret=c1,
            src_lon_p=lp1,
            src_lat_p=latp1,
            tgt_rstret=c2,
            tgt_lon_p=lp2,
            tgt_lat_p=latp2,
        ),
        dtype=work_dtype,
    )
    tgt_hshape = _horizontal_shape(tgt_g)
    out_nd = out_flat.reshape(lead_shape + tgt_hshape)

    if da is None:
        return _move_horizontal_from_end(out_nd, tgt_hshape, orig_axes, len(src_hshape))

    return _build_schmidt_target_da(
        out_nd,
        template=da,
        orig_axes=orig_axes,
        source_horizontal_ndim=len(src_hshape),
        target_grid=tgt_g,
        rstret=c2,
        lon_p=lp2,
        lat_p=latp2,
        history_msg=(
            f"schmidt_spectral_regrid({src_g.name}[c={c1},lon_p={lp1},lat_p={latp1}] -> "
            f"{tgt_g.name}[c={c2},lon_p={lp2},lat_p={latp2}], ntrunc={trunc})"
        ),
    )


@overload
def schmidt_spectral_regrid_vector(
    u: xr.DataArray,
    v: xr.DataArray,
    *,
    source_grid: str | GaussianGrid,
    target_grid: str | GaussianGrid,
    src_rstret: float | None = None,
    src_lon_p: float | None = None,
    src_lat_p: float | None = None,
    tgt_rstret: float = 1.0,
    tgt_lon_p: float = 0.0,
    tgt_lat_p: float = 90.0,
    src_frame: str = "geographic",
    tgt_frame: str = "geographic",
    ntrunc: int | None = None,
    axis: int | tuple[int, ...] | None = None,
    missing_policy: str = "error",
) -> tuple[xr.DataArray, xr.DataArray]: ...


@overload
def schmidt_spectral_regrid_vector(
    u: np.ndarray[Any, Any],
    v: np.ndarray[Any, Any],
    *,
    source_grid: str | GaussianGrid,
    target_grid: str | GaussianGrid,
    src_rstret: float | None = None,
    src_lon_p: float | None = None,
    src_lat_p: float | None = None,
    tgt_rstret: float = 1.0,
    tgt_lon_p: float = 0.0,
    tgt_lat_p: float = 90.0,
    src_frame: str = "geographic",
    tgt_frame: str = "geographic",
    ntrunc: int | None = None,
    axis: int | tuple[int, ...] | None = None,
    missing_policy: str = "error",
) -> tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]: ...


def schmidt_spectral_regrid_vector(
    u: np.ndarray | xr.DataArray,
    v: np.ndarray | xr.DataArray,
    *,
    source_grid: str | GaussianGrid,
    target_grid: str | GaussianGrid,
    src_rstret: float | None = None,
    src_lon_p: float | None = None,
    src_lat_p: float | None = None,
    tgt_rstret: float = 1.0,
    tgt_lon_p: float = 0.0,
    tgt_lat_p: float = 90.0,
    src_frame: str = "geographic",
    tgt_frame: str = "geographic",
    ntrunc: int | None = None,
    axis: int | tuple[int, ...] | None = None,
    missing_policy: str = "error",
) -> tuple[np.ndarray | xr.DataArray, np.ndarray | xr.DataArray]:
    """Regrid horizontal wind pair ``(u, v)`` spectrally between arbitrary Schmidt Gaussian grids.

    Converts ``(u, v)`` from ``src_frame`` (``"geographic"`` or
    ``"computational"``) into computational reduced winds ``(u'/M, v'/M)``,
    extracts spectral vorticity and divergence via ``UVTVD``, transfers spectra
    across the exact Schmidt geometry tiers described in
    :func:`schmidt_spectral_regrid` (including ``SO(3)`` Wigner-``D`` rotation),
    and reconstructs ``tgt_frame`` winds via ``VDTUV`` and conformal compass
    rotation. Preserves vorticity/divergence patterns and native
    ``float32``/``float64`` precision.
    """
    src_g = _ensure_grid(source_grid)
    tgt_g = _ensure_grid(target_grid)
    c1, lp1, latp1 = _resolve_schmidt_from_attrs(u, src_rstret, src_lon_p, src_lat_p)
    c2, lp2, latp2 = _validate_schmidt_params(tgt_rstret, tgt_lon_p, tgt_lat_p)

    from .spectral import _max_gaussian_ntrunc

    same_cfg = _is_same_schmidt(c1, lp1, latp1, c2, lp2, latp2)
    if ntrunc is None:
        trunc = min(src_g.n - 1, tgt_g.n - 1) if same_cfg else (src_g.n - 1)
    else:
        trunc = int(ntrunc)
        src_max = _max_gaussian_ntrunc(src_g)
        tgt_max = _max_gaussian_ntrunc(tgt_g)
        max_allowed = min(src_max, tgt_max) if same_cfg else src_max
        if trunc < 0 or trunc > max_allowed:
            raise ValueError(f"ntrunc must be between 0 and {max_allowed}, got {ntrunc}")

    u_flat, u_lead, u_axes, u_dt, u_hshape, u_da = _prepare_grid_array(
        u, src_g, axis=axis, missing_policy=missing_policy
    )
    v_flat, v_lead, v_axes, v_dt, _, v_da = _prepare_grid_array(
        v, src_g, axis=axis, missing_policy=missing_policy
    )
    if u_lead != v_lead or u_axes != v_axes:
        raise ValueError(f"u leading shape {u_lead} does not match v leading shape {v_lead}")
    work_dtype = np.dtype(np.float32) if (u_dt == np.float32 and v_dt == np.float32) else np.dtype(np.float64)
    if u_flat.dtype != work_dtype:
        u_flat = np.ascontiguousarray(u_flat, dtype=work_dtype)
    if v_flat.dtype != work_dtype:
        v_flat = np.ascontiguousarray(v_flat, dtype=work_dtype)

    fn = _load_native_fn("schmidt_spectral_regrid_vector")
    uo_flat, vo_flat = fn(
        u_flat,
        v_flat,
        _native_pl(src_g),
        _native_pl(tgt_g),
        trunc,
        src_rstret=c1,
        src_lon_p=lp1,
        src_lat_p=latp1,
        tgt_rstret=c2,
        tgt_lon_p=lp2,
        tgt_lat_p=latp2,
        src_frame=str(src_frame),
        tgt_frame=str(tgt_frame),
    )

    tgt_hshape = _horizontal_shape(tgt_g)
    uo_nd = np.asarray(uo_flat, dtype=work_dtype).reshape(u_lead + tgt_hshape)
    vo_nd = np.asarray(vo_flat, dtype=work_dtype).reshape(u_lead + tgt_hshape)

    if u_da is None or v_da is None:
        return (
            _move_horizontal_from_end(uo_nd, tgt_hshape, u_axes, len(u_hshape)),
            _move_horizontal_from_end(vo_nd, tgt_hshape, v_axes, len(u_hshape)),
        )

    hist = (
        f"schmidt_spectral_regrid_vector({src_g.name}[c={c1},lon_p={lp1},lat_p={latp1}] -> "
        f"{tgt_g.name}[c={c2},lon_p={lp2},lat_p={latp2}], ntrunc={trunc}, "
        f"src_frame={src_frame}, tgt_frame={tgt_frame})"
    )
    return (
        _build_schmidt_target_da(
            uo_nd,
            template=u_da,
            orig_axes=u_axes,
            source_horizontal_ndim=len(u_hshape),
            target_grid=tgt_g,
            rstret=c2,
            lon_p=lp2,
            lat_p=latp2,
            history_msg=hist,
        ),
        _build_schmidt_target_da(
            vo_nd,
            template=v_da,
            orig_axes=v_axes,
            source_horizontal_ndim=len(u_hshape),
            target_grid=tgt_g,
            rstret=c2,
            lon_p=lp2,
            lat_p=latp2,
            history_msg=hist,
        ),
    )


__all__ = [
    "schmidt_coordinates",
    "schmidt_map_factor",
    "schmidt_rotate_winds",
    "schmidt_spectral_fit",
    "schmidt_spectral_regrid",
    "schmidt_spectral_regrid_vector",
    "schmidt_spectral_synthesis",
]
