"""3D OpenIFS Semi-Lagrangian point and trajectory interpolation (LAITLI / LAITLIF / LAITRI / LAITRIQM3D / LAITVSPCQM / LAITRI_WENO)."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, cast, overload

import numpy as np

from .._resource_budget import scoped_threads
from .._xarray_compat import import_xarray, is_dask_array, is_dataarray, is_dataset
from ..grids import (
    GaussianGrid,
    RegularLatLonGrid,
    _gaussian_latitudes_ecmwf_ro,
    _native_pl_i32,
    _regular_latlon_axes_ro,
    classic_reduced_grid_from_pl,
    infer_grid_from_attrs,
    parse_grid,
)
from ..metadata import append_history, clear_grid_grib_attrs
from ..native import add_native_runtime_dir
from ._common import (
    normalize_surface_pressure_to_pa,
    pressure_array_in_pa,
    pressure_coord_in_pa,
    pressure_unit_scale_to_pa,
)
from ._hybrid import (
    _HYBRID_DIM_CANDIDATES,
    _dataset_has_hybrid_coeffs,
    _find_hybrid_dim,
    _find_surface_pressure_in_dataset,
    _hybrid_aux_var_names,
    _is_cf_hybrid_coord,
    _is_lnsp_dataarray,
    _parse_hybrid_coeffs,
    _resolve_hybrid_coeffs_from_context,
)
from ._stream_dispatch import resolve_leading_chunks_arg
from .column_integral import (
    _auto_lead_chunks_for_budget,
    _budget_ctx,
    _leading_chunk_selections,
    _resolve_col_batch_size,
)

if TYPE_CHECKING:
    import xarray as xr
    from xarray import DataArray as _XrDataArray

    from .._resource_budget import PlannerPolicy, ResourceBudget
    from .._types import ArrayLike, ChunkMapping, FieldLike, GridLike, NumpyArray

_NATIVE_SL3D_CACHE: dict[str, Any] = {}

_PRESSURE_DIM_NAMES = frozenset({"isobaricInPa", "isobaricInhPa", "plev", "pressure", "level", "z"})
_VERTICAL_DIM_CANDIDATES = (
    *_HYBRID_DIM_CANDIDATES,
    "isobaricInPa",
    "isobaricInhPa",
    "plev",
    "pressure",
    "z",
)
_LAT_DIM_CANDIDATES = ("latitude", "lat", "y")
_LON_DIM_CANDIDATES = ("longitude", "lon", "x")
_PACKED_DIM_CANDIDATES = ("values", "ncol", "ncells", "cell", "points")
_NON_VERTICAL_BATCH_DIMS = frozenset(
    {
        "time",
        "step",
        "valid_time",
        "number",
        "member",
        "ensemble",
        "realization",
        "forecast_reference_time",
        "forecast_period",
        "batch",
        "sample",
    }
)

_VALID_METHODS: dict[str, tuple[str, str | None]] = {
    "linear": ("linear", None),
    "trilinear": ("linear", None),
    "laitli": ("linear", "compact"),
    "laitlif": ("linear", "compact"),
    "cubic": ("cubic", "full"),
    "tricubic": ("cubic", "full"),
    "laitri": ("laitri", "compact"),
    "cubic_qm": ("cubic_qm", "full"),
    "tricubic_qm": ("cubic_qm", "full"),
    "qm3d": ("cubic_qm", "full"),
    "laitriqm3d": ("laitriqm3d", "compact"),
    "vspcqm": ("vspcqm", "full"),
    "spline_qm": ("vspcqm", "full"),
    "laitvspcqm": ("laitvspcqm", "compact"),
    "weno": ("weno", "full"),
    "weno3d": ("weno", "full"),
    "laitri_weno": ("laitri_weno", "compact"),
}

_VALID_BOUNDS: dict[str, str] = {
    "clamp": "clamp",
    "clip": "clamp",
    "extrapolate": "extrapolate",
    "extrap": "extrapolate",
    "nan": "nan",
    "mask": "nan",
}
_QM_METHODS = frozenset({"cubic_qm", "laitriqm3d", "vspcqm", "laitvspcqm", "weno", "laitri_weno"})


def _native_sl3d(name: str):
    cached = _NATIVE_SL3D_CACHE.get(name)
    if cached is not None:
        return cached
    add_native_runtime_dir()
    from .. import _vertical_native

    fn = getattr(_vertical_native, name, None)
    if fn is None:
        from .. import _fullpos_rs

        fn = getattr(_fullpos_rs, name)
    _NATIVE_SL3D_CACHE[name] = fn
    return fn


def _normalize_method(method: str, stencil: str | None = None) -> tuple[str, str | None]:
    key = str(method).strip().lower().replace("-", "_")
    resolved = _VALID_METHODS.get(key)
    if resolved is None:
        raise ValueError(
            "method must be one of 'linear', 'cubic', 'cubic_qm', 'vspcqm', or 'weno'; "
            f"got {method!r}"
        )
    if stencil is None:
        return resolved
    st_key = str(stencil).strip().lower().replace("-", "_")
    if st_key not in {"full", "full64", "64", "tensor", "compact", "compact32", "32", "56", "openifs"}:
        raise ValueError(f"stencil must be 'full' or 'compact', got {stencil!r}")
    return resolved[0], st_key


def _normalize_bounds(bounds: str) -> str:
    key = str(bounds).strip().lower().replace("-", "_")
    resolved = _VALID_BOUNDS.get(key)
    if resolved is None:
        raise ValueError(f"bounds must be 'clamp', 'extrapolate', or 'nan'; got {bounds!r}")
    return resolved


def _normalize_vertical_coord(vertical_coord: str) -> str:
    key = str(vertical_coord).strip().lower().replace("-", "_")
    if key in {"auto"}:
        return "auto"
    if key in {"pressure", "p", "isobaric"}:
        return "pressure"
    if key in {"hybrid", "model_level", "sigma_pressure", "eta"}:
        return "hybrid"
    raise ValueError(
        f"vertical_coord must be 'auto', 'pressure', or 'hybrid'; got {vertical_coord!r}"
    )


def _find_first_dim(dims: tuple[str, ...], candidates: tuple[str, ...]) -> str | None:
    for c in candidates:
        if c in dims:
            return c
    return None


def _prepare_regular_axis_meta(
    lats_deg: np.ndarray,
    lons_deg: np.ndarray,
) -> tuple[bool, bool, bool, np.ndarray, float, np.ndarray, int, int]:
    lats = np.asarray(lats_deg, dtype=np.float64).reshape(-1)
    lons = np.asarray(lons_deg, dtype=np.float64).reshape(-1)
    if lats.size < 1 or lons.size < 1:
        raise ValueError("source latitudes and longitudes must be non-empty")

    lat_reversed = False
    if lats.size >= 2:
        diffs = np.diff(lats)
        if np.all(diffs > 0.0):
            lat_reversed = True
        elif not np.all(diffs < 0.0):
            raise ValueError("source latitudes must be strictly monotonic")

    flip_lon = False
    if lons.size >= 2 and lons[1] < lons[0]:
        flip_lon = True
        lons = lons[::-1]

    drop_seam = False
    if lons.size >= 3 and np.isclose(abs(lons[-1] - lons[0]), 360.0, rtol=0.0, atol=1.0e-5):
        drop_seam = True
        lons = lons[:-1]

    if lons.size >= 2:
        expected_step = 360.0 / float(lons.size)
        if not np.allclose(np.diff(lons), expected_step, rtol=1.0e-4, atol=1.0e-4):
            raise ValueError("regular source longitudes must be uniformly spaced over 360 degrees")

    lon0_deg = float(lons[0])
    if abs(lon0_deg) <= 1.0e-12:
        lon0_deg = 0.0
    lon0_rad = math.radians(lon0_deg)
    src_lats_rad = np.ascontiguousarray(np.deg2rad(lats), dtype=np.float64)
    nloen_i32 = np.full(lats.size, lons.size, dtype=np.int32)
    return lat_reversed, flip_lon, drop_seam, src_lats_rad, lon0_rad, nloen_i32, int(lats.size), int(lons.size)


def _prepare_grid_meta(
    *,
    source_grid,
    source_lats,
    source_lons,
    source_pl,
    reference_da: xr.DataArray | None,
    horiz_dims: tuple[str, ...] | None,
) -> tuple[bool, bool, bool, bool, np.ndarray, float, np.ndarray]:
    """Return `(is_packed, lat_reversed, flip_lon, drop_seam, src_lats_rad, lon0_rad, nloen_i32)`."""
    if source_lats is not None or source_lons is not None:
        if source_lats is None or source_lons is None:
            raise ValueError("pass both source_lats and source_lons for custom regular grids")
        lat_rev, flip_lon, drop_seam, src_lats_rad, lon0_rad, nloen_i32, _, _ = (
            _prepare_regular_axis_meta(
                np.asarray(source_lats, dtype=np.float64),
                np.asarray(source_lons, dtype=np.float64),
            )
        )
        return False, lat_rev, flip_lon, drop_seam, src_lats_rad, lon0_rad, nloen_i32

    parsed: Any = None
    if source_grid is not None:
        if (
            isinstance(source_grid, str)
            and source_grid.strip().upper().startswith("N")
            and source_pl is not None
        ):
            n = int(source_grid.strip()[1:])
            parsed = classic_reduced_grid_from_pl(n, source_pl)
        else:
            parsed = parse_grid(source_grid)
    elif reference_da is not None:
        # Try GRIB attrs first if reduced/regular Gaussian metadata is present.
        attrs = reference_da.attrs
        grib_type = str(attrs.get("GRIB_gridType", attrs.get("gridType", ""))).strip()
        if grib_type or "GRIB_pl" in attrs or "GRIB_N" in attrs:
            parsed = infer_grid_from_attrs(attrs)
            if isinstance(parsed, str):
                parsed = parse_grid(parsed)
        elif horiz_dims is not None and len(horiz_dims) == 2:
            lat_dim, lon_dim = horiz_dims
            if lat_dim in reference_da.coords and lon_dim in reference_da.coords:
                lat_vals = np.asarray(reference_da.coords[lat_dim].values, dtype=np.float64)
                lon_vals = np.asarray(reference_da.coords[lon_dim].values, dtype=np.float64)
                lat_rev, flip_lon, drop_seam, src_lats_rad, lon0_rad, nloen_i32, _, _ = (
                    _prepare_regular_axis_meta(lat_vals, lon_vals)
                )
                return False, lat_rev, flip_lon, drop_seam, src_lats_rad, lon0_rad, nloen_i32

    if parsed is None:
        raise ValueError(
            "source_grid (or source_lats/source_lons, or GRIB/coordinate metadata on xarray input) is required"
        )

    if isinstance(parsed, RegularLatLonGrid):
        if parsed.is_irregular_ll:
            raise ValueError(
                "3D Semi-Lagrangian interpolation supports Gaussian (F*/N*/O*) and regular lat-lon (LL*) grids, got irregular_ll"
            )
        lats_deg, lons_deg = _regular_latlon_axes_ro(parsed)
        if reference_da is not None and horiz_dims is not None and len(horiz_dims) == 2:
            lat_dim, lon_dim = horiz_dims
            if lat_dim in reference_da.coords:
                coord_lats = np.asarray(reference_da.coords[lat_dim].values, dtype=np.float64)
                if coord_lats.size == parsed.nlat:
                    lats_deg = coord_lats
            if lon_dim in reference_da.coords:
                coord_lons = np.asarray(reference_da.coords[lon_dim].values, dtype=np.float64)
                if coord_lons.size in (parsed.nlon, parsed.nlon + 1):
                    lons_deg = coord_lons
        lat_rev, flip_lon, drop_seam, src_lats_rad, lon0_rad, nloen_i32, _, _ = (
            _prepare_regular_axis_meta(lats_deg, lons_deg)
        )
        return False, lat_rev, flip_lon, drop_seam, src_lats_rad, lon0_rad, nloen_i32

    if isinstance(parsed, GaussianGrid):
        lats_deg = _gaussian_latitudes_ecmwf_ro(parsed.nlat)
        lat_rev = False
        flip_lon = False
        drop_seam = False
        lon0_rad = 0.0
        if not parsed.is_reduced and reference_da is not None and horiz_dims is not None and len(horiz_dims) == 2:
            lat_dim, lon_dim = horiz_dims
            if lat_dim in reference_da.coords:
                coord_lats = np.asarray(reference_da.coords[lat_dim].values, dtype=np.float64)
                if coord_lats.size == parsed.nlat and coord_lats.size >= 2 and coord_lats[1] > coord_lats[0]:
                    lat_rev = True
                    lats_deg = coord_lats
            if lon_dim in reference_da.coords:
                coord_lons = np.asarray(reference_da.coords[lon_dim].values, dtype=np.float64)
                if coord_lons.size >= 2:
                    if coord_lons[1] < coord_lons[0]:
                        flip_lon = True
                        coord_lons = coord_lons[::-1]
                    if coord_lons.size >= 3 and np.isclose(
                        abs(coord_lons[-1] - coord_lons[0]), 360.0, rtol=0.0, atol=1.0e-5
                    ):
                        drop_seam = True
                        coord_lons = coord_lons[:-1]
                    lon0_deg = float(coord_lons[0])
                    if abs(lon0_deg) > 1.0e-12:
                        lon0_rad = math.radians(lon0_deg)
        src_lats_rad = np.ascontiguousarray(np.deg2rad(lats_deg), dtype=np.float64)
        nloen_i32 = _native_pl_i32(parsed)
        return parsed.is_reduced, lat_rev, flip_lon, drop_seam, src_lats_rad, lon0_rad, nloen_i32

    raise ValueError(
        f"3D Semi-Lagrangian interpolation supports Gaussian (F*/N*/O*) and regular lat-lon (LL*) grids, got {type(parsed).__name__}"
    )


def _apply_lon_slice_if_needed(arr: np.ndarray, flip_lon: bool, drop_seam: bool) -> np.ndarray:
    if flip_lon:
        arr = arr[..., ::-1]
    if drop_seam:
        arr = arr[..., :-1]
    return arr


def _find_horizontal_dims(
    da: xr.DataArray,
    *,
    is_packed_hint: bool | None = None,
) -> tuple[str, ...]:
    dims = tuple(str(d) for d in da.dims)
    lat_dim = _find_first_dim(dims, _LAT_DIM_CANDIDATES)
    lon_dim = _find_first_dim(dims, _LON_DIM_CANDIDATES)
    packed_dim = _find_first_dim(dims, _PACKED_DIM_CANDIDATES)

    if is_packed_hint is True and packed_dim is not None:
        return (packed_dim,)
    if is_packed_hint is False and lat_dim is not None and lon_dim is not None:
        return (lat_dim, lon_dim)
    if lat_dim is not None and lon_dim is not None:
        return (lat_dim, lon_dim)
    if packed_dim is not None:
        return (packed_dim,)
    raise ValueError(
        f"cannot infer horizontal dimensions from DataArray dims {dims}; expected ('latitude', 'longitude') or ('values',)"
    )


def _find_labeled_dims(
    da: xr.DataArray,
    *,
    is_packed_hint: bool | None = None,
) -> tuple[tuple[str, ...], str, tuple[str, ...]]:
    """Return `(batch_dims, vert_dim, horiz_dims)` for an xarray DataArray."""
    dims = tuple(str(d) for d in da.dims)
    horiz_dims = _find_horizontal_dims(da, is_packed_hint=is_packed_hint)

    vert_dim = _find_first_dim(
        tuple(d for d in dims if d not in horiz_dims),
        _VERTICAL_DIM_CANDIDATES,
    )
    if vert_dim is None:
        remaining = [
            d
            for d in dims
            if d not in horiz_dims and str(d).lower() not in _NON_VERTICAL_BATCH_DIMS
        ]
        if not remaining:
            raise ValueError(f"cannot infer vertical dimension from DataArray dims {dims}")
        vert_dim = remaining[-1]

    batch_dims = tuple(d for d in dims if d != vert_dim and d not in horiz_dims)
    return batch_dims, vert_dim, horiz_dims


def _resolve_da_labeled_dims(
    da: xr.DataArray,
    *,
    is_packed_hint: bool | None,
    two_dimensional: bool,
) -> tuple[xr.DataArray, tuple[str, ...], str, tuple[str, ...], bool]:
    try:
        batch_dims, vert_dim, horiz_dims = _find_labeled_dims(da, is_packed_hint=is_packed_hint)
        return da, batch_dims, vert_dim, horiz_dims, False
    except ValueError:
        if not two_dimensional:
            raise
        _ = _find_horizontal_dims(da, is_packed_hint=is_packed_hint)
        promoted = da.expand_dims({"_sl3d_level": [0.0]})
        batch_dims, vert_dim, horiz_dims = _find_labeled_dims(
            promoted, is_packed_hint=is_packed_hint
        )
        return promoted, batch_dims, vert_dim, horiz_dims, True


def _select_dataset_3d_vars(
    ds: xr.Dataset,
    variables,
    *,
    is_packed_hint: bool | None = None,
    two_dimensional: bool = False,
) -> list[str]:
    """Select 3D/4D vertical-coordinate (or 2D surface when ``two_dimensional=True``) variables."""
    skip_vars = _hybrid_aux_var_names(ds)
    if variables is not None:
        selected = [str(v) for v in variables]
        missing = [v for v in selected if v not in ds.data_vars]
        if missing:
            raise KeyError(f"variables not found in Dataset: {missing}")
        if not selected:
            raise ValueError("variables must not be empty")
        return selected

    parsed_dims: list[tuple[str, str]] = []
    horiz_only: list[str] = []
    for name, da in ds.data_vars.items():
        if name in skip_vars:
            continue
        if da.ndim >= 2:
            try:
                _, v_dim, _ = _find_labeled_dims(da, is_packed_hint=is_packed_hint)
                parsed_dims.append((str(name), v_dim))
                continue
            except ValueError:
                pass
        if two_dimensional:
            try:
                _find_horizontal_dims(da, is_packed_hint=is_packed_hint)
                horiz_only.append(str(name))
            except ValueError:
                pass

    if not parsed_dims:
        if two_dimensional and horiz_only:
            return horiz_only
        raise ValueError("no 3D variables found to interpolate in Dataset")

    # Prefer variables sharing an explicit canonical vertical dimension if any exist.
    known_v = next((v for _, v in parsed_dims if v in _VERTICAL_DIM_CANDIDATES), None)
    if known_v is not None:
        selected = [name for name, v in parsed_dims if v == known_v]
    else:
        ref_v = parsed_dims[0][1]
        selected = [name for name, v in parsed_dims if v == ref_v]
    return selected


def _resolve_vertical_spec(
    *,
    vertical_coord: str,
    levels,
    ak,
    bk,
    sp,
    hybrid_coefficients,
    surface_pressure,
    vert_dim: str | None,
    reference_da: xr.DataArray | None,
    dataset: xr.Dataset | None,
):
    vc = _normalize_vertical_coord(vertical_coord)
    has_ab = ak is not None or bk is not None or hybrid_coefficients is not None
    has_sp = sp is not None or surface_pressure is not None
    if levels is not None and has_ab:
        raise ValueError("specify either pressure `levels` or hybrid `(ak, bk)`, not both")

    if vc == "auto":
        if has_ab or has_sp:
            vc = "hybrid"
        elif levels is not None:
            vc = "pressure"
        elif reference_da is not None and vert_dim is not None:
            coord_obj = reference_da.coords.get(vert_dim) if vert_dim in reference_da.coords else None
            is_explicit_hybrid_dim = vert_dim in {"hybrid", "model_level", "ml", "eta"} or (
                coord_obj is not None and _is_cf_hybrid_coord(coord_obj)
            )
            has_hybrid_ctx = "GRIB_pv" in reference_da.attrs or (
                dataset is not None
                and _find_hybrid_dim(reference_da) == vert_dim
                and (
                    _dataset_has_hybrid_coeffs(dataset)
                    or _find_surface_pressure_in_dataset(dataset, vertical_dim=vert_dim) is not None
                )
            )
            if is_explicit_hybrid_dim or has_hybrid_ctx:
                vc = "hybrid"
            elif vert_dim in _PRESSURE_DIM_NAMES or vert_dim in reference_da.coords:
                vc = "pressure"
            else:
                raise ValueError(
                    "could not infer vertical_coord='pressure' or 'hybrid'; pass levels=... or ak/bk/sp explicitly"
                )
        else:
            raise ValueError(
                "could not infer vertical_coord; pass levels=... (pressure) or ak=..., bk=..., sp=... (hybrid)"
            )

    if vc == "pressure":
        if levels is not None:
            lev_arr = pressure_array_in_pa(levels, ravel=True)
        elif reference_da is not None and vert_dim is not None and vert_dim in reference_da.coords:
            lev_arr = pressure_coord_in_pa(reference_da.coords[vert_dim], vert_dim)
        else:
            raise ValueError("pressure vertical coordinate requires `levels`")
        return "pressure", lev_arr, None, None, None

    # Hybrid mode
    expected_half = None if reference_da is None or vert_dim is None else reference_da.sizes[vert_dim] + 1
    if hybrid_coefficients is not None:
        if ak is not None or bk is not None:
            raise ValueError("pass either (ak, bk) or hybrid_coefficients, not both")
        ak_arr, bk_arr = _parse_hybrid_coeffs(
            hybrid_coefficients, min_len=1, allow_path=False, expected_half_levels=expected_half
        )
    elif ak is not None or bk is not None:
        if ak is None or bk is None:
            raise ValueError("both ak and bk must be provided for hybrid coordinates")
        ak_arr = np.asarray(ak, dtype=np.float64).reshape(-1)
        bk_arr = np.asarray(bk, dtype=np.float64).reshape(-1)
    else:
        resolved = _resolve_hybrid_coeffs_from_context(
            reference_da,
            dataset=dataset,
            expected_half_levels=expected_half,
        )
        if resolved is None:
            raise ValueError("hybrid vertical coordinate requires ak and bk (or hybrid_coefficients / GRIB_pv / CF formula_terms)")
        ak_arr, bk_arr = resolved

    sp_obj = sp if sp is not None else surface_pressure
    if sp_obj is None and dataset is not None:
        sp_obj = _find_surface_pressure_in_dataset(dataset, vertical_dim=vert_dim)
    if sp_obj is None:
        raise ValueError("hybrid vertical coordinate requires surface pressure `sp`")

    if is_dataarray(sp_obj):
        is_lnsp = _is_lnsp_dataarray(sp_obj)
        sp_vals = None
        sp_dims = sp_obj.dims
    else:
        is_lnsp = False
        sp_vals = np.asarray(sp_obj)
        sp_dims = None
    return "hybrid", None, ak_arr, bk_arr, (sp_vals, sp_dims, sp_obj, is_lnsp)


def _align_sp_array(
    sp_info: tuple[np.ndarray | None, tuple[str, ...] | None, Any, bool],
    *,
    batch_dims: tuple[str, ...],
    batch_shape: tuple[int, ...],
    horiz_dims: tuple[str, ...],
    flip_lon: bool,
    drop_seam: bool,
    selection: Mapping[str, slice] | None = None,
) -> np.ndarray:
    sp_vals, sp_dims, sp_obj, is_lnsp = sp_info
    if sp_dims is not None:
        sub_obj = (
            sp_obj.isel({d: s for d, s in selection.items() if d in sp_obj.dims})
            if (is_dataarray(sp_obj) and selection)
            else sp_obj
        )
        expected_sp_order = batch_dims + horiz_dims
        if set(sp_dims) == set(horiz_dims):
            arr = sub_obj.transpose(*horiz_dims).values
        elif set(sp_dims) == set(expected_sp_order):
            arr = sub_obj.transpose(*expected_sp_order).values
        elif set(horiz_dims).issubset(sp_dims) and set(sp_dims).issubset(expected_sp_order):
            ordered = tuple(d for d in expected_sp_order if d in sp_dims)
            arr_ordered = sub_obj.transpose(*ordered).values
            horiz_shape = tuple(sub_obj.sizes[d] for d in horiz_dims)
            expand_shape = tuple(
                batch_shape[i] if batch_dims[i] in sp_dims else 1 for i in range(len(batch_dims))
            ) + horiz_shape
            arr = np.broadcast_to(arr_ordered.reshape(expand_shape), batch_shape + horiz_shape)
        else:
            arr = sub_obj.values
        sp_vals = np.exp(arr) if is_lnsp else np.asarray(arr)
        if not is_lnsp:
            scale = pressure_unit_scale_to_pa(getattr(sp_obj, "attrs", {}).get("units"))
            if scale is not None and scale != 1.0:
                scale_dt = np.float32 if sp_vals.dtype == np.float32 else np.float64
                sp_vals = sp_vals * np.asarray(scale, dtype=scale_dt)
        if len(batch_dims) > 1 and sp_vals.ndim > len(horiz_dims):
            sp_vals = sp_vals.reshape((_prod(batch_shape),) + sp_vals.shape[len(batch_dims) :])
    assert sp_vals is not None
    return _apply_lon_slice_if_needed(sp_vals, flip_lon, drop_seam)


def _broadcast_query_coords(lat, lon, level) -> tuple[tuple[int, ...], np.ndarray, np.ndarray, np.ndarray]:
    lat_raw = lat.values if is_dataarray(lat) else np.asarray(lat)
    lon_raw = lon.values if is_dataarray(lon) else np.asarray(lon)
    lev_raw = level.values if is_dataarray(level) else np.asarray(level)

    lat_b, lon_b, lev_b = np.broadcast_arrays(
        np.asarray(lat_raw, dtype=np.float64),
        np.asarray(lon_raw, dtype=np.float64),
        np.asarray(lev_raw, dtype=np.float64),
    )
    q_shape = lat_b.shape
    lat_rad = np.ascontiguousarray(np.deg2rad(lat_b.reshape(-1)), dtype=np.float64)
    lon_rad = np.ascontiguousarray(np.deg2rad(lon_b.reshape(-1)), dtype=np.float64)
    lev_flat = np.ascontiguousarray(lev_b.reshape(-1), dtype=np.float64)
    return q_shape, lat_rad, lon_rad, lev_flat


def _prod(shape: tuple[int, ...]) -> int:
    out = 1
    for s in shape:
        out *= int(s)
    return out


def _strip_spatial_grid_attrs(attrs: Mapping[str, Any]) -> dict[str, Any]:
    cleaned = clear_grid_grib_attrs(attrs)
    for k in (
        "GRIB_Ni",
        "GRIB_Nj",
        "GRIB_Nx",
        "GRIB_Ny",
        "GRIB_iDirectionIncrementInDegrees",
        "GRIB_jDirectionIncrementInDegrees",
        "GRIB_latitudeOfFirstGridPointInDegrees",
        "GRIB_latitudeOfLastGridPointInDegrees",
        "GRIB_longitudeOfFirstGridPointInDegrees",
        "GRIB_longitudeOfLastGridPointInDegrees",
        "GRIB_iScansNegatively",
        "GRIB_jScansPositively",
        "GRIB_pv",
        "GRIB_NV",
        "GRIB_typeOfLevel",
    ):
        cleaned.pop(k, None)
    return cleaned


def _build_query_coords(
    lat,
    lon,
    level,
    q_shape: tuple[int, ...],
    *,
    default_dims: tuple[str, ...],
    include_point_coords: bool = True,
) -> tuple[tuple[str, ...], dict[str, Any]]:
    template = lat if is_dataarray(lat) else (lon if is_dataarray(lon) else (level if is_dataarray(level) else None))
    if template is not None and template.shape == q_shape:
        q_dims = tuple(str(d) for d in template.dims)
        coords: dict[str, Any] = {}
        for cname, cval in template.coords.items():
            if all(d in q_dims for d in cval.dims):
                coords[str(cname)] = (cval.dims, cval.values, dict(cval.attrs))
    else:
        q_dims = default_dims
        coords = {}

    if include_point_coords and len(q_dims) > 0:
        lat_vals = np.broadcast_to(
            lat.values if is_dataarray(lat) else np.asarray(lat, dtype=np.float64), q_shape
        )
        lon_vals = np.broadcast_to(
            lon.values if is_dataarray(lon) else np.asarray(lon, dtype=np.float64), q_shape
        )
        lev_vals = np.broadcast_to(
            level.values if is_dataarray(level) else np.asarray(level, dtype=np.float64), q_shape
        )
        if "latitude" not in coords and "latitude" not in q_dims:
            coords["latitude"] = (
                q_dims,
                np.asarray(lat_vals, dtype=np.float64),
                {"standard_name": "latitude", "units": "degrees_north"},
            )
        if "longitude" not in coords and "longitude" not in q_dims:
            coords["longitude"] = (
                q_dims,
                np.asarray(lon_vals, dtype=np.float64),
                {"standard_name": "longitude", "units": "degrees_east"},
            )
        if "level" not in coords and "level" not in q_dims:
            coords["level"] = (
                q_dims,
                np.asarray(lev_vals, dtype=np.float64),
                {"long_name": "vertical coordinate"},
            )
    return q_dims, coords


def _resolve_sl3d_batches(
    ref_da: Any,
    *,
    batch_dims: tuple[str, ...],
    vert_dim: str,
    horiz_dims: tuple[str, ...],
    chunks: Any,
    chunk_size: int | None,
    n_fields: int,
    q_size: int,
) -> tuple[list[dict[str, slice]], int]:
    selections: list[dict[str, slice]] = [{}]
    exclude_dims = (vert_dim, *horiz_dims)
    explicit_chunks = resolve_leading_chunks_arg(
        chunks,
        ref_da.dims,
        vdim=vert_dim,
        exclude_dims=horiz_dims,
        label="input",
    )
    if batch_dims:
        lead_chunks = _auto_lead_chunks_for_budget(
            ref_da,
            vdim=vert_dim,
            n_3d_fields=n_fields,
            include_output_3d=False,
            name="interpolate_3d_points",
            explicit_chunks=explicit_chunks,
            exclude_dims=exclude_dims,
        )
        if lead_chunks:
            selections = list(_leading_chunk_selections(ref_da, vertical_dim=vert_dim, chunks=lead_chunks))

    q_explicit = int(chunk_size) if chunk_size is not None and int(chunk_size) > 0 else None
    itemsize = np.dtype(ref_da.dtype).itemsize if hasattr(ref_da, "dtype") else 8
    nlev = int(ref_da.sizes[vert_dim])
    q_batch = _resolve_col_batch_size(
        q_size,
        max(1, nlev),
        itemsize,
        name="interpolate_3d_points",
        n_fields=n_fields,
        scratch_per_col_level=32,
        explicit_batch=q_explicit,
    )
    return selections, max(1, q_batch)


def _normalize_vetah(vetah) -> np.ndarray | None:
    if vetah is None:
        return None
    raw = vetah.values if is_dataarray(vetah) else vetah
    arr = np.asarray(raw, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError(f"vetah must be a 1D array of half-level coordinates, got shape {arr.shape}")
    return np.ascontiguousarray(arr, dtype=np.float64)


@dataclass(frozen=True, slots=True)
class _Sl3dTargetArgs:
    lat: Any
    lon: Any
    level: Any
    q_shape: tuple[int, ...]
    moved_q_shape: tuple[int, ...]
    v_axis: int | None
    nlev_out: int | None
    conserve_vertical: bool
    vetah_arr: np.ndarray | None
    qlat_rad: np.ndarray
    qlon_rad: np.ndarray
    qlev_flat: np.ndarray
    comad: bool
    comad_horiz: bool
    comad_vert: bool
    stddis_u: np.ndarray | None
    stddis_v: np.ndarray | None
    stddis_w: np.ndarray | None
    add: bool
    out: Any
    two_dimensional: bool
    source_grid: Any
    levels: Any
    ak: Any
    bk: Any
    sp: Any
    method: str
    stencil: str | None
    vertical_coord: str
    log_p: bool
    bounds: str
    source_lats: Any
    source_lons: Any
    source_pl: Any
    hybrid_coefficients: Any
    surface_pressure: Any
    chunks: Any = None
    chunk_size: int | None = None
    keep_attrs: bool = True
    has_query_level: bool = True

    def native_tail(
        self, batched: bool, su: np.ndarray | None, sv: np.ndarray | None, sw: np.ndarray | None
    ) -> tuple[Any, ...]:
        return (
            self.method,
            self.log_p,
            self.bounds,
            batched,
            self.stencil,
            self.conserve_vertical,
            self.vetah_arr,
            self.nlev_out,
            self.comad,
            self.comad_horiz,
            self.comad_vert,
            su,
            sv,
            sw,
            None,
            False,
            False,
        )


def _sl3d_budget_ctx(
    max_mem: int | float | str | None = None,
    *,
    budget: Any = None,
    policy: Any = None,
):
    if max_mem is None and budget is None and policy is None:
        return _budget_ctx(None)
    if budget is None and policy is None:
        return _budget_ctx(max_mem)
    from .._resource_budget import resource_budget

    return resource_budget(budget, max_mem=max_mem, policy=policy)


def _prepare_comad_input(val: Any, q_shape: tuple[int, ...], name: str) -> np.ndarray | None:
    if val is None:
        return None
    if not is_dataarray(val) and np.ndim(val) == 0:
        return np.array([float(val)], dtype=np.float64)
    raw = val.values if is_dataarray(val) else np.asarray(val)
    try:
        b = np.broadcast_to(np.asarray(raw, dtype=np.float64), q_shape)
    except ValueError as exc:
        raise ValueError(
            f"{name} shape {np.shape(raw)} cannot broadcast to query shape {q_shape}"
        ) from exc
    return np.ascontiguousarray(b, dtype=np.float64)


def _resolve_vertical_query_axis(
    lat,
    lon,
    level,
    q_shape: tuple[int, ...],
    *,
    exclude_axis: int | None = None,
) -> int | None:
    rem_axes = [ax for ax in range(len(q_shape)) if ax != exclude_axis]
    if not rem_axes:
        return None
    if is_dataarray(level) and level.ndim == len(q_shape):
        v_dim = _find_first_dim(
            tuple(str(level.dims[ax]) for ax in rem_axes),
            ("nlev_out", "level", *_VERTICAL_DIM_CANDIDATES),
        )
        if v_dim is not None:
            return level.dims.index(v_dim)
    lat_raw = lat.values if is_dataarray(lat) else np.asarray(lat)
    lon_raw = lon.values if is_dataarray(lon) else np.asarray(lon)
    lev_raw = level.values if is_dataarray(level) else np.asarray(level)
    ndim = len(q_shape)
    lat_pad = (1,) * (ndim - np.ndim(lat_raw)) + np.shape(lat_raw)
    lon_pad = (1,) * (ndim - np.ndim(lon_raw)) + np.shape(lon_raw)
    lev_pad = (1,) * (ndim - np.ndim(lev_raw)) + np.shape(lev_raw)
    vert_axes = [
        ax
        for ax in rem_axes
        if lat_pad[ax] == 1 and lon_pad[ax] == 1 and lev_pad[ax] == q_shape[ax]
    ]
    if vert_axes:
        return vert_axes[0]
    return None


def _take_bottom_level_arg(val: Any, v_axis: int, q_shape: tuple[int, ...]) -> Any:
    if val is None:
        return None
    if is_dataarray(val):
        if val.ndim == len(q_shape):
            return val.isel({val.dims[v_axis]: -1}, drop=True)
        if val.ndim == 0:
            return val
        pad_ndim = len(q_shape) - val.ndim
        if pad_ndim >= 0:
            local_ax = v_axis - pad_ndim
            if local_ax >= 0:
                return val.isel({val.dims[local_ax]: -1}, drop=True)
        return val
    arr = np.asarray(val)
    if arr.ndim == 0:
        return val
    if arr.ndim == len(q_shape) and arr.shape[v_axis] == q_shape[v_axis]:
        return np.take(arr, -1, axis=v_axis)
    pad_ndim = len(q_shape) - arr.ndim
    if pad_ndim >= 0:
        local_ax = v_axis - pad_ndim
        if local_ax >= 0:
            if arr.shape[local_ax] == 1:
                return np.squeeze(arr, axis=local_ax)
            return np.take(arr, -1, axis=local_ax)
    return val


def _reduce_query_two_dimensional(
    lat,
    lon,
    level,
    stddis_u,
    stddis_v,
    stddis_w,
    *,
    two_dimensional: bool,
    has_query_level: bool,
    t_ax: int | None = None,
):
    raw_q_shape, _, _, _ = _broadcast_query_coords(lat, lon, level)
    if not (two_dimensional and has_query_level):
        return lat, lon, level, stddis_u, stddis_v, stddis_w, raw_q_shape, t_ax
    rem_axes = [ax for ax in range(len(raw_q_shape)) if ax != t_ax]
    v_2d_ax = _resolve_vertical_query_axis(lat, lon, level, raw_q_shape, exclude_axis=t_ax)
    if v_2d_ax is None and rem_axes:
        lev_raw = level.values if is_dataarray(level) else np.asarray(level)
        lev_pad = (1,) * (len(raw_q_shape) - np.ndim(lev_raw)) + np.shape(lev_raw)
        has_level_extent = any(lev_pad[ax] > 1 for ax in rem_axes)
        if len(rem_axes) >= 2 and has_level_extent:
            v_2d_ax = rem_axes[0]
        elif len(rem_axes) == 1 and lev_pad[rem_axes[0]] > 1:
            ax = rem_axes[0]
            lat_raw = lat.values if is_dataarray(lat) else np.asarray(lat)
            lon_raw = lon.values if is_dataarray(lon) else np.asarray(lon)
            lat_pad = (1,) * (len(raw_q_shape) - np.ndim(lat_raw)) + np.shape(lat_raw)
            lon_pad = (1,) * (len(raw_q_shape) - np.ndim(lon_raw)) + np.shape(lon_raw)
            if lat_pad[ax] == 1 and lon_pad[ax] == 1:
                v_2d_ax = ax
    if v_2d_ax is None:
        return lat, lon, level, stddis_u, stddis_v, stddis_w, raw_q_shape, t_ax
    eff_lat = _take_bottom_level_arg(lat, v_2d_ax, raw_q_shape)
    eff_lon = _take_bottom_level_arg(lon, v_2d_ax, raw_q_shape)
    eff_level = _take_bottom_level_arg(level, v_2d_ax, raw_q_shape)
    eff_su = _take_bottom_level_arg(stddis_u, v_2d_ax, raw_q_shape)
    eff_sv = _take_bottom_level_arg(stddis_v, v_2d_ax, raw_q_shape)
    eff_sw = _take_bottom_level_arg(stddis_w, v_2d_ax, raw_q_shape)
    eff_q_shape = raw_q_shape[:v_2d_ax] + raw_q_shape[v_2d_ax + 1 :]
    eff_t_ax = None if t_ax is None else (t_ax - 1 if v_2d_ax < t_ax else t_ax)
    return eff_lat, eff_lon, eff_level, eff_su, eff_sv, eff_sw, eff_q_shape, eff_t_ax


def _slice_comad_flat(
    s: np.ndarray | None,
    *,
    q0: int = 0,
    q1: int = 0,
    nlev_out: int | None = None,
    ncol_out: int = 0,
    c0: int = 0,
    c1: int = 0,
) -> np.ndarray | None:
    if s is None or s.size <= 1:
        return s
    if nlev_out is not None:
        return np.ascontiguousarray(s.reshape(nlev_out, ncol_out)[:, c0:c1]).reshape(-1)
    return s[q0:q1]


def _reorder_comad_for_vertical(
    s: np.ndarray | None,
    v_axis: int | None,
) -> np.ndarray | None:
    if s is None or s.shape == (1,):
        return s
    if v_axis is None or v_axis == 0:
        return s.reshape(-1)
    return np.ascontiguousarray(np.moveaxis(s, v_axis, 0)).reshape(-1)


def _validate_out_array_buffer(
    out: Any,
    expected_shape: tuple[int, ...],
    expected_dtype: np.dtype[Any],
) -> np.ndarray:
    if not isinstance(out, np.ndarray):
        raise TypeError(f"out must be a contiguous ndarray buffer, got {type(out).__name__!r}")
    if out.shape != expected_shape:
        raise ValueError(f"out shape {out.shape} does not match expected shape {expected_shape}")
    if out.dtype != expected_dtype:
        raise ValueError(f"out dtype {out.dtype} does not match expected dtype {expected_dtype}")
    if not out.flags.c_contiguous:
        raise ValueError("out buffer must be C-contiguous")
    if not out.flags.writeable:
        raise ValueError("out buffer must be writeable")
    return out


def _resolve_conserving_target(
    lat,
    lon,
    level,
    q_shape: tuple[int, ...],
    method: str,
    conserve_vertical: bool,
    vetah_arr: np.ndarray | None,
) -> tuple[int | None, int | None, np.ndarray | None]:
    if not conserve_vertical:
        return None, None, None
    if method not in _QM_METHODS:
        raise ValueError(
            "conserve_vertical=True requires a quasi-monotone method "
            f"('cubic_qm', 'vspcqm', or 'weno'), got {method!r}"
        )
    if len(q_shape) == 0:
        raise ValueError(
            "conserve_vertical=True requires columnar target points with a vertical axis, got scalar target"
        )
    lat_raw = lat.values if is_dataarray(lat) else np.asarray(lat)
    lon_raw = lon.values if is_dataarray(lon) else np.asarray(lon)

    v_axis_opt = _resolve_vertical_query_axis(lat, lon, level, q_shape)
    if len(q_shape) == 1:
        if np.ndim(lat_raw) == 0 and np.ndim(lon_raw) == 0:
            v_axis = 0
        else:
            raise ValueError(
                "conserve_vertical=True requires columnar target points (at least 2D `(nlev_out, ...)` "
                f"or a 1D vertical profile with scalar lat/lon), got 1D query shape {q_shape}"
            )
    else:
        v_axis = 0 if v_axis_opt is None else v_axis_opt

    nlev_out = int(q_shape[v_axis])
    if nlev_out < 1:
        raise ValueError(f"conserve_vertical=True requires nlev_out >= 1, got {nlev_out}")
    if vetah_arr is not None and vetah_arr.size != nlev_out + 1:
        raise ValueError(
            f"vetah length {vetah_arr.size} does not match nlev_out + 1 ({nlev_out + 1})"
        )
    return v_axis, nlev_out, vetah_arr


def _reorder_query_for_vertical(
    qlat_rad: np.ndarray,
    qlon_rad: np.ndarray,
    qlev_flat: np.ndarray,
    q_shape: tuple[int, ...],
    v_axis: int | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, tuple[int, ...]]:
    if v_axis is None or v_axis == 0:
        return qlat_rad, qlon_rad, qlev_flat, q_shape
    moved_shape = (q_shape[v_axis],) + q_shape[:v_axis] + q_shape[v_axis + 1 :]
    la = np.ascontiguousarray(np.moveaxis(qlat_rad.reshape(q_shape), v_axis, 0)).reshape(-1)
    lo = np.ascontiguousarray(np.moveaxis(qlon_rad.reshape(q_shape), v_axis, 0)).reshape(-1)
    lv = np.ascontiguousarray(np.moveaxis(qlev_flat.reshape(q_shape), v_axis, 0)).reshape(-1)
    return la, lo, lv, moved_shape


def _restore_vertical_axis(
    arr: np.ndarray,
    *,
    batch_shape: tuple[int, ...],
    moved_q_shape: tuple[int, ...],
    v_axis: int | None,
) -> np.ndarray:
    reshaped = arr.reshape(batch_shape + moved_q_shape)
    if v_axis is None or v_axis == 0:
        return reshaped
    offset = len(batch_shape)
    return np.ascontiguousarray(np.moveaxis(reshaped, offset, offset + v_axis))


@overload
def apply_qm_limiter(
    field: xr.DataArray,
    field_min: ArrayLike,
    field_max: ArrayLike,
    *,
    vetah: ArrayLike | None = ...,
    conserve_vertical: bool = ...,
    dim: str | None = ...,
    axis: int = ...,
    num_threads: int | None = ...,
    keep_attrs: bool = ...,
) -> xr.DataArray: ...


@overload
def apply_qm_limiter(
    field: np.ndarray[Any, Any],
    field_min: ArrayLike,
    field_max: ArrayLike,
    *,
    vetah: ArrayLike | None = ...,
    conserve_vertical: bool = ...,
    dim: str | None = ...,
    axis: int = ...,
    num_threads: int | None = ...,
    keep_attrs: bool = ...,
) -> NumpyArray: ...


def apply_qm_limiter(
    field: ArrayLike,
    field_min: ArrayLike,
    field_max: ArrayLike,
    *,
    vetah: ArrayLike | None = None,
    conserve_vertical: bool = True,
    dim: str | None = None,
    axis: int = 0,
    num_threads: int | None = None,
    keep_attrs: bool = True,
) -> NumpyArray | xr.DataArray:
    """Apply the OpenIFS CY50R1 ``LAQMLIMITER`` (``LDQM3DCONS``) vertical ILMC mass-conserving
    Bermejo–Staniforth quasi-monotone limiter along the vertical dimension.

    Parameters
    ----------
    field, field_min, field_max : array-like or xarray.DataArray
        Pre-limited interpolated field and matching 8-point lower/upper bounds.
    vetah : array-like, optional
        1D half-level hybrid/eta coordinates of length ``nlev + 1``. When ``None``,
        uniform layer thickness ratios (``zrveta = 1.0``) are used.
    conserve_vertical : bool, default True
        When ``True``, propagate clamping overshoot/undershoot top-down along the
        vertical axis using ILMC excess redistribution.
    dim : str, optional
        Vertical dimension name for ``xarray.DataArray`` inputs. If omitted, inferred
        from standard vertical dimension names or ``axis``.
    axis : int, default 0
        Vertical axis index for NumPy inputs (or fallback when ``dim`` is omitted).
    num_threads : int, optional
        Scoped Rayon thread override for this call.
    keep_attrs : bool, default True
        Preserve ``xarray.DataArray`` metadata and append provenance to ``history``.
    """
    vetah_arr = _normalize_vetah(vetah)

    if is_dataarray(field):
        if field.ndim < 1:
            raise ValueError("field must be at least 1D")
        orig_dims = tuple(field.dims)
        orig_shape = field.shape
        if dim is not None:
            if dim not in orig_dims:
                raise ValueError(f"vertical dim {dim!r} not found in DataArray dims {orig_dims}")
            v_dim = dim
        else:
            inferred = _find_first_dim(tuple(str(d) for d in orig_dims), _VERTICAL_DIM_CANDIDATES)
            if inferred is not None:
                v_dim = inferred
            else:
                if axis < -field.ndim or axis >= field.ndim:
                    raise ValueError(f"axis {axis} out of bounds for {field.ndim}D DataArray")
                v_dim = str(orig_dims[axis])
        v_axis = orig_dims.index(v_dim)
        f_arr = np.asarray(field.values)

        def _extract_bound(b, name: str) -> np.ndarray:
            if is_dataarray(b):
                if set(b.dims) == set(orig_dims) and tuple(b.dims) != orig_dims:
                    b = b.transpose(*orig_dims)
                arr = np.asarray(b.values)
            else:
                arr = np.asarray(b)
            if arr.shape != orig_shape:
                raise ValueError(f"{name} shape {arr.shape} does not match field shape {orig_shape}")
            return arr

        min_arr = _extract_bound(field_min, "field_min")
        max_arr = _extract_bound(field_max, "field_max")
    else:
        if dim is not None:
            raise ValueError("dim is only supported for xarray.DataArray inputs")
        f_arr = np.asarray(field)
        min_arr = np.asarray(field_min)
        max_arr = np.asarray(field_max)
        if f_arr.ndim < 1:
            raise ValueError("field must be at least 1D")
        if axis < -f_arr.ndim or axis >= f_arr.ndim:
            raise ValueError(f"axis {axis} out of bounds for {f_arr.ndim}D array")
        v_axis = axis % f_arr.ndim
        if min_arr.shape != f_arr.shape:
            raise ValueError(f"field_min shape {min_arr.shape} does not match field shape {f_arr.shape}")
        if max_arr.shape != f_arr.shape:
            raise ValueError(f"field_max shape {max_arr.shape} does not match field shape {f_arr.shape}")

    target_dtype = (
        np.float32
        if (f_arr.dtype == np.float32 and min_arr.dtype == np.float32 and max_arr.dtype == np.float32)
        else np.float64
    )

    f_moved = np.moveaxis(f_arr, v_axis, 0) if v_axis != 0 else f_arr
    min_moved = np.moveaxis(min_arr, v_axis, 0) if v_axis != 0 else min_arr
    max_moved = np.moveaxis(max_arr, v_axis, 0) if v_axis != 0 else max_arr

    moved_shape = f_moved.shape
    nlev = int(moved_shape[0])
    ncol = _prod(moved_shape[1:]) if len(moved_shape) > 1 else 1
    if nlev < 1 or ncol < 1:
        raise ValueError(f"field vertical and horizontal dimensions must be non-empty, got shape {f_arr.shape}")

    f_2d = np.ascontiguousarray(f_moved, dtype=target_dtype).reshape(nlev, ncol)
    min_2d = np.ascontiguousarray(min_moved, dtype=target_dtype).reshape(nlev, ncol)
    max_2d = np.ascontiguousarray(max_moved, dtype=target_dtype).reshape(nlev, ncol)

    with scoped_threads(num_threads):
        fn = _native_sl3d("sl3d_apply_qm_limiter")
        limited_2d = np.asarray(fn(f_2d, min_2d, max_2d, vetah_arr, bool(conserve_vertical)))

    limited_moved = limited_2d.reshape(moved_shape)
    out_arr = (
        np.ascontiguousarray(np.moveaxis(limited_moved, 0, v_axis))
        if v_axis != 0
        else limited_moved
    )

    if not is_dataarray(field):
        return out_arr

    xr = import_xarray()
    attrs = dict(field.attrs) if keep_attrs else {}
    if keep_attrs:
        attrs = append_history(attrs, f"fullpos apply_qm_limiter conserve_vertical={bool(conserve_vertical)}")
    return xr.DataArray(out_arr, dims=field.dims, coords=field.coords, name=field.name, attrs=attrs)


def _eval_query_chunks_single(
    q_size: int,
    q_batch: int,
    qlat_rad: np.ndarray,
    qlon_rad: np.ndarray,
    qlev_flat: np.ndarray,
    run_fn: Any,
    *,
    nlev_out: int | None = None,
    stddis_u: np.ndarray | None = None,
    stddis_v: np.ndarray | None = None,
    stddis_w: np.ndarray | None = None,
) -> np.ndarray:
    if q_batch >= q_size or q_size == 0:
        return np.asarray(run_fn(qlat_rad, qlon_rad, qlev_flat, stddis_u, stddis_v, stddis_w))
    if nlev_out is not None:
        ncol_out = q_size // nlev_out
        col_batch = max(1, q_batch // nlev_out)
        if col_batch >= ncol_out or ncol_out <= 1:
            return np.asarray(run_fn(qlat_rad, qlon_rad, qlev_flat, stddis_u, stddis_v, stddis_w))
        la_2d = qlat_rad.reshape(nlev_out, ncol_out)
        lo_2d = qlon_rad.reshape(nlev_out, ncol_out)
        lv_2d = qlev_flat.reshape(nlev_out, ncol_out)
        parts = []
        for c0 in range(0, ncol_out, col_batch):
            c1 = min(ncol_out, c0 + col_batch)
            res = np.asarray(
                run_fn(
                    np.ascontiguousarray(la_2d[:, c0:c1]).reshape(-1),
                    np.ascontiguousarray(lo_2d[:, c0:c1]).reshape(-1),
                    np.ascontiguousarray(lv_2d[:, c0:c1]).reshape(-1),
                    _slice_comad_flat(stddis_u, nlev_out=nlev_out, ncol_out=ncol_out, c0=c0, c1=c1),
                    _slice_comad_flat(stddis_v, nlev_out=nlev_out, ncol_out=ncol_out, c0=c0, c1=c1),
                    _slice_comad_flat(stddis_w, nlev_out=nlev_out, ncol_out=ncol_out, c0=c0, c1=c1),
                )
            )
            parts.append(res.reshape(res.shape[:-1] + (nlev_out, c1 - c0)))
        merged = np.concatenate(parts, axis=-1)
        return merged.reshape(merged.shape[:-2] + (q_size,))
    parts = [
        np.asarray(
            run_fn(
                qlat_rad[q0:q1],
                qlon_rad[q0:q1],
                qlev_flat[q0:q1],
                _slice_comad_flat(stddis_u, q0=q0, q1=q1),
                _slice_comad_flat(stddis_v, q0=q0, q1=q1),
                _slice_comad_flat(stddis_w, q0=q0, q1=q1),
            )
        )
        for q0 in range(0, q_size, q_batch)
        for q1 in (min(q_size, q0 + q_batch),)
    ]
    return np.concatenate(parts, axis=-1)


def _eval_query_chunks_many(
    n_vars: int,
    q_size: int,
    q_batch: int,
    qlat_rad: np.ndarray,
    qlon_rad: np.ndarray,
    qlev_flat: np.ndarray,
    run_fn: Any,
    *,
    nlev_out: int | None = None,
    stddis_u: np.ndarray | None = None,
    stddis_v: np.ndarray | None = None,
    stddis_w: np.ndarray | None = None,
) -> list[np.ndarray]:
    if q_batch >= q_size or q_size == 0:
        return [np.asarray(r) for r in run_fn(qlat_rad, qlon_rad, qlev_flat, stddis_u, stddis_v, stddis_w)]
    if nlev_out is not None:
        ncol_out = q_size // nlev_out
        col_batch = max(1, q_batch // nlev_out)
        if col_batch >= ncol_out or ncol_out <= 1:
            return [np.asarray(r) for r in run_fn(qlat_rad, qlon_rad, qlev_flat, stddis_u, stddis_v, stddis_w)]
        la_2d = qlat_rad.reshape(nlev_out, ncol_out)
        lo_2d = qlon_rad.reshape(nlev_out, ncol_out)
        lv_2d = qlev_flat.reshape(nlev_out, ncol_out)
        per_var: list[list[np.ndarray]] = [[] for _ in range(n_vars)]
        for c0 in range(0, ncol_out, col_batch):
            c1 = min(ncol_out, c0 + col_batch)
            res_list = run_fn(
                np.ascontiguousarray(la_2d[:, c0:c1]).reshape(-1),
                np.ascontiguousarray(lo_2d[:, c0:c1]).reshape(-1),
                np.ascontiguousarray(lv_2d[:, c0:c1]).reshape(-1),
                _slice_comad_flat(stddis_u, nlev_out=nlev_out, ncol_out=ncol_out, c0=c0, c1=c1),
                _slice_comad_flat(stddis_v, nlev_out=nlev_out, ncol_out=ncol_out, c0=c0, c1=c1),
                _slice_comad_flat(stddis_w, nlev_out=nlev_out, ncol_out=ncol_out, c0=c0, c1=c1),
            )
            for vi, arr_chunk in enumerate(res_list):
                arr = np.asarray(arr_chunk)
                per_var[vi].append(arr.reshape(arr.shape[:-1] + (nlev_out, c1 - c0)))
        out = []
        for parts in per_var:
            merged = np.concatenate(parts, axis=-1)
            out.append(merged.reshape(merged.shape[:-2] + (q_size,)))
        return out
    per_var = [[] for _ in range(n_vars)]
    for q0 in range(0, q_size, q_batch):
        q1 = min(q_size, q0 + q_batch)
        su_c = _slice_comad_flat(stddis_u, q0=q0, q1=q1)
        sv_c = _slice_comad_flat(stddis_v, q0=q0, q1=q1)
        sw_c = _slice_comad_flat(stddis_w, q0=q0, q1=q1)
        for vi, arr_chunk in enumerate(run_fn(qlat_rad[q0:q1], qlon_rad[q0:q1], qlev_flat[q0:q1], su_c, sv_c, sw_c)):
            per_var[vi].append(np.asarray(arr_chunk))
    return [np.concatenate(parts, axis=-1) for parts in per_var]


@overload
def interpolate_3d_points(
    data: xr.Dataset,
    lat: ArrayLike,
    lon: ArrayLike,
    level: ArrayLike | None = ...,
    *,
    source_grid: GridLike | None = ...,
    levels: ArrayLike | None = ...,
    ak: ArrayLike | None = ...,
    bk: ArrayLike | None = ...,
    sp: ArrayLike | None = ...,
    method: str = ...,
    stencil: str | None = ...,
    vertical_coord: str = ...,
    log_p: bool = ...,
    bounds: str = ...,
    batch_fields: bool | None = ...,
    variables: Sequence[str] | str | None = ...,
    source_lats: ArrayLike | None = ...,
    source_lons: ArrayLike | None = ...,
    source_pl: ArrayLike | None = ...,
    hybrid_coefficients: object = ...,
    surface_pressure: ArrayLike | None = ...,
    chunks: ChunkMapping | int | None = ...,
    chunk_size: int | None = ...,
    max_mem: int | float | str | None = ...,
    num_threads: int | None = ...,
    keep_attrs: bool = ...,
    conserve_vertical: bool = ...,
    vetah: ArrayLike | None = ...,
    comad: bool = ...,
    comad_horiz: bool = ...,
    comad_vert: bool = ...,
    stddis_u: ArrayLike | None = ...,
    stddis_v: ArrayLike | None = ...,
    stddis_w: ArrayLike | None = ...,
    add: bool = ...,
    out: FieldLike | None = ...,
    two_dimensional: bool = ...,
    budget: ResourceBudget | None = ...,
    policy: PlannerPolicy | Mapping[str, object] | str | None = ...,
) -> xr.Dataset: ...


@overload
def interpolate_3d_points(
    data: xr.DataArray,
    lat: ArrayLike,
    lon: ArrayLike,
    level: ArrayLike | None = ...,
    *,
    source_grid: GridLike | None = ...,
    levels: ArrayLike | None = ...,
    ak: ArrayLike | None = ...,
    bk: ArrayLike | None = ...,
    sp: ArrayLike | None = ...,
    method: str = ...,
    stencil: str | None = ...,
    vertical_coord: str = ...,
    log_p: bool = ...,
    bounds: str = ...,
    batch_fields: bool | None = ...,
    variables: Sequence[str] | str | None = ...,
    source_lats: ArrayLike | None = ...,
    source_lons: ArrayLike | None = ...,
    source_pl: ArrayLike | None = ...,
    hybrid_coefficients: object = ...,
    surface_pressure: ArrayLike | None = ...,
    chunks: ChunkMapping | int | None = ...,
    chunk_size: int | None = ...,
    max_mem: int | float | str | None = ...,
    num_threads: int | None = ...,
    keep_attrs: bool = ...,
    conserve_vertical: bool = ...,
    vetah: ArrayLike | None = ...,
    comad: bool = ...,
    comad_horiz: bool = ...,
    comad_vert: bool = ...,
    stddis_u: ArrayLike | None = ...,
    stddis_v: ArrayLike | None = ...,
    stddis_w: ArrayLike | None = ...,
    add: bool = ...,
    out: FieldLike | None = ...,
    two_dimensional: bool = ...,
    budget: ResourceBudget | None = ...,
    policy: PlannerPolicy | Mapping[str, object] | str | None = ...,
) -> xr.DataArray: ...


@overload
def interpolate_3d_points(
    data: np.ndarray[Any, Any],
    lat: ArrayLike,
    lon: ArrayLike,
    level: ArrayLike | None = ...,
    *,
    source_grid: GridLike | None = ...,
    levels: ArrayLike | None = ...,
    ak: ArrayLike | None = ...,
    bk: ArrayLike | None = ...,
    sp: ArrayLike | None = ...,
    method: str = ...,
    stencil: str | None = ...,
    vertical_coord: str = ...,
    log_p: bool = ...,
    bounds: str = ...,
    batch_fields: bool | None = ...,
    variables: Sequence[str] | str | None = ...,
    source_lats: ArrayLike | None = ...,
    source_lons: ArrayLike | None = ...,
    source_pl: ArrayLike | None = ...,
    hybrid_coefficients: object = ...,
    surface_pressure: ArrayLike | None = ...,
    chunks: ChunkMapping | int | None = ...,
    chunk_size: int | None = ...,
    max_mem: int | float | str | None = ...,
    num_threads: int | None = ...,
    keep_attrs: bool = ...,
    conserve_vertical: bool = ...,
    vetah: ArrayLike | None = ...,
    comad: bool = ...,
    comad_horiz: bool = ...,
    comad_vert: bool = ...,
    stddis_u: ArrayLike | None = ...,
    stddis_v: ArrayLike | None = ...,
    stddis_w: ArrayLike | None = ...,
    add: bool = ...,
    out: FieldLike | None = ...,
    two_dimensional: bool = ...,
    budget: ResourceBudget | None = ...,
    policy: PlannerPolicy | Mapping[str, object] | str | None = ...,
) -> NumpyArray: ...


def interpolate_3d_points(
    data: FieldLike,
    lat: ArrayLike,
    lon: ArrayLike,
    level: ArrayLike | None = None,
    *,
    source_grid: GridLike | None = None,
    levels: ArrayLike | None = None,
    ak: ArrayLike | None = None,
    bk: ArrayLike | None = None,
    sp: ArrayLike | None = None,
    method: str = "cubic_qm",
    stencil: str | None = None,
    vertical_coord: str = "auto",
    log_p: bool = False,
    bounds: str = "clamp",
    batch_fields: bool | None = None,
    variables: Sequence[str] | str | None = None,
    source_lats: ArrayLike | None = None,
    source_lons: ArrayLike | None = None,
    source_pl: ArrayLike | None = None,
    hybrid_coefficients: object = None,
    surface_pressure: ArrayLike | None = None,
    chunks: ChunkMapping | int | None = None,
    chunk_size: int | None = None,
    max_mem: int | float | str | None = None,
    num_threads: int | None = None,
    keep_attrs: bool = True,
    conserve_vertical: bool = False,
    vetah: ArrayLike | None = None,
    comad: bool = False,
    comad_horiz: bool = True,
    comad_vert: bool = True,
    stddis_u: ArrayLike | None = None,
    stddis_v: ArrayLike | None = None,
    stddis_w: ArrayLike | None = None,
    add: bool = False,
    out: FieldLike | None = None,
    two_dimensional: bool = False,
    budget: ResourceBudget | None = None,
    policy: PlannerPolicy | Mapping[str, object] | str | None = None,
) -> FieldLike:
    """Interpolate 3D or batched 4D atmospheric fields at arbitrary ``(lat, lon, level)`` points.

    Uses the Pure-Rust OpenIFS CY49R1/CY50R1 Semi-Lagrangian engine with across-pole
    ``SLEXTPOL`` virtual rows and periodic longitude wrapping:

    * ``"linear"`` / ``"laitli"`` / ``"laitlif"``: OpenIFS ``LAITLI`` / CY50R1 ``LAITLIF``
      (8-point trilinear with optional ``comad=True``, ``add=True``, ``two_dimensional=True``).
    * ``"cubic"`` / ``"laitri"``: 64-point ``O(h^4)`` tricubic (or 32-point OpenIFS
      ``LAITRI`` with ``method="laitri"`` or ``stencil="compact"``).
    * ``"cubic_qm"`` / ``"laitriqm3d"``: tricubic with 8-point Bermejo–Staniforth 3D
      quasi-monotone limiter (64-point ``O(h^4)`` default, or 32-point ``LAITRIQM3D``
      with ``method="laitriqm3d"`` or ``stencil="compact"``).
    * ``"vspcqm"`` / ``"laitvspcqm"``: OpenIFS ``LAITVSPCQM`` (vertical cubic B-spline
      ``SUVSPLIP``/``VSPLTRANS`` with monotone vertical clamp + horizontal cubic
      Lagrange + 8-point 3D limiter).
    * ``"weno"`` / ``"laitri_weno"``: 3D WENO (``NEDER=1``, ``alpha=2.0``, ``KQM=2``;
      ``stencil="compact"`` or ``method="laitri_weno"`` selects 56-point OpenIFS
      ``LAITRI_WENO``).

    When ``conserve_vertical=True`` (supported for QM methods on columnar targets),
    applies OpenIFS CY50R1 ``LAQMLIMITER`` (``LDQM3DCONS``) vertical ILMC
    mass-conserving limiting using optional half-level ``vetah`` ratios.

    CY50R1 ``LAITLIF`` options:
    * ``comad=True`` (``LDCOMAD``): applies flow-deformation COMAD scaling via
      ``stddis_u`` / ``stddis_v`` (when ``comad_horiz=True``) and ``stddis_w``
      (when ``comad_vert=True``).
    * ``add=True`` with ``out=...`` (``LDADD``): accumulates ``out += interpolated``
      in place (zero extra output allocation when ``out`` is provided).
    * ``two_dimensional=True`` (``LD2D``): evaluates only the bottom target vertical
      level (last index along the vertical query axis) or promotes 2D surface fields.

    Supports NumPy arrays (single 3D ``(nlev, ...)`` or batched 4D ``(nbatch, nlev, ...)``,
    or packed reduced Gaussian ``(nlev, npoints)`` / ``(nbatch, nlev, npoints)``) and
    ``xarray.DataArray`` / ``xarray.Dataset`` (Dataset variables share precomputed 3D
    stencil weights once via ``Sl3dPlan``).
    """
    norm_method, norm_stencil = _normalize_method(method, stencil)
    norm_bounds = _normalize_bounds(bounds)
    vetah_arr = _normalize_vetah(vetah)
    has_query_level = level is not None
    if not has_query_level:
        if two_dimensional:
            level = 0.0
        else:
            raise ValueError("level is required unless two_dimensional=True on a 2D surface field")
    if bool(conserve_vertical) and bool(two_dimensional):
        raise ValueError("two_dimensional=True cannot be combined with conserve_vertical=True")
    if bool(add) and out is None:
        raise ValueError("add=True requires an output accumulator `out`")
    if bool(comad) and norm_method != "linear":
        raise ValueError(
            "comad=True is only supported with linear ('linear', 'laitli', or 'laitlif') interpolation"
        )

    eff_lat, eff_lon, eff_level, eff_su, eff_sv, eff_sw, _, _ = _reduce_query_two_dimensional(
        lat,
        lon,
        level,
        stddis_u,
        stddis_v,
        stddis_w,
        two_dimensional=bool(two_dimensional),
        has_query_level=has_query_level,
        t_ax=None,
    )
    return _interpolate_3d_points_impl(
        data,
        eff_lat,
        eff_lon,
        eff_level,
        source_grid=source_grid,
        levels=levels,
        ak=ak,
        bk=bk,
        sp=sp,
        norm_method=norm_method,
        norm_stencil=norm_stencil,
        vertical_coord=vertical_coord,
        log_p=bool(log_p),
        norm_bounds=norm_bounds,
        batch_fields=batch_fields,
        variables=variables,
        source_lats=source_lats,
        source_lons=source_lons,
        source_pl=source_pl,
        hybrid_coefficients=hybrid_coefficients,
        surface_pressure=surface_pressure,
        chunks=chunks,
        chunk_size=chunk_size,
        max_mem=max_mem,
        num_threads=num_threads,
        keep_attrs=keep_attrs,
        conserve_vertical=bool(conserve_vertical),
        vetah_arr=vetah_arr,
        comad=bool(comad),
        comad_horiz=bool(comad_horiz),
        comad_vert=bool(comad_vert),
        stddis_u=eff_su,
        stddis_v=eff_sv,
        stddis_w=eff_sw,
        add=bool(add),
        out=out,
        two_dimensional=bool(two_dimensional),
        budget=budget,
        policy=policy,
        has_query_level=has_query_level,
    )


def _interpolate_3d_points_impl(
    data,
    eff_lat,
    eff_lon,
    eff_level,
    *,
    source_grid,
    levels,
    ak,
    bk,
    sp,
    norm_method: str,
    norm_stencil: str | None,
    vertical_coord: str,
    log_p: bool,
    norm_bounds: str,
    batch_fields: bool | None,
    variables,
    source_lats,
    source_lons,
    source_pl,
    hybrid_coefficients,
    surface_pressure,
    chunks: Any,
    chunk_size: int | None,
    max_mem: int | float | str | None,
    num_threads: int | None,
    keep_attrs: bool,
    conserve_vertical: bool,
    vetah_arr: np.ndarray | None,
    comad: bool,
    comad_horiz: bool,
    comad_vert: bool,
    stddis_u,
    stddis_v,
    stddis_w,
    add: bool,
    out,
    two_dimensional: bool,
    budget: Any,
    policy: Any,
    has_query_level: bool = True,
):
    q_shape, qlat_rad, qlon_rad, qlev_flat = _broadcast_query_coords(eff_lat, eff_lon, eff_level)
    su_nd = _prepare_comad_input(stddis_u, q_shape, "stddis_u")
    sv_nd = _prepare_comad_input(stddis_v, q_shape, "stddis_v")
    sw_nd = _prepare_comad_input(stddis_w, q_shape, "stddis_w")

    v_axis, nlev_out, vetah_arr = _resolve_conserving_target(
        eff_lat,
        eff_lon,
        eff_level,
        q_shape,
        norm_method,
        bool(conserve_vertical),
        vetah_arr,
    )
    qlat_rad, qlon_rad, qlev_flat, moved_q_shape = _reorder_query_for_vertical(
        qlat_rad, qlon_rad, qlev_flat, q_shape, v_axis
    )
    su_flat = _reorder_comad_for_vertical(su_nd, v_axis)
    sv_flat = _reorder_comad_for_vertical(sv_nd, v_axis)
    sw_flat = _reorder_comad_for_vertical(sw_nd, v_axis)

    with _sl3d_budget_ctx(max_mem, budget=budget, policy=policy), scoped_threads(num_threads):
        if is_dataset(data) or is_dataarray(data):
            targs = _Sl3dTargetArgs(
                lat=eff_lat,
                lon=eff_lon,
                level=eff_level,
                q_shape=q_shape,
                moved_q_shape=moved_q_shape,
                v_axis=v_axis,
                nlev_out=nlev_out,
                conserve_vertical=bool(conserve_vertical),
                vetah_arr=vetah_arr,
                qlat_rad=qlat_rad,
                qlon_rad=qlon_rad,
                qlev_flat=qlev_flat,
                comad=bool(comad),
                comad_horiz=bool(comad_horiz),
                comad_vert=bool(comad_vert),
                stddis_u=su_flat,
                stddis_v=sv_flat,
                stddis_w=sw_flat,
                add=bool(add),
                out=out,
                two_dimensional=bool(two_dimensional),
                source_grid=source_grid,
                levels=levels,
                ak=ak,
                bk=bk,
                sp=sp,
                method=norm_method,
                stencil=norm_stencil,
                vertical_coord=vertical_coord,
                log_p=bool(log_p),
                bounds=norm_bounds,
                source_lats=source_lats,
                source_lons=source_lons,
                source_pl=source_pl,
                hybrid_coefficients=hybrid_coefficients,
                surface_pressure=surface_pressure,
                chunks=chunks,
                chunk_size=chunk_size,
                keep_attrs=keep_attrs,
                has_query_level=has_query_level,
            )
            if is_dataset(data):
                return _interpolate_3d_dataset(data, targs, variables=variables)
            assert is_dataarray(data)
            return _interpolate_3d_dataarray(data, targs, batch_fields=batch_fields)

        # Pure NumPy fast path (never imports xarray/pandas).
        arr = np.asarray(data)
        is_packed, lat_rev, flip_lon, drop_seam, src_lats_rad, lon0_rad, nloen_i32 = _prepare_grid_meta(
            source_grid=source_grid,
            source_lats=source_lats,
            source_lons=source_lons,
            source_pl=source_pl,
            reference_da=None,
            horiz_dims=None,
        )

        promoted_2d = False
        if batch_fields is None:
            if is_packed:
                if bool(two_dimensional) and arr.ndim == 1:
                    arr = arr[None, :]
                    batched = False
                    promoted_2d = True
                elif arr.ndim == 2:
                    batched = False
                elif arr.ndim == 3:
                    batched = True
                else:
                    raise ValueError(
                        f"packed NumPy data must be 2D (nlev, npts) or 3D (nbatch, nlev, npts), got shape {arr.shape}"
                    )
            else:
                if bool(two_dimensional) and arr.ndim == 2:
                    arr = arr[None, :, :]
                    batched = False
                    promoted_2d = True
                elif arr.ndim == 3:
                    batched = False
                elif arr.ndim == 4:
                    batched = True
                else:
                    raise ValueError(
                        f"regular NumPy data must be 3D (nlev, nlat, nlon) or 4D (nbatch, nlev, nlat, nlon), got shape {arr.shape}"
                    )
        else:
            batched = bool(batch_fields)
            if bool(two_dimensional) and batched:
                if is_packed and arr.ndim == 2:
                    arr = arr[:, None, :]
                    promoted_2d = True
                elif not is_packed and arr.ndim == 3:
                    arr = arr[:, None, :, :]
                    promoted_2d = True
            elif bool(two_dimensional) and not batched:
                if is_packed and arr.ndim == 1:
                    arr = arr[None, :]
                    promoted_2d = True
                elif not is_packed and arr.ndim == 2:
                    arr = arr[None, :, :]
                    promoted_2d = True

        arr = _apply_lon_slice_if_needed(arr, flip_lon, drop_seam)
        if not has_query_level and not promoted_2d:
            raise ValueError("level is required unless two_dimensional=True on a 2D surface field")
        eff_levels = (
            np.array([0.0], dtype=np.float64)
            if (promoted_2d and levels is None and ak is None and bk is None and hybrid_coefficients is None)
            else levels
        )
        vc_mode, lev_arr, ak_arr, bk_arr, sp_info = _resolve_vertical_spec(
            vertical_coord=vertical_coord,
            levels=eff_levels,
            ak=ak,
            bk=bk,
            sp=sp,
            hybrid_coefficients=hybrid_coefficients,
            surface_pressure=surface_pressure,
            vert_dim=None,
            reference_da=None,
            dataset=None,
        )

        q_size = _prod(q_shape)
        nlev_np = int(arr.shape[1 if batched else 0])
        q_explicit = int(chunk_size) if chunk_size is not None and int(chunk_size) > 0 else None
        q_batch = _resolve_col_batch_size(
            q_size,
            max(1, nlev_np),
            arr.dtype.itemsize,
            name="interpolate_3d_points",
            n_fields=1,
            scratch_per_col_level=32,
            explicit_batch=q_explicit,
        )

        batch_shape = (arr.shape[0],) if batched else ()
        expected_shape = batch_shape + q_shape
        expected_dtype = np.dtype(np.float32) if arr.dtype == np.float32 else np.dtype(np.float64)
        out_arr_np: np.ndarray | None = (
            _validate_out_array_buffer(out, expected_shape, expected_dtype)
            if out is not None
            else None
        )
        direct_out = (
            out_arr_np
            if (out_arr_np is not None and q_batch >= q_size and (v_axis is None or v_axis == 0))
            else None
        )

        if vc_mode == "pressure":
            fn = _native_sl3d("sl3d_interpolate_pressure")
            raw = _eval_query_chunks_single(
                q_size,
                q_batch,
                qlat_rad,
                qlon_rad,
                qlev_flat,
                lambda la, lo, lv, su, sv, sw: fn(
                    arr,
                    nloen_i32,
                    src_lats_rad,
                    lon0_rad,
                    lat_rev,
                    lev_arr,
                    la,
                    lo,
                    lv,
                    norm_method,
                    bool(log_p),
                    norm_bounds,
                    batched,
                    norm_stencil,
                    bool(conserve_vertical),
                    vetah_arr,
                    nlev_out,
                    bool(comad),
                    bool(comad_horiz),
                    bool(comad_vert),
                    su,
                    sv,
                    sw,
                    direct_out,
                    bool(add) if direct_out is not None else False,
                    False,
                ),
                nlev_out=nlev_out,
                stddis_u=su_flat,
                stddis_v=sv_flat,
                stddis_w=sw_flat,
            )
        else:
            assert sp_info is not None
            sp_raw_v = sp_info[0]
            if sp_raw_v is None:
                sp_norm = normalize_surface_pressure_to_pa(
                    sp_info[2],
                    allow_lnsp=bool(sp_info[3]),
                    update_attrs=False,
                )
                sp_raw_v = np.asarray(sp_norm.values if is_dataarray(sp_norm) else sp_norm)
            sp_vals = _apply_lon_slice_if_needed(sp_raw_v, flip_lon, drop_seam)
            fn = _native_sl3d("sl3d_interpolate_hybrid")
            raw = _eval_query_chunks_single(
                q_size,
                q_batch,
                qlat_rad,
                qlon_rad,
                qlev_flat,
                lambda la, lo, lv, su, sv, sw: fn(
                    arr,
                    nloen_i32,
                    src_lats_rad,
                    lon0_rad,
                    lat_rev,
                    ak_arr,
                    bk_arr,
                    sp_vals,
                    la,
                    lo,
                    lv,
                    norm_method,
                    bool(log_p),
                    norm_bounds,
                    batched,
                    norm_stencil,
                    bool(conserve_vertical),
                    vetah_arr,
                    nlev_out,
                    bool(comad),
                    bool(comad_horiz),
                    bool(comad_vert),
                    su,
                    sv,
                    sw,
                    direct_out,
                    bool(add) if direct_out is not None else False,
                    False,
                ),
                nlev_out=nlev_out,
                stddis_u=su_flat,
                stddis_v=sv_flat,
                stddis_w=sw_flat,
            )

        if direct_out is not None:
            return direct_out
        restored = _restore_vertical_axis(
            np.asarray(raw),
            batch_shape=batch_shape,
            moved_q_shape=moved_q_shape,
            v_axis=v_axis,
        )
        if out_arr_np is not None:
            if add:
                out_arr_np += restored
            else:
                out_arr_np[...] = restored
            return out_arr_np
        return restored


def _prepare_da_values(
    da: xr.DataArray,
    *,
    batch_dims: tuple[str, ...],
    vert_dim: str,
    horiz_dims: tuple[str, ...],
    flip_lon: bool,
    drop_seam: bool,
) -> tuple[np.ndarray, bool, tuple[int, ...]]:
    target_order = batch_dims + (vert_dim,) + horiz_dims
    if da.dims != target_order:
        da = da.transpose(*target_order)
    vals = _apply_lon_slice_if_needed(da.values, flip_lon, drop_seam)
    batch_shape = tuple(da.sizes[d] for d in batch_dims)
    batched = len(batch_dims) > 0
    if len(batch_dims) > 1:
        nbatch = _prod(batch_shape)
        vals = vals.reshape((nbatch,) + vals.shape[len(batch_dims) :])
    return vals, batched, batch_shape


def _infer_is_packed_hint(source_grid, source_pl=None) -> bool | None:
    if source_pl is not None:
        return True
    if source_grid is not None and isinstance(source_grid, (GaussianGrid, str)):
        parsed_tmp = parse_grid(source_grid) if isinstance(source_grid, str) else source_grid
        if isinstance(parsed_tmp, GaussianGrid):
            return parsed_tmp.is_reduced
    return None


def _apply_out_dataarray(
    out: Any,
    computed: np.ndarray,
    *,
    add: bool,
    dims: tuple[str, ...],
    coords: dict[str, Any],
    name: Any,
    attrs: dict[str, Any],
    xr_mod: Any,
):
    if out is None:
        return xr_mod.DataArray(computed, dims=dims, coords=coords, name=name, attrs=attrs)
    if is_dataarray(out):
        if tuple(out.dims) != tuple(dims):
            raise ValueError(
                f"out DataArray dims {tuple(out.dims)!r} do not match expected {tuple(dims)!r}"
            )
        if is_dask_array(out.data):
            raise ValueError("out DataArray cannot be backed by a Dask array for in-place output")
        buf = out.values
        if buf.shape != computed.shape or buf.dtype != computed.dtype or not buf.flags.writeable:
            raise ValueError(
                f"out DataArray shape/dtype ({buf.shape}, {buf.dtype}) does not match "
                f"expected ({computed.shape}, {computed.dtype}) or is read-only"
            )
        if add:
            buf += computed
        else:
            buf[...] = computed
        return out
    buf = _validate_out_array_buffer(out, computed.shape, computed.dtype)
    if add:
        buf += computed
    else:
        buf[...] = computed
    return xr_mod.DataArray(buf, dims=dims, coords=coords, name=name, attrs=attrs)


def _apply_out_dataset(
    out: Any,
    selected: list[str],
    raw_results: list[np.ndarray | None],
    *,
    add: bool,
    out_dims: tuple[str, ...],
    shared_coords: dict[str, Any],
    ds_src: Any,
    keep_attrs: bool,
    ds_attrs: dict[str, Any],
    xr_mod: Any,
):
    if out is not None and not is_dataset(out) and not isinstance(out, Mapping):
        raise TypeError(
            f"out must be an xarray.Dataset or mapping of variable buffers, got {type(out).__name__!r}"
        )
    out_vars: dict[str, Any] = {}
    for idx, name in enumerate(selected):
        da = ds_src[name]
        out_arr = raw_results[idx]
        assert out_arr is not None
        v_attrs = _strip_spatial_grid_attrs(da.attrs) if keep_attrs else {}
        if out is not None:
            if name not in out:
                raise KeyError(f"out is missing variable {name!r}")
            target = out[name]
            out_vars[name] = _apply_out_dataarray(
                target,
                out_arr,
                add=add,
                dims=out_dims,
                coords=shared_coords,
                name=name,
                attrs=v_attrs,
                xr_mod=xr_mod,
            )
        else:
            out_vars[name] = xr_mod.DataArray(
                out_arr, dims=out_dims, coords=shared_coords, name=name, attrs=v_attrs
            )
    if is_dataset(out):
        return out
    return xr_mod.Dataset(out_vars, coords=shared_coords, attrs=ds_attrs)


def _format_sl3d_history(
    fn_name: str,
    method: str,
    bounds: str,
    *,
    conserve_vertical: bool,
    comad: bool,
    add: bool,
    two_dimensional: bool,
) -> str:
    hist = f"fullpos {fn_name} method={method} bounds={bounds}"
    if conserve_vertical:
        hist += " conserve_vertical=True"
    if comad:
        hist += " comad=True"
    if add:
        hist += " add=True"
    if two_dimensional:
        hist += " two_dimensional=True"
    return hist


def _interpolate_3d_dataarray(
    da: xr.DataArray,
    targs: _Sl3dTargetArgs,
    *,
    batch_fields: bool | None,
) -> xr.DataArray:
    xr = import_xarray()
    is_packed_hint = _infer_is_packed_hint(targs.source_grid, targs.source_pl)
    eff_levels = targs.levels
    da, batch_dims, vert_dim, horiz_dims, promoted_2d = _resolve_da_labeled_dims(
        da,
        is_packed_hint=is_packed_hint,
        two_dimensional=targs.two_dimensional,
    )
    if not targs.has_query_level and not promoted_2d:
        raise ValueError("level is required unless two_dimensional=True on a 2D surface field")
    if (
        promoted_2d
        and eff_levels is None
        and targs.ak is None
        and targs.bk is None
        and targs.hybrid_coefficients is None
    ):
        eff_levels = np.array([0.0], dtype=np.float64)
    if batch_fields is False and len(batch_dims) > 0:
        raise ValueError(f"batch_fields=False conflicts with leading batch dims {batch_dims}")
    if batch_fields is True and len(batch_dims) == 0:
        raise ValueError("batch_fields=True requires at least one leading batch dimension")

    _, lat_rev, flip_lon, drop_seam, src_lats_rad, lon0_rad, nloen_i32 = _prepare_grid_meta(
        source_grid=targs.source_grid,
        source_lats=targs.source_lats,
        source_lons=targs.source_lons,
        source_pl=targs.source_pl,
        reference_da=da,
        horiz_dims=horiz_dims,
    )
    vc_mode, lev_arr, ak_arr, bk_arr, sp_info = _resolve_vertical_spec(
        vertical_coord=targs.vertical_coord,
        levels=eff_levels,
        ak=targs.ak,
        bk=targs.bk,
        sp=targs.sp,
        hybrid_coefficients=targs.hybrid_coefficients,
        surface_pressure=targs.surface_pressure,
        vert_dim=vert_dim,
        reference_da=da,
        dataset=None,
    )

    q_size = _prod(targs.q_shape)
    selections, q_batch = _resolve_sl3d_batches(
        da,
        batch_dims=batch_dims,
        vert_dim=vert_dim,
        horiz_dims=horiz_dims,
        chunks=targs.chunks,
        chunk_size=targs.chunk_size,
        n_fields=1,
        q_size=q_size,
    )
    full_batch_shape = tuple(da.sizes[d] for d in batch_dims)
    out_dtype = np.dtype(np.float32) if da.dtype == np.float32 else np.dtype(np.float64)
    single_selection = len(selections) == 1
    out_arr = (
        None
        if single_selection
        else np.empty(full_batch_shape + targs.q_shape, dtype=out_dtype)
    )

    for selection in selections:
        da_blk = da.isel(selection) if selection else da
        vals, batched, blk_batch_shape = _prepare_da_values(
            da_blk,
            batch_dims=batch_dims,
            vert_dim=vert_dim,
            horiz_dims=horiz_dims,
            flip_lon=flip_lon,
            drop_seam=drop_seam,
        )
        if vc_mode == "pressure":
            fn = _native_sl3d("sl3d_interpolate_pressure")
            raw_b = _eval_query_chunks_single(
                q_size,
                q_batch,
                targs.qlat_rad,
                targs.qlon_rad,
                targs.qlev_flat,
                lambda la, lo, lv, su, sv, sw, _vals=vals, _bat=batched: fn(
                    _vals,
                    nloen_i32,
                    src_lats_rad,
                    lon0_rad,
                    lat_rev,
                    lev_arr,
                    la,
                    lo,
                    lv,
                    *targs.native_tail(_bat, su, sv, sw),
                ),
                nlev_out=targs.nlev_out,
                stddis_u=targs.stddis_u,
                stddis_v=targs.stddis_v,
                stddis_w=targs.stddis_w,
            )
        else:
            assert sp_info is not None
            sp_vals = _align_sp_array(
                sp_info,
                batch_dims=batch_dims,
                batch_shape=blk_batch_shape,
                horiz_dims=horiz_dims,
                flip_lon=flip_lon,
                drop_seam=drop_seam,
                selection=selection,
            )
            fn = _native_sl3d("sl3d_interpolate_hybrid")
            raw_b = _eval_query_chunks_single(
                q_size,
                q_batch,
                targs.qlat_rad,
                targs.qlon_rad,
                targs.qlev_flat,
                lambda la, lo, lv, su, sv, sw, _vals=vals, _sp=sp_vals, _bat=batched: fn(
                    _vals,
                    nloen_i32,
                    src_lats_rad,
                    lon0_rad,
                    lat_rev,
                    ak_arr,
                    bk_arr,
                    _sp,
                    la,
                    lo,
                    lv,
                    *targs.native_tail(_bat, su, sv, sw),
                ),
                nlev_out=targs.nlev_out,
                stddis_u=targs.stddis_u,
                stddis_v=targs.stddis_v,
                stddis_w=targs.stddis_w,
            )
        blk_out = _restore_vertical_axis(
            np.asarray(raw_b),
            batch_shape=blk_batch_shape,
            moved_q_shape=targs.moved_q_shape,
            v_axis=targs.v_axis,
        )
        if single_selection:
            out_arr = blk_out
        else:
            assert out_arr is not None
            idx = (
                tuple(selection.get(d, slice(None)) for d in batch_dims)
                + (slice(None),) * len(targs.q_shape)
            )
            out_arr[idx] = blk_out
    assert out_arr is not None
    default_q_dims = (
        ("points",)
        if len(targs.q_shape) == 1
        else tuple(f"point_dim_{i}" for i in range(len(targs.q_shape)))
    )
    q_dims, q_coords = _build_query_coords(
        targs.lat, targs.lon, targs.level, targs.q_shape, default_dims=default_q_dims
    )
    out_dims = batch_dims + q_dims
    coords: dict[str, Any] = {}
    for d in batch_dims:
        if d in da.coords:
            c = da.coords[d]
            coords[d] = (c.dims, c.values, dict(c.attrs))
    coords.update(q_coords)
    for cname, cval in da.coords.items():
        if cname in coords:
            continue
        if all(d in batch_dims for d in cval.dims):
            coords[str(cname)] = (cval.dims, cval.values, dict(cval.attrs))

    attrs = _strip_spatial_grid_attrs(da.attrs) if targs.keep_attrs else {}
    if targs.keep_attrs:
        attrs["sl3d_method"] = targs.method
        hist = _format_sl3d_history(
            "interpolate_3d_points",
            targs.method,
            targs.bounds,
            conserve_vertical=targs.conserve_vertical,
            comad=targs.comad,
            add=targs.add,
            two_dimensional=targs.two_dimensional,
        )
        attrs = append_history(attrs, hist)
    return _apply_out_dataarray(
        targs.out,
        out_arr,
        add=targs.add,
        dims=out_dims,
        coords=coords,
        name=da.name,
        attrs=attrs,
        xr_mod=xr,
    )


def _interpolate_3d_dataset(
    ds: xr.Dataset,
    targs: _Sl3dTargetArgs,
    *,
    variables,
) -> xr.Dataset:
    xr_mod = import_xarray()
    is_packed_hint = _infer_is_packed_hint(targs.source_grid, targs.source_pl)
    selected = _select_dataset_3d_vars(
        ds, variables, is_packed_hint=is_packed_hint, two_dimensional=targs.two_dimensional
    )

    ref_da, batch_dims, vert_dim, horiz_dims, promoted_2d = _resolve_da_labeled_dims(
        ds[selected[0]],
        is_packed_hint=is_packed_hint,
        two_dimensional=targs.two_dimensional,
    )
    ds_work = ds
    if promoted_2d:
        ds_work = ds.copy(deep=False)
        ds_work[selected[0]] = ref_da
    for name in selected[1:]:
        v_da, v_batch_dims, v_vert_dim, v_horiz_dims, v_prom = _resolve_da_labeled_dims(
            ds[name],
            is_packed_hint=is_packed_hint,
            two_dimensional=targs.two_dimensional,
        )
        if v_prom:
            if ds_work is ds:
                ds_work = ds.copy(deep=False)
            ds_work[name] = v_da
        if v_batch_dims != batch_dims or v_vert_dim != vert_dim or v_horiz_dims != horiz_dims:
            raise ValueError(
                f"Dataset variable {name!r} dims {ds[name].dims} are incompatible with {ds[selected[0]].dims}"
            )
    ds = ds_work
    if not targs.has_query_level and not promoted_2d:
        raise ValueError("level is required unless two_dimensional=True on a 2D surface field")
    eff_levels = targs.levels
    if (
        promoted_2d
        and eff_levels is None
        and targs.ak is None
        and targs.bk is None
        and targs.hybrid_coefficients is None
    ):
        eff_levels = np.array([0.0], dtype=np.float64)
    _, lat_rev, flip_lon, drop_seam, src_lats_rad, lon0_rad, nloen_i32 = _prepare_grid_meta(
        source_grid=targs.source_grid,
        source_lats=targs.source_lats,
        source_lons=targs.source_lons,
        source_pl=targs.source_pl,
        reference_da=ref_da,
        horiz_dims=horiz_dims,
    )
    vc_mode, lev_arr, ak_arr, bk_arr, sp_info = _resolve_vertical_spec(
        vertical_coord=targs.vertical_coord,
        levels=eff_levels,
        ak=targs.ak,
        bk=targs.bk,
        sp=targs.sp,
        hybrid_coefficients=targs.hybrid_coefficients,
        surface_pressure=targs.surface_pressure,
        vert_dim=vert_dim,
        reference_da=ref_da,
        dataset=ds,
    )

    batch_shape = tuple(ref_da.sizes[d] for d in batch_dims)
    nbatch = _prod(batch_shape) if len(batch_dims) > 0 else 1
    q_size = _prod(targs.q_shape)
    batched_flag = len(batch_dims) > 0

    selections, q_batch = _resolve_sl3d_batches(
        ref_da,
        batch_dims=batch_dims,
        vert_dim=vert_dim,
        horiz_dims=horiz_dims,
        chunks=targs.chunks,
        chunk_size=targs.chunk_size,
        n_fields=len(selected),
        q_size=q_size,
    )
    raw_results: list[np.ndarray | None] = [None] * len(selected)
    if (batched_flag and nbatch == 0) or q_size == 0:
        for idx, name in enumerate(selected):
            out_dt = np.float32 if ds[name].dtype == np.float32 else np.float64
            raw_results[idx] = np.empty(batch_shape + targs.q_shape, dtype=out_dt)
    else:
        single_selection = len(selections) == 1
        if not single_selection:
            for idx, name in enumerate(selected):
                out_dt = np.float32 if ds[name].dtype == np.float32 else np.float64
                raw_results[idx] = np.empty(batch_shape + targs.q_shape, dtype=out_dt)

        for selection in selections:
            ref_blk = ref_da.isel(selection) if selection else ref_da
            blk_batch_shape = tuple(ref_blk.sizes[d] for d in batch_dims)
            blk_nbatch = _prod(blk_batch_shape) if len(batch_dims) > 0 else 1
            sp_vals = None
            if vc_mode == "hybrid":
                assert sp_info is not None
                sp_vals = _align_sp_array(
                    sp_info,
                    batch_dims=batch_dims,
                    batch_shape=blk_batch_shape,
                    horiz_dims=horiz_dims,
                    flip_lon=flip_lon,
                    drop_seam=drop_seam,
                    selection=selection,
                )

            prepared_vals: list[np.ndarray] = []
            for name in selected:
                da_blk = ds[name].isel(selection) if selection else ds[name]
                vals, _, _ = _prepare_da_values(
                    da_blk,
                    batch_dims=batch_dims,
                    vert_dim=vert_dim,
                    horiz_dims=horiz_dims,
                    flip_lon=flip_lon,
                    drop_seam=drop_seam,
                )
                prepared_vals.append(vals)

            f32_idx = [i for i, v in enumerate(prepared_vals) if v.dtype == np.float32]
            f64_idx = [i for i, v in enumerate(prepared_vals) if v.dtype != np.float32]
            for idx_group in (f32_idx, f64_idx):
                if not idx_group:
                    continue
                group_vals = [prepared_vals[i] for i in idx_group]
                if vc_mode == "pressure":
                    press_many = _native_sl3d("sl3d_interpolate_pressure_many")
                    res_list = _eval_query_chunks_many(
                        len(idx_group),
                        q_size,
                        q_batch,
                        targs.qlat_rad,
                        targs.qlon_rad,
                        targs.qlev_flat,
                        lambda la, lo, lv, su, sv, sw, _gv=group_vals: press_many(
                            _gv,
                            nloen_i32,
                            src_lats_rad,
                            lon0_rad,
                            lat_rev,
                            lev_arr,
                            la,
                            lo,
                            lv,
                            *targs.native_tail(batched_flag, su, sv, sw),
                        ),
                        nlev_out=targs.nlev_out,
                        stddis_u=targs.stddis_u,
                        stddis_v=targs.stddis_v,
                        stddis_w=targs.stddis_w,
                    )
                else:
                    assert sp_vals is not None
                    hybrid_many = _native_sl3d("sl3d_interpolate_hybrid_many")
                    if sp_vals.ndim == len(horiz_dims):
                        res_list = _eval_query_chunks_many(
                            len(idx_group),
                            q_size,
                            q_batch,
                            targs.qlat_rad,
                            targs.qlon_rad,
                            targs.qlev_flat,
                            lambda la, lo, lv, su, sv, sw, _gv=group_vals, _sp=sp_vals: hybrid_many(
                                _gv,
                                nloen_i32,
                                src_lats_rad,
                                lon0_rad,
                                lat_rev,
                                ak_arr,
                                bk_arr,
                                _sp,
                                la,
                                lo,
                                lv,
                                *targs.native_tail(batched_flag, su, sv, sw),
                            ),
                            nlev_out=targs.nlev_out,
                            stddis_u=targs.stddis_u,
                            stddis_v=targs.stddis_v,
                            stddis_w=targs.stddis_w,
                        )
                    else:
                        sp_flat = (
                            sp_vals
                            if sp_vals.ndim == 1 + len(horiz_dims) and sp_vals.shape[0] == blk_nbatch
                            else sp_vals.reshape((blk_nbatch,) + sp_vals.shape[-len(horiz_dims) :])
                        )
                        per_var_slices: list[list[np.ndarray]] = [[] for _ in idx_group]
                        for b in range(blk_nbatch):
                            gv_b = [v[b] for v in group_vals]
                            res_b = _eval_query_chunks_many(
                                len(idx_group),
                                q_size,
                                q_batch,
                                targs.qlat_rad,
                                targs.qlon_rad,
                                targs.qlev_flat,
                                lambda la, lo, lv, su, sv, sw, _gvb=gv_b, _spb=sp_flat[b]: hybrid_many(
                                    _gvb,
                                    nloen_i32,
                                    src_lats_rad,
                                    lon0_rad,
                                    lat_rev,
                                    ak_arr,
                                    bk_arr,
                                    _spb,
                                    la,
                                    lo,
                                    lv,
                                    *targs.native_tail(False, su, sv, sw),
                                ),
                                nlev_out=targs.nlev_out,
                                stddis_u=targs.stddis_u,
                                stddis_v=targs.stddis_v,
                                stddis_w=targs.stddis_w,
                            )
                            for vi, arr_b in enumerate(res_b):
                                per_var_slices[vi].append(np.asarray(arr_b))
                        res_list = [np.stack(slices_v, axis=0) for slices_v in per_var_slices]

                idx_sel = (
                    tuple(selection.get(d, slice(None)) for d in batch_dims)
                    + (slice(None),) * len(targs.q_shape)
                )
                for idx_orig, res_arr in zip(idx_group, res_list):
                    blk_arr = _restore_vertical_axis(
                        np.asarray(res_arr),
                        batch_shape=blk_batch_shape,
                        moved_q_shape=targs.moved_q_shape,
                        v_axis=targs.v_axis,
                    )
                    if single_selection:
                        raw_results[idx_orig] = blk_arr
                    else:
                        dst_arr = raw_results[idx_orig]
                        assert dst_arr is not None
                        dst_arr[idx_sel] = blk_arr

    default_q_dims = (
        ("points",)
        if len(targs.q_shape) == 1
        else tuple(f"point_dim_{i}" for i in range(len(targs.q_shape)))
    )
    q_dims, q_coords = _build_query_coords(
        targs.lat, targs.lon, targs.level, targs.q_shape, default_dims=default_q_dims
    )
    out_dims = batch_dims + q_dims
    shared_coords: dict[str, Any] = {}
    for d in batch_dims:
        if d in ref_da.coords:
            c = ref_da.coords[d]
            shared_coords[d] = (c.dims, c.values, dict(c.attrs))
    shared_coords.update(q_coords)
    for cname, cval in ds.coords.items():
        if cname in shared_coords:
            continue
        if all(d in batch_dims for d in cval.dims):
            shared_coords[str(cname)] = (cval.dims, cval.values, dict(cval.attrs))

    ds_attrs = _strip_spatial_grid_attrs(ds.attrs) if targs.keep_attrs else {}
    if targs.keep_attrs:
        ds_attrs["sl3d_method"] = targs.method
        hist = _format_sl3d_history(
            "interpolate_3d_points",
            targs.method,
            targs.bounds,
            conserve_vertical=targs.conserve_vertical,
            comad=targs.comad,
            add=targs.add,
            two_dimensional=targs.two_dimensional,
        )
        ds_attrs = append_history(ds_attrs, hist)
    return _apply_out_dataset(
        targs.out,
        selected,
        raw_results,
        add=targs.add,
        out_dims=out_dims,
        shared_coords=shared_coords,
        ds_src=ds,
        keep_attrs=targs.keep_attrs,
        ds_attrs=ds_attrs,
        xr_mod=xr_mod,
    )


def _resolve_trajectory_time_axis(
    *,
    time_axis: int | str | None,
    data,
    lats,
    q_shape: tuple[int, ...],
    source_grid=None,
    source_pl=None,
    variables=None,
    two_dimensional: bool = False,
    has_vertical_source: bool = True,
) -> int | None:
    if time_axis is None:
        return None
    if isinstance(time_axis, int):
        ax = time_axis + len(q_shape) if time_axis < 0 else time_axis
        if ax < 0 or ax >= len(q_shape):
            raise ValueError(f"time_axis {time_axis} out of bounds for trajectory shape {q_shape}")
        return ax
    if isinstance(time_axis, str) and time_axis != "auto":
        if is_dataarray(lats) and time_axis in lats.dims:
            return lats.dims.index(time_axis)
        raise ValueError(f"time_axis={time_axis!r} not found in trajectory dims")

    is_packed_hint = _infer_is_packed_hint(source_grid, source_pl)
    # Auto mode: only pair when data clearly carries a time/batch dimension matching a trajectory axis.
    if is_dataarray(data) or is_dataset(data):
        if is_dataset(data):
            selected = _select_dataset_3d_vars(
                data, variables, is_packed_hint=is_packed_hint, two_dimensional=two_dimensional
            )
            ref = data[selected[0]]
        else:
            assert is_dataarray(data)
            ref = data
        if "time" not in ref.dims:
            return None
        n_time = ref.sizes["time"]
        if is_dataarray(lats) and "time" in lats.dims:
            if lats.sizes["time"] != n_time:
                raise ValueError(
                    f"trajectory 'time' size {lats.sizes['time']} does not match data 'time' size {n_time}"
                )
            return lats.dims.index("time")
        matches = [i for i, s in enumerate(q_shape) if s == n_time]
        if len(matches) == 1:
            return matches[0]
        if len(matches) > 1:
            return len(q_shape) - 1
        return None

    arr = np.asarray(data)
    if two_dimensional and not has_vertical_source:
        is_time_varying_np = (arr.ndim == 2 and is_packed_hint is True) or (
            arr.ndim == 3 and is_packed_hint is not True
        )
    else:
        is_time_varying_np = (arr.ndim == 3 and is_packed_hint is True) or (
            arr.ndim == 4 and is_packed_hint is not True
        )
    if is_time_varying_np and len(q_shape) >= 1:
        t_len = arr.shape[0]
        if len(q_shape) == 1:
            return 0 if q_shape[0] == t_len else None
        if len(q_shape) == 2:
            if q_shape[1] == t_len:
                return 1
            if q_shape[0] == t_len:
                return 0
            return None
        matches = [i for i, s in enumerate(q_shape) if s == t_len]
        if matches:
            return matches[-1]
    return None


def _slice_traj_stddis(val: Any, q_shape: tuple[int, ...], sl: tuple[Any, ...]) -> Any:
    if val is None:
        return None
    if not is_dataarray(val) and np.ndim(val) == 0:
        return val
    raw = val.values if is_dataarray(val) else np.asarray(val)
    if np.asarray(raw).shape == q_shape:
        return np.asarray(raw)[sl]
    return np.broadcast_to(np.asarray(raw, dtype=np.float64), q_shape)[sl]


@overload
def sample_trajectories(
    data: xr.Dataset,
    lats: ArrayLike,
    lons: ArrayLike,
    levels: ArrayLike | None = ...,
    *,
    source_grid: GridLike | None = ...,
    source_levels: ArrayLike | None = ...,
    ak: ArrayLike | None = ...,
    bk: ArrayLike | None = ...,
    sp: ArrayLike | None = ...,
    method: str = ...,
    stencil: str | None = ...,
    vertical_coord: str = ...,
    log_p: bool = ...,
    bounds: str = ...,
    time_axis: int | str | None = ...,
    dims: tuple[str, ...] | None = ...,
    variables: Sequence[str] | str | None = ...,
    source_lats: ArrayLike | None = ...,
    source_lons: ArrayLike | None = ...,
    source_pl: ArrayLike | None = ...,
    hybrid_coefficients: object = ...,
    surface_pressure: ArrayLike | None = ...,
    chunks: ChunkMapping | int | None = ...,
    chunk_size: int | None = ...,
    max_mem: int | float | str | None = ...,
    num_threads: int | None = ...,
    keep_attrs: bool = ...,
    conserve_vertical: bool = ...,
    vetah: ArrayLike | None = ...,
    comad: bool = ...,
    comad_horiz: bool = ...,
    comad_vert: bool = ...,
    stddis_u: ArrayLike | None = ...,
    stddis_v: ArrayLike | None = ...,
    stddis_w: ArrayLike | None = ...,
    add: bool = ...,
    out: FieldLike | None = ...,
    two_dimensional: bool = ...,
    budget: ResourceBudget | None = ...,
    policy: PlannerPolicy | Mapping[str, object] | str | None = ...,
) -> xr.Dataset: ...


@overload
def sample_trajectories(
    data: xr.DataArray,
    lats: ArrayLike,
    lons: ArrayLike,
    levels: ArrayLike | None = ...,
    *,
    source_grid: GridLike | None = ...,
    source_levels: ArrayLike | None = ...,
    ak: ArrayLike | None = ...,
    bk: ArrayLike | None = ...,
    sp: ArrayLike | None = ...,
    method: str = ...,
    stencil: str | None = ...,
    vertical_coord: str = ...,
    log_p: bool = ...,
    bounds: str = ...,
    time_axis: int | str | None = ...,
    dims: tuple[str, ...] | None = ...,
    variables: Sequence[str] | str | None = ...,
    source_lats: ArrayLike | None = ...,
    source_lons: ArrayLike | None = ...,
    source_pl: ArrayLike | None = ...,
    hybrid_coefficients: object = ...,
    surface_pressure: ArrayLike | None = ...,
    chunks: ChunkMapping | int | None = ...,
    chunk_size: int | None = ...,
    max_mem: int | float | str | None = ...,
    num_threads: int | None = ...,
    keep_attrs: bool = ...,
    conserve_vertical: bool = ...,
    vetah: ArrayLike | None = ...,
    comad: bool = ...,
    comad_horiz: bool = ...,
    comad_vert: bool = ...,
    stddis_u: ArrayLike | None = ...,
    stddis_v: ArrayLike | None = ...,
    stddis_w: ArrayLike | None = ...,
    add: bool = ...,
    out: FieldLike | None = ...,
    two_dimensional: bool = ...,
    budget: ResourceBudget | None = ...,
    policy: PlannerPolicy | Mapping[str, object] | str | None = ...,
) -> xr.DataArray: ...


@overload
def sample_trajectories(
    data: np.ndarray[Any, Any],
    lats: ArrayLike,
    lons: ArrayLike,
    levels: ArrayLike | None = ...,
    *,
    source_grid: GridLike | None = ...,
    source_levels: ArrayLike | None = ...,
    ak: ArrayLike | None = ...,
    bk: ArrayLike | None = ...,
    sp: ArrayLike | None = ...,
    method: str = ...,
    stencil: str | None = ...,
    vertical_coord: str = ...,
    log_p: bool = ...,
    bounds: str = ...,
    time_axis: int | str | None = ...,
    dims: tuple[str, ...] | None = ...,
    variables: Sequence[str] | str | None = ...,
    source_lats: ArrayLike | None = ...,
    source_lons: ArrayLike | None = ...,
    source_pl: ArrayLike | None = ...,
    hybrid_coefficients: object = ...,
    surface_pressure: ArrayLike | None = ...,
    chunks: ChunkMapping | int | None = ...,
    chunk_size: int | None = ...,
    max_mem: int | float | str | None = ...,
    num_threads: int | None = ...,
    keep_attrs: bool = ...,
    conserve_vertical: bool = ...,
    vetah: ArrayLike | None = ...,
    comad: bool = ...,
    comad_horiz: bool = ...,
    comad_vert: bool = ...,
    stddis_u: ArrayLike | None = ...,
    stddis_v: ArrayLike | None = ...,
    stddis_w: ArrayLike | None = ...,
    add: bool = ...,
    out: FieldLike | None = ...,
    two_dimensional: bool = ...,
    budget: ResourceBudget | None = ...,
    policy: PlannerPolicy | Mapping[str, object] | str | None = ...,
) -> NumpyArray: ...


def sample_trajectories(
    data: FieldLike,
    lats: ArrayLike,
    lons: ArrayLike,
    levels: ArrayLike | None = None,
    *,
    source_grid: GridLike | None = None,
    source_levels: ArrayLike | None = None,
    ak: ArrayLike | None = None,
    bk: ArrayLike | None = None,
    sp: ArrayLike | None = None,
    method: str = "cubic_qm",
    stencil: str | None = None,
    vertical_coord: str = "auto",
    log_p: bool = False,
    bounds: str = "clamp",
    time_axis: int | str | None = "auto",
    dims: tuple[str, ...] | None = None,
    variables: Sequence[str] | str | None = None,
    source_lats: ArrayLike | None = None,
    source_lons: ArrayLike | None = None,
    source_pl: ArrayLike | None = None,
    hybrid_coefficients: object = None,
    surface_pressure: ArrayLike | None = None,
    chunks: ChunkMapping | int | None = None,
    chunk_size: int | None = None,
    max_mem: int | float | str | None = None,
    num_threads: int | None = None,
    keep_attrs: bool = True,
    conserve_vertical: bool = False,
    vetah: ArrayLike | None = None,
    comad: bool = False,
    comad_horiz: bool = True,
    comad_vert: bool = True,
    stddis_u: ArrayLike | None = None,
    stddis_v: ArrayLike | None = None,
    stddis_w: ArrayLike | None = None,
    add: bool = False,
    out: FieldLike | None = None,
    two_dimensional: bool = False,
    budget: ResourceBudget | None = None,
    policy: PlannerPolicy | Mapping[str, object] | str | None = None,
) -> FieldLike:
    """Sample 3D or 4D atmospheric fields along Lagrangian trajectories or tracks.

    Supports ``(n_traj, n_time)``, ``(n_time, n_traj)``, or 1D ``(n_time,)``
    trajectories (Lagrangian air parcels, aircraft flights, radiosondes, or
    cyclone tracks) across static 3D fields ``(nlev, ...)`` and time-varying 4D
    fields ``(n_time, nlev, ...)``.

    When ``lats``/``lons``/``levels`` are ``xarray.DataArray`` objects (or when
    ``data`` is an ``xarray.DataArray`` / ``xarray.Dataset``), preserves
    ``trajectory`` and ``time`` dimensions, coordinates, and CF metadata
    attributes, and shares precomputed 3D stencil weights across ``Dataset``
    variables.
    """
    norm_method, norm_stencil = _normalize_method(method, stencil)
    norm_bounds = _normalize_bounds(bounds)
    vetah_arr = _normalize_vetah(vetah)
    has_query_levels = levels is not None
    eff_levels_coord: Any
    if not has_query_levels:
        if two_dimensional:
            eff_levels_coord = 0.0
        else:
            raise ValueError("levels is required unless two_dimensional=True on a 2D surface field")
    else:
        eff_levels_coord = levels
    if bool(conserve_vertical) and bool(two_dimensional):
        raise ValueError("two_dimensional=True cannot be combined with conserve_vertical=True")
    if bool(add) and out is None:
        raise ValueError("add=True requires an output accumulator `out`")
    if bool(comad) and norm_method != "linear":
        raise ValueError(
            "comad=True is only supported with linear ('linear', 'laitli', or 'laitlif') interpolation"
        )
    q_shape, _, _, _ = _broadcast_query_coords(lats, lons, eff_levels_coord)
    has_vertical_source = (
        source_levels is not None
        or ak is not None
        or bk is not None
        or hybrid_coefficients is not None
    )
    t_ax = _resolve_trajectory_time_axis(
        time_axis=time_axis,
        data=data,
        lats=lats,
        q_shape=q_shape,
        source_grid=source_grid,
        source_pl=source_pl,
        variables=variables,
        two_dimensional=bool(two_dimensional),
        has_vertical_source=has_vertical_source,
    )

    is_xr_data = is_dataarray(data) or is_dataset(data)
    is_xr_traj = is_dataarray(lats) or is_dataarray(lons) or is_dataarray(levels)

    if conserve_vertical and t_ax is not None:
        if norm_method not in _QM_METHODS:
            raise ValueError(
                "conserve_vertical=True requires a quasi-monotone method "
                f"('cubic_qm', 'vspcqm', or 'weno'), got {method!r}"
            )
        slice_shape = q_shape[:t_ax] + q_shape[t_ax + 1 :]
        if len(slice_shape) < 2:
            raise ValueError(
                "conserve_vertical=True requires columnar per-time trajectory targets "
                f"(at least 2D `(nlev_out, ...)`), got per-time shape {slice_shape}"
            )

    with _sl3d_budget_ctx(max_mem, budget=budget, policy=policy), scoped_threads(num_threads):
        # Static 3D (or broadcast batch) case: delegate directly to interpolate_3d_points.
        if t_ax is None:
            res_out = interpolate_3d_points(
                data,
                lats,
                lon=lons,
                level=levels,
                source_grid=source_grid,
                levels=source_levels,
                ak=ak,
                bk=bk,
                sp=sp,
                method=norm_method,
                stencil=norm_stencil,
                vertical_coord=vertical_coord,
                log_p=log_p,
                bounds=norm_bounds,
                variables=variables,
                source_lats=source_lats,
                source_lons=source_lons,
                source_pl=source_pl,
                hybrid_coefficients=hybrid_coefficients,
                surface_pressure=surface_pressure,
                chunks=chunks,
                chunk_size=chunk_size,
                keep_attrs=keep_attrs,
                conserve_vertical=conserve_vertical,
                vetah=vetah_arr,
                comad=comad,
                comad_horiz=comad_horiz,
                comad_vert=comad_vert,
                stddis_u=stddis_u,
                stddis_v=stddis_v,
                stddis_w=stddis_w,
                add=add,
                out=out,
                two_dimensional=two_dimensional,
            )
            if not is_xr_data or out is not None:
                return res_out
            # Refine point dimension names for trajectory convention if lats wasn't xarray.
            if not is_xr_traj:
                res_xr: Any = res_out
                q_trailing_ndim = sum(
                    1
                    for d in res_xr.dims
                    if d == "points" or str(d).startswith("point_dim_")
                )
                eff_shape = res_xr.shape[-q_trailing_ndim:] if q_trailing_ndim > 0 else ()
                if dims is not None:
                    default_dims = tuple(dims)
                elif len(eff_shape) == 1:
                    default_dims = ("time",)
                elif len(eff_shape) == 2:
                    default_dims = ("trajectory", "time")
                else:
                    default_dims = tuple(f"traj_dim_{i}" for i in range(len(eff_shape)))
                rename_map = {}
                if len(eff_shape) == 1 and "points" in res_xr.dims:
                    rename_map["points"] = default_dims[0]
                else:
                    for i, d_new in enumerate(default_dims):
                        old_d = f"point_dim_{i}"
                        if old_d in res_xr.dims and d_new not in res_xr.dims:
                            rename_map[old_d] = d_new
                if rename_map:
                    res_out = res_xr.rename(rename_map)
            return res_out

        # Time-paired 4D sampling: sample data[t] at trajectory slice t along `eff_t_ax`.
        (
            eff_lats,
            eff_lons,
            eff_levels,
            eff_su,
            eff_sv,
            eff_sw,
            eff_q_shape,
            eff_t_ax,
        ) = _reduce_query_two_dimensional(
            lats,
            lons,
            eff_levels_coord,
            stddis_u,
            stddis_v,
            stddis_w,
            two_dimensional=bool(two_dimensional),
            has_query_level=has_query_levels,
            t_ax=t_ax,
        )
        assert eff_t_ax is not None
        n_time = eff_q_shape[eff_t_ax]
        lat_raw = np.broadcast_to(
            eff_lats.values if is_dataarray(eff_lats) else np.asarray(eff_lats, dtype=np.float64),
            eff_q_shape,
        )
        lon_raw = np.broadcast_to(
            eff_lons.values if is_dataarray(eff_lons) else np.asarray(eff_lons, dtype=np.float64),
            eff_q_shape,
        )
        lev_raw = np.broadcast_to(
            eff_levels.values
            if is_dataarray(eff_levels)
            else np.asarray(eff_levels, dtype=np.float64),
            eff_q_shape,
        )

        if not is_xr_data:
            arr = np.asarray(data)
            if arr.shape[0] != n_time:
                raise ValueError(
                    f"data time axis length {arr.shape[0]} does not match trajectory time length {n_time}"
                )
            if not has_query_levels:
                is_packed_np, _, _, _, _, _, _ = _prepare_grid_meta(
                    source_grid=source_grid,
                    source_lats=source_lats,
                    source_lons=source_lons,
                    source_pl=source_pl,
                    reference_da=None,
                    horiz_dims=None,
                )
                if arr.ndim != (2 if is_packed_np else 3):
                    raise ValueError(
                        "level is required unless two_dimensional=True on a 2D surface field"
                    )
            if n_time == 0:
                out_dt = np.dtype(np.float32 if arr.dtype == np.float32 else np.float64)
                empty_res = np.empty(eff_q_shape, dtype=out_dt)
                if out is not None:
                    buf = _validate_out_array_buffer(out, eff_q_shape, out_dt)
                    return buf
                return empty_res
            sp_obj = sp if sp is not None else surface_pressure
            sp_norm = None if sp_obj is None else normalize_surface_pressure_to_pa(sp_obj, update_attrs=False)
            sp_arr = None if sp_norm is None else np.asarray(sp_norm.values if is_dataarray(sp_norm) else sp_norm)
            sp_time_varying = sp_arr is not None and sp_arr.ndim == arr.ndim - 1 and sp_arr.shape[0] == n_time
            slices = []
            for t in range(n_time):
                sl = (
                    (slice(None),) * eff_t_ax
                    + (t,)
                    + (slice(None),) * (len(eff_q_shape) - eff_t_ax - 1)
                )
                out_t = _interpolate_3d_points_impl(
                    arr[t],
                    lat_raw[sl],
                    lon_raw[sl],
                    lev_raw[sl] if has_query_levels else 0.0,
                    source_grid=source_grid,
                    levels=source_levels,
                    ak=ak,
                    bk=bk,
                    sp=sp_arr[t] if (sp_time_varying and sp_arr is not None) else sp_arr,
                    norm_method=norm_method,
                    norm_stencil=norm_stencil,
                    vertical_coord=vertical_coord,
                    log_p=bool(log_p),
                    norm_bounds=norm_bounds,
                    batch_fields=False,
                    variables=None,
                    source_lats=source_lats,
                    source_lons=source_lons,
                    source_pl=source_pl,
                    hybrid_coefficients=hybrid_coefficients,
                    surface_pressure=None,
                    chunks=chunks,
                    chunk_size=chunk_size,
                    max_mem=None,
                    num_threads=None,
                    keep_attrs=False,
                    conserve_vertical=bool(conserve_vertical),
                    vetah_arr=vetah_arr,
                    comad=bool(comad),
                    comad_horiz=bool(comad_horiz),
                    comad_vert=bool(comad_vert),
                    stddis_u=_slice_traj_stddis(eff_su, eff_q_shape, sl),
                    stddis_v=_slice_traj_stddis(eff_sv, eff_q_shape, sl),
                    stddis_w=_slice_traj_stddis(eff_sw, eff_q_shape, sl),
                    add=False,
                    out=None,
                    two_dimensional=bool(two_dimensional),
                    budget=None,
                    policy=None,
                    has_query_level=has_query_levels,
                )
                slices.append(out_t)
            stacked = np.stack(slices, axis=eff_t_ax)
            if out is not None:
                buf = _validate_out_array_buffer(out, stacked.shape, stacked.dtype)
                if add:
                    buf += stacked
                else:
                    buf[...] = stacked
                return buf
            return stacked

        xr = import_xarray()
        is_packed_hint = _infer_is_packed_hint(source_grid, source_pl)
        sp_obj = sp if sp is not None else surface_pressure
        if is_dataset(data):
            selected = _select_dataset_3d_vars(
                data, variables, is_packed_hint=is_packed_hint, two_dimensional=two_dimensional
            )
            ref = data[selected[0]]
        else:
            selected = None
            ref = cast("_XrDataArray", data)

        time_dim = "time" if "time" in ref.dims else ref.dims[0]
        if ref.sizes[time_dim] != n_time:
            raise ValueError(
                f"data dim {time_dim!r} length {ref.sizes[time_dim]} does not match trajectory time length {n_time}"
            )
        if not has_query_levels:
            if n_time > 0:
                ref_no_t = ref.isel({time_dim: 0})
            else:
                non_t_dims = tuple(d for d in ref.dims if d != time_dim)
                non_t_shape = tuple(ref.sizes[d] for d in non_t_dims)
                ref_no_t = xr.DataArray(
                    np.broadcast_to(np.empty((), dtype=ref.dtype), non_t_shape),
                    dims=non_t_dims,
                    attrs=ref.attrs,
                )
            _, _, _, _, ref_promoted_2d = _resolve_da_labeled_dims(
                ref_no_t,
                is_packed_hint=is_packed_hint,
                two_dimensional=True,
            )
            if not ref_promoted_2d:
                raise ValueError(
                    "level is required unless two_dimensional=True on a 2D surface field"
                )

        sp_has_time = is_dataarray(sp_obj) and time_dim in sp_obj.dims
        if sp_obj is None and is_dataset(data):
            cand_sp = _find_surface_pressure_in_dataset(data)
            if cand_sp is not None and time_dim in cand_sp.dims:
                sp_obj = cand_sp
                sp_has_time = True

        if is_dataset(data):
            assert selected is not None
            keep_vars = list(selected)
            for aux in sorted(_hybrid_aux_var_names(data)):
                if aux in data.data_vars and aux not in keep_vars:
                    keep_vars.append(aux)
            sub_data = data[keep_vars]
            var_lists: dict[str, list[np.ndarray]] = {name: [] for name in selected}
            for t in range(n_time):
                sl = (
                    (slice(None),) * eff_t_ax
                    + (t,)
                    + (slice(None),) * (len(eff_q_shape) - eff_t_ax - 1)
                )
                ds_t = sub_data.isel({time_dim: t})
                sp_t = cast("_XrDataArray", sp_obj).isel({time_dim: t}) if sp_has_time else sp_obj
                out_ds_t = _interpolate_3d_points_impl(
                    ds_t,
                    lat_raw[sl],
                    lon_raw[sl],
                    lev_raw[sl] if has_query_levels else 0.0,
                    source_grid=source_grid,
                    levels=source_levels,
                    ak=ak,
                    bk=bk,
                    sp=sp_t,
                    norm_method=norm_method,
                    norm_stencil=norm_stencil,
                    vertical_coord=vertical_coord,
                    log_p=bool(log_p),
                    norm_bounds=norm_bounds,
                    batch_fields=None,
                    variables=selected,
                    source_lats=source_lats,
                    source_lons=source_lons,
                    source_pl=source_pl,
                    hybrid_coefficients=hybrid_coefficients,
                    surface_pressure=None,
                    chunks=chunks,
                    chunk_size=chunk_size,
                    max_mem=None,
                    num_threads=None,
                    keep_attrs=keep_attrs,
                    conserve_vertical=bool(conserve_vertical),
                    vetah_arr=vetah_arr,
                    comad=bool(comad),
                    comad_horiz=bool(comad_horiz),
                    comad_vert=bool(comad_vert),
                    stddis_u=_slice_traj_stddis(eff_su, eff_q_shape, sl),
                    stddis_v=_slice_traj_stddis(eff_sv, eff_q_shape, sl),
                    stddis_w=_slice_traj_stddis(eff_sw, eff_q_shape, sl),
                    add=False,
                    out=None,
                    two_dimensional=bool(two_dimensional),
                    budget=None,
                    policy=None,
                    has_query_level=has_query_levels,
                )
                for name in selected:
                    var_lists[name].append(out_ds_t[name].values)

            default_dims = _default_traj_dims(eff_q_shape, eff_t_ax, dims)
            out_dims, coords = _build_query_coords(
                eff_lats,
                lon_raw if not is_dataarray(eff_lons) else eff_lons,
                lev_raw if not is_dataarray(eff_levels) else eff_levels,
                eff_q_shape,
                default_dims=default_dims,
            )
            if time_dim in ref.coords and out_dims[eff_t_ax] not in coords:
                c = ref.coords[time_dim]
                coords[out_dims[eff_t_ax]] = (out_dims[eff_t_ax], c.values, dict(c.attrs))
            raw_ds_results: list[np.ndarray | None] = []
            for name in selected:
                if n_time == 0:
                    v_dt = np.float32 if data[name].dtype == np.float32 else np.float64
                    stacked = np.empty(eff_q_shape, dtype=v_dt)
                else:
                    stacked = np.stack(var_lists[name], axis=eff_t_ax)
                raw_ds_results.append(stacked)
            ds_attrs = _strip_spatial_grid_attrs(data.attrs) if keep_attrs else {}
            if keep_attrs:
                ds_attrs["sl3d_method"] = norm_method
                hist = _format_sl3d_history(
                    "sample_trajectories",
                    norm_method,
                    norm_bounds,
                    conserve_vertical=conserve_vertical,
                    comad=comad,
                    add=add,
                    two_dimensional=two_dimensional,
                )
                ds_attrs = append_history(ds_attrs, hist)
            return _apply_out_dataset(
                out,
                selected,
                raw_ds_results,
                add=add,
                out_dims=out_dims,
                shared_coords=coords,
                ds_src=data,
                keep_attrs=keep_attrs,
                ds_attrs=ds_attrs,
                xr_mod=xr,
            )

        if n_time == 0:
            da_dt = np.float32 if data.dtype == np.float32 else np.float64
            stacked = np.empty(eff_q_shape, dtype=da_dt)
        else:
            slices = []
            for t in range(n_time):
                sl = (
                    (slice(None),) * eff_t_ax
                    + (t,)
                    + (slice(None),) * (len(eff_q_shape) - eff_t_ax - 1)
                )
                da_t = ref.isel({time_dim: t})
                sp_t = cast("_XrDataArray", sp_obj).isel({time_dim: t}) if sp_has_time else sp_obj
                out_t = _interpolate_3d_points_impl(
                    da_t,
                    lat_raw[sl],
                    lon_raw[sl],
                    lev_raw[sl] if has_query_levels else 0.0,
                    source_grid=source_grid,
                    levels=source_levels,
                    ak=ak,
                    bk=bk,
                    sp=sp_t,
                    norm_method=norm_method,
                    norm_stencil=norm_stencil,
                    vertical_coord=vertical_coord,
                    log_p=bool(log_p),
                    norm_bounds=norm_bounds,
                    batch_fields=None,
                    variables=None,
                    source_lats=source_lats,
                    source_lons=source_lons,
                    source_pl=source_pl,
                    hybrid_coefficients=hybrid_coefficients,
                    surface_pressure=None,
                    chunks=chunks,
                    chunk_size=chunk_size,
                    max_mem=None,
                    num_threads=None,
                    keep_attrs=keep_attrs,
                    conserve_vertical=bool(conserve_vertical),
                    vetah_arr=vetah_arr,
                    comad=bool(comad),
                    comad_horiz=bool(comad_horiz),
                    comad_vert=bool(comad_vert),
                    stddis_u=_slice_traj_stddis(eff_su, eff_q_shape, sl),
                    stddis_v=_slice_traj_stddis(eff_sv, eff_q_shape, sl),
                    stddis_w=_slice_traj_stddis(eff_sw, eff_q_shape, sl),
                    add=False,
                    out=None,
                    two_dimensional=bool(two_dimensional),
                    budget=None,
                    policy=None,
                    has_query_level=has_query_levels,
                )
                slices.append(out_t.values)
            stacked = np.stack(slices, axis=eff_t_ax)
        default_dims = _default_traj_dims(eff_q_shape, eff_t_ax, dims)
        out_dims, coords = _build_query_coords(
            eff_lats,
            eff_lons,
            eff_levels,
            eff_q_shape,
            default_dims=default_dims,
        )
        if time_dim in ref.coords and out_dims[eff_t_ax] not in coords:
            c = ref.coords[time_dim]
            coords[out_dims[eff_t_ax]] = (out_dims[eff_t_ax], c.values, dict(c.attrs))
        attrs = _strip_spatial_grid_attrs(ref.attrs) if keep_attrs else {}
        if keep_attrs:
            attrs["sl3d_method"] = norm_method
            hist = _format_sl3d_history(
                "sample_trajectories",
                norm_method,
                norm_bounds,
                conserve_vertical=conserve_vertical,
                comad=comad,
                add=add,
                two_dimensional=two_dimensional,
            )
            attrs = append_history(attrs, hist)
        return _apply_out_dataarray(
            out,
            stacked,
            add=add,
            dims=out_dims,
            coords=coords,
            name=ref.name,
            attrs=attrs,
            xr_mod=xr,
        )


def _default_traj_dims(
    q_shape: tuple[int, ...],
    t_ax: int,
    dims: tuple[str, ...] | None,
) -> tuple[str, ...]:
    if dims is not None:
        return tuple(dims)
    if len(q_shape) == 1:
        return ("time",)
    if len(q_shape) == 2:
        return ("time", "trajectory") if t_ax == 0 else ("trajectory", "time")
    return tuple("time" if i == t_ax else f"traj_dim_{i}" for i in range(len(q_shape)))
