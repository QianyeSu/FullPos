"""3D OpenIFS Semi-Lagrangian point and trajectory interpolation (LAITLI / LAITRI / LAITRIQM3D / LAITVSPCQM / LAITRI_WENO)."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

import numpy as np

from .._resource_budget import scoped_threads
from .._xarray_compat import import_xarray, is_dataarray, is_dataset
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
from ._hybrid import (
    _HYBRID_DIM_CANDIDATES,
    _dataset_has_hybrid_coeffs,
    _find_hybrid_dim,
    _find_surface_pressure_in_dataset,
    _hybrid_aux_var_names,
    _is_cf_hybrid_coord,
    _is_lnsp_dataarray,
    _parse_hybrid_coeffs,
    _pressure_unit_scale_to_pa,
    _resolve_hybrid_coeffs_from_context,
)
from .column_integral import (
    _auto_lead_chunks_for_budget,
    _budget_ctx,
    _leading_chunk_selections,
    _resolve_col_batch_size,
)

if TYPE_CHECKING:
    import xarray as xr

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


def _find_labeled_dims(
    da: xr.DataArray,
    *,
    is_packed_hint: bool | None = None,
) -> tuple[tuple[str, ...], str, tuple[str, ...]]:
    """Return `(batch_dims, vert_dim, horiz_dims)` for an xarray DataArray."""
    dims = tuple(str(d) for d in da.dims)
    lat_dim = _find_first_dim(dims, _LAT_DIM_CANDIDATES)
    lon_dim = _find_first_dim(dims, _LON_DIM_CANDIDATES)
    packed_dim = _find_first_dim(dims, _PACKED_DIM_CANDIDATES)

    if is_packed_hint is True and packed_dim is not None:
        horiz_dims: tuple[str, ...] = (packed_dim,)
    elif is_packed_hint is False and lat_dim is not None and lon_dim is not None:
        horiz_dims = (lat_dim, lon_dim)
    elif lat_dim is not None and lon_dim is not None:
        horiz_dims = (lat_dim, lon_dim)
    elif packed_dim is not None:
        horiz_dims = (packed_dim,)
    else:
        raise ValueError(
            f"cannot infer horizontal dimensions from DataArray dims {dims}; expected ('latitude', 'longitude') or ('values',)"
        )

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


def _select_dataset_3d_vars(
    ds: xr.Dataset,
    variables,
    *,
    is_packed_hint: bool | None = None,
) -> list[str]:
    """Select 3D/4D vertical-coordinate variables from an xarray Dataset."""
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
    for name, da in ds.data_vars.items():
        if name in skip_vars or da.ndim < 2:
            continue
        try:
            _, v_dim, _ = _find_labeled_dims(da, is_packed_hint=is_packed_hint)
        except ValueError:
            continue
        parsed_dims.append((str(name), v_dim))

    if not parsed_dims:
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
            lev_arr = np.asarray(levels, dtype=np.float64).reshape(-1)
        elif reference_da is not None and vert_dim is not None and vert_dim in reference_da.coords:
            lev_arr = np.asarray(reference_da.coords[vert_dim].values, dtype=np.float64).reshape(-1)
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
        else:
            arr = sub_obj.values
        sp_vals = np.exp(arr) if is_lnsp else np.asarray(arr)
        if not is_lnsp:
            scale = _pressure_unit_scale_to_pa(getattr(sp_obj, "attrs", {}).get("units"))
            if scale is not None and scale != 1.0:
                sp_vals = sp_vals * scale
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
    if batch_dims:
        exclude_dims = (vert_dim, *horiz_dims)
        explicit_chunks: dict[str, int] | None = None
        if isinstance(chunks, Mapping):
            explicit_chunks = {
                str(k): int(v) for k, v in chunks.items() if str(k) in batch_dims and int(v) > 0
            }
        elif isinstance(chunks, int) and int(chunks) > 0:
            explicit_chunks = {batch_dims[0]: int(chunks)}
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
    lev_raw = level.values if is_dataarray(level) else np.asarray(level)

    if len(q_shape) == 1:
        if np.ndim(lat_raw) == 0 and np.ndim(lon_raw) == 0:
            v_axis = 0
        else:
            raise ValueError(
                "conserve_vertical=True requires columnar target points (at least 2D `(nlev_out, ...)` "
                f"or a 1D vertical profile with scalar lat/lon), got 1D query shape {q_shape}"
            )
    else:
        v_axis_opt: int | None = None
        if is_dataarray(level) and level.ndim == len(q_shape):
            v_dim = _find_first_dim(tuple(str(d) for d in level.dims), _VERTICAL_DIM_CANDIDATES)
            if v_dim is not None:
                v_axis_opt = level.dims.index(v_dim)
        if v_axis_opt is None:
            ndim = len(q_shape)
            lat_pad = (1,) * (ndim - np.ndim(lat_raw)) + np.shape(lat_raw)
            lon_pad = (1,) * (ndim - np.ndim(lon_raw)) + np.shape(lon_raw)
            lev_pad = (1,) * (ndim - np.ndim(lev_raw)) + np.shape(lev_raw)
            vert_axes = [
                ax
                for ax in range(ndim)
                if lat_pad[ax] == 1 and lon_pad[ax] == 1 and lev_pad[ax] == q_shape[ax]
            ]
            v_axis = vert_axes[0] if vert_axes else 0
        else:
            v_axis = v_axis_opt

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


def apply_qm_limiter(
    field,
    field_min,
    field_max,
    *,
    vetah=None,
    conserve_vertical: bool = True,
    dim: str | None = None,
    axis: int = 0,
    num_threads: int | None = None,
    keep_attrs: bool = True,
):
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
    is_xr = is_dataarray(field)

    if is_xr:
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

    if not is_xr:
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
) -> np.ndarray:
    if q_batch >= q_size or q_size == 0:
        return np.asarray(run_fn(qlat_rad, qlon_rad, qlev_flat))
    if nlev_out is not None:
        ncol_out = q_size // nlev_out
        col_batch = max(1, q_batch // nlev_out)
        if col_batch >= ncol_out or ncol_out <= 1:
            return np.asarray(run_fn(qlat_rad, qlon_rad, qlev_flat))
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
                )
            )
            parts.append(res.reshape(res.shape[:-1] + (nlev_out, c1 - c0)))
        merged = np.concatenate(parts, axis=-1)
        return merged.reshape(merged.shape[:-2] + (q_size,))
    parts = [
        np.asarray(run_fn(qlat_rad[q0:q1], qlon_rad[q0:q1], qlev_flat[q0:q1]))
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
) -> list[np.ndarray]:
    if q_batch >= q_size or q_size == 0:
        return [np.asarray(r) for r in run_fn(qlat_rad, qlon_rad, qlev_flat)]
    if nlev_out is not None:
        ncol_out = q_size // nlev_out
        col_batch = max(1, q_batch // nlev_out)
        if col_batch >= ncol_out or ncol_out <= 1:
            return [np.asarray(r) for r in run_fn(qlat_rad, qlon_rad, qlev_flat)]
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
        for vi, arr_chunk in enumerate(run_fn(qlat_rad[q0:q1], qlon_rad[q0:q1], qlev_flat[q0:q1])):
            per_var[vi].append(np.asarray(arr_chunk))
    return [np.concatenate(parts, axis=-1) for parts in per_var]


def interpolate_3d_points(
    data,
    lat,
    lon,
    level,
    *,
    source_grid=None,
    levels=None,
    ak=None,
    bk=None,
    sp=None,
    method: str = "cubic_qm",
    stencil: str | None = None,
    vertical_coord: str = "auto",
    log_p: bool = False,
    bounds: str = "clamp",
    batch_fields: bool | None = None,
    variables=None,
    source_lats=None,
    source_lons=None,
    source_pl=None,
    hybrid_coefficients=None,
    surface_pressure=None,
    chunks: Any = None,
    chunk_size: int | None = None,
    max_mem: int | float | str | None = None,
    num_threads: int | None = None,
    keep_attrs: bool = True,
    conserve_vertical: bool = False,
    vetah=None,
):
    """Interpolate 3D or batched 4D atmospheric fields at arbitrary ``(lat, lon, level)`` points.

    Uses the Pure-Rust OpenIFS CY49R1 Semi-Lagrangian engine with across-pole
    ``SLEXTPOL`` virtual rows and periodic longitude wrapping:

    * ``"linear"`` / ``"laitli"``: OpenIFS ``LAITLI`` (8-point trilinear).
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

    Supports NumPy arrays (single 3D ``(nlev, ...)`` or batched 4D ``(nbatch, nlev, ...)``,
    or packed reduced Gaussian ``(nlev, npoints)`` / ``(nbatch, nlev, npoints)``) and
    ``xarray.DataArray`` / ``xarray.Dataset`` (Dataset variables share precomputed 3D
    stencil weights once via ``Sl3dPlan``).
    """
    norm_method, norm_stencil = _normalize_method(method, stencil)
    norm_bounds = _normalize_bounds(bounds)
    vetah_arr = _normalize_vetah(vetah)
    q_shape, qlat_rad, qlon_rad, qlev_flat = _broadcast_query_coords(lat, lon, level)
    v_axis, nlev_out, vetah_arr = _resolve_conserving_target(
        lat,
        lon,
        level,
        q_shape,
        norm_method,
        bool(conserve_vertical),
        vetah_arr,
    )
    qlat_rad, qlon_rad, qlev_flat, moved_q_shape = _reorder_query_for_vertical(
        qlat_rad, qlon_rad, qlev_flat, q_shape, v_axis
    )

    with _budget_ctx(max_mem), scoped_threads(num_threads):
        if is_dataset(data):
            return _interpolate_3d_dataset(
                data,
                lat=lat,
                lon=lon,
                level=level,
                q_shape=q_shape,
                moved_q_shape=moved_q_shape,
                v_axis=v_axis,
                nlev_out=nlev_out,
                conserve_vertical=bool(conserve_vertical),
                vetah_arr=vetah_arr,
                qlat_rad=qlat_rad,
                qlon_rad=qlon_rad,
                qlev_flat=qlev_flat,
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
                variables=variables,
                source_lats=source_lats,
                source_lons=source_lons,
                source_pl=source_pl,
                hybrid_coefficients=hybrid_coefficients,
                surface_pressure=surface_pressure,
                chunks=chunks,
                chunk_size=chunk_size,
                keep_attrs=keep_attrs,
            )

        if is_dataarray(data):
            return _interpolate_3d_dataarray(
                data,
                lat=lat,
                lon=lon,
                level=level,
                q_shape=q_shape,
                moved_q_shape=moved_q_shape,
                v_axis=v_axis,
                nlev_out=nlev_out,
                conserve_vertical=bool(conserve_vertical),
                vetah_arr=vetah_arr,
                qlat_rad=qlat_rad,
                qlon_rad=qlon_rad,
                qlev_flat=qlev_flat,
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
                batch_fields=batch_fields,
                source_lats=source_lats,
                source_lons=source_lons,
                source_pl=source_pl,
                hybrid_coefficients=hybrid_coefficients,
                surface_pressure=surface_pressure,
                chunks=chunks,
                chunk_size=chunk_size,
                keep_attrs=keep_attrs,
            )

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

        if batch_fields is None:
            if is_packed:
                if arr.ndim == 2:
                    batched = False
                elif arr.ndim == 3:
                    batched = True
                else:
                    raise ValueError(
                        f"packed NumPy data must be 2D (nlev, npts) or 3D (nbatch, nlev, npts), got shape {arr.shape}"
                    )
            else:
                if arr.ndim == 3:
                    batched = False
                elif arr.ndim == 4:
                    batched = True
                else:
                    raise ValueError(
                        f"regular NumPy data must be 3D (nlev, nlat, nlon) or 4D (nbatch, nlev, nlat, nlon), got shape {arr.shape}"
                    )
        else:
            batched = bool(batch_fields)

        arr = _apply_lon_slice_if_needed(arr, flip_lon, drop_seam)
        vc_mode, lev_arr, ak_arr, bk_arr, sp_info = _resolve_vertical_spec(
            vertical_coord=vertical_coord,
            levels=levels,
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

        if vc_mode == "pressure":
            fn = _native_sl3d("sl3d_interpolate_pressure")
            raw = _eval_query_chunks_single(
                q_size,
                q_batch,
                qlat_rad,
                qlon_rad,
                qlev_flat,
                lambda la, lo, lv: fn(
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
                ),
                nlev_out=nlev_out,
            )
        else:
            assert sp_info is not None
            sp_raw_v = sp_info[0]
            if sp_raw_v is None:
                raw_da = sp_info[2].values
                sp_raw_v = np.exp(raw_da) if sp_info[3] else np.asarray(raw_da)
            sp_vals = _apply_lon_slice_if_needed(sp_raw_v, flip_lon, drop_seam)
            fn = _native_sl3d("sl3d_interpolate_hybrid")
            raw = _eval_query_chunks_single(
                q_size,
                q_batch,
                qlat_rad,
                qlon_rad,
                qlev_flat,
                lambda la, lo, lv: fn(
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
                ),
                nlev_out=nlev_out,
            )

        batch_shape = (arr.shape[0],) if batched else ()
        return _restore_vertical_axis(
            np.asarray(raw),
            batch_shape=batch_shape,
            moved_q_shape=moved_q_shape,
            v_axis=v_axis,
        )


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


def _interpolate_3d_dataarray(
    da: xr.DataArray,
    *,
    lat,
    lon,
    level,
    q_shape: tuple[int, ...],
    moved_q_shape: tuple[int, ...],
    v_axis: int | None,
    nlev_out: int | None,
    conserve_vertical: bool,
    vetah_arr: np.ndarray | None,
    qlat_rad: np.ndarray,
    qlon_rad: np.ndarray,
    qlev_flat: np.ndarray,
    source_grid,
    levels,
    ak,
    bk,
    sp,
    method: str,
    stencil: str | None,
    vertical_coord: str,
    log_p: bool,
    bounds: str,
    batch_fields: bool | None,
    source_lats,
    source_lons,
    source_pl,
    hybrid_coefficients,
    surface_pressure,
    chunks: Any = None,
    chunk_size: int | None = None,
    keep_attrs: bool,
) -> xr.DataArray:
    xr = import_xarray()
    is_packed_hint = _infer_is_packed_hint(source_grid, source_pl)
    batch_dims, vert_dim, horiz_dims = _find_labeled_dims(da, is_packed_hint=is_packed_hint)
    if batch_fields is False and len(batch_dims) > 0:
        raise ValueError(f"batch_fields=False conflicts with leading batch dims {batch_dims}")
    if batch_fields is True and len(batch_dims) == 0:
        raise ValueError("batch_fields=True requires at least one leading batch dimension")

    _, lat_rev, flip_lon, drop_seam, src_lats_rad, lon0_rad, nloen_i32 = _prepare_grid_meta(
        source_grid=source_grid,
        source_lats=source_lats,
        source_lons=source_lons,
        source_pl=source_pl,
        reference_da=da,
        horiz_dims=horiz_dims,
    )
    vc_mode, lev_arr, ak_arr, bk_arr, sp_info = _resolve_vertical_spec(
        vertical_coord=vertical_coord,
        levels=levels,
        ak=ak,
        bk=bk,
        sp=sp,
        hybrid_coefficients=hybrid_coefficients,
        surface_pressure=surface_pressure,
        vert_dim=vert_dim,
        reference_da=da,
        dataset=None,
    )

    q_size = _prod(q_shape)
    selections, q_batch = _resolve_sl3d_batches(
        da,
        batch_dims=batch_dims,
        vert_dim=vert_dim,
        horiz_dims=horiz_dims,
        chunks=chunks,
        chunk_size=chunk_size,
        n_fields=1,
        q_size=q_size,
    )
    full_batch_shape = tuple(da.sizes[d] for d in batch_dims)
    out_dtype = np.dtype(np.float32) if da.dtype == np.float32 else np.dtype(np.float64)
    single_selection = len(selections) == 1
    out_arr = None if single_selection else np.empty(full_batch_shape + q_shape, dtype=out_dtype)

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
                qlat_rad,
                qlon_rad,
                qlev_flat,
                lambda la, lo, lv, _vals=vals, _bat=batched: fn(
                    _vals,
                    nloen_i32,
                    src_lats_rad,
                    lon0_rad,
                    lat_rev,
                    lev_arr,
                    la,
                    lo,
                    lv,
                    method,
                    log_p,
                    bounds,
                    _bat,
                    stencil,
                    conserve_vertical,
                    vetah_arr,
                    nlev_out,
                ),
                nlev_out=nlev_out,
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
                qlat_rad,
                qlon_rad,
                qlev_flat,
                lambda la, lo, lv, _vals=vals, _sp=sp_vals, _bat=batched: fn(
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
                    method,
                    log_p,
                    bounds,
                    _bat,
                    stencil,
                    conserve_vertical,
                    vetah_arr,
                    nlev_out,
                ),
                nlev_out=nlev_out,
            )
        blk_out = _restore_vertical_axis(
            np.asarray(raw_b),
            batch_shape=blk_batch_shape,
            moved_q_shape=moved_q_shape,
            v_axis=v_axis,
        )
        if single_selection:
            out_arr = blk_out
        else:
            assert out_arr is not None
            idx = tuple(selection.get(d, slice(None)) for d in batch_dims) + (slice(None),) * len(q_shape)
            out_arr[idx] = blk_out
    assert out_arr is not None
    default_q_dims = (
        ("points",) if len(q_shape) == 1 else tuple(f"point_dim_{i}" for i in range(len(q_shape)))
    )
    q_dims, q_coords = _build_query_coords(
        lat, lon, level, q_shape, default_dims=default_q_dims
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

    attrs = _strip_spatial_grid_attrs(da.attrs) if keep_attrs else {}
    if keep_attrs:
        attrs["sl3d_method"] = method
        hist = f"fullpos interpolate_3d_points method={method} bounds={bounds}"
        if conserve_vertical:
            hist += " conserve_vertical=True"
        attrs = append_history(attrs, hist)
    return xr.DataArray(out_arr, dims=out_dims, coords=coords, name=da.name, attrs=attrs)


def _interpolate_3d_dataset(
    ds: xr.Dataset,
    *,
    lat,
    lon,
    level,
    q_shape: tuple[int, ...],
    moved_q_shape: tuple[int, ...],
    v_axis: int | None,
    nlev_out: int | None,
    conserve_vertical: bool,
    vetah_arr: np.ndarray | None,
    qlat_rad: np.ndarray,
    qlon_rad: np.ndarray,
    qlev_flat: np.ndarray,
    source_grid,
    levels,
    ak,
    bk,
    sp,
    method: str,
    stencil: str | None,
    vertical_coord: str,
    log_p: bool,
    bounds: str,
    variables,
    source_lats,
    source_lons,
    source_pl,
    hybrid_coefficients,
    surface_pressure,
    chunks: Any = None,
    chunk_size: int | None = None,
    keep_attrs: bool,
) -> xr.Dataset:
    xr_mod = import_xarray()
    is_packed_hint = _infer_is_packed_hint(source_grid, source_pl)
    selected = _select_dataset_3d_vars(ds, variables, is_packed_hint=is_packed_hint)

    ref_da = ds[selected[0]]
    batch_dims, vert_dim, horiz_dims = _find_labeled_dims(ref_da, is_packed_hint=is_packed_hint)
    for name in selected[1:]:
        v_batch_dims, v_vert_dim, v_horiz_dims = _find_labeled_dims(
            ds[name], is_packed_hint=is_packed_hint
        )
        if v_batch_dims != batch_dims or v_vert_dim != vert_dim or v_horiz_dims != horiz_dims:
            raise ValueError(
                f"Dataset variable {name!r} dims {ds[name].dims} are incompatible with {ref_da.dims}"
            )
    _, lat_rev, flip_lon, drop_seam, src_lats_rad, lon0_rad, nloen_i32 = _prepare_grid_meta(
        source_grid=source_grid,
        source_lats=source_lats,
        source_lons=source_lons,
        source_pl=source_pl,
        reference_da=ref_da,
        horiz_dims=horiz_dims,
    )
    vc_mode, lev_arr, ak_arr, bk_arr, sp_info = _resolve_vertical_spec(
        vertical_coord=vertical_coord,
        levels=levels,
        ak=ak,
        bk=bk,
        sp=sp,
        hybrid_coefficients=hybrid_coefficients,
        surface_pressure=surface_pressure,
        vert_dim=vert_dim,
        reference_da=ref_da,
        dataset=ds,
    )

    batch_shape = tuple(ref_da.sizes[d] for d in batch_dims)
    nbatch = _prod(batch_shape) if len(batch_dims) > 0 else 1
    q_size = _prod(q_shape)
    batched_flag = len(batch_dims) > 0

    selections, q_batch = _resolve_sl3d_batches(
        ref_da,
        batch_dims=batch_dims,
        vert_dim=vert_dim,
        horiz_dims=horiz_dims,
        chunks=chunks,
        chunk_size=chunk_size,
        n_fields=len(selected),
        q_size=q_size,
    )
    raw_results: list[np.ndarray | None] = [None] * len(selected)
    if (batched_flag and nbatch == 0) or q_size == 0:
        for idx, name in enumerate(selected):
            out_dt = np.float32 if ds[name].dtype == np.float32 else np.float64
            raw_results[idx] = np.empty(batch_shape + q_shape, dtype=out_dt)
    else:
        single_selection = len(selections) == 1
        if not single_selection:
            for idx, name in enumerate(selected):
                out_dt = np.float32 if ds[name].dtype == np.float32 else np.float64
                raw_results[idx] = np.empty(batch_shape + q_shape, dtype=out_dt)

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
                        qlat_rad,
                        qlon_rad,
                        qlev_flat,
                        lambda la, lo, lv, _gv=group_vals: press_many(
                            _gv,
                            nloen_i32,
                            src_lats_rad,
                            lon0_rad,
                            lat_rev,
                            lev_arr,
                            la,
                            lo,
                            lv,
                            method,
                            log_p,
                            bounds,
                            batched_flag,
                            stencil,
                            conserve_vertical,
                            vetah_arr,
                            nlev_out,
                        ),
                        nlev_out=nlev_out,
                    )
                else:
                    assert sp_vals is not None
                    hybrid_many = _native_sl3d("sl3d_interpolate_hybrid_many")
                    if sp_vals.ndim == len(horiz_dims):
                        res_list = _eval_query_chunks_many(
                            len(idx_group),
                            q_size,
                            q_batch,
                            qlat_rad,
                            qlon_rad,
                            qlev_flat,
                            lambda la, lo, lv, _gv=group_vals, _sp=sp_vals: hybrid_many(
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
                                method,
                                log_p,
                                bounds,
                                batched_flag,
                                stencil,
                                conserve_vertical,
                                vetah_arr,
                                nlev_out,
                            ),
                            nlev_out=nlev_out,
                        )
                    else:
                        sp_flat = sp_vals.reshape((blk_nbatch,) + sp_vals.shape[len(batch_dims) :])
                        per_var_slices: list[list[np.ndarray]] = [[] for _ in idx_group]
                        for b in range(blk_nbatch):
                            gv_b = [v[b] for v in group_vals]
                            res_b = _eval_query_chunks_many(
                                len(idx_group),
                                q_size,
                                q_batch,
                                qlat_rad,
                                qlon_rad,
                                qlev_flat,
                                lambda la, lo, lv, _gvb=gv_b, _spb=sp_flat[b]: hybrid_many(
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
                                    method,
                                    log_p,
                                    bounds,
                                    False,
                                    stencil,
                                    conserve_vertical,
                                    vetah_arr,
                                    nlev_out,
                                ),
                                nlev_out=nlev_out,
                            )
                            for vi, arr_b in enumerate(res_b):
                                per_var_slices[vi].append(np.asarray(arr_b))
                        res_list = [np.stack(slices_v, axis=0) for slices_v in per_var_slices]

                idx_sel = (
                    tuple(selection.get(d, slice(None)) for d in batch_dims)
                    + (slice(None),) * len(q_shape)
                )
                for idx_orig, res_arr in zip(idx_group, res_list):
                    blk_arr = _restore_vertical_axis(
                        np.asarray(res_arr),
                        batch_shape=blk_batch_shape,
                        moved_q_shape=moved_q_shape,
                        v_axis=v_axis,
                    )
                    if single_selection:
                        raw_results[idx_orig] = blk_arr
                    else:
                        dst_arr = raw_results[idx_orig]
                        assert dst_arr is not None
                        dst_arr[idx_sel] = blk_arr

    default_q_dims = (
        ("points",) if len(q_shape) == 1 else tuple(f"point_dim_{i}" for i in range(len(q_shape)))
    )
    q_dims, q_coords = _build_query_coords(
        lat, lon, level, q_shape, default_dims=default_q_dims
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

    out_vars: dict[str, xr.DataArray] = {}
    for idx, name in enumerate(selected):
        da = ds[name]
        out_arr = raw_results[idx]
        assert out_arr is not None
        v_attrs = _strip_spatial_grid_attrs(da.attrs) if keep_attrs else {}
        out_vars[name] = xr_mod.DataArray(
            out_arr, dims=out_dims, coords=shared_coords, name=name, attrs=v_attrs
        )

    ds_attrs = _strip_spatial_grid_attrs(ds.attrs) if keep_attrs else {}
    if keep_attrs:
        ds_attrs["sl3d_method"] = method
        hist = f"fullpos interpolate_3d_points method={method} bounds={bounds}"
        if conserve_vertical:
            hist += " conserve_vertical=True"
        ds_attrs = append_history(ds_attrs, hist)
    return xr_mod.Dataset(out_vars, coords=shared_coords, attrs=ds_attrs)


def _resolve_trajectory_time_axis(
    *,
    time_axis: int | str | None,
    data,
    lats,
    q_shape: tuple[int, ...],
    source_grid=None,
    source_pl=None,
    variables=None,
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
            selected = _select_dataset_3d_vars(data, variables, is_packed_hint=is_packed_hint)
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


def sample_trajectories(
    data,
    lats,
    lons,
    levels,
    *,
    source_grid=None,
    source_levels=None,
    ak=None,
    bk=None,
    sp=None,
    method: str = "cubic_qm",
    stencil: str | None = None,
    vertical_coord: str = "auto",
    log_p: bool = False,
    bounds: str = "clamp",
    time_axis: int | str | None = "auto",
    dims: tuple[str, ...] | None = None,
    variables=None,
    source_lats=None,
    source_lons=None,
    source_pl=None,
    hybrid_coefficients=None,
    surface_pressure=None,
    chunks: Any = None,
    chunk_size: int | None = None,
    max_mem: int | float | str | None = None,
    num_threads: int | None = None,
    keep_attrs: bool = True,
    conserve_vertical: bool = False,
    vetah=None,
):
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
    q_shape, _, _, _ = _broadcast_query_coords(lats, lons, levels)
    t_ax = _resolve_trajectory_time_axis(
        time_axis=time_axis,
        data=data,
        lats=lats,
        q_shape=q_shape,
        source_grid=source_grid,
        source_pl=source_pl,
        variables=variables,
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

    with _budget_ctx(max_mem), scoped_threads(num_threads):
        # Static 3D (or broadcast batch) case: delegate directly to interpolate_3d_points.
        if t_ax is None:
            out = interpolate_3d_points(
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
            )
            if not is_xr_data:
                return out
            # Refine point dimension names for trajectory convention if lats wasn't xarray.
            if not is_xr_traj:
                if dims is not None:
                    default_dims = tuple(dims)
                elif len(q_shape) == 1:
                    default_dims = ("time",)
                elif len(q_shape) == 2:
                    default_dims = ("trajectory", "time")
                else:
                    default_dims = tuple(f"traj_dim_{i}" for i in range(len(q_shape)))
                rename_map = {}
                if len(q_shape) == 1 and "points" in out.dims:
                    rename_map["points"] = default_dims[0]
                else:
                    for i, d_new in enumerate(default_dims):
                        old_d = f"point_dim_{i}"
                        if old_d in out.dims and d_new not in out.dims:
                            rename_map[old_d] = d_new
                if rename_map:
                    out = out.rename(rename_map)
            return out

        # Time-paired 4D sampling: sample data[t] at trajectory slice t along `t_ax`.
        n_time = q_shape[t_ax]
        lat_raw = np.broadcast_to(
            lats.values if is_dataarray(lats) else np.asarray(lats, dtype=np.float64), q_shape
        )
        lon_raw = np.broadcast_to(
            lons.values if is_dataarray(lons) else np.asarray(lons, dtype=np.float64), q_shape
        )
        lev_raw = np.broadcast_to(
            levels.values if is_dataarray(levels) else np.asarray(levels, dtype=np.float64), q_shape
        )

        if not is_xr_data:
            arr = np.asarray(data)
            if arr.shape[0] != n_time:
                raise ValueError(
                    f"data time axis length {arr.shape[0]} does not match trajectory time length {n_time}"
                )
            if n_time == 0:
                out_dt = np.float32 if arr.dtype == np.float32 else np.float64
                return np.empty(q_shape, dtype=out_dt)
            sp_obj = sp if sp is not None else surface_pressure
            sp_arr = None if sp_obj is None else np.asarray(sp_obj)
            sp_time_varying = sp_arr is not None and sp_arr.ndim == arr.ndim - 1 and sp_arr.shape[0] == n_time
            slices = []
            for t in range(n_time):
                sl = (slice(None),) * t_ax + (t,) + (slice(None),) * (len(q_shape) - t_ax - 1)
                out_t = interpolate_3d_points(
                    arr[t],
                    lat_raw[sl],
                    lon_raw[sl],
                    lev_raw[sl],
                    source_grid=source_grid,
                    levels=source_levels,
                    ak=ak,
                    bk=bk,
                    sp=sp_arr[t] if (sp_time_varying and sp_arr is not None) else sp_arr,
                    method=norm_method,
                    stencil=norm_stencil,
                    vertical_coord=vertical_coord,
                    log_p=log_p,
                    bounds=norm_bounds,
                    batch_fields=False,
                    source_lats=source_lats,
                    source_lons=source_lons,
                    source_pl=source_pl,
                    hybrid_coefficients=hybrid_coefficients,
                    chunks=chunks,
                    chunk_size=chunk_size,
                    keep_attrs=False,
                    conserve_vertical=conserve_vertical,
                    vetah=vetah_arr,
                )
                slices.append(out_t)
            return np.stack(slices, axis=t_ax)

        xr = import_xarray()
        is_packed_hint = _infer_is_packed_hint(source_grid, source_pl)
        sp_obj = sp if sp is not None else surface_pressure
        if is_dataset(data):
            selected = _select_dataset_3d_vars(data, variables, is_packed_hint=is_packed_hint)
            ref = data[selected[0]]
        else:
            selected = None
            ref = data

        time_dim = "time" if "time" in ref.dims else ref.dims[0]
        if ref.sizes[time_dim] != n_time:
            raise ValueError(
                f"data dim {time_dim!r} length {ref.sizes[time_dim]} does not match trajectory time length {n_time}"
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
                sl = (slice(None),) * t_ax + (t,) + (slice(None),) * (len(q_shape) - t_ax - 1)
                ds_t = sub_data.isel({time_dim: t})
                sp_t = sp_obj.isel({time_dim: t}) if sp_has_time else sp_obj
                out_ds_t = interpolate_3d_points(
                    ds_t,
                    lat_raw[sl],
                    lon_raw[sl],
                    lev_raw[sl],
                    source_grid=source_grid,
                    levels=source_levels,
                    ak=ak,
                    bk=bk,
                    sp=sp_t,
                    method=norm_method,
                    stencil=norm_stencil,
                    vertical_coord=vertical_coord,
                    log_p=log_p,
                    bounds=norm_bounds,
                    variables=selected,
                    source_lats=source_lats,
                    source_lons=source_lons,
                    source_pl=source_pl,
                    hybrid_coefficients=hybrid_coefficients,
                    chunks=chunks,
                    chunk_size=chunk_size,
                    keep_attrs=keep_attrs,
                    conserve_vertical=conserve_vertical,
                    vetah=vetah_arr,
                )
                for name in selected:
                    var_lists[name].append(out_ds_t[name].values)

            default_dims = _default_traj_dims(q_shape, t_ax, dims)
            out_dims, coords = _build_query_coords(
                lats,
                lon_raw if not is_dataarray(lons) else lons,
                lev_raw if not is_dataarray(levels) else levels,
                q_shape,
                default_dims=default_dims,
            )
            if time_dim in ref.coords and out_dims[t_ax] not in coords:
                c = ref.coords[time_dim]
                coords[out_dims[t_ax]] = (out_dims[t_ax], c.values, dict(c.attrs))
            out_vars = {}
            for name in selected:
                if n_time == 0:
                    v_dt = np.float32 if data[name].dtype == np.float32 else np.float64
                    stacked = np.empty(q_shape, dtype=v_dt)
                else:
                    stacked = np.stack(var_lists[name], axis=t_ax)
                v_attrs = _strip_spatial_grid_attrs(data[name].attrs) if keep_attrs else {}
                out_vars[name] = xr.DataArray(
                    stacked, dims=out_dims, coords=coords, name=name, attrs=v_attrs
                )
            ds_attrs = _strip_spatial_grid_attrs(data.attrs) if keep_attrs else {}
            if keep_attrs:
                ds_attrs["sl3d_method"] = norm_method
                hist = f"fullpos sample_trajectories method={norm_method} bounds={norm_bounds}"
                if conserve_vertical:
                    hist += " conserve_vertical=True"
                ds_attrs = append_history(ds_attrs, hist)
            return xr.Dataset(out_vars, coords=coords, attrs=ds_attrs)

        if n_time == 0:
            da_dt = np.float32 if data.dtype == np.float32 else np.float64
            stacked = np.empty(q_shape, dtype=da_dt)
        else:
            slices = []
            for t in range(n_time):
                sl = (slice(None),) * t_ax + (t,) + (slice(None),) * (len(q_shape) - t_ax - 1)
                da_t = data.isel({time_dim: t})
                sp_t = sp_obj.isel({time_dim: t}) if sp_has_time else sp_obj
                out_t = interpolate_3d_points(
                    da_t,
                    lat_raw[sl],
                    lon_raw[sl],
                    lev_raw[sl],
                    source_grid=source_grid,
                    levels=source_levels,
                    ak=ak,
                    bk=bk,
                    sp=sp_t,
                    method=norm_method,
                    stencil=norm_stencil,
                    vertical_coord=vertical_coord,
                    log_p=log_p,
                    bounds=norm_bounds,
                    source_lats=source_lats,
                    source_lons=source_lons,
                    source_pl=source_pl,
                    hybrid_coefficients=hybrid_coefficients,
                    chunks=chunks,
                    chunk_size=chunk_size,
                    keep_attrs=keep_attrs,
                    conserve_vertical=conserve_vertical,
                    vetah=vetah_arr,
                )
                slices.append(out_t.values)
            stacked = np.stack(slices, axis=t_ax)
        default_dims = _default_traj_dims(q_shape, t_ax, dims)
        out_dims, coords = _build_query_coords(
            lats, lons, levels, q_shape, default_dims=default_dims
        )
        if time_dim in ref.coords and out_dims[t_ax] not in coords:
            c = ref.coords[time_dim]
            coords[out_dims[t_ax]] = (out_dims[t_ax], c.values, dict(c.attrs))
        attrs = _strip_spatial_grid_attrs(data.attrs) if keep_attrs else {}
        if keep_attrs:
            attrs["sl3d_method"] = norm_method
            hist = f"fullpos sample_trajectories method={norm_method} bounds={norm_bounds}"
            if conserve_vertical:
                hist += " conserve_vertical=True"
            attrs = append_history(attrs, hist)
        return xr.DataArray(stacked, dims=out_dims, coords=coords, name=data.name, attrs=attrs)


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
