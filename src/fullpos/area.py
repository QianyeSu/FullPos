"""Pure-Rust geographic bounding-box area cropping (``MIR area``) and longitude shifting
(``MIR shift``) across all FullPos grid families.

Provides :func:`crop_area` and :func:`shift_longitude` for NumPy arrays,
``xarray.DataArray``, ``xarray.Dataset``, and grid specifications across:

- Regular 2D grids (``LL*``, :class:`~fullpos.grids.RegularLatLonGrid`, regular Gaussian ``F*``)
- Reduced Gaussian grids (octahedral ``O*`` and classic ``N*``)
- HEALPix grids (``H*`` / ``HN*``, ring & nested)
- Regional map projections (:class:`~fullpos.grids.ProjectedGrid`)
- 2D curvilinear ocean meshes (:class:`~fullpos.grids.CurvilinearGrid`, e.g. ``ORCA``)
- Unstructured point clouds & FE meshes (:class:`~fullpos.grids.UnstructuredGrid`)
"""

from __future__ import annotations

import math
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import TYPE_CHECKING, Any, Literal, overload

import numpy as np

if TYPE_CHECKING:
    import xarray as xr

from ._grid_utils import (
    _chunk_slices,
    _grid_name,
    _move_horizontal_to_end_inv_perm,
    _normalize_horizontal_axes,
    _referenced_grid_mapping_names,
    is_grid_mapping_coord,
)
from ._resource_budget import (
    OperatorCostProfile,
    ResourceBudget,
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
from .grids import (
    CurvilinearGrid,
    GaussianGrid,
    HealpixGrid,
    ProjectedGrid,
    RegularLatLonGrid,
    UnstructuredGrid,
    _gaussian_latitudes_ecmwf_ro,
    _native_pl_i32,
    _regular_latlon_axes_ro,
    _regular_longitudes_ro,
    infer_grid_from_attrs,
    irregular_latlon_grid,
    parse_grid,
    regular_latlon_grid,
)
from .metadata import (
    append_history,
    clear_grid_grib_attrs,
    format_area_history,
    format_shift_longitude_history,
    has_grid_metadata,
    update_cropped_grid_attrs,
    update_shifted_longitude_attrs,
)
from .native import load_native_fn

_PREFERRED_2D_DIM_PAIRS: tuple[tuple[str, str], ...] = (
    ("latitude", "longitude"),
    ("lat", "lon"),
    ("y", "x"),
    ("rlat", "rlon"),
    ("j", "i"),
)

_PREFERRED_1D_DIMS: tuple[str, ...] = (
    "values",
    "ncells",
    "cell",
    "npts",
    "point",
    "points",
)

_CONVENTION_PM180 = frozenset(
    {
        "[-180, 180)",
        "[-180,180)",
        "-180..180",
        "-180_180",
        "pm180",
        "-180",
        "180",
        "signed",
    }
)
_CONVENTION_0360 = frozenset(
    {
        "[0, 360)",
        "[0,360)",
        "0..360",
        "0_360",
        "0360",
        "0",
        "360",
        "positive",
        "unsigned",
    }
)
_PROJECTED_GRIB_TYPES = frozenset(
    {
        "lambert",
        "lambert_lam",
        "mercator",
        "polar_stereographic",
        "rotated_ll",
        "lambert_azimuthal_equal_area",
        "laea",
        "transverse_mercator",
        "albers",
        "space_view",
    }
)


_REGULAR_2D_KINDS = frozenset({"regular_ll", "irregular_ll", "regular_gg"})

_HEALPIX_CROP_PLAN_CACHE_MAX = 64
_HEALPIX_CROP_PLAN_CACHE: OrderedDict[
    tuple[int, str, float, float, float, float],
    tuple[np.ndarray, np.ndarray, np.ndarray],
] = OrderedDict()


def _load_native_fn(name: str):
    return load_native_fn(name)


def _parse_area(area) -> tuple[float, float, float, float]:
    """Validate and unpack ECMWF MIR ``area = (north, west, south, east)``."""
    if isinstance(area, Mapping):
        lower = {str(k).strip().lower(): v for k, v in area.items()}
        try:
            north = float(lower.get("north", lower.get("n")))  # type: ignore[arg-type]
            west = float(lower.get("west", lower.get("w")))  # type: ignore[arg-type]
            south = float(lower.get("south", lower.get("s")))  # type: ignore[arg-type]
            east = float(lower.get("east", lower.get("e")))  # type: ignore[arg-type]
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "area mapping must provide 'north', 'west', 'south', 'east' numeric bounds"
            ) from exc
    else:
        if isinstance(area, (str, bytes)):
            raise ValueError(
                f"area must be a 4-tuple (north, west, south, east), got {area!r}"
            )
        arr = np.asarray(area, dtype=np.float64).reshape(-1)
        if arr.size != 4:
            raise ValueError(
                f"area must contain 4 elements (north, west, south, east), got {arr.size}"
            )
        north, west, south, east = (
            float(arr[0]),
            float(arr[1]),
            float(arr[2]),
            float(arr[3]),
        )

    if not (
        np.isfinite(north)
        and np.isfinite(west)
        and np.isfinite(south)
        and np.isfinite(east)
    ):
        raise ValueError(
            f"area bounds must be finite, got ({north}, {west}, {south}, {east})"
        )
    if south < -90.0 - 1.0e-9 or north > 90.0 + 1.0e-9:
        raise ValueError(
            f"area latitudes must lie within [-90, 90], got south={south}, north={north}"
        )
    if north < south - 1.0e-11:
        raise ValueError(f"area north ({north}) must be >= south ({south})")
    return (north, west, south, east)


def _resolve_target_west(
    lons_hint: np.ndarray,
    *,
    convention: str | None = None,
    west: float | None = None,
    shift: float | None = None,
) -> float:
    n_set = sum(x is not None for x in (convention, west, shift))
    if n_set > 1:
        raise ValueError("specify at most one of convention, west, or shift")
    if convention is not None:
        key = str(convention).strip().lower()
        if key in _CONVENTION_PM180:
            return -180.0
        if key in _CONVENTION_0360:
            return 0.0
        raise ValueError(
            f"unsupported longitude convention {convention!r}; expected '[-180, 180)' or '[0, 360)'"
        )
    if west is not None:
        w = float(west)
        if not np.isfinite(w):
            raise ValueError(f"west must be finite, got {west!r}")
        return w
    if shift is not None:
        s = float(shift)
        if not np.isfinite(s):
            raise ValueError(f"shift must be finite, got {shift!r}")
        cur_west = float(lons_hint.reshape(-1)[0]) if lons_hint.size else 0.0
        return cur_west + s

    # Auto-toggle [0, 360) <-> [-180, 180)
    arr = np.asarray(lons_hint, dtype=np.float64)
    finite = arr[np.isfinite(arr)]
    if finite.size == 0:
        return 0.0
    if float(np.min(finite)) < -1.0e-9:
        return 0.0
    return -180.0


def _normalize_mode(mode: str) -> str:
    norm = str(mode).strip().lower()
    if norm not in {"bbox", "packed"}:
        raise ValueError(f"mode must be 'bbox' or 'packed', got {mode!r}")
    return norm


def _is_grid_object(obj: Any) -> bool:
    return isinstance(
        obj,
        (
            GaussianGrid,
            RegularLatLonGrid,
            HealpixGrid,
            ProjectedGrid,
            UnstructuredGrid,
            CurvilinearGrid,
        ),
    )


def _area_output_dtype(dtype: Any) -> np.dtype[Any]:
    return (
        np.dtype(np.float32) if np.dtype(dtype) == np.float32 else np.dtype(np.float64)
    )


def _wrap_array_ready(arr: np.ndarray) -> np.ndarray:
    if arr.dtype == np.float32:
        return (
            arr
            if arr.flags.c_contiguous
            else np.ascontiguousarray(arr, dtype=np.float32)
        )
    if arr.dtype == np.float64:
        return (
            arr
            if arr.flags.c_contiguous
            else np.ascontiguousarray(arr, dtype=np.float64)
        )
    return np.ascontiguousarray(arr, dtype=np.float64)


def _copy_shift_output(arr: np.ndarray) -> np.ndarray:
    return np.array(arr, dtype=_area_output_dtype(arr.dtype), copy=True)


def _detect_2d_dims_from_da(
    da: xr.DataArray,
    dims: tuple[str, str] | str | None = None,
) -> tuple[str, str] | None:
    da_dims = tuple(str(d) for d in da.dims)
    if dims is not None:
        if isinstance(dims, (str, bytes)):
            raise ValueError(f"2D grid requires a 2-tuple (y_dim, x_dim), got {dims!r}")
        if len(dims) != 2:
            raise ValueError(f"dims must be a 2-tuple (y_dim, x_dim), got {dims!r}")
        yd, xd = str(dims[0]), str(dims[1])
        if yd not in da_dims or xd not in da_dims or yd == xd:
            raise ValueError(f"dims {dims!r} not valid for DataArray dims {da_dims!r}")
        return (yd, xd)

    dim_set = set(da_dims)
    for yd, xd in _PREFERRED_2D_DIM_PAIRS:
        if yd in dim_set and xd in dim_set:
            return (yd, xd)
    if len(da_dims) >= 2:
        return (da_dims[-2], da_dims[-1])
    return None


def _detect_1d_dim_from_da(
    da: xr.DataArray,
    *,
    expected_len: int | None = None,
    dims: tuple[str, str] | str | None = None,
) -> str | None:
    da_dims = tuple(str(d) for d in da.dims)
    if dims is not None:
        if isinstance(dims, str):
            if dims not in da_dims:
                raise ValueError(
                    f"dim {dims!r} not found in DataArray dims {da_dims!r}"
                )
            return dims
        if len(dims) == 1 and str(dims[0]) in da_dims:
            return str(dims[0])
    if expected_len is not None:
        for cand in _PREFERRED_1D_DIMS:
            if cand in da.sizes and int(da.sizes[cand]) == expected_len:
                return cand
        for d in da_dims:
            if int(da.sizes[d]) == expected_len:
                return d
        return None
    for cand in _PREFERRED_1D_DIMS:
        if cand in da.sizes:
            return cand
    for coord_name in ("latitude", "lat"):
        if coord_name in da.coords and da.coords[coord_name].ndim == 1:
            return str(da.coords[coord_name].dims[0])
    if len(da_dims) == 1:
        return da_dims[0]
    return None


def _find_coord_by_names(da: xr.DataArray, names: tuple[str, ...]):
    for name in names:
        if name in da.coords:
            return name, da.coords[name]
    return None, None


def _try_infer_da_grid(da: xr.DataArray):
    """Best-effort grid inference from ``da.attrs``, falling back to ``None``."""
    try:
        parsed = infer_grid_from_attrs(da.attrs)
        return parse_grid(parsed) if isinstance(parsed, str) else parsed
    except ValueError:
        return None


def _extract_subarea_reduced_gg(da: xr.DataArray, dim_1d: str) -> dict[str, Any] | None:
    """Detect a global or sub-area ``reduced_gg`` DataArray from ``GRIB_pl`` + 1D coords."""
    attrs = da.attrs
    gtype = attrs.get("GRIB_gridType", attrs.get("gridType"))
    pl_raw = attrs.get("GRIB_pl", attrs.get("pl"))
    if gtype != "reduced_gg" or pl_raw is None:
        return None
    pl = np.asarray(pl_raw, dtype=np.int64).reshape(-1)
    if pl.size == 0 or int(pl.sum()) != int(da.sizes[dim_1d]):
        return None
    _, lat_c = _find_coord_by_names(da, ("latitude", "lat"))
    _, lon_c = _find_coord_by_names(da, ("longitude", "lon"))
    if (
        lat_c is None
        or lon_c is None
        or lat_c.dims != (dim_1d,)
        or lon_c.dims != (dim_1d,)
    ):
        return None
    lats_1d = np.asarray(lat_c.values, dtype=np.float64)
    lons_1d = np.asarray(lon_c.values, dtype=np.float64)
    offsets = np.empty(pl.size, dtype=np.int64)
    offsets[0] = 0
    if pl.size > 1:
        np.cumsum(pl[:-1], out=offsets[1:])
    ring_lats = lats_1d[offsets]
    ring_first_lons = lons_1d[offsets]
    n_val = attrs.get("GRIB_N", attrs.get("N"))
    global_n = int(n_val) if n_val is not None else None

    second_idx = np.minimum(offsets + 1, max(0, lons_1d.size - 1))
    fallback_dlon = (
        (360.0 / float(4 * global_n))
        if (global_n is not None and global_n > 0)
        else 360.0
    )
    ring_dlons = np.where(pl > 1, lons_1d[second_idx] - ring_first_lons, fallback_dlon)

    canonical_dlon = 360.0 / np.maximum(pl, 1)
    wrapped_first = np.mod(ring_first_lons, 360.0)
    k0_approx = np.round(wrapped_first / canonical_dlon)
    is_full_lon_rings = bool(
        np.all(pl >= 4)
        and np.all(ring_dlons > 0.0)
        and np.all(np.abs(pl * ring_dlons - 360.0) <= 1.5 * np.abs(ring_dlons))
        and np.all(np.abs(ring_dlons - canonical_dlon) <= 1.0e-5 * canonical_dlon)
        and np.all(
            np.abs(wrapped_first - k0_approx * canonical_dlon)
            <= 1.0e-5 * canonical_dlon
        )
    )
    lat_span_full = bool(
        ring_lats.size >= 2 and abs(float(ring_lats[0]) - float(ring_lats[-1])) > 175.0
    )
    is_global = bool(
        is_full_lon_rings
        and (
            pl.size == 2 * global_n
            if global_n is not None
            else (pl.size % 2 == 0 and lat_span_full)
        )
    )
    grid_obj = (
        GaussianGrid(
            name=f"N{global_n}" if global_n else "reduced_gg",
            n=global_n if global_n is not None else int(pl.size // 2),
            kind="classic_reduced",
            nlat=int(pl.size),
            work_nlon=int(pl.max()),
            pl=tuple(int(v) for v in pl),
        )
        if is_global
        else None
    )
    return {
        "kind": "reduced_gg",
        "grid": grid_obj,
        "pl": pl,
        "ring_lats": ring_lats,
        "ring_first_lons": ring_first_lons,
        "ring_dlons": None if is_full_lon_rings else ring_dlons,
        "lats_1d": None if is_full_lon_rings else lats_1d,
        "lons_1d": None if is_full_lon_rings else lons_1d,
        "is_global": is_global,
        "dim": dim_1d,
    }


def _describe_grid(
    *,
    grid=None,
    lats=None,
    lons=None,
    pl=None,
    periodic_x: bool | None = None,
) -> dict[str, Any]:
    if grid is not None:
        parsed = parse_grid(grid)
        if isinstance(parsed, RegularLatLonGrid):
            glats, glons = _regular_latlon_axes_ro(parsed)
            return {
                "kind": "irregular_ll" if parsed.is_irregular_ll else "regular_ll",
                "grid": parsed,
                "lats_1d": glats,
                "lons_1d": glons,
            }
        if isinstance(parsed, GaussianGrid):
            glats = _gaussian_latitudes_ecmwf_ro(parsed.nlat)
            if parsed.is_reduced:
                pl_arr = _native_pl_i32(parsed).astype(np.int64)
                return {
                    "kind": "reduced_gg",
                    "grid": parsed,
                    "pl": pl_arr,
                    "ring_lats": glats,
                    "ring_first_lons": None,
                    "ring_dlons": None,
                    "is_global": True,
                }
            glons = _regular_longitudes_ro(parsed.work_nlon)
            return {
                "kind": "regular_gg",
                "grid": parsed,
                "lats_1d": glats,
                "lons_1d": glons,
            }
        if isinstance(parsed, HealpixGrid):
            return {
                "kind": "healpix",
                "grid": parsed,
                "nside": int(parsed.nside),
                "order": parsed.order,
            }
        if isinstance(parsed, ProjectedGrid):
            lats_2d, lons_2d, _, _, _ = parsed.latlon_and_rotation()
            return {
                "kind": "projected",
                "grid": parsed,
                "lats_2d": lats_2d,
                "lons_2d": lons_2d,
                "periodic_x": False if periodic_x is None else bool(periodic_x),
                "y_1d": parsed.y_values(),
                "x_1d": parsed.x_values(),
                "cell_areas": None,
            }
        if isinstance(parsed, CurvilinearGrid):
            return {
                "kind": "curvilinear",
                "grid": parsed,
                "lats_2d": parsed.lats_2d,
                "lons_2d": parsed.lons_2d,
                "periodic_x": parsed.periodic_x
                if periodic_x is None
                else bool(periodic_x),
                "y_1d": None,
                "x_1d": None,
                "cell_areas": parsed.cell_areas,
            }
        if isinstance(parsed, UnstructuredGrid):
            return {
                "kind": "unstructured",
                "grid": parsed,
                "lats_1d": parsed.lats,
                "lons_1d": parsed.lons,
                "cell_areas": parsed.cell_areas,
            }
        raise ValueError(f"unsupported grid type: {type(parsed).__name__}")

    if pl is not None:
        if lats is None:
            raise ValueError("ring latitudes 'lats' are required when 'pl' is provided")
        pl_arr = np.asarray(pl, dtype=np.int64).reshape(-1)
        ring_lats = np.asarray(lats, dtype=np.float64).reshape(-1)
        return {
            "kind": "reduced_gg",
            "grid": None,
            "pl": pl_arr,
            "ring_lats": ring_lats,
            "ring_first_lons": None,
            "ring_dlons": None,
            "is_global": True,
        }

    if lats is None or lons is None:
        raise ValueError(
            "grid (or explicit lats and lons) is required for NumPy array inputs"
        )
    lat_arr = np.asarray(lats, dtype=np.float64)
    lon_arr = np.asarray(lons, dtype=np.float64)
    if lat_arr.ndim == 1 and lon_arr.ndim == 1:
        if lat_arr.size == lon_arr.size:
            # Disambiguate 1D regular lat/lon vs 1D unstructured only if shape of values is checked later;
            # store both or wait until shape is known.
            return {
                "kind": "ambiguous_1d",
                "lats_1d": lat_arr,
                "lons_1d": lon_arr,
                "periodic_x": False if periodic_x is None else bool(periodic_x),
            }
        return {
            "kind": "regular_ll",
            "grid": None,
            "lats_1d": lat_arr,
            "lons_1d": lon_arr,
        }
    if lat_arr.ndim == 2 and lon_arr.ndim == 2 and lat_arr.shape == lon_arr.shape:
        return {
            "kind": "curvilinear",
            "grid": CurvilinearGrid(
                lats_2d=lat_arr,
                lons_2d=lon_arr,
                periodic_x=bool(periodic_x) if periodic_x is not None else False,
            ),
            "lats_2d": lat_arr,
            "lons_2d": lon_arr,
            "periodic_x": bool(periodic_x) if periodic_x is not None else False,
            "y_1d": None,
            "x_1d": None,
            "cell_areas": None,
        }
    raise ValueError(
        f"unsupported coordinate shapes lats={lat_arr.shape}, lons={lon_arr.shape}; "
        "expected matching 1D or 2D arrays"
    )


def _make_2d_mesh_spec(
    da: xr.DataArray,
    yd: str,
    xd: str,
    lat_c_2d: Any,
    lon_c_2d: Any,
    periodic_x: bool | None,
    y_1d: np.ndarray | None,
    x_1d: np.ndarray | None,
) -> dict[str, Any]:
    gtype = str(da.attrs.get("GRIB_gridType", "")).strip()
    kind = "projected" if gtype in _PROJECTED_GRIB_TYPES else "curvilinear"
    return {
        "kind": kind,
        "grid": None,
        "lats_2d": np.asarray(lat_c_2d.values, dtype=np.float64),
        "lons_2d": np.asarray(lon_c_2d.values, dtype=np.float64),
        "periodic_x": False if periodic_x is None else bool(periodic_x),
        "y_dim": yd,
        "x_dim": xd,
        "y_1d": y_1d,
        "x_1d": x_1d,
        "cell_areas": None,
    }


def _resolve_ambiguous_1d_spec(spec: dict[str, Any], is_2d: bool) -> dict[str, Any]:
    if is_2d:
        return {
            "kind": "regular_ll",
            "grid": None,
            "lats_1d": spec["lats_1d"],
            "lons_1d": spec["lons_1d"],
        }
    return {
        "kind": "unstructured",
        "grid": UnstructuredGrid(lats=spec["lats_1d"], lons=spec["lons_1d"]),
        "lats_1d": spec["lats_1d"],
        "lons_1d": spec["lons_1d"],
        "cell_areas": None,
    }


def _describe_da(
    da: xr.DataArray,
    *,
    grid=None,
    lats=None,
    lons=None,
    pl=None,
    periodic_x: bool | None = None,
    dims: tuple[str, str] | str | None = None,
) -> dict[str, Any]:
    if grid is not None or lats is not None or lons is not None or pl is not None:
        spec = _describe_grid(
            grid=grid, lats=lats, lons=lons, pl=pl, periodic_x=periodic_x
        )
        if spec["kind"] == "ambiguous_1d":
            is_2d = da.ndim >= 2 and (
                isinstance(dims, tuple)
                or da.shape[-2:] == (spec["lats_1d"].size, spec["lons_1d"].size)
            )
            spec = _resolve_ambiguous_1d_spec(spec, is_2d)
        kind = spec["kind"]
        if kind in _REGULAR_2D_KINDS:
            pair = _detect_2d_dims_from_da(da, dims=dims)
            if pair is None:
                raise ValueError("2D grid DataArray requires two spatial dimensions")
            spec["lat_dim"], spec["lon_dim"] = pair
            return spec
        if kind in {"projected", "curvilinear"}:
            pair = _detect_2d_dims_from_da(da, dims=dims)
            if pair is None:
                raise ValueError("2D mesh DataArray requires two spatial dimensions")
            spec["y_dim"], spec["x_dim"] = pair
            return spec
        if kind == "reduced_gg":
            npts = int(spec["pl"].sum())
            d1 = _detect_1d_dim_from_da(da, expected_len=npts, dims=dims)
            if d1 is None:
                raise ValueError(f"could not find packed dimension of length {npts}")
            spec["dim"] = d1
            # Check if da carries shifted longitude coords
            _, lon_c = _find_coord_by_names(da, ("longitude", "lon"))
            if lon_c is not None and lon_c.dims == (d1,) and lon_c.size == npts:
                offsets = np.empty(spec["pl"].size, dtype=np.int64)
                offsets[0] = 0
                if spec["pl"].size > 1:
                    np.cumsum(spec["pl"][:-1], out=offsets[1:])
                spec["ring_first_lons"] = np.asarray(lon_c.values, dtype=np.float64)[
                    offsets
                ]
            return spec
        if kind == "healpix":
            npts = 12 * spec["nside"] * spec["nside"]
            d1 = _detect_1d_dim_from_da(da, expected_len=npts, dims=dims)
            if d1 is None:
                raise ValueError(f"could not find HEALPix dimension of length {npts}")
            spec["dim"] = d1
            return spec
        npts = spec["lats_1d"].size
        d1 = _detect_1d_dim_from_da(da, expected_len=npts, dims=dims)
        if d1 is None:
            raise ValueError(f"could not find unstructured dimension of length {npts}")
        spec["dim"] = d1
        return spec

    # Check reduced_gg with explicit 1D coordinates FIRST so pole-to-pole longitudinal
    # strips (where len(GRIB_pl) == 2 * N) are never misclassified as global grids.
    dim_1d_cand = (
        _detect_1d_dim_from_da(da, dims=dims)
        if isinstance(dims, str)
        or da.ndim == 1
        or any(d in da.dims for d in _PREFERRED_1D_DIMS)
        else None
    )
    if dim_1d_cand is not None:
        sub_rgg = _extract_subarea_reduced_gg(da, dim_1d_cand)
        if sub_rgg is not None:
            return sub_rgg

    # Infer automatically from DataArray attrs / coordinates
    inferred = _try_infer_da_grid(da)
    if inferred is not None:
        try:
            spec = _describe_da(da, grid=inferred, periodic_x=periodic_x, dims=dims)
            if spec["kind"] in _REGULAR_2D_KINDS:
                lat_dim, lon_dim = spec["lat_dim"], spec["lon_dim"]
                exp_shape = (int(spec["lats_1d"].size), int(spec["lons_1d"].size))
                if (int(da.sizes[lat_dim]), int(da.sizes[lon_dim])) != exp_shape:
                    raise ValueError(
                        "cropped regular grid shape differs from global spec"
                    )
                if lat_dim in da.coords and lon_dim in da.coords:
                    c_lats = np.asarray(da.coords[lat_dim].values, dtype=np.float64)
                    c_lons = np.asarray(da.coords[lon_dim].values, dtype=np.float64)
                    if (
                        c_lats.ndim == 1
                        and c_lons.ndim == 1
                        and c_lats.size == da.sizes[lat_dim]
                        and c_lons.size == da.sizes[lon_dim]
                    ):
                        spec["lats_1d"] = c_lats
                        spec["lons_1d"] = c_lons
            return spec
        except ValueError:
            pass

    # Check 2D spatial dims
    if dims is None or isinstance(dims, tuple):
        pair = _detect_2d_dims_from_da(da, dims=dims)
        if pair is not None:
            yd, xd = pair
            # Check 1D lat/lon coords first
            if (
                yd in da.coords
                and xd in da.coords
                and da.coords[yd].ndim == 1
                and da.coords[xd].ndim == 1
            ):
                lats_1d = np.asarray(da.coords[yd].values, dtype=np.float64)
                lons_1d = np.asarray(da.coords[xd].values, dtype=np.float64)
                if lats_1d.size == da.sizes[yd] and lons_1d.size == da.sizes[xd]:
                    lat_c_name, lat_c_2d = _find_coord_by_names(da, ("latitude", "lat"))
                    lon_c_name, lon_c_2d = _find_coord_by_names(
                        da, ("longitude", "lon")
                    )
                    if (
                        lat_c_2d is not None
                        and lon_c_2d is not None
                        and lat_c_2d.dims == (yd, xd)
                        and lon_c_2d.dims == (yd, xd)
                    ):
                        # Projected / Curvilinear (y, x) with 1D x/y and 2D lat/lon
                        return _make_2d_mesh_spec(
                            da, yd, xd, lat_c_2d, lon_c_2d, periodic_x, lats_1d, lons_1d
                        )
                    gtype = str(da.attrs.get("GRIB_gridType") or "").strip().lower()
                    if gtype == "regular_gg":
                        kind = "regular_gg"
                    elif gtype in {"irregular_ll", "irregular_latlon"}:
                        kind = "irregular_ll"
                    else:
                        kind = "regular_ll"
                    return {
                        "kind": kind,
                        "grid": None,
                        "lats_1d": lats_1d,
                        "lons_1d": lons_1d,
                        "lat_dim": yd,
                        "lon_dim": xd,
                    }

            # Check 2D latitude/longitude coords on (yd, xd) without 1D coords
            _, lat_c_2d = _find_coord_by_names(da, ("latitude", "lat"))
            _, lon_c_2d = _find_coord_by_names(da, ("longitude", "lon"))
            if (
                lat_c_2d is not None
                and lon_c_2d is not None
                and lat_c_2d.dims == (yd, xd)
                and lon_c_2d.dims == (yd, xd)
            ):
                return _make_2d_mesh_spec(
                    da, yd, xd, lat_c_2d, lon_c_2d, periodic_x, None, None
                )

    # Fallback: 1D unstructured with latitude/longitude coords
    d1 = _detect_1d_dim_from_da(da, dims=dims)
    if d1 is not None:
        _, lat_c = _find_coord_by_names(da, ("latitude", "lat"))
        _, lon_c = _find_coord_by_names(da, ("longitude", "lon"))
        if (
            lat_c is not None
            and lon_c is not None
            and lat_c.dims == (d1,)
            and lon_c.dims == (d1,)
        ):
            lats_1d = np.asarray(lat_c.values, dtype=np.float64)
            lons_1d = np.asarray(lon_c.values, dtype=np.float64)
            return {
                "kind": "unstructured",
                "grid": UnstructuredGrid(lats=lats_1d, lons=lons_1d),
                "lats_1d": lats_1d,
                "lons_1d": lons_1d,
                "cell_areas": None,
                "dim": d1,
            }

    raise ValueError(
        "could not infer horizontal grid or coordinates from DataArray; "
        "pass grid= (or explicit lats=/lons=)"
    )


def _cropped_projected_grid(
    grid: ProjectedGrid,
    row_start: int,
    row_end: int,
    col_runs: list[tuple[int, int]],
) -> ProjectedGrid | None:
    if len(col_runs) != 1:
        return None
    col_start, col_len = col_runs[0]
    new_ny = int(row_end - row_start)
    new_nx = int(col_len)
    is_cropped = new_ny != grid.ny or new_nx != grid.nx
    eff_name = (
        None
        if (
            is_cropped
            and grid.name is not None
            and grid.name.upper() in {"LAEA-EFAS-5KM", "SMUFF-OPERA-2KM"}
        )
        else grid.name
    )
    if grid.projection == "rotated_latlon":
        return replace(
            grid,
            nx=new_nx,
            ny=new_ny,
            rlat_start=float(grid.rlat_start + row_start * grid.dlat),
            rlon_start=float(grid.rlon_start + col_start * grid.dlon),
            name=eff_name,
        )
    return replace(
        grid,
        nx=new_nx,
        ny=new_ny,
        x0=float(grid.x0 + col_start * grid.dx),
        y0=float(grid.y0 + row_start * grid.dy),
        name=eff_name,
    )


def _run_horizontal_end_op(
    arr: np.ndarray,
    expected_shape: tuple[int, ...],
    axis: int | tuple[int, int] | None,
    fn,
):
    if len(expected_shape) == 1:
        eff_axis: int | tuple[int, int] = (
            -1 if axis is None else (axis[0] if isinstance(axis, tuple) else int(axis))
        )
    else:
        eff_axis = -1 if axis is None else axis
    moved, _, inv_perm = _move_horizontal_to_end_inv_perm(arr, expected_shape, eff_axis)
    res = fn(_wrap_array_ready(moved))
    out_arr = res[0]
    if inv_perm is not None:
        out_arr = np.transpose(out_arr, inv_perm)
    return out_arr, res[1:]


def _crop_core(
    arr: np.ndarray,
    area_tuple: tuple[float, float, float, float],
    spec: dict[str, Any],
    *,
    mode: str,
    mask_outside: bool,
    axis: int | tuple[int, int] | None,
    need_coords: bool = True,
    need_indices: bool = False,
) -> tuple[np.ndarray, dict[str, Any]]:
    north, west, south, east = area_tuple
    kind = spec["kind"]

    if kind == "ambiguous_1d":
        spec = _resolve_ambiguous_1d_spec(
            spec,
            arr.ndim >= 2
            and arr.shape[-2:] == (spec["lats_1d"].size, spec["lons_1d"].size),
        )
        kind = spec["kind"]

    if kind in _REGULAR_2D_KINDS:
        lats_1d = spec["lats_1d"]
        lons_1d = spec["lons_1d"]
        fn = _load_native_fn("crop_regular_2d")
        out_arr, (out_lats, out_lons) = _run_horizontal_end_op(
            arr,
            (int(lats_1d.size), int(lons_1d.size)),
            axis,
            lambda work: fn(
                work, lats_1d, lons_1d, north, west, south, east, bool(need_coords)
            ),
        )
        return out_arr, {
            "kind": kind,
            "lats": out_lats,
            "lons": out_lons,
            "grid": spec.get("grid"),
        }

    if kind == "reduced_gg":
        pl = spec["pl"]
        npts = int(pl.sum())
        fn = _load_native_fn("crop_reduced_gaussian")
        try:
            out_arr, (pl_out, out_lats, out_lons) = _run_horizontal_end_op(
                arr,
                (npts,),
                axis,
                lambda work: fn(
                    work,
                    spec["ring_lats"],
                    pl,
                    north,
                    west,
                    south,
                    east,
                    spec.get("ring_first_lons"),
                    spec.get("ring_dlons"),
                    bool(need_coords),
                ),
            )
            return out_arr, {
                "kind": "reduced_gg",
                "pl": pl_out,
                "lats": out_lats,
                "lons": out_lons,
                "grid": spec.get("grid"),
            }
        except ValueError as exc:
            if (
                "disjoint_subgrid" not in str(exc)
                or spec.get("lats_1d") is None
                or spec.get("lons_1d") is None
            ):
                raise
            # Disjoint wrap across missing longitude gap on a partial reduced_gg subgrid:
            # fall back cleanly to exact 1D unstructured selection preserving true (lat, lon).
            idx_fn = _load_native_fn("crop_indexed_1d")
            out_arr, (out_lats, out_lons, indices) = _run_horizontal_end_op(
                arr,
                (npts,),
                axis,
                lambda work: idx_fn(
                    work,
                    spec["lats_1d"],
                    spec["lons_1d"],
                    north,
                    west,
                    south,
                    east,
                    bool(need_coords),
                ),
            )
            return out_arr, {
                "kind": "unstructured",
                "lats": out_lats,
                "lons": out_lons,
                "indices": indices,
                "npts_in": npts,
                "cell_areas": None,
                "grid": None,
            }

    if kind == "healpix":
        nside = int(spec["nside"])
        order = str(spec["order"])
        npts = 12 * nside * nside
        cache_key = (nside, order, float(north), float(west), float(south), float(east))
        cached = _HEALPIX_CROP_PLAN_CACHE.get(cache_key)
        if cached is not None:
            _HEALPIX_CROP_PLAN_CACHE.move_to_end(cache_key)
            indices, cached_lats, cached_lons = cached
            gather_fn = _load_native_fn("gather_indexed_1d")
            out_arr, _ = _run_horizontal_end_op(
                arr,
                (npts,),
                axis,
                lambda work: (gather_fn(work, npts, indices),),
            )
            return out_arr, {
                "kind": "unstructured",
                "lats": cached_lats.copy() if need_coords else cached_lats,
                "lons": cached_lons.copy() if need_coords else cached_lons,
                "indices": indices,
                "npts_in": npts,
                "grid": spec.get("grid"),
            }
        fn = _load_native_fn("crop_healpix")
        out_arr, (out_lats, out_lons, indices) = _run_horizontal_end_op(
            arr,
            (npts,),
            axis,
            lambda work: fn(work, nside, order, north, west, south, east, True),
        )
        idx_ro = np.ascontiguousarray(indices)
        lats_ro = np.ascontiguousarray(out_lats, dtype=np.float64)
        lons_ro = np.ascontiguousarray(out_lons, dtype=np.float64)
        idx_ro.setflags(write=False)
        lats_ro.setflags(write=False)
        lons_ro.setflags(write=False)
        if len(_HEALPIX_CROP_PLAN_CACHE) >= _HEALPIX_CROP_PLAN_CACHE_MAX:
            _HEALPIX_CROP_PLAN_CACHE.popitem(last=False)
        _HEALPIX_CROP_PLAN_CACHE[cache_key] = (idx_ro, lats_ro, lons_ro)
        return out_arr, {
            "kind": "unstructured",
            "lats": out_lats,
            "lons": out_lons,
            "indices": idx_ro,
            "npts_in": npts,
            "grid": spec.get("grid"),
        }

    if kind == "unstructured":
        lats_1d = spec["lats_1d"]
        lons_1d = spec["lons_1d"]
        npts = int(lats_1d.size)
        fn = _load_native_fn("crop_indexed_1d")
        out_arr, (out_lats, out_lons, indices) = _run_horizontal_end_op(
            arr,
            (npts,),
            axis,
            lambda work: fn(
                work, lats_1d, lons_1d, north, west, south, east, bool(need_coords)
            ),
        )
        out_areas = None
        if (need_coords or need_indices) and spec.get("cell_areas") is not None:
            gather_fn = _load_native_fn("gather_indexed_1d")
            out_areas = gather_fn(
                np.asarray(spec["cell_areas"], dtype=np.float64), npts, indices
            )
        return out_arr, {
            "kind": "unstructured",
            "lats": out_lats,
            "lons": out_lons,
            "indices": indices,
            "npts_in": npts,
            "cell_areas": out_areas,
            "grid": spec.get("grid"),
        }

    # 2D ProjectedGrid or CurvilinearGrid
    lats_2d = spec["lats_2d"]
    lons_2d = spec["lons_2d"]
    ny, nx = int(lats_2d.shape[0]), int(lats_2d.shape[1])
    eff_axis = -1 if axis is None else axis
    moved, leading_shape, inv_perm = _move_horizontal_to_end_inv_perm(
        arr, (ny, nx), eff_axis
    )
    work = _wrap_array_ready(moved)

    if mode == "packed":
        flat_work = (
            work.reshape((-1, ny * nx)) if work.ndim > 2 else work.reshape((ny * nx,))
        )
        fn = _load_native_fn("crop_indexed_1d")
        out_flat, out_lats, out_lons, indices = fn(
            flat_work,
            np.ascontiguousarray(lats_2d, dtype=np.float64).reshape(-1),
            np.ascontiguousarray(lons_2d, dtype=np.float64).reshape(-1),
            north,
            west,
            south,
            east,
            bool(need_coords),
        )
        out_npts = int(out_flat.shape[-1])
        out_arr = out_flat.reshape(leading_shape + (out_npts,))
        if axis is not None:
            axes_norm = (eff_axis,) if isinstance(eff_axis, int) else tuple(eff_axis)
            if len(axes_norm) == 2:
                src_ndim = arr.ndim
                pos0 = axes_norm[0] + src_ndim if axes_norm[0] < 0 else axes_norm[0]
                pos1 = axes_norm[1] + src_ndim if axes_norm[1] < 0 else axes_norm[1]
                target_pos = min(pos0, pos1)
                if target_pos != out_arr.ndim - 1:
                    out_arr = np.moveaxis(out_arr, -1, target_pos)
        out_areas = None
        if (need_coords or need_indices) and spec.get("cell_areas") is not None:
            gather_fn = _load_native_fn("gather_indexed_1d")
            areas_1d = np.ascontiguousarray(
                spec["cell_areas"], dtype=np.float64
            ).reshape(-1)
            out_areas = gather_fn(areas_1d, ny * nx, indices)
        out_spec = {
            "kind": "unstructured",
            "lats": out_lats,
            "lons": out_lons,
            "indices": indices,
            "npts_in": ny * nx,
            "cell_areas": out_areas,
            "grid": spec.get("grid"),
        }
        return out_arr, out_spec

    # mode == "bbox"
    fn = _load_native_fn("crop_2d_bbox")
    out_arr, row_start, row_end, col_runs, out_lats, out_lons, inside_mask = fn(
        work,
        lats_2d,
        lons_2d,
        north,
        west,
        south,
        east,
        bool(spec["periodic_x"]),
        bool(mask_outside),
        bool(need_coords),
    )
    if inv_perm is not None:
        out_arr = np.transpose(out_arr, inv_perm)

    new_grid: ProjectedGrid | CurvilinearGrid | None = None
    src_grid = spec.get("grid")
    if need_coords:
        if isinstance(src_grid, ProjectedGrid):
            new_grid = _cropped_projected_grid(src_grid, row_start, row_end, col_runs)
        elif isinstance(src_grid, CurvilinearGrid):
            out_areas_2d = None
            if src_grid.cell_areas is not None:
                gather_2d = _load_native_fn("gather_2d_bbox")
                ca = np.asarray(src_grid.cell_areas, dtype=np.float64).reshape((ny, nx))
                out_areas_2d = gather_2d(
                    ca, ny, nx, row_start, row_end, col_runs, None, False
                )
            out_nx = sum(c for _, c in col_runs)
            out_periodic = bool(src_grid.periodic_x and out_nx == nx)
            new_grid = CurvilinearGrid(
                lats_2d=out_lats,
                lons_2d=out_lons,
                periodic_x=out_periodic,
                tripolar_north=bool(
                    src_grid.tripolar_north and row_end == ny and out_nx == nx
                ),
                cell_areas=out_areas_2d,
                name=src_grid.name,
            )

    out_spec = {
        "kind": kind,
        "lats": out_lats,
        "lons": out_lons,
        "row_start": row_start,
        "row_end": row_end,
        "col_runs": col_runs,
        "ny": ny,
        "nx": nx,
        "inside_mask": inside_mask,
        "y_1d": spec.get("y_1d"),
        "x_1d": spec.get("x_1d"),
        "grid": new_grid if new_grid is not None else src_grid,
    }
    return out_arr, out_spec


def _build_target_grid_from_crop(out_spec: dict[str, Any]):
    kind = out_spec["kind"]
    if kind in _REGULAR_2D_KINDS:
        lats = out_spec["lats"]
        lons = out_spec["lons"]
        if lats.size >= 2 and lons.size >= 2:
            if kind == "irregular_ll":
                return irregular_latlon_grid(lats, lons)
            return regular_latlon_grid(latitudes=lats, longitudes=lons)
        return UnstructuredGrid(
            lats=np.repeat(lats, lons.size), lons=np.tile(lons, lats.size)
        )
    if kind == "reduced_gg":
        return UnstructuredGrid(
            lats=out_spec["lats"],
            lons=out_spec["lons"],
            name="reduced_gg_subarea",
        )
    if kind in {"projected", "curvilinear"} and out_spec.get("grid") is not None:
        return out_spec["grid"]
    if kind == "curvilinear":
        return CurvilinearGrid(lats_2d=out_spec["lats"], lons_2d=out_spec["lons"])
    return UnstructuredGrid(
        lats=out_spec["lats"],
        lons=out_spec["lons"],
        cell_areas=out_spec.get("cell_areas"),
    )


def _slice_x_or_y_coord(
    coord_1d: np.ndarray, runs: Sequence[tuple[int, int]]
) -> np.ndarray:
    if len(runs) == 1:
        s, c = runs[0]
        return coord_1d[s : s + c].copy()
    return np.concatenate([coord_1d[s : s + c] for s, c in runs])


def _spatial_dims_for_spec(spec: dict[str, Any]) -> tuple[str, ...]:
    kind = spec["kind"]
    if kind in _REGULAR_2D_KINDS:
        return (spec["lat_dim"], spec["lon_dim"])
    if kind in {"projected", "curvilinear"}:
        return (spec["y_dim"], spec["x_dim"])
    return (spec["dim"],)


def _spec_spatial_shape(
    spec: dict[str, Any], arr_shape: tuple[int, ...] | None = None
) -> tuple[int, ...]:
    kind = spec["kind"]
    if kind == "ambiguous_1d":
        exp_2d = (int(spec["lats_1d"].size), int(spec["lons_1d"].size))
        if arr_shape is not None and len(arr_shape) >= 2 and arr_shape[-2:] == exp_2d:
            return exp_2d
        return (int(spec["lats_1d"].size),)
    if kind in _REGULAR_2D_KINDS:
        return (int(spec["lats_1d"].size), int(spec["lons_1d"].size))
    if kind == "reduced_gg":
        return (int(spec["pl"].sum()),)
    if kind == "healpix":
        nside = int(spec["nside"])
        return (12 * nside * nside,)
    if kind == "unstructured":
        return (int(spec["lats_1d"].size),)
    lats_2d = spec["lats_2d"]
    return (int(lats_2d.shape[0]), int(lats_2d.shape[1]))


def _crop_out_spatial_shape(out_spec: dict[str, Any]) -> tuple[int, ...]:
    out_kind = out_spec["kind"]
    if out_kind in _REGULAR_2D_KINDS:
        return (int(out_spec["lats"].size), int(out_spec["lons"].size))
    if out_kind in {"projected", "curvilinear"}:
        return (int(out_spec["lats"].shape[0]), int(out_spec["lats"].shape[1]))
    return (int(out_spec["lats"].size),)


def _crop_block_with_plan(
    block: np.ndarray,
    area_tuple: tuple[float, float, float, float],
    spec: dict[str, Any],
    out_spec: dict[str, Any],
    *,
    mode: str,
    mask_outside: bool,
) -> np.ndarray:
    out_kind = out_spec["kind"]
    if out_kind in _REGULAR_2D_KINDS or out_kind == "reduced_gg":
        out_arr, _ = _crop_core(
            block,
            area_tuple,
            spec,
            mode=mode,
            mask_outside=mask_outside,
            axis=None,
            need_coords=False,
        )
        return out_arr
    if out_kind == "unstructured" and "indices" in out_spec:
        gather_fn = _load_native_fn("gather_indexed_1d")
        npts_in = int(out_spec["npts_in"])
        work = _wrap_array_ready(block)
        spatial_ndim = len(_spec_spatial_shape(spec, block.shape))
        if spatial_ndim == 2:
            work = work.reshape(work.shape[:-2] + (npts_in,))
        return gather_fn(work, npts_in, out_spec["indices"])
    if out_kind in {"projected", "curvilinear"} and "row_start" in out_spec:
        gather_2d = _load_native_fn("gather_2d_bbox")
        work = _wrap_array_ready(block)
        return gather_2d(
            work,
            out_spec["ny"],
            out_spec["nx"],
            out_spec["row_start"],
            out_spec["row_end"],
            out_spec["col_runs"],
            out_spec["inside_mask"] if mask_outside else None,
            bool(mask_outside),
        )
    out_arr, _ = _crop_core(
        block,
        area_tuple,
        spec,
        mode=mode,
        mask_outside=mask_outside,
        axis=None,
        need_coords=False,
    )
    return out_arr


def _area_lazy_move_to_end(
    darr: Any,
    spatial_shape: tuple[int, ...],
    axis: int | tuple[int, int] | None,
) -> tuple[Any, tuple[int, ...], tuple[int, ...] | None]:
    import dask.array as dask_da

    horiz_ndim = len(spatial_shape)
    if axis is None:
        axes_norm = tuple(range(darr.ndim - horiz_ndim, darr.ndim))
    else:
        axes_seq = (axis,) if isinstance(axis, int) else tuple(axis)
        if len(axes_seq) == 1 and horiz_ndim == 2:
            ax0 = (
                int(axes_seq[0]) + darr.ndim
                if int(axes_seq[0]) < 0
                else int(axes_seq[0])
            )
            axes_norm = (ax0, ax0 + 1) if ax0 + 1 < darr.ndim else (ax0 - 1, ax0)
        else:
            axes_norm = tuple(
                int(a) + darr.ndim if int(a) < 0 else int(a) for a in axes_seq
            )
    if tuple(darr.shape[a] for a in axes_norm) != spatial_shape:
        raise ValueError(
            f"horizontal slice shape {tuple(darr.shape[a] for a in axes_norm)} "
            f"does not match expected {spatial_shape}"
        )
    lead_axes = tuple(i for i in range(darr.ndim) if i not in axes_norm)
    perm = lead_axes + axes_norm
    if perm == tuple(range(darr.ndim)):
        return darr, darr.shape[: len(lead_axes)], None
    moved = dask_da.transpose(darr, perm)
    inv_perm = tuple(int(v) for v in np.argsort(perm))
    return moved, moved.shape[: len(lead_axes)], inv_perm


def _plan_area_slab_k(
    *,
    op_name: str,
    fixed_bytes_per_col: int,
    n_fields: int,
    cols: int,
    itemsize: int,
    chunk_size: int | Literal["auto"] | None,
    budget: ResourceBudget | None,
) -> int:
    op = OperatorCostProfile(
        name=op_name,
        fixed_table_bytes=cols * fixed_bytes_per_col,
        scratch_bytes_per_unit=cols * itemsize * 2,
        output_state_bytes=0,
        optimal_min_batch=16,
        optimal_max_batch=64,
        batch_axis_kind="level",
    )
    return resolve_slab_chunk_size(
        n_fields,
        cols,
        itemsize,
        chunk_size=chunk_size,
        budget=budget,
        operator=op,
    )


def _extract_da_ordered_raw(
    da: xr.DataArray,
    spatial_dims: tuple[str, ...],
) -> tuple[Any, tuple[str, ...], tuple[str, ...], tuple[str, ...]]:
    orig_dims = tuple(str(d) for d in da.dims)
    lead_dims = tuple(d for d in orig_dims if d not in spatial_dims)
    ordered_dims = lead_dims + spatial_dims
    da_ord = da if ordered_dims == orig_dims else da.transpose(*ordered_dims)
    raw_vals: Any = da_ord.data if is_dask_xarray(da_ord) else np.asarray(da_ord.data)
    return raw_vals, orig_dims, lead_dims, ordered_dims


def _restore_da_axis_order(
    arr: Any,
    out_dims: tuple[str, ...],
    restore_dims: tuple[str, ...],
) -> Any:
    if out_dims == restore_dims:
        return arr
    perm = [out_dims.index(d) for d in restore_dims]
    if is_dask_array(arr):
        import dask.array as dask_da

        return dask_da.transpose(arr, perm)
    return np.transpose(arr, perm)


def _crop_array_with_budget(
    arr: Any,
    area_tuple: tuple[float, float, float, float],
    spec: dict[str, Any],
    *,
    mode: str,
    mask_outside: bool,
    axis: int | tuple[int, int] | None,
    need_coords: bool,
    need_indices: bool = False,
    cached_plan: dict[str, Any] | None = None,
    chunk_size: int | Literal["auto"] | None = "auto",
    budget: ResourceBudget | None = None,
) -> tuple[Any, dict[str, Any]]:
    spatial_shape = _spec_spatial_shape(spec, arr.shape)
    spatial_ndim = len(spatial_shape)

    if is_dask_array(arr):
        import dask.array as dask_da

        moved, lead_shape, inv_perm = _area_lazy_move_to_end(arr, spatial_shape, axis)
        rechunk_spec = {moved.ndim - spatial_ndim + i: -1 for i in range(spatial_ndim)}
        d_ready = moved.rechunk(rechunk_spec)
        out_dtype = _area_output_dtype(d_ready.dtype)
        if cached_plan is None:
            dummy = np.empty((0, *spatial_shape), dtype=out_dtype)
            _, out_spec = _crop_core(
                dummy,
                area_tuple,
                spec,
                mode=mode,
                mask_outside=mask_outside,
                axis=None,
                need_coords=True,
                need_indices=need_indices,
            )
        else:
            out_spec = cached_plan
        out_spatial = _crop_out_spatial_shape(out_spec)
        lead_chunks = d_ready.chunks[: len(lead_shape)]
        out_chunks = lead_chunks + tuple((int(s),) for s in out_spatial)
        drop_axis = tuple(range(len(lead_shape), d_ready.ndim))
        new_axis = tuple(range(len(lead_shape), len(lead_shape) + len(out_spatial)))

        def _blk_crop(block: np.ndarray) -> np.ndarray:
            return _crop_block_with_plan(
                block,
                area_tuple,
                spec,
                out_spec,
                mode=mode,
                mask_outside=mask_outside,
            )

        out_d = map_blocks_with_context(
            _blk_crop,
            d_ready,
            context_budget=budget,
            dtype=out_dtype,
            chunks=out_chunks,
            drop_axis=drop_axis,
            new_axis=new_axis,
        )
        if inv_perm is not None:
            if len(out_spatial) == spatial_ndim:
                out_d = dask_da.transpose(out_d, inv_perm)
            elif axis is not None:
                axes_seq = (axis,) if isinstance(axis, int) else tuple(axis)
                pos = min(int(a) + arr.ndim if int(a) < 0 else int(a) for a in axes_seq)
                out_d = dask_da.moveaxis(out_d, -1, pos)
        return out_d, out_spec

    arr_np = np.asarray(arr)
    eff_axis = -1 if axis is None else axis
    if arr_np.ndim > spatial_ndim:
        moved_in, lead_shape, inv_perm = _move_horizontal_to_end_inv_perm(
            arr_np, spatial_shape, eff_axis
        )
        n_fields = math.prod(lead_shape)
        if n_fields > 1:
            cols = max(1, math.prod(spatial_shape))
            slab_k = _plan_area_slab_k(
                op_name="crop_area",
                fixed_bytes_per_col=16,
                n_fields=n_fields,
                cols=cols,
                itemsize=arr_np.dtype.itemsize,
                chunk_size=chunk_size,
                budget=budget,
            )
            if slab_k < n_fields:
                flat = moved_in.reshape((n_fields, *spatial_shape))
                out_arr: np.ndarray | None = None
                out_spec_res: dict[str, Any] | None = cached_plan
                with scoped_threads(budget.num_threads if budget is not None else None):
                    for s, e in _chunk_slices(n_fields, slab_k):
                        if out_spec_res is None:
                            part, out_spec_res = _crop_core(
                                flat[s:e],
                                area_tuple,
                                spec,
                                mode=mode,
                                mask_outside=mask_outside,
                                axis=None,
                                need_coords=need_coords,
                                need_indices=need_indices,
                            )
                        else:
                            part = _crop_block_with_plan(
                                flat[s:e],
                                area_tuple,
                                spec,
                                out_spec_res,
                                mode=mode,
                                mask_outside=mask_outside,
                            )
                        if out_arr is None:
                            out_arr = np.empty(
                                (n_fields, *part.shape[1:]), dtype=part.dtype
                            )
                        out_arr[s:e] = part
                assert out_arr is not None and out_spec_res is not None
                out_res = out_arr.reshape(lead_shape + out_arr.shape[1:])
                if inv_perm is not None:
                    out_spatial_ndim = out_arr.ndim - 1
                    if out_spatial_ndim == spatial_ndim:
                        out_res = np.transpose(out_res, inv_perm)
                    else:
                        axes_norm = _normalize_horizontal_axes(
                            arr_np.ndim, spatial_ndim, eff_axis
                        )
                        pos = min(axes_norm)
                        if pos != out_res.ndim - 1:
                            out_res = np.moveaxis(out_res, -1, pos)
                return out_res, out_spec_res

    with scoped_threads(budget.num_threads if budget is not None else None):
        if cached_plan is not None:
            return (
                _crop_block_with_plan(
                    arr_np,
                    area_tuple,
                    spec,
                    cached_plan,
                    mode=mode,
                    mask_outside=mask_outside,
                ),
                cached_plan,
            )
        return _crop_core(
            arr_np,
            area_tuple,
            spec,
            mode=mode,
            mask_outside=mask_outside,
            axis=axis,
            need_coords=need_coords,
            need_indices=need_indices,
        )


def _crop_da_raw(
    da,
    area_tuple: tuple[float, float, float, float],
    spec: dict[str, Any],
    *,
    mode: str,
    mask_outside: bool,
    cached_plan: dict[str, Any] | None = None,
    chunk_size: int | Literal["auto"] | None = "auto",
    budget: ResourceBudget | None = None,
) -> tuple[Any, tuple[str, ...], dict[str, Any]]:
    xr = import_xarray()
    spatial_dims = _spatial_dims_for_spec(spec)
    raw_vals, orig_dims, lead_dims, ordered_dims = _extract_da_ordered_raw(
        da, spatial_dims
    )

    out_arr, out_spec = _crop_array_with_budget(
        raw_vals,
        area_tuple,
        spec,
        mode=mode,
        mask_outside=mask_outside,
        axis=None,
        need_coords=(cached_plan is None),
        cached_plan=cached_plan,
        chunk_size=chunk_size,
        budget=budget,
    )

    out_kind = out_spec["kind"]
    xr_spatial = out_spec.get("_xr_spatial")
    if xr_spatial is None:
        xr_spatial = {}
        if out_kind in _REGULAR_2D_KINDS:
            lat_dim, lon_dim = spatial_dims
            xr_spatial[lat_dim] = xr.IndexVariable(lat_dim, out_spec["lats"])
            xr_spatial[lon_dim] = xr.IndexVariable(lon_dim, out_spec["lons"])
            out_dims = ordered_dims
            restore_dims = orig_dims
        elif out_kind in {"projected", "curvilinear"}:
            y_dim, x_dim = spatial_dims
            out_dims = ordered_dims
            if spec.get("y_1d") is not None:
                xr_spatial[y_dim] = xr.IndexVariable(
                    y_dim,
                    spec["y_1d"][out_spec["row_start"] : out_spec["row_end"]].copy(),
                )
            elif y_dim in da.coords and da.coords[y_dim].ndim == 1:
                xr_spatial[y_dim] = xr.IndexVariable(
                    y_dim,
                    np.asarray(da.coords[y_dim].values)[
                        out_spec["row_start"] : out_spec["row_end"]
                    ],
                )
            if spec.get("x_1d") is not None:
                xr_spatial[x_dim] = xr.IndexVariable(
                    x_dim, _slice_x_or_y_coord(spec["x_1d"], out_spec["col_runs"])
                )
            elif x_dim in da.coords and da.coords[x_dim].ndim == 1:
                xr_spatial[x_dim] = xr.IndexVariable(
                    x_dim,
                    _slice_x_or_y_coord(
                        np.asarray(da.coords[x_dim].values), out_spec["col_runs"]
                    ),
                )
            xr_spatial["latitude"] = xr.Variable((y_dim, x_dim), out_spec["lats"])
            xr_spatial["longitude"] = xr.Variable((y_dim, x_dim), out_spec["lons"])
            restore_dims = orig_dims
        else:
            if len(spatial_dims) == 1:
                pdim = spatial_dims[0]
                restore_dims = orig_dims
            else:
                pdim = "values"
                y_dim, x_dim = spatial_dims
                first_idx = min(orig_dims.index(y_dim), orig_dims.index(x_dim))
                rebuilt = [d for d in orig_dims if d not in spatial_dims]
                rebuilt.insert(first_idx, pdim)
                restore_dims = tuple(rebuilt)
            out_dims = lead_dims + (pdim,)
            xr_spatial[pdim] = xr.IndexVariable(
                pdim, np.arange(out_spec["lats"].size, dtype=np.int64)
            )
            xr_spatial["latitude"] = xr.Variable((pdim,), out_spec["lats"])
            xr_spatial["longitude"] = xr.Variable((pdim,), out_spec["lons"])
        out_spec["_xr_spatial"] = xr_spatial
    else:
        if out_kind in _REGULAR_2D_KINDS or out_kind in {"projected", "curvilinear"}:
            out_dims = ordered_dims
            restore_dims = orig_dims
        elif len(spatial_dims) == 1:
            pdim = spatial_dims[0]
            out_dims = lead_dims + (pdim,)
            restore_dims = orig_dims
        else:
            pdim = "values"
            y_dim, x_dim = spatial_dims
            first_idx = min(orig_dims.index(y_dim), orig_dims.index(x_dim))
            rebuilt = [d for d in orig_dims if d not in spatial_dims]
            rebuilt.insert(first_idx, pdim)
            restore_dims = tuple(rebuilt)
            out_dims = lead_dims + (pdim,)

    if out_dims != restore_dims:
        out_arr = _restore_da_axis_order(out_arr, out_dims, restore_dims)
    return out_arr, restore_dims, out_spec


def _crop_dataarray_with_spec(
    da: xr.DataArray,
    area_tuple: tuple[float, float, float, float],
    spec: dict[str, Any],
    *,
    mode: str,
    mask_outside: bool,
    keep_attrs: bool,
    cached_plan: dict[str, Any] | None = None,
    chunk_size: int | Literal["auto"] | None = "auto",
    budget: ResourceBudget | None = None,
) -> tuple[xr.DataArray, dict[str, Any]]:
    xr = import_xarray()
    kind = spec["kind"]
    spatial_dims = _spatial_dims_for_spec(spec)
    out_arr, restore_dims, out_spec = _crop_da_raw(
        da,
        area_tuple,
        spec,
        mode=mode,
        mask_outside=mask_outside,
        cached_plan=cached_plan,
        chunk_size=chunk_size,
        budget=budget,
    )

    out_kind = out_spec["kind"]
    keep_crs = bool(
        out_kind in _REGULAR_2D_KINDS
        or out_kind in {"reduced_gg", "projected", "curvilinear"}
    )
    referenced_gm = _referenced_grid_mapping_names(da)
    new_coords: dict[str, Any] = {}
    for cname, coord in da.coords.items():
        c_dims = tuple(coord.dims)
        if not set(c_dims).intersection(spatial_dims):
            if (
                not keep_crs
                and coord.ndim == 0
                and is_grid_mapping_coord(cname, coord, referenced_names=referenced_gm)
            ):
                continue
            new_coords[str(cname)] = coord

    new_coords.update(out_spec["_xr_spatial"])

    base_attrs = dict(da.attrs) if keep_attrs else {}
    attrs = update_cropped_grid_attrs(
        base_attrs,
        grid_kind=out_kind,
        lats=out_spec["lats"],
        lons=out_spec["lons"],
        pl=out_spec.get("pl"),
        grid=out_spec.get("grid"),
        keep_crs=keep_crs,
    )
    attrs = append_history(
        attrs,
        format_area_history(
            area=area_tuple,
            grid_label=_grid_name(spec.get("grid"))
            if spec.get("grid") is not None
            else out_kind,
            mode=mode if kind in {"projected", "curvilinear"} else None,
            mask_outside=mask_outside
            if kind in {"projected", "curvilinear"} and mode == "bbox"
            else False,
        ),
    )

    out_da = xr.DataArray(
        out_arr,
        dims=restore_dims,
        coords=new_coords,
        name=da.name,
        attrs=attrs,
    )
    return out_da, out_spec


def _prepare_dataset_horizontal_op(
    ds: xr.Dataset,
    *,
    variables: Sequence[str] | None,
    skip_non_horizontal: bool,
    keep_attrs: bool,
    eff_grid: Any,
    lats: Any,
    lons: Any,
    pl: Any,
    periodic_x: bool | None,
    dims: tuple[str, str] | str | None,
) -> tuple[Any, list[str], dict[str, Any], set[str], dict[str, Any]]:
    xr_mod = import_xarray()
    selected_names = (
        [str(v) for v in variables]
        if variables is not None
        else [str(v) for v in ds.data_vars]
    )
    if variables is not None:
        missing = [v for v in selected_names if v not in ds.data_vars]
        if missing:
            raise KeyError(f"variable(s) not found in Dataset: {missing}")

    template_spec = None
    for vname in selected_names:
        cand = ds[vname]
        try:
            cand_for_spec = (
                cand.assign_attrs({**ds.attrs, **cand.attrs})
                if (
                    eff_grid is None
                    and not has_grid_metadata(cand.attrs)
                    and has_grid_metadata(ds.attrs)
                )
                else cand
            )
            template_spec = _describe_da(
                cand_for_spec,
                grid=eff_grid,
                lats=lats,
                lons=lons,
                pl=pl,
                periodic_x=periodic_x,
                dims=dims,
            )
            break
        except ValueError:
            if variables is not None or not skip_non_horizontal:
                raise
            continue

    if template_spec is None:
        raise ValueError(
            "Dataset contains no horizontal variables matching grid/coordinates"
        )

    if template_spec["kind"] in _REGULAR_2D_KINDS:
        horiz_set: set[str] = {
            str(template_spec["lat_dim"]),
            str(template_spec["lon_dim"]),
        }
    elif template_spec["kind"] in {"projected", "curvilinear"}:
        horiz_set = {str(template_spec["y_dim"]), str(template_spec["x_dim"])}
    else:
        horiz_set = {str(template_spec["dim"])}

    out_data_vars: dict[str, Any] = {}
    for raw_vname, da in ds.data_vars.items():
        vname_s = str(raw_vname)
        if variables is not None and vname_s not in selected_names:
            continue
        if not horiz_set.issubset(set(da.dims)):
            if variables is not None or not skip_non_horizontal:
                raise ValueError(
                    f"variable {raw_vname!r} with dims {da.dims} lacks horizontal dims {sorted(horiz_set)}"
                )
            out_data_vars[vname_s] = xr_mod.Variable(
                da.dims, da.data, dict(da.attrs) if keep_attrs else {}
            )

    return xr_mod, selected_names, template_spec, horiz_set, out_data_vars


@overload
def crop_area(
    obj: xr.DataArray,
    area: tuple[float, float, float, float] | Sequence[float] | Mapping[str, float],
    *,
    grid: Any = None,
    source_grid: Any = None,
    lats: Any = None,
    lons: Any = None,
    pl: Any = None,
    mode: str = "bbox",
    mask_outside: bool = False,
    periodic_x: bool | None = None,
    axis: int | tuple[int, int] | None = None,
    dims: tuple[str, str] | str | None = None,
    variables: Sequence[str] | None = None,
    skip_non_horizontal: bool = True,
    keep_attrs: bool = True,
    return_coords: bool = False,
    return_grid: bool = False,
    chunk_size: int | Literal["auto"] | None = "auto",
    budget: ResourceBudget | None = None,
) -> xr.DataArray: ...


@overload
def crop_area(
    obj: xr.Dataset,
    area: tuple[float, float, float, float] | Sequence[float] | Mapping[str, float],
    *,
    grid: Any = None,
    source_grid: Any = None,
    lats: Any = None,
    lons: Any = None,
    pl: Any = None,
    mode: str = "bbox",
    mask_outside: bool = False,
    periodic_x: bool | None = None,
    axis: int | tuple[int, int] | None = None,
    dims: tuple[str, str] | str | None = None,
    variables: Sequence[str] | None = None,
    skip_non_horizontal: bool = True,
    keep_attrs: bool = True,
    return_coords: bool = False,
    return_grid: bool = False,
    chunk_size: int | Literal["auto"] | None = "auto",
    budget: ResourceBudget | None = None,
) -> xr.Dataset: ...


@overload
def crop_area(
    obj: np.ndarray[Any, Any],
    area: tuple[float, float, float, float] | Sequence[float] | Mapping[str, float],
    *,
    grid: Any = None,
    source_grid: Any = None,
    lats: Any = None,
    lons: Any = None,
    pl: Any = None,
    mode: str = "bbox",
    mask_outside: bool = False,
    periodic_x: bool | None = None,
    axis: int | tuple[int, int] | None = None,
    dims: tuple[str, str] | str | None = None,
    variables: Sequence[str] | None = None,
    skip_non_horizontal: bool = True,
    keep_attrs: bool = True,
    return_coords: bool = False,
    return_grid: bool = False,
    chunk_size: int | Literal["auto"] | None = "auto",
    budget: ResourceBudget | None = None,
) -> Any: ...


@overload
def crop_area(
    obj: Any,
    area: tuple[float, float, float, float] | Sequence[float] | Mapping[str, float],
    *,
    grid: Any = None,
    source_grid: Any = None,
    lats: Any = None,
    lons: Any = None,
    pl: Any = None,
    mode: str = "bbox",
    mask_outside: bool = False,
    periodic_x: bool | None = None,
    axis: int | tuple[int, int] | None = None,
    dims: tuple[str, str] | str | None = None,
    variables: Sequence[str] | None = None,
    skip_non_horizontal: bool = True,
    keep_attrs: bool = True,
    return_coords: bool = False,
    return_grid: bool = False,
    chunk_size: int | Literal["auto"] | None = "auto",
    budget: ResourceBudget | None = None,
) -> Any: ...


def crop_area(
    obj,
    area: tuple[float, float, float, float] | Sequence[float] | Mapping[str, float],
    *,
    grid=None,
    source_grid=None,
    lats=None,
    lons=None,
    pl=None,
    mode: str = "bbox",
    mask_outside: bool = False,
    periodic_x: bool | None = None,
    axis: int | tuple[int, int] | None = None,
    dims: tuple[str, str] | str | None = None,
    variables: Sequence[str] | None = None,
    skip_non_horizontal: bool = True,
    keep_attrs: bool = True,
    return_coords: bool = False,
    return_grid: bool = False,
    chunk_size: int | Literal["auto"] | None = "auto",
    budget: ResourceBudget | None = None,
):
    """Crop a field, ``xarray.DataArray``, or ``xarray.Dataset`` to an ECMWF MIR
    ``area = (north, west, south, east)`` geographic bounding box.

    Handles prime-meridian (``0°``/``360°``) and antimeridian (``±180°``) wrapping,
    full-longitude bands (``east - west >= 360°``), polar caps (``±90°``), and
    arbitrary leading/trailing batch dimensions natively in Rust.

    Parameters
    ----------
    obj : numpy.ndarray, xarray.DataArray, xarray.Dataset, or grid object
        Input field(s) or grid descriptor to crop.
    area : tuple[float, float, float, float] or Mapping
        Bounding box ``(north, west, south, east)`` in degrees following ECMWF MIR
        convention.
    grid, source_grid : str or grid object, optional
        Explicit grid specification (required for NumPy arrays unless ``lats``/``lons``
        are supplied; inferred automatically for ``xarray`` inputs with GRIB or CF coords).
    lats, lons, pl : array-like, optional
        Explicit coordinates / reduced-Gaussian row lengths for NumPy array inputs.
    mode : {"bbox", "packed"}, default "bbox"
        For :class:`~fullpos.grids.ProjectedGrid` and :class:`~fullpos.grids.CurvilinearGrid`:
        ``"bbox"`` returns a tight 2D bounding-index cutout (preserving CF ``grid_mapping``
        and supporting ``mask_outside`` and ``periodic_x`` seam wrapping);
        ``"packed"`` returns a 1D packed cutout containing only points strictly inside ``area``.
    mask_outside : bool, default False
        When ``mode="bbox"`` on a 2D projected or curvilinear mesh, fill points outside
        ``area`` with ``NaN``.
    periodic_x : bool, optional
        Override zonal periodicity on 2D curvilinear meshes.
    axis : int or tuple[int, int], optional
        Horizontal axis (or ``(lat_axis, lon_axis)``) for NumPy array inputs.
    dims : str or tuple[str, str], optional
        Explicit horizontal dimension name(s) for ``xarray`` inputs.
    variables : sequence[str], optional
        Variable subset to crop when ``obj`` is an ``xarray.Dataset``.
    skip_non_horizontal : bool, default True
        When ``obj`` is an ``xarray.Dataset`` and ``variables is None``, pass through
        variables that do not share the horizontal grid unchanged.
    keep_attrs : bool, default True
        Preserve non-grid metadata attributes and update ``GRIB_*`` / ``history``.
    return_coords : bool, default False
        For NumPy inputs, return ``(cropped_values, out_lats, out_lons)``.
    return_grid : bool, default False
        For NumPy inputs, return ``(cropped_values, target_grid)``.
    """
    if return_coords and return_grid:
        raise ValueError("pass at most one of return_coords or return_grid")
    if grid is not None and source_grid is not None:
        raise ValueError("pass either grid or source_grid, not both")
    eff_grid = grid if grid is not None else source_grid
    eff_mode = _normalize_mode(mode)
    area_tuple = _parse_area(area)

    if _is_grid_object(obj):
        spec = _describe_grid(grid=obj, periodic_x=periodic_x)
        shape = _spec_spatial_shape(spec)
        dummy = np.empty((0, *shape), dtype=np.float32)
        _, out_spec = _crop_core(
            dummy,
            area_tuple,
            spec,
            mode=eff_mode,
            mask_outside=mask_outside,
            axis=None,
            need_coords=True,
        )
        return _build_target_grid_from_crop(out_spec)

    if is_dataarray(obj):
        spec = _describe_da(
            obj,
            grid=eff_grid,
            lats=lats,
            lons=lons,
            pl=pl,
            periodic_x=periodic_x,
            dims=dims,
        )
        out_da, _ = _crop_dataarray_with_spec(
            obj,
            area_tuple,
            spec,
            mode=eff_mode,
            mask_outside=mask_outside,
            keep_attrs=keep_attrs,
            chunk_size=chunk_size,
            budget=budget,
        )
        return out_da

    if is_dataset(obj):
        ds: xr.Dataset = obj
        xr_mod, selected_names, template_spec, horiz_set, out_data_vars = (
            _prepare_dataset_horizontal_op(
                ds,
                variables=variables,
                skip_non_horizontal=skip_non_horizontal,
                keep_attrs=keep_attrs,
                eff_grid=eff_grid,
                lats=lats,
                lons=lons,
                pl=pl,
                periodic_x=periodic_x,
                dims=dims,
            )
        )

        cached_plan: dict[str, Any] | None = None
        keep_crs: bool = False
        out_kind: str = template_spec["kind"]
        var_grid_patch: dict[str, Any] | None = None

        for vname, da in ds.data_vars.items():
            if (variables is not None and str(vname) not in selected_names) or str(
                vname
            ) in out_data_vars:
                continue
            out_arr, restore_dims, cached_plan = _crop_da_raw(
                da,
                area_tuple,
                template_spec,
                mode=eff_mode,
                mask_outside=mask_outside,
                cached_plan=cached_plan,
                chunk_size=chunk_size,
                budget=budget,
            )
            if var_grid_patch is None:
                out_kind = cached_plan["kind"]
                keep_crs = bool(
                    out_kind in _REGULAR_2D_KINDS
                    or out_kind in {"reduced_gg", "projected", "curvilinear"}
                )
                var_grid_patch = (
                    update_cropped_grid_attrs(
                        {},
                        grid_kind=out_kind,
                        lats=cached_plan["lats"],
                        lons=cached_plan["lons"],
                        pl=cached_plan.get("pl"),
                        grid=cached_plan.get("grid"),
                        keep_crs=keep_crs,
                    )
                    if keep_attrs
                    else {}
                )
            if keep_attrs:
                if has_grid_metadata(da.attrs):
                    var_attrs = update_cropped_grid_attrs(
                        dict(da.attrs),
                        grid_kind=out_kind,
                        lats=cached_plan["lats"],
                        lons=cached_plan["lons"],
                        pl=cached_plan.get("pl"),
                        grid=cached_plan.get("grid"),
                        keep_crs=keep_crs,
                    )
                else:
                    var_attrs = clear_grid_grib_attrs(da.attrs)
                    if keep_crs:
                        for key in ("grid_mapping", "crs_wkt", "spatial_ref"):
                            if key in da.attrs:
                                var_attrs[key] = da.attrs[key]
                    var_attrs.update(var_grid_patch)
            else:
                var_attrs = {}
            out_data_vars[str(vname)] = xr_mod.Variable(
                restore_dims, out_arr, var_attrs
            )

        assert cached_plan is not None
        referenced_gm = _referenced_grid_mapping_names(ds)
        ds_coords: dict[str, Any] = {}
        for cname, coord in ds.coords.items():
            cname_s = str(cname)
            if set(coord.dims).intersection(horiz_set):
                continue
            if (
                not keep_crs
                and coord.ndim == 0
                and is_grid_mapping_coord(
                    cname_s, coord, referenced_names=referenced_gm
                )
            ):
                continue
            ds_coords[cname_s] = ds.variables[cname]
        ds_coords.update(cached_plan["_xr_spatial"])

        ds_attrs = dict(ds.attrs) if keep_attrs else {}
        ds_attrs = update_cropped_grid_attrs(
            ds_attrs,
            grid_kind=out_kind,
            lats=cached_plan["lats"],
            lons=cached_plan["lons"],
            pl=cached_plan.get("pl"),
            grid=cached_plan.get("grid"),
            keep_crs=keep_crs,
        )
        ds_attrs = append_history(
            ds_attrs,
            format_area_history(
                area=area_tuple,
                grid_label=_grid_name(template_spec.get("grid"))
                if template_spec.get("grid") is not None
                else out_kind,
                mode=eff_mode
                if template_spec["kind"] in {"projected", "curvilinear"}
                else None,
                mask_outside=mask_outside
                if template_spec["kind"] in {"projected", "curvilinear"}
                and eff_mode == "bbox"
                else False,
            ),
        )
        return xr_mod.Dataset(data_vars=out_data_vars, coords=ds_coords, attrs=ds_attrs)

    arr = obj if is_dask_array(obj) else np.asarray(obj)
    spec = _describe_grid(
        grid=eff_grid, lats=lats, lons=lons, pl=pl, periodic_x=periodic_x
    )
    need_coords = bool(return_coords or return_grid)
    out_arr, out_spec = _crop_array_with_budget(
        arr,
        area_tuple,
        spec,
        mode=eff_mode,
        mask_outside=mask_outside,
        axis=axis,
        need_coords=need_coords,
        chunk_size=chunk_size,
        budget=budget,
    )
    if return_coords:
        return out_arr, out_spec["lats"], out_spec["lons"]
    if return_grid:
        return out_arr, _build_target_grid_from_crop(out_spec)
    return out_arr


def _is_global_regular_lons(lons_1d: np.ndarray) -> bool:
    if lons_1d.size < 2:
        return False
    diffs = np.diff(np.asarray(lons_1d, dtype=np.float64))
    if not (bool(np.all(diffs > 0.0)) or bool(np.all(diffs < 0.0))):
        return False
    abs_diffs = np.abs(diffs)
    dlon = float(abs_diffs[0])
    if not np.isfinite(dlon) or dlon <= 0.0:
        return False
    if not bool(np.allclose(abs_diffs, dlon, rtol=1.0e-4, atol=1.0e-6)):
        return False
    raw_span = float(abs(lons_1d[-1] - lons_1d[0]))
    if raw_span > 360.0 + 1.0e-4:
        return False
    return (raw_span + dlon) >= 360.0 - 1.5 * dlon


def _is_global_irregular_lons(lons_1d: np.ndarray) -> bool:
    if lons_1d.size < 3:
        return False
    diffs = np.diff(np.asarray(lons_1d, dtype=np.float64))
    if not (bool(np.all(diffs > 0.0)) or bool(np.all(diffs < 0.0))):
        return False
    abs_diffs = np.abs(diffs)
    span = float(abs(lons_1d[-1] - lons_1d[0]))
    if span > 360.0 + 1.0e-4 or span <= 180.0:
        return False
    wrap_gap = 360.0 - span
    return bool(
        wrap_gap <= 90.0 + 1.0e-6
        and wrap_gap <= max(1.5 * float(np.max(abs_diffs)), 1.0e-6)
    )


def _shift_core(
    arr: np.ndarray,
    spec: dict[str, Any],
    *,
    convention: str | None,
    west: float | None,
    shift: float | None,
    axis: int | tuple[int, int] | None,
    compute_coords: bool,
) -> tuple[np.ndarray, np.ndarray | None, float, str]:
    kind = spec["kind"]
    if kind == "ambiguous_1d":
        spec = _resolve_ambiguous_1d_spec(
            spec,
            arr.ndim >= 2
            and arr.shape[-2:] == (spec["lats_1d"].size, spec["lons_1d"].size),
        )
        kind = spec["kind"]

    if kind in _REGULAR_2D_KINDS:
        lats_1d = spec["lats_1d"]
        lons_1d = spec["lons_1d"]
        target_west = _resolve_target_west(
            lons_1d, convention=convention, west=west, shift=shift
        )
        is_glob = (
            _is_global_irregular_lons(lons_1d)
            if kind == "irregular_ll"
            else _is_global_regular_lons(lons_1d)
        )
        if is_glob:
            fn = _load_native_fn("roll_regular_longitude")
            out_arr, (out_lons,) = _run_horizontal_end_op(
                arr,
                (int(lats_1d.size), int(lons_1d.size)),
                axis,
                lambda work: fn(work, lons_1d, target_west, compute_coords),
            )
            return out_arr, out_lons, target_west, kind
        # Partial regional regular slice: wrap longitude coordinates without breaking geographic contiguity
        out_arr = _copy_shift_output(arr)
        out_lons = (
            _load_native_fn("wrap_longitudes")(lons_1d, target_west)
            if compute_coords
            else None
        )
        return out_arr, out_lons, target_west, kind

    if kind == "reduced_gg":
        pl = spec["pl"]
        npts = int(pl.sum())
        first_lons = spec.get("ring_first_lons")
        hint = (
            first_lons
            if first_lons is not None
            else np.array([0.0, 180.0], dtype=np.float64)
        )
        if first_lons is None and convention is None and west is None and shift is None:
            target_west = -180.0
        else:
            target_west = _resolve_target_west(
                hint, convention=convention, west=west, shift=shift
            )

        if spec.get("is_global", True):
            fn = _load_native_fn("shift_reduced_gaussian_longitude")
            out_arr, (out_lons,) = _run_horizontal_end_op(
                arr,
                (npts,),
                axis,
                lambda work: fn(work, pl, target_west, first_lons, compute_coords),
            )
            return out_arr, out_lons, target_west, "reduced_gg"

        # Partial regional reduced_gg: preserve ordering, wrap coordinates if requested
        out_arr = _copy_shift_output(arr)
        out_lons = (
            _load_native_fn("wrap_longitudes")(spec["lons_1d"], target_west)
            if (compute_coords and spec.get("lons_1d") is not None)
            else None
        )
        return out_arr, out_lons, target_west, "reduced_gg"

    if kind == "healpix":
        grid: HealpixGrid = spec["grid"]
        cur_lons = grid.lon_values()
        target_west = _resolve_target_west(
            cur_lons, convention=convention, west=west, shift=shift
        )
        out_lons = (
            _load_native_fn("wrap_longitudes")(cur_lons, target_west)
            if compute_coords
            else None
        )
        return _copy_shift_output(arr), out_lons, target_west, "healpix"

    if kind == "unstructured":
        lons_1d = spec["lons_1d"]
        target_west = _resolve_target_west(
            lons_1d, convention=convention, west=west, shift=shift
        )
        out_lons = (
            _load_native_fn("wrap_longitudes")(lons_1d, target_west)
            if compute_coords
            else None
        )
        return _copy_shift_output(arr), out_lons, target_west, "unstructured"

    # ProjectedGrid / CurvilinearGrid
    lons_2d = spec["lons_2d"]
    target_west = _resolve_target_west(
        lons_2d, convention=convention, west=west, shift=shift
    )
    out_lons = (
        _load_native_fn("wrap_longitudes")(lons_2d, target_west)
        if compute_coords
        else None
    )
    return _copy_shift_output(arr), out_lons, target_west, kind


def _shift_array_with_budget(
    arr: Any,
    spec: dict[str, Any],
    *,
    convention: str | None,
    west: float | None,
    shift: float | None,
    axis: int | tuple[int, int] | None,
    compute_coords: bool,
    chunk_size: int | Literal["auto"] | None = "auto",
    budget: ResourceBudget | None = None,
) -> tuple[Any, np.ndarray | None, float, str]:
    spatial_shape = _spec_spatial_shape(spec, arr.shape)
    spatial_ndim = len(spatial_shape)

    if is_dask_array(arr):
        import dask.array as dask_da

        moved, lead_shape, inv_perm = _area_lazy_move_to_end(arr, spatial_shape, axis)
        rechunk_spec = {moved.ndim - spatial_ndim + i: -1 for i in range(spatial_ndim)}
        d_ready = moved.rechunk(rechunk_spec)
        out_dtype = _area_output_dtype(d_ready.dtype)
        dummy = np.empty((0, *spatial_shape), dtype=out_dtype)
        _, out_lons, target_west, out_kind = _shift_core(
            dummy,
            spec,
            convention=convention,
            west=west,
            shift=shift,
            axis=None,
            compute_coords=compute_coords,
        )

        def _blk_shift(block: np.ndarray) -> np.ndarray:
            out_b, _, _, _ = _shift_core(
                block,
                spec,
                convention=convention,
                west=west,
                shift=shift,
                axis=None,
                compute_coords=False,
            )
            return out_b

        out_d = map_blocks_with_context(
            _blk_shift,
            d_ready,
            context_budget=budget,
            dtype=out_dtype,
            chunks=d_ready.chunks,
        )
        if inv_perm is not None:
            out_d = dask_da.transpose(out_d, inv_perm)
        return out_d, out_lons, target_west, out_kind

    arr_np = np.asarray(arr)
    eff_axis = -1 if axis is None else axis
    if arr_np.ndim > spatial_ndim:
        moved_in, lead_shape, inv_perm = _move_horizontal_to_end_inv_perm(
            arr_np, spatial_shape, eff_axis
        )
        n_fields = math.prod(lead_shape)
        if n_fields > 1:
            cols = max(1, math.prod(spatial_shape))
            slab_k = _plan_area_slab_k(
                op_name="shift_longitude",
                fixed_bytes_per_col=8,
                n_fields=n_fields,
                cols=cols,
                itemsize=arr_np.dtype.itemsize,
                chunk_size=chunk_size,
                budget=budget,
            )
            if slab_k < n_fields:
                flat = moved_in.reshape((n_fields, *spatial_shape))
                out_arr: np.ndarray | None = None
                slab_out_lons: np.ndarray | None = None
                target_west = 0.0
                out_kind = spec["kind"]
                with scoped_threads(budget.num_threads if budget is not None else None):
                    for s, e in _chunk_slices(n_fields, slab_k):
                        part, slab_lons, target_west, out_kind = _shift_core(
                            flat[s:e],
                            spec,
                            convention=convention,
                            west=west,
                            shift=shift,
                            axis=None,
                            compute_coords=(compute_coords and slab_out_lons is None),
                        )
                        if slab_out_lons is None and slab_lons is not None:
                            slab_out_lons = slab_lons
                        if out_arr is None:
                            out_arr = np.empty(
                                (n_fields, *spatial_shape), dtype=part.dtype
                            )
                        out_arr[s:e] = part
                assert out_arr is not None
                out_res = out_arr.reshape(lead_shape + spatial_shape)
                if inv_perm is not None:
                    out_res = np.transpose(out_res, inv_perm)
                return out_res, slab_out_lons, target_west, out_kind

    with scoped_threads(budget.num_threads if budget is not None else None):
        return _shift_core(
            arr_np,
            spec,
            convention=convention,
            west=west,
            shift=shift,
            axis=axis,
            compute_coords=compute_coords,
        )


def _shift_da_raw(
    da,
    spec: dict[str, Any],
    *,
    convention: str | None,
    west: float | None,
    shift: float | None,
    cached_lons: np.ndarray | None = None,
    chunk_size: int | Literal["auto"] | None = "auto",
    budget: ResourceBudget | None = None,
) -> tuple[Any, tuple[str, ...], np.ndarray | None, float, str, tuple[str, ...]]:
    spatial_dims = _spatial_dims_for_spec(spec)
    raw_vals, orig_dims, _, ordered_dims = _extract_da_ordered_raw(da, spatial_dims)

    need_coords = cached_lons is None
    out_arr, out_lons_new, target_west, out_kind = _shift_array_with_budget(
        raw_vals,
        spec,
        convention=convention,
        west=west,
        shift=shift,
        axis=None,
        compute_coords=need_coords,
        chunk_size=chunk_size,
        budget=budget,
    )
    out_lons = out_lons_new if out_lons_new is not None else cached_lons
    if (
        out_lons is None
        and out_kind == "reduced_gg"
        and not spec.get("is_global", True)
    ):
        _, lon_c = _find_coord_by_names(da, ("longitude", "lon"))
        if lon_c is not None:
            out_lons = _load_native_fn("wrap_longitudes")(
                np.asarray(lon_c.values, dtype=np.float64), target_west
            )
    out_arr = _restore_da_axis_order(out_arr, ordered_dims, orig_dims)
    return out_arr, orig_dims, out_lons, target_west, out_kind, spatial_dims


def _build_shift_da_spatial(
    coords_mapping,
    spec: dict[str, Any],
    out_kind: str,
    out_lons: np.ndarray | None,
    spatial_dims: tuple[str, ...],
) -> dict[str, Any]:
    xr = import_xarray()
    lon_coord_name = next(
        (name for name in ("longitude", "lon") if name in coords_mapping), None
    )
    target_lon_name = lon_coord_name or "longitude"
    xr_spatial: dict[str, Any] = {}
    if out_kind in _REGULAR_2D_KINDS:
        lon_dim = spec["lon_dim"]
        if out_lons is not None:
            xr_spatial[lon_dim] = xr.IndexVariable(lon_dim, out_lons)
    elif out_kind in {"projected", "curvilinear"}:
        y_dim, x_dim = spatial_dims
        if out_lons is not None:
            xr_spatial[target_lon_name] = xr.Variable((y_dim, x_dim), out_lons)
    else:
        pdim = spatial_dims[0]
        if out_lons is not None:
            xr_spatial[target_lon_name] = xr.Variable((pdim,), out_lons)
        if (
            out_kind == "healpix"
            and "latitude" not in coords_mapping
            and "lat" not in coords_mapping
            and spec.get("grid") is not None
        ):
            xr_spatial["latitude"] = xr.Variable((pdim,), spec["grid"].lat_values())
    return xr_spatial


def _shift_dataarray_with_spec(
    da: xr.DataArray,
    spec: dict[str, Any],
    *,
    convention: str | None,
    west: float | None,
    shift: float | None,
    keep_attrs: bool,
    cached_lons: np.ndarray | None = None,
    cached_west: float | None = None,
    chunk_size: int | Literal["auto"] | None = "auto",
    budget: ResourceBudget | None = None,
) -> tuple[xr.DataArray, np.ndarray | None, float, str]:
    xr = import_xarray()
    out_arr, orig_dims, out_lons, target_west, out_kind, spatial_dims = _shift_da_raw(
        da,
        spec,
        convention=convention,
        west=west,
        shift=shift,
        cached_lons=cached_lons,
        chunk_size=chunk_size,
        budget=budget,
    )
    new_coords = dict(da.coords)
    new_coords.update(
        _build_shift_da_spatial(da.coords, spec, out_kind, out_lons, spatial_dims)
    )

    base_attrs = dict(da.attrs) if keep_attrs else {}
    attrs = update_shifted_longitude_attrs(
        base_attrs,
        grid_kind=out_kind,
        lons=out_lons,
        grid=spec.get("grid"),
        keep_crs=True,
    )
    attrs = append_history(
        attrs,
        format_shift_longitude_history(
            target_west=target_west,
            grid_label=_grid_name(spec.get("grid"))
            if spec.get("grid") is not None
            else out_kind,
        ),
    )

    out_da = xr.DataArray(
        out_arr,
        dims=orig_dims,
        coords=new_coords,
        name=da.name,
        attrs=attrs,
    )
    return out_da, out_lons, target_west, out_kind


@overload
def shift_longitude(
    obj: xr.DataArray,
    *,
    convention: str | None = None,
    west: float | None = None,
    shift: float | None = None,
    grid: Any = None,
    source_grid: Any = None,
    lats: Any = None,
    lons: Any = None,
    pl: Any = None,
    periodic_x: bool | None = None,
    axis: int | tuple[int, int] | None = None,
    dims: tuple[str, str] | str | None = None,
    variables: Sequence[str] | None = None,
    skip_non_horizontal: bool = True,
    keep_attrs: bool = True,
    return_coords: bool = False,
    return_grid: bool = False,
    chunk_size: int | Literal["auto"] | None = "auto",
    budget: ResourceBudget | None = None,
) -> xr.DataArray: ...


@overload
def shift_longitude(
    obj: xr.Dataset,
    *,
    convention: str | None = None,
    west: float | None = None,
    shift: float | None = None,
    grid: Any = None,
    source_grid: Any = None,
    lats: Any = None,
    lons: Any = None,
    pl: Any = None,
    periodic_x: bool | None = None,
    axis: int | tuple[int, int] | None = None,
    dims: tuple[str, str] | str | None = None,
    variables: Sequence[str] | None = None,
    skip_non_horizontal: bool = True,
    keep_attrs: bool = True,
    return_coords: bool = False,
    return_grid: bool = False,
    chunk_size: int | Literal["auto"] | None = "auto",
    budget: ResourceBudget | None = None,
) -> xr.Dataset: ...


@overload
def shift_longitude(
    obj: np.ndarray[Any, Any],
    *,
    convention: str | None = None,
    west: float | None = None,
    shift: float | None = None,
    grid: Any = None,
    source_grid: Any = None,
    lats: Any = None,
    lons: Any = None,
    pl: Any = None,
    periodic_x: bool | None = None,
    axis: int | tuple[int, int] | None = None,
    dims: tuple[str, str] | str | None = None,
    variables: Sequence[str] | None = None,
    skip_non_horizontal: bool = True,
    keep_attrs: bool = True,
    return_coords: bool = False,
    return_grid: bool = False,
    chunk_size: int | Literal["auto"] | None = "auto",
    budget: ResourceBudget | None = None,
) -> Any: ...


@overload
def shift_longitude(
    obj: Any,
    *,
    convention: str | None = None,
    west: float | None = None,
    shift: float | None = None,
    grid: Any = None,
    source_grid: Any = None,
    lats: Any = None,
    lons: Any = None,
    pl: Any = None,
    periodic_x: bool | None = None,
    axis: int | tuple[int, int] | None = None,
    dims: tuple[str, str] | str | None = None,
    variables: Sequence[str] | None = None,
    skip_non_horizontal: bool = True,
    keep_attrs: bool = True,
    return_coords: bool = False,
    return_grid: bool = False,
    chunk_size: int | Literal["auto"] | None = "auto",
    budget: ResourceBudget | None = None,
) -> Any: ...


def shift_longitude(
    obj,
    *,
    convention: str | None = None,
    west: float | None = None,
    shift: float | None = None,
    grid=None,
    source_grid=None,
    lats=None,
    lons=None,
    pl=None,
    periodic_x: bool | None = None,
    axis: int | tuple[int, int] | None = None,
    dims: tuple[str, str] | str | None = None,
    variables: Sequence[str] | None = None,
    skip_non_horizontal: bool = True,
    keep_attrs: bool = True,
    return_coords: bool = False,
    return_grid: bool = False,
    chunk_size: int | Literal["auto"] | None = "auto",
    budget: ResourceBudget | None = None,
):
    """Shift / wrap longitude coordinates and data arrays (``[0, 360) <-> [-180, 180)``
    or arbitrary western boundary ``west`` / ``shift`` offset).

    Uses a fused single-pass Rayon longitude roll on regular 2D (``LL`` / ``F*``) grids,
    per-ring cyclic shifting on reduced Gaussian (``O*`` / ``N*``) grids, and
    vectorized Rayon wrapping on ``H*`` / ``HN*`` / ``UnstructuredGrid`` /
    ``CurvilinearGrid`` / ``ProjectedGrid``.
    """
    if return_coords and return_grid:
        raise ValueError("pass at most one of return_coords or return_grid")
    if grid is not None and source_grid is not None:
        raise ValueError("pass either grid or source_grid, not both")
    eff_grid = grid if grid is not None else source_grid

    if _is_grid_object(obj):
        parsed = obj
        if isinstance(parsed, RegularLatLonGrid):
            glats, glons = _regular_latlon_axes_ro(parsed)
            target_west = _resolve_target_west(
                glons, convention=convention, west=west, shift=shift
            )
            is_glob = (
                _is_global_irregular_lons(glons)
                if parsed.is_irregular_ll
                else _is_global_regular_lons(glons)
            )
            if is_glob:
                _, out_lons = _load_native_fn("roll_regular_longitude")(
                    np.empty((0, glats.size, glons.size), dtype=np.float32),
                    glons,
                    target_west,
                    True,
                )
            else:
                out_lons = _load_native_fn("wrap_longitudes")(glons, target_west)
            return _build_regular_ll_target_grid(
                glats, out_lons, name=parsed.name, kind=parsed.kind
            )
        if isinstance(parsed, UnstructuredGrid):
            target_west = _resolve_target_west(
                parsed.lons, convention=convention, west=west, shift=shift
            )
            out_lons = _load_native_fn("wrap_longitudes")(parsed.lons, target_west)
            return UnstructuredGrid(
                lats=parsed.lats,
                lons=out_lons,
                cell_areas=parsed.cell_areas,
                triangles=parsed.triangles,
                quads=parsed.quads,
                cell_offsets=parsed.cell_offsets,
                cell_vertices=parsed.cell_vertices,
                name=parsed.name,
            )
        if isinstance(parsed, CurvilinearGrid):
            target_west = _resolve_target_west(
                parsed.lons_2d, convention=convention, west=west, shift=shift
            )
            out_lons = _load_native_fn("wrap_longitudes")(parsed.lons_2d, target_west)
            return CurvilinearGrid(
                lats_2d=parsed.lats_2d,
                lons_2d=out_lons,
                periodic_x=parsed.periodic_x,
                tripolar_north=parsed.tripolar_north,
                cell_areas=parsed.cell_areas,
                name=parsed.name,
            )
        if isinstance(parsed, HealpixGrid):
            glons = parsed.lon_values()
            target_west = _resolve_target_west(
                glons, convention=convention, west=west, shift=shift
            )
            out_lons = _load_native_fn("wrap_longitudes")(glons, target_west)
            return UnstructuredGrid(
                lats=parsed.lat_values(), lons=out_lons, name=parsed.name
            )
        if isinstance(parsed, GaussianGrid):
            glats = _gaussian_latitudes_ecmwf_ro(parsed.nlat)
            if parsed.is_reduced:
                pl_arr = _native_pl_i32(parsed).astype(np.int64)
                target_west = _resolve_target_west(
                    np.array([0.0, 180.0], dtype=np.float64),
                    convention=convention,
                    west=west,
                    shift=shift,
                )
                _, out_lons = _load_native_fn("shift_reduced_gaussian_longitude")(
                    np.empty((0, parsed.size), dtype=np.float32),
                    pl_arr,
                    target_west,
                    None,
                    True,
                )
                return UnstructuredGrid(
                    lats=np.repeat(glats, pl_arr),
                    lons=out_lons,
                    name=parsed.name,
                )
            glons = _regular_longitudes_ro(parsed.work_nlon)
            target_west = _resolve_target_west(
                glons, convention=convention, west=west, shift=shift
            )
            _, out_lons = _load_native_fn("roll_regular_longitude")(
                np.empty((0, glats.size, glons.size), dtype=np.float32),
                glons,
                target_west,
                True,
            )
            return regular_latlon_grid(
                latitudes=glats, longitudes=out_lons, name=parsed.name
            )
        if isinstance(parsed, ProjectedGrid):
            return parsed

    if is_dataarray(obj):
        spec = _describe_da(
            obj,
            grid=eff_grid,
            lats=lats,
            lons=lons,
            pl=pl,
            periodic_x=periodic_x,
            dims=dims,
        )
        out_da, _, _, _ = _shift_dataarray_with_spec(
            obj,
            spec,
            convention=convention,
            west=west,
            shift=shift,
            keep_attrs=keep_attrs,
            chunk_size=chunk_size,
            budget=budget,
        )
        return out_da

    if is_dataset(obj):
        ds: xr.Dataset = obj
        xr_mod, selected_names, template_spec, _, out_data_vars = (
            _prepare_dataset_horizontal_op(
                ds,
                variables=variables,
                skip_non_horizontal=skip_non_horizontal,
                keep_attrs=keep_attrs,
                eff_grid=eff_grid,
                lats=lats,
                lons=lons,
                pl=pl,
                periodic_x=periodic_x,
                dims=dims,
            )
        )

        cached_lons: np.ndarray | None = None
        resolved_west: float = 0.0
        resolved_kind: str = template_spec["kind"]
        xr_spatial: dict[str, Any] | None = None
        var_shift_patch: dict[str, Any] | None = None

        for vname, da in ds.data_vars.items():
            if (variables is not None and str(vname) not in selected_names) or str(
                vname
            ) in out_data_vars:
                continue
            out_arr, orig_dims, out_lons, resolved_west, resolved_kind, spatial_dims = (
                _shift_da_raw(
                    da,
                    template_spec,
                    convention=convention,
                    west=west,
                    shift=shift,
                    cached_lons=cached_lons,
                    chunk_size=chunk_size,
                    budget=budget,
                )
            )
            if cached_lons is None:
                cached_lons = out_lons
            if xr_spatial is None:
                xr_spatial = _build_shift_da_spatial(
                    ds.coords, template_spec, resolved_kind, cached_lons, spatial_dims
                )
                var_shift_patch = (
                    update_shifted_longitude_attrs(
                        {},
                        grid_kind=resolved_kind,
                        lons=cached_lons,
                        grid=template_spec.get("grid"),
                        keep_crs=True,
                    )
                    if keep_attrs
                    else {}
                )
            if keep_attrs:
                assert var_shift_patch is not None
                if has_grid_metadata(da.attrs):
                    var_attrs = update_shifted_longitude_attrs(
                        dict(da.attrs),
                        grid_kind=resolved_kind,
                        lons=cached_lons,
                        grid=template_spec.get("grid"),
                        keep_crs=True,
                    )
                else:
                    var_attrs = dict(da.attrs)
                    var_attrs.pop("GRIB_md5GridSection", None)
                    var_attrs.update(var_shift_patch)
            else:
                var_attrs = {}
            out_data_vars[str(vname)] = xr_mod.Variable(orig_dims, out_arr, var_attrs)

        ds_coords: dict[str, Any] = {
            str(cname): ds.variables[cname] for cname in ds.coords
        }
        if xr_spatial is not None:
            ds_coords.update(xr_spatial)

        ds_attrs = dict(ds.attrs) if keep_attrs else {}
        ds_attrs = update_shifted_longitude_attrs(
            ds_attrs,
            grid_kind=resolved_kind,
            lons=cached_lons,
            grid=template_spec.get("grid"),
            keep_crs=True,
        )
        ds_attrs = append_history(
            ds_attrs,
            format_shift_longitude_history(
                target_west=resolved_west,
                grid_label=_grid_name(template_spec.get("grid"))
                if template_spec.get("grid") is not None
                else resolved_kind,
            ),
        )
        return xr_mod.Dataset(data_vars=out_data_vars, coords=ds_coords, attrs=ds_attrs)

    arr = obj if is_dask_array(obj) else np.asarray(obj)
    spec = _describe_grid(
        grid=eff_grid, lats=lats, lons=lons, pl=pl, periodic_x=periodic_x
    )
    need_coords = bool(return_coords or return_grid)
    out_arr, out_lons, target_west, out_kind = _shift_array_with_budget(
        arr,
        spec,
        convention=convention,
        west=west,
        shift=shift,
        axis=axis,
        compute_coords=need_coords,
        chunk_size=chunk_size,
        budget=budget,
    )
    if return_coords:
        return out_arr, out_lons
    if return_grid:
        return out_arr, _build_target_grid_from_shift(spec, out_lons, out_kind)
    return out_arr


def _build_regular_ll_target_grid(
    lats_1d: np.ndarray,
    out_lons: np.ndarray,
    *,
    name: str | None = None,
    kind: str = "regular_ll",
):
    if lats_1d.size >= 2 and out_lons.size >= 2:
        dlat = np.diff(np.asarray(lats_1d, dtype=np.float64))
        dlon = np.diff(np.asarray(out_lons, dtype=np.float64))
        lat_mono = bool(np.all(dlat > 0.0) or np.all(dlat < 0.0))
        lon_mono = bool(np.all(dlon > 0.0) or np.all(dlon < 0.0))
        if lat_mono and lon_mono:
            if kind == "irregular_ll":
                return irregular_latlon_grid(lats_1d, out_lons, name=name)
            return regular_latlon_grid(
                latitudes=lats_1d, longitudes=out_lons, name=name
            )
    return UnstructuredGrid(
        lats=np.repeat(lats_1d, out_lons.size),
        lons=np.tile(out_lons, lats_1d.size),
        name=name or ("irregular_ll" if kind == "irregular_ll" else "regular_ll"),
    )


def _build_target_grid_from_shift(
    spec: dict[str, Any], out_lons: np.ndarray | None, out_kind: str
):
    src_grid = spec.get("grid")
    if out_kind in _REGULAR_2D_KINDS:
        assert out_lons is not None
        lats_1d = spec["lats_1d"]
        name = _grid_name(src_grid) if src_grid is not None else None
        eff_kind = (
            "irregular_ll"
            if (
                out_kind == "irregular_ll"
                or (
                    isinstance(src_grid, RegularLatLonGrid) and src_grid.is_irregular_ll
                )
            )
            else "regular_ll"
        )
        return _build_regular_ll_target_grid(
            lats_1d, out_lons, name=name, kind=eff_kind
        )
    if out_kind == "reduced_gg":
        assert out_lons is not None
        lats_1d = (
            spec["lats_1d"]
            if spec.get("lats_1d") is not None
            else np.repeat(spec["ring_lats"], spec["pl"])
        )
        name = _grid_name(src_grid) if src_grid is not None else "reduced_gg"
        return UnstructuredGrid(lats=lats_1d, lons=out_lons, name=name)
    if out_kind == "healpix":
        assert out_lons is not None and isinstance(src_grid, HealpixGrid)
        return UnstructuredGrid(
            lats=src_grid.lat_values(), lons=out_lons, name=src_grid.name
        )
    if out_kind == "unstructured":
        assert out_lons is not None
        if isinstance(src_grid, UnstructuredGrid):
            return UnstructuredGrid(
                lats=src_grid.lats,
                lons=out_lons,
                cell_areas=src_grid.cell_areas,
                triangles=src_grid.triangles,
                quads=src_grid.quads,
                cell_offsets=src_grid.cell_offsets,
                cell_vertices=src_grid.cell_vertices,
                name=src_grid.name,
            )
        return UnstructuredGrid(lats=spec["lats_1d"], lons=out_lons)
    if out_kind == "curvilinear":
        assert out_lons is not None
        if isinstance(src_grid, CurvilinearGrid):
            return CurvilinearGrid(
                lats_2d=src_grid.lats_2d,
                lons_2d=out_lons,
                periodic_x=src_grid.periodic_x,
                tripolar_north=src_grid.tripolar_north,
                cell_areas=src_grid.cell_areas,
                name=src_grid.name,
            )
        return CurvilinearGrid(
            lats_2d=spec["lats_2d"],
            lons_2d=out_lons,
            periodic_x=bool(spec.get("periodic_x", False)),
        )
    return src_grid


__all__ = ["crop_area", "shift_longitude"]
