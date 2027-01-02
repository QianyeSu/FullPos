"""Native Arakawa-C staggered ocean grid operators and flux-conservative vector regridding.

Provides Pure-Rust, Rayon-parallel, native ``float32`` / ``float64`` staggered ocean
kinematics and coastline-aware vector remapping for ``NEMO`` / ``ORCA``, ``MITgcm``,
``MOM6``, and coupled ERA6 ocean-atmosphere grids:

- :class:`ArakawaCGrid` — validated staggered ``T`` / ``U`` / ``V`` / ``F`` mesh with
  automatic 3D spherical great-circle metric inference (``e1t/e2t/e1u/e2u/e1v/e2v/e1f/e2f``),
  land-sea coastline masks (``tmask/umask/vmask/fmask``), zonal periodicity (``periodic_x``),
  and tripolar Arctic north-fold seam handling (``north_fold="none" | "T" | "F"``).
- :func:`cgrid_divergence` — exact finite-volume ``T``-cell divergence with optional
  vertical ``e3u/e3v/e3t`` volume-transport weighting and zero-flux dry coastlines.
- :func:`cgrid_vorticity` — exact ``F``-point Kelvin–Stokes relative vorticity with
  ``fmask`` and ``free_slip`` / ``no_slip`` / ``masked`` coastline options.
- :func:`cgrid_to_agrid` & :func:`agrid_to_cgrid` — flux/metric-weighted staggered
  face-to-center and center-to-face vector reconstruction with zero cross-coastline
  bleeding, tripolar north-fold vector continuity, and optional 3D spherical rotation.
- :func:`regrid_staggered_vector` — coastline-masked wet-only flux conversion, 3D
  spherical Cartesian vector rotation, and conservative / horizontal remapping onto
  any ``FullPos`` A-grid or target :class:`ArakawaCGrid`.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

from ._grid_utils import (
    _leading_coords,
    _move_horizontal_to_end,
    _normalize_horizontal_axes,
    _referenced_grid_mapping_names,
    _resolve_horizontal_axes,
    _restore_horizontal_order,
    is_grid_mapping_coord,
)
from ._mask_validation import coerce_bool_mask
from ._resource_budget import (
    OperatorCostProfile,
    map_blocks_with_context,
    resolve_slab_chunk_size,
    scoped_threads,
)
from ._xarray_compat import (
    import_xarray,
    is_dask_array,
    is_dataarray,
    is_dataset,
)
from .grids import (
    EARTH_RADIUS_ECMWF,
    CurvilinearGrid,
    GaussianGrid,
    HealpixGrid,
    ProjectedGrid,
    RegularLatLonGrid,
    UnstructuredGrid,
    _opt_array_equal as _optional_array_equal,
    curvilinear_grid,
    parse_grid,
)
from .metadata import (
    append_history,
    clear_grid_grib_attrs,
    finalize_attrs,
    format_regrid_history,
    update_target_grid_attrs,
)
from .native import get_native_module

if TYPE_CHECKING:
    import xarray as xr

_CANONICAL_CGRID_PAIRS: tuple[tuple[str, str], ...] = (
    ("uo", "vo"),
    ("vozocrtx", "vomecrty"),
    ("u", "v"),
    ("u_c", "v_c"),
    ("u_t", "v_t"),
    ("u_vel", "v_vel"),
    ("eastward_sea_water_velocity", "northward_sea_water_velocity"),
)

_STANDARD_CGRID_HDIM_PAIRS: tuple[tuple[str, str], ...] = (
    ("y", "x"),
    ("lat", "lon"),
    ("latitude", "longitude"),
    ("j", "i"),
    ("j", "i_g"),
    ("j_g", "i"),
    ("j_g", "i_g"),
    ("nj", "ni"),
    ("yh", "xh"),
    ("yq", "xq"),
    ("yh", "xq"),
    ("yq", "xh"),
    ("eta_rho", "xi_rho"),
    ("eta_u", "xi_u"),
    ("eta_v", "xi_v"),
    ("eta_psi", "xi_psi"),
    ("YC", "XC"),
    ("YC", "XG"),
    ("YG", "XC"),
    ("YG", "XG"),
    ("yt_ocean", "xt_ocean"),
    ("yu_ocean", "xu_ocean"),
    ("y_T", "x_T"),
    ("y_C", "x_C"),
    ("y_U", "x_U"),
    ("y_V", "x_V"),
    ("y_F", "x_F"),
    ("ny", "nx"),
    ("nlat", "nlon"),
)

_STANDARD_CGRID_HDIM_PAIR_SET: frozenset[tuple[str, str]] = frozenset(
    _STANDARD_CGRID_HDIM_PAIRS
)

_STAGGERED_CGRID_FAMILIES: tuple[frozenset[tuple[str, str]], ...] = (
    frozenset({("yh", "xh"), ("yh", "xq"), ("yq", "xh"), ("yq", "xq")}),
    frozenset(
        {
            ("eta_rho", "xi_rho"),
            ("eta_u", "xi_u"),
            ("eta_v", "xi_v"),
            ("eta_psi", "xi_psi"),
        }
    ),
    frozenset({("j", "i"), ("j", "i_g"), ("j_g", "i"), ("j_g", "i_g")}),
    frozenset({("YC", "XC"), ("YC", "XG"), ("YG", "XC"), ("YG", "XG")}),
    frozenset({("yt_ocean", "xt_ocean"), ("yu_ocean", "xu_ocean")}),
    frozenset(
        {("y_T", "x_T"), ("y_C", "x_C"), ("y_U", "x_U"), ("y_V", "x_V"), ("y_F", "x_F")}
    ),
)

__all__ = [
    "ArakawaCGrid",
    "agrid_to_cgrid",
    "cgrid_divergence",
    "cgrid_to_agrid",
    "cgrid_vorticity",
    "regrid_staggered_vector",
]


def _get_native() -> Any:
    return get_native_module()


def _normalize_north_fold(north_fold: str) -> str:
    key = str(north_fold).strip().lower().replace("-", "_")
    if key in {"none", "off", "false", ""}:
        return "none"
    if key in {"t", "t_pivot", "tpivot"}:
        return "T"
    if key in {"f", "f_pivot", "fpivot"}:
        return "F"
    raise ValueError(f"unknown north_fold {north_fold!r}; expected 'none', 'T', or 'F'")


def _extract_grid_latlon_deg(
    grid_obj: Any, expected_shape: tuple[int, int] | None = None
) -> tuple[np.ndarray, np.ndarray]:
    if isinstance(grid_obj, CurvilinearGrid):
        la, lo = grid_obj.lats_2d, grid_obj.lons_2d
    elif isinstance(grid_obj, ProjectedGrid):
        la, lo, _, _, _ = grid_obj.latlon_and_rotation()
    elif isinstance(grid_obj, RegularLatLonGrid):
        la_1d = grid_obj.lat_values()
        lo_1d = grid_obj.lon_values()
        la, lo = np.meshgrid(la_1d, lo_1d, indexing="ij")
    else:
        raise TypeError(
            f"expected 2D CurvilinearGrid, ProjectedGrid, or RegularLatLonGrid, got {type(grid_obj).__name__}"
        )
    la = np.ascontiguousarray(la, dtype=np.float64)
    lo = np.ascontiguousarray(lo, dtype=np.float64)
    if expected_shape is not None and (
        la.shape != expected_shape or lo.shape != expected_shape
    ):
        raise ValueError(
            f"grid shape {la.shape} does not match expected shape {expected_shape}"
        )
    return la, lo


def _canonicalize_staggered_dims(
    raw_dims: tuple[str, str],
    canonical_t_dims: tuple[str, str] | None,
) -> tuple[str, str]:
    if canonical_t_dims is not None and set(raw_dims) == set(canonical_t_dims):
        return canonical_t_dims
    if raw_dims in _STANDARD_CGRID_HDIM_PAIR_SET:
        return raw_dims
    rev_dims = (raw_dims[1], raw_dims[0])
    if rev_dims in _STANDARD_CGRID_HDIM_PAIR_SET:
        return rev_dims
    if canonical_t_dims is not None and (
        raw_dims[1] == canonical_t_dims[0] or raw_dims[0] == canonical_t_dims[1]
    ):
        return rev_dims
    return raw_dims


def _resolve_staggered_point_dims(
    candidates: tuple[Any, ...],
    canonical_t_dims: tuple[str, str] | None,
) -> tuple[str, str] | None:
    for val in candidates:
        if is_dataarray(val) and val.ndim == 2:
            raw_dims = (str(val.dims[0]), str(val.dims[1]))
            return _canonicalize_staggered_dims(raw_dims, canonical_t_dims)
    return canonical_t_dims


def _are_compatible_staggered_hdims(
    hdims_u: tuple[str, str],
    hdims_v: tuple[str, str],
    *,
    u_grid_hdims: tuple[str, str] | None = None,
    v_grid_hdims: tuple[str, str] | None = None,
    t_grid_hdims: tuple[str, str] | None = None,
) -> bool:
    if set(hdims_u) == set(hdims_v):
        return True
    if (
        u_grid_hdims is not None
        and v_grid_hdims is not None
        and set(hdims_u) == set(u_grid_hdims)
        and set(hdims_v) == set(v_grid_hdims)
    ):
        return True
    if any(hdims_u in fam and hdims_v in fam for fam in _STAGGERED_CGRID_FAMILIES):
        return True
    if (
        t_grid_hdims is not None
        and hdims_u[0] == t_grid_hdims[0]
        and hdims_v[1] == t_grid_hdims[1]
    ):
        return True
    return False


def _align_2d_da(val: Any, name: str, expected_dims: tuple[str, str] | None) -> Any:
    if expected_dims is None or not is_dataarray(val):
        return val
    if val.ndim != 2:
        raise ValueError(
            f"{name} must be a 2D DataArray with dims {expected_dims}, got ndim={val.ndim} (dims={val.dims})"
        )
    val_dims = (str(val.dims[0]), str(val.dims[1]))
    if val_dims == expected_dims:
        return val
    if set(val_dims) == set(expected_dims):
        return val.transpose(*expected_dims)
    raise ValueError(
        f"{name} dims {val_dims} are incompatible with canonical grid dims {expected_dims}"
    )


def _coerce_2d_f64(
    val: Any,
    name: str,
    expected_shape: tuple[int, int],
    *,
    expected_dims: tuple[str, str] | None = None,
) -> np.ndarray:
    aligned = _align_2d_da(val, name, expected_dims)
    arr = np.ascontiguousarray(
        np.asarray(
            aligned.values if is_dataarray(aligned) else aligned, dtype=np.float64
        )
    )
    if arr.shape != expected_shape:
        raise ValueError(f"{name} must have shape {expected_shape}, got {arr.shape}")
    return arr


def _coerce_2d_bool(
    val: Any,
    name: str,
    expected_shape: tuple[int, int],
    *,
    expected_dims: tuple[str, str] | None = None,
) -> np.ndarray:
    aligned = _align_2d_da(val, name, expected_dims)
    raw = aligned.values if is_dataarray(aligned) else aligned
    arr = coerce_bool_mask(raw, name=name)
    if arr.shape != expected_shape:
        raise ValueError(f"{name} must have shape {expected_shape}, got {arr.shape}")
    return arr


def _ro_f64(arr: np.ndarray) -> np.ndarray:
    out = np.ascontiguousarray(arr, dtype=np.float64)
    out.setflags(write=False)
    return out


def _ro_bool(arr: np.ndarray) -> np.ndarray:
    out = coerce_bool_mask(arr, name="mask")
    out.setflags(write=False)
    return out


@dataclass(frozen=True, eq=False, repr=False)
class ArakawaCGrid:
    """2D Arakawa-C staggered spherical ocean grid (``T`` / ``U`` / ``V`` / ``F`` points).

    Follows standard NEMO / ``ORCA`` / ``MITgcm`` / ``MOM6`` staggered indexing:
    - ``T(j, i)``: tracer / cell center ``(j, i)``.
    - ``U(j, i)``: east cell face ``(j, i + 1/2)`` between ``T(j, i)`` and ``T(j, i+1)``.
    - ``V(j, i)``: north cell face ``(j + 1/2, i)`` between ``T(j, i)`` and ``T(j+1, i)``.
    - ``F(j, i)``: northeast vorticity corner ``(j + 1/2, i + 1/2)``.

    Omitted ``U``/``V``/``F`` coordinates are inferred on the 3D unit sphere, omitted
    scale factors ``e1*/e2*`` [m] are inferred via exact spherical great-circle arc
    distances, and omitted ``umask``/``vmask``/``fmask`` are derived from ``tmask``.
    """

    t_lat: np.ndarray
    t_lon: np.ndarray
    u_lat: np.ndarray | None = None
    u_lon: np.ndarray | None = None
    v_lat: np.ndarray | None = None
    v_lon: np.ndarray | None = None
    f_lat: np.ndarray | None = None
    f_lon: np.ndarray | None = None
    e1t: np.ndarray | None = None
    e2t: np.ndarray | None = None
    e1u: np.ndarray | None = None
    e2u: np.ndarray | None = None
    e1v: np.ndarray | None = None
    e2v: np.ndarray | None = None
    e1f: np.ndarray | None = None
    e2f: np.ndarray | None = None
    tmask: np.ndarray | None = None
    umask: np.ndarray | None = None
    vmask: np.ndarray | None = None
    fmask: np.ndarray | None = None
    periodic_x: bool = False
    north_fold: str = "none"
    radius: float = EARTH_RADIUS_ECMWF
    name: str = "arakawa_c"
    _t_lat_rad: np.ndarray = field(init=False, repr=False)
    _t_lon_rad: np.ndarray = field(init=False, repr=False)
    _u_lat_rad: np.ndarray = field(init=False, repr=False)
    _u_lon_rad: np.ndarray = field(init=False, repr=False)
    _v_lat_rad: np.ndarray = field(init=False, repr=False)
    _v_lon_rad: np.ndarray = field(init=False, repr=False)
    _f_lat_rad: np.ndarray = field(init=False, repr=False)
    _f_lon_rad: np.ndarray = field(init=False, repr=False)
    _hdims: tuple[str, str] | None = field(init=False, default=None, repr=False)
    _u_hdims: tuple[str, str] | None = field(init=False, default=None, repr=False)
    _v_hdims: tuple[str, str] | None = field(init=False, default=None, repr=False)
    _f_hdims: tuple[str, str] | None = field(init=False, default=None, repr=False)

    def __init__(
        self,
        t_lat=None,
        t_lon=None,
        *,
        t_grid=None,
        u_grid=None,
        v_grid=None,
        f_grid=None,
        u_lat=None,
        u_lon=None,
        v_lat=None,
        v_lon=None,
        f_lat=None,
        f_lon=None,
        e1t=None,
        e2t=None,
        e1u=None,
        e2u=None,
        e1v=None,
        e2v=None,
        e1f=None,
        e2f=None,
        tmask=None,
        umask=None,
        vmask=None,
        fmask=None,
        periodic_x: bool = False,
        north_fold: str = "none",
        radius: float = EARTH_RADIUS_ECMWF,
        name: str = "arakawa_c",
    ) -> None:
        """Validate coordinates, infer missing staggered geometry/metrics/masks in Rust, and freeze buffers.

        Accepts ``t_lat``/``t_lon`` or a 2D ``t_grid`` descriptor. Enabling a tripolar
        ``north_fold`` (``"T"`` or ``"F"`` pivot) requires ``periodic_x=True``. All
        stored arrays are converted to contiguous read-only ``float64``/``bool`` buffers;
        public accessors return writable copies.
        """
        if t_grid is not None:
            if t_lat is not None or t_lon is not None:
                raise ValueError("pass either t_lat/t_lon or t_grid, not both")
            src_t_grid: Any = t_grid
        elif (
            isinstance(t_lat, (CurvilinearGrid, ProjectedGrid, RegularLatLonGrid))
            and t_lon is None
        ):
            src_t_grid = t_lat
        else:
            src_t_grid = None

        canonical_dims: tuple[str, str] | None = None
        if src_t_grid is not None:
            t_la_arr, t_lo_arr = _extract_grid_latlon_deg(src_t_grid)
            if isinstance(src_t_grid, CurvilinearGrid):
                periodic_x = periodic_x or bool(src_t_grid.periodic_x)
                if north_fold == "none" and src_t_grid.tripolar_north:
                    north_fold = "F"
        else:
            if t_lat is None or t_lon is None:
                raise ValueError("t_lat and t_lon (or t_grid) are required")
            if is_dataarray(t_lat) and t_lat.ndim == 2:
                canonical_dims = (str(t_lat.dims[0]), str(t_lat.dims[1]))
            t_lon_aligned = _align_2d_da(t_lon, "t_lon", canonical_dims)
            t_la_raw = t_lat.values if is_dataarray(t_lat) else t_lat
            t_lo_raw = (
                t_lon_aligned.values if is_dataarray(t_lon_aligned) else t_lon_aligned
            )
            t_la_arr = np.ascontiguousarray(np.asarray(t_la_raw, dtype=np.float64))
            t_lo_arr = np.ascontiguousarray(np.asarray(t_lo_raw, dtype=np.float64))

        if t_la_arr.ndim != 2 or t_lo_arr.ndim != 2 or t_la_arr.shape != t_lo_arr.shape:
            raise ValueError(
                f"ArakawaCGrid requires matching 2D t_lat and t_lon arrays, got {t_la_arr.shape} and {t_lo_arr.shape}"
            )
        ny, nx = int(t_la_arr.shape[0]), int(t_la_arr.shape[1])
        if ny < 2 or nx < 2:
            raise ValueError(
                f"ArakawaCGrid requires ny >= 2 and nx >= 2, got {(ny, nx)}"
            )
        shape = (ny, nx)

        norm_fold = _normalize_north_fold(north_fold)
        eff_periodic_x = bool(periodic_x)
        if norm_fold != "none" and not eff_periodic_x:
            raise ValueError(
                "tripolar north_fold ('T' or 'F') requires periodic_x=True"
            )
        eff_radius = float(radius)
        if not np.isfinite(eff_radius) or eff_radius <= 0.0:
            raise ValueError(f"radius must be finite and positive, got {radius}")

        if u_grid is not None:
            u_lat, u_lon = _extract_grid_latlon_deg(u_grid, shape)
        if v_grid is not None:
            v_lat, v_lon = _extract_grid_latlon_deg(v_grid, shape)
        if f_grid is not None:
            f_lat, f_lon = _extract_grid_latlon_deg(f_grid, shape)

        if (u_lat is None) != (u_lon is None):
            raise ValueError("u_lat and u_lon must both be provided or both None")
        if (v_lat is None) != (v_lon is None):
            raise ValueError("v_lat and v_lon must both be provided or both None")
        if (f_lat is None) != (f_lon is None):
            raise ValueError("f_lat and f_lon must both be provided or both None")

        t_lat_rad = np.ascontiguousarray(np.deg2rad(t_la_arr), dtype=np.float64)
        t_lon_rad = np.ascontiguousarray(np.deg2rad(t_lo_arr), dtype=np.float64)

        u_dims = _resolve_staggered_point_dims(
            (u_lat, u_lon, e1u, e2u, umask), canonical_dims
        )
        v_dims = _resolve_staggered_point_dims(
            (v_lat, v_lon, e1v, e2v, vmask), canonical_dims
        )
        f_dims = _resolve_staggered_point_dims(
            (f_lat, f_lon, e1f, e2f, fmask), canonical_dims
        )

        staggered_deg: dict[str, np.ndarray | None] = {}
        staggered_rad_in: dict[str, np.ndarray | None] = {}
        for k, raw, pt_dims in (
            ("u_lat", u_lat, u_dims),
            ("u_lon", u_lon, u_dims),
            ("v_lat", v_lat, v_dims),
            ("v_lon", v_lon, v_dims),
            ("f_lat", f_lat, f_dims),
            ("f_lon", f_lon, f_dims),
        ):
            if raw is not None:
                deg_arr = _coerce_2d_f64(raw, k, shape, expected_dims=pt_dims)
                staggered_deg[k] = deg_arr
                staggered_rad_in[f"{k}_rad"] = np.deg2rad(deg_arr)
            else:
                staggered_deg[k] = None
                staggered_rad_in[f"{k}_rad"] = None

        inferred = _get_native().cgrid_infer_geometry(
            t_lat_rad,
            t_lon_rad,
            **staggered_rad_in,
            e1t=_coerce_2d_f64(e1t, "e1t", shape, expected_dims=canonical_dims)
            if e1t is not None
            else None,
            e2t=_coerce_2d_f64(e2t, "e2t", shape, expected_dims=canonical_dims)
            if e2t is not None
            else None,
            e1u=_coerce_2d_f64(e1u, "e1u", shape, expected_dims=u_dims)
            if e1u is not None
            else None,
            e2u=_coerce_2d_f64(e2u, "e2u", shape, expected_dims=u_dims)
            if e2u is not None
            else None,
            e1v=_coerce_2d_f64(e1v, "e1v", shape, expected_dims=v_dims)
            if e1v is not None
            else None,
            e2v=_coerce_2d_f64(e2v, "e2v", shape, expected_dims=v_dims)
            if e2v is not None
            else None,
            e1f=_coerce_2d_f64(e1f, "e1f", shape, expected_dims=f_dims)
            if e1f is not None
            else None,
            e2f=_coerce_2d_f64(e2f, "e2f", shape, expected_dims=f_dims)
            if e2f is not None
            else None,
            tmask=_coerce_2d_bool(tmask, "tmask", shape, expected_dims=canonical_dims)
            if tmask is not None
            else None,
            umask=_coerce_2d_bool(umask, "umask", shape, expected_dims=u_dims)
            if umask is not None
            else None,
            vmask=_coerce_2d_bool(vmask, "vmask", shape, expected_dims=v_dims)
            if vmask is not None
            else None,
            fmask=_coerce_2d_bool(fmask, "fmask", shape, expected_dims=f_dims)
            if fmask is not None
            else None,
            periodic_x=eff_periodic_x,
            north_fold=norm_fold,
            radius=eff_radius,
        )

        object.__setattr__(self, "t_lat", _ro_f64(t_la_arr))
        object.__setattr__(self, "t_lon", _ro_f64(t_lo_arr))
        object.__setattr__(self, "_t_lat_rad", _ro_f64(t_lat_rad))
        object.__setattr__(self, "_t_lon_rad", _ro_f64(t_lon_rad))
        for k, deg_in in staggered_deg.items():
            rad_arr = inferred[f"{k}_rad"]
            deg_val = deg_in if deg_in is not None else np.rad2deg(rad_arr)
            object.__setattr__(self, k, _ro_f64(deg_val))
            object.__setattr__(self, f"_{k}_rad", _ro_f64(rad_arr))

        for k in ("e1t", "e2t", "e1u", "e2u", "e1v", "e2v", "e1f", "e2f"):
            object.__setattr__(self, k, _ro_f64(inferred[k]))
        for k in ("tmask", "umask", "vmask", "fmask"):
            object.__setattr__(self, k, _ro_bool(inferred[k]))

        object.__setattr__(self, "periodic_x", eff_periodic_x)
        object.__setattr__(self, "north_fold", norm_fold)
        object.__setattr__(self, "radius", eff_radius)
        object.__setattr__(self, "name", str(name))
        object.__setattr__(self, "_hdims", canonical_dims)
        object.__setattr__(self, "_u_hdims", u_dims)
        object.__setattr__(self, "_v_hdims", v_dims)
        object.__setattr__(self, "_f_hdims", f_dims)

    @classmethod
    def from_xarray(
        cls,
        ds: xr.Dataset,
        *,
        periodic_x: bool = False,
        north_fold: str = "none",
        radius: float = EARTH_RADIUS_ECMWF,
        name: str = "arakawa_c",
    ) -> ArakawaCGrid:
        """Construct an :class:`ArakawaCGrid` from a NEMO/ORCA-style ``xarray.Dataset``.

        Auto-detects common coordinate and metric variable conventions (``t_lat``/``gphit``/
        ``nav_lat``, ``u_lat``/``gphiu``, ``v_lat``/``gphiv``, ``f_lat``/``gphif``,
        ``e1*``/``e2*``, and ``tmask``/``umask``/``vmask``/``fmask``); omitted staggered
        arrays are inferred automatically on the 3D sphere.
        """

        def _pick(*candidates: str):
            for c in candidates:
                if c in ds.coords:
                    return ds.coords[c]
                if c in ds.data_vars:
                    return ds.data_vars[c]
            return None

        t_lat = _pick(
            "t_lat",
            "gphit",
            "nav_lat_t",
            "nav_lat",
            "geolat",
            "lat_rho",
            "latitude",
            "lat",
        )
        t_lon = _pick(
            "t_lon",
            "glamt",
            "nav_lon_t",
            "nav_lon",
            "geolon",
            "lon_rho",
            "longitude",
            "lon",
        )
        if t_lat is None or t_lon is None:
            raise ValueError(
                "could not locate 2D T-point latitude/longitude in Dataset"
            )
        return cls(
            t_lat=t_lat,
            t_lon=t_lon,
            u_lat=_pick(
                "u_lat", "gphiu", "nav_lat_u", "latitude_u", "geolat_u", "lat_u"
            ),
            u_lon=_pick(
                "u_lon", "glamu", "nav_lon_u", "longitude_u", "geolon_u", "lon_u"
            ),
            v_lat=_pick(
                "v_lat", "gphiv", "nav_lat_v", "latitude_v", "geolat_v", "lat_v"
            ),
            v_lon=_pick(
                "v_lon", "glamv", "nav_lon_v", "longitude_v", "geolon_v", "lon_v"
            ),
            f_lat=_pick("f_lat", "gphif", "nav_lat_f", "geolat_c", "lat_psi"),
            f_lon=_pick("f_lon", "glamf", "nav_lon_f", "geolon_c", "lon_psi"),
            e1t=_pick("e1t"),
            e2t=_pick("e2t"),
            e1u=_pick("e1u"),
            e2u=_pick("e2u"),
            e1v=_pick("e1v"),
            e2v=_pick("e2v"),
            e1f=_pick("e1f"),
            e2f=_pick("e2f"),
            tmask=_pick("tmask"),
            umask=_pick("umask"),
            vmask=_pick("vmask"),
            fmask=_pick("fmask"),
            periodic_x=periodic_x,
            north_fold=north_fold,
            radius=radius,
            name=name,
        )

    def __repr__(self) -> str:
        return (
            f"ArakawaCGrid(shape={self.shape}, periodic_x={self.periodic_x}, "
            f"north_fold={self.north_fold!r}, name={self.name!r})"
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ArakawaCGrid):
            return NotImplemented
        return (
            self.name == other.name
            and self.periodic_x == other.periodic_x
            and self.north_fold == other.north_fold
            and self.radius == other.radius
            and np.array_equal(self.t_lat, other.t_lat)
            and np.array_equal(self.t_lon, other.t_lon)
            and _optional_array_equal(self.u_lat, other.u_lat)
            and _optional_array_equal(self.u_lon, other.u_lon)
            and _optional_array_equal(self.v_lat, other.v_lat)
            and _optional_array_equal(self.v_lon, other.v_lon)
            and _optional_array_equal(self.f_lat, other.f_lat)
            and _optional_array_equal(self.f_lon, other.f_lon)
            and _optional_array_equal(self.e1t, other.e1t)
            and _optional_array_equal(self.e2t, other.e2t)
            and _optional_array_equal(self.e1u, other.e1u)
            and _optional_array_equal(self.e2u, other.e2u)
            and _optional_array_equal(self.e1v, other.e1v)
            and _optional_array_equal(self.e2v, other.e2v)
            and _optional_array_equal(self.e1f, other.e1f)
            and _optional_array_equal(self.e2f, other.e2f)
            and _optional_array_equal(self.tmask, other.tmask)
            and _optional_array_equal(self.umask, other.umask)
            and _optional_array_equal(self.vmask, other.vmask)
            and _optional_array_equal(self.fmask, other.fmask)
        )

    @property
    def canonical_name(self) -> str:
        return self.name

    @property
    def kind(self) -> str:
        return "arakawa_c"

    @property
    def ny(self) -> int:
        return int(self.t_lat.shape[0])

    @property
    def nx(self) -> int:
        return int(self.t_lat.shape[1])

    @property
    def shape(self) -> tuple[int, int]:
        return (self.ny, self.nx)

    @property
    def size(self) -> int:
        return self.ny * self.nx

    @property
    def npoints(self) -> int:
        return self.size

    @property
    def cell_areas(self) -> np.ndarray:
        """Return ``T``-cell areas ``e1t * e2t`` in square meters [m^2]."""
        assert self.e1t is not None and self.e2t is not None
        return self.e1t * self.e2t

    def _staggered_subgrid(
        self,
        lat: np.ndarray | None,
        lon: np.ndarray | None,
        e1: np.ndarray | None,
        e2: np.ndarray | None,
        suffix: str,
    ) -> CurvilinearGrid:
        assert lat is not None and lon is not None and e1 is not None and e2 is not None
        return curvilinear_grid(
            lat,
            lon,
            periodic_x=self.periodic_x,
            tripolar_north=self.north_fold == "F",
            cell_areas=e1 * e2,
            name=f"{self.name}_{suffix}",
        )

    @property
    def t_grid(self) -> CurvilinearGrid:
        """Curvilinear descriptor for tracer (``T``) cell centers with ``e1t * e2t`` areas."""
        return self._staggered_subgrid(self.t_lat, self.t_lon, self.e1t, self.e2t, "T")

    @property
    def u_grid(self) -> CurvilinearGrid:
        """Curvilinear descriptor for zonal-velocity (``U``) staggered faces with ``e1u * e2u`` areas."""
        return self._staggered_subgrid(self.u_lat, self.u_lon, self.e1u, self.e2u, "U")

    @property
    def v_grid(self) -> CurvilinearGrid:
        """Curvilinear descriptor for meridional-velocity (``V``) staggered faces with ``e1v * e2v`` areas."""
        return self._staggered_subgrid(self.v_lat, self.v_lon, self.e1v, self.e2v, "V")

    @property
    def f_grid(self) -> CurvilinearGrid:
        """Curvilinear descriptor for vorticity/corner (``F``) staggered points with ``e1f * e2f`` areas."""
        return self._staggered_subgrid(self.f_lat, self.f_lon, self.e1f, self.e2f, "F")

    def lat_values(self) -> np.ndarray:
        """Return a writable 2D copy of ``T``-point latitudes in degrees, shape ``(ny, nx)``."""
        return self.t_lat.copy()

    def lon_values(self) -> np.ndarray:
        """Return a writable 2D copy of ``T``-point longitudes in degrees, shape ``(ny, nx)``."""
        return self.t_lon.copy()

    def latlon_rad(self) -> tuple[np.ndarray, np.ndarray]:
        """Return writable 2D ``T``-point ``(lat_rad, lon_rad)`` copies in radians, shape ``(ny, nx)``."""
        return self._t_lat_rad.copy(), self._t_lon_rad.copy()


def _ensure_cgrid(grid: Any) -> ArakawaCGrid:
    if isinstance(grid, ArakawaCGrid):
        return grid
    if isinstance(grid, (CurvilinearGrid, ProjectedGrid, RegularLatLonGrid)):
        return ArakawaCGrid(grid)
    raise TypeError(f"expected ArakawaCGrid, got {type(grid).__name__}")


def _resolve_dataset_pair(
    ds: xr.Dataset,
    u_name: str | None,
    v_name: str | None,
) -> tuple[str, str]:
    if (u_name is None) != (v_name is None):
        raise ValueError("both u_name and v_name must be provided together")
    if u_name is not None and v_name is not None:
        uk, vk = str(u_name), str(v_name)
        missing = [k for k in (uk, vk) if k not in ds.data_vars]
        if missing:
            raise KeyError(f"vector variable(s) not found in Dataset: {missing}")
        return uk, vk
    matches = [
        (un, vn)
        for un, vn in _CANONICAL_CGRID_PAIRS
        if un in ds.data_vars and vn in ds.data_vars
    ]
    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        raise ValueError(
            f"multiple vector pairs found in Dataset {matches}; specify u_name= and v_name="
        )
    raise ValueError(
        "could not infer ocean vector pair from Dataset; specify u_name= and v_name="
    )


def _extract_cgrid_da_dims(
    da: xr.DataArray,
    shape: tuple[int, int],
    *,
    grid_hdims: tuple[str, str] | None = None,
) -> tuple[tuple[str, str], list[str]]:
    if da.ndim < 2:
        raise ValueError(
            f"DataArray shape {da.shape} (dims={da.dims}) does not contain 2D shape {shape}"
        )
    dim_names = tuple(str(d) for d in da.dims)
    if (
        grid_hdims is not None
        and grid_hdims[0] in dim_names
        and grid_hdims[1] in dim_names
    ):
        gy, gx = grid_hdims
        found_shape = (int(da.sizes[gy]), int(da.sizes[gx]))
        if found_shape != shape:
            raise ValueError(
                f"DataArray dims {da.dims} have canonical grid dims {grid_hdims} with shape "
                f"{found_shape}, expected {shape}"
            )
        leading = [d for d in dim_names if d not in grid_hdims]
        return (gy, gx), leading
    for y_dim, x_dim in _STANDARD_CGRID_HDIM_PAIRS:
        if y_dim in dim_names and x_dim in dim_names:
            found_shape = (int(da.sizes[y_dim]), int(da.sizes[x_dim]))
            if found_shape == shape:
                hdims = (y_dim, x_dim)
                leading = [d for d in dim_names if d not in hdims]
                return hdims, leading
            raise ValueError(
                f"DataArray dims {da.dims} have canonical horizontal dims {(y_dim, x_dim)} "
                f"with shape {found_shape}, expected {shape}"
            )
    if da.shape[-2:] == shape:
        hdims = (dim_names[-2], dim_names[-1])
        leading = list(dim_names[:-2])
        return hdims, leading
    for i in range(da.ndim - 1):
        for j in range(i + 1, da.ndim):
            if (da.shape[i], da.shape[j]) == shape:
                hdims = (dim_names[i], dim_names[j])
                leading = [d for d in dim_names if d not in hdims]
                return hdims, leading
    raise ValueError(
        f"DataArray shape {da.shape} (dims={da.dims}) does not contain 2D shape {shape}"
    )


def _prepare_uv_data(
    u: Any,
    v: Any,
    shape: tuple[int, int],
    axis: int | tuple[int, ...],
) -> tuple[Any, Any, tuple[int, ...], tuple[int, ...] | None, np.dtype, bool]:
    has_dask = is_dask_array(u) or is_dask_array(v)
    if not has_dask:
        u_m, v_m, leading_shape, moved_back, work_dtype = _prepare_uv(u, v, shape, axis)
        return u_m, v_m, leading_shape, moved_back, work_dtype, False

    import dask.array as dask_da

    u_d = u if is_dask_array(u) else dask_da.from_array(np.asarray(u))
    v_d = v if is_dask_array(v) else dask_da.from_array(np.asarray(v))
    if u_d.shape != v_d.shape:
        raise ValueError(f"u shape {u_d.shape} does not match v shape {v_d.shape}")
    h_axes = _resolve_horizontal_axes(u_d, shape, axis)
    if h_axes != (u_d.ndim - 2, u_d.ndim - 1):
        u_m = dask_da.moveaxis(u_d, h_axes, (-2, -1))
        v_m = dask_da.moveaxis(v_d, h_axes, (-2, -1))
        moved_back = h_axes
    else:
        u_m, v_m, moved_back = u_d, v_d, None
    leading_shape = tuple(int(s) for s in u_m.shape[:-2])
    work_dtype = (
        np.dtype(np.float32)
        if (np.dtype(u_d.dtype) == np.float32 and np.dtype(v_d.dtype) == np.float32)
        else np.dtype(np.float64)
    )
    if u_m.dtype != work_dtype:
        u_m = u_m.astype(work_dtype)
    if v_m.dtype != work_dtype:
        v_m = v_m.astype(work_dtype)
    return u_m, v_m, leading_shape, moved_back, work_dtype, True


def _prepare_uv(
    u: Any,
    v: Any,
    shape: tuple[int, int],
    axis: int | tuple[int, ...],
) -> tuple[np.ndarray, np.ndarray, tuple[int, ...], tuple[int, ...] | None, np.dtype]:
    u_arr = np.asarray(u)
    v_arr = np.asarray(v)
    if u_arr.shape != v_arr.shape:
        raise ValueError(f"u shape {u_arr.shape} does not match v shape {v_arr.shape}")
    u_m, leading_shape, moved_back = _move_horizontal_to_end(u_arr, shape, axis)
    v_m, _, _ = _move_horizontal_to_end(v_arr, shape, axis)
    work_dtype = (
        np.dtype(np.float32)
        if (u_arr.dtype == np.float32 and v_arr.dtype == np.float32)
        else np.dtype(np.float64)
    )
    return u_m, v_m, leading_shape, moved_back, work_dtype


def _transpose_e3_da(
    e3: xr.DataArray,
    da_leading_dims: list[str] | None,
    da_hdims: tuple[str, str] | None,
) -> tuple[xr.DataArray, bool]:
    if da_hdims is None:
        return e3, False
    e3_dims = tuple(str(d) for d in e3.dims)
    if da_leading_dims is not None and set(e3_dims) == set(da_leading_dims) | set(
        da_hdims
    ):
        target = (*da_leading_dims, *da_hdims)
        return (e3 if e3_dims == target else e3.transpose(*target)), True
    if set(e3_dims) == set(da_hdims):
        return (e3 if e3_dims == da_hdims else e3.transpose(*da_hdims)), True
    if set(da_hdims).issubset(set(e3_dims)) and da_leading_dims is not None:
        e3_lead = [d for d in e3_dims if d not in da_hdims]
        if len(e3_lead) == len(da_leading_dims):
            e3_extra = [d for d in e3_lead if d not in da_leading_dims]
            da_missing = [d for d in da_leading_dims if d not in e3_lead]
            if len(e3_extra) == 1 and len(da_missing) == 1:
                ordered_lead = [
                    e3_extra[0] if d == da_missing[0] else d for d in da_leading_dims
                ]
            else:
                ordered_lead = e3_lead
            target = (*ordered_lead, *da_hdims)
            return (e3 if e3_dims == target else e3.transpose(*target)), True
    return e3, False


def _prepare_e3_array(
    arr: Any,
    *,
    is_dask: bool,
    shape: tuple[int, int],
    leading_shape: tuple[int, ...],
    axis: int | tuple[int, ...],
    da_shape: tuple[int, ...] | None = None,
    da_haxis: tuple[int, int] | None = None,
    name: str = "e3",
) -> Any:
    if arr.ndim == 2 and leading_shape:
        if arr.shape == shape:
            return arr
        raise ValueError(
            f"{name} shape {arr.shape} must match {shape} or {leading_shape + shape}"
        )

    expected_ndim = len(leading_shape) + 2
    if arr.ndim == expected_ndim:
        if (
            da_shape is not None
            and arr.shape != da_shape
            and arr.shape == leading_shape + shape
        ):
            return arr
        eff_axis = (
            da_haxis
            if (da_haxis is not None and (da_shape is None or arr.shape == da_shape))
            else axis
        )
        norm_axis = _normalize_horizontal_axes(arr.ndim, 2, eff_axis)
        if norm_axis != (arr.ndim - 2, arr.ndim - 1):
            if is_dask:
                import dask.array as dask_da

                moved = dask_da.moveaxis(arr, norm_axis, (-2, -1))
            else:
                moved = np.moveaxis(arr, norm_axis, (-2, -1))
        else:
            moved = arr
        if moved.shape == leading_shape + shape:
            return moved

    raise ValueError(
        f"{name} shape {arr.shape} must match {shape} or {leading_shape + shape}"
    )


def _e3_work_dtype(arr: Any) -> np.dtype[Any]:
    dt = np.dtype(arr.dtype)
    return np.dtype(np.float32) if dt == np.float32 else np.dtype(np.float64)


def _prepare_e3_data(
    e3: Any,
    *,
    shape: tuple[int, int],
    leading_shape: tuple[int, ...],
    axis: int | tuple[int, ...],
    da_leading_dims: list[str] | None = None,
    da_hdims: tuple[str, str] | None = None,
    da_shape: tuple[int, ...] | None = None,
    da_haxis: tuple[int, int] | None = None,
    name: str = "e3",
) -> Any | None:
    if e3 is None:
        return None
    if is_dataarray(e3):
        transposed, aligned = _transpose_e3_da(e3, da_leading_dims, da_hdims)
        eff_axis: int | tuple[int, ...] = (-2, -1) if aligned else axis
        eff_da_shape = None if aligned else da_shape
        eff_da_haxis = None if aligned else da_haxis
        if is_dask_array(transposed.data):
            e3_dt = _e3_work_dtype(transposed.data)
            dask_data = (
                transposed.data
                if np.dtype(transposed.data.dtype) == e3_dt
                else transposed.data.astype(e3_dt)
            )
            return _prepare_e3_array(
                dask_data,
                is_dask=True,
                shape=shape,
                leading_shape=leading_shape,
                axis=eff_axis,
                da_shape=eff_da_shape,
                da_haxis=eff_da_haxis,
                name=name,
            )
        return _prepare_e3_array(
            np.asarray(transposed.values),
            is_dask=False,
            shape=shape,
            leading_shape=leading_shape,
            axis=eff_axis,
            da_shape=eff_da_shape,
            da_haxis=eff_da_haxis,
            name=name,
        )
    if is_dask_array(e3):
        e3_dt = _e3_work_dtype(e3)
        dask_data = e3 if np.dtype(e3.dtype) == e3_dt else e3.astype(e3_dt)
        return _prepare_e3_array(
            dask_data,
            is_dask=True,
            shape=shape,
            leading_shape=leading_shape,
            axis=axis,
            da_shape=da_shape,
            da_haxis=da_haxis,
            name=name,
        )
    return _prepare_e3(
        e3,
        shape=shape,
        leading_shape=leading_shape,
        axis=axis,
        da_leading_dims=da_leading_dims,
        da_hdims=da_hdims,
        da_shape=da_shape,
        da_haxis=da_haxis,
        name=name,
    )


def _align_cgrid_lazy_inputs(
    u_m: Any,
    v_m: Any,
    e3_items: dict[str, Any | None],
    leading_shape: tuple[int, ...],
) -> tuple[Any, Any, dict[str, tuple[str, Any]], list[tuple[str, Any, bool]]]:
    """Rechunk horizontal axes to -1 and separate Dask vs NumPy ``e3`` arguments."""
    ndim = u_m.ndim
    h_rechunk = {ndim - 2: -1, ndim - 1: -1}
    u_d = u_m.rechunk(h_rechunk)
    v_d = v_m.rechunk(u_d.chunks)
    lead_chunks = u_d.chunks[:-2]
    dask_e3: list[tuple[str, Any, bool]] = []
    np_e3: dict[str, tuple[str, Any]] = {}
    for key, val in e3_items.items():
        if val is None:
            continue
        if is_dask_array(val):
            if val.ndim == 2:
                val_exp = val[
                    (None,) * len(leading_shape) + (slice(None), slice(None))
                ].rechunk({len(leading_shape): -1, len(leading_shape) + 1: -1})
                dask_e3.append((key, val_exp, True))
            else:
                rechunk_spec = {i: lead_chunks[i] for i in range(len(leading_shape))}
                rechunk_spec[ndim - 2] = -1
                rechunk_spec[ndim - 1] = -1
                val_exp = val.rechunk(rechunk_spec)
                dask_e3.append((key, val_exp, False))
        else:
            arr_raw = np.asarray(val)
            arr_np = np.asarray(arr_raw, dtype=_e3_work_dtype(arr_raw))
            np_e3[key] = ("2d" if arr_np.ndim == 2 else "nd", arr_np)
    return u_d, v_d, np_e3, dask_e3


def _extract_e3_block(
    np_e3: dict[str, tuple[str, Any]],
    dask_e3_meta: list[tuple[str, bool]],
    extra_blks: tuple[np.ndarray, ...],
    loc: tuple[tuple[int, int], ...],
    lead_ndim: int,
) -> dict[str, np.ndarray]:
    resolved: dict[str, np.ndarray] = {}
    for key, (kind, arr_np) in np_e3.items():
        if kind == "2d":
            resolved[key] = arr_np
        else:
            sl = tuple(slice(loc[i][0], loc[i][1]) for i in range(lead_ndim)) + (
                slice(None),
                slice(None),
            )
            resolved[key] = np.ascontiguousarray(
                arr_np[sl], dtype=_e3_work_dtype(arr_np)
            )
    for (key, is_2d), blk in zip(dask_e3_meta, extra_blks, strict=False):
        arr_raw = np.asarray(blk)
        e3_dt = _e3_work_dtype(arr_raw)
        arr_b = np.asarray(arr_raw, dtype=e3_dt)
        if is_2d and lead_ndim > 0:
            arr_b = np.squeeze(arr_b, axis=tuple(range(lead_ndim)))
        resolved[key] = np.ascontiguousarray(arr_b, dtype=e3_dt)
    return resolved


def _lazy_map_cgrid_vector(
    u_d: Any,
    v_d: Any,
    dask_e3: list[tuple[str, Any, bool]],
    block_fn: Any,
    *,
    tgt_shape: tuple[int, ...],
    out_dtype: np.dtype,
    num_threads: int | None = None,
) -> tuple[Any, Any]:
    """Run a 2-output Arakawa-C kernel via ``dask.array.map_blocks`` preserving laziness."""
    lead_chunks = u_d.chunks[:-2]
    src_ndim = u_d.ndim
    if tgt_shape == tuple(u_d.shape[-2:]):
        stacked = map_blocks_with_context(
            block_fn,
            u_d,
            v_d,
            *(item[1] for item in dask_e3),
            context_num_threads=num_threads,
            new_axis=0,
            chunks=((2,), *u_d.chunks),
            dtype=out_dtype,
            meta=np.empty((), dtype=out_dtype),
        )
    else:
        tgt_chunks = tuple((int(s),) for s in tgt_shape)
        out_chunks = ((2,), *lead_chunks, *tgt_chunks)
        drop_axis = (src_ndim - 2, src_ndim - 1)
        new_axis = (
            0,
            *range(1 + len(lead_chunks), 1 + len(lead_chunks) + len(tgt_shape)),
        )
        stacked = map_blocks_with_context(
            block_fn,
            u_d,
            v_d,
            *(item[1] for item in dask_e3),
            context_num_threads=num_threads,
            drop_axis=drop_axis,
            new_axis=new_axis,
            chunks=out_chunks,
            dtype=out_dtype,
            meta=np.empty((), dtype=out_dtype),
        )
    return stacked[0], stacked[1]


def _move_lazy_h_from_end(
    arr: Any, tgt_shape: tuple[int, ...], moved_back: tuple[int, ...] | None, n_h: int
) -> Any:
    if moved_back is None:
        return arr
    mod: Any
    if is_dask_array(arr):
        import dask.array as dask_da

        mod = dask_da
    else:
        mod = np
    if len(tgt_shape) == n_h:
        return mod.moveaxis(arr, (-2, -1), moved_back)
    target_ndim = len(tgt_shape)
    leading_count = arr.ndim - target_ndim
    output_order = _restore_horizontal_order(
        leading_count, target_ndim, moved_back, n_h
    )
    return mod.transpose(arr, output_order)


def _prepare_e3(
    e3: Any,
    *,
    shape: tuple[int, int],
    leading_shape: tuple[int, ...],
    axis: int | tuple[int, ...],
    da_leading_dims: list[str] | None = None,
    da_hdims: tuple[str, str] | None = None,
    da_shape: tuple[int, ...] | None = None,
    da_haxis: tuple[int, int] | None = None,
    name: str = "e3",
) -> np.ndarray | None:
    if e3 is None:
        return None
    if is_dataarray(e3):
        transposed, aligned = _transpose_e3_da(e3, da_leading_dims, da_hdims)
        arr = np.asarray(transposed.values)
        eff_axis: int | tuple[int, ...] = (-2, -1) if aligned else axis
        eff_da_shape = None if aligned else da_shape
        eff_da_haxis = None if aligned else da_haxis
    else:
        arr = np.asarray(e3)
        eff_axis = axis
        eff_da_shape = da_shape
        eff_da_haxis = da_haxis
    return _prepare_e3_array(
        arr,
        is_dask=False,
        shape=shape,
        leading_shape=leading_shape,
        axis=eff_axis,
        da_shape=eff_da_shape,
        da_haxis=eff_da_haxis,
        name=name,
    )


def _flatten_leading_no_copy(
    arr: np.ndarray,
    n_outer: int,
    tail_shape: tuple[int, ...],
) -> tuple[np.ndarray, bool]:
    target = (n_outer, *tail_shape)
    if arr.flags.c_contiguous:
        return arr.reshape(target), True
    try:
        return np.reshape(arr, target, copy=False), True
    except ValueError:
        return arr, False
    except TypeError:
        view = arr.view()
        try:
            view.shape = target
            return view, True
        except AttributeError:
            return arr, False


def _slice_cgrid_slab(
    arr: np.ndarray,
    flat_view: np.ndarray,
    is_flat: bool,
    leading_shape: tuple[int, ...],
    start: int,
    stop: int,
    dtype: np.dtype[Any],
) -> np.ndarray:
    if is_flat:
        return np.ascontiguousarray(flat_view[start:stop], dtype=dtype)
    planes = [arr[np.unravel_index(idx, leading_shape)] for idx in range(start, stop)]
    return np.ascontiguousarray(np.stack(planes, axis=0), dtype=dtype)


def _run_cgrid_slabbed(
    *,
    op_name: str,
    u_m: np.ndarray,
    v_m: np.ndarray,
    leading_shape: tuple[int, ...],
    work_dtype: np.dtype[Any],
    src_shape: tuple[int, int],
    tgt_shape: tuple[int, ...],
    n_outputs: int,
    e3_items: Mapping[str, np.ndarray | None],
    fixed_table_bytes: int,
    chunk_size: int | Literal["auto"] | None,
    num_threads: int | None,
    kernel_fn: Callable[[np.ndarray, np.ndarray, dict[str, np.ndarray | None]], Any],
) -> Any:
    """Execute an Arakawa-C NumPy kernel monolithically or via bounded leading-axis slabs."""
    n_outer = math.prod(leading_shape) if leading_shape else 1
    n_nd_e3 = sum(1 for arr in e3_items.values() if arr is not None and arr.ndim > 2)
    cols_per_unit = max(1, max(math.prod(src_shape), math.prod(tgt_shape)))
    n_fields = 2 + max(1, n_outputs) + n_nd_e3

    if not leading_shape or n_outer == 0:
        resolve_slab_chunk_size(
            1,
            cols_per_unit,
            work_dtype.itemsize,
            n_active_fields=n_fields,
            chunk_size=chunk_size,
        )
        eff_k = max(1, n_outer)
    else:
        op_profile = OperatorCostProfile(
            name=op_name,
            fixed_table_bytes=max(0, int(fixed_table_bytes)),
            scratch_bytes_per_unit=max(
                1, cols_per_unit * work_dtype.itemsize * max(1, n_outputs)
            ),
            output_state_bytes=0,
            optimal_min_batch=1,
            optimal_max_batch=max(1, n_outer),
            batch_axis_kind="level",
        )
        eff_k = resolve_slab_chunk_size(
            n_outer,
            cols_per_unit,
            work_dtype.itemsize,
            n_active_fields=n_fields,
            chunk_size=chunk_size,
            operator=op_profile,
        )

    if not leading_shape or n_outer == 0 or eff_k >= n_outer:
        u_c = np.ascontiguousarray(u_m, dtype=work_dtype)
        v_c = np.ascontiguousarray(v_m, dtype=work_dtype)
        e3_c = {
            k: (
                None
                if arr is None
                else np.ascontiguousarray(arr, dtype=_e3_work_dtype(arr))
            )
            for k, arr in e3_items.items()
        }
        with scoped_threads(num_threads):
            res = kernel_fn(u_c, v_c, e3_c)
        return (
            (np.asarray(res[0]), np.asarray(res[1]))
            if n_outputs == 2
            else np.asarray(res)
        )

    u_flat, u_ok = _flatten_leading_no_copy(u_m, n_outer, src_shape)
    v_flat, v_ok = _flatten_leading_no_copy(v_m, n_outer, src_shape)
    e3_2d: dict[str, np.ndarray | None] = {}
    e3_nd: dict[str, tuple[np.ndarray, np.ndarray, bool, np.dtype[Any]]] = {}
    for k, arr in e3_items.items():
        if arr is None:
            e3_2d[k] = None
        elif arr.ndim == 2:
            e3_2d[k] = np.ascontiguousarray(arr, dtype=_e3_work_dtype(arr))
        else:
            ef, e_ok = _flatten_leading_no_copy(arr, n_outer, src_shape)
            e3_nd[k] = (arr, ef, e_ok, _e3_work_dtype(arr))

    out0 = np.empty((n_outer, *tgt_shape), dtype=work_dtype)
    out1 = np.empty((n_outer, *tgt_shape), dtype=work_dtype) if n_outputs == 2 else None

    with scoped_threads(num_threads):
        for start in range(0, n_outer, eff_k):
            stop = min(n_outer, start + eff_k)
            u_sl = _slice_cgrid_slab(
                u_m, u_flat, u_ok, leading_shape, start, stop, work_dtype
            )
            v_sl = _slice_cgrid_slab(
                v_m, v_flat, v_ok, leading_shape, start, stop, work_dtype
            )
            e3_sl: dict[str, np.ndarray | None] = dict(e3_2d)
            for k, (earr, ef, e_ok, e3_dt) in e3_nd.items():
                e3_sl[k] = _slice_cgrid_slab(
                    earr, ef, e_ok, leading_shape, start, stop, e3_dt
                )
            res = kernel_fn(u_sl, v_sl, e3_sl)
            if out1 is not None:
                out0[start:stop] = np.asarray(res[0])
                out1[start:stop] = np.asarray(res[1])
            else:
                out0[start:stop] = np.asarray(res)

    out_shape = (*leading_shape, *tgt_shape)
    if out1 is not None:
        return out0.reshape(out_shape), out1.reshape(out_shape)
    return out0.reshape(out_shape)


def _dispatch_cgrid_op(
    *,
    op_name: str,
    u: Any,
    v: Any,
    src_shape: tuple[int, int],
    tgt_shape: tuple[int, ...],
    n_outputs: int,
    e3_raw: dict[str, Any | None],
    axis: int | tuple[int, ...],
    fixed_table_bytes: int,
    chunk_size: int | Literal["auto"] | None,
    num_threads: int | None,
    kernel_fn: Callable[[np.ndarray, np.ndarray, dict[str, np.ndarray | None]], Any],
) -> Any:
    """Shared NumPy-slabbed and Dask-lazy dispatcher for all Arakawa-C operators."""
    u_m, v_m, leading_shape, moved_back, work_dtype, is_dask = _prepare_uv_data(
        u, v, src_shape, axis
    )
    e3_prepped = {
        k: _prepare_e3_data(
            val, shape=src_shape, leading_shape=leading_shape, axis=axis, name=k
        )
        for k, val in e3_raw.items()
    }
    if is_dask or any(is_dask_array(val) for val in e3_prepped.values()):
        import dask.array as dask_da

        u_d_in = u_m if is_dask_array(u_m) else dask_da.from_array(u_m)
        v_d_in = v_m if is_dask_array(v_m) else dask_da.from_array(v_m)
        u_d, v_d, np_e3, dask_e3 = _align_cgrid_lazy_inputs(
            u_d_in, v_d_in, e3_prepped, leading_shape
        )
        dask_e3_meta = [(k, is_2d) for k, _, is_2d in dask_e3]
        lead_ndim = len(leading_shape)

        def _block(
            ub: np.ndarray, vb: np.ndarray, *extra: np.ndarray, block_info: Any = None
        ) -> np.ndarray:
            loc = block_info[0]["array-location"]
            e3_res = _extract_e3_block(np_e3, dask_e3_meta, extra, loc, lead_ndim)
            blk_lead = tuple(int(s) for s in ub.shape[:-2])
            res = _run_cgrid_slabbed(
                op_name=op_name,
                u_m=np.asarray(ub),
                v_m=np.asarray(vb),
                leading_shape=blk_lead,
                work_dtype=work_dtype,
                src_shape=src_shape,
                tgt_shape=tgt_shape,
                n_outputs=n_outputs,
                e3_items=e3_res,
                fixed_table_bytes=fixed_table_bytes,
                chunk_size=chunk_size,
                num_threads=num_threads,
                kernel_fn=kernel_fn,
            )
            if n_outputs == 2:
                return np.stack([res[0], res[1]], axis=0)
            return res

        if n_outputs == 2:
            o0_d, o1_d = _lazy_map_cgrid_vector(
                u_d,
                v_d,
                dask_e3,
                _block,
                tgt_shape=tgt_shape,
                out_dtype=work_dtype,
                num_threads=num_threads,
            )
            return (
                _move_lazy_h_from_end(o0_d, tgt_shape, moved_back, 2),
                _move_lazy_h_from_end(o1_d, tgt_shape, moved_back, 2),
            )
        out_d = map_blocks_with_context(
            _block,
            u_d,
            v_d,
            *(item[1] for item in dask_e3),
            context_num_threads=num_threads,
            chunks=u_d.chunks,
            dtype=work_dtype,
            meta=np.empty((), dtype=work_dtype),
        )
        return _move_lazy_h_from_end(out_d, tgt_shape, moved_back, 2)

    res = _run_cgrid_slabbed(
        op_name=op_name,
        u_m=u_m,
        v_m=v_m,
        leading_shape=leading_shape,
        work_dtype=work_dtype,
        src_shape=src_shape,
        tgt_shape=tgt_shape,
        n_outputs=n_outputs,
        e3_items=e3_prepped,
        fixed_table_bytes=fixed_table_bytes,
        chunk_size=chunk_size,
        num_threads=num_threads,
        kernel_fn=kernel_fn,
    )
    if moved_back is None:
        return res
    if n_outputs == 2:
        return (
            _move_lazy_h_from_end(res[0], tgt_shape, moved_back, 2),
            _move_lazy_h_from_end(res[1], tgt_shape, moved_back, 2),
        )
    return _move_lazy_h_from_end(res, tgt_shape, moved_back, 2)


def _cgrid_coords_and_gm(
    src_da: xr.DataArray,
    leading_dims: list[str],
    lat2d: np.ndarray,
    lon2d: np.ndarray,
    *,
    keep_attrs: bool,
    lat_name: str = "latitude",
    lon_name: str = "longitude",
) -> tuple[dict[str, Any], dict[str, Any], str | None]:
    coords = _leading_coords(src_da, leading_dims, drop_grid_mapping=not keep_attrs)
    coords["y"] = np.arange(lat2d.shape[0])
    coords["x"] = np.arange(lat2d.shape[1])
    coords[lat_name] = (
        ("y", "x"),
        lat2d,
        {"standard_name": "latitude", "units": "degrees_north"},
    )
    coords[lon_name] = (
        ("y", "x"),
        lon2d,
        {"standard_name": "longitude", "units": "degrees_east"},
    )
    gm_name = src_da.attrs.get("grid_mapping") if keep_attrs else None
    attrs = dict(src_da.attrs) if keep_attrs else {}
    return coords, attrs, gm_name if isinstance(gm_name, str) else None


def _preserve_ds_gm_coords(
    src_ds: xr.Dataset,
    dst_coords: dict[str, Any],
    keep_attrs: bool,
) -> None:
    if not keep_attrs:
        return
    referenced = _referenced_grid_mapping_names(src_ds)
    for cname, coord in src_ds.coords.items():
        if coord.ndim == 0 and is_grid_mapping_coord(
            cname, coord, referenced_names=referenced
        ):
            dst_coords[str(cname)] = getattr(coord, "variable", coord)


def _prepare_cgrid_da_pair(
    u: Any,
    v: Any,
    shape: tuple[int, int],
    *,
    e3u: Any = None,
    e3v: Any = None,
    e3t: Any = None,
    grid_hdims: tuple[str, str] | None = None,
    u_grid_hdims: tuple[str, str] | None = None,
    v_grid_hdims: tuple[str, str] | None = None,
) -> tuple[xr.DataArray, xr.DataArray, list[str], list[str], Any, Any, Any]:
    if not (is_dataarray(u) and is_dataarray(v)):
        raise TypeError("u and v must both be xarray.DataArray")
    eff_u_grid_hdims = u_grid_hdims if u_grid_hdims is not None else grid_hdims
    eff_v_grid_hdims = v_grid_hdims if v_grid_hdims is not None else grid_hdims
    hdims_u, lead_u = _extract_cgrid_da_dims(u, shape, grid_hdims=eff_u_grid_hdims)
    hdims_v, lead_v = _extract_cgrid_da_dims(v, shape, grid_hdims=eff_v_grid_hdims)
    u_dim_set = {str(d) for d in u.dims}
    v_dim_set = {str(d) for d in v.dims}
    if u_dim_set == v_dim_set:
        if (int(v.sizes[hdims_u[0]]), int(v.sizes[hdims_u[1]])) != shape:
            raise ValueError(
                f"v horizontal dims {hdims_u} have shape "
                f"{(int(v.sizes[hdims_u[0]]), int(v.sizes[hdims_u[1]]))}, expected {shape}"
            )
        hdims_v = hdims_u
        lead_v = list(lead_u)
    else:
        if set(lead_u) != set(lead_v):
            raise ValueError(
                f"u leading dims {lead_u} do not match v leading dims {lead_v}"
            )
        if not _are_compatible_staggered_hdims(
            hdims_u,
            hdims_v,
            u_grid_hdims=eff_u_grid_hdims,
            v_grid_hdims=eff_v_grid_hdims,
            t_grid_hdims=grid_hdims,
        ):
            raise ValueError(
                f"u horizontal dims {hdims_u} conflict with v horizontal dims {hdims_v}"
            )
        if set(hdims_u) == set(hdims_v):
            hdims_v = hdims_u
        lead_v = list(lead_u)
    u_target_dims = (*lead_u, *hdims_u)
    v_target_dims = (*lead_v, *hdims_v)
    u_t = (
        u
        if tuple(str(d) for d in u.dims) == u_target_dims
        else u.transpose(*u_target_dims)
    )
    v_t = (
        v
        if tuple(str(d) for d in v.dims) == v_target_dims
        else v.transpose(*v_target_dims)
    )
    if u_t.shape != v_t.shape:
        raise ValueError(f"u shape {u_t.shape} does not match v shape {v_t.shape}")
    lead_shape = u_t.shape[:-2]
    haxis_u = (u.dims.index(hdims_u[0]), u.dims.index(hdims_u[1]))
    haxis_v = (v.dims.index(hdims_v[0]), v.dims.index(hdims_v[1]))
    e3u_arr = _prepare_e3_data(
        e3u,
        shape=shape,
        leading_shape=lead_shape,
        axis=haxis_u,
        da_leading_dims=lead_u,
        da_hdims=hdims_u,
        da_shape=u.shape,
        da_haxis=haxis_u,
        name="e3u",
    )
    e3v_arr = _prepare_e3_data(
        e3v,
        shape=shape,
        leading_shape=lead_shape,
        axis=haxis_v,
        da_leading_dims=lead_v,
        da_hdims=hdims_v,
        da_shape=v.shape,
        da_haxis=haxis_v,
        name="e3v",
    )
    e3t_hdims = hdims_u
    if is_dataarray(e3t):
        e3t_dim_set = {str(d) for d in e3t.dims}
        if grid_hdims is not None and set(grid_hdims).issubset(e3t_dim_set):
            e3t_hdims = grid_hdims
        elif not set(hdims_u).issubset(e3t_dim_set):
            try:
                e3t_hdims, _ = _extract_cgrid_da_dims(e3t, shape, grid_hdims=grid_hdims)
            except ValueError:
                e3t_hdims = grid_hdims or hdims_u
    e3t_arr = _prepare_e3_data(
        e3t,
        shape=shape,
        leading_shape=lead_shape,
        axis=haxis_u,
        da_leading_dims=lead_u,
        da_hdims=e3t_hdims,
        da_shape=u.shape,
        da_haxis=haxis_u,
        name="e3t",
    )
    return u_t, v_t, lead_u, lead_v, e3u_arr, e3v_arr, e3t_arr


def _wrap_cgrid_ds_pair(
    src_ds: xr.Dataset,
    un: str,
    vn: str,
    uo_da: xr.DataArray,
    vo_da: xr.DataArray,
    *,
    grid_kind: str,
    uv_rel: int,
    hist: str,
    keep_attrs: bool,
) -> xr.Dataset:
    xr_mod = import_xarray()
    ds_attrs = dict(src_ds.attrs) if keep_attrs else {}
    ds_attrs["fullpos_grid_kind"] = grid_kind
    ds_attrs["GRIB_uvRelativeToGrid"] = uv_rel
    ds_attrs = append_history(ds_attrs, hist)
    out = xr_mod.Dataset({un: uo_da, vn: vo_da}, attrs=ds_attrs)
    _preserve_ds_gm_coords(src_ds, out.coords, keep_attrs)
    return out


def cgrid_divergence(
    u,
    v=None,
    grid=None,
    *,
    e3u=None,
    e3v=None,
    e3t=None,
    u_name: str | None = None,
    v_name: str | None = None,
    axis: int | tuple[int, ...] = (-2, -1),
    keep_attrs: bool = True,
    chunk_size: int | Literal["auto"] | None = "auto",
    num_threads: int | None = None,
):
    """Compute exact finite-volume ``T``-cell horizontal divergence on an :class:`ArakawaCGrid`.

    Evaluates ``((u*e2u*e3u)_i - (u*e2u*e3u)_{i-1} + (v*e1v*e3v)_j - (v*e1v*e3v)_{j-1}) / (e1t*e2t*e3t)``
    in native ``float32`` / ``float64`` with Rayon parallelism, zero 3D intermediate scratch,
    impermeable dry coastlines (dry ``umask`` / ``vmask`` faces never read), and tripolar
    north-fold continuity.
    """
    if grid is None:
        raise ValueError("grid (ArakawaCGrid) is required for cgrid_divergence")
    cg = _ensure_cgrid(grid)

    if is_dataset(u):
        if v is not None:
            raise ValueError("pass v=None when u is an xarray.Dataset")
        un, vn = _resolve_dataset_pair(u, u_name, v_name)
        e3u_in = u[e3u] if isinstance(e3u, str) else e3u
        e3v_in = u[e3v] if isinstance(e3v, str) else e3v
        e3t_in = u[e3t] if isinstance(e3t, str) else e3t
        return cgrid_divergence(
            u[un],
            u[vn],
            cg,
            e3u=e3u_in,
            e3v=e3v_in,
            e3t=e3t_in,
            keep_attrs=keep_attrs,
            chunk_size=chunk_size,
            num_threads=num_threads,
        )

    if is_dataarray(u) or is_dataarray(v):
        u_t, v_t, lead_u, _, e3u_arr, e3v_arr, e3t_arr = _prepare_cgrid_da_pair(
            u,
            v,
            cg.shape,
            e3u=e3u,
            e3v=e3v,
            e3t=e3t,
            grid_hdims=cg._hdims,
            u_grid_hdims=cg._u_hdims,
            v_grid_hdims=cg._v_hdims,
        )
        div_arr = cgrid_divergence(
            u_t.data,
            v_t.data,
            cg,
            e3u=e3u_arr,
            e3v=e3v_arr,
            e3t=e3t_arr,
            axis=(-2, -1),
            chunk_size=chunk_size,
            num_threads=num_threads,
        )
        xr = import_xarray()
        coords, base_attrs, _ = _cgrid_coords_and_gm(
            u_t, lead_u, cg.t_lat, cg.t_lon, keep_attrs=keep_attrs
        )
        attrs = finalize_attrs(
            base_attrs,
            keep_attrs=keep_attrs,
            updates={
                "standard_name": "divergence_of_sea_water_velocity",
                "long_name": "Horizontal divergence on Arakawa-C T-grid",
                "units": "s-1",
                "fullpos_grid_kind": "arakawa_c",
            },
            history_entry=(
                f"fullpos cgrid_divergence grid={cg.name} north_fold={cg.north_fold}"
            ),
        )
        return xr.DataArray(
            div_arr,
            dims=(*lead_u, "y", "x"),
            coords=coords,
            name="divergence",
            attrs=attrs,
        )

    if v is None:
        raise ValueError("v is required when u is an array")

    def _div_kernel(
        ub: np.ndarray, vb: np.ndarray, e3_res: dict[str, np.ndarray | None]
    ) -> Any:
        return _get_native().cgrid_divergence(
            ub,
            vb,
            cg.e1t,
            cg.e2t,
            cg.e2u,
            cg.e1v,
            cg.tmask,
            cg.umask,
            cg.vmask,
            periodic_x=cg.periodic_x,
            north_fold=cg.north_fold,
            e3u=e3_res.get("e3u"),
            e3v=e3_res.get("e3v"),
            e3t=e3_res.get("e3t"),
        )

    return _dispatch_cgrid_op(
        op_name="cgrid_divergence",
        u=u,
        v=v,
        src_shape=cg.shape,
        tgt_shape=cg.shape,
        n_outputs=1,
        e3_raw={"e3u": e3u, "e3v": e3v, "e3t": e3t},
        axis=axis,
        fixed_table_bytes=cg.size * 35,
        chunk_size=chunk_size,
        num_threads=num_threads,
        kernel_fn=_div_kernel,
    )


def cgrid_vorticity(
    u,
    v=None,
    grid=None,
    *,
    coastline: str = "free_slip",
    slip: str | None = None,
    u_name: str | None = None,
    v_name: str | None = None,
    axis: int | tuple[int, ...] = (-2, -1),
    keep_attrs: bool = True,
    chunk_size: int | Literal["auto"] | None = "auto",
    num_threads: int | None = None,
):
    """Compute exact ``F``-point Kelvin–Stokes relative vorticity on an :class:`ArakawaCGrid`.

    Evaluates ``((v*e2v)_{i+1} - (v*e2v)_i - (u*e1u)_{j+1} + (u*e1u)_j) / (e1f*e2f)``
    consistent with ``fmask`` and ``coastline="free_slip" | "no_slip" | "masked"``.
    """
    if grid is None:
        raise ValueError("grid (ArakawaCGrid) is required for cgrid_vorticity")
    cg = _ensure_cgrid(grid)
    eff_coastline = slip if slip is not None else coastline

    if is_dataset(u):
        if v is not None:
            raise ValueError("pass v=None when u is an xarray.Dataset")
        un, vn = _resolve_dataset_pair(u, u_name, v_name)
        return cgrid_vorticity(
            u[un],
            u[vn],
            cg,
            coastline=eff_coastline,
            keep_attrs=keep_attrs,
            chunk_size=chunk_size,
            num_threads=num_threads,
        )

    if is_dataarray(u) or is_dataarray(v):
        u_t, v_t, lead_u, _, _, _, _ = _prepare_cgrid_da_pair(
            u,
            v,
            cg.shape,
            grid_hdims=cg._hdims,
            u_grid_hdims=cg._u_hdims,
            v_grid_hdims=cg._v_hdims,
        )
        vort_arr = cgrid_vorticity(
            u_t.data,
            v_t.data,
            cg,
            coastline=eff_coastline,
            axis=(-2, -1),
            chunk_size=chunk_size,
            num_threads=num_threads,
        )
        xr = import_xarray()
        assert cg.f_lat is not None and cg.f_lon is not None
        coords, attrs, _ = _cgrid_coords_and_gm(
            u_t, lead_u, cg.f_lat, cg.f_lon, keep_attrs=keep_attrs
        )
        attrs["standard_name"] = "ocean_relative_vorticity"
        attrs["long_name"] = "Relative vorticity on Arakawa-C F-grid"
        attrs["units"] = "s-1"
        attrs["fullpos_grid_kind"] = "arakawa_c"
        attrs = append_history(
            attrs,
            f"fullpos cgrid_vorticity grid={cg.name} coastline={eff_coastline} north_fold={cg.north_fold}",
        )
        return xr.DataArray(
            vort_arr,
            dims=(*lead_u, "y", "x"),
            coords=coords,
            name="vorticity",
            attrs=attrs,
        )

    if v is None:
        raise ValueError("v is required when u is an array")

    def _vort_kernel(
        ub: np.ndarray, vb: np.ndarray, _e3: dict[str, np.ndarray | None]
    ) -> Any:
        return _get_native().cgrid_vorticity(
            ub,
            vb,
            cg.e1f,
            cg.e2f,
            cg.e1u,
            cg.e2v,
            cg.umask,
            cg.vmask,
            cg.fmask,
            periodic_x=cg.periodic_x,
            north_fold=cg.north_fold,
            coastline=eff_coastline,
        )

    return _dispatch_cgrid_op(
        op_name="cgrid_vorticity",
        u=u,
        v=v,
        src_shape=cg.shape,
        tgt_shape=cg.shape,
        n_outputs=1,
        e3_raw={},
        axis=axis,
        fixed_table_bytes=cg.size * 35,
        chunk_size=chunk_size,
        num_threads=num_threads,
        kernel_fn=_vort_kernel,
    )


def cgrid_to_agrid(
    u,
    v=None,
    grid=None,
    *,
    weighting: str = "flux",
    coastline_mode: str = "zero_flux",
    rotate_to_geographic: bool = False,
    e3u=None,
    e3v=None,
    u_name: str | None = None,
    v_name: str | None = None,
    axis: int | tuple[int, ...] = (-2, -1),
    keep_attrs: bool = True,
    chunk_size: int | Literal["auto"] | None = "auto",
    num_threads: int | None = None,
):
    """Reconstruct collocated ``T``-point vectors ``(u_t, v_t)`` from staggered ``(u_c, v_c)``.

    Supports flux/metric/arithmetic weighting, zero-flux or wet-only coastline handling
    (zero cross-coastline bleeding), tripolar north-fold continuity, and optional 3D
    spherical rotation into geographic ``(eastward, northward)`` components.
    """
    if grid is None:
        raise ValueError("grid (ArakawaCGrid) is required for cgrid_to_agrid")
    cg = _ensure_cgrid(grid)

    if is_dataset(u):
        if v is not None:
            raise ValueError("pass v=None when u is an xarray.Dataset")
        un, vn = _resolve_dataset_pair(u, u_name, v_name)
        e3u_in = u[e3u] if isinstance(e3u, str) else e3u
        e3v_in = u[e3v] if isinstance(e3v, str) else e3v
        uo_da, vo_da = cgrid_to_agrid(
            u[un],
            u[vn],
            cg,
            weighting=weighting,
            coastline_mode=coastline_mode,
            rotate_to_geographic=rotate_to_geographic,
            e3u=e3u_in,
            e3v=e3v_in,
            keep_attrs=keep_attrs,
            chunk_size=chunk_size,
            num_threads=num_threads,
        )
        return _wrap_cgrid_ds_pair(
            u,
            un,
            vn,
            uo_da,
            vo_da,
            grid_kind="arakawa_c_agrid",
            uv_rel=0 if rotate_to_geographic else 1,
            hist=f"fullpos cgrid_to_agrid grid={cg.name} weighting={weighting} rotate={rotate_to_geographic}",
            keep_attrs=keep_attrs,
        )

    if is_dataarray(u) or is_dataarray(v):
        u_t, v_t, lead_u, _, e3u_arr, e3v_arr, _ = _prepare_cgrid_da_pair(
            u,
            v,
            cg.shape,
            e3u=e3u,
            e3v=e3v,
            grid_hdims=cg._hdims,
            u_grid_hdims=cg._u_hdims,
            v_grid_hdims=cg._v_hdims,
        )
        ua, va = cgrid_to_agrid(
            u_t.data,
            v_t.data,
            cg,
            weighting=weighting,
            coastline_mode=coastline_mode,
            rotate_to_geographic=rotate_to_geographic,
            e3u=e3u_arr,
            e3v=e3v_arr,
            axis=(-2, -1),
            chunk_size=chunk_size,
            num_threads=num_threads,
        )
        xr_mod = import_xarray()
        hist = f"fullpos cgrid_to_agrid grid={cg.name} weighting={weighting} rotate={rotate_to_geographic}"

        def _make_da(src_da: xr.DataArray, arr: Any, default_name: str) -> xr.DataArray:
            coords, attrs, _ = _cgrid_coords_and_gm(
                src_da, lead_u, cg.t_lat, cg.t_lon, keep_attrs=keep_attrs
            )
            attrs["GRIB_uvRelativeToGrid"] = 0 if rotate_to_geographic else 1
            attrs["fullpos_grid_kind"] = "arakawa_c_agrid"
            attrs = append_history(attrs, hist)
            return xr_mod.DataArray(
                arr,
                dims=(*lead_u, "y", "x"),
                coords=coords,
                name=src_da.name or default_name,
                attrs=attrs,
            )

        return _make_da(u_t, ua, "u"), _make_da(v_t, va, "v")

    if v is None:
        raise ValueError("v is required when u is an array")

    def _c2a_kernel(
        ub: np.ndarray, vb: np.ndarray, e3_res: dict[str, np.ndarray | None]
    ) -> Any:
        return _get_native().cgrid_to_agrid(
            ub,
            vb,
            cg._t_lat_rad,
            cg._t_lon_rad,
            cg.e1u,
            cg.e2u,
            cg.e1v,
            cg.e2v,
            cg.tmask,
            cg.umask,
            cg.vmask,
            periodic_x=cg.periodic_x,
            north_fold=cg.north_fold,
            weighting=weighting,
            coastline_mode=coastline_mode,
            rotate_to_geographic=bool(rotate_to_geographic),
            e3u=e3_res.get("e3u"),
            e3v=e3_res.get("e3v"),
            u_lat_rad=cg._u_lat_rad,
            u_lon_rad=cg._u_lon_rad,
            v_lat_rad=cg._v_lat_rad,
            v_lon_rad=cg._v_lon_rad,
        )

    return _dispatch_cgrid_op(
        op_name="cgrid_to_agrid",
        u=u,
        v=v,
        src_shape=cg.shape,
        tgt_shape=cg.shape,
        n_outputs=2,
        e3_raw={"e3u": e3u, "e3v": e3v},
        axis=axis,
        fixed_table_bytes=cg.size * 83,
        chunk_size=chunk_size,
        num_threads=num_threads,
        kernel_fn=_c2a_kernel,
    )


def agrid_to_cgrid(
    u,
    v=None,
    grid=None,
    *,
    geographic: bool = False,
    weighting: str = "area",
    dry_value: float = float("nan"),
    u_name: str | None = None,
    v_name: str | None = None,
    axis: int | tuple[int, ...] = (-2, -1),
    keep_attrs: bool = True,
    _staggered_ds_coords: bool = False,
    chunk_size: int | Literal["auto"] | None = "auto",
    num_threads: int | None = None,
):
    """Project collocated ``T``-point vectors ``(u_t, v_t)`` onto staggered ``(U, V)`` faces.

    Performs 3D spherical Cartesian averaging and projection onto exact ``U``/``V`` face
    tangent vectors, enforcing target ``umask``/``vmask`` coastline masking and tripolar
    north-fold sign symmetry.
    """
    if grid is None:
        raise ValueError("grid (ArakawaCGrid) is required for agrid_to_cgrid")
    cg = _ensure_cgrid(grid)

    if is_dataset(u):
        if v is not None:
            raise ValueError("pass v=None when u is an xarray.Dataset")
        un, vn = _resolve_dataset_pair(u, u_name, v_name)
        uc_da, vc_da = agrid_to_cgrid(
            u[un],
            u[vn],
            cg,
            geographic=geographic,
            weighting=weighting,
            dry_value=dry_value,
            keep_attrs=keep_attrs,
            _staggered_ds_coords=True,
            chunk_size=chunk_size,
            num_threads=num_threads,
        )
        return _wrap_cgrid_ds_pair(
            u,
            un,
            vn,
            uc_da,
            vc_da,
            grid_kind="arakawa_c",
            uv_rel=1,
            hist=f"fullpos agrid_to_cgrid grid={cg.name} geographic={geographic}",
            keep_attrs=keep_attrs,
        )

    if is_dataarray(u) or is_dataarray(v):
        u_t, v_t, lead_u, lead_v, _, _, _ = _prepare_cgrid_da_pair(
            u, v, cg.shape, grid_hdims=cg._hdims
        )
        uc, vc = agrid_to_cgrid(
            u_t.data,
            v_t.data,
            cg,
            geographic=geographic,
            weighting=weighting,
            dry_value=dry_value,
            axis=(-2, -1),
            chunk_size=chunk_size,
            num_threads=num_threads,
        )
        xr = import_xarray()
        assert cg.u_lat is not None and cg.u_lon is not None
        assert cg.v_lat is not None and cg.v_lon is not None
        hist = f"fullpos agrid_to_cgrid grid={cg.name} geographic={geographic}"
        u_lat_n, u_lon_n = (
            ("latitude_u", "longitude_u")
            if _staggered_ds_coords
            else ("latitude", "longitude")
        )
        v_lat_n, v_lon_n = (
            ("latitude_v", "longitude_v")
            if _staggered_ds_coords
            else ("latitude", "longitude")
        )
        c_u, a_u, _ = _cgrid_coords_and_gm(
            u_t,
            lead_u,
            cg.u_lat,
            cg.u_lon,
            keep_attrs=keep_attrs,
            lat_name=u_lat_n,
            lon_name=u_lon_n,
        )
        c_v, a_v, _ = _cgrid_coords_and_gm(
            v_t,
            lead_v,
            cg.v_lat,
            cg.v_lon,
            keep_attrs=keep_attrs,
            lat_name=v_lat_n,
            lon_name=v_lon_n,
        )
        for attrs in (a_u, a_v):
            attrs["GRIB_uvRelativeToGrid"] = 1
            attrs["fullpos_grid_kind"] = "arakawa_c"
        if _staggered_ds_coords:
            a_u["coordinates"] = f"{u_lat_n} {u_lon_n}"
            a_v["coordinates"] = f"{v_lat_n} {v_lon_n}"
        a_u = append_history(a_u, hist)
        a_v = append_history(a_v, hist)
        return (
            xr.DataArray(
                uc,
                dims=(*lead_u, "y", "x"),
                coords=c_u,
                name=u_t.name or "u",
                attrs=a_u,
            ),
            xr.DataArray(
                vc,
                dims=(*lead_v, "y", "x"),
                coords=c_v,
                name=v_t.name or "v",
                attrs=a_v,
            ),
        )

    if v is None:
        raise ValueError("v is required when u is an array")

    def _a2c_kernel(
        ub: np.ndarray, vb: np.ndarray, _e3: dict[str, np.ndarray | None]
    ) -> Any:
        return _get_native().agrid_to_cgrid(
            ub,
            vb,
            cg._t_lat_rad,
            cg._t_lon_rad,
            cg._u_lat_rad,
            cg._u_lon_rad,
            cg._v_lat_rad,
            cg._v_lon_rad,
            cg.e1t,
            cg.e2t,
            cg.tmask,
            cg.umask,
            cg.vmask,
            periodic_x=cg.periodic_x,
            north_fold=cg.north_fold,
            geographic=bool(geographic),
            weighting=weighting,
            dry_value=float(dry_value),
        )

    return _dispatch_cgrid_op(
        op_name="agrid_to_cgrid",
        u=u,
        v=v,
        src_shape=cg.shape,
        tgt_shape=cg.shape,
        n_outputs=2,
        e3_raw={},
        axis=axis,
        fixed_table_bytes=cg.size * 67,
        chunk_size=chunk_size,
        num_threads=num_threads,
        kernel_fn=_a2c_kernel,
    )


def _resolve_target_payload(
    target_grid: Any,
    *,
    rotate_to_grid: bool,
) -> dict[str, Any]:
    if isinstance(target_grid, ArakawaCGrid):
        return {
            "kind": "cgrid",
            "parsed": target_grid,
            "shape": target_grid.shape,
            "dims": ("y", "x"),
            "lats_rad": np.ascontiguousarray(
                target_grid._t_lat_rad.ravel(), dtype=np.float64
            ),
            "lons_rad": np.ascontiguousarray(
                target_grid._t_lon_rad.ravel(), dtype=np.float64
            ),
            "spec": None,
            "periodic_x": target_grid.periodic_x,
            "north_fold": target_grid.north_fold,
            "cos_alpha": None,
            "sin_alpha": None,
            "coords": {
                "y": np.arange(target_grid.ny),
                "x": np.arange(target_grid.nx),
                "latitude": (("y", "x"), target_grid.t_lat),
                "longitude": (("y", "x"), target_grid.t_lon),
            },
        }

    from .interpolation._grid_utils import (
        _grid_horiz_shape,
        _grid_latlon_rad_1d,
        _target_horiz_coords,
    )

    parsed = parse_grid(target_grid)
    tgt_shape = _grid_horiz_shape(parsed)
    tgt_dims, tgt_coords = _target_horiz_coords(parsed)
    lats_rad, lons_rad = _grid_latlon_rad_1d(parsed)
    lats_1d = np.ascontiguousarray(lats_rad.ravel(), dtype=np.float64)
    lons_1d = np.ascontiguousarray(lons_rad.ravel(), dtype=np.float64)

    if isinstance(parsed, (RegularLatLonGrid, GaussianGrid, HealpixGrid)):
        from .interpolation.conservative import grid_to_conservative_spec

        return {
            "kind": "conservative_spec",
            "parsed": parsed,
            "shape": tgt_shape,
            "dims": tgt_dims,
            "lats_rad": lats_1d,
            "lons_rad": lons_1d,
            "spec": grid_to_conservative_spec(parsed),
            "periodic_x": False,
            "north_fold": "none",
            "cos_alpha": None,
            "sin_alpha": None,
            "coords": tgt_coords,
        }

    if isinstance(parsed, ProjectedGrid):
        ca = sa = None
        if rotate_to_grid:
            _, _, ca_2d, sa_2d, _ = parsed.latlon_and_rotation()
            ca = np.ascontiguousarray(ca_2d.ravel(), dtype=np.float64)
            sa = np.ascontiguousarray(sa_2d.ravel(), dtype=np.float64)
        return {
            "kind": "curvilinear",
            "parsed": parsed,
            "shape": tgt_shape,
            "dims": tgt_dims,
            "lats_rad": lats_1d,
            "lons_rad": lons_1d,
            "spec": None,
            "periodic_x": False,
            "north_fold": "none",
            "cos_alpha": ca,
            "sin_alpha": sa,
            "coords": tgt_coords,
        }

    if isinstance(parsed, CurvilinearGrid):
        ca = sa = None
        if rotate_to_grid:
            from .interpolation.vector import _grid_rotation_cos_sin_1d

            ca, sa = _grid_rotation_cos_sin_1d(parsed)
        return {
            "kind": "curvilinear",
            "parsed": parsed,
            "shape": tgt_shape,
            "dims": tgt_dims,
            "lats_rad": lats_1d,
            "lons_rad": lons_1d,
            "spec": None,
            "periodic_x": bool(parsed.periodic_x),
            "north_fold": "F" if parsed.tripolar_north else "none",
            "cos_alpha": ca,
            "sin_alpha": sa,
            "coords": tgt_coords,
        }

    if isinstance(parsed, UnstructuredGrid):
        return {
            "kind": "points",
            "parsed": parsed,
            "shape": tgt_shape,
            "dims": tgt_dims,
            "lats_rad": lats_1d,
            "lons_rad": lons_1d,
            "spec": None,
            "periodic_x": False,
            "north_fold": "none",
            "cos_alpha": None,
            "sin_alpha": None,
            "coords": tgt_coords,
        }

    raise TypeError(f"unsupported target_grid type: {type(parsed).__name__}")


def regrid_staggered_vector(
    u,
    v=None,
    *,
    source_grid,
    target_grid,
    method: str = "conservative",
    nonlinear: str | None = None,
    missing_policy: str | None = None,
    rotate_to_grid: bool = False,
    weighting: str = "flux",
    coastline_mode: str = "zero_flux",
    target_weighting: str = "area",
    dry_value: float = float("nan"),
    e3u=None,
    e3v=None,
    target_mask=None,
    u_name: str | None = None,
    v_name: str | None = None,
    axis: int | tuple[int, ...] = (-2, -1),
    keep_attrs: bool = True,
    _staggered_ds_coords: bool = False,
    chunk_size: int | Literal["auto"] | None = "auto",
    num_threads: int | None = None,
):
    """Remap staggered Arakawa-C vectors ``(u_c, v_c)`` onto an A-grid or target ``ArakawaCGrid``.

    Executes coastline-masked wet-only flux conversion -> 3D spherical Cartesian vector
    rotation -> conservative spherical quad-overlap (or ``fe`` / ``bilinear`` / ``nearest`` /
    ``knn`` / ``voronoi``) with coupled ``(u, v)`` wet-mask normalization (zero land
    bleeding) -> geographic A-grid or target ``ArakawaCGrid`` ``(U, V)`` face projection
    with target coastline masking and tripolar north-fold symmetry.
    """
    if source_grid is None:
        raise ValueError("source_grid (ArakawaCGrid) is required")
    if target_grid is None:
        raise ValueError("target_grid is required")
    src = _ensure_cgrid(source_grid)
    eff_missing = nonlinear or missing_policy or "missing_if_all_missing"
    tgt_info = _resolve_target_payload(target_grid, rotate_to_grid=rotate_to_grid)
    parsed_tgt = tgt_info["parsed"]
    tgt_shape = tgt_info["shape"]

    if is_dataset(u):
        if v is not None:
            raise ValueError("pass v=None when u is an xarray.Dataset")
        xr_mod = import_xarray()
        un, vn = _resolve_dataset_pair(u, u_name, v_name)
        e3u_in = u[e3u] if isinstance(e3u, str) else e3u
        e3v_in = u[e3v] if isinstance(e3v, str) else e3v
        u_out_da, v_out_da = regrid_staggered_vector(
            u[un],
            u[vn],
            source_grid=src,
            target_grid=target_grid,
            method=method,
            nonlinear=nonlinear,
            missing_policy=missing_policy,
            rotate_to_grid=rotate_to_grid,
            weighting=weighting,
            coastline_mode=coastline_mode,
            target_weighting=target_weighting,
            dry_value=dry_value,
            e3u=e3u_in,
            e3v=e3v_in,
            target_mask=target_mask,
            keep_attrs=keep_attrs,
            _staggered_ds_coords=True,
            chunk_size=chunk_size,
            num_threads=num_threads,
        )
        ds_attrs = clear_grid_grib_attrs(u.attrs) if keep_attrs else {}
        if isinstance(parsed_tgt, ArakawaCGrid):
            ds_attrs["GRIB_numberOfPoints"] = int(parsed_tgt.size)
            ds_attrs["fullpos_grid_kind"] = "arakawa_c"
            ds_attrs["GRIB_uvRelativeToGrid"] = 1
        else:
            ds_attrs = update_target_grid_attrs(ds_attrs, parsed_tgt)
        ds_attrs = append_history(
            ds_attrs,
            format_regrid_history(
                source_grid=src,
                target_grid=parsed_tgt,
                method=f"{method}:cgrid_vector_3d",
                variables=[un, vn],
            ),
        )
        out = xr_mod.Dataset(attrs=ds_attrs)
        referenced = _referenced_grid_mapping_names(u)
        _, src_lead = _extract_cgrid_da_dims(
            u[un], src.shape, grid_hdims=src._u_hdims or src._hdims
        )
        lead_set = set(src_lead)
        for cname, coord in u.coords.items():
            if not set(coord.dims).issubset(lead_set):
                continue
            if coord.ndim == 0 and is_grid_mapping_coord(
                cname, coord, referenced_names=referenced
            ):
                continue
            out.coords[cname] = getattr(coord, "variable", coord)
        out[un] = u_out_da
        out[vn] = v_out_da
        return out

    if is_dataarray(u) or is_dataarray(v):
        u_t, v_t, lead_u, _, e3u_arr, e3v_arr, _ = _prepare_cgrid_da_pair(
            u,
            v,
            src.shape,
            e3u=e3u,
            e3v=e3v,
            grid_hdims=src._hdims,
            u_grid_hdims=src._u_hdims,
            v_grid_hdims=src._v_hdims,
        )
        u_arr, v_arr = regrid_staggered_vector(
            u_t.data,
            v_t.data,
            source_grid=src,
            target_grid=target_grid,
            method=method,
            nonlinear=nonlinear,
            missing_policy=missing_policy,
            rotate_to_grid=rotate_to_grid,
            weighting=weighting,
            coastline_mode=coastline_mode,
            target_weighting=target_weighting,
            dry_value=dry_value,
            e3u=e3u_arr,
            e3v=e3v_arr,
            target_mask=target_mask,
            axis=(-2, -1),
            chunk_size=chunk_size,
            num_threads=num_threads,
        )
        xr_mod = import_xarray()
        out_dims = (*lead_u, *tgt_info["dims"])
        hist_entry = format_regrid_history(
            source_grid=src,
            target_grid=parsed_tgt,
            method=f"{method}:cgrid_vector_3d",
        )

        def _build_out_da(
            src_da: xr.DataArray, arr: np.ndarray, default_name: str, is_u: bool
        ) -> xr.DataArray:
            coords = _leading_coords(src_da, lead_u, drop_grid_mapping=True)
            if isinstance(parsed_tgt, ArakawaCGrid):
                coords["y"] = np.arange(parsed_tgt.ny)
                coords["x"] = np.arange(parsed_tgt.nx)
                lat2d = parsed_tgt.u_lat if is_u else parsed_tgt.v_lat
                lon2d = parsed_tgt.u_lon if is_u else parsed_tgt.v_lon
                if _staggered_ds_coords:
                    lat_n, lon_n = (
                        ("latitude_u", "longitude_u")
                        if is_u
                        else ("latitude_v", "longitude_v")
                    )
                else:
                    lat_n, lon_n = ("latitude", "longitude")
                coords[lat_n] = (
                    ("y", "x"),
                    lat2d,
                    {"standard_name": "latitude", "units": "degrees_north"},
                )
                coords[lon_n] = (
                    ("y", "x"),
                    lon2d,
                    {"standard_name": "longitude", "units": "degrees_east"},
                )
            else:
                coords.update(tgt_info["coords"])

            attrs = dict(src_da.attrs) if keep_attrs else {}
            if isinstance(parsed_tgt, ArakawaCGrid):
                attrs = clear_grid_grib_attrs(attrs)
                attrs["GRIB_numberOfPoints"] = int(parsed_tgt.size)
                attrs["fullpos_grid_kind"] = "arakawa_c"
                attrs["GRIB_uvRelativeToGrid"] = 1
                if _staggered_ds_coords:
                    attrs["coordinates"] = (
                        "latitude_u longitude_u" if is_u else "latitude_v longitude_v"
                    )
            else:
                attrs = update_target_grid_attrs(attrs, parsed_tgt)
                if isinstance(parsed_tgt, (ProjectedGrid, CurvilinearGrid)):
                    attrs["GRIB_uvRelativeToGrid"] = 1 if rotate_to_grid else 0
            attrs["fullpos_regrid_method"] = method
            attrs["fullpos_vector_space"] = "cartesian_3d"
            attrs = append_history(attrs, hist_entry)
            return xr_mod.DataArray(
                arr,
                dims=out_dims,
                coords=coords,
                name=src_da.name or default_name,
                attrs=attrs,
            )

        return _build_out_da(u_t, u_arr, "u", True), _build_out_da(
            v_t, v_arr, "v", False
        )

    if v is None:
        raise ValueError("v is required when u is an array")

    tmask_arr = None
    if target_mask is not None:
        from .interpolation.horizontal import _extract_target_mask_array

        tmask_arr = _extract_target_mask_array(
            target_mask,
            tgt_shape,
            target_dims=tgt_info["dims"],
            target_grid=parsed_tgt,
            allow_flat_1d=True,
        )

    cgrid_kwargs: dict[str, Any] = {}
    if isinstance(parsed_tgt, ArakawaCGrid):
        cgrid_kwargs = {
            "tgt_u_lat_rad": parsed_tgt._u_lat_rad,
            "tgt_u_lon_rad": parsed_tgt._u_lon_rad,
            "tgt_v_lat_rad": parsed_tgt._v_lat_rad,
            "tgt_v_lon_rad": parsed_tgt._v_lon_rad,
            "tgt_f_lat_rad": parsed_tgt._f_lat_rad,
            "tgt_f_lon_rad": parsed_tgt._f_lon_rad,
            "tgt_e1t": parsed_tgt.e1t,
            "tgt_e2t": parsed_tgt.e2t,
            "tgt_tmask": parsed_tgt.tmask,
            "tgt_umask": parsed_tgt.umask,
            "tgt_vmask": parsed_tgt.vmask,
        }

    def _regrid_kernel(
        ub: np.ndarray, vb: np.ndarray, e3_res: dict[str, np.ndarray | None]
    ) -> Any:
        return _get_native().regrid_cgrid_vector(
            ub,
            vb,
            src._t_lat_rad,
            src._t_lon_rad,
            src._u_lat_rad,
            src._u_lon_rad,
            src._v_lat_rad,
            src._v_lon_rad,
            src._f_lat_rad,
            src._f_lon_rad,
            src.e1t,
            src.e2t,
            src.e1u,
            src.e2u,
            src.e1v,
            src.e2v,
            src.tmask,
            src.umask,
            src.vmask,
            src.periodic_x,
            src.north_fold,
            tgt_info["kind"],
            tgt_info["lats_rad"],
            tgt_info["lons_rad"],
            list(tgt_shape),
            tgt_spec=tgt_info["spec"],
            tgt_periodic_x=tgt_info["periodic_x"],
            tgt_north_fold=tgt_info["north_fold"],
            tgt_cos_alpha=tgt_info["cos_alpha"],
            tgt_sin_alpha=tgt_info["sin_alpha"],
            method=method,
            missing_mode=eff_missing,
            weighting=weighting,
            coastline_mode=coastline_mode,
            target_weighting=target_weighting,
            dry_value=float(dry_value),
            e3u=e3_res.get("e3u"),
            e3v=e3_res.get("e3v"),
            tgt_mask=tmask_arr,
            **cgrid_kwargs,
        )

    tgt_npoints = int(math.prod(tgt_shape))
    fixed_bytes = src.size * 136 + tgt_npoints * 128
    return _dispatch_cgrid_op(
        op_name="regrid_staggered_vector",
        u=u,
        v=v,
        src_shape=src.shape,
        tgt_shape=tgt_shape,
        n_outputs=2,
        e3_raw={"e3u": e3u, "e3v": e3v},
        axis=axis,
        fixed_table_bytes=fixed_bytes,
        chunk_size=chunk_size,
        num_threads=num_threads,
        kernel_fn=_regrid_kernel,
    )
