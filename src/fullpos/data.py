"""Offline synthetic sample data helpers for FullPos tutorials and verification.

All helpers generate deterministic fields in memory using only ``numpy`` (and
``xarray`` when constructing datasets) with zero network calls or external data
files, so they work identically on air-gapped HPC clusters.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import numpy as np

from ._param_aliases import resolve_required_alias
from .grids import GaussianGrid, RegularLatLonGrid, grid_latitudes, grid_longitudes, parse_grid

if TYPE_CHECKING:
    import xarray as xr

__all__ = ["example_dataset", "wave_smooth"]


def wave_smooth(
    longitudes: Any = None,
    latitudes: Any = None,
    *,
    dtype: Any = np.float64,
    lon: Any = None,
    lat: Any = None,
) -> np.ndarray:
    """Evaluate a smooth, deterministic spherical harmonic test wave.

    Computes ``2 + cos^2(latitudes) * cos(2 * longitudes)`` where ``longitudes``
    and ``latitudes`` are given in degrees. The field is strictly positive,
    smooth across the poles and antimeridian, and suitable for verifying
    regridding accuracy without external data files.

    Parameters
    ----------
    longitudes : array-like
        Longitude coordinates in degrees.
    latitudes : array-like
        Latitude coordinates in degrees.
    dtype : numpy.dtype, default numpy.float64
        Output floating-point dtype.
    lon : array-like, optional
        Deprecated alias for ``longitudes``. Will be removed in 1.0.0.
    lat : array-like, optional
        Deprecated alias for ``latitudes``. Will be removed in 1.0.0.

    Returns
    -------
    numpy.ndarray
        Evaluated smooth wave array with broadcasted shape of ``(longitudes, latitudes)``.
    """
    resolved_lon = resolve_required_alias(
        longitudes,
        lon,
        canonical_name="longitudes",
        alias_name="lon",
        func_name="wave_smooth",
    )
    resolved_lat = resolve_required_alias(
        latitudes,
        lat,
        canonical_name="latitudes",
        alias_name="lat",
        func_name="wave_smooth",
    )
    lon_rad = np.deg2rad(np.asarray(resolved_lon, dtype=np.float64))
    lat_rad = np.deg2rad(np.asarray(resolved_lat, dtype=np.float64))
    values = 2.0 + (np.cos(lat_rad) ** 2) * np.cos(2.0 * lon_rad)
    return np.asarray(values, dtype=dtype)


def example_dataset(
    grid: str | GaussianGrid | RegularLatLonGrid = "F8",
    *,
    levels: Sequence[float] | None = None,
    dtype: Any = np.float64,
) -> xr.Dataset:
    """Build a deterministic in-memory synthetic atmospheric ``xarray.Dataset``.

    Generates smooth global fields (temperature ``t``, zonal wind ``u``,
    meridional wind ``v``, and smooth test wave ``wave``) on a regular Gaussian
    grid (such as ``"F8"`` or ``"F16"``) or a regular lat-lon grid (such as
    ``"LL5.0x5.0"`` or :func:`fullpos.regular_latlon_grid`). No network access
    or external data files are required.

    Parameters
    ----------
    grid : str or GaussianGrid or RegularLatLonGrid, default "F8"
        Target regular 2D grid specification. Reduced Gaussian grids are not
        supported because they do not form a 2D ``(latitude, longitude)`` mesh.
    levels : sequence of float, optional
        Optional pressure levels in Pa (for example ``(85000.0, 50000.0, 20000.0)``).
        When provided, variables gain a leading ``level`` dimension.
    dtype : numpy.dtype, default numpy.float64
        Floating-point dtype for data variables (``np.float64`` or ``np.float32``).

    Returns
    -------
    xarray.Dataset
        Synthetic dataset containing ``t``, ``u``, ``v``, and ``wave`` with CF
        coordinate attributes and regular Gaussian grid metadata when applicable.
    """
    import xarray as xr

    parsed = (
        grid
        if isinstance(grid, (GaussianGrid, RegularLatLonGrid))
        else parse_grid(grid)
    )
    if not isinstance(parsed, (GaussianGrid, RegularLatLonGrid)) or getattr(
        parsed, "is_reduced", False
    ):
        raise ValueError(
            "example_dataset() requires a regular Gaussian (e.g. 'F8') or "
            f"regular lat-lon (e.g. 'LL5.0x5.0') grid, got {grid!r}"
        )

    lats = np.asarray(grid_latitudes(parsed), dtype=np.float64)
    lons = np.asarray(grid_longitudes(parsed), dtype=np.float64)
    lat2d, lon2d = np.meshgrid(lats, lons, indexing="ij")
    lat_rad = np.deg2rad(lat2d)
    lon_rad = np.deg2rad(lon2d)

    t_2d = 288.0 - 25.0 * (np.sin(lat_rad) ** 2) + 2.0 * np.cos(lon_rad)
    u_2d = 20.0 * (np.sin(2.0 * lat_rad) ** 2) * (1.0 + 0.1 * np.cos(lon_rad))
    v_2d = 5.0 * np.cos(lat_rad) * np.sin(2.0 * lon_rad)
    wave_2d = wave_smooth(lon2d, lat2d, dtype=np.float64)

    grid_attrs: dict[str, Any] = {}
    if isinstance(parsed, GaussianGrid):
        grid_attrs["GRIB_gridType"] = "regular_gg"
        grid_attrs["GRIB_N"] = int(parsed.n)
        grid_name = f"F{parsed.n}"
    else:
        grid_name = repr(parsed)

    coords: dict[str, Any] = {
        "latitude": (
            ("latitude",),
            lats,
            {"standard_name": "latitude", "long_name": "Latitude", "units": "degrees_north"},
        ),
        "longitude": (
            ("longitude",),
            lons,
            {"standard_name": "longitude", "long_name": "Longitude", "units": "degrees_east"},
        ),
    }

    if levels is not None:
        lev_arr = np.asarray(list(levels), dtype=np.float64)
        if lev_arr.ndim != 1 or lev_arr.size == 0:
            raise ValueError("levels must be a non-empty 1D sequence of pressure levels in Pa")
        # Smooth vertical profile scaling with pressure relative to 1000 hPa
        p_norm = np.clip(lev_arr / 100_000.0, 0.01, 1.2)
        t_vals = (t_2d[None, :, :] - 55.0 * (1.0 - p_norm[:, None, None] ** 0.286)).astype(dtype)
        u_vals = (u_2d[None, :, :] * (1.2 - 0.5 * p_norm[:, None, None])).astype(dtype)
        v_vals = (v_2d[None, :, :] * (1.1 - 0.3 * p_norm[:, None, None])).astype(dtype)
        wave_vals = np.broadcast_to(wave_2d[None, :, :], (lev_arr.size, *wave_2d.shape)).astype(
            dtype
        )
        dims: tuple[str, ...] = ("level", "latitude", "longitude")
        coords = {
            "level": (
                ("level",),
                lev_arr,
                {"standard_name": "air_pressure", "long_name": "Pressure level", "units": "Pa"},
            ),
            **coords,
        }
    else:
        t_vals = t_2d.astype(dtype)
        u_vals = u_2d.astype(dtype)
        v_vals = v_2d.astype(dtype)
        wave_vals = wave_2d.astype(dtype)
        dims = ("latitude", "longitude")

    data_vars: dict[str, Any] = {
        "t": (
            dims,
            t_vals,
            {
                "standard_name": "air_temperature",
                "long_name": "Temperature",
                "units": "K",
                **grid_attrs,
            },
        ),
        "u": (
            dims,
            u_vals,
            {
                "standard_name": "eastward_wind",
                "long_name": "U component of wind",
                "units": "m s-1",
                **grid_attrs,
            },
        ),
        "v": (
            dims,
            v_vals,
            {
                "standard_name": "northward_wind",
                "long_name": "V component of wind",
                "units": "m s-1",
                **grid_attrs,
            },
        ),
        "wave": (
            dims,
            wave_vals,
            {
                "long_name": "Smooth spherical wave",
                "units": "1",
                **grid_attrs,
            },
        ),
    }

    return xr.Dataset(
        data_vars=data_vars,
        coords=coords,
        attrs={
            "title": "FullPos synthetic example dataset",
            "grid": grid_name,
            "source": "fullpos.data.example_dataset",
        },
    )
