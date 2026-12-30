from __future__ import annotations

import math

import numpy as np
import pytest

from fullpos import (
    StreamingMassStreamfunctionAccumulator,
    ThermodynamicConstants,
    cubed_sphere_grid,
    curvilinear_grid,
    lambert_conformal_grid,
    mass_streamfunction,
    regular_latlon_grid,
    unstructured_grid,
)
from fullpos._vertical.mass_streamfunction import _resolve_msf_grid_spec
from fullpos.grids import HealpixGrid, _regular_latlon_axes_ro, parse_grid

_RADIUS = 6_371_229.0
_RG = 9.80665

try:
    from fullpos import _fullpos_rs  # noqa: F401

    _HAS_NATIVE = True
except Exception:  # pragma: no cover
    _HAS_NATIVE = False

try:
    import xarray as xr

    import fullpos  # noqa: F401

    _HAS_XARRAY = True
except Exception:  # pragma: no cover
    _HAS_XARRAY = False


def _sample_hybrid_grid(nlev: int = 16) -> tuple[np.ndarray, np.ndarray]:
    eta = np.linspace(0.0, 1.0, nlev + 1)
    bk = np.where(eta <= 0.25, 0.0, np.maximum((eta - 0.25) / 0.75, 0.0) ** 1.5)
    bk[0] = 0.0
    bk[-1] = 1.0
    ak = np.maximum(100_000.0 * (eta - bk), 0.0)
    ak[0] = 0.0
    ak[-1] = 0.0
    return ak, bk


def test_analytical_hadley_and_walker_pure_pressure() -> None:
    if not _HAS_NATIVE:
        pytest.skip("native extension unavailable")

    grid = regular_latlon_grid(resolution=15.0)
    lats_deg, lons_deg = _regular_latlon_axes_ro(grid)
    p_half = np.linspace(10_000.0, 100_000.0, 13, dtype=np.float64)
    p_full = 0.5 * (p_half[:-1] + p_half[1:])
    nlev = p_full.size

    # Analytical Hadley Cell: v(phi, p) = V0 * sin(2*phi) -> psi(phi, p) = (2*pi*R*cos(phi)/g) * sin(2*phi) * p_eff
    v0 = 3.0
    lat2d = lats_deg[:, None]
    v_2d = v0 * np.sin(2.0 * np.deg2rad(lat2d)) * np.ones((1, lons_deg.size))
    v = np.broadcast_to(v_2d[None, :, :], (nlev, lats_deg.size, lons_deg.size)).copy()

    psi_h, ax_lat = mass_streamfunction(
        v,
        grid=grid,
        axis="meridional",
        half_pressures=p_half,
        target_pressures=p_full,
        below_surface="clamp",
    )
    assert psi_h.shape == (nlev, lats_deg.size)
    # Check peak mid-level analytical value
    k_mid = nlev // 2
    p_mid = p_full[k_mid] - p_half[0]
    expected_mid = (2.0 * math.pi * _RADIUS * np.cos(np.deg2rad(ax_lat)) / _RG) * (
        v0 * np.sin(2.0 * np.deg2rad(ax_lat)) * p_mid
    )
    np.testing.assert_allclose(psi_h[k_mid], expected_mid, rtol=1e-11, atol=1e3)

    # Analytical Walker Cell: u(lambda, p) = U0 over [-15, 15] deg
    u0 = 4.0
    u = np.full((nlev, lats_deg.size, lons_deg.size), u0, dtype=np.float64)
    psi_w, ax_lon = mass_streamfunction(
        u,
        grid=grid,
        axis="zonal",
        half_pressures=p_half,
        target_pressures=p_full,
        lat_min=-15.0,
        lat_max=15.0,
        below_surface="clamp",
    )
    assert psi_w.shape == (nlev, lons_deg.size)
    # Meridional arc length across lat_min=-15..15 is R * (pi/6)
    merid_arc = _RADIUS * math.radians(30.0)
    expected_w = (merid_arc / _RG) * u0 * p_mid
    # Verify exact scaling ratio and positive sign within numerical tolerance for discrete band average
    assert np.all(psi_w[k_mid] > 0.0)
    assert np.isclose(np.mean(psi_w[k_mid]), expected_w, rtol=0.25)


@pytest.mark.parametrize(
    "grid_factory",
    [
        lambda: regular_latlon_grid(resolution=15.0),
        lambda: parse_grid("F16"),
        lambda: parse_grid("O16"),
        lambda: HealpixGrid(4),
        lambda: cubed_sphere_grid(4),
        lambda: curvilinear_grid(
            *np.meshgrid(
                np.linspace(-60.0, 60.0, 9),
                np.linspace(0.0, 340.0, 12),
                indexing="ij",
            ),
            periodic_x=True,
        ),
        lambda: lambert_conformal_grid(
            nx=8,
            ny=6,
            dx=200_000.0,
            dy=200_000.0,
            lat0=35.0,
            lon0=110.0,
            lat1=25.0,
            lat2=45.0,
        ),
        lambda: unstructured_grid(
            np.tile(np.linspace(-75.0, 75.0, 8), 10),
            np.repeat(np.linspace(0.0, 324.0, 10), 8),
        ),
    ],
)
def test_mass_streamfunction_all_7_grid_families(grid_factory) -> None:
    if not _HAS_NATIVE:
        pytest.skip("native extension unavailable")

    grid = grid_factory()
    nlev = 12
    ak, bk = _sample_hybrid_grid(nlev)
    targets = np.array([20_000.0, 50_000.0, 85_000.0], dtype=np.float64)

    spec, hshape, _, _ = _resolve_msf_grid_spec(grid, axis="meridional")
    if spec["kind"] == "regular_2d":
        lats = np.broadcast_to(spec["lats_deg"][:, None], hshape)
    elif spec["kind"] == "reduced_gaussian":
        lats = np.repeat(spec["lats_deg"], spec["pl"])
    else:
        lats = spec["lats_deg"].reshape(hshape)

    ps = np.full(hshape, 100_000.0, dtype=np.float64)
    v_2d = 2.0 * np.sin(2.0 * np.deg2rad(lats))
    v = np.broadcast_to(v_2d[None, ...], (nlev, *hshape)).copy()

    psi_m, ax_m = mass_streamfunction(
        v,
        grid=grid,
        axis="meridional",
        hybrid_coefficients=(ak, bk),
        surface_pressure=ps,
        target_pressures=targets,
        n_bins=12,
    )
    assert psi_m.shape == (targets.size, ax_m.size)
    assert np.isfinite(psi_m).any()

    psi_z, ax_z = mass_streamfunction(
        v,
        grid=grid,
        axis="zonal",
        hybrid_coefficients=(ak, bk),
        surface_pressure=ps,
        target_pressures=targets,
        lat_min=-45.0,
        lat_max=45.0,
        n_bins=12,
    )
    assert psi_z.shape == (targets.size, ax_z.size)
    assert np.isfinite(psi_z).any()


def test_mass_streamfunction_explicit_lat_lon_area_and_barotropic_below_surface() -> (
    None
):
    if not _HAS_NATIVE:
        pytest.skip("native extension unavailable")

    rng = np.random.default_rng(7)
    npts = 120
    nlev = 10
    ak, bk = _sample_hybrid_grid(nlev)
    lat = rng.uniform(-80.0, 80.0, size=npts)
    lon = rng.uniform(0.0, 360.0, size=npts)
    area = np.full(npts, 4.0 * math.pi / npts, dtype=np.float64)
    ps = np.where(np.abs(lat) < 20.0, 75_000.0, 100_000.0)
    targets = np.array([25_000.0, 50_000.0, 90_000.0], dtype=np.float64)

    v = np.broadcast_to(np.sin(2.0 * np.deg2rad(lat))[None, :], (nlev, npts)).copy()
    dv = np.full(npts, 0.5, dtype=np.float64)

    psi_mask, ax_deg = mass_streamfunction(
        v,
        lat=lat,
        lon=lon,
        cell_area=area,
        n_bins=9,
        hybrid_coefficients=(ak, bk),
        surface_pressure=ps,
        target_pressures=targets,
        below_surface="mask",
        barotropic_wind=dv,
    )
    # 900 hPa in equatorial belt where ps == 750 hPa should be masked (NaN)
    eq_idx = np.argmin(np.abs(ax_deg))
    assert np.isnan(psi_mask[2, eq_idx])
    assert np.isfinite(psi_mask[0, eq_idx])


@pytest.mark.parametrize("chunk_levels", [1, 4, 16])
@pytest.mark.parametrize("axis_kind", ["meridional", "zonal"])
def test_streaming_mass_streamfunction_parity_and_barotropic(
    chunk_levels: int, axis_kind: str
) -> None:
    if not _HAS_NATIVE:
        pytest.skip("native extension unavailable")

    rng = np.random.default_rng(99)
    grid = parse_grid("O16")
    nlev = 16
    ak, bk = _sample_hybrid_grid(nlev)
    ps = rng.uniform(72_000.0, 102_000.0, size=(2, grid.size))
    wind = rng.normal(0.5, 3.0, size=(2, nlev, grid.size))
    bw = rng.normal(0.0, 0.4, size=(2, grid.size))
    targets = np.array([15_000.0, 50_000.0, 85_000.0], dtype=np.float64)
    mars = ThermodynamicConstants(g=3.72)

    ref_psi, ref_ax = mass_streamfunction(
        wind,
        grid=grid,
        axis=axis_kind,
        hybrid_coefficients=(ak, bk),
        surface_pressure=ps,
        target_pressures=targets,
        lat_min=-20.0,
        lat_max=20.0,
        barotropic_wind=bw,
        constants=mars,
    )

    acc = StreamingMassStreamfunctionAccumulator(
        wind.shape,
        grid=grid,
        axis=axis_kind,
        target_pressures=targets,
        hybrid_coefficients=(ak, bk),
        surface_pressure=ps,
        lat_min=-20.0,
        lat_max=20.0,
        direction="top_down",
        constants=mars,
    )
    mem = acc.estimate_memory_bytes(chunk_levels=1)
    assert mem["state_bytes"] < nlev * grid.size * 8

    for ks in range(0, nlev, chunk_levels):
        ke = min(ks + chunk_levels, nlev)
        acc.update(wind[:, ks:ke, :], k_start=ks, k_stop=ke)

    psi_stream, ax_stream = acc.finalize(barotropic_wind=bw)
    np.testing.assert_allclose(ax_stream, ref_ax, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(psi_stream, ref_psi, rtol=1e-12, atol=1e-8)

    # Verify reset()
    acc.reset()
    acc.update(wind)
    psi_full, _ = acc.finalize(barotropic_wind=bw)
    np.testing.assert_allclose(psi_full, ref_psi, rtol=1e-12, atol=1e-8)


def test_mass_streamfunction_xarray_and_accessor() -> None:
    if not (_HAS_NATIVE and _HAS_XARRAY):
        pytest.skip("native extension or xarray unavailable")
    fullpos.register_xarray_accessor()

    grid = regular_latlon_grid(resolution=15.0)
    lats_deg, lons_deg = _regular_latlon_axes_ro(grid)
    nlev = 12
    ak, bk = _sample_hybrid_grid(nlev)
    targets = np.array([25_000.0, 50_000.0, 85_000.0], dtype=np.float64)
    v_arr = np.broadcast_to(
        np.sin(2.0 * np.deg2rad(lats_deg))[None, :, None],
        (nlev, grid.nlat, grid.nlon),
    ).copy()
    ps_arr = np.full((grid.nlat, grid.nlon), 100_000.0, dtype=np.float64)

    v_da = xr.DataArray(
        v_arr,
        dims=("level", "latitude", "longitude"),
        coords={"latitude": lats_deg, "longitude": lons_deg},
        name="v",
    )
    ps_da = xr.DataArray(
        ps_arr,
        dims=("latitude", "longitude"),
        coords={"latitude": lats_deg, "longitude": lons_deg},
    )
    psi_da = v_da.fp.mass_streamfunction(
        grid=grid,
        hybrid_coefficients=(ak, bk),
        surface_pressure=ps_da,
        target_pressures=targets,
    )
    assert psi_da.dims == ("pressure", "latitude")
    assert psi_da.attrs["units"] == "kg s-1"

    ds = xr.Dataset({"v": v_da, "sp": ps_da})
    psi_ds = ds.fp.mass_streamfunction(
        grid=grid,
        hybrid_coefficients=(ak, bk),
        target_pressures=targets,
    )
    np.testing.assert_allclose(psi_ds.values, psi_da.values, rtol=1e-13)
