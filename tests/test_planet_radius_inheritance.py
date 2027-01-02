"""Tests for automatic planet radius inheritance from grids across operators and kernels."""

from __future__ import annotations

import math

import numpy as np
import pytest
import xarray as xr

import fullpos as fp
from fullpos._grid_utils import (
    _extract_grid_figure_radius,
    _projected_authalic_radius_sq,
    _validate_positive_radius,
    resolve_grid_radius,
)
from fullpos._vertical.mass_streamfunction import StreamingMassStreamfunctionAccumulator
from fullpos.errors import FullposArgumentError
from fullpos.grids import (
    EARTH_RADIUS_ECMWF,
    ProjectedGrid,
    cubed_sphere_grid,
    lambert_conformal_grid,
    regular_latlon_grid,
    unstructured_grid,
)

MARS_RADIUS_M = 3_389_500.0


def _mars_projected_grid(ny: int = 8, nx: int = 8, dx: float = 29_600.0):
    return lambert_conformal_grid(
        ny=ny,
        nx=nx,
        dx=dx,
        dy=dx,
        lat1=30.0,
        lon0=20.0,
        earth_radius=MARS_RADIUS_M,
    )


def _mars_cubed_sphere_grid(n: int = 6):
    return cubed_sphere_grid(n, earth_radius=MARS_RADIUS_M)


class TestResolveGridRadius:
    def test_priority_and_authalic_ellipsoid(self) -> None:
        mars_cs = _mars_cubed_sphere_grid(4)
        mars_proj = _mars_projected_grid(4, 4)
        ll = regular_latlon_grid(resolution=10.0)

        assert resolve_grid_radius(mars_cs) == MARS_RADIUS_M
        assert resolve_grid_radius(mars_proj) == MARS_RADIUS_M
        assert resolve_grid_radius(ll) == EARTH_RADIUS_ECMWF
        assert resolve_grid_radius(ll, fallback_grid=mars_cs) == MARS_RADIUS_M
        assert resolve_grid_radius(mars_cs, radius=1_737_400.0) == 1_737_400.0

        # Ellipsoidal ProjectedGrid resolves authalic sphere radius
        a = 3_396_190.0
        b = 3_376_200.0
        ellip = ProjectedGrid(
            projection="lambert_conformal",
            ny=4,
            nx=4,
            dx=20_000.0,
            dy=20_000.0,
            x0=-30_000.0,
            y0=-30_000.0,
            lat1=30.0,
            lat2=30.0,
            lat0=30.0,
            lon0=0.0,
            semi_major_axis=a,
            semi_minor_axis=b,
        )
        e2 = 1.0 - (b * b) / (a * a)
        e = math.sqrt(e2)
        expected_r_auth = math.sqrt(
            0.5 * a * a * (1.0 + ((1.0 - e2) / e) * math.atanh(e))
        )
        assert resolve_grid_radius(ellip) == pytest.approx(expected_r_auth, rel=1.0e-15)

    @pytest.mark.parametrize(
        "bad", [0.0, -1.0, float("nan"), float("inf"), True, False]
    )
    def test_invalid_radius_rejected(self, bad: object) -> None:
        with pytest.raises(ValueError):
            resolve_grid_radius(radius=bad)  # type: ignore[arg-type]


class TestNablaPlanetRadiusInheritance:
    def test_mars_cubed_sphere_matches_explicit_radius(self) -> None:
        grid = _mars_cubed_sphere_grid(6)
        lats, lons = grid.latlon_rad()
        scalar = np.cos(lats) * np.cos(lons)
        u = np.cos(lats) * np.sin(lons)
        v = np.sin(lats) * np.cos(lons)

        gx_auto, gy_auto = fp.nabla_gradient(scalar, grid=grid)
        gx_exp, gy_exp = fp.nabla_gradient(scalar, grid=grid, radius=MARS_RADIUS_M)
        gx_earth, _ = fp.nabla_gradient(scalar, grid=grid, radius=EARTH_RADIUS_ECMWF)
        np.testing.assert_array_equal(gx_auto, gx_exp)
        np.testing.assert_array_equal(gy_auto, gy_exp)
        np.testing.assert_allclose(
            gx_auto, gx_earth * (EARTH_RADIUS_ECMWF / MARS_RADIUS_M), rtol=1.0e-14
        )

        div_auto = fp.nabla_divergence(u, v, grid=grid)
        div_exp = fp.nabla_divergence(u, v, grid=grid, radius=MARS_RADIUS_M)
        np.testing.assert_array_equal(div_auto, div_exp)

        curl_auto = fp.nabla_curl(u, v, grid=grid)
        curl_exp = fp.nabla_curl(u, v, grid=grid, radius=MARS_RADIUS_M)
        np.testing.assert_array_equal(curl_auto, curl_exp)

        lap_auto = fp.nabla_laplacian(scalar, grid=grid)
        lap_exp = fp.nabla_laplacian(scalar, grid=grid, radius=MARS_RADIUS_M)
        lap_earth = fp.nabla_laplacian(scalar, grid=grid, radius=EARTH_RADIUS_ECMWF)
        np.testing.assert_array_equal(lap_auto, lap_exp)
        np.testing.assert_allclose(
            lap_auto,
            lap_earth * (EARTH_RADIUS_ECMWF / MARS_RADIUS_M) ** 2,
            rtol=1.0e-13,
        )

    def test_xarray_accessor_inherits_and_overrides(self) -> None:
        grid = _mars_projected_grid(8, 8)
        lats_deg, lons_deg, _, _, _ = grid.latlon_and_rotation()
        lats = np.deg2rad(lats_deg)
        lons = np.deg2rad(lons_deg)
        scalar = xr.DataArray(
            np.cos(lats) * np.cos(lons),
            dims=("y", "x"),
            name="f",
        )
        u_da = xr.DataArray(np.cos(lats), dims=("y", "x"), name="u")
        v_da = xr.DataArray(np.sin(lons), dims=("y", "x"), name="v")
        ds = xr.Dataset({"f": scalar, "u": u_da, "v": v_da})

        gx_auto, gy_auto = scalar.fp.nabla_gradient(grid=grid)
        gx_exp, gy_exp = scalar.fp.nabla_gradient(grid=grid, radius=MARS_RADIUS_M)
        np.testing.assert_array_equal(gx_auto.values, gx_exp.values)
        np.testing.assert_array_equal(gy_auto.values, gy_exp.values)

        div_auto = ds.fp.nabla_divergence(grid=grid)
        div_exp = ds.fp.nabla_divergence(grid=grid, radius=MARS_RADIUS_M)
        np.testing.assert_array_equal(div_auto.values, div_exp.values)

        curl_auto = ds.fp.nabla_curl(grid=grid)
        curl_exp = ds.fp.nabla_curl(grid=grid, radius=MARS_RADIUS_M)
        np.testing.assert_array_equal(curl_auto.values, curl_exp.values)

        lap_ds_auto = ds.fp.nabla_laplacian(variables=["f"], grid=grid)
        lap_ds_exp = ds.fp.nabla_laplacian(
            variables=["f"], grid=grid, radius=MARS_RADIUS_M
        )
        np.testing.assert_array_equal(lap_ds_auto["f"].values, lap_ds_exp["f"].values)

        # Explicit radius overrides grid radius with exact (R_earth / R_mars)^2 scaling
        lap_override = scalar.fp.nabla_laplacian(grid=grid, radius=EARTH_RADIUS_ECMWF)
        np.testing.assert_allclose(
            lap_ds_auto["f"].values,
            lap_override.values * (EARTH_RADIUS_ECMWF / MARS_RADIUS_M) ** 2,
            rtol=1.0e-13,
        )

    def test_earth_grid_bit_identical(self) -> None:
        grid = regular_latlon_grid(resolution=10.0)
        lats = np.deg2rad(grid.lat_values())[:, None]
        lons = np.deg2rad(grid.lon_values())[None, :]
        scalar = np.cos(lats) * np.cos(lons)
        gx_default, gy_default = fp.nabla_gradient(scalar, grid=grid)
        gx_earth, gy_earth = fp.nabla_gradient(
            scalar, grid=grid, radius=EARTH_RADIUS_ECMWF
        )
        np.testing.assert_array_equal(gx_default, gx_earth)
        np.testing.assert_array_equal(gy_default, gy_earth)


class TestMassStreamfunctionPlanetRadiusInheritance:
    def test_mars_cubed_sphere_and_streaming_accumulator(self) -> None:
        grid = _mars_cubed_sphere_grid(6)
        pressures = np.array([10000.0, 30000.0, 50000.0, 80000.0, 100000.0])
        lats, _ = grid.latlon_rad()
        wind = np.broadcast_to(
            np.sin(2.0 * lats)[None, ...], (pressures.size, *grid.shape)
        ).copy()

        psi_auto, lat_auto = fp.mass_streamfunction(wind, grid=grid, pressure=pressures)
        psi_exp, lat_exp = fp.mass_streamfunction(
            wind, grid=grid, pressure=pressures, radius=MARS_RADIUS_M
        )
        psi_earth, _ = fp.mass_streamfunction(
            wind, grid=grid, pressure=pressures, radius=EARTH_RADIUS_ECMWF
        )
        np.testing.assert_array_equal(lat_auto, lat_exp)
        np.testing.assert_array_equal(psi_auto, psi_exp)
        np.testing.assert_allclose(
            psi_auto, psi_earth * (MARS_RADIUS_M / EARTH_RADIUS_ECMWF), rtol=1.0e-14
        )

        # Direct StreamingMassStreamfunctionAccumulator also inherits Mars radius
        acc = StreamingMassStreamfunctionAccumulator(
            wind.shape,
            grid=grid,
            target_pressures=pressures,
            pressure=pressures,
        )
        acc.update(wind, k_start=0, k_stop=pressures.size)
        psi_stream, _ = acc.finalize()
        np.testing.assert_allclose(psi_stream, psi_exp, rtol=1.0e-14, atol=1.0e-10)

        # xarray DataArray.fp.mass_streamfunction inherits Mars radius
        da = xr.DataArray(
            wind,
            dims=("pressure", "panel", "y", "x"),
            coords={"pressure": pressures},
        )
        psi_da_auto = da.fp.mass_streamfunction(grid=grid)
        psi_da_exp = da.fp.mass_streamfunction(grid=grid, radius=MARS_RADIUS_M)
        np.testing.assert_array_equal(psi_da_auto.values, psi_da_exp.values)


class TestUnstructuredPlanetRadiusInheritance:
    def test_mars_knn_distance_cutoff_4_of_4_finite(self) -> None:
        # 2x2 Mars Lambert mesh with 29.6 km spacing (dx = dy = 29_600 m).
        # Target points sit at cell midpoints (~20.9 km from each corner on Mars,
        # or ~29.6 km along edges). Use 2x2 source at 29.6 km*2 spacing = 59.2 km
        # so targets at mid-edges are exactly ~29.6 km from nearest source on Mars
        # (~55.6 km if erroneously evaluated on Earth radius).
        mars_src = _mars_projected_grid(ny=2, nx=2, dx=59_200.0)
        s_lats_deg, s_lons_deg, _, _, _ = mars_src.latlon_and_rotation()
        s_lats = s_lats_deg.reshape(-1)
        s_lons = s_lons_deg.reshape(-1)
        # 4 targets placed halfway along each edge of the 2x2 Mars grid (~29.6 km on Mars, ~55.6 km on Earth)
        t_lats = np.array(
            [
                0.5 * (s_lats[0] + s_lats[1]),
                0.5 * (s_lats[0] + s_lats[2]),
                0.5 * (s_lats[1] + s_lats[3]),
                0.5 * (s_lats[2] + s_lats[3]),
            ]
        )
        t_lons = np.array(
            [
                0.5 * (s_lons[0] + s_lons[1]),
                0.5 * (s_lons[0] + s_lons[2]),
                0.5 * (s_lons[1] + s_lons[3]),
                0.5 * (s_lons[2] + s_lons[3]),
            ]
        )
        tgt_u = unstructured_grid(t_lats, t_lons)
        vals = np.array([[10.0, 20.0], [30.0, 40.0]], dtype=np.float64)

        out_mars = fp.knn_interpolate(
            vals,
            source_grid=mars_src,
            target_grid=tgt_u,
            pick="distance",
            radius_m=40_000.0,
        )
        assert int(np.isfinite(out_mars).sum()) == 4

        # Explicit Earth radius override reproduces the 0/4 cutoff failure
        out_earth_override = fp.knn_interpolate(
            vals,
            source_grid=mars_src,
            target_grid=tgt_u,
            pick="distance",
            radius_m=40_000.0,
            radius=EARTH_RADIUS_ECMWF,
        )
        assert int(np.isfinite(out_earth_override).sum()) == 0

        # Voronoi max_distance_m=40 km inherits Mars radius
        v_mars = fp.voronoi_interpolate(
            vals,
            source_grid=mars_src,
            target_grid=tgt_u,
            max_distance_m=40_000.0,
            fill_unassigned_nearest=False,
        )
        v_earth = fp.voronoi_interpolate(
            vals,
            source_grid=mars_src,
            target_grid=tgt_u,
            max_distance_m=40_000.0,
            fill_unassigned_nearest=False,
            radius=EARTH_RADIUS_ECMWF,
        )
        assert int(np.isfinite(v_mars).sum()) > 0
        assert int(np.isfinite(v_earth).sum()) == 0

        # Restructure max_distance_m=40 km inherits Mars radius
        r_mars = fp.restructure_interpolate(
            vals,
            source_grid=mars_src,
            target_grid=tgt_u,
            max_distance_m=40_000.0,
        )
        r_earth = fp.restructure_interpolate(
            vals,
            source_grid=mars_src,
            target_grid=tgt_u,
            max_distance_m=40_000.0,
            radius=EARTH_RADIUS_ECMWF,
        )
        assert int(np.isfinite(r_mars).sum()) > 0
        assert int(np.isfinite(r_earth).sum()) == 0

        # Regridder CSR extraction also inherits Mars radius
        reg = fp.Regridder(
            mars_src,
            tgt_u,
            method="knn",
            pick="distance",
            radius_m=40_000.0,
        )
        out_reg = reg(vals)
        np.testing.assert_allclose(out_reg, out_mars, rtol=1.0e-14)


def test_projected_semi_minor_without_semi_major_and_error_hierarchy() -> None:
    ellip = lambert_conformal_grid(
        ny=4,
        nx=4,
        dx=10_000.0,
        dy=10_000.0,
        lat1=30.0,
        lon0=0.0,
        earth_radius=6_378_137.0,
        semi_minor_axis=6_356_752.314245,
    )
    assert ellip.semi_major_axis is None
    assert ellip.semi_minor_axis is not None
    got_r = _extract_grid_figure_radius(ellip)
    assert got_r is not None
    assert math.isclose(
        got_r, math.sqrt(_projected_authalic_radius_sq(ellip)), rel_tol=1.0e-15
    )

    for bad in (True, np.bool_(True), "bad", 0.0, -1.0, float("nan"), float("inf")):
        with pytest.raises(FullposArgumentError):
            _validate_positive_radius(bad, "radius")

    ds = xr.Dataset({"f": (("y", "x"), np.zeros((4, 4), dtype=np.float64))})
    for bad in (True, np.bool_(True), "bad", 0.0, -1.0, float("nan"), float("inf")):
        with pytest.raises(FullposArgumentError):
            ds.fp.nabla_gradient(grid=ellip, radius=bad)  # type: ignore[arg-type]
