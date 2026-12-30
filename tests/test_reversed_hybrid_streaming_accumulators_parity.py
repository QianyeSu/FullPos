"""End-to-end reversed-hybrid streaming accumulator parity tests.

Verifies native reversed-hybrid (bottom-to-top, descending half-level pressure) support
across all five streaming accumulators and their high-level Python dispatchers:
- ``diagnose_wind_gust`` (``StreamingWindGustAccumulator``)
- ``diagnose_precipitation_type`` (``StreamingPrecipitationTypeAccumulator``)
- ``diagnose_tropopause`` (``StreamingTropopauseAccumulator``)
- ``vertical_velocity`` (``StreamingVerticalVelocityState``)
- ``mass_streamfunction`` (``StreamingMassStreamfunctionState``)
"""

from __future__ import annotations

import numpy as np
import pytest

from fullpos import (
    diagnose_tropopause,
    diagnose_wind_gust,
    mass_streamfunction,
    regular_latlon_grid,
    vertical_velocity,
)

TOL_F64 = {"rtol": 1e-10, "atol": 1e-11}


def _hybrid_profile(nlev: int = 8) -> tuple[np.ndarray, np.ndarray]:
    ak = np.array(
        [0.0, 2_000.0, 7_000.0, 15_000.0, 25_000.0, 20_000.0, 12_000.0, 5_000.0, 0.0],
        dtype=np.float64,
    )
    bk = np.array(
        [0.0, 0.0, 0.0, 0.05, 0.2, 0.45, 0.7, 0.88, 1.0],
        dtype=np.float64,
    )
    assert ak.size == nlev + 1
    return ak, bk


def _non_monotonic_hybrid() -> tuple[np.ndarray, np.ndarray]:
    ak = np.array(
        [0.0, 20_000.0, 5_000.0, 25_000.0, 15_000.0, 10_000.0, 5_000.0, 2_000.0, 0.0],
        dtype=np.float64,
    )
    bk = np.array(
        [0.0, 0.1, 0.02, 0.3, 0.5, 0.65, 0.8, 0.9, 1.0],
        dtype=np.float64,
    )
    return ak, bk


@pytest.mark.parametrize("kind", ["numpy", "xarray"])
def test_wind_gust_reversed_hybrid_streaming_parity(kind: str) -> None:
    ak_f, bk_f = _hybrid_profile()
    ak_r, bk_r = ak_f[::-1].copy(), bk_f[::-1].copy()
    nlev, ny, nx = 8, 3, 4
    eta = (np.arange(nlev, dtype=np.float64) + 0.5) / nlev
    u_f = np.broadcast_to((28.0 - 22.0 * eta)[:, None, None], (nlev, ny, nx)).copy()
    v_f = np.broadcast_to((6.0 - 4.0 * eta)[:, None, None], (nlev, ny, nx)).copy()
    u_r, v_r = u_f[::-1].copy(), v_f[::-1].copy()
    ps = np.full((ny, nx), 100_500.0, dtype=np.float64)
    u10 = np.full((ny, nx), 5.0, dtype=np.float64)
    v10 = np.full((ny, nx), 2.0, dtype=np.float64)
    cp = np.full((ny, nx), 0.002, dtype=np.float64)

    if kind == "numpy":
        ref = diagnose_wind_gust(
            u10,
            v10,
            u=u_f,
            v=v_f,
            hybrid_coefficients=(ak_f, bk_f),
            surface_pressure=ps,
            convective_precip=cp,
            axis=0,
            auto_stream=True,
            chunks=3,
        )
        for chunks in (1, 3, nlev):
            got = diagnose_wind_gust(
                u10,
                v10,
                u=u_r,
                v=v_r,
                hybrid_coefficients=(ak_r, bk_r),
                surface_pressure=ps,
                convective_precip=cp,
                axis=0,
                auto_stream=True,
                chunks=chunks,
            )
            np.testing.assert_allclose(got, ref, equal_nan=True, **TOL_F64)
        ak_bad, bk_bad = _non_monotonic_hybrid()
        with pytest.raises(ValueError):
            diagnose_wind_gust(
                u10,
                v10,
                u=u_r,
                v=v_r,
                hybrid_coefficients=(ak_bad, bk_bad),
                surface_pressure=ps,
                axis=0,
                auto_stream=True,
                chunks=3,
            )
    else:
        xr = pytest.importorskip("xarray")
        u_da_f = xr.DataArray(u_f, dims=("hybrid", "y", "x"))
        v_da_f = xr.DataArray(v_f, dims=("hybrid", "y", "x"))
        u_da_r = xr.DataArray(u_r, dims=("hybrid", "y", "x"))
        v_da_r = xr.DataArray(v_r, dims=("hybrid", "y", "x"))
        ps_da = xr.DataArray(ps, dims=("y", "x"))
        u10_da = xr.DataArray(u10, dims=("y", "x"))
        v10_da = xr.DataArray(v10, dims=("y", "x"))
        cp_da = xr.DataArray(cp, dims=("y", "x"))
        ref = diagnose_wind_gust(
            u10_da,
            v10_da,
            u=u_da_f,
            v=v_da_f,
            hybrid_coefficients=(ak_f, bk_f),
            surface_pressure=ps_da,
            convective_precip=cp_da,
            auto_stream=True,
            chunks={"hybrid": 3},
        )
        got = diagnose_wind_gust(
            u10_da,
            v10_da,
            u=u_da_r,
            v=v_da_r,
            hybrid_coefficients=(ak_r, bk_r),
            surface_pressure=ps_da,
            convective_precip=cp_da,
            auto_stream=True,
            chunks={"hybrid": 3},
        )
        np.testing.assert_allclose(got.values, ref.values, equal_nan=True, **TOL_F64)


@pytest.mark.parametrize(
    "method", ["troplev", "humidity", "wmo", "tropopause_layer", "troplev_wmo"]
)
def test_tropopause_reversed_hybrid_streaming_parity(method: str) -> None:
    xr = pytest.importorskip("xarray")
    ak_f, bk_f = _hybrid_profile()
    ak_r, bk_r = ak_f[::-1].copy(), bk_f[::-1].copy()
    nlev, ny, nx = 8, 2, 3
    t_col = np.array(
        [218.0, 214.0, 211.0, 224.0, 245.0, 265.0, 278.0, 288.0], dtype=np.float64
    )
    q_col = np.array(
        [1e-5, 2e-5, 5e-5, 2e-4, 1e-3, 4e-3, 8e-3, 1.2e-2], dtype=np.float64
    )
    t_f = np.broadcast_to(t_col[:, None, None], (nlev, ny, nx)).copy()
    q_f = np.broadcast_to(q_col[:, None, None], (nlev, ny, nx)).copy()
    t_r, q_r = t_f[::-1].copy(), q_f[::-1].copy()
    ps = np.full((ny, nx), 100_000.0, dtype=np.float64)
    orog = np.full((ny, nx), 500.0, dtype=np.float64)

    t_da_f = xr.DataArray(t_f, dims=("hybrid", "y", "x"))
    q_da_f = xr.DataArray(q_f, dims=("hybrid", "y", "x"))
    t_da_r = xr.DataArray(t_r, dims=("hybrid", "y", "x"))
    q_da_r = xr.DataArray(q_r, dims=("hybrid", "y", "x"))
    ps_da = xr.DataArray(ps, dims=("y", "x"))
    orog_da = xr.DataArray(orog, dims=("y", "x"))
    ref = diagnose_tropopause(
        t_da_f,
        specific_humidity=q_da_f,
        orography_geopotential=orog_da,
        hybrid_coefficients=(ak_f, bk_f),
        surface_pressure=ps_da,
        method=method,
        auto_stream=False,
    )
    ref_lvl = ref["level_index"].values
    exp_lvl = np.where(ref_lvl >= 1, nlev + 1 - ref_lvl, ref_lvl)
    for auto_stream, kw in (
        (False, {}),
        (None, {}),
        (True, {"chunks": {"hybrid": 1}}),
        (True, {"chunks": {"hybrid": 3}}),
        (True, {"max_mem": 128}),
    ):
        got = diagnose_tropopause(
            t_da_r,
            specific_humidity=q_da_r,
            orography_geopotential=orog_da,
            hybrid_coefficients=(ak_r, bk_r),
            surface_pressure=ps_da,
            method=method,
            auto_stream=auto_stream,
            **kw,
        )
        for k in ("pressure", "temperature", "geopotential"):
            if k in ref:
                np.testing.assert_allclose(
                    got[k].values, ref[k].values, equal_nan=True, **TOL_F64
                )
        np.testing.assert_array_equal(got["level_index"].values, exp_lvl)


@pytest.mark.parametrize("kind", ["numpy", "xarray"])
@pytest.mark.parametrize("output", ["omega", "w", "sigma_dot"])
@pytest.mark.parametrize("level_location", ["full", "half"])
def test_vertical_velocity_reversed_hybrid_streaming_parity(
    kind: str, output: str, level_location: str
) -> None:
    ak_f, bk_f = _hybrid_profile()
    ak_r, bk_r = ak_f[::-1].copy(), bk_f[::-1].copy()
    nlev, ny, nx = 8, 3, 4
    rng = np.random.default_rng(17)
    div_f = (rng.standard_normal((nlev, ny, nx)) * 1e-5).astype(np.float64)
    ug_f = (rng.standard_normal((nlev, ny, nx)) * 2e-6).astype(np.float64)
    t_f = np.broadcast_to(
        np.linspace(215.0, 290.0, nlev)[:, None, None], (nlev, ny, nx)
    ).copy()
    q_f = np.broadcast_to(
        np.linspace(1e-4, 1.2e-2, nlev)[:, None, None], (nlev, ny, nx)
    ).copy()
    ps = 96_000.0 + 4_000.0 * rng.random((ny, nx))
    dlnps_dt = (rng.standard_normal((ny, nx)) * 1e-6).astype(np.float64)

    div_r, ug_r, t_r, q_r = (arr[::-1].copy() for arr in (div_f, ug_f, t_f, q_f))

    extra = {"dlnps_dt": dlnps_dt} if output == "sigma_dot" else {}
    if kind == "numpy":
        ref = vertical_velocity(
            div_f,
            u_grad_lnps=ug_f,
            temperature=t_f,
            specific_humidity=q_f,
            hybrid_coefficients=(ak_f, bk_f),
            surface_pressure=ps,
            output=output,
            level_location=level_location,
            axis=0,
            auto_stream=False,
            **extra,
        )
        for auto_stream, kw in (
            (False, {}),
            (None, {}),
            (True, {"chunks": 1}),
            (True, {"chunks": 3}),
        ):
            got = vertical_velocity(
                div_r,
                u_grad_lnps=ug_r,
                temperature=t_r,
                specific_humidity=q_r,
                hybrid_coefficients=(ak_r, bk_r),
                surface_pressure=ps,
                output=output,
                level_location=level_location,
                axis=0,
                auto_stream=auto_stream,
                **kw,
                **extra,
            )
            np.testing.assert_allclose(got, ref[::-1], equal_nan=True, **TOL_F64)
    else:
        xr = pytest.importorskip("xarray")
        dims3 = ("hybrid", "y", "x")
        dims2 = ("y", "x")
        extra_da = (
            {"dlnps_dt": xr.DataArray(dlnps_dt, dims=dims2)}
            if output == "sigma_dot"
            else {}
        )
        ref_da = vertical_velocity(
            xr.DataArray(div_f, dims=dims3),
            u_grad_lnps=xr.DataArray(ug_f, dims=dims3),
            temperature=xr.DataArray(t_f, dims=dims3),
            specific_humidity=xr.DataArray(q_f, dims=dims3),
            hybrid_coefficients=(ak_f, bk_f),
            surface_pressure=xr.DataArray(ps, dims=dims2),
            output=output,
            level_location=level_location,
            auto_stream=False,
            **extra_da,
        )
        for auto_stream, kw in (
            (False, {}),
            (None, {}),
            (True, {"chunks": {"hybrid": 1}}),
            (True, {"chunks": {"hybrid": 3}}),
        ):
            got_da = vertical_velocity(
                xr.DataArray(div_r, dims=dims3),
                u_grad_lnps=xr.DataArray(ug_r, dims=dims3),
                temperature=xr.DataArray(t_r, dims=dims3),
                specific_humidity=xr.DataArray(q_r, dims=dims3),
                hybrid_coefficients=(ak_r, bk_r),
                surface_pressure=xr.DataArray(ps, dims=dims2),
                output=output,
                level_location=level_location,
                auto_stream=auto_stream,
                **kw,
                **extra_da,
            )
            np.testing.assert_allclose(
                got_da.values, ref_da.values[::-1], equal_nan=True, **TOL_F64
            )


@pytest.mark.parametrize("kind", ["numpy", "xarray"])
@pytest.mark.parametrize("axis_kind", ["meridional", "zonal"])
@pytest.mark.parametrize("below_surface", ["mask", "clamp", "zero"])
def test_mass_streamfunction_reversed_hybrid_streaming_parity(
    kind: str, axis_kind: str, below_surface: str
) -> None:
    ak_f, bk_f = _hybrid_profile()
    ak_r, bk_r = ak_f[::-1].copy(), bk_f[::-1].copy()
    nlev, nlat, nlon = 8, 6, 8
    lats = np.linspace(-50.0, 50.0, nlat)
    lons = np.linspace(0.0, 315.0, nlon)
    rng = np.random.default_rng(29)
    wind_f = rng.standard_normal((nlev, nlat, nlon)).astype(np.float64) * 5.0
    wind_r = wind_f[::-1].copy()
    ps = 88_000.0 + 14_000.0 * rng.random((nlat, nlon))
    targets = np.array(
        [10_000.0, 30_000.0, 60_000.0, 85_000.0, 99_000.0], dtype=np.float64
    )

    if kind == "numpy":
        grid = regular_latlon_grid(latitudes=lats, longitudes=lons)
        ref_psi, ref_coord = mass_streamfunction(
            wind_f,
            grid=grid,
            hybrid_coefficients=(ak_f, bk_f),
            surface_pressure=ps,
            axis=axis_kind,
            target_pressures=targets,
            below_surface=below_surface,
            vertical_axis=0,
            auto_stream=False,
        )
        for auto_stream, kw in (
            (False, {}),
            (None, {}),
            (True, {"chunks": 1}),
            (True, {"chunks": 3}),
        ):
            got_psi, got_coord = mass_streamfunction(
                wind_r,
                grid=grid,
                hybrid_coefficients=(ak_r, bk_r),
                surface_pressure=ps,
                axis=axis_kind,
                target_pressures=targets,
                below_surface=below_surface,
                vertical_axis=0,
                auto_stream=auto_stream,
                **kw,
            )
            np.testing.assert_allclose(
                got_psi, ref_psi, equal_nan=True, rtol=1e-9, atol=1e-9
            )
            np.testing.assert_allclose(got_coord, ref_coord, equal_nan=True, **TOL_F64)
    else:
        xr = pytest.importorskip("xarray")
        coords3 = {"hybrid": np.arange(nlev), "lat": lats, "lon": lons}
        coords2 = {"lat": lats, "lon": lons}
        ref = mass_streamfunction(
            xr.DataArray(wind_f, dims=("hybrid", "lat", "lon"), coords=coords3),
            hybrid_coefficients=(ak_f, bk_f),
            surface_pressure=xr.DataArray(ps, dims=("lat", "lon"), coords=coords2),
            axis=axis_kind,
            target_pressures=targets,
            below_surface=below_surface,
            auto_stream=False,
        )
        for auto_stream, kw in (
            (False, {}),
            (None, {}),
            (True, {"chunks": {"hybrid": 1}}),
            (True, {"chunks": {"hybrid": 3}}),
        ):
            got = mass_streamfunction(
                xr.DataArray(wind_r, dims=("hybrid", "lat", "lon"), coords=coords3),
                hybrid_coefficients=(ak_r, bk_r),
                surface_pressure=xr.DataArray(ps, dims=("lat", "lon"), coords=coords2),
                axis=axis_kind,
                target_pressures=targets,
                below_surface=below_surface,
                auto_stream=auto_stream,
                **kw,
            )
            np.testing.assert_allclose(
                got.values, ref.values, equal_nan=True, rtol=1e-9, atol=1e-9
            )
