"""Parity tests for bottom-to-top (reversed) hybrid levels in mass_streamfunction and vertical_velocity."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
import xarray as xr

import fullpos as fp
from fullpos import mass_streamfunction, regular_latlon_grid, vertical_velocity
from fullpos._vertical.vertical_velocity import _single_pass_stream_supported

try:
    from fullpos import _fullpos_rs  # noqa: F401

    _HAS_NATIVE = True
except Exception:  # pragma: no cover
    _HAS_NATIVE = False

pytestmark = pytest.mark.skipif(not _HAS_NATIVE, reason="native extension unavailable")


def _sample_hybrid_grid(nlev: int = 12) -> tuple[np.ndarray, np.ndarray]:
    eta = np.linspace(0.0, 1.0, nlev + 1)
    bk = np.where(eta <= 0.25, 0.0, np.maximum((eta - 0.25) / 0.75, 0.0) ** 1.5)
    bk[0] = 0.0
    bk[-1] = 1.0
    ak = np.maximum(100_000.0 * (eta - bk), 0.0)
    ak[0] = 0.0
    ak[-1] = 0.0
    return ak, bk


@pytest.mark.parametrize("use_xarray", [False, True])
@pytest.mark.parametrize("stream_mode", ["monolithic", "streaming"])
@pytest.mark.parametrize("axis_kind", ["meridional", "zonal"])
def test_mass_streamfunction_reversed_hybrid_matches_top_down(
    use_xarray: bool,
    stream_mode: str,
    axis_kind: str,
) -> None:
    rng = np.random.default_rng(42)
    grid = regular_latlon_grid(resolution=30.0)
    nlev = 12
    n_time = 2
    ak, bk = _sample_hybrid_grid(nlev)
    ak_rev = ak[::-1].copy()
    bk_rev = bk[::-1].copy()

    wind_td = rng.normal(0.5, 3.0, size=(n_time, nlev, grid.nlat, grid.nlon))
    wind_bu = wind_td[:, ::-1, :, :].copy()
    ps = rng.uniform(75_000.0, 102_000.0, size=(n_time, grid.nlat, grid.nlon))
    bw = rng.normal(0.0, 0.3, size=(n_time, grid.nlat, grid.nlon))
    targets = np.array([20_000.0, 50_000.0, 85_000.0], dtype=np.float64)

    auto_stream = stream_mode == "streaming"
    chunks: Any = ({"hybrid": 4} if use_xarray else 4) if auto_stream else None

    if use_xarray:
        coords_td = {
            "time": np.arange(n_time),
            "hybrid": np.arange(1, nlev + 1),
            "latitude": np.linspace(90.0, -90.0, grid.nlat),
            "longitude": np.linspace(0.0, 360.0, grid.nlon, endpoint=False),
        }
        coords_bu = dict(coords_td, hybrid=np.arange(nlev, 0, -1))
        w_td_in: Any = xr.DataArray(
            wind_td, dims=("time", "hybrid", "latitude", "longitude"), coords=coords_td
        )
        w_bu_in: Any = xr.DataArray(
            wind_bu, dims=("time", "hybrid", "latitude", "longitude"), coords=coords_bu
        )
        ps_in: Any = xr.DataArray(ps, dims=("time", "latitude", "longitude"))
        bw_in: Any = xr.DataArray(bw, dims=("time", "latitude", "longitude"))
        ref = mass_streamfunction(
            w_td_in,
            grid=grid,
            axis=axis_kind,
            hybrid_coefficients=(ak, bk),
            surface_pressure=ps_in,
            target_pressures=targets,
            barotropic_wind=bw_in,
            auto_stream=False,
        )
        got = mass_streamfunction(
            w_bu_in,
            grid=grid,
            axis=axis_kind,
            hybrid_coefficients=(ak_rev, bk_rev),
            surface_pressure=ps_in,
            target_pressures=targets,
            barotropic_wind=bw_in,
            chunks=chunks,
            auto_stream=auto_stream,
        )
        np.testing.assert_allclose(
            got.values, ref.values, rtol=1e-12, atol=1e-12, equal_nan=True
        )
        np.testing.assert_allclose(
            got.coords["pressure"].values, ref.coords["pressure"].values
        )
    else:
        ref_psi, ref_ax = mass_streamfunction(
            wind_td,
            grid=grid,
            axis=axis_kind,
            hybrid_coefficients=(ak, bk),
            surface_pressure=ps,
            target_pressures=targets,
            barotropic_wind=bw,
            vertical_axis=1,
            auto_stream=False,
        )
        got_psi, got_ax = mass_streamfunction(
            wind_bu,
            grid=grid,
            axis=axis_kind,
            hybrid_coefficients=(ak_rev, bk_rev),
            surface_pressure=ps,
            target_pressures=targets,
            barotropic_wind=bw,
            vertical_axis=1,
            chunks=chunks,
            auto_stream=auto_stream,
        )
        np.testing.assert_allclose(
            got_psi, ref_psi, rtol=1e-12, atol=1e-12, equal_nan=True
        )
        np.testing.assert_allclose(got_ax, ref_ax, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("use_xarray", [False, True])
@pytest.mark.parametrize("stream_mode", ["monolithic", "streaming", "budget"])
@pytest.mark.parametrize("output", ["omega", "w", "sigma_dot"])
@pytest.mark.parametrize("level_location", ["full", "half"])
def test_vertical_velocity_reversed_hybrid_matches_top_down(
    use_xarray: bool,
    stream_mode: str,
    output: str,
    level_location: str,
) -> None:
    rng = np.random.default_rng(123)
    nlev = 12
    shape_h = (3, 4)
    ak, bk = _sample_hybrid_grid(nlev)
    ak_rev = ak[::-1].copy()
    bk_rev = bk[::-1].copy()

    div_td = rng.normal(0.0, 2.0e-5, size=(2, nlev, *shape_h))
    ug_td = rng.normal(0.0, 1.0e-5, size=(2, nlev, *shape_h))
    t_td = rng.uniform(220.0, 290.0, size=(2, nlev, *shape_h))
    q_td = rng.uniform(0.0, 0.015, size=(2, nlev, *shape_h))
    ps = rng.uniform(75_000.0, 102_000.0, size=(2, *shape_h))
    dt = rng.normal(0.0, 1.0e-6, size=(2, *shape_h))

    div_bu = div_td[:, ::-1, ...].copy()
    ug_bu = ug_td[:, ::-1, ...].copy()
    t_bu = t_td[:, ::-1, ...].copy()
    q_bu = q_td[:, ::-1, ...].copy()

    if use_xarray:
        dims = ("time", "hybrid", "lat", "lon")
        sdims = ("time", "lat", "lon")
        coords_td = {"time": [0, 1], "hybrid": np.arange(1, nlev + 1)}
        coords_bu = {"time": [0, 1], "hybrid": np.arange(nlev, 0, -1)}
        div_td_in: Any = xr.DataArray(div_td, dims=dims, coords=coords_td)
        ug_td_in: Any = xr.DataArray(ug_td, dims=dims, coords=coords_td)
        t_td_in: Any = xr.DataArray(t_td, dims=dims, coords=coords_td)
        q_td_in: Any = xr.DataArray(q_td, dims=dims, coords=coords_td)
        div_bu_in: Any = xr.DataArray(div_bu, dims=dims, coords=coords_bu)
        ug_bu_in: Any = xr.DataArray(ug_bu, dims=dims, coords=coords_bu)
        t_bu_in: Any = xr.DataArray(t_bu, dims=dims, coords=coords_bu)
        q_bu_in: Any = xr.DataArray(q_bu, dims=dims, coords=coords_bu)
        ps_in: Any = xr.DataArray(ps, dims=sdims)
        dt_in: Any = xr.DataArray(dt, dims=sdims)
        loc_kw: dict[str, Any] = {"vertical_dim": "hybrid"}
        chunks: Any = {"hybrid": 4} if stream_mode == "streaming" else None
    else:
        div_td_in, ug_td_in, t_td_in, q_td_in = div_td, ug_td, t_td, q_td
        div_bu_in, ug_bu_in, t_bu_in, q_bu_in = div_bu, ug_bu, t_bu, q_bu
        ps_in, dt_in = ps, dt
        loc_kw = {"axis": 1}
        chunks = 4 if stream_mode == "streaming" else None

    ref = vertical_velocity(
        div_td_in,
        u_grad_lnps=ug_td_in,
        dlnps_dt=dt_in,
        temperature=t_td_in,
        specific_humidity=q_td_in,
        hybrid_coefficients=(ak, bk),
        surface_pressure=ps_in,
        output=output,
        level_location=level_location,
        auto_stream=False,
        **loc_kw,
    )

    call_kw: dict[str, Any] = dict(
        u_grad_lnps=ug_bu_in,
        dlnps_dt=dt_in,
        temperature=t_bu_in,
        specific_humidity=q_bu_in,
        hybrid_coefficients=(ak_rev, bk_rev),
        surface_pressure=ps_in,
        output=output,
        level_location=level_location,
        chunks=chunks,
        auto_stream=(
            True
            if stream_mode == "streaming"
            else (None if stream_mode == "budget" else False)
        ),
        **loc_kw,
    )
    if stream_mode == "budget":
        with fp.resource_budget(max_mem="4KiB"):
            got = vertical_velocity(div_bu_in, **call_kw)
    else:
        got = vertical_velocity(div_bu_in, **call_kw)

    expected_nlev = nlev + (1 if level_location == "half" else 0)
    assert np.asarray(got).shape[1] == expected_nlev
    np.testing.assert_allclose(
        np.flip(np.asarray(got), axis=1),
        np.asarray(ref),
        rtol=1e-12,
        atol=1e-12,
        equal_nan=True,
    )
    if use_xarray and level_location == "full":
        np.testing.assert_array_equal(
            got.coords["hybrid"].values, np.arange(nlev, 0, -1)
        )


@pytest.mark.parametrize("use_xarray", [False, True])
@pytest.mark.parametrize("auto_stream", [False, True])
def test_vertical_velocity_reversed_hybrid_from_uv_fused_grad_lnps(
    use_xarray: bool,
    auto_stream: bool,
) -> None:
    rng = np.random.default_rng(77)
    grid = regular_latlon_grid(resolution=30.0)
    nlev = 10
    ak, bk = _sample_hybrid_grid(nlev)
    ak_rev = ak[::-1].copy()
    bk_rev = bk[::-1].copy()

    u_td = rng.normal(0.0, 5.0, size=(nlev, grid.nlat, grid.nlon))
    v_td = rng.normal(0.0, 5.0, size=(nlev, grid.nlat, grid.nlon))
    u_bu = u_td[::-1, ...].copy()
    v_bu = v_td[::-1, ...].copy()
    ps = 100_000.0 + rng.normal(0.0, 1_500.0, size=(grid.nlat, grid.nlon))

    if use_xarray:
        dims = ("hybrid", "latitude", "longitude")
        sdims = ("latitude", "longitude")
        u_td_in: Any = xr.DataArray(u_td, dims=dims)
        v_td_in: Any = xr.DataArray(v_td, dims=dims)
        u_bu_in: Any = xr.DataArray(u_bu, dims=dims)
        v_bu_in: Any = xr.DataArray(v_bu, dims=dims)
        ps_in: Any = xr.DataArray(ps, dims=sdims)
        loc_kw: dict[str, Any] = {"vertical_dim": "hybrid"}
    else:
        u_td_in, v_td_in, u_bu_in, v_bu_in, ps_in = u_td, v_td, u_bu, v_bu, ps
        loc_kw = {"axis": 0}

    ref = vertical_velocity(
        u=u_td_in,
        v=v_td_in,
        grid=grid,
        hybrid_coefficients=(ak, bk),
        surface_pressure=ps_in,
        output="omega",
        level_location="half",
        auto_stream=False,
        **loc_kw,
    )
    got = vertical_velocity(
        u=u_bu_in,
        v=v_bu_in,
        grid=grid,
        hybrid_coefficients=(ak_rev, bk_rev),
        surface_pressure=ps_in,
        output="omega",
        level_location="half",
        auto_stream=auto_stream,
        **loc_kw,
    )
    np.testing.assert_allclose(
        np.flip(np.asarray(got), axis=0),
        np.asarray(ref),
        rtol=1e-12,
        atol=1e-12,
    )


def test_single_pass_stream_supported_allows_reversed_hybrid() -> None:
    assert _single_pass_stream_supported(output="omega", dlnps_dt=None, p_1d=None)
    assert _single_pass_stream_supported(
        output="omega", dlnps_dt=None, p_1d=None, hybrid_reversed=True
    )


def test_conflicting_surface_pressure_columns_raise_value_error() -> None:
    nlev = 6
    ak_mix = np.linspace(20_000.0, 0.0, nlev + 1)
    bk_mix = np.linspace(0.0, 0.5, nlev + 1)
    grid = regular_latlon_grid(resolution=60.0)
    ps_bad = np.full((grid.nlat, grid.nlon), 10_000.0)
    ps_bad[0, 0] = 90_000.0
    wind = np.ones((nlev, grid.nlat, grid.nlon), dtype=np.float64)
    targets = np.array([25_000.0, 50_000.0], dtype=np.float64)

    with pytest.raises(ValueError, match="across columns"):
        mass_streamfunction(
            wind,
            grid=grid,
            hybrid_coefficients=(ak_mix, bk_mix),
            surface_pressure=ps_bad,
            target_pressures=targets,
            vertical_axis=0,
        )

    with pytest.raises(ValueError, match="across columns"):
        vertical_velocity(
            wind,
            hybrid_coefficients=(ak_mix, bk_mix),
            surface_pressure=ps_bad,
            axis=0,
        )


def test_lazy_dask_surface_pressure_not_eagerly_probed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dask = pytest.importorskip("dask")
    da = pytest.importorskip("dask.array")
    import fullpos._vertical._level_order as level_order_mod
    import fullpos._vertical.mass_streamfunction as msf_mod
    import fullpos._vertical.vertical_velocity as vv_mod

    rng = np.random.default_rng(11)
    grid = regular_latlon_grid(resolution=45.0)
    nlev = 8
    ak, bk = _sample_hybrid_grid(nlev)
    ak_rev = ak[::-1].copy()
    bk_rev = bk[::-1].copy()

    w_np = rng.normal(0.0, 2.0, size=(nlev, grid.nlat, grid.nlon))
    ps_np = rng.uniform(80_000.0, 101_000.0, size=(grid.nlat, grid.nlon))
    targets = np.array([25_000.0, 60_000.0], dtype=np.float64)

    ps_calls = [0]
    probe_events: list[tuple[Any, int]] = []
    orig_hybrid_rev = level_order_mod.hybrid_levels_reversed

    def _spy_hybrid_rev(ak_arg: Any, bk_arg: Any, ps_arg: Any = None) -> bool:
        probe_events.append((ps_arg, ps_calls[0]))
        return orig_hybrid_rev(ak_arg, bk_arg, ps_arg)

    monkeypatch.setattr(msf_mod, "hybrid_levels_reversed", _spy_hybrid_rev)
    monkeypatch.setattr(vv_mod, "hybrid_levels_reversed", _spy_hybrid_rev)

    def _make_lazy_ps_raw() -> Any:
        @dask.delayed
        def _load_ps() -> np.ndarray:
            ps_calls[0] += 1
            return ps_np

        return da.from_delayed(_load_ps(), shape=ps_np.shape, dtype=ps_np.dtype)

    w_lazy = xr.DataArray(
        da.from_array(w_np[::-1].copy(), chunks=(4, grid.nlat, grid.nlon)),
        dims=("hybrid", "latitude", "longitude"),
    )

    ref_msf = mass_streamfunction(
        xr.DataArray(w_np, dims=("hybrid", "latitude", "longitude")),
        grid=grid,
        hybrid_coefficients=(ak, bk),
        surface_pressure=xr.DataArray(ps_np, dims=("latitude", "longitude")),
        target_pressures=targets,
    )
    # 1. mass_streamfunction with DataArray(dask) surface_pressure
    ps_calls[0] = 0
    probe_events.clear()
    ps_lazy_da = xr.DataArray(_make_lazy_ps_raw(), dims=("latitude", "longitude"))
    got_msf = mass_streamfunction(
        w_lazy,
        grid=grid,
        hybrid_coefficients=(ak_rev, bk_rev),
        surface_pressure=ps_lazy_da,
        target_pressures=targets,
    )
    assert len(probe_events) == 1
    assert probe_events[0] == (None, 0)
    np.testing.assert_allclose(
        got_msf.values, ref_msf.values, rtol=1e-12, atol=1e-12, equal_nan=True
    )

    # 2. mass_streamfunction with raw dask.array surface_pressure
    ps_calls[0] = 0
    probe_events.clear()
    got_msf_raw = mass_streamfunction(
        w_lazy,
        grid=grid,
        hybrid_coefficients=(ak_rev, bk_rev),
        surface_pressure=_make_lazy_ps_raw(),
        target_pressures=targets,
    )
    assert len(probe_events) == 1
    assert probe_events[0] == (None, 0)
    np.testing.assert_allclose(
        got_msf_raw.values, ref_msf.values, rtol=1e-12, atol=1e-12, equal_nan=True
    )

    ref_vv = vertical_velocity(
        xr.DataArray(w_np, dims=("hybrid", "latitude", "longitude")),
        hybrid_coefficients=(ak, bk),
        surface_pressure=xr.DataArray(ps_np, dims=("latitude", "longitude")),
        vertical_dim="hybrid",
    )
    # 3. vertical_velocity with DataArray(dask) surface_pressure
    ps_calls[0] = 0
    probe_events.clear()
    ps_lazy_da2 = xr.DataArray(_make_lazy_ps_raw(), dims=("latitude", "longitude"))
    got_vv = vertical_velocity(
        w_lazy,
        hybrid_coefficients=(ak_rev, bk_rev),
        surface_pressure=ps_lazy_da2,
        vertical_dim="hybrid",
    )
    assert len(probe_events) == 1
    assert probe_events[0] == (None, 0)
    np.testing.assert_allclose(
        np.flip(got_vv.values, axis=0), ref_vv.values, rtol=1e-12, atol=1e-12
    )

    # 4. vertical_velocity with raw dask.array surface_pressure
    ps_calls[0] = 0
    probe_events.clear()
    got_vv_raw = vertical_velocity(
        w_lazy,
        hybrid_coefficients=(ak_rev, bk_rev),
        surface_pressure=_make_lazy_ps_raw(),
        vertical_dim="hybrid",
    )
    assert len(probe_events) == 1
    assert probe_events[0] == (None, 0)
    np.testing.assert_allclose(
        np.flip(got_vv_raw.values, axis=0), ref_vv.values, rtol=1e-12, atol=1e-12
    )

    # 5. NumPy _stream_vertical_velocity with DataArray(dask) and raw dask.array surface_pressure
    for ps_input in (
        xr.DataArray(_make_lazy_ps_raw(), dims=("latitude", "longitude")),
        _make_lazy_ps_raw(),
    ):
        ps_calls[0] = 0
        probe_events.clear()
        stream_res = vv_mod._stream_vertical_velocity(
            div=w_np[::-1].copy(),
            u=None,
            v=None,
            grid_obj=None,
            ntrunc=None,
            u_grad_lnps=None,
            dlnps_dt=None,
            temperature=None,
            specific_humidity=None,
            pressure=None,
            half_pressures=None,
            hybrid_coefficients=(ak_rev, bk_rev),
            surface_pressure=ps_input,
            output="omega",
            level_location="full",
            skipna=False,
            norm_axis=0,
            work_dtype=np.dtype(np.float64),
            v_chunk_explicit=4,
            constants=None,
        )
        assert stream_res is not None
        assert len(probe_events) == 1
        assert probe_events[0] == (None, 0)
        np.testing.assert_allclose(
            np.flip(stream_res, axis=0), ref_vv.values, rtol=1e-12, atol=1e-12
        )


@pytest.mark.parametrize("nlev", [1, 8])
@pytest.mark.parametrize("skipna", [False, True])
@pytest.mark.parametrize("output", ["omega", "w", "sigma_dot"])
@pytest.mark.parametrize("level_location", ["full", "half"])
def test_vertical_velocity_reversed_hybrid_edge_cases_f64_parity(
    nlev: int,
    skipna: bool,
    output: str,
    level_location: str,
) -> None:
    rng = np.random.default_rng(314)
    ak, bk = _sample_hybrid_grid(nlev)
    ak_rev = ak[::-1].copy()
    bk_rev = bk[::-1].copy()

    # Test n_inner == 1 flat layout (axis=-1) with optional NaN layers and dlnps_dt=None
    ncol = 6
    div_td = rng.normal(0.0, 2.0e-5, size=(ncol, nlev))
    ug_td = rng.normal(0.0, 1.0e-5, size=(ncol, nlev))
    t_td = rng.uniform(220.0, 290.0, size=(ncol, nlev))
    q_td = rng.uniform(0.0, 0.015, size=(ncol, nlev))
    ps = rng.uniform(75_000.0, 102_000.0, size=(ncol,))

    if skipna and nlev > 2:
        div_td[1, 1] = np.nan
        t_td[2, 2] = np.nan
        q_td[2, 2] = np.nan

    ref = vertical_velocity(
        div_td,
        u_grad_lnps=ug_td,
        dlnps_dt=None,
        temperature=t_td,
        specific_humidity=q_td,
        hybrid_coefficients=(ak, bk),
        surface_pressure=ps,
        output=output,
        level_location=level_location,
        skipna=skipna,
        axis=-1,
        auto_stream=False,
    )
    got = vertical_velocity(
        div_td[:, ::-1].copy(),
        u_grad_lnps=ug_td[:, ::-1].copy(),
        dlnps_dt=None,
        temperature=t_td[:, ::-1].copy(),
        specific_humidity=q_td[:, ::-1].copy(),
        hybrid_coefficients=(ak_rev, bk_rev),
        surface_pressure=ps,
        output=output,
        level_location=level_location,
        skipna=skipna,
        axis=-1,
        auto_stream=False,
    )
    np.testing.assert_allclose(
        np.flip(got, axis=-1),
        ref,
        rtol=1e-11,
        atol=1e-12,
        equal_nan=True,
    )


@pytest.mark.parametrize("use_xarray", [False, True])
def test_reversed_hybrid_float32_parity_vvel_and_msf(use_xarray: bool) -> None:
    rng = np.random.default_rng(271)
    grid = regular_latlon_grid(resolution=30.0)
    nlev = 10
    ak, bk = _sample_hybrid_grid(nlev)
    ak_rev = ak[::-1].copy()
    bk_rev = bk[::-1].copy()

    div_td = rng.normal(0.0, 2.0e-5, size=(nlev, grid.nlat, grid.nlon)).astype(
        np.float32
    )
    ug_td = rng.normal(0.0, 1.0e-5, size=(nlev, grid.nlat, grid.nlon)).astype(
        np.float32
    )
    t_td = rng.uniform(220.0, 290.0, size=(nlev, grid.nlat, grid.nlon)).astype(
        np.float32
    )
    wind_td = rng.normal(0.5, 3.0, size=(nlev, grid.nlat, grid.nlon)).astype(np.float32)
    ps = rng.uniform(78_000.0, 102_000.0, size=(grid.nlat, grid.nlon))
    targets = np.array([20_000.0, 50_000.0, 85_000.0], dtype=np.float64)

    if use_xarray:
        dims = ("hybrid", "latitude", "longitude")
        sdims = ("latitude", "longitude")
        div_td_in: Any = xr.DataArray(div_td, dims=dims)
        ug_td_in: Any = xr.DataArray(ug_td, dims=dims)
        t_td_in: Any = xr.DataArray(t_td, dims=dims)
        div_bu_in: Any = xr.DataArray(div_td[::-1].copy(), dims=dims)
        ug_bu_in: Any = xr.DataArray(ug_td[::-1].copy(), dims=dims)
        t_bu_in: Any = xr.DataArray(t_td[::-1].copy(), dims=dims)
        w_td_in: Any = xr.DataArray(wind_td, dims=dims)
        w_bu_in: Any = xr.DataArray(wind_td[::-1].copy(), dims=dims)
        ps_in: Any = xr.DataArray(ps, dims=sdims)
        vv_kw: dict[str, Any] = {"vertical_dim": "hybrid"}
        msf_kw: dict[str, Any] = {}
    else:
        div_td_in, ug_td_in, t_td_in = div_td, ug_td, t_td
        div_bu_in = div_td[::-1].copy()
        ug_bu_in = ug_td[::-1].copy()
        t_bu_in = t_td[::-1].copy()
        w_td_in = wind_td
        w_bu_in = wind_td[::-1].copy()
        ps_in = ps
        vv_kw = {"axis": 0}
        msf_kw = {"vertical_axis": 0}

    for loc in ("full", "half"):
        ref_vv = vertical_velocity(
            div_td_in,
            u_grad_lnps=ug_td_in,
            temperature=t_td_in,
            hybrid_coefficients=(ak, bk),
            surface_pressure=ps_in,
            output="w",
            level_location=loc,
            auto_stream=False,
            **vv_kw,
        )
        got_vv = vertical_velocity(
            div_bu_in,
            u_grad_lnps=ug_bu_in,
            temperature=t_bu_in,
            hybrid_coefficients=(ak_rev, bk_rev),
            surface_pressure=ps_in,
            output="w",
            level_location=loc,
            auto_stream=False,
            **vv_kw,
        )
        assert np.asarray(got_vv).dtype == np.float32
        np.testing.assert_allclose(
            np.flip(np.asarray(got_vv), axis=0),
            np.asarray(ref_vv),
            rtol=1e-6,
            atol=1e-6,
            equal_nan=True,
        )

    ref_msf = mass_streamfunction(
        w_td_in,
        grid=grid,
        hybrid_coefficients=(ak, bk),
        surface_pressure=ps_in,
        target_pressures=targets,
        auto_stream=False,
        **msf_kw,
    )
    got_msf = mass_streamfunction(
        w_bu_in,
        grid=grid,
        hybrid_coefficients=(ak_rev, bk_rev),
        surface_pressure=ps_in,
        target_pressures=targets,
        auto_stream=False,
        **msf_kw,
    )
    ref_vals = ref_msf.values if use_xarray else ref_msf[0]
    got_vals = got_msf.values if use_xarray else got_msf[0]
    np.testing.assert_allclose(
        got_vals, ref_vals, rtol=1e-11, atol=1e-12, equal_nan=True
    )


@pytest.mark.parametrize("use_xarray", [False, True])
@pytest.mark.parametrize("level_location", ["full", "half"])
def test_vertical_velocity_reversed_hybrid_fused_uv_monolithic_zero_copy(
    use_xarray: bool,
    level_location: str,
) -> None:
    rng = np.random.default_rng(99)
    grid = regular_latlon_grid(resolution=30.0)
    nlev = 10
    ak, bk = _sample_hybrid_grid(nlev)
    ak_rev = ak[::-1].copy()
    bk_rev = bk[::-1].copy()

    div_td = rng.normal(0.0, 2.0e-5, size=(nlev, grid.nlat, grid.nlon))
    u_td = rng.normal(0.0, 5.0, size=(nlev, grid.nlat, grid.nlon))
    v_td = rng.normal(0.0, 5.0, size=(nlev, grid.nlat, grid.nlon))
    t_td = rng.uniform(220.0, 290.0, size=(nlev, grid.nlat, grid.nlon))
    ps = 100_000.0 + rng.normal(0.0, 1_500.0, size=(grid.nlat, grid.nlon))

    if use_xarray:
        dims = ("hybrid", "latitude", "longitude")
        sdims = ("latitude", "longitude")
        div_td_in: Any = xr.DataArray(div_td, dims=dims)
        u_td_in: Any = xr.DataArray(u_td, dims=dims)
        v_td_in: Any = xr.DataArray(v_td, dims=dims)
        t_td_in: Any = xr.DataArray(t_td, dims=dims)
        div_bu_in: Any = xr.DataArray(div_td[::-1].copy(), dims=dims)
        u_bu_in: Any = xr.DataArray(u_td[::-1].copy(), dims=dims)
        v_bu_in: Any = xr.DataArray(v_td[::-1].copy(), dims=dims)
        t_bu_in: Any = xr.DataArray(t_td[::-1].copy(), dims=dims)
        ps_in: Any = xr.DataArray(ps, dims=sdims)
        loc_kw: dict[str, Any] = {"vertical_dim": "hybrid"}
    else:
        div_td_in, u_td_in, v_td_in, t_td_in = div_td, u_td, v_td, t_td
        div_bu_in = div_td[::-1].copy()
        u_bu_in = u_td[::-1].copy()
        v_bu_in = v_td[::-1].copy()
        t_bu_in = t_td[::-1].copy()
        ps_in = ps
        loc_kw = {"axis": 0}

    ref = vertical_velocity(
        div_td_in,
        u=u_td_in,
        v=v_td_in,
        grid=grid,
        temperature=t_td_in,
        hybrid_coefficients=(ak, bk),
        surface_pressure=ps_in,
        output="w",
        level_location=level_location,
        auto_stream=False,
        **loc_kw,
    )
    got = vertical_velocity(
        div_bu_in,
        u=u_bu_in,
        v=v_bu_in,
        grid=grid,
        temperature=t_bu_in,
        hybrid_coefficients=(ak_rev, bk_rev),
        surface_pressure=ps_in,
        output="w",
        level_location=level_location,
        auto_stream=False,
        **loc_kw,
    )
    np.testing.assert_allclose(
        np.flip(np.asarray(got), axis=0),
        np.asarray(ref),
        rtol=1e-11,
        atol=1e-12,
        equal_nan=True,
    )


def test_reversed_hybrid_monolithic_zero_copy_no_python_3d_flip(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify monolithic reversed-hybrid paths forward original arrays zero-copy to Rust."""
    import fullpos._vertical.mass_streamfunction as msf_mod
    import fullpos._vertical.vertical_velocity as vv_mod

    rng = np.random.default_rng(55)
    grid = regular_latlon_grid(resolution=30.0)
    nlev = 12
    ak, bk = _sample_hybrid_grid(nlev)
    ak_rev = ak[::-1].copy()
    bk_rev = bk[::-1].copy()

    div_bu = np.ascontiguousarray(
        rng.normal(0.0, 2.0e-5, size=(nlev, grid.nlat, grid.nlon))
    )
    ug_bu = np.ascontiguousarray(
        rng.normal(0.0, 1.0e-5, size=(nlev, grid.nlat, grid.nlon))
    )
    t_bu = np.ascontiguousarray(
        rng.uniform(220.0, 290.0, size=(nlev, grid.nlat, grid.nlon))
    )
    q_bu = np.ascontiguousarray(
        rng.uniform(0.0, 0.015, size=(nlev, grid.nlat, grid.nlon))
    )
    wind_bu = np.ascontiguousarray(
        rng.normal(0.5, 3.0, size=(nlev, grid.nlat, grid.nlon))
    )
    ps = rng.uniform(78_000.0, 102_000.0, size=(grid.nlat, grid.nlon))
    targets = np.array([20_000.0, 50_000.0, 85_000.0], dtype=np.float64)

    vv_seen: list[dict[str, Any]] = []
    orig_vv_native = vv_mod._native_col_fn("vertical_velocity_continuity")

    def _spy_vv_native(div_arg: np.ndarray, **kwargs: Any) -> Any:
        vv_seen.append({"div": div_arg, **kwargs})
        return orig_vv_native(div_arg, **kwargs)

    msf_seen: list[dict[str, Any]] = []
    orig_msf_native = msf_mod._native_col_fn("mass_streamfunction_native")

    def _spy_msf_native(w_arg: np.ndarray, **kwargs: Any) -> Any:
        msf_seen.append({"w": w_arg, **kwargs})
        return orig_msf_native(w_arg, **kwargs)

    monkeypatch.setattr(
        vv_mod,
        "_native_col_fn",
        lambda name: (
            _spy_vv_native if name == "vertical_velocity_continuity" else orig_vv_native
        ),
    )
    monkeypatch.setattr(
        msf_mod,
        "_native_col_fn",
        lambda name: (
            _spy_msf_native if name == "mass_streamfunction_native" else orig_msf_native
        ),
    )

    # 1. NumPy vertical_velocity monolithic
    vv_seen.clear()
    vertical_velocity(
        div_bu,
        u_grad_lnps=ug_bu,
        temperature=t_bu,
        specific_humidity=q_bu,
        hybrid_coefficients=(ak_rev, bk_rev),
        surface_pressure=ps,
        output="w",
        axis=0,
        auto_stream=False,
    )
    assert len(vv_seen) == 1
    assert np.shares_memory(vv_seen[0]["div"], div_bu)
    assert np.shares_memory(vv_seen[0]["u_grad_lnps"], ug_bu)
    assert np.shares_memory(vv_seen[0]["temperature"], t_bu)
    assert np.shares_memory(vv_seen[0]["specific_humidity"], q_bu)
    np.testing.assert_array_equal(vv_seen[0]["ak"], ak_rev)
    np.testing.assert_array_equal(vv_seen[0]["bk"], bk_rev)

    # 2. xarray vertical_velocity monolithic
    dims = ("hybrid", "latitude", "longitude")
    sdims = ("latitude", "longitude")
    vv_seen.clear()
    vertical_velocity(
        xr.DataArray(div_bu, dims=dims),
        u_grad_lnps=xr.DataArray(ug_bu, dims=dims),
        temperature=xr.DataArray(t_bu, dims=dims),
        specific_humidity=xr.DataArray(q_bu, dims=dims),
        hybrid_coefficients=(ak_rev, bk_rev),
        surface_pressure=xr.DataArray(ps, dims=sdims),
        output="w",
        vertical_dim="hybrid",
        auto_stream=False,
    )
    assert len(vv_seen) == 1
    assert np.shares_memory(vv_seen[0]["div"], div_bu)
    assert np.shares_memory(vv_seen[0]["u_grad_lnps"], ug_bu)
    assert np.shares_memory(vv_seen[0]["temperature"], t_bu)
    assert np.shares_memory(vv_seen[0]["specific_humidity"], q_bu)
    np.testing.assert_array_equal(vv_seen[0]["ak"], ak_rev)
    np.testing.assert_array_equal(vv_seen[0]["bk"], bk_rev)

    # 3. NumPy mass_streamfunction monolithic
    msf_seen.clear()
    mass_streamfunction(
        wind_bu,
        grid=grid,
        hybrid_coefficients=(ak_rev, bk_rev),
        surface_pressure=ps,
        target_pressures=targets,
        vertical_axis=0,
        auto_stream=False,
    )
    assert len(msf_seen) == 1
    assert np.shares_memory(msf_seen[0]["w"], wind_bu)
    np.testing.assert_array_equal(msf_seen[0]["ak"], ak_rev)
    np.testing.assert_array_equal(msf_seen[0]["bk"], bk_rev)

    # 4. xarray mass_streamfunction monolithic
    msf_seen.clear()
    mass_streamfunction(
        xr.DataArray(wind_bu, dims=dims),
        grid=grid,
        hybrid_coefficients=(ak_rev, bk_rev),
        surface_pressure=xr.DataArray(ps, dims=sdims),
        target_pressures=targets,
        auto_stream=False,
    )
    assert len(msf_seen) == 1
    assert np.shares_memory(msf_seen[0]["w"], wind_bu)
    np.testing.assert_array_equal(msf_seen[0]["ak"], ak_rev)
    np.testing.assert_array_equal(msf_seen[0]["bk"], bk_rev)
