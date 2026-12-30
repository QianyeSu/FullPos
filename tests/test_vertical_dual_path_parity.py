"""Dual-path (monolithic vs streaming vs tight resource_budget) and dtype parity tests.

Regression coverage for Issues #397, #398, #404, #405, and #406.
"""

from __future__ import annotations

import numpy as np
import pytest
import xarray as xr

import fullpos as fp

_RD = 287.0596736665907
_RG = 9.80665
_TOL = dict(rtol=1e-11, atol=1e-12, equal_nan=True)


def test_vertical_velocity_full_p_masked_half_and_q_reversal_397() -> None:
    """Issue #397: 1D p_full exact w, N-D masked get_p_half, and half-level q reversal invariance."""
    p_1d = np.array([100.0, 500.0, 1000.0, 2000.0, 5000.0, 10000.0], dtype=np.float64)
    nlev, ncol = p_1d.size, 4
    div = np.full((nlev, ncol), 1.0e-5, dtype=np.float64)
    temp = np.full((nlev, ncol), 250.0, dtype=np.float64)
    q = np.linspace(1e-5, 0.015, nlev, dtype=np.float64)[:, None] * np.ones((1, ncol))
    p_nd = np.broadcast_to(p_1d[:, None], (nlev, ncol)).copy()

    # 1. 1D monolithic == 1D streaming == N-D broadcast == analytic -omega * R * T / (p * g)
    w_1d_mono = fp.vertical_velocity(
        div, pressure=p_1d, temperature=temp, output="w", axis=0, auto_stream=False
    )
    w_1d_strm = fp.vertical_velocity(
        div,
        pressure=p_1d,
        temperature=temp,
        output="w",
        axis=0,
        auto_stream=True,
        chunks=2,
    )
    w_nd = fp.vertical_velocity(
        div, pressure=p_nd, temperature=temp, output="w", axis=0
    )
    om_1d = fp.vertical_velocity(div, pressure=p_1d, output="omega", axis=0)
    analytic_w = -om_1d * _RD * temp / (p_1d[:, None] * _RG)
    for arr in (w_1d_mono, w_1d_strm, w_nd):
        np.testing.assert_allclose(arr, analytic_w, **_TOL)

    # 2. N-D masked layer with skipna=True keeps adjacent half-level interfaces finite (asc & desc)
    for flip in (False, True):
        p_m, div_m, t_m = p_nd.copy(), div.copy(), temp.copy()
        p_m[2, 0] = div_m[2, 0] = t_m[2, 0] = np.nan
        if flip:
            p_m, div_m, t_m = p_m[::-1].copy(), div_m[::-1].copy(), t_m[::-1].copy()
        w_half = fp.vertical_velocity(
            div_m,
            pressure=p_m,
            temperature=t_m,
            output="w",
            level_location="half",
            skipna=True,
            axis=0,
        )
        interior = w_half[1:-1, 0]
        assert np.all(np.isfinite(interior))
        np.testing.assert_allclose(
            interior, 1.0e-5 * _RD * 250.0 / _RG, rtol=1e-11, atol=1e-12
        )

    # 3. Half-level w reversal invariance with specific_humidity (monolithic & streaming)
    for streaming_kw in (
        dict(auto_stream=False),
        dict(auto_stream=True, chunks=2),
    ):
        w_asc = fp.vertical_velocity(
            div,
            pressure=p_1d,
            temperature=temp,
            specific_humidity=q,
            output="w",
            level_location="half",
            axis=0,
            **streaming_kw,
        )
        w_desc = fp.vertical_velocity(
            div[::-1],
            pressure=p_1d[::-1],
            temperature=temp[::-1],
            specific_humidity=q[::-1],
            output="w",
            level_location="half",
            axis=0,
            **streaming_kw,
        )
        np.testing.assert_allclose(w_asc, w_desc[::-1], **_TOL)

    # Hybrid half-level streaming vs monolithic parity with specific_humidity
    ak = np.array([0.0, 5000.0, 10000.0, 5000.0, 0.0], dtype=np.float64)
    bk = np.array([0.0, 0.0, 0.2, 0.6, 1.0], dtype=np.float64)
    ps_h = np.full((ncol,), 100_000.0, dtype=np.float64)
    div_h = div[:4]
    t_h = temp[:4]
    q_h = q[:4]
    w_hyb_mono = fp.vertical_velocity(
        div_h,
        hybrid_coefficients=(ak, bk),
        surface_pressure=ps_h,
        temperature=t_h,
        specific_humidity=q_h,
        output="w",
        level_location="half",
        axis=0,
        auto_stream=False,
    )
    w_hyb_strm = fp.vertical_velocity(
        div_h,
        hybrid_coefficients=(ak, bk),
        surface_pressure=ps_h,
        temperature=t_h,
        specific_humidity=q_h,
        output="w",
        level_location="half",
        axis=0,
        auto_stream=True,
        chunks=2,
    )
    np.testing.assert_allclose(w_hyb_mono, w_hyb_strm, **_TOL)


def test_mass_streamfunction_native_vs_streaming_parity_398() -> None:
    """Issue #398: native-level pressure_1d matches streaming and target_pressures=p_full."""
    p_full = np.array([10000.0, 20000.0, 50000.0, 85000.0, 100000.0], dtype=np.float64)
    lat = np.linspace(-60.0, 60.0, 7)
    lon = np.linspace(0.0, 300.0, 6)
    v_da = xr.DataArray(
        np.ones((p_full.size, lat.size, lon.size), dtype=np.float64),
        dims=("level", "latitude", "longitude"),
        coords={"level": p_full, "latitude": lat, "longitude": lon},
    )
    v_nan = v_da.copy()
    v_nan.values[2, 3, 0] = np.nan
    ps = xr.DataArray(
        np.full((lat.size, lon.size), 101325.0, dtype=np.float64),
        dims=("latitude", "longitude"),
        coords={"latitude": lat, "longitude": lon},
    )

    for skipna in (True, False):
        m_nat = fp.mass_streamfunction(
            v_nan,
            pressure=p_full,
            surface_pressure=ps,
            skipna=skipna,
            auto_stream=False,
        )
        s_nat = fp.mass_streamfunction(
            v_nan,
            pressure=p_full,
            surface_pressure=ps,
            skipna=skipna,
            auto_stream=True,
            chunks={"level": 2},
        )
        m_tgt = fp.mass_streamfunction(
            v_nan,
            pressure=p_full,
            target_pressures=p_full,
            surface_pressure=ps,
            skipna=skipna,
            auto_stream=False,
        )
        np.testing.assert_allclose(m_nat.values, s_nat.values, **_TOL)
        np.testing.assert_allclose(m_nat.values, m_tgt.values, **_TOL)

    # Ascending vs descending native-level parity
    v_desc = v_da.isel(level=slice(None, None, -1))
    m_asc = fp.mass_streamfunction(
        v_da, pressure=p_full, surface_pressure=ps, auto_stream=False
    )
    m_desc = fp.mass_streamfunction(
        v_desc, pressure=p_full[::-1], surface_pressure=ps, auto_stream=False
    )
    s_desc = fp.mass_streamfunction(
        v_desc,
        pressure=p_full[::-1],
        surface_pressure=ps,
        auto_stream=True,
        chunks={"level": 2},
    )
    np.testing.assert_allclose(m_asc.values, m_desc.values[::-1], **_TOL)
    np.testing.assert_allclose(m_asc.values, s_desc.values[::-1], **_TOL)

    # Non-finite surface_pressure raises identically in both monolithic and streaming
    ps_nan = ps.copy()
    ps_nan.values[0, 0] = np.nan
    for kw in (dict(auto_stream=False), dict(auto_stream=True, chunks={"level": 2})):
        with pytest.raises(ValueError, match="surface_pressure"):
            fp.mass_streamfunction(
                v_da,
                pressure=p_full,
                surface_pressure=ps_nan,
                below_surface="clamp",
                **kw,
            )


def _assert_weather_dual_path(
    fn, *args, keys: tuple[str, ...], chunks: int = 2, **kwargs
) -> None:
    mono = fn(*args, axis=0, auto_stream=False, **kwargs)
    strm = fn(*args, axis=0, auto_stream=True, chunks=chunks, **kwargs)
    with fp.resource_budget(max_mem=64):
        budgeted = fn(*args, axis=0, chunks=chunks, **kwargs)
    for k in keys:
        np.testing.assert_allclose(mono[k], strm[k], **_TOL)
        np.testing.assert_allclose(mono[k], budgeted[k], **_TOL)


def test_weather_nan_gap_single_level_and_nonfinite_zsfc_404() -> None:
    """Issue #404: FreezingLevel and CloudBase streaming match monolithic on gaps/NaN z_sfc."""
    ak = np.array([0.0, 10000.0, 20000.0, 15000.0, 0.0], dtype=np.float64)
    bk = np.array([0.0, 0.0, 0.2, 0.6, 1.0], dtype=np.float64)
    ps = np.array([100000.0], dtype=np.float64)
    fz_keys = ("height", "height_above_orography", "pressure")

    # 1. Interior NaN gap in both highest and lowest crossing modes
    t_gap = np.array([[260.0], [np.nan], [270.0], [280.0]], dtype=np.float64)
    for cm in ("highest", "lowest"):
        _assert_weather_dual_path(
            fp.diagnose_freezing_level,
            t_gap,
            keys=fz_keys,
            ak=ak,
            bk=bk,
            surface_pressure=ps,
            z_sfc=np.array([0.0]),
            crossing_mode=cm,
        )

    # 2. Single valid surface level (< 2 finite levels) under subfreezing_mode='surface'
    t_one = np.array([[np.nan], [np.nan], [np.nan], [270.0]], dtype=np.float64)
    for cm in ("highest", "lowest", "surface_zero"):
        _assert_weather_dual_path(
            fp.diagnose_freezing_level,
            t_one,
            keys=fz_keys,
            ak=ak,
            bk=bk,
            surface_pressure=ps,
            z_sfc=np.array([100.0]),
            crossing_mode=cm,
            subfreezing_mode="surface",
        )

    # 3. Non-finite z_sfc on freezing level
    t_ok = np.array([[250.0], [265.0], [275.0], [285.0]], dtype=np.float64)
    _assert_weather_dual_path(
        fp.diagnose_freezing_level,
        t_ok,
        keys=fz_keys,
        ak=ak,
        bk=bk,
        surface_pressure=ps,
        z_sfc=np.array([np.nan]),
    )

    # 4. Non-finite z_sfc on cloud base
    cc = np.array([[0.0], [0.0], [0.8], [0.1]], dtype=np.float64)
    t_cb = np.array([[250.0], [265.0], [278.0], [288.0]], dtype=np.float64)
    _assert_weather_dual_path(
        fp.diagnose_cloud_base,
        cc,
        keys=(
            "cloud_base",
            "ceiling",
            "cloud_base_above_orography",
            "ceiling_above_orography",
            "cloud_base_pressure",
            "ceiling_pressure",
        ),
        temperature=t_cb,
        ak=ak,
        bk=bk,
        surface_pressure=ps,
        z_sfc=np.array([np.nan]),
    )


def _assert_ocean_dual_path(arr: np.ndarray, **kw) -> None:
    mono = fp.ocean_vertical_interpolate(arr, auto_stream=False, **kw)
    strm = fp.ocean_vertical_interpolate(arr, auto_stream=True, chunk_size=2, **kw)
    with fp.resource_budget(max_mem=32):
        budgeted = fp.ocean_vertical_interpolate(arr, chunk_size=2, **kw)
    np.testing.assert_allclose(mono, strm, **_TOL)
    np.testing.assert_allclose(mono, budgeted, **_TOL)


def test_ocean_isopycnal_deepest_tie_nan_eos_and_seafloor_tol_405() -> None:
    """Issue #405: ocean streaming matches monolithic on equal-density tie, NaN EOS, 4-ULP guard."""
    # 1. Equal-density bottom tie under deepest_crossing
    t = np.array([22.0, 18.0, 15.0, 15.0], dtype=np.float64)[:, None, None] * np.ones(
        (1, 2, 2)
    )
    s = np.full_like(t, 35.0)
    v = np.array([10.0, 20.0, 30.0, 40.0], dtype=np.float64)[:, None, None] * np.ones(
        (1, 2, 2)
    )
    sig_bot = float(fp.ocean_potential_density(np.array([15.0]), np.array([35.0]))[0])
    _assert_ocean_dual_path(
        v,
        target="isopycnal",
        levels=[sig_bot],
        temperature=t,
        salinity=s,
        inversion_mode="deepest_crossing",
        axis=0,
    )

    # 2. Non-finite EOS density (negative SA=-50) on single valid wet level
    t_b = np.array([22.0, 15.0], dtype=np.float64)[:, None, None] * np.ones((1, 2, 2))
    s_b = np.array([35.0, -50.0], dtype=np.float64)[:, None, None] * np.ones((1, 2, 2))
    v_b = np.array([10.0, 20.0], dtype=np.float64)[:, None, None] * np.ones((1, 2, 2))
    sig_22 = float(fp.ocean_potential_density(np.array([22.0]), np.array([35.0]))[0])
    _assert_ocean_dual_path(
        v_b,
        target="isopycnal",
        levels=[sig_22],
        temperature=t_b,
        salinity=s_b,
        axis=0,
    )

    # 3. Seafloor clamp 4-ULP tolerance (positive down & positive up)
    z_src = np.array([10.0, 50.0, 100.0, 200.0], dtype=np.float64)
    bathy = np.full((2, 2), 200.0, dtype=np.float64)
    dst_eps = np.array(
        [200.0 * (1.0 + 2.0 * np.finfo(np.float64).eps)], dtype=np.float64
    )
    _assert_ocean_dual_path(
        v,
        target="depth",
        levels=dst_eps,
        source_depth=z_src,
        bathymetry=bathy,
        extrapolate="clamp",
        axis=0,
    )
    _assert_ocean_dual_path(
        v,
        target="depth",
        levels=-dst_eps,
        source_depth=-z_src,
        bathymetry=bathy,
        positive="up",
        extrapolate="clamp",
        axis=0,
    )


def test_weather_and_column_integral_dtype_parity_406() -> None:
    """Issue #406: mixed f32+f64 promotion and pure f32 preservation across all streaming/chunk paths."""
    ak = np.array([0.0, 20000.0, 0.0, 0.0], dtype=np.float64)
    bk = np.array([0.0, 0.2, 0.7, 1.0], dtype=np.float64)

    # 1. Mixed f32 + f64 freezing level (DataArray & ndarray)
    t32 = xr.DataArray(
        np.full((3, 2, 2), 260.0, dtype=np.float32), dims=("hybrid", "y", "x")
    )
    q64 = xr.DataArray(
        np.full((3, 2, 2), 5e-3, dtype=np.float64), dims=("hybrid", "y", "x")
    )
    sp32 = xr.DataArray(np.full((2, 2), 101325.0, dtype=np.float32), dims=("y", "x"))
    m_fz = fp.diagnose_freezing_level(
        t32,
        ak=ak,
        bk=bk,
        surface_pressure=sp32,
        specific_humidity=q64,
        auto_stream=False,
    )
    s_fz = fp.diagnose_freezing_level(
        t32,
        ak=ak,
        bk=bk,
        surface_pressure=sp32,
        specific_humidity=q64,
        auto_stream=True,
        chunks={"hybrid": 2, "y": 1},
    )
    assert m_fz["height"].dtype == s_fz["height"].dtype == np.float64
    np.testing.assert_allclose(m_fz["height"].values, s_fz["height"].values, **_TOL)

    # 2. Mixed f32 + f64 2D wind gust (single-chunk vs multi-chunk)
    u10 = xr.DataArray(np.full((4, 4), 5.0, dtype=np.float32), dims=("y", "x"))
    t2m = xr.DataArray(np.full((4, 4), 290.0, dtype=np.float64), dims=("y", "x"))
    tsk = xr.DataArray(np.full((4, 4), 291.0, dtype=np.float64), dims=("y", "x"))
    g1 = fp.diagnose_wind_gust(u10, t2m=t2m, t_skin=tsk)
    g2 = fp.diagnose_wind_gust(u10, t2m=t2m, t_skin=tsk, chunks={"y": 2})
    assert g1.dtype == g2.dtype == np.float64
    np.testing.assert_allclose(g1.values, g2.values, **_TOL)

    # 3. Mixed f32 + f64 precipitation type and cloud base
    cc32 = xr.DataArray(
        np.full((3, 2, 2), 0.6, dtype=np.float32), dims=("hybrid", "y", "x")
    )
    m_pt = fp.diagnose_precipitation_type(
        t32,
        ak=ak,
        bk=bk,
        surface_pressure=sp32,
        specific_humidity=q64,
        auto_stream=False,
    )
    s_pt = fp.diagnose_precipitation_type(
        t32,
        ak=ak,
        bk=bk,
        surface_pressure=sp32,
        specific_humidity=q64,
        auto_stream=True,
        chunks={"hybrid": 2},
    )
    np.testing.assert_array_equal(m_pt.values, s_pt.values)

    m_cb = fp.diagnose_cloud_base(
        cc32,
        temperature=t32,
        ak=ak,
        bk=bk,
        surface_pressure=sp32,
        specific_humidity=q64,
        auto_stream=False,
    )
    s_cb = fp.diagnose_cloud_base(
        cc32,
        temperature=t32,
        ak=ak,
        bk=bk,
        surface_pressure=sp32,
        specific_humidity=q64,
        auto_stream=True,
        chunks={"hybrid": 2, "y": 1},
    )
    assert m_cb["cloud_base"].dtype == s_cb["cloud_base"].dtype == np.float64
    np.testing.assert_allclose(
        m_cb["cloud_base"].values, s_cb["cloud_base"].values, **_TOL
    )

    # 4. Pure f32 diagnose_tcwv / column_integral dtype parity across auto_stream & chunks
    q32 = xr.DataArray(
        np.full((3, 4, 4), 1e-3, dtype=np.float32), dims=("hybrid", "y", "x")
    )
    ps = np.full((4, 4), 101325.0, dtype=np.float64)
    e = fp.diagnose_tcwv(
        q32, hybrid_coefficients=(ak, bk), surface_pressure=ps, auto_stream=False
    )
    s1 = fp.diagnose_tcwv(
        q32,
        hybrid_coefficients=(ak, bk),
        surface_pressure=ps,
        auto_stream=True,
        chunks={"hybrid": 2},
    )
    s2 = fp.diagnose_tcwv(
        q32,
        hybrid_coefficients=(ak, bk),
        surface_pressure=ps,
        auto_stream=True,
        chunks={"hybrid": 2, "y": 2},
    )
    assert e.dtype == s1.dtype == s2.dtype == np.float32
    np.testing.assert_allclose(
        e.values, s1.values, rtol=1e-6, atol=1e-6, equal_nan=True
    )
    np.testing.assert_allclose(
        e.values, s2.values, rtol=1e-6, atol=1e-6, equal_nan=True
    )

    e_np = fp.column_integral(
        q32.values,
        hybrid_coefficients=(ak, bk),
        surface_pressure=ps,
        axis=0,
        auto_stream=False,
    )
    s_np = fp.column_integral(
        q32.values,
        hybrid_coefficients=(ak, bk),
        surface_pressure=ps,
        axis=0,
        auto_stream=True,
        chunks=2,
    )
    assert e_np.dtype == s_np.dtype == np.float32
    np.testing.assert_allclose(e_np, s_np, rtol=1e-6, atol=1e-6, equal_nan=True)
