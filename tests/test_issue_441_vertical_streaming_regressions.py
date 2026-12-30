"""Regression tests for Issue #441: vertical/streaming NaN parity, shape checks, and chunks."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
import xarray as xr

import fullpos as fp
import fullpos._vertical._stream_dispatch as sd
import fullpos._vertical.column_integral as ci
import fullpos._vertical.conservative as vcons
import fullpos._vertical.diagnostics as vdiag
import fullpos._vertical.model_level as vml
import fullpos._vertical.potential_vorticity as vpv
import fullpos._vertical.pressure as vpres
import fullpos._vertical.remap_927 as vremap
import fullpos._vertical.sl3d as vsl3d
import fullpos._vertical.thermodynamics as vthermo
import fullpos._vertical.vertical_velocity as vv
from fullpos._vertical.streaming import StreamingPrecipitationTypeAccumulator


def _exact_l6_hybrid() -> tuple[np.ndarray, np.ndarray]:
    ak = np.array(
        [0.0, 20_000.0, 30_000.0, 70_000.0, 80_000.0, 90_000.0, 0.0], dtype=np.float64
    )
    bk = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0], dtype=np.float64)
    return ak, bk


def _make_4d_hybrid_dataset(
    nt: int = 3,
    nlev: int = 6,
    nlat: int = 4,
    nlon: int = 6,
    *,
    dtype: Any = np.float64,
) -> tuple[xr.Dataset, np.ndarray, np.ndarray]:
    ak, bk = _exact_l6_hybrid()
    if nlev != 6:
        eta = np.linspace(0.0, 1.0, nlev + 1, dtype=np.float64)
        ak = 20_000.0 * eta * (1.0 - eta)
        ak[0] = 0.0
        ak[-1] = 0.0
        bk = eta**1.5
        bk[0] = 0.0
        bk[-1] = 1.0

    k = np.linspace(0.0, 1.0, nlev, dtype=np.float64)[None, :, None, None]
    t = np.broadcast_to(215.0 + 75.0 * k, (nt, nlev, nlat, nlon)).astype(dtype).copy()
    q = (
        np.broadcast_to(0.001 + 0.012 * (k**2), (nt, nlev, nlat, nlon))
        .astype(dtype)
        .copy()
    )
    u = (
        np.broadcast_to(8.0 + 12.0 * (1.0 - k), (nt, nlev, nlat, nlon))
        .astype(dtype)
        .copy()
    )
    v = np.broadcast_to(-2.0 + 6.0 * k, (nt, nlev, nlat, nlon)).astype(dtype).copy()
    sp = np.full((nt, nlat, nlon), 100_000.0, dtype=dtype)
    lat = np.linspace(60.0, -60.0, nlat)
    lon = np.linspace(0.0, 360.0, nlon, endpoint=False)
    coords = {
        "time": np.arange(nt),
        "level": np.arange(1, nlev + 1),
        "latitude": lat,
        "longitude": lon,
    }
    pv = np.concatenate([ak, bk]).tolist()
    attrs = {"GRIB_pv": pv}
    ds = xr.Dataset(
        {
            "t": xr.DataArray(
                t,
                dims=("time", "level", "latitude", "longitude"),
                coords=coords,
                attrs=attrs,
            ),
            "q": xr.DataArray(
                q,
                dims=("time", "level", "latitude", "longitude"),
                coords=coords,
                attrs=attrs,
            ),
            "u": xr.DataArray(
                u,
                dims=("time", "level", "latitude", "longitude"),
                coords=coords,
                attrs=attrs,
            ),
            "v": xr.DataArray(
                v,
                dims=("time", "level", "latitude", "longitude"),
                coords=coords,
                attrs=attrs,
            ),
            "sp": xr.DataArray(
                sp,
                dims=("time", "latitude", "longitude"),
                coords={"time": np.arange(nt), "latitude": lat, "longitude": lon},
            ),
        },
        attrs=attrs,
    )
    return ds, ak, bk


# ---------------------------------------------------------------------------
# (a) & (b): Streaming vs monolithic NaN & default options parity
# ---------------------------------------------------------------------------


def test_streaming_ptype_default_top_pressure_matches_monolithic() -> None:
    ak, bk = _exact_l6_hybrid()
    ps = np.array([100_000.0, 100_000.0], dtype=np.float64)
    # Warm nose above 300 hPa (k=1 is at 250 hPa)
    t = np.array(
        [
            [265.0, 276.0, 268.0, 269.0, 270.0, 271.0],
            [265.0, 266.0, 268.0, 269.0, 270.0, 271.0],
        ],
        dtype=np.float64,
    )
    precip = np.array([1e-4, 1e-4], dtype=np.float64)
    acc = StreamingPrecipitationTypeAccumulator.hybrid(ak, bk, ps, precip_threshold=0.0)
    # Call update bottom-up without overriding top_pressure_pa (must default to 0.0)
    for ks in reversed(range(6)):
        if acc.update(ks, ks + 1, t[:, ks : ks + 1], precip=precip):
            break
    streamed = np.asarray(acc.finalize())
    mono = fp.diagnose_precipitation_type(
        t, ak=ak, bk=bk, surface_pressure=ps, precip=precip, axis=-1, auto_stream=False
    )
    np.testing.assert_array_equal(streamed, mono)


def test_tropopause_streaming_preserves_nan_inside_window() -> None:
    ak, bk = _exact_l6_hybrid()
    ps = np.array([100_000.0, 100_000.0], dtype=np.float64)
    t_vals = np.array(
        [
            [210.0, np.nan, 240.0, 260.0, 275.0, 288.0],
            [215.0, 212.0, 240.0, 260.0, 275.0, 288.0],
        ],
        dtype=np.float64,
    )
    t_da = xr.DataArray(
        t_vals, dims=("col", "level"), coords={"col": [0, 1], "level": np.arange(1, 7)}
    )
    sp_da = xr.DataArray(ps, dims=("col",), coords={"col": [0, 1]})
    for method in ("troplev", "wmo", "troplev_wmo"):
        mono = fp.diagnose_tropopause(
            t_da,
            surface_pressure=sp_da,
            hybrid_coefficients=(ak, bk),
            method=method,
            auto_stream=False,
        )
        stream = fp.diagnose_tropopause(
            t_da,
            surface_pressure=sp_da,
            hybrid_coefficients=(ak, bk),
            method=method,
            chunks={"level": 2},
            auto_stream=True,
        )
        assert np.isnan(mono["temperature"].values[0])
        np.testing.assert_allclose(
            stream["pressure"].values,
            mono["pressure"].values,
            rtol=1e-11,
            atol=1e-12,
            equal_nan=True,
        )
        np.testing.assert_allclose(
            stream["temperature"].values,
            mono["temperature"].values,
            rtol=1e-11,
            atol=1e-12,
            equal_nan=True,
        )


def test_conservative_remap_streaming_rejects_bad_half_pressures() -> None:
    q = xr.DataArray(
        np.broadcast_to(np.array([1.0, 2.0, 3.0])[None, :, None], (2, 3, 2)).copy(),
        dims=("time", "level", "grid"),
    )
    p_bad = np.array([0.0, 60_000.0, 40_000.0, 100_000.0], dtype=np.float64)
    tgt_p = np.array([0.0, 50_000.0, 100_000.0], dtype=np.float64)
    with pytest.raises(ValueError):
        vcons.vertical_conservative_remap(
            q,
            source_half_pressures=p_bad,
            target_half_pressures=tgt_p,
            chunks={"level": 1},
            auto_stream=True,
        )
    p_good = np.array([0.0, 30_000.0, 70_000.0, 100_000.0], dtype=np.float64)
    ref = vcons.vertical_conservative_remap(
        q, source_half_pressures=p_good, target_half_pressures=tgt_p, auto_stream=False
    )
    got = vcons.vertical_conservative_remap(
        q,
        source_half_pressures=p_good,
        target_half_pressures=tgt_p,
        chunks={"level": 1},
        auto_stream=True,
    )
    np.testing.assert_allclose(got.values, ref.values, rtol=1e-11, atol=1e-12)


# ---------------------------------------------------------------------------
# (c): weather.py diagnose_cloud_base height + mixed DA/NumPy leading chunks
# ---------------------------------------------------------------------------


def test_weather_cloud_base_height_and_mixed_da_numpy_chunks() -> None:
    nt, nlev, ny, nx = 4, 6, 2, 3
    ak, bk = _exact_l6_hybrid()
    cc_np = np.zeros((nt, nlev, ny, nx), dtype=np.float64)
    cc_np[:, 3:5, :, :] = 0.8
    t_np = np.broadcast_to(
        np.linspace(220.0, 290.0, nlev)[None, :, None, None], cc_np.shape
    ).copy()
    q_np = np.full(cc_np.shape, 0.006, dtype=np.float64)
    h_np = np.broadcast_to(
        np.linspace(12_000.0, 200.0, nlev)[None, :, None, None], cc_np.shape
    ).copy()
    sp_np = np.full((nt, ny, nx), 100_000.0, dtype=np.float64)

    coords = {
        "time": np.arange(nt),
        "level": np.arange(1, nlev + 1),
        "y": np.arange(ny),
        "x": np.arange(nx),
    }
    cc_da = xr.DataArray(cc_np, dims=("time", "level", "y", "x"), coords=coords)

    # 1. Explicit height DataArray / ndarray resolution even when vdim='level' (not 'height')
    h_da = xr.DataArray(h_np, dims=("time", "level", "y", "x"), coords=coords)
    cb_da = fp.diagnose_cloud_base(
        cc_da, height=h_da, chunks={"time": 2}, auto_stream=False
    )
    cb_np = fp.diagnose_cloud_base(cc_np, height=h_np, axis=1)
    np.testing.assert_allclose(
        cb_da["cloud_base"].values,
        cb_np["cloud_base"],
        rtol=1e-11,
        atol=1e-12,
        equal_nan=True,
    )

    # 2. Mixed DataArray primary + NumPy 3D/4D auxiliary under leading chunks (streaming + non-streaming)
    for auto_stream in (False, True):
        cb_mixed = fp.diagnose_cloud_base(
            cc_da,
            temperature=t_np,
            specific_humidity=q_np,
            ak=ak,
            bk=bk,
            surface_pressure=sp_np,
            chunks={"time": 2, "level": 2} if auto_stream else {"time": 2},
            auto_stream=auto_stream,
        )
        cb_ref = fp.diagnose_cloud_base(
            cc_np,
            temperature=t_np,
            specific_humidity=q_np,
            ak=ak,
            bk=bk,
            surface_pressure=sp_np,
            axis=1,
            auto_stream=False,
        )
        np.testing.assert_allclose(
            cb_mixed["cloud_base"].values,
            cb_ref["cloud_base"],
            rtol=1e-11,
            atol=1e-12,
            equal_nan=True,
        )

    # 3. 2D ("time", "level") DataArray + 1D vertical NumPy height of same length (nlev == nt == 4)
    cc_2d = xr.DataArray(cc_np[:4, :4, 0, 0], dims=("time", "level"))
    h_1d = np.array([10_000.0, 5_000.0, 2_000.0, 200.0], dtype=np.float64)
    cb_2d = fp.diagnose_cloud_base(
        cc_2d, height=h_1d, chunks={"time": 2}, auto_stream=False
    )
    cb_2d_ref = fp.diagnose_cloud_base(cc_2d.values, height=h_1d, axis=1)
    np.testing.assert_allclose(
        cb_2d["cloud_base"].values,
        cb_2d_ref["cloud_base"],
        rtol=1e-11,
        atol=1e-12,
        equal_nan=True,
    )

    # 4. Mixed DataArray + NumPy aux in freezing_level & wind_gust streaming
    t_da = xr.DataArray(t_np, dims=("time", "level", "y", "x"), coords=coords)
    fz_mixed = fp.diagnose_freezing_level(
        t_da,
        specific_humidity=q_np,
        ak=ak,
        bk=bk,
        surface_pressure=sp_np,
        chunks={"time": 2, "level": 2},
        auto_stream=True,
    )
    fz_ref = fp.diagnose_freezing_level(
        t_np,
        specific_humidity=q_np,
        ak=ak,
        bk=bk,
        surface_pressure=sp_np,
        axis=1,
        auto_stream=False,
    )
    np.testing.assert_allclose(
        fz_mixed["height"].values,
        fz_ref["height"],
        rtol=1e-11,
        atol=1e-12,
        equal_nan=True,
    )

    # 5. Mixed DataArray u + NumPy 3D v in diagnose_wind_gust streaming
    u_da = xr.DataArray(t_np - 240.0, dims=("time", "level", "y", "x"), coords=coords)
    v_np = np.full(t_np.shape, 3.0, dtype=np.float64)
    u10_da = xr.DataArray(np.full((nt, ny, nx), 5.0), dims=("time", "y", "x"))
    v10_da = xr.DataArray(np.full((nt, ny, nx), 1.5), dims=("time", "y", "x"))
    gust_mixed = fp.diagnose_wind_gust(
        u10_da,
        v10_da,
        u=u_da,
        v=v_np,
        ak=ak,
        bk=bk,
        surface_pressure=sp_np,
        chunks={"time": 2, "level": 2},
        auto_stream=True,
    )
    gust_ref = fp.diagnose_wind_gust(
        u10_da,
        v10_da,
        u=u_da,
        v=xr.DataArray(v_np, dims=u_da.dims, coords=u_da.coords),
        ak=ak,
        bk=bk,
        surface_pressure=sp_np,
        auto_stream=False,
    )
    np.testing.assert_allclose(
        np.asarray(gust_mixed),
        np.asarray(gust_ref),
        rtol=1e-11,
        atol=1e-12,
        equal_nan=True,
    )


# ---------------------------------------------------------------------------
# (d): thermodynamics.py strict shape checks (reject same-product reshape bugs)
# ---------------------------------------------------------------------------


def test_thermodynamics_numpy_strict_shape_validation() -> None:
    ak, bk = _exact_l6_hybrid()
    t = np.full((2, 3, 6), 270.0, dtype=np.float64)
    sp_bad = np.full((3, 2), 100_000.0, dtype=np.float64)
    p_bad = np.full((3, 2, 6), 50_000.0, dtype=np.float64)
    q_bad = np.full((3, 2, 6), 0.01, dtype=np.float64)
    tgt_bad = np.full((3, 2, 2), 50_000.0, dtype=np.float64)

    with pytest.raises(ValueError, match="surface_pressure shape"):
        fp.gpept(t, surface_pressure=sp_bad, hybrid_coefficients=(ak, bk))

    with pytest.raises(ValueError, match="pressure shape"):
        fp.gpept(t, pressure=p_bad)

    with pytest.raises(ValueError, match="shape.*must match"):
        fp.cap_saturation_humidity(t, q_bad, pressure=np.full((2, 3, 6), 50_000.0))

    with pytest.raises(ValueError, match="auxiliary field shape"):
        fp.gpiet(
            t,
            np.full_like(t, 0.01),
            cp=np.full((3, 2, 6), 1005.0, dtype=np.float64),
            pressure=np.full((2, 3, 6), 50_000.0, dtype=np.float64),
        )

    with pytest.raises(ValueError, match="surface_pressure shape"):
        fp.pressure_pp2dint(
            t, levels=[50_000.0], surface_pressure=sp_bad, hybrid_coefficients=(ak, bk)
        )

    with pytest.raises(ValueError, match="target_pressures shape"):
        fp.pressure_pp2dint(
            t,
            target_pressures=tgt_bad,
            surface_pressure=np.full((2, 3), 100_000.0),
            hybrid_coefficients=(ak, bk),
        )

    t_da = xr.DataArray(t, dims=("time", "lat", "level"))
    sp_da = xr.DataArray(np.full((2, 3), 100_000.0), dims=("time", "lat"))
    with pytest.raises(ValueError, match="target_pressures shape"):
        fp.pressure_pp2dint(
            t_da,
            target_pressures=tgt_bad,
            surface_pressure=sp_da,
            hybrid_coefficients=(ak, bk),
        )


# ---------------------------------------------------------------------------
# (e): All chunks fixes with explicit spy / chunk-count assertions
# ---------------------------------------------------------------------------


def _install_chunk_spy(
    monkeypatch: pytest.MonkeyPatch, module: Any, attr: str = "leading_chunk_selections"
) -> list[int]:
    counts: list[int] = []
    orig = getattr(module, attr)

    def _spy(*args: Any, **kwargs: Any) -> list[dict[str, slice]]:
        sels = list(orig(*args, **kwargs))
        counts.append(len(sels))
        return sels

    monkeypatch.setattr(module, attr, _spy)
    return counts


def test_stream_dispatch_and_column_integral_chunks_validation() -> None:
    da = xr.DataArray(np.ones((4, 6, 3)), dims=("time", "level", "grid"))
    null_chunks: dict[str, Any] = {"time": None, "grid": -1}
    sels = list(sd.leading_chunk_selections(da, hybrid_dim="level", chunks=null_chunks))
    assert sels == [{}]
    null_hyb: dict[str, Any] = {"time": None, "level": -1}
    sd.validate_hybrid_data_array(da, chunks=null_hyb)

    bad_plans: tuple[Any, ...] = (
        True,
        -5,
        {"time": True},
        {"time": -2},
        {"unknown": 2},
    )
    for bad in bad_plans:
        with pytest.raises(ValueError):
            ci._resolve_vertical_streaming_plan(
                da, vdim="level", chunks=bad, auto_stream=None
            )

    p_1d = np.linspace(10_000.0, 100_000.0, 6, dtype=np.float64)
    ci_ref = ci.column_integral(
        da, vertical_dim="level", pressure=p_1d, auto_stream=False
    )
    ci_chunks: Any = {"time": None, "level": 2}
    ci_null = ci.column_integral(
        da, vertical_dim="level", pressure=p_1d, chunks=ci_chunks, auto_stream=True
    )
    np.testing.assert_allclose(ci_null.values, ci_ref.values, rtol=1e-11, atol=1e-12)


def test_int_and_null_chunks_dispatched_across_vertical_modules(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ds, ak, bk = _make_4d_hybrid_dataset(nt=4, nlev=6, nlat=4, nlon=8)
    levels = [25_000.0, 50_000.0, 85_000.0]

    # 1. interpolate_to_pressure(chunks=2)
    p_counts = _install_chunk_spy(monkeypatch, vpres, "_leading_chunk_selections")
    p_ref = vpres.interpolate_to_pressure(ds, levels=levels, auto_stream=False)
    p_c2 = vpres.interpolate_to_pressure(ds, levels=levels, chunks=2, auto_stream=False)  # type: ignore[arg-type]
    assert p_counts[-1] == 2, f"expected 2 chunks for time=4, chunks=2; got {p_counts}"
    np.testing.assert_allclose(
        p_c2["t"].values, p_ref["t"].values, rtol=1e-11, atol=1e-12
    )

    # 2. interpolate_to_model_levels(chunks=2): APACHE (lescale=True) AND _stream_dispatch fallback
    tgt_ak = ak.copy()
    tgt_ak[3] = 65_000.0
    m_counts = _install_chunk_spy(monkeypatch, vml, "leading_chunk_selections")
    m_ref = vml.interpolate_to_model_levels(
        ds,
        target_hybrid_coefficients=(tgt_ak, bk),
        lescale=True,
        target_surface_pressure=ds["sp"],
        auto_stream=False,
    )
    m_c2 = vml.interpolate_to_model_levels(
        ds,
        target_hybrid_coefficients=(tgt_ak, bk),
        lescale=True,
        target_surface_pressure=ds["sp"],
        chunks=2,  # type: ignore[arg-type]
        auto_stream=False,
    )
    assert m_counts[-1] == 2, f"expected 2 chunks for time=4, chunks=2; got {m_counts}"
    np.testing.assert_allclose(
        m_c2["t"].values, m_ref["t"].values, rtol=1e-11, atol=1e-12
    )

    sd_counts = _install_chunk_spy(monkeypatch, sd, "leading_chunk_selections")
    m_gen_ref = vml.interpolate_to_model_levels(
        ds, target_hybrid_coefficients=(tgt_ak, bk), auto_stream=False
    )
    m_gen_c2 = vml.interpolate_to_model_levels(
        ds,
        target_hybrid_coefficients=(tgt_ak, bk),
        chunks=2,
        auto_stream=False,  # type: ignore[arg-type]
    )
    assert sd_counts[-1] == 2, (
        f"expected 2 chunks in _stream_dispatch for chunks=2; got {sd_counts}"
    )
    np.testing.assert_allclose(
        m_gen_c2["t"].values, m_gen_ref["t"].values, rtol=1e-11, atol=1e-12
    )

    # 3. diagnose_potential_vorticity(chunks=2) + ECTRANS validation + potential_vorticity wrapper
    pv_counts = _install_chunk_spy(monkeypatch, vdiag, "leading_chunk_selections")
    corio = xr.DataArray(
        np.full((4,), 1e-4), dims=("latitude",), coords={"latitude": ds["latitude"]}
    )
    pv_ref = fp.diagnose_potential_vorticity(
        u=ds["u"],
        v=ds["v"],
        temperature=ds["t"],
        surface_pressure=ds["sp"],
        coriolis=corio,
        hybrid_coefficients=(ak, bk),
        specific_humidity=ds["q"],
        source_grid="F2",
        auto_stream=False,
    )
    pv_c2 = fp.diagnose_potential_vorticity(
        u=ds["u"],
        v=ds["v"],
        temperature=ds["t"],
        surface_pressure=ds["sp"],
        coriolis=corio,
        hybrid_coefficients=(ak, bk),
        specific_humidity=ds["q"],
        source_grid="F2",
        chunks=2,
        auto_stream=False,
    )
    assert pv_counts[-1] == 2, f"expected 2 chunks in PV diagnostics; got {pv_counts}"
    np.testing.assert_allclose(
        pv_c2.potential_vorticity.values,
        pv_ref.potential_vorticity.values,
        rtol=1e-11,
        atol=1e-12,
    )

    # Non-ECTRANS spectral validation errors
    bad_spec_chunks: tuple[Any, ...] = (True, -5, {"time": -2}, {"time": True})
    for bad_spec in bad_spec_chunks:
        with pytest.raises(ValueError):
            vdiag._validate_spectral_chunks(
                ds["t"],
                hybrid_dim="level",
                horizontal_dims=("latitude", "longitude"),
                chunks=bad_spec,
            )
    vdiag._validate_spectral_chunks(
        ds["t"], hybrid_dim="level", horizontal_dims=("latitude", "longitude"), chunks=2
    )
    vdiag._validate_spectral_chunks(
        ds["t"],
        hybrid_dim="level",
        horizontal_dims=("latitude", "longitude"),
        chunks={"time": None, "level": None},
    )

    # potential_vorticity._diagnose_pv_from_dataset forwards int chunks=2
    pv_chunks_int: Any = 2
    vpv.interpolate_to_potential_vorticity(
        ds,
        levels=[2.0e-6],
        variables=["t"],
        coriolis=corio,
        hybrid_coefficients=(ak, bk),
        source_grid="F2",
        chunks=pv_chunks_int,
        auto_stream=False,
    )
    assert pv_counts[-1] == 2, (
        f"expected _diagnose_pv_from_dataset to forward int chunks=2; got {pv_counts}"
    )

    pv_null_chunks: Any = {"time": None}
    pv_auto = fp.diagnose_potential_vorticity(
        u=ds["u"],
        v=ds["v"],
        temperature=ds["t"],
        surface_pressure=ds["sp"],
        coriolis=corio,
        hybrid_coefficients=(ak, bk),
        specific_humidity=ds["q"],
        source_grid="F2",
        chunks=pv_null_chunks,
        auto_stream=False,
    )
    np.testing.assert_allclose(
        pv_auto.potential_vorticity.values,
        pv_ref.potential_vorticity.values,
        rtol=1e-11,
        atol=1e-12,
    )

    # 4. thermodynamics: pressure_pp2dint, diagnose_tropopause, diagnose_vertical_velocity, ctvtot, gpept
    th_counts = _install_chunk_spy(monkeypatch, vthermo, "leading_chunk_selections")
    pp2_ref = fp.pressure_pp2dint(
        ds["t"], levels=levels, surface_pressure=ds["sp"], hybrid_coefficients=(ak, bk)
    )
    pp2_c2 = fp.pressure_pp2dint(
        ds["t"],
        levels=levels,
        surface_pressure=ds["sp"],
        hybrid_coefficients=(ak, bk),
        chunks=2,
    )
    assert th_counts[-1] == 2
    np.testing.assert_allclose(pp2_c2.values, pp2_ref.values, rtol=1e-11, atol=1e-12)

    tr_ref = fp.diagnose_tropopause(
        ds["t"],
        surface_pressure=ds["sp"],
        hybrid_coefficients=(ak, bk),
        auto_stream=False,
    )
    tr_c2 = fp.diagnose_tropopause(
        ds["t"],
        surface_pressure=ds["sp"],
        hybrid_coefficients=(ak, bk),
        chunks=2,
        auto_stream=False,
    )
    assert th_counts[-1] == 2
    np.testing.assert_allclose(
        tr_c2["pressure"].values, tr_ref["pressure"].values, rtol=1e-11, atol=1e-12
    )

    omega_da = xr.DataArray(
        np.full_like(ds["t"].values, -0.05), dims=ds["t"].dims, coords=ds["t"].coords
    )
    w_ref = vthermo.diagnose_vertical_velocity(
        omega_da,
        temperature=ds["t"],
        specific_humidity=ds["q"],
        surface_pressure=ds["sp"],
        hybrid_coefficients=(ak, bk),
    )
    w_c2 = vthermo.diagnose_vertical_velocity(
        omega_da,
        temperature=ds["t"],
        specific_humidity=ds["q"],
        surface_pressure=ds["sp"],
        hybrid_coefficients=(ak, bk),
        chunks=2,  # type: ignore[arg-type]
    )
    assert th_counts[-1] == 2
    np.testing.assert_allclose(w_c2.values, w_ref.values, rtol=1e-11, atol=1e-12)

    ctv_ref = fp.ctvtot(ds["t"], ds["q"])
    ctv_c2 = fp.ctvtot(ds["t"], ds["q"], chunks=2)
    assert th_counts[-1] == 2
    np.testing.assert_allclose(ctv_c2.values, ctv_ref.values, rtol=1e-11, atol=1e-12)

    ept_ref = fp.gpept(ds["t"], surface_pressure=ds["sp"], hybrid_coefficients=(ak, bk))
    ept_c2 = fp.gpept(
        ds["t"], surface_pressure=ds["sp"], hybrid_coefficients=(ak, bk), chunks=2
    )  # type: ignore[arg-type]
    assert th_counts[-1] == 2
    np.testing.assert_allclose(ept_c2.values, ept_ref.values, rtol=1e-11, atol=1e-12)

    z3d = xr.DataArray(
        np.broadcast_to(
            np.linspace(150_000.0, 2_000.0, 6)[None, :, None, None], ds["t"].shape
        ).copy(),
        dims=ds["t"].dims,
        coords=ds["t"].coords,
    )
    orog_da = xr.DataArray(np.full((4, 8), 100.0), dims=("latitude", "longitude"))
    srh_ref = fp.diagnose_srh(
        ds["u"],
        ds["v"],
        orography_geopotential=orog_da,
        temperature=ds["t"],
        specific_humidity=ds["q"],
        geopotential=z3d,
        storm_u=xr.DataArray(
            np.full((4, 4, 8), 2.0), dims=("time", "latitude", "longitude")
        ),
        storm_v=xr.DataArray(
            np.full((4, 4, 8), 1.0), dims=("time", "latitude", "longitude")
        ),
        surface_pressure=ds["sp"],
        hybrid_coefficients=(ak, bk),
        auto_stream=False,
    )
    srh_c2 = fp.diagnose_srh(
        ds["u"],
        ds["v"],
        orography_geopotential=orog_da,
        temperature=ds["t"],
        specific_humidity=ds["q"],
        geopotential=z3d,
        storm_u=xr.DataArray(
            np.full((4, 4, 8), 2.0), dims=("time", "latitude", "longitude")
        ),
        storm_v=xr.DataArray(
            np.full((4, 4, 8), 1.0), dims=("time", "latitude", "longitude")
        ),
        surface_pressure=ds["sp"],
        hybrid_coefficients=(ak, bk),
        chunks=2,
        auto_stream=False,
    )
    assert th_counts[-1] == 2
    np.testing.assert_allclose(
        srh_c2["srh"].values, srh_ref["srh"].values, rtol=1e-11, atol=1e-12
    )

    # 5. sl3d & remap_927 chunks validation and int chunking
    sl_counts = _install_chunk_spy(monkeypatch, vsl3d, "_leading_chunk_selections")
    q_lat = np.array([10.0, -10.0])
    q_lon = np.array([30.0, 90.0])
    q_lev = np.array([50_000.0, 70_000.0])
    bad_sl_chunks: tuple[Any, ...] = (True, -5, {"time": None, "bad_dim": 2})
    for bad_sl in bad_sl_chunks:
        with pytest.raises(ValueError):
            fp.interpolate_3d_points(
                ds["t"],
                lat=q_lat,
                lon=q_lon,
                level=q_lev,
                surface_pressure=ds["sp"],
                hybrid_coefficients=(ak, bk),
                chunks=bad_sl,
            )
    sl_ref = fp.interpolate_3d_points(
        ds["t"],
        lat=q_lat,
        lon=q_lon,
        level=q_lev,
        surface_pressure=ds["sp"],
        hybrid_coefficients=(ak, bk),
    )
    sl_c2 = fp.interpolate_3d_points(
        ds["t"],
        lat=q_lat,
        lon=q_lon,
        level=q_lev,
        surface_pressure=ds["sp"],
        hybrid_coefficients=(ak, bk),
        chunks=2,
    )
    assert sl_counts[-1] == 2
    np.testing.assert_allclose(
        sl_c2.values, sl_ref.values, rtol=1e-11, atol=1e-12, equal_nan=True
    )
    sl_null = fp.interpolate_3d_points(
        ds["t"],
        lat=q_lat,
        lon=q_lon,
        level=q_lev,
        surface_pressure=ds["sp"],
        hybrid_coefficients=(ak, bk),
        chunks={"time": None},
    )
    np.testing.assert_allclose(
        sl_null.values, sl_ref.values, rtol=1e-11, atol=1e-12, equal_nan=True
    )

    # remap_927 validation (chunks=True/-5/{"time": None}/chunks=2)
    rm_counts = _install_chunk_spy(monkeypatch, vremap, "leading_chunk_selections")
    for bad in (True, -5):
        with pytest.raises(ValueError):
            fp.remap_model_levels_3d(
                ds,
                target_hybrid_coefficients=(ak, bk),
                chunks=bad,
            )
    rm_ref = fp.remap_model_levels_3d(ds, target_hybrid_coefficients=(ak, bk))
    rm_c2 = fp.remap_model_levels_3d(ds, target_hybrid_coefficients=(ak, bk), chunks=2)
    assert rm_counts[-1] == 2
    np.testing.assert_allclose(
        rm_c2["t"].values, rm_ref["t"].values, rtol=1e-11, atol=1e-12
    )
    rm_null = fp.remap_model_levels_3d(
        ds, target_hybrid_coefficients=(ak, bk), chunks={"time": None}
    )
    np.testing.assert_allclose(
        rm_null["t"].values, rm_ref["t"].values, rtol=1e-11, atol=1e-12
    )


def test_vertical_velocity_div_none_horizontal_chunks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ak, bk = _exact_l6_hybrid()
    nt, nlev, nlat, nlon = 2, 6, 4, 8
    from fullpos.grids import regular_latlon_grid

    lats = np.linspace(60.0, -60.0, nlat, dtype=np.float64)
    lons = np.linspace(0.0, 315.0, nlon, dtype=np.float64)
    grid_obj = regular_latlon_grid(latitudes=lats, longitudes=lons)
    rng = np.random.default_rng(441)
    u = xr.DataArray(
        rng.normal(5.0, 2.0, size=(nt, nlev, nlat, nlon)),
        dims=("time", "level", "lat", "lon"),
        coords={
            "time": np.arange(nt),
            "level": np.arange(1, nlev + 1),
            "lat": lats,
            "lon": lons,
        },
    )
    v = xr.DataArray(
        rng.normal(0.0, 2.0, size=(nt, nlev, nlat, nlon)),
        dims=("time", "level", "lat", "lon"),
        coords=u.coords,
    )
    sp = xr.DataArray(
        np.full((nt, nlat, nlon), 100_000.0),
        dims=("time", "lat", "lon"),
        coords={"time": np.arange(nt), "lat": lats, "lon": lons},
    )

    ref = fp.vertical_velocity(
        u=u,
        v=v,
        grid=grid_obj,
        hybrid_coefficients=(ak, bk),
        surface_pressure=sp,
        auto_stream=False,
    )

    # Streaming mode with horizontal chunks={'lat': 2} and div=None must NOT crash
    vv_counts = _install_chunk_spy(monkeypatch, vv, "_leading_chunk_selections")
    stream_out = fp.vertical_velocity(
        u=u,
        v=v,
        grid=grid_obj,
        hybrid_coefficients=(ak, bk),
        surface_pressure=sp,
        chunks={"lat": 2, "level": 2},
        auto_stream=True,
    )
    assert vv_counts[-1] == 1, (
        f"streaming with div=None must keep complete horizontal grid; got {vv_counts}"
    )
    np.testing.assert_allclose(
        stream_out.values, ref.values, rtol=1e-11, atol=1e-12, equal_nan=True
    )

    # Non-streaming with horizontal chunks={'lat': 2} actually splits into 2 chunks cleanly
    eager_h = fp.vertical_velocity(
        u=u,
        v=v,
        grid=grid_obj,
        hybrid_coefficients=(ak, bk),
        surface_pressure=sp,
        chunks={"lat": 2},
        auto_stream=False,
    )
    assert vv_counts[-1] == 2, (
        f"non-streaming horizontal chunks={{'lat': 2}} should yield 2 chunks; got {vv_counts}"
    )
    np.testing.assert_allclose(
        eager_h.values, ref.values, rtol=1e-11, atol=1e-12, equal_nan=True
    )

    # Non-streaming with int chunks=1 splits time into 2 chunks
    eager_int = fp.vertical_velocity(
        u=u,
        v=v,
        grid=grid_obj,
        hybrid_coefficients=(ak, bk),
        surface_pressure=sp,
        chunks=1,
        auto_stream=False,
    )
    assert vv_counts[-1] == 2, (
        f"non-streaming int chunks=1 should yield 2 time chunks; got {vv_counts}"
    )
    np.testing.assert_allclose(
        eager_int.values, ref.values, rtol=1e-11, atol=1e-12, equal_nan=True
    )


# ---------------------------------------------------------------------------
# (f): hybrid_dynamics diagnose_gphpre_extended CF history keeps hd_constants
# ---------------------------------------------------------------------------


def test_diagnose_gphpre_extended_preserves_hd_constants_history_and_f64() -> None:
    ak, bk = _exact_l6_hybrid()
    ps32 = xr.DataArray(
        np.full((2, 3), 100_000.0, dtype=np.float32),
        dims=("lat", "lon"),
    )
    hd = fp.HybridDynamicsConstants(top_pressure_pa=100.0, ndlnpr=1)
    out = fp.diagnose_gphpre_extended(
        ps32,
        ak=ak,
        bk=bk,
        hd_constants=hd,
        keep_attrs=True,
    )
    assert out["presf"].dtype == np.float64
    hist = out["presf"].attrs.get("history", "")
    assert "hd_constants(" in hist
    assert "top_pressure_pa=100.0" in hist
    assert "ndlnpr=1" in hist
