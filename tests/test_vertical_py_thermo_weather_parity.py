from __future__ import annotations

import numpy as np
import pytest
import xarray as xr

import fullpos as fp


def _sample_hybrid(nlev: int = 4) -> tuple[np.ndarray, np.ndarray]:
    if nlev == 4:
        ak = np.array([0.0, 15000.0, 35000.0, 45000.0, 0.0], dtype=np.float64)
        bk = np.array([0.0, 0.0, 0.1, 0.4, 1.0], dtype=np.float64)
        return ak, bk
    eta = np.linspace(0.0, 1.0, nlev + 1)
    bk = np.where(eta <= 0.25, 0.0, np.maximum((eta - 0.25) / 0.75, 0.0) ** 1.5)
    bk[0] = 0.0
    bk[-1] = 1.0
    ak = np.maximum(100_000.0 * (eta - bk), 0.0)
    ak[0] = 0.0
    ak[-1] = 0.0
    return ak, bk


def _make_thermo_profiles():
    ak, bk = _sample_hybrid(4)
    t_vals = np.array([215.0, 245.0, 270.0, 298.0], dtype=np.float64)[
        :, None, None
    ] * np.ones((1, 2, 3), dtype=np.float64)
    t_vals[:, 0, 1] += 1.5
    t_vals[:, 1, 2] -= 1.2
    q_vals = np.array([1e-5, 5e-4, 4e-3, 1.8e-2], dtype=np.float64)[
        :, None, None
    ] * np.ones((1, 2, 3), dtype=np.float64)
    q_vals[:, 1, 0] *= 0.85
    coords = {"hybrid": [1, 2, 3, 4], "lat": [0.0, 1.0], "lon": [10.0, 20.0, 30.0]}
    t_da = xr.DataArray(t_vals, dims=("hybrid", "lat", "lon"), coords=coords, name="t")
    q_da = xr.DataArray(q_vals, dims=("hybrid", "lat", "lon"), coords=coords, name="q")
    sp_da = xr.DataArray(
        np.array(
            [[100000.0, 98000.0, 101000.0], [96000.0, 100500.0, 99000.0]],
            dtype=np.float64,
        ),
        dims=("lat", "lon"),
        coords={"lat": [0.0, 1.0], "lon": [10.0, 20.0, 30.0]},
        attrs={"units": "Pa"},
        name="sp",
    )
    return ak, bk, t_da, q_da, sp_da


# ---------------------------------------------------------------------------
# Issue #196: mass_streamfunction half_pressures midpoint targets & descending
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("axis_kind", ["meridional", "zonal"])
def test_msf_196_half_pressures_midpoint_and_descending_parity(axis_kind: str) -> None:
    p_half_asc = np.array([0.0, 20000.0, 50000.0, 80000.0, 100000.0], dtype=np.float64)
    p_half_desc = p_half_asc[::-1].copy()
    p_mid_asc = 0.5 * (p_half_asc[:-1] + p_half_asc[1:])
    p_full_desc = np.array([90000.0, 65000.0, 35000.0, 10000.0], dtype=np.float64)

    lat = np.linspace(-60.0, 60.0, 4)
    lon = np.linspace(0.0, 270.0, 4)
    grid = fp.regular_latlon_grid(latitudes=lat, longitudes=lon)
    rng = np.random.default_rng(196)
    wind_vals = rng.normal(1.5, 2.0, size=(4, 4, 4))
    v_da = xr.DataArray(
        wind_vals,
        dims=("level", "lat", "lon"),
        coords={"level": np.arange(4), "lat": lat, "lon": lon},
    )

    # 1a. xarray half_pressures default targets -> layer midpoints
    batch_h = fp.mass_streamfunction(
        v_da,
        grid=grid,
        axis=axis_kind,
        lat_min=-45.0,
        lat_max=45.0,
        half_pressures=p_half_asc,
        auto_stream=False,
    )
    stream_h = fp.mass_streamfunction(
        v_da,
        grid=grid,
        axis=axis_kind,
        lat_min=-45.0,
        lat_max=45.0,
        half_pressures=p_half_asc,
        auto_stream=True,
        chunks={"level": 2},
    )
    np.testing.assert_allclose(
        stream_h.coords["pressure"].values, p_mid_asc, rtol=1e-12, atol=1e-12
    )
    np.testing.assert_allclose(
        stream_h.values, batch_h.values, rtol=1e-12, atol=1e-12, equal_nan=True
    )

    # 1b. NumPy half_pressures default targets
    batch_np_psi, batch_np_ax = fp.mass_streamfunction(
        wind_vals,
        grid=grid,
        axis=axis_kind,
        lat_min=-45.0,
        lat_max=45.0,
        half_pressures=p_half_asc,
        vertical_axis=0,
        auto_stream=False,
    )
    stream_np_psi, stream_np_ax = fp.mass_streamfunction(
        wind_vals,
        grid=grid,
        axis=axis_kind,
        lat_min=-45.0,
        lat_max=45.0,
        half_pressures=p_half_asc,
        vertical_axis=0,
        chunks=2,
        auto_stream=True,
    )
    np.testing.assert_allclose(stream_np_ax, batch_np_ax, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(
        stream_np_psi, batch_np_psi, rtol=1e-12, atol=1e-12, equal_nan=True
    )

    # 2a. Descending pressure (xarray + NumPy), target_pressures=None & explicit targets
    b_desc = fp.mass_streamfunction(
        v_da,
        grid=grid,
        axis=axis_kind,
        lat_min=-45.0,
        lat_max=45.0,
        pressure=p_full_desc,
        auto_stream=False,
    )
    s_desc = fp.mass_streamfunction(
        v_da,
        grid=grid,
        axis=axis_kind,
        lat_min=-45.0,
        lat_max=45.0,
        pressure=p_full_desc,
        auto_stream=True,
        chunks={"level": 2},
    )
    np.testing.assert_allclose(
        s_desc.coords["pressure"].values, p_full_desc, rtol=1e-12, atol=1e-12
    )
    np.testing.assert_allclose(
        s_desc.values, b_desc.values, rtol=1e-12, atol=1e-12, equal_nan=True
    )

    b_desc_tgt = fp.mass_streamfunction(
        v_da,
        grid=grid,
        axis=axis_kind,
        lat_min=-45.0,
        lat_max=45.0,
        pressure=p_full_desc,
        target_pressures=[25000.0, 75000.0],
        auto_stream=False,
    )
    s_desc_tgt = fp.mass_streamfunction(
        v_da,
        grid=grid,
        axis=axis_kind,
        lat_min=-45.0,
        lat_max=45.0,
        pressure=p_full_desc,
        target_pressures=[25000.0, 75000.0],
        auto_stream=True,
        chunks={"level": 2},
    )
    np.testing.assert_allclose(
        s_desc_tgt.values, b_desc_tgt.values, rtol=1e-12, atol=1e-12, equal_nan=True
    )

    # 2b. Descending half_pressures (xarray + NumPy)
    bh_desc = fp.mass_streamfunction(
        v_da,
        grid=grid,
        axis=axis_kind,
        lat_min=-45.0,
        lat_max=45.0,
        half_pressures=p_half_desc,
        auto_stream=False,
    )
    sh_desc = fp.mass_streamfunction(
        v_da,
        grid=grid,
        axis=axis_kind,
        lat_min=-45.0,
        lat_max=45.0,
        half_pressures=p_half_desc,
        auto_stream=True,
        chunks={"level": 2},
    )
    np.testing.assert_allclose(
        sh_desc.values, bh_desc.values, rtol=1e-12, atol=1e-12, equal_nan=True
    )

    b_np_desc, _ = fp.mass_streamfunction(
        wind_vals,
        grid=grid,
        axis=axis_kind,
        lat_min=-45.0,
        lat_max=45.0,
        half_pressures=p_half_desc,
        vertical_axis=0,
        auto_stream=False,
    )
    s_np_desc, _ = fp.mass_streamfunction(
        wind_vals,
        grid=grid,
        axis=axis_kind,
        lat_min=-45.0,
        lat_max=45.0,
        half_pressures=p_half_desc,
        vertical_axis=0,
        chunks=2,
        auto_stream=True,
    )
    np.testing.assert_allclose(
        s_np_desc, b_np_desc, rtol=1e-12, atol=1e-12, equal_nan=True
    )


# ---------------------------------------------------------------------------
# Issue #204: cap_saturation_humidity, gpept, gpiet, ctvtot dim/shape checks
# ---------------------------------------------------------------------------


def test_thermo_204_rejects_transposed_and_mismatched_inputs() -> None:
    ak, bk, t_da, q_da, sp_da = _make_thermo_profiles()
    q_tr = q_da.transpose("hybrid", "lon", "lat")
    q_bad = xr.DataArray(
        np.ones((4, 2, 2)),
        dims=("hybrid", "lat", "lon"),
        coords={"hybrid": [1, 2, 3, 4], "lat": [0.0, 1.0], "lon": [10.0, 20.0]},
    )

    for bad_q in (q_tr, q_bad):
        with pytest.raises(ValueError, match="dimensions and shape"):
            fp.cap_saturation_humidity(
                t_da, bad_q, surface_pressure=sp_da, hybrid_coefficients=(ak, bk)
            )
        with pytest.raises(ValueError, match="dimensions and shape"):
            fp.gpiet(t_da, bad_q, surface_pressure=sp_da, hybrid_coefficients=(ak, bk))
        with pytest.raises(ValueError, match="dimensions and shape"):
            fp.ctvtot(t_da, bad_q)

    theta_ok = t_da * 1.1
    for bad_theta in (theta_ok.transpose("hybrid", "lon", "lat"), q_bad):
        with pytest.raises(ValueError, match="dimensions and shape"):
            fp.gpept(
                t_da,
                theta=bad_theta,
                surface_pressure=sp_da,
                hybrid_coefficients=(ak, bk),
            )

    cp_ok = xr.full_like(t_da, 1004.7)
    for bad_cp in (cp_ok.transpose("hybrid", "lon", "lat"), q_bad):
        with pytest.raises(ValueError, match="dimensions and shape"):
            fp.gpiet(
                t_da,
                q_da,
                cp=bad_cp,
                surface_pressure=sp_da,
                hybrid_coefficients=(ak, bk),
            )


# ---------------------------------------------------------------------------
# Issue #248: CAPE lneige/ladae streaming, pp2dint target dims, N-D hPa, PV q
# ---------------------------------------------------------------------------


def test_thermo_248_cape_streaming_lneige_ladae_parity() -> None:
    ak, bk, t_da, q_da, sp_da = _make_thermo_profiles()

    for lneige in (True, False):
        for ladae in (True, False):
            mono = fp.diagnose_cape_cin(
                t_da,
                q_da,
                surface_pressure=sp_da,
                hybrid_coefficients=(ak, bk),
                parcel="surface",
                lneige=lneige,
                ladae=ladae,
                auto_stream=False,
            )
            stream = fp.diagnose_cape_cin(
                t_da,
                q_da,
                surface_pressure=sp_da,
                hybrid_coefficients=(ak, bk),
                parcel="surface",
                lneige=lneige,
                ladae=ladae,
                chunks={"hybrid": 2},
                auto_stream=True,
            )
            for name in mono.data_vars:
                np.testing.assert_allclose(
                    stream[name].values,
                    mono[name].values,
                    rtol=1e-11,
                    atol=1e-12,
                    equal_nan=True,
                )


def test_thermo_248_pressure_pp2dint_transposed_colliding_and_units() -> None:
    ak, bk, t_da, _, sp_da = _make_thermo_profiles()
    tgt_vals = np.array(
        [
            [[35000.0, 75000.0], [40000.0, 80000.0], [45000.0, 85000.0]],
            [[30000.0, 70000.0], [50000.0, 82000.0], [42000.0, 78000.0]],
        ],
        dtype=np.float64,
    )
    tgt_ok = xr.DataArray(
        tgt_vals,
        dims=("lat", "lon", "target_level"),
        coords={"lat": [0.0, 1.0], "lon": [10.0, 20.0, 30.0], "target_level": [0, 1]},
        attrs={"units": "Pa"},
    )
    tgt_tr = tgt_ok.transpose("lon", "lat", "target_level")
    tgt_same_dim = (
        tgt_ok.rename({"target_level": "hybrid"})
        .assign_coords(hybrid=[10, 20])
        .transpose("hybrid", "lat", "lon")
    )
    tgt_hpa = (tgt_ok / 100.0).assign_attrs(units="hPa")

    res_ok = fp.pressure_pp2dint(
        t_da,
        target_pressures=tgt_ok,
        surface_pressure=sp_da,
        hybrid_coefficients=(ak, bk),
    )
    res_tr = fp.pressure_pp2dint(
        t_da,
        target_pressures=tgt_tr,
        surface_pressure=sp_da,
        hybrid_coefficients=(ak, bk),
    )
    res_same = fp.pressure_pp2dint(
        t_da,
        target_pressures=tgt_same_dim,
        surface_pressure=sp_da,
        hybrid_coefficients=(ak, bk),
    )
    res_hpa = fp.pressure_pp2dint(
        t_da,
        target_pressures=tgt_hpa,
        surface_pressure=sp_da,
        hybrid_coefficients=(ak, bk),
    )

    assert res_tr.dims == ("lat", "lon", "target_level")
    assert res_same.dims == ("lat", "lon", "hybrid")
    np.testing.assert_allclose(
        res_tr.values, res_ok.values, rtol=1e-12, atol=1e-12, equal_nan=True
    )
    np.testing.assert_allclose(
        res_same.values, res_ok.values, rtol=1e-12, atol=1e-12, equal_nan=True
    )
    np.testing.assert_allclose(
        res_hpa.values, res_ok.values, rtol=1e-12, atol=1e-12, equal_nan=True
    )


@pytest.mark.parametrize("unit_str", ["hPa", "mb", "hectopascal"])
def test_thermo_diagnostics_248_nd_pressure_units_parity(unit_str: str) -> None:
    _, _, t_da, q_da, _ = _make_thermo_profiles()
    t_lvl = t_da.rename({"hybrid": "level"})
    q_lvl = q_da.rename({"hybrid": "level"})
    p_pa_vals = np.array([20000.0, 50000.0, 75000.0, 95000.0], dtype=np.float64)
    p_1d_pa = xr.DataArray(p_pa_vals, dims=("level",), attrs={"units": "Pa"})
    p_3d_unit = (p_1d_pa / 100.0).broadcast_like(t_lvl).assign_attrs(units=unit_str)

    # diagnose_relative_humidity (eager + chunked)
    rh_1d = fp.diagnose_relative_humidity(t_lvl, q_lvl, pressure=p_1d_pa)
    rh_3d = fp.diagnose_relative_humidity(t_lvl, q_lvl, pressure=p_3d_unit)
    rh_3d_chunked = fp.diagnose_relative_humidity(
        t_lvl, q_lvl, pressure=p_3d_unit, chunks={"lat": 1}
    )
    np.testing.assert_allclose(
        rh_3d.values, rh_1d.values, rtol=1e-11, atol=1e-12, equal_nan=True
    )
    np.testing.assert_allclose(
        rh_3d_chunked.values, rh_1d.values, rtol=1e-11, atol=1e-12, equal_nan=True
    )

    # diagnose_wet_bulb_potential_temperature
    tw_1d = fp.diagnose_wet_bulb_potential_temperature(t_lvl, q_lvl, pressure=p_1d_pa)
    tw_3d = fp.diagnose_wet_bulb_potential_temperature(t_lvl, q_lvl, pressure=p_3d_unit)
    np.testing.assert_allclose(
        tw_3d.values, tw_1d.values, rtol=1e-11, atol=1e-12, equal_nan=True
    )

    # diagnose_cape_cin
    cape_1d = fp.diagnose_cape_cin(t_lvl, q_lvl, pressure=p_1d_pa, parcel="surface")
    cape_3d = fp.diagnose_cape_cin(t_lvl, q_lvl, pressure=p_3d_unit, parcel="surface")
    np.testing.assert_allclose(
        cape_3d["cape"].values,
        cape_1d["cape"].values,
        rtol=1e-11,
        atol=1e-12,
        equal_nan=True,
    )

    # diagnose_tropopause
    tr_1d = fp.diagnose_tropopause(t_lvl, pressure=p_1d_pa, method="wmo")
    tr_3d = fp.diagnose_tropopause(t_lvl, pressure=p_3d_unit, method="wmo")
    np.testing.assert_allclose(
        tr_3d["pressure"].values,
        tr_1d["pressure"].values,
        rtol=1e-11,
        atol=1e-12,
        equal_nan=True,
    )

    # cap_saturation_humidity, gpept, gpiet
    cap_1d = fp.cap_saturation_humidity(t_lvl, q_lvl, pressure=p_1d_pa)
    cap_3d = fp.cap_saturation_humidity(t_lvl, q_lvl, pressure=p_3d_unit)
    np.testing.assert_allclose(
        cap_3d.values, cap_1d.values, rtol=1e-11, atol=1e-12, equal_nan=True
    )

    ept_1d = fp.gpept(t_lvl, pressure=p_1d_pa)
    ept_3d = fp.gpept(t_lvl, pressure=p_3d_unit)
    np.testing.assert_allclose(
        ept_3d.values, ept_1d.values, rtol=1e-11, atol=1e-12, equal_nan=True
    )

    iet_1d = fp.gpiet(t_lvl, q_lvl, pressure=p_1d_pa)
    iet_3d = fp.gpiet(t_lvl, q_lvl, pressure=p_3d_unit)
    np.testing.assert_allclose(
        iet_3d.values, iet_1d.values, rtol=1e-11, atol=1e-12, equal_nan=True
    )


def test_thermo_248_pv_tropopause_validates_specific_humidity() -> None:
    ak, bk, t_da, q_da, sp_da = _make_thermo_profiles()
    pv_da = xr.full_like(t_da, 1.5e-6)
    orog = xr.zeros_like(sp_da)
    cor = xr.full_like(sp_da, 1.0e-4)

    with pytest.raises(ValueError, match="dimensions and shape"):
        fp.diagnose_tropopause(
            t_da,
            surface_pressure=sp_da,
            specific_humidity=q_da.transpose("hybrid", "lon", "lat"),
            orography_geopotential=orog,
            hybrid_coefficients=(ak, bk),
            potential_vorticity=pv_da,
            coriolis=cor,
            method="pv",
        )


# ---------------------------------------------------------------------------
# Issue #249: weather.py isobaricInhPa/hectopascal, explicit ak/bk lnsp/hPa,
#             z_sfc alignment & 4D streaming target_shape
# ---------------------------------------------------------------------------


def test_weather_249_isobaric_inhpa_and_hectopascal_units() -> None:
    p_hpa = np.array([300.0, 500.0, 700.0, 850.0, 1000.0], dtype=np.float64)
    t_prof = np.array([235.0, 255.0, 270.0, 278.0, 288.0], dtype=np.float64)[
        :, None, None
    ] * np.ones((1, 2, 2))
    q_prof = np.array([1e-4, 5e-4, 2e-3, 6e-3, 1.2e-2], dtype=np.float64)[
        :, None, None
    ] * np.ones((1, 2, 2))
    cc_prof = np.array([0.0, 0.2, 0.7, 0.1, 0.0], dtype=np.float64)[
        :, None, None
    ] * np.ones((1, 2, 2))

    t_pa = xr.DataArray(
        t_prof,
        dims=("pressure", "lat", "lon"),
        coords={"pressure": ("pressure", p_hpa * 100.0, {"units": "Pa"})},
    )
    t_inhpa_nounits = xr.DataArray(
        t_prof, dims=("isobaricInhPa", "lat", "lon"), coords={"isobaricInhPa": p_hpa}
    )
    t_hectopascal = xr.DataArray(
        t_prof,
        dims=("level", "lat", "lon"),
        coords={"level": ("level", p_hpa, {"units": "hectopascal"})},
    )

    fz_pa = fp.diagnose_freezing_level(t_pa)
    fz_inhpa = fp.diagnose_freezing_level(t_inhpa_nounits)
    fz_hpa_long = fp.diagnose_freezing_level(t_hectopascal)
    for key in ("height", "height_above_orography", "pressure"):
        np.testing.assert_allclose(
            fz_inhpa[key].values,
            fz_pa[key].values,
            rtol=1e-11,
            atol=1e-12,
            equal_nan=True,
        )
        np.testing.assert_allclose(
            fz_hpa_long[key].values,
            fz_pa[key].values,
            rtol=1e-11,
            atol=1e-12,
            equal_nan=True,
        )

    q_inhpa = xr.DataArray(
        q_prof, dims=("isobaricInhPa", "lat", "lon"), coords={"isobaricInhPa": p_hpa}
    )
    q_pa = xr.DataArray(q_prof, dims=("pressure", "lat", "lon"), coords=t_pa.coords)
    pt_pa = fp.diagnose_precipitation_type(t_pa, specific_humidity=q_pa)
    pt_inhpa = fp.diagnose_precipitation_type(
        t_inhpa_nounits, specific_humidity=q_inhpa
    )
    np.testing.assert_array_equal(pt_inhpa.values, pt_pa.values)

    cc_pa = xr.DataArray(cc_prof, dims=("pressure", "lat", "lon"), coords=t_pa.coords)
    cc_inhpa = xr.DataArray(
        cc_prof, dims=("isobaricInhPa", "lat", "lon"), coords={"isobaricInhPa": p_hpa}
    )
    cc_hpa_long = xr.DataArray(
        cc_prof,
        dims=("level", "lat", "lon"),
        coords={"level": ("level", p_hpa, {"units": "hectopascal"})},
    )
    cb_pa = fp.diagnose_cloud_base(cc_pa, temperature=t_pa)
    cb_inhpa = fp.diagnose_cloud_base(cc_inhpa, temperature=t_inhpa_nounits)
    cb_hpa_long = fp.diagnose_cloud_base(cc_hpa_long, temperature=t_hectopascal)
    for key in ("cloud_base", "ceiling", "cloud_base_pressure", "ceiling_pressure"):
        np.testing.assert_allclose(
            cb_inhpa[key].values,
            cb_pa[key].values,
            rtol=1e-11,
            atol=1e-12,
            equal_nan=True,
        )
        np.testing.assert_allclose(
            cb_hpa_long[key].values,
            cb_pa[key].values,
            rtol=1e-11,
            atol=1e-12,
            equal_nan=True,
        )


def test_weather_249_explicit_ak_bk_normalizes_lnsp_and_hpa_and_4d_streaming() -> None:
    ak = np.array([0.0, 20000.0, 50000.0, 0.0], dtype=np.float64)
    bk = np.array([0.0, 0.0, 0.2, 1.0], dtype=np.float64)
    coords = {"hybrid": [1, 2, 3], "lat": [0.0, 1.0], "lon": [10.0, 20.0]}
    t_hyb = xr.DataArray(
        np.array([240.0, 268.0, 285.0])[:, None, None] * np.ones((1, 2, 2)),
        dims=("hybrid", "lat", "lon"),
        coords=coords,
    )
    cc_hyb = xr.DataArray(
        np.array([0.0, 0.8, 0.2])[:, None, None] * np.ones((1, 2, 2)),
        dims=("hybrid", "lat", "lon"),
        coords=coords,
    )
    sp_pa = xr.DataArray(
        np.array([[100000.0, 95000.0], [98000.0, 101000.0]]),
        dims=("lat", "lon"),
        coords={"lat": [0.0, 1.0], "lon": [10.0, 20.0]},
        attrs={"units": "Pa"},
    )
    sp_hpa = (sp_pa / 100.0).assign_attrs(units="hectopascal")
    lnsp = xr.DataArray(
        np.log(sp_pa.values), dims=("lat", "lon"), coords=sp_pa.coords, name="lnsp"
    )

    fz_pa = fp.diagnose_freezing_level(t_hyb, ak=ak, bk=bk, surface_pressure=sp_pa)
    fz_hpa = fp.diagnose_freezing_level(t_hyb, ak=ak, bk=bk, surface_pressure=sp_hpa)
    fz_lnsp = fp.diagnose_freezing_level(t_hyb, ak=ak, bk=bk, surface_pressure=lnsp)
    for key in ("height", "pressure"):
        np.testing.assert_allclose(
            fz_hpa[key].values,
            fz_pa[key].values,
            rtol=1e-11,
            atol=1e-12,
            equal_nan=True,
        )
        np.testing.assert_allclose(
            fz_lnsp[key].values,
            fz_pa[key].values,
            rtol=1e-11,
            atol=1e-12,
            equal_nan=True,
        )

    cb_pa = fp.diagnose_cloud_base(
        cc_hyb, temperature=t_hyb, ak=ak, bk=bk, surface_pressure=sp_pa
    )
    cb_lnsp = fp.diagnose_cloud_base(
        cc_hyb, temperature=t_hyb, ak=ak, bk=bk, surface_pressure=lnsp
    )
    np.testing.assert_allclose(
        cb_lnsp["cloud_base"].values,
        cb_pa["cloud_base"].values,
        rtol=1e-11,
        atol=1e-12,
        equal_nan=True,
    )

    # Transposed z_sfc & 4D (time, hybrid, lat, lon) streaming with static 2D sp/z_sfc
    z_sfc_ok = xr.DataArray(
        np.array([[0.0, 1000.0], [500.0, 2000.0]]),
        dims=("lat", "lon"),
        coords=sp_pa.coords,
    )
    z_sfc_tr = z_sfc_ok.transpose("lon", "lat")

    fz_z_ok = fp.diagnose_freezing_level(
        t_hyb, ak=ak, bk=bk, surface_pressure=sp_pa, z_sfc=z_sfc_ok
    )
    fz_z_tr = fp.diagnose_freezing_level(
        t_hyb, ak=ak, bk=bk, surface_pressure=sp_pa, z_sfc=z_sfc_tr
    )
    np.testing.assert_allclose(
        fz_z_tr["height"].values,
        fz_z_ok["height"].values,
        rtol=1e-12,
        atol=1e-12,
        equal_nan=True,
    )

    cb_z_ok = fp.diagnose_cloud_base(
        cc_hyb, temperature=t_hyb, ak=ak, bk=bk, surface_pressure=sp_pa, z_sfc=z_sfc_ok
    )
    cb_z_tr = fp.diagnose_cloud_base(
        cc_hyb, temperature=t_hyb, ak=ak, bk=bk, surface_pressure=sp_pa, z_sfc=z_sfc_tr
    )
    np.testing.assert_allclose(
        cb_z_tr["cloud_base"].values,
        cb_z_ok["cloud_base"].values,
        rtol=1e-12,
        atol=1e-12,
        equal_nan=True,
    )

    t_4d = t_hyb.expand_dims(time=[0, 1])
    cc_4d = cc_hyb.expand_dims(time=[0, 1])
    fz_4d_mono = fp.diagnose_freezing_level(
        t_4d, ak=ak, bk=bk, surface_pressure=sp_pa, z_sfc=z_sfc_tr, auto_stream=False
    )
    fz_4d_stream = fp.diagnose_freezing_level(
        t_4d,
        ak=ak,
        bk=bk,
        surface_pressure=sp_pa,
        z_sfc=z_sfc_tr,
        chunks={"hybrid": 2},
        auto_stream=True,
    )
    for key in ("height", "height_above_orography", "pressure"):
        np.testing.assert_allclose(
            fz_4d_stream[key].values,
            fz_4d_mono[key].values,
            rtol=1e-11,
            atol=1e-12,
            equal_nan=True,
        )

    cb_4d_mono = fp.diagnose_cloud_base(
        cc_4d,
        temperature=t_4d,
        ak=ak,
        bk=bk,
        surface_pressure=sp_pa,
        z_sfc=z_sfc_tr,
        auto_stream=False,
    )
    cb_4d_stream = fp.diagnose_cloud_base(
        cc_4d,
        temperature=t_4d,
        ak=ak,
        bk=bk,
        surface_pressure=sp_pa,
        z_sfc=z_sfc_tr,
        chunks={"hybrid": 2},
        auto_stream=True,
    )
    for key in ("cloud_base", "ceiling", "cloud_base_pressure", "ceiling_pressure"):
        np.testing.assert_allclose(
            cb_4d_stream[key].values,
            cb_4d_mono[key].values,
            rtol=1e-11,
            atol=1e-12,
            equal_nan=True,
        )


# ---------------------------------------------------------------------------
# Issue #251: sl3d multi-batch hybrid Dataset & NumPy-path DataArray sp units
# ---------------------------------------------------------------------------


def test_sl3d_251_multi_batch_dataset_and_numpy_sp_units() -> None:
    n_time, n_mem, nlev, nlat, nlon = 2, 3, 4, 5, 6
    ak = np.array([0.0, 20000.0, 50000.0, 80000.0, 0.0], dtype=np.float64)
    bk = np.array([0.0, 0.0, 0.0, 0.2, 1.0], dtype=np.float64)
    lats = np.linspace(40.0, -40.0, nlat)
    lons = np.linspace(0.0, 300.0, nlon)

    rng = np.random.default_rng(251)
    t_data = np.linspace(220.0, 290.0, nlev).reshape(1, 1, nlev, 1, 1) + rng.normal(
        0.0, 1.5, size=(n_time, n_mem, nlev, nlat, nlon)
    )
    sp_data = rng.uniform(96000.0, 102000.0, size=(n_time, n_mem, nlat, nlon))

    ds = xr.Dataset(
        {
            "t": (("time", "member", "hybrid", "lat", "lon"), t_data),
            "q": (
                ("time", "member", "hybrid", "lat", "lon"),
                np.full_like(t_data, 0.005),
            ),
            "sp": (("time", "member", "lat", "lon"), sp_data, {"units": "Pa"}),
        },
        coords={
            "time": [0, 1],
            "member": [0, 1, 2],
            "hybrid": [1, 2, 3, 4],
            "lat": lats,
            "lon": lons,
        },
    )
    q_lat = np.array([10.0, -15.0])
    q_lon = np.array([60.0, 180.0])
    q_lvl = np.array([50000.0, 75000.0])

    ds_out = fp.interpolate_3d_points(
        ds, lat=q_lat, lon=q_lon, level=q_lvl, ak=ak, bk=bk
    )
    da_out = fp.interpolate_3d_points(
        ds["t"], lat=q_lat, lon=q_lon, level=q_lvl, ak=ak, bk=bk, sp=ds["sp"]
    )
    assert ds_out["t"].shape == (n_time, n_mem, 2)
    np.testing.assert_allclose(
        ds_out["t"].values, da_out.values, rtol=1e-11, atol=1e-12, equal_nan=True
    )

    # Chunked multi-batch Dataset + partial-batch sp ("time", "lat", "lon")
    ds_chunk = fp.interpolate_3d_points(
        ds, lat=q_lat, lon=q_lon, level=q_lvl, ak=ak, bk=bk, chunks={"time": 1}
    )
    np.testing.assert_allclose(
        ds_chunk["t"].values, da_out.values, rtol=1e-11, atol=1e-12, equal_nan=True
    )

    ds_partial_sp = ds.assign(
        sp=(("time", "lat", "lon"), sp_data[:, 0], {"units": "Pa"})
    )
    out_partial = fp.interpolate_3d_points(
        ds_partial_sp, lat=q_lat, lon=q_lon, level=q_lvl, ak=ak, bk=bk
    )
    ref_partial = fp.interpolate_3d_points(
        ds_partial_sp["t"],
        lat=q_lat,
        lon=q_lon,
        level=q_lvl,
        ak=ak,
        bk=bk,
        sp=ds_partial_sp["sp"],
    )
    np.testing.assert_allclose(
        out_partial["t"].values,
        ref_partial.values,
        rtol=1e-11,
        atol=1e-12,
        equal_nan=True,
    )

    # NumPy data + DataArray sp in Pa vs hPa vs hectopascal vs lnsp
    t_np = t_data[0, 0]
    sp_pa = xr.DataArray(sp_data[0, 0], dims=("lat", "lon"), attrs={"units": "Pa"})
    sp_hpa = xr.DataArray(
        sp_data[0, 0] / 100.0, dims=("lat", "lon"), attrs={"units": "hPa"}
    )
    sp_hect = xr.DataArray(
        sp_data[0, 0] / 100.0, dims=("lat", "lon"), attrs={"units": "hectopascal"}
    )
    sp_lnsp = xr.DataArray(np.log(sp_data[0, 0]), dims=("lat", "lon"), name="lnsp")

    res_pa = fp.interpolate_3d_points(
        t_np,
        lat=q_lat,
        lon=q_lon,
        level=q_lvl,
        source_lats=lats,
        source_lons=lons,
        ak=ak,
        bk=bk,
        sp=sp_pa,
    )
    for sp_alt in (sp_hpa, sp_hect, sp_lnsp):
        res_alt = fp.interpolate_3d_points(
            t_np,
            lat=q_lat,
            lon=q_lon,
            level=q_lvl,
            source_lats=lats,
            source_lons=lons,
            ak=ak,
            bk=bk,
            sp=sp_alt,
        )
        np.testing.assert_allclose(
            res_alt, res_pa, rtol=1e-11, atol=1e-12, equal_nan=True
        )

    # sample_trajectories with NumPy data + DataArray sp in hPa
    traj_pa = fp.sample_trajectories(
        t_data[:, 0],
        q_lat,
        q_lon,
        q_lvl,
        source_lats=lats,
        source_lons=lons,
        ak=ak,
        bk=bk,
        sp=sp_pa,
    )
    traj_hpa = fp.sample_trajectories(
        t_data[:, 0],
        q_lat,
        q_lon,
        q_lvl,
        source_lats=lats,
        source_lons=lons,
        ak=ak,
        bk=bk,
        sp=sp_hpa,
    )
    np.testing.assert_allclose(
        traj_hpa, traj_pa, rtol=1e-11, atol=1e-12, equal_nan=True
    )
