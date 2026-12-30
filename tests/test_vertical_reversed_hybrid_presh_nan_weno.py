"""Comprehensive regression tests for Issue #463 (reversed hybrid, presh[nlev], thin-layer, NaN/WENO, P2)."""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import xarray as xr

import fullpos as fp
from fullpos._vertical._level_order import pressure_levels_reversed

TOL_F64: dict[str, float] = {"rtol": 1e-11, "atol": 1e-12}


def _sample_hybrid_l8() -> tuple[np.ndarray, np.ndarray]:
    ak = np.array(
        [0.0, 2000.0, 6000.0, 12000.0, 16000.0, 12000.0, 6000.0, 2000.0, 0.0],
        dtype=np.float64,
    )
    bk = np.array([0.0, 0.0, 0.02, 0.10, 0.25, 0.45, 0.70, 0.88, 1.0], dtype=np.float64)
    return ak, bk


def _make_hybrid_dataset(
    *,
    reversed_order: bool = False,
    n_time: int = 2,
    nlat: int = 8,
    nlon: int = 16,
) -> tuple[xr.Dataset, np.ndarray, np.ndarray]:
    ak, bk = _sample_hybrid_l8()
    nlev = ak.size - 1
    eta = (np.arange(nlev, dtype=np.float64) + 0.5) / nlev

    lat = fp.grids.gaussian_latitudes(nlat)
    lon = fp.grids.regular_longitudes(nlon)
    time = np.arange(n_time, dtype=np.int64)

    ps = np.full((n_time, nlat, nlon), 100_500.0, dtype=np.float64)
    if nlat > 1:
        ps[:, 1, :] = 97_200.0
    if nlon > 2:
        ps[:, :, 2] = 101_800.0
    orog = np.broadcast_to(
        np.linspace(0.0, 3500.0, nlon)[None, None, :], (n_time, nlat, nlon)
    ).copy()

    # Smooth monotonic profiles so theta/T/PV/height targets are well-bracketed.
    t_1d = 212.0 + 82.0 * eta
    q_1d = 1.0e-5 + 1.2e-2 * (eta**2.2)
    u_1d = 30.0 - 22.0 * eta
    v_1d = -6.0 + 14.0 * eta
    o3_1d = 5.0e-6 * np.exp(-3.0 * eta)

    shape = (n_time, nlev, nlat, nlon)
    lat_rad = np.deg2rad(lat)[None, None, :, None]
    lon_rad = np.deg2rad(lon)[None, None, None, :]
    t_arr = (
        np.broadcast_to(t_1d[None, :, None, None], shape)
        + 2.5 * np.cos(lat_rad)
        + 1.0 * np.sin(lon_rad)
    )
    q_arr = np.broadcast_to(q_1d[None, :, None, None], shape) * (
        1.0 + 0.05 * np.sin(lon_rad)
    )
    u_arr = np.broadcast_to(u_1d[None, :, None, None], shape) + 2.0 * np.sin(lat_rad)
    v_arr = np.broadcast_to(v_1d[None, :, None, None], shape) + 1.5 * np.cos(lon_rad)
    o3_arr = np.broadcast_to(o3_1d[None, :, None, None], shape)

    if reversed_order:
        ak = ak[::-1].copy()
        bk = bk[::-1].copy()
        t_arr = t_arr[:, ::-1, :, :].copy()
        q_arr = q_arr[:, ::-1, :, :].copy()
        u_arr = u_arr[:, ::-1, :, :].copy()
        v_arr = v_arr[:, ::-1, :, :].copy()
        o3_arr = o3_arr[:, ::-1, :, :].copy()

    dims4 = ("time", "hybrid", "latitude", "longitude")
    coords: dict[str, Any] = {
        "time": time,
        "hybrid": np.arange(1, nlev + 1, dtype=np.int64),
        "latitude": lat,
        "longitude": lon,
    }
    ds = xr.Dataset(
        {
            "t": (dims4, t_arr),
            "q": (dims4, q_arr),
            "u": (dims4, u_arr),
            "v": (dims4, v_arr),
            "o3": (dims4, o3_arr),
            "sp": (("time", "latitude", "longitude"), ps),
            "z": (("time", "latitude", "longitude"), orog),
        },
        coords=coords,
    )
    return ds, ak, bk


def test_group1_all_9_vertical_interpolate_targets_and_msl_reversed_hybrid() -> None:
    ds_top, ak_top, bk_top = _make_hybrid_dataset(reversed_order=False)
    ds_rev, ak_rev, bk_rev = _make_hybrid_dataset(reversed_order=True)
    nlev = ak_top.size - 1
    ak_tgt, bk_tgt = ak_top[::2].copy(), bk_top[::2].copy()
    if ak_tgt.size < 3:
        ak_tgt, bk_tgt = ak_top.copy(), bk_top.copy()

    target_cases: list[tuple[str, dict[str, Any], list[str]]] = [
        (
            "pressure",
            {"levels": [30_000.0, 70_000.0], "variables": ["t", "u", "v", "q", "o3"]},
            ["t", "u", "v", "q", "o3"],
        ),
        (
            "potential_temperature",
            {"levels": [310.0, 340.0], "variables": ["t", "u", "v", "q", "o3"]},
            ["t", "u", "v", "q", "o3"],
        ),
        (
            "potential_vorticity",
            {"levels": [2.0, 4.0], "variables": ["t", "u", "v", "q"]},
            ["t", "u", "v", "q"],
        ),
        (
            "temperature",
            {"levels": [240.0, 270.0], "variables": ["u", "v", "q"]},
            ["u", "v", "q"],
        ),
        (
            "height_above_orography",
            {"levels": [1500.0, 4500.0], "variables": ["t", "u", "v", "q"]},
            ["t", "u", "v", "q"],
        ),
        (
            "height_above_sea",
            {"levels": [2000.0, 5000.0], "variables": ["t", "u", "v", "q"]},
            ["t", "u", "v", "q"],
        ),
        (
            "flight_level",
            {"levels": [50.0, 180.0], "variables": ["t", "u", "v", "q"]},
            ["t", "u", "v", "q"],
        ),
        (
            "eta",
            {"levels": [2, 6], "variables": ["t", "u", "v", "q"]},
            ["t", "u", "v", "q"],
        ),
        (
            "model_level",
            {
                "target_hybrid_coefficients": (ak_tgt, bk_tgt),
                "variables": ["t", "u", "v", "q"],
            },
            ["t", "u", "v", "q"],
        ),
    ]

    for target, extra_kw, check_vars in target_cases:
        ref = fp.vertical_interpolate(
            ds_top,
            target=target,
            hybrid_coefficients=(ak_top, bk_top),
            surface_pressure=ds_top["sp"],
            auto_stream=False,
            **extra_kw,
        )
        for stream_kw in (
            {"auto_stream": False},
            {"auto_stream": True, "chunks": {"hybrid": 2, "time": 1}},
            {"auto_stream": True, "chunks": {"hybrid": 1, "time": 1}},
        ):
            got = fp.vertical_interpolate(
                ds_rev,
                target=target,
                hybrid_coefficients=(ak_rev, bk_rev),
                surface_pressure=ds_rev["sp"],
                **extra_kw,
                **stream_kw,
            )
            for var in check_vars:
                got_vals = got[var].values
                ref_vals = ref[var].values
                # For eta target, level numbers [2, 6] are top-down in ref and index-based in rev when raw;
                # ensure values match the matching physical eta levels if ordered or identical for non-eta.
                if target == "eta":
                    got_mapped = fp.vertical_interpolate(
                        ds_rev,
                        target="eta",
                        levels=[nlev + 1 - 2, nlev + 1 - 6],
                        variables=check_vars,
                        hybrid_coefficients=(ak_rev, bk_rev),
                        surface_pressure=ds_rev["sp"],
                        **stream_kw,
                    )
                    np.testing.assert_allclose(
                        got_mapped[var].values,
                        ref_vals,
                        equal_nan=True,
                        err_msg=f"target={target}, var={var}, stream={stream_kw}",
                        **TOL_F64,
                    )
                else:
                    np.testing.assert_allclose(
                        got_vals,
                        ref_vals,
                        equal_nan=True,
                        err_msg=f"target={target}, var={var}, stream={stream_kw}",
                        **TOL_F64,
                    )

    # Tight memory budget streaming on reversed hybrid
    with fp.resource_budget(max_mem=1024):
        got_budget = fp.vertical_interpolate(
            ds_rev,
            target="pressure",
            levels=[30_000.0, 70_000.0],
            variables=["t", "q"],
            hybrid_coefficients=(ak_rev, bk_rev),
            surface_pressure=ds_rev["sp"],
            auto_stream=True,
        )
    ref_p = fp.vertical_interpolate(
        ds_top,
        target="pressure",
        levels=[30_000.0, 70_000.0],
        variables=["t", "q"],
        hybrid_coefficients=(ak_top, bk_top),
        surface_pressure=ds_top["sp"],
        auto_stream=False,
    )
    for var in ("t", "q"):
        np.testing.assert_allclose(
            got_budget[var].values, ref_p[var].values, equal_nan=True, **TOL_F64
        )

    # diagnose_msl reversed hybrid parity (monolithic + chunked)
    msl_ref = fp.diagnose_msl(
        ds_top["sp"],
        orography_geopotential=ds_top["z"],
        temperature=ds_top["t"],
        hybrid_coefficients=(ak_top, bk_top),
    )
    for msl_kw in ({}, {"chunks": {"time": 1}}):
        msl_rev = fp.diagnose_msl(
            ds_rev["sp"],
            orography_geopotential=ds_rev["z"],
            temperature=ds_rev["t"],
            hybrid_coefficients=(ak_rev, bk_rev),
            **msl_kw,
        )
        np.testing.assert_allclose(
            msl_rev.values, msl_ref.values, equal_nan=True, **TOL_F64
        )


def test_group2_presh_nlev_preserved_across_all_6_python_apis() -> None:
    # Non-surface upper-air hybrid subset: bk[-1] = 0.7 < 1.0
    ak = np.array([1000.0, 5000.0, 9000.0, 12_000.0], dtype=np.float64)
    bk = np.array([0.0, 0.2, 0.45, 0.7], dtype=np.float64)
    ps_arr = np.array([[100_000.0, 95_000.0]], dtype=np.float64)
    t_arr = np.broadcast_to(
        np.array([220.0, 245.0, 270.0])[:, None, None], (3, 1, 2)
    ).copy()
    q_arr = np.broadcast_to(
        np.array([1.0e-4, 1.0e-3, 5.0e-3])[:, None, None], (3, 1, 2)
    ).copy()

    ps_da = xr.DataArray(ps_arr, dims=("y", "x"))
    t_da = xr.DataArray(t_arr, dims=("hybrid", "y", "x"))
    q_da = xr.DataArray(q_arr, dims=("hybrid", "y", "x"))

    expected_presh_bot = ak[-1] + bk[-1] * ps_arr
    expected_presf = np.stack(
        [
            0.5 * ((ak[k] + bk[k] * ps_arr) + (ak[k + 1] + bk[k + 1] * ps_arr))
            for k in range(3)
        ],
        axis=0,
    )

    # 1. diagnose_gphpre_extended
    ge = fp.diagnose_gphpre_extended(ps_da, ak=ak, bk=bk)
    np.testing.assert_allclose(
        ge["presh"].isel(level_half=-1).values, expected_presh_bot, **TOL_F64
    )
    np.testing.assert_allclose(
        ge["presf"].values, np.moveaxis(expected_presf, 0, -1), **TOL_F64
    )

    # 2. diagnose_relative_humidity (mono & slabbed streaming)
    rh_pres = fp.diagnose_relative_humidity(
        t_da,
        q_da,
        pressure=xr.DataArray(expected_presf, dims=("hybrid", "y", "x")),
        auto_stream=False,
    )
    for rh_kw in (
        {"auto_stream": False},
        {"auto_stream": True, "chunks": {"hybrid": 1}},
    ):
        rh_hyb = fp.diagnose_relative_humidity(
            t_da, q_da, surface_pressure=ps_da, hybrid_coefficients=(ak, bk), **rh_kw
        )
        np.testing.assert_allclose(rh_hyb.values, rh_pres.values, **TOL_F64)

    # 3. eta_pressures
    from fullpos import _vertical_native

    ep = _vertical_native.eta_pressures(ak, bk, ps_arr.ravel(), [3.0])
    np.testing.assert_allclose(ep.ravel(), expected_presf[2].ravel(), **TOL_F64)

    # 4. diagnose_seapre (target below subset bottom must clamp cleanly without ps overwrite)
    ak_sea = np.array([1000.0, 5000.0, 9000.0, 10_000.0], dtype=np.float64)
    bk_sea = np.array([0.0, 0.1, 0.2, 0.3], dtype=np.float64)
    idx_sea = fp.diagnose_seapre(
        [20_000.0, 40_000.0],
        hybrid_coefficients=(ak_sea, bk_sea),
        reference_surface_pressure=100_000.0,
    )
    np.testing.assert_array_equal(idx_sea, np.array([2, 3], dtype=np.int32))

    # 5. diagnose_gppwc & diagnose_gptco3 (exact column integral matches explicit presh)
    presh_exp = np.stack([ak[k] + bk[k] * ps_arr for k in range(4)], axis=0)
    presh_da = xr.DataArray(presh_exp, dims=("half_level", "y", "x"))
    gppwc_hyb = fp.diagnose_gppwc(
        q_da, hybrid_coefficients=(ak, bk), surface_pressure=ps_da
    )
    gppwc_ref = fp.diagnose_gppwc(q_da, presh=presh_da)
    np.testing.assert_allclose(gppwc_hyb.values, gppwc_ref.values, **TOL_F64)

    delp_da = xr.DataArray(np.diff(presh_exp, axis=0), dims=("hybrid", "y", "x"))
    gptco3_hyb = fp.diagnose_gptco3(
        q_da, hybrid_coefficients=(ak, bk), surface_pressure=ps_da
    )
    gptco3_ref = fp.diagnose_gptco3(q_da, delp=delp_da)
    np.testing.assert_allclose(gptco3_hyb.values, gptco3_ref.values, **TOL_F64)

    # 6. diagnose_precipitation_type (hybrid bk[-1] < 1.0 matches explicit presf)
    pt_hyb = fp.diagnose_precipitation_type(
        t_da,
        specific_humidity=q_da,
        hybrid_coefficients=(ak, bk),
        surface_pressure=ps_da,
        auto_stream=False,
    )
    pt_pres = fp.diagnose_precipitation_type(
        t_da,
        specific_humidity=q_da,
        pressure=xr.DataArray(expected_presf, dims=("hybrid", "y", "x")),
        auto_stream=False,
    )
    np.testing.assert_array_equal(pt_hyb.values, pt_pres.values)


def test_group3_thin_layer_hydrostatic_and_omega_stability() -> None:
    ak = np.array([100.0, 10_000.0, 10_000.0 * (1.0 + 1.0e-8), 0.0], dtype=np.float64)
    bk = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
    ps = xr.DataArray(np.array([100_000.0], dtype=np.float64), dims=("col",))

    eps = (ak[2] - ak[1]) / ak[1]
    exact_lnpr = np.log1p(eps)
    exact_alph = 0.5 * eps - (eps**2) / 3.0 + (eps**3) / 4.0

    for ndlnpr in (0, 1, 2):
        res = fp.diagnose_gphpre_extended(
            ps, ak=ak, bk=bk, hd_constants={"ndlnpr": ndlnpr}
        )
        assert np.isfinite(res["lnpr"].values[0, 1]) and res["lnpr"].values[0, 1] > 0.0
        assert np.isfinite(res["alph"].values[0, 1]) and res["alph"].values[0, 1] > 0.0
        if ndlnpr == 0:
            np.testing.assert_allclose(
                res["lnpr"].values[0, 1], exact_lnpr, rtol=1e-12, atol=0.0
            )
            np.testing.assert_allclose(
                res["alph"].values[0, 1], exact_alph, rtol=1e-11, atol=0.0
            )

    div = xr.DataArray(
        np.array([[1.0e-5], [2.0e-5], [-1.0e-5]], dtype=np.float64),
        dims=("hybrid", "col"),
    )
    omega = fp.vertical_velocity(
        div=div,
        hybrid_coefficients=(ak, bk),
        surface_pressure=ps,
        output="omega",
        auto_stream=False,
    )
    assert np.all(np.isfinite(omega.values))
    assert omega.values[1, 0] < 0.0 and abs(float(omega.values[1, 0])) < 1.0


def test_group4_nan_and_weno_regressions_python() -> None:
    ds, ak, bk = _make_hybrid_dataset(reversed_order=False, n_time=1, nlat=4, nlon=8)
    t_nan = ds["t"].copy(deep=True)
    q_nan = ds["q"].copy(deep=True)
    t_nan.values[:, :, 0, 0] = np.nan
    q_nan.values[:, :, 0, 0] = np.nan

    # 4a. diagnose_tropopause all 5 modes: all-NaN columns return (-1, NaN, NaN) in mono & streaming
    for mode in ("troplev", "humidity", "wmo", "troplev_layer", "troplev_wmo"):
        for tr_kw in (
            {"auto_stream": False},
            {"auto_stream": True, "chunks": {"hybrid": 2}},
        ):
            out = fp.diagnose_tropopause(
                t_nan,
                specific_humidity=q_nan,
                hybrid_coefficients=(ak, bk),
                surface_pressure=ds["sp"],
                method=mode,
                **tr_kw,
            )
            assert int(out["level_index"].values[0, 0, 0]) == -1, mode
            assert np.isnan(out["pressure"].values[0, 0, 0]), mode
            assert np.isnan(out["temperature"].values[0, 0, 0]), mode

    # 4b. diagnose_srh with TOA T/u/v = NaN stays finite when lower levels are finite
    t_toa = ds["t"].copy(deep=True)
    u_toa = ds["u"].copy(deep=True)
    v_toa = ds["v"].copy(deep=True)
    srh_ref = fp.diagnose_srh(
        u_toa,
        v_toa,
        orography_geopotential=ds["z"],
        temperature=t_toa,
        hybrid_coefficients=(ak, bk),
        surface_pressure=ds["sp"],
    )
    t_toa.values[:, 0, :, :] = np.nan
    u_toa.values[:, 0, :, :] = np.nan
    v_toa.values[:, 0, :, :] = np.nan
    srh_got = fp.diagnose_srh(
        u_toa,
        v_toa,
        orography_geopotential=ds["z"],
        temperature=t_toa,
        hybrid_coefficients=(ak, bk),
        surface_pressure=ds["sp"],
    )
    np.testing.assert_allclose(
        srh_got["srh"].values, srh_ref["srh"].values, equal_nan=True, **TOL_F64
    )

    # 4c. potential_temperature partial NaN in T or q -> NaN in mono & streaming
    t_pnan = ds["t"].copy(deep=True)
    t_pnan.values[:, 3, 0, 0] = np.nan
    for pt_kw in (
        {"auto_stream": False},
        {"auto_stream": True, "chunks": {"hybrid": 2}},
    ):
        pt_out = fp.vertical_interpolate(
            t_pnan,
            target="potential_temperature",
            levels=[310.0],
            hybrid_coefficients=(ak, bk),
            surface_pressure=ds["sp"],
            **pt_kw,
        )
        assert np.isnan(pt_out.values[0, 0, 0, 0])
        assert np.all(np.isfinite(pt_out.values[0, 0, 1:, :]))

    ds_qnan = ds[["t", "q", "sp"]].copy(deep=True)
    ds_qnan["q"].values[:, 2, 0, 1] = np.nan
    for pt_kw in (
        {"auto_stream": False},
        {"auto_stream": True, "chunks": {"hybrid": 2}},
    ):
        pt_qout = fp.vertical_interpolate(
            ds_qnan,
            target="potential_temperature",
            levels=[310.0],
            variables=["t", "q"],
            hybrid_coefficients=(ak, bk),
            surface_pressure=ds_qnan["sp"],
            **pt_kw,
        )
        assert np.isnan(pt_qout["t"].values[0, 0, 0, 1])
        assert np.all(np.isfinite(pt_qout["t"].values[0, 0, 1:, :]))

    # 4d. diagnose_wind_gust NaN propagation
    u10 = np.array([np.nan, 4.0], dtype=np.float64)
    v10 = np.array([0.0, 0.0], dtype=np.float64)
    u_star = np.array([0.5, np.nan], dtype=np.float64)
    gust = fp.diagnose_wind_gust(u10, v10, u_star=u_star)
    assert np.all(np.isnan(gust))

    # 4d2. diagnose_precipitation_type(use_wet_bulb=True) with q=NaN returns 0 (missing), not snow (5)
    t_pt = np.full((3, 1, 1), 273.5, dtype=np.float64)
    q_pt = np.full((3, 1, 1), np.nan, dtype=np.float64)
    p_pt = np.array([50_000.0, 85_000.0, 100_000.0], dtype=np.float64)
    for pt_kw in (
        {"auto_stream": False},
        {"auto_stream": True, "chunks": {"pressure": 1}},
    ):
        pt_nan = fp.diagnose_precipitation_type(
            xr.DataArray(t_pt, dims=("pressure", "y", "x")),
            specific_humidity=xr.DataArray(q_pt, dims=("pressure", "y", "x")),
            pressure=xr.DataArray(p_pt, dims=("pressure",)),
            use_wet_bulb=True,
            **pt_kw,
        )
        assert int(pt_nan.values[0, 0]) == 0, f"pt_kw={pt_kw}"

    # 4e. sl3d WENO constant-offset precision via interpolate_3d_points
    lat = np.linspace(30.0, -30.0, 6, dtype=np.float64)
    lon = np.linspace(0.0, 315.0, 8, dtype=np.float64)
    p = np.array(
        [10_000.0, 20_000.0, 30_000.0, 40_000.0, 50_000.0, 60_000.0], dtype=np.float64
    )
    kk, jj, ii = np.meshgrid(
        np.arange(p.size), np.arange(lat.size), np.arange(lon.size), indexing="ij"
    )
    fld = 1.0e-3 * np.sin(0.3 * (kk + 1) + 0.1 * (jj + 1) + 0.2 * ii)
    da_base = xr.DataArray(
        fld,
        dims=("pressure", "lat", "lon"),
        coords={"pressure": p, "lat": lat, "lon": lon},
    )
    offset = 1.0e5
    da_shift = xr.DataArray(
        offset + fld,
        dims=("pressure", "lat", "lon"),
        coords={"pressure": p, "lat": lat, "lon": lon},
    )
    t_lat = np.array([5.0])
    t_lon = np.array([120.0])
    t_lvl = np.array([34_000.0])
    out_b = fp.interpolate_3d_points(
        da_base, t_lat, t_lon, t_lvl, method="weno", stencil="compact"
    )
    out_s = fp.interpolate_3d_points(
        da_shift, t_lat, t_lon, t_lvl, method="weno", stencil="compact"
    )
    np.testing.assert_allclose(
        float(out_s.values[0]) - offset, float(out_b.values[0]), rtol=1e-9, atol=1e-9
    )


def test_group5_p2_fixes_python() -> None:
    ds_top, ak_top, bk_top = _make_hybrid_dataset(
        reversed_order=False, n_time=1, nlat=4, nlon=8
    )
    ds_rev, ak_rev, bk_rev = _make_hybrid_dataset(
        reversed_order=True, n_time=1, nlat=4, nlon=8
    )
    nlev = ak_top.size - 1

    # 5a. CAPE reversed hybrid level remapping
    cape_top = fp.diagnose_cape_cin(
        ds_top["t"],
        ds_top["q"],
        hybrid_coefficients=(ak_top, bk_top),
        surface_pressure=ds_top["sp"],
        parcel="surface",
    )
    cape_rev = fp.diagnose_cape_cin(
        ds_rev["t"],
        ds_rev["q"],
        hybrid_coefficients=(ak_rev, bk_rev),
        surface_pressure=ds_rev["sp"],
        parcel="surface",
    )
    for k in ("lcl_level", "lfc_level", "el_level"):
        ref_lvl = cape_top[k].values
        exp_lvl = np.where(ref_lvl >= 1, nlev + 1 - ref_lvl, -1)
        np.testing.assert_array_equal(cape_rev[k].values, exp_lvl)

    # 5b. diagnose_column_energy(phi=None, skipna=True) with intermediate NaN
    t_ce = ds_top["t"].copy(deep=True)
    t_ce.values[:, 3, 0, 0] = np.nan
    ce = fp.diagnose_column_energy(
        t_ce,
        ds_top["q"],
        hybrid_coefficients=(ak_top, bk_top),
        surface_pressure=ds_top["sp"],
        skipna=True,
    )
    assert np.all(np.isfinite(ce["dse"].values))

    # 5c. vertical_velocity(skipna=True) with div[0]=NaN
    div_arr = np.full((nlev, 2), 1.0e-5, dtype=np.float64)
    div_arr[0, 0] = np.nan
    div_da = xr.DataArray(div_arr, dims=("hybrid", "col"))
    ps_1d = xr.DataArray(np.array([100_000.0, 100_000.0]), dims=("col",))
    vv_mono = fp.vertical_velocity(
        div=div_da,
        hybrid_coefficients=(ak_top, bk_top),
        surface_pressure=ps_1d,
        output="omega",
        skipna=True,
        auto_stream=False,
    )
    assert np.isnan(vv_mono.values[0, 0])
    assert np.all(np.isfinite(vv_mono.values[1:, 0]))
    vv_stream = fp.vertical_velocity(
        div=div_da,
        hybrid_coefficients=(ak_top, bk_top),
        surface_pressure=ps_1d,
        output="omega",
        skipna=True,
        auto_stream=True,
        chunks={"hybrid": 2},
    )
    np.testing.assert_allclose(
        vv_stream.values, vv_mono.values, equal_nan=True, **TOL_F64
    )

    # 5d. _level_order.pressure_levels_reversed handles NaN endpoints
    assert pressure_levels_reversed(np.array([np.nan, 900.0, 700.0, 500.0, np.nan]))
    assert not pressure_levels_reversed(np.array([np.nan, 300.0, 500.0, 850.0, np.nan]))

    # 5e. column_cumsum & column_integral size-1 ndarray p_top/p_bottom emit no DeprecationWarning
    p_1d = np.array([20_000.0, 50_000.0, 85_000.0], dtype=np.float64)
    vals = xr.DataArray(np.ones((3, 1), dtype=np.float64), dims=("pressure", "col"))
    p_1d_da = xr.DataArray(p_1d, dims=("pressure",))
    pt_1d = np.array([25_000.0], dtype=np.float64)
    pb_1d = np.array([80_000.0], dtype=np.float64)
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always", DeprecationWarning)
        res_cs_stream = fp.vertical.column_cumsum(
            vals,
            pressure=p_1d_da,
            p_top=pt_1d,
            p_bottom=pb_1d,
            chunks={"pressure": 1},
            auto_stream=True,
        )
        res_cs_mono = fp.vertical.column_cumsum(
            vals,
            pressure=p_1d_da,
            p_top=pt_1d,
            p_bottom=pb_1d,
            auto_stream=False,
        )
        res_ci_stream = fp.vertical.column_integral(
            vals,
            pressure=p_1d_da,
            p_top=pt_1d,
            p_bottom=pb_1d,
            chunks={"pressure": 1},
            auto_stream=True,
        )
        res_ci_mono = fp.vertical.column_integral(
            vals,
            pressure=p_1d_da,
            p_top=pt_1d,
            p_bottom=pb_1d,
            auto_stream=False,
        )
    assert np.all(np.isfinite(res_cs_stream.values))
    np.testing.assert_allclose(res_cs_stream.values, res_cs_mono.values, **TOL_F64)
    assert np.all(np.isfinite(res_ci_stream.values))
    np.testing.assert_allclose(res_ci_stream.values, res_ci_mono.values, **TOL_F64)
    dep_msgs = [
        str(w.message) for w in rec if issubclass(w.category, DeprecationWarning)
    ]
    assert not any("ndim > 0" in m for m in dep_msgs), (
        f"Unexpected DeprecationWarning: {dep_msgs}"
    )
