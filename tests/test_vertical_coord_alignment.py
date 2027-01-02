"""Regression tests for shared vertical labeled coordinate alignment and reindexing."""

from __future__ import annotations

import subprocess
import sys

import numpy as np
import pytest
import xarray as xr

import fullpos as fp
from fullpos._vertical._common import align_labeled_dataarray
from fullpos._xarray_compat import is_dask_array
from fullpos.errors import FullposDimensionError


def _hybrid_ab(nlev: int = 5) -> tuple[np.ndarray, np.ndarray]:
    ak = np.linspace(0.0, 20000.0, nlev + 1, dtype=np.float64)
    ak[-1] = 0.0
    bk = np.linspace(0.0, 1.0, nlev + 1, dtype=np.float64)
    bk[0] = 0.0
    return ak, bk


def _make_hybrid_state(seed: int = 42):
    rng = np.random.default_rng(seed)
    nt, nlev, nlat, nlon = 2, 5, 4, 3
    ak, bk = _hybrid_ab(nlev)
    times = np.array(["2025-01-01", "2025-01-02"], dtype="datetime64[D]")
    lats = np.array([60.0, 20.0, -20.0, -60.0], dtype=np.float64)
    lons = np.array([0.0, 120.0, 240.0], dtype=np.float64)
    levels = np.arange(1, nlev + 1, dtype=np.int64)

    # Strong lat/time gradients so misaligned coordinates produce large numerical errors
    lat_grad = np.linspace(-25.0, 25.0, nlat)[None, None, :, None]
    time_grad = np.array([0.0, 8.0])[:, None, None, None]
    t_vals = (
        250.0
        + np.linspace(-30.0, 35.0, nlev)[None, :, None, None]
        + lat_grad
        + time_grad
        + rng.normal(scale=0.5, size=(nt, nlev, nlat, nlon))
    )
    q_vals = np.clip(
        0.008
        + np.linspace(-0.006, 0.006, nlev)[None, :, None, None]
        + 0.002 * np.linspace(-1.0, 1.0, nlat)[None, None, :, None]
        + rng.uniform(0.0, 0.001, size=(nt, nlev, nlat, nlon)),
        1e-6,
        0.03,
    )
    sp_vals = (
        95000.0
        + np.linspace(-12000.0, 8000.0, nlat)[None, :, None]
        + np.array([0.0, 4000.0])[:, None, None]
        + rng.uniform(-500.0, 500.0, size=(nt, nlat, nlon))
    )
    orog_2d_vals = np.linspace(0.0, 30000.0, nlat * nlon).reshape(nlat, nlon)
    orog_3d_vals = np.stack([orog_2d_vals, orog_2d_vals + 1500.0], axis=0)

    t_da = xr.DataArray(
        t_vals,
        dims=("time", "hybrid", "latitude", "longitude"),
        coords={"time": times, "hybrid": levels, "latitude": lats, "longitude": lons},
        name="t",
        attrs={"units": "K"},
    )
    q_da = xr.DataArray(
        q_vals,
        dims=("time", "hybrid", "latitude", "longitude"),
        coords={"time": times, "hybrid": levels, "latitude": lats, "longitude": lons},
        name="q",
        attrs={"units": "kg kg-1"},
    )
    sp_da = xr.DataArray(
        sp_vals,
        dims=("time", "latitude", "longitude"),
        coords={"time": times, "latitude": lats, "longitude": lons},
        name="sp",
        attrs={"units": "Pa"},
    )
    orog_2d = xr.DataArray(
        orog_2d_vals,
        dims=("latitude", "longitude"),
        coords={"latitude": lats, "longitude": lons},
        name="z",
        attrs={"units": "m2 s-2"},
    )
    orog_3d = xr.DataArray(
        orog_3d_vals,
        dims=("time", "latitude", "longitude"),
        coords={"time": times, "latitude": lats, "longitude": lons},
        name="z",
        attrs={"units": "m2 s-2"},
    )
    return {
        "ak": ak,
        "bk": bk,
        "times": times,
        "lats": lats,
        "lons": lons,
        "t": t_da,
        "q": q_da,
        "sp": sp_da,
        "orog_2d": orog_2d,
        "orog_3d": orog_3d,
    }


def test_vertical_interpolate_transposed_and_reversed_surface_pressure_eager_and_dask():
    pytest.importorskip("dask.array")
    st = _make_hybrid_state(seed=101)
    levels = [50000.0, 85000.0]

    ref = fp.vertical_interpolate(
        st["t"],
        target="pressure",
        levels=levels,
        hybrid_coefficients=(st["ak"], st["bk"]),
        surface_pressure=st["sp"],
    )

    sp_transposed = st["sp"].transpose("time", "longitude", "latitude")
    sp_rev_lat = st["sp"].isel(latitude=slice(None, None, -1))
    sp_rev_both_t = (
        st["sp"]
        .isel(time=slice(None, None, -1), latitude=slice(None, None, -1))
        .transpose("longitude", "time", "latitude")
    )

    for cand in (sp_transposed, sp_rev_lat, sp_rev_both_t):
        got = fp.vertical_interpolate(
            st["t"],
            target="pressure",
            levels=levels,
            hybrid_coefficients=(st["ak"], st["bk"]),
            surface_pressure=cand,
        )
        np.testing.assert_allclose(got.values, ref.values, rtol=1e-12, atol=1e-12)

    # Dask lazy path: transposed + reversed latitude and time stays lazy and matches eager
    t_lazy = st["t"].chunk({"time": 1, "latitude": 2})
    sp_lazy = sp_rev_both_t.chunk({"time": 1, "latitude": 2})
    got_lazy = fp.vertical_interpolate(
        t_lazy,
        target="pressure",
        levels=levels,
        hybrid_coefficients=(st["ak"], st["bk"]),
        surface_pressure=sp_lazy,
    )
    assert is_dask_array(got_lazy.data)
    np.testing.assert_allclose(
        got_lazy.compute().values, ref.values, rtol=1e-12, atol=1e-12
    )


def test_diagnostics_transposed_and_reversed_orography():
    st = _make_hybrid_state(seed=102)
    levels = [50000.0, 85000.0]

    # 1. diagnose_geopotential with transposed & reversed 2D (time-invariant) and 3D orography
    ref_z_2d = fp.diagnose_geopotential(
        st["t"],
        levels=levels,
        surface_pressure=st["sp"],
        orography_geopotential=st["orog_2d"],
        hybrid_coefficients=(st["ak"], st["bk"]),
        specific_humidity=st["q"],
    )
    orog_2d_t_rev = (
        st["orog_2d"]
        .isel(latitude=slice(None, None, -1))
        .transpose("longitude", "latitude")
    )
    got_z_2d = fp.diagnose_geopotential(
        st["t"],
        levels=levels,
        surface_pressure=st["sp"].isel(latitude=slice(None, None, -1)),
        orography_geopotential=orog_2d_t_rev,
        hybrid_coefficients=(st["ak"], st["bk"]),
        specific_humidity=st["q"],
    )
    np.testing.assert_allclose(got_z_2d.values, ref_z_2d.values, rtol=1e-12, atol=1e-12)

    ref_z_3d = fp.diagnose_geopotential(
        st["t"],
        levels=levels,
        surface_pressure=st["sp"],
        orography_geopotential=st["orog_3d"],
        hybrid_coefficients=(st["ak"], st["bk"]),
    )
    orog_3d_t_rev = (
        st["orog_3d"]
        .isel(time=slice(None, None, -1), latitude=slice(None, None, -1))
        .transpose("time", "longitude", "latitude")
    )
    got_z_3d = fp.diagnose_geopotential(
        st["t"],
        levels=levels,
        surface_pressure=st["sp"],
        orography_geopotential=orog_3d_t_rev,
        hybrid_coefficients=(st["ak"], st["bk"]),
    )
    np.testing.assert_allclose(got_z_3d.values, ref_z_3d.values, rtol=1e-12, atol=1e-12)

    # 2. diagnose_msl with transposed & reversed orography and surface_pressure
    ref_msl = fp.diagnose_msl(
        st["sp"],
        temperature=st["t"],
        orography_geopotential=st["orog_2d"],
        hybrid_coefficients=(st["ak"], st["bk"]),
    )
    got_msl = fp.diagnose_msl(
        st["sp"]
        .isel(latitude=slice(None, None, -1))
        .transpose("time", "longitude", "latitude"),
        temperature=st["t"],
        orography_geopotential=orog_2d_t_rev,
        hybrid_coefficients=(st["ak"], st["bk"]),
    )
    np.testing.assert_allclose(got_msl.values, ref_msl.values, rtol=1e-12, atol=1e-12)

    # 3. diagnose_potential_vorticity accepts transposed surface_pressure and coriolis
    #    with matching coordinate orientation, and rejects reversed-latitude surface_pressure
    rng = np.random.default_rng(103)
    pv_grid = fp.grids.parse_grid("F2")
    pv_nlat, pv_nlon = pv_grid.nlat, pv_grid.work_nlon
    pv_lats = np.asarray(fp.grids.gaussian_latitudes(pv_nlat), dtype=np.float64)
    pv_lons = np.linspace(0.0, 360.0, pv_nlon, endpoint=False, dtype=np.float64)
    pv_coords = {
        "time": st["times"],
        "hybrid": st["t"].coords["hybrid"].values,
        "latitude": pv_lats,
        "longitude": pv_lons,
    }
    pv_shape = (len(st["times"]), len(st["ak"]) - 1, pv_nlat, pv_nlon)
    u_da = xr.DataArray(
        rng.normal(scale=10.0, size=pv_shape),
        dims=("time", "hybrid", "latitude", "longitude"),
        coords=pv_coords,
        name="u",
    )
    v_da = xr.DataArray(
        rng.normal(scale=10.0, size=pv_shape),
        dims=("time", "hybrid", "latitude", "longitude"),
        coords=pv_coords,
        name="v",
    )
    t_pv = xr.DataArray(
        250.0
        + np.linspace(-30.0, 30.0, pv_shape[1])[None, :, None, None]
        + rng.normal(scale=1.0, size=pv_shape),
        dims=("time", "hybrid", "latitude", "longitude"),
        coords=pv_coords,
        name="t",
    )
    sp_pv = xr.DataArray(
        98000.0
        + np.linspace(-4000.0, 4000.0, pv_nlat)[None, :, None]
        + rng.uniform(-500.0, 500.0, size=(len(st["times"]), pv_nlat, pv_nlon)),
        dims=("time", "latitude", "longitude"),
        coords={"time": st["times"], "latitude": pv_lats, "longitude": pv_lons},
        name="sp",
    )
    coriolis_da = xr.DataArray(
        2.0
        * 7.292115e-5
        * np.sin(np.deg2rad(pv_lats))[:, None]
        * np.ones((1, pv_nlon)),
        dims=("latitude", "longitude"),
        coords={"latitude": pv_lats, "longitude": pv_lons},
        name="coriolis",
    )
    q_pv = xr.DataArray(
        np.full(pv_shape, 0.005, dtype=np.float64),
        dims=("time", "hybrid", "latitude", "longitude"),
        coords=pv_coords,
        name="q",
    )
    ref_pv = fp.diagnose_potential_vorticity(
        u=u_da,
        v=v_da,
        temperature=t_pv,
        surface_pressure=sp_pv,
        specific_humidity=q_pv,
        coriolis=coriolis_da,
        source_grid=pv_grid,
        hybrid_coefficients=(st["ak"], st["bk"]),
    )
    got_pv = fp.diagnose_potential_vorticity(
        u=u_da,
        v=v_da,
        temperature=t_pv,
        surface_pressure=sp_pv.transpose("time", "longitude", "latitude"),
        specific_humidity=q_pv,
        coriolis=coriolis_da.transpose("longitude", "latitude"),
        source_grid=pv_grid,
        hybrid_coefficients=(st["ak"], st["bk"]),
    )
    np.testing.assert_allclose(
        got_pv.potential_vorticity.values,
        ref_pv.potential_vorticity.values,
        rtol=1e-12,
        atol=1e-12,
    )
    with pytest.raises(ValueError, match="coordinate|orientation"):
        fp.diagnose_potential_vorticity(
            u=u_da,
            v=v_da,
            temperature=t_pv,
            surface_pressure=sp_pv.isel(latitude=slice(None, None, -1)),
            specific_humidity=q_pv,
            coriolis=coriolis_da,
            source_grid=pv_grid,
            hybrid_coefficients=(st["ak"], st["bk"]),
        )


def test_column_integral_reversed_coords_surface_pressure_and_nd_pressure():
    pytest.importorskip("dask.array")
    st = _make_hybrid_state(seed=104)

    # Hybrid mode with reversed surface_pressure
    ref_hyb = fp.column_integral(
        st["q"],
        hybrid_coefficients=(st["ak"], st["bk"]),
        surface_pressure=st["sp"],
    )
    sp_rev = (
        st["sp"]
        .isel(time=slice(None, None, -1), latitude=slice(None, None, -1))
        .transpose("longitude", "time", "latitude")
    )
    got_hyb = fp.column_integral(
        st["q"],
        hybrid_coefficients=(st["ak"], st["bk"]),
        surface_pressure=sp_rev,
    )
    np.testing.assert_allclose(got_hyb.values, ref_hyb.values, rtol=1e-12, atol=1e-12)

    # N-D pressure mode with reversed latitude & time on pressure
    ak_mid = 0.5 * (st["ak"][:-1] + st["ak"][1:])
    bk_mid = 0.5 * (st["bk"][:-1] + st["bk"][1:])
    p_nd_vals = (
        ak_mid[None, :, None, None]
        + bk_mid[None, :, None, None] * st["sp"].values[:, None, :, :]
    )
    p_nd = xr.DataArray(
        p_nd_vals,
        dims=st["q"].dims,
        coords=st["q"].coords,
        name="p",
        attrs={"units": "Pa"},
    )
    p_nd_rev = p_nd.isel(
        time=slice(None, None, -1), latitude=slice(None, None, -1)
    ).transpose("time", "longitude", "hybrid", "latitude")
    ref_p = fp.column_integral(st["q"], pressure=p_nd)
    got_p = fp.column_integral(st["q"], pressure=p_nd_rev)
    np.testing.assert_allclose(got_p.values, ref_p.values, rtol=1e-12, atol=1e-12)

    # Dask-backed input parity
    got_p_lazy = fp.column_integral(
        st["q"].chunk({"time": 1, "latitude": 2}),
        pressure=p_nd_rev.chunk({"time": 1, "latitude": 2}),
    )
    got_p_lazy_vals = (
        got_p_lazy.compute().values
        if is_dask_array(got_p_lazy.data)
        else got_p_lazy.values
    )
    np.testing.assert_allclose(got_p_lazy_vals, ref_p.values, rtol=1e-12, atol=1e-12)


def test_vertical_conservative_remap_reversed_coords_sp_and_half_pressures():
    pytest.importorskip("dask.array")
    st = _make_hybrid_state(seed=105)
    target_p_half = np.array([10000.0, 40000.0, 70000.0, 100000.0], dtype=np.float64)

    # Hybrid mode with reversed surface_pressure
    ref_hyb = fp.vertical_conservative_remap(
        st["t"],
        hybrid_coefficients=(st["ak"], st["bk"]),
        surface_pressure=st["sp"],
        target_half_pressures=target_p_half,
    )
    sp_rev = (
        st["sp"]
        .isel(time=slice(None, None, -1), latitude=slice(None, None, -1))
        .transpose("time", "longitude", "latitude")
    )
    got_hyb = fp.vertical_conservative_remap(
        st["t"],
        hybrid_coefficients=(st["ak"], st["bk"]),
        surface_pressure=sp_rev,
        target_half_pressures=target_p_half,
    )
    np.testing.assert_allclose(got_hyb.values, ref_hyb.values, rtol=1e-12, atol=1e-12)

    # N-D source_half_pressures with reversed latitude & time
    p_half_vals = (
        st["ak"][None, :, None, None]
        + st["bk"][None, :, None, None] * st["sp"].values[:, None, :, :]
    )
    p_half_da = xr.DataArray(
        p_half_vals,
        dims=("time", "half_level", "latitude", "longitude"),
        coords={
            "time": st["times"],
            "half_level": np.arange(len(st["ak"])),
            "latitude": st["lats"],
            "longitude": st["lons"],
        },
        attrs={"units": "Pa"},
    )
    p_half_rev = p_half_da.isel(
        time=slice(None, None, -1), latitude=slice(None, None, -1)
    ).transpose("time", "longitude", "half_level", "latitude")
    ref_nd = fp.vertical_conservative_remap(
        st["t"],
        source_half_pressures=p_half_da,
        target_half_pressures=target_p_half,
    )
    got_nd = fp.vertical_conservative_remap(
        st["t"],
        source_half_pressures=p_half_rev,
        target_half_pressures=target_p_half,
    )
    np.testing.assert_allclose(got_nd.values, ref_nd.values, rtol=1e-12, atol=1e-12)

    # Dask lazy path
    got_nd_lazy = fp.vertical_conservative_remap(
        st["t"].chunk({"time": 1, "latitude": 2}),
        source_half_pressures=p_half_rev.chunk({"time": 1, "latitude": 2}),
        target_half_pressures=target_p_half,
    )
    assert is_dask_array(got_nd_lazy.data)
    np.testing.assert_allclose(
        got_nd_lazy.compute().values, ref_nd.values, rtol=1e-12, atol=1e-12
    )


def test_verderfe_reversed_coords_delph_rdelpf_and_pcorr():
    pytest.importorskip("dask.array")
    rng = np.random.default_rng(106)
    nt, nlev, nlat, nlon = 2, 5, 4, 3
    nh = nlev + 1
    times = np.array([0, 1], dtype=np.int64)
    lats = np.array([60.0, 20.0, -20.0, -60.0], dtype=np.float64)
    lons = np.array([0.0, 120.0, 240.0], dtype=np.float64)

    pin = xr.DataArray(
        rng.normal(size=(nt, nh, nlat, nlon)),
        dims=("time", "half_level", "latitude", "longitude"),
        coords={
            "time": times,
            "half_level": np.arange(nh),
            "latitude": lats,
            "longitude": lons,
        },
    )
    delph_vals = (
        10000.0
        + np.linspace(0.0, 8000.0, nlat)[None, None, :, None]
        + np.array([0.0, 2000.0])[:, None, None, None]
        + rng.uniform(0.0, 500.0, size=(nt, nlev, nlat, nlon))
    )
    delph = xr.DataArray(
        delph_vals,
        dims=("time", "level", "latitude", "longitude"),
        coords={
            "time": times,
            "level": np.arange(nlev),
            "latitude": lats,
            "longitude": lons,
        },
    )
    rdelpf_vals = 1.0 / (
        10000.0
        + np.linspace(0.0, 8000.0, nlat)[None, None, :, None]
        + np.array([0.0, 2000.0])[:, None, None, None]
        + rng.uniform(0.0, 500.0, size=(nt, nh, nlat, nlon))
    )
    rdelpf = xr.DataArray(
        rdelpf_vals,
        dims=("time", "half_level", "latitude", "longitude"),
        coords={
            "time": times,
            "half_level": np.arange(nh),
            "latitude": lats,
            "longitude": lons,
        },
    )
    pcorr = xr.DataArray(
        np.linspace(0.5, 1.5, nt * nlat * nlon).reshape(nt, nlat, nlon),
        dims=("time", "latitude", "longitude"),
        coords={"time": times, "latitude": lats, "longitude": lons},
    )
    deta_ratio = np.ones(nlev, dtype=np.float64)

    ref = fp.verderfe(pin, delph, rdelpf, deta_ratio, pcorr=pcorr)

    delph_rev = delph.isel(
        time=slice(None, None, -1), latitude=slice(None, None, -1)
    ).transpose("time", "longitude", "level", "latitude")
    rdelpf_rev = rdelpf.isel(
        time=slice(None, None, -1), latitude=slice(None, None, -1)
    ).transpose("longitude", "half_level", "time", "latitude")
    pcorr_rev = pcorr.isel(
        time=slice(None, None, -1), latitude=slice(None, None, -1)
    ).transpose("longitude", "time", "latitude")

    got = fp.verderfe(pin, delph_rev, rdelpf_rev, deta_ratio, pcorr=pcorr_rev)
    np.testing.assert_allclose(got.values, ref.values, rtol=1e-12, atol=1e-12)

    got_lazy = fp.verderfe(
        pin.chunk({"time": 1, "latitude": 2}),
        delph_rev.chunk({"time": 1, "latitude": 2}),
        rdelpf_rev.chunk({"time": 1, "latitude": 2}),
        deta_ratio,
        pcorr=pcorr_rev.chunk({"time": 1, "latitude": 2}),
    )
    assert is_dask_array(got_lazy.data)
    np.testing.assert_allclose(
        got_lazy.compute().values, ref.values, rtol=1e-12, atol=1e-12
    )


def test_mass_streamfunction_reversed_coords_surface_pressure_and_barotropic_wind():
    pytest.importorskip("dask.array")
    st = _make_hybrid_state(seed=107)
    grid = fp.regular_latlon_grid(latitudes=st["lats"], longitudes=st["lons"])
    rng = np.random.default_rng(108)
    v_da = xr.DataArray(
        rng.normal(scale=5.0, size=st["t"].shape),
        dims=st["t"].dims,
        coords=st["t"].coords,
        name="v",
    )
    bw_da = xr.DataArray(
        np.linspace(-2.0, 2.0, st["sp"].size).reshape(st["sp"].shape),
        dims=st["sp"].dims,
        coords=st["sp"].coords,
        name="bw",
    )
    target_p = np.array([20000.0, 50000.0, 85000.0], dtype=np.float64)

    ref = fp.mass_streamfunction(
        v_da,
        grid=grid,
        hybrid_coefficients=(st["ak"], st["bk"]),
        surface_pressure=st["sp"],
        barotropic_wind=bw_da,
        target_pressures=target_p,
    )

    sp_rev = (
        st["sp"]
        .isel(time=slice(None, None, -1), latitude=slice(None, None, -1))
        .transpose("time", "longitude", "latitude")
    )
    bw_rev = bw_da.isel(
        time=slice(None, None, -1), latitude=slice(None, None, -1)
    ).transpose("longitude", "time", "latitude")
    got = fp.mass_streamfunction(
        v_da,
        grid=grid,
        hybrid_coefficients=(st["ak"], st["bk"]),
        surface_pressure=sp_rev,
        barotropic_wind=bw_rev,
        target_pressures=target_p,
    )
    np.testing.assert_allclose(
        got.values, ref.values, rtol=1e-12, atol=1e-12, equal_nan=True
    )

    # Chunked/lazy path
    got_chunked = fp.mass_streamfunction(
        v_da.chunk({"time": 1}),
        grid=grid,
        hybrid_coefficients=(st["ak"], st["bk"]),
        surface_pressure=sp_rev.chunk({"time": 1}),
        barotropic_wind=bw_rev.chunk({"time": 1}),
        target_pressures=target_p,
        chunks={"time": 1},
    )
    np.testing.assert_allclose(
        got_chunked.values, ref.values, rtol=1e-12, atol=1e-12, equal_nan=True
    )


def test_align_labeled_dataarray_curvilinear_coords_fast_path_and_errors():
    da_mod = pytest.importorskip("dask.array")
    lats_1d = np.array([40.0, 20.0, 0.0], dtype=np.float64)
    lons_1d = np.array([0.0, 30.0, 60.0, 90.0], dtype=np.float64)
    lon2d, lat2d = np.meshgrid(lons_1d, lats_1d)

    ref = xr.DataArray(
        np.ones((2, 3, 4)),
        dims=("hybrid", "y", "x"),
        coords={
            "y": np.arange(3),
            "x": np.arange(4),
            "latitude": (("y", "x"), lat2d),
            "longitude": (("y", "x"), lon2d),
        },
    )

    # Fast path returns exact object identity when coords already match and dims match
    aux_same = xr.DataArray(
        np.full((3, 4), 100000.0),
        dims=("y", "x"),
        coords={
            "y": ref.coords["y"],
            "x": ref.coords["x"],
            "latitude": (("y", "x"), lat2d),
            "longitude": (("y", "x"), lon2d),
        },
    )
    out_same = align_labeled_dataarray(
        ref, aux_same, target_dims=("y", "x"), name="surface_pressure"
    )
    assert out_same is aux_same

    # Transposed 2D curvilinear coords match after aligning dimension order
    aux_transposed = aux_same.transpose("x", "y")
    out_t = align_labeled_dataarray(
        ref, aux_transposed, target_dims=("y", "x"), name="surface_pressure"
    )
    assert out_t.dims == ("y", "x")

    # Mismatched 2D curvilinear coordinate values raise clear ValueError naming field & coord
    aux_bad_2d = xr.DataArray(
        np.full((3, 4), 100000.0),
        dims=("y", "x"),
        coords={
            "y": np.arange(3),
            "x": np.arange(4),
            "latitude": (("y", "x"), lat2d + 1.0),
            "longitude": (("y", "x"), lon2d),
        },
    )
    with pytest.raises(ValueError, match=r"surface_pressure.*latitude"):
        align_labeled_dataarray(
            ref, aux_bad_2d, target_dims=("y", "x"), name="surface_pressure"
        )

    # Non-overlapping 1D coordinate labels raise clear ValueError naming field & coord
    aux_missing_label = xr.DataArray(
        np.full((3, 4), 100000.0),
        dims=("y", "x"),
        coords={"y": np.array([10, 20, 30]), "x": np.arange(4)},
    )
    with pytest.raises(ValueError, match=r"surface_pressure.*'y'"):
        align_labeled_dataarray(
            ref, aux_missing_label, target_dims=("y", "x"), name="surface_pressure"
        )

    # Duplicate coordinate labels on aux raise clear ValueError instead of ambiguous .sel
    aux_dup = xr.DataArray(
        np.full((3, 4), 100000.0),
        dims=("y", "x"),
        coords={"y": np.array([0, 0, 2]), "x": np.arange(4)},
    )
    with pytest.raises(ValueError, match=r"surface_pressure.*'y'.*duplicate"):
        align_labeled_dataarray(
            ref, aux_dup, target_dims=("y", "x"), name="surface_pressure"
        )

    # Unknown (nan) Dask chunk expansion raises FullposDimensionError
    mask = da_mod.from_array(np.array([True, True]), chunks=2)
    ref_unk = xr.DataArray(
        da_mod.ones((2, 2, 3, 4), chunks=(2, 2, 3, 4))[mask, :, :, :],
        dims=("time", "hybrid", "y", "x"),
    )
    aux_static = xr.DataArray(np.ones((3, 4)), dims=("y", "x"))
    with pytest.raises(FullposDimensionError, match=r"compute_chunk_sizes"):
        align_labeled_dataarray(
            ref_unk,
            aux_static,
            target_dims=("time", "y", "x"),
            name="orography_geopotential",
            allow_broadcast=True,
        )


def test_vertical_common_keeps_fullpos_grids_unloaded():
    code = (
        "import sys; "
        "import fullpos._vertical._common; "
        "assert 'fullpos.grids' not in sys.modules, 'fullpos.grids was eagerly imported'"
    )
    res = subprocess.run(
        [sys.executable, "-B", "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, res.stderr
