"""Regression tests for Python API contracts, P0 fixes, threading, Dask laziness, and lazy imports."""

from __future__ import annotations

import contextlib
import subprocess
import sys
from typing import Any

import numpy as np
import pytest

import fullpos
from fullpos import (
    ArakawaCGrid,
    Regridder,
    ThermodynamicConstants,
    agrid_to_cgrid,
    bandpass_spectral_filter,
    cap_saturation_humidity,
    cesaro_summation_filter,
    cgrid_divergence,
    cgrid_to_agrid,
    cgrid_vorticity,
    ctvtot,
    diagnose_column_energy,
    diagnose_ivt,
    diagnose_tcwv,
    fpuv2kp,
    generic_spectral_filter,
    gpept,
    gpiet,
    healpix_fit,
    healpix_synthesis,
    healpix_vordiv_synthesis,
    helmholtz_decomposition,
    kinetic_energy_spectrum,
    lam_derivatives,
    lam_derivatives_spectral,
    lam_fit,
    lam_spectral_filter,
    lam_spectral_filter_coeffs,
    lam_spectral_norms,
    lam_synthesis,
    lam_uv_to_vordiv,
    lam_vordiv_to_uv,
    level_specific_spectral_filter,
    ocean_potential_density,
    ocean_vertical_interpolate,
    plan_stream_regrid,
    pressure_pp2dint,
    regrid,
    regrid_staggered_vector,
    regrid_values,
    regrid_zarr,
    remap_model_levels_3d,
    spectral_filter,
    spectral_filter_fused,
    spectral_norms,
    spectral_regrid,
    spectral_regrid_values,
    spectral_streamfunction_velocity_potential,
    stream_regrid,
    vertical_conservative_remap,
    vertical_interpolate,
)
from fullpos._xarray_compat import is_dask_array
from fullpos.filters.spectral import (
    StretchedSpectralFilter,
    apply_stretched_filter,
    build_stretched_filter_matrix,
)
from fullpos.grids import (
    GaussianGrid,
    gaussian_latitudes,
    parse_grid,
    regular_latlon_grid,
)
from fullpos.ocean import ocean_sigma_to_depth
from fullpos.spectral import LamSpectralTransform


def _has_native_backend() -> bool:
    try:
        import fullpos._fullpos_rs  # noqa: F401

        return True
    except ImportError:
        return False


pytestmark = pytest.mark.skipif(
    not _has_native_backend(),
    reason="compiled fullpos._fullpos_rs extension not available",
)


def _gaussian_grid(n_grid: str = "F16") -> GaussianGrid:
    g = parse_grid(n_grid)
    assert isinstance(g, GaussianGrid)
    return g


def _sample_gaussian_da(n_grid: str = "F16", n_lead: int = 2) -> Any:
    xr = pytest.importorskip("xarray")
    g = _gaussian_grid(n_grid)
    lats = gaussian_latitudes(g.nlat)
    lons = np.linspace(0.0, 360.0, g.work_nlon, endpoint=False)
    data = np.arange(n_lead * g.nlat * g.work_nlon, dtype=np.float64).reshape(
        (n_lead, g.nlat, g.work_nlon)
    )
    return xr.DataArray(
        data,
        dims=("level", "latitude", "longitude"),
        coords={"level": np.arange(n_lead), "latitude": lats, "longitude": lons},
        name="t",
        attrs={"GRIB_N": g.n, "GRIB_gridType": "regular_gg", "custom": "keepme"},
    )


def _sample_cgrid(ny: int = 8, nx: int = 12) -> ArakawaCGrid:
    y = np.linspace(10.0, 50.0, ny)
    x = np.linspace(0.0, 60.0, nx)
    lon2d, lat2d = np.meshgrid(x, y)
    return ArakawaCGrid(t_lat=lat2d, t_lon=lon2d, periodic_x=True, north_fold="none")


# ---------------------------------------------------------------------------
# 1. All 6 P0 Fixes
# ---------------------------------------------------------------------------


def test_p0_adjust_vertical_chunk_levels_top_level_export() -> None:
    fn = fullpos.adjust_vertical_chunk_levels
    assert callable(fn)
    assert "adjust_vertical_chunk_levels" in fullpos.__all__


def test_p0_spectral_regrid_forwards_nonlinear(monkeypatch: pytest.MonkeyPatch) -> None:
    import fullpos.interpolation.api as api_mod

    captured: dict[str, Any] = {}

    def _fake_regrid(values: Any, **kwargs: Any) -> Any:
        captured.update(kwargs)
        return values

    monkeypatch.setattr(api_mod, "regrid", _fake_regrid)
    da = _sample_gaussian_da("F16", n_lead=1)
    out = spectral_regrid(
        da, target_grid="F16", nonlinear="missing_if_all_missing", num_threads=2
    )
    assert out is da
    assert captured["nonlinear"] == "missing_if_all_missing"
    assert captured["num_threads"] == 2


def test_p0_regridder_and_api_num_threads_signatures_and_dask_forwarding(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    xr = pytest.importorskip("xarray")
    pytest.importorskip("dask.array")

    src = _gaussian_grid("F16")
    tgt = regular_latlon_grid(lat_step=10.0, lon_step=10.0)
    rg = Regridder(source_grid=src, target_grid=tgt, method="linear")

    arr = np.ones((2, src.nlat, src.work_nlon), dtype=np.float64)
    _ = regrid(
        xr.DataArray(
            arr,
            dims=("level", "latitude", "longitude"),
            coords={
                "level": np.arange(2),
                "latitude": gaussian_latitudes(src.nlat),
                "longitude": np.linspace(0.0, 360.0, src.work_nlon, endpoint=False),
            },
        ),
        target_grid=tgt,
        method="linear",
        num_threads=1,
    )
    _ = rg.apply_values(arr, num_threads=1)
    u_out, v_out = rg.apply_vector(arr, arr, num_threads=1)
    assert u_out.shape == v_out.shape
    _ = rg.apply_chunked(arr, num_threads=1)
    _ = regrid_values(
        arr, source_grid=src, target_grid=tgt, method="linear", num_threads=1
    )
    _ = spectral_regrid_values(arr, source_grid=src, target_grid="F16", num_threads=1)

    src_da = _sample_gaussian_da("F16", n_lead=2)
    dask_da = src_da.chunk({"level": 1})
    seen_threads: list[int | None] = []
    import fullpos._resource_budget as rb_mod

    orig_scoped = rb_mod.scoped_threads

    @contextlib.contextmanager
    def _spy_scoped(n: int | None):
        seen_threads.append(n)
        with orig_scoped(n):
            yield

    monkeypatch.setattr("fullpos.interpolation.regridder.scoped_threads", _spy_scoped)
    monkeypatch.setattr("fullpos.interpolation.api.scoped_threads", _spy_scoped)

    lazy_res = rg.apply(dask_da, num_threads=1)
    assert is_dask_array(lazy_res.data)
    computed = lazy_res.compute()
    assert computed.shape == (2, tgt.nlat, tgt.nlon)
    assert 1 in seen_threads

    seen_threads.clear()
    lazy_ds = rg.apply(xr.Dataset({"t": dask_da}), num_threads=1)
    assert is_dask_array(lazy_ds["t"].data)
    _ = lazy_ds.compute()
    assert 1 in seen_threads


def test_p0_plan_stream_regrid_clamp_low_ram_num_threads_and_session_close(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    xr = pytest.importorskip("xarray")
    fullpos.register_xarray_accessor()
    da_obj = _sample_gaussian_da("F16", n_lead=2)
    ds_obj = xr.Dataset({"t": da_obj})
    tgt = regular_latlon_grid(lat_step=10.0, lon_step=10.0)

    plan = plan_stream_regrid(
        ds_obj,
        target_grid=tgt,
        method="linear",
        num_threads=1,
        clamp_low_ram=False,
    )
    assert plan.clamp_low_ram is False
    plan_da = da_obj.fp.plan_stream_regrid(
        target_grid=tgt, num_threads=1, clamp_low_ram=False
    )
    assert plan_da.clamp_low_ram is False
    plan_ds = ds_obj.fp.plan_stream_regrid(
        target_grid=tgt, num_threads=1, clamp_low_ram=False
    )
    assert plan_ds.clamp_low_ram is False

    res_da = da_obj.fp.stream_regrid(
        target_grid=tgt, num_threads=1, clamp_low_ram=False
    )
    assert res_da.shape == (2, tgt.nlat, tgt.nlon)
    res_ds = ds_obj.fp.stream_regrid(
        target_grid=tgt, num_threads=1, clamp_low_ram=False
    )
    assert "t" in res_ds
    assert plan.execute().sizes["latitude"] == tgt.nlat

    with pytest.raises(ValueError, match="target_store"):
        regrid_zarr(ds_obj, None, target_grid=tgt, num_threads=1, clamp_low_ram=False)

    # Verify opened_session from _resolve_input_source is closed on both success and failure.
    from fullpos.interpolation import zarr_io

    closed_flags: list[bool] = []

    class _DummySession:
        def close(self) -> None:
            closed_flags.append(True)

    def _fake_resolve_ok(source: Any, **kwargs: Any) -> tuple[Any, bool, Any]:
        return ds_obj, False, _DummySession()

    monkeypatch.setattr(zarr_io, "_resolve_input_source", _fake_resolve_ok)
    _ = plan_stream_regrid(
        "fake_store", target_grid=tgt, num_threads=1, clamp_low_ram=False
    )
    assert len(closed_flags) == 1
    _ = stream_regrid("fake_store", target_grid=tgt, num_threads=1, clamp_low_ram=False)
    assert len(closed_flags) == 2

    def _fake_resolve_bad(source: Any, **kwargs: Any) -> tuple[Any, bool, Any]:
        return "not_a_dataset", False, _DummySession()

    monkeypatch.setattr(zarr_io, "_resolve_input_source", _fake_resolve_bad)
    with pytest.raises(TypeError):
        plan_stream_regrid("bad_store", target_grid=tgt)
    assert len(closed_flags) == 3
    with pytest.raises(TypeError):
        stream_regrid("bad_store", target_grid=tgt)
    assert len(closed_flags) == 4


# ---------------------------------------------------------------------------
# 2. scoped_threads(num_threads) & Dask Laziness across Compute Entrypoints
# ---------------------------------------------------------------------------


def test_num_threads_and_dask_laziness_ocean_and_cgrid(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    xr = pytest.importorskip("xarray")
    dask_da = pytest.importorskip("dask.array")

    seen: list[int | None] = []
    import fullpos._resource_budget as rb_mod

    orig_scoped = rb_mod.scoped_threads

    @contextlib.contextmanager
    def _spy(n: int | None):
        seen.append(n)
        with orig_scoped(n):
            yield

    monkeypatch.setattr("fullpos.ocean.scoped_threads", _spy)
    monkeypatch.setattr("fullpos.ocean_cgrid.scoped_threads", _spy)

    temp_np = np.linspace(5.0, 20.0, 2 * 4 * 5, dtype=np.float64).reshape(2, 4, 5)
    sal_np = np.full((2, 4, 5), 35.0, dtype=np.float64)
    z_src = np.array([5.0, 20.0, 50.0, 100.0], dtype=np.float64)
    z_tgt = np.array([10.0, 40.0], dtype=np.float64)

    temp_da = xr.DataArray(
        dask_da.from_array(temp_np, chunks=(1, 4, 5)),
        dims=("time", "deptht", "x"),
        coords={"deptht": z_src},
        attrs={"grid_mapping": "crs", "GRIB_paramId": 123},
    )
    sal_da = xr.DataArray(
        dask_da.from_array(sal_np, chunks=(1, 4, 5)),
        dims=("time", "deptht", "x"),
        coords={"deptht": z_src},
    )
    dens_lazy = ocean_potential_density(temp_da, sal_da, num_threads=1)
    assert is_dask_array(dens_lazy.data)
    np.testing.assert_allclose(
        dens_lazy.compute().values, ocean_potential_density(temp_np, sal_np)
    )
    assert 1 in seen

    seen.clear()
    s_lev = np.linspace(-0.9, -0.1, 4)
    bathy_da = xr.DataArray(
        dask_da.from_array(np.full((4, 5), 100.0), chunks=(2, 5)), dims=("y", "x")
    )
    z_lazy = ocean_sigma_to_depth(s_lev, bathy_da, num_threads=1)
    assert is_dask_array(z_lazy.data)
    _ = z_lazy.compute()
    assert 1 in seen

    seen.clear()
    interp_lazy = ocean_vertical_interpolate(temp_da, levels=z_tgt, num_threads=1)
    assert is_dask_array(interp_lazy.data)
    np.testing.assert_allclose(
        interp_lazy.compute().values,
        ocean_vertical_interpolate(temp_np, source_depth=z_src, levels=z_tgt, axis=1),
        equal_nan=True,
    )
    assert 1 in seen

    # Arakawa-C grid operators: Dask laziness + num_threads
    cg = _sample_cgrid(6, 8)
    u_np = np.ones((2, 6, 8), dtype=np.float64) * 1.5
    v_np = np.ones((2, 6, 8), dtype=np.float64) * -0.5
    u_d = xr.DataArray(
        dask_da.from_array(u_np, chunks=(1, 6, 8)), dims=("time", "y", "x")
    )
    v_d = xr.DataArray(
        dask_da.from_array(v_np, chunks=(1, 6, 8)), dims=("time", "y", "x")
    )

    seen.clear()
    div_lazy = cgrid_divergence(u_d, v_d, cg, num_threads=1)
    assert is_dask_array(div_lazy.data)
    np.testing.assert_allclose(
        div_lazy.compute().values, cgrid_divergence(u_np, v_np, cg)
    )
    assert 1 in seen

    vort_lazy = cgrid_vorticity(u_d, v_d, cg, num_threads=1)
    assert is_dask_array(vort_lazy.data)
    _ = vort_lazy.compute()

    ua_lazy, va_lazy = cgrid_to_agrid(u_d, v_d, cg, num_threads=1)
    assert is_dask_array(ua_lazy.data) and is_dask_array(va_lazy.data)
    _ = ua_lazy.compute()

    uc_lazy, vc_lazy = agrid_to_cgrid(u_d, v_d, cg, num_threads=1)
    assert is_dask_array(uc_lazy.data) and is_dask_array(vc_lazy.data)
    _ = uc_lazy.compute()

    ur_lazy, vr_lazy = regrid_staggered_vector(
        u_d, v_d, source_grid=cg, target_grid="F16", method="nearest", num_threads=1
    )
    assert is_dask_array(ur_lazy.data) and is_dask_array(vr_lazy.data)
    _ = ur_lazy.compute()

    # Non-trailing Dask 2D -> 1D staggered regridding must remain lazy (no eager compute in _move_lazy_h_from_end)
    u_nt_np = np.ones((6, 2, 8), dtype=np.float64) * 1.5
    v_nt_np = np.ones((6, 2, 8), dtype=np.float64) * -0.5
    u_nt = dask_da.from_array(u_nt_np, chunks=(6, 1, 8))
    v_nt = dask_da.from_array(v_nt_np, chunks=(6, 1, 8))
    uo_1d, vo_1d = regrid_staggered_vector(
        u_nt,
        v_nt,
        source_grid=cg,
        target_grid="H2",
        axis=(0, 2),
        method="nearest",
        num_threads=1,
    )
    assert is_dask_array(uo_1d) and is_dask_array(vo_1d)
    assert uo_1d.shape == (48, 2)
    assert vo_1d.shape == (48, 2)
    u_ref_1d, v_ref_1d = regrid_staggered_vector(
        u_nt_np,
        v_nt_np,
        source_grid=cg,
        target_grid="H2",
        axis=(0, 2),
        method="nearest",
    )
    np.testing.assert_allclose(uo_1d.compute(), u_ref_1d, equal_nan=True)
    np.testing.assert_allclose(vo_1d.compute(), v_ref_1d, equal_nan=True)


def test_num_threads_and_dask_laziness_filters_and_spectral(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    xr = pytest.importorskip("xarray")
    dask_da = pytest.importorskip("dask.array")

    seen: list[int | None] = []
    import fullpos._resource_budget as rb_mod

    orig_scoped = rb_mod.scoped_threads

    @contextlib.contextmanager
    def _spy(n: int | None):
        seen.append(n)
        with orig_scoped(n):
            yield

    monkeypatch.setattr("fullpos.filters.spectral.scoped_threads", _spy)
    monkeypatch.setattr("fullpos.spectral.scoped_threads", _spy)

    da = _sample_gaussian_da("F16", n_lead=2)
    dask_src = da.chunk({"level": 1})
    g = _gaussian_grid("F16")

    sf_lazy = spectral_filter(dask_src, grid=g, ntrunc=8, num_threads=1)
    assert is_dask_array(sf_lazy.data)
    np.testing.assert_allclose(
        sf_lazy.compute().values, spectral_filter(da, grid=g, ntrunc=8).values
    )
    assert 1 in seen

    seen.clear()
    sff_lazy: Any = spectral_filter_fused(
        dask_src.data, grid=g, ntrunc=8, num_threads=1
    )
    assert is_dask_array(sff_lazy)
    _ = sff_lazy.compute()
    assert 1 in seen

    _ = generic_spectral_filter(da.values, grid=g, ntrunc=8, num_threads=1)
    ls_lazy = level_specific_spectral_filter(
        dask_src, grid=g, cutoffs=[4, 8], level_axis="level", num_threads=1
    )
    assert is_dask_array(ls_lazy.data)
    _ = ls_lazy.compute()

    cs_lazy = cesaro_summation_filter(dask_src, grid=g, ntrunc=8, num_threads=1)
    assert is_dask_array(cs_lazy.data)
    _ = cs_lazy.compute()

    bp_lazy = bandpass_spectral_filter(
        dask_src, grid=g, ntrunc=8, min_n=1, max_n=4, num_threads=1
    )
    assert is_dask_array(bp_lazy.data)
    _ = bp_lazy.compute()

    filt_mat = build_stretched_filter_matrix(8, rstret=1.2)
    assert isinstance(filt_mat, StretchedSpectralFilter)
    st_lazy: Any = apply_stretched_filter(
        dask_src.data, filt_mat, grid=g, num_threads=1
    )
    assert is_dask_array(st_lazy)
    _ = st_lazy.compute()
    _ = filt_mat.apply(da.values, grid=g, num_threads=1)

    # Spectral entrypoints + LamSpectralTransform Dask laziness
    seen.clear()
    u = da.values
    v = da.values * 0.5
    _ = spectral_streamfunction_velocity_potential(
        u, v, grid=g, ntrunc=8, num_threads=1
    )
    _ = helmholtz_decomposition(u, v, grid=g, ntrunc=8, num_threads=1)
    _ = fpuv2kp(u, v, grid=g, ntrunc=8, num_threads=1)
    _ = kinetic_energy_spectrum(u, v, grid=g, ntrunc=8, num_threads=1)
    spec = fullpos.spectral_fit(u, grid=g, ntrunc=8, num_threads=1)
    _ = spectral_norms(spec, ntrunc=8, num_threads=1)
    _ = filt_mat.apply_coefficients(
        fullpos.spectral_fit(u, grid=g, ntrunc=8), num_threads=1
    )
    assert seen.count(1) >= 5

    # LAM + LamSpectralTransform CI Dask laziness
    lam = LamSpectralTransform(16, 12, 1000.0, 1000.0)
    field_lam = np.sin(np.linspace(0.0, 2 * np.pi, 2 * 10 * 14)).reshape(2, 10, 14)
    lam_da = xr.DataArray(
        dask_da.from_array(field_lam, chunks=(1, 10, 14)), dims=("level", "y", "x")
    )
    ci_f = lam.filter_ci(lam_da, num_threads=1)
    assert is_dask_array(ci_f.data)
    _ = ci_f.compute()

    ci_dx, ci_dy = lam.derivatives_ci(lam_da, num_threads=1)
    assert is_dask_array(ci_dx.data) and is_dask_array(ci_dy.data)
    _ = ci_dx.compute()

    ci_vor, ci_div = lam.vordiv_ci(lam_da, lam_da * 0.5, num_threads=1)
    assert is_dask_array(ci_vor.data) and is_dask_array(ci_div.data)
    _ = ci_vor.compute()

    ext_arr = np.zeros((2, 12, 16), dtype=np.float64)
    c_lam = lam_fit(ext_arr, dx=1000.0, dy=1000.0, nmsmax=8, nsmax=6, num_threads=1)
    _ = lam_synthesis(
        c_lam, nx=16, ny=12, dx=1000.0, dy=1000.0, nmsmax=8, nsmax=6, num_threads=1
    )
    _ = lam_derivatives(ext_arr, dx=1000.0, dy=1000.0, nmsmax=8, nsmax=6, num_threads=1)
    _ = lam_derivatives_spectral(
        c_lam, nx=16, ny=12, dx=1000.0, dy=1000.0, nmsmax=8, nsmax=6, num_threads=1
    )
    vor_l, div_l, mu, mv = lam_uv_to_vordiv(
        c_lam,
        c_lam,
        nx=16,
        ny=12,
        dx=1000.0,
        dy=1000.0,
        nmsmax=8,
        nsmax=6,
        num_threads=1,
    )
    _ = lam_vordiv_to_uv(
        vor_l,
        div_l,
        nx=16,
        ny=12,
        dx=1000.0,
        dy=1000.0,
        nmsmax=8,
        nsmax=6,
        mean_u=mu,
        mean_v=mv,
        num_threads=1,
    )
    _ = lam_spectral_filter(
        ext_arr, dx=1000.0, dy=1000.0, nmsmax=8, nsmax=6, num_threads=1
    )
    _ = lam_spectral_filter_coeffs(
        c_lam, nx=16, ny=12, dx=1000.0, dy=1000.0, nmsmax=8, nsmax=6, num_threads=1
    )
    _ = lam_spectral_norms(
        c_lam, nx=16, ny=12, dx=1000.0, dy=1000.0, nmsmax=8, nsmax=6, num_threads=1
    )

    hp_vals = np.zeros((1, 12 * 4 * 4), dtype=np.float64)
    hp_c = healpix_fit(hp_vals, "H4", ntrunc=4, num_threads=1)
    _ = healpix_synthesis(hp_c, "H4", ntrunc=4, num_threads=1)
    _ = healpix_vordiv_synthesis(hp_c, hp_c, "H4", ntrunc=4, num_threads=1)


def test_num_threads_vertical_entrypoints(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[int | None] = []
    import fullpos._resource_budget as rb_mod

    orig_scoped = rb_mod.scoped_threads

    @contextlib.contextmanager
    def _spy(n: int | None):
        seen.append(n)
        with orig_scoped(n):
            yield

    monkeypatch.setattr("fullpos._vertical.column_integral.scoped_threads", _spy)
    monkeypatch.setattr("fullpos._vertical.api.scoped_threads", _spy)
    monkeypatch.setattr("fullpos._vertical.conservative.scoped_threads", _spy)
    monkeypatch.setattr("fullpos._vertical.remap_927.scoped_threads", _spy)

    q = np.full((3, 5), 0.01, dtype=np.float64)
    u = np.full((3, 5), 2.0, dtype=np.float64)
    v = np.full((3, 5), -1.0, dtype=np.float64)
    t = np.full((3, 5), 280.0, dtype=np.float64)
    p = np.array([20000.0, 50000.0, 70000.0, 85000.0, 100000.0])

    _ = diagnose_tcwv(q, p, num_threads=1)
    _ = diagnose_ivt(q, u, v, pressure=p, num_threads=1)
    _ = diagnose_column_energy(t, q, u=u, v=v, pressure=p, num_threads=1)
    assert seen.count(1) >= 3

    ph_src = np.array([0.0, 25000.0, 55000.0, 80000.0, 95000.0, 101325.0])
    ph_tgt = np.array([0.0, 50000.0, 101325.0])
    _ = vertical_conservative_remap(q, ph_src, ph_tgt, num_threads=1)

    ak = np.array([0.0, 10000.0, 25000.0, 25000.0, 15000.0, 0.0])
    bk = np.array([0.0, 0.0, 0.1, 0.3, 0.6, 1.0])
    ps = np.full((3,), 101325.0)
    xr = pytest.importorskip("xarray")
    ds_v = xr.Dataset(
        {"t": (("col", "hybrid"), np.full((3, 5), 280.0)), "q": (("col", "hybrid"), q)},
        coords={"col": np.arange(3), "hybrid": np.arange(1, 6)},
    )
    _ = vertical_interpolate(
        ds_v["t"],
        target="pressure",
        levels=np.array([50000.0, 85000.0]),
        surface_pressure=xr.DataArray(ps, dims=("col",)),
        hybrid_coefficients=(ak, bk),
        num_threads=1,
    )
    _ = remap_model_levels_3d(
        {"t": t, "q": q, "sp": ps},
        hybrid_coefficients=(ak, bk),
        target_pressure_levels=np.array([50000.0, 85000.0]),
        axis=0,
        vertical_axis=-1,
        num_threads=1,
    )
    assert seen.count(1) >= 6


def test_remap_model_levels_3d_dataset_single_scoped_threads(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    xr = pytest.importorskip("xarray")
    from fullpos._vertical import remap_927 as remap_mod

    active: list[int | None] = []
    events: list[tuple[str, int | None]] = []
    observed_stages: dict[str, list[int | None]] = {}
    orig_scoped = remap_mod.scoped_threads

    @contextlib.contextmanager
    def _spy_scoped(n: int | None):
        events.append(("enter", n))
        active.append(n)
        try:
            with orig_scoped(n):
                yield
        finally:
            active.pop()
            events.append(("exit", n))

    def _record(stage: str) -> None:
        observed_stages[stage] = list(active)

    orig_from_ds = Regridder.from_dataset
    orig_surf = remap_mod._surface_array_for_columns
    orig_regrid = remap_mod._regrid_to_target
    orig_sp = remap_mod._compute_target_sp
    orig_get_native = remap_mod._get_vertical_native

    class _NativeProxy:
        def __init__(self, inner: Any) -> None:
            self._inner = inner

        def apache_remap_927(self, *args: Any, **kwargs: Any) -> Any:
            _record("apache_remap_927")
            return self._inner.apache_remap_927(*args, **kwargs)

        def __getattr__(self, name: str) -> Any:
            return getattr(self._inner, name)

    def _wrap_from_ds(cls: Any, *args: Any, **kwargs: Any) -> Any:
        _record("from_dataset")
        return orig_from_ds(*args, **kwargs)

    def _wrap_surf(*args: Any, **kwargs: Any) -> Any:
        _record("surface_array")
        return orig_surf(*args, **kwargs)

    def _wrap_regrid(*args: Any, **kwargs: Any) -> Any:
        _record("regrid_to_target")
        return orig_regrid(*args, **kwargs)

    def _wrap_sp(*args: Any, **kwargs: Any) -> Any:
        _record("compute_target_sp")
        return orig_sp(*args, **kwargs)

    monkeypatch.setattr(remap_mod, "scoped_threads", _spy_scoped)
    monkeypatch.setattr(Regridder, "from_dataset", classmethod(_wrap_from_ds))
    monkeypatch.setattr(remap_mod, "_surface_array_for_columns", _wrap_surf)
    monkeypatch.setattr(remap_mod, "_regrid_to_target", _wrap_regrid)
    monkeypatch.setattr(remap_mod, "_compute_target_sp", _wrap_sp)
    monkeypatch.setattr(
        remap_mod, "_get_vertical_native", lambda: _NativeProxy(orig_get_native())
    )

    src = _gaussian_grid("F16")
    nlev = 4
    ak = np.array([0.0, 10000.0, 25000.0, 50000.0, 0.0])
    bk = np.array([0.0, 0.0, 0.15, 0.5, 1.0])
    lats = gaussian_latitudes(src.nlat)
    lons = np.linspace(0.0, 360.0, src.work_nlon, endpoint=False)
    ds = xr.Dataset(
        {
            "t": (
                ("hybrid", "latitude", "longitude"),
                np.full((nlev, src.nlat, src.work_nlon), 280.0),
            ),
            "u": (
                ("hybrid", "latitude", "longitude"),
                np.full((nlev, src.nlat, src.work_nlon), 2.0),
            ),
            "v": (
                ("hybrid", "latitude", "longitude"),
                np.full((nlev, src.nlat, src.work_nlon), -1.0),
            ),
            "q": (
                ("hybrid", "latitude", "longitude"),
                np.full((nlev, src.nlat, src.work_nlon), 0.01),
            ),
            "sp": (
                ("latitude", "longitude"),
                np.full((src.nlat, src.work_nlon), 101325.0),
            ),
        },
        coords={"hybrid": np.arange(1, nlev + 1), "latitude": lats, "longitude": lons},
    )
    tgt = regular_latlon_grid(lat_step=15.0, lon_step=15.0)
    out = remap_model_levels_3d(
        ds,
        target_grid=tgt,
        method="linear",
        hybrid_coefficients=(ak, bk),
        target_pressure_levels=np.array([50000.0, 85000.0]),
        num_threads=2,
    )
    assert "t" in out.data_vars
    assert events == [("enter", 2), ("exit", 2)]
    for stage in (
        "from_dataset",
        "surface_array",
        "regrid_to_target",
        "compute_target_sp",
        "apache_remap_927",
    ):
        assert observed_stages.get(stage) == [2], (
            f"{stage} ran outside scoped_threads(2): {observed_stages}"
        )


# ---------------------------------------------------------------------------
# 3. keep_attrs=False & CF History Contracts
# ---------------------------------------------------------------------------


def test_keep_attrs_false_across_modules() -> None:
    xr = pytest.importorskip("xarray")
    da = _sample_gaussian_da("F16", n_lead=2)
    ds = xr.Dataset(
        {"t": da, "scalar_aux": (("level",), np.array([1.0, 2.0]), {"custom": "drop"})},
        attrs={"GRIB_edition": 2, "history": "old", "custom": "drop"},
    )
    tgt = regular_latlon_grid(lat_step=10.0, lon_step=10.0)
    rg = Regridder(source_grid="F16", target_grid=tgt, method="linear")

    rg_da = rg.apply(da, keep_attrs=False)
    assert rg_da.attrs == {}
    rg_ds = rg.apply(ds, keep_attrs=False)
    assert rg_ds.attrs == {}
    assert rg_ds["t"].attrs == {}
    assert rg_ds["scalar_aux"].attrs == {}

    sf_da = spectral_filter(da, grid="F16", ntrunc=8, keep_attrs=False)
    assert sf_da.attrs == {}
    sf_ds = spectral_filter(ds, grid="F16", ntrunc=8, keep_attrs=False)
    assert sf_ds.attrs == {}
    assert sf_ds["t"].attrs == {}
    assert sf_ds["scalar_aux"].attrs == {}

    ls_da = level_specific_spectral_filter(
        da, grid="F16", cutoffs=[4, 8], level_axis="level", keep_attrs=False
    )
    assert ls_da.attrs == {}
    cs_da = cesaro_summation_filter(da, grid="F16", ntrunc=8, keep_attrs=False)
    assert cs_da.attrs == {}
    bp_da = bandpass_spectral_filter(
        da, grid="F16", ntrunc=8, min_n=1, max_n=4, keep_attrs=False
    )
    assert bp_da.attrs == {}

    # Ocean dataset keep_attrs=False strips non-vertical attrs while keeping history & crs coord
    crs_var = xr.DataArray(0, attrs={"grid_mapping_name": "latitude_longitude"})
    ocean_ds = xr.Dataset(
        {
            "thetao": xr.DataArray(
                np.linspace(5.0, 20.0, 12).reshape(3, 4),
                dims=("deptht", "x"),
                attrs={"grid_mapping": "crs", "custom": "drop"},
            ),
            "aux": xr.DataArray(np.ones(4), dims=("x",), attrs={"custom": "drop"}),
        },
        coords={"deptht": [5.0, 20.0, 50.0], "crs": crs_var},
        attrs={"custom": "drop"},
    )
    o_out = ocean_vertical_interpolate(ocean_ds, levels=[10.0, 40.0], keep_attrs=False)
    assert "history" in o_out.attrs
    assert "custom" not in o_out.attrs
    assert o_out["thetao"].attrs == {}
    assert "crs" in o_out.coords

    # _vertical/thermodynamics history on keep_attrs=True (default constants) and stripped on False
    t_hyb = xr.DataArray(
        np.full((2, 3), 280.0),
        dims=("col", "hybrid"),
        coords={"col": [0, 1], "hybrid": [1, 2, 3]},
        attrs={"custom": "v"},
    )
    q_hyb = xr.DataArray(
        np.full((2, 3), 0.01),
        dims=("col", "hybrid"),
        coords={"col": [0, 1], "hybrid": [1, 2, 3]},
        attrs={"custom": "v"},
    )
    p_hyb = xr.DataArray(
        np.broadcast_to([30000.0, 60000.0, 90000.0], (2, 3)),
        dims=("col", "hybrid"),
        coords={"col": [0, 1], "hybrid": [1, 2, 3]},
    )
    ak = np.array([0.0, 20000.0, 50000.0, 0.0])
    bk = np.array([0.0, 0.0, 0.4, 1.0])
    ps_da = xr.DataArray(
        np.array([100000.0, 100000.0]), dims=("col",), coords={"col": [0, 1]}
    )

    for fn_call_true, fn_call_false in (
        (
            lambda: cap_saturation_humidity(
                t_hyb, q_hyb, pressure=p_hyb, keep_attrs=True
            ),
            lambda: cap_saturation_humidity(
                t_hyb, q_hyb, pressure=p_hyb, keep_attrs=False
            ),
        ),
        (
            lambda: pressure_pp2dint(
                t_hyb,
                levels=[50000.0, 80000.0],
                hybrid_coefficients=(ak, bk),
                surface_pressure=ps_da,
                keep_attrs=True,
            ),
            lambda: pressure_pp2dint(
                t_hyb,
                levels=[50000.0, 80000.0],
                hybrid_coefficients=(ak, bk),
                surface_pressure=ps_da,
                keep_attrs=False,
            ),
        ),
        (
            lambda: gpept(t_hyb, pressure=p_hyb, keep_attrs=True),
            lambda: gpept(t_hyb, pressure=p_hyb, keep_attrs=False),
        ),
        (
            lambda: gpiet(t_hyb, q_hyb, pressure=p_hyb, keep_attrs=True),
            lambda: gpiet(t_hyb, q_hyb, pressure=p_hyb, keep_attrs=False),
        ),
        (
            lambda: ctvtot(t_hyb, q_hyb, keep_attrs=True),
            lambda: ctvtot(t_hyb, q_hyb, keep_attrs=False),
        ),
    ):
        res_t = fn_call_true()
        res_f = fn_call_false()
        assert "history" in res_t.attrs
        assert "history" not in res_f.attrs
        assert "custom" not in res_f.attrs


# ---------------------------------------------------------------------------
# 4. Accessor streaming_column_integral & streaming_budget Contracts
# ---------------------------------------------------------------------------


def test_accessor_streaming_contracts_constants_grib_lnsp_and_dask(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    xr = pytest.importorskip("xarray")
    dask_da = pytest.importorskip("dask.array")
    fullpos.register_xarray_accessor()

    nlev, ncol = 6, 4
    ak = np.linspace(0.0, 10000.0, nlev + 1)
    bk = np.linspace(0.0, 1.0, nlev + 1)
    pv = np.concatenate([ak, bk])
    sp_vals = np.full(ncol, 100000.0)
    lnsp_da = xr.DataArray(
        np.log(sp_vals), dims=("col",), coords={"col": np.arange(ncol)}, name="lnsp"
    )

    q_np = np.full((nlev, ncol), 0.01, dtype=np.float64)
    t_np = np.full((nlev, ncol), 280.0, dtype=np.float64)
    u_np = np.full((nlev, ncol), 3.0, dtype=np.float64)
    v_np = np.full((nlev, ncol), -2.0, dtype=np.float64)

    q_da = xr.DataArray(
        dask_da.from_array(q_np, chunks=(2, 2)),
        dims=("hybrid", "col"),
        coords={"hybrid": np.arange(1, nlev + 1), "col": np.arange(ncol)},
        attrs={"GRIB_pv": pv, "custom": "attr"},
    )
    tc_custom = ThermodynamicConstants(g=9.8)

    ci_c = q_da.fp.streaming_column_integral(
        surface_pressure=lnsp_da,
        constants=tc_custom,
        num_threads=1,
        clamp_low_ram=False,
        keep_attrs=True,
    )
    assert "history" in ci_c.attrs
    assert "9.8" in ci_c.attrs["history"]

    ci_fb = q_da.fp.streaming_column_integral(
        surface_pressure=lnsp_da,
        thermodynamic_constants=tc_custom,
        keep_attrs=False,
    )
    assert "history" not in ci_fb.attrs
    assert "custom" not in ci_fb.attrs
    np.testing.assert_allclose(ci_c.values, ci_fb.values)

    ds = xr.Dataset(
        {
            "u": (
                ("hybrid", "col"),
                dask_da.from_array(u_np, chunks=(2, 2)),
                {"GRIB_pv": pv, "custom": "u"},
            ),
            "v": (
                ("hybrid", "col"),
                dask_da.from_array(v_np, chunks=(2, 2)),
                {"GRIB_pv": pv},
            ),
            "q": (
                ("hybrid", "col"),
                dask_da.from_array(q_np, chunks=(2, 2)),
                {"GRIB_pv": pv},
            ),
            "t": (
                ("hybrid", "col"),
                dask_da.from_array(t_np, chunks=(2, 2)),
                {"GRIB_pv": pv},
            ),
            "lnsp": lnsp_da,
        },
        coords={"hybrid": np.arange(1, nlev + 1), "col": np.arange(ncol)},
        attrs={"custom_ds": "x"},
    )
    bud = ds.fp.streaming_budget(
        constants=tc_custom,
        num_threads=1,
        clamp_low_ram=False,
        chunk_levels=2,
        keep_attrs=True,
    )
    assert "history" in bud.attrs
    assert "m_dry" in bud.data_vars

    bud_no = ds.fp.streaming_budget(
        thermodynamic_constants=tc_custom,
        chunk_levels=2,
        keep_attrs=False,
    )
    assert "history" not in bud_no.attrs
    assert "custom_ds" not in bud_no.attrs
    assert "custom" not in bud_no["m_dry"].attrs
    assert "history" not in bud_no["m_dry"].attrs
    np.testing.assert_allclose(bud["m_dry"].values, bud_no["m_dry"].values)

    du = xr.DataArray(np.ones(ncol), dims=("col",), coords={"col": np.arange(ncol)})
    dv = xr.DataArray(np.ones(ncol), dims=("col",), coords={"col": np.arange(ncol)})
    bud_du = ds.fp.streaming_budget(du=du, dv=dv, constants=tc_custom, keep_attrs=True)
    assert "m_k" in bud_du.data_vars
    assert "history" in bud_du.attrs

    with pytest.raises(ValueError, match="at most one"):
        q_da.fp.streaming_column_integral(
            surface_pressure=lnsp_da,
            constants=tc_custom,
            thermodynamic_constants=ThermodynamicConstants(),
        )
    with pytest.raises(ValueError, match="at most one"):
        ds.fp.streaming_budget(
            constants=tc_custom, thermodynamic_constants=ThermodynamicConstants()
        )


# ---------------------------------------------------------------------------
# 5. Subprocess Import Hygiene Probe (Pure-NumPy _vertical keeps xarray/pandas unloaded)
# ---------------------------------------------------------------------------


def test_pure_numpy_vertical_keeps_xarray_and_pandas_unloaded() -> None:
    code = (
        "import sys, numpy as np\n"
        "from fullpos import (\n"
        "    diagnose_tcwv,\n"
        "    vertical_conservative_remap,\n"
        "    cap_saturation_humidity,\n"
        "    ctvtot,\n"
        "    remap_model_levels_3d,\n"
        ")\n"
        "q = np.full((2, 3), 0.01, dtype=np.float64)\n"
        "t = np.full((2, 3), 280.0, dtype=np.float64)\n"
        "p = np.array([30000.0, 60000.0, 90000.0])\n"
        "ph_s = np.array([0.0, 40000.0, 75000.0, 100000.0])\n"
        "ph_t = np.array([0.0, 50000.0, 100000.0])\n"
        "ak = np.array([0.0, 20000.0, 50000.0, 0.0])\n"
        "bk = np.array([0.0, 0.0, 0.4, 1.0])\n"
        "ps = np.array([100000.0, 100000.0])\n"
        "_ = diagnose_tcwv(q, p)\n"
        "_ = vertical_conservative_remap(q, ph_s, ph_t)\n"
        "_ = cap_saturation_humidity(t, q, pressure=p)\n"
        "_ = ctvtot(t, q)\n"
        "_ = remap_model_levels_3d({'t': t, 'q': q, 'sp': ps}, hybrid_coefficients=(ak, bk), target_pressure_levels=np.array([50000.0, 85000.0]), axis=0, vertical_axis=-1)\n"
        "assert 'xarray' not in sys.modules, 'xarray leaked into sys.modules'\n"
        "assert 'pandas' not in sys.modules, 'pandas leaked into sys.modules'\n"
        "print('CLEAN')\n"
    )
    proc = subprocess.run(
        [sys.executable, "-B", "-c", code],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "CLEAN" in proc.stdout


def test_required_pyo3_args_reject_none_with_value_error() -> None:
    import fullpos._fullpos_rs as rs

    nlev, ncol = 4, 3
    a2 = np.ones((nlev, ncol), dtype=np.float64)
    a1 = np.ones(ncol, dtype=np.float64)

    with pytest.raises(ValueError, match="sigflt must not be None"):
        rs.physics_diagnose_tofd(a2, a2, a2, None)
    with pytest.raises(ValueError, match="pglat must not be None"):
        rs.physics_diagnose_mcica_clouds(a2, a2, a2, a2, a2, a2, None, a1, a2, a2, a2)
    with pytest.raises(ValueError, match="pglon must not be None"):
        rs.physics_diagnose_mcica_clouds(a2, a2, a2, a2, a2, a2, a1, None, a2, a2, a2)
    with pytest.raises(ValueError, match="pglat must not be None"):
        rs.physics_diagnose_mcica_generator(a2, a2, a2, a2, a2, None, a1, a2, a2, a2)
    with pytest.raises(ValueError, match="p_sfc must not be None"):
        rs.StreamingCloudCoverAccumulator(nlev, ncol, None)
    acc = rs.StreamingCloudBaseLevelsAccumulator(nlev, ncol)
    with pytest.raises(ValueError, match="cbase_conv_m must not be None"):
        acc.set_convective_base(None)
