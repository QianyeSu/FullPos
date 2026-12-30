"""Tests for scoped Rayon thread-pool control across Rust and Python entrypoints."""

from __future__ import annotations

import asyncio
import contextvars
from pathlib import Path

import numpy as np
import pytest
import xarray as xr

import fullpos
from fullpos import (
    Regridder,
    StreamingBudgetAccumulator,
    active_rayon_threads,
    column_cumsum,
    column_integral,
    mass_streamfunction,
    regrid_zarr,
    resource_budget,
    scoped_threads,
    spectral_fit,
    spectral_synthesis,
    spectral_vordiv,
    stream_regrid,
    vertical_velocity,
)
from fullpos._resource_budget import active_num_threads, get_active_resource_budget
from fullpos.grids import (
    GaussianGrid,
    cubed_sphere_grid,
    gaussian_latitudes,
    parse_grid,
    regular_latlon_grid,
    regular_longitudes,
)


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


def test_rust_scoped_thread_switching_and_validation() -> None:
    import fullpos._fullpos_rs as rs

    default_threads = rs.active_rayon_threads()
    assert default_threads >= 1
    assert active_rayon_threads() == default_threads

    prev = rs.set_scoped_threads(2)
    assert prev is None
    try:
        assert rs.active_rayon_threads() == 2
        assert rs.set_scoped_threads(4) == 2
        assert rs.active_rayon_threads() == 4
        assert rs.set_scoped_threads(1) == 4
        assert rs.active_rayon_threads() == 1
    finally:
        rs.set_scoped_threads(None)

    assert rs.active_rayon_threads() == default_threads

    for bad in (0, -1, -8, True, False):
        with pytest.raises(ValueError):
            rs.set_scoped_threads(bad)


def test_four_level_thread_precedence_and_validation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import fullpos._fullpos_rs as rs

    monkeypatch.delenv("FULLPOS_NUM_THREADS", raising=False)
    monkeypatch.delenv("SKYBORN_NUM_THREADS", raising=False)
    default_threads = rs.active_rayon_threads()

    assert active_num_threads() is None
    assert active_rayon_threads() == default_threads

    # Level 3: SKYBORN_NUM_THREADS fallback, overridden by FULLPOS_NUM_THREADS
    monkeypatch.setenv("SKYBORN_NUM_THREADS", "3")
    assert active_num_threads() == 3
    assert active_rayon_threads() == 3

    monkeypatch.setenv("FULLPOS_NUM_THREADS", "2")
    assert active_num_threads() == 2
    assert active_rayon_threads() == 2

    # Whitespace-only FULLPOS_NUM_THREADS falls back to SKYBORN_NUM_THREADS
    monkeypatch.setenv("FULLPOS_NUM_THREADS", "   ")
    assert active_num_threads() == 3

    # Level 2: active resource_budget beats env vars (both max_threads and num_threads)
    monkeypatch.setenv("FULLPOS_NUM_THREADS", "5")
    with resource_budget(max_threads=4):
        assert active_num_threads() == 4
        assert active_rayon_threads() == 4

    with resource_budget(max_threads=4, num_threads=2) as b:
        assert b.max_threads == 2
        assert b.num_threads == 2
        assert active_num_threads() == 2
        assert active_rayon_threads() == 2

        # Level 1: explicit scoped_threads(1) beats active resource_budget and env vars
        with scoped_threads(1):
            assert active_num_threads() == 1
            assert active_rayon_threads() == 1
        assert active_rayon_threads() == 2

    assert active_rayon_threads() == 5

    # Invalid env vars raise ValueError when reached
    monkeypatch.setenv("FULLPOS_NUM_THREADS", "0")
    with pytest.raises(ValueError, match="FULLPOS_NUM_THREADS"):
        active_num_threads()

    monkeypatch.setenv("FULLPOS_NUM_THREADS", "abc")
    with pytest.raises(ValueError, match="FULLPOS_NUM_THREADS"):
        active_num_threads()

    monkeypatch.delenv("FULLPOS_NUM_THREADS", raising=False)
    monkeypatch.setenv("SKYBORN_NUM_THREADS", "-2")
    with pytest.raises(ValueError, match="SKYBORN_NUM_THREADS"):
        active_num_threads()

    # Invalid explicit values rejected immediately
    for bad in (0, -3, True, False):
        with pytest.raises(ValueError):
            resource_budget(num_threads=bad)
        with pytest.raises(ValueError):
            scoped_threads(bad)


def test_nested_resource_budget_restores_on_exception(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import fullpos._fullpos_rs as rs

    monkeypatch.delenv("FULLPOS_NUM_THREADS", raising=False)
    monkeypatch.delenv("SKYBORN_NUM_THREADS", raising=False)
    default_threads = rs.active_rayon_threads()

    with resource_budget(num_threads=4) as outer:
        assert outer.num_threads == 4
        assert rs.active_rayon_threads() == 4

        with resource_budget(max_mem="1GiB") as inherited:
            assert inherited.num_threads == 4
            assert rs.active_rayon_threads() == 4

            with (
                pytest.raises(RuntimeError, match="inner failure"),
                resource_budget(num_threads=2),
            ):
                assert get_active_resource_budget() is not None
                assert rs.active_rayon_threads() == 2
                raise RuntimeError("inner failure")

            assert get_active_resource_budget() is inherited
            assert rs.active_rayon_threads() == 4

        assert get_active_resource_budget() is outer
        assert rs.active_rayon_threads() == 4

    assert get_active_resource_budget() is None
    assert rs.active_rayon_threads() == default_threads


def test_compute_entrypoints_with_num_threads_and_resource_budget(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("FULLPOS_NUM_THREADS", raising=False)
    monkeypatch.delenv("SKYBORN_NUM_THREADS", raising=False)

    # 1. Regridder (bilinear & spectral)
    src_ll = regular_latlon_grid(lat_step=15.0, lon_step=15.0)
    tgt_ll = regular_latlon_grid(lat_step=30.0, lon_step=30.0)
    rng = np.random.default_rng(7)
    arr_ll = rng.normal(size=(3, src_ll.nlat, src_ll.nlon))
    rg_bilinear = Regridder(src_ll, tgt_ll, method="bilinear")
    ref_bi = rg_bilinear(arr_ll)
    out_bi_2 = rg_bilinear(arr_ll, num_threads=2)
    out_bi_1 = rg_bilinear(arr_ll, num_threads=1)
    np.testing.assert_allclose(out_bi_2, ref_bi, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(out_bi_1, ref_bi, rtol=1e-12, atol=1e-12)

    f16 = parse_grid("F16")
    f8 = parse_grid("F8")
    assert isinstance(f16, GaussianGrid)
    assert isinstance(f8, GaussianGrid)
    arr_g = rng.normal(size=(2, f16.nlat, f16.work_nlon))
    rg_spec = Regridder(f16, f8)
    np.testing.assert_allclose(
        rg_spec(arr_g, num_threads=2), rg_spec(arr_g), rtol=1e-12, atol=1e-12
    )

    # 2. Spectral fit / synthesis / vordiv
    coeffs_ref = spectral_fit(arr_g, grid=f16)
    coeffs_2 = spectral_fit(arr_g, grid=f16, num_threads=2)
    np.testing.assert_allclose(coeffs_2, coeffs_ref, rtol=1e-12, atol=1e-12)

    grid_ref = spectral_synthesis(coeffs_ref, grid=f16)
    grid_2 = spectral_synthesis(coeffs_ref, grid=f16, num_threads=2)
    np.testing.assert_allclose(grid_2, grid_ref, rtol=1e-12, atol=1e-12)

    u = rng.normal(size=(2, f16.nlat, f16.work_nlon))
    v = rng.normal(size=(2, f16.nlat, f16.work_nlon))
    vor_ref, div_ref = spectral_vordiv(u, v, grid=f16)
    vor_2, div_2 = spectral_vordiv(u, v, grid=f16, num_threads=2)
    np.testing.assert_allclose(vor_2, vor_ref, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(div_2, div_ref, rtol=1e-12, atol=1e-12)

    # 3. column_integral (NumPy + xarray DataArray)
    plev = np.array([20000.0, 50000.0, 85000.0, 100000.0], dtype=np.float64)
    q = rng.uniform(0.0, 0.02, size=(4, 16, 4))
    ci_ref = column_integral(q, pressure=plev, axis=-1)
    ci_2 = column_integral(q, pressure=plev, axis=-1, num_threads=2)
    np.testing.assert_allclose(ci_2, ci_ref, rtol=1e-12, atol=1e-12)

    da_q = xr.DataArray(q, dims=("time", "ncol", "level"), coords={"level": plev})
    with resource_budget(num_threads=2):
        assert active_rayon_threads() == 2
        da_ci = column_integral(da_q, pressure=plev)
    np.testing.assert_allclose(da_ci.values, ci_ref, rtol=1e-12, atol=1e-12)
    da_ci_stream = column_integral(
        da_q, pressure=plev, chunks={"level": 2}, auto_stream=True, num_threads=2
    )
    np.testing.assert_allclose(da_ci_stream.values, ci_ref, rtol=1e-12, atol=1e-12)

    # 3b. column_cumsum, mass_streamfunction, vertical_velocity, StreamingBudgetAccumulator
    cs_ref = column_cumsum(da_q, pressure=plev)
    cs_2 = column_cumsum(da_q, pressure=plev, num_threads=2)
    cs_stream = column_cumsum(
        da_q, pressure=plev, chunks={"level": 2}, auto_stream=True, num_threads=2
    )
    np.testing.assert_allclose(cs_2.values, cs_ref.values, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(cs_stream.values, cs_ref.values, rtol=1e-12, atol=1e-12)

    msf_grid = regular_latlon_grid(lat_step=30.0, lon_step=30.0)
    da_v = xr.DataArray(
        rng.normal(size=(plev.size, msf_grid.nlat, msf_grid.nlon)),
        dims=("level", "latitude", "longitude"),
        coords={"level": plev},
    )
    msf_ref = mass_streamfunction(
        da_v, grid=msf_grid, pressure=plev, target_pressures=plev
    )
    msf_2 = mass_streamfunction(
        da_v, grid=msf_grid, pressure=plev, target_pressures=plev, num_threads=2
    )
    msf_stream = mass_streamfunction(
        da_v,
        grid=msf_grid,
        pressure=plev,
        target_pressures=plev,
        chunks={"level": 2},
        auto_stream=True,
        num_threads=2,
    )
    np.testing.assert_allclose(msf_2.values, msf_ref.values, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(
        msf_stream.values, msf_ref.values, rtol=1e-12, atol=1e-12
    )

    div_da = xr.DataArray(
        rng.normal(size=(2, plev.size, 8)),
        dims=("time", "level", "ncol"),
        coords={"level": plev},
    )
    vv_ref = vertical_velocity(div_da, pressure=plev)
    vv_2 = vertical_velocity(div_da, pressure=plev, num_threads=2)
    vv_stream = vertical_velocity(
        div_da, pressure=plev, chunks={"level": 2}, auto_stream=True, num_threads=2
    )
    np.testing.assert_allclose(vv_2.values, vv_ref.values, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(vv_stream.values, vv_ref.values, rtol=1e-12, atol=1e-12)

    ak = np.array([0.0, 20000.0, 25000.0, 10000.0, 0.0], dtype=np.float64)
    bk = np.array([0.0, 0.0, 0.25, 0.7, 1.0], dtype=np.float64)
    ps_b = np.full(8, 100000.0, dtype=np.float64)
    u_b = rng.normal(size=(8, 4))
    v_b = rng.normal(size=(8, 4))
    q_b = rng.uniform(0.0, 0.015, size=(8, 4))
    t_b = rng.uniform(240.0, 290.0, size=(8, 4))
    du_b = np.zeros(8, dtype=np.float64)
    dv_b = np.zeros(8, dtype=np.float64)

    acc_ref = StreamingBudgetAccumulator.hybrid(ak, bk, ps_b)
    acc_ref.update(2, 4, u_b[:, 2:], v_b[:, 2:], q_b[:, 2:], t_b[:, 2:])
    acc_ref.update(0, 2, u_b[:, :2], v_b[:, :2], q_b[:, :2], t_b[:, :2])
    bud_ref = acc_ref.finalize_budget(du_b, dv_b)

    with resource_budget(max_threads=2):
        assert active_rayon_threads() == 2
        acc_scoped = StreamingBudgetAccumulator.hybrid(ak, bk, ps_b)
        acc_scoped.update(2, 4, u_b[:, 2:], v_b[:, 2:], q_b[:, 2:], t_b[:, 2:])
        acc_scoped.update(0, 2, u_b[:, :2], v_b[:, :2], q_b[:, :2], t_b[:, :2])
        bud_scoped = acc_scoped.finalize_budget(du_b, dv_b, consume=True)
    for key in bud_ref:
        np.testing.assert_allclose(
            bud_scoped[key], bud_ref[key], rtol=1e-12, atol=1e-12
        )

    # 3c. Regridder vector and cubed-sphere conservative under scoped threads / num_threads=2
    u_ll = rng.normal(size=(2, src_ll.nlat, src_ll.nlon))
    v_ll = rng.normal(size=(2, src_ll.nlat, src_ll.nlon))
    u_vec_ref, v_vec_ref = rg_bilinear.apply_vector(u_ll, v_ll)
    with resource_budget(max_threads=2):
        assert active_rayon_threads() == 2
        u_vec_2, v_vec_2 = rg_bilinear.apply_vector(u_ll, v_ll)
    np.testing.assert_allclose(u_vec_2, u_vec_ref, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(v_vec_2, v_vec_ref, rtol=1e-12, atol=1e-12)

    cs_src = cubed_sphere_grid(4)
    rg_cs = Regridder(cs_src, tgt_ll, method="conservative")
    cs_vals = rng.normal(size=(2, 6, 4, 4))
    np.testing.assert_allclose(
        rg_cs(cs_vals, num_threads=2), rg_cs(cs_vals), rtol=1e-12, atol=1e-12
    )

    # 4. stream_regrid & regrid_zarr
    f4 = parse_grid("F4")
    assert isinstance(f4, GaussianGrid)
    lats = gaussian_latitudes(f4.nlat)
    lons = regular_longitudes(f4.work_nlon)
    da_stream = xr.DataArray(
        rng.normal(size=(4, f4.nlat, f4.work_nlon)),
        dims=("time", "latitude", "longitude"),
        coords={"time": np.arange(4), "latitude": lats, "longitude": lons},
        name="t",
    )
    streamed_ref = stream_regrid(da_stream, target_grid=tgt_ll, method="bilinear")
    streamed_2 = stream_regrid(
        da_stream, target_grid=tgt_ll, method="bilinear", num_threads=2
    )
    np.testing.assert_allclose(
        streamed_2.values, streamed_ref.values, rtol=1e-12, atol=1e-12
    )

    zarr = pytest.importorskip("zarr")
    assert zarr is not None
    src_store = tmp_path / "src.zarr"
    dst_store = tmp_path / "dst.zarr"
    da_stream.to_dataset().to_zarr(src_store, mode="w")
    out_ds = regrid_zarr(
        src_store, dst_store, target_grid=tgt_ll, method="bilinear", num_threads=2
    )
    np.testing.assert_allclose(
        out_ds["t"].values, streamed_ref.values, rtol=1e-12, atol=1e-12
    )


def test_asyncio_and_worker_thread_contextvar_sync(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import fullpos._fullpos_rs as rs

    monkeypatch.delenv("FULLPOS_NUM_THREADS", raising=False)
    monkeypatch.delenv("SKYBORN_NUM_THREADS", raising=False)
    default_threads = rs.active_rayon_threads()

    f16 = parse_grid("F16")
    assert isinstance(f16, GaussianGrid)
    rng = np.random.default_rng(11)
    arr = rng.normal(size=(2, f16.nlat, f16.work_nlon))
    ref = spectral_fit(arr, grid=f16)

    async def _run() -> tuple[int, int, np.ndarray]:
        with resource_budget(num_threads=2):
            ctx = contextvars.copy_context()

            def _worker() -> tuple[int, int, np.ndarray]:
                # Worker thread starts with Rust SCOPED_THREADS = None, yet active_rayon_threads()
                # and compute entrypoints sync from the propagated Python ContextVar.
                before_rs = rs.active_rayon_threads()
                synced = active_rayon_threads()
                fitted = spectral_fit(arr, grid=f16)
                # Ensure compute entrypoint left worker's thread-local clean.
                after_rs = rs.active_rayon_threads()
                assert after_rs == before_rs
                return synced, after_rs, fitted

            return await asyncio.to_thread(ctx.run, _worker)

    synced, worker_after_rs, fitted = asyncio.run(_run())
    assert synced == 2
    assert worker_after_rs == default_threads
    np.testing.assert_allclose(fitted, ref, rtol=1e-12, atol=1e-12)
    assert rs.active_rayon_threads() == default_threads


def test_public_exports() -> None:
    assert fullpos.active_rayon_threads is active_rayon_threads
    assert fullpos.scoped_threads is scoped_threads
    assert fullpos.api.active_rayon_threads is active_rayon_threads
    assert fullpos.api.scoped_threads is scoped_threads


def test_newly_converted_rust_modules_respect_scoped_threads(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import fullpos._fullpos_rs as rs
    from fullpos import (
        ArakawaCGrid,
        cgrid_divergence,
        diagnose_wind_gust,
        gridbox_statistics,
        lam_extend_ezone,
        nabla_gradient,
        ocean_vertical_interpolate,
        schmidt_spectral_fit,
        vertical_conservative_remap,
    )

    monkeypatch.delenv("FULLPOS_NUM_THREADS", raising=False)
    monkeypatch.delenv("SKYBORN_NUM_THREADS", raising=False)
    default_threads = rs.active_rayon_threads()
    rng = np.random.default_rng(123)

    # Prepare compact toy inputs for all 14 newly converted fullpos-py modules.
    # 1. area
    lons_in = np.linspace(-180.0, 170.0, 36)
    # 2. schmidt
    f4 = parse_grid("F4")
    assert isinstance(f4, GaussianGrid)
    sch_in = rng.normal(size=(2, f4.nlat, f4.work_nlon))
    # 3. sl3d
    nloen = np.full(f4.nlat, f4.work_nlon, dtype=np.int32)
    src_lats_rad = np.deg2rad(gaussian_latitudes(f4.nlat))
    sl_lev = np.array([20000.0, 50000.0, 85000.0], dtype=np.float64)
    sl_data = rng.normal(size=(3, f4.size))
    sl_qlat = np.array([0.0, 0.2], dtype=np.float64)
    sl_qlon = np.array([0.1, 1.0], dtype=np.float64)
    sl_qlev = np.array([35000.0, 70000.0], dtype=np.float64)
    # 4. ocean
    ocean_t = rng.uniform(5.0, 20.0, size=(3, 4))
    ocean_z_src = np.array([5.0, 50.0, 200.0], dtype=np.float64)
    ocean_da = xr.DataArray(
        ocean_t, dims=("depth", "col"), coords={"depth": ocean_z_src}
    )
    # 5. ocean_cgrid
    ny_c, nx_c = 6, 8
    lat_1d = np.linspace(-20.0, 20.0, ny_c)
    lon_1d = np.linspace(0.0, 35.0, nx_c)
    lon2d, lat2d = np.meshgrid(lon_1d, lat_1d)
    cg = ArakawaCGrid(t_lat=lat2d, t_lon=lon2d, periodic_x=True, north_fold="none")
    u_c = rng.normal(size=(ny_c, nx_c))
    v_c = rng.normal(size=(ny_c, nx_c))
    # 6. weather
    u10 = rng.normal(size=(4, 4))
    v10 = rng.normal(size=(4, 4))
    # 7. nabla
    da_nabla = xr.DataArray(
        rng.normal(size=(f4.nlat, f4.work_nlon)),
        dims=("latitude", "longitude"),
        coords={
            "latitude": gaussian_latitudes(f4.nlat),
            "longitude": regular_longitudes(f4.work_nlon),
        },
    )
    # 8. remap_927
    ak = np.array([0.0, 20000.0, 25000.0, 0.0], dtype=np.float64)
    bk = np.array([0.0, 0.0, 0.4, 1.0], dtype=np.float64)
    t_927 = np.broadcast_to(np.array([230.0, 260.0, 285.0]), (4, 3)).copy()
    ps_927 = np.full(4, 100000.0, dtype=np.float64)
    oro1 = np.zeros(4, dtype=np.float64)
    oro2 = np.full(4, 1000.0, dtype=np.float64)
    # 9. vertical_remap
    ph_src = np.array([10000.0, 40000.0, 70000.0, 100000.0], dtype=np.float64)
    ph_tgt = np.array([10000.0, 55000.0, 100000.0], dtype=np.float64)
    q_vr = rng.uniform(0.0, 0.01, size=(4, 3))
    # 10. conservative_fct
    caas_in = rng.normal(size=(2, 16))
    # 11. gridbox_stats
    da_gb = da_nabla
    # 12. lam_ezone
    lam_in = rng.normal(size=(8, 8))
    # 13. frame
    frame_in = rng.normal(size=(2, 6, 6))
    # 14. weights_interop
    row_1 = np.array([1, 2, 2], dtype=np.int32)
    col_1 = np.array([1, 1, 2], dtype=np.int32)
    w_1 = np.array([1.0, 0.4, 0.6], dtype=np.float64)

    # Reference outputs at default thread count
    ref_area = rs.wrap_longitudes(lons_in, 0.0)
    ref_schmidt = schmidt_spectral_fit(sch_in, grid=f4, ntrunc=4)
    ref_sl3d = rs.sl3d_interpolate_pressure(
        sl_data, nloen, src_lats_rad, 0.0, False, sl_lev, sl_qlat, sl_qlon, sl_qlev
    )
    ref_ocean = ocean_vertical_interpolate(ocean_da, levels=[25.0, 100.0], axis=0)
    ref_cgrid = cgrid_divergence(u_c, v_c, cg)
    ref_weather = diagnose_wind_gust(u10, v10)
    ref_nabla_x, ref_nabla_y = nabla_gradient(da_nabla, source_grid=f4)
    ref_927 = rs.fpps_terrain_ps(t_927, ak, bk, ps_927, oro1, oro2)
    ref_vr = vertical_conservative_remap(q_vr, ph_src, ph_tgt, axis=-1)
    ref_fct = rs.caas_filter_batch(caas_in)
    ref_gb = gridbox_statistics(
        da_gb, source_grid=f4, target_grid="LL45.0", stat="mean"
    )
    ref_lam = lam_extend_ezone(lam_in, e_width=(4, 4))
    ref_frame = rs.frame_mask_2d(frame_in, 1)
    ref_csr = rs.coo_1based_to_csr(row_1, col_1, w_1, 2, 2)

    with scoped_threads(2):
        assert active_rayon_threads() == 2
        assert rs.active_rayon_threads() == 2

        np.testing.assert_allclose(rs.wrap_longitudes(lons_in, 0.0), ref_area)
        np.testing.assert_allclose(
            schmidt_spectral_fit(sch_in, grid=f4, ntrunc=4), ref_schmidt
        )
        np.testing.assert_allclose(
            rs.sl3d_interpolate_pressure(
                sl_data,
                nloen,
                src_lats_rad,
                0.0,
                False,
                sl_lev,
                sl_qlat,
                sl_qlon,
                sl_qlev,
            ),
            ref_sl3d,
        )
        np.testing.assert_allclose(
            ocean_vertical_interpolate(ocean_da, levels=[25.0, 100.0], axis=0).values,
            ref_ocean.values,
        )
        np.testing.assert_allclose(
            cgrid_divergence(u_c, v_c, cg, num_threads=2), ref_cgrid
        )
        np.testing.assert_allclose(diagnose_wind_gust(u10, v10), ref_weather)
        gx_2, gy_2 = nabla_gradient(da_nabla, source_grid=f4)
        np.testing.assert_allclose(gx_2.values, ref_nabla_x.values)
        np.testing.assert_allclose(gy_2.values, ref_nabla_y.values)
        np.testing.assert_allclose(
            rs.fpps_terrain_ps(t_927, ak, bk, ps_927, oro1, oro2), ref_927
        )
        np.testing.assert_allclose(
            vertical_conservative_remap(q_vr, ph_src, ph_tgt, axis=-1, num_threads=2),
            ref_vr,
        )
        np.testing.assert_allclose(rs.caas_filter_batch(caas_in), ref_fct)
        np.testing.assert_allclose(
            gridbox_statistics(
                da_gb, source_grid=f4, target_grid="LL45.0", stat="mean"
            ).values,
            ref_gb.values,
        )
        np.testing.assert_allclose(lam_extend_ezone(lam_in, e_width=(4, 4)), ref_lam)
        np.testing.assert_allclose(
            rs.frame_mask_2d(frame_in, 1), ref_frame, equal_nan=True
        )
        csr_2 = rs.coo_1based_to_csr(row_1, col_1, w_1, 2, 2)
        np.testing.assert_array_equal(csr_2[0], ref_csr[0])
        np.testing.assert_array_equal(csr_2[1], ref_csr[1])
        np.testing.assert_allclose(csr_2[2], ref_csr[2])

        assert active_rayon_threads() == 2
        assert rs.active_rayon_threads() == 2

    assert active_rayon_threads() == default_threads
    assert rs.active_rayon_threads() == default_threads
