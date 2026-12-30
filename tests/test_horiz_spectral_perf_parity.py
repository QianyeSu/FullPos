"""Parity tests for Issue #366: cache-tiled sim_ref_max, native f32 reflectivity/nabla/caas_filter,
parallel mass_correction, and slabbed ocean edge construction."""

from __future__ import annotations

import numpy as np

import fullpos as fp
from fullpos.ocean import _edges_from_centers, _edges_from_thickness


def test_sim_ref_max_and_reflectivity_f32_parity() -> None:
    rng = np.random.default_rng(42)
    nlev, nlat, nlon = 12, 16, 20
    temp = rng.uniform(220.0, 290.0, size=(nlev, nlat, nlon))
    pres = np.broadcast_to(
        np.linspace(10_000.0, 100_000.0, nlev)[:, None, None],
        (nlev, nlat, nlon),
    ).copy()
    q = rng.uniform(1e-5, 1e-2, size=(nlev, nlat, nlon))
    qr = rng.uniform(0.0, 2e-3, size=(nlev, nlat, nlon))
    qs = rng.uniform(0.0, 1e-3, size=(nlev, nlat, nlon))

    res64 = fp.diagnose_simulated_reflectivity(
        temp, pres, specific_humidity=q, rain=qr, snow=qs, units="both"
    )
    res32 = fp.diagnose_simulated_reflectivity(
        temp.astype(np.float32),
        pres.astype(np.float32),
        specific_humidity=q.astype(np.float32),
        rain=qr.astype(np.float32),
        snow=qs.astype(np.float32),
        units="both",
    )
    mmh_64, dbz_64 = res64["simr"], res64["sredb"]
    mmh_32, dbz_32 = res32["simr"], res32["sredb"]
    assert mmh_32.dtype == np.float32
    assert dbz_32.dtype == np.float32
    np.testing.assert_allclose(mmh_32, mmh_64, rtol=1e-4, atol=1e-4, equal_nan=True)
    np.testing.assert_allclose(dbz_32, dbz_64, rtol=1e-4, atol=1e-3, equal_nan=True)

    geop = np.broadcast_to(
        np.linspace(150_000.0, 500.0, nlev)[:, None, None],
        (nlev, nlat, nlon),
    ).copy()
    orog = rng.uniform(0.0, 5_000.0, size=(nlat, nlon))
    max_64 = fp.diagnose_sim_ref_max(dbz_64, geopotential=geop, orography=orog, axis=0)
    max_32 = fp.diagnose_sim_ref_max(
        dbz_32,
        geopotential=geop.astype(np.float32),
        orography=orog.astype(np.float32),
        axis=0,
    )
    assert max_32.dtype == np.float32
    np.testing.assert_allclose(max_32, max_64, rtol=1e-4, atol=1e-3, equal_nan=True)


def test_nabla_masked_f32_parity() -> None:
    rng = np.random.default_rng(123)
    grid = fp.regular_latlon_grid(lat_step=10.0, lon_step=10.0)
    nlat, nlon = grid.nlat, grid.nlon
    lat = np.asarray(grid.latitudes, dtype=np.float64)[:, None]
    lon = np.asarray(grid.longitudes, dtype=np.float64)[None, :]
    field = np.cos(np.deg2rad(lat)) * np.sin(np.deg2rad(lon)) + 0.05 * rng.normal(
        size=(2, nlat, nlon)
    )
    field[0, 3, 5] = np.nan
    field[1, 10, 12] = np.nan

    gx64, gy64 = fp.nabla_gradient(field, grid=grid)
    gx32, gy32 = fp.nabla_gradient(field.astype(np.float32), grid=grid)
    assert gx32.dtype == np.float32
    assert gy32.dtype == np.float32
    np.testing.assert_allclose(gx32, gx64, rtol=1e-4, atol=1e-5, equal_nan=True)
    np.testing.assert_allclose(gy32, gy64, rtol=1e-4, atol=1e-5, equal_nan=True)

    lap64 = fp.nabla_laplacian(field, grid=grid)
    lap32 = fp.nabla_laplacian(field.astype(np.float32), grid=grid)
    assert lap32.dtype == np.float32
    np.testing.assert_allclose(lap32, lap64, rtol=1e-3, atol=1e-4, equal_nan=True)


def test_mass_correction_parallel_and_chunked_parity() -> None:
    rng = np.random.default_rng(7)
    grid = "F16"
    nlat, nlon = 32, 64
    lnsp = np.log(101_325.0 + rng.normal(0.0, 400.0, size=(3, nlat, nlon)))
    orog = rng.uniform(0.0, 15_000.0, size=(nlat, nlon))
    targets = np.array([101_000.0, 101_100.0, 101_200.0], dtype=np.float64)

    mc_prop64 = fp.diagnose_gpmasscor(
        lnsp, grid=grid, mass_target=targets, mode="proportional"
    )
    mc_prop32 = fp.diagnose_gpmasscor(
        lnsp.astype(np.float32), grid=grid, mass_target=targets, mode="proportional"
    )
    np.testing.assert_allclose(
        mc_prop32["lnsp_corrected"], mc_prop64["lnsp_corrected"], rtol=1e-5, atol=1e-5
    )

    mc_w64 = fp.diagnose_gpmasscor(
        lnsp, grid=grid, orog=orog, mass_target=targets, mode="weighted"
    )
    mc_w32 = fp.diagnose_gpmasscor(
        lnsp.astype(np.float32),
        grid=grid,
        orog=orog.astype(np.float32),
        mass_target=targets,
        mode="weighted",
    )
    np.testing.assert_allclose(
        mc_w32["ps_corrected"], mc_w64["ps_corrected"], rtol=1e-3, atol=5.0
    )


def test_caas_filter_native_f32_aux_parity() -> None:
    rng = np.random.default_rng(99)
    vals = rng.uniform(-0.2, 1.2, size=(4, 16, 32))
    weights = rng.uniform(0.5, 2.0, size=(4, 16, 32))
    lo = np.full((4, 16, 32), 0.0)
    hi = np.full((4, 16, 32), 1.0)

    out64 = fp.caas_filter(vals, weights=weights, lo=lo, hi=hi, bounds="none")
    out32 = fp.caas_filter(
        vals.astype(np.float32),
        weights=weights.astype(np.float32),
        lo=lo.astype(np.float32),
        hi=hi.astype(np.float32),
        bounds="none",
    )
    assert out32.dtype == np.float32
    np.testing.assert_allclose(out32, out64, rtol=1e-5, atol=1e-5, equal_nan=True)


def test_ocean_edges_slabbed_f32_parity() -> None:
    rng = np.random.default_rng(314)
    # Exceed 1_048_576 elements to exercise the slabbed f32 path
    dz = rng.uniform(5.0, 100.0, size=(12, 320, 320)).astype(np.float32)
    e_slab = _edges_from_thickness(dz, axis=0, positive_down=True)
    e_ref = _edges_from_thickness(
        dz.astype(np.float64), axis=0, positive_down=True
    ).astype(np.float32)
    assert e_slab.dtype == np.float32
    np.testing.assert_array_equal(e_slab, e_ref)

    centers = np.cumsum(dz, axis=0) - 0.5 * dz
    c_slab = _edges_from_centers(centers, axis=0, positive_down=True)
    c_ref = _edges_from_centers(
        centers.astype(np.float64), axis=0, positive_down=True
    ).astype(np.float32)
    assert c_slab.dtype == np.float32
    np.testing.assert_array_equal(c_slab, c_ref)


def test_sim_refl_clear_air_and_chunk_thread_parity() -> None:
    rng = np.random.default_rng(2026)
    shape = (8, 12, 16)
    temp = rng.uniform(220.0, 295.0, size=shape)
    pres = np.broadcast_to(
        np.linspace(10000.0, 100000.0, shape[0])[:, None, None], shape
    ).copy()
    q = rng.uniform(0.0, 0.015, size=shape)
    zeros = np.zeros(shape, dtype=np.float64)

    # Clear-air fast path: domain checks preserved (NaN, T <= 0, p < 0 -> NaN)
    t_edge = temp.copy()
    t_edge[0, 0, 0] = np.nan
    t_edge[0, 0, 1] = -5.0
    p_edge = pres.copy()
    p_edge[0, 0, 2] = -1.0

    clear_both = fp.diagnose_simulated_reflectivity(
        t_edge, p_edge, specific_humidity=q, rain=zeros, snow=zeros, units="both"
    )
    clear_dbz_only = fp.diagnose_simulated_reflectivity(
        t_edge, p_edge, specific_humidity=q, rain=zeros, snow=zeros, units="dbz"
    )
    assert np.all(np.isnan(clear_both["simr"][0, 0, :3]))
    assert np.all(np.isnan(clear_both["sredb"][0, 0, :3]))
    np.testing.assert_allclose(clear_both["simr"][1:], 0.0, rtol=0.0, atol=0.0)
    np.testing.assert_allclose(
        clear_both["sredb"][1:],
        clear_dbz_only[1:],
        rtol=1e-12,
        atol=1e-12,
        equal_nan=True,
    )

    # Mixed wet/icy/graupel f64 vs f32, units="mm/h" vs "both", chunk_size & num_threads parity
    ql = rng.uniform(0.0, 2e-4, size=shape)
    qr = np.where(
        rng.uniform(size=shape) > 0.6, rng.uniform(1e-6, 5e-4, size=shape), 0.0
    )
    qi = np.where(
        rng.uniform(size=shape) > 0.6, rng.uniform(1e-6, 2e-4, size=shape), 0.0
    )
    qs = np.where(
        rng.uniform(size=shape) > 0.6, rng.uniform(1e-6, 3e-4, size=shape), 0.0
    )
    qg = np.where(
        rng.uniform(size=shape) > 0.7, rng.uniform(1e-6, 3e-4, size=shape), 0.0
    )

    ref_auto = fp.diagnose_simulated_reflectivity(
        temp,
        pres,
        specific_humidity=q,
        cloud_liquid=ql,
        rain=qr,
        cloud_ice=qi,
        snow=qs,
        graupel=qg,
        units="both",
        chunk_size="auto",
        num_threads=1,
    )
    ref_chunk = fp.diagnose_simulated_reflectivity(
        temp,
        pres,
        specific_humidity=q,
        cloud_liquid=ql,
        rain=qr,
        cloud_ice=qi,
        snow=qs,
        graupel=qg,
        units="both",
        chunk_size=3,
        num_threads=2,
    )
    mmh_only = fp.diagnose_simulated_reflectivity(
        temp,
        pres,
        specific_humidity=q,
        cloud_liquid=ql,
        rain=qr,
        cloud_ice=qi,
        snow=qs,
        graupel=qg,
        units="mm/h",
        chunk_size=None,
    )
    ref_32 = fp.diagnose_simulated_reflectivity(
        temp.astype(np.float32),
        pres.astype(np.float32),
        specific_humidity=q.astype(np.float32),
        cloud_liquid=ql.astype(np.float32),
        rain=qr.astype(np.float32),
        cloud_ice=qi.astype(np.float32),
        snow=qs.astype(np.float32),
        graupel=qg.astype(np.float32),
        units="both",
        chunk_size="auto",
        num_threads=2,
    )
    np.testing.assert_allclose(
        ref_auto["simr"], ref_chunk["simr"], rtol=1e-12, atol=1e-12
    )
    np.testing.assert_allclose(
        ref_auto["sredb"], ref_chunk["sredb"], rtol=1e-12, atol=1e-12
    )
    np.testing.assert_allclose(mmh_only, ref_auto["simr"], rtol=1e-12, atol=1e-12)
    assert ref_32["simr"].dtype == np.float32
    assert ref_32["sredb"].dtype == np.float32
    np.testing.assert_allclose(ref_32["simr"], ref_auto["simr"], rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(ref_32["sredb"], ref_auto["sredb"], rtol=1e-4, atol=1e-3)

    geop = np.broadcast_to(
        np.linspace(150_000.0, 500.0, shape[0])[:, None, None], shape
    ).astype(np.float32)
    orog = rng.uniform(0.0, 1_500.0, size=(shape[1], shape[2])).astype(np.float32)
    mx_auto = fp.diagnose_sim_ref_max(
        ref_32["sredb"],
        geopotential=geop,
        orography=orog,
        axis=0,
        chunk_size="auto",
        num_threads=1,
    )
    mx_none = fp.diagnose_sim_ref_max(
        ref_32["sredb"],
        geopotential=geop,
        orography=orog,
        axis=0,
        chunk_size=None,
        num_threads=2,
    )
    mx_int = fp.diagnose_sim_ref_max(
        ref_32["sredb"],
        geopotential=geop,
        orography=orog,
        axis=0,
        chunk_size=4,
        num_threads=2,
    )
    assert mx_auto.dtype == np.float32
    np.testing.assert_array_equal(mx_auto, mx_none)
    np.testing.assert_array_equal(mx_auto, mx_int)
