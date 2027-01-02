"""Regression tests for ocean dtype promotion, streaming edges, vector masks, grid dispatch, and mass correction (#335, #337)."""

from __future__ import annotations

import numpy as np
import pytest

import fullpos as fp
from fullpos._vertical.streaming import StreamingOceanVerticalAccumulator
from fullpos.grids import (
    CubedSphereGrid,
    lambert_conformal_grid,
    regular_latlon_grid,
)
from fullpos.interpolation import (
    Regridder,
    cartesian_3d_to_uv,
    conservative_interpolate,
    horizontal_interpolate,
    regrid_values,
    uv_to_cartesian_3d,
)
from fullpos.mass_correction import (
    diagnose_gpmasscor,
    solve_spherical_poisson,
    spectral_flux_divergence,
)


def test_dask_ocean_vertical_interp_f32_with_f64_aux_dtype_promotion() -> None:
    """#335: Dask metadata dtype must match Rust float64 promotion across mixed aux inputs."""
    da = pytest.importorskip("dask.array")

    nz, ny, nx = 6, 3, 4
    z_1d = np.array([5.0, 20.0, 45.0, 80.0, 125.0, 180.0], dtype=np.float64)
    rng = np.random.default_rng(335)
    vals_f32 = (10.0 + rng.random((nz, ny, nx))).astype(np.float32)
    temp_f64 = np.linspace(22.0, 6.0, nz, dtype=np.float64)[:, None, None] * np.ones(
        (1, ny, nx), dtype=np.float64
    )
    sal_f64 = np.full((nz, ny, nx), 35.0, dtype=np.float64)
    rho_f64 = fp.ocean_potential_density(temp_f64, sal_f64, p_ref=0.0, eos="teos10")
    bathy_f64 = np.full((ny, nx), 150.0, dtype=np.float64)
    src_z_f64 = np.broadcast_to(z_1d[:, None, None], (nz, ny, nx)).copy()
    dst_depth = np.array([15.0, 60.0, 120.0], dtype=np.float64)
    dst_sigma = np.array([24.5, 26.0, 27.2], dtype=np.float64)

    # 1. Isopycnal with f32 values + f64 temp/sal (streaming vertical chunks)
    eager_iso_ts = fp.ocean_vertical_interpolate(
        vals_f32,
        target="isopycnal",
        temperature=temp_f64,
        salinity=sal_f64,
        levels=dst_sigma,
        axis=0,
        auto_stream=False,
    )
    lazy_iso_ts = fp.ocean_vertical_interpolate(
        da.from_array(vals_f32, chunks=(3, ny, nx)),
        target="isopycnal",
        temperature=da.from_array(temp_f64, chunks=(3, ny, nx)),
        salinity=da.from_array(sal_f64, chunks=(3, ny, nx)),
        levels=dst_sigma,
        axis=0,
    )
    assert lazy_iso_ts.dtype == np.dtype(np.float64)
    got_iso_ts = lazy_iso_ts.compute()
    assert got_iso_ts.dtype == np.dtype(np.float64)
    np.testing.assert_allclose(
        got_iso_ts, eager_iso_ts, rtol=1e-12, atol=1e-12, equal_nan=True
    )

    # 2. Isopycnal with f32 values + f64 precomputed density
    eager_iso_d = fp.ocean_vertical_interpolate(
        vals_f32,
        target="isopycnal",
        density=rho_f64,
        levels=dst_sigma,
        axis=0,
        auto_stream=False,
    )
    lazy_iso_d = fp.ocean_vertical_interpolate(
        da.from_array(vals_f32, chunks=(3, ny, nx)),
        target="isopycnal",
        density=da.from_array(rho_f64, chunks=(3, ny, nx)),
        levels=dst_sigma,
        axis=0,
    )
    assert lazy_iso_d.dtype == np.dtype(np.float64)
    got_iso_d = lazy_iso_d.compute()
    assert got_iso_d.dtype == np.dtype(np.float64)
    np.testing.assert_allclose(
        got_iso_d, eager_iso_d, rtol=1e-12, atol=1e-12, equal_nan=True
    )

    # 3. Depth with f32 values + 3D f64 source_depth + 2D f64 bathymetry
    eager_dep = fp.ocean_vertical_interpolate(
        vals_f32,
        target="depth",
        source_depth=src_z_f64,
        levels=dst_depth,
        bathymetry=bathy_f64,
        axis=0,
        auto_stream=False,
    )
    lazy_dep = fp.ocean_vertical_interpolate(
        da.from_array(vals_f32, chunks=(3, ny, nx)),
        target="depth",
        source_depth=da.from_array(src_z_f64, chunks=(3, ny, nx)),
        levels=dst_depth,
        bathymetry=bathy_f64,
        axis=0,
    )
    assert lazy_dep.dtype == np.dtype(np.float64)
    got_dep = lazy_dep.compute()
    assert got_dep.dtype == np.dtype(np.float64)
    np.testing.assert_allclose(
        got_dep, eager_dep, rtol=1e-12, atol=1e-12, equal_nan=True
    )

    # 4. Eager auto_stream=True with f32 values + f64 aux must also promote cleanly to float64.
    eager_stream_iso = fp.ocean_vertical_interpolate(
        vals_f32,
        target="isopycnal",
        temperature=temp_f64,
        salinity=sal_f64,
        levels=dst_sigma,
        axis=0,
        chunk_size=2,
        auto_stream=True,
    )
    assert eager_stream_iso.dtype == np.dtype(np.float64)
    np.testing.assert_allclose(
        eager_stream_iso, eager_iso_ts, rtol=1e-12, atol=1e-12, equal_nan=True
    )

    eager_stream_dep = fp.ocean_vertical_interpolate(
        vals_f32,
        target="depth",
        source_depth=src_z_f64,
        levels=dst_depth,
        bathymetry=bathy_f64,
        axis=0,
        chunk_size=2,
        auto_stream=True,
    )
    assert eager_stream_dep.dtype == np.dtype(np.float64)
    np.testing.assert_allclose(
        eager_stream_dep, eager_dep, rtol=1e-12, atol=1e-12, equal_nan=True
    )


def test_ocean_streaming_rejects_bad_edges_and_nonmono_src() -> None:
    """#335: StreamingOceanVerticalAccumulator rejects invalid edges and non-monotonic src_z."""
    with pytest.raises((ValueError, Exception)):
        StreamingOceanVerticalAccumulator.create(
            "conservative_depth",
            ncol=1,
            nlev=3,
            dst_coords=np.array([0.0, 30.0, 20.0, 50.0], dtype=np.float64),
            positive_down=True,
        )

    # Interior NaN target edge produces NaN cleanly without corrupting neighbors
    acc_nan = StreamingOceanVerticalAccumulator.create(
        "conservative_depth",
        ncol=1,
        nlev=3,
        dst_coords=np.array([0.0, 15.0, np.nan, 45.0, 80.0], dtype=np.float64),
        positive_down=True,
    )
    acc_nan.update(
        0,
        3,
        np.array([[1.0, 2.0, 3.0]], dtype=np.float64),
        np.array([0.0, 20.0, 60.0, 100.0], dtype=np.float64),
    )
    out = acc_nan.finalize()
    assert out.shape == (1, 4)
    np.testing.assert_allclose(out[0, 0], 1.0, rtol=1e-12, atol=1e-12)
    assert np.isnan(out[0, 1]) and np.isnan(out[0, 2])
    assert np.isfinite(out[0, 3])

    # Non-monotonic src_z across chunks rejected in depth linear & pchip modes
    for method in ("linear", "pchip"):
        acc_nm = StreamingOceanVerticalAccumulator.create(
            "depth",
            ncol=1,
            nlev=3,
            dst_coords=np.array([10.0, 20.0], dtype=np.float64),
            positive_down=True,
            method=method,
        )
        acc_nm.update(
            0,
            2,
            np.array([[1.0, 2.0]], dtype=np.float64),
            np.array([5.0, 25.0], dtype=np.float64),
        )
        with pytest.raises((ValueError, Exception)):
            acc_nm.update(
                2,
                3,
                np.array([[3.0]], dtype=np.float64),
                np.array([15.0], dtype=np.float64),
            )


def test_ocean_isopycnal_streaming_enforces_surface_to_bottom_depth() -> None:
    """Isopycnal streaming rejects bottom-to-top and non-monotonic depth with ValueError."""
    z_down = np.array([0.0, 20.0, 50.0, 90.0, 140.0, 200.0], dtype=np.float64)
    temp = np.array([[21.0, 18.0, 20.5, 16.0, 12.0, 8.0]], dtype=np.float64)
    sal = np.full_like(temp, 35.0)
    vals = np.array([[10.0, 30.0, 55.0, 85.0, 120.0, 170.0]], dtype=np.float64)
    target_sig = np.array([25.2, 26.0], dtype=np.float64)

    for positive_down in (True, False):
        z_good = z_down if positive_down else -z_down
        z_rev = z_good[::-1].copy()
        for inv_mode in ("monotone_envelope", "first_crossing", "deepest_crossing"):
            acc_ref = StreamingOceanVerticalAccumulator.create(
                "isopycnal",
                ncol=1,
                nlev=z_good.size,
                dst_coords=target_sig,
                positive_down=positive_down,
                inversion_mode=inv_mode,
            )
            acc_ref.update(0, z_good.size, vals, z_good, temp=temp, sal=sal)
            ref_out = acc_ref.finalize()

            acc_rev = StreamingOceanVerticalAccumulator.create(
                "isopycnal",
                ncol=1,
                nlev=z_good.size,
                dst_coords=target_sig,
                positive_down=positive_down,
                inversion_mode=inv_mode,
            )
            with pytest.raises(ValueError, match="surface-to-bottom"):
                acc_rev.update(0, z_good.size, vals, z_rev, temp=temp, sal=sal)

            # Multi-chunk seam rejection leaves state intact for valid retry (1D and 3D).
            for use_3d in (False, True):
                acc = StreamingOceanVerticalAccumulator.create(
                    "isopycnal",
                    ncol=1,
                    nlev=z_good.size,
                    dst_coords=target_sig,
                    positive_down=positive_down,
                    inversion_mode=inv_mode,
                )
                c0 = z_good[None, :3] if use_3d else z_good[:3]
                c1_bad = (
                    np.array([[z_good[1], z_good[4], z_good[5]]], dtype=np.float64)
                    if use_3d
                    else np.array([z_good[1], z_good[4], z_good[5]], dtype=np.float64)
                )
                c1_good = z_good[None, 3:] if use_3d else z_good[3:]
                acc.update(0, 3, vals[:, :3], c0, temp=temp[:, :3], sal=sal[:, :3])
                with pytest.raises(ValueError, match="surface-to-bottom"):
                    acc.update(
                        3, 6, vals[:, 3:], c1_bad, temp=temp[:, 3:], sal=sal[:, 3:]
                    )
                acc.update(3, 6, vals[:, 3:], c1_good, temp=temp[:, 3:], sal=sal[:, 3:])
                out = acc.finalize()
                np.testing.assert_allclose(
                    out, ref_out, rtol=1e-12, atol=1e-12, equal_nan=True
                )


def test_regridder_non_csr_vector_src_mask_spatial_and_per_field() -> None:
    """#337: Regridder._apply_vector_eager honors spatial & per-field src_mask on non-CSR paths."""
    src_grid = regular_latlon_grid(lat_step=15.0, lon_step=15.0)
    tgt_grid = regular_latlon_grid(lat_step=20.0, lon_step=20.0)
    rng = np.random.default_rng(337)
    nlat, nlon = src_grid.nlat, src_grid.nlon
    u = 5.0 + rng.standard_normal((3, nlat, nlon))
    v = -3.0 + rng.standard_normal((3, nlat, nlon))

    # 1. Spatial 2D src_mask on non-CSR path (quadratic12 + shape_preserving=True uses 3D Cartesian branch)
    mask_2d = np.ones((nlat, nlon), dtype=bool)
    mask_2d[3:8, 6:14] = False
    rg_2d = Regridder(
        source_grid=src_grid,
        target_grid=tgt_grid,
        method="quadratic12",
        shape_preserving=True,
        src_mask=mask_2d,
    )
    assert not rg_2d._is_csr_vector_supported()
    u_2d, v_2d = rg_2d.apply_vector(u, v, axis=(-2, -1), chunk_size=2)

    vx, vy, vz = uv_to_cartesian_3d(u, v, grid=src_grid, axis=(-2, -1))
    rg_ref_2d = Regridder(
        source_grid=src_grid,
        target_grid=tgt_grid,
        method="quadratic12",
        shape_preserving=True,
        src_mask=mask_2d,
    )
    vx_r = rg_ref_2d.regrid_values(vx, axis=(-2, -1), chunk_size=None)
    vy_r = rg_ref_2d.regrid_values(vy, axis=(-2, -1), chunk_size=None)
    vz_r = rg_ref_2d.regrid_values(vz, axis=(-2, -1), chunk_size=None)
    u_ref_2d, v_ref_2d = cartesian_3d_to_uv(
        vx_r, vy_r, vz_r, grid=tgt_grid, axis=(-2, -1)
    )
    np.testing.assert_allclose(u_2d, u_ref_2d, rtol=1e-12, atol=1e-12, equal_nan=True)
    np.testing.assert_allclose(v_2d, v_ref_2d, rtol=1e-12, atol=1e-12, equal_nan=True)
    assert np.isnan(u_2d).any()

    # 2. Per-field 3D src_mask with slabbing (chunk_size=1)
    mask_3d = np.ones((3, nlat, nlon), dtype=bool)
    mask_3d[0, 2:6, 4:10] = False
    mask_3d[1, 6:10, 10:18] = False
    mask_3d[2, :, :4] = False
    rg_3d = Regridder(
        source_grid=src_grid,
        target_grid=tgt_grid,
        method="quadratic12",
        shape_preserving=True,
        src_mask=mask_3d,
    )
    u_3d, v_3d = rg_3d.apply_vector(u, v, axis=(-2, -1), chunk_size=1)
    for k in range(3):
        rg_k = Regridder(
            source_grid=src_grid,
            target_grid=tgt_grid,
            method="quadratic12",
            shape_preserving=True,
            src_mask=mask_3d[k],
        )
        uk_ref, vk_ref = rg_k.apply_vector(u[k], v[k], axis=(-2, -1))
        np.testing.assert_allclose(
            u_3d[k], uk_ref, rtol=1e-12, atol=1e-12, equal_nan=True
        )
        np.testing.assert_allclose(
            v_3d[k], vk_ref, rtol=1e-12, atol=1e-12, equal_nan=True
        )


def test_horizontal_interpolate_projected_and_cubed_sphere_dispatch() -> None:
    """#337: horizontal_interpolate supports ProjectedGrid & CubedSphereGrid sources via shared dispatch."""
    tgt_grid = "LL30.0"

    lcc = lambert_conformal_grid(
        nx=5, ny=4, dx=25_000.0, dy=25_000.0, lat1=35.0, lat2=55.0, lon0=10.0
    )
    field_lcc = np.arange(20, dtype=np.float64).reshape(4, 5)
    for method in ("bilinear", "nearest"):
        got = horizontal_interpolate(
            field_lcc, source_grid=lcc, target_grid=tgt_grid, method=method
        )
        ref = regrid_values(
            field_lcc, source_grid=lcc, target_grid=tgt_grid, method=method
        )
        np.testing.assert_allclose(got, ref, rtol=1e-12, atol=1e-12, equal_nan=True)

    with pytest.raises(ValueError, match="conservative regridding supports"):
        horizontal_interpolate(
            field_lcc, source_grid=lcc, target_grid=tgt_grid, method="conservative"
        )

    cs = CubedSphereGrid(4)
    field_cs = np.arange(cs.size, dtype=np.float64).reshape(cs.shape)
    for method in ("bilinear", "nearest"):
        got_cs = horizontal_interpolate(
            field_cs, source_grid=cs, target_grid="F8", method=method, axis=(0, 1, 2)
        )
        ref_cs = regrid_values(
            field_cs, source_grid=cs, target_grid="F8", method=method, axis=(0, 1, 2)
        )
        np.testing.assert_allclose(
            got_cs, ref_cs, rtol=1e-12, atol=1e-12, equal_nan=True
        )

    got_cs_cons = horizontal_interpolate(
        field_cs,
        source_grid=cs,
        target_grid="F8",
        method="conservative",
        axis=(0, 1, 2),
    )
    ref_cs_cons = conservative_interpolate(
        field_cs, source_grid=cs, target_grid="F8", axis=(0, 1, 2)
    )
    np.testing.assert_allclose(
        got_cs_cons, ref_cs_cons, rtol=1e-12, atol=1e-12, equal_nan=True
    )


def test_mass_correction_empty_batch_returns_clean_empty_arrays() -> None:
    """#337: Empty-batch inputs in mass_correction ops must return empty outputs cleanly."""
    g = "F8"
    shape = (0, 16, 32)
    empty_rhs = np.empty(shape, dtype=np.float64)
    res_p = solve_spherical_poisson(empty_rhs, grid=g)
    assert res_p["grad_chi_u"].shape == shape
    assert res_p["grad_chi_v"].shape == shape
    assert res_p["chi"].shape == shape
    assert res_p["global_mean_rhs"].shape == (0,)

    div = spectral_flux_divergence(empty_rhs, empty_rhs, grid=g)
    assert div.shape == shape

    mc = diagnose_gpmasscor(
        empty_rhs, grid=g, mass_target=np.empty((0,), dtype=np.float64)
    )
    assert mc["lnsp_corrected"].shape == shape
    assert mc["ps_corrected"].shape == shape
    assert mc["delta_ps"].shape == shape
    assert mc["weights"].shape == shape
    assert mc["dm"].shape == (0,)
