"""Contracts for irregular_ll routing, grid_spec dispatch, and off-domain projections."""

from __future__ import annotations

import json

import numpy as np
import pytest
import xarray as xr

from fullpos import (
    ProjectedGrid,
    RegularLatLonGrid,
    albers_grid,
    fe_interpolate,
    healpix_interpolate,
    interpolate_3d_points,
    irregular_latlon_grid,
    laea_grid,
    nabla_gradient,
    register_xarray_accessor,
    regrid,
    regrid_values,
    solve_spherical_poisson,
    space_view_grid,
    vector_interpolate,
)
from fullpos.grids import cubed_sphere_grid, parse_grid
from fullpos.interpolation.unstructured import resolve_unstructured_dispatch
from fullpos.metadata import (
    resolve_source_grid,
    resolve_target_grid,
    update_cropped_grid_attrs,
)
from fullpos.regridder import Regridder
from fullpos.surface import masked_regrid_values


def test_mapping_grid_spec_resolution_and_dataset_validation() -> None:
    src_grid = parse_grid("O8")
    da = xr.DataArray(
        np.arange(src_grid.size, dtype=np.float64),
        dims=("values",),
        attrs=src_grid.to_grib_attrs(),
    )

    assert resolve_source_grid(da, {"grid": "O8"}) == src_grid
    assert resolve_target_grid(da, {"grid": "O12"}) == parse_grid("O12")

    ill_spec = {
        "type": "irregular_ll",
        "latitudes": [40.0, 20.0, 0.0],
        "longitudes": [0.0, 12.0, 35.0],
    }
    resolved_ill = resolve_target_grid(da, ill_spec)
    assert isinstance(resolved_ill, RegularLatLonGrid)
    assert resolved_ill.is_irregular_ll

    ds = xr.Dataset(
        {"t": da, "scalar": xr.DataArray(1.0)},
    )
    with pytest.raises(ValueError):
        regrid(ds, target_grid="NOT_A_VALID_GRID", skip_non_horizontal=True)
    with pytest.raises(ValueError):
        regrid(
            ds, target_grid={"type": "unknown_grid_family"}, skip_non_horizontal=True
        )

    cropped_attrs = update_cropped_grid_attrs(
        {},
        grid_kind="irregular_ll",
        lats=[40.0, 20.0],
        lons=[10.0, 25.0],
    )
    assert cropped_attrs["GRIB_gridType"] == "irregular_ll"
    assert "GRIB_iDirectionIncrementInDegrees" not in cropped_attrs

    out_ll_map = regrid(da, target_grid={"grid": [30.0, 30.0]}, method="linear")
    assert out_ll_map.shape == (6, 12)
    assert np.all(np.isfinite(out_ll_map.values))


def test_unstructured_dispatch_resolves_named_json_and_mapping_specs() -> None:
    for spec in (
        "LAEA-EFAS-5km",
        "SMUFF-OPERA-2km",
        json.dumps({"grid": "LAEA-EFAS-5km"}),
        {"grid": "LAEA-EFAS-5km"},
        {"type": "irregular_ll", "latitudes": [30.0, 10.0], "longitudes": [0.0, 15.0]},
    ):
        dispatched = resolve_unstructured_dispatch(spec, "linear")
        assert dispatched is not None
        assert dispatched[0] == "fe"

    dispatched_lfr = resolve_unstructured_dispatch("CS-LFR-4", "nearest")
    assert dispatched_lfr is not None
    assert dispatched_lfr[0] == "knn"

    lfr_src = parse_grid("CS-LFR-4")
    vals_lfr = np.ones(lfr_src.shape, dtype=np.float64)
    out_lfr = regrid_values(
        vals_lfr, source_grid="CS-LFR-4", target_grid="LL30", method="nearest"
    )
    assert out_lfr.shape == (6, 12)
    assert np.allclose(out_lfr, 1.0, atol=1.0e-12)

    cs_src = cubed_sphere_grid(4)
    vals_cs = np.ones(cs_src.shape, dtype=np.float64)
    out_cs = regrid_values(
        vals_cs, source_grid=cs_src, target_grid="LL30", method="linear"
    )
    assert out_cs.shape == (6, 12)
    assert np.allclose(out_cs, 1.0, atol=1.0e-12)


def test_irregular_ll_target_routing_linear_and_masked_across_apis() -> None:
    dask_array = pytest.importorskip("dask.array")
    register_xarray_accessor()

    src = parse_grid("O8")
    ill_tgt = irregular_latlon_grid([50.0, 30.0, 5.0, -25.0], [5.0, 40.0, 150.0, 310.0])
    vals = np.linspace(260.0, 300.0, src.size, dtype=np.float64)
    da = xr.DataArray(vals, dims=("values",), attrs=src.to_grib_attrs(), name="t2m")
    ds = xr.Dataset({"t2m": da})

    for method_name in ("linear", "masked"):
        rg = Regridder(src, ill_tgt, method=method_name)
        out_rg = rg(vals)
        out_rv = regrid_values(
            vals, source_grid=src, target_grid=ill_tgt, method=method_name
        )
        out_da = regrid(da, target_grid=ill_tgt, method=method_name)
        out_acc = da.fp.regrid(target_grid=ill_tgt, method=method_name)
        out_ds = regrid(ds, target_grid=ill_tgt, method=method_name)

        assert out_rg.shape == (ill_tgt.nlat, ill_tgt.nlon)
        assert np.all(np.isfinite(out_rg))
        np.testing.assert_allclose(out_rv, out_rg, atol=1.0e-12)
        np.testing.assert_allclose(out_da.values, out_rg, atol=1.0e-12)
        np.testing.assert_allclose(out_acc.values, out_rg, atol=1.0e-12)
        np.testing.assert_allclose(out_ds["t2m"].values, out_rg, atol=1.0e-12)
        assert out_da.attrs["GRIB_gridType"] == "irregular_ll"

        da_lazy = da.copy(data=dask_array.from_array(vals, chunks=(src.size,)))
        out_lazy = regrid(da_lazy, target_grid=ill_tgt, method=method_name).compute()
        np.testing.assert_allclose(out_lazy.values, out_rg, atol=1.0e-12)

    with pytest.raises(ValueError, match="irregular_ll"):
        Regridder(ill_tgt, src, method="quadratic12")
    with pytest.raises(ValueError, match="irregular_ll"):
        Regridder(ill_tgt, src, method="quadratic12_monotonic")


def test_irregular_ll_global_periodicity_bridge_healpix_masked_and_sl3d() -> None:
    lats_g = np.array([82.0, 50.0, 15.0, -15.0, -50.0, -82.0])
    lons_g = np.array([0.0, 10.0, 45.0, 90.0, 150.0, 220.0, 300.0, 355.0])
    ill_global = irregular_latlon_grid(lats_g, lons_g)
    field_g = np.cos(np.deg2rad(lats_g))[:, None] * np.ones(
        (1, lons_g.size), dtype=np.float64
    )

    # Periodic wrap seam between 355 deg and 360/0 deg must interpolate cleanly without NaNs.
    seam_out = fe_interpolate(
        field_g,
        source_grid=ill_global,
        target_lats=[30.0, 30.0],
        target_lons=[357.5, 359.5],
        axis=(-2, -1),
    )
    assert np.all(np.isfinite(seam_out))
    rg_seam = Regridder(
        ill_global,
        irregular_latlon_grid([30.0, -30.0], [357.5, 359.5]),
        method="linear",
    )
    assert np.all(np.isfinite(rg_seam(field_g)))

    # Regional irregular_ll remains non-periodic across the wrap seam.
    ill_regional = irregular_latlon_grid([30.0, 10.0, -10.0], [0.0, 100.0, 200.0])
    reg_out = fe_interpolate(
        np.ones((3, 3), dtype=np.float64),
        source_grid=ill_regional,
        target_lats=[20.0],
        target_lons=[350.0],
        axis=(-2, -1),
    )
    assert np.isnan(reg_out[0])

    # Spherical mass-correction bridge preserves kind="irregular_ll".
    rhs = np.sin(np.deg2rad(lats_g))[:, None] * np.ones(
        (1, lons_g.size), dtype=np.float64
    )
    chi_res = solve_spherical_poisson(rhs, grid=ill_global)
    chi = chi_res["chi"]
    assert chi.shape == (lats_g.size, lons_g.size)
    assert np.all(np.isfinite(chi))

    # healpix_interpolate and masked_regrid_values handle irregular_ll sources cleanly.
    hp_out_bil = healpix_interpolate(
        field_g, source_grid=ill_global, target_grid="H4", method="bilinear"
    )
    hp_out_nn = healpix_interpolate(
        field_g, source_grid=ill_global, target_grid="H4", method="nearest"
    )
    assert hp_out_bil.shape == (12 * 16,)
    assert np.all(np.isfinite(hp_out_bil))
    assert np.all(np.isfinite(hp_out_nn))

    masked_field = field_g.copy()
    masked_field[0, 0] = np.nan
    masked_out = masked_regrid_values(
        masked_field,
        source_grid=ill_global,
        target_grid="O8",
        method="bilinear",
    )
    assert masked_out.shape == (parse_grid("O8").size,)
    assert np.isfinite(masked_out).any()

    # sl3d rejects irregular_ll explicitly rather than failing uniform-360 spacing validation.
    with pytest.raises(ValueError, match="irregular_ll"):
        interpolate_3d_points(
            np.ones((2, ill_global.nlat, ill_global.nlon), dtype=np.float64),
            [20.0],
            [10.0],
            [700.0],
            source_grid=ill_global,
            levels=[500.0, 850.0],
        )


def test_offdomain_finite_coord_handling_across_space_view_albers_and_laea() -> None:
    o12 = parse_grid("O12")
    proj_grids: list[ProjectedGrid] = [
        space_view_grid(nx=11, ny=11, dx=0.04, dy=0.04, sat_lat=0.0, sat_lon=0.0),
        albers_grid(
            nx=9,
            ny=9,
            dx=4_000_000.0,
            dy=4_000_000.0,
            lat1=30.0,
            lat2=60.0,
            lat0=45.0,
            lon0=10.0,
        ),
        laea_grid(
            nx=9,
            ny=9,
            dx=4_000_000.0,
            dy=4_000_000.0,
            lat0=50.0,
            lon0=10.0,
        ),
    ]

    src_o12 = np.linspace(260.0, 310.0, o12.size, dtype=np.float64)
    u_o12 = np.full(o12.size, 5.0, dtype=np.float64)
    v_o12 = np.full(o12.size, -3.0, dtype=np.float64)
    hp_grid = parse_grid("H8")
    src_hp = np.ones(hp_grid.size, dtype=np.float64)

    for pg in proj_grids:
        mask = pg.earth_disk_mask()
        assert bool(mask.any())
        assert not bool(mask.all()), f"expected off-domain pixels for {pg.projection}"

        # Target paths: O12 -> pg
        out_regrid = regrid(src_o12, source_grid=o12, target_grid=pg, method="linear")
        assert out_regrid.shape == pg.shape
        assert np.all(np.isfinite(out_regrid[mask]))
        assert np.all(np.isnan(out_regrid[~mask]))

        rg_to = Regridder(o12, pg, method="bilinear")
        csr_to = rg_to.to_scipy_csr()
        rp_to, ci_to, ws_to, sh_to = rg_to.weights_csr()
        rp_buf, ci_buf, ws_buf, sh_buf = rg_to.to_csr_buffers()
        assert csr_to.shape == (pg.size, o12.size)
        assert sh_to == (pg.size, o12.size)
        assert sh_buf == (pg.size, o12.size)
        assert rp_to.size == pg.size + 1
        assert ci_to.size == ws_to.size
        assert rp_buf.size == pg.size + 1
        assert ci_buf.size == ws_buf.size

        u_to, v_to = vector_interpolate(
            u_o12, v_o12, source_grid=o12, target_grid=pg, method="bilinear"
        )
        assert np.all(np.isfinite(u_to[mask]))
        assert np.all(np.isfinite(v_to[mask]))
        assert np.all(np.isnan(u_to[~mask]))
        assert np.all(np.isnan(v_to[~mask]))

        hp_to = healpix_interpolate(
            src_hp, source_grid=hp_grid, target_grid=pg, method="bilinear"
        )
        assert np.all(np.isfinite(hp_to[mask]))
        assert np.all(np.isnan(hp_to[~mask]))

        # Source paths: pg -> O12
        lats_2d, lons_2d, _, _, _ = pg.latlon_and_rotation()
        pg_field = np.where(
            mask, np.cos(np.deg2rad(np.where(mask, lats_2d, 0.0))), np.nan
        )
        out_from = regrid(pg_field, source_grid=pg, target_grid=o12, method="linear")
        assert out_from.shape == (o12.size,)
        assert np.isfinite(out_from).any()

        rg_from = Regridder(pg, o12, method="fe")
        csr_from = rg_from.to_scipy_csr()
        rp_from, ci_from, ws_from, sh_from = rg_from.weights_csr()
        rp_from_buf, ci_from_buf, ws_from_buf, sh_from_buf = rg_from.to_csr_buffers()
        assert csr_from.shape == (o12.size, pg.size)
        assert sh_from == (o12.size, pg.size)
        assert sh_from_buf == (o12.size, pg.size)
        assert rp_from.size == o12.size + 1
        assert ci_from.size == ws_from.size
        assert rp_from_buf.size == o12.size + 1
        assert ci_from_buf.size == ws_from_buf.size

        u_pg = np.where(mask, 4.0, np.nan)
        v_pg = np.where(mask, -2.0, np.nan)
        u_from, v_from = vector_interpolate(
            u_pg, v_pg, source_grid=pg, target_grid=o12, method="fe"
        )
        assert u_from.shape == (o12.size,)
        assert np.isfinite(u_from).any()
        assert np.isfinite(v_from).any()

        gx, gy = nabla_gradient(pg_field, grid=pg)
        assert gx.shape == pg.shape
        assert gy.shape == pg.shape
        assert np.all(np.isnan(gx[~mask]))
        assert np.all(np.isnan(gy[~mask]))
        assert np.isfinite(gx[mask]).any()
        assert np.isfinite(gy[mask]).any()
