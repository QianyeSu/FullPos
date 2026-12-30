"""Regression tests for Schmidt, mass-correction, metadata, and regular_ll grid fixes (#227, #228, #240, #262, #266, #267)."""

from __future__ import annotations

import dask.array as dask_da
import numpy as np
import pytest
import xarray as xr

import fullpos as fp
from fullpos import (
    Regridder,
    bandpass_spectral_filter,
    cesaro_summation_filter,
    conservative_interpolate,
    crop_area,
    diagnose_gpmasscor,
    nabla_gradient,
    register_xarray_accessor,
    schmidt_rotate_winds,
    schmidt_spectral_fit,
    schmidt_spectral_regrid,
    schmidt_spectral_regrid_vector,
    solve_spherical_poisson,
    spectral_flux_divergence,
)
from fullpos.filters.spectral import _try_infer_dataarray_grid
from fullpos.grids import (
    GaussianGrid,
    RegularLatLonGrid,
    infer_grid_from_attrs,
    parse_grid,
    regular_latlon_grid,
)
from fullpos.mass_correction import _resolve_spectral_grid
from fullpos.metadata import infer_source_grid, resolve_source_grid, resolve_target_grid

# ---------------------------------------------------------------------------
# Issue #227: schmidt_rotate_winds inverse-permutation axis restoration
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("use_dask", [False, True])
def test_schmidt_rotate_winds_reversed_and_non_adjacent_axes(use_dask: bool) -> None:
    g = parse_grid("F4")  # shape (8, 16)
    nlat, nlon = g.nlat, g.work_nlon
    rng = np.random.default_rng(227)

    # 1. Reversed horizontal axes (lon, lat)
    u_canon = rng.standard_normal((nlat, nlon))
    v_canon = rng.standard_normal((nlat, nlon))
    uo_ref, vo_ref = schmidt_rotate_winds(
        u_canon, v_canon, grid=g, rstret=1.6, lon_p=15.0, lat_p=50.0
    )

    u_rev = u_canon.T.copy()
    v_rev = v_canon.T.copy()
    u_in = dask_da.from_array(u_rev, chunks=(8, 4)) if use_dask else u_rev
    v_in = dask_da.from_array(v_rev, chunks=(8, 4)) if use_dask else v_rev
    uo_rev, vo_rev = schmidt_rotate_winds(
        u_in, v_in, grid=g, rstret=1.6, lon_p=15.0, lat_p=50.0, axis=(1, 0)
    )
    uo_rev_np = uo_rev.compute() if use_dask else uo_rev
    vo_rev_np = vo_rev.compute() if use_dask else vo_rev
    assert uo_rev_np.shape == (nlon, nlat)
    np.testing.assert_allclose(uo_rev_np, uo_ref.T, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(vo_rev_np, vo_ref.T, rtol=1e-12, atol=1e-12)

    da_u_rev = xr.DataArray(u_in, dims=("longitude", "latitude"), name="u")
    da_v_rev = xr.DataArray(v_in, dims=("longitude", "latitude"), name="v")
    da_uo_rev, da_vo_rev = schmidt_rotate_winds(
        da_u_rev, da_v_rev, grid=g, rstret=1.6, lon_p=15.0, lat_p=50.0
    )
    assert da_uo_rev.dims == ("longitude", "latitude")
    assert da_uo_rev.shape == (nlon, nlat)
    np.testing.assert_allclose(da_uo_rev.values, uo_ref.T, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(da_vo_rev.values, vo_ref.T, rtol=1e-12, atol=1e-12)

    # 2. Non-adjacent axes (lat, level, lon) for both nlev != nlon and nlev == nlon
    for nlev in (5, nlon):
        u_3d_ref = rng.standard_normal((nlev, nlat, nlon))
        v_3d_ref = rng.standard_normal((nlev, nlat, nlon))
        uo_3d_ref, vo_3d_ref = schmidt_rotate_winds(
            u_3d_ref, v_3d_ref, grid=g, rstret=1.6, lon_p=15.0, lat_p=50.0
        )
        u_nonadj = np.moveaxis(u_3d_ref, 0, 1).copy()  # (lat, level, lon)
        v_nonadj = np.moveaxis(v_3d_ref, 0, 1).copy()
        u_3_in = (
            dask_da.from_array(u_nonadj, chunks=(nlat, max(2, nlev // 2), nlon))
            if use_dask
            else u_nonadj
        )
        v_3_in = (
            dask_da.from_array(v_nonadj, chunks=(nlat, max(2, nlev // 2), nlon))
            if use_dask
            else v_nonadj
        )

        uo_nonadj, vo_nonadj = schmidt_rotate_winds(
            u_3_in, v_3_in, grid=g, rstret=1.6, lon_p=15.0, lat_p=50.0, axis=(0, 2)
        )
        uo_nonadj_np = uo_nonadj.compute() if use_dask else uo_nonadj
        vo_nonadj_np = vo_nonadj.compute() if use_dask else vo_nonadj
        assert uo_nonadj_np.shape == (nlat, nlev, nlon)
        np.testing.assert_allclose(
            np.moveaxis(uo_nonadj_np, 1, 0), uo_3d_ref, rtol=1e-12, atol=1e-12
        )
        np.testing.assert_allclose(
            np.moveaxis(vo_nonadj_np, 1, 0), vo_3d_ref, rtol=1e-12, atol=1e-12
        )

        da_u_na = xr.DataArray(
            u_3_in, dims=("latitude", "level", "longitude"), name="u"
        )
        da_v_na = xr.DataArray(
            v_3_in, dims=("latitude", "level", "longitude"), name="v"
        )
        da_uo_na, da_vo_na = schmidt_rotate_winds(
            da_u_na, da_v_na, grid=g, rstret=1.6, lon_p=15.0, lat_p=50.0
        )
        assert da_uo_na.dims == ("latitude", "level", "longitude")
        assert da_uo_na.shape == (nlat, nlev, nlon)
        np.testing.assert_allclose(
            np.moveaxis(da_uo_na.values, 1, 0), uo_3d_ref, rtol=1e-12, atol=1e-12
        )
        np.testing.assert_allclose(
            np.moveaxis(da_vo_na.values, 1, 0), vo_3d_ref, rtol=1e-12, atol=1e-12
        )


# ---------------------------------------------------------------------------
# Issue #267: Schmidt metadata hygiene, u/v dim alignment, scalar lon/lat
# ---------------------------------------------------------------------------


def test_schmidt_metadata_hygiene_and_filter_interop() -> None:
    g_f8 = parse_grid("F8")
    gp_da = xr.DataArray(
        np.ones((3, g_f8.nlat, g_f8.work_nlon), dtype=np.float64),
        dims=("level", "latitude", "longitude"),
        attrs={"GRIB_gridType": "regular_gg", "GRIB_N": 8, "GRIB_shortName": "t"},
    )
    spec_da = schmidt_spectral_fit(gp_da, grid="F8")
    assert _try_infer_dataarray_grid(spec_da, None) is None
    assert spec_da.attrs["GRIB_shortName"] == "t"

    # Spectral filters must accept spec_da without misclassifying it as grid-point F8
    ces = cesaro_summation_filter(spec_da)
    bp = bandpass_spectral_filter(spec_da, min_m=0, max_m=4, min_n=0, max_n=4)
    assert ces.dims == spec_da.dims
    assert bp.dims == spec_da.dims

    # Regrid O8 -> F16 must replace stale O8/GRIB_pl attrs with F16 attrs
    g_o8 = parse_grid("O8")
    o8_da = xr.DataArray(
        np.ones(g_o8.size, dtype=np.float64),
        dims=("values",),
        attrs={
            "GRIB_gridType": "reduced_gg",
            "GRIB_N": 8,
            "GRIB_pl": list(g_o8.pl),
            "GRIB_shortName": "z",
        },
    )
    f16_da = schmidt_spectral_regrid(o8_da, source_grid="O8", target_grid="F16")
    assert infer_source_grid(f16_da) == "F16"
    assert "GRIB_pl" not in f16_da.attrs
    assert f16_da.attrs["GRIB_shortName"] == "z"

    # Tilted/stretched regrid O8 -> F16 also clears stale O8 attrs
    f16_tilt = schmidt_spectral_regrid(
        o8_da,
        source_grid="O8",
        target_grid="F16",
        tgt_rstret=1.5,
        tgt_lon_p=5.0,
        tgt_lat_p=45.0,
    )
    assert infer_source_grid(f16_tilt) == "F16"
    assert "GRIB_pl" not in f16_tilt.attrs


def test_schmidt_wind_pair_dataarray_dim_alignment() -> None:
    g = parse_grid("F8")
    rng = np.random.default_rng(267)
    u_arr = rng.standard_normal((4, 4, g.nlat, g.work_nlon))
    v_arr = rng.standard_normal((4, 4, g.nlat, g.work_nlon))

    u_da = xr.DataArray(
        u_arr, dims=("time", "level", "latitude", "longitude"), name="u"
    )
    v_da_canon = xr.DataArray(
        v_arr, dims=("time", "level", "latitude", "longitude"), name="v"
    )
    v_da_trans = v_da_canon.transpose("level", "time", "latitude", "longitude")

    uo_ref, vo_ref = schmidt_rotate_winds(
        u_da, v_da_canon, grid=g, rstret=1.5, lon_p=2.0, lat_p=45.0
    )
    uo, vo = schmidt_rotate_winds(
        u_da, v_da_trans, grid=g, rstret=1.5, lon_p=2.0, lat_p=45.0
    )
    assert uo.dims == u_da.dims and vo.dims == u_da.dims
    np.testing.assert_allclose(
        uo.values, uo_ref.values, rtol=1e-12, atol=1e-12, equal_nan=True
    )
    np.testing.assert_allclose(
        vo.values, vo_ref.values, rtol=1e-12, atol=1e-12, equal_nan=True
    )

    # Also test schmidt_spectral_regrid_vector with transposed square leading dims
    ur_ref, vr_ref = schmidt_spectral_regrid_vector(
        u_da,
        v_da_canon,
        source_grid="F8",
        target_grid="F16",
        tgt_rstret=1.5,
        tgt_lon_p=2.0,
        tgt_lat_p=45.0,
    )
    ur, vr = schmidt_spectral_regrid_vector(
        u_da,
        v_da_trans,
        source_grid="F8",
        target_grid="F16",
        tgt_rstret=1.5,
        tgt_lon_p=2.0,
        tgt_lat_p=45.0,
    )
    assert ur.dims == ur_ref.dims and vr.dims == vr_ref.dims
    np.testing.assert_allclose(
        ur.values, ur_ref.values, rtol=1e-12, atol=1e-12, equal_nan=True
    )
    np.testing.assert_allclose(
        vr.values, vr_ref.values, rtol=1e-12, atol=1e-12, equal_nan=True
    )

    # Pointwise DataArray alignment
    lon_pt = np.array([10.0, 20.0])
    lat_pt = np.array([35.0, 55.0])
    up_da = xr.DataArray(
        rng.standard_normal((3, 3, 2)), dims=("time", "level", "pt"), name="u"
    )
    vp_canon = xr.DataArray(
        rng.standard_normal((3, 3, 2)), dims=("time", "level", "pt"), name="v"
    )
    vp_trans = vp_canon.transpose("level", "time", "pt")
    up_o_ref, vp_o_ref = schmidt_rotate_winds(
        up_da, vp_canon, lon=lon_pt, lat=lat_pt, rstret=1.5, lon_p=10.0, lat_p=60.0
    )
    up_o, vp_o = schmidt_rotate_winds(
        up_da, vp_trans, lon=lon_pt, lat=lat_pt, rstret=1.5, lon_p=10.0, lat_p=60.0
    )
    np.testing.assert_allclose(
        up_o.values, up_o_ref.values, rtol=1e-12, atol=1e-12, equal_nan=True
    )
    np.testing.assert_allclose(
        vp_o.values, vp_o_ref.values, rtol=1e-12, atol=1e-12, equal_nan=True
    )

    # Mismatched dim names must raise ValueError
    v_bad = xr.DataArray(v_arr, dims=("time", "member", "latitude", "longitude"))
    with pytest.raises(ValueError, match="do not match"):
        schmidt_rotate_winds(u_da, v_bad, grid=g)


@pytest.mark.parametrize("use_dask", [False, True])
def test_schmidt_rotate_winds_scalar_lon_lat_pointwise(use_dask: bool) -> None:
    lon_s, lat_s = 0.0, 45.0
    lon_1 = np.array([lon_s], dtype=np.float64)
    lat_1 = np.array([lat_s], dtype=np.float64)
    rng = np.random.default_rng(2670)

    for shape in ((), (5,), (3, 4)):
        u_np = rng.standard_normal(shape)
        v_np = rng.standard_normal(shape)
        uo_ref, vo_ref = schmidt_rotate_winds(
            u_np[..., None],
            v_np[..., None],
            lon=lon_1,
            lat=lat_1,
            rstret=1.5,
            lon_p=10.0,
            lat_p=60.0,
        )
        uo_ref = uo_ref[..., 0]
        vo_ref = vo_ref[..., 0]

        if use_dask:
            chunks = () if shape == () else tuple(min(2, s) for s in shape)
            u_in = dask_da.from_array(u_np, chunks=chunks)
            v_in = dask_da.from_array(v_np, chunks=chunks)
        else:
            u_in, v_in = u_np, v_np

        uo, vo = schmidt_rotate_winds(
            u_in, v_in, lon=lon_s, lat=lat_s, rstret=1.5, lon_p=10.0, lat_p=60.0
        )
        uo_v = uo.compute() if use_dask else uo
        vo_v = vo.compute() if use_dask else vo
        assert np.asarray(uo_v).shape == shape
        assert np.asarray(vo_v).shape == shape
        np.testing.assert_allclose(uo_v, uo_ref, rtol=1e-12, atol=1e-12, equal_nan=True)
        np.testing.assert_allclose(vo_v, vo_ref, rtol=1e-12, atol=1e-12, equal_nan=True)


# ---------------------------------------------------------------------------
# Issues #228 & #266: mass_correction grid inference, axis & Dask alignment
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("grid_spec", ["F8", "O8", "N8_classic", "LL10.0"])
def test_mass_correction_resolve_spectral_grid_none_and_explicit(
    grid_spec: str,
) -> None:
    if grid_spec == "N8_classic":
        pl = [16, 20, 24, 28, 32, 32, 32, 32, 32, 32, 32, 32, 28, 24, 20, 16]
        g = fp.grids.classic_reduced_grid_from_pl(8, pl)
        da_in = xr.DataArray(
            np.full(g.size, np.log(101325.0), dtype=np.float64),
            dims=("values",),
            attrs={"GRIB_gridType": "reduced_gg", "GRIB_N": 8, "GRIB_pl": list(g.pl)},
        )
    else:
        g = parse_grid(grid_spec)
        if isinstance(g, RegularLatLonGrid):
            da_in = xr.DataArray(
                np.full((g.nlat, g.nlon), np.log(101325.0), dtype=np.float64),
                dims=("latitude", "longitude"),
                coords={"latitude": g.lat_values(), "longitude": g.lon_values()},
                attrs=g.to_grib_attrs(),
            )
        elif g.is_reduced:
            da_in = xr.DataArray(
                np.full(g.size, np.log(101325.0), dtype=np.float64),
                dims=("values",),
                attrs=g.to_grib_attrs(),
            )
        else:
            da_in = xr.DataArray(
                np.full((g.nlat, g.work_nlon), np.log(101325.0), dtype=np.float64),
                dims=("latitude", "longitude"),
                attrs=g.to_grib_attrs(),
            )

    assert _resolve_spectral_grid(da_in, None) == g
    rhs_da = (da_in - da_in.mean()).assign_attrs(da_in.attrs)
    res_auto = solve_spherical_poisson(rhs_da)
    res_expl = solve_spherical_poisson(rhs_da, grid=g)
    np.testing.assert_allclose(
        res_auto["chi"].values, res_expl["chi"].values, rtol=1e-12, atol=1e-12
    )

    div_auto = spectral_flux_divergence(res_auto["grad_chi_u"], res_auto["grad_chi_v"])
    div_expl = spectral_flux_divergence(
        res_expl["grad_chi_u"], res_expl["grad_chi_v"], grid=g
    )
    np.testing.assert_allclose(div_auto.values, div_expl.values, rtol=1e-12, atol=1e-12)

    mc_auto = diagnose_gpmasscor(da_in, mass_target=101000.0, mode="proportional")
    mc_expl = diagnose_gpmasscor(
        da_in, grid=g, mass_target=101000.0, mode="proportional"
    )
    np.testing.assert_allclose(
        mc_auto["ps_corrected"].values,
        mc_expl["ps_corrected"].values,
        rtol=1e-12,
        atol=1e-12,
    )


def test_mass_correction_dask_regular_axes_and_mixed_inputs() -> None:
    g = parse_grid("F8")
    nlat, nlon = g.nlat, g.work_nlon
    rng = np.random.default_rng(228)

    # 1. 2D Dask regular grid with default axis=-1 and reversed axis=(1, 0)
    rhs_2d = rng.standard_normal((nlat, nlon))
    rhs_2d -= rhs_2d.mean()
    ref_2d = solve_spherical_poisson(rhs_2d, grid=g)

    d_2d = dask_da.from_array(rhs_2d, chunks=(nlat // 2, nlon // 2))
    out_2d = solve_spherical_poisson(d_2d, grid=g)
    for key in ("chi", "grad_chi_u", "grad_chi_v", "global_mean_rhs"):
        np.testing.assert_allclose(
            out_2d[key].compute(), ref_2d[key], rtol=1e-12, atol=1e-12
        )

    d_2d_rev = dask_da.from_array(rhs_2d.T.copy(), chunks=(nlon // 2, nlat // 2))
    out_2d_rev = solve_spherical_poisson(d_2d_rev, grid=g, axis=(1, 0))
    assert out_2d_rev["chi"].shape == (nlon, nlat)
    np.testing.assert_allclose(
        out_2d_rev["chi"].compute(), ref_2d["chi"].T, rtol=1e-12, atol=1e-12
    )

    # 2. 3D Dask & eager with axis=(0, 1) and axis=(0, 2) (including nt == nlon)
    for nt in (3, nlon):
        fx_3d = rng.standard_normal((nt, nlat, nlon))
        fy_3d = rng.standard_normal((nt, nlat, nlon))
        div_ref = spectral_flux_divergence(fx_3d, fy_3d, grid=g)

        # (lat, lon, time) with axis=(0, 1)
        fx_llt = np.moveaxis(fx_3d, 0, -1).copy()
        fy_llt = np.moveaxis(fy_3d, 0, -1).copy()
        div_eager_llt = spectral_flux_divergence(fx_llt, fy_llt, grid=g, axis=(0, 1))
        div_dask_llt = spectral_flux_divergence(
            dask_da.from_array(fx_llt, chunks=(nlat, nlon, 2)),
            dask_da.from_array(fy_llt, chunks=(nlat, nlon, 2)),
            grid=g,
            axis=(0, 1),
        )
        assert div_eager_llt.shape == (nlat, nlon, nt)
        assert div_dask_llt.shape == (nlat, nlon, nt)
        np.testing.assert_allclose(
            np.moveaxis(div_eager_llt, -1, 0), div_ref, rtol=1e-12, atol=1e-12
        )
        np.testing.assert_allclose(
            np.moveaxis(div_dask_llt.compute(), -1, 0), div_ref, rtol=1e-12, atol=1e-12
        )

        # (lat, time, lon) with axis=(0, 2)
        fx_ltl = np.moveaxis(fx_3d, 0, 1).copy()
        fy_ltl = np.moveaxis(fy_3d, 0, 1).copy()
        div_eager_ltl = spectral_flux_divergence(fx_ltl, fy_ltl, grid=g, axis=(0, 2))
        div_dask_ltl = spectral_flux_divergence(
            dask_da.from_array(fx_ltl, chunks=(nlat, 2, nlon)),
            dask_da.from_array(fy_ltl, chunks=(nlat, 2, nlon)),
            grid=g,
            axis=(0, 2),
        )
        assert div_eager_ltl.shape == (nlat, nt, nlon)
        assert div_dask_ltl.shape == (nlat, nt, nlon)
        np.testing.assert_allclose(
            np.moveaxis(div_eager_ltl, 1, 0), div_ref, rtol=1e-12, atol=1e-12
        )
        np.testing.assert_allclose(
            np.moveaxis(div_dask_ltl.compute(), 1, 0), div_ref, rtol=1e-12, atol=1e-12
        )

    # 3. Mismatched Dask leading chunks on fx vs fy (#266)
    fx_6 = rng.standard_normal((6, nlat, nlon))
    fy_6 = rng.standard_normal((6, nlat, nlon))
    div_6_ref = spectral_flux_divergence(fx_6, fy_6, grid=g)
    div_6_dask = spectral_flux_divergence(
        dask_da.from_array(fx_6, chunks=(2, nlat, nlon)),
        dask_da.from_array(fy_6, chunks=(3, nlat, nlon)),
        grid=g,
    )
    np.testing.assert_allclose(div_6_dask.compute(), div_6_ref, rtol=1e-12, atol=1e-12)

    # 4. 3D Dask lnsp + 2D spatial-only Dask orog AND eager 3D lnsp + 2D Dask orog
    lnsp_4 = np.log(101325.0 + 200.0 * rng.standard_normal((4, nlat, nlon)))
    orog_2 = 1500.0 * rng.random((nlat, nlon))
    targets_4 = np.array([101000.0, 101100.0, 101200.0, 101300.0])
    mc_ref = diagnose_gpmasscor(
        lnsp_4, grid=g, orog=orog_2, mass_target=targets_4, mode="weighted"
    )

    mc_dask_both = diagnose_gpmasscor(
        dask_da.from_array(lnsp_4, chunks=(2, nlat, nlon)),
        grid=g,
        orog=dask_da.from_array(orog_2, chunks=(nlat // 2, nlon // 2)),
        mass_target=targets_4,
        mode="weighted",
    )
    mc_mixed = diagnose_gpmasscor(
        lnsp_4,
        grid=g,
        orog=dask_da.from_array(orog_2, chunks=(nlat // 2, nlon)),
        mass_target=targets_4,
        mode="weighted",
    )
    assert mc_mixed["ps_corrected"].ndim == 3
    assert mc_mixed["ps_corrected"].shape == (4, nlat, nlon)
    assert mc_mixed["dm"].shape == (4,)
    for out_d in (mc_dask_both, mc_mixed):
        for k in (
            "lnsp_corrected",
            "ps_corrected",
            "delta_ps",
            "weights",
            "dm",
            "mass_current",
        ):
            np.testing.assert_allclose(
                out_d[k].compute(), mc_ref[k], rtol=1e-12, atol=1e-12, equal_nan=True
            )

    # 5. 4D Dask lnsp (time=3, ens=2, nlat, nlon) + 1D mass_target of length 6
    lnsp_4d = np.log(101325.0 + 150.0 * rng.standard_normal((3, 2, nlat, nlon)))
    targets_1d = np.linspace(100900.0, 101400.0, 6)
    mc_4d_ref = diagnose_gpmasscor(
        lnsp_4d, grid=g, mass_target=targets_1d, mode="proportional"
    )
    mc_4d_dask = diagnose_gpmasscor(
        dask_da.from_array(lnsp_4d, chunks=(2, 1, nlat, nlon)),
        grid=g,
        mass_target=targets_1d,
        mode="proportional",
    )
    for k in ("lnsp_corrected", "ps_corrected", "delta_ps", "dm", "mass_target"):
        np.testing.assert_allclose(
            mc_4d_dask[k].compute(),
            mc_4d_ref[k],
            rtol=1e-12,
            atol=1e-12,
            equal_nan=True,
        )


# ---------------------------------------------------------------------------
# Issue #240: regular_ll GRIB2 GDT 3.0 scanning flags & regional cutouts
# ---------------------------------------------------------------------------


def _analytic_latlon_field(lats_1d: np.ndarray, lons_1d: np.ndarray) -> np.ndarray:
    lat2, lon2 = np.meshgrid(np.deg2rad(lats_1d), np.deg2rad(lons_1d), indexing="ij")
    return np.sin(lat2) + 0.5 * np.cos(lat2) * np.cos(lon2)


def test_regular_ll_scanning_flags_and_regional_roundtrip() -> None:
    lats_ns = np.linspace(89.5, -89.5, 180)
    lats_sn = lats_ns[::-1].copy()
    lons_we = np.arange(0.0, 360.0, 1.0)
    lons_ew = lons_we[::-1].copy()

    da_ns = xr.DataArray(
        _analytic_latlon_field(lats_ns, lons_we),
        dims=("latitude", "longitude"),
        coords={"latitude": lats_ns, "longitude": lons_we},
        attrs=regular_latlon_grid(
            latitudes=lats_ns, longitudes=lons_we
        ).to_grib_attrs(),
    )
    da_sn = xr.DataArray(
        _analytic_latlon_field(lats_sn, lons_we),
        dims=("latitude", "longitude"),
        coords={"latitude": lats_sn, "longitude": lons_we},
        attrs=regular_latlon_grid(
            latitudes=lats_sn, longitudes=lons_we
        ).to_grib_attrs(),
    )
    da_ew = xr.DataArray(
        _analytic_latlon_field(lats_ns, lons_ew),
        dims=("latitude", "longitude"),
        coords={"latitude": lats_ns, "longitude": lons_ew},
        attrs=regular_latlon_grid(
            latitudes=lats_ns, longitudes=lons_ew
        ).to_grib_attrs(),
    )

    g_sn = infer_source_grid(da_sn)
    g_ew = infer_source_grid(da_ew)
    assert isinstance(g_sn, RegularLatLonGrid)
    assert isinstance(g_ew, RegularLatLonGrid)
    np.testing.assert_allclose(g_sn.lat_values(), lats_sn, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(g_ew.lon_values(), lons_ew, rtol=1e-12, atol=1e-12)

    tgt = regular_latlon_grid(resolution=2.0)
    c_ns = conservative_interpolate(da_ns, target_grid=tgt)
    c_sn = conservative_interpolate(da_sn, target_grid=tgt)
    c_ew = conservative_interpolate(da_ew, target_grid=tgt)
    np.testing.assert_allclose(
        c_sn.values, c_ns.values, rtol=1e-11, atol=1e-12, equal_nan=True
    )
    np.testing.assert_allclose(
        c_ew.values, c_ns.values, rtol=1e-11, atol=1e-12, equal_nan=True
    )

    r_ns = Regridder.from_dataarray(da_ns, target_grid=tgt)(da_ns)
    r_sn = Regridder.from_dataarray(da_sn, target_grid=tgt)(da_sn)
    r_ew = Regridder.from_dataarray(da_ew, target_grid=tgt)(da_ew)
    np.testing.assert_allclose(
        r_sn.values, r_ns.values, rtol=1e-11, atol=1e-12, equal_nan=True
    )
    np.testing.assert_allclose(
        r_ew.values, r_ns.values, rtol=1e-11, atol=1e-12, equal_nan=True
    )

    gx_ns, gy_ns = nabla_gradient(da_ns)
    gx_sn, gy_sn = nabla_gradient(da_sn)
    gx_ew, gy_ew = nabla_gradient(da_ew)
    np.testing.assert_allclose(
        gx_sn.values[::-1, :], gx_ns.values, rtol=1e-11, atol=1e-12, equal_nan=True
    )
    np.testing.assert_allclose(
        gy_sn.values[::-1, :], gy_ns.values, rtol=1e-11, atol=1e-12, equal_nan=True
    )
    np.testing.assert_allclose(
        gx_ew.values[:, ::-1], gx_ns.values, rtol=1e-11, atol=1e-12, equal_nan=True
    )
    np.testing.assert_allclose(
        gy_ew.values[:, ::-1], gy_ns.values, rtol=1e-11, atol=1e-12, equal_nan=True
    )

    # Contradictory attrs vs coords must fail loudly
    da_bad = da_sn.copy()
    da_bad.attrs = {**da_ns.attrs}  # jScansPositively=0 vs ascending latitude coord
    with pytest.raises(ValueError, match="contradicts"):
        infer_source_grid(da_bad)

    with pytest.raises(ValueError, match="conflicts"):
        infer_grid_from_attrs(
            {
                **da_sn.attrs,
                "GRIB_jScansPositively": 0,
            }
        )

    # Regional crop_area round-trip matches explicit regular_latlon_grid bit-for-bit
    cropped = crop_area(da_ns, area=(60.0, 0.0, 20.0, 40.0))
    inferred_crop = infer_source_grid(cropped)
    explicit_crop = regular_latlon_grid(
        latitudes=cropped.coords["latitude"].values,
        longitudes=cropped.coords["longitude"].values,
    )
    assert isinstance(inferred_crop, RegularLatLonGrid)
    assert (inferred_crop.nlat, inferred_crop.nlon) == (
        explicit_crop.nlat,
        explicit_crop.nlon,
    )
    np.testing.assert_array_equal(
        inferred_crop.lat_values(), explicit_crop.lat_values()
    )
    np.testing.assert_array_equal(
        inferred_crop.lon_values(), explicit_crop.lon_values()
    )

    reg_from_da = Regridder.from_dataarray(
        cropped, target_grid=tgt, method="conservative"
    )
    assert reg_from_da.source_grid == explicit_crop
    reg_auto = reg_from_da(cropped)
    reg_expl = Regridder(explicit_crop, tgt, method="conservative")(cropped)
    np.testing.assert_array_equal(reg_auto.values, reg_expl.values)

    cons_auto = conservative_interpolate(cropped, target_grid=tgt)
    cons_expl = conservative_interpolate(
        cropped, source_grid=explicit_crop, target_grid=tgt
    )
    np.testing.assert_array_equal(cons_auto.values, cons_expl.values)

    gx_auto, gy_auto = nabla_gradient(cropped)
    gx_expl, gy_expl = nabla_gradient(cropped, grid=explicit_crop)
    np.testing.assert_array_equal(gx_auto.values, gx_expl.values)
    np.testing.assert_array_equal(gy_auto.values, gy_expl.values)


# ---------------------------------------------------------------------------
# Issue #262: resolve_source_grid N* overrides, Dataset scans, KE spectrum
# ---------------------------------------------------------------------------


def test_metadata_n_override_dataset_scan_and_ke_spectrum() -> None:
    o64 = parse_grid("O64")
    da_o64 = xr.DataArray(
        np.zeros(o64.size, dtype=np.float64),
        dims=("values",),
        attrs=o64.to_grib_attrs(),
    )
    g_n32 = resolve_source_grid(da_o64, source_grid="N32")
    assert isinstance(g_n32, GaussianGrid)
    assert g_n32.name == "N32"
    assert g_n32.kind == "regular"

    pl_n64 = [20] * 128
    da_n64 = xr.DataArray(
        np.zeros(sum(pl_n64), dtype=np.float64),
        dims=("values",),
        attrs={"GRIB_gridType": "reduced_gg", "GRIB_N": 64, "GRIB_pl": pl_n64},
    )
    g_n32_from_n64 = resolve_source_grid(da_n64, source_grid="N32")
    assert isinstance(g_n32_from_n64, GaussianGrid)
    assert g_n32_from_n64.name == "N32"
    assert g_n32_from_n64.kind == "regular"

    ll = regular_latlon_grid(resolution=10.0)
    da_ll = xr.DataArray(
        np.zeros((ll.nlat, ll.nlon), dtype=np.float64),
        dims=("latitude", "longitude"),
        coords={"latitude": ll.lat_values(), "longitude": ll.lon_values()},
        attrs=ll.to_grib_attrs(),
    )
    assert resolve_source_grid(da_ll, source_grid="N32").name == "N32"

    # Matching classic_reduced N16 preserves GRIB_pl
    pl_n16 = [20] * 32
    da_n16 = xr.DataArray(
        np.zeros(sum(pl_n16), dtype=np.float64),
        dims=("values",),
        attrs={"GRIB_gridType": "reduced_gg", "GRIB_N": 16, "GRIB_pl": pl_n16},
    )
    g_n16 = resolve_source_grid(da_n16, source_grid="N16")
    assert isinstance(g_n16, GaussianGrid)
    assert g_n16.kind == "classic_reduced"
    assert g_n16.size == sum(pl_n16)

    # Dataset scan skipping leading auxiliary variables, rejecting conflicts/malformed attrs
    o16 = parse_grid("O16")
    ds_aux = xr.Dataset(
        {
            "hyam": xr.DataArray(np.array([0.0, 100.0]), dims=("lev",)),
            "t": xr.DataArray(
                np.zeros(o16.size), dims=("values",), attrs=o16.to_grib_attrs()
            ),
        }
    )
    assert infer_source_grid(ds_aux) == "O16"

    f8 = parse_grid("F8")
    ds_conflict = xr.Dataset(
        {
            "t": xr.DataArray(
                np.zeros(o16.size), dims=("values",), attrs=o16.to_grib_attrs()
            ),
            "u": xr.DataArray(
                np.zeros((f8.nlat, f8.work_nlon)),
                dims=("latitude", "longitude"),
                attrs=f8.to_grib_attrs(),
            ),
        }
    )
    with pytest.raises(ValueError, match="conflicting"):
        infer_source_grid(ds_conflict)

    ds_malformed = xr.Dataset(
        {
            "t": xr.DataArray(
                np.zeros(o16.size),
                dims=("values",),
                attrs={"GRIB_gridType": "reduced_gg"},
            ),
        }
    )
    with pytest.raises(ValueError, match="GRIB_pl"):
        infer_source_grid(ds_malformed)

    # resolve_target_grid(ds, "N16") recovers per-variable GRIB_pl & fullpos_source_GRIB_pl
    ds_n16 = xr.Dataset({"t": da_n16})
    tgt_n16 = resolve_target_grid(ds_n16, "N16")
    assert isinstance(tgt_n16, GaussianGrid)
    assert tgt_n16.kind == "classic_reduced"
    assert tgt_n16.size == sum(pl_n16)

    ds_preserved = xr.Dataset(
        {
            "t": xr.DataArray(
                np.zeros((f8.nlat, f8.work_nlon)),
                dims=("latitude", "longitude"),
                attrs={
                    "fullpos_source_grid_kind": "classic_reduced",
                    "fullpos_source_GRIB_N": 16,
                    "fullpos_source_GRIB_pl": np.asarray(pl_n16, dtype=np.int64),
                },
            )
        }
    )
    tgt_pres = resolve_target_grid(ds_preserved, "N16")
    assert isinstance(tgt_pres, GaussianGrid)
    assert tgt_pres.kind == "classic_reduced"
    assert tgt_pres.size == sum(pl_n16)

    # Accessor kinetic_energy_spectrum with explicit grid="N16" matches grid=None on classic reduced N16
    register_xarray_accessor()
    rng = np.random.default_rng(262)
    u_n16 = xr.DataArray(
        rng.standard_normal(sum(pl_n16)),
        dims=("values",),
        attrs={"GRIB_gridType": "reduced_gg", "GRIB_N": 16, "GRIB_pl": pl_n16},
    )
    v_n16 = xr.DataArray(
        rng.standard_normal(sum(pl_n16)),
        dims=("values",),
        attrs={"GRIB_gridType": "reduced_gg", "GRIB_N": 16, "GRIB_pl": pl_n16},
    )
    ke_none = u_n16.fp.kinetic_energy_spectrum(v_n16)
    ke_expl = u_n16.fp.kinetic_energy_spectrum(v_n16, grid="N16")
    for k in ("total", "rotational", "divergent"):
        np.testing.assert_array_equal(ke_expl[k].values, ke_none[k].values)
