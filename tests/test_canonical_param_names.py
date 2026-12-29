"""Tests for standardized canonical parameter names and deprecated keyword aliases."""

from __future__ import annotations

import warnings
from collections.abc import Callable
from typing import Any

import numpy as np
import pytest
import xarray as xr

import fullpos as fp
from fullpos._param_aliases import (
    require_arg,
    resolve_alias,
    resolve_pair_alias,
    resolve_required_alias,
)


def _assert_no_deprecation_warnings(fn: Callable[[], Any]) -> Any:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", DeprecationWarning)
        result = fn()
    deprecations = [w for w in caught if issubclass(w.category, DeprecationWarning)]
    assert not deprecations, f"Unexpected DeprecationWarning(s): {[str(w.message) for w in deprecations]}"
    return result


def _assert_deprecated_call(fn: Callable[[], Any], *, expected_canonical: str) -> Any:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", DeprecationWarning)
        result = fn()
    deprecations = [str(w.message) for w in caught if issubclass(w.category, DeprecationWarning)]
    assert deprecations, f"Expected DeprecationWarning mentioning {expected_canonical!r}, got none"
    assert any(expected_canonical in msg for msg in deprecations), (
        f"Expected DeprecationWarning mentioning {expected_canonical!r}, got {deprecations!r}"
    )
    return result


def test_param_alias_helpers_contract() -> None:
    assert _assert_no_deprecation_warnings(
        lambda: resolve_alias(
            42, None, canonical_name="surface_pressure", alias_name="sp", func_name="demo"
        )
    ) == 42
    assert (
        _assert_deprecated_call(
            lambda: resolve_alias(
                None, 99, canonical_name="surface_pressure", alias_name="sp", func_name="demo"
            ),
            expected_canonical="surface_pressure",
        )
        == 99
    )
    with pytest.raises(TypeError, match="surface_pressure.*sp"):
        resolve_alias(
            42, 99, canonical_name="surface_pressure", alias_name="sp", func_name="demo"
        )

    with pytest.raises(TypeError, match="missing required argument: 'latitudes'"):
        resolve_required_alias(
            None, None, canonical_name="latitudes", alias_name="lats", func_name="demo"
        )

    assert _assert_no_deprecation_warnings(
        lambda: resolve_pair_alias(
            ([0.0], [1.0]),
            None,
            None,
            canonical_name="hybrid_coefficients",
            first_alias_name="ak",
            second_alias_name="bk",
            func_name="demo",
        )
    ) == ([0.0], [1.0])
    assert _assert_deprecated_call(
        lambda: resolve_pair_alias(
            None,
            [0.0],
            [1.0],
            canonical_name="hybrid_coefficients",
            first_alias_name="ak",
            second_alias_name="bk",
            func_name="demo",
        ),
        expected_canonical="hybrid_coefficients",
    ) == ([0.0], [1.0])
    with pytest.raises(ValueError, match="ak.*bk"):
        resolve_pair_alias(
            None,
            [0.0],
            None,
            canonical_name="hybrid_coefficients",
            first_alias_name="ak",
            second_alias_name="bk",
            func_name="demo",
        )
    with pytest.raises(TypeError, match="hybrid_coefficients.*ak"):
        resolve_pair_alias(
            ([0.0], [1.0]),
            [0.0],
            [1.0],
            canonical_name="hybrid_coefficients",
            first_alias_name="ak",
            second_alias_name="bk",
            func_name="demo",
        )

    with pytest.raises(TypeError, match="missing required argument: 'values'"):
        require_arg(None, name="values", func_name="demo")


def test_grids_area_and_schmidt_canonical_params() -> None:
    lats = np.array([-30.0, 0.0, 30.0], dtype=np.float64)
    lons = np.array([10.0, 20.0, 30.0], dtype=np.float64)

    g_pos = _assert_no_deprecation_warnings(lambda: fp.unstructured_grid(lats, lons))
    g_can = _assert_no_deprecation_warnings(
        lambda: fp.unstructured_grid(latitudes=lats, longitudes=lons)
    )
    g_old = _assert_deprecated_call(
        lambda: fp.unstructured_grid(lats=lats, lons=lons),
        expected_canonical="latitudes",
    )
    assert g_pos == g_can == g_old
    with pytest.raises(TypeError, match="latitudes.*lats"):
        fp.unstructured_grid(latitudes=lats, lats=lats, longitudes=lons)

    arr = np.arange(12, dtype=np.float64).reshape(3, 4)
    lat2 = np.array([30.0, 0.0, -30.0])
    lon2 = np.array([0.0, 90.0, 180.0, 270.0])
    c_can = _assert_no_deprecation_warnings(
        lambda: fp.crop_area(arr, (35.0, 0.0, -5.0, 180.0), latitudes=lat2, longitudes=lon2)
    )
    c_old = _assert_deprecated_call(
        lambda: fp.crop_area(arr, (35.0, 0.0, -5.0, 180.0), lats=lat2, lons=lon2),
        expected_canonical="latitudes",
    )
    np.testing.assert_allclose(c_can, c_old)
    with pytest.raises(TypeError, match="latitudes.*lats"):
        fp.crop_area(arr, (35.0, 0.0, -5.0, 180.0), latitudes=lat2, lats=lat2, longitudes=lon2)

    s_can = _assert_no_deprecation_warnings(
        lambda: fp.shift_longitude(arr, convention="180", latitudes=lat2, longitudes=lon2)
    )
    s_old = _assert_deprecated_call(
        lambda: fp.shift_longitude(arr, convention="180", lats=lat2, lons=lon2),
        expected_canonical="latitudes",
    )
    np.testing.assert_allclose(s_can, s_old)

    mf_can = _assert_no_deprecation_warnings(
        lambda: fp.schmidt_map_factor(
            longitudes=lons, latitudes=lats, rstret=2.0, lon_p=0.0, lat_p=90.0
        )
    )
    mf_old = _assert_deprecated_call(
        lambda: fp.schmidt_map_factor(lon=lons, lat=lats, rstret=2.0, lon_p=0.0, lat_p=90.0),
        expected_canonical="longitudes",
    )
    np.testing.assert_allclose(mf_can, mf_old)
    with pytest.raises(TypeError, match="longitudes.*lon"):
        fp.schmidt_map_factor(
            longitudes=lons, lon=lons, latitudes=lats, rstret=2.0, lon_p=0.0, lat_p=90.0
        )

    sc_can = _assert_no_deprecation_warnings(
        lambda: fp.schmidt_coordinates(
            longitudes=lons, latitudes=lats, rstret=2.0, lon_p=10.0, lat_p=45.0
        )
    )
    sc_old = _assert_deprecated_call(
        lambda: fp.schmidt_coordinates(
            lon=lons, lat=lats, rstret=2.0, lon_p=10.0, lat_p=45.0
        ),
        expected_canonical="longitudes",
    )
    assert set(sc_can.keys()) == set(sc_old.keys())
    for key in sc_can:
        np.testing.assert_allclose(sc_can[key], sc_old[key])

    u = np.ones_like(lats)
    v = np.zeros_like(lats)
    rw_can = _assert_no_deprecation_warnings(
        lambda: fp.schmidt_rotate_winds(
            u, v, longitudes=lons, latitudes=lats, rstret=2.0, lon_p=10.0, lat_p=45.0
        )
    )
    rw_old = _assert_deprecated_call(
        lambda: fp.schmidt_rotate_winds(
            u, v, lon=lons, lat=lats, rstret=2.0, lon_p=10.0, lat_p=45.0
        ),
        expected_canonical="longitudes",
    )
    np.testing.assert_allclose(rw_can[0], rw_old[0])
    np.testing.assert_allclose(rw_can[1], rw_old[1])


def test_surface_masks_and_vector_canonical_params() -> None:
    vals = np.array([-1.0, 0.5, 2.0], dtype=np.float64)
    lsm = np.array([0.0, 1.0, 1.0], dtype=np.float64)

    clip_can = _assert_no_deprecation_warnings(
        lambda: fp.clip_physical_fields(vals, "snow", land_sea_mask=lsm)
    )
    clip_old = _assert_deprecated_call(
        lambda: fp.clip_physical_fields(vals, "snow", lsm=lsm),
        expected_canonical="land_sea_mask",
    )
    np.testing.assert_allclose(clip_can, clip_old)
    with pytest.raises(TypeError, match="land_sea_mask.*lsm"):
        fp.clip_physical_fields(vals, "snow", land_sea_mask=lsm, lsm=lsm)

    sp = np.array([101325.0, 100000.0, 99000.0], dtype=np.float64)
    ts = np.array([288.0, 285.0, 280.0], dtype=np.float64)
    orog_s = np.array([0.0, 100.0, 200.0], dtype=np.float64)
    orog_t = np.array([50.0, 150.0, 100.0], dtype=np.float64)
    oro_can = _assert_no_deprecation_warnings(
        lambda: fp.correct_surface_orography(
            orog_s, orog_t, surface_pressure=sp, ts=ts
        )
    )
    oro_old = _assert_deprecated_call(
        lambda: fp.correct_surface_orography(orog_s, orog_t, sp=sp, ts=ts),
        expected_canonical="surface_pressure",
    )
    np.testing.assert_allclose(oro_can["sp"], oro_old["sp"])
    with pytest.raises(TypeError, match="surface_pressure.*sp"):
        fp.correct_surface_orography(
            orog_s, orog_t, surface_pressure=sp, sp=sp, ts=ts
        )

    lats = np.array([-30.0, 0.0, 30.0], dtype=np.float64)
    lons = np.array([0.0, 90.0, 180.0], dtype=np.float64)
    u = np.array([5.0, -3.0, 2.0], dtype=np.float64)
    v = np.array([1.0, 4.0, -2.0], dtype=np.float64)
    c3_can = _assert_no_deprecation_warnings(
        lambda: fp.uv_to_cartesian_3d(u, v, latitudes=lats, longitudes=lons)
    )
    c3_old = _assert_deprecated_call(
        lambda: fp.uv_to_cartesian_3d(u, v, lats=lats, lons=lons),
        expected_canonical="latitudes",
    )
    for a, b in zip(c3_can, c3_old, strict=True):
        np.testing.assert_allclose(a, b)
    uv_can = _assert_no_deprecation_warnings(
        lambda: fp.cartesian_3d_to_uv(*c3_can, latitudes=lats, longitudes=lons)
    )
    uv_old = _assert_deprecated_call(
        lambda: fp.cartesian_3d_to_uv(*c3_can, lats=lats, lons=lons),
        expected_canonical="latitudes",
    )
    np.testing.assert_allclose(uv_can[0], uv_old[0])
    np.testing.assert_allclose(uv_can[1], uv_old[1])


def test_interpolation_operators_and_zarr_canonical_params() -> None:
    arr = np.arange(4 * 8, dtype=np.float64).reshape(4, 8)
    mask = np.ones_like(arr, dtype=bool)
    mask[0, 0] = False

    ci_can = _assert_no_deprecation_warnings(
        lambda: fp.conservative_interpolate(
            arr, source_grid="LL45.0", target_grid="LL90.0", source_mask=mask
        )
    )
    ci_old = _assert_deprecated_call(
        lambda: fp.conservative_interpolate(
            arr, source_grid="LL45.0", target_grid="LL90.0", src_mask=mask
        ),
        expected_canonical="source_mask",
    )
    np.testing.assert_allclose(ci_can, ci_old, equal_nan=True)
    with pytest.raises(TypeError, match="source_mask.*src_mask"):
        fp.conservative_interpolate(
            arr, source_grid="LL45.0", target_grid="LL90.0", source_mask=mask, src_mask=mask
        )

    gb_can = _assert_no_deprecation_warnings(
        lambda: fp.gridbox_statistics(
            arr, source_grid="LL45.0", target_grid="LL90.0", stat="mean", source_mask=mask
        )
    )
    gb_old = _assert_deprecated_call(
        lambda: fp.gridbox_statistics(
            arr, source_grid="LL45.0", target_grid="LL90.0", stat="mean", src_mask=mask
        ),
        expected_canonical="source_mask",
    )
    np.testing.assert_allclose(gb_can, gb_old, equal_nan=True)

    gx_can, gy_can = _assert_no_deprecation_warnings(
        lambda: fp.nabla_gradient(arr, grid="LL45.0", source_mask=mask)
    )
    gx_old, gy_old = _assert_deprecated_call(
        lambda: fp.nabla_gradient(arr, grid="LL45.0", src_mask=mask),
        expected_canonical="source_mask",
    )
    np.testing.assert_allclose(gx_can, gx_old, equal_nan=True)
    np.testing.assert_allclose(gy_can, gy_old, equal_nan=True)
    with pytest.raises(TypeError, match="source_mask.*src_mask"):
        fp.nabla_gradient(arr, grid="LL45.0", source_mask=mask, src_mask=mask)

    da_arr = xr.DataArray(arr, dims=("lat", "lon"), name="field")
    plan_can = _assert_no_deprecation_warnings(
        lambda: fp.plan_stream_regrid(
            da_arr, source_grid="LL45.0", target_grid="LL90.0", source_mask=mask
        )
    )
    plan_old = _assert_deprecated_call(
        lambda: fp.plan_stream_regrid(
            da_arr, source_grid="LL45.0", target_grid="LL90.0", src_mask=mask
        ),
        expected_canonical="source_mask",
    )
    assert plan_can.batch_sizes == plan_old.batch_sizes
    with pytest.raises(TypeError, match="source_mask.*src_mask"):
        fp.plan_stream_regrid(
            da_arr, source_grid="LL45.0", target_grid="LL90.0", source_mask=mask, src_mask=mask
        )


def test_vertical_hybrid_dynamics_ocean_and_accessor_canonical_params() -> None:
    ak = np.array([0.0, 20000.0, 10000.0, 0.0], dtype=np.float64)
    bk = np.array([0.0, 0.2, 0.6, 1.0], dtype=np.float64)
    sp = np.full((2, 3), 101325.0, dtype=np.float64)

    xyb_can = _assert_no_deprecation_warnings(
        lambda: fp.diagnose_gphpre_extended(sp, hybrid_coefficients=(ak, bk))
    )
    xyb_old = _assert_deprecated_call(
        lambda: fp.diagnose_gphpre_extended(sp, ak=ak, bk=bk),
        expected_canonical="hybrid_coefficients",
    )
    np.testing.assert_allclose(xyb_can["presf"], xyb_old["presf"])
    with pytest.raises(TypeError, match="hybrid_coefficients.*ak"):
        fp.diagnose_gphpre_extended(sp, hybrid_coefficients=(ak, bk), ak=ak, bk=bk)

    q = np.full((2, 3, 3), 0.005, dtype=np.float64)
    gppwc_can = _assert_no_deprecation_warnings(
        lambda: fp.diagnose_gppwc(
            specific_humidity=q, hybrid_coefficients=(ak, bk), surface_pressure=sp
        )
    )
    gppwc_old = _assert_deprecated_call(
        lambda: fp.diagnose_gppwc(q=q, ak=ak, bk=bk, ps=sp),
        expected_canonical="specific_humidity",
    )
    np.testing.assert_allclose(gppwc_can, gppwc_old)
    with pytest.raises(TypeError, match="specific_humidity.*q"):
        fp.diagnose_gppwc(specific_humidity=q, q=q, hybrid_coefficients=(ak, bk), surface_pressure=sp)

    # xarray DataArray & Dataset .fp accessors emit zero warnings on canonical calls
    da_sp = xr.DataArray(sp, dims=("y", "x"), name="sp")
    da_q = xr.DataArray(q, dims=("y", "x", "level"), name="q")
    ds = xr.Dataset(
        {"sp": da_sp, "q": da_q},
        coords={"hyai": ("half_level", ak), "hybi": ("half_level", bk)},
    )
    acc_da = _assert_no_deprecation_warnings(
        lambda: da_sp.fp.diagnose_gphpre_extended(hybrid_coefficients=(ak, bk))
    )
    acc_ds = _assert_no_deprecation_warnings(lambda: ds.fp.diagnose_gphpre_extended())
    acc_ds_can = _assert_no_deprecation_warnings(
        lambda: ds.fp.diagnose_gphpre_extended(surface_pressure="sp", hybrid_coefficients=(ak, bk))
    )
    acc_ds_old = _assert_deprecated_call(
        lambda: ds.fp.diagnose_gphpre_extended(sp="sp", ak=ak, bk=bk),
        expected_canonical="surface_pressure",
    )
    np.testing.assert_allclose(acc_da["presf"].values, acc_ds["presf"].values)
    np.testing.assert_allclose(acc_ds_can["presf"].values, acc_ds_old["presf"].values)
    with pytest.raises(TypeError, match="surface_pressure.*sp"):
        ds.fp.diagnose_gphpre_extended(surface_pressure="sp", sp="sp")

    # Ocean vertical_dim canonical parameter + dim alias (functional & accessor)
    depths = np.array([0.0, 10.0, 30.0, 60.0], dtype=np.float64)
    temp = xr.DataArray(
        np.array([[20.0, 18.0, 14.0, 10.0]], dtype=np.float64),
        dims=("x", "depth"),
        coords={"depth": depths},
    )
    oc_can = _assert_no_deprecation_warnings(
        lambda: fp.ocean_vertical_interpolate(
            temp, target="depth", levels=[5.0, 20.0], vertical_dim="depth"
        )
    )
    oc_old = _assert_deprecated_call(
        lambda: fp.ocean_vertical_interpolate(
            temp, target="depth", levels=[5.0, 20.0], dim="depth"
        ),
        expected_canonical="vertical_dim",
    )
    oc_acc = _assert_no_deprecation_warnings(
        lambda: temp.fp.ocean_vertical_interpolate(
            target="depth", levels=[5.0, 20.0], vertical_dim="depth"
        )
    )
    np.testing.assert_allclose(oc_can.values, oc_old.values)
    np.testing.assert_allclose(oc_can.values, oc_acc.values)
    with pytest.raises(TypeError, match="vertical_dim.*dim"):
        fp.ocean_vertical_interpolate(
            temp, target="depth", levels=[5.0, 20.0], vertical_dim="depth", dim="depth"
        )

    # DataArray.fp.clip_physical_fields canonical land_sea_mask
    da_vals = xr.DataArray(np.array([-1.0, 0.5, 2.0]), dims=("x",))
    da_lsm = xr.DataArray(np.array([0.0, 1.0, 1.0]), dims=("x",))
    acc_clip_can = _assert_no_deprecation_warnings(
        lambda: da_vals.fp.clip_physical_fields("snow", land_sea_mask=da_lsm)
    )
    acc_clip_old = _assert_deprecated_call(
        lambda: da_vals.fp.clip_physical_fields("snow", lsm=da_lsm),
        expected_canonical="land_sea_mask",
    )
    np.testing.assert_allclose(acc_clip_can.values, acc_clip_old.values)


def test_registered_physics_accessor_canonical_and_deprecated_aliases() -> None:
    xr = pytest.importorskip("xarray")
    fp.register_xarray_accessor()

    def _da(val: list[float]) -> Any:
        return xr.DataArray(np.asarray(val, dtype=np.float64), dims=("x",))

    u = _da([5.0, 3.0])
    v = _da([2.0, -1.0])
    temp = _da([290.0, 285.0])
    q = _da([0.008, 0.006])
    ps = _da([101000.0, 100500.0])
    cptgz_lev = _da([295000.0, 290000.0])
    cpts = _da([296000.0, 291000.0])
    qs = _da([0.010, 0.007])
    cfm = _da([20.0, 15.0])
    cfh = _da([18.0, 12.0])
    cfq = _da([18.0, 12.0])
    cair = _da([1.0, 1.0])
    csat = _da([1.0, 1.0])

    # DataArray.fp: canonical kwargs (zero warnings) vs deprecated aliases vs duplicate TypeError
    da_can = _assert_no_deprecation_warnings(
        lambda: u.fp.diagnose_surface_kinematic_fluxes(
            v,
            temperature=temp,
            specific_humidity=q,
            surface_pressure=ps,
            cptgz_lev=cptgz_lev,
            cpts=cpts,
            qs=qs,
            cfm=cfm,
            cfh=cfh,
            cfq=cfq,
            cair=cair,
            csat=csat,
        )
    )
    da_old = _assert_deprecated_call(
        lambda: u.fp.diagnose_surface_kinematic_fluxes(
            v,
            t=temp,
            q=q,
            ps=ps,
            cptgz_lev=cptgz_lev,
            cpts=cpts,
            qs=qs,
            cfm=cfm,
            cfh=cfh,
            cfq=cfq,
            cair=cair,
            csat=csat,
        ),
        expected_canonical="temperature",
    )
    xr.testing.assert_allclose(da_can, da_old)
    with pytest.raises(TypeError, match="surface_pressure.*ps"):
        u.fp.diagnose_surface_kinematic_fluxes(
            v,
            temperature=temp,
            specific_humidity=q,
            surface_pressure=ps,
            ps=ps,
            cptgz_lev=cptgz_lev,
            cpts=cpts,
            qs=qs,
            cfm=cfm,
            cfh=cfh,
            cfq=cfq,
            cair=cair,
            csat=csat,
        )

    # Dataset.fp: canonical kwarg override vs deprecated alias override vs duplicate TypeError
    ds = xr.Dataset(
        {
            "u": u,
            "v": v,
            "my_temp": temp,
            "my_q": q,
            "my_ps": ps,
            "cptgz_lev": cptgz_lev,
            "cpts": cpts,
            "qs": qs,
            "cfm": cfm,
            "cfh": cfh,
            "cfq": cfq,
            "cair": cair,
            "csat": csat,
        }
    )
    ds_can = _assert_no_deprecation_warnings(
        lambda: ds.fp.diagnose_surface_kinematic_fluxes(
            temperature="my_temp",
            specific_humidity="my_q",
            surface_pressure="my_ps",
        )
    )
    ds_old = _assert_deprecated_call(
        lambda: ds.fp.diagnose_surface_kinematic_fluxes(
            t="my_temp",
            q="my_q",
            ps="my_ps",
        ),
        expected_canonical="temperature",
    )
    xr.testing.assert_allclose(ds_can, da_can)
    xr.testing.assert_allclose(ds_can, ds_old)
    with pytest.raises(TypeError, match="surface_pressure.*ps"):
        ds.fp.diagnose_surface_kinematic_fluxes(
            temperature="my_temp",
            specific_humidity="my_q",
            surface_pressure="my_ps",
            ps="my_ps",
        )


def test_weather_cloud_base_hybrid_coefficients_precedence_over_level_coord() -> None:
    xr = pytest.importorskip("xarray")
    from fullpos import diagnose_cloud_base

    ak = np.array([0.0, 20_000.0, 50_000.0, 0.0, 0.0], dtype=np.float64)
    bk = np.array([0.0, 0.0, 0.0, 0.7, 1.0], dtype=np.float64)
    nlev = len(ak) - 1
    cc_np = np.zeros((2, nlev, 2, 2), dtype=np.float64)
    cc_np[:, 2:, :, :] = 0.8
    t_np = np.broadcast_to(np.linspace(230.0, 290.0, nlev)[None, :, None, None], cc_np.shape).copy()
    q_np = np.full(cc_np.shape, 0.006, dtype=np.float64)
    sp_np = np.full((2, 2, 2), 100_000.0, dtype=np.float64)

    cc_da = xr.DataArray(
        cc_np,
        dims=("time", "level", "y", "x"),
        coords={"time": [0, 1], "level": np.arange(1, nlev + 1), "y": [0, 1], "x": [0, 1]},
    )

    ref = _assert_no_deprecation_warnings(
        lambda: diagnose_cloud_base(
            cc_np,
            temperature=t_np,
            specific_humidity=q_np,
            hybrid_coefficients=(ak, bk),
            surface_pressure=sp_np,
            axis=1,
            auto_stream=False,
        )
    )
    can = _assert_no_deprecation_warnings(
        lambda: diagnose_cloud_base(
            cc_da,
            temperature=t_np,
            specific_humidity=q_np,
            hybrid_coefficients=(ak, bk),
            surface_pressure=sp_np,
            auto_stream=False,
        )
    )
    old = _assert_deprecated_call(
        lambda: diagnose_cloud_base(
            cc_da,
            temperature=t_np,
            specific_humidity=q_np,
            ak=ak,
            bk=bk,
            surface_pressure=sp_np,
            auto_stream=False,
        ),
        expected_canonical="hybrid_coefficients",
    )
    np.testing.assert_allclose(can["cloud_base"].values, ref["cloud_base"], rtol=1e-11, atol=1e-12)
    np.testing.assert_allclose(old["cloud_base"].values, ref["cloud_base"], rtol=1e-11, atol=1e-12)


