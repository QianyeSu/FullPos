"""Cross-module parity tests for ``budget``, ``num_threads``, and ``keep_attrs``."""

from __future__ import annotations

import inspect
from contextlib import contextmanager

import numpy as np
import pytest
import xarray as xr

import fullpos
from fullpos import ResourceBudget
from fullpos._physics import convection as convection_mod
from fullpos.area import crop_area, shift_longitude
from fullpos.filters.frame import frame_expand, frame_filter
from fullpos.grids import lambert_conformal_grid
from fullpos.interpolation.horizontal import (
    rotate_tensor_field,
    rotate_vector_field,
    rotate_winds_to_grid,
)
from fullpos.metadata import finalize_attrs
from fullpos.ocean import ocean_potential_density, ocean_sigma_to_depth
from fullpos.ocean_cgrid import ArakawaCGrid, cgrid_divergence
from fullpos.surface import (
    clip_physical_fields,
    correct_surface_orography,
    diagnose_sim_ref_max,
    diagnose_simulated_reflectivity,
    diagnose_surface_achmt,
    modify_precipitation_field,
)
from fullpos.xarray_accessor import FullposDataArrayAccessor, FullposDatasetAccessor

fullpos.register_xarray_accessor()


def _assert_accepts_kwonly(fn, param_name: str, *, allow_var_kw: bool = False) -> None:
    sig = inspect.signature(fn)
    if param_name in sig.parameters:
        param = sig.parameters[param_name]
        assert param.kind is inspect.Parameter.KEYWORD_ONLY, (
            f"{fn.__qualname__} parameter {param_name!r} must be keyword-only"
        )
        assert param.default is None or param.default is True
        return
    if allow_var_kw and any(
        p.kind is inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
    ):
        return
    raise AssertionError(
        f"{fn.__qualname__} is missing keyword parameter {param_name!r}"
    )


def test_finalize_attrs_contract() -> None:
    base = {"units": "K", "source": "model", "standard_name": "air_temperature"}
    stripped = finalize_attrs(
        base,
        keep_attrs=False,
        drop_attrs=("units",),
        updates={"long_name": "derived"},
        history_entry="fullpos test_op",
    )
    assert stripped == {}
    assert base == {"units": "K", "source": "model", "standard_name": "air_temperature"}

    kept = finalize_attrs(
        base,
        keep_attrs=True,
        drop_attrs=("standard_name",),
        updates={"long_name": "derived"},
        history_entry="fullpos test_op",
    )
    assert kept["units"] == "K"
    assert kept["source"] == "model"
    assert "standard_name" not in kept
    assert kept["long_name"] == "derived"
    assert "fullpos test_op" in kept["history"]


def test_convection_accessor_budget_signature_and_forwarding_parity() -> None:
    conv_methods = [
        name
        for name in convection_mod.__all__
        if callable(getattr(convection_mod, name))
        and inspect.isfunction(getattr(convection_mod, name))
        and "budget" in inspect.signature(getattr(convection_mod, name)).parameters
    ]
    assert len(conv_methods) == 13

    for name in conv_methods:
        da_method = getattr(FullposDataArrayAccessor, name, None)
        ds_method = getattr(FullposDatasetAccessor, name, None)
        assert da_method is not None, f"DataArray .fp missing {name}"
        assert ds_method is not None, f"Dataset .fp missing {name}"
        _assert_accepts_kwonly(da_method, "budget", allow_var_kw=True)
        _assert_accepts_kwonly(ds_method, "budget", allow_var_kw=False)

    pgaw = xr.DataArray(
        np.array([0.001, 0.002, 0.003, 0.004], dtype=np.float64),
        dims=("point",),
        name="pgaw",
        attrs={"units": "1"},
    )
    ds = xr.Dataset({"pgaw": pgaw})
    budget = ResourceBudget(max_mem="128 MiB", threads_per_worker=1)

    expected = convection_mod.cell_area_km2(pgaw, budget=budget)
    got_da = pgaw.fp.cell_area_km2(budget=budget)
    got_ds = ds.fp.cell_area_km2(budget=budget)
    np.testing.assert_allclose(got_da.values, expected.values, rtol=0.0, atol=0.0)
    np.testing.assert_allclose(got_ds.values, expected.values, rtol=0.0, atol=0.0)


def test_area_accessor_budget_signature_and_forwarding_parity() -> None:
    for method_name in ("crop_area", "shift_longitude"):
        _assert_accepts_kwonly(getattr(FullposDataArrayAccessor, method_name), "budget")
        _assert_accepts_kwonly(getattr(FullposDatasetAccessor, method_name), "budget")

    lats = np.linspace(60.0, -60.0, 7)
    lons = np.linspace(0.0, 330.0, 12)
    data = np.arange(lats.size * lons.size, dtype=np.float64).reshape(
        lats.size, lons.size
    )
    da = xr.DataArray(
        data,
        dims=("latitude", "longitude"),
        coords={"latitude": lats, "longitude": lons},
        name="t2m",
        attrs={"units": "K"},
    )
    ds = xr.Dataset({"t2m": da})
    budget = ResourceBudget(max_mem="128 MiB", threads_per_worker=1)

    area_box = (40.0, 30.0, -20.0, 150.0)
    exp_crop_da = crop_area(da, area_box, budget=budget)
    got_crop_da = da.fp.crop_area(area_box, budget=budget)
    np.testing.assert_allclose(
        got_crop_da.values, exp_crop_da.values, rtol=0.0, atol=0.0
    )

    exp_crop_ds = crop_area(ds, area_box, budget=budget)
    got_crop_ds = ds.fp.crop_area(area_box, budget=budget)
    np.testing.assert_allclose(
        got_crop_ds["t2m"].values, exp_crop_ds["t2m"].values, rtol=0.0, atol=0.0
    )

    exp_shift_da = shift_longitude(da, convention="-180..180", budget=budget)
    got_shift_da = da.fp.shift_longitude("-180..180", budget=budget)
    np.testing.assert_allclose(
        got_shift_da.values, exp_shift_da.values, rtol=0.0, atol=0.0
    )

    exp_shift_ds = shift_longitude(ds, convention="-180..180", budget=budget)
    got_shift_ds = ds.fp.shift_longitude("-180..180", budget=budget)
    np.testing.assert_allclose(
        got_shift_ds["t2m"].values, exp_shift_ds["t2m"].values, rtol=0.0, atol=0.0
    )


def test_surface_wrappers_num_threads_signature_and_scoped_threads(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    surface_fns = (
        correct_surface_orography,
        clip_physical_fields,
        diagnose_surface_achmt,
        modify_precipitation_field,
        diagnose_sim_ref_max,
        diagnose_simulated_reflectivity,
    )
    for fn in surface_fns:
        _assert_accepts_kwonly(fn, "num_threads")

    from fullpos import surface as surface_mod

    recorded: list[int | None] = []
    real_scoped = surface_mod.scoped_threads

    @contextmanager
    def _tracking_scoped_threads(n: int | None):
        recorded.append(n)
        with real_scoped(n):
            yield

    monkeypatch.setattr(surface_mod, "scoped_threads", _tracking_scoped_threads)

    shape = (4, 6)
    t_low = np.full(shape, 288.0, dtype=np.float64)
    q_low = np.full(shape, 0.008, dtype=np.float64)
    u_low = np.full(shape, 4.0, dtype=np.float64)
    v_low = np.full(shape, -2.0, dtype=np.float64)
    ts = np.full(shape, 290.0, dtype=np.float64)
    qs = np.full(shape, 0.010, dtype=np.float64)
    z0m = np.full(shape, 0.05, dtype=np.float64)
    z0h = np.full(shape, 0.01, dtype=np.float64)

    achmt_ref = diagnose_surface_achmt(t_low, q_low, u_low, v_low, ts, qs, z0m, z0h)
    recorded.clear()
    achmt_1t = diagnose_surface_achmt(
        t_low, q_low, u_low, v_low, ts, qs, z0m, z0h, num_threads=1
    )
    assert 1 in recorded
    for k in achmt_ref:
        np.testing.assert_allclose(achmt_1t[k], achmt_ref[k], rtol=1e-12, atol=1e-12)

    precip = np.array(
        [[0.0, 1.5, 0.0, 0.2], [0.0, 0.0, 2.0, 0.0], [0.5, 0.0, 0.0, 0.0]],
        dtype=np.float64,
    )
    precip_ref = modify_precipitation_field(precip)
    recorded.clear()
    precip_1t = modify_precipitation_field(precip, num_threads=1)
    assert 1 in recorded
    np.testing.assert_allclose(precip_1t, precip_ref, rtol=0.0, atol=0.0)


def test_keep_attrs_false_surface_wrappers() -> None:
    refl = xr.DataArray(
        np.array([[[10.0, 25.0], [5.0, 30.0]], [[20.0, 15.0], [40.0, 12.0]]]),
        dims=("level", "y", "x"),
        attrs={"units": "dBZ", "source": "radar"},
    )
    geop = xr.DataArray(
        np.array(
            [[[1000.0, 1000.0], [1000.0, 1000.0]], [[3000.0, 3000.0], [3000.0, 3000.0]]]
        )
        * 9.80665,
        dims=("level", "y", "x"),
    )
    srm_keep = diagnose_sim_ref_max(refl, geopotential=geop, keep_attrs=True)
    srm_strip = diagnose_sim_ref_max(refl, geopotential=geop, keep_attrs=False)
    assert "history" in srm_keep.attrs
    assert srm_strip.attrs == {}
    np.testing.assert_allclose(srm_strip.values, srm_keep.values, rtol=0.0, atol=0.0)

    temp = xr.DataArray(
        np.full((2, 2), 280.0, dtype=np.float64),
        dims=("y", "x"),
        attrs={"units": "K", "source": "model"},
    )
    pres = xr.DataArray(np.full((2, 2), 85000.0, dtype=np.float64), dims=("y", "x"))
    rain = xr.DataArray(np.full((2, 2), 1.0e-4, dtype=np.float64), dims=("y", "x"))

    dbz_keep = diagnose_simulated_reflectivity(
        temp, pres, rain=rain, units="dbz", keep_attrs=True
    )
    dbz_strip = diagnose_simulated_reflectivity(
        temp, pres, rain=rain, units="dbz", keep_attrs=False
    )
    assert "units" in dbz_keep.attrs and "history" in dbz_keep.attrs
    assert dbz_strip.attrs == {}
    np.testing.assert_allclose(dbz_strip.values, dbz_keep.values, rtol=0.0, atol=0.0)

    both_keep = diagnose_simulated_reflectivity(
        temp, pres, rain=rain, units="both", keep_attrs=True
    )
    both_strip = diagnose_simulated_reflectivity(
        temp, pres, rain=rain, units="both", keep_attrs=False
    )
    assert "history" in both_keep.attrs
    assert both_strip.attrs == {}
    for var_name in ("simr", "sredb"):
        assert both_strip[var_name].attrs == {}
        np.testing.assert_allclose(
            both_strip[var_name].values,
            both_keep[var_name].values,
            rtol=0.0,
            atol=0.0,
        )


def test_keep_attrs_false_ocean_and_cgrid_wrappers() -> None:
    temp = xr.DataArray(
        np.array([[15.0, 12.0], [10.0, 8.0]], dtype=np.float64),
        dims=("depth", "x"),
        attrs={
            "standard_name": "sea_water_temperature",
            "units": "degC",
            "src": "nemo",
        },
    )
    sal = xr.DataArray(
        np.array([[35.0, 35.1], [34.9, 35.2]], dtype=np.float64),
        dims=("depth", "x"),
    )
    rho_keep = ocean_potential_density(temp, sal, anomaly=True, keep_attrs=True)
    rho_strip = ocean_potential_density(temp, sal, anomaly=True, keep_attrs=False)
    assert "history" in rho_keep.attrs and "units" in rho_keep.attrs
    assert rho_strip.attrs == {}
    np.testing.assert_allclose(rho_strip.values, rho_keep.values, rtol=0.0, atol=0.0)

    s_levels = np.array([-1.0, -0.5, 0.0], dtype=np.float64)
    bathy = xr.DataArray(
        np.array([[100.0, 200.0], [150.0, 250.0]], dtype=np.float64),
        dims=("y", "x"),
        attrs={"units": "m", "src": "roms"},
    )
    depth_keep = ocean_sigma_to_depth(s_levels, bathy, keep_attrs=True)
    depth_strip = ocean_sigma_to_depth(s_levels, bathy, keep_attrs=False)
    assert "history" in depth_keep.attrs and depth_keep.attrs["units"] == "m"
    assert depth_strip.attrs == {}
    np.testing.assert_allclose(
        depth_strip.values, depth_keep.values, rtol=0.0, atol=0.0
    )

    ny, nx = 4, 5
    lat2d = np.broadcast_to(np.linspace(-2.0, 2.0, ny)[:, None], (ny, nx)).copy()
    lon2d = np.broadcast_to(np.linspace(0.0, 4.0, nx)[None, :], (ny, nx)).copy()
    cg = ArakawaCGrid(lat2d, lon2d)
    u_da = xr.DataArray(
        np.ones((ny, nx), dtype=np.float64) * 0.5,
        dims=("y", "x"),
        attrs={"units": "m s-1", "source": "ocean"},
    )
    v_da = xr.DataArray(
        np.ones((ny, nx), dtype=np.float64) * -0.25,
        dims=("y", "x"),
        attrs={"units": "m s-1"},
    )
    div_keep = cgrid_divergence(u_da, v_da, cg, keep_attrs=True)
    div_strip = cgrid_divergence(u_da, v_da, cg, keep_attrs=False)
    assert "history" in div_keep.attrs and div_keep.attrs["units"] == "s-1"
    assert div_strip.attrs == {}
    np.testing.assert_allclose(div_strip.values, div_keep.values, rtol=0.0, atol=0.0)


def test_keep_attrs_false_frame_and_rotation_wrappers() -> None:
    lats = np.linspace(50.0, 40.0, 6)
    lons = np.linspace(0.0, 10.0, 6)
    da = xr.DataArray(
        np.arange(36, dtype=np.float64).reshape(6, 6),
        dims=("latitude", "longitude"),
        coords={"latitude": lats, "longitude": lons},
        name="t2m",
        attrs={"units": "K", "source": "lam"},
    )
    ds = xr.Dataset({"t2m": da}, attrs={"title": "lam_case"})

    for mode in ("mask", "compact"):
        ff_keep = frame_filter(da, 2, mode=mode, keep_attrs=True)
        ff_strip = frame_filter(da, 2, mode=mode, keep_attrs=False)
        assert "history" in ff_keep.attrs
        assert ff_strip.attrs == {}
        np.testing.assert_allclose(
            ff_strip.values, ff_keep.values, rtol=0.0, atol=0.0, equal_nan=True
        )

        ff_ds_keep = frame_filter(ds, 2, mode=mode, keep_attrs=True)
        ff_ds_strip = frame_filter(ds, 2, mode=mode, keep_attrs=False)
        assert "history" in ff_ds_keep.attrs
        assert ff_ds_strip.attrs == {}
        assert ff_ds_strip["t2m"].attrs == {}
        np.testing.assert_allclose(
            ff_ds_strip["t2m"].values,
            ff_ds_keep["t2m"].values,
            rtol=0.0,
            atol=0.0,
            equal_nan=True,
        )

    compact_da = frame_filter(da, 2, mode="compact", keep_attrs=True)
    exp_keep = frame_expand(compact_da, keep_attrs=True)
    exp_strip = frame_expand(compact_da, keep_attrs=False)
    assert "history" in exp_keep.attrs
    assert exp_strip.attrs == {}
    np.testing.assert_allclose(
        exp_strip.values, exp_keep.values, rtol=0.0, atol=0.0, equal_nan=True
    )

    for rot_fn in (rotate_vector_field, rotate_tensor_field, rotate_winds_to_grid):
        _assert_accepts_kwonly(rot_fn, "keep_attrs")

    proj = lambert_conformal_grid(
        nx=4,
        ny=3,
        dx=10000.0,
        dy=10000.0,
        lat1=45.0,
        lat2=50.0,
        lon0=10.0,
    )
    cos_a, sin_a = proj.rotation_angles()
    u = xr.DataArray(
        np.full((3, 4), 5.0, dtype=np.float64),
        dims=("y", "x"),
        attrs={"units": "m s-1", "standard_name": "eastward_wind"},
    )
    v = xr.DataArray(
        np.full((3, 4), -3.0, dtype=np.float64),
        dims=("y", "x"),
        attrs={"units": "m s-1", "standard_name": "northward_wind"},
    )
    t11 = xr.DataArray(
        np.full((3, 4), 1.0, dtype=np.float64), dims=("y", "x"), attrs={"units": "s-2"}
    )
    t12 = xr.DataArray(
        np.full((3, 4), 0.2, dtype=np.float64), dims=("y", "x"), attrs={"units": "s-2"}
    )
    t22 = xr.DataArray(
        np.full((3, 4), -0.5, dtype=np.float64), dims=("y", "x"), attrs={"units": "s-2"}
    )

    ru_k, rv_k = rotate_vector_field(u, v, cos_a, sin_a, keep_attrs=True)
    ru_s, rv_s = rotate_vector_field(u, v, cos_a, sin_a, keep_attrs=False)
    assert ru_k.attrs == u.attrs and rv_k.attrs == v.attrs
    assert ru_s.attrs == {} and rv_s.attrs == {}
    np.testing.assert_allclose(ru_s.values, ru_k.values, rtol=0.0, atol=0.0)
    np.testing.assert_allclose(rv_s.values, rv_k.values, rtol=0.0, atol=0.0)

    rt11_k, rt12_k, rt22_k = rotate_tensor_field(
        t11, t12, t22, cos_a, sin_a, keep_attrs=True
    )
    rt11_s, rt12_s, rt22_s = rotate_tensor_field(
        t11, t12, t22, cos_a, sin_a, keep_attrs=False
    )
    assert rt11_k.attrs == t11.attrs
    assert rt11_s.attrs == {} and rt12_s.attrs == {} and rt22_s.attrs == {}
    np.testing.assert_allclose(rt11_s.values, rt11_k.values, rtol=0.0, atol=0.0)
    np.testing.assert_allclose(rt12_s.values, rt12_k.values, rtol=0.0, atol=0.0)
    np.testing.assert_allclose(rt22_s.values, rt22_k.values, rtol=0.0, atol=0.0)

    wu_k, wv_k = rotate_winds_to_grid(u, v, proj, keep_attrs=True)
    wu_s, wv_s = rotate_winds_to_grid(u, v, proj, keep_attrs=False)
    assert wu_k.attrs == u.attrs and wv_k.attrs == v.attrs
    assert wu_s.attrs == {} and wv_s.attrs == {}
    np.testing.assert_allclose(wu_s.values, wu_k.values, rtol=0.0, atol=0.0)
    np.testing.assert_allclose(wv_s.values, wv_k.values, rtol=0.0, atol=0.0)
