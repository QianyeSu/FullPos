"""Tests for centralized xarray output wrappers in ``fullpos.metadata``."""

from __future__ import annotations

import numpy as np
import pytest
import xarray as xr

from fullpos._physics._dispatch import preserve_coords
from fullpos._vertical.streaming import (
    StreamingBudgetAccumulator,
    StreamingColumnIntegralAccumulator,
    finalize_budget,
)
from fullpos.grids import parse_grid
from fullpos.interpolation.vector import cartesian_3d_to_uv, uv_to_cartesian_3d
from fullpos.masks import land_sea_mask_to_grid
from fullpos.metadata import (
    infer_source_grid,
    wrap_xarray_dataarray,
    wrap_xarray_dataset,
)
from fullpos.surface import diagnose_surface_achmt


def _regular_ll_template(
    grid_spec: str = "LL30.0",
    *,
    extra_attrs: dict[str, object] | None = None,
    name: str = "field",
    fill_value: float = 1.0,
) -> tuple[xr.DataArray, object]:
    grid = parse_grid(grid_spec)
    lats = grid.lat_values()
    lons = grid.lon_values()
    attrs: dict[str, object] = {
        **grid.to_grib_attrs(),
        "grid_mapping": "crs",
        "crs_wkt": 'GEOGCRS["WGS 84"]',
        "history": "prior-step",
    }
    if extra_attrs:
        attrs.update(extra_attrs)
    data = np.full((lats.size, lons.size), fill_value, dtype=np.float64)
    da = xr.DataArray(
        data,
        dims=("latitude", "longitude"),
        coords={"latitude": lats, "longitude": lons},
        attrs=attrs,
        name=name,
    )
    return da, grid


def test_wrap_xarray_helpers_and_preserve_coords_delegation() -> None:
    tmpl, src_grid = _regular_ll_template(
        "LL30.0",
        extra_attrs={
            "GRIB_paramId": 130,
            "GRIB_shortName": "t",
            "units": "K",
            "custom": "kept",
        },
        name="t",
    )
    tgt_grid = parse_grid("O4")

    # Direct wrap_xarray_dataarray with template + drop_attrs + history
    da_wrapped = wrap_xarray_dataarray(
        np.full(tmpl.shape, 2.0),
        template=tmpl,
        attrs={"units": "K", "long_name": "derived"},
        name="derived",
        history_entry="fullpos test_op",
        drop_attrs={"GRIB_paramId", "GRIB_shortName"},
    )
    assert da_wrapped.name == "derived"
    assert infer_source_grid(da_wrapped) == src_grid
    assert da_wrapped.attrs["custom"] == "kept"
    assert da_wrapped.attrs["grid_mapping"] == "crs"
    assert "GRIB_paramId" not in da_wrapped.attrs
    assert "GRIB_shortName" not in da_wrapped.attrs
    assert "fullpos test_op" in da_wrapped.attrs["history"]
    assert "prior-step" in da_wrapped.attrs["history"]

    # Direct wrap_xarray_dataarray with target_grid replaces stale source grid keys
    da_regrid = wrap_xarray_dataarray(
        np.ones(tgt_grid.size),
        dims=("values",),
        coords={"values": np.arange(tgt_grid.size)},
        base_attrs=tmpl.attrs,
        target_grid=tgt_grid,
        history_entry="fullpos regrid_op",
    )
    assert parse_grid(infer_source_grid(da_regrid)) == tgt_grid
    assert "GRIB_Ni" not in da_regrid.attrs
    assert "grid_mapping" not in da_regrid.attrs
    assert "fullpos regrid_op" in da_regrid.attrs["history"]

    # keep_attrs=False yields empty attrs for both DataArray and Dataset
    da_empty = wrap_xarray_dataarray(
        np.ones(tmpl.shape),
        template=tmpl,
        keep_attrs=False,
        attrs={"units": "K"},
        history_entry="fullpos test_op",
    )
    assert da_empty.attrs == {}

    ds_kept = wrap_xarray_dataset(
        {"a": da_wrapped},
        base_attrs=tmpl.attrs,
        keep_attrs=True,
        history_entry="fullpos ds_op",
    )
    assert infer_source_grid(ds_kept) == src_grid
    assert "fullpos ds_op" in ds_kept.attrs["history"]

    ds_empty = wrap_xarray_dataset(
        {"a": da_empty},
        base_attrs=tmpl.attrs,
        keep_attrs=False,
        history_entry="fullpos ds_op",
    )
    assert ds_empty.attrs == {}

    # preserve_coords delegation preserves grid attrs, drop_dims, history, and keep_attrs=False
    da3 = xr.DataArray(
        np.ones((3, *tmpl.shape), dtype=np.float64),
        dims=("level", "latitude", "longitude"),
        coords={
            "level": np.arange(3),
            "latitude": tmpl.coords["latitude"],
            "longitude": tmpl.coords["longitude"],
        },
        attrs=dict(tmpl.attrs),
        name="t3",
    )
    pc_kept = preserve_coords(
        da3,
        np.ones(tmpl.shape),
        drop_dims=("level",),
        keep_attrs=True,
        attrs={"units": "Pa"},
        name="ps",
        history_entry="fullpos physics_test",
    )
    assert pc_kept.dims == ("latitude", "longitude")
    assert "level" not in pc_kept.coords
    assert infer_source_grid(pc_kept) == src_grid
    assert pc_kept.attrs["units"] == "Pa"
    assert "fullpos physics_test" in pc_kept.attrs["history"]
    assert "prior-step" in pc_kept.attrs["history"]

    pc_dropped = preserve_coords(
        da3,
        np.ones(tmpl.shape),
        drop_dims=("level",),
        keep_attrs=False,
        attrs={"units": "Pa"},
        history_entry="fullpos physics_test",
    )
    assert pc_dropped.attrs == {}


def test_vector_cartesian_transforms_preserve_and_drop_attrs() -> None:
    u, grid = _regular_ll_template(
        "LL30.0",
        extra_attrs={
            "units": "m s-1",
            "standard_name": "eastward_wind",
            "long_name": "U component of wind",
            "GRIB_shortName": "u",
            "GRIB_paramId": 131,
            "GRIB_name": "U component of wind",
        },
        name="u",
    )
    v = u.copy(deep=True)
    v.name = "v"
    v.attrs["GRIB_shortName"] = "v"
    v.attrs["GRIB_paramId"] = 132
    v.attrs["standard_name"] = "northward_wind"

    vx, vy, vz = uv_to_cartesian_3d(u, v)
    for comp, comp_name in zip((vx, vy, vz), ("vx", "vy", "vz"), strict=True):
        assert comp.name == comp_name
        assert infer_source_grid(comp) == grid
        assert comp.attrs["units"] == "m s-1"
        assert comp.attrs["grid_mapping"] == "crs"
        assert "long_name" in comp.attrs
        assert "GRIB_paramId" not in comp.attrs
        assert "GRIB_shortName" not in comp.attrs
        assert "standard_name" not in comp.attrs
        assert "uv_to_cartesian_3d" in comp.attrs["history"]
        assert f"component={comp_name}" in comp.attrs["history"]
        assert "prior-step" in comp.attrs["history"]

    u_rt, v_rt = cartesian_3d_to_uv(vx, vy, vz)
    for comp, comp_name in zip((u_rt, v_rt), ("u", "v"), strict=True):
        assert comp.name == comp_name
        assert infer_source_grid(comp) == grid
        assert comp.attrs["units"] == "m s-1"
        assert comp.attrs["grid_mapping"] == "crs"
        assert "GRIB_paramId" not in comp.attrs
        assert "cartesian_3d_to_uv" in comp.attrs["history"]
        assert "uv_to_cartesian_3d" in comp.attrs["history"]
        assert "prior-step" in comp.attrs["history"]

    # keep_attrs=False drops all attributes
    vx_no, vy_no, vz_no = uv_to_cartesian_3d(u, v, keep_attrs=False)
    for comp in (vx_no, vy_no, vz_no):
        assert comp.attrs == {}
    u_no, v_no = cartesian_3d_to_uv(vx, vy, vz, keep_attrs=False)
    assert u_no.attrs == {}
    assert v_no.attrs == {}

    # NumPy inputs keep NumPy return type and accept keep_attrs
    vx_np, vy_np, vz_np = uv_to_cartesian_3d(
        u.values, v.values, grid=grid, keep_attrs=False
    )
    assert isinstance(vx_np, np.ndarray)
    u_np, v_np = cartesian_3d_to_uv(vx_np, vy_np, vz_np, grid=grid, keep_attrs=False)
    assert isinstance(u_np, np.ndarray)
    assert isinstance(v_np, np.ndarray)


def test_diagnose_surface_achmt_preserves_and_drops_attrs() -> None:
    t_low, grid = _regular_ll_template(
        "LL30.0",
        extra_attrs={
            "units": "K",
            "standard_name": "air_temperature",
            "long_name": "Model level temperature",
            "GRIB_shortName": "t",
            "GRIB_paramId": 130,
            "source_tag": "ifs",
        },
        name="t_low",
        fill_value=288.0,
    )
    q_low = xr.full_like(t_low, 0.008)
    u_low = xr.full_like(t_low, 5.0)
    v_low = xr.full_like(t_low, -3.0)
    ts = xr.full_like(t_low, 290.0)
    qs = xr.full_like(t_low, 0.010)
    z0m = xr.full_like(t_low, 0.05)
    z0h = xr.full_like(t_low, 0.005)

    ds = diagnose_surface_achmt(t_low, q_low, u_low, v_low, ts, qs, z0m, z0h)
    assert isinstance(ds, xr.Dataset)
    assert infer_source_grid(ds) == grid
    assert ds.attrs["grid_mapping"] == "crs"
    assert ds.attrs["crs_wkt"] == 'GEOGCRS["WGS 84"]'
    assert ds.attrs["source_tag"] == "ifs"
    assert "GRIB_paramId" not in ds.attrs
    assert "GRIB_shortName" not in ds.attrs
    assert "diagnose_surface_achmt" in ds.attrs["history"]
    assert "prior-step" in ds.attrs["history"]

    expected_cf = {
        "t2m": ("K", "air_temperature"),
        "q2m": ("kg kg-1", "specific_humidity"),
        "rh2m": ("1", "relative_humidity"),
        "u10m": ("m s-1", "eastward_wind"),
        "v10m": ("m s-1", "northward_wind"),
        "wind_speed_10m": ("m s-1", "wind_speed"),
    }
    for var_name, (units, std_name) in expected_cf.items():
        da = ds[var_name]
        assert infer_source_grid(da) == grid
        assert da.attrs["units"] == units
        assert da.attrs["standard_name"] == std_name
        assert da.attrs["long_name"]
        assert da.attrs["grid_mapping"] == "crs"
        assert "GRIB_paramId" not in da.attrs
        assert "GRIB_shortName" not in da.attrs
        assert "diagnose_surface_achmt" in da.attrs["history"]

    # keep_attrs=False returns empty Dataset and variable attributes
    ds_no = diagnose_surface_achmt(
        t_low, q_low, u_low, v_low, ts, qs, z0m, z0h, keep_attrs=False
    )
    assert isinstance(ds_no, xr.Dataset)
    assert ds_no.attrs == {}
    for var_name in expected_cf:
        assert ds_no[var_name].attrs == {}

    # NumPy inputs still return dict of ndarrays
    raw = diagnose_surface_achmt(
        t_low.values,
        q_low.values,
        u_low.values,
        v_low.values,
        ts.values,
        qs.values,
        z0m.values,
        z0h.values,
        keep_attrs=True,
    )
    assert isinstance(raw, dict)
    assert isinstance(raw["t2m"], np.ndarray)


def test_streaming_accumulators_and_finalize_budget_attrs() -> None:
    ps, grid = _regular_ll_template(
        "LL30.0",
        extra_attrs={
            "units": "Pa",
            "standard_name": "surface_air_pressure",
            "GRIB_shortName": "sp",
            "GRIB_paramId": 134,
            "institution": "ECMWF",
        },
        name="sp",
        fill_value=101325.0,
    )
    nlat, nlon = ps.shape
    ncol = nlat * nlon
    nlev = 4
    ak = np.linspace(0.0, 0.0, nlev + 1)
    bk = np.linspace(0.0, 1.0, nlev + 1)

    q_chunk = np.full((ncol, nlev), 0.005, dtype=np.float64)
    u_chunk = np.full((ncol, nlev), 6.0, dtype=np.float64)
    v_chunk = np.full((ncol, nlev), -2.0, dtype=np.float64)
    t_chunk = np.full((ncol, nlev), 280.0, dtype=np.float64)

    # 1. StreamingColumnIntegralAccumulator (scalar mode: tcwv)
    acc_tcwv = StreamingColumnIntegralAccumulator.hybrid("tcwv", ak, bk, ps)
    acc_tcwv.update_scalar(0, nlev, q_chunk)
    tcwv_da = acc_tcwv.finalize(as_xarray=True)
    assert isinstance(tcwv_da, xr.DataArray)
    assert infer_source_grid(tcwv_da) == grid
    assert tcwv_da.attrs["institution"] == "ECMWF"
    assert tcwv_da.attrs["grid_mapping"] == "crs"
    assert "GRIB_paramId" not in tcwv_da.attrs
    assert "GRIB_shortName" not in tcwv_da.attrs
    assert "StreamingColumnIntegralAccumulator.finalize" in tcwv_da.attrs["history"]
    assert "prior-step" in tcwv_da.attrs["history"]

    tcwv_no = acc_tcwv.finalize(as_xarray=True, keep_attrs=False)
    assert isinstance(tcwv_no, xr.DataArray)
    assert tcwv_no.attrs == {}

    tcwv_np = acc_tcwv.finalize(as_xarray=False)
    assert isinstance(tcwv_np, np.ndarray)

    # 2. StreamingColumnIntegralAccumulator (dict mode: column_energy)
    acc_en = StreamingColumnIntegralAccumulator.hybrid("column_energy", ak, bk, ps)
    acc_en.update_energy(0, nlev, t_chunk, q=q_chunk)
    en_ds = acc_en.finalize(as_xarray=True)
    assert isinstance(en_ds, xr.Dataset)
    assert infer_source_grid(en_ds) == grid
    assert "StreamingColumnIntegralAccumulator.finalize" in en_ds.attrs["history"]
    for v in en_ds.data_vars.values():
        assert infer_source_grid(v) == grid
        assert "GRIB_paramId" not in v.attrs
    en_ds_no = acc_en.finalize(as_xarray=True, keep_attrs=False)
    assert en_ds_no.attrs == {}
    assert all(v.attrs == {} for v in en_ds_no.data_vars.values())

    # 3. StreamingBudgetAccumulator.finalize + finalize_budget + standalone finalize_budget
    bud = StreamingBudgetAccumulator.hybrid(ak, bk, ps)
    bud.update(0, nlev, u_chunk, v_chunk, q_chunk, t_chunk)

    moments_ds = bud.finalize(as_xarray=True)
    assert isinstance(moments_ds, xr.Dataset)
    assert infer_source_grid(moments_ds) == grid
    assert moments_ds.attrs["institution"] == "ECMWF"
    assert "GRIB_paramId" not in moments_ds.attrs
    assert "StreamingBudgetAccumulator.finalize" in moments_ds.attrs["history"]
    assert all(infer_source_grid(v) == grid for v in moments_ds.data_vars.values())

    moments_no = bud.finalize(as_xarray=True, keep_attrs=False)
    assert moments_no.attrs == {}
    assert all(v.attrs == {} for v in moments_no.data_vars.values())

    du = np.full((nlat, nlon), 0.1, dtype=np.float64)
    dv = np.full((nlat, nlon), -0.05, dtype=np.float64)

    fb_ds = bud.finalize_budget(du, dv, as_xarray=True)
    assert isinstance(fb_ds, xr.Dataset)
    assert infer_source_grid(fb_ds) == grid
    assert "StreamingBudgetAccumulator.finalize_budget" in fb_ds.attrs["history"]
    assert all(infer_source_grid(v) == grid for v in fb_ds.data_vars.values())

    fb_no = bud.finalize_budget(du, dv, as_xarray=True, keep_attrs=False)
    assert fb_no.attrs == {}
    assert all(v.attrs == {} for v in fb_no.data_vars.values())

    # Standalone finalize_budget from Dataset of moments
    standalone_ds = finalize_budget(moments_ds, du, dv, as_xarray=True)
    assert isinstance(standalone_ds, xr.Dataset)
    assert infer_source_grid(standalone_ds) == grid
    assert "fullpos finalize_budget" in standalone_ds.attrs["history"]
    assert "StreamingBudgetAccumulator.finalize" in standalone_ds.attrs["history"]
    assert all(infer_source_grid(v) == grid for v in standalone_ds.data_vars.values())

    standalone_no = finalize_budget(
        moments_ds, du, dv, as_xarray=True, keep_attrs=False
    )
    assert standalone_no.attrs == {}
    assert all(v.attrs == {} for v in standalone_no.data_vars.values())

    standalone_np = finalize_budget(moments_ds, du, dv, as_xarray=False)
    assert isinstance(standalone_np, dict)
    assert isinstance(next(iter(standalone_np.values())), np.ndarray)


@pytest.mark.parametrize("target_spec", ["O4", "LL15.0"])
def test_land_sea_mask_to_grid_attaches_target_grid_attrs_and_drops_when_false(
    target_spec: str,
) -> None:
    lsm, _ = _regular_ll_template(
        "LL30.0",
        extra_attrs={
            "units": "(0 - 1)",
            "GRIB_shortName": "lsm",
            "GRIB_paramId": 172,
            "source_origin": "era5",
        },
        name="lsm",
    )
    lsm = xr.where(lsm.coords["latitude"] >= 0.0, lsm, 0.0).assign_attrs(lsm.attrs)
    expected_grid = parse_grid(target_spec)

    mask = land_sea_mask_to_grid(lsm, target_grid=target_spec, kind="sea")
    assert isinstance(mask, xr.DataArray)
    assert mask.name == "sea_mask"
    assert parse_grid(infer_source_grid(mask)) == expected_grid
    assert mask.attrs["source_origin"] == "era5"
    assert mask.attrs["fullpos_surface_mask_kind"] == "sea"
    assert "GRIB_paramId" not in mask.attrs
    assert "GRIB_shortName" not in mask.attrs
    assert "grid_mapping" not in mask.attrs
    assert "land_sea_mask_to_grid" in mask.attrs["history"]
    assert "prior-step" in mask.attrs["history"]
    if target_spec.startswith("O"):
        # Stale regular_ll keys must be stripped before attaching O4 attrs
        assert "GRIB_Ni" not in mask.attrs
        assert mask.attrs["GRIB_gridType"] == "reduced_gg"

    mask_no = land_sea_mask_to_grid(
        lsm, target_grid=target_spec, kind="land", keep_attrs=False
    )
    assert mask_no.name == "land_mask"
    assert mask_no.attrs == {}
