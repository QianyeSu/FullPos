"""Tests for CF-convention hybrid-sigma coordinate detection, P0 scaling, and formula_terms."""

from __future__ import annotations

import importlib
import sys
from typing import Any

import numpy as np
import pytest

sys.dont_write_bytecode = True


def _sample_ab(nlev: int = 8) -> tuple[np.ndarray, np.ndarray]:
    ak = np.linspace(0.0, 20_000.0, nlev + 1, dtype=np.float64)
    bk = np.linspace(0.0, 1.0, nlev + 1, dtype=np.float64) ** 1.5
    ak[0] = 0.0
    bk[0] = 0.0
    bk[-1] = 1.0
    return ak, bk


def _make_cam_cf_dataset(
    nlev: int = 8,
    ny: int = 3,
    nx: int = 4,
    *,
    p0_val: float = 100_000.0,
    p0_units: str = "Pa",
    ps_units: str = "Pa",
    include_midpoints_formula: bool = True,
    with_winds_and_div: bool = False,
):
    xr = pytest.importorskip("xarray")
    ak, bk = _sample_ab(nlev)
    p0_scale_pa = 100.0 if p0_units.lower() == "hpa" else 1.0
    hyai = ak / (p0_val * p0_scale_pa)
    hybi = bk.copy()
    hyam = 0.5 * (hyai[:-1] + hyai[1:])
    hybm = 0.5 * (hybi[:-1] + hybi[1:])

    ps_pa = np.full((1, ny, nx), 100_500.0, dtype=np.float64)
    ps_vals = ps_pa / 100.0 if ps_units.lower() == "hpa" else ps_pa

    t_vals = np.broadcast_to(
        np.linspace(210.0, 295.0, nlev, dtype=np.float64)[None, :, None, None],
        (1, nlev, ny, nx),
    ).copy()
    q_vals = np.broadcast_to(
        np.linspace(1.0e-6, 8.0e-3, nlev, dtype=np.float64)[None, :, None, None],
        (1, nlev, ny, nx),
    ).copy()

    lev_attrs: dict[str, str] = {
        "standard_name": "atmosphere_hybrid_sigma_pressure_coordinate",
        "units": "1",
    }
    if include_midpoints_formula:
        lev_attrs["formula_terms"] = "a: hyam b: hybm p0: P0 ps: PS"

    coords = {
        "time": ("time", [0]),
        "lev": ("lev", np.arange(1, nlev + 1, dtype=np.float64), lev_attrs),
        "ilev": (
            "ilev",
            np.arange(nlev + 1, dtype=np.float64),
            {
                "standard_name": "atmosphere_hybrid_sigma_pressure_coordinate",
                "formula_terms": "a: hyai b: hybi p0: P0 ps: PS",
                "units": "1",
            },
        ),
        "lat": ("lat", np.linspace(-30.0, 30.0, ny), {"units": "degrees_north"}),
        "lon": ("lon", np.linspace(0.0, 270.0, nx), {"units": "degrees_east"}),
    }

    data_vars: dict[str, tuple[Any, ...]] = {
        "hyai": (
            "ilev",
            hyai,
            {"long_name": "hybrid A coefficient at layer interfaces"},
        ),
        "hybi": (
            "ilev",
            hybi,
            {"long_name": "hybrid B coefficient at layer interfaces"},
        ),
        "hyam": ("lev", hyam, {"long_name": "hybrid A coefficient at layer midpoints"}),
        "hybm": ("lev", hybm, {"long_name": "hybrid B coefficient at layer midpoints"}),
        "P0": ((), np.array(p0_val, dtype=np.float64), {"units": p0_units}),
        "PS": (("time", "lat", "lon"), ps_vals, {"units": ps_units}),
        "t": (("time", "lev", "lat", "lon"), t_vals, {"units": "K"}),
        "q": (("time", "lev", "lat", "lon"), q_vals, {"units": "kg kg-1"}),
    }
    if with_winds_and_div:
        u_vals = np.broadcast_to(
            np.linspace(5.0, 25.0, nlev, dtype=np.float64)[None, :, None, None],
            (1, nlev, ny, nx),
        ).copy()
        v_vals = np.broadcast_to(
            np.linspace(-4.0, 4.0, nlev, dtype=np.float64)[None, :, None, None],
            (1, nlev, ny, nx),
        ).copy()
        div_vals = np.broadcast_to(
            np.linspace(-2.0e-5, 2.0e-5, nlev, dtype=np.float64)[None, :, None, None],
            (1, nlev, ny, nx),
        ).copy()
        data_vars["u"] = (("time", "lev", "lat", "lon"), u_vals, {"units": "m s-1"})
        data_vars["v"] = (("time", "lev", "lat", "lon"), v_vals, {"units": "m s-1"})
        data_vars["div"] = (("time", "lev", "lat", "lon"), div_vals, {"units": "s-1"})
        data_vars["z"] = (
            ("time", "lat", "lon"),
            np.full((1, ny, nx), 500.0),
            {"units": "m2 s-2"},
        )

    return xr.Dataset(data_vars, coords=coords), ak, bk


def _make_ecmwf_grib_dataset(
    nlev: int = 8, ny: int = 3, nx: int = 4, *, with_winds_and_div: bool = False
):
    xr = pytest.importorskip("xarray")
    cf_ds, ak, bk = _make_cam_cf_dataset(
        nlev=nlev, ny=ny, nx=nx, with_winds_and_div=with_winds_and_div
    )
    grib_pv = np.concatenate([ak, bk]).tolist()
    coords = {
        "time": ("time", [0]),
        "hybrid": ("hybrid", np.arange(1, nlev + 1, dtype=np.int32)),
        "lat": ("lat", cf_ds.coords["lat"].values, {"units": "degrees_north"}),
        "lon": ("lon", cf_ds.coords["lon"].values, {"units": "degrees_east"}),
    }
    data_vars = {
        "sp": (("time", "lat", "lon"), cf_ds["PS"].values.copy(), {"units": "Pa"}),
        "t": (
            ("time", "hybrid", "lat", "lon"),
            cf_ds["t"].values.copy(),
            {"GRIB_pv": grib_pv, "units": "K"},
        ),
        "q": (
            ("time", "hybrid", "lat", "lon"),
            cf_ds["q"].values.copy(),
            {"GRIB_pv": grib_pv, "units": "kg kg-1"},
        ),
    }
    if with_winds_and_div:
        data_vars["u"] = (
            ("time", "hybrid", "lat", "lon"),
            cf_ds["u"].values.copy(),
            {"GRIB_pv": grib_pv},
        )
        data_vars["v"] = (
            ("time", "hybrid", "lat", "lon"),
            cf_ds["v"].values.copy(),
            {"GRIB_pv": grib_pv},
        )
        data_vars["div"] = (
            ("time", "hybrid", "lat", "lon"),
            cf_ds["div"].values.copy(),
            {"GRIB_pv": grib_pv},
        )
        data_vars["z"] = (
            ("time", "lat", "lon"),
            cf_ds["z"].values.copy(),
            {"units": "m2 s-2"},
        )
    return xr.Dataset(data_vars, coords=coords)


def test_parse_hybrid_coeffs_scales_dimensionless_hyai_by_p0_and_preserves_legacy() -> (
    None
):
    xr = pytest.importorskip("xarray")
    hy = importlib.import_module("fullpos._vertical._hybrid")

    # 1. Dimensionless hyai/hybi + P0 in Pa
    ds_pa, ak_ref, bk_ref = _make_cam_cf_dataset(p0_val=100_000.0, p0_units="Pa")
    ak, bk = hy._parse_hybrid_coeffs(ds_pa)
    np.testing.assert_allclose(ak, ak_ref, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(bk, bk_ref, rtol=1e-12, atol=1e-12)

    # 2. P0 in hPa (1000 hPa == 100000 Pa)
    ds_hpa, _, _ = _make_cam_cf_dataset(p0_val=1000.0, p0_units="hPa")
    ak_h, bk_h = hy._parse_hybrid_coeffs(ds_hpa)
    np.testing.assert_allclose(ak_h, ak_ref, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(bk_h, bk_ref, rtol=1e-12, atol=1e-12)

    # 3. Midpoint-only formula_terms on `lev` still falls back to `hyai/hybi` + P0
    ds_mid_ft = ds_pa.copy()
    ds_mid_ft["ilev"] = xr.DataArray(
        np.arange(ak_ref.size, dtype=np.float64), dims=("ilev",)
    )
    ak_m, bk_m = hy._parse_hybrid_coeffs(ds_mid_ft, expected_half_levels=ak_ref.size)
    np.testing.assert_allclose(ak_m, ak_ref, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(bk_m, bk_ref, rtol=1e-12, atol=1e-12)

    # 4. CF `ap: ap b: b ps: ps` in Pa / hPa never multiplied by P0
    ds_ap = xr.Dataset(
        {
            "ap": ("ilev", ak_ref / 100.0, {"units": "hPa"}),
            "b": ("ilev", bk_ref, {"units": "1"}),
            "P0": ((), 100_000.0, {"units": "Pa"}),
            "ps": (("lat",), np.full(3, 100_000.0)),
        },
        coords={
            "ilev": (
                "ilev",
                np.arange(ak_ref.size),
                {
                    "standard_name": "atmosphere_hybrid_sigma_pressure_coordinate",
                    "formula_terms": "ap: ap b: b ps: ps",
                },
            )
        },
    )
    ak_ap, bk_ap = hy._parse_hybrid_coeffs(ds_ap)
    np.testing.assert_allclose(ak_ap, ak_ref, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(bk_ap, bk_ref, rtol=1e-12, atol=1e-12)

    # 5. CMIP6 2-edge bounds `(nlev, 2)` collapsed via `bounds`
    nlev = ak_ref.size - 1
    a_bnds = np.stack([ak_ref[:-1] / 100_000.0, ak_ref[1:] / 100_000.0], axis=1)
    b_bnds = np.stack([bk_ref[:-1], bk_ref[1:]], axis=1)
    ds_bnds = xr.Dataset(
        {
            "a": ("lev", 0.5 * (a_bnds[:, 0] + a_bnds[:, 1]), {"bounds": "a_bnds"}),
            "b": ("lev", 0.5 * (b_bnds[:, 0] + b_bnds[:, 1]), {"bounds": "b_bnds"}),
            "a_bnds": (("lev", "bnds"), a_bnds),
            "b_bnds": (("lev", "bnds"), b_bnds),
            "p0": ((), 100_000.0, {"units": "Pa"}),
            "ps": (("lat",), np.full(3, 100_000.0)),
        },
        coords={
            "lev": (
                "lev",
                np.arange(1, nlev + 1),
                {
                    "standard_name": "atmosphere_hybrid_sigma_pressure_coordinate",
                    "formula_terms": "a: a b: b p0: p0 ps: ps",
                },
            )
        },
    )
    ak_b, bk_b = hy._parse_hybrid_coeffs(ds_bnds)
    np.testing.assert_allclose(ak_b, ak_ref, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(bk_b, bk_ref, rtol=1e-12, atol=1e-12)

    # 6. Legacy compatibility: ECMWF Pa tuple & hyai without P0 untouched; missing P0 in formula_terms errors
    ak_tup, bk_tup = hy._parse_hybrid_coeffs((ak_ref, bk_ref))
    np.testing.assert_allclose(ak_tup, ak_ref)
    np.testing.assert_allclose(bk_tup, bk_ref)

    ds_legacy = xr.Dataset(
        {
            "hyai": ("nhyi", np.array([0.0, 1.0, 2.0, 3.0])),
            "hybi": ("nhyi", np.array([0.0, 0.3, 0.6, 1.0])),
        }
    )
    ak_leg, bk_leg = hy._parse_hybrid_coeffs(ds_legacy)
    np.testing.assert_allclose(ak_leg, [0.0, 1.0, 2.0, 3.0])
    np.testing.assert_allclose(bk_leg, [0.0, 0.3, 0.6, 1.0])

    ds_bad_p0 = ds_pa.drop_vars("P0")
    with pytest.raises(ValueError, match="missing reference pressure variable"):
        hy._parse_hybrid_coeffs(ds_bad_p0)


def test_find_hybrid_dim_standardized_and_pressure_coord_safe() -> None:
    xr = pytest.importorskip("xarray")
    hy = importlib.import_module("fullpos._vertical._hybrid")

    for d in ("hybrid", "model_level", "ml", "lev", "ilev", "level", "eta"):
        da = xr.DataArray(np.zeros((2, 3)), dims=(d, "x"))
        assert hy._find_hybrid_dim(da) == d

    # Custom dim name discovered via CF standard_name
    da_custom = xr.DataArray(
        np.zeros((2, 3)),
        dims=("z_sigma", "x"),
        coords={
            "z_sigma": (
                "z_sigma",
                [0.2, 0.8],
                {"standard_name": "atmosphere_hybrid_sigma_pressure_coordinate"},
            )
        },
    )
    assert hy._find_hybrid_dim(da_custom) == "z_sigma"

    # Explicit pressure coordinate named `lev` is NOT misclassified as hybrid
    da_plev = xr.DataArray(
        np.zeros((2, 3)),
        dims=("lev", "x"),
        coords={
            "lev": (
                "lev",
                [500.0, 850.0],
                {"units": "hPa", "standard_name": "air_pressure"},
            )
        },
    )
    assert hy._find_hybrid_dim(da_plev) is None


def test_prepare_pressure_request_and_module_resolvers_accept_cf_dataset() -> None:
    ci = importlib.import_module("fullpos._vertical.column_integral")
    con = importlib.import_module("fullpos._vertical.conservative")
    hy = importlib.import_module("fullpos._vertical._hybrid")
    pr = importlib.import_module("fullpos._vertical.pressure")
    xr = pytest.importorskip("xarray")

    cf_ds, ak_ref, bk_ref = _make_cam_cf_dataset(
        p0_val=1000.0, p0_units="hPa", ps_units="hPa"
    )

    req = pr.prepare_pressure_request(cf_ds, levels=[50000.0, 85000.0])
    assert req.hybrid_dim == "lev"
    assert req.variables == ("t", "q")
    np.testing.assert_allclose(req.ak, ak_ref, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(req.bk, bk_ref, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(req.surface_pressure.values, 100_500.0, rtol=1e-12)

    assert ci._detect_vertical_dim(cf_ds["t"], None) == "lev"
    mode, ak_c, bk_c, ps_c, _, _, _ = ci._resolve_da_coord_mode(
        cf_ds["t"],
        vertical_dim="lev",
        pressure=None,
        half_pressures=None,
        hybrid_coefficients=None,
        surface_pressure=None,
        ds_context=cf_ds,
        xr_mod=xr,
    )
    assert mode == "hybrid"
    np.testing.assert_allclose(ak_c, ak_ref, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(bk_c, bk_ref, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(ps_c.values, 100_500.0, rtol=1e-12)

    assert con._detect_vertical_dim(cf_ds["t"], None) == "lev"
    assert hy._find_surface_pressure_in_dataset(cf_ds, vertical_dim="lev") is not None

    # Mixed Dataset containing BOTH CF hybrid vars AND an explicit pressure-level variable
    mixed_ds = cf_ds.copy()
    mixed_ds["z_p"] = xr.DataArray(
        np.full((1, 2, cf_ds.sizes["lat"], cf_ds.sizes["lon"]), 5000.0),
        dims=("time", "plev", "lat", "lon"),
        coords={
            "time": mixed_ds.coords["time"],
            "plev": ("plev", [500.0, 850.0], {"units": "hPa"}),
        },
    )
    mixed_mode, _, _, _, mixed_p1d, _, _ = ci._resolve_da_coord_mode(
        mixed_ds["z_p"],
        vertical_dim="plev",
        pressure=None,
        half_pressures=None,
        hybrid_coefficients=None,
        surface_pressure=None,
        ds_context=mixed_ds,
        xr_mod=xr,
    )
    assert mixed_mode == "p_full" and mixed_p1d is True


def test_cf_hybrid_sigma_end_to_end_matches_ecmwf_grib_pv_across_vertical_apis() -> (
    None
):
    pytest.importorskip("fullpos._fullpos_rs")
    import fullpos as fp

    cf_ds, _, _ = _make_cam_cf_dataset(
        nlev=8, ny=3, nx=4, p0_val=1000.0, p0_units="hPa", with_winds_and_div=True
    )
    ec_ds = _make_ecmwf_grib_dataset(nlev=8, ny=3, nx=4, with_winds_and_div=True)

    # 1. vertical_interpolate (drop 2D surface z to verify variables=None skips hyai/hybi/P0/PS)
    vi_cf = fp.vertical_interpolate(
        cf_ds.drop_vars("z"), target="pressure", levels=[30_000.0, 70_000.0, 90_000.0]
    )
    vi_ec = fp.vertical_interpolate(
        ec_ds,
        target="pressure",
        levels=[30_000.0, 70_000.0, 90_000.0],
        variables=["t", "q", "u", "v", "div"],
    )
    for var in ("t", "q", "u", "v", "div"):
        np.testing.assert_allclose(
            vi_cf[var].values, vi_ec[var].values, rtol=1e-12, atol=1e-12
        )

    # 2. vertical_conservative_remap
    cr_cf = fp.vertical_conservative_remap(
        cf_ds, target_levels=[25_000.0, 60_000.0, 90_000.0], variables=["t", "q"]
    )
    cr_ec = fp.vertical_conservative_remap(
        ec_ds, target_levels=[25_000.0, 60_000.0, 90_000.0], variables=["t", "q"]
    )
    for var in ("t", "q"):
        np.testing.assert_allclose(
            cr_cf[var].values, cr_ec[var].values, rtol=1e-12, atol=1e-12
        )

    # 3. column_integral (both Dataset and DataArray)
    ci_cf = fp.column_integral(cf_ds, variables=["t", "q"])
    ci_ec = fp.column_integral(ec_ds, variables=["t", "q"])
    for var in ("t", "q"):
        np.testing.assert_allclose(
            ci_cf[var].values, ci_ec[var].values, rtol=1e-12, atol=1e-12
        )
    ci_da_cf = fp.column_integral(
        cf_ds["q"], hybrid_coefficients=cf_ds, surface_pressure=cf_ds["PS"]
    )
    np.testing.assert_allclose(
        ci_da_cf.values, ci_ec["q"].values, rtol=1e-12, atol=1e-12
    )

    # 4. vertical_velocity (Dataset)
    vv_cf = fp.vertical_velocity(cf_ds)
    vv_ec = fp.vertical_velocity(ec_ds)
    np.testing.assert_allclose(vv_cf.values, vv_ec.values, rtol=1e-12, atol=1e-12)

    # 5. remap_model_levels_3d (Dataset with T, U, V, Q, hyai, hybi, P0, PS, lev/ilev)
    rm_cf = fp.remap_model_levels_3d(
        cf_ds, target_pressure_levels=[30_000.0, 70_000.0, 90_000.0]
    )
    rm_ec = fp.remap_model_levels_3d(
        ec_ds, target_pressure_levels=[30_000.0, 70_000.0, 90_000.0]
    )
    for var in ("t", "u", "v", "q"):
        np.testing.assert_allclose(
            rm_cf[var].values, rm_ec[var].values, rtol=1e-12, atol=1e-12
        )


def test_cf_hybrid_ilev_before_lev_uppercase_cam_vars_and_bare_pressure_level_da() -> (
    None
):
    xr = pytest.importorskip("xarray")
    from fullpos._vertical import _hybrid as hy, sl3d

    cf_ds, _, _ = _make_cam_cf_dataset(
        nlev=6, ny=3, nx=4, p0_val=100_000.0, p0_units="Pa", with_winds_and_div=True
    )
    lev_coord = cf_ds.coords["lev"].assign_attrs({"units": "hPa"})
    # Put ilev before lev in Dataset dims order and use CAM-style uppercase vars + metadata vars
    cam_ds = xr.Dataset(
        data_vars={
            "gw": ("lat", np.ones(3, dtype=np.float64)),
            "time_bnds": (("time", "nbnd"), np.zeros((1, 2), dtype=np.float64)),
            "co2vmr": ("time", np.array([2.8e-4], dtype=np.float64)),
            "hyai": cf_ds["hyai"],
            "hybi": cf_ds["hybi"],
            "hyam": cf_ds["hyam"],
            "hybm": cf_ds["hybm"],
            "P0": cf_ds["P0"],
            "PS": cf_ds["PS"].astype(np.float32),
            "PHIS": cf_ds["z"].astype(np.float32),
            "T": cf_ds["t"].astype(np.float32),
            "Q": cf_ds["q"].astype(np.float32),
            "U": cf_ds["u"].astype(np.float32),
            "V": cf_ds["v"].astype(np.float32),
        },
        coords={
            "ilev": cf_ds.coords["ilev"],
            "lev": lev_coord,
            "time": cf_ds.coords["time"],
            "lat": cf_ds.coords["lat"],
            "lon": cf_ds.coords["lon"],
        },
    )
    assert hy._find_hybrid_dim(cam_ds) == "lev"
    assert hy._find_hybrid_dim(cam_ds["T"]) == "lev"
    aux = hy._hybrid_aux_var_names(cam_ds)
    assert {"hyai", "hybi", "hyam", "hybm", "P0", "PS"}.issubset(aux)

    # Bare pressure DataArray on dim='level' without attrs must resolve to 'pressure', not 'hybrid'
    p_da = xr.DataArray(
        np.zeros((5, 3, 4), dtype=np.float64),
        dims=("level", "lat", "lon"),
        coords={"level": np.array([200.0, 400.0, 600.0, 800.0, 950.0])},
        name="t",
    )
    vc, lev_arr, ak_arr, bk_arr, sp_info = sl3d._resolve_vertical_spec(
        vertical_coord="auto",
        levels=None,
        ak=None,
        bk=None,
        sp=None,
        hybrid_coefficients=None,
        surface_pressure=None,
        vert_dim="level",
        reference_da=p_da,
        dataset=None,
    )
    assert vc == "pressure"
    assert ak_arr is None and bk_arr is None and sp_info is None
    np.testing.assert_allclose(lev_arr, [200.0, 400.0, 600.0, 800.0, 950.0])
