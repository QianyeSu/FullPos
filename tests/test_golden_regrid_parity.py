"""Offline parity gates against ESMF / xESMF Golden Reference fixtures."""

from __future__ import annotations

import functools
import importlib.util
import pathlib
from typing import Any

import numpy as np
import pytest
from golden_reference import MAX_GOLDEN_FIXTURE_BYTES, load_golden_fixture

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
FIXTURE_PATH = REPO_ROOT / "tests" / "fixtures" / "golden" / "esmf_regrid_v1.json"
EXPECTED_VERSION = "xesmf-0.8.8;esmpy-8.7.0"
EXPECTED_DRIVER = "tools/golden_drivers/gen_esmf_regrid.py"


def _has_native_backend() -> bool:
    try:
        import fullpos._fullpos_rs  # noqa: F401

        return True
    except ImportError:
        return False


def _has_netcdf_engine() -> bool:
    return any(
        importlib.util.find_spec(mod) is not None
        for mod in ("netCDF4", "h5netcdf", "scipy")
    )


@functools.cache
def _load_cases() -> dict[str, Any]:
    return load_golden_fixture(FIXTURE_PATH)["cases"]


def _build_global_grids() -> tuple[Any, Any]:
    from fullpos.grids import regular_latlon_grid

    c_gl = _load_cases()["global_ll12_to_ll18"]
    sg = c_gl["source_grid"]
    tg = c_gl["target_grid"]
    g_src = regular_latlon_grid(
        lat_step=float(sg["lat_step"]),
        lon_step=float(sg["lon_step"]),
        lon_start=float(sg["lon_start"]),
    )
    g_tgt = regular_latlon_grid(
        lat_step=float(tg["lat_step"]),
        lon_step=float(tg["lon_step"]),
        lon_start=float(tg["lon_start"]),
    )
    return g_src, g_tgt


def _sparse_matvec_1based(
    row_1: np.ndarray,
    col_1: np.ndarray,
    weights: np.ndarray,
    src_field: np.ndarray,
    n_b: int,
    out_shape: tuple[int, ...],
) -> np.ndarray:
    out = np.zeros(n_b, dtype=np.float64)
    src_flat = np.asarray(src_field, dtype=np.float64).reshape(-1)
    np.add.at(out, row_1 - 1, weights * src_flat[col_1 - 1])
    return out.reshape(out_shape)


def _csr_matvec(
    row_ptr: np.ndarray,
    col_idx: np.ndarray,
    weights: np.ndarray,
    src_field: np.ndarray,
    out_shape: tuple[int, ...],
) -> np.ndarray:
    src_flat = np.asarray(src_field, dtype=np.float64).reshape(-1)
    n_b = int(row_ptr.size) - 1
    out = np.empty(n_b, dtype=np.float64)
    for r in range(n_b):
        s0 = int(row_ptr[r])
        s1 = int(row_ptr[r + 1])
        out[r] = float(np.dot(weights[s0:s1], src_flat[col_idx[s0:s1]]))
    return out.reshape(out_shape)


def _build_esmf_dataset(
    xr: Any,
    *,
    table: dict[str, Any],
    yc_a: np.ndarray,
    xc_a: np.ndarray,
    yc_b: np.ndarray,
    xc_b: np.ndarray,
    map_method: str,
    area_a: np.ndarray | None = None,
    area_b: np.ndarray | None = None,
) -> Any:
    data_vars: dict[str, Any] = {
        "row": ("n_s", np.asarray(table["row"], dtype=np.int32)),
        "col": ("n_s", np.asarray(table["col"], dtype=np.int32)),
        "S": ("n_s", np.asarray(table["S"], dtype=np.float64)),
        "src_grid_dims": (
            "src_grid_rank",
            np.asarray(table["src_grid_dims"], dtype=np.int32),
        ),
        "dst_grid_dims": (
            "dst_grid_rank",
            np.asarray(table["dst_grid_dims"], dtype=np.int32),
        ),
        "yc_a": ("n_a", np.asarray(yc_a, dtype=np.float64), {"units": "degrees"}),
        "xc_a": ("n_a", np.asarray(xc_a, dtype=np.float64), {"units": "degrees"}),
        "yc_b": ("n_b", np.asarray(yc_b, dtype=np.float64), {"units": "degrees"}),
        "xc_b": ("n_b", np.asarray(xc_b, dtype=np.float64), {"units": "degrees"}),
    }
    if area_a is not None:
        data_vars["area_a"] = ("n_a", np.asarray(area_a, dtype=np.float64))
    if area_b is not None:
        data_vars["area_b"] = ("n_b", np.asarray(area_b, dtype=np.float64))
    return xr.Dataset(
        data_vars=data_vars,
        attrs={
            "conventions": "ESMF",
            "map_method": map_method,
            "n_a": int(table["n_a"]),
            "n_b": int(table["n_b"]),
        },
    )


def _build_scrip_dataset(
    xr: Any,
    *,
    table: dict[str, Any],
    yc_a: np.ndarray,
    xc_a: np.ndarray,
    yc_b: np.ndarray,
    xc_b: np.ndarray,
    map_method: str,
    area_a: np.ndarray | None = None,
    area_b: np.ndarray | None = None,
) -> Any:
    w_col = np.asarray(table["S"], dtype=np.float64).reshape((-1, 1))
    data_vars: dict[str, Any] = {
        "dst_address": ("num_links", np.asarray(table["row"], dtype=np.int32)),
        "src_address": ("num_links", np.asarray(table["col"], dtype=np.int32)),
        "remap_matrix": (("num_links", "num_wgts"), w_col),
        "src_grid_dims": (
            "src_grid_rank",
            np.asarray(table["src_grid_dims"], dtype=np.int32),
        ),
        "dst_grid_dims": (
            "dst_grid_rank",
            np.asarray(table["dst_grid_dims"], dtype=np.int32),
        ),
        "src_grid_center_lat": (
            "src_grid_size",
            np.deg2rad(np.asarray(yc_a, dtype=np.float64)),
            {"units": "radians"},
        ),
        "src_grid_center_lon": (
            "src_grid_size",
            np.deg2rad(np.asarray(xc_a, dtype=np.float64)),
            {"units": "radians"},
        ),
        "dst_grid_center_lat": (
            "dst_grid_size",
            np.deg2rad(np.asarray(yc_b, dtype=np.float64)),
            {"units": "radians"},
        ),
        "dst_grid_center_lon": (
            "dst_grid_size",
            np.deg2rad(np.asarray(xc_b, dtype=np.float64)),
            {"units": "radians"},
        ),
    }
    if area_a is not None:
        data_vars["src_grid_area"] = (
            "src_grid_size",
            np.asarray(area_a, dtype=np.float64),
        )
    if area_b is not None:
        data_vars["dst_grid_area"] = (
            "dst_grid_size",
            np.asarray(area_b, dtype=np.float64),
        )
    return xr.Dataset(
        data_vars=data_vars,
        attrs={
            "conventions": "SCRIP",
            "map_method": map_method,
            "src_grid_size": int(table["n_a"]),
            "dst_grid_size": int(table["n_b"]),
        },
    )


def test_esmf_regrid_golden_fixture_valid() -> None:
    assert FIXTURE_PATH.is_file(), f"Missing Golden fixture: {FIXTURE_PATH}"
    assert FIXTURE_PATH.stat().st_size <= MAX_GOLDEN_FIXTURE_BYTES
    payload = load_golden_fixture(FIXTURE_PATH)
    prov = payload["provenance"]
    assert prov["upstream_version"] == EXPECTED_VERSION
    assert prov["generated_by"] == EXPECTED_DRIVER
    cases = payload["cases"]
    assert {
        "global_ll12_to_ll18",
        "regional_ll_subgrid",
        "curvilinear_to_ll",
        "ll_to_curvilinear",
    }.issubset(cases)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_esmf_global_and_regional_regridding_parity(dtype) -> None:
    if not _has_native_backend():
        pytest.skip("compiled fullpos._fullpos_rs extension not available")
    xr = pytest.importorskip("xarray")
    pytest.importorskip("dask.array")
    import fullpos as fp
    from fullpos.grids import curvilinear_grid, regular_latlon_grid
    from fullpos.interpolation.conservative import grid_cell_areas

    dt = np.dtype(dtype)
    is_f32 = dt == np.float32
    rtol_stream = 2e-5 if is_f32 else 1e-12
    atol_stream = 2e-3 if is_f32 else 1e-11
    cases = _load_cases()

    # 1. Global LL12.0 -> LL18.0 (lon_start=1.5): conservative, bilinear, knn(k=1), integral conservation
    c_gl = cases["global_ll12_to_ll18"]
    g_src, g_tgt = _build_global_grids()
    f_gl = np.asarray(c_gl["src_field"], dtype=dt)
    f_gl_batch = np.stack([f_gl, (0.75 * f_gl + 12.0).astype(dt)], axis=0)
    da_gl = xr.DataArray(
        f_gl_batch,
        dims=("level", "latitude", "longitude"),
        coords={
            "level": [0, 1],
            "latitude": g_src.lat_values(),
            "longitude": g_src.lon_values(),
        },
    )
    da_gl_lazy = da_gl.chunk({"level": 1})

    area_a = grid_cell_areas(g_src)
    area_b = grid_cell_areas(g_tgt)
    np.testing.assert_allclose(
        area_a, np.asarray(c_gl["area_a_sr"], dtype=np.float64), rtol=1e-13, atol=1e-14
    )
    np.testing.assert_allclose(
        area_b, np.asarray(c_gl["area_b_sr"], dtype=np.float64), rtol=1e-13, atol=1e-14
    )

    # FullPos exact spherical lat-lon bands vs ESMF great-circle edge polygons agree to ~1.5e-4 rel on 12x18 cells
    for method_fp, gold_key, esmf_rtol, esmf_atol in (
        ("conservative", "golden_conservative", 3e-4, 0.12),
        ("bilinear", "golden_bilinear", 3e-4, 0.12),
    ):
        rg_mono = fp.Regridder(g_src, g_tgt, method=method_fp, chunk_size=None)
        rg_str = fp.Regridder(g_src, g_tgt, method=method_fp, chunk_size=1)
        out_mono = rg_mono(f_gl_batch)
        out_str = rg_str(f_gl_batch)
        out_lazy = rg_str(da_gl_lazy).compute().values
        exp = np.asarray(c_gl[gold_key], dtype=np.float64)
        np.testing.assert_allclose(out_mono[0], exp, rtol=esmf_rtol, atol=esmf_atol)
        np.testing.assert_allclose(
            out_str, out_mono, rtol=rtol_stream, atol=atol_stream
        )
        np.testing.assert_allclose(
            out_lazy, out_mono, rtol=rtol_stream, atol=atol_stream
        )

        if method_fp == "conservative":
            src_int = float(
                np.sum(np.asarray(f_gl, dtype=np.float64) * area_a.reshape(f_gl.shape))
            )
            tgt_int = float(
                np.sum(
                    np.asarray(out_mono[0], dtype=np.float64)
                    * area_b.reshape(exp.shape)
                )
            )
            np.testing.assert_allclose(
                tgt_int,
                src_int,
                rtol=2e-6 if is_f32 else 1e-12,
                atol=1e-3 if is_f32 else 1e-11,
            )
            np.testing.assert_allclose(
                tgt_int,
                float(c_gl["global_integral_conservative"]),
                rtol=2e-6 if is_f32 else 1e-12,
                atol=1e-3 if is_f32 else 1e-11,
            )

    # 3D spherical nearest-neighbor (`knn(k=1)`) matches ESMF `nearest_s2d` exactly
    rg_knn_mono = fp.Regridder(g_src, g_tgt, method="knn", k=1, chunk_size=None)
    rg_knn_str = fp.Regridder(g_src, g_tgt, method="knn", k=1, chunk_size=1)
    out_knn_mono = rg_knn_mono(f_gl_batch)
    out_knn_str = rg_knn_str(f_gl_batch)
    out_knn_lazy = rg_knn_str(da_gl_lazy).compute().values
    exp_near = np.asarray(c_gl["golden_nearest"], dtype=np.float64)
    np.testing.assert_allclose(
        out_knn_mono[0],
        exp_near,
        rtol=2e-5 if is_f32 else 1e-12,
        atol=2e-3 if is_f32 else 1e-11,
    )
    np.testing.assert_allclose(
        out_knn_str, out_knn_mono, rtol=rtol_stream, atol=atol_stream
    )
    np.testing.assert_allclose(
        out_knn_lazy, out_knn_mono, rtol=rtol_stream, atol=atol_stream
    )

    # 2. Regional regular lat-lon conservative parity + regional curvilinear bilinear/nearest parity
    c_reg = cases["regional_ll_subgrid"]
    g_reg_src = regular_latlon_grid(
        latitudes=np.asarray(c_reg["source_lats_deg"], dtype=np.float64),
        longitudes=np.asarray(c_reg["source_lons_deg"], dtype=np.float64),
    )
    g_reg_tgt = regular_latlon_grid(
        latitudes=np.asarray(c_reg["target_lats_deg"], dtype=np.float64),
        longitudes=np.asarray(c_reg["target_lons_deg"], dtype=np.float64),
    )
    rf = np.asarray(c_reg["src_field"], dtype=dt)
    rf_batch = np.stack([rf, (rf - 5.0).astype(dt)], axis=0)
    rc_mono = fp.conservative_interpolate(
        rf_batch, source_grid=g_reg_src, target_grid=g_reg_tgt, chunk_size=None
    )
    rc_str = fp.conservative_interpolate(
        rf_batch, source_grid=g_reg_src, target_grid=g_reg_tgt, chunk_size=1
    )
    np.testing.assert_allclose(
        rc_mono[0],
        np.asarray(c_reg["golden_conservative"], dtype=np.float64),
        rtol=2e-5 if is_f32 else 5e-6,
        atol=2e-3 if is_f32 else 5e-4,
    )
    np.testing.assert_allclose(rc_str, rc_mono, rtol=rtol_stream, atol=atol_stream)

    # 3. Curvilinear -> Regular Lat-Lon and Regular Lat-Lon -> Curvilinear
    c_c2l = cases["curvilinear_to_ll"]
    g_c2l_src = curvilinear_grid(
        np.asarray(c_c2l["source_lats_2d_deg"], dtype=np.float64),
        np.asarray(c_c2l["source_lons_2d_deg"], dtype=np.float64),
        periodic_x=False,
    )
    g_c2l_tgt = regular_latlon_grid(
        latitudes=np.asarray(c_c2l["target_lats_deg"], dtype=np.float64),
        longitudes=np.asarray(c_c2l["target_lons_deg"], dtype=np.float64),
    )
    cf = np.asarray(c_c2l["src_field"], dtype=dt)
    cf_batch = np.stack([cf, (1.1 * cf).astype(dt)], axis=0)
    for meth, gkey, tol_r, tol_a in (
        (
            "bilinear",
            "golden_bilinear",
            2e-5 if is_f32 else 5e-6,
            2e-3 if is_f32 else 5e-4,
        ),
        (
            "nearest",
            "golden_nearest",
            2e-5 if is_f32 else 1e-12,
            2e-3 if is_f32 else 1e-11,
        ),
    ):
        rg_c_mono = fp.Regridder(g_c2l_src, g_c2l_tgt, method=meth, chunk_size=None)
        rg_c_str = fp.Regridder(g_c2l_src, g_c2l_tgt, method=meth, chunk_size=1)
        out_m = rg_c_mono(cf_batch)
        out_s = rg_c_str(cf_batch)
        np.testing.assert_allclose(
            out_m[0], np.asarray(c_c2l[gkey], dtype=np.float64), rtol=tol_r, atol=tol_a
        )
        np.testing.assert_allclose(out_s, out_m, rtol=rtol_stream, atol=atol_stream)

    c_l2c = cases["ll_to_curvilinear"]
    la_s, lo_s = np.meshgrid(
        np.asarray(c_l2c["source_lats_deg"], dtype=np.float64),
        np.asarray(c_l2c["source_lons_deg"], dtype=np.float64),
        indexing="ij",
    )
    g_l2c_src = curvilinear_grid(la_s, lo_s, periodic_x=False)
    g_l2c_tgt = curvilinear_grid(
        np.asarray(c_l2c["target_lats_2d_deg"], dtype=np.float64),
        np.asarray(c_l2c["target_lons_2d_deg"], dtype=np.float64),
        periodic_x=False,
    )
    lf = np.asarray(c_l2c["src_field"], dtype=dt)
    for meth, gkey, tol_r, tol_a in (
        (
            "bilinear",
            "golden_bilinear",
            2e-5 if is_f32 else 5e-6,
            2e-3 if is_f32 else 5e-4,
        ),
        (
            "nearest",
            "golden_nearest",
            2e-5 if is_f32 else 1e-12,
            2e-3 if is_f32 else 1e-11,
        ),
    ):
        out_l2c = fp.regrid_values(
            lf, source_grid=g_l2c_src, target_grid=g_l2c_tgt, method=meth
        )
        np.testing.assert_allclose(
            out_l2c, np.asarray(c_l2c[gkey], dtype=np.float64), rtol=tol_r, atol=tol_a
        )


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_esmf_and_scrip_sparse_weights_roundtrip_parity(
    tmp_path: pathlib.Path, dtype
) -> None:
    if not _has_native_backend():
        pytest.skip("compiled fullpos._fullpos_rs extension not available")
    xr = pytest.importorskip("xarray")
    from fullpos import (
        load_esmf_weights,
        load_scrip_weights,
        save_esmf_weights,
        save_scrip_weights,
    )

    dt = np.dtype(dtype)
    is_f32 = dt == np.float32
    rtol = 2e-5 if is_f32 else 1e-12
    atol = 2e-3 if is_f32 else 1e-11
    cases = _load_cases()
    has_nc = _has_netcdf_engine()

    c_gl = cases["global_ll12_to_ll18"]
    gl_src_la, gl_src_lo = np.meshgrid(
        np.asarray(c_gl["source_grid"]["lats_deg"], dtype=np.float64),
        np.asarray(c_gl["source_grid"]["lons_deg"], dtype=np.float64),
        indexing="ij",
    )
    gl_tgt_la, gl_tgt_lo = np.meshgrid(
        np.asarray(c_gl["target_grid"]["lats_deg"], dtype=np.float64),
        np.asarray(c_gl["target_grid"]["lons_deg"], dtype=np.float64),
        indexing="ij",
    )

    c_reg = cases["regional_ll_subgrid"]
    reg_src_la, reg_src_lo = np.meshgrid(
        np.asarray(c_reg["source_lats_deg"], dtype=np.float64),
        np.asarray(c_reg["source_lons_deg"], dtype=np.float64),
        indexing="ij",
    )
    reg_tgt_la, reg_tgt_lo = np.meshgrid(
        np.asarray(c_reg["target_lats_deg"], dtype=np.float64),
        np.asarray(c_reg["target_lons_deg"], dtype=np.float64),
        indexing="ij",
    )

    c_c2l = cases["curvilinear_to_ll"]
    c2l_tgt_la, c2l_tgt_lo = np.meshgrid(
        np.asarray(c_c2l["target_lats_deg"], dtype=np.float64),
        np.asarray(c_c2l["target_lons_deg"], dtype=np.float64),
        indexing="ij",
    )

    specs = [
        (
            "global_cons",
            c_gl["esmf_weights"]["conservative"],
            c_gl["src_field"],
            c_gl["golden_conservative"],
            gl_src_la.ravel(),
            gl_src_lo.ravel(),
            gl_tgt_la.ravel(),
            gl_tgt_lo.ravel(),
            ("Conservative", "Conservative remapping"),
            np.asarray(c_gl["area_a_sr"], dtype=np.float64),
            np.asarray(c_gl["area_b_sr"], dtype=np.float64),
        ),
        (
            "global_bil",
            c_gl["esmf_weights"]["bilinear"],
            c_gl["src_field"],
            c_gl["golden_bilinear"],
            gl_src_la.ravel(),
            gl_src_lo.ravel(),
            gl_tgt_la.ravel(),
            gl_tgt_lo.ravel(),
            ("Bilinear", "Bilinear remapping"),
            None,
            None,
        ),
        (
            "global_near",
            c_gl["esmf_weights"]["nearest_s2d"],
            c_gl["src_field"],
            c_gl["golden_nearest"],
            gl_src_la.ravel(),
            gl_src_lo.ravel(),
            gl_tgt_la.ravel(),
            gl_tgt_lo.ravel(),
            ("Nearest source to destination", "Nearest neighbor remapping"),
            None,
            None,
        ),
        (
            "regional_cons",
            c_reg["esmf_weights"]["conservative"],
            c_reg["src_field"],
            c_reg["golden_conservative"],
            reg_src_la.ravel(),
            reg_src_lo.ravel(),
            reg_tgt_la.ravel(),
            reg_tgt_lo.ravel(),
            ("Conservative", "Conservative remapping"),
            np.asarray(c_reg["area_a_sr"], dtype=np.float64),
            np.asarray(c_reg["area_b_sr"], dtype=np.float64),
        ),
        (
            "curv_bil",
            c_c2l["esmf_weights"]["bilinear"],
            c_c2l["src_field"],
            c_c2l["golden_bilinear"],
            np.asarray(c_c2l["source_lats_2d_deg"], dtype=np.float64).ravel(),
            np.asarray(c_c2l["source_lons_2d_deg"], dtype=np.float64).ravel(),
            c2l_tgt_la.ravel(),
            c2l_tgt_lo.ravel(),
            ("Bilinear", "Bilinear remapping"),
            None,
            None,
        ),
    ]

    for (
        label,
        table,
        src_list,
        gold_list,
        yc_a,
        xc_a,
        yc_b,
        xc_b,
        (esmf_label, scrip_label),
        area_a,
        area_b,
    ) in specs:
        src_arr = np.asarray(src_list, dtype=dt)
        src_batch = np.stack([src_arr, (0.5 * src_arr + 5.0).astype(dt)], axis=0)
        exp = np.asarray(gold_list, dtype=np.float64)

        # Write compact NPZ weight archive offline and reload it
        npz_path = tmp_path / f"{label}_weights.npz"
        np.savez(
            npz_path,
            row=np.asarray(table["row"], dtype=np.int32),
            col=np.asarray(table["col"], dtype=np.int32),
            S=np.asarray(table["S"], dtype=np.float64),
            n_a=np.array(table["n_a"], dtype=np.int64),
            n_b=np.array(table["n_b"], dtype=np.int64),
            src_grid_dims=np.asarray(table["src_grid_dims"], dtype=np.int32),
            dst_grid_dims=np.asarray(table["dst_grid_dims"], dtype=np.int32),
            yc_a=yc_a,
            xc_a=xc_a,
            yc_b=yc_b,
            xc_b=xc_b,
        )
        with np.load(npz_path) as npz:
            reloaded_table = {
                "row": npz["row"],
                "col": npz["col"],
                "S": npz["S"],
                "n_a": int(npz["n_a"]),
                "n_b": int(npz["n_b"]),
                "src_grid_dims": npz["src_grid_dims"],
                "dst_grid_dims": npz["dst_grid_dims"],
            }
            sp_out = _sparse_matvec_1based(
                npz["row"],
                npz["col"],
                npz["S"],
                src_arr,
                int(npz["n_b"]),
                exp.shape,
            )
            np.testing.assert_allclose(sp_out, exp, rtol=rtol, atol=atol)

            ds_esmf = _build_esmf_dataset(
                xr,
                table=reloaded_table,
                yc_a=npz["yc_a"],
                xc_a=npz["xc_a"],
                yc_b=npz["yc_b"],
                xc_b=npz["xc_b"],
                map_method=esmf_label,
                area_a=area_a,
                area_b=area_b,
            )
            ds_scrip = _build_scrip_dataset(
                xr,
                table=reloaded_table,
                yc_a=npz["yc_a"],
                xc_a=npz["xc_a"],
                yc_b=npz["yc_b"],
                xc_b=npz["xc_b"],
                map_method=scrip_label,
                area_a=area_a,
                area_b=area_b,
            )

        if has_nc:
            esmf_nc = tmp_path / f"{label}_esmf_in.nc"
            scrip_nc = tmp_path / f"{label}_scrip_in.nc"
            ds_esmf.to_netcdf(esmf_nc)
            ds_scrip.to_netcdf(scrip_nc)
            rg_esmf = load_esmf_weights(esmf_nc)
            rg_scrip = load_scrip_weights(scrip_nc)
        else:
            rg_esmf = load_esmf_weights(ds_esmf)
            rg_scrip = load_scrip_weights(ds_scrip)

        out_esmf = rg_esmf(src_batch)
        out_scrip = rg_scrip(src_batch)
        np.testing.assert_allclose(out_esmf[0], exp, rtol=rtol, atol=atol)
        np.testing.assert_allclose(out_scrip[0], exp, rtol=rtol, atol=atol)
        np.testing.assert_allclose(out_esmf[1], out_scrip[1], rtol=rtol, atol=atol)

        row_ptr, col_idx, weights_csr, _ = rg_esmf.to_csr_buffers()
        csr_out = _csr_matvec(row_ptr, col_idx, weights_csr, src_arr, exp.shape)
        np.testing.assert_allclose(csr_out, out_esmf[0], rtol=rtol, atol=atol)

        if label == "global_cons" and area_a is not None and area_b is not None:
            src_mass = float(
                np.sum(np.asarray(src_arr, dtype=np.float64).ravel() * area_a)
            )
            tgt_mass = float(
                np.sum(np.asarray(out_esmf[0], dtype=np.float64).ravel() * area_b)
            )
            np.testing.assert_allclose(
                tgt_mass,
                src_mass,
                rtol=2e-6 if is_f32 else 1e-12,
                atol=1e-3 if is_f32 else 1e-11,
            )

        # Round-trip save_esmf_weights / save_scrip_weights -> reload
        if has_nc:
            esmf_rt_nc = tmp_path / f"{label}_esmf_rt.nc"
            scrip_rt_nc = tmp_path / f"{label}_scrip_rt.nc"
            assert save_esmf_weights(rg_esmf, esmf_rt_nc) == esmf_rt_nc
            assert save_scrip_weights(rg_scrip, scrip_rt_nc) == scrip_rt_nc
            rg_esmf_rt = load_esmf_weights(esmf_rt_nc)
            rg_scrip_rt = load_scrip_weights(scrip_rt_nc)
        else:
            rg_esmf_rt = load_esmf_weights(save_esmf_weights(rg_esmf))
            rg_scrip_rt = load_scrip_weights(save_scrip_weights(rg_scrip))

        np.testing.assert_allclose(
            rg_esmf_rt(src_batch), out_esmf, rtol=rtol, atol=atol
        )
        np.testing.assert_allclose(
            rg_scrip_rt(src_batch), out_scrip, rtol=rtol, atol=atol
        )


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_horizontal_stencils_monolithic_vs_streaming_parity(dtype) -> None:
    if not _has_native_backend():
        pytest.skip("compiled fullpos._fullpos_rs extension not available")
    xr = pytest.importorskip("xarray")
    pytest.importorskip("dask.array")
    from fullpos import (
        Regridder,
        average_interpolate,
        bilinear_interpolate,
        nearest_interpolate,
        quadratic12_interpolate,
    )

    dt = np.dtype(dtype)
    is_f32 = dt == np.float32
    rtol = 2e-5 if is_f32 else 1e-12
    atol = 2e-3 if is_f32 else 1e-11

    c_gl = _load_cases()["global_ll12_to_ll18"]
    g_src, g_tgt = _build_global_grids()
    f0 = np.asarray(c_gl["src_field"], dtype=dt)
    f_batch = np.stack(
        [f0, (0.8 * f0 + 25.0).astype(dt), (1.2 * f0 - 15.0).astype(dt)], axis=0
    )
    da = xr.DataArray(
        f_batch,
        dims=("level", "latitude", "longitude"),
        coords={
            "level": [1000.0, 850.0, 500.0],
            "latitude": g_src.lat_values(),
            "longitude": g_src.lon_values(),
        },
        name="t",
    )
    da_lazy = da.chunk({"level": 1})

    for fn, kwargs in (
        (bilinear_interpolate, {"polar_mode": "slextpol"}),
        (
            quadratic12_interpolate,
            {"polar_mode": "slextpol", "shape_preserving": False},
        ),
        (quadratic12_interpolate, {"polar_mode": "slextpol", "shape_preserving": True}),
        (nearest_interpolate, {}),
        (average_interpolate, {"average_radius": 2}),
    ):
        out_mono = fn(
            f_batch, source_grid=g_src, target_grid=g_tgt, chunk_size=None, **kwargs
        )
        out_str = fn(
            f_batch, source_grid=g_src, target_grid=g_tgt, chunk_size=1, **kwargs
        )
        out_da_mono = fn(
            da, source_grid=g_src, target_grid=g_tgt, chunk_size=None, **kwargs
        )
        out_da_lazy = fn(
            da_lazy,
            source_grid=g_src,
            target_grid=g_tgt,
            chunks={"level": 1},
            chunk_size=1,
            **kwargs,
        ).compute()

        np.testing.assert_allclose(out_str, out_mono, rtol=rtol, atol=atol)
        np.testing.assert_allclose(out_da_mono.values, out_mono, rtol=rtol, atol=atol)
        np.testing.assert_allclose(out_da_lazy.values, out_mono, rtol=rtol, atol=atol)

        if fn is bilinear_interpolate:
            rg_bil = Regridder(g_src, g_tgt, method="bilinear", polar_mode="slextpol")
            np.testing.assert_allclose(out_mono, rg_bil(f_batch), rtol=rtol, atol=atol)
            np.testing.assert_allclose(
                out_mono[0],
                np.asarray(c_gl["golden_bilinear"], dtype=np.float64),
                rtol=3e-4,
                atol=0.12,
            )
        if fn is quadratic12_interpolate and kwargs.get("shape_preserving"):
            assert float(np.min(out_mono[0])) >= float(np.min(f0)) - 1e-6
            assert float(np.max(out_mono[0])) <= float(np.max(f0)) + 1e-6


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_vector_regrid_and_wind_rotation_parity(dtype) -> None:
    if not _has_native_backend():
        pytest.skip("compiled fullpos._fullpos_rs extension not available")
    xr = pytest.importorskip("xarray")
    pytest.importorskip("dask.array")
    from fullpos import regrid_vector
    from fullpos.grids import (
        curvilinear_grid,
        lambert_conformal_grid,
        polar_stereographic_grid,
    )
    from fullpos.interpolation.horizontal import rotate_winds_to_grid

    dt = np.dtype(dtype)
    is_f32 = dt == np.float32
    rtol = 2e-5 if is_f32 else 1e-12
    atol = 2e-3 if is_f32 else 1e-11

    c_gl = _load_cases()["global_ll12_to_ll18"]
    g_src, g_tgt = _build_global_grids()
    u0 = np.asarray(c_gl["src_u"], dtype=dt)
    v0 = np.asarray(c_gl["src_v"], dtype=dt)
    u_batch = np.stack([u0, (-0.5 * u0).astype(dt)], axis=0)
    v_batch = np.stack([v0, (-0.5 * v0).astype(dt)], axis=0)

    u_mono, v_mono = regrid_vector(
        u_batch,
        v_batch,
        source_grid=g_src,
        target_grid=g_tgt,
        method="bilinear",
        chunk_size=None,
    )
    u_str, v_str = regrid_vector(
        u_batch,
        v_batch,
        source_grid=g_src,
        target_grid=g_tgt,
        method="bilinear",
        chunk_size=1,
    )
    da_u = xr.DataArray(
        u_batch,
        dims=("level", "latitude", "longitude"),
        coords={
            "level": [0, 1],
            "latitude": g_src.lat_values(),
            "longitude": g_src.lon_values(),
        },
    )
    da_v = xr.DataArray(
        v_batch,
        dims=("level", "latitude", "longitude"),
        coords={
            "level": [0, 1],
            "latitude": g_src.lat_values(),
            "longitude": g_src.lon_values(),
        },
    )
    u_lazy, v_lazy = regrid_vector(
        da_u.chunk({"level": 1}),
        da_v.chunk({"level": 1}),
        source_grid=g_src,
        target_grid=g_tgt,
        method="bilinear",
        chunk_size=1,
    )
    u_lazy_v = u_lazy.compute().values
    v_lazy_v = v_lazy.compute().values

    np.testing.assert_allclose(u_str, u_mono, rtol=rtol, atol=atol)
    np.testing.assert_allclose(v_str, v_mono, rtol=rtol, atol=atol)
    np.testing.assert_allclose(u_lazy_v, u_mono, rtol=rtol, atol=atol)
    np.testing.assert_allclose(v_lazy_v, v_mono, rtol=rtol, atol=atol)

    np.testing.assert_allclose(
        u_mono[0],
        np.asarray(c_gl["golden_vector_bilinear_u"], dtype=np.float64),
        rtol=5e-3,
        atol=0.12,
    )
    np.testing.assert_allclose(
        v_mono[0],
        np.asarray(c_gl["golden_vector_bilinear_v"], dtype=np.float64),
        rtol=5e-3,
        atol=0.12,
    )

    # ProjectedGrid wind rotation & regrid_vector parity
    for pg in (
        lambert_conformal_grid(
            nx=9,
            ny=7,
            dx=50_000.0,
            dy=50_000.0,
            lat1=30.0,
            lat2=60.0,
            lat0=45.0,
            lon0=10.0,
        ),
        polar_stereographic_grid(
            nx=8,
            ny=8,
            dx=50_000.0,
            dy=50_000.0,
            lat_ts=60.0,
            lon0=20.0,
            north_pole=True,
        ),
    ):
        la2, lo2, _, _, _ = pg.latlon_and_rotation()
        omega = 20.0
        ug = (-omega * np.sin(np.deg2rad(la2)) * np.sin(np.deg2rad(lo2))).astype(dt)
        vg = (-omega * np.cos(np.deg2rad(lo2))).astype(dt)
        ug_b = np.stack([ug, (0.6 * ug).astype(dt)], axis=0)
        vg_b = np.stack([vg, (0.6 * vg).astype(dt)], axis=0)

        ur_mono, vr_mono = rotate_winds_to_grid(
            ug_b, vg_b, pg, inverse=False, chunk_size=None
        )
        ur_str, vr_str = rotate_winds_to_grid(
            ug_b, vg_b, pg, inverse=False, chunk_size=1
        )
        np.testing.assert_allclose(ur_str, ur_mono, rtol=rtol, atol=atol)
        np.testing.assert_allclose(vr_str, vr_mono, rtol=rtol, atol=atol)

        ur_rv, vr_rv = regrid_vector(
            ug_b,
            vg_b,
            source_grid=pg,
            target_grid=pg,
            method="nearest",
            rotate_to_grid=True,
        )
        np.testing.assert_allclose(ur_rv, ur_mono, rtol=rtol, atol=atol)
        np.testing.assert_allclose(vr_rv, vr_mono, rtol=rtol, atol=atol)
        np.testing.assert_allclose(
            np.hypot(ur_mono, vr_mono), np.hypot(ug_b, vg_b), rtol=rtol, atol=atol
        )

        ug_rt, vg_rt = rotate_winds_to_grid(
            ur_mono, vr_mono, pg, inverse=True, chunk_size=1
        )
        np.testing.assert_allclose(ug_rt, ug_b, rtol=rtol, atol=atol)
        np.testing.assert_allclose(vg_rt, vg_b, rtol=rtol, atol=atol)

        # Global LL -> ProjectedGrid vector regridding with rotation
        up_mono, vp_mono = regrid_vector(
            u_batch,
            v_batch,
            source_grid=g_src,
            target_grid=pg,
            method="bilinear",
            rotate_to_grid=True,
            chunk_size=None,
        )
        up_str, vp_str = regrid_vector(
            u_batch,
            v_batch,
            source_grid=g_src,
            target_grid=pg,
            method="bilinear",
            rotate_to_grid=True,
            chunk_size=1,
        )
        np.testing.assert_allclose(up_str, up_mono, rtol=rtol, atol=atol)
        np.testing.assert_allclose(vp_str, vp_mono, rtol=rtol, atol=atol)

    # CurvilinearGrid vector round-trip
    c_c2l = _load_cases()["curvilinear_to_ll"]
    c_la = np.asarray(c_c2l["source_lats_2d_deg"], dtype=np.float64)
    c_lo = np.asarray(c_c2l["source_lons_2d_deg"], dtype=np.float64)
    g_curv = curvilinear_grid(c_la, c_lo, periodic_x=False)
    uc = (-15.0 * np.sin(np.deg2rad(c_la)) * np.sin(np.deg2rad(c_lo))).astype(dt)
    vc = (-15.0 * np.cos(np.deg2rad(c_lo))).astype(dt)
    uc_g, vc_g = regrid_vector(
        uc, vc, source_grid=g_curv, target_grid=g_curv, method="fe", rotate_to_grid=True
    )
    uc_b, vc_b = regrid_vector(
        uc_g,
        vc_g,
        source_grid=g_curv,
        target_grid=g_curv,
        method="fe",
        rotate_from_grid=True,
        rotate_to_grid=False,
    )
    np.testing.assert_allclose(uc_b, uc, rtol=rtol, atol=atol)
    np.testing.assert_allclose(vc_b, vc, rtol=rtol, atol=atol)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_zarr_and_stream_regrid_parity(tmp_path: pathlib.Path, dtype) -> None:
    if not _has_native_backend():
        pytest.skip("compiled fullpos._fullpos_rs extension not available")
    xr = pytest.importorskip("xarray")
    pytest.importorskip("dask.array")
    zarr = pytest.importorskip("zarr")
    from fullpos import Regridder, regrid_zarr, stream_regrid
    from fullpos.interpolation.conservative import grid_cell_areas
    from fullpos.interpolation.zarr_io import _zarr_major_version

    dt = np.dtype(dtype)
    is_f32 = dt == np.float32
    rtol = 2e-5 if is_f32 else 1e-12
    atol = 2e-3 if is_f32 else 1e-11
    zarr_major = _zarr_major_version(zarr)
    zfmt = 3 if zarr_major >= 3 else 2

    c_gl = _load_cases()["global_ll12_to_ll18"]
    g_src, g_tgt = _build_global_grids()

    t0 = np.asarray(c_gl["src_field"], dtype=np.float64)
    u0 = np.asarray(c_gl["src_u"], dtype=np.float64)
    v0 = np.asarray(c_gl["src_v"], dtype=np.float64)

    nt = 3
    t_scale = np.array([[1.0, 0.95], [1.02, 0.97], [0.98, 0.93]], dtype=np.float64)
    w_scale = np.array([[1.0, 0.7], [0.8, 0.5], [1.1, 0.6]], dtype=np.float64)
    t_arr = (t_scale[:, :, None, None] * t0[None, None, :, :]).astype(dt)
    u_arr = (w_scale[:, :, None, None] * u0[None, None, :, :]).astype(dt)
    v_arr = (w_scale[:, :, None, None] * v0[None, None, :, :]).astype(dt)
    orog = (0.25 * (t0 - 260.0)).astype(dt)

    ds = xr.Dataset(
        {
            "t": (("time", "level", "latitude", "longitude"), t_arr, {"units": "K"}),
            "u": (
                ("time", "level", "latitude", "longitude"),
                u_arr,
                {"units": "m s-1"},
            ),
            "v": (
                ("time", "level", "latitude", "longitude"),
                v_arr,
                {"units": "m s-1"},
            ),
            "orog": (("latitude", "longitude"), orog, {"units": "m"}),
            "global_mean": (
                ("time",),
                np.array([280.0, 281.0, 282.0], dtype=np.float64),
            ),
        },
        coords={
            "time": np.arange(nt, dtype=np.int64),
            "level": np.array([850.0, 500.0], dtype=np.float64),
            "latitude": g_src.lat_values(),
            "longitude": g_src.lon_values(),
        },
    )

    src_store = tmp_path / "src_ll12.zarr"
    to_zarr_kw: dict[str, Any] = {"mode": "w"}
    if zarr_major >= 3:
        to_zarr_kw["zarr_format"] = zfmt
        to_zarr_kw["consolidated"] = False
    ds.chunk({"time": 1, "level": 2, "latitude": 15, "longitude": 30}).to_zarr(
        src_store, **to_zarr_kw
    )

    # 1. Conservative scalar Zarr + stream_regrid vs monolithic Regridder + xESMF golden
    rg_cons = Regridder(g_src, g_tgt, method="conservative", chunk_size=None)
    ref_cons = rg_cons(ds[["t", "orog", "global_mean"]])
    stream_cons = stream_regrid(
        ds.chunk({"time": 1, "level": 1}),
        regridder=rg_cons,
        variables=["t", "orog"],
        batch_size=2,
    )
    dst_cons = tmp_path / "dst_cons.zarr"
    zarr_cons = regrid_zarr(
        src_store,
        dst_cons,
        regridder=rg_cons,
        variables=["t", "orog"],
        batch_size=2,
        zarr_format=zfmt,
    )
    reopened_cons = xr.open_zarr(dst_cons, consolidated=False)
    for vname in ("t", "orog"):
        np.testing.assert_allclose(
            stream_cons[vname].values, ref_cons[vname].values, rtol=rtol, atol=atol
        )
        np.testing.assert_allclose(
            zarr_cons[vname].values, ref_cons[vname].values, rtol=rtol, atol=atol
        )
        np.testing.assert_allclose(
            reopened_cons[vname].values, ref_cons[vname].values, rtol=rtol, atol=atol
        )

    np.testing.assert_allclose(
        zarr_cons["t"].values[0, 0],
        np.asarray(c_gl["golden_conservative"], dtype=np.float64),
        rtol=3e-4,
        atol=0.12,
    )
    area_a = grid_cell_areas(g_src).reshape(t0.shape)
    area_b = grid_cell_areas(g_tgt).reshape(zarr_cons["t"].values[0, 0].shape)
    np.testing.assert_allclose(
        float(
            np.sum(np.asarray(zarr_cons["t"].values[0, 0], dtype=np.float64) * area_b)
        ),
        float(np.sum(np.asarray(t_arr[0, 0], dtype=np.float64) * area_a)),
        rtol=2e-6 if is_f32 else 1e-12,
        atol=1e-3 if is_f32 else 1e-11,
    )

    # 2. Bilinear scalar + coupled vector_pairs Zarr + stream_regrid parity
    rg_bil = Regridder(g_src, g_tgt, method="bilinear", chunk_size=None)
    ref_bil_sca = rg_bil(ds[["t", "orog", "global_mean"]])
    ref_bil_u, ref_bil_v = rg_bil.apply_vector(ds["u"], ds["v"])
    ref_bil = {
        "t": ref_bil_sca["t"].values,
        "orog": ref_bil_sca["orog"].values,
        "global_mean": ref_bil_sca["global_mean"].values,
        "u": ref_bil_u.values,
        "v": ref_bil_v.values,
    }
    stream_bil = stream_regrid(
        ds.chunk({"time": 1, "level": 1}),
        regridder=rg_bil,
        vector_pairs=[("u", "v")],
        batch_size=2,
    )
    dst_bil = tmp_path / "dst_bil.zarr"
    zarr_bil = regrid_zarr(
        src_store,
        dst_bil,
        regridder=rg_bil,
        vector_pairs=[("u", "v")],
        batch_size=2,
        zarr_format=zfmt,
    )
    reopened_bil = xr.open_zarr(dst_bil, consolidated=False)
    for vname in ("t", "u", "v", "orog", "global_mean"):
        np.testing.assert_allclose(
            stream_bil[vname].values, ref_bil[vname], rtol=rtol, atol=atol
        )
        np.testing.assert_allclose(
            zarr_bil[vname].values, ref_bil[vname], rtol=rtol, atol=atol
        )
        np.testing.assert_allclose(
            reopened_bil[vname].values, ref_bil[vname], rtol=rtol, atol=atol
        )

    np.testing.assert_allclose(
        zarr_bil["u"].values[0, 0],
        np.asarray(c_gl["golden_vector_bilinear_u"], dtype=np.float64),
        rtol=5e-3,
        atol=0.12,
    )
    np.testing.assert_allclose(
        zarr_bil["v"].values[0, 0],
        np.asarray(c_gl["golden_vector_bilinear_v"], dtype=np.float64),
        rtol=5e-3,
        atol=0.12,
    )
