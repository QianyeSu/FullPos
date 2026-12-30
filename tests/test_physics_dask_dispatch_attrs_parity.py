"""Regression tests for Issue #459: Dask pointwise 1x packing, PBL lazy 3D ops, integer cast guards, keep_attrs=False, and ref_profiles validation."""

from __future__ import annotations

import sys
from typing import Any

import numpy as np
import pytest
import xarray as xr

import fullpos._physics._dispatch as disp_mod
import fullpos._physics.aerosol as aero_mod
import fullpos._physics.aerosol_deposition as dep_mod
import fullpos._physics.cloud_optics_mcica as mcica_mod
import fullpos._physics.clouds_fog as cf_mod
import fullpos._physics.eddy_diffusivity as eddy_mod
import fullpos._physics.pbl as pbl_mod
import fullpos.physics as fp_physics
from fullpos._xarray_compat import (
    is_dask_array,
    is_dask_xarray,
    is_dataarray,
    is_dataset,
)

sys.dont_write_bytecode = True


def _has_native(*names: str) -> bool:
    try:
        import fullpos._fullpos_rs as rs
    except ImportError:
        return False
    return all(hasattr(rs, name) for name in names)


def _assert_all_attrs_empty(obj: Any, label: str) -> None:
    if is_dataarray(obj):
        assert obj.attrs == {}, (
            f"{label}: expected empty DataArray attrs, got {obj.attrs!r}"
        )
    elif is_dataset(obj):
        assert obj.attrs == {}, (
            f"{label}: expected empty Dataset attrs, got {obj.attrs!r}"
        )
        for k, var in obj.data_vars.items():
            assert var.attrs == {}, (
                f"{label}[{k!r}]: expected empty attrs, got {var.attrs!r}"
            )
    elif isinstance(obj, dict):
        for k, v in obj.items():
            _assert_all_attrs_empty(v, f"{label}[{k!r}]")
    elif isinstance(obj, tuple):
        for i, v in enumerate(obj):
            _assert_all_attrs_empty(v, f"{label}[{i}]")


# ---------------------------------------------------------------------------
# 1. `run_pointwise_slabbed` single-execution-per-chunk & meta= + parity
# ---------------------------------------------------------------------------


@pytest.mark.skipif(
    not _has_native(
        "physics_satur",
        "physics_diagnose_visibility",
        "physics_diagnose_eqsam4clim",
    ),
    reason="compiled pointwise physics bindings not available",
)
def test_run_pointwise_slabbed_single_exec_per_chunk_and_parity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dask = pytest.importorskip("dask")
    import dask.array as da

    calls = 0
    orig_exec = disp_mod._execute_slabbed_arrays

    def _spy_exec(*args: Any, **kwargs: Any) -> Any:
        nonlocal calls
        calls += 1
        return orig_exec(*args, **kwargs)

    monkeypatch.setattr(disp_mod, "_execute_slabbed_arrays", _spy_exec)

    # 1a) diagnose_satur: 1 output, 1 chunk -> 1 call (down from 2), equal_nan=True
    p_np = np.array([[50_000.0, np.nan], [85_000.0, 101_325.0]], dtype=np.float64)
    t_np = np.array([[255.0, 270.0], [285.0, 295.0]], dtype=np.float64)
    p_da = xr.DataArray(p_np, dims=("y", "x"), attrs={"seed": "1"})
    t_da = xr.DataArray(t_np, dims=("y", "x"))
    eager_sat = fp_physics.diagnose_satur(p_da, t_da)

    calls = 0
    lazy_sat = fp_physics.diagnose_satur(
        p_da.chunk({"y": 2, "x": 2}), t_da.chunk({"y": 2, "x": 2})
    )
    assert is_dask_xarray(lazy_sat)
    assert calls == 0, "graph construction must not invoke _execute_slabbed_arrays"
    sat_computed = lazy_sat.compute()
    assert calls == 1
    np.testing.assert_allclose(
        sat_computed.values, eager_sat.values, rtol=1e-12, atol=1e-12, equal_nan=True
    )

    # 1b) diagnose_visibility: 6 outputs, 2 chunks -> 2 calls (down from 18), equal_nan=True
    shp = (4, 3)
    p_vis = xr.DataArray(np.full(shp, 100_000.0, dtype=np.float64), dims=("y", "x"))
    t_vis = xr.DataArray(np.full(shp, 282.0, dtype=np.float64), dims=("y", "x"))
    ql_vis = xr.DataArray(np.full(shp, 1.5e-4, dtype=np.float64), dims=("y", "x"))
    ql_vis.values[0, 1] = np.nan
    zero_vis = xr.DataArray(np.zeros(shp, dtype=np.float64), dims=("y", "x"))
    eager_vis = fp_physics.diagnose_visibility(
        p_vis, t_vis, ql_vis, zero_vis, zero_vis, zero_vis
    )

    calls = 0
    lazy_vis = fp_physics.diagnose_visibility(
        p_vis.chunk({"y": 2, "x": 3}),
        t_vis.chunk({"y": 2, "x": 3}),
        ql_vis.chunk({"y": 2, "x": 3}),
        zero_vis.chunk({"y": 2, "x": 3}),
        zero_vis.chunk({"y": 2, "x": 3}),
        zero_vis.chunk({"y": 2, "x": 3}),
    )
    assert all(is_dask_xarray(v) for v in lazy_vis.values())
    assert calls == 0
    vis_computed = dask.compute(lazy_vis)[0]
    assert calls == 2
    for key, eager_arr in eager_vis.items():
        np.testing.assert_allclose(
            vis_computed[key].values,
            eager_arr.values,
            rtol=1e-12,
            atol=1e-12,
            equal_nan=True,
        )

    # 1c) diagnose_eqsam4clim: 26 outputs, 1 chunk -> 1 call (down from 52), equal_nan=True
    p_eq = xr.DataArray(
        np.array([[95_000.0, 90_000.0]], dtype=np.float64), dims=("y", "x")
    )
    t_eq = xr.DataArray(np.array([[290.0, 285.0]], dtype=np.float64), dims=("y", "x"))
    rh_eq = xr.DataArray(np.array([[0.8, 0.7]], dtype=np.float64), dims=("y", "x"))
    so4_eq = xr.DataArray(np.array([[1e-8, 2e-8]], dtype=np.float64), dims=("y", "x"))
    nh4_eq = xr.DataArray(np.array([[5e-9, 8e-9]], dtype=np.float64), dims=("y", "x"))
    eager_eq = fp_physics.diagnose_eqsam4clim(p_eq, t_eq, rh_eq, nh4=nh4_eq, so4=so4_eq)

    calls = 0
    lazy_eq = fp_physics.diagnose_eqsam4clim(
        p_eq.chunk({"y": 1, "x": 2}),
        t_eq.chunk({"y": 1, "x": 2}),
        rh_eq.chunk({"y": 1, "x": 2}),
        nh4=nh4_eq.chunk({"y": 1, "x": 2}),
        so4=so4_eq.chunk({"y": 1, "x": 2}),
    )
    assert is_dataset(lazy_eq)
    assert all(is_dask_xarray(lazy_eq[k]) for k in lazy_eq.data_vars)
    assert calls == 0
    eq_computed = lazy_eq.compute()
    assert calls == 1
    for key in eager_eq.data_vars:
        np.testing.assert_allclose(
            eq_computed[key].values,
            eager_eq[key].values,
            rtol=1e-12,
            atol=1e-12,
            equal_nan=True,
        )

    # 1d) 0-D scalar Dask input with multi-output run_pointwise_slabbed
    calls = 0
    s0 = da.from_array(np.float64(90_000.0), chunks=())
    s1 = da.from_array(np.float64(280.0), chunks=())
    s2 = da.from_array(np.float64(0.005), chunks=())
    res_0d = disp_mod.run_pointwise_slabbed(
        s0,
        extra_inputs=(s1, s2),
        kernel=lambda a, b, c: (a + b, b - c),
        operator="test_0d",
        history_op="test_0d",
        n_outputs=2,
    )
    assert calls == 0
    out0, out1 = dask.compute(*res_0d)
    assert calls == 1
    assert np.asarray(out0).shape == () and float(out0) == pytest.approx(90_280.0)
    assert np.asarray(out1).shape == () and float(out1) == pytest.approx(279.995)


# ---------------------------------------------------------------------------
# 2. `diagnose_layer_richardson` alignment & lazy PBL `_run_3d_column_op`
# ---------------------------------------------------------------------------


@pytest.mark.skipif(
    not _has_native(
        "physics_diagnose_layer_richardson",
        "physics_diagnose_convective_velocity_scale",
        "physics_diagnose_tofd",
        "physics_diagnose_turbulence_edr",
        "physics_diagnose_cat_ellrod",
        "physics_diagnose_refractivity_ducting",
    ),
    reason="compiled PBL physics bindings not available",
)
def test_layer_richardson_alignment_and_lazy_pbl_3d_ops(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dask = pytest.importorskip("dask")
    import dask.array as da

    def _make_pbl_grid(ny: int, nx: int) -> tuple[xr.DataArray, ...]:
        nlev = 4
        coords = {
            "level": np.arange(nlev, dtype=np.int64),
            "lat": np.linspace(10.0, 20.0, ny),
            "lon": np.linspace(100.0, 120.0, nx),
        }
        z = np.array([2500.0, 1400.0, 600.0, 40.0], dtype=np.float64)[:, None, None]
        u_vals = np.broadcast_to(
            np.linspace(10.0, 4.0, nlev)[:, None, None], (nlev, ny, nx)
        ).copy()
        v_vals = np.broadcast_to(
            np.linspace(2.0, 0.5, nlev)[:, None, None], (nlev, ny, nx)
        ).copy()
        t_vals = (290.0 - 0.0065 * z) + np.arange(ny * nx, dtype=np.float64).reshape(
            1, ny, nx
        ) * 0.8
        q_vals = (0.01 * np.exp(-z / 3000.0)) + np.arange(
            ny * nx, dtype=np.float64
        ).reshape(1, ny, nx) * 2e-4
        geom_vals = np.broadcast_to(z * 9.80665, (nlev, ny, nx)).copy()
        u = xr.DataArray(
            u_vals, dims=("level", "lat", "lon"), coords=coords, attrs={"seed": "u"}
        )
        v = xr.DataArray(v_vals, dims=("level", "lat", "lon"), coords=coords)
        t = xr.DataArray(t_vals, dims=("level", "lat", "lon"), coords=coords)
        q = xr.DataArray(q_vals, dims=("level", "lat", "lon"), coords=coords)
        geom = xr.DataArray(geom_vals, dims=("level", "lat", "lon"), coords=coords)
        return u, v, t, q, geom

    # 2a) Transposed rectangular (2, 3) & square (2, 2) t/q + NumPy fluxes
    for ny, nx in ((2, 3), (2, 2)):
        u, v, t, q, geom = _make_pbl_grid(ny, nx)
        khfl_np = np.full((ny, nx), -0.15, dtype=np.float64)
        kqfl_np = np.full((ny, nx), -3e-5, dtype=np.float64)
        blh_np = np.full((ny, nx), 900.0, dtype=np.float64)

        ref = fp_physics.diagnose_layer_richardson(
            u, v, t, q, geom, khfl=khfl_np, kqfl=kqfl_np, blh=blh_np
        )
        got = fp_physics.diagnose_layer_richardson(
            u,
            v,
            t.transpose("level", "lon", "lat"),
            q.transpose("level", "lon", "lat"),
            geom,
            khfl=khfl_np,
            kqfl=kqfl_np,
            blh=blh_np,
        )
        for key in ("pri", "khvfl", "w_star"):
            assert is_dataarray(got[key])
            assert got[key].dims == ref[key].dims
            np.testing.assert_allclose(
                got[key].values, ref[key].values, rtol=1e-12, atol=1e-12, equal_nan=True
            )

    # 2b) Mismatched khfl coordinates rejected
    u, v, t, q, geom = _make_pbl_grid(2, 3)
    sp_coords_ok = {"lat": u.coords["lat"], "lon": u.coords["lon"]}
    sp_coords_bad = {"lat": np.array([99.0, 88.0]), "lon": u.coords["lon"]}
    khfl_bad = xr.DataArray(
        np.full((2, 3), -0.1), dims=("lat", "lon"), coords=sp_coords_bad
    )
    kqfl_ok = xr.DataArray(
        np.full((2, 3), -3e-5), dims=("lat", "lon"), coords=sp_coords_ok
    )
    blh_ok = xr.DataArray(
        np.full((2, 3), 800.0), dims=("lat", "lon"), coords=sp_coords_ok
    )
    with pytest.raises(ValueError, match="coordinate 'lat' must match"):
        fp_physics.diagnose_layer_richardson(
            u, v, t, q, geom, khfl=khfl_bad, kqfl=kqfl_ok, blh=blh_ok
        )

    # 2c) Lazy Dask execution across ALL 5 `_run_3d_column_op` operators
    native_calls = 0
    orig_load = pbl_mod.load_native_fn

    def _spy_load(name: str) -> Any:
        fn = orig_load(name)
        if name.startswith("physics_"):

            def _wrapped(*args: Any, **kwargs: Any) -> Any:
                nonlocal native_calls
                native_calls += 1
                return fn(*args, **kwargs)

            return _wrapped
        return fn

    monkeypatch.setattr(pbl_mod, "load_native_fn", _spy_load)

    t_nan = t.copy()
    t_nan.values[1, 0, 1] = np.nan
    khfl_ok = xr.DataArray(
        np.full((2, 3), -0.15), dims=("lat", "lon"), coords=sp_coords_ok
    )

    # Eager references
    eager_ri = fp_physics.diagnose_layer_richardson(
        u, v, t_nan, q, geom, khfl=khfl_ok, kqfl=kqfl_ok, blh=blh_ok
    )
    sig2d = xr.DataArray(
        np.full((2, 3), 50.0), dims=("lat", "lon"), coords=sp_coords_ok
    )
    eager_tofd = fp_physics.diagnose_tofd(u, v, geom, sig2d)

    p_3d = xr.DataArray(
        np.broadcast_to(
            np.array([75_000.0, 85_000.0, 93_000.0, 100_000.0])[:, None, None],
            (4, 2, 3),
        ).copy(),
        dims=("level", "lat", "lon"),
        coords=u.coords,
    )
    paph_da = xr.DataArray(
        np.broadcast_to(
            np.linspace(70_000.0, 101_000.0, 5)[:, None, None], (5, 2, 3)
        ).copy(),
        dims=("half_level", "lat", "lon"),
        coords={"half_level": np.arange(5), **sp_coords_ok},
    )
    k_type = xr.DataArray(
        np.ones((2, 3), dtype=np.int32), dims=("lat", "lon"), coords=sp_coords_ok
    )
    eager_edr = fp_physics.diagnose_turbulence_edr(
        u,
        v,
        u * 1e-4,
        v * 1e-4,
        u * 5e-5,
        v * 5e-5,
        xr.full_like(u, 1e-4),
        k_top=1,
        k_type=k_type,
        k_launch=2,
        k_heat_top=1,
        k_heat_bot=2,
        tend_t=t * 1e-5,
        paph=paph_da,
    )
    eager_ellrod = fp_physics.diagnose_cat_ellrod(
        u,
        v,
        t,
        p_3d,
        geom,
        u * 1e-5,
        v * 1e-5,
        u * 1e-5,
        v * 1e-5,
        dtdx=t * 1e-5,
        dtdy=t * 1e-5,
    )
    eager_duct = fp_physics.diagnose_refractivity_ducting(
        t, q, p_3d, geom, return_refractivity=True
    )

    # Chunked inputs
    chk3 = {"level": 2, "lat": 1, "lon": 2}
    chk2 = {"lat": 1, "lon": 2}
    u_d, v_d, t_d, q_d, g_d, p_d = (x.chunk(chk3) for x in (u, v, t_nan, q, geom, p_3d))
    kh_d, kq_d, blh_d, sig_d, kt_d = (
        x.chunk(chk2) for x in (khfl_ok, kqfl_ok, blh_ok, sig2d, k_type)
    )
    ph_d = paph_da.chunk({"half_level": 2, **chk2})

    native_calls = 0
    lazy_ri = fp_physics.diagnose_layer_richardson(
        u_d, v_d, t_d, q_d, g_d, khfl=kh_d, kqfl=kq_d, blh=blh_d
    )
    lazy_tofd = fp_physics.diagnose_tofd(u_d, v_d, g_d, sig_d)
    lazy_tofd_3d_raw = fp_physics.diagnose_tofd(
        u_d.data,
        v_d.data,
        g_d.data,
        da.broadcast_to(sig_d.data[None, :, :], u_d.shape),
        axis=0,
    )
    lazy_edr = fp_physics.diagnose_turbulence_edr(
        u_d,
        v_d,
        u_d * 1e-4,
        v_d * 1e-4,
        u_d * 5e-5,
        v_d * 5e-5,
        xr.full_like(u_d, 1e-4),
        k_top=1,
        k_type=kt_d,
        k_launch=2,
        k_heat_top=1,
        k_heat_bot=2,
        tend_t=t.chunk(chk3) * 1e-5,
        paph=ph_d,
    )
    lazy_ellrod = fp_physics.diagnose_cat_ellrod(
        u_d,
        v_d,
        t.chunk(chk3),
        p_d,
        g_d,
        u_d * 1e-5,
        v_d * 1e-5,
        u_d * 1e-5,
        v_d * 1e-5,
        dtdx=t.chunk(chk3) * 1e-5,
        dtdy=t.chunk(chk3) * 1e-5,
    )
    lazy_duct = fp_physics.diagnose_refractivity_ducting(
        t.chunk(chk3), q_d, p_d, g_d, return_refractivity=True
    )

    assert all(is_dask_xarray(v_out) for v_out in lazy_ri.values())
    assert is_dask_xarray(lazy_tofd)
    assert is_dask_array(lazy_tofd_3d_raw)
    assert all(is_dask_xarray(v_out) for v_out in lazy_edr.values())
    assert all(is_dask_xarray(v_out) for v_out in lazy_ellrod.values())
    assert all(is_dask_xarray(v_out) for v_out in lazy_duct.values())
    assert native_calls == 0, "lazy 3D PBL graphs must not execute before .compute()"

    ri_c, tofd_c, tofd_raw_c, edr_c, ellrod_c, duct_c = dask.compute(
        lazy_ri, lazy_tofd, lazy_tofd_3d_raw, lazy_edr, lazy_ellrod, lazy_duct
    )
    assert native_calls > 0
    for key in eager_ri:
        np.testing.assert_allclose(
            ri_c[key].values,
            eager_ri[key].values,
            rtol=1e-12,
            atol=1e-12,
            equal_nan=True,
        )
    np.testing.assert_allclose(
        tofd_c.values, eager_tofd.values, rtol=1e-12, atol=1e-12, equal_nan=True
    )
    np.testing.assert_allclose(
        tofd_raw_c, eager_tofd.values, rtol=1e-12, atol=1e-12, equal_nan=True
    )
    for key in eager_edr:
        np.testing.assert_allclose(
            edr_c[key].values,
            eager_edr[key].values,
            rtol=1e-12,
            atol=1e-12,
            equal_nan=True,
        )
    for key in eager_ellrod:
        np.testing.assert_allclose(
            ellrod_c[key].values,
            eager_ellrod[key].values,
            rtol=1e-12,
            atol=1e-12,
            equal_nan=True,
        )
    for key in eager_duct:
        np.testing.assert_allclose(
            duct_c[key].values,
            eager_duct[key].values,
            rtol=1e-12,
            atol=1e-12,
            equal_nan=True,
        )


# ---------------------------------------------------------------------------
# 3. Unchecked integer cast validation in `_pack_vertical_2d` & convection
# ---------------------------------------------------------------------------


def test_pack_vertical_2d_and_convective_ascent_validate_integer_cast() -> None:
    for layout in ("lev_col", "col_lev"):
        with pytest.raises(TypeError, match="expected integer values"):
            pbl_mod._pack_vertical_2d(
                np.array([[1.9, 2.1]], dtype=np.float64), 0, np.dtype(np.uint8), layout
            )
        with pytest.raises(TypeError, match="expected integer values"):
            pbl_mod._pack_vertical_2d(
                np.array([[True, False]], dtype=bool), 0, np.dtype(np.uint8), layout
            )
        with pytest.raises(ValueError, match="uint8 values must be in 0..=255"):
            pbl_mod._pack_vertical_2d(
                np.array([[-1, 2]], dtype=np.int64), 0, np.dtype(np.uint8), layout
            )
        with pytest.raises(ValueError, match="uint8 values must be in 0..=255"):
            pbl_mod._pack_vertical_2d(
                np.array([[256, 0]], dtype=np.int64), 0, np.dtype(np.uint8), layout
            )
        with pytest.raises(ValueError, match="int32 values must be in"):
            pbl_mod._pack_vertical_2d(
                np.array([[2**32, 0]], dtype=np.int64), 0, np.dtype(np.int32), layout
            )
        # Non-Rust fallback integer dtype (int16) also validated
        with pytest.raises(TypeError, match="expected integer values"):
            pbl_mod._pack_vertical_2d(
                np.array([[1.5, 2.0]], dtype=np.float64), 0, np.dtype(np.int16), layout
            )
        with pytest.raises(ValueError, match="int16 values must be in"):
            pbl_mod._pack_vertical_2d(
                np.array([[40_000, 0]], dtype=np.int64), 0, np.dtype(np.int16), layout
            )

    if _has_native("physics_diagnose_convective_ascent"):
        nlev, ncol = 4, 2
        f3d = np.ones((nlev, ncol), dtype=np.float64)
        p_h = np.linspace(50_000.0, 100_000.0, nlev + 1)[:, None] * np.ones((1, ncol))
        p = 0.5 * (p_h[:-1] + p_h[1:])
        geom_h = np.linspace(5000.0, 0.0, nlev + 1)[:, None] * np.ones((1, ncol)) * 9.8
        geom = 0.5 * (geom_h[:-1] + geom_h[1:])
        f2d = np.ones((ncol,), dtype=np.float64)
        b2d = np.ones((ncol,), dtype=bool)
        u8_2d = np.ones((ncol,), dtype=np.uint8)
        u32_2d = np.full((ncol,), 2, dtype=np.uint32)

        for bad_klab, exc_t in (
            (np.full((nlev, ncol), 1.9, dtype=np.float64), TypeError),
            (np.full((nlev, ncol), True, dtype=bool), TypeError),
            (np.full((nlev, ncol), -1, dtype=np.int64), ValueError),
        ):
            with pytest.raises(exc_t):
                fp_physics.diagnose_convective_ascent(
                    f3d * 290.0,
                    f3d * 0.01,
                    f3d * 290.0,
                    f3d * 0.01,
                    f3d * 0.01,
                    f3d * 0.0,
                    geom,
                    geom_h,
                    p,
                    p_h,
                    f3d * -0.1,
                    f3d * 290.0,
                    f3d * 0.01,
                    f3d * 0.0,
                    bad_klab,
                    f2d,
                    f2d * 0.05,
                    b2d,
                    u8_2d,
                    u32_2d,
                    u32_2d,
                    axis=0,
                )


# ---------------------------------------------------------------------------
# 4. `keep_attrs=False` honored across all 23 public functions in 6 modules
# ---------------------------------------------------------------------------


@pytest.mark.skipif(
    not _has_native(
        "StreamingPblHeightAccumulator",
        "physics_diagnose_eis",
        "StreamingInversionAccumulator",
        "physics_diagnose_convective_velocity_scale",
        "physics_diagnose_layer_richardson",
        "physics_diagnose_turbulence_edr",
        "physics_diagnose_cat_ellrod",
        "StreamingDuctingAccumulator",
        "physics_diagnose_tofd",
        "StreamingCloudCoverAccumulator",
        "StreamingCloudBaseLevelsAccumulator",
        "physics_diagnose_precip_type",
        "physics_diagnose_visibility",
        "physics_diagnose_visibility_with_aerosol_model",
        "StreamingSeaFogAccumulator",
        "physics_diagnose_icing",
        "physics_diagnose_aerosol_optics_550nm",
        "physics_diagnose_aerosol_lidar_532nm",
        "physics_diagnose_aerosol_gravitational_settling",
        "physics_diagnose_drydep_laminar_resistance",
        "physics_diagnose_gas_dry_deposition_velocity",
        "physics_diagnose_cos_sza",
        "physics_diagnose_hydrometeor_visibility",
    ),
    reason="full native physics suite required for keep_attrs=False sweep",
)
def test_keep_attrs_false_across_all_23_public_functions() -> None:
    tmpl = xr.DataArray(np.ones((2, 2)), dims=("y", "x"), attrs={"seed": "keep_test"})
    assert (
        disp_mod.preserve_coords(
            tmpl, np.ones((2, 2)), keep_attrs=False, attrs={"units": "K"}
        ).attrs
        == {}
    )

    nlev, ny, nx = 4, 2, 2
    dims3 = ("level", "y", "x")
    dims2 = ("y", "x")
    c_sp = {"y": np.arange(ny, dtype=np.float64), "x": np.arange(nx, dtype=np.float64)}
    c3 = {"level": np.arange(nlev, dtype=np.int64), **c_sp}
    seed = {"seed": "drop_me"}

    def _da3(val: Any) -> xr.DataArray:
        arr = np.broadcast_to(np.asarray(val, dtype=np.float64), (nlev, ny, nx)).copy()
        return xr.DataArray(arr, dims=dims3, coords=c3, attrs=dict(seed))

    def _da2(val: Any, dtype: Any = np.float64) -> xr.DataArray:
        arr = np.broadcast_to(np.asarray(val, dtype=dtype), (ny, nx)).copy()
        return xr.DataArray(arr, dims=dims2, coords=c_sp, attrs=dict(seed))

    z = np.array([2500.0, 1400.0, 600.0, 40.0])[:, None, None]
    p3 = _da3(np.array([75_000.0, 85_000.0, 93_000.0, 100_000.0])[:, None, None])
    ph3 = xr.DataArray(
        np.broadcast_to(
            np.array([70_000.0, 80_000.0, 89_000.0, 96_500.0, 101_000.0])[
                :, None, None
            ],
            (nlev + 1, ny, nx),
        ).copy(),
        dims=("half_level", "y", "x"),
        coords={"half_level": np.arange(nlev + 1), **c_sp},
        attrs=dict(seed),
    )
    dp3 = _da3(np.array([10_000.0, 9_000.0, 7_500.0, 4_500.0])[:, None, None])
    dz3 = _da3(np.array([1000.0, 800.0, 500.0, 100.0])[:, None, None])
    geom3 = _da3(z * 9.80665)
    t3 = _da3(290.0 - 0.0065 * z)
    q3 = _da3(0.008 * np.exp(-z / 3000.0))
    u3 = _da3(8.0)
    v3 = _da3(2.0)
    cc3 = _da3(0.4)
    ql3 = _da3(1e-4)
    qi3 = _da3(1e-5)
    qr3 = _da3(1e-5)
    qs3 = _da3(1e-5)
    rh3 = _da3(0.8)

    khfl = _da2(-0.15)
    kqfl = _da2(-3e-5)
    blh = _da2(900.0)
    t2 = _da2(290.0)
    q2 = _da2(0.01)
    p2 = _da2(101_000.0)

    # Module 1: pbl (9 functions)
    _assert_all_attrs_empty(
        pbl_mod.diagnose_pbl_height(u3, v3, t3, q3, geom3, keep_attrs=False),
        "pbl_height",
    )
    _assert_all_attrs_empty(
        pbl_mod.diagnose_eis(
            t2, q2, p2, _da2(275.0), _da2(70_000.0), _da2(30_000.0), keep_attrs=False
        ),
        "eis",
    )
    _assert_all_attrs_empty(
        pbl_mod.diagnose_inversion_strength(t3, q3, p3, geom3, keep_attrs=False),
        "inversion",
    )
    _assert_all_attrs_empty(
        pbl_mod.diagnose_convective_velocity_scale(
            khfl, kqfl, t2, q2, blh, keep_attrs=False
        ),
        "conv_vel",
    )
    _assert_all_attrs_empty(
        pbl_mod.diagnose_layer_richardson(
            u3, v3, t3, q3, geom3, khfl=khfl, kqfl=kqfl, blh=blh, keep_attrs=False
        ),
        "layer_ri",
    )
    _assert_all_attrs_empty(
        pbl_mod.diagnose_turbulence_edr(
            u3,
            v3,
            u3 * 1e-4,
            v3 * 1e-4,
            u3 * 5e-5,
            v3 * 5e-5,
            _da3(1e-4),
            keep_attrs=False,
        ),
        "turb_edr",
    )
    _assert_all_attrs_empty(
        pbl_mod.diagnose_cat_ellrod(
            u3,
            v3,
            t3,
            p3,
            geom3,
            u3 * 1e-5,
            v3 * 1e-5,
            u3 * 1e-5,
            v3 * 1e-5,
            keep_attrs=False,
        ),
        "cat_ellrod",
    )
    _assert_all_attrs_empty(
        pbl_mod.diagnose_refractivity_ducting(t3, q3, p3, geom3, keep_attrs=False),
        "ducting",
    )
    _assert_all_attrs_empty(
        pbl_mod.diagnose_refractivity_ducting(
            t3, q3, p3, geom3, return_refractivity=True, keep_attrs=False
        ),
        "ducting_3d",
    )
    _assert_all_attrs_empty(
        pbl_mod.diagnose_tofd(u3, v3, geom3, _da2(50.0), keep_attrs=False), "tofd"
    )

    # Module 2: clouds_fog (7 functions)
    _assert_all_attrs_empty(
        cf_mod.diagnose_cloud_cover(ph3, cc3, vertical_dim="level", keep_attrs=False),
        "cloud_cover",
    )
    _assert_all_attrs_empty(
        cf_mod.diagnose_cloud_base_and_levels(
            p3, t3, q3, ql3, qi3, cc3, geom3, keep_attrs=False
        ),
        "cloud_base",
    )
    _assert_all_attrs_empty(
        cf_mod.diagnose_precip_type(
            _da2(1e-4),
            _da2(0.0),
            _da2(1e-4),
            _da2(0.0),
            _da2(0.5),
            _da2(275.0),
            keep_attrs=False,
        ),
        "precip_type",
    )
    _assert_all_attrs_empty(
        cf_mod.diagnose_visibility(
            p2, t2, _da2(1e-4), _da2(0.0), _da2(0.0), _da2(0.0), keep_attrs=False
        ),
        "visibility",
    )
    _assert_all_attrs_empty(
        cf_mod.diagnose_visibility_with_aerosol_model(
            p2,
            t2,
            _da2(1e-4),
            _da2(0.0),
            _da2(0.0),
            _da2(0.0),
            _da2(0.8),
            _da2(1e-8),
            keep_attrs=False,
        ),
        "vis_aer",
    )
    _assert_all_attrs_empty(
        cf_mod.diagnose_sea_fog(
            t3, q3, p3, geom3, ql3, qi3, qr3, qs3, cc3, p_half=ph3, keep_attrs=False
        ),
        "sea_fog",
    )
    _assert_all_attrs_empty(
        cf_mod.diagnose_icing(t2 - 20.0, _da2(0.8), keep_attrs=False), "icing"
    )

    # Module 3: aerosol (2 column + 2 emission functions)
    sp = {k: _da3(1e-9) for k in aero_mod.AERO_SPECIES_NAMES}
    _assert_all_attrs_empty(
        aero_mod.diagnose_aerosol_optics_550nm(p3, dp3, t3, q3, keep_attrs=False, **sp),
        "aero_550",
    )
    _assert_all_attrs_empty(
        aero_mod.diagnose_aerosol_lidar_532nm(
            p3, dp3, dz3, t3, rh3, keep_attrs=False, **sp
        ),
        "aero_532",
    )
    _assert_all_attrs_empty(
        aero_mod.diagnose_sea_salt_emission(
            _da2(8.0),
            _da2(0.0),
            _da2(0.0),
            _da2(0.0),
            _da2(290.0),
            _da2(0.8),
            keep_attrs=False,
        ),
        "ss_emis",
    )
    _assert_all_attrs_empty(
        aero_mod.diagnose_dust_emission_potential(
            _da2(0.4),
            _da2(10.0),
            _da2(0.8),
            _da2(0.3),
            _da2(0.05),
            _da2(0.0),
            _da2(0.01),
            _da2(1.2),
            keep_attrs=False,
        ),
        "dd_emis",
    )

    # Module 4: aerosol_deposition (3 pointwise extra_attrs functions)
    _assert_all_attrs_empty(
        dep_mod.diagnose_aerosol_gravitational_settling(
            _da2(1e-6),
            _da2(2.0),
            _da2(1.8e-5),
            _da2(6.6e-8),
            _da2(1500.0),
            keep_attrs=False,
        ),
        "v_grav",
    )
    _assert_all_attrs_empty(
        dep_mod.diagnose_drydep_laminar_resistance(
            _da2(0.35),
            _da2(1.2),
            ts=_da2(290.0),
            pressure=p2,
            molar_mass=_da2(0.048),
            keep_attrs=False,
        ),
        "rb",
    )
    tf = xr.DataArray(
        np.zeros((ny, nx, 8), dtype=np.float64),
        dims=("y", "x", "tile"),
        coords={**c_sp, "tile": np.arange(8)},
        attrs=dict(seed),
    )
    _assert_all_attrs_empty(
        dep_mod.diagnose_gas_dry_deposition_velocity(
            tf,
            _da2(0.5),
            _da2(0.7),
            _da2(0.3),
            _da2(2.0),
            _da2(3.0),
            _da2(1, np.int32),
            _da2(3, np.int32),
            _da2(150.0),
            _da2(200.0),
            _da2(400.0),
            _da2(292.0),
            _da2(450.0),
            _da2(0.02),
            _da2(0.35),
            pressure=p2,
            cos_sza=_da2(0.7),
            keep_attrs=False,
        ),
        "gas_vd",
    )

    # Module 5: radiation_microphysics (1 function)
    _assert_all_attrs_empty(
        fp_physics.diagnose_cos_sza(
            _da2(0.5),
            _da2(0.1),
            sin_decl=0.3,
            cos_decl=0.95,
            solar_time_rad=0.0,
            keep_attrs=False,
        ),
        "cos_sza",
    )

    # Module 6: cloud_optics_mcica (1 function)
    _assert_all_attrs_empty(
        mcica_mod.diagnose_hydrometeor_visibility(
            _da2(1.2), _da2(1e-5), _da2(1e-5), _da2(1e-5), _da2(0.0), keep_attrs=False
        ),
        "mf_vis",
    )

    # Positive control: keep_attrs=True preserves metadata
    vis_kept = cf_mod.diagnose_icing(t2 - 20.0, _da2(0.8), keep_attrs=True)
    assert "units" in vis_kept.attrs and "history" in vis_kept.attrs


# ---------------------------------------------------------------------------
# 5. 1D DataArray `ref_profiles` dim/coord validation & `k_trop` i32 dtype
# ---------------------------------------------------------------------------


@pytest.mark.skipif(
    not _has_native(
        "physics_diagnose_multilayer_edr",
        "physics_diagnose_spectral_gwd",
        "physics_diagnose_eddy_diffusivity",
    ),
    reason="compiled EDR / GWD / eddy diffusivity bindings not available",
)
def test_ref_profiles_1d_dim_coord_validation_and_eddy_ktrop_i32() -> None:
    dask = pytest.importorskip("dask")

    # 5a) diagnose_multilayer_edr: 1D DataArray `pressure` dim & coords
    nlev, ny, nx = 4, 2, 2
    p1d_vals = np.array([25_000.0, 45_000.0, 70_000.0, 95_000.0], dtype=np.float64)
    c3 = {"level": np.arange(nlev), "y": np.arange(ny), "x": np.arange(nx)}
    wnd = xr.DataArray(
        np.full((nlev, ny, nx), 25.0), dims=("level", "y", "x"), coords=c3
    )
    p_ok = xr.DataArray(p1d_vals, dims=("level",), coords={"level": np.arange(nlev)})
    p_wrong_dim = xr.DataArray(
        p1d_vals, dims=("wrong_z",), coords={"wrong_z": np.arange(nlev)}
    )
    p_bad_coord = xr.DataArray(
        p1d_vals, dims=("level",), coords={"level": np.arange(nlev)[::-1]}
    )

    res_edr = fp_physics.diagnose_multilayer_edr(p_ok, wnd=wnd, vertical_dim="level")
    assert "edrdc" in res_edr
    with pytest.raises(ValueError, match="must match vertical dim"):
        fp_physics.diagnose_multilayer_edr(p_wrong_dim, wnd=wnd, vertical_dim="level")
    with pytest.raises(ValueError, match="coordinate 'level' must match"):
        fp_physics.diagnose_multilayer_edr(p_bad_coord, wnd=wnd, vertical_dim="level")

    # 5b) diagnose_spectral_gwd: 1D DataArray stpreh / stphi / sttem dim & coords
    p_h_vals = np.array(
        [100.0, 1000.0, 20_000.0, 60_000.0, 101_325.0], dtype=np.float64
    )
    p_f_vals = 0.5 * (p_h_vals[:-1] + p_h_vals[1:])
    c_sp = {"y": np.arange(ny), "x": np.arange(nx)}
    t3 = xr.DataArray(
        np.full((nlev, ny, nx), 250.0), dims=("level", "y", "x"), coords=c3
    )
    u3 = xr.DataArray(
        np.full((nlev, ny, nx), 12.0), dims=("level", "y", "x"), coords=c3
    )
    v3 = xr.DataArray(np.full((nlev, ny, nx), 3.0), dims=("level", "y", "x"), coords=c3)
    p3 = xr.DataArray(
        np.broadcast_to(p_f_vals[:, None, None], (nlev, ny, nx)).copy(),
        dims=("level", "y", "x"),
        coords=c3,
    )
    ph3 = xr.DataArray(
        np.broadcast_to(p_h_vals[:, None, None], (nlev + 1, ny, nx)).copy(),
        dims=("half_level", "y", "x"),
        coords={"half_level": np.arange(nlev + 1), **c_sp},
    )
    geom3 = xr.DataArray(
        np.broadcast_to(
            np.array([300_000.0, 160_000.0, 50_000.0, 1_000.0])[:, None, None],
            (nlev, ny, nx),
        ).copy(),
        dims=("level", "y", "x"),
        coords=c3,
    )
    lat2 = xr.DataArray(np.full((ny, nx), 0.5), dims=("y", "x"), coords=c_sp)
    gaw2 = xr.DataArray(np.full((ny, nx), 0.01), dims=("y", "x"), coords=c_sp)

    stpreh_ok = xr.DataArray(
        p_h_vals, dims=("half_level",), coords={"half_level": np.arange(nlev + 1)}
    )
    stphi_ok = xr.DataArray(
        geom3.values[:, 0, 0], dims=("level",), coords={"level": np.arange(nlev)}
    )
    sttem_ok = xr.DataArray(
        np.full(nlev, 250.0), dims=("level",), coords={"level": np.arange(nlev)}
    )

    res_gwd = fp_physics.diagnose_spectral_gwd(
        t3,
        u3,
        v3,
        p3,
        ph3,
        geom3,
        lat2,
        gaw2,
        stpreh=stpreh_ok,
        stphi=stphi_ok,
        sttem=sttem_ok,
    )
    assert "tenu" in res_gwd

    with pytest.raises(ValueError, match="must match half-level dim"):
        fp_physics.diagnose_spectral_gwd(
            t3,
            u3,
            v3,
            p3,
            ph3,
            geom3,
            lat2,
            gaw2,
            stpreh=xr.DataArray(p_h_vals, dims=("wrong_h",)),
            stphi=stphi_ok,
            sttem=sttem_ok,
        )
    with pytest.raises(ValueError, match="coordinate 'half_level' must match"):
        fp_physics.diagnose_spectral_gwd(
            t3,
            u3,
            v3,
            p3,
            ph3,
            geom3,
            lat2,
            gaw2,
            stpreh=xr.DataArray(
                p_h_vals,
                dims=("half_level",),
                coords={"half_level": np.arange(nlev + 1)[::-1]},
            ),
            stphi=stphi_ok,
            sttem=sttem_ok,
        )
    with pytest.raises(ValueError, match="must match vertical dim"):
        fp_physics.diagnose_spectral_gwd(
            t3,
            u3,
            v3,
            p3,
            ph3,
            geom3,
            lat2,
            gaw2,
            stpreh=stpreh_ok,
            stphi=xr.DataArray(geom3.values[:, 0, 0], dims=("wrong_v",)),
            sttem=sttem_ok,
        )
    with pytest.raises(ValueError, match="coordinate 'level' must match"):
        fp_physics.diagnose_spectral_gwd(
            t3,
            u3,
            v3,
            p3,
            ph3,
            geom3,
            lat2,
            gaw2,
            stpreh=stpreh_ok,
            stphi=stphi_ok,
            sttem=xr.DataArray(
                np.full(nlev, 250.0),
                dims=("level",),
                coords={"level": np.arange(nlev)[::-1]},
            ),
        )

    # 5c) diagnose_eddy_diffusivity: lazy `k_trop` has exact int32 dtype without double-cast
    nlev_e = 6
    c_e = {"level": np.arange(nlev_e), "y": np.arange(ny), "x": np.arange(nx)}
    ph_e_1d = np.linspace(10_000.0, 101_000.0, nlev_e + 1)
    pf_e_1d = 0.5 * (ph_e_1d[:-1] + ph_e_1d[1:])
    z_e_1d = 7000.0 * np.log(101_000.0 / pf_e_1d)
    zh_e_1d = 7000.0 * np.log(101_000.0 / ph_e_1d)
    t_e = xr.DataArray(
        np.broadcast_to(
            (295.0 - 0.0065 * z_e_1d)[:, None, None], (nlev_e, ny, nx)
        ).copy(),
        dims=("level", "y", "x"),
        coords=c_e,
    )
    q_e = xr.DataArray(
        np.full((nlev_e, ny, nx), 0.004), dims=("level", "y", "x"), coords=c_e
    )
    u_e = xr.DataArray(
        np.full((nlev_e, ny, nx), 8.0), dims=("level", "y", "x"), coords=c_e
    )
    v_e = xr.DataArray(
        np.full((nlev_e, ny, nx), 2.0), dims=("level", "y", "x"), coords=c_e
    )
    pf_e = xr.DataArray(
        np.broadcast_to(pf_e_1d[:, None, None], (nlev_e, ny, nx)).copy(),
        dims=("level", "y", "x"),
        coords=c_e,
    )
    gf_e = xr.DataArray(
        np.broadcast_to((z_e_1d * 9.80665)[:, None, None], (nlev_e, ny, nx)).copy(),
        dims=("level", "y", "x"),
        coords=c_e,
    )
    cpt_e = gf_e + 1004.7 * t_e
    ph_e = xr.DataArray(
        np.broadcast_to(ph_e_1d[:, None, None], (nlev_e + 1, ny, nx)).copy(),
        dims=("half_level", "y", "x"),
        coords={"half_level": np.arange(nlev_e + 1), **c_sp},
    )
    gh_e = xr.DataArray(
        np.broadcast_to(
            (zh_e_1d * 9.80665)[:, None, None], (nlev_e + 1, ny, nx)
        ).copy(),
        dims=("half_level", "y", "x"),
        coords={"half_level": np.arange(nlev_e + 1), **c_sp},
    )
    sfc_e = lambda val: xr.DataArray(
        np.full((ny, nx), val, dtype=np.float64), dims=("y", "x"), coords=c_sp
    )  # noqa: E731

    eager_eddy = eddy_mod.diagnose_eddy_diffusivity(
        u_e,
        v_e,
        t_e,
        q_e,
        pf_e,
        gf_e,
        cpt_e,
        ph_e,
        gh_e,
        sfc_e(0.05),
        sfc_e(0.1),
        sfc_e(-0.05),
        sfc_e(-1e-5),
        sfc_e(-0.05),
    )
    lazy_eddy = eddy_mod.diagnose_eddy_diffusivity(
        u_e.chunk({"level": 3, "y": 1}),
        v_e,
        t_e,
        q_e,
        pf_e,
        gf_e,
        cpt_e,
        ph_e,
        gh_e,
        sfc_e(0.05),
        sfc_e(0.1),
        sfc_e(-0.05),
        sfc_e(-1e-5),
        sfc_e(-0.05),
    )
    assert is_dask_xarray(lazy_eddy["k_trop"])
    assert lazy_eddy["k_trop"].dtype == np.int32
    computed_eddy = dask.compute(lazy_eddy)[0]
    assert computed_eddy["k_trop"].dtype == np.int32
    np.testing.assert_array_equal(
        computed_eddy["k_trop"].values, eager_eddy["k_trop"].values
    )
    for k in ("km", "kh", "cfm", "cfh"):
        np.testing.assert_allclose(
            computed_eddy[k].values,
            eager_eddy[k].values,
            rtol=1e-12,
            atol=1e-12,
            equal_nan=True,
        )
