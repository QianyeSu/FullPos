"""Regression tests for physics Python wrapper alignment, dispatch, and Dask contracts."""

from __future__ import annotations

import importlib.util
from typing import Any

import numpy as np
import pytest
import xarray as xr

import fullpos
import fullpos._physics._dispatch as disp_mod
import fullpos._physics.aerosol as aero_mod
import fullpos._physics.cloud_optics_mcica as mcica_mod
import fullpos._physics.pbl as pbl_mod
import fullpos.physics as fp_physics
from fullpos._resource_budget import PlannerPolicy, ResourceBudget, resource_budget
from fullpos._xarray_compat import is_dask_array, is_dataarray

HAS_DASK = importlib.util.find_spec("dask") is not None


def _has_native(*names: str) -> bool:
    try:
        import fullpos._fullpos_rs as rs
    except ImportError:
        return False
    return all(hasattr(rs, name) for name in names)


def _cloud_cover_inputs(
    nlev: int = 4, ny: int = 2, nx: int = 3
) -> tuple[xr.DataArray, xr.DataArray]:
    ph_1d = np.linspace(5_000.0, 101_325.0, nlev + 1, dtype=np.float64)
    ph_3d = np.broadcast_to(ph_1d[:, None, None], (nlev + 1, ny, nx)).copy()
    cc_3d = np.linspace(0.05, 0.85, nlev * ny * nx, dtype=np.float64).reshape(
        (nlev, ny, nx)
    )
    coords_sp = {
        "y": np.arange(ny, dtype=np.float64) * 10.0,
        "x": np.arange(nx, dtype=np.float64) * 20.0,
        "lat2d": (("y", "x"), np.arange(ny * nx, dtype=np.float64).reshape((ny, nx))),
    }
    ph_da = xr.DataArray(
        ph_3d,
        dims=("half_level", "y", "x"),
        coords={"half_level": np.arange(nlev + 1), **coords_sp},
        attrs={"source": "unit_test", "history": "seed_ph"},
    )
    cc_da = xr.DataArray(
        cc_3d,
        dims=("level", "y", "x"),
        coords={"level": np.arange(nlev), **coords_sp},
        attrs={"units": "1"},
    )
    return ph_da, cc_da


def _pbl_3d_inputs(
    nlev: int = 4, ny: int = 4, nx: int = 3
) -> tuple[xr.DataArray, xr.DataArray, xr.DataArray, xr.DataArray, xr.DataArray]:
    rng = np.random.default_rng(11)
    z_m = np.linspace(2500.0, 50.0, nlev, dtype=np.float64)
    coords = {
        "level": np.arange(nlev),
        "y": np.arange(ny, dtype=np.float64),
        "x": np.arange(nx, dtype=np.float64),
        "lat2d": (("y", "x"), np.arange(ny * nx, dtype=np.float64).reshape((ny, nx))),
    }
    dims = ("level", "y", "x")
    u = xr.DataArray(8.0 + rng.random((nlev, ny, nx)), dims=dims, coords=coords)
    v = xr.DataArray(2.0 + rng.random((nlev, ny, nx)), dims=dims, coords=coords)
    t = xr.DataArray(
        (290.0 - 0.0065 * z_m)[:, None, None] + 0.2 * rng.random((nlev, ny, nx)),
        dims=dims,
        coords=coords,
    )
    q = xr.DataArray(0.008 * np.ones((nlev, ny, nx)), dims=dims, coords=coords)
    geom = xr.DataArray(
        np.broadcast_to((z_m * 9.80665)[:, None, None], (nlev, ny, nx)).copy(),
        dims=dims,
        coords=coords,
    )
    return u, v, t, q, geom


def _aerosol_inputs(
    nlev: int = 4, ny: int = 4, nx: int = 3
) -> tuple[
    xr.DataArray, xr.DataArray, xr.DataArray, xr.DataArray, dict[str, xr.DataArray]
]:
    shape = (nlev, ny, nx)
    coords = {"level": np.arange(nlev), "y": np.arange(ny), "x": np.arange(nx)}
    dims = ("level", "y", "x")
    p_1d = np.linspace(20_000.0, 100_000.0, nlev, dtype=np.float64)
    p = xr.DataArray(
        np.broadcast_to(p_1d[:, None, None], shape).copy(), dims=dims, coords=coords
    )
    dp = xr.DataArray(
        np.full(shape, 5_000.0, dtype=np.float64), dims=dims, coords=coords
    )
    t = xr.DataArray(np.full(shape, 282.0, dtype=np.float64), dims=dims, coords=coords)
    q = xr.DataArray(np.full(shape, 0.007, dtype=np.float64), dims=dims, coords=coords)
    species = {
        name: xr.DataArray(
            np.full(shape, 1e-8, dtype=np.float64), dims=dims, coords=coords
        )
        for name in aero_mod.AERO_SPECIES_NAMES
    }
    return p, dp, t, q, species


def _mcica_inputs(
    nlev: int = 4, ny: int = 4, nx: int = 3
) -> tuple[list[xr.DataArray], xr.DataArray, xr.DataArray]:
    shape = (nlev, ny, nx)
    coords = {"level": np.arange(nlev), "y": np.arange(ny), "x": np.arange(nx)}
    dims = ("level", "y", "x")
    p_1d = np.linspace(25_000.0, 95_000.0, nlev, dtype=np.float64)
    pnua = xr.DataArray(np.full(shape, 0.6, dtype=np.float64), dims=dims, coords=coords)
    pliq = xr.DataArray(
        np.full(shape, 2e-4, dtype=np.float64), dims=dims, coords=coords
    )
    pice = xr.DataArray(
        np.full(shape, 5e-5, dtype=np.float64), dims=dims, coords=coords
    )
    psnow = xr.DataArray(
        np.full(shape, 1e-5, dtype=np.float64), dims=dims, coords=coords
    )
    rlc_cf = xr.DataArray(
        np.full(shape, 1.0, dtype=np.float64), dims=dims, coords=coords
    )
    rlc_cw = xr.DataArray(
        np.full(shape, 0.3, dtype=np.float64), dims=dims, coords=coords
    )
    sigma = xr.DataArray(
        np.full(shape, 0.5, dtype=np.float64), dims=dims, coords=coords
    )
    pt = xr.DataArray(np.full(shape, 272.0, dtype=np.float64), dims=dims, coords=coords)
    pap = xr.DataArray(
        np.broadcast_to(p_1d[:, None, None], shape).copy(), dims=dims, coords=coords
    )
    sp_coords = {"y": coords["y"], "x": coords["x"]}
    pglat = xr.DataArray(
        np.full((ny, nx), 0.3, dtype=np.float64), dims=("y", "x"), coords=sp_coords
    )
    pglon = xr.DataArray(
        np.full((ny, nx), 1.1, dtype=np.float64), dims=("y", "x"), coords=sp_coords
    )
    return (
        [pnua, pliq, pice, psnow, rlc_cf, rlc_cw, pglat, pglon, sigma, pt, pap],
        pglat,
        pglon,
    )


@pytest.mark.skipif(
    not _has_native(
        "StreamingCloudCoverAccumulator",
        "StreamingPblHeightAccumulator",
        "physics_diagnose_layer_richardson",
        "physics_diagnose_aerosol_optics_550nm",
        "physics_diagnose_mcica_clouds",
    ),
    reason="compiled fullpos._fullpos_rs physics bindings not available",
)
def test_equal_product_shape_and_2d_coord_mismatch_parity() -> None:
    ph_da, cc_da = _cloud_cover_inputs(nlev=4, ny=2, nx=3)
    ph_bad = xr.DataArray(
        np.linspace(5_000.0, 101_325.0, 5 * 3 * 2, dtype=np.float64).reshape((5, 3, 2)),
        dims=("half_level", "y", "x"),
    )
    for kw in ({"auto_stream": False}, {"chunks": {"y": 1}, "auto_stream": False}):
        with pytest.raises(ValueError, match="does not match"):
            fp_physics.diagnose_cloud_cover(ph_bad, cc_da, vertical_dim="level", **kw)

    # Mismatched spatial coordinates on p_half fail identically across modes
    ph_bad_coord = ph_da.assign_coords(
        lat2d=(("y", "x"), np.zeros((2, 3), dtype=np.float64))
    )
    for kw in ({"auto_stream": False}, {"chunks": {"y": 1}, "auto_stream": False}):
        with pytest.raises(ValueError, match="coordinate 'lat2d' must match"):
            fp_physics.diagnose_cloud_cover(
                ph_bad_coord, cc_da, vertical_dim="level", **kw
            )

    # Pointwise slabbed: (2, 3) vs (3, 2) fails identically in monolithic, slabbed, and Dask
    a_da = xr.DataArray(np.ones((2, 3), dtype=np.float64), dims=("y", "x"))
    b_bad = xr.DataArray(np.ones((3, 2), dtype=np.float64), dims=("y", "x"))
    with pytest.raises(ValueError, match="does not match"):
        disp_mod.run_pointwise_slabbed(
            a_da,
            extra_inputs=(b_bad,),
            kernel=lambda x, y: x + y,
            operator="t",
            history_op="t",
        )
    with pytest.raises(ValueError, match="does not match"):
        disp_mod.run_pointwise_slabbed(
            a_da,
            extra_inputs=(b_bad,),
            kernel=lambda x, y: x + y,
            operator="t",
            history_op="t",
            chunks={"y": 1},
        )
    if HAS_DASK:
        with pytest.raises(ValueError, match="does not match"):
            disp_mod.run_pointwise_slabbed(
                a_da.chunk({"y": 1}),
                extra_inputs=(b_bad.chunk({"y": 1}),),
                kernel=lambda x, y: x + y,
                operator="t",
                history_op="t",
            )

    # PBL 3D & 2D surface alignment: (2, 3) vs (3, 2) and mismatched 2D coordinates
    u, v, t, q, geom = _pbl_3d_inputs(nlev=4, ny=2, nx=3)
    v_bad = xr.DataArray(np.ones((4, 3, 2), dtype=np.float64), dims=("level", "y", "x"))
    khfl_bad_shape = xr.DataArray(
        np.full((3, 2), -0.1, dtype=np.float64), dims=("y", "x")
    )
    khfl_bad_coord = xr.DataArray(
        np.full((2, 3), -0.1, dtype=np.float64),
        dims=("y", "x"),
        coords={
            "y": u.coords["y"],
            "x": u.coords["x"],
            "lat2d": (("y", "x"), np.zeros((2, 3))),
        },
    )
    kqfl_ok = xr.DataArray(np.full((2, 3), -1e-5, dtype=np.float64), dims=("y", "x"))
    for kw in ({"auto_stream": False}, {"chunks": {"y": 1}, "auto_stream": False}):
        with pytest.raises(ValueError, match="does not match"):
            fp_physics.diagnose_pbl_height(u, v_bad, t, q, geom, **kw)
        with pytest.raises(ValueError, match="does not match"):
            fp_physics.diagnose_pbl_height(
                u, v, t, q, geom, khfl=khfl_bad_shape, kqfl=kqfl_ok, **kw
            )
        with pytest.raises(ValueError, match="coordinate 'lat2d' must match"):
            fp_physics.diagnose_pbl_height(
                u, v, t, q, geom, khfl=khfl_bad_coord, kqfl=kqfl_ok, **kw
            )

    # Transposed matching 2D surface input with matching 2D coords succeeds and matches
    khfl_ref = xr.DataArray(
        np.linspace(-0.2, -0.05, 6, dtype=np.float64).reshape((2, 3)),
        dims=("y", "x"),
        coords={"y": u.coords["y"], "x": u.coords["x"], "lat2d": u.coords["lat2d"]},
    )
    khfl_tr = khfl_ref.transpose("x", "y")
    pbl_ref = fp_physics.diagnose_pbl_height(
        u, v, t, q, geom, khfl=khfl_ref, kqfl=kqfl_ok, auto_stream=False
    )
    pbl_tr = fp_physics.diagnose_pbl_height(
        u, v, t, q, geom, khfl=khfl_tr, kqfl=kqfl_ok, chunks={"y": 1}
    )
    for key in pbl_ref:
        np.testing.assert_allclose(
            np.asarray(pbl_tr[key]),
            np.asarray(pbl_ref[key]),
            rtol=1e-12,
            atol=1e-12,
            equal_nan=True,
        )

    # Aerosol & McICA: (2, 3) vs (3, 2) fails across monolithic, slabbed, and Dask
    p, dp, ta, qa, sp = _aerosol_inputs(nlev=4, ny=2, nx=3)
    t_bad = xr.DataArray(np.full((4, 3, 2), 280.0), dims=("level", "y", "x"))
    with pytest.raises(ValueError, match="does not match"):
        fp_physics.diagnose_aerosol_optics_550nm(p, dp, t_bad, qa, **sp)
    with pytest.raises(ValueError, match="does not match"):
        fp_physics.diagnose_aerosol_optics_550nm(
            p, dp, t_bad, qa, chunks={"y": 1}, **sp
        )
    if HAS_DASK:
        with pytest.raises(ValueError, match="does not match"):
            fp_physics.diagnose_aerosol_optics_550nm(
                p.chunk({"y": 1}),
                dp.chunk({"y": 1}),
                t_bad.chunk({"y": 1}),
                qa.chunk({"y": 1}),
                **sp,
            )

    mc_args, _, _ = _mcica_inputs(nlev=4, ny=2, nx=3)
    mc_bad = list(mc_args)
    mc_bad[6] = khfl_bad_shape  # pglat (3, 2) vs (2, 3)
    with pytest.raises(ValueError, match="does not match"):
        fp_physics.diagnose_mcica_clouds(*mc_bad, nx_loc=4)
    with pytest.raises(ValueError, match="does not match"):
        fp_physics.diagnose_mcica_clouds(*mc_bad, nx_loc=4, chunks={"y": 1})
    if HAS_DASK:
        mc_dask = [a.chunk({"y": 1}) for a in mc_bad]
        with pytest.raises(ValueError, match="does not match"):
            fp_physics.diagnose_mcica_clouds(*mc_dask, nx_loc=4)


@pytest.mark.skipif(
    not _has_native("StreamingCloudCoverAccumulator", "StreamingSeaFogAccumulator"),
    reason="compiled fullpos._fullpos_rs cloud/fog bindings not available",
)
def test_1d_phalf_dataarray_broadcast_parity() -> None:
    ph_da, cc_da = _cloud_cover_inputs(nlev=4, ny=2, nx=3)
    ph_1d = xr.DataArray(
        ph_da.values[:, 0, 0].copy(),
        dims=("half_level",),
        coords={"half_level": ph_da.coords["half_level"]},
    )
    ref = fp_physics.diagnose_cloud_cover(
        ph_da, cc_da, vertical_dim="level", auto_stream=False
    )
    got_mono = fp_physics.diagnose_cloud_cover(
        ph_1d, cc_da, vertical_dim="level", auto_stream=False
    )
    got_slab = fp_physics.diagnose_cloud_cover(
        ph_1d, cc_da, vertical_dim="level", chunks={"y": 1}, auto_stream=True
    )
    for got in (got_mono, got_slab):
        for key in ref:
            np.testing.assert_allclose(
                np.asarray(got[key]),
                np.asarray(ref[key]),
                rtol=1e-12,
                atol=1e-12,
                equal_nan=True,
            )

    if HAS_DASK:
        got_dask = fp_physics.diagnose_cloud_cover(
            ph_1d, cc_da.chunk({"y": 1}), vertical_dim="level", auto_stream=True
        )
        for key in ref:
            np.testing.assert_allclose(
                np.asarray(got_dask[key]),
                np.asarray(ref[key]),
                rtol=1e-12,
                atol=1e-12,
                equal_nan=True,
            )

    # Also check sea_fog with 1D p_half DataArray and leading-spatial chunks
    nlev, ny, nx = 4, 2, 3
    shp = (nlev, ny, nx)
    coords = cc_da.coords
    dims = ("level", "y", "x")
    t_da = xr.DataArray(np.full(shp, 280.0), dims=dims, coords=coords)
    q_da = xr.DataArray(np.full(shp, 0.008), dims=dims, coords=coords)
    p_da = xr.DataArray(
        0.5 * (ph_da.values[:-1] + ph_da.values[1:]), dims=dims, coords=coords
    )
    z_da = xr.DataArray(
        np.broadcast_to(np.linspace(2000.0, 20.0, nlev)[:, None, None], shp).copy(),
        dims=dims,
        coords=coords,
    )
    ql_da = xr.DataArray(np.full(shp, 1e-4), dims=dims, coords=coords)
    qi_da = xr.DataArray(np.zeros(shp), dims=dims, coords=coords)
    qr_da = xr.DataArray(np.zeros(shp), dims=dims, coords=coords)
    qs_da = xr.DataArray(np.zeros(shp), dims=dims, coords=coords)
    sf_ref = fp_physics.diagnose_sea_fog(
        t_da,
        q_da,
        p_da,
        z_da,
        ql_da,
        qi_da,
        qr_da,
        qs_da,
        cc_da,
        p_half=ph_da,
        auto_stream=False,
    )
    sf_1d = fp_physics.diagnose_sea_fog(
        t_da,
        q_da,
        p_da,
        z_da,
        ql_da,
        qi_da,
        qr_da,
        qs_da,
        cc_da,
        p_half=ph_1d,
        chunks={"y": 1},
    )
    for key in sf_ref:
        np.testing.assert_allclose(
            np.asarray(sf_1d[key]),
            np.asarray(sf_ref[key]),
            rtol=1e-12,
            atol=1e-12,
            equal_nan=True,
        )


@pytest.mark.skipif(
    not _has_native(
        "physics_diagnose_layer_richardson",
        "physics_diagnose_aerosol_optics_550nm",
        "physics_diagnose_mcica_clouds",
    ),
    reason="compiled fullpos._fullpos_rs physics bindings not available",
)
def test_integer_chunks_and_tight_budget_dispatch_observability(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1) PBL (_run_3d_column_op)
    u, v, t, q, geom = _pbl_3d_inputs(nlev=4, ny=4, nx=3)
    pbl_calls: list[int] = []
    orig_pbl_load = pbl_mod.load_native_fn

    def spy_pbl_load(name: str) -> Any:
        fn = orig_pbl_load(name)
        if name == "physics_diagnose_layer_richardson":

            def _wrapped(*args: Any, **kwargs: Any) -> Any:
                pbl_calls.append(args[0].shape[1])
                return fn(*args, **kwargs)

            return _wrapped
        return fn

    monkeypatch.setattr(pbl_mod, "load_native_fn", spy_pbl_load)

    ref_da = fp_physics.diagnose_layer_richardson(
        u, v, t, q, geom, vertical_dim="level"
    )
    pbl_calls.clear()
    got_da_int = fp_physics.diagnose_layer_richardson(
        u, v, t, q, geom, vertical_dim="level", chunks=2
    )
    assert pbl_calls == [6, 6]
    np.testing.assert_allclose(
        np.asarray(got_da_int),
        np.asarray(ref_da),
        rtol=1e-12,
        atol=1e-12,
        equal_nan=True,
    )

    pbl_calls.clear()
    got_np_int = fp_physics.diagnose_layer_richardson(
        u.values, v.values, t.values, q.values, geom.values, axis=0, chunks=2
    )
    assert pbl_calls == [6, 6]
    np.testing.assert_allclose(
        got_np_int, ref_da.values, rtol=1e-12, atol=1e-12, equal_nan=True
    )

    pbl_calls.clear()
    with resource_budget(max_mem=256):
        got_np_budget = fp_physics.diagnose_layer_richardson(
            u.values, v.values, t.values, q.values, geom.values, axis=0
        )
    assert len(pbl_calls) > 1
    np.testing.assert_allclose(
        got_np_budget, ref_da.values, rtol=1e-12, atol=1e-12, equal_nan=True
    )

    # 2) Aerosol (_run_aerosol_column_op)
    p, dp, ta, qa, sp = _aerosol_inputs(nlev=4, ny=4, nx=3)
    sp_np = {k: arr.values for k, arr in sp.items()}
    aero_calls: list[int] = []
    orig_aero_load = aero_mod.load_native_fn

    def spy_aero_load(name: str) -> Any:
        fn = orig_aero_load(name)
        if name == "physics_diagnose_aerosol_optics_550nm":

            def _wrapped(*args: Any, **kwargs: Any) -> Any:
                aero_calls.append(args[0].shape[1])
                return fn(*args, **kwargs)

            return _wrapped
        return fn

    monkeypatch.setattr(aero_mod, "load_native_fn", spy_aero_load)

    aero_ref = fp_physics.diagnose_aerosol_optics_550nm(
        p, dp, ta, qa, vertical_dim="level", **sp
    )
    aero_calls.clear()
    aero_da_int = fp_physics.diagnose_aerosol_optics_550nm(
        p, dp, ta, qa, vertical_dim="level", chunks=2, **sp
    )
    assert aero_calls == [6, 6]

    aero_calls.clear()
    aero_np_int = fp_physics.diagnose_aerosol_optics_550nm(
        p.values, dp.values, ta.values, qa.values, axis=0, chunks=2, **sp_np
    )
    assert aero_calls == [6, 6]

    aero_calls.clear()
    aero_np_budget = fp_physics.diagnose_aerosol_optics_550nm(
        p.values,
        dp.values,
        ta.values,
        qa.values,
        axis=0,
        budget=ResourceBudget(max_mem=256),
        policy=PlannerPolicy(slab_min_chunk_bytes=128, slab_target_bytes=256),
        **sp_np,
    )
    assert len(aero_calls) > 1
    for key in aero_ref:
        np.testing.assert_allclose(
            np.asarray(aero_da_int[key]),
            np.asarray(aero_ref[key]),
            rtol=1e-12,
            atol=1e-12,
            equal_nan=True,
        )
        np.testing.assert_allclose(
            aero_np_int[key],
            aero_ref[key].values,
            rtol=1e-12,
            atol=1e-12,
            equal_nan=True,
        )
        np.testing.assert_allclose(
            aero_np_budget[key],
            aero_ref[key].values,
            rtol=1e-12,
            atol=1e-12,
            equal_nan=True,
        )

    # 3) McICA (_run_mcica_op)
    mc_args, _, _ = _mcica_inputs(nlev=4, ny=4, nx=3)
    mc_np = [a.values for a in mc_args]
    mc_calls: list[int] = []
    orig_mc_load = mcica_mod.load_native_fn

    def spy_mc_load(name: str) -> Any:
        fn = orig_mc_load(name)
        if name == "physics_diagnose_mcica_clouds":

            def _wrapped(*args: Any, **kwargs: Any) -> Any:
                mc_calls.append(args[0].shape[1])
                return fn(*args, **kwargs)

            return _wrapped
        return fn

    monkeypatch.setattr(mcica_mod, "load_native_fn", spy_mc_load)
    mc_const = mcica_mod.McicaConstants()
    mc_ref = fp_physics.diagnose_mcica_clouds(
        *mc_args, nx_loc=4, mcica_constants=mc_const, vertical_dim="level"
    )

    mc_calls.clear()
    mc_da_int = fp_physics.diagnose_mcica_clouds(
        *mc_args, nx_loc=4, mcica_constants=mc_const, vertical_dim="level", chunks=2
    )
    assert mc_calls == [6, 6]

    mc_calls.clear()
    mc_np_int = fp_physics.diagnose_mcica_clouds(
        *mc_np, nx_loc=4, mcica_constants=mc_const, axis=0, chunks=2
    )
    assert mc_calls == [6, 6]

    mc_calls.clear()
    mc_np_budget = fp_physics.diagnose_mcica_clouds(
        *mc_np,
        nx_loc=4,
        mcica_constants=mc_const,
        axis=0,
        max_mem=256,
        policy=PlannerPolicy(slab_min_chunk_bytes=128, slab_target_bytes=256),
    )
    assert len(mc_calls) > 1
    for key in mc_ref:
        np.testing.assert_allclose(
            np.asarray(mc_da_int[key]),
            np.asarray(mc_ref[key]),
            rtol=1e-12,
            atol=1e-12,
            equal_nan=True,
        )
        np.testing.assert_allclose(
            mc_np_int[key], mc_ref[key].values, rtol=1e-12, atol=1e-12, equal_nan=True
        )
        np.testing.assert_allclose(
            mc_np_budget[key],
            mc_ref[key].values,
            rtol=1e-12,
            atol=1e-12,
            equal_nan=True,
        )


@pytest.mark.skipif(
    not _has_native(
        "physics_diagnose_layer_richardson",
        "physics_diagnose_convective_velocity_scale",
    ),
    reason="compiled fullpos._fullpos_rs PBL bindings not available",
)
def test_layer_richardson_strips_vdim_chunks_and_slices_numpy_v_axis(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fullpos.register_xarray_accessor()
    u, v, t, q, geom = _pbl_3d_inputs(nlev=4, ny=3, nx=2)
    # Non-trailing vertical axis (level, y, x) with v_axis=0
    sp_coords = {"y": u.coords["y"], "x": u.coords["x"]}
    khfl = xr.DataArray(
        np.full((3, 2), -0.15, dtype=np.float64), dims=("y", "x"), coords=sp_coords
    )
    kqfl = xr.DataArray(
        np.full((3, 2), -1e-5, dtype=np.float64), dims=("y", "x"), coords=sp_coords
    )
    blh = xr.DataArray(
        np.full((3, 2), 900.0, dtype=np.float64), dims=("y", "x"), coords=sp_coords
    )

    ref = u.fp.diagnose_layer_richardson(v, t, q, geom, khfl=khfl, kqfl=kqfl, blh=blh)

    child_calls: list[dict[str, Any]] = []
    orig_child = pbl_mod.diagnose_convective_velocity_scale

    def spy_child(*args: Any, **kwargs: Any) -> Any:
        child_calls.append(
            {
                "t_bot_shape": tuple(np.asarray(args[2]).shape),
                "q_bot_shape": tuple(np.asarray(args[3]).shape),
                "chunks": kwargs.get("chunks"),
            }
        )
        return orig_child(*args, **kwargs)

    monkeypatch.setattr(pbl_mod, "diagnose_convective_velocity_scale", spy_child)

    # 1) chunks={"level": 2} strips "level" -> child receives chunks=None
    res_vonly = u.fp.diagnose_layer_richardson(
        v, t, q, geom, khfl=khfl, kqfl=kqfl, blh=blh, chunks={"level": 2}
    )
    assert child_calls[-1]["chunks"] is None
    assert child_calls[-1]["t_bot_shape"] == (3, 2)

    # 2) chunks={"level": 2, "y": 1} strips "level" -> child receives {"y": 1}
    #    AND NumPy t / q sliced along u's resolved v_axis=0 (not hardcoded axis=-1!)
    res_mixed = u.fp.diagnose_layer_richardson(
        v,
        t.values,
        q.values,
        geom,
        khfl=khfl,
        kqfl=kqfl,
        blh=blh,
        chunks={"level": 2, "y": 1},
    )
    assert child_calls[-1]["chunks"] == {"y": 1}
    assert child_calls[-1]["t_bot_shape"] == (3, 2)
    assert child_calls[-1]["q_bot_shape"] == (3, 2)

    # 3) All-NumPy child inputs (t, q, khfl, kqfl, blh) with chunks={"level": 2, "y": 1}
    #    translates mapped leading spatial dim "y" to int 1 (not Mapping -> TypeError!)
    res_all_np_child = u.fp.diagnose_layer_richardson(
        v,
        t.values,
        q.values,
        geom,
        khfl=khfl.values,
        kqfl=kqfl.values,
        blh=blh.values,
        chunks={"level": 2, "y": 1},
    )
    assert child_calls[-1]["chunks"] == 1
    assert child_calls[-1]["t_bot_shape"] == (3, 2)
    assert child_calls[-1]["q_bot_shape"] == (3, 2)

    for got in (res_vonly, res_mixed, res_all_np_child):
        assert set(got) == set(ref)
        for key in ref:
            np.testing.assert_allclose(
                np.asarray(got[key]),
                np.asarray(ref[key]),
                rtol=1e-12,
                atol=1e-12,
                equal_nan=True,
            )


def test_cat_ellrod_rejects_partial_gwd_tuple_standalone_and_accessors() -> None:
    fullpos.register_xarray_accessor()
    nlev, ny, nx = 3, 2, 2
    dims3 = ("level", "y", "x")
    dims2 = ("y", "x")
    arr3 = xr.DataArray(np.ones((nlev, ny, nx), dtype=np.float64), dims=dims3)
    arr2 = xr.DataArray(np.ones((ny, nx), dtype=np.float64), dims=dims2)

    for gwd_kw in (
        {"orog": arr2},
        {"orog_std": arr2},
        {"uv_low": arr2},
        {"orog": arr2, "orog_std": arr2},
        {"orog": arr2, "uv_low": arr2},
        {"orog_std": arr2, "uv_low": arr2},
    ):
        with pytest.raises(ValueError, match="orog, orog_std, and uv_low"):
            fp_physics.diagnose_cat_ellrod(
                arr3.values,
                arr3.values,
                arr3.values,
                arr3.values,
                arr3.values,
                arr3.values,
                arr3.values,
                arr3.values,
                arr3.values,
                dtdx=arr3.values,
                dtdy=arr3.values,
                **{k: v.values for k, v in gwd_kw.items()},
            )
        with pytest.raises(ValueError, match="orog, orog_std, and uv_low"):
            arr3.fp.diagnose_cat_ellrod(
                arr3,
                arr3,
                arr3,
                arr3,
                arr3,
                arr3,
                arr3,
                arr3,
                dtdx=arr3,
                dtdy=arr3,
                **gwd_kw,
            )

    ds = xr.Dataset(
        {
            "u": arr3,
            "v": arr3,
            "t": arr3,
            "p": arr3,
            "geom": arr3,
            "dudx": arr3,
            "dvdx": arr3,
            "vor": arr3,
            "div": arr3,
            "dtdx": arr3,
            "dtdy": arr3,
            "orog": arr2,
            "orog_std": arr2,
        }
    )
    with pytest.raises(ValueError, match="orog, orog_std, and uv_low"):
        ds.fp.diagnose_cat_ellrod(
            dtdx="dtdx", dtdy="dtdy", orog="orog", orog_std="orog_std"
        )


@pytest.mark.skipif(
    not HAS_DASK
    or not _has_native(
        "StreamingCloudCoverAccumulator",
        "StreamingPblHeightAccumulator",
        "physics_diagnose_aerosol_optics_550nm",
        "physics_diagnose_mcica_clouds",
    ),
    reason="dask or compiled physics bindings not available",
)
def test_unknown_chunk_dask_arrays_across_physics_wrappers() -> None:
    import dask.array as da

    nlev, ny, nx = 4, 2, 3
    mask_y = da.from_array(np.ones(ny, dtype=bool), chunks=1)
    unk = lambda arr: da.from_array(arr, chunks=(nlev, 1, nx))[:, mask_y, :]  # noqa: E731

    # 1) Aerosol lazy unknown-chunk Dask
    p, dp, ta, qa, sp = _aerosol_inputs(nlev=nlev, ny=ny, nx=nx)
    sp_np = {k: v.values for k, v in sp.items()}
    aero_ref = fp_physics.diagnose_aerosol_optics_550nm(
        p.values, dp.values, ta.values, qa.values, axis=0, **sp_np
    )
    aero_unk = fp_physics.diagnose_aerosol_optics_550nm(
        unk(p.values), unk(dp.values), unk(ta.values), unk(qa.values), axis=0, **sp_np
    )
    assert is_dask_array(aero_unk["extinction_m1"])
    assert any(np.isnan(c) for c in aero_unk["extinction_m1"].chunks[1])
    for key in aero_ref:
        np.testing.assert_allclose(
            aero_unk[key].compute(),
            aero_ref[key],
            rtol=1e-12,
            atol=1e-12,
            equal_nan=True,
        )

    # 2) McICA lazy unknown-chunk Dask
    mc_args, _, _ = _mcica_inputs(nlev=nlev, ny=ny, nx=nx)
    mc_np = [a.values for a in mc_args]
    mc_const = mcica_mod.McicaConstants()
    mc_ref = fp_physics.diagnose_mcica_clouds(
        *mc_np, nx_loc=4, mcica_constants=mc_const, axis=0
    )
    mc_unk_in = [
        unk(a) if a.ndim == 3 else da.from_array(a, chunks=(1, nx))[mask_y, :]
        for a in mc_np
    ]
    mc_unk = fp_physics.diagnose_mcica_clouds(
        *mc_unk_in, nx_loc=4, mcica_constants=mc_const, axis=0
    )
    assert is_dask_array(mc_unk["pliqwcin_s"])
    assert any(np.isnan(c) for c in mc_unk["pliqwcin_s"].chunks[2])
    for key in mc_ref:
        np.testing.assert_allclose(
            mc_unk[key].compute(), mc_ref[key], rtol=1e-12, atol=1e-12, equal_nan=True
        )

    # 3) Cloud cover & PBL unknown-chunk Dask (no ValueError: cannot convert float NaN to integer)
    ph_da, cc_da = _cloud_cover_inputs(nlev=nlev, ny=ny, nx=nx)
    ph_unk = da.from_array(ph_da.values, chunks=(nlev + 1, 1, nx))[:, mask_y, :]
    cc_ref = fp_physics.diagnose_cloud_cover(ph_da.values, cc_da.values, axis=0)
    cc_unk = fp_physics.diagnose_cloud_cover(ph_unk, unk(cc_da.values), axis=0)
    for key in cc_ref:
        np.testing.assert_allclose(
            cc_unk[key], cc_ref[key], rtol=1e-12, atol=1e-12, equal_nan=True
        )

    u, v, t, q, geom = _pbl_3d_inputs(nlev=nlev, ny=ny, nx=nx)
    blh_ref = fp_physics.diagnose_pbl_height(
        u.values, v.values, t.values, q.values, geom.values, axis=0
    )
    blh_unk = fp_physics.diagnose_pbl_height(
        unk(u.values),
        unk(v.values),
        unk(t.values),
        unk(q.values),
        unk(geom.values),
        axis=0,
    )
    np.testing.assert_allclose(blh_unk, blh_ref, rtol=1e-12, atol=1e-12, equal_nan=True)


@pytest.mark.skipif(
    not _has_native("StreamingCloudCoverAccumulator", "StreamingSeaFogAccumulator"),
    reason="compiled fullpos._fullpos_rs cloud/fog bindings not available",
)
def test_phalf_da_accessor_numpy_cc_and_aligned_ph_planning(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fullpos.register_xarray_accessor()
    ph_da, cc_da = _cloud_cover_inputs(nlev=4, ny=2, nx=3)
    ref = fp_physics.diagnose_cloud_cover(ph_da, cc_da, vertical_dim="level")

    recorded_extras: list[list[Any]] = []
    orig_plan = disp_mod.resolve_interp_streaming_plan

    def spy_plan(*args: Any, **kwargs: Any) -> Any:
        recorded_extras.append(list(kwargs.get("extra_arrays", ())))
        return orig_plan(*args, **kwargs)

    monkeypatch.setattr(disp_mod, "resolve_interp_streaming_plan", spy_plan)

    got = ph_da.fp.diagnose_cloud_cover(cc_da.values, axis=0)
    assert len(recorded_extras) == 1 and len(recorded_extras[0]) >= 1
    assert (
        is_dataarray(recorded_extras[0][0])
        and recorded_extras[0][0].sizes["half_level"] == 5
    )
    for key in ref:
        out_da = got[key]
        assert is_dataarray(out_da)
        assert out_da.dims == ("y", "x")
        np.testing.assert_allclose(out_da.coords["y"].values, ph_da.coords["y"].values)
        np.testing.assert_allclose(out_da.coords["x"].values, ph_da.coords["x"].values)
        np.testing.assert_allclose(
            out_da.coords["lat2d"].values, ph_da.coords["lat2d"].values
        )
        assert out_da.attrs["source"] == "unit_test"
        assert "seed_ph" in out_da.attrs["history"]
        np.testing.assert_allclose(
            out_da.values, ref[key].values, rtol=1e-12, atol=1e-12, equal_nan=True
        )

    # Sea fog includes aligned_ph in extra_arrays for memory planning
    recorded_extras.clear()
    shp = cc_da.shape
    z_da = xr.DataArray(
        np.broadcast_to(np.linspace(2000.0, 20.0, 4)[:, None, None], shp).copy(),
        dims=cc_da.dims,
        coords=cc_da.coords,
    )
    t_da = xr.DataArray(np.full(shp, 280.0), dims=cc_da.dims, coords=cc_da.coords)
    q_da = xr.DataArray(np.full(shp, 0.008), dims=cc_da.dims, coords=cc_da.coords)
    p_da = xr.DataArray(
        0.5 * (ph_da.values[:-1] + ph_da.values[1:]),
        dims=cc_da.dims,
        coords=cc_da.coords,
    )
    ql_da = xr.DataArray(np.full(shp, 1e-4), dims=cc_da.dims, coords=cc_da.coords)
    z0 = xr.DataArray(np.zeros(shp), dims=cc_da.dims, coords=cc_da.coords)
    sf_out = fp_physics.diagnose_sea_fog(
        t_da, q_da, p_da, z_da, ql_da, z0, z0, z0, cc_da, p_half=ph_da
    )
    assert len(recorded_extras) == 1
    assert any(
        is_dataarray(arr) and "half_level" in arr.dims for arr in recorded_extras[0]
    )
    assert np.all(np.isfinite(np.asarray(sf_out["fog_lwp_kg_m2"])))

    # p_half using vertical_dim="level" with plain NumPy cc succeeds (eff_vdim="full_level")
    ph_level_da = ph_da.rename({"half_level": "level"})
    got_ph_level = ph_level_da.fp.diagnose_cloud_cover(cc_da.values, axis=0)
    for key in ref:
        assert got_ph_level[key].dims == ("y", "x")
        assert got_ph_level[key].attrs["source"] == "unit_test"
        np.testing.assert_allclose(
            got_ph_level[key].values,
            ref[key].values,
            rtol=1e-12,
            atol=1e-12,
            equal_nan=True,
        )


@pytest.mark.skipif(
    not _has_native("physics_diagnose_turbulence_edr"),
    reason="compiled fullpos._fullpos_rs turbulence EDR bindings not available",
)
def test_turbulence_edr_paph_alignment_and_1d_broadcast() -> None:
    u, v, t, q, _ = _pbl_3d_inputs(nlev=4, ny=2, nx=3)
    del q
    tend_u = u * 1e-4
    tend_v = v * 1e-4
    ogw_u = u * 5e-5
    ogw_v = v * 5e-5
    disscu = xr.DataArray(
        np.full((4, 2, 3), 1e-4, dtype=np.float64), dims=u.dims, coords=u.coords
    )
    tend_t = t * 1e-5
    k_type = xr.DataArray(
        np.ones((2, 3), dtype=np.int32),
        dims=("y", "x"),
        coords={"y": u.coords["y"], "x": u.coords["x"], "lat2d": u.coords["lat2d"]},
    )
    ph_1d_vals = np.linspace(5_000.0, 100_000.0, 5, dtype=np.float64)
    paph_3d = xr.DataArray(
        np.broadcast_to(ph_1d_vals[:, None, None], (5, 2, 3)).copy(),
        dims=("half_level", "y", "x"),
        coords={
            "half_level": np.arange(5),
            "y": u.coords["y"],
            "x": u.coords["x"],
            "lat2d": u.coords["lat2d"],
        },
    )
    paph_1d = xr.DataArray(
        ph_1d_vals, dims=("half_level",), coords={"half_level": np.arange(5)}
    )

    ref = fp_physics.diagnose_turbulence_edr(
        u,
        v,
        tend_u,
        tend_v,
        ogw_u,
        ogw_v,
        disscu,
        k_top=1,
        k_type=k_type,
        k_launch=3,
        k_heat_top=1,
        k_heat_bot=3,
        tend_t=tend_t,
        paph=paph_3d,
    )
    got_1d = fp_physics.diagnose_turbulence_edr(
        u,
        v,
        tend_u,
        tend_v,
        ogw_u,
        ogw_v,
        disscu,
        k_top=1,
        k_type=k_type,
        k_launch=3,
        k_heat_top=1,
        k_heat_bot=3,
        tend_t=tend_t,
        paph=paph_1d,
        chunks={"y": 1},
    )
    for key in ref:
        np.testing.assert_allclose(
            np.asarray(got_1d[key]),
            np.asarray(ref[key]),
            rtol=1e-12,
            atol=1e-12,
            equal_nan=True,
        )

    paph_bad_shape = xr.DataArray(
        np.ones((5, 3, 2), dtype=np.float64), dims=("half_level", "y", "x")
    )
    paph_bad_coord = paph_3d.assign_coords(lat2d=(("y", "x"), np.zeros((2, 3))))
    for bad_paph, pat in (
        (paph_bad_shape, "does not match"),
        (paph_bad_coord, "coordinate 'lat2d'"),
    ):
        for kw in ({}, {"chunks": {"y": 1}}):
            with pytest.raises(ValueError, match=pat):
                fp_physics.diagnose_turbulence_edr(
                    u,
                    v,
                    tend_u,
                    tend_v,
                    ogw_u,
                    ogw_v,
                    disscu,
                    k_top=1,
                    k_type=k_type,
                    k_launch=3,
                    k_heat_top=1,
                    k_heat_bot=3,
                    tend_t=tend_t,
                    paph=bad_paph,
                    **kw,
                )


def test_align_surface_input_rejects_2d_1x1_on_unknown_spatial_shape() -> None:
    prim_np = np.ones((4, 2, 3), dtype=np.float64)
    with pytest.raises(ValueError, match="does not match spatial shape"):
        disp_mod._align_surface_input(
            prim_np,
            np.ones((1, 1), dtype=np.float64),
            vdim=None,
            spatial_dims=(),
            spatial_shape=(np.nan, 3),
            name="aux",
        )
    scalar_out = disp_mod._align_surface_input(
        prim_np,
        np.float64(2.5),
        vdim=None,
        spatial_dims=(),
        spatial_shape=(np.nan, 3),
        name="aux",
    )
    assert np.asarray(scalar_out).ndim == 0 and float(scalar_out) == 2.5


def test_shared_coord_validation_does_not_alias_lazily_indexed_slices() -> None:
    import pandas as pd
    from xarray.core.indexing import (
        BasicIndexer,
        LazilyIndexedArray,
        PandasIndexingAdapter,
    )

    base_2d = LazilyIndexedArray(np.arange(12.0, dtype=np.float64).reshape(4, 3))
    c_a = xr.Variable(("y", "x"), base_2d[BasicIndexer((slice(0, 2), slice(None)))])
    c_b = xr.Variable(("y", "x"), base_2d[BasicIndexer((slice(2, 4), slice(None)))])
    assert hasattr(c_a._data, "key") and c_a._data.array is c_b._data.array

    da_a = xr.DataArray(
        np.ones((4, 2, 3), dtype=np.float64),
        dims=("level", "y", "x"),
        coords={"lat2d": c_a},
    )
    da_b = xr.DataArray(
        np.ones((4, 2, 3), dtype=np.float64),
        dims=("level", "y", "x"),
        coords={"lat2d": c_b},
    )
    assert disp_mod._align_extra_dataarray(da_a, da_a) is da_a
    with pytest.raises(ValueError, match="coordinate 'lat2d' must match"):
        disp_mod._align_extra_dataarray(da_a, da_b)
    if _has_native("physics_diagnose_pbl_height"):
        with pytest.raises(ValueError, match="coordinate 'lat2d' must match"):
            fp_physics.diagnose_pbl_height(da_a, da_b, da_a, da_a, da_a)

    adapter = PandasIndexingAdapter(pd.Index(np.arange(6.0, dtype=np.float64)))
    lazy_pd = LazilyIndexedArray(adapter)
    s_a = xr.Variable(("x",), lazy_pd[BasicIndexer((slice(0, 3),))])
    s_b = xr.Variable(("x",), lazy_pd[BasicIndexer((slice(3, 6),))])
    assert hasattr(s_a._data, "key") and s_a._data.array is adapter

    p_a = xr.DataArray(
        np.ones((4, 2, 3), dtype=np.float64),
        dims=("level", "y", "x"),
        coords={"x_sub": s_a},
    )
    p_b = xr.DataArray(
        np.ones((4, 2, 3), dtype=np.float64),
        dims=("level", "y", "x"),
        coords={"x_sub": s_b},
    )
    assert disp_mod._align_extra_dataarray(p_a, p_a) is p_a
    with pytest.raises(ValueError, match="coordinate 'x_sub' must match"):
        disp_mod._align_extra_dataarray(p_a, p_b)
