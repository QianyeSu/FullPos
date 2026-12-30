"""Regression tests for Issue #445: physics dispatch, integer casts, surface slab/alignment, masked_regrid_values, and eddy_diffusivity budget."""

from __future__ import annotations

from unittest.mock import patch

import numpy as np
import pytest

import fullpos as fp
import fullpos._physics._dispatch as disp_mod
from fullpos import ResourceBudget, surface
from fullpos._physics import (
    aerosol_deposition,
    convection,
    eddy_diffusivity,
    moist_thermo as mt,
)
from fullpos._xarray_compat import is_dask_array, is_dask_xarray

xr = pytest.importorskip("xarray")
da = pytest.importorskip("dask.array")


def _has_native(name: str) -> bool:
    try:
        from fullpos.native import load_native_fn

        load_native_fn(name)
        return True
    except (ImportError, AttributeError, RuntimeError):
        return False


# ---------------------------------------------------------------------------
# 1. run_pointwise_slabbed mixed-Dask & mixed-rank NumPy/DataArray parity
# ---------------------------------------------------------------------------


def test_run_pointwise_slabbed_mixed_dask_and_mixed_rank_parity() -> None:
    # (a) Eager xr.DataArray primary + Dask xr.DataArray extra (same shape and lower-rank)
    p_np = np.full((3, 4), 85000.0, dtype=np.float64)
    t_np = np.linspace(270.0, 290.0, 4, dtype=np.float64)
    p_da = xr.DataArray(
        p_np, dims=("y", "x"), coords={"y": [0, 1, 2], "x": [0, 1, 2, 3]}
    )
    t_dask_1d = xr.DataArray(
        da.from_array(t_np, chunks=(2,)), dims=("x",), coords={"x": [0, 1, 2, 3]}
    )
    t_dask_2d = xr.DataArray(
        da.from_array(np.broadcast_to(t_np, (3, 4)).copy(), chunks=(2, 2)),
        dims=("y", "x"),
        coords=p_da.coords,
    )

    ref_da = disp_mod.run_pointwise_slabbed(
        p_da,
        extra_inputs=(t_dask_1d.compute(),),
        kernel=lambda a, b: a + b,
        operator="mixed_test",
        history_op="mixed_test()",
    )
    out_1d = disp_mod.run_pointwise_slabbed(
        p_da,
        extra_inputs=(t_dask_1d,),
        kernel=lambda a, b: a + b,
        operator="mixed_test",
        history_op="mixed_test()",
    )
    out_2d = disp_mod.run_pointwise_slabbed(
        p_da,
        extra_inputs=(t_dask_2d,),
        kernel=lambda a, b: a + b,
        operator="mixed_test",
        history_op="mixed_test()",
    )
    out_raw_dask = disp_mod.run_pointwise_slabbed(
        p_da,
        extra_inputs=(da.from_array(t_np, chunks=(2,)),),
        kernel=lambda a, b: a + b,
        operator="mixed_test",
        history_op="mixed_test()",
    )
    for lazy_res in (out_1d, out_2d, out_raw_dask):
        assert isinstance(lazy_res, xr.DataArray)
        assert is_dask_xarray(lazy_res)
        assert lazy_res.dims == ("y", "x")
        np.testing.assert_allclose(
            lazy_res.compute().values, ref_da.values, rtol=1e-12, atol=1e-12
        )

    # (b) Higher-rank NumPy primary + lower-rank Dask/eager xr.DataArray extra
    out_mixed_lazy = disp_mod.run_pointwise_slabbed(
        p_np,
        extra_inputs=(t_dask_1d,),
        kernel=lambda a, b: a + b,
        operator="mixed_rank",
        history_op="mixed_rank()",
    )
    out_mixed_eager = disp_mod.run_pointwise_slabbed(
        p_np,
        extra_inputs=(t_dask_1d.compute(),),
        kernel=lambda a, b: a + b,
        operator="mixed_rank",
        history_op="mixed_rank()",
    )
    assert is_dask_array(out_mixed_lazy)
    assert isinstance(out_mixed_eager, np.ndarray)
    np.testing.assert_allclose(
        out_mixed_lazy.compute(), ref_da.values, rtol=1e-12, atol=1e-12
    )
    np.testing.assert_allclose(out_mixed_eager, ref_da.values, rtol=1e-12, atol=1e-12)

    # (c) Lower-rank xr.DataArray primary + higher-rank NumPy extra
    p_da_1d = xr.DataArray(np.full((4,), 85000.0, dtype=np.float64), dims=("x",))
    t_np_2d = np.broadcast_to(t_np, (3, 4)).copy()
    out_rev_eager = disp_mod.run_pointwise_slabbed(
        p_da_1d,
        extra_inputs=(t_np_2d,),
        kernel=lambda a, b: a + b,
        operator="mixed_rank_rev",
        history_op="mixed_rank_rev()",
    )
    assert isinstance(out_rev_eager, np.ndarray)
    np.testing.assert_allclose(out_rev_eager, ref_da.values, rtol=1e-12, atol=1e-12)

    # (d) Real native diagnose_satur MRE from #445
    if _has_native("physics_satur"):
        sat_ref = mt.diagnose_satur(p_np, np.broadcast_to(t_np, (3, 4)).copy())
        sat_mixed = mt.diagnose_satur(p_np, t_dask_1d)
        assert is_dask_array(sat_mixed)
        np.testing.assert_allclose(sat_mixed.compute(), sat_ref, rtol=1e-12, atol=1e-12)

        sat_eager_da_dask = mt.diagnose_satur(p_da, t_dask_1d)
        assert isinstance(sat_eager_da_dask, xr.DataArray)
        assert is_dask_xarray(sat_eager_da_dask)
        np.testing.assert_allclose(
            sat_eager_da_dask.compute().values, sat_ref, rtol=1e-12, atol=1e-12
        )

        # (d2) 0D scalar primary + 2D Dask extra
        sat_scalar_dask = mt.diagnose_satur(85000.0, t_dask_2d)
        assert isinstance(sat_scalar_dask, xr.DataArray)
        assert is_dask_xarray(sat_scalar_dask)
        np.testing.assert_allclose(
            sat_scalar_dask.compute().values, sat_ref, rtol=1e-12, atol=1e-12
        )

    # (d3) 2D Dask + 1D eager & 2D Dask + 0D scalar eager
    out_2d_1d = disp_mod.run_pointwise_slabbed(
        p_np,
        extra_inputs=(t_dask_2d, t_np),
        kernel=lambda a, b, c: a + b + c,
        operator="mixed_2d_1d",
        history_op="mixed_2d_1d()",
    )
    out_2d_0d = disp_mod.run_pointwise_slabbed(
        p_da,
        extra_inputs=(t_dask_2d, 0.5),
        kernel=lambda a, b, c: a + b + c,
        operator="mixed_2d_0d",
        history_op="mixed_2d_0d()",
    )
    assert isinstance(out_2d_1d, xr.DataArray) and is_dask_xarray(out_2d_1d)
    assert isinstance(out_2d_0d, xr.DataArray) and is_dask_xarray(out_2d_0d)
    np.testing.assert_allclose(
        out_2d_1d.compute().values, p_np + t_np + t_np, rtol=1e-12, atol=1e-12
    )
    np.testing.assert_allclose(
        out_2d_0d.compute().values, p_np + t_np + 0.5, rtol=1e-12, atol=1e-12
    )

    # (e) Mapping chunks rejected when no full-rank DataArray covers broadcast shape
    with pytest.raises(TypeError, match="DataArray"):
        disp_mod.run_pointwise_slabbed(
            p_np,
            extra_inputs=(t_dask_1d,),
            kernel=lambda a, b: a + b,
            operator="mixed_rank",
            history_op="mixed_rank()",
            chunks={"x": 2},
        )


# ---------------------------------------------------------------------------
# 2. Eager integer wrap & float truncation parity (convection & aerosol_deposition)
# ---------------------------------------------------------------------------


def test_diagnose_lightning_rejects_negative_and_float_indices_eager_and_dask() -> None:
    if not _has_native("StreamingLightningAccumulator") or not _has_native(
        "physics_diagnose_lightning"
    ):
        pytest.skip("compiled lightning native bindings not available")

    nlev, ny, nx = 4, 2, 2
    p = np.broadcast_to(
        np.linspace(30000.0, 95000.0, nlev)[:, None, None], (nlev, ny, nx)
    ).copy()
    ph = np.broadcast_to(
        np.linspace(25000.0, 100000.0, nlev + 1)[:, None, None], (nlev + 1, ny, nx)
    ).copy()
    geoh = np.broadcast_to(
        np.linspace(100000.0, 0.0, nlev + 1)[:, None, None], (nlev + 1, ny, nx)
    ).copy()
    geof = np.broadcast_to(
        np.linspace(90000.0, 5000.0, nlev)[:, None, None], (nlev, ny, nx)
    ).copy()
    t = np.broadcast_to(
        np.linspace(240.0, 290.0, nlev)[:, None, None], (nlev, ny, nx)
    ).copy()
    plu = np.full((nlev, ny, nx), 1e-4, dtype=np.float64)
    pmfu = np.full((nlev, ny, nx), 0.05, dtype=np.float64)
    pfplcl = np.full((nlev + 1, ny, nx), 1e-4, dtype=np.float64)
    pfplcn = np.zeros((nlev + 1, ny, nx), dtype=np.float64)
    pgaw = np.full((ny, nx), 100.0, dtype=np.float64)
    cape = np.full((ny, nx), 500.0, dtype=np.float64)
    ldcum = np.ones((ny, nx), dtype=bool)
    ldland = np.ones((ny, nx), dtype=bool)
    good_idx = np.ones((ny, nx), dtype=np.int32)

    bad_neg = np.array([[-1, 1], [1, 1]], dtype=np.int64)
    bad_flt = np.array([[2.9, 1.0], [1.0, 1.0]], dtype=np.float64)
    bad_bool = np.ones((ny, nx), dtype=bool)

    ref_ok = convection.diagnose_lightning(
        p,
        ph,
        geoh,
        geof,
        t,
        plu,
        pmfu,
        pfplcl,
        pfplcn,
        pgaw,
        cape,
        ldcum,
        ldland,
        good_idx,
        good_idx,
        axis=0,
    )
    lazy_ok = convection.diagnose_lightning(
        da.from_array(p, chunks=(nlev, 1, 2)),
        ph,
        geoh,
        geof,
        t,
        plu,
        pmfu,
        pfplcl,
        pfplcn,
        pgaw,
        cape,
        ldcum,
        ldland,
        da.from_array(good_idx.astype(np.int64), chunks=(1, 2)),
        good_idx,
        axis=0,
    )
    np.testing.assert_allclose(
        lazy_ok["flash_total"].compute(),
        ref_ok["flash_total"],
        rtol=1e-12,
        atol=1e-12,
        equal_nan=True,
    )

    for kc_val, exc_cls in (
        (bad_neg, ValueError),
        (bad_flt, TypeError),
        (bad_bool, TypeError),
    ):
        with pytest.raises(exc_cls):
            convection.diagnose_lightning(
                p,
                ph,
                geoh,
                geof,
                t,
                plu,
                pmfu,
                pfplcl,
                pfplcn,
                pgaw,
                cape,
                ldcum,
                ldland,
                kc_val,
                good_idx,
                axis=0,
            )
        p_d = da.from_array(p, chunks=(nlev, 1, 2))
        kc_d = da.from_array(kc_val, chunks=(1, 2))
        with pytest.raises(exc_cls):
            res_d = convection.diagnose_lightning(
                p_d,
                ph,
                geoh,
                geof,
                t,
                plu,
                pmfu,
                pfplcl,
                pfplcn,
                pgaw,
                cape,
                ldcum,
                ldland,
                kc_d,
                good_idx,
                axis=0,
            )
            res_d["flash_total"].compute()


def test_aerosol_deposition_rejects_int64_overflow_wrap_eager_and_dask() -> None:
    if not _has_native("physics_diagnose_drydep_season_landuse"):
        pytest.skip("compiled aerosol_deposition native bindings not available")

    bad_hi = np.array([2**32 + 1], dtype=np.int64)
    bad_lo = np.array([-(2**31) - 1], dtype=np.int64)
    good_i = np.array([1], dtype=np.int32)
    good_i64 = np.array([1], dtype=np.int64)
    f1 = np.array([45.0], dtype=np.float64)

    sl_ref = aerosol_deposition.diagnose_drydep_season_landuse(f1, good_i, good_i)
    sl_i64 = aerosol_deposition.diagnose_drydep_season_landuse(f1, good_i64, good_i64)
    np.testing.assert_array_equal(sl_i64["season"], sl_ref["season"])
    np.testing.assert_array_equal(sl_i64["veg_type"], sl_ref["veg_type"])

    for bad in (bad_hi, bad_lo):
        # 1. diagnose_drydep_season_landuse
        with pytest.raises(ValueError, match="int32"):
            aerosol_deposition.diagnose_drydep_season_landuse(f1, bad, good_i)
        with pytest.raises(ValueError, match="int32"):
            aerosol_deposition.diagnose_drydep_season_landuse(f1, good_i, bad)
        with pytest.raises(ValueError, match="int32"):
            aerosol_deposition.diagnose_drydep_season_landuse(
                da.from_array(f1, chunks=1),
                da.from_array(bad, chunks=1),
                good_i,
            )["season"].compute()

        # 2. diagnose_aerosol_dry_deposition_velocity
        with pytest.raises(ValueError, match="int32"):
            aerosol_deposition.diagnose_aerosol_dry_deposition_velocity(
                bad, good_i, f1, f1, f1, f1, f1, f1, f1
            )
        with pytest.raises(ValueError, match="int32"):
            aerosol_deposition.diagnose_aerosol_dry_deposition_velocity(
                good_i, bad, f1, f1, f1, f1, f1, f1, f1
            )
        with pytest.raises(ValueError, match="int32"):
            aerosol_deposition.diagnose_aerosol_dry_deposition_velocity(
                good_i, good_i, f1, f1, f1, f1, f1, f1, f1, veg_ifs=bad
            )

        # 3. diagnose_drydep_surface_resistance
        with pytest.raises(ValueError, match="int32"):
            aerosol_deposition.diagnose_drydep_surface_resistance(
                f1, f1, f1, bad, good_i, good_i
            )
        with pytest.raises(ValueError, match="int32"):
            aerosol_deposition.diagnose_drydep_surface_resistance(
                f1, f1, f1, good_i, bad, good_i
            )
        with pytest.raises(ValueError, match="int32"):
            aerosol_deposition.diagnose_drydep_surface_resistance(
                f1, f1, f1, good_i, good_i, bad
            )
        with pytest.raises(ValueError, match="int32"):
            aerosol_deposition.diagnose_drydep_surface_resistance(
                f1, f1, f1, good_i, good_i, good_i, season_we=bad
            )


# ---------------------------------------------------------------------------
# 3. surface.py slabbing, chunk_size=0, broadcast & dim-alignment bugs
# ---------------------------------------------------------------------------


def test_surface_clip_physical_fields_aux_slabbing_and_chunk_validation() -> None:
    arr = np.linspace(-0.2, 1.2, 24, dtype=np.float64).reshape((6, 4))
    lsm_col = np.array([[1.0], [0.0], [1.0], [0.0], [1.0], [0.0]], dtype=np.float64)
    lsm_full = np.broadcast_to(lsm_col, (6, 4)).copy()
    ts_col = np.array(
        [[270.0], [275.0], [271.0], [280.0], [269.0], [290.0]], dtype=np.float64
    )

    ref_col = surface.clip_physical_fields(
        arr, "snow", lsm=lsm_col, surface_temperature=ts_col, chunk_size=None
    )
    got_col = surface.clip_physical_fields(
        arr, "snow", lsm=lsm_col, surface_temperature=ts_col, chunk_size=2
    )
    np.testing.assert_allclose(got_col, ref_col, rtol=1e-12, atol=1e-12, equal_nan=True)

    # Same-shape aux must honor chunk_size slabbing & validate chunk_size=0
    import fullpos.interpolation.kernels as k_mod

    orig_clip = k_mod.clip_physical_field_kernel
    seen_shapes: list[tuple[int, ...]] = []

    def spy_clip(v, *a, **kw):
        seen_shapes.append(np.asarray(v).shape)
        return orig_clip(v, *a, **kw)

    with patch.object(k_mod, "clip_physical_field_kernel", side_effect=spy_clip):
        got_full = surface.clip_physical_fields(arr, "snow", lsm=lsm_full, chunk_size=2)
    assert len(seen_shapes) == 3
    assert all(s == (2, 4) for s in seen_shapes)
    np.testing.assert_allclose(
        got_full,
        surface.clip_physical_fields(arr, "snow", lsm=lsm_full, chunk_size=None),
    )

    # chunk_size=0 must raise ValueError across 1D, singleton-leading, 2D, and Dask inputs
    for bad_cs in (0, -1, True):
        with pytest.raises(ValueError):
            surface.clip_physical_fields({}, chunk_size=bad_cs)
        with pytest.raises(ValueError):
            surface.clip_physical_fields(xr.Dataset(), chunk_size=bad_cs)
        with pytest.raises(ValueError):
            surface.clip_physical_fields(
                np.array([0.0, 0.5, 1.0]), "rh", chunk_size=bad_cs
            )
        with pytest.raises(ValueError):
            surface.clip_physical_fields(
                np.array([[0.0, 0.5, 1.0]]), "rh", chunk_size=bad_cs
            )
        with pytest.raises(ValueError):
            surface.clip_physical_fields(arr, "snow", lsm=lsm_full, chunk_size=bad_cs)
        with pytest.raises(ValueError):
            surface.clip_physical_fields(
                da.from_array(arr, chunks=(3, 4)), "rh", chunk_size=bad_cs
            )

        ones_1d = np.array([280.0, 285.0])
        ones_sing = np.ones((1, 3), dtype=np.float64)
        with pytest.raises(ValueError):
            surface.correct_surface_orography(
                ones_1d, ones_1d + 10.0, t2m=ones_1d, chunk_size=bad_cs
            )
        with pytest.raises(ValueError):
            surface.diagnose_surface_achmt(
                ones_sing,
                ones_sing * 0.01,
                ones_sing * 3.0,
                ones_sing,
                ones_sing,
                ones_sing * 0.01,
                ones_sing * 0.01,
                ones_sing * 0.001,
                chunk_size=bad_cs,
            )
        with pytest.raises(ValueError):
            surface.diagnose_simulated_reflectivity(
                np.full((4,), 280.0), np.full((4,), 85000.0), chunk_size=bad_cs
            )
        with pytest.raises(ValueError):
            surface.modify_precipitation_field(np.ones((4, 8)), chunk_size=bad_cs)
        with pytest.raises(ValueError):
            surface.modify_precipitation_field(
                da.from_array(np.ones((4, 8)), chunks=(4, 8)), chunk_size=bad_cs
            )
        if _has_native("diagnose_sim_ref_max"):
            with pytest.raises(ValueError):
                surface.diagnose_sim_ref_max(
                    da.from_array(np.ones((3, 4)), chunks=(3, 4)),
                    geopotential=np.ones((3, 4)) * 1000.0,
                    chunk_size=bad_cs,
                )


def test_surface_broadcast_and_dim_alignment_bugs() -> None:
    # 1. diagnose_surface_achmt: 1D DA + 2D NumPy / Dask no longer crashes at Dataset wrap
    t_1d_da = xr.DataArray(np.full((4,), 285.0), dims=("x",))
    q_2d_np = np.full((3, 4), 0.008)
    u_1d = np.full((4,), 3.0)
    v_1d = np.full((4,), 2.0)
    ts_1d = np.full((4,), 287.0)
    qs_1d = np.full((4,), 0.01)
    z0m_1d = np.full((4,), 0.01)
    z0h_1d = np.full((4,), 0.001)

    ach_ref = surface.diagnose_surface_achmt(
        np.broadcast_to(t_1d_da.values, (3, 4)).copy(),
        q_2d_np,
        u_1d,
        v_1d,
        ts_1d,
        qs_1d,
        z0m_1d,
        z0h_1d,
    )
    ach_mixed = surface.diagnose_surface_achmt(
        t_1d_da,
        q_2d_np,
        u_1d,
        v_1d,
        ts_1d,
        qs_1d,
        z0m_1d,
        z0h_1d,
    )
    assert isinstance(ach_mixed, dict)
    assert ach_mixed["t2m"].shape == (3, 4)
    np.testing.assert_allclose(ach_mixed["t2m"], ach_ref["t2m"], rtol=1e-12, atol=1e-12)

    ach_mixed_dask = surface.diagnose_surface_achmt(
        t_1d_da,
        da.from_array(q_2d_np, chunks=(2, 2)),
        u_1d,
        v_1d,
        ts_1d,
        qs_1d,
        z0m_1d,
        z0h_1d,
    )
    assert is_dask_array(ach_mixed_dask["t2m"])
    np.testing.assert_allclose(
        ach_mixed_dask["t2m"].compute(), ach_ref["t2m"], rtol=1e-12, atol=1e-12
    )

    # Unknown-chunk Dask DataArray preserves Dataset / DataArray wrapping
    mask_y = da.from_array(np.ones(3, dtype=bool), chunks=2)
    unk_2d = da.from_array(
        np.broadcast_to(t_1d_da.values, (3, 4)).copy(), chunks=(2, 2)
    )[mask_y, :]
    t_unk_da = xr.DataArray(unk_2d, dims=("y", "x"))
    q_1d = np.full((4,), 0.008)
    q_1d_da = xr.DataArray(q_1d, dims=("x",))
    ach_unk_ref = surface.diagnose_surface_achmt(
        np.broadcast_to(t_1d_da.values, (3, 4)).copy(),
        q_1d,
        u_1d,
        v_1d,
        ts_1d,
        qs_1d,
        z0m_1d,
        z0h_1d,
    )
    ach_unk_ds = surface.diagnose_surface_achmt(
        t_unk_da,
        q_1d_da,
        u_1d,
        v_1d,
        ts_1d,
        qs_1d,
        z0m_1d,
        z0h_1d,
    )
    assert isinstance(ach_unk_ds, dict)
    assert isinstance(ach_unk_ds["t2m"], xr.DataArray)
    assert is_dask_xarray(ach_unk_ds["t2m"])
    np.testing.assert_allclose(
        ach_unk_ds["t2m"].data.compute(), ach_unk_ref["t2m"], rtol=1e-12, atol=1e-12
    )

    # 2. diagnose_simulated_reflectivity: 1D t + 2D p (NumPy, DA, Dask) + size/coord validation
    if _has_native("diagnose_simulated_reflectivity"):
        t_1d = np.full((4,), 275.0)
        p_2d = np.broadcast_to(
            np.array([50000.0, 70000.0, 90000.0])[:, None], (3, 4)
        ).copy()
        q_2d = np.full((3, 4), 0.008)
        qr_2d = np.full((3, 4), 2e-4)
        ref_refl = surface.diagnose_simulated_reflectivity(
            np.broadcast_to(t_1d, (3, 4)).copy(),
            p_2d,
            specific_humidity=q_2d,
            rain=qr_2d,
        )
        got_np_bcast = surface.diagnose_simulated_reflectivity(
            t_1d,
            p_2d,
            specific_humidity=q_2d,
            rain=qr_2d,
            chunk_size=2,
        )
        assert got_np_bcast["simr"].shape == (3, 4)
        np.testing.assert_allclose(
            got_np_bcast["simr"], ref_refl["simr"], rtol=1e-12, atol=1e-12
        )

        t_da_1d = xr.DataArray(t_1d, dims=("x",))
        got_da_np = surface.diagnose_simulated_reflectivity(
            t_da_1d,
            p_2d,
            specific_humidity=q_2d,
            rain=qr_2d,
        )
        assert isinstance(got_da_np, dict)
        assert got_da_np["simr"].shape == (3, 4)
        np.testing.assert_allclose(
            got_da_np["simr"], ref_refl["simr"], rtol=1e-12, atol=1e-12
        )

        got_da_dask = surface.diagnose_simulated_reflectivity(
            t_da_1d,
            da.from_array(p_2d, chunks=(2, 2)),
            specific_humidity=q_2d,
            rain=qr_2d,
        )
        assert is_dask_array(got_da_dask["simr"])
        np.testing.assert_allclose(
            got_da_dask["simr"].compute(), ref_refl["simr"], rtol=1e-12, atol=1e-12
        )

        t_unk_refl = xr.DataArray(
            da.from_array(np.broadcast_to(t_1d, (3, 4)).copy(), chunks=(2, 2))[
                mask_y, :
            ],
            dims=("y", "x"),
        )
        p_unk = da.from_array(p_2d, chunks=(2, 2))[mask_y, :]
        q_1d_refl = np.full((4,), 0.008)
        qr_1d_refl = np.full((4,), 2e-4)
        ref_unk_refl = surface.diagnose_simulated_reflectivity(
            np.broadcast_to(t_1d, (3, 4)).copy(),
            p_2d,
            specific_humidity=q_1d_refl,
            rain=qr_1d_refl,
            units="mm/h",
        )
        got_unk_refl = surface.diagnose_simulated_reflectivity(
            t_unk_refl,
            p_unk,
            specific_humidity=q_1d_refl,
            rain=qr_1d_refl,
            units="mm/h",
        )
        assert isinstance(got_unk_refl, xr.DataArray)
        assert is_dask_xarray(got_unk_refl)
        np.testing.assert_allclose(
            got_unk_refl.data.compute(), ref_unk_refl, rtol=1e-12, atol=1e-12
        )

        # Size and coordinate mismatches on DataArrays must raise ValueError
        t_yx = xr.DataArray(
            np.full((2, 3), 275.0),
            dims=("y", "x"),
            coords={"y": [0, 1], "x": [0, 1, 2]},
        )
        p_swapped = xr.DataArray(
            np.full((3, 2), 85000.0),
            dims=("y", "x"),
            coords={"y": [0, 1, 2], "x": [0, 1]},
        )
        p_bad_coord = xr.DataArray(
            np.full((2, 3), 85000.0),
            dims=("y", "x"),
            coords={"y": [0, 1], "x": [10, 20, 30]},
        )
        with pytest.raises(ValueError, match="does not match"):
            surface.diagnose_simulated_reflectivity(t_yx, p_swapped)
        with pytest.raises(ValueError, match="coordinate 'x' must match"):
            surface.diagnose_simulated_reflectivity(t_yx, p_bad_coord)

    # 3. diagnose_sim_ref_max: reject mismatched geopotential/orography DataArray dims, sizes, and coords
    if _has_native("diagnose_sim_ref_max"):
        refl_da = xr.DataArray(
            np.full((2, 4, 3), 10.0),
            dims=("level", "y", "x"),
            coords={
                "level": [0, 1],
                "y": [10.0, 20.0, 30.0, 40.0],
                "x": [1.0, 2.0, 3.0],
            },
        )
        geo_ok = xr.DataArray(
            np.broadcast_to(
                np.array([20000.0, 5000.0])[:, None, None], (2, 4, 3)
            ).copy(),
            dims=("level", "y", "x"),
            coords=refl_da.coords,
        )
        geo_bad_dims = xr.DataArray(geo_ok.values, dims=("level", "lat", "lon"))
        geo_bad_coord = geo_ok.assign_coords(x=[100.0, 200.0, 300.0])
        with pytest.raises(ValueError, match="dims"):
            surface.diagnose_sim_ref_max(refl_da, geopotential=geo_bad_dims)
        with pytest.raises(ValueError, match="coordinate 'x' must match"):
            surface.diagnose_sim_ref_max(refl_da, geopotential=geo_bad_coord)

        orog_bad_dims = xr.DataArray(np.zeros((4, 3)), dims=("lat", "lon"))
        orog_has_vdim = xr.DataArray(np.zeros((2, 4, 3)), dims=("level", "y", "x"))
        orog_bad_size = xr.DataArray(np.zeros((3, 4)), dims=("y", "x"))
        orog_bad_coord = xr.DataArray(
            np.zeros((4, 3)),
            dims=("y", "x"),
            coords={"y": [10.0, 20.0, 30.0, 40.0], "x": [9.0, 8.0, 7.0]},
        )
        for bad_orog in (orog_bad_dims, orog_has_vdim, orog_bad_size, orog_bad_coord):
            with pytest.raises(ValueError):
                surface.diagnose_sim_ref_max(
                    refl_da, geopotential=geo_ok, orography=bad_orog
                )


# ---------------------------------------------------------------------------
# 4. masked_regrid_values DataArray / Dataset / Dask contract
# ---------------------------------------------------------------------------


def test_masked_regrid_values_dataarray_dataset_and_dask_contract() -> None:
    src_g = "F8"
    tgt_g = "F12"
    nlat, nlon = 16, 32
    vals = np.linspace(260.0, 300.0, nlat * nlon, dtype=np.float64).reshape(
        (nlat, nlon)
    )
    vals[2, 5] = np.nan

    da_eager = xr.DataArray(
        vals,
        dims=("latitude", "longitude"),
        coords={
            "latitude": fp.grid_latitudes(src_g),
            "longitude": fp.grid_longitudes(src_g),
        },
        name="t2m",
        attrs={"units": "K"},
    )
    da_lazy = da_eager.chunk({"latitude": 8, "longitude": 16})

    ref_da = surface.masked_regrid_data_array(
        da_eager, source_grid=src_g, target_grid=tgt_g
    )
    got_da_eager = surface.masked_regrid_values(
        da_eager, source_grid=src_g, target_grid=tgt_g
    )
    got_da_lazy = surface.masked_regrid_values(
        da_lazy, source_grid=src_g, target_grid=tgt_g
    )

    assert isinstance(got_da_eager, xr.DataArray)
    assert isinstance(got_da_lazy, xr.DataArray)
    assert is_dask_xarray(got_da_lazy)
    assert got_da_eager.dims == ref_da.dims
    np.testing.assert_allclose(
        got_da_eager.values, ref_da.values, rtol=1e-12, atol=1e-12, equal_nan=True
    )
    np.testing.assert_allclose(
        got_da_lazy.compute().values,
        ref_da.values,
        rtol=1e-12,
        atol=1e-12,
        equal_nan=True,
    )

    ds_eager = xr.Dataset({"t2m": da_eager, "aux_1d": ("time", np.array([1.0, 2.0]))})
    ds_lazy = xr.Dataset({"t2m": da_lazy, "aux_1d": ("time", np.array([1.0, 2.0]))})

    got_ds_eager = surface.masked_regrid_values(
        ds_eager, source_grid=src_g, target_grid=tgt_g
    )
    got_ds_lazy = surface.masked_regrid_values(
        ds_lazy, source_grid=src_g, target_grid=tgt_g
    )
    assert isinstance(got_ds_eager, xr.Dataset)
    assert isinstance(got_ds_lazy, xr.Dataset)
    assert is_dask_xarray(got_ds_lazy["t2m"])
    assert "aux_1d" in got_ds_eager.data_vars
    np.testing.assert_allclose(
        got_ds_eager["t2m"].values,
        ref_da.values,
        rtol=1e-12,
        atol=1e-12,
        equal_nan=True,
    )
    np.testing.assert_allclose(
        got_ds_lazy["t2m"].compute().values,
        ref_da.values,
        rtol=1e-12,
        atol=1e-12,
        equal_nan=True,
    )

    got_np = surface.masked_regrid_values(vals, source_grid=src_g, target_grid=tgt_g)
    assert isinstance(got_np, np.ndarray)
    np.testing.assert_allclose(
        got_np, ref_da.values, rtol=1e-12, atol=1e-12, equal_nan=True
    )


# ---------------------------------------------------------------------------
# 5. eddy_diffusivity._resolve_budget override merging
# ---------------------------------------------------------------------------


def test_eddy_diffusivity_resolve_budget_merges_overrides() -> None:
    base = ResourceBudget(max_mem=12345678, clamp_low_ram=True)
    merged_clamp = eddy_diffusivity._resolve_budget(
        base, max_mem=None, clamp_low_ram=False
    )
    assert merged_clamp is not None
    assert merged_clamp.max_mem == 12345678
    assert merged_clamp.clamp_low_ram is False

    merged_mem = eddy_diffusivity._resolve_budget(
        base, max_mem=4096, clamp_low_ram=None
    )
    assert merged_mem is not None
    assert merged_mem.max_mem == 4096
    assert merged_mem.clamp_low_ram is True

    assert (
        eddy_diffusivity._resolve_budget(None, max_mem=None, clamp_low_ram=None) is None
    )

    if _has_native("physics_diagnose_low_level_edr"):
        h = np.array([500.0, 100.0], dtype=np.float64)
        ws = np.full((2, 3, 2), 12.0, dtype=np.float64)
        edr_in = np.full((2, 3, 2), 0.1, dtype=np.float64)
        tke_in = np.full((2, 3, 2), 0.5, dtype=np.float64)
        ref_edr = eddy_diffusivity.diagnose_low_level_edr(
            h, wind_speed=ws, edr=edr_in, tke=tke_in, axis=0
        )
        got_edr = eddy_diffusivity.diagnose_low_level_edr(
            h,
            wind_speed=ws,
            edr=edr_in,
            tke=tke_in,
            axis=0,
            budget=base,
            max_mem=4096,
            clamp_low_ram=False,
        )
        np.testing.assert_allclose(
            got_edr, ref_edr, rtol=1e-12, atol=1e-12, equal_nan=True
        )
