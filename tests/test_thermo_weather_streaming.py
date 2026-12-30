"""Unit, parity, lazy-Dask, and tight ResourceBudget streaming tests (Issue #99)."""

from __future__ import annotations

import numpy as np
import pytest

from fullpos import (
    apache_pressure_interpolate,
    cap_saturation_humidity,
    ctvtot,
    diagnose_cape_cin,
    diagnose_cloud_base,
    diagnose_column_energy,
    diagnose_freezing_level,
    diagnose_ivt,
    diagnose_precipitation_type,
    diagnose_srh,
    diagnose_tropopause,
    diagnose_wet_bulb_potential_temperature,
    diagnose_wind_gust,
    gpept,
    gpiet,
    interpolate_3d_points,
    remap_model_levels_3d,
    resource_budget,
    sample_trajectories,
)


def _hybrid_l16() -> tuple[np.ndarray, np.ndarray]:
    nlev = 16
    eta = np.linspace(0.0, 1.0, nlev + 1)
    bk = np.maximum(0.0, (eta - 0.15) / 0.85) ** 1.4
    ak = 1000.0 * (1.0 - bk) + 90000.0 * (eta - bk) * (eta > 0.0)
    ak[0], ak[-1] = 1000.0, 0.0
    bk[0], bk[-1] = 0.0, 1.0
    return ak, bk


_FLOAT64_DTYPE: np.dtype[np.floating] = np.dtype(np.float64)


def _make_atmos_state(
    nt: int = 3,
    nlev: int = 16,
    ny: int = 3,
    nx: int = 4,
    *,
    dtype: np.dtype[np.floating] = _FLOAT64_DTYPE,
) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(99)
    ak, bk = _hybrid_l16()
    k = np.linspace(0.0, 1.0, nlev)
    # Surface around 295 K decreasing to ~205 K stratosphere with an inversion
    t_prof = 205.0 + 90.0 * (k**1.2)
    t_prof[10] = t_prof[10] + 3.0
    t = np.broadcast_to(t_prof[None, :, None, None], (nt, nlev, ny, nx)).copy()
    t += rng.normal(0.0, 1.5, size=t.shape)
    q = np.broadcast_to((0.015 * (k**2.5) + 1e-5)[None, :, None, None], t.shape).copy()
    u = np.broadcast_to(
        (5.0 + 18.0 * np.sin(np.pi * (1.0 - k)))[None, :, None, None], t.shape
    ).copy()
    u += rng.normal(0.0, 0.8, size=t.shape)
    v = np.broadcast_to((-2.0 + 10.0 * k)[None, :, None, None], t.shape).copy()
    v += rng.normal(0.0, 0.6, size=t.shape)
    cc = np.zeros_like(t)
    cc[:, 11:13, :, :] = 0.25
    cc[:, 8:10, :, :] = 0.75
    sp = np.full((nt, ny, nx), 101200.0) + rng.normal(0.0, 250.0, size=(nt, ny, nx))
    orog = np.full((ny, nx), 150.0 * 9.80665)
    return {
        "ak": ak,
        "bk": bk,
        "t": t.astype(dtype),
        "q": q.astype(dtype),
        "u": u.astype(dtype),
        "v": v.astype(dtype),
        "cc": cc.astype(dtype),
        "sp": sp.astype(dtype),
        "orog": orog.astype(dtype),
    }


def _track_dask_chunks(da):
    """Wrap a Dask-backed DataArray compute via map_blocks counter without eager compute."""
    calls: list[tuple[int, ...]] = []

    def _spy_block(arr):
        calls.append(tuple(arr.shape))
        return arr

    return da.copy(data=da.data.map_blocks(_spy_block, dtype=da.dtype)), calls


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_column_integral_ivt_and_energy_streaming_parity(dtype) -> None:
    xr = pytest.importorskip("xarray")
    da = pytest.importorskip("dask.array")

    st = _make_atmos_state(nt=3, ny=3, nx=4, dtype=np.dtype(dtype))
    ak, bk = st["ak"], st["bk"]
    sp_da = xr.DataArray(st["sp"], dims=("time", "y", "x"))

    # NumPy eager vs auto_stream + tight max_mem
    iu_ref, iv_ref, im_ref = diagnose_ivt(
        st["q"],
        st["u"],
        st["v"],
        hybrid_coefficients=(ak, bk),
        surface_pressure=st["sp"],
        axis=1,
    )
    iu_str, iv_str, im_str = diagnose_ivt(
        st["q"],
        st["u"],
        st["v"],
        hybrid_coefficients=(ak, bk),
        surface_pressure=st["sp"],
        axis=1,
        chunks=4,
        auto_stream=True,
    )
    iu_mem, iv_mem, im_mem = diagnose_ivt(
        st["q"],
        st["u"],
        st["v"],
        hybrid_coefficients=(ak, bk),
        surface_pressure=st["sp"],
        axis=1,
        max_mem=512,
    )
    rtol = 1e-5 if dtype == np.float32 else 1e-10
    for ref_a, str_a, mem_a in (
        (iu_ref, iu_str, iu_mem),
        (iv_ref, iv_str, iv_mem),
        (im_ref, im_str, im_mem),
    ):
        np.testing.assert_allclose(str_a, ref_a, rtol=rtol, atol=1e-6)
        np.testing.assert_allclose(mem_a, ref_a, rtol=rtol, atol=1e-6)

    # 1D descending pressure & column_energy
    p_desc = np.linspace(100000.0, 10000.0, 16)
    dse_ref, mse_ref, ke_ref = diagnose_column_energy(
        st["t"], st["q"], u=st["u"], v=st["v"], pressure=p_desc, axis=1
    )
    dse_str, mse_str, ke_str = diagnose_column_energy(
        st["t"],
        st["q"],
        u=st["u"],
        v=st["v"],
        pressure=p_desc,
        axis=1,
        chunks=4,
        auto_stream=True,
    )
    dse_mem, mse_mem, ke_mem = diagnose_column_energy(
        st["t"], st["q"], u=st["u"], v=st["v"], pressure=p_desc, axis=1, max_mem=512
    )
    for ref_a, str_a, mem_a in (
        (dse_ref, dse_str, dse_mem),
        (mse_ref, mse_str, mse_mem),
        (ke_ref, ke_str, ke_mem),
    ):
        assert ref_a is not None and str_a is not None and mem_a is not None
        np.testing.assert_allclose(str_a, ref_a, rtol=rtol, atol=1e-4)
        np.testing.assert_allclose(mem_a, ref_a, rtol=rtol, atol=1e-4)

    # Lazy Dask xarray Dataset for both diagnose_ivt & diagnose_column_energy
    grib_attrs = {"GRIB_pv": np.concatenate([ak, bk]).tolist()}
    q_dask = xr.DataArray(
        da.from_array(st["q"], chunks=(1, 4, 3, 4)),
        dims=("time", "hybrid", "y", "x"),
        attrs=grib_attrs,
    )
    u_dask = xr.DataArray(
        da.from_array(st["u"], chunks=(1, 4, 3, 4)),
        dims=("time", "hybrid", "y", "x"),
        attrs=grib_attrs,
    )
    v_dask = xr.DataArray(
        da.from_array(st["v"], chunks=(1, 4, 3, 4)),
        dims=("time", "hybrid", "y", "x"),
        attrs=grib_attrs,
    )
    t_dask = xr.DataArray(
        da.from_array(st["t"], chunks=(1, 4, 3, 4)),
        dims=("time", "hybrid", "y", "x"),
        attrs=grib_attrs,
    )
    q_spy, spy_calls = _track_dask_chunks(q_dask)
    ds = xr.Dataset(
        {"t": t_dask, "q": q_spy, "u": u_dask, "v": v_dask, "sp": sp_da},
        coords={"hybrid": np.arange(1, 17)},
        attrs=grib_attrs,
    )
    ivt_xr = diagnose_ivt(ds, num_threads=2)
    assert len(spy_calls) >= 4
    assert all(shape[0] <= 1 and shape[1] <= 4 for shape in spy_calls)
    np.testing.assert_allclose(ivt_xr["ivt"].values, im_ref, rtol=rtol, atol=1e-6)
    np.testing.assert_allclose(ivt_xr["ivt_u"].values, iu_ref, rtol=rtol, atol=1e-6)

    ce_xr_dse, ce_xr_mse, ce_xr_ke = diagnose_column_energy(
        st["t"],
        u=st["u"],
        v=st["v"],
        specific_humidity=st["q"],
        hybrid_coefficients=(ak, bk),
        surface_pressure=st["sp"],
        axis=1,
    )
    ce_xr = diagnose_column_energy(
        ds, auto_stream=True, chunks={"time": 1, "hybrid": 4}
    )
    np.testing.assert_allclose(ce_xr["dse"].values, ce_xr_dse, rtol=rtol, atol=1e-4)
    assert ce_xr_mse is not None and ce_xr_ke is not None
    np.testing.assert_allclose(ce_xr["mse"].values, ce_xr_mse, rtol=rtol, atol=1e-4)
    np.testing.assert_allclose(ce_xr["ke"].values, ce_xr_ke, rtol=rtol, atol=1e-4)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_thermodynamics_streaming_and_per_column_budgets(dtype) -> None:
    xr = pytest.importorskip("xarray")
    da = pytest.importorskip("dask.array")

    st = _make_atmos_state(nt=3, ny=3, nx=4, dtype=np.dtype(dtype))
    ak, bk = st["ak"], st["bk"]
    sp_da = xr.DataArray(st["sp"], dims=("time", "y", "x"))
    ds = xr.Dataset(
        {
            "t": xr.DataArray(st["t"], dims=("time", "hybrid", "y", "x")),
            "q": xr.DataArray(st["q"], dims=("time", "hybrid", "y", "x")),
            "u": xr.DataArray(st["u"], dims=("time", "hybrid", "y", "x")),
            "v": xr.DataArray(st["v"], dims=("time", "hybrid", "y", "x")),
            "sp": sp_da,
        },
        coords={"hybrid": np.arange(1, 17)},
        attrs={"GRIB_pv": np.concatenate([ak, bk]).tolist()},
    )
    ds_lazy = xr.Dataset(
        {
            "t": xr.DataArray(
                da.from_array(st["t"], chunks=(1, 4, 3, 4)),
                dims=("time", "hybrid", "y", "x"),
            ),
            "q": xr.DataArray(
                da.from_array(st["q"], chunks=(1, 4, 3, 4)),
                dims=("time", "hybrid", "y", "x"),
            ),
            "u": xr.DataArray(
                da.from_array(st["u"], chunks=(1, 4, 3, 4)),
                dims=("time", "hybrid", "y", "x"),
            ),
            "v": xr.DataArray(
                da.from_array(st["v"], chunks=(1, 4, 3, 4)),
                dims=("time", "hybrid", "y", "x"),
            ),
            "sp": xr.DataArray(
                da.from_array(st["sp"], chunks=(1, 3, 4)), dims=("time", "y", "x")
            ),
        },
        coords=ds.coords,
        attrs=ds.attrs,
    )
    rtol = 1e-4 if dtype == np.float32 else 1e-7

    # 1. Tropopause streaming & tight budget (including geopotential & height with orography)
    orog_da = xr.DataArray(st["orog"], dims=("y", "x"))
    tr_ref = diagnose_tropopause(
        ds["t"],
        surface_pressure=ds["sp"],
        orography_geopotential=orog_da,
        hybrid_coefficients=(ak, bk),
    )
    tr_str = diagnose_tropopause(
        ds_lazy["t"],
        surface_pressure=ds_lazy["sp"],
        orography_geopotential=orog_da,
        hybrid_coefficients=(ak, bk),
        chunks={"time": 1, "hybrid": 4},
        auto_stream=True,
    )
    tr_mem = diagnose_tropopause(
        ds["t"],
        surface_pressure=ds["sp"],
        orography_geopotential=orog_da,
        hybrid_coefficients=(ak, bk),
        max_mem=512,
    )
    for var_f in ("pressure", "temperature", "geopotential", "height"):
        np.testing.assert_allclose(
            tr_mem[var_f].values,
            tr_ref[var_f].values,
            rtol=rtol,
            atol=1e-4,
            err_msg=var_f,
        )
        np.testing.assert_allclose(
            tr_str[var_f].values,
            tr_ref[var_f].values,
            rtol=rtol,
            atol=1e-4,
            err_msg=var_f,
        )
    np.testing.assert_array_equal(
        tr_mem["level_index"].values, tr_ref["level_index"].values
    )
    np.testing.assert_array_equal(
        tr_str["level_index"].values, tr_ref["level_index"].values
    )

    # 2. CAPE/CIN streaming & tight budget (parcel="surface" matches OpenIFS FPCINCAPE across all 8 outputs)
    cc_ref = diagnose_cape_cin(
        ds["t"],
        ds["q"],
        surface_pressure=ds["sp"],
        hybrid_coefficients=(ak, bk),
        parcel="surface",
        auto_stream=False,
    )
    cc_str = diagnose_cape_cin(
        ds_lazy["t"],
        ds_lazy["q"],
        surface_pressure=ds_lazy["sp"],
        hybrid_coefficients=(ak, bk),
        parcel="surface",
        auto_stream=True,
    )
    cc_mem = diagnose_cape_cin(
        ds["t"],
        ds["q"],
        surface_pressure=ds["sp"],
        hybrid_coefficients=(ak, bk),
        parcel="surface",
        max_mem=512,
    )
    for var_f in ("cape", "cin", "lcl_pressure", "lfc_pressure", "el_pressure"):
        np.testing.assert_allclose(
            cc_mem[var_f].values,
            cc_ref[var_f].values,
            rtol=rtol,
            atol=1e-4,
            equal_nan=True,
            err_msg=var_f,
        )
        np.testing.assert_allclose(
            cc_str[var_f].values,
            cc_ref[var_f].values,
            rtol=rtol,
            atol=1e-4,
            equal_nan=True,
            err_msg=var_f,
        )
    for var_i in ("lcl_level", "lfc_level", "el_level"):
        np.testing.assert_array_equal(
            cc_mem[var_i].values, cc_ref[var_i].values, err_msg=var_i
        )
        np.testing.assert_array_equal(
            cc_str[var_i].values, cc_ref[var_i].values, err_msg=var_i
        )

    # MUCAPE and MLCAPE monolithic vs tight max_mem=512 budget parity across all 8 outputs
    for parcel_mode in ("most_unstable", "mixed_layer"):
        p_ref = diagnose_cape_cin(
            ds["t"],
            ds["q"],
            surface_pressure=ds["sp"],
            hybrid_coefficients=(ak, bk),
            parcel=parcel_mode,
            auto_stream=False,
        )
        p_mem = diagnose_cape_cin(
            ds_lazy["t"],
            ds_lazy["q"],
            surface_pressure=ds_lazy["sp"],
            hybrid_coefficients=(ak, bk),
            parcel=parcel_mode,
            max_mem=512,
        )
        float_keys = ("cape", "cin", "lcl_pressure", "lfc_pressure", "el_pressure")
        if parcel_mode == "mixed_layer":
            float_keys = (*float_keys, "mlcape")
        for var_f in float_keys:
            np.testing.assert_allclose(
                p_mem[var_f].values,
                p_ref[var_f].values,
                rtol=rtol,
                atol=1e-4,
                equal_nan=True,
                err_msg=f"{parcel_mode}:{var_f}",
            )
        for var_i in ("lcl_level", "lfc_level", "el_level"):
            np.testing.assert_array_equal(
                p_mem[var_i].values,
                p_ref[var_i].values,
                err_msg=f"{parcel_mode}:{var_i}",
            )

    # CLS parcel mode streaming parity (asserts tcvs)
    t_cls_da = ds["t"].isel(hybrid=-1)
    rh_cls_da = xr.full_like(ds["sp"], 0.75)
    cls_ref = diagnose_cape_cin(
        ds["t"],
        ds["q"],
        surface_pressure=ds["sp"],
        hybrid_coefficients=(ak, bk),
        parcel="cls",
        t_cls=t_cls_da,
        p_cls=ds["sp"],
        rh_cls=rh_cls_da,
        auto_stream=False,
    )
    cls_str = diagnose_cape_cin(
        ds_lazy["t"],
        ds_lazy["q"],
        surface_pressure=ds_lazy["sp"],
        hybrid_coefficients=(ak, bk),
        parcel="cls",
        t_cls=ds_lazy["t"].isel(hybrid=-1),
        p_cls=ds_lazy["sp"],
        rh_cls=xr.DataArray(
            da.from_array(np.full(st["sp"].shape, 0.75, dtype=dtype), chunks=(1, 3, 4)),
            dims=("time", "y", "x"),
        ),
        max_mem=512,
    )
    for var_f in ("cape", "cin", "lcl_pressure", "lfc_pressure", "el_pressure", "tcvs"):
        np.testing.assert_allclose(
            cls_str[var_f].values,
            cls_ref[var_f].values,
            rtol=rtol,
            atol=1e-4,
            equal_nan=True,
            err_msg=f"cls:{var_f}",
        )
    for var_i in ("lcl_level", "lfc_level", "el_level"):
        np.testing.assert_array_equal(
            cls_str[var_i].values, cls_ref[var_i].values, err_msg=f"cls:{var_i}"
        )

    from fullpos import StreamingCapeCinAccumulator

    cape_acc = StreamingCapeCinAccumulator.hybrid(
        ak,
        bk,
        st["sp"].astype(np.float64).reshape(-1),
        top_pressure_pa=0.0,
        input_itemsize=np.dtype(dtype).itemsize,
    )
    t_flat = np.ascontiguousarray(
        st["t"].transpose(0, 2, 3, 1).reshape(-1, 16), dtype=dtype
    )
    q_flat = np.ascontiguousarray(
        st["q"].transpose(0, 2, 3, 1).reshape(-1, 16), dtype=dtype
    )
    for ks, ke in ((12, 16), (8, 12), (4, 8), (0, 4)):
        if cape_acc.update(ks, ke, t_flat[:, ks:ke], q_flat[:, ks:ke]):
            break
    cape_acc_res = cape_acc.finalize(consume=True)
    for var_f in ("cape", "cin", "lcl_pressure", "lfc_pressure", "el_pressure"):
        got_v = np.asarray(cape_acc_res[var_f], dtype=dtype).reshape(st["sp"].shape)
        np.testing.assert_allclose(
            got_v,
            cc_ref[var_f].values,
            rtol=rtol,
            atol=1e-4,
            equal_nan=True,
            err_msg=var_f,
        )
    for var_i in ("lcl_level", "lfc_level", "el_level"):
        got_i = np.asarray(cape_acc_res[var_i], dtype=np.int32).reshape(st["sp"].shape)
        np.testing.assert_array_equal(got_i, cc_ref[var_i].values, err_msg=var_i)

    # 3. SRH exact early-exit streaming
    su = xr.DataArray(np.full((3, 3, 4), 4.0, dtype=dtype), dims=("time", "y", "x"))
    sv = xr.DataArray(np.full((3, 3, 4), 2.0, dtype=dtype), dims=("time", "y", "x"))
    srh_ref = diagnose_srh(
        ds["u"],
        ds["v"],
        orography_geopotential=orog_da,
        temperature=ds["t"],
        specific_humidity=ds["q"],
        surface_pressure=ds["sp"],
        hybrid_coefficients=(ak, bk),
        storm_u=su,
        storm_v=sv,
    )
    srh_str = diagnose_srh(
        ds_lazy["u"],
        ds_lazy["v"],
        orography_geopotential=orog_da,
        temperature=ds_lazy["t"],
        specific_humidity=ds_lazy["q"],
        surface_pressure=ds_lazy["sp"],
        hybrid_coefficients=(ak, bk),
        storm_u=su,
        storm_v=sv,
        auto_stream=True,
    )
    for k in ("srh", "storm_u", "storm_v"):
        np.testing.assert_allclose(
            srh_str[k].values, srh_ref[k].values, rtol=rtol, atol=1e-4, err_msg=k
        )
    srh_br_ref = diagnose_srh(
        ds["u"],
        ds["v"],
        orography_geopotential=orog_da,
        temperature=ds["t"],
        specific_humidity=ds["q"],
        surface_pressure=ds["sp"],
        hybrid_coefficients=(ak, bk),
        storm_motion="bunkers_right",
        auto_stream=False,
    )
    srh_br_str = diagnose_srh(
        ds_lazy["u"],
        ds_lazy["v"],
        orography_geopotential=orog_da,
        temperature=ds_lazy["t"],
        specific_humidity=ds_lazy["q"],
        surface_pressure=ds_lazy["sp"],
        hybrid_coefficients=(ak, bk),
        storm_motion="bunkers_right",
        auto_stream=True,
    )
    for k in ("srh", "storm_u", "storm_v"):
        np.testing.assert_allclose(
            srh_br_str[k].values,
            srh_br_ref[k].values,
            rtol=rtol,
            atol=1e-4,
            err_msg=f"bunkers:{k}",
        )

    # 4. Per-column thermodynamic kernels under tight resource_budget(max_mem=512)
    p3d = xr.DataArray(
        np.broadcast_to(
            np.linspace(10000.0, 100000.0, 16)[None, :, None, None], st["t"].shape
        ).astype(dtype),
        dims=("time", "hybrid", "y", "x"),
    )
    wb_ref = diagnose_wet_bulb_potential_temperature(ds["t"], ds["q"], pressure=p3d)
    cs_ref = cap_saturation_humidity(ds["t"], ds["q"], pressure=p3d)
    ge_ref = gpept(ds["t"], pressure=p3d)
    gi_ref = gpiet(ds["t"], ds["q"], pressure=p3d)
    tv_ref = ctvtot(ds["t"], ds["q"])

    with resource_budget(max_mem=512):
        wb_b = diagnose_wet_bulb_potential_temperature(
            ds_lazy["t"], ds_lazy["q"], pressure=p3d, num_threads=2
        )
        cs_b = cap_saturation_humidity(ds_lazy["t"], ds_lazy["q"], pressure=p3d)
        ge_b = gpept(ds_lazy["t"], pressure=p3d)
        gi_b = gpiet(ds_lazy["t"], ds_lazy["q"], pressure=p3d)
        tv_b = ctvtot(ds_lazy["t"], ds_lazy["q"])
        tv_np = ctvtot(st["t"], st["q"])
    np.testing.assert_allclose(wb_b.values, wb_ref.values, rtol=1e-12)
    np.testing.assert_allclose(cs_b.values, cs_ref.values, rtol=1e-12)
    np.testing.assert_allclose(ge_b.values, ge_ref.values, rtol=1e-12)
    np.testing.assert_allclose(gi_b.values, gi_ref.values, rtol=1e-12)
    np.testing.assert_allclose(tv_b.values, tv_ref.values, rtol=1e-12)
    np.testing.assert_allclose(tv_np, tv_ref.values, rtol=1e-12)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_weather_streaming_and_lazy_slabbing(dtype) -> None:
    xr = pytest.importorskip("xarray")
    da = pytest.importorskip("dask.array")

    st = _make_atmos_state(nt=3, ny=3, nx=4, dtype=np.dtype(dtype))
    ak, bk = st["ak"], st["bk"]
    sp_da = xr.DataArray(
        da.from_array(st["sp"], chunks=(1, 3, 4)), dims=("time", "y", "x")
    )
    u10 = st["u"][:, -1, :, :] * 0.5
    v10 = st["v"][:, -1, :, :] * 0.5

    grib_attrs = {"GRIB_pv": np.concatenate([ak, bk]).tolist()}
    t_spy, t_calls = _track_dask_chunks(
        xr.DataArray(
            da.from_array(st["t"], chunks=(1, 4, 3, 4)),
            dims=("time", "hybrid", "y", "x"),
            attrs=grib_attrs,
        )
    )
    cc_dask = xr.DataArray(
        da.from_array(st["cc"], chunks=(1, 4, 3, 4)),
        dims=("time", "hybrid", "y", "x"),
        attrs=grib_attrs,
    )
    q_dask = xr.DataArray(
        da.from_array(st["q"], chunks=(1, 4, 3, 4)),
        dims=("time", "hybrid", "y", "x"),
        attrs=grib_attrs,
    )
    u_dask = xr.DataArray(
        da.from_array(st["u"], chunks=(1, 4, 3, 4)),
        dims=("time", "hybrid", "y", "x"),
        attrs=grib_attrs,
    )
    v_dask = xr.DataArray(
        da.from_array(st["v"], chunks=(1, 4, 3, 4)),
        dims=("time", "hybrid", "y", "x"),
        attrs=grib_attrs,
    )
    u10_dask = xr.DataArray(
        da.from_array(u10, chunks=(1, 3, 4)), dims=("time", "y", "x")
    )
    v10_dask = xr.DataArray(
        da.from_array(v10, chunks=(1, 3, 4)), dims=("time", "y", "x")
    )

    ds_lazy = xr.Dataset(
        {
            "t": t_spy,
            "cc": cc_dask,
            "q": q_dask,
            "u": u_dask,
            "v": v_dask,
            "u10": u10_dask,
            "v10": v10_dask,
            "sp": sp_da,
            "z": xr.DataArray(st["orog"], dims=("y", "x")),
        },
        coords={"hybrid": np.arange(1, 17)},
        attrs=grib_attrs,
    )
    rtol = 1e-4 if dtype == np.float32 else 1e-10

    # 1. Freezing level
    fz_ref = diagnose_freezing_level(
        st["t"],
        specific_humidity=st["q"],
        ak=ak,
        bk=bk,
        surface_pressure=st["sp"],
        z_sfc=st["orog"] / 9.80665,
        axis=1,
    )
    fz_xr = diagnose_freezing_level(ds_lazy, num_threads=2)
    assert len(t_calls) >= 3
    assert all(shape[0] <= 1 and shape[1] <= 4 for shape in t_calls)
    np.testing.assert_allclose(
        fz_xr["height"].values, fz_ref["height"], rtol=rtol, atol=1e-3, equal_nan=True
    )
    np.testing.assert_allclose(
        fz_xr["height_above_orography"].values,
        fz_ref["height_above_orography"],
        rtol=rtol,
        atol=1e-3,
        equal_nan=True,
    )
    np.testing.assert_allclose(
        fz_xr["pressure"].values,
        fz_ref["pressure"],
        rtol=rtol,
        atol=1.0,
        equal_nan=True,
    )

    # 2. Cloud base
    cb_ref = diagnose_cloud_base(
        st["cc"],
        temperature=st["t"],
        specific_humidity=st["q"],
        ak=ak,
        bk=bk,
        surface_pressure=st["sp"],
        z_sfc=st["orog"] / 9.80665,
        axis=1,
    )
    cb_xr = diagnose_cloud_base(
        ds_lazy, auto_stream=True, chunks={"time": 1, "hybrid": 4}
    )
    for key in (
        "cloud_base",
        "ceiling",
        "cloud_base_above_orography",
        "ceiling_above_orography",
        "cloud_base_pressure",
        "ceiling_pressure",
    ):
        np.testing.assert_allclose(
            cb_xr[key].values,
            cb_ref[key],
            rtol=rtol,
            atol=1e-2,
            equal_nan=True,
            err_msg=key,
        )

    # 3. Wind gust (2D lazy + tight max_mem AND 3D hybrid StreamingWindGustAccumulator)
    wg2_ref = diagnose_wind_gust(u10, v10)
    wg2_xr = diagnose_wind_gust(u10_dask, v10_dask, chunks={"time": 1})
    wg2_mem = diagnose_wind_gust(u10, v10, max_mem=128)
    np.testing.assert_allclose(wg2_xr.values, wg2_ref, rtol=rtol)
    np.testing.assert_allclose(wg2_mem, wg2_ref, rtol=rtol)

    wg3_ref = diagnose_wind_gust(
        u10,
        v10,
        u=st["u"],
        v=st["v"],
        ak=ak,
        bk=bk,
        surface_pressure=st["sp"],
        axis=1,
        auto_stream=False,
    )
    wg3_np = diagnose_wind_gust(
        u10,
        v10,
        u=st["u"],
        v=st["v"],
        ak=ak,
        bk=bk,
        surface_pressure=st["sp"],
        axis=1,
        auto_stream=True,
        chunks=4,
    )
    wg3_xr = diagnose_wind_gust(
        ds_lazy, u=ds_lazy["u"], v=ds_lazy["v"], chunks={"time": 1, "hybrid": 4}
    )
    np.testing.assert_allclose(wg3_np, wg3_ref, rtol=rtol)
    np.testing.assert_allclose(wg3_xr.values, wg3_ref, rtol=rtol)
    assert np.all(wg3_np >= np.hypot(u10, v10) - 1e-6)

    # 4. Precipitation type (dry-bulb and wet-bulb with dry q=0 column against monolithic)
    pt_ref = diagnose_precipitation_type(
        st["t"], ak=ak, bk=bk, surface_pressure=st["sp"], use_wet_bulb=False, axis=1
    )
    pt_np = diagnose_precipitation_type(
        st["t"],
        ak=ak,
        bk=bk,
        surface_pressure=st["sp"],
        use_wet_bulb=False,
        axis=1,
        auto_stream=True,
        chunks=4,
    )
    pt_xr = diagnose_precipitation_type(
        ds_lazy["t"],
        surface_pressure=ds_lazy["sp"],
        hybrid_coefficients=(ak, bk),
        use_wet_bulb=False,
        auto_stream=True,
        chunks={"time": 1, "hybrid": 4},
    )
    assert pt_np.dtype == np.int32 and pt_xr.dtype == np.int32
    assert pt_np.shape == pt_ref.shape and pt_xr.shape == pt_ref.shape
    np.testing.assert_array_equal(pt_np, pt_ref)
    np.testing.assert_array_equal(pt_xr.values, pt_ref)

    q_dry_col = st["q"].copy()
    q_dry_col[:, :, 0, 0] = 0.0
    q_dry_da = xr.DataArray(
        da.from_array(q_dry_col, chunks=(1, 4, 3, 4)),
        dims=("time", "hybrid", "y", "x"),
        attrs=grib_attrs,
    )
    pt_wb_ref = diagnose_precipitation_type(
        st["t"],
        specific_humidity=q_dry_col,
        ak=ak,
        bk=bk,
        surface_pressure=st["sp"],
        use_wet_bulb=True,
        axis=1,
        auto_stream=False,
    )
    pt_wb_np = diagnose_precipitation_type(
        st["t"],
        specific_humidity=q_dry_col,
        ak=ak,
        bk=bk,
        surface_pressure=st["sp"],
        use_wet_bulb=True,
        axis=1,
        auto_stream=True,
        chunks=4,
    )
    pt_wb_xr = diagnose_precipitation_type(
        ds_lazy["t"],
        specific_humidity=q_dry_da,
        surface_pressure=ds_lazy["sp"],
        hybrid_coefficients=(ak, bk),
        use_wet_bulb=True,
        auto_stream=True,
        chunks={"time": 1, "hybrid": 4},
    )
    assert np.all((pt_wb_ref >= 0) & (pt_wb_ref <= 12))
    np.testing.assert_array_equal(pt_wb_np, pt_wb_ref)
    np.testing.assert_array_equal(pt_wb_xr.values, pt_wb_ref)


def test_remap_927_resource_budget_and_chunking() -> None:
    xr = pytest.importorskip("xarray")
    da = pytest.importorskip("dask.array")

    st = _make_atmos_state(nt=3, ny=4, nx=4)
    ak, bk = st["ak"], st["bk"]
    ak_tgt = np.linspace(0.0, 1.0, 9) * 1000.0
    bk_tgt = np.linspace(0.0, 1.0, 9) ** 1.5
    bk_tgt[0], bk_tgt[-1] = 0.0, 1.0

    # apache_pressure_interpolate NumPy batched vs unbatched
    t_ref, u_ref, v_ref, q_ref = apache_pressure_interpolate(
        st["t"],
        st["u"],
        st["v"],
        st["q"],
        ak,
        bk,
        st["sp"],
        target_ak=ak_tgt,
        target_bk=bk_tgt,
        axis=1,
    )
    t_b, u_b, v_b, q_b = apache_pressure_interpolate(
        st["t"],
        st["u"],
        st["v"],
        st["q"],
        ak,
        bk,
        st["sp"],
        target_ak=ak_tgt,
        target_bk=bk_tgt,
        axis=1,
        chunk_size=5,
        max_mem=1024,
        num_threads=2,
    )
    np.testing.assert_allclose(t_b, t_ref, rtol=1e-12)
    np.testing.assert_allclose(u_b, u_ref, rtol=1e-12)
    np.testing.assert_allclose(q_b, q_ref, rtol=1e-12)

    # remap_model_levels_3d Dataset with lazy Dask chunks & tight max_mem
    grib_attrs = {"GRIB_pv": np.concatenate([ak, bk]).tolist()}
    t_spy, t_calls = _track_dask_chunks(
        xr.DataArray(
            da.from_array(st["t"], chunks=(1, 16, 4, 4)),
            dims=("time", "hybrid", "lat", "lon"),
            attrs=grib_attrs,
        )
    )
    ds_eager = xr.Dataset(
        {
            "t": xr.DataArray(
                st["t"], dims=("time", "hybrid", "lat", "lon"), attrs=grib_attrs
            ),
            "u": xr.DataArray(st["u"], dims=("time", "hybrid", "lat", "lon")),
            "v": xr.DataArray(st["v"], dims=("time", "hybrid", "lat", "lon")),
            "q": xr.DataArray(st["q"], dims=("time", "hybrid", "lat", "lon")),
            "sp": xr.DataArray(st["sp"], dims=("time", "lat", "lon")),
            "z": xr.DataArray(st["orog"], dims=("lat", "lon")),
        },
        coords={
            "hybrid": np.arange(1, 17),
            "lat": np.linspace(-30.0, 30.0, 4),
            "lon": np.linspace(0.0, 90.0, 4),
        },
        attrs=grib_attrs,
    )
    ds_lazy = ds_eager.copy()
    ds_lazy["t"] = t_spy

    out_ref = remap_model_levels_3d(
        ds_eager,
        target_hybrid_coefficients=(ak_tgt, bk_tgt),
        target_orography=st["orog"] + 2500.0,
    )
    out_str = remap_model_levels_3d(
        ds_lazy,
        target_hybrid_coefficients=(ak_tgt, bk_tgt),
        target_orography=st["orog"] + 2500.0,
        chunks={"time": 1},
        chunk_size=4,
        max_mem=2048,
        num_threads=2,
    )
    assert len(t_calls) >= 3
    assert all(shape[0] <= 1 for shape in t_calls)
    np.testing.assert_allclose(out_str["t"].values, out_ref["t"].values, rtol=1e-12)
    np.testing.assert_allclose(out_str["sp"].values, out_ref["sp"].values, rtol=1e-12)


def test_sl3d_chunking_and_unused_var_avoidance() -> None:
    xr = pytest.importorskip("xarray")
    da = pytest.importorskip("dask.array")

    ny, nx, nlev = 6, 8, 8
    lats = np.linspace(-75.0, 75.0, ny)
    lons = np.linspace(0.0, 315.0, nx)
    plevs = np.linspace(20000.0, 100000.0, nlev)
    nt = 3

    rng = np.random.default_rng(7)
    t_arr = rng.normal(260.0, 10.0, size=(nt, nlev, ny, nx))

    def _poison_block(arr):
        raise AssertionError("unused Dataset variable must not be materialized!")

    poison_dask = da.from_array(
        np.zeros_like(t_arr), chunks=(1, nlev, ny, nx)
    ).map_blocks(_poison_block, dtype=np.float64)
    t_spy, t_calls = _track_dask_chunks(
        xr.DataArray(
            da.from_array(t_arr, chunks=(1, nlev, ny, nx)),
            dims=("time", "plev", "lat", "lon"),
        )
    )

    ds = xr.Dataset(
        {
            "t": t_spy,
            "unused_poison": xr.DataArray(
                poison_dask, dims=("time", "plev", "lat", "lon")
            ),
        },
        coords={"plev": plevs, "lat": lats, "lon": lons},
    )
    q_lat = np.linspace(-40.0, 40.0, 10)
    q_lon = np.linspace(10.0, 200.0, 10)
    q_lev = np.linspace(30000.0, 90000.0, 10)

    # interpolate_3d_points batched over time + point chunks
    ds_eager = xr.Dataset(
        {"t": xr.DataArray(t_arr, dims=("time", "plev", "lat", "lon"))},
        coords=ds.coords,
    )
    pt_ref = interpolate_3d_points(
        ds_eager, q_lat, q_lon, q_lev, vertical_coord="pressure", variables=["t"]
    )
    pt_bat = interpolate_3d_points(
        ds,
        q_lat,
        q_lon,
        q_lev,
        vertical_coord="pressure",
        variables=["t"],
        chunks={"time": 1},
        chunk_size=4,
        max_mem=512,
        num_threads=2,
    )
    assert len(t_calls) >= 3
    assert all(shape[0] <= 1 for shape in t_calls)
    np.testing.assert_allclose(pt_bat["t"].values, pt_ref["t"].values, rtol=1e-12)

    # sample_trajectories avoiding unused_poison
    traj_lat = np.broadcast_to(q_lat[:4, None], (4, nt))
    traj_lon = np.broadcast_to(q_lon[:4, None], (4, nt))
    traj_lev = np.broadcast_to(q_lev[:4, None], (4, nt))
    tr_ref = sample_trajectories(
        ds_eager,
        traj_lat,
        traj_lon,
        traj_lev,
        vertical_coord="pressure",
        variables=["t"],
    )
    tr_bat = sample_trajectories(
        ds,
        traj_lat,
        traj_lon,
        traj_lev,
        vertical_coord="pressure",
        variables=["t"],
        chunk_size=2,
        max_mem=512,
        num_threads=2,
    )
    np.testing.assert_allclose(tr_bat["t"].values, tr_ref["t"].values, rtol=1e-12)
