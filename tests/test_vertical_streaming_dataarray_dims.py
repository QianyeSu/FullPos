"""Regression tests for DataArray dimension preservation, alignment, and shape validation in streaming accumulators."""

from __future__ import annotations

import subprocess
import sys

import numpy as np
import pytest

import fullpos as fp
from fullpos.errors import FullposDimensionError


def _build_hybrid_levels(nlev: int = 20) -> tuple[np.ndarray, np.ndarray]:
    ak = np.zeros(nlev + 1, dtype=np.float64)
    bk = np.zeros(nlev + 1, dtype=np.float64)
    for k in range(nlev + 1):
        eta = k / nlev
        if k <= 4:
            ak[k] = 100.0 + eta * 12_000.0
            bk[k] = 0.0
        else:
            sig = (k - 4) / (nlev - 4)
            ak[k] = 2_500.0 * (1.0 - sig)
            bk[k] = 0.5 * sig + 0.5 * sig * sig
    ak[0] = 0.0
    bk[0] = 0.0
    ak[-1] = 0.0
    bk[-1] = 1.0
    return ak, bk


def _synthetic_atmosphere(ncol: int = 8, nlev: int = 20) -> dict[str, np.ndarray]:
    ak, bk = _build_hybrid_levels(nlev)
    j = np.arange(ncol, dtype=np.float64)
    ps = 96_000.0 + 4_500.0 * np.sin(0.7 * j)
    orog = 1_500.0 + 800.0 * np.cos(0.4 * j)
    p_half = ak[None, :] + bk[None, :] * ps[:, None]
    p_mid = 0.5 * (p_half[:, :-1] + p_half[:, 1:])
    sig = np.clip(p_mid / ps[:, None], 1e-3, 1.0)
    t = np.where(
        sig > 0.22,
        218.0 + 70.0 * (sig - 0.22) + 3.0 * np.sin(0.3 * j[:, None] + 4.0 * sig),
        218.0 + 18.0 * (0.22 - sig),
    )
    q = 0.015 * (sig**3) * (1.0 + 0.1 * np.cos(0.5 * j[:, None]))
    u = (
        5.0
        + 25.0 * (1.0 - sig)
        + 3.0 * np.sin(0.2 * np.arange(nlev)[None, :] + j[:, None])
    )
    v = -3.0 + 12.0 * (1.0 - sig) * np.cos(0.4 * j[:, None])
    return {
        "ak": ak,
        "bk": bk,
        "ps": ps,
        "orog": orog,
        "p_half": p_half,
        "p_mid": p_mid,
        "t": t,
        "q": q,
        "u": u,
        "v": v,
    }


def _bottom_up_ranges(nlev: int, cl: int) -> list[tuple[int, int]]:
    ranges = []
    stop = nlev
    while stop > 0:
        start = max(0, stop - cl)
        ranges.append((start, stop))
        stop = start
    return ranges


def test_streaming_dataarray_transposed_and_cubic_dims_column_integral() -> None:
    """Preserve and cross-align DataArray dims across transposed (2,3)/(3,2), square (4,4), and cubic (4,4,4) grids."""
    xr = pytest.importorskip("xarray")

    for nlat, nlon, nlev in ((2, 3, 5), (4, 4, 6), (4, 4, 4)):
        d = _synthetic_atmosphere(ncol=nlat * nlon, nlev=nlev)
        ak, bk = d["ak"], d["bk"]
        lat = np.linspace(-30.0, 30.0, nlat)
        lon = np.linspace(0.0, 270.0, nlon)
        lev = np.arange(nlev)

        ps_2d = d["ps"].reshape(nlat, nlon)
        phis_2d = d["orog"].reshape(nlat, nlon)
        q_3d = d["q"].reshape(nlat, nlon, nlev)
        t_3d = d["t"].reshape(nlat, nlon, nlev)
        u_3d = d["u"].reshape(nlat, nlon, nlev)
        v_3d = d["v"].reshape(nlat, nlon, nlev)
        p_top_2d = np.linspace(10_000.0, 30_000.0, nlat * nlon).reshape(nlat, nlon)
        p_bot_2d = np.linspace(80_000.0, 95_000.0, nlat * nlon).reshape(nlat, nlon)

        ps_da = xr.DataArray(
            ps_2d, dims=("lat", "lon"), coords={"lat": lat, "lon": lon}
        )
        phis_da = xr.DataArray(
            phis_2d, dims=("lat", "lon"), coords={"lat": lat, "lon": lon}
        )
        p_top_da = xr.DataArray(
            p_top_2d, dims=("lat", "lon"), coords={"lat": lat, "lon": lon}
        )
        p_bot_da = xr.DataArray(
            p_bot_2d, dims=("lat", "lon"), coords={"lat": lat, "lon": lon}
        )
        q_da = xr.DataArray(
            q_3d,
            dims=("lat", "lon", "level"),
            coords={"lat": lat, "lon": lon, "level": lev},
        )
        t_da = xr.DataArray(
            t_3d,
            dims=("lat", "lon", "level"),
            coords={"lat": lat, "lon": lon, "level": lev},
        )
        u_da = xr.DataArray(
            u_3d,
            dims=("lat", "lon", "level"),
            coords={"lat": lat, "lon": lon, "level": lev},
        )
        v_da = xr.DataArray(
            v_3d,
            dims=("lat", "lon", "level"),
            coords={"lat": lat, "lon": lon, "level": lev},
        )

        ref_tcwv = fp.StreamingColumnIntegralAccumulator.hybrid(
            "tcwv", ak, bk, ps_2d, p_top=p_top_2d, p_bottom=p_bot_2d
        )
        ref_tcwv.update_scalar(0, nlev, d["q"])
        expected_tcwv = ref_tcwv.finalize()

        for order in (
            ("lat", "lon", "level"),
            ("lon", "lat", "level"),
            ("level", "lon", "lat"),
            ("lon", "level", "lat"),
        ):
            acc = fp.StreamingColumnIntegralAccumulator.hybrid(
                "tcwv",
                ak,
                bk,
                ps_da,
                p_top=p_top_da.transpose("lon", "lat"),
                p_bottom=p_bot_da.transpose("lon", "lat"),
            )
            q_ord = q_da.transpose(*order)
            acc.update_scalar(0, nlev, q_ord)
            got = acc.finalize(as_xarray=True)
            assert got.dims == ("lat", "lon")
            np.testing.assert_allclose(
                got.values, expected_tcwv, rtol=1e-12, atol=1e-12
            )

        acc_scalar_bounds = fp.StreamingColumnIntegralAccumulator.hybrid(
            "tcwv", ak, bk, ps_da, p_top=20_000.0, p_bottom=90_000.0
        )
        acc_scalar_bounds.update_scalar(0, nlev, q_da.transpose("lon", "lat", "level"))
        ref_scalar_bounds = fp.StreamingColumnIntegralAccumulator.hybrid(
            "tcwv", ak, bk, ps_2d, p_top=20_000.0, p_bottom=90_000.0
        )
        ref_scalar_bounds.update_scalar(0, nlev, d["q"])
        np.testing.assert_allclose(
            acc_scalar_bounds.finalize(),
            ref_scalar_bounds.finalize(),
            rtol=1e-12,
            atol=1e-12,
        )

        ref_ce = fp.StreamingColumnIntegralAccumulator.hybrid(
            "column_energy", ak, bk, ps_2d, phis=phis_2d, has_q=True, has_ke=True
        )
        ref_ce.update_energy(0, nlev, d["t"], q=d["q"], u=d["u"], v=d["v"])
        expected_ce = ref_ce.finalize()

        acc_ce = fp.StreamingColumnIntegralAccumulator.hybrid(
            "column_energy",
            ak,
            bk,
            ps_da,
            phis=phis_da.transpose("lon", "lat"),
            has_q=True,
            has_ke=True,
        )
        for ks, ke in _bottom_up_ranges(nlev, 2):
            acc_ce.update_energy(
                ks,
                ke,
                t_da.isel(level=slice(ks, ke)).transpose("lon", "lat", "level"),
                q=q_da.isel(level=slice(ks, ke)).transpose("level", "lon", "lat"),
                u=u_da.isel(level=slice(ks, ke)).transpose("lon", "level", "lat"),
                v=v_da.isel(level=slice(ks, ke)),
            )
        got_ce = acc_ce.finalize()
        for k in ("dse", "mse", "ke"):
            np.testing.assert_allclose(got_ce[k], expected_ce[k], rtol=1e-12, atol=1e-6)

        p_half_3d = d["p_half"].reshape(nlat, nlon, nlev + 1)
        ph_da_hpa = xr.DataArray(
            p_half_3d / 100.0,
            dims=("lat", "lon", "half_level"),
            coords={"lat": lat, "lon": lon, "half_level": np.arange(nlev + 1)},
            attrs={"units": "hPa"},
        )
        ref_ph = fp.StreamingColumnIntegralAccumulator.half_pressure_chunked(
            "generic", nlat * nlon, nlev, ps=ps_2d
        )
        ref_ph.update_scalar(0, nlev, d["q"], p_chunk=d["p_half"])
        acc_ph = fp.StreamingColumnIntegralAccumulator.half_pressure_chunked(
            "generic", nlat * nlon, nlev, ps=ps_da
        )
        acc_ph.update_scalar(
            0,
            nlev,
            q_da.transpose("lon", "lat", "level"),
            p_chunk=ph_da_hpa.transpose("half_level", "lon", "lat"),
        )
        np.testing.assert_allclose(
            acc_ph.finalize(), ref_ph.finalize(), rtol=1e-12, atol=1e-12
        )

        p_half_1d = xr.DataArray(
            np.linspace(5_000.0, 100_000.0, nlev + 1),
            dims=("half_level",),
            attrs={"units": "Pa"},
        )
        ref_ph1d = fp.StreamingColumnIntegralAccumulator.half_pressure_chunked(
            "generic", nlat * nlon, nlev, ps=ps_2d
        )
        ref_ph1d.update_scalar(0, nlev, d["q"], p_chunk=p_half_1d.values)
        acc_ph1d = fp.StreamingColumnIntegralAccumulator.half_pressure_chunked(
            "generic", nlat * nlon, nlev, ps=ps_da
        )
        acc_ph1d.update_scalar(
            0, nlev, q_da.transpose("lon", "lat", "level"), p_chunk=p_half_1d
        )
        np.testing.assert_allclose(
            acc_ph1d.finalize(), ref_ph1d.finalize(), rtol=1e-12, atol=1e-12
        )

    d4 = _synthetic_atmosphere(ncol=16, nlev=4)
    ps_np = d4["ps"].reshape(4, 4)
    q_cubic_da = xr.DataArray(d4["q"].reshape(4, 4, 4), dims=("lat", "lon", "level"))
    ref_mix = fp.StreamingColumnIntegralAccumulator.hybrid(
        "tcwv", d4["ak"], d4["bk"], ps_np
    )
    ref_mix.update_scalar(0, 4, d4["q"])
    acc_mix = fp.StreamingColumnIntegralAccumulator.hybrid(
        "tcwv", d4["ak"], d4["bk"], ps_np
    )
    acc_mix.update_scalar(0, 4, q_cubic_da)
    np.testing.assert_allclose(
        acc_mix.finalize(), ref_mix.finalize(), rtol=1e-12, atol=1e-12
    )

    from fullpos._vertical.streaming import _reshape_chunk_Preserve_dtype

    q32_da = xr.DataArray(
        d4["q"].reshape(4, 4, 4).astype(np.float32),
        dims=("lat", "lon", "level"),
    ).transpose("lon", "lat", "level")
    reshaped = _reshape_chunk_Preserve_dtype(
        q32_da,
        ncol=16,
        expected_levels=4,
        spatial_dims=("lat", "lon"),
        spatial_shape=(4, 4),
    )
    assert reshaped.dtype == np.float32
    assert reshaped.shape == (16, 4)
    np.testing.assert_array_equal(reshaped, d4["q"].reshape(16, 4).astype(np.float32))


def test_streaming_dataarray_mismatched_dims_raise_value_error() -> None:
    """Mismatched DataArray spatial dims must raise FullposDimensionError/ValueError."""
    xr = pytest.importorskip("xarray")

    d = _synthetic_atmosphere(ncol=16, nlev=4)
    ak, bk = d["ak"], d["bk"]
    ps_da = xr.DataArray(d["ps"].reshape(4, 4), dims=("lat", "lon"))
    bad_surf = xr.DataArray(d["orog"].reshape(4, 4), dims=("y", "x"))
    bad_chunk = xr.DataArray(d["q"].reshape(4, 4, 4), dims=("y", "x", "level"))
    good_cubic = xr.DataArray(d["q"].reshape(4, 4, 4), dims=("lat", "lon", "level"))

    with pytest.raises(FullposDimensionError, match="spatial dims"):
        fp.StreamingColumnIntegralAccumulator.hybrid(
            "column_energy", ak, bk, ps_da, phis=bad_surf
        )
    with pytest.raises(FullposDimensionError, match="spatial dims"):
        fp.StreamingColumnIntegralAccumulator.hybrid(
            "tcwv", ak, bk, ps_da, p_top=bad_surf
        )
    with pytest.raises(FullposDimensionError, match="spatial dims"):
        fp.StreamingColumnIntegralAccumulator.hybrid(
            "tcwv", ak, bk, ps_da, p_bottom=bad_surf
        )
    with pytest.raises(FullposDimensionError, match="spatial dims"):
        fp.HydrostaticStreamState.new_hybrid(ak, bk, ps_da, phis=bad_surf)

    acc = fp.StreamingColumnIntegralAccumulator.hybrid("tcwv", ak, bk, ps_da)
    with pytest.raises(FullposDimensionError, match="spatial dims"):
        acc.update_scalar(0, 4, bad_chunk)

    acc_explicit = fp.StreamingColumnIntegralAccumulator.hybrid(
        "tcwv", ak, bk, ps_da, vertical_axis=2
    )
    with pytest.raises(
        FullposDimensionError, match="incompatible with expected spatial dims"
    ):
        acc_explicit.update_scalar(0, 4, bad_chunk)

    acc_wrong_ax = fp.StreamingColumnIntegralAccumulator.hybrid(
        "tcwv", ak, bk, ps_da, vertical_axis=1
    )
    with pytest.raises(
        FullposDimensionError, match="incompatible with expected spatial dims"
    ):
        acc_wrong_ax.update_scalar(0, 4, good_cubic)


def test_streaming_dataarray_same_dim_names_swapped_shape_rejected() -> None:
    """Reject equal-product (2, 3) vs (3, 2) DataArrays carrying the same dim names."""
    xr = pytest.importorskip("xarray")

    nlat, nlon, nlev = 2, 3, 6
    ncol = nlat * nlon
    d = _synthetic_atmosphere(ncol=ncol, nlev=nlev)
    ak, bk = d["ak"], d["bk"]

    ps_23 = xr.DataArray(d["ps"].reshape(2, 3), dims=("lat", "lon"))
    orog_32 = xr.DataArray(d["orog"].reshape(3, 2), dims=("lat", "lon"))
    bound_32 = xr.DataArray(np.full((3, 2), 50_000.0), dims=("lat", "lon"))
    q_32 = xr.DataArray(d["q"].reshape(3, 2, nlev), dims=("lat", "lon", "level"))
    q_32_t = q_32.transpose("lon", "lat", "level")
    u_23 = xr.DataArray(d["u"].reshape(2, 3, nlev), dims=("lat", "lon", "level"))
    v_23 = xr.DataArray(d["v"].reshape(2, 3, nlev), dims=("lat", "lon", "level"))
    q_23 = xr.DataArray(d["q"].reshape(2, 3, nlev), dims=("lat", "lon", "level"))
    t_23 = xr.DataArray(d["t"].reshape(2, 3, nlev), dims=("lat", "lon", "level"))
    t_32 = xr.DataArray(d["t"].reshape(3, 2, nlev), dims=("lat", "lon", "level"))
    du_32 = xr.DataArray(np.zeros((3, 2)), dims=("lat", "lon"))
    dv_23 = xr.DataArray(np.zeros((2, 3)), dims=("lat", "lon"))

    # Valid (2, 3) and transposed (3, 2) ("lon", "lat") inputs still succeed with exact parity
    ref_ok = fp.StreamingColumnIntegralAccumulator.hybrid(
        "tcwv", ak, bk, d["ps"].reshape(2, 3)
    )
    ref_ok.update_scalar(0, nlev, d["q"])
    acc_ok = fp.StreamingColumnIntegralAccumulator.hybrid("tcwv", ak, bk, ps_23)
    acc_ok.update_scalar(0, nlev, q_23.transpose("lon", "lat", "level"))
    np.testing.assert_allclose(
        acc_ok.finalize(), ref_ok.finalize(), rtol=1e-12, atol=1e-12
    )

    # Surface fields with same dim names ("lat", "lon") but swapped lengths (3, 2) vs (2, 3)
    with pytest.raises(FullposDimensionError, match="expected spatial shape"):
        fp.HydrostaticStreamState.new_hybrid(ak, bk, ps_23, phis=orog_32)
    with pytest.raises(FullposDimensionError, match="expected spatial shape"):
        fp.StreamingColumnIntegralAccumulator.hybrid(
            "column_energy", ak, bk, ps_23, phis=orog_32
        )
    with pytest.raises(FullposDimensionError, match="expected spatial shape"):
        fp.StreamingColumnIntegralAccumulator.hybrid(
            "tcwv", ak, bk, ps_23, p_top=bound_32
        )
    with pytest.raises(FullposDimensionError, match="expected spatial shape"):
        fp.StreamingColumnIntegralAccumulator.hybrid(
            "tcwv", ak, bk, ps_23, p_bottom=bound_32
        )
    with pytest.raises(FullposDimensionError, match="expected spatial shape"):
        fp.StreamingBudgetAccumulator.hybrid(ak, bk, ps_23, phis=orog_32)
    with pytest.raises(FullposDimensionError, match="expected spatial shape"):
        fp.StreamingBudgetAccumulator.pressure(
            ncol, nlev, phis=orog_32, spatial_dims=("lat", "lon"), spatial_shape=(2, 3)
        )
    with pytest.raises(FullposDimensionError, match="expected spatial shape"):
        fp.StreamingVerticalInterpAccumulator.hybrid(
            "ppgeop", ak, bk, ps_23, [50_000.0], orog=orog_32
        )
    with pytest.raises(FullposDimensionError, match="expected spatial shape"):
        fp.StreamingFreezingLevelAccumulator.hybrid(ak, bk, ps_23, z_sfc=orog_32)
    with pytest.raises(FullposDimensionError, match="expected spatial shape"):
        fp.StreamingSrhAccumulator.hybrid(ak, bk, ps_23, du_32, dv_23)
    with pytest.raises(FullposDimensionError, match="expected spatial shape"):
        fp.StreamingWindGustAccumulator.hybrid(ak, bk, ps_23, du_32, dv_23)
    with pytest.raises(FullposDimensionError, match="expected spatial shape"):
        fp.StreamingPrecipitationTypeAccumulator.hybrid(ak, bk, ps_23, t_sfc=orog_32)
    with pytest.raises(FullposDimensionError, match="expected spatial shape"):
        fp.StreamingCapeCinAccumulator.hybrid(ak, bk, ps_23, orog=orog_32)
    with pytest.raises(FullposDimensionError, match="expected spatial shape"):
        fp.StreamingTropopauseAccumulator.hybrid(ak, bk, ps_23, orog=orog_32)
    with pytest.raises(FullposDimensionError, match="expected spatial shape"):
        fp.StreamingConservativeRemapAccumulator.hybrid_to_hybrid(
            ak,
            bk,
            ps_23,
            ak,
            bk,
            ps_tgt=xr.DataArray(d["ps"].reshape(3, 2), dims=("lat", "lon")),
        )

    # 3D chunks with same dim names ("lat", "lon") but swapped lengths (3, 2) vs (2, 3)
    acc_ci = fp.StreamingColumnIntegralAccumulator.hybrid("tcwv", ak, bk, ps_23)
    with pytest.raises(FullposDimensionError, match="spatial shape"):
        acc_ci.update_scalar(0, nlev, q_32)
    with pytest.raises(FullposDimensionError, match="spatial shape"):
        acc_ci.update_scalar(0, nlev, q_32_t)

    acc_ci_exp = fp.StreamingColumnIntegralAccumulator.hybrid(
        "tcwv", ak, bk, ps_23, vertical_axis=2
    )
    with pytest.raises(FullposDimensionError, match="spatial shape"):
        acc_ci_exp.update_scalar(0, nlev, q_32)

    acc_bud = fp.StreamingBudgetAccumulator.hybrid(ak, bk, ps_23)
    with pytest.raises(FullposDimensionError, match="spatial shape"):
        acc_bud.update(0, nlev, u_23, v_23, q_32, t_23)
    acc_bud.update(0, nlev, u_23, v_23, q_23, t_23)
    with pytest.raises(FullposDimensionError, match="expected spatial shape"):
        acc_bud.finalize_budget(du_32, dv_23)
    mom_ds = acc_bud.finalize(as_xarray=True)
    with pytest.raises(FullposDimensionError, match="expected spatial shape"):
        fp.finalize_budget(mom_ds, du_32, dv_23)

    tgt_half = np.array([0.0, 30_000.0, 105_000.0])
    acc_cr = fp.StreamingConservativeRemapAccumulator.hybrid_to_pressures(
        ak, bk, ps_23, tgt_half
    )
    with pytest.raises(FullposDimensionError, match="spatial shape"):
        acc_cr.update(0, nlev, q_32)

    acc_vi = fp.StreamingVerticalInterpAccumulator.hybrid(
        "ppt", ak, bk, ps_23, [50_000.0]
    )
    with pytest.raises(FullposDimensionError, match="spatial shape"):
        acc_vi.update(0, nlev, t_32)

    acc_fz = fp.StreamingFreezingLevelAccumulator.hybrid(ak, bk, ps_23)
    with pytest.raises(FullposDimensionError, match="spatial shape"):
        acc_fz.update(0, nlev, t_32, q_23)

    acc_pt = fp.StreamingPrecipitationTypeAccumulator.hybrid(ak, bk, ps_23)
    with pytest.raises(FullposDimensionError, match="expected spatial shape"):
        acc_pt.update(0, nlev, t_23, precip=du_32, q=q_23)

    bd_23 = xr.DataArray(np.full((2, 3), 500.0), dims=("lat", "lon"))
    acc_oc = fp.StreamingOceanVerticalAccumulator.create(
        "depth", ncol, nlev, np.array([50.0, 200.0]), bottom_depth=bd_23
    )
    depth_1d = np.linspace(10.0, 400.0, nlev)
    with pytest.raises(FullposDimensionError, match="spatial shape"):
        acc_oc.update(0, nlev, t_32, depth_1d)


def test_streaming_sibling_accumulators_dataarray_dim_alignment() -> None:
    """Verify DataArray dim alignment across Budget, Remap, VerticalInterp, Ocean, and EarlyExit accumulators."""
    xr = pytest.importorskip("xarray")

    nlat, nlon, nlev = 2, 3, 12
    ncol = nlat * nlon
    d = _synthetic_atmosphere(ncol=ncol, nlev=nlev)
    ak, bk = d["ak"], d["bk"]
    ps_2d = d["ps"].reshape(nlat, nlon)
    orog_2d = d["orog"].reshape(nlat, nlon)
    zs_2d = orog_2d / 9.80665

    ps_da = xr.DataArray(ps_2d, dims=("lat", "lon"))
    orog_da_t = xr.DataArray(orog_2d, dims=("lat", "lon")).transpose("lon", "lat")
    zs_da_t = xr.DataArray(zs_2d, dims=("lat", "lon")).transpose("lon", "lat")
    u_da_t = xr.DataArray(
        d["u"].reshape(nlat, nlon, nlev), dims=("lat", "lon", "level")
    ).transpose("lon", "lat", "level")
    v_da_t = xr.DataArray(
        d["v"].reshape(nlat, nlon, nlev), dims=("lat", "lon", "level")
    ).transpose("level", "lon", "lat")
    q_da_t = xr.DataArray(
        d["q"].reshape(nlat, nlon, nlev), dims=("lat", "lon", "level")
    ).transpose("lon", "level", "lat")
    t_da_t = xr.DataArray(
        d["t"].reshape(nlat, nlon, nlev), dims=("lat", "lon", "level")
    ).transpose("lon", "lat", "level")
    du_2d = np.linspace(-0.2, 0.3, ncol).reshape(nlat, nlon)
    dv_2d = np.linspace(0.1, -0.4, ncol).reshape(nlat, nlon)
    du_da_t = xr.DataArray(du_2d, dims=("lat", "lon")).transpose("lon", "lat")
    dv_da_t = xr.DataArray(dv_2d, dims=("lat", "lon")).transpose("lon", "lat")

    ref_b = fp.StreamingBudgetAccumulator.hybrid(ak, bk, ps_2d, phis=orog_2d)
    ref_b.update(0, nlev, d["u"], d["v"], d["q"], d["t"])
    ref_b_fin = ref_b.finalize_budget(du_2d, dv_2d)

    got_b = fp.StreamingBudgetAccumulator.hybrid(ak, bk, ps_da, phis=orog_da_t)
    got_b.update(0, nlev, u_da_t, v_da_t, q_da_t, t_da_t)
    got_b_mom = got_b.finalize(as_xarray=True)
    got_b_fin = got_b.finalize_budget(du_da_t, dv_da_t)
    got_b_standalone = fp.finalize_budget(got_b_mom, du_da_t, dv_da_t)
    for k in ("f_h_u", "f_h_v", "f_total_u", "m_total_storage"):
        np.testing.assert_allclose(got_b_fin[k], ref_b_fin[k], rtol=1e-12, atol=1e-3)
        np.testing.assert_allclose(
            got_b_standalone[k], ref_b_fin[k], rtol=1e-12, atol=1e-3
        )

    tgt_half = np.array([0.0, 20_000.0, 60_000.0, 105_000.0])
    ref_cr = fp.StreamingConservativeRemapAccumulator.hybrid_to_pressures(
        ak, bk, ps_2d, tgt_half
    )
    ref_cr.update(0, nlev, d["q"])
    got_cr = fp.StreamingConservativeRemapAccumulator.hybrid_to_pressures(
        ak, bk, ps_da, tgt_half
    )
    got_cr.update(0, nlev, q_da_t)
    np.testing.assert_allclose(
        got_cr.finalize(), ref_cr.finalize(), rtol=1e-12, atol=1e-12
    )

    tgt_p = np.array([30_000.0, 70_000.0, 90_000.0])
    ref_vi = fp.StreamingVerticalInterpAccumulator.hybrid(
        "ppgeop", ak, bk, ps_2d, tgt_p, orog=orog_2d
    )
    ref_vi.update(0, nlev, d["t"])
    got_vi = fp.StreamingVerticalInterpAccumulator.hybrid(
        "ppgeop", ak, bk, ps_da, tgt_p, orog=orog_da_t
    )
    got_vi.update(0, nlev, t_da_t)
    np.testing.assert_allclose(
        got_vi.finalize(), ref_vi.finalize(), rtol=1e-12, atol=1e-9
    )

    ref_fz = fp.StreamingFreezingLevelAccumulator.hybrid(ak, bk, ps_2d, z_sfc=zs_2d)
    ref_fz.update(0, nlev, d["t"], d["q"])
    got_fz = fp.StreamingFreezingLevelAccumulator.hybrid(ak, bk, ps_da, z_sfc=zs_da_t)
    got_fz.update(0, nlev, t_da_t, q_da_t)
    np.testing.assert_allclose(
        got_fz.finalize()["height"], ref_fz.finalize()["height"], rtol=1e-12, atol=1e-9
    )

    su_2d = np.linspace(1.0, 4.0, ncol).reshape(nlat, nlon)
    sv_2d = np.linspace(-2.0, 2.0, ncol).reshape(nlat, nlon)
    su_da_t = xr.DataArray(su_2d, dims=("lat", "lon")).transpose("lon", "lat")
    sv_da_t = xr.DataArray(sv_2d, dims=("lat", "lon")).transpose("lon", "lat")
    ref_srh = fp.StreamingSrhAccumulator.hybrid(
        ak, bk, ps_2d, su_2d, sv_2d, orog=orog_2d
    )
    ref_srh.update(0, nlev, d["u"], d["v"], d["t"], d["q"])
    got_srh = fp.StreamingSrhAccumulator.hybrid(
        ak, bk, ps_da, su_da_t, sv_da_t, orog=orog_da_t
    )
    got_srh.update(0, nlev, u_da_t, v_da_t, t_da_t, q_da_t)
    np.testing.assert_allclose(
        got_srh.finalize()["srh"], ref_srh.finalize()["srh"], rtol=1e-12, atol=1e-9
    )

    ref_wg = fp.StreamingWindGustAccumulator.hybrid(ak, bk, ps_2d, su_2d, sv_2d)
    ref_wg.update(0, nlev, d["u"], d["v"])
    got_wg = fp.StreamingWindGustAccumulator.hybrid(ak, bk, ps_da, su_da_t, sv_da_t)
    got_wg.update(0, nlev, u_da_t, v_da_t)
    np.testing.assert_allclose(
        got_wg.finalize(), ref_wg.finalize(), rtol=1e-12, atol=1e-9
    )

    precip_2d = np.linspace(0.0, 5.0, ncol).reshape(nlat, nlon)
    precip_da_t = xr.DataArray(precip_2d, dims=("lat", "lon")).transpose("lon", "lat")
    t_sfc_2d = d["t"][:, -1].reshape(nlat, nlon)
    t_sfc_da_t = xr.DataArray(t_sfc_2d, dims=("lat", "lon")).transpose("lon", "lat")
    ref_pt = fp.StreamingPrecipitationTypeAccumulator.hybrid(
        ak, bk, ps_2d, t_sfc=t_sfc_2d
    )
    ref_pt.update(0, nlev, d["t"], precip=precip_2d, q=d["q"])
    got_pt = fp.StreamingPrecipitationTypeAccumulator.hybrid(
        ak, bk, ps_da, t_sfc=t_sfc_da_t
    )
    got_pt.update(0, nlev, t_da_t, precip=precip_da_t, q=q_da_t)
    np.testing.assert_array_equal(got_pt.finalize(), ref_pt.finalize())


def test_streaming_dataarray_dims_keeps_fullpos_grids_unloaded() -> None:
    """Verify streaming vertical dim validation does not eagerly load fullpos.grids."""
    code = "\n".join(
        [
            "import sys",
            "import numpy as np",
            "import fullpos as fp",
            "from fullpos._vertical.streaming import _flatten_surface",
            "assert 'fullpos.grids' not in sys.modules",
            "assert 'fullpos._grid_utils' not in sys.modules",
            "ak = np.array([0.0, 20000.0, 0.0], dtype=np.float64)",
            "bk = np.array([0.0, 0.5, 1.0], dtype=np.float64)",
            "ps = np.array([100000.0, 99000.0], dtype=np.float64)",
            "acc = fp.StreamingColumnIntegralAccumulator.hybrid('tcwv', ak, bk, ps)",
            "acc.update_scalar(0, 2, np.full((2, 2), 0.005))",
            "assert np.all(np.isfinite(acc.finalize()))",
            "assert 'fullpos.grids' not in sys.modules",
            "assert 'fullpos._grid_utils' not in sys.modules",
        ]
    )
    proc = subprocess.run(
        [sys.executable, "-B", "-c", code], capture_output=True, text=True, check=False
    )
    assert proc.returncode == 0, proc.stderr
    np.testing.assert_array_equal([proc.returncode], [0])
