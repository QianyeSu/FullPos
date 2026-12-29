from __future__ import annotations

import numpy as np
import pytest

import fullpos as fp
from fullpos import (
    StreamingMassStreamfunctionAccumulator,
    StreamingVerticalVelocityAccumulator,
    apache_pressure_interpolate,
    column_cumsum,
    mass_streamfunction,
    regular_latlon_grid,
    vertical_velocity,
)
from fullpos._fullpos_rs import (
    StreamingColumnCumsumAccumulator as RsStreamingColumnCumsumAccumulator,
)
from fullpos._fullpos_rs import (
    StreamingVerticalVelocityAccumulator as RsStreamingVerticalVelocityAccumulator,
)
from fullpos._fullpos_rs import (
    apache_remap_927,
    fpps_terrain_ps,
    vertical_velocity_continuity,
)

_RD = 287.0596736665907
_RETV = 461.5249933083879 / _RD - 1.0
_RG = 9.80665


def test_vvel_hybrid_half_streaming_parity_mre_184() -> None:
    """Issue #184: hybrid level_location='half' streaming matches batch across omega, w, sigma_dot."""
    xr = pytest.importorskip("xarray")

    ak = np.array([0.0, 2000.0, 8000.0, 0.0, 0.0], dtype=np.float64)
    bk = np.array([0.0, 0.0, 0.2, 0.6, 1.0], dtype=np.float64)
    coords = {"level": np.arange(4), "col": np.arange(2)}
    div = xr.DataArray(np.full((4, 2), 1e-5), dims=("level", "col"), coords=coords)
    ug = xr.DataArray(
        np.array([[1e-5, -2e-5], [2e-5, -1e-5], [3e-5, 0.0], [4e-5, 1e-5]]),
        dims=("level", "col"),
        coords=coords,
    )
    t = xr.DataArray(
        np.array([[220.0, 225.0], [240.0, 242.0], [265.0, 268.0], [290.0, 292.0]]),
        dims=("level", "col"),
        coords=coords,
    )
    q = xr.DataArray(np.full((4, 2), 0.005), dims=("level", "col"), coords=coords)
    ps = xr.DataArray(
        np.array([101325.0, 95000.0]), dims=("col",), coords={"col": coords["col"]}
    )
    dlnps_dt = xr.DataArray(
        np.array([1e-5, -1e-5]), dims=("col",), coords={"col": coords["col"]}
    )

    for out, extra in (("omega", {}), ("w", {}), ("sigma_dot", {"dlnps_dt": dlnps_dt})):
        batch = fp.vertical_velocity(
            div,
            u_grad_lnps=ug,
            temperature=t,
            specific_humidity=q,
            hybrid_coefficients=(ak, bk),
            surface_pressure=ps,
            output=out,
            level_location="half",
            auto_stream=False,
            **extra,
        )
        for chunk_sz in (1, 2, 4):
            streamed = fp.vertical_velocity(
                div,
                u_grad_lnps=ug,
                temperature=t,
                specific_humidity=q,
                hybrid_coefficients=(ak, bk),
                surface_pressure=ps,
                output=out,
                level_location="half",
                auto_stream=True,
                chunks={"level": chunk_sz},
                **extra,
            )
            np.testing.assert_allclose(
                batch.values, streamed.values, rtol=1e-11, atol=1e-12, equal_nan=True
            )

    # Nonzero top bk[0] > 0 exercises kh=0 evaluation for w and sigma_dot on 3D strided layout
    ak_nz = np.array([1000.0, 3000.0, 7000.0, 0.0, 0.0], dtype=np.float64)
    bk_nz = np.array([0.02, 0.1, 0.3, 0.7, 1.0], dtype=np.float64)
    div3 = np.broadcast_to(div.values[None, :, :], (2, 4, 2)).copy()
    ug3 = np.broadcast_to(ug.values[None, :, :], (2, 4, 2)).copy()
    t3 = np.broadcast_to(t.values[None, :, :], (2, 4, 2)).copy()
    t3[1, 0, 0] = np.nan
    q3 = np.broadcast_to(q.values[None, :, :], (2, 4, 2)).copy()
    ps3 = np.broadcast_to(ps.values[None, :], (2, 2)).copy()
    dt3 = np.broadcast_to(dlnps_dt.values[None, :], (2, 2)).copy()

    for out in ("omega", "w", "sigma_dot"):
        ref3 = vertical_velocity(
            div3,
            u_grad_lnps=ug3,
            dlnps_dt=dt3,
            temperature=t3,
            specific_humidity=q3,
            hybrid_coefficients=(ak_nz, bk_nz),
            surface_pressure=ps3,
            axis=1,
            output=out,
            level_location="half",
            auto_stream=False,
        )
        for cl in (1, 2):
            acc = StreamingVerticalVelocityAccumulator(
                div3.shape,
                axis=1,
                hybrid_coefficients=(ak_nz, bk_nz),
                surface_pressure=ps3,
                dlnps_dt=dt3,
                output=out,
                level_location="half",
            )
            pieces = [
                acc.update(
                    div3[:, ks : ks + cl, :],
                    u_grad_lnps_chunk=ug3[:, ks : ks + cl, :],
                    temperature_chunk=t3[:, ks : ks + cl, :],
                    specific_humidity_chunk=q3[:, ks : ks + cl, :],
                    k_start=ks,
                    k_stop=ks + cl,
                )
                for ks in range(0, 4, cl)
            ]
            np.testing.assert_allclose(
                np.concatenate(pieces, axis=1),
                ref3,
                rtol=1e-11,
                atol=1e-12,
                equal_nan=True,
            )


def test_vvel_empty_ncol_and_mixed_zero_top_186() -> None:
    """Issue #186: no OOB panic on ncol == 0 and per-column zero-top guard."""
    ak = np.array([0.0, 2000.0, 5000.0, 0.0], dtype=np.float64)
    bk = np.array([0.01, 0.1, 0.5, 1.0], dtype=np.float64)

    empty_2d = vertical_velocity(
        np.zeros((0, 3), dtype=np.float64),
        hybrid_coefficients=(ak, bk),
        surface_pressure=np.zeros((0,), dtype=np.float64),
        axis=-1,
    )
    assert empty_2d.shape == (0, 3)

    empty_3d = vertical_velocity(
        np.zeros((2, 3, 0), dtype=np.float64),
        hybrid_coefficients=(ak, bk),
        surface_pressure=np.zeros((2, 0), dtype=np.float64),
        axis=1,
        level_location="half",
    )
    assert empty_3d.shape == (2, 4, 0)

    # Mixed columns crossing top_pressure (0.01 * 101325 > 0.1 Pa vs 0.01 * 5 <= 0.1 Pa)
    ak_sig = np.zeros_like(ak)
    div = np.ones((2, 3), dtype=np.float64) * 1e-5
    out_mixed = vertical_velocity(
        div,
        hybrid_coefficients=(ak_sig, bk),
        surface_pressure=np.array([101325.0, 5.0]),
        axis=-1,
    )
    out_single = vertical_velocity(
        div[1:2],
        hybrid_coefficients=(ak_sig, bk),
        surface_pressure=np.array([5.0]),
        axis=-1,
    )
    np.testing.assert_allclose(
        out_mixed[1], out_single[0], rtol=1e-11, atol=1e-12, equal_nan=True
    )
    assert np.all(np.isfinite(out_mixed))

    acc_mix = StreamingVerticalVelocityAccumulator(
        div.shape,
        axis=-1,
        hybrid_coefficients=(ak_sig, bk),
        surface_pressure=np.array([101325.0, 5.0]),
    )
    acc_sng = StreamingVerticalVelocityAccumulator(
        div[1:2].shape,
        axis=-1,
        hybrid_coefficients=(ak_sig, bk),
        surface_pressure=np.array([5.0]),
    )
    s_mix = np.concatenate(
        [acc_mix.update(div[:, 0:1]), acc_mix.update(div[:, 1:3])], axis=1
    )
    s_sng = acc_sng.update(div[1:2])
    np.testing.assert_allclose(
        s_mix[1], s_sng[0], rtol=1e-11, atol=1e-12, equal_nan=True
    )
    np.testing.assert_allclose(s_mix, out_mixed, rtol=1e-11, atol=1e-12, equal_nan=True)

    # Zero surface pressure is rejected with ValueError, never an OOB panic
    with pytest.raises(ValueError, match="surface_pressure"):
        vertical_velocity(
            div,
            hybrid_coefficients=(ak, bk),
            surface_pressure=np.array([101325.0, 0.0]),
            axis=-1,
        )


def test_vvel_pressure_half_w_accuracy_and_nan_parity_188() -> None:
    """Issue #188: pressure-coord level_location='half', output='w' uses half-level p_h/T_h and kh=0 omega_to_w."""
    p_half = np.array(
        [10_000.0, 30_000.0, 60_000.0, 90_000.0, 100_000.0], dtype=np.float64
    )
    p_full = 0.5 * (p_half[:-1] + p_half[1:])
    div = np.full((2, 4, 3), -1.5e-5, dtype=np.float64)
    t = np.broadcast_to(
        np.array([210.0, 235.0, 260.0, 288.0])[None, :, None], (2, 4, 3)
    ).copy()
    t[0, 0, 0] = np.nan
    q = np.full((2, 4, 3), 0.008, dtype=np.float64)
    q[1, 0, 2] = np.nan

    # Analytical reference on half levels
    omega_half = vertical_velocity(
        div, half_pressures=p_half, axis=1, output="omega", level_location="half"
    )
    t_h = np.empty((2, 5, 3), dtype=np.float64)
    t_h[:, 0, :] = t[:, 0, :]
    t_h[:, 1:-1, :] = 0.5 * (t[:, :-1, :] + t[:, 1:, :])
    t_h[:, -1, :] = t[:, -1, :]
    q_h = np.empty((2, 5, 3), dtype=np.float64)
    q_h[:, 0, :] = q[:, 0, :]
    q_h[:, 1:-1, :] = 0.5 * (q[:, :-1, :] + q[:, 1:, :])
    q_h[:, -1, :] = q[:, -1, :]
    tv_h = t_h * (1.0 + _RETV * q_h)
    expected_w = -omega_half * _RD * tv_h / (_RG * p_half[None, :, None])

    w_batch = vertical_velocity(
        div,
        temperature=t,
        specific_humidity=q,
        half_pressures=p_half,
        axis=1,
        output="w",
        level_location="half",
        auto_stream=False,
    )
    np.testing.assert_allclose(
        w_batch, expected_w, rtol=1e-12, atol=1e-12, equal_nan=True
    )
    assert np.isnan(w_batch[0, 0, 0])
    assert np.isnan(w_batch[0, 1, 0])
    assert np.isnan(w_batch[1, 0, 2])
    assert np.isnan(w_batch[1, 1, 2])
    assert w_batch[0, 0, 1] == 0.0

    for cl in (1, 2):
        acc = StreamingVerticalVelocityAccumulator(
            div.shape,
            axis=1,
            half_pressures=p_half,
            output="w",
            level_location="half",
        )
        pieces = [
            acc.update(
                div[:, ks : ks + cl, :],
                temperature_chunk=t[:, ks : ks + cl, :],
                specific_humidity_chunk=q[:, ks : ks + cl, :],
                k_start=ks,
                k_stop=ks + cl,
            )
            for ks in range(0, 4, cl)
        ]
        np.testing.assert_allclose(
            np.concatenate(pieces, axis=1),
            w_batch,
            rtol=1e-12,
            atol=1e-12,
            equal_nan=True,
        )

    # Full-level pressure input with p_h[0] == 0.0 -> NaN at kh=0 via omega_to_w
    p_full_zero_top = np.array(
        [10_000.0, 30_000.0, 50_000.0, 70_000.0], dtype=np.float64
    )
    w_pf_batch = vertical_velocity(
        div,
        temperature=t,
        specific_humidity=q,
        pressure=p_full_zero_top,
        axis=1,
        output="w",
        level_location="half",
        auto_stream=False,
    )
    assert np.all(np.isnan(w_pf_batch[:, 0, :]))
    acc_pf = StreamingVerticalVelocityAccumulator(
        div.shape, axis=1, pressure=p_full_zero_top, output="w", level_location="half"
    )
    w_pf_stream = np.concatenate(
        [
            acc_pf.update(
                div[:, ks : ks + 2, :],
                temperature_chunk=t[:, ks : ks + 2, :],
                specific_humidity_chunk=q[:, ks : ks + 2, :],
                k_start=ks,
                k_stop=ks + 2,
            )
            for ks in range(0, 4, 2)
        ],
        axis=1,
    )
    np.testing.assert_allclose(
        w_pf_stream, w_pf_batch, rtol=1e-12, atol=1e-12, equal_nan=True
    )
    _ = p_full


def test_msf_bottom_up_truncation_and_is_full_extension_189_195_225() -> None:
    """Issues #189, #195, #225: TopDown vs BottomUp vs batch parity for straddling ps and is_full ps > p_hi[-1]."""
    # #225 MRE
    grid = regular_latlon_grid(
        latitudes=np.array([-15.0, 15.0]), longitudes=np.array([0.0, 180.0])
    )
    p_half = np.array([0.0, 50_000.0, 100_000.0], dtype=np.float64)
    v = np.full((2, 2, 2), _RG, dtype=np.float64)
    ps = np.full((2, 2), 60_000.0, dtype=np.float64)
    targets = np.array([25_000.0, 60_000.0, 60_001.0], dtype=np.float64)
    radius = 1.0 / (2.0 * np.pi)

    psi, _ = mass_streamfunction(
        v,
        axis="meridional",
        grid=grid,
        half_pressures=p_half,
        surface_pressure=ps,
        target_pressures=targets,
        radius=radius,
        below_surface="clamp",
        vertical_axis=0,
    )
    expected_lat15 = np.array([25_000.0, 60_000.0, 60_000.0]) * np.cos(np.deg2rad(15.0))
    np.testing.assert_allclose(psi[:, 0], expected_lat15, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(psi[:, 1], expected_lat15, rtol=1e-12, atol=1e-12)

    # #189 + #225: 3 layers with elevated terrain (ps straddling layer 1, layer 2 underground)
    p_half3 = np.array([0.0, 30_000.0, 60_000.0, 90_000.0], dtype=np.float64)
    v3 = np.full((3, 2, 2), _RG, dtype=np.float64)
    targets3 = np.array(
        [15_000.0, 35_000.0, 40_000.0, 40_001.0, 75_000.0], dtype=np.float64
    )
    for ps_val in (40_000.0, 55_000.0):
        ps3 = np.full((2, 2), ps_val, dtype=np.float64)
        for policy in ("mask", "clamp", "zero"):
            batch_psi, _ = mass_streamfunction(
                v3,
                grid=grid,
                half_pressures=p_half3,
                surface_pressure=ps3,
                target_pressures=targets3,
                radius=radius,
                below_surface=policy,
                vertical_axis=0,
            )
            for direction in ("top_down", "bottom_up"):
                acc = StreamingMassStreamfunctionAccumulator(
                    v3.shape,
                    vertical_axis=0,
                    grid=grid,
                    half_pressures=p_half3,
                    surface_pressure=ps3,
                    target_pressures=targets3,
                    radius=radius,
                    direction=direction,
                    below_surface=policy,
                )
                order = [(0, 1), (1, 2), (2, 3)]
                if direction == "bottom_up":
                    order.reverse()
                for ks, ke in order:
                    acc.update(v3[ks:ke], k_start=ks, k_stop=ke)
                got_psi, _ = acc.finalize()
                np.testing.assert_allclose(
                    got_psi, batch_psi, rtol=1e-12, atol=1e-12, equal_nan=True
                )

    # #195: is_full=True with ps > p_hi[-1], nonzero barotropic_wind, below_surface='mask' and 'clamp'
    p_full = np.array(
        [20_000.0, 50_000.0, 80_000.0], dtype=np.float64
    )  # p_hi[-1] = 95_000.0
    ps_high = np.full((2, 2), 102_000.0, dtype=np.float64)
    bw = np.full((2, 2), 0.5 * _RG, dtype=np.float64)
    targets_hi = np.array([15_000.0, 96_000.0, 102_000.0, 105_000.0], dtype=np.float64)
    for policy in ("mask", "clamp"):
        batch_hi, _ = mass_streamfunction(
            v3,
            grid=grid,
            pressure=p_full,
            surface_pressure=ps_high,
            target_pressures=targets_hi,
            radius=radius,
            below_surface=policy,
            barotropic_wind=bw,
            vertical_axis=0,
        )
        for direction in ("top_down", "bottom_up"):
            acc = StreamingMassStreamfunctionAccumulator(
                v3.shape,
                vertical_axis=0,
                grid=grid,
                pressure=p_full,
                surface_pressure=ps_high,
                target_pressures=targets_hi,
                radius=radius,
                direction=direction,
                below_surface=policy,
            )
            order = [(0, 2), (2, 3)] if direction == "top_down" else [(2, 3), (0, 2)]
            for ks, ke in order:
                acc.update(v3[ks:ke], k_start=ks, k_stop=ke)
            got_hi, _ = acc.finalize(barotropic_wind=bw)
            np.testing.assert_allclose(
                got_hi, batch_hi, rtol=1e-12, atol=1e-12, equal_nan=True
            )
        if policy == "mask":
            assert np.isfinite(batch_hi[1, 0]) and np.isfinite(batch_hi[2, 0])
            assert np.isnan(batch_hi[3, 0])


def test_layout_tuple_validation_mre_245() -> None:
    """Issue #245: remap_927.rs, remap_927.py, and circulation.rs reject mismatched 2D/3D layout tuples."""
    n_outer, nlev, n_inner, nout = 2, 4, 3, 2
    ak = np.array([0.0, 20000.0, 40000.0, 60000.0, 0.0], dtype=np.float64)
    bk = np.array([0.0, 0.0, 0.0, 0.2, 1.0], dtype=np.float64)
    ps = np.full((n_outer, n_inner), 100000.0, dtype=np.float64)
    t = np.linspace(220.0, 290.0, n_outer * nlev * n_inner, dtype=np.float64).reshape(
        n_outer, nlev, n_inner
    )
    tgt_ok = np.array(
        [
            [[30000.0, 40000.0, 50000.0], [70000.0, 80000.0, 90000.0]],
            [[35000.0, 45000.0, 55000.0], [75000.0, 85000.0, 95000.0]],
        ],
        dtype=np.float64,
    )
    tgt_bad_3d = tgt_ok.reshape(3, nout, 2)
    tgt_bad_2d = tgt_ok.reshape(n_outer * n_inner, nout)
    ps_bad_2d = ps.reshape(3, 2)

    out_ok = apache_pressure_interpolate(t, ak=ak, bk=bk, ps=ps, targets=tgt_ok, axis=1)
    assert out_ok[0].shape == (n_outer, nout, n_inner)

    for bad_tgt in (tgt_bad_3d, tgt_bad_2d):
        with pytest.raises(ValueError):
            apache_pressure_interpolate(t, ak=ak, bk=bk, ps=ps, targets=bad_tgt, axis=1)
        with pytest.raises(ValueError):
            apache_remap_927(t, ak, bk, ps, target_pressures=bad_tgt)

    with pytest.raises(ValueError):
        apache_pressure_interpolate(
            t, ak=ak, bk=bk, ps=ps_bad_2d, targets=tgt_ok, axis=1
        )
    with pytest.raises(ValueError):
        apache_remap_927(t, ak, bk, ps_bad_2d, target_pressures=tgt_ok)
    with pytest.raises(ValueError):
        apache_remap_927(
            t, ak, bk, ps, target_pressures=tgt_ok, source_orography=ps_bad_2d
        )
    with pytest.raises(ValueError):
        fpps_terrain_ps(t, ak, bk, ps_bad_2d, ps, ps)

    # vertical_velocity_continuity and StreamingVerticalVelocityAccumulator.update
    div = np.full((n_outer, nlev, n_inner), 1e-5, dtype=np.float64)
    temp_ok = np.linspace(
        210.0, 300.0, n_outer * nlev * n_inner, dtype=np.float64
    ).reshape(n_outer, nlev, n_inner)
    temp_wrong_2d = temp_ok.reshape(n_outer * n_inner, nlev)
    temp_wrong_3d = temp_ok.reshape(3, nlev, 2)

    w_ok = vertical_velocity_continuity(
        div, temperature=temp_ok, ak=ak, bk=bk, ps=ps.ravel(), output="w"
    )
    assert w_ok.shape == div.shape
    for bad_aux in (temp_wrong_2d, temp_wrong_3d):
        with pytest.raises(ValueError):
            vertical_velocity_continuity(
                div, temperature=bad_aux, ak=ak, bk=bk, ps=ps.ravel(), output="w"
            )
        with pytest.raises(ValueError):
            vertical_velocity_continuity(
                div, u_grad_lnps=bad_aux, ak=ak, bk=bk, ps=ps.ravel()
            )
        with pytest.raises(ValueError):
            vertical_velocity_continuity(
                div,
                temperature=temp_ok,
                specific_humidity=bad_aux,
                ak=ak,
                bk=bk,
                ps=ps.ravel(),
                output="w",
            )

    acc = RsStreamingVerticalVelocityAccumulator(
        n_outer, nlev, n_inner, ak=ak, bk=bk, ps=ps.ravel(), output="w", is_3d=True
    )
    for bad_aux in (temp_wrong_2d, temp_wrong_3d):
        with pytest.raises(ValueError):
            acc.update(div, temperature_chunk=bad_aux, k_start=0, k_stop=nlev)
        with pytest.raises(ValueError):
            acc.update(
                div,
                u_grad_lnps_chunk=bad_aux,
                temperature_chunk=temp_ok,
                k_start=0,
                k_stop=nlev,
            )
    w_stream = acc.update(div, temperature_chunk=temp_ok, k_start=0, k_stop=nlev)
    np.testing.assert_allclose(w_stream, w_ok, rtol=1e-13, atol=1e-13)


def test_empty_ncol_streaming_cumsum_and_vvel_shapes_254() -> None:
    """Issue #254: zero-panic and exact (n_outer, out_chunk_nlev, n_inner) shapes on ncol == 0."""
    p_full = np.array([20000.0, 50000.0, 80000.0, 100000.0], dtype=np.float64)
    ak = np.array([0.0, 2000.0, 5000.0, 0.0, 0.0], dtype=np.float64)
    bk = np.array([0.0, 0.0, 0.2, 0.6, 1.0], dtype=np.float64)

    for loc in ("full", "half"):
        extra = 1 if loc == "half" else 0
        # 1. n_inner == 0
        acc_inner0 = RsStreamingColumnCumsumAccumulator(
            n_outer=2, nlev=4, n_inner=0, p_full=p_full, level_location=loc, is_3d=True
        )
        c0 = acc_inner0.update(
            np.empty((2, 2, 0), dtype=np.float64), k_start=0, k_stop=2
        )
        c1 = acc_inner0.update(
            np.empty((2, 2, 0), dtype=np.float64), k_start=2, k_stop=4
        )
        assert c0.shape == (2, 2 + extra, 0)
        assert c1.shape == (2, 2, 0)
        assert acc_inner0.finalize().shape == (2, 0)

        # 2. n_outer == 0 (3D and 2D)
        acc_outer0_3d = RsStreamingColumnCumsumAccumulator(
            n_outer=0, nlev=4, n_inner=1, p_full=p_full, level_location=loc, is_3d=True
        )
        out0_3d = acc_outer0_3d.update(
            np.empty((0, 4, 1), dtype=np.float64), k_start=0, k_stop=4
        )
        mono_3d = column_cumsum(
            np.empty((0, 4, 1), dtype=np.float64),
            pressure=p_full,
            axis=1,
            level_location=loc,
        )
        assert out0_3d.shape == mono_3d.shape == (0, 4 + extra, 1)
        np.testing.assert_array_equal(out0_3d, mono_3d)

        acc_outer0_2d = RsStreamingColumnCumsumAccumulator(
            n_outer=0,
            nlev=4,
            n_inner=1,
            ak=ak,
            bk=bk,
            ps=np.empty((0,), dtype=np.float64),
            level_location=loc,
            is_3d=False,
        )
        out0_2d = acc_outer0_2d.update(
            np.empty((0, 4), dtype=np.float64), k_start=0, k_stop=4
        )
        mono_2d = column_cumsum(
            np.empty((0, 4), dtype=np.float64),
            hybrid_coefficients=(ak, bk),
            surface_pressure=np.empty((0,), dtype=np.float64),
            axis=1,
            level_location=loc,
        )
        assert out0_2d.shape == mono_2d.shape == (0, 4 + extra)

        # 3. StreamingVerticalVelocityAccumulator with n_inner == 0 and n_outer == 0
        vv0 = RsStreamingVerticalVelocityAccumulator(
            n_outer=2,
            nlev=4,
            n_inner=0,
            ak=ak,
            bk=bk,
            ps=np.empty((0,), dtype=np.float64),
            level_location=loc,
            is_3d=True,
        )
        vvc0 = vv0.update(np.empty((2, 2, 0), dtype=np.float64), k_start=0, k_stop=2)
        vvc1 = vv0.update(np.empty((2, 2, 0), dtype=np.float64), k_start=2, k_stop=4)
        assert vvc0.shape == (2, 2, 0)
        assert vvc1.shape == (2, 2 + extra, 0)
        assert vv0.finalize().shape == (2, 0)

        vv_out0 = StreamingVerticalVelocityAccumulator(
            (0, 4, 1), axis=1, pressure=p_full, level_location=loc
        )
        assert vv_out0.update(
            np.empty((0, 4, 1), dtype=np.float64), k_start=0, k_stop=4
        ).shape == (
            0,
            4 + extra,
            1,
        )
