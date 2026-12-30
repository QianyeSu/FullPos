"""Streaming vs monolithic parity tests for ocean, conservative remap, and vertical interp accumulators."""

from __future__ import annotations

import inspect

import numpy as np
import pytest

import fullpos as fp
from fullpos import _fullpos_rs as rs
from fullpos._vertical.streaming import (
    StreamingConservativeRemapAccumulator,
    StreamingOceanVerticalAccumulator,
    StreamingVerticalInterpAccumulator,
)

# ---------------------------------------------------------------------------
# #199: StreamingOceanVerticalAccumulator parity
# ---------------------------------------------------------------------------


def test_ocean_streaming_clamp_dry_top_pchip_and_interior_nan_parity() -> None:
    """Verify Clamp, bottom_depth, positive_down=False, dry-top PCHIP, and interior NaN gaps."""
    z = np.array([10.0, 20.0, 40.0, 70.0, 90.0, 110.0, 140.0, 170.0], dtype=np.float64)
    vals = np.array(
        [
            [20.0, 18.0, 15.0, 12.0, 10.0, 8.0, 6.0, 5.0],
            [np.nan, np.nan, 16.0, 13.0, np.nan, 9.0, 7.0, 5.5],
            [np.nan, np.nan, np.nan, 11.5, np.nan, np.nan, np.nan, np.nan],
        ],
        dtype=np.float64,
    )
    bottom = np.array([100.0, 180.0, 150.0], dtype=np.float64)
    dst = np.array([2.0, 25.0, 55.0, 70.0, 95.0, 120.0, 185.0], dtype=np.float64)

    for method in ("linear", "pchip"):
        for extrapolate in ("nan", "clamp"):
            mono = fp.ocean_vertical_interpolate(
                vals,
                target="depth",
                source_depth=z,
                levels=dst,
                bathymetry=bottom,
                method=method,
                extrapolate=extrapolate,
                positive="down",
                axis=1,
            )
            acc = StreamingOceanVerticalAccumulator.create(
                "depth",
                ncol=vals.shape[0],
                nlev=z.size,
                dst_coords=dst,
                bottom_depth=bottom,
                positive_down=True,
                method=method,
                extrapolate=extrapolate,
            )
            for ks, ke in [(0, 3), (3, 5), (5, 8)]:
                acc.update(ks, ke, vals[:, ks:ke], z[ks:ke])
            np.testing.assert_allclose(
                acc.finalize(), mono, rtol=1e-12, atol=1e-12, equal_nan=True
            )

    # positive_down=False with descending surface-to-bottom coordinates
    z_up = -z
    dst_up = -dst
    mono_up = fp.ocean_vertical_interpolate(
        vals,
        target="depth",
        source_depth=z_up,
        levels=dst_up,
        bathymetry=bottom,
        method="pchip",
        extrapolate="clamp",
        positive="up",
        axis=1,
    )
    acc_up = StreamingOceanVerticalAccumulator.create(
        "depth",
        ncol=vals.shape[0],
        nlev=z.size,
        dst_coords=dst_up,
        bottom_depth=bottom,
        positive_down=False,
        method="pchip",
        extrapolate="clamp",
    )
    for ks, ke in [(0, 4), (4, 8)]:
        acc_up.update(ks, ke, vals[:, ks:ke], z_up[ks:ke])
    np.testing.assert_allclose(
        acc_up.finalize(), mono_up, rtol=1e-12, atol=1e-12, equal_nan=True
    )


def test_ocean_streaming_isopycnal_clamp_and_nan_gap_parity() -> None:
    """Verify Isopycnal streaming Clamp, inversions, and interior NaN gaps match monolithic."""
    z = np.array([0.0, 10.0, 30.0, 60.0, 100.0, 150.0], dtype=np.float64)
    z_2col = np.broadcast_to(z, (2, z.size)).copy()
    temp = np.array(
        [
            [22.0, 20.0, 17.0, 13.0, 9.0, 6.0],
            [21.0, 22.5, 20.0, np.nan, 12.0, 8.0],
        ],
        dtype=np.float64,
    )
    sal = np.full_like(temp, 35.0)
    rho = fp.ocean_potential_density(temp, sal, p_ref=0.0, eos="teos10")
    target_sig = np.array([23.0, 25.0, 26.2, 29.0], dtype=np.float64)
    bottom = np.array([200.0, 200.0], dtype=np.float64)

    for inv_mode in ("monotone_envelope", "first_crossing", "deepest_crossing"):
        mono = fp.ocean_vertical_interpolate(
            z_2col,
            target="isopycnal",
            density=rho,
            levels=target_sig,
            method="linear",
            inversion_mode=inv_mode,
            extrapolate="clamp",
            axis=1,
        )
        acc = StreamingOceanVerticalAccumulator.create(
            "isopycnal",
            ncol=2,
            nlev=z.size,
            dst_coords=target_sig,
            bottom_depth=bottom,
            positive_down=True,
            extrapolate="clamp",
            eos="teos10",
            p_ref=0.0,
            inversion_mode=inv_mode,
        )
        for ks, ke in [(0, 3), (3, 6)]:
            acc.update(
                ks,
                ke,
                z_2col[:, ks:ke],
                z[ks:ke],
                temp=temp[:, ks:ke],
                sal=sal[:, ks:ke],
            )
        np.testing.assert_allclose(
            acc.finalize(), mono, rtol=1e-12, atol=1e-12, equal_nan=True
        )


def test_ocean_streaming_default_inversion_mode_matches_first_crossing() -> None:
    """Verify StreamingOceanVerticalAccumulator.create defaults inversion_mode to first_crossing (#185)."""
    assert (
        inspect.signature(StreamingOceanVerticalAccumulator.create)
        .parameters["inversion_mode"]
        .default
        == "first_crossing"
    )
    assert (
        inspect.signature(rs.StreamingOceanVerticalAccumulator.create)
        .parameters["inversion_mode"]
        .default
        == "first_crossing"
    )
    assert (
        inspect.signature(fp.ocean_vertical_interpolate)
        .parameters["inversion_mode"]
        .default
        == "first_crossing"
    )

    # Profile with a surface density inversion: first_crossing intersects at z=5 m,
    # whereas monotone_envelope clamps the running max density and outcrops target_sig[0].
    z = np.array([0.0, 10.0, 20.0, 30.0], dtype=np.float64)
    vals = z[None, :].copy()
    temp = np.array([[20.0, 22.0, 18.0, 15.0]], dtype=np.float64)
    sal = np.full_like(temp, 35.0)
    rho = fp.ocean_potential_density(temp, sal, p_ref=0.0, eos="teos10")
    target_sig = np.array(
        [0.5 * (rho[0, 0] + rho[0, 1]), 0.5 * (rho[0, 2] + rho[0, 3])],
        dtype=np.float64,
    )

    mono_default = fp.ocean_vertical_interpolate(
        vals,
        target="isopycnal",
        density=rho,
        levels=target_sig,
        method="linear",
        extrapolate="nan",
        axis=1,
        auto_stream=False,
    )
    acc_default = StreamingOceanVerticalAccumulator.create(
        "isopycnal",
        ncol=1,
        nlev=z.size,
        dst_coords=target_sig,
        positive_down=True,
        method="linear",
        extrapolate="nan",
        eos="teos10",
        p_ref=0.0,
    )
    acc_default.update(0, 2, vals[:, :2], z[:2], temp=temp[:, :2], sal=sal[:, :2])
    acc_default.update(2, 4, vals[:, 2:], z[2:], temp=temp[:, 2:], sal=sal[:, 2:])
    got_default = acc_default.finalize()
    np.testing.assert_allclose(
        got_default, mono_default, rtol=1e-12, atol=1e-12, equal_nan=True
    )

    acc_env = StreamingOceanVerticalAccumulator.create(
        "isopycnal",
        ncol=1,
        nlev=z.size,
        dst_coords=target_sig,
        positive_down=True,
        method="linear",
        extrapolate="nan",
        eos="teos10",
        p_ref=0.0,
        inversion_mode="monotone_envelope",
    )
    acc_env.update(0, 2, vals[:, :2], z[:2], temp=temp[:, :2], sal=sal[:, :2])
    acc_env.update(2, 4, vals[:, 2:], z[2:], temp=temp[:, 2:], sal=sal[:, 2:])
    got_env = acc_env.finalize()
    np.testing.assert_allclose(got_default[0, 0], 5.0, rtol=1e-12, atol=1e-12)
    assert np.isnan(got_env[0, 0])


# ---------------------------------------------------------------------------
# #200 & #230: StreamingConservativeRemapAccumulator NaN isolation & descending PPM
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("oob", ["nan", "renormalize", "clamp"])
@pytest.mark.parametrize("method", ["conservative", "conservative_ppm"])
def test_conservative_remap_streaming_single_nan_isolation_parity(
    oob: str, method: str
) -> None:
    """Verify single/interior/bottom NaNs isolate cleanly across oob policies without column poisoning."""
    p_src = np.linspace(0.0, 100_000.0, 11, dtype=np.float64)
    p_tgt = np.array(
        [0.0, 12_000.0, 25_000.0, 40_000.0, 55_000.0, 72_000.0, 90_000.0, 110_000.0]
    )
    q = np.array(
        [
            [210.0, 220.0, 230.0, 240.0, np.nan, 260.0, 270.0, 280.0, 290.0, 300.0],
            [np.nan] * 10,
            [np.nan, 220.0, 235.0, 250.0, 265.0, 280.0, 295.0, 310.0, np.nan, np.nan],
            [105.0, 115.0, 125.0, 135.0, 145.0, 155.0, 165.0, 175.0, 185.0, 195.0],
        ],
        dtype=np.float64,
    )

    mono = fp.vertical_conservative_remap(
        q,
        source_half_pressures=p_src,
        target_half_pressures=p_tgt,
        method=method,
        out_of_bounds=oob,
        auto_stream=False,
    )
    streamed = fp.vertical_conservative_remap(
        q,
        source_half_pressures=p_src,
        target_half_pressures=p_tgt,
        method=method,
        out_of_bounds=oob,
        auto_stream=True,
    )
    np.testing.assert_allclose(streamed, mono, rtol=1e-12, atol=1e-12, equal_nan=True)

    acc_method = "pwc" if method == "conservative" else "ppm"
    acc = StreamingConservativeRemapAccumulator.pressures(
        ncol=q.shape[0],
        nlev=q.shape[1],
        tgt_p_half=p_tgt,
        src_p_half_1d=p_src,
        method=acc_method,
        out_of_bounds=oob,
    )
    for ks, ke in [(0, 3), (3, 7), (7, 10)]:
        acc.update(ks, ke, q[:, ks:ke])
    np.testing.assert_allclose(
        acc.finalize(), mono, rtol=1e-12, atol=1e-12, equal_nan=True
    )


def test_conservative_remap_ppm_ascending_vs_descending_parity() -> None:
    """Verify PPM reproduces affine profiles and matches monolithic for descending source pressures."""
    src_p_asc = np.array(
        [0.0, 20_000.0, 50_000.0, 80_000.0, 100_000.0], dtype=np.float64
    )
    src_p_desc = src_p_asc[::-1].copy()
    q_asc = np.array(
        [
            [10_000.0, 35_000.0, 65_000.0, 90_000.0],  # affine q(p) = p
            [2.0, 8.0, 18.0, 3.0],  # curved non-monotonic profile
        ],
        dtype=np.float64,
    )
    q_desc = q_asc[:, ::-1].copy()
    tgt_p = np.array(
        [0.0, 15_000.0, 50_000.0, 60_000.0, 80_000.0, 100_000.0], dtype=np.float64
    )

    mono_asc = fp.vertical_conservative_remap(
        q_asc,
        source_half_pressures=src_p_asc,
        target_half_pressures=tgt_p,
        method="ppm",
        auto_stream=False,
    )
    mono_desc = fp.vertical_conservative_remap(
        q_desc,
        source_half_pressures=src_p_desc,
        target_half_pressures=tgt_p,
        method="ppm",
        auto_stream=False,
    )
    stream_desc = fp.vertical_conservative_remap(
        q_desc,
        source_half_pressures=src_p_desc,
        target_half_pressures=tgt_p,
        method="ppm",
        auto_stream=True,
    )
    np.testing.assert_allclose(
        mono_desc, mono_asc, rtol=1e-12, atol=1e-12, equal_nan=True
    )
    np.testing.assert_allclose(
        stream_desc, mono_desc, rtol=1e-12, atol=1e-12, equal_nan=True
    )

    # Exact linear reconstruction on split cells [50000, 60000] and [60000, 80000]
    np.testing.assert_allclose(
        stream_desc[0, 2:4], [55_000.0, 70_000.0], rtol=1e-12, atol=1e-12
    )

    # Strided 3D chunked pressures + mixed per-column target ordering
    n_outer, n_inner, nlev, nout = 2, 3, 6, 4
    rng = np.random.default_rng(230)
    src_3d_asc = np.broadcast_to(
        np.linspace(0.0, 100_000.0, nlev + 1)[None, :, None],
        (n_outer, nlev + 1, n_inner),
    ).copy()
    src_3d_desc = src_3d_asc[:, ::-1, :].copy()
    q_3d_desc = rng.uniform(200.0, 320.0, size=(n_outer, nlev, n_inner))
    tgt_2d = np.array(
        [
            [0.0, 25_000.0, 50_000.0, 75_000.0, 100_000.0],
            [100_000.0, 75_000.0, 50_000.0, 25_000.0, 0.0],
        ]
        * 3,
        dtype=np.float64,
    )
    tgt_3d = np.moveaxis(tgt_2d.reshape(n_outer, n_inner, nout + 1), -1, 1).copy()
    mono_3d = fp.vertical_conservative_remap(
        q_3d_desc,
        source_half_pressures=src_3d_desc,
        target_half_pressures=tgt_3d,
        method="ppm",
        axis=1,
        auto_stream=False,
    )
    acc = StreamingConservativeRemapAccumulator.pressures(
        ncol=n_outer * n_inner,
        nlev=nlev,
        tgt_p_half=tgt_2d,
        method="ppm",
        out_of_bounds="renormalize",
    )
    for ks, ke in [(0, 2), (2, 4), (4, 6)]:
        acc.update(
            ks, ke, q_3d_desc[:, ks:ke, :], src_p_half=src_3d_desc[:, ks : ke + 1, :]
        )
    got_3d = np.moveaxis(acc.finalize().reshape(n_outer, n_inner, nout), -1, 1)
    np.testing.assert_allclose(got_3d, mono_3d, rtol=1e-12, atol=1e-12, equal_nan=True)

    # Reversed hybrid (ak, bk)
    ak_rev = np.array([0.0, 50_000.0, 30_000.0, 10_000.0, 0.0], dtype=np.float64)
    bk_rev = np.array([1.0, 0.3, 0.1, 0.0, 0.0], dtype=np.float64)
    ps = np.array([100_000.0, 95_000.0], dtype=np.float64)
    q_h = np.array(
        [[90.0, 70.0, 40.0, 15.0], [85.0, 60.0, 30.0, 10.0]], dtype=np.float64
    )
    mono_h = fp.vertical_conservative_remap(
        q_h,
        hybrid_coefficients=(ak_rev, bk_rev),
        surface_pressure=ps,
        target_half_pressures=tgt_p,
        method="ppm",
        auto_stream=False,
    )
    stream_h = fp.vertical_conservative_remap(
        q_h,
        hybrid_coefficients=(ak_rev, bk_rev),
        surface_pressure=ps,
        target_half_pressures=tgt_p,
        method="ppm",
        auto_stream=True,
    )
    np.testing.assert_allclose(stream_h, mono_h, rtol=1e-12, atol=1e-12, equal_nan=True)


# ---------------------------------------------------------------------------
# #247: StreamingVerticalInterpAccumulator Ppuv/validation/Ppgeop parity
# ---------------------------------------------------------------------------


def test_vertical_interp_ppuv_nlev2_missing_f1_and_validation_parity() -> None:
    """Verify Ppuv nlev=2 top extrapolation, missing f1 error, and ps/ak/bk validation."""
    ak2 = np.array([10_000.0, 50_000.0, 0.0], dtype=np.float64)
    bk2 = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    ps = np.array([100_000.0, 96_000.0], dtype=np.float64)
    u2 = np.array([[10.0, 20.0], [12.0, 24.0]], dtype=np.float64)
    v2 = np.array([[-5.0, 5.0], [-3.0, 7.0]], dtype=np.float64)
    t2 = np.array([[240.0, 285.0], [238.0, 282.0]], dtype=np.float64)
    q2 = np.array([[1.0e-5, 1.0e-2], [2.0e-5, 8.0e-3]], dtype=np.float64)
    orog = np.array([0.0, 500.0], dtype=np.float64)
    targets = np.array(
        [5_000.0, 30_000.0, 55_000.0, 90_000.0, 102_000.0], dtype=np.float64
    )

    # 1. Ppuv nlev=2 parity (both single-chunk and 2-chunk bottom-up)
    u_mono, v_mono = rs.pressure_ppuv(u2, v2, ak2, bk2, ps, targets)
    acc_uv = StreamingVerticalInterpAccumulator.hybrid("ppuv", ak2, bk2, ps, targets)
    acc_uv.update(1, 2, u2[:, 1:2], v2[:, 1:2])
    acc_uv.update(0, 1, u2[:, 0:1], v2[:, 0:1])
    u_st, v_st = acc_uv.finalize()
    np.testing.assert_allclose(u_st, u_mono, rtol=1e-11, atol=1e-12, equal_nan=True)
    np.testing.assert_allclose(v_st, v_mono, rtol=1e-11, atol=1e-12, equal_nan=True)

    # Also check Ppq, Ppt, Ppgeop for nlev=2 including ak[0]=0.0
    ak2_zero = np.array([0.0, 50_000.0, 0.0], dtype=np.float64)
    u_m0, v_m0 = rs.pressure_ppuv(u2, v2, ak2_zero, bk2, ps, targets)
    acc_uv0 = StreamingVerticalInterpAccumulator.hybrid(
        "ppuv", ak2_zero, bk2, ps, targets
    )
    acc_uv0.update(1, 2, u2[:, 1:2], v2[:, 1:2])
    acc_uv0.update(0, 1, u2[:, 0:1], v2[:, 0:1])
    u_s0, v_s0 = acc_uv0.finalize()
    np.testing.assert_allclose(u_s0, u_m0, rtol=1e-11, atol=1e-12, equal_nan=True)
    np.testing.assert_allclose(v_s0, v_m0, rtol=1e-11, atol=1e-12, equal_nan=True)

    q_mono = rs.pressure_ppq(q2, ak2_zero, bk2, ps, targets)
    acc_q = StreamingVerticalInterpAccumulator.hybrid("ppq", ak2_zero, bk2, ps, targets)
    acc_q.update(1, 2, q2[:, 1:2])
    acc_q.update(0, 1, q2[:, 0:1])
    np.testing.assert_allclose(
        acc_q.finalize(), q_mono, rtol=1e-11, atol=1e-12, equal_nan=True
    )

    t_mono = rs.pressure_ppt(t2, ak2_zero, bk2, ps, targets)
    acc_t = StreamingVerticalInterpAccumulator.hybrid("ppt", ak2_zero, bk2, ps, targets)
    acc_t.update(1, 2, t2[:, 1:2])
    acc_t.update(0, 1, t2[:, 0:1])
    np.testing.assert_allclose(
        acc_t.finalize(), t_mono, rtol=1e-11, atol=1e-12, equal_nan=True
    )

    z_mono = rs.pressure_ppgeop(
        t2, ak2_zero, bk2, ps, orog, targets, specific_humidity=q2
    )
    acc_z = StreamingVerticalInterpAccumulator.hybrid(
        "ppgeop", ak2_zero, bk2, ps, targets, orog=orog
    )
    acc_z.update(1, 2, t2[:, 1:2], q2[:, 1:2])
    acc_z.update(0, 1, t2[:, 0:1], q2[:, 0:1])
    np.testing.assert_allclose(
        acc_z.finalize(), z_mono, rtol=1e-11, atol=1e-12, equal_nan=True
    )

    # 2. Ppuv with f1=None must raise ValueError
    acc_no_v = StreamingVerticalInterpAccumulator.hybrid("ppuv", ak2, bk2, ps, targets)
    with pytest.raises(ValueError, match="Ppuv"):
        acc_no_v.update(0, 2, u2)

    # 3. Invalid ps masks per-column to NaN; non-monotonic and reversed (ak, bk) remain rejected
    ak_rev = np.array([0.0, 50_000.0, 20_000.0, 0.0], dtype=np.float64)
    bk_rev = np.array([1.0, 0.2, 0.0, 0.0], dtype=np.float64)
    ak_bad = np.array([0.0, 60_000.0, 10_000.0, 0.0], dtype=np.float64)
    bk_bad = np.array([0.0, 0.0, 0.2, 1.0], dtype=np.float64)

    for ps_invalid in (
        np.array([-100.0, 100_000.0], dtype=np.float64),
        np.array([0.0, 100_000.0], dtype=np.float64),
        np.array([np.nan, 100_000.0], dtype=np.float64),
    ):
        q_m_inv = rs.pressure_ppq(q2, ak2, bk2, ps_invalid, targets)
        acc_q_inv = StreamingVerticalInterpAccumulator.hybrid(
            "ppq", ak2, bk2, ps_invalid, targets
        )
        acc_q_inv.update(1, 2, q2[:, 1:2])
        acc_q_inv.update(0, 1, q2[:, 0:1])
        q_s_inv = acc_q_inv.finalize()
        assert np.all(np.isnan(q_s_inv[0]))
        np.testing.assert_allclose(
            q_s_inv, q_m_inv, rtol=1e-11, atol=1e-12, equal_nan=True
        )

        t_m_inv = rs.pressure_ppt(t2, ak2, bk2, ps_invalid, targets)
        acc_t_inv = StreamingVerticalInterpAccumulator.hybrid(
            "ppt", ak2, bk2, ps_invalid, targets
        )
        acc_t_inv.update(1, 2, t2[:, 1:2])
        acc_t_inv.update(0, 1, t2[:, 0:1])
        t_s_inv = acc_t_inv.finalize()
        assert np.all(np.isnan(t_s_inv[0]))
        np.testing.assert_allclose(
            t_s_inv, t_m_inv, rtol=1e-11, atol=1e-12, equal_nan=True
        )

        u_m_inv, v_m_inv = rs.pressure_ppuv(u2, v2, ak2, bk2, ps_invalid, targets)
        acc_uv_inv = StreamingVerticalInterpAccumulator.hybrid(
            "ppuv", ak2, bk2, ps_invalid, targets
        )
        acc_uv_inv.update(1, 2, u2[:, 1:2], v2[:, 1:2])
        acc_uv_inv.update(0, 1, u2[:, 0:1], v2[:, 0:1])
        u_s_inv, v_s_inv = acc_uv_inv.finalize()
        assert np.all(np.isnan(u_s_inv[0])) and np.all(np.isnan(v_s_inv[0]))
        np.testing.assert_allclose(
            u_s_inv, u_m_inv, rtol=1e-11, atol=1e-12, equal_nan=True
        )
        np.testing.assert_allclose(
            v_s_inv, v_m_inv, rtol=1e-11, atol=1e-12, equal_nan=True
        )

        z_m_inv = rs.pressure_ppgeop(
            t2, ak2, bk2, ps_invalid, orog, targets, specific_humidity=q2
        )
        acc_z_inv = StreamingVerticalInterpAccumulator.hybrid(
            "ppgeop", ak2, bk2, ps_invalid, targets, orog=orog
        )
        acc_z_inv.update(1, 2, t2[:, 1:2], q2[:, 1:2])
        acc_z_inv.update(0, 1, t2[:, 0:1], q2[:, 0:1])
        z_s_inv = acc_z_inv.finalize()
        assert np.all(np.isnan(z_s_inv[0]))
        np.testing.assert_allclose(
            z_s_inv, z_m_inv, rtol=1e-11, atol=1e-12, equal_nan=True
        )

    for mode in ("ppq", "ppt", "ppuv", "ppgeop"):
        with pytest.raises(ValueError):
            StreamingVerticalInterpAccumulator.hybrid(mode, ak_bad, bk_bad, ps, targets)
        with pytest.raises(ValueError):
            StreamingVerticalInterpAccumulator.hybrid(mode, ak_rev, bk_rev, ps, targets)
