"""Regression and parity tests for vertical column integrals and streaming accumulators."""

from __future__ import annotations

import warnings

import numpy as np
import pytest

import fullpos as fp
from fullpos._vertical.streaming import StreamingColumnIntegralAccumulator


def _sample_hybrid(nlev: int = 8) -> tuple[np.ndarray, np.ndarray]:
    eta = np.linspace(0.0, 1.0, nlev + 1, dtype=np.float64)
    bk = np.where(eta <= 0.25, 0.0, np.maximum((eta - 0.25) / 0.75, 0.0) ** 1.5)
    bk[0] = 0.0
    bk[-1] = 1.0
    ak = 100_000.0 * (eta - bk)
    ak = np.maximum(ak, 0.0)
    ak[0] = 0.0
    ak[-1] = 0.0
    return ak, bk


# ---------------------------------------------------------------------------
# Issue #191: FullPressures bottom-layer extension to surface_pressure
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("descending", [False, True])
@pytest.mark.parametrize("direction", ["top_down", "bottom_up"])
@pytest.mark.parametrize("layout", ["2d", "3d"])
def test_issue_191_full_pressure_extends_to_surface_pressure(
    descending: bool,
    direction: str,
    layout: str,
) -> None:
    p_asc = np.array(
        [10_000.0, 30_000.0, 55_000.0, 75_000.0, 90_000.0, 98_000.0], dtype=np.float64
    )
    # Extrapolated bottom edge is 98_000 + 0.5*(98_000 - 90_000) = 102_000 Pa.
    p_1d = p_asc[::-1].copy() if descending else p_asc
    nlev = p_1d.size
    n_outer, n_inner = (2, 3) if layout == "3d" else (6, 1)
    ncol = n_outer * n_inner

    ps = np.array(
        [105_000.0, 108_500.0, 102_500.0, 95_000.0, 106_000.0, 103_200.0],
        dtype=np.float64,
    )
    vals_2d = (
        np.ones((ncol, nlev), dtype=np.float64)
        + 0.1 * np.arange(nlev, dtype=np.float64)[None, :]
    )
    if layout == "3d":
        vals = np.ascontiguousarray(
            vals_2d.reshape(n_outer, n_inner, nlev).transpose(0, 2, 1)
        )
        ps_in = ps.reshape(n_outer, n_inner)
        v_axis = 1
        p_nd = np.broadcast_to(p_1d[None, :, None], (n_outer, nlev, n_inner)).copy()
    else:
        vals = vals_2d
        ps_in = ps
        v_axis = -1
        p_nd = np.broadcast_to(p_1d[None, :], (ncol, nlev)).copy()

    mono_1d = fp.column_integral(
        vals, pressure=p_1d, surface_pressure=ps_in, axis=v_axis
    )
    mono_nd = fp.column_integral(
        vals, pressure=p_nd, surface_pressure=ps_in, axis=v_axis
    )
    np.testing.assert_allclose(mono_nd, mono_1d, rtol=1e-12, atol=1e-12, equal_nan=True)

    # FullPressures1D streaming accumulator
    acc_1d = StreamingColumnIntegralAccumulator.full_pressure_1d(
        "generic", ncol, p_1d, ps=ps
    )
    for ks, ke in ((0, 2), (2, 4), (4, 6)):
        sl = (
            (slice(None), slice(ks, ke), slice(None))
            if layout == "3d"
            else (slice(None), slice(ks, ke))
        )
        acc_1d.update_scalar(ks, ke, vals[sl])
    np.testing.assert_allclose(
        acc_1d.finalize().reshape(mono_1d.shape),
        mono_1d,
        rtol=1e-12,
        atol=1e-12,
        equal_nan=True,
    )

    # FullPressuresChunked streaming accumulator (1D and N-D p_chunk)
    chunks = (
        ((0, 2), (2, 4), (4, 6))
        if direction == "top_down"
        else ((4, 6), (2, 4), (0, 2))
    )
    for p_is_1d in (True, False):
        acc_ch = StreamingColumnIntegralAccumulator.full_pressure_chunked(
            "generic", ncol, nlev, direction=direction, ps=ps
        )
        for ks, ke in chunks:
            sl = (
                (slice(None), slice(ks, ke), slice(None))
                if layout == "3d"
                else (slice(None), slice(ks, ke))
            )
            p_c = p_1d[ks:ke] if p_is_1d else p_nd[sl]
            acc_ch.update_scalar(ks, ke, vals[sl], p_chunk=p_c)
        np.testing.assert_allclose(
            acc_ch.finalize().reshape(mono_1d.shape),
            mono_1d,
            rtol=1e-12,
            atol=1e-12,
            equal_nan=True,
        )


def test_issue_191_xarray_auto_stream_parity_ps_gt_col_bot() -> None:
    xr = pytest.importorskip("xarray")
    p_asc = np.array([15_000.0, 40_000.0, 70_000.0, 95_000.0], dtype=np.float64)
    # col_bot = 107_500.0 < ps
    ps = np.array([[110_000.0, 112_000.0], [108_000.0, 92_000.0]], dtype=np.float64)
    ones = np.ones((4, 2, 2), dtype=np.float64)
    for p_1d in (p_asc, p_asc[::-1].copy()):
        da = xr.DataArray(ones, dims=("level", "y", "x"), coords={"level": p_1d})
        ps_da = xr.DataArray(ps, dims=("y", "x"))
        ref = fp.column_integral(
            da, pressure=p_1d, surface_pressure=ps_da, auto_stream=False
        )
        got = fp.column_integral(
            da,
            pressure=p_1d,
            surface_pressure=ps_da,
            chunks={"level": 2},
            auto_stream=True,
        )
        np.testing.assert_allclose(
            got.values, ref.values, rtol=1e-12, atol=1e-12, equal_nan=True
        )

        p_3d = xr.DataArray(
            np.broadcast_to(p_1d[:, None, None], (4, 2, 2)).copy(),
            dims=("level", "y", "x"),
        )
        ref_3d = fp.column_integral(
            da, pressure=p_3d, surface_pressure=ps_da, auto_stream=False
        )
        got_3d = fp.column_integral(
            da,
            pressure=p_3d,
            surface_pressure=ps_da,
            chunks={"level": 2},
            auto_stream=True,
        )
        np.testing.assert_allclose(
            got_3d.values, ref_3d.values, rtol=1e-12, atol=1e-12, equal_nan=True
        )


# ---------------------------------------------------------------------------
# Issue #192: FullPressuresChunked NaN handling in 3D p_full
# ---------------------------------------------------------------------------


def test_issue_192_mre_and_3d_p_full_nan_parity() -> None:
    # Exact MRE from #192 across 2D (ncol, nlev) and 3D (n_outer, nlev, n_inner)
    p_base = np.array([10_000.0, 30_000.0, np.nan, 90_000.0], dtype=np.float64)
    v_base = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float64)
    ps = np.array([100_000.0], dtype=np.float64)

    for ndim in (2, 3):
        if ndim == 2:
            p3d = p_base[None, :].copy()
            vals = v_base[None, :].copy()
            ps_arg_base: np.ndarray | None = ps
            axis = -1
        else:
            p3d = p_base[None, :, None].copy()
            vals = v_base[None, :, None].copy()
            ps_arg_base = ps.reshape(1, 1)
            axis = 1

        for skipna in (False, True):
            for use_ps in (False, True):
                ps_arg = ps_arg_base if use_ps else None
                mono = fp.column_integral(
                    vals,
                    pressure=p3d,
                    surface_pressure=ps_arg,
                    axis=axis,
                    skipna=skipna,
                )
                for direction in ("top_down", "bottom_up"):
                    acc = StreamingColumnIntegralAccumulator.full_pressure_chunked(
                        "generic",
                        ncol=1,
                        nlev=4,
                        direction=direction,
                        ps=ps if use_ps else None,
                        skipna=skipna,
                    )
                    chunks = (
                        ((0, 2), (2, 4))
                        if direction == "top_down"
                        else ((2, 4), (0, 2))
                    )
                    for ks, ke in chunks:
                        if ndim == 2:
                            acc.update_scalar(
                                ks, ke, vals[:, ks:ke], p_chunk=p3d[:, ks:ke]
                            )
                        else:
                            acc.update_scalar(
                                ks, ke, vals[:, ks:ke, :], p_chunk=p3d[:, ks:ke, :]
                            )
                    np.testing.assert_allclose(
                        acc.finalize().reshape(mono.shape),
                        mono,
                        rtol=1e-12,
                        atol=1e-12,
                        equal_nan=True,
                    )


@pytest.mark.parametrize("skipna", [False, True])
@pytest.mark.parametrize("direction", ["top_down", "bottom_up"])
@pytest.mark.parametrize("bounded", [False, True])
def test_issue_192_per_column_seam_isolation_and_nan_positions(
    skipna: bool,
    direction: str,
    bounded: bool,
) -> None:
    # Columns test: k=0 NaN, interior NaN, k=nlev-1 NaN, multiple NaNs (<2 finite), all finite
    p_cols = np.array(
        [
            [np.nan, 30_000.0, 60_000.0, 90_000.0],
            [10_000.0, np.nan, 60_000.0, 90_000.0],
            [10_000.0, 30_000.0, 60_000.0, np.nan],
            [10_000.0, np.nan, np.nan, np.nan],
            [10_000.0, 30_000.0, 60_000.0, 90_000.0],
            [np.nan, np.nan, 50_000.0, 85_000.0],
        ],
        dtype=np.float64,
    )
    vals_cols = np.arange(1.0, 25.0, dtype=np.float64).reshape(6, 4)
    # Reshape to strided 3D (n_outer=2, nlev=4, n_inner=3)
    p_3d = np.ascontiguousarray(p_cols.reshape(2, 3, 4).transpose(0, 2, 1))
    vals_3d = np.ascontiguousarray(vals_cols.reshape(2, 3, 4).transpose(0, 2, 1))

    ps_2d = np.array(
        [[105_000.0, 80_000.0, 110_000.0], [95_000.0, 100_000.0, 90_000.0]]
    )
    kwargs = (
        {"surface_pressure": ps_2d, "p_top": 15_000.0, "p_bottom": 102_000.0}
        if bounded
        else {}
    )
    acc_kw = (
        {"ps": ps_2d.ravel(), "p_top": 15_000.0, "p_bottom": 102_000.0}
        if bounded
        else {}
    )

    mono = fp.column_integral(vals_3d, pressure=p_3d, axis=1, skipna=skipna, **kwargs)

    acc = StreamingColumnIntegralAccumulator.full_pressure_chunked(
        "generic", ncol=6, nlev=4, direction=direction, skipna=skipna, **acc_kw
    )
    chunks = ((0, 2), (2, 4)) if direction == "top_down" else ((2, 4), (0, 2))
    for ks, ke in chunks:
        acc.update_scalar(ks, ke, vals_3d[:, ks:ke, :], p_chunk=p_3d[:, ks:ke, :])
    got = acc.finalize(consume=True).reshape(2, 3)
    np.testing.assert_allclose(got, mono, rtol=1e-12, atol=1e-12, equal_nan=True)


# ---------------------------------------------------------------------------
# Issue #275: IVT partial NaN, HalfPressuresChunked NaN, consume atomicity,
#             and skipna=True zero-overlap parity
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("skipna", [False, True])
@pytest.mark.parametrize("layout", ["2d", "3d"])
def test_issue_275_streaming_ivt_partial_nan_parity(skipna: bool, layout: str) -> None:
    ak, bk = _sample_hybrid(6)
    nlev = 6
    n_outer, n_inner = (2, 2) if layout == "3d" else (4, 1)
    ncol = n_outer * n_inner
    ps = np.array([100_000.0, 95_000.0, 88_000.0, 101_000.0], dtype=np.float64)

    q_2d = np.full((ncol, nlev), 0.01, dtype=np.float64)
    u_2d = np.full((ncol, nlev), 10.0, dtype=np.float64)
    v_2d = np.full((ncol, nlev), 5.0, dtype=np.float64)
    v_2d[0, 0] = np.nan
    u_2d[1, 3] = np.nan
    q_2d[2, 5] = np.nan

    if layout == "3d":
        q = np.ascontiguousarray(
            q_2d.reshape(n_outer, n_inner, nlev).transpose(0, 2, 1)
        )
        u = np.ascontiguousarray(
            u_2d.reshape(n_outer, n_inner, nlev).transpose(0, 2, 1)
        )
        v = np.ascontiguousarray(
            v_2d.reshape(n_outer, n_inner, nlev).transpose(0, 2, 1)
        )
        ps_in = ps.reshape(n_outer, n_inner)
        axis = 1
    else:
        q, u, v = q_2d, u_2d, v_2d
        ps_in = ps
        axis = -1

    ref_u, ref_v, ref_m = fp.diagnose_ivt(
        q,
        u,
        v,
        hybrid_coefficients=(ak, bk),
        surface_pressure=ps_in,
        skipna=skipna,
        axis=axis,
    )
    acc = StreamingColumnIntegralAccumulator.hybrid("ivt", ak, bk, ps, skipna=skipna)
    for ks, ke in ((0, 3), (3, 6)):
        sl = (
            (slice(None), slice(ks, ke), slice(None))
            if layout == "3d"
            else (slice(None), slice(ks, ke))
        )
        acc.update_ivt(ks, ke, q[sl], u[sl], v[sl])
    st_u, st_v, st_m = acc.finalize()
    np.testing.assert_allclose(
        st_u.reshape(ref_u.shape), ref_u, rtol=1e-12, atol=1e-12, equal_nan=True
    )
    np.testing.assert_allclose(
        st_v.reshape(ref_v.shape), ref_v, rtol=1e-12, atol=1e-12, equal_nan=True
    )
    np.testing.assert_allclose(
        st_m.reshape(ref_m.shape), ref_m, rtol=1e-12, atol=1e-12, equal_nan=True
    )


@pytest.mark.parametrize("skipna", [False, True])
@pytest.mark.parametrize("bounded", [False, True])
@pytest.mark.parametrize("layout", ["2d", "3d"])
def test_issue_275_half_pressure_chunked_nan_parity(
    skipna: bool,
    bounded: bool,
    layout: str,
) -> None:
    ph_cols = np.array(
        [
            [0.0, np.nan, 70_000.0, 100_000.0],
            [np.nan, np.nan, np.nan, np.nan],
            [10_000.0, 40_000.0, 70_000.0, 100_000.0],
            [10_000.0, 40_000.0, 70_000.0, np.nan],
        ],
        dtype=np.float64,
    )
    nlev = 3
    n_outer, n_inner = (2, 2) if layout == "3d" else (4, 1)
    ncol = 4
    q_cols = np.ones((ncol, nlev), dtype=np.float64) * 1e-3
    t_cols = np.full((ncol, nlev), 260.0, dtype=np.float64)
    u_cols = np.full((ncol, nlev), 8.0, dtype=np.float64)
    v_cols = np.full((ncol, nlev), -4.0, dtype=np.float64)

    if layout == "3d":
        ph = np.ascontiguousarray(ph_cols.reshape(2, 2, 4).transpose(0, 2, 1))
        q = np.ascontiguousarray(q_cols.reshape(2, 2, 3).transpose(0, 2, 1))
        t = np.ascontiguousarray(t_cols.reshape(2, 2, 3).transpose(0, 2, 1))
        u = np.ascontiguousarray(u_cols.reshape(2, 2, 3).transpose(0, 2, 1))
        v = np.ascontiguousarray(v_cols.reshape(2, 2, 3).transpose(0, 2, 1))
        axis = 1
    else:
        ph, q, t, u, v = ph_cols, q_cols, t_cols, u_cols, v_cols
        axis = -1

    bnd_kw = {"p_top": 10_000.0, "p_bottom": 90_000.0} if bounded else {}

    # Generic
    ref_gen = fp.column_integral(
        q, half_pressures=ph, divide_by_g=False, skipna=skipna, axis=axis, **bnd_kw
    )
    acc_gen = StreamingColumnIntegralAccumulator.half_pressure_chunked(
        "generic", ncol=ncol, nlev=nlev, divide_by_g=False, skipna=skipna, **bnd_kw
    )
    acc_gen.update_scalar(0, 3, q, p_chunk=ph)
    np.testing.assert_allclose(
        acc_gen.finalize().reshape(ref_gen.shape),
        ref_gen,
        rtol=1e-12,
        atol=1e-12,
        equal_nan=True,
    )

    # IVT
    ru, rv, rm = fp.diagnose_ivt(
        q, u, v, half_pressures=ph, skipna=skipna, axis=axis, **bnd_kw
    )
    acc_ivt = StreamingColumnIntegralAccumulator.half_pressure_chunked(
        "ivt", ncol=ncol, nlev=nlev, skipna=skipna, **bnd_kw
    )
    acc_ivt.update_ivt(0, 3, q, u, v, p_chunk=ph)
    su, sv, sm = acc_ivt.finalize()
    np.testing.assert_allclose(
        su.reshape(ru.shape), ru, rtol=1e-12, atol=1e-12, equal_nan=True
    )
    np.testing.assert_allclose(
        sv.reshape(rv.shape), rv, rtol=1e-12, atol=1e-12, equal_nan=True
    )
    np.testing.assert_allclose(
        sm.reshape(rm.shape), rm, rtol=1e-12, atol=1e-12, equal_nan=True
    )

    # ColumnEnergy (hydrostatic)
    rd, rms, rke = fp.diagnose_column_energy(
        t, q, u=u, v=v, half_pressures=ph, skipna=skipna, axis=axis, **bnd_kw
    )
    acc_ce = StreamingColumnIntegralAccumulator.half_pressure_chunked(
        "column_energy",
        ncol=ncol,
        nlev=nlev,
        has_q=True,
        has_ke=True,
        skipna=skipna,
        **bnd_kw,
    )
    acc_ce.update_energy(0, 3, t, q=q, u=u, v=v, p_chunk=ph)
    got_ce = acc_ce.finalize()
    np.testing.assert_allclose(
        got_ce["dse"].reshape(rd.shape), rd, rtol=1e-11, atol=1e-12, equal_nan=True
    )
    np.testing.assert_allclose(
        got_ce["mse"].reshape(rms.shape), rms, rtol=1e-11, atol=1e-12, equal_nan=True
    )
    np.testing.assert_allclose(
        got_ce["ke"].reshape(rke.shape), rke, rtol=1e-11, atol=1e-12, equal_nan=True
    )


def test_issue_275_finalize_consume_error_atomicity() -> None:
    p_chunk_24 = np.broadcast_to(
        np.array([60_000.0, 90_000.0])[None, :, None], (1, 2, 4)
    ).copy()
    p_chunk_02 = np.broadcast_to(
        np.array([10_000.0, 30_000.0])[None, :, None], (1, 2, 4)
    ).copy()
    v_chunk = np.ones((1, 2, 4), dtype=np.float64)

    acc = StreamingColumnIntegralAccumulator.full_pressure_chunked(
        "generic", ncol=4, nlev=4, direction="bottom_up"
    )
    acc.update_scalar(2, 4, v_chunk, p_chunk=p_chunk_24)
    with pytest.raises(ValueError):
        acc.finalize(consume=True)

    # Buffers must remain intact so ingesting the remaining chunk succeeds cleanly.
    acc.update_scalar(0, 2, v_chunk, p_chunk=p_chunk_02)
    out = acc.finalize(consume=True)
    p_all = np.concatenate([p_chunk_02, p_chunk_24], axis=1)
    v_all = np.concatenate([v_chunk, v_chunk], axis=1)
    ref = fp.column_integral(v_all, pressure=p_all, axis=1).reshape(4)
    np.testing.assert_allclose(out, ref, rtol=1e-12, atol=1e-12, equal_nan=True)


def test_issue_275_skipna_zero_overlap_returns_zero() -> None:
    p_half = np.array([10_000.0, 40_000.0, 70_000.0], dtype=np.float64)
    p_full = np.array([25_000.0, 55_000.0], dtype=np.float64)
    vals = np.array([[2.0, 3.0]], dtype=np.float64)
    u = np.array([[10.0, 10.0]], dtype=np.float64)
    v = np.array([[5.0, 5.0]], dtype=np.float64)
    t = np.array([[250.0, 270.0]], dtype=np.float64)

    # Zero overlap: [80_000, 90_000] does not intersect [10_000, 70_000]
    ref_zero = fp.column_integral(
        vals, half_pressures=p_half, p_top=80_000.0, p_bottom=90_000.0, skipna=True
    )
    assert ref_zero[0] == 0.0

    acc_hp = StreamingColumnIntegralAccumulator.half_pressure_1d(
        "generic",
        ncol=1,
        p_half_1d=p_half,
        p_top=80_000.0,
        p_bottom=90_000.0,
        skipna=True,
    )
    acc_hp.update_scalar(0, 2, vals)
    np.testing.assert_allclose(
        acc_hp.finalize(), ref_zero, rtol=1e-12, atol=1e-12, equal_nan=True
    )

    acc_fp_ch = StreamingColumnIntegralAccumulator.full_pressure_chunked(
        "generic", ncol=1, nlev=2, p_top=80_000.0, p_bottom=90_000.0, skipna=True
    )
    acc_fp_ch.update_scalar(0, 2, vals, p_chunk=p_full)
    np.testing.assert_allclose(
        acc_fp_ch.finalize(), ref_zero, rtol=1e-12, atol=1e-12, equal_nan=True
    )

    acc_ivt = StreamingColumnIntegralAccumulator.half_pressure_1d(
        "ivt", ncol=1, p_half_1d=p_half, p_top=80_000.0, p_bottom=90_000.0, skipna=True
    )
    acc_ivt.update_ivt(0, 2, vals, u, v)
    su, sv, sm = acc_ivt.finalize()
    np.testing.assert_allclose(
        su, np.array([0.0]), rtol=1e-12, atol=1e-12, equal_nan=True
    )
    np.testing.assert_allclose(
        sv, np.array([0.0]), rtol=1e-12, atol=1e-12, equal_nan=True
    )
    np.testing.assert_allclose(
        sm, np.array([0.0]), rtol=1e-12, atol=1e-12, equal_nan=True
    )

    acc_ce = StreamingColumnIntegralAccumulator.half_pressure_1d(
        "column_energy",
        ncol=1,
        p_half_1d=p_half,
        p_top=80_000.0,
        p_bottom=90_000.0,
        has_q=True,
        has_ke=True,
        skipna=True,
    )
    acc_ce.update_energy(0, 2, t, q=vals, u=u, v=v)
    ce = acc_ce.finalize()
    np.testing.assert_allclose(
        ce["dse"], np.array([0.0]), rtol=1e-12, atol=1e-12, equal_nan=True
    )
    np.testing.assert_allclose(
        ce["mse"], np.array([0.0]), rtol=1e-12, atol=1e-12, equal_nan=True
    )
    np.testing.assert_allclose(
        ce["ke"], np.array([0.0]), rtol=1e-12, atol=1e-12, equal_nan=True
    )

    # Active overlap with all-NaN data must still return NaN
    nan_vals = np.full_like(vals, np.nan)
    acc_nan = StreamingColumnIntegralAccumulator.half_pressure_1d(
        "generic",
        ncol=1,
        p_half_1d=p_half,
        p_top=20_000.0,
        p_bottom=60_000.0,
        skipna=True,
    )
    acc_nan.update_scalar(0, 2, nan_vals)
    assert np.isnan(acc_nan.finalize()[0])


# ---------------------------------------------------------------------------
# Issue #281: Streaming ColumnEnergy surface_pressure clipping + monolithic IVT
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("coord_kind", ["half_1d", "half_chunked", "full_1d"])
@pytest.mark.parametrize("descending", [False, True])
@pytest.mark.parametrize("layout", ["2d", "3d"])
def test_issue_281_streaming_energy_surface_pressure_clipping(
    coord_kind: str,
    descending: bool,
    layout: str,
) -> None:
    p_half_asc = np.array(
        [10_000.0, 30_000.0, 50_000.0, 70_000.0, 85_000.0, 100_000.0], dtype=np.float64
    )
    p_full_asc = np.array(
        [20_000.0, 40_000.0, 60_000.0, 77_500.0, 92_500.0], dtype=np.float64
    )
    p_half = p_half_asc[::-1].copy() if descending else p_half_asc
    p_full = p_full_asc[::-1].copy() if descending else p_full_asc
    nlev = 5

    # Surface pressures: underground layers, straddling layers, and > col_bot (100_000)
    ps_flat = np.array([70_000.0, 62_000.0, 104_000.0, 45_000.0], dtype=np.float64)
    orog_flat = np.array([15_000.0, 22_000.0, 0.0, 35_000.0], dtype=np.float64)
    t_2d = np.array(
        [
            [215.0, 235.0, 255.0, np.nan, np.nan],
            [218.0, 238.0, 258.0, 275.0, np.nan],
            [220.0, 242.0, 262.0, 280.0, 292.0],
            [216.0, 236.0, np.nan, np.nan, np.nan],
        ],
        dtype=np.float64,
    )
    if descending:
        t_2d = t_2d[:, ::-1].copy()
    q_2d = np.where(np.isfinite(t_2d), 4.0e-3, np.nan)
    u_2d = np.where(np.isfinite(t_2d), 12.0, np.nan)
    v_2d = np.where(np.isfinite(t_2d), -5.0, np.nan)

    n_outer, n_inner = (2, 2) if layout == "3d" else (4, 1)
    if layout == "3d":
        t = np.ascontiguousarray(t_2d.reshape(2, 2, nlev).transpose(0, 2, 1))
        q = np.ascontiguousarray(q_2d.reshape(2, 2, nlev).transpose(0, 2, 1))
        u = np.ascontiguousarray(u_2d.reshape(2, 2, nlev).transpose(0, 2, 1))
        v = np.ascontiguousarray(v_2d.reshape(2, 2, nlev).transpose(0, 2, 1))
        ps_in = ps_flat.reshape(2, 2)
        orog_in = orog_flat.reshape(2, 2)
        axis = 1
    else:
        t, q, u, v = t_2d, q_2d, u_2d, v_2d
        ps_in, orog_in = ps_flat, orog_flat
        axis = -1

    if coord_kind == "full_1d":
        mono_dse, mono_mse, mono_ke = fp.diagnose_column_energy(
            t,
            q,
            u=u,
            v=v,
            orography_geopotential=orog_in,
            pressure=p_full,
            surface_pressure=ps_in,
            axis=axis,
        )
        acc = StreamingColumnIntegralAccumulator.full_pressure_1d(
            "column_energy",
            4,
            p_full,
            ps=ps_flat,
            phis=orog_flat,
            has_q=True,
            has_ke=True,
        )
    elif coord_kind == "half_1d":
        mono_dse, mono_mse, mono_ke = fp.diagnose_column_energy(
            t,
            q,
            u=u,
            v=v,
            orography_geopotential=orog_in,
            half_pressures=p_half,
            surface_pressure=ps_in,
            axis=axis,
        )
        acc = StreamingColumnIntegralAccumulator.half_pressure_1d(
            "column_energy",
            4,
            p_half,
            ps=ps_flat,
            phis=orog_flat,
            has_q=True,
            has_ke=True,
        )
    else:
        mono_dse, mono_mse, mono_ke = fp.diagnose_column_energy(
            t,
            q,
            u=u,
            v=v,
            orography_geopotential=orog_in,
            half_pressures=p_half,
            surface_pressure=ps_in,
            axis=axis,
        )
        acc = StreamingColumnIntegralAccumulator.half_pressure_chunked(
            "column_energy",
            4,
            nlev,
            reversed=descending,
            ps=ps_flat,
            phis=orog_flat,
            has_q=True,
            has_ke=True,
        )

    chunks = ((0, 2), (2, 5)) if descending else ((2, 5), (0, 2))
    for ks, ke in chunks:
        sl = (
            (slice(None), slice(ks, ke), slice(None))
            if layout == "3d"
            else (slice(None), slice(ks, ke))
        )
        p_c = p_half[ks : ke + 1] if coord_kind == "half_chunked" else None
        acc.update_energy(ks, ke, t[sl], q=q[sl], u=u[sl], v=v[sl], p_chunk=p_c)
    res = acc.finalize()
    np.testing.assert_allclose(
        res["dse"].reshape(mono_dse.shape),
        mono_dse,
        rtol=1e-11,
        atol=1e-12,
        equal_nan=True,
    )
    np.testing.assert_allclose(
        res["mse"].reshape(mono_mse.shape),
        mono_mse,
        rtol=1e-11,
        atol=1e-12,
        equal_nan=True,
    )
    np.testing.assert_allclose(
        res["ke"].reshape(mono_ke.shape),
        mono_ke,
        rtol=1e-11,
        atol=1e-12,
        equal_nan=True,
    )


@pytest.mark.parametrize("skipna", [False, True])
@pytest.mark.parametrize("axis", [-1, 1])
def test_issue_281_monolithic_diagnose_ivt_parity(skipna: bool, axis: int) -> None:
    p_full = np.array([20_000.0, 50_000.0, 85_000.0], dtype=np.float64)
    p_half = np.array([10_000.0, 40_000.0, 70_000.0, 100_000.0], dtype=np.float64)
    ak = np.array([0.0, 20_000.0, 50_000.0, 0.0], dtype=np.float64)
    bk = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)

    q2_2d = np.array([[1e-3, 5e-3, 1e-2], [2e-3, 4e-3, 8e-3]], dtype=np.float64)
    u2_2d = np.array([[10.0, 10.0, 10.0], [12.0, 12.0, 12.0]], dtype=np.float64)
    v2_2d = np.array([[5.0, np.nan, 5.0], [3.0, 4.0, 5.0]], dtype=np.float64)
    ps_noop_2d = np.array([102_500.0, 102_500.0], dtype=np.float64)
    ps_2d = np.array([100_000.0, 100_000.0], dtype=np.float64)

    if axis == 1:
        q2 = q2_2d.T[None, :, :].copy()
        u2 = u2_2d.T[None, :, :].copy()
        v2 = v2_2d.T[None, :, :].copy()
        ps_noop = ps_noop_2d[None, :].copy()
        ps = ps_2d[None, :].copy()
        p3d = np.broadcast_to(p_full[None, :, None], q2.shape).copy()
    else:
        q2, u2, v2, ps_noop, ps = q2_2d, u2_2d, v2_2d, ps_noop_2d, ps_2d
        p3d = np.broadcast_to(p_full[None, :], q2.shape).copy()

    # Case 2a: fast 1D vs bounded fast 1D vs general 1D (no-op ps) vs 3D pressure vs hybrid
    u_fast, v_fast, m_fast = fp.diagnose_ivt(
        q2, u2, v2, pressure=p_full, skipna=skipna, axis=axis
    )
    u_fast_b, v_fast_b, m_fast_b = fp.diagnose_ivt(
        q2, u2, v2, pressure=p_full, p_top=0.0, skipna=skipna, axis=axis
    )
    u_gen, v_gen, m_gen = fp.diagnose_ivt(
        q2, u2, v2, pressure=p_full, surface_pressure=ps_noop, skipna=skipna, axis=axis
    )
    u_clip, v_clip, m_clip = fp.diagnose_ivt(
        q2, u2, v2, pressure=p_full, surface_pressure=ps, skipna=skipna, axis=axis
    )
    u_3d, v_3d, m_3d = fp.diagnose_ivt(
        q2, u2, v2, pressure=p3d, skipna=skipna, axis=axis
    )
    u_hyb, v_hyb, m_hyb = fp.diagnose_ivt(
        q2,
        u2,
        v2,
        hybrid_coefficients=(ak, bk),
        surface_pressure=ps,
        skipna=skipna,
        axis=axis,
    )
    u_hyb_b, v_hyb_b, m_hyb_b = fp.diagnose_ivt(
        q2,
        u2,
        v2,
        hybrid_coefficients=(ak, bk),
        surface_pressure=ps,
        p_top=0.0,
        skipna=skipna,
        axis=axis,
    )

    np.testing.assert_allclose(u_fast, u_fast_b, rtol=1e-12, atol=1e-12, equal_nan=True)
    np.testing.assert_allclose(v_fast, v_fast_b, rtol=1e-12, atol=1e-12, equal_nan=True)
    np.testing.assert_allclose(m_fast, m_fast_b, rtol=1e-12, atol=1e-12, equal_nan=True)
    np.testing.assert_allclose(u_fast, u_gen, rtol=1e-12, atol=1e-12, equal_nan=True)
    np.testing.assert_allclose(v_fast, v_gen, rtol=1e-12, atol=1e-12, equal_nan=True)
    np.testing.assert_allclose(m_fast, m_gen, rtol=1e-12, atol=1e-12, equal_nan=True)
    np.testing.assert_array_equal(np.isnan(u_clip), np.isnan(u_fast))
    np.testing.assert_array_equal(np.isnan(v_clip), np.isnan(v_fast))
    np.testing.assert_array_equal(np.isnan(m_clip), np.isnan(m_fast))
    np.testing.assert_allclose(u_fast, u_3d, rtol=1e-12, atol=1e-12, equal_nan=True)
    np.testing.assert_allclose(v_fast, v_3d, rtol=1e-12, atol=1e-12, equal_nan=True)
    np.testing.assert_allclose(m_fast, m_3d, rtol=1e-12, atol=1e-12, equal_nan=True)
    np.testing.assert_allclose(u_hyb, u_hyb_b, rtol=1e-12, atol=1e-12, equal_nan=True)
    np.testing.assert_allclose(v_hyb, v_hyb_b, rtol=1e-12, atol=1e-12, equal_nan=True)
    np.testing.assert_allclose(m_hyb, m_hyb_b, rtol=1e-12, atol=1e-12, equal_nan=True)

    # Case 2b: outside-bounds NaN at 200 hPa (p_top=40000 Pa => weight[0] == 0.0)
    q3_2d = np.array([[np.nan, 5e-3, 1e-2], [1e-3, 5e-3, 1e-2]], dtype=np.float64)
    u3_2d = np.full((2, 3), 10.0, dtype=np.float64)
    v3_2d = np.full((2, 3), 5.0, dtype=np.float64)
    if axis == 1:
        q3 = q3_2d.T[None, :, :].copy()
        u3 = u3_2d.T[None, :, :].copy()
        v3 = v3_2d.T[None, :, :].copy()
    else:
        q3, u3, v3 = q3_2d, u3_2d, v3_2d

    ub_f, vb_f, mb_f = fp.diagnose_ivt(
        q3, u3, v3, half_pressures=p_half, p_top=40_000.0, skipna=skipna, axis=axis
    )
    ub_g, vb_g, mb_g = fp.diagnose_ivt(
        q3,
        u3,
        v3,
        half_pressures=p_half,
        surface_pressure=ps,
        p_top=40_000.0,
        skipna=skipna,
        axis=axis,
    )
    assert np.all(np.isfinite(ub_f))
    np.testing.assert_allclose(ub_f, ub_g, rtol=1e-12, atol=1e-12, equal_nan=True)
    np.testing.assert_allclose(vb_f, vb_g, rtol=1e-12, atol=1e-12, equal_nan=True)
    np.testing.assert_allclose(mb_f, mb_g, rtol=1e-12, atol=1e-12, equal_nan=True)


@pytest.mark.parametrize("chunks", [{"level": 2}, {"time": 1, "level": 2}])
def test_xarray_auto_stream_reversed_3d_half_pressures_parity(
    chunks: dict[str, int],
) -> None:
    xr = pytest.importorskip("xarray")
    # 5 half-levels -> 4 full levels, bottom-to-top (decreasing pressure)
    p_half_asc = np.array(
        [10_000.0, 35_000.0, 60_000.0, 82_000.0, 100_000.0], dtype=np.float64
    )
    p_half_desc = p_half_asc[::-1].copy()

    # Shape: (time=2, level=4, y=2, x=2) with spatially varying 3D/4D half_pressures
    offsets = np.array(
        [
            [[0.0, 200.0], [-150.0, 100.0]],
            [[300.0, -100.0], [50.0, -200.0]],
        ],
        dtype=np.float64,
    )
    ph_desc_arr = p_half_desc[None, :, None, None] + offsets[:, None, :, :]
    ph_asc_arr = ph_desc_arr[:, ::-1, :, :].copy()
    # Add a boundary NaN in one column to also exercise nanmedian direction detection
    ph_desc_arr[0, 0, 0, 0] = np.nan
    ph_asc_arr[0, -1, 0, 0] = np.nan

    rng = np.random.default_rng(42)
    q_arr = rng.uniform(1e-3, 1.5e-2, size=(2, 4, 2, 2))
    u_arr = rng.uniform(-15.0, 20.0, size=(2, 4, 2, 2))
    v_arr = rng.uniform(-10.0, 15.0, size=(2, 4, 2, 2))
    ps_arr = np.full((2, 2, 2), 95_000.0, dtype=np.float64)

    q_da = xr.DataArray(q_arr, dims=("time", "level", "y", "x"))
    u_da = xr.DataArray(u_arr, dims=("time", "level", "y", "x"))
    v_da = xr.DataArray(v_arr, dims=("time", "level", "y", "x"))
    ph_desc_da = xr.DataArray(ph_desc_arr, dims=("time", "half_level", "y", "x"))
    ps_da = xr.DataArray(ps_arr, dims=("time", "y", "x"))

    # column_integral
    ref_ci = fp.column_integral(
        q_da,
        half_pressures=ph_desc_da,
        surface_pressure=ps_da,
        skipna=True,
        auto_stream=False,
    )
    got_ci = fp.column_integral(
        q_da,
        half_pressures=ph_desc_da,
        surface_pressure=ps_da,
        skipna=True,
        chunks=chunks,
        auto_stream=True,
    )
    np.testing.assert_allclose(
        got_ci.values, ref_ci.values, rtol=1e-12, atol=1e-12, equal_nan=True
    )

    # diagnose_tcwv
    ref_tcwv = fp.diagnose_tcwv(
        q_da,
        half_pressures=ph_desc_da,
        surface_pressure=ps_da,
        skipna=True,
        auto_stream=False,
    )
    got_tcwv = fp.diagnose_tcwv(
        q_da,
        half_pressures=ph_desc_da,
        surface_pressure=ps_da,
        skipna=True,
        chunks=chunks,
        auto_stream=True,
    )
    np.testing.assert_allclose(
        got_tcwv.values, ref_tcwv.values, rtol=1e-12, atol=1e-12, equal_nan=True
    )

    # diagnose_ivt
    ref_ivt = fp.diagnose_ivt(
        q_da,
        u_da,
        v_da,
        half_pressures=ph_desc_da,
        surface_pressure=ps_da,
        skipna=True,
        auto_stream=False,
    )
    got_ivt = fp.diagnose_ivt(
        q_da,
        u_da,
        v_da,
        half_pressures=ph_desc_da,
        surface_pressure=ps_da,
        skipna=True,
        chunks=chunks,
        auto_stream=True,
    )
    assert set(got_ivt.data_vars) == set(ref_ivt.data_vars)
    for var_name in ref_ivt.data_vars:
        np.testing.assert_allclose(
            got_ivt[var_name].values,
            ref_ivt[var_name].values,
            rtol=1e-12,
            atol=1e-12,
            equal_nan=True,
        )

    # Sanity check against ascending orientation on non-NaN columns
    q_asc_da = xr.DataArray(
        q_arr[:, ::-1, :, :].copy(), dims=("time", "level", "y", "x")
    )
    ph_asc_da = xr.DataArray(ph_asc_arr, dims=("time", "half_level", "y", "x"))
    ref_asc_ci = fp.column_integral(
        q_asc_da,
        half_pressures=ph_asc_da,
        surface_pressure=ps_da,
        skipna=True,
        auto_stream=False,
    )
    np.testing.assert_allclose(
        got_ci.values, ref_asc_ci.values, rtol=1e-12, atol=1e-12, equal_nan=True
    )


@pytest.mark.parametrize("masked_endpoint", ["top", "bottom", "staggered"])
@pytest.mark.parametrize("skipna", [True, False])
def test_reversed_nd_half_pressures_all_nan_endpoint_streaming_parity(
    masked_endpoint: str,
    skipna: bool,
) -> None:
    """Reversed 3D/4D half_pressures with all-NaN endpoint or staggered slices match monolithic."""
    xr = pytest.importorskip("xarray")
    p_half_asc = np.array(
        [0.0, 25_000.0, 55_000.0, 85_000.0, 101_325.0], dtype=np.float64
    )
    ph_rev = np.broadcast_to(p_half_asc[::-1][None, :, None, None], (2, 5, 3, 2)).copy()
    if masked_endpoint == "top":
        ph_rev[:, -1, :, :] = np.nan
    elif masked_endpoint == "bottom":
        ph_rev[:, 0, :, :] = np.nan
    else:
        # Staggered mountain/valley masks: col group A has lower pressure near index 0 and NaN
        # at the top; col group B has NaN at index 0 and higher pressure at the top, yet every
        # column is strictly decreasing with level index.
        ph_rev[:, :, :, 0] = np.array([50_000.0, 40_000.0, 30_000.0, np.nan, np.nan])[
            None, :, None
        ]
        ph_rev[:, :, :, 1] = np.array([np.nan, np.nan, 95_000.0, 80_000.0, 65_000.0])[
            None, :, None
        ]

    rng = np.random.default_rng(7)
    t_np = rng.uniform(220.0, 295.0, size=(2, 4, 3, 2))
    q_np = rng.uniform(1e-4, 1e-2, size=(2, 4, 3, 2))
    u_np = rng.uniform(-12.0, 18.0, size=(2, 4, 3, 2))
    v_np = rng.uniform(-8.0, 10.0, size=(2, 4, 3, 2))

    t_da = xr.DataArray(t_np, dims=("time", "level", "y", "x"))
    q_da = xr.DataArray(q_np, dims=("time", "level", "y", "x"))
    u_da = xr.DataArray(u_np, dims=("time", "level", "y", "x"))
    v_da = xr.DataArray(v_np, dims=("time", "level", "y", "x"))
    ph_da = xr.DataArray(ph_rev, dims=("time", "half_level", "y", "x"))

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)

        # 1. xarray DataArray parity: monolithic vs auto_stream (chunks=1, chunks=2) vs tight budget
        ref_ci_da = fp.column_integral(
            q_da, half_pressures=ph_da, skipna=skipna, auto_stream=False
        )
        ref_tcwv_da = fp.diagnose_tcwv(
            q_da, half_pressures=ph_da, skipna=skipna, auto_stream=False
        )
        ref_ivt_da = fp.diagnose_ivt(
            q_da, u_da, v_da, half_pressures=ph_da, skipna=skipna, auto_stream=False
        )
        ref_en_da = fp.diagnose_column_energy(
            t_da, q_da, half_pressures=ph_da, skipna=skipna, auto_stream=False
        )

        for chunk_spec in ({"level": 1}, {"level": 2}, {"time": 1, "level": 2}):
            got_ci_da = fp.column_integral(
                q_da,
                half_pressures=ph_da,
                skipna=skipna,
                auto_stream=True,
                chunks=chunk_spec,
            )
            np.testing.assert_allclose(
                got_ci_da.values,
                ref_ci_da.values,
                rtol=1e-11,
                atol=1e-12,
                equal_nan=True,
            )
            got_tcwv_da = fp.diagnose_tcwv(
                q_da,
                half_pressures=ph_da,
                skipna=skipna,
                auto_stream=True,
                chunks=chunk_spec,
            )
            np.testing.assert_allclose(
                got_tcwv_da.values,
                ref_tcwv_da.values,
                rtol=1e-11,
                atol=1e-12,
                equal_nan=True,
            )
            got_ivt_da = fp.diagnose_ivt(
                q_da,
                u_da,
                v_da,
                half_pressures=ph_da,
                skipna=skipna,
                auto_stream=True,
                chunks=chunk_spec,
            )
            for name in ref_ivt_da.data_vars:
                np.testing.assert_allclose(
                    got_ivt_da[name].values,
                    ref_ivt_da[name].values,
                    rtol=1e-11,
                    atol=1e-12,
                    equal_nan=True,
                )
            got_en_da = fp.diagnose_column_energy(
                t_da,
                q_da,
                half_pressures=ph_da,
                skipna=skipna,
                auto_stream=True,
                chunks=chunk_spec,
            )
            for name in ref_en_da.data_vars:
                np.testing.assert_allclose(
                    got_en_da[name].values,
                    ref_en_da[name].values,
                    rtol=1e-11,
                    atol=1e-12,
                    equal_nan=True,
                )

        with fp.resource_budget(max_mem="1 KiB"):
            got_ci_bdg = fp.column_integral(q_da, half_pressures=ph_da, skipna=skipna)
            got_tcwv_bdg = fp.diagnose_tcwv(q_da, half_pressures=ph_da, skipna=skipna)
            got_ivt_bdg = fp.diagnose_ivt(
                q_da, u_da, v_da, half_pressures=ph_da, skipna=skipna
            )
            got_en_bdg = fp.diagnose_column_energy(
                t_da, q_da, half_pressures=ph_da, skipna=skipna
            )
        np.testing.assert_allclose(
            got_ci_bdg.values, ref_ci_da.values, rtol=1e-11, atol=1e-12, equal_nan=True
        )
        np.testing.assert_allclose(
            got_tcwv_bdg.values,
            ref_tcwv_da.values,
            rtol=1e-11,
            atol=1e-12,
            equal_nan=True,
        )
        for name in ref_ivt_da.data_vars:
            np.testing.assert_allclose(
                got_ivt_bdg[name].values,
                ref_ivt_da[name].values,
                rtol=1e-11,
                atol=1e-12,
                equal_nan=True,
            )
        for name in ref_en_da.data_vars:
            np.testing.assert_allclose(
                got_en_bdg[name].values,
                ref_en_da[name].values,
                rtol=1e-11,
                atol=1e-12,
                equal_nan=True,
            )

        # 2. NumPy ndarray parity (axis=1): monolithic vs auto_stream (chunks=1, chunks=2) vs budget
        ref_ci_np = fp.column_integral(
            q_np, half_pressures=ph_rev, axis=1, skipna=skipna, auto_stream=False
        )
        ref_tcwv_np = fp.diagnose_tcwv(
            q_np, half_pressures=ph_rev, axis=1, skipna=skipna, auto_stream=False
        )
        ref_ivt_np = fp.diagnose_ivt(
            q_np,
            u_np,
            v_np,
            half_pressures=ph_rev,
            axis=1,
            skipna=skipna,
            auto_stream=False,
        )
        ref_en_np = fp.diagnose_column_energy(
            t_np, q_np, half_pressures=ph_rev, axis=1, skipna=skipna, auto_stream=False
        )

        for chunk_n in (1, 2):
            got_ci_np = fp.column_integral(
                q_np,
                half_pressures=ph_rev,
                axis=1,
                skipna=skipna,
                auto_stream=True,
                chunks=chunk_n,
            )
            np.testing.assert_allclose(
                got_ci_np, ref_ci_np, rtol=1e-11, atol=1e-12, equal_nan=True
            )
            got_tcwv_np = fp.diagnose_tcwv(
                q_np,
                half_pressures=ph_rev,
                axis=1,
                skipna=skipna,
                auto_stream=True,
                chunks=chunk_n,
            )
            np.testing.assert_allclose(
                got_tcwv_np, ref_tcwv_np, rtol=1e-11, atol=1e-12, equal_nan=True
            )
            got_ivt_np = fp.diagnose_ivt(
                q_np,
                u_np,
                v_np,
                half_pressures=ph_rev,
                axis=1,
                skipna=skipna,
                auto_stream=True,
                chunks=chunk_n,
            )
            for got_part, ref_part in zip(got_ivt_np, ref_ivt_np, strict=True):
                np.testing.assert_allclose(
                    got_part, ref_part, rtol=1e-11, atol=1e-12, equal_nan=True
                )
            got_en_np = fp.diagnose_column_energy(
                t_np,
                q_np,
                half_pressures=ph_rev,
                axis=1,
                skipna=skipna,
                auto_stream=True,
                chunks=chunk_n,
            )
            for got_part, ref_part in zip(got_en_np, ref_en_np, strict=True):
                np.testing.assert_allclose(
                    got_part, ref_part, rtol=1e-11, atol=1e-12, equal_nan=True
                )

        with fp.resource_budget(max_mem="1 KiB"):
            got_ci_np_bdg = fp.column_integral(
                q_np, half_pressures=ph_rev, axis=1, skipna=skipna
            )
            got_en_np_bdg = fp.diagnose_column_energy(
                t_np, q_np, half_pressures=ph_rev, axis=1, skipna=skipna
            )
        np.testing.assert_allclose(
            got_ci_np_bdg, ref_ci_np, rtol=1e-11, atol=1e-12, equal_nan=True
        )
        for got_part, ref_part in zip(got_en_np_bdg, ref_en_np, strict=True):
            np.testing.assert_allclose(
                got_part, ref_part, rtol=1e-11, atol=1e-12, equal_nan=True
            )
