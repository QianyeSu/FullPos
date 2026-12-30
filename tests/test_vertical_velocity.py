from __future__ import annotations

import numpy as np
import pytest

from fullpos import (
    StreamingVerticalVelocityAccumulator,
    ThermodynamicConstants,
    diagnose_vertical_velocity,
    regular_latlon_grid,
    vertical_velocity,
)
from fullpos.grids import (
    _gaussian_latitudes_ecmwf_ro,
    _regular_latlon_axes_ro,
    parse_grid,
)

_RD = 287.0596736665907
_RETV = 461.5249933083879 / _RD - 1.0
_RG = 9.80665

try:
    from fullpos import _fullpos_rs  # noqa: F401

    _HAS_NATIVE = True
except Exception:  # pragma: no cover
    _HAS_NATIVE = False

try:
    import xarray as xr

    import fullpos  # noqa: F401

    _HAS_XARRAY = True
except Exception:  # pragma: no cover
    _HAS_XARRAY = False


def _sample_hybrid_grid(nlev: int = 16) -> tuple[np.ndarray, np.ndarray]:
    eta = np.linspace(0.0, 1.0, nlev + 1)
    bk = np.where(eta <= 0.2, 0.0, np.maximum((eta - 0.2) / 0.8, 0.0) ** 1.5)
    bk[0] = 0.0
    bk[-1] = 1.0
    ak = np.maximum(100_000.0 * (eta - bk), 0.0)
    ak[0] = 0.0
    ak[-1] = 0.0
    return ak, bk


def test_vertical_velocity_pressure_analytical_and_outputs() -> None:
    if not _HAS_NATIVE:
        pytest.skip("native extension unavailable")

    p_half = np.linspace(0.0, 100_000.0, 11, dtype=np.float64)
    p_full = 0.5 * (p_half[:-1] + p_half[1:])
    div0 = -2.0e-5
    div = np.full((3, 10, 4), div0, dtype=np.float64)
    t = np.full((3, 10, 4), 250.0, dtype=np.float64)
    q = np.full((3, 10, 4), 0.01, dtype=np.float64)

    # Half-level omega(p) = -div0 * p_half
    omega_half = vertical_velocity(
        div,
        half_pressures=p_half,
        axis=1,
        output="omega",
        level_location="half",
    )
    assert omega_half.shape == (3, 11, 4)
    expected_half = np.broadcast_to(-div0 * p_half[None, :, None], omega_half.shape)
    np.testing.assert_allclose(omega_half, expected_half, rtol=1e-13, atol=1e-13)

    # Full-level w = -(omega * R_d * T_v) / (g * p)
    omega_full = vertical_velocity(
        div,
        half_pressures=p_half,
        axis=1,
        output="omega",
        level_location="full",
    )
    w_full = vertical_velocity(
        div,
        temperature=t,
        specific_humidity=q,
        half_pressures=p_half,
        axis=1,
        output="w",
        level_location="full",
    )
    tv = t * (1.0 + _RETV * q)
    expected_w = -omega_full * _RD * tv / (_RG * p_full[None, :, None])
    np.testing.assert_allclose(w_full, expected_w, rtol=1e-12, atol=1e-13)

    # Custom constants (#67) affect w via R_d, R_v, g
    mars = ThermodynamicConstants(rd=190.0, rv=461.5, g=3.72)
    w_mars = vertical_velocity(
        div,
        temperature=t,
        half_pressures=p_half,
        axis=1,
        output="w",
        constants=mars,
    )
    expected_w_mars = -omega_full * 190.0 * t / (3.72 * p_full[None, :, None])
    np.testing.assert_allclose(w_mars, expected_w_mars, rtol=1e-12, atol=1e-13)


def test_vertical_velocity_hybrid_surface_boundary_and_sigma_dot() -> None:
    if not _HAS_NATIVE:
        pytest.skip("native extension unavailable")

    nlev = 16
    ak, bk = _sample_hybrid_grid(nlev)
    ps = np.array([98_000.0, 85_000.0, 101_325.0], dtype=np.float64)
    d0 = 1.0e-5
    div = np.full((3, nlev), d0, dtype=np.float64)
    ug = np.zeros((3, nlev), dtype=np.float64)
    # Prescribed surface pressure tendency balancing uniform divergence:
    # dlnps_dt = -(int div dp) / ps -> sigma_dot(surface) == 0
    dlnps_dt = -d0 * ps / ps  # == -d0

    sdot_half = vertical_velocity(
        div,
        u_grad_lnps=ug,
        dlnps_dt=dlnps_dt,
        hybrid_coefficients=(ak, bk),
        surface_pressure=ps,
        output="sigma_dot",
        level_location="half",
    )
    assert sdot_half.shape == (3, nlev + 1)
    np.testing.assert_allclose(sdot_half[:, 0], 0.0, atol=1e-15)
    np.testing.assert_allclose(sdot_half[:, -1], 0.0, atol=1e-12)


@pytest.mark.parametrize("chunk_levels", [1, 4, 16])
@pytest.mark.parametrize("output", ["omega", "w", "sigma_dot"])
def test_streaming_vertical_velocity_parity(chunk_levels: int, output: str) -> None:
    if not _HAS_NATIVE:
        pytest.skip("native extension unavailable")

    rng = np.random.default_rng(321)
    nlev = 16
    ak, bk = _sample_hybrid_grid(nlev)
    ps = rng.uniform(75_000.0, 101_500.0, size=(2, 5))
    div = rng.normal(0.0, 2.0e-5, size=(2, nlev, 5))
    ug = rng.normal(0.0, 1.0e-5, size=(2, nlev, 5))
    dt = rng.normal(0.0, 1.0e-6, size=(2, 5))
    t = rng.uniform(220.0, 290.0, size=(2, nlev, 5))
    q = rng.uniform(0.0, 0.015, size=(2, nlev, 5))

    ref = vertical_velocity(
        div,
        u_grad_lnps=ug,
        dlnps_dt=dt,
        temperature=t,
        specific_humidity=q,
        hybrid_coefficients=(ak, bk),
        surface_pressure=ps,
        axis=1,
        output=output,
        level_location="full",
    )

    acc = StreamingVerticalVelocityAccumulator(
        div.shape,
        axis=1,
        hybrid_coefficients=(ak, bk),
        surface_pressure=ps,
        dlnps_dt=dt,
        output=output,
        level_location="full",
    )
    mem = acc.estimate_memory_bytes(chunk_levels=1)
    mem16 = acc.estimate_memory_bytes(chunk_levels=16)
    assert mem["state_bytes"] == mem16["state_bytes"]
    acc_deep = StreamingVerticalVelocityAccumulator(
        (2, 500, 5),
        axis=1,
        pressure=np.linspace(1_000.0, 100_000.0, 500),
        surface_pressure=ps,
    )
    assert acc_deep.estimate_memory_bytes(1)["state_bytes"] < 500 * 10 * 8

    pieces = []
    for ks in range(0, nlev, chunk_levels):
        ke = min(ks + chunk_levels, nlev)
        pieces.append(
            acc.update(
                div[:, ks:ke, :],
                u_grad_lnps_chunk=ug[:, ks:ke, :],
                temperature_chunk=t[:, ks:ke, :],
                specific_humidity_chunk=q[:, ks:ke, :],
                k_start=ks,
                k_stop=ke,
            )
        )
    streamed = np.concatenate(pieces, axis=1)
    np.testing.assert_allclose(streamed, ref, rtol=1e-12, atol=1e-12)

    bottom = acc.finalize()
    # finalize() returns column-integrated surface pressure tendency dp_s/dt [Pa s-1]
    from fullpos import column_integral

    dp_k = np.diff(ak)[None, :, None] + np.diff(bk)[None, :, None] * ps[:, None, :]
    eff_div = div + (np.diff(bk)[None, :, None] / dp_k) * ps[:, None, :] * ug
    expected_dpdt = -column_integral(
        eff_div,
        hybrid_coefficients=(ak, bk),
        surface_pressure=ps,
        axis=1,
        divide_by_g=False,
    )
    np.testing.assert_allclose(bottom, expected_dpdt, rtol=1e-12, atol=1e-12)

    acc.reset()
    assert acc.steps_done == 0


def test_vertical_velocity_from_uv_spectral_and_nabla() -> None:
    if not _HAS_NATIVE:
        pytest.skip("native extension unavailable")

    nlev = 6
    p_half = np.linspace(10_000.0, 100_000.0, nlev + 1, dtype=np.float64)

    # 1. Spectral GaussianGrid with explicit Wave 1 ntrunc
    g_gauss = parse_grid("O16")
    lats_rad = np.deg2rad(
        np.repeat(_gaussian_latitudes_ecmwf_ro(g_gauss.nlat), g_gauss.pl)
    )
    # Non-divergent zonal jet u(phi) -> zero divergence -> omega == 0
    u_g = np.broadcast_to(
        (10.0 * np.cos(lats_rad))[None, :], (nlev, g_gauss.size)
    ).copy()
    v_g = np.zeros_like(u_g)
    omega_gauss = vertical_velocity(
        u=u_g,
        v=v_g,
        grid=g_gauss,
        ntrunc=15,
        half_pressures=p_half,
        axis=0,
    )
    assert omega_gauss.shape == (nlev, g_gauss.size)
    np.testing.assert_allclose(omega_gauss, 0.0, atol=1e-7)

    # 2. Finite-volume nabla_divergence + nabla_gradient path on RegularLatLonGrid + streaming
    g_ll = regular_latlon_grid(resolution=15.0)
    ll_lats_deg, _ = _regular_latlon_axes_ro(g_ll)
    ak, bk = _sample_hybrid_grid(nlev)
    ps_ll = 100_000.0 + 1_000.0 * np.cos(np.deg2rad(ll_lats_deg))[:, None] * np.ones(
        (1, g_ll.nlon)
    )
    u_ll = np.broadcast_to(
        (8.0 * np.cos(np.deg2rad(ll_lats_deg)))[None, :, None],
        (nlev, g_ll.nlat, g_ll.nlon),
    ).copy()
    v_ll = np.zeros_like(u_ll)

    omega_ll = vertical_velocity(
        u=u_ll,
        v=v_ll,
        grid=g_ll,
        hybrid_coefficients=(ak, bk),
        surface_pressure=ps_ll,
        axis=0,
    )
    acc = StreamingVerticalVelocityAccumulator(
        u_ll.shape,
        axis=0,
        grid=g_ll,
        hybrid_coefficients=(ak, bk),
        surface_pressure=ps_ll,
    )
    chunks = [
        acc.update(
            u_chunk=u_ll[k : k + 2], v_chunk=v_ll[k : k + 2], k_start=k, k_stop=k + 2
        )
        for k in range(0, nlev, 2)
    ]
    np.testing.assert_allclose(
        np.concatenate(chunks, axis=0), omega_ll, rtol=1e-12, atol=1e-12
    )

    # 3. Float32 (u, v) hybrid path preserves float32 dtype without f64 upcast
    u_f32 = u_ll.astype(np.float32)
    v_f32 = v_ll.astype(np.float32)
    omega_f32 = vertical_velocity(
        u=u_f32,
        v=v_f32,
        grid=g_ll,
        hybrid_coefficients=(ak, bk),
        surface_pressure=ps_ll,
        axis=0,
    )
    assert omega_f32.dtype == np.float32
    acc_f32 = StreamingVerticalVelocityAccumulator(
        u_f32.shape,
        axis=0,
        grid=g_ll,
        hybrid_coefficients=(ak, bk),
        surface_pressure=ps_ll,
        dtype=np.float32,
    )
    chunks_f32 = [
        acc_f32.update(
            u_chunk=u_f32[k : k + 2], v_chunk=v_f32[k : k + 2], k_start=k, k_stop=k + 2
        )
        for k in range(0, nlev, 2)
    ]
    out_f32 = np.concatenate(chunks_f32, axis=0)
    assert out_f32.dtype == np.float32
    np.testing.assert_allclose(out_f32, omega_f32, rtol=1e-6, atol=1e-6)


def test_vertical_velocity_xarray_accessor_and_legacy_diagnose_intact() -> None:
    if not (_HAS_NATIVE and _HAS_XARRAY):
        pytest.skip("native extension or xarray unavailable")
    fullpos.register_xarray_accessor()

    p_half = np.linspace(10_000.0, 100_000.0, 7, dtype=np.float64)
    div_da = xr.DataArray(
        np.full((6, 4, 5), -1.0e-5, dtype=np.float64),
        dims=("level", "latitude", "longitude"),
        name="div",
    )
    omega_da = div_da.fp.vertical_velocity(half_pressures=p_half)
    assert omega_da.name == "omega"
    assert omega_da.attrs["units"] == "Pa s-1"

    ds = xr.Dataset({"div": div_da})
    omega_ds = ds.fp.vertical_velocity(half_pressures=p_half)
    np.testing.assert_allclose(omega_ds.values, omega_da.values, rtol=1e-13)

    # Guardrail: existing diagnose_vertical_velocity remains untouched and functional
    p_full = 0.5 * (p_half[:-1] + p_half[1:])
    w_da = xr.DataArray(np.full((6, 4), 0.1, dtype=np.float64), dims=("level", "x"))
    t_da = xr.DataArray(np.full((6, 4), 250.0, dtype=np.float64), dims=("level", "x"))
    q_da = xr.DataArray(np.zeros((6, 4), dtype=np.float64), dims=("level", "x"))
    out_legacy = diagnose_vertical_velocity(
        w_da,
        temperature=t_da,
        specific_humidity=q_da,
        pressure=p_full,
        output="w",
    )
    assert out_legacy.shape == (6, 4)


def test_streaming_vertical_velocity_promotes_f32_accumulator_on_f64_and_mixed_chunks() -> (
    None
):
    if not _HAS_NATIVE:
        pytest.skip("native extension unavailable")

    nlev = 6
    ak, bk = _sample_hybrid_grid(nlev)
    g_ll = regular_latlon_grid(resolution=30.0)
    ll_lats_deg, ll_lons_deg = _regular_latlon_axes_ro(g_ll)
    nlat, nlon = g_ll.nlat, g_ll.nlon
    ncol = nlat * nlon
    lat_r = np.deg2rad(ll_lats_deg)[:, None]
    lon_r = np.deg2rad(ll_lons_deg)[None, :]
    ps_ll = (100_000.0 + 1_500.0 * np.cos(lat_r) * np.sin(lon_r)).astype(np.float64)

    # 1. Divergence chunks: all-f64 and mixed f32/f64 on float32 accumulator
    div64 = (
        1.000000123456789e-5
        + np.arange(nlev * nlat * nlon, dtype=np.float64).reshape(nlev, nlat, nlon)
        * 1.23456789e-13
    )
    div32 = div64.astype(np.float32)
    ref_div64 = vertical_velocity(
        div=div64, hybrid_coefficients=(ak, bk), surface_pressure=ps_ll, axis=0
    )

    acc_div = StreamingVerticalVelocityAccumulator(
        div64.shape,
        axis=0,
        hybrid_coefficients=(ak, bk),
        surface_pressure=ps_ll,
        dtype=np.float32,
    )
    div_parts = [
        acc_div.update(div64[k : k + 2], k_start=k, k_stop=k + 2)
        for k in range(0, nlev, 2)
    ]
    assert all(p.dtype == np.float64 for p in div_parts)
    np.testing.assert_allclose(
        np.concatenate(div_parts, axis=0), ref_div64, rtol=1e-13, atol=1e-13
    )

    # 2. Fused (u, v) hybrid path: mixed f32 chunk 0 -> f64 chunks 1..2 refreshes _lnps_grad_cached
    u64 = np.broadcast_to(
        (10.000000123456789 + np.cos(lat_r) * np.cos(lon_r))[None, :, :],
        (nlev, nlat, nlon),
    ).copy()
    v64 = np.broadcast_to(
        (-3.000000123456789 + 0.5 * np.sin(lat_r) * np.cos(lon_r))[None, :, :],
        (nlev, nlat, nlon),
    ).copy()
    u32 = u64.astype(np.float32)
    v32 = v64.astype(np.float32)

    u_mixed = np.concatenate([u32[:2].astype(np.float64), u64[2:]], axis=0)
    v_mixed = np.concatenate([v32[:2].astype(np.float64), v64[2:]], axis=0)
    ref_uv64 = vertical_velocity(
        u=u64,
        v=v64,
        grid=g_ll,
        hybrid_coefficients=(ak, bk),
        surface_pressure=ps_ll,
        axis=0,
    )
    ref_uv_mixed = vertical_velocity(
        u=u_mixed,
        v=v_mixed,
        grid=g_ll,
        hybrid_coefficients=(ak, bk),
        surface_pressure=ps_ll,
        axis=0,
    )

    acc_uv = StreamingVerticalVelocityAccumulator(
        u64.shape,
        axis=0,
        grid=g_ll,
        hybrid_coefficients=(ak, bk),
        surface_pressure=ps_ll,
        dtype=np.float32,
    )
    p0 = acc_uv.update(u_chunk=u32[:2], v_chunk=v32[:2], k_start=0, k_stop=2)
    p1 = acc_uv.update(u_chunk=u64[2:4], v_chunk=v64[2:4], k_start=2, k_stop=4)
    p2 = acc_uv.update(u_chunk=u64[4:], v_chunk=v64[4:], k_start=4, k_stop=6)
    assert p0.dtype == np.float32
    assert p1.dtype == np.float64
    assert p2.dtype == np.float64
    # Chunk 0 accumulated with f32 divergence/grad_lnps, so cumulative totals carry chunk-0 f32 rounding.
    np.testing.assert_allclose(p1, ref_uv_mixed[2:4], rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(p2, ref_uv_mixed[4:], rtol=1e-6, atol=1e-6)

    # Reset and reuse with all-f64 chunks matches monolithic f64 reference to 1e-13
    # (which also verifies _lnps_grad_cached was refreshed from f32 to f64 on promotion).
    acc_uv.reset()
    uv_reused = [
        acc_uv.update(
            u_chunk=u64[k : k + 2], v_chunk=v64[k : k + 2], k_start=k, k_stop=k + 2
        )
        for k in range(0, nlev, 2)
    ]
    assert all(p.dtype == np.float64 for p in uv_reused)
    np.testing.assert_allclose(
        np.concatenate(uv_reused, axis=0), ref_uv64, rtol=1e-13, atol=1e-13
    )

    # 3. Optional temperature_chunk as float64 with float32 div_chunk promotes to float64
    t64 = np.full((nlev, nlat, nlon), 255.000000123456, dtype=np.float64)
    ref_w = vertical_velocity(
        div=div32.astype(np.float64),
        temperature=t64,
        hybrid_coefficients=(ak, bk),
        surface_pressure=ps_ll,
        output="w",
        axis=0,
    )
    acc_w = StreamingVerticalVelocityAccumulator(
        div64.shape,
        axis=0,
        hybrid_coefficients=(ak, bk),
        surface_pressure=ps_ll,
        output="w",
        dtype=np.float32,
    )
    w_parts = [
        acc_w.update(
            div32[k : k + 2], temperature_chunk=t64[k : k + 2], k_start=k, k_stop=k + 2
        )
        for k in range(0, nlev, 2)
    ]
    assert all(p.dtype == np.float64 for p in w_parts)
    np.testing.assert_allclose(
        np.concatenate(w_parts, axis=0), ref_w, rtol=1e-12, atol=1e-12
    )

    # 4. Direct PyO3 native accumulator promotes when optional temperature_chunk is float64
    from fullpos._fullpos_rs import StreamingVerticalVelocityAccumulator as NativeVVel

    native_w = NativeVVel(
        1,
        nlev,
        ncol,
        ak=ak,
        bk=bk,
        ps=ps_ll.reshape(-1),
        output="w",
        dtype="float32",
        is_3d=True,
    )
    nw0 = np.asarray(
        native_w.update(
            div32[:3].reshape(1, 3, ncol),
            temperature_chunk=t64[:3].astype(np.float32).reshape(1, 3, ncol),
            k_start=0,
            k_stop=3,
        )
    )
    nw1 = np.asarray(
        native_w.update(
            div32[3:].reshape(1, 3, ncol),
            temperature_chunk=t64[3:].reshape(1, 3, ncol),
            k_start=3,
            k_stop=6,
        )
    )
    assert nw0.dtype == np.float32
    assert nw1.dtype == np.float64
    np.testing.assert_allclose(
        nw1.reshape(3, nlat, nlon), ref_w[3:], rtol=1e-12, atol=1e-12
    )


def test_streaming_vertical_velocity_rejected_f64_chunk_preserves_f32_dtype() -> None:
    ak, bk = _sample_hybrid_grid(6)
    nlev, nlat, nlon = 6, 2, 3
    rng = np.random.default_rng(73)
    ps = np.full((nlat, nlon), 100_500.0, dtype=np.float32)
    div32 = rng.normal(0.0, 1.0e-5, size=(nlev, nlat, nlon)).astype(np.float32)

    acc_ref = StreamingVerticalVelocityAccumulator(
        div32.shape,
        axis=0,
        hybrid_coefficients=(ak, bk),
        surface_pressure=ps,
        output="omega",
        dtype=np.float32,
    )
    ref0 = acc_ref.update(div32[:3], k_start=0, k_stop=3)
    ref1 = acc_ref.update(div32[3:], k_start=3, k_stop=6)

    acc = StreamingVerticalVelocityAccumulator(
        div32.shape,
        axis=0,
        hybrid_coefficients=(ak, bk),
        surface_pressure=ps,
        output="omega",
        dtype=np.float32,
    )
    c0 = acc.update(div32[:3], k_start=0, k_stop=3)
    assert c0.dtype == np.float32
    bytes_before = acc.estimate_memory_bytes(1)["per_level_input_bytes"]

    # Invalid f64 div_chunk (wrong non-vertical dims) must not promote _dtype.
    bad_div64 = np.zeros((3, nlat + 1, nlon), dtype=np.float64)
    with pytest.raises(ValueError, match="non-vertical dims"):
        acc.update(bad_div64, k_start=3, k_stop=6)
    assert acc._dtype == np.dtype(np.float32)
    assert acc.estimate_memory_bytes(1)["per_level_input_bytes"] == bytes_before

    # Invalid f64 auxiliary chunk (wrong vertical chunk length) must also leave _dtype at float32.
    bad_ug64 = np.zeros((2, nlat, nlon), dtype=np.float64)
    with pytest.raises(ValueError, match="vertical chunk size"):
        acc.update(div32[3:], u_grad_lnps_chunk=bad_ug64, k_start=3, k_stop=6)
    assert acc._dtype == np.dtype(np.float32)
    assert acc.estimate_memory_bytes(1)["per_level_input_bytes"] == bytes_before

    # Subsequent valid f32 chunk still computes and emits float32 matching pure-f32 reference.
    c1 = acc.update(div32[3:], k_start=3, k_stop=6)
    assert acc._dtype == np.dtype(np.float32)
    assert c1.dtype == np.float32
    np.testing.assert_allclose(c0, ref0, rtol=0.0, atol=0.0)
    np.testing.assert_allclose(c1, ref1, rtol=0.0, atol=0.0)
