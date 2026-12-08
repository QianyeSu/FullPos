from __future__ import annotations

import numpy as np
import pytest

from fullpos import (
    StreamingColumnCumsumAccumulator,
    ThermodynamicConstants,
    column_cumsum,
    column_integral,
)
from fullpos._vertical.column_integral import _prod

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


@pytest.mark.parametrize("direction", ["top_down", "bottom_up"])
@pytest.mark.parametrize("level_location", ["full", "half"])
def test_column_cumsum_endpoints_match_column_integral(
    direction: str, level_location: str
) -> None:
    if not _HAS_NATIVE:
        pytest.skip("native extension unavailable")

    rng = np.random.default_rng(42)
    nlev = 16
    ak, bk = _sample_hybrid_grid(nlev)
    ps = rng.uniform(75_000.0, 102_000.0, size=(3, 4))
    vals = rng.normal(2.5, 0.8, size=(3, nlev, 4))

    cs = column_cumsum(
        vals,
        hybrid_coefficients=(ak, bk),
        surface_pressure=ps,
        axis=1,
        direction=direction,
        level_location=level_location,
    )
    tot = column_integral(
        vals,
        hybrid_coefficients=(ak, bk),
        surface_pressure=ps,
        axis=1,
    )

    exp_nlev = nlev + (1 if level_location == "half" else 0)
    assert cs.shape == (3, exp_nlev, 4)

    if level_location == "half":
        if direction == "top_down":
            np.testing.assert_allclose(cs[:, 0, :], 0.0, atol=1e-14)
            np.testing.assert_allclose(cs[:, -1, :], tot, rtol=1e-13, atol=1e-13)
        else:
            np.testing.assert_allclose(cs[:, -1, :], 0.0, atol=1e-14)
            np.testing.assert_allclose(cs[:, 0, :], tot, rtol=1e-13, atol=1e-13)
    else:
        if direction == "top_down":
            np.testing.assert_allclose(cs[:, -1, :], tot, rtol=1e-13, atol=1e-13)
        else:
            np.testing.assert_allclose(cs[:, 0, :], tot, rtol=1e-13, atol=1e-13)

    # Full-level cumulative values match upper/lower interior half-level values
    if level_location == "full":
        cs_half = column_cumsum(
            vals,
            hybrid_coefficients=(ak, bk),
            surface_pressure=ps,
            axis=1,
            direction=direction,
            level_location="half",
        )
        if direction == "top_down":
            np.testing.assert_allclose(cs, cs_half[:, 1:, :], rtol=1e-13, atol=1e-13)
        else:
            np.testing.assert_allclose(cs, cs_half[:, :-1, :], rtol=1e-13, atol=1e-13)


@pytest.mark.parametrize("chunk_levels", [1, 4, 16])
@pytest.mark.parametrize("direction", ["top_down", "bottom_up"])
@pytest.mark.parametrize("level_location", ["full", "half"])
def test_streaming_column_cumsum_parity_chunk_sizes(
    chunk_levels: int, direction: str, level_location: str
) -> None:
    if not _HAS_NATIVE:
        pytest.skip("native extension unavailable")

    rng = np.random.default_rng(123)
    nlev = 16
    ak, bk = _sample_hybrid_grid(nlev)
    ps = rng.uniform(70_000.0, 101_500.0, size=(2, 5))
    vals = rng.normal(1.2, 0.4, size=(2, nlev, 5))
    p_top = 15_000.0
    p_bottom = rng.uniform(60_000.0, 95_000.0, size=(2, 5))

    ref = column_cumsum(
        vals,
        hybrid_coefficients=(ak, bk),
        surface_pressure=ps,
        p_top=p_top,
        p_bottom=p_bottom,
        axis=1,
        direction=direction,
        level_location=level_location,
        divide_by_g=False,
    )

    acc = StreamingColumnCumsumAccumulator(
        vals.shape,
        axis=1,
        hybrid_coefficients=(ak, bk),
        surface_pressure=ps,
        p_top=p_top,
        p_bottom=p_bottom,
        direction=direction,
        level_location=level_location,
        divide_by_g=False,
    )
    mem = acc.estimate_memory_bytes(chunk_levels=1)
    mem16 = acc.estimate_memory_bytes(chunk_levels=16)
    assert mem["state_bytes"] == mem16["state_bytes"]
    # Verify O(1) wrt nlev (state does not allocate nlev * ncol 3D buffer)
    acc_deep = StreamingColumnCumsumAccumulator(
        (2, 500, 5),
        axis=1,
        pressure=np.linspace(1_000.0, 100_000.0, 500),
        surface_pressure=ps,
    )
    assert acc_deep.estimate_memory_bytes(1)["state_bytes"] < 500 * _prod(ps.shape) * 8

    pieces = []
    if direction == "top_down":
        for ks in range(0, nlev, chunk_levels):
            ke = min(ks + chunk_levels, nlev)
            pieces.append(acc.update(vals[:, ks:ke, :], k_start=ks, k_stop=ke))
    else:
        for ke in range(nlev, 0, -chunk_levels):
            ks = max(ke - chunk_levels, 0)
            pieces.append(acc.update(vals[:, ks:ke, :], k_start=ks, k_stop=ke))
        pieces.reverse()

    streamed = np.concatenate(pieces, axis=1)
    np.testing.assert_allclose(streamed, ref, rtol=1e-12, atol=1e-12)

    tot_stream = acc.finalize()
    expected_tot = ref[:, -1, :] if direction == "top_down" else ref[:, 0, :]
    np.testing.assert_allclose(tot_stream, expected_tot, rtol=1e-12, atol=1e-12)

    # Test reset() reuse
    acc.reset()
    assert acc.steps_done == 0
    full_pass = acc.update(vals)
    np.testing.assert_allclose(full_pass, ref, rtol=1e-12, atol=1e-12)


def test_column_cumsum_pressure_bounds_skipna_f32_and_custom_constants() -> None:
    if not _HAS_NATIVE:
        pytest.skip("native extension unavailable")

    p_half = np.linspace(10_000.0, 100_000.0, 9, dtype=np.float64)
    vals = np.ones((2, 8), dtype=np.float64)
    vals[1, 3] = np.nan

    # skipna=False propagates NaN after missing layer; skipna=True skips it
    out_strict = column_cumsum(vals, half_pressures=p_half, skipna=False)
    out_skip = column_cumsum(vals, half_pressures=p_half, skipna=True)
    assert np.isnan(out_strict[1, 3:]).all()
    assert np.isfinite(out_skip[1]).all()
    dp_layer = 90_000.0 / 8.0
    np.testing.assert_allclose(out_skip[1, -1], 7.0 * dp_layer / _RG, rtol=1e-12)

    # Bounds [p_top, p_bottom] on full pressures
    p_full = 0.5 * (p_half[:-1] + p_half[1:])
    bounded = column_cumsum(
        np.ones((2, 8), dtype=np.float64),
        pressure=p_full,
        p_top=20_000.0,
        p_bottom=80_000.0,
    )
    np.testing.assert_allclose(bounded[:, -1], 60_000.0 / _RG, rtol=1e-12)

    # float32 + custom #67 constants (Mars g=3.72)
    mars = ThermodynamicConstants(g=3.72)
    f32_vals = np.full((2, 8), 2.0, dtype=np.float32)
    out_mars = column_cumsum(f32_vals, half_pressures=p_half, constants=mars)
    assert out_mars.dtype == np.float32
    np.testing.assert_allclose(
        out_mars[:, -1], 2.0 * 90_000.0 / 3.72, rtol=1e-6, atol=1e-4
    )


def test_column_cumsum_xarray_and_accessor() -> None:
    if not (_HAS_NATIVE and _HAS_XARRAY):
        pytest.skip("native extension or xarray unavailable")
    fullpos.register_xarray_accessor()

    nlev = 8
    ak, bk = _sample_hybrid_grid(nlev)
    ps = np.full((2, 3, 4), 100_000.0, dtype=np.float64)
    data = np.ones((2, nlev, 3, 4), dtype=np.float64)

    da = xr.DataArray(
        data,
        dims=("time", "level", "lat", "lon"),
        coords={"level": np.arange(1, nlev + 1), "lat": [-30.0, 0.0, 30.0]},
        attrs={"units": "1"},
        name="field",
    )
    ps_da = xr.DataArray(ps, dims=("time", "lat", "lon"), attrs={"units": "Pa"})
    cs_da = da.fp.column_cumsum(
        hybrid_coefficients=(ak, bk),
        surface_pressure=ps_da,
        level_location="half",
    )
    assert cs_da.dims == ("time", "level_half", "lat", "lon")
    assert cs_da.sizes["level_half"] == nlev + 1
    np.testing.assert_allclose(cs_da.values[:, -1, :, :], 100_000.0 / _RG, rtol=1e-12)

    ds = xr.Dataset({"a": da, "b": 2.0 * da, "sp": ps_da})
    cs_ds = ds.fp.column_cumsum(
        hybrid_coefficients=(ak, bk),
        variables=["a", "b"],
        chunks={"time": 1},
    )
    assert set(cs_ds.data_vars) == {"a", "b"}
    np.testing.assert_allclose(cs_ds["b"].values[:, -1, :, :], 200_000.0 / _RG, rtol=1e-12)
