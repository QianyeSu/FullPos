"""Physics column dispatch: ``auto_stream`` / ``budget`` contracts and mixed-input slabbing."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
import xarray as xr

import fullpos
import fullpos._physics._dispatch as disp
import fullpos._physics.aerosol as aer
import fullpos._physics.pbl as pbl
import fullpos.physics as fp_physics
from fullpos._resource_budget import resolve_slab_chunk_size


def _field(
    values: np.ndarray, dims: tuple[str, ...] = ("lev", "lat", "lon")
) -> xr.DataArray:
    return xr.DataArray(values, dims=dims)


def _refractivity_inputs() -> tuple[xr.DataArray, ...]:
    n = 8
    one = np.ones((n, 4, 4))
    t = _field(280 + 2 * np.arange(n)[:, None, None] * one)
    q = _field(0.005 * one)
    p = _field(np.linspace(40000, 100000, n)[:, None, None] * one)
    geom = _field(np.linspace(5000, 10, n)[:, None, None] * one)
    return t, q, p, geom


def test_resolve_slab_chunk_size_respects_tight_max_mem_without_operator() -> None:
    with fullpos.resource_budget(max_mem=2_000_000):
        np.testing.assert_equal(
            resolve_slab_chunk_size(16, 250_000, 8, n_active_fields=1), 1
        )


def test_auto_stream_false_uses_single_vertical_chunk(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: list[int] = []
    orig = disp._resolve_column_ranges

    def spy(*args: Any, **kwargs: Any) -> Any:
        out = orig(*args, **kwargs)
        seen.append(len(out))
        return out

    monkeypatch.setattr(disp, "_resolve_column_ranges", spy)
    t, q, p, geom = _refractivity_inputs()
    ref = pbl.diagnose_refractivity_ducting(
        t, q, p, geom, vertical_dim="lev", auto_stream=False
    )
    with fullpos.resource_budget(max_mem=4096):
        pbl.diagnose_refractivity_ducting(
            t, q, p, geom, vertical_dim="lev", auto_stream=False
        )
    pbl.diagnose_refractivity_ducting(
        t, q, p, geom, vertical_dim="lev", chunks={"lev": 4}, auto_stream=False
    )
    assert seen
    np.testing.assert_equal(set(seen), {1})
    assert ref is not None


def test_return_refractivity_rejects_forced_streaming() -> None:
    t, q, p, geom = _refractivity_inputs()
    with pytest.raises(ValueError, match="return_refractivity"):
        pbl.diagnose_refractivity_ducting(
            t,
            q,
            p,
            geom,
            vertical_dim="lev",
            return_refractivity=True,
            auto_stream=True,
        )
    ref = pbl.diagnose_refractivity_ducting(
        t, q, p, geom, vertical_dim="lev", return_refractivity=True, auto_stream=False
    )
    out = pbl.diagnose_refractivity_ducting(
        t, q, p, geom, vertical_dim="lev", return_refractivity=True, auto_stream=None
    )
    ref_f = ref if isinstance(ref, dict) else {"out": ref}
    out_f = out if isinstance(out, dict) else {"out": out}
    np.testing.assert_equal(sorted(out_f), sorted(ref_f))
    for key in ref_f:
        np.testing.assert_allclose(
            np.asarray(out_f[key]),
            np.asarray(ref_f[key]),
            rtol=1e-11,
            atol=1e-12,
            equal_nan=True,
        )


def test_explicit_budget_matches_context_budget_slab_plan(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recorded: list[Any] = []
    orig = pbl.resolve_leading_slab_chunks

    def spy(*args: Any, **kwargs: Any) -> Any:
        out = orig(*args, **kwargs)
        recorded.append(out)
        return out

    monkeypatch.setattr(pbl, "resolve_leading_slab_chunks", spy)
    big = lambda v: _field(v * np.ones((6, 64, 64)))  # noqa: E731
    gg = _field(np.linspace(3000, 10, 6)[:, None, None] * np.ones((6, 64, 64)))
    args = (big(5.0), big(2.0), big(280.0), big(0.004), gg)
    out_b = pbl.diagnose_layer_richardson(
        *args, vertical_dim="lev", budget=fullpos.ResourceBudget(max_mem=64 * 1024)
    )
    with fullpos.resource_budget(max_mem=64 * 1024):
        out_c = pbl.diagnose_layer_richardson(*args, vertical_dim="lev")
    assert recorded[0] == recorded[1]
    np.testing.assert_allclose(
        np.asarray(out_b), np.asarray(out_c), rtol=1e-11, atol=1e-12, equal_nan=True
    )


def test_cloud_cover_dataarray_with_numpy_p_half_horizontal_chunks() -> None:
    nlev, ny, nx = 6, 4, 4
    rng = np.random.default_rng(1)
    cc = _field(rng.random((nlev, ny, nx)))
    p_half = np.linspace(0.0, 101325.0, nlev + 1)[:, None, None] * np.ones(
        (nlev + 1, ny, nx)
    )
    ref = fp_physics.diagnose_cloud_cover(
        p_half, cc, vertical_dim="lev", auto_stream=False
    )
    got = fp_physics.diagnose_cloud_cover(
        p_half, cc, vertical_dim="lev", chunks={"lat": 2}, auto_stream=False
    )
    assert set(ref) == set(got)
    for key in ref:
        np.testing.assert_allclose(
            np.asarray(got[key]),
            np.asarray(ref[key]),
            rtol=1e-11,
            atol=1e-12,
            equal_nan=True,
        )


def test_sea_fog_dataarray_with_numpy_p_half_horizontal_chunks() -> None:
    nlev, ny, nx = 6, 4, 4
    rng = np.random.default_rng(2)
    shp = (nlev, ny, nx)
    t = _field(280.0 - np.arange(nlev)[:, None, None] + rng.random(shp))
    q = _field(0.004 + 0.001 * rng.random(shp))
    p = _field(np.linspace(80000.0, 101000.0, nlev)[:, None, None] * np.ones(shp))
    geom = _field(np.linspace(2000.0, 10.0, nlev)[:, None, None] * np.ones(shp))
    ql, qi, qr, qs = (_field(1e-5 * rng.random(shp)) for _ in range(4))
    cc = _field(rng.random(shp))
    p_half = np.linspace(78000.0, 102000.0, nlev + 1)[:, None, None] * np.ones(
        (nlev + 1, ny, nx)
    )
    args = (t, q, p, geom, ql, qi, qr, qs, cc)
    ref = fp_physics.diagnose_sea_fog(*args, p_half=p_half, vertical_dim="lev")
    got = fp_physics.diagnose_sea_fog(
        *args, p_half=p_half, vertical_dim="lev", chunks={"lat": 2}, auto_stream=False
    )
    assert set(ref) == set(got)
    for key in ref:
        np.testing.assert_allclose(
            np.asarray(got[key]),
            np.asarray(ref[key]),
            rtol=1e-12,
            atol=1e-12,
            equal_nan=True,
        )


def test_aerosol_explicit_budget_matches_context_budget_slab_plan(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recorded: list[Any] = []
    orig = aer.resolve_leading_slab_chunks

    def spy(*args: Any, **kwargs: Any) -> Any:
        out = orig(*args, **kwargs)
        recorded.append(out)
        return out

    monkeypatch.setattr(aer, "resolve_leading_slab_chunks", spy)
    shp = (6, 64, 64)
    one = np.ones(shp)
    p = _field(np.linspace(100000.0, 50000.0, 6)[:, None, None] * one)
    dp = _field(5000.0 * one)
    t = _field(280.0 * one)
    q = _field(0.004 * one)
    species = {
        k: _field(1e-9 * one)
        for k in (
            "ss1",
            "ss2",
            "ss3",
            "dd1",
            "dd2",
            "dd3",
            "om_phil",
            "om_phob",
            "bc_phil",
            "bc_phob",
            "su",
        )
    }
    budget = fullpos.ResourceBudget(max_mem=64 * 1024)
    out_b = fp_physics.diagnose_aerosol_optics_550nm(
        p, dp, t, q, vertical_dim="lev", budget=budget, **species
    )
    with fullpos.resource_budget(max_mem=64 * 1024):
        out_c = fp_physics.diagnose_aerosol_optics_550nm(
            p, dp, t, q, vertical_dim="lev", **species
        )
    assert len(recorded) == 2 and recorded[0] == recorded[1] and recorded[0] is not None
    assert set(out_b) == set(out_c)
    for key in out_b:
        np.testing.assert_allclose(
            np.asarray(out_b[key]),
            np.asarray(out_c[key]),
            rtol=1e-11,
            atol=1e-12,
            equal_nan=True,
        )


def test_run_column_streamed_numpy_horizontal_slabs_under_tight_budget() -> None:
    rng = np.random.default_rng(7)
    arr = rng.normal(10.0, 2.0, size=(8, 12, 10))
    expected_sum = arr.sum(axis=0)
    expected_max = arr.max(axis=0)

    class _SumMaxAcc:
        def __init__(self, spatial_shape: tuple[int, ...]) -> None:
            self._sum = np.zeros(spatial_shape, dtype=np.float64)
            self._max = np.full(spatial_shape, -np.inf, dtype=np.float64)

        def update(self, v_chunk: np.ndarray) -> bool:
            self._sum += v_chunk.sum(axis=0)
            self._max = np.maximum(self._max, v_chunk.max(axis=0))
            return False

        def finalize(self, consume: bool = False) -> dict[str, np.ndarray]:
            return {"sum": self._sum, "max": self._max}

    slab_shapes: list[tuple[int, ...]] = []

    def make_acc(block: np.ndarray, selection: dict[str, slice]) -> _SumMaxAcc:
        slab_shapes.append(tuple(block.shape))
        return _SumMaxAcc(block.shape[1:])

    def feed_chunk(
        acc: _SumMaxAcc,
        v_chunk: np.ndarray,
        k_start: int,
        k_stop: int,
        selection: dict[str, slice],
    ) -> bool:
        return acc.update(v_chunk)

    # 1. allow_vertical_stream=False under tight max_mem splits horizontally
    slab_shapes.clear()
    with fullpos.resource_budget(max_mem="4KiB"):
        out_no_vstream = disp.run_column_streamed(
            arr,
            make_accumulator=make_acc,
            feed_chunk=feed_chunk,
            axis=0,
            allow_vertical_stream=False,
            drop_vertical_dim=True,
        )
    assert len(slab_shapes) > 1
    np.testing.assert_allclose(
        out_no_vstream["sum"], expected_sum, rtol=1e-12, atol=1e-12
    )
    np.testing.assert_allclose(
        out_no_vstream["max"], expected_max, rtol=1e-12, atol=1e-12
    )

    # 2. allow_vertical_stream=True when one vertical level exceeds tight max_mem also splits horizontally
    slab_shapes.clear()
    with fullpos.resource_budget(max_mem=512):
        out_vstream = disp.run_column_streamed(
            arr,
            make_accumulator=make_acc,
            feed_chunk=feed_chunk,
            axis=0,
            allow_vertical_stream=True,
            drop_vertical_dim=True,
        )
    assert len(slab_shapes) > 1
    np.testing.assert_allclose(out_vstream["sum"], expected_sum, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(out_vstream["max"], expected_max, rtol=1e-12, atol=1e-12)
