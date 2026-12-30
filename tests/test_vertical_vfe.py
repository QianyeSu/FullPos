"""Domain unit tests for OpenIFS CY50R1 VFE operators (``VERDERFE`` / ``VERINTS``)."""

from __future__ import annotations

import pickle
import subprocess
import sys
from typing import Any

import numpy as np
import pytest

from fullpos._resource_budget import PlannerPolicy, ResourceBudget


def _has_native_vfe() -> bool:
    try:
        import fullpos._fullpos_rs as rs
    except ImportError:
        return False
    return all(
        hasattr(rs, name) for name in ("VfeConfig", "vfe_verderfe", "vfe_verints")
    )


def _dense_p1_mass_matrix(
    deta_ratio: np.ndarray,
    delph: np.ndarray,
    rdelpf: np.ndarray,
    pcorr: float = 1.0,
) -> np.ndarray:
    """Build exact tridiagonal matrix inverted by OpenIFS ``VERDERFE`` for one column."""
    nlev = deta_ratio.size
    nh = nlev + 1
    delta = delph.astype(np.float64) / deta_ratio.astype(np.float64)
    mat = np.zeros((nh, nh), dtype=np.float64)
    mat[0, 0] = rdelpf[0] * (delta[0] / 3.0)
    mat[0, 1] = rdelpf[0] * (delta[0] / 6.0)
    for j in range(1, nlev):
        mat[j, j - 1] = rdelpf[j] * (delta[j - 1] / 6.0)
        mat[j, j] = rdelpf[j] * ((delta[j - 1] + delta[j]) / 3.0)
        mat[j, j + 1] = rdelpf[j] * (delta[j] / 6.0)
    mat[nlev, nlev - 1] = rdelpf[nlev] * ((pcorr * delta[nlev - 1]) / 6.0)
    mat[nlev, nlev] = rdelpf[nlev] * (delta[nlev - 1] / 3.0)
    return mat


def _sample_vfe_problem(
    spatial_shape: tuple[int, ...] = (3, 4),
    nlev: int = 6,
    *,
    dtype: Any = np.float64,
    seed: int = 123,
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    nh = nlev + 1
    deta_ratio = rng.uniform(0.75, 1.35, size=nlev).astype(np.float64)
    delph = rng.uniform(800.0, 15_000.0, size=(*spatial_shape, nlev)).astype(dtype)
    rdelpf = (1.0 / rng.uniform(500.0, 12_000.0, size=(*spatial_shape, nh))).astype(
        dtype
    )
    x_true = rng.normal(0.0, 1.5, size=(*spatial_shape, nh)).astype(dtype)
    pcorr = rng.uniform(0.8, 1.2, size=spatial_shape).astype(dtype)

    pin = np.empty((*spatial_shape, nh), dtype=dtype)
    for idx in np.ndindex(*spatial_shape):
        mat = _dense_p1_mass_matrix(
            deta_ratio,
            delph[idx],
            rdelpf[idx],
            pcorr=float(pcorr[idx]),
        )
        pin[idx] = (mat @ x_true[idx].astype(np.float64)).astype(dtype)

    pinte = rng.normal(0.0, 0.25, size=(nh, nlev)).astype(np.float64)
    return {
        "deta_ratio": deta_ratio,
        "delph": delph,
        "rdelpf": rdelpf,
        "pin": pin,
        "pcorr": pcorr,
        "x_true": x_true,
        "pinte": pinte,
    }


def test_vfe_lazy_imports() -> None:
    code = (
        "import sys, fullpos, fullpos.vertical, fullpos._vertical.vfe; "
        "assert 'xarray' not in sys.modules; "
        "assert 'pandas' not in sys.modules; "
        "assert 'dask' not in sys.modules"
    )
    subprocess.run([sys.executable, "-B", "-c", code], check=True)


@pytest.mark.skipif(not _has_native_vfe(), reason="compiled VFE bindings required")
def test_vfe_config_surface() -> None:
    from fullpos.vertical import VfeConfig, coerce_vfe_config

    cfg = VfeConfig()
    assert cfg.is_default
    assert cfg.default_pcorr == 1.0
    assert cfg.apply_pcorr is True
    assert cfg.pinte_row is None
    assert cfg.validate_inputs is True
    assert cfg.overrides() == {}
    assert coerce_vfe_config(None) is None
    assert coerce_vfe_config(cfg) is None

    custom = VfeConfig.from_mapping(
        {"default_pcorr": 0.9, "pinte_row": 0, "apply_pcorr": False}
    )
    assert not custom.is_default
    assert custom.default_pcorr == pytest.approx(0.9)
    assert custom.pinte_row == 0
    assert custom.apply_pcorr is False
    assert custom.overrides() == {
        "default_pcorr": 0.9,
        "apply_pcorr": False,
        "pinte_row": 0,
    }
    assert coerce_vfe_config({"default_pcorr": 0.9}) == VfeConfig(default_pcorr=0.9)

    replaced = custom.replace(pinte_row=2, default_pcorr=1.0)
    assert replaced.pinte_row == 2
    assert replaced.default_pcorr == 1.0
    assert pickle.loads(pickle.dumps(replaced)) == replaced

    with pytest.raises((ValueError, TypeError)):
        VfeConfig(default_pcorr=float("nan"))
    with pytest.raises((ValueError, TypeError)):
        VfeConfig(pinte_row=-1)
    with pytest.raises((ValueError, TypeError)):
        VfeConfig(apply_pcorr="yes")  # type: ignore[arg-type]


@pytest.mark.skipif(not _has_native_vfe(), reason="compiled VFE bindings required")
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("axis", [-1, 0, 1])
def test_verderfe_numpy_parity_and_axes(dtype: Any, axis: int) -> None:
    from fullpos.vertical import VfeConfig, verderfe

    prob = _sample_vfe_problem((3, 5), nlev=6, dtype=dtype)
    pin = np.moveaxis(prob["pin"], -1, axis)
    delph = np.moveaxis(prob["delph"], -1, axis)
    rdelpf = np.moveaxis(prob["rdelpf"], -1, axis)
    expected = np.moveaxis(prob["x_true"], -1, axis)

    out = verderfe(
        pin,
        delph,
        rdelpf,
        prob["deta_ratio"],
        pcorr=prob["pcorr"],
        axis=axis,
    )
    assert out.dtype == np.dtype(dtype)
    assert out.shape == pin.shape
    rtol = 1e-11 if dtype == np.float64 else 1e-4
    atol = 1e-12 if dtype == np.float64 else 1e-4
    np.testing.assert_allclose(out, expected, rtol=rtol, atol=atol)

    # apply_pcorr=False matches pcorr=None (1.0)
    out_unit = verderfe(pin, delph, rdelpf, prob["deta_ratio"], axis=axis)
    out_nopcorr = verderfe(
        pin,
        delph,
        rdelpf,
        prob["deta_ratio"],
        pcorr=prob["pcorr"],
        config=VfeConfig(apply_pcorr=False),
        axis=axis,
    )
    np.testing.assert_array_equal(out_nopcorr, out_unit)


@pytest.mark.skipif(not _has_native_vfe(), reason="compiled VFE bindings required")
def test_verderfe_1d_and_shared_profile_broadcast() -> None:
    from fullpos.vertical import verderfe

    prob = _sample_vfe_problem((2, 3), nlev=5, dtype=np.float64)
    # 1D single column with scalar pcorr
    out_1d = verderfe(
        prob["pin"][0, 0],
        prob["delph"][0, 0],
        prob["rdelpf"][0, 0],
        prob["deta_ratio"],
        pcorr=float(prob["pcorr"][0, 0]),
    )
    np.testing.assert_allclose(out_1d, prob["x_true"][0, 0], rtol=1e-12, atol=1e-12)

    # Shared 1D delph / rdelpf across 2D spatial columns
    delph_1d = prob["delph"][0, 0]
    rdelpf_1d = prob["rdelpf"][0, 0]
    pin_shared = np.empty_like(prob["pin"])
    mat = _dense_p1_mass_matrix(prob["deta_ratio"], delph_1d, rdelpf_1d, pcorr=1.15)
    for idx in np.ndindex(2, 3):
        pin_shared[idx] = mat @ prob["x_true"][idx]

    out_shared = verderfe(
        pin_shared, delph_1d, rdelpf_1d, prob["deta_ratio"], pcorr=1.15
    )
    np.testing.assert_allclose(out_shared, prob["x_true"], rtol=1e-12, atol=1e-12)


@pytest.mark.skipif(not _has_native_vfe(), reason="compiled VFE bindings required")
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("axis", [-1, 0, 1])
def test_verints_numpy_parity_and_rows(dtype: Any, axis: int) -> None:
    from fullpos.vertical import VfeConfig, verints

    rng = np.random.default_rng(77)
    klevout, klevin = 5, 7
    pinte = rng.normal(0.0, 0.4, size=(klevout, klevin)).astype(np.float64)
    pin_base = rng.normal(0.0, 2.0, size=(3, 4, klevin)).astype(dtype)
    pin = np.moveaxis(pin_base, -1, axis)

    out = verints(pin, pinte, axis=axis)
    expected = np.einsum("ijk,k->ij", pin_base.astype(np.float64), pinte[-1]).astype(
        dtype
    )
    assert out.dtype == np.dtype(dtype)
    assert out.shape == (3, 4)
    rtol = 1e-12 if dtype == np.float64 else 1e-5
    atol = 1e-12 if dtype == np.float64 else 1e-5
    np.testing.assert_allclose(out, expected, rtol=rtol, atol=atol)

    # Custom pinte_row and 1D weight vector
    out_r1 = verints(pin, pinte, config=VfeConfig(pinte_row=1), axis=axis)
    exp_r1 = np.einsum("ijk,k->ij", pin_base.astype(np.float64), pinte[1]).astype(dtype)
    np.testing.assert_allclose(out_r1, exp_r1, rtol=rtol, atol=atol)

    out_1d_w = verints(pin_base[0, 0], pinte[-1])
    exp_1d = np.array(np.dot(pin_base[0, 0].astype(np.float64), pinte[-1]), dtype=dtype)
    np.testing.assert_allclose(out_1d_w, exp_1d, rtol=rtol, atol=atol)


@pytest.mark.skipif(not _has_native_vfe(), reason="compiled VFE bindings required")
def test_vfe_planner_budget_and_policy_slabbing() -> None:
    from fullpos.vertical import verderfe, verints

    prob = _sample_vfe_problem((12, 8), nlev=6, dtype=np.float64)
    tight_budget = ResourceBudget(max_mem="4KiB")
    tight_policy = PlannerPolicy(
        slab_min_chunk_bytes=64, slab_target_bytes=512, slab_budget_fraction=0.5
    )

    out_monolithic = verderfe(
        prob["pin"],
        prob["delph"],
        prob["rdelpf"],
        prob["deta_ratio"],
        pcorr=prob["pcorr"],
    )
    out_slabbed = verderfe(
        prob["pin"],
        prob["delph"],
        prob["rdelpf"],
        prob["deta_ratio"],
        pcorr=prob["pcorr"],
        budget=tight_budget,
        policy=tight_policy,
    )
    np.testing.assert_allclose(out_slabbed, out_monolithic, rtol=1e-13, atol=1e-13)

    pin_full = prob["delph"]
    pinte = prob["pinte"]
    int_mono = verints(pin_full, pinte)
    int_slab = verints(
        pin_full, pinte, budget=tight_budget, policy=tight_policy, chunks=17
    )
    np.testing.assert_allclose(int_slab, int_mono, rtol=1e-13, atol=1e-13)


@pytest.mark.skipif(not _has_native_vfe(), reason="compiled VFE bindings required")
def test_vfe_xarray_dask_and_fp_accessors() -> None:
    xr = pytest.importorskip("xarray")
    dask = pytest.importorskip("dask")
    da = pytest.importorskip("dask.array")
    import fullpos
    from fullpos.vertical import verderfe, verints

    fullpos.register_xarray_accessor()

    prob = _sample_vfe_problem((4, 6), nlev=5, dtype=np.float64)
    lat = np.linspace(-30.0, 30.0, 4)
    lon = np.linspace(0.0, 100.0, 6)
    lev_f = np.arange(5)
    lev_h = np.arange(6)

    pin_da = xr.DataArray(
        prob["pin"],
        dims=("lat", "lon", "half_level"),
        coords={"lat": lat, "lon": lon, "half_level": lev_h},
        name="field_h",
        attrs={"units": "Pa", "long_name": "Half-level field"},
    )
    # Transposed dim order for delph to test dim alignment
    delph_da = xr.DataArray(
        np.moveaxis(prob["delph"], -1, 0),
        dims=("level", "lat", "lon"),
        coords={"level": lev_f, "lat": lat, "lon": lon},
    )
    rdelpf_da = xr.DataArray(
        prob["rdelpf"],
        dims=("lat", "lon", "half_level"),
        coords={"lat": lat, "lon": lon, "half_level": lev_h},
    )
    pcorr_da = xr.DataArray(
        prob["pcorr"], dims=("lat", "lon"), coords={"lat": lat, "lon": lon}
    )

    res_da = pin_da.fp.verderfe(delph_da, rdelpf_da, prob["deta_ratio"], pcorr=pcorr_da)
    assert isinstance(res_da, xr.DataArray)
    assert res_da.dims == ("lat", "lon", "half_level")
    assert "fullpos verderfe" in res_da.attrs.get("history", "")
    np.testing.assert_allclose(res_da.values, prob["x_true"], rtol=1e-12, atol=1e-12)

    # Dataset .fp.verderfe and .fp.verints
    ds = xr.Dataset(
        {
            "pin": pin_da,
            "delph": delph_da,
            "rdelpf": rdelpf_da,
            "pcorr": pcorr_da,
        }
    )
    ds_der = ds.fp.verderfe(deta_ratio=prob["deta_ratio"])
    np.testing.assert_allclose(ds_der.values, prob["x_true"], rtol=1e-12, atol=1e-12)
    ds_der_named = ds.fp.verderfe(
        pin="pin",
        delph="delph",
        rdelpf="rdelpf",
        deta_ratio=prob["deta_ratio"],
        pcorr="pcorr",
    )
    np.testing.assert_allclose(
        ds_der_named.values, prob["x_true"], rtol=1e-12, atol=1e-12
    )

    pinte_full = prob["pinte"][:, :5]
    ds_int = ds.fp.verints(pinte_full, pin="delph", vertical_dim="level")
    exp_int = np.einsum("kij,k->ij", delph_da.values, pinte_full[-1])
    assert ds_int.dims == ("lat", "lon")
    np.testing.assert_allclose(ds_int.values, exp_int, rtol=1e-12, atol=1e-12)

    # Dask lazy execution (including split vertical chunks -> auto-rechunked lazily)
    pin_dask = pin_da.chunk({"lat": 2, "lon": 3, "half_level": 3})
    delph_dask = delph_da.chunk({"lat": 2, "lon": 3, "level": 2})
    rdelpf_dask = rdelpf_da.chunk({"lat": 2, "lon": 3, "half_level": 3})
    pcorr_dask = pcorr_da.chunk({"lat": 2, "lon": 3})

    lazy_der = verderfe(
        pin_dask,
        delph_dask,
        rdelpf_dask,
        prob["deta_ratio"],
        pcorr=pcorr_dask,
        budget=ResourceBudget(max_mem="16KiB"),
        policy=PlannerPolicy(slab_budget_fraction=0.5),
    )
    assert dask.is_dask_collection(lazy_der) and isinstance(lazy_der.data, da.Array)
    np.testing.assert_allclose(
        lazy_der.compute().values, prob["x_true"], rtol=1e-12, atol=1e-12
    )

    lazy_int = verints(delph_dask, pinte_full, vertical_dim="level")
    assert dask.is_dask_collection(lazy_int) and isinstance(lazy_int.data, da.Array)
    np.testing.assert_allclose(
        lazy_int.compute().values, exp_int, rtol=1e-12, atol=1e-12
    )

    # Shared 1D Dask delph/rdelpf + 0D Dask pcorr must stay lazy with zero nested .compute()
    from dask.callbacks import Callback

    delph_1d_vals = prob["delph"][0, 0]
    rdelpf_1d_vals = prob["rdelpf"][0, 0]
    mat_shared = _dense_p1_mass_matrix(
        prob["deta_ratio"], delph_1d_vals, rdelpf_1d_vals, pcorr=1.12
    )
    pin_shared_vals = np.empty_like(prob["pin"])
    for idx in np.ndindex(4, 6):
        pin_shared_vals[idx] = mat_shared @ prob["x_true"][idx]

    pin_shared_d = da.from_array(pin_shared_vals, chunks=(2, 3, 6))
    delph_shared_d = da.from_array(delph_1d_vals, chunks=(2,))
    rdelpf_shared_d = da.from_array(rdelpf_1d_vals, chunks=(3,))
    pcorr_0d_d = da.from_array(np.array(1.12, dtype=np.float64), chunks=())

    exec_starts: list[int] = []

    class _NoNestedCompute(Callback):
        def _start(self, dsk: Any) -> None:
            exec_starts.append(len(dsk))

    with _NoNestedCompute():
        lazy_shared = verderfe(
            pin_shared_d,
            delph_shared_d,
            rdelpf_shared_d,
            prob["deta_ratio"],
            pcorr=pcorr_0d_d,
        )
        assert len(exec_starts) == 0, (
            "verderfe eagerly computed Dask inputs while building graph"
        )
        assert dask.is_dask_collection(lazy_shared)
        res_shared = lazy_shared.compute()
        assert len(exec_starts) == 1, (
            "expected exactly 1 top-level Dask compute (no nested compute)"
        )
    np.testing.assert_allclose(res_shared, prob["x_true"], rtol=1e-12, atol=1e-12)


@pytest.mark.skipif(not _has_native_vfe(), reason="compiled VFE bindings required")
def test_vfe_error_handling() -> None:
    from fullpos.vertical import VfeConfig, verderfe, verints

    with pytest.raises(ValueError):
        verderfe(
            np.ones((2, 3)),
            np.ones((2, 2)),
            np.ones((2, 3)),
            np.array([1.0, 0.0]),
        )
    with pytest.raises(ValueError):
        verderfe(
            np.ones((2, 3)),
            np.ones((2, 4)),
            np.ones((2, 3)),
            np.array([1.0, 1.0]),
        )
    with pytest.raises(ValueError, match="1D"):
        verderfe(
            np.ones((2, 7)),
            np.ones((2, 6)),
            np.ones((2, 7)),
            np.ones((2, 3)),
        )
    with pytest.raises(ValueError):
        verints(np.ones((2, 3)), np.ones((2, 3)), config=VfeConfig(pinte_row=2))
    with pytest.raises(RuntimeError):
        verints(np.array([[1.0, np.nan, 2.0]]), np.ones((1, 3)))


@pytest.mark.skipif(not _has_native_vfe(), reason="compiled VFE bindings required")
def test_vfe_zero_columns_and_zero_length_chunks() -> None:
    dask = pytest.importorskip("dask")
    da = pytest.importorskip("dask.array")
    xr = pytest.importorskip("xarray")
    from fullpos.vertical import verderfe, verints

    rng = np.random.default_rng(7)
    nlev, nh = 5, 6
    deta_ratio = np.linspace(0.8, 1.3, nlev)
    delph_1d = np.linspace(100.0, 200.0, nlev)
    rdelpf_1d = 1.0 / np.linspace(100.0, 210.0, nh)
    pinte = rng.uniform(0.1, 1.0, size=(1, nh))

    for sp_shape in ((0,), (2, 0)):
        pin_empty = np.empty((*sp_shape, nh), dtype=np.float64)
        out_fe = verderfe(pin_empty, delph_1d, rdelpf_1d, deta_ratio, axis=-1)
        assert out_fe.shape == (*sp_shape, nh)
        assert out_fe.dtype == np.float64

        delph_nd = np.empty((*sp_shape, nlev), dtype=np.float64)
        rdelpf_nd = np.empty((*sp_shape, nh), dtype=np.float64)
        pcorr_nd = np.empty(sp_shape, dtype=np.float64)
        out_fe_nd = verderfe(
            pin_empty, delph_nd, rdelpf_nd, deta_ratio, pcorr=pcorr_nd, axis=-1
        )
        assert out_fe_nd.shape == (*sp_shape, nh)

        out_in = verints(pin_empty, pinte, axis=-1)
        assert out_in.shape == sp_shape
        assert out_in.dtype == np.float64

    pin_da_empty = xr.DataArray(
        np.empty((0, nh), dtype=np.float32),
        dims=("lat", "half_level"),
    )
    out_da_fe = verderfe(
        pin_da_empty,
        delph_1d.astype(np.float32),
        rdelpf_1d.astype(np.float32),
        deta_ratio,
    )
    assert out_da_fe.shape == (0, nh)
    assert out_da_fe.dtype == np.float32
    out_da_in = verints(pin_da_empty, pinte)
    assert out_da_in.shape == (0,)
    assert out_da_in.dtype == np.float32

    # Zero-length Dask chunk followed by non-empty Dask chunk
    pin_2 = rng.normal(size=(2, nh))
    delph_2 = np.broadcast_to(delph_1d, (2, nlev)).copy()
    rdelpf_2 = np.broadcast_to(rdelpf_1d, (2, nh)).copy()
    pcorr_2 = np.array([1.0, 0.75], dtype=np.float64)

    ref_fe = verderfe(pin_2, delph_2, rdelpf_2, deta_ratio, pcorr=pcorr_2, axis=-1)
    ref_in = verints(pin_2, pinte, axis=-1)

    pin_d = da.from_array(pin_2, chunks=((0, 2), (nh,)))
    delph_d = da.from_array(delph_2, chunks=((0, 2), (nlev,)))
    rdelpf_d = da.from_array(rdelpf_2, chunks=((0, 2), (nh,)))
    pcorr_d = da.from_array(pcorr_2, chunks=((0, 2),))

    lazy_fe = verderfe(pin_d, delph_d, rdelpf_d, deta_ratio, pcorr=pcorr_d, axis=-1)
    lazy_in = verints(pin_d, pinte, axis=-1)
    assert dask.is_dask_collection(lazy_fe)
    assert dask.is_dask_collection(lazy_in)
    np.testing.assert_allclose(lazy_fe.compute(), ref_fe, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(lazy_in.compute(), ref_in, rtol=1e-12, atol=1e-12)


@pytest.mark.skipif(not _has_native_vfe(), reason="compiled VFE bindings required")
def test_vfe_unknown_chunk_dask() -> None:
    dask = pytest.importorskip("dask")
    da = pytest.importorskip("dask.array")
    from fullpos.vertical import verderfe, verints

    rng = np.random.default_rng(11)
    nlev, nh = 5, 6
    deta_ratio = np.linspace(0.9, 1.2, nlev)
    delph_1d = np.linspace(90.0, 180.0, nlev)
    rdelpf_1d = 1.0 / np.linspace(80.0, 170.0, nh)
    pinte = rng.uniform(0.2, 0.9, size=(1, nh))

    pin_full = rng.normal(size=(4, nh))
    mask_np = np.array([True, False, True, True])
    mask_d = da.from_array(mask_np, chunks=4)

    pin_unknown = da.from_array(pin_full, chunks=(4, nh))[mask_d]
    assert np.isnan(pin_unknown.shape[0])

    ref_fe_shared = verderfe(
        pin_full[mask_np], delph_1d, rdelpf_1d, deta_ratio, pcorr=0.85, axis=-1
    )
    ref_in = verints(pin_full[mask_np], pinte, axis=-1)

    lazy_fe_shared = verderfe(
        pin_unknown, delph_1d, rdelpf_1d, deta_ratio, pcorr=0.85, axis=-1
    )
    lazy_in = verints(pin_unknown, pinte, axis=-1)
    assert dask.is_dask_collection(lazy_fe_shared)
    assert dask.is_dask_collection(lazy_in)
    np.testing.assert_allclose(
        lazy_fe_shared.compute(), ref_fe_shared, rtol=1e-12, atol=1e-12
    )
    np.testing.assert_allclose(lazy_in.compute(), ref_in, rtol=1e-12, atol=1e-12)

    # Also test N-D unknown-chunk aux fields + pcorr
    delph_full = np.broadcast_to(delph_1d, (4, nlev)).copy()
    rdelpf_full = np.broadcast_to(rdelpf_1d, (4, nh)).copy()
    pcorr_full = np.array([0.8, 0.9, 1.0, 0.7], dtype=np.float64)
    delph_unknown = da.from_array(delph_full, chunks=(4, nlev))[mask_d]
    rdelpf_unknown = da.from_array(rdelpf_full, chunks=(4, nh))[mask_d]
    pcorr_unknown = da.from_array(pcorr_full, chunks=4)[mask_d]

    ref_fe_nd = verderfe(
        pin_full[mask_np],
        delph_full[mask_np],
        rdelpf_full[mask_np],
        deta_ratio,
        pcorr=pcorr_full[mask_np],
        axis=-1,
    )
    lazy_fe_nd = verderfe(
        pin_unknown,
        delph_unknown,
        rdelpf_unknown,
        deta_ratio,
        pcorr=pcorr_unknown,
        axis=-1,
    )
    assert dask.is_dask_collection(lazy_fe_nd)
    np.testing.assert_allclose(lazy_fe_nd.compute(), ref_fe_nd, rtol=1e-12, atol=1e-12)

    # Unknown vertical dimension size must raise ValueError cleanly
    with pytest.raises(ValueError, match="known vertical dimension size"):
        verints(pin_unknown, pinte, axis=0)
    with pytest.raises(ValueError, match="known vertical dimension size"):
        verderfe(pin_unknown, delph_1d, rdelpf_1d, deta_ratio, axis=0)


@pytest.mark.skipif(not _has_native_vfe(), reason="compiled VFE bindings required")
def test_vfe_pcorr_bool_and_dim_validation() -> None:
    xr = pytest.importorskip("xarray")
    from fullpos.vertical import verderfe

    nlev, nh = 4, 5
    pin = xr.DataArray(
        np.ones((2, 3, nh), dtype=np.float64),
        dims=("x", "y", "half_level"),
    )
    delph_1d = np.ones((nlev,), dtype=np.float64)
    rdelpf_1d = np.ones((nh,), dtype=np.float64)
    deta = np.ones((nlev,), dtype=np.float64)

    for bad_pcorr in (
        True,
        np.bool_(False),
        np.array(True),
        np.ones((2, 3), dtype=bool),
        xr.DataArray(np.ones((2, 3), dtype=bool), dims=("x", "y")),
    ):
        with pytest.raises(TypeError, match="bool"):
            verderfe(pin, delph_1d, rdelpf_1d, deta, pcorr=bad_pcorr)

    bad_pcorr_dims = xr.DataArray(np.ones((2, 3), dtype=np.float64), dims=("a", "b"))
    with pytest.raises(ValueError, match="dims"):
        verderfe(pin, delph_1d, rdelpf_1d, deta, pcorr=bad_pcorr_dims)

    bad_delph_nd = xr.DataArray(
        np.ones((2, 3, nlev), dtype=np.float64), dims=("a", "b", "full_level")
    )
    with pytest.raises(ValueError, match="dims"):
        verderfe(pin, bad_delph_nd, rdelpf_1d, deta)

    bad_rdelpf_nd = xr.DataArray(
        np.ones((2, 3, nh), dtype=np.float64), dims=("x", "z", "half_level")
    )
    with pytest.raises(ValueError, match="dims"):
        verderfe(pin, delph_1d, bad_rdelpf_nd, deta)

    # 1D DataArray whose dim collides with a spatial dim name of matching length
    pin_collide = xr.DataArray(
        np.ones((nlev, nh), dtype=np.float64), dims=("x", "half_level")
    )
    delph_collide = xr.DataArray(np.ones((nlev,), dtype=np.float64), dims=("x",))
    with pytest.raises(ValueError, match="collides with spatial dims"):
        verderfe(pin_collide, delph_collide, rdelpf_1d, deta)
