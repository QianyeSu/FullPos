"""Tests for ``fullpos.physics`` subgrid orographic (SSO) and spectral non-orographic GWD."""

from __future__ import annotations

import pathlib
import pickle
import subprocess
import sys
from typing import Any

import numpy as np
import pytest
import xarray as xr

import fullpos
import fullpos._physics.gravity_wave as gwd_mod
import fullpos.physics as fp_physics
import fullpos.xarray_accessor as xa
from fullpos._resource_budget import resource_budget
from fullpos._xarray_compat import is_dask_array, is_dask_xarray

sys.dont_write_bytecode = True

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent

GWD_PUBLIC_EXPORTS: tuple[str, ...] = (
    "SPECTRAL_BINS_OPERATIONAL",
    "SPECTRAL_BINS_SIMPLIFIED",
    "GravityWaveConfig",
    "GravityWaveConstants",
    "GwdLevels",
    "compute_gwd_levels_from_pressure",
    "diagnose_spectral_gwd",
    "diagnose_spectral_gwd_simplified",
    "diagnose_sso_drag",
    "diagnose_sso_profile",
    "diagnose_sso_setup",
)


def _has_gwd_native() -> bool:
    try:
        import fullpos._fullpos_rs as rs
    except ImportError:
        return False
    return (
        hasattr(rs, "GravityWaveConstants")
        and hasattr(rs, "GravityWaveConfig")
        and hasattr(rs, "GwdLevels")
        and hasattr(rs, "physics_compute_gwd_levels_from_pressure")
        and hasattr(rs, "physics_diagnose_sso_setup")
        and hasattr(rs, "physics_diagnose_sso_profile")
        and hasattr(rs, "physics_diagnose_sso_drag")
        and hasattr(rs, "physics_diagnose_spectral_gwd")
        and hasattr(rs, "physics_diagnose_spectral_gwd_simplified")
    )


def test_gwd_lazy_import_and_exports() -> None:
    repo_src = REPO_ROOT / "src"
    code = f"""
import sys
sys.path.insert(0, {str(repo_src)!r})

import fullpos
assert "fullpos.physics" not in sys.modules
assert "fullpos._physics" not in sys.modules

import fullpos.physics as phys
blocked = sorted(
    {{
        "numpy",
        "xarray",
        "pandas",
        "dask",
        "scipy",
        "fullpos._fullpos_rs",
        "fullpos.xarray_accessor",
        "fullpos._physics.gravity_wave",
    }}
    & set(sys.modules)
)
assert not blocked, f"Unexpected eager imports on import fullpos.physics: {{blocked}}"

expected = {GWD_PUBLIC_EXPORTS!r}
for sym in expected:
    assert sym in phys.__all__, f"Missing export {{sym}}"
    assert sym in dir(phys), f"Missing dir entry {{sym}}"

assert phys.SPECTRAL_BINS_OPERATIONAL == 32
assert phys.SPECTRAL_BINS_SIMPLIFIED == 20

for fn_name in (
    "compute_gwd_levels_from_pressure",
    "diagnose_sso_setup",
    "diagnose_sso_profile",
    "diagnose_sso_drag",
    "diagnose_spectral_gwd",
    "diagnose_spectral_gwd_simplified",
):
    assert callable(getattr(phys, fn_name))

blocked_after = sorted({{"xarray", "pandas", "dask", "fullpos._fullpos_rs"}} & set(sys.modules))
assert not blocked_after, f"Unexpected heavy imports after resolving functions: {{blocked_after}}"
"""
    proc = subprocess.run(
        [sys.executable, "-B", "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout


def test_gwd_validation_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(gwd_mod, "load_native_fn", lambda name: lambda *a, **kw: None)

    arr2 = np.ones((2, 2))
    arr2_h = np.ones((3, 2))
    arr1 = np.ones((1, 2))
    arr1_h = np.ones((2, 2))
    sfc = np.ones(2)
    u32 = np.zeros(2, dtype=np.uint32)

    with pytest.raises(ValueError, match="p_ref must be 1D"):
        gwd_mod.compute_gwd_levels_from_pressure(np.ones((2, 2)))
    with pytest.raises(ValueError, match="at least 1 level"):
        gwd_mod.compute_gwd_levels_from_pressure(np.array([], dtype=np.float64))
    with pytest.raises(ValueError, match="pvah and pvbh must both"):
        gwd_mod.compute_gwd_levels_from_pressure(np.array([500.0, 1000.0]), pvah=np.zeros(3))

    with pytest.raises(ValueError, match="nlev >= 3"):
        gwd_mod.diagnose_sso_setup(arr2, arr2, arr2, arr2, arr2_h, arr2, sfc, sfc, sfc, axis=0)
    with pytest.raises(ValueError, match="nlev >= 3"):
        gwd_mod.diagnose_sso_profile(
            arr2_h, arr2_h, arr2_h, arr2_h, arr2_h, arr2_h,
            sfc, sfc, sfc, u32, u32, u32, u32, u32, axis=0,
        )
    with pytest.raises(ValueError, match="nlev >= 3"):
        gwd_mod.diagnose_sso_drag(arr2_h, arr2, arr2, arr2, arr2, arr2, sfc, sfc, sfc, sfc, axis=0)

    with pytest.raises(ValueError, match="nlev >= 2"):
        gwd_mod.diagnose_spectral_gwd(arr1, arr1, arr1, arr1, arr1_h, arr1, sfc, sfc, axis=0)
    with pytest.raises(ValueError, match="klaunch must be in 0..3"):
        gwd_mod.diagnose_spectral_gwd(
            arr2, arr2, arr2, arr2, arr2_h, arr2, sfc, sfc, klaunch=3, axis=0
        )
    with pytest.raises(ValueError, match="ptstep must be finite and positive"):
        gwd_mod.diagnose_spectral_gwd(
            arr2, arr2, arr2, arr2, arr2_h, arr2, sfc, sfc, ptstep=0.0, axis=0
        )
    with pytest.raises(ValueError, match="stpreh, stphi, and sttem"):
        gwd_mod.diagnose_spectral_gwd(
            arr2, arr2, arr2, arr2, arr2_h, arr2, sfc, sfc, stpreh=np.ones(3), axis=0
        )
    with pytest.raises(ValueError, match="stpreh must be 1D with length 3"):
        gwd_mod.diagnose_spectral_gwd(
            arr2, arr2, arr2, arr2, arr2_h, arr2, sfc, sfc,
            stpreh=np.ones(2), stphi=np.ones(2), sttem=np.ones(2), axis=0,
        )
    with pytest.raises(ValueError, match="ptstep must be finite and positive"):
        gwd_mod.diagnose_spectral_gwd_simplified(
            arr2, arr2, arr2, arr2, arr2_h, arr2, sfc, sfc, ptstep=-5.0, axis=0
        )

    ds = xr.Dataset({"t": (("level", "x"), arr2)})
    with pytest.raises(TypeError, match="not Dataset"):
        gwd_mod.diagnose_sso_setup(ds, arr2, arr2, arr2, arr2_h, arr2, sfc, sfc, sfc)
    with pytest.raises(TypeError, match="not Dataset"):
        gwd_mod.diagnose_sso_drag(ds, arr2, arr2, arr2, arr2, arr2, sfc, sfc, sfc, sfc)


def _make_mock_gwd_registry(calls: list[tuple[str, dict[str, Any]]]) -> dict[str, Any]:
    class _FakeConsts:
        def __init__(self, **kwargs: Any) -> None:
            self.kwargs = kwargs
            self.is_default = not bool(kwargs)

        @classmethod
        def from_mapping(cls, mapping: Any) -> _FakeConsts:
            return cls(**dict(mapping))

        def overrides(self) -> dict[str, Any]:
            return dict(self.kwargs)

    class _FakeCfg:
        def to_gwd_constants(self) -> _FakeConsts:
            return _FakeConsts()

    class _FakeLevels:
        @classmethod
        def from_mapping(cls, mapping: Any) -> _FakeLevels:
            return cls()

    def _mock_setup(
        t: Any, u: Any, v: Any, p: Any, p_h: Any, geom: Any,
        phstd: Any, pgamma: Any, ptheta: Any, psig: Any = None, **kw: Any,
    ) -> dict[str, Any]:
        calls.append(("setup", {"dtype": np.asarray(t).dtype.name, "has_psig": psig is not None, **kw}))
        nlev, ncol = t.shape
        dt = np.asarray(t).dtype
        return {
            "kkcrith": np.full(ncol, 1, dtype=np.uint32),
            "kcrit": np.zeros(ncol, dtype=np.uint32),
            "kkenvh": np.full(ncol, nlev - 1, dtype=np.uint32),
            "kknu": np.full(ncol, nlev - 1, dtype=np.uint32),
            "kknu2": np.full(ncol, nlev - 1, dtype=np.uint32),
            "rho": np.full((nlev + 1, ncol), 1.1, dtype=dt),
            "ri": np.full((nlev + 1, ncol), 2.5, dtype=dt),
            "stab": np.full((nlev + 1, ncol), 1e-4, dtype=dt),
            "tau": np.zeros((nlev + 1, ncol), dtype=dt),
            "vph": np.full((nlev + 1, ncol), 10.0, dtype=dt),
            "psi": np.zeros((nlev + 1, ncol), dtype=dt),
            "zdep": np.full((nlev, ncol), 0.5, dtype=dt),
            "ulow": (phstd * 0.01).astype(dt),
            "vlow": (pgamma * 2.0).astype(dt),
            "nu": (ptheta + 0.8).astype(dt),
            "d1": np.ones(ncol, dtype=dt),
            "d2": np.zeros(ncol, dtype=dt),
            "dmod": np.full(ncol, 0.9, dtype=dt),
            "gamma_eff": pgamma.astype(dt),
        }

    def _mock_profile(
        p_h: Any, rho: Any, stab: Any, vph: Any, ri: Any, tau_init: Any,
        dmod: Any, psig: Any, phstd: Any,
        kkcrith: Any, kcrit: Any, kkenvh: Any, kknu: Any, kknu2: Any, **kw: Any,
    ) -> dict[str, Any]:
        calls.append(("profile", {"dtype": np.asarray(p_h).dtype.name, "kk_dtype": kkcrith.dtype.name, **kw}))
        dt = np.asarray(p_h).dtype
        return {"tau": (tau_init * 0.5 + dmod[None, :] * 0.1).astype(dt)}

    def _mock_drag(
        p_h: Any, p: Any, geom: Any, t: Any, u: Any, v: Any,
        phstd: Any, pgamma: Any, ptheta: Any, psig: Any, **kw: Any,
    ) -> dict[str, Any]:
        calls.append(("drag", {"dtype": np.asarray(p).dtype.name, **kw}))
        nlev, ncol = p.shape
        dt = np.asarray(p).dtype
        return {
            "soteu": (-0.001 * u).astype(dt),
            "sotev": (-0.001 * v).astype(dt),
            "sobeta": np.full((nlev, ncol), 0.002, dtype=dt),
            "tau": np.full((nlev + 1, ncol), 0.4, dtype=dt),
            "kkenvh": np.full(ncol, nlev - 1, dtype=np.uint32),
            "kkcrith": np.full(ncol, 1, dtype=np.uint32),
            "kcrit": np.zeros(ncol, dtype=np.uint32),
            "ldgwd": phstd > 50.0,
        }

    def _mock_spectral(
        t: Any, u: Any, v: Any, p: Any, p_h: Any, geom: Any, lat: Any, gaw: Any, **kw: Any,
    ) -> dict[str, Any]:
        calls.append(("spectral", {"dtype": np.asarray(t).dtype.name, **kw}))
        nlev, ncol = t.shape
        dt = np.asarray(t).dtype
        return {
            "tenu": (-0.0005 * u).astype(dt),
            "tenv": (-0.0005 * v).astype(dt),
            "flux_u": np.full((nlev + 1, ncol), 1e-3, dtype=dt),
            "flux_v": np.full((nlev + 1, ncol), -5e-4, dtype=dt),
        }

    def _mock_spectral_simp(
        t: Any, u: Any, v: Any, p: Any, p_h: Any, geom: Any, lat: Any, gaw: Any, **kw: Any,
    ) -> dict[str, Any]:
        calls.append(("spectral_simp", {"dtype": np.asarray(t).dtype.name, **kw}))
        nlev, ncol = t.shape
        dt = np.asarray(t).dtype
        return {
            "tenu": (-0.0003 * u).astype(dt),
            "tenv": (-0.0003 * v).astype(dt),
            "flux_u": np.full((nlev + 1, ncol), 8e-4, dtype=dt),
            "flux_v": np.full((nlev + 1, ncol), -4e-4, dtype=dt),
        }

    return {
        "GravityWaveConstants": _FakeConsts,
        "GravityWaveConfig": _FakeCfg,
        "GwdLevels": _FakeLevels,
        "physics_compute_gwd_levels_from_pressure": lambda *a, **kw: _FakeLevels(),
        "physics_diagnose_sso_setup": _mock_setup,
        "physics_diagnose_sso_profile": _mock_profile,
        "physics_diagnose_sso_drag": _mock_drag,
        "physics_diagnose_spectral_gwd": _mock_spectral,
        "physics_diagnose_spectral_gwd_simplified": _mock_spectral_simp,
    }


def test_gwd_dask_slabbing_cf_attrs_and_accessor_parity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("dask")
    import dask.array as da

    calls: list[tuple[str, dict[str, Any]]] = []
    registry = _make_mock_gwd_registry(calls)
    monkeypatch.setattr(gwd_mod, "load_native_fn", lambda name: registry[name])
    fullpos.register_xarray_accessor()

    nlev, ny, nx = 4, 2, 3
    p_vals = np.broadcast_to(
        np.linspace(10_000.0, 95_000.0, nlev, dtype=np.float32)[:, None, None], (nlev, ny, nx)
    ).copy()
    ph_vals = np.broadcast_to(
        np.linspace(5_000.0, 101_325.0, nlev + 1, dtype=np.float32)[:, None, None],
        (nlev + 1, ny, nx),
    ).copy()

    p = xr.DataArray(p_vals, dims=("level", "y", "x"), name="p")
    p_h = xr.DataArray(ph_vals, dims=("half_level", "y", "x"), name="p_h")
    t = xr.DataArray(np.full((nlev, ny, nx), 260.0, dtype=np.float32), dims=("level", "y", "x"))
    u = xr.DataArray(np.full((nlev, ny, nx), 12.0, dtype=np.float32), dims=("level", "y", "x"))
    v = xr.DataArray(np.full((nlev, ny, nx), -4.0, dtype=np.float32), dims=("level", "y", "x"))
    geom = xr.DataArray(np.full((nlev, ny, nx), 12_000.0, dtype=np.float32), dims=("level", "y", "x"))
    phstd = xr.DataArray(np.full((ny, nx), 250.0, dtype=np.float32), dims=("y", "x"))
    pgamma = xr.DataArray(np.full((ny, nx), 0.5, dtype=np.float32), dims=("y", "x"))
    ptheta = xr.DataArray(np.full((ny, nx), 0.2, dtype=np.float32), dims=("y", "x"))
    psig = xr.DataArray(np.full((ny, nx), 0.04, dtype=np.float32), dims=("y", "x"))
    lat = xr.DataArray(np.full((ny, nx), 0.4, dtype=np.float32), dims=("y", "x"))
    gaw = xr.DataArray(np.full((ny, nx), 1e-4, dtype=np.float32), dims=("y", "x"))

    # 1) Eager + Lazy Dask across SSO setup, profile, drag, and spectral
    eager_setup = gwd_mod.diagnose_sso_setup(t, u, v, p, p_h, geom, phstd, pgamma, ptheta, psig)
    assert eager_setup["rho"].dims == ("half_level", "y", "x")
    assert eager_setup["zdep"].dims == ("level", "y", "x")
    assert eager_setup["ulow"].dtype == np.float32
    assert eager_setup["kcrit"].dtype == np.uint32
    assert eager_setup["rho"].attrs["units"] == "kg m-3"
    assert eager_setup["tau"].attrs["units"] == "Pa"

    lazy_setup = gwd_mod.diagnose_sso_setup(
        t.chunk({"y": 1}), u, v, p, p_h.chunk({"y": 1}), geom, phstd, pgamma, ptheta, psig
    )
    for k in ("kkcrith", "rho", "zdep", "ulow"):
        assert is_dask_xarray(lazy_setup[k])
        xr.testing.assert_allclose(lazy_setup[k].compute(), eager_setup[k])

    # 2) Half-level primary in diagnose_sso_profile (eager + Dask + multi-slab NumPy)
    eager_prof = gwd_mod.diagnose_sso_profile(
        p_h, eager_setup["rho"], eager_setup["stab"], eager_setup["vph"], eager_setup["ri"],
        eager_setup["rho"], eager_setup["dmod"], psig, phstd,
        eager_setup["kkcrith"], eager_setup["kcrit"], eager_setup["kkenvh"],
        eager_setup["kknu"], eager_setup["kknu2"],
    )
    assert eager_prof["tau"].dims == ("half_level", "y", "x")
    assert eager_prof["tau"].attrs["units"] == "Pa"

    lazy_prof = gwd_mod.diagnose_sso_profile(
        p_h.chunk({"y": 1}), eager_setup["rho"], eager_setup["stab"], eager_setup["vph"],
        eager_setup["ri"], eager_setup["rho"], eager_setup["dmod"], psig, phstd,
        eager_setup["kkcrith"], eager_setup["kcrit"], eager_setup["kkenvh"],
        eager_setup["kknu"], eager_setup["kknu2"],
    )
    assert is_dask_xarray(lazy_prof["tau"])
    xr.testing.assert_allclose(lazy_prof["tau"].compute(), eager_prof["tau"])

    # 3) SSO drag + mixed DataArray/ndarray multi-slabbing (1x peak RAM path)
    eager_drag = gwd_mod.diagnose_sso_drag(p_h, p, geom, t, u, v, phstd, pgamma, ptheta, psig)
    assert eager_drag["soteu"].attrs["units"] == "m s-2"
    assert eager_drag["sobeta"].attrs["units"] == "s-1"
    assert eager_drag["ldgwd"].dtype == np.bool_

    with resource_budget("64B"):
        slab_drag = gwd_mod.diagnose_sso_drag(
            p_h.values, p, geom.values, t, u, v, phstd.values, pgamma, ptheta, psig,
            chunks={"y": 1},
        )
    xr.testing.assert_allclose(slab_drag["soteu"], eager_drag["soteu"])
    assert slab_drag["tau"].dims == ("level_half", "y", "x")
    np.testing.assert_allclose(slab_drag["tau"].values, eager_drag["tau"].values)

    # 4) Plain dask.array.Array, mixed DataArray+dask.array.Array, and NaN chunks
    p_plain = da.from_array(p.values, chunks=(nlev, 1, nx))
    ph_plain = da.from_array(p_h.values, chunks=(nlev + 1, 1, nx))
    t_plain = da.from_array(t.values, chunks=(nlev, 1, nx))
    u_plain = da.from_array(u.values, chunks=(nlev, 1, nx))
    v_plain = da.from_array(v.values, chunks=(nlev, 1, nx))
    g_plain = da.from_array(geom.values, chunks=(nlev, 1, nx))
    lat_plain = da.from_array(lat.values, chunks=(1, nx))
    gaw_plain = da.from_array(gaw.values, chunks=(1, nx))

    eager_spec = gwd_mod.diagnose_spectral_gwd(t, u, v, p, p_h, geom, lat, gaw)
    assert eager_spec["tenu"].attrs["units"] == "m s-2"
    assert eager_spec["flux_u"].attrs["units"] == "Pa"

    calls_before = len(calls)

    plain_spec = gwd_mod.diagnose_spectral_gwd(
        t_plain, u_plain, v_plain, p_plain, ph_plain, g_plain, lat_plain, gaw_plain, axis=0
    )
    mixed_spec = gwd_mod.diagnose_spectral_gwd(
        t, u, v, p, ph_plain, geom, lat_plain, gaw
    )
    assert is_dask_array(plain_spec["tenu"]) and is_dask_array(plain_spec["flux_u"])
    assert is_dask_xarray(mixed_spec["tenu"]) and is_dask_xarray(mixed_spec["flux_u"])

    mask_y = da.from_array(np.ones(ny, dtype=bool), chunks=1)
    nan_spec = gwd_mod.diagnose_spectral_gwd_simplified(
        t_plain[:, mask_y, :], u_plain[:, mask_y, :], v_plain[:, mask_y, :],
        p_plain[:, mask_y, :], ph_plain[:, mask_y, :], g_plain[:, mask_y, :],
        lat_plain[mask_y, :], gaw_plain[mask_y, :], axis=0,
    )
    assert is_dask_array(nan_spec["tenu"]) and any(np.isnan(c) for c in nan_spec["tenu"].chunks[1])
    assert len(calls) == calls_before, "Lazy Dask graphs must not execute before .compute()"

    np.testing.assert_allclose(plain_spec["tenu"].compute(), eager_spec["tenu"].values)
    assert mixed_spec["flux_u"].dims == ("level_half", "y", "x")
    np.testing.assert_allclose(mixed_spec["flux_u"].compute().values, eager_spec["flux_u"].values)
    eager_simp = gwd_mod.diagnose_spectral_gwd_simplified(t, u, v, p, p_h, geom, lat, gaw)
    np.testing.assert_allclose(nan_spec["tenu"].compute(), eager_simp["tenu"].values)

    # 5) DataArray & Dataset .fp accessor parity + __slots__ invariant
    assert xa.FullposDataArrayAccessor.__slots__ == ("_obj",)
    assert xa.FullposDatasetAccessor.__slots__ == ("_obj",)
    assert not hasattr(t.fp, "__dict__")
    xr.testing.assert_allclose(
        t.fp.diagnose_sso_setup(u, v, p, p_h, geom, phstd, pgamma, ptheta, psig)["ulow"],
        eager_setup["ulow"],
    )
    xr.testing.assert_allclose(
        p_h.fp.diagnose_sso_drag(p, geom, t, u, v, phstd, pgamma, ptheta, psig)["soteu"],
        eager_drag["soteu"],
    )
    xr.testing.assert_allclose(
        t.fp.diagnose_spectral_gwd(u, v, p, p_h, geom, lat, gaw)["tenu"],
        eager_spec["tenu"],
    )
    xr.testing.assert_allclose(
        t.fp.diagnose_spectral_gwd_simplified(u, v, p, p_h, geom, lat, gaw)["tenu"],
        eager_simp["tenu"],
    )

    ds = xr.Dataset({
        "t": t, "u": u, "v": v, "p": p, "p_h": p_h, "geom": geom,
        "phstd": phstd, "pgamma": pgamma, "ptheta": ptheta, "psig": psig,
        "lat": lat, "gaw": gaw,
        "rho": eager_setup["rho"], "stab": eager_setup["stab"], "vph": eager_setup["vph"],
        "ri": eager_setup["ri"], "tau_init": eager_setup["rho"], "dmod": eager_setup["dmod"],
        "kkcrith": eager_setup["kkcrith"], "kcrit": eager_setup["kcrit"],
        "kkenvh": eager_setup["kkenvh"], "kknu": eager_setup["kknu"], "kknu2": eager_setup["kknu2"],
    })
    assert not hasattr(ds.fp, "__dict__")
    xr.testing.assert_allclose(ds.fp.diagnose_sso_setup()["ulow"], eager_setup["ulow"])
    xr.testing.assert_allclose(ds.fp.diagnose_sso_profile()["tau"], eager_prof["tau"])
    xr.testing.assert_allclose(ds.fp.diagnose_sso_drag()["soteu"], eager_drag["soteu"])
    xr.testing.assert_allclose(ds.fp.diagnose_spectral_gwd()["tenu"], eager_spec["tenu"])
    xr.testing.assert_allclose(
        ds.fp.diagnose_spectral_gwd_simplified()["tenu"], eager_simp["tenu"]
    )


def test_gwd_unknown_chunk_single_exec_and_mixed_eager_inputs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("dask")
    import dask
    import dask.array as da

    calls: list[tuple[str, dict[str, Any]]] = []
    registry = _make_mock_gwd_registry(calls)
    monkeypatch.setattr(gwd_mod, "load_native_fn", lambda name: registry[name])

    nlev, ny, nx = 4, 2, 3
    rng = np.random.default_rng(7)
    t_np = (255.0 + rng.normal(0.0, 2.0, size=(nlev, ny, nx))).astype(np.float32)
    u_np = (10.0 + rng.normal(0.0, 1.5, size=(nlev, ny, nx))).astype(np.float32)
    v_np = (-3.0 + rng.normal(0.0, 1.0, size=(nlev, ny, nx))).astype(np.float32)
    p_np = np.broadcast_to(
        np.linspace(10_000.0, 95_000.0, nlev, dtype=np.float32)[:, None, None], (nlev, ny, nx)
    ).copy()
    ph_np = np.broadcast_to(
        np.linspace(5_000.0, 101_325.0, nlev + 1, dtype=np.float32)[:, None, None],
        (nlev + 1, ny, nx),
    ).copy()
    geom_np = np.broadcast_to(
        np.linspace(20_000.0, 500.0, nlev, dtype=np.float32)[:, None, None], (nlev, ny, nx)
    ).copy()
    phstd_np = np.array([[200.0, 300.0, 400.0], [150.0, 250.0, 350.0]], dtype=np.float32)
    pgamma_np = np.full((ny, nx), 0.4, dtype=np.float32)
    ptheta_np = np.full((ny, nx), 0.2, dtype=np.float32)
    psig_np = np.full((ny, nx), 0.03, dtype=np.float32)
    lat_np = np.array([[0.2, 0.3, 0.4], [-0.2, -0.3, -0.4]], dtype=np.float32)
    gaw_np = np.full((ny, nx), 1e-4, dtype=np.float32)

    eager_setup = gwd_mod.diagnose_sso_setup(
        t_np, u_np, v_np, p_np, ph_np, geom_np, phstd_np, pgamma_np, ptheta_np, psig_np, axis=0
    )
    eager_drag = gwd_mod.diagnose_sso_drag(
        ph_np, p_np, geom_np, t_np, u_np, v_np, phstd_np, pgamma_np, ptheta_np, psig_np, axis=0
    )
    eager_spec = gwd_mod.diagnose_spectral_gwd(
        t_np, u_np, v_np, p_np, ph_np, geom_np, lat_np, gaw_np, axis=0
    )

    n_blocks = 2
    mask_y = da.from_array(np.ones(ny, dtype=bool), chunks=1)
    t_nan = da.from_array(t_np, chunks=(nlev, 1, nx))[:, mask_y, :]
    u_nan = da.from_array(u_np, chunks=(nlev, 1, nx))[:, mask_y, :]
    v_nan = da.from_array(v_np, chunks=(nlev, 1, nx))[:, mask_y, :]
    p_nan = da.from_array(p_np, chunks=(nlev, 1, nx))[:, mask_y, :]
    ph_nan = da.from_array(ph_np, chunks=(nlev + 1, 1, nx))[:, mask_y, :]
    g_nan = da.from_array(geom_np, chunks=(nlev, 1, nx))[:, mask_y, :]
    phstd_nan = da.from_array(phstd_np, chunks=(1, nx))[mask_y, :]
    pgamma_nan = da.from_array(pgamma_np, chunks=(1, nx))[mask_y, :]
    ptheta_nan = da.from_array(ptheta_np, chunks=(1, nx))[mask_y, :]
    psig_nan = da.from_array(psig_np, chunks=(1, nx))[mask_y, :]
    lat_nan = da.from_array(lat_np, chunks=(1, nx))[mask_y, :]
    gaw_nan = da.from_array(gaw_np, chunks=(1, nx))[mask_y, :]

    # 1) All-NaN-chunk Dask: computing ALL outputs invokes each kernel 1x per block (not 19x/8x/4x)
    calls.clear()
    nan_setup = gwd_mod.diagnose_sso_setup(
        t_nan, u_nan, v_nan, p_nan, ph_nan, g_nan, phstd_nan, pgamma_nan, ptheta_nan, psig_nan,
        axis=0,
    )
    assert len(calls) == 0
    computed_setup = dask.compute(*nan_setup.values())
    assert len(calls) == n_blocks, f"expected {n_blocks} calls for setup, got {len(calls)}"
    for key, val in zip(nan_setup, computed_setup):
        np.testing.assert_allclose(val, eager_setup[key])

    calls.clear()
    nan_drag = gwd_mod.diagnose_sso_drag(
        ph_nan, p_nan, g_nan, t_nan, u_nan, v_nan, phstd_nan, pgamma_nan, ptheta_nan, psig_nan,
        axis=0,
    )
    assert len(calls) == 0
    computed_drag = dask.compute(*nan_drag.values())
    assert len(calls) == n_blocks, f"expected {n_blocks} calls for drag, got {len(calls)}"
    for key, val in zip(nan_drag, computed_drag):
        np.testing.assert_allclose(val, eager_drag[key])

    calls.clear()
    nan_spec = gwd_mod.diagnose_spectral_gwd(
        t_nan, u_nan, v_nan, p_nan, ph_nan, g_nan, lat_nan, gaw_nan, axis=0
    )
    assert len(calls) == 0
    computed_spec = dask.compute(*nan_spec.values())
    assert len(calls) == n_blocks, f"expected {n_blocks} calls for spectral, got {len(calls)}"
    for key, val in zip(nan_spec, computed_spec):
        np.testing.assert_allclose(val, eager_spec[key])

    # 2) Eager np.ndarray primary + multi-chunk NaN-chunk Dask + eager extra np.ndarray inputs
    calls.clear()
    mixed_prim_eager_spec = gwd_mod.diagnose_spectral_gwd(
        t_np, u_nan, v_np, p_nan, ph_np, g_nan, lat_np, gaw_nan, axis=0
    )
    assert len(calls) == 0
    res_prim_eager = dask.compute(*mixed_prim_eager_spec.values())
    assert len(calls) == n_blocks
    for key, val in zip(mixed_prim_eager_spec, res_prim_eager):
        np.testing.assert_allclose(val, eager_spec[key])

    calls.clear()
    mixed_prim_eager_drag = gwd_mod.diagnose_sso_drag(
        ph_np, p_nan, geom_np, t_nan, u_np, v_np, phstd_np, pgamma_nan, ptheta_np, psig_np, axis=0
    )
    assert len(calls) == 0
    res_drag_eager = dask.compute(*mixed_prim_eager_drag.values())
    assert len(calls) == n_blocks
    for key, val in zip(mixed_prim_eager_drag, res_drag_eager):
        np.testing.assert_allclose(val, eager_drag[key])

    # 3) NaN-chunk Dask primary + mixed known-chunk Dask + eager np.ndarray extra inputs
    p_known = da.from_array(p_np, chunks=(nlev, 1, nx))
    calls.clear()
    mixed_nan_prim_setup = gwd_mod.diagnose_sso_setup(
        t_nan, u_np, v_np, p_known, ph_np, g_nan, phstd_np, pgamma_np, ptheta_nan, psig_np, axis=0
    )
    assert len(calls) == 0
    res_nan_prim = dask.compute(*mixed_nan_prim_setup.values())
    assert len(calls) == n_blocks
    for key, val in zip(mixed_nan_prim_setup, res_nan_prim):
        np.testing.assert_allclose(val, eager_setup[key])


def _synthetic_gwd_column(dtype: Any, nlev: int = 36, ncol: int = 3) -> dict[str, Any]:
    p_sfc = 101_325.0
    eta = np.arange(1, nlev + 1, dtype=np.float64) / float(nlev)
    p_h_1d = np.zeros(nlev + 1, dtype=np.float64)
    p_h_1d[1:] = p_sfc * (1e-5 * eta + 0.05 * eta**2 + 0.94999 * eta**4)
    p_1d = 0.5 * (p_h_1d[:-1] + p_h_1d[1:])
    pvah = np.zeros(nlev + 1, dtype=np.float64)
    pvbh = p_h_1d / p_sfc

    sigma = p_1d / p_sfc
    alt_frac = 1.0 - sigma
    t_1d = 216.65 + 71.5 * sigma**0.35
    rd = 287.0596736665907
    geom_1d = np.zeros(nlev, dtype=np.float64)
    phi_bot = 0.0
    for k in range(nlev - 1, -1, -1):
        p_up = max(p_h_1d[k], 0.5 * p_1d[0])
        geom_1d[k] = phi_bot + rd * t_1d[k] * np.log(p_h_1d[k + 1] / p_1d[k])
        phi_bot += rd * t_1d[k] * np.log(p_h_1d[k + 1] / p_up)

    u_cols = np.column_stack([
        5.0 + 22.0 * alt_frac,
        np.where(np.arange(nlev) < nlev // 2, -12.0, 6.0 + 18.0 * alt_frac),
        10.0 + 5.0 * alt_frac,
    ])[:, :ncol]
    v_cols = np.column_stack([
        2.0 + 2.0 * alt_frac,
        1.5 + 2.0 * alt_frac,
        0.0 + 2.0 * alt_frac,
    ])[:, :ncol]

    def _rep_full(arr: np.ndarray) -> np.ndarray:
        return np.broadcast_to(arr[:, None], (nlev, ncol)).astype(dtype).copy()

    def _rep_half(arr: np.ndarray) -> np.ndarray:
        return np.broadcast_to(arr[:, None], (nlev + 1, ncol)).astype(dtype).copy()

    return {
        "nlev": nlev,
        "ncol": ncol,
        "p_ref": p_1d,
        "pvah": pvah,
        "pvbh": pvbh,
        "p_h": _rep_half(p_h_1d),
        "p": _rep_full(p_1d),
        "t": _rep_full(t_1d),
        "geom": _rep_full(geom_1d),
        "u": u_cols.astype(dtype),
        "v": v_cols.astype(dtype),
        "phstd": np.array([550.0, 220.0, 15.0][:ncol], dtype=dtype),
        "pgamma": np.array([0.4, 0.2, 0.5][:ncol], dtype=dtype),
        "ptheta": np.array([0.25, -0.25, 0.0][:ncol], dtype=dtype),
        "psig": np.array([0.035, 0.03, 0.002][:ncol], dtype=dtype),
        "lat": np.deg2rad(np.array([5.0, 45.0, -60.0][:ncol], dtype=dtype)),
        "gaw": np.array([1.0e-4, 5.0e-5, 2.0e-5][:ncol], dtype=dtype),
        "precip": np.array([3.0e-4, 1.0e-4, 2.0e-5][:ncol], dtype=dtype),
        "stpreh": p_h_1d.astype(dtype),
        "stphi": geom_1d.astype(dtype),
        "sttem": t_1d.astype(dtype),
    }


@pytest.mark.skipif(
    not _has_gwd_native(),
    reason="compiled gravity-wave fullpos._fullpos_rs bindings not available",
)
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_native_gwd_end_to_end(dtype: Any) -> None:
    pytest.importorskip("dask")

    # 1) GravityWaveConstants (all 50 fields, overrides, replace, pickle, validation)
    c_def = fp_physics.GravityWaveConstants()
    assert c_def.is_default is True
    assert c_def.overrides() == {}
    assert len(c_def.to_dict()) == 50

    c_custom = fp_physics.GravityWaveConstants(
        lphylin=True, rlpdrag=0.12, ngauss=1, nslope=2, gkdrag=0.20, nlaunchlev=2, gfluxlaun2=2e-3
    )
    assert c_custom.is_default is False
    assert c_custom.overrides() == {
        "gkdrag": 0.20,
        "rlpdrag": 0.12,
        "gfluxlaun2": 2e-3,
        "nlaunchlev": 2,
        "nslope": 2,
        "ngauss": 1,
        "lphylin": True,
    }
    assert fp_physics.GravityWaveConstants.from_mapping(c_custom.to_dict()) == c_custom
    assert (
        c_def.replace(
            lphylin=True, rlpdrag=0.12, ngauss=1, nslope=2, gkdrag=0.20, nlaunchlev=2, gfluxlaun2=2e-3
        )
        == c_custom
    )
    assert pickle.loads(pickle.dumps(c_custom)) == c_custom

    for bad_kw in (
        {"gkdrag": -0.1},
        {"grcrit": 0.0},
        {"gptwo": 4.0},
        {"nslope": 3},
        {"ngauss": 5},
        {"nlaunchlev": 0},
    ):
        with pytest.raises(ValueError):
            fp_physics.GravityWaveConstants(**bad_kw)

    cfg = fp_physics.GravityWaveConfig(include_non_orographic=False, critical_froude=0.55)
    assert cfg.to_gwd_constants().gfrcrit == 0.55
    assert pickle.loads(pickle.dumps(cfg)) == cfg

    # 2) GwdLevels & compute_gwd_levels_from_pressure
    col = _synthetic_gwd_column(dtype)
    lvl = fp_physics.compute_gwd_levels_from_pressure(
        col["p_ref"], pvah=col["pvah"], pvbh=col["pvbh"]
    )
    assert isinstance(lvl, fp_physics.GwdLevels)
    assert 0 <= lvl.ngwdtop < lvl.ngwdlim <= lvl.nktopg < col["nlev"]
    assert lvl.nlaunch == lvl.nlaunchl[0]
    assert fp_physics.GwdLevels.from_mapping(lvl.to_dict()) == lvl
    assert pickle.loads(pickle.dumps(lvl)) == lvl

    # 3) SSO setup -> profile -> drag (incl. lphylin override)
    setup = fp_physics.diagnose_sso_setup(
        col["t"], col["u"], col["v"], col["p"], col["p_h"], col["geom"],
        col["phstd"], col["pgamma"], col["ptheta"], col["psig"],
        levels=lvl, axis=0,
    )
    assert setup["rho"].dtype == dtype and setup["rho"].shape == (col["nlev"] + 1, col["ncol"])
    assert setup["zdep"].dtype == dtype and setup["zdep"].shape == (col["nlev"], col["ncol"])
    assert setup["kkenvh"].dtype == np.uint32
    assert setup["nu"][0] > 0.0 and setup["nu"][2] == 0.0

    tau_init = np.zeros_like(setup["tau"])
    tau_init[-1, :2] = np.array([0.8, 0.3], dtype=dtype)
    prof = fp_physics.diagnose_sso_profile(
        col["p_h"], setup["rho"], setup["stab"], setup["vph"], setup["ri"],
        tau_init, setup["dmod"], col["psig"], col["phstd"],
        setup["kkcrith"], setup["kcrit"], setup["kkenvh"], setup["kknu"], setup["kknu2"],
        gwd_constants=c_custom, axis=0,
    )
    assert prof["tau"].dtype == dtype and prof["tau"].shape == (col["nlev"] + 1, col["ncol"])
    assert np.all(np.isfinite(prof["tau"]))

    drag_def = fp_physics.diagnose_sso_drag(
        col["p_h"], col["p"], col["geom"], col["t"], col["u"], col["v"],
        col["phstd"], col["pgamma"], col["ptheta"], col["psig"],
        levels=lvl, axis=0,
    )
    drag_lin = fp_physics.diagnose_sso_drag(
        col["p_h"], col["p"], col["geom"], col["t"], col["u"], col["v"],
        col["phstd"], col["pgamma"], col["ptheta"], col["psig"],
        levels=lvl, gwd_constants={"lphylin": True, "rlpdrag": 0.0}, axis=0,
    )
    assert drag_def["soteu"].dtype == dtype and drag_def["ldgwd"].dtype == bool
    assert drag_def["ldgwd"].tolist() == [True, True, False]
    assert np.all(drag_lin["soteu"] == 0.0) and np.max(np.abs(drag_def["soteu"])) > 0.0

    # 4) Spectral GWD (32-bin operational & 20-bin simplified) + lgindl/ngauss=1 + lazy Dask & .fp
    spec_def = fp_physics.diagnose_spectral_gwd(
        col["t"], col["u"], col["v"], col["p"], col["p_h"], col["geom"],
        col["lat"], col["gaw"], levels=lvl, ptstep=900.0, axis=0,
    )
    spec_ng1 = fp_physics.diagnose_spectral_gwd(
        col["t"], col["u"], col["v"], col["p"], col["p_h"], col["geom"],
        col["lat"], col["gaw"], precip=col["precip"],
        stpreh=col["stpreh"], stphi=col["stphi"], sttem=col["sttem"],
        levels=lvl, klaunch=1, ptstep=900.0,
        gwd_constants={"ngauss": 1, "lgindl": True, "nslope": 0}, axis=0,
    )
    spec_simp = fp_physics.diagnose_spectral_gwd_simplified(
        col["t"], col["u"], col["v"], col["p"], col["p_h"], col["geom"],
        col["lat"], col["gaw"], levels=lvl, ptstep=900.0, axis=0,
    )
    assert spec_def["tenu"].dtype == dtype and spec_def["flux_u"].shape == (col["nlev"] + 1, col["ncol"])
    assert np.max(np.abs(spec_def["tenu"])) > 0.0
    assert not np.allclose(spec_ng1["tenu"], spec_def["tenu"])
    assert spec_simp["tenu"].dtype == dtype and np.max(np.abs(spec_simp["tenu"])) > 0.0

    fullpos.register_xarray_accessor()
    t_da = xr.DataArray(col["t"], dims=("level", "col"))
    u_da = xr.DataArray(col["u"], dims=("level", "col"))
    v_da = xr.DataArray(col["v"], dims=("level", "col"))
    p_da = xr.DataArray(col["p"], dims=("level", "col"))
    ph_da = xr.DataArray(col["p_h"], dims=("half_level", "col"))
    geom_da = xr.DataArray(col["geom"], dims=("level", "col"))
    lat_da = xr.DataArray(col["lat"], dims=("col",))
    gaw_da = xr.DataArray(col["gaw"], dims=("col",))

    lazy_spec = t_da.chunk({"col": 1}).fp.diagnose_spectral_gwd(
        u_da, v_da, p_da, ph_da.chunk({"col": 1}), geom_da, lat_da, gaw_da, levels=lvl, ptstep=900.0
    )
    assert is_dask_xarray(lazy_spec["tenu"])
    np.testing.assert_allclose(lazy_spec["tenu"].compute().values, spec_def["tenu"], rtol=1e-6)
