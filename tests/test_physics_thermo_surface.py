"""Tests for ``fullpos.physics`` moist thermodynamics and surface-layer diagnostics."""

from __future__ import annotations

import importlib.util
import inspect
import pathlib
import subprocess
import sys
from typing import Any

import numpy as np
import pytest
import xarray as xr

import fullpos
import fullpos._physics.moist_thermo as mt_mod
import fullpos._physics.surface_layer as sl_mod
import fullpos._resource_budget as rb_mod
import fullpos.physics as fp_physics
import fullpos.xarray_accessor as xa
from fullpos._resource_budget import resource_budget
from fullpos._xarray_compat import is_dask_xarray

sys.dont_write_bytecode = True

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent

THERMO_SURFACE_PUBLIC_EXPORTS: tuple[str, ...] = (
    "MoistThermoConstants",
    "SurfaceLayerConstants",
    "clip_supersaturation",
    "diagnose_cuadjtq",
    "diagnose_lcl",
    "diagnose_monin_obukhov_from_fluxes",
    "diagnose_monin_obukhov_from_profile",
    "diagnose_ocean_skin_temperature",
    "diagnose_satur",
    "diagnose_screen_level",
    "diagnose_sea_roughness",
    "diagnose_wet_bulb_temperature",
)


def _has_thermo_surface_native() -> bool:
    try:
        import fullpos._fullpos_rs as rs
    except ImportError:
        return False
    return (
        hasattr(rs, "physics_satur")
        and hasattr(rs, "physics_ocean_skin_temperature")
        and hasattr(rs, "MoistThermoConstants")
        and hasattr(rs, "SurfaceLayerConstants")
    )


def test_thermo_surface_lazy_import_and_exports() -> None:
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
        "fullpos._physics.moist_thermo",
        "fullpos._physics.surface_layer",
    }}
    & set(sys.modules)
)
assert not blocked, f"Unexpected eager imports on import fullpos.physics: {{blocked}}"

expected = {THERMO_SURFACE_PUBLIC_EXPORTS!r}
for sym in expected:
    assert sym in phys.__all__
    assert sym in dir(phys)

sat_fn = phys.diagnose_satur
mo_fn = phys.diagnose_monin_obukhov_from_fluxes
assert callable(sat_fn) and callable(mo_fn)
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


def test_thermo_surface_argument_validation_contracts() -> None:
    p = np.array([85000.0, 70000.0], dtype=np.float64)
    t = np.array([280.0, 265.0], dtype=np.float64)
    q = np.array([0.006, 0.003], dtype=np.float64)

    with pytest.raises(TypeError, match="bool"):
        fp_physics.diagnose_satur(p, t, flag=True)
    with pytest.raises(ValueError, match="unknown satur flag"):
        fp_physics.diagnose_satur(p, t, flag="invalid")
    with pytest.raises(ValueError, match="unknown satur flag"):
        fp_physics.clip_supersaturation(p, t, q, flag=3)

    with pytest.raises(TypeError, match="bool"):
        fp_physics.diagnose_cuadjtq(p, t, q, mode=False)
    with pytest.raises(ValueError, match="unknown cuadjtq mode"):
        fp_physics.diagnose_cuadjtq(p, t, q, mode=9)
    with pytest.raises(ValueError, match="unknown cuadjtq mode"):
        fp_physics.diagnose_cuadjtq(p, t, q, mode="bogus")

    with pytest.raises(ValueError, match="unknown flux_sign"):
        fp_physics.diagnose_monin_obukhov_from_fluxes(
            p, p, p, p, t, q, p, p, flux_sign="sideways"
        )
    with pytest.raises(TypeError, match="positive integer"):
        fp_physics.diagnose_monin_obukhov_from_profile(
            p, p, t, q, p, p, p, p, q, p, p, p, p, kitt=True
        )
    with pytest.raises(ValueError, match=">= 1"):
        fp_physics.diagnose_monin_obukhov_from_profile(
            p, p, t, q, p, p, p, p, q, p, p, p, p, kitt=0
        )


def test_thermo_surface_mocked_moist_thermo_slabbing_xarray_and_accessor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    if not _has_thermo_surface_native():
        monkeypatch.setattr(rb_mod, "_set_rust_scoped_threads", lambda _n: None)
    monkeypatch.setattr(xa, "_FN_CACHE", {})

    def _fake_load(name: str) -> Any:
        if name == "physics_satur":
            return lambda p, t, *, flag, linear_mixed, constants, moist_constants: (
                0.01 * np.exp((t - 273.15) * 0.05) * (100000.0 / p)
            ).astype(p.dtype, copy=False)
        if name == "physics_cuadjtq":
            return lambda p, t, q, *, mode, linear_mixed, constants, moist_constants: (
                (t + t.dtype.type(0.5)).astype(t.dtype, copy=False),
                (q * q.dtype.type(0.9)).astype(q.dtype, copy=False),
            )
        if name == "physics_wet_bulb_temperature":
            return lambda p, t, q, *, constants, moist_constants: (
                t - t.dtype.type(1.5)
            ).astype(t.dtype, copy=False)
        if name == "physics_lcl":
            return lambda p, t, q, *, constants, moist_constants: (
                (p * p.dtype.type(0.92)).astype(p.dtype, copy=False),
                (t - t.dtype.type(4.0)).astype(t.dtype, copy=False),
            )
        if name == "physics_qsupersatclip":
            return lambda p, t, q, *, flag, constants, moist_constants: np.clip(
                q, q.dtype.type(0.0), q.dtype.type(0.01)
            ).astype(q.dtype, copy=False)
        raise AssertionError(f"unexpected native fn {name!r}")

    monkeypatch.setattr(mt_mod, "load_native_fn", _fake_load)
    monkeypatch.setattr(mt_mod, "coerce_constants", lambda c: None)

    lat = np.array([0.0, 15.0, 30.0])
    lon = np.array([10.0, 20.0, 30.0, 40.0])
    p_da = xr.DataArray(
        np.full((3, 4), 85000.0, dtype=np.float32),
        dims=("lat", "lon"),
        coords={"lat": lat, "lon": lon},
        attrs={"units": "Pa", "history": "seed"},
    )
    t_da = xr.DataArray(
        np.full((3, 4), 283.15, dtype=np.float32),
        dims=("lat", "lon"),
        coords={"lat": lat, "lon": lon},
    )
    q_da = xr.DataArray(
        np.full((3, 4), 0.015, dtype=np.float32),
        dims=("lat", "lon"),
        coords={"lat": lat, "lon": lon},
    )

    with resource_budget(max_mem=64):
        qs_da = p_da.fp.diagnose_satur(t_da, flag=1, linear_mixed=True, num_threads=1)
    assert isinstance(qs_da, xr.DataArray)
    assert qs_da.dtype == np.float32
    assert qs_da.name == "qsat"
    assert qs_da.attrs["units"] == "kg kg-1"
    assert (
        "fullpos diagnose_satur(flag=convection, linear_mixed=True)"
        in qs_da.attrs["history"]
    )

    ds = xr.Dataset({"pressure": p_da, "temperature": t_da, "specific_humidity": q_da})
    t_adj, q_adj = ds.fp.diagnose_cuadjtq(mode="updraft")
    assert t_adj.attrs["units"] == "K" and q_adj.attrs["units"] == "kg kg-1"
    np.testing.assert_allclose(t_adj.values, t_da.values + 0.5)
    np.testing.assert_allclose(q_adj.values, q_da.values * 0.9)

    tw = ds.fp.diagnose_wet_bulb_temperature()
    p_lcl, t_lcl = ds.fp.diagnose_lcl()
    q_clip = ds.fp.clip_supersaturation(flag="cloud")
    np.testing.assert_allclose(tw.values, t_da.values - 1.5)
    np.testing.assert_allclose(p_lcl.values, p_da.values * 0.92)
    np.testing.assert_allclose(t_lcl.values, t_da.values - 4.0)
    np.testing.assert_allclose(q_clip.values, np.full((3, 4), 0.01, dtype=np.float32))


def test_thermo_surface_mocked_surface_layer_dict_dataset_and_dask(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    if not _has_thermo_surface_native():
        monkeypatch.setattr(rb_mod, "_set_rust_scoped_threads", lambda _n: None)
    monkeypatch.setattr(xa, "_FN_CACHE", {})

    def _fake_load(name: str) -> Any:
        if name == "physics_sea_roughness":
            return (
                lambda u_star, *, charnock, sea_state_heat, charnock_hq, constants, surface_constants: (
                    u_star * u_star.dtype.type(0.01),
                    u_star * u_star.dtype.type(0.001),
                    u_star * u_star.dtype.type(0.002),
                )
            )
        if name == "physics_monin_obukhov_from_fluxes":
            return lambda *args, **kwargs: {
                k: np.full_like(args[0], idx + 1.0)
                for idx, k in enumerate(sl_mod._MO_FLUX_FIELDS)
            }
        if name == "physics_monin_obukhov_from_profile":
            return lambda *args, **kwargs: {
                k: np.full_like(args[0], idx + 0.5)
                for idx, k in enumerate(sl_mod._MO_PROFILE_FIELDS)
            }
        if name == "physics_screen_level":
            return lambda *args, **kwargs: {
                k: np.full_like(args[0], idx + 2.0)
                for idx, k in enumerate(sl_mod._SCREEN_FIELDS)
            }
        if name == "physics_ocean_skin_temperature":
            return lambda *args, **kwargs: {
                k: np.full_like(args[0], idx + 290.0)
                for idx, k in enumerate(sl_mod._OCEAN_SKIN_FIELDS)
            }
        raise AssertionError(f"unexpected native fn {name!r}")

    monkeypatch.setattr(sl_mod, "load_native_fn", _fake_load)
    monkeypatch.setattr(sl_mod, "coerce_constants", lambda c: None)
    monkeypatch.setattr(mt_mod, "coerce_constants", lambda c: None)

    arr = np.ones((2, 3), dtype=np.float64)
    flux_dict = fp_physics.diagnose_monin_obukhov_from_fluxes(
        arr, arr, arr, arr, arr * 290.0, arr * 0.01, arr * 101325.0, arr * 10.0
    )
    assert isinstance(flux_dict, dict)
    assert tuple(flux_dict) == sl_mod._MO_FLUX_FIELDS
    np.testing.assert_allclose(flux_dict["u_star"], np.ones((2, 3)))

    z0m, z0h, z0q = fp_physics.diagnose_sea_roughness(arr * 0.4)
    np.testing.assert_allclose(z0m, np.full((2, 3), 0.004))
    np.testing.assert_allclose(z0h, np.full((2, 3), 0.0004))
    np.testing.assert_allclose(z0q, np.full((2, 3), 0.0008))

    prof_da = xr.DataArray(arr, dims=("y", "x"))
    prof_ds = prof_da.fp.diagnose_monin_obukhov_from_profile(
        prof_da,
        prof_da,
        prof_da,
        prof_da,
        prof_da,
        prof_da,
        prof_da,
        prof_da,
        prof_da,
        prof_da,
        prof_da,
        prof_da,
    )
    assert isinstance(prof_ds, xr.Dataset)
    assert set(prof_ds.data_vars) == set(sl_mod._MO_PROFILE_FIELDS)
    for cname in ("cfm", "cfh", "cfq"):
        assert prof_ds[cname].attrs["units"] == "kg m-2 s-1"
    for kname in ("kh", "kc"):
        assert prof_ds[kname].attrs["units"] == "m s-1"

    scr_ds = prof_da.fp.diagnose_screen_level(
        *(prof_da for _ in range(13)),
    )
    assert isinstance(scr_ds, xr.Dataset)
    assert set(scr_ds.data_vars) == set(sl_mod._SCREEN_FIELDS)

    skin_ds = prof_da.fp.diagnose_ocean_skin_temperature(
        *(prof_da for _ in range(9)),
    )
    assert isinstance(skin_ds, xr.Dataset)
    assert set(skin_ds.data_vars) == set(sl_mod._OCEAN_SKIN_FIELDS)

    if importlib.util.find_spec("dask") is not None:
        da_lazy = xr.DataArray(
            np.ones((4, 4), dtype=np.float32), dims=("y", "x")
        ).chunk({"y": 2, "x": 2})
        lazy_ds = fp_physics.diagnose_monin_obukhov_from_fluxes(
            da_lazy, da_lazy, da_lazy, da_lazy, da_lazy, da_lazy, da_lazy, da_lazy
        )
        assert isinstance(lazy_ds, xr.Dataset)
        assert is_dask_xarray(lazy_ds["u_star"])
        computed = lazy_ds.compute()
        np.testing.assert_allclose(
            computed["u_star"].values, np.ones((4, 4), dtype=np.float32)
        )


@pytest.mark.skipif(
    not _has_thermo_surface_native(),
    reason="compiled fullpos._fullpos_rs moist-thermo/surface-layer bindings not available",
)
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_native_moist_thermo_end_to_end(dtype: Any) -> None:
    p = np.array([100000.0, 85000.0, 50000.0, 30000.0], dtype=dtype)
    t = np.array([300.0, 280.0, 260.0, 220.0], dtype=dtype)
    q = np.array([0.025, 0.008, 0.003, 0.0002], dtype=dtype)

    qs_cld = fp_physics.diagnose_satur(p, t, flag="cloud")
    qs_con = fp_physics.diagnose_satur(p, t, flag="convection")
    qs_lin = fp_physics.diagnose_satur(p, t, flag="cloud", linear_mixed=True)
    assert qs_cld.dtype == np.dtype(dtype)
    assert qs_con.dtype == np.dtype(dtype)
    assert qs_lin.dtype == np.dtype(dtype)
    assert np.all(np.diff(qs_cld) < 0.0)
    assert np.isclose(qs_cld[0], qs_con[0], rtol=1e-6)
    np.testing.assert_allclose(qs_con, qs_cld, rtol=1e-6)
    qs_con_override = fp_physics.diagnose_satur(
        p, t, flag="convection", moist_constants={"rticecu_offset": 18.0}
    )
    assert qs_con_override[2] != qs_cld[2]

    for mode in (
        0,
        1,
        2,
        3,
        4,
        5,
        6,
        "env_init",
        "updraft",
        "downdraft",
        "moist_masked",
    ):
        t_adj, q_adj = fp_physics.diagnose_cuadjtq(p, t, q, mode=mode)
        assert t_adj.dtype == np.dtype(dtype)
        assert q_adj.dtype == np.dtype(dtype)
        assert np.all(np.isfinite(t_adj)) and np.all(np.isfinite(q_adj))

    t_up, q_up = fp_physics.diagnose_cuadjtq(
        np.array([85000.0, 85000.0], dtype=dtype),
        np.array([280.0, 280.0], dtype=dtype),
        np.array([0.020, 0.001], dtype=dtype),
        mode="updraft",
    )
    assert t_up[0] > 280.0 and q_up[0] < 0.020
    assert np.isclose(t_up[1], 280.0) and np.isclose(q_up[1], 0.001)

    t_dn, q_dn = fp_physics.diagnose_cuadjtq(
        np.array([85000.0], dtype=dtype),
        np.array([280.0], dtype=dtype),
        np.array([0.001], dtype=dtype),
        mode="downdraft",
    )
    assert t_dn[0] < 280.0 and q_dn[0] > 0.001

    tw = fp_physics.diagnose_wet_bulb_temperature(p, t, q)
    assert tw.dtype == np.dtype(dtype)
    assert np.all(tw[1:] <= t[1:] + 1e-4)

    p_lcl, t_lcl = fp_physics.diagnose_lcl(
        np.array([100000.0, 85000.0], dtype=dtype),
        np.array([295.0, 280.0], dtype=dtype),
        np.array([0.008, 0.020], dtype=dtype),
    )
    assert p_lcl[0] < 100000.0 and t_lcl[0] < 295.0
    qs_lcl = fp_physics.diagnose_satur(p_lcl[:1], t_lcl[:1], flag="cloud")
    rtol = 1e-4 if dtype == np.float32 else 1e-8
    np.testing.assert_allclose(qs_lcl, np.array([0.008], dtype=dtype), rtol=rtol)
    np.testing.assert_allclose(p_lcl[1:], np.array([85000.0], dtype=dtype), rtol=rtol)
    np.testing.assert_allclose(t_lcl[1:], np.array([280.0], dtype=dtype), rtol=rtol)

    q_raw = np.array([0.030, -0.001, 0.001, 0.005], dtype=dtype)
    q_clip = fp_physics.clip_supersaturation(p, t, q_raw, flag="cloud")
    assert q_clip.dtype == np.dtype(dtype)
    np.testing.assert_allclose(q_clip[0], qs_cld[0], rtol=1e-6)
    assert q_clip[1] == 0.0
    np.testing.assert_allclose(q_clip[2], q_raw[2], rtol=1e-6)


@pytest.mark.skipif(
    not _has_thermo_surface_native(),
    reason="compiled fullpos._fullpos_rs moist-thermo/surface-layer bindings not available",
)
def test_native_moist_thermo_layouts_constants_xarray_and_dask() -> None:
    p_base = np.linspace(50000.0, 100000.0, 24, dtype=np.float64).reshape((2, 3, 4))
    t_base = np.linspace(255.0, 298.0, 24, dtype=np.float64).reshape((2, 3, 4))
    q_base = np.full((2, 3, 4), 0.008, dtype=np.float64)

    p_f = np.asfortranarray(p_base)
    t_f = np.asfortranarray(t_base)
    np.testing.assert_allclose(
        fp_physics.diagnose_satur(p_f, t_f),
        fp_physics.diagnose_satur(p_base, t_base),
    )

    qs_scalar = fp_physics.diagnose_satur(85000.0, np.array([260.0, 290.0]))
    assert qs_scalar.shape == (2,)
    assert qs_scalar[1] > qs_scalar[0]

    custom = fp_physics.ThermodynamicConstants(t_ref=273.15)
    qs_def = fp_physics.diagnose_satur(p_base, t_base)
    qs_cst = fp_physics.diagnose_satur(p_base, t_base, constants=custom)
    assert not np.allclose(qs_def, qs_cst)

    fullpos.register_xarray_accessor()
    ds = xr.Dataset(
        {
            "pressure": (("z", "y", "x"), p_base),
            "temperature": (("z", "y", "x"), t_base),
            "specific_humidity": (("z", "y", "x"), q_base),
        },
        coords={"z": [0, 1], "y": [10.0, 20.0, 30.0], "x": [0.0, 1.0, 2.0, 3.0]},
    )
    qs_da = ds.fp.diagnose_satur(chunks={"z": 1}, num_threads=1)
    assert isinstance(qs_da, xr.DataArray)
    np.testing.assert_allclose(qs_da.values, qs_def)

    if importlib.util.find_spec("dask") is not None:
        ds_lazy = ds.chunk({"z": 1, "y": 2})
        t_adj, q_adj = ds_lazy.fp.diagnose_cuadjtq()
        assert is_dask_xarray(t_adj) and is_dask_xarray(q_adj)
        t_eager, q_eager = ds.fp.diagnose_cuadjtq()
        np.testing.assert_allclose(t_adj.compute().values, t_eager.values)
        np.testing.assert_allclose(q_adj.compute().values, q_eager.values)


@pytest.mark.skipif(
    not _has_thermo_surface_native(),
    reason="compiled fullpos._fullpos_rs moist-thermo/surface-layer bindings not available",
)
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_native_surface_layer_end_to_end(dtype: Any) -> None:
    sshf = np.array([-40.0, 0.0, 15.0], dtype=dtype)
    slhf = np.array([-120.0, -20.0, -5.0], dtype=dtype)
    ewss = np.array([-0.15, -0.05, -0.02], dtype=dtype)
    nsss = np.array([-0.05, 0.02, 0.01], dtype=dtype)
    t = np.array([295.0, 288.0, 275.0], dtype=dtype)
    q = np.array([0.014, 0.008, 0.004], dtype=dtype)
    ps = np.array([101325.0, 101000.0, 100500.0], dtype=dtype)
    z_m = np.array([10.0, 10.0, 10.0], dtype=dtype)

    mo_down = fp_physics.diagnose_monin_obukhov_from_fluxes(
        sshf, slhf, ewss, nsss, t, q, ps, z_m, flux_sign="ecmwf_downward"
    )
    mo_up = fp_physics.diagnose_monin_obukhov_from_fluxes(
        -sshf, -slhf, ewss, nsss, t, q, ps, z_m, flux_sign="upward_positive"
    )
    assert mo_down["u_star"].dtype == np.dtype(dtype)
    for k in sl_mod._MO_FLUX_FIELDS:
        np.testing.assert_allclose(mo_down[k], mo_up[k], rtol=1e-6)
    assert mo_down["w_star"][0] > 0.0
    w_tol = 1e-6 if dtype == np.float32 else 1e-12
    np.testing.assert_allclose(
        mo_down["w_star"],
        np.cbrt(np.maximum(mo_down["buoyancy_flux"], 0.0) * 1000.0),
        rtol=w_tol,
        atol=1e-7 if dtype == np.float32 else 1e-14,
    )
    assert mo_down["zeta"][0] < 0.0 and mo_down["zeta"][2] > 0.0

    z0m, z0h, z0q = fp_physics.diagnose_sea_roughness(mo_down["u_star"])
    z0m_s, z0h_s, z0q_s = fp_physics.diagnose_sea_roughness(
        mo_down["u_star"], sea_state_heat=True
    )
    assert z0m.dtype == np.dtype(dtype)
    np.testing.assert_allclose(z0m, z0m_s, rtol=1e-6)
    assert not np.allclose(z0h, z0h_s)

    cp = 1004.709
    g = 9.80665
    geom = np.full((3,), 10.0 * g, dtype=dtype)
    cpts = (cp * np.array([296.5, 288.0, 271.0], dtype=dtype)).astype(dtype)
    cptgz = (cp * t + geom).astype(dtype)
    qsam = np.array([0.017, 0.009, 0.003], dtype=dtype)
    u = np.array([7.0, 5.0, 2.0], dtype=dtype)
    v = np.array([2.0, -1.0, 0.5], dtype=dtype)
    buom = np.array([0.01, 0.0, -0.02], dtype=dtype)

    prof = fp_physics.diagnose_monin_obukhov_from_profile(
        u,
        v,
        t,
        q,
        ps,
        geom,
        cptgz,
        cpts,
        qsam,
        z0m,
        z0h,
        z0q,
        buom,
        u_curr=np.zeros((3,), dtype=dtype),
        v_curr=np.zeros((3,), dtype=dtype),
    )
    assert prof["cd"].dtype == np.dtype(dtype)
    assert np.all(prof["cd"] > 0.0) and np.all(prof["ch"] > 0.0)
    assert prof["zeta"][0] < 0.0 and prof["zeta"][2] > 0.0

    scr_default = fp_physics.diagnose_screen_level(
        u,
        v,
        q,
        geom,
        cpts,
        cptgz,
        ps,
        z0m,
        prof["zeta"],
        z0m,
        z0h,
        z0q,
        prof["zeta"],
        qsam,
    )
    scr_nowind = fp_physics.diagnose_screen_level(
        u,
        v,
        q,
        geom,
        cpts,
        cptgz,
        ps,
        z0m,
        prof["zeta"],
        z0m,
        z0h,
        z0q,
        prof["zeta"],
        qsam,
        pblend=np.full((3,), 40.0, dtype=dtype),
        fblend=np.full((3,), 6.0, dtype=dtype),
        compute_wind=False,
    )
    assert scr_default["t2m"].dtype == np.dtype(dtype)
    np.testing.assert_allclose(scr_default["t2m"], scr_nowind["t2m"], rtol=1e-6)
    assert np.all(scr_default["d2m"] <= scr_default["t2m"] + 1e-4)

    ssr = np.array([650.0, 0.0], dtype=dtype)
    slr = np.array([-50.0, -90.0], dtype=dtype)
    sshf_o = np.array([-10.0, -30.0], dtype=dtype)
    slhf_o = np.array([-80.0, -110.0], dtype=dtype)
    ewss_o = np.array([-0.03, -0.10], dtype=dtype)
    nsss_o = np.array([0.01, -0.04], dtype=dtype)
    u_o = np.array([2.5, 6.0], dtype=dtype)
    v_o = np.array([0.5, -2.0], dtype=dtype)
    sst = np.array([298.0, 298.0], dtype=dtype)
    t_prev = np.array([297.9, 297.8], dtype=dtype)

    u_stokes_o = np.array([0.05, 0.10], dtype=dtype)
    v_stokes_o = np.array([0.01, -0.02], dtype=dtype)

    skin_default = fp_physics.diagnose_ocean_skin_temperature(
        ssr,
        slr,
        sshf_o,
        slhf_o,
        ewss_o,
        nsss_o,
        u_o,
        v_o,
        t_prev,
        sst,
        u_stokes=u_stokes_o,
        v_stokes=v_stokes_o,
    )
    skin_explicit_rust_default = fp_physics.diagnose_ocean_skin_temperature(
        ssr,
        slr,
        sshf_o,
        slhf_o,
        ewss_o,
        nsss_o,
        u_o,
        v_o,
        t_prev,
        sst,
        u_stokes=u_stokes_o,
        v_stokes=v_stokes_o,
        dt_seconds=900.0,
        cool_skin=True,
        warm_layer=True,
        langmuir=True,
    )
    skin_nolang = fp_physics.diagnose_ocean_skin_temperature(
        ssr,
        slr,
        sshf_o,
        slhf_o,
        ewss_o,
        nsss_o,
        u_o,
        v_o,
        t_prev,
        sst,
        u_stokes=u_stokes_o,
        v_stokes=v_stokes_o,
        dt_seconds=900.0,
        cool_skin=True,
        warm_layer=True,
        langmuir=False,
    )
    assert skin_default["t_skin"].dtype == np.dtype(dtype)
    for k in sl_mod._OCEAN_SKIN_FIELDS:
        assert skin_default[k].dtype == np.dtype(dtype)
        np.testing.assert_array_equal(skin_default[k], skin_explicit_rust_default[k])
    assert skin_default["delta_warm"][0] > 0.0
    assert skin_default["delta_warm"][0] < skin_nolang["delta_warm"][0]
    assert skin_default["delta_cool"][1] < 0.0
    assert np.all(skin_default["u_star_air"] > 1.0e-4)
    np.testing.assert_allclose(
        skin_default["t_skin"],
        sst + skin_default["delta_warm"] + skin_default["delta_cool"],
        rtol=1e-6 if dtype == np.float32 else 1e-14,
        atol=1e-5 if dtype == np.float32 else 1e-14,
    )


def test_ocean_skin_defaults_match_rust_ocean_skin_config() -> None:
    expected = {
        "dt_seconds": 900.0,
        "cool_skin": True,
        "warm_layer": True,
        "langmuir": True,
    }
    fullpos.register_xarray_accessor()
    da_sig = inspect.signature(
        xa.FullposDataArrayAccessor.diagnose_ocean_skin_temperature
    )
    ds_sig = inspect.signature(
        xa.FullposDatasetAccessor.diagnose_ocean_skin_temperature
    )
    py_sig = inspect.signature(fp_physics.diagnose_ocean_skin_temperature)
    for sig in (py_sig, da_sig, ds_sig):
        for param_name, exp_val in expected.items():
            assert sig.parameters[param_name].default == exp_val

    if _has_thermo_surface_native():
        import fullpos._fullpos_rs as rs

        rs_sig = inspect.signature(rs.physics_ocean_skin_temperature)
        for param_name, exp_val in expected.items():
            assert rs_sig.parameters[param_name].default == exp_val


@pytest.mark.skipif(
    not _has_thermo_surface_native(),
    reason="compiled fullpos._fullpos_rs moist-thermo/surface-layer bindings not available",
)
def test_native_direct_py_bindings_errors() -> None:
    import fullpos._fullpos_rs as rs

    p = np.array([85000.0, 70000.0], dtype=np.float32)
    t = np.array([280.0, 265.0], dtype=np.float32)
    qsat = rs.physics_satur(p, t, flag="cloud", linear_mixed=False)
    assert qsat.dtype == np.float32 and qsat.shape == (2,)

    t_mixed = np.array([280.0, 265.0], dtype=np.float64)
    qsat_promoted = rs.physics_satur(p, t_mixed)
    assert qsat_promoted.dtype == np.float64

    with pytest.raises(ValueError, match="does not match expected shape"):
        rs.physics_satur(p, np.array([280.0, 265.0, 250.0], dtype=np.float32))
    with pytest.raises(TypeError, match="bool"):
        rs.physics_satur(p, t, flag=True)


@pytest.mark.skipif(
    not _has_thermo_surface_native(),
    reason="compiled fullpos._fullpos_rs moist-thermo/surface-layer bindings not available",
)
def test_native_domain_constants_runtime_overrides() -> None:
    import pickle

    mc_def = fp_physics.MoistThermoConstants()
    assert mc_def.is_default is True
    assert mc_def.overrides() == {}
    mc_alt = fp_physics.MoistThermoConstants(r3les=17.67, zqmax=0.6)
    assert mc_alt.is_default is False
    assert mc_alt.overrides() == {"r3les": 17.67, "zqmax": 0.6}
    assert mc_def.replace(r3les=17.67, zqmax=0.6) == mc_alt
    assert pickle.loads(pickle.dumps(mc_alt)) == mc_alt

    p = np.array([85000.0, 60000.0], dtype=np.float64)
    t = np.array([290.0, 260.0], dtype=np.float64)
    q = np.array([0.015, 0.004], dtype=np.float64)
    qs_base = fp_physics.diagnose_satur(p, t)
    qs_cls = fp_physics.diagnose_satur(p, t, moist_constants=mc_alt)
    qs_map = fp_physics.diagnose_satur(
        p, t, moist_constants={"r3les": 17.67, "zqmax": 0.6}
    )
    np.testing.assert_allclose(qs_cls, qs_map)
    assert not np.allclose(qs_base, qs_cls)

    t_adj_base, q_adj_base = fp_physics.diagnose_cuadjtq(p, t, q)
    t_adj_ovr, q_adj_ovr = fp_physics.diagnose_cuadjtq(p, t, q, moist_constants=mc_alt)
    assert not np.allclose(t_adj_base, t_adj_ovr)
    assert not np.allclose(q_adj_base, q_adj_ovr)

    with pytest.raises(ValueError, match="unknown MoistThermoConstants field"):
        fp_physics.diagnose_satur(p, t, moist_constants={"bogus": 1.0})
    with pytest.raises(ValueError):
        fp_physics.MoistThermoConstants(zqmax=1.5)

    sc_def = fp_physics.SurfaceLayerConstants()
    assert sc_def.is_default is True
    assert sc_def.overrides() == {}
    sc_alt = fp_physics.SurfaceLayerConstants(
        kappa=0.38, rcheta=4.5, ocean_rho_w=1030.0
    )
    assert sc_alt.is_default is False
    assert sc_alt.overrides() == {"kappa": 0.38, "rcheta": 4.5, "ocean_rho_w": 1030.0}
    assert sc_def.replace(kappa=0.38, rcheta=4.5, ocean_rho_w=1030.0) == sc_alt
    assert pickle.loads(pickle.dumps(sc_alt)) == sc_alt

    u_star = np.array([0.3, 0.6], dtype=np.float64)
    z0m_b, z0h_b, z0q_b = fp_physics.diagnose_sea_roughness(u_star)
    z0m_c, z0h_c, z0q_c = fp_physics.diagnose_sea_roughness(
        u_star, surface_constants={"rnu": 2.0e-5}
    )
    assert not np.allclose(z0h_b, z0h_c)
    assert not np.allclose(z0q_b, z0q_c)
    assert np.all(z0m_c > z0m_b)

    with pytest.raises(ValueError, match="unknown SurfaceLayerConstants field"):
        fp_physics.diagnose_sea_roughness(
            u_star, surface_constants={"invalid_key": 1.0}
        )
    with pytest.raises(ValueError):
        fp_physics.SurfaceLayerConstants(kappa=-0.4)
    with pytest.raises(ValueError):
        fp_physics.SurfaceLayerConstants(z0hq_min=0.0)

    sc_z0hq = fp_physics.SurfaceLayerConstants(z0hq_min=1.0e-5)
    assert sc_z0hq.z0hq_min == 1.0e-5
    u_star_hi = np.array([200.0, 500.0], dtype=np.float64)
    _, z0h_min_def, z0q_min_def = fp_physics.diagnose_sea_roughness(
        u_star_hi, sea_state_heat=True, charnock_hq=0.0
    )
    _, z0h_min_ovr, z0q_min_ovr = fp_physics.diagnose_sea_roughness(
        u_star_hi, sea_state_heat=True, charnock_hq=0.0, surface_constants=sc_z0hq
    )
    np.testing.assert_allclose(z0h_min_def, np.full_like(u_star_hi, 1.0e-7))
    np.testing.assert_allclose(z0q_min_def, np.full_like(u_star_hi, 1.0e-7))
    np.testing.assert_allclose(z0h_min_ovr, np.full_like(u_star_hi, 1.0e-5))
    np.testing.assert_allclose(z0q_min_ovr, np.full_like(u_star_hi, 1.0e-5))

    cp = 1004.709
    g = 9.80665
    geom = np.full((2,), 10.0 * g, dtype=np.float64)
    cpts = np.full((2,), cp * 290.0, dtype=np.float64)
    cptgz = np.full((2,), cp * 289.0 + 10.0 * g, dtype=np.float64)
    ps = np.full((2,), 101325.0, dtype=np.float64)
    q_s = np.full((2,), 0.008, dtype=np.float64)
    qsa = np.full((2,), 0.011, dtype=np.float64)
    z0_s = np.full((2,), 1.0e-4, dtype=np.float64)
    zeta_s = np.full((2,), -0.1, dtype=np.float64)
    u_s = np.full((2,), 5.0, dtype=np.float64)
    v_s = np.full((2,), 1.0, dtype=np.float64)
    scr_base = fp_physics.diagnose_screen_level(
        u_s,
        v_s,
        q_s,
        geom,
        cpts,
        cptgz,
        ps,
        z0_s,
        zeta_s,
        z0_s,
        z0_s,
        z0_s,
        zeta_s,
        qsa,
    )
    scr_mc = fp_physics.diagnose_screen_level(
        u_s,
        v_s,
        q_s,
        geom,
        cpts,
        cptgz,
        ps,
        z0_s,
        zeta_s,
        z0_s,
        z0_s,
        z0_s,
        zeta_s,
        qsa,
        moist_constants={"r3les": 17.625, "r4les": 30.11},
    )
    assert not np.allclose(scr_base["d2m"], scr_mc["d2m"])

    # #424: explicit charnock=0.018 / pbl_height_m=1000.0 must override custom SurfaceLayerConstants
    import xarray as xr

    sc_custom = {"charnock": 0.030, "pbl_height_m": 2000.0}
    z0m_sc, _, _ = fp_physics.diagnose_sea_roughness(
        u_star, surface_constants=sc_custom
    )
    z0m_ov, _, _ = fp_physics.diagnose_sea_roughness(
        u_star, charnock=0.018, surface_constants=sc_custom
    )
    assert not np.allclose(z0m_sc, z0m_ov)
    np.testing.assert_allclose(z0m_ov, z0m_b)

    # #424: keep_attrs=False & budget/policy forwarding + corrected kc attr
    u_da = xr.DataArray(u_star, dims=("pt",), attrs={"history": "seed"})
    z0m_noattrs, _, _ = u_da.fp.diagnose_sea_roughness(keep_attrs=False)
    assert z0m_noattrs.attrs == {}
    prof_ds = xr.DataArray(u_s, dims=("pt",)).fp.diagnose_monin_obukhov_from_profile(
        xr.DataArray(v_s, dims=("pt",)),
        xr.DataArray(np.full((2,), 290.0), dims=("pt",)),
        xr.DataArray(q_s, dims=("pt",)),
        xr.DataArray(ps, dims=("pt",)),
        xr.DataArray(geom, dims=("pt",)),
        xr.DataArray(cptgz, dims=("pt",)),
        xr.DataArray(cpts, dims=("pt",)),
        xr.DataArray(qsa, dims=("pt",)),
        xr.DataArray(z0_s, dims=("pt",)),
        xr.DataArray(z0_s, dims=("pt",)),
        xr.DataArray(z0_s, dims=("pt",)),
        xr.DataArray(np.full((2,), 0.002), dims=("pt",)),
        budget=fullpos.ResourceBudget(max_mem=4096),
    )
    assert "CC" in prof_ds["kc"].attrs["long_name"]
    prof_ds_noattrs = xr.DataArray(
        u_s, dims=("pt",)
    ).fp.diagnose_monin_obukhov_from_profile(
        xr.DataArray(v_s, dims=("pt",)),
        xr.DataArray(np.full((2,), 290.0), dims=("pt",)),
        xr.DataArray(q_s, dims=("pt",)),
        xr.DataArray(ps, dims=("pt",)),
        xr.DataArray(geom, dims=("pt",)),
        xr.DataArray(cptgz, dims=("pt",)),
        xr.DataArray(cpts, dims=("pt",)),
        xr.DataArray(qsa, dims=("pt",)),
        xr.DataArray(z0_s, dims=("pt",)),
        xr.DataArray(z0_s, dims=("pt",)),
        xr.DataArray(z0_s, dims=("pt",)),
        xr.DataArray(np.full((2,), 0.002), dims=("pt",)),
        keep_attrs=False,
    )
    assert prof_ds_noattrs.attrs == {}
    assert prof_ds_noattrs["kc"].attrs == {}


def test_surface_layer_option_overrides_budget_policy_and_accessors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import xarray as xr

    import fullpos._physics._dispatch as dispatch_mod

    fullpos.register_xarray_accessor()

    # 1. Option<f64> vs config= conflicts & inheritance across flux and profile entry points
    sshf = np.full((2,), -50.0, dtype=np.float64)
    slhf = np.full((2,), -120.0, dtype=np.float64)
    ewss = np.full((2,), -0.08, dtype=np.float64)
    nsss = np.full((2,), -0.03, dtype=np.float64)
    t_f = np.full((2,), 290.0, dtype=np.float64)
    q_f = np.full((2,), 0.010, dtype=np.float64)
    ps_f = np.full((2,), 101325.0, dtype=np.float64)
    zm_f = np.full((2,), 10.0, dtype=np.float64)

    with pytest.raises(ValueError, match="charnock"):
        fp_physics.diagnose_monin_obukhov_from_fluxes(
            sshf,
            slhf,
            ewss,
            nsss,
            t_f,
            q_f,
            ps_f,
            zm_f,
            charnock=0.018,
            config=fp_physics.MoninObukhovFluxConfig(charnock=0.025),
        )

    flux_cfg_inh = fp_physics.diagnose_monin_obukhov_from_fluxes(
        sshf,
        slhf,
        ewss,
        nsss,
        t_f,
        q_f,
        ps_f,
        zm_f,
        config=fp_physics.MoninObukhovFluxConfig(pbl_height_m=1500.0, charnock=0.025),
    )
    flux_sc_inh = fp_physics.diagnose_monin_obukhov_from_fluxes(
        sshf,
        slhf,
        ewss,
        nsss,
        t_f,
        q_f,
        ps_f,
        zm_f,
        surface_constants={"pbl_height_m": 1500.0, "charnock": 0.025},
    )
    flux_def = fp_physics.diagnose_monin_obukhov_from_fluxes(
        sshf,
        slhf,
        ewss,
        nsss,
        t_f,
        q_f,
        ps_f,
        zm_f,
    )
    flux_sc_ovr = fp_physics.diagnose_monin_obukhov_from_fluxes(
        sshf,
        slhf,
        ewss,
        nsss,
        t_f,
        q_f,
        ps_f,
        zm_f,
        pbl_height_m=1000.0,
        charnock=0.018,
        surface_constants={"pbl_height_m": 1500.0, "charnock": 0.025},
    )
    np.testing.assert_allclose(flux_cfg_inh["w_star"], flux_sc_inh["w_star"])
    np.testing.assert_allclose(flux_cfg_inh["z0m"], flux_sc_inh["z0m"])
    assert not np.allclose(flux_cfg_inh["w_star"], flux_def["w_star"])
    assert not np.allclose(flux_cfg_inh["z0m"], flux_def["z0m"])
    np.testing.assert_allclose(flux_sc_ovr["w_star"], flux_def["w_star"])
    np.testing.assert_allclose(flux_sc_ovr["z0m"], flux_def["z0m"])

    cp = 1004.709
    g = 9.80665
    u_p = np.full((2,), 6.0, dtype=np.float64)
    v_p = np.full((2,), 1.5, dtype=np.float64)
    q_p = np.full((2,), 0.008, dtype=np.float64)
    geom_p = np.full((2,), 10.0 * g, dtype=np.float64)
    cpts_p = np.full((2,), cp * 292.0, dtype=np.float64)
    cptgz_p = np.full((2,), cp * 289.0 + 10.0 * g, dtype=np.float64)
    qsa_p = np.full((2,), 0.012, dtype=np.float64)
    z0_p = np.full((2,), 1.0e-4, dtype=np.float64)
    buom_p = np.full((2,), 0.003, dtype=np.float64)

    with pytest.raises(ValueError, match="pbl_height_m"):
        fp_physics.diagnose_monin_obukhov_from_profile(
            u_p,
            v_p,
            t_f,
            q_p,
            ps_f,
            geom_p,
            cptgz_p,
            cpts_p,
            qsa_p,
            z0_p,
            z0_p,
            z0_p,
            buom_p,
            pbl_height_m=1000.0,
            config=fp_physics.MoninObukhovProfileConfig(pbl_height_m=1500.0),
        )

    prof_cfg_inh = fp_physics.diagnose_monin_obukhov_from_profile(
        u_p,
        v_p,
        t_f,
        q_p,
        ps_f,
        geom_p,
        cptgz_p,
        cpts_p,
        qsa_p,
        z0_p,
        z0_p,
        z0_p,
        buom_p,
        config=fp_physics.MoninObukhovProfileConfig(pbl_height_m=1500.0),
    )
    prof_sc_inh = fp_physics.diagnose_monin_obukhov_from_profile(
        u_p,
        v_p,
        t_f,
        q_p,
        ps_f,
        geom_p,
        cptgz_p,
        cpts_p,
        qsa_p,
        z0_p,
        z0_p,
        z0_p,
        buom_p,
        surface_constants={"pbl_height_m": 1500.0},
    )
    prof_def = fp_physics.diagnose_monin_obukhov_from_profile(
        u_p,
        v_p,
        t_f,
        q_p,
        ps_f,
        geom_p,
        cptgz_p,
        cpts_p,
        qsa_p,
        z0_p,
        z0_p,
        z0_p,
        buom_p,
    )
    prof_sc_ovr = fp_physics.diagnose_monin_obukhov_from_profile(
        u_p,
        v_p,
        t_f,
        q_p,
        ps_f,
        geom_p,
        cptgz_p,
        cpts_p,
        qsa_p,
        z0_p,
        z0_p,
        z0_p,
        buom_p,
        pbl_height_m=1000.0,
        surface_constants={"pbl_height_m": 1500.0},
    )
    np.testing.assert_allclose(prof_cfg_inh["u_star"], prof_sc_inh["u_star"])
    np.testing.assert_allclose(prof_cfg_inh["w_star"], prof_sc_inh["w_star"])
    assert not np.allclose(prof_cfg_inh["w_star"], prof_def["w_star"])
    np.testing.assert_allclose(prof_sc_ovr["u_star"], prof_def["u_star"])
    np.testing.assert_allclose(prof_sc_ovr["w_star"], prof_def["w_star"])

    # 2. Multi-slab budget + PlannerPolicy spy forwarding across direct & .fp accessors
    spy_calls: list[tuple[int, int, Any, Any]] = []
    orig_resolve = dispatch_mod.resolve_slab_chunk_size

    def _spy_resolve(n_units: int, cols_per_unit: int, itemsize: int, **kw: Any) -> int:
        k = orig_resolve(n_units, cols_per_unit, itemsize, **kw)
        spy_calls.append((n_units, k, kw.get("budget"), kw.get("policy")))
        return k

    monkeypatch.setattr(dispatch_mod, "resolve_slab_chunk_size", _spy_resolve)

    n_rows, n_cols = 32, 4
    tight_budget = fullpos.ResourceBudget(max_mem=64)
    tight_policy = fullpos.PlannerPolicy(
        slab_min_levels=2,
        slab_max_levels=8,
        slab_min_chunk_bytes=64,
        slab_target_bytes=128,
    )

    u_star_32 = np.linspace(0.2, 0.9, n_rows * n_cols, dtype=np.float64).reshape(
        n_rows, n_cols
    )
    ref_sea = fp_physics.diagnose_sea_roughness(u_star_32)
    spy_calls.clear()
    slab_sea = fp_physics.diagnose_sea_roughness(
        u_star_32, budget=tight_budget, policy=tight_policy
    )
    assert len(spy_calls) == 1
    assert spy_calls[0][0] == n_rows and 1 <= spy_calls[0][1] < n_rows
    assert spy_calls[0][2] is tight_budget and spy_calls[0][3] is tight_policy
    for a, b in zip(slab_sea, ref_sea, strict=True):
        np.testing.assert_allclose(a, b)

    # .fp DataArray & Dataset accessors with budget, policy, and keep_attrs=False
    dims = ("lat", "lon")

    def _da(val: float | np.ndarray) -> xr.DataArray:
        arr = (
            np.full((n_rows, n_cols), val, dtype=np.float64)
            if np.isscalar(val)
            else val
        )
        return xr.DataArray(arr, dims=dims, attrs={"seed": "keep"})

    flux_ref = fp_physics.diagnose_monin_obukhov_from_fluxes(
        *[
            _da(x).values
            for x in (-50.0, -120.0, -0.08, -0.03, 290.0, 0.010, 101325.0, 10.0)
        ]
    )
    spy_calls.clear()
    flux_acc = _da(-50.0).fp.diagnose_monin_obukhov_from_fluxes(
        _da(-120.0),
        _da(-0.08),
        _da(-0.03),
        _da(290.0),
        _da(0.010),
        _da(101325.0),
        _da(10.0),
        budget=tight_budget,
        policy=tight_policy,
        keep_attrs=False,
    )
    assert spy_calls[-1][1] < n_rows
    assert spy_calls[-1][2] is tight_budget and spy_calls[-1][3] is tight_policy
    assert flux_acc.attrs == {} and flux_acc["z0m"].attrs == {}
    np.testing.assert_allclose(flux_acc["w_star"].values, flux_ref["w_star"])

    # Ocean skin temperature accessor & direct function
    sst_32 = np.full((n_rows, n_cols), 298.0, dtype=np.float64)
    oskin_args = (350.0, -60.0, -50.0, -120.0, -0.08, -0.03, 5.0, 1.5, 298.1, 298.0)
    oskin_ref = fp_physics.diagnose_ocean_skin_temperature(
        *[np.full_like(sst_32, val) for val in oskin_args]
    )
    spy_calls.clear()
    oskin_acc = _da(oskin_args[0]).fp.diagnose_ocean_skin_temperature(
        *[_da(val) for val in oskin_args[1:]],
        budget=tight_budget,
        policy=tight_policy,
    )
    assert spy_calls[-1][1] < n_rows
    assert spy_calls[-1][2] is tight_budget and spy_calls[-1][3] is tight_policy
    np.testing.assert_allclose(oskin_acc["t_skin"].values, oskin_ref["t_skin"])

    # Screen level accessor with budget, policy, keep_attrs
    zeta_32 = np.full((n_rows, n_cols), -0.1, dtype=np.float64)
    scr_ref = fp_physics.diagnose_screen_level(
        np.full_like(sst_32, 5.0),
        np.full_like(sst_32, 1.0),
        np.full_like(sst_32, 0.008),
        np.full_like(sst_32, 10.0 * g),
        np.full_like(sst_32, cp * 290.0),
        np.full_like(sst_32, cp * 289.0 + 10.0 * g),
        np.full_like(sst_32, 101325.0),
        np.full_like(sst_32, 1.0e-4),
        zeta_32,
        np.full_like(sst_32, 1.0e-4),
        np.full_like(sst_32, 1.0e-4),
        np.full_like(sst_32, 1.0e-4),
        zeta_32,
        np.full_like(sst_32, 0.011),
    )
    spy_calls.clear()
    scr_acc = _da(5.0).fp.diagnose_screen_level(
        _da(1.0),
        _da(0.008),
        _da(10.0 * g),
        _da(cp * 290.0),
        _da(cp * 289.0 + 10.0 * g),
        _da(101325.0),
        _da(1.0e-4),
        _da(zeta_32),
        _da(1.0e-4),
        _da(1.0e-4),
        _da(1.0e-4),
        _da(zeta_32),
        _da(0.011),
        budget=tight_budget,
        policy=tight_policy,
        keep_attrs=False,
    )
    assert spy_calls[-1][1] < n_rows
    assert spy_calls[-1][2] is tight_budget and spy_calls[-1][3] is tight_policy
    assert scr_acc.attrs == {} and scr_acc["t2m"].attrs == {}
    np.testing.assert_allclose(scr_acc["t2m"].values, scr_ref["t2m"])

    # Profile .fp accessor with explicit pbl_height_m=None inheriting surface_constants
    prof_ref_32 = fp_physics.diagnose_monin_obukhov_from_profile(
        np.full_like(sst_32, 6.0),
        np.full_like(sst_32, 1.5),
        np.full_like(sst_32, 290.0),
        np.full_like(sst_32, 0.008),
        np.full_like(sst_32, 101325.0),
        np.full_like(sst_32, 10.0 * g),
        np.full_like(sst_32, cp * 289.0 + 10.0 * g),
        np.full_like(sst_32, cp * 292.0),
        np.full_like(sst_32, 0.012),
        np.full_like(sst_32, 1.0e-4),
        np.full_like(sst_32, 1.0e-4),
        np.full_like(sst_32, 1.0e-4),
        np.full_like(sst_32, 0.003),
        surface_constants={"pbl_height_m": 1500.0},
    )
    spy_calls.clear()
    prof_acc_32 = _da(6.0).fp.diagnose_monin_obukhov_from_profile(
        _da(1.5),
        _da(290.0),
        _da(0.008),
        _da(101325.0),
        _da(10.0 * g),
        _da(cp * 289.0 + 10.0 * g),
        _da(cp * 292.0),
        _da(0.012),
        _da(1.0e-4),
        _da(1.0e-4),
        _da(1.0e-4),
        _da(0.003),
        surface_constants={"pbl_height_m": 1500.0},
        budget=tight_budget,
        policy=tight_policy,
    )
    assert spy_calls[-1][1] < n_rows
    assert spy_calls[-1][2] is tight_budget and spy_calls[-1][3] is tight_policy
    np.testing.assert_allclose(prof_acc_32["u_star"].values, prof_ref_32["u_star"])
    np.testing.assert_allclose(prof_acc_32["w_star"].values, prof_ref_32["w_star"])

    # Dataset .fp accessor with budget, policy, and keep_attrs=False
    flux_ds = xr.Dataset(
        {
            "sshf": _da(-50.0),
            "slhf": _da(-120.0),
            "ewss": _da(-0.08),
            "nsss": _da(-0.03),
            "t": _da(290.0),
            "q": _da(0.010),
            "ps": _da(101325.0),
            "z_m": _da(10.0),
        }
    )
    spy_calls.clear()
    flux_ds_out = flux_ds.fp.diagnose_monin_obukhov_from_fluxes(
        budget=tight_budget,
        policy=tight_policy,
        keep_attrs=False,
    )
    assert spy_calls[-1][1] < n_rows
    assert spy_calls[-1][2] is tight_budget and spy_calls[-1][3] is tight_policy
    assert flux_ds_out["z0m"].attrs == {}
    np.testing.assert_allclose(flux_ds_out["w_star"].values, flux_ref["w_star"])
