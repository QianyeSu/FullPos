"""Tests for ``fullpos.physics`` PBL, inversion, EDR, ducting, and TOFD diagnostics."""

from __future__ import annotations

import importlib.util
import pathlib
import subprocess
import sys
from typing import Any

import numpy as np
import pytest
import xarray as xr

import fullpos
import fullpos._physics.moist_thermo as mt_mod
import fullpos._physics.pbl as pbl_mod
import fullpos._resource_budget as rb_mod
import fullpos.physics as fp_physics
import fullpos.xarray_accessor as xa
from fullpos._resource_budget import resource_budget
from fullpos._xarray_compat import is_dask_xarray

sys.dont_write_bytecode = True

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent

PBL_PUBLIC_EXPORTS: tuple[str, ...] = (
    "PblConstants",
    "diagnose_cat_ellrod",
    "diagnose_convective_velocity_scale",
    "diagnose_eis",
    "diagnose_inversion_strength",
    "diagnose_layer_richardson",
    "diagnose_pbl_height",
    "diagnose_refractivity_ducting",
    "diagnose_tofd",
    "diagnose_turbulence_edr",
)


def _has_pbl_native() -> bool:
    try:
        import fullpos._fullpos_rs as rs
    except ImportError:
        return False
    return (
        hasattr(rs, "PblConstants")
        and hasattr(rs, "StreamingPblHeightAccumulator")
        and hasattr(rs, "physics_diagnose_pbl_height")
        and hasattr(rs, "physics_diagnose_tofd")
    )


def test_pbl_lazy_import_and_exports() -> None:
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
        "fullpos._physics.pbl",
    }}
    & set(sys.modules)
)
assert not blocked, f"Unexpected eager imports on import fullpos.physics: {{blocked}}"

expected = {PBL_PUBLIC_EXPORTS!r}
for sym in expected:
    assert sym in phys.__all__
    assert sym in dir(phys)

fn1 = phys.diagnose_pbl_height
fn2 = phys.diagnose_tofd
assert callable(fn1) and callable(fn2)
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


def test_pbl_argument_validation_contracts() -> None:
    arr3 = np.ones((4, 3), dtype=np.float64)
    arr2 = np.ones((3,), dtype=np.float64)

    with pytest.raises(ValueError, match="khfl and kqfl"):
        fp_physics.diagnose_pbl_height(arr3, arr3, arr3, arr3, arr3, khfl=arr2)
    with pytest.raises(ValueError, match="khfl and kqfl"):
        fp_physics.diagnose_pbl_height(arr3, arr3, arr3, arr3, arr3, kqfl=arr2)

    with pytest.raises(TypeError, match="non-negative integer"):
        fp_physics.diagnose_inversion_strength(arr3, arr3, arr3, arr3, k_upper=True)
    with pytest.raises(ValueError, match=">= 0"):
        fp_physics.diagnose_inversion_strength(arr3, arr3, arr3, arr3, k_mid=-1)

    with pytest.raises(ValueError, match="khfl, kqfl, and blh"):
        fp_physics.diagnose_layer_richardson(
            arr3, arr3, arr3, arr3, arr3, khfl=arr2, blh=arr2
        )

    with pytest.raises(TypeError, match="non-negative integer"):
        fp_physics.diagnose_turbulence_edr(
            arr3, arr3, arr3, arr3, arr3, arr3, arr3, k_top=False
        )
    with pytest.raises(ValueError, match=">= 0"):
        fp_physics.diagnose_turbulence_edr(
            arr3, arr3, arr3, arr3, arr3, arr3, arr3, k_top=-2
        )
    with pytest.raises(ValueError, match="convective GWD"):
        fp_physics.diagnose_turbulence_edr(
            arr3, arr3, arr3, arr3, arr3, arr3, arr3, k_launch=2
        )

    with pytest.raises(ValueError, match="dtdx and dtdy"):
        fp_physics.diagnose_cat_ellrod(
            arr3, arr3, arr3, arr3, arr3, arr3, arr3, arr3, arr3, dtdx=arr3
        )

    ds = xr.Dataset({"u": (("level", "col"), arr3)})
    with pytest.raises(TypeError, match="Dataset"):
        fp_physics.diagnose_pbl_height(ds, arr3, arr3, arr3, arr3)
    with pytest.raises(TypeError, match="Dataset"):
        fp_physics.diagnose_tofd(ds, arr3, arr3, arr2)


def _install_mock_pbl_native(
    monkeypatch: pytest.MonkeyPatch,
    *,
    stream_log: list[tuple[str, int, int]] | None = None,
    conv_pbl_log: list[Any] | None = None,
) -> None:
    if not _has_pbl_native():
        monkeypatch.setattr(rb_mod, "_set_rust_scoped_threads", lambda _n: None)
    orig_load_native = pbl_mod.load_native_fn
    monkeypatch.setattr(xa, "_FN_CACHE", {})
    monkeypatch.setattr(pbl_mod, "coerce_constants", lambda c: None)
    monkeypatch.setattr(pbl_mod, "coerce_pbl_constants", lambda c: None)
    monkeypatch.setattr(pbl_mod, "coerce_moist_constants", lambda c: None)
    monkeypatch.setattr(mt_mod, "coerce_constants", lambda c: None)

    class _FakeAccBase:
        direction = "bottom_up"

        def __init__(
            self, nlev: int, ncol: int, dtype: str = "float64", **_kw: Any
        ) -> None:
            self.nlev = int(nlev)
            self.ncol = int(ncol)
            self.dt = np.dtype(dtype)
            self.chunks_seen: list[tuple[int, int]] = []

        def estimate_memory_bytes(self, chunk_levels: int) -> dict[str, int]:
            return {
                "state_bytes": self.ncol * 32,
                "per_level_input_bytes": self.ncol * 4 * self.dt.itemsize,
                "per_chunk_input_bytes": self.ncol
                * 4
                * chunk_levels
                * self.dt.itemsize,
                "tile_scratch_bytes": 4096,
                "peak_bytes": self.ncol * 64,
                "ncol": self.ncol,
                "nlev": self.nlev,
                "chunk_levels": int(chunk_levels),
            }

        def reset(self) -> None:
            self.chunks_seen.clear()

    class _FakePblHeightAcc(_FakeAccBase):
        def __init__(
            self,
            nlev: int,
            ncol: int,
            *,
            khfl: Any = None,
            kqfl: Any = None,
            dtype: str = "float64",
            **_kw: Any,
        ) -> None:
            super().__init__(nlev, ncol, dtype=dtype)
            self.has_flux = khfl is not None and kqfl is not None
            self.sum_u = np.zeros(self.ncol, dtype=self.dt)

        def feed_chunk(
            self,
            u: np.ndarray,
            v: np.ndarray,
            t: np.ndarray,
            q: np.ndarray,
            geom: np.ndarray,
            ks: int,
            ke: int,
        ) -> bool:
            assert u.shape == (ke - ks, self.ncol)
            assert (
                v.shape == u.shape
                and t.shape == u.shape
                and q.shape == u.shape
                and geom.shape == u.shape
            )
            self.sum_u = self.sum_u + np.sum(u, axis=0).astype(self.dt)
            if stream_log is not None:
                stream_log.append(("pbl", ks, ke))
            return False

        def finalize(self, consume: bool = False) -> dict[str, np.ndarray]:
            del consume
            out = {"blh": (self.sum_u + self.dt.type(100.0)).astype(self.dt)}
            if self.has_flux:
                out["w_star"] = np.full(self.ncol, 1.25, dtype=self.dt)
            return out

    class _FakeInvAcc(_FakeAccBase):
        def feed_chunk(
            self,
            t: np.ndarray,
            q: np.ndarray,
            p: np.ndarray,
            geom: np.ndarray,
            ks: int,
            ke: int,
        ) -> bool:
            assert t.shape == (ke - ks, self.ncol)
            if stream_log is not None:
                stream_log.append(("inv", ks, ke))
            return False

        def finalize(self, consume: bool = False) -> dict[str, np.ndarray]:
            del consume
            out = {
                k: np.full(self.ncol, idx + 1.0, dtype=self.dt)
                for idx, k in enumerate(pbl_mod._INVERSION_FIELDS)
                if k != "is_stratocumulus"
            }
            out["is_stratocumulus"] = np.array(
                [i % 2 == 0 for i in range(self.ncol)], dtype=np.bool_
            )
            return out

    class _FakeDuctAcc(_FakeAccBase):
        def feed_chunk(
            self,
            t: np.ndarray,
            q: np.ndarray,
            p: np.ndarray,
            geom: np.ndarray,
            ks: int,
            ke: int,
        ) -> bool:
            assert t.shape == (ke - ks, self.ncol)
            if stream_log is not None:
                stream_log.append(("duct", ks, ke))
            return False

        def finalize(self, consume: bool = False) -> dict[str, np.ndarray]:
            del consume
            return {
                k: np.full(self.ncol, idx + 0.5, dtype=self.dt)
                for idx, k in enumerate(pbl_mod._DUCTING_2D_FIELDS)
            }

    def _fake_load(name: str) -> Any:
        if name == "StreamingPblHeightAccumulator":
            return _FakePblHeightAcc
        if name == "StreamingInversionAccumulator":
            return _FakeInvAcc
        if name == "StreamingDuctingAccumulator":
            return _FakeDuctAcc
        if name == "physics_diagnose_eis":

            def _eis(
                t_sfc: np.ndarray, *args: Any, **kwargs: Any
            ) -> dict[str, np.ndarray]:
                del args, kwargs
                dt = t_sfc.dtype
                return {
                    "eis": np.full_like(t_sfc, 6.0, dtype=dt),
                    "lts": np.full_like(t_sfc, 18.0, dtype=dt),
                    "lcl_m": np.full_like(t_sfc, 500.0, dtype=dt),
                    "gamma_m_850": np.full_like(t_sfc, 0.004, dtype=dt),
                    "is_stratocumulus": np.ones(t_sfc.shape, dtype=np.bool_),
                }

            return _eis
        if name == "physics_diagnose_convective_velocity_scale":

            def _conv(
                khfl: np.ndarray, *args: Any, **kwargs: Any
            ) -> dict[str, np.ndarray]:
                del args
                if conv_pbl_log is not None:
                    conv_pbl_log.append(kwargs.get("pbl_constants"))
                return {
                    "khvfl": (khfl * khfl.dtype.type(1.5)).astype(khfl.dtype),
                    "w_star": np.full_like(khfl, 2.0),
                }

            return _conv
        if name == "physics_diagnose_layer_richardson":

            def _ri(u: np.ndarray, *args: Any, **kwargs: Any) -> np.ndarray:
                del args, kwargs
                out = (u * u.dtype.type(0.25)).astype(u.dtype)
                out[-1, :] = 0.0
                return out

            return _ri
        if name == "physics_diagnose_turbulence_edr":

            def _edr(
                u: np.ndarray,
                *args: Any,
                k_top: int = 0,
                paph: np.ndarray | None = None,
                **kwargs: Any,
            ) -> dict[str, np.ndarray]:
                del args, kwargs
                if paph is not None:
                    assert paph.shape == (u.shape[0] + 1, u.shape[1])
                cat = np.zeros_like(u)
                cat[k_top:, :] = u[k_top:, :] * u.dtype.type(0.01)
                mwt = np.full_like(u, 0.05 if paph is not None else 0.0)
                return {"edr_cat": cat, "edr_mwt": mwt}

            return _edr
        if name == "physics_diagnose_cat_ellrod":

            def _ellrod(
                u: np.ndarray,
                *args: Any,
                dtdx: Any = None,
                dtdy: Any = None,
                **kwargs: Any,
            ) -> dict[str, np.ndarray]:
                del args, kwargs
                out = {
                    "shear": np.full_like(u, 0.01),
                    "deformation": np.full_like(u, 1e-4),
                    "ellrod1": np.full_like(u, 1e-6),
                    "edr_ellrod": np.full_like(u, 0.12),
                }
                if dtdx is not None and dtdy is not None:
                    out["f3d"] = np.full_like(u, 2e-9)
                    out["edr_mwt"] = np.full_like(u, 0.08)
                return out

            return _ellrod
        if name == "physics_diagnose_refractivity_ducting":

            def _duct(
                t: np.ndarray,
                *args: Any,
                return_refractivity: bool = False,
                **kwargs: Any,
            ) -> dict[str, np.ndarray]:
                del args, kwargs
                ncol = t.shape[1]
                out = {
                    k: np.full((ncol,), idx + 0.5, dtype=t.dtype)
                    for idx, k in enumerate(pbl_mod._DUCTING_2D_FIELDS)
                }
                if return_refractivity:
                    out["refractivity"] = np.full_like(t, 300.0)
                return out

            return _duct
        if name == "physics_diagnose_tofd":

            def _tofd(
                u: np.ndarray,
                v: np.ndarray,
                geom: np.ndarray,
                sigflt: np.ndarray,
                **kwargs: Any,
            ) -> np.ndarray:
                del v, geom, kwargs
                assert sigflt.shape == (u.shape[1],)
                return (u * sigflt[None, :]).astype(u.dtype)

            return _tofd
        if name in ("pack_vertical_to_2d", "unpack_2d_to_vertical"):
            return orig_load_native(name)
        raise AssertionError(f"unexpected native fn {name!r}")

    monkeypatch.setattr(pbl_mod, "load_native_fn", _fake_load)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_pbl_mocked_streaming_layouts_and_dtypes(
    monkeypatch: pytest.MonkeyPatch, dtype: Any
) -> None:
    stream_log: list[tuple[str, int, int]] = []
    _install_mock_pbl_native(monkeypatch, stream_log=stream_log)
    fullpos.register_xarray_accessor()

    # Non-default vertical axis (time, level, lat, lon) with chunks along level & lat.
    shape = (2, 6, 3, 4)
    u_arr = np.ones(shape, dtype=dtype)
    v_arr = np.ones(shape, dtype=dtype)
    t_arr = np.full(shape, 285.0, dtype=dtype)
    q_arr = np.full(shape, 0.008, dtype=dtype)
    p_arr = np.full(shape, 85000.0, dtype=dtype)
    geom_arr = np.full(shape, 5000.0, dtype=dtype)
    khfl_arr = np.full((2, 3, 4), -0.1, dtype=dtype)
    kqfl_arr = np.full((2, 3, 4), -1e-5, dtype=dtype)

    u_da = xr.DataArray(
        u_arr,
        dims=("time", "level", "lat", "lon"),
        coords={
            "time": [0, 1],
            "level": np.arange(6),
            "lat": [10.0, 20.0, 30.0],
            "lon": [0.0, 1.0, 2.0, 3.0],
        },
        attrs={"history": "seed"},
    )
    v_da = xr.DataArray(v_arr, dims=u_da.dims, coords=u_da.coords)
    t_da = xr.DataArray(t_arr, dims=u_da.dims, coords=u_da.coords)
    q_da = xr.DataArray(q_arr, dims=u_da.dims, coords=u_da.coords)
    p_da = xr.DataArray(p_arr, dims=u_da.dims, coords=u_da.coords)
    geom_da = xr.DataArray(geom_arr, dims=u_da.dims, coords=u_da.coords)

    blh_da = u_da.fp.diagnose_pbl_height(
        v_da,
        t_da,
        q_da,
        geom_da,
        chunks={"level": 2, "lat": 2},
        auto_stream=True,
        num_threads=1,
    )
    assert isinstance(blh_da, xr.DataArray)
    assert blh_da.dims == ("time", "lat", "lon")
    assert blh_da.dtype == np.dtype(dtype)
    assert blh_da.attrs["units"] == "m"
    np.testing.assert_allclose(blh_da.values, np.full((2, 3, 4), 106.0, dtype=dtype))
    # Bottom-up order: [4, 6), [2, 4), [0, 2)
    pbl_ranges = [(ks, ke) for tag, ks, ke in stream_log if tag == "pbl"]
    assert pbl_ranges[:3] == [(4, 6), (2, 4), (0, 2)]

    pbl_dict = fp_physics.diagnose_pbl_height(
        u_arr,
        v_arr,
        t_arr,
        q_arr,
        geom_arr,
        khfl=khfl_arr,
        kqfl=kqfl_arr,
        axis=1,
        chunks=3,
    )
    assert set(pbl_dict) == {"blh", "w_star"}
    assert pbl_dict["blh"].shape == (2, 3, 4)
    assert pbl_dict["w_star"].dtype == np.dtype(dtype)

    inv_res = t_da.fp.diagnose_inversion_strength(
        q_da, p_da, geom_da, chunks={"level": 3}
    )
    assert set(inv_res) == set(pbl_mod._INVERSION_FIELDS)
    assert inv_res["is_stratocumulus"].dtype == np.bool_
    assert inv_res["eis"].dtype == np.dtype(dtype)
    assert inv_res["eis"].dims == ("time", "lat", "lon")

    duct_stream = t_da.fp.diagnose_refractivity_ducting(
        q_da, p_da, geom_da, return_refractivity=False, chunks={"level": 2}
    )
    assert set(duct_stream) == set(pbl_mod._DUCTING_2D_FIELDS)
    assert duct_stream["dndz_min"].dims == ("time", "lat", "lon")

    duct_full = t_da.fp.diagnose_refractivity_ducting(
        q_da, p_da, geom_da, return_refractivity=True
    )
    assert set(duct_full) == {*pbl_mod._DUCTING_2D_FIELDS, "refractivity"}
    assert duct_full["refractivity"].dims == u_da.dims
    assert duct_full["refractivity"].shape == shape


def test_pbl_mocked_pointwise_3d_dataset_and_dask(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    conv_pbl_log: list[Any] = []
    _install_mock_pbl_native(monkeypatch, conv_pbl_log=conv_pbl_log)
    fullpos.register_xarray_accessor()

    # Check __slots__ preserved on accessors
    sfc = xr.DataArray(np.full((4, 4), 290.0, dtype=np.float32), dims=("y", "x"))
    assert xa.FullposDataArrayAccessor.__slots__ == ("_obj",)
    assert not hasattr(sfc.fp, "__dict__")

    eis_res = sfc.fp.diagnose_eis(
        sfc * 0.0 + 0.01,
        sfc * 0.0 + 101325.0,
        sfc - 15.0,
        sfc * 0.0 + 70000.0,
        sfc * 0.0 + 30000.0,
    )
    assert set(eis_res) == set(pbl_mod._EIS_FIELDS)
    assert eis_res["is_stratocumulus"].dtype == np.bool_
    assert eis_res["eis"].dtype == np.float32
    assert bool(eis_res["is_stratocumulus"].all())

    if importlib.util.find_spec("dask") is not None:
        sfc_lazy = sfc.chunk({"y": 2, "x": 2})
        eis_lazy = fp_physics.diagnose_eis(
            sfc_lazy,
            sfc_lazy * 0.0 + 0.01,
            sfc_lazy * 0.0 + 101325.0,
            sfc_lazy - 15.0,
            sfc_lazy * 0.0 + 70000.0,
            sfc_lazy * 0.0 + 30000.0,
        )
        assert is_dask_xarray(eis_lazy["eis"])
        assert is_dask_xarray(eis_lazy["is_stratocumulus"])
        assert eis_lazy["is_stratocumulus"].dtype == np.bool_
        assert eis_lazy["eis"].dtype == np.float32
        assert eis_lazy["is_stratocumulus"].compute().dtype == np.bool_

    nlev, ny, nx = 5, 3, 2
    u_da = xr.DataArray(
        np.full((ny, nx, nlev), 8.0, dtype=np.float32), dims=("y", "x", "level")
    )
    v_da = xr.DataArray(
        np.full((ny, nx, nlev), 2.0, dtype=np.float32), dims=("y", "x", "level")
    )
    t_da = xr.DataArray(
        np.full((ny, nx, nlev), 280.0, dtype=np.float32), dims=("y", "x", "level")
    )
    q_da = xr.DataArray(
        np.full((ny, nx, nlev), 0.006, dtype=np.float32), dims=("y", "x", "level")
    )
    p_da = xr.DataArray(
        np.full((ny, nx, nlev), 70000.0, dtype=np.float32), dims=("y", "x", "level")
    )
    geom_da = xr.DataArray(
        np.full((ny, nx, nlev), 10000.0, dtype=np.float32), dims=("y", "x", "level")
    )
    sig2d = xr.DataArray(np.full((ny, nx), 50.0, dtype=np.float32), dims=("y", "x"))
    sig3d = xr.DataArray(
        np.full((ny, nx, nlev), 50.0, dtype=np.float32), dims=("y", "x", "level")
    )

    tofd_2d = u_da.fp.diagnose_tofd(v_da, geom_da, sig2d)
    tofd_3d = u_da.fp.diagnose_tofd(v_da, geom_da, sig3d)
    assert tofd_2d.dtype == np.float32 and tofd_2d.dims == u_da.dims
    np.testing.assert_allclose(
        tofd_2d.values, np.full((ny, nx, nlev), 400.0, dtype=np.float32)
    )
    np.testing.assert_allclose(tofd_2d.values, tofd_3d.values)

    ri_only = u_da.fp.diagnose_layer_richardson(v_da, t_da, q_da, geom_da)
    assert isinstance(ri_only, xr.DataArray)
    assert np.all(ri_only.isel(level=-1).values == 0.0)

    khfl_2d = xr.DataArray(np.full((ny, nx), -0.1, dtype=np.float32), dims=("y", "x"))
    kqfl_2d = xr.DataArray(np.full((ny, nx), -1e-5, dtype=np.float32), dims=("y", "x"))
    blh_2d = xr.DataArray(np.full((ny, nx), 900.0, dtype=np.float32), dims=("y", "x"))
    ri_full = u_da.fp.diagnose_layer_richardson(
        v_da, t_da, q_da, geom_da, khfl=khfl_2d, kqfl=kqfl_2d, blh=blh_2d
    )
    assert set(ri_full) == {"pri", "khvfl", "w_star"}

    paph_da = xr.DataArray(
        np.full((ny, nx, nlev + 1), 50000.0, dtype=np.float32),
        dims=("y", "x", "half_level"),
    )
    ktype_da = xr.DataArray(np.ones((ny, nx), dtype=np.int32), dims=("y", "x"))
    with resource_budget(max_mem=64):
        edr_res = u_da.fp.diagnose_turbulence_edr(
            v_da,
            u_da,
            v_da,
            u_da,
            v_da,
            u_da,
            k_top=1,
            k_type=ktype_da,
            k_launch=3,
            k_heat_top=1,
            k_heat_bot=3,
            tend_t=t_da * 1e-4,
            paph=paph_da,
            chunks={"y": 2},
        )
    assert set(edr_res) == {"edr_cat", "edr_mwt"}
    assert edr_res["edr_cat"].dtype == np.float32
    assert np.all(edr_res["edr_cat"].isel(level=0).values == 0.0)

    ds = xr.Dataset(
        {
            "u": u_da,
            "v": v_da,
            "t": t_da,
            "q": q_da,
            "p": p_da,
            "geom": geom_da,
            "dudx": u_da,
            "dvdx": v_da,
            "vor": u_da,
            "div": v_da,
            "dtdx": t_da,
            "dtdy": t_da,
            "sigflt": sig2d,
            "tend_udif": u_da,
            "tend_vdif": v_da,
            "tenogw_u": u_da,
            "tenogw_v": v_da,
            "disscu": u_da,
            "khfl": khfl_2d,
            "kqfl": kqfl_2d,
            "blh": blh_2d,
        }
    )
    assert xa.FullposDatasetAccessor.__slots__ == ("_obj",)
    assert not hasattr(ds.fp, "__dict__")
    assert isinstance(ds.fp.diagnose_pbl_height(), xr.DataArray)
    assert set(ds.fp.diagnose_pbl_height(khfl="khfl", kqfl="kqfl")) == {"blh", "w_star"}
    assert set(ds.fp.diagnose_cat_ellrod(dtdx="dtdx", dtdy="dtdy")) == {
        "shear",
        "deformation",
        "ellrod1",
        "edr_ellrod",
        "f3d",
        "edr_mwt",
    }
    assert set(
        ds.fp.diagnose_convective_velocity_scale(
            t_bot=t_da.isel(level=-1), q_bot=q_da.isel(level=-1)
        )
    ) == {"khvfl", "w_star"}
    assert set(ds.fp.diagnose_turbulence_edr()) == {"edr_cat", "edr_mwt"}
    assert set(ds.fp.diagnose_inversion_strength()) == set(pbl_mod._INVERSION_FIELDS)
    assert set(ds.fp.diagnose_refractivity_ducting()) == set(pbl_mod._DUCTING_2D_FIELDS)
    assert isinstance(ds.fp.diagnose_tofd(), xr.DataArray)

    from types import SimpleNamespace

    # Verify end-to-end pbl_constants forwarding on convective velocity scale & layer Richardson
    sentinel_pbl = SimpleNamespace(
        is_default=False,
        overrides=lambda: {"ri_crit": 0.3, "inversion_search_max_z_m": 1000.0},
    )
    monkeypatch.setattr(pbl_mod, "coerce_pbl_constants", lambda val: val)
    conv_pbl_log.clear()
    fp_physics.diagnose_convective_velocity_scale(
        khfl_2d,
        kqfl_2d,
        t_da.isel(level=-1),
        q_da.isel(level=-1),
        blh_2d,
        pbl_constants=sentinel_pbl,
    )
    khfl_2d.fp.diagnose_convective_velocity_scale(
        kqfl_2d,
        t_da.isel(level=-1),
        q_da.isel(level=-1),
        blh_2d,
        pbl_constants=sentinel_pbl,
    )
    ds.fp.diagnose_convective_velocity_scale(
        t_bot=t_da.isel(level=-1), q_bot=q_da.isel(level=-1), pbl_constants=sentinel_pbl
    )
    u_da.fp.diagnose_layer_richardson(
        v_da,
        t_da,
        q_da,
        geom_da,
        khfl=khfl_2d,
        kqfl=kqfl_2d,
        blh=blh_2d,
        pbl_constants=sentinel_pbl,
    )
    assert conv_pbl_log == [sentinel_pbl, sentinel_pbl, sentinel_pbl, sentinel_pbl]


@pytest.mark.skipif(
    not _has_pbl_native(),
    reason="compiled fullpos._fullpos_rs PBL bindings not available",
)
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_native_pbl_end_to_end(dtype: Any) -> None:
    import pickle

    pc_def = fp_physics.PblConstants()
    assert pc_def.is_default is True
    assert pc_def.inversion_search_max_z_m == 3000.0
    assert pc_def.overrides() == {}
    pc_alt = fp_physics.PblConstants(
        ri_crit=0.3, eis_sc_threshold_k=4.5, inversion_search_max_z_m=1000.0
    )
    assert pc_alt.is_default is False
    assert pc_alt.inversion_search_max_z_m == 1000.0
    assert pc_alt.overrides() == {
        "ri_crit": 0.3,
        "eis_sc_threshold_k": 4.5,
        "inversion_search_max_z_m": 1000.0,
    }
    assert (
        pc_def.replace(
            ri_crit=0.3, eis_sc_threshold_k=4.5, inversion_search_max_z_m=1000.0
        )
        == pc_alt
    )
    assert pickle.loads(pickle.dumps(pc_alt)) == pc_alt

    z_m = np.array([3500.0, 2000.0, 1000.0, 500.0, 200.0, 20.0], dtype=dtype)
    nlev, ncol = z_m.size, 2
    geom = np.repeat(z_m[:, None] * 9.80665, ncol, axis=1).astype(dtype)
    u = np.repeat(np.linspace(12.0, 4.0, nlev)[:, None], ncol, axis=1).astype(dtype)
    v = np.repeat(np.linspace(4.0, 1.0, nlev)[:, None], ncol, axis=1).astype(dtype)
    t = np.repeat((292.0 - 0.0065 * z_m)[:, None], ncol, axis=1).astype(dtype)
    q = np.repeat((0.012 * np.exp(-z_m / 3000.0))[:, None], ncol, axis=1).astype(dtype)
    p = np.repeat((101325.0 * np.exp(-z_m / 8400.0))[:, None], ncol, axis=1).astype(
        dtype
    )
    khfl = np.array([-0.15, 0.02], dtype=dtype)
    kqfl = np.array([-4e-5, 0.0], dtype=dtype)

    blh = fp_physics.diagnose_pbl_height(u, v, t, q, geom, axis=0)
    assert blh.dtype == np.dtype(dtype) and blh.shape == (ncol,)
    pbl_flux = fp_physics.diagnose_pbl_height(
        u, v, t, q, geom, khfl=khfl, kqfl=kqfl, axis=0, chunks=2
    )
    np.testing.assert_allclose(pbl_flux["blh"], blh, rtol=1e-6)
    assert pbl_flux["w_star"][0] > 0.0 and pbl_flux["w_star"][1] == 0.0

    inv = fp_physics.diagnose_inversion_strength(t, q, p, geom, axis=0, chunks=3)
    assert inv["is_stratocumulus"].dtype == np.bool_
    assert inv["eis"].dtype == np.dtype(dtype)
    inv_capped = fp_physics.diagnose_inversion_strength(
        t, q, p, geom, axis=0, pbl_constants={"inversion_search_max_z_m": 1000.0}
    )
    assert inv_capped["inversion_base_m"].dtype == np.dtype(dtype)

    conv_res = fp_physics.diagnose_convective_velocity_scale(
        khfl, kqfl, t[-1], q[-1], blh, pbl_constants=pc_alt
    )
    assert conv_res["khvfl"].dtype == np.dtype(dtype)
    assert conv_res["w_star"][0] > 0.0 and conv_res["w_star"][1] == 0.0

    eis = fp_physics.diagnose_eis(
        t[-1],
        q[-1],
        p[-1],
        t[1],
        p[1],
        geom[1],
    )
    assert eis["is_stratocumulus"].dtype == np.bool_
    assert eis["eis"].dtype == np.dtype(dtype)

    ri = fp_physics.diagnose_layer_richardson(u, v, t, q, geom, axis=0)
    assert ri.shape == (nlev, ncol) and np.all(ri[-1] == 0.0)

    duct_s = fp_physics.diagnose_refractivity_ducting(
        t, q, p, geom, return_refractivity=False, axis=0, chunks=2
    )
    duct_f = fp_physics.diagnose_refractivity_ducting(
        t, q, p, geom, return_refractivity=True, axis=0
    )
    np.testing.assert_allclose(duct_s["dndz_min"], duct_f["dndz_min"], rtol=1e-6)
    assert duct_f["refractivity"].shape == (nlev, ncol)

    sigflt = np.array([50.0, 120.0], dtype=dtype)
    tofd = fp_physics.diagnose_tofd(u, v, geom, sigflt, axis=0)
    assert tofd.shape == (nlev, ncol) and tofd.dtype == np.dtype(dtype)
    assert np.all(tofd >= 0.0)


@pytest.mark.skipif(
    not _has_pbl_native(),
    reason="compiled fullpos._fullpos_rs PBL bindings not available",
)
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_ducting_forced_streaming_elevated_duct_parity_418(dtype: Any) -> None:
    dt = np.dtype(dtype)
    rtol = 1e-5 if dt == np.float32 else 1e-12
    atol = 1e-5 if dt == np.float32 else 1e-12
    g = 9.80665
    z = np.array([2000.0, 1400.0, 1000.0, 600.0, 50.0], dtype=dt)
    p = np.array(
        [
            [80_000.0, 80_000.0],
            [86_000.0, 86_000.0],
            [90_000.0, 90_000.0],
            [94_500.0, 94_500.0],
            [100_500.0, 100_500.0],
        ],
        dtype=dt,
    )
    t = np.array(
        [
            [276.0, 276.0],
            [281.0, 281.0],
            [287.0, 284.0],
            [285.0, 287.5],
            [289.0, 292.0],
        ],
        dtype=dt,
    )
    q = np.array(
        [
            [0.002, 0.006],
            [0.0025, 0.007],
            [0.002, 0.008],
            [0.015, 0.009],
            [0.010, 0.010],
        ],
        dtype=dt,
    )
    geom = np.repeat((z * dt.type(g))[:, None], 2, axis=1).astype(dt)

    mono = fp_physics.diagnose_refractivity_ducting(
        t, q, p, geom, return_refractivity=False, axis=0, auto_stream=False
    )
    assert mono["duct_base_height"][0] > 0.0

    for chunk_sz in (1, 2, 3):
        streamed = fp_physics.diagnose_refractivity_ducting(
            t,
            q,
            p,
            geom,
            return_refractivity=False,
            axis=0,
            chunks=chunk_sz,
            auto_stream=True,
        )
        for key in mono:
            np.testing.assert_allclose(
                streamed[key], mono[key], rtol=rtol, atol=atol, equal_nan=True
            )

    # Tight ResourceBudget forcing chunk_levels == 1 must preserve elevated duct_base_height
    with resource_budget(max_mem=1):
        budget_out = fp_physics.diagnose_refractivity_ducting(
            t, q, p, geom, return_refractivity=False, axis=0, auto_stream=True
        )
    for key in mono:
        np.testing.assert_allclose(
            budget_out[key], mono[key], rtol=rtol, atol=atol, equal_nan=True
        )


@pytest.mark.skipif(
    not _has_pbl_native(),
    reason="compiled fullpos._fullpos_rs PBL bindings not available",
)
def test_cat_ellrod_partial_orog_and_pbl_bottom_up_rejected() -> None:
    nlev, ncol = 4, 2
    g = 9.80665
    arr = np.ones((nlev, ncol), dtype=np.float64)
    z = np.array([2000.0, 1200.0, 500.0, 20.0])[:, None] * np.ones((1, ncol))
    geom_td = z * g
    p_td = np.array([75_000.0, 85_000.0, 92_000.0, 100_000.0])[:, None] * np.ones(
        (1, ncol)
    )

    # Partial (orog, orog_std, uv_low) rejected
    with pytest.raises(ValueError, match="orog, orog_std, and uv_low"):
        fp_physics.diagnose_cat_ellrod(
            arr,
            arr,
            arr * 280.0,
            p_td,
            geom_td,
            arr,
            arr,
            arr,
            arr,
            dtdx=arr,
            dtdy=arr,
            orog=np.full(ncol, 500.0),
            axis=0,
        )

    # Bottom-up inverted profiles rejected on both monolithic & streamed paths
    geom_bu = geom_td[::-1].copy()
    p_bu = p_td[::-1].copy()
    for kw in ({"auto_stream": False}, {"chunks": 1, "auto_stream": True}):
        with pytest.raises(ValueError, match="top-down"):
            fp_physics.diagnose_pbl_height(
                arr, arr, arr * 285.0, arr * 0.005, geom_bu, axis=0, **kw
            )
        with pytest.raises(ValueError, match="top-down"):
            fp_physics.diagnose_inversion_strength(
                arr * 285.0, arr * 0.005, p_bu, geom_bu, axis=0, **kw
            )
        with pytest.raises(ValueError, match="top-down"):
            fp_physics.diagnose_refractivity_ducting(
                arr * 285.0, arr * 0.005, p_bu, geom_bu, axis=0, **kw
            )


@pytest.mark.skipif(
    not _has_pbl_native(),
    reason="compiled fullpos._fullpos_rs PBL bindings not available",
)
def test_streaming_ducting_partial_finalize_and_early_exit_guards() -> None:
    """StreamingDuctingAccumulator rejects empty or partial finalize unless all columns complete."""
    import fullpos._fullpos_rs as rs

    nlev, ncol = 4, 1
    g = 9.80665
    t = np.array([[265.0], [282.0], [286.0], [280.0]], dtype=np.float64)
    q = np.array([[0.001], [0.001], [0.002], [0.018]], dtype=np.float64)
    p = np.array([[75_000.0], [90_000.0], [95_000.0], [100_000.0]], dtype=np.float64)
    geom = np.array(
        [[2500.0 * g], [1000.0 * g], [500.0 * g], [50.0 * g]], dtype=np.float64
    )

    acc = rs.StreamingDuctingAccumulator(nlev, ncol)
    with pytest.raises(ValueError, match="before full column ingestion"):
        acc.finalize()

    done = acc.feed_chunk(t[2:4], q[2:4], p[2:4], geom[2:4], 2, 4)
    assert done is False
    with pytest.raises(ValueError, match="before full column ingestion"):
        acc.finalize()
    with pytest.raises(ValueError, match="before full column ingestion"):
        acc.finalize(consume=True)

    acc.feed_chunk(t[0:2], q[0:2], p[0:2], geom[0:2], 0, 2)
    out = acc.finalize(consume=True)
    assert float(out["trapping_base_height"][0]) <= float(out["trapping_top_height"][0])
    with pytest.raises(RuntimeError, match="consumed"):
        acc.finalize()

    # Early exit when all columns close their trapping layer succeeds before k == 0
    acc_early = rs.StreamingDuctingAccumulator(nlev, ncol)
    assert acc_early.feed_chunk(t[1:4], q[1:4], p[1:4], geom[1:4], 1, 4) is True
    early_out = acc_early.finalize()
    assert float(early_out["trapping_base_height"][0]) <= float(
        early_out["trapping_top_height"][0]
    )
