"""Unit and native integration tests for clouds/fog/visibility and aerosol diagnostics."""

from __future__ import annotations

import json
import os
import pathlib
import pickle
import subprocess
import sys
from types import SimpleNamespace
from typing import Any

sys.dont_write_bytecode = True

import numpy as np
import pytest

import fullpos._physics as _phys_pkg
import fullpos._physics.aerosol as aero_mod
import fullpos._physics.clouds_fog as cf_mod
import fullpos.native as native_mod
import fullpos.physics as fp_physics
import fullpos.xarray_accessor as xa


def _has_clouds_fog_aerosol_native() -> bool:
    try:
        native_mod.load_native_fn("physics_diagnose_cloud_cover")
        native_mod.load_native_fn("physics_diagnose_aerosol_optics_550nm")
        native_mod.load_native_fn("CloudFogConstants")
        native_mod.load_native_fn("AerosolConstants")
    except Exception:
        return False
    return True


def _synthetic_clouds_aerosol_column(dtype: Any = np.float64) -> dict[str, Any]:
    nlev, ncol = 6, 3
    z_m = np.array([9000.0, 5000.0, 2500.0, 1200.0, 400.0, 50.0], dtype=dtype)
    p = np.repeat((101325.0 * np.exp(-z_m / 8400.0))[:, None], ncol, axis=1).astype(
        dtype
    )
    p_half = np.zeros((nlev + 1, ncol), dtype=dtype)
    p_half[0, :] = dtype(1000.0)
    p_half[1:-1, :] = dtype(0.5) * (p[:-1, :] + p[1:, :])
    p_half[-1, :] = dtype(101325.0)
    dp = np.diff(p_half, axis=0).astype(dtype)
    dz = np.empty((nlev, ncol), dtype=dtype)
    dz[:-1, :] = (z_m[:-1] - z_m[1:])[:, None]
    dz[-1, :] = dtype(100.0)
    geom = np.repeat((z_m * 9.80665)[:, None], ncol, axis=1).astype(dtype)
    t = np.repeat(
        np.array([230.0, 258.0, 272.0, 281.0, 285.0, 287.0], dtype=dtype)[:, None],
        ncol,
        axis=1,
    )
    q = np.repeat(
        np.array([1e-4, 1.5e-3, 4e-3, 7e-3, 9.5e-3, 1.05e-2], dtype=dtype)[:, None],
        ncol,
        axis=1,
    )
    cc = np.array(
        [
            [0.6, 0.0, 0.2],
            [0.2, 0.5, 0.1],
            [0.4, 0.7, 0.0],
            [0.8, 0.1, 0.3],
            [0.9, 0.0, 0.8],
            [0.95, 0.0, 0.6],
        ],
        dtype=dtype,
    )
    ql = np.array(
        [
            [0.0, 0.0, 0.0],
            [1e-5, 2e-5, 0.0],
            [8e-5, 1e-4, 0.0],
            [2e-4, 0.0, 5e-5],
            [3e-4, 0.0, 2e-4],
            [4e-4, 0.0, 1e-4],
        ],
        dtype=dtype,
    )
    qi = np.array(
        [
            [5e-5, 0.0, 1e-5],
            [2e-5, 4e-5, 0.0],
            [1e-5, 3e-5, 0.0],
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
        ],
        dtype=dtype,
    )
    qr = np.zeros_like(ql)
    qr[-1, 2] = dtype(5e-5)
    qs = np.zeros_like(qi)
    qs[1, 1] = dtype(3e-5)
    rh = np.repeat(
        np.array([0.55, 0.65, 0.75, 0.85, 0.92, 0.97], dtype=dtype)[:, None],
        ncol,
        axis=1,
    )
    return {
        "nlev": nlev,
        "ncol": ncol,
        "p": p,
        "p_half": p_half,
        "dp": dp,
        "dz": dz,
        "geom": geom,
        "t": t,
        "q": q,
        "cc": cc,
        "ql": ql,
        "qi": qi,
        "qr": qr,
        "qs": qs,
        "rh": rh,
        "lat_rad": np.array([-0.6, 0.0, 0.9], dtype=dtype),
        "sst": np.array([284.0, 290.0, 294.0], dtype=dtype),
        "aer_ext_sfc": np.full((ncol,), 2e-5, dtype=dtype),
        "eis": np.array([6.0, 2.0, 5.0], dtype=dtype),
    }


def test_clouds_fog_aerosol_lazy_facade_and_exports_without_heavy_imports() -> None:
    expected = {
        "AERO_SPECIES_NAMES",
        "AerosolConstants",
        "CLOUD_OVERLAP_SCHEMES",
        "CamsHygroscopicExtinction",
        "CloudFogConstants",
        "DECORR_LAT_MODES",
        "DUST_EMISSION_SCHEMES",
        "NUM_AERO_SPECIES",
        "NUM_RH_BINS",
        "PRECIP_TYPE_CODES",
        "RRHTAB",
        "RSSDENS_RHTAB",
        "RSSGROWTH_RHTAB",
        "SEA_FOG_REGIME_CODES",
        "SEA_SALT_SCHEMES",
        "VISIBILITY_ALGORITHMS",
        "VISIBILITY_REGIME_CODES",
        "VisibilityThresholds",
        "diagnose_aerosol_lidar_532nm",
        "diagnose_aerosol_optics_550nm",
        "diagnose_cloud_base_and_levels",
        "diagnose_cloud_cover",
        "diagnose_dust_emission_potential",
        "diagnose_precip_type",
        "diagnose_sea_fog",
        "diagnose_sea_salt_emission",
        "diagnose_visibility",
        "diagnose_visibility_with_aerosol_model",
    }
    assert expected.issubset(set(fp_physics.__all__))
    assert expected.issubset(set(_phys_pkg.__all__))
    assert {"aerosol", "clouds_fog"}.issubset(_phys_pkg._LAZY_SUBMODULES)

    repo_src = pathlib.Path(__file__).resolve().parent.parent / "src"
    code = (
        "import json, sys\n"
        f"sys.path.insert(0, {str(repo_src)!r})\n"
        "import fullpos.physics as p\n"
        "mods = {m: (m in sys.modules) for m in "
        "('numpy', 'xarray', 'dask', 'fullpos._fullpos_rs', "
        "'fullpos._physics.clouds_fog', 'fullpos._physics.aerosol')}\n"
        "print(json.dumps({'mods': mods, 'dir_has_cc': 'diagnose_cloud_cover' in dir(p), "
        "'dir_has_aod': 'diagnose_aerosol_optics_550nm' in dir(p)}))\n"
    )
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    proc = subprocess.run(
        [sys.executable, "-B", "-c", code],
        capture_output=True,
        text=True,
        check=True,
        env=env,
    )
    payload = json.loads(proc.stdout)
    assert all(not loaded for loaded in payload["mods"].values()), payload["mods"]
    assert payload["dir_has_cc"] and payload["dir_has_aod"]

    assert aero_mod.NUM_RH_BINS == 12
    assert aero_mod.NUM_AERO_SPECIES == 11
    assert len(aero_mod.AERO_SPECIES_NAMES) == 11
    assert len(aero_mod.RRHTAB) == 12
    assert len(aero_mod.RSSGROWTH_RHTAB) == 12
    assert len(aero_mod.RSSDENS_RHTAB) == 12
    assert cf_mod.CLOUD_OVERLAP_SCHEMES == (
        "maximum_random",
        "maximum",
        "random",
        "generalized_exponential",
    )
    assert cf_mod.DECORR_LAT_MODES == ("constant", "linear_lat", "cosine_sq_lat")
    assert cf_mod.VISIBILITY_ALGORITHMS == ("obs_fit", "ifs_rad")
    assert aero_mod.SEA_SALT_SCHEMES == (
        "gong",
        "grythe2014",
        "albert2016",
        "tactic",
        "tactic_nosst",
    )
    assert aero_mod.DUST_EMISSION_SCHEMES == ("cy49r1", "tactic")


def test_clouds_fog_aerosol_validation_errors_without_native() -> None:
    p_half = np.ones((4, 2), dtype=np.float32)
    cc = np.zeros((3, 2), dtype=np.float32)
    arr2d = np.zeros((2, 2), dtype=np.float32)
    arr3d = np.ones((3, 2), dtype=np.float32)

    with pytest.raises(ValueError, match="unknown scheme"):
        fp_physics.diagnose_cloud_cover(p_half, cc, scheme="bogus")
    with pytest.raises(ValueError, match="unknown decorr_lat_mode"):
        fp_physics.diagnose_cloud_cover(p_half, cc, decorr_lat_mode="bogus")
    with pytest.raises(ValueError, match="unknown algorithm"):
        fp_physics.diagnose_visibility(
            arr3d, arr3d, arr3d, arr3d, arr3d, arr3d, algorithm="bogus"
        )
    with pytest.raises(ValueError, match="unknown algorithm"):
        fp_physics.diagnose_sea_fog(
            arr3d,
            arr3d,
            arr3d,
            arr3d,
            arr3d,
            arr3d,
            arr3d,
            arr3d,
            arr3d,
            algorithm="bogus",
        )
    with pytest.raises(ValueError, match="unknown scheme"):
        fp_physics.diagnose_sea_salt_emission(
            arr2d, arr2d, arr2d, arr2d, arr2d, arr2d, scheme="bogus"
        )
    with pytest.raises(ValueError, match="unknown scheme"):
        fp_physics.diagnose_dust_emission_potential(
            arr2d, arr2d, arr2d, arr2d, arr2d, arr2d, arr2d, arr2d, scheme="bogus"
        )

    with pytest.raises(ValueError, match="specify at most one of p_half or dp"):
        fp_physics.diagnose_sea_fog(
            arr3d,
            arr3d,
            arr3d,
            arr3d,
            arr3d,
            arr3d,
            arr3d,
            arr3d,
            arr3d,
            p_half=p_half,
            dp=arr3d,
        )

    with pytest.raises(ValueError, match="species sequence|11"):
        fp_physics.diagnose_aerosol_optics_550nm(
            arr3d, arr3d, arr3d, arr3d, species=[arr3d, arr3d]
        )
    with pytest.raises(ValueError, match="cannot pass both|ss1|species"):
        fp_physics.diagnose_aerosol_optics_550nm(
            arr3d, arr3d, arr3d, arr3d, species={"ss1": arr3d}, ss1=arr3d
        )


def test_clouds_fog_aerosol_mocked_dispatch_xarray_dask_and_streaming(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    xr = pytest.importorskip("xarray")
    da_mod = pytest.importorskip("dask.array")
    from fullpos._resource_budget import resource_budget

    stream_log: list[tuple[str, int, int]] = []
    forwarded_cf: list[Any] = []
    forwarded_aero: list[Any] = []

    class _FakeAccBase:
        def __init__(
            self, nlev: int, ncol: int, *, dtype: Any = None, **kwargs: Any
        ) -> None:
            del kwargs
            self.nlev = nlev
            self.ncol = ncol
            self.dt = np.dtype(dtype or np.float64)

        def estimate_memory_bytes(self, chunk_levels: int) -> dict[str, int]:
            del chunk_levels
            return {
                "state_bytes": self.ncol * self.dt.itemsize * 8,
                "tile_scratch_bytes": self.ncol * self.dt.itemsize * 8,
                "nlev": self.nlev,
                "per_level_input_bytes": self.ncol * self.dt.itemsize * 8,
            }

        def reset(self) -> None:
            return None

    class _FakeCcAcc(_FakeAccBase):
        direction = "top_down"

        def __init__(
            self,
            nlev: int,
            ncol: int,
            p_sfc: np.ndarray,
            *,
            cloud_fog_constants: Any = None,
            dtype: Any = None,
            **kwargs: Any,
        ) -> None:
            del p_sfc, kwargs
            super().__init__(nlev, ncol, dtype=dtype)
            forwarded_cf.append(cloud_fog_constants)
            self.max_cc = np.zeros(ncol, dtype=self.dt)

        def feed_chunk(
            self,
            p_half_top: np.ndarray,
            cc: np.ndarray,
            ks: int,
            ke: int,
            *,
            p_mid: Any = None,
            t: Any = None,
        ) -> bool:
            del p_mid, t
            assert p_half_top.shape == (ke - ks, self.ncol)
            assert cc.shape == (ke - ks, self.ncol)
            self.max_cc = np.maximum(self.max_cc, np.max(cc, axis=0).astype(self.dt))
            stream_log.append(("cc", ks, ke))
            return False

        def finalize(self, consume: bool = False) -> dict[str, np.ndarray]:
            del consume
            return {
                "tcc": self.max_cc,
                "hcc": self.max_cc * self.dt.type(0.3),
                "mcc": self.max_cc * self.dt.type(0.5),
                "lcc": self.max_cc * self.dt.type(0.8),
            }

    class _FakeCbAcc(_FakeAccBase):
        direction = "bottom_up"

        def feed_chunk(
            self,
            p: np.ndarray,
            t: np.ndarray,
            q: np.ndarray,
            ql: np.ndarray,
            qi: np.ndarray,
            cc: np.ndarray,
            geom: np.ndarray,
            ks: int,
            ke: int,
        ) -> bool:
            assert p.shape == (ke - ks, self.ncol)
            assert t.shape == q.shape == ql.shape == qi.shape == cc.shape == geom.shape
            stream_log.append(("cbase", ks, ke))
            return False

        def finalize(self, consume: bool = False) -> dict[str, np.ndarray]:
            del consume
            return {
                k: np.full(self.ncol, (idx + 1) * 200.0, dtype=self.dt)
                for idx, k in enumerate(cf_mod._CLOUD_BASE_FIELDS)
            }

    class _FakeSeaFogAcc(_FakeAccBase):
        direction = "bottom_up"

        def feed_chunk(
            self,
            t: np.ndarray,
            q: np.ndarray,
            p: np.ndarray,
            geom: np.ndarray,
            ql: np.ndarray,
            qi: np.ndarray,
            qr: np.ndarray,
            qs: np.ndarray,
            cc: np.ndarray,
            ks: int,
            ke: int,
            *,
            dp: Any = None,
        ) -> bool:
            del dp
            assert t.shape == (ke - ks, self.ncol)
            assert (
                q.shape
                == p.shape
                == geom.shape
                == ql.shape
                == qi.shape
                == qr.shape
                == qs.shape
                == cc.shape
            )
            stream_log.append(("seafog", ks, ke))
            return False

        def finalize(self, consume: bool = False) -> dict[str, np.ndarray]:
            del consume
            out: dict[str, np.ndarray] = {
                k: np.full(self.ncol, idx + 1.0, dtype=self.dt)
                for idx, k in enumerate(cf_mod._SEA_FOG_FIELDS)
                if k != "sea_fog_regime"
            }
            out["sea_fog_regime"] = np.full(self.ncol, 2, dtype=np.uint8)
            return out

    def _fake_load(name: str) -> Any:
        if name == "StreamingCloudCoverAccumulator":
            return _FakeCcAcc
        if name == "StreamingCloudBaseLevelsAccumulator":
            return _FakeCbAcc
        if name == "StreamingSeaFogAccumulator":
            return _FakeSeaFogAcc
        if name == "physics_diagnose_precip_type":

            def _ptype(
                fplcl: np.ndarray, *args: Any, **kwargs: Any
            ) -> dict[str, np.ndarray]:
                del args, kwargs
                return {
                    "precip_type": np.full(fplcl.shape, 3, dtype=np.uint8),
                    "freezing_rain_flux": (fplcl * fplcl.dtype.type(0.5)).astype(
                        fplcl.dtype
                    ),
                }

            return _ptype
        if name == "physics_diagnose_visibility":

            def _vis(p: np.ndarray, *args: Any, **kwargs: Any) -> dict[str, np.ndarray]:
                del args, kwargs
                dt = p.dtype
                return {
                    "vis_all": np.full_like(p, 1200.0, dtype=dt),
                    "vis_aer": np.full_like(p, 25000.0, dtype=dt),
                    "vis_cld": np.full_like(p, 1300.0, dtype=dt),
                    "ext_hydrometeor": np.full_like(p, 3e-3, dtype=dt),
                    "ext_rayleigh": np.full_like(p, 1.1e-5, dtype=dt),
                    "vis_regime": np.full(p.shape, 2, dtype=np.uint8),
                }

            return _vis
        if name == "physics_diagnose_visibility_with_aerosol_model":

            def _vis_aero(
                p: np.ndarray, *args: Any, **kwargs: Any
            ) -> dict[str, np.ndarray]:
                del args, kwargs
                dt = p.dtype
                return {
                    "vis_all": np.full_like(p, 900.0, dtype=dt),
                    "vis_aer": np.full_like(p, 8000.0, dtype=dt),
                    "vis_cld": np.full_like(p, 1100.0, dtype=dt),
                    "ext_hydrometeor": np.full_like(p, 3.5e-3, dtype=dt),
                    "ext_rayleigh": np.full_like(p, 1.1e-5, dtype=dt),
                    "vis_regime": np.full(p.shape, 2, dtype=np.uint8),
                }

            return _vis_aero
        if name == "physics_diagnose_sea_salt_emission":

            def _ss(
                wind10: np.ndarray, *args: Any, **kwargs: Any
            ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
                del args
                forwarded_aero.append(kwargs.get("aerosol_constants"))
                dt = wind10.dtype
                return (
                    np.full_like(wind10, 1e-12, dtype=dt),
                    np.full_like(wind10, 2e-12, dtype=dt),
                    np.full_like(wind10, 3e-12, dtype=dt),
                )

            return _ss
        if name == "physics_diagnose_dust_emission_potential":

            def _dust(
                u_star: np.ndarray, *args: Any, **kwargs: Any
            ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
                del args, kwargs
                dt = u_star.dtype
                return (
                    np.full_like(u_star, 4e-10, dtype=dt),
                    np.full_like(u_star, 5e-10, dtype=dt),
                    np.full_like(u_star, 6e-10, dtype=dt),
                )

            return _dust
        if name == "physics_diagnose_aerosol_optics_550nm":

            def _opt(p: np.ndarray, *args: Any, **kwargs: Any) -> dict[str, np.ndarray]:
                del args
                forwarded_aero.append(kwargs.get("aerosol_constants"))
                dt = p.dtype
                return {
                    "extinction_m1": np.full_like(p, 1e-4, dtype=dt),
                    "aod_550": np.full_like(p, 0.02, dtype=dt),
                    "ssa_550": np.full_like(p, 0.91, dtype=dt),
                    "asymmetry_550": np.full_like(p, 0.72, dtype=dt),
                    "total_aod_550": np.full((p.shape[1],), 0.08, dtype=dt),
                }

            return _opt
        if name == "physics_diagnose_aerosol_lidar_532nm":

            def _lid(p: np.ndarray, *args: Any, **kwargs: Any) -> dict[str, np.ndarray]:
                del args, kwargs
                dt = p.dtype
                return {
                    "backscatter_mol": np.full_like(p, 1.5e-6, dtype=dt),
                    "backscatter_aer": np.full_like(p, 3.0e-6, dtype=dt),
                    "attenuated_surface": np.full_like(p, 2.5e-6, dtype=dt),
                    "attenuated_satellite": np.full_like(p, 2.0e-6, dtype=dt),
                }

            return _lid
        raise AssertionError(f"unexpected native call: {name}")

    def _fake_coerce(val: Any) -> Any:
        if val is None or hasattr(val, "is_default"):
            return val
        if isinstance(val, dict):
            return SimpleNamespace(
                is_default=not bool(val), overrides=lambda v=dict(val): v
            )
        return val

    monkeypatch.setattr(cf_mod, "load_native_fn", _fake_load)
    monkeypatch.setattr(aero_mod, "load_native_fn", _fake_load)
    monkeypatch.setattr(cf_mod, "coerce_constants", _fake_coerce)
    monkeypatch.setattr(cf_mod, "coerce_moist_constants", _fake_coerce)
    monkeypatch.setattr(cf_mod, "coerce_cloud_fog_constants", _fake_coerce)
    monkeypatch.setattr(aero_mod, "coerce_constants", _fake_coerce)
    monkeypatch.setattr(aero_mod, "coerce_moist_constants", _fake_coerce)
    monkeypatch.setattr(aero_mod, "coerce_aerosol_constants", _fake_coerce)

    nlev, ny, nx = 4, 2, 3
    da3 = lambda v, name="level": xr.DataArray(
        np.full((nlev, ny, nx), v, dtype=np.float32),
        dims=(name, "y", "x"),
        coords={"y": [0.0, 1.0], "x": [10.0, 20.0, 30.0]},
    )
    p_half_da = xr.DataArray(
        np.linspace(1000.0, 101325.0, nlev + 1, dtype=np.float32)[:, None, None]
        * np.ones((1, ny, nx), dtype=np.float32),
        dims=("half_level", "y", "x"),
        coords={"y": [0.0, 1.0], "x": [10.0, 20.0, 30.0]},
    )
    cc_da = da3(0.75)
    p_da = da3(85000.0)
    dp_da = da3(10000.0)
    dz_da = da3(800.0)
    t_da = da3(282.0)
    q_da = da3(0.008)
    ql_da = da3(1e-4)
    qi_da = da3(1e-5)
    qr_da = da3(0.0)
    qs_da = da3(0.0)
    geom_da = da3(5000.0)
    rh_da = da3(0.85)
    da2 = lambda v: xr.DataArray(
        np.full((ny, nx), v, dtype=np.float32),
        dims=("y", "x"),
        coords={"y": [0.0, 1.0], "x": [10.0, 20.0, 30.0]},
    )
    sfc_da = da2(1.0)
    aero3d = da3(1e-8)

    # Check slots invariants on accessors
    assert xa.FullposDataArrayAccessor.__slots__ == ("_obj",)
    assert xa.FullposDatasetAccessor.__slots__ == ("_obj",)
    assert not hasattr(p_da.fp, "__dict__")

    # 1) Cloud cover streaming via .fp DataArray + Dataset parity
    cc_res = p_half_da.fp.diagnose_cloud_cover(
        cc_da, chunks=2, cloud_fog_constants={"rdecorr_cf_km": 2.5}
    )
    assert set(cc_res) == {"tcc", "hcc", "mcc", "lcc"}
    assert cc_res["tcc"].dims == ("y", "x") and cc_res["tcc"].dtype == np.float32
    assert [entry for entry in stream_log if entry[0] == "cc"] == [
        ("cc", 0, 2),
        ("cc", 2, 4),
    ]
    assert forwarded_cf[0].overrides() == {"rdecorr_cf_km": 2.5}

    # 2) Cloud base streaming
    cb_res = p_da.fp.diagnose_cloud_base_and_levels(
        t_da, q_da, ql_da, qi_da, cc_da, geom_da, chunks=2
    )
    assert set(cb_res) == set(cf_mod._CLOUD_BASE_FIELDS)
    assert [entry for entry in stream_log if entry[0] == "cbase"] == [
        ("cbase", 2, 4),
        ("cbase", 0, 2),
    ]

    # 3) Sea fog streaming (bottom-up)
    sf_res = t_da.fp.diagnose_sea_fog(
        q_da,
        p_da,
        geom_da,
        ql_da,
        qi_da,
        qr_da,
        qs_da,
        cc_da,
        p_half=p_half_da,
        chunks=2,
    )
    assert sf_res["sea_fog_regime"].dtype == np.uint8
    assert np.all(sf_res["sea_fog_regime"].values == 2)
    assert [entry for entry in stream_log if entry[0] == "seafog"] == [
        ("seafog", 2, 4),
        ("seafog", 0, 2),
    ]

    # 4) Precip type & visibility preserve u8 codes through lazy dask execution
    pt_res = sfc_da.fp.diagnose_precip_type(
        sfc_da, sfc_da, sfc_da, sfc_da, da2(275.0), chunks={"y": 1}
    )
    assert pt_res["precip_type"].dtype == np.uint8
    assert pt_res["freezing_rain_flux"].dtype == np.float32
    assert np.all(pt_res["precip_type"].values == 3)

    dask_p = p_da.chunk({"y": 1})
    vis_lazy = dask_p.fp.diagnose_visibility(
        t_da.chunk({"y": 1}),
        ql_da.chunk({"y": 1}),
        qi_da.chunk({"y": 1}),
        qr_da.chunk({"y": 1}),
        qs_da.chunk({"y": 1}),
        chunks={"y": 1},
    )
    assert isinstance(vis_lazy["vis_all"].data, da_mod.Array)
    assert vis_lazy["vis_regime"].dtype == np.uint8
    assert np.all(vis_lazy["vis_regime"].compute().values == 2)

    vis_aer = p_da.fp.diagnose_visibility_with_aerosol_model(
        t_da, ql_da, qi_da, qr_da, qs_da, rh_da, aero3d
    )
    assert vis_aer["vis_regime"].dtype == np.uint8

    # 5) Sea-salt & dust return stacked 3-bin DataArrays (including TACTIC, policy, Dask lazy)
    from fullpos._resource_budget import PlannerPolicy
    from fullpos._xarray_compat import is_dask_xarray

    pol = PlannerPolicy(slab_target_bytes=1 << 20)
    ss_da = sfc_da.fp.diagnose_sea_salt_emission(
        sfc_da,
        sfc_da,
        sfc_da,
        da2(290.0),
        da2(0.8),
        scheme="tactic",
        aerosol_constants={"lake_threshold": 0.4},
        policy=pol,
    )
    assert ss_da.dims == ("bin", "y", "x")
    assert list(ss_da.coords["bin"].values) == ["ss1", "ss2", "ss3"]
    assert forwarded_aero[-1].overrides() == {"lake_threshold": 0.4}

    dd_da = sfc_da.fp.diagnose_dust_emission_potential(
        sfc_da,
        sfc_da,
        sfc_da,
        sfc_da,
        sfc_da,
        sfc_da,
        sfc_da,
        sand_frac=da2(0.7),
        lsm=da2(1.0),
        scheme="tactic",
        policy=pol,
    )
    assert dd_da.dims == ("bin", "y", "x")
    assert list(dd_da.coords["bin"].values) == ["dd1", "dd2", "dd3"]

    dd_lazy = sfc_da.chunk({"y": 1}).fp.diagnose_dust_emission_potential(
        sfc_da.chunk({"y": 1}),
        sfc_da.chunk({"y": 1}),
        sfc_da.chunk({"y": 1}),
        sfc_da.chunk({"y": 1}),
        sfc_da.chunk({"y": 1}),
        sfc_da.chunk({"y": 1}),
        sfc_da.chunk({"y": 1}),
        sand_frac=da2(0.7).chunk({"y": 1}),
        lsm=da2(1.0).chunk({"y": 1}),
        scheme="tactic",
    )
    assert is_dask_xarray(dd_lazy)
    np.testing.assert_allclose(dd_lazy.compute().values, dd_da.values, rtol=1e-6)

    # 6) Aerosol optics & lidar (mapping, sequence, explicit kwargs)
    species_map = {name: aero3d for name in aero_mod.AERO_SPECIES_NAMES}
    with resource_budget(max_mem=64):
        opt_res = p_da.fp.diagnose_aerosol_optics_550nm(
            dp_da, t_da, q_da, species=species_map, aerosol_constants={"epstau": 1e-12}
        )
    assert set(opt_res) == {
        "extinction_m1",
        "aod_550",
        "ssa_550",
        "asymmetry_550",
        "total_aod_550",
    }
    assert opt_res["total_aod_550"].dims == ("y", "x")
    assert opt_res["extinction_m1"].dims == ("level", "y", "x")
    assert forwarded_aero[-1].overrides() == {"epstau": 1e-12}

    lid_res = p_da.fp.diagnose_aerosol_lidar_532nm(
        dp_da, dz_da, t_da, rh_da, species=[aero3d] * 11
    )
    assert set(lid_res) == {
        "backscatter_mol",
        "backscatter_aer",
        "attenuated_surface",
        "attenuated_satellite",
    }

    # Verify eager multi-slab stitching matches single-slab execution
    opt_slab = p_da.fp.diagnose_aerosol_optics_550nm(
        dp_da,
        t_da,
        q_da,
        species=species_map,
        chunks={"y": 1},
        aerosol_constants={"epstau": 1e-12},
    )
    for k, arr in opt_res.items():
        np.testing.assert_allclose(opt_slab[k].values, arr.values, rtol=1e-6)

    # Verify Dask laziness preservation (zero upfront compute) for 3D column aerosol ops
    species_dask = {
        name: aero3d.chunk({"y": 1}) for name in aero_mod.AERO_SPECIES_NAMES
    }
    opt_lazy = p_da.chunk({"y": 1}).fp.diagnose_aerosol_optics_550nm(
        dp_da.chunk({"y": 1}),
        t_da.chunk({"y": 1}),
        q_da.chunk({"y": 1}),
        species=species_dask,
        aerosol_constants={"epstau": 1e-12},
    )
    for k in ("extinction_m1", "aod_550", "ssa_550", "asymmetry_550", "total_aod_550"):
        assert is_dask_xarray(opt_lazy[k])
        np.testing.assert_allclose(
            opt_lazy[k].compute().values, opt_res[k].values, rtol=1e-6
        )

    lid_lazy = p_da.chunk({"y": 1}).fp.diagnose_aerosol_lidar_532nm(
        dp_da.chunk({"y": 1}),
        dz_da.chunk({"y": 1}),
        t_da.chunk({"y": 1}),
        rh_da.chunk({"y": 1}),
        species=species_dask,
    )
    for k in (
        "backscatter_mol",
        "backscatter_aer",
        "attenuated_surface",
        "attenuated_satellite",
    ):
        assert is_dask_xarray(lid_lazy[k])
        np.testing.assert_allclose(
            lid_lazy[k].compute().values, lid_res[k].values, rtol=1e-6
        )

    # 7) Full Dataset `.fp` parity across all 10 clouds/fog & aerosol methods
    ds = xr.Dataset(
        {
            "p_half": p_half_da,
            "p": p_da,
            "dp": dp_da,
            "dz": dz_da,
            "t": t_da,
            "q": q_da,
            "ql": ql_da,
            "qi": qi_da,
            "qr": qr_da,
            "qs": qs_da,
            "cc": cc_da,
            "geom": geom_da,
            "rh": rh_da,
            "aer_mass_conc": aero3d,
            "fplcl": sfc_da,
            "fplcn": sfc_da,
            "fplsl": sfc_da,
            "fplsn": sfc_da,
            "rainfrac_toprfz": sfc_da,
            "t2m": da2(275.0),
            "wind10": sfc_da,
            "lsm": da2(0.0),
            "lake_cover": da2(0.0),
            "sea_ice": da2(0.0),
            "sst": da2(290.0),
            "rh_sfc": da2(0.8),
            "u_star": sfc_da,
            "wind_gust": sfc_da,
            "bare_soil_frac": sfc_da,
            "clay_frac": sfc_da,
            "soil_moisture": sfc_da,
            "snow_depth": da2(0.0),
            "z0m": da2(0.01),
            "rho_air": da2(1.2),
            **species_map,
        }
    )
    assert not hasattr(ds.fp, "__dict__")
    assert set(ds.fp.diagnose_cloud_cover()) == {"tcc", "hcc", "mcc", "lcc"}
    assert set(ds.fp.diagnose_cloud_base_and_levels()) == set(cf_mod._CLOUD_BASE_FIELDS)
    assert set(ds.fp.diagnose_precip_type()) == {"precip_type", "freezing_rain_flux"}
    assert set(ds.fp.diagnose_visibility()) == set(cf_mod._VISIBILITY_FIELDS)
    assert set(ds.fp.diagnose_visibility_with_aerosol_model()) == set(
        cf_mod._VISIBILITY_FIELDS
    )
    assert set(ds.fp.diagnose_sea_fog(p_half="p_half")) == set(cf_mod._SEA_FOG_FIELDS)
    assert ds.fp.diagnose_sea_salt_emission(rh="rh_sfc").dims == ("bin", "y", "x")
    assert ds.fp.diagnose_sea_salt_emission(
        rh="rh_sfc", scheme="tactic_nosst"
    ).dims == ("bin", "y", "x")
    assert ds.fp.diagnose_dust_emission_potential().dims == ("bin", "y", "x")
    assert ds.fp.diagnose_dust_emission_potential(scheme="tactic").dims == (
        "bin",
        "y",
        "x",
    )
    assert set(ds.fp.diagnose_aerosol_optics_550nm()) == set(opt_res)
    assert set(ds.fp.diagnose_aerosol_lidar_532nm()) == set(lid_res)


@pytest.mark.skipif(
    not _has_clouds_fog_aerosol_native(),
    reason="compiled clouds/fog and aerosol fullpos._fullpos_rs bindings not available",
)
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_native_clouds_fog_aerosol_end_to_end(dtype: Any) -> None:
    xr = pytest.importorskip("xarray")

    # 1) Constants & Extinction model classes
    cf_def = fp_physics.CloudFogConstants()
    assert cf_def.is_default is True
    assert cf_def.overrides() == {}
    cf_alt = fp_physics.CloudFogConstants(rdecorr_cf_km=3.0, fog_vis_m=900.0)
    assert cf_alt.is_default is False
    assert cf_alt.overrides() == {"rdecorr_cf_km": 3.0, "fog_vis_m": 900.0}
    assert cf_def.replace(rdecorr_cf_km=3.0, fog_vis_m=900.0) == cf_alt
    assert fp_physics.CloudFogConstants.from_mapping(cf_alt.to_dict()) == cf_alt
    assert pickle.loads(pickle.dumps(cf_alt)) == cf_alt

    vt = fp_physics.VisibilityThresholds(dense_fog_m=150.0, fog_m=900.0, mist_m=4500.0)
    assert vt.is_default is False
    assert vt.to_cloud_fog_constants().fog_vis_m == 900.0
    assert pickle.loads(pickle.dumps(vt)) == vt

    ac_def = fp_physics.AerosolConstants()
    assert ac_def.is_default is True and ac_def.om_hydrophobic_rh_idx == 2
    assert ac_def.ssalt_tactic_rmmd_bin1 == 0.15
    assert ac_def.dust_tactic_rcoefdust == 1.0
    ac_alt = fp_physics.AerosolConstants(
        epstau=1e-15, om_hydrophobic_rh_idx=3, dust_tactic_rcoefdust=2.0
    )
    assert ac_alt.overrides() == {
        "epstau": 1e-15,
        "om_hydrophobic_rh_idx": 3,
        "dust_tactic_rcoefdust": 2.0,
    }
    assert pickle.loads(pickle.dumps(ac_alt)) == ac_alt

    mix = fp_physics.CamsHygroscopicExtinction.cams_tropospheric_mix(ss_rh80_flag=True)
    assert len(mix.species_fractions) == 11
    assert mix.extinction_coeff(0.9, 1e-4) > mix.extinction_coeff(0.2, 1e-4)
    assert pickle.loads(pickle.dumps(mix)) == mix

    col = _synthetic_clouds_aerosol_column(dtype)
    nlev, ncol = col["nlev"], col["ncol"]

    # 2) Cloud cover schemes + decorrelation latitude modes + streaming parity
    cc_maxran = fp_physics.diagnose_cloud_cover(
        col["p_half"], col["cc"], scheme="maximum_random", axis=0
    )
    cc_stream = fp_physics.diagnose_cloud_cover(
        col["p_half"], col["cc"], scheme="maximum_random", axis=0, chunks=2
    )
    for key in ("tcc", "hcc", "mcc", "lcc"):
        assert cc_maxran[key].dtype == np.dtype(dtype)
        np.testing.assert_allclose(cc_stream[key], cc_maxran[key], rtol=1e-6, atol=1e-6)

    cc_genexp = fp_physics.diagnose_cloud_cover(
        col["p_half"],
        col["cc"],
        scheme="generalized_exponential",
        decorr_lat_mode="cosine_sq_lat",
        p_mid=col["p"],
        t=col["t"],
        lat_rad=col["lat_rad"],
        axis=0,
        chunks=3,
    )
    assert np.all((cc_genexp["tcc"] >= 0.0) & (cc_genexp["tcc"] <= 1.0))

    # Direct streaming accumulator check
    acc_cc_cls = native_mod.load_native_fn("StreamingCloudCoverAccumulator")
    acc_cc = acc_cc_cls(
        nlev,
        ncol,
        col["p_half"][-1],
        scheme="maximum_random",
        dtype=np.dtype(dtype).name,
    )
    assert acc_cc.direction == "top_down"
    assert acc_cc.estimate_memory_bytes(2)["state_bytes"] >= 0
    acc_cc.feed_chunk(col["p_half"][0:3], col["cc"][0:3], 0, 3)
    acc_cc.feed_chunk(col["p_half"][3:6], col["cc"][3:6], 3, 6)
    acc_cc_out = acc_cc.finalize(consume=True)
    np.testing.assert_allclose(acc_cc_out["tcc"], cc_maxran["tcc"], rtol=1e-6)

    # 3) Cloud base & thermodynamic levels + streaming accumulator
    cbase = fp_physics.diagnose_cloud_base_and_levels(
        col["p"],
        col["t"],
        col["q"],
        col["ql"],
        col["qi"],
        col["cc"],
        col["geom"],
        axis=0,
    )
    cbase_stream = fp_physics.diagnose_cloud_base_and_levels(
        col["p"],
        col["t"],
        col["q"],
        col["ql"],
        col["qi"],
        col["cc"],
        col["geom"],
        axis=0,
        chunks=2,
    )
    for key in cf_mod._CLOUD_BASE_FIELDS:
        assert cbase[key].dtype == np.dtype(dtype)
        np.testing.assert_allclose(cbase_stream[key], cbase[key], rtol=1e-6, atol=1e-6)

    acc_cb_cls = native_mod.load_native_fn("StreamingCloudBaseLevelsAccumulator")
    acc_cb = acc_cb_cls(nlev, ncol, dtype=np.dtype(dtype).name)
    assert acc_cb.direction == "bottom_up"
    acc_cb.feed_chunk(
        col["p"][3:6],
        col["t"][3:6],
        col["q"][3:6],
        col["ql"][3:6],
        col["qi"][3:6],
        col["cc"][3:6],
        col["geom"][3:6],
        3,
        6,
    )
    acc_cb.feed_chunk(
        col["p"][0:3],
        col["t"][0:3],
        col["q"][0:3],
        col["ql"][0:3],
        col["qi"][0:3],
        col["cc"][0:3],
        col["geom"][0:3],
        0,
        3,
    )
    np.testing.assert_allclose(
        acc_cb.finalize()["cbase_m"], cbase["cbase_m"], rtol=1e-6
    )

    # 4) Precip type (rain, snow, none)
    fplcl = np.zeros(3, dtype=dtype)
    fplcn = np.zeros(3, dtype=dtype)
    fplsl = np.array([2e-4, 0.0, 0.0], dtype=dtype)
    fplsn = np.array([0.0, 2e-4, 0.0], dtype=dtype)
    rfrac = np.array([1.0, 0.0, 0.0], dtype=dtype)
    t2m = np.array([282.0, 266.0, 275.0], dtype=dtype)
    pt = fp_physics.diagnose_precip_type(fplcl, fplcn, fplsl, fplsn, rfrac, t2m)
    assert pt["precip_type"].dtype == np.uint8
    assert tuple(int(v) for v in pt["precip_type"]) == (1, 5, 0)

    # 5) Visibility (obs_fit, ifs_rad, aerosol_model)
    vis_obs = fp_physics.diagnose_visibility(
        col["p"],
        col["t"],
        col["ql"],
        col["qi"],
        col["qr"],
        col["qs"],
        aer_ext=np.full((nlev, ncol), 1e-4, dtype=dtype),
        algorithm="obs_fit",
        cloud_fog_constants=vt,
    )
    vis_rad = fp_physics.diagnose_visibility(
        col["p"],
        col["t"],
        col["ql"],
        col["qi"],
        col["qr"],
        col["qs"],
        algorithm="ifs_rad",
    )
    assert vis_obs["vis_regime"].dtype == np.uint8
    assert vis_rad["vis_all"].dtype == np.dtype(dtype)
    assert np.all(vis_obs["vis_all"] > 0.0)

    vis_mix = fp_physics.diagnose_visibility_with_aerosol_model(
        col["p"],
        col["t"],
        col["ql"],
        col["qi"],
        col["qr"],
        col["qs"],
        col["rh"],
        np.full((nlev, ncol), 5e-5, dtype=dtype),
        aerosol_model=mix,
    )
    assert vis_mix["vis_aer"].dtype == np.dtype(dtype)
    assert np.all(vis_mix["vis_aer"] < col["t"] * 0.0 + 1.0e6)

    # 6) Coupled 4-layer marine sea fog + streaming accumulator parity
    sf = fp_physics.diagnose_sea_fog(
        col["t"],
        col["q"],
        col["p"],
        col["geom"],
        col["ql"],
        col["qi"],
        col["qr"],
        col["qs"],
        col["cc"],
        p_half=col["p_half"],
        sst=col["sst"],
        aer_ext_sfc=col["aer_ext_sfc"],
        eis=col["eis"],
        axis=0,
    )
    sf_stream = fp_physics.diagnose_sea_fog(
        col["t"],
        col["q"],
        col["p"],
        col["geom"],
        col["ql"],
        col["qi"],
        col["qr"],
        col["qs"],
        col["cc"],
        p_half=col["p_half"],
        sst=col["sst"],
        aer_ext_sfc=col["aer_ext_sfc"],
        eis=col["eis"],
        axis=0,
        chunks=2,
    )
    assert sf["sea_fog_regime"].dtype == np.uint8
    for key in cf_mod._SEA_FOG_FIELDS:
        if key == "sea_fog_regime":
            np.testing.assert_array_equal(sf_stream[key], sf[key])
        else:
            np.testing.assert_allclose(sf_stream[key], sf[key], rtol=1e-6, atol=1e-6)

    acc_sf_cls = native_mod.load_native_fn("StreamingSeaFogAccumulator")
    acc_sf = acc_sf_cls(
        nlev,
        ncol,
        sst=col["sst"],
        aer_ext_sfc=col["aer_ext_sfc"],
        eis=col["eis"],
        dtype=np.dtype(dtype).name,
    )
    assert acc_sf.direction == "bottom_up"
    acc_sf.feed_chunk(
        col["t"][3:6],
        col["q"][3:6],
        col["p"][3:6],
        col["geom"][3:6],
        col["ql"][3:6],
        col["qi"][3:6],
        col["qr"][3:6],
        col["qs"][3:6],
        col["cc"][3:6],
        3,
        6,
        dp=col["dp"][3:6],
    )
    acc_sf.feed_chunk(
        col["t"][0:3],
        col["q"][0:3],
        col["p"][0:3],
        col["geom"][0:3],
        col["ql"][0:3],
        col["qi"][0:3],
        col["qr"][0:3],
        col["qs"][0:3],
        col["cc"][0:3],
        0,
        3,
        dp=col["dp"][0:3],
    )
    np.testing.assert_allclose(
        acc_sf.finalize()["vis_all_sfc"], sf["vis_all_sfc"], rtol=1e-6
    )

    # 7) Sea-salt & dust emissions (f32/f64 + schemes)
    wind10 = np.array([12.0, 10.0], dtype=dtype)
    lsm = np.array([0.0, 0.0], dtype=dtype)
    lake = np.array([0.0, 0.0], dtype=dtype)
    sea_ice = np.array([0.0, 1.0], dtype=dtype)
    sst2 = np.array([290.0, 271.5], dtype=dtype)
    rh2 = np.array([0.8, 0.8], dtype=dtype)
    for scheme in ("gong", "grythe2014", "albert2016", "tactic", "tactic_nosst"):
        ss = fp_physics.diagnose_sea_salt_emission(
            wind10, lsm, lake, sea_ice, sst2, rh2, scheme=scheme
        )
        assert ss.shape == (3, 2) and ss.dtype == np.dtype(dtype)
        assert np.all(ss[:, 0] > 0.0) and np.all(ss[:, 1] == 0.0)

    dust = fp_physics.diagnose_dust_emission_potential(
        u_star=np.array([0.8, 0.8], dtype=dtype),
        wind_gust=np.array([22.0, 22.0], dtype=dtype),
        bare_soil_frac=np.array([0.9, 0.9], dtype=dtype),
        clay_frac=np.array([0.2, 0.2], dtype=dtype),
        soil_moisture=np.array([0.02, 0.02], dtype=dtype),
        snow_depth=np.array([0.0, 0.1], dtype=dtype),
        z0m=np.array([0.001, 0.001], dtype=dtype),
        rho_air=np.array([1.2, 1.2], dtype=dtype),
    )
    assert dust.shape == (3, 2) and dust.dtype == np.dtype(dtype)
    assert np.all(dust[:, 0] > 0.0) and np.all(dust[:, 1] == 0.0)

    dust_tactic = fp_physics.diagnose_dust_emission_potential(
        u_star=np.array([0.0, 0.0], dtype=dtype),
        wind_gust=np.array([18.0, 18.0], dtype=dtype),
        bare_soil_frac=np.array([0.95, 0.95], dtype=dtype),
        clay_frac=np.array([0.12, 0.12], dtype=dtype),
        soil_moisture=np.array([0.05, 0.05], dtype=dtype),
        snow_depth=np.array([0.0, 0.1], dtype=dtype),
        z0m=np.array([0.001, 0.001], dtype=dtype),
        rho_air=np.array([1.2, 1.2], dtype=dtype),
        sand_frac=np.array([0.75, 0.75], dtype=dtype),
        lsm=np.array([1.0, 1.0], dtype=dtype),
        scheme="tactic",
    )
    assert dust_tactic.shape == (3, 2) and dust_tactic.dtype == np.dtype(dtype)
    assert np.all(dust_tactic[:, 0] > 0.0) and np.all(dust_tactic[:, 1] == 0.0)

    # 8) Aerosol 550 nm optics & 532 nm lidar + .fp parity
    species = {
        name: np.full(
            (nlev, ncol), 1e-8 if name in ("ss2", "dd2", "su") else 2e-9, dtype=dtype
        )
        for name in aero_mod.AERO_SPECIES_NAMES
    }
    opt_t = fp_physics.diagnose_aerosol_optics_550nm(
        col["p"],
        col["dp"],
        col["t"],
        col["q"],
        species=species,
        ss_rh80_flag=True,
        axis=0,
    )
    opt_f = fp_physics.diagnose_aerosol_optics_550nm(
        col["p"],
        col["dp"],
        col["t"],
        col["q"],
        species=species,
        ss_rh80_flag=False,
        axis=0,
    )
    assert opt_t["extinction_m1"].dtype == np.dtype(dtype)
    assert not np.allclose(opt_t["total_aod_550"], opt_f["total_aod_550"])
    np.testing.assert_allclose(
        opt_t["total_aod_550"], np.sum(opt_t["aod_550"], axis=0), rtol=1e-5
    )

    lid = fp_physics.diagnose_aerosol_lidar_532nm(
        col["p"], col["dp"], col["dz"], col["t"], col["rh"], species=species, axis=0
    )
    assert lid["backscatter_mol"].dtype == np.dtype(dtype)
    assert np.all(lid["backscatter_mol"] > 0.0)
    assert np.all(
        lid["attenuated_surface"]
        <= lid["backscatter_mol"] + lid["backscatter_aer"] + 1e-12
    )

    # Xarray `.fp` roundtrip parity on native
    p_da = xr.DataArray(col["p"], dims=("level", "col"))
    cc_da = xr.DataArray(col["cc"], dims=("level", "col"))
    p_half_da = xr.DataArray(col["p_half"], dims=("half_level", "col"))
    da_cc = p_half_da.fp.diagnose_cloud_cover(
        cc_da, vertical_dim="level", half_level_dim="half_level"
    )
    np.testing.assert_allclose(da_cc["tcc"].values, cc_maxran["tcc"], rtol=1e-6)

    species_da = {k: xr.DataArray(v, dims=("level", "col")) for k, v in species.items()}
    da_opt = p_da.fp.diagnose_aerosol_optics_550nm(
        xr.DataArray(col["dp"], dims=("level", "col")),
        xr.DataArray(col["t"], dims=("level", "col")),
        xr.DataArray(col["q"], dims=("level", "col")),
        species=species_da,
    )
    np.testing.assert_allclose(
        da_opt["total_aod_550"].values, opt_t["total_aod_550"], rtol=1e-6
    )


@pytest.mark.skipif(
    not _has_clouds_fog_aerosol_native(),
    reason="compiled clouds/fog and aerosol fullpos._fullpos_rs bindings not available",
)
def test_native_clouds_fog_aerosol_hardening_and_forced_streaming() -> None:
    from fullpos._resource_budget import resource_budget

    # 1) New constants exposed & validated
    ac_rh = fp_physics.AerosolConstants(ssalt_tactic_rh_max=0.98)
    assert ac_rh.ssalt_tactic_rh_max == 0.98
    assert ac_rh.is_default is False
    assert fp_physics.AerosolConstants.from_mapping(ac_rh.to_dict()) == ac_rh
    assert fp_physics.AerosolConstants().replace(ssalt_tactic_rh_max=0.98) == ac_rh
    with pytest.raises(ValueError):
        fp_physics.AerosolConstants(ssalt_tactic_rh_max=1.05)

    cf_pt = fp_physics.CloudFogConstants(precip_warm_rain_frac_min=0.95)
    assert cf_pt.precip_warm_rain_frac_min == 0.95
    assert fp_physics.CloudFogConstants.from_mapping(cf_pt.to_dict()) == cf_pt
    assert (
        fp_physics.CloudFogConstants().replace(precip_warm_rain_frac_min=0.95) == cf_pt
    )
    with pytest.raises(ValueError):
        fp_physics.CloudFogConstants(
            precip_warm_sleet_frac_min=0.9, precip_warm_rain_frac_min=0.8
        )

    # 2) TACTIC saturated RH & sea_ice > 1.0
    ss_sat = fp_physics.diagnose_sea_salt_emission(
        np.array([10.0], dtype=np.float64),
        np.array([0.0], dtype=np.float64),
        np.array([0.0], dtype=np.float64),
        np.array([0.0], dtype=np.float64),
        np.array([285.0], dtype=np.float64),
        np.array([1.000001], dtype=np.float64),
        scheme="tactic",
    )
    assert np.all(np.isfinite(ss_sat) & (ss_sat > 0.0))

    ss_ice = fp_physics.diagnose_sea_salt_emission(
        np.array([12.0], dtype=np.float64),
        np.array([0.0], dtype=np.float64),
        np.array([0.0], dtype=np.float64),
        np.array([1.05], dtype=np.float64),
        np.array([290.0], dtype=np.float64),
        np.array([0.8], dtype=np.float64),
        scheme="tactic",
    )
    assert np.all(ss_ice == 0.0)

    # 3) Precip NaN & negative aer_ext visibility guards
    pt_nan = fp_physics.diagnose_precip_type(
        np.array([0.0]),
        np.array([0.0]),
        np.array([2e-4]),
        np.array([0.0]),
        np.array([0.5]),
        np.array([np.nan]),
    )
    assert pt_nan["precip_type"][0] == 0 and np.isnan(pt_nan["freezing_rain_flux"][0])

    vis_neg = fp_physics.diagnose_visibility(
        np.array([101_325.0]),
        np.array([285.0]),
        np.array([0.0]),
        np.array([0.0]),
        np.array([0.0]),
        np.array([0.0]),
        aer_ext=np.array([-1e-4]),
    )
    assert vis_neg["vis_regime"][0] == 0 and vis_neg["vis_all"][0] > 10_000.0

    # 4) Sea-fog sst=NaN matches omitted sst, plus no-dp & forced tight-budget streaming parity (equal_nan=True)
    col = _synthetic_clouds_aerosol_column(np.float64)
    col["ql"][3, 1] = (
        np.nan
    )  # poisoned col 1 inside fog integration column (z=1200 m <= 2000 m)
    sf_none = fp_physics.diagnose_sea_fog(
        col["t"],
        col["q"],
        col["p"],
        col["geom"],
        col["ql"],
        col["qi"],
        col["qr"],
        col["qs"],
        col["cc"],
        sst=None,
        aer_ext_sfc=col["aer_ext_sfc"],
        eis=col["eis"],
        axis=0,
        auto_stream=False,
    )
    sf_nan_sst = fp_physics.diagnose_sea_fog(
        col["t"],
        col["q"],
        col["p"],
        col["geom"],
        col["ql"],
        col["qi"],
        col["qr"],
        col["qs"],
        col["cc"],
        sst=np.full_like(col["sst"], np.nan),
        aer_ext_sfc=col["aer_ext_sfc"],
        eis=col["eis"],
        axis=0,
        auto_stream=False,
    )
    np.testing.assert_array_equal(
        sf_nan_sst["sea_fog_regime"], sf_none["sea_fog_regime"]
    )
    assert np.all(np.isnan(sf_nan_sst["t_sfc_minus_sst_k"]))
    assert sf_none["fog_lwp_kg_m2"][0] > 0.0
    assert np.isnan(sf_none["fog_lwp_kg_m2"][1])

    with resource_budget(max_mem=256):
        sf_stream = fp_physics.diagnose_sea_fog(
            col["t"],
            col["q"],
            col["p"],
            col["geom"],
            col["ql"],
            col["qi"],
            col["qr"],
            col["qs"],
            col["cc"],
            sst=None,
            aer_ext_sfc=col["aer_ext_sfc"],
            eis=col["eis"],
            axis=0,
            chunks=2,
            auto_stream=True,
        )
        cc_mono = fp_physics.diagnose_cloud_cover(
            col["p_half"],
            col["cc"],
            scheme="generalized_exponential",
            p_mid=col["p"],
            t=col["t"],
            axis=0,
            auto_stream=False,
        )
        cc_stream = fp_physics.diagnose_cloud_cover(
            col["p_half"],
            col["cc"],
            scheme="generalized_exponential",
            p_mid=col["p"],
            t=col["t"],
            axis=0,
            chunks=2,
            auto_stream=True,
        )
        cb_mono = fp_physics.diagnose_cloud_base_and_levels(
            col["p"],
            col["t"],
            col["q"],
            col["ql"],
            col["qi"],
            col["cc"],
            col["geom"],
            axis=0,
            auto_stream=False,
        )
        cb_stream = fp_physics.diagnose_cloud_base_and_levels(
            col["p"],
            col["t"],
            col["q"],
            col["ql"],
            col["qi"],
            col["cc"],
            col["geom"],
            axis=0,
            chunks=2,
            auto_stream=True,
        )

    for k in cf_mod._SEA_FOG_FIELDS:
        if k == "sea_fog_regime":
            np.testing.assert_array_equal(sf_stream[k], sf_none[k])
        else:
            np.testing.assert_allclose(
                sf_stream[k], sf_none[k], rtol=1e-12, atol=1e-12, equal_nan=True
            )
    for k in ("tcc", "hcc", "mcc", "lcc"):
        np.testing.assert_allclose(
            cc_stream[k], cc_mono[k], rtol=1e-12, atol=1e-12, equal_nan=True
        )
    for k in cf_mod._CLOUD_BASE_FIELDS:
        np.testing.assert_allclose(
            cb_stream[k], cb_mono[k], rtol=1e-12, atol=1e-12, equal_nan=True
        )

    # 5) Inverted bottom-up ordering raises ValueError consistently
    with pytest.raises(ValueError, match="top-down"):
        fp_physics.diagnose_sea_fog(
            col["t"][::-1],
            col["q"][::-1],
            col["p"][::-1],
            col["geom"][::-1],
            col["ql"][::-1],
            col["qi"][::-1],
            col["qr"][::-1],
            col["qs"][::-1],
            col["cc"][::-1],
            axis=0,
            auto_stream=False,
        )
    with pytest.raises(ValueError, match="top-down"):
        fp_physics.diagnose_sea_fog(
            col["t"][::-1],
            col["q"][::-1],
            col["p"][::-1],
            col["geom"][::-1],
            col["ql"][::-1],
            col["qi"][::-1],
            col["qr"][::-1],
            col["qs"][::-1],
            col["cc"][::-1],
            axis=0,
            chunks=2,
            auto_stream=True,
        )
    with pytest.raises(ValueError, match="top-down"):
        fp_physics.diagnose_cloud_cover(
            col["p_half"][::-1], col["cc"][::-1], axis=0, chunks=2
        )


@pytest.mark.skipif(
    not _has_clouds_fog_aerosol_native(),
    reason="compiled clouds/fog and aerosol fullpos._fullpos_rs bindings not available",
)
def test_native_budget_triggered_streaming_chunk1_spy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import fullpos._physics._dispatch as disp
    from fullpos._resource_budget import resource_budget

    col = _synthetic_clouds_aerosol_column(np.float64)
    nlev = col["p"].shape[0]
    tile = 32
    wide = {
        k: (
            np.tile(v, (1, tile))
            if isinstance(v, np.ndarray) and v.ndim == 2
            else (np.tile(v, tile) if isinstance(v, np.ndarray) else v)
        )
        for k, v in col.items()
    }
    wide["ql"][3, 1::3] = np.nan

    cc_mono = fp_physics.diagnose_cloud_cover(
        wide["p_half"],
        wide["cc"],
        scheme="generalized_exponential",
        p_mid=wide["p"],
        t=wide["t"],
        axis=0,
        auto_stream=False,
    )
    cb_mono = fp_physics.diagnose_cloud_base_and_levels(
        wide["p"],
        wide["t"],
        wide["q"],
        wide["ql"],
        wide["qi"],
        wide["cc"],
        wide["geom"],
        axis=0,
        auto_stream=False,
    )
    sf_mono = fp_physics.diagnose_sea_fog(
        wide["t"],
        wide["q"],
        wide["p"],
        wide["geom"],
        wide["ql"],
        wide["qi"],
        wide["qr"],
        wide["qs"],
        wide["cc"],
        sst=None,
        aer_ext_sfc=wide["aer_ext_sfc"],
        eis=wide["eis"],
        axis=0,
        auto_stream=False,
    )

    events: list[dict[str, Any]] = []
    orig_ranges = disp._resolve_column_ranges
    orig_streamed = cf_mod.run_column_streamed

    def spy_ranges(*args: Any, **kwargs: Any) -> Any:
        ranges = orig_ranges(*args, **kwargs)
        plan = kwargs["plan"]
        events[-1]["should_stream"] = plan.should_stream
        events[-1]["ranges"] = list(ranges)
        events[-1]["slabs"] += 1
        return ranges

    def spy_run_column_streamed(primary: Any, **kwargs: Any) -> Any:
        assert kwargs.get("auto_stream") is None
        orig_feed = kwargs["feed_chunk"]
        rec: dict[str, Any] = {"feed_calls": 0, "max_chunk_levels": 0, "slabs": 0}
        events.append(rec)

        def wrapped_feed(
            acc: Any, v_chunk: Any, k_start: int, k_stop: int, sel: Any
        ) -> Any:
            rec["feed_calls"] += 1
            rec["max_chunk_levels"] = max(rec["max_chunk_levels"], k_stop - k_start)
            return orig_feed(acc, v_chunk, k_start, k_stop, sel)

        kwargs["feed_chunk"] = wrapped_feed
        return orig_streamed(primary, **kwargs)

    monkeypatch.setattr(disp, "_resolve_column_ranges", spy_ranges)
    monkeypatch.setattr(cf_mod, "run_column_streamed", spy_run_column_streamed)

    # Budget-triggered auto_stream=None (no explicit chunks, and extreme chunks=1)
    with resource_budget(max_mem=256):
        cc_auto = fp_physics.diagnose_cloud_cover(
            wide["p_half"],
            wide["cc"],
            scheme="generalized_exponential",
            p_mid=wide["p"],
            t=wide["t"],
            axis=0,
            auto_stream=None,
        )
        cb_auto = fp_physics.diagnose_cloud_base_and_levels(
            wide["p"],
            wide["t"],
            wide["q"],
            wide["ql"],
            wide["qi"],
            wide["cc"],
            wide["geom"],
            axis=0,
            auto_stream=None,
        )
        sf_auto = fp_physics.diagnose_sea_fog(
            wide["t"],
            wide["q"],
            wide["p"],
            wide["geom"],
            wide["ql"],
            wide["qi"],
            wide["qr"],
            wide["qs"],
            wide["cc"],
            sst=None,
            aer_ext_sfc=wide["aer_ext_sfc"],
            eis=wide["eis"],
            axis=0,
            auto_stream=None,
        )

        cc_c1 = fp_physics.diagnose_cloud_cover(
            wide["p_half"],
            wide["cc"],
            scheme="generalized_exponential",
            p_mid=wide["p"],
            t=wide["t"],
            axis=0,
            chunks=1,
            auto_stream=None,
        )
        cb_c1 = fp_physics.diagnose_cloud_base_and_levels(
            wide["p"],
            wide["t"],
            wide["q"],
            wide["ql"],
            wide["qi"],
            wide["cc"],
            wide["geom"],
            axis=0,
            chunks=1,
            auto_stream=None,
        )
        sf_c1 = fp_physics.diagnose_sea_fog(
            wide["t"],
            wide["q"],
            wide["p"],
            wide["geom"],
            wide["ql"],
            wide["qi"],
            wide["qr"],
            wide["qs"],
            wide["cc"],
            sst=None,
            aer_ext_sfc=wide["aer_ext_sfc"],
            eis=wide["eis"],
            axis=0,
            chunks=1,
            auto_stream=None,
        )

    assert len(events) == 6
    for idx in range(3):
        assert events[idx]["should_stream"] is True
        assert len(events[idx]["ranges"]) >= 2
        assert events[idx]["feed_calls"] >= 2
    for idx in range(3, 6):
        assert events[idx]["should_stream"] is True
        assert len(events[idx]["ranges"]) == nlev
        assert events[idx]["max_chunk_levels"] == 1
    assert events[3]["slabs"] > 1
    assert events[3]["feed_calls"] == events[3]["slabs"] * nlev
    assert events[4]["slabs"] > 1
    assert events[4]["slabs"] <= events[4]["feed_calls"] <= events[4]["slabs"] * nlev
    assert events[5]["feed_calls"] >= 4

    for out in (cc_auto, cc_c1):
        for k in ("tcc", "hcc", "mcc", "lcc"):
            np.testing.assert_allclose(
                out[k], cc_mono[k], rtol=1e-12, atol=1e-12, equal_nan=True
            )
    for out in (cb_auto, cb_c1):
        for k in cf_mod._CLOUD_BASE_FIELDS:
            np.testing.assert_allclose(
                out[k], cb_mono[k], rtol=1e-12, atol=1e-12, equal_nan=True
            )
    for out in (sf_auto, sf_c1):
        for k in cf_mod._SEA_FOG_FIELDS:
            if k == "sea_fog_regime":
                np.testing.assert_array_equal(out[k], sf_mono[k])
            else:
                np.testing.assert_allclose(
                    out[k], sf_mono[k], rtol=1e-12, atol=1e-12, equal_nan=True
                )


@pytest.mark.skipif(
    not _has_clouds_fog_aerosol_native(),
    reason="compiled clouds/fog and aerosol fullpos._fullpos_rs bindings not available",
)
def test_streaming_sea_fog_set_surface_context_lifecycle_guards() -> None:
    """set_surface_context rejects midstream and post-consume calls, and succeeds after reset."""
    col = _synthetic_clouds_aerosol_column(np.float64)
    nlev, ncol = col["t"].shape
    acc_cls = native_mod.load_native_fn("StreamingSeaFogAccumulator")
    acc = acc_cls(nlev, ncol, dtype="float64")
    acc.set_surface_context(
        sst=col["sst"], aer_ext_sfc=col["aer_ext_sfc"], eis=col["eis"]
    )

    acc.feed_chunk(
        col["t"][3:6],
        col["q"][3:6],
        col["p"][3:6],
        col["geom"][3:6],
        col["ql"][3:6],
        col["qi"][3:6],
        col["qr"][3:6],
        col["qs"][3:6],
        col["cc"][3:6],
        3,
        6,
        dp=col["dp"][3:6],
    )
    with pytest.raises(ValueError, match="before feeding chunks or after reset"):
        acc.set_surface_context(sst=col["sst"])

    acc.feed_chunk(
        col["t"][0:3],
        col["q"][0:3],
        col["p"][0:3],
        col["geom"][0:3],
        col["ql"][0:3],
        col["qi"][0:3],
        col["qr"][0:3],
        col["qs"][0:3],
        col["cc"][0:3],
        0,
        3,
        dp=col["dp"][0:3],
    )
    _ = acc.finalize(consume=True)
    with pytest.raises(RuntimeError, match="consumed"):
        acc.set_surface_context(sst=col["sst"])

    acc.reset()
    acc.set_surface_context(
        sst=col["sst"], aer_ext_sfc=col["aer_ext_sfc"], eis=col["eis"]
    )


@pytest.mark.skipif(
    not _has_clouds_fog_aerosol_native(),
    reason="compiled clouds/fog and aerosol fullpos._fullpos_rs bindings not available",
)
def test_streaming_cloud_base_set_convective_base_lifecycle_guards() -> None:
    """set_convective_base rejects midstream and post-consume calls, and succeeds after reset."""
    col = _synthetic_clouds_aerosol_column(np.float64)
    nlev, ncol = col["t"].shape
    acc_cls = native_mod.load_native_fn("StreamingCloudBaseLevelsAccumulator")
    acc = acc_cls(nlev, ncol, dtype="float64")
    conv_init = np.full(ncol, 250.0, dtype=np.float64)
    conv_other = np.full(ncol, 100.0, dtype=np.float64)
    acc.set_convective_base(conv_init)

    acc.feed_chunk(
        col["p"][3:6],
        col["t"][3:6],
        col["q"][3:6],
        col["ql"][3:6],
        col["qi"][3:6],
        col["cc"][3:6],
        col["geom"][3:6],
        3,
        6,
    )
    with pytest.raises(ValueError, match="before feeding chunks or after reset"):
        acc.set_convective_base(conv_other)

    acc.feed_chunk(
        col["p"][0:3],
        col["t"][0:3],
        col["q"][0:3],
        col["ql"][0:3],
        col["qi"][0:3],
        col["cc"][0:3],
        col["geom"][0:3],
        0,
        3,
    )
    res = acc.finalize(consume=True)
    assert np.all(np.isfinite(res["cbase_m"]))
    assert not np.any(np.isclose(res["cbase_m"], 100.0))

    with pytest.raises(RuntimeError, match="consumed"):
        acc.set_convective_base(conv_other)

    acc.reset()
    acc.set_convective_base(conv_other)
