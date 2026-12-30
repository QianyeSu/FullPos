"""Tests for ``fullpos.physics`` convection, EDMF PBL, lightning, and lightning NOx diagnostics."""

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
import fullpos._physics.convection as conv_mod
import fullpos.physics as fp_physics
from fullpos._resource_budget import resource_budget
from fullpos._xarray_compat import is_dask_array, is_dask_xarray

sys.dont_write_bytecode = True

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent

CONVECTION_PUBLIC_EXPORTS: tuple[str, ...] = (
    "CONVECTION_TYPE_CODES",
    "LIGHTNING_MODES",
    "LINOX_PROFILE_MODES",
    "NO_LEVEL_U32",
    "PBL_TYPE_CODES",
    "ConvectionConstants",
    "ConvectionDiagConfig",
    "NjktLevels",
    "cell_area_km2",
    "compute_njkt_from_pressure",
    "diagnose_cape_cin",
    "diagnose_convective_ascent",
    "diagnose_convective_base",
    "diagnose_convective_cloud_diag",
    "diagnose_convective_env_init",
    "diagnose_edmf_pbl",
    "diagnose_lightning",
    "diagnose_lightning_and_nox",
    "diagnose_lightning_nox",
)


def _has_convection_native() -> bool:
    try:
        import fullpos._fullpos_rs as rs
    except ImportError:
        return False
    return (
        hasattr(rs, "ConvectionConstants")
        and hasattr(rs, "ConvectionDiagConfig")
        and hasattr(rs, "NjktLevels")
        and hasattr(rs, "StreamingLightningAccumulator")
        and hasattr(rs, "physics_diagnose_cape_cin")
        and hasattr(rs, "physics_diagnose_lightning_and_nox")
    )


def test_convection_lazy_import_and_exports() -> None:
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
        "fullpos._physics.convection",
    }}
    & set(sys.modules)
)
assert not blocked, f"Unexpected eager imports on import fullpos.physics: {{blocked}}"

expected = {CONVECTION_PUBLIC_EXPORTS!r}
for sym in expected:
    assert sym in phys.__all__, f"Missing export {{sym}}"
    assert sym in dir(phys), f"Missing dir entry {{sym}}"

assert phys.NO_LEVEL_U32 == 0xFFFFFFFF
assert len(phys.LIGHTNING_MODES) == 8
assert phys.LINOX_PROFILE_MODES == ("ott2010", "tm5_cshape")

for fn_name in (
    "cell_area_km2",
    "compute_njkt_from_pressure",
    "diagnose_cape_cin",
    "diagnose_convective_env_init",
    "diagnose_convective_base",
    "diagnose_edmf_pbl",
    "diagnose_convective_ascent",
    "diagnose_convective_cloud_diag",
    "diagnose_lightning",
    "diagnose_lightning_nox",
    "diagnose_lightning_and_nox",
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


def test_convection_validation_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(conv_mod, "load_native_fn", lambda name: lambda *a, **kw: None)

    p = np.linspace(10000.0, 100000.0, 4).reshape(4, 1)
    p_h = np.linspace(5000.0, 101325.0, 5).reshape(5, 1)
    arr2 = np.ones((2, 1))
    arr2_h = np.ones((3, 1))

    with pytest.raises(ValueError, match="unknown mode|expected"):
        conv_mod.diagnose_lightning(
            p,
            p_h,
            p_h,
            p,
            p,
            p,
            p,
            p_h,
            p_h,
            np.ones(1),
            np.ones(1),
            np.ones(1, dtype=bool),
            np.ones(1, dtype=bool),
            np.zeros(1, dtype=np.uint32),
            np.zeros(1, dtype=np.uint32),
            mode="invalid_mode",
        )

    with pytest.raises(ValueError, match="unknown profile_mode|expected"):
        conv_mod.diagnose_lightning_nox(
            np.zeros(1),
            p_h,
            p_h,
            p,
            p,
            np.ones(1, dtype=bool),
            np.ones(1, dtype=bool),
            np.zeros(1, dtype=np.uint32),
            np.ones(1),
            np.ones(1),
            profile_mode="invalid_profile",
        )

    with pytest.raises(ValueError, match="p_ref must be 1D"):
        conv_mod.compute_njkt_from_pressure(np.ones((2, 2)))
    with pytest.raises(ValueError, match="at least 3 levels"):
        conv_mod.compute_njkt_from_pressure(np.array([10000.0, 50000.0]))

    with pytest.raises(ValueError, match="nlev >= 3"):
        conv_mod.diagnose_cape_cin(arr2, arr2_h, arr2, arr2, axis=0)

    with pytest.raises(ValueError, match="nradfr must be >= 1"):
        conv_mod.diagnose_convective_cloud_diag(
            p,
            p,
            p,
            np.ones(1),
            np.zeros(1, dtype=np.uint32),
            np.zeros(1, dtype=np.uint32),
            np.ones(1, dtype=bool),
            nradfr=0,
        )

    with pytest.raises(ValueError, match="kindex must be >= 0"):
        conv_mod.diagnose_convective_base(
            p,
            p,
            p_h,
            p_h,
            np.ones(1),
            np.ones(1),
            np.ones(1),
            p,
            p,
            p,
            p,
            np.ones(1, dtype=bool),
            kindex=-1,
            axis=0,
        )

    ds = xr.Dataset({"p": (("level", "x"), p)})
    with pytest.raises(TypeError, match="not Dataset"):
        conv_mod.diagnose_cape_cin(ds, p_h, p, p)


def _make_mock_conv_registry(calls: list[tuple[str, dict[str, Any]]]) -> dict[str, Any]:
    class _FakeConsts:
        def __init__(self, **kwargs: Any) -> None:
            self.kwargs = kwargs
            self.is_default = not bool(kwargs)

        def overrides(self) -> dict[str, Any]:
            return dict(self.kwargs)

    class _FakeDiagCfg:
        def to_convection_constants(self) -> _FakeConsts:
            return _FakeConsts()

    class _FakeNjkt:
        @classmethod
        def from_mapping(cls, mapping: Any) -> _FakeNjkt:
            return cls()

    class _FakeLightAcc:
        def __init__(
            self,
            nlev: int,
            ncol: int,
            p_sfc: Any,
            geoh_sfc: Any,
            pgaw: Any,
            cape: Any,
            ldcum: Any,
            ldland: Any,
            kcbot: Any,
            kctop: Any,
            **kwargs: Any,
        ) -> None:
            self.nlev = nlev
            self.ncol = ncol
            self.direction = "bottom_up"
            self._dtype = np.dtype(kwargs.get("dtype") or "float64")
            self._cape = np.asarray(cape)
            self._sum = np.zeros(ncol, dtype=self._dtype)
            self._fed: list[tuple[int, int]] = []
            calls.append(
                (
                    "acc_init",
                    {
                        "nlev": nlev,
                        "ncol": ncol,
                        "ldcum_dtype": np.asarray(ldcum).dtype.name,
                    },
                )
            )

        def estimate_memory_bytes(self, chunk_levels: int) -> dict[str, int]:
            return {
                "state_bytes": max(1, self.ncol) * 128,
                "tile_scratch_bytes": int(chunk_levels) * max(1, self.ncol) * 64,
                "nlev": self.nlev,
                "per_level_input_bytes": max(1, self.ncol) * 80,
            }

        def reset(self) -> None:
            self._sum.fill(0.0)
            self._fed.clear()

        def feed_chunk(
            self,
            p: Any,
            t: Any,
            plu: Any,
            pmfu: Any,
            p_half_top: Any,
            geoh_top: Any,
            geof: Any,
            pfplcl_bot: Any,
            pfplcn_bot: Any,
            k_start: int,
            k_stop: int,
            *,
            pqpfroz: Any = None,
        ) -> bool:
            assert p.shape[0] == k_stop - k_start
            assert p_half_top.shape[0] == k_stop - k_start
            assert pfplcl_bot.shape[0] == k_stop - k_start
            self._sum = self._sum + np.sum(np.asarray(t, dtype=self._dtype), axis=0)
            self._fed.append((k_start, k_stop))
            return False

        def finalize(self, consume: bool = False) -> dict[str, np.ndarray]:
            val = (self._sum + self._cape.astype(self._dtype)).astype(self._dtype)
            return {
                "flash_total": val,
                "flash_ctg": val * np.asarray(0.25, dtype=self._dtype),
                "ctop_height_km": np.full(self.ncol, 8.0, dtype=self._dtype),
                "precip_max": np.full(self.ncol, 1e-3, dtype=self._dtype),
                "cloud_ice_kg_m2": np.full(self.ncol, 0.2, dtype=self._dtype),
                "cold_depth_km": np.full(self.ncol, 3.0, dtype=self._dtype),
                "mean_updraft_w": np.full(self.ncol, 4.0, dtype=self._dtype),
                "charge_rate": np.full(self.ncol, 1.5, dtype=self._dtype),
                "ldlinox": np.ones(self.ncol, dtype=bool),
            }

    def _mock_cell_area(pgaw: Any) -> np.ndarray:
        arr = np.asarray(pgaw)
        return (arr * 1e5).astype(arr.dtype)

    def _mock_cape_cin(
        p: Any, p_h: Any, t: Any, q: Any, **kw: Any
    ) -> dict[str, np.ndarray]:
        dt = np.asarray(p).dtype
        ncol = p.shape[1]
        calls.append(("cape_cin", {"dtype": dt.name, "shape": tuple(p.shape)}))
        base = (np.sum(t, axis=0) + 0.1 * np.sum(p_h, axis=0)).astype(dt)
        return {
            "cape_thetae": base,
            "mucape": base,
            "mlcape_50": base * 0.8,
            "mlcape_100": base * 0.6,
            "mucin": -base * 0.1,
            "mlcin_50": -base * 0.1,
            "mlcin_100": -base * 0.1,
            "p_depl": np.full(ncol, 95000.0, dtype=dt),
        }

    def _mock_env_init(
        t_en: Any, q_en: Any, q_sen: Any, geom: Any, geom_h: Any, p_h: Any, **kw: Any
    ) -> dict[str, np.ndarray]:
        dt = t_en.dtype
        nlev, ncol = t_en.shape
        out = {
            k: np.ones((nlev, ncol), dtype=dt)
            for k in (
                "t_enh",
                "q_enh",
                "q_senh",
                "t_u",
                "q_u",
                "t_d",
                "q_d",
                "u_u",
                "v_u",
                "u_d",
                "v_d",
                "l_u",
            )
        }
        out["klab"] = np.ones((nlev, ncol), dtype=np.uint8)
        return out

    def _mock_base(
        t_enh: Any,
        q_enh: Any,
        geom_h: Any,
        p_h: Any,
        q_hfl: Any,
        ahfs: Any,
        kmfl: Any,
        t_en: Any,
        q_en: Any,
        q_sen: Any,
        geom: Any,
        ldland: Any,
        **kw: Any,
    ) -> dict[str, np.ndarray]:
        dt = t_enh.dtype
        nlev, ncol = t_enh.shape
        calls.append(
            ("conv_base", {"dtype": dt.name, "ldland_dtype": ldland.dtype.name})
        )
        out: dict[str, np.ndarray] = {
            k: np.full((nlev, ncol), 1.5, dtype=dt)
            for k in ("t_u", "q_u", "l_u", "wu2_h")
        }
        out["klab"] = np.full((nlev, ncol), 1, dtype=np.uint8)
        out["w_ubase"] = np.full(ncol, 1.2, dtype=dt)
        out["cape"] = (np.sum(t_enh, axis=0) + q_hfl).astype(dt)
        out["ldcum"] = np.asarray(ldland, dtype=bool)
        out["ldsc"] = np.zeros(ncol, dtype=bool)
        for k in ("kcbot", "kbotsc", "kctop", "kdpl"):
            out[k] = np.full(ncol, 2, dtype=np.uint32)
        return out

    def _mock_edmf(
        t: Any,
        q: Any,
        u: Any,
        v: Any,
        p: Any,
        p_h: Any,
        geom: Any,
        geom_h: Any,
        pblh: Any,
        kmfl: Any,
        khfl: Any,
        kqfl: Any,
        ldland: Any,
        **kw: Any,
    ) -> dict[str, np.ndarray]:
        dt = t.dtype
        nlev, ncol = t.shape
        out: dict[str, np.ndarray] = {
            "kpbltype": np.full(ncol, 2, dtype=np.uint8),
            "zinv": np.full(ncol, 800.0, dtype=dt),
            "zcldbase": np.full(ncol, 500.0, dtype=dt),
            "khvfl": khfl.astype(dt),
            "eis": np.full(ncol, 1.5, dtype=dt),
            "kcldbase": np.full(ncol, nlev - 2, dtype=np.uint32),
            "kcldtop": np.full(ncol, 1, dtype=np.uint32),
            "kinv": np.full(ncol, 1, dtype=np.uint32),
        }
        for k in ("mflx", "slg_uh", "qt_uh"):
            out[k] = np.full((nlev + 1, ncol), 0.25, dtype=dt)
        return out

    def _mock_ascent(
        t_enh: Any,
        q_enh: Any,
        t_en: Any,
        q_en: Any,
        q_sen: Any,
        litot: Any,
        geom: Any,
        geom_h: Any,
        p: Any,
        p_h: Any,
        vervel: Any,
        t_u: Any,
        q_u: Any,
        l_u: Any,
        klab: Any,
        w_ubase: Any,
        mfub: Any,
        ldcum: Any,
        ktype: Any,
        kcbot: Any,
        kdpl: Any,
        **kw: Any,
    ) -> dict[str, np.ndarray]:
        dt = t_enh.dtype
        nlev, ncol = t_enh.shape
        calls.append(
            (
                "conv_ascent",
                {
                    "dtype": dt.name,
                    "klab_dtype": klab.dtype.name,
                    "ktype_dtype": ktype.dtype.name,
                    "kcbot_dtype": kcbot.dtype.name,
                    "ldcum_dtype": ldcum.dtype.name,
                },
            )
        )
        out: dict[str, np.ndarray] = {
            k: np.full((nlev, ncol), 0.5, dtype=dt)
            for k in (
                "t_u",
                "q_u",
                "l_u",
                "l_rain",
                "mfu",
                "mfu_s",
                "mfu_q",
                "mfu_l",
                "lude",
                "mfude_rate",
                "dmfup",
                "dmfen",
                "kine_u",
            )
        }
        out["klab"] = np.asarray(klab, dtype=np.uint8)
        out["w_mean"] = np.full(ncol, 2.0, dtype=dt)
        out["kctop"] = np.full(ncol, 1, dtype=np.uint32)
        out["kcbot"] = np.asarray(kcbot, dtype=np.uint32)
        out["ktype"] = np.asarray(ktype, dtype=np.uint8)
        out["ldcum"] = np.asarray(ldcum, dtype=bool)
        out["lscvflag"] = np.zeros(ncol, dtype=bool)
        return out

    def _mock_cloud_diag(
        q_u: Any,
        l_u: Any,
        mfu: Any,
        rain: Any,
        kcbot: Any,
        kctop: Any,
        ldcum: Any,
        **kw: Any,
    ) -> dict[str, np.ndarray]:
        dt = q_u.dtype
        return {
            "arprc": rain.astype(dt),
            "ktopc": np.asarray(kctop, dtype=np.uint32),
            "kbasec": np.asarray(kcbot, dtype=np.uint32),
        }

    def _mock_lightning(
        p: Any,
        p_half: Any,
        geoh: Any,
        geof: Any,
        t: Any,
        plu: Any,
        pmfu: Any,
        pfplcl: Any,
        pfplcn: Any,
        pgaw: Any,
        cape: Any,
        ldcum: Any,
        ldland: Any,
        kcbot: Any,
        kctop: Any,
        **kw: Any,
    ) -> dict[str, np.ndarray]:
        dt = p.dtype
        ncol = p.shape[1]
        val = (np.sum(t, axis=0) + cape).astype(dt)
        return {
            "flash_total": val,
            "flash_ctg": val * np.asarray(0.25, dtype=dt),
            "ctop_height_km": np.full(ncol, 8.0, dtype=dt),
            "precip_max": np.full(ncol, 1e-3, dtype=dt),
            "cloud_ice_kg_m2": np.full(ncol, 0.2, dtype=dt),
            "cold_depth_km": np.full(ncol, 3.0, dtype=dt),
            "mean_updraft_w": np.full(ncol, 4.0, dtype=dt),
            "charge_rate": np.full(ncol, 1.5, dtype=dt),
            "ldlinox": np.ones(ncol, dtype=bool),
        }

    def _mock_nox(
        lat_rad: Any,
        p_half: Any,
        geoh: Any,
        geof: Any,
        t: Any,
        ldland: Any,
        ldlinox: Any,
        kctop: Any,
        flash_total: Any,
        flash_ctg: Any,
        **kw: Any,
    ) -> dict[str, np.ndarray]:
        dt = t.dtype
        nlev, ncol = t.shape
        return {
            "no_emission_3d": np.broadcast_to(
                (flash_total * 1e-10)[None, :], (nlev, ncol)
            ).astype(dt),
            "no_emission_2d": (flash_total * 1e-9).astype(dt),
        }

    def _mock_ligh_and_nox(*args: Any, **kw: Any) -> dict[str, np.ndarray]:
        res = _mock_lightning(*args[:10], *args[11:16], **kw)
        res.update(
            _mock_nox(
                args[10],
                args[1],
                args[2],
                args[3],
                args[4],
                args[13],
                res["ldlinox"],
                args[15],
                res["flash_total"],
                res["flash_ctg"],
                **kw,
            )
        )
        return res

    return {
        "ConvectionConstants": _FakeConsts,
        "ConvectionDiagConfig": _FakeDiagCfg,
        "NjktLevels": _FakeNjkt,
        "StreamingLightningAccumulator": _FakeLightAcc,
        "physics_cell_area_km2": _mock_cell_area,
        "physics_diagnose_cape_cin": _mock_cape_cin,
        "physics_diagnose_convective_env_init": _mock_env_init,
        "physics_diagnose_convective_base": _mock_base,
        "physics_diagnose_edmf_pbl": _mock_edmf,
        "physics_diagnose_convective_ascent": _mock_ascent,
        "physics_diagnose_convective_cloud_diag": _mock_cloud_diag,
        "physics_diagnose_lightning": _mock_lightning,
        "physics_diagnose_lightning_nox": _mock_nox,
        "physics_diagnose_lightning_and_nox": _mock_ligh_and_nox,
    }


def test_convection_mocked_dask_lazy_streaming_and_accessor_parity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dask = pytest.importorskip("dask")
    del dask

    calls: list[tuple[str, dict[str, Any]]] = []
    registry = _make_mock_conv_registry(calls)
    monkeypatch.setattr(conv_mod, "load_native_fn", lambda name: registry[name])
    fullpos.register_xarray_accessor()

    nlev, ny, nx = 5, 2, 3
    coords_full = {"level": np.arange(nlev), "y": np.arange(ny), "x": np.arange(nx)}
    coords_half = {
        "half_level": np.arange(nlev + 1),
        "y": np.arange(ny),
        "x": np.arange(nx),
    }
    coords_sfc = {"y": np.arange(ny), "x": np.arange(nx)}

    def da_f(name: str, val: float = 1.0) -> xr.DataArray:
        arr = np.full((nlev, ny, nx), val, dtype=np.float32)
        return xr.DataArray(
            arr, dims=("level", "y", "x"), coords=coords_full, name=name
        )

    def da_h(name: str, val: float = 2.0) -> xr.DataArray:
        arr = np.full((nlev + 1, ny, nx), val, dtype=np.float32)
        return xr.DataArray(
            arr, dims=("half_level", "y", "x"), coords=coords_half, name=name
        )

    def da_s(name: str, val: Any, dtype: Any = np.float32) -> xr.DataArray:
        arr = np.full((ny, nx), val, dtype=dtype)
        return xr.DataArray(arr, dims=("y", "x"), coords=coords_sfc, name=name)

    p = da_f("p", 50000.0)
    p_h = da_h("p_h", 50000.0)
    t = da_f("t", 270.0)
    q = da_f("q", 0.008)
    geom = da_f("geom", 10000.0)
    geom_h = da_h("geom_h", 10000.0)
    q_sen = da_f("q_sen", 280000.0)
    u = da_f("u", 4.0)
    v = da_f("v", -2.0)
    klab_da = xr.DataArray(
        np.ones((nlev, ny, nx), dtype=np.uint8),
        dims=("level", "y", "x"),
        coords=coords_full,
        name="klab",
    )
    pgaw = da_s("pgaw", 0.0002)
    cape = da_s("cape", 600.0)
    ldcum = da_s("ldcum", True, bool)
    ldland = da_s("ldland", True, bool)
    kcbot = da_s("kcbot", 3, np.uint32)
    kctop = da_s("kctop", 1, np.uint32)
    kdpl = da_s("kdpl", 4, np.uint32)
    ktype = da_s("ktype", 1, np.uint8)

    # 1) float32 preservation + Dask lazy CAPE/CIN + eager slab stitching
    eager_cape = conv_mod.diagnose_cape_cin(p, p_h, t, q)
    assert calls[-1][1]["dtype"] == "float32"
    assert eager_cape["mucape"].dtype == np.float32
    lazy_cape = conv_mod.diagnose_cape_cin(p.chunk({"y": 1}), p_h.chunk({"y": 1}), t, q)
    assert is_dask_xarray(lazy_cape["mucape"])
    xr.testing.assert_allclose(lazy_cape["mucape"].compute(), eager_cape["mucape"])

    with resource_budget("64B"):
        slab_cape = conv_mod.diagnose_cape_cin(p, p_h, t, q, chunks={"y": 1})
    xr.testing.assert_allclose(slab_cape["mucape"], eager_cape["mucape"])

    # 2) Mixed full + half + bool/u8/u32 inputs & Dask laziness across all outputs
    eager_ascent = conv_mod.diagnose_convective_ascent(
        t,
        q,
        t,
        q,
        q_sen,
        q,
        geom,
        geom_h,
        p,
        p_h,
        q,
        t,
        q,
        q,
        klab_da,
        pgaw,
        pgaw,
        ldcum,
        ktype,
        kcbot,
        kdpl,
    )
    assert calls[-1][1]["dtype"] == "float32"
    assert calls[-1][1]["klab_dtype"] == "uint8"
    assert calls[-1][1]["ktype_dtype"] == "uint8"
    assert calls[-1][1]["kcbot_dtype"] == "uint32"
    assert calls[-1][1]["ldcum_dtype"] == "bool"
    assert eager_ascent["klab"].dtype == np.uint8
    assert eager_ascent["kctop"].dtype == np.uint32
    assert eager_ascent["ldcum"].dtype == np.bool_

    lazy_ascent = conv_mod.diagnose_convective_ascent(
        t.chunk({"y": 1}),
        q,
        t,
        q,
        q_sen,
        q,
        geom,
        geom_h,
        p,
        p_h.chunk({"y": 1}),
        q,
        t,
        q,
        q,
        klab_da,
        pgaw,
        pgaw,
        ldcum,
        ktype,
        kcbot,
        kdpl,
    )
    for k in ("t_u", "klab", "w_mean", "kctop", "ktype", "ldcum"):
        assert is_dask_xarray(lazy_ascent[k])
        np.testing.assert_allclose(
            lazy_ascent[k].compute().values, eager_ascent[k].values
        )

    # 3) EDMF PBL half-level output dims & Dask lazy parity
    eager_edmf = conv_mod.diagnose_edmf_pbl(
        t, q, u, v, p, p_h, geom, geom_h, pgaw, pgaw, pgaw, pgaw, ldland
    )
    assert eager_edmf["mflx"].dims == ("half_level", "y", "x")
    assert eager_edmf["kpbltype"].dtype == np.uint8
    assert eager_edmf["kinv"].dtype == np.uint32
    lazy_edmf = conv_mod.diagnose_edmf_pbl(
        t.chunk({"y": 1}), q, u, v, p, p_h, geom, geom_h, pgaw, pgaw, pgaw, pgaw, ldland
    )
    assert is_dask_xarray(lazy_edmf["mflx"]) and lazy_edmf["mflx"].dims == (
        "half_level",
        "y",
        "x",
    )
    xr.testing.assert_allclose(lazy_edmf["mflx"].compute(), eager_edmf["mflx"])

    # 4) Lightning eager bottom-up streaming vs lazy Dask graph parity
    eager_ligh = conv_mod.diagnose_lightning(
        p,
        p_h,
        geom_h,
        geom,
        t,
        q,
        q,
        p_h,
        p_h,
        pgaw,
        cape,
        ldcum,
        ldland,
        kcbot,
        kctop,
        chunks={"level": 2},
        auto_stream=True,
    )
    assert any(tag == "acc_init" for tag, _ in calls)
    lazy_ligh = conv_mod.diagnose_lightning(
        p.chunk({"y": 1}),
        p_h,
        geom_h,
        geom,
        t,
        q,
        q,
        p_h,
        p_h,
        pgaw,
        cape,
        ldcum,
        ldland,
        kcbot,
        kctop,
    )
    assert is_dask_xarray(lazy_ligh["flash_total"])
    assert is_dask_xarray(lazy_ligh["ldlinox"])
    xr.testing.assert_allclose(
        lazy_ligh["flash_total"].compute(), eager_ligh["flash_total"]
    )

    # 5) DataArray & Dataset .fp accessor parity + __slots__ invariant
    assert not hasattr(p.fp, "__dict__")
    xr.testing.assert_allclose(pgaw.fp.cell_area_km2(), conv_mod.cell_area_km2(pgaw))
    xr.testing.assert_allclose(
        p.fp.diagnose_cape_cin(p_h, t, q)["mucape"], eager_cape["mucape"]
    )

    ds = xr.Dataset(
        {
            "p": p,
            "p_h": p_h,
            "t": t,
            "q": q,
            "u": u,
            "v": v,
            "t_en": t,
            "q_en": q,
            "q_sen": q_sen,
            "t_enh": t,
            "q_enh": q,
            "geom": geom,
            "geom_h": geom_h,
            "litot": q,
            "vervel": q,
            "t_u": t,
            "q_u": q,
            "l_u": q,
            "klab": klab_da,
            "w_ubase": pgaw,
            "mfub": pgaw,
            "mfu": q,
            "rain": pgaw,
            "q_hfl_sfc": pgaw,
            "ahfs_sfc": pgaw,
            "kmfl_sfc": pgaw,
            "pblh": pgaw,
            "kmfl": pgaw,
            "khfl": pgaw,
            "kqfl": pgaw,
            "plu": q,
            "pmfu": q,
            "pfplcl": p_h,
            "pfplcn": p_h,
            "pgaw": pgaw,
            "lat_rad": pgaw,
            "cape": cape,
            "ldcum": ldcum,
            "ldland": ldland,
            "ldlinox": ldcum,
            "kcbot": kcbot,
            "kctop": kctop,
            "kdpl": kdpl,
            "ktype": ktype,
            "flash_total": cape,
            "flash_ctg": cape,
        }
    )
    assert not hasattr(ds.fp, "__dict__")
    xr.testing.assert_allclose(ds.fp.cell_area_km2(), conv_mod.cell_area_km2(pgaw))
    xr.testing.assert_allclose(
        ds.fp.diagnose_cape_cin()["mucape"], eager_cape["mucape"]
    )
    assert set(ds.fp.diagnose_convective_env_init()) >= {"t_enh", "klab"}
    assert set(ds.fp.diagnose_convective_base()) >= {"cape", "kcbot", "ldcum"}
    assert set(ds.fp.diagnose_edmf_pbl()) >= {"kpbltype", "mflx"}
    assert set(ds.fp.diagnose_convective_ascent()) >= {"mfu", "w_mean", "lscvflag"}
    assert set(ds.fp.diagnose_convective_cloud_diag()) == {"arprc", "ktopc", "kbasec"}
    assert set(ds.fp.diagnose_lightning()) >= {"flash_total", "ldlinox"}
    assert set(ds.fp.diagnose_lightning_nox()) == {"no_emission_3d", "no_emission_2d"}
    assert set(ds.fp.diagnose_lightning_and_nox()) >= {"flash_total", "no_emission_3d"}

    # 6) Corrected CF metadata attributes
    env_res = conv_mod.diagnose_convective_env_init(t, q, q_sen, geom, geom_h, p_h)
    assert env_res["q_senh"].attrs["units"] == "kg kg-1"
    assert eager_ascent["mfu_s"].attrs["units"] == "J m-2 s-1"
    assert eager_ligh["flash_total"].attrs["units"] == "flashes km-2 day-1"
    assert eager_ligh["flash_ctg"].attrs["units"] == "flashes km-2 day-1"
    assert eager_ligh["ctop_height_km"].attrs["long_name"] == "Convective cloud depth"

    # 7) Mixed DataArray primary + NumPy half-level inputs under multi-slab & streaming
    with resource_budget("64B"):
        slab_np_half = conv_mod.diagnose_cape_cin(p, p_h.values, t, q, chunks={"y": 1})
    xr.testing.assert_allclose(slab_np_half["mucape"], eager_cape["mucape"])

    stream_np_half = conv_mod.diagnose_lightning(
        p,
        p_h.values,
        geom_h.values,
        geom,
        t,
        q,
        q,
        p_h.values,
        p_h.values,
        pgaw,
        cape,
        ldcum,
        ldland,
        kcbot,
        kctop,
        chunks={"level": 2, "y": 1},
        auto_stream=True,
    )
    xr.testing.assert_allclose(stream_np_half["flash_total"], eager_ligh["flash_total"])

    # 8) Plain dask.array.Array laziness (mixed & unknown NaN-chunk map_blocks fallback)
    import dask.array as da

    calls_before = len(calls)
    p_da_plain = da.from_array(p.values, chunks=(nlev, 1, nx))
    ph_da_plain = da.from_array(p_h.values, chunks=(nlev + 1, 1, nx))
    t_da_plain = da.from_array(t.values, chunks=(nlev, 1, nx))
    q_da_plain = da.from_array(q.values, chunks=(nlev, 1, nx))

    plain_lazy_cape = conv_mod.diagnose_cape_cin(
        p_da_plain, ph_da_plain, t_da_plain, q_da_plain, axis=0
    )
    assert is_dask_array(plain_lazy_cape["mucape"])
    # Mixed eager primary + plain dask.array.Array p_h
    mixed_plain_cape = conv_mod.diagnose_cape_cin(
        p.values, ph_da_plain, t.values, q.values, axis=0
    )
    assert is_dask_array(mixed_plain_cape["mucape"])
    # Mixed DataArray primary + plain dask.array.Array extra input
    mixed_da_plain = conv_mod.diagnose_cape_cin(p, ph_da_plain, t, q)
    assert is_dask_xarray(mixed_da_plain["mucape"])
    # Unknown NaN chunks across full/half/sfc without compute_chunk_sizes
    mask_y = da.from_array(np.ones(ny, dtype=bool), chunks=1)
    y_unknown = da.from_array(t.values, chunks=(nlev, 1, nx))[:, mask_y, :]
    ph_unknown = ph_da_plain[:, mask_y, :]
    q_unknown = q_da_plain[:, mask_y, :]
    sfc_unknown = da.from_array(pgaw.values, chunks=(1, nx))[mask_y, :]
    ld_unknown = da.from_array(ldland.values, chunks=(1, nx))[mask_y, :]
    edmf_unknown = conv_mod.diagnose_edmf_pbl(
        y_unknown,
        q_unknown,
        da.from_array(u.values, chunks=(nlev, 1, nx))[:, mask_y, :],
        da.from_array(v.values, chunks=(nlev, 1, nx))[:, mask_y, :],
        p_da_plain[:, mask_y, :],
        ph_unknown,
        da.from_array(geom.values, chunks=(nlev, 1, nx))[:, mask_y, :],
        ph_unknown,
        sfc_unknown,
        sfc_unknown,
        sfc_unknown,
        sfc_unknown,
        ld_unknown,
        axis=0,
    )
    assert is_dask_array(edmf_unknown["mflx"]) and any(
        np.isnan(c) for c in edmf_unknown["mflx"].chunks[1]
    )
    assert len(calls) == calls_before, (
        "Lazy Dask graphs must not execute eagerly before .compute()"
    )

    np.testing.assert_allclose(
        plain_lazy_cape["mucape"].compute(), eager_cape["mucape"].values
    )
    np.testing.assert_allclose(
        mixed_plain_cape["mucape"].compute(), eager_cape["mucape"].values
    )
    xr.testing.assert_allclose(mixed_da_plain["mucape"].compute(), eager_cape["mucape"])
    np.testing.assert_allclose(
        edmf_unknown["mflx"].compute(), eager_edmf["mflx"].values
    )


def _synthetic_native_column(
    dtype: Any, nlev: int = 8, ncol: int = 3
) -> dict[str, Any]:
    p_h_1d = np.linspace(5_000.0, 101_325.0, nlev + 1, dtype=np.float64)
    p_1d = 0.5 * (p_h_1d[:-1] + p_h_1d[1:])
    z_h_1d = np.maximum(0.0, 7500.0 * np.log(101_325.0 / p_h_1d))
    z_1d = 0.5 * (z_h_1d[:-1] + z_h_1d[1:])
    t_1d = np.maximum(200.0, 302.0 - 0.0072 * z_1d)
    q_1d = np.linspace(1e-5, 0.019, nlev, dtype=np.float64)
    q_1d[-2] = 0.0175
    g = 9.80665
    geom_1d = z_1d * g
    geom_h_1d = z_h_1d * g
    q_sen_1d = 1004.7 * t_1d + geom_1d

    def _tile_full(v: np.ndarray) -> np.ndarray:
        return np.broadcast_to(v[:, None], (nlev, ncol)).astype(dtype).copy()

    def _tile_half(v: np.ndarray) -> np.ndarray:
        return np.broadcast_to(v[:, None], (nlev + 1, ncol)).astype(dtype).copy()

    def _sfc(val: float) -> np.ndarray:
        return np.full(ncol, val, dtype=dtype)

    pfplcn_h = np.zeros((nlev + 1, ncol), dtype=dtype)
    pfplcn_h[2:, :] = 2.0e-4
    pfplcl_h = np.zeros((nlev + 1, ncol), dtype=dtype)
    pfplcl_h[3:, :] = 3.0e-4
    plu = _tile_full(np.where(t_1d < 273.15, 2.0e-4, 0.0))
    pmfu = _tile_full(np.linspace(0.0, 0.15, nlev))

    return {
        "nlev": nlev,
        "ncol": ncol,
        "p_ref": p_1d,
        "p": _tile_full(p_1d),
        "p_h": _tile_half(p_h_1d),
        "t": _tile_full(t_1d),
        "q": _tile_full(q_1d),
        "u": _tile_full(np.linspace(12.0, 2.0, nlev)),
        "v": _tile_full(np.linspace(-2.0, 1.0, nlev)),
        "geom": _tile_full(geom_1d),
        "geom_h": _tile_half(geom_h_1d),
        "q_sen": _tile_full(q_sen_1d),
        "vervel": _tile_full(np.full(nlev, -0.05)),
        "litot": _tile_full(np.zeros(nlev)),
        "q_hfl_sfc": _sfc(4.0e-5),
        "ahfs_sfc": _sfc(30.0),
        "kmfl_sfc": _sfc(0.08),
        "pblh": _sfc(700.0),
        "khfl": _sfc(-0.04),
        "kqfl": _sfc(-3.0e-5),
        "pgaw": _sfc(0.0002),
        "lat_rad": _sfc(0.25),
        "cape": _sfc(850.0),
        "rain": _sfc(1.5e-4),
        "ldland": np.array([True, False, True][:ncol], dtype=bool),
        "ldcum": np.ones(ncol, dtype=bool),
        "kcbot": np.full(ncol, nlev - 2, dtype=np.uint32),
        "kctop": np.full(ncol, 1, dtype=np.uint32),
        "kdpl": np.full(ncol, nlev - 1, dtype=np.uint32),
        "ktype": np.full(ncol, 1, dtype=np.uint8),
        "plu": plu,
        "pmfu": pmfu,
        "pfplcl": pfplcl_h,
        "pfplcn": pfplcn_h,
        "pqpfroz": _tile_full(np.full(nlev, 1.5e-4)),
    }


@pytest.mark.skipif(
    not _has_convection_native(),
    reason="compiled convection fullpos._fullpos_rs bindings not available",
)
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_native_convection_end_to_end(dtype: Any) -> None:
    dask = pytest.importorskip("dask")
    del dask
    import fullpos._fullpos_rs as rs

    # 1) Constants, diag config, NjktLevels
    c_def = fp_physics.ConvectionConstants()
    assert (
        c_def.is_default is True and c_def.lmfglac is True and c_def.overrides() == {}
    )
    assert c_def.edmf_dry_mflx_exp == 0.5
    c_noglac = fp_physics.ConvectionConstants(lmfglac=False, entrorg=1.2e-4)
    assert c_noglac.is_default is False and c_noglac.lmfglac is False
    assert c_noglac.overrides() == {"entrorg": 1.2e-4, "lmfglac": False}
    assert fp_physics.ConvectionConstants.from_mapping(c_noglac.to_dict()) == c_noglac
    assert c_def.replace(lmfglac=False, entrorg=1.2e-4) == c_noglac
    assert pickle.loads(pickle.dumps(c_noglac)) == c_noglac
    for bad_kw in (
        {"entrorg": -1.0},
        {"edmf_dry_mflx_exp": 0.0},
        {"edmf_dry_mflx_exp": -1.0},
    ):
        with pytest.raises(ValueError):
            fp_physics.ConvectionConstants(**bad_kw)

    cfg = fp_physics.ConvectionDiagConfig(
        entrainment_rate=2.0e-4, cape_threshold_j_kg=150.0
    )
    assert cfg.to_convection_constants().entrorg == 2.0e-4
    assert cfg.to_convection_constants().ligh_cape_min == 150.0
    assert pickle.loads(pickle.dumps(cfg)) == cfg

    col = _synthetic_native_column(dtype)
    njkt = fp_physics.compute_njkt_from_pressure(col["p_ref"])
    assert isinstance(njkt, fp_physics.NjktLevels)
    assert 0 <= njkt.njkt2 <= njkt.njkt1 < col["nlev"]
    assert fp_physics.NjktLevels.from_mapping(njkt.to_dict()) == njkt
    assert fp_physics.NO_LEVEL_U32 == 0xFFFF_FFFF

    # 2) Cell area & CAPE/CIN
    area = fp_physics.cell_area_km2(col["pgaw"])
    assert area.dtype == dtype and np.all(np.isfinite(area)) and np.all(area > 50.0)

    cape_res = fp_physics.diagnose_cape_cin(
        col["p"], col["p_h"], col["t"], col["q"], njkt=njkt, axis=0
    )
    assert cape_res["mucape"].dtype == dtype
    assert np.all(cape_res["mucape"] >= 0.0)

    # 3) Env init -> Base -> Ascent -> Cloud diag -> EDMF PBL
    env_res = fp_physics.diagnose_convective_env_init(
        col["t"],
        col["q"],
        col["q_sen"],
        col["geom"],
        col["geom_h"],
        col["p_h"],
        u_en=col["u"],
        v_en=col["v"],
        njkt2=njkt.njkt2,
        axis=0,
    )
    assert env_res["klab"].dtype == np.uint8 and env_res["t_enh"].shape == (
        col["nlev"],
        col["ncol"],
    )

    base_res = fp_physics.diagnose_convective_base(
        env_res["t_enh"],
        env_res["q_enh"],
        col["geom_h"],
        col["p_h"],
        col["q_hfl_sfc"],
        col["ahfs_sfc"],
        col["kmfl_sfc"],
        col["t"],
        col["q"],
        col["q_sen"],
        col["geom"],
        col["ldland"],
        njkt=njkt,
        conv_constants=c_noglac,
        axis=0,
    )
    assert base_res["ldcum"].dtype == bool and base_res["kcbot"].dtype == np.uint32

    asc_res = fp_physics.diagnose_convective_ascent(
        env_res["t_enh"],
        env_res["q_enh"],
        col["t"],
        col["q"],
        col["q_sen"],
        col["litot"],
        col["geom"],
        col["geom_h"],
        col["p"],
        col["p_h"],
        col["vervel"],
        env_res["t_u"],
        env_res["q_u"],
        env_res["l_u"],
        env_res["klab"],
        np.full(col["ncol"], 1.0, dtype=dtype),
        np.full(col["ncol"], 0.05, dtype=dtype),
        col["ldcum"],
        col["ktype"],
        col["kcbot"],
        col["kdpl"],
        njkt7=njkt.njkt7,
        conv_constants=c_noglac,
        axis=0,
    )
    assert asc_res["ktype"].dtype == np.uint8 and asc_res["lscvflag"].dtype == bool

    cdia_res = fp_physics.diagnose_convective_cloud_diag(
        asc_res["q_u"],
        asc_res["l_u"],
        asc_res["mfu"],
        col["rain"],
        col["kcbot"],
        col["kctop"],
        col["ldcum"],
        axis=0,
    )
    assert cdia_res["arprc"].dtype == dtype and cdia_res["ktopc"].dtype == np.uint32

    edmf_res = fp_physics.diagnose_edmf_pbl(
        col["t"],
        col["q"],
        col["u"],
        col["v"],
        col["p"],
        col["p_h"],
        col["geom"],
        col["geom_h"],
        col["pblh"],
        col["kmfl_sfc"],
        col["khfl"],
        col["kqfl"],
        col["ldland"],
        njkt=njkt,
        axis=0,
    )
    assert edmf_res["kpbltype"].dtype == np.uint8
    assert edmf_res["mflx"].shape == (col["nlev"] + 1, col["ncol"])

    # Dry convective PBL exponent sensitivity (0.5 default vs 2.0 legacy)
    nlev_d, ncol_d = 12, 2
    p_hd = np.broadcast_to(
        np.linspace(40_000.0, 101_325.0, nlev_d + 1, dtype=dtype)[:, None],
        (nlev_d + 1, ncol_d),
    ).copy()
    p_d = (0.5 * (p_hd[:-1] + p_hd[1:])).astype(dtype)
    z_hd = np.maximum(0.0, 7500.0 * np.log(101_325.0 / p_hd.astype(np.float64))).astype(
        dtype
    )
    z_d = (0.5 * (z_hd[:-1] + z_hd[1:])).astype(dtype)
    t_d = (300.0 - 0.0072 * z_d.astype(np.float64)).astype(dtype)
    t_d[-3:, :] += np.array([[0.3], [1.65], [3.0]], dtype=dtype)
    q_d = np.full((nlev_d, ncol_d), 0.002, dtype=dtype)
    u_d = np.broadcast_to(
        np.linspace(8.0, 4.0, nlev_d, dtype=dtype)[:, None], (nlev_d, ncol_d)
    ).copy()
    v_d = np.full((nlev_d, ncol_d), 1.0, dtype=dtype)
    geom_d = (z_d.astype(np.float64) * 9.80665).astype(dtype)
    geom_hd = (z_hd.astype(np.float64) * 9.80665).astype(dtype)
    pblh_d = np.full(ncol_d, 900.0, dtype=dtype)
    kmfl_d = np.full(ncol_d, 0.15, dtype=dtype)
    khfl_d = np.full(ncol_d, -0.18, dtype=dtype)
    kqfl_d = np.full(ncol_d, -1.0e-5, dtype=dtype)
    ldland_d = np.array([True, False], dtype=bool)
    edmf_dry_def = fp_physics.diagnose_edmf_pbl(
        t_d,
        q_d,
        u_d,
        v_d,
        p_d,
        p_hd,
        geom_d,
        geom_hd,
        pblh_d,
        kmfl_d,
        khfl_d,
        kqfl_d,
        ldland_d,
        axis=0,
    )
    edmf_dry_leg = fp_physics.diagnose_edmf_pbl(
        t_d,
        q_d,
        u_d,
        v_d,
        p_d,
        p_hd,
        geom_d,
        geom_hd,
        pblh_d,
        kmfl_d,
        khfl_d,
        kqfl_d,
        ldland_d,
        conv_constants=c_def.replace(edmf_dry_mflx_exp=2.0),
        axis=0,
    )
    assert np.all(edmf_dry_def["kpbltype"] == 1)
    assert not np.allclose(
        edmf_dry_def["mflx"], edmf_dry_leg["mflx"], rtol=1e-6, atol=0.0
    )

    # 4) Lightning across all 8 modes & streaming accumulator parity
    for mode in fp_physics.LIGHTNING_MODES:
        ligh_res = fp_physics.diagnose_lightning(
            col["p"],
            col["p_h"],
            col["geom_h"],
            col["geom"],
            col["t"],
            col["plu"],
            col["pmfu"],
            col["pfplcl"],
            col["pfplcn"],
            col["pgaw"],
            col["cape"],
            col["ldcum"],
            col["ldland"],
            col["kcbot"],
            col["kctop"],
            pqpfroz=col["pqpfroz"],
            mode=mode,
            axis=0,
        )
        assert ligh_res["flash_total"].dtype == dtype
        assert ligh_res["ldlinox"].dtype == bool
        assert np.all(np.isfinite(ligh_res["flash_total"]))

    streamed_ligh = fp_physics.diagnose_lightning(
        col["p"],
        col["p_h"],
        col["geom_h"],
        col["geom"],
        col["t"],
        col["plu"],
        col["pmfu"],
        col["pfplcl"],
        col["pfplcn"],
        col["pgaw"],
        col["cape"],
        col["ldcum"],
        col["ldland"],
        col["kcbot"],
        col["kctop"],
        pqpfroz=col["pqpfroz"],
        mode="lopez2016",
        chunks=3,
        auto_stream=True,
        axis=0,
    )
    single_ligh = fp_physics.diagnose_lightning(
        col["p"],
        col["p_h"],
        col["geom_h"],
        col["geom"],
        col["t"],
        col["plu"],
        col["pmfu"],
        col["pfplcl"],
        col["pfplcn"],
        col["pgaw"],
        col["cape"],
        col["ldcum"],
        col["ldland"],
        col["kcbot"],
        col["kctop"],
        pqpfroz=col["pqpfroz"],
        mode="lopez2016",
        auto_stream=False,
        axis=0,
    )
    np.testing.assert_allclose(
        streamed_ligh["flash_total"], single_ligh["flash_total"], rtol=1e-6
    )

    # Direct StreamingLightningAccumulator API smoke check
    acc = rs.StreamingLightningAccumulator(
        col["nlev"],
        col["ncol"],
        col["p_h"][-1],
        col["geom_h"][-1],
        col["pgaw"],
        col["cape"],
        col["ldcum"],
        col["ldland"],
        col["kcbot"],
        col["kctop"],
        mode="lopez2016",
        dtype=np.dtype(dtype).name,
    )
    assert acc.direction == "bottom_up"
    acc.feed_chunk(
        col["p"][4:8],
        col["t"][4:8],
        col["plu"][4:8],
        col["pmfu"][4:8],
        col["p_h"][4:8],
        col["geom_h"][4:8],
        col["geom"][4:8],
        col["pfplcl"][5:9],
        col["pfplcn"][5:9],
        4,
        8,
        pqpfroz=col["pqpfroz"][4:8],
    )
    assert not acc.all_done()
    acc.feed_chunk(
        col["p"][0:4],
        col["t"][0:4],
        col["plu"][0:4],
        col["pmfu"][0:4],
        col["p_h"][0:4],
        col["geom_h"][0:4],
        col["geom"][0:4],
        col["pfplcl"][1:5],
        col["pfplcn"][1:5],
        0,
        4,
        pqpfroz=col["pqpfroz"][0:4],
    )
    assert acc.all_done()
    np.testing.assert_allclose(
        acc.finalize()["flash_total"], single_ligh["flash_total"], rtol=1e-6
    )

    # 5) Lightning NOx (Ott2010 vs TM5 C-shape) + coupled lightning_and_nox + lazy Dask + .fp
    nox_ott = fp_physics.diagnose_lightning_nox(
        col["lat_rad"],
        col["p_h"],
        col["geom_h"],
        col["geom"],
        col["t"],
        col["ldland"],
        np.ones(col["ncol"], dtype=bool),
        col["kctop"],
        np.full(col["ncol"], 12.0, dtype=dtype),
        np.full(col["ncol"], 4.0, dtype=dtype),
        profile_mode="ott2010",
        axis=0,
    )
    nox_c = fp_physics.diagnose_lightning_nox(
        col["lat_rad"],
        col["p_h"],
        col["geom_h"],
        col["geom"],
        col["t"],
        col["ldland"],
        np.ones(col["ncol"], dtype=bool),
        col["kctop"],
        np.full(col["ncol"], 12.0, dtype=dtype),
        np.full(col["ncol"], 4.0, dtype=dtype),
        profile_mode="tm5_cshape",
        axis=0,
    )
    assert nox_ott["no_emission_3d"].shape == (col["nlev"], col["ncol"])
    assert nox_c["no_emission_2d"].dtype == dtype

    fullpos.register_xarray_accessor()
    p_da = xr.DataArray(col["p"], dims=("level", "col"), name="p")
    ph_da = xr.DataArray(col["p_h"], dims=("half_level", "col"), name="p_h")
    t_da = xr.DataArray(col["t"], dims=("level", "col"), name="t")
    q_da = xr.DataArray(col["q"], dims=("level", "col"), name="q")
    cape_fp = p_da.fp.diagnose_cape_cin(ph_da, t_da, q_da, njkt=njkt)
    cape_lazy = fp_physics.diagnose_cape_cin(
        p_da.chunk({"col": 2}), ph_da.chunk({"col": 2}), t_da, q_da, njkt=njkt
    )
    assert is_dask_xarray(cape_lazy["mucape"])
    xr.testing.assert_allclose(cape_lazy["mucape"].compute(), cape_fp["mucape"])

    ln_res = fp_physics.diagnose_lightning_and_nox(
        col["p"],
        col["p_h"],
        col["geom_h"],
        col["geom"],
        col["t"],
        col["plu"],
        col["pmfu"],
        col["pfplcl"],
        col["pfplcn"],
        col["pgaw"],
        col["lat_rad"],
        col["cape"],
        col["ldcum"],
        col["ldland"],
        col["kcbot"],
        col["kctop"],
        pqpfroz=col["pqpfroz"],
        mode="lopez2016",
        profile_mode="tm5_cshape",
        axis=0,
    )
    assert ln_res["no_emission_3d"].dtype == dtype and ln_res["ldlinox"].dtype == bool
