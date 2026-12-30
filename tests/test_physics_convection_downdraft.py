"""Tests for ``fullpos._physics.convection`` CY50R1 downdraft, LFS, and simplified updraft."""

from __future__ import annotations

import pathlib
import subprocess
import sys
from typing import Any

import numpy as np
import pytest
import xarray as xr

import fullpos._physics.convection as conv_mod
import fullpos.physics as fp_physics
import fullpos.xarray_accessor as xa  # noqa: F401
from fullpos._resource_budget import PlannerPolicy, ResourceBudget

sys.dont_write_bytecode = True

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent


def _has_downdraft_native() -> bool:
    try:
        import fullpos._fullpos_rs as rs
    except ImportError:
        return False
    return (
        hasattr(rs, "physics_diagnose_convective_lfs")
        and hasattr(rs, "physics_diagnose_convective_downdraft")
        and hasattr(rs, "physics_diagnose_simplified_updraft")
    )


def _wire_mock_physics_exports(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in (
        "diagnose_convective_lfs",
        "diagnose_convective_downdraft",
        "diagnose_simplified_updraft",
    ):
        monkeypatch.setitem(fp_physics._OBJECT_EXPORTS, name, ("._physics", name))
        monkeypatch.setattr(fp_physics, name, getattr(conv_mod, name), raising=False)


def _synthetic_convection_inputs(
    nlev: int = 12,
    ncol: int = 3,
    *,
    dtype: Any = np.float64,
) -> dict[str, np.ndarray]:
    from fullpos._physics.moist_thermo import diagnose_satur

    p_h = np.zeros((nlev + 1, ncol), dtype=np.float64)
    geom_h = np.zeros((nlev + 1, ncol), dtype=np.float64)
    s_enh = np.zeros((nlev + 1, ncol), dtype=np.float64)
    t_en = np.zeros((nlev, ncol), dtype=np.float64)
    t_enh = np.zeros((nlev, ncol), dtype=np.float64)
    p_full = np.zeros((nlev, ncol), dtype=np.float64)
    geom = np.zeros((nlev, ncol), dtype=np.float64)

    g = 9.80665
    cpd = 1004.709
    for k in range(nlev + 1):
        frac = k / float(nlev)
        ph = 5000.0 + (101000.0 - 5000.0) * frac
        zh = -7200.0 * np.log(ph / 101000.0)
        th = 215.0 + 82.0 * frac
        p_h[k, :] = ph
        geom_h[k, :] = g * zh
        s_enh[k, :] = cpd * th + g * zh

    for k in range(nlev):
        p_full[k, :] = 0.5 * (p_h[k, :] + p_h[k + 1, :])
        geom[k, :] = 0.5 * (geom_h[k, :] + geom_h[k + 1, :])
        tm = 215.0 + 82.0 * ((k + 0.5) / float(nlev))
        t_en[k, :] = tm
        t_enh[k, :] = tm

    q_sen = np.asarray(diagnose_satur(p_full, t_en, flag="cloud"), dtype=np.float64)
    q_enh = 0.50 * q_sen
    t_u = t_en - 1.5
    q_u = q_sen.copy()
    mfu = np.full((nlev, ncol), 0.25, dtype=np.float64)

    return {
        "p_h": p_h.astype(dtype),
        "geom_h": geom_h.astype(dtype),
        "s_enh": s_enh.astype(dtype),
        "t_en": t_en.astype(dtype),
        "t_enh": t_enh.astype(dtype),
        "q_enh": q_enh.astype(dtype),
        "q_sen": q_sen.astype(dtype),
        "geom": geom.astype(dtype),
        "t_u": t_u.astype(dtype),
        "q_u": q_u.astype(dtype),
        "mfu": mfu.astype(dtype),
    }


def test_downdraft_lazy_import_keeps_heavy_modules_unloaded() -> None:
    repo_src = REPO_ROOT / "src"
    code = f"""
import sys
sys.path.insert(0, {str(repo_src)!r})

import fullpos
assert "fullpos.physics" not in sys.modules
assert "fullpos._physics" not in sys.modules

import fullpos._physics.convection as conv
for name in ("diagnose_convective_lfs", "diagnose_convective_downdraft", "diagnose_simplified_updraft"):
    assert name in conv.__all__
    assert callable(getattr(conv, name))

blocked = sorted({{"xarray", "pandas", "dask", "fullpos._fullpos_rs"}} & set(sys.modules))
assert not blocked, f"Unexpected eager imports: {{blocked}}"
"""
    proc = subprocess.run(
        [sys.executable, "-B", "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout


def test_downdraft_validation_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(conv_mod, "load_native_fn", lambda name: lambda *a, **kw: None)

    arr3 = np.ones((3, 2))
    arr3_h = np.ones((4, 2))
    arr2 = np.ones((2, 2))
    arr2_h = np.ones((3, 2))
    sfc_f = np.ones(2)
    sfc_u32 = np.zeros(2, dtype=np.uint32)
    sfc_u8 = np.ones(2, dtype=np.uint8)
    sfc_b = np.ones(2, dtype=bool)
    klab3 = np.zeros((3, 2), dtype=np.uint8)

    with pytest.raises(ValueError, match="nlev >= 4"):
        conv_mod.diagnose_convective_lfs(
            arr3,
            arr3,
            arr3,
            arr3,
            arr3,
            arr3_h,
            arr3_h,
            arr3,
            arr3,
            sfc_f,
            sfc_f,
            sfc_u32,
            sfc_u32,
            sfc_u8,
            sfc_b,
            axis=0,
        )

    with pytest.raises(ValueError, match="nlev >= 3"):
        conv_mod.diagnose_convective_downdraft(
            arr2,
            arr2,
            arr2,
            arr2_h,
            arr2_h,
            arr2,
            arr2,
            arr2,
            arr2,
            arr2,
            arr2,
            sfc_f,
            sfc_b,
            axis=0,
        )

    with pytest.raises(ValueError, match="njkt3 must be >= 0"):
        conv_mod.diagnose_convective_downdraft(
            arr3,
            arr3,
            arr3,
            arr3_h,
            arr3_h,
            arr3,
            arr3,
            arr3,
            arr3,
            arr3,
            arr3,
            sfc_f,
            sfc_b,
            njkt3=-1,
            axis=0,
        )

    with pytest.raises(ValueError, match="k_jkstart must be >= 0"):
        conv_mod.diagnose_simplified_updraft(
            arr3,
            arr3,
            arr3_h,
            arr3_h,
            arr3,
            arr3_h,
            arr3,
            arr3,
            arr3,
            arr3,
            arr3,
            arr3,
            klab3,
            sfc_b,
            k_jkstart=-1,
            axis=0,
        )

    ds = xr.Dataset({"t_enh": (("level", "x"), arr3)})
    with pytest.raises(TypeError, match="not Dataset"):
        conv_mod.diagnose_convective_lfs(
            ds,
            arr3,
            arr3,
            arr3,
            arr3,
            arr3_h,
            arr3,
            arr3,
            arr3,
            sfc_f,
            sfc_f,
            sfc_u32,
            sfc_u32,
            sfc_u8,
            sfc_b,
        )


def test_downdraft_policy_budget_dask_and_accessor_contract(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dask_array = pytest.importorskip("dask.array")
    calls: list[str] = []

    def _fake_lfs(
        t_enh: np.ndarray,
        q_enh: np.ndarray,
        t_en: np.ndarray,
        q_sen: np.ndarray,
        geom: np.ndarray,
        geom_h: np.ndarray,
        p_h: np.ndarray,
        t_u: np.ndarray,
        q_u: np.ndarray,
        mfub: np.ndarray,
        prfl: np.ndarray,
        kcbot: np.ndarray,
        kctop: np.ndarray,
        ktype: np.ndarray,
        ldcum: np.ndarray,
        **kwargs: Any,
    ) -> dict[str, np.ndarray]:
        calls.append("lfs")
        nlev, ncol = t_enh.shape
        return {
            "prfl": prfl * 0.9,
            "t_d": t_enh - 2.0,
            "q_d": q_enh * 1.1,
            "mfd": np.full((nlev, ncol), -0.05, dtype=t_enh.dtype),
            "mfd_s": np.full((nlev, ncol), -1.0e4, dtype=t_enh.dtype),
            "mfd_q": np.full((nlev, ncol), -1.0e-4, dtype=t_enh.dtype),
            "dmf_dp": np.zeros((nlev, ncol), dtype=t_enh.dtype),
            "kdtop": np.full(ncol, 2, dtype=np.uint32),
            "lddraf": np.ones(ncol, dtype=bool),
        }

    def _fake_dd(
        t_enh: np.ndarray,
        q_enh: np.ndarray,
        geom: np.ndarray,
        geom_h: np.ndarray,
        p_h: np.ndarray,
        t_d: np.ndarray,
        q_d: np.ndarray,
        mfu: np.ndarray,
        mfd: np.ndarray,
        mfd_s: np.ndarray,
        mfd_q: np.ndarray,
        prfl: np.ndarray,
        lddraf: np.ndarray,
        **kwargs: Any,
    ) -> dict[str, np.ndarray]:
        calls.append("dd")
        nlev, ncol = t_enh.shape
        return {
            "prfl": prfl * 0.85,
            "t_d": t_d,
            "q_d": q_d,
            "mfd": mfd,
            "mfd_s": mfd_s,
            "mfd_q": mfd_q,
            "dmf_dp": np.zeros((nlev, ncol), dtype=t_enh.dtype),
            "dmf_de": np.zeros((nlev, ncol), dtype=t_enh.dtype),
            "mfd_de_rate": np.full((nlev, ncol), 1.0e-4, dtype=t_enh.dtype),
            "kine_d": np.full((nlev, ncol), 0.5, dtype=t_enh.dtype),
        }

    def _fake_up(
        q_enh: np.ndarray,
        geom: np.ndarray,
        geom_h: np.ndarray,
        p_h: np.ndarray,
        q_sen: np.ndarray,
        s_enh: np.ndarray,
        t_u: np.ndarray,
        q_u: np.ndarray,
        l_u: np.ndarray,
        wu2_h: np.ndarray,
        s_uh: np.ndarray,
        buo_h: np.ndarray,
        klab: np.ndarray,
        llgo_on: np.ndarray,
        **kwargs: Any,
    ) -> dict[str, Any]:
        calls.append("up")
        nlev, ncol = q_enh.shape
        return {
            "t_u": t_u,
            "q_u": q_u,
            "l_u": l_u + 1.0e-4,
            "wu2_h": wu2_h,
            "s_uh": s_uh,
            "buo_h": buo_h,
            "l_glac": np.zeros((nlev, ncol), dtype=q_enh.dtype),
            "q_prcv": np.zeros((nlev, ncol), dtype=q_enh.dtype),
            "klab": klab,
            "cape": np.full(ncol, 120.0, dtype=q_enh.dtype),
            "llgo_on": np.zeros(ncol, dtype=bool),
            "ldcum": np.ones(ncol, dtype=bool),
            "ldsc": np.zeros(ncol, dtype=bool),
            "kcbot": np.full(ncol, nlev - 2, dtype=np.uint32),
            "kbotsc": np.full(ncol, conv_mod.NO_LEVEL_U32, dtype=np.uint32),
            "kctop": np.full(ncol, 2, dtype=np.uint32),
            "kstup": np.full(ncol, nlev - 1, dtype=np.uint32),
        }

    registry = {
        "physics_diagnose_convective_lfs": _fake_lfs,
        "physics_diagnose_convective_downdraft": _fake_dd,
        "physics_diagnose_simplified_updraft": _fake_up,
    }
    monkeypatch.setattr(conv_mod, "load_native_fn", lambda name: registry[name])
    monkeypatch.setattr(conv_mod, "coerce_constants", lambda c: None)
    monkeypatch.setattr(conv_mod, "coerce_convection_constants", lambda c: None)
    _wire_mock_physics_exports(monkeypatch)

    nlev, ny, nx = 6, 2, 2
    full = np.ones((nlev, ny, nx), dtype=np.float32)
    half = np.ones((nlev + 1, ny, nx), dtype=np.float32)
    sfc_f = np.full((ny, nx), 2.0, dtype=np.float32)
    sfc_u32 = np.full((ny, nx), 4, dtype=np.uint32)
    sfc_u8 = np.ones((ny, nx), dtype=np.uint8)
    sfc_b = np.ones((ny, nx), dtype=bool)
    klab = np.ones((nlev, ny, nx), dtype=np.uint8)

    policy = PlannerPolicy(
        slab_min_chunk_bytes=64, slab_target_bytes=64, slab_budget_fraction=0.5
    )
    budget = ResourceBudget(max_mem="64 MiB", num_workers=1)

    da_full = xr.DataArray(full, dims=("level", "y", "x"))
    da_half = xr.DataArray(half, dims=("half_level", "y", "x"))
    da_sfc_f = xr.DataArray(sfc_f, dims=("y", "x"))
    da_sfc_u32 = xr.DataArray(sfc_u32, dims=("y", "x"))
    da_sfc_u8 = xr.DataArray(sfc_u8, dims=("y", "x"))
    da_sfc_b = xr.DataArray(sfc_b, dims=("y", "x"))
    da_klab = xr.DataArray(klab, dims=("level", "y", "x"))

    # DataArray .fp accessor with PlannerPolicy & slab chunking
    lfs_da = da_full.fp.diagnose_convective_lfs(
        da_full,
        da_full,
        da_full,
        da_full,
        da_half,
        da_half,
        da_full,
        da_full,
        da_sfc_f,
        da_sfc_f,
        da_sfc_u32,
        da_sfc_u32,
        da_sfc_u8,
        da_sfc_b,
        vertical_dim="level",
        half_level_dim="half_level",
        policy=policy,
    )
    assert lfs_da["mfd"].dtype == np.float32
    assert lfs_da["kdtop"].attrs["units"] == "1"
    np.testing.assert_allclose(lfs_da["prfl"].values, 1.8, rtol=1e-6)

    # Dataset .fp accessor for downdraft & simplified updraft
    ds = xr.Dataset(
        {
            "t_enh": da_full,
            "q_enh": da_full,
            "geom": da_full,
            "geom_h": da_half,
            "p_h": da_half,
            "s_enh": da_half,
            "q_sen": da_full,
            "t_d": da_full,
            "q_d": da_full,
            "mfu": da_full,
            "mfd": da_full * (-0.1),
            "mfd_s": da_full,
            "mfd_q": da_full,
            "prfl": da_sfc_f,
            "lddraf": da_sfc_b,
            "t_u": da_full,
            "q_u": da_full,
            "l_u": da_full * 0.0,
            "wu2_h": da_full,
            "s_uh": da_full,
            "buo_h": da_full,
            "klab": da_klab,
            "llgo_on": da_sfc_b,
        }
    )
    dd_ds = ds.fp.diagnose_convective_downdraft(
        vertical_dim="level",
        half_level_dim="half_level",
        policy=policy,
    )
    np.testing.assert_allclose(dd_ds["kine_d"].values, 0.5, rtol=1e-6)

    up_da = da_full.fp.diagnose_simplified_updraft(
        da_full,
        da_half,
        da_half,
        da_full,
        da_half,
        da_full,
        da_full,
        da_full * 0.0,
        da_full,
        da_full,
        da_full,
        da_klab,
        da_sfc_b,
        vertical_dim="level",
        half_level_dim="half_level",
        policy=policy,
    )
    np.testing.assert_allclose(up_da["cape"].values, 120.0, rtol=1e-6)

    up_ds = ds.fp.diagnose_simplified_updraft(
        vertical_dim="level",
        half_level_dim="half_level",
        policy=policy,
    )
    np.testing.assert_allclose(up_ds["cape"].values, 120.0, rtol=1e-6)

    # Dask lazy execution preserves laziness until compute()
    da_lazy = da_full.chunk({"level": -1, "y": 1, "x": 1})
    da_half_lazy = da_half.chunk({"half_level": -1, "y": 1, "x": 1})
    calls.clear()
    lfs_lazy = conv_mod.diagnose_convective_lfs(
        da_lazy,
        da_lazy,
        da_lazy,
        da_lazy,
        da_lazy,
        da_half_lazy,
        da_half_lazy,
        da_lazy,
        da_lazy,
        dask_array.from_array(sfc_f, chunks=(1, 1)),
        dask_array.from_array(sfc_f, chunks=(1, 1)),
        dask_array.from_array(sfc_u32, chunks=(1, 1)),
        dask_array.from_array(sfc_u32, chunks=(1, 1)),
        dask_array.from_array(sfc_u8, chunks=(1, 1)),
        dask_array.from_array(sfc_b, chunks=(1, 1)),
        vertical_dim="level",
        half_level_dim="half_level",
        budget=budget,
        policy=policy,
    )
    assert calls == []
    assert hasattr(lfs_lazy["mfd"].data, "dask")
    np.testing.assert_allclose(lfs_lazy["prfl"].compute().values, 1.8, rtol=1e-6)
    assert len(calls) == 4


@pytest.mark.skipif(
    not _has_downdraft_native(), reason="native downdraft bindings not compiled"
)
def test_native_convection_constants_downdraft_fields() -> None:
    cc_def = fp_physics.ConvectionConstants()
    assert cc_def.rmfdepss == pytest.approx(0.30)
    assert cc_def.dd_precip_flux_factor == pytest.approx(10.0)
    assert cc_def.dd_lfs_mix_frac == pytest.approx(0.5)
    assert cc_def.dd_max_entr_frac == pytest.approx(0.3)
    assert cc_def.dd_max_mf_up_frac == pytest.approx(0.75)
    assert cc_def.dd_t_min_k == pytest.approx(100.0)
    assert cc_def.dd_t_max_k == pytest.approx(400.0)
    assert cc_def.cupdra_entr_org_factor == pytest.approx(0.4)
    assert cc_def.cupdra_cldmax == pytest.approx(5.0e-3)
    assert cc_def.cupdra_precip_frac == pytest.approx(0.5)
    assert cc_def.cupdra_buo_weight == pytest.approx(1.0)
    assert cc_def.cupdra_drag_weight == pytest.approx(1.0)

    cc_custom = cc_def.replace(rmfdepss=0.18, dd_max_mf_up_frac=0.6)
    assert fp_physics.ConvectionConstants.from_mapping(cc_custom.to_dict()) == cc_custom
    assert cc_custom.overrides() == {"rmfdepss": 0.18, "dd_max_mf_up_frac": 0.6}

    with pytest.raises(ValueError, match="rmfdepss"):
        fp_physics.ConvectionConstants(rmfdepss=1.5)
    with pytest.raises(ValueError, match="dd_t_min_k < dd_t_max_k"):
        fp_physics.ConvectionConstants(dd_t_min_k=350.0, dd_t_max_k=300.0)


@pytest.mark.skipif(
    not _has_downdraft_native(), reason="native downdraft bindings not compiled"
)
def test_native_lfs_downdraft_and_simplified_updraft_parity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dask_array = pytest.importorskip("dask.array")
    _wire_mock_physics_exports(monkeypatch)

    nlev, ncol = 12, 3
    inp64 = _synthetic_convection_inputs(nlev, ncol, dtype=np.float64)
    inp32 = _synthetic_convection_inputs(nlev, ncol, dtype=np.float32)

    mfub64 = np.array([0.20, 0.20, 0.20], dtype=np.float64)
    prfl64 = np.array([5.0e-3, 5.0e-3, 0.0], dtype=np.float64)
    kcbot = np.array([10, 10, 10], dtype=np.uint32)
    kctop = np.array([2, 2, 2], dtype=np.uint32)
    ktype = np.array([1, 2, 1], dtype=np.uint8)
    ldcum = np.array([True, True, True], dtype=bool)

    cc = fp_physics.ConvectionConstants(rmfdepss=0.15)
    lfs64 = conv_mod.diagnose_convective_lfs(
        inp64["t_enh"],
        inp64["q_enh"],
        inp64["t_en"],
        inp64["q_sen"],
        inp64["geom"],
        inp64["geom_h"],
        inp64["p_h"],
        inp64["t_u"],
        inp64["q_u"],
        mfub64,
        prfl64,
        kcbot,
        kctop,
        ktype,
        ldcum,
        axis=0,
        conv_constants=cc,
    )
    assert list(lfs64["lddraf"]) == [True, True, False]
    assert lfs64["kdtop"][2] == conv_mod.NO_LEVEL_U32
    kt0 = int(lfs64["kdtop"][0])
    assert lfs64["mfd"][kt0, 0] == pytest.approx(-0.30 * 0.20)
    assert lfs64["mfd"][kt0, 1] == pytest.approx(-0.15 * 0.20)
    assert lfs64["prfl"][0] < prfl64[0]

    # f32 boundary matches f64 closely
    lfs32 = conv_mod.diagnose_convective_lfs(
        inp32["t_enh"],
        inp32["q_enh"],
        inp32["t_en"],
        inp32["q_sen"],
        inp32["geom"],
        inp32["geom_h"],
        inp32["p_h"],
        inp32["t_u"],
        inp32["q_u"],
        mfub64.astype(np.float32),
        prfl64.astype(np.float32),
        kcbot,
        kctop,
        ktype,
        ldcum,
        axis=0,
        conv_constants=cc,
    )
    assert lfs32["t_d"].dtype == np.float32
    np.testing.assert_allclose(lfs32["t_d"], lfs64["t_d"], rtol=1e-5, atol=1e-5)

    # Chain CUDLFSN -> CUDDRAFN (NumPy + xarray Dataset .fp + Dask parity)
    dd64 = conv_mod.diagnose_convective_downdraft(
        inp64["t_enh"],
        inp64["q_enh"],
        inp64["geom"],
        inp64["geom_h"],
        inp64["p_h"],
        lfs64["t_d"],
        lfs64["q_d"],
        inp64["mfu"],
        lfs64["mfd"],
        lfs64["mfd_s"],
        lfs64["mfd_q"],
        lfs64["prfl"],
        lfs64["lddraf"],
        dmf_dp_in=lfs64["dmf_dp"],
        axis=0,
        conv_constants=cc,
    )
    assert dd64["prfl"][2] == 0.0
    assert np.all(dd64["mfd"][:, 0] <= 0.0)
    assert np.all(dd64["kine_d"] >= 0.0)

    ds_dd = xr.Dataset(
        {
            "t_enh": (("level", "col"), inp64["t_enh"]),
            "q_enh": (("level", "col"), inp64["q_enh"]),
            "geom": (("level", "col"), inp64["geom"]),
            "geom_h": (("half_level", "col"), inp64["geom_h"]),
            "p_h": (("half_level", "col"), inp64["p_h"]),
            "t_d": (("level", "col"), lfs64["t_d"]),
            "q_d": (("level", "col"), lfs64["q_d"]),
            "mfu": (("level", "col"), inp64["mfu"]),
            "mfd": (("level", "col"), lfs64["mfd"]),
            "mfd_s": (("level", "col"), lfs64["mfd_s"]),
            "mfd_q": (("level", "col"), lfs64["mfd_q"]),
            "prfl": (("col",), lfs64["prfl"]),
            "lddraf": (("col",), lfs64["lddraf"]),
            "dmf_dp_in": (("level", "col"), lfs64["dmf_dp"]),
        }
    )
    dd_xr = ds_dd.fp.diagnose_convective_downdraft(
        dmf_dp_in=ds_dd["dmf_dp_in"],
        vertical_dim="level",
        half_level_dim="half_level",
        conv_constants=cc,
        policy=PlannerPolicy(slab_min_chunk_bytes=128, slab_target_bytes=128),
    )
    np.testing.assert_allclose(dd_xr["mfd"].values, dd64["mfd"], rtol=1e-13, atol=1e-14)
    np.testing.assert_allclose(
        dd_xr["kine_d"].values, dd64["kine_d"], rtol=1e-13, atol=1e-14
    )

    # CUPDRA simplified updraft: eager NumPy vs lazy Dask parity
    t_u_in = inp64["t_enh"].copy()
    q_u_in = inp64["q_enh"].copy()
    l_u_in = np.zeros_like(t_u_in)
    wu2_h_in = np.zeros_like(t_u_in)
    s_uh_in = inp64["s_enh"][:nlev].copy()
    buo_h_in = np.zeros_like(t_u_in)
    klab_in = np.zeros((nlev, ncol), dtype=np.uint8)
    t_u_in[-1, :] = inp64["t_enh"][-1, :] + 2.5
    q_u_in[-1, :] = inp64["q_sen"][-1, :] * 1.05
    s_uh_in[-1, :] = 1004.709 * t_u_in[-1, :] + inp64["geom_h"][nlev - 1, :]
    wu2_h_in[-1, :] = 1.5
    buo_h_in[-1, :] = 0.08
    klab_in[-1, :] = 1
    llgo_on = np.array([True, True, False], dtype=bool)

    up_eager = conv_mod.diagnose_simplified_updraft(
        inp64["q_enh"],
        inp64["geom"],
        inp64["geom_h"],
        inp64["p_h"],
        inp64["q_sen"],
        inp64["s_enh"],
        t_u_in,
        q_u_in,
        l_u_in,
        wu2_h_in,
        s_uh_in,
        buo_h_in,
        klab_in,
        llgo_on,
        axis=0,
    )
    assert up_eager["cape"][0] > 0.0
    assert up_eager["cape"][2] == 0.0

    up_lazy = conv_mod.diagnose_simplified_updraft(
        dask_array.from_array(inp64["q_enh"], chunks=(nlev, 1)),
        dask_array.from_array(inp64["geom"], chunks=(nlev, 1)),
        dask_array.from_array(inp64["geom_h"], chunks=(nlev + 1, 1)),
        dask_array.from_array(inp64["p_h"], chunks=(nlev + 1, 1)),
        dask_array.from_array(inp64["q_sen"], chunks=(nlev, 1)),
        dask_array.from_array(inp64["s_enh"], chunks=(nlev + 1, 1)),
        dask_array.from_array(t_u_in, chunks=(nlev, 1)),
        dask_array.from_array(q_u_in, chunks=(nlev, 1)),
        dask_array.from_array(l_u_in, chunks=(nlev, 1)),
        dask_array.from_array(wu2_h_in, chunks=(nlev, 1)),
        dask_array.from_array(s_uh_in, chunks=(nlev, 1)),
        dask_array.from_array(buo_h_in, chunks=(nlev, 1)),
        dask_array.from_array(klab_in, chunks=(nlev, 1)),
        dask_array.from_array(llgo_on, chunks=(1,)),
        axis=0,
    )
    np.testing.assert_allclose(
        up_lazy["cape"].compute(), up_eager["cape"], rtol=1e-13, atol=1e-14
    )
    np.testing.assert_allclose(
        up_lazy["l_u"].compute(), up_eager["l_u"], rtol=1e-13, atol=1e-14
    )
