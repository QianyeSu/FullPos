"""Golden, xarray, Dask, NaN/inf, and constants tests for Issue #346 upper-level & multi-layer EDR."""

from __future__ import annotations

import functools
import pathlib
import pickle
import subprocess
import sys
from typing import Any

import numpy as np
import pytest
import xarray as xr
from golden_reference import MAX_GOLDEN_FIXTURE_BYTES, load_golden_fixture

sys.dont_write_bytecode = True

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
GOLDEN_PATH = (
    REPO_ROOT
    / "tests"
    / "fixtures"
    / "golden"
    / "openifs_cy50r1_turbulence_edr_v1.json"
)
EXPECTED_COMMIT = "19586bc5de41a2713a6f112bae071336b8792e0d"


def _has_turbulence_edr_native() -> bool:
    try:
        import fullpos._fullpos_rs as rs
    except ImportError:
        return False
    return all(
        hasattr(rs, name)
        for name in (
            "UpperLevelEdrConstants",
            "MultiLayerEdrConstants",
            "physics_diagnose_upper_level_edr",
            "physics_diagnose_multilayer_edr",
        )
    )


@functools.cache
def _load_cases() -> dict[str, Any]:
    return load_golden_fixture(GOLDEN_PATH)["cases"]


def _arr(values: Any, dt: np.dtype[Any]) -> np.ndarray:
    return np.ascontiguousarray(values, dtype=dt)


def test_lazy_imports_upper_and_multilayer_edr() -> None:
    repo_src = REPO_ROOT / "src"
    code = f"""
import sys
sys.path.insert(0, {str(repo_src)!r})
import fullpos
import fullpos.api
import fullpos.physics
blocked = sorted({{"numpy", "xarray", "dask", "pandas", "fullpos._fullpos_rs", "fullpos.xarray_accessor"}} & set(sys.modules))
assert not blocked, f"Unexpected eager imports: {{blocked}}"
for sym in (
    "UpperLevelEdrConstants",
    "UpperLevelEdrConstantsLike",
    "MultiLayerEdrConstants",
    "MultiLayerEdrConstantsLike",
    "coerce_upper_level_edr_constants",
    "coerce_multilayer_edr_constants",
    "diagnose_upper_level_edr",
    "diagnose_multilayer_edr",
):
    assert sym in fullpos.__all__, sym
    assert sym in fullpos.api.__all__, sym
    assert sym in fullpos.physics.__all__, sym
blocked_after = sorted({{"numpy", "xarray", "dask", "pandas", "fullpos._fullpos_rs", "fullpos.xarray_accessor"}} & set(sys.modules))
assert not blocked_after, f"Unexpected imports inspecting exports: {{blocked_after}}"
"""
    proc = subprocess.run(
        [sys.executable, "-B", "-c", code], capture_output=True, text=True, check=False
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout


def test_turbulence_edr_golden_fixture_valid() -> None:
    assert GOLDEN_PATH.is_file(), f"Missing Golden fixture: {GOLDEN_PATH}"
    assert GOLDEN_PATH.stat().st_size <= MAX_GOLDEN_FIXTURE_BYTES
    payload = load_golden_fixture(GOLDEN_PATH)
    prov = payload["provenance"]
    assert prov["upstream_version"] == "CY50R1"
    assert prov["upstream_commit_sha"] == EXPECTED_COMMIT
    assert prov["routine_or_api"] == "DIAG_TURB,TYPES_FPCAT,SUEDRD,FPEDRD_LL"
    assert (
        prov["generated_by"]
        == "tools/golden_drivers/gen_openifs_cy50r1_turbulence_edr.py"
    )
    cases = payload["cases"]
    assert "diag_turb" in cases and "suedrd_multilayer" in cases


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_golden_cy50r1_diag_turb_presets_and_branches_parity(
    dtype: type[np.floating[Any]],
) -> None:
    if not _has_turbulence_edr_native():
        pytest.skip(
            "compiled fullpos._fullpos_rs turbulence_edr extension not available"
        )
    from fullpos.physics import UpperLevelEdrConstants, diagnose_upper_level_edr

    case = _load_cases()["diag_turb"]
    dt = np.dtype(dtype)
    is_f32 = dt == np.float32
    rtol = 5e-4 if is_f32 else 1e-11
    atol = 1e-5 if is_f32 else 1e-12

    u = _arr(case["u"], dt)
    v = _arr(case["v"], dt)
    tud = _arr(case["tend_udif"], dt)
    tvd = _arr(case["tend_vdif"], dt)
    ugw = _arr(case["tenogw_u"], dt)
    vgw = _arr(case["tenogw_v"], dt)
    dcu = _arr(case["disscu"], dt)
    k_top = int(case["k_top_0idx"])

    gwd_kwargs = {
        "k_type": np.ascontiguousarray(case["ktype"], dtype=np.int32),
        "k_launch": int(case["k_launch_0idx"]),
        "k_heat_top": int(case["k_heat_top_0idx"]),
        "k_heat_bot": int(case["k_heat_bot_0idx"]),
        "tend_t": _arr(case["tend_t"], dt),
        "paph": _arr(case["paph"], dt),
    }

    # 1. Direct unmodified DIAG_TURB parity (Ko & Bechtold 2024 + TCo1279)
    for use_gwd, gkey in ((False, "legwwms_false"), (True, "legwwms_true")):
        res = diagnose_upper_level_edr(
            u,
            v,
            tud,
            tvd,
            ugw,
            vgw,
            dcu,
            k_top=k_top,
            axis=0,
            **(gwd_kwargs if use_gwd else {}),
        )
        assert res["edr_cat"].dtype == dt
        assert res["edr_mwt"].dtype == dt
        exp = case["direct_golden"][gkey]
        np.testing.assert_allclose(
            res["edr_cat"],
            np.asarray(exp["pedrp1"], dtype=np.float64),
            rtol=rtol,
            atol=atol,
        )
        np.testing.assert_allclose(
            res["edr_mwt"],
            np.asarray(exp["pedrp2"], dtype=np.float64),
            rtol=rtol,
            atol=atol,
        )

    # 2. All climatology x resolution x LLOPT_SEVTURB variants
    variants = case["variants_golden"]
    configs = (
        ("ko2024_tco1279_sevturb", "ko_bechtold_2024", "tco1279", True, True),
        ("ko2024_tco639_gwd", "ko_bechtold_2024", "tco639", False, True),
        ("sharman2017_tco1279_gwd", "sharman_2017", "tco1279", False, True),
        ("sharman2017_tco639_base", "sharman_2017", "tco639", False, False),
    )
    for label, clim, res_name, sev, use_gwd in configs:
        ec = UpperLevelEdrConstants.from_preset(clim, res_name)
        out = diagnose_upper_level_edr(
            u,
            v,
            tud,
            tvd,
            ugw,
            vgw,
            dcu,
            k_top=k_top,
            severe_turb_opt=sev,
            edr_constants=ec,
            axis=0,
            **(gwd_kwargs if use_gwd else {}),
        )
        exp = variants[label]
        np.testing.assert_allclose(
            out["edr_cat"],
            np.asarray(exp["pedrp1"], dtype=np.float64),
            rtol=rtol,
            atol=atol,
        )
        np.testing.assert_allclose(
            out["edr_mwt"],
            np.asarray(exp["pedrp2"], dtype=np.float64),
            rtol=rtol,
            atol=atol,
        )

    # 3. Ellrod-1 only (`LLCOMP_ELLR`) and 3D Frontogenesis MWT (`LLCOMP_F3D` + GWD)
    grad_kwargs = {
        "t": _arr(case["t"], dt),
        "p": _arr(case["pap"], dt),
        "geom": _arr(case["pgeo"], dt),
        "dudx": _arr(case["dudx"], dt),
        "dvdx": _arr(case["dvdx"], dt),
        "vor": _arr(case["vor"], dt),
        "div": _arr(case["div"], dt),
        "ri": _arr(case["ri"], dt),
    }
    out_ellr = diagnose_upper_level_edr(
        u,
        v,
        tud,
        tvd,
        ugw,
        vgw,
        dcu,
        k_top=k_top,
        compute_ellrod=True,
        axis=0,
        **grad_kwargs,
    )
    exp_ellr = variants["ko2024_tco1279_ellrod_only"]
    np.testing.assert_allclose(
        out_ellr["edr_cat"],
        np.asarray(exp_ellr["pedrp1"], dtype=np.float64),
        rtol=rtol,
        atol=atol,
    )
    np.testing.assert_allclose(
        out_ellr["edr_mwt"],
        np.asarray(exp_ellr["pedrp2"], dtype=np.float64),
        rtol=rtol,
        atol=atol,
    )
    np.testing.assert_allclose(
        out_ellr["ellrod1"],
        np.asarray(exp_ellr["ellrod1"], dtype=np.float64),
        rtol=rtol,
        atol=atol,
    )
    np.testing.assert_allclose(
        out_ellr["edr_ellrod"],
        np.asarray(exp_ellr["edr_ellrod"], dtype=np.float64),
        rtol=rtol,
        atol=atol,
    )

    k950 = int(case["k_950_0idx"])
    k850 = int(case["k_850_0idx"])
    f3d_kwargs = {
        "dtdx": _arr(case["dtdx"], dt),
        "dtdy": _arr(case["dtdy"], dt),
        "orog": _arr(case["porog"], dt),
        "orog_std": _arr(case["porogstd"], dt),
        "k_950": k950,
        "k_850": k850,
    }
    out_f3d = diagnose_upper_level_edr(
        u,
        v,
        tud,
        tvd,
        ugw,
        vgw,
        dcu,
        k_top=k_top,
        compute_ellrod=True,
        axis=0,
        **grad_kwargs,
        **f3d_kwargs,
        **gwd_kwargs,
    )
    exp_f3d = variants["ko2024_tco1279_f3d_gwd"]
    for key in ("edr_cat", "edr_mwt", "ellrod1", "edr_ellrod", "f3d_abs"):
        gold_key = {"edr_cat": "pedrp1", "edr_mwt": "pedrp2"}.get(key, key)
        np.testing.assert_allclose(
            out_f3d[key],
            np.asarray(exp_f3d[gold_key], dtype=np.float64),
            rtol=rtol,
            atol=atol,
        )

    # Equivalent uv_low path matches k_950 + k_850 path across all output fields
    uv_low_arr = np.maximum(
        np.hypot(u[k950], v[k950]), np.hypot(u[k850], v[k850])
    ).astype(dt)
    f3d_uvl_kwargs = dict(f3d_kwargs)
    f3d_uvl_kwargs.pop("k_950")
    f3d_uvl_kwargs.pop("k_850")
    f3d_uvl_kwargs["uv_low"] = uv_low_arr
    out_uvl = diagnose_upper_level_edr(
        u,
        v,
        tud,
        tvd,
        ugw,
        vgw,
        dcu,
        k_top=k_top,
        compute_ellrod=True,
        axis=0,
        **grad_kwargs,
        **f3d_uvl_kwargs,
        **gwd_kwargs,
    )
    eq_tol = 1e-6 if is_f32 else 1e-14
    for key in ("edr_cat", "edr_mwt", "ellrod1", "edr_ellrod", "f3d_abs"):
        np.testing.assert_allclose(out_uvl[key], out_f3d[key], rtol=eq_tol, atol=eq_tol)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_golden_cy50r1_suedrd_multilayer_parity(dtype: type[np.floating[Any]]) -> None:
    if not _has_turbulence_edr_native():
        pytest.skip(
            "compiled fullpos._fullpos_rs turbulence_edr extension not available"
        )
    from fullpos.physics import (
        LowLevelEdrConfig,
        diagnose_low_level_edr,
        diagnose_multilayer_edr,
    )

    case = _load_cases()["suedrd_multilayer"]
    dt = np.dtype(dtype)
    is_f32 = dt == np.float32
    rtol = 5e-4 if is_f32 else 1e-11
    atol = 1e-5 if is_f32 else 1e-12

    p_1d = _arr(case["p_1d"], dt)
    pres_2d = _arr(case["pres_2d"], dt)
    dfr = _arr(case["dfr"], dt)
    edr = _arr(case["edr"], dt)
    tke = _arr(case["tke"], dt)
    invritw = _arr(case["invritw"], dt)
    vvsq = _arr(case["vvsq"], dt)
    wnd = _arr(case["wnd"], dt)
    dut = _arr(case["dut"], dt)

    res_all = diagnose_multilayer_edr(
        pres_2d,
        dfr=dfr,
        edr=edr,
        tke=tke,
        invritw=invritw,
        vvsq=vvsq,
        wnd=wnd,
        dut=dut,
        axis=0,
    )
    exp_all = case["golden"]["all_7_indices"]
    for key in ("edrdc", "edrdc_high", "edrdc_medium", "edrdc_low"):
        assert res_all[key].dtype == dt
        np.testing.assert_allclose(
            res_all[key],
            np.asarray(exp_all[key], dtype=np.float64),
            rtol=rtol,
            atol=atol,
        )
    # Above PPRESH (rows 0, 1: 5000, 7169 Pa) outputs are strictly 0.0
    np.testing.assert_array_equal(res_all["edrdc"][:2], 0.0)

    # 1D uniform pressure layout parity
    res_1d = diagnose_multilayer_edr(
        p_1d,
        dfr=dfr,
        edr=edr,
        tke=tke,
        invritw=invritw,
        vvsq=vvsq,
        wnd=wnd,
        dut=dut,
        axis=0,
    )
    exp_1d = case["golden"]["uniform_1d_p_all_7"]
    for key in ("edrdc", "edrdc_high", "edrdc_medium", "edrdc_low"):
        np.testing.assert_allclose(
            res_1d[key], np.asarray(exp_1d[key], dtype=np.float64), rtol=rtol, atol=atol
        )

    # Low-level subset matches FPEDRD_LL in pure LOW layer
    res_low = diagnose_multilayer_edr(pres_2d, edr=edr, tke=tke, wnd=wnd, axis=0)
    exp_low = case["golden"]["low_subset_edr_tke_wnd"]
    for key in ("edrdc", "edrdc_high", "edrdc_medium", "edrdc_low"):
        np.testing.assert_allclose(
            res_low[key],
            np.asarray(exp_low[key], dtype=np.float64),
            rtol=rtol,
            atol=atol,
        )
    if not is_f32:
        ll = diagnose_low_level_edr(
            np.full(int(case["nlev"]), 500.0, dtype=np.float64),
            wind_speed=wnd,
            edr=edr,
            tke=tke,
            config=LowLevelEdrConfig(),
            axis=0,
        )
        np.testing.assert_allclose(res_low["edrdc"][11], ll[11], rtol=1e-13, atol=1e-13)


def test_turbulence_edr_nan_and_inf_propagation() -> None:
    if not _has_turbulence_edr_native():
        pytest.skip(
            "compiled fullpos._fullpos_rs turbulence_edr extension not available"
        )
    from fullpos.physics import diagnose_multilayer_edr, diagnose_upper_level_edr

    case_u = _load_cases()["diag_turb"]
    u0 = _arr(case_u["u"], np.dtype(np.float64))
    v0 = _arr(case_u["v"], np.dtype(np.float64))
    tud0 = _arr(case_u["tend_udif"], np.dtype(np.float64))
    tvd0 = _arr(case_u["tend_vdif"], np.dtype(np.float64))
    ugw0 = _arr(case_u["tenogw_u"], np.dtype(np.float64))
    vgw0 = _arr(case_u["tenogw_v"], np.dtype(np.float64))
    dcu0 = _arr(case_u["disscu"], np.dtype(np.float64))
    k_top = int(case_u["k_top_0idx"])

    for bad in (np.nan, np.inf, -np.inf):
        for name_idx in range(7):
            args = [x.copy() for x in (u0, v0, tud0, tvd0, ugw0, vgw0, dcu0)]
            args[name_idx][3, 1] = bad
            res = diagnose_upper_level_edr(*args, k_top=k_top, axis=0)
            assert np.isnan(res["edr_cat"][3, 1]), (
                f"bad={bad} in field {name_idx} was not NaN"
            )
            assert np.isfinite(res["edr_cat"][3, 0])

        # Ellrod & F3D non-finite propagation
        t = _arr(case_u["t"], np.dtype(np.float64))
        p = _arr(case_u["pap"], np.dtype(np.float64))
        geom = _arr(case_u["pgeo"], np.dtype(np.float64))
        dudx = _arr(case_u["dudx"], np.dtype(np.float64))
        dvdx = _arr(case_u["dvdx"], np.dtype(np.float64))
        vor = _arr(case_u["vor"], np.dtype(np.float64))
        div = _arr(case_u["div"], np.dtype(np.float64))
        ri = _arr(case_u["ri"], np.dtype(np.float64))
        dtdx = _arr(case_u["dtdx"], np.dtype(np.float64))
        dtdy = _arr(case_u["dtdy"], np.dtype(np.float64))
        orog = _arr(case_u["porog"], np.dtype(np.float64))
        orog_std = _arr(case_u["porogstd"], np.dtype(np.float64))

        ri_b = ri.copy()
        ri_b[4, 2] = bad
        out_ri = diagnose_upper_level_edr(
            u0,
            v0,
            tud0,
            tvd0,
            ugw0,
            vgw0,
            dcu0,
            k_top=k_top,
            compute_ellrod=True,
            t=t,
            p=p,
            geom=geom,
            dudx=dudx,
            dvdx=dvdx,
            vor=vor,
            div=div,
            ri=ri_b,
            axis=0,
        )
        assert np.isnan(out_ri["edr_ellrod"][4, 2])

        orog_b = orog.copy()
        orog_b[0] = bad
        out_og = diagnose_upper_level_edr(
            u0,
            v0,
            tud0,
            tvd0,
            ugw0,
            vgw0,
            dcu0,
            k_top=k_top,
            t=t,
            p=p,
            geom=geom,
            dudx=dudx,
            dvdx=dvdx,
            vor=vor,
            div=div,
            dtdx=dtdx,
            dtdy=dtdy,
            orog=orog_b,
            orog_std=orog_std,
            k_950=int(case_u["k_950_0idx"]),
            k_850=int(case_u["k_850_0idx"]),
            axis=0,
        )
        assert np.all(np.isnan(out_og["edr_mwt"][k_top:, 0]))
        assert np.all(np.isfinite(out_og["edr_mwt"][k_top:, 1]))

        # GWD non-finite heating propagation on k_type == 1 column
        tt_b = _arr(case_u["tend_t"], np.dtype(np.float64))
        tt_b[3, 0] = bad
        out_gwd = diagnose_upper_level_edr(
            u0,
            v0,
            tud0,
            tvd0,
            ugw0,
            vgw0,
            dcu0,
            k_top=k_top,
            k_type=np.ascontiguousarray(case_u["ktype"], dtype=np.int32),
            k_launch=int(case_u["k_launch_0idx"]),
            k_heat_top=int(case_u["k_heat_top_0idx"]),
            k_heat_bot=int(case_u["k_heat_bot_0idx"]),
            tend_t=tt_b,
            paph=_arr(case_u["paph"], np.dtype(np.float64)),
            axis=0,
        )
        assert np.isnan(out_gwd["edr_cat"][3, 0])
        assert np.isnan(out_gwd["edr_mwt"][3, 0])

    # Multi-layer NaN/±inf propagation
    case_m = _load_cases()["suedrd_multilayer"]
    pres = _arr(case_m["pres_2d"], np.dtype(np.float64))
    tke = _arr(case_m["tke"], np.dtype(np.float64))
    wnd = _arr(case_m["wnd"], np.dtype(np.float64))
    for bad in (np.nan, np.inf, -np.inf):
        p_b = pres.copy()
        p_b[5, 1] = bad
        res_pb = diagnose_multilayer_edr(p_b, tke=tke, wnd=wnd, axis=0)
        assert np.isnan(res_pb["edrdc"][5, 1])
        assert np.isnan(res_pb["edrdc_high"][1])
        assert np.isnan(res_pb["edrdc_medium"][1])
        assert np.isnan(res_pb["edrdc_low"][1])
        assert np.isfinite(res_pb["edrdc_high"][0])

        tke_b = tke.copy()
        tke_b[3, 2] = bad  # HIGH layer active
        res_tb = diagnose_multilayer_edr(pres, tke=tke_b, wnd=wnd, axis=0)
        assert np.isnan(res_tb["edrdc"][3, 2])
        assert np.isnan(res_tb["edrdc_high"][2])
        assert np.isfinite(res_tb["edrdc_low"][2])

        wnd_b = wnd.copy()
        wnd_b[11, 2] = bad  # LOW layer active
        res_wb = diagnose_multilayer_edr(pres, tke=tke, wnd=wnd_b, axis=0)
        assert np.isnan(res_wb["edrdc"][11, 2])
        assert np.isnan(res_wb["edrdc_low"][2])
        assert np.isfinite(res_wb["edrdc_high"][2])


def test_turbulence_edr_constants_exposure_validation_and_sensitivity() -> None:
    if not _has_turbulence_edr_native():
        pytest.skip(
            "compiled fullpos._fullpos_rs turbulence_edr extension not available"
        )
    from fullpos.physics import (
        MultiLayerEdrConstants,
        UpperLevelEdrConstants,
        diagnose_multilayer_edr,
        diagnose_upper_level_edr,
    )

    u_def = UpperLevelEdrConstants()
    assert u_def.is_default
    assert u_def == UpperLevelEdrConstants.from_preset("ko_bechtold_2024", "tco1279")
    assert u_def.overrides() == {}
    assert repr(u_def) == "UpperLevelEdrConstants()"
    assert UpperLevelEdrConstants.from_mapping(u_def.to_dict()) == u_def
    assert pickle.loads(pickle.dumps(u_def)) == u_def

    u_cus = u_def.replace(cat_scale=0.5, ev=(-15.0, -16.0, -5.5, -2.2, -3.1))
    assert not u_cus.is_default
    assert u_cus.overrides()["cat_scale"] == 0.5
    assert UpperLevelEdrConstants.from_mapping(u_cus.to_dict()) == u_cus
    assert pickle.loads(pickle.dumps(u_cus)) == u_cus
    zea, zb = u_cus.resolve_mapping()
    assert zea == u_cus.zea and zb == u_cus.zb

    m_def = MultiLayerEdrConstants()
    assert m_def.is_default
    assert m_def.overrides() == {}
    assert repr(m_def) == "MultiLayerEdrConstants()"
    assert MultiLayerEdrConstants.from_mapping(m_def.to_dict()) == m_def
    assert pickle.loads(pickle.dumps(m_def)) == m_def

    # Nested and flat mapping/replace equivalence
    m_nested = m_def.replace(p_delta_pa=4000.0, wnd={"combine": [False, True, True]})
    m_flat = MultiLayerEdrConstants.from_mapping(
        {"p_delta_pa": 4000.0, "wnd_combine": [False, True, True]}
    )
    assert m_nested == m_flat
    assert m_nested.wnd_combine == (False, True, True)
    assert m_nested.wnd["combine"] == (False, True, True)
    assert MultiLayerEdrConstants.from_mapping(m_nested.to_dict()) == m_nested
    assert pickle.loads(pickle.dumps(m_nested)) == m_nested

    for bad_call in (
        lambda: UpperLevelEdrConstants(c2=0.0),
        lambda: UpperLevelEdrConstants(sd=(1.0, 0.0, 1.0, 1.0, 1.0)),
        lambda: UpperLevelEdrConstants(ev=(-1.0, float("nan"), -1.0, -1.0, -1.0)),
        lambda: UpperLevelEdrConstants.from_preset("unknown", "tco1279"),
        lambda: UpperLevelEdrConstants.from_preset("sharman_2017", "tco999"),
        lambda: UpperLevelEdrConstants.from_mapping({"unknown_key": 1.0}),
        lambda: MultiLayerEdrConstants(p_high_med_pa=5000.0),
        lambda: MultiLayerEdrConstants(p_delta_pa=80000.0),
        lambda: MultiLayerEdrConstants(wnd_ratio=(-1.0, 1.0, 1.0)),
        lambda: MultiLayerEdrConstants(dfr={"delta": (1000.0, 1.0, 1.0)}),
        lambda: MultiLayerEdrConstants.from_mapping({"unknown_key": 1.0}),
    ):
        with pytest.raises((ValueError, TypeError)):
            bad_call()

    # Sensitivity checks
    case_u = _load_cases()["diag_turb"]
    res_base = diagnose_upper_level_edr(
        _arr(case_u["u"], np.dtype(np.float64)),
        _arr(case_u["v"], np.dtype(np.float64)),
        _arr(case_u["tend_udif"], np.dtype(np.float64)),
        _arr(case_u["tend_vdif"], np.dtype(np.float64)),
        _arr(case_u["tenogw_u"], np.dtype(np.float64)),
        _arr(case_u["tenogw_v"], np.dtype(np.float64)),
        _arr(case_u["disscu"], np.dtype(np.float64)),
        k_top=int(case_u["k_top_0idx"]),
        axis=0,
    )
    res_mod = diagnose_upper_level_edr(
        _arr(case_u["u"], np.dtype(np.float64)),
        _arr(case_u["v"], np.dtype(np.float64)),
        _arr(case_u["tend_udif"], np.dtype(np.float64)),
        _arr(case_u["tend_vdif"], np.dtype(np.float64)),
        _arr(case_u["tenogw_u"], np.dtype(np.float64)),
        _arr(case_u["tenogw_v"], np.dtype(np.float64)),
        _arr(case_u["disscu"], np.dtype(np.float64)),
        k_top=int(case_u["k_top_0idx"]),
        edr_constants=u_cus,
        axis=0,
    )
    assert not np.allclose(res_base["edr_cat"], res_mod["edr_cat"])

    case_m = _load_cases()["suedrd_multilayer"]
    p_m = _arr(case_m["p_1d"], np.dtype(np.float64))
    m_all_inputs = {
        k: _arr(case_m[k], np.dtype(np.float64))
        for k in ("dfr", "edr", "tke", "invritw", "vvsq", "wnd", "dut")
    }
    m_base = diagnose_multilayer_edr(p_m, **m_all_inputs, axis=0)
    for m_field, m_val in (
        ("p_high_top_pa", 15000.0),
        ("p_high_med_pa", 40000.0),
        ("p_med_low_pa", 75000.0),
        ("p_delta_pa", 4000.0),
        ("convert_edr_all", False),
        ("dfr", {"delta": (1.5, 1.5, 1.0)}),
        ("edr", {"delta": (-0.1, -0.1, -0.1)}),
        ("tke", {"ratio": (0.2, 0.2, 0.2)}),
        ("invritw", {"ratio": (0.5, 0.28, 0.15)}),
        ("vvsq", {"combine": (False, False, False)}),
        ("wnd", {"combine": (False, True, True)}),
        ("dut", {"delta": (-3.0, -3.0, -2.0)}),
        ("edrdc", {"ratio": (1.2, 1.2, 1.2)}),
    ):
        m_mod_cfg = m_def.replace(**{m_field: m_val})
        m_mod = diagnose_multilayer_edr(
            p_m, **m_all_inputs, constants=m_mod_cfg, axis=0
        )
        assert any(
            not np.allclose(m_base[out_k], m_mod[out_k])
            for out_k in ("edrdc", "edrdc_high", "edrdc_medium", "edrdc_low")
        ), f"MultiLayerEdrConstants field {m_field} had no observable effect"

    # Metadata/configuration fields preserved in to_dict/overrides and validated
    m_meta = MultiLayerEdrConstants(
        max_low_height_m=2500.0, bvf_threshold=2.0e-4, ri_threshold=5.0e-3
    )
    assert m_meta.overrides() == {
        "max_low_height_m": 2500.0,
        "bvf_threshold": 2.0e-4,
        "ri_threshold": 5.0e-3,
    }
    assert m_meta.to_dict()["max_low_height_m"] == 2500.0
    assert MultiLayerEdrConstants.from_mapping(m_meta.to_dict()) == m_meta
    for bad_meta in (
        {"max_low_height_m": 0.0},
        {"bvf_threshold": -1e-4},
        {"ri_threshold": float("nan")},
    ):
        with pytest.raises(ValueError):
            MultiLayerEdrConstants(**bad_meta)

    # Empty active-layer terms with edrdc.ratio[0] == 0.0 evaluates exp(edrdc.delta[0])
    m_zero_rat = m_def.replace(edrdc={"ratio": (0.0, 1.6, 1.56)})
    res_zero_rat = diagnose_multilayer_edr(
        np.array([[20000.0]], dtype=np.float64),
        edr=np.array([[0.3]], dtype=np.float64),
        constants=m_zero_rat,
        axis=0,
    )
    np.testing.assert_allclose(
        res_zero_rat["edrdc"][0, 0], np.exp(m_zero_rat.edrdc["delta"][0])
    )

    # Remaining UpperLevelEdrConstants sensitivity coverage across all fields
    t_u = _arr(case_u["t"], np.dtype(np.float64))
    p_u = _arr(case_u["pap"], np.dtype(np.float64))
    geom_u = _arr(case_u["pgeo"], np.dtype(np.float64))
    dudx_u = _arr(case_u["dudx"], np.dtype(np.float64))
    dvdx_u = _arr(case_u["dvdx"], np.dtype(np.float64))
    vor_u = _arr(case_u["vor"], np.dtype(np.float64))
    div_u = _arr(case_u["div"], np.dtype(np.float64))
    ri_u = _arr(case_u["ri"], np.dtype(np.float64))
    dtdx_u = _arr(case_u["dtdx"], np.dtype(np.float64))
    dtdy_u = _arr(case_u["dtdy"], np.dtype(np.float64))
    orog_u = _arr(case_u["porog"], np.dtype(np.float64))
    ostd_u = _arr(case_u["porogstd"], np.dtype(np.float64))
    kt_u = np.asarray(case_u["ktype"], dtype=np.int32)
    tt_u = _arr(case_u["tend_t"], np.dtype(np.float64))
    ph_u = _arr(case_u["paph"], np.dtype(np.float64))
    full_u_kw = {
        "k_top": int(case_u["k_top_0idx"]),
        "compute_ellrod": True,
        "severe_turb_opt": True,
        "t": t_u,
        "p": p_u,
        "geom": geom_u,
        "dudx": dudx_u,
        "dvdx": dvdx_u,
        "vor": vor_u,
        "div": div_u,
        "ri": ri_u,
        "dtdx": dtdx_u,
        "dtdy": dtdy_u,
        "orog": orog_u,
        "orog_std": ostd_u,
        "k_950": int(case_u["k_950_0idx"]),
        "k_850": int(case_u["k_850_0idx"]),
        "k_type": kt_u,
        "k_launch": int(case_u["k_launch_0idx"]),
        "k_heat_top": int(case_u["k_heat_top_0idx"]),
        "k_heat_bot": int(case_u["k_heat_bot_0idx"]),
        "tend_t": tt_u,
        "paph": ph_u,
        "axis": 0,
    }
    base_u_args = [
        _arr(case_u[k], np.dtype(np.float64))
        for k in ("u", "v", "tend_udif", "tend_vdif", "tenogw_u", "tenogw_v", "disscu")
    ]
    res_full_base = diagnose_upper_level_edr(*base_u_args, **full_u_kw)
    for u_field, u_val in (
        ("c1", -2.9),
        ("c2", 0.7),
        ("c_eps", 2.0),
        ("diss_exp", 0.4),
        ("cgwd_exp", 0.4),
        ("ellrod_scale", 0.5),
        ("edr_cap", 0.05),
        ("orog_max_m", 100.0),
        ("orog_std_min_m", 500.0),
        ("cgwd_heat_threshold", 1.0e6),
        ("cgwd_heat_offset", 5000.0),
        ("cgwd_tke_max", 0.01),
        ("ellrod_ri_floor", 10.0),
        ("ellrod_ri_num", 0.1),
        ("f3d_deltheta_min", 1.0),
        ("p_ref_pa", 80000.0),
        ("sev_sigma_obs", 1.5),
        ("sev_sigma_mod", 0.7),
        ("sev_mu_obs", -4.5),
        ("sev_mu_mod", -2.5),
        ("sd", (1.2, 1.5, 2.0, 0.8, 0.7)),
    ):
        u_mod = diagnose_upper_level_edr(
            *base_u_args,
            edr_constants=u_def.replace(**{u_field: u_val}),
            **full_u_kw,
        )
        assert any(
            not np.allclose(res_full_base[k], u_mod[k]) for k in res_full_base
        ), f"UpperLevelEdrConstants field {u_field} had no observable effect"


def test_turbulence_edr_edges_strides_and_errors() -> None:
    if not _has_turbulence_edr_native():
        pytest.skip(
            "compiled fullpos._fullpos_rs turbulence_edr extension not available"
        )
    from fullpos._fullpos_rs import physics_diagnose_upper_level_edr
    from fullpos.physics import diagnose_multilayer_edr, diagnose_upper_level_edr

    case_u = _load_cases()["diag_turb"]
    u = _arr(case_u["u"], np.dtype(np.float64))
    v = _arr(case_u["v"], np.dtype(np.float64))
    tud = _arr(case_u["tend_udif"], np.dtype(np.float64))
    tvd = _arr(case_u["tend_vdif"], np.dtype(np.float64))
    ugw = _arr(case_u["tenogw_u"], np.dtype(np.float64))
    vgw = _arr(case_u["tenogw_v"], np.dtype(np.float64))
    dcu = _arr(case_u["disscu"], np.dtype(np.float64))

    # ncol == 0
    empty_u = diagnose_upper_level_edr(
        *[np.empty((3, 0), dtype=np.float64) for _ in range(7)],
        k_top=0,
        axis=0,
    )
    assert empty_u["edr_cat"].shape == (3, 0)
    assert empty_u["edr_mwt"].shape == (3, 0)

    empty_m = diagnose_multilayer_edr(
        np.array([20000.0, 50000.0], dtype=np.float64),
        wnd=np.empty((2, 0), dtype=np.float64),
        axis=0,
    )
    assert empty_m["edrdc"].shape == (2, 0)
    assert empty_m["edrdc_high"].shape == (0,)

    # nlev == 1 and 1D (nlev,) inputs
    one_lvl_u = diagnose_upper_level_edr(
        u[:1, :1],
        v[:1, :1],
        tud[:1, :1],
        tvd[:1, :1],
        ugw[:1, :1],
        vgw[:1, :1],
        dcu[:1, :1],
        k_top=0,
        axis=0,
    )
    assert one_lvl_u["edr_cat"].shape == (1, 1)
    assert np.isfinite(one_lvl_u["edr_cat"][0, 0])

    one_d_u = diagnose_upper_level_edr(
        u[:, 0],
        v[:, 0],
        tud[:, 0],
        tvd[:, 0],
        ugw[:, 0],
        vgw[:, 0],
        dcu[:, 0],
        k_top=int(case_u["k_top_0idx"]),
        axis=0,
    )
    ref_all = diagnose_upper_level_edr(
        u, v, tud, tvd, ugw, vgw, dcu, k_top=int(case_u["k_top_0idx"]), axis=0
    )
    np.testing.assert_allclose(one_d_u["edr_cat"], ref_all["edr_cat"][:, 0])

    # F-contiguous and strided non-contiguous views match C-contiguous reference
    f_args = [np.asfortranarray(x)[:, ::2] for x in (u, v, tud, tvd, ugw, vgw, dcu)]
    res_strided = diagnose_upper_level_edr(
        *f_args, k_top=int(case_u["k_top_0idx"]), axis=0
    )
    np.testing.assert_allclose(res_strided["edr_cat"], ref_all["edr_cat"][:, ::2])

    case_m = _load_cases()["suedrd_multilayer"]
    p_m = _arr(case_m["pres_2d"], np.dtype(np.float64))
    wnd_m = _arr(case_m["wnd"], np.dtype(np.float64))
    res_m_full = diagnose_multilayer_edr(p_m, wnd=wnd_m, axis=0)
    res_m_strided = diagnose_multilayer_edr(
        np.asfortranarray(p_m)[:, ::2], wnd=np.asfortranarray(wnd_m)[:, ::2], axis=0
    )
    np.testing.assert_allclose(res_m_strided["edrdc"], res_m_full["edrdc"][:, ::2])
    one_d_m = diagnose_multilayer_edr(
        _arr(case_m["p_1d"], np.dtype(np.float64)), wnd=wnd_m[:, 0], axis=0
    )
    np.testing.assert_allclose(one_d_m["edrdc"], res_m_full["edrdc"][:, 0])

    # Invalid index, shape, and bool rejections (including raw PyO3 binding)
    with pytest.raises(TypeError):
        physics_diagnose_upper_level_edr(u, v, tud, tvd, ugw, vgw, dcu, k_top=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        diagnose_upper_level_edr(
            u, v, tud, tvd, ugw, vgw, dcu, k_top=u.shape[0], axis=0
        )
    with pytest.raises(ValueError):
        diagnose_upper_level_edr(
            u,
            v,
            tud,
            tvd,
            ugw,
            vgw,
            dcu,
            compute_ellrod=False,
            t=_arr(case_u["t"], np.dtype(np.float64)),
            p=_arr(case_u["pap"], np.dtype(np.float64)),
            geom=_arr(case_u["pgeo"], np.dtype(np.float64)),
            dudx=_arr(case_u["dudx"], np.dtype(np.float64)),
            dvdx=_arr(case_u["dvdx"], np.dtype(np.float64)),
            vor=_arr(case_u["vor"], np.dtype(np.float64)),
            div=_arr(case_u["div"], np.dtype(np.float64)),
            dtdx=_arr(case_u["dtdx"], np.dtype(np.float64)),
            dtdy=_arr(case_u["dtdy"], np.dtype(np.float64)),
            orog=_arr(case_u["porog"], np.dtype(np.float64)),
            orog_std=_arr(case_u["porogstd"], np.dtype(np.float64)),
            k_950=u.shape[0],
            k_850=0,
            axis=0,
        )
    with pytest.raises(ValueError):
        diagnose_upper_level_edr(
            u,
            v,
            tud,
            tvd,
            ugw,
            vgw,
            dcu,
            k_type=np.asarray(case_u["ktype"], dtype=np.int32),
            k_launch=u.shape[0],
            k_heat_top=1,
            k_heat_bot=2,
            tend_t=_arr(case_u["tend_t"], np.dtype(np.float64)),
            paph=_arr(case_u["paph"], np.dtype(np.float64)),
            axis=0,
        )
    with pytest.raises(ValueError):
        diagnose_upper_level_edr(
            u,
            v,
            tud,
            tvd,
            ugw,
            vgw,
            dcu,
            k_type=np.asarray(case_u["ktype"], dtype=np.int32),
            k_launch=5,
            k_heat_top=4,
            k_heat_bot=2,
            tend_t=_arr(case_u["tend_t"], np.dtype(np.float64)),
            paph=_arr(case_u["paph"], np.dtype(np.float64)),
            axis=0,
        )
    with pytest.raises(ValueError):
        diagnose_upper_level_edr(
            u,
            v,
            tud,
            tvd,
            ugw,
            vgw,
            dcu,
            k_type=np.asarray(case_u["ktype"], dtype=np.int32),
            k_launch=5,
            k_heat_top=1,
            k_heat_bot=2,
            tend_t=_arr(case_u["tend_t"], np.dtype(np.float64)),
            paph=_arr(case_u["paph"], np.dtype(np.float64))[:-1],
            axis=0,
        )
    with pytest.raises(ValueError):
        diagnose_multilayer_edr(p_m[:-1], wnd=wnd_m, axis=0)


def test_turbulence_edr_xarray_accessor_history_and_dask_parity() -> None:
    if not _has_turbulence_edr_native():
        pytest.skip(
            "compiled fullpos._fullpos_rs turbulence_edr extension not available"
        )
    pytest.importorskip("dask.array")
    import fullpos
    from fullpos.physics import diagnose_multilayer_edr, diagnose_upper_level_edr

    fullpos.register_xarray_accessor()
    case_u = _load_cases()["diag_turb"]
    u_np = _arr(case_u["u"], np.dtype(np.float64))
    v_np = _arr(case_u["v"], np.dtype(np.float64))
    tud_np = _arr(case_u["tend_udif"], np.dtype(np.float64))
    tvd_np = _arr(case_u["tend_vdif"], np.dtype(np.float64))
    ugw_np = _arr(case_u["tenogw_u"], np.dtype(np.float64))
    vgw_np = _arr(case_u["tenogw_v"], np.dtype(np.float64))
    dcu_np = _arr(case_u["disscu"], np.dtype(np.float64))
    k_top = int(case_u["k_top_0idx"])

    dims = ("level", "column")
    ds_u = xr.Dataset(
        {
            "u": (dims, u_np),
            "v": (dims, v_np),
            "tend_udif": (dims, tud_np),
            "tend_vdif": (dims, tvd_np),
            "tenogw_u": (dims, ugw_np),
            "tenogw_v": (dims, vgw_np),
            "disscu": (dims, dcu_np),
        }
    )
    out_ds = ds_u.fp.diagnose_upper_level_edr(
        k_top=k_top,
        edr_constants={"cat_scale": 0.55},
        vertical_dim="level",
    )
    assert "diagnose_upper_level_edr" in out_ds["edr_cat"].attrs.get("history", "")
    assert "cat_scale=0.55" in out_ds["edr_cat"].attrs.get("history", "")
    assert out_ds["edr_cat"].attrs["units"] == "m2/3 s-1"

    out_da = ds_u["u"].fp.diagnose_upper_level_edr(
        ds_u["v"],
        ds_u["tend_udif"],
        ds_u["tend_vdif"],
        ds_u["tenogw_u"],
        ds_u["tenogw_v"],
        ds_u["disscu"],
        k_top=k_top,
        edr_constants={"cat_scale": 0.55},
        vertical_dim="level",
    )
    np.testing.assert_allclose(out_da["edr_cat"].values, out_ds["edr_cat"].values)

    ds_u_dask = ds_u.chunk({"level": 5, "column": 2})
    out_dask = diagnose_upper_level_edr(
        ds_u_dask["u"],
        ds_u_dask["v"],
        ds_u_dask["tend_udif"],
        ds_u_dask["tend_vdif"],
        ds_u_dask["tenogw_u"],
        ds_u_dask["tenogw_v"],
        ds_u_dask["disscu"],
        k_top=k_top,
        edr_constants={"cat_scale": 0.55},
        vertical_dim="level",
    )
    np.testing.assert_allclose(out_dask["edr_cat"].values, out_ds["edr_cat"].values)

    # Multi-layer xarray & Dask parity
    case_m = _load_cases()["suedrd_multilayer"]
    ds_m = xr.Dataset(
        {
            "pressure": (dims, _arr(case_m["pres_2d"], np.dtype(np.float64))),
            "dfr": (dims, _arr(case_m["dfr"], np.dtype(np.float64))),
            "edr": (dims, _arr(case_m["edr"], np.dtype(np.float64))),
            "tke": (dims, _arr(case_m["tke"], np.dtype(np.float64))),
            "wnd": (dims, _arr(case_m["wnd"], np.dtype(np.float64))),
        }
    )
    out_m_ds = ds_m.fp.diagnose_multilayer_edr(
        constants={"p_delta_pa": 4000.0}, vertical_dim="level"
    )
    assert "diagnose_multilayer_edr" in out_m_ds["edrdc"].attrs.get("history", "")
    assert out_m_ds["edrdc_high"].dims == ("column",)

    out_m_da = ds_m["pressure"].fp.diagnose_multilayer_edr(
        dfr=ds_m["dfr"],
        edr=ds_m["edr"],
        tke=ds_m["tke"],
        wnd=ds_m["wnd"],
        constants={"p_delta_pa": 4000.0},
        vertical_dim="level",
    )
    for k in ("edrdc", "edrdc_high", "edrdc_medium", "edrdc_low"):
        np.testing.assert_allclose(out_m_da[k].values, out_m_ds[k].values)

    ds_m_dask = ds_m.chunk({"level": 6, "column": 2})
    out_m_dask = diagnose_multilayer_edr(
        ds_m_dask["pressure"],
        dfr=ds_m_dask["dfr"],
        edr=ds_m_dask["edr"],
        tke=ds_m_dask["tke"],
        wnd=ds_m_dask["wnd"],
        constants={"p_delta_pa": 4000.0},
        vertical_dim="level",
    )
    for k in ("edrdc", "edrdc_high", "edrdc_medium", "edrdc_low"):
        np.testing.assert_allclose(out_m_dask[k].values, out_m_ds[k].values)
