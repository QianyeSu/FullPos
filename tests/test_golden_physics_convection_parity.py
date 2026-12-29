"""Offline parity gates against compiled official OpenIFS CY49R1 convection Golden fixtures."""

from __future__ import annotations

import functools
import pathlib
from typing import Any

import numpy as np
import pytest
from golden_reference import MAX_GOLDEN_FIXTURE_BYTES, load_golden_fixture

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
GOLDEN_DIR = REPO_ROOT / "tests" / "fixtures" / "golden"
PHYSICS_CONVECTION_FIXTURE_PATH = (
    GOLDEN_DIR / "openifs_cy49r1_physics_convection_v1.json"
)
EXPECTED_COMMIT = "cd4484bf471c6fb55c4c58e22846e837df9e9190"


def _has_convection_native() -> bool:
    try:
        import fullpos._fullpos_rs as rs
    except ImportError:
        return False
    return (
        hasattr(rs, "ConvectionConstants")
        and hasattr(rs, "NjktLevels")
        and hasattr(rs, "physics_diagnose_cape_cin")
        and hasattr(rs, "physics_diagnose_convective_ascent")
        and hasattr(rs, "physics_diagnose_edmf_pbl")
        and hasattr(rs, "physics_diagnose_lightning")
        and hasattr(rs, "physics_diagnose_lightning_nox")
    )


def _import_convection_api() -> tuple[Any, ...]:
    from fullpos.physics import (
        LIGHTNING_MODES,
        LINOX_PROFILE_MODES,
        NO_LEVEL_U32,
        ConvectionConstants,
        NjktLevels,
        cell_area_km2,
        compute_njkt_from_pressure,
        diagnose_cape_cin,
        diagnose_convective_ascent,
        diagnose_convective_base,
        diagnose_convective_cloud_diag,
        diagnose_convective_env_init,
        diagnose_edmf_pbl,
        diagnose_lightning,
        diagnose_lightning_and_nox,
        diagnose_lightning_nox,
    )

    return (
        ConvectionConstants,
        NjktLevels,
        NO_LEVEL_U32,
        LIGHTNING_MODES,
        LINOX_PROFILE_MODES,
        compute_njkt_from_pressure,
        cell_area_km2,
        diagnose_cape_cin,
        diagnose_convective_env_init,
        diagnose_convective_base,
        diagnose_edmf_pbl,
        diagnose_convective_ascent,
        diagnose_convective_cloud_diag,
        diagnose_lightning,
        diagnose_lightning_nox,
        diagnose_lightning_and_nox,
    )


def test_openifs_cy49r1_physics_convection_golden_fixture_valid() -> None:
    assert PHYSICS_CONVECTION_FIXTURE_PATH.is_file(), (
        f"Missing Golden fixture: {PHYSICS_CONVECTION_FIXTURE_PATH}"
    )
    assert PHYSICS_CONVECTION_FIXTURE_PATH.stat().st_size <= MAX_GOLDEN_FIXTURE_BYTES
    payload = load_golden_fixture(PHYSICS_CONVECTION_FIXTURE_PATH)
    prov = payload["provenance"]
    assert prov["upstream_version"] == "CY49R1"
    assert prov["upstream_commit_sha"] == EXPECTED_COMMIT
    assert (
        prov["generated_by"] == "tools/golden_drivers/gen_openifs_cy49r1_convection.py"
    )
    assert (
        prov["routine_or_api"] == "SUCUMF,SATUR,CUADJTQ,CUADJTQS,CUANCAPE2,CUININ,"
        "CUBASEN,CUBASMCN,CUENTR,CUASCN,CUCCDIA,VDFEIS,VDFHGHTN,"
        "CULIGHT,CULINOX"
    )


@functools.cache
def _load_cases() -> dict[str, Any]:
    return load_golden_fixture(PHYSICS_CONVECTION_FIXTURE_PATH)["cases"]


def _arr(values: Any, dt: np.dtype[Any]) -> np.ndarray:
    return np.ascontiguousarray(values, dtype=dt)


def _to_0idx(values: Any, no_level: int) -> np.ndarray:
    raw = np.asarray(values, dtype=np.int64)
    out = np.where(raw < 0, no_level, raw - 1)
    return np.ascontiguousarray(out, dtype=np.uint32)


def test_golden_convection_constants_and_njkt_parity() -> None:
    if not _has_convection_native():
        pytest.skip("compiled fullpos._fullpos_rs convection extension not available")
    ConvectionConstants, *_, compute_njkt_from_pressure, _cell_area = (
        _import_convection_api()[:7]
    )

    c_gold = _load_cases()["constants"]
    cc = ConvectionConstants()
    for field in (
        "entrorg",
        "entr_rh",
        "entshalp",
        "detrpen",
        "entstpc1",
        "entstpc2",
        "entstpc3",
        "entrdd",
        "rmfdeps",
        "rprcon",
        "rmfcmin",
        "rmflia",
        "rmfcfl",
        "rdepths",
        "rmincin",
        "rlmin",
    ):
        assert np.isclose(
            getattr(cc, field), float(c_gold[field]), rtol=1e-12, atol=0.0
        )

    assert np.isclose(
        cc.vdf_eis_sc_threshold_k, float(c_gold["reisthsc"]), rtol=1e-12, atol=0.0
    )
    assert np.isclose(
        cc.ligh_linox_scaling,
        float(c_gold["rchem_linox_scaling"]),
        rtol=1e-12,
        atol=0.0,
    )
    assert cc.lmfpen is bool(c_gold["lmfpen"])
    assert cc.lmfscv is bool(c_gold["lmfscv"])
    assert cc.lmfmid is bool(c_gold["lmfmid"])
    assert cc.lmfdd is bool(c_gold["lmfdd"])
    assert cc.lmfglac is bool(c_gold["lmfglac"])
    assert cc.lscvliq is bool(c_gold["lscvliq"])
    assert cc.lmfwetb is bool(c_gold["lmfwetb"])
    assert cc.ligh_cshape is bool(c_gold["lchem_cshape"])

    njkt = compute_njkt_from_pressure(
        np.asarray(c_gold["njkt_18lev_p_ref"], dtype=np.float64)
    )
    njkt_gold = c_gold["njkt_18lev"]
    for idx in range(1, 9):
        assert getattr(njkt, f"njkt{idx}") == int(njkt_gold[f"njkt{idx}"]) - 1


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_golden_cuancape2_parity(dtype: type[np.floating[Any]]) -> None:
    if not _has_convection_native():
        pytest.skip("compiled fullpos._fullpos_rs convection extension not available")
    _, NjktLevels, *_, diagnose_cape_cin = _import_convection_api()[:8]

    case = _load_cases()["cuancape2"]
    dt = np.dtype(dtype)
    is_f32 = dt == np.float32
    rtol = 5e-3 if is_f32 else 1e-11
    atol_j = 5.0 if is_f32 else 1e-9
    atol_p = 100.0 if is_f32 else 1e-9

    pap = _arr(case["pap"], dt)
    paph = _arr(case["paph"], dt)
    pt = _arr(case["pt"], dt)
    pq = _arr(case["pq"], dt)
    njkt = NjktLevels(
        njkt1=int(case["njkt1"]) - 1,
        njkt2=int(case["njkt2"]) - 1,
        njkt4=int(case["njkt4"]) - 1,
    )

    for ldphylin, gold_key in ((False, "nonlinear"), (True, "linear")):
        res = diagnose_cape_cin(pap, paph, pt, pq, njkt=njkt, ldphylin=ldphylin, axis=0)
        exp = case["golden"][gold_key]
        for key in (
            "cape_thetae",
            "mucape",
            "mlcape_50",
            "mlcape_100",
            "mucin",
            "mlcin_50",
            "mlcin_100",
        ):
            assert res[key].dtype == dt
            np.testing.assert_allclose(
                res[key], np.asarray(exp[key], dtype=np.float64), rtol=rtol, atol=atol_j
            )
        assert res["p_depl"].dtype == dt
        np.testing.assert_allclose(
            res["p_depl"],
            np.asarray(exp["p_depl"], dtype=np.float64),
            rtol=rtol,
            atol=atol_p,
        )


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_golden_cuinin_and_cubasen_parity(dtype: type[np.floating[Any]]) -> None:
    if not _has_convection_native():
        pytest.skip("compiled fullpos._fullpos_rs convection extension not available")
    (
        _,
        NjktLevels,
        NO_LEVEL_U32,
        _,
        _,
        _,
        _,
        _,
        diagnose_convective_env_init,
        diagnose_convective_base,
        *_,
    ) = _import_convection_api()

    case = _load_cases()["cuinin_cubasen"]
    dt = np.dtype(dtype)
    is_f32 = dt == np.float32
    rtol = 5e-3 if is_f32 else 1e-11
    atol = 1e-2 if is_f32 else 1e-10

    pten = _arr(case["pten"], dt)
    pqen = _arr(case["pqen"], dt)
    pqsen = _arr(case["pqsen"], dt)
    puen = _arr(case["puen"], dt)
    pven = _arr(case["pven"], dt)
    pgeo = _arr(case["pgeo"], dt)
    pgeoh = _arr(case["pgeoh"], dt)
    paph = _arr(case["paph"], dt)

    env = diagnose_convective_env_init(
        pten,
        pqen,
        pqsen,
        pgeo,
        pgeoh,
        paph,
        u_en=puen,
        v_en=pven,
        njkt2=int(case["njkt2"]) - 1,
        ldphylin=False,
        axis=0,
    )
    exp_ini = case["cuinin_golden"]
    for py_key, fort_key in (
        ("t_enh", "ptenh"),
        ("q_enh", "pqenh"),
        ("q_senh", "pqsenh"),
        ("t_u", "ptu"),
        ("q_u", "pqu"),
        ("u_u", "puu"),
        ("v_u", "pvu"),
        ("t_d", "ptu"),
        ("q_d", "pqu"),
        ("u_d", "puu"),
        ("v_d", "pvu"),
    ):
        assert env[py_key].dtype == dt
        np.testing.assert_allclose(
            env[py_key],
            np.asarray(exp_ini[fort_key], dtype=np.float64),
            rtol=rtol,
            atol=atol,
        )
    assert env["l_u"].dtype == dt
    np.testing.assert_array_equal(env["l_u"], np.zeros_like(env["l_u"]))
    np.testing.assert_array_equal(
        env["klab"], np.asarray(exp_ini["klab"], dtype=np.uint8)
    )

    njkt = NjktLevels(
        njkt1=int(case["njkt1"]) - 1,
        njkt2=int(case["njkt2"]) - 1,
        njkt6=int(case["njkt6"]) - 1,
    )
    pqhfl_sfc = _arr(case["pqhfl"][-1], dt)
    pahfs_sfc = _arr(case["pahfs"][-1], dt)
    pkmfl_sfc = _arr(case["pkmfl"], dt)
    ptenqa = _arr(case["ptenqa"], dt)
    ldland = np.ascontiguousarray(case["ldland"], dtype=np.bool_)

    nlev = int(case["nlev"])
    for kindex_0idx, ldmixs, gold_key in (
        (int(case["kindex_1idx"]) - 1, False, "ldmixs_false"),
        (int(case["kindex_1idx"]) - 1, True, "ldmixs_true"),
        (nlev - 1, False, "kindex_klev_ldmixs_false"),
        (nlev - 1, True, "kindex_klev_ldmixs_true"),
    ):
        base = diagnose_convective_base(
            env["t_enh"],
            env["q_enh"],
            pgeoh,
            paph,
            pqhfl_sfc,
            pahfs_sfc,
            pkmfl_sfc,
            pten,
            pqen,
            pqsen,
            pgeo,
            ldland,
            t_enqa=ptenqa,
            ldmixs=ldmixs,
            ldtdkmf=False,
            kindex=kindex_0idx,
            njkt=njkt,
            ldphylin=False,
            axis=0,
        )
        exp_b = case["cubasen_golden"][gold_key]
        for py_key, fort_key in (
            ("t_u", "ptu"),
            ("q_u", "pqu"),
            ("l_u", "plu"),
            ("wu2_h", "pwu2h"),
            ("w_ubase", "pwubase"),
            ("cape", "pcape"),
        ):
            assert base[py_key].dtype == dt
            np.testing.assert_allclose(
                base[py_key],
                np.asarray(exp_b[fort_key], dtype=np.float64),
                rtol=rtol,
                atol=1.0 if (is_f32 and py_key in ("wu2_h", "cape")) else atol,
            )
        if not is_f32:
            np.testing.assert_array_equal(
                base["ldcum"], np.asarray(exp_b["ldcum"], dtype=np.bool_)
            )
            np.testing.assert_array_equal(
                base["ldsc"], np.asarray(exp_b["ldsc"], dtype=np.bool_)
            )
            np.testing.assert_array_equal(
                base["klab"], np.asarray(exp_b["klab"], dtype=np.uint8)
            )
            np.testing.assert_array_equal(
                base["kcbot"], _to_0idx(exp_b["kcbot_1idx"], NO_LEVEL_U32)
            )
            np.testing.assert_array_equal(
                base["kbotsc"], _to_0idx(exp_b["kbotsc_1idx"], NO_LEVEL_U32)
            )
            np.testing.assert_array_equal(
                base["kctop"], _to_0idx(exp_b["kctop_1idx"], NO_LEVEL_U32)
            )
            np.testing.assert_array_equal(
                base["kdpl"], _to_0idx(exp_b["kdpl_1idx"], NO_LEVEL_U32)
            )


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_golden_vdfhghtn_edmf_pbl_parity(dtype: type[np.floating[Any]]) -> None:
    if not _has_convection_native():
        pytest.skip("compiled fullpos._fullpos_rs convection extension not available")
    ConvectionConstants, NjktLevels, NO_LEVEL_U32, *_, diagnose_edmf_pbl = (
        _import_convection_api()[:11]
    )

    case = _load_cases()["vdfhghtn"]
    dt = np.dtype(dtype)
    is_f32 = dt == np.float32
    rtol = 5e-3 if is_f32 else 1e-11
    atol = 1e-1 if is_f32 else 1e-9

    njkt_d = case["njkt"]
    njkt = NjktLevels(**{f"njkt{i}": int(njkt_d[f"njkt{i}"]) - 1 for i in range(1, 9)})

    common_args = (
        _arr(case["ptm1"], dt),
        _arr(case["pqm1"], dt),
        _arr(case["pum1"], dt),
        _arr(case["pvm1"], dt),
        _arr(case["papm1"], dt),
        _arr(case["paphm1"], dt),
        _arr(case["pgeom1"], dt),
        _arr(case["pgeoh"], dt),
        _arr(case["pblh"], dt),
        _arr(case["pkmfl"], dt),
        _arr(case["pkhfl"], dt),
        _arr(case["pkqfl"], dt),
        np.ascontiguousarray(case["ldland"], dtype=np.bool_),
    )
    common_kw: dict[str, Any] = {
        "slgsm1": _arr(case["pslgsm1"], dt),
        "qe": _arr(case["pqe"], dt),
        "ptmst": float(case["ptmst"]),
        "use_eis": False,
        "ldphylin": False,
        "njkt": njkt,
        "axis": 0,
    }

    res = diagnose_edmf_pbl(
        *common_args,
        conv_constants=ConvectionConstants(edmf_dry_mflx_exp=2.0),
        **common_kw,
    )
    exp = case["golden"]
    assert res["kpbltype"].dtype == np.uint8
    np.testing.assert_array_equal(
        res["kpbltype"], np.asarray(exp["kpbltype"], dtype=np.uint8)
    )
    assert list(res["kpbltype"]) == [0, 1, 2, 3]

    for py_key, fort_key in (
        ("zinv", "pzinv"),
        ("zcldbase", "pzcldbase"),
        ("khvfl", "pkhvfl"),
        ("eis", "peis"),
        ("mflx", "pmflx"),
        ("slg_uh", "pslguh"),
        ("qt_uh", "pqtuh"),
    ):
        assert res[py_key].dtype == dt
        np.testing.assert_allclose(
            res[py_key],
            np.asarray(exp[fort_key], dtype=np.float64),
            rtol=rtol,
            atol=5.0 if (is_f32 and py_key in ("zinv", "zcldbase", "slg_uh")) else atol,
        )
    if not is_f32:
        for py_key, fort_key in (
            ("kinv", "kinv_1idx"),
            ("kcldbase", "kcldbase_1idx"),
            ("kcldtop", "kcldtop_1idx"),
        ):
            np.testing.assert_array_equal(
                res[py_key], _to_0idx(exp[fort_key], NO_LEVEL_U32)
            )

    # Default edmf_dry_mflx_exp=0.5 (IFS Part IV Eq. 3.38) yields strictly higher dry mflx aloft
    res_def = diagnose_edmf_pbl(*common_args, **common_kw)
    np.testing.assert_array_equal(res_def["kpbltype"], res["kpbltype"])
    np.testing.assert_allclose(res_def["zinv"], res["zinv"], rtol=0.0, atol=0.0)
    nlev = int(common_args[0].shape[0])
    np.testing.assert_allclose(
        res_def["mflx"][nlev - 1], res["mflx"][nlev - 1], rtol=0.0, atol=0.0
    )

    g = 9.80665
    zcons10 = 3.0 / (g * float(case["ptmst"]))
    p_col1 = np.asarray(case["papm1"], dtype=np.float64)[:, 1]
    gh_col1 = np.asarray(case["pgeoh"], dtype=np.float64)[:, 1]
    zinv_1 = float(res_def["zinv"][1])
    mflx_bot_1 = float(res_def["mflx"][nlev - 1, 1])
    uncapped_count = 0
    for k in range(1, nlev - 1):
        z_k = float(gh_col1[k]) / g
        if z_k < zinv_1:
            zmfmax = float(p_col1[k] - p_col1[k - 1]) * zcons10
            frac = 1.0 - z_k / zinv_1
            expected_05 = min(
                mflx_bot_1
                * (float(gh_col1[k]) / float(gh_col1[nlev - 1]))
                * (frac**0.5),
                zmfmax,
            )
            np.testing.assert_allclose(
                float(res_def["mflx"][k, 1]),
                expected_05,
                rtol=5e-3 if is_f32 else 1e-11,
                atol=1e-4 if is_f32 else 1e-12,
            )
            if float(res_def["mflx"][k, 1]) < zmfmax - 1e-6:
                uncapped_count += 1
                assert float(res_def["mflx"][k, 1]) > float(res["mflx"][k, 1])
                if not is_f32:
                    np.testing.assert_allclose(
                        float(res_def["mflx"][k, 1]) / float(res["mflx"][k, 1]),
                        frac ** (-1.5),
                        rtol=1e-11,
                        atol=1e-12,
                    )
    assert uncapped_count >= 1


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_golden_cuascn_and_cuccdia_parity(dtype: type[np.floating[Any]]) -> None:
    if not _has_convection_native():
        pytest.skip("compiled fullpos._fullpos_rs convection extension not available")
    (
        ConvectionConstants,
        _,
        NO_LEVEL_U32,
        *_,
        diagnose_convective_ascent,
        diagnose_convective_cloud_diag,
    ) = _import_convection_api()[:13]

    case = _load_cases()["cuascn_cuccdia"]
    dt = np.dtype(dtype)
    is_f32 = dt == np.float32
    rtol = 5e-3 if is_f32 else 1e-11
    atol = 5e-2 if is_f32 else 1e-10

    inp = case["cuascn_inputs"]
    njkt7 = int(case["njkt"]["njkt7"]) - 1

    for lmfglac, gold_key in ((True, "lmfglac_true"), (False, "lmfglac_false")):
        cc = None if lmfglac else ConvectionConstants(lmfglac=False)
        res = diagnose_convective_ascent(
            _arr(inp["ptenh"], dt),
            _arr(inp["pqenh"], dt),
            _arr(inp["pten"], dt),
            _arr(inp["pqen"], dt),
            _arr(inp["pqsen"], dt),
            _arr(inp["plitot"], dt),
            _arr(inp["pgeo"], dt),
            _arr(inp["pgeoh"], dt),
            _arr(inp["pap"], dt),
            _arr(inp["paph"], dt),
            _arr(inp["pvervel"], dt),
            _arr(inp["ptu_in"], dt),
            _arr(inp["pqu_in"], dt),
            _arr(inp["plu_in"], dt),
            np.ascontiguousarray(inp["klab_in"], dtype=np.uint8),
            _arr(inp["pwubase"], dt),
            _arr(inp["pmfub_in"], dt),
            np.ascontiguousarray(inp["ldcum_in"], dtype=np.bool_),
            np.ascontiguousarray(inp["ktype_in"], dtype=np.uint8),
            _to_0idx(inp["kcbot_in_1idx"], NO_LEVEL_U32),
            _to_0idx(inp["kdpl_in_1idx"], NO_LEVEL_U32),
            ptsphy=float(inp["ptsphy"]),
            ldtdkmf=False,
            ldphylin=False,
            njkt7=njkt7,
            conv_constants=cc,
            axis=0,
        )
        exp = case["cuascn_golden"][gold_key]
        for py_key, fort_key in (
            ("t_u", "ptu"),
            ("q_u", "pqu"),
            ("l_u", "plu"),
            ("l_rain", "plrain"),
            ("mfu", "pmfu"),
            ("mfu_s", "pmfus"),
            ("mfu_q", "pmfuq"),
            ("mfu_l", "pmful"),
            ("lude", "plude"),
            ("mfude_rate", "pmfude_rate"),
            ("dmfup", "pdmfup"),
            ("dmfen", "pdmfen"),
            ("kine_u", "pkineu"),
            ("w_mean", "pwmean"),
        ):
            assert res[py_key].dtype == dt
            np.testing.assert_allclose(
                res[py_key],
                np.asarray(exp[fort_key], dtype=np.float64),
                rtol=rtol,
                atol=5.0 if (is_f32 and py_key in ("mfu_s", "kine_u")) else atol,
            )
        if not is_f32:
            np.testing.assert_array_equal(
                res["ktype"], np.asarray(exp["ktype"], dtype=np.uint8)
            )
            np.testing.assert_array_equal(
                res["ldcum"], np.asarray(exp["ldcum"], dtype=np.bool_)
            )
            np.testing.assert_array_equal(
                res["lscvflag"], np.asarray(exp["lscvflag"], dtype=np.bool_)
            )
            np.testing.assert_array_equal(
                res["klab"], np.asarray(exp["klab"], dtype=np.uint8)
            )
            np.testing.assert_array_equal(
                res["kcbot"], _to_0idx(exp["kcbot_1idx"], NO_LEVEL_U32)
            )
            np.testing.assert_array_equal(
                res["kctop"], _to_0idx(exp["kctop_1idx"], NO_LEVEL_U32)
            )

    # CUCCDIA on default LMFGLAC=True ascent outputs
    exp_def = case["cuascn_golden"]["lmfglac_true"]
    cc_inp = case["cuccdia_inputs"]
    for nradfr, kstep, gold_key in ((1, 0, "nradfr_1"), (4, 0, "nradfr_4_kstep_0")):
        cd = diagnose_convective_cloud_diag(
            _arr(exp_def["pqu"], dt),
            _arr(exp_def["plu"], dt),
            _arr(exp_def["pmfu"], dt),
            _arr(cc_inp["prain"], dt),
            _to_0idx(exp_def["kcbot_1idx"], NO_LEVEL_U32),
            _to_0idx(exp_def["kctop_1idx"], NO_LEVEL_U32),
            np.ascontiguousarray(exp_def["ldcum"], dtype=np.bool_),
            arprc_in=_arr(cc_inp["parprc_init"], dt),
            ktopc_in=_to_0idx(cc_inp["ktopc_init_1idx"], NO_LEVEL_U32),
            kbasec_in=_to_0idx(cc_inp["kbasec_init_1idx"], NO_LEVEL_U32),
            kstep=kstep,
            nradfr=nradfr,
            lecumf=True,
            leradi=True,
            ldphylin=False,
            axis=0,
        )
        exp_cd = case["cuccdia_golden"][gold_key]
        assert cd["arprc"].dtype == dt
        np.testing.assert_allclose(
            cd["arprc"],
            np.asarray(exp_cd["parprc"], dtype=np.float64),
            rtol=rtol,
            atol=1e-7 if is_f32 else 1e-12,
        )
        np.testing.assert_array_equal(
            cd["ktopc"], _to_0idx(exp_cd["ktopc_1idx"], NO_LEVEL_U32)
        )
        np.testing.assert_array_equal(
            cd["kbasec"], _to_0idx(exp_cd["kbasec_1idx"], NO_LEVEL_U32)
        )


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_golden_culight_all_8_modes_and_culinox_parity(
    dtype: type[np.floating[Any]],
) -> None:
    if not _has_convection_native():
        pytest.skip("compiled fullpos._fullpos_rs convection extension not available")
    (
        ConvectionConstants,
        _,
        NO_LEVEL_U32,
        LIGHTNING_MODES,
        _,
        _,
        _,
        _,
        _,
        _,
        _,
        _,
        _,
        diagnose_lightning,
        diagnose_lightning_nox,
        diagnose_lightning_and_nox,
    ) = _import_convection_api()

    case = _load_cases()["culight_culinox"]
    dt = np.dtype(dtype)
    is_f32 = dt == np.float32
    rtol = 5e-3 if is_f32 else 1e-11
    atol = 1e-3 if is_f32 else 1e-11

    pap = _arr(case["pap"], dt)
    paph = _arr(case["paph"], dt)
    paphi = _arr(case["paphi"], dt)
    paphif = _arr(case["paphif"], dt)
    pt = _arr(case["pt"], dt)
    plu = _arr(case["plu"], dt)
    pmfu = _arr(case["pmfu"], dt)
    pfplcl = _arr(case["pfplcl"], dt)
    pfplcn = _arr(case["pfplcn"], dt)
    pqpfroz = _arr(case["pqpfroz"], dt)
    pgaw = _arr(case["pgaw"], dt)
    pgelat = _arr(case["pgelat"], dt)
    pcape = _arr(case["pcape"], dt)
    ldcum = np.ascontiguousarray(case["ldcum"], dtype=np.bool_)
    ldland = np.ascontiguousarray(case["ldland"], dtype=np.bool_)
    kcbot = _to_0idx(case["kcbot_1idx"], NO_LEVEL_U32)
    kctop = _to_0idx(case["kctop_1idx"], NO_LEVEL_U32)

    configs: list[tuple[str, Any, str]] = [
        (LIGHTNING_MODES[m - 1], None, f"mode_{m}_lmfpen_true") for m in range(1, 9)
    ]
    configs.append(
        ("lopez2016", ConvectionConstants(lmfpen=False), "mode_6_lmfpen_false")
    )
    configs.append(
        ("lopez2005_v1", ConvectionConstants(lmfglac=False), "mode_1_lmfglac_false")
    )

    for mode_name, cc, gold_key in configs:
        res = diagnose_lightning(
            pap,
            paph,
            paphi,
            paphif,
            pt,
            plu,
            pmfu,
            pfplcl,
            pfplcn,
            pgaw,
            pcape,
            ldcum,
            ldland,
            kcbot,
            kctop,
            pqpfroz=pqpfroz,
            mode=mode_name,
            conv_constants=cc,
            axis=0,
        )
        exp = case["culight_golden"][gold_key]
        np.testing.assert_array_equal(
            res["ldlinox"], np.asarray(exp["ldlinox"], dtype=np.bool_)
        )
        for py_key, fort_key in (
            ("flash_total", "pligh_tot"),
            ("flash_ctg", "pligh_ctg"),
            ("ctop_height_km", "pctoph"),
            ("precip_max", "pprecmx"),
            ("cloud_ice_kg_m2", "pice"),
            ("cold_depth_km", "pcdepth"),
            ("mean_updraft_w", "pwmfu"),
            ("charge_rate", "pcharge"),
        ):
            assert res[py_key].dtype == dt
            np.testing.assert_allclose(
                res[py_key],
                np.asarray(exp[fort_key], dtype=np.float64),
                rtol=rtol,
                atol=atol,
            )

    # CULINOX: Ott2010 (all 4 regimes) & Tm5CShape
    mode6 = case["culight_golden"]["mode_6_lmfpen_true"]
    ldlinox_in = np.ascontiguousarray(mode6["ldlinox"], dtype=np.bool_)
    flash_tot_in = _arr(mode6["pligh_tot"], dt)
    flash_ctg_in = _arr(mode6["pligh_ctg"], dt)
    cc_linox = ConvectionConstants(ligh_linox_scaling=float(case["culinox_scaling"]))

    for profile_mode in ("ott2010", "tm5_cshape"):
        nox = diagnose_lightning_nox(
            pgelat,
            paph,
            paphi,
            paphif,
            pt,
            ldland,
            ldlinox_in,
            kctop,
            flash_tot_in,
            flash_ctg_in,
            profile_mode=profile_mode,
            conv_constants=cc_linox,
            axis=0,
        )
        exp_nox = case["culinox_golden"][profile_mode]
        for py_key, fort_key in (
            ("no_emission_3d", "pnoemi"),
            ("no_emission_2d", "pnoemi2d"),
        ):
            assert nox[py_key].dtype == dt
            np.testing.assert_allclose(
                nox[py_key],
                np.asarray(exp_nox[fort_key], dtype=np.float64),
                rtol=rtol,
                atol=1e-14 if is_f32 else 1e-18,
            )

    # Coupled CULIGHT + CULINOX parity
    coupled = diagnose_lightning_and_nox(
        pap,
        paph,
        paphi,
        paphif,
        pt,
        plu,
        pmfu,
        pfplcl,
        pfplcn,
        pgaw,
        pgelat,
        pcape,
        ldcum,
        ldland,
        kcbot,
        kctop,
        pqpfroz=pqpfroz,
        mode="lopez2016",
        profile_mode="tm5_cshape",
        conv_constants=cc_linox,
        axis=0,
    )
    np.testing.assert_allclose(
        coupled["flash_total"],
        np.asarray(mode6["pligh_tot"], dtype=np.float64),
        rtol=rtol,
        atol=atol,
    )
    np.testing.assert_allclose(
        coupled["no_emission_2d"],
        np.asarray(case["culinox_golden"]["tm5_cshape"]["pnoemi2d"], dtype=np.float64),
        rtol=rtol,
        atol=1e-14 if is_f32 else 1e-18,
    )


def test_golden_physics_convection_xarray_chunked_parity() -> None:
    if not _has_convection_native():
        pytest.skip("compiled fullpos._fullpos_rs convection extension not available")
    xr = pytest.importorskip("xarray")
    pytest.importorskip("dask.array")
    (
        ConvectionConstants,
        NjktLevels,
        NO_LEVEL_U32,
        _,
        _,
        _,
        _,
        diagnose_cape_cin,
        _,
        _,
        diagnose_edmf_pbl,
        _,
        _,
        diagnose_lightning,
        diagnose_lightning_nox,
        _,
    ) = _import_convection_api()
    cases = _load_cases()

    # 1. Chunked CAPE/CIN parity
    ccase = cases["cuancape2"]
    njkt = NjktLevels(
        njkt1=int(ccase["njkt1"]) - 1,
        njkt2=int(ccase["njkt2"]) - 1,
        njkt4=int(ccase["njkt4"]) - 1,
    )
    cape_chunked = diagnose_cape_cin(
        xr.DataArray(
            np.asarray(ccase["pap"], dtype=np.float64), dims=("level", "column")
        ).chunk({"column": 2}),
        xr.DataArray(
            np.asarray(ccase["paph"], dtype=np.float64), dims=("half_level", "column")
        ).chunk({"column": 2}),
        xr.DataArray(
            np.asarray(ccase["pt"], dtype=np.float64), dims=("level", "column")
        ).chunk({"column": 2}),
        xr.DataArray(
            np.asarray(ccase["pq"], dtype=np.float64), dims=("level", "column")
        ).chunk({"column": 2}),
        njkt=njkt,
        vertical_dim="level",
        half_level_dim="half_level",
        chunks={"column": 2},
    )
    for k in ("mucape", "mlcape_50", "mucin", "p_depl"):
        np.testing.assert_allclose(
            cape_chunked[k].values,
            ccase["golden"]["nonlinear"][k],
            rtol=1e-11,
            atol=1e-9,
        )

    # 2. Chunked EDMF PBL parity
    vcase = cases["vdfhghtn"]
    vnjkt = NjktLevels(
        **{f"njkt{i}": int(vcase["njkt"][f"njkt{i}"]) - 1 for i in range(1, 9)}
    )
    pbl_chunked = diagnose_edmf_pbl(
        xr.DataArray(
            np.asarray(vcase["ptm1"], dtype=np.float64), dims=("level", "column")
        ).chunk({"column": 2}),
        xr.DataArray(
            np.asarray(vcase["pqm1"], dtype=np.float64), dims=("level", "column")
        ).chunk({"column": 2}),
        xr.DataArray(
            np.asarray(vcase["pum1"], dtype=np.float64), dims=("level", "column")
        ).chunk({"column": 2}),
        xr.DataArray(
            np.asarray(vcase["pvm1"], dtype=np.float64), dims=("level", "column")
        ).chunk({"column": 2}),
        xr.DataArray(
            np.asarray(vcase["papm1"], dtype=np.float64), dims=("level", "column")
        ).chunk({"column": 2}),
        xr.DataArray(
            np.asarray(vcase["paphm1"], dtype=np.float64), dims=("half_level", "column")
        ).chunk({"column": 2}),
        xr.DataArray(
            np.asarray(vcase["pgeom1"], dtype=np.float64), dims=("level", "column")
        ).chunk({"column": 2}),
        xr.DataArray(
            np.asarray(vcase["pgeoh"], dtype=np.float64), dims=("half_level", "column")
        ).chunk({"column": 2}),
        xr.DataArray(
            np.asarray(vcase["pblh"], dtype=np.float64), dims=("column",)
        ).chunk({"column": 2}),
        xr.DataArray(
            np.asarray(vcase["pkmfl"], dtype=np.float64), dims=("column",)
        ).chunk({"column": 2}),
        xr.DataArray(
            np.asarray(vcase["pkhfl"], dtype=np.float64), dims=("column",)
        ).chunk({"column": 2}),
        xr.DataArray(
            np.asarray(vcase["pkqfl"], dtype=np.float64), dims=("column",)
        ).chunk({"column": 2}),
        xr.DataArray(
            np.asarray(vcase["ldland"], dtype=np.bool_), dims=("column",)
        ).chunk({"column": 2}),
        slgsm1=xr.DataArray(
            np.asarray(vcase["pslgsm1"], dtype=np.float64), dims=("level", "column")
        ).chunk({"column": 2}),
        ptmst=float(vcase["ptmst"]),
        use_eis=False,
        njkt=vnjkt,
        conv_constants=ConvectionConstants(edmf_dry_mflx_exp=2.0),
        vertical_dim="level",
        half_level_dim="half_level",
        chunks={"column": 2},
    )
    np.testing.assert_array_equal(pbl_chunked["kpbltype"].values, [0, 1, 2, 3])
    np.testing.assert_allclose(
        pbl_chunked["zinv"].values, vcase["golden"]["pzinv"], rtol=1e-11, atol=1e-9
    )
    np.testing.assert_allclose(
        pbl_chunked["mflx"].values, vcase["golden"]["pmflx"], rtol=1e-11, atol=1e-9
    )

    # 3. Chunked CULIGHT + CULINOX parity
    lcase = cases["culight_culinox"]
    dims = ("level", "column")
    hdims = ("half_level", "column")
    cdims = ("column",)
    lig_chunked = diagnose_lightning(
        xr.DataArray(np.asarray(lcase["pap"], dtype=np.float64), dims=dims).chunk(
            {"column": 3}
        ),
        xr.DataArray(np.asarray(lcase["paph"], dtype=np.float64), dims=hdims).chunk(
            {"column": 3}
        ),
        xr.DataArray(np.asarray(lcase["paphi"], dtype=np.float64), dims=hdims).chunk(
            {"column": 3}
        ),
        xr.DataArray(np.asarray(lcase["paphif"], dtype=np.float64), dims=dims).chunk(
            {"column": 3}
        ),
        xr.DataArray(np.asarray(lcase["pt"], dtype=np.float64), dims=dims).chunk(
            {"column": 3}
        ),
        xr.DataArray(np.asarray(lcase["plu"], dtype=np.float64), dims=dims).chunk(
            {"column": 3}
        ),
        xr.DataArray(np.asarray(lcase["pmfu"], dtype=np.float64), dims=dims).chunk(
            {"column": 3}
        ),
        xr.DataArray(np.asarray(lcase["pfplcl"], dtype=np.float64), dims=hdims).chunk(
            {"column": 3}
        ),
        xr.DataArray(np.asarray(lcase["pfplcn"], dtype=np.float64), dims=hdims).chunk(
            {"column": 3}
        ),
        xr.DataArray(np.asarray(lcase["pgaw"], dtype=np.float64), dims=cdims).chunk(
            {"column": 3}
        ),
        xr.DataArray(np.asarray(lcase["pcape"], dtype=np.float64), dims=cdims).chunk(
            {"column": 3}
        ),
        xr.DataArray(np.asarray(lcase["ldcum"], dtype=np.bool_), dims=cdims).chunk(
            {"column": 3}
        ),
        xr.DataArray(np.asarray(lcase["ldland"], dtype=np.bool_), dims=cdims).chunk(
            {"column": 3}
        ),
        xr.DataArray(_to_0idx(lcase["kcbot_1idx"], NO_LEVEL_U32), dims=cdims).chunk(
            {"column": 3}
        ),
        xr.DataArray(_to_0idx(lcase["kctop_1idx"], NO_LEVEL_U32), dims=cdims).chunk(
            {"column": 3}
        ),
        pqpfroz=xr.DataArray(
            np.asarray(lcase["pqpfroz"], dtype=np.float64), dims=dims
        ).chunk({"column": 3}),
        mode="lopez2016",
        vertical_dim="level",
        half_level_dim="half_level",
        chunks={"column": 3},
    )
    mode6 = lcase["culight_golden"]["mode_6_lmfpen_true"]
    np.testing.assert_allclose(
        lig_chunked["flash_total"].values, mode6["pligh_tot"], rtol=1e-11, atol=1e-11
    )

    nox_chunked = diagnose_lightning_nox(
        xr.DataArray(np.asarray(lcase["pgelat"], dtype=np.float64), dims=cdims).chunk(
            {"column": 3}
        ),
        xr.DataArray(np.asarray(lcase["paph"], dtype=np.float64), dims=hdims).chunk(
            {"column": 3}
        ),
        xr.DataArray(np.asarray(lcase["paphi"], dtype=np.float64), dims=hdims).chunk(
            {"column": 3}
        ),
        xr.DataArray(np.asarray(lcase["paphif"], dtype=np.float64), dims=dims).chunk(
            {"column": 3}
        ),
        xr.DataArray(np.asarray(lcase["pt"], dtype=np.float64), dims=dims).chunk(
            {"column": 3}
        ),
        xr.DataArray(np.asarray(lcase["ldland"], dtype=np.bool_), dims=cdims).chunk(
            {"column": 3}
        ),
        xr.DataArray(np.asarray(mode6["ldlinox"], dtype=np.bool_), dims=cdims).chunk(
            {"column": 3}
        ),
        xr.DataArray(_to_0idx(lcase["kctop_1idx"], NO_LEVEL_U32), dims=cdims).chunk(
            {"column": 3}
        ),
        xr.DataArray(
            np.asarray(mode6["pligh_tot"], dtype=np.float64), dims=cdims
        ).chunk({"column": 3}),
        xr.DataArray(
            np.asarray(mode6["pligh_ctg"], dtype=np.float64), dims=cdims
        ).chunk({"column": 3}),
        profile_mode="ott2010",
        conv_constants=ConvectionConstants(
            ligh_linox_scaling=float(lcase["culinox_scaling"])
        ),
        vertical_dim="level",
        half_level_dim="half_level",
        chunks={"column": 3},
    )
    np.testing.assert_allclose(
        nox_chunked["no_emission_2d"].values,
        lcase["culinox_golden"]["ott2010"]["pnoemi2d"],
        rtol=1e-11,
        atol=1e-18,
    )
