"""Offline parity gates against compiled OpenIFS CY50R1 surface-blending and
supersaturation / cloud saturation adjustment Golden fixtures."""

from __future__ import annotations

import functools
import pathlib
from typing import Any

import numpy as np
import pytest

from golden_reference import MAX_GOLDEN_FIXTURE_BYTES, load_golden_fixture

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
GOLDEN_DIR = REPO_ROOT / "tests" / "fixtures" / "golden"
FIXTURE_PATH = GOLDEN_DIR / "openifs_cy50r1_supersat_blending_v1.json"
EXPECTED_COMMIT = "19586bc5de41a2713a6f112bae071336b8792e0d"


def _has_native() -> bool:
    try:
        import fullpos._fullpos_rs as rs
    except ImportError:
        return False
    return all(
        hasattr(rs, name)
        for name in (
            "physics_diagnose_height_wind",
            "physics_diagnose_blending_wind",
            "physics_diagnose_cloud_supersatcheck",
            "physics_diagnose_supsat",
            "physics_diagnose_cloud_satadj",
        )
    )


@functools.lru_cache(maxsize=None)
def _load_cases() -> dict[str, Any]:
    return load_golden_fixture(FIXTURE_PATH)["cases"]


def _arr(values: Any, dt: np.dtype[Any]) -> np.ndarray:
    return np.ascontiguousarray(values, dtype=dt)


def test_openifs_cy50r1_supersat_blending_golden_fixture_valid() -> None:
    assert FIXTURE_PATH.is_file(), f"Missing Golden fixture: {FIXTURE_PATH}"
    assert FIXTURE_PATH.stat().st_size <= MAX_GOLDEN_FIXTURE_BYTES
    payload = load_golden_fixture(FIXTURE_PATH)
    prov = payload["provenance"]
    assert prov["upstream_version"] == "CY50R1"
    assert prov["upstream_commit_sha"] == EXPECTED_COMMIT
    assert (
        prov["generated_by"]
        == "tools/golden_drivers/gen_openifs_cy50r1_supersat_blending.py"
    )
    cases = payload["cases"]
    for key in (
        "vdfvint",
        "vdffblend",
        "cloud_supersatcheck",
        "supsat",
        "cloud_satadj",
    ):
        assert key in cases and cases[key], f"Missing case group {key!r}"


@pytest.mark.parametrize("dtype", [np.float64, np.float32], ids=["f64", "f32"])
def test_vdfvint_cy50r1_golden_parity(dtype: Any) -> None:
    if not _has_native():
        pytest.skip("native extension does not expose CY50R1 supersat/blending symbols")
    from fullpos.physics import diagnose_height_wind

    case = _load_cases()["vdfvint"]
    dt = np.dtype(dtype)
    u = _arr(case["u"], dt)
    v = _arr(case["v"], dt)
    geop = _arr(case["geopotential"], dt)
    rtol, atol = (1e-11, 1e-12) if dt == np.float64 else (1e-5, 1e-5)

    for label, entry in case["golden"].items():
        got = diagnose_height_wind(u, v, geop, height_m=float(entry["pzz"]), axis=0)
        assert got["u_z"].dtype == dt
        assert got["v_z"].dtype == dt
        np.testing.assert_allclose(
            got["u_z"],
            _arr(entry["u_z"], np.dtype(np.float64)),
            rtol=rtol,
            atol=atol,
            equal_nan=True,
            err_msg=f"{label}: u_z",
        )
        np.testing.assert_allclose(
            got["v_z"],
            _arr(entry["v_z"], np.dtype(np.float64)),
            rtol=rtol,
            atol=atol,
            equal_nan=True,
            err_msg=f"{label}: v_z",
        )


@pytest.mark.parametrize("dtype", [np.float64, np.float32], ids=["f64", "f32"])
def test_vdffblend_cy50r1_golden_parity(dtype: Any) -> None:
    if not _has_native():
        pytest.skip("native extension does not expose CY50R1 supersat/blending symbols")
    from fullpos.physics import diagnose_blending_wind

    case = _load_cases()["vdffblend"]
    dt = np.dtype(dtype)
    u = _arr(case["u"], dt)
    v = _arr(case["v"], dt)
    geop = _arr(case["geopotential"], dt)
    bheight = _arr(case["blending_height"], dt)
    uc = _arr(case["u_curr"], dt)
    vc = _arr(case["v_curr"], dt)
    rtol, atol = (1e-11, 1e-12) if dt == np.float64 else (1e-5, 1e-5)

    got_curr = diagnose_blending_wind(
        u, v, geop, bheight, u_curr=uc, v_curr=vc, axis=0
    )
    assert got_curr.dtype == dt
    np.testing.assert_allclose(
        got_curr,
        _arr(case["golden_with_currents"], np.dtype(np.float64)),
        rtol=rtol,
        atol=atol,
        equal_nan=True,
    )

    got_zero = diagnose_blending_wind(u, v, geop, bheight, axis=0)
    assert got_zero.dtype == dt
    np.testing.assert_allclose(
        got_zero,
        _arr(case["golden_zero_currents"], np.dtype(np.float64)),
        rtol=rtol,
        atol=atol,
        equal_nan=True,
    )


@pytest.mark.parametrize("dtype", [np.float64, np.float32], ids=["f64", "f32"])
def test_cloud_supersatcheck_cy50r1_golden_parity(dtype: Any) -> None:
    if not _has_native():
        pytest.skip("native extension does not expose CY50R1 supersat/blending symbols")
    from fullpos.physics import diagnose_cloud_supersatcheck

    case = _load_cases()["cloud_supersatcheck"]
    dt = np.dtype(dtype)
    t = _arr(case["t"], dt)
    q = _arr(case["q"], dt)
    a = _arr(case["a"], dt)
    p = _arr(case["p"], dt)
    ps = _arr(case["ps"], dt)
    is_f32 = dt == np.float32
    rtol = 1e-4 if is_f32 else 1e-11
    atol_t = 1e-3 if is_f32 else 1e-12
    atol_q = 1e-6 if is_f32 else 1e-12

    for kft in (1, 2, 3):
        got = diagnose_cloud_supersatcheck(
            t,
            q,
            a,
            p,
            ps,
            dt=float(case["dt"]),
            phase_partition=kft,
        )
        exp = case["golden"][f"kftliqice_{kft}"]
        for key, atol in (
            ("t_adj", atol_t),
            ("q_adj", atol_q),
            ("a_adj", 1e-5 if is_f32 else 1e-12),
            ("ql_adj", atol_q),
            ("qi_adj", atol_q),
        ):
            assert got[key].dtype == dt
            np.testing.assert_allclose(
                got[key],
                _arr(exp[key], np.dtype(np.float64)),
                rtol=rtol,
                atol=atol,
                equal_nan=True,
                err_msg=f"kftliqice={kft}: {key}",
            )


@pytest.mark.parametrize("dtype", [np.float64, np.float32], ids=["f64", "f32"])
def test_supsat_cy50r1_golden_parity(dtype: Any) -> None:
    if not _has_native():
        pytest.skip("native extension does not expose CY50R1 supersat/blending symbols")
    from fullpos.physics import diagnose_supsat

    case = _load_cases()["supsat"]
    dt = np.dtype(dtype)
    is_f32 = dt == np.float32
    rtol = 1e-4 if is_f32 else 1e-11
    atol_t = 1e-6 if is_f32 else 1e-12
    atol_q = 1e-9 if is_f32 else 1e-12

    for label, entry in case["golden"].items():
        top_level = int(entry["ncldtop"]) - 1
        got = diagnose_supsat(
            _arr(case["t"], dt),
            _arr(case["q"], dt),
            _arr(case["a"], dt),
            _arr(case["p"], dt),
            _arr(case["p_h"], dt),
            pcen_t=_arr(case["pcen_t"], dt),
            pcen_q=_arr(case["pcen_q"], dt),
            pcen_a=_arr(case["pcen_a"], dt),
            pten_t=_arr(case["pten_t_in"], dt),
            pten_q=_arr(case["pten_q_in"], dt),
            pten_a=_arr(case["pten_a_in"], dt),
            pten_ql=_arr(case["pten_ql_in"], dt),
            pten_qi=_arr(case["pten_qi_in"], dt),
            dt=float(case["dt"]),
            top_level=top_level,
            axis=0,
        )
        for key, atol in (
            ("ptent", atol_t),
            ("ptenq", atol_q),
            ("ptena", 1e-8 if is_f32 else 1e-12),
            ("ptenql", atol_q),
            ("ptenqi", atol_q),
        ):
            assert got[key].dtype == dt
            np.testing.assert_allclose(
                got[key],
                _arr(entry[key], np.dtype(np.float64)),
                rtol=rtol,
                atol=atol,
                equal_nan=True,
                err_msg=f"{label}: {key}",
            )


@pytest.mark.parametrize("dtype", [np.float64, np.float32], ids=["f64", "f32"])
def test_cloud_satadj_cy50r1_golden_parity(dtype: Any) -> None:
    if not _has_native():
        pytest.skip("native extension does not expose CY50R1 supersat/blending symbols")
    from fullpos.physics import diagnose_cloud_satadj

    case = _load_cases()["cloud_satadj"]
    dt = np.dtype(dtype)
    is_f32 = dt == np.float32
    rtol = 1e-3 if is_f32 else 1e-11
    atol_t = 1e-6 if is_f32 else 1e-12
    atol_q = 1e-9 if is_f32 else 1e-12

    for label, entry in case["golden"].items():
        top_level = int(entry["ncldtop"]) - 1
        got = diagnose_cloud_satadj(
            _arr(case["p"], dt),
            _arr(case["p_h"], dt),
            _arr(case["t"], dt),
            _arr(case["q"], dt),
            _arr(case["a"], dt),
            _arr(case["ql"], dt),
            _arr(case["qi"], dt),
            cml_t=_arr(case["cml_t"], dt),
            cml_q=_arr(case["cml_q"], dt),
            cml_a=_arr(case["cml_a"], dt),
            cml_l=_arr(case["cml_l"], dt),
            cml_i=_arr(case["cml_i"], dt),
            hrsw=_arr(case["hrsw"], dt),
            hrlw=_arr(case["hrlw"], dt),
            vdf_t=_arr(case["vdf_t"], dt),
            vdf_q=_arr(case["vdf_q"], dt),
            ludeli_q=_arr(case["ludeli_q"], dt),
            ludeli_t=_arr(case["ludeli_t"], dt),
            vervel=_arr(case["vervel"], dt),
            dt=float(case["dt"]),
            top_level=top_level,
            axis=0,
        )
        for key, atol in (
            ("ptend_loc_t", atol_t),
            ("ptend_loc_q", atol_q),
            ("ptend_loc_a", 1e-8 if is_f32 else 1e-12),
            ("ptend_loc_l", atol_q),
            ("ptend_loc_i", atol_q),
        ):
            assert got[key].dtype == dt
            np.testing.assert_allclose(
                got[key],
                _arr(entry[key], np.dtype(np.float64)),
                rtol=rtol,
                atol=atol,
                equal_nan=True,
                err_msg=f"{label}: {key}",
            )
