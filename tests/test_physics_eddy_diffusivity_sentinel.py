"""Regression tests for ``k_inv=NO_LEVEL_U32`` sentinel handling in ``diagnose_eddy_diffusivity``."""

from __future__ import annotations

import json
import pathlib
import sys
from typing import Any

import numpy as np
import pytest

import fullpos.physics as fp_physics

sys.dont_write_bytecode = True

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
CY50R1_FIXTURE_PATH = (
    REPO_ROOT / "tests" / "fixtures" / "golden" / "openifs_cy50r1_upgrades_v1.json"
)


def _has_eddy_native() -> bool:
    try:
        import fullpos._fullpos_rs as rs
    except ImportError:
        return False
    return hasattr(rs, "physics_diagnose_eddy_diffusivity") and hasattr(
        rs, "physics_diagnose_edmf_pbl"
    )


def _load_vdfexcu_integer_pa() -> dict[str, Any]:
    payload = json.loads(CY50R1_FIXTURE_PATH.read_text(encoding="utf-8"))
    return payload["cases"]["vdfexcu"]["integer_pa"]


def _call_vdfexcu_with_kinv(
    case: dict[str, Any],
    dt: np.dtype[Any],
    k_inv: Any,
    *,
    pbl_type_override: np.ndarray | None = None,
) -> dict[str, Any]:
    g = case["golden"]["ndiff2_upper1000"]
    ed = fp_physics.EddyDiffusivityConstants(
        lrdiff_strato=bool(g["lrdiff_strato"]),
        ndiff_strato=int(g["ndiff_strato"]),
        trop_press_diff_pa=float(g["trop_press_diff_pa"]),
        rdiff_strato_upper_pa=float(g["rdiff_strato_upper_pa"]),
        plam=float(case["plam"]),
    )
    pbl_type = (
        pbl_type_override
        if pbl_type_override is not None
        else np.asarray(case["kpbltype"], dtype=np.uint8)
    )
    return fp_physics.diagnose_eddy_diffusivity(
        np.ascontiguousarray(case["u"], dtype=dt),
        np.ascontiguousarray(case["v"], dtype=dt),
        np.ascontiguousarray(case["t"], dtype=dt),
        np.ascontiguousarray(case["q"], dtype=dt),
        np.ascontiguousarray(case["papm1"], dtype=dt),
        np.ascontiguousarray(case["geom1"], dtype=dt),
        np.ascontiguousarray(case["cptgz"], dtype=dt),
        np.ascontiguousarray(case["paphm1"], dtype=dt),
        np.ascontiguousarray(case["geoh"], dtype=dt),
        np.ascontiguousarray(case["z0mm"], dtype=dt),
        np.ascontiguousarray(case["kmfl"], dtype=dt),
        np.ascontiguousarray(case["khfl"], dtype=dt),
        np.ascontiguousarray(case["kqfl"], dtype=dt),
        np.ascontiguousarray(case["khvfl"], dtype=dt),
        k_inv=k_inv,
        k_cbase=np.asarray(case["kcbase_1idx"], dtype=np.uint32) - 1,
        k_ctop=np.asarray(case["kctop_1idx"], dtype=np.uint32) - 1,
        pbl_type=pbl_type,
        phr_lw=np.ascontiguousarray(case["hrlw"], dtype=dt),
        phr_sw=np.ascontiguousarray(case["hrsw"], dtype=dt),
        pri=np.ascontiguousarray(case["pri"], dtype=dt),
        zinv=np.ascontiguousarray(case["zinv"], dtype=dt),
        eddy_constants=ed,
        axis=0,
    )


def _assert_eddy_outputs_match(
    got: dict[str, Any],
    ref: dict[str, Any],
    *,
    rtol: float = 1e-11,
    atol: float = 1e-12,
) -> None:
    assert set(got) == {"km", "kh", "cfm", "cfh", "k_trop"}
    np.testing.assert_array_equal(got["k_trop"], ref["k_trop"])
    for key in ("km", "kh", "cfm", "cfh"):
        got_arr = np.asarray(got[key])
        ref_arr = np.asarray(ref[key])
        assert np.all(np.isfinite(got_arr)), f"non-finite values in {key}"
        np.testing.assert_allclose(
            got_arr,
            ref_arr,
            rtol=rtol,
            atol=atol,
            equal_nan=True,
            err_msg=f"mismatch on {key}",
        )


def _synthetic_stable_and_unstable_columns(nlev: int = 24) -> dict[str, Any]:
    rg = 9.80665
    cpd = 1004.709
    cpv = 1846.1
    p_half_1d = 200.0 * (101_000.0 / 200.0) ** (
        np.arange(nlev + 1, dtype=np.float64) / nlev
    )
    geom_half_1d = -7000.0 * rg * np.log(p_half_1d / 101_000.0)
    p_full_1d = 0.5 * (p_half_1d[:-1] + p_half_1d[1:])
    geom_full_1d = 0.5 * (geom_half_1d[:-1] + geom_half_1d[1:])
    z_km = geom_full_1d / (1000.0 * rg)

    # Column 0: strongly stable/dry profile (no inversion / kpbltype == 0)
    # Column 1: convective surface-heated profile
    t0 = 280.0 - 4.0 * z_km
    t1 = np.where(z_km <= 11.0, 298.0 - 8.5 * z_km, 204.5 + 2.0 * (z_km - 11.0))
    q0 = 1.0e-4 * np.exp(-z_km / 3.0)
    q1 = np.where(z_km <= 11.0, 0.015 * np.exp(-z_km / 2.2), 3.0e-6)
    u1d = 4.0 + 1.8 * z_km
    v1d = 1.0 + 0.3 * z_km

    t = np.stack([t0, t1], axis=1)
    q = np.stack([q0, q1], axis=1)
    u = np.repeat(u1d[:, None], 2, axis=1)
    v = np.repeat(v1d[:, None], 2, axis=1)
    p_full = np.repeat(p_full_1d[:, None], 2, axis=1)
    geom_full = np.repeat(geom_full_1d[:, None], 2, axis=1)
    p_half = np.repeat(p_half_1d[:, None], 2, axis=1)
    geom_half = np.repeat(geom_half_1d[:, None], 2, axis=1)
    cp_moist = cpd + (cpv - cpd) * q
    cptgz = geom_full + t * cp_moist

    return {
        "nlev": nlev,
        "ncol": 2,
        "u": u,
        "v": v,
        "t": t,
        "q": q,
        "p_full": p_full,
        "geom_full": geom_full,
        "cptgz": cptgz,
        "p_half": p_half,
        "geom_half": geom_half,
        "pblh": np.array([150.0, 900.0], dtype=np.float64),
        "z0m": np.array([0.05, 0.05], dtype=np.float64),
        "kmfl": np.array([0.05, 0.25], dtype=np.float64),
        "khfl": np.array([0.03, -0.10], dtype=np.float64),
        "kqfl": np.array([0.0, -5.0e-5], dtype=np.float64),
        "ldland": np.array([True, True], dtype=bool),
    }


@pytest.mark.skipif(
    not _has_eddy_native(),
    reason="compiled fullpos._fullpos_rs eddy diffusivity/EDMF bindings not available",
)
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_eddy_diffusivity_accepts_no_level_sentinel_and_matches_no_inversion_branch(
    dtype: type[np.floating[Any]],
) -> None:
    dt = np.dtype(dtype)
    is_f32 = dt == np.float32
    rtol = 1e-5 if is_f32 else 1e-11
    atol = 1e-6 if is_f32 else 1e-12
    case = _load_vdfexcu_integer_pa()
    nlev = len(case["u"])
    ncol = len(case["u"][0])

    ref_nlev = _call_vdfexcu_with_kinv(case, dt, np.full(ncol, nlev, dtype=np.uint32))
    got_arr = _call_vdfexcu_with_kinv(
        case, dt, np.full(ncol, fp_physics.NO_LEVEL_U32, dtype=np.uint32)
    )
    got_scalar = _call_vdfexcu_with_kinv(case, dt, fp_physics.NO_LEVEL_U32)
    got_none = _call_vdfexcu_with_kinv(case, dt, None)
    _assert_eddy_outputs_match(got_arr, ref_nlev, rtol=rtol, atol=atol)
    _assert_eddy_outputs_match(got_scalar, ref_nlev, rtol=rtol, atol=atol)
    _assert_eddy_outputs_match(got_none, ref_nlev, rtol=rtol, atol=atol)

    # Also verify stratocumulus pbl_type=2 skips radiative jump / mixed-layer branches cleanly.
    pbl_sc = np.full(ncol, 2, dtype=np.uint8)
    ref_sc_nlev = _call_vdfexcu_with_kinv(
        case, dt, np.full(ncol, nlev, dtype=np.uint32), pbl_type_override=pbl_sc
    )
    got_sc_sent = _call_vdfexcu_with_kinv(
        case,
        dt,
        np.full(ncol, fp_physics.NO_LEVEL_U32, dtype=np.uint32),
        pbl_type_override=pbl_sc,
    )
    _assert_eddy_outputs_match(got_sc_sent, ref_sc_nlev, rtol=rtol, atol=atol)

    # Mixed batch: NO_LEVEL_U32 on selected columns, golden kinv on remaining columns.
    golden_kinv = np.asarray(case["kinv_1idx"], dtype=np.uint32) - 1
    mixed_kinv = golden_kinv.copy()
    mixed_kinv[[0, 2]] = fp_physics.NO_LEVEL_U32
    ref_mixed = golden_kinv.copy()
    ref_mixed[[0, 2]] = nlev
    got_mixed = _call_vdfexcu_with_kinv(case, dt, mixed_kinv)
    expected_mixed = _call_vdfexcu_with_kinv(case, dt, ref_mixed)
    _assert_eddy_outputs_match(got_mixed, expected_mixed, rtol=rtol, atol=atol)
    if not is_f32:
        active_cols = [1, 3, 4]
        gold = case["golden"]["ndiff2_upper1000"]
        np.testing.assert_array_equal(
            got_mixed["k_trop"][active_cols],
            np.asarray(gold["iklevtrop_1idx"], dtype=np.int32)[active_cols],
        )
        for py_key, fort_key in (
            ("km", "pkm"),
            ("kh", "pkh"),
            ("cfm", "pcfm"),
            ("cfh", "pcfh"),
        ):
            np.testing.assert_allclose(
                got_mixed[py_key][:, active_cols],
                np.asarray(gold[fort_key], dtype=np.float64)[:, active_cols],
                rtol=1e-11,
                atol=1e-12,
                equal_nan=True,
                err_msg=f"mixed_kinv golden parity on {py_key}",
            )


@pytest.mark.skipif(
    not _has_eddy_native(),
    reason="compiled fullpos._fullpos_rs eddy diffusivity/EDMF bindings not available",
)
def test_eddy_diffusivity_chained_from_edmf_pbl_absent_inversion_and_dask() -> None:
    col = _synthetic_stable_and_unstable_columns(24)
    edmf = fp_physics.diagnose_edmf_pbl(
        col["t"],
        col["q"],
        col["u"],
        col["v"],
        col["p_full"],
        col["p_half"],
        col["geom_full"],
        col["geom_half"],
        col["pblh"],
        col["kmfl"],
        col["khfl"],
        col["kqfl"],
        col["ldland"],
        axis=0,
    )
    assert edmf["kpbltype"][0] == 0
    assert edmf["kcldbase"][0] == fp_physics.NO_LEVEL_U32
    assert edmf["kcldtop"][0] == fp_physics.NO_LEVEL_U32

    # Absent-inversion column mapped to NO_LEVEL_U32 matches the k_inv = nlev branch.
    k_inv_sentinel = np.where(
        edmf["kpbltype"] == 0, fp_physics.NO_LEVEL_U32, edmf["kinv"]
    ).astype(np.uint32)
    k_inv_nlev = np.where(edmf["kpbltype"] == 0, col["nlev"], edmf["kinv"]).astype(
        np.uint32
    )
    assert k_inv_sentinel[0] == fp_physics.NO_LEVEL_U32

    common = (
        col["u"],
        col["v"],
        col["t"],
        col["q"],
        col["p_full"],
        col["geom_full"],
        col["cptgz"],
        col["p_half"],
        col["geom_half"],
        col["z0m"],
        col["kmfl"],
        col["khfl"],
        col["kqfl"],
        edmf["khvfl"],
    )
    res_sent = fp_physics.diagnose_eddy_diffusivity(
        *common,
        k_inv=k_inv_sentinel,
        k_cbase=edmf["kcldbase"],
        k_ctop=edmf["kcldtop"],
        pbl_type=edmf["kpbltype"],
        zinv=edmf["zinv"],
        axis=0,
    )
    res_nlev = fp_physics.diagnose_eddy_diffusivity(
        *common,
        k_inv=k_inv_nlev,
        k_cbase=edmf["kcldbase"],
        k_ctop=edmf["kcldtop"],
        pbl_type=edmf["kpbltype"],
        zinv=edmf["zinv"],
        axis=0,
    )
    _assert_eddy_outputs_match(res_sent, res_nlev, rtol=1e-11, atol=1e-12)

    xr = pytest.importorskip("xarray")
    pytest.importorskip("dask")
    ds = xr.Dataset(
        {
            "u": (("level", "col"), col["u"]),
            "v": (("level", "col"), col["v"]),
            "t": (("level", "col"), col["t"]),
            "q": (("level", "col"), col["q"]),
            "p_full": (("level", "col"), col["p_full"]),
            "geom_full": (("level", "col"), col["geom_full"]),
            "cptgz": (("level", "col"), col["cptgz"]),
            "p_half": (("half_level", "col"), col["p_half"]),
            "geom_half": (("half_level", "col"), col["geom_half"]),
            "z0m": (("col",), col["z0m"]),
            "kmfl": (("col",), col["kmfl"]),
            "khfl": (("col",), col["khfl"]),
            "kqfl": (("col",), col["kqfl"]),
            "khvfl": (("col",), edmf["khvfl"]),
            "k_inv": (("col",), k_inv_sentinel),
            "k_cbase": (("col",), edmf["kcldbase"]),
            "k_ctop": (("col",), edmf["kcldtop"]),
            "pbl_type": (("col",), edmf["kpbltype"]),
            "zinv": (("col",), edmf["zinv"]),
        }
    ).chunk({"col": 1})
    lazy_res = fp_physics.diagnose_eddy_diffusivity(
        ds["u"],
        ds["v"],
        ds["t"],
        ds["q"],
        ds["p_full"],
        ds["geom_full"],
        ds["cptgz"],
        ds["p_half"],
        ds["geom_half"],
        ds["z0m"],
        ds["kmfl"],
        ds["khfl"],
        ds["kqfl"],
        ds["khvfl"],
        k_inv=ds["k_inv"],
        k_cbase=ds["k_cbase"],
        k_ctop=ds["k_ctop"],
        pbl_type=ds["pbl_type"],
        zinv=ds["zinv"],
        vertical_dim="level",
        half_level_dim="half_level",
    )
    computed = {k: v.compute() for k, v in lazy_res.items()}
    _assert_eddy_outputs_match(computed, res_nlev, rtol=1e-11, atol=1e-12)


@pytest.mark.skipif(
    not _has_eddy_native(),
    reason="compiled fullpos._fullpos_rs eddy diffusivity/EDMF bindings not available",
)
@pytest.mark.parametrize("bad_offset", [1, -1])
def test_eddy_diffusivity_still_rejects_out_of_range_kinv(bad_offset: int) -> None:
    case = _load_vdfexcu_integer_pa()
    nlev = len(case["u"])
    ncol = len(case["u"][0])
    bad_val = (nlev + 1) if bad_offset > 0 else (fp_physics.NO_LEVEL_U32 - 1)
    bad_kinv = np.full(ncol, fp_physics.NO_LEVEL_U32, dtype=np.uint32)
    bad_kinv[0] = bad_val
    with pytest.raises(ValueError, match="k_inv\\[0\\].*exceeds nlev"):
        _call_vdfexcu_with_kinv(case, np.dtype(np.float64), bad_kinv)


@pytest.mark.skipif(
    not _has_eddy_native(),
    reason="compiled fullpos._fullpos_rs eddy diffusivity/EDMF bindings not available",
)
def test_eddy_diffusivity_rejects_negative_float_nan_bool_kinv() -> None:
    import fullpos._fullpos_rs as rs

    xr = pytest.importorskip("xarray")
    case = _load_vdfexcu_integer_pa()
    ncol = len(case["u"][0])
    dt = np.dtype(np.float64)
    g = case["golden"]["ndiff2_upper1000"]
    ed = fp_physics.EddyDiffusivityConstants(
        lrdiff_strato=bool(g["lrdiff_strato"]),
        ndiff_strato=int(g["ndiff_strato"]),
        trop_press_diff_pa=float(g["trop_press_diff_pa"]),
        rdiff_strato_upper_pa=float(g["rdiff_strato_upper_pa"]),
        plam=float(case["plam"]),
    )

    def _call_native(bad_kinv: Any) -> Any:
        return rs.physics_diagnose_eddy_diffusivity(
            np.ascontiguousarray(case["u"], dtype=dt),
            np.ascontiguousarray(case["v"], dtype=dt),
            np.ascontiguousarray(case["t"], dtype=dt),
            np.ascontiguousarray(case["q"], dtype=dt),
            np.ascontiguousarray(case["papm1"], dtype=dt),
            np.ascontiguousarray(case["geom1"], dtype=dt),
            np.ascontiguousarray(case["cptgz"], dtype=dt),
            np.ascontiguousarray(case["paphm1"], dtype=dt),
            np.ascontiguousarray(case["geoh"], dtype=dt),
            np.ascontiguousarray(case["z0mm"], dtype=dt),
            np.ascontiguousarray(case["kmfl"], dtype=dt),
            np.ascontiguousarray(case["khfl"], dtype=dt),
            np.ascontiguousarray(case["kqfl"], dtype=dt),
            np.ascontiguousarray(case["khvfl"], dtype=dt),
            k_inv=bad_kinv,
            k_cbase=np.asarray(case["kcbase_1idx"], dtype=np.uint32) - 1,
            k_ctop=np.asarray(case["kctop_1idx"], dtype=np.uint32) - 1,
            pbl_type=np.asarray(case["kpbltype"], dtype=np.uint8),
            phr_lw=np.ascontiguousarray(case["hrlw"], dtype=dt),
            phr_sw=np.ascontiguousarray(case["hrsw"], dtype=dt),
            pri=np.ascontiguousarray(case["pri"], dtype=dt),
            zinv=np.ascontiguousarray(case["zinv"], dtype=dt),
            eddy_constants=ed,
        )

    neg_cases: list[Any] = [
        -1,
        np.full(ncol, -1, dtype=np.int32),
        xr.DataArray(np.full(ncol, -1, dtype=np.int32), dims=("col",)),
        np.full(ncol, 2**32, dtype=np.int64),
    ]
    for bad in neg_cases:
        with pytest.raises(ValueError):
            _call_vdfexcu_with_kinv(case, dt, bad)
        with pytest.raises(ValueError):
            _call_native(bad)

    non_int_cases: list[Any] = [
        1.5,
        np.nan,
        np.full(ncol, 1.5, dtype=np.float64),
        xr.DataArray(np.full(ncol, np.nan, dtype=np.float64), dims=("col",)),
        True,
        np.full(ncol, True, dtype=bool),
    ]
    for bad in non_int_cases:
        with pytest.raises((TypeError, ValueError)):
            _call_vdfexcu_with_kinv(case, dt, bad)
        with pytest.raises((TypeError, ValueError)):
            _call_native(bad)
