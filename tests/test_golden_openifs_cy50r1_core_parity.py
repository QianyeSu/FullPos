"""Offline parity gates against compiled OpenIFS CY50R1 core Golden fixtures."""

from __future__ import annotations

import functools
import pathlib
from typing import Any

import numpy as np
import pytest

from golden_reference import MAX_GOLDEN_FIXTURE_BYTES, load_golden_fixture

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
GOLDEN_DIR = REPO_ROOT / "tests" / "fixtures" / "golden"
CORE_FIXTURE_PATH = GOLDEN_DIR / "openifs_cy50r1_core_v1.json"
EXPECTED_COMMIT = "19586bc5de41a2713a6f112bae071336b8792e0d"


def _has_vfe_native() -> bool:
    try:
        import fullpos._fullpos_rs as rs
    except ImportError:
        return False
    return all(hasattr(rs, name) for name in ("VfeConfig", "vfe_verderfe", "vfe_verints"))


@functools.lru_cache(maxsize=None)
def _load_cases() -> dict[str, Any]:
    return load_golden_fixture(CORE_FIXTURE_PATH)["cases"]


def _arr(values: Any, dt: np.dtype[Any]) -> np.ndarray:
    return np.ascontiguousarray(values, dtype=dt)


def test_openifs_cy50r1_core_golden_fixture_valid() -> None:
    assert CORE_FIXTURE_PATH.is_file(), f"Missing Golden fixture: {CORE_FIXTURE_PATH}"
    assert CORE_FIXTURE_PATH.stat().st_size <= MAX_GOLDEN_FIXTURE_BYTES
    payload = load_golden_fixture(CORE_FIXTURE_PATH)
    prov = payload["provenance"]
    assert prov["upstream_version"] == "CY50R1"
    assert prov["upstream_commit_sha"] == EXPECTED_COMMIT
    assert prov["generated_by"] == "tools/golden_drivers/gen_openifs_cy50r1_core.py"

    cases = payload["cases"]
    for key in ("verderfe", "verints", "reflectivity_fphor12", "laitlif"):
        assert key in cases and cases[key], f"Missing case group {key!r}"


@pytest.mark.parametrize("dtype", [np.float64, np.float32], ids=["f64", "f32"])
def test_verderfe_openifs_cy50r1_golden_parity(dtype: Any) -> None:
    if not _has_vfe_native():
        pytest.skip("native extension does not expose CY50R1 VFE symbols")
    from fullpos import VfeConfig, verderfe

    case = _load_cases()["verderfe"]
    dt = np.dtype(dtype)
    deta_ratio = _arr(case["deta_ratio"], np.dtype(np.float64))
    delph = _arr(case["delph"], dt)
    rdelpf = _arr(case["rdelpf"], dt)
    pin = _arr(case["pin"], dt)
    pcorr = _arr(case["pcorr"], dt)

    rtol, atol = (1e-11, 1e-12) if dt == np.float64 else (5e-5, 5e-5)

    out_def = verderfe(pin, delph, rdelpf, deta_ratio, axis=0)
    assert out_def.dtype == dt
    np.testing.assert_allclose(
        out_def,
        _arr(case["golden"]["default"], np.dtype(np.float64)),
        rtol=rtol,
        atol=atol,
    )

    out_corr = verderfe(
        np.ascontiguousarray(pin.T),
        np.ascontiguousarray(delph.T),
        np.ascontiguousarray(rdelpf.T),
        deta_ratio,
        pcorr=pcorr,
        config=VfeConfig(apply_pcorr=True),
        axis=-1,
    )
    assert out_corr.dtype == dt
    np.testing.assert_allclose(
        out_corr.T,
        _arr(case["golden"]["parallel_pcorr"], np.dtype(np.float64)),
        rtol=rtol,
        atol=atol,
    )


def test_verderfe_xarray_and_dask_cy50r1_golden_parity() -> None:
    if not _has_vfe_native():
        pytest.skip("native extension does not expose CY50R1 VFE symbols")
    xr = pytest.importorskip("xarray")
    da = pytest.importorskip("dask.array")
    from fullpos import VfeConfig, verderfe

    case = _load_cases()["verderfe"]
    dt = np.dtype(np.float64)
    pin_np = _arr(case["pin"], dt)
    delph_np = _arr(case["delph"], dt)
    rdelpf_np = _arr(case["rdelpf"], dt)
    deta_ratio = _arr(case["deta_ratio"], dt)
    pcorr_np = _arr(case["pcorr"], dt)

    pin_da = xr.DataArray(pin_np, dims=("half_level", "ncol"), name="pin")
    delph_da = xr.DataArray(delph_np, dims=("level", "ncol"))
    rdelpf_da = xr.DataArray(rdelpf_np, dims=("half_level", "ncol"))
    pcorr_da = xr.DataArray(pcorr_np, dims=("ncol",))

    out_da = verderfe(
        pin_da,
        delph_da,
        rdelpf_da,
        deta_ratio,
        pcorr=pcorr_da,
        config=VfeConfig(apply_pcorr=True),
        half_level_dim="half_level",
    )
    np.testing.assert_allclose(
        out_da.values,
        _arr(case["golden"]["parallel_pcorr"], dt),
        rtol=1e-11,
        atol=1e-12,
    )

    pin_dask = pin_da.copy(data=da.from_array(pin_np, chunks=(-1, 2)))
    out_dask = pin_dask.fp.verderfe(delph_da, rdelpf_da, deta_ratio, half_level_dim="half_level")
    assert hasattr(out_dask.data, "dask")
    np.testing.assert_allclose(
        out_dask.compute().values,
        _arr(case["golden"]["default"], dt),
        rtol=1e-11,
        atol=1e-12,
    )


@pytest.mark.parametrize("dtype", [np.float64, np.float32], ids=["f64", "f32"])
def test_verints_openifs_cy50r1_golden_parity(dtype: Any) -> None:
    if not _has_vfe_native():
        pytest.skip("native extension does not expose CY50R1 VFE symbols")
    from fullpos import VfeConfig, verints

    case = _load_cases()["verints"]
    dt = np.dtype(dtype)
    pinte = _arr(case["pinte"], np.dtype(np.float64))
    pin = _arr(case["pin"], dt)
    gold = _arr(case["golden_pouts"], np.dtype(np.float64))

    rtol, atol = (1e-11, 1e-12) if dt == np.float64 else (5e-5, 5e-5)

    out_axis0 = verints(pin, pinte, axis=0)
    assert out_axis0.dtype == dt
    np.testing.assert_allclose(out_axis0, gold, rtol=rtol, atol=atol)

    out_axism1 = verints(
        np.ascontiguousarray(pin.T),
        pinte,
        config=VfeConfig(pinte_row=case["nlevout"] - 1),
        axis=-1,
    )
    assert out_axism1.dtype == dt
    np.testing.assert_allclose(out_axism1, gold, rtol=rtol, atol=atol)


def test_verints_xarray_and_dask_cy50r1_golden_parity() -> None:
    if not _has_vfe_native():
        pytest.skip("native extension does not expose CY50R1 VFE symbols")
    xr = pytest.importorskip("xarray")
    da = pytest.importorskip("dask.array")

    case = _load_cases()["verints"]
    dt = np.dtype(np.float64)
    pinte = _arr(case["pinte"], dt)
    pin_np = _arr(case["pin"], dt)
    gold = _arr(case["golden_pouts"], dt)

    pin_da = xr.DataArray(
        da.from_array(pin_np, chunks=(-1, 2)),
        dims=("level", "ncol"),
        name="integrand",
    )
    out_da = pin_da.fp.verints(pinte, vertical_dim="level")
    assert hasattr(out_da.data, "dask")
    np.testing.assert_allclose(out_da.compute().values, gold, rtol=1e-11, atol=1e-12)
