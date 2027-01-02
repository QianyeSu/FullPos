"""Offline parity gates against external ecTrans, windspharm, and spectral Golden fixtures."""

from __future__ import annotations

import functools
import pathlib
from typing import Any

import numpy as np
import pytest
from golden_reference import MAX_GOLDEN_FIXTURE_BYTES, load_golden_fixture

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
FIXTURE_PATH = REPO_ROOT / "tests" / "fixtures" / "golden" / "ectrans_spectral_v1.json"
STRETCHED_FILTERS_FIXTURE_PATH = (
    REPO_ROOT
    / "tests"
    / "fixtures"
    / "golden"
    / "openifs_cy49r1_stretched_filters_v1.json"
)
SCHMIDT_TILTED_FIXTURE_PATH = (
    REPO_ROOT
    / "tests"
    / "fixtures"
    / "golden"
    / "openifs_cy49r1_schmidt_tilted_v1.json"
)
EXPECTED_COMMIT = "60b955f06c73975bb7e60e8b82ead5be81c08d31"
EXPECTED_CY49R1_STRETCHED_COMMIT = (
    "cd4484bf471c6fb55c4c58e22846e837df9e9190+60b955f06c73975bb7e60e8b82ead5be81c08d31"
)
RA = 6_371_229.0


def _has_native_backend() -> bool:
    try:
        import fullpos._fullpos_rs  # noqa: F401

        return True
    except ImportError:
        return False


@functools.cache
def _load_cases() -> dict[str, Any]:
    return load_golden_fixture(FIXTURE_PATH)["cases"]


@functools.cache
def _load_stretched_filter_cases() -> dict[str, Any]:
    return load_golden_fixture(STRETCHED_FILTERS_FIXTURE_PATH)["cases"]


@functools.cache
def _load_schmidt_tilted_cases() -> dict[str, Any]:
    return load_golden_fixture(SCHMIDT_TILTED_FIXTURE_PATH)["cases"]


def _rlapin_metric(ntrunc: int) -> np.ndarray:
    n = np.arange(ntrunc + 1, dtype=np.float64)
    metric = np.zeros(ntrunc + 1, dtype=np.float64)
    metric[1:] = (RA * RA) / (n[1:] * (n[1:] + 1.0))
    return metric


def _assert_slabbed_matches(
    arr_mono: np.ndarray,
    arr_stream: np.ndarray,
    exp: np.ndarray,
    *,
    rtol: float,
    atol: float,
    dt: np.dtype[Any],
) -> None:
    assert arr_mono.dtype == dt
    assert arr_stream.dtype == dt
    np.testing.assert_allclose(arr_mono, exp, rtol=rtol, atol=atol)
    np.testing.assert_allclose(arr_stream, arr_mono, rtol=rtol, atol=atol)


def test_ectrans_spectral_golden_fixture_valid() -> None:
    assert FIXTURE_PATH.is_file(), f"Missing Golden fixture: {FIXTURE_PATH}"
    assert FIXTURE_PATH.stat().st_size <= MAX_GOLDEN_FIXTURE_BYTES
    payload = load_golden_fixture(FIXTURE_PATH)
    prov = payload["provenance"]
    assert prov["schema_version"] == 1
    assert prov["upstream_version"].startswith("ecTrans-")
    assert prov["upstream_commit_sha"] == EXPECTED_COMMIT
    assert prov["generated_by"] == "tools/golden_drivers/gen_ectrans_spectral.py"


@pytest.mark.parametrize(
    "case_key", ["f4_t3_batched", "o4_t3_reduced", "f4_t5_superlinear"]
)
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_global_gaussian_ectrans_parity(case_key: str, dtype: Any) -> None:
    if not _has_native_backend():
        pytest.skip("compiled fullpos._fullpos_rs extension not available")
    import fullpos as fp
    from fullpos.spectral import spectral_fit_chunks, spectral_synthesis_chunks

    case = _load_cases()["global_gaussian"][case_key]
    grid_name = str(case["grid"])
    ntrunc = int(case["ntrunc"])
    nfield = int(case["nfield"])
    axis: int | tuple[int, ...] = -1 if grid_name.startswith("O") else (-2, -1)

    dt = np.dtype(dtype)
    is_f32 = dt == np.float32
    rtol = 2e-4 if is_f32 else 1e-11
    atol_gp = 5e-3 if is_f32 else 1e-10
    atol_spec = 2e-3 if is_f32 else 1e-10
    atol_vd = 1e-9 if is_f32 else 1e-16
    atol_pot = 2e2 if is_f32 else 1e-4

    scalar = np.asarray(case["scalar_gp"], dtype=dt)
    u = np.asarray(case["u_gp"], dtype=dt)
    v = np.asarray(case["v_gp"], dtype=dt)

    # 1. Scalar fit & synthesis (monolithic vs chunked vs streaming slab iterators)
    spec_mono = fp.spectral_fit(
        scalar, grid=grid_name, ntrunc=ntrunc, axis=axis, chunk_size=None
    )
    spec_str = fp.spectral_fit(
        scalar, grid=grid_name, ntrunc=ntrunc, axis=axis, chunk_size=1, num_threads=1
    )
    spec_chk = spectral_fit_chunks(
        scalar.reshape(nfield, -1),
        grid=grid_name,
        ntrunc=ntrunc,
        chunk_size=1,
        num_threads=1,
    )
    exp_spec = np.asarray(case["ec_scalar_spec"], dtype=np.float64)
    _assert_slabbed_matches(
        spec_mono, spec_str, exp_spec, rtol=rtol, atol=atol_spec, dt=dt
    )
    np.testing.assert_allclose(spec_chk, spec_mono, rtol=rtol, atol=atol_spec)

    syn_mono = fp.spectral_synthesis(
        spec_mono, grid=grid_name, ntrunc=ntrunc, chunk_size=None
    )
    syn_str = fp.spectral_synthesis(
        spec_mono, grid=grid_name, ntrunc=ntrunc, chunk_size=1, num_threads=1
    )
    syn_chk = spectral_synthesis_chunks(
        spec_mono, grid=grid_name, ntrunc=ntrunc, chunk_size=1
    )
    exp_syn = np.asarray(case["ec_scalar_syn"], dtype=np.float64)
    _assert_slabbed_matches(syn_mono, syn_str, exp_syn, rtol=rtol, atol=atol_gp, dt=dt)
    np.testing.assert_allclose(
        syn_chk.reshape(exp_syn.shape), syn_mono, rtol=rtol, atol=atol_gp
    )

    slab_pieces = [
        slab
        for _, _, slab in fp.iter_spectral_synthesis_slabs(
            spec_mono, grid=grid_name, ntrunc=ntrunc, chunk_size=1
        )
    ]
    np.testing.assert_allclose(
        np.concatenate(slab_pieces, axis=0), syn_mono, rtol=rtol, atol=atol_gp
    )

    # 2. Spectral norms (unit metric & -RLAPIN KE metric)
    sn_mono = fp.spectral_norms(spec_mono, ntrunc=ntrunc, chunk_size=None)
    sn_str = fp.spectral_norms(spec_mono, ntrunc=ntrunc, chunk_size=1, num_threads=1)
    exp_rms = np.asarray(case["ec_specnorm_rms"], dtype=np.float64)
    np.testing.assert_allclose(sn_mono["rms"], exp_rms, rtol=rtol, atol=atol_gp)
    np.testing.assert_allclose(
        sn_mono["total_energy"], exp_rms**2, rtol=rtol, atol=atol_gp
    )
    np.testing.assert_allclose(
        sn_mono["rms_by_n"], np.sqrt(sn_mono["energy_by_n"]), rtol=1e-13, atol=1e-13
    )
    np.testing.assert_allclose(
        np.sum(sn_mono["energy_by_n"], axis=-1),
        sn_mono["total_energy"],
        rtol=1e-13,
        atol=1e-13,
    )
    np.testing.assert_allclose(
        np.sum(sn_mono["energy_by_m"], axis=-1),
        sn_mono["total_energy"],
        rtol=1e-13,
        atol=1e-13,
    )
    for k in ("rms", "total_energy", "energy_by_n", "rms_by_n", "energy_by_m"):
        np.testing.assert_allclose(sn_str[k], sn_mono[k], rtol=rtol, atol=atol_gp)

    sn_ke_mono = fp.spectral_norms(
        spec_mono, ntrunc=ntrunc, metric=_rlapin_metric(ntrunc), chunk_size=None
    )
    sn_ke_str = fp.spectral_norms(
        spec_mono, ntrunc=ntrunc, metric=_rlapin_metric(ntrunc), chunk_size=1
    )
    exp_ke_rms = np.asarray(case["ec_specnorm_ke_metric"], dtype=np.float64)
    atol_ke = 1e-2 if is_f32 else 1e-6
    np.testing.assert_allclose(sn_ke_mono["rms"], exp_ke_rms, rtol=rtol, atol=atol_ke)
    np.testing.assert_allclose(
        sn_ke_mono["total_energy"], exp_ke_rms**2, rtol=rtol, atol=atol_ke
    )
    np.testing.assert_allclose(
        sn_ke_mono["rms_by_n"],
        np.sqrt(sn_ke_mono["energy_by_n"]),
        rtol=1e-13,
        atol=1e-13,
    )
    np.testing.assert_allclose(
        np.sum(sn_ke_mono["energy_by_n"], axis=-1),
        sn_ke_mono["total_energy"],
        rtol=1e-13,
        atol=1e-13,
    )
    np.testing.assert_allclose(
        np.sum(sn_ke_mono["energy_by_m"], axis=-1),
        sn_ke_mono["total_energy"],
        rtol=1e-13,
        atol=1e-13,
    )
    for k in ("rms", "total_energy", "energy_by_n", "rms_by_n", "energy_by_m"):
        np.testing.assert_allclose(sn_ke_str[k], sn_ke_mono[k], rtol=rtol, atol=atol_ke)

    # 3. Wind transforms (spectral_vordiv & spectral_wind_synthesis & wind slab iterator)
    vor_mono, div_mono = fp.spectral_vordiv(
        u, v, grid=grid_name, ntrunc=ntrunc, axis=axis, chunk_size=None
    )
    vor_str, div_str = fp.spectral_vordiv(
        u, v, grid=grid_name, ntrunc=ntrunc, axis=axis, chunk_size=1, num_threads=1
    )
    _assert_slabbed_matches(
        vor_mono,
        vor_str,
        np.asarray(case["ec_vor_spec"], dtype=np.float64),
        rtol=rtol,
        atol=atol_vd,
        dt=dt,
    )
    _assert_slabbed_matches(
        div_mono,
        div_str,
        np.asarray(case["ec_div_spec"], dtype=np.float64),
        rtol=rtol,
        atol=atol_vd,
        dt=dt,
    )

    us_mono, vs_mono = fp.spectral_wind_synthesis(
        vor_mono, div_mono, grid=grid_name, ntrunc=ntrunc, chunk_size=None
    )
    us_str, vs_str = fp.spectral_wind_synthesis(
        vor_mono, div_mono, grid=grid_name, ntrunc=ntrunc, chunk_size=1, num_threads=1
    )
    exp_usyn = np.asarray(case["ec_u_rot"], dtype=np.float64) + np.asarray(
        case["ec_u_div"], dtype=np.float64
    )
    exp_vsyn = np.asarray(case["ec_v_rot"], dtype=np.float64) + np.asarray(
        case["ec_v_div"], dtype=np.float64
    )
    _assert_slabbed_matches(us_mono, us_str, exp_usyn, rtol=rtol, atol=atol_gp, dt=dt)
    _assert_slabbed_matches(vs_mono, vs_str, exp_vsyn, rtol=rtol, atol=atol_gp, dt=dt)

    wind_slabs = list(
        fp.iter_spectral_wind_synthesis_slabs(
            vor_mono, div_mono, grid=grid_name, ntrunc=ntrunc, chunk_size=1
        )
    )
    np.testing.assert_allclose(
        np.concatenate([w[2] for w in wind_slabs], axis=0),
        us_mono,
        rtol=rtol,
        atol=atol_gp,
    )
    np.testing.assert_allclose(
        np.concatenate([w[3] for w in wind_slabs], axis=0),
        vs_mono,
        rtol=rtol,
        atol=atol_gp,
    )

    # 4. Helmholtz decomposition, streamfunction/velocity potential, fpuv2kp, and KE spectrum
    helm_mono = fp.helmholtz_decomposition(
        u,
        v,
        grid=grid_name,
        ntrunc=ntrunc,
        include_potentials=True,
        include_vordiv=True,
        include_ke=True,
        axis=axis,
        chunk_size=None,
    )
    helm_str = fp.helmholtz_decomposition(
        u,
        v,
        grid=grid_name,
        ntrunc=ntrunc,
        include_potentials=True,
        include_vordiv=True,
        include_ke=True,
        axis=axis,
        chunk_size=1,
        num_threads=1,
    )
    for k_out, g_key, a_tol in (
        ("u_rot", "ec_u_rot", atol_gp),
        ("v_rot", "ec_v_rot", atol_gp),
        ("u_div", "ec_u_div", atol_gp),
        ("v_div", "ec_v_div", atol_gp),
        ("psi", "ec_psi_gp", atol_pot),
        ("chi", "ec_chi_gp", atol_pot),
    ):
        _assert_slabbed_matches(
            helm_mono[k_out],
            helm_str[k_out],
            np.asarray(case[g_key], dtype=np.float64),
            rtol=rtol,
            atol=a_tol,
            dt=dt,
        )
    if "ec_vo_gp" in case:
        _assert_slabbed_matches(
            helm_mono["vo"],
            helm_str["vo"],
            np.asarray(case["ec_vo_gp"], dtype=np.float64),
            rtol=rtol,
            atol=atol_vd,
            dt=dt,
        )
        _assert_slabbed_matches(
            helm_mono["div"],
            helm_str["div"],
            np.asarray(case["ec_div_gp"], dtype=np.float64),
            rtol=rtol,
            atol=atol_vd,
            dt=dt,
        )
    exp_ke_gp = 0.5 * (u.astype(np.float64) ** 2 + v.astype(np.float64) ** 2)
    _assert_slabbed_matches(
        helm_mono["ke"],
        helm_str["ke"],
        exp_ke_gp,
        rtol=rtol,
        atol=1e-2 if is_f32 else 1e-10,
        dt=dt,
    )

    psi_gp, chi_gp = fp.spectral_streamfunction_velocity_potential(
        u, v, grid=grid_name, ntrunc=ntrunc, axis=axis, chunk_size=1
    )
    np.testing.assert_allclose(
        psi_gp,
        np.asarray(case["ec_psi_gp"], dtype=np.float64),
        rtol=rtol,
        atol=atol_pot,
    )
    np.testing.assert_allclose(
        chi_gp,
        np.asarray(case["ec_chi_gp"], dtype=np.float64),
        rtol=rtol,
        atol=atol_pot,
    )

    if "ec_psi_spec" in case:
        psi_s, chi_s = fp.spectral_streamfunction_velocity_potential(
            vor_mono, div_mono, ntrunc=ntrunc, spectral_input=True, chunk_size=1
        )
        np.testing.assert_allclose(
            psi_s,
            np.asarray(case["ec_psi_spec"], dtype=np.float64),
            rtol=rtol,
            atol=atol_pot,
        )
        np.testing.assert_allclose(
            chi_s,
            np.asarray(case["ec_chi_spec"], dtype=np.float64),
            rtol=rtol,
            atol=atol_pot,
        )

    kp = fp.fpuv2kp(u, v, grid=grid_name, ntrunc=ntrunc, axis=axis, chunk_size=1)
    np.testing.assert_allclose(
        kp["psi"],
        np.asarray(case["ec_psi_gp"], dtype=np.float64),
        rtol=rtol,
        atol=atol_pot,
    )
    np.testing.assert_allclose(
        kp["chi"],
        np.asarray(case["ec_chi_gp"], dtype=np.float64),
        rtol=rtol,
        atol=atol_pot,
    )

    ke_mono = fp.kinetic_energy_spectrum(
        u, v, grid=grid_name, ntrunc=ntrunc, axis=axis, chunk_size=None
    )
    ke_str = fp.kinetic_energy_spectrum(
        u, v, grid=grid_name, ntrunc=ntrunc, axis=axis, chunk_size=1, num_threads=1
    )
    ke_sp = fp.kinetic_energy_spectrum(
        vor_mono, div_mono, ntrunc=ntrunc, spectral_input=True, chunk_size=1
    )
    np.testing.assert_array_equal(
        ke_mono["wavenumber"], np.asarray(case["ec_ke_wavenumber"], dtype=np.int64)
    )
    for k_ke, g_ke in (
        ("total", "ec_ke_total"),
        ("rotational", "ec_ke_rotational"),
        ("divergent", "ec_ke_divergent"),
    ):
        exp_k = np.asarray(case[g_ke], dtype=np.float64)
        np.testing.assert_allclose(
            ke_mono[k_ke], exp_k, rtol=rtol, atol=1e-3 if is_f32 else 1e-12
        )
        np.testing.assert_allclose(
            ke_str[k_ke], ke_mono[k_ke], rtol=rtol, atol=1e-3 if is_f32 else 1e-12
        )
        np.testing.assert_allclose(
            ke_sp[k_ke], ke_mono[k_ke], rtol=rtol, atol=1e-3 if is_f32 else 1e-12
        )


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_windspharm_helmholtz_parity(dtype: Any) -> None:
    if not _has_native_backend():
        pytest.skip("compiled fullpos._fullpos_rs extension not available")
    import fullpos as fp

    case = _load_cases()["windspharm_helmholtz"]
    dt = np.dtype(dtype)
    is_f32 = dt == np.float32
    rtol = 2e-4 if is_f32 else 1e-11

    u = np.asarray(case["u_gp"], dtype=dt)
    v = np.asarray(case["v_gp"], dtype=dt)
    dec = fp.helmholtz_decomposition(
        u,
        v,
        grid=str(case["grid"]),
        ntrunc=int(case["ntrunc"]),
        include_potentials=True,
        include_vordiv=True,
    )
    for fp_key, ws_key, atol_v in (
        ("vo", "ws_vo", 1e-8 if is_f32 else 1e-14),
        ("div", "ws_div", 1e-8 if is_f32 else 1e-14),
        ("psi", "ws_psi", 5e2 if is_f32 else 1e-4),
        ("chi", "ws_chi", 5e2 if is_f32 else 1e-4),
        ("u_rot", "ws_u_rot", 5e-3 if is_f32 else 1e-10),
        ("v_rot", "ws_v_rot", 5e-3 if is_f32 else 1e-10),
        ("u_div", "ws_u_div", 5e-3 if is_f32 else 1e-10),
        ("v_div", "ws_v_div", 5e-3 if is_f32 else 1e-10),
    ):
        assert dec[fp_key].dtype == dt
        np.testing.assert_allclose(
            dec[fp_key],
            np.asarray(case[ws_key], dtype=np.float64),
            rtol=rtol,
            atol=atol_v,
        )


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_spectral_filters_parity(dtype: Any) -> None:
    if not _has_native_backend():
        pytest.skip("compiled fullpos._fullpos_rs extension not available")
    import fullpos as fp

    case = _load_cases()["spectral_filters"]
    grid_name = str(case["grid"])
    ntrunc = int(case["ntrunc"])
    dt = np.dtype(dtype)
    is_f32 = dt == np.float32
    rtol = 2e-4 if is_f32 else 1e-11
    atol = 1e-4 if is_f32 else 1e-11

    prof = fp.cesaro_filter_profile(
        ntrunc, k=float(case["cesaro_k"]), tmin=int(case["cesaro_tmin"])
    )
    np.testing.assert_allclose(
        prof,
        np.asarray(case["cesaro_profile"], dtype=np.float64),
        rtol=1e-14,
        atol=1e-14,
    )

    gp_in = np.asarray(case["input_gp"], dtype=dt)
    gp_batch = np.concatenate([gp_in, -0.5 * gp_in], axis=0)

    for fn_name, exp_key, kwargs in (
        (
            "cesaro_summation_filter",
            "ec_cesaro_gp",
            {"k": float(case["cesaro_k"]), "tmin": int(case["cesaro_tmin"])},
        ),
        ("bandpass_spectral_filter", "ec_bandpass_gp", dict(case["bandpass_bounds"])),
        (
            "generic_spectral_filter",
            "ec_gaussian_gp",
            {"filter_kind": "gaussian", "cutoff": int(case["gaussian_cutoff"])},
        ),
        (
            "generic_spectral_filter",
            "ec_lowpass_gp",
            {
                "filter_kind": "low_pass",
                "cutoff": int(case["lowpass_cutoff"]),
                "selectivity": 1.0,
            },
        ),
    ):
        fn = getattr(fp, fn_name)
        exp_1 = np.asarray(case[exp_key], dtype=np.float64)
        exp_2 = np.concatenate([exp_1, -0.5 * exp_1], axis=0)
        res_m = fn(gp_batch, grid=grid_name, ntrunc=ntrunc, chunk_size=None, **kwargs)
        res_s = fn(gp_batch, grid=grid_name, ntrunc=ntrunc, chunk_size=1, **kwargs)
        _assert_slabbed_matches(res_m, res_s, exp_2, rtol=rtol, atol=atol, dt=dt)

    trunc_m = fp.spectral_filter(
        gp_batch, grid=grid_name, ntrunc=ntrunc, chunk_size=None
    )
    trunc_s = fp.spectral_filter(gp_batch, grid=grid_name, ntrunc=ntrunc, chunk_size=1)
    _assert_slabbed_matches(
        trunc_m, trunc_s, gp_batch.astype(np.float64), rtol=rtol, atol=atol, dt=dt
    )


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_lam_ezone_and_spectral_parity(dtype: Any) -> None:
    if not _has_native_backend():
        pytest.skip("compiled fullpos._fullpos_rs extension not available")
    import fullpos as fp

    case = _load_cases()["lam_biperiodic"]
    dt = np.dtype(dtype)
    is_f32 = dt == np.float32
    rtol = 2e-4 if is_f32 else 1e-11
    atol_gp = 5e-3 if is_f32 else 1e-10
    atol_deriv = 5e-6 if is_f32 else 1e-12

    ci_ny, ci_nx = int(case["ci_ny"]), int(case["ci_nx"])
    ey, ex = int(case["ey"]), int(case["ex"])
    ny, nx = int(case["ny"]), int(case["nx"])
    dx, dy = float(case["dx"]), float(case["dy"])
    nmsmax, nsmax = int(case["nmsmax"]), int(case["nsmax"])

    ci_in_1 = np.asarray(case["ci_input"], dtype=dt)
    ci_in = np.concatenate([ci_in_1, 0.5 * ci_in_1], axis=0)
    for method, exp_list in case["ezone"].items():
        exp_1 = np.asarray(exp_list, dtype=np.float64)
        exp_2 = np.concatenate([exp_1, 0.5 * exp_1], axis=0)
        ext_mono = fp.lam_extend_ezone(
            ci_in, e_width=(ey, ex), method=method, chunk_size=None
        )
        ext_str = fp.lam_extend_ezone(
            ci_in, e_width=(ey, ex), method=method, chunk_size=1
        )
        _assert_slabbed_matches(
            ext_mono, ext_str, exp_2, rtol=rtol, atol=atol_gp, dt=dt
        )

        crop_mono = fp.lam_crop_ci_domain(ext_mono, (ci_ny, ci_nx), chunk_size=None)
        crop_str = fp.lam_crop_ci_domain(ext_mono, (ci_ny, ci_nx), chunk_size=1)
        assert crop_mono.dtype == dt and crop_str.dtype == dt
        np.testing.assert_array_equal(crop_mono, ci_in)
        np.testing.assert_array_equal(crop_str, ci_in)

    u_gp_1 = np.asarray(case["u_gp"], dtype=dt)
    v_gp_1 = np.asarray(case["v_gp"], dtype=dt)
    u_gp = np.concatenate([u_gp_1, -0.5 * u_gp_1], axis=0)
    v_gp = np.concatenate([v_gp_1, -0.5 * v_gp_1], axis=0)

    def _dup2(key: str) -> np.ndarray:
        a = np.asarray(case[key], dtype=np.float64)
        return np.concatenate([a, -0.5 * a], axis=0)

    u_sp_mono = fp.lam_fit(
        u_gp, dx=dx, dy=dy, nmsmax=nmsmax, nsmax=nsmax, chunk_size=None
    )
    u_sp_str = fp.lam_fit(u_gp, dx=dx, dy=dy, nmsmax=nmsmax, nsmax=nsmax, chunk_size=1)
    _assert_slabbed_matches(
        u_sp_mono, u_sp_str, _dup2("ref_u_spec"), rtol=rtol, atol=atol_gp, dt=dt
    )

    v_sp = fp.lam_fit(v_gp, dx=dx, dy=dy, nmsmax=nmsmax, nsmax=nsmax, chunk_size=None)
    u_syn_mono = fp.lam_synthesis(
        u_sp_mono,
        nx=nx,
        ny=ny,
        dx=dx,
        dy=dy,
        nmsmax=nmsmax,
        nsmax=nsmax,
        chunk_size=None,
    )
    u_syn_str = fp.lam_synthesis(
        u_sp_mono, nx=nx, ny=ny, dx=dx, dy=dy, nmsmax=nmsmax, nsmax=nsmax, chunk_size=1
    )
    _assert_slabbed_matches(
        u_syn_mono, u_syn_str, _dup2("ref_u_syn"), rtol=rtol, atol=atol_gp, dt=dt
    )

    dx_mono, dy_mono = fp.lam_derivatives(
        u_gp, dx=dx, dy=dy, nmsmax=nmsmax, nsmax=nsmax, chunk_size=None
    )
    dx_str, dy_str = fp.lam_derivatives(
        u_gp, dx=dx, dy=dy, nmsmax=nmsmax, nsmax=nsmax, chunk_size=1
    )
    _assert_slabbed_matches(
        dx_mono, dx_str, _dup2("ref_du_dx"), rtol=rtol, atol=atol_deriv, dt=dt
    )
    _assert_slabbed_matches(
        dy_mono, dy_str, _dup2("ref_du_dy"), rtol=rtol, atol=atol_deriv, dt=dt
    )

    vor_m, div_m, mu_m, mv_m = fp.lam_uv_to_vordiv(
        u_sp_mono,
        v_sp,
        nx=nx,
        ny=ny,
        dx=dx,
        dy=dy,
        nmsmax=nmsmax,
        nsmax=nsmax,
        chunk_size=None,
    )
    vor_s, div_s, mu_s, mv_s = fp.lam_uv_to_vordiv(
        u_sp_mono,
        v_sp,
        nx=nx,
        ny=ny,
        dx=dx,
        dy=dy,
        nmsmax=nmsmax,
        nsmax=nsmax,
        chunk_size=1,
    )
    _assert_slabbed_matches(
        vor_m,
        vor_s,
        _dup2("ref_vor_spec"),
        rtol=5e-4 if is_f32 else rtol,
        atol=atol_deriv,
        dt=dt,
    )
    _assert_slabbed_matches(
        div_m,
        div_s,
        _dup2("ref_div_spec"),
        rtol=5e-4 if is_f32 else rtol,
        atol=atol_deriv,
        dt=dt,
    )
    np.testing.assert_allclose(mu_m, _dup2("ref_mean_u"), rtol=rtol, atol=atol_gp)
    np.testing.assert_allclose(mv_m, _dup2("ref_mean_v"), rtol=rtol, atol=atol_gp)
    np.testing.assert_allclose(mu_s, mu_m, rtol=rtol, atol=atol_gp)
    np.testing.assert_allclose(mv_s, mv_m, rtol=rtol, atol=atol_gp)

    ur_m, vr_m = fp.lam_vordiv_to_uv(
        vor_m,
        div_m,
        nx=nx,
        ny=ny,
        dx=dx,
        dy=dy,
        nmsmax=nmsmax,
        nsmax=nsmax,
        mean_u=mu_m,
        mean_v=mv_m,
        chunk_size=None,
    )
    ur_s, vr_s = fp.lam_vordiv_to_uv(
        vor_m,
        div_m,
        nx=nx,
        ny=ny,
        dx=dx,
        dy=dy,
        nmsmax=nmsmax,
        nsmax=nsmax,
        mean_u=mu_m,
        mean_v=mv_m,
        chunk_size=1,
    )
    _assert_slabbed_matches(
        ur_m,
        ur_s,
        _dup2("ref_u_rec_spec"),
        rtol=5e-4 if is_f32 else rtol,
        atol=atol_gp,
        dt=dt,
    )
    _assert_slabbed_matches(
        vr_m,
        vr_s,
        _dup2("ref_v_rec_spec"),
        rtol=5e-4 if is_f32 else rtol,
        atol=atol_gp,
        dt=dt,
    )

    gf_m = fp.lam_spectral_filter(
        u_gp,
        dx=dx,
        dy=dy,
        nmsmax=nmsmax,
        nsmax=nsmax,
        kind="gaussian",
        cutoff=0.6,
        chunk_size=None,
    )
    gf_s = fp.lam_spectral_filter(
        u_gp,
        dx=dx,
        dy=dy,
        nmsmax=nmsmax,
        nsmax=nsmax,
        kind="gaussian",
        cutoff=0.6,
        chunk_size=1,
    )
    _assert_slabbed_matches(
        gf_m, gf_s, _dup2("ref_u_gauss_filtered"), rtol=rtol, atol=atol_gp, dt=dt
    )

    ln_m = fp.lam_spectral_norms(
        u_sp_mono,
        nx=nx,
        ny=ny,
        dx=dx,
        dy=dy,
        nmsmax=nmsmax,
        nsmax=nsmax,
        chunk_size=None,
    )
    ln_s = fp.lam_spectral_norms(
        u_sp_mono, nx=nx, ny=ny, dx=dx, dy=dy, nmsmax=nmsmax, nsmax=nsmax, chunk_size=1
    )
    exp_rms_1 = np.asarray(case["ref_u_rms"], dtype=np.float64)
    exp_rms = np.concatenate([exp_rms_1, 0.5 * exp_rms_1], axis=0)
    lam_info = fp.lam_geometry_info(
        nx=nx, ny=ny, dx=dx, dy=dy, nmsmax=nmsmax, nsmax=nsmax
    )
    u_sp_f64 = np.asarray(u_sp_mono, dtype=np.float64)
    mode_re = u_sp_f64[:, 0::2]
    mode_im = np.where(lam_info["mode_weight"] == 1.0, 0.0, u_sp_f64[:, 1::2])
    exp_max_amp = np.max(np.hypot(mode_re, mode_im), axis=-1)
    np.testing.assert_allclose(ln_m["rms"], exp_rms, rtol=rtol, atol=atol_gp)
    np.testing.assert_allclose(
        ln_m["total_energy"], exp_rms**2, rtol=rtol, atol=atol_gp
    )
    np.testing.assert_allclose(
        ln_m["mean"], _dup2("ref_u_mean"), rtol=rtol, atol=atol_gp
    )
    np.testing.assert_allclose(ln_m["max_amp"], exp_max_amp, rtol=rtol, atol=atol_gp)
    for k in ("rms", "total_energy", "mean", "max_amp"):
        np.testing.assert_allclose(ln_s[k], ln_m[k], rtol=rtol, atol=atol_gp)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_schmidt_tilted_stretched_parity(dtype: Any) -> None:
    if not _has_native_backend():
        pytest.skip("compiled fullpos._fullpos_rs extension not available")
    import fullpos as fp

    case = _load_cases()["schmidt_stretched"]
    grid_name = str(case["grid"])
    ntrunc = int(case["ntrunc"])
    rstret = float(case["rstret"])
    lon_p = float(case["lon_p"])
    lat_p = float(case["lat_p"])

    dt = np.dtype(dtype)
    is_f32 = dt == np.float32
    rtol = 2e-4 if is_f32 else 1e-11
    atol_gp = 5e-3 if is_f32 else 1e-10
    atol_sp = 2e-3 if is_f32 else 1e-10

    coords = fp.schmidt_coordinates(grid_name, rstret=rstret, lon_p=lon_p, lat_p=lat_p)
    dlon = (
        (coords["lon_geo"] - np.asarray(case["ref_lon_geo"], dtype=np.float64) + 180.0)
        % 360.0
    ) - 180.0
    np.testing.assert_allclose(dlon, 0.0, atol=1e-11)
    np.testing.assert_allclose(
        coords["lat_geo"],
        np.asarray(case["ref_lat_geo"], dtype=np.float64),
        rtol=1e-12,
        atol=1e-12,
    )
    np.testing.assert_allclose(
        coords["map_factor"],
        np.asarray(case["ref_map_factor"], dtype=np.float64),
        rtol=1e-13,
        atol=1e-13,
    )
    np.testing.assert_allclose(
        coords["cos_alpha"],
        np.asarray(case["ref_cos_alpha"], dtype=np.float64),
        rtol=1e-12,
        atol=1e-12,
    )
    np.testing.assert_allclose(
        coords["sin_alpha"],
        np.asarray(case["ref_sin_alpha"], dtype=np.float64),
        rtol=1e-12,
        atol=1e-12,
    )

    gp_in_1 = np.asarray(case["gp_input"], dtype=dt)
    gp_in = np.concatenate([gp_in_1, 0.5 * gp_in_1], axis=0)
    for p_pow, exp_key in ((0, "ec_schmidt_fit_p0"), (1, "ec_schmidt_fit_p1")):
        exp_1 = np.asarray(case[exp_key], dtype=np.float64)
        exp_2 = np.concatenate([exp_1, 0.5 * exp_1], axis=0)
        sp_m = fp.schmidt_spectral_fit(
            gp_in,
            grid=grid_name,
            ntrunc=ntrunc,
            rstret=rstret,
            lon_p=lon_p,
            lat_p=lat_p,
            map_factor_power=p_pow,
            chunk_size=None,
        )
        sp_s = fp.schmidt_spectral_fit(
            gp_in,
            grid=grid_name,
            ntrunc=ntrunc,
            rstret=rstret,
            lon_p=lon_p,
            lat_p=lat_p,
            map_factor_power=p_pow,
            chunk_size=1,
            num_threads=1,
        )
        _assert_slabbed_matches(sp_m, sp_s, exp_2, rtol=rtol, atol=atol_sp, dt=dt)

    sp_p1 = fp.schmidt_spectral_fit(
        gp_in,
        grid=grid_name,
        ntrunc=ntrunc,
        rstret=rstret,
        lon_p=lon_p,
        lat_p=lat_p,
        map_factor_power=1,
        chunk_size=None,
    )
    syn_1 = np.asarray(case["ec_schmidt_syn_p1"], dtype=np.float64)
    syn_2 = np.concatenate([syn_1, 0.5 * syn_1], axis=0)
    syn_m = fp.schmidt_spectral_synthesis(
        sp_p1,
        grid=grid_name,
        ntrunc=ntrunc,
        rstret=rstret,
        lon_p=lon_p,
        lat_p=lat_p,
        map_factor_power=1,
        chunk_size=None,
    )
    syn_s = fp.schmidt_spectral_synthesis(
        sp_p1,
        grid=grid_name,
        ntrunc=ntrunc,
        rstret=rstret,
        lon_p=lon_p,
        lat_p=lat_p,
        map_factor_power=1,
        chunk_size=1,
        num_threads=1,
    )
    _assert_slabbed_matches(syn_m, syn_s, syn_2, rtol=rtol, atol=atol_gp, dt=dt)

    std_gp_1 = np.asarray(case["regrid_std_gp"], dtype=dt)
    std_gp = np.concatenate([std_gp_1, 0.5 * std_gp_1], axis=0)
    exp_tilt_1 = np.asarray(case["regrid_tilted_exact"], dtype=np.float64)
    exp_tilt = np.concatenate([exp_tilt_1, 0.5 * exp_tilt_1], axis=0)
    reg_m = fp.schmidt_spectral_regrid(
        std_gp,
        source_grid=grid_name,
        target_grid=grid_name,
        tgt_rstret=rstret,
        tgt_lon_p=lon_p,
        tgt_lat_p=lat_p,
        chunk_size=None,
    )
    reg_s = fp.schmidt_spectral_regrid(
        std_gp,
        source_grid=grid_name,
        target_grid=grid_name,
        tgt_rstret=rstret,
        tgt_lon_p=lon_p,
        tgt_lat_p=lat_p,
        chunk_size=1,
        num_threads=1,
    )
    _assert_slabbed_matches(
        reg_m, reg_s, exp_tilt, rtol=rtol, atol=1e-2 if is_f32 else 1e-10, dt=dt
    )


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_healpix_spherical_harmonic_parity(dtype: Any) -> None:
    if not _has_native_backend():
        pytest.skip("compiled fullpos._fullpos_rs extension not available")
    import fullpos as fp

    case = _load_cases()["healpix_sh"]
    ring_grid = str(case["ring_grid"])
    nested_grid = str(case["nested_grid"])
    ntrunc = int(case["ntrunc"])

    dt = np.dtype(dtype)
    is_f32 = dt == np.float32
    rtol = 2e-4 if is_f32 else 1e-11
    atol = 2e-4 if is_f32 else 1e-11

    np.testing.assert_allclose(
        fp.grid_latitudes(ring_grid),
        np.asarray(case["ref_lats_deg"], dtype=np.float64),
        rtol=1e-13,
        atol=1e-13,
    )
    np.testing.assert_allclose(
        fp.grid_longitudes(ring_grid),
        np.asarray(case["ref_lons_deg"], dtype=np.float64),
        rtol=1e-13,
        atol=1e-13,
    )

    coeffs_1 = np.asarray(case["coeffs"], dtype=dt)
    coeffs = np.concatenate([coeffs_1, -0.5 * coeffs_1], axis=0)
    exp_c = np.concatenate(
        [
            np.asarray(case["coeffs"], dtype=np.float64),
            -0.5 * np.asarray(case["coeffs"], dtype=np.float64),
        ],
        axis=0,
    )
    for grid_name, exp_key in (
        (ring_grid, "ref_ring_gp"),
        (nested_grid, "ref_nested_gp"),
    ):
        exp_g1 = np.asarray(case[exp_key], dtype=np.float64)
        exp_g = np.concatenate([exp_g1, -0.5 * exp_g1], axis=0)
        syn_m = fp.healpix_synthesis(coeffs, grid_name, ntrunc=ntrunc, chunk_size=None)
        syn_s = fp.healpix_synthesis(
            coeffs, grid_name, ntrunc=ntrunc, chunk_size=1, num_threads=1
        )
        _assert_slabbed_matches(syn_m, syn_s, exp_g, rtol=rtol, atol=atol, dt=dt)

        fit_m = fp.healpix_fit(
            syn_m, grid_name, ntrunc=ntrunc, niter=8, chunk_size=None
        )
        fit_s = fp.healpix_fit(
            syn_m, grid_name, ntrunc=ntrunc, niter=8, chunk_size=1, num_threads=1
        )
        _assert_slabbed_matches(fit_m, fit_s, exp_c, rtol=rtol, atol=atol, dt=dt)


@pytest.mark.parametrize(
    "fixture_path",
    [STRETCHED_FILTERS_FIXTURE_PATH, SCHMIDT_TILTED_FIXTURE_PATH],
)
def test_openifs_cy49r1_stretched_spectral_fixtures_valid(
    fixture_path: pathlib.Path,
) -> None:
    assert fixture_path.is_file(), f"Missing Golden fixture: {fixture_path}"
    assert fixture_path.stat().st_size <= MAX_GOLDEN_FIXTURE_BYTES
    payload = load_golden_fixture(fixture_path)
    prov = payload["provenance"]
    assert prov["schema_version"] == 1
    assert prov["upstream_version"] == "CY49R1"
    assert prov["upstream_commit_sha"] == EXPECTED_CY49R1_STRETCHED_COMMIT
    assert (
        prov["generated_by"]
        == "tools/golden_drivers/gen_openifs_cy49r1_stretched_spectral.py"
    )


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_openifs_cy49r1_stretched_filters_parity(dtype: Any) -> None:
    if not _has_native_backend():
        pytest.skip("compiled fullpos._fullpos_rs extension not available")
    import dask.array as da
    import xarray as xr

    import fullpos as fp
    import fullpos._fullpos_rs as _fullpos_rs
    from fullpos.grids import parse_grid

    cases = _load_stretched_filter_cases()
    grid_name = str(cases["grid"])
    nsmax = int(cases["nsmax"])
    pl = np.full(
        parse_grid(grid_name).nlat, parse_grid(grid_name).work_nlon, dtype=np.int32
    )
    dt = np.dtype(dtype)
    is_f32 = dt == np.float32
    rtol = 2e-4 if is_f32 else 1e-11
    atol_sp = 2e-3 if is_f32 else 1e-12
    atol_gp = 5e-3 if is_f32 else 1e-12

    sp_1 = np.asarray(cases["input_spec"], dtype=dt)
    sp_batch = np.concatenate([sp_1, -0.5 * sp_1], axis=0)
    gp_1 = np.asarray(cases["input_gp"], dtype=dt)
    gp_batch = np.concatenate([gp_1, -0.5 * gp_1], axis=0)

    for run in cases["runs"].values():
        rstret = float(run["rstret"])
        filter_kind = str(run["filter_kind"])
        cutoff = int(run["cutoff"])
        selectivity = float(run["selectivity"])
        low_pass_exponent = float(run["low_pass_exponent"])
        gaussian_exponent = float(run["gaussian_exponent"])
        icmax = int(run["icmax"])

        gold_profile = np.asarray(run["profile"], dtype=np.float64)
        gold_packed = np.asarray(run["packed_blocks"], dtype=np.float64)
        gold_sp_1 = np.asarray(run["spos_spec"], dtype=np.float64)
        gold_sp = np.concatenate([gold_sp_1, -0.5 * gold_sp_1], axis=0)
        gold_gp_1 = np.asarray(run["spos_gp"], dtype=np.float64)
        gold_gp = np.concatenate([gold_gp_1, -0.5 * gold_gp_1], axis=0)

        # Exact ICMAX matrix parity against compiled FPFILTER / CPFPFILTER + DILAT_DEVIATION
        sfilt_exact = fp.build_stretched_filter_matrix(
            nsmax,
            rstret,
            filter_kind=filter_kind,
            cutoff=cutoff,
            selectivity=selectivity,
            low_pass_exponent=low_pass_exponent,
            gaussian_exponent=gaussian_exponent,
            kfpcmax=icmax,
        )
        np.testing.assert_allclose(
            sfilt_exact.profile, gold_profile, rtol=1e-11, atol=1e-12, equal_nan=True
        )
        np.testing.assert_allclose(
            sfilt_exact.packed_matrix,
            gold_packed,
            rtol=1e-11,
            atol=1e-12,
            equal_nan=True,
        )
        assert abs(sfilt_exact.max_deviation - float(run["dilat_deviation"])) < 1e-12

        # Default Bernstein-selected matrix (`kfpcmax=None`) matches converged CPFPFILTER
        sfilt_def = fp.build_stretched_filter_matrix(
            nsmax,
            rstret,
            filter_kind=filter_kind,
            cutoff=cutoff,
            selectivity=selectivity,
            low_pass_exponent=low_pass_exponent,
            gaussian_exponent=gaussian_exponent,
        )
        np.testing.assert_allclose(
            sfilt_def.packed_matrix,
            gold_packed,
            rtol=1e-11,
            atol=1e-12,
            equal_nan=True,
        )

        # 1. Spectral-space SPOS: Owned (cached) vs Packed (dict & native slice)
        sp_owned_m = sfilt_def.apply_coefficients(sp_batch, chunk_size=None)
        sp_owned_s = sfilt_def.apply_coefficients(sp_batch, chunk_size=1, num_threads=1)
        _assert_slabbed_matches(
            sp_owned_m, sp_owned_s, gold_sp, rtol=rtol, atol=atol_sp, dt=dt
        )
        sp_packed_dict = fp.apply_stretched_filter(
            sp_batch, {"packed_matrix": gold_packed, "nsmax": nsmax}, chunk_size=1
        )
        sp_packed_raw = _fullpos_rs.apply_stretched_filter_spectral(
            sp_batch, nsmax, gold_packed
        )
        np.testing.assert_allclose(
            sp_packed_dict, gold_sp, rtol=rtol, atol=atol_sp, equal_nan=True
        )
        np.testing.assert_allclose(
            sp_packed_raw, gold_sp, rtol=rtol, atol=atol_sp, equal_nan=True
        )

        # 2. Fused grid-space SPOS: Owned cached, inline fused, Packed dict & native slice
        gp_owned_m = sfilt_def.apply(gp_batch, grid=grid_name, chunk_size=None)
        gp_owned_s = sfilt_def.apply(
            gp_batch, grid=grid_name, chunk_size=1, num_threads=1
        )
        _assert_slabbed_matches(
            gp_owned_m, gp_owned_s, gold_gp, rtol=rtol, atol=atol_gp, dt=dt
        )

        gp_inline = fp.apply_stretched_filter(
            gp_batch,
            grid=grid_name,
            nsmax=nsmax,
            rstret=rstret,
            filter_kind=filter_kind,
            cutoff=cutoff,
            selectivity=selectivity,
            low_pass_exponent=low_pass_exponent,
            gaussian_exponent=gaussian_exponent,
            chunk_size=1,
            num_threads=1,
        )
        gp_packed_dict = fp.apply_stretched_filter(
            gp_batch,
            {"packed_matrix": gold_packed, "nsmax": nsmax},
            grid=grid_name,
            chunk_size=1,
        )
        gp_packed_raw = _fullpos_rs.apply_stretched_filter_grid(
            gp_batch.reshape(2, -1), pl, nsmax, gold_packed
        ).reshape(gp_batch.shape)
        for cand in (gp_inline, gp_packed_dict, gp_packed_raw):
            assert cand.dtype == dt
            np.testing.assert_allclose(
                cand, gold_gp, rtol=rtol, atol=atol_gp, equal_nan=True
            )

        # 3. Lazy Dask & xarray-backed grid application matches monolithic path
        da_lazy = da.from_array(
            gp_batch, chunks=(1, gp_batch.shape[1], gp_batch.shape[2])
        )
        xr_da = xr.DataArray(da_lazy, dims=("field", "latitude", "longitude"))
        res_lazy = fp.apply_stretched_filter(
            xr_da.data, sfilt_def, grid=grid_name, axis=(-2, -1), chunk_size=1
        )
        assert isinstance(res_lazy, da.Array)
        res_computed = res_lazy.compute()
        assert res_computed.dtype == dt
        np.testing.assert_allclose(
            res_computed, gp_owned_m, rtol=rtol, atol=atol_gp, equal_nan=True
        )


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_openifs_cy49r1_tilted_schmidt_parity(dtype: Any) -> None:
    if not _has_native_backend():
        pytest.skip("compiled fullpos._fullpos_rs extension not available")
    import xarray as xr

    import fullpos as fp

    cases = _load_schmidt_tilted_cases()
    grid_name = str(cases["grid"])
    nsmax = int(cases["nsmax"])
    dt = np.dtype(dtype)
    is_f32 = dt == np.float32
    rtol = 2e-4 if is_f32 else 1e-11
    atol_gp = 5e-3 if is_f32 else 1e-12
    atol_sp = 2e-3 if is_f32 else 1e-12
    atol_uv = 5e-4 if is_f32 else 1e-12
    atol_vd = 1e-8 if is_f32 else 1e-12

    comp_gp_1 = np.asarray(cases["comp_scalar_gp"], dtype=dt)
    comp_gp = np.concatenate([comp_gp_1, -0.5 * comp_gp_1], axis=0)
    sp0_ref_1 = np.asarray(cases["ec_fit_p0"], dtype=np.float64)
    sp0_ref = np.concatenate([sp0_ref_1, -0.5 * sp0_ref_1], axis=0)
    std_sc_1 = np.asarray(cases["std_scalar_gp"], dtype=dt)
    std_sc = np.concatenate([std_sc_1, 0.5 * std_sc_1], axis=0)
    std_u_1 = np.asarray(cases["std_u_geo"], dtype=dt)
    std_u = np.concatenate([std_u_1, 0.5 * std_u_1], axis=0)
    std_v_1 = np.asarray(cases["std_v_geo"], dtype=dt)
    std_v = np.concatenate([std_v_1, 0.5 * std_v_1], axis=0)
    so3_src_1 = np.asarray(cases["so3_src_gp"], dtype=dt)
    so3_src = np.concatenate([so3_src_1, -0.5 * so3_src_1], axis=0)

    for cfg in cases["configs"].values():
        rstret = float(cfg["rstret"])
        lon_p = float(cfg["lon_p"])
        lat_p = float(cfg["lat_p"])

        # 1. Conformal coordinate geometry & map factor vs compiled OpenIFS CY49R1 SUGEM2
        coords = fp.schmidt_coordinates(
            grid_name, rstret=rstret, lon_p=lon_p, lat_p=lat_p
        )
        sugem_lon = np.asarray(cfg["sugem2_lon_geo"], dtype=np.float64)
        sugem_lat = np.asarray(cfg["sugem2_lat_geo"], dtype=np.float64)
        sugem_m = np.asarray(cfg["sugem2_map_factor"], dtype=np.float64)
        sugem_ca = np.asarray(cfg["sugem2_cos_alpha"], dtype=np.float64)
        sugem_sa = np.asarray(cfg["sugem2_sin_alpha"], dtype=np.float64)

        dlon = ((coords["lon_geo"] - sugem_lon + 180.0) % 360.0) - 180.0
        np.testing.assert_allclose(dlon, 0.0, atol=1e-10)
        np.testing.assert_allclose(
            coords["lat_geo"], sugem_lat, rtol=1e-11, atol=1e-12, equal_nan=True
        )
        np.testing.assert_allclose(
            coords["map_factor"], sugem_m, rtol=1e-11, atol=1e-12, equal_nan=True
        )
        np.testing.assert_allclose(
            coords["cos_alpha"], sugem_ca, rtol=1e-11, atol=1e-12, equal_nan=True
        )
        np.testing.assert_allclose(
            coords["sin_alpha"], sugem_sa, rtol=1e-11, atol=1e-12, equal_nan=True
        )
        ds_coords = fp.schmidt_coordinates(
            grid_name, rstret=rstret, lon_p=lon_p, lat_p=lat_p, as_dataset=True
        )
        np.testing.assert_allclose(
            ds_coords["map_factor"].values, sugem_m, rtol=1e-11, atol=1e-12
        )

        # 2. Computational-sphere spectral fit (p=0, 1) & synthesis (p=1) vs compiled ecTrans
        sp0_m = fp.schmidt_spectral_fit(
            comp_gp,
            grid=grid_name,
            ntrunc=nsmax,
            rstret=rstret,
            lon_p=lon_p,
            lat_p=lat_p,
            map_factor_power=0,
            chunk_size=None,
        )
        sp0_s = fp.schmidt_spectral_fit(
            comp_gp,
            grid=grid_name,
            ntrunc=nsmax,
            rstret=rstret,
            lon_p=lon_p,
            lat_p=lat_p,
            map_factor_power=0,
            chunk_size=1,
            num_threads=1,
        )
        _assert_slabbed_matches(sp0_m, sp0_s, sp0_ref, rtol=rtol, atol=atol_sp, dt=dt)

        sp1_ref_1 = np.asarray(cfg["ec_fit_p1"], dtype=np.float64)
        sp1_ref = np.concatenate([sp1_ref_1, -0.5 * sp1_ref_1], axis=0)
        sp1_m = fp.schmidt_spectral_fit(
            comp_gp,
            grid=grid_name,
            ntrunc=nsmax,
            rstret=rstret,
            lon_p=lon_p,
            lat_p=lat_p,
            map_factor_power=1,
            chunk_size=None,
        )
        sp1_s = fp.schmidt_spectral_fit(
            comp_gp,
            grid=grid_name,
            ntrunc=nsmax,
            rstret=rstret,
            lon_p=lon_p,
            lat_p=lat_p,
            map_factor_power=1,
            chunk_size=1,
            num_threads=1,
        )
        _assert_slabbed_matches(sp1_m, sp1_s, sp1_ref, rtol=rtol, atol=atol_sp, dt=dt)

        syn1_ref = comp_gp.astype(np.float64) * sugem_m[None, :, :]
        syn1_m = fp.schmidt_spectral_synthesis(
            sp0_ref.astype(dt),
            grid=grid_name,
            ntrunc=nsmax,
            rstret=rstret,
            lon_p=lon_p,
            lat_p=lat_p,
            map_factor_power=1,
            chunk_size=None,
        )
        syn1_s = fp.schmidt_spectral_synthesis(
            sp0_ref.astype(dt),
            grid=grid_name,
            ntrunc=nsmax,
            rstret=rstret,
            lon_p=lon_p,
            lat_p=lat_p,
            map_factor_power=1,
            chunk_size=1,
            num_threads=1,
        )
        _assert_slabbed_matches(
            syn1_m, syn1_s, syn1_ref, rtol=rtol, atol=atol_gp, dt=dt
        )

        # 3. Compass wind rotation & stretched vorticity/divergence vs SUGEM2 + ecTrans
        ug_1 = np.asarray(cfg["u_geo_target"], dtype=dt)
        vg_1 = np.asarray(cfg["v_geo_target"], dtype=dt)
        ug_b = np.concatenate([ug_1, 0.5 * ug_1], axis=0)
        vg_b = np.concatenate([vg_1, 0.5 * vg_1], axis=0)
        uc_m, vc_m = fp.schmidt_rotate_winds(
            ug_b,
            vg_b,
            grid=grid_name,
            rstret=rstret,
            lon_p=lon_p,
            lat_p=lat_p,
            direction="geo_to_comp",
            scale_by_map_factor=False,
            chunk_size=None,
        )
        uc_s, vc_s = fp.schmidt_rotate_winds(
            ug_b,
            vg_b,
            grid=grid_name,
            rstret=rstret,
            lon_p=lon_p,
            lat_p=lat_p,
            direction="geo_to_comp",
            scale_by_map_factor=False,
            chunk_size=1,
            num_threads=1,
        )
        assert uc_m.dtype == dt and vc_m.dtype == dt
        vor_ref_1 = np.asarray(cfg["ec_vor_reduced_spec"], dtype=np.float64)
        div_ref_1 = np.asarray(cfg["ec_div_reduced_spec"], dtype=np.float64)
        vor_ref = np.concatenate([vor_ref_1, 0.5 * vor_ref_1], axis=0)
        div_ref = np.concatenate([div_ref_1, 0.5 * div_ref_1], axis=0)
        vor_m, div_m = fp.spectral_vordiv(
            uc_m, vc_m, grid=grid_name, ntrunc=nsmax, rstret=rstret, axis=(-2, -1)
        )
        vor_s, div_s = fp.spectral_vordiv(
            uc_s, vc_s, grid=grid_name, ntrunc=nsmax, rstret=rstret, axis=(-2, -1)
        )
        _assert_slabbed_matches(vor_m, vor_s, vor_ref, rtol=rtol, atol=atol_vd, dt=dt)
        _assert_slabbed_matches(div_m, div_s, div_ref, rtol=rtol, atol=atol_vd, dt=dt)

        # 4. Tier 1 (untilted rstret), Tier 2 (SO(3) Wigner-D), and Tier 3 scalar/vector regridding
        t1_ref_1 = np.asarray(cfg["tier1_scalar_exact"], dtype=np.float64)
        t1_ref = np.concatenate([t1_ref_1, 0.5 * t1_ref_1], axis=0)
        t1_m = fp.schmidt_spectral_regrid(
            std_sc,
            source_grid=grid_name,
            target_grid=grid_name,
            tgt_rstret=rstret,
            tgt_lon_p=0.0,
            tgt_lat_p=90.0,
            chunk_size=None,
        )
        t1_s = fp.schmidt_spectral_regrid(
            std_sc,
            source_grid=grid_name,
            target_grid=grid_name,
            tgt_rstret=rstret,
            tgt_lon_p=0.0,
            tgt_lat_p=90.0,
            chunk_size=1,
            num_threads=1,
        )
        _assert_slabbed_matches(t1_m, t1_s, t1_ref, rtol=rtol, atol=atol_gp, dt=dt)

        t2_ref_1 = np.asarray(cfg["tier2_so3_rot_spec"], dtype=np.float64)
        t2_ref = np.concatenate([t2_ref_1, -0.5 * t2_ref_1], axis=0)
        t2_m = fp.schmidt_spectral_regrid(
            so3_src,
            source_grid=grid_name,
            target_grid=grid_name,
            tgt_rstret=1.0,
            tgt_lon_p=lon_p,
            tgt_lat_p=lat_p,
            chunk_size=None,
        )
        t2_s = fp.schmidt_spectral_regrid(
            so3_src,
            source_grid=grid_name,
            target_grid=grid_name,
            tgt_rstret=1.0,
            tgt_lon_p=lon_p,
            tgt_lat_p=lat_p,
            chunk_size=1,
            num_threads=1,
        )
        t2_sp_m = fp.spectral_fit(t2_m, grid=grid_name, ntrunc=nsmax)
        t2_sp_s = fp.spectral_fit(t2_s, grid=grid_name, ntrunc=nsmax)
        _assert_slabbed_matches(
            t2_sp_m, t2_sp_s, t2_ref, rtol=rtol, atol=atol_sp, dt=dt
        )

        t3_ref_1 = np.asarray(cfg["tier3_scalar_exact"], dtype=np.float64)
        t3_ref = np.concatenate([t3_ref_1, 0.5 * t3_ref_1], axis=0)
        t3_m = fp.schmidt_spectral_regrid(
            std_sc,
            source_grid=grid_name,
            target_grid=grid_name,
            tgt_rstret=rstret,
            tgt_lon_p=lon_p,
            tgt_lat_p=lat_p,
            chunk_size=None,
        )
        t3_s = fp.schmidt_spectral_regrid(
            std_sc,
            source_grid=grid_name,
            target_grid=grid_name,
            tgt_rstret=rstret,
            tgt_lon_p=lon_p,
            tgt_lat_p=lat_p,
            chunk_size=1,
            num_threads=1,
        )
        _assert_slabbed_matches(t3_m, t3_s, t3_ref, rtol=rtol, atol=atol_gp, dt=dt)

        ug_exp = np.concatenate(
            [
                np.asarray(cfg["u_geo_target"], dtype=np.float64),
                0.5 * np.asarray(cfg["u_geo_target"], dtype=np.float64),
            ],
            axis=0,
        )
        vg_exp = np.concatenate(
            [
                np.asarray(cfg["v_geo_target"], dtype=np.float64),
                0.5 * np.asarray(cfg["v_geo_target"], dtype=np.float64),
            ],
            axis=0,
        )
        u3_m, v3_m = fp.schmidt_spectral_regrid_vector(
            std_u,
            std_v,
            source_grid=grid_name,
            target_grid=grid_name,
            tgt_rstret=rstret,
            tgt_lon_p=lon_p,
            tgt_lat_p=lat_p,
            chunk_size=None,
        )
        u3_s, v3_s = fp.schmidt_spectral_regrid_vector(
            std_u,
            std_v,
            source_grid=grid_name,
            target_grid=grid_name,
            tgt_rstret=rstret,
            tgt_lon_p=lon_p,
            tgt_lat_p=lat_p,
            chunk_size=1,
            num_threads=1,
        )
        _assert_slabbed_matches(u3_m, u3_s, ug_exp, rtol=rtol, atol=atol_uv, dt=dt)
        _assert_slabbed_matches(v3_m, v3_s, vg_exp, rtol=rtol, atol=atol_uv, dt=dt)

        # 5. Lazy Dask-backed xarray DataArray scalar & vector parity (only run once on f64)
        if not is_f32:
            da_sc = xr.DataArray(
                std_sc,
                dims=("field", "latitude", "longitude"),
                name="scalar",
            ).chunk({"field": 1})
            da_t3 = fp.schmidt_spectral_regrid(
                da_sc,
                source_grid=grid_name,
                target_grid=grid_name,
                tgt_rstret=rstret,
                tgt_lon_p=lon_p,
                tgt_lat_p=lat_p,
                chunk_size=1,
            )
            assert da_t3.chunks is not None
            assert da_t3.attrs["fullpos_schmidt_rstret"] == pytest.approx(rstret)
            np.testing.assert_allclose(
                da_t3.compute().values,
                t3_m,
                rtol=1e-11,
                atol=1e-12,
                equal_nan=True,
            )

            da_u = xr.DataArray(
                std_u, dims=("field", "latitude", "longitude"), name="u"
            ).chunk({"field": 1})
            da_v = xr.DataArray(
                std_v, dims=("field", "latitude", "longitude"), name="v"
            ).chunk({"field": 1})
            da_u3, da_v3 = fp.schmidt_spectral_regrid_vector(
                da_u,
                da_v,
                source_grid=grid_name,
                target_grid=grid_name,
                tgt_rstret=rstret,
                tgt_lon_p=lon_p,
                tgt_lat_p=lat_p,
                chunk_size=1,
            )
            assert da_u3.chunks is not None and da_v3.chunks is not None
            np.testing.assert_allclose(
                da_u3.compute().values, u3_m, rtol=1e-11, atol=1e-12, equal_nan=True
            )
            np.testing.assert_allclose(
                da_v3.compute().values, v3_m, rtol=1e-11, atol=1e-12, equal_nan=True
            )
