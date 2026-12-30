from __future__ import annotations

import numpy as np
import pytest

from fullpos import _fullpos_rs
from fullpos.grids import gaussian_latitudes, parse_grid
from fullpos.spectral import (
    fpuv2kp,
    helmholtz_decomposition,
    spectral_norms,
    spectral_streamfunction_velocity_potential,
    spectral_synthesis,
    spectral_vordiv,
    spectral_wind_synthesis,
    stretched_map_factor,
)

RA = 6_371_229.0


def _pl_for(grid_name: str) -> np.ndarray:
    grid = parse_grid(grid_name)
    if grid.pl is None:
        return np.full(grid.nlat, grid.work_nlon, dtype=np.int32)
    return np.asarray(grid.pl, dtype=np.int32)


def _synthetic_vordiv(
    ntrunc: int, nfield: int, *, dtype=np.float64
) -> tuple[np.ndarray, np.ndarray]:
    nspec2 = (ntrunc + 1) * (ntrunc + 2)
    vor = np.zeros((nfield, nspec2), dtype=np.float64)
    div = np.zeros((nfield, nspec2), dtype=np.float64)
    for f in range(nfield):
        pos = 0
        for m in range(ntrunc + 1):
            for n in range(m, ntrunc + 1):
                if n >= 1:
                    scale = 1.0e-5 / (n * n + 1.0)
                    phase = 0.73 * (f + 1) + 0.41 * m + 0.19 * n
                    vor[f, pos] = scale * np.sin(phase)
                    div[f, pos] = 0.65 * scale * np.cos(1.3 * phase)
                    if m > 0:
                        vor[f, pos + 1] = scale * np.cos(0.9 * phase)
                        div[f, pos + 1] = 0.65 * scale * np.sin(1.1 * phase)
                pos += 2
    return vor.astype(dtype, copy=False), div.astype(dtype, copy=False)


def _grid_area_rms(values: np.ndarray, grid_name: str) -> np.ndarray:
    grid = parse_grid(grid_name)
    nodes, weights_std = np.polynomial.legendre.leggauss(grid.nlat)
    # IFS weights sum to 1.0 over [-1, 1], ordered north-to-south.
    weights = (0.5 * weights_std)[::-1]
    arr = np.asarray(values, dtype=np.float64)
    flat = arr.reshape((-1, grid.size))
    pl = _pl_for(grid_name)
    out = np.zeros(flat.shape[0], dtype=np.float64)
    for f in range(flat.shape[0]):
        acc = 0.0
        off = 0
        for jgl, nlon in enumerate(pl):
            row = flat[f, off : off + int(nlon)]
            acc += weights[jgl] * float(np.mean(row * row))
            off += int(nlon)
        out[f] = np.sqrt(acc)
    return out


@pytest.mark.parametrize("grid_name,ntrunc", [("F16", 15), ("O16", 15), ("O32", 31)])
def test_helmholtz_identity_and_pure_rotational_divergent_modes(
    grid_name: str, ntrunc: int
) -> None:
    vor_spec, div_spec = _synthetic_vordiv(ntrunc, 4, dtype=np.float64)
    u, v = spectral_wind_synthesis(vor_spec, div_spec, grid=grid_name, ntrunc=ntrunc)
    axis = -1 if grid_name.startswith("O") else (-2, -1)

    res = helmholtz_decomposition(
        u,
        v,
        grid=grid_name,
        ntrunc=ntrunc,
        include_potentials=True,
        include_vordiv=True,
        include_ke=True,
        axis=axis,
        chunk_size=2,
    )
    assert set(res) == {
        "u_rot",
        "v_rot",
        "u_div",
        "v_div",
        "psi",
        "chi",
        "vo",
        "div",
        "ke",
    }
    for arr in res.values():
        assert arr.shape == u.shape
        assert arr.dtype == np.float64

    # 1. Exact Helmholtz reconstruction u_rot + u_div == u, v_rot + v_div == v (< 1e-13 rel).
    max_u = float(np.max(np.abs(u)))
    max_v = float(np.max(np.abs(v)))
    assert float(np.max(np.abs(res["u_rot"] + res["u_div"] - u))) / max_u < 1.0e-12
    assert float(np.max(np.abs(res["v_rot"] + res["v_div"] - v))) / max_v < 1.0e-12

    # 2. Kinetic energy exact identity.
    np.testing.assert_allclose(
        res["ke"], 0.5 * (u * u + v * v), rtol=1.0e-14, atol=1.0e-14
    )

    # 3. Direct streamfunction/velocity potential matches spectral fpuv2kp -> synthesis.
    psi_gp, chi_gp = spectral_streamfunction_velocity_potential(
        u, v, grid=grid_name, ntrunc=ntrunc, axis=axis, chunk_size=2
    )
    max_psi = float(np.max(np.abs(res["psi"])))
    max_chi = float(np.max(np.abs(res["chi"])))
    assert float(np.max(np.abs(psi_gp - res["psi"]))) / max_psi < 1.0e-13
    assert float(np.max(np.abs(chi_gp - res["chi"]))) / max_chi < 1.0e-13

    psi_s, chi_s = spectral_streamfunction_velocity_potential(
        vor_spec, div_spec, ntrunc=ntrunc, spectral_input=True
    )
    psi_ref = spectral_synthesis(psi_s, grid=grid_name, ntrunc=ntrunc)
    chi_ref = spectral_synthesis(chi_s, grid=grid_name, ntrunc=ntrunc)
    assert (
        float(np.max(np.abs(psi_gp - psi_ref))) / float(np.max(np.abs(psi_ref)))
        < 1.0e-12
    )
    assert (
        float(np.max(np.abs(chi_gp - chi_ref))) / float(np.max(np.abs(chi_ref)))
        < 1.0e-12
    )

    # 4. Pure rotational wind: chi == 0, div == 0, u_div == 0, v_div == 0 (< 1e-13 rel).
    zero_spec = np.zeros_like(vor_spec)
    u_rot_in, v_rot_in = spectral_wind_synthesis(
        vor_spec, zero_spec, grid=grid_name, ntrunc=ntrunc
    )
    rot_dec = helmholtz_decomposition(
        u_rot_in,
        v_rot_in,
        grid=grid_name,
        ntrunc=ntrunc,
        include_potentials=True,
        include_vordiv=True,
        axis=axis,
    )
    assert float(np.max(np.abs(rot_dec["u_div"]))) / max_u < 1.0e-12
    assert float(np.max(np.abs(rot_dec["v_div"]))) / max_v < 1.0e-12
    assert (
        float(np.max(np.abs(rot_dec["chi"]))) / float(np.max(np.abs(psi_ref))) < 1.0e-12
    )
    assert float(np.max(np.abs(rot_dec["div"]))) < 1.0e-15
    assert float(np.max(np.abs(rot_dec["u_rot"] - u_rot_in))) / max_u < 1.0e-12
    assert float(np.max(np.abs(rot_dec["v_rot"] - v_rot_in))) / max_v < 1.0e-12

    # 5. Pure divergent wind: psi == 0, vo == 0, u_rot == 0, v_rot == 0 (< 1e-13 rel).
    u_div_in, v_div_in = spectral_wind_synthesis(
        zero_spec, div_spec, grid=grid_name, ntrunc=ntrunc
    )
    div_dec = helmholtz_decomposition(
        u_div_in,
        v_div_in,
        grid=grid_name,
        ntrunc=ntrunc,
        include_potentials=True,
        include_vordiv=True,
        axis=axis,
    )
    assert float(np.max(np.abs(div_dec["u_rot"]))) / max_u < 1.0e-12
    assert float(np.max(np.abs(div_dec["v_rot"]))) / max_v < 1.0e-12
    assert (
        float(np.max(np.abs(div_dec["psi"]))) / float(np.max(np.abs(chi_ref))) < 1.0e-12
    )
    assert float(np.max(np.abs(div_dec["vo"]))) < 1.0e-15
    assert float(np.max(np.abs(div_dec["u_div"] - u_div_in))) / max_u < 1.0e-12
    assert float(np.max(np.abs(div_dec["v_div"] - v_div_in))) / max_v < 1.0e-12


def test_analytic_solid_body_rotation_and_dipole_streamfunction_exact() -> None:
    grid_name = "F16"
    grid = parse_grid(grid_name)
    lats_rad = np.deg2rad(gaussian_latitudes(grid.nlat))
    lons_rad = np.linspace(0.0, 2.0 * np.pi, grid.work_nlon, endpoint=False)
    sin_lat = np.sin(lats_rad)[:, None]
    cos_lat = np.cos(lats_rad)[:, None]
    cos_lon = np.cos(lons_rad)[None, :]
    sin_lon = np.sin(lons_rad)[None, :]

    # Analytic spherical harmonic test:
    # psi = -u0 * RA * sin(lat) + A * cos(lat) * sin(lat) * cos(lon)  (n=1,m=0 + n=2,m=1)
    # chi =  chi0 * sin(lat)                                          (n=1,m=0)
    # u = -(1/RA) d(psi)/d(lat) + (1/(RA cos lat)) d(chi)/d(lon)
    #   = u0 * cos(lat) - (A / RA) * (cos^2(lat) - sin^2(lat)) * cos(lon)
    # v = +(1/(RA cos lat)) d(psi)/d(lon) + (1/RA) d(chi)/d(lat)
    #   = -(A / RA) * sin(lat) * sin(lon) + (chi0 / RA) * cos(lat)
    u0 = 20.0
    a_psi = 3.0e7
    chi0 = 1.2e7

    expected_psi = -u0 * RA * sin_lat + a_psi * cos_lat * sin_lat * cos_lon
    expected_chi = np.broadcast_to(chi0 * sin_lat, (grid.nlat, grid.work_nlon)).copy()
    u_rot_exact = u0 * cos_lat - (a_psi / RA) * (cos_lat**2 - sin_lat**2) * cos_lon
    v_rot_exact = -(a_psi / RA) * sin_lat * sin_lon
    u_div_exact = np.zeros_like(u_rot_exact)
    v_div_exact = np.broadcast_to(
        (chi0 / RA) * cos_lat, (grid.nlat, grid.work_nlon)
    ).copy()
    # Eigenvalues: n=1 => -2/RA^2, n=2 => -6/RA^2
    expected_vo = (2.0 * u0 / RA) * sin_lat - (
        6.0 * a_psi / (RA * RA)
    ) * cos_lat * sin_lat * cos_lon
    expected_div = np.broadcast_to(
        (-2.0 * chi0 / (RA * RA)) * sin_lat, (grid.nlat, grid.work_nlon)
    ).copy()

    u = u_rot_exact + u_div_exact
    v = v_rot_exact + v_div_exact

    dec = helmholtz_decomposition(
        u,
        v,
        grid=grid_name,
        ntrunc=15,
        include_potentials=True,
        include_vordiv=True,
        include_ke=True,
    )
    np.testing.assert_allclose(dec["psi"], expected_psi, rtol=1.0e-13, atol=1.0e-6)
    np.testing.assert_allclose(dec["chi"], expected_chi, rtol=1.0e-13, atol=1.0e-6)
    np.testing.assert_allclose(dec["u_rot"], u_rot_exact, rtol=1.0e-13, atol=1.0e-12)
    np.testing.assert_allclose(dec["v_rot"], v_rot_exact, rtol=1.0e-13, atol=1.0e-12)
    np.testing.assert_allclose(dec["u_div"], u_div_exact, rtol=1.0e-13, atol=1.0e-12)
    np.testing.assert_allclose(dec["v_div"], v_div_exact, rtol=1.0e-13, atol=1.0e-12)
    np.testing.assert_allclose(dec["vo"], expected_vo, rtol=1.0e-13, atol=1.0e-18)
    np.testing.assert_allclose(dec["div"], expected_div, rtol=1.0e-13, atol=1.0e-18)

    # Check fpuv2kp gridpoint bundle matches identically.
    kp_gp = fpuv2kp(u, v, grid=grid_name, ntrunc=15)
    assert set(kp_gp) == {"psi", "chi", "vo", "div", "ke"}
    for key in ("psi", "chi", "vo", "div", "ke"):
        np.testing.assert_allclose(kp_gp[key], dec[key], rtol=1.0e-14, atol=1.0e-14)


def test_fpuv2kp_spectral_and_multilevel_axis_handling() -> None:
    ntrunc = 15
    # 4D wind batch: (time=2, level=3, lat=32, lon=64)
    vor_s, div_s = _synthetic_vordiv(ntrunc, 6, dtype=np.float64)
    u3, v3 = spectral_wind_synthesis(vor_s, div_s, grid="F16", ntrunc=ntrunc)
    u4 = u3.reshape((2, 3, 32, 64))
    v4 = v3.reshape((2, 3, 32, 64))

    # Spectral fpuv2kp matches explicit RLAPIN[n] = -RA^2 / (n*(n+1)).
    kp_spec = fpuv2kp(
        vor_s.reshape((2, 3, -1)), div_s.reshape((2, 3, -1)), ntrunc=ntrunc
    )
    assert kp_spec["psi"].shape == (2, 3, (ntrunc + 1) * (ntrunc + 2))
    pos = 0
    for m in range(ntrunc + 1):
        for n in range(m, ntrunc + 1):
            rlapin = 0.0 if n == 0 else -(RA * RA) / (n * (n + 1))
            np.testing.assert_allclose(
                kp_spec["psi"][:, :, pos],
                vor_s.reshape((2, 3, -1))[:, :, pos] * rlapin,
                rtol=1.0e-14,
                atol=1.0e-14,
            )
            if m == 0:
                np.testing.assert_array_equal(kp_spec["psi"][:, :, pos + 1], 0.0)
            pos += 2

    # Gridpoint spectral_vordiv round-trip on 4D batch.
    vor_rt, div_rt = spectral_vordiv(u4, v4, grid="F16", ntrunc=ntrunc, chunk_size=2)
    np.testing.assert_allclose(
        vor_rt, vor_s.reshape((2, 3, -1)), rtol=1.0e-12, atol=1.0e-17
    )
    np.testing.assert_allclose(
        div_rt, div_s.reshape((2, 3, -1)), rtol=1.0e-12, atol=1.0e-17
    )

    # Non-trailing axis ordering: (lat, time, level, lon) with axis=(0, 3).
    u_perm = np.transpose(u4, (2, 0, 1, 3))
    v_perm = np.transpose(v4, (2, 0, 1, 3))
    dec_std = helmholtz_decomposition(u4, v4, grid="F16", ntrunc=ntrunc, chunk_size=2)
    dec_perm = helmholtz_decomposition(
        u_perm, v_perm, grid="F16", ntrunc=ntrunc, axis=(0, 3), chunk_size=2
    )
    for key in ("u_rot", "v_rot", "u_div", "v_div", "psi", "chi"):
        assert dec_perm[key].shape == u_perm.shape
        np.testing.assert_allclose(
            np.transpose(dec_perm[key], (1, 2, 0, 3)),
            dec_std[key],
            rtol=1.0e-14,
            atol=1.0e-14,
        )


def test_stretched_map_factor_gm_and_rstret_scaling() -> None:
    grid_name = "F16"
    ntrunc = 15
    gm_unit = stretched_map_factor(grid_name, 1.0)
    np.testing.assert_array_equal(gm_unit, np.ones((32, 64), dtype=np.float64))

    rstret = 1.8
    gm_2d = stretched_map_factor(grid_name, rstret)
    assert gm_2d.shape == (32, 64)
    assert float(gm_2d[0, 0]) > 1.7  # near North Pole -> ~rstret
    assert float(gm_2d[-1, 0]) < 0.6  # near South Pole -> ~1/rstret

    vor_red, div_red = _synthetic_vordiv(ntrunc, 2, dtype=np.float64)
    u_red, v_red = spectral_wind_synthesis(
        vor_red, div_red, grid=grid_name, ntrunc=ntrunc
    )
    u_phys = u_red * gm_2d[None, :, :]
    v_phys = v_red * gm_2d[None, :, :]

    dec_rstret = helmholtz_decomposition(
        u_phys,
        v_phys,
        grid=grid_name,
        ntrunc=ntrunc,
        include_potentials=True,
        include_vordiv=True,
        rstret=rstret,
    )
    dec_gm = helmholtz_decomposition(
        u_phys,
        v_phys,
        grid=grid_name,
        ntrunc=ntrunc,
        include_potentials=True,
        include_vordiv=True,
        gm=gm_2d,
    )

    for key in dec_rstret:
        scale = max(float(np.max(np.abs(dec_gm[key]))), 1.0e-12)
        assert float(np.max(np.abs(dec_rstret[key] - dec_gm[key]))) / scale < 1.0e-13

    # Physical Helmholtz identity holds on stretched sphere: u_rot + u_div == u_phys.
    np.testing.assert_allclose(
        dec_rstret["u_rot"] + dec_rstret["u_div"], u_phys, rtol=1.0e-12, atol=1.0e-12
    )
    np.testing.assert_allclose(
        dec_rstret["v_rot"] + dec_rstret["v_div"], v_phys, rtol=1.0e-12, atol=1.0e-12
    )
    # Physical vorticity == gm^2 * reduced vorticity.
    vo_red_gp = spectral_synthesis(vor_red, grid=grid_name, ntrunc=ntrunc)
    np.testing.assert_allclose(
        dec_rstret["vo"],
        vo_red_gp * (gm_2d[None, :, :] ** 2),
        rtol=1.0e-12,
        atol=1.0e-17,
    )

    # Passing both gm and rstret must raise ValueError.
    with pytest.raises(ValueError, match="not both"):
        helmholtz_decomposition(
            u_phys, v_phys, grid=grid_name, ntrunc=ntrunc, gm=gm_2d, rstret=1.8
        )


def test_spectral_norms_parseval_and_metric_and_nd_shapes() -> None:
    ntrunc = 15
    grid_name = "F16"
    rng = np.random.default_rng(42)
    nspec2 = (ntrunc + 1) * (ntrunc + 2)
    raw = rng.normal(0.0, 1.0, size=(2, 3, nspec2))
    # Zero m=0 imaginary entries as required by ecTrans.
    raw[:, :, 1 : 2 * (ntrunc + 1) : 2] = 0.0

    # 1. Parseval identity on 3D (time=2, level=3, nspec2) array.
    gp = spectral_synthesis(raw, grid=grid_name, ntrunc=ntrunc)
    gp_rms = _grid_area_rms(gp, grid_name).reshape((2, 3))
    norms = spectral_norms(raw, ntrunc=ntrunc)

    assert norms["rms"].shape == (2, 3)
    assert norms["energy_by_n"].shape == (2, 3, ntrunc + 1)
    assert norms["rms_by_n"].shape == (2, 3, ntrunc + 1)
    assert norms["energy_by_m"].shape == (2, 3, ntrunc + 1)

    np.testing.assert_allclose(norms["rms"], gp_rms, rtol=1.0e-13, atol=1.0e-13)
    np.testing.assert_allclose(
        norms["rms_by_n"], np.sqrt(norms["energy_by_n"]), rtol=1.0e-14, atol=1.0e-14
    )
    np.testing.assert_allclose(
        np.sum(norms["energy_by_n"], axis=-1), norms["total_energy"], rtol=1.0e-14
    )
    np.testing.assert_allclose(
        np.sum(norms["energy_by_m"], axis=-1), norms["total_energy"], rtol=1.0e-14
    )
    np.testing.assert_allclose(norms["rms"] ** 2, norms["total_energy"], rtol=1.0e-14)

    # 2. 1D input returns scalar floats for rms/total_energy and 1D spectra.
    norms_1d = spectral_norms(raw[0, 0], ntrunc=ntrunc)
    assert isinstance(norms_1d["rms"], float)
    assert isinstance(norms_1d["total_energy"], float)
    assert norms_1d["energy_by_n"].shape == (ntrunc + 1,)
    assert norms_1d["rms_by_n"].shape == (ntrunc + 1,)
    assert norms_1d["energy_by_m"].shape == (ntrunc + 1,)
    np.testing.assert_allclose(norms_1d["rms"], gp_rms[0, 0], rtol=1.0e-13)
    np.testing.assert_allclose(
        norms_1d["rms_by_n"],
        np.sqrt(norms_1d["energy_by_n"]),
        rtol=1.0e-14,
        atol=1.0e-14,
    )
    np.testing.assert_allclose(
        np.sum(norms_1d["energy_by_n"]), norms_1d["total_energy"], rtol=1.0e-14
    )
    np.testing.assert_allclose(
        np.sum(norms_1d["energy_by_m"]), norms_1d["total_energy"], rtol=1.0e-14
    )
    np.testing.assert_allclose(
        norms_1d["rms"] ** 2, norms_1d["total_energy"], rtol=1.0e-14
    )

    # 3. Kinetic energy metric `-rlapin[n]` matches global area-mean (u^2 + v^2).
    vor_s, div_s = _synthetic_vordiv(ntrunc, 2, dtype=np.float64)
    u, v = spectral_wind_synthesis(vor_s, div_s, grid=grid_name, ntrunc=ntrunc)
    u_rms = _grid_area_rms(u, grid_name)
    v_rms = _grid_area_rms(v, grid_name)
    ke_metric = np.array(
        [0.0] + [(RA * RA) / (n * (n + 1)) for n in range(1, ntrunc + 1)]
    )
    ke_spec = (
        spectral_norms(vor_s, ntrunc=ntrunc, metric=ke_metric)["total_energy"]
        + spectral_norms(div_s, ntrunc=ntrunc, metric=ke_metric)["total_energy"]
    )
    np.testing.assert_allclose(ke_spec, u_rms**2 + v_rms**2, rtol=1.0e-13)

    # 4. zero_below_eps=True matches fpspnorms.F90:104.
    tiny = np.zeros(nspec2, dtype=np.float64)
    tiny[0] = 1.0e-18
    tiny_zero = spectral_norms(tiny, ntrunc=ntrunc, zero_below_eps=True)
    tiny_raw = spectral_norms(tiny, ntrunc=ntrunc, zero_below_eps=False)
    assert tiny_zero["rms"] == 0.0
    np.testing.assert_array_equal(tiny_zero["rms_by_n"], 0.0)
    assert tiny_raw["rms"] > 0.0
    assert tiny_raw["rms_by_n"][0] > 0.0


def test_f32_f64_parity_and_fortran_contiguous_safety() -> None:
    grid_name = "O16"
    ntrunc = 15
    pl = _pl_for(grid_name)
    vor_s, div_s = _synthetic_vordiv(ntrunc, 3, dtype=np.float64)
    u_f64, v_f64 = spectral_wind_synthesis(vor_s, div_s, grid=grid_name, ntrunc=ntrunc)
    u_f32 = u_f64.astype(np.float32)
    v_f32 = v_f64.astype(np.float32)

    dec_f64 = helmholtz_decomposition(
        u_f64,
        v_f64,
        grid=grid_name,
        ntrunc=ntrunc,
        include_potentials=True,
        include_vordiv=True,
        include_ke=True,
    )
    dec_f32 = helmholtz_decomposition(
        u_f32,
        v_f32,
        grid=grid_name,
        ntrunc=ntrunc,
        include_potentials=True,
        include_vordiv=True,
        include_ke=True,
    )
    for key in dec_f64:
        assert dec_f32[key].dtype == np.float32
        scale = max(float(np.max(np.abs(dec_f64[key]))), 1.0e-12)
        rel = (
            float(np.max(np.abs(dec_f32[key].astype(np.float64) - dec_f64[key])))
            / scale
        )
        assert rel < 1.0e-5, f"{key}: f32 rel diff = {rel:.3e}"

    # Direct PyO3 F-contiguous safety check (zero transpose hazard).
    u_f_order = np.asfortranarray(u_f64)
    v_f_order = np.asfortranarray(v_f64)
    vor_f_order = np.asfortranarray(vor_s)
    div_f_order = np.asfortranarray(div_s)
    assert not u_f_order.flags["C_CONTIGUOUS"]
    assert not vor_f_order.flags["C_CONTIGUOUS"]

    vc_c, dc_c = _fullpos_rs.uv_to_vordiv(u_f64, v_f64, pl, ntrunc)
    vc_f, dc_f = _fullpos_rs.uv_to_vordiv(u_f_order, v_f_order, pl, ntrunc)
    np.testing.assert_array_equal(vc_f, vc_c)
    np.testing.assert_array_equal(dc_f, dc_c)

    ps_c, cs_c = _fullpos_rs.fpuv2kp_spectral(vor_s, div_s, ntrunc)
    ps_f, cs_f = _fullpos_rs.fpuv2kp_spectral(vor_f_order, div_f_order, ntrunc)
    np.testing.assert_array_equal(ps_f, ps_c)
    np.testing.assert_array_equal(cs_f, cs_c)

    pg_c, cg_c = _fullpos_rs.streamfunction_velocity_potential(u_f64, v_f64, pl, ntrunc)
    pg_f, cg_f = _fullpos_rs.streamfunction_velocity_potential(
        u_f_order, v_f_order, pl, ntrunc
    )
    np.testing.assert_array_equal(pg_f, pg_c)
    np.testing.assert_array_equal(cg_f, cg_c)

    hd_c = _fullpos_rs.helmholtz_decomposition(
        u_f64,
        v_f64,
        pl,
        ntrunc,
        include_potentials=True,
        include_vordiv=True,
        include_ke=True,
    )
    hd_f = _fullpos_rs.helmholtz_decomposition(
        u_f_order,
        v_f_order,
        pl,
        ntrunc,
        include_potentials=True,
        include_vordiv=True,
        include_ke=True,
    )
    for key in hd_c:
        np.testing.assert_array_equal(hd_f[key], hd_c[key])

    kp_c = _fullpos_rs.fpuv2kp_grid(u_f64, v_f64, pl, ntrunc)
    kp_f = _fullpos_rs.fpuv2kp_grid(u_f_order, v_f_order, pl, ntrunc)
    for key in kp_c:
        np.testing.assert_array_equal(kp_f[key], kp_c[key])

    sn_c = _fullpos_rs.spectral_norms(vor_s, ntrunc)
    sn_f = _fullpos_rs.spectral_norms(vor_f_order, ntrunc)
    for key in sn_c:
        np.testing.assert_array_equal(sn_f[key], sn_c[key])
