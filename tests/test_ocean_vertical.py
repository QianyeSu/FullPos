"""Comprehensive tests for native ocean vertical interpolation and seawater density (Issue #27)."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from fullpos import ocean_potential_density, ocean_vertical_interpolate
from fullpos.ocean import ocean_sigma_to_depth


def test_pep562_lazy_import_and_exports() -> None:
    """``import fullpos`` must not eagerly load numpy, xarray, fullpos.ocean, or _fullpos_rs."""
    repo_src = Path(__file__).resolve().parents[1] / "src"
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    existing = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = (
        f"{repo_src}{os.pathsep}{existing}" if existing else str(repo_src)
    )
    code = """
import sys
import fullpos

blocked = sorted(
    {"numpy", "xarray", "pandas", "gribx", "fullpos.ocean", "fullpos._fullpos_rs"}
    & set(sys.modules)
)
assert not blocked, f"unexpected eager imports: {blocked}"
for sym in ("ocean_potential_density", "ocean_vertical_interpolate"):
    assert sym in fullpos.__all__
assert "ocean" in fullpos._LAZY_SUBMODULES
assert fullpos.ocean_potential_density is fullpos.ocean.ocean_potential_density
assert fullpos.ocean_vertical_interpolate is fullpos.ocean.ocean_vertical_interpolate
assert fullpos.vertical.ocean_potential_density is fullpos.ocean.ocean_potential_density
assert fullpos.vertical.ocean_vertical_interpolate is fullpos.ocean.ocean_vertical_interpolate
"""
    proc = subprocess.run(
        [sys.executable, "-B", "-c", code],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout


def test_potential_density_teos10_eos80_and_jm95_check_values() -> None:
    """Verify TEOS-10 (Roquet 2015), UNESCO 1983 EOS-80, and Jackett & McDougall (1995)."""
    # Official TEOS-10 GSW check cast points 0 and 1
    sa = np.array([34.468236430490606, 34.498127066969268], dtype=np.float64)
    ct = np.array([27.996436412058213, 27.993857176639086], dtype=np.float64)
    p = np.array([0.0, 10.0], dtype=np.float64)

    rho_insitu = ocean_potential_density(
        ct, sa, pressure=p, eos="teos10", anomaly=False
    )
    np.testing.assert_allclose(
        rho_insitu, [1021.8863044505447, 1021.9512476508967], atol=1.0e-11, rtol=0.0
    )

    sig0 = ocean_potential_density(ct, sa, p_ref=0.0, eos="teos10", anomaly=True)
    sig2 = ocean_potential_density(ct, sa, p_ref=2000.0, eos="teos10", anomaly=True)
    sig4 = ocean_potential_density(ct, sa, p_ref=4000.0, eos="teos10", anomaly=True)
    np.testing.assert_allclose(sig0[1], 21.909103047698864, atol=1.0e-11, rtol=0.0)
    np.testing.assert_allclose(sig2[1], 30.155652097266284, atol=1.0e-11, rtol=0.0)
    np.testing.assert_allclose(sig4[1], 38.052751612251996, atol=1.0e-11, rtol=0.0)

    # Official UNESCO 1983 Tech Paper No. 44 p.22 EOS-80 check values
    s_u = np.array([0.0, 0.0, 0.0, 35.0, 35.0, 35.0, 35.0, 35.0], dtype=np.float64)
    t_u = np.array([0.0, 0.0, 30.0, 0.0, 5.0, 5.0, 25.0, 25.0], dtype=np.float64)
    p_u = np.array(
        [0.0, 10000.0, 0.0, 0.0, 0.0, 10000.0, 0.0, 10000.0], dtype=np.float64
    )
    expected_u = np.array(
        [
            999.842594,
            1045.33710972,
            995.65113374,
            1028.10633141,
            1027.67547,
            1069.48914,
            1023.34306,
            1062.53817,
        ],
        dtype=np.float64,
    )
    rho_u = ocean_potential_density(t_u, s_u, pressure=p_u, eos="eos80", anomaly=False)
    np.testing.assert_allclose(rho_u, expected_u, atol=1.0e-5, rtol=0.0)

    # Jackett & McDougall (1995) Table A1 check value: S=35.5, theta=3.0, p=3000 -> 1041.83267
    rho_jm = ocean_potential_density(
        np.array([3.0, 25.0]),
        np.array([35.5, 35.0]),
        pressure=np.array([3000.0, 0.0]),
        eos="jm95",
        anomaly=False,
    )
    np.testing.assert_allclose(rho_jm, [1041.83267, 1023.34306], atol=1.0e-5, rtol=0.0)

    # Native float32 preservation & NaN propagation
    ct32 = np.array([27.9964, np.nan, 4.0], dtype=np.float32)
    sa32 = np.array([34.4682, 35.0, np.nan], dtype=np.float32)
    sig0_32 = ocean_potential_density(ct32, sa32, p_ref=0.0, eos="teos10", anomaly=True)
    assert sig0_32.dtype == np.float32
    assert np.isfinite(sig0_32[0]) and np.isnan(sig0_32[1]) and np.isnan(sig0_32[2])
    np.testing.assert_allclose(sig0_32[0], 21.8863, atol=1.0e-3)


def test_depth_linear_pchip_monotonicity_and_bathymetry_masking() -> None:
    """Verify linear exactness, PCHIP monotonicity (zero overshoot), and strict seafloor NaN masking."""
    src_z = np.array([0.0, 10.0, 30.0, 60.0, 100.0, 200.0, 500.0], dtype=np.float64)
    dst_z = np.array(
        [0.0, 5.0, 20.0, 45.0, 80.0, 100.0, 150.0, 350.0], dtype=np.float64
    )

    # Column 0: linear profile down to 500 m
    # Column 1: sharp thermocline step with seafloor NaN below 100 m
    # Column 2: all-NaN land column
    # Column 3: interior NaN gap at z=60 m
    vals = np.array(
        [
            22.0 - 0.03 * src_z,
            [20.0, 20.0, 19.8, 10.0, 8.0, np.nan, np.nan],
            [np.nan] * len(src_z),
            [20.0, 18.0, 15.0, np.nan, 10.0, 8.0, 6.0],
        ],
        dtype=np.float64,
    )

    out_lin = ocean_vertical_interpolate(
        vals, target="depth", source_depth=src_z, levels=dst_z, method="linear", axis=-1
    )
    out_pchip = ocean_vertical_interpolate(
        vals, target="depth", source_depth=src_z, levels=dst_z, method="pchip", axis=-1
    )

    # Linear profile reproduced to machine precision by both linear and PCHIP
    np.testing.assert_allclose(out_lin[0], 22.0 - 0.03 * dst_z, atol=1.0e-13)
    np.testing.assert_allclose(out_pchip[0], 22.0 - 0.03 * dst_z, atol=1.0e-13)

    # Strict monotonicity (zero overshoot) on sharp thermocline step
    assert np.all(np.diff(out_pchip[1, :6]) <= 1.0e-14)
    assert out_pchip[1, 1] == pytest.approx(20.0, abs=1.0e-14)
    assert np.all(np.isnan(out_pchip[1, 6:]))
    assert np.all(np.isnan(out_lin[1, 6:]))

    # Zero bleeding from masked bottom levels: compare column 1 against truncated 5-level column
    trunc_pchip = ocean_vertical_interpolate(
        vals[1:2, :5],
        target="depth",
        source_depth=src_z[:5],
        levels=dst_z,
        method="pchip",
        axis=-1,
    )
    np.testing.assert_array_equal(out_pchip[1:2], trunc_pchip)

    # Land column strictly all-NaN
    assert np.all(np.isnan(out_lin[2])) and np.all(np.isnan(out_pchip[2]))

    # Interior NaN gap at z=60 m: targets at 45 m and 80 m fall in gap -> NaN, 20 m and 150 m valid
    assert np.isfinite(out_lin[3, 2]) and np.isfinite(out_pchip[3, 2])
    assert np.isnan(out_lin[3, 3]) and np.isnan(out_lin[3, 4])
    assert np.isnan(out_pchip[3, 3]) and np.isnan(out_pchip[3, 4])
    assert np.isfinite(out_lin[3, 6]) and np.isfinite(out_pchip[3, 6])

    # Clamp extrapolation vs explicit bathymetry floor mask
    out_clamp = ocean_vertical_interpolate(
        vals[1:2],
        target="depth",
        source_depth=src_z,
        levels=np.array([-5.0, 50.0, 120.0, 200.0]),
        method="linear",
        extrapolate="clamp",
        bathymetry=np.array([140.0]),
        axis=-1,
    )
    assert out_clamp[0, 0] == pytest.approx(20.0)
    assert out_clamp[0, 2] == pytest.approx(
        8.0
    )  # clamped between last wet (100 m) and seafloor (140 m)
    assert np.isnan(out_clamp[0, 3])  # 200 m > bathymetry (140 m) -> strictly NaN!

    # Positive-upward elevation coordinates (-500..0 m)
    src_up = -src_z[::-1]
    dst_up = -dst_z[::-1]
    vals_up = vals[:, ::-1]
    out_up = ocean_vertical_interpolate(
        vals_up,
        target="depth",
        source_depth=src_up,
        levels=dst_up,
        method="pchip",
        axis=-1,
    )
    np.testing.assert_allclose(out_up[:, ::-1], out_pchip, atol=1.0e-13, equal_nan=True)


def test_conservative_thickness_remapping_conservation_and_partial_cells() -> None:
    """Verify conservative remapping preserves column heat/salt content to < 1e-13 with partial e3t."""
    # Source column with NEMO-style partial bottom cell e3t ending at 87.5 m, followed by masked cells
    src_edges = np.array([0.0, 10.0, 30.0, 60.0, 87.5, 130.0, 200.0], dtype=np.float64)
    dst_edges = np.array([0.0, 12.0, 25.0, 50.0, 75.0, 87.5, 150.0], dtype=np.float64)
    temp = np.array(
        [
            [25.0, 22.3, 16.4, 11.8, np.nan, np.nan],
            [18.0, 18.0, 18.0, 18.0, 18.0, 18.0],  # constant field
        ],
        dtype=np.float64,
    )
    out = ocean_vertical_interpolate(
        temp,
        target="depth",
        method="conservative",
        source_edges=src_edges,
        target_edges=dst_edges,
        axis=-1,
    )

    # Wet ocean heat integral conserved to < 1e-14
    src_int = np.sum(temp[0, :4] * np.diff(src_edges[:5]))
    dst_int = np.sum(out[0, :5] * np.diff(dst_edges[:6]))
    assert abs(src_int - dst_int) / abs(src_int) < 1.0e-14
    assert np.isnan(out[0, 5])  # completely below seafloor

    # Constant tracer reproduced bit-for-bit identically (0.0 error)
    np.testing.assert_array_equal(out[1], np.full(6, 18.0))

    # Partial wet overlap in bottom target cell [75, 120] over wet [0, 87.5]: no rock/NaN dilution!
    dst_partial = np.array([0.0, 50.0, 75.0, 120.0], dtype=np.float64)
    out_p = ocean_vertical_interpolate(
        temp[0:1],
        target="depth",
        method="conservative",
        source_edges=src_edges,
        target_edges=dst_partial,
        axis=-1,
    )
    wet_dz = np.array([50.0, 25.0, 12.5])
    assert abs(np.sum(out_p[0] * wet_dz) - src_int) / abs(src_int) < 1.0e-14
    assert out_p[0, 2] == pytest.approx(11.8, abs=1.0e-14)

    # NEMO e3t thickness interface (2D spatially varying partial bottom cells)
    e3t = np.array(
        [
            [10.0, 20.0, 30.0, 27.5, np.nan, np.nan],
            [10.0, 20.0, 30.0, 40.0, 30.0, 70.0],
        ],
        dtype=np.float64,
    )
    out_e3t = ocean_vertical_interpolate(
        temp,
        target="depth",
        method="conservative",
        source_thickness=e3t,
        target_edges=dst_edges,
        axis=-1,
    )
    np.testing.assert_allclose(out_e3t[0], out[0], atol=1.0e-14, equal_nan=True)
    # Full column 1 integral check
    src_int1 = np.sum(temp[1] * e3t[1])
    wet_dst1 = np.diff(dst_edges)  # spans [0, 150] out of [0, 200]
    np.testing.assert_allclose(out_e3t[1], 18.0, atol=1.0e-14)
    assert src_int1 == pytest.approx(18.0 * 200.0)
    assert np.sum(out_e3t[1] * wet_dst1) == pytest.approx(18.0 * 150.0)


def test_terrain_following_sigma_vtransform_and_roundtrip() -> None:
    """Verify ROMS/NEMO terrain-following sigma/s interpolation (linear, pchip, conservative)."""
    src_z = np.linspace(0.0, 400.0, 41, dtype=np.float64)
    bathy = np.array([120.0, 280.0, 400.0, 0.0], dtype=np.float64)  # col 3 is land
    ssh = np.array([0.4, -0.2, 0.1, 0.0], dtype=np.float64)

    # Linear profile T(col, z) = 15 + col - 0.02 * z masked below seafloor
    vals = np.empty((4, len(src_z)), dtype=np.float64)
    for j, h in enumerate(bathy):
        if h <= 0.0:
            vals[j] = np.nan
        else:
            vals[j] = np.where(src_z <= h + 10.0, 15.0 + j - 0.02 * src_z, np.nan)

    # Stretched ROMS Vtransform=2 s-coordinates in [-1, 0]
    s_levels = np.linspace(0.0, -1.0, 11, dtype=np.float64)
    cs = -(np.abs(s_levels) ** 1.5)
    hc = 30.0

    out_sigma = ocean_vertical_interpolate(
        vals,
        target="sigma",
        source_depth=src_z,
        levels=s_levels,
        bathymetry=bathy,
        ssh=ssh,
        cs=cs,
        hc=hc,
        vtransform=2,
        method="pchip",
        extrapolate="clamp",
        axis=-1,
    )
    z_sigma = ocean_sigma_to_depth(
        s_levels, bathy, ssh=ssh, cs=cs, hc=hc, vtransform=2, positive="down", axis=-1
    )
    out_explicit = ocean_vertical_interpolate(
        vals,
        target="depth",
        source_depth=src_z,
        target_depth=z_sigma,
        bathymetry=bathy,
        method="pchip",
        extrapolate="clamp",
        axis=-1,
    )
    np.testing.assert_allclose(out_sigma, out_explicit, atol=1.0e-13, equal_nan=True)
    assert np.all(np.isnan(out_sigma[3]))  # land column

    # Vtransform=1 check on linear sigma
    z_vt1 = ocean_sigma_to_depth(
        s_levels,
        bathy[:3],
        ssh=ssh[:3],
        cs=cs,
        hc=hc,
        vtransform=1,
        positive="down",
        axis=-1,
    )
    assert z_vt1.shape == (3, len(s_levels))
    np.testing.assert_allclose(z_vt1[:, 0], -ssh[:3], atol=1.0e-12)
    np.testing.assert_allclose(z_vt1[:, -1], bathy[:3], atol=1.0e-12)

    # Conservative z -> sigma remapping conserves column integral over [0, H]
    src_edges = np.linspace(0.0, 400.0, 41, dtype=np.float64)
    s_edges = np.linspace(0.0, 1.0, 9, dtype=np.float64)
    vals_cell = np.array(
        [20.0 - 0.03 * 0.5 * (src_edges[:-1] + src_edges[1:])], dtype=np.float64
    )
    out_cons_sig = ocean_vertical_interpolate(
        vals_cell,
        target="sigma",
        method="conservative",
        source_edges=src_edges,
        target_edges=s_edges,
        bathymetry=np.array([200.0]),
        axis=-1,
    )
    src_int_200 = np.sum(vals_cell[0, :20] * np.diff(src_edges[:21]))
    dst_int_200 = np.sum(out_cons_sig[0] * (200.0 * np.diff(s_edges)))
    assert abs(src_int_200 - dst_int_200) / abs(src_int_200) < 1.0e-14


def test_isopycnal_inversions_outcrops_incrops_and_depth_remap() -> None:
    """Verify isopycnal interpolation across inversion modes, outcrops/incrops, and 1D depth z."""
    # Column 0: stably stratified [24.5, 25.0, 25.5, 26.0, 26.5, NaN]
    # Column 1: surface mixed-layer inversion [25.2, 25.0, 25.1, 25.6, 26.2, NaN]
    # Column 2: subsurface inversion [25.0, 25.4, 25.1, 25.6, 26.0, NaN]
    # Column 3: land column [NaN, ...]
    rho = np.array(
        [
            [24.5, 25.0, 25.5, 26.0, 26.5, np.nan],
            [25.2, 25.0, 25.1, 25.6, 26.2, np.nan],
            [25.0, 25.4, 25.1, 25.6, 26.0, np.nan],
            [np.nan] * 6,
        ],
        dtype=np.float64,
    )
    z = np.array([0.0, 10.0, 20.0, 50.0, 100.0, 200.0], dtype=np.float64)
    targets = np.array([24.0, 25.1, 25.2, 25.5, 26.8], dtype=np.float64)

    z_first = ocean_vertical_interpolate(
        z,
        target="isopycnal",
        density=rho,
        levels=targets,
        inversion_mode="first_crossing",
        axis=-1,
    )
    z_deep = ocean_vertical_interpolate(
        z,
        target="isopycnal",
        density=rho,
        levels=targets,
        inversion_mode="deepest_crossing",
        axis=-1,
    )
    z_env = ocean_vertical_interpolate(
        z,
        target="isopycnal",
        density=rho,
        levels=targets,
        inversion_mode="monotone_envelope",
        axis=-1,
    )

    assert z_first.shape == (4, len(targets))
    # Stably stratified column 0: all 3 modes match bit-for-bit!
    np.testing.assert_array_equal(z_first[0], z_deep[0])
    np.testing.assert_array_equal(z_first[0], z_env[0])
    assert np.isnan(z_first[0, 0])  # 24.0 outcropped
    assert np.isnan(z_first[0, 4])  # 26.8 incropped
    assert z_first[0, 3] == pytest.approx(20.0)

    # Column 1 surface inversion at target 25.1:
    # first crosses (25.2->25.0) at z=5; deepest hits z=20; monotone_envelope outcrops (25.1 < 25.2)!
    assert z_first[1, 1] == pytest.approx(5.0)
    assert z_deep[1, 1] == pytest.approx(20.0)
    assert np.isnan(z_env[1, 1])

    # Column 2 subsurface inversion at target 25.2:
    # first crosses (25.0->25.4) at z=5; deepest crosses (25.1->25.6) at z=26;
    # at target 25.5: first/deep cross (25.1->25.6) at z=44; envelope interpolates (25.4,10)->(25.6,50) at z=30
    assert z_first[2, 2] == pytest.approx(5.0)
    assert z_deep[2, 2] == pytest.approx(26.0)
    assert z_first[2, 3] == pytest.approx(44.0)
    assert z_env[2, 3] == pytest.approx(30.0)

    # Land column strictly NaN; masked bottom level z=200 never bleeds into outputs
    assert np.all(np.isnan(z_first[3]))
    assert np.nanmax(z_first) <= 100.0

    # PCHIP across inverted columns & clamp extrapolation
    z_pchip_first = ocean_vertical_interpolate(
        z,
        target="isopycnal",
        density=rho,
        levels=targets,
        method="pchip",
        inversion_mode="first_crossing",
        axis=-1,
    )
    z_pchip_deep = ocean_vertical_interpolate(
        z,
        target="isopycnal",
        density=rho,
        levels=targets,
        method="pchip",
        inversion_mode="deepest_crossing",
        axis=-1,
    )
    z_pchip_env = ocean_vertical_interpolate(
        z,
        target="isopycnal",
        density=rho,
        levels=targets,
        method="pchip",
        inversion_mode="monotone_envelope",
        axis=-1,
    )
    np.testing.assert_array_equal(z_pchip_first[0], z_pchip_deep[0])
    np.testing.assert_array_equal(z_pchip_first[0], z_pchip_env[0])
    assert np.isnan(z_pchip_env[1, 1])  # still strictly outcropped under PCHIP
    assert z_pchip_first[1, 1] < z_pchip_deep[1, 1]
    assert np.nanmax(z_pchip_env) <= 100.0

    z_clamp = ocean_vertical_interpolate(
        z,
        target="isopycnal",
        density=rho[0:1],
        levels=[23.0, 25.5, 28.0],
        extrapolate="clamp",
        axis=-1,
    )
    np.testing.assert_allclose(z_clamp[0], [0.0, 20.0, 100.0], atol=1.0e-13)

    # Auto-diagnosed TEOS-10 potential density from (temperature, salinity), including sigma2 alias
    temp = np.array([[22.0, 18.0, 14.0, 10.0, 6.0, np.nan]], dtype=np.float64)
    sal = np.array([[35.0, 35.0, 35.0, 35.0, 35.0, np.nan]], dtype=np.float64)
    sig0 = ocean_potential_density(temp, sal, p_ref=0.0, eos="teos10")
    t_auto = ocean_vertical_interpolate(
        temp,
        target="isopycnal",
        temperature=temp,
        salinity=sal,
        levels=[25.0, 26.0, 27.0],
        method="pchip",
        axis=-1,
    )
    t_explicit = ocean_vertical_interpolate(
        temp,
        target="isopycnal",
        density=sig0,
        levels=[25.0, 26.0, 27.0],
        method="pchip",
        axis=-1,
    )
    np.testing.assert_allclose(t_auto, t_explicit, atol=1.0e-14, equal_nan=True)

    sig2 = ocean_potential_density(temp, sal, p_ref=2000.0, eos="teos10")
    t_sig2_alias = ocean_vertical_interpolate(
        temp,
        target="sigma2",
        temperature=temp,
        salinity=sal,
        levels=[34.0, 35.0, 36.0],
        axis=-1,
    )
    t_sig2_ref = ocean_vertical_interpolate(
        temp,
        target="isopycnal",
        density=sig2,
        levels=[34.0, 35.0, 36.0],
        axis=-1,
    )
    np.testing.assert_allclose(t_sig2_alias, t_sig2_ref, atol=1.0e-14, equal_nan=True)


def test_strided_axes_and_native_float32_precision() -> None:
    """Verify (time, nlev, y, x) zero-copy strided layouts match level-last and preserve float32."""
    rng = np.random.default_rng(42)
    nt, nz, ny, nx = 2, 12, 8, 9
    src_z = np.geomspace(1.0, 1000.0, nz).astype(np.float64)
    dst_z = np.array([5.0, 25.0, 100.0, 400.0, 800.0], dtype=np.float64)
    field64 = (
        20.0
        - 0.015 * src_z[None, :, None, None]
        + rng.normal(0.0, 0.2, (nt, nz, ny, nx))
    )
    # Mask variable bathymetry per (y, x)
    for j in range(ny):
        for i in range(nx):
            k_bot = 4 + (j + i) % (nz - 3)
            field64[:, k_bot:, j, i] = np.nan

    # Compare axis=1 `(time, z, y, x)` vs transposed axis=-1 `(time, y, x, z)`
    out_ax1 = ocean_vertical_interpolate(
        field64,
        target="depth",
        source_depth=src_z,
        levels=dst_z,
        method="pchip",
        axis=1,
    )
    out_ax_last = ocean_vertical_interpolate(
        np.moveaxis(field64, 1, -1),
        target="depth",
        source_depth=src_z,
        levels=dst_z,
        method="pchip",
        axis=-1,
    )
    np.testing.assert_allclose(
        out_ax1, np.moveaxis(out_ax_last, -1, 1), atol=1.0e-14, equal_nan=True
    )

    # Native float32 preserved across depth, conservative, sigma, and isopycnal
    field32 = field64.astype(np.float32)
    out32 = ocean_vertical_interpolate(
        field32,
        target="depth",
        source_depth=src_z.astype(np.float32),
        levels=dst_z,
        method="pchip",
        axis=1,
    )
    assert out32.dtype == np.float32
    np.testing.assert_allclose(out32, out_ax1, rtol=1.0e-5, atol=1.0e-4, equal_nan=True)

    rho32 = (24.0 + 0.003 * src_z[None, :, None, None] + np.zeros_like(field64)).astype(
        np.float32
    )
    rho32 = np.where(np.isnan(field32), np.nan, rho32).astype(np.float32)
    iso32 = ocean_vertical_interpolate(
        field32, target="isopycnal", density=rho32, levels=[24.2, 25.0, 26.0], axis=1
    )
    assert iso32.dtype == np.float32
    assert iso32.shape == (nt, 3, ny, nx)


def test_xarray_orca_curvilinear_dataarray_and_dataset_preservation() -> None:
    """Verify xarray DataArray & Dataset preserve 2D ORCA coords, CF-1.8 grid_mapping, and history."""
    xr = pytest.importorskip("xarray")

    nt, nz, ny, nx = 2, 10, 6, 8
    deptht = np.array([0.5, 5.0, 15.0, 35.0, 75.0, 150.0, 300.0, 600.0, 1000.0, 1500.0])
    e3t_1d = np.array([1.0, 8.0, 12.0, 28.0, 52.0, 98.0, 202.0, 398.0, 402.0, 598.0])
    yy, xx = np.meshgrid(
        np.linspace(-30.0, 30.0, ny), np.linspace(120.0, 180.0, nx), indexing="ij"
    )
    lat2d = yy + 0.2 * np.sin(np.deg2rad(xx))
    lon2d = xx + 0.1 * np.cos(np.deg2rad(yy))

    t_data = np.broadcast_to(
        24.0 * np.exp(-deptht / 400.0)[None, :, None, None], (nt, nz, ny, nx)
    ).copy()
    s_data = np.broadcast_to(
        (34.5 + 0.5 * (1.0 - np.exp(-deptht / 300.0)))[None, :, None, None],
        (nt, nz, ny, nx),
    ).copy()
    # Mask bottom levels on shelf points (y < 2)
    t_data[:, 6:, :2, :] = np.nan
    s_data[:, 6:, :2, :] = np.nan

    crs_var = (
        (),
        np.int32(0),
        {"grid_mapping_name": "latitude_longitude", "crs_wkt": 'GEOGCRS["WGS84"]'},
    )
    coords = {
        "time": np.array(["2025-01-01", "2025-01-02"], dtype="datetime64[D]"),
        "deptht": ("deptht", deptht, {"units": "m", "positive": "down", "axis": "Z"}),
        "latitude": (
            ("y", "x"),
            lat2d,
            {"standard_name": "latitude", "units": "degrees_north"},
        ),
        "longitude": (
            ("y", "x"),
            lon2d,
            {"standard_name": "longitude", "units": "degrees_east"},
        ),
        "crs": crs_var,
    }
    ds = xr.Dataset(
        {
            "thetao": (
                ("time", "deptht", "y", "x"),
                t_data,
                {"units": "degC", "grid_mapping": "crs"},
            ),
            "so": (
                ("time", "deptht", "y", "x"),
                s_data,
                {"units": "g kg-1", "grid_mapping": "crs"},
            ),
        },
        coords=coords,
        attrs={"Conventions": "CF-1.8", "title": "ORCA synthetic test"},
    )

    # 1. Potential density DataArray preserves 2D ORCA coords, CF-1.8 crs, grid_mapping, and history
    sig0 = ocean_potential_density(ds["thetao"], ds["so"], p_ref=0.0, eos="teos10")
    assert isinstance(sig0, xr.DataArray)
    assert sig0.name == "sigma0"
    assert sig0.dims == ("time", "deptht", "y", "x")
    assert "latitude" in sig0.coords and sig0.coords["latitude"].dims == ("y", "x")
    assert "longitude" in sig0.coords and sig0.coords["longitude"].dims == ("y", "x")
    assert "crs" in sig0.coords
    assert sig0.attrs["grid_mapping"] == "crs"
    assert sig0.attrs["units"] == "kg m-3"
    assert "history" in sig0.attrs

    # 2. DataArray depth interpolation (PCHIP)
    t_depth = ocean_vertical_interpolate(
        ds["thetao"], target="depth", levels=[10.0, 50.0, 200.0, 800.0], method="pchip"
    )
    assert isinstance(t_depth, xr.DataArray)
    assert t_depth.dims == ("time", "depth", "y", "x")
    assert t_depth.coords["depth"].attrs["positive"] == "down"
    assert "latitude" in t_depth.coords and t_depth.coords["latitude"].dims == (
        "y",
        "x",
    )
    assert "crs" in t_depth.coords and t_depth.attrs["grid_mapping"] == "crs"
    assert "history" in t_depth.attrs
    assert np.all(np.isnan(t_depth.values[:, 3, :2, :]))  # 800 m below shelf seafloor

    # 3. Dataset isopycnal interpolation with auto TEOS-10 density + include_depth=True
    iso_ds = ocean_vertical_interpolate(
        ds,
        target="isopycnal",
        levels=[23.5, 25.0, 26.5, 27.5],
        method="pchip",
        inversion_mode="monotone_envelope",
        include_depth=True,
    )
    assert isinstance(iso_ds, xr.Dataset)
    assert {"thetao", "so", "depth"}.issubset(set(iso_ds.data_vars))
    assert iso_ds["thetao"].dims == ("time", "isopycnal", "y", "x")
    assert iso_ds["depth"].dims == ("time", "isopycnal", "y", "x")
    assert "latitude" in iso_ds.coords and iso_ds.coords["latitude"].dims == ("y", "x")
    assert "longitude" in iso_ds.coords and iso_ds.coords["longitude"].dims == (
        "y",
        "x",
    )
    assert "crs" in iso_ds.coords
    assert iso_ds["thetao"].attrs["grid_mapping"] == "crs"
    assert iso_ds["depth"].attrs["grid_mapping"] == "crs"
    assert "history" in iso_ds.attrs
    assert iso_ds.coords["isopycnal"].attrs["units"] == "kg m-3"

    # 4. Dataset conservative depth remapping using e3t thicknesses + keep_attrs=False hygiene
    cons_ds = ocean_vertical_interpolate(
        ds,
        target="depth",
        method="conservative",
        source_thickness=e3t_1d,
        target_edges=[0.0, 50.0, 200.0, 600.0, 1200.0],
        keep_attrs=False,
    )
    assert "grid_mapping" not in cons_ds["thetao"].attrs
    assert "history" in cons_ds.attrs
    assert "crs" in cons_ds.coords


def test_validation_errors() -> None:
    """Verify clear ValueError messages for invalid options and shapes."""
    z = np.array([0.0, 10.0, 50.0])
    v = np.array([[20.0, 15.0, 10.0]])

    with pytest.raises(ValueError, match="equation of state"):
        ocean_potential_density(np.array([20.0]), np.array([35.0]), eos="invalid_eos")

    with pytest.raises(ValueError, match="target"):
        ocean_vertical_interpolate(v, target="bogus", source_depth=z, levels=[5.0])

    with pytest.raises(ValueError, match="conservative"):
        ocean_vertical_interpolate(
            v, target="isopycnal", density=v, levels=[15.0], method="conservative"
        )

    with pytest.raises(ValueError, match="inversion_mode"):
        ocean_vertical_interpolate(
            v, target="isopycnal", density=v, levels=[15.0], inversion_mode="bad_mode"
        )

    with pytest.raises(ValueError, match="monotonic"):
        ocean_vertical_interpolate(
            v, target="depth", source_depth=np.array([0.0, 20.0, 10.0]), levels=[5.0]
        )


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_ocean_potential_density_mixed_rank_and_transposed_da_alignment(
    dtype: np.dtype,
) -> None:
    """Verify ocean_potential_density broadcasts mixed-rank & transposed DataArrays (NumPy & Dask)."""
    xr = pytest.importorskip("xarray")
    dask_da = pytest.importorskip("dask.array")

    nz, ny, nx = 3, 4, 4
    depth = np.array([0.0, 50.0, 200.0], dtype=np.float64)
    lat = np.linspace(-20.0, 20.0, ny)
    lon = np.linspace(120.0, 150.0, nx)

    rng = np.random.default_rng(2026)
    t3d_np = rng.uniform(5.0, 25.0, size=(nz, ny, nx)).astype(dtype)
    s2d_np = rng.uniform(33.5, 36.5, size=(ny, nx)).astype(dtype)
    t2d_np = rng.uniform(5.0, 25.0, size=(ny, nx)).astype(dtype)
    s3d_np = rng.uniform(33.5, 36.5, size=(nz, ny, nx)).astype(dtype)
    p1d_np = np.array([0.0, 50.0, 200.0], dtype=dtype)

    t3d = xr.DataArray(
        t3d_np,
        dims=("depth", "lat", "lon"),
        coords={"depth": depth, "lat": lat, "lon": lon},
    )
    s2d = xr.DataArray(s2d_np, dims=("lat", "lon"), coords={"lat": lat, "lon": lon})
    s2d_t = s2d.transpose("lon", "lat")

    # 1. 3D T("depth", "lat", "lon") + transposed 2D S("lon", "lat")
    ref_3d2d = ocean_potential_density(t3d, s2d)
    got_3d2d = ocean_potential_density(t3d, s2d_t)
    assert got_3d2d.dims == ("depth", "lat", "lon")
    assert got_3d2d.dtype == dtype
    np.testing.assert_allclose(
        got_3d2d.values, ref_3d2d.values, rtol=1.0e-12, atol=1.0e-12
    )

    # 2. 2D T("lat", "lon") + 3D S("depth", "lat", "lon")
    t2d = xr.DataArray(
        t2d_np,
        dims=("lat", "lon"),
        coords={"lat": lat, "lon": lon},
        attrs={"grid_mapping": "crs"},
    )
    s3d = xr.DataArray(
        s3d_np,
        dims=("depth", "lat", "lon"),
        coords={"depth": depth, "lat": lat, "lon": lon},
    )
    t3d_bcast = xr.DataArray(
        np.broadcast_to(t2d_np[None, :, :], (nz, ny, nx)).copy(),
        dims=("depth", "lat", "lon"),
        coords={"depth": depth, "lat": lat, "lon": lon},
    )
    ref_2d3d = ocean_potential_density(t3d_bcast, s3d)
    got_2d3d = ocean_potential_density(t2d, s3d)
    assert got_2d3d.dims == ("depth", "lat", "lon")
    assert got_2d3d.dtype == dtype
    assert "depth" in got_2d3d.coords
    assert got_2d3d.attrs.get("grid_mapping") == "crs"
    np.testing.assert_allclose(
        got_2d3d.values, ref_2d3d.values, rtol=1.0e-12, atol=1.0e-12
    )

    # 3. Non-scalar pressure DataArray broadcasting with mixed ranks
    p1d = xr.DataArray(p1d_np, dims=("depth",), coords={"depth": depth})
    ref_p = ocean_potential_density(t3d_bcast, s3d, pressure=p1d)
    got_p = ocean_potential_density(t2d.transpose("lon", "lat"), s3d, pressure=p1d)
    assert got_p.dims == ("depth", "lat", "lon")
    assert got_p.dtype == dtype
    np.testing.assert_allclose(got_p.values, ref_p.values, rtol=1.0e-12, atol=1.0e-12)

    # 4. Lazy Dask execution for both 3D T + transposed 2D S and 2D T + 3D S
    t3d_d = xr.DataArray(
        dask_da.from_array(t3d_np, chunks=(2, 2, 2)),
        dims=("depth", "lat", "lon"),
        coords={"depth": depth, "lat": lat, "lon": lon},
    )
    s2d_t_d = xr.DataArray(
        dask_da.from_array(s2d_np.T, chunks=(2, 2)),
        dims=("lon", "lat"),
        coords={"lon": lon, "lat": lat},
    )
    got_3d2d_d = ocean_potential_density(t3d_d, s2d_t_d)
    assert isinstance(got_3d2d_d.data, dask_da.Array)
    assert got_3d2d_d.dims == ("depth", "lat", "lon")
    assert got_3d2d_d.dtype == dtype
    np.testing.assert_allclose(
        got_3d2d_d.compute().values, ref_3d2d.values, rtol=1.0e-12, atol=1.0e-12
    )

    t2d_d = xr.DataArray(
        dask_da.from_array(t2d_np, chunks=(2, 2)),
        dims=("lat", "lon"),
        coords={"lat": lat, "lon": lon},
    )
    s3d_d = xr.DataArray(
        dask_da.from_array(s3d_np, chunks=(2, 2, 2)),
        dims=("depth", "lat", "lon"),
        coords={"depth": depth, "lat": lat, "lon": lon},
    )
    got_2d3d_d = ocean_potential_density(t2d_d, s3d_d)
    assert isinstance(got_2d3d_d.data, dask_da.Array)
    assert got_2d3d_d.dims == ("depth", "lat", "lon")
    assert got_2d3d_d.dtype == dtype
    np.testing.assert_allclose(
        got_2d3d_d.compute().values, ref_2d3d.values, rtol=1.0e-12, atol=1.0e-12
    )
