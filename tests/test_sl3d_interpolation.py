from __future__ import annotations

import subprocess
import sys

import numpy as np
import pytest
import xarray as xr

from fullpos import (
    api as fp_api,
    interpolate_3d_points,
    sample_trajectories,
    vertical as fp_vertical,
)
from fullpos.grids import (
    gaussian_latitudes,
    octahedral_pl,
    parse_grid,
    regular_latlon_grid,
    regular_longitudes,
)

ALL_METHODS = ("linear", "cubic", "cubic_qm", "vspcqm", "weno")


def _lagrange4_weights(y: float, ys: tuple[float, float, float, float]) -> np.ndarray:
    y0, y1, y2, y3 = ys
    d1, d2, d3 = y0 - y1, y0 - y2, y0 - y3
    d4, d5, d6 = y1 - y2, y1 - y3, y2 - y3
    w1 = (y - y0) * (y - y2) * (y - y3) * (-1.0 / (d1 * d4 * d5))
    w2 = (y - y0) * (y - y1) * (y - y3) * (1.0 / (d2 * d4 * d6))
    w3 = (y - y0) * (y - y1) * (y - y2) * (-1.0 / (d3 * d5 * d6))
    w0 = 1.0 - w1 - w2 - w3
    return np.array([w0, w1, w2, w3], dtype=np.float64)


def _ref_laitri_point(
    field: np.ndarray,
    lats_deg: np.ndarray,
    lons_deg: np.ndarray,
    levels: np.ndarray,
    qlat_deg: float,
    qlon_deg: float,
    qlev: float,
    *,
    qm3d: bool = False,
) -> float:
    """Independent Python reference implementation of OpenIFS LAITRI / LAITRIQM3D."""
    nlev, nlat, nlon = field.shape
    j = int(np.searchsorted(-lats_deg, -qlat_deg, side="right")) - 1
    j = max(1, min(nlat - 3, j))
    k = int(np.searchsorted(levels, qlev, side="right")) - 1
    k = max(1, min(nlev - 3, k))

    dlon = 360.0 / nlon
    lon_norm = qlon_deg % 360.0
    pos = lon_norm / dlon
    i1 = int(np.floor(pos)) % nlon
    d_lon = pos - np.floor(pos)
    i0 = (i1 - 1) % nlon
    i2 = (i1 + 1) % nlon
    i3 = (i1 + 2) % nlon

    wx = _lagrange4_weights(d_lon, (-1.0, 0.0, 1.0, 2.0))
    wy = _lagrange4_weights(
        qlat_deg, (lats_deg[j - 1], lats_deg[j], lats_deg[j + 1], lats_deg[j + 2])
    )
    wz = _lagrange4_weights(
        qlev, (levels[k - 1], levels[k], levels[k + 1], levels[k + 2])
    )
    dlat = (qlat_deg - lats_deg[j]) / (lats_deg[j + 1] - lats_deg[j])

    def h4(lev_idx: int) -> float:
        a = field[lev_idx, j, i1] + d_lon * (
            field[lev_idx, j, i2] - field[lev_idx, j, i1]
        )
        b = field[lev_idx, j + 1, i1] + d_lon * (
            field[lev_idx, j + 1, i2] - field[lev_idx, j + 1, i1]
        )
        return float(a + dlat * (b - a))

    def h12(lev_idx: int) -> float:
        z0 = field[lev_idx, j - 1, i1] + d_lon * (
            field[lev_idx, j - 1, i2] - field[lev_idx, j - 1, i1]
        )
        z1 = float(np.dot(wx, field[lev_idx, j, [i0, i1, i2, i3]]))
        z2 = float(np.dot(wx, field[lev_idx, j + 1, [i0, i1, i2, i3]]))
        z3 = field[lev_idx, j + 2, i1] + d_lon * (
            field[lev_idx, j + 2, i2] - field[lev_idx, j + 2, i1]
        )
        return float(np.dot(wy, [z0, z1, z2, z3]))

    z0 = h4(k - 1)
    z1 = h12(k)
    z2 = h12(k + 1)
    z3 = h4(k + 2)
    val = float(np.dot(wz, [z0, z1, z2, z3]))
    if not qm3d:
        return val
    cube = field[k : k + 2, j : j + 2, [i1, i2]]
    return float(np.clip(val, np.min(cube), np.max(cube)))


def test_pep562_lazy_imports_and_numpy_no_xarray() -> None:
    code = (
        "import sys, fullpos\n"
        "blocked = sorted({'numpy', 'xarray', 'pandas', 'fullpos._fullpos_rs'} & set(sys.modules))\n"
        "assert not blocked, f'unexpected eager imports on import fullpos: {blocked}'\n"
        "assert callable(fullpos.interpolate_3d_points)\n"
        "assert callable(fullpos.sample_trajectories)\n"
        "blocked2 = sorted({'xarray', 'pandas', 'fullpos._fullpos_rs'} & set(sys.modules))\n"
        "assert not blocked2, f'unexpected heavy imports after lazy attr lookup: {blocked2}'\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    assert proc.returncode == 0

    np_code = (
        "import sys, numpy as np\n"
        "from fullpos import interpolate_3d_points, sample_trajectories\n"
        "from fullpos.grids import regular_latlon_grid\n"
        "g = regular_latlon_grid(lat_step=15.0, lon_step=15.0)\n"
        "lev = np.array([100.0, 500.0, 900.0, 1000.0], dtype=np.float64)\n"
        "arr = np.ones((4, g.nlat, g.nlon), dtype=np.float64)\n"
        "out1 = interpolate_3d_points(arr, [0.0, 10.0], [20.0, 30.0], [300.0, 700.0], source_grid=g, levels=lev)\n"
        "out2 = sample_trajectories(arr, np.zeros((2, 3)), np.zeros((2, 3)), np.full((2, 3), 500.0), source_grid=g, source_levels=lev)\n"
        "assert out1.shape == (2,) and out2.shape == (2, 3)\n"
        "blocked = sorted({'xarray', 'pandas'} & set(sys.modules))\n"
        "assert not blocked, f'xarray/pandas imported on NumPy path: {blocked}'\n"
    )
    proc2 = subprocess.run(
        [sys.executable, "-c", np_code], capture_output=True, text=True, check=True
    )
    assert proc2.returncode == 0
    assert fp_vertical.interpolate_3d_points is interpolate_3d_points
    assert fp_api.sample_trajectories is sample_trajectories


def test_openifs_laitli_laitri_laitriqm3d_weno_vspcqm_parity() -> None:
    g = regular_latlon_grid(lat_step=10.0, lon_step=10.0)
    lats = g.lat_values()
    lons = g.lon_values()
    # Non-uniform levels
    levels = np.array(
        [100.0, 220.0, 370.0, 540.0, 710.0, 860.0, 980.0, 1020.0], dtype=np.float64
    )

    lat_r = np.deg2rad(lats)[None, :, None]
    lon_r = np.deg2rad(lons)[None, None, :]
    z = levels[:, None, None]

    # Smooth 3D cubic polynomial in local coordinates around (lat=0, lon=180, z=500)
    def poly(la_deg, lo_deg, p):
        x = np.deg2rad(lo_deg) - np.pi
        y = np.deg2rad(la_deg)
        zp = (p - 500.0) * 1.0e-3
        return (
            275.0
            + 6.0 * x
            - 0.7 * x**2
            + 0.25 * x**3
            + 4.5 * y
            + 0.6 * y**2
            - 0.3 * y**3
            + 12.0 * zp
            - 3.5 * zp**2
            + 1.8 * zp**3
        )

    field = poly(lats[None, :, None], lons[None, None, :], z)
    qlat = np.array([-13.0, 4.5, 22.0], dtype=np.float64)
    qlon = np.array([143.0, 184.0, 217.5], dtype=np.float64)
    qlev = np.array([310.0, 585.0, 795.0], dtype=np.float64)

    # Compare Full 64-pt tricubic methods against exact 3D cubic truth, and
    # Compact OpenIFS LAITRI / LAITRIQM3D against independent 32-pt Fortran reference
    out_cubic = interpolate_3d_points(
        field, qlat, qlon, qlev, source_grid=g, levels=levels, method="cubic"
    )
    out_qm = interpolate_3d_points(
        field, qlat, qlon, qlev, source_grid=g, levels=levels, method="cubic_qm"
    )
    out_weno = interpolate_3d_points(
        field, qlat, qlon, qlev, source_grid=g, levels=levels, method="weno"
    )
    out_laitri = interpolate_3d_points(
        field, qlat, qlon, qlev, source_grid=g, levels=levels, method="laitri"
    )
    out_laitri_compact = interpolate_3d_points(
        field,
        qlat,
        qlon,
        qlev,
        source_grid=g,
        levels=levels,
        method="cubic",
        stencil="compact",
    )
    out_laitriqm3d = interpolate_3d_points(
        field, qlat, qlon, qlev, source_grid=g, levels=levels, method="laitriqm3d"
    )
    out_laitriqm3d_compact = interpolate_3d_points(
        field,
        qlat,
        qlon,
        qlev,
        source_grid=g,
        levels=levels,
        method="cubic_qm",
        stencil="compact",
    )
    for i in range(qlat.size):
        ref_c = _ref_laitri_point(
            field, lats, lons, levels, qlat[i], qlon[i], qlev[i], qm3d=False
        )
        ref_q = _ref_laitri_point(
            field, lats, lons, levels, qlat[i], qlon[i], qlev[i], qm3d=True
        )
        truth = float(poly(qlat[i], qlon[i], qlev[i]))
        assert out_cubic[i] == pytest.approx(truth, abs=1.0e-11)
        assert out_qm[i] == pytest.approx(truth, abs=1.0e-11)
        assert out_weno[i] == pytest.approx(truth, abs=1.0e-11)
        assert out_laitri[i] == pytest.approx(ref_c, abs=1.0e-12)
        assert out_laitri_compact[i] == pytest.approx(ref_c, abs=1.0e-12)
        assert out_laitriqm3d[i] == pytest.approx(ref_q, abs=1.0e-12)
        assert out_laitriqm3d_compact[i] == pytest.approx(ref_q, abs=1.0e-12)

    # Linear exactness for LAITLI, VSPCQM, LAITVSPCQM, and LAITRI_WENO on affine 3D field
    def affine(la_deg, lo_deg, p):
        return 260.0 + 0.1 * la_deg + 0.05 * lo_deg - 0.02 * p

    field_lin = affine(lats[None, :, None], lons[None, None, :], z)
    for m in ("linear", "vspcqm", "laitvspcqm", "laitri_weno"):
        out_l = interpolate_3d_points(
            field_lin, qlat, qlon, qlev, source_grid=g, levels=levels, method=m
        )
        np.testing.assert_allclose(out_l, affine(qlat, qlon, qlev), atol=1.0e-10)

    # log_p=True exactness for cubic polynomial in ln(p)
    def logp_poly(la_deg, lo_deg, p):
        lp = np.log(p / 500.0)
        return (
            280.0
            + 3.0 * np.deg2rad(la_deg)
            + 1.5 * np.deg2rad(lo_deg)
            - 10.0 * lp
            + 2.5 * lp**2
            - 1.2 * lp**3
        )

    field_lp = logp_poly(lats[None, :, None], lons[None, None, :], z)
    out_lp = interpolate_3d_points(
        field_lp,
        qlat,
        qlon,
        qlev,
        source_grid=g,
        levels=levels,
        method="cubic",
        log_p=True,
    )
    np.testing.assert_allclose(out_lp, logp_poly(qlat, qlon, qlev), atol=1.0e-11)

    # Descending levels parity
    field_desc = field[::-1].copy()
    levels_desc = levels[::-1].copy()
    for m in ALL_METHODS:
        a = interpolate_3d_points(
            field, qlat, qlon, qlev, source_grid=g, levels=levels, method=m
        )
        b = interpolate_3d_points(
            field_desc, qlat, qlon, qlev, source_grid=g, levels=levels_desc, method=m
        )
        np.testing.assert_allclose(b, a, atol=1.0e-12)
    _ = (lat_r, lon_r)


def test_3d_monotonicity_and_positivity_no_overshoot() -> None:
    g = regular_latlon_grid(lat_step=10.0, lon_step=10.0)
    lats = g.lat_values()
    lons = g.lon_values()
    levels = np.linspace(100.0, 1000.0, 12)

    # Sharp 3D box plume (0 outside, 1 inside)
    in_z = (levels >= 350.0) & (levels <= 750.0)
    in_y = (lats >= -20.0) & (lats <= 25.0)
    in_x = (lons >= 120.0) & (lons <= 220.0)
    plume = (in_z[:, None, None] & in_y[None, :, None] & in_x[None, None, :]).astype(
        np.float64
    )

    rng = np.random.default_rng(42)
    qlat = rng.uniform(-45.0, 45.0, size=2000)
    qlon = rng.uniform(80.0, 260.0, size=2000)
    qlev = rng.uniform(150.0, 950.0, size=2000)

    # Unconstrained cubic DOES overshoot; all QM methods MUST stay in [0.0, 1.0].
    out_cubic = interpolate_3d_points(
        plume, qlat, qlon, qlev, source_grid=g, levels=levels, method="cubic"
    )
    assert float(out_cubic.min()) < -1.0e-3 or float(out_cubic.max()) > 1.0 + 1.0e-3

    for m in ("linear", "cubic_qm", "vspcqm", "weno"):
        out = interpolate_3d_points(
            plume, qlat, qlon, qlev, source_grid=g, levels=levels, method=m
        )
        assert float(out.min()) >= -1.0e-15, f"{m} undershot: {out.min()}"
        assert float(out.max()) <= 1.0 + 1.0e-15, f"{m} overshot: {out.max()}"


def test_smooth_3d_analytical_convergence_rates() -> None:
    def f_true(la_deg, lo_deg, p):
        la = np.deg2rad(la_deg)
        lo = np.deg2rad(lo_deg)
        zp = (p - 100.0) / 900.0
        return (
            280.0
            + 12.0 * np.cos(la) * np.cos(lo)
            + 6.0 * np.sin(2.0 * la) * np.sin(lo)
            + 8.0 * np.sin(np.pi * zp)
        )

    rng = np.random.default_rng(7)
    qlat = rng.uniform(-55.0, 55.0, size=300)
    qlon = rng.uniform(20.0, 340.0, size=300)
    qlev = rng.uniform(220.0, 880.0, size=300)
    truth = f_true(qlat, qlon, qlev)

    errors: dict[str, list[float]] = {m: [] for m in ALL_METHODS}
    for nlev, lat_step, lon_step in (
        (10, 15.0, 15.0),
        (20, 7.5, 7.5),
        (40, 3.75, 3.75),
    ):
        g = regular_latlon_grid(lat_step=lat_step, lon_step=lon_step)
        lats = g.lat_values()
        lons = g.lon_values()
        levels = np.linspace(100.0, 1000.0, nlev)
        field = f_true(lats[None, :, None], lons[None, None, :], levels[:, None, None])
        for m in ALL_METHODS:
            out = interpolate_3d_points(
                field, qlat, qlon, qlev, source_grid=g, levels=levels, method=m
            )
            rmse = float(np.sqrt(np.mean((out - truth) ** 2)))
            errors[m].append(rmse)

    lin_order = np.log2(errors["linear"][1] / errors["linear"][2])
    assert 1.85 <= lin_order <= 2.25, (
        f"linear convergence order={lin_order}, errs={errors['linear']}"
    )

    for m in ("cubic", "cubic_qm", "weno"):
        order = np.log2(errors[m][1] / errors[m][2])
        assert order >= 3.6, f"{m} convergence order={order}, errs={errors[m]}"

    # VSPCQM enforces strict 1D vertical monotone clamping [f_k1, f_k2], which
    # clips smooth interior vertical extrema to O(h^2-h^3) while preserving
    # O(h^4) fourth-order convergence away from vertical extrema.
    vspcqm_order = np.log2(errors["vspcqm"][1] / errors["vspcqm"][2])
    assert vspcqm_order >= 2.7, (
        f"vspcqm convergence order={vspcqm_order}, errs={errors['vspcqm']}"
    )

    def f_mono_vert(la_deg, lo_deg, p):
        la = np.deg2rad(la_deg)
        lo = np.deg2rad(lo_deg)
        zp = (p - 100.0) / 900.0
        return 280.0 + 10.0 * np.cos(la) * np.cos(lo) + 12.0 * np.cos(0.45 * np.pi * zp)

    truth_mv = f_mono_vert(qlat, qlon, qlev)
    for m in ("cubic", "cubic_qm", "vspcqm", "weno"):
        errs_mv = []
        for nlev, lat_step, lon_step in ((20, 7.5, 7.5), (40, 3.75, 3.75)):
            g = regular_latlon_grid(lat_step=lat_step, lon_step=lon_step)
            levels = np.linspace(100.0, 1000.0, nlev)
            field = f_mono_vert(
                g.lat_values()[None, :, None],
                g.lon_values()[None, None, :],
                levels[:, None, None],
            )
            out = interpolate_3d_points(
                field, qlat, qlon, qlev, source_grid=g, levels=levels, method=m
            )
            errs_mv.append(float(np.sqrt(np.mean((out - truth_mv) ** 2))))
        order_mv = np.log2(errs_mv[0] / errs_mv[1])
        assert order_mv >= 3.6, (
            f"{m} monotonic-vertical order={order_mv}, errs={errs_mv}"
        )


@pytest.mark.parametrize("grid_spec", ["F16", "O16", "LL5.0"])
def test_across_pole_and_seam_continuity(grid_spec: str) -> None:
    def f_global(la_deg, lo_deg, p):
        la = np.deg2rad(la_deg)
        lo = np.deg2rad(lo_deg)
        return (
            270.0
            + 15.0 * np.sin(la)
            + 8.0 * np.cos(la) * np.cos(lo)
            - 4.0 * np.cos(la) ** 2 * np.sin(2.0 * lo)
            + 0.01 * (p - 500.0)
        )

    levels = np.linspace(200.0, 1000.0, 9)
    if grid_spec == "O16":
        pl = octahedral_pl(16)
        lats_1d = gaussian_latitudes(32)
        src_lats = np.repeat(lats_1d, pl)
        src_lons = np.concatenate([regular_longitudes(int(n)) for n in pl])
        field = f_global(src_lats[None, :], src_lons[None, :], levels[:, None])
    elif grid_spec == "F16":
        lats_1d = gaussian_latitudes(32)
        lons_1d = regular_longitudes(64)
        field = f_global(
            lats_1d[None, :, None], lons_1d[None, None, :], levels[:, None, None]
        )
    else:
        g = regular_latlon_grid(resolution=5.0)
        lats_1d = g.lat_values()
        lons_1d = g.lon_values()
        field = f_global(
            lats_1d[None, :, None], lons_1d[None, None, :], levels[:, None, None]
        )

    # Trajectory crossing North Pole, South Pole, 0/360 seam, and +-180 antimeridian
    qlat = np.array([90.0, -90.0, 89.8, 89.8, 12.0, 12.0, -25.0, -25.0])
    qlon = np.array([35.0, 210.0, 15.0, 195.0, 359.99, -0.01, 179.99, -179.99])
    qlev = np.array([550.0, 450.0, 620.0, 620.0, 700.0, 700.0, 350.0, 350.0])

    for m in ("cubic", "cubic_qm", "vspcqm", "weno"):
        out = interpolate_3d_points(
            field, qlat, qlon, qlev, source_grid=grid_spec, levels=levels, method=m
        )
        truth = f_global(qlat, qlon, qlev)
        np.testing.assert_allclose(out, truth, atol=0.08, err_msg=f"{grid_spec} {m}")
        # Prime-meridian & antimeridian seam continuity (< 1e-2 variation across 0.02 deg)
        assert abs(out[4] - out[5]) < 0.02
        assert abs(out[6] - out[7]) < 0.02

    # Ascending latitudes & [-180, 180) longitudes (zero-copy axis conventions)
    if grid_spec == "LL5.0":
        lats_asc = np.linspace(-87.5, 87.5, 36)
        lons_m180 = np.linspace(-180.0, 175.0, 72)
        field_m180 = f_global(
            lats_asc[None, :, None], lons_m180[None, None, :], levels[:, None, None]
        )
        out_m180 = interpolate_3d_points(
            field_m180,
            qlat,
            qlon,
            qlev,
            source_lats=lats_asc,
            source_lons=lons_m180,
            levels=levels,
            method="cubic_qm",
        )
        out_std = interpolate_3d_points(
            field,
            qlat,
            qlon,
            qlev,
            source_grid=grid_spec,
            levels=levels,
            method="cubic_qm",
        )
        np.testing.assert_allclose(out_m180, out_std, atol=1.0e-11)


def test_hybrid_ak_bk_sp_parity_and_varying_orography() -> None:
    g = regular_latlon_grid(lat_step=10.0, lon_step=10.0)
    lats = g.lat_values()
    lons = g.lon_values()
    nlev = 10
    ak = np.linspace(0.0, 20000.0, nlev + 1)
    bk = np.linspace(0.0, 1.0, nlev + 1) ** 1.5
    sp_const = np.full((g.nlat, g.nlon), 101325.0, dtype=np.float64)
    p_mid = 0.5 * (ak[:-1] + ak[1:]) + 0.5 * (bk[:-1] + bk[1:]) * 101325.0

    def f_3d(la_deg, lo_deg, p):
        return (
            290.0
            + 8.0 * np.cos(np.deg2rad(la_deg)) * np.cos(np.deg2rad(lo_deg))
            - 0.0004 * p
        )

    field = f_3d(lats[None, :, None], lons[None, None, :], p_mid[:, None, None])
    qlat = np.array([-25.0, 5.0, 42.0])
    qlon = np.array([35.0, 145.0, 290.0])
    qlev = np.array([18000.0, 52000.0, 88000.0])

    for m in ALL_METHODS:
        out_p = interpolate_3d_points(
            field, qlat, qlon, qlev, source_grid=g, levels=p_mid, method=m
        )
        out_h = interpolate_3d_points(
            field, qlat, qlon, qlev, source_grid=g, ak=ak, bk=bk, sp=sp_const, method=m
        )
        np.testing.assert_allclose(out_h, out_p, atol=1.0e-11, err_msg=f"method={m}")

    # Spatially varying surface pressure over smooth orography: affine-in-p field is exact!
    sp_var = 101325.0 - 25000.0 * np.exp(
        -((lats[:, None] - 10.0) ** 2 + (lons[None, :] - 180.0) ** 2) / 900.0
    )
    p_full_var = (
        0.5 * (ak[:-1] + ak[1:])[:, None, None]
        + 0.5 * (bk[:-1] + bk[1:])[:, None, None] * sp_var[None, :, :]
    )
    field_affine_p = 300.0 - 0.001 * p_full_var
    for m in ("linear", "cubic", "cubic_qm", "weno"):
        out_var = interpolate_3d_points(
            field_affine_p,
            qlat,
            qlon,
            qlev,
            source_grid=g,
            ak=ak,
            bk=bk,
            sp=sp_var,
            method=m,
        )
        np.testing.assert_allclose(out_var, 300.0 - 0.001 * qlev, atol=1.0e-10)


def test_dataset_shared_weights_batched_and_sample_trajectories() -> None:
    g = regular_latlon_grid(lat_step=15.0, lon_step=15.0)
    lats_1d = g.lat_values()
    lons_1d = g.lon_values()
    nlev = 8
    ak = np.linspace(0.0, 15000.0, nlev + 1)
    bk = np.linspace(0.0, 1.0, nlev + 1)
    sp_2d = 100000.0 + 1000.0 * np.cos(np.deg2rad(lats_1d))[:, None] * np.ones(
        (1, g.nlon)
    )
    p_full = (
        0.5 * (ak[:-1] + ak[1:])[:, None, None]
        + 0.5 * (bk[:-1] + bk[1:])[:, None, None] * sp_2d[None, :, :]
    )

    t_vals = 280.0 - 0.0005 * p_full + 5.0 * np.sin(np.deg2rad(lats_1d))[None, :, None]
    q_vals = 0.01 * np.exp(-(((p_full - 80000.0) / 30000.0) ** 2))

    ds = xr.Dataset(
        data_vars={
            "t": (
                ("hybrid", "latitude", "longitude"),
                t_vals,
                {"units": "K", "long_name": "Temperature"},
            ),
            "q": (("hybrid", "latitude", "longitude"), q_vals, {"units": "kg kg-1"}),
            "lnsp": (
                ("latitude", "longitude"),
                np.log(sp_2d),
                {"GRIB_shortName": "lnsp"},
            ),
        },
        coords={
            "hybrid": np.arange(1, nlev + 1),
            "latitude": lats_1d,
            "longitude": lons_1d,
        },
        attrs={"GRIB_pv": np.concatenate([ak, bk]), "source": "synthetic"},
    )

    qlat = np.array([-30.0, 0.0, 45.0, 75.0])
    qlon = np.array([15.0, 125.0, 245.0, 355.0])
    qlev = np.array([25000.0, 50000.0, 75000.0, 92000.0])

    for m in ALL_METHODS:
        out_ds = interpolate_3d_points(ds, qlat, qlon, qlev, source_grid=g, method=m)
        out_ds_sp = interpolate_3d_points(
            ds, qlat, qlon, qlev, source_grid=g, sp=sp_2d, method=m
        )
        out_t = interpolate_3d_points(
            ds["t"], qlat, qlon, qlev, source_grid=g, ak=ak, bk=bk, sp=sp_2d, method=m
        )
        out_q = interpolate_3d_points(
            ds["q"], qlat, qlon, qlev, source_grid=g, ak=ak, bk=bk, sp=sp_2d, method=m
        )
        # Auto-detected lnsp uses exp(lnsp), which differs by at most ~1 ULP from sp_2d;
        # passing sp=sp_2d directly guarantees bit-exact parity via shared Sl3dPlan.
        np.testing.assert_allclose(
            out_ds["t"].values, out_t.values, rtol=1.0e-14, atol=1.0e-14
        )
        np.testing.assert_allclose(
            out_ds["q"].values, out_q.values, rtol=1.0e-14, atol=1.0e-14
        )
        np.testing.assert_array_equal(out_ds_sp["t"].values, out_t.values)
        np.testing.assert_array_equal(out_ds_sp["q"].values, out_q.values)
        assert out_ds["t"].attrs["units"] == "K"
        assert "history" in out_ds.attrs

    # Batched 4D NumPy parity against per-slice 3D
    levels = np.linspace(10000.0, 100000.0, nlev)
    batch = np.stack([t_vals, t_vals * 0.5 + 10.0, q_vals * 1000.0], axis=0)
    out_batch = interpolate_3d_points(
        batch,
        qlat,
        qlon,
        qlev,
        source_grid=g,
        levels=levels,
        method="cubic_qm",
        batch_fields=True,
    )
    assert out_batch.shape == (3, 4)
    for b in range(3):
        single = interpolate_3d_points(
            batch[b], qlat, qlon, qlev, source_grid=g, levels=levels, method="cubic_qm"
        )
        np.testing.assert_array_equal(out_batch[b], single)

    # sample_trajectories on (n_traj, n_time) and (n_time, n_traj) with time-varying 4D Dataset
    times = np.array([0, 6, 12], dtype=np.int64)
    t_4d = np.stack([t_vals + 2.0 * i for i in range(3)], axis=0)
    q_4d = np.stack([q_vals * (1.0 + 0.1 * i) for i in range(3)], axis=0)
    ds_4d = xr.Dataset(
        data_vars={
            "t": (("time", "hybrid", "latitude", "longitude"), t_4d, {"units": "K"}),
            "q": (
                ("time", "hybrid", "latitude", "longitude"),
                q_4d,
                {"units": "kg kg-1"},
            ),
        },
        coords={
            "time": ("time", times, {"units": "hours since 2025-01-01"}),
            "hybrid": np.arange(1, nlev + 1),
            "latitude": lats_1d,
            "longitude": lons_1d,
        },
    )
    traj_lats = xr.DataArray(
        np.array([[-10.0, 0.0, 10.0], [20.0, 30.0, 40.0]]),
        dims=("trajectory", "time"),
        coords={
            "trajectory": ("trajectory", [101, 102], {"long_name": "parcel_id"}),
            "time": ("time", times, {"units": "hours since 2025-01-01"}),
        },
    )
    traj_lons = xr.DataArray(
        np.array([[50.0, 60.0, 70.0], [180.0, 190.0, 200.0]]),
        dims=("trajectory", "time"),
        coords=traj_lats.coords,
    )
    traj_levs = xr.DataArray(
        np.array([[40000.0, 50000.0, 60000.0], [70000.0, 65000.0, 60000.0]]),
        dims=("trajectory", "time"),
        coords=traj_lats.coords,
    )

    sampled = sample_trajectories(
        ds_4d,
        traj_lats,
        traj_lons,
        traj_levs,
        source_grid=g,
        ak=ak,
        bk=bk,
        sp=sp_2d,
        method="cubic_qm",
    )
    assert sampled["t"].dims == ("trajectory", "time")
    assert sampled["t"].shape == (2, 3)
    assert sampled["t"].attrs["units"] == "K"
    assert sampled.coords["trajectory"].attrs["long_name"] == "parcel_id"
    assert "latitude" in sampled.coords and "longitude" in sampled.coords

    # Transpose to (n_time, n_traj) and verify exact numerical parity
    sampled_T = sample_trajectories(
        ds_4d,
        traj_lats.transpose("time", "trajectory"),
        traj_lons.transpose("time", "trajectory"),
        traj_levs.transpose("time", "trajectory"),
        source_grid=g,
        ak=ak,
        bk=bk,
        sp=sp_2d,
        method="cubic_qm",
    )
    assert sampled_T["t"].dims == ("time", "trajectory")
    np.testing.assert_allclose(
        sampled_T["t"].values.T, sampled["t"].values, atol=1.0e-12
    )


def test_bounds_empty_f32_and_nan_propagation() -> None:
    g = regular_latlon_grid(lat_step=15.0, lon_step=15.0)
    lats = g.lat_values()
    lons = g.lon_values()
    levels = np.array([200.0, 400.0, 600.0, 800.0], dtype=np.float64)
    field = (280.0 - 0.05 * levels[:, None, None]) * np.ones(
        (4, g.nlat, g.nlon), dtype=np.float64
    )

    # Bounds: clamp vs extrapolate vs nan
    qlat = np.array([0.0, 0.0])
    qlon = np.array([10.0, 10.0])
    qlev_oob = np.array([100.0, 950.0])

    out_clamp = interpolate_3d_points(
        field,
        qlat,
        qlon,
        qlev_oob,
        source_grid=g,
        levels=levels,
        method="cubic_qm",
        bounds="clamp",
    )
    np.testing.assert_allclose(
        out_clamp, [280.0 - 0.05 * 200.0, 280.0 - 0.05 * 800.0], atol=1.0e-12
    )

    out_extrap = interpolate_3d_points(
        field,
        qlat,
        qlon,
        qlev_oob,
        source_grid=g,
        levels=levels,
        method="cubic_qm",
        bounds="extrapolate",
    )
    np.testing.assert_allclose(
        out_extrap, [280.0 - 0.05 * 100.0, 280.0 - 0.05 * 950.0], atol=1.0e-12
    )

    out_nan = interpolate_3d_points(
        field,
        qlat,
        qlon,
        qlev_oob,
        source_grid=g,
        levels=levels,
        method="cubic_qm",
        bounds="nan",
    )
    assert np.isnan(out_nan).all()

    # Empty query points (n_pts == 0)
    empty = np.empty(0, dtype=np.float64)
    for m in ALL_METHODS:
        out_empty = interpolate_3d_points(
            field.astype(np.float32),
            empty,
            empty,
            empty,
            source_grid=g,
            levels=levels,
            method=m,
        )
        assert out_empty.shape == (0,)
        assert out_empty.dtype == np.float32

    # f32 native dtype & parity with f64
    for m in ALL_METHODS:
        out_64 = interpolate_3d_points(
            field,
            np.array([5.0]),
            np.array([15.0]),
            np.array([500.0]),
            source_grid=g,
            levels=levels,
            method=m,
        )
        out_32 = interpolate_3d_points(
            field.astype(np.float32),
            np.array([5.0]),
            np.array([15.0]),
            np.array([500.0]),
            source_grid=g,
            levels=levels,
            method=m,
        )
        assert out_32.dtype == np.float32
        np.testing.assert_allclose(out_32, out_64, atol=1.0e-4)

    # NaN propagation: NaN in query coords and NaN in active stencil
    out_qnan = interpolate_3d_points(
        field,
        np.array([0.0, np.nan]),
        np.array([10.0, 10.0]),
        np.array([np.nan, 500.0]),
        source_grid=g,
        levels=levels,
        method="cubic_qm",
    )
    assert np.isnan(out_qnan).all()

    field_nan = field.copy()
    field_nan[1, g.nlat // 2, 1] = np.nan
    for m in ALL_METHODS:
        out_s = interpolate_3d_points(
            field_nan,
            np.array([lats[g.nlat // 2], -60.0]),
            np.array([lons[1], 180.0]),
            np.array([500.0, 500.0]),
            source_grid=g,
            levels=levels,
            method=m,
        )
        assert np.isnan(out_s[0]), f"{m} failed to propagate active-stencil NaN"
        assert np.isfinite(out_s[1]), f"{m} poisoned distant finite point with NaN"


def test_sl3d_empty_time_mixed_ds_lnsp_ll_attrs() -> None:
    xr = pytest.importorskip("xarray")

    # 1. Empty time axis (n_time == 0) in sample_trajectories & 4D hybrid Dataset
    g_f8 = parse_grid("F8")
    lats_f8 = gaussian_latitudes(g_f8.nlat)
    lons_f8 = regular_longitudes(g_f8.work_nlon)
    nlev = 5
    ak = np.linspace(0.0, 10000.0, nlev + 1)
    bk = np.linspace(0.0, 1.0, nlev + 1)

    arr0 = np.empty((0, nlev, g_f8.nlat, g_f8.work_nlon), dtype=np.float32)
    t_levels = np.array([200.0, 400.0, 600.0, 800.0, 950.0])
    empty_lat = np.empty((3, 0), dtype=np.float64)
    empty_lon = np.empty((3, 0), dtype=np.float64)
    empty_lev = np.empty((3, 0), dtype=np.float64)
    out_np0 = sample_trajectories(
        arr0,
        empty_lat,
        empty_lon,
        empty_lev,
        source_grid=g_f8,
        source_levels=t_levels,
        method="cubic_qm",
    )
    assert out_np0.shape == (3, 0)
    assert out_np0.dtype == np.float32

    da0 = xr.DataArray(
        arr0,
        dims=("time", "level", "latitude", "longitude"),
        coords={
            "time": np.empty(0, dtype=np.int64),
            "level": t_levels,
            "latitude": lats_f8,
            "longitude": lons_f8,
        },
        name="t",
    )
    out_da0 = sample_trajectories(
        da0, empty_lat, empty_lon, empty_lev, source_grid=g_f8, method="cubic_qm"
    )
    assert out_da0.dims == ("trajectory", "time")
    assert out_da0.shape == (3, 0)
    assert out_da0.dtype == np.float32

    sp0 = xr.DataArray(
        np.empty((0, g_f8.nlat, g_f8.work_nlon), dtype=np.float64),
        dims=("time", "latitude", "longitude"),
        coords={
            "time": np.empty(0, dtype=np.int64),
            "latitude": lats_f8,
            "longitude": lons_f8,
        },
    )
    ds0 = xr.Dataset(
        {
            "t": (
                ("time", "hybrid", "latitude", "longitude"),
                np.empty((0, nlev, g_f8.nlat, g_f8.work_nlon), dtype=np.float64),
            ),
            "sp": sp0,
        },
        coords={
            "time": np.empty(0, dtype=np.int64),
            "hybrid": np.arange(1, nlev + 1),
            "latitude": lats_f8,
            "longitude": lons_f8,
        },
        attrs={"GRIB_pv": np.concatenate([ak, bk])},
    )
    out_ds0_pts = interpolate_3d_points(
        ds0,
        np.array([0.0, 10.0]),
        np.array([20.0, 40.0]),
        np.array([50000.0, 70000.0]),
        source_grid=g_f8,
    )
    assert out_ds0_pts["t"].shape == (0, 2)
    out_ds0_traj = sample_trajectories(
        ds0, empty_lat, empty_lon, np.empty((3, 0), dtype=np.float64), source_grid=g_f8
    )
    assert out_ds0_traj["t"].shape == (3, 0)

    # 2. sample_trajectories time_axis="auto": 1D NumPy track, packed O8, static 2D var first in Dataset
    nt = 4
    arr4 = np.broadcast_to(
        t_levels[None, :, None, None], (nt, nlev, g_f8.nlat, g_f8.work_nlon)
    ).copy()
    for ti in range(nt):
        arr4[ti] += 10.0 * ti
    q1 = np.full(nt, 500.0)
    out_1d_np = sample_trajectories(
        arr4,
        np.zeros(nt),
        np.linspace(0.0, 30.0, nt),
        q1,
        source_grid=g_f8,
        source_levels=t_levels,
        method="linear",
    )
    assert out_1d_np.shape == (nt,)
    np.testing.assert_allclose(out_1d_np, 500.0 + 10.0 * np.arange(nt), atol=1.0e-11)

    g_o8 = parse_grid("O8")
    npts_o8 = int(sum(g_o8.pl))
    arr_o8 = np.broadcast_to(t_levels[None, :, None], (nt, nlev, npts_o8)).copy()
    for ti in range(nt):
        arr_o8[ti] += 5.0 * ti
    out_o8_1d = sample_trajectories(
        arr_o8,
        np.zeros(nt),
        np.linspace(0.0, 30.0, nt),
        q1,
        source_grid=g_o8,
        source_levels=t_levels,
        method="linear",
    )
    assert out_o8_1d.shape == (nt,)
    out_o8_2d = sample_trajectories(
        arr_o8,
        np.zeros((3, nt)),
        np.broadcast_to(np.linspace(0.0, 30.0, nt), (3, nt)),
        np.full((3, nt), 500.0),
        source_grid=g_o8,
        source_levels=t_levels,
        method="linear",
    )
    assert out_o8_2d.shape == (3, nt)

    # 3. Mixed 4D Dataset with static 2D 'orog' first AND 3D surface 't2m(time, lat, lon)'
    ds_mixed = xr.Dataset(
        {
            "orog": (("latitude", "longitude"), np.zeros((g_f8.nlat, g_f8.work_nlon))),
            "t2m": (
                ("time", "latitude", "longitude"),
                np.full((nt, g_f8.nlat, g_f8.work_nlon), 288.0),
            ),
            "t": (("time", "level", "latitude", "longitude"), arr4),
        },
        coords={
            "time": np.arange(nt),
            "level": t_levels,
            "latitude": lats_f8,
            "longitude": lons_f8,
        },
    )
    out_mix_pts = interpolate_3d_points(
        ds_mixed, [0.0, 10.0], [10.0, 20.0], [450.0, 650.0], source_grid=g_f8
    )
    assert set(out_mix_pts.data_vars) == {"t"}
    assert out_mix_pts["t"].shape == (nt, 2)
    out_mix_traj = sample_trajectories(
        ds_mixed,
        np.zeros((2, nt)),
        np.broadcast_to(np.linspace(0.0, 30.0, nt), (2, nt)),
        np.full((2, nt), 500.0),
        source_grid=g_f8,
        method="linear",
    )
    assert set(out_mix_traj.data_vars) == {"t"}
    assert out_mix_traj["t"].shape == (2, nt)

    with pytest.raises(ValueError, match="no 3D variables"):
        interpolate_3d_points(
            ds_mixed[["orog", "t2m"]], [0.0], [0.0], [500.0], source_grid=g_f8
        )

    # 4. Transposed lnsp DataArray (longitude, latitude) preserves np.exp()
    g_ll = regular_latlon_grid(lat_step=15.0, lon_step=15.0)
    la_ll, lo_ll = g_ll.lat_values(), g_ll.lon_values()
    sp_ll = 100000.0 + 1500.0 * np.cos(np.deg2rad(la_ll))[:, None] * np.ones(
        (1, g_ll.nlon)
    )
    p_mid = (
        0.5 * (ak[:-1] + ak[1:])[:, None, None]
        + 0.5 * (bk[:-1] + bk[1:])[:, None, None] * sp_ll[None, :, :]
    )
    da_hyb = xr.DataArray(
        290.0 - 0.0004 * p_mid,
        dims=("hybrid", "latitude", "longitude"),
        coords={
            "hybrid": np.arange(1, nlev + 1),
            "latitude": la_ll,
            "longitude": lo_ll,
        },
        attrs={
            "GRIB_pv": np.concatenate([ak, bk]),
            "GRIB_NV": 2 * (nlev + 1),
            "GRIB_typeOfLevel": "hybrid",
            "units": "K",
        },
    )
    lnsp_transposed = xr.DataArray(
        np.log(sp_ll.T),
        dims=("longitude", "latitude"),
        coords={"longitude": lo_ll, "latitude": la_ll},
        name="lnsp",
        attrs={"GRIB_shortName": "lnsp"},
    )
    out_tr_da = interpolate_3d_points(
        da_hyb,
        [0.0, 20.0],
        [30.0, 120.0],
        [50000.0, 75000.0],
        source_grid=g_ll,
        ak=ak,
        bk=bk,
        sp=lnsp_transposed,
    )
    out_ref_da = interpolate_3d_points(
        da_hyb,
        [0.0, 20.0],
        [30.0, 120.0],
        [50000.0, 75000.0],
        source_grid=g_ll,
        ak=ak,
        bk=bk,
        sp=sp_ll,
    )
    np.testing.assert_allclose(
        out_tr_da.values, out_ref_da.values, rtol=1.0e-14, atol=1.0e-12
    )
    np.testing.assert_allclose(
        out_tr_da.values,
        [290.0 - 0.0004 * 50000.0, 290.0 - 0.0004 * 75000.0],
        atol=5.0e-3,
    )
    # 6. Stale hybrid GRIB attrs stripped
    for stale_k in ("GRIB_pv", "GRIB_NV", "GRIB_typeOfLevel"):
        assert stale_k not in out_tr_da.attrs

    ds_tr = xr.Dataset(
        {
            "t": da_hyb,
            "q": da_hyb.astype(np.float32) * np.float32(1e-4),
            "lnsp": lnsp_transposed,
        },
        attrs={"GRIB_pv": np.concatenate([ak, bk]), "GRIB_typeOfLevel": "hybrid"},
    )
    out_tr_ds = interpolate_3d_points(
        ds_tr, [0.0, 20.0], [30.0, 120.0], [50000.0, 75000.0], source_grid=g_ll
    )
    assert out_tr_ds["t"].dtype == np.float64
    assert out_tr_ds["q"].dtype == np.float32
    assert "GRIB_pv" not in out_tr_ds.attrs
    assert "GRIB_typeOfLevel" not in out_tr_ds.attrs
    np.testing.assert_allclose(out_tr_ds["t"].values, out_tr_da.values, atol=1.0e-12)

    # 5. Explicit source_grid='LL5.0' with N->S lat and [-180..175] lon (no 180-deg shift)
    lats_ns = np.arange(87.5, -88.0, -5.0)
    lons_180 = np.arange(-180.0, 180.0, 5.0)
    lev4 = np.array([200.0, 400.0, 600.0, 800.0])
    f_180 = np.broadcast_to(
        (np.cos(np.deg2rad(lats_ns))[:, None] * np.cos(np.deg2rad(lons_180))[None, :])[
            None, :, :
        ],
        (4, lats_ns.size, lons_180.size),
    ).copy()
    da_180 = xr.DataArray(
        f_180,
        dims=("level", "latitude", "longitude"),
        coords={"level": lev4, "latitude": lats_ns, "longitude": lons_180},
    )
    out_180 = interpolate_3d_points(
        da_180,
        [0.0, 0.0],
        [0.0, 180.0],
        [500.0, 500.0],
        source_grid="LL5.0",
        method="cubic_qm",
    )
    np.testing.assert_allclose(out_180.values, [1.0, -1.0], atol=1.0e-3)


def _ref_laitlif_point(
    field,
    lats_rad,
    lons_rad,
    levels,
    qlat_rad,
    qlon_rad,
    qlev,
    *,
    comad=False,
    comad_horiz=True,
    comad_vert=True,
    stddis_u=1.0,
    stddis_v=1.0,
    stddis_w=1.0,
    add_val=0.0,
):
    """Independent CY50R1 LAITLIF (LASCAW COMAD linear weights + LAITLI + LDADD) reference."""
    nlev, nlat, nlon = field.shape
    lat0 = float(lats_rad[0])
    dlat = float(lats_rad[1] - lats_rad[0])
    j_real = (qlat_rad - lat0) / dlat
    j0 = int(np.floor(j_real))
    j0 = max(0, min(nlat - 2, j0))
    j1 = j0 + 1
    wlat = float(j_real - j0)

    lon0 = float(lons_rad[0])
    dlon = float(lons_rad[1] - lons_rad[0])
    i_real = ((qlon_rad - lon0) % (2.0 * np.pi)) / dlon
    i0 = int(np.floor(i_real)) % nlon
    i1 = (i0 + 1) % nlon
    wlon = float(i_real - np.floor(i_real))

    if nlev == 1:
        k0, k1, wver = 0, 0, 0.0
    else:
        k0 = int(np.searchsorted(levels, qlev, side="right") - 1)
        k0 = max(0, min(nlev - 2, k0))
        k1 = k0 + 1
        wver = float((qlev - levels[k0]) / (levels[k1] - levels[k0]))

    wlon0 = wlon
    wlon1 = wlon
    if comad:
        if comad_horiz:
            wlat = wlat * stddis_v + 0.5 * (1.0 - stddis_v)
            wlon0 = wlon0 * stddis_u + 0.5 * (1.0 - stddis_u)
            wlon1 = wlon1 * stddis_u + 0.5 * (1.0 - stddis_u)
        if comad_vert and nlev > 1:
            wver = 0.5 + (wver - 0.5) * stddis_w

    val_k0 = (1.0 - wlat) * (
        (1.0 - wlon0) * field[k0, j0, i0] + wlon0 * field[k0, j0, i1]
    ) + wlat * ((1.0 - wlon1) * field[k0, j1, i0] + wlon1 * field[k0, j1, i1])
    val_k1 = (1.0 - wlat) * (
        (1.0 - wlon0) * field[k1, j0, i0] + wlon0 * field[k1, j0, i1]
    ) + wlat * ((1.0 - wlon1) * field[k1, j1, i0] + wlon1 * field[k1, j1, i1])
    interp = (1.0 - wver) * val_k0 + wver * val_k1
    return float(add_val + interp)


def test_laitlif_comad_add_and_two_dimensional_parity():
    from fullpos import (
        PlannerPolicy,
        ResourceBudget,
        interpolate_3d_points,
        sample_trajectories,
    )
    from fullpos._fullpos_rs import (
        Sl3dPlan,
        sl3d_interpolate_hybrid_many,
        sl3d_interpolate_pressure,
    )

    grid = regular_latlon_grid(lat_step=15.0, lon_step=15.0)
    lats_deg = grid.lat_values()
    lons_deg = grid.lon_values()
    lats_rad = np.deg2rad(lats_deg)
    lons_rad = np.deg2rad(lons_deg)
    levels = np.array([200.0, 400.0, 600.0, 800.0], dtype=np.float64)

    field = (
        260.0
        + 12.0 * np.sin(2.0 * lats_rad)[None, :, None]
        + 7.0 * np.cos(3.0 * lons_rad)[None, None, :]
        + 0.03 * levels[:, None, None]
        + 1.0e-4 * (levels - 400.0)[:, None, None] ** 2
    )

    # Interior departure points with multi-level query layout (nlev_out=2, ncol=3)
    qlat_deg = np.array([[5.0, -22.0, 34.0], [-12.0, 28.0, -40.0]])
    qlon_deg = np.array([[22.0, 142.0, 251.0], [67.0, 198.0, 319.0]])
    qlev = np.array([[310.0, 520.0, 460.0], [630.0, 370.0, 740.0]])
    su = np.array([[0.80, 1.25, 0.90], [1.10, 0.75, 1.30]])
    sv = np.array([[0.75, 1.20, 0.85], [1.15, 0.95, 1.05]])
    sw = np.array([[0.70, 1.30, 0.95], [0.85, 1.20, 0.80]])

    # 1. Exact parity vs independent CY50R1 LAITLIF reference (method="laitlif" and "linear")
    expected = np.empty_like(qlev)
    for k in range(qlev.shape[0]):
        for c in range(qlev.shape[1]):
            expected[k, c] = _ref_laitlif_point(
                field,
                lats_rad,
                lons_rad,
                levels,
                float(np.deg2rad(qlat_deg[k, c])),
                float(np.deg2rad(qlon_deg[k, c])),
                float(qlev[k, c]),
                comad=True,
                stddis_u=float(su[k, c]),
                stddis_v=float(sv[k, c]),
                stddis_w=float(sw[k, c]),
            )

    out_laitlif = interpolate_3d_points(
        field,
        qlat_deg,
        qlon_deg,
        qlev,
        source_grid=grid,
        levels=levels,
        method="laitlif",
        comad=True,
        stddis_u=su,
        stddis_v=sv,
        stddis_w=sw,
    )
    out_linear_comad = interpolate_3d_points(
        field,
        qlat_deg,
        qlon_deg,
        qlev,
        source_grid=grid,
        levels=levels,
        method="linear",
        comad=True,
        stddis_u=su,
        stddis_v=sv,
        stddis_w=sw,
    )
    np.testing.assert_allclose(out_laitlif, expected, rtol=1.0e-13, atol=1.0e-12)
    np.testing.assert_allclose(
        out_linear_comad, out_laitlif, rtol=1.0e-15, atol=1.0e-15
    )

    # Selective horiz / vert flags & scalar broadcast
    out_horiz_only = interpolate_3d_points(
        field,
        qlat_deg,
        qlon_deg,
        qlev,
        source_grid=grid,
        levels=levels,
        method="laitlif",
        comad=True,
        comad_horiz=True,
        comad_vert=False,
        stddis_u=0.85,
        stddis_v=1.15,
        stddis_w=0.20,
    )
    exp_horiz = np.array(
        [
            [
                _ref_laitlif_point(
                    field,
                    lats_rad,
                    lons_rad,
                    levels,
                    float(np.deg2rad(qlat_deg[k, c])),
                    float(np.deg2rad(qlon_deg[k, c])),
                    float(qlev[k, c]),
                    comad=True,
                    comad_horiz=True,
                    comad_vert=False,
                    stddis_u=0.85,
                    stddis_v=1.15,
                    stddis_w=0.20,
                )
                for c in range(qlev.shape[1])
            ]
            for k in range(qlev.shape[0])
        ]
    )
    np.testing.assert_allclose(out_horiz_only, exp_horiz, rtol=1.0e-13, atol=1.0e-12)

    # 2. LDADD (add=True + out=...) parity + float32 + ResourceBudget slabbing
    seed = np.full(qlev.shape, 12.5, dtype=np.float64)
    out_buf = seed.copy()
    ret = interpolate_3d_points(
        field,
        qlat_deg,
        qlon_deg,
        qlev,
        source_grid=grid,
        levels=levels,
        method="laitlif",
        comad=True,
        stddis_u=su,
        stddis_v=sv,
        stddis_w=sw,
        add=True,
        out=out_buf,
        budget=ResourceBudget(max_mem="2KiB"),
        policy=PlannerPolicy(slab_target_bytes=2048, slab_min_levels=1),
    )
    assert ret is out_buf
    np.testing.assert_allclose(out_buf, seed + expected, rtol=1.0e-13, atol=1.0e-12)

    # Float32 parity + direct Sl3dPlan + Rust module bindings
    nloen = np.full(lats_rad.size, lons_rad.size, dtype=np.int32)
    lon0_rad = float(lons_rad[0])
    lat_rev = bool(lats_rad.size >= 2 and lats_rad[1] > lats_rad[0])
    qlat_f = np.deg2rad(qlat_deg.ravel())
    qlon_f = np.deg2rad(qlon_deg.ravel())
    qlev_f = qlev.ravel()
    plan = Sl3dPlan.from_pressure(
        nloen,
        lats_rad,
        lon0_rad,
        lat_rev,
        levels,
        qlat_f,
        qlon_f,
        qlev_f,
        method="laitlif",
        comad=True,
        stddis_u=su.ravel(),
        stddis_v=sv.ravel(),
        stddis_w=sw.ravel(),
    )
    out_plan_2d_buf = np.full(qlev.shape[1], -3.0, dtype=np.float32)
    plan.apply(
        field.astype(np.float32),
        out=out_plan_2d_buf,
        add=True,
        two_dimensional=True,
        nlev_out=2,
    )
    np.testing.assert_allclose(
        out_plan_2d_buf,
        -3.0 + expected[-1].astype(np.float32),
        rtol=1.0e-5,
        atol=1.0e-4,
    )

    out_direct_rs = sl3d_interpolate_pressure(
        field,
        nloen,
        lats_rad,
        lon0_rad,
        lat_rev,
        levels,
        qlat_f,
        qlon_f,
        qlev_f,
        method="laitlif",
        comad=True,
        stddis_u=su.ravel(),
        stddis_v=sv.ravel(),
        stddis_w=sw.ravel(),
        two_dimensional=True,
        nlev_out=2,
    )
    np.testing.assert_allclose(out_direct_rs, expected[-1], rtol=1.0e-13, atol=1.0e-12)

    # Hybrid many with add=True + out=...
    ak = np.array([200.0, 200.0, 400.0, 600.0, 800.0], dtype=np.float64)
    bk = np.zeros_like(ak)
    sp = np.full((grid.nlat, grid.nlon), 101325.0, dtype=np.float64)
    p_mid = 0.5 * (ak[:-1] + ak[1:])
    field_hyb = (
        260.0
        + 12.0 * np.sin(2.0 * lats_rad)[None, :, None]
        + 7.0 * np.cos(3.0 * lons_rad)[None, None, :]
        + 0.03 * p_mid[:, None, None]
    )
    hyb_out_0 = np.ones(qlev_f.size, dtype=np.float64)
    hyb_out_1 = np.full(qlev_f.size, 2.0, dtype=np.float64)
    hyb_ret = sl3d_interpolate_hybrid_many(
        [field_hyb, field_hyb * 0.5],
        nloen,
        lats_rad,
        lon0_rad,
        lat_rev,
        ak,
        bk,
        sp.ravel(),
        qlat_f,
        qlon_f,
        qlev_f,
        method="laitlif",
        comad=True,
        stddis_u=su.ravel(),
        stddis_v=sv.ravel(),
        stddis_w=sw.ravel(),
        add=True,
        out=[hyb_out_0, hyb_out_1],
    )
    assert hyb_ret[0] is hyb_out_0
    exp_hyb = sl3d_interpolate_pressure(
        field_hyb,
        nloen,
        lats_rad,
        lon0_rad,
        lat_rev,
        p_mid,
        qlat_f,
        qlon_f,
        qlev_f,
        method="laitlif",
        comad=True,
        stddis_u=su.ravel(),
        stddis_v=sv.ravel(),
        stddis_w=sw.ravel(),
    )
    np.testing.assert_allclose(hyb_out_0, 1.0 + exp_hyb, rtol=1.0e-12, atol=1.0e-11)
    np.testing.assert_allclose(
        hyb_out_1, 2.0 + 0.5 * exp_hyb, rtol=1.0e-12, atol=1.0e-11
    )

    # 3. two_dimensional=True on multi-level queries AND 2D horizontal surface fields (level=None)
    out_3d_2d = interpolate_3d_points(
        field,
        qlat_deg,
        qlon_deg,
        qlev,
        source_grid=grid,
        levels=levels,
        method="laitlif",
        comad=True,
        stddis_u=su,
        stddis_v=sv,
        stddis_w=sw,
        two_dimensional=True,
    )
    assert out_3d_2d.shape == (3,)
    np.testing.assert_allclose(out_3d_2d, expected[-1], rtol=1.0e-13, atol=1.0e-12)

    surf = field[-1]
    out_surf = interpolate_3d_points(
        surf,
        qlat_deg[-1],
        qlon_deg[-1],
        source_grid=grid,
        method="laitlif",
        comad=True,
        stddis_u=su[-1],
        stddis_v=sv[-1],
        two_dimensional=True,
    )
    assert out_surf.shape == (3,)
    exp_surf = np.array(
        [
            _ref_laitlif_point(
                surf[None, :, :],
                lats_rad,
                lons_rad,
                np.array([1000.0]),
                float(np.deg2rad(qlat_deg[-1, c])),
                float(np.deg2rad(qlon_deg[-1, c])),
                1000.0,
                comad=True,
                stddis_u=float(su[-1, c]),
                stddis_v=float(sv[-1, c]),
            )
            for c in range(3)
        ]
    )
    np.testing.assert_allclose(out_surf, exp_surf, rtol=1.0e-13, atol=1.0e-12)

    # 4. add=True + conserve_vertical=True (ILMC compatibility)
    vetah = np.array([100.0, 500.0, 900.0], dtype=np.float64)
    cons_only = interpolate_3d_points(
        field,
        qlat_deg,
        qlon_deg,
        qlev,
        source_grid=grid,
        levels=levels,
        method="cubic_qm",
        conserve_vertical=True,
        vetah=vetah,
    )
    cons_buf = np.full(qlev.shape, -4.0, dtype=np.float64)
    interpolate_3d_points(
        field,
        qlat_deg,
        qlon_deg,
        qlev,
        source_grid=grid,
        levels=levels,
        method="cubic_qm",
        conserve_vertical=True,
        vetah=vetah,
        add=True,
        out=cons_buf,
    )
    np.testing.assert_allclose(cons_buf, -4.0 + cons_only, rtol=1.0e-13, atol=1.0e-12)

    # 5. sample_trajectories with COMAD + add + out + two_dimensional
    nt = 3
    traj_lat = np.broadcast_to(np.array([-10.0, 20.0])[:, None], (2, nt)).copy()
    traj_lon = np.array([[30.0, 60.0, 90.0], [150.0, 180.0, 210.0]])
    traj_lev = np.array([[350.0, 450.0, 550.0], [500.0, 620.0, 740.0]])
    traj_su = np.full((2, nt), 0.9)
    traj_base = sample_trajectories(
        field,
        traj_lat,
        traj_lon,
        traj_lev,
        source_grid=grid,
        source_levels=levels,
        method="laitlif",
        comad=True,
        stddis_u=traj_su,
        stddis_v=1.1,
        stddis_w=0.85,
    )
    traj_seed = np.full((2, nt), 5.0)
    traj_acc = traj_seed.copy()
    sample_trajectories(
        field,
        traj_lat,
        traj_lon,
        traj_lev,
        source_grid=grid,
        source_levels=levels,
        method="laitlif",
        comad=True,
        stddis_u=traj_su,
        stddis_v=1.1,
        stddis_w=0.85,
        add=True,
        out=traj_acc,
    )
    np.testing.assert_allclose(
        traj_acc, traj_seed + traj_base, rtol=1.0e-13, atol=1.0e-12
    )

    traj_2d = sample_trajectories(
        surf,
        traj_lat,
        traj_lon,
        source_grid=grid,
        method="laitlif",
        comad=True,
        stddis_u=traj_su,
        two_dimensional=True,
    )
    assert traj_2d.shape == (2, nt)

    # Validation guards
    with pytest.raises(ValueError, match="comad=True"):
        interpolate_3d_points(
            field,
            qlat_deg,
            qlon_deg,
            qlev,
            source_grid=grid,
            levels=levels,
            method="cubic",
            comad=True,
        )
    with pytest.raises(ValueError, match="out"):
        interpolate_3d_points(
            field,
            qlat_deg,
            qlon_deg,
            qlev,
            source_grid=grid,
            levels=levels,
            method="laitlif",
            add=True,
        )
    with pytest.raises(ValueError, match="two_dimensional"):
        interpolate_3d_points(
            field,
            qlat_deg,
            qlon_deg,
            qlev,
            source_grid=grid,
            levels=levels,
            method="cubic_qm",
            conserve_vertical=True,
            two_dimensional=True,
        )


def test_laitlif_xarray_accessor_and_dask():
    xr = pytest.importorskip("xarray")
    da_mod = pytest.importorskip("dask.array")
    from fullpos import (
        PlannerPolicy,
        ResourceBudget,
        interpolate_3d_points,
        sample_trajectories,
    )

    grid = regular_latlon_grid(lat_step=15.0, lon_step=15.0)
    lats = grid.lat_values()
    lons = grid.lon_values()
    levels = np.array([250.0, 500.0, 750.0], dtype=np.float64)
    nt = 2

    arr4 = (
        280.0
        + 8.0 * np.cos(np.deg2rad(lats))[None, None, :, None]
        + 4.0 * np.sin(np.deg2rad(lons))[None, None, None, :]
        + 0.02 * levels[None, :, None, None]
        + 2.0 * np.arange(nt)[:, None, None, None]
    )
    da4 = xr.DataArray(
        arr4,
        dims=("time", "level", "latitude", "longitude"),
        coords={
            "time": np.arange(nt),
            "level": levels,
            "latitude": lats,
            "longitude": lons,
        },
        name="t",
    )
    qlat = xr.DataArray([[10.0, -15.0], [25.0, -35.0]], dims=("nlev_out", "point"))
    qlon = xr.DataArray([[30.0, 120.0], [210.0, 300.0]], dims=("nlev_out", "point"))
    qlev = xr.DataArray([[320.0, 480.0], [600.0, 700.0]], dims=("nlev_out", "point"))

    out_fp = da4.fp.interpolate_3d_points(
        qlat,
        qlon,
        qlev,
        source_grid=grid,
        method="laitlif",
        comad=True,
        stddis_u=0.9,
        stddis_v=1.1,
        stddis_w=0.85,
        two_dimensional=True,
        budget=ResourceBudget(max_mem="4KiB"),
        policy=PlannerPolicy(slab_target_bytes=2048, slab_min_levels=1),
    )
    assert out_fp.dims == ("time", "point")
    assert out_fp.shape == (nt, 2)

    out_seed = out_fp * 0.0 + 3.5
    out_added = da4.fp.interpolate_3d_points(
        qlat,
        qlon,
        qlev,
        source_grid=grid,
        method="laitlif",
        comad=True,
        stddis_u=0.9,
        stddis_v=1.1,
        stddis_w=0.85,
        two_dimensional=True,
        add=True,
        out=out_seed,
    )
    np.testing.assert_allclose(
        out_added.values, 3.5 + out_fp.values, rtol=1.0e-13, atol=1.0e-12
    )

    # Dataset + Dask lazy DataArray + sample_trajectories with level=None and 2D field
    da_surf = da4.isel(level=-1, drop=True)
    da_surf_dask = da_surf.chunk({"time": 1})
    ds_2d = xr.Dataset({"t2m": da_surf_dask})
    traj_lat = np.array([[5.0, -10.0], [15.0, -25.0]])
    traj_lon = np.array([[45.0, 90.0], [135.0, 225.0]])
    out_ds = ds_2d.fp.sample_trajectories(
        traj_lat,
        traj_lon,
        source_grid=grid,
        method="laitlif",
        comad=True,
        stddis_u=0.85,
        two_dimensional=True,
    )
    assert isinstance(da_surf_dask.data, da_mod.Array)
    np.testing.assert_allclose(
        out_ds["t2m"].values,
        sample_trajectories(
            da_surf,
            traj_lat,
            traj_lon,
            source_grid=grid,
            method="laitlif",
            comad=True,
            stddis_u=0.85,
            two_dimensional=True,
        ).values,
        rtol=1.0e-13,
        atol=1.0e-12,
    )

    out_dask_add = interpolate_3d_points(
        da4.chunk({"time": 1}),
        qlat,
        qlon,
        qlev,
        source_grid=grid,
        method="laitlif",
        comad=True,
        stddis_u=0.9,
        stddis_v=1.1,
        stddis_w=0.85,
        two_dimensional=True,
        add=True,
        out=xr.full_like(out_fp, 1.5),
    )
    np.testing.assert_allclose(
        out_dask_add.values, 1.5 + out_fp.values, rtol=1.0e-13, atol=1.0e-12
    )

    # Time-varying 4D DataArray & Dataset sample_trajectories with 3D (time, nlev_out, npts) coords + two_dimensional=True
    npts_3d = 3
    q3_lat = xr.DataArray(
        np.broadcast_to(
            np.array([10.0, -15.0, 25.0])[None, None, :], (nt, 2, npts_3d)
        ).copy(),
        dims=("time", "nlev_out", "npts"),
        coords={"time": np.arange(nt)},
    )
    q3_lon = xr.DataArray(
        np.broadcast_to(
            np.array([30.0, 120.0, 210.0])[None, None, :], (nt, 2, npts_3d)
        ).copy(),
        dims=("time", "nlev_out", "npts"),
        coords={"time": np.arange(nt)},
    )
    q3_lev = xr.DataArray(
        np.array(
            [
                [[300.0, 400.0, 500.0], [550.0, 620.0, 710.0]],
                [[320.0, 420.0, 520.0], [580.0, 650.0, 725.0]],
            ],
            dtype=np.float64,
        ),
        dims=("time", "nlev_out", "npts"),
        coords={"time": np.arange(nt)},
    )
    out_traj4_da = sample_trajectories(
        da4,
        q3_lat,
        q3_lon,
        q3_lev,
        source_grid=grid,
        method="laitlif",
        comad=True,
        stddis_u=0.9,
        two_dimensional=True,
    )
    ref_traj4_da = sample_trajectories(
        da4,
        q3_lat.isel(nlev_out=-1),
        q3_lon.isel(nlev_out=-1),
        q3_lev.isel(nlev_out=-1),
        source_grid=grid,
        method="laitlif",
        comad=True,
        stddis_u=0.9,
    )
    assert out_traj4_da.dims == ("time", "npts")
    assert out_traj4_da.shape == (nt, npts_3d)
    np.testing.assert_allclose(
        out_traj4_da.values, ref_traj4_da.values, rtol=1.0e-13, atol=1.0e-12
    )

    ds4 = xr.Dataset({"t": da4, "q": da4.astype(np.float32) * np.float32(1.0e-3)})
    ds4_seed = xr.Dataset(
        {
            "t": xr.full_like(out_traj4_da, 2.0),
            "q": xr.full_like(out_traj4_da.astype(np.float32), 0.5),
        }
    )
    out_traj4_ds = sample_trajectories(
        ds4,
        q3_lat,
        q3_lon,
        q3_lev,
        source_grid=grid,
        method="laitlif",
        comad=True,
        stddis_u=0.9,
        two_dimensional=True,
        add=True,
        out=ds4_seed,
    )
    assert out_traj4_ds["t"].dims == ("time", "npts")
    assert out_traj4_ds["t"].shape == (nt, npts_3d)
    np.testing.assert_allclose(
        out_traj4_ds["t"].values, 2.0 + ref_traj4_da.values, rtol=1.0e-13, atol=1.0e-12
    )
    np.testing.assert_allclose(
        out_traj4_ds["q"].values,
        np.float32(0.5) + ref_traj4_da.astype(np.float32).values * np.float32(1.0e-3),
        rtol=1.0e-5,
        atol=1.0e-6,
    )

    # Static 3D DataArray (t_ax is None) with NumPy 3D (nlev_out, n_traj, n_time) + two_dimensional=True
    da_static = da4.isel(time=0, drop=True)
    np3_lat = np.broadcast_to(
        np.array([[-10.0, 0.0, 10.0], [20.0, 30.0, 40.0]])[None, :, :], (2, 2, 3)
    ).copy()
    np3_lon = np.broadcast_to(
        np.array([[30.0, 60.0, 90.0], [150.0, 180.0, 210.0]])[None, :, :], (2, 2, 3)
    ).copy()
    np3_lev = np.full((2, 2, 3), 620.0)
    np3_lev[0] = 350.0
    out_static_2d = sample_trajectories(
        da_static,
        np3_lat,
        np3_lon,
        np3_lev,
        source_grid=grid,
        method="laitlif",
        two_dimensional=True,
    )
    assert out_static_2d.dims == ("trajectory", "time")
    assert out_static_2d.shape == (2, 3)

    # n_time == 0 with 3D (0, 2, 3) query coords + two_dimensional=True across NumPy, DataArray, and Dataset
    arr4_empty = arr4[:0]
    q0_lat = np.empty((0, 2, 3), dtype=np.float64)
    q0_lon = np.empty((0, 2, 3), dtype=np.float64)
    q0_lev = np.empty((0, 2, 3), dtype=np.float64)
    empty_np = sample_trajectories(
        arr4_empty,
        q0_lat,
        q0_lon,
        q0_lev,
        source_grid=grid,
        source_levels=levels,
        method="laitlif",
        two_dimensional=True,
        time_axis=0,
    )
    assert empty_np.shape == (0, 3)
    empty_out_buf = np.empty((0, 3), dtype=np.float64)
    ret_empty_np = sample_trajectories(
        arr4_empty,
        q0_lat,
        q0_lon,
        q0_lev,
        source_grid=grid,
        source_levels=levels,
        method="laitlif",
        two_dimensional=True,
        time_axis=0,
        add=True,
        out=empty_out_buf,
    )
    assert ret_empty_np is empty_out_buf

    empty_da_res = sample_trajectories(
        da4.isel(time=slice(0, 0)),
        q3_lat.isel(time=slice(0, 0)),
        q3_lon.isel(time=slice(0, 0)),
        q3_lev.isel(time=slice(0, 0)),
        source_grid=grid,
        method="laitlif",
        two_dimensional=True,
    )
    assert empty_da_res.dims == ("time", "npts")
    assert empty_da_res.shape == (0, npts_3d)

    empty_ds_res = sample_trajectories(
        ds4.isel(time=slice(0, 0)),
        q3_lat.isel(time=slice(0, 0)),
        q3_lon.isel(time=slice(0, 0)),
        q3_lev.isel(time=slice(0, 0)),
        source_grid=grid,
        method="laitlif",
        two_dimensional=True,
    )
    assert empty_ds_res["t"].dims == ("time", "npts")
    assert empty_ds_res["t"].shape == (0, npts_3d)

    # Scalar level + 2D (ny, nx) lat/lon preserves 2D grid, and single-level DataArray preserves coords
    lat_2d_np = np.array([[5.0, 10.0, 15.0], [-5.0, -10.0, -15.0]])
    lon_2d_np = np.array([[30.0, 60.0, 90.0], [120.0, 150.0, 180.0]])
    out_2d_scalar_lev = interpolate_3d_points(
        arr4[0],
        lat_2d_np,
        lon_2d_np,
        500.0,
        source_grid=grid,
        levels=levels,
        method="laitlif",
        two_dimensional=True,
    )
    assert out_2d_scalar_lev.shape == (2, 3)

    lat_da_2d = xr.DataArray(
        lat_2d_np, dims=("y", "x"), coords={"y": [10, 20], "x": [1, 2, 3]}
    )
    lon_da_2d = xr.DataArray(
        lon_2d_np, dims=("y", "x"), coords={"y": [10, 20], "x": [1, 2, 3]}
    )
    lev_da_1 = xr.DataArray(
        np.full((1, 2, 3), 500.0),
        dims=("level", "y", "x"),
        coords={"level": [500.0], "y": [10, 20], "x": [1, 2, 3]},
    )
    out_da_drop1 = interpolate_3d_points(
        da_static,
        lat_da_2d,
        lon_da_2d,
        lev_da_1,
        source_grid=grid,
        method="laitlif",
        two_dimensional=True,
    )
    assert out_da_drop1.dims == ("y", "x")
    assert out_da_drop1.shape == (2, 3)
    assert "level" not in out_da_drop1.dims
    np.testing.assert_allclose(
        out_da_drop1.values, out_2d_scalar_lev, rtol=1.0e-13, atol=1.0e-12
    )

    # NumPy 3D surface time series (nt, nlat, nlon) & t_ax=2 with two_dimensional=True
    surf_ts = arr4[:, -1, :, :]  # (nt=2, nlat, nlon)
    traj_surf_lat = np.array([[5.0, -10.0], [15.0, -20.0], [25.0, -30.0]])  # (3, nt=2)
    traj_surf_lon = np.array([[45.0, 90.0], [135.0, 180.0], [225.0, 270.0]])
    out_surf_ts = sample_trajectories(
        surf_ts,
        traj_surf_lat,
        traj_surf_lon,
        source_grid=grid,
        method="laitlif",
        two_dimensional=True,
    )
    assert out_surf_ts.shape == (3, nt)
    for t_idx in range(nt):
        exp_t = interpolate_3d_points(
            surf_ts[t_idx],
            traj_surf_lat[:, t_idx],
            traj_surf_lon[:, t_idx],
            source_grid=grid,
            method="laitlif",
            two_dimensional=True,
        )
        np.testing.assert_allclose(
            out_surf_ts[:, t_idx], exp_t, rtol=1.0e-13, atol=1.0e-12
        )

    # t_ax = 2: (nlev_out=2, npts=3, time=2)
    q3_t2_lat = np.transpose(q3_lat.values, (1, 2, 0))
    q3_t2_lon = np.transpose(q3_lon.values, (1, 2, 0))
    q3_t2_lev = np.transpose(q3_lev.values, (1, 2, 0))
    out_t2_np = sample_trajectories(
        arr4,
        q3_t2_lat,
        q3_t2_lon,
        q3_t2_lev,
        source_grid=grid,
        source_levels=levels,
        method="laitlif",
        comad=True,
        stddis_u=0.9,
        two_dimensional=True,
        time_axis=2,
    )
    assert out_t2_np.shape == (npts_3d, nt)
    np.testing.assert_allclose(
        out_t2_np, ref_traj4_da.values.T, rtol=1.0e-13, atol=1.0e-12
    )

    # Zero-point out buffer with sl3d_interpolate_pressure_many(..., out=[...], add=True)
    from fullpos._fullpos_rs import sl3d_interpolate_pressure_many

    lats_rad_g = np.deg2rad(lats)
    nloen_g = np.full(lats_rad_g.size, lons.size, dtype=np.int32)
    empty_many_0 = np.empty(0, dtype=np.float64)
    empty_many_1 = np.empty(0, dtype=np.float64)
    empty_many_ret = sl3d_interpolate_pressure_many(
        [arr4[0], arr4[0]],
        nloen_g,
        lats_rad_g,
        float(np.deg2rad(lons[0])),
        bool(lats.size >= 2 and lats[1] > lats[0]),
        levels,
        np.empty(0, dtype=np.float64),
        np.empty(0, dtype=np.float64),
        np.empty(0, dtype=np.float64),
        method="laitlif",
        out=[empty_many_0, empty_many_1],
        add=True,
    )
    assert len(empty_many_ret) == 2
    assert empty_many_ret[0] is empty_many_0
    assert empty_many_ret[0].size == 0

    # 3D field with two_dimensional=True and level=None must raise ValueError (not default level=0.0)
    qlat_1d = np.array([10.0, -15.0, 25.0], dtype=np.float64)
    qlon_1d = np.array([30.0, 120.0, 210.0], dtype=np.float64)
    for bad_data, kwargs in (
        (arr4[0], {"levels": levels}),
        (da_static, {}),
        (ds4.isel(time=0, drop=True), {}),
    ):
        with pytest.raises(
            ValueError, match="level is required unless two_dimensional=True"
        ):
            interpolate_3d_points(
                bad_data,
                qlat_1d,
                qlon_1d,
                level=None,
                source_grid=grid,
                method="laitlif",
                two_dimensional=True,
                **kwargs,
            )
    with pytest.raises(
        ValueError, match="level is required unless two_dimensional=True"
    ):
        sample_trajectories(
            arr4_empty,
            q0_lat[:, 0, :],
            q0_lon[:, 0, :],
            levels=None,
            source_grid=grid,
            source_levels=levels,
            method="laitlif",
            two_dimensional=True,
            time_axis=0,
        )
    with pytest.raises(
        ValueError, match="level is required unless two_dimensional=True"
    ):
        sample_trajectories(
            da4.isel(time=slice(0, 0)),
            q3_lat.isel(time=slice(0, 0), nlev_out=0, drop=True),
            q3_lon.isel(time=slice(0, 0), nlev_out=0, drop=True),
            levels=None,
            source_grid=grid,
            method="laitlif",
            two_dimensional=True,
        )

    # _apply_out_dataarray must reject mismatched out dims and Dask-backed out buffers
    bad_dims_out = xr.DataArray(
        np.zeros((2, 3), dtype=np.float64),
        dims=("x", "y"),
        coords={"x": [1, 2], "y": [10, 20, 30]},
    )
    with pytest.raises(ValueError, match="dims"):
        interpolate_3d_points(
            da_static,
            lat_da_2d,
            lon_da_2d,
            500.0,
            source_grid=grid,
            method="laitlif",
            two_dimensional=True,
            out=bad_dims_out,
        )
    dask_out = xr.DataArray(
        da_mod.zeros((2, 3), chunks=(1, 3), dtype=np.float64),
        dims=("y", "x"),
        coords={"y": [10, 20], "x": [1, 2, 3]},
    )
    with pytest.raises(ValueError, match="Dask"):
        interpolate_3d_points(
            da_static,
            lat_da_2d,
            lon_da_2d,
            500.0,
            source_grid=grid,
            method="laitlif",
            two_dimensional=True,
            add=True,
            out=dask_out,
        )

    # Multi-batch-dim hybrid Dataset must not double-reshape sp_vals
    ak_hyb = np.array([0.0, 20000.0, 50000.0, 0.0], dtype=np.float64)
    bk_hyb = np.array([0.0, 0.2, 0.6, 1.0], dtype=np.float64)
    rng_hyb = np.random.default_rng(123)
    hyb_u = rng_hyb.normal(size=(2, 2, 3, lats.size, lons.size))
    hyb_v = rng_hyb.normal(size=(2, 2, 3, lats.size, lons.size))
    sp_multi = 99000.0 + 1500.0 * rng_hyb.normal(size=(2, 2, lats.size, lons.size))
    sp_da_multi = xr.DataArray(
        sp_multi,
        dims=("time", "member", "lat", "lon"),
        coords={"time": [0, 1], "member": [0, 1], "lat": lats, "lon": lons},
    )
    ds_hyb_multi = xr.Dataset(
        {
            "u": xr.DataArray(
                hyb_u,
                dims=("time", "member", "hybrid", "lat", "lon"),
                coords={
                    "time": [0, 1],
                    "member": [0, 1],
                    "hybrid": [1, 2, 3],
                    "lat": lats,
                    "lon": lons,
                },
            ),
            "v": xr.DataArray(
                hyb_v,
                dims=("time", "member", "hybrid", "lat", "lon"),
                coords={
                    "time": [0, 1],
                    "member": [0, 1],
                    "hybrid": [1, 2, 3],
                    "lat": lats,
                    "lon": lons,
                },
            ),
        }
    )
    ds_hyb_out = interpolate_3d_points(
        ds_hyb_multi,
        qlat_1d,
        qlon_1d,
        np.full(qlat_1d.shape, 75000.0),
        source_grid=grid,
        ak=ak_hyb,
        bk=bk_hyb,
        sp=sp_da_multi,
        method="laitlif",
    )
    assert ds_hyb_out["u"].dims == ("time", "member", "points")
    assert ds_hyb_out["u"].shape == (2, 2, qlat_1d.size)
    ref_hyb_u = interpolate_3d_points(
        ds_hyb_multi["u"],
        qlat_1d,
        qlon_1d,
        np.full(qlat_1d.shape, 75000.0),
        source_grid=grid,
        ak=ak_hyb,
        bk=bk_hyb,
        sp=sp_da_multi,
        method="laitlif",
    )
    np.testing.assert_allclose(
        ds_hyb_out["u"].values, ref_hyb_u.values, rtol=1.0e-13, atol=1.0e-12
    )
    ds_hyb_out_np_sp = interpolate_3d_points(
        ds_hyb_multi,
        qlat_1d,
        qlon_1d,
        np.full(qlat_1d.shape, 75000.0),
        source_grid=grid,
        ak=ak_hyb,
        bk=bk_hyb,
        sp=sp_multi,
        method="laitlif",
    )
    np.testing.assert_allclose(
        ds_hyb_out_np_sp["u"].values, ref_hyb_u.values, rtol=1.0e-13, atol=1.0e-12
    )


def test_sample_trajectories_4d_dict_chunks() -> None:
    grid = regular_latlon_grid(lat_step=15.0, lon_step=15.0)
    lats = np.asarray(grid.latitudes, dtype=np.float64)
    lons = np.asarray(grid.longitudes, dtype=np.float64)
    levels = np.array([200.0, 500.0, 850.0], dtype=np.float64)
    times = np.array([0, 1, 2], dtype=np.int64)

    rng = np.random.default_rng(2026)
    arr_t = rng.normal(size=(times.size, levels.size, lats.size, lons.size))
    arr_q = rng.normal(size=(times.size, levels.size, lats.size, lons.size))

    da = xr.DataArray(
        arr_t,
        dims=("time", "level", "lat", "lon"),
        coords={"time": times, "level": levels, "lat": lats, "lon": lons},
        name="t",
    )
    ds = xr.Dataset(
        {
            "t": da,
            "q": xr.DataArray(
                arr_q,
                dims=("time", "level", "lat", "lon"),
                coords={"time": times, "level": levels, "lat": lats, "lon": lons},
            ),
        }
    )

    q_lat = np.array(
        [[10.0, -5.0, 20.0], [-20.0, 15.0, 5.0]], dtype=np.float64
    )  # (n_traj=2, n_time=3)
    q_lon = np.array([[30.0, 120.0, 210.0], [45.0, 165.0, 300.0]], dtype=np.float64)
    q_lev = np.array([[300.0, 550.0, 750.0], [250.0, 600.0, 800.0]], dtype=np.float64)

    ref_da = sample_trajectories(
        da, q_lat, q_lon, q_lev, source_grid=grid, method="laitlif", chunks=None
    )
    ref_ds = sample_trajectories(
        ds, q_lat, q_lon, q_lev, source_grid=grid, method="laitlif", chunks=None
    )

    for chunks_arg in ({"time": 1}, {"time": 1, "lat": 2}):
        out_da = sample_trajectories(
            da,
            q_lat,
            q_lon,
            q_lev,
            source_grid=grid,
            method="laitlif",
            chunks=chunks_arg,
        )
        np.testing.assert_allclose(
            out_da.values, ref_da.values, rtol=1.0e-13, atol=1.0e-12
        )

        out_ds = sample_trajectories(
            ds,
            q_lat,
            q_lon,
            q_lev,
            source_grid=grid,
            method="laitlif",
            chunks=chunks_arg,
        )
        for name in ("t", "q"):
            np.testing.assert_allclose(
                out_ds[name].values, ref_ds[name].values, rtol=1.0e-13, atol=1.0e-12
            )

    # Unknown dimension key and invalid chunk values on time_dim must fail fast
    for obj in (da, ds):
        with pytest.raises(ValueError, match="bad_dim"):
            sample_trajectories(
                obj,
                q_lat,
                q_lon,
                q_lev,
                source_grid=grid,
                method="laitlif",
                chunks={"bad_dim": 1},
            )
        for bad_chunks in ({"time": 0}, {"time": True}, True):
            with pytest.raises(ValueError):
                sample_trajectories(
                    obj,
                    q_lat,
                    q_lon,
                    q_lev,
                    source_grid=grid,
                    method="laitlif",
                    chunks=bad_chunks,
                )

    # Empty time axis (n_time == 0) must still validate chunks before early exit
    for obj in (da.isel(time=slice(0, 0)), ds.isel(time=slice(0, 0))):
        with pytest.raises(ValueError, match="bad_dim"):
            sample_trajectories(
                obj,
                q_lat[:, :0],
                q_lon[:, :0],
                q_lev[:, :0],
                source_grid=grid,
                method="laitlif",
                chunks={"bad_dim": 1},
            )

    # Non-standard time dimension name resolved via ref.dims[0]
    da_step = da.rename({"time": "step"})
    ref_step = sample_trajectories(
        da_step, q_lat, q_lon, q_lev, source_grid=grid, method="laitlif", chunks=None
    )
    out_step = sample_trajectories(
        da_step,
        q_lat,
        q_lon,
        q_lev,
        source_grid=grid,
        method="laitlif",
        chunks={"step": 1},
    )
    np.testing.assert_allclose(
        out_step.values, ref_step.values, rtol=1.0e-13, atol=1.0e-12
    )
