"""Tests for ECMWF MIR NablaFilter / Atlas fvm::Nabla spherical finite-volume operators."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from fullpos import (
    curvilinear_grid,
    grid_cell_areas,
    grid_latitudes,
    grid_longitudes,
    healpix_grid,
    healpix_reorder,
    lambert_conformal_grid,
    mercator_grid,
    nabla_curl,
    nabla_divergence,
    nabla_gradient,
    nabla_laplacian,
    polar_stereographic_grid,
    regular_latlon_grid,
    rotated_latlon_grid,
    unstructured_grid,
)
from fullpos.grids import (
    EARTH_RADIUS_ECMWF,
    classic_reduced_grid_from_pl,
    gaussian_latitudes,
    parse_grid,
)


def _y21_analytical(
    lat_rad: np.ndarray, lon_rad: np.ndarray, radius: float = 1.0
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Y_2^1 = sin(phi) cos(phi) cos(lambda) and exact spherical grad / laplacian."""
    sp = np.sin(lat_rad)
    cp = np.cos(lat_rad)
    sl = np.sin(lon_rad)
    cl = np.cos(lon_rad)
    f = sp * cp * cl
    df_dx = -(sp * sl) / radius
    df_dy = ((cp * cp - sp * sp) * cl) / radius
    lap = (-6.0 / (radius * radius)) * f
    return f, df_dx, df_dy, lap


def _y22_analytical(
    lat_rad: np.ndarray, lon_rad: np.ndarray, radius: float = 1.0
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Y_2^2 = cos^2(phi) cos(2 lambda) and exact spherical grad / laplacian."""
    sp = np.sin(lat_rad)
    cp = np.cos(lat_rad)
    s2l = np.sin(2.0 * lon_rad)
    c2l = np.cos(2.0 * lon_rad)
    f = (cp * cp) * c2l
    df_dx = (-2.0 * cp * s2l) / radius
    df_dy = (-2.0 * sp * cp * c2l) / radius
    lap = (-6.0 / (radius * radius)) * f
    return f, df_dx, df_dy, lap


def _rel_l2(
    actual: np.ndarray, expected: np.ndarray, weights: np.ndarray | None = None
) -> float:
    diff2 = (actual - expected) ** 2
    ref2 = expected**2
    if weights is None:
        return float(np.sqrt(np.sum(diff2) / max(float(np.sum(ref2)), 1.0e-30)))
    return float(
        np.sqrt(np.sum(weights * diff2) / max(float(np.sum(weights * ref2)), 1.0e-30))
    )


def _grid_latlon_rad(grid) -> tuple[np.ndarray, np.ndarray]:
    parsed = parse_grid(grid) if isinstance(grid, str) else grid
    if (
        hasattr(parsed, "is_reduced")
        and parsed.is_reduced
        and not hasattr(parsed, "nside")
        and not hasattr(parsed, "lats")
    ):
        lats_1d = np.deg2rad(gaussian_latitudes(parsed.nlat))
        assert parsed.pl is not None
        lat_parts = [
            np.full(int(n), float(la), dtype=np.float64)
            for la, n in zip(lats_1d, parsed.pl, strict=False)
        ]
        lon_parts = [
            np.arange(int(n), dtype=np.float64) * (2.0 * np.pi / int(n))
            for n in parsed.pl
        ]
        return np.concatenate(lat_parts), np.concatenate(lon_parts)
    if hasattr(parsed, "latlon_rad"):
        return parsed.latlon_rad()
    if hasattr(parsed, "latlon_and_rotation"):
        la, lo, _, _, _ = parsed.latlon_and_rotation()
        return np.deg2rad(la), np.deg2rad(lo)
    la_1d = np.deg2rad(grid_latitudes(parsed))
    lo_1d = np.deg2rad(grid_longitudes(parsed))
    return np.meshgrid(la_1d, lo_1d, indexing="ij")


def _icosphere_mesh(
    subdivisions: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generate a closed subdivided icosahedron `(lats_deg, lons_deg, triangles, dual_areas_sr)`."""
    phi = 0.5 * (1.0 + np.sqrt(5.0))
    verts = np.array(
        [
            [-1, phi, 0],
            [1, phi, 0],
            [-1, -phi, 0],
            [1, -phi, 0],
            [0, -1, phi],
            [0, 1, phi],
            [0, -1, -phi],
            [0, 1, -phi],
            [phi, 0, -1],
            [phi, 0, 1],
            [-phi, 0, -1],
            [-phi, 0, 1],
        ],
        dtype=np.float64,
    )
    verts /= np.linalg.norm(verts, axis=1, keepdims=True)
    faces = [
        (0, 11, 5),
        (0, 5, 1),
        (0, 1, 7),
        (0, 7, 10),
        (0, 10, 11),
        (1, 5, 9),
        (5, 11, 4),
        (11, 10, 2),
        (10, 7, 6),
        (7, 1, 8),
        (3, 9, 4),
        (3, 4, 2),
        (3, 2, 6),
        (3, 6, 8),
        (3, 8, 9),
        (4, 9, 5),
        (2, 4, 11),
        (6, 2, 10),
        (8, 6, 7),
        (9, 8, 1),
    ]
    v_list = [v.copy() for v in verts]
    for _ in range(subdivisions):
        mid_cache: dict[tuple[int, int], int] = {}

        def midpoint(
            a: int,
            b: int,
            *,
            _mid_cache: dict[tuple[int, int], int] = mid_cache,
        ) -> int:
            key = (a, b) if a < b else (b, a)
            if key in _mid_cache:
                return _mid_cache[key]
            m = v_list[a] + v_list[b]
            m /= np.linalg.norm(m)
            idx = len(v_list)
            v_list.append(m)
            _mid_cache[key] = idx
            return idx

        new_faces = []
        for a, b, c in faces:
            ab = midpoint(a, b)
            bc = midpoint(b, c)
            ca = midpoint(c, a)
            new_faces.extend([(a, ab, ca), (b, bc, ab), (c, ca, bc), (ab, bc, ca)])
        faces = new_faces

    xyz = np.asarray(v_list, dtype=np.float64)
    tris = np.asarray(faces, dtype=np.uint32)
    lats_deg = np.rad2deg(np.arcsin(np.clip(xyz[:, 2], -1.0, 1.0)))
    lons_deg = np.rad2deg(np.arctan2(xyz[:, 1], xyz[:, 0]) % (2.0 * np.pi))

    # Exact median-dual spherical areas per vertex (matching Rust FVM)
    areas = np.zeros(xyz.shape[0], dtype=np.float64)
    for tri in tris:
        p = xyz[tri]
        c = p.sum(axis=0)
        c /= np.linalg.norm(c)
        mids = [p[0] + p[1], p[1] + p[2], p[2] + p[0]]
        mids = [m / np.linalg.norm(m) for m in mids]
        for a in range(3):
            pa = p[a]
            m_next = mids[a]
            m_prev = mids[(a + 2) % 3]
            for x, y, z in ((pa, m_next, c), (pa, c, m_prev)):
                num = abs(float(np.dot(x, np.cross(y, z))))
                den = 1.0 + float(np.dot(x, y) + np.dot(y, z) + np.dot(z, x))
                areas[tri[a]] += 2.0 * np.arctan2(num, max(den, 1.0e-30))
    return lats_deg, lons_deg, tris, areas


def _fibonacci_sphere(n: int) -> tuple[np.ndarray, np.ndarray]:
    golden = np.pi * (3.0 - np.sqrt(5.0))
    idx = np.arange(n, dtype=np.float64)
    z = 1.0 - 2.0 * (idx + 0.5) / n
    lats_deg = np.rad2deg(np.arcsin(np.clip(z, -1.0, 1.0)))
    lons_deg = np.rad2deg((idx * golden) % (2.0 * np.pi))
    return lats_deg, lons_deg


def _synthetic_orca_curvilinear(ny: int, nx: int):
    """Smooth global periodic + Arctic-warped curvilinear quad mesh."""
    lat_1d = np.linspace(-78.0, 86.0, ny, dtype=np.float64)
    lon_1d = np.linspace(0.0, 360.0, nx, endpoint=False, dtype=np.float64)
    la2d, lo2d = np.meshgrid(lat_1d, lon_1d, indexing="ij")
    # Smooth Arctic curvilinear warp (non-orthogonal quads, strictly monotonic)
    arctic = np.clip((la2d - 40.0) / 50.0, 0.0, 1.0) ** 2
    lo_warped = lo2d + 2.5 * arctic * np.sin(np.deg2rad(2.0 * lo2d))
    la_warped = np.clip(
        la2d + 0.8 * arctic * np.cos(np.deg2rad(2.0 * lo2d)), -85.0, 88.5
    )
    return curvilinear_grid(
        la_warped, lo_warped, periodic_x=True, tripolar_north=False, name="orca_test"
    )


def test_pep562_lazy_import_operators() -> None:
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
    {"numpy", "xarray", "pandas", "gribx", "fullpos.operators", "fullpos._fullpos_rs"}
    & set(sys.modules)
)
assert not blocked, f"unexpected eager imports: {blocked}"
for sym in ("nabla_gradient", "nabla_divergence", "nabla_curl", "nabla_laplacian"):
    assert sym in fullpos.__all__
assert "operators" in fullpos._LAZY_SUBMODULES
assert fullpos.nabla_gradient is fullpos.operators.nabla_gradient
assert fullpos.nabla_divergence is fullpos.operators.nabla_divergence
assert fullpos.nabla_curl is fullpos.operators.nabla_curl
assert fullpos.nabla_laplacian is fullpos.operators.nabla_laplacian
"""
    proc = subprocess.run(
        [sys.executable, "-B", "-c", code],
        capture_output=True,
        text=True,
        timeout=20,
        check=False,
        env=env,
    )
    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"


@pytest.mark.parametrize(
    "grids",
    [
        ["F16", "F32", "F64"],
        ["O16", "O32", "O64"],
        ["LL10.0", "LL5.0", "LL2.5"],
        ["H8", "H16", "H32"],
    ],
)
def test_analytical_spherical_harmonics_o_h2_convergence_and_conservation(
    grids: list[str],
) -> None:
    grad_errs: list[float] = []
    div_errs: list[float] = []
    curl_errs: list[float] = []
    lap_errs: list[float] = []

    for gname in grids:
        lat, lon = _grid_latlon_rad(gname)
        f, gx_ref, gy_ref, lap_ref = _y21_analytical(lat, lon, radius=1.0)
        areas = grid_cell_areas(gname).reshape(f.shape)

        gx, gy = nabla_gradient(f, grid=gname, radius=1.0)
        lap = nabla_laplacian(f, grid=gname, radius=1.0)
        # Pure divergent potential flow v = grad(Y_2^1): div(v) = lap(Y_2^1), curl(v) = 0
        div = nabla_divergence(gx_ref, gy_ref, grid=gname, radius=1.0)
        curl = nabla_curl(gx_ref, gy_ref, grid=gname, radius=1.0)

        assert gx.shape == f.shape and gy.shape == f.shape
        assert div.shape == f.shape and curl.shape == f.shape and lap.shape == f.shape

        # Global conservation (on F, O, LL matches grid_cell_areas to ~1e-13; on H geodesic area is O(h^4) from uniform)
        tol = 1.0e-12 if not gname.startswith("H") else 5.0e-4
        assert abs(float(np.sum(areas * div))) < tol
        assert abs(float(np.sum(areas * curl))) < tol
        assert abs(float(np.sum(areas * lap))) < tol

        grad_errs.append(max(_rel_l2(gx, gx_ref, areas), _rel_l2(gy, gy_ref, areas)))
        div_errs.append(_rel_l2(div, lap_ref, areas))
        lap_errs.append(_rel_l2(lap, lap_ref, areas))
        curl_errs.append(float(np.sqrt(np.sum(areas * curl**2) / (4.0 * np.pi))))

        # Constant scalar field -> exact zero
        const_f = np.full_like(f, 288.15)
        cgx, cgy = nabla_gradient(const_f, grid=gname, radius=EARTH_RADIUS_ECMWF)
        clap = nabla_laplacian(const_f, grid=gname, radius=EARTH_RADIUS_ECMWF)
        assert float(np.max(np.abs(cgx))) < 1.0e-15
        assert float(np.max(np.abs(cgy))) < 1.0e-15
        assert float(np.max(np.abs(clap))) < 1.0e-15

    # Verify O(h^2) convergence (~4x reduction per 2x mesh refinement)
    for label, errs in (("grad", grad_errs), ("div", div_errs), ("lap", lap_errs)):
        r01 = errs[0] / errs[1]
        r12 = errs[1] / errs[2]
        assert r01 > 3.1, f"{grids} {label} O(h^2) ratio01={r01:.2f} errs={errs}"
        assert r12 > 3.4, f"{grids} {label} O(h^2) ratio12={r12:.2f} errs={errs}"
    # Pure potential flow curl vanishes with refinement
    curl_factor = 5.5 if grids[0].startswith("H") else 8.0
    assert curl_errs[2] < curl_errs[0] / curl_factor


def test_classic_reduced_gaussian_and_healpix_nested_parity() -> None:
    # Classic reduced Gaussian N16 with non-octahedral pl table
    pl_half = [18, 24, 30, 36, 40, 44, 48, 52, 56, 60, 64, 64, 64, 64, 64, 64]
    pl = pl_half + pl_half[::-1]
    n16 = classic_reduced_grid_from_pl(16, pl)
    lat, lon = _grid_latlon_rad(n16)
    f, gx_ref, gy_ref, lap_ref = _y22_analytical(lat, lon, radius=EARTH_RADIUS_ECMWF)
    areas = grid_cell_areas(n16)

    gx, gy = nabla_gradient(f, grid=n16)
    div = nabla_divergence(gx_ref, gy_ref, grid=n16)
    curl = nabla_curl(gx_ref, gy_ref, grid=n16)
    lap = nabla_laplacian(f, grid=n16)

    assert _rel_l2(gx, gx_ref, areas) < 2.5e-2
    assert _rel_l2(gy, gy_ref, areas) < 2.5e-2
    assert _rel_l2(div, lap_ref, areas) < 2.5e-2
    assert _rel_l2(lap, lap_ref, areas) < 2.5e-2
    assert abs(float(np.sum(areas * div))) < 1.0e-12 / EARTH_RADIUS_ECMWF
    assert abs(float(np.sum(areas * lap))) < 1.0e-12 / (EARTH_RADIUS_ECMWF**2)
    assert (
        float(np.sqrt(np.sum(areas * curl**2) / (4.0 * np.pi)))
        < 2.0e-2 / EARTH_RADIUS_ECMWF
    )

    # HEALPix Ring vs Nested bit-level mathematical equivalence
    h_ring = healpix_grid(16, order="ring")
    h_nest = healpix_grid(16, order="nested")
    la_r, lo_r = h_ring.latlon_rad()
    f_r, u_r, v_r, _ = _y21_analytical(la_r, lo_r, radius=1.0)
    f_n = healpix_reorder(f_r, nside=16, from_order="ring", to_order="nested")
    u_n = healpix_reorder(u_r, nside=16, from_order="ring", to_order="nested")
    v_n = healpix_reorder(v_r, nside=16, from_order="ring", to_order="nested")

    gxr, gyr = nabla_gradient(f_r, grid=h_ring, radius=1.0)
    gxn, gyn = nabla_gradient(f_n, grid=h_nest, radius=1.0)
    div_r = nabla_divergence(u_r, v_r, grid=h_ring, radius=1.0)
    div_n = nabla_divergence(u_n, v_n, grid=h_nest, radius=1.0)
    curl_r = nabla_curl(u_r, v_r, grid=h_ring, radius=1.0)
    curl_n = nabla_curl(u_n, v_n, grid=h_nest, radius=1.0)
    lap_r = nabla_laplacian(f_r, grid=h_ring, radius=1.0)
    lap_n = nabla_laplacian(f_n, grid=h_nest, radius=1.0)

    np.testing.assert_allclose(
        healpix_reorder(gxr, nside=16, from_order="ring", to_order="nested"),
        gxn,
        atol=1.0e-13,
    )
    np.testing.assert_allclose(
        healpix_reorder(gyr, nside=16, from_order="ring", to_order="nested"),
        gyn,
        atol=1.0e-13,
    )
    np.testing.assert_allclose(
        healpix_reorder(div_r, nside=16, from_order="ring", to_order="nested"),
        div_n,
        atol=1.0e-13,
    )
    np.testing.assert_allclose(
        healpix_reorder(curl_r, nside=16, from_order="ring", to_order="nested"),
        curl_n,
        atol=1.0e-13,
    )
    np.testing.assert_allclose(
        healpix_reorder(lap_r, nside=16, from_order="ring", to_order="nested"),
        lap_n,
        atol=1.0e-13,
    )


@pytest.mark.parametrize("grid_spec", ["F32", "O32", "LL5.0", "H16"])
def test_solid_body_rotation_all_global_grids(grid_spec: str) -> None:
    lat, lon = _grid_latlon_rad(grid_spec)
    u = np.cos(lat)
    v = np.zeros_like(lat)
    zeta_ref = 2.0 * np.sin(lat) / EARTH_RADIUS_ECMWF

    div = nabla_divergence(u, v, grid=grid_spec)
    curl = nabla_curl(u, v, grid=grid_spec)
    areas = grid_cell_areas(grid_spec).reshape(lat.shape)

    assert _rel_l2(curl, zeta_ref, areas) < 1.5e-2
    if not grid_spec.startswith("H"):
        assert float(np.max(np.abs(div))) < 1.0e-16
    else:
        assert (
            float(np.sqrt(np.sum(areas * div**2) / (4.0 * np.pi)))
            < 2.0e-2 / EARTH_RADIUS_ECMWF
        )


def test_regular_ll_variants_include_poles_ascending_and_regional() -> None:
    # Include exact +/-90 deg poles
    g_poles = regular_latlon_grid(resolution=5.0, include_poles=True)
    lat, lon = _grid_latlon_rad(g_poles)
    f, gx_ref, gy_ref, lap_ref = _y21_analytical(lat, lon, radius=1.0)
    areas = grid_cell_areas(g_poles).reshape(f.shape)
    gx, gy = nabla_gradient(f, grid=g_poles, radius=1.0)
    div = nabla_divergence(gx_ref, gy_ref, grid=g_poles, radius=1.0)
    lap = nabla_laplacian(f, grid=g_poles, radius=1.0)
    assert np.all(np.isfinite(gx)) and np.all(np.isfinite(gy))
    assert np.all(np.isfinite(div)) and np.all(np.isfinite(lap))
    assert _rel_l2(gx, gx_ref, areas) < 1.5e-2
    assert _rel_l2(gy, gy_ref, areas) < 1.5e-2
    assert _rel_l2(lap, lap_ref, areas) < 1.5e-2
    assert abs(float(np.sum(areas * div))) < 1.0e-12
    assert abs(float(np.sum(areas * lap))) < 1.0e-12

    # Ascending latitudes and descending longitudes
    g_asc = regular_latlon_grid(
        latitudes=np.linspace(-87.5, 87.5, 36),
        longitudes=np.linspace(355.0, 0.0, 72),
    )
    la_a, lo_a = _grid_latlon_rad(g_asc)
    fa, gxa_ref, gya_ref, lapa_ref = _y21_analytical(la_a, lo_a, radius=1.0)
    gxa, gya = nabla_gradient(fa, grid=g_asc, radius=1.0)
    lapa = nabla_laplacian(fa, grid=g_asc, radius=1.0)
    assert _rel_l2(gxa, gxa_ref) < 2.0e-2
    assert _rel_l2(gya, gya_ref) < 2.0e-2
    assert _rel_l2(lapa, lapa_ref) < 2.0e-2

    # Regional non-polar LL box: poles_missing_values=True must not mask non-polar rows
    g_reg = regular_latlon_grid(
        latitudes=np.linspace(50.0, 20.0, 31),
        longitudes=np.linspace(-20.0, 30.0, 51),
    )
    la_r, lo_r = _grid_latlon_rad(g_reg)
    fr, gxr_ref, gyr_ref, lapr_ref = _y21_analytical(la_r, lo_r, radius=1.0)
    gxr, gyr = nabla_gradient(fr, grid=g_reg, radius=1.0, poles_missing_values=True)
    divr = nabla_divergence(
        gxr_ref, gyr_ref, grid=g_reg, radius=1.0, poles_missing_values=True
    )
    lapr = nabla_laplacian(fr, grid=g_reg, radius=1.0, poles_missing_values=True)
    assert np.all(np.isfinite(gxr)) and np.all(np.isfinite(gyr))
    assert np.all(np.isfinite(divr)) and np.all(np.isfinite(lapr))
    assert _rel_l2(gxr[2:-2, 2:-2], gxr_ref[2:-2, 2:-2]) < 5.0e-3
    assert _rel_l2(gyr[2:-2, 2:-2], gyr_ref[2:-2, 2:-2]) < 5.0e-3
    assert _rel_l2(lapr[2:-2, 2:-2], lapr_ref[2:-2, 2:-2]) < 5.0e-3


def test_curvilinear_orca_and_tripolar_fold() -> None:
    errs_g: list[float] = []
    errs_l: list[float] = []
    for ny, nx in ((18, 36), (36, 72)):
        grid = _synthetic_orca_curvilinear(ny, nx)
        lat, lon = grid.latlon_rad()
        f, gx_ref, gy_ref, lap_ref = _y21_analytical(lat, lon, radius=1.0)
        gx, gy = nabla_gradient(f, grid=grid, radius=1.0)
        div = nabla_divergence(gx_ref, gy_ref, grid=grid, radius=1.0)
        curl = nabla_curl(gx_ref, gy_ref, grid=grid, radius=1.0)
        lap = nabla_laplacian(f, grid=grid, radius=1.0)

        assert np.all(np.isfinite(gx)) and np.all(np.isfinite(gy))
        assert (
            np.all(np.isfinite(div))
            and np.all(np.isfinite(curl))
            and np.all(np.isfinite(lap))
        )
        sl = (slice(2, -2), slice(None))
        errs_g.append(max(_rel_l2(gx[sl], gx_ref[sl]), _rel_l2(gy[sl], gy_ref[sl])))
        errs_l.append(_rel_l2(lap[sl], lap_ref[sl]))
        assert _rel_l2(div[sl], lap_ref[sl]) < 4.0e-2
        assert float(np.sqrt(np.mean(curl[sl] ** 2))) < 4.0e-2

    assert errs_g[0] / errs_g[1] > 3.2
    assert errs_l[0] / errs_l[1] > 3.2

    # Tripolar Arctic north fold (both even and odd nx, including collapsed pivot quad)
    for nx in (36, 37):
        lat_1d = np.linspace(-70.0, 86.0, 20, dtype=np.float64)
        lon_1d = np.linspace(0.0, 360.0, nx, endpoint=False, dtype=np.float64)
        la2d, lo2d = np.meshgrid(lat_1d, lon_1d, indexing="ij")
        g_tri = curvilinear_grid(la2d, lo2d, periodic_x=True, tripolar_north=True)
        lat_r, lon_r = g_tri.latlon_rad()
        f, gx_ref, gy_ref, _ = _y21_analytical(lat_r, lon_r, radius=1.0)
        gx, gy = nabla_gradient(f, grid=g_tri, radius=1.0)
        div = nabla_divergence(gx_ref, gy_ref, grid=g_tri, radius=1.0)
        curl = nabla_curl(gx_ref, gy_ref, grid=g_tri, radius=1.0)
        lap = nabla_laplacian(f, grid=g_tri, radius=1.0)
        assert np.all(np.isfinite(gx)) and np.all(np.isfinite(gy))
        assert (
            np.all(np.isfinite(div))
            and np.all(np.isfinite(curl))
            and np.all(np.isfinite(lap))
        )


def test_unstructured_mesh_and_point_cloud() -> None:
    # Closed subdivided icosahedron triangle mesh: O(h^2) convergence + exact conservation
    errs_g: list[float] = []
    errs_l: list[float] = []
    for subdiv in (2, 3):
        lats_deg, lons_deg, tris, areas = _icosphere_mesh(subdiv)
        ug = unstructured_grid(lats_deg, lons_deg, triangles=tris, name=f"ico_{subdiv}")
        lat, lon = ug.latlon_rad()
        f, gx_ref, gy_ref, lap_ref = _y21_analytical(lat, lon, radius=1.0)

        gx, gy = nabla_gradient(f, grid=ug, radius=1.0)
        div = nabla_divergence(gx_ref, gy_ref, grid=ug, radius=1.0)
        curl = nabla_curl(gx_ref, gy_ref, grid=ug, radius=1.0)
        lap = nabla_laplacian(f, grid=ug, radius=1.0)

        # Closed spherical triangle mesh conserves div, curl, lap to machine precision
        assert abs(float(np.sum(areas * div))) < 1.0e-12
        assert abs(float(np.sum(areas * curl))) < 1.0e-12
        assert abs(float(np.sum(areas * lap))) < 1.0e-12

        errs_g.append(max(_rel_l2(gx, gx_ref, areas), _rel_l2(gy, gy_ref, areas)))
        errs_l.append(_rel_l2(lap, lap_ref, areas))
        div_tol = 8.0e-2 if subdiv == 2 else 2.5e-2
        assert _rel_l2(div, lap_ref, areas) < div_tol
        assert float(np.sqrt(np.sum(areas * curl**2) / (4.0 * np.pi))) < 3.0e-2

    assert errs_g[0] / errs_g[1] > 3.2
    # Unrelaxed midpoint-subdivided icosahedron has O(1) seam-angle asymmetry
    # along the 30 original edges, yielding ~2.3-2.5x per 2x refinement for
    # compact conservative P1 CVFEM while cutting absolute error ~3x with 1e-12 conservation.
    assert errs_l[0] / errs_l[1] > 2.2
    assert errs_l[1] < 2.5e-2

    # Smooth unstructured quad mesh (`quads=`): full O(h^2) convergence on grad, div, and Q1 CVFEM lap
    q_errs_g: list[float] = []
    q_errs_d: list[float] = []
    q_errs_l: list[float] = []
    for nlat, nlon in ((17, 32), (33, 64)):
        lat_1d = np.linspace(-60.0, 60.0, nlat, dtype=np.float64)
        lon_1d = np.linspace(0.0, 360.0, nlon, endpoint=False, dtype=np.float64)
        la2d, lo2d = np.meshgrid(lat_1d, lon_1d, indexing="ij")
        quads = np.empty(((nlat - 1) * nlon, 4), dtype=np.uint32)
        qidx = 0
        for r in range(nlat - 1):
            for c in range(nlon):
                c1 = (c + 1) % nlon
                quads[qidx, 0] = r * nlon + c
                quads[qidx, 1] = r * nlon + c1
                quads[qidx, 2] = (r + 1) * nlon + c1
                quads[qidx, 3] = (r + 1) * nlon + c
                qidx += 1
        ug_q = unstructured_grid(
            la2d.reshape(-1), lo2d.reshape(-1), quads=quads, name=f"quad_{nlat}x{nlon}"
        )
        la_r, lo_r = ug_q.latlon_rad()
        f_q, gx_q_ref, gy_q_ref, lap_q_ref = _y21_analytical(la_r, lo_r, radius=1.0)
        gx_q, gy_q = nabla_gradient(f_q, grid=ug_q, radius=1.0)
        div_q = nabla_divergence(gx_q_ref, gy_q_ref, grid=ug_q, radius=1.0)
        lap_q = nabla_laplacian(f_q, grid=ug_q, radius=1.0)
        interior = np.abs(la2d.reshape(-1)) < 48.0
        q_errs_g.append(
            max(
                _rel_l2(gx_q[interior], gx_q_ref[interior]),
                _rel_l2(gy_q[interior], gy_q_ref[interior]),
            )
        )
        q_errs_d.append(_rel_l2(div_q[interior], lap_q_ref[interior]))
        q_errs_l.append(_rel_l2(lap_q[interior], lap_q_ref[interior]))
    assert q_errs_g[0] / q_errs_g[1] > 3.5
    assert q_errs_d[0] / q_errs_d[1] > 3.5
    assert q_errs_l[0] / q_errs_l[1] > 3.5

    # Mixed CSR (triangles + quads) unstructured mesh:
    # 1) CSR encoding matches explicit `triangles=` bit-for-bit and reaches <2.5% at subdiv=3
    lats_deg, lons_deg, tris, _ = _icosphere_mesh(3)
    offsets = np.arange(0, 3 * tris.shape[0] + 1, 3, dtype=np.uint32)
    ug_tri = unstructured_grid(lats_deg, lons_deg, triangles=tris)
    ug_csr = unstructured_grid(
        lats_deg, lons_deg, cell_offsets=offsets, cell_vertices=tris.reshape(-1)
    )
    lat_c, lon_c = ug_csr.latlon_rad()
    f_c, gx_c_ref, gy_c_ref, _ = _y21_analytical(lat_c, lon_c, radius=1.0)
    gxt, gyt = nabla_gradient(f_c, grid=ug_tri, radius=1.0)
    gxc, gyc = nabla_gradient(f_c, grid=ug_csr, radius=1.0)
    np.testing.assert_array_equal(gxc, gxt)
    np.testing.assert_array_equal(gyc, gyt)
    assert _rel_l2(gxc, gx_c_ref) < 2.5e-2 and _rel_l2(gyc, gy_c_ref) < 2.5e-2

    # 2) Genuine mixed triangles + quads CSR mesh (split alternating quads into 2 triangles)
    mixed_offsets = [0]
    mixed_verts: list[int] = []
    for i, q in enumerate(quads):
        v0, v1, v2, v3 = (int(q[0]), int(q[1]), int(q[2]), int(q[3]))
        if i % 2 == 0:
            mixed_verts.extend([v0, v1, v2, v0, v2, v3])
            mixed_offsets.append(len(mixed_verts) - 3)
            mixed_offsets.append(len(mixed_verts))
        else:
            mixed_verts.extend([v0, v1, v2, v3])
            mixed_offsets.append(len(mixed_verts))
    ug_mix = unstructured_grid(
        la2d.reshape(-1),
        lo2d.reshape(-1),
        cell_offsets=np.asarray(mixed_offsets, dtype=np.uint32),
        cell_vertices=np.asarray(mixed_verts, dtype=np.uint32),
    )
    gx_m, gy_m = nabla_gradient(f_q, grid=ug_mix, radius=1.0)
    lap_m = nabla_laplacian(f_q, grid=ug_mix, radius=1.0)
    assert _rel_l2(gx_m[interior], gx_q_ref[interior]) < 2.5e-2
    assert _rel_l2(gy_m[interior], gy_q_ref[interior]) < 2.5e-2
    assert _rel_l2(lap_m[interior], lap_q_ref[interior]) < 2.5e-2

    # Connectivity-free unstructured point cloud (Fibonacci sphere, geodesic WLS)
    pc_errs_g: list[float] = []
    pc_errs_d: list[float] = []
    pc_errs_l: list[float] = []
    for n_pts in (400, 1600):
        la_d, lo_d = _fibonacci_sphere(n_pts)
        ug_pc = unstructured_grid(la_d, lo_d, name=f"fib_{n_pts}")
        la_r, lo_r = ug_pc.latlon_rad()
        f, gx_ref, gy_ref, lap_ref = _y21_analytical(la_r, lo_r, radius=1.0)
        gx, gy = nabla_gradient(f, grid=ug_pc, radius=1.0)
        div = nabla_divergence(gx_ref, gy_ref, grid=ug_pc, radius=1.0)
        curl = nabla_curl(gx_ref, gy_ref, grid=ug_pc, radius=1.0)
        lap = nabla_laplacian(f, grid=ug_pc, radius=1.0)

        pc_errs_g.append(max(_rel_l2(gx, gx_ref), _rel_l2(gy, gy_ref)))
        pc_errs_d.append(_rel_l2(div, lap_ref))
        pc_errs_l.append(_rel_l2(lap, lap_ref))
        div_tol = 7.0e-2 if n_pts == 400 else 2.5e-2
        assert pc_errs_d[-1] < div_tol
        assert float(np.sqrt(np.mean(curl**2))) < 3.0e-2

        # Solid-body rotation on connectivity-free sphere
        u_sb = np.cos(la_r)
        v_sb = np.zeros_like(la_r)
        assert (
            float(
                np.sqrt(
                    np.mean(nabla_divergence(u_sb, v_sb, grid=ug_pc, radius=1.0) ** 2)
                )
            )
            < 3.0e-2
        )
        assert (
            _rel_l2(nabla_curl(u_sb, v_sb, grid=ug_pc, radius=1.0), 2.0 * np.sin(la_r))
            < 3.0e-2
        )

    assert pc_errs_g[0] / pc_errs_g[1] > 3.0
    assert pc_errs_d[0] / pc_errs_d[1] > 3.0
    assert pc_errs_l[0] / pc_errs_l[1] > 2.5


def test_projected_grids_analytical_and_xarray_crs() -> None:
    xr = pytest.importorskip("xarray")

    proj_grids = [
        lambert_conformal_grid(
            nx=41, ny=33, dx=50_000.0, dy=50_000.0, lat1=35.0, lat2=55.0, lon0=10.0
        ),
        rotated_latlon_grid(
            nx=41, ny=33, dlat=0.5, dlon=0.5, south_pole_lat=-35.0, south_pole_lon=15.0
        ),
        mercator_grid(nx=35, ny=25, dx=60_000.0, dy=60_000.0, lat_ts=20.0, lon0=120.0),
        polar_stereographic_grid(
            nx=33, ny=33, dx=50_000.0, dy=50_000.0, north_pole=True, lon0=0.0
        ),
    ]

    for pg in proj_grids:
        lat_deg, lon_deg, _, _, _ = pg.latlon_and_rotation()
        lat_r = np.deg2rad(lat_deg)
        lon_r = np.deg2rad(lon_deg)
        f, gx_ref, gy_ref, lap_ref = _y21_analytical(
            lat_r, lon_r, radius=EARTH_RADIUS_ECMWF
        )

        gx, gy = nabla_gradient(f, grid=pg)
        div = nabla_divergence(gx_ref, gy_ref, grid=pg)
        curl = nabla_curl(gx_ref, gy_ref, grid=pg)
        lap = nabla_laplacian(f, grid=pg)

        sl = (slice(2, -2), slice(2, -2))
        assert np.all(np.isfinite(gx)) and np.all(np.isfinite(gy))
        assert (
            np.all(np.isfinite(div))
            and np.all(np.isfinite(curl))
            and np.all(np.isfinite(lap))
        )
        assert _rel_l2(gx[sl], gx_ref[sl]) < 1.5e-2
        assert _rel_l2(gy[sl], gy_ref[sl]) < 1.5e-2
        assert _rel_l2(div[sl], lap_ref[sl]) < 2.0e-2
        assert _rel_l2(lap[sl], lap_ref[sl]) < 2.0e-2
        assert float(np.sqrt(np.mean(curl[sl] ** 2))) < 2.0e-2 / EARTH_RADIUS_ECMWF

    # xarray DataArray CF-1.8 CRS preservation on Lambert Conformal ProjectedGrid
    lcc = proj_grids[0]
    lat_deg, lon_deg, _, _, _ = lcc.latlon_and_rotation()
    f, _, _, _ = _y21_analytical(np.deg2rad(lat_deg), np.deg2rad(lon_deg))
    crs_coord = (
        (),
        np.int32(0),
        {"grid_mapping_name": "lambert_conformal_conic", "crs_wkt": 'PROJCRS["LCC"]'},
    )
    da = xr.DataArray(
        f,
        dims=("y", "x"),
        coords={
            "y": lcc.y_values(),
            "x": lcc.x_values(),
            "latitude": (("y", "x"), lat_deg),
            "longitude": (("y", "x"), lon_deg),
            "crs": crs_coord,
        },
        attrs={"grid_mapping": "crs", "units": "K"},
        name="t2m",
    )
    da_dx, da_dy = nabla_gradient(da, grid=lcc)
    da_lap = nabla_laplacian(da, grid=lcc)
    for out_da in (da_dx, da_dy, da_lap):
        assert out_da.dims == ("y", "x")
        assert "crs" in out_da.coords
        assert (
            out_da.coords["crs"].attrs["grid_mapping_name"] == "lambert_conformal_conic"
        )
        assert out_da.attrs["grid_mapping"] == "crs"
        assert "history" in out_da.attrs
        assert "nabla_" in out_da.attrs["history"]


@pytest.mark.parametrize("grid_spec", ["F16", "O16", "LL10.0", "H8"])
def test_masking_and_nan_zero_bleed_across_coastlines(grid_spec: str) -> None:
    lat, lon = _grid_latlon_rad(grid_spec)
    f, u_ref, v_ref, _ = _y21_analytical(lat, lon, radius=1.0)
    # Create a continental land mask (False = land, True = ocean)
    ocean_mask = ~(
        (lat > np.deg2rad(-15.0))
        & (lat < np.deg2rad(35.0))
        & (lon > np.deg2rad(20.0))
        & (lon < np.deg2rad(110.0))
    )
    assert not np.all(ocean_mask) and np.any(ocean_mask)

    f_poison_a = f.copy()
    f_poison_b = f.copy()
    f_poison_a[~ocean_mask] = 1.0e30
    f_poison_b[~ocean_mask] = np.nan

    u_poison_a = u_ref.copy()
    v_poison_a = v_ref.copy()
    u_poison_b = u_ref.copy()
    v_poison_b = v_ref.copy()
    u_poison_a[~ocean_mask] = -1.0e25
    v_poison_a[~ocean_mask] = 1.0e25
    u_poison_b[~ocean_mask] = np.nan
    v_poison_b[~ocean_mask] = np.nan

    gx_a, gy_a = nabla_gradient(f_poison_a, grid=grid_spec, mask=ocean_mask, radius=1.0)
    gx_b, gy_b = nabla_gradient(f_poison_b, grid=grid_spec, radius=1.0)
    div_a = nabla_divergence(
        u_poison_a, v_poison_a, grid=grid_spec, src_mask=ocean_mask, radius=1.0
    )
    div_b = nabla_divergence(u_poison_b, v_poison_b, grid=grid_spec, radius=1.0)
    curl_a = nabla_curl(
        u_poison_a, v_poison_a, grid=grid_spec, src_mask=ocean_mask, radius=1.0
    )
    curl_b = nabla_curl(u_poison_b, v_poison_b, grid=grid_spec, radius=1.0)
    lap_a = nabla_laplacian(f_poison_a, grid=grid_spec, mask=ocean_mask, radius=1.0)
    lap_b = nabla_laplacian(f_poison_b, grid=grid_spec, radius=1.0)

    # Zero land bleed: huge garbage under mask gives bit-identical result to NaN mask
    for arr_a, arr_b in (
        (gx_a, gx_b),
        (gy_a, gy_b),
        (div_a, div_b),
        (curl_a, curl_b),
        (lap_a, lap_b),
    ):
        assert np.all(np.isnan(arr_a[~ocean_mask]))
        assert np.all(np.isnan(arr_b[~ocean_mask]))
        assert np.all(np.isfinite(arr_a[ocean_mask]))
        np.testing.assert_array_equal(arr_a[ocean_mask], arr_b[ocean_mask])

    # Constant ocean field with NaN land -> 0 on ocean, NaN on land
    const_ocean = np.where(ocean_mask, 300.0, np.nan)
    cgx, cgy = nabla_gradient(const_ocean, grid=grid_spec, radius=1.0)
    clap = nabla_laplacian(const_ocean, grid=grid_spec, radius=1.0)
    assert float(np.max(np.abs(cgx[ocean_mask]))) < 1.0e-12
    assert float(np.max(np.abs(cgy[ocean_mask]))) < 1.0e-12
    assert float(np.max(np.abs(clap[ocean_mask]))) < 1.0e-11


@pytest.mark.parametrize("grid_spec", ["F16", "O16", "LL10.0", "H8", "HN8"])
def test_poles_missing_values_behavior(grid_spec: str) -> None:
    lat, lon = _grid_latlon_rad(grid_spec)
    f, u, v, _ = _y21_analytical(lat, lon, radius=1.0)

    gx_f, gy_f = nabla_gradient(
        f, grid=grid_spec, poles_missing_values=False, radius=1.0
    )
    gx_t, gy_t = nabla_gradient(
        f, grid=grid_spec, poles_missing_values=True, radius=1.0
    )
    div_f = nabla_divergence(
        u, v, grid=grid_spec, poles_missing_values=False, radius=1.0
    )
    div_t = nabla_divergence(
        u, v, grid=grid_spec, poles_missing_values=True, radius=1.0
    )
    curl_f = nabla_curl(u, v, grid=grid_spec, poles_missing_values=False, radius=1.0)
    curl_t = nabla_curl(u, v, grid=grid_spec, poles_missing_values=True, radius=1.0)
    lap_f = nabla_laplacian(f, grid=grid_spec, poles_missing_values=False, radius=1.0)
    lap_t = nabla_laplacian(f, grid=grid_spec, poles_missing_values=True, radius=1.0)

    for arr_f, arr_t in (
        (gx_f, gx_t),
        (gy_f, gy_t),
        (div_f, div_t),
        (curl_f, curl_t),
        (lap_f, lap_t),
    ):
        assert np.all(np.isfinite(arr_f))
        nan_mask = np.isnan(arr_t)
        assert np.any(nan_mask) and not np.all(nan_mask)
        # All non-polar outputs remain bit-for-bit identical
        np.testing.assert_array_equal(arr_f[~nan_mask], arr_t[~nan_mask])


def test_f32_f64_batch_and_custom_axis() -> None:
    lat, lon = _grid_latlon_rad("F16")
    f1, u1, v1, _ = _y21_analytical(lat, lon, radius=EARTH_RADIUS_ECMWF)
    f2, u2, v2, _ = _y22_analytical(lat, lon, radius=EARTH_RADIUS_ECMWF)

    batch_f64 = np.stack(
        [np.stack([f1, f2]), np.stack([2.0 * f1, -f2])], axis=0
    )  # (2, 2, 32, 64)
    batch_u64 = np.stack([np.stack([u1, u2]), np.stack([2.0 * u1, -u2])], axis=0)
    batch_v64 = np.stack([np.stack([v1, v2]), np.stack([2.0 * v1, -v2])], axis=0)

    gx64, gy64 = nabla_gradient(batch_f64, grid="F16")
    div64 = nabla_divergence(batch_u64, batch_v64, grid="F16")
    curl64 = nabla_curl(batch_u64, batch_v64, grid="F16")
    lap64 = nabla_laplacian(batch_f64, grid="F16")

    assert gx64.dtype == np.float64 and gx64.shape == batch_f64.shape
    assert (
        div64.dtype == np.float64
        and curl64.dtype == np.float64
        and lap64.dtype == np.float64
    )

    # Matches single-slice execution bit-for-bit
    s_gx, s_gy = nabla_gradient(f2, grid="F16")
    np.testing.assert_array_equal(gx64[0, 1], s_gx)
    np.testing.assert_array_equal(gy64[0, 1], s_gy)
    np.testing.assert_array_equal(lap64[1, 0], 2.0 * nabla_laplacian(f1, grid="F16"))

    # Native float32 precision preserved
    gx32, gy32 = nabla_gradient(batch_f64.astype(np.float32), grid="F16")
    div32 = nabla_divergence(
        batch_u64.astype(np.float32), batch_v64.astype(np.float32), grid="F16"
    )
    curl32 = nabla_curl(
        batch_u64.astype(np.float32), batch_v64.astype(np.float32), grid="F16"
    )
    lap32 = nabla_laplacian(batch_f64.astype(np.float32), grid="F16")
    assert gx32.dtype == np.float32 and gy32.dtype == np.float32
    assert (
        div32.dtype == np.float32
        and curl32.dtype == np.float32
        and lap32.dtype == np.float32
    )
    np.testing.assert_allclose(gx32, gx64, rtol=1.0e-5, atol=1.0e-11)
    np.testing.assert_allclose(div32, div64, rtol=1.0e-5, atol=1.0e-11)
    np.testing.assert_allclose(curl32, curl64, rtol=1.0e-5, atol=1.0e-11)
    np.testing.assert_allclose(lap32, lap64, rtol=1.0e-4, atol=1.0e-16)

    # Non-trailing horizontal axis `(lat, batch, lon)`
    trans = np.transpose(batch_f64[0], (1, 0, 2))  # (32, 2, 64)
    gx_ax, gy_ax = nabla_gradient(trans, grid="F16", axis=(0, 2))
    assert gx_ax.shape == trans.shape
    np.testing.assert_array_equal(np.transpose(gx_ax, (1, 0, 2)), gx64[0])
    np.testing.assert_array_equal(np.transpose(gy_ax, (1, 0, 2)), gy64[0])


def test_xarray_same_grid_crs_auto_infer_and_validation() -> None:
    xr = pytest.importorskip("xarray")

    g = parse_grid("F16")
    lat, lon = _grid_latlon_rad(g)
    f, u, v, _ = _y21_analytical(lat, lon, radius=EARTH_RADIUS_ECMWF)

    crs_var = (
        (),
        np.int32(0),
        {"grid_mapping_name": "latitude_longitude", "crs_wkt": 'GEOGCRS["WGS84"]'},
    )
    da = xr.DataArray(
        np.stack([f, 2.0 * f], axis=0),
        dims=("time", "latitude", "longitude"),
        coords={
            "time": np.array(["2025-01-01", "2025-01-02"], dtype="datetime64[D]"),
            "latitude": grid_latitudes(g),
            "longitude": grid_longitudes(g),
            "step": np.timedelta64(6, "h"),
            "crs": crs_var,
        },
        attrs={**g.to_grib_attrs(), "grid_mapping": "crs", "units": "K"},
        name="t",
    )
    da_u = xr.DataArray(
        np.stack([u, 2.0 * u], axis=0),
        dims=da.dims,
        coords=da.coords,
        attrs=da.attrs,
        name="u",
    )
    da_v = xr.DataArray(
        np.stack([v, 2.0 * v], axis=0),
        dims=da.dims,
        coords=da.coords,
        attrs=da.attrs,
        name="v",
    )

    # Auto-inferred from GRIB attrs (grid=None), preserves CF-1.8 CRS + coords + history
    dx, dy = nabla_gradient(da)
    div = nabla_divergence(da_u, da_v)
    curl = nabla_curl(da_u, da_v)
    lap = nabla_laplacian(da)

    for out in (dx, dy, div, curl, lap):
        assert out.dims == da.dims
        assert "crs" in out.coords
        assert out.coords["crs"].attrs["grid_mapping_name"] == "latitude_longitude"
        assert "step" in out.coords
        assert out.attrs["grid_mapping"] == "crs"
        assert out.attrs["GRIB_gridType"] == "regular_gg"
        assert "history" in out.attrs
    assert dx.name == "t_dx" and dy.name == "t_dy" and lap.name == "t"

    # keep_attrs=False still appends history and keeps coords
    lap_no_attrs = nabla_laplacian(da, keep_attrs=False)
    assert "grid_mapping" not in lap_no_attrs.attrs
    assert "history" in lap_no_attrs.attrs
    assert "crs" in lap_no_attrs.coords

    # Non-standard dim order preserved on output
    da_perm = da.transpose("latitude", "time", "longitude")
    lap_perm = nabla_laplacian(da_perm)
    assert lap_perm.dims == ("latitude", "time", "longitude")
    np.testing.assert_allclose(
        lap_perm.transpose(*da.dims).values, lap.values, atol=1.0e-18
    )

    # Validation checks
    with pytest.raises(ValueError, match="either grid or source_grid"):
        nabla_gradient(f, grid="F16", source_grid="F16")
    with pytest.raises(ValueError, match="either mask or src_mask"):
        nabla_laplacian(
            f,
            grid="F16",
            mask=np.ones_like(f, dtype=bool),
            src_mask=np.ones_like(f, dtype=bool),
        )
    with pytest.raises(ValueError, match="radius"):
        nabla_gradient(f, grid="F16", radius=0.0)
    with pytest.raises(ValueError, match="shape"):
        nabla_divergence(u, v[:2], grid="F16")
