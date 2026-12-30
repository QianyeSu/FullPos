"""Tests for OpenIFS / ALADIN LAM bi-periodic extension zone (E-zone, FPGELZ0 / Boyd / Davies)."""

from __future__ import annotations

import math
import os
import subprocess
import sys

import numpy as np
import pytest

from fullpos import (
    LamSpectralTransform,
    lam_crop_ci_domain,
    lam_derivatives,
    lam_extend_ezone,
    lam_fit,
    lam_next_fft_size,
    lam_spectral_filter,
    lam_synthesis,
    lam_uv_to_vordiv,
)


def _is_5_smooth_even(n: int) -> bool:
    if n < 2 or n % 2 != 0:
        return False
    for p in (2, 3, 5):
        while n % p == 0:
            n //= p
    return n == 1


def _nonperiodic_front_2d(
    ny: int,
    nx: int,
    dx: float = 2500.0,
    dy: float = 2500.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Smooth non-periodic 2D atmospheric front + linear ramp with analytical derivatives."""
    x = np.arange(nx, dtype=np.float64)
    y = np.arange(ny, dtype=np.float64)
    xx, yy = np.meshgrid(x, y)
    tx = (xx - 0.5 * nx) / (nx / 6.0)
    ty = (yy - 0.5 * ny) / (ny / 6.0)
    field = (
        285.0 + 4.0 * (xx / nx) - 3.0 * (yy / ny) + 2.5 * np.tanh(tx) * np.cos(0.4 * ty)
    )
    sech2 = 1.0 / (np.cosh(tx) ** 2)
    df_dx = (4.0 / nx + 2.5 * (sech2 / (nx / 6.0)) * np.cos(0.4 * ty)) / dx
    df_dy = (-3.0 / ny - 2.5 * np.tanh(tx) * np.sin(0.4 * ty) * (0.4 / (ny / 6.0))) / dy
    return field, df_dx, df_dy


def test_pep562_lazy_import_and_zero_xarray_on_numpy_path() -> None:
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    code = """
import sys
import fullpos

blocked = sorted(
    {"numpy", "xarray", "pandas", "gribx", "fullpos.lam_ezone", "fullpos._fullpos_rs"}
    & set(sys.modules)
)
assert not blocked, f"unexpected eager imports: {blocked}"
for sym in ("lam_extend_ezone", "lam_crop_ci_domain", "lam_next_fft_size"):
    assert sym in fullpos.__all__
    assert sym in fullpos.api.__all__
assert "lam_ezone" in fullpos._LAZY_SUBMODULES
assert fullpos.lam_extend_ezone is fullpos.spectral.lam_extend_ezone
assert fullpos.lam_crop_ci_domain is fullpos.spectral.lam_crop_ci_domain
assert fullpos.lam_next_fft_size is fullpos.spectral.lam_next_fft_size

import numpy as np
arr = np.linspace(0.0, 10.0, 16 * 20, dtype=np.float64).reshape(16, 20)
ext = fullpos.lam_extend_ezone(arr, e_width=8, method="boyd")
back = fullpos.lam_crop_ci_domain(ext, arr.shape)
assert np.array_equal(back, arr)
leaked = sorted({"xarray", "pandas"} & set(sys.modules))
assert not leaked, f"NumPy E-zone path eagerly imported: {leaked}"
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


def test_fft_smooth_dimensions_and_auto_sizing() -> None:
    assert lam_next_fft_size(0) == 0
    assert lam_next_fft_size(1) == 1
    assert lam_next_fft_size(2) == 2
    assert lam_next_fft_size(75) == 80
    assert lam_next_fft_size(564) == 576
    assert lam_next_fft_size(1127) == 1152

    for n in range(2, 260):
        m = lam_next_fft_size(n)
        assert m >= n and _is_5_smooth_even(m)
        for cand in range(n, m):
            assert not _is_5_smooth_even(cand)

    # Auto-chosen C+I+E total dims are even 2^a 3^b 5^c with e >= 11
    arr = np.ones((50, 64), dtype=np.float64)
    ext_auto = lam_extend_ezone(arr)
    assert ext_auto.shape == (64, 80)
    assert _is_5_smooth_even(ext_auto.shape[0]) and _is_5_smooth_even(ext_auto.shape[1])

    # Explicit e_width exact by default, rounded up when fft_friendly=True
    ext_exact = lam_extend_ezone(arr, e_width=(11, 13))
    assert ext_exact.shape == (61, 77)
    ext_smooth = lam_extend_ezone(arr, e_width=(11, 13), fft_friendly=True)
    assert ext_smooth.shape == (64, 80)

    # Explicit target_shape exact by default, rounded up when fft_friendly=True
    ext_tgt = lam_extend_ezone(arr, target_shape=(63, 79))
    assert ext_tgt.shape == (63, 79)
    ext_tgt_smooth = lam_extend_ezone(arr, target_shape=(63, 79), fft_friendly=True)
    assert ext_tgt_smooth.shape == (64, 80)


@pytest.mark.parametrize(
    "method",
    [
        "boyd",
        "boyd_tanh",
        "spline",
        "cosine",
        "davies",
        "hermite",
        "fpgelz0",
        "seam",
        "eseam",
    ],
)
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_exact_ci_and_constant_preservation_and_crop_roundtrip(
    method: str, dtype
) -> None:
    ny, nx = 24, 32
    rng = np.random.default_rng(42)
    batch = (101_325.0 + 15.0 * rng.standard_normal((3, ny, nx))).astype(dtype)

    ext = lam_extend_ezone(batch, e_width=(12, 16), method=method)
    assert ext.dtype == dtype
    assert ext.shape == (3, ny + 12, nx + 16)
    assert np.isfinite(ext).all()

    # Exact bit-for-bit C+I interior preservation (max_abs == 0.0)
    assert np.max(np.abs(ext[:, :ny, :nx] - batch)) == 0.0
    assert np.array_equal(ext[:, :ny, :nx], batch)

    # Exact inverse crop by ci_shape and by e_width
    cropped = lam_crop_ci_domain(ext, (ny, nx))
    assert cropped.dtype == dtype
    assert cropped.flags.c_contiguous
    assert np.array_equal(cropped, batch)

    cropped_ew = lam_crop_ci_domain(ext, e_width=(12, 16))
    assert np.array_equal(cropped_ew, batch)

    # Exact bit-for-bit constant preservation even with huge physical DC offset
    const_val = dtype(101_325.25)
    const_field = np.full((ny, nx), const_val, dtype=dtype)
    ext_const = lam_extend_ezone(const_field, e_width=12, method=method)
    assert np.array_equal(
        ext_const, np.full((ny + 12, nx + 12), const_val, dtype=dtype)
    )


@pytest.mark.parametrize(
    "method", ["boyd", "boyd_tanh", "spline", "cosine", "davies", "seam"]
)
def test_periodic_seam_c0_c1_smoothness_and_symmetry(method: str) -> None:
    ny, nx = 40, 48
    ey, ex = 16, 16
    field, _, _ = _nonperiodic_front_2d(ny, nx)
    ext = lam_extend_ezone(field, e_width=(ey, ex), method=method)
    ny_ext, nx_ext = ext.shape

    # Check C^0 continuity + 2nd-order one-sided C^1 slope matching across all 4 seams
    # (including across the E-zone corner [ny..ny_ext, nx..nx_ext]).
    wrap_jump_x = float(np.max(np.abs(ext[:ny, 0] - ext[:ny, nx - 1])))
    assert float(np.max(np.abs(ext[:, nx] - ext[:, nx - 1]))) < wrap_jump_x / 30.0
    assert float(np.max(np.abs(ext[:, 0] - ext[:, nx_ext - 1]))) < wrap_jump_x / 30.0

    # 2nd-order one-sided derivative from C+I side vs E-zone side at right X seam (index nx - 1)
    slope_in_r = 1.5 * ext[:, nx - 1] - 2.0 * ext[:, nx - 2] + 0.5 * ext[:, nx - 3]
    slope_out_r = -1.5 * ext[:, nx - 1] + 2.0 * ext[:, nx] - 0.5 * ext[:, nx + 1]
    assert float(np.max(np.abs(slope_out_r - slope_in_r))) < 0.04

    # 2nd-order one-sided derivative from C+I side vs periodic wrap E-zone side at left X seam (index 0)
    slope_in_l = -1.5 * ext[:, 0] + 2.0 * ext[:, 1] - 0.5 * ext[:, 2]
    slope_out_l = 1.5 * ext[:, 0] - 2.0 * ext[:, nx_ext - 1] + 0.5 * ext[:, nx_ext - 2]
    assert float(np.max(np.abs(slope_out_l - slope_in_l))) < 0.04

    # 2nd-order one-sided derivative across both Y seams on EVERY column (including X E-zone corner!)
    slope_in_t = 1.5 * ext[ny - 1, :] - 2.0 * ext[ny - 2, :] + 0.5 * ext[ny - 3, :]
    slope_out_t = -1.5 * ext[ny - 1, :] + 2.0 * ext[ny, :] - 0.5 * ext[ny + 1, :]
    assert float(np.max(np.abs(slope_out_t - slope_in_t))) < 0.04

    slope_in_b = -1.5 * ext[0, :] + 2.0 * ext[1, :] - 0.5 * ext[2, :]
    slope_out_b = 1.5 * ext[0, :] - 2.0 * ext[ny_ext - 1, :] + 0.5 * ext[ny_ext - 2, :]
    assert float(np.max(np.abs(slope_out_b - slope_in_b))) < 0.04

    # Doubling E-zone width from 16 -> 32 shrinks discrete curvature/slope mismatch cleanly
    ext_wide = lam_extend_ezone(field, e_width=(2 * ey, 2 * ex), method=method)
    slope_in_r_wide = (
        1.5 * ext_wide[:, nx - 1]
        - 2.0 * ext_wide[:, nx - 2]
        + 0.5 * ext_wide[:, nx - 3]
    )
    slope_out_r_wide = (
        -1.5 * ext_wide[:, nx - 1] + 2.0 * ext_wide[:, nx] - 0.5 * ext_wide[:, nx + 1]
    )
    assert float(np.max(np.abs(slope_out_r_wide - slope_in_r_wide))) < 0.005
    d2_narrow = float(
        np.max(
            np.abs((ext[:, nx] - ext[:, nx - 1]) - (ext[:, nx - 1] - ext[:, nx - 2]))
        )
    )
    d2_wide = float(
        np.max(
            np.abs(
                (ext_wide[:, nx] - ext_wide[:, nx - 1])
                - (ext_wide[:, nx - 1] - ext_wide[:, nx - 2])
            )
        )
    )
    assert d2_wide <= max(d2_narrow / 2.5, 1e-3)

    # Spatial reversal equivariance: reversing C+I in X reverses E-zone in X
    ext_flip_x = lam_extend_ezone(field[:, ::-1], e_width=(0, ex), method=method)
    ext_x = lam_extend_ezone(field, e_width=(0, ex), method=method)
    np.testing.assert_allclose(
        ext_flip_x[:, nx:], ext_x[:, nx:][:, ::-1], rtol=1e-12, atol=1e-12
    )


def test_boyd_erf_matches_analytical_math_erfc() -> None:
    n, e = 32, 16
    scale = 2.25
    row = np.arange(n, dtype=np.float64) * 1.5 + 10.0
    field = np.broadcast_to(row, (4, n)).copy()
    ext = lam_extend_ezone(field, e_width=(0, e), method="boyd", boyd_scale=scale)

    span = e + 1
    expected = np.empty(e, dtype=np.float64)
    f_r, f_l, m = row[-1], row[0], 1.5
    for k in range(e):
        t = (k + 1) / span
        z = scale * (2.0 * t - 1.0) / math.sqrt(4.0 * t * (1.0 - t))
        w = 0.5 * math.erfc(-z)
        expected[k] = (1.0 - w) * (f_r + span * m * t) + w * (
            f_l - span * m * (1.0 - t)
        )

    np.testing.assert_allclose(ext[0, n:], expected, rtol=1e-13, atol=1e-13)


@pytest.mark.parametrize(
    "method", ["boyd", "boyd_tanh", "spline", "cosine", "davies", "seam"]
)
def test_gibbs_ringing_suppression_filter_derivatives_and_vordiv(method: str) -> None:
    ny, nx = 48, 64
    dx, dy = 2500.0, 2500.0
    field, true_dx, true_dy = _nonperiodic_front_2d(ny, nx, dx=dx, dy=dy)

    # Naive unextended Bi-Fourier filter & derivatives (strong Gibbs wrap-around ringing)
    naive_filt = lam_spectral_filter(
        field, dx=dx, dy=dy, nmsmax=nx * 3 // 8, nsmax=ny * 3 // 8, kind="elliptic"
    )
    naive_dx, naive_dy = lam_derivatives(
        field, dx=dx, dy=dy, nmsmax=nx * 3 // 8, nsmax=ny * 3 // 8
    )
    naive_filt_err = float(np.max(np.abs(naive_filt - field)))
    naive_dx_err = float(np.max(np.abs(naive_dx - true_dx)))
    naive_dy_err = float(np.max(np.abs(naive_dy - true_dy)))

    # Extended C+I+E transform via LamSpectralTransform.with_ezone
    lam = LamSpectralTransform.with_ezone(
        nx_ci=nx,
        ny_ci=ny,
        dx=dx,
        dy=dy,
        e_width=16,
        method=method,
        nmsmax=(nx + 16) * 3 // 8,
        nsmax=(ny + 16) * 3 // 8,
    )
    assert lam.ci_shape == (ny, nx)
    assert lam.ext_shape == (ny + 16, nx + 16)
    assert lam.ezone_width == (16, 16)

    filt_ci = lam.filter_ci(field, kind="elliptic")
    dx_ci, dy_ci = lam.derivatives_ci(field)

    ez_filt_err = float(np.max(np.abs(filt_ci - field)))
    ez_dx_err = float(np.max(np.abs(dx_ci - true_dx)))
    ez_dy_err = float(np.max(np.abs(dy_ci - true_dy)))

    assert ez_filt_err < naive_filt_err / 100.0, (
        f"{method}: {ez_filt_err} vs {naive_filt_err}"
    )
    assert ez_dx_err < naive_dx_err / 50.0, f"{method}: {ez_dx_err} vs {naive_dx_err}"
    assert ez_dy_err < naive_dy_err / 50.0, f"{method}: {ez_dy_err} vs {naive_dy_err}"

    # Verify manual chain matches convenience methods bit-for-bit
    manual_filt = lam_crop_ci_domain(
        lam.filter(lam.extend_ezone(field), kind="elliptic"), (ny, nx)
    )
    np.testing.assert_array_equal(filt_ci, manual_filt)

    # Non-periodic wind field -> vorticity & divergence via vordiv_ci vs naive EUVTVD
    x = np.arange(nx, dtype=np.float64) * dx
    y = np.arange(ny, dtype=np.float64) * dy
    xx, yy = np.meshgrid(x, y)
    lx, ly = nx * dx, ny * dy
    u = 10.0 + 6.0 * (yy / ly) + 3.0 * np.tanh((xx - 0.5 * lx) / (lx / 5.0))
    v = -4.0 + 5.0 * (xx / lx) - 2.0 * np.tanh((yy - 0.5 * ly) / (ly / 5.0))
    true_vor = 5.0 / lx - 6.0 / ly
    true_div = 3.0 / (lx / 5.0) / (np.cosh((xx - 0.5 * lx) / (lx / 5.0)) ** 2) - 2.0 / (
        ly / 5.0
    ) / (np.cosh((yy - 0.5 * ly) / (ly / 5.0)) ** 2)

    naive_lam = LamSpectralTransform(
        nx, ny, dx, dy, nmsmax=nx * 3 // 8, nsmax=ny * 3 // 8
    )
    nv_spec, nd_spec, _, _ = lam_uv_to_vordiv(
        lam_fit(u, dx=dx, dy=dy, nmsmax=naive_lam.nmsmax, nsmax=naive_lam.nsmax),
        lam_fit(v, dx=dx, dy=dy, nmsmax=naive_lam.nmsmax, nsmax=naive_lam.nsmax),
        nx=nx,
        ny=ny,
        dx=dx,
        dy=dy,
        nmsmax=naive_lam.nmsmax,
        nsmax=naive_lam.nsmax,
    )
    naive_vor = lam_synthesis(
        nv_spec,
        nx=nx,
        ny=ny,
        dx=dx,
        dy=dy,
        nmsmax=naive_lam.nmsmax,
        nsmax=naive_lam.nsmax,
    )
    naive_div = lam_synthesis(
        nd_spec,
        nx=nx,
        ny=ny,
        dx=dx,
        dy=dy,
        nmsmax=naive_lam.nmsmax,
        nsmax=naive_lam.nsmax,
    )

    vor_ci, div_ci = lam.vordiv_ci(u, v)
    assert (
        np.max(np.abs(vor_ci - true_vor)) < np.max(np.abs(naive_vor - true_vor)) / 50.0
    )
    assert (
        np.max(np.abs(div_ci - true_div)) < np.max(np.abs(naive_div - true_div)) / 50.0
    )


def test_nd_batches_strided_edge_shapes_and_offset_crop() -> None:
    rng = np.random.default_rng(123)
    # 4D batch (time, level, ny, nx) in float32 and non-contiguous Fortran slice
    arr4d = rng.standard_normal((2, 4, 20, 24)).astype(np.float32)
    ext4d = lam_extend_ezone(arr4d, e_width=(8, 12), method="boyd")
    assert ext4d.shape == (2, 4, 28, 36)
    assert ext4d.dtype == np.float32
    assert np.array_equal(lam_crop_ci_domain(ext4d, (20, 24)), arr4d)

    f_order = np.asfortranarray(arr4d[0])
    ext_f = lam_extend_ezone(f_order, e_width=(8, 12), method="boyd")
    np.testing.assert_array_equal(ext_f, ext4d[0])

    # Empty leading dimension
    empty = np.empty((0, 12, 16), dtype=np.float64)
    ext_empty = lam_extend_ezone(empty, e_width=4, method="spline")
    assert ext_empty.shape == (0, 16, 20)
    assert lam_crop_ci_domain(ext_empty, (12, 16)).shape == (0, 12, 16)

    # Edge domain sizes and single-axis / zero E-zone
    for shape, ew in [
        ((1, 1), (4, 4)),
        ((2, 2), (6, 8)),
        ((3, 3), (5, 7)),
        ((10, 12), (0, 8)),
        ((10, 12), (8, 0)),
        ((10, 12), (0, 0)),
    ]:
        x = np.arange(math.prod(shape), dtype=np.float64).reshape(shape)
        e = lam_extend_ezone(x, e_width=ew, method="cosine")
        assert e.shape == (shape[0] + ew[0], shape[1] + ew[1])
        assert np.array_equal(lam_crop_ci_domain(e, shape), x)

    # Non-zero offset crop
    grid = np.arange(2 * 10 * 12, dtype=np.float64).reshape(2, 10, 12)
    sub = lam_crop_ci_domain(grid, (4, 5), offset=(3, 4))
    np.testing.assert_array_equal(sub, grid[:, 3:7, 4:9])


def test_xarray_dataarray_roundtrip_coords_metadata_and_lam_methods() -> None:
    xr = pytest.importorskip("xarray")

    ny, nx = 32, 40
    dx, dy = 2500.0, 2500.0
    field2d, true_dx, true_dy = _nonperiodic_front_2d(ny, nx, dx=dx, dy=dy)
    data = np.stack([field2d, 0.5 * field2d + 10.0], axis=0).astype(np.float64)

    y_coord = np.arange(ny, dtype=np.float64) * dy
    x_coord = np.arange(nx, dtype=np.float64) * dx
    lat2d = 45.0 + (y_coord[:, None] / 111_000.0) + 0.0 * x_coord[None, :]
    lon2d = 2.0 + (x_coord[None, :] / 78_000.0) + 0.0 * y_coord[:, None]

    da = xr.DataArray(
        data,
        dims=("level", "y", "x"),
        coords={
            "level": ("level", [850, 500], {"units": "hPa"}),
            "y": (
                "y",
                y_coord,
                {"units": "m", "standard_name": "projection_y_coordinate"},
            ),
            "x": (
                "x",
                x_coord,
                {"units": "m", "standard_name": "projection_x_coordinate"},
            ),
            "latitude": (("y", "x"), lat2d, {"units": "degrees_north"}),
            "longitude": (("y", "x"), lon2d, {"units": "degrees_east"}),
            "lambert_crs": ((), 0, {"grid_mapping_name": "lambert_conformal_conic"}),
        },
        name="t",
        attrs={
            "units": "K",
            "standard_name": "air_temperature",
            "grid_mapping": "lambert_crs",
        },
    )

    ext_da = lam_extend_ezone(da, method="boyd")
    assert isinstance(ext_da, xr.DataArray)
    assert ext_da.dims == ("level", "y", "x")
    assert ext_da.name == "t"
    assert _is_5_smooth_even(ext_da.sizes["y"]) and _is_5_smooth_even(ext_da.sizes["x"])
    assert ext_da.attrs["units"] == "K"
    assert ext_da.attrs["grid_mapping"] == "lambert_crs"
    assert "lambert_crs" in ext_da.coords
    assert ext_da.attrs["fullpos_ezone_method"] == "boyd"
    assert ext_da.attrs["fullpos_ezone_ci_ny"] == ny
    assert ext_da.attrs["fullpos_ezone_ci_nx"] == nx
    assert "history" in ext_da.attrs

    # Extended 1D coordinates preserve C+I exactly and extrapolate uniformly across E-zone
    np.testing.assert_array_equal(ext_da.coords["y"].values[:ny], y_coord)
    np.testing.assert_array_equal(ext_da.coords["x"].values[:nx], x_coord)
    np.testing.assert_allclose(np.diff(ext_da.coords["y"].values), dy)
    np.testing.assert_allclose(np.diff(ext_da.coords["x"].values), dx)

    # Zero-argument inverse crop restores C+I values, coords, and strips fullpos_ezone_* attrs
    cropped_da = lam_crop_ci_domain(ext_da)
    assert isinstance(cropped_da, xr.DataArray)
    assert cropped_da.shape == da.shape
    assert np.array_equal(cropped_da.values, da.values)
    np.testing.assert_array_equal(cropped_da.coords["y"].values, y_coord)
    np.testing.assert_array_equal(cropped_da.coords["x"].values, x_coord)
    assert cropped_da.attrs["units"] == "K"
    assert "lambert_crs" in cropped_da.coords
    assert not any(k.startswith("fullpos_ezone_") for k in cropped_da.attrs)

    # Non-trailing spatial dimension order round-trip
    da_trans = da.transpose("y", "x", "level")
    ext_trans = lam_extend_ezone(da_trans, e_width=12, method="spline")
    assert ext_trans.dims == ("y", "x", "level")
    back_trans = lam_crop_ci_domain(ext_trans)
    assert back_trans.dims == ("y", "x", "level")
    assert np.array_equal(back_trans.values, da_trans.values)

    # End-to-end LamSpectralTransform.with_ezone methods preserve 2D coords & CF metadata
    lam = LamSpectralTransform.with_ezone(nx, ny, dx, dy, method="boyd")
    filt_da = lam.filter_ci(da, kind="gaussian", cutoff=0.85)
    assert filt_da.dims == da.dims and filt_da.shape == da.shape
    assert "latitude" in filt_da.coords and "longitude" in filt_da.coords
    assert "lambert_crs" in filt_da.coords
    assert filt_da.attrs["units"] == "K"

    dx_da, dy_da = lam.derivatives_ci(da)
    assert dx_da.name == "dt_dx" and dy_da.name == "dt_dy"
    assert dx_da.shape == da.shape and "latitude" in dx_da.coords
    np.testing.assert_allclose(dx_da.values[0], true_dx, rtol=1e-2, atol=1e-5)
    np.testing.assert_allclose(dy_da.values[0], true_dy, rtol=1e-2, atol=1e-5)

    vor_da, div_da = lam.vordiv_ci(da, da * 0.5)
    assert vor_da.name == "vorticity" and div_da.name == "divergence"
    assert vor_da.shape == da.shape and "lambert_crs" in vor_da.coords


def test_validation_errors() -> None:
    arr = np.ones((16, 16), dtype=np.float64)
    with pytest.raises(ValueError, match="at least a 2D"):
        lam_extend_ezone(np.ones(16))
    with pytest.raises(ValueError, match="at most one"):
        lam_extend_ezone(arr, e_width=8, target_shape=(24, 24))
    with pytest.raises(ValueError, match="target_shape"):
        lam_extend_ezone(arr, target_shape=(12, 20))
    with pytest.raises(ValueError, match="non-negative"):
        lam_extend_ezone(arr, e_width=-4)
    with pytest.raises(ValueError, match="int or a 2-tuple"):
        lam_extend_ezone(arr, e_width=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="unknown LAM E-zone method"):
        lam_extend_ezone(arr, method="invalid_window")
    with pytest.raises(ValueError, match="boyd_scale"):
        lam_extend_ezone(arr, method="boyd", boyd_scale=0.0)
    with pytest.raises(ValueError, match="boyd_scale"):
        lam_extend_ezone(arr, method="boyd", boyd_scale=float("nan"))
    with pytest.raises(ValueError, match="seam_mix_scale"):
        lam_extend_ezone(arr, method="seam", seam_mix_scale=0.0)
    with pytest.raises(ValueError, match="seam_width"):
        lam_extend_ezone(arr, method="seam", seam_width=-1)
    with pytest.raises(ValueError, match="required"):
        lam_crop_ci_domain(arr)
    with pytest.raises(ValueError, match="at most one"):
        lam_crop_ci_domain(arr, (8, 8), e_width=4)
    with pytest.raises(ValueError, match="exceeds extended shape"):
        lam_crop_ci_domain(arr, (12, 12), offset=(8, 0))
    with pytest.raises(ValueError, match="non-negative"):
        lam_next_fft_size(-1)


def test_seam_extension_api_and_xarray_attrs() -> None:
    arr = np.linspace(270.0, 305.0, 20 * 24, dtype=np.float32).reshape(20, 24)
    ext = lam_extend_ezone(
        arr,
        e_width=(8, 10),
        method="seam",
        boyd_scale=2.0,
        seam_width=6,
        seam_mix_scale=1.5,
    )
    assert ext.dtype == np.float32
    assert ext.shape == (28, 34)
    assert np.array_equal(lam_crop_ci_domain(ext, arr.shape), arr)

    xr = pytest.importorskip("xarray")
    da = xr.DataArray(arr.astype(np.float64), dims=("y", "x"))
    ext_da = lam_extend_ezone(
        da, e_width=8, method="seam", seam_width=5, seam_mix_scale=1.8
    )
    assert ext_da.attrs["fullpos_ezone_method"] == "seam"
    assert ext_da.attrs["fullpos_ezone_seam_width"] == 5
    assert ext_da.attrs["fullpos_ezone_seam_mix_scale"] == 1.8
    back_da = lam_crop_ci_domain(ext_da)
    assert np.array_equal(back_da.values, da.values)
    assert not any(k.startswith("fullpos_ezone_") for k in back_da.attrs)


def test_lam_transform_per_call_seam_overrides() -> None:
    ny, nx = 24, 32
    dx, dy = 2500.0, 2500.0
    field, _, _ = _nonperiodic_front_2d(ny, nx, dx=dx, dy=dy)
    u = 5.0 + 0.5 * field
    v = -3.0 + 0.25 * field[::-1, ::-1]

    lam_default = LamSpectralTransform.with_ezone(
        nx_ci=nx,
        ny_ci=ny,
        dx=dx,
        dy=dy,
        e_width=12,
        method="boyd",
        boyd_scale=2.0,
    )
    lam_seam_cfg = LamSpectralTransform.with_ezone(
        nx_ci=nx,
        ny_ci=ny,
        dx=dx,
        dy=dy,
        e_width=12,
        method="seam",
        boyd_scale=1.75,
        seam_width=4,
        seam_mix_scale=1.4,
    )

    ext_ovr = lam_default.extend_ezone(
        field, method="seam", boyd_scale=1.75, seam_width=4, seam_mix_scale=1.4
    )
    np.testing.assert_array_equal(ext_ovr, lam_seam_cfg.extend_ezone(field))

    filt_ovr = lam_default.filter_ci(
        field,
        kind="elliptic",
        method="seam",
        boyd_scale=1.75,
        seam_width=4,
        seam_mix_scale=1.4,
    )
    np.testing.assert_array_equal(
        filt_ovr, lam_seam_cfg.filter_ci(field, kind="elliptic")
    )

    dx_ovr, dy_ovr = lam_default.derivatives_ci(
        field, method="seam", boyd_scale=1.75, seam_width=4, seam_mix_scale=1.4
    )
    dx_cfg, dy_cfg = lam_seam_cfg.derivatives_ci(field)
    np.testing.assert_array_equal(dx_ovr, dx_cfg)
    np.testing.assert_array_equal(dy_ovr, dy_cfg)

    vor_ovr, div_ovr = lam_default.vordiv_ci(
        u, v, method="seam", boyd_scale=1.75, seam_width=4, seam_mix_scale=1.4
    )
    vor_cfg, div_cfg = lam_seam_cfg.vordiv_ci(u, v)
    np.testing.assert_array_equal(vor_ovr, vor_cfg)
    np.testing.assert_array_equal(div_ovr, div_cfg)

    xr = pytest.importorskip("xarray")
    da = xr.DataArray(field, dims=("y", "x"))
    da_filt_ovr = lam_default.filter_ci(
        da,
        kind="elliptic",
        method="seam",
        boyd_scale=1.75,
        seam_width=4,
        seam_mix_scale=1.4,
    )
    np.testing.assert_array_equal(da_filt_ovr.values, filt_ovr)
