from __future__ import annotations

import subprocess
import sys

import numpy as np
import pytest

from fullpos import (
    column_integral,
    diagnose_column_energy,
    diagnose_ivt,
    diagnose_tcwv,
)

_RG = 9.80665
_RD = 287.0596736665907
_RCPD = 3.5 * _RD
_RLVTT = 2.5008e6

try:
    from fullpos import _fullpos_rs  # noqa: F401

    _HAS_NATIVE = True
except Exception:  # pragma: no cover
    _HAS_NATIVE = False


def _sample_hybrid_grid(nlev: int = 12) -> tuple[np.ndarray, np.ndarray]:
    eta = np.linspace(0.0, 1.0, nlev + 1)
    bk = np.where(eta <= 0.2, 0.0, np.maximum((eta - 0.2) / 0.8, 0.0) ** 1.5)
    bk[0] = 0.0
    bk[-1] = 1.0
    ak = 100_000.0 * (eta - bk)
    ak = np.maximum(ak, 0.0)
    ak[0] = 0.0
    ak[-1] = 0.0
    return ak, bk


def test_discrete_mass_conservation_hybrid_f64_and_f32() -> None:
    if not _HAS_NATIVE:
        pytest.skip("native extension unavailable")
    ak, bk = _sample_hybrid_grid(16)
    ps = np.array([101_325.0, 95_000.0, 72_500.0, 103_200.0], dtype=np.float64)
    ncol = ps.size
    nlev = ak.size - 1

    c_val = 2.75
    f64 = np.full((ncol, nlev), c_val, dtype=np.float64)
    out_64 = column_integral(f64, hybrid_coefficients=(ak, bk), surface_pressure=ps)
    assert out_64.dtype == np.float64
    np.testing.assert_allclose(out_64, c_val * ps / _RG, rtol=1.0e-13, atol=1.0e-12)

    out_pa = column_integral(
        f64, hybrid_coefficients=(ak, bk), surface_pressure=ps, divide_by_g=False
    )
    np.testing.assert_allclose(out_pa, c_val * ps, rtol=1.0e-13, atol=1.0e-10)

    f32 = np.full((ncol, nlev), c_val, dtype=np.float32)
    out_32 = column_integral(f32, hybrid_coefficients=(ak, bk), surface_pressure=ps)
    assert out_32.dtype == np.float32
    np.testing.assert_allclose(out_32, c_val * ps / _RG, rtol=1.0e-6, atol=1.0e-4)


def test_analytical_hydrostatic_isothermal_energy_and_gpgeo_parity() -> None:
    if not _HAS_NATIVE:
        pytest.skip("native extension unavailable")

    # 1. Exact analytical isothermal atmosphere over [p_top, p_s] on half-level pressures
    p_top = 10_000.0
    p_sfc = 100_000.0
    t0 = 250.0
    nlev = 40
    p_half = np.linspace(p_top, p_sfc, nlev + 1, dtype=np.float64)
    t_arr = np.full((3, nlev), t0, dtype=np.float64)
    q_arr = np.zeros((3, nlev), dtype=np.float64)
    orog = np.array([0.0, 1_500.0, 4_200.0], dtype=np.float64)

    dse, mse = diagnose_column_energy(
        t_arr,
        q_arr,
        half_pressures=p_half,
        orography_geopotential=orog,
    )
    # Analytical integral: (1/g) * [ (c_p*T0 + orog)*(p_s - p_top) + R_d*T0*((p_s - p_top) - p_top*ln(p_s/p_top)) ]
    dp_tot = p_sfc - p_top
    expected_dse = (
        (_RCPD * t0 + orog) * dp_tot
        + _RD * t0 * (dp_tot - p_top * np.log(p_sfc / p_top))
    ) / _RG
    np.testing.assert_allclose(dse, expected_dse, rtol=1.0e-13, atol=1.0e-6)
    np.testing.assert_allclose(mse, dse, rtol=1.0e-15, atol=1.0e-8)

    # 2. Hybrid levels: on-the-fly GPHPRE+GPGEO vs explicit geopotential reference
    rv = 461.5249933083879
    toppres = 0.1
    ak, bk = _sample_hybrid_grid(15)
    rng = np.random.default_rng(7)
    ncol = 6
    nlev_h = ak.size - 1
    ps = rng.uniform(78_000.0, 102_000.0, size=ncol)
    t_h = (
        220.0
        + 70.0 * np.linspace(0.0, 1.0, nlev_h)[None, :]
        + rng.normal(0.0, 2.0, (ncol, nlev_h))
    )
    q_h = (
        1.5e-2
        * np.exp(-3.0 * (1.0 - np.linspace(0.0, 1.0, nlev_h)))[None, :]
        * (0.8 + 0.4 * rng.random((ncol, 1)))
    )
    u_h = rng.normal(10.0, 8.0, (ncol, nlev_h))
    v_h = rng.normal(-3.0, 6.0, (ncol, nlev_h))
    orog_h = rng.uniform(0.0, 8_000.0, size=ncol)

    phi_ref = np.empty_like(t_h)
    for j in range(ncol):
        ph = ak + bk * ps[j]
        has_zero_top = ph[0] <= toppres
        phi_bot = orog_h[j]
        for k in range(nlev_h - 1, -1, -1):
            if k == 0 and has_zero_top and ph[0] <= toppres:
                lnpr = np.log(ph[1] / toppres)
                alph = np.log(2.0)
            else:
                dp_k = ph[k + 1] - ph[k]
                lnpr = np.log(ph[k + 1] / ph[k])
                alph = 1.0 - (ph[k] / dp_k) * lnpr
            r_moist = _RD + (rv - _RD) * q_h[j, k]
            rt = r_moist * t_h[j, k]
            phi_ref[j, k] = phi_bot + alph * rt
            phi_bot += rt * lnpr

    dse_hyb, mse_hyb, ke_hyb = diagnose_column_energy(
        t_h,
        q_h,
        u=u_h,
        v=v_h,
        orography_geopotential=orog_h,
        hybrid_coefficients=(ak, bk),
        surface_pressure=ps,
    )
    dse_exp, mse_exp, ke_exp = diagnose_column_energy(
        t_h,
        q_h,
        u=u_h,
        v=v_h,
        geopotential=phi_ref,
        hybrid_coefficients=(ak, bk),
        surface_pressure=ps,
    )
    np.testing.assert_allclose(dse_hyb, dse_exp, rtol=1.0e-13, atol=1.0e-6)
    np.testing.assert_allclose(mse_hyb, mse_exp, rtol=1.0e-13, atol=1.0e-6)
    np.testing.assert_allclose(ke_hyb, ke_exp, rtol=1.0e-14, atol=1.0e-8)

    # Exact thermodynamic identity: MSE == DSE + L_v * TCWV
    tcwv = diagnose_tcwv(q_h, hybrid_coefficients=(ak, bk), surface_pressure=ps)
    np.testing.assert_allclose(
        mse_hyb, dse_hyb + _RLVTT * tcwv, rtol=1.0e-13, atol=1.0e-6
    )


def test_ascending_descending_1d_nd_and_partial_bounds() -> None:
    if not _HAS_NATIVE:
        pytest.skip("native extension unavailable")
    rng = np.random.default_rng(19)
    ncol = 5
    nlev = 8
    p_full_asc = np.array(
        [
            10_000.0,
            20_000.0,
            30_000.0,
            50_000.0,
            70_000.0,
            85_000.0,
            92_500.0,
            100_000.0,
        ]
    )
    p_full_desc = p_full_asc[::-1].copy()
    p_half_asc = np.array(
        [
            5_000.0,
            15_000.0,
            25_000.0,
            40_000.0,
            60_000.0,
            77_500.0,
            88_750.0,
            96_250.0,
            103_750.0,
        ]
    )
    p_half_desc = p_half_asc[::-1].copy()

    q_asc = rng.uniform(1e-4, 2e-2, (ncol, nlev))
    q_desc = q_asc[:, ::-1].copy()
    u_asc = rng.normal(5.0, 10.0, (ncol, nlev))
    v_asc = rng.normal(-2.0, 7.0, (ncol, nlev))

    # 1D vs N-D & ascending vs descending parity
    ref = column_integral(q_asc, pressure=p_full_asc)
    out_desc = column_integral(q_desc, pressure=p_full_desc)
    out_half = column_integral(q_asc, half_pressures=p_half_asc)
    out_half_desc = column_integral(q_desc, half_pressures=p_half_desc)
    p_full_nd = np.broadcast_to(p_full_desc[None, :], (ncol, nlev)).copy()
    out_nd = column_integral(q_desc, pressure=p_full_nd)

    np.testing.assert_allclose(out_desc, ref, rtol=1.0e-14, atol=1.0e-14)
    np.testing.assert_allclose(out_half, ref, rtol=1.0e-14, atol=1.0e-14)
    np.testing.assert_allclose(out_half_desc, ref, rtol=1.0e-14, atol=1.0e-14)
    np.testing.assert_allclose(out_nd, ref, rtol=1.0e-14, atol=1.0e-14)

    # Partial column bounds [p_top, p_bottom] (scalar & per-column) + mass conservation
    ones = np.ones((ncol, nlev), dtype=np.float64)
    pt_col = np.array([12_000.0, 18_000.0, 25_000.0, 35_000.0, 42_000.0])
    pb_col = np.array([82_000.0, 75_000.0, 90_000.0, 68_000.0, 95_000.0])
    mass_part = column_integral(
        ones, half_pressures=p_half_asc, p_top=pt_col, p_bottom=pb_col
    )
    np.testing.assert_allclose(
        mass_part, (pb_col - pt_col) / _RG, rtol=1.0e-13, atol=1.0e-12
    )

    # Surface pressure bottom clipping & extension on p_full
    sp = np.array([75_000.0, 88_000.0, 101_325.0, 60_000.0, 105_000.0])
    mass_sp = column_integral(ones, pressure=p_full_asc, surface_pressure=sp)
    np.testing.assert_allclose(
        mass_sp, (sp - p_half_asc[0]) / _RG, rtol=1.0e-13, atol=1.0e-12
    )

    # IVT fused identity & partial bounds parity
    iu, iv, imag = diagnose_ivt(
        q_asc,
        u_asc,
        v_asc,
        half_pressures=p_half_asc,
        p_top=20_000.0,
        p_bottom=85_000.0,
    )
    iu_ref = column_integral(
        q_asc * u_asc, half_pressures=p_half_asc, p_top=20_000.0, p_bottom=85_000.0
    )
    iv_ref = column_integral(
        q_asc * v_asc, half_pressures=p_half_asc, p_top=20_000.0, p_bottom=85_000.0
    )
    np.testing.assert_allclose(iu, iu_ref, rtol=1.0e-14, atol=1.0e-14)
    np.testing.assert_allclose(iv, iv_ref, rtol=1.0e-14, atol=1.0e-14)
    np.testing.assert_allclose(imag, np.hypot(iu, iv), rtol=1.0e-14, atol=1.0e-14)


def test_strided_axis0_axis1_and_1d_column_parity() -> None:
    if not _HAS_NATIVE:
        pytest.skip("native extension unavailable")
    rng = np.random.default_rng(42)
    ak, bk = _sample_hybrid_grid(14)
    nlev = ak.size - 1
    nt, ny, nx = 2, 5, 7

    t = 220.0 + 60.0 * rng.random((nt, nlev, ny, nx))
    q = 1.5e-2 * rng.random((nt, nlev, ny, nx))
    u = rng.normal(8.0, 6.0, (nt, nlev, ny, nx))
    v = rng.normal(-2.0, 5.0, (nt, nlev, ny, nx))
    sp = rng.uniform(80_000.0, 102_000.0, (nt, ny, nx))

    # axis=1 vs axis=-1 (via explicit moveaxis)
    t_last = np.ascontiguousarray(np.moveaxis(t, 1, -1))
    q_last = np.ascontiguousarray(np.moveaxis(q, 1, -1))
    u_last = np.ascontiguousarray(np.moveaxis(u, 1, -1))
    v_last = np.ascontiguousarray(np.moveaxis(v, 1, -1))

    tcwv_ax1 = diagnose_tcwv(
        q, hybrid_coefficients=(ak, bk), surface_pressure=sp, axis=1
    )
    tcwv_last = diagnose_tcwv(
        q_last, hybrid_coefficients=(ak, bk), surface_pressure=sp, axis=-1
    )
    assert tcwv_ax1.shape == (nt, ny, nx)
    np.testing.assert_allclose(tcwv_ax1, tcwv_last, rtol=1.0e-14, atol=1.0e-14)

    iu1, iv1, im1 = diagnose_ivt(
        q, u, v, hybrid_coefficients=(ak, bk), surface_pressure=sp, axis=1
    )
    iul, ivl, iml = diagnose_ivt(
        q_last,
        u_last,
        v_last,
        hybrid_coefficients=(ak, bk),
        surface_pressure=sp,
        axis=-1,
    )
    np.testing.assert_allclose(iu1, iul, rtol=1.0e-14, atol=1.0e-14)
    np.testing.assert_allclose(iv1, ivl, rtol=1.0e-14, atol=1.0e-14)
    np.testing.assert_allclose(im1, iml, rtol=1.0e-14, atol=1.0e-14)

    d1, m1, k1 = diagnose_column_energy(
        t, q, u=u, v=v, hybrid_coefficients=(ak, bk), surface_pressure=sp, axis=1
    )
    dl, ml, kl = diagnose_column_energy(
        t_last,
        q_last,
        u=u_last,
        v=v_last,
        hybrid_coefficients=(ak, bk),
        surface_pressure=sp,
        axis=-1,
    )
    np.testing.assert_allclose(d1, dl, rtol=1.0e-14, atol=1.0e-6)
    np.testing.assert_allclose(m1, ml, rtol=1.0e-14, atol=1.0e-6)
    np.testing.assert_allclose(k1, kl, rtol=1.0e-14, atol=1.0e-8)

    # axis=0 (nlev, ncol) parity
    q_ax0 = np.ascontiguousarray(q[0].reshape(nlev, ny * nx))
    tcwv_ax0 = diagnose_tcwv(
        q_ax0, hybrid_coefficients=(ak, bk), surface_pressure=sp[0].reshape(-1), axis=0
    )
    np.testing.assert_allclose(
        tcwv_ax0.reshape(ny, nx), tcwv_ax1[0], rtol=1.0e-14, atol=1.0e-14
    )

    # 1D column parity
    col_1d = column_integral(
        q_last[0, 0, 0],
        hybrid_coefficients=(ak, bk),
        surface_pressure=float(sp[0, 0, 0]),
    )
    assert col_1d.shape == ()
    np.testing.assert_allclose(
        float(col_1d), tcwv_ax1[0, 0, 0], rtol=1.0e-14, atol=1.0e-14
    )


def test_terrain_masked_nan_endpoints_and_skipna() -> None:
    if not _HAS_NATIVE:
        pytest.skip("native extension unavailable")

    # Terrain-masked descending N-D pressure levels with NaN endpoints
    p_full_nd = np.array(
        [
            [np.nan, 80_000.0, 50_000.0, 20_000.0],
            [90_000.0, 70_000.0, 40_000.0, np.nan],
            [np.nan, np.nan, np.nan, np.nan],
        ],
        dtype=np.float64,
    )
    vals = np.array(
        [
            [np.nan, 1.0, 1.0, 1.0],
            [1.0, 1.0, 1.0, np.nan],
            [np.nan, np.nan, np.nan, np.nan],
        ],
        dtype=np.float64,
    )

    out_prop = column_integral(vals, pressure=p_full_nd, skipna=False)
    assert np.all(np.isnan(out_prop))

    out_skip = column_integral(vals, pressure=p_full_nd, skipna=True)
    # Col 0 finite [20000, 50000, 80000] -> edges [5000, 35000, 65000, 95000] -> dp = 90000
    np.testing.assert_allclose(out_skip[0], 90_000.0 / _RG, rtol=1.0e-13)
    # Col 1 finite [40000, 70000, 90000] -> edges [25000, 55000, 80000, 100000] -> dp = 75000
    np.testing.assert_allclose(out_skip[1], 75_000.0 / _RG, rtol=1.0e-13)
    # Col 2 all-NaN -> NaN
    assert np.isnan(out_skip[2])

    # IVT & energy with skipna=False vs skipna=True on hybrid grid
    ak, bk = _sample_hybrid_grid(6)
    ps = np.array([100_000.0, 100_000.0])
    q = np.full((2, 6), 0.01, dtype=np.float64)
    u = np.full((2, 6), 5.0, dtype=np.float64)
    v = np.full((2, 6), -2.0, dtype=np.float64)
    q[0, -1] = np.nan
    iu_p, iv_p, im_p = diagnose_ivt(
        q, u, v, hybrid_coefficients=(ak, bk), surface_pressure=ps, skipna=False
    )
    assert np.isnan(iu_p[0]) and np.isnan(iv_p[0]) and np.isnan(im_p[0])
    assert np.isfinite(im_p[1])

    iu_s, iv_s, im_s = diagnose_ivt(
        q, u, v, hybrid_coefficients=(ak, bk), surface_pressure=ps, skipna=True
    )
    assert np.isfinite(iu_s[0]) and iu_s[0] < iu_s[1]


def test_xarray_cf_metadata_grid_mapping_hpa_and_chunks() -> None:
    if not _HAS_NATIVE:
        pytest.skip("native extension unavailable")
    xr = pytest.importorskip("xarray")

    rng = np.random.default_rng(123)
    ak, bk = _sample_hybrid_grid(10)
    nlev = ak.size - 1
    nt, ny, nx = 2, 4, 5

    crs_attrs = {
        "grid_mapping_name": "latitude_longitude",
        "earth_radius": 6_371_229.0,
    }
    ds_hyb = xr.Dataset(
        {
            "t": (
                ("time", "hybrid", "latitude", "longitude"),
                230.0 + 50.0 * rng.random((nt, nlev, ny, nx)),
                {
                    "units": "K",
                    "grid_mapping": "crs",
                    "GRIB_pv": np.concatenate([ak, bk]),
                },
            ),
            "q": (
                ("time", "hybrid", "latitude", "longitude"),
                1.0e-2 * rng.random((nt, nlev, ny, nx)),
                {
                    "units": "kg kg-1",
                    "grid_mapping": "crs",
                    "GRIB_pv": np.concatenate([ak, bk]),
                },
            ),
            "u": (
                ("time", "hybrid", "latitude", "longitude"),
                rng.normal(6.0, 4.0, (nt, nlev, ny, nx)),
                {"units": "m s-1", "grid_mapping": "crs"},
            ),
            "v": (
                ("time", "hybrid", "latitude", "longitude"),
                rng.normal(-1.0, 3.0, (nt, nlev, ny, nx)),
                {"units": "m s-1", "grid_mapping": "crs"},
            ),
            "sp": (
                ("time", "latitude", "longitude"),
                rng.uniform(85_000.0, 101_500.0, (nt, ny, nx)),
                {"units": "Pa"},
            ),
        },
        coords={
            "time": [0, 1],
            "hybrid": np.arange(1, nlev + 1),
            "latitude": np.linspace(-45.0, 45.0, ny),
            "longitude": np.linspace(0.0, 300.0, nx),
            "crs": ((), 0, crs_attrs),
        },
        attrs={"history": "existing history line"},
    )

    tcwv = diagnose_tcwv(ds_hyb["q"], surface_pressure=ds_hyb["sp"])
    assert tcwv.dims == ("time", "latitude", "longitude")
    assert tcwv.attrs["units"] == "kg m-2"
    assert tcwv.attrs["grid_mapping"] == "crs"
    assert "crs" in tcwv.coords
    assert tcwv.coords["crs"].attrs == crs_attrs
    assert "diagnose_tcwv" in tcwv.attrs["history"]
    assert "GRIB_pv" not in tcwv.attrs

    # Dataset input & chunks parity
    tcwv_ds = diagnose_tcwv(ds_hyb, chunks={"time": 1, "latitude": 2})
    np.testing.assert_allclose(tcwv_ds.values, tcwv.values, rtol=1.0e-14, atol=1.0e-14)

    ivt_ds = diagnose_ivt(ds_hyb, chunks={"time": 1})
    assert set(ivt_ds.data_vars) == {"ivt_u", "ivt_v", "ivt"}
    for vname in ("ivt_u", "ivt_v", "ivt"):
        assert ivt_ds[vname].attrs["units"] == "kg m-1 s-1"
        assert ivt_ds[vname].attrs["grid_mapping"] == "crs"
    assert "crs" in ivt_ds.coords
    assert "diagnose_ivt" in ivt_ds.attrs["history"]

    energy_ds = diagnose_column_energy(
        ds_hyb, hybrid_coefficients=(ak, bk), chunks={"time": 1}
    )
    assert set(energy_ds.data_vars) == {"dse", "mse", "ke"}
    for vname in ("dse", "mse", "ke"):
        assert energy_ds[vname].attrs["units"] == "J m-2"
        assert energy_ds[vname].attrs["grid_mapping"] == "crs"
    assert "crs" in energy_ds.coords
    assert "diagnose_column_energy" in energy_ds.attrs["history"]
    np.testing.assert_allclose(
        energy_ds["mse"].values,
        energy_ds["dse"].values + _RLVTT * tcwv.values,
        rtol=1.0e-13,
        atol=1.0e-6,
    )

    # isobaricInhPa auto-conversion
    plev_hpa = np.array([100.0, 300.0, 500.0, 700.0, 850.0, 1000.0])
    da_hpa = xr.DataArray(
        np.ones((6, 2, 3), dtype=np.float64),
        dims=("isobaricInhPa", "latitude", "longitude"),
        coords={
            "isobaricInhPa": plev_hpa,
            "latitude": [0.0, 10.0],
            "longitude": [10.0, 20.0, 30.0],
        },
    )
    da_pa = xr.DataArray(
        np.ones((6, 2, 3), dtype=np.float64),
        dims=("pressure", "latitude", "longitude"),
        coords={
            "pressure": plev_hpa * 100.0,
            "latitude": [0.0, 10.0],
            "longitude": [10.0, 20.0, 30.0],
        },
    )
    np.testing.assert_allclose(
        column_integral(da_hpa).values, column_integral(da_pa).values, rtol=1.0e-14
    )


def test_validation_errors() -> None:
    if not _HAS_NATIVE:
        pytest.skip("native extension unavailable")
    q = np.ones((3, 5), dtype=np.float64)
    p_half = np.linspace(10_000.0, 100_000.0, 6)

    with pytest.raises(ValueError, match="p_top"):
        column_integral(q, half_pressures=p_half, p_top=80_000.0, p_bottom=50_000.0)
    with pytest.raises(ValueError, match="non-negative"):
        column_integral(q, half_pressures=p_half, p_top=-100.0)
    with pytest.raises(ValueError, match="monotonic"):
        column_integral(
            q,
            half_pressures=np.array(
                [0.0, 50_000.0, 25_000.0, 75_000.0, 90_000.0, 100_000.0]
            ),
        )
    with pytest.raises(ValueError, match="both be provided"):
        diagnose_column_energy(q, q, u=q, half_pressures=p_half)


def test_pep562_lazy_import_and_zero_xarray_numpy_path() -> None:
    code = (
        "import sys, fullpos, fullpos.vertical\n"
        "blocked = sorted({'numpy', 'xarray', 'pandas', 'fullpos._fullpos_rs'} & set(sys.modules))\n"
        "assert not blocked, f'eager imports detected: {blocked}'\n"
        "for sym in ('column_integral', 'diagnose_tcwv', 'diagnose_ivt', 'diagnose_column_energy'):\n"
        "    assert sym in fullpos.__all__\n"
        "    assert sym in fullpos.vertical.__all__\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=False
    )
    assert proc.returncode == 0, proc.stderr

    if _HAS_NATIVE:
        code_np = (
            "import sys, numpy as np\n"
            "from fullpos import column_integral, diagnose_tcwv, diagnose_ivt, diagnose_column_energy\n"
            "q = np.full((4, 5), 0.01, dtype=np.float64)\n"
            "t = np.full((4, 5), 270.0, dtype=np.float64)\n"
            "u = np.full((4, 5), 10.0, dtype=np.float64)\n"
            "v = np.full((4, 5), 5.0, dtype=np.float64)\n"
            "p_h = np.linspace(10_000.0, 100_000.0, 6)\n"
            "assert column_integral(q, half_pressures=p_h).shape == (4,)\n"
            "assert diagnose_tcwv(q, half_pressures=p_h).shape == (4,)\n"
            "assert len(diagnose_ivt(q, u, v, half_pressures=p_h)) == 3\n"
            "assert len(diagnose_column_energy(t, q, u=u, v=v, half_pressures=p_h)) == 3\n"
            "blocked = sorted({'xarray', 'pandas'} & set(sys.modules))\n"
            "assert not blocked, f'xarray/pandas imported on NumPy path: {blocked}'\n"
        )
        proc_np = subprocess.run(
            [sys.executable, "-c", code_np], capture_output=True, text=True, check=False
        )
        assert proc_np.returncode == 0, proc_np.stderr


def test_zero_length_batch_dims_clean() -> None:
    """Zero-length outer/inner batch axes should return matching zero-size arrays cleanly."""
    ak = np.array([0.0, 50_000.0, 100_000.0])
    bk = np.array([0.0, 0.0, 0.0])
    for shp, ax, sp_shp in [
        ((0, 2), -1, (0,)),
        ((0, 2, 4), 1, (0, 4)),
        ((3, 2, 0), 1, (3, 0)),
    ]:
        q = np.empty(shp, dtype=np.float64)
        t = np.empty(shp, dtype=np.float64)
        u = np.empty(shp, dtype=np.float64)
        v = np.empty(shp, dtype=np.float64)
        sp = np.empty(sp_shp, dtype=np.float64)
        assert (
            column_integral(
                q, hybrid_coefficients=(ak, bk), surface_pressure=sp, axis=ax
            ).shape
            == sp_shp
        )
        assert (
            diagnose_tcwv(
                q, hybrid_coefficients=(ak, bk), surface_pressure=sp, axis=ax
            ).shape
            == sp_shp
        )
        iu, iv, im = diagnose_ivt(
            q, u, v, hybrid_coefficients=(ak, bk), surface_pressure=sp, axis=ax
        )
        assert iu.shape == sp_shp and iv.shape == sp_shp and im.shape == sp_shp
        dse, mse, ke = diagnose_column_energy(
            t,
            specific_humidity=q,
            u=u,
            v=v,
            hybrid_coefficients=(ak, bk),
            surface_pressure=sp,
            axis=ax,
        )
        assert dse.shape == sp_shp and mse.shape == sp_shp and ke.shape == sp_shp


def test_column_integral_edge_case_regressions() -> None:
    """Cover edge-case regressions: zero-width skipna, hydrostatic skipna parity, mixed Dataset dims, and CF/GRIB attrs."""
    if not _HAS_NATIVE:
        pytest.skip("native extension unavailable")
    xr = pytest.importorskip("xarray")

    # 1. Zero-width / non-overlapping [p_top, p_bottom] + skipna=True must return 0.0 (not NaN) across all modes & axes
    nlev = 5
    p_half_1d = np.array([20_000.0, 40_000.0, 60_000.0, 80_000.0, 90_000.0, 100_000.0])
    p_full_1d = np.array([25_000.0, 45_000.0, 65_000.0, 82_000.0, 95_000.0])
    p_half_nd = np.broadcast_to(p_half_1d, (2, nlev + 1)).copy()
    p_full_nd = np.broadcast_to(p_full_1d, (2, nlev)).copy()
    ak, bk = _sample_hybrid_grid(nlev)
    ps = np.array([100_000.0, 95_000.0])
    q = np.full((2, nlev), np.nan)
    u = np.full((2, nlev), 5.0)
    v = np.full((2, nlev), -2.0)
    t = np.full((2, nlev), 260.0)
    pt_per = np.array([50_000.0, 50_000.0])
    pb_per = np.array([50_000.0, 50_000.0])

    for pt, pb in [(50_000.0, 50_000.0), (pt_per, pb_per), (120_000.0, 130_000.0)]:
        for kw, kw_0 in [
            ({"half_pressures": p_half_1d}, {"half_pressures": p_half_1d}),
            (
                {"pressure": p_full_1d, "surface_pressure": ps},
                {"pressure": p_full_1d, "surface_pressure": ps},
            ),
            ({"half_pressures": p_half_nd}, {"half_pressures": p_half_nd.T}),
            ({"pressure": p_full_nd}, {"pressure": p_full_nd.T}),
            (
                {"hybrid_coefficients": (ak, bk), "surface_pressure": ps},
                {"hybrid_coefficients": (ak, bk), "surface_pressure": ps},
            ),
        ]:
            ci_1 = column_integral(q, **kw, p_top=pt, p_bottom=pb, skipna=True, axis=-1)
            ci_0 = column_integral(
                q.T, **kw_0, p_top=pt, p_bottom=pb, skipna=True, axis=0
            )
            np.testing.assert_array_equal(ci_1, np.zeros(2))
            np.testing.assert_array_equal(ci_0, np.zeros(2))
            iu1, iv1, im1 = diagnose_ivt(
                q, u, v, **kw, p_top=pt, p_bottom=pb, skipna=True, axis=-1
            )
            iu0, iv0, im0 = diagnose_ivt(
                q.T, u.T, v.T, **kw_0, p_top=pt, p_bottom=pb, skipna=True, axis=0
            )
            np.testing.assert_array_equal(iu1, np.zeros(2))
            np.testing.assert_array_equal(iv1, np.zeros(2))
            np.testing.assert_array_equal(im1, np.zeros(2))
            np.testing.assert_array_equal(im0, np.zeros(2))
            dse1, mse1, ke1 = diagnose_column_energy(
                t,
                specific_humidity=q,
                u=u,
                v=v,
                **kw,
                p_top=pt,
                p_bottom=pb,
                skipna=True,
                axis=-1,
            )
            dse0, mse0, ke0 = diagnose_column_energy(
                t.T,
                specific_humidity=q.T,
                u=u.T,
                v=v.T,
                **kw_0,
                p_top=pt,
                p_bottom=pb,
                skipna=True,
                axis=0,
            )
            np.testing.assert_array_equal(dse1, np.zeros(2))
            np.testing.assert_array_equal(mse1, np.zeros(2))
            np.testing.assert_array_equal(ke1, np.zeros(2))
            np.testing.assert_array_equal(dse0, np.zeros(2))
            np.testing.assert_array_equal(mse0, np.zeros(2))
            np.testing.assert_array_equal(ke0, np.zeros(2))

    # Positive overlap on all-NaN column with skipna=True must return NaN
    assert np.all(
        np.isnan(
            column_integral(
                q,
                half_pressures=p_half_nd,
                p_top=40_000.0,
                p_bottom=70_000.0,
                skipna=True,
            )
        )
    )

    # 2. Hybrid hydrostatic diagnose_column_energy + skipna=True parity across ax=-1, ax=0, and N-D p_half
    nlev_h = 8
    akh, bkh = _sample_hybrid_grid(nlev_h)
    rng = np.random.default_rng(99)
    ncol = 5
    ps_h = rng.uniform(85_000.0, 101_000.0, ncol)
    t_h = (
        220.0
        + 70.0 * np.linspace(0.0, 1.0, nlev_h)[None, :]
        + rng.normal(0.0, 1.5, (ncol, nlev_h))
    )
    q_h = 1.0e-2 * rng.random((ncol, nlev_h))
    u_h = rng.normal(4.0, 3.0, (ncol, nlev_h))
    v_h = rng.normal(-2.0, 3.0, (ncol, nlev_h))
    orog_h = rng.uniform(0.0, 3_000.0, ncol)
    # Place NaNs at surface, mid, and top across distinct columns
    q_h[0, -1] = np.nan
    q_h[1, 3] = np.nan
    q_h[2, 0] = np.nan
    t_h[3, -1] = np.nan
    t_h[4, 4] = np.nan
    ph_h = akh[None, :] + bkh[None, :] * ps_h[:, None]

    e_hyb_m1 = diagnose_column_energy(
        t_h,
        specific_humidity=q_h,
        u=u_h,
        v=v_h,
        orography_geopotential=orog_h,
        hybrid_coefficients=(akh, bkh),
        surface_pressure=ps_h,
        skipna=True,
        axis=-1,
    )
    e_hyb_ax0 = diagnose_column_energy(
        t_h.T[None, ...],
        specific_humidity=q_h.T[None, ...],
        u=u_h.T[None, ...],
        v=v_h.T[None, ...],
        orography_geopotential=orog_h[None, :],
        hybrid_coefficients=(akh, bkh),
        surface_pressure=ps_h[None, :],
        skipna=True,
        axis=1,
    )
    e_phalf = diagnose_column_energy(
        t_h,
        specific_humidity=q_h,
        u=u_h,
        v=v_h,
        orography_geopotential=orog_h,
        half_pressures=ph_h,
        skipna=True,
        axis=-1,
    )
    for a, b, c in zip(e_hyb_m1, e_hyb_ax0, e_phalf, strict=False):
        np.testing.assert_allclose(a, b.reshape(-1), rtol=1.0e-12, atol=1.0e-6)
        np.testing.assert_allclose(a, c, rtol=1.0e-12, atol=1.0e-6)

    # 3. 1D pressure-level diagnose_column_energy fast path parity (ax=-1 vs ax=0 vs N-D, explicit & hydro, skipna)
    phi_5 = rng.uniform(0.0, 80_000.0, (ncol, nlev))
    p_full_5_nd = np.broadcast_to(p_full_1d, (ncol, nlev)).copy()
    for sk in (False, True):
        for phi_arg, phi_ax0 in [(None, None), (phi_5, phi_5.T[None, ...])]:
            e_1d_m1 = diagnose_column_energy(
                t_h[:, :nlev],
                specific_humidity=q_h[:, :nlev],
                geopotential=phi_arg,
                u=u_h[:, :nlev],
                v=v_h[:, :nlev],
                orography_geopotential=orog_h,
                pressure=p_full_1d,
                p_top=30_000.0,
                p_bottom=85_000.0,
                skipna=sk,
                axis=-1,
            )
            e_1d_ax0 = diagnose_column_energy(
                t_h[:, :nlev].T[None, ...],
                specific_humidity=q_h[:, :nlev].T[None, ...],
                geopotential=phi_ax0,
                u=u_h[:, :nlev].T[None, ...],
                v=v_h[:, :nlev].T[None, ...],
                orography_geopotential=orog_h[None, :],
                pressure=p_full_1d,
                p_top=30_000.0,
                p_bottom=85_000.0,
                skipna=sk,
                axis=1,
            )
            e_nd_ref = diagnose_column_energy(
                t_h[:, :nlev],
                specific_humidity=q_h[:, :nlev],
                geopotential=phi_arg,
                u=u_h[:, :nlev],
                v=v_h[:, :nlev],
                orography_geopotential=orog_h,
                pressure=p_full_5_nd,
                p_top=30_000.0,
                p_bottom=85_000.0,
                skipna=sk,
                axis=-1,
            )
            for a, b, c in zip(e_1d_m1, e_1d_ax0, e_nd_ref, strict=False):
                np.testing.assert_allclose(a, b.reshape(-1), rtol=1.0e-13, atol=1.0e-6)
                np.testing.assert_allclose(a, c, rtol=1.0e-13, atol=1.0e-6)

    # 4. Mixed dim order Dataset with auto-detected sp and coords["pressure"]
    ny, nx = 2, 3
    q_hyb = rng.random((nlev_h, ny, nx))
    t_hyb = 250.0 + rng.random((ny, nx, nlev_h))
    sp_2d = rng.uniform(85_000.0, 101_000.0, (ny, nx))
    ds_mix_hyb = xr.Dataset(
        {
            "q": (("hybrid", "latitude", "longitude"), q_hyb),
            "t": (("latitude", "longitude", "hybrid"), t_hyb),
            "sp": (("latitude", "longitude"), sp_2d),
        },
        coords={
            "hybrid": np.arange(1, nlev_h + 1),
            "latitude": [0.0, 10.0],
            "longitude": [10.0, 20.0, 30.0],
        },
    )
    res_mix_hyb = column_integral(
        ds_mix_hyb, variables=["q", "t"], hybrid_coefficients=(akh, bkh)
    )
    np.testing.assert_allclose(
        res_mix_hyb["t"].values,
        column_integral(
            ds_mix_hyb["t"],
            hybrid_coefficients=(akh, bkh),
            surface_pressure=ds_mix_hyb["sp"],
        ).values,
        rtol=1.0e-14,
    )

    p3d = np.broadcast_to(p_full_1d[:, None, None], (nlev, ny, nx)).copy()
    ds_mix_p = xr.Dataset(
        {
            "q": (("level", "latitude", "longitude"), rng.random((nlev, ny, nx))),
            "t": (
                ("latitude", "longitude", "level"),
                250.0 + rng.random((ny, nx, nlev)),
            ),
        },
        coords={
            "level": np.arange(nlev),
            "latitude": [0.0, 10.0],
            "longitude": [10.0, 20.0, 30.0],
            "pressure": (("level", "latitude", "longitude"), p3d, {"units": "Pa"}),
        },
    )
    res_mix_p = column_integral(ds_mix_p, variables=["q", "t"])
    np.testing.assert_allclose(
        res_mix_p["t"].values,
        column_integral(ds_mix_p["t"], pressure=ds_mix_p.coords["pressure"]).values,
        rtol=1.0e-14,
    )

    # 5. Stale CF / GRIB variable-identity attrs must be stripped on derived outputs
    grib_t_attrs = {
        "standard_name": "air_temperature",
        "long_name": "Temperature",
        "units": "K",
        "GRIB_shortName": "t",
        "GRIB_paramId": 130,
        "GRIB_units": "K",
        "GRIB_cfName": "air_temperature",
        "GRIB_cfVarName": "t",
        "GRIB_name": "Temperature",
        "GRIB_gridType": "regular_ll",
        "GRIB_pv": np.concatenate([akh, bkh]),
        "grid_mapping": "crs",
    }
    grib_q_attrs = {
        "standard_name": "specific_humidity",
        "long_name": "Specific humidity",
        "units": "kg kg-1",
        "GRIB_shortName": "q",
        "GRIB_paramId": 133,
        "GRIB_units": "kg kg**-1",
        "GRIB_cfName": "specific_humidity",
        "GRIB_cfVarName": "q",
        "GRIB_name": "Specific humidity",
        "GRIB_gridType": "regular_ll",
        "GRIB_pv": np.concatenate([akh, bkh]),
        "grid_mapping": "crs",
    }
    ds_cf = xr.Dataset(
        {
            "t": (
                ("hybrid", "latitude", "longitude"),
                250.0 + rng.random((nlev_h, ny, nx)),
                grib_t_attrs,
            ),
            "q": (
                ("hybrid", "latitude", "longitude"),
                1.0e-2 * rng.random((nlev_h, ny, nx)),
                grib_q_attrs,
            ),
            "u": (
                ("hybrid", "latitude", "longitude"),
                rng.normal(5.0, 2.0, (nlev_h, ny, nx)),
            ),
            "v": (
                ("hybrid", "latitude", "longitude"),
                rng.normal(-1.0, 2.0, (nlev_h, ny, nx)),
            ),
            "sp": (("latitude", "longitude"), sp_2d),
        },
        coords={
            "hybrid": np.arange(1, nlev_h + 1),
            "latitude": [0.0, 10.0],
            "longitude": [10.0, 20.0, 30.0],
            "crs": ((), 0, {"grid_mapping_name": "latitude_longitude"}),
        },
    )
    stale_keys = {
        "GRIB_shortName",
        "GRIB_paramId",
        "GRIB_units",
        "GRIB_cfName",
        "GRIB_cfVarName",
        "GRIB_name",
        "GRIB_pv",
    }
    ci_t = column_integral(ds_cf["t"], surface_pressure=ds_cf["sp"])
    assert "units" not in ci_t.attrs
    assert "standard_name" not in ci_t.attrs
    assert not (stale_keys & set(ci_t.attrs))
    assert ci_t.attrs["grid_mapping"] == "crs"
    assert ci_t.attrs["GRIB_gridType"] == "regular_ll"

    tcwv_cf = diagnose_tcwv(ds_cf)
    assert tcwv_cf.attrs["units"] == "kg m-2"
    assert not (stale_keys & set(tcwv_cf.attrs))

    ivt_cf = diagnose_ivt(ds_cf)
    assert "standard_name" not in ivt_cf["ivt"].attrs
    for vn in ("ivt_u", "ivt_v", "ivt"):
        assert ivt_cf[vn].attrs["units"] == "kg m-1 s-1"
        assert not (stale_keys & set(ivt_cf[vn].attrs))

    en_cf = diagnose_column_energy(ds_cf)
    for vn in ("dse", "mse", "ke"):
        assert en_cf[vn].attrs["units"] == "J m-2"
        assert "standard_name" not in en_cf[vn].attrs
        assert not (stale_keys & set(en_cf[vn].attrs))
        assert en_cf[vn].attrs["grid_mapping"] == "crs"
