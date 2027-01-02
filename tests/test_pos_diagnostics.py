from __future__ import annotations

import numpy as np
import pytest
import xarray as xr

from fullpos._vertical.diagnostics import _native_vertical_fn
from fullpos.vertical import (
    diagnose_geopotential,
    diagnose_msl,
    diagnose_relative_humidity,
    vertical_interpolate,
)

RG = 9.80665
RD = 287.0596736665907
RV = 461.5249933083879
RETV = RV / RD - 1.0
RTT = 273.16
ES_TRIPLE_POINT = 611.21


def _ifs_like_ab(nlev: int = 12) -> tuple[np.ndarray, np.ndarray]:
    eta = np.linspace(0.0, 1.0, nlev + 1, dtype=np.float64)
    bk = eta**3
    ak = 100_000.0 * (eta - bk)
    ak[0] = 0.0
    bk[0] = 0.0
    ak[-1] = 0.0
    bk[-1] = 1.0
    return ak, bk


def _hybrid_coeff_ds(ak: np.ndarray, bk: np.ndarray) -> xr.Dataset:
    return xr.Dataset(
        {
            "hyai": ("nhyi", ak),
            "hybi": ("nhyi", bk),
        }
    )


def _grib_pv(ak: np.ndarray, bk: np.ndarray) -> list[float]:
    return np.concatenate([ak, bk]).tolist()


def _make_sample_dataset(
    *,
    nlev: int = 12,
    nt: int = 2,
    nlat: int = 3,
    nlon: int = 4,
    include_surface_z: bool = False,
    dtype=np.float64,
) -> tuple[xr.Dataset, xr.DataArray, xr.DataArray, xr.Dataset]:
    ak, bk = _ifs_like_ab(nlev)
    pv_list = _grib_pv(ak, bk)

    times = np.arange(nt)
    lats = np.linspace(30.0, 60.0, nlat)
    lons = np.linspace(0.0, 90.0, nlon)
    hyb = np.arange(1, nlev + 1, dtype=np.int32)

    # Spatially & temporally varying surface pressure & orography
    t_idx = times[:, None, None]
    lat_idx = np.arange(nlat)[None, :, None]
    lon_idx = np.arange(nlon)[None, None, :]
    ps_vals = (
        92_000.0 + 9_000.0 * np.cos(0.4 * lat_idx + 0.3 * lon_idx) + 400.0 * t_idx
    ).astype(dtype)
    orog_vals = (np.maximum(0.0, 101_325.0 - ps_vals[0]) * 0.8).astype(dtype)

    sp = xr.DataArray(
        ps_vals,
        dims=("time", "latitude", "longitude"),
        coords={"time": times, "latitude": lats, "longitude": lons},
        name="sp",
        attrs={"units": "Pa"},
    )
    orog = xr.DataArray(
        orog_vals,
        dims=("latitude", "longitude"),
        coords={"latitude": lats, "longitude": lons},
        name="z",
        attrs={"units": "m**2 s**-2"},
    )

    frac = np.linspace(0.0, 1.0, nlev, dtype=np.float64)[None, :, None, None]
    t4 = np.zeros((nt, 1, 1, 1), dtype=np.float64) + 0.1 * times[:, None, None, None]
    lat4 = np.arange(nlat, dtype=np.float64)[None, None, :, None]
    lon4 = np.arange(nlon, dtype=np.float64)[None, None, None, :]
    t_vals = (210.0 + 78.0 * frac + 2.0 * np.sin(0.5 * lat4 + 0.3 * lon4) + t4).astype(
        dtype
    )
    q_vals = (
        0.011 * (frac**3) * (1.0 + 0.1 * np.cos(0.4 * lon4) + 0.01 * lat4 + 0.01 * t4)
    ).astype(dtype)
    u_vals = (
        35.0 * (1.0 - frac)
        + 3.0 * np.cos(0.3 * lat4)
        + 0.5 * np.sin(0.2 * lon4)
        + 0.2 * t4
    ).astype(dtype)
    v_vals = (
        -8.0 * frac + 2.0 * np.sin(0.4 * lon4) + 0.3 * np.cos(0.3 * lat4) + 0.1 * t4
    ).astype(dtype)
    # Monotonic positive NH PV profile (top high -> bottom low)
    pv_vals = (
        8.0e-6 * (1.0 - 0.9 * frac)
        + 0.2e-6 * np.sin(0.2 * lon4)
        + 0.05e-6 * lat4
        + 0.0 * t4
    ).astype(dtype)

    coords_4d = {"time": times, "hybrid": hyb, "latitude": lats, "longitude": lons}
    common_attrs = {"GRIB_pv": pv_list}

    data_vars: dict[str, xr.DataArray] = {
        "t": xr.DataArray(
            t_vals,
            dims=("time", "hybrid", "latitude", "longitude"),
            coords=coords_4d,
            attrs={**common_attrs, "units": "K"},
        ),
        "q": xr.DataArray(
            q_vals,
            dims=("time", "hybrid", "latitude", "longitude"),
            coords=coords_4d,
            attrs={**common_attrs, "units": "kg kg**-1"},
        ),
        "u": xr.DataArray(
            u_vals,
            dims=("time", "hybrid", "latitude", "longitude"),
            coords=coords_4d,
            attrs={**common_attrs, "units": "m s**-1"},
        ),
        "v": xr.DataArray(
            v_vals,
            dims=("time", "hybrid", "latitude", "longitude"),
            coords=coords_4d,
            attrs={**common_attrs, "units": "m s**-1"},
        ),
        "pv": xr.DataArray(
            pv_vals,
            dims=("time", "hybrid", "latitude", "longitude"),
            coords=coords_4d,
            attrs={**common_attrs, "units": "K m**2 kg**-1 s**-1"},
        ),
    }
    if include_surface_z:
        data_vars["z"] = orog

    return xr.Dataset(data_vars), sp, orog, _hybrid_coeff_ds(ak, bk)


def _es_ecmwf(t: float, water_only: bool) -> float:
    ew = ES_TRIPLE_POINT * np.exp(17.502 * (t - RTT) / (t - 32.19))
    if water_only:
        return float(ew)
    ei = ES_TRIPLE_POINT * np.exp(22.587 * (t - RTT) / (t + 0.7))
    rtice = RTT - 23.0
    alpha = min(1.0, ((max(t, rtice) - rtice) / 23.0) ** 2)
    return float(alpha * ew + (1.0 - alpha) * ei)


# ---------------------------------------------------------------------------
# 1. Direct PyO3 bindings (C & Fortran layout, f32 & f64)
# ---------------------------------------------------------------------------


def test_native_ppgeop_and_column_ppgeop_layouts_and_dtypes():
    pressure_ppgeop = _native_vertical_fn("pressure_ppgeop")
    column_pressure_ppgeop = _native_vertical_fn("column_pressure_ppgeop")

    ak, bk = _ifs_like_ab(10)
    ps = np.array([101325.0, 86000.0, 95000.0], dtype=np.float64)
    orog = np.array([0.0, 1400.0 * RG, 500.0 * RG], dtype=np.float64)
    temp = np.full((3, 10), 265.0, dtype=np.float64)
    q = np.full((3, 10), 0.008, dtype=np.float64)
    levels = np.array([25000.0, 50000.0, 85000.0, 105000.0], dtype=np.float64)

    z_c = pressure_ppgeop(temp, ak, bk, ps, orog, levels, q, False)
    z_f = pressure_ppgeop(
        np.asfortranarray(temp), ak, bk, ps, orog, levels, np.asfortranarray(q), False
    )
    np.testing.assert_allclose(z_f, z_c, rtol=0.0, atol=1e-12)

    gh_c = pressure_ppgeop(temp, ak, bk, ps, orog, levels, q, True)
    np.testing.assert_allclose(gh_c, z_c / RG, rtol=0.0, atol=1e-11)

    targets = np.broadcast_to(levels, (3, levels.size)).copy()
    z_col_c = column_pressure_ppgeop(temp, ak, bk, ps, orog, targets, q, False)
    z_col_f = column_pressure_ppgeop(
        np.asfortranarray(temp),
        ak,
        bk,
        ps,
        orog,
        np.asfortranarray(targets),
        np.asfortranarray(q),
        False,
    )
    np.testing.assert_array_equal(z_col_c, z_c)
    np.testing.assert_array_equal(z_col_f, z_c)

    # f32 dispatch preserves float32 dtype and matches f64 closely
    z_32 = pressure_ppgeop(
        temp.astype(np.float32), ak, bk, ps, orog, levels, q.astype(np.float32), False
    )
    assert z_32.dtype == np.float32
    np.testing.assert_allclose(z_32, z_c, rtol=1e-5, atol=1e-1)


def test_native_msl_and_gprh_bindings():
    diagnose_msl_pressure = _native_vertical_fn("diagnose_msl_pressure")
    diagnose_rh = _native_vertical_fn("diagnose_relative_humidity")

    ps = np.array([101325.0, 85000.0, 70000.0], dtype=np.float64)
    orog = np.array([0.0, 1500.0 * RG, 2800.0 * RG], dtype=np.float64)
    ts = np.array([288.0, 275.0, 240.0], dtype=np.float64)

    msl = diagnose_msl_pressure(ps, orog, ts, None, None, False)
    assert msl[0] == ps[0]
    assert np.all(msl[1:] > ps[1:])

    msl32 = diagnose_msl_pressure(
        ps.astype(np.float32), orog.astype(np.float32), ts.astype(np.float32)
    )
    assert msl32.dtype == np.float32
    np.testing.assert_allclose(msl32, msl, rtol=0.0, atol=5e-2)

    # GPRH with 1D pressure, 2D F-contiguous pressure, and hybrid (ak, bk, ps)
    ak, bk = _ifs_like_ab(6)
    t_arr = np.tile(np.array([220.0, 240.0, 255.0, 270.0, 280.0, 290.0]), (3, 1))
    q_arr = np.tile(np.array([1e-5, 1e-4, 6e-4, 2e-3, 5e-3, 1e-2]), (3, 1))
    p_1d = np.array([15000.0, 30000.0, 50000.0, 70000.0, 85000.0, 100000.0])
    p_2d = np.broadcast_to(p_1d, (3, 6)).copy()

    rh_1d = diagnose_rh(t_arr, q_arr, p_1d, None, None, None, False, True, 0.0, 1.0)
    rh_2d_f = diagnose_rh(
        np.asfortranarray(t_arr),
        np.asfortranarray(q_arr),
        np.asfortranarray(p_2d),
        None,
        None,
        None,
        False,
        True,
        0.0,
        1.0,
    )
    np.testing.assert_array_equal(rh_1d, rh_2d_f)

    rh_hyb = diagnose_rh(t_arr, q_arr, None, ak, bk, ps, False, True, 0.0, 1.0)
    assert rh_hyb.shape == t_arr.shape
    assert np.all((rh_hyb >= 0.0) & (rh_hyb <= 1.0))

    rh_hyb32 = diagnose_rh(
        t_arr.astype(np.float32),
        q_arr.astype(np.float32),
        None,
        ak,
        bk,
        ps,
        False,
        True,
        0.0,
        1.0,
    )
    assert rh_hyb32.dtype == np.float32
    np.testing.assert_allclose(rh_hyb32, rh_hyb, rtol=0.0, atol=1e-6)

    with pytest.raises(ValueError, match="either `pressure` OR hybrid"):
        diagnose_rh(t_arr, q_arr)


# ---------------------------------------------------------------------------
# 2. High-level `diagnose_geopotential`
# ---------------------------------------------------------------------------


def test_diagnose_geopotential_hydrostatic_moist_lnsp_chunks_and_f32():
    ds, sp, orog, coeffs = _make_sample_dataset(nlev=64, nt=2, nlat=3, nlon=4)
    t_iso = xr.full_like(ds["t"], 260.0)
    q_const = xr.full_like(ds["q"], 0.010)
    levels = [20000.0, 40000.0, 60000.0, 80000.0, 105000.0]

    z_dry = diagnose_geopotential(
        t_iso,
        levels=levels,
        surface_pressure=sp,
        orography_geopotential=orog,
        hybrid_coefficients=coeffs,
    )
    gh_dry = diagnose_geopotential(
        t_iso,
        levels=levels,
        surface_pressure=sp,
        orography_geopotential=orog,
        hybrid_coefficients=coeffs,
        height=True,
    )
    assert z_dry.name == "z"
    assert z_dry.attrs["units"] == "m**2 s**-2"
    assert gh_dry.name == "gh"
    assert gh_dry.attrs["units"] == "m"
    assert z_dry.dims == ("time", "pressure", "latitude", "longitude")
    np.testing.assert_allclose(gh_dry.values, z_dry.values / RG, rtol=0.0, atol=1e-11)

    # Hydrostatic slope dz/d(ln p) ≈ -R_d * T for interior above-surface levels (L64)
    for k in range(3):
        dz = z_dry.isel(pressure=k + 1).values - z_dry.isel(pressure=k).values
        dlnp = np.log(levels[k + 1] / levels[k])
        np.testing.assert_allclose(dz / dlnp, -RD * 260.0, rtol=2e-3, atol=0.0)

    # Underground 1050 hPa is below surface orography everywhere
    assert np.all(z_dry.sel(pressure=105000.0).values < orog.values[None, :, :])

    # Moist R = RD + (RV - RD) * q
    z_moist = diagnose_geopotential(
        t_iso,
        levels=levels,
        surface_pressure=sp,
        orography_geopotential=orog,
        specific_humidity=q_const,
        hybrid_coefficients=coeffs,
    )
    r_moist = RD + (RV - RD) * 0.010
    dz_m = z_moist.isel(pressure=2).values - z_moist.isel(pressure=1).values
    dlnp_m = np.log(levels[2] / levels[1])
    np.testing.assert_allclose(dz_m / dlnp_m, -r_moist * 260.0, rtol=2e-3, atol=0.0)
    assert np.all(
        z_moist.sel(pressure=40000.0).values > z_dry.sel(pressure=40000.0).values
    )

    # lnsp equivalence and leading chunking equivalence
    lnsp = xr.apply_ufunc(np.log, sp).rename("lnsp")
    z_lnsp_chunked = diagnose_geopotential(
        t_iso,
        levels=levels,
        surface_pressure=lnsp,
        orography_geopotential=orog,
        specific_humidity=q_const,
        hybrid_coefficients=coeffs,
        chunks={"time": 1},
    )
    np.testing.assert_allclose(
        z_lnsp_chunked.values, z_moist.values, rtol=0.0, atol=1e-9
    )

    # f32 preservation
    z_32 = diagnose_geopotential(
        t_iso.astype(np.float32),
        levels=levels,
        surface_pressure=sp,
        orography_geopotential=orog,
        specific_humidity=q_const.astype(np.float32),
        hybrid_coefficients=coeffs,
    )
    assert z_32.dtype == np.float32
    np.testing.assert_allclose(z_32.values, z_moist.values, rtol=1e-5, atol=1e-1)


# ---------------------------------------------------------------------------
# 3. High-level `diagnose_msl`
# ---------------------------------------------------------------------------


def test_diagnose_msl_surface_and_hybrid_ctstar_qnh_and_f32():
    ds, sp, orog, coeffs = _make_sample_dataset(nlev=12, nt=2, nlat=3, nlon=4)

    # Zero orography -> exact surface pressure identity
    zero_orog = xr.zeros_like(orog)
    msl_sea = diagnose_msl(
        sp,
        orography_geopotential=zero_orog,
        temperature=ds["t"].isel(hybrid=-1, drop=True),
    )
    assert msl_sea.name == "msl"
    assert msl_sea.attrs["vertical_native_path"] == "PPPMER"
    np.testing.assert_array_equal(msl_sea.values, sp.values)

    # 3D hybrid temperature triggers CTSTAR + PPPMER
    msl_hyb = diagnose_msl(
        sp,
        orography_geopotential=orog,
        temperature=ds["t"],
        hybrid_coefficients=coeffs,
    )
    assert msl_hyb.attrs["vertical_native_path"] == "CTSTAR/PPPMER"
    assert np.all(msl_hyb.values >= sp.values)

    # Chunking and lnsp equivalence
    lnsp = xr.apply_ufunc(np.log, sp).rename("lnsp")
    msl_chunked = diagnose_msl(
        lnsp,
        orography_geopotential=orog,
        temperature=ds["t"],
        hybrid_coefficients=coeffs,
        chunks={"time": 1},
    )
    np.testing.assert_allclose(msl_chunked.values, msl_hyb.values, rtol=0.0, atol=1e-8)

    # QNH mode
    qnh = diagnose_msl(
        sp,
        orography_geopotential=orog,
        temperature=ds["t"],
        hybrid_coefficients=coeffs,
        qnh=True,
    )
    assert qnh.name == "qnh"
    assert qnh.attrs["diagnostic"] == "qnh"
    assert np.all(qnh.values >= sp.values)

    # f32 preservation
    msl32 = diagnose_msl(
        sp.astype(np.float32),
        orography_geopotential=orog.astype(np.float32),
        temperature=ds["t"].isel(hybrid=-1, drop=True).astype(np.float32),
    )
    assert msl32.dtype == np.float32


# ---------------------------------------------------------------------------
# 4. High-level `diagnose_relative_humidity`
# ---------------------------------------------------------------------------


def test_diagnose_relative_humidity_hybrid_pressure_ice_clip_and_percent():
    ds, sp, _orog, coeffs = _make_sample_dataset(nlev=12, nt=2, nlat=3, nlon=4)

    # 1. Hybrid model levels (zero 3D pressure allocation path)
    rh_hyb = diagnose_relative_humidity(
        ds["t"],
        ds["q"],
        surface_pressure=sp,
        hybrid_coefficients=coeffs,
    )
    assert rh_hyb.name == "r"
    assert rh_hyb.dims == ds["t"].dims
    assert rh_hyb.attrs["units"] == "1"
    assert rh_hyb.attrs["vertical_native_path"] == "GPRH"
    assert np.all((rh_hyb.values >= 0.0) & (rh_hyb.values <= 1.0))

    rh_hyb_chunked = diagnose_relative_humidity(
        ds["t"],
        ds["q"],
        surface_pressure=sp,
        hybrid_coefficients=coeffs,
        chunks={"time": 1},
    )
    np.testing.assert_array_equal(rh_hyb_chunked.values, rh_hyb.values)

    # 2. Pressure-level DataArray (Pa and auto-converted isobaricInhPa)
    p_pa = np.array([30000.0, 50000.0, 85000.0, 100000.0])
    t_vals = np.array([235.0, 258.0, 278.0, 293.0])
    q_sat_m = np.array(
        [
            _es_ecmwf(t, False) / (p * (RETV + 1.0) - RETV * _es_ecmwf(t, False))
            for t, p in zip(t_vals, p_pa, strict=False)
        ]
    )
    t_pl = xr.DataArray(
        t_vals[:, None], dims=("pressure", "point"), coords={"pressure": p_pa}
    )
    q_pl = xr.DataArray(
        q_sat_m[:, None], dims=("pressure", "point"), coords={"pressure": p_pa}
    )

    rh_sat = diagnose_relative_humidity(t_pl, q_pl, clip=False)
    np.testing.assert_allclose(rh_sat.values[:, 0], 1.0, rtol=0.0, atol=1e-13)

    # Mixed-phase vs water_only at cold -38 C (235 K): es_ice < es_water => rh_mixed > rh_water
    rh_water = diagnose_relative_humidity(t_pl, q_pl, water_only=True, clip=False)
    assert rh_sat.values[0, 0] > rh_water.values[0, 0] + 0.15
    np.testing.assert_allclose(
        rh_sat.values[3, 0], rh_water.values[3, 0], rtol=0.0, atol=1e-14
    )

    # isobaricInhPa auto-conversion from hPa -> Pa
    t_hpa = xr.DataArray(
        t_vals[:, None],
        dims=("isobaricInhPa", "point"),
        coords={"isobaricInhPa": p_pa / 100.0},
    )
    q_hpa = xr.DataArray(
        q_sat_m[:, None],
        dims=("isobaricInhPa", "point"),
        coords={"isobaricInhPa": p_pa / 100.0},
    )
    rh_hpa = diagnose_relative_humidity(t_hpa, q_hpa, clip=False)
    np.testing.assert_allclose(rh_hpa.values, rh_sat.values, rtol=0.0, atol=1e-13)

    # Supersaturation unclipped vs clipped & percent=True
    rh_super = diagnose_relative_humidity(t_pl, 1.3 * q_pl, clip=False)
    assert np.all(rh_super.values > 1.25)
    rh_clipped_pct = diagnose_relative_humidity(
        t_pl, 1.3 * q_pl, clip=True, percent=True
    )
    assert rh_clipped_pct.attrs["units"] == "%"
    np.testing.assert_allclose(rh_clipped_pct.values, 100.0, rtol=0.0, atol=1e-12)

    # Explicit 1D pressure & f32 preservation
    rh_32 = diagnose_relative_humidity(
        t_pl.astype(np.float32),
        (0.6 * q_pl).astype(np.float32),
        pressure=p_pa,
    )
    assert rh_32.dtype == np.float32
    np.testing.assert_allclose(rh_32.values, 0.6, rtol=1e-2, atol=1e-2)


# ---------------------------------------------------------------------------
# 5. Seamless `vertical_interpolate` integration across ALL targets
# ---------------------------------------------------------------------------


def test_vertical_interpolate_pressure_derived_z_gh_r_rh_and_no_shadowing():
    ds, sp, orog, coeffs = _make_sample_dataset(
        nlev=12, nt=2, nlat=3, nlon=4, include_surface_z=True
    )
    p_levels = [30000.0, 50000.0, 85000.0]

    # Mixed source + derived (explicit orography_geopotential overrides 2D 'z' to diagnose 3D 'z'!)
    out = vertical_interpolate(
        ds,
        target="pressure",
        levels=p_levels,
        variables=["t", "u", "v", "q", "z", "gh", "r", "rh"],
        surface_pressure=sp,
        orography_geopotential=orog,
        hybrid_coefficients=coeffs,
    )
    assert set(out.data_vars) == {"t", "u", "v", "q", "z", "gh", "r", "rh"}
    assert out["t"].attrs["vertical_native_path"] == "APACHE"
    assert out["z"].attrs["vertical_native_path"] == "GPHPRE/GPGEO/PPGEOP"
    assert out["r"].attrs["vertical_native_path"] == "GPRH + PPINIT/PPFLEV/PPQ"
    np.testing.assert_allclose(
        out["gh"].values, out["z"].values / RG, rtol=0.0, atol=1e-11
    )
    np.testing.assert_array_equal(out["r"].values, out["rh"].values)
    assert np.all(np.isfinite(out["z"].values))
    assert np.all((out["r"].values >= 0.0) & (out["r"].values <= 1.0))

    # Matches standalone diagnose_geopotential bit-for-bit
    z_direct = diagnose_geopotential(
        ds["t"],
        levels=p_levels,
        surface_pressure=sp,
        orography_geopotential=orog,
        specific_humidity=ds["q"],
        hybrid_coefficients=coeffs,
    )
    np.testing.assert_array_equal(out["z"].values, z_direct.values)

    # Derived-only selection with 2D 'orog' in Dataset (auto-detected without explicit kwarg!)
    ds_orog = ds.drop_vars("z").assign(orog=orog)
    out_only = vertical_interpolate(
        ds_orog,
        target="pressure",
        levels=p_levels,
        variables=["z", "gh", "r"],
        surface_pressure=sp,
        hybrid_coefficients=coeffs,
    )
    assert set(out_only.data_vars) == {"z", "gh", "r"}
    np.testing.assert_array_equal(out_only["z"].values, out["z"].values)
    np.testing.assert_array_equal(out_only["r"].values, out["r"].values)

    # 2D 'z' in Dataset also auto-feeds derived 'gh' without explicit orography_geopotential kwarg
    out_gh_auto = vertical_interpolate(
        ds,
        target="pressure",
        levels=p_levels,
        variables=["t", "gh"],
        surface_pressure=sp,
        hybrid_coefficients=coeffs,
    )
    np.testing.assert_array_equal(out_gh_auto["gh"].values, out["gh"].values)

    # Explicit 3D hybrid 'z' in Dataset MUST NOT be shadowed by PPGEOP!
    ds_explicit = ds.drop_vars("z").assign(
        z=xr.full_like(ds["t"], 12345.0),
        r=xr.full_like(ds["q"], 0.42),
    )
    out_explicit = vertical_interpolate(
        ds_explicit,
        target="pressure",
        levels=p_levels,
        variables=["t", "z", "r"],
        surface_pressure=sp,
        hybrid_coefficients=coeffs,
    )
    np.testing.assert_allclose(out_explicit["z"].values, 12345.0, rtol=0.0, atol=1e-10)
    np.testing.assert_allclose(out_explicit["r"].values, 0.42, rtol=0.0, atol=1e-12)

    # Unknown variable still raises KeyError
    with pytest.raises(KeyError, match="variables not found"):
        vertical_interpolate(
            ds,
            target="pressure",
            levels=p_levels,
            variables=["t", "nonexistent_var"],
            surface_pressure=sp,
            hybrid_coefficients=coeffs,
        )


def test_vertical_interpolate_derived_across_all_other_targets():
    ds, sp, orog, coeffs = _make_sample_dataset(nlev=32, nt=1, nlat=3, nlon=4)

    # 1. potential_temperature
    out_th = vertical_interpolate(
        ds,
        target="potential_temperature",
        levels=[305.0, 330.0],
        variables=["t", "z", "gh", "r"],
        surface_pressure=sp,
        orography_geopotential=orog,
        hybrid_coefficients=coeffs,
    )
    assert set(out_th.data_vars) == {"t", "z", "gh", "r"}
    assert "potential_temperature" in out_th["z"].dims
    np.testing.assert_allclose(
        out_th["gh"].values, out_th["z"].values / RG, rtol=0.0, atol=1e-11
    )
    assert np.all(
        out_th["z"].isel(potential_temperature=1).values
        > out_th["z"].isel(potential_temperature=0).values
    )
    assert np.all((out_th["r"].values >= 0.0) & (out_th["r"].values <= 1.0))

    # 2. temperature
    out_temp = vertical_interpolate(
        ds,
        target="temperature",
        levels=[240.0, 265.0],
        variables=["q", "z", "gh", "rh"],
        surface_pressure=sp,
        orography_geopotential=orog,
        hybrid_coefficients=coeffs,
    )
    assert set(out_temp.data_vars) == {"q", "z", "gh", "rh"}
    assert "temperature" in out_temp["z"].dims
    np.testing.assert_allclose(
        out_temp["gh"].values, out_temp["z"].values / RG, rtol=0.0, atol=1e-11
    )
    assert np.all(
        out_temp["z"].isel(temperature=0).values
        > out_temp["z"].isel(temperature=1).values
    )

    # 3. height_above_sea -> hydrostatic round-trip consistency: gh(height_above_sea=h) ≈ h!
    h_sea = [2000.0, 5000.0]
    out_has = vertical_interpolate(
        ds,
        target="height_above_sea",
        levels=h_sea,
        variables=["t", "z", "gh", "r"],
        surface_pressure=sp,
        orography_geopotential=orog,
        hybrid_coefficients=coeffs,
    )
    assert set(out_has.data_vars) == {"t", "z", "gh", "r"}
    np.testing.assert_allclose(
        out_has["gh"].sel(height_above_sea=2000.0).values, 2000.0, rtol=0.0, atol=5.0
    )
    np.testing.assert_allclose(
        out_has["gh"].sel(height_above_sea=5000.0).values, 5000.0, rtol=0.0, atol=5.0
    )

    # 4. height_above_orography & flight_level
    out_hao = vertical_interpolate(
        ds,
        target="height_above_orography",
        levels=[1000.0, 3000.0],
        variables=["z", "gh", "r"],
        surface_pressure=sp,
        orography_geopotential=orog,
        hybrid_coefficients=coeffs,
    )
    np.testing.assert_allclose(
        out_hao["gh"].sel(height_above_orography=1000.0).values,
        orog.values[None, :, :] / RG + 1000.0,
        rtol=0.0,
        atol=5.0,
    )

    out_fl = vertical_interpolate(
        ds,
        target="flight_level",
        levels=[150, 250],
        variables=["t", "gh", "r"],
        surface_pressure=sp,
        orography_geopotential=orog,
        hybrid_coefficients=coeffs,
    )
    np.testing.assert_allclose(
        out_fl["gh"].sel(flight_level=150).values, 150 * 30.48, rtol=0.0, atol=5.0
    )

    # 5. potential_vorticity
    out_pv = vertical_interpolate(
        ds,
        target="potential_vorticity",
        levels=[2.0e-6, 4.0e-6],
        variables=["t", "z", "gh", "r"],
        surface_pressure=sp,
        orography_geopotential=orog,
        hybrid_coefficients=coeffs,
    )
    assert set(out_pv.data_vars) == {"t", "z", "gh", "r"}
    assert "potential_vorticity" in out_pv["z"].dims
    np.testing.assert_allclose(
        out_pv["gh"].values, out_pv["z"].values / RG, rtol=0.0, atol=1e-11
    )

    # 6. model_level (CDCONF='M' identity copy for derived 'r' + PPGEOP 'z'/'gh')
    out_ml = vertical_interpolate(
        ds,
        target="model_level",
        variables=["t", "z", "gh", "r"],
        surface_pressure=sp,
        orography_geopotential=orog,
        hybrid_coefficients=coeffs,
    )
    assert set(out_ml.data_vars) == {"t", "z", "gh", "r"}
    assert out_ml["r"].attrs["vertical_native_path"] == "GPRH + CDCONF=M identity"
    rh_direct = diagnose_relative_humidity(
        ds["t"], ds["q"], surface_pressure=sp, hybrid_coefficients=coeffs
    )
    np.testing.assert_array_equal(out_ml["r"].values, rh_direct.values)


def test_vertical_interpolate_derived_validation_errors():
    ds, sp, _orog, coeffs = _make_sample_dataset(nlev=8, nt=1, nlat=2, nlon=2)

    with pytest.raises(ValueError, match="orography_geopotential is required"):
        vertical_interpolate(
            ds,
            target="pressure",
            levels=[50000.0],
            variables=["t", "z"],
            surface_pressure=sp,
            hybrid_coefficients=coeffs,
        )

    with pytest.raises(ValueError, match="specific_humidity is required"):
        vertical_interpolate(
            ds.drop_vars("q"),
            target="pressure",
            levels=[50000.0],
            variables=["t", "r"],
            surface_pressure=sp,
            hybrid_coefficients=coeffs,
        )


def test_derived_column_pressure_ppgeop_preserves_float32_and_f64_parity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from fullpos.native import get_native_module

    ds_f64, sp, orog, coeffs = _make_sample_dataset(nlev=12, nt=2, nlat=3, nlon=4)
    # Inject a NaN column to verify equal_nan=True parity across all paths
    ds_f64["t"].values[0, 3, 0, 0] = np.nan
    ds_f64["q"].values[0, 3, 0, 0] = np.nan

    ds_f32 = xr.Dataset(
        {k: v.astype(np.float32) for k, v in ds_f64.data_vars.items()},
        coords=ds_f64.coords,
    )
    ds_f32_no_q = ds_f32.drop_vars("q")

    native = get_native_module()
    orig_col_ppgeop = native.column_pressure_ppgeop
    seen_dtypes: list[tuple[np.dtype, np.dtype | None]] = []

    def _spy_col_ppgeop(t_arr, ak, bk, ps_arr, orog_arr, tp, q_arr, *args, **kwargs):
        seen_dtypes.append(
            (
                np.asarray(t_arr).dtype,
                None if q_arr is None else np.asarray(q_arr).dtype,
            )
        )
        return orig_col_ppgeop(
            t_arr, ak, bk, ps_arr, orog_arr, tp, q_arr, *args, **kwargs
        )

    monkeypatch.setattr(native, "column_pressure_ppgeop", _spy_col_ppgeop)

    # 1. Eager, streaming, and lazy Dask preserve float32 (with q and q=None, z and gh)
    for target, extra_kwargs in (
        ("model_level", {}),
        ("height_above_sea", {"levels": [1000.0, 4000.0]}),
    ):
        for src_ds, expected_q_dtype in (
            (ds_f32, np.dtype(np.float32)),
            (ds_f32_no_q, None),
        ):
            seen_dtypes.clear()
            out_eager = vertical_interpolate(
                src_ds,
                target=target,
                variables=["z", "gh"],
                surface_pressure=sp,
                orography_geopotential=orog,
                hybrid_coefficients=coeffs,
                auto_stream=False,
                **extra_kwargs,
            )
            assert seen_dtypes == [
                (np.dtype(np.float32), expected_q_dtype),
                (np.dtype(np.float32), expected_q_dtype),
            ]
            for name in ("z", "gh"):
                assert out_eager[name].dtype == np.float32

            out_stream = vertical_interpolate(
                src_ds,
                target=target,
                variables=["z", "gh"],
                surface_pressure=sp,
                orography_geopotential=orog,
                hybrid_coefficients=coeffs,
                chunks={"time": 1},
                auto_stream=True,
                **extra_kwargs,
            )
            for name in ("z", "gh"):
                assert out_stream[name].dtype == np.float32
                np.testing.assert_allclose(
                    out_stream[name].values,
                    out_eager[name].values,
                    rtol=1e-6,
                    atol=1e-4,
                    equal_nan=True,
                )

            seen_dtypes.clear()
            out_lazy = vertical_interpolate(
                src_ds.chunk({"time": 1}),
                target=target,
                variables=["z", "gh"],
                surface_pressure=sp,
                orography_geopotential=orog,
                hybrid_coefficients=coeffs,
                **extra_kwargs,
            )
            for name in ("z", "gh"):
                assert out_lazy[name].dtype == np.float32
                assert out_lazy[name].data._meta.dtype == np.float32
            computed = out_lazy.compute()
            assert seen_dtypes
            assert all(
                pair == (np.dtype(np.float32), expected_q_dtype) for pair in seen_dtypes
            )
            for name in ("z", "gh"):
                assert computed[name].dtype == np.float32
                np.testing.assert_allclose(
                    computed[name].values,
                    out_eager[name].values,
                    rtol=1e-6,
                    atol=1e-4,
                    equal_nan=True,
                )

    # 2. float64, mixed f32/f64, and f16 promote to float64 with exact f64 parity
    mixed_cases = [
        ("f64", ds_f64["t"], ds_f64["q"]),
        ("t32_q64", ds_f32["t"], ds_f64["q"]),
        ("t64_q32", ds_f64["t"], ds_f32["q"]),
        ("f16", ds_f64["t"].astype(np.float16), ds_f64["q"].astype(np.float16)),
    ]
    for _label, t_in, q_in in mixed_cases:
        ds_case = xr.Dataset({"t": t_in, "q": q_in}, coords=ds_f64.coords)
        ds_ref = xr.Dataset(
            {"t": t_in.astype(np.float64), "q": q_in.astype(np.float64)},
            coords=ds_f64.coords,
        )
        ref = vertical_interpolate(
            ds_ref,
            target="height_above_sea",
            levels=[1000.0, 4000.0],
            variables=["z", "gh"],
            surface_pressure=sp,
            orography_geopotential=orog,
            hybrid_coefficients=coeffs,
            auto_stream=False,
        )
        seen_dtypes.clear()
        got_eager = vertical_interpolate(
            ds_case,
            target="height_above_sea",
            levels=[1000.0, 4000.0],
            variables=["z", "gh"],
            surface_pressure=sp,
            orography_geopotential=orog,
            hybrid_coefficients=coeffs,
            auto_stream=False,
        )
        assert seen_dtypes == [
            (np.dtype(np.float64), np.dtype(np.float64)),
            (np.dtype(np.float64), np.dtype(np.float64)),
        ]
        got_lazy = vertical_interpolate(
            ds_case.chunk({"time": 1}),
            target="height_above_sea",
            levels=[1000.0, 4000.0],
            variables=["z", "gh"],
            surface_pressure=sp,
            orography_geopotential=orog,
            hybrid_coefficients=coeffs,
        )
        for name in ("z", "gh"):
            assert got_eager[name].dtype == np.float64
            assert got_lazy[name].dtype == np.float64
            assert got_lazy[name].data._meta.dtype == np.float64
            np.testing.assert_allclose(
                got_eager[name].values,
                ref[name].values,
                rtol=1e-11,
                atol=1e-12,
                equal_nan=True,
            )
            got_lazy_val = got_lazy[name].compute()
            assert got_lazy_val.dtype == np.float64
            np.testing.assert_allclose(
                got_lazy_val.values,
                ref[name].values,
                rtol=1e-11,
                atol=1e-12,
                equal_nan=True,
            )

    # 3. Empty chunks (eager and lazy Dask) preserve expected dtype and Dask meta
    for src_ds, expected_dtype in (
        (ds_f32, np.dtype(np.float32)),
        (ds_f32_no_q, np.dtype(np.float32)),
        (ds_f64, np.dtype(np.float64)),
    ):
        empty_ds = src_ds.isel(time=slice(0, 0))
        out_empty_eager = vertical_interpolate(
            empty_ds,
            target="model_level",
            variables=["z", "gh"],
            surface_pressure=sp,
            orography_geopotential=orog,
            hybrid_coefficients=coeffs,
        )
        out_empty_lazy = vertical_interpolate(
            empty_ds.chunk({"time": 1}),
            target="model_level",
            variables=["z", "gh"],
            surface_pressure=sp,
            orography_geopotential=orog,
            hybrid_coefficients=coeffs,
        )
        for name in ("z", "gh"):
            assert out_empty_eager[name].dtype == expected_dtype
            assert out_empty_lazy[name].dtype == expected_dtype
            assert out_empty_lazy[name].data._meta.dtype == expected_dtype
            comp = out_empty_lazy[name].compute()
            assert comp.dtype == expected_dtype
            assert comp.shape == out_empty_eager[name].shape
