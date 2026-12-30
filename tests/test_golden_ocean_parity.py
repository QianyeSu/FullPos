"""Offline parity gates against external gsw (TEOS-10) and xgcm (Arakawa-C) Golden fixtures."""

from __future__ import annotations

import functools
import pathlib
import sys
from typing import Any

import numpy as np
import pytest

sys.dont_write_bytecode = True

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
TOOLS_DIR = REPO_ROOT / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from golden_reference import MAX_GOLDEN_FIXTURE_BYTES, load_golden_fixture  # noqa: E402

FIXTURE_PATH = REPO_ROOT / "tests" / "fixtures" / "golden" / "ocean_gsw_xgcm_v1.json"


def _has_native_backend() -> bool:
    try:
        import fullpos._fullpos_rs  # noqa: F401

        return True
    except ImportError:
        return False


@functools.cache
def _load_cases() -> dict[str, Any]:
    return load_golden_fixture(FIXTURE_PATH)["cases"]


def _build_cgrid_from_case(case: dict[str, Any]):
    import fullpos as fp

    g = case["grid"]
    return fp.ArakawaCGrid(
        np.asarray(g["t_lat"], dtype=np.float64),
        np.asarray(g["t_lon"], dtype=np.float64),
        u_lat=np.asarray(g["u_lat"], dtype=np.float64),
        u_lon=np.asarray(g["u_lon"], dtype=np.float64),
        v_lat=np.asarray(g["v_lat"], dtype=np.float64),
        v_lon=np.asarray(g["v_lon"], dtype=np.float64),
        f_lat=np.asarray(g["f_lat"], dtype=np.float64),
        f_lon=np.asarray(g["f_lon"], dtype=np.float64),
        e1t=np.asarray(g["e1t"], dtype=np.float64),
        e2t=np.asarray(g["e2t"], dtype=np.float64),
        e1u=np.asarray(g["e1u"], dtype=np.float64),
        e2u=np.asarray(g["e2u"], dtype=np.float64),
        e1v=np.asarray(g["e1v"], dtype=np.float64),
        e2v=np.asarray(g["e2v"], dtype=np.float64),
        e1f=np.asarray(g["e1f"], dtype=np.float64),
        e2f=np.asarray(g["e2f"], dtype=np.float64),
        tmask=np.asarray(g["tmask"], dtype=bool),
        umask=np.asarray(g["umask"], dtype=bool),
        vmask=np.asarray(g["vmask"], dtype=bool),
        fmask=np.asarray(g["fmask"], dtype=bool),
        periodic_x=bool(g["periodic_x"]),
        north_fold=str(g["north_fold"]),
    )


def test_ocean_gsw_xgcm_golden_fixture_valid() -> None:
    assert FIXTURE_PATH.is_file(), f"Missing Golden fixture: {FIXTURE_PATH}"
    assert FIXTURE_PATH.stat().st_size <= MAX_GOLDEN_FIXTURE_BYTES
    payload = load_golden_fixture(FIXTURE_PATH)
    prov = payload["provenance"]
    assert prov["schema_version"] == 1
    assert "gsw-" in prov["upstream_version"]
    assert "xgcm-" in prov["upstream_version"]
    assert prov["generated_by"] == "tools/golden_drivers/gen_ocean_gsw_xgcm.py"


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_golden_gsw_eos_parity(dtype: type[np.floating]) -> None:
    """Verify TEOS-10 (Roquet 2015) exact parity against gsw and document EOS-80/JM95 bounds."""
    if not _has_native_backend():
        pytest.skip("compiled fullpos._fullpos_rs extension not available")
    xr = pytest.importorskip("xarray")
    pytest.importorskip("dask.array")
    import fullpos as fp

    dt = np.dtype(dtype)
    is_f32 = dt == np.float32
    rtol = 1e-5 if is_f32 else 1e-12
    atol_sig = 2e-4 if is_f32 else 1e-12
    atol_rho = 5e-4 if is_f32 else 1e-12

    profiles = _load_cases()["gsw_eos"]["profiles"]
    for name, prof in profiles.items():
        ct = np.asarray(prof["ct_degc"], dtype=dt)
        sa = np.asarray(prof["sa_g_kg"], dtype=dt)
        p = np.asarray(prof["p_dbar"], dtype=dt)
        t_in = np.asarray(prof["t_insitu_c"], dtype=dt)
        pt0 = np.asarray(prof["pt0_degc"], dtype=dt)
        sp = np.asarray(prof["sp_psu"], dtype=dt)

        for p_ref, key in (
            (0.0, "gsw_sigma0"),
            (2000.0, "gsw_sigma2"),
            (4000.0, "gsw_sigma4"),
        ):
            exp = np.asarray(prof[key], dtype=np.float64)
            got_mono = fp.ocean_potential_density(
                ct, sa, p_ref=p_ref, eos="teos10", anomaly=True, chunk_size=None
            )
            got_chk = fp.ocean_potential_density(
                ct, sa, p_ref=p_ref, eos="teos10", anomaly=True, chunk_size=3
            )
            assert got_mono.dtype == dt and got_chk.dtype == dt, (
                f"{name} {key} dtype mismatch"
            )
            np.testing.assert_allclose(got_mono, exp, rtol=rtol, atol=atol_sig)
            np.testing.assert_allclose(got_chk, got_mono, rtol=rtol, atol=atol_sig)

        exp_rho = np.asarray(prof["gsw_rho"], dtype=np.float64)
        rho_mono = fp.ocean_potential_density(
            ct, sa, pressure=p, eos="teos10", anomaly=False, chunk_size=None
        )
        rho_da = fp.ocean_potential_density(
            xr.DataArray(ct, dims=("depth",)).chunk({"depth": 3}),
            xr.DataArray(sa, dims=("depth",)).chunk({"depth": 3}),
            pressure=xr.DataArray(p, dims=("depth",)).chunk({"depth": 3}),
            eos="teos10",
            anomaly=False,
        )
        assert rho_mono.dtype == dt and rho_da.dtype == dt
        np.testing.assert_allclose(rho_mono, exp_rho, rtol=rtol, atol=atol_rho)
        np.testing.assert_allclose(rho_da.values, rho_mono, rtol=rtol, atol=atol_rho)

        # UNESCO 1983 EOS-80 (S_P, T_in) & Jackett-McDougall 1995 (S_P, theta_0) differ from
        # TEOS-10 GSW (S_A, CT) by composition anomaly (S_A - S_R) & ITS-90/IPTS-68 (< 0.08 kg m-3).
        rho_eos80 = fp.ocean_potential_density(
            t_in, sp, pressure=p, eos="eos80", anomaly=False
        )
        sig0_jm95 = fp.ocean_potential_density(
            pt0, sp, p_ref=0.0, eos="jm95", anomaly=True
        )
        np.testing.assert_allclose(rho_eos80, exp_rho, rtol=0.0, atol=0.08)
        np.testing.assert_allclose(
            sig0_jm95,
            np.asarray(prof["gsw_sigma0"], dtype=np.float64),
            rtol=0.0,
            atol=0.08,
        )


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_golden_ocean_vertical_and_streaming_parity(dtype: type[np.floating]) -> None:
    """Verify ocean_vertical_interpolate & StreamingOceanVerticalAccumulator vs gsw profiles."""
    if not _has_native_backend():
        pytest.skip("compiled fullpos._fullpos_rs extension not available")
    xr = pytest.importorskip("xarray")
    pytest.importorskip("dask.array")
    import fullpos as fp
    from fullpos.vertical import StreamingOceanVerticalAccumulator

    dt = np.dtype(dtype)
    is_f32 = dt == np.float32
    rtol = 2e-4 if is_f32 else 1e-12
    atol = 5e-3 if is_f32 else 1e-11

    vcase = _load_cases()["gsw_eos"]["vertical_remapping_profile"]
    src_z = np.asarray(vcase["depth_m"], dtype=np.float64)
    src_edges = np.asarray(vcase["edges_m"], dtype=np.float64)
    dst_z = np.asarray(vcase["target_depths_m"], dtype=np.float64)
    dst_edges = np.asarray(vcase["target_edges_m"], dtype=np.float64)
    ct_1d = np.asarray(vcase["ct_degc"], dtype=np.float64)
    sa_1d = np.asarray(vcase["sa_g_kg"], dtype=np.float64)
    sig0_gsw_1d = np.asarray(vcase["gsw_sigma0"], dtype=np.float64)
    sig2_gsw_1d = np.asarray(vcase["gsw_sigma2"], dtype=np.float64)

    nt, nz, ny, nx = 2, src_z.size, 2, 2
    ct_4d = np.broadcast_to(ct_1d[None, :, None, None], (nt, nz, ny, nx)).copy()
    sa_4d = np.broadcast_to(sa_1d[None, :, None, None], (nt, nz, ny, nx)).copy()
    sig0_4d = np.broadcast_to(sig0_gsw_1d[None, :, None, None], (nt, nz, ny, nx)).copy()
    sig2_4d = np.broadcast_to(sig2_gsw_1d[None, :, None, None], (nt, nz, ny, nx)).copy()

    # Slightly perturb column (0, 1) and mask bottom 2 levels on shelf column (1, 1)
    ct_4d[1, :, :, :] += 0.3
    ct_4d[:, 6:, 1, 1] = np.nan
    sa_4d[:, 6:, 1, 1] = np.nan
    sig0_4d[:, 6:, 1, 1] = np.nan
    sig2_4d[:, 6:, 1, 1] = np.nan
    bathy_2d = np.full((ny, nx), 3500.0, dtype=np.float64)
    bathy_2d[1, 1] = float(vcase["bathymetry_m"])

    ct_in = ct_4d.astype(dt)
    sa_in = sa_4d.astype(dt)
    ct_da = xr.DataArray(
        ct_in, dims=("time", "depth", "y", "x"), coords={"depth": src_z}
    )
    sa_da = xr.DataArray(
        sa_in, dims=("time", "depth", "y", "x"), coords={"depth": src_z}
    )
    ct_lazy = ct_da.chunk({"time": 1, "depth": 3})
    sa_lazy = sa_da.chunk({"time": 1, "depth": 3})

    # 1. Depth linear & pchip: monolithic == auto_stream == dask == StreamingOceanVerticalAccumulator
    for meth in ("linear", "pchip"):
        out_mono = fp.ocean_vertical_interpolate(
            ct_in,
            target="depth",
            source_depth=src_z,
            levels=dst_z,
            method=meth,
            axis=1,
            auto_stream=False,
        )
        out_str = fp.ocean_vertical_interpolate(
            ct_in,
            target="depth",
            source_depth=src_z,
            levels=dst_z,
            method=meth,
            axis=1,
            chunk_size=3,
            auto_stream=True,
        )
        out_lazy = fp.ocean_vertical_interpolate(
            ct_lazy,
            target="depth",
            levels=dst_z,
            method=meth,
            chunk_size=3,
            auto_stream=True,
        )
        acc = StreamingOceanVerticalAccumulator.create(
            "depth",
            nt * ny * nx,
            nz,
            dst_z,
            positive_down=True,
            method=meth,
            extrapolate="nan",
            input_itemsize=dt.itemsize,
        )
        for k0, k1 in ((0, 4), (4, 8)):
            acc.update(
                k0, k1, ct_in[:, k0:k1].reshape(nt, k1 - k0, ny * nx), src_z[k0:k1]
            )
        out_acc = np.moveaxis(
            acc.finalize(consume=True).reshape((nt, ny, nx, dst_z.size)), -1, 1
        )

        assert out_mono.dtype == dt and out_str.dtype == dt
        np.testing.assert_allclose(
            out_str, out_mono, rtol=rtol, atol=atol, equal_nan=True
        )
        np.testing.assert_allclose(
            out_lazy.values, out_mono, rtol=rtol, atol=atol, equal_nan=True
        )
        np.testing.assert_allclose(
            out_acc, out_mono, rtol=rtol, atol=atol, equal_nan=True
        )
        assert np.all(np.isnan(out_mono[:, -1, 1, 1]))

    # Bathymetry floor mask with extrapolate="clamp": 2400 m > bathy 2200 m stays NaN
    clamp_mono = fp.ocean_vertical_interpolate(
        ct_in,
        target="depth",
        source_depth=src_z,
        levels=dst_z,
        method="linear",
        extrapolate="clamp",
        bathymetry=bathy_2d,
        axis=1,
        auto_stream=False,
    )
    clamp_str = fp.ocean_vertical_interpolate(
        ct_in,
        target="depth",
        source_depth=src_z,
        levels=dst_z,
        method="linear",
        extrapolate="clamp",
        bathymetry=bathy_2d,
        axis=1,
        chunk_size=3,
        auto_stream=True,
    )
    np.testing.assert_allclose(
        clamp_str, clamp_mono, rtol=rtol, atol=atol, equal_nan=True
    )
    assert np.all(np.isnan(clamp_mono[:, -1, 1, 1])) and np.all(
        np.isfinite(clamp_mono[:, -1, 0, 0])
    )

    # 2. Depth conservative: monolithic == streaming == dask == StreamingOceanVerticalAccumulator + conservation
    c_mono = fp.ocean_vertical_interpolate(
        ct_in,
        target="depth",
        method="conservative",
        source_edges=src_edges,
        target_edges=dst_edges,
        axis=1,
        auto_stream=False,
    )
    c_str = fp.ocean_vertical_interpolate(
        ct_in,
        target="depth",
        method="conservative",
        source_edges=src_edges,
        target_edges=dst_edges,
        axis=1,
        chunk_size=3,
        auto_stream=True,
    )
    c_lazy = fp.ocean_vertical_interpolate(
        ct_lazy,
        target="depth",
        method="conservative",
        source_edges=src_edges,
        target_edges=dst_edges,
        chunk_size=3,
        auto_stream=True,
    )
    acc_c = StreamingOceanVerticalAccumulator.create(
        "conservative",
        nt * ny * nx,
        nz,
        dst_edges,
        positive_down=True,
        extrapolate="nan",
        input_itemsize=dt.itemsize,
    )
    for k0, k1 in ((0, 4), (4, 8)):
        acc_c.update(
            k0,
            k1,
            ct_in[:, k0:k1].reshape(nt, k1 - k0, ny * nx),
            src_edges[k0 : k1 + 1],
        )
    c_acc = np.moveaxis(
        acc_c.finalize(consume=True).reshape((nt, ny, nx, dst_edges.size - 1)), -1, 1
    )

    np.testing.assert_allclose(c_str, c_mono, rtol=rtol, atol=atol, equal_nan=True)
    np.testing.assert_allclose(
        c_lazy.values, c_mono, rtol=rtol, atol=atol, equal_nan=True
    )
    np.testing.assert_allclose(c_acc, c_mono, rtol=rtol, atol=atol, equal_nan=True)
    src_col_int = np.sum(ct_4d[0, :6, 1, 1] * np.diff(src_edges[:7]))
    wet_dst_dz = np.diff(np.minimum(dst_edges, src_edges[6]))
    dst_col_int = np.sum(c_mono[0, :, 1, 1] * wet_dst_dz)
    np.testing.assert_allclose(
        dst_col_int, src_col_int, rtol=1e-5 if is_f32 else 1e-13, atol=0.0
    )
    # Full-depth column (0, 0) integral over [0, 2200] m
    full_dst_dz = np.diff(dst_edges)
    np.testing.assert_allclose(
        np.sum(c_mono[0, :, 0, 0] * full_dst_dz),
        np.sum(ct_4d[0, :7, 0, 0] * np.diff(src_edges[:8])),
        rtol=1e-5 if is_f32 else 1e-13,
        atol=0.0,
    )

    # 3. Isopycnal (sigma0 & sigma2): auto-TEOS10 vs explicit gsw sigma, monolithic == streaming == dask == accumulator
    for tgt_name, levs_key, gsw_sig, p_ref in (
        ("isopycnal", "target_sigma0", sig0_4d, 0.0),
        ("sigma2", "target_sigma2", sig2_4d, 2000.0),
    ):
        iso_levs = np.asarray(vcase[levs_key], dtype=np.float64)
        # On frame 0, ct_4d[0] matches subtropical_gyre exactly so auto-TEOS10 density == gsw_sig[0]
        ref_gsw = fp.ocean_vertical_interpolate(
            ct_in[:1],
            target="isopycnal",
            density=gsw_sig[:1],
            levels=iso_levs,
            method="linear",
            axis=1,
            auto_stream=False,
        )
        auto_mono = fp.ocean_vertical_interpolate(
            ct_in[:1],
            target=tgt_name,
            temperature=ct_in[:1],
            salinity=sa_in[:1],
            levels=iso_levs,
            eos="teos10",
            method="linear",
            axis=1,
            auto_stream=False,
        )
        auto_str = fp.ocean_vertical_interpolate(
            ct_in[:1],
            target=tgt_name,
            temperature=ct_in[:1],
            salinity=sa_in[:1],
            levels=iso_levs,
            eos="teos10",
            method="linear",
            axis=1,
            chunk_size=3,
            auto_stream=True,
        )
        auto_lazy = fp.ocean_vertical_interpolate(
            ct_lazy.isel(time=slice(0, 1)),
            target=tgt_name,
            temperature=ct_lazy.isel(time=slice(0, 1)),
            salinity=sa_lazy.isel(time=slice(0, 1)),
            levels=iso_levs,
            eos="teos10",
            method="linear",
            chunk_size=3,
            auto_stream=True,
        )
        acc_iso = StreamingOceanVerticalAccumulator.create(
            "isopycnal",
            ny * nx,
            nz,
            iso_levs,
            positive_down=True,
            method="linear",
            extrapolate="nan",
            eos="teos10",
            p_ref=p_ref,
            inversion_mode="first_crossing",
            input_itemsize=dt.itemsize,
        )
        for k0, k1 in ((0, 4), (4, 8)):
            acc_iso.update(
                k0,
                k1,
                ct_in[:1, k0:k1].reshape(1, k1 - k0, ny * nx),
                np.arange(k0, k1, dtype=np.float64),
                temp=ct_in[:1, k0:k1].reshape(1, k1 - k0, ny * nx),
                sal=sa_in[:1, k0:k1].reshape(1, k1 - k0, ny * nx),
            )
        out_iso_acc = np.moveaxis(
            acc_iso.finalize(consume=True).reshape((1, ny, nx, iso_levs.size)), -1, 1
        )

        tol_iso = 1e-2 if is_f32 else 1e-11
        np.testing.assert_allclose(
            auto_mono, ref_gsw, rtol=rtol, atol=tol_iso, equal_nan=True
        )
        np.testing.assert_allclose(
            auto_str, auto_mono, rtol=rtol, atol=tol_iso, equal_nan=True
        )
        np.testing.assert_allclose(
            auto_lazy.values, auto_mono, rtol=rtol, atol=tol_iso, equal_nan=True
        )
        np.testing.assert_allclose(
            out_iso_acc, auto_mono, rtol=rtol, atol=tol_iso, equal_nan=True
        )


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_golden_xgcm_cgrid_operators_parity(dtype: type[np.floating]) -> None:
    """Verify cgrid_divergence, cgrid_vorticity, and cgrid_to_agrid against xgcm.Grid."""
    if not _has_native_backend():
        pytest.skip("compiled fullpos._fullpos_rs extension not available")
    import fullpos as fp

    dt = np.dtype(dtype)
    is_f32 = dt == np.float32
    rtol = 1e-5 if is_f32 else 1e-12
    atol_op = 1e-8 if is_f32 else 1e-14
    atol_vel = 1e-5 if is_f32 else 1e-13

    xgcm_cases = _load_cases()["xgcm_cgrid"]
    for cname in ("periodic_channel_coastal", "regional_fine_patch"):
        case = xgcm_cases[cname]
        cg = _build_cgrid_from_case(case)
        gold = case["xgcm_golden"]

        # Poison dry faces with 1e6 sentinel to enforce zero coastline bleeding
        u_in = np.where(
            cg.umask, np.asarray(case["u_2d"], dtype=np.float64), 1.0e6
        ).astype(dt)
        v_in = np.where(
            cg.vmask, np.asarray(case["v_2d"], dtype=np.float64), -1.0e6
        ).astype(dt)

        # 1. Divergence (T-cell)
        div_mono = fp.cgrid_divergence(u_in, v_in, cg, chunk_size=None)
        div_chk = fp.cgrid_divergence(
            np.stack([u_in, 0.5 * u_in]), np.stack([v_in, 0.5 * v_in]), cg, chunk_size=1
        )
        assert div_mono.dtype == dt and div_chk.dtype == dt
        assert np.all(np.isnan(div_mono[~cg.tmask]))
        exp_div = np.asarray(gold["div_2d"], dtype=np.float64)
        np.testing.assert_allclose(
            div_mono[cg.tmask], exp_div[cg.tmask], rtol=rtol, atol=atol_op
        )
        np.testing.assert_allclose(
            div_chk[0], div_mono, rtol=rtol, atol=atol_op, equal_nan=True
        )

        # 2. Vorticity (F-point: masked & free_slip)
        vort_masked = fp.cgrid_vorticity(
            u_in, v_in, cg, coastline="masked", chunk_size=None
        )
        vort_free = fp.cgrid_vorticity(
            np.stack([u_in, u_in]),
            np.stack([v_in, v_in]),
            cg,
            coastline="free_slip",
            chunk_size=1,
        )
        assert vort_masked.dtype == dt and vort_free.dtype == dt
        assert np.all(np.isnan(vort_masked[~cg.fmask]))
        exp_vort = np.asarray(gold["vort_2d"], dtype=np.float64)
        np.testing.assert_allclose(
            vort_masked[cg.fmask], exp_vort[cg.fmask], rtol=rtol, atol=atol_op
        )
        np.testing.assert_allclose(
            vort_free[0, cg.fmask], exp_vort[cg.fmask], rtol=rtol, atol=atol_op
        )
        assert float(np.nanmax(np.abs(vort_free[0]))) < 1.0e-3

        # 3. C -> A (arithmetic & flux weighting, unrotated grid components)
        for weight_mode, u_key, v_key in (
            ("arithmetic", "u_a_arith", "v_a_arith"),
            ("flux", "u_a_flux", "v_a_flux"),
        ):
            ua_m, va_m = fp.cgrid_to_agrid(
                u_in,
                v_in,
                cg,
                weighting=weight_mode,
                coastline_mode="zero_flux",
                rotate_to_geographic=False,
                chunk_size=None,
            )
            ua_c, va_c = fp.cgrid_to_agrid(
                np.stack([u_in, u_in]),
                np.stack([v_in, v_in]),
                cg,
                weighting=weight_mode,
                coastline_mode="zero_flux",
                rotate_to_geographic=False,
                chunk_size=1,
            )
            assert ua_m.dtype == dt and va_m.dtype == dt
            assert np.all(np.isnan(ua_m[~cg.tmask])) and np.all(
                np.isnan(va_m[~cg.tmask])
            )
            np.testing.assert_allclose(
                ua_m[cg.tmask],
                np.asarray(gold[u_key], dtype=np.float64)[cg.tmask],
                rtol=rtol,
                atol=atol_vel,
            )
            np.testing.assert_allclose(
                va_m[cg.tmask],
                np.asarray(gold[v_key], dtype=np.float64)[cg.tmask],
                rtol=rtol,
                atol=atol_vel,
            )
            np.testing.assert_allclose(
                ua_c[0], ua_m, rtol=rtol, atol=atol_vel, equal_nan=True
            )
            np.testing.assert_allclose(
                va_c[0], va_m, rtol=rtol, atol=atol_vel, equal_nan=True
            )

        # 4. 3D e3u/e3v/e3t volume-transport divergence & flux-weighted C -> A when present
        if "div_3d" in gold:
            u3 = np.where(
                cg.umask, np.asarray(case["u_3d"], dtype=np.float64), 1.0e6
            ).astype(dt)
            v3 = np.where(
                cg.vmask, np.asarray(case["v_3d"], dtype=np.float64), -1.0e6
            ).astype(dt)
            e3t = np.asarray(case["e3t_3d"], dtype=np.float64)
            e3u = np.asarray(case["e3u_3d"], dtype=np.float64)
            e3v = np.asarray(case["e3v_3d"], dtype=np.float64)

            div3_m = fp.cgrid_divergence(
                u3, v3, cg, e3u=e3u, e3v=e3v, e3t=e3t, chunk_size=None
            )
            div3_c = fp.cgrid_divergence(
                u3, v3, cg, e3u=e3u, e3v=e3v, e3t=e3t, chunk_size=1
            )
            np.testing.assert_allclose(
                div3_m[:, cg.tmask],
                np.asarray(gold["div_3d"], dtype=np.float64)[:, cg.tmask],
                rtol=rtol,
                atol=atol_op,
            )
            np.testing.assert_allclose(
                div3_c, div3_m, rtol=rtol, atol=atol_op, equal_nan=True
            )

            uf3_m, vf3_m = fp.cgrid_to_agrid(
                u3,
                v3,
                cg,
                weighting="flux",
                coastline_mode="zero_flux",
                rotate_to_geographic=False,
                e3u=e3u,
                e3v=e3v,
                chunk_size=None,
            )
            uf3_c, vf3_c = fp.cgrid_to_agrid(
                u3,
                v3,
                cg,
                weighting="flux",
                coastline_mode="zero_flux",
                rotate_to_geographic=False,
                e3u=e3u,
                e3v=e3v,
                chunk_size=1,
            )
            np.testing.assert_allclose(
                uf3_m[:, cg.tmask],
                np.asarray(gold["u_a_flux_3d"], dtype=np.float64)[:, cg.tmask],
                rtol=rtol,
                atol=atol_vel,
            )
            np.testing.assert_allclose(
                vf3_m[:, cg.tmask],
                np.asarray(gold["v_a_flux_3d"], dtype=np.float64)[:, cg.tmask],
                rtol=rtol,
                atol=atol_vel,
            )
            np.testing.assert_allclose(
                uf3_c, uf3_m, rtol=rtol, atol=atol_vel, equal_nan=True
            )
            np.testing.assert_allclose(
                vf3_c, vf3_m, rtol=rtol, atol=atol_vel, equal_nan=True
            )


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_golden_xgcm_agrid_to_cgrid_and_regrid_parity(dtype: type[np.floating]) -> None:
    """Verify agrid_to_cgrid vs xgcm.Grid.interp and regrid_staggered_vector streaming parity."""
    if not _has_native_backend():
        pytest.skip("compiled fullpos._fullpos_rs extension not available")
    import fullpos as fp

    dt = np.dtype(dtype)
    is_f32 = dt == np.float32
    rtol = 1e-5 if is_f32 else 1e-12
    atol = 1e-5 if is_f32 else 1e-12

    xgcm_cases = _load_cases()["xgcm_cgrid"]

    # 1. A -> C on regional_fine_patch (1 deg spacing)
    patch = xgcm_cases["regional_fine_patch"]
    cg_p = _build_cgrid_from_case(patch)
    gold_p = patch["xgcm_golden"]

    ua_in = np.where(
        cg_p.tmask, np.asarray(patch["ua_in"], dtype=np.float64), 1.0e6
    ).astype(dt)
    va_in = np.where(
        cg_p.tmask, np.asarray(patch["va_in"], dtype=np.float64), -1.0e6
    ).astype(dt)
    uc_m, vc_m = fp.agrid_to_cgrid(
        ua_in, va_in, cg_p, geographic=True, weighting="arithmetic", chunk_size=None
    )
    uc_c, vc_c = fp.agrid_to_cgrid(
        np.stack([ua_in, 0.5 * ua_in]),
        np.stack([va_in, 0.5 * va_in]),
        cg_p,
        geographic=True,
        weighting="arithmetic",
        chunk_size=1,
    )
    assert uc_m.dtype == dt and vc_m.dtype == dt
    assert np.all(np.isnan(uc_m[~cg_p.umask])) and np.all(np.isnan(vc_m[~cg_p.vmask]))
    np.testing.assert_allclose(uc_c[0], uc_m, rtol=rtol, atol=atol, equal_nan=True)
    np.testing.assert_allclose(vc_c[0], vc_m, rtol=rtol, atol=atol, equal_nan=True)

    # Interior faces where both adjacent T-cells are wet match 3D-projected xgcm.Grid.interp to machine precision
    u_both_wet = cg_p.tmask[:, :-1] & cg_p.tmask[:, 1:]
    v_both_wet = cg_p.tmask[:-1, :] & cg_p.tmask[1:, :]
    np.testing.assert_allclose(
        uc_m[:, :-1][u_both_wet],
        np.asarray(gold_p["u_c_xgcm_3d"], dtype=np.float64)[:, :-1][u_both_wet],
        rtol=rtol,
        atol=atol,
    )
    np.testing.assert_allclose(
        vc_m[:-1, :][v_both_wet],
        np.asarray(gold_p["v_c_xgcm_3d"], dtype=np.float64)[:-1, :][v_both_wet],
        rtol=rtol,
        atol=atol,
    )
    # Planar xgcm.Grid.interp also matches within 1-degree spherical chord factor (cos(0.5 deg) ~ 0.99996)
    np.testing.assert_allclose(
        uc_m[:, :-1][u_both_wet],
        np.asarray(gold_p["u_c_xgcm_planar"], dtype=np.float64)[:, :-1][u_both_wet],
        rtol=5e-4,
        atol=5e-4,
    )
    np.testing.assert_allclose(
        vc_m[:-1, :][v_both_wet],
        np.asarray(gold_p["v_c_xgcm_planar"], dtype=np.float64)[:-1, :][v_both_wet],
        rtol=5e-4,
        atol=5e-4,
    )

    # 2. regrid_staggered_vector on periodic_channel_coastal: C -> A (same grid & LL45.0) and C -> C
    chan = xgcm_cases["periodic_channel_coastal"]
    cg_c = _build_cgrid_from_case(chan)
    u2 = np.where(cg_c.umask, np.asarray(chan["u_3d"], dtype=np.float64), 1.0e6).astype(
        dt
    )
    v2 = np.where(
        cg_c.vmask, np.asarray(chan["v_3d"], dtype=np.float64), -1.0e6
    ).astype(dt)
    e3u = np.asarray(chan["e3u_3d"], dtype=np.float64)
    e3v = np.asarray(chan["e3v_3d"], dtype=np.float64)

    a_same = fp.curvilinear_grid(cg_c.t_lat, cg_c.t_lon, periodic_x=True)
    ur_near, vr_near = fp.regrid_staggered_vector(
        u2[0],
        v2[0],
        source_grid=cg_c,
        target_grid=a_same,
        method="nearest",
        coastline_mode="zero_flux",
        e3u=e3u[0],
        e3v=e3v[0],
        chunk_size=None,
    )
    ug_ref, vg_ref = fp.cgrid_to_agrid(
        u2[0],
        v2[0],
        cg_c,
        weighting="flux",
        coastline_mode="zero_flux",
        rotate_to_geographic=True,
        e3u=e3u[0],
        e3v=e3v[0],
        chunk_size=None,
    )
    np.testing.assert_allclose(
        ur_near[cg_c.tmask], ug_ref[cg_c.tmask], rtol=rtol, atol=atol
    )
    np.testing.assert_allclose(
        vr_near[cg_c.tmask], vg_ref[cg_c.tmask], rtol=rtol, atol=atol
    )
    assert np.all(np.isnan(ur_near[~cg_c.tmask])) and np.all(
        np.isnan(vr_near[~cg_c.tmask])
    )

    # Conservative C -> A ("LL45.0") monolithic == streaming parity & zero 1e6 bleed
    ua_ll_m, va_ll_m = fp.regrid_staggered_vector(
        u2,
        v2,
        source_grid=cg_c,
        target_grid="LL45.0",
        method="conservative",
        coastline_mode="wet_only",
        e3u=e3u,
        e3v=e3v,
        chunk_size=None,
    )
    ua_ll_c, va_ll_c = fp.regrid_staggered_vector(
        u2,
        v2,
        source_grid=cg_c,
        target_grid="LL45.0",
        method="conservative",
        coastline_mode="wet_only",
        e3u=e3u,
        e3v=e3v,
        chunk_size=1,
    )
    assert ua_ll_m.dtype == dt and ua_ll_c.dtype == dt
    np.testing.assert_allclose(ua_ll_c, ua_ll_m, rtol=rtol, atol=atol, equal_nan=True)
    np.testing.assert_allclose(va_ll_c, va_ll_m, rtol=rtol, atol=atol, equal_nan=True)
    fin = np.isfinite(ua_ll_m)
    assert (
        fin.any()
        and float(np.max(np.abs(ua_ll_m[fin]))) < 10.0
        and float(np.max(np.abs(va_ll_m[fin]))) < 10.0
    )

    # Conservative C -> C onto coarser ArakawaCGrid
    tgt_lat, tgt_lon = np.meshgrid(
        np.linspace(-30.0, 30.0, 4), np.linspace(0.0, 300.0, 6), indexing="ij"
    )
    tgt_mask = np.ones((4, 6), dtype=bool)
    tgt_mask[0, :] = False
    tgt_cg = fp.ArakawaCGrid(
        tgt_lat, tgt_lon, tmask=tgt_mask, periodic_x=True, north_fold="none"
    )
    uc_cc_m, vc_cc_m = fp.regrid_staggered_vector(
        u2,
        v2,
        source_grid=cg_c,
        target_grid=tgt_cg,
        method="conservative",
        coastline_mode="wet_only",
        chunk_size=None,
    )
    uc_cc_c, vc_cc_c = fp.regrid_staggered_vector(
        u2,
        v2,
        source_grid=cg_c,
        target_grid=tgt_cg,
        method="conservative",
        coastline_mode="wet_only",
        chunk_size=1,
    )
    assert uc_cc_m.dtype == dt and uc_cc_c.dtype == dt
    assert np.all(np.isnan(uc_cc_m[:, ~tgt_cg.umask])) and np.all(
        np.isnan(vc_cc_m[:, ~tgt_cg.vmask])
    )
    np.testing.assert_allclose(uc_cc_c, uc_cc_m, rtol=rtol, atol=atol, equal_nan=True)
    np.testing.assert_allclose(vc_cc_c, vc_cc_m, rtol=rtol, atol=atol, equal_nan=True)
