"""Unit tests for OpenIFS CY49R1 hybrid-level column dynamics, spherical Poisson / flux divergence,
``GPMASSCOR`` surface-pressure mass conservation, ``.fp`` accessors, Dask known/unknown chunking,
and ``StreamingColumnTracerAccumulator``."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
import xarray as xr

import fullpos as fp
from fullpos.grids import gaussian_latitudes, parse_grid, regular_longitudes

da = pytest.importorskip("dask.array")


def _has_native_hybrid_masscor() -> bool:
    try:
        import fullpos._fullpos_rs as rs
    except ImportError:
        return False
    return all(
        hasattr(rs, name)
        for name in (
            "HybridDynamicsConstants",
            "StreamingColumnTracerAccumulator",
            "gphpre_extended",
            "gpgrxyb",
            "gpgrgeo",
            "gpgrp",
            "diagnose_geopotential_gradient",
            "diagnose_pressure_gradient_force",
            "gpcty",
            "gppwc",
            "gptco3",
            "MassCorrectionConstants",
            "solve_spherical_poisson",
            "spectral_flux_divergence",
            "gpmasscor_surface_pressure",
        )
    )


pytestmark = pytest.mark.skipif(
    not _has_native_hybrid_masscor(),
    reason="compiled fullpos._fullpos_rs hybrid dynamics and mass correction bindings required",
)


def _sample_hybrid_ab(nlev: int = 8) -> tuple[np.ndarray, np.ndarray]:
    sigma = np.linspace(0.0, 1.0, nlev + 1, dtype=np.float64)
    ak = 18_000.0 * sigma * (1.0 - sigma)
    ak[0] = 0.0
    ak[-1] = 0.0
    bk = sigma**1.5
    bk[0] = 0.0
    bk[-1] = 1.0
    return ak, bk


def _sample_hybrid_columns(
    ncol: int = 6, nlev: int = 8, *, dtype: Any = np.float64
) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(42)
    ak, bk = _sample_hybrid_ab(nlev)
    ps = (101_000.0 + rng.normal(0.0, 1_200.0, size=ncol)).astype(np.float64)
    prel = rng.normal(0.0, 1.5e-3, size=ncol).astype(dtype)
    prem = rng.normal(0.0, 1.5e-3, size=ncol).astype(dtype)
    orogl = rng.normal(0.0, 2.0e-3, size=ncol).astype(dtype)
    orogm = rng.normal(0.0, 2.0e-3, size=ncol).astype(dtype)
    k_frac = np.linspace(0.0, 1.0, nlev, dtype=np.float64)[None, :]
    t = (220.0 + 70.0 * k_frac + rng.normal(0.0, 1.5, size=(ncol, nlev))).astype(dtype)
    tl = rng.normal(0.0, 1.0e-5, size=(ncol, nlev)).astype(dtype)
    tm = rng.normal(0.0, 1.0e-5, size=(ncol, nlev)).astype(dtype)
    q = np.clip(
        0.012 * (k_frac**1.5) + rng.normal(0.0, 5e-4, size=(ncol, nlev)), 1e-6, 0.03
    ).astype(dtype)
    ql = rng.normal(0.0, 1.0e-8, size=(ncol, nlev)).astype(dtype)
    qm = rng.normal(0.0, 1.0e-8, size=(ncol, nlev)).astype(dtype)
    u = (
        10.0
        + 5.0 * np.sin(2.0 * np.pi * k_frac)
        + rng.normal(0.0, 1.0, size=(ncol, nlev))
    ).astype(dtype)
    v = (
        3.0 * np.cos(2.0 * np.pi * k_frac) + rng.normal(0.0, 1.0, size=(ncol, nlev))
    ).astype(dtype)
    div = rng.normal(0.0, 1.0e-5, size=(ncol, nlev)).astype(dtype)
    return {
        "ak": ak,
        "bk": bk,
        "ps": ps.astype(dtype if dtype == np.float32 else np.float64),
        "ps_f64": ps,
        "prel": prel,
        "prem": prem,
        "orogl": orogl,
        "orogm": orogm,
        "t": t,
        "tl": tl,
        "tm": tm,
        "q": q,
        "ql": ql,
        "qm": qm,
        "u": u,
        "v": v,
        "div": div,
    }


def _grid_latlon_rad(grid_name: str) -> tuple[Any, np.ndarray, np.ndarray]:
    g = parse_grid(grid_name)
    if g.is_reduced:
        lat_1d = gaussian_latitudes(g.nlat)
        lats = np.concatenate(
            [
                np.full(int(nlon), lat_1d[i], dtype=np.float64)
                for i, nlon in enumerate(g.pl)
            ]
        )
        lons = np.concatenate([regular_longitudes(int(nlon)) for nlon in g.pl])
    else:
        lat_1d = gaussian_latitudes(g.nlat) if hasattr(g, "n") else g.lat_values()
        lon_1d = regular_longitudes(g.work_nlon) if hasattr(g, "n") else g.lon_values()
        lon2d, lat2d = np.meshgrid(lon_1d, lat_1d)
        lats, lons = lat2d, lon2d
    return g, np.deg2rad(lats), np.deg2rad(lons)


def test_constants_bundles_validation_and_replace() -> None:
    hd_def = fp.HybridDynamicsConstants()
    assert hd_def.is_default
    assert hd_def.ndlnpr == 0
    assert hd_def.top_pressure_pa is None

    hd = fp.HybridDynamicsConstants(top_pressure_pa=100.0, ndlnpr=1)
    assert not hd.is_default
    assert hd.top_pressure_pa == pytest.approx(100.0)
    assert hd.ndlnpr == 1
    assert hd.effective_top_pressure() == pytest.approx(100.0)
    assert hd.overrides() == {"top_pressure_pa": 100.0, "ndlnpr": 1}
    assert fp.HybridDynamicsConstants.from_mapping(hd.to_dict()) == hd
    assert hd.replace(ndlnpr=2).ndlnpr == 2

    with pytest.raises(ValueError):
        fp.HybridDynamicsConstants(ndlnpr=3)
    with pytest.raises(ValueError):
        fp.HybridDynamicsConstants(top_pressure_pa=-5.0)

    mc_def = fp.MassCorrectionConstants()
    assert mc_def.is_default
    mc = fp.MassCorrectionConstants(earth_radius_m=3.0e6, rtsur_k=280.0)
    assert not mc.is_default
    assert mc.earth_radius_m == pytest.approx(3.0e6)
    assert mc.overrides() == {"earth_radius_m": 3.0e6, "rtsur_k": 280.0}
    assert fp.MassCorrectionConstants.from_mapping(mc.to_dict()) == mc
    assert mc.replace(rcmslp0=0.5).rcmslp0 == pytest.approx(0.5)

    with pytest.raises(ValueError):
        fp.MassCorrectionConstants(earth_radius_m=0.0)
    with pytest.raises(ValueError):
        fp.MassCorrectionConstants(rcmslp0=-1.0)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_hybrid_dynamics_chain_isothermal_zero_pgf_and_dtype(dtype: Any) -> None:
    d = _sample_hybrid_columns(ncol=5, nlev=8, dtype=dtype)
    ak, bk = d["ak"], d["bk"]
    gph = fp.diagnose_gphpre_extended(d["ps_f64"], ak=ak, bk=bk)
    assert gph["presh"].shape == (5, 9)
    assert gph["rpp"].shape == (5, 8)
    assert np.all(gph["delp"] > 0.0)

    xyb = fp.diagnose_gpgrxyb(d["ps"], d["prel"], d["prem"], ak=ak, bk=bk)
    assert xyb["coefd"].dtype == dtype
    assert xyb["alphpll_der"].shape == (5, 8)

    t_iso = np.full((5, 8), 255.0, dtype=dtype)
    zeros_3d = np.zeros((5, 8), dtype=dtype)
    rd = fp.ThermodynamicConstants().rd
    rt_iso = (rd * t_iso).astype(dtype)
    geo = fp.diagnose_gpgrgeo(
        rt_iso,
        zeros_3d,
        zeros_3d,
        gph["lnpr"].astype(dtype),
        gph["alph"].astype(dtype),
        xyb["lnprl_der"],
        xyb["lnprm_der"],
        xyb["alphl_der"],
        xyb["alphm_der"],
        d["orogl"],
        d["orogm"],
    )
    pgf = fp.diagnose_gpgrp(
        rt_iso,
        zeros_3d,
        zeros_3d,
        gph["alph"].astype(dtype),
        xyb["alphpll_der"],
        xyb["alphplm_der"],
        geo["phihl"],
        geo["phihm"],
    )
    assert pgf["psgrtl"].dtype == dtype

    orogl_hyd = (-(rd * 255.0 / d["ps_f64"]) * d["prel"].astype(np.float64)).astype(
        dtype
    )
    orogm_hyd = (-(rd * 255.0 / d["ps_f64"]) * d["prem"].astype(np.float64)).astype(
        dtype
    )
    fused_pgf = fp.diagnose_pressure_gradient_force(
        t_iso,
        zeros_3d,
        zeros_3d,
        d["prel"],
        d["prem"],
        orogl_hyd,
        orogm_hyd,
        ak=ak,
        bk=bk,
        surface_pressure=d["ps"],
    )
    tol = 1e-5 if dtype == np.float32 else 1e-13
    assert np.max(np.abs(fused_pgf["psgrtl"])) < tol
    assert np.max(np.abs(fused_pgf["psgrtm"])) < tol
    assert fused_pgf["psgrtl"].dtype == dtype

    fused_geo = fp.diagnose_geopotential_gradient(
        d["t"],
        d["tl"],
        d["tm"],
        d["prel"],
        d["prem"],
        d["orogl"],
        d["orogm"],
        ak=ak,
        bk=bk,
        surface_pressure=d["ps"],
        q=d["q"],
        ql=d["ql"],
        qm=d["qm"],
    )
    fused_moist = fp.diagnose_pressure_gradient_force(
        d["t"],
        d["tl"],
        d["tm"],
        d["prel"],
        d["prem"],
        d["orogl"],
        d["orogm"],
        ak=ak,
        bk=bk,
        surface_pressure=d["ps"],
        q=d["q"],
        ql=d["ql"],
        qm=d["qm"],
    )
    for k in ("phifl", "phifm", "phihl", "phihm"):
        np.testing.assert_allclose(fused_geo[k], fused_moist[k], rtol=1e-12, atol=1e-12)


def test_gpcty_gppwc_gptco3_and_custom_constants() -> None:
    d = _sample_hybrid_columns(ncol=4, nlev=8, dtype=np.float64)
    ak, bk = d["ak"], d["bk"]
    hd = fp.HybridDynamicsConstants(top_pressure_pa=100.0, ndlnpr=1)

    cty = fp.diagnose_gpcty(
        d["u"],
        d["v"],
        d["div"],
        d["prel"],
        d["prem"],
        ak=ak,
        bk=bk,
        surface_pressure=d["ps"],
        hd_constants=hd,
    )
    assert cty["evel"].shape == (4, 9)
    assert cty["dps_dt"].shape == (4,)
    np.testing.assert_allclose(cty["evel"][:, 0], 0.0, atol=1e-14)
    np.testing.assert_allclose(cty["evel"][:, -1], 0.0, atol=1e-14)
    np.testing.assert_allclose(
        cty["dps_dt"] + np.sum(cty["divdp"], axis=-1), 0.0, atol=1e-12
    )

    pevt = np.array([0.05, -0.02, 0.01, -0.03], dtype=np.float64)
    dphy = np.full_like(d["u"], 1.0e-6)
    cty_rubc = fp.diagnose_gpcty(
        d["u"],
        d["v"],
        d["div"],
        d["prel"],
        d["prem"],
        ak=ak,
        bk=bk,
        surface_pressure=d["ps"],
        pevt=pevt,
        dphycty=dphy,
        ldrubc=True,
    )
    np.testing.assert_allclose(cty_rubc["evel"][:, 0], pevt, atol=1e-14)
    np.testing.assert_allclose(cty_rubc["evel"][:, -1], 0.0, atol=1e-14)

    custom_tc = fp.ThermodynamicConstants(g=10.0, rd=290.0)
    gph = fp.diagnose_gphpre_extended(d["ps"], ak=ak, bk=bk, constants=custom_tc)
    pwch_hyb = fp.diagnose_gppwc(
        d["q"], ak=ak, bk=bk, surface_pressure=d["ps"], constants=custom_tc
    )
    pwch_exp = fp.diagnose_gppwc(d["q"], presh=gph["presh"], constants=custom_tc)
    np.testing.assert_allclose(pwch_hyb, pwch_exp, rtol=1e-13, atol=1e-13)

    tco3_hyb = fp.diagnose_gptco3(
        d["q"], ak=ak, bk=bk, surface_pressure=d["ps"], constants=custom_tc
    )
    tco3_delp = fp.diagnose_gptco3(d["q"], delp=gph["delp"], constants=custom_tc)
    np.testing.assert_allclose(tco3_hyb, tco3_delp, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(pwch_hyb[:, -1], tco3_hyb, rtol=1e-13, atol=1e-13)


def test_f32_3d_with_f64_surface_pressure_keeps_f32_outputs() -> None:
    d = _sample_hybrid_columns(ncol=4, nlev=6, dtype=np.float32)
    ak, bk = d["ak"], d["bk"]
    ps_f64 = d["ps_f64"]

    pgf = fp.diagnose_pressure_gradient_force(
        d["t"],
        d["tl"],
        d["tm"],
        d["prel"],
        d["prem"],
        d["orogl"],
        d["orogm"],
        ak=ak,
        bk=bk,
        surface_pressure=ps_f64,
    )
    assert pgf["psgrtl"].dtype == np.float32
    assert pgf["phifl"].dtype == np.float32

    cty = fp.diagnose_gpcty(
        d["u"],
        d["v"],
        d["div"],
        d["prel"],
        d["prem"],
        ak=ak,
        bk=bk,
        surface_pressure=ps_f64,
    )
    cty_f64 = fp.diagnose_gpcty(
        d["u"].astype(np.float64),
        d["v"].astype(np.float64),
        d["div"].astype(np.float64),
        d["prel"].astype(np.float64),
        d["prem"].astype(np.float64),
        ak=ak,
        bk=bk,
        surface_pressure=ps_f64,
    )
    assert cty["omega"].dtype == np.float32
    assert cty["evel"].dtype == np.float32
    assert cty["dps_dt"].dtype == np.float32
    np.testing.assert_allclose(cty["omega"], cty_f64["omega"], rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(cty["dps_dt"], cty_f64["dps_dt"], rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(
        cty["dps_dt"], -cty["psdvbc"][:, -1], rtol=1e-6, atol=1e-6
    )

    pwch = fp.diagnose_gppwc(d["q"], ak=ak, bk=bk, surface_pressure=ps_f64)
    tco3 = fp.diagnose_gptco3(d["q"], ak=ak, bk=bk, surface_pressure=ps_f64)
    assert pwch.dtype == np.float32
    assert tco3.dtype == np.float32


def test_streaming_column_tracer_accumulator_chunk_invariance() -> None:
    d = _sample_hybrid_columns(ncol=7, nlev=10, dtype=np.float64)
    ak, bk, ps, q = d["ak"], d["bk"], d["ps"], d["q"]
    ref_pwch = fp.diagnose_gppwc(q, ak=ak, bk=bk, surface_pressure=ps)
    ref_tco3 = fp.diagnose_gptco3(q, ak=ak, bk=bk, surface_pressure=ps)

    acc = fp.StreamingColumnTracerAccumulator.hybrid(ak, bk, ps)
    est = acc.estimate_memory_bytes(3)
    assert est["peak_bytes"] >= est["state_bytes"] > 0

    pw_slabs = []
    for ks, ke in ((0, 3), (3, 7), (7, 10)):
        slab = acc.update(ks, ke, q[:, ks:ke], emit_pwch=True)
        assert slab is not None
        pw_slabs.append(slab)
    assert acc.is_complete
    np.testing.assert_allclose(
        np.concatenate(pw_slabs, axis=-1), ref_pwch, rtol=1e-13, atol=1e-13
    )
    np.testing.assert_allclose(acc.finalize(), ref_tco3, rtol=1e-13, atol=1e-13)

    acc.reset()
    assert acc.levels_accumulated == 0

    delp = fp.diagnose_gphpre_extended(ps, ak=ak, bk=bk)["delp"].astype(np.float32)
    q32 = q.astype(np.float32)
    acc_dp = fp.StreamingColumnTracerAccumulator.delp(7, 10, input_itemsize=4)
    acc_dp.update(0, 5, q32[:, :5], delp=delp[:, :5])
    acc_dp.update(5, 10, q32[:, 5:], delp=delp[:, 5:])
    np.testing.assert_allclose(
        acc_dp.finalize(consume=True), ref_tco3, rtol=1e-6, atol=1e-6
    )


def test_hybrid_dynamics_dask_unknown_chunks_single_exec_and_accessors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    d = _sample_hybrid_columns(ncol=6, nlev=6, dtype=np.float32)
    ak, bk = d["ak"], d["bk"]
    t_np = d["t"].reshape(2, 3, 6)
    tl_np = d["tl"].reshape(2, 3, 6)
    tm_np = d["tm"].reshape(2, 3, 6)
    ps_np = d["ps"].reshape(2, 3)
    prel_np = d["prel"].reshape(2, 3)
    prem_np = d["prem"].reshape(2, 3)
    orogl_np = d["orogl"].reshape(2, 3)
    orogm_np = d["orogm"].reshape(2, 3)

    t_unk = da.from_array(t_np, chunks=(1, 3, 6))
    t_unk = da.map_blocks(lambda x: x, t_unk, chunks=(np.nan, 3, 6), dtype=np.float32)
    ps_unk = da.from_array(ps_np, chunks=(1, 3))
    ps_unk = da.map_blocks(lambda x: x, ps_unk, chunks=(np.nan, 3), dtype=np.float32)

    rs_mod = (
        fp.native._import_native_module()
        if hasattr(fp.native, "_import_native_module")
        else None
    )
    if rs_mod is None:
        import fullpos._fullpos_rs as rs_mod

    orig_pgf = rs_mod.diagnose_pressure_gradient_force
    calls: list[int] = []

    def _counting_pgf(*args: Any, **kwargs: Any) -> dict[str, np.ndarray]:
        calls.append(1)
        return orig_pgf(*args, **kwargs)

    monkeypatch.setattr(rs_mod, "diagnose_pressure_gradient_force", _counting_pgf)

    res_lazy = fp.diagnose_pressure_gradient_force(
        t_unk,
        tl_np,
        tm_np,
        prel_np,
        prem_np,
        orogl_np,
        orogm_np,
        ak=ak,
        bk=bk,
        surface_pressure=ps_unk,
        axis=-1,
    )
    assert da.core.is_dask_collection(res_lazy["psgrtl"])
    assert len(calls) == 0

    computed = res_lazy["psgrtl"].compute()
    assert len(calls) == 2
    assert computed.dtype == np.float32

    ref = fp.diagnose_pressure_gradient_force(
        t_np,
        tl_np,
        tm_np,
        prel_np,
        prem_np,
        orogl_np,
        orogm_np,
        ak=ak,
        bk=bk,
        surface_pressure=ps_np,
    )
    np.testing.assert_allclose(computed, ref["psgrtl"], rtol=1e-6, atol=1e-6)

    xyb_lazy = fp.diagnose_gpgrxyb(ps_unk, prel_np, prem_np, ak=ak, bk=bk, axis=-1)
    assert da.core.is_dask_collection(xyb_lazy["coefd"])
    xyb_ref = fp.diagnose_gpgrxyb(ps_np, prel_np, prem_np, ak=ak, bk=bk, axis=-1)
    np.testing.assert_allclose(
        xyb_lazy["coefd"].compute(), xyb_ref["coefd"], rtol=1e-6, atol=1e-6
    )

    fp.register_xarray_accessor()
    ds = xr.Dataset(
        {
            "t": (("y", "x", "level"), t_np, {"units": "K"}),
            "tl": (("y", "x", "level"), tl_np),
            "tm": (("y", "x", "level"), tm_np),
            "q": (("y", "x", "level"), d["q"].reshape(2, 3, 6)),
            "u": (("y", "x", "level"), d["u"].reshape(2, 3, 6)),
            "v": (("y", "x", "level"), d["v"].reshape(2, 3, 6)),
            "div": (("y", "x", "level"), d["div"].reshape(2, 3, 6)),
            "sp": (("y", "x"), ps_np),
            "prel": (("y", "x"), prel_np),
            "prem": (("y", "x"), prem_np),
            "orogl": (("y", "x"), orogl_np),
            "orogm": (("y", "x"), orogm_np),
        },
        coords={"level": np.arange(1, 7)},
    )
    assert not hasattr(ds.fp, "__dict__")
    assert not hasattr(ds["t"].fp, "__dict__")

    pgf_ds = ds.fp.diagnose_pressure_gradient_force(ak=ak, bk=bk)
    pgf_da = ds["t"].fp.diagnose_pressure_gradient_force(
        ds["tl"],
        ds["tm"],
        ds["prel"],
        ds["prem"],
        ds["orogl"],
        ds["orogm"],
        ak=ak,
        bk=bk,
        surface_pressure=ds["sp"],
    )
    np.testing.assert_allclose(
        pgf_ds["psgrtl"].values, ref["psgrtl"], rtol=1e-6, atol=1e-6
    )
    np.testing.assert_allclose(
        pgf_da["psgrtl"].values, ref["psgrtl"], rtol=1e-6, atol=1e-6
    )
    pw_ds = ds.fp.diagnose_gppwc(ak=ak, bk=bk)
    co3_ds = ds.fp.diagnose_gptco3(o3="q", ak=ak, bk=bk)
    np.testing.assert_allclose(
        pw_ds.isel(level_half=-1).values, co3_ds.values, rtol=1e-6, atol=1e-6
    )


@pytest.mark.parametrize("grid_name", ["F16", "O16"])
def test_spherical_poisson_and_flux_div_analytical_harmonics(grid_name: str) -> None:
    g, lat_r, lon_r = _grid_latlon_rad(grid_name)
    a = 6_371_229.0
    chi_true = (3.0 * np.sin(lat_r) ** 2 - 1.0) + np.cos(2.0 * lon_r) * (
        np.cos(lat_r) ** 2
    ) * np.sin(lat_r)
    rhs = (-6.0 / (a * a)) * (3.0 * np.sin(lat_r) ** 2 - 1.0) + (
        -12.0 / (a * a)
    ) * np.cos(2.0 * lon_r) * (np.cos(lat_r) ** 2) * np.sin(lat_r)
    res = fp.solve_spherical_poisson(rhs, grid=g)
    np.testing.assert_allclose(res["chi"], chi_true, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(res["global_mean_rhs"], 0.0, atol=1e-18)

    div_back = fp.spectral_flux_divergence(res["grad_chi_u"], res["grad_chi_v"], grid=g)
    np.testing.assert_allclose(div_back, rhs, rtol=1e-12, atol=1e-18)

    mc_small = fp.MassCorrectionConstants(earth_radius_m=a * 0.5)
    res_half = fp.solve_spherical_poisson(rhs, grid=g, constants=mc_small)
    np.testing.assert_allclose(res_half["chi"], 0.25 * chi_true, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("grid_spec", ["F16", "O16", "LL10.0"])
def test_gpmasscor_grids_dask_f32_and_accessors(grid_spec: str) -> None:
    g, lat_r, lon_r = _grid_latlon_rad(grid_spec)
    ps_init = 101_000.0 + 500.0 * (3.0 * np.sin(lat_r) ** 2 - 1.0)
    lnsp = np.log(ps_init + 250.0)
    orog = 4000.0 * (np.cos(lat_r) ** 2) * np.cos(2.0 * lon_r)

    ps_in = np.exp(lnsp)
    rms_ps_in = float(np.sqrt(np.mean(ps_in**2)))

    mc_prop = fp.diagnose_gpmasscor(
        lnsp, grid=g, mass_target=101_000.0, mode="proportional"
    )
    mc_wght = fp.diagnose_gpmasscor(
        lnsp, grid=g, orog=orog, mass_target=101_000.0, mode="weighted"
    )
    assert "weights" not in mc_prop
    assert "weights" in mc_wght
    assert np.all(mc_wght["ps_corrected"] > 0.0)
    assert np.all(mc_wght["weights"] >= 0.0)
    assert np.any(mc_wght["weights"] > 0.0)
    for res in (mc_prop, mc_wght):
        np.testing.assert_allclose(
            np.exp(res["lnsp_corrected"]), res["ps_corrected"], rtol=1e-12
        )
        np.testing.assert_allclose(
            res["ps_corrected"], ps_in + res["delta_ps"], rtol=1e-12, atol=1e-9
        )
        np.testing.assert_allclose(res["mass_target"], 101_000.0, rtol=1e-14)
        np.testing.assert_allclose(
            res["dm"], res["mass_current"] - res["mass_target"], rtol=1e-12, atol=1e-12
        )
        np.testing.assert_allclose(
            res["dm_ratio_pct"],
            100.0 * res["dm"] / res["mass_target"],
            rtol=1e-12,
            atol=1e-12,
        )
        assert 0.0 < float(res["rms_diff_pct"]) <= float(res["max_diff_pct"])

    if grid_spec in ("F16", "O16"):
        # Direct Gaussian grid: verify exact proportional/weighted delta_ps, weights, and diff %
        np.testing.assert_allclose(
            mc_prop["mass_current"], mc_wght["mass_current"], rtol=1e-14
        )
        np.testing.assert_allclose(
            mc_prop["delta_ps"],
            ps_in * (mc_prop["mass_target"] / mc_prop["mass_current"] - 1.0),
            rtol=1e-12,
            atol=1e-9,
        )
        lam = float(
            -np.sum(mc_wght["delta_ps"] * mc_wght["weights"])
            / np.sum(mc_wght["weights"] ** 2)
        )
        assert lam > 0.0
        np.testing.assert_allclose(
            mc_wght["delta_ps"], -lam * mc_wght["weights"], rtol=1e-12, atol=1e-9
        )
        for res in (mc_prop, mc_wght):
            np.testing.assert_allclose(
                res["max_diff_pct"],
                100.0 * float(np.max(np.abs(res["delta_ps"]))) / rms_ps_in,
                rtol=1e-12,
                atol=1e-12,
            )
            np.testing.assert_allclose(
                res["rms_diff_pct"],
                100.0 * float(np.sqrt(np.mean(res["delta_ps"] ** 2))) / rms_ps_in,
                rtol=1e-12,
                atol=1e-12,
            )

    # Batched (nt=2) float32 with spatial-only orog, per-timestep mass_target, chunk_size=1 & Dask
    nt = 2
    lnsp_2 = np.stack([lnsp, lnsp + 1.0e-3], axis=0).astype(np.float32)
    targets = np.array([101_000.0, 101_050.0], dtype=np.float64)
    mc_batched = fp.diagnose_gpmasscor(
        lnsp_2,
        grid=g,
        orog=orog.astype(np.float32),
        mass_target=targets,
        mode="weighted",
        chunk_size=1,
    )
    assert mc_batched["ps_corrected"].dtype == np.float32
    assert mc_batched["delta_ps"].dtype == np.float32
    assert mc_batched["weights"].dtype == np.float32
    assert mc_batched["mass_target"].shape == (nt,)
    np.testing.assert_allclose(mc_batched["mass_target"], targets, rtol=1e-12)
    np.testing.assert_allclose(
        mc_batched["dm"],
        mc_batched["mass_current"] - mc_batched["mass_target"],
        rtol=1e-12,
        atol=1e-12,
    )
    np.testing.assert_allclose(
        mc_batched["dm_ratio_pct"],
        100.0 * mc_batched["dm"] / mc_batched["mass_target"],
        rtol=1e-12,
        atol=1e-12,
    )

    fp.register_xarray_accessor()
    hdims = ("y", "x") if lnsp.ndim == 2 else ("cell",)
    lnsp_da = xr.DataArray(
        da.from_array(lnsp_2, chunks=(1, *lnsp.shape)),
        dims=("time", *hdims),
        name="lnsp",
    )
    orog_da = xr.DataArray(orog.astype(np.float32), dims=hdims, name="orog")
    mc_da = lnsp_da.fp.diagnose_gpmasscor(
        grid=g, orog=orog_da, mass_target=targets, mode="weighted"
    )
    for k in (
        "lnsp_corrected",
        "ps_corrected",
        "delta_ps",
        "weights",
        "mass_current",
        "mass_target",
        "dm",
        "dm_ratio_pct",
        "max_diff_pct",
        "rms_diff_pct",
    ):
        assert da.core.is_dask_collection(mc_da[k].data)
        np.testing.assert_allclose(
            mc_da[k].compute().values, mc_batched[k], rtol=1e-6, atol=1e-6
        )
