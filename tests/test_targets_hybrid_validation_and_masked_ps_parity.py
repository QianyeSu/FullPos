"""Dual-path and Dask parity tests for vertical target-pressure hybrid validation and masked ps."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
import xarray as xr

import fullpos as fp
from fullpos import _fullpos_rs as rs
from fullpos._vertical.eta import interpolate_to_eta
from fullpos._vertical.height import (
    interpolate_to_flight_level,
    interpolate_to_height_above_orography,
    interpolate_to_height_above_sea,
)
from fullpos._vertical.potential_temperature import interpolate_to_potential_temperature
from fullpos._vertical.potential_vorticity import interpolate_to_potential_vorticity
from fullpos._vertical.temperature import interpolate_to_temperature


def _hybrid_grid(
    nlev: int = 8,
    *,
    ak_top: float = 0.0,
    reversed_levels: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    s = np.linspace(0.0, 1.0, nlev + 1, dtype=np.float64)
    ak = 20_000.0 * s * (1.0 - s)
    ak[0] = ak_top
    bk = s**2
    if reversed_levels:
        return ak[::-1].copy(), bk[::-1].copy()
    return ak, bk


def _masked_ps_vec(case: str) -> np.ndarray:
    if case == "clean":
        return np.array(
            [101_325.0, 99_500.0, 98_200.0, 100_600.0, 97_800.0, 101_000.0],
            dtype=np.float64,
        )
    if case == "mixed":
        return np.array(
            [101_325.0, np.nan, 0.0, -500.0, np.inf, -np.inf],
            dtype=np.float64,
        )
    if case == "all_masked":
        return np.array(
            [np.nan, 0.0, -500.0, -1.0, np.inf, -np.inf],
            dtype=np.float64,
        )
    raise ValueError(f"unknown ps case: {case}")


def _build_4d_atmosphere(
    nlev: int,
    *,
    reversed_levels: bool,
    dtype: Any = np.float64,
) -> dict[str, xr.DataArray]:
    """Build a physically realistic 4D (time=2, level=nlev, y=2, x=3) atmosphere."""
    dt = np.dtype(dtype)
    nt, ny, nx = 2, 2, 3
    eta = np.linspace(0.05, 1.0, nlev, dtype=np.float64)
    t_prof = 212.0 + 78.0 * eta
    q_prof = 1.0e-5 + 1.3e-2 * (eta**2.2)
    u_prof = 28.0 - 18.0 * eta
    v_prof = -6.0 + 12.0 * eta
    pv_prof = 5.0e-6 * np.exp(-3.0 * eta) + 2.0e-7
    if reversed_levels:
        t_prof = t_prof[::-1].copy()
        q_prof = q_prof[::-1].copy()
        u_prof = u_prof[::-1].copy()
        v_prof = v_prof[::-1].copy()
        pv_prof = pv_prof[::-1].copy()

    t_shift = np.linspace(-0.8, 0.8, nt, dtype=np.float64)[:, None, None, None]
    y_shift = np.linspace(-1.0, 1.0, ny, dtype=np.float64)[None, None, :, None]
    x_shift = np.linspace(-0.6, 0.6, nx, dtype=np.float64)[None, None, None, :]
    dims = ("time", "level", "y", "x")
    return {
        "t": xr.DataArray(
            (t_prof[None, :, None, None] + t_shift + y_shift + x_shift).astype(dt),
            dims=dims,
            name="t",
        ),
        "q": xr.DataArray(
            np.broadcast_to(q_prof[None, :, None, None], (nt, nlev, ny, nx))
            .astype(dt)
            .copy(),
            dims=dims,
            name="q",
        ),
        "u": xr.DataArray(
            (u_prof[None, :, None, None] + 0.5 * t_shift + y_shift + x_shift).astype(
                dt
            ),
            dims=dims,
            name="u",
        ),
        "v": xr.DataArray(
            (
                v_prof[None, :, None, None]
                - 0.5 * t_shift
                - 0.5 * x_shift
                + 0.0 * y_shift
            ).astype(dt),
            dims=dims,
            name="v",
        ),
        "pv": xr.DataArray(
            np.broadcast_to(pv_prof[None, :, None, None], (nt, nlev, ny, nx))
            .astype(np.float64)
            .copy(),
            dims=dims,
            name="pv",
        ),
        "orog": xr.DataArray(
            np.linspace(0.0, 4500.0, nt * ny * nx, dtype=np.float64).reshape(
                nt, ny, nx
            ),
            dims=("time", "y", "x"),
            name="z",
        ),
        "coriolis": xr.DataArray(
            np.full((nt, ny, nx), 1.0e-4, dtype=np.float64),
            dims=("time", "y", "x"),
            name="coriolis",
        ),
    }


def _build_4d_ps(case: str) -> xr.DataArray:
    base = _masked_ps_vec(case)
    # Two time steps x (y=2, x=3) = 12 columns; valid indices match across clean & mixed.
    ps2 = np.concatenate([base, base[::-1]])
    return xr.DataArray(ps2.reshape(2, 2, 3), dims=("time", "y", "x"), name="sp")


@pytest.mark.parametrize("reversed_levels", [False, True])
@pytest.mark.parametrize("ps_case", ["mixed", "all_masked"])
def test_native_target_pressure_solvers_masked_ps_and_invalid_coeffs(
    reversed_levels: bool,
    ps_case: str,
) -> None:
    """Native eta/theta/pv/height/temperature pressure solvers mask invalid ps and reject bad (ak, bk)."""
    nlev = 6
    ak, bk = _hybrid_grid(nlev, ak_top=0.0, reversed_levels=reversed_levels)
    ps = _masked_ps_vec(ps_case)
    ncol = ps.size
    invalid = ~(np.isfinite(ps) & (ps > 0.0))

    eta = np.linspace(0.05, 1.0, nlev, dtype=np.float64)
    if reversed_levels:
        eta = eta[::-1].copy()
    t = np.broadcast_to((212.0 + 78.0 * eta)[None, :], (ncol, nlev)).copy()
    q = np.broadcast_to((1.0e-5 + 1.2e-2 * eta**2)[None, :], (ncol, nlev)).copy()
    pv = np.broadcast_to(
        (5.0e-6 * np.exp(-3.0 * eta) + 2.0e-7)[None, :], (ncol, nlev)
    ).copy()
    cor = np.full(ncol, 1.0e-4, dtype=np.float64)
    orog = np.linspace(0.0, 4000.0, ncol, dtype=np.float64)

    eta_lvls = np.array([1.0, 3.0, 6.0], dtype=np.float64)
    th_lvls = np.array([300.0, 330.0], dtype=np.float64)
    pv_lvls = np.array([1.5e-6, 2.0e-6], dtype=np.float64)
    h_lvls = np.array([500.0, 2000.0], dtype=np.float64)
    t_lvls = np.array([273.15, 250.0], dtype=np.float64)

    solvers = [
        (
            "eta",
            rs.eta_pressures(ak, bk, ps, eta_lvls),
            lambda: rs.eta_pressures(ak, bk, ps[:1], eta_lvls),
        ),
        (
            "theta_dry",
            rs.theta_pressures(t, ak, bk, ps, th_lvls),
            lambda: rs.theta_pressures(t[:1], ak, bk, ps[:1], th_lvls),
        ),
        (
            "theta_moist",
            rs.theta_pressures(t, ak, bk, ps, th_lvls, q),
            lambda: rs.theta_pressures(t[:1], ak, bk, ps[:1], th_lvls, q[:1]),
        ),
        (
            "pv",
            rs.potential_vorticity_pressures(pv, ak, bk, ps, cor, pv_lvls),
            lambda: rs.potential_vorticity_pressures(
                pv[:1], ak, bk, ps[:1], cor[:1], pv_lvls
            ),
        ),
        (
            "height_agl",
            rs.height_above_orography_pressures(t, q, ak, bk, ps, orog, h_lvls),
            lambda: rs.height_above_orography_pressures(
                t[:1], q[:1], ak, bk, ps[:1], orog[:1], h_lvls
            ),
        ),
        (
            "height_msl",
            rs.height_above_sea_pressures(t, q, ak, bk, ps, orog, h_lvls),
            lambda: rs.height_above_sea_pressures(
                t[:1], q[:1], ak, bk, ps[:1], orog[:1], h_lvls
            ),
        ),
        (
            "temperature",
            rs.temperature_pressures(t, ak, bk, ps, t_lvls),
            lambda: rs.temperature_pressures(t[:1], ak, bk, ps[:1], t_lvls),
        ),
    ]
    for label, got, ref_fn in solvers:
        assert np.all(np.isnan(got[invalid])), f"{label}: invalid columns must be NaN"
        if ps_case == "mixed":
            ref0 = ref_fn()
            np.testing.assert_allclose(got[:1], ref0, rtol=1e-11, atol=1e-12)

    # Negative masked ps must not corrupt has_zero_top for valid col 0 when ak[0] > 0, bk[0] > 0.
    ak_pos = np.array([100.0, 12_000.0, 20_000.0, 16_000.0, 9_000.0, 4_000.0, 0.0])
    bk_pos = np.array([0.01, 0.04, 0.15, 0.35, 0.60, 0.82, 1.0])
    if reversed_levels:
        ak_pos = ak_pos[::-1].copy()
        bk_pos = bk_pos[::-1].copy()
    ps_neg_mix = np.array([101_325.0, -50_000.0], dtype=np.float64)
    for fn, args_ref, args_mix in (
        (
            rs.height_above_sea_pressures,
            (t[:1], None, ak_pos, bk_pos, ps_neg_mix[:1], orog[:1], h_lvls),
            (t[:2], None, ak_pos, bk_pos, ps_neg_mix, orog[:2], h_lvls),
        ),
        (
            rs.temperature_pressures,
            (t[:1], ak_pos, bk_pos, ps_neg_mix[:1], t_lvls),
            (t[:2], ak_pos, bk_pos, ps_neg_mix, t_lvls),
        ),
    ):
        r0 = fn(*args_ref)
        rm = fn(*args_mix)
        np.testing.assert_array_equal(rm[:1], r0)
        assert np.all(np.isnan(rm[1:]))

    # Invalid hybrid coefficients (negative top, non-monotonic, NaN, Inf) must raise ValueError.
    ak_neg = ak.copy()
    ak_neg[nlev if reversed_levels else 0] = -100.0
    ak_nonmono = np.array([0.0, 60_000.0, 10_000.0, 25_000.0, 12_000.0, 5_000.0, 0.0])
    bk_nonmono = np.array([0.0, 0.0, 0.1, 0.3, 0.5, 0.8, 1.0])
    ak_nan = ak.copy()
    ak_nan[2] = np.nan
    ak_inf = ak.copy()
    ak_inf[2] = np.inf
    for a_err, b_err in (
        (ak_neg, bk),
        (ak_nonmono, bk_nonmono),
        (ak_nan, bk),
        (ak_inf, bk),
    ):
        with pytest.raises(ValueError):
            rs.eta_pressures(a_err, b_err, ps, eta_lvls)
        with pytest.raises(ValueError):
            rs.theta_pressures(t, a_err, b_err, ps, th_lvls)
        with pytest.raises(ValueError):
            rs.potential_vorticity_pressures(pv, a_err, b_err, ps, cor, pv_lvls)
        with pytest.raises(ValueError):
            rs.height_above_orography_pressures(t, q, a_err, b_err, ps, orog, h_lvls)
        with pytest.raises(ValueError):
            rs.height_above_sea_pressures(t, q, a_err, b_err, ps, orog, h_lvls)
        with pytest.raises(ValueError):
            rs.temperature_pressures(t, a_err, b_err, ps, t_lvls)


@pytest.mark.parametrize(
    "target_kind",
    [
        "eta",
        "theta_dry",
        "theta_moist",
        "pv",
        "height_agl",
        "height_msl",
        "flight_level",
        "temperature",
    ],
)
@pytest.mark.parametrize("reversed_levels", [False, True])
@pytest.mark.parametrize("ps_case", ["clean", "mixed", "all_masked"])
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_vertical_target_interpolations_masked_ps_dual_path_and_dask_parity(
    target_kind: str,
    reversed_levels: bool,
    ps_case: str,
    dtype: Any,
) -> None:
    """All vertical target wrappers maintain 4D mono/streaming/budget/Dask parity on masked ps."""
    dask_array = pytest.importorskip("dask.array")
    nlev = 6
    dt = np.dtype(dtype)
    rtol, atol = (1e-4, 1e-3) if dt == np.dtype(np.float32) else (1e-11, 1e-12)
    ak, bk = _hybrid_grid(nlev, ak_top=0.0, reversed_levels=reversed_levels)
    atm = _build_4d_atmosphere(nlev, reversed_levels=reversed_levels, dtype=dt)
    ps_da = _build_4d_ps(ps_case)
    invalid = ~(np.isfinite(ps_da.values) & (ps_da.values > 0.0))

    ds = xr.Dataset({"q": atm["q"], "t": atm["t"], "u": atm["u"], "v": atm["v"]})

    def _run(
        data: xr.Dataset,
        ps_in: xr.DataArray,
        *,
        lazy: bool = False,
        auto_stream: bool | None = False,
        chunks: dict[str, int] | None = None,
    ) -> xr.Dataset:
        ch3 = {"time": 1, "level": nlev, "x": 2}
        ch2 = {"time": 1, "x": 2}
        t_in = atm["t"].chunk(ch3) if lazy else atm["t"]
        q_in = atm["q"].chunk(ch3) if lazy else atm["q"]
        pv_in = atm["pv"].chunk(ch3) if lazy else atm["pv"]
        orog_in = atm["orog"].chunk(ch2) if lazy else atm["orog"]
        cor_in = atm["coriolis"].chunk(ch2) if lazy else atm["coriolis"]
        common: dict[str, Any] = dict(
            hybrid_coefficients=(ak, bk),
            surface_pressure=ps_in,
        )
        if not lazy:
            common["auto_stream"] = auto_stream
            if chunks is not None:
                common["chunks"] = chunks

        if target_kind == "eta":
            return interpolate_to_eta(data, levels=[1, 3, 6], **common)
        if target_kind == "theta_dry":
            return interpolate_to_potential_temperature(
                data, levels=[305.0, 330.0], temperature=t_in, **common
            )
        if target_kind == "theta_moist":
            return interpolate_to_potential_temperature(
                data,
                levels=[305.0, 330.0],
                temperature=t_in,
                specific_humidity=q_in,
                **common,
            )
        if target_kind == "pv":
            return interpolate_to_potential_vorticity(
                data,
                levels=[1.5e-6, 2.0e-6],
                potential_vorticity=pv_in,
                coriolis=cor_in,
                **common,
            )
        if target_kind == "height_agl":
            return interpolate_to_height_above_orography(
                data,
                levels=[500.0, 2000.0],
                temperature=t_in,
                specific_humidity=q_in,
                orography_geopotential=orog_in,
                **common,
            )
        if target_kind == "height_msl":
            return interpolate_to_height_above_sea(
                data,
                levels=[1000.0, 3000.0],
                temperature=t_in,
                specific_humidity=q_in,
                orography_geopotential=orog_in,
                **common,
            )
        if target_kind == "flight_level":
            return interpolate_to_flight_level(
                data,
                levels=[50.0, 150.0],
                temperature=t_in,
                orography_geopotential=orog_in,
                **common,
            )
        return interpolate_to_temperature(
            data, levels=[273.15, 250.0], temperature=t_in, **common
        )

    mono = _run(ds, ps_da, auto_stream=False)
    streamed = _run(ds, ps_da, auto_stream=True, chunks={"level": 2})
    with fp.resource_budget(max_mem="4KiB"):
        budgeted = _run(ds, ps_da, auto_stream=None)

    lazy_ds = ds.chunk({"time": 1, "level": nlev, "x": 2})
    lazy_out = _run(lazy_ds, ps_da.chunk({"time": 1, "x": 2}), lazy=True)
    for key in ("q", "t", "u", "v"):
        assert isinstance(lazy_out[key].data, dask_array.Array)
    lazy_computed = lazy_out.compute()

    for got in (streamed, budgeted, lazy_computed):
        for key in ("q", "t", "u", "v"):
            np.testing.assert_allclose(
                got[key].values,
                mono[key].values,
                rtol=rtol,
                atol=atol,
                equal_nan=True,
            )

    invalid_4d = np.broadcast_to(invalid[:, None, :, :], mono["q"].shape)
    if np.any(invalid):
        for key in ("q", "t", "u", "v"):
            assert np.all(np.isnan(mono[key].values[invalid_4d]))

    if ps_case == "mixed":
        clean_ref = _run(ds, _build_4d_ps("clean"), auto_stream=False)
        valid_4d = ~invalid_4d
        for key in ("q", "t", "u", "v"):
            np.testing.assert_allclose(
                mono[key].values[valid_4d],
                clean_ref[key].values[valid_4d],
                rtol=rtol,
                atol=atol,
                equal_nan=True,
            )


@pytest.mark.parametrize("reversed_levels", [False, True])
def test_vertical_target_interpolations_reject_invalid_hybrid_coeffs_all_modes(
    reversed_levels: bool,
) -> None:
    """All vertical target wrappers reject negative/non-monotonic/non-finite (ak, bk) across all modes."""
    nlev = 6
    ak_ok, bk_ok = _hybrid_grid(nlev, ak_top=0.0, reversed_levels=reversed_levels)
    ak_neg = ak_ok.copy()
    ak_neg[nlev if reversed_levels else 0] = -100.0
    ak_bad = np.array([0.0, 60_000.0, 10_000.0, 25_000.0, 12_000.0, 5_000.0, 0.0])
    bk_bad = np.array([0.0, 0.0, 0.1, 0.3, 0.5, 0.8, 1.0])
    atm = _build_4d_atmosphere(nlev, reversed_levels=reversed_levels)
    ps_da = _build_4d_ps("mixed")
    q_da = atm["q"]
    ch3 = {"time": 1, "level": nlev, "x": 2}
    ch2 = {"time": 1, "x": 2}

    cases: list[tuple[Any, dict[str, Any], dict[str, Any]]] = [
        (interpolate_to_eta, {"levels": [1, 3]}, {}),
        (
            interpolate_to_potential_temperature,
            {"levels": [310.0], "temperature": atm["t"]},
            {"levels": [310.0], "temperature": atm["t"].chunk(ch3)},
        ),
        (
            interpolate_to_potential_vorticity,
            {
                "levels": [2.0e-6],
                "potential_vorticity": atm["pv"],
                "coriolis": atm["coriolis"],
            },
            {
                "levels": [2.0e-6],
                "potential_vorticity": atm["pv"].chunk(ch3),
                "coriolis": atm["coriolis"].chunk(ch2),
            },
        ),
        (
            interpolate_to_height_above_orography,
            {
                "levels": [500.0],
                "temperature": atm["t"],
                "orography_geopotential": atm["orog"],
            },
            {
                "levels": [500.0],
                "temperature": atm["t"].chunk(ch3),
                "orography_geopotential": atm["orog"].chunk(ch2),
            },
        ),
        (
            interpolate_to_height_above_sea,
            {
                "levels": [1000.0],
                "temperature": atm["t"],
                "orography_geopotential": atm["orog"],
            },
            {
                "levels": [1000.0],
                "temperature": atm["t"].chunk(ch3),
                "orography_geopotential": atm["orog"].chunk(ch2),
            },
        ),
        (
            interpolate_to_flight_level,
            {
                "levels": [100.0],
                "temperature": atm["t"],
                "orography_geopotential": atm["orog"],
            },
            {
                "levels": [100.0],
                "temperature": atm["t"].chunk(ch3),
                "orography_geopotential": atm["orog"].chunk(ch2),
            },
        ),
        (
            interpolate_to_temperature,
            {"levels": [273.15], "temperature": atm["t"]},
            {"levels": [273.15], "temperature": atm["t"].chunk(ch3)},
        ),
    ]

    for a_err, b_err in ((ak_neg, bk_ok), (ak_bad, bk_bad)):
        for fn, eager_kw, lazy_kw in cases:
            with pytest.raises(ValueError):
                fn(
                    q_da,
                    hybrid_coefficients=(a_err, b_err),
                    surface_pressure=ps_da,
                    auto_stream=False,
                    **eager_kw,
                )
            with pytest.raises(ValueError):
                fn(
                    q_da,
                    hybrid_coefficients=(a_err, b_err),
                    surface_pressure=ps_da,
                    auto_stream=True,
                    chunks={"level": 2},
                    **eager_kw,
                )
            with fp.resource_budget(max_mem="4KiB"), pytest.raises(ValueError):
                fn(
                    q_da,
                    hybrid_coefficients=(a_err, b_err),
                    surface_pressure=ps_da,
                    auto_stream=None,
                    **eager_kw,
                )
            with pytest.raises(ValueError):
                fn(
                    q_da.chunk(ch3),
                    hybrid_coefficients=(a_err, b_err),
                    surface_pressure=ps_da.chunk(ch2),
                    **(lazy_kw or eager_kw),
                ).compute()

    # Valid coefficients also match across 1D (level,) + 0D scalar masked ps.
    col_1d = xr.DataArray(
        np.linspace(215.0, 290.0, nlev, dtype=np.float64)[
            :: -1 if reversed_levels else 1
        ].copy(),
        dims=("level",),
        name="t",
    )
    out_1d_mono = interpolate_to_eta(
        col_1d,
        levels=[2, 4],
        hybrid_coefficients=(ak_ok, bk_ok),
        surface_pressure=xr.DataArray(np.nan),
        auto_stream=False,
    )
    out_1d_stream = interpolate_to_eta(
        col_1d,
        levels=[2, 4],
        hybrid_coefficients=(ak_ok, bk_ok),
        surface_pressure=xr.DataArray(np.nan),
        auto_stream=True,
        chunks={"level": 2},
    )
    np.testing.assert_allclose(
        out_1d_stream.values,
        out_1d_mono.values,
        rtol=1e-11,
        atol=1e-12,
        equal_nan=True,
    )
    assert np.all(np.isnan(out_1d_mono.values))
