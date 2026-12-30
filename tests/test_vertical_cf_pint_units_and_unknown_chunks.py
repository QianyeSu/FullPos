"""Regression tests for vertical CF unit conversion, Pint-Dask dispatch, and unknown Dask chunks."""

from __future__ import annotations

import subprocess
import sys
import warnings
from typing import Any

import numpy as np
import pytest
import xarray as xr

import fullpos as fp
from fullpos._vertical._lazy_blocks import _align_lazy_inputs, has_lazy_input
from fullpos._xarray_compat import is_dask_array
from fullpos.errors import FullposDimensionError


class _ComputeSpy:
    """Dask Callback spy counting how many tasks execute during lazy graph construction."""

    def __init__(self) -> None:
        from dask.callbacks import Callback

        self.tasks_executed = 0
        spy = self

        class _SpyCallback(Callback):
            def _pretask(self, key: Any, dsk: Any, state: Any) -> None:
                spy.tasks_executed += 1

        self._cb = _SpyCallback()

    def __enter__(self) -> _ComputeSpy:
        self._cb.__enter__()
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self._cb.__exit__(exc_type, exc_val, exc_tb)


def _make_vertical_state(
    *,
    seed: int = 101,
    nlev: int = 6,
    nlat: int = 4,
    nlon: int = 5,
) -> dict[str, Any]:
    """Create a realistic synthetic hybrid-level atmospheric column state in SI units."""
    ak = np.array(
        [0.0, 5000.0, 15000.0, 20000.0, 15000.0, 5000.0, 0.0], dtype=np.float64
    )
    bk = np.array([0.0, 0.0, 0.05, 0.25, 0.55, 0.82, 1.0], dtype=np.float64)
    tgt_ak = np.array([0.0, 8000.0, 18000.0, 12000.0, 4000.0, 0.0], dtype=np.float64)
    tgt_bk = np.array([0.0, 0.02, 0.20, 0.55, 0.85, 1.0], dtype=np.float64)
    pv_coeff = np.concatenate([ak, bk])
    rng = np.random.default_rng(seed)

    t_np = np.linspace(215.0, 295.0, nlev)[:, None, None] + rng.uniform(
        -2.0, 2.0, (nlev, nlat, nlon)
    )
    q_np = np.clip(
        np.linspace(1e-5, 1.2e-2, nlev)[:, None, None]
        * (1.0 + 0.1 * rng.standard_normal((nlev, nlat, nlon))),
        1e-6,
        0.03,
    )
    u_np = rng.normal(10.0, 5.0, (nlev, nlat, nlon))
    v_np = rng.normal(0.0, 5.0, (nlev, nlat, nlon))
    pv_np = np.linspace(5e-6, 0.2e-6, nlev)[:, None, None] * np.ones((1, nlat, nlon))
    ps_np = 98000.0 + rng.uniform(-3000.0, 3000.0, (nlat, nlon))
    z_src_np = rng.uniform(500.0, 5000.0, (nlat, nlon))
    z_tgt_np = z_src_np + rng.uniform(-400.0, 800.0, (nlat, nlon))
    lats = np.linspace(60.0, 30.0, nlat)
    lons = np.linspace(0.0, 20.0, nlon)
    corio_np = (2.0 * 7.2921150e-5 * np.sin(np.deg2rad(lats)))[:, None] * np.ones(
        (1, nlon)
    )
    p3d_np = 0.5 * (
        (ak[:-1] + ak[1:])[:, None, None]
        + (bk[:-1] + bk[1:])[:, None, None] * ps_np[None, :, :]
    )

    coords_h = {"hybrid": np.arange(1, nlev + 1), "latitude": lats, "longitude": lons}
    coords_s = {"latitude": lats, "longitude": lons}
    dims_h = ("hybrid", "latitude", "longitude")
    dims_s = ("latitude", "longitude")

    t_si = xr.DataArray(
        t_np,
        dims=dims_h,
        coords=coords_h,
        name="t",
        attrs={"GRIB_pv": pv_coeff, "units": "K"},
    )
    q_si = xr.DataArray(
        q_np,
        dims=dims_h,
        coords=coords_h,
        name="q",
        attrs={"GRIB_pv": pv_coeff, "units": "kg kg-1"},
    )
    u_si = xr.DataArray(
        u_np,
        dims=dims_h,
        coords=coords_h,
        name="u",
        attrs={"GRIB_pv": pv_coeff, "units": "m s-1"},
    )
    v_si = xr.DataArray(
        v_np,
        dims=dims_h,
        coords=coords_h,
        name="v",
        attrs={"GRIB_pv": pv_coeff, "units": "m s-1"},
    )
    pv_si = xr.DataArray(
        pv_np,
        dims=dims_h,
        coords=coords_h,
        name="pv",
        attrs={"GRIB_pv": pv_coeff, "units": "K m2 kg-1 s-1"},
    )
    ps_si = xr.DataArray(
        ps_np, dims=dims_s, coords=coords_s, name="sp", attrs={"units": "Pa"}
    )
    z_src_si = xr.DataArray(
        z_src_np, dims=dims_s, coords=coords_s, name="z", attrs={"units": "m2 s-2"}
    )
    z_tgt_si = xr.DataArray(
        z_tgt_np, dims=dims_s, coords=coords_s, name="z", attrs={"units": "m2 s-2"}
    )
    corio_si = xr.DataArray(
        corio_np, dims=dims_s, coords=coords_s, name="coriolis", attrs={"units": "s-1"}
    )
    p3d_si = xr.DataArray(
        p3d_np, dims=dims_h, coords=coords_h, name="p", attrs={"units": "Pa"}
    )

    return {
        "ak": ak,
        "bk": bk,
        "tgt_ak": tgt_ak,
        "tgt_bk": tgt_bk,
        "pv_coeff": pv_coeff,
        "t_si": t_si,
        "q_si": q_si,
        "u_si": u_si,
        "v_si": v_si,
        "pv_si": pv_si,
        "ps_si": ps_si,
        "z_src_si": z_src_si,
        "z_tgt_si": z_tgt_si,
        "corio_si": corio_si,
        "p3d_si": p3d_si,
        "t_np": t_np,
        "q_np": q_np,
        "u_np": u_np,
        "v_np": v_np,
        "pv_np": pv_np,
        "ps_np": ps_np,
        "z_src_np": z_src_np,
        "z_tgt_np": z_tgt_np,
        "corio_np": corio_np,
        "p3d_np": p3d_np,
    }


def _to_non_si_copies(st: dict[str, Any]) -> dict[str, xr.DataArray]:
    t_c = st["t_si"].copy(data=st["t_np"] - 273.15)
    t_c.attrs = {**st["t_si"].attrs, "units": "degC"}

    q_gkg = st["q_si"].copy(data=st["q_np"] * 1000.0)
    q_gkg.attrs = {**st["q_si"].attrs, "units": "g kg-1"}

    ps_hpa = st["ps_si"].copy(data=st["ps_np"] / 100.0)
    ps_hpa.attrs = {**st["ps_si"].attrs, "units": "hPa"}

    z_src_kj = st["z_src_si"].copy(data=st["z_src_np"] / 1000.0)
    z_src_kj.attrs = {**st["z_src_si"].attrs, "units": "kJ kg-1"}

    z_tgt_kj = st["z_tgt_si"].copy(data=st["z_tgt_np"] / 1000.0)
    z_tgt_kj.attrs = {**st["z_tgt_si"].attrs, "units": "kJ kg-1"}

    pv_pvu = st["pv_si"].copy(data=st["pv_np"] * 1e6)
    pv_pvu.attrs = {**st["pv_si"].attrs, "units": "PVU"}

    return {
        "t_c": t_c,
        "q_gkg": q_gkg,
        "ps_hpa": ps_hpa,
        "z_src_kj": z_src_kj,
        "z_tgt_kj": z_tgt_kj,
        "pv_pvu": pv_pvu,
    }


# ---------------------------------------------------------------------------
# 1. Vertical interpolation non-SI CF unit parity (eager, streaming, lazy)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("target", "levels"),
    [
        ("height_above_sea", [1500.0, 3000.0]),
        ("height_above_orography", [500.0, 2000.0]),
        ("flight_level", [50.0, 150.0]),
    ],
)
def test_height_targets_non_si_cf_units_eager_streaming_and_lazy(
    target: str,
    levels: list[float],
) -> None:
    pytest.importorskip("dask.array")
    st = _make_vertical_state(seed=101)
    non_si = _to_non_si_copies(st)

    ref = fp.vertical_interpolate(
        st["u_si"],
        target=target,
        levels=levels,
        surface_pressure=st["ps_si"],
        temperature=st["t_si"],
        specific_humidity=st["q_si"],
        orography_geopotential=st["z_src_si"],
    )
    eager_cf = fp.vertical_interpolate(
        st["u_si"],
        target=target,
        levels=levels,
        surface_pressure=non_si["ps_hpa"],
        temperature=non_si["t_c"],
        specific_humidity=non_si["q_gkg"],
        orography_geopotential=non_si["z_src_kj"],
    )
    np.testing.assert_allclose(
        eager_cf.values, ref.values, rtol=1e-11, atol=1e-12, equal_nan=True
    )

    stream_cf = fp.vertical_interpolate(
        st["u_si"],
        target=target,
        levels=levels,
        surface_pressure=non_si["ps_hpa"],
        temperature=non_si["t_c"],
        specific_humidity=non_si["q_gkg"],
        orography_geopotential=non_si["z_src_kj"],
        chunks={"latitude": 2},
        auto_stream=True,
    )
    np.testing.assert_allclose(
        stream_cf.values, ref.values, rtol=1e-11, atol=1e-12, equal_nan=True
    )

    with _ComputeSpy() as spy:
        lazy_cf = fp.vertical_interpolate(
            st["u_si"].chunk({"hybrid": 3, "latitude": 2, "longitude": 5}),
            target=target,
            levels=levels,
            surface_pressure=non_si["ps_hpa"].chunk({"latitude": 2, "longitude": 5}),
            temperature=non_si["t_c"].chunk(
                {"hybrid": 3, "latitude": 2, "longitude": 5}
            ),
            specific_humidity=non_si["q_gkg"].chunk(
                {"hybrid": 3, "latitude": 2, "longitude": 5}
            ),
            orography_geopotential=non_si["z_src_kj"].chunk(
                {"latitude": 2, "longitude": 5}
            ),
        )
    assert spy.tasks_executed == 0
    assert is_dask_array(lazy_cf.data)
    np.testing.assert_allclose(
        lazy_cf.data.compute(), ref.values, rtol=1e-11, atol=1e-12, equal_nan=True
    )


def test_apache_pressure_coupled_non_si_cf_units_and_attrs() -> None:
    pytest.importorskip("dask.array")
    st = _make_vertical_state(seed=102)
    non_si = _to_non_si_copies(st)
    levels = [50000.0, 85000.0, 105000.0]

    ds_si = xr.Dataset(
        {"t": st["t_si"], "u": st["u_si"], "v": st["v_si"], "q": st["q_si"]}
    )
    ds_cf = xr.Dataset(
        {"t": non_si["t_c"], "u": st["u_si"], "v": st["v_si"], "q": non_si["q_gkg"]}
    )

    ref = fp.vertical_interpolate(
        ds_si,
        target="pressure",
        levels=levels,
        surface_pressure=st["ps_si"],
        source_orography=st["z_src_si"],
        target_orography=st["z_tgt_si"],
    )
    got_eager = fp.vertical_interpolate(
        ds_cf,
        target="pressure",
        levels=levels,
        surface_pressure=non_si["ps_hpa"],
        source_orography=non_si["z_src_kj"],
        target_orography=non_si["z_tgt_kj"],
    )
    got_stream = fp.vertical_interpolate(
        ds_cf,
        target="pressure",
        levels=levels,
        surface_pressure=non_si["ps_hpa"],
        source_orography=non_si["z_src_kj"],
        target_orography=non_si["z_tgt_kj"],
        chunks={"latitude": 2},
        auto_stream=True,
    )
    with _ComputeSpy() as spy:
        got_lazy = fp.vertical_interpolate(
            ds_cf.chunk({"hybrid": 3, "latitude": 2, "longitude": 5}),
            target="pressure",
            levels=levels,
            surface_pressure=non_si["ps_hpa"].chunk({"latitude": 2, "longitude": 5}),
            source_orography=non_si["z_src_kj"].chunk({"latitude": 2, "longitude": 5}),
            target_orography=non_si["z_tgt_kj"].chunk({"latitude": 2, "longitude": 5}),
        )
    assert spy.tasks_executed == 0
    assert is_dask_array(got_lazy["t"].data)
    assert is_dask_array(got_lazy["q"].data)

    for res in (got_eager, got_stream, got_lazy):
        assert res["t"].attrs["units"] == "K"
        assert res["q"].attrs["units"] == "kg kg-1"
        for var in ("t", "u", "v", "q"):
            vals = (
                res[var].data.compute()
                if is_dask_array(res[var].data)
                else res[var].values
            )
            np.testing.assert_allclose(
                vals, ref[var].values, rtol=1e-11, atol=1e-12, equal_nan=True
            )


def test_apache_model_level_non_si_cf_units_and_attrs() -> None:
    pytest.importorskip("dask.array")
    st = _make_vertical_state(seed=103)
    non_si = _to_non_si_copies(st)
    g0 = 9.80665

    ds_si = xr.Dataset(
        {"t": st["t_si"], "u": st["u_si"], "v": st["v_si"], "q": st["q_si"]}
    )
    ds_cf = xr.Dataset(
        {"t": non_si["t_c"], "u": st["u_si"], "v": st["v_si"], "q": non_si["q_gkg"]}
    )
    h_src_km = st["z_src_si"].copy(data=st["z_src_np"] / (g0 * 1000.0))
    h_src_km.attrs = {"units": "km"}
    h_tgt_km = st["z_tgt_si"].copy(data=st["z_tgt_np"] / (g0 * 1000.0))
    h_tgt_km.attrs = {"units": "km"}

    ref = fp.vertical_interpolate(
        ds_si,
        target="model_level",
        surface_pressure=st["ps_si"],
        target_hybrid_coefficients=(st["tgt_ak"], st["tgt_bk"]),
        source_orography=st["z_src_si"],
        target_orography=st["z_tgt_si"],
    )
    got_kj = fp.vertical_interpolate(
        ds_cf,
        target="model_level",
        surface_pressure=non_si["ps_hpa"],
        target_hybrid_coefficients=(st["tgt_ak"], st["tgt_bk"]),
        source_orography=non_si["z_src_kj"],
        target_orography=non_si["z_tgt_kj"],
    )
    got_km = fp.vertical_interpolate(
        ds_cf,
        target="model_level",
        surface_pressure=non_si["ps_hpa"],
        target_hybrid_coefficients=(st["tgt_ak"], st["tgt_bk"]),
        source_orography=h_src_km,
        target_orography=h_tgt_km,
        orography_is_geopotential=False,
    )
    with _ComputeSpy() as spy:
        got_lazy = fp.vertical_interpolate(
            ds_cf.chunk({"hybrid": 3, "latitude": 2, "longitude": 5}),
            target="model_level",
            surface_pressure=non_si["ps_hpa"].chunk({"latitude": 2, "longitude": 5}),
            target_hybrid_coefficients=(st["tgt_ak"], st["tgt_bk"]),
            source_orography=non_si["z_src_kj"].chunk({"latitude": 2, "longitude": 5}),
            target_orography=non_si["z_tgt_kj"].chunk({"latitude": 2, "longitude": 5}),
        )
    assert spy.tasks_executed == 0
    assert is_dask_array(got_lazy["t"].data)

    for res in (got_kj, got_km, got_lazy):
        assert res["t"].attrs["units"] == "K"
        assert res["q"].attrs["units"] == "kg kg-1"
        for var in ("t", "u", "v", "q"):
            vals = (
                res[var].data.compute()
                if is_dask_array(res[var].data)
                else res[var].values
            )
            np.testing.assert_allclose(
                vals, ref[var].values, rtol=1e-11, atol=1e-12, equal_nan=True
            )


def test_potential_vorticity_pvu_units_eager_streaming_and_lazy() -> None:
    pytest.importorskip("dask.array")
    st = _make_vertical_state(seed=104)
    non_si = _to_non_si_copies(st)
    levels = [1.5e-6, 2.0e-6]

    ref = fp.vertical_interpolate(
        st["u_si"],
        target="potential_vorticity",
        levels=levels,
        surface_pressure=st["ps_si"],
        potential_vorticity=st["pv_si"],
        coriolis=st["corio_si"],
    )
    got_eager = fp.vertical_interpolate(
        st["u_si"],
        target="potential_vorticity",
        levels=levels,
        surface_pressure=non_si["ps_hpa"],
        potential_vorticity=non_si["pv_pvu"],
        coriolis=st["corio_si"],
    )
    got_stream = fp.vertical_interpolate(
        st["u_si"],
        target="potential_vorticity",
        levels=levels,
        surface_pressure=non_si["ps_hpa"],
        potential_vorticity=non_si["pv_pvu"],
        coriolis=st["corio_si"],
        chunks={"latitude": 2},
        auto_stream=True,
    )
    with _ComputeSpy() as spy:
        got_lazy = fp.vertical_interpolate(
            st["u_si"].chunk({"hybrid": 3, "latitude": 2, "longitude": 5}),
            target="potential_vorticity",
            levels=levels,
            surface_pressure=non_si["ps_hpa"].chunk({"latitude": 2, "longitude": 5}),
            potential_vorticity=non_si["pv_pvu"].chunk(
                {"hybrid": 3, "latitude": 2, "longitude": 5}
            ),
            coriolis=st["corio_si"].chunk({"latitude": 2, "longitude": 5}),
        )
    assert spy.tasks_executed == 0
    assert is_dask_array(got_lazy.data)

    np.testing.assert_allclose(
        got_eager.values, ref.values, rtol=1e-11, atol=1e-12, equal_nan=True
    )
    np.testing.assert_allclose(
        got_stream.values, ref.values, rtol=1e-11, atol=1e-12, equal_nan=True
    )
    np.testing.assert_allclose(
        got_lazy.data.compute(), ref.values, rtol=1e-11, atol=1e-12, equal_nan=True
    )


def test_single_field_temperature_and_remap_927_non_si_cf_units() -> None:
    pytest.importorskip("dask.array")
    from fullpos.vertical import remap_model_levels_3d

    st = _make_vertical_state(seed=105)
    non_si = _to_non_si_copies(st)
    levels = [50000.0, 105000.0]

    # Single-field PPT temperature interpolation with subterranean extrapolation
    ref_t = fp.vertical_interpolate(
        st["t_si"],
        target="pressure",
        levels=levels,
        surface_pressure=st["ps_si"],
    )
    got_t_eager = fp.vertical_interpolate(
        non_si["t_c"],
        target="pressure",
        levels=levels,
        surface_pressure=non_si["ps_hpa"],
    )
    with _ComputeSpy() as spy:
        got_t_lazy = fp.vertical_interpolate(
            non_si["t_c"].chunk({"hybrid": 3, "latitude": 2, "longitude": 5}),
            target="pressure",
            levels=levels,
            surface_pressure=non_si["ps_hpa"].chunk({"latitude": 2, "longitude": 5}),
        )
    assert spy.tasks_executed == 0
    assert got_t_eager.attrs["units"] == "K"
    assert got_t_lazy.attrs["units"] == "K"
    np.testing.assert_allclose(
        got_t_eager.values, ref_t.values, rtol=1e-11, atol=1e-12, equal_nan=True
    )
    np.testing.assert_allclose(
        got_t_lazy.data.compute(), ref_t.values, rtol=1e-11, atol=1e-12, equal_nan=True
    )

    # remap_model_levels_3d Dataset path with non-SI t, q, sp, and orographies
    ds_si = xr.Dataset(
        {
            "t": st["t_si"],
            "u": st["u_si"],
            "v": st["v_si"],
            "q": st["q_si"],
            "sp": st["ps_si"],
            "z": st["z_src_si"],
        }
    )
    ds_cf = xr.Dataset(
        {
            "t": non_si["t_c"],
            "u": st["u_si"],
            "v": st["v_si"],
            "q": non_si["q_gkg"],
            "sp": non_si["ps_hpa"],
            "z": non_si["z_src_kj"],
        }
    )
    remap_ref = remap_model_levels_3d(
        ds_si,
        target_hybrid_coefficients=(st["tgt_ak"], st["tgt_bk"]),
        target_orography=st["z_tgt_si"],
    )
    remap_cf = remap_model_levels_3d(
        ds_cf,
        target_hybrid_coefficients=(st["tgt_ak"], st["tgt_bk"]),
        target_orography=non_si["z_tgt_kj"],
    )
    assert remap_cf["t"].attrs["units"] == "K"
    assert remap_cf["q"].attrs["units"] == "kg kg-1"
    assert remap_cf["sp"].attrs["units"] == "Pa"
    assert remap_cf["z"].attrs["units"] == "m2 s-2"
    for var in ("t", "u", "v", "q", "sp", "z"):
        np.testing.assert_allclose(
            remap_cf[var].values,
            remap_ref[var].values,
            rtol=1e-11,
            atol=1e-12,
            equal_nan=True,
        )


# ---------------------------------------------------------------------------
# 2. is_dask_array exclusion of pint.Quantity + lazy Pint-Dask dispatch
# ---------------------------------------------------------------------------


def test_is_dask_array_excludes_pint_quantities_and_keeps_pint_lazy() -> None:
    da = pytest.importorskip("dask.array")
    pint = pytest.importorskip("pint")
    ureg = pint.UnitRegistry()

    raw_dask = da.from_array(np.ones((2, 3), dtype=np.float64), chunks=(1, 3))
    pint_dask = ureg.Quantity(raw_dask, "hPa")
    assert is_dask_array(raw_dask) is True
    assert is_dask_array(pint_dask) is False

    # Verify is_dask_array never eagerly imports pint in a fresh interpreter
    code = (
        "import sys, numpy as np, dask.array as da; "
        "from fullpos._xarray_compat import is_dask_array; "
        "assert not is_dask_array(np.zeros(3)); "
        "assert is_dask_array(da.zeros(3, chunks=2)); "
        "assert 'pint' not in sys.modules"
    )
    proc = subprocess.run(
        [sys.executable, "-B", "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


def test_diagnose_relative_humidity_pint_dask_pressure_lazy_and_accurate() -> None:
    da = pytest.importorskip("dask.array")
    pint = pytest.importorskip("pint")
    ureg = pint.UnitRegistry()
    st = _make_vertical_state(seed=201)

    p_pint_dask_hpa = ureg.Quantity(
        da.from_array(st["p3d_np"] / 100.0, chunks=(3, 2, 5)),
        "hPa",
    )
    rh_ref = fp.diagnose_relative_humidity(
        st["t_si"], st["q_si"], pressure=st["p3d_np"]
    )

    with _ComputeSpy() as spy:
        rh_got = fp.diagnose_relative_humidity(
            st["t_si"], st["q_si"], pressure=p_pint_dask_hpa
        )
    assert spy.tasks_executed == 0
    assert hasattr(rh_got.data, "magnitude")
    assert hasattr(rh_got.data, "units")
    assert is_dask_array(rh_got.data.magnitude)

    got_vals = rh_got.data.magnitude.compute()
    np.testing.assert_allclose(
        got_vals, rh_ref.values, rtol=1e-11, atol=1e-12, equal_nan=True
    )


def test_sibling_pint_dask_inputs_preserve_units_and_laziness() -> None:
    da = pytest.importorskip("dask.array")
    pint = pytest.importorskip("pint")
    ureg = pint.UnitRegistry()
    st = _make_vertical_state(seed=202)

    # 1. conservative remap with Pint-wrapped Dask surface pressure in hPa
    ps_pint_dask_hpa = ureg.Quantity(
        da.from_array(st["ps_np"] / 100.0, chunks=(2, 5)),
        "hPa",
    )
    ref_cons = fp.vertical_conservative_remap(
        st["q_si"],
        hybrid_coefficients=(st["ak"], st["bk"]),
        target_hybrid_coefficients=(st["tgt_ak"], st["tgt_bk"]),
        surface_pressure=st["ps_si"],
    )
    with _ComputeSpy() as spy:
        lazy_cons = fp.vertical_conservative_remap(
            st["q_si"].chunk({"hybrid": 3, "latitude": 2, "longitude": 5}),
            hybrid_coefficients=(st["ak"], st["bk"]),
            target_hybrid_coefficients=(st["tgt_ak"], st["tgt_bk"]),
            surface_pressure=ps_pint_dask_hpa,
        )
    assert spy.tasks_executed == 0
    assert is_dask_array(lazy_cons.data)
    np.testing.assert_allclose(
        lazy_cons.data.compute(),
        ref_cons.values,
        rtol=1e-11,
        atol=1e-12,
        equal_nan=True,
    )

    # 2. model_level APACHE with Pint-wrapped Dask orographies in kJ kg-1
    ds_si = xr.Dataset(
        {"t": st["t_si"], "u": st["u_si"], "v": st["v_si"], "q": st["q_si"]}
    )
    ref_ml = fp.vertical_interpolate(
        ds_si,
        target="model_level",
        surface_pressure=st["ps_si"],
        target_hybrid_coefficients=(st["tgt_ak"], st["tgt_bk"]),
        source_orography=st["z_src_si"],
        target_orography=st["z_tgt_si"],
    )
    oro1_pint_dask = ureg.Quantity(
        da.from_array(st["z_src_np"] / 1000.0, chunks=(2, 5)), "kJ / kg"
    )
    oro2_pint_dask = ureg.Quantity(
        da.from_array(st["z_tgt_np"] / 1000.0, chunks=(2, 5)), "kJ / kg"
    )
    with _ComputeSpy() as spy:
        lazy_ml = fp.vertical_interpolate(
            ds_si.chunk({"hybrid": 3, "latitude": 2, "longitude": 5}),
            target="model_level",
            surface_pressure=st["ps_si"].chunk({"latitude": 2, "longitude": 5}),
            target_hybrid_coefficients=(st["tgt_ak"], st["tgt_bk"]),
            source_orography=oro1_pint_dask,
            target_orography=oro2_pint_dask,
        )
    assert spy.tasks_executed == 0
    assert is_dask_array(lazy_ml["t"].data)
    np.testing.assert_allclose(
        lazy_ml["t"].data.compute(),
        ref_ml["t"].values,
        rtol=1e-11,
        atol=1e-12,
        equal_nan=True,
    )

    # 3. _physics/pbl diagnose_tofd with Pint-wrapped Dask sigflt (3-D sliced to 2-D)
    from fullpos.physics import diagnose_tofd

    geom_np = np.linspace(120000.0, 2000.0, st["t_np"].shape[0])[
        :, None, None
    ] * np.ones((1, 4, 5))
    sigflt_np = np.full(st["t_np"].shape, 50.0, dtype=np.float64)
    u_da = xr.DataArray(st["u_np"], dims=("level", "y", "x"), attrs={"units": "m s-1"})
    v_da = xr.DataArray(st["v_np"], dims=("level", "y", "x"), attrs={"units": "m s-1"})
    geom_da = xr.DataArray(geom_np, dims=("level", "y", "x"), attrs={"units": "m2 s-2"})
    sigflt_ref = diagnose_tofd(u_da, v_da, geom_da, sigflt_np[0])
    sigflt_pint_dask = ureg.Quantity(
        da.from_array(sigflt_np / 1000.0, chunks=(3, 2, 5)), "km"
    )
    with _ComputeSpy() as spy:
        tofd_lazy = diagnose_tofd(
            u_da.chunk({"level": 3, "y": 2, "x": 5}),
            v_da.chunk({"level": 3, "y": 2, "x": 5}),
            geom_da.chunk({"level": 3, "y": 2, "x": 5}),
            sigflt_pint_dask,
        )
    assert spy.tasks_executed == 0
    assert hasattr(tofd_lazy.data, "magnitude")
    assert is_dask_array(tofd_lazy.data.magnitude)
    np.testing.assert_allclose(
        tofd_lazy.data.magnitude.compute(),
        sigflt_ref.values,
        rtol=1e-11,
        atol=1e-12,
        equal_nan=True,
    )


# ---------------------------------------------------------------------------
# 3. Unknown (nan) Dask chunks across vertical dispatchers & _align_lazy_inputs
# ---------------------------------------------------------------------------


def _make_unknown_chunk_state(st: dict[str, Any]) -> dict[str, xr.DataArray]:
    import dask.array as da

    nlev = st["t_np"].shape[0]
    mask_y = da.from_array(np.array([True, True, True, True]), chunks=2)
    h_coord = {"hybrid": np.arange(1, nlev + 1)}
    pv_attrs = {"GRIB_pv": st["pv_coeff"]}

    def _unk3d(arr: np.ndarray, name: str, extra: dict[str, Any]) -> xr.DataArray:
        d = da.from_array(arr, chunks=(2, 2, 5))[:, mask_y, :]
        return xr.DataArray(
            d, dims=("hybrid", "y", "x"), coords=h_coord, name=name, attrs=extra
        )

    def _unk2d(arr: np.ndarray, name: str, extra: dict[str, Any]) -> xr.DataArray:
        d = da.from_array(arr, chunks=(2, 5))[mask_y, :]
        return xr.DataArray(d, dims=("y", "x"), name=name, attrs=extra)

    return {
        "t": _unk3d(st["t_np"], "t", {**pv_attrs, "units": "K"}),
        "q": _unk3d(st["q_np"], "q", {**pv_attrs, "units": "kg kg-1"}),
        "u": _unk3d(st["u_np"], "u", {**pv_attrs, "units": "m s-1"}),
        "v": _unk3d(st["v_np"], "v", {**pv_attrs, "units": "m s-1"}),
        "pv": _unk3d(st["pv_np"], "pv", {**pv_attrs, "units": "K m2 kg-1 s-1"}),
        "p3d": _unk3d(st["p3d_np"], "p", {"units": "Pa"}),
        "sp": _unk2d(st["ps_np"], "sp", {"units": "Pa"}),
        "z_src": _unk2d(st["z_src_np"], "z", {"units": "m2 s-2"}),
        "z_tgt": _unk2d(st["z_tgt_np"], "z", {"units": "m2 s-2"}),
        "corio": _unk2d(st["corio_np"], "coriolis", {"units": "s-1"}),
    }


def test_unknown_chunk_vertical_diagnostics_and_interpolation_parity() -> None:
    pytest.importorskip("dask.array")
    st = _make_vertical_state(seed=301)
    unk = _make_unknown_chunk_state(st)
    assert np.isnan(unk["t"].shape[1])

    # Eager references with matching dim names ("hybrid", "y", "x")
    nlev = st["t_np"].shape[0]
    h_coord = {"hybrid": np.arange(1, nlev + 1)}
    pv_attrs = {"GRIB_pv": st["pv_coeff"]}
    t_e = xr.DataArray(
        st["t_np"],
        dims=("hybrid", "y", "x"),
        coords=h_coord,
        name="t",
        attrs={**pv_attrs, "units": "K"},
    )
    q_e = xr.DataArray(
        st["q_np"],
        dims=("hybrid", "y", "x"),
        coords=h_coord,
        name="q",
        attrs={**pv_attrs, "units": "kg kg-1"},
    )
    u_e = xr.DataArray(
        st["u_np"],
        dims=("hybrid", "y", "x"),
        coords=h_coord,
        name="u",
        attrs={**pv_attrs, "units": "m s-1"},
    )
    v_e = xr.DataArray(
        st["v_np"],
        dims=("hybrid", "y", "x"),
        coords=h_coord,
        name="v",
        attrs={**pv_attrs, "units": "m s-1"},
    )
    pv_e = xr.DataArray(
        st["pv_np"],
        dims=("hybrid", "y", "x"),
        coords=h_coord,
        name="pv",
        attrs={**pv_attrs, "units": "K m2 kg-1 s-1"},
    )
    p3d_e = xr.DataArray(
        st["p3d_np"],
        dims=("hybrid", "y", "x"),
        coords=h_coord,
        name="p",
        attrs={"units": "Pa"},
    )
    sp_e = xr.DataArray(st["ps_np"], dims=("y", "x"), name="sp", attrs={"units": "Pa"})
    z_src_e = xr.DataArray(
        st["z_src_np"], dims=("y", "x"), name="z", attrs={"units": "m2 s-2"}
    )
    z_tgt_e = xr.DataArray(
        st["z_tgt_np"], dims=("y", "x"), name="z", attrs={"units": "m2 s-2"}
    )
    corio_e = xr.DataArray(
        st["corio_np"], dims=("y", "x"), name="coriolis", attrs={"units": "s-1"}
    )

    # 1. diagnose_relative_humidity (DataArray pressure and raw Dask pressure)
    rh_ref = fp.diagnose_relative_humidity(t_e, q_e, pressure=p3d_e)
    with _ComputeSpy() as spy:
        rh_unk_da = fp.diagnose_relative_humidity(
            unk["t"], unk["q"], pressure=unk["p3d"]
        )
        rh_unk_raw = fp.diagnose_relative_humidity(
            unk["t"], unk["q"], pressure=unk["p3d"].data
        )
    assert spy.tasks_executed == 0
    assert is_dask_array(rh_unk_da.data) and is_dask_array(rh_unk_raw.data)
    np.testing.assert_allclose(
        rh_unk_da.data.compute(), rh_ref.values, rtol=1e-11, atol=1e-12, equal_nan=True
    )
    np.testing.assert_allclose(
        rh_unk_raw.data.compute(), rh_ref.values, rtol=1e-11, atol=1e-12, equal_nan=True
    )

    # 2. diagnose_geopotential
    gh_ref = fp.diagnose_geopotential(
        t_e,
        levels=[50000.0, 85000.0],
        surface_pressure=sp_e,
        orography_geopotential=z_src_e,
        specific_humidity=q_e,
    )
    with _ComputeSpy() as spy:
        gh_unk = fp.diagnose_geopotential(
            unk["t"],
            levels=[50000.0, 85000.0],
            surface_pressure=unk["sp"],
            orography_geopotential=unk["z_src"],
            specific_humidity=unk["q"],
        )
    assert spy.tasks_executed == 0
    assert is_dask_array(gh_unk.data)
    np.testing.assert_allclose(
        gh_unk.data.compute(), gh_ref.values, rtol=1e-11, atol=1e-12, equal_nan=True
    )

    # 3. diagnose_srh (default fpstrmm and explicit scalar storm motion)
    srh_ref = fp.diagnose_srh(
        u_e, v_e, orography_geopotential=z_src_e, temperature=t_e, surface_pressure=sp_e
    )
    srh_exp_ref = fp.diagnose_srh(
        u_e,
        v_e,
        orography_geopotential=z_src_e,
        temperature=t_e,
        surface_pressure=sp_e,
        storm_u=4.0,
        storm_v=1.5,
    )
    with _ComputeSpy() as spy:
        srh_unk = fp.diagnose_srh(
            unk["u"],
            unk["v"],
            orography_geopotential=unk["z_src"],
            temperature=unk["t"],
            surface_pressure=unk["sp"],
        )
        srh_exp_unk = fp.diagnose_srh(
            unk["u"],
            unk["v"],
            orography_geopotential=unk["z_src"],
            temperature=unk["t"],
            surface_pressure=unk["sp"],
            storm_u=4.0,
            storm_v=1.5,
        )
    assert spy.tasks_executed == 0
    for key in ("srh", "storm_u", "storm_v"):
        assert is_dask_array(srh_unk[key].data)
        assert is_dask_array(srh_exp_unk[key].data)
        np.testing.assert_allclose(
            srh_unk[key].data.compute(),
            srh_ref[key].values,
            rtol=1e-11,
            atol=1e-12,
            equal_nan=True,
        )
        np.testing.assert_allclose(
            srh_exp_unk[key].data.compute(),
            srh_exp_ref[key].values,
            rtol=1e-11,
            atol=1e-12,
            equal_nan=True,
        )

    # 4. vertical_interpolate across all targets
    cases = [
        (
            "pressure",
            {"levels": [50000.0, 85000.0]},
            {},
        ),
        (
            "height_above_sea",
            {
                "levels": [1500.0, 3000.0],
                "temperature": t_e,
                "specific_humidity": q_e,
                "orography_geopotential": z_src_e,
            },
            {
                "levels": [1500.0, 3000.0],
                "temperature": unk["t"],
                "specific_humidity": unk["q"],
                "orography_geopotential": unk["z_src"],
            },
        ),
        (
            "height_above_orography",
            {
                "levels": [500.0, 1500.0],
                "temperature": t_e,
                "specific_humidity": q_e,
                "orography_geopotential": z_src_e,
            },
            {
                "levels": [500.0, 1500.0],
                "temperature": unk["t"],
                "specific_humidity": unk["q"],
                "orography_geopotential": unk["z_src"],
            },
        ),
        (
            "flight_level",
            {
                "levels": [50.0, 150.0],
                "temperature": t_e,
                "orography_geopotential": z_src_e,
            },
            {
                "levels": [50.0, 150.0],
                "temperature": unk["t"],
                "orography_geopotential": unk["z_src"],
            },
        ),
        (
            "potential_temperature",
            {"levels": [300.0, 320.0], "temperature": t_e, "specific_humidity": q_e},
            {
                "levels": [300.0, 320.0],
                "temperature": unk["t"],
                "specific_humidity": unk["q"],
            },
        ),
        (
            "temperature",
            {"levels": [240.0, 265.0], "temperature": t_e},
            {"levels": [240.0, 265.0], "temperature": unk["t"]},
        ),
        (
            "potential_vorticity",
            {
                "levels": [1.5e-6, 2.0e-6],
                "potential_vorticity": pv_e,
                "coriolis": corio_e,
            },
            {
                "levels": [1.5e-6, 2.0e-6],
                "potential_vorticity": unk["pv"],
                "coriolis": unk["corio"],
            },
        ),
        (
            "model_level",
            {"target_hybrid_coefficients": (st["tgt_ak"], st["tgt_bk"])},
            {"target_hybrid_coefficients": (st["tgt_ak"], st["tgt_bk"])},
        ),
    ]
    for target, e_kw, u_kw in cases:
        eff_u_kw = e_kw if not u_kw else u_kw
        ref_v = fp.vertical_interpolate(
            u_e, target=target, surface_pressure=sp_e, **e_kw
        )
        with _ComputeSpy() as spy:
            unk_v = fp.vertical_interpolate(
                unk["u"], target=target, surface_pressure=unk["sp"], **eff_u_kw
            )
        assert spy.tasks_executed == 0, target
        assert is_dask_array(unk_v.data), target
        np.testing.assert_allclose(
            unk_v.data.compute(),
            ref_v.values,
            rtol=1e-11,
            atol=1e-12,
            equal_nan=True,
            err_msg=f"target={target}",
        )

    # 5. Coupled APACHE pressure and model_level Dataset paths with unknown chunks
    from fullpos._vertical._stream_dispatch import construct_dataset_nan_safe

    ds_e = xr.Dataset({"t": t_e, "u": u_e, "v": v_e, "q": q_e})
    ds_unk = construct_dataset_nan_safe(
        xr,
        {"t": unk["t"], "u": unk["u"], "v": unk["v"], "q": unk["q"]},
    )
    ap_p_ref = fp.vertical_interpolate(
        ds_e,
        target="pressure",
        levels=[50000.0, 85000.0],
        surface_pressure=sp_e,
        source_orography=z_src_e,
        target_orography=z_tgt_e,
    )
    ap_ml_ref = fp.vertical_interpolate(
        ds_e,
        target="model_level",
        target_hybrid_coefficients=(st["tgt_ak"], st["tgt_bk"]),
        surface_pressure=sp_e,
        source_orography=z_src_e,
        target_orography=z_tgt_e,
    )
    with _ComputeSpy() as spy:
        ap_p_unk = fp.vertical_interpolate(
            ds_unk,
            target="pressure",
            levels=[50000.0, 85000.0],
            surface_pressure=unk["sp"],
            source_orography=unk["z_src"],
            target_orography=unk["z_tgt"],
        )
        ap_ml_unk = fp.vertical_interpolate(
            ds_unk,
            target="model_level",
            target_hybrid_coefficients=(st["tgt_ak"], st["tgt_bk"]),
            surface_pressure=unk["sp"],
            source_orography=unk["z_src"],
            target_orography=unk["z_tgt"],
        )
    assert spy.tasks_executed == 0
    for var in ("t", "u", "v", "q"):
        assert is_dask_array(ap_p_unk[var].data)
        assert is_dask_array(ap_ml_unk[var].data)
        np.testing.assert_allclose(
            ap_p_unk[var].data.compute(),
            ap_p_ref[var].values,
            rtol=1e-11,
            atol=1e-12,
            equal_nan=True,
        )
        np.testing.assert_allclose(
            ap_ml_unk[var].data.compute(),
            ap_ml_ref[var].values,
            rtol=1e-11,
            atol=1e-12,
            equal_nan=True,
        )


def test_align_lazy_inputs_unknown_chunks_errors_and_scalar_support() -> None:
    da = pytest.importorskip("dask.array")
    st = _make_vertical_state(seed=302)
    unk = _make_unknown_chunk_state(st)

    # 1. Mismatched unknown-chunk Dask auxiliary raises actionable FullposDimensionError
    mask_single_chunk = da.from_array(np.array([True, True, True, True]), chunks=4)
    sp_mismatch = xr.DataArray(
        da.from_array(st["ps_np"], chunks=(4, 5))[mask_single_chunk, :],
        dims=("y", "x"),
    )
    with pytest.raises(FullposDimensionError, match=r"compute_chunk_sizes\(\)"):
        _align_lazy_inputs(unk["t"], 0, [(sp_mismatch, False)])

    # 2. Eager non-scalar auxiliary against unknown-chunk Dask primary raises FullposDimensionError
    sp_eager = xr.DataArray(st["ps_np"], dims=("y", "x"))
    with pytest.raises(FullposDimensionError, match=r"compute_chunk_sizes\(\)"):
        _align_lazy_inputs(unk["t"], 0, [(sp_eager, False)])

    # 3. 0-D scalar eager auxiliary aligns cleanly via lazy broadcast without error
    scalar_orog = xr.DataArray(np.asarray(1200.0, dtype=np.float64))
    with _ComputeSpy() as spy:
        primary, aligned_aux, non_v_chunks = _align_lazy_inputs(
            unk["t"], 0, [(scalar_orog, False)]
        )
    assert spy.tasks_executed == 0
    assert is_dask_array(primary)
    assert is_dask_array(aligned_aux[0])
    assert len(non_v_chunks) == 2
    computed = aligned_aux[0].compute()
    assert computed.shape == (1, 4, 5)
    np.testing.assert_allclose(computed, 1200.0, rtol=0.0, atol=0.0)


def test_unknown_chunk_eager_streaming_apis_raise_actionable_dimension_error() -> None:
    pytest.importorskip("dask.array")
    st = _make_vertical_state(seed=303)
    unk = _make_unknown_chunk_state(st)
    hc = (st["ak"], st["bk"])
    pattern = r"compute_chunk_sizes\(\)"

    with pytest.raises(FullposDimensionError, match=pattern):
        fp.column_integral(unk["t"], hybrid_coefficients=hc, surface_pressure=unk["sp"])
    with pytest.raises(FullposDimensionError, match=pattern):
        fp.column_integral(
            unk["t"],
            hybrid_coefficients=hc,
            surface_pressure=unk["sp"],
            auto_stream=False,
        )
    with pytest.raises(FullposDimensionError, match=pattern):
        fp.diagnose_tcwv(unk["q"], hybrid_coefficients=hc, surface_pressure=unk["sp"])
    with pytest.raises(FullposDimensionError, match=pattern):
        fp.diagnose_ivt(
            unk["q"],
            unk["u"],
            unk["v"],
            hybrid_coefficients=hc,
            surface_pressure=unk["sp"],
        )
    with pytest.raises(FullposDimensionError, match=pattern):
        fp.diagnose_column_energy(
            unk["t"],
            specific_humidity=unk["q"],
            hybrid_coefficients=hc,
            surface_pressure=unk["sp"],
        )
    with pytest.raises(FullposDimensionError, match=pattern):
        fp.column_cumsum(unk["t"], hybrid_coefficients=hc, surface_pressure=unk["sp"])
    with pytest.raises(FullposDimensionError, match=pattern):
        fp.diagnose_cape_cin(
            unk["t"], unk["q"], hybrid_coefficients=hc, surface_pressure=unk["sp"]
        )
    with pytest.raises(FullposDimensionError, match=pattern):
        fp.diagnose_wet_bulb_potential_temperature(
            unk["t"], unk["q"], pressure=unk["p3d"]
        )
    with pytest.raises(FullposDimensionError, match=pattern):
        fp.diagnose_tropopause(unk["t"], pressure=unk["p3d"])
    with pytest.raises(FullposDimensionError, match=pattern):
        fp.diagnose_tropopause(
            unk["t"],
            hybrid_coefficients=hc,
            surface_pressure=unk["sp"],
            auto_stream=False,
        )
    with pytest.raises(FullposDimensionError, match=pattern):
        fp.diagnose_tropopause(
            unk["t"], hybrid_coefficients=hc, surface_pressure=unk["sp"]
        )
    with pytest.raises(FullposDimensionError, match=pattern):
        fp.diagnose_msl(
            unk["sp"],
            orography_geopotential=unk["z_src"],
            temperature=unk["t"],
            hybrid_coefficients=hc,
        )


def test_conservative_remap_pint_dask_values_and_pressure_lazy_parity() -> None:
    da = pytest.importorskip("dask.array")
    pint = pytest.importorskip("pint")
    ureg = pint.UnitRegistry()
    st = _make_vertical_state(seed=304)

    t_dask = da.from_array(st["t_np"], chunks=(6, 2, 5))
    ps_dask_hpa = da.from_array(st["ps_np"] / 100.0, chunks=(2, 5))
    t_pint_dask = ureg.Quantity(t_dask, "K")
    ps_pint_dask = ureg.Quantity(ps_dask_hpa, "hPa")
    assert has_lazy_input(t_pint_dask) is True

    ref_raw = fp.vertical_conservative_remap(
        st["t_np"],
        hybrid_coefficients=(st["ak"], st["bk"]),
        target_hybrid_coefficients=(st["tgt_ak"], st["tgt_bk"]),
        surface_pressure=st["ps_np"],
        axis=0,
    )
    with warnings.catch_warnings(record=True) as caught, _ComputeSpy() as spy:
        warnings.simplefilter("always")
        got_raw = fp.vertical_conservative_remap(
            t_pint_dask,
            hybrid_coefficients=(st["ak"], st["bk"]),
            target_hybrid_coefficients=(st["tgt_ak"], st["tgt_bk"]),
            surface_pressure=ps_pint_dask,
            axis=0,
        )
    assert spy.tasks_executed == 0
    assert not any("UnitStrippedWarning" in w.category.__name__ for w in caught)
    assert hasattr(got_raw, "magnitude") and hasattr(got_raw, "units")
    assert is_dask_array(got_raw.magnitude)
    assert str(got_raw.units) == "kelvin"
    np.testing.assert_allclose(
        got_raw.magnitude.compute(), ref_raw, rtol=1e-11, atol=1e-12, equal_nan=True
    )

    # DataArray wrapping a Pint-Dask array + Pint-Dask surface pressure
    t_da_pint_dask = xr.DataArray(t_pint_dask, dims=("hybrid", "latitude", "longitude"))
    ref_da = fp.vertical_conservative_remap(
        st["t_si"],
        hybrid_coefficients=(st["ak"], st["bk"]),
        target_hybrid_coefficients=(st["tgt_ak"], st["tgt_bk"]),
        surface_pressure=st["ps_si"],
    )
    with warnings.catch_warnings(record=True) as caught_da, _ComputeSpy() as spy_da:
        warnings.simplefilter("always")
        got_da = fp.vertical_conservative_remap(
            t_da_pint_dask,
            hybrid_coefficients=(st["ak"], st["bk"]),
            target_hybrid_coefficients=(st["tgt_ak"], st["tgt_bk"]),
            surface_pressure=ps_pint_dask,
        )
    assert spy_da.tasks_executed == 0
    assert not any("UnitStrippedWarning" in w.category.__name__ for w in caught_da)
    assert hasattr(got_da.data, "magnitude") and is_dask_array(got_da.data.magnitude)
    np.testing.assert_allclose(
        got_da.data.magnitude.compute(),
        ref_da.values,
        rtol=1e-11,
        atol=1e-12,
        equal_nan=True,
    )


def test_column_integral_family_raw_pint_surface_pressure_and_bounds_parity() -> None:
    da = pytest.importorskip("dask.array")
    pint = pytest.importorskip("pint")
    ureg = pint.UnitRegistry()

    nlev, nlat, nlon = 6, 4, 5
    ak = np.zeros(nlev + 1, dtype=np.float64)
    bk = np.linspace(0.0, 1.0, nlev + 1, dtype=np.float64)
    hc = (ak, bk)
    ps_pa = np.full((nlat, nlon), 101325.0, dtype=np.float64)
    ps_pint_np = ureg.Quantity(ps_pa / 100.0, "hPa")
    ps_pint_dask = ureg.Quantity(da.from_array(ps_pa / 100.0, chunks=(2, 5)), "hPa")
    p_top_pa = 50000.0
    p_bot_pa = 90000.0
    p_top_pint = ureg.Quantity(500.0, "hPa")
    p_bot_pint = ureg.Quantity(900.0, "hPa")

    ones_np = np.ones((nlev, nlat, nlon), dtype=np.float64)
    q_np = np.full((nlev, nlat, nlon), 5e-3, dtype=np.float64)
    u_np = np.full((nlev, nlat, nlon), 10.0, dtype=np.float64)
    v_np = np.zeros((nlev, nlat, nlon), dtype=np.float64)
    t_np = np.linspace(230.0, 290.0, nlev, dtype=np.float64)[:, None, None] * np.ones(
        (1, nlat, nlon)
    )
    orog_np = np.full((nlat, nlon), 1500.0, dtype=np.float64)
    orog_pint_kj = ureg.Quantity(orog_np / 1000.0, "kJ / kg")

    dims_h = ("hybrid", "latitude", "longitude")
    ones_da = xr.DataArray(ones_np, dims=dims_h)
    q_da = xr.DataArray(q_np, dims=dims_h, attrs={"units": "kg kg-1"})
    u_da = xr.DataArray(u_np, dims=dims_h, attrs={"units": "m s-1"})
    v_da = xr.DataArray(v_np, dims=dims_h, attrs={"units": "m s-1"})
    t_da = xr.DataArray(t_np, dims=dims_h, attrs={"units": "K"})

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")

        # 1. column_integral (full + bounded p_top/p_bottom + streaming + Pint-Dask ps)
        ci_ref = fp.column_integral(
            ones_np, hybrid_coefficients=hc, surface_pressure=ps_pa, axis=0
        )
        ci_raw_np = fp.column_integral(
            ones_np, hybrid_coefficients=hc, surface_pressure=ps_pint_np, axis=0
        )
        ci_raw_dask = fp.column_integral(
            ones_np, hybrid_coefficients=hc, surface_pressure=ps_pint_dask, axis=0
        )
        ci_raw_stream = fp.column_integral(
            ones_np,
            hybrid_coefficients=hc,
            surface_pressure=ps_pint_np,
            axis=0,
            auto_stream=True,
        )
        ci_da_np = fp.column_integral(
            ones_da, hybrid_coefficients=hc, surface_pressure=ps_pint_np
        )
        ci_da_dask = fp.column_integral(
            ones_da, hybrid_coefficients=hc, surface_pressure=ps_pint_dask
        )
        for got in (
            ci_raw_np,
            ci_raw_dask,
            ci_raw_stream,
            ci_da_np.values,
            ci_da_dask.values,
        ):
            np.testing.assert_allclose(got, ci_ref, rtol=1e-11, atol=1e-12)

        ci_bnd_ref = fp.column_integral(
            ones_np,
            hybrid_coefficients=hc,
            surface_pressure=ps_pa,
            p_top=p_top_pa,
            p_bottom=p_bot_pa,
            axis=0,
        )
        ci_bnd_raw = fp.column_integral(
            ones_np,
            hybrid_coefficients=hc,
            surface_pressure=ps_pint_np,
            p_top=p_top_pint,
            p_bottom=p_bot_pint,
            axis=0,
        )
        ci_bnd_da = fp.column_integral(
            ones_da,
            hybrid_coefficients=hc,
            surface_pressure=ps_pint_np,
            p_top=p_top_pint,
            p_bottom=p_bot_pint,
        )
        np.testing.assert_allclose(ci_bnd_raw, ci_bnd_ref, rtol=1e-11, atol=1e-12)
        np.testing.assert_allclose(ci_bnd_da.values, ci_bnd_ref, rtol=1e-11, atol=1e-12)

        # 2. column_cumsum (raw + streaming + DataArray + Pint p_top)
        cs_ref = fp.column_cumsum(
            ones_np,
            hybrid_coefficients=hc,
            surface_pressure=ps_pa,
            p_top=p_top_pa,
            axis=0,
        )
        cs_raw = fp.column_cumsum(
            ones_np,
            hybrid_coefficients=hc,
            surface_pressure=ps_pint_np,
            p_top=p_top_pint,
            axis=0,
        )
        cs_stream = fp.column_cumsum(
            ones_np,
            hybrid_coefficients=hc,
            surface_pressure=ps_pint_np,
            p_top=p_top_pint,
            axis=0,
            auto_stream=True,
        )
        cs_da = fp.column_cumsum(
            ones_da,
            hybrid_coefficients=hc,
            surface_pressure=ps_pint_np,
            p_top=p_top_pint,
        )
        for got in (cs_raw, cs_stream, cs_da.values):
            np.testing.assert_allclose(got, cs_ref, rtol=1e-11, atol=1e-12)

        # 3. diagnose_tcwv (raw + DataArray)
        tcwv_ref = fp.diagnose_tcwv(
            q_np, hybrid_coefficients=hc, surface_pressure=ps_pa, axis=0
        )
        tcwv_raw = fp.diagnose_tcwv(
            q_np, hybrid_coefficients=hc, surface_pressure=ps_pint_np, axis=0
        )
        tcwv_da = fp.diagnose_tcwv(
            q_da, hybrid_coefficients=hc, surface_pressure=ps_pint_np
        )
        np.testing.assert_allclose(tcwv_raw, tcwv_ref, rtol=1e-11, atol=1e-12)
        np.testing.assert_allclose(tcwv_da.values, tcwv_ref, rtol=1e-11, atol=1e-12)

        # 4. diagnose_ivt (raw + DataArray)
        ivt_ref = fp.diagnose_ivt(
            q_np, u_np, v_np, hybrid_coefficients=hc, surface_pressure=ps_pa, axis=0
        )
        ivt_raw = fp.diagnose_ivt(
            q_np,
            u_np,
            v_np,
            hybrid_coefficients=hc,
            surface_pressure=ps_pint_np,
            axis=0,
        )
        ivt_da = fp.diagnose_ivt(
            q_da, u_da, v_da, hybrid_coefficients=hc, surface_pressure=ps_pint_np
        )
        np.testing.assert_allclose(ivt_raw[2], ivt_ref[2], rtol=1e-11, atol=1e-12)
        np.testing.assert_allclose(
            ivt_da["ivt"].values, ivt_ref[2], rtol=1e-11, atol=1e-12
        )

        # 5. diagnose_column_energy (raw + DataArray + Pint orography)
        ce_ref = fp.diagnose_column_energy(
            t_np,
            specific_humidity=q_np,
            orography_geopotential=orog_np,
            hybrid_coefficients=hc,
            surface_pressure=ps_pa,
            axis=0,
        )
        ce_raw = fp.diagnose_column_energy(
            t_np,
            specific_humidity=q_np,
            orography_geopotential=orog_pint_kj,
            hybrid_coefficients=hc,
            surface_pressure=ps_pint_np,
            axis=0,
        )
        ce_da = fp.diagnose_column_energy(
            t_da,
            specific_humidity=q_da,
            orography_geopotential=orog_pint_kj,
            hybrid_coefficients=hc,
            surface_pressure=ps_pint_np,
        )
        np.testing.assert_allclose(ce_raw[0], ce_ref[0], rtol=1e-11, atol=1e-12)
        np.testing.assert_allclose(
            ce_da["dse"].values, ce_ref[0], rtol=1e-11, atol=1e-12
        )

    assert not any("UnitStrippedWarning" in w.category.__name__ for w in caught)


def test_pint_dask_dataarray_vertical_interpolate_stays_lazy_all_targets() -> None:
    da = pytest.importorskip("dask.array")
    pint = pytest.importorskip("pint")
    ureg = pint.UnitRegistry()
    st = _make_vertical_state(seed=305)

    u_pd = xr.DataArray(
        ureg.Quantity(da.from_array(st["u_np"], chunks=(6, 2, 5)), "m/s"),
        dims=st["u_si"].dims,
        coords=st["u_si"].coords,
        name="u",
        attrs={"GRIB_pv": st["pv_coeff"]},
    )
    v_pd = xr.DataArray(
        ureg.Quantity(da.from_array(st["v_np"], chunks=(6, 2, 5)), "m/s"),
        dims=st["v_si"].dims,
        coords=st["v_si"].coords,
        name="v",
        attrs={"GRIB_pv": st["pv_coeff"]},
    )
    sp_d = st["ps_si"].chunk({"latitude": 2, "longitude": 5})
    t_d = st["t_si"].chunk({"hybrid": 6, "latitude": 2, "longitude": 5})
    q_d = st["q_si"].chunk({"hybrid": 6, "latitude": 2, "longitude": 5})
    z_d = st["z_src_si"].chunk({"latitude": 2, "longitude": 5})
    pv_d = st["pv_si"].chunk({"hybrid": 6, "latitude": 2, "longitude": 5})
    corio_d = st["corio_si"].chunk({"latitude": 2, "longitude": 5})

    cases = [
        ("pressure", {"levels": [50000.0, 85000.0]}, {}),
        (
            "height_above_orography",
            {
                "levels": [500.0, 1500.0],
                "temperature": st["t_si"],
                "specific_humidity": st["q_si"],
                "orography_geopotential": st["z_src_si"],
            },
            {
                "levels": [500.0, 1500.0],
                "temperature": t_d,
                "specific_humidity": q_d,
                "orography_geopotential": z_d,
            },
        ),
        (
            "height_above_sea",
            {
                "levels": [1500.0, 3000.0],
                "temperature": st["t_si"],
                "specific_humidity": st["q_si"],
                "orography_geopotential": st["z_src_si"],
            },
            {
                "levels": [1500.0, 3000.0],
                "temperature": t_d,
                "specific_humidity": q_d,
                "orography_geopotential": z_d,
            },
        ),
        (
            "potential_temperature",
            {
                "levels": [300.0, 320.0],
                "temperature": st["t_si"],
                "specific_humidity": st["q_si"],
            },
            {"levels": [300.0, 320.0], "temperature": t_d, "specific_humidity": q_d},
        ),
        (
            "temperature",
            {"levels": [240.0, 265.0], "temperature": st["t_si"]},
            {"levels": [240.0, 265.0], "temperature": t_d},
        ),
        (
            "potential_vorticity",
            {
                "levels": [1.5e-6, 2.0e-6],
                "potential_vorticity": st["pv_si"],
                "coriolis": st["corio_si"],
            },
            {
                "levels": [1.5e-6, 2.0e-6],
                "potential_vorticity": pv_d,
                "coriolis": corio_d,
            },
        ),
        (
            "model_level",
            {"target_hybrid_coefficients": (st["tgt_ak"], st["tgt_bk"])},
            {"target_hybrid_coefficients": (st["tgt_ak"], st["tgt_bk"])},
        ),
    ]

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        for target, e_kw, d_kw in cases:
            eff_d_kw = e_kw if not d_kw else d_kw
            ref = fp.vertical_interpolate(
                st["u_si"], target=target, surface_pressure=st["ps_si"], **e_kw
            )
            with _ComputeSpy() as spy:
                got = fp.vertical_interpolate(
                    u_pd, target=target, surface_pressure=sp_d, **eff_d_kw
                )
            assert spy.tasks_executed == 0, target
            assert is_dask_array(got.data), target
            np.testing.assert_allclose(
                got.data.compute(), ref.values, rtol=1e-11, atol=1e-12, equal_nan=True
            )

        # Wind-pair Dataset(u_pd, v_pd) on pressure target
        ds_ref = fp.vertical_interpolate(
            xr.Dataset({"u": st["u_si"], "v": st["v_si"]}),
            target="pressure",
            levels=[50000.0, 85000.0],
            surface_pressure=st["ps_si"],
        )
        with _ComputeSpy() as spy_wp:
            ds_got = fp.vertical_interpolate(
                xr.Dataset({"u": u_pd, "v": v_pd}),
                target="pressure",
                levels=[50000.0, 85000.0],
                surface_pressure=sp_d,
            )
        assert spy_wp.tasks_executed == 0
        for name in ("u", "v"):
            assert is_dask_array(ds_got[name].data)
            np.testing.assert_allclose(
                ds_got[name].data.compute(),
                ds_ref[name].values,
                rtol=1e-11,
                atol=1e-12,
                equal_nan=True,
            )

    assert not any("UnitStrippedWarning" in w.category.__name__ for w in caught)


def test_pint_target_levels_conversion_across_vertical_targets_and_conservative() -> (
    None
):
    pint = pytest.importorskip("pint")
    ureg = pint.UnitRegistry()
    st = _make_vertical_state(seed=306)
    hc = (st["ak"], st["bk"])

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")

        # 1. vertical_conservative_remap DataArray and Dataset target_levels in hPa
        cons_da_ref = fp.vertical_conservative_remap(
            st["t_si"],
            hybrid_coefficients=hc,
            surface_pressure=st["ps_si"],
            target_levels=[30000.0, 50000.0, 85000.0],
        )
        cons_da_got = fp.vertical_conservative_remap(
            st["t_si"],
            hybrid_coefficients=hc,
            surface_pressure=st["ps_si"],
            target_levels=ureg.Quantity([300.0, 500.0, 850.0], "hPa"),
        )
        np.testing.assert_allclose(
            cons_da_got.values,
            cons_da_ref.values,
            rtol=1e-11,
            atol=1e-12,
            equal_nan=True,
        )

        ds_t = xr.Dataset({"t": st["t_si"], "q": st["q_si"]})
        cons_ds_ref = fp.vertical_conservative_remap(
            ds_t,
            hybrid_coefficients=hc,
            surface_pressure=st["ps_si"],
            target_levels=[30000.0, 50000.0, 85000.0],
        )
        cons_ds_got = fp.vertical_conservative_remap(
            ds_t,
            hybrid_coefficients=hc,
            surface_pressure=st["ps_si"],
            target_levels=ureg.Quantity([300.0, 500.0, 850.0], "hPa"),
        )
        for var in ("t", "q"):
            np.testing.assert_allclose(
                cons_ds_got[var].values,
                cons_ds_ref[var].values,
                rtol=1e-11,
                atol=1e-12,
                equal_nan=True,
            )

        # 2. height_above_orography and height_above_sea with Pint km levels
        for target, m_levels, km_levels in (
            ("height_above_orography", [500.0, 2000.0], [0.5, 2.0]),
            ("height_above_sea", [1500.0, 3000.0], [1.5, 3.0]),
        ):
            h_ref = fp.vertical_interpolate(
                st["t_si"],
                target=target,
                levels=m_levels,
                surface_pressure=st["ps_si"],
                temperature=st["t_si"],
                orography_geopotential=st["z_src_si"],
            )
            h_got = fp.vertical_interpolate(
                st["t_si"],
                target=target,
                levels=ureg.Quantity(km_levels, "km"),
                surface_pressure=st["ps_si"],
                temperature=st["t_si"],
                orography_geopotential=st["z_src_si"],
            )
            np.testing.assert_allclose(
                h_got.values, h_ref.values, rtol=1e-11, atol=1e-12, equal_nan=True
            )

        # 3. potential_temperature with Pint degC levels
        th_ref = fp.vertical_interpolate(
            st["t_si"],
            target="potential_temperature",
            levels=[310.0, 340.0],
            surface_pressure=st["ps_si"],
            temperature=st["t_si"],
        )
        th_got = fp.vertical_interpolate(
            st["t_si"],
            target="potential_temperature",
            levels=ureg.Quantity([36.85, 66.85], "degC"),
            surface_pressure=st["ps_si"],
            temperature=st["t_si"],
        )
        np.testing.assert_allclose(
            th_got.values, th_ref.values, rtol=1e-11, atol=1e-12, equal_nan=True
        )

        # 4. temperature with negative degC Pint levels
        t_ref = fp.vertical_interpolate(
            st["u_si"],
            target="temperature",
            levels=[250.0, 270.0],
            surface_pressure=st["ps_si"],
            temperature=st["t_si"],
        )
        t_got = fp.vertical_interpolate(
            st["u_si"],
            target="temperature",
            levels=ureg.Quantity([-23.15, -3.15], "degC"),
            surface_pressure=st["ps_si"],
            temperature=st["t_si"],
        )
        np.testing.assert_allclose(
            t_got.values, t_ref.values, rtol=1e-11, atol=1e-12, equal_nan=True
        )

        # 5. potential_vorticity with Pint mK*m**2/kg/s levels and CF PVU DataArray levels
        pv_ref = fp.vertical_interpolate(
            st["u_si"],
            target="potential_vorticity",
            levels=[1.5e-6, 2.0e-6],
            surface_pressure=st["ps_si"],
            potential_vorticity=st["pv_si"],
            coriolis=st["corio_si"],
        )
        pv_pint = fp.vertical_interpolate(
            st["u_si"],
            target="potential_vorticity",
            levels=ureg.Quantity([1.5e-3, 2.0e-3], "mK * m**2 / kg / s"),
            surface_pressure=st["ps_si"],
            potential_vorticity=st["pv_si"],
            coriolis=st["corio_si"],
        )
        pv_cf_da = fp.vertical_interpolate(
            st["u_si"],
            target="potential_vorticity",
            levels=xr.DataArray([1.5, 2.0], dims=("level",), attrs={"units": "PVU"}),
            surface_pressure=st["ps_si"],
            potential_vorticity=st["pv_si"],
            coriolis=st["corio_si"],
        )
        np.testing.assert_allclose(
            pv_pint.values, pv_ref.values, rtol=1e-11, atol=1e-12, equal_nan=True
        )
        np.testing.assert_allclose(
            pv_cf_da.values, pv_ref.values, rtol=1e-11, atol=1e-12, equal_nan=True
        )

    assert not any("UnitStrippedWarning" in w.category.__name__ for w in caught)
