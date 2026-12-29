"""Unit tests for `.fp` domain sub-accessors (.fp.physics, .fp.dynamics) and all 17 core vertical diagnostics."""

from __future__ import annotations

import inspect
from pathlib import Path
import subprocess
import sys
from typing import Any

import numpy as np
import pytest
import xarray as xr

import fullpos
import fullpos.physics as fp_physics
import fullpos.xarray_accessor as xa


def _has_native_backend() -> bool:
    try:
        import fullpos._fullpos_rs  # noqa: F401

        return True
    except ImportError:
        return False


pytestmark = pytest.mark.skipif(
    not _has_native_backend(),
    reason="compiled fullpos._fullpos_rs extension not available",
)

CORE_17_VERTICAL_DIAGNOSTICS = (
    "diagnose_msl",
    "diagnose_relative_humidity",
    "diagnose_tropopause",
    "diagnose_srh",
    "diagnose_geopotential",
    "diagnose_potential_vorticity",
    "diagnose_freezing_level",
    "diagnose_cloud_base",
    "diagnose_precipitation_type",
    "diagnose_wind_gust",
    "diagnose_seapre",
    "diagnose_wet_bulb_potential_temperature",
    "diagnose_vertical_velocity",
    "diagnose_cape_cin",
    "diagnose_tcwv",
    "diagnose_ivt",
    "diagnose_column_energy",
)


def _make_vertical_column_dataset() -> tuple[xr.Dataset, np.ndarray, np.ndarray]:
    """Build a physically realistic F4 hybrid-level Dataset for all 17 core vertical diagnostics."""
    nlev = 12
    lats = fullpos.grids.gaussian_latitudes(8)
    lons = fullpos.grids.regular_longitudes(16)
    nlat, nlon = len(lats), len(lons)

    # Top-down hybrid coefficients (0..101325 Pa)
    ak = np.linspace(0.0, 2000.0, nlev + 1, dtype=np.float64)
    ak[0] = 0.0
    ak[-1] = 0.0
    bk = np.linspace(0.0, 1.0, nlev + 1, dtype=np.float64)
    pv = np.concatenate([ak, bk])

    sp_2d = np.full((nlat, nlon), 101_325.0, dtype=np.float64)
    orog_2d = np.full((nlat, nlon), 500.0, dtype=np.float64)  # m^2 s^-2 (~51 m)

    # Full-level pressure from half-levels
    p_half = ak[:, None, None] + bk[:, None, None] * sp_2d[None, :, :]
    p_full = 0.5 * (p_half[:-1] + p_half[1:])

    # Realistic temperature profile: 210 K at top to 298 K near surface
    t_prof = np.linspace(210.0, 298.0, nlev, dtype=np.float64)
    t_3d = np.broadcast_to(t_prof[:, None, None], (nlev, nlat, nlon)).copy()
    # Slight latitude variation for horizontal gradients
    t_3d += 2.0 * np.cos(np.deg2rad(lats))[None, :, None]

    q_prof = np.linspace(1e-5, 0.014, nlev, dtype=np.float64)
    q_3d = np.broadcast_to(q_prof[:, None, None], (nlev, nlat, nlon)).copy()

    u_prof = np.linspace(25.0, 4.0, nlev, dtype=np.float64)
    v_prof = np.linspace(2.0, 8.0, nlev, dtype=np.float64)
    u_3d = np.broadcast_to(u_prof[:, None, None], (nlev, nlat, nlon)).copy()
    v_3d = np.broadcast_to(v_prof[:, None, None], (nlev, nlat, nlon)).copy()

    w_3d = np.full((nlev, nlat, nlon), -0.25, dtype=np.float64)
    cc_3d = np.zeros((nlev, nlat, nlon), dtype=np.float64)
    cc_3d[7:10, :, :] = 0.65

    u10_2d = np.full((nlat, nlon), 6.0, dtype=np.float64)
    v10_2d = np.full((nlat, nlon), 3.0, dtype=np.float64)

    grib_attrs = {"GRIB_gridType": "regular_gg", "GRIB_N": 4, "GRIB_pv": pv}
    coords = {
        "level": np.arange(1, nlev + 1),
        "latitude": lats,
        "longitude": lons,
    }
    ds = xr.Dataset(
        data_vars={
            "t": (("level", "latitude", "longitude"), t_3d, {**grib_attrs, "units": "K"}),
            "q": (("level", "latitude", "longitude"), q_3d, {**grib_attrs, "units": "kg kg-1"}),
            "u": (("level", "latitude", "longitude"), u_3d, {**grib_attrs, "units": "m s-1"}),
            "v": (("level", "latitude", "longitude"), v_3d, {**grib_attrs, "units": "m s-1"}),
            "w": (("level", "latitude", "longitude"), w_3d, {**grib_attrs, "units": "Pa s-1"}),
            "cc": (("level", "latitude", "longitude"), cc_3d, {**grib_attrs, "units": "1"}),
            "p": (("level", "latitude", "longitude"), p_full, {**grib_attrs, "units": "Pa"}),
            "sp": (("latitude", "longitude"), sp_2d, {**grib_attrs, "units": "Pa"}),
            "z": (("latitude", "longitude"), orog_2d, {**grib_attrs, "units": "m2 s-2"}),
            "u10": (("latitude", "longitude"), u10_2d, {**grib_attrs, "units": "m s-1"}),
            "v10": (("latitude", "longitude"), v10_2d, {**grib_attrs, "units": "m s-1"}),
        },
        coords=coords,
    )
    return ds, ak, bk


def test_dir_surface_clean_and_method_count_halved() -> None:
    fullpos.register_xarray_accessor()
    da = xr.DataArray(np.ones((2, 3), dtype=np.float64), dims=("y", "x"))
    ds = xr.Dataset({"t": da})

    da_dir = set(dir(da.fp))
    ds_dir = set(dir(ds.fp))

    # Sub-accessors and all 17 core vertical diagnostics must be listed in dir()
    for d in (da_dir, ds_dir):
        assert "physics" in d
        assert "dynamics" in d
        for name in CORE_17_VERTICAL_DIAGNOSTICS:
            assert name in d, f"{name} missing from dir(.fp)"

    # Relocated physics and dynamics methods must NOT appear in dir(.fp)
    for relocated in xa._DEPRECATED_PHYSICS_METHODS | xa._DEPRECATED_DYNAMICS_METHODS:
        assert relocated not in da_dir, f"relocated {relocated} leaked into dir(da.fp)"
        assert relocated not in ds_dir, f"relocated {relocated} leaked into dir(ds.fp)"

    # Public callable method count dropped by more than half from 120 / 121
    da_callables = [
        k for k in da_dir if not k.startswith("_") and k not in ("physics", "dynamics")
    ]
    ds_callables = [
        k for k in ds_dir if not k.startswith("_") and k not in ("physics", "dynamics")
    ]
    assert len(da_callables) < 60, f"Expected < 60 DA methods, got {len(da_callables)}"
    assert len(ds_callables) <= 60, f"Expected <= 60 DS methods, got {len(ds_callables)}"

    # __slots__ invariant preserved on main accessors and sub-accessors
    for obj in (da.fp, ds.fp, da.fp.physics, ds.fp.physics, da.fp.dynamics, ds.fp.dynamics):
        assert not hasattr(obj, "__dict__")


def test_all_17_core_vertical_diagnostics_parity_da_and_ds() -> None:
    fullpos.register_xarray_accessor()
    ds, ak, bk = _make_vertical_column_dataset()
    hc = (ak, bk)
    # Dataset without explicit 3D `p` for hybrid-coordinate Dataset auto-resolution tests
    ds_hyb = ds.drop_vars("p")

    # 1. diagnose_msl
    ref_msl = fullpos.diagnose_msl(ds["sp"], orography_geopotential=ds["z"], temperature=ds["t"], hybrid_coefficients=hc)
    xr.testing.assert_allclose(
        ds["sp"].fp.diagnose_msl(orography_geopotential=ds["z"], temperature=ds["t"], hybrid_coefficients=hc),
        ref_msl,
    )
    xr.testing.assert_allclose(ds_hyb.fp.diagnose_msl(), ref_msl)

    # 2. diagnose_relative_humidity
    ref_rh = fullpos.diagnose_relative_humidity(ds["t"], ds["q"], pressure=ds["p"])
    xr.testing.assert_allclose(ds["t"].fp.diagnose_relative_humidity(ds["q"], pressure=ds["p"]), ref_rh)
    xr.testing.assert_allclose(ds.fp.diagnose_relative_humidity(), ref_rh)

    # 3. diagnose_tropopause
    ref_trop = fullpos.diagnose_tropopause(ds["t"], pressure=ds["p"])
    xr.testing.assert_allclose(ds["t"].fp.diagnose_tropopause(pressure=ds["p"]), ref_trop)
    xr.testing.assert_allclose(ds.fp.diagnose_tropopause(), ref_trop)

    # 4. diagnose_srh
    ref_srh = fullpos.diagnose_srh(
        ds["u"], ds["v"], orography_geopotential=ds["z"],
        temperature=ds["t"], specific_humidity=ds["q"],
        surface_pressure=ds["sp"], hybrid_coefficients=hc,
    )
    xr.testing.assert_allclose(
        ds["u"].fp.diagnose_srh(
            ds["v"], orography_geopotential=ds["z"],
            temperature=ds["t"], specific_humidity=ds["q"],
            surface_pressure=ds["sp"], hybrid_coefficients=hc,
        ),
        ref_srh,
    )
    xr.testing.assert_allclose(ds_hyb.fp.diagnose_srh(), ref_srh)

    # 5. diagnose_geopotential
    levels = [50_000.0, 85_000.0]
    ref_geop = fullpos.diagnose_geopotential(
        ds["t"], levels=levels, surface_pressure=ds["sp"],
        orography_geopotential=ds["z"], specific_humidity=ds["q"],
        hybrid_coefficients=hc,
    )
    xr.testing.assert_allclose(
        ds["t"].fp.diagnose_geopotential(
            levels=levels, surface_pressure=ds["sp"],
            orography_geopotential=ds["z"], specific_humidity=ds["q"],
            hybrid_coefficients=hc,
        ),
        ref_geop,
    )
    xr.testing.assert_allclose(ds_hyb.fp.diagnose_geopotential(levels=levels), ref_geop)

    # 6. diagnose_potential_vorticity
    ref_pv = fullpos.diagnose_potential_vorticity(
        u=ds["u"], v=ds["v"], temperature=ds["t"],
        surface_pressure=ds["sp"], specific_humidity=ds["q"],
        hybrid_coefficients=hc,
    )
    da_pv = ds["u"].fp.diagnose_potential_vorticity(
        ds["v"], temperature=ds["t"], surface_pressure=ds["sp"],
        specific_humidity=ds["q"], hybrid_coefficients=hc,
    )
    ds_pv = ds_hyb.fp.diagnose_potential_vorticity()
    xr.testing.assert_allclose(da_pv.potential_vorticity, ref_pv.potential_vorticity)
    xr.testing.assert_allclose(ds_pv.potential_vorticity, ref_pv.potential_vorticity)
    xr.testing.assert_allclose(da_pv.potential_temperature, ref_pv.potential_temperature)
    xr.testing.assert_allclose(ds_pv.potential_temperature, ref_pv.potential_temperature)

    # 7. diagnose_freezing_level
    ref_fl = fullpos.diagnose_freezing_level(
        ds["t"], specific_humidity=ds["q"], surface_pressure=ds["sp"],
        hybrid_coefficients=hc, orography_geopotential=ds["z"],
    )
    xr.testing.assert_allclose(
        ds["t"].fp.diagnose_freezing_level(
            specific_humidity=ds["q"], surface_pressure=ds["sp"],
            hybrid_coefficients=hc, orography_geopotential=ds["z"],
        ),
        ref_fl,
    )
    xr.testing.assert_allclose(ds_hyb.fp.diagnose_freezing_level(), ref_fl)

    # 8. diagnose_cloud_base
    ref_cb = fullpos.diagnose_cloud_base(
        ds["cc"], temperature=ds["t"], specific_humidity=ds["q"],
        surface_pressure=ds["sp"], hybrid_coefficients=hc,
        orography_geopotential=ds["z"],
    )
    xr.testing.assert_allclose(
        ds["cc"].fp.diagnose_cloud_base(
            temperature=ds["t"], specific_humidity=ds["q"],
            surface_pressure=ds["sp"], hybrid_coefficients=hc,
            orography_geopotential=ds["z"],
        ),
        ref_cb,
    )
    xr.testing.assert_allclose(ds_hyb.fp.diagnose_cloud_base(), ref_cb)

    # 9. diagnose_precipitation_type
    ref_pt = fullpos.diagnose_precipitation_type(ds["t"], pressure=ds["p"], specific_humidity=ds["q"])
    xr.testing.assert_allclose(
        ds["t"].fp.diagnose_precipitation_type(pressure=ds["p"], specific_humidity=ds["q"]),
        ref_pt,
    )
    xr.testing.assert_allclose(ds.fp.diagnose_precipitation_type(), ref_pt)

    # 10. diagnose_wind_gust
    ref_wg = fullpos.diagnose_wind_gust(ds["u10"], ds["v10"])
    xr.testing.assert_allclose(ds["u10"].fp.diagnose_wind_gust(ds["v10"]), ref_wg)
    xr.testing.assert_allclose(ds.fp.diagnose_wind_gust(), ref_wg)

    # 11. diagnose_seapre
    target_p = xr.DataArray(np.array([50_000.0, 85_000.0], dtype=np.float64), dims=("plev",))
    ref_seapre = fullpos.diagnose_seapre(target_p, hybrid_coefficients=hc)
    np.testing.assert_allclose(target_p.fp.diagnose_seapre(hybrid_coefficients=hc), ref_seapre)
    ds_seapre = ds_hyb.assign(target_pressures=target_p)
    np.testing.assert_allclose(ds_seapre.fp.diagnose_seapre(), ref_seapre)

    # 12. diagnose_wet_bulb_potential_temperature
    ref_thpw = fullpos.diagnose_wet_bulb_potential_temperature(ds["t"], ds["q"], pressure=ds["p"])
    xr.testing.assert_allclose(
        ds["t"].fp.diagnose_wet_bulb_potential_temperature(ds["q"], pressure=ds["p"]),
        ref_thpw,
    )
    xr.testing.assert_allclose(ds.fp.diagnose_wet_bulb_potential_temperature(), ref_thpw)

    # 13. diagnose_vertical_velocity
    ref_vv = fullpos.diagnose_vertical_velocity(
        ds["w"], levels=[50_000.0, 85_000.0], surface_pressure=ds["sp"], hybrid_coefficients=hc,
    )
    xr.testing.assert_allclose(
        ds["w"].fp.diagnose_vertical_velocity(
            levels=[50_000.0, 85_000.0], surface_pressure=ds["sp"], hybrid_coefficients=hc,
        ),
        ref_vv,
    )
    xr.testing.assert_allclose(ds_hyb.fp.diagnose_vertical_velocity(levels=[50_000.0, 85_000.0]), ref_vv)

    # 14. diagnose_cape_cin (rebound to top-level vertical fullpos.diagnose_cape_cin)
    ref_cape = fullpos.diagnose_cape_cin(ds["t"], ds["q"], pressure=ds["p"])
    xr.testing.assert_allclose(ds["t"].fp.diagnose_cape_cin(ds["q"], pressure=ds["p"]), ref_cape)
    xr.testing.assert_allclose(ds.fp.diagnose_cape_cin(), ref_cape)

    # 15. diagnose_tcwv
    ref_tcwv = fullpos.diagnose_tcwv(ds["q"], pressure=ds["p"])
    xr.testing.assert_allclose(ds["q"].fp.diagnose_tcwv(pressure=ds["p"]), ref_tcwv)
    xr.testing.assert_allclose(ds.fp.diagnose_tcwv(pressure=ds["p"]), ref_tcwv)

    # 16. diagnose_ivt
    ref_ivt = fullpos.diagnose_ivt(ds["q"], ds["u"], ds["v"], pressure=ds["p"])
    xr.testing.assert_allclose(ds["q"].fp.diagnose_ivt(ds["u"], ds["v"], pressure=ds["p"]), ref_ivt)
    xr.testing.assert_allclose(ds.fp.diagnose_ivt(pressure=ds["p"]), ref_ivt)

    # 17. diagnose_column_energy
    ref_ce_da = fullpos.diagnose_column_energy(ds["t"], ds["q"], pressure=ds["p"])
    xr.testing.assert_allclose(ds["t"].fp.diagnose_column_energy(ds["q"], pressure=ds["p"]), ref_ce_da)
    ref_ce_ds = fullpos.diagnose_column_energy(ds, pressure=ds["p"])
    xr.testing.assert_allclose(ds.fp.diagnose_column_energy(pressure=ds["p"]), ref_ce_ds)


def test_cape_cin_namespace_separation_and_legacy_type_error() -> None:
    fullpos.register_xarray_accessor()
    ds, ak, bk = _make_vertical_column_dataset()
    p_half_vals = ak[:, None, None] + bk[:, None, None] * ds["sp"].values[None, :, :]
    p_h = xr.DataArray(
        p_half_vals,
        dims=("half_level", "latitude", "longitude"),
        coords={"latitude": ds["latitude"], "longitude": ds["longitude"]},
        name="p_h",
    )

    # Top-level vertical CAPE/CIN on .fp
    ref_vert = fullpos.diagnose_cape_cin(ds["t"], ds["q"], pressure=ds["p"])
    xr.testing.assert_allclose(ds["t"].fp.diagnose_cape_cin(ds["q"], pressure=ds["p"]), ref_vert)

    # Physics CUANCAPE2 on .fp.physics
    ref_phys = fp_physics.diagnose_cape_cin(ds["p"], p_h, ds["t"], ds["q"])
    got_phys_da = ds["p"].fp.physics.diagnose_cape_cin(p_h, ds["t"], ds["q"])
    xr.testing.assert_allclose(got_phys_da["mucape"], ref_phys["mucape"])

    ds_phys = ds.assign(p_h=p_h)
    got_phys_ds = ds_phys.fp.physics.diagnose_cape_cin()
    xr.testing.assert_allclose(got_phys_ds["mucape"], ref_phys["mucape"])

    # Legacy positional calls on .fp.diagnose_cape_cin raise clear TypeError
    with pytest.raises(TypeError, match=r"\.fp\.physics\.diagnose_cape_cin"):
        ds["p"].fp.diagnose_cape_cin(p_h, ds["t"], ds["q"])
    with pytest.raises(TypeError, match=r"\.fp\.physics\.diagnose_cape_cin"):
        ds_phys.fp.diagnose_cape_cin(p_h, ds["t"], ds["q"])


def test_parallel_pairs_separated_and_surface_gust_on_physics() -> None:
    fullpos.register_xarray_accessor()
    da = xr.DataArray(np.full((2, 3), 0.1, dtype=np.float64), dims=("y", "x"))
    buom = xr.DataArray(np.full((2, 3), 0.01, dtype=np.float64), dims=("y", "x"))
    ustar = xr.DataArray(np.full((2, 3), 0.4, dtype=np.float64), dims=("y", "x"))
    u10m = xr.DataArray(np.full((2, 3), 8.0, dtype=np.float64), dims=("y", "x"))
    v10m = xr.DataArray(np.full((2, 3), 6.0, dtype=np.float64), dims=("y", "x"))
    ds = xr.Dataset({"z0m": da, "buom": buom, "ustar": ustar, "u10m": u10m, "v10m": v10m})

    # Canonical vertical diagnostics live on .fp
    for name in ("diagnose_precipitation_type", "diagnose_cloud_base", "diagnose_wind_gust", "diagnose_vertical_velocity"):
        assert name in dir(da.fp)
        assert name in dir(ds.fp)
        assert name not in dir(da.fp.physics)

    # Physics variants live on .fp.physics
    for name in ("diagnose_precip_type", "diagnose_cloud_base_and_levels", "diagnose_surface_gust"):
        assert name in dir(da.fp.physics)
        assert name in dir(ds.fp.physics)
        assert name not in dir(da.fp)
        assert name not in dir(ds.fp)

    # diagnose_surface_gust parity on DataArray.fp.physics and Dataset.fp.physics
    ref_gust = fp_physics.diagnose_surface_gust(da, buom, ustar, u10m, v10m)
    xr.testing.assert_allclose(da.fp.physics.diagnose_surface_gust(buom, ustar, u10m, v10m), ref_gust)
    xr.testing.assert_allclose(ds.fp.physics.diagnose_surface_gust(), ref_gust)


def test_deprecated_shims_warn_and_forward_for_physics_and_dynamics() -> None:
    fullpos.register_xarray_accessor()
    ds, ak, bk = _make_vertical_column_dataset()
    t = ds["t"]
    p = ds["p"]

    # Relocated physics method on .fp emits DeprecationWarning naming .fp.physics
    ref_sat = fp_physics.diagnose_satur(p, t)
    with pytest.warns(DeprecationWarning, match=r"\.fp\.physics\.diagnose_satur"):
        got_sat_da = p.fp.diagnose_satur(t)
    xr.testing.assert_allclose(got_sat_da, ref_sat)

    with pytest.warns(DeprecationWarning, match=r"\.fp\.physics\.diagnose_satur"):
        got_sat_ds = ds.fp.diagnose_satur()
    xr.testing.assert_allclose(got_sat_ds, ref_sat)

    # Direct .fp.physics call emits no DeprecationWarning
    xr.testing.assert_allclose(p.fp.physics.diagnose_satur(t), ref_sat)
    xr.testing.assert_allclose(ds.fp.physics.diagnose_satur(), ref_sat)

    # Relocated dynamics method on .fp emits DeprecationWarning naming .fp.dynamics
    ref_gph = fullpos.diagnose_gphpre_extended(ds["sp"], ak=ak, bk=bk)
    with pytest.warns(DeprecationWarning, match=r"\.fp\.dynamics\.diagnose_gphpre_extended"):
        got_gph_da = ds["sp"].fp.diagnose_gphpre_extended(ak=ak, bk=bk)
    xr.testing.assert_allclose(got_gph_da["presf"], ref_gph["presf"])

    with pytest.warns(DeprecationWarning, match=r"\.fp\.dynamics\.diagnose_gphpre_extended"):
        got_gph_ds = ds.fp.diagnose_gphpre_extended(ak=ak, bk=bk)
    xr.testing.assert_allclose(got_gph_ds["presf"], ref_gph["presf"])

    # Direct .fp.dynamics call works cleanly
    xr.testing.assert_allclose(ds.fp.dynamics.diagnose_gphpre_extended(ak=ak, bk=bk)["presf"], ref_gph["presf"])

    # Unknown attribute raises AttributeError
    with pytest.raises(AttributeError):
        _ = t.fp.nonexistent_method_xyz


def test_new_vertical_methods_forward_budget_and_chunk_params() -> None:
    fullpos.register_xarray_accessor()
    da = xr.DataArray(np.ones((2, 3), dtype=np.float64), dims=("y", "x"))
    ds = xr.Dataset({"t": da})

    new_14 = [
        n for n in CORE_17_VERTICAL_DIAGNOSTICS
        if n not in ("diagnose_tcwv", "diagnose_ivt", "diagnose_column_energy")
    ]
    for acc in (da.fp, ds.fp):
        for name in new_14:
            params = inspect.signature(getattr(acc, name)).parameters
            assert params["chunk_size"].default == "auto", f"{name} chunk_size default != 'auto'"
            for required_kw in ("chunks", "auto_stream", "max_mem", "clamp_low_ram", "num_threads"):
                assert required_kw in params, f"{name} missing {required_kw}"


def test_pep562_lazy_startup_and_lazy_subaccessors() -> None:
    repo_src = Path(__file__).resolve().parents[1] / "src"
    code = f"""
import sys
sys.path.insert(0, {str(repo_src)!r})
import fullpos
assert "xarray" not in sys.modules
assert "fullpos._fullpos_rs" not in sys.modules
assert "fullpos.xarray_accessor" not in sys.modules

import fullpos.xarray_accessor
# Importing xarray_accessor must NOT eagerly import physics or dynamics sub-accessor modules
assert "fullpos._physics._accessor" not in sys.modules
assert "fullpos._vertical._hybrid_dynamics_accessor" not in sys.modules
"""
    proc = subprocess.run(
        [sys.executable, "-B", "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout
