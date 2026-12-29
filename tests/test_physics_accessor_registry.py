"""Unit and numerical parity tests for the declarative physics ``.fp`` accessor registry."""

from __future__ import annotations

import inspect
from typing import Any

import numpy as np
import pytest
import xarray as xr

import fullpos
import fullpos.physics as fp_physics
import fullpos.xarray_accessor as xa
from fullpos._physics._accessor_registry import (
    PHYSICS_ACCESSOR_REGISTRY,
    PHYSICS_ACCESSOR_REGISTRY_MAP,
    DiagnosticSpec,
)


def _has_native() -> bool:
    try:
        import fullpos._fullpos_rs as rs
    except ImportError:
        return False
    return all(
        hasattr(rs, fn)
        for fn in (
            "physics_diagnose_eqsam4clim",
            "physics_diagnose_surface_gust",
            "physics_diagnose_cloud_supersatcheck",
            "physics_diagnose_low_level_edr",
            "physics_diagnose_eddy_diffusivity",
        )
    )


def _assert_outputs_close(got: Any, ref: Any) -> None:
    if isinstance(ref, xr.Dataset):
        assert isinstance(got, xr.Dataset)
        assert set(got.data_vars) == set(ref.data_vars)
        xr.testing.assert_allclose(got, ref)
    elif isinstance(ref, dict):
        assert isinstance(got, dict)
        assert set(got) == set(ref)
        for key in ref:
            _assert_outputs_close(got[key], ref[key])
    elif isinstance(ref, xr.DataArray):
        assert isinstance(got, xr.DataArray)
        xr.testing.assert_allclose(got, ref)
    else:
        np.testing.assert_allclose(np.asarray(got), np.asarray(ref))


# ---------------------------------------------------------------------------
# 1. Registry metadata & signature parity tests
# ---------------------------------------------------------------------------


def test_registry_covers_all_22_diagnostics_with_exact_signatures() -> None:
    fullpos.register_xarray_accessor()
    assert len(PHYSICS_ACCESSOR_REGISTRY) == 22

    da = xr.DataArray(np.ones((2, 3), dtype=np.float64), dims=("y", "x"))
    ds = xr.Dataset({"a": da})

    for spec in PHYSICS_ACCESSOR_REGISTRY:
        target_fn = getattr(fp_physics, spec.name)
        target_sig = inspect.signature(target_fn)

        da_bound = getattr(da.fp, spec.name)
        ds_bound = getattr(ds.fp, spec.name)
        da_sig = inspect.signature(da_bound)
        ds_sig = inspect.signature(ds_bound)

        assert da_bound.__name__ == spec.name
        assert ds_bound.__name__ == spec.name
        assert da_bound.__doc__ and spec.name in da_bound.__doc__
        assert ds_bound.__doc__ and spec.name in ds_bound.__doc__

        target_param_names = set(target_sig.parameters)
        assert set(ds_sig.parameters) == target_param_names, (
            f"{spec.name} Dataset.fp signature mismatch: "
            f"{set(ds_sig.parameters) ^ target_param_names}"
        )

        if spec.primary_group is not None:
            assert set(da_sig.parameters) == target_param_names
        else:
            expected_da = target_param_names - {spec.primary_arg}
            assert set(da_sig.parameters) == expected_da, (
                f"{spec.name} DataArray.fp signature mismatch: "
                f"{set(da_sig.parameters) ^ expected_da}"
            )

        for p in spec.params:
            assert (
                da_sig.parameters[p.name].default
                == target_sig.parameters[p.name].default
            )
            assert (
                ds_sig.parameters[p.name].default
                == target_sig.parameters[p.name].default
            )


# ---------------------------------------------------------------------------
# 2. Spy-based forwarding, auto-detection, overrides & budget/thread tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("spec", PHYSICS_ACCESSOR_REGISTRY, ids=lambda s: s.name)
def test_registry_da_and_ds_forwarding_overrides_and_errors(
    spec: DiagnosticSpec,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fullpos.register_xarray_accessor()
    monkeypatch.setattr(xa, "_FN_CACHE", {})
    monkeypatch.setattr(xa, "_FN_PARAM_CACHE", {})

    recorded: list[tuple[tuple[Any, ...], dict[str, Any]]] = []
    target_fn = getattr(fp_physics, spec.name)
    target_sig = inspect.signature(target_fn)

    def _spy(*args: Any, **kwargs: Any) -> str:
        recorded.append((args, dict(kwargs)))
        return "SPY_OK"

    _spy.__signature__ = target_sig  # type: ignore[attr-defined]
    monkeypatch.setattr(fp_physics, spec.name, _spy)

    # Build dummy DataArrays for every required var + primary_group member
    base_coords = {"k": np.array([100.0, 200.0, 300.0], dtype=np.float64)}
    var_arrays: dict[str, xr.DataArray] = {}
    for idx, req in enumerate(spec.required_vars):
        if req.name == "height_levels":
            var_arrays[req.name] = xr.DataArray(
                np.array([100.0, 200.0, 300.0], dtype=np.float64),
                dims=("k",),
                name=req.name,
            )
        else:
            var_arrays[req.name] = xr.DataArray(
                np.full((2, 3), float(idx + 1), dtype=np.float64),
                dims=("y", "k"),
                coords=base_coords,
                name=req.name,
            )
    if spec.primary_group is not None:
        for idx, member in enumerate(spec.primary_group.members):
            var_arrays[member.name] = xr.DataArray(
                np.full((2, 3), float(idx + 10), dtype=np.float64),
                dims=("y", "k"),
                coords=base_coords,
                name=member.name,
            )

    budget_kw = {
        "chunks": {"y": 1},
        "max_mem": "64MiB",
        "clamp_low_ram": True,
        "num_threads": 2,
    }

    # --- A. DataArray.fp invocation + budget/thread forwarding ---
    if spec.primary_group is not None:
        primary_da = var_arrays[spec.primary_group.default_member]
        h_da = var_arrays["height_levels"]
        res = getattr(primary_da.fp, spec.name)(h_da, **budget_kw)
        assert res == "SPY_OK"
        call_args, call_kwargs = recorded[-1]
        assert call_args[0] is h_da
        assert call_kwargs[spec.primary_group.default_member] is primary_da
    else:
        primary_da = var_arrays[spec.primary_arg]
        other_args = [
            var_arrays[r.name] for r in spec.required_vars if r.name != spec.primary_arg
        ]
        res = getattr(primary_da.fp, spec.name)(*other_args, **budget_kw)
        assert res == "SPY_OK"
        call_args, call_kwargs = recorded[-1]
        assert len(call_args) == len(spec.required_vars)
        for pos, req in enumerate(spec.required_vars):
            assert call_args[pos] is var_arrays[req.name]

    for k, v in budget_kw.items():
        assert call_kwargs[k] == v

    # --- B. Dataset.fp auto-detection + budget/thread forwarding ---
    ds = xr.Dataset(var_arrays)
    res_ds = getattr(ds.fp, spec.name)(**budget_kw)
    assert res_ds == "SPY_OK"
    call_args, call_kwargs = recorded[-1]
    assert len(call_args) == len(spec.required_vars)
    for pos, req in enumerate(spec.required_vars):
        xr.testing.assert_identical(call_args[pos], ds[req.name])
    for k, v in budget_kw.items():
        assert call_kwargs[k] == v

    # --- C. Dataset.fp explicit string override & DataArray override ---
    first_req = spec.required_vars[0]
    custom_name = f"custom_{first_req.name}"
    ds_renamed = ds.rename({first_req.name: custom_name})

    # Missing required variable -> ValueError
    with pytest.raises(ValueError, match=first_req.display_label):
        getattr(ds_renamed.fp, spec.name)()

    # Explicit string override -> resolves custom_name
    res_str = getattr(ds_renamed.fp, spec.name)(**{first_req.name: custom_name})
    assert res_str == "SPY_OK"
    xr.testing.assert_identical(recorded[-1][0][0], ds_renamed[custom_name])

    # Unknown string override -> KeyError
    with pytest.raises(KeyError, match="not_in_ds"):
        getattr(ds_renamed.fp, spec.name)(**{first_req.name: "not_in_ds"})

    # Direct DataArray override
    override_da = var_arrays[first_req.name] * 2.0
    res_override = getattr(ds_renamed.fp, spec.name)(**{first_req.name: override_da})
    assert res_override == "SPY_OK"
    assert recorded[-1][0][0] is override_da


def test_low_level_edr_coordinate_and_primary_group_resolution(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fullpos.register_xarray_accessor()
    monkeypatch.setattr(xa, "_FN_CACHE", {})
    monkeypatch.setattr(xa, "_FN_PARAM_CACHE", {})

    recorded: list[tuple[tuple[Any, ...], dict[str, Any]]] = []
    target_sig = inspect.signature(fp_physics.diagnose_low_level_edr)

    def _spy(*args: Any, **kwargs: Any) -> str:
        recorded.append((args, dict(kwargs)))
        return "EDR_OK"

    _spy.__signature__ = target_sig  # type: ignore[attr-defined]
    monkeypatch.setattr(fp_physics, "diagnose_low_level_edr", _spy)

    h = np.array([100.0, 500.0, 1000.0], dtype=np.float64)
    ws = xr.DataArray(
        np.ones((2, 3), dtype=np.float64),
        dims=("x", "height"),
        coords={"height": h},
        name="wind_speed",
    )
    edr_da = xr.DataArray(
        np.full((2, 3), 0.1, dtype=np.float64),
        dims=("x", "height"),
        coords={"height": h},
        name="edr",
    )
    tke_da = xr.DataArray(
        np.full((2, 3), 0.5, dtype=np.float64),
        dims=("x", "height"),
        coords={"height": h},
        name="tke",
    )

    # DataArray.fp auto-detects height coordinate when omitted
    assert ws.fp.diagnose_low_level_edr() == "EDR_OK"
    np.testing.assert_array_equal(recorded[-1][0][0].values, h)
    assert recorded[-1][1]["wind_speed"] is ws
    assert recorded[-1][1]["edr"] is None
    assert recorded[-1][1]["tke"] is None

    # DataArray.fp resolves explicit coordinate name string
    assert ws.fp.diagnose_low_level_edr("height") == "EDR_OK"
    np.testing.assert_array_equal(recorded[-1][0][0].values, h)

    # DataArray.fp infers edr / tke from DataArray.name
    assert edr_da.fp.diagnose_low_level_edr(h) == "EDR_OK"
    assert recorded[-1][1]["edr"] is edr_da
    assert recorded[-1][1]["wind_speed"] is None

    assert tke_da.fp.diagnose_low_level_edr(h) == "EDR_OK"
    assert recorded[-1][1]["tke"] is tke_da
    assert recorded[-1][1]["wind_speed"] is None

    # DataArray without height coordinate raises ValueError when omitted
    ws_nocoord = xr.DataArray(np.ones((2, 3)), dims=("x", "k"))
    with pytest.raises(ValueError, match="height_levels"):
        ws_nocoord.fp.diagnose_low_level_edr()

    # Dataset.fp resolves height from coords and primary group from data_vars
    ds_tke = xr.Dataset({"tke": tke_da})
    assert ds_tke.fp.diagnose_low_level_edr() == "EDR_OK"
    np.testing.assert_array_equal(recorded[-1][0][0].values, h)
    assert recorded[-1][1]["wind_speed"] is None
    assert recorded[-1][1]["edr"] is None
    xr.testing.assert_identical(recorded[-1][1]["tke"], ds_tke["tke"])

    # Dataset.fp explicit override does not auto-pull unrelated fields
    ds_both = xr.Dataset({"ws": ws, "my_tke": tke_da})
    assert ds_both.fp.diagnose_low_level_edr(tke="my_tke") == "EDR_OK"
    assert recorded[-1][1]["wind_speed"] is None
    xr.testing.assert_identical(recorded[-1][1]["tke"], ds_both["my_tke"])

    # Dataset.fp missing all three primary fields -> ValueError
    ds_empty = xr.Dataset({"other": ws})
    with pytest.raises(ValueError, match="wind_speed.*edr.*tke"):
        ds_empty.fp.diagnose_low_level_edr()


def test_low_level_edr_duplicate_primary_group_binding_raises_type_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fullpos.register_xarray_accessor()
    monkeypatch.setattr(xa, "_FN_CACHE", {})
    monkeypatch.setattr(xa, "_FN_PARAM_CACHE", {})

    recorded: list[tuple[tuple[Any, ...], dict[str, Any]]] = []
    target_sig = inspect.signature(fp_physics.diagnose_low_level_edr)

    def _spy(*args: Any, **kwargs: Any) -> str:
        recorded.append((args, dict(kwargs)))
        return "EDR_OK"

    _spy.__signature__ = target_sig  # type: ignore[attr-defined]
    monkeypatch.setattr(fp_physics, "diagnose_low_level_edr", _spy)

    h = np.array([100.0, 500.0, 1000.0], dtype=np.float64)
    unnamed_da = xr.DataArray(
        np.ones((2, 3), dtype=np.float64),
        dims=("x", "height"),
        coords={"height": h},
    )
    ws_other = xr.DataArray(
        np.full((2, 3), 5.0, dtype=np.float64),
        dims=("x", "height"),
        coords={"height": h},
        name="wind_speed",
    )
    edr_da = xr.DataArray(
        np.full((2, 3), 0.1, dtype=np.float64),
        dims=("x", "height"),
        coords={"height": h},
        name="edr",
    )
    edr_other = xr.DataArray(
        np.full((2, 3), 0.2, dtype=np.float64),
        dims=("x", "height"),
        coords={"height": h},
        name="edr",
    )
    tke_da = xr.DataArray(
        np.full((2, 3), 0.5, dtype=np.float64),
        dims=("x", "height"),
        coords={"height": h},
        name="tke",
    )
    tke_other = xr.DataArray(
        np.full((2, 3), 0.8, dtype=np.float64),
        dims=("x", "height"),
        coords={"height": h},
        name="tke",
    )

    # Unnamed DataArray defaults to wind_speed -> explicit wind_speed= raises TypeError
    with pytest.raises(TypeError, match="wind_speed"):
        unnamed_da.fp.diagnose_low_level_edr(h, wind_speed=ws_other)

    # Named wind_speed DataArray with explicit wind_speed= raises TypeError
    with pytest.raises(TypeError, match="wind_speed"):
        ws_other.fp.diagnose_low_level_edr(h, wind_speed=unnamed_da)

    # Named edr DataArray with explicit edr= raises TypeError (no fallthrough to wind_speed)
    with pytest.raises(TypeError, match="edr"):
        edr_da.fp.diagnose_low_level_edr(h, edr=edr_other)

    # Named tke DataArray with explicit tke= raises TypeError (no fallthrough to wind_speed)
    with pytest.raises(TypeError, match="tke"):
        tke_da.fp.diagnose_low_level_edr(h, tke=tke_other)

    # Passing all group members explicitly raises TypeError instead of dropping self._obj
    with pytest.raises(TypeError, match="wind_speed"):
        unnamed_da.fp.diagnose_low_level_edr(
            h, wind_speed=ws_other, edr=edr_other, tke=tke_other
        )
    with pytest.raises(TypeError, match="edr"):
        edr_da.fp.diagnose_low_level_edr(
            h, wind_speed=ws_other, edr=edr_other, tke=tke_other
        )

    assert recorded == []

    # Non-duplicate sibling kwargs still bind self._obj cleanly without conflict
    assert unnamed_da.fp.diagnose_low_level_edr(h, edr=edr_other) == "EDR_OK"
    assert recorded[-1][1]["wind_speed"] is unnamed_da
    assert recorded[-1][1]["edr"] is edr_other
    assert recorded[-1][1]["tke"] is None

    assert edr_da.fp.diagnose_low_level_edr(h, wind_speed=ws_other) == "EDR_OK"
    assert recorded[-1][1]["wind_speed"] is ws_other
    assert recorded[-1][1]["edr"] is edr_da
    assert recorded[-1][1]["tke"] is None


def test_cloud_satadj_mutually_exclusive_optional_auto_detection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fullpos.register_xarray_accessor()
    monkeypatch.setattr(xa, "_FN_CACHE", {})
    monkeypatch.setattr(xa, "_FN_PARAM_CACHE", {})

    recorded: list[dict[str, Any]] = []
    target_sig = inspect.signature(fp_physics.diagnose_cloud_satadj)

    def _spy(*args: Any, **kwargs: Any) -> str:
        recorded.append(dict(kwargs))
        return "SATADJ_OK"

    _spy.__signature__ = target_sig  # type: ignore[attr-defined]
    monkeypatch.setattr(fp_physics, "diagnose_cloud_satadj", _spy)

    da = xr.DataArray(np.ones((2, 3), dtype=np.float64), dims=("x", "level"))
    da_h = xr.DataArray(np.ones((2, 4), dtype=np.float64), dims=("x", "half_level"))
    da_pludeli = xr.DataArray(
        np.ones((2, 3, 4), dtype=np.float64), dims=("x", "level", "c")
    )

    ds = xr.Dataset(
        {
            "pressure": da,
            "half_pressure": da_h,
            "temperature": da,
            "specific_humidity": da,
            "cloud_frac": da,
            "q_liq": da,
            "q_ice": da,
            "ludeli_q": da,
            "pludeli": da_pludeli,
        }
    )
    # Auto-detection picks ludeli_q and suppresses pludeli
    assert ds.fp.diagnose_cloud_satadj() == "SATADJ_OK"
    assert recorded[-1]["ludeli_q"] is not None
    assert recorded[-1]["pludeli"] is None

    # Explicit pludeli suppresses auto-detection of ludeli_q
    assert ds.fp.diagnose_cloud_satadj(pludeli="pludeli") == "SATADJ_OK"
    assert recorded[-1]["pludeli"] is not None
    assert recorded[-1]["ludeli_q"] is None


# ---------------------------------------------------------------------------
# 3. Native end-to-end numerical parity across all 22 diagnostics
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not _has_native(), reason="compiled _fullpos_rs not available")
def test_native_numerical_parity_all_22_diagnostics() -> None:
    fullpos.register_xarray_accessor()
    assert len(PHYSICS_ACCESSOR_REGISTRY_MAP) == 22

    # Helper constructors
    def da1(
        val: Any, dims: tuple[str, ...] = ("x",), dtype: Any = np.float64, **coords: Any
    ) -> xr.DataArray:
        arr = np.asarray(val, dtype=dtype)
        return xr.DataArray(arr, dims=dims, coords=coords or None)

    tested: set[str] = set()

    def _verify(
        name: str,
        da_res: Any,
        ds_res: Any,
        ref_res: Any,
    ) -> None:
        _assert_outputs_close(da_res, ref_res)
        _assert_outputs_close(ds_res, ref_res)
        tested.add(name)

    # --- 1. diagnose_eqsam4clim ---
    p = da1([100000.0, 90000.0])
    t = da1([290.0, 285.0])
    rh = da1([0.7, 0.8])
    so4 = da1([1e-9, 2e-9])
    ds = xr.Dataset({"pressure": p, "temperature": t, "rh": rh, "so4": so4})
    _verify(
        "diagnose_eqsam4clim",
        p.fp.diagnose_eqsam4clim(t, rh, so4=so4),
        ds.fp.diagnose_eqsam4clim(),
        fp_physics.diagnose_eqsam4clim(p, t, rh, so4=so4),
    )

    # --- 2. diagnose_eqsam4clim_ifs ---
    p3 = da1([[80000.0, 90000.0, 100000.0]], dims=("x", "level"))
    t3 = da1([[270.0, 280.0, 290.0]], dims=("x", "level"))
    rho3 = da1([[1.0, 1.1, 1.2]], dims=("x", "level"))
    dz3 = da1([[500.0, 500.0, 500.0]], dims=("x", "level"))
    dp3 = da1([[10000.0, 10000.0, 10000.0]], dims=("x", "level"))
    rh3 = da1([[0.6, 0.7, 0.8]], dims=("x", "level"))
    tr3 = da1([[1e-9, 1e-9, 1e-9]], dims=("x", "level"))
    ds = xr.Dataset(
        {
            "pressure": p3,
            "temperature": t3,
            "rho": rho3,
            "dz": dz3,
            "dp": dp3,
            "rh": rh3,
            "so4": tr3,
            "no3_1": tr3,
            "no3_2": tr3,
            "nh4": tr3,
            "nh3": tr3,
            "hno3": tr3,
        }
    )
    _verify(
        "diagnose_eqsam4clim_ifs",
        p3.fp.diagnose_eqsam4clim_ifs(
            t3, rho3, dz3, dp3, rh3, tr3, tr3, tr3, tr3, tr3, tr3
        ),
        ds.fp.diagnose_eqsam4clim_ifs(),
        fp_physics.diagnose_eqsam4clim_ifs(
            p3, t3, rho3, dz3, dp3, rh3, tr3, tr3, tr3, tr3, tr3, tr3
        ),
    )

    # --- 3. diagnose_aerosol_gravitational_settling ---
    diam = da1([1e-6, 5e-6])
    sigma = da1([1.8, 2.0])
    dvisc = da1([1.8e-5, 1.8e-5])
    mfpa = da1([6.6e-8, 6.6e-8])
    rho_p = da1([2000.0, 2500.0])
    ds = xr.Dataset(
        {"diameter": diam, "sigma": sigma, "dvisc": dvisc, "mfpa": mfpa, "rho_p": rho_p}
    )
    _verify(
        "diagnose_aerosol_gravitational_settling",
        diam.fp.diagnose_aerosol_gravitational_settling(sigma, dvisc, mfpa, rho_p),
        ds.fp.diagnose_aerosol_gravitational_settling(),
        fp_physics.diagnose_aerosol_gravitational_settling(
            diam, sigma, dvisc, mfpa, rho_p
        ),
    )

    # --- 4. diagnose_aerosol_dry_deposition_velocity ---
    season_we = da1([1, 2], dtype=np.int32)
    veg_zh = da1([1, 4], dtype=np.int32)
    z0m = da1([0.05, 0.2])
    ustar = da1([0.3, 0.5])
    rho_air = da1([1.2, 1.2])
    ds = xr.Dataset(
        {
            "season_we": season_we,
            "veg_zh": veg_zh,
            "rho_p": rho_p,
            "wet_diameter": diam,
            "sigma": sigma,
            "z0m": z0m,
            "ustar": ustar,
            "temperature": t,
            "rho_air": rho_air,
        }
    )
    _verify(
        "diagnose_aerosol_dry_deposition_velocity",
        season_we.fp.diagnose_aerosol_dry_deposition_velocity(
            veg_zh, rho_p, diam, sigma, z0m, ustar, t, rho_air
        ),
        ds.fp.diagnose_aerosol_dry_deposition_velocity(),
        fp_physics.diagnose_aerosol_dry_deposition_velocity(
            season_we, veg_zh, rho_p, diam, sigma, z0m, ustar, t, rho_air
        ),
    )

    # --- 5. diagnose_drydep_season_landuse ---
    lat = da1([45.0, -20.0])
    tile_i = da1([4, 6], dtype=np.int32)
    veg_ifs = da1([1, 3], dtype=np.int32)
    ds = xr.Dataset({"lat": lat, "tile": tile_i, "veg_ifs": veg_ifs})
    _verify(
        "diagnose_drydep_season_landuse",
        lat.fp.diagnose_drydep_season_landuse(tile_i, veg_ifs),
        ds.fp.diagnose_drydep_season_landuse(),
        fp_physics.diagnose_drydep_season_landuse(lat, tile_i, veg_ifs),
    )

    # --- 6. diagnose_drydep_laminar_resistance ---
    diff_r = da1([1.6, 1.8])
    ds = xr.Dataset({"ustar": ustar, "diffusivity_ratio": diff_r})
    _verify(
        "diagnose_drydep_laminar_resistance",
        ustar.fp.diagnose_drydep_laminar_resistance(diff_r),
        ds.fp.diagnose_drydep_laminar_resistance(),
        fp_physics.diagnose_drydep_laminar_resistance(ustar, diff_r),
    )

    # --- 7. diagnose_drydep_surface_resistance ---
    ts = da1([295.0, 288.0])
    srad = da1([400.0, 200.0])
    rsto = da1([150.0, 250.0])
    tile_nowet = da1([4, 6], dtype=np.int32)
    veg_type = da1([2, 4], dtype=np.int32)
    ds = xr.Dataset(
        {
            "ts": ts,
            "solar_rad": srad,
            "rsto": rsto,
            "tile": tile_i,
            "tile_nowet": tile_nowet,
            "veg_type": veg_type,
        }
    )
    _verify(
        "diagnose_drydep_surface_resistance",
        ts.fp.diagnose_drydep_surface_resistance(
            srad, rsto, tile_i, tile_nowet, veg_type
        ),
        ds.fp.diagnose_drydep_surface_resistance(),
        fp_physics.diagnose_drydep_surface_resistance(
            ts, srad, rsto, tile_i, tile_nowet, veg_type
        ),
    )

    # --- 8. diagnose_gas_dry_deposition_velocity ---
    tfracs = da1(
        [
            [0.0, 0.0, 0.0, 0.5, 0.0, 0.5, 0.0, 0.0, 0.0],
            [0.2, 0.0, 0.0, 0.4, 0.0, 0.4, 0.0, 0.0, 0.0],
        ],
        dims=("x", "tile"),
    )
    pcvl = da1([0.5, 0.4])
    pcvh = da1([0.5, 0.4])
    plail = da1([2.0, 1.5])
    plaih = da1([3.0, 2.5])
    ktvl = da1([1, 2], dtype=np.int32)
    ktvh = da1([3, 4], dtype=np.int32)
    pcrl = da1([100.0, 120.0])
    pcrh = da1([150.0, 180.0])
    pcrhs = da1([200.0, 220.0])
    kclev = da1([0.01, 0.02])
    ds = xr.Dataset(
        {
            "tile_fracs": tfracs,
            "lat": lat,
            "pcvl": pcvl,
            "pcvh": pcvh,
            "plail": plail,
            "plaih": plaih,
            "ktvl": ktvl,
            "ktvh": ktvh,
            "pcrl": pcrl,
            "pcrh": pcrh,
            "pcrhs": pcrhs,
            "ts": ts,
            "solar_rad": srad,
            "kclev": kclev,
            "ustar": ustar,
        }
    )
    _verify(
        "diagnose_gas_dry_deposition_velocity",
        tfracs.fp.diagnose_gas_dry_deposition_velocity(
            lat,
            pcvl,
            pcvh,
            plail,
            plaih,
            ktvl,
            ktvh,
            pcrl,
            pcrh,
            pcrhs,
            ts,
            srad,
            kclev,
            ustar,
        ),
        ds.fp.diagnose_gas_dry_deposition_velocity(),
        fp_physics.diagnose_gas_dry_deposition_velocity(
            tfracs,
            lat,
            pcvl,
            pcvh,
            plail,
            plaih,
            ktvl,
            ktvh,
            pcrl,
            pcrh,
            pcrhs,
            ts,
            srad,
            kclev,
            ustar,
        ),
    )

    # --- 9. diagnose_surface_kinematic_fluxes ---
    u2 = da1([5.0, 3.0])
    v2 = da1([2.0, -1.0])
    q2 = da1([0.008, 0.006])
    ps2 = da1([101000.0, 100500.0])
    cptgz_lev = da1([295000.0, 290000.0])
    cpts = da1([296000.0, 291000.0])
    qs2 = da1([0.010, 0.007])
    cfm2 = da1([20.0, 15.0])
    cfh2 = da1([18.0, 12.0])
    cfq2 = da1([18.0, 12.0])
    cair2 = da1([1.0, 1.0])
    csat2 = da1([1.0, 1.0])
    ds = xr.Dataset(
        {
            "u": u2,
            "v": v2,
            "t": t,
            "q": q2,
            "ps": ps2,
            "cptgz_lev": cptgz_lev,
            "cpts": cpts,
            "qs": qs2,
            "cfm": cfm2,
            "cfh": cfh2,
            "cfq": cfq2,
            "cair": cair2,
            "csat": csat2,
        }
    )
    _verify(
        "diagnose_surface_kinematic_fluxes",
        u2.fp.diagnose_surface_kinematic_fluxes(
            v2, t, q2, ps2, cptgz_lev, cpts, qs2, cfm2, cfh2, cfq2, cair2, csat2
        ),
        ds.fp.diagnose_surface_kinematic_fluxes(),
        fp_physics.diagnose_surface_kinematic_fluxes(
            u2, v2, t, q2, ps2, cptgz_lev, cpts, qs2, cfm2, cfh2, cfq2, cair2, csat2
        ),
    )

    # --- 10. diagnose_skin_conductivity ---
    tskm1m = da1(np.full((2, 9), 288.0), dims=("x", "tile"))
    tsrf = da1(np.full((2, 9), 287.0), dims=("x", "tile"))
    snm_top = da1([0.0, 5.0])
    rsn_top = da1([200.0, 250.0])
    ldsice = da1([False, False], dtype=np.bool_)
    ktvl_u8 = da1([1, 2], dtype=np.uint8)
    ktvh_u8 = da1([3, 4], dtype=np.uint8)
    wsa_top = da1([0.25, 0.30])
    ksoty_skin = da1([2, 3], dtype=np.uint8)
    ds = xr.Dataset(
        {
            "tskm1m": tskm1m,
            "tsrf": tsrf,
            "snm_top": snm_top,
            "rsn_top": rsn_top,
            "ldsice": ldsice,
            "ktvl": ktvl_u8,
            "ktvh": ktvh_u8,
            "wsa_top": wsa_top,
            "ksoty": ksoty_skin,
        }
    )
    _verify(
        "diagnose_skin_conductivity",
        tskm1m.fp.diagnose_skin_conductivity(
            tsrf,
            snm_top,
            rsn_top,
            ldsice,
            ktvl_u8,
            ktvh_u8,
            wsa_top=wsa_top,
            ksoty=ksoty_skin,
        ),
        ds.fp.diagnose_skin_conductivity(),
        fp_physics.diagnose_skin_conductivity(
            tskm1m,
            tsrf,
            snm_top,
            rsn_top,
            ldsice,
            ktvl_u8,
            ktvh_u8,
            wsa_top=wsa_top,
            ksoty=ksoty_skin,
        ),
    )

    # --- 11. diagnose_surface_energy_balance ---
    sskm1m = da1(np.full((2, 9), 288000.0), dims=("x", "tile"))
    qskm1m = da1(np.full((2, 9), 0.008), dims=("x", "tile"))
    dqsdt = da1(np.full((2, 9), 0.0005), dims=("x", "tile"))
    rhochu = da1(np.full((2, 9), 0.02), dims=("x", "tile"))
    rhocqu = da1(np.full((2, 9), 0.02), dims=("x", "tile"))
    alphal = da1(np.full((2, 9), 2.5e6), dims=("x", "tile"))
    alphas = da1(np.full((2, 9), 2.5e6), dims=("x", "tile"))
    ssrfl = da1(np.full((2, 9), 200.0), dims=("x", "tile"))
    lamsk = da1(np.full((2, 9), 10.0), dims=("x", "tile"))
    slrfl = da1([-50.0, -40.0])
    tskrad = da1([288.0, 287.0])
    emis = da1([0.98, 0.97])
    asl = da1([290000.0, 289000.0])
    bsl = da1([0.01, 0.01])
    aql = da1([0.008, 0.007])
    bql = da1([0.01, 0.01])
    ds = xr.Dataset(
        {
            "sskm1m": sskm1m,
            "tskm1m": tskm1m,
            "qskm1m": qskm1m,
            "dqsdt": dqsdt,
            "rhochu": rhochu,
            "rhocqu": rhocqu,
            "alphal": alphal,
            "alphas": alphas,
            "ssrfl": ssrfl,
            "frti": tfracs,
            "tsrf": tsrf,
            "lamsk": lamsk,
            "slrfl": slrfl,
            "tskrad": tskrad,
            "emis": emis,
            "asl": asl,
            "bsl": bsl,
            "aql": aql,
            "bql": bql,
        }
    )
    _verify(
        "diagnose_surface_energy_balance",
        sskm1m.fp.diagnose_surface_energy_balance(
            tskm1m,
            qskm1m,
            dqsdt,
            rhochu,
            rhocqu,
            alphal,
            alphas,
            ssrfl,
            tfracs,
            tsrf,
            lamsk,
            slrfl,
            tskrad,
            emis,
            asl,
            bsl,
            aql,
            bql,
        ),
        ds.fp.diagnose_surface_energy_balance(),
        fp_physics.diagnose_surface_energy_balance(
            sskm1m,
            tskm1m,
            qskm1m,
            dqsdt,
            rhochu,
            rhocqu,
            alphal,
            alphas,
            ssrfl,
            tfracs,
            tsrf,
            lamsk,
            slrfl,
            tskrad,
            emis,
            asl,
            bsl,
            aql,
            bql,
        ),
    )

    # --- 12. diagnose_surface_canopy_resistance ---
    wsa_m1m = da1(np.full((2, 4), 0.3), dims=("x", "soil"))
    tsa_m1m = da1(np.full((2, 4), 288.0), dims=("x", "soil"))
    raq = da1([50.0, 60.0])
    frti_7 = da1([0.0, 0.0])
    frti_8 = da1([0.1, 0.1])
    frti_9 = da1([0.0, 0.0])
    ksoty_u8 = da1([2, 3], dtype=np.uint8)
    ds = xr.Dataset(
        {
            "wsa_m1m": wsa_m1m,
            "tsa_m1m": tsa_m1m,
            "t_lev": t,
            "q_lev": q2,
            "p_surf": ps2,
            "tsk_m1m": ts,
            "srfd": srad,
            "raq": raq,
            "plail": plail,
            "plaih": plaih,
            "frti_7": frti_7,
            "frti_8": frti_8,
            "frti_9": frti_9,
            "ktvl": ktvl_u8,
            "ktvh": ktvh_u8,
            "ksoty": ksoty_u8,
        }
    )
    _verify(
        "diagnose_surface_canopy_resistance",
        wsa_m1m.fp.diagnose_surface_canopy_resistance(
            tsa_m1m,
            t,
            q2,
            ps2,
            ts,
            srad,
            raq,
            plail,
            plaih,
            frti_7,
            frti_8,
            frti_9,
            ktvl_u8,
            ktvh_u8,
            ksoty_u8,
        ),
        ds.fp.diagnose_surface_canopy_resistance(),
        fp_physics.diagnose_surface_canopy_resistance(
            wsa_m1m,
            tsa_m1m,
            t,
            q2,
            ps2,
            ts,
            srad,
            raq,
            plail,
            plaih,
            frti_7,
            frti_8,
            frti_9,
            ktvl_u8,
            ktvh_u8,
            ksoty_u8,
        ),
    )

    # --- 13. diagnose_surface_evap_partition ---
    wlmx = da1([0.001, 0.002])
    tsa1 = da1([288.0, 286.0])
    wet = da1([0.5, 0.6])
    ds = xr.Dataset(
        {
            "wlmx": wlmx,
            "t_lev": t,
            "q_lev": q2,
            "p_surf": ps2,
            "tsk_m1m": ts,
            "tsa_m1m": tsa1,
            "qs": qs2,
            "cfq": cfq2,
            "wetb": wet,
            "wetl": wet,
            "wetlu": wet,
            "weth": wet,
            "weths": wet,
        }
    )
    _verify(
        "diagnose_surface_evap_partition",
        wlmx.fp.diagnose_surface_evap_partition(
            t, q2, ps2, ts, tsa1, qs2, cfq2, wet, wet, wet, wet, wet
        ),
        ds.fp.diagnose_surface_evap_partition(),
        fp_physics.diagnose_surface_evap_partition(
            wlmx, t, q2, ps2, ts, tsa1, qs2, cfq2, wet, wet, wet, wet, wet
        ),
    )

    # --- 14. diagnose_urban_canyon_albedo ---
    mu0 = da1([0.5, 0.8])
    ds = xr.Dataset({"mu0": mu0})
    _verify(
        "diagnose_urban_canyon_albedo",
        mu0.fp.diagnose_urban_canyon_albedo(),
        ds.fp.diagnose_urban_canyon_albedo(),
        fp_physics.diagnose_urban_canyon_albedo(mu0),
    )

    # --- 15. diagnose_surface_gust ---
    buom = da1([0.01, -0.02])
    u10m = da1([6.0, 8.0])
    v10m = da1([2.0, -3.0])
    ds = xr.Dataset(
        {"z0m": z0m, "buom": buom, "ustar": ustar, "u10m": u10m, "v10m": v10m}
    )
    _verify(
        "diagnose_surface_gust",
        z0m.fp.diagnose_surface_gust(buom, ustar, u10m, v10m),
        ds.fp.diagnose_surface_gust(),
        fp_physics.diagnose_surface_gust(z0m, buom, ustar, u10m, v10m),
    )

    # --- 16. diagnose_height_wind ---
    g = 9.80665
    u_col = da1([[15.0, 9.0, 2.0]], dims=("x", "level"))
    v_col = da1([[-3.0, 1.0, 4.0]], dims=("x", "level"))
    geom_col = da1([[300.0 * g, 120.0 * g, 15.0 * g]], dims=("x", "level"))
    ds = xr.Dataset({"u": u_col, "v": v_col, "geopotential": geom_col})
    _verify(
        "diagnose_height_wind",
        u_col.fp.diagnose_height_wind(v_col, geom_col, 100.0),
        ds.fp.diagnose_height_wind(height_m=100.0),
        fp_physics.diagnose_height_wind(u_col, v_col, geom_col, 100.0),
    )

    # --- 17. diagnose_blending_wind ---
    zblend = da1([40.0])
    ds = xr.Dataset(
        {"u": u_col, "v": v_col, "geopotential": geom_col, "blending_height": zblend}
    )
    _verify(
        "diagnose_blending_wind",
        u_col.fp.diagnose_blending_wind(v_col, geom_col, zblend),
        ds.fp.diagnose_blending_wind(),
        fp_physics.diagnose_blending_wind(u_col, v_col, geom_col, zblend),
    )

    # --- 18. diagnose_cloud_supersatcheck ---
    cc2 = da1([0.3, 0.5])
    ds = xr.Dataset(
        {
            "temperature": t,
            "specific_humidity": q2,
            "cloud_frac": cc2,
            "pressure": p,
            "surface_pressure": ps2,
        }
    )
    _verify(
        "diagnose_cloud_supersatcheck",
        t.fp.diagnose_cloud_supersatcheck(q2, cc2, p, ps2),
        ds.fp.diagnose_cloud_supersatcheck(),
        fp_physics.diagnose_cloud_supersatcheck(t, q2, cc2, p, ps2),
    )

    # --- 19. diagnose_supsat ---
    q_col = da1([[0.002, 0.005, 0.010]], dims=("x", "level"))
    cc_col = da1([[0.1, 0.3, 0.5]], dims=("x", "level"))
    ph_col = da1([[75000.0, 85000.0, 95000.0, 101000.0]], dims=("x", "half_level"))
    ds = xr.Dataset(
        {
            "temperature": t3,
            "specific_humidity": q_col,
            "cloud_frac": cc_col,
            "pressure": p3,
            "half_pressure": ph_col,
        }
    )
    _verify(
        "diagnose_supsat",
        t3.fp.diagnose_supsat(q_col, cc_col, p3, ph_col),
        ds.fp.diagnose_supsat(),
        fp_physics.diagnose_supsat(t3, q_col, cc_col, p3, ph_col),
    )

    # --- 20. diagnose_cloud_satadj ---
    ql_col = da1([[1e-5, 2e-5, 3e-5]], dims=("x", "level"))
    qi_col = da1([[1e-5, 1e-5, 0.0]], dims=("x", "level"))
    ds = xr.Dataset(
        {
            "pressure": p3,
            "half_pressure": ph_col,
            "temperature": t3,
            "specific_humidity": q_col,
            "cloud_frac": cc_col,
            "q_liq": ql_col,
            "q_ice": qi_col,
        }
    )
    _verify(
        "diagnose_cloud_satadj",
        p3.fp.diagnose_cloud_satadj(ph_col, t3, q_col, cc_col, ql_col, qi_col),
        ds.fp.diagnose_cloud_satadj(),
        fp_physics.diagnose_cloud_satadj(p3, ph_col, t3, q_col, cc_col, ql_col, qi_col),
    )

    # --- 21. diagnose_low_level_edr ---
    h_lev = np.array([100.0, 500.0, 1500.0], dtype=np.float64)
    ws_edr = da1([[5.0, 12.0, 18.0]], dims=("x", "height"), height=h_lev)
    edr_in = da1([[0.05, 0.10, 0.08]], dims=("x", "height"), height=h_lev)
    tke_in = da1([[0.5, 0.8, 0.6]], dims=("x", "height"), height=h_lev)
    ds = xr.Dataset({"wind_speed": ws_edr, "edr": edr_in, "tke": tke_in})
    _verify(
        "diagnose_low_level_edr",
        ws_edr.fp.diagnose_low_level_edr(edr=edr_in, tke=tke_in),
        ds.fp.diagnose_low_level_edr(),
        fp_physics.diagnose_low_level_edr(
            h_lev, wind_speed=ws_edr, edr=edr_in, tke=tke_in
        ),
    )
    ws_only_cfg = fp_physics.LowLevelEdrConfig(combine_edr=False, combine_tke=False)
    xr.testing.assert_allclose(
        ws_edr.fp.diagnose_low_level_edr(config=ws_only_cfg),
        fp_physics.diagnose_low_level_edr(h_lev, wind_speed=ws_edr, config=ws_only_cfg),
    )

    # --- 22. diagnose_eddy_diffusivity ---
    cptgz_col = da1([[280000.0, 290000.0, 300000.0]], dims=("x", "level"))
    geom_half = da1([[400.0 * g, 200.0 * g, 60.0 * g, 0.0]], dims=("x", "half_level"))
    z0m1 = da1([0.05])
    kmfl1 = da1([0.05])
    khfl1 = da1([0.01])
    kqfl1 = da1([1e-5])
    khvfl1 = da1([0.012])
    ds = xr.Dataset(
        {
            "u": u_col,
            "v": v_col,
            "t": t3,
            "q": q_col,
            "p_full": p3,
            "geom_full": geom_col,
            "cptgz": cptgz_col,
            "p_half": ph_col,
            "geom_half": geom_half,
            "z0m": z0m1,
            "kmfl": kmfl1,
            "khfl": khfl1,
            "kqfl": kqfl1,
            "khvfl": khvfl1,
        }
    )
    _verify(
        "diagnose_eddy_diffusivity",
        u_col.fp.diagnose_eddy_diffusivity(
            v_col,
            t3,
            q_col,
            p3,
            geom_col,
            cptgz_col,
            ph_col,
            geom_half,
            z0m1,
            kmfl1,
            khfl1,
            kqfl1,
            khvfl1,
        ),
        ds.fp.diagnose_eddy_diffusivity(),
        fp_physics.diagnose_eddy_diffusivity(
            u_col,
            v_col,
            t3,
            q_col,
            p3,
            geom_col,
            cptgz_col,
            ph_col,
            geom_half,
            z0m1,
            kmfl1,
            khfl1,
            kqfl1,
            khvfl1,
        ),
    )

    assert tested == set(PHYSICS_ACCESSOR_REGISTRY_MAP)
