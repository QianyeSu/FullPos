"""Tests for Issue #101: ``api.py`` / ``__init__.py`` / ``.fp`` accessor parity, budget propagation, and lazy imports."""

from __future__ import annotations

import importlib.util
import inspect
from pathlib import Path
import subprocess
import sys
from typing import Any

import numpy as np
import pytest
import xarray as xr

import fullpos
import fullpos.api as fp_api
import fullpos.xarray_accessor as xa
from fullpos._resource_budget import get_active_resource_budget
from fullpos._xarray_compat import is_dask_xarray


def _has_native_backend() -> bool:
    try:
        import fullpos._fullpos_rs  # noqa: F401

        return True
    except ImportError:
        return False


def _make_sample_cgrid() -> Any:
    ny, nx = 6, 8
    lat_1d = np.linspace(-20.0, 20.0, ny)
    lon_1d = np.linspace(0.0, 35.0, nx)
    lon2d, lat2d = np.meshgrid(lon_1d, lat_1d)
    return fullpos.ArakawaCGrid(t_lat=lat2d, t_lon=lon2d, periodic_x=True, north_fold="none")


def _make_f4_ds(nt: int = 2, nlev: int = 4) -> xr.Dataset:
    lats = fullpos.grids.gaussian_latitudes(8)
    lons = fullpos.grids.regular_longitudes(16)
    rng = np.random.default_rng(101)
    t_vals = (275.0 + rng.normal(0.0, 4.0, size=(nt, nlev, 8, 16))).astype(np.float64)
    q_vals = np.abs(0.005 + rng.normal(0.0, 0.001, size=(nt, nlev, 8, 16))).astype(np.float64)
    u_vals = rng.normal(3.0, 2.0, size=(nt, nlev, 8, 16)).astype(np.float64)
    v_vals = rng.normal(1.0, 2.0, size=(nt, nlev, 8, 16)).astype(np.float64)
    sp_vals = (100_000.0 + rng.normal(0.0, 500.0, size=(nt, 8, 16))).astype(np.float64)
    ak = np.linspace(0.0, 20_000.0, nlev + 1)
    bk = np.linspace(0.0, 1.0, nlev + 1)
    pv = np.concatenate([ak, bk])
    grib_attrs = {"GRIB_gridType": "regular_gg", "GRIB_N": 4, "GRIB_pv": pv}
    return xr.Dataset(
        data_vars={
            "t": (("time", "hybrid", "latitude", "longitude"), t_vals, {**grib_attrs, "units": "K"}),
            "q": (("time", "hybrid", "latitude", "longitude"), q_vals, {**grib_attrs, "units": "kg kg-1"}),
            "u": (("time", "hybrid", "latitude", "longitude"), u_vals, {**grib_attrs, "units": "m s-1"}),
            "v": (("time", "hybrid", "latitude", "longitude"), v_vals, {**grib_attrs, "units": "m s-1"}),
            "sp": (("time", "latitude", "longitude"), sp_vals, {**grib_attrs, "units": "Pa"}),
        },
        coords={
            "time": np.arange(nt),
            "hybrid": np.arange(1, nlev + 1),
            "latitude": lats,
            "longitude": lons,
        },
    )


def test_pep562_lazy_import_and_api_init_export_parity() -> None:
    repo_src = Path(__file__).resolve().parents[1] / "src"
    code = f"""
import sys
import warnings
sys.path.insert(0, {str(repo_src)!r})
import fullpos
import fullpos.api

blocked = sorted(
    {{"numpy", "xarray", "pandas", "dask", "zarr", "scipy", "fullpos._fullpos_rs", "fullpos.xarray_accessor"}}
    & set(sys.modules)
)
assert not blocked, f"Unexpected eager imports: {{blocked}}"

# fullpos.__all__ contains only curated core exports, canonical domain submodules, and __version__
expected_all = set(fullpos._OBJECT_EXPORTS) | set(fullpos._CANONICAL_SUBMODULES) | {{"__version__"}}
assert set(fullpos.__all__) == expected_all
assert "api" not in fullpos.__all__
assert fullpos.api.__all__ == []
assert not hasattr(fullpos.api, "_OBJECT_EXPORTS")

# Core regrid entrypoints route directly to fullpos.interpolation.api
for sym in ("regrid", "regrid_values", "spectral_regrid", "spectral_regrid_values"):
    assert fullpos._OBJECT_EXPORTS[sym] == ("fullpos.interpolation.api", sym)
    assert sym in fullpos.__all__

# Curated core symbols and canonical submodules are in fullpos.__all__
for sym in (
    "regrid",
    "Regridder",
    "ocean_vertical_interpolate",
    "ArakawaCGrid",
    "OperatorCostProfile",
    "regrid_zarr",
    "RuntimeConfig",
    "physics",
    "vertical",
    "interpolation",
    "spectral",
):
    assert sym in fullpos.__all__, sym

# Secondary/domain symbols are NOT in fullpos.__all__, but remain lazily resolvable via deprecation shim
for sym, expected_mod in (
    ("OceanSkinConfig", "fullpos.physics"),
    ("CapeConfig", "fullpos.vertical"),
    ("StreamingOceanVerticalAccumulator", "fullpos.vertical"),
    ("ocean_potential_density", "fullpos.ocean"),
    ("cgrid_divergence", "fullpos.ocean_cgrid"),
    ("fpint4x_kernel", "fullpos.interpolation.kernels"),
):
    assert sym not in fullpos.__all__, sym
    assert sym in fullpos._DEPRECATED_EXPORTS, sym
    assert fullpos._DEPRECATED_EXPORTS[sym][0] == expected_mod

assert "numpy" not in sys.modules
assert "fullpos._fullpos_rs" not in sys.modules

# Importing moved symbols from fullpos emits DeprecationWarning with canonical submodule
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    cfg = fullpos.OceanSkinConfig
    assert any(
        issubclass(w.category, DeprecationWarning) and "fullpos.physics" in str(w.message)
        for w in caught
    ), [str(w.message) for w in caught]
assert cfg is fullpos.physics.OceanSkinConfig

# Importing curated or moved symbols from fullpos.api emits a single DeprecationWarning
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    regrid_fn = fullpos.api.regrid
    assert len(caught) == 1
    assert issubclass(caught[0].category, DeprecationWarning)
    assert "from fullpos import regrid" in str(caught[0].message)
assert regrid_fn is fullpos.regrid

with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    cfg_api = fullpos.api.OceanSkinConfig
    assert len(caught) == 1
    assert issubclass(caught[0].category, DeprecationWarning)
    assert "from fullpos.physics import OceanSkinConfig" in str(caught[0].message)
assert cfg_api is fullpos.physics.OceanSkinConfig
"""
    proc = subprocess.run(
        [sys.executable, "-B", "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout

    for sym in (
        "ocean_potential_density",
        "ocean_sigma_to_depth",
        "ocean_vertical_interpolate",
        "ArakawaCGrid",
        "agrid_to_cgrid",
        "cgrid_to_agrid",
        "cgrid_vorticity",
        "cgrid_divergence",
        "regrid_staggered_vector",
        "StreamingOceanVerticalAccumulator",
        "regrid_zarr",
    ):
        with pytest.warns(DeprecationWarning):
            api_obj = getattr(fp_api, sym)
        if sym in fullpos._DEPRECATED_EXPORTS:
            with pytest.warns(DeprecationWarning):
                root_obj = getattr(fullpos, sym)
        else:
            root_obj = getattr(fullpos, sym)
        assert root_obj is api_obj


def test_accessor_slots_and_signature_parity_101() -> None:
    fullpos.register_xarray_accessor()
    da = xr.DataArray(np.ones((2, 4), dtype=np.float32), dims=("y", "x"))
    ds = xr.Dataset({"a": da})

    assert xa.FullposDataArrayAccessor.__slots__ == ("_obj",)
    assert xa.FullposDatasetAccessor.__slots__ == ("_obj",)
    assert not hasattr(da.fp, "__dict__")
    assert not hasattr(ds.fp, "__dict__")

    for acc in (da.fp, ds.fp):
        for name in (
            "regrid",
            "spectral_regrid",
            "regrid_vector",
            "gridbox_statistics",
            "crop_area",
            "shift_longitude",
            "frame_filter",
            "frame_expand",
            "spectral_filter",
            "caas_filter",
            "kinetic_energy_spectrum",
            "nabla_gradient",
            "nabla_divergence",
            "nabla_curl",
            "nabla_laplacian",
            "ocean_vertical_interpolate",
            "ocean_potential_density",
            "ocean_sigma_to_depth",
            "cgrid_divergence",
            "cgrid_vorticity",
            "cgrid_to_agrid",
            "agrid_to_cgrid",
            "regrid_staggered_vector",
            "plan_stream_regrid",
            "stream_regrid",
            "regrid_zarr",
        ):
            params = inspect.signature(getattr(acc, name)).parameters
            assert params["chunk_size"].default == "auto", f"{name} chunk_size default != 'auto'"
            assert "max_mem" in params, f"{name} missing max_mem"
            assert "num_threads" in params, f"{name} missing num_threads"

        for name in ("plan_stream_regrid", "stream_regrid", "regrid_zarr"):
            params = inspect.signature(getattr(acc, name)).parameters
            for extra in (
                "shared_mmap_bytes",
                "total_levels",
                "per_level_bytes",
                "storage_chunk_levels",
                "prefetch_buffers",
                "memory_estimate",
                "accumulator",
            ):
                assert extra in params, f"{name} missing {extra}"

        for name in ("diagnose_tcwv", "diagnose_ivt", "diagnose_column_energy", "remap_vertical"):
            params = inspect.signature(getattr(acc, name)).parameters
            assert "auto_stream" in params, f"{name} missing auto_stream"
            assert "max_mem" in params, f"{name} missing max_mem"
            assert "num_threads" in params, f"{name} missing num_threads"

        for name in ("interpolate_3d_points", "sample_trajectories"):
            params = inspect.signature(getattr(acc, name)).parameters
            assert "chunks" in params
            assert "chunk_size" in params
            assert "max_mem" in params
            assert "num_threads" in params

    from fullpos.interpolation.xarray import regrid_data_array

    rda_params = inspect.signature(regrid_data_array).parameters
    assert rda_params["chunk_size"].default == "auto"
    assert "chunks" in rda_params
    assert "max_mem" in rda_params
    assert "num_threads" in rda_params


def test_accessor_forwards_budget_chunks_and_threads_without_dropping(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fullpos.register_xarray_accessor()
    monkeypatch.setattr(xa, "_FN_CACHE", {})
    monkeypatch.setattr(xa, "_FN_PARAM_CACHE", {})

    da = xr.DataArray(
        np.ones((2, 3, 4), dtype=np.float32),
        dims=("z", "y", "x"),
        coords={"z": [10.0, 20.0]},
    )
    ds = xr.Dataset({"t": da, "q": da, "u": da, "v": da, "s": da, "bathymetry": da.isel(z=0)})

    recorded: list[tuple[str, dict[str, Any], Any]] = []

    def _make_spy(tag: str, sig_str: str):
        ns: dict[str, Any] = {}
        exec(
            f"def _spy{sig_str}:\n    _record({tag!r}, locals())\n    return 'OK'",
            {"_record": lambda name, loc: recorded.append((name, dict(loc), get_active_resource_budget()))},
            ns,
        )
        return ns["_spy"]

    import fullpos.interpolation.api as interp_api
    import fullpos.interpolation.zarr_io as zarr_io
    import fullpos.ocean as ocean_mod
    import fullpos.ocean_cgrid as cgrid_mod
    import fullpos._vertical.column_integral as col_mod
    import fullpos._vertical.conservative as cons_mod
    import fullpos._vertical.sl3d as sl3d_mod

    monkeypatch.setattr(
        interp_api,
        "regrid",
        _make_spy("regrid", "(obj, *, source_grid=None, target_grid=None, method='linear', polar_mode='legacy', variables=None, missing_value=None, ntrunc=None, chunk_size='auto', chunks=None, missing_policy='error', nonlinear=None, keep_attrs=True, skip_non_horizontal=True, num_threads=None, **kw)"),
    )
    monkeypatch.setattr(
        ocean_mod,
        "ocean_vertical_interpolate",
        _make_spy("ocean_vi", "(values, *, target='depth', levels=None, source_depth=None, target_depth=None, source_edges=None, target_edges=None, source_thickness=None, target_thickness=None, density=None, temperature=None, salinity=None, p_ref=None, eos='teos10', density_anomaly=True, bathymetry=None, ssh=None, cs=None, hc=0.0, vtransform=2, positive='auto', method='linear', inversion_mode='first_crossing', extrapolate='nan', dim=None, axis=-1, target_dim=None, variables=None, include_depth=False, keep_attrs=True, auto_stream=None, chunk_size='auto', num_threads=None)"),
    )
    monkeypatch.setattr(
        ocean_mod,
        "ocean_potential_density",
        _make_spy("ocean_pd", "(temperature, salinity, *, pressure=None, p_ref=0.0, eos='teos10', anomaly=True, keep_attrs=True, chunk_size='auto', num_threads=None)"),
    )
    monkeypatch.setattr(
        ocean_mod,
        "ocean_sigma_to_depth",
        _make_spy("ocean_s2d", "(s_levels, bathymetry, *, ssh=None, cs=None, hc=0.0, vtransform=2, positive='down', axis=0, keep_attrs=True, chunk_size='auto', num_threads=None)"),
    )
    monkeypatch.setattr(
        cgrid_mod,
        "cgrid_divergence",
        _make_spy("cgrid_div", "(u, v=None, grid=None, *, e3u=None, e3v=None, e3t=None, u_name=None, v_name=None, axis=(-2, -1), keep_attrs=True, chunk_size='auto', num_threads=None)"),
    )
    monkeypatch.setattr(
        col_mod,
        "diagnose_tcwv",
        _make_spy("tcwv", "(q, pressure=None, *, half_pressures=None, hybrid_coefficients=None, surface_pressure=None, p_top=None, p_bottom=None, skipna=False, axis=-1, vertical_dim=None, chunks=None, auto_stream=None, max_mem=None, keep_attrs=True, constants=None, num_threads=None)"),
    )
    monkeypatch.setattr(
        cons_mod,
        "vertical_conservative_remap",
        _make_spy("remap_v", "(values, source_half_pressures=None, target_half_pressures=None, *, hybrid_coefficients=None, surface_pressure=None, target_hybrid_coefficients=None, target_surface_pressure=None, target_levels=None, method=None, order=None, out_of_bounds='renormalize', positive_definite=False, axis=-1, vertical_dim=None, target_dim=None, variables=None, chunks=None, keep_attrs=True, num_threads=None, auto_stream=None)"),
    )
    monkeypatch.setattr(
        sl3d_mod,
        "interpolate_3d_points",
        _make_spy("sl3d_pts", "(data, lat, lon, level, *, source_grid=None, levels=None, ak=None, bk=None, sp=None, method='cubic_qm', stencil=None, vertical_coord='auto', log_p=False, bounds='clamp', batch_fields=None, variables=None, source_lats=None, source_lons=None, source_pl=None, hybrid_coefficients=None, surface_pressure=None, chunks=None, chunk_size=None, max_mem=None, num_threads=None, keep_attrs=True)"),
    )
    monkeypatch.setattr(
        zarr_io,
        "plan_stream_regrid",
        _make_spy("plan_stream", "(source, *, target_grid=None, regridder=None, source_grid=None, method='linear', ntrunc=None, chunk_size='auto', missing_policy='error', nonlinear=None, polar_mode='legacy', missing_value=None, chunks=None, batch_size='auto', max_mem='auto', variables=None, vector_pairs=None, vertical_fn=None, output_store=None, zarr_format=3, mode='w', overwrite=False, consolidated=None, commit_message=None, keep_attrs=True, skip_non_horizontal=True, rotate_from_grid=False, rotate_to_grid=False, src_mask=None, group=None, source_group=None, target_group=None, encoding=None, temp_store=None, num_workers=None, num_threads=None, extra_private_bytes=0, shared_mmap_bytes=None, total_levels=None, per_level_bytes=None, storage_chunk_levels=None, prefetch_buffers=1, clamp_low_ram=None, memory_estimate=None, accumulator=None, policy=None, **kw)"),
    )
    monkeypatch.setattr(
        zarr_io,
        "regrid_zarr",
        _make_spy("regrid_zarr", "(source_store, target_store, *, target_grid=None, regridder=None, source_grid=None, method='linear', ntrunc=None, chunk_size='auto', missing_policy='error', nonlinear=None, polar_mode='legacy', missing_value=None, chunks=None, batch_size='auto', max_mem='auto', variables=None, vector_pairs=None, vertical_fn=None, zarr_format=3, mode='w', overwrite=False, consolidated=None, commit_message=None, keep_attrs=True, skip_non_horizontal=True, rotate_from_grid=False, rotate_to_grid=False, src_mask=None, source_group=None, target_group=None, encoding=None, temp_store=None, num_workers=None, num_threads=None, extra_private_bytes=0, shared_mmap_bytes=None, total_levels=None, per_level_bytes=None, storage_chunk_levels=None, prefetch_buffers=1, clamp_low_ram=None, memory_estimate=None, accumulator=None, policy=None, **kw)"),
    )

    da.fp.regrid("F4", max_mem="64MiB", num_threads=2)
    assert recorded[-1][0] == "regrid"
    assert recorded[-1][1]["chunk_size"] == "auto"
    assert recorded[-1][1]["num_threads"] == 2
    assert recorded[-1][2] is not None and recorded[-1][2].max_mem == "64MiB"

    da.fp.ocean_vertical_interpolate("depth", levels=[15.0], auto_stream=True, chunk_size=3, max_mem="32MiB", num_threads=1)
    assert recorded[-1][0] == "ocean_vi"
    assert recorded[-1][1]["auto_stream"] is True
    assert recorded[-1][1]["chunk_size"] == 3
    assert recorded[-1][1]["num_threads"] == 1
    assert recorded[-1][2] is not None and recorded[-1][2].max_mem == "32MiB"

    ds.fp.ocean_potential_density(temperature="t", salinity="s", chunk_size=2, max_mem="16MiB", num_threads=2)
    assert recorded[-1][0] == "ocean_pd"
    assert recorded[-1][1]["chunk_size"] == 2
    assert recorded[-1][1]["num_threads"] == 2
    assert recorded[-1][2] is not None and recorded[-1][2].max_mem == "16MiB"

    ds.fp.ocean_sigma_to_depth(np.array([-0.5, -1.0]), chunk_size=2, max_mem="16MiB", num_threads=1)
    assert recorded[-1][0] == "ocean_s2d"
    assert recorded[-1][1]["chunk_size"] == 2
    assert recorded[-1][1]["num_threads"] == 1
    assert recorded[-1][2] is not None and recorded[-1][2].max_mem == "16MiB"

    da.fp.cgrid_divergence(da, "CGRID", chunk_size=2, max_mem="16MiB", num_threads=2)
    assert recorded[-1][0] == "cgrid_div"
    assert recorded[-1][1]["chunk_size"] == 2
    assert recorded[-1][1]["num_threads"] == 2
    assert recorded[-1][2] is not None and recorded[-1][2].max_mem == "16MiB"

    da.fp.diagnose_tcwv(auto_stream=True, max_mem="64MiB", num_threads=2)
    assert recorded[-1][0] == "tcwv"
    assert recorded[-1][1]["auto_stream"] is True
    assert recorded[-1][1]["max_mem"] == "64MiB"
    assert recorded[-1][1]["num_threads"] == 2

    da.fp.remap_vertical(target_levels=[50_000.0], auto_stream=True, max_mem="64MiB", num_threads=2)
    assert recorded[-1][0] == "remap_v"
    assert recorded[-1][1]["auto_stream"] is True
    assert recorded[-1][1]["num_threads"] == 2
    assert recorded[-1][2] is not None and recorded[-1][2].max_mem == "64MiB"

    ds.fp.interpolate_3d_points([0.0], [0.0], [50_000.0], chunks={"z": 1}, chunk_size=5, max_mem="64MiB", num_threads=2)
    assert recorded[-1][0] == "sl3d_pts"
    assert recorded[-1][1]["chunks"] == {"z": 1}
    assert recorded[-1][1]["chunk_size"] == 5
    assert recorded[-1][1]["max_mem"] == "64MiB"
    assert recorded[-1][1]["num_threads"] == 2

    ds.fp.plan_stream_regrid(
        "F4",
        shared_mmap_bytes=1234,
        total_levels=8,
        per_level_bytes=256,
        storage_chunk_levels=2,
        prefetch_buffers=3,
        memory_estimate="EST",
        accumulator="ACC",
    )
    assert recorded[-1][0] == "plan_stream"
    assert recorded[-1][1]["shared_mmap_bytes"] == 1234
    assert recorded[-1][1]["total_levels"] == 8
    assert recorded[-1][1]["per_level_bytes"] == 256
    assert recorded[-1][1]["storage_chunk_levels"] == 2
    assert recorded[-1][1]["prefetch_buffers"] == 3
    assert recorded[-1][1]["memory_estimate"] == "EST"
    assert recorded[-1][1]["accumulator"] == "ACC"

    da.fp.regrid_zarr("out.zarr", target_grid="F4", shared_mmap_bytes=512, prefetch_buffers=2)
    assert recorded[-1][0] == "regrid_zarr"
    assert recorded[-1][1]["target_store"] == "out.zarr"
    assert recorded[-1][1]["shared_mmap_bytes"] == 512
    assert recorded[-1][1]["prefetch_buffers"] == 2


@pytest.mark.skipif(not _has_native_backend(), reason="compiled _fullpos_rs not available")
def test_native_ocean_cgrid_and_regrid_data_array_parity_101(tmp_path: Path) -> None:
    fullpos.register_xarray_accessor()
    ds = _make_f4_ds(nt=2, nlev=4)

    # regrid_data_array direct call (eager + optional Dask)
    from fullpos.interpolation.xarray import regrid_data_array

    src_g = fullpos.grids.parse_grid("F4")
    tgt_g = fullpos.grids.parse_grid("O4")
    ref_rda = regrid_data_array(ds["t"], source_grid=src_g, target_grid=tgt_g, chunk_size="auto", num_threads=1)
    xr.testing.assert_allclose(ref_rda, fullpos.regrid(ds["t"], target_grid="O4"))

    if importlib.util.find_spec("dask") is not None:
        da_dask = ds["t"].chunk({"time": 1})
        lazy_rda = regrid_data_array(da_dask, source_grid=src_g, target_grid=tgt_g, chunks={"time": 1}, max_mem="64MiB")
        assert is_dask_xarray(lazy_rda)
        xr.testing.assert_allclose(lazy_rda.compute(), ref_rda)

    # Ocean potential density & sigma_to_depth (.fp vs top-level)
    temp_da = xr.DataArray(np.full((3, 4), 12.0), dims=("z", "x"), name="temp")
    sal_da = xr.DataArray(np.full((3, 4), 35.0), dims=("z", "x"), name="sal")
    bathy_da = xr.DataArray(np.full((4,), 1000.0), dims=("x",), name="bathymetry")
    s_lev = np.array([-0.1, -0.5, -0.9], dtype=np.float64)
    ocean_ds = xr.Dataset({"temp": temp_da, "sal": sal_da, "bathymetry": bathy_da})

    xr.testing.assert_allclose(
        temp_da.fp.ocean_potential_density(sal_da, chunk_size=2, max_mem="64MiB", num_threads=1),
        fullpos.ocean_potential_density(temp_da, sal_da, chunk_size=2, num_threads=1),
    )
    xr.testing.assert_allclose(
        ocean_ds.fp.ocean_potential_density(temperature="temp", salinity="sal", chunk_size=2),
        fullpos.ocean_potential_density(temp_da, sal_da, chunk_size=2),
    )
    xr.testing.assert_allclose(
        bathy_da.fp.ocean_sigma_to_depth(s_lev, chunk_size=2, num_threads=1),
        fullpos.ocean_sigma_to_depth(s_lev, bathy_da, chunk_size=2, num_threads=1),
    )
    xr.testing.assert_allclose(
        ocean_ds.fp.ocean_sigma_to_depth(s_lev, chunk_size=2),
        fullpos.ocean_sigma_to_depth(s_lev, bathy_da, chunk_size=2),
    )

    # C-grid operators (.fp vs top-level)
    cg = _make_sample_cgrid()
    u_c = xr.DataArray(np.ones((2, 6, 8)), dims=("time", "y", "x"), name="u")
    v_c = xr.DataArray(np.full((2, 6, 8), 0.5), dims=("time", "y", "x"), name="v")
    cgrid_ds = xr.Dataset({"u": u_c, "v": v_c})

    xr.testing.assert_allclose(
        u_c.fp.cgrid_divergence(v_c, cg, chunk_size=1, max_mem="64MiB", num_threads=1),
        fullpos.cgrid_divergence(u_c, v_c, cg, chunk_size=1, num_threads=1),
    )
    xr.testing.assert_allclose(
        cgrid_ds.fp.cgrid_divergence(cg, chunk_size=1, num_threads=1),
        fullpos.cgrid_divergence(cgrid_ds, grid=cg, chunk_size=1, num_threads=1),
    )
    xr.testing.assert_allclose(
        u_c.fp.cgrid_vorticity(v_c, cg, chunk_size=1, num_threads=1),
        fullpos.cgrid_vorticity(u_c, v_c, cg, chunk_size=1, num_threads=1),
    )
    xr.testing.assert_allclose(
        cgrid_ds.fp.cgrid_vorticity(cg, chunk_size=1, num_threads=1),
        fullpos.cgrid_vorticity(cgrid_ds, grid=cg, chunk_size=1, num_threads=1),
    )
    ua_fp, va_fp = u_c.fp.cgrid_to_agrid(v_c, cg, chunk_size=1, num_threads=1)
    ua_ref, va_ref = fullpos.cgrid_to_agrid(u_c, v_c, cg, chunk_size=1, num_threads=1)
    xr.testing.assert_allclose(ua_fp, ua_ref)
    xr.testing.assert_allclose(va_fp, va_ref)
    xr.testing.assert_allclose(
        cgrid_ds.fp.cgrid_to_agrid(cg, chunk_size=1),
        fullpos.cgrid_to_agrid(cgrid_ds, grid=cg, chunk_size=1),
    )
    uc_fp, vc_fp = u_c.fp.agrid_to_cgrid(v_c, cg, chunk_size=1, num_threads=1)
    uc_ref, vc_ref = fullpos.agrid_to_cgrid(u_c, v_c, cg, chunk_size=1, num_threads=1)
    xr.testing.assert_allclose(uc_fp, uc_ref)
    xr.testing.assert_allclose(vc_fp, vc_ref)
    xr.testing.assert_allclose(
        cgrid_ds.fp.agrid_to_cgrid(cg, chunk_size=1),
        fullpos.agrid_to_cgrid(cgrid_ds, grid=cg, chunk_size=1),
    )
    us_fp, vs_fp = u_c.fp.regrid_staggered_vector(
        v_c, source_grid=cg, target_grid="LL10.0", chunk_size=1, num_threads=1
    )
    us_ref, vs_ref = fullpos.regrid_staggered_vector(
        u_c, v_c, source_grid=cg, target_grid="LL10.0", chunk_size=1, num_threads=1
    )
    xr.testing.assert_allclose(us_fp, us_ref)
    xr.testing.assert_allclose(vs_fp, vs_ref)
    xr.testing.assert_allclose(
        cgrid_ds.fp.regrid_staggered_vector(source_grid=cg, target_grid="LL10.0", chunk_size=1),
        fullpos.regrid_staggered_vector(cgrid_ds, source_grid=cg, target_grid="LL10.0", chunk_size=1),
    )

    if importlib.util.find_spec("dask") is not None:
        u_dask = u_c.chunk({"time": 1})
        v_dask = v_c.chunk({"time": 1})
        div_lazy = u_dask.fp.cgrid_divergence(v_dask, cg, chunk_size=1)
        assert is_dask_xarray(div_lazy)
        xr.testing.assert_allclose(div_lazy.compute(), fullpos.cgrid_divergence(u_c, v_c, cg))

    if importlib.util.find_spec("zarr") is not None:
        z_fp = tmp_path / "fp_regrid.zarr"
        z_ref = tmp_path / "ref_regrid.zarr"
        ds_sub = ds[["t", "sp"]]
        out_fp = ds_sub.fp.regrid_zarr(z_fp, target_grid="O4", max_mem="64MiB")
        out_ref = fullpos.regrid_zarr(ds_sub, z_ref, target_grid="O4", max_mem="64MiB")
        xr.testing.assert_allclose(out_fp, out_ref)


def test_physics_diagnose_accessor_parity_contracts() -> None:
    """Every ``diagnose_*`` export in ``fullpos.physics`` must be exposed on both ``.fp`` accessors."""
    import fullpos.physics as fp_phys

    fullpos.register_xarray_accessor()
    da = xr.DataArray(np.ones((2, 4), dtype=np.float32), dims=("y", "x"))
    ds = xr.Dataset({"a": da})

    diag_exports = sorted(
        name for name in fp_phys._OBJECT_EXPORTS if name.startswith("diagnose_")
    )
    assert len(diag_exports) >= 90

    missing_da = [
        name
        for name in diag_exports
        if not callable(getattr(xa.FullposDataArrayAccessor, name, None))
    ]
    missing_ds = [
        name
        for name in diag_exports
        if not callable(getattr(xa.FullposDatasetAccessor, name, None))
    ]
    assert not missing_da, f"FullposDataArrayAccessor missing physics diagnostics: {missing_da}"
    assert not missing_ds, f"FullposDatasetAccessor missing physics diagnostics: {missing_ds}"

    for name in diag_exports:
        da_method = getattr(da.fp, name)
        ds_method = getattr(ds.fp, name)
        assert callable(da_method)
        assert callable(ds_method)
        assert da_method.__name__ == name
        assert ds_method.__name__ == name
        assert da_method.__doc__ and da_method.__doc__.strip()
        assert ds_method.__doc__ and ds_method.__doc__.strip()
        inspect.signature(da_method)
        inspect.signature(ds_method)

    # Importing xarray_accessor must keep heavy physics submodules lazy
    repo_src = Path(__file__).resolve().parents[1] / "src"
    code = f"""
import sys
sys.path.insert(0, {str(repo_src)!r})
import fullpos.xarray_accessor  # noqa: F401
blocked = sorted(
    {{
        "fullpos._fullpos_rs",
        "fullpos._physics.aerosol_deposition",
        "fullpos._physics.land_surface",
        "fullpos._physics.supersat",
        "fullpos._physics.eddy_diffusivity",
    }}
    & set(sys.modules)
)
assert not blocked, f"Unexpected eager physics imports: {{blocked}}"
"""
    proc = subprocess.run(
        [sys.executable, "-B", "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout


def test_docs_api_rst_import_blocks_execute_cleanly() -> None:
    """Every ``.. code-block:: python`` import block in ``docs/api.rst`` must execute cleanly."""
    import ast
    import warnings

    repo_root = Path(__file__).resolve().parents[1]
    api_rst = repo_root / "docs" / "api.rst"
    if not api_rst.is_file():
        pytest.skip("docs/api.rst not available")

    sys.path.insert(0, str(repo_root / "tools"))
    try:
        import check_ci_guardrails as guardrails
    finally:
        sys.path.pop(0)

    blocks = guardrails.extract_rst_python_code_blocks(api_rst.read_text(encoding="utf-8"))
    assert blocks, "Expected Python code blocks in docs/api.rst"

    has_native = _has_native_backend()
    for start_line, code in blocks:
        tree = ast.parse(code, filename=f"docs/api.rst:{start_line}")
        for stmt in tree.body:
            if not isinstance(stmt, (ast.Import, ast.ImportFrom)):
                continue
            if isinstance(stmt, ast.ImportFrom):
                names = [a.name for a in stmt.names]
                assert len(names) == len(set(names)), (
                    f"Duplicate imports in docs/api.rst:{start_line + stmt.lineno - 1}"
                )
            if not has_native and isinstance(stmt, ast.ImportFrom) and stmt.module in {
                "fullpos.vertical",
                "fullpos.physics",
                "fullpos.mass_correction",
            }:
                # Native PyO3 classes (e.g. VfeConfig, ThermodynamicConstants) require _fullpos_rs.
                continue
            snippet = ast.unparse(stmt)
            ns: dict[str, Any] = {}
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                exec(compile(snippet, f"docs/api.rst:{start_line}", "exec"), ns)
            dep_warnings = [w for w in caught if issubclass(w.category, DeprecationWarning)]
            assert not dep_warnings, (
                f"docs/api.rst:{start_line} emitted DeprecationWarning: "
                f"{[str(w.message) for w in dep_warnings]}"
            )

