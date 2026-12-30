"""Contracts for ocean isopycnal alignment, depth orientation, and Zarr chunking."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
import xarray as xr

import fullpos as fp
from fullpos.ocean import ocean_potential_density, ocean_vertical_interpolate as ovi

RTOL = 1e-11
ATOL = 1e-12


def _assert_close(got: Any, ref: Any) -> None:
    np.testing.assert_allclose(
        np.asarray(got), np.asarray(ref), rtol=RTOL, atol=ATOL, equal_nan=True
    )


def _ts_fields(
    nz: int, ny: int, nx: int
) -> tuple[xr.DataArray, xr.DataArray, xr.DataArray]:
    temp = xr.DataArray(
        np.linspace(20.0, 4.0, nz)[:, None, None] + np.zeros((nz, ny, nx)),
        dims=("depth", "y", "x"),
    )
    # Distinct per-(y, x) columns so any axis mix-up changes the answer.
    sal = xr.DataArray(
        34.5
        + 0.1 * np.arange(ny)[None, :, None]
        + 0.02 * np.arange(nx)[None, None, :]
        + np.zeros((nz, ny, nx)),
        dims=("depth", "y", "x"),
    )
    vals = xr.DataArray(
        np.linspace(10.0, 30.0, nz)[:, None, None] + np.zeros((nz, ny, nx)),
        dims=("depth", "y", "x"),
    )
    return temp, sal, vals


@pytest.mark.parametrize("shape", [(5, 5, 6), (5, 4, 6), (5, 5, 5)])
@pytest.mark.parametrize("renamed", [True, False])
def test_isopycnal_fallback_aligns_transposed_renamed_salinity(
    shape: tuple[int, int, int], renamed: bool
) -> None:
    nz, ny, nx = shape
    temp, sal, vals = _ts_fields(nz, ny, nx)
    sal_dims = ("y", "deptht" if renamed else "depth", "x")
    sal_t = xr.DataArray(np.transpose(sal.values, (1, 0, 2)).copy(), dims=sal_dims)

    # method="pchip" and auto_stream=False force the density-materializing fallback path.
    kw: dict[str, Any] = dict(
        target="isopycnal",
        method="pchip",
        temperature=temp,
        levels=[25.5],
        auto_stream=False,
    )
    ref = ovi(vals, salinity=sal, **kw)
    got = ovi(vals, salinity=sal_t, **kw)
    _assert_close(got, ref)
    assert got.dims == ref.dims

    # Streaming/direct path parity (linear, forced stream).
    kw_s: dict[str, Any] = dict(
        target="isopycnal", method="linear", temperature=temp, levels=[25.5]
    )
    ref_s = ovi(vals, salinity=sal, auto_stream=True, **kw_s)
    got_s = ovi(vals, salinity=sal_t, auto_stream=True, **kw_s)
    _assert_close(got_s, ref_s)

    # Dataset path
    ds = xr.Dataset({"t": vals})
    ref_ds = ovi(ds, salinity=sal, **kw)
    got_ds = ovi(ds, salinity=sal_t, **kw)
    _assert_close(got_ds["t"], ref_ds["t"])


def test_ocean_potential_density_aligns_renamed_dim_salinity() -> None:
    temp, sal, _ = _ts_fields(5, 4, 6)
    sal_t = xr.DataArray(
        np.transpose(sal.values, (1, 0, 2)).copy(), dims=("y", "deptht", "x")
    )
    ref = ocean_potential_density(temp, sal)
    got = ocean_potential_density(temp, sal_t)
    assert got.dims == temp.dims
    _assert_close(got, ref)


def test_isopycnal_1d_values_with_renamed_vdim_density_and_ts() -> None:
    nz, ny, nx = 5, 3, 4
    z1d = xr.DataArray(np.linspace(0.0, 400.0, nz), dims=("depth",))
    dens_arr = (
        np.linspace(24.0, 27.0, nz)[:, None, None] + 0.05 * np.arange(ny)[None, :, None]
    )
    dens_arr = dens_arr + np.zeros((nz, ny, nx))
    dens_can = xr.DataArray(dens_arr, dims=("depth", "y", "x"))
    dens_ren = xr.DataArray(dens_arr.copy(), dims=("deptht", "y", "x"))

    ref = ovi(z1d, target="isopycnal", density=dens_can, levels=[25.5])
    got = ovi(z1d, target="isopycnal", density=dens_ren, levels=[25.5])
    _assert_close(got, ref)
    assert got.dims == ref.dims == ("isopycnal", "y", "x")

    temp = xr.DataArray(
        np.linspace(20.0, 4.0, nz)[:, None, None] + np.zeros((nz, ny, nx)),
        dims=("deptht", "y", "x"),
    )
    sal = xr.DataArray(34.5 + np.zeros((nz, ny, nx)), dims=("deptht", "y", "x"))
    temp_c = temp.rename({"deptht": "depth"})
    sal_c = sal.rename({"deptht": "depth"})
    for mode in (False, True):
        ref_ts = ovi(
            z1d,
            target="isopycnal",
            temperature=temp_c,
            salinity=sal_c,
            levels=[25.5],
            auto_stream=mode,
        )
        got_ts = ovi(
            z1d,
            target="isopycnal",
            temperature=temp,
            salinity=sal,
            levels=[25.5],
            auto_stream=mode,
        )
        _assert_close(got_ts, ref_ts)


def test_isopycnal_dataset_include_depth_renamed_and_transposed_density() -> None:
    nz, ny, nx = 5, 3, 4
    z1d = xr.DataArray(np.linspace(0.0, 400.0, nz), dims=("depth",))
    rng = np.random.default_rng(2026)
    dens_arr = (
        np.linspace(24.0, 27.0, nz)[:, None, None] + 0.05 * np.arange(ny)[None, :, None]
    )
    dens_arr = dens_arr + np.zeros((nz, ny, nx))
    ds = xr.Dataset(
        {"t": xr.DataArray(rng.normal(size=(nz, ny, nx)), dims=("depth", "y", "x"))}
    )

    dens_can = xr.DataArray(dens_arr, dims=("depth", "y", "x"))
    ref = ovi(
        ds,
        source_depth=z1d,
        target="isopycnal",
        include_depth=True,
        density=dens_can,
        levels=[25.5],
    )
    assert ref["depth"].dims == ("isopycnal", "y", "x")

    variants = {
        "renamed": xr.DataArray(dens_arr.copy(), dims=("deptht", "y", "x")),
        "transposed": xr.DataArray(
            np.transpose(dens_arr, (1, 2, 0)).copy(), dims=("y", "x", "depth")
        ),
        "renamed_transposed": xr.DataArray(
            np.transpose(dens_arr, (1, 2, 0)).copy(), dims=("y", "x", "deptht")
        ),
    }
    for label, dens in variants.items():
        got = ovi(
            ds,
            source_depth=z1d,
            target="isopycnal",
            include_depth=True,
            density=dens,
            levels=[25.5],
        )
        assert got["depth"].dims == ref["depth"].dims, label
        assert got["t"].dims == ref["t"].dims, label
        _assert_close(got["depth"], ref["depth"])
        _assert_close(got["t"], ref["t"])

    # T/S branch with a renamed + transposed temperature
    temp_c = xr.DataArray(
        np.linspace(20.0, 4.0, nz)[:, None, None] + np.zeros((nz, ny, nx)),
        dims=("depth", "y", "x"),
    )
    sal_c = xr.DataArray(34.5 + np.zeros((nz, ny, nx)), dims=("depth", "y", "x"))
    temp_r = xr.DataArray(
        np.transpose(temp_c.values, (1, 2, 0)).copy(), dims=("y", "x", "deptht")
    )
    sal_r = xr.DataArray(
        np.transpose(sal_c.values, (1, 2, 0)).copy(), dims=("y", "x", "deptht")
    )
    for mode in (False, True):
        ref_ts = ovi(
            ds,
            source_depth=z1d,
            target="isopycnal",
            include_depth=True,
            temperature=temp_c,
            salinity=sal_c,
            levels=[25.5],
            auto_stream=mode,
        )
        got_ts = ovi(
            ds,
            source_depth=z1d,
            target="isopycnal",
            include_depth=True,
            temperature=temp_r,
            salinity=sal_r,
            levels=[25.5],
            auto_stream=mode,
        )
        assert got_ts["depth"].dims == ref_ts["depth"].dims
        _assert_close(got_ts["depth"], ref_ts["depth"])
        _assert_close(got_ts["t"], ref_ts["t"])


def test_target_coord_positive_attr_follows_inferred_orientation() -> None:
    z_up = np.array([-10.0, -50.0, -100.0, -200.0])
    z_down = -z_up
    vals = xr.DataArray(np.arange(4.0)[:, None] + np.zeros((4, 3)), dims=("depth", "x"))

    out_up = ovi(vals, target="depth", source_depth=z_up, levels=[-30.0, -120.0])
    assert out_up["depth"].attrs["positive"] == "up"
    out_down = ovi(vals, target="depth", source_depth=z_down, levels=[30.0, 120.0])
    assert out_down["depth"].attrs["positive"] == "down"
    # Explicit overrides still win.
    out_exp = ovi(
        vals, target="depth", source_depth=z_up, levels=[-30.0, -120.0], positive="down"
    )
    assert out_exp["depth"].attrs["positive"] == "down"

    ds = xr.Dataset({"t": vals})
    out_ds = ovi(ds, target="depth", source_depth=z_up, levels=[-30.0, -120.0])
    assert out_ds["depth"].attrs["positive"] == "up"


# ---------------------------------------------------------------------------
# zarr_io regressions
# ---------------------------------------------------------------------------


def _has_native_backend() -> bool:
    try:
        import fullpos._fullpos_rs  # noqa: F401

        return True
    except ImportError:
        return False


needs_native = pytest.mark.skipif(
    not _has_native_backend(),
    reason="compiled fullpos._fullpos_rs extension not available",
)


def _ds4(nt: int = 4, nl: int = 4) -> xr.Dataset:
    rng = np.random.default_rng(2026)
    return xr.Dataset(
        {
            "t": (
                ("time", "level", "latitude", "longitude"),
                rng.normal(280.0, 5.0, size=(nt, nl, 8, 16)),
            )
        },
        coords={
            "time": np.arange(nt, dtype=np.int64),
            "level": np.array([1000.0, 850.0, 500.0, 200.0][:nl]),
            "latitude": np.linspace(75.0, -75.0, 8),
            "longitude": np.linspace(0.0, 337.5, 16),
        },
    )


@needs_native
def test_stream_regrid_tuple_chunks_in_memory_matches_plan_and_zarr(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    zarr = pytest.importorskip("zarr")
    from fullpos.interpolation import zarr_io

    zfmt = 3 if zarr_io._zarr_major_version(zarr) >= 3 else 2
    ds = _ds4()
    rg = fp.Regridder("F4", "LL30.0", method="bilinear")

    plan = fp.plan_stream_regrid(ds, regridder=rg, chunks=(2, 2))
    assert set(plan.batch_sizes) == {"time", "level"}

    ref = fp.stream_regrid(ds, regridder=rg, chunks=None)
    for chunks in ((2, 2), (3, 1), (2, 2, 6, 12), (-1, 2)):
        got = fp.stream_regrid(ds, regridder=rg, chunks=chunks)
        _assert_close(got["t"], ref["t"])

    # Spy: the in-memory loop must honor the leading tuple entry as the batch window.
    seen: list[int] = []
    real = zarr_io._resolve_outer_chunk_sizes

    def _spy(*args: Any, **kwargs: Any) -> tuple[int, ...]:
        out = real(*args, **kwargs)
        if kwargs.get("outermost_only"):
            seen.append(out[0])
        return out

    monkeypatch.setattr(zarr_io, "_resolve_outer_chunk_sizes", _spy)
    fp.stream_regrid(ds, regridder=rg, chunks=(3, 2))
    monkeypatch.undo()
    assert seen == [3]

    zout = fp.stream_regrid(
        ds,
        regridder=rg,
        chunks=(2, 2),
        output_store=tmp_path / "o.zarr",
        zarr_format=zfmt,
    )
    _assert_close(zout["t"], ref["t"])

    with pytest.raises(ValueError, match="chunks tuple length"):
        fp.stream_regrid(ds, regridder=rg, chunks=(2,) * 3)
    with pytest.raises(ValueError, match="chunks tuple length"):
        fp.plan_stream_regrid(ds, regridder=rg, chunks=(2,) * 3)


@needs_native
def test_plan_stream_regrid_normalizes_auto_chunks() -> None:
    ds = _ds4()
    rg = fp.Regridder("F4", "LL30.0", method="bilinear")
    base = fp.plan_stream_regrid(ds, regridder=rg, chunks=None)
    for spec in ("auto", {"time": "auto"}, {"time": "auto", "level": "AUTO"}, " Auto "):
        plan = fp.plan_stream_regrid(ds, regridder=rg, chunks=spec)
        assert plan.batch_sizes == base.batch_sizes, spec
    mixed = fp.plan_stream_regrid(ds, regridder=rg, chunks={"time": "auto", "level": 2})
    explicit = fp.plan_stream_regrid(ds, regridder=rg, chunks={"level": 2})
    assert mixed.batch_sizes == explicit.batch_sizes

    got = fp.stream_regrid(ds, regridder=rg, chunks={"time": "auto"})
    ref = fp.stream_regrid(ds, regridder=rg, chunks=None)
    _assert_close(got["t"], ref["t"])
    _assert_close(fp.stream_regrid(ds, regridder=rg, chunks="auto")["t"], ref["t"])

    with pytest.raises(ValueError, match="invalid chunks specification"):
        fp.plan_stream_regrid(ds, regridder=rg, chunks="bogus")


@needs_native
def test_static_scalar_and_vector_src_mask_alignment_memory_vs_zarr(
    tmp_path: Path,
) -> None:
    zarr = pytest.importorskip("zarr")
    from fullpos.interpolation import zarr_io

    zfmt = 3 if zarr_io._zarr_major_version(zarr) >= 3 else 2
    rng = np.random.default_rng(7)
    nt, ny, nx = 4, 8, 16
    coords = {
        "time": np.arange(nt, dtype=np.int64),
        "latitude": np.linspace(75.0, -75.0, ny),
        "longitude": np.linspace(0.0, 337.5, nx),
    }
    ds = xr.Dataset(
        {
            "t": (
                ("time", "longitude", "latitude"),
                rng.normal(280.0, 5.0, size=(nt, nx, ny)),
            ),
            "orog": (("latitude", "longitude"), rng.normal(100.0, 20.0, size=(ny, nx))),
            "us": (("latitude", "longitude"), rng.normal(3.0, 1.0, size=(ny, nx))),
            "vs": (("latitude", "longitude"), rng.normal(-2.0, 1.0, size=(ny, nx))),
        },
        coords=coords,
    )
    # (lon, lat)-ordered mask relative to the (lat, lon) static fields.
    mask = np.ones((nx, ny), dtype=bool)
    mask[2:5, 1:4] = False

    rg = fp.Regridder("F4", "LL30.0", method="bilinear")
    mem = fp.stream_regrid(ds, regridder=rg, src_mask=mask, batch_size=2)
    mem_vec = fp.stream_regrid(
        ds, regridder=rg, src_mask=mask, batch_size=2, vector_pairs=[("us", "vs")]
    )
    ref_orog = rg._clone_with_src_mask(mask.T).regrid_data_array(ds["orog"])

    cases: list[tuple[dict[str, Any], xr.Dataset]] = [
        ({}, mem),
        ({"vector_pairs": [("us", "vs")]}, mem_vec),
    ]
    for kw, ref in cases:
        store = tmp_path / f"m_{len(kw)}.zarr"
        zout = fp.stream_regrid(
            ds,
            regridder=rg,
            src_mask=mask,
            batch_size=2,
            output_store=store,
            zarr_format=zfmt,
            **kw,
        )
        for name in ref.data_vars:
            _assert_close(zout[name], ref[name])
    _assert_close(mem["orog"], ref_orog)


class _StubAccumulator:
    """Minimal accumulator exposing the planner memory-estimate contract."""

    def estimate_memory_bytes(self, _nlev_hint: int) -> dict[str, int]:
        return {
            "state_bytes": 1024,
            "tile_scratch_bytes": 1024,
            "nlev": 4,
            "per_level_input_bytes": 512 * 1024,
        }


@needs_native
def test_plan_vertical_fn_accumulator_streams_level_dim_4d() -> None:
    ds = _ds4()
    rg = fp.Regridder("F4", "LL30.0", method="bilinear")
    for chunks in (None, {"time": 2, "level": "auto"}, {"time": 2}, {"latitude": 4}):
        plan = fp.plan_stream_regrid(
            ds,
            regridder=rg,
            vertical_fn=lambda x: x,
            accumulator=_StubAccumulator(),
            chunks=chunks,
            max_mem="1MiB",
            per_level_bytes=512 * 1024,
            chunk_size="auto",
        )
        assert "level" in plan.batch_sizes, chunks
        assert "time" in plan.batch_sizes, chunks
        assert plan.vertical_chunk_levels is not None
        assert 1 <= plan.batch_sizes["level"] <= plan.vertical_chunk_levels, chunks

        # Also verify vertical clamping fires under slab policy even when RAM is ample.
        with fp.resource_budget(
            slab_min_chunk_bytes=1,
            slab_target_bytes=8 * 1024,
            slab_min_levels=1,
            slab_max_levels=2,
        ):
            clamped = fp.plan_stream_regrid(
                ds,
                regridder=rg,
                vertical_fn=lambda x: x,
                accumulator=_StubAccumulator(),
                chunks=chunks,
                chunk_size="auto",
            )
            assert "level" in clamped.batch_sizes, chunks
            assert clamped.vertical_chunk_levels is not None
            assert (
                1 <= clamped.batch_sizes["level"] <= clamped.vertical_chunk_levels <= 2
            )

    no_acc = fp.plan_stream_regrid(
        ds, regridder=rg, vertical_fn=lambda x: x, max_mem="1MiB", chunk_size="auto"
    )
    assert "level" not in no_acc.batch_sizes
