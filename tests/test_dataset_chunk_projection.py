"""Tests for Dataset chunk validation, per-variable projection, and narrowed skip-error catching."""

from __future__ import annotations

import numpy as np
import pytest
import xarray as xr

import fullpos as fp
from fullpos._dataset_dispatch import (
    dispatch_dataset_variables,
    project_chunks_for_var,
    resolve_named_chunks,
    validate_dataset_chunks,
)

dask_array = pytest.importorskip("dask.array")

_SRC_LATLON = fp.regular_latlon_grid(resolution=30.0)
_TGT_LATLON = fp.regular_latlon_grid(resolution=45.0)
_SRC_HP = fp.HealpixGrid(nside=1, order="ring")
_TGT_HP = fp.HealpixGrid(nside=2, order="ring")


def _make_latlon_mixed_dataset(
    *, dask: bool = False, include_non_horiz: bool = False
) -> xr.Dataset:
    rng = np.random.default_rng(42)
    lats = _SRC_LATLON.lat_values()
    lons = _SRC_LATLON.lon_values()
    n_time, n_level = 4, 3
    t_vals = 260.0 + 20.0 * rng.random((n_time, n_level, len(lats), len(lons)))
    sp_vals = 98000.0 + 3000.0 * rng.random((n_time, len(lats), len(lons)))
    data_vars: dict[str, tuple[tuple[str, ...], np.ndarray]] = {
        "t": (("time", "level", "latitude", "longitude"), t_vals),
        "sp": (("time", "latitude", "longitude"), sp_vals),
    }
    coords: dict[str, object] = {
        "time": np.arange(n_time),
        "level": np.arange(n_level),
        "latitude": lats,
        "longitude": lons,
    }
    if include_non_horiz:
        data_vars["time_bnds"] = (
            ("time", "bnds"),
            np.stack([np.arange(n_time), np.arange(n_time) + 1], axis=-1).astype(
                np.float64
            ),
        )
        coords["bnds"] = np.arange(2)
    ds = xr.Dataset(data_vars, coords=coords)
    if dask:
        ds = ds.chunk({"time": 2, "level": 2})
    return ds


def _make_healpix_mixed_dataset(
    *,
    grid: fp.HealpixGrid = _SRC_HP,
    dask: bool = False,
    include_non_horiz: bool = False,
) -> xr.Dataset:
    n_time, n_level = 4, 3
    n_pts = grid.npoints
    base = np.arange(n_pts, dtype=np.float64)
    t_vals = (
        base[None, None, :]
        + 100.0 * np.arange(n_time)[:, None, None]
        + 10.0 * np.arange(n_level)[None, :, None]
    )
    sp_vals = base[None, :] + 100.0 * np.arange(n_time)[:, None]
    data_vars: dict[str, tuple[tuple[str, ...], np.ndarray]] = {
        "t": (("time", "level", "values"), t_vals),
        "sp": (("time", "values"), sp_vals),
    }
    coords: dict[str, object] = {
        "time": np.arange(n_time),
        "level": np.arange(n_level),
    }
    if include_non_horiz:
        data_vars["time_bnds"] = (
            ("time", "bnds"),
            np.stack([np.arange(n_time), np.arange(n_time) + 1], axis=-1).astype(
                np.float64
            ),
        )
        coords["bnds"] = np.arange(2)
    ds = xr.Dataset(data_vars, coords=coords)
    if dask:
        ds = ds.chunk({"time": 2, "level": 2})
    return ds


def _assert_datasets_close(actual: xr.Dataset, expected: xr.Dataset) -> None:
    actual_c = actual.compute() if hasattr(actual, "compute") else actual
    expected_c = expected.compute() if hasattr(expected, "compute") else expected
    assert set(actual_c.data_vars) == set(expected_c.data_vars)
    for name in expected_c.data_vars:
        assert actual_c[name].shape == expected_c[name].shape
        assert actual_c[name].dims == expected_c[name].dims
        np.testing.assert_allclose(
            actual_c[name].values, expected_c[name].values, rtol=1e-12, atol=1e-12
        )


def test_chunk_helpers_unit() -> None:
    ds = _make_latlon_mixed_dataset()
    validate_dataset_chunks(ds, None)
    validate_dataset_chunks(ds, {})
    validate_dataset_chunks(ds, {"time": 2, "level": 2})

    assert project_chunks_for_var(ds["t"], {"time": 2, "level": 2}) == {
        "time": 2,
        "level": 2,
    }
    assert project_chunks_for_var(ds["sp"], {"time": 2, "level": 2}) == {"time": 2}
    assert project_chunks_for_var(ds["sp"], {"level": 2}) is None
    assert project_chunks_for_var(ds["sp"], None) is None

    with pytest.raises(ValueError, match="not present"):
        validate_dataset_chunks(ds, {"nonexistent": 2})
    with pytest.raises(ValueError, match="positive"):
        validate_dataset_chunks(ds, {"time": 0})
    with pytest.raises(ValueError, match="positive"):
        validate_dataset_chunks(ds, {"time": -1})
    with pytest.raises(ValueError, match="bool"):
        validate_dataset_chunks(ds, {"time": True})
    with pytest.raises(ValueError, match="not present"):
        resolve_named_chunks(ds["sp"], ["time"], {"time": 2, "level": 2})

    # dispatch_dataset_variables defaults skip_error_types=() so ValueError propagates
    def _boom(_name: str, _da: xr.DataArray) -> xr.DataArray:
        raise ValueError("execution failure")

    with pytest.raises(ValueError, match="execution failure"):
        dispatch_dataset_variables(ds, transform_var=_boom, skip_non_horizontal=True)


@pytest.mark.parametrize("dask", [False, True], ids=["eager", "dask"])
def test_mixed_rank_dataset_chunks_latlon_apis(dask: bool) -> None:
    ds = _make_latlon_mixed_dataset(dask=dask)
    chunks = {"time": 2, "level": 2}

    # 1. horizontal_interpolate
    ref = fp.horizontal_interpolate(
        ds, source_grid=_SRC_LATLON, target_grid=_TGT_LATLON, method="bilinear"
    )
    got = fp.horizontal_interpolate(
        ds,
        source_grid=_SRC_LATLON,
        target_grid=_TGT_LATLON,
        method="bilinear",
        chunks=chunks,
    )
    _assert_datasets_close(got, ref)

    # 2. conservative_interpolate
    ref = fp.conservative_interpolate(
        ds, source_grid=_SRC_LATLON, target_grid=_TGT_LATLON
    )
    got = fp.conservative_interpolate(
        ds, source_grid=_SRC_LATLON, target_grid=_TGT_LATLON, chunks=chunks
    )
    _assert_datasets_close(got, ref)

    # 3. gridbox_statistics
    ref = fp.gridbox_statistics(
        ds, source_grid=_SRC_LATLON, target_grid=_TGT_LATLON, stat="mean"
    )
    got = fp.gridbox_statistics(
        ds, source_grid=_SRC_LATLON, target_grid=_TGT_LATLON, stat="mean", chunks=chunks
    )
    _assert_datasets_close(got, ref)

    # 4. knn_interpolate
    ref = fp.knn_interpolate(ds, source_grid=_SRC_LATLON, target_grid=_TGT_LATLON, k=4)
    got = fp.knn_interpolate(
        ds, source_grid=_SRC_LATLON, target_grid=_TGT_LATLON, k=4, chunks=chunks
    )
    _assert_datasets_close(got, ref)

    # 5. voronoi_interpolate
    ref = fp.voronoi_interpolate(ds, source_grid=_SRC_LATLON, target_grid=_TGT_LATLON)
    got = fp.voronoi_interpolate(
        ds, source_grid=_SRC_LATLON, target_grid=_TGT_LATLON, chunks=chunks
    )
    _assert_datasets_close(got, ref)

    # 6. restructure_interpolate
    ref = fp.restructure_interpolate(
        ds, source_grid=_SRC_LATLON, target_grid=_TGT_LATLON
    )
    got = fp.restructure_interpolate(
        ds, source_grid=_SRC_LATLON, target_grid=_TGT_LATLON, chunks=chunks
    )
    _assert_datasets_close(got, ref)

    # 7. regrid
    ref = fp.regrid(
        ds, source_grid=_SRC_LATLON, target_grid=_TGT_LATLON, method="bilinear"
    )
    got = fp.regrid(
        ds,
        source_grid=_SRC_LATLON,
        target_grid=_TGT_LATLON,
        method="bilinear",
        chunks=chunks,
    )
    _assert_datasets_close(got, ref)


@pytest.mark.parametrize("dask", [False, True], ids=["eager", "dask"])
def test_mixed_rank_dataset_chunks_healpix_and_caas(dask: bool) -> None:
    chunks = {"time": 2, "level": 2}
    ds_hp = _make_healpix_mixed_dataset(dask=dask)

    # 8. healpix_interpolate (H1 -> H2, target shape for 2D sp is (4, 48))
    ref_hp = fp.healpix_interpolate(ds_hp, source_grid=_SRC_HP, target_grid=_TGT_HP)
    got_hp = fp.healpix_interpolate(
        ds_hp, source_grid=_SRC_HP, target_grid=_TGT_HP, chunks=chunks
    )
    assert got_hp["sp"].shape == (4, 48)
    assert got_hp["t"].shape == (4, 3, 48)
    _assert_datasets_close(got_hp, ref_hp)

    # 9. healpix_reorder (H2 ring -> nested: non-trivial permutation of 48 pixels)
    ds_hp2 = _make_healpix_mixed_dataset(grid=_TGT_HP, dask=dask)
    ref_reord = fp.healpix_reorder(ds_hp2, grid=_TGT_HP, to_order="nested")
    got_reord = fp.healpix_reorder(
        ds_hp2, grid=_TGT_HP, to_order="nested", chunks=chunks
    )
    _assert_datasets_close(got_reord, ref_reord)
    assert not np.array_equal(
        got_reord["sp"].compute().values if dask else got_reord["sp"].values,
        ds_hp2["sp"].compute().values if dask else ds_hp2["sp"].values,
    )

    # 10. caas_filter (clamps 2D sp within bounds)
    ds_ll = _make_latlon_mixed_dataset(dask=dask)
    # Build a dataset with values spanning [0, 10] and clamp to [2, 8]
    ds_caas = xr.Dataset(
        {
            "t": (
                ("time", "level", "latitude", "longitude"),
                np.linspace(0.0, 10.0, ds_ll["t"].size, dtype=np.float64).reshape(
                    ds_ll["t"].shape
                ),
            ),
            "sp": (
                ("time", "latitude", "longitude"),
                np.linspace(0.0, 10.0, ds_ll["sp"].size, dtype=np.float64).reshape(
                    ds_ll["sp"].shape
                ),
            ),
        },
        coords=ds_ll.coords,
    )
    if dask:
        ds_caas = ds_caas.chunk({"time": 2, "level": 2})

    ref_caas = fp.caas_filter(ds_caas, grid=_SRC_LATLON, min_val=2.0, max_val=8.0)
    got_caas = fp.caas_filter(
        ds_caas, grid=_SRC_LATLON, min_val=2.0, max_val=8.0, chunks=chunks
    )
    _assert_datasets_close(got_caas, ref_caas)
    sp_vals = got_caas["sp"].compute().values if dask else got_caas["sp"].values
    assert float(sp_vals.min()) >= 2.0 - 1e-12
    assert float(sp_vals.max()) <= 8.0 + 1e-12


@pytest.mark.parametrize(
    "bad_chunks",
    [{"nonexistent": 2}, {"time": 0}, {"time": -2}, {"time": True}],
    ids=["unknown_dim", "zero", "negative", "bool"],
)
@pytest.mark.parametrize("dask", [False, True], ids=["eager", "dask"])
def test_invalid_chunks_rejected_across_all_apis(
    bad_chunks: dict[str, object], dask: bool
) -> None:
    ds_ll = _make_latlon_mixed_dataset(dask=dask)
    ds_hp = _make_healpix_mixed_dataset(dask=dask)

    with pytest.raises(ValueError):
        fp.horizontal_interpolate(
            ds_ll,
            source_grid=_SRC_LATLON,
            target_grid=_TGT_LATLON,
            chunks=bad_chunks,  # type: ignore[arg-type]
        )
    with pytest.raises(ValueError):
        fp.conservative_interpolate(
            ds_ll,
            source_grid=_SRC_LATLON,
            target_grid=_TGT_LATLON,
            chunks=bad_chunks,  # type: ignore[arg-type]
        )
    with pytest.raises(ValueError):
        fp.gridbox_statistics(
            ds_ll,
            source_grid=_SRC_LATLON,
            target_grid=_TGT_LATLON,
            stat="mean",
            chunks=bad_chunks,  # type: ignore[arg-type]
        )
    with pytest.raises(ValueError):
        fp.knn_interpolate(
            ds_ll,
            source_grid=_SRC_LATLON,
            target_grid=_TGT_LATLON,
            chunks=bad_chunks,  # type: ignore[arg-type]
        )
    with pytest.raises(ValueError):
        fp.voronoi_interpolate(
            ds_ll,
            source_grid=_SRC_LATLON,
            target_grid=_TGT_LATLON,
            chunks=bad_chunks,  # type: ignore[arg-type]
        )
    with pytest.raises(ValueError):
        fp.restructure_interpolate(
            ds_ll,
            source_grid=_SRC_LATLON,
            target_grid=_TGT_LATLON,
            chunks=bad_chunks,  # type: ignore[arg-type]
        )
    with pytest.raises(ValueError):
        fp.regrid(
            ds_ll,
            source_grid=_SRC_LATLON,
            target_grid=_TGT_LATLON,
            method="bilinear",
            chunks=bad_chunks,  # type: ignore[arg-type]
        )
    with pytest.raises(ValueError):
        fp.healpix_interpolate(
            ds_hp,
            source_grid=_SRC_HP,
            target_grid=_TGT_HP,
            chunks=bad_chunks,  # type: ignore[arg-type]
        )
    with pytest.raises(ValueError):
        fp.healpix_reorder(
            ds_hp,
            grid=_SRC_HP,
            to_order="nested",
            chunks=bad_chunks,  # type: ignore[arg-type]
        )
    with pytest.raises(ValueError):
        fp.caas_filter(
            ds_ll,
            grid=_SRC_LATLON,
            min_val=0.0,
            max_val=1e6,
            chunks=bad_chunks,  # type: ignore[arg-type]
        )


def test_single_dataarray_remains_strict_on_unknown_dim() -> None:
    ds_ll = _make_latlon_mixed_dataset()
    sp = ds_ll["sp"]
    with pytest.raises(ValueError, match="not present"):
        fp.horizontal_interpolate(
            sp,
            source_grid=_SRC_LATLON,
            target_grid=_TGT_LATLON,
            chunks={"time": 2, "level": 2},
        )
    with pytest.raises(ValueError, match="not present"):
        fp.conservative_interpolate(
            sp,
            source_grid=_SRC_LATLON,
            target_grid=_TGT_LATLON,
            chunks={"time": 2, "level": 2},
        )
    with pytest.raises(ValueError, match="not present"):
        fp.regrid(
            sp.chunk({"time": 2}),
            source_grid=_SRC_LATLON,
            target_grid=_TGT_LATLON,
            method="bilinear",
            chunks={"time": 2, "level": 2},
        )


def test_skip_non_horizontal_preserves_metadata_var() -> None:
    chunks = {"time": 2, "level": 2}
    ds_ll = _make_latlon_mixed_dataset(include_non_horiz=True)
    ds_hp = _make_healpix_mixed_dataset(include_non_horiz=True)

    for out in (
        fp.horizontal_interpolate(
            ds_ll,
            source_grid=_SRC_LATLON,
            target_grid=_TGT_LATLON,
            chunks=chunks,
            skip_non_horizontal=True,
        ),
        fp.conservative_interpolate(
            ds_ll,
            source_grid=_SRC_LATLON,
            target_grid=_TGT_LATLON,
            chunks=chunks,
            skip_non_horizontal=True,
        ),
        fp.gridbox_statistics(
            ds_ll,
            source_grid=_SRC_LATLON,
            target_grid=_TGT_LATLON,
            stat="mean",
            chunks=chunks,
            skip_non_horizontal=True,
        ),
        fp.knn_interpolate(
            ds_ll,
            source_grid=_SRC_LATLON,
            target_grid=_TGT_LATLON,
            chunks=chunks,
            skip_non_horizontal=True,
        ),
        fp.voronoi_interpolate(
            ds_ll,
            source_grid=_SRC_LATLON,
            target_grid=_TGT_LATLON,
            chunks=chunks,
            skip_non_horizontal=True,
        ),
        fp.restructure_interpolate(
            ds_ll,
            source_grid=_SRC_LATLON,
            target_grid=_TGT_LATLON,
            chunks=chunks,
            skip_non_horizontal=True,
        ),
        fp.caas_filter(
            ds_ll,
            grid=_SRC_LATLON,
            min_val=0.0,
            max_val=1e6,
            chunks=chunks,
            skip_non_horizontal=True,
        ),
        fp.regrid(
            ds_ll,
            source_grid=_SRC_LATLON,
            target_grid=_TGT_LATLON,
            method="bilinear",
            chunks=chunks,
            skip_non_horizontal=True,
        ),
    ):
        assert "time_bnds" in out.data_vars
        np.testing.assert_array_equal(
            out["time_bnds"].values, ds_ll["time_bnds"].values
        )

    for out_hp in (
        fp.healpix_interpolate(
            ds_hp,
            source_grid=_SRC_HP,
            target_grid=_TGT_HP,
            chunks=chunks,
            skip_non_horizontal=True,
        ),
        fp.healpix_reorder(
            ds_hp,
            grid=_SRC_HP,
            to_order="nested",
            chunks=chunks,
            skip_non_horizontal=True,
        ),
    ):
        assert "time_bnds" in out_hp.data_vars
        np.testing.assert_array_equal(
            out_hp["time_bnds"].values, ds_hp["time_bnds"].values
        )


def test_execution_value_errors_propagate_in_healpix_and_caas(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import fullpos.interpolation.conservative as cons_mod

    ds_hp = _make_healpix_mixed_dataset()
    ds_ll = _make_latlon_mixed_dataset()

    def _raise_exec_err(*_args: object, **_kwargs: object) -> object:
        raise ValueError("injected execution error")

    # caas_filter: execution ValueError must not be silently swallowed
    monkeypatch.setattr(cons_mod, "_execute_da_chunks_or_slabs", _raise_exec_err)
    with pytest.raises(ValueError, match="injected execution error"):
        fp.caas_filter(
            ds_ll,
            grid=_SRC_LATLON,
            min_val=0.0,
            max_val=1e6,
            skip_non_horizontal=True,
        )

    # healpix_reorder: execution ValueError must not be silently swallowed
    with pytest.raises(ValueError, match="injected execution error"):
        fp.healpix_reorder(
            ds_hp,
            grid=_SRC_HP,
            to_order="nested",
            skip_non_horizontal=True,
        )

    # healpix_interpolate: execution ValueError must not be silently swallowed
    with pytest.raises(ValueError, match="injected execution error"):
        fp.healpix_interpolate(
            ds_hp,
            source_grid=_SRC_HP,
            target_grid=_TGT_HP,
            skip_non_horizontal=True,
        )
