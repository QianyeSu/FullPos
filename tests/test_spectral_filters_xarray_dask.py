"""Regression tests for unified xarray and lazy Dask dispatch in spectral filters."""

from __future__ import annotations

from typing import Any

import dask
import dask.array as dask_da
import numpy as np
import pytest
import xarray as xr
from dask.callbacks import Callback

from fullpos import (
    apply_stretched_filter,
    build_stretched_filter_matrix,
    generic_spectral_filter,
    spectral_filter_fused,
    spectral_fit,
)
from fullpos._xarray_compat import is_dask_array, is_dask_xarray
from fullpos.grids import parse_grid
from fullpos.interpolation._grid_utils import _target_horiz_coords


class _ComputeCounter:
    """Dask callback + delayed producer tracker verifying zero eager computes."""

    def __init__(self) -> None:
        self.scheduler_starts = 0
        self.producer_calls = 0
        counter = self

        class _Cb(Callback):
            def _start(self, dsk: Any) -> None:
                counter.scheduler_starts += 1

        self._cb = _Cb()

    def __enter__(self) -> _ComputeCounter:
        self._cb.__enter__()
        return self

    def __exit__(self, *args: Any) -> None:
        self._cb.__exit__(*args)

    def make_dask_array(self, arr: np.ndarray, chunks: tuple[int, ...]) -> Any:
        arr_np = np.asarray(arr)

        def _produce() -> np.ndarray:
            self.producer_calls += 1
            return arr_np.copy()

        d_arr = dask_da.from_delayed(
            dask.delayed(_produce)(),
            shape=arr_np.shape,
            dtype=arr_np.dtype,
        )
        return d_arr.rechunk(chunks)


def _sample_regular_grid_data(
    grid_name: str = "F8", n_lead: int = 3, *, dtype: Any = np.float64
) -> np.ndarray:
    grid = parse_grid(grid_name)
    rng = np.random.default_rng(20260401 + grid.n + n_lead)
    return rng.normal(280.0, 5.0, size=(n_lead, grid.nlat, grid.work_nlon)).astype(
        dtype
    )


def _make_grid_da(
    values: Any,
    *,
    grid_name: str = "F8",
    with_grib_attrs: bool = False,
    name: str = "t",
) -> xr.DataArray:
    grid = parse_grid(grid_name)
    attrs: dict[str, Any] = {"units": "K", "long_name": "Temperature"}
    if with_grib_attrs:
        attrs.update(grid.to_grib_attrs())
    hdims, hcoords = _target_horiz_coords(grid)
    coords: dict[str, Any] = {
        "level": np.arange(1, values.shape[0] + 1, dtype=np.int64),
    }
    coords.update(hcoords)
    return xr.DataArray(
        values,
        dims=("level", *hdims),
        coords=coords,
        name=name,
        attrs=attrs,
    )


# ---------------------------------------------------------------------------
# 1. spectral_filter_fused: lazy Dask DataArray, Dataset, grid=None, keep_attrs
# ---------------------------------------------------------------------------


def test_spectral_filter_fused_dask_dataarray_strictly_lazy_and_attrs() -> None:
    raw = _sample_regular_grid_data("F8", n_lead=3)
    da_eager = _make_grid_da(raw, grid_name="F8", with_grib_attrs=True)

    eager_out = spectral_filter_fused(
        da_eager, grid="F8", ntrunc=5, filter_kind="gaussian", cutoff=4
    )
    assert isinstance(eager_out, xr.DataArray)
    assert eager_out.dims == da_eager.dims
    assert eager_out.attrs["units"] == "K"
    assert "spectral_filter_fused" in eager_out.attrs["history"]

    # Lazy Dask DataArray with zero computes during graph build
    counter = _ComputeCounter()
    with counter:
        d_vals = counter.make_dask_array(raw, chunks=(1, 16, 32))
        da_lazy = _make_grid_da(d_vals, grid_name="F8", with_grib_attrs=True)
        out_lazy = spectral_filter_fused(
            da_lazy, grid=None, ntrunc=5, filter_kind="gaussian", cutoff=4
        )
        assert isinstance(out_lazy, xr.DataArray)
        assert is_dask_xarray(out_lazy)
        assert counter.scheduler_starts == 0
        assert counter.producer_calls == 0
        computed = out_lazy.compute()

    assert counter.scheduler_starts == 1
    assert counter.producer_calls >= 1
    assert computed.dims == da_eager.dims
    assert computed.attrs["units"] == "K"
    assert "spectral_filter_fused" in computed.attrs["history"]
    np.testing.assert_allclose(
        computed.values, eager_out.values, rtol=1e-13, atol=1e-13
    )

    # keep_attrs=False produces empty attrs with no history
    out_no_attrs = spectral_filter_fused(
        da_lazy,
        grid="F8",
        ntrunc=5,
        filter_kind="gaussian",
        cutoff=4,
        keep_attrs=False,
    )
    assert isinstance(out_no_attrs, xr.DataArray)
    assert is_dask_xarray(out_no_attrs)
    assert out_no_attrs.attrs == {}


def test_spectral_filter_fused_2d_per_field_weights_dask_dataarray() -> None:
    raw = _sample_regular_grid_data("F8", n_lead=3)
    ntrunc = 5
    weights_2d = np.stack(
        [
            np.linspace(1.0, 0.2, ntrunc + 1),
            np.linspace(1.0, 0.5, ntrunc + 1),
            np.linspace(1.0, 0.8, ntrunc + 1),
        ],
        axis=0,
    )
    ref = spectral_filter_fused(raw, grid="F8", ntrunc=ntrunc, weights=weights_2d)

    counter = _ComputeCounter()
    with counter:
        d_vals = counter.make_dask_array(raw, chunks=(1, 16, 32))
        da_lazy = _make_grid_da(d_vals, grid_name="F8")
        out_lazy = spectral_filter_fused(
            da_lazy, grid="F8", ntrunc=ntrunc, weights=weights_2d
        )
        assert isinstance(out_lazy, xr.DataArray)
        assert is_dask_xarray(out_lazy)
        assert counter.scheduler_starts == 0
        assert counter.producer_calls == 0
        computed = out_lazy.compute()

    np.testing.assert_allclose(computed.values, ref, rtol=1e-13, atol=1e-13)


def test_spectral_filter_fused_dataset_dispatch_and_grid_required_for_raw() -> None:
    raw_t = _sample_regular_grid_data("F8", n_lead=2)
    raw_q = _sample_regular_grid_data("F8", n_lead=2) * 1e-3
    da_t = _make_grid_da(raw_t, grid_name="F8", with_grib_attrs=True, name="t")
    da_q = _make_grid_da(raw_q, grid_name="F8", with_grib_attrs=True, name="q")
    aux = xr.DataArray(
        np.array([100.0, 200.0]), dims=("level",), attrs={"units": "hPa"}
    )

    ds = xr.Dataset(
        {"t": da_t, "q": da_q, "aux": aux},
        attrs={"title": "test-ds"},
    ).chunk({"level": 1})

    # Dataset with grid=None (inferred from GRIB attrs), lazy Dask, mixed vars
    out_ds = spectral_filter_fused(ds, grid=None, ntrunc=5)
    assert isinstance(out_ds, xr.Dataset)
    assert is_dask_array(out_ds["t"].data)
    assert is_dask_array(out_ds["q"].data)
    assert out_ds.attrs["title"] == "test-ds"
    assert "spectral_filter_fused" in out_ds.attrs["history"]
    assert "spectral_filter_fused" in out_ds["t"].attrs["history"]
    np.testing.assert_allclose(out_ds["aux"].values, aux.values)

    # variables selection keeps unselected variable intact
    out_sel = spectral_filter_fused(ds, grid="F8", ntrunc=5, variables=["t"])
    np.testing.assert_allclose(out_sel["q"].compute().values, raw_q)
    assert not np.allclose(out_sel["t"].compute().values, raw_t)

    # keep_attrs=False empties Dataset and variable attrs
    out_no_attrs = spectral_filter_fused(ds, grid="F8", ntrunc=5, keep_attrs=False)
    assert out_no_attrs.attrs == {}
    assert out_no_attrs["t"].attrs == {}
    assert out_no_attrs["aux"].attrs == {}

    # skip_non_horizontal=False raises on non-horizontal variable
    with pytest.raises(ValueError):
        spectral_filter_fused(ds, grid="F8", ntrunc=5, skip_non_horizontal=False)

    # grid=None raises ValueError for raw NumPy and raw Dask arrays
    with pytest.raises(ValueError, match="grid is required"):
        spectral_filter_fused(raw_t, ntrunc=5)
    with pytest.raises(ValueError, match="grid is required"):
        spectral_filter_fused(dask_da.from_array(raw_t, chunks=(1, 16, 32)), ntrunc=5)


# ---------------------------------------------------------------------------
# 2. generic_spectral_filter: lazy Dask DataArray, Dataset, grid=None, keep_attrs
# ---------------------------------------------------------------------------


def test_generic_spectral_filter_xarray_dask_dataset_and_attrs() -> None:
    raw = _sample_regular_grid_data("F8", n_lead=2)
    da_eager = _make_grid_da(raw, grid_name="F8", with_grib_attrs=True)
    ref_np = generic_spectral_filter(
        raw, grid="F8", filter_kind="low_pass", ntrunc=6, cutoff=4
    )

    counter = _ComputeCounter()
    with counter:
        d_vals = counter.make_dask_array(raw, chunks=(1, 16, 32))
        da_lazy = _make_grid_da(d_vals, grid_name="F8", with_grib_attrs=True)
        out_lazy = generic_spectral_filter(
            da_lazy, grid=None, filter_kind="low_pass", ntrunc=6, cutoff=4
        )
        assert isinstance(out_lazy, xr.DataArray)
        assert is_dask_xarray(out_lazy)
        assert counter.scheduler_starts == 0
        assert counter.producer_calls == 0
        computed = out_lazy.compute()

    assert counter.scheduler_starts == 1
    assert computed.attrs["units"] == "K"
    assert "generic_spectral_filter" in computed.attrs["history"]
    np.testing.assert_allclose(computed.values, ref_np, rtol=1e-13, atol=1e-13)

    # keep_attrs=False
    out_no_attrs = generic_spectral_filter(
        da_eager,
        grid="F8",
        filter_kind="low_pass",
        ntrunc=6,
        cutoff=4,
        keep_attrs=False,
    )
    assert out_no_attrs.attrs == {}

    # Dataset dispatch
    ds = xr.Dataset(
        {
            "t": da_eager,
            "scalar": ((), np.float64(42.0), {"note": "aux"}),
        },
        attrs={"source": "unit-test"},
    ).chunk({"level": 1})

    out_ds = generic_spectral_filter(ds, grid=None, filter_kind="gaussian", ntrunc=6)
    assert isinstance(out_ds, xr.Dataset)
    assert is_dask_array(out_ds["t"].data)
    assert out_ds.attrs["source"] == "unit-test"
    assert "generic_spectral_filter" in out_ds.attrs["history"]
    assert float(out_ds["scalar"].values) == 42.0

    out_ds_no_attrs = generic_spectral_filter(
        ds, grid="F8", filter_kind="gaussian", ntrunc=6, keep_attrs=False
    )
    assert out_ds_no_attrs.attrs == {}
    assert out_ds_no_attrs["t"].attrs == {}
    assert out_ds_no_attrs["scalar"].attrs == {}

    # Raw array with grid=None raises ValueError
    with pytest.raises(ValueError, match="grid is required"):
        generic_spectral_filter(raw, filter_kind="gaussian", ntrunc=6)


# ---------------------------------------------------------------------------
# 3. apply_stretched_filter: dual-mode (grid + spectral), lazy Dask, Dataset, attrs
# ---------------------------------------------------------------------------


def test_apply_stretched_filter_grid_mode_dask_dataarray_and_dataset() -> None:
    raw = _sample_regular_grid_data("F8", n_lead=2)
    sfilt = build_stretched_filter_matrix(
        6, rstret=1.2, filter_kind="gaussian", cutoff=4
    )
    ref_mat = apply_stretched_filter(raw, sfilt, grid="F8")
    ref_inline = apply_stretched_filter(
        raw, grid="F8", nsmax=6, rstret=1.2, filter_kind="gaussian", cutoff=4
    )

    # 1. Lazy Dask DataArray with explicit grid + filter_matrix
    counter = _ComputeCounter()
    with counter:
        d_vals = counter.make_dask_array(raw, chunks=(1, 16, 32))
        da_lazy = _make_grid_da(d_vals, grid_name="F8", with_grib_attrs=True)
        out_lazy = apply_stretched_filter(da_lazy, sfilt, grid="F8")
        assert isinstance(out_lazy, xr.DataArray)
        assert is_dask_xarray(out_lazy)
        assert counter.scheduler_starts == 0
        assert counter.producer_calls == 0
        computed = out_lazy.compute()

    assert counter.scheduler_starts == 1
    assert computed.attrs["units"] == "K"
    assert "apply_stretched_filter" in computed.attrs["history"]
    np.testing.assert_allclose(computed.values, ref_mat, rtol=1e-13, atol=1e-13)

    # 2. Lazy Dask DataArray with grid=None (inferred from GRIB attrs) + inline rstret
    counter_inferred = _ComputeCounter()
    with counter_inferred:
        d_vals2 = counter_inferred.make_dask_array(raw, chunks=(1, 16, 32))
        da_inferred = _make_grid_da(d_vals2, grid_name="F8", with_grib_attrs=True)
        out_inferred = apply_stretched_filter(
            da_inferred,
            grid=None,
            nsmax=6,
            rstret=1.2,
            filter_kind="gaussian",
            cutoff=4,
        )
        assert isinstance(out_inferred, xr.DataArray)
        assert is_dask_xarray(out_inferred)
        assert counter_inferred.scheduler_starts == 0
        assert counter_inferred.producer_calls == 0
        computed_inferred = out_inferred.compute()

    np.testing.assert_allclose(
        computed_inferred.values, ref_inline, rtol=1e-13, atol=1e-13
    )

    # 3. keep_attrs=False on DataArray
    out_no_attrs = apply_stretched_filter(
        da_inferred, sfilt, grid="F8", keep_attrs=False
    )
    assert out_no_attrs.attrs == {}

    # 4. Dataset dispatch (grid mode, lazy Dask, mixed vars, variables, keep_attrs)
    ds = xr.Dataset(
        {
            "t": _make_grid_da(raw, grid_name="F8", with_grib_attrs=True, name="t"),
            "q": _make_grid_da(
                raw * 0.5, grid_name="F8", with_grib_attrs=True, name="q"
            ),
            "aux": (("level",), np.array([1.0, 2.0]), {"units": "1"}),
        },
        attrs={"source": "stretched-grid-ds"},
    ).chunk({"level": 1})

    out_ds = apply_stretched_filter(ds, sfilt, grid=None)
    assert isinstance(out_ds, xr.Dataset)
    assert is_dask_array(out_ds["t"].data)
    assert is_dask_array(out_ds["q"].data)
    assert out_ds.attrs["source"] == "stretched-grid-ds"
    assert "apply_stretched_filter" in out_ds.attrs["history"]
    np.testing.assert_allclose(
        out_ds["t"].compute().values, ref_mat, rtol=1e-13, atol=1e-13
    )
    np.testing.assert_allclose(out_ds["aux"].values, np.array([1.0, 2.0]))

    out_ds_sel = apply_stretched_filter(ds, sfilt, grid="F8", variables=["t"])
    np.testing.assert_allclose(out_ds_sel["q"].compute().values, raw * 0.5)

    out_ds_no_attrs = apply_stretched_filter(ds, sfilt, grid="F8", keep_attrs=False)
    assert out_ds_no_attrs.attrs == {}
    assert out_ds_no_attrs["t"].attrs == {}
    assert out_ds_no_attrs["aux"].attrs == {}


def test_apply_stretched_filter_spectral_mode_dask_dataarray_and_dataset() -> None:
    raw = _sample_regular_grid_data("F8", n_lead=3)
    nsmax = 6
    coeffs = spectral_fit(raw, grid="F8", ntrunc=nsmax)
    sfilt = build_stretched_filter_matrix(
        nsmax, rstret=1.2, filter_kind="gaussian", cutoff=4
    )
    ref_spec = apply_stretched_filter(coeffs, sfilt)

    # 1. Lazy Dask DataArray of spectral coefficients (grid=None, no grid metadata)
    counter = _ComputeCounter()
    with counter:
        d_coeffs = counter.make_dask_array(coeffs, chunks=(1, coeffs.shape[-1]))
        da_spec = xr.DataArray(
            d_coeffs,
            dims=("level", "spectral"),
            coords={"level": [1, 2, 3]},
            name="vo",
            attrs={"units": "s**-1"},
        )
        out_spec = apply_stretched_filter(da_spec, sfilt, grid=None)
        assert isinstance(out_spec, xr.DataArray)
        assert is_dask_xarray(out_spec)
        assert counter.scheduler_starts == 0
        assert counter.producer_calls == 0
        computed = out_spec.compute()

    assert counter.scheduler_starts == 1
    assert counter.producer_calls >= 1
    assert computed.dims == ("level", "spectral")
    assert computed.attrs["units"] == "s**-1"
    assert "apply_stretched_filter" in computed.attrs["history"]
    np.testing.assert_allclose(computed.values, ref_spec, rtol=1e-13, atol=1e-13)

    # 2. keep_attrs=False in spectral mode
    out_no_attrs = apply_stretched_filter(da_spec, sfilt, grid=None, keep_attrs=False)
    assert isinstance(out_no_attrs, xr.DataArray)
    assert is_dask_xarray(out_no_attrs)
    assert out_no_attrs.attrs == {}

    # 3. Dataset in spectral-coefficient mode with non-matching auxiliary variable
    ds_spec = xr.Dataset(
        {
            "vo": (("level", "spectral"), coeffs, {"units": "s**-1"}),
            "aux": (("level",), np.array([10.0, 20.0, 30.0]), {"units": "hPa"}),
        },
        coords={"level": [1, 2, 3]},
        attrs={"source": "spectral-ds"},
    ).chunk({"level": 1})

    out_ds = apply_stretched_filter(ds_spec, sfilt, grid=None)
    assert isinstance(out_ds, xr.Dataset)
    assert is_dask_array(out_ds["vo"].data)
    assert out_ds.attrs["source"] == "spectral-ds"
    assert "apply_stretched_filter" in out_ds.attrs["history"]
    np.testing.assert_allclose(
        out_ds["vo"].compute().values, ref_spec, rtol=1e-13, atol=1e-13
    )
    np.testing.assert_allclose(out_ds["aux"].values, np.array([10.0, 20.0, 30.0]))

    out_ds_no_attrs = apply_stretched_filter(
        ds_spec, sfilt, grid=None, keep_attrs=False
    )
    assert out_ds_no_attrs.attrs == {}
    assert out_ds_no_attrs["vo"].attrs == {}
    assert out_ds_no_attrs["aux"].attrs == {}


def test_raw_numpy_and_dask_arrays_preserve_types_and_dtypes() -> None:
    raw32 = _sample_regular_grid_data("F8", n_lead=2, dtype=np.float32)
    sfilt = build_stretched_filter_matrix(6, rstret=1.2)
    coeffs32 = spectral_fit(raw32, grid="F8", ntrunc=6)

    out_fused_np = spectral_filter_fused(raw32, grid="F8", ntrunc=6)
    assert isinstance(out_fused_np, np.ndarray)
    assert out_fused_np.dtype == np.float32

    out_gen_np = generic_spectral_filter(raw32, grid="F8", ntrunc=6)
    assert isinstance(out_gen_np, np.ndarray)
    assert out_gen_np.dtype == np.float32

    out_str_grid_np = apply_stretched_filter(raw32, sfilt, grid="F8")
    assert isinstance(out_str_grid_np, np.ndarray)
    assert out_str_grid_np.dtype == np.float32

    out_str_spec_np = apply_stretched_filter(coeffs32, sfilt)
    assert isinstance(out_str_spec_np, np.ndarray)
    assert out_str_spec_np.dtype == np.float32

    raw_d = dask_da.from_array(raw32, chunks=(1, 16, 32))
    coeffs_d = dask_da.from_array(coeffs32, chunks=(1, coeffs32.shape[-1]))
    assert is_dask_array(spectral_filter_fused(raw_d, grid="F8", ntrunc=6))
    assert is_dask_array(generic_spectral_filter(raw_d, grid="F8", ntrunc=6))
    assert is_dask_array(apply_stretched_filter(raw_d, sfilt, grid="F8"))
    assert is_dask_array(apply_stretched_filter(coeffs_d, sfilt))
