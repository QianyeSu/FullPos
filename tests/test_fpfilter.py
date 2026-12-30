from __future__ import annotations

import numpy as np
import pytest
import xarray as xr

from fullpos import (
    SpectralFilter,
    _fullpos_rs,
    filter_spectral_coefficients,
    fpfilter_profile,
    generic_spectral_filter,
    spectral_filter,
    spectral_fit,
    spectral_synthesis,
)
from fullpos.filters import (
    StretchedSpectralFilter,
    apply_stretched_filter,
    build_stretched_filter_matrix,
    level_specific_spectral_filter,
    spectral_filter_fused,
)
from fullpos.grids import parse_grid


def _synthetic_grid_batch(
    grid_name: str, nfield: int, *, dtype=np.float64
) -> np.ndarray:
    grid = parse_grid(grid_name)
    rng = np.random.default_rng(20260301 + grid.n + nfield)
    idx = np.arange(grid.size, dtype=np.float64)
    fields = []
    for f in range(nfield):
        phase = 0.7 * f + 0.3
        base = (
            260.0
            + 12.0 * np.sin(0.09 * idx + phase)
            + 5.0 * np.cos(0.31 * idx - 0.4 * phase)
            + 2.5 * np.sin(0.73 * idx + 1.1 * phase)
            + rng.normal(0.0, 0.5, size=grid.size)
        )
        fields.append(base)
    arr = np.stack(fields, axis=0)
    if not grid.is_reduced:
        arr = arr.reshape((nfield, grid.nlat, grid.work_nlon))
    return arr.astype(dtype, copy=False)


def _pl_for(grid_name: str) -> np.ndarray:
    grid = parse_grid(grid_name)
    if grid.pl is None:
        return np.full(grid.nlat, grid.work_nlon, dtype=np.int32)
    return np.asarray(grid.pl, dtype=np.int32)


@pytest.mark.parametrize("grid_name,ntrunc", [("F16", 15), ("O16", 15), ("O32", 31)])
@pytest.mark.parametrize(
    "filter_kwargs",
    [
        {"filter_kind": "truncation", "cutoff": 9},
        {"filter_kind": "gaussian", "cutoff": 10, "gaussian_exponent": 2.0},
        {
            "filter_kind": "low_pass",
            "cutoff": 8,
            "selectivity": 1.3,
            "low_pass_exponent": 0.9,
        },
    ],
)
def test_fused_diagonal_filter_matches_unfused_fit_weight_synthesis(
    grid_name: str,
    ntrunc: int,
    filter_kwargs: dict,
) -> None:
    values = _synthetic_grid_batch(grid_name, 4, dtype=np.float64)
    axis = -1 if grid_name.startswith("O") else (-2, -1)

    fused = generic_spectral_filter(
        values,
        grid=grid_name,
        ntrunc=ntrunc,
        axis=axis,
        chunk_size=2,
        **filter_kwargs,
    )

    coeffs = spectral_fit(
        values, grid=grid_name, ntrunc=ntrunc, axis=axis, chunk_size=2
    )
    if filter_kwargs["filter_kind"] == "truncation":
        profile = np.zeros(ntrunc + 1, dtype=np.float64)
        profile[: filter_kwargs["cutoff"] + 1] = 1.0
        filt = SpectralFilter.from_profile(profile)
        weighted = filt.apply_coefficients(coeffs)
    else:
        weighted = filter_spectral_coefficients(coeffs, ntrunc=ntrunc, **filter_kwargs)
    unfused = spectral_synthesis(weighted, grid=grid_name, ntrunc=ntrunc, chunk_size=2)

    assert fused.shape == values.shape
    assert fused.dtype == np.float64
    np.testing.assert_allclose(fused, unfused, rtol=1.0e-13, atol=1.0e-13)


def test_spectral_filter_and_filter_object_use_fused_path_with_exact_parity() -> None:
    values = _synthetic_grid_batch("F16", 3, dtype=np.float64)
    # 1. Pure triangular truncation via spectral_filter vs fit -> synthesis.
    trunc_out = spectral_filter(
        values, grid="F16", ntrunc=10, axis=(-2, -1), chunk_size=2
    )
    coeffs = spectral_fit(values, grid="F16", ntrunc=10, axis=(-2, -1), chunk_size=2)
    ref = spectral_synthesis(coeffs, grid="F16", ntrunc=10, chunk_size=2)
    assert float(np.max(np.abs(trunc_out - ref))) < 1.0e-13

    # 2. SpectralFilter object passed to generic_spectral_filter matches SpectralFilter.apply.
    filt = SpectralFilter.low_pass(15, cutoff=9, selectivity=1.5, exponent=0.8)
    fused_obj = generic_spectral_filter(
        values, grid="F16", filter_kind=filt, axis=(-2, -1), chunk_size=2
    )
    unfused_obj = filt.apply(values, grid="F16", axis=(-2, -1), chunk_size=2)
    assert float(np.max(np.abs(fused_obj - unfused_obj))) < 1.0e-13

    # 3. Custom weights passed to spectral_filter_fused with non-trailing axis order.
    custom_w = np.linspace(1.0, 0.05, 16, dtype=np.float64)
    transposed = np.transpose(values, (1, 0, 2))  # (lat, field, lon)
    out_t = spectral_filter_fused(
        transposed, grid="F16", weights=custom_w, axis=(0, 2), chunk_size=2
    )
    out_std = spectral_filter_fused(
        values, grid="F16", weights=custom_w, axis=(-2, -1), chunk_size=2
    )
    assert out_t.shape == transposed.shape
    assert float(np.max(np.abs(np.transpose(out_t, (1, 0, 2)) - out_std))) < 1.0e-13


def test_spectral_filter_xarray_preserves_metadata_and_history() -> None:
    values = _synthetic_grid_batch("O16", 2, dtype=np.float32)
    da = xr.DataArray(
        values,
        dims=("level", "values"),
        coords={"level": [100.0, 500.0]},
        name="t",
        attrs={"units": "K"},
    )
    out_da = spectral_filter(da, grid="O16", ntrunc=10, chunk_size=1)
    assert out_da.shape == da.shape
    assert out_da.dtype == np.float32
    assert out_da.attrs["units"] == "K"
    assert "fullpos regrid" in out_da.attrs["history"]
    assert "ntrunc=10" in out_da.attrs["history"]

    ds = xr.Dataset({"t": da, "scalar": ((), np.float32(3.0))})
    out_ds = spectral_filter(ds, grid="O16", ntrunc=10, chunk_size=1)
    assert out_ds["t"].shape == da.shape
    assert out_ds["scalar"].shape == ()
    assert "spectral_filter" in out_ds.attrs["history"]


def test_level_specific_spectral_filter_matches_per_level_reference_and_supports_4d_xarray() -> (
    None
):
    ntrunc = 15
    nlevels = 5
    # 4D array: (time=2, level=5, lat=32, lon=64)
    raw = _synthetic_grid_batch("F16", 2 * nlevels, dtype=np.float64).reshape(
        (2, nlevels, 32, 64)
    )

    # Stronger damping in upper levels (level 0) down to unfiltered surface (level 4).
    cutoffs = [4, 7, 10, 13, None]
    out_cutoffs = level_specific_spectral_filter(
        raw,
        grid="F16",
        ntrunc=ntrunc,
        cutoffs=cutoffs,
        filter_kind="gaussian",
        gaussian_exponent=2.5,
        level_axis=1,
        axis=(-2, -1),
        chunk_size=3,
    )
    assert out_cutoffs.shape == raw.shape
    assert out_cutoffs.dtype == np.float64

    # Build explicit 2D profile matrix matching `cutoffs` and verify exact parity.
    prof_2d = np.stack(
        [
            np.ones(ntrunc + 1, dtype=np.float64)
            if c is None
            else fpfilter_profile(
                ntrunc, kind="gaussian", cutoff=c, gaussian_exponent=2.5
            )
            for c in cutoffs
        ],
        axis=0,
    )
    out_profiles = level_specific_spectral_filter(
        raw,
        grid="F16",
        profiles=prof_2d,
        level_axis=1,
        axis=(-2, -1),
        chunk_size=3,
    )
    assert float(np.max(np.abs(out_cutoffs - out_profiles))) < 1.0e-14

    # Verify per-level parity against unfused fit -> weight[lev] -> synthesis (< 1e-13 relative).
    for t in range(2):
        for lev in range(nlevels):
            c = spectral_fit(raw[t, lev], grid="F16", ntrunc=ntrunc)
            filt = SpectralFilter.from_profile(prof_2d[lev])
            ref = spectral_synthesis(
                filt.apply_coefficients(c), grid="F16", ntrunc=ntrunc
            )
            np.testing.assert_allclose(
                out_cutoffs[t, lev], ref, rtol=1.0e-13, atol=1.0e-13
            )

    # Upper level (cutoff=4) must be smoother than unfiltered level (cutoff=None).
    assert float(np.std(out_cutoffs[0, 0])) < float(np.std(out_cutoffs[0, 4]))

    # xarray.DataArray with named level_axis and SpectralFilter list.
    da = xr.DataArray(
        raw,
        dims=("time", "level", "latitude", "longitude"),
        coords={"time": [0, 1], "level": [10, 50, 200, 500, 1000]},
        name="t",
        attrs={"units": "K"},
    )
    filt_list = [SpectralFilter.from_profile(prof_2d[lev]) for lev in range(nlevels)]
    out_da = level_specific_spectral_filter(
        da,
        grid="F16",
        filters=filt_list,
        level_axis="level",
        chunk_size=3,
    )
    assert isinstance(out_da, xr.DataArray)
    assert out_da.dims == da.dims
    assert out_da.attrs["units"] == "K"
    assert "level_specific_spectral_filter" in out_da.attrs["history"]
    assert float(np.max(np.abs(out_da.values - out_cutoffs))) < 1.0e-14


def test_stretched_filter_unit_rstret_matches_diagonal_matrix_and_grid_filter() -> None:
    nsmax = 15
    sfilt = build_stretched_filter_matrix(
        nsmax,
        rstret=1.0,
        filter_kind="low_pass",
        cutoff=9,
        selectivity=1.2,
        low_pass_exponent=1.0,
        max_deviation=1.0e-12,
    )
    assert isinstance(sfilt, StretchedSpectralFilter)
    assert sfilt.nsmax == nsmax
    assert sfilt.rstret == 1.0
    assert sfilt.max_deviation < 1.0e-13

    diag_profile = fpfilter_profile(
        nsmax, kind="low_pass", cutoff=9, selectivity=1.2, low_pass_exponent=1.0
    )
    for m in range(nsmax + 1):
        blk = sfilt.block(m)
        expected = np.diag(diag_profile[m:])
        assert blk.shape == (nsmax + 1 - m, nsmax + 1 - m)
        assert float(np.max(np.abs(blk - expected))) < 1.0e-13

    values = _synthetic_grid_batch("F16", 3, dtype=np.float64)
    diag_out = generic_spectral_filter(
        values,
        grid="F16",
        filter_kind="low_pass",
        ntrunc=nsmax,
        cutoff=9,
        selectivity=1.2,
        low_pass_exponent=1.0,
        axis=(-2, -1),
    )
    stret_grid = sfilt.apply(values, grid="F16", axis=(-2, -1))
    stret_inline = apply_stretched_filter(
        values,
        grid="F16",
        nsmax=nsmax,
        rstret=1.0,
        filter_kind="low_pass",
        cutoff=9,
        selectivity=1.2,
        low_pass_exponent=1.0,
        axis=(-2, -1),
    )
    assert float(np.max(np.abs(stret_grid - diag_out))) < 1.0e-13
    assert float(np.max(np.abs(stret_inline - diag_out))) < 1.0e-13


@pytest.mark.parametrize("rstret", [1.5, 2.0, 2.5])
def test_stretched_filter_gt_one_properties_and_fused_vs_spectral_parity(
    rstret: float,
) -> None:
    nsmax = 15
    sfilt = build_stretched_filter_matrix(
        nsmax,
        rstret=rstret,
        filter_kind="gaussian",
        cutoff=11,
        gaussian_exponent=2.0,
        max_deviation=1.0e-10,
    )
    assert sfilt.max_deviation < 1.0e-10
    assert sfilt.icmax >= int(np.ceil(nsmax * rstret))

    # 1. Constant field preserved exactly (F^(0)[:, 0] == e_0).
    b0 = sfilt.block(0)
    expected_e0 = np.zeros(nsmax + 1, dtype=np.float64)
    expected_e0[0] = 1.0
    assert float(np.max(np.abs(b0[:, 0] - expected_e0))) < 1.0e-11

    const_field = np.full((32, 64), 285.25, dtype=np.float64)
    const_out = sfilt.apply(const_field, grid="F16")
    assert float(np.max(np.abs(const_out - const_field))) < 1.0e-10

    # 2. Manual block matrix multiplication matches Rust SPOS apply_coefficients < 1e-14.
    values = _synthetic_grid_batch("F16", 3, dtype=np.float64)
    coeffs = spectral_fit(values, grid="F16", ntrunc=nsmax, axis=(-2, -1))
    filtered_coeffs = sfilt.apply_coefficients(coeffs)
    manual = np.zeros_like(coeffs)
    off = 0
    for m in range(nsmax + 1):
        n_deg = nsmax + 1 - m
        blk = sfilt.block(m)
        sl = coeffs[:, off : off + 2 * n_deg]
        re_in = sl[:, 0::2]
        im_in = sl[:, 1::2]
        manual[:, off : off + 2 * n_deg : 2] = re_in @ blk.T
        if m > 0:
            manual[:, off + 1 : off + 2 * n_deg : 2] = im_in @ blk.T
        off += 2 * n_deg
    assert float(np.max(np.abs(filtered_coeffs - manual))) < 1.0e-13

    # 3. Fused grid -> F^(m) -> grid matches unfused fit -> apply_coefficients -> synthesis (< 1e-13 rel).
    unfused = spectral_synthesis(filtered_coeffs, grid="F16", ntrunc=nsmax)
    fused_mat = apply_stretched_filter(
        values, sfilt, grid="F16", axis=(-2, -1), chunk_size=2
    )
    fused_inline = apply_stretched_filter(
        values,
        grid="F16",
        nsmax=nsmax,
        rstret=rstret,
        filter_kind="gaussian",
        cutoff=11,
        gaussian_exponent=2.0,
        axis=(-2, -1),
        chunk_size=2,
    )
    np.testing.assert_allclose(fused_mat, unfused, rtol=1.0e-13, atol=1.0e-13)
    np.testing.assert_allclose(fused_inline, unfused, rtol=1.0e-13, atol=1.0e-13)

    # 4. Monotonic spectral energy contraction under repeated application.
    e0 = float(np.sum(coeffs**2))
    e1 = float(np.sum(filtered_coeffs**2))
    e2 = float(np.sum(sfilt.apply_coefficients(filtered_coeffs) ** 2))
    assert e2 < e1 < e0


def test_stretched_filter_validation_errors() -> None:
    with pytest.raises(ValueError, match="rstret"):
        build_stretched_filter_matrix(8, rstret=0.5)

    # Tight kfpcmax at high stretching triggers OpenIFS DILAT_DEVIATION guard.
    with pytest.raises(RuntimeError, match="CPFPFILTER"):
        build_stretched_filter_matrix(
            15,
            rstret=2.5,
            filter_kind="gaussian",
            cutoff=10,
            kfpcmax=38,
            max_deviation=1.0e-12,
        )


def test_f32_f64_parity_and_fortran_contiguous_safety() -> None:
    grid_name = "O16"
    nsmax = 15
    pl = _pl_for(grid_name)
    vals_f64 = _synthetic_grid_batch(grid_name, 4, dtype=np.float64)
    vals_f32 = vals_f64.astype(np.float32)

    # 1. Fused diagonal f32 vs f64 parity + dtype preservation.
    diag_f64 = generic_spectral_filter(
        vals_f64, grid=grid_name, filter_kind="gaussian", ntrunc=nsmax, cutoff=10
    )
    diag_f32 = generic_spectral_filter(
        vals_f32, grid=grid_name, filter_kind="gaussian", ntrunc=nsmax, cutoff=10
    )
    assert diag_f32.dtype == np.float32
    assert diag_f64.dtype == np.float64
    np.testing.assert_allclose(
        diag_f32.astype(np.float64), diag_f64, rtol=1.0e-4, atol=5.0e-4
    )

    # 2. Level-specific f32 vs f64 parity.
    cutoffs = [4, 7, 10, 14]
    lvl_f64 = level_specific_spectral_filter(
        vals_f64, grid=grid_name, ntrunc=nsmax, cutoffs=cutoffs, filter_kind="low_pass"
    )
    lvl_f32 = level_specific_spectral_filter(
        vals_f32, grid=grid_name, ntrunc=nsmax, cutoffs=cutoffs, filter_kind="low_pass"
    )
    assert lvl_f32.dtype == np.float32
    np.testing.assert_allclose(
        lvl_f32.astype(np.float64), lvl_f64, rtol=1.0e-4, atol=5.0e-4
    )

    # 3. Stretched filter f32 vs f64 parity (spectral & grid).
    sfilt = build_stretched_filter_matrix(
        nsmax, rstret=1.8, filter_kind="gaussian", cutoff=10, gaussian_exponent=1.5
    )
    stret_f64 = sfilt.apply(vals_f64, grid=grid_name)
    stret_f32 = sfilt.apply(vals_f32, grid=grid_name)
    assert stret_f32.dtype == np.float32
    np.testing.assert_allclose(
        stret_f32.astype(np.float64), stret_f64, rtol=1.0e-4, atol=5.0e-4
    )

    c_f64 = spectral_fit(vals_f64, grid=grid_name, ntrunc=nsmax)
    c_f32 = c_f64.astype(np.float32)
    sc_f64 = sfilt.apply_coefficients(c_f64)
    sc_f32 = sfilt.apply_coefficients(c_f32)
    assert sc_f32.dtype == np.float32
    np.testing.assert_allclose(
        sc_f32.astype(np.float64), sc_f64, rtol=1.0e-4, atol=5.0e-4
    )

    # 4. Direct PyO3 F-contiguous input safety (must NEVER misread Fortran layout as C-order).
    w_2d = np.stack(
        [fpfilter_profile(nsmax, kind="gaussian", cutoff=c) for c in cutoffs], axis=0
    )
    vals_f_order = np.asfortranarray(vals_f64)
    w_f_order = np.asfortranarray(w_2d)
    assert not vals_f_order.flags["C_CONTIGUOUS"]
    assert not w_f_order.flags["C_CONTIGUOUS"]

    out_c = _fullpos_rs.spectral_filter_fused(vals_f64, pl, nsmax, w_2d)
    out_f = _fullpos_rs.spectral_filter_fused(vals_f_order, pl, nsmax, w_f_order)
    np.testing.assert_array_equal(out_f, out_c)

    sg_c = _fullpos_rs.apply_stretched_filter_grid(
        vals_f64, pl, nsmax, sfilt.packed_matrix
    )
    sg_f = _fullpos_rs.apply_stretched_filter_grid(
        vals_f_order, pl, nsmax, sfilt.packed_matrix
    )
    np.testing.assert_array_equal(sg_f, sg_c)

    sf_c = _fullpos_rs.stretched_filter_fused(
        vals_f64,
        pl,
        nsmax,
        1.8,
        filter_kind="gaussian",
        cutoff=10,
        gaussian_exponent=1.5,
    )
    sf_f = _fullpos_rs.stretched_filter_fused(
        vals_f_order,
        pl,
        nsmax,
        1.8,
        filter_kind="gaussian",
        cutoff=10,
        gaussian_exponent=1.5,
    )
    np.testing.assert_array_equal(sf_f, sf_c)

    c_f_order = np.asfortranarray(c_f64)
    assert not c_f_order.flags["C_CONTIGUOUS"]
    sp_c = _fullpos_rs.apply_stretched_filter_spectral(
        c_f64, nsmax, sfilt.packed_matrix
    )
    sp_f = _fullpos_rs.apply_stretched_filter_spectral(
        c_f_order, nsmax, sfilt.packed_matrix
    )
    np.testing.assert_array_equal(sp_f, sp_c)

    # 5. Cache clear must not break subsequent stretched filter calls.
    _fullpos_rs.clear_caches()
    sf_after_clear = _fullpos_rs.stretched_filter_fused(
        vals_f64,
        pl,
        nsmax,
        1.8,
        filter_kind="gaussian",
        cutoff=10,
        gaussian_exponent=1.5,
    )
    np.testing.assert_array_equal(sf_after_clear, sf_c)


def test_stretched_filter_packed_slice_matches_owned_f32_f64_and_chunked() -> None:
    grid_name = "O16"
    nsmax = 15
    pl = _pl_for(grid_name)
    sfilt = build_stretched_filter_matrix(
        nsmax,
        rstret=2.0,
        filter_kind="gaussian",
        cutoff=10,
        gaussian_exponent=1.8,
        max_deviation=1.0e-10,
    )
    filter_dict = {"nsmax": sfilt.nsmax, "packed_matrix": sfilt.packed_matrix}
    packed = sfilt.packed_matrix

    for dtype, rtol, atol in (
        (np.float64, 1.0e-11, 1.0e-12),
        (np.float32, 1.0e-5, 1.0e-5),
    ):
        vals = _synthetic_grid_batch(grid_name, 5, dtype=dtype)
        coeffs = spectral_fit(vals, grid=grid_name, ntrunc=nsmax)

        # Owned StretchedFilterMatrix fused grid reference via cached Rust matrix.
        owned_grid = _fullpos_rs.stretched_filter_fused(
            vals,
            pl,
            nsmax,
            2.0,
            filter_kind="gaussian",
            cutoff=10,
            gaussian_exponent=1.8,
        )
        # Raw packed_matrix PyO3 grid entry point.
        packed_grid = _fullpos_rs.apply_stretched_filter_grid(vals, pl, nsmax, packed)
        assert packed_grid.dtype == dtype
        np.testing.assert_allclose(packed_grid, owned_grid, rtol=rtol, atol=atol)

        # Chunked Python apply_stretched_filter via StretchedSpectralFilter and plain dict.
        for chunk_size in (1, 2, None):
            out_obj = apply_stretched_filter(
                vals, sfilt, grid=grid_name, chunk_size=chunk_size
            )
            out_dict = apply_stretched_filter(
                vals, filter_dict, grid=grid_name, chunk_size=chunk_size
            )
            assert out_obj.dtype == dtype
            assert out_dict.dtype == dtype
            np.testing.assert_allclose(out_obj, owned_grid, rtol=rtol, atol=atol)
            np.testing.assert_allclose(out_dict, owned_grid, rtol=rtol, atol=atol)

        # Spectral-space packed-slice path matches raw PyO3, dict, and chunked calls.
        raw_spec = _fullpos_rs.apply_stretched_filter_spectral(coeffs, nsmax, packed)
        assert raw_spec.dtype == dtype
        unfused_grid = spectral_synthesis(raw_spec, grid=grid_name, ntrunc=nsmax)
        np.testing.assert_allclose(
            unfused_grid,
            owned_grid,
            rtol=rtol if dtype is np.float64 else 1.0e-4,
            atol=atol if dtype is np.float64 else 5.0e-4,
        )
        for chunk_size in (1, 2, None):
            spec_obj = apply_stretched_filter(coeffs, sfilt, chunk_size=chunk_size)
            spec_dict = apply_stretched_filter(
                coeffs, filter_dict, chunk_size=chunk_size
            )
            assert spec_obj.dtype == dtype
            assert spec_dict.dtype == dtype
            np.testing.assert_allclose(spec_obj, raw_spec, rtol=rtol, atol=atol)
            np.testing.assert_allclose(spec_dict, raw_spec, rtol=rtol, atol=atol)

    # Validation error preserved for malformed packed_matrix length.
    bad_packed = packed[:-1].copy()
    vals_1 = _synthetic_grid_batch(grid_name, 1, dtype=np.float64)
    coeffs_1 = spectral_fit(vals_1, grid=grid_name, ntrunc=nsmax)
    with pytest.raises(ValueError, match="packed filter elements"):
        _fullpos_rs.apply_stretched_filter_spectral(coeffs_1, nsmax, bad_packed)
    with pytest.raises(ValueError, match="packed filter elements"):
        _fullpos_rs.apply_stretched_filter_grid(vals_1, pl, nsmax, bad_packed)
