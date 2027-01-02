"""Contract tests for horizontal footprint method normalization and pointwise zero table bytes."""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import pytest

import fullpos as fp
import fullpos.interpolation.conservative as conservative_mod
from fullpos import _fullpos_rs as rs
from fullpos._resource_budget import OperatorCostProfile
from fullpos.errors import FullposFallbackWarning
from fullpos.grids import parse_grid


@pytest.mark.parametrize(
    ("operator_name", "expected_canonical"),
    [
        ("horizontal_bilinear", "bilinear"),
        ("horizontal_quadratic12", "quadratic12"),
        ("horizontal_quadratic12_monotonic", "quadratic12_monotonic"),
        ("horizontal_cubic_qm", "cubic_qm"),
        ("horizontal_weno", "weno"),
        ("horizontal_nearest", "nearest"),
        ("horizontal_average", "average"),
        ("horizontal_masked", "masked"),
        ("horizontal_conservative", "conservative"),
        ("horizontal_conservative_2nd", "conservative_2nd"),
        ("regridder_vector_bilinear", "bilinear"),
        ("regridder_vector_quadratic12", "quadratic12"),
        ("regridder_vector_cubic_qm", "cubic_qm"),
        ("regridder_vector_conservative", "conservative"),
        ("mass_weighted_conservative", "conservative"),
        ("mass_weighted_conservative_2nd", "conservative_2nd"),
        ("gridbox:mean", "conservative"),
        ("gridbox:weighted_mean", "conservative"),
        ("gridbox:quantile(0.5)", "conservative"),
        ("healpix_bilinear", "healpix"),
        ("healpix_nearest", "healpix"),
        ("healpix_conservative", "healpix"),
        ("voronoi:mean", "voronoi"),
        ("voronoi:sum", "voronoi"),
        ("voronoi", "voronoi"),
        ("bilinear", "bilinear"),
        ("conservative", "conservative"),
        ("conservative_2nd", "conservative_2nd"),
        ("knn", "knn"),
        ("nearest_lsm", "nearest_lsm"),
        ("fe", "fe"),
        ("restructure", "restructure"),
        ("healpix", "healpix"),
    ],
)
def test_normalize_horiz_footprint_method_accepted_by_native_probe(
    operator_name: str, expected_canonical: str
) -> None:
    normalized = conservative_mod._normalize_horiz_footprint_method(operator_name)
    assert normalized == expected_canonical
    native_bytes = rs.horizontal_plan_footprint_bytes(64, 32, normalized)
    assert isinstance(native_bytes, int)
    assert native_bytes > 0


@pytest.mark.parametrize(
    "unmapped_name",
    [
        "horizontal",
        "horizontal_unknown_method",
        "regridder_vector_unknown_method",
        "uv_to_cartesian_3d",
        "cartesian_3d_to_uv",
        "rotate_field",
        "caas_filter",
        "healpix_reorder",
        "bogus_operator",
    ],
)
def test_unmapped_or_pointwise_names_still_fail_in_native_probe(
    unmapped_name: str,
) -> None:
    normalized = conservative_mod._normalize_horiz_footprint_method(unmapped_name)
    with pytest.raises(ValueError, match="unsupported horizontal method"):
        rs.horizontal_plan_footprint_bytes(64, 32, normalized)

    with pytest.warns(FullposFallbackWarning, match="ValueError"):
        profile = conservative_mod._build_horiz_operator_profile(
            unmapped_name, n_src=64, n_tgt=32, itemsize=8
        )
    assert profile.name == unmapped_name
    assert profile.fixed_table_bytes == max(32 * 48, 64 * 8)


def test_build_horiz_operator_profile_preserves_descriptive_name_and_uses_native_bytes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    real_load = conservative_mod._load_native_fn
    probe_calls: list[tuple[int, int, str, int]] = []

    def _spy_load(fn_name: str) -> Any:
        fn = real_load(fn_name)
        if fn_name != "horizontal_plan_footprint_bytes":
            return fn

        def _wrapped(
            n_src: int, n_tgt: int, method: str, *args: Any, **kwargs: Any
        ) -> int:
            res = int(fn(n_src, n_tgt, method, *args, **kwargs))
            probe_calls.append((n_src, n_tgt, method, res))
            return res

        return _wrapped

    monkeypatch.setattr(conservative_mod, "_load_native_fn", _spy_load)

    cases = [
        ("horizontal_bilinear", "bilinear"),
        ("regridder_vector_bilinear", "bilinear"),
        ("mass_weighted_conservative", "conservative"),
        ("mass_weighted_conservative_2nd", "conservative_2nd"),
        ("gridbox:quantile(0.5)", "conservative"),
        ("healpix_bilinear", "healpix"),
        ("voronoi:mean", "voronoi"),
    ]
    with warnings.catch_warnings():
        warnings.simplefilter("error", FullposFallbackWarning)
        for op_name, expected_method in cases:
            probe_calls.clear()
            prof = conservative_mod._build_horiz_operator_profile(
                op_name, n_src=128, n_tgt=64, itemsize=8
            )
            assert prof.name == op_name
            assert len(probe_calls) == 1
            assert probe_calls[0][:3] == (128, 64, expected_method)
            assert prof.fixed_table_bytes == probe_calls[0][3]


def test_resolve_horiz_slab_size_default_operator_name_has_no_fallback() -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error", FullposFallbackWarning)
        with fp.resource_budget(
            slab_min_chunk_bytes=1024,
            slab_target_bytes=4096,
            slab_min_levels=1,
            slab_max_levels=4,
        ):
            eff_k = conservative_mod._resolve_horiz_slab_size(
                8,
                n_src=128,
                n_tgt=64,
                itemsize=8,
                chunk_size="auto",
                rust_self_chunked=False,
            )
    assert 1 <= eff_k <= 4


def _install_profile_and_probe_spies(
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[list[OperatorCostProfile], list[tuple[int, int, str, int]]]:
    profiles: list[OperatorCostProfile] = []
    probe_calls: list[tuple[int, int, str, int]] = []

    real_build = conservative_mod._build_horiz_operator_profile
    real_load = conservative_mod._load_native_fn

    def _spy_build(*args: Any, **kwargs: Any) -> OperatorCostProfile:
        prof = real_build(*args, **kwargs)
        profiles.append(prof)
        return prof

    def _spy_load(fn_name: str) -> Any:
        fn = real_load(fn_name)
        if fn_name != "horizontal_plan_footprint_bytes":
            return fn

        def _wrapped(
            n_src: int, n_tgt: int, method: str, *args: Any, **kwargs: Any
        ) -> int:
            res = int(fn(n_src, n_tgt, method, *args, **kwargs))
            probe_calls.append((n_src, n_tgt, method, res))
            return res

        return _wrapped

    monkeypatch.setattr(conservative_mod, "_build_horiz_operator_profile", _spy_build)
    monkeypatch.setattr(conservative_mod, "_load_native_fn", _spy_load)
    return profiles, probe_calls


def _make_view(arr: np.ndarray, mode: str) -> np.ndarray:
    if mode == "budget":
        assert arr.flags.c_contiguous
        return arr
    # Double along axis 0 and slice with stride 2 to produce a non-contiguous view
    doubled = np.repeat(arr, 2, axis=0)
    view = doubled[::2]
    assert not view.flags.c_contiguous
    assert view.shape == arr.shape
    return view


@pytest.mark.parametrize("mode", ["budget", "non_contiguous"])
def test_all_plan_backed_entrypoints_use_native_footprint_without_fallback(
    monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    profiles, probe_calls = _install_profile_and_probe_spies(monkeypatch)
    rng = np.random.default_rng(12345)

    f4 = parse_grid("F4")
    h4 = parse_grid("H4")
    f4_shape = (f4.nlat, f4.work_nlon)

    data_f4 = rng.normal(size=(4, *f4_shape))
    dp_f4 = np.full((4, *f4_shape), 100.0, dtype=np.float64)
    u_f4 = rng.normal(size=(4, *f4_shape))
    v_f4 = rng.normal(size=(4, *f4_shape))
    data_h4 = rng.normal(size=(4, h4.npoints))

    rg_vec = fp.Regridder("F4", "LL45", method="bilinear")
    assert rg_vec._fpw is None

    def _run_in_mode(fn: Any) -> Any:
        with warnings.catch_warnings():
            warnings.simplefilter("error", FullposFallbackWarning)
            if mode == "budget":
                with fp.resource_budget(
                    slab_min_chunk_bytes=1024,
                    slab_target_bytes=4096,
                    slab_min_levels=1,
                    slab_max_levels=2,
                ):
                    return fn()
            return fn()

    # 1. horizontal_interpolate (NumPy + xarray DataArray paths)
    profiles.clear()
    probe_calls.clear()
    _run_in_mode(
        lambda: fp.horizontal_interpolate(
            _make_view(data_f4, mode),
            source_grid="F4",
            target_grid="LL45",
            method="bilinear",
            axis=(-2, -1),
        )
    )
    assert any(p.name == "horizontal_bilinear" for p in profiles)
    assert any(call[2] == "bilinear" for call in probe_calls)
    assert profiles[-1].fixed_table_bytes == probe_calls[-1][3]

    if mode == "budget":
        xr = pytest.importorskip("xarray")
        da_f4 = xr.DataArray(data_f4, dims=("level", "lat", "lon"))
        profiles.clear()
        probe_calls.clear()
        _run_in_mode(
            lambda: fp.horizontal_interpolate(
                da_f4,
                source_grid="F4",
                target_grid="LL45",
                method="bilinear",
            )
        )
        assert any(p.name == "horizontal_bilinear" for p in profiles)
        assert any(call[2] == "bilinear" for call in probe_calls)
        assert profiles[-1].fixed_table_bytes == probe_calls[-1][3]

    # 2. Regridder.apply_vector (non-FPW)
    profiles.clear()
    probe_calls.clear()
    _run_in_mode(
        lambda: rg_vec.apply_vector(
            _make_view(u_f4, mode),
            _make_view(v_f4, mode),
            axis=(-2, -1),
        )
    )
    assert any(p.name == "regridder_vector_bilinear" for p in profiles)
    assert any(call[2] == "bilinear" for call in probe_calls)
    vec_prof = next(p for p in profiles if p.name == "regridder_vector_bilinear")
    assert vec_prof.fixed_table_bytes == probe_calls[0][3]

    # 3a. mass_weighted_conservative_interpolate (order=1)
    profiles.clear()
    probe_calls.clear()
    _run_in_mode(
        lambda: fp.mass_weighted_conservative_interpolate(
            _make_view(data_f4, mode),
            source_grid="F4",
            target_grid="LL45",
            dp=_make_view(dp_f4, mode),
            order=1,
            axis=(-2, -1),
        )
    )
    assert any(p.name == "mass_weighted_conservative" for p in profiles)
    assert any(call[2] == "conservative" for call in probe_calls)
    assert profiles[-1].fixed_table_bytes == probe_calls[-1][3]

    # 3b. mass_weighted_conservative_interpolate (order=2)
    profiles.clear()
    probe_calls.clear()
    _run_in_mode(
        lambda: fp.mass_weighted_conservative_interpolate(
            _make_view(data_f4, mode),
            source_grid="F4",
            target_grid="LL45",
            dp=_make_view(dp_f4, mode),
            order=2,
            axis=(-2, -1),
        )
    )
    assert any(p.name == "mass_weighted_conservative_2nd" for p in profiles)
    assert any(call[2] == "conservative_2nd" for call in probe_calls)
    assert profiles[-1].fixed_table_bytes == probe_calls[-1][3]

    # 4a. gridbox_statistics (stat="mean")
    profiles.clear()
    probe_calls.clear()
    _run_in_mode(
        lambda: fp.gridbox_statistics(
            _make_view(data_f4, mode),
            source_grid="F4",
            target_grid="LL45",
            stat="mean",
            axis=(-2, -1),
        )
    )
    assert any(p.name == "gridbox:mean" for p in profiles)
    assert any(call[2] == "conservative" for call in probe_calls)
    assert profiles[-1].fixed_table_bytes == probe_calls[-1][3]

    # 4b. gridbox_statistics (stat="quantile")
    profiles.clear()
    probe_calls.clear()
    _run_in_mode(
        lambda: fp.gridbox_statistics(
            _make_view(data_f4, mode),
            source_grid="F4",
            target_grid="LL45",
            stat="quantile",
            quantile=0.5,
            axis=(-2, -1),
        )
    )
    assert any(p.name == "gridbox:quantile(0.5)" for p in profiles)
    assert any(call[2] == "conservative" for call in probe_calls)
    assert profiles[-1].fixed_table_bytes == probe_calls[-1][3]

    # 5. healpix_interpolate
    profiles.clear()
    probe_calls.clear()
    _run_in_mode(
        lambda: fp.healpix_interpolate(
            _make_view(data_h4, mode),
            source_grid="H4",
            target_grid="H2",
            method="bilinear",
            axis=-1,
        )
    )
    assert any(p.name == "healpix_bilinear" for p in profiles)
    assert any(call[2] == "healpix" for call in probe_calls)
    assert profiles[-1].fixed_table_bytes == probe_calls[-1][3]

    # 6. voronoi_interpolate(stat="mean")
    profiles.clear()
    probe_calls.clear()
    _run_in_mode(
        lambda: fp.voronoi_interpolate(
            _make_view(data_f4, mode),
            source_grid="F4",
            target_grid="LL45",
            stat="mean",
            axis=(-2, -1),
        )
    )
    assert any(p.name == "voronoi:mean" for p in profiles)
    assert any(call[2] == "voronoi" for call in probe_calls)
    assert profiles[-1].fixed_table_bytes == probe_calls[-1][3]


@pytest.mark.parametrize("mode", ["budget", "non_contiguous"])
def test_all_pointwise_entrypoints_zero_table_bytes_and_skip_native_probe(
    monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    profiles, probe_calls = _install_profile_and_probe_spies(monkeypatch)
    rng = np.random.default_rng(54321)

    f4 = parse_grid("F4")
    h4 = parse_grid("H4")
    f4_shape = (f4.nlat, f4.work_nlon)

    u_f4 = rng.normal(size=(4, *f4_shape))
    v_f4 = rng.normal(size=(4, *f4_shape))
    vx_f4 = rng.normal(size=(4, *f4_shape))
    vy_f4 = rng.normal(size=(4, *f4_shape))
    vz_f4 = rng.normal(size=(4, *f4_shape))
    cos_a = np.ones(f4_shape, dtype=np.float64)
    sin_a = np.zeros(f4_shape, dtype=np.float64)
    data_caas = rng.uniform(0.0, 10.0, size=(4, 32))
    data_h4 = rng.normal(size=(4, h4.npoints))

    def _run_in_mode(fn: Any) -> Any:
        with warnings.catch_warnings():
            warnings.simplefilter("error", FullposFallbackWarning)
            if mode == "budget":
                with fp.resource_budget(
                    slab_min_chunk_bytes=1024,
                    slab_target_bytes=4096,
                    slab_min_levels=1,
                    slab_max_levels=2,
                ):
                    return fn()
            return fn()

    # 7. uv_to_cartesian_3d
    profiles.clear()
    probe_calls.clear()
    _run_in_mode(
        lambda: fp.uv_to_cartesian_3d(
            _make_view(u_f4, mode),
            _make_view(v_f4, mode),
            grid="F4",
            axis=(-2, -1),
        )
    )
    assert len(profiles) == 1
    assert profiles[0].name == "uv_to_cartesian_3d"
    assert profiles[0].fixed_table_bytes == 0
    assert probe_calls == []

    # 8. cartesian_3d_to_uv
    profiles.clear()
    probe_calls.clear()
    _run_in_mode(
        lambda: fp.cartesian_3d_to_uv(
            _make_view(vx_f4, mode),
            _make_view(vy_f4, mode),
            _make_view(vz_f4, mode),
            grid="F4",
            axis=(-2, -1),
        )
    )
    assert len(profiles) == 1
    assert profiles[0].name == "cartesian_3d_to_uv"
    assert profiles[0].fixed_table_bytes == 0
    assert probe_calls == []

    # 9. rotate_vector_field
    profiles.clear()
    probe_calls.clear()
    _run_in_mode(
        lambda: fp.rotate_vector_field(
            _make_view(u_f4, mode),
            _make_view(v_f4, mode),
            cos_a,
            sin_a,
        )
    )
    assert len(profiles) == 1
    assert profiles[0].name == "rotate_field"
    assert profiles[0].fixed_table_bytes == 0
    assert probe_calls == []

    # 10. caas_filter
    profiles.clear()
    probe_calls.clear()
    _run_in_mode(
        lambda: fp.caas_filter(
            _make_view(data_caas, mode),
            min_val=1.0,
            max_val=9.0,
            axis=-1,
        )
    )
    assert len(profiles) == 1
    assert profiles[0].name == "caas_filter"
    assert profiles[0].fixed_table_bytes == 0
    assert probe_calls == []

    # 11. healpix_reorder
    profiles.clear()
    probe_calls.clear()
    _run_in_mode(
        lambda: fp.healpix_reorder(
            _make_view(data_h4, mode),
            grid="H4",
            to_order="nested",
            axis=-1,
        )
    )
    assert len(profiles) == 1
    assert profiles[0].name == "healpix_reorder"
    assert profiles[0].fixed_table_bytes == 0
    assert probe_calls == []


def test_default_contiguous_multifield_calls_emit_zero_fallback_warnings() -> None:
    """User scenario 1: default C-contiguous multi-field calls without resource_budget."""
    rng = np.random.default_rng(98765)
    f4 = parse_grid("F4")
    shape = (4, f4.nlat, f4.work_nlon)
    u = np.ascontiguousarray(rng.normal(size=shape))
    v = np.ascontiguousarray(rng.normal(size=shape))
    q = np.ascontiguousarray(rng.normal(size=shape))
    dp = np.full(shape, 100.0, dtype=np.float64)

    with warnings.catch_warnings():
        warnings.simplefilter("error", FullposFallbackWarning)
        vx, vy, vz = fp.uv_to_cartesian_3d(u, v, grid="F4", axis=(-2, -1))
        fp.cartesian_3d_to_uv(vx, vy, vz, grid="F4", axis=(-2, -1))
        fp.mass_weighted_conservative_interpolate(
            q, source_grid="F4", target_grid="LL45", dp=dp, order=1, axis=(-2, -1)
        )
        fp.mass_weighted_conservative_interpolate(
            q, source_grid="F4", target_grid="LL45", dp=dp, order=2, axis=(-2, -1)
        )
