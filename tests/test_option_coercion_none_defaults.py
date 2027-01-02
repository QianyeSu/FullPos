"""Regression tests for shared None-safe option coercion helpers across wrappers.

Verifies all 16 explicit-``None`` option contract parity cases across:
- ``fullpos._option_coercion`` unit behavior (including strict ``bool`` rejection
  for float options and ``True``-default preservation for bool options)
- ``grid_cell_areas`` (``conservative.py``)
- ``from_grid_spec`` (``grids.py``)
- ``deserialize_grid_spec`` and ``read_fpw`` / ``load_weights`` (``_weights.py``)
- ``Regridder._is_csr_vector_supported`` and ``Regridder.save_weights``
  (``regridder.py``)
- ``regrid_values`` and ``_dispatch_healpix_route`` (``api.py``)
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

import fullpos
from fullpos import Regridder, from_grid_spec, grid_cell_areas, regrid_values
from fullpos._option_coercion import (
    get_opt_bool,
    get_opt_float,
    get_opt_int,
    get_opt_str,
)
from fullpos.errors import FullposArgumentError
from fullpos.grids import (
    EARTH_RADIUS_ECMWF,
    CubedSphereGrid,
    CurvilinearGrid,
    ProjectedGrid,
    RegularLatLonGrid,
    UnstructuredGrid,
    curvilinear_grid,
    parse_grid,
    unstructured_grid,
)
from fullpos.interpolation._weights import (
    deserialize_grid_spec,
    read_fpw,
    serialize_grid_spec,
    write_fpw,
)
from fullpos.interpolation.api import _dispatch_healpix_route
from fullpos.interpolation.regridder import _extract_unstructured_csr, load_weights

# ---------------------------------------------------------------------------
# 1. Unit tests for fullpos._option_coercion
# ---------------------------------------------------------------------------


def test_option_coercion_module_is_private() -> None:
    assert "_option_coercion" not in fullpos.__all__
    assert "get_opt_str" not in fullpos.__all__
    assert "get_opt_int" not in fullpos.__all__
    assert "get_opt_float" not in fullpos.__all__
    assert "get_opt_bool" not in fullpos.__all__


def test_get_opt_str_none_and_values() -> None:
    assert get_opt_str({}, "layout", "equiangular") == "equiangular"
    assert get_opt_str({"layout": None}, "layout", "equiangular") == "equiangular"
    assert get_opt_str({"layout": "equidistant"}, "layout", "equiangular") == (
        "equidistant"
    )
    assert get_opt_str({"name": ""}, "name", "default") == ""


def test_get_opt_int_none_and_values() -> None:
    assert get_opt_int({}, "k", 4) == 4
    assert get_opt_int({"k": None}, "k", 4) == 4
    assert get_opt_int({"k": 8}, "k", 4) == 8
    assert get_opt_int({"k": "6"}, "k", 4) == 6
    with pytest.raises(ValueError):
        get_opt_int({"k": "not-an-int"}, "k", 4)


def test_get_opt_float_none_values_and_bool_rejection() -> None:
    assert get_opt_float({}, "earth_radius", 6_371_229.0) == 6_371_229.0
    assert (
        get_opt_float({"earth_radius": None}, "earth_radius", 6_371_229.0)
        == 6_371_229.0
    )
    assert get_opt_float({"earth_radius": 6_371_000}, "earth_radius", 1.0) == (
        6_371_000.0
    )
    assert (
        get_opt_float({"lsm_adjustment": None}, "lsm_adjustment", 0.2, reject_bool=True)
        == 0.2
    )
    assert (
        get_opt_float({"lsm_adjustment": 0.5}, "lsm_adjustment", 0.2, reject_bool=True)
        == 0.5
    )

    with pytest.raises(TypeError, match="lsm_adjustment must be float, not bool"):
        get_opt_float({"lsm_adjustment": True}, "lsm_adjustment", 0.2, reject_bool=True)
    with pytest.raises(TypeError, match="lsm_adjustment must be float, not bool"):
        get_opt_float(
            {"lsm_adjustment": False}, "lsm_adjustment", 0.2, reject_bool=True
        )
    with pytest.raises(TypeError, match="custom_name must be float, not bool"):
        get_opt_float({"x": True}, "x", 0.0, reject_bool=True, name="custom_name")
    with pytest.raises(ValueError):
        get_opt_float({"earth_radius": "bad"}, "earth_radius", 1.0)


def test_get_opt_bool_preserves_true_default_on_none() -> None:
    assert get_opt_bool({}, "stable_ties", True) is True
    assert get_opt_bool({"stable_ties": None}, "stable_ties", True) is True
    assert get_opt_bool({"stable_ties": False}, "stable_ties", True) is False
    assert get_opt_bool({"stable_ties": True}, "stable_ties", False) is True
    assert get_opt_bool({"flag": None}, "flag", False) is False


# ---------------------------------------------------------------------------
# 2. conservative.py: grid_cell_areas with explicit None
# ---------------------------------------------------------------------------


def test_grid_cell_areas_cubed_sphere_explicit_none_matches_defaults() -> None:
    ref = grid_cell_areas({"kind": "cubed_sphere", "n": 4})
    by_none_layout = grid_cell_areas({"kind": "cubed_sphere", "n": 4, "layout": None})
    by_none_radius = grid_cell_areas(
        {"kind": "cubed_sphere", "n": 4, "earth_radius": None}
    )
    by_both_none = grid_cell_areas(
        {"kind": "cubed_sphere", "n": 4, "layout": None, "earth_radius": None}
    )
    np.testing.assert_allclose(by_none_layout, ref, rtol=0.0, atol=0.0)
    np.testing.assert_allclose(by_none_radius, ref, rtol=0.0, atol=0.0)
    np.testing.assert_allclose(by_both_none, ref, rtol=0.0, atol=0.0)


def test_grid_cell_areas_cubed_sphere_preserves_invalid_non_none_errors() -> None:
    with pytest.raises((ValueError, FullposArgumentError)):
        grid_cell_areas({"kind": "cubed_sphere", "n": 4, "layout": "invalid_layout"})
    with pytest.raises(ValueError):
        grid_cell_areas({"kind": "cubed_sphere", "n": 4, "earth_radius": "invalid"})


# ---------------------------------------------------------------------------
# 3. grids.py: from_grid_spec with explicit None
# ---------------------------------------------------------------------------


def test_from_grid_spec_cubed_sphere_and_lfric_explicit_none() -> None:
    ref_lfric = from_grid_spec({"type": "cubed_sphere_lfric", "n": 4})
    none_lfric = from_grid_spec(
        {"type": "cubed_sphere_lfric", "n": 4, "arrangement": None}
    )
    assert none_lfric == ref_lfric

    ref_cs = from_grid_spec({"type": "cubed_sphere", "n": 4})
    none_layout = from_grid_spec({"type": "cubed_sphere", "n": 4, "layout": None})
    none_radius = from_grid_spec({"type": "cubed_sphere", "n": 4, "earth_radius": None})
    assert none_layout == ref_cs
    assert none_radius == ref_cs
    assert none_layout.layout == "equiangular"
    assert none_radius.earth_radius == EARTH_RADIUS_ECMWF


def test_from_grid_spec_preserves_invalid_non_none_errors() -> None:
    with pytest.raises((ValueError, FullposArgumentError)):
        from_grid_spec({"type": "cubed_sphere_lfric", "n": 4, "arrangement": "Z"})
    with pytest.raises((ValueError, FullposArgumentError)):
        from_grid_spec({"type": "cubed_sphere", "n": 4, "layout": "bogus"})
    with pytest.raises(ValueError):
        from_grid_spec({"type": "cubed_sphere", "n": 4, "earth_radius": "bad"})


# ---------------------------------------------------------------------------
# 4. _weights.py: deserialize_grid_spec and load_weights with explicit None
# ---------------------------------------------------------------------------


def test_deserialize_grid_spec_explicit_none_never_produces_literal_none() -> None:
    # RegularLatLonGrid: kind=None -> "regular_ll"
    ll_spec = serialize_grid_spec(parse_grid("LL10"))
    ll_spec["kind"] = None
    ll_grid = deserialize_grid_spec(ll_spec)
    assert isinstance(ll_grid, RegularLatLonGrid)
    assert ll_grid.kind == "regular_ll"

    # ProjectedGrid: altitude=None, sweep_axis=None, k0=None
    proj = ProjectedGrid(
        projection="lambert_conformal",
        nx=4,
        ny=4,
        dx=10_000.0,
        dy=10_000.0,
        x0=-15_000.0,
        y0=-15_000.0,
        lat1=30.0,
        lat2=60.0,
        lat0=45.0,
        lon0=10.0,
    )
    proj_spec = serialize_grid_spec(proj)
    proj_spec["altitude"] = None
    proj_spec["sweep_axis"] = None
    proj_spec["k0"] = None
    proj_grid = deserialize_grid_spec(proj_spec)
    assert isinstance(proj_grid, ProjectedGrid)
    assert proj_grid.altitude == 35_785_831.0
    assert proj_grid.sweep_axis == "y"
    assert proj_grid.k0 == 1.0

    # CubedSphereGrid: layout=None, earth_radius=None
    cs_spec = serialize_grid_spec(CubedSphereGrid(n=4))
    cs_spec["layout"] = None
    cs_spec["earth_radius"] = None
    cs_grid = deserialize_grid_spec(cs_spec)
    assert isinstance(cs_grid, CubedSphereGrid)
    assert cs_grid.layout == "equiangular"
    assert cs_grid.earth_radius == 6_371_229.0

    # UnstructuredGrid: name=None -> "unstructured"
    ug = unstructured_grid(
        np.array([0.0, 10.0, 0.0], dtype=np.float64),
        np.array([0.0, 0.0, 10.0], dtype=np.float64),
    )
    ug_spec = serialize_grid_spec(ug)
    ug_spec["name"] = None
    ug_out = deserialize_grid_spec(ug_spec)
    assert isinstance(ug_out, UnstructuredGrid)
    assert ug_out.name == "unstructured"

    # CurvilinearGrid: name=None -> "curvilinear"
    lats_2d = np.array([[0.0, 0.0], [10.0, 10.0]], dtype=np.float64)
    lons_2d = np.array([[0.0, 10.0], [0.0, 10.0]], dtype=np.float64)
    cg = curvilinear_grid(lats_2d, lons_2d)
    cg_spec = serialize_grid_spec(cg)
    cg_spec["name"] = None
    cg_out = deserialize_grid_spec(cg_spec)
    assert isinstance(cg_out, CurvilinearGrid)
    assert cg_out.name == "curvilinear"


def test_load_weights_explicit_none_polar_mode_and_missing_policy(
    tmp_path: Path,
) -> None:
    src = parse_grid("LL30")
    tgt = parse_grid("LL45")
    n_src = src.size
    n_tgt = tgt.size
    row_ptr = np.arange(n_tgt + 1, dtype=np.uint64)
    col_idx = np.zeros(n_tgt, dtype=np.uint32)
    weights = np.ones(n_tgt, dtype=np.float64)

    fpw_path = tmp_path / "none_meta.fpw"
    write_fpw(
        fpw_path,
        source_grid=src,
        target_grid=tgt,
        method="nearest",
        method_kwargs={},
        polar_mode="NONE",
        missing_policy="NONE",
        nonlinear=None,
        row_ptr=row_ptr,
        col_idx=col_idx,
        weights=weights,
        n_src=n_src,
        n_tgt=n_tgt,
        fullpos_version=fullpos.__version__,
    )

    # Replace JSON string placeholders with same-length JSON null values and refresh digest.
    import hashlib
    import struct

    raw = bytearray(fpw_path.read_bytes())
    meta_offset, meta_len = struct.unpack_from("<QQ", raw, 40)
    meta_slice = bytes(raw[meta_offset : meta_offset + meta_len])
    patched_meta = meta_slice.replace(
        b'"polar_mode":"NONE"', b'"polar_mode":null  '
    ).replace(b'"missing_policy":"NONE"', b'"missing_policy":null  ')
    assert len(patched_meta) == len(meta_slice)
    assert patched_meta != meta_slice
    raw[meta_offset : meta_offset + meta_len] = patched_meta
    header_prefix = bytes(raw[:88])
    raw[88:120] = hashlib.sha256(header_prefix + patched_meta).digest()
    fpw_path.write_bytes(bytes(raw))

    loaded = read_fpw(fpw_path, mmap_mode=False)
    try:
        assert loaded.polar_mode == "legacy"
        assert loaded.missing_policy == "error"
    finally:
        loaded.close()

    rg = load_weights(fpw_path, mmap=False)
    try:
        assert rg.polar_mode == "legacy"
        assert rg.missing_policy == "error"
    finally:
        rg.close()


# ---------------------------------------------------------------------------
# 5. regridder.py: CSR vector checks & weight extraction with explicit None
# ---------------------------------------------------------------------------


def _small_unstructured_triangle_grid() -> UnstructuredGrid:
    lats = np.array([-30.0, -30.0, 30.0, 30.0, 0.0], dtype=np.float64)
    lons = np.array([0.0, 60.0, 60.0, 0.0, 30.0], dtype=np.float64)
    triangles = np.array(
        [[0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4]],
        dtype=np.uint32,
    )
    return unstructured_grid(lats, lons, triangles=triangles)


def _small_target_points() -> UnstructuredGrid:
    return unstructured_grid(
        np.array([-10.0, 0.0, 10.0], dtype=np.float64),
        np.array([20.0, 30.0, 40.0], dtype=np.float64),
    )


def test_regridder_conservative_order_none_vector_check_and_save_weights(
    tmp_path: Path,
) -> None:
    rg_default = Regridder("O8", "LL30", method="conservative")
    rg_none = Regridder("O8", "LL30", method="conservative", order=None)

    assert rg_none._is_csr_vector_supported() == rg_default._is_csr_vector_supported()

    rng = np.random.default_rng(42)
    vals = rng.normal(size=parse_grid("O8").size)
    direct = rg_none(vals)

    w_default = tmp_path / "cons_default.fpw"
    w_none = tmp_path / "cons_none.fpw"
    rg_default.save_weights(w_default)
    rg_none.save_weights(w_none)

    loaded_default = Regridder.from_weights(w_default, mmap=False)
    loaded_none = Regridder.from_weights(w_none, mmap=False)
    try:
        np.testing.assert_allclose(loaded_none(vals), loaded_default(vals), atol=1e-12)
        np.testing.assert_allclose(loaded_none(vals), direct, atol=1e-12)
    finally:
        loaded_default.close()
        loaded_none.close()


def test_regridder_knn_none_options_and_bool_default_preservation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    src = _small_unstructured_triangle_grid()
    tgt = _small_target_points()
    vals = np.array([1.0, 2.0, 3.0, 4.0, 5.0], dtype=np.float64)

    rg_default = Regridder(src, tgt, method="knn")
    rg_none = Regridder(
        src,
        tgt,
        method="knn",
        k=None,
        lsm_adjustment=None,
        cressman_fallback_nearest=None,
        stable_ties=None,
    )

    # Verify cressman_fallback_nearest=None and stable_ties=None preserve True defaults
    captured: dict[str, Any] = {}
    orig_loader = fullpos.interpolation.regridder._load_rs_fn

    def spy_loader(name: str):
        fn = orig_loader(name)
        if name != "csr_extract_knn":
            return fn

        def wrapped(*args, **kwargs):
            captured.update(kwargs)
            return fn(*args, **kwargs)

        return wrapped

    monkeypatch.setattr(fullpos.interpolation.regridder, "_load_rs_fn", spy_loader)
    _extract_unstructured_csr(
        src,
        tgt,
        "knn",
        {
            "k": None,
            "lsm_adjustment": None,
            "cressman_fallback_nearest": None,
            "stable_ties": None,
        },
    )
    assert captured["k"] == 4
    assert captured["lsm_adjustment"] == 0.2
    assert captured["cressman_fallback_nearest"] is True
    assert captured["stable_ties"] is True

    monkeypatch.undo()

    w_default = tmp_path / "knn_default.fpw"
    w_none = tmp_path / "knn_none.fpw"
    rg_default.save_weights(w_default)
    rg_none.save_weights(w_none)

    loaded_default = Regridder.from_weights(w_default, mmap=False)
    loaded_none = Regridder.from_weights(w_none, mmap=False)
    try:
        np.testing.assert_allclose(loaded_none(vals), loaded_default(vals), atol=1e-12)
        np.testing.assert_allclose(loaded_none(vals), rg_default(vals), atol=1e-12)
    finally:
        loaded_default.close()
        loaded_none.close()


@pytest.mark.parametrize("bad_bool", [True, False])
def test_regridder_knn_lsm_adjustment_rejects_bool(
    tmp_path: Path, bad_bool: bool
) -> None:
    src = _small_unstructured_triangle_grid()
    tgt = _small_target_points()
    rg = Regridder(src, tgt, method="knn", lsm_adjustment=bad_bool)
    with pytest.raises(TypeError, match="lsm_adjustment must be float, not bool"):
        rg.save_weights(tmp_path / "knn_bool.fpw")


def test_regridder_fe_none_options_and_validation(tmp_path: Path) -> None:
    src = _small_unstructured_triangle_grid()
    tgt = _small_target_points()
    vals = np.array([10.0, 20.0, 30.0, 40.0, 25.0], dtype=np.float64)

    rg_default = Regridder(src, tgt, method="fe")
    rg_none = Regridder(
        src,
        tgt,
        method="fe",
        quad_mode=None,
        projection_fail=None,
        missing_mode=None,
        lsm_weight_adjustment=None,
    )

    w_default = tmp_path / "fe_default.fpw"
    w_none = tmp_path / "fe_none.fpw"
    rg_default.save_weights(w_default)
    rg_none.save_weights(w_none)

    loaded_default = Regridder.from_weights(w_default, mmap=False)
    loaded_none = Regridder.from_weights(w_none, mmap=False)
    try:
        np.testing.assert_allclose(loaded_none(vals), loaded_default(vals), atol=1e-12)
        np.testing.assert_allclose(loaded_none(vals), rg_default(vals), atol=1e-12)
    finally:
        loaded_default.close()
        loaded_none.close()

    for bad_bool in (True, False):
        rg_bad_bool = Regridder(src, tgt, method="fe", lsm_weight_adjustment=bad_bool)
        with pytest.raises(
            TypeError, match="lsm_weight_adjustment must be float, not bool"
        ):
            rg_bad_bool.save_weights(tmp_path / f"fe_bool_{bad_bool}.fpw")

    for bad_kw in (
        {"quad_mode": "invalid_quad"},
        {"projection_fail": "invalid_fail"},
        {"missing_mode": "invalid_missing"},
    ):
        rg_bad = Regridder(src, tgt, method="fe", **bad_kw)
        with pytest.raises((ValueError, FullposArgumentError)):
            rg_bad.save_weights(tmp_path / "fe_bad_enum.fpw")


def test_regridder_average_radius_none_save_weights(tmp_path: Path) -> None:
    rg_default = Regridder("O8", "LL30", method="average")
    rg_none = Regridder("O8", "LL30", method="average", average_radius=None)

    rng = np.random.default_rng(7)
    vals = rng.normal(size=parse_grid("O8").size)

    w_default = tmp_path / "avg_default.fpw"
    w_none = tmp_path / "avg_none.fpw"
    rg_default.save_weights(w_default)
    rg_none.save_weights(w_none)

    loaded_default = Regridder.from_weights(w_default, mmap=False)
    loaded_none = Regridder.from_weights(w_none, mmap=False)
    try:
        np.testing.assert_allclose(loaded_none(vals), loaded_default(vals), atol=1e-12)
        np.testing.assert_allclose(loaded_none(vals), rg_default(vals), atol=1e-12)
    finally:
        loaded_default.close()
        loaded_none.close()


# ---------------------------------------------------------------------------
# 6. api.py: HEALPix route with fallback_radius=None and average_radius=None
# ---------------------------------------------------------------------------


def test_regrid_values_healpix_route_none_radii_match_defaults() -> None:
    rng = np.random.default_rng(123)
    vals = rng.normal(size=parse_grid("O8").size)

    # Bilinear HEALPix route with fallback_radius=None
    ref_bilin = regrid_values(
        vals, source_grid="O8", target_grid="H4", method="bilinear"
    )
    none_fb = regrid_values(
        vals,
        source_grid="O8",
        target_grid="H4",
        method="bilinear",
        fallback_radius=None,
    )
    np.testing.assert_allclose(none_fb, ref_bilin, rtol=0.0, atol=0.0)

    # Average HEALPix route with average_radius=None and fallback_radius=None
    ref_avg = regrid_values(vals, source_grid="O8", target_grid="H4", method="average")
    none_avg = regrid_values(
        vals,
        source_grid="O8",
        target_grid="H4",
        method="average",
        average_radius=None,
        fallback_radius=None,
    )
    np.testing.assert_allclose(none_avg, ref_avg, rtol=0.0, atol=0.0)

    # Direct _dispatch_healpix_route with explicit None entries in horiz_pass_kwargs
    direct_bilin = _dispatch_healpix_route(
        vals,
        src_is_hp=False,
        source_grid="O8",
        target_grid="H4",
        method="bilinear",
        normalized="bilinear",
        polar_mode="legacy",
        missing_value=None,
        missing_policy="error",
        nonlinear=None,
        is_xarray_mode=False,
        horiz_pass_kwargs={"fallback_radius": None, "average_radius": None},
    )
    np.testing.assert_allclose(direct_bilin, ref_bilin, rtol=0.0, atol=0.0)

    # Invalid non-None values still raise ValueError
    with pytest.raises(ValueError):
        regrid_values(
            vals,
            source_grid="O8",
            target_grid="H4",
            method="bilinear",
            fallback_radius="invalid",
        )
    with pytest.raises(ValueError):
        regrid_values(
            vals,
            source_grid="O8",
            target_grid="H4",
            method="average",
            average_radius="invalid",
        )
