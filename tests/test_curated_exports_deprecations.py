"""Tests for curated top-level exports and deprecation warnings."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch
import warnings

import pytest

import fullpos
import fullpos.api
import fullpos.interpolation

CANONICAL_HORIZONTAL_EXPORTS = (
    "regrid",
    "regrid_vector",
    "stream_regrid",
    "Regridder",
)

DEPRECATED_TOP_LEVEL_EXPORTS = {
    "vector_interpolate": "regrid_vector",
    "regrid_zarr": "stream_regrid",
    "horizontal_interpolate": "regrid",
    "bilinear_interpolate": "fullpos.interpolation.bilinear_interpolate",
    "nearest_interpolate": "fullpos.interpolation.nearest_interpolate",
    "quadratic12_interpolate": "fullpos.interpolation.quadratic12_interpolate",
    "average_interpolate": "fullpos.interpolation.average_interpolate",
    "conservative_interpolate": "fullpos.interpolation.conservative_interpolate",
    "mass_weighted_conservative_interpolate": (
        "fullpos.interpolation.mass_weighted_conservative_interpolate"
    ),
    "healpix_interpolate": "fullpos.interpolation.healpix_interpolate",
    "masked_surface_interpolate": "fullpos.interpolation.masked_surface_interpolate",
    "knn_interpolate": "fullpos.interpolation.knn_interpolate",
    "voronoi_interpolate": "fullpos.interpolation.voronoi_interpolate",
    "fe_interpolate": "fullpos.interpolation.fe_interpolate",
    "restructure_interpolate": "fullpos.interpolation.restructure_interpolate",
}

METHOD_SPECIFIC_HELPERS = (
    "horizontal_interpolate",
    "bilinear_interpolate",
    "nearest_interpolate",
    "quadratic12_interpolate",
    "average_interpolate",
    "conservative_interpolate",
    "mass_weighted_conservative_interpolate",
    "healpix_interpolate",
    "masked_surface_interpolate",
    "knn_interpolate",
    "voronoi_interpolate",
    "fe_interpolate",
    "restructure_interpolate",
)


def test_top_level_all_and_dir_curated_and_lazy() -> None:
    repo_src = Path(__file__).resolve().parents[1] / "src"
    code = f"""
import sys
sys.path.insert(0, {str(repo_src)!r})
import fullpos
import fullpos.api
import fullpos.interpolation

blocked = sorted(
    {{"numpy", "xarray", "pandas", "dask", "zarr", "scipy", "fullpos._fullpos_rs"}}
    & set(sys.modules)
)
assert not blocked, f"Unexpected eager imports: {{blocked}}"

canonical = {CANONICAL_HORIZONTAL_EXPORTS!r}
deprecated = {tuple(DEPRECATED_TOP_LEVEL_EXPORTS)!r}

for sym in canonical:
    assert sym in fullpos.__all__, f"Missing canonical symbol in fullpos.__all__: {{sym}}"
    assert sym in dir(fullpos), f"Missing canonical symbol in dir(fullpos): {{sym}}"
    assert sym in fullpos.api.__all__, f"Missing canonical symbol in fullpos.api.__all__: {{sym}}"

for sym in deprecated:
    assert sym not in fullpos.__all__, f"Deprecated symbol leaked into fullpos.__all__: {{sym}}"
    assert sym not in dir(fullpos), f"Deprecated symbol leaked into dir(fullpos): {{sym}}"
    assert sym not in fullpos.api.__all__, f"Deprecated symbol leaked into fullpos.api.__all__: {{sym}}"
    assert sym not in dir(fullpos.api), f"Deprecated symbol leaked into dir(fullpos.api): {{sym}}"
    assert sym in fullpos.interpolation.__all__, f"Helper missing from fullpos.interpolation.__all__: {{sym}}"

assert set(fullpos.__all__) - {{"__version__"}} == set(fullpos.api.__all__)
"""
    proc = subprocess.run(
        [sys.executable, "-B", "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout


def test_non_horizontal_domain_exports_preserved() -> None:
    preserved = (
        "vertical_interpolate",
        "ocean_vertical_interpolate",
        "spectral_regrid",
        "spectral_fit",
        "RegularLatLonGrid",
        "HealpixGrid",
        "ProjectedGrid",
        "CurvilinearGrid",
        "UnstructuredGrid",
        "CubedSphereGrid",
    )
    for sym in preserved:
        assert sym in fullpos.__all__
        assert sym in dir(fullpos)


def test_deprecated_top_level_lookup_warns_and_does_not_pollute_dir() -> None:
    has_numpy = importlib.util.find_spec("numpy") is not None
    if has_numpy:
        for sym, expected_replacement in DEPRECATED_TOP_LEVEL_EXPORTS.items():
            with pytest.warns(DeprecationWarning, match=expected_replacement):
                resolved = getattr(fullpos, sym)
            assert resolved is getattr(fullpos.interpolation, sym)
            assert sym not in fullpos.__all__
            assert sym not in dir(fullpos)

            with pytest.warns(DeprecationWarning, match=expected_replacement):
                api_resolved = getattr(fullpos.api, sym)
            assert api_resolved is resolved
            assert sym not in fullpos.api.__all__
            assert sym not in dir(fullpos.api)
    else:
        # Pure-Python fallback when numpy is unavailable: verify warning + non-caching mechanics.
        sentinel = object()

        class _FakeMod:
            pass

        for sym, expected_replacement in DEPRECATED_TOP_LEVEL_EXPORTS.items():
            fake_mod = _FakeMod()
            setattr(fake_mod, sym, sentinel)
            with patch("fullpos.import_module", return_value=fake_mod):
                with pytest.warns(DeprecationWarning, match=expected_replacement):
                    resolved = getattr(fullpos, sym)
            assert resolved is sentinel
            assert sym not in dir(fullpos)

            with patch("fullpos.api.import_module", return_value=fake_mod):
                with pytest.warns(DeprecationWarning, match=expected_replacement):
                    api_resolved = getattr(fullpos.api, sym)
            assert api_resolved is sentinel
            assert sym not in dir(fullpos.api)


def test_interpolation_submodule_imports_emit_zero_warnings() -> None:
    if importlib.util.find_spec("numpy") is None:
        pytest.skip("numpy not installed in pure-Python environment")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        for sym in METHOD_SPECIFIC_HELPERS:
            fn = getattr(fullpos.interpolation, sym)
            assert callable(fn)
    deprecations = [w for w in caught if issubclass(w.category, DeprecationWarning)]
    assert not deprecations, f"Unexpected DeprecationWarnings from fullpos.interpolation: {deprecations}"


def test_regridder_apply_values_emits_deprecation_warning() -> None:
    if importlib.util.find_spec("numpy") is None:
        pytest.skip("numpy not installed in pure-Python environment")
    from fullpos.interpolation.regridder import Regridder

    rg = object.__new__(Regridder)
    sentinel = object()
    with patch.object(Regridder, "regrid_values", return_value=sentinel) as mock_regrid_values:
        with pytest.warns(DeprecationWarning, match=r"Regridder\.apply"):
            out = rg.apply_values([1.0, 2.0], axis=-1, num_threads=1)
    assert out is sentinel
    mock_regrid_values.assert_called_once()


def test_xarray_accessor_regrid_zarr_emits_deprecation_warning() -> None:
    if importlib.util.find_spec("numpy") is None:
        pytest.skip("numpy not installed in pure-Python environment")
    from fullpos import xarray_accessor as xa

    sentinel = object()
    da_acc = xa.FullposDataArrayAccessor(object())  # type: ignore[arg-type]
    ds_acc = xa.FullposDatasetAccessor(object())  # type: ignore[arg-type]

    with patch.object(xa, "_call_op", return_value=sentinel) as mock_call:
        with pytest.warns(DeprecationWarning, match="stream_regrid"):
            out_da = da_acc.regrid_zarr("out.zarr", target_grid="LL1.0")
        assert out_da is sentinel
        assert mock_call.call_args.args[1] == "regrid_zarr"

        with pytest.warns(DeprecationWarning, match="stream_regrid"):
            out_ds = ds_acc.regrid_zarr("out.zarr", target_grid="LL1.0")
        assert out_ds is sentinel
        assert mock_call.call_args.args[1] == "regrid_zarr"


def test_docs_list_canonical_entrypoints_and_migration_table() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    for rel_path in ("docs/api.rst", "docs/horizontal.rst"):
        text = (repo_root / rel_path).read_text(encoding="utf-8")
        for sym in CANONICAL_HORIZONTAL_EXPORTS:
            assert sym in text, f"{rel_path} missing canonical entrypoint {sym}"
        assert "Entrypoint Decision Table" in text
        assert "Migration Table" in text
        assert 'method="linear"' in text
        assert 'method="bilinear"' in text
        assert 'missing_policy="error"' in text
        assert "missing_policy=None" in text
        assert "Regridder.apply_values" in text
        assert "regrid_zarr" in text
        assert "vector_interpolate" in text
