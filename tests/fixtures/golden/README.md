# Golden Reference Fixtures

Compact, desensitized, version-pinned external reference fixtures used by offline CI parity gates (`tests/test_parity_matrix.py`).

## Provenance Schema (`schema_version = 1`)

Every `*.json` fixture under `tests/fixtures/golden/` must pass `tools/golden_reference.py` (`validate_golden_fixture`) and stay within `<= 256 KiB` (`262,144` bytes):

- `provenance.schema_version`: `1`
- `provenance.upstream_repo`: Canonical upstream source repository URL or identifier
- `provenance.upstream_version`: Upstream library/cycle tag (e.g. `3.7.2`, `CY49R1`)
- `provenance.upstream_commit_sha`: Version/build/commit pin (e.g. `proj-9.6.2` or commit SHA)
- `provenance.routine_or_api`: Upstream routine(s) or APIs used to generate the reference values
- `provenance.compiler_or_env`: Compiler flags / library runtime environment summary (desensitized)
- `provenance.generated_by`: Relative repo path to the generator driver under `tools/golden_drivers/`
- `cases`: Non-empty list or mapping of canonical test cases (inputs + golden outputs + metadata)

## Regeneration & Roadmap

- **Part 1 (this baseline)**: `pyproj` projected-grid coordinate fixture (`pyproj_grids_v1.json`) via `python3 -B tools/golden_drivers/gen_pyproj_grids.py`, plus full internal equivalence matrix (`Monolithic == Streaming == Budget == Dask == Zarr` across `f32`/`f64`).
- **Part 2 (planned)**: Compiled OpenIFS `CY49R1` (`gfortran`) & `ecTrans` golden baselines (`troplev`, `diag_clouds`, `sppgust`, `ppgeop`, `fpcincape`, `apache`, `gpcty`, `fpachmt`, `biper`, spectral transforms).
- **Part 3 (planned)**: `gsw` (TEOS-10), `xgcm` (ocean C-grid), and `CDO`/`ESMF` weight & conservative regridding golden baselines.
