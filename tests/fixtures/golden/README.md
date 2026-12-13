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

- **Part 1**: `pyproj` projected-grid coordinate fixture (`pyproj_grids_v1.json`) via `python3 -B tools/golden_drivers/gen_pyproj_grids.py`, plus full internal equivalence matrix (`Monolithic == Streaming == Budget == Dask == Zarr` across `f32`/`f64`).
- **Part 2**: Compiled unmodified official ECMWF OpenIFS `CY49R1` (`cd4484bf471c6fb55c4c58e22846e837df9e9190`) Fortran Golden Reference fixtures (`openifs_cy49r1_vertical_v1.json`, `openifs_cy49r1_horizontal_v1.json`) generated via `python3 -B tools/golden_drivers/gen_openifs_cy49r1.py --openifs-root <path>` (or `--fetch-upstream`) and verified by `tests/test_golden_openifs_parity.py` (`PPQ`, `PPT`, `PPUV`, `PPGEOP`, `PPPMER`, `TROPLEV`, `FPCINCAPE`, `PPTHPW`, `PPLTW`, `PPLETA`, `PPLTETA`, `PPLTP`, `FPPS`, `APACHE`, `GPPVO`, `SPPGUST`, `SUHOW1`/`SUHOW2`/`FPINT4`/`FPINT12`). Horizontal parity tests use `polar_mode="slextpol"` to match across-pole `SLEXTPOL` halo interpolation; the vertical fixture records both standalone dry zero-orography `ppt` and moist/orographic `ppt_moist_orog`, and three strict-`xfail` tests (`test_openifs_cy49r1_ppltw_parity`, `test_openifs_cy49r1_ppt_apache_vp00_strict_parity`, and `test_openifs_cy49r1_ppgeop_exact_level_streaming_parity`) track the uncovered `targets.rs` (`NLEXTRAP`/`GPGEO`/`SUSTA`), `pp_chain.rs` (`PPSTA_ZP` `VP00=100000` vs `101325`), and `streaming_remap.rs` (`Ppgeop` exact-level `target_p == pf[k]`) discrepancies vs official CY49R1.
- **Part 3 (planned)**: `ecTrans` spectral/Gaussian transforms, `gsw` (TEOS-10), `xgcm` (ocean C-grid), and `CDO`/`ESMF` weight & conservative regridding golden baselines.
