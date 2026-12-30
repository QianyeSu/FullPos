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
- **Part 2**: Compiled unmodified official ECMWF OpenIFS `CY49R1` (`cd4484bf471c6fb55c4c58e22846e837df9e9190`) Fortran Golden Reference fixtures (`openifs_cy49r1_vertical_v1.json`, `openifs_cy49r1_horizontal_v1.json`) generated via `python3 -B tools/golden_drivers/gen_openifs_cy49r1.py --openifs-root <path>` (or `--fetch-upstream`) and verified by `tests/test_golden_openifs_parity.py` (`PPQ`, `PPT`, `PPUV`, `PPGEOP`, `PPPMER`, `TROPLEV`, `FPCINCAPE`, `PPTHPW`, `PPLTW`, `PPLETA`, `PPLTETA`, `PPLTP`, `FPPS`, `APACHE`, `GPPVO`, `SPPGUST`, `SUHOW1`/`SUHOW2`/`FPINT4`/`FPINT12`). Horizontal parity tests use `polar_mode="slextpol"` to match across-pole `SLEXTPOL` halo interpolation; the vertical fixture records both standalone dry zero-orography `ppt` and moist/orographic `ppt_moist_orog`, and all OpenIFS `CY49R1` vertical, wind-gust, and horizontal parity gates pass at full precision.
- **Part 3**: External spectral, ocean, and horizontal/weight Golden Reference fixtures and offline CI parity gates across `float32`/`float64` (`monolithic == streaming == Dask/Zarr`):
  - **Ocean (`ocean_gsw_xgcm_v1.json`, `94,703` bytes)**: Generated via `python3 -B tools/golden_drivers/gen_ocean_gsw_xgcm.py` from `gsw` (`3.6.23`, TEOS-10 `SA_from_SP`, `CT_from_t`, `pt0_from_t`, `sigma0`, `sigma2`, `sigma4`, `rho`) and `xgcm` (`0.10.1`, `Grid.diff`, `Grid.interp`); verified by `tests/test_golden_ocean_parity.py`.
  - **Spectral (`ectrans_spectral_v1.json`, `230,490` bytes)**: Generated via `python3 -B tools/golden_drivers/gen_ectrans_spectral.py` from compiled unmodified ECMWF `ecTrans` (`1.0.0`, commit `60b955f06c73975bb7e60e8b82ead5be81c08d31`) + `fiat` (`1.0.0`), cross-checked with `skyborn.windspharm` (`0.5.3`), `scipy.fft`/`scipy.special`, Cesaro/Bandpass filter recurrences, Boyd/Hermite/Davies LAM E-zone, ARPEGE Schmidt conformal mapping, and HEALPix spherical harmonics; verified by `tests/test_golden_spectral_parity.py`.
  - **OpenIFS CY49R1 Stretched Filters & Tilted Schmidt (`openifs_cy49r1_stretched_filters_v1.json`, `78,344` bytes; `openifs_cy49r1_schmidt_tilted_v1.json`, `237,048` bytes)**: Generated via `python3 -B tools/golden_drivers/gen_openifs_cy49r1_stretched_spectral.py --openifs-root <path>` (or `--fetch-upstream`) from compiled unmodified ECMWF OpenIFS `CY49R1` (`cd4484bf471c6fb55c4c58e22846e837df9e9190`) `FPFILTER`, `CPFPFILTER`, `SPOS`, `DILAT_MAPPING`, `DILAT_CALC`, `DILAT_DEVIATION`, `SUGEM2` (`NSTTYP=1/2`) linked against `ecTrans 1.0.0` + `fiat 1.0.0`; verified by `tests/test_golden_spectral_parity.py` (`Owned` & `Packed` views, `rstret = 2.4, 3.5`, Gaussian & Low-Pass, NH & SH focus poles, Tier 1–3 scalar/vector regridding, and `SO(3)` Wigner-`D` rotation across `f32`/`f64`, chunked, `xarray`, and lazy `Dask`).
  - **Horizontal & Weights (`esmf_regrid_v1.json`, `137,120` bytes)**: Generated via `python3 -B tools/golden_drivers/gen_esmf_regrid.py` from `xesmf` (`0.8.8`) + `esmpy` (`8.7.0`) covering global/regional/curvilinear `conservative`, `bilinear`, and `nearest_s2d` regridding, global area-weighted integral conservation, 3D Cartesian wind rotation, and compact 1-based ESMF/SCRIP sparse weight tables; verified by `tests/test_golden_regrid_parity.py` (including `load_esmf_weights`/`save_esmf_weights`/`load_scrip_weights`/`save_scrip_weights` roundtrips, horizontal stencils, `regrid_vector`/`rotate_winds_to_grid`, and `regrid_zarr`/`stream_regrid`).
- **Part 4 (OpenIFS CY50R1 Upgrades & Core Extensions)**: Compiled unmodified OpenIFS `CY50R1` (`19586bc5de41a2713a6f112bae071336b8792e0d`) Fortran Golden Reference fixtures covering:
  - `openifs_cy50r1_upgrades_v1.json` -> `tests/test_golden_openifs_cy50r1_parity.py` (`TROPLEV` `KTROPTYPE=1..4`, `FPEDRD_LL`, `LAQMLIMITER` `LDQM3DCONS`, `FPICING`, `VDFEXCU` `NDIFF_STRATO=0,1,2` with `truncate_ptrop_pa`).
  - `openifs_cy50r1_core_v1.json` -> `tests/test_golden_openifs_cy50r1_core_parity.py` (VFE `VERDERFE`/`VERINTS`, POS/SL3D updates, `ecTrans` extensions).
  - `openifs_cy50r1_physics_v1.json` -> `tests/test_golden_openifs_cy50r1_physics_parity.py` (`COS_SZA`, effective radii, `AER_CLD`/`AER_CLCLD`, `CUDLFSN`/`CUDDRAFN`/`CUPDRA`, `AER_SSALT_TACTIC`, `AER_DUST_TACTIC`).
  - `openifs_cy50r1_supersat_blending_v1.json` -> `tests/test_golden_physics_supersat_blending_parity.py` (`VDFVINT`, `VDFFBLEND`, `CLOUD_SUPERSATCHECK`, `SUPSAT`, `CLOUD_SATADJ`).
  - `openifs_cy50r1_land_surface_v1.json` -> `tests/test_physics_land_surface.py` (stateless land-surface and urban canyon diagnostics).
  - `openifs_cy50r1_aerosol_deposition_v1.json` -> `tests/test_physics_aerosol_deposition.py` (`EQSAM4clim` and gas/aerosol dry deposition & gravitational settling).
  - `openifs_cy50r1_cloud_precip_v1.json` & `openifs_cy50r1_mcica_v1.json` -> `tests/test_golden_physics_cloud_optics_mcica_parity.py` (`ACRANEB`/`ACRANEB2`, McICA cloud generator, Météo-France hydrometeor visibility & `DPRECIPS_XFU`).
  - `openifs_cy50r1_turbulence_edr_v1.json` -> `tests/test_golden_physics_turbulence_edr_parity.py` (upper-level `DIAG_TURB` 2024 CAT/MWT EDR & 3-layer `SUEDRD`/`TYPES_FPCAT` calibration).
