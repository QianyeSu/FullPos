# Legacy Meson / C / Fortran / ecTrans Build Glue

This directory archives the original CY48R1.1 / CY49R1 Meson + CPython C-API + Fortran + ecTrans/FIAT build glue that previously powered `fullpos._ectrans` and `fullpos._vertical_native`.

## Purpose

- Retained **strictly** as a reference and differential verification oracle while migrating `fullpos` to a standalone, authentic ECMWF OpenIFS CY49R1 Pure-Rust + PyO3 + maturin architecture (`fullpos._fullpos_rs`).
- **Excluded** from Pure-Rust wheels via `[tool.maturin] exclude = ["legacy/**", ...]` in `pyproject.toml`.

## Archived Contents

- `meson.build`, `meson_options.txt`: Legacy Meson build configuration linking external `transi_dp` / `trans_dp` / `fiat` libraries and compiling Fortran FULLPOS sources.
- `src/_ectrans.c`, `src/_fpint_wrappers.F90`: C/Fortran bridge for `ecTrans` spectral transforms and OpenIFS `SUHOW1`/`SUHOW2`/`SUHOX1`/`FPINT4`/`FPINT12`/`FPAVG`/`FPNEAR` horizontal kernels.
- `src/_vertical_native.c`, `src/_vertical_native_wrappers.F90`, `src/_vertical_support.F90`: C/Fortran bridge and module stubs for OpenIFS vertical interpolation (`PPINIT`/`PPFLEV`/`PPQ`/`PPT`/`PPUV`/`APACHE`/`GPHPRE`/`GPGEO`/`GPRCP`/`GPPVO`/`PPLETA`/`PPLTETA`/`PPLTP`/`PPLTW`/`FPPS`).
- `src/*.intfb.h`, `src/*.func.h`: Fortran interface and thermodynamic statement-function headers.
- `src/_build_config.py.in`: Legacy Meson template for recording `NATIVE_PREFIX`.

## Licensing & Attribution

Original ECMWF / Météo-France OpenIFS routines remain under the Apache-2.0 License as documented in `extern/fullpos/NOTICE`.
