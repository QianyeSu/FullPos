## Summary

Describe the problem solved or ECMWF OpenIFS CY49R1 FULLPOS/ecTrans improvement made by this pull request.

## Checklist

- [ ] Changes are cleanly scoped to this PR (zero `skyborn-*` or external Fortran/BLAS dependencies)
- [ ] Single-source versioning preserved (`Cargo.toml` `[workspace.package].version`, `pyproject.toml` `dynamic = ["version"]`, `version.workspace = true` in `rust/*/Cargo.toml`)
- [ ] No local machine paths, temporary files, `__pycache__/`, or `target/` artifacts committed
- [ ] `cargo fmt --all -- --check` passes
- [ ] `cargo clippy --workspace --all-targets --profile fast-test -- -A clippy::all -D clippy::correctness` passes
- [ ] `RUSTFLAGS="-D warnings" cargo test --release --workspace --exclude fullpos-py` passes
- [ ] `pytest --noconftest -p no:cacheprovider -q tests/` passes (including CY49R1 numerical parity & peak RSS checks)
- [ ] Compiled wheel (`<= 8.5 MiB`) preserves zero `libgfortran` / `libopenblas` / `libtrans` / `libfiat` dynamic linkage
