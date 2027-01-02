## Summary

Describe the problem solved or ECMWF OpenIFS CY49R1 FULLPOS/ecTrans improvement made by this pull request.

## Checklist

- [ ] Changes are cleanly scoped to this PR (zero `skyborn-*` or external Fortran/BLAS dependencies)
- [ ] Single-source versioning preserved (`Cargo.toml` `[workspace.package].version`, `pyproject.toml` `dynamic = ["version"]`, `version.workspace = true` in `rust/*/Cargo.toml`)
- [ ] No local machine paths, temporary files, `__pycache__/`, or `target/` artifacts committed
- [ ] `PYTHONDONTWRITEBYTECODE=1 python3 -B tools/fast_verify.py` passes (or the individual checks below)
- [ ] `ruff check --no-cache src/fullpos tests tools docs/conf.py` passes
- [ ] `python -B tools/fast_verify.py --run-mypy 3.10` and `python -B tools/fast_verify.py --run-mypy 3.12` pass on `src/fullpos tools`
- [ ] `PYTHONDONTWRITEBYTECODE=1 python3 -B tools/check_ci_guardrails.py --base-ref origin/main` and `--cpd --cpd-threshold 0.3` pass
- [ ] `cargo fmt --all -- --check` passes
- [ ] `RUSTDOCFLAGS="-D warnings" cargo doc --workspace --exclude fullpos-py --all-features --no-deps` passes
- [ ] Tier 1 Clippy (`cargo clippy --workspace --all-targets --all-features --profile fast-test -- -A clippy::all -D clippy::correctness -D clippy::suspicious -D clippy::disallowed_methods -D clippy::undocumented_unsafe_blocks -D clippy::todo -D clippy::unimplemented`) and Tier 2 Clippy (`--lib --bins --all-features` and `--no-default-features` with `-D warnings -D clippy::perf` and safety lints) pass
- [ ] `RUSTFLAGS="-D warnings" cargo test --release --workspace --exclude fullpos-py` passes
- [ ] `pytest --noconftest -p no:cacheprovider -n auto --dist loadscope -q tests/` passes (including CY49R1 numerical parity & peak RSS checks)
- [ ] Compiled wheel (`<= 9.50 MiB` / `9961472` bytes) preserves zero `libgfortran` / `libopenblas` / `libtrans` / `libfiat` dynamic linkage
