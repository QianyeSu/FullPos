#!/usr/bin/env bash
set -euo pipefail

# Sync local FullPos Pure-Rust workspace to gdou_sugon using ordinary non-root SSH alias.
# Never uses root SSH or proxy forwarding.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

REMOTE_HOST="${FULLPOS_REMOTE_HOST:-gdou_sugon}"
REMOTE_DIR="${FULLPOS_REMOTE_DIR:-/data4/qysu/tmp/FullPos-rust}"
INCLUDE_VENDOR=0
DRY_RUN=0

usage() {
  cat <<EOF
Usage:
  $0 [--vendor] [--dry-run] [--dest <remote_dir>]

Options:
  --vendor            Generate a local cargo vendor bundle in RAM disk via tools/with_ramdisk.sh
                      and sync vendor/ + portable relative-path .cargo/config.toml for air-gapped nodes.
  --dry-run           Show files that would be transferred without modifying remote state.
  --dest <remote_dir> Override destination path (default: ${REMOTE_DIR}).
  -h, --help          Show this help message.

Environment:
  FULLPOS_REMOTE_HOST SSH host alias (default: gdou_sugon; root logins are forbidden).
  FULLPOS_REMOTE_DIR  Remote destination path (default: /data4/qysu/tmp/FullPos-rust).
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --vendor)
      INCLUDE_VENDOR=1
      shift
      ;;
    --dry-run)
      DRY_RUN=1
      shift
      ;;
    --dest)
      if [[ $# -lt 2 ]]; then
        echo "ERROR: --dest requires an argument" >&2
        exit 1
      fi
      REMOTE_DIR="$2"
      shift 2
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "ERROR: Unknown argument: $1" >&2
      usage >&2
      exit 1
      ;;
  esac
done

case "${REMOTE_HOST}" in
  *root*|*ROOT*)
    echo "ERROR: Refusing root SSH target '${REMOTE_HOST}'. Use ordinary non-root alias 'gdou_sugon'." >&2
    exit 1
    ;;
esac

EXCLUDES=(
  ".git/"
  ".stage/"
  "target/"
  "rust/target/"
  "__pycache__/"
  ".pytest_cache/"
  ".DS_Store"
  "extern/fullpos/local/"
  "extern/fullpos/build-src/"
  ".native-build/"
  ".venv/"
  "*.pyc"
  "*.pyo"
)

VENDOR_STAGE=""
TAR_STAGE=""
cleanup() {
  if [[ -n "${VENDOR_STAGE}" && -d "${VENDOR_STAGE}" ]]; then
    rm -rf "${VENDOR_STAGE}"
  fi
  if [[ -n "${TAR_STAGE}" && -d "${TAR_STAGE}" ]]; then
    rm -rf "${TAR_STAGE}"
  fi
}
trap cleanup EXIT

resolve_stage_base() {
  if [[ "$(uname -s)" == "Darwin" ]]; then
    if [[ ! -d "/Volumes/CargoRAM/tmp" ]]; then
      "${SCRIPT_DIR}/with_ramdisk.sh" true
    fi
    printf '%s\n' "/Volumes/CargoRAM/tmp"
  else
    printf '%s\n' "${TMPDIR:-/tmp}"
  fi
}

if [[ "${INCLUDE_VENDOR}" -eq 1 ]]; then
  STAGE_BASE="$(resolve_stage_base)"
  echo "[sync_to_sugon] Preparing cargo vendor bundle in ${STAGE_BASE} via tools/with_ramdisk.sh ..."
  VENDOR_STAGE="$(mktemp -d "${STAGE_BASE}/fullpos_vendor_stage.XXXXXX")"
  mkdir -p "${VENDOR_STAGE}/.cargo"
  RAW_CONFIG="${VENDOR_STAGE}/.cargo/config.raw.toml"
  (
    cd "${REPO_ROOT}"
    "${SCRIPT_DIR}/with_ramdisk.sh" cargo vendor --locked "${VENDOR_STAGE}/vendor" > "${RAW_CONFIG}" \
      || "${SCRIPT_DIR}/with_ramdisk.sh" cargo vendor "${VENDOR_STAGE}/vendor" > "${RAW_CONFIG}"
  )
  # Rewrite absolute host path to portable relative directory = "vendor" for Linux compute nodes.
  sed "s|directory = \".*\"|directory = \"vendor\"|g" "${RAW_CONFIG}" > "${VENDOR_STAGE}/.cargo/config.toml"
  rm -f "${RAW_CONFIG}"
  if ! grep -q 'directory = "vendor"' "${VENDOR_STAGE}/.cargo/config.toml"; then
    cat > "${VENDOR_STAGE}/.cargo/config.toml" <<'EOF'
[source.crates-io]
replace-with = "vendored-sources"

[source.vendored-sources]
directory = "vendor"
EOF
  fi
  # Exclude staged vendor/.cargo from the primary repo --delete pass so the
  # second pass can sync them incrementally without delete+reupload churn.
  EXCLUDES+=("vendor/" ".cargo/")
else
  EXCLUDES+=("vendor/")
fi

echo "[sync_to_sugon] Target: ${REMOTE_HOST}:${REMOTE_DIR}"
if [[ "${DRY_RUN}" -eq 0 ]]; then
  ssh "${REMOTE_HOST}" "mkdir -p '${REMOTE_DIR}'"
fi

if command -v rsync >/dev/null 2>&1; then
  RSYNC_ARGS=(-avz --delete)
  if [[ "${DRY_RUN}" -eq 1 ]]; then
    RSYNC_ARGS+=(--dry-run)
  fi
  for pat in "${EXCLUDES[@]}"; do
    RSYNC_ARGS+=(--exclude "${pat}")
  done
  rsync "${RSYNC_ARGS[@]}" "${REPO_ROOT}/" "${REMOTE_HOST}:${REMOTE_DIR}/"
  if [[ "${INCLUDE_VENDOR}" -eq 1 ]]; then
    RSYNC_VENDOR_ARGS=(-avz --delete)
    if [[ "${DRY_RUN}" -eq 1 ]]; then
      RSYNC_VENDOR_ARGS+=(--dry-run)
    fi
    rsync "${RSYNC_VENDOR_ARGS[@]}" "${VENDOR_STAGE}/vendor" "${VENDOR_STAGE}/.cargo" "${REMOTE_HOST}:${REMOTE_DIR}/"
  fi
else
  echo "[sync_to_sugon] rsync not found; falling back to tar + scp ..."
  if [[ "${DRY_RUN}" -eq 1 ]]; then
    echo "[sync_to_sugon] --dry-run with scp fallback: would tar/copy ${REPO_ROOT} to ${REMOTE_HOST}:${REMOTE_DIR}"
    exit 0
  fi
  STAGE_BASE="$(resolve_stage_base)"
  TAR_STAGE="$(mktemp -d "${STAGE_BASE}/fullpos_scp_stage.XXXXXX")"
  ARCHIVE="${TAR_STAGE}/fullpos-rust.tar.gz"
  TAR_EXCLUDES=()
  for pat in "${EXCLUDES[@]}"; do
    TAR_EXCLUDES+=(--exclude="${pat%/}")
  done
  tar -czf "${ARCHIVE}" "${TAR_EXCLUDES[@]}" -C "${REPO_ROOT}" .
  scp "${ARCHIVE}" "${REMOTE_HOST}:${REMOTE_DIR}/fullpos-rust.tar.gz"
  ssh "${REMOTE_HOST}" "cd '${REMOTE_DIR}' && tar -xzf fullpos-rust.tar.gz && rm -f fullpos-rust.tar.gz"
  if [[ "${INCLUDE_VENDOR}" -eq 1 ]]; then
    VENDOR_ARCHIVE="${VENDOR_STAGE}/fullpos-vendor.tar.gz"
    tar -czf "${VENDOR_ARCHIVE}" -C "${VENDOR_STAGE}" vendor .cargo
    scp "${VENDOR_ARCHIVE}" "${REMOTE_HOST}:${REMOTE_DIR}/fullpos-vendor.tar.gz"
    ssh "${REMOTE_HOST}" "cd '${REMOTE_DIR}' && tar -xzf fullpos-vendor.tar.gz && rm -f fullpos-vendor.tar.gz"
  fi
fi

echo "[sync_to_sugon] Sync completed: ${REMOTE_HOST}:${REMOTE_DIR}"
