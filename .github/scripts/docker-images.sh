#!/usr/bin/env bash
# Run from the checked-out repository. Emit GitHub Actions step outputs on stdout.
set -euo pipefail

# git diff --quiet exits 1 for changes; any other nonzero exit is an error.
changed() {
  local status=0
  git diff --quiet --no-renames "$BEFORE" "$GITHUB_SHA" -- "$@" || status=$?
  if (( status > 1 )); then
    exit "$status"
  fi
  (( status == 1 ))
}

runtime=false
dev=false
case "$GITHUB_EVENT_NAME" in
  pull_request) ;; # Checks only; no package writes.
  workflow_dispatch)
    case "${DISPATCH_IMAGE:-runtime}" in
      runtime) runtime=true ;;
      dev) dev=true ;;
      both) runtime=true; dev=true ;;
      *) echo "Unknown Docker image selection: $DISPATCH_IMAGE" >&2; exit 1 ;;
    esac
    if [[ "$dev" == true && "$GITHUB_REF" != refs/heads/main ]]; then
      echo 'Dispatch dev image builds from main to publish warp34-dev:dev.' >&2
      exit 1
    fi
    ;;
  push)
    if [[ "$GITHUB_REF" == refs/tags/v* ]]; then
      runtime=true
    elif [[ "$GITHUB_REF" == refs/heads/main ]]; then
      # A missing push base must not leave either rolling tag behind. Use the
      # full pushed range (not just HEAD~1) and include both sides of renames.
      if [[ "${BEFORE:-}" =~ ^[0-9a-f]{40}$ ]] && git cat-file -e "$BEFORE^{commit}" 2>/dev/null; then
        if changed .dockerignore Cargo.toml Cargo.lock .cargo \
            .github/workflows/docker.yml .github/scripts/docker-images.sh; then
          runtime=true
          dev=true
        else
          if changed Dockerfile Dockerfile.dockerignore LICENSE NOTICE crates dashboard; then
            runtime=true
          fi
          # Dockerfile.dev prebuilds dependencies and kernels, not the host or dashboard.
          if changed Dockerfile.dev Dockerfile.dev.dockerignore .mise.toml \
              crates/warp34-host/Cargo.toml crates/warp34-kernels; then
            dev=true
          fi
        fi
      else
        runtime=true
        dev=true
      fi
    fi
    ;;
  *) echo "Unsupported Docker workflow event: $GITHUB_EVENT_NAME" >&2; exit 1 ;;
esac
printf 'build_runtime=%s\nbuild_dev=%s\n' "$runtime" "$dev"
