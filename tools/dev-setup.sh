#!/usr/bin/env bash
# warp34 development setup — portable, idempotent, runs from inside a cloned repo.
#
# Works on any Linux GPU box (Vast, Runpod, bare metal, local). It installs the
# build dependencies and the mise-managed toolchain (rust/node/pnpm/python),
# builds the release binary with CUDA kernels, and optionally fetches just the
# checkpoints/donors a given kind of work needs. Nothing here is provider-specific.
#
#   tools/dev-setup.sh                     # toolchain + build + core checkpoints
#   tools/dev-setup.sh --profile none      # toolchain + build only (fastest)
#   tools/dev-setup.sh --profile full      # + full fleet checkpoints (qualify/bench)
#   tools/dev-setup.sh --profile oracle    # + vLLM/SGLang donors (parity/profile)
#   tools/dev-setup.sh --profile all       # everything
#   tools/dev-setup.sh --no-build          # toolchain + prep, skip compile
#
# Profiles (selective, idempotent — only missing items download):
#   none    toolchain + build only
#   core    4B/9B core checkpoints        -> smoke, test-quick, bench-gate
#   full    full fleet (2B..35B, Flash-Next, Qwen-Image) -> qualify, bench-all, needle
#   oracle  core + vLLM 0.34.0 / SGLang 0.5.23 donors    -> oracle-dump, profile-live
#   all     full + oracle donors
#
# Requires: a CUDA 13.x toolkit (nvcc) on PATH for the GPU build. The script checks
# and tells you how to get it if missing; it does not install CUDA itself (that is
# distro/provider specific). On a CUDA devel base image nvcc is already present.
set -euo pipefail

PROFILE="core"
DO_BUILD=1
NPROC="$(nproc 2>/dev/null || echo 4)"
# Cap parallelism: very high core counts (e.g. 192) spawn enough rustc/nvcc
# processes to destabilize the box and drop SSH; 32 cargo / 16 nvcc jobs is fast
# and stable. Override with WARP34_BUILD_JOBS / WARP34_NVCC_JOBS or --jobs.
JOBS="${WARP34_BUILD_JOBS:-$(( NPROC < 32 ? NPROC : 32 ))}"
export WARP34_NVCC_JOBS="${WARP34_NVCC_JOBS:-$(( NPROC < 16 ? NPROC : 16 ))}"
while [ $# -gt 0 ]; do
  case "$1" in
    --profile) PROFILE="$2"; shift 2 ;;
    --no-build) DO_BUILD=0; shift ;;
    --jobs) JOBS="$2"; shift 2 ;;
    -h|--help) sed -n '2,30p' "$0"; exit 0 ;;
    *) echo "unknown arg: $1" >&2; exit 2 ;;
  esac
done
case "$PROFILE" in none|core|full|oracle|all) ;; *) echo "bad --profile: $PROFILE" >&2; exit 2 ;; esac

say() { printf '\n\033[1;36m[setup]\033[0m %s\n' "$*"; }
die() { printf '\n\033[1;31m[setup] ERROR:\033[0m %s\n' "$*" >&2; exit 1; }

# Run from the repo root (the script lives in tools/).
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
[ -f .mise.toml ] || die "run from the warp34 repo (no .mise.toml in $ROOT)"

# --- 1. Build dependencies (detect the package manager; skip if already present) ---
say "checking build dependencies"
have() { command -v "$1" >/dev/null 2>&1; }
install_deps() {
  if have apt-get; then
    export DEBIAN_FRONTEND=noninteractive
    SUDO=""; [ "$(id -u)" = 0 ] || SUDO="sudo"
    $SUDO apt-get update -qq
    $SUDO apt-get install -y -qq --no-install-recommends \
      build-essential cmake nasm git curl ca-certificates pkg-config python3 >/dev/null
  elif have dnf; then
    SUDO=""; [ "$(id -u)" = 0 ] || SUDO="sudo"
    $SUDO dnf install -y -q gcc gcc-c++ cmake nasm git curl ca-certificates pkgconf-pkg-config python3 make >/dev/null
  elif have pacman; then
    SUDO=""; [ "$(id -u)" = 0 ] || SUDO="sudo"
    $SUDO pacman -Sy --noconfirm --needed base-devel cmake nasm git curl ca-certificates pkgconf python >/dev/null
  elif have brew; then
    brew install cmake nasm git curl python3 >/dev/null
  else
    die "no supported package manager (apt/dnf/pacman/brew); install build-essential cmake nasm git curl manually"
  fi
}
NEED_DEPS=0
for c in cc cmake nasm git curl; do have "$c" || NEED_DEPS=1; done
[ "$NEED_DEPS" = 1 ] && install_deps || say "build dependencies present"

# --- 2. CUDA toolkit check (GPU build needs nvcc 13.x) -------------------------
if [ "$DO_BUILD" = 1 ]; then
  if have nvcc || [ -x /opt/cuda/bin/nvcc ]; then
    export PATH="/opt/cuda/bin:$PATH"
    say "nvcc: $(nvcc --version | grep -oE 'release [0-9.]+' | head -1)"
  else
    die "nvcc not found. Install a CUDA 13.x toolkit (e.g. on Ubuntu: nvidia/cuda devel image, or 'apt install nvidia-cuda-toolkit' / the NVIDIA runfile), then re-run. Use --no-build to set up the toolchain without compiling."
  fi
fi

# --- 3. mise + the pinned toolchain (rust/node/pnpm/python/cargo-llvm-cov) -----
if ! have mise; then
  say "installing mise"
  curl -fsSL https://mise.run | sh >/dev/null 2>&1
  export PATH="$HOME/.local/bin:$PATH"
fi
have mise || die "mise install failed (expected ~/.local/bin/mise)"
# Persist mise on PATH for future shells (idempotent).
if ! grep -qs 'mise activate' "$HOME/.bashrc" 2>/dev/null; then
  printf '\neval "$(~/.local/bin/mise activate bash)"\n' >> "$HOME/.bashrc"
fi
export PATH="$HOME/.local/bin:$PATH"
say "installing pinned toolchain via mise (rust/node/pnpm/python)"
mise install >/dev/null

# --- 4. Build (release binary + embedded dashboard + CUDA kernels) ------------
if [ "$DO_BUILD" = 1 ]; then
  say "building warp34 (release, --features cuda, -j$JOBS)"
  CARGO_BUILD_JOBS="$JOBS" mise run build
else
  say "skipping build (--no-build)"
fi

# --- 5. Selective prep (only missing items download; hf_transfer accelerated) --
# Ensure the mise python has huggingface_hub + hf_transfer for fast parallel pulls.
mise exec -- python3 -m pip install -q huggingface_hub hf_transfer >/dev/null 2>&1 || true
export HF_HUB_ENABLE_HF_TRANSFER=1
prep_checkpoints() { mise exec -- python3 tools/prep_test_models.py "$@"; }
case "$PROFILE" in
  none) say "profile=none — no checkpoints/donors fetched" ;;
  core) say "profile=core — fetching core 4B/9B checkpoints"; prep_checkpoints ;;
  full) say "profile=full — fetching full fleet checkpoints"; prep_checkpoints --all ;;
  oracle)
    say "profile=oracle — fetching core checkpoints + vLLM/SGLang donors"
    prep_checkpoints
    mise exec -- python3 tools/prep_donors.py ;;
  all)
    say "profile=all — fetching full fleet + vLLM/SGLang donors"
    prep_checkpoints --all
    mise exec -- python3 tools/prep_donors.py ;;
esac

cat <<EOF

$(printf '\033[1;32mREADY\033[0m')  warp34 dev environment set up (profile=$PROFILE).
  Activate toolchain in a new shell:  eval "\$(mise activate bash)"   (or: mise exec -- <cmd>)
  Fast inner loop:                    mise run smoke
  Pre-merge gate (2 GPUs):            mise run gate
  Fetch more later:                   tools/dev-setup.sh --profile full|oracle|all --no-build
EOF