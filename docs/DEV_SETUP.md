# Development Setup

warp34 development runs on any Linux box with a CUDA 13.x toolkit and 1–2× RTX
30/40-series GPUs. Setup is **portable and provider-agnostic**: one script installs
the toolchain, builds, and fetches only what a given kind of work needs. Vast.ai,
Runpod, bare metal, and local machines all use the same path.

## Quick start (any machine)

From a fresh CUDA 13.x devel box (e.g. `nvidia/cuda:13.4.1-devel-ubuntu24.04` or
`vastai/base-image:cuda-13.4.2-cudnn-devel-ubuntu24.04-py312`):

```sh
git clone git@github.com:nchapman/warp34.git && cd warp34
tools/dev-setup.sh                 # toolchain + build + core checkpoints
mise run smoke                     # fast inner-loop verification
```

`dev-setup.sh` is idempotent — re-run it any time. It:

1. installs build deps (`build-essential cmake nasm git curl …`, detecting apt/dnf/pacman/brew),
2. checks for `nvcc` 13.x (tells you how to get it if missing; it does not install CUDA itself),
3. installs [mise](https://mise.jdx.dev) and the pinned toolchain from `.mise.toml`
   (rust 1.99, node 24, pnpm 12, python 3.12, cargo-llvm-cov),
4. builds the release binary with CUDA kernels + embedded dashboard (`mise run build`),
5. fetches the selected **profile** (below), accelerated with `hf_transfer`.

## Selective prep profiles

Don't download everything up front — fetch what the work needs. Each profile is
idempotent (only missing items download):

| Profile | Fetches | Enables |
| --- | --- | --- |
| `none` | nothing beyond toolchain + build | compiling, CPU tests, clippy |
| `core` *(default)* | 4B/9B core checkpoints | `smoke`, `test-quick`, `bench-gate`, `oracle-greedy` |
| `full` | full fleet (2B→35B-A3B, Flash-Next, Qwen-Image) | `qualify`, `bench-all`, `bench-gate-full`, `needle-gates` |
| `oracle` | core + vLLM 0.34.0 (pip) + SGLang 0.5.23 (Docker image) | `oracle-dump`, `profile-live`, vision/parity captures |
| `all` | full + oracle donors | everything |

```sh
tools/dev-setup.sh --profile full --no-build      # add the full fleet later
tools/dev-setup.sh --profile oracle --no-build    # add parity donors later
mise run test-prep                                # core checkpoints only
mise run test-prep-all                            # full fleet only
mise run oracle-prep                              # donors only
```

Oracle goldens/fixtures are **git-tracked** — they arrive with the clone, no
download needed. The SGLang donor runs in its pinned Docker image, so the `oracle`
profile needs Docker on the host (vLLM-based parity works without it).

## Renting a Vast.ai box (thin wrapper)

`tools/vast/up.sh` rents a machine via the vastai skill and runs the **same**
`dev-setup.sh` — no Vast-specific setup logic. It rsyncs your local working source
to the box (git-tracked + new files, excluding build artifacts), so **no git
credentials are needed on it** (Vast refuses SSH agent forwarding).

**Always rent a 2× box** (`2x3090` / `2x4090`). `gate`, `qualify` and `soak` hard-require
2 visible GPUs — `tools/run_suite.py` preflight refuses fewer — and their single-GPU
stages simply pin to the first card. A 1× rental cannot run any release suite, so
there is no 1× use case for warp34 verification.

```sh
export VAST_API_KEY=…                              # already in your secrets env
tools/vast/up.sh 2x3090                            # ~$0.30/hr, core profile
tools/vast/up.sh 2x4090 --profile full             # ~$0.64/hr, full fleet
tools/vast/up.sh 2x3090 --profile oracle --bid     # spot, + donors
tools/vast/up.sh sync <id>                         # push local source changes
tools/vast/up.sh destroy <id>                      # stop ALL billing
```

It shows the chosen offer and asks before creating (real money). `--yes` skips the
prompt; `--disk N` (default 100 GB) sizes the volume — `full`/`all` need more.

For **any other provider**, rent a CUDA 13.x devel box and run the Quick start
above; nothing in `dev-setup.sh` is provider-specific.

## Prebuilt dev image (fastest spin-up)

`ghcr.io/nchapman/warp34-dev:dev` extends the Vast.ai base image — whose layers
Vast hosts already cache — and pre-bakes the mise toolchain plus a warm Cargo
dependency/kernel cache. A rented box therefore skips the toolchain install and
can reuse unchanged build artifacts. `tools/vast/up.sh` uses it by default;
`dev-setup.sh` detects the pre-baked toolchain and warm `CARGO_TARGET_DIR`. Override
with `--image` / `WARP34_VAST_IMAGE` to use a plain CUDA devel base instead.

CI refreshes the dev image when a `main` push changes build inputs such as
`Dockerfile.dev`, `.mise.toml`, Cargo manifests and lockfile, or the kernel crate.
Host source and dashboard changes don't rebuild it. To refresh it on demand,
run the `docker` workflow on `main` and select `image: dev` (or `both` to also
publish the runtime image). The dev image carries its own BuildKit cache; the
runtime image uses a separate GHCR `:buildcache-main` tag for its build stages.

## Requirements & notes

- **CUDA 13.x `nvcc`** on PATH (or `/opt/cuda/bin`) for the GPU build. The kernels
  build as a `sm_86,sm_89` fatbinary; override with `WARP34_ARCH`.
- **2 GPUs** for `gate`/`qualify`/TP=2 work; `smoke`/`test-quick` run on 1.
- Checkpoints land in the HF cache (`HF_HOME`, default `~/.cache/huggingface`).
- Private repo: on your own machines clone with your normal git auth (SSH key or
  token). The Vast wrapper rsyncs the local source instead, so the rented box needs
  no credentials; re-sync edits with `tools/vast/up.sh sync <id>`.