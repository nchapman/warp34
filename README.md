# warp34

A [fast](#performance) single-binary inference engine for **Qwen 3.5–4**, **PrismML Ternary Bonsai**, and **Qwen-Image-2.1** on **NVIDIA RTX 30 and 40-series GPUs**—outperforming `vLLM`, `SGLang`, and `llama.cpp` across prefill, decode, continuous batching, and long-context coding agents.

[![Release](https://img.shields.io/github/v/release/nchapman/warp34.svg)](https://github.com/nchapman/warp34/releases/latest)
[![Docker](https://github.com/nchapman/warp34/actions/workflows/docker.yml/badge.svg)](https://github.com/nchapman/warp34/actions/workflows/docker.yml)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)
[![CUDA](https://img.shields.io/badge/CUDA-sm__86%20%7C%20sm__89-76b900.svg)](docs/HARDWARE.md)
[![Models on HF](https://img.shields.io/badge/Hugging%20Face-nchapman%2Fmodels-ffd21e.svg)](https://huggingface.co/nchapman/models)

[Quickstart](#quickstart) · [Models](#pick-a-model-for-your-gpu) · [Images](#image-generation--editing) · [Performance](#performance) · [APIs & Agents](#apis--coding-agents) · [Hybrid Routing](#hybrid-localcloud-routing---router-cloud) · [Docs](#documentation)

Written in Rust and CUDA with zero Python and zero NCCL. Built specifically for Qwen's hybrid Gated DeltaNet + full-attention LLMs and `Qwen-Image-2.1` diffusion on RTX 30-series (`sm_86`) and RTX 40-series (`sm_89`) GPUs.

![warp34 embedded web dashboard](docs/assets/dashboard.png)

---

## Quickstart

**Requirements:** Linux `x86_64` (AVX2/FMA), an NVIDIA RTX 30 or 40-series GPU, and a CUDA 13-capable driver (R580+).

> The examples below use `Qwen4-35B-A3B-W4A16-HGPTQ` (runs 100% resident on 24 GB GPUs and automatically tiers on 16 GB GPUs). On **8–12 GB GPUs**, swap in a smaller checkpoint from [Pick a Model for Your GPU](#pick-a-model-for-your-gpu).

### Install binary (Linux)

Downloads a self-contained release bundle (no CUDA toolkit or Docker required):

```sh
curl -fsSL https://raw.githubusercontent.com/nchapman/warp34/main/install.sh | sh
warp34 serve nchapman/Qwen4-35B-A3B-W4A16-HGPTQ
```

Upgrade anytime with `warp34 update` (or `warp34 update --check`).

### Docker

Requires [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html):

```sh
docker run --rm --gpus all -p 127.0.0.1:8000:8000 \
  -v ~/.cache/huggingface:/root/.cache/huggingface \
  ghcr.io/nchapman/warp34:latest \
  serve nchapman/Qwen4-35B-A3B-W4A16-HGPTQ
```

### Build from source

Requires CUDA 13.4 (`/usr/local/cuda` or `/opt/cuda`) and [mise](https://mise.jdx.dev/):

```sh
git clone https://github.com/nchapman/warp34.git && cd warp34
mise install && mise run build
./target/release/warp34 serve nchapman/Qwen4-35B-A3B-W4A16-HGPTQ
```

*(Tip: set `WARP34_ARCH=sm_89` or `sm_86` before `mise run build` to compile only your GPU arch.)*

**Developing on a fresh or rented GPU box?** `tools/dev-setup.sh` installs the toolchain, builds, and fetches only the checkpoints/donors your work needs (`--profile none|core|full|oracle|all`) — portable across Vast, Runpod, bare metal, and local. See [`docs/DEV_SETUP.md`](docs/DEV_SETUP.md).

### Verify

`warp34 serve` downloads the checkpoint, auto-fits `tq4` KV context (up to `256K`), and enables `MTP-3` speculation automatically:

```sh
curl -fsS http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "nchapman/Qwen4-35B-A3B-W4A16-HGPTQ",
    "messages": [{"role": "user", "content": "Say hello in one sentence."}],
    "max_tokens": 64
  }'
```

Open **`http://127.0.0.1:8000/`** for the live dashboard, **`/playground`** to test every API, and **`/connect`** for copy-paste coding-agent configs. Pass `--no-webui` for an API-only server.

---

## Highlights

- **Purpose-built CUDA kernels:** Shared-weight `W4A8`/`W2A8` INT8 IMMA prefill, Marlin `W4A16`/`W2A16` decode, native `1.75 bpw` 5-Trit ternary GEMV/MMA, fused GDN recurrence, and lossless `MTP-3` / batched `DFlash2` speculation.
- **Zero-config VRAM & long context:** Built-in 4-bit TurboQuant KV (`tq4`, 3.07× compression) and an automatic memory planner fit Vision, `MTP-3`, and `128K–256K` context on one card with zero flags.
- **180B `Qwen3.8-Flash-Next` on 1–2 consumer GPUs:** Streams n-gram tables via `mmap`, caches hot experts in VRAM, prefetches cold experts over PCIe, and evaluates misses on AVX-512/AVX2 CPU.
- **Native image generation & editing (`Qwen-Image-2.1`):** Full text-to-image, single/multi-image editing, and 4-channel RGBA transparency via CLI (`warp34 image`), OpenAI `/v1/images/*`, and 1-click Web Playground editing.
- **All APIs in one binary:** OpenAI Chat/Completions, Responses, and Images, Anthropic Messages (with `<think>`-aware XGrammar structured outputs & tool constraints), and zero-decode `/v1/systemone` & `/v1/decisions` classifiers.
- **Multi-GPU & Multi-LoRA:** Native `TP=2`/`TP=4` and in-process Data Parallelism (`--dp` with shared Host-RAM prefix pool) without NCCL or `--ipc=host`, plus up to **62 hot-swappable LoRA adapters** (`--lora-modules`).

---

## Pick a Model for Your GPU

All checkpoints below come from [`nchapman/models`](https://huggingface.co/nchapman/models) and run with **zero extra flags** (`warp34 serve <model>`). Standard upstream `FP16`/`BF16`, `GPTQ`, `AWQ`, `AutoRound`, and `compressed-tensors` Qwen checkpoints also work out of the box—see [`docs/MODELS.md`](docs/MODELS.md) and [`docs/HGPTQ.md`](docs/HGPTQ.md).

| GPU VRAM | Recommended Checkpoint (`nchapman/...`) | Footprint (`128K tq4`) | Notes |
|---|---|---:|---|
| **8 GB** | `Qwen3.5-9B-W2.6A16-HGPTQ-RCO` | `6.0 GiB` | Vision + `MTP-3` + `128K` on 8 GB; ultra-compact alt: `Ternary-Bonsai-2-9B-warp34` (`1.75 bpw`) |
| **12 GB** | `Qwen3.5-9B-W4A16-HGPTQ` | `8.6 GiB` | Full 4-bit quality; 27B alts: `Ternary-Bonsai-2.5-27B-warp34` (`1.75 bpw`) or `Qwen3.8-27B-W2.2A16-HGPTQ-RCO` |
| **16 GB** | `Qwen3.8-27B-W2.6A16-HGPTQ-RCO` | `14.6 GiB` | Flagship 27B; MoE alts: `Qwen4-35B-A3B-W4A16-HGPTQ` (auto-tiered) or `Qwen3.6-35B-A3B-W2.6A16-HGPTQ-RCO` |
| **1× 24 GB** | `Qwen4-35B-A3B-W4A16-HGPTQ` | `~20.5 GiB` | Flagship Qwen4 MoE (resident + `MTP-3` + Vision); dense alt: `Qwen3.8-27B-W4A16-HGPTQ` (`~19 GiB`) |
| **2× 24 GB** (`--tp 2`) | `Qwen3.8-Flash-Next-W2.6A16-HGPTQ-RCO` | `20.8 GiB/GPU` | Flagship 180B MoE + `128K–256K` + `MTP-3` / `DFlash2` |

**PrismML Ternary Bonsai (`1.75 bpw` native 5-Trit):** `Ternary-Bonsai-2-2B-warp34`, `Ternary-Bonsai-2-4B-warp34`, `Ternary-Bonsai-2-9B-warp34`, and `Ternary-Bonsai-2.5-27B-warp34` run directly with `warp34 serve nchapman/<model>` (automatic `MTP-3` on `4B`/`9B`/`27B`).

### Image Generation & Editing

`warp34` runs **`Qwen-Image-2.1`** and **`Qwen-Image-2.1-Turbo`** for text-to-image, single/multi-image editing, and native RGBA transparency—use `nchapman/Qwen-Image-2.1-Turbo-W4A16-HGPTQ` or `nchapman/Qwen-Image-2.1-W4A16-HGPTQ` (`~10 GiB` weights, fits on 1× 16–24 GB GPU), or upstream `Qwen/Qwen-Image-2.1*` (`BF16`, `2× 24 GB` `--tp 2`):

```sh
# CLI generation (add --image input.png to edit, --rgba for transparent PNG)
warp34 image nchapman/Qwen-Image-2.1-Turbo-W4A16-HGPTQ \
  -p "A macro photo of a mechanical watch" --size 1024x1024 -o watch.png

# OpenAI-compatible HTTP server (/v1/images/generations, /v1/images/edits, & Web Playground)
warp34 serve nchapman/Qwen-Image-2.1-Turbo-W4A16-HGPTQ
```

---

## Performance

### `Qwen3.5-9B` (`MTP-3`) vs. `vLLM`, `SGLang`, and `llama.cpp`

End-to-end HTTP serving p50 (`tok/s`, `FP16` KV) on **`1× RTX 3090 Ti`**:

| Workload | **`warp34`** | `vLLM 0.34.0` | `SGLang v0.5.23` | `llama.cpp` | `warp34` lead |
|---|---:|---:|---:|---:|---:|
| **Cold 4K prefill** | **`8,223`** | `4,801` | `4,539` | `4,892` | **`+68%–81%`** |
| **Cold 115K prefill** | **`4,097`** | `2,875` | `2,885` | `3,124` | **`+31%–43%`** |
| **Single-stream decode (`C=1`)** | **`233.5`** | `180.6` | `179.2` | `194.4` | **`+20%–30%`** |
| **Batched decode (`C=16`)** | **`1,346.4`** | `1,276.8` | `881.5` | *crash* | **`+5%–53%`** |
| **Coding agent (`64K` ctx)** | **`42.3`** | `22.9` | `27.2` | `31.8` | **`+33%–85%`** |
| **Coding agent (`120K` ctx)** | **`19.5`** | `11.2` | `13.2` | `15.1` | **`+29%–74%`** |

On **`2× RTX 3090 Ti` PCIe**:

| Workload | **`warp34`** | `vLLM 0.34.0` | `SGLang v0.5.23` | `llama.cpp` | `warp34` lead |
|---|---:|---:|---:|---:|---:|
| **Cold 4K prefill** | **`8,408`** | `5,282` | `5,044` | `4,169` | **`+59%–102%`** |
| **Cold 115K prefill** | **`5,492`** | `3,902` | `3,742` | `3,119` | **`+41%–76%`** |
| **Single-stream decode (`C=1`)** | **`338.6`** | `232.6` | `251.4` | `217.0` | **`+35%–56%`** |
| **Batched decode (`C=16`)** | **`1,675.8`** | `1,354.0` | `1,264.5` | *crash* | **`+24%–33%`** |
| **Coding agent (`64K` ctx)** | **`49.8`** | `27.5` | `34.1` | `30.5` | **`+46%–81%`** |
| **Coding agent (`120K` ctx)** | **`26.4`** | `14.2` | `17.2` | `15.2` | **`+53%–86%`** |

*Details & methodology: [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md#head-to-head-qwen35-9b-mtp-3-vs-vllm-sglang-and-llamacpp).*

### vs. specialized consumer-GPU engines

End-to-end HTTP serving p50 (`tok/s`, `W4A16-HGPTQ`):

| Engine | Specialty | Workload | Competitor | **`warp34`** | `warp34` lead |
|---|---|---|---:|---:|---:|
| **[`ninfer-3090`](https://github.com/Don-Chad/ninfer-3090)** | `27B` `1× 3090 Ti` *(MTP)* | `C=1` / `C=8` / agent / primed | `94.1` / `260.3` / `69.2` / `39.8` | **`109.1` / `417.2` / `96.0` / `109.6`** | **`+16%` – `2.75×`** |
| **[`qwen38-flash-next-3090`](https://github.com/DominikBucko/qwen38-flash-next-3090)** | `180B` `1× 3090 Ti` *(MTP)* | chat / `6K` code / primed | `30.6` / `21.2` / `10.2` | **`53.7` / `26.3` / `49.6`** | **`+24%` – `4.86×`** |
| **[`qwen38-flash-next-2x3090`](https://github.com/DominikBucko/qwen38-flash-next-2x3090)** | `180B` `2× 3090 Ti` *(MTP)* | chat / `6K` code / primed | `55.6` / `28.3` / `20.5` | **`99.4` / `39.1` / `93.1`** | **`+38%` – `4.54×`** |
| **[`Strata v0.2.17`](https://github.com/Niko1221/Strata)** | `180B` `1× 3090 Ti` *(DFlash2)* | chat / prefill / primed / agent | `80.9` / `23.6` / **`82.9`** / **`64.7`** | **`83.9`** / **`32.1`** / `74.0` / `58.4` | **`+4%` / `+36%`; `-10%` primed/agent** |
| **[`Strata v0.2.17`](https://github.com/Niko1221/Strata)** | `180B` `1× 4090` *(DFlash2)* | chat / prefill / primed / agent | `118.0` / `40.3` / `109.4` / `98.0` | **`120.0` / `49.0` / `118.6` / `101.1`** | **`+2%` – `+22%`** |
| **[`Strata v0.2.17`](https://github.com/Niko1221/Strata)** | `180B` `2× 3090 Ti` *(DFlash2)* | chat / prefill / primed / agent | `120.9` / `37.1` / `112.8` / `96.1` | **`140.1` / `51.0` / `123.5` / `123.6`** | **`+10%` – `+38%`** |
| **[`Strata v0.2.17`](https://github.com/Niko1221/Strata)** | `180B` `2× 4090` *(DFlash2)* | chat / prefill / primed / agent | `132.7` / `51.1` / `113.1` / `112.6` | **`179.6` / `68.5` / `178.7` / `184.7`** | **`+34%` – `+64%`** |

*Competitor configs, commits, & `W2.6-RCO` numbers: [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md#head-to-head-vs-specialized-consumer-gpu-engines-12-rtx-3090-ti--12-rtx-4090).*

### Single-stream decode across Q4 models (`W4A16-HGPTQ` + `MTP-3`)

| Model | 1× RTX 3090 Ti | 1× RTX 4090 | 2× RTX 3090 Ti | 2× RTX 4090 |
|---|---:|---:|---:|---:|
| **`Qwen3.5-9B`** | `234 tok/s` | `253 tok/s` | `339 tok/s` | `369 tok/s` |
| **`Qwen3.8-27B`** | `150 tok/s` | `162 tok/s` | `252 tok/s` | `246 tok/s` |
| **`Qwen3.6-35B-A3B`** | `429 tok/s` | `512 tok/s` | `553 tok/s` | `672 tok/s` |
| **`Qwen3.8-Flash-Next`** *(180B)* | `54 tok/s` *(DFlash2 `84`)* | `58 tok/s` *(DFlash2 `120`)* | `99 tok/s` *(DFlash2 `140`)* | `117 tok/s` *(DFlash2 `180`)* |

*`W2.6-RCO` vs. `W4A16`, budget GPUs (8–16 GB), & measurement notes: [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md#single-stream-decode-across-q4-models-w4a16-hgptq--mtp-3).*

---

## APIs & Coding Agents

A single `warp34 serve` instance speaks all protocols simultaneously with shared hybrid prefix caching:

- **OpenAI:** `/v1/chat/completions`, `/v1/completions`, `/v1/responses`; `/v1/images/generations` & `/v1/images/edits` *(when serving `Qwen-Image-2.1`)*
- **Anthropic:** `/v1/messages`, `/v1/messages/count_tokens` (native `thinking` + `tool_use`, strips Claude Code billing headers so prefix caches stay warm)
- **Decisions:** `/v1/systemone`, `/v1/decisions` (single-prefill zero-decode classification)
- **UI & Metrics:** `/` dashboard, `/playground`, `/connect`, `/metrics` (Prometheus)

Connect **Claude Code** directly (or open `http://127.0.0.1:8000/connect` for Codex CLI, OpenCode, Pi, Aider, and SDK snippets):

```sh
ANTHROPIC_BASE_URL=http://127.0.0.1:8000 \
ANTHROPIC_AUTH_TOKEN=warp34 \
claude --model "nchapman/Qwen3.8-27B-W4A16-HGPTQ"
```

Common flags (`--tp 2`, `--draft-model`, `--lora-modules`, `--api-key-env`, `--offline`, Docker non-root/multi-GPU) and terminal chat (`warp34 chat`) are documented in [`docs/SERVING.md`](docs/SERVING.md).

### Hybrid Local/Cloud Routing (`--router-cloud`)

`warp34 serve` includes an optional in-process **cascade router** with no extra GPU model. On each new task the loaded workhorse self-assesses a routing lane (`LOCAL`/`CLOUD`) via its own in-process decision readout — local-biased, since the workhorse handles most coding work — and a periodic difficulty re-assessment (`--router-reassess <turns>`, default 10) rides the warm conversation KV cache to escalate a held-local session to cloud only on demonstrated, repeated struggle. Easy turns stay on your local GPU; only tasks that genuinely exceed it spill to a single frontier-capable cloud model using live pricing and endpoints auto-detected via [`models.dev`](https://models.dev/):

```sh
OPENROUTER_API_KEY=... \
warp34 serve nchapman/Ternary-Bonsai-2.5-27B-warp34 \
  --router-cloud openrouter/anthropic/claude-opus-4.6
```

Point any client at the router model alias (`"<model>-router"`) and track per-model splits and live cloud spend on the `/` dashboard. Omit `--router-cloud` for local-only serving, so no cloud spend occurs unless you explicitly configure a cloud model. Add `--router-escalate "send all cuda coding to cloud"` (repeatable) for a natural-language override that always spills matching tasks. Intake re-assesses on each new human turn (with the prior assistant response as context), and the sticky cloud hold applies only within an agent tool-loop — so a trivial follow-up in a long-lived chat returns to local instead of riding cloud forever.

- **Best fit:** Multi-turn coding agents (DeepSWE, Terminal-Bench, SWE-bench), STEM reasoning QA (GPQA Diamond), and multimodal vision QA (MMMU-Pro).
- **Status (experimental):** The routing signals are still being calibrated per workhorse. The rescue path works end-to-end — on SWE-bench Verified `django__django-11087`, Ornith-1.5-9B fails (123 calls, no patch) while the router escalates it to `qwen3.8-max`, which solves it cleanly (33 calls). See [`docs/STATE.md`](docs/STATE.md) for the current measurements.
- **Spillover is protocol-matched:** an OpenAI Chat request spills to a Chat-capable cloud endpoint, an OpenAI Responses request to a `/responses` endpoint, and an Anthropic Messages request to an Anthropic-native endpoint. A cross-protocol pairing fails fast with an ingress-shaped `503` rather than being translated across APIs. Prompt content ships to configured cloud providers unguarded, so only configure providers you trust.

---

## Scope & Limitations

- **Qwen family only:** Qwen 3.5–3.8, `Qwen3.8-Flash-Next`, `PrismML Ternary Bonsai` (Qwen-architecture), `Qwen-Image-2.1`, and `GLiDE`/`d3` decision models. For Llama, Mistral, Gemma, or DeepSeek, use `vLLM`, `SGLang`, or `llama.cpp`.
- **Hardware & OS:** Linux `x86_64` with NVIDIA RTX 30-series (`sm_86`) or RTX 40-series (`sm_89`) GPUs. No macOS, Windows, ROCm, or pre-Ampere support.
- **Single-node only:** Supports `TP=1`/`2`/`4` and in-process `--dp` on one machine; multi-node distributed serving is out of scope.

---

## Documentation

- **Using `warp34`:** [Benchmarks](docs/BENCHMARKS.md) · [Models & Quantization](docs/MODELS.md) · [HGPTQ & W2.6-RCO](docs/HGPTQ.md) · [Serving & CLI](docs/SERVING.md) · [Flash-Next 180B](docs/QWEN_FLASH_NEXT.md)
- **APIs:** [OpenAI & Anthropic Wire Contracts](docs/GENERATIVE_APIS.md) · [Structured Outputs & Tools](docs/STRUCTURED_OUTPUTS.md) · [Decision APIs](docs/DECISION_MODELS.md) · [Metrics & Dashboard](docs/METRICS.md)
- **Internals:** [Architecture & Roadmap](docs/ROADMAP.md) · [GPU Hardware Guide](docs/HARDWARE.md) · [Feature Inventory](docs/FEATURES.md) · [Benchmark Harness](benchmarks/perf/README.md)

---

## Development & License

```sh
mise run check-quick   # fmt + clippy (cuda & cpu) + rustdoc + SIMD & CUDA binary gates
mise run test-quick    # fast GPU unit tests
mise run check         # full release gate + compute-sanitizer
```

Contributions are welcome—see [`CONTRIBUTING.md`](CONTRIBUTING.md). Built on ideas and reference designs from [vLLM](https://github.com/vllm-project/vllm), [Marlin](https://github.com/IST-DASLab/marlin), [SGLang](https://github.com/sgl-project/sglang), [`vllm.cpp`](https://github.com/localai-org/vllm.cpp), [TurboQuant](https://arxiv.org/abs/2504.19874), [`qwen38-flash-next-2x3090`](https://github.com/DominikBucko/qwen38-flash-next-2x3090), and [`Strata`](https://github.com/Niko1221/Strata).

Licensed under the [Apache License 2.0](LICENSE). See [`NOTICE`](NOTICE) for third-party attributions.
