# Model acquisition

`warp34` accepts a local checkpoint directory or a Hugging Face repository ID:

```sh
# Download on first use, then load the model. No Python/CLI dependency.
warp34 serve --model nchapman/Qwen3.5-4B-W4A16-HGPTQ

# Reproducible deployment: use a full 40-character commit SHA.
warp34 serve --model username/modelname --revision <commit-sha>

# No network access or cache writes; also works with read-only cache mounts.
warp34 serve --model nchapman/Qwen3.5-4B-W4A16-HGPTQ --offline

# Local directories never contact the Hub.
warp34 generate --model /models/qwen --prompt 'Hello'
```

Acquisition is shared by `generate`, `bench`, `greedy-diff`, `dump-diff`, `serve`,
and `chat`. Live `profile-diff` forwards these options to its nested `bench`;
comparison of saved profiles does not resolve or download models and ignores
Hub acquisition options. Argument
validation and acquisition happen before CUDA initialization. The original Hub ID
remains the public API model name and the model identifier in benchmark reports.

## Qwen4-35B-A3B

For everyday speed and single-GPU (`24 GB`) fit, use the calibrated `W4A16-HGPTQ` + 4-bit `Custom-LUT4` PLE checkpoint (`30.24 GiB` across 51 shards; `166.4 / 327.7 tok/s` plain / `MTP-3` on `1× RTX 3090 Ti`, `186.5 / 398.3 tok/s` on `2× RTX 3090 Ti`):

```sh
warp34 chat nchapman/Qwen4-35B-A3B-W4A16-HGPTQ --speculative mtp --mtp-k 3

# Or prefetch and verify the pinned revision with the HF CLI:
hf download nchapman/Qwen4-35B-A3B-W4A16-HGPTQ --revision 5e82597bf93ef293cf22863e7aaa4d367e0469d5
hf cache verify nchapman/Qwen4-35B-A3B-W4A16-HGPTQ --revision 5e82597bf93ef293cf22863e7aaa4d367e0469d5
warp34 chat nchapman/Qwen4-35B-A3B-W4A16-HGPTQ --revision 5e82597bf93ef293cf22863e7aaa4d367e0469d5 --offline --speculative mtp --mtp-k 3
```

### Official BF16 checkpoint (capacity path)

```sh
warp34 chat Qwen/Qwen4-35B-A3B

# Or prefetch and verify the exact tested revision with the HF CLI:
hf download Qwen/Qwen4-35B-A3B --revision c06f0c19d9411aba77f8d5948f69ae825c7161cb
hf cache verify Qwen/Qwen4-35B-A3B --revision c06f0c19d9411aba77f8d5948f69ae825c7161cb
warp34 chat Qwen/Qwen4-35B-A3B --revision c06f0c19d9411aba77f8d5948f69ae825c7161cb --offline
```

No converter or quantized copy is needed. Allow about **114 GB on disk** and
**61.5 GiB of pinnable host RAM for routed experts** with native MTP (60 GiB
with `--speculative off`), **plus** RAM for the OS, staging and runtime. TP=2
splits the expert memory across ranks; it does not halve the aggregate host
requirement. The original weights are BF16; warp34 executes them in FP16.
KV cache precision is separate: use `--kv-format fp16` for unquantized KV.
Use this path when you need the original weights, not for maximum throughput.
On RTX 3090 Ti, short greedy runs decoded at 2.1–6.9 tokens/s across the tested
TP/KV/speculation settings: the GPUs read the routed experts across PCIe.
See [STATE.md](STATE.md) for the oracle comparisons and scope of testing.

To replay the short-text comparison from the repo root on a cached snapshot:

```sh
warp34 greedy-diff Qwen/Qwen4-35B-A3B --offline --tp 1 --speculative off \
  --ctx-size 512 --kv-format tq4 --golden tools/oracle/goldens/qwen4_35b_a3b_vllm_bf16.json
```

Use `qwen4_35b_a3b_hf_bf16.json` in the same directory for the separate
Transformers eager CPU reference. Both use the original weights and identical
input IDs; they do **not** produce identical greedy continuations.

To check retrieval on both sides of Qwen4's 2,048-token sparse-attention budget,
start a single-replica server, then run the probe in another terminal:

```sh
warp34 serve Qwen/Qwen4-35B-A3B --offline --tp 1 --dp 1 --speculative off \
  --kv-format tq4 --ctx-size 3584 --max-model-len 3200 --max-num-seqs 1
python3 tools/oracle/qwen4_qsa_retrieval.py --base-url http://localhost:8000
```

The probe checks its input IDs against the pinned vLLM fixture before each
completion. It reports whether the first token retrieved the requested color
and how much of the first-step top-5 probability mass each engine assigned
to that color. Allow several minutes per prompt on PCIe.

## Revisions, cache, and offline mode

- `--revision` accepts a branch, tag, or full commit SHA; the default is `main`.
  When `--revision` is a pinned 40-character commit SHA and a verified snapshot
  manifest already exists in the local cache, `warp34` reuses the snapshot immediately
  with zero network round-trips. For mutable refs (`main`, tags, or branches),
  online startup queries the repository info once to resolve the current commit SHA
  and skips the file-tree download walk if that commit is already verified on disk.
  If Hugging Face returns a transient network, timeout, rate-limit (HTTP 429), or
  server error (HTTP 5xx) while resolving a mutable ref, `warp34` logs a warning and
  falls back to a verified complete cached snapshot if one exists locally (while
  keeping explicit 401/403/404 and incomplete-snapshot checks fail-closed).
- Metadata and weights are fetched by the **same immutable commit**, not by a
  branch that could change midway through downloading. The resolved commit is
  printed to stderr. A mutable cache ref is published atomically only after the
  selected checkpoint is complete and validated.
- `--offline` or `HF_HUB_OFFLINE=1` forbids all Hub access. A named revision must
  have an exact cached `refs/<revision>` mapping; a commit SHA selects its exact
  snapshot. There is no fallback to an arbitrary directory under `snapshots/`.
- Local directories remain local. Passing a revision alongside a local directory
  is an error rather than silently ignoring the revision.
- The native client is pinned to Hugging Face's `hf-hub` 1.0.0, including its native
  Xet transfer support. It uses the standard `models--owner--repo/{blobs,refs,snapshots}`
  layout, interoperable with `hf download` / Python `huggingface_hub`.
- warp34 additionally records the required file list under each repository's
  `.warp34/<commit>.json` (and `.warp34/lora-<commit>.json` for LoRA adapters). This is bookkeeping, not another copy of model weights.
  Offline startup checks every recorded file. Existing caches made by other tools
  without that manifest are accepted after checking configuration, tokenizer,
  available decision heads, Safetensors headers, and every indexed shard. Without
  network metadata, optional upstream files absent from such a cache cannot be
  discovered; use one online acquisition to record the full selected file set.
- HTTP transport, authentication, redirects, retries, locking, and Xet transfers
  use the released SDK's behavior without a custom HTTP client or endpoint policy.
  The SDK does not configure HTTP request timeouts, so a stalled endpoint can
  block online startup. Use offline mode when startup must not depend on Hub
  availability.
- An interrupted acquisition fails rather than returning a partial checkpoint.
  Retry the same command to reuse completed cached files. Disk and permission
  errors are surfaced; warp34 does not delete or garbage-collect existing cache
  entries. No promise of resuming every individual file at the last byte is made.

### DFlash2

Target and draft repositories have **independent revisions**:

```sh
warp34 serve --model nchapman/SenseNova-Loop-9B-W4A16-HGPTQ \
  --revision <target-commit> \
  --speculative dflash2 --draft-model nchapman/SenseNova-Loop-9B-DFlash2-W4A16-HGPTQ \
  --draft-revision <draft-commit>
```

Both default to their own `main`; the target's revision is never applied to the
unrelated draft repository. `--offline` applies to both. Drafters may omit a
separate tokenizer because the target supplies it. Native MTP shares target
weights and has no separate download or revision.

## Standard environment and authentication

| Variable | Behavior |
|---|---|
| `HF_HUB_CACHE` | Explicit Hub cache directory; overrides `HUGGINGFACE_HUB_CACHE` and `HF_HOME/hub` |
| `HUGGINGFACE_HUB_CACHE` | SDK-supported legacy cache-directory fallback |
| `HF_HOME` | HF state directory; defaults to `$XDG_CACHE_HOME/huggingface`, or `$HOME/.cache/huggingface` |
| `HF_TOKEN` | Authentication token; takes precedence over the saved login |
| `HF_TOKEN_PATH` | SDK checks this token file before falling back to `$HF_HOME/token` |
| `HF_HUB_OFFLINE` | Disable Hub access (`1`, `ON`, `YES`, or `TRUE`, case-insensitive) |
| `HF_HUB_DISABLE_IMPLICIT_TOKEN` | SDK credential opt-out: any non-empty value disables lookup (including `0`); unset to enable |
| `HF_HUB_DISABLE_PROGRESS_BARS` | Suppress transfer progress; normal resolution/result messages remain |
| `HF_ENDPOINT` | Explicit Hub-compatible endpoint override; defaults to `https://huggingface.co` |

Authentication, endpoint, and cache environment settings are resolved by
`hf-hub` itself; warp34 does not implement a second credential lookup or override
the SDK's transport policy. warp34 maps `--offline`/`HF_HUB_OFFLINE` to the SDK's
`local_files_only` lookup and controls its own progress reporter.

An existing `hf auth login` is recognized, but installing that CLI is **optional**:
exporting `HF_TOKEN` is sufficient. Tokens are not accepted as CLI flags, written
to manifests, or included in download errors. Endpoint overrides are operator
configuration—only point `HF_ENDPOINT` at a service you trust with your credentials.

For gated models, accept the repository's license/access conditions on Hugging
Face and authenticate as an authorized user. Private/not-found, denied access,
missing revisions, network errors, cache locks, and filesystem failures have
separate diagnostic guidance. Offline Hub loads make no network requests;
local-path loads bypass the Hub client entirely.

## Downloaded assets and safety

The downloader selects the formats the existing runtime can actually load:

- Root model configuration, generation/quantization configuration, tokenizer
  assets, chat templates, decision configuration (`decision_config.json`), and
  image/video processor metadata when present.
- `model.safetensors.index.json` and **exactly its referenced shards**, or
  `model.safetensors` for an unsharded checkpoint.
- `readout.safetensors` when present, so `CodeReadout` decision-model heads (`GLiDE` and `d3`) are not silently omitted.

It does not fetch alternate checkpoints just because their names end in
`.safetensors`, nor pickle/PyTorch `.bin`, GGUF, training artifacts, or repository
Python code. Traversal/glob paths in shard indexes are rejected. Required files
cannot be silently skipped if the server returns a per-file 404.

Repository IDs do **not** imply arbitrary architecture support. Supported targets
are the existing Qwen 3.5/3.6/3.8 hybrid dense/MoE families; DFlash2 uses its explicit
drafter configuration path and native BF16/FP16 weights. Configuration validation
runs before downloading weights, and existing runtime geometry/quantization
checks still apply. There is no `trust_remote_code` switch and no repository code
execution.

## Supported architectures and quantization formats

| Category | Supported formats & configurations |
|---|---|
| **Architectures** | `Qwen3_5ForCausalLM` / `Qwen3_5ForConditionalGeneration` (dense `0.8B`, `2B`, `4B`, `9B`, `27B`), `Qwen3_5MoeForCausalLM` / `Qwen3_5MoeForConditionalGeneration` (`35B-A3B` 256-expert MoE), `Qwen4ExpForCausalLM` / `Qwen4ExpForConditionalGeneration` (`Qwen3.8-Flash-Next` 512-expert MoE with `HyperConnection`, `QSA`, `PLE`, and `Qwen4MTP`), **`Qwen4MoeForCausalLM` / `Qwen4MoeForConditionalGeneration` and dense `Qwen4ForCausalLM` / `Qwen4ForConditionalGeneration`** (`model_type` `qwen4_moe` / `qwen4`, normalized to `qwen4_exp` at load; dense is `num_experts == 0` + no `ple_layer_ids`; ships an embedded Qwen4 chat-template fallback), `DFlashDraftModel` (`4B`, `27B`, `Flash-Next`), PEFT LoRA adapters (`--lora`), and System One decision heads (`CodeReadout` `GLiDE` & `d3`, `CausalLm`). |
| **Weight Quantization** | `W4A16-HGPTQ` (block-Hadamard `H_64` / `H_16` `compressed-tensors` `pack-quantized`, `group_size in {32, 64, 128}` or channelwise), mixed `W2.6A16-HGPTQ-RCO` & `W2.2A16-HGPTQ-RCO` (`2-bit U2B2` + `4-bit U4B8` + online `8-bit U8B128` `lm_head`), shared-weight `W4A8` INT8-IMMA prefill on `sm_86`/`sm_89` (zero extra weight VRAM), standard `GPTQ` (`sym=true` and `sym=false`, `4-bit` and `8-bit`, `desc_act=false`), `AWQ` (`4-bit`, symmetric and asymmetric), `compressed-tensors` (`pack-quantized` `4-bit` and `8-bit`, symmetric and asymmetric), `AutoRound` (`4-bit`, symmetric and asymmetric), FP8 / `lut4-gptq` `PLE`, and unquantized `FP16` / `BF16` (see [`docs/HGPTQ.md`](HGPTQ.md)). |
| **KV Cache Policies** | `--kv-format auto` (default: `tq4`, stepping down to `tq4_all` in `serve` when needed to fit full context), `--kv-format fp16` / `bf16` (`512 B/row` 16-bit baseline), `--kv-format fp8` (`1.94×` hardware `FP8_E4M3` `264 B/row` on `sm_89+`), `--kv-format q8_0` (`1.88×` compression, `272 B/row`), `--kv-format tq4` (`3.07×`–`3.10×` hybrid: rotated `Q8_0` or `FP8_E4M3` on the 4 tail-anchor full-attention layers + rotated LSQ `TQ4` `132 B/row` on preceding layers), and `--kv-format tq4_all` (`3.88×` uniform `TQ4` `132 B/row`). |
| **Context Auto-Fit** | `-c, --ctx-size <auto\|tokens>` (default: `auto` up to `256K` / `262,144` tokens in `serve`, `16K` in `chat`, `4K` in `generate`). On tiered-MoE models (`Qwen3.8-Flash-Next`), `select_tiered_moe_auto_fit_pages` (`crates/warp34-host/src/model/rank_capacity.rs`) balances KV context against per-layer GPU hot experts (`hot >= 75%` above `128K`, `hot >= 64` dynamic-LRU floor across `[64K, 128K]`; see [`docs/SERVING.md`](SERVING.md)). |
| **Multi-GPU & Offload** | `--tp 1`, `--tp 2` (NVLink P2P VRAM or pinned-sysmem PCIe), and `--tp 4` (`EP=4` 100% VRAM-resident 512-expert MoE); `--moe-offload auto\|gpu-lru\|cpu-hybrid` with three-tier 0-ULP CPU MoE evaluation (`AVX-512`, `AVX2+FMA+F16C`, or portable scalar). |

## Library callers and tests

`warp34_host::hub::resolve_model` is the explicit acquisition API. The older
`loader::resolve_hf_model_dir` remains **cache-only** for library users and test
fixtures; missing large GPU fixtures never automatically download during tests.
Its cache root also respects the standard `HF_HOME`/`HF_HUB_CACHE` precedence.

Deterministic tests use the real Rust client against an in-process HTTP Hub
fixture, with isolated caches and explicit SDK options. Child-process tests
exercise the production entrypoint's SDK environment and saved-login behavior
without mutating the parent test process's environment. Tests cover revision pinning, filtering, reuse, credentials,
offline misses, partial snapshots, sharded weights, unsupported architectures,
and redacted access errors. Live Hub qualification is separate from the normal
suite and is not required for offline test runs.
