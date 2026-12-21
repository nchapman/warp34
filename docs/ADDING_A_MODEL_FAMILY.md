# Adding a New Model Family to `warp34`

> Practical playbook distilled from onboarding **Muse Glimmer 1.5** (`0239249..7a5a397`, 65 files, 19 commits) — the first non-Qwen model family in `warp34` (text + ViT-G/14 vision + `DFlash-2` + `head_dim=128` `TQ4` + `TP=1/TP=2/DP=2` + Cascade Router).

Use this guide in phase order when adding any new model family (`ModelFamily::<NewFamily>`). Every gotcha called out in **Pitfalls** below is a real bug that occurred during Muse Glimmer onboarding or `DP=2` production rollout.

---

## 0. Pre-Flight Inventory (Before Writing Code)

Inspect four artifacts from the target (and optional draft) checkpoint before touching Rust or CUDA:

1. **`config.json`:** `model_type`, `architectures`, `hidden_size`, `intermediate_size`, `num_hidden_layers`, `num_attention_heads`, `num_key_value_heads`, `head_dim`, `layer_types` (full / sliding window / linear-GDN), `sliding_window`, `rope_theta` / NoPE layers, `rms_norm_eps`, norm weight bias (`1 + w` unit-offset vs raw `w`), residual topology (pre-norm vs sandwich norm), `final_logit_softcapping`, `tie_word_embeddings`, `vocab_size`, `quantization_config`.
2. **`model.safetensors.index.json` (or shard headers):** Exact tensor prefixes for text layers, embeddings, `lm_head`, norms (`q_norm`/`k_norm` present?), vision tower/adapter/projector, and any packed non-Marlin tensors (e.g. `affine-int4-g256-v1`). Compute raw byte size of the vision tower separately.
3. **`chat_template.jinja` & `generation_config.json`:** Exact framing tokens, generation prompt tail (e.g. `<|im_start|>assistant\n<think>\n` vs `<|start|>assistant`), whether the template reads `enable_thinking` or keys solely off `reasoning_effort`, allowed `reasoning_effort` values, default effort when omitted, EOS/EOM token IDs, and tool-call envelope syntax.
4. **`processor_config.json` / `preprocessor_config.json` (if multimodal):** Patch size, spatial merge size, pixel min/max bounds, normalization mean/std, placeholder token (`<|image_pad|>` vs `<|patch|>`), and whether images use mRoPE or plain 1D positions.

---

## Phase 1 — Config, Hub Allowlist, & Capability Decomposition

| File | What to update |
|---|---|
| `crates/warp34-host/src/loader/config.rs` | Add `ModelFamily::<New>` variant, `model_type` / `architectures` detection, `is_<family>()` helper, `LayerAttentionKind`, `ResidualKind` (e.g. `SandwichStream`), norm bias flags (`final_norm_is_unit_offset`, `has_sandwich_norms`, `has_embed_norm`), `sliding_window` / NoPE / `final_logit_softcapping` parsing, and `vision_config` extraction (set `vision_start_token_id = -1` / `vision_end_token_id = -1` if the family uses bare placeholders without wrapper tokens). |
| `crates/warp34-host/src/hub/files.rs` | Add the new `model_type` strings to the Hub target allowlist (`rejects_unsupported_architecture_before_weight_download`). |
| `crates/warp34-host/src/cli/options.rs` | Check auto KV-format resolution (`auto_kv_policy`) for the new `head_dim` / architecture. |
| `crates/warp34-host/src/loader/tests.rs` | Add config-parsing tests covering valid geometry and fail-closed rejection of invalid SWA/RoPE/quant combinations. |

**Design rule:** Prefer capability predicates on `ModelConfig` (`has_sandwich_norms()`, `layer_sliding_window(l)`, `is_nope_layer(l)`, `final_logit_softcapping`) over scattering `if cfg.is_<family>()` checks across the runtime. Reserve `ModelFamily` branches for genuinely family-specific protocols (chat framing, parser, vision tower layout, reserve sizing).

---

## Phase 2 — CUDA Kernels, FFI, & Cold-Start Warmup

Only add kernels for genuinely new math or fusion boundaries (`docs/HARDWARE.md` `sm_86`/`sm_89` ceiling: `cp.async`, `ldmatrix`, dense `mma.sync`, `mbarrier`; no TMA/wgmma/stmatrix/clusters).

| File | What to update |
|---|---|
| `crates/warp34-kernels/csrc/ops/op_norms_rope_act.cu` | New norm/residual/softcap/Hadamard fusions (e.g. sandwich RMSNorm, logit softcapping, producer-fused `H_64`). |
| `crates/warp34-kernels/csrc/ops/op_collectives.cu` | `TP=2` fused AllReduce + new residual/norm + `H_64` (both `< 512 KiB` single-launch and `>= 512 KiB` 8-chunk pipelined PCIe variants). |
| `crates/warp34-kernels/csrc/ops/op_kv_cache.cu`, `op_paged_attn.cu`, `op_paged_fa2.cu`, `tq/tq4_kv_common.cuh` | New `head_dim` specializations (e.g. `128`), SWA window bounds, NoPE bypass. |
| `crates/warp34-kernels/csrc/ops/op_vision.cu`, `op_vision_fa2.cu` | Family-specific ViT ops (e.g. sparse window permutation, pixel-shuffle, FP32 residual stream). |
| `crates/warp34-kernels/csrc/warp34_cuda.h` & `crates/warp34-kernels/src/ffi_ext.rs` | C extern declarations and Rust FFI bindings. |
| `crates/warp34-host/src/cuda/collectives.rs` | Host dispatch for new collective entrypoints. |
| `crates/warp34-host/src/cuda/warmup.rs` & `warmup_vision_moe.rs` | **Mandatory:** Register every new kernel specialization in `prepare_execution_plan()` so both `TP=2` ranks warm all specializations and `cudaDeviceSynchronize` before collective warmup or CUDA graph capture (prevents CUDA 13 lazy-loading deadlocks). |
| `tools/check_cuda_binaries.py` | Verify static `cuobjdump` STACK/LOCAL/SHARED/REG gates pass across `sm_86` and `sm_89` (`mise run cuda-bin-check`). |
| `crates/warp34-host/src/cuda/tests.rs` | Unit parity tests against FP32 CPU references for every new kernel. |

**Pitfall (Hadamard hidden-size caps):** Never raise `PRODUCER_FUSED_H64_MAX_HIDDEN_SIZE` (`6144`) globally if only one residual path supports wider hidden sizes. Muse Glimmer (`H=6656`) uses a separate `PRODUCER_FUSED_H64_SANDWICH_MAX_HIDDEN_SIZE = 8192` strictly for `SandwichStream` + `H_64`, keeping `H_512`/`H_1024` and non-sandwich kernels capped at `6144`.

---

## Phase 3 — Model Spine, Weight Loading, & VRAM Capacity Planning

| File | What to update |
|---|---|
| `crates/warp34-host/src/model/weights.rs`, `weights/layers.rs`, `weights/moe.rs`, `weights/hgptq.rs` | Weight loading, optional `q_norm`/`k_norm` zeroing, new vocab/head packing (e.g. `affine-int4-g256-v1`), and producer-fused Hadamard eligibility. |
| `crates/warp34-host/src/model/forward.rs`, `graph_io.rs` | Forward pass for new residual/attention/softcap/sandwich paths; keep the target spine end-to-end `FP16` (`__half`) with zero `f32 ↔ f16` glue casts. |
| `crates/warp34-host/src/model/rank.rs` | **`estimate_weight_arena_bytes`:** Skip all vision tensor prefixes (`visual.`, `vision_tower.`, `vision_adapter.`, `vision_projection.`, or your new prefix) so lazy-loaded vision weights are **not** double-counted in the text weight arena estimate. Also guard GDN-only validations on `num_linear_attention_layers() == 0`. |
| `crates/warp34-host/src/model/rank_capacity.rs` | **`has_vision_weights()`:** Add the new family's patch-embedding tensor name here — this is the **single source of truth** shared with `model/engine.rs` and `model/rank.rs`. **`vision_lazy_reserve_bytes()`:** Size the lazy vision VRAM reserve to cover `raw_vision_weights + repack/FP32_activation_workspace` (e.g. `2.0 GiB` for Muse Glimmer's `980 MiB` 50-layer ViT-G/14 vs `1.5 GiB` for Qwen3-VL). |
| `crates/warp34-host/src/model/generation.rs` | Ensure `ensure_vision_encoder()` compares free VRAM against `vision_lazy_reserve_bytes(&self.cfg, self.ranks.len())` (not a hardcoded constant). |
| `crates/warp34-host/src/model/engine.rs` | Delegate `has_vision_weights` to `super::rank_capacity::has_vision_weights(&cfg, &archive)`. |

**Pitfall (`DP=2` lazy vision OOM — hit in production):** If `rank_capacity::has_vision_weights()` misses your family's vision tensor name, `TP=2` may appear to work (each GPU only holds half the text weights, leaving accidental slack), while **`DP=2` auto-fit expands the KV pool into the unreserved vision headroom** and OOMs with HTTP 500 on the very first multimodal request. Always verify `has_vision_weights`, `vision_lazy_reserve_bytes`, and `estimate_weight_arena_bytes` with unit tests in `model/tests.rs`.

---

## Phase 4 — Vision Tower & Multimodal Serving

| File | What to update |
|---|---|
| `crates/warp34-host/src/vision.rs` | Add `VisionEncoder::<New>` dispatch in `VisionEncoder::try_load`, `VisionPreprocessorConfig` fields (`from_model_dir`), and `expected_vision_tokens_with_config` sizing. |
| `crates/warp34-host/src/vision/<family>.rs` | Implement image preprocessing (`smart_resize`), weight loader, and GPU forward pass. Watch for FP16 residual overflow in deep ViTs (Muse Glimmer's 50-layer ViT-G/14 uses an FP32 residual stream + exact `1/32` power-of-2 final-block pre-scale). |
| `crates/warp34-host/src/scheduled_vision.rs` | Branch position-ID generation: Qwen uses 3D mRoPE; iRoPE/NoPE/1D families use identity 1D positions (`position_delta = 0`). |
| `crates/warp34-host/src/server/http.rs` | If the family's `chat_template.jinja` escapes `<|` in string content, pass sanitized structured content parts to `render_value` and expand placeholder tokens (e.g. `<|patch|>`) to per-image merged token counts after tokenization (`expand_muse_glimmer_image_tokens`). |
| `crates/warp34-host/src/decision/batch.rs` | Guard `vision_start_token_id >= 0` / `vision_end_token_id >= 0` before pushing wrapper tokens, and route image preprocessing through the family's preprocessor for SystemOne multimodal decision batches. |

---

## Phase 5 — Speculative Decoding (`DFlash-2` / `MTP`)

| File | What to update |
|---|---|
| `crates/warp34-host/src/dflash.rs` | Check geometry allowlists (`hidden_size`, `head_dim`, `block_size ∈ {8, 16}`, `target_layer_ids`), sliding-window ring sizing (`all_layers_sliding()` vs hybrid), and `q_norm`/`k_norm` / `final_logit_softcapping` handling in the draft config. |
| `crates/warp34-host/src/mtp.rs` | If adding native MTP, guard `q_norm`/`k_norm` loading on whether the family has QK-norm. |
| `crates/warp34-host/src/proposer.rs`, `proposer/{adaptive,scheduled}.rs` | Verify `block_size` (`k = block_size - 1`), `DP` memo budget scaling, and `k_cap == 0` plain-fallback tap deferral. |

**Hardware scaling note (`TP=2` vs `DP=2`):** Larger `hidden_size` × `block_size` multiplies `TP=2` AllReduce traffic per verify round (`B=8 × 16 × H=6656 × 2B = 1.66 MiB × 104 syncs = 173 MiB/round` on Muse Glimmer — `2.06×` Qwen3.8-27B's `84 MiB/round`). On PCIe-only `2× 24 GB` hosts, benchmark **`DP=2`** alongside `TP=2`: when the full replica fits per GPU, `DP=2` eliminates PCIe AllReduce and can beat `TP=2` by `1.3–1.8×` on multi-client workloads.

---

## Phase 6 — Chat Template, Parser, Constraints, & Cascade Router

This is where Qwen `<think>` / `</think>` / `<|im_start|>` assumptions hide most subtly:

| File | What to update |
|---|---|
| `crates/warp34-host/src/chatml.rs` | Detect family-specific `reasoning_effort` guards (`is_<family>()`) and clamp unsupported effort strings (`none`/`off`/`minimal` → minimum supported effort). |
| `crates/warp34-host/src/parser/<family>.rs` & `parser.rs` | Implement streaming + non-streaming reasoning/content/tool channel parser and dispatch from `OutputParser::new` on `ModelFamily`. |
| `crates/warp34-host/src/constraints.rs` | Add reasoning-gate exit markers for the family's answer/tool channels (not just `</think>`), and either wire native tool-call grammar schemas or fail closed on `tool_choice: required/named`. |
| `crates/warp34-host/src/server/http.rs` | Check **all four** thinking/framing touchpoints: **(1)** `reasoning_effort` syncing when `!thinking` (never strip `reasoning_effort` if the family's Jinja template defaults to `high`/`xhigh` when omitted!); **(2)** generation-prompt answer-channel opening when `!thinking` so byte-0 grammars (e.g. `root ::= [ABCDEFGH]`) constrain the answer channel directly; **(3)** `effective_thinking` tail detection (not just `!ends_with("</think>")`); **(4)** `thinking_budget_forcing` start/end/cutoff token sequences; **(5)** Cascade Router `append_think_close_suffix` so `LOCAL`/`CLOUD` 0-decode logit readouts score in the answer channel rather than inside an open thinking channel. |

**Pitfall (`enable_thinking: false` + `grammar` + Cascade Router):** Both bugs look completely silent in basic chat tests and only show up when a client passes `enable_thinking: false` with a byte-0 grammar or enables `--router-cloud`. Always write unit tests for both in `server/http.rs` (`context_assess_append_think_close_suffix_preserves_prefix` and `prepare_*`).

---

## Phase 7 — Verification Ladder & Gate Wiring

Wire the new model into the continuous harnesses before declaring completion:

| File | Purpose |
|---|---|
| `tools/prep_test_models.py` | Pin target (+ draft) HF repo and commit SHA for `test-prep-all`. |
| `tools/oracle/goldens/bench_baselines.json` & `tools/check_bench_regressions.py` | Add throughput & parity regression baselines (`mise run bench-gate-full`). |
| `tools/check_long_context_scaling.py` | Add model preset for `512 → 32K` Plain vs Spec scaling. |
| `benchmarks/perf/campaigns/<family>-swe-multiclient.toml` | Add multi-client `Open-SWE-Traces` campaign (`swe-c4-shared`, `swe-c4-unique`, `swe-c8-burst`) and validate with `mise run perf-check`. |
| `.mise.toml` | Wire into `FULL_SUITE_MODELS` / `oracle-dump` / `bench-gate-full`. |
| `docs/STATE.md` | Record verified parity, `TP=1`/`TP=2`/`DP=2` throughput, long-context needles, and SWE serving numbers. |

### Required Verification Ladder

1. **Static & CPU:** `mise run check-quick && mise run test-cpu && mise run perf-check`.
2. **Tensor parity (`dump-diff`):**
   - `TP=1` vs `vLLM` (or Transformers FP16/BF16) on text and multimodal prompts.
   - `TP=1` vs `TP=2` (`--compare-tp2 --kv-format fp16`) on both short and `> 1 MiB` prompts (exercises pipelined PCIe collectives).
3. **Token parity (`greedy-diff`):** Plain vs donor oracle + `--verify-lossless` for speculative decoding + warm radix prefix reuse.
4. **All 3 deployment topologies (`TP=1`, `TP=2`, `DP=2`):**
   - Test **multimodal requests under `DP=2` auto-fit** (catches lazy vision VRAM reserve bugs that `TP=2` hides!).
   - Test `enable_thinking: false` + byte-0 `grammar` + `--router-cloud` Cascade Router.
5. **Long-context retrieval:** Needle-in-a-Haystack at `32K / 64K / 128K` with `tq4` + speculative decoding.
6. **Memory & concurrency safety:** `mise run gate` (includes `compute-sanitizer` memcheck/racecheck/synccheck across all CUDA subsystems + `TP=2`).

---

## Quick "Don't Miss These" Audit Checklist

Before merging a new model family, run a targeted grep/audit across `crates/warp34-host/src/` for every Qwen assumption:

- [ ] `visual.` / `.visual.` — skipped in `model/rank.rs` (`estimate_weight_arena_bytes`) and detected in `model/rank_capacity.rs` (`has_vision_weights`)?
- [ ] `VISION_ENCODER_LAZY_RESERVE_BYTES` — does `vision_lazy_reserve_bytes()` cover the new family's raw ViT weights + multi-image FP32 activation workspace under `DP=2` auto-fit?
- [ ] `<think>` / `</think>` — handled for the new family's framing in `server/http.rs` (`effective_thinking`, `thinking_budget_forcing`, `append_think_close_suffix`), `constraints.rs` (reasoning gate), and `parser/`?
- [ ] `enable_thinking: false` — does the family's Jinja template honor it, or do we need to pin `reasoning_effort` and open the answer channel explicitly?
- [ ] `vision_start_token_id` / `mRoPE` — guarded for `-1` wrapper tokens and 1D positions in `decision/batch.rs` and `scheduled_vision.rs`?
- [ ] `q_norm` / `k_norm` & `final_logit_softcapping` — handled consistently in both target (`model/`) and draft (`dflash.rs` / `mtp.rs`) paths?
- [ ] `PRODUCER_FUSED_H64_MAX_HIDDEN_SIZE` — are wider `hidden_size` caps scoped strictly to kernels that support them (never loosening `H_512`/`H_1024` or non-sandwich kernels above `6144`)?
- [ ] `prepare_execution_plan()` — are all new CUDA kernel specializations warmed before `TP=2` collective warmup / graph capture?
