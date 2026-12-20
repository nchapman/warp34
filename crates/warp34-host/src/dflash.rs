//! Native BF16 DFlash2 rank. Donor: SGLang v0.5.19 models/dflash.py.
//! Committed target taps are projected once into a separate paged KV namespace.
//! A proposal writes only a private, disposable M-row suffix; it never advances
//! committed context. Attention/MLP are TP-sharded; context FC and convs replicated.
use crate::cache::{KvFormatPolicy, KvPool};
use crate::cuda::{
    CudaGraph, DeviceArena, DeviceBuffer, MappedHostBuffer, Result, Tp2Collectives, check_rc,
};
use crate::loader::{
    ModelConfig, QuantScheme, SUPPORTED_HADAMARD_BLOCKS, SafetensorsArchive,
    marlin_permute_scales_from_n_major,
};
use crate::model::{
    DEVICE_SCRATCH_ALIGNMENT_BYTES, MARLIN_CHANNELWISE_GROUP_BLOCKS, MARLIN_GROUP_BLOCK_K,
    MARLIN_TILE_K_W4, MARLIN_TILE_N, Qwen3_5ModelRank, loader_err, loader_err_ctx,
};
use core::ffi::c_void;
use serde_json::Value;
use std::path::Path;
use warp34_kernels::ffi::{self, Warp34AttentionBatch};

/// Default number of transformer layers (`5`) in a `DFlash2` drafter.
pub const DFLASH2_NUM_LAYERS: usize = 5;

/// Maximum number of drafter transformer layers (`16`) or target taps (`16`) supported.
pub const DFLASH_MAX_LAYERS: usize = 16;

/// Maximum candidate selector `top_k` (`16`) supported by the native `DFlash2` selector kernel.
pub const DFLASH2_MAX_TOP_K: usize = 16;

/// Maximum low-rank codebook dimension (`1,024`) supported by `DFlash2` candidate selection.
pub const DFLASH2_MAX_SELECTOR_RANK: usize = 1024;

/// Maximum context token capacity (`262,144` tokens) supported by `DFlash2Rank`.
pub const DFLASH2_MAX_KV_CAPACITY: usize = 262_144;

/// Maximum batch rows (`256` tokens) supported in a single `DFlash2Rank` forward pass.
pub const DFLASH2_MAX_BATCH_ROWS: usize = 256;

/// Paged-attention block size (`16` tokens/page) for the `DFlash2` draft context KV pool.
const DFLASH2_KV_PAGE_BLOCK_TOKENS: usize = 16;

/// Maximum concurrent ring-buffer KV slots (`16` sessions) for multi-session `DFlash2` serving.
pub const MAX_DFLASH_BATCH_SLOTS: usize = 16;

/// Maximum concurrent sequences drafted in a single batched `DFlash2` forward + verify pass.
pub const MAX_DFLASH_DRAFT_BATCH: usize = 8;

/// Alignment/padding slack (`1 MiB`) added to the `DFlash2Rank` weight arena capacity.
const DFLASH2_WEIGHT_ARENA_SLACK_BYTES: usize = 1024 * 1024;

/// Capacity (`48 MiB`) of the fixed-address scratch arena used during `DFlash2` CUDA Graph capture.
/// Fits up to `batch_size = 8, block_size = 8, vocab = 248320` (`~34 MiB`) with headroom.
const DFLASH2_FORWARD_GRAPH_ARENA_BYTES: usize = 48 * 1024 * 1024;

/// How a multi-stream HyperConnection target layer (`hc_count > 1`) is reduced to a
/// single `[rows, hidden_size]` feature vector for a `DFlash` / `DFlash2` tap slot.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum DFlashTargetHiddenReduction {
    /// Unweighted mean across the `hc_count` residual streams at the end of block `l`
    /// (`hidden_states.unflatten(-1, (hc_count, hidden_size)).mean(dim=-2)`).
    /// The default for an undeclared read-out; declared by `Qwen3.8-Flash-Next-DFlash2`.
    #[default]
    StreamMean,
    /// Mixed pre-attention input (`attn_hyper_connection` output) of block `l + 1`
    /// (or `hyper_connection_mixer` output when `l + 1 == num_hidden_layers`).
    /// Used by `RadixArk/Qwen4-35B-A3B-Dflash2` (`feature_source: "post_next_hc_mix"` / `"attn_mix"`).
    NextBlockAttnMix,
}

#[derive(Clone, Debug)]
pub struct DFlash2Config {
    pub model: ModelConfig,
    pub block_size: usize,
    pub target_layers: Vec<usize>,
    /// True when `target_feature_sources` appends `"final_postnorm"` as the final tap slot
    /// (e.g., `SenseNova-Loop-9B-DFlash2`: `[3, 27, 51, 54, "final_postnorm"]`).
    pub tap_final_postnorm: bool,
    /// Optional explicit multi-stream HyperConnection reduction mode declared by `config.json`
    /// (`target_hidden_reduction` or `feature_source`). When `None`, resolved against the target's
    /// architecture via [`Self::resolve_target_hidden_reduction`].
    pub target_hidden_reduction: Option<DFlashTargetHiddenReduction>,
    pub group: usize,
    pub taps: usize,
    pub selector_rank: usize,
    pub top_k: usize,
    pub mask_token: i32,
    pub window: usize,
    /// Per-layer sliding window (`0` for `"full_attention"`, `window` for `"sliding_attention"`).
    pub layer_windows: Vec<usize>,
    /// Per-layer block attention causality matching SGLang `_get_dflash_layer_attention_params`:
    /// honors explicit `is_causal` when present; otherwise `sliding_attention` defaults to causal
    /// (`AttentionType.DECODER`) and `full_attention` defaults to non-causal (`ENCODER_ONLY`).
    pub layer_is_causal: Vec<bool>,
}
impl DFlash2Config {
    pub fn with_block_size_override(mut self, block_size: Option<usize>) -> Result<Self> {
        if let Some(bs) = block_size {
            if !matches!(bs, 8 | 16) || bs > self.block_size || bs < self.taps {
                return Err(loader_err_ctx(
                    "DFlash block size override",
                    format!(
                        "unsupported --dflash-block-size {bs} (must be 8 or 16, <= checkpoint block_size {}, and >= conv_kernel_size {})",
                        self.block_size, self.taps
                    ),
                ));
            }
            self.block_size = bs;
        }
        Ok(self)
    }

    pub fn with_adaptive_v1_top_k(mut self, adaptive: bool) -> Self {
        if !self.has_selector() {
            self.top_k = if adaptive { 8 } else { 1 };
        }
        self
    }

    /// Maximum `top_k` needed at runtime so v1 DFlash can toggle adaptive `top_k=8` without reallocating scratch.
    #[inline]
    pub fn max_runtime_top_k(&self) -> usize {
        if self.has_selector() {
            self.top_k
        } else {
            self.top_k.max(8)
        }
    }

    #[inline]
    pub fn num_layers(&self) -> usize {
        self.model.num_hidden_layers
    }

    #[inline]
    pub fn has_conv(&self) -> bool {
        self.taps > 0
    }

    #[inline]
    pub fn has_selector(&self) -> bool {
        self.selector_rank > 0
    }

    #[inline]
    pub fn feature_count(&self) -> usize {
        self.target_layers.len() + usize::from(self.tap_final_postnorm)
    }

    /// Resolves how a multi-stream HyperConnection target (`target_cfg.hc_count > 1`) should
    /// reduce each tapped block into `[rows, hidden_size]` for this drafter.
    ///
    /// The drafter `config.json` (`dflash_config.target_hidden_reduction` / `feature_source`)
    /// is the only source of truth: `fc.weight` has the same shape under both read-outs, and the
    /// two HyperConnection drafters in the fleet were trained on opposite ones
    /// (`nchapman/Qwen4-35B-A3B-Dflash2-W4A16-HGPTQ` declares `attn_mix`,
    /// `nchapman/Qwen3.8-Flash-Next-DFlash2-W4A16-HGPTQ` declares `stream_mean`), so the target
    /// architecture is deliberately not consulted. An undeclared read-out is `StreamMean`.
    #[inline]
    pub fn resolve_target_hidden_reduction(&self) -> DFlashTargetHiddenReduction {
        self.target_hidden_reduction.unwrap_or_default()
    }

    /// True only when `sliding_window > 0` AND every drafter layer is `"sliding_attention"`.
    /// When any layer is `"full_attention"` (e.g., `SenseNova-Loop-9B-DFlash2` layer 4),
    /// physical KV ring-wrapping and sliding-window prefix truncation would overwrite
    /// full-attention history past `window` tokens.
    #[inline]
    pub fn all_layers_sliding(&self) -> bool {
        self.window > 0 && self.layer_windows.iter().all(|&w| w > 0)
    }

    /// True when some layers are `"sliding_attention"` and some are `"full_attention"`
    /// (e.g. `SenseNova-Loop-9B-DFlash2`: layers `0..3` sliding `2048`, layer `4` full).
    #[inline]
    pub fn is_hybrid_window(&self) -> bool {
        self.window > 0 && !self.all_layers_sliding() && self.layer_windows.iter().any(|&w| w > 0)
    }

    #[inline]
    pub fn sliding_layer_count(&self) -> usize {
        self.layer_windows.iter().filter(|&&w| w > 0).count()
    }

    #[inline]
    pub fn full_layer_count(&self) -> usize {
        self.num_layers() - self.sliding_layer_count()
    }

    pub fn validate_target_taps(&self, target: &ModelConfig) -> Result<()> {
        if self.target_hidden_reduction == Some(DFlashTargetHiddenReduction::NextBlockAttnMix)
            && (target.hc_count <= 1 || target.mhc.is_some())
        {
            return Err(loader_err(
                "DFlash next_block_attn_mix requires a multi-stream HyperConnection target",
            ));
        }
        let exec_plan = target.execution_plan();
        for &l in &self.target_layers {
            if l >= exec_plan.len() {
                return Err(loader_err("DFlash target hidden/vocabulary/tap mismatch"));
            }
            if let Some(mhc) = target.mhc {
                let phys = exec_plan[l];
                if phys >= mhc.start && phys < mhc.end - 1 {
                    return Err(loader_err(
                        "DFlash2 cannot tap interior (non-leave) mHC layers",
                    ));
                }
            }
        }
        Ok(())
    }
    pub fn load(dir: &Path) -> Result<Self> {
        let text = std::fs::read_to_string(dir.join("config.json"))
            .map_err(|e| loader_err_ctx("read DFlash config", e.to_string()))?;
        let root: Value = serde_json::from_str(&text)
            .map_err(|e| loader_err_ctx("parse DFlash config", e.to_string()))?;
        let body = root.get("transformer_layer_config").unwrap_or(&root);
        let mut model = ModelConfig::from_drafter_json(body)
            .map_err(|e| loader_err_ctx("DFlash model config", e.to_string()))?;
        if model.quant == QuantScheme::Unquantized
            && root
                .get("quantization_config")
                .is_some_and(|v| !v.is_null())
        {
            model.quant = ModelConfig::parse_quant(root.get("quantization_config"))
                .map_err(|e| loader_err_ctx("DFlash quantization config", e.to_string()))?;
        }
        let has_standalone_qcfg = [
            "quantize_config.json",
            "quant_config.json",
            "quantization_config.json",
        ]
        .iter()
        .any(|name| dir.join(name).exists());
        if has_standalone_qcfg
            || !matches!(
                model.quant,
                QuantScheme::Unquantized
                    | QuantScheme::CompressedTensors {
                        num_bits: 4 | 8,
                        symmetric: true,
                        ..
                    }
            )
        {
            return Err(loader_err_ctx(
                "DFlash model config",
                "unsupported quantized DFlash drafter; only compressed-tensors W4A16/W8A16 (incl. HGPTQ) or unquantized BF16/FP16 drafter weights are supported",
            ));
        }
        let dc = root.get("dflash_config").unwrap_or(&root);
        let integer = |key: &str| -> Result<usize> {
            dc.get(key)
                .and_then(Value::as_u64)
                .and_then(|v| usize::try_from(v).ok())
                .ok_or_else(|| loader_err("missing DFlash integer config"))
        };
        let opt_integer = |key: &str| -> Result<Option<usize>> {
            match dc.get(key) {
                None | Some(Value::Null) => Ok(None),
                Some(v) => v
                    .as_u64()
                    .and_then(|n| usize::try_from(n).ok())
                    .map(Some)
                    .ok_or_else(|| loader_err("invalid DFlash integer config")),
            }
        };
        let num_layers = model.num_hidden_layers;
        if num_layers == 0 || num_layers > DFLASH_MAX_LAYERS {
            return Err(loader_err("unsupported DFlash layer count"));
        }
        let target_layers = if let Some(ids) = dc.get("target_layer_ids").and_then(Value::as_array)
        {
            ids.iter()
                .map(|v| {
                    v.as_u64()
                        .and_then(|v| usize::try_from(v).ok())
                        .ok_or_else(|| loader_err("invalid target layer"))
                })
                .collect::<Result<Vec<_>>>()?
        } else {
            // Speculators export hidden-state tuple indices; index 0 is embedding.
            root.get("aux_hidden_state_layer_ids")
                .and_then(Value::as_array)
                .ok_or_else(|| loader_err("missing DFlash taps"))?
                .iter()
                .map(|v| {
                    v.as_u64()
                        .and_then(|v| v.checked_sub(1))
                        .and_then(|v| usize::try_from(v).ok())
                        .ok_or_else(|| loader_err("invalid auxiliary hidden layer"))
                })
                .collect::<Result<Vec<_>>>()?
        };
        let explicit_use_sliding = body.get("use_sliding_window").and_then(Value::as_bool);
        let has_sliding_layer_type = body
            .get("layer_types")
            .and_then(Value::as_array)
            .is_some_and(|types| {
                types
                    .iter()
                    .any(|item| item.as_str() == Some("sliding_attention"))
            });
        let use_sliding = explicit_use_sliding == Some(true)
            || (explicit_use_sliding.is_none() && has_sliding_layer_type);
        let raw_sliding_window = [
            body.get("sliding_window"),
            root.get("sliding_window"),
            dc.get("swa_window_size"),
        ]
        .into_iter()
        .flatten()
        .find_map(Value::as_u64)
        .filter(|&v| v > 0 && i32::try_from(v).is_ok())
        .map(|v| v as usize);
        let window = if use_sliding {
            raw_sliding_window.ok_or_else(|| loader_err("invalid DFlash sliding window"))?
        } else {
            0
        };
        let explicit_is_causal = [
            body.get("is_causal"),
            root.get("is_causal"),
            dc.get("is_causal"),
            dc.get("causal"),
        ]
        .into_iter()
        .flatten()
        .find_map(Value::as_bool);
        let sliding_non_causal = root
            .get("sliding_window_non_causal")
            .or_else(|| body.get("sliding_window_non_causal"))
            .and_then(Value::as_bool)
            == Some(true);
        let (layer_windows, layer_is_causal) = if let Some(raw_types) = body.get("layer_types") {
            let types = raw_types
                .as_array()
                .filter(|a| a.len() == num_layers)
                .ok_or_else(|| loader_err("invalid DFlash layer_types"))?;
            let mut wins = vec![0usize; num_layers];
            let mut causals = vec![false; num_layers];
            for (idx, item) in types.iter().enumerate() {
                match item.as_str() {
                    Some("sliding_attention") => {
                        if window == 0 {
                            return Err(loader_err(
                                "DFlash layer_types uses sliding_attention without use_sliding_window=true and valid sliding_window",
                            ));
                        }
                        wins[idx] = window;
                        // SGLang `_get_dflash_layer_attention_params` & vLLM `_dflash_layer_causal`:
                        // sliding_attention defaults to causal unless `is_causal: false` or
                        // Speculators' `sliding_window_non_causal: true` is explicit.
                        causals[idx] = explicit_is_causal.unwrap_or(!sliding_non_causal);
                    }
                    Some("full_attention") => {
                        wins[idx] = 0;
                        // SGLang `_get_dflash_layer_attention_params`: full_attention defaults to
                        // AttentionType.ENCODER_ONLY (non-causal) unless `is_causal: true`.
                        causals[idx] = explicit_is_causal.unwrap_or(false);
                    }
                    _ => return Err(loader_err("unsupported DFlash layer_types entry")),
                }
            }
            (wins, causals)
        } else if window == 0 {
            (
                vec![0; num_layers],
                vec![explicit_is_causal.unwrap_or(false); num_layers],
            )
        } else if body.get("max_window_layers").is_some() {
            // HuggingFace Qwen3 (`i >= max_window_layers` sliding) and TorchSpec (`i < max_window_layers`
            // sliding) disagree on the direction of `max_window_layers`; require explicit `layer_types`.
            return Err(loader_err(
                "DFlash config with use_sliding_window=true and max_window_layers requires explicit layer_types",
            ));
        } else {
            // Matches vLLM `_dflash_layer_causal` (`if not layer_types: return False`):
            // checkpoints with `use_sliding_window=true` and no `layer_types` (e.g. DFlash2
            // and `use_swa` v1 checkpoints) are non-causal unless `is_causal: true` is set.
            (
                vec![window; num_layers],
                vec![explicit_is_causal.unwrap_or(false); num_layers],
            )
        };
        let mut tap_final_postnorm = false;
        if let Some(raw_sources) = root
            .get("target_feature_sources")
            .or_else(|| dc.get("target_feature_sources"))
        {
            let sources = raw_sources
                .as_array()
                .filter(|s| !s.is_empty())
                .ok_or_else(|| loader_err("invalid DFlash target_feature_sources"))?;
            let mut numeric = Vec::with_capacity(sources.len());
            for (idx, item) in sources.iter().enumerate() {
                if let Some(n) = item.as_u64().and_then(|v| usize::try_from(v).ok()) {
                    numeric.push(n);
                } else if item.as_str() == Some("final_postnorm") && idx + 1 == sources.len() {
                    tap_final_postnorm = true;
                } else {
                    return Err(loader_err(
                        "unsupported DFlash target_feature_sources entry",
                    ));
                }
            }
            if numeric != target_layers {
                return Err(loader_err(
                    "DFlash target_feature_sources mismatch with target_layer_ids",
                ));
            }
        }
        let target_hidden_reduction = match dc
            .get("target_hidden_reduction")
            .or_else(|| root.get("target_hidden_reduction"))
            .or_else(|| dc.get("feature_source"))
            .or_else(|| root.get("feature_source"))
        {
            None | Some(serde_json::Value::Null) => None,
            Some(v) => match v.as_str() {
                Some("stream_mean" | "mean" | "hyper_connection_stream_mean" | "none") => {
                    Some(DFlashTargetHiddenReduction::StreamMean)
                }
                Some("post_next_hc_mix" | "attn_in_next" | "attn_mix") => {
                    Some(DFlashTargetHiddenReduction::NextBlockAttnMix)
                }
                _ => {
                    return Err(loader_err(
                        "unsupported DFlash target_hidden_reduction / feature_source",
                    ));
                }
            },
        };
        let is_dflash2 = root["architectures"]
            .as_array()
            .is_some_and(|a| a.iter().any(|v| v == "DFlash2DraftModel"));
        let taps = opt_integer("conv_kernel_size")?.unwrap_or(0);
        let group = opt_integer("conv_group_size")?.unwrap_or(0);
        let selector_rank = opt_integer("selector_rank")?.unwrap_or(0);
        let top_k = if selector_rank > 0 {
            integer("selector_top_k")?
        } else {
            opt_integer("selector_top_k")?.unwrap_or(1)
        };
        let cfg = Self {
            model,
            block_size: integer("block_size")?,
            target_layers,
            tap_final_postnorm,
            target_hidden_reduction,
            group,
            taps,
            selector_rank,
            top_k,
            mask_token: i32::try_from(integer("mask_token_id")?)
                .map_err(|_| loader_err("mask ID overflow"))?,
            window,
            layer_windows,
            layer_is_causal,
        };
        let m = &cfg.model;
        let conv_invalid = if cfg.has_conv() {
            cfg.group == 0 || !m.hidden_size.is_multiple_of(cfg.group) || cfg.taps > cfg.block_size
        } else {
            is_dflash2
        };
        let selector_invalid = if cfg.has_selector() {
            cfg.top_k == 0
                || cfg.top_k > DFLASH2_MAX_TOP_K
                || cfg.selector_rank > DFLASH2_MAX_SELECTOR_RANK
        } else {
            is_dflash2 || cfg.top_k != 1
        };
        if !matches!(cfg.block_size, 8 | 16)
            || cfg.feature_count() == 0
            || cfg.feature_count() > DFLASH_MAX_LAYERS
            || cfg.target_layers.windows(2).any(|v| v[0] >= v[1])
            || conv_invalid
            || selector_invalid
            || cfg.mask_token < 0
            || cfg.mask_token as usize >= m.vocab_size
            || !matches!(m.hidden_size, 2048 | 2560 | 4096 | 5120 | 6656)
            || !matches!(m.head_dim, 128 | 256)
            || m.num_attention_heads == 0
            || m.num_key_value_heads == 0
            || !m.num_attention_heads.is_multiple_of(m.num_key_value_heads)
            || m.intermediate_size == 0
            || body.get("attention_bias").and_then(Value::as_bool) == Some(true)
            || body
                .get("output_multiplier")
                .or_else(|| root.get("output_multiplier"))
                .and_then(Value::as_f64)
                .is_some_and(|v| (v - 1.0).abs() > 1e-5)
            || body
                .get("final_logit_softcapping")
                .or_else(|| root.get("final_logit_softcapping"))
                .and_then(Value::as_f64)
                .is_some_and(|v| v > 0.0)
            || body
                .get("projector_type")
                .or_else(|| root.get("projector_type"))
                .and_then(Value::as_str)
                .is_some_and(|s| s.eq_ignore_ascii_case("domino"))
            || body
                .get("shift_label")
                .or_else(|| root.get("shift_label"))
                .and_then(Value::as_bool)
                == Some(true)
        {
            return Err(loader_err("unsupported DFlash checkpoint geometry"));
        }
        Ok(cfg)
    }
}
#[derive(Clone, Copy)]
enum Linear {
    DenseBf16 {
        weight: u64,
        n: usize,
        k: usize,
    },
    MarlinBf16 {
        weight: u64,
        scales: u64,
        n: usize,
        k: usize,
        bits: u8,
        group_blocks: i32,
        hadamard_block: usize,
    },
}
impl Linear {
    fn run(
        &self,
        t: &Qwen3_5ModelRank,
        x: u64,
        y: u64,
        rows: usize,
        had_scratch: u64,
    ) -> Result<()> {
        match *self {
            Self::DenseBf16 { weight, n, k } => {
                t.cublas
                    .gemm_bf16(x, weight, y, rows as i32, n as i32, k as i32)
            }
            Self::MarlinBf16 {
                weight,
                scales,
                n,
                k,
                bits,
                group_blocks,
                hadamard_block,
            } => {
                let ex = t.stream.exec(0, 0);
                let a_ptr = if hadamard_block != 0 {
                    if had_scratch == 0 || had_scratch == x {
                        return Err(loader_err("missing DFlash Hadamard scratch buffer"));
                    }
                    check_rc(
                        // SAFETY: x and had_scratch are valid disjoint device buffers for rows * k BF16 elements on t.stream.
                        unsafe {
                            ffi::warp34_block_hadamard_bf16(
                                &ex,
                                x as *const c_void,
                                had_scratch as *mut c_void,
                                rows as i32,
                                k as i32,
                                k as i32,
                                hadamard_block as i32,
                            )
                        },
                        "DFlash block_hadamard_bf16",
                    )?;
                    had_scratch
                } else {
                    x
                };
                if bits == 8 {
                    check_rc(
                        // SAFETY: a_ptr, weight, scales, y, and t.marlin_ws are valid device buffers on t.stream.
                        unsafe {
                            ffi::warp34_marlin_gemm_bf16u8(
                                &ex,
                                a_ptr as *const c_void,
                                weight as *const c_void,
                                scales as *const c_void,
                                y as *mut c_void,
                                t.marlin_ws.addr() as *mut i32,
                                rows as i64,
                                n as i64,
                                k as i64,
                                (t.marlin_ws.len_bytes / 4) as i64,
                                group_blocks,
                            )
                        },
                        "DFlash marlin_gemm_bf16u8",
                    )
                } else {
                    check_rc(
                        // SAFETY: a_ptr, weight, scales, y, and t.marlin_ws are valid device buffers on t.stream.
                        unsafe {
                            ffi::warp34_marlin_gemm_bf16u4(
                                &ex,
                                a_ptr as *const c_void,
                                weight as *const c_void,
                                scales as *const c_void,
                                y as *mut c_void,
                                t.marlin_ws.addr() as *mut i32,
                                rows as i64,
                                n as i64,
                                k as i64,
                                (t.marlin_ws.len_bytes / 4) as i64,
                                group_blocks,
                            )
                        },
                        "DFlash marlin_gemm_bf16u4",
                    )
                }
            }
        }
    }
}
struct Conv {
    projection: Linear,
    base: u64,
}
struct Layer {
    input_norm: u64,
    post_norm: u64,
    q_norm: u64,
    k_norm: u64,
    qkv: Linear,
    kv: Linear,
    out: Linear,
    gate_up: Linear,
    down: Linear,
    attn_conv: Option<Conv>,
    mlp_conv: Option<Conv>,
}

/// Local vocabulary candidates; IDs already carry the target's TP vocab offset.
#[derive(Debug, Clone)]
pub struct DraftCandidates {
    pub ids: Vec<i32>,
    pub scores: Vec<f32>,
    pub rows: usize,
    pub top_k: usize,
}
impl DraftCandidates {
    pub fn merge(shards: &[Self]) -> Result<Self> {
        let first = shards
            .first()
            .ok_or_else(|| loader_err("empty draft candidate shards"))?;
        let (rows, k) = (first.rows, first.top_k);
        if k == 0
            || rows == 0
            || shards.iter().any(|s| {
                s.rows != rows
                    || s.top_k != k
                    || s.ids.len() != rows * k
                    || s.scores.len() != rows * k
                    || s.ids.iter().any(|&x| x < 0)
                    || s.scores.iter().any(|x| !x.is_finite())
            })
        {
            return Err(loader_err("invalid draft candidates"));
        }
        let mut ids = Vec::with_capacity(rows * k);
        let mut scores = Vec::with_capacity(rows * k);
        for row in 0..rows {
            let mut values: Vec<(f32, i32)> = shards
                .iter()
                .flat_map(|s| (row * k..(row + 1) * k).map(|j| (s.scores[j], s.ids[j])))
                .collect();
            values.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
            for (score, id) in values.into_iter().take(k) {
                scores.push(score);
                ids.push(id);
            }
        }
        Ok(Self {
            ids,
            scores,
            rows,
            top_k: k,
        })
    }
}

// Metadata-only accounting shared by serving admission and the actual loader.
fn product(values: &[usize]) -> Result<usize> {
    values.iter().try_fold(1usize, |a, &b| {
        a.checked_mul(b)
            .ok_or_else(|| loader_err("DFlash allocation size overflow"))
    })
}
fn sum(values: &[usize]) -> Result<usize> {
    values.iter().try_fold(0usize, |a, &b| {
        a.checked_add(b)
            .ok_or_else(|| loader_err("DFlash allocation size overflow"))
    })
}
fn dense_metadata(a: &SafetensorsArchive, name: &str, shape: &[usize]) -> Result<usize> {
    let info = a
        .tensor_info(name)
        .map_err(|e| loader_err_ctx("DFlash metadata", format!("{name}: {e}")))?;
    if info.shape != shape
        || !matches!(info.dtype.as_str(), "BF16" | "F16" | "F32")
        || info.len_bytes
            != product(&[product(shape)?, if info.dtype == "F32" { 4 } else { 2 }])? as u64
    {
        return Err(loader_err_ctx("DFlash tensor shape/dtype", name));
    }
    product(&[product(shape)?, 2])
}

fn linear_metadata(
    cfg: &DFlash2Config,
    a: &SafetensorsArchive,
    name: &str,
    n: usize,
    k: usize,
    rn: usize,
    cn: usize,
) -> Result<usize> {
    let quant = cfg
        .model
        .quant
        .for_linear(name)
        .map_err(|e| loader_err_ctx("DFlash metadata", format!("{name}: {e}")))?;
    match quant {
        QuantScheme::Unquantized => {
            dense_metadata(a, &format!("{name}.weight"), &[n, k])?;
            product(&[rn, cn, 2])
        }
        QuantScheme::CompressedTensors {
            num_bits: bits @ (4 | 8),
            group_size,
            symmetric: true,
            ..
        } => {
            let pack_factor = 32 / bits;
            let p = a
                .tensor_info(&format!("{name}.weight_packed"))
                .map_err(|e| loader_err_ctx("DFlash metadata", format!("{name}: {e}")))?;
            let s = a
                .tensor_info(&format!("{name}.weight_scale"))
                .map_err(|e| loader_err_ctx("DFlash metadata", format!("{name}: {e}")))?;
            if a.resolve_name(&format!("{name}.weight_zero_point"))
                .is_some()
                || !k.is_multiple_of(pack_factor)
                || p.shape != [n, k / pack_factor]
                || !matches!(p.dtype.as_str(), "I32" | "U32")
                || s.shape.len() != 2
                || s.shape[0] != n
                || s.shape[1] == 0
                || !matches!(s.dtype.as_str(), "BF16" | "F16" | "F32")
                || !k.is_multiple_of(s.shape[1])
            {
                return Err(loader_err_ctx("DFlash packed/scales metadata", name));
            }
            if p.len_bytes != product(&[n, k / pack_factor, 4])? as u64
                || s.len_bytes
                    != product(&[n, s.shape[1], if s.dtype == "F32" { 4 } else { 2 }])? as u64
            {
                return Err(loader_err_ctx("DFlash tensor payload length", name));
            }
            let groups = s.shape[1];
            let gs = k / groups;
            let channelwise = groups == 1 && (group_size == 0 || k > MARLIN_TILE_K_W4);
            if (channelwise && cn != k)
                || (!channelwise
                    && (!matches!(gs, 32 | 64 | 128)
                        || (group_size != 0 && group_size != gs)
                        || !cn.is_multiple_of(gs)))
                || !rn.is_multiple_of(MARLIN_TILE_N)
                || !cn.is_multiple_of(32)
            {
                return Err(loader_err_ctx(
                    "DFlash unsupported scale groups/shard alignment",
                    name,
                ));
            }
            if let Some(block) = cfg
                .model
                .quant
                .input_hadamard(name)
                .map_err(|e| loader_err_ctx("DFlash metadata", format!("{name}: {e}")))?
                && (!SUPPORTED_HADAMARD_BLOCKS.contains(&block) || !cn.is_multiple_of(block))
            {
                return Err(loader_err_ctx("DFlash Hadamard shard alignment", name));
            }
            sum(&[
                product(&[rn, cn / pack_factor, 4])?,
                product(&[rn, cn / gs, 2])?,
                2 * DEVICE_SCRATCH_ALIGNMENT_BYTES,
            ])
        }
        _ => Err(loader_err_ctx(
            "unsupported DFlash linear quantization",
            name,
        )),
    }
}

/// Threshold (`32 MiB` per codebook) above which `DFlash2` selector codebooks
/// (`predecessor_codebook` / `successor_codebook`, `242.5 MiB` combined on 248K-vocab models)
/// are hosted in zero-copy pinned `MappedHostBuffer` instead of GPU VRAM. Each draft round
/// reads only `~31.5 KiB` across `k = 7` slots (`~18 µs` over PCIe 4.0 x8) at 0-ULP BF16 parity.
const DFLASH2_HOST_CODEBOOK_MIN_BYTES: usize = 32 * 1024 * 1024;

#[inline]
fn use_host_selector_codebooks(cfg: &DFlash2Config) -> bool {
    cfg.model
        .vocab_size
        .saturating_mul(cfg.selector_rank)
        .saturating_mul(2)
        >= DFLASH2_HOST_CODEBOOK_MIN_BYTES
}

fn weight_arena_bytes(
    cfg: &DFlash2Config,
    a: &SafetensorsArchive,
    tp: usize,
    capacity: usize,
) -> Result<usize> {
    let c = &cfg.model;
    if !matches!(tp, 1 | 2 | 4)
        || capacity == 0
        || capacity > DFLASH2_MAX_KV_CAPACITY
        || !c.num_attention_heads.is_multiple_of(tp)
        || !c.num_key_value_heads.is_multiple_of(tp)
        || !c.intermediate_size.is_multiple_of(tp)
    {
        return Err(loader_err(
            "DFlash target/rank/capacity mismatch (max capacity 262144 tokens / 16384 pages)",
        ));
    }
    let (h, d) = (c.hidden_size, c.head_dim);
    let q = product(&[c.num_attention_heads, d])?;
    let kv = product(&[c.num_key_value_heads, d])?;
    let i = c.intermediate_size;
    if [q, kv, i, c.vocab_size]
        .iter()
        .any(|&n| n > i32::MAX as usize)
    {
        return Err(loader_err("DFlash dimensions exceed native kernel limits"));
    }
    let coeff = if cfg.has_conv() {
        product(&[2, cfg.taps, h / cfg.group])?
    } else {
        0
    };
    let rows = sum(&[capacity, cfg.block_size])?;
    let host_codebooks = cfg.has_selector() && use_host_selector_codebooks(cfg);
    let use_inv_freq = rows > 8192;
    let mut bytes = vec![
        DFLASH2_WEIGHT_ARENA_SLACK_BYTES,
        if use_inv_freq {
            product(&[d / 2, 4])?
        } else {
            product(&[rows, d, 4])?
        },
        product(&[rows.div_ceil(16), 4])?,
    ];
    for name in ["hidden_norm.weight", "norm.weight"] {
        bytes.push(dense_metadata(a, name, &[h])?);
    }
    if cfg.has_selector() {
        for name in ["predecessor_codebook", "successor_codebook"] {
            let sz = dense_metadata(
                a,
                &format!("candidate_selector.{name}"),
                &[c.vocab_size, cfg.selector_rank],
            )?;
            if !host_codebooks {
                bytes.push(sz);
            }
        }
    }
    let fc_k = product(&[h, cfg.feature_count()])?;
    bytes.push(linear_metadata(cfg, a, "fc", h, fc_k, h, fc_k)?);
    if cfg.has_selector() {
        bytes.push(linear_metadata(
            cfg,
            a,
            "candidate_selector.hidden_projection",
            cfg.selector_rank,
            h,
            cfg.selector_rank,
            h,
        )?);
    }
    for l in 0..c.num_hidden_layers {
        let p = format!("layers.{l}");
        // concat_n_matrix requires identical effective quantization across parts.
        for parts in [
            vec!["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"],
            vec!["mlp.gate_proj", "mlp.up_proj"],
        ] {
            let mut first = None;
            for part in parts {
                let name = format!("{p}.{part}");
                let quant = c
                    .quant
                    .for_linear(&name)
                    .map_err(|e| loader_err_ctx("DFlash fused quantization", e.to_string()))?;
                let signature = match quant {
                    QuantScheme::Unquantized => (0usize, 0usize, None),
                    QuantScheme::CompressedTensors { num_bits, .. } => {
                        let s = a
                            .tensor_info(&format!("{name}.weight_scale"))
                            .map_err(|e| loader_err_ctx("DFlash fused scales", e.to_string()))?;
                        let groups = s.shape.get(1).copied().unwrap_or(0);
                        (
                            num_bits,
                            groups,
                            c.quant.input_hadamard(&name).map_err(|e| {
                                loader_err_ctx("DFlash fused Hadamard", e.to_string())
                            })?,
                        )
                    }
                    _ => {
                        return Err(loader_err_ctx(
                            "unsupported DFlash linear quantization",
                            name,
                        ));
                    }
                };
                if first.as_ref().is_some_and(|s| s != &signature) {
                    return Err(loader_err_ctx("mismatched fused DFlash projections", name));
                }
                first = Some(signature);
            }
        }
        for (name, size) in [
            ("input_layernorm", h),
            ("post_attention_layernorm", h),
            ("self_attn.q_norm", d),
            ("self_attn.k_norm", d),
        ] {
            bytes.push(dense_metadata(a, &format!("{p}.{name}.weight"), &[size])?);
        }
        if cfg.has_conv() {
            for conv in ["attention_conv", "mlp_conv"] {
                bytes.push(dense_metadata(
                    a,
                    &format!("{p}.{conv}.base_kernel"),
                    &[2, cfg.taps, h],
                )?);
                bytes.push(linear_metadata(
                    cfg,
                    a,
                    &format!("{p}.{conv}.kernel_projection"),
                    coeff,
                    h,
                    coeff,
                    h,
                )?);
            }
        }
        for (name, n, k, rn, cn) in [
            ("self_attn.q_proj", q, h, q / tp, h),
            ("self_attn.k_proj", kv, h, kv / tp, h),
            ("self_attn.v_proj", kv, h, kv / tp, h),
            ("self_attn.o_proj", h, q, h, q / tp),
            ("mlp.gate_proj", i, h, i / tp, h),
            ("mlp.up_proj", i, h, i / tp, h),
            ("mlp.down_proj", h, i, h, i / tp),
        ] {
            let name = format!("{p}.{name}");
            let b = linear_metadata(cfg, a, &name, n, k, rn, cn)?;
            bytes.push(b);
            if (name.ends_with("k_proj") || name.ends_with("v_proj"))
                && !matches!(
                    c.quant
                        .for_linear(&name)
                        .map_err(|e| loader_err_ctx("DFlash metadata", format!("{name}: {e}")))?,
                    QuantScheme::Unquantized
                )
            {
                bytes.push(b); // quantized fused QKV also owns a separate KV projection
            }
        }
    }
    sum(&bytes)
}

fn dflash_ring_params(cfg: &DFlash2Config, tp: usize, target_tiered_moe: bool) -> (usize, usize) {
    if cfg.model.hidden_size >= 5120 && tp > 1 {
        (
            MAX_DFLASH_BATCH_SLOTS,
            ((cfg.window + cfg.block_size).div_ceil(DFLASH2_KV_PAGE_BLOCK_TOKENS) + 16).max(144),
        )
    } else {
        // Tiered MoE (e.g. Flash-Next 80B-A3B) runs at <= 4 concurrent sequences on 24 GiB cards;
        // capping ring KV at 4 slots preserves GDN state-pool headroom (`>= 13` slots on TP=2).
        let slots = if target_tiered_moe || (tp == 1 && cfg.model.hidden_size <= 2560) {
            4
        } else {
            8
        };
        (
            slots,
            (cfg.window + cfg.block_size).div_ceil(DFLASH2_KV_PAGE_BLOCK_TOKENS) + 9,
        )
    }
}

/// Scratch arena size for context ingestion (`256`-row chunks). Always `>= 32 MiB`,
/// expanding cleanly for high `feature_count()` (up to `DFLASH_MAX_LAYERS = 16`).
fn dflash_scratch_bytes(cfg: &DFlash2Config) -> usize {
    let ingest_peak = 256usize
        .saturating_mul(cfg.model.hidden_size)
        .saturating_mul(cfg.feature_count().saturating_add(2))
        .saturating_mul(2)
        .saturating_add(4 * 1024 * 1024);
    let aligned = (ingest_peak + (1024 * 1024 - 1)) & !(1024 * 1024 - 1);
    (32 * 1024 * 1024).max(aligned)
}

fn mandatory_bytes(
    cfg: &DFlash2Config,
    target: &ModelConfig,
    tp: usize,
    capacity: usize,
    weights: usize,
) -> Result<usize> {
    let rows = sum(&[capacity, cfg.block_size])?;
    let logical_pages = rows.div_ceil(DFLASH2_KV_PAGE_BLOCK_TOKENS);
    let (slot_count, ring_phys_per_slot) = dflash_ring_params(cfg, tp, target.uses_tiered_moe());
    if cfg.layer_windows.len() != cfg.num_layers() || cfg.layer_is_causal.len() != cfg.num_layers()
    {
        return Err(loader_err(
            "DFlash layer_windows/layer_is_causal length mismatch",
        ));
    }
    let kv_layer_pages = if cfg.all_layers_sliding() && logical_pages >= ring_phys_per_slot {
        cfg.num_layers() * slot_count * ring_phys_per_slot
    } else if cfg.is_hybrid_window() && logical_pages >= ring_phys_per_slot {
        cfg.sliding_layer_count() * slot_count * ring_phys_per_slot
            + cfg.full_layer_count() * logical_pages
    } else {
        cfg.num_layers() * logical_pages
    };
    let h = cfg.model.hidden_size;
    let b = cfg.block_size;
    // KvPool owns separate K/V buffers; descriptors and page bitmap are host-only.
    // Page-table device storage is in the weight arena. Draft KV is ALWAYS BF16.
    sum(&[
        weights,
        product(&[
            kv_layer_pages,
            16,
            cfg.model.num_key_value_heads / tp,
            cfg.model.head_dim,
            4,
        ])?,
        dflash_scratch_bytes(cfg),
        DFLASH2_FORWARD_GRAPH_ARENA_BYTES,
        product(&[b, h, 2])?,
        product(&[b - 1, cfg.selector_rank, 2])?.max(16),
        product(&[sum(&[product(&[4, b])?, 4])?, 4])?,
        product(&[b - 1, cfg.max_runtime_top_k(), 8])?,
        product(&[b - 1, 4])?,
        // Preserve NativeProposer's larger target tap capture for tiered MoE;
        // the drafter forward and shifted staging remain capped at 256 rows.
        product(&[
            capacity.min(if target.uses_tiered_moe() { 2048 } else { 256 }),
            target.hidden_size,
            cfg.feature_count(),
            2,
        ])?,
        product(&[
            capacity.min(256),
            target.hidden_size,
            cfg.feature_count(),
            2,
        ])?,
        product(&[target.hidden_size, target.hc_count.max(1), 2])?,
        product(&[b, target.vocab_size / tp, 2])?,
    ])
}

pub(crate) struct ServingReserve {
    pub resident_bytes: usize,
    pub min_state_slots: usize,
}

// Three private request states, M-1 verification extras, and one locked radix
// checkpoint. The preferred 24-slot serving pool is not an execution minimum.
fn minimum_serving_state_slots(block_size: usize) -> Result<usize> {
    block_size
        .checked_add(3)
        .ok_or_else(|| loader_err("DFlash state-slot budget overflow"))
}

pub(crate) struct DFlashReserveBudget {
    cfg: DFlash2Config,
    target: ModelConfig,
    tp: usize,
    weights_no_pages: usize,
    pub(crate) min_state_slots: usize,
}

impl DFlashReserveBudget {
    pub(crate) fn load(
        dir: &Path,
        target: &ModelConfig,
        tp: usize,
        block_size_override: Option<usize>,
    ) -> Result<Self> {
        let cfg = DFlash2Config::load(dir)?.with_block_size_override(block_size_override)?;
        if cfg.model.hidden_size != target.hidden_size || cfg.model.vocab_size != target.vocab_size
        {
            return Err(loader_err("DFlash target hidden/vocabulary/tap mismatch"));
        }
        cfg.validate_target_taps(target)?;
        let a = SafetensorsArchive::open(dir)
            .map_err(|e| loader_err_ctx("open DFlash weights", e.to_string()))?;
        let base_cap = 16usize;
        let base_rows = sum(&[base_cap, cfg.block_size])?;
        let base_pages = base_rows.div_ceil(DFLASH2_KV_PAGE_BLOCK_TOKENS);
        let base_rope = if base_rows > 8192 {
            (cfg.model.head_dim / 2) * 4
        } else {
            base_rows * cfg.model.head_dim * 4
        };
        let weights_at_base = weight_arena_bytes(&cfg, &a, tp, base_cap)?;
        let weights_no_pages = weights_at_base.saturating_sub(base_rope + base_pages * 4);
        Ok(Self {
            min_state_slots: minimum_serving_state_slots(cfg.block_size)?,
            cfg,
            target: target.clone(),
            tp,
            weights_no_pages,
        })
    }

    pub(crate) fn resident_bytes_for_pages(&self, target_pages: usize) -> Result<usize> {
        let capacity = target_pages
            .checked_mul(16)
            .ok_or_else(|| loader_err("DFlash context capacity overflow"))?
            .min(DFLASH2_MAX_KV_CAPACITY);
        let rows = sum(&[capacity, self.cfg.block_size])?;
        let logical_pages = rows.div_ceil(DFLASH2_KV_PAGE_BLOCK_TOKENS);
        let rope_bytes = if rows > 8192 {
            (self.cfg.model.head_dim / 2) * 4
        } else {
            rows * self.cfg.model.head_dim * 4
        };
        // Conservative 2 MiB cushion covers per-table alignment rounding in `weight_arena_bytes`
        // so the fit-time estimate never under-reserves relative to `serving_reserve`.
        let weights = sum(&[
            self.weights_no_pages,
            rope_bytes,
            logical_pages * 4,
            2 * 1024 * 1024,
        ])?;
        mandatory_bytes(&self.cfg, &self.target, self.tp, capacity, weights)
    }
}

pub(crate) fn serving_reserve(
    dir: &Path,
    target: &ModelConfig,
    tp: usize,
    capacity: usize,
    block_size_override: Option<usize>,
) -> Result<ServingReserve> {
    let capacity = capacity.min(DFLASH2_MAX_KV_CAPACITY);
    let cfg = DFlash2Config::load(dir)?.with_block_size_override(block_size_override)?;
    if cfg.model.hidden_size != target.hidden_size || cfg.model.vocab_size != target.vocab_size {
        return Err(loader_err("DFlash target hidden/vocabulary/tap mismatch"));
    }
    cfg.validate_target_taps(target)?;
    let a = SafetensorsArchive::open(dir)
        .map_err(|e| loader_err_ctx("open DFlash weights", e.to_string()))?;
    let weights = weight_arena_bytes(&cfg, &a, tp, capacity)?;
    Ok(ServingReserve {
        resident_bytes: mandatory_bytes(&cfg, target, tp, capacity, weights)?,
        min_state_slots: minimum_serving_state_slots(cfg.block_size)?,
    })
}

struct DFlashBatchIo {
    graphs: [Option<CudaGraph>; MAX_DFLASH_DRAFT_BATCH],
    hidden: DeviceBuffer,
    projected: DeviceBuffer,
    meta_dev: DeviceBuffer,
    block_tables_dev: DeviceBuffer,
    sliding_block_tables_dev: Option<DeviceBuffer>,
    topk_ids_dev: DeviceBuffer,
    topk_scores_dev: DeviceBuffer,
    out_path_dev: DeviceBuffer,
    max_blocks: usize,
    sliding_max_blocks: usize,
}

struct DFlashGraphIo {
    forward_graph: Option<CudaGraph>,
    select_greedy_graphs: [Option<CudaGraph>; MAX_DFLASH_BATCH_SLOTS],
    oom_disabled: bool,
    forward_arena: DeviceArena,
    meta_dev: DeviceBuffer,
    topk_ids_dev: DeviceBuffer,
    topk_scores_dev: DeviceBuffer,
    out_path_dev: DeviceBuffer,
}

pub struct DFlash2Rank {
    pub cfg: DFlash2Config,
    pub last_step_confs: Vec<f32>,
    pub last_batch_step_confs: Vec<Vec<f32>>,
    pub use_cuda_graph: bool,
    rank: usize,
    tp: usize,
    target_embedding: u64,
    graph_io: DFlashGraphIo,
    batch_io: Option<DFlashBatchIo>,
    _weights: DeviceArena,
    scratch: DeviceArena,
    kv: KvPool,
    sliding_kv: Option<KvPool>,
    layer_to_pool_idx: Vec<(bool, usize)>,
    all_pages: Vec<i32>,
    all_pages_dev: u64,
    ring_pages_dev_buf: Option<DeviceBuffer>,
    ring_slot_count: usize,
    sliding_all_pages: Vec<i32>,
    sliding_ring_pages_dev_buf: Option<DeviceBuffer>,
    sliding_pages_dev: u64,
    active_batch_slots: usize,
    slot_page_offsets: [usize; MAX_DFLASH_BATCH_SLOTS + 1],
    pages_dev: u64,
    capacity: usize,
    total_capacity: usize,
    max_rows: usize,
    committed: usize,
    active_slot: usize,
    batch_mode: bool,
    slot_committed: [usize; MAX_DFLASH_BATCH_SLOTS],
    proposal_anchor: Option<i32>,
    last_ctx_ptr: u64,
    fc: Linear,
    hidden_norm: u64,
    final_norm: u64,
    layers: Vec<Layer>,
    rope: u64,
    rope_rows: usize,
    rope_uses_inv_freq: bool,
    hp: Option<Linear>,
    pred: u64,
    succ: u64,
    _host_pred: Option<MappedHostBuffer>,
    _host_succ: Option<MappedHostBuffer>,
    pub hidden: DeviceBuffer,
    projected: DeviceBuffer,
}
impl DFlash2Rank {
    pub fn load(
        t: &Qwen3_5ModelRank,
        dir: &Path,
        capacity: usize,
        max_rows: usize,
        block_size_override: Option<usize>,
    ) -> Result<Self> {
        let cfg = DFlash2Config::load(dir)?.with_block_size_override(block_size_override)?;
        let c = &cfg.model;
        let (h, d, tp, r) = (c.hidden_size, c.head_dim, t.tp_size, t.rank);
        if !matches!(tp, 1 | 2 | 4)
            || r >= tp
            || h != t.cfg.hidden_size
            || c.vocab_size != t.cfg.vocab_size
            || !c.num_attention_heads.is_multiple_of(tp)
            || !c.num_key_value_heads.is_multiple_of(tp)
            || !c.intermediate_size.is_multiple_of(tp)
            || capacity == 0
            || capacity > DFLASH2_MAX_KV_CAPACITY
            || max_rows == 0
            || max_rows > DFLASH2_MAX_BATCH_ROWS
            || capacity < max_rows
        {
            return Err(loader_err(
                "DFlash target/rank/capacity mismatch (max capacity 262144 tokens / 16384 pages)",
            ));
        }
        cfg.validate_target_taps(&t.cfg)?;
        t.device.make_current()?;
        let archive = SafetensorsArchive::open(dir)
            .map_err(|e| loader_err_ctx("open DFlash weights", e.to_string()))?;
        let total_weight_bytes = weight_arena_bytes(&cfg, &archive, tp, capacity)?;
        mandatory_bytes(&cfg, &t.cfg, tp, capacity, total_weight_bytes)?;
        let (q, kv, i) = (
            c.num_attention_heads * d / tp,
            c.num_key_value_heads * d / tp,
            c.intermediate_size / tp,
        );
        if cfg.layer_windows.len() != cfg.num_layers()
            || cfg.layer_is_causal.len() != cfg.num_layers()
        {
            return Err(loader_err(
                "DFlash layer_windows/layer_is_causal length mismatch",
            ));
        }
        let coeff = if cfg.has_conv() {
            2 * cfg.taps * (h / cfg.group)
        } else {
            0
        };
        let rope_rows = capacity + cfg.block_size;
        let mut weights =
            DeviceArena::new_on_stream(t.device.device_id, total_weight_bytes, &t.stream)?;
        let fc_max_bytes = h.saturating_mul(h.saturating_mul(cfg.feature_count().max(1)));
        let layer_max_bytes = (2 * i).max(q + 2 * kv).saturating_mul(h);
        let max_repack_bytes = fc_max_bytes.max(layer_max_bytes).max(16 * 1024 * 1024);
        let mut upload_ring =
            crate::cuda::PinnedUploadRing::new(t.device.device_id, max_repack_bytes, &t.stream)?;
        fn read(a: &SafetensorsArchive, name: &str, shape: &[usize]) -> Result<Vec<u16>> {
            let info = a
                .tensor_info(name)
                .map_err(|e| loader_err_ctx("missing DFlash tensor", e.to_string()))?;
            if info.shape != shape || !matches!(info.dtype.as_str(), "BF16" | "F16" | "F32") {
                return Err(loader_err_ctx(
                    "DFlash tensor shape/dtype",
                    format!(
                        "tensor '{name}' has shape {:?} dtype {} (expected {shape:?} BF16/F16/F32)",
                        info.shape, info.dtype
                    ),
                ));
            }
            a.read_bf16_bits(name)
                .map_err(|e| loader_err_ctx("read DFlash BF16 tensor", e.to_string()))
        }
        enum HostSlice {
            DenseBf16(Vec<u16>),
            Marlin {
                packed: Vec<u32>,
                scales: Vec<u16>,
                bits: u8,
                eff_gs: usize,
                group_blocks: i32,
                hadamard_block: usize,
            },
        }
        let read_slice = |name: &str,
                          n: usize,
                          k: usize,
                          rs: usize,
                          rn: usize,
                          cs: usize,
                          cn: usize|
         -> Result<HostSlice> {
            match c
                .quant
                .for_linear(name)
                .map_err(|e| loader_err_ctx("DFlash linear quant rule", e.to_string()))?
            {
                QuantScheme::Unquantized => {
                    let full = read(&archive, &format!("{name}.weight"), &[n, k])?;
                    if rs == 0 && rn == n && cs == 0 && cn == k {
                        return Ok(HostSlice::DenseBf16(full));
                    }
                    if cs == 0 && cn == k {
                        return Ok(HostSlice::DenseBf16(full[rs * k..(rs + rn) * k].to_vec()));
                    }
                    let values: Vec<u16> = full[rs * k..(rs + rn) * k]
                        .chunks_exact(k)
                        .flat_map(|row| row[cs..cs + cn].iter().copied())
                        .collect();
                    Ok(HostSlice::DenseBf16(values))
                }
                QuantScheme::CompressedTensors {
                    num_bits: bits @ (4 | 8),
                    group_size,
                    symmetric: true,
                    ..
                } => {
                    let pack_factor = 32 / bits;
                    if archive
                        .resolve_name(&format!("{name}.weight_zero_point"))
                        .is_some()
                    {
                        return Err(loader_err_ctx(
                            "DFlash quantized tensor",
                            format!("asymmetric weight_zero_point is not supported on '{name}'"),
                        ));
                    }
                    let p_key = format!("{name}.weight_packed");
                    let s_key = format!("{name}.weight_scale");
                    let p_info = archive.tensor_info(&p_key).map_err(|e| {
                        loader_err_ctx("missing DFlash weight_packed", e.to_string())
                    })?;
                    let s_info = archive.tensor_info(&s_key).map_err(|e| {
                        loader_err_ctx("missing DFlash weight_scale", e.to_string())
                    })?;
                    if !matches!(p_info.dtype.as_str(), "I32" | "U32")
                        || !k.is_multiple_of(pack_factor)
                        || p_info.shape.as_slice() != [n, k / pack_factor]
                        || !matches!(s_info.dtype.as_str(), "BF16" | "F16" | "F32")
                        || s_info.shape.len() != 2
                        || s_info.shape[0] != n
                    {
                        return Err(loader_err_ctx(
                            "DFlash quantized tensor shape/dtype",
                            format!(
                                "'{name}' packed {:?} {} / scale {:?} {} (expected [{n}, {}] I32 and [{n}, G] BF16)",
                                p_info.shape,
                                p_info.dtype,
                                s_info.shape,
                                s_info.dtype,
                                k / pack_factor
                            ),
                        ));
                    }
                    let num_groups = s_info.shape[1];
                    if num_groups == 0 || !k.is_multiple_of(num_groups) {
                        return Err(loader_err_ctx(
                            "DFlash quantized scale groups",
                            format!(
                                "invalid scale shape {:?} for K={k} on '{name}'",
                                s_info.shape
                            ),
                        ));
                    }
                    let eff_gs = k / num_groups;
                    let channelwise = num_groups == 1 && (group_size == 0 || k > MARLIN_TILE_K_W4);
                    let group_blocks = if channelwise {
                        if cs != 0 || cn != k {
                            return Err(loader_err_ctx(
                                "DFlash channelwise shard",
                                format!("cannot K-shard channelwise weight '{name}'"),
                            ));
                        }
                        MARLIN_CHANNELWISE_GROUP_BLOCKS
                    } else {
                        if !matches!(eff_gs, 32 | 64 | 128)
                            || (group_size != 0 && eff_gs != group_size)
                            || !cs.is_multiple_of(eff_gs)
                            || !cn.is_multiple_of(eff_gs)
                        {
                            return Err(loader_err_ctx(
                                "DFlash group size",
                                format!("unsupported group_size={eff_gs} on '{name}'"),
                            ));
                        }
                        (eff_gs / MARLIN_GROUP_BLOCK_K) as i32
                    };
                    let hadamard_block = match c
                        .quant
                        .input_hadamard_with_signs(name)
                        .map_err(|e| loader_err_ctx("DFlash input Hadamard rule", e.to_string()))?
                    {
                        Some((block_size, signs)) => {
                            if signs.is_some() {
                                return Err(loader_err_ctx(
                                    "DFlash Hadamard input signs",
                                    format!(
                                        "input sign-flip vectors are not supported on DFlash2 '{name}'"
                                    ),
                                ));
                            }
                            if !SUPPORTED_HADAMARD_BLOCKS.contains(&block_size)
                                || !cs.is_multiple_of(block_size)
                                || !cn.is_multiple_of(block_size)
                            {
                                return Err(loader_err_ctx(
                                    "DFlash Hadamard block",
                                    format!(
                                        "invalid Hadamard block_size={block_size} for K-slice [{cs}..{}] on '{name}'",
                                        cs + cn
                                    ),
                                ));
                            }
                            block_size
                        }
                        None => 0,
                    };
                    if !rn.is_multiple_of(MARLIN_TILE_N)
                        || !cn.is_multiple_of(32)
                        || !cs.is_multiple_of(pack_factor)
                    {
                        return Err(loader_err_ctx(
                            "DFlash Marlin alignment",
                            format!("unaligned slice [{rn}, {cn}] at col {cs} on '{name}'"),
                        ));
                    }
                    let full_p = archive
                        .read_u32(&p_key)
                        .map_err(|e| loader_err_ctx("read DFlash weight_packed", e.to_string()))?;
                    let full_s = archive
                        .read_bf16_bits(&s_key)
                        .map_err(|e| loader_err_ctx("read DFlash weight_scale", e.to_string()))?;
                    if rs == 0 && rn == n && cs == 0 && cn == k {
                        return Ok(HostSlice::Marlin {
                            packed: full_p,
                            scales: full_s,
                            bits: bits as u8,
                            eff_gs,
                            group_blocks,
                            hadamard_block,
                        });
                    }
                    let words_k = k / pack_factor;
                    let ws = cs / pack_factor;
                    let wn = cn / pack_factor;
                    let gs = cs / eff_gs;
                    let gn = cn / eff_gs;
                    let (packed, scales) = if cs == 0 && cn == k {
                        (
                            full_p[rs * words_k..(rs + rn) * words_k].to_vec(),
                            full_s[rs * num_groups..(rs + rn) * num_groups].to_vec(),
                        )
                    } else {
                        (
                            full_p[rs * words_k..(rs + rn) * words_k]
                                .chunks_exact(words_k)
                                .flat_map(|row| row[ws..ws + wn].iter().copied())
                                .collect(),
                            full_s[rs * num_groups..(rs + rn) * num_groups]
                                .chunks_exact(num_groups)
                                .flat_map(|row| row[gs..gs + gn].iter().copied())
                                .collect(),
                        )
                    };
                    Ok(HostSlice::Marlin {
                        packed,
                        scales,
                        bits: bits as u8,
                        eff_gs,
                        group_blocks,
                        hadamard_block,
                    })
                }
                _ => Err(loader_err("unsupported DFlash linear quantization")),
            }
        };
        let upload_slice_linear = |a: &mut DeviceArena,
                                   ring: &mut crate::cuda::PinnedUploadRing,
                                   slice: HostSlice,
                                   rn: usize,
                                   cn: usize|
         -> Result<Linear> {
            match slice {
                HostSlice::DenseBf16(values) => Ok(Linear::DenseBf16 {
                    weight: ring.upload_slice(a, &values, &t.stream)?,
                    n: rn,
                    k: cn,
                }),
                HostSlice::Marlin {
                    packed,
                    scales,
                    bits,
                    eff_gs,
                    group_blocks,
                    hadamard_block,
                } => {
                    let (r_idx, staging_addr) = ring.stage_repack_input(&packed, &t.stream)?;
                    let weight = a.alloc_aligned(packed.len() * 4)?;
                    let ex = t.stream.exec(0, 0);
                    if bits == 8 {
                        check_rc(
                            // SAFETY: staging_addr and weight are valid device allocations of packed.len() u32 words on t.stream.
                            unsafe {
                                ffi::warp34_marlin_repack_int8(
                                    &ex,
                                    staging_addr as *const u32,
                                    weight as *mut u32,
                                    cn as i64,
                                    rn as i64,
                                )
                            },
                            "DFlash marlin_repack_int8",
                        )?;
                    } else {
                        check_rc(
                            // SAFETY: staging_addr and weight are valid device allocations of packed.len() u32 words on t.stream.
                            unsafe {
                                ffi::warp34_marlin_repack_int4(
                                    &ex,
                                    staging_addr as *const u32,
                                    weight as *mut u32,
                                    cn as i64,
                                    rn as i64,
                                )
                            },
                            "DFlash marlin_repack_int4",
                        )?;
                    }
                    ring.finish_repack_stage(r_idx, &t.stream)?;
                    let perm_scales = marlin_permute_scales_from_n_major(
                        &scales,
                        cn,
                        rn,
                        if group_blocks == -1 { 0 } else { eff_gs },
                    );
                    let scales_ptr = ring.upload_slice(a, &perm_scales, &t.stream)?;
                    Ok(Linear::MarlinBf16 {
                        weight,
                        scales: scales_ptr,
                        n: rn,
                        k: cn,
                        bits,
                        group_blocks,
                        hadamard_block,
                    })
                }
            }
        };
        let upload = |a: &mut DeviceArena,
                      ring: &mut crate::cuda::PinnedUploadRing,
                      name: &str,
                      shape: &[usize]|
         -> Result<u64> {
            ring.upload_slice(a, &read(&archive, name, shape)?, &t.stream)
        };
        let matrix = |a: &mut DeviceArena,
                      ring: &mut crate::cuda::PinnedUploadRing,
                      name: &str,
                      n: usize,
                      k: usize,
                      rs: usize,
                      rn: usize,
                      cs: usize,
                      cn: usize|
         -> Result<Linear> {
            let slice = read_slice(name, n, k, rs, rn, cs, cn)?;
            upload_slice_linear(a, ring, slice, rn, cn)
        };
        let concat_n_matrix = |a: &mut DeviceArena,
                               ring: &mut crate::cuda::PinnedUploadRing,
                               parts: &[(&str, usize)],
                               k: usize|
         -> Result<Linear> {
            let mut total_rn = 0usize;
            let mut acc: Option<HostSlice> = None;
            for &(name, local) in parts {
                let part = read_slice(name, local * tp, k, r * local, local, 0, k)?;
                total_rn += local;
                match (&mut acc, part) {
                    (None, p) => acc = Some(p),
                    (Some(HostSlice::DenseBf16(dst)), HostSlice::DenseBf16(src)) => {
                        dst.extend_from_slice(&src);
                    }
                    (
                        Some(HostSlice::Marlin {
                            packed: dp,
                            scales: ds,
                            bits: db,
                            eff_gs: dg,
                            group_blocks: dgb,
                            hadamard_block: shb_dst,
                        }),
                        HostSlice::Marlin {
                            packed: sp,
                            scales: ss,
                            bits: sb,
                            eff_gs: sg,
                            group_blocks: sgb,
                            hadamard_block: shb,
                        },
                    ) if *db == sb && *dg == sg && *dgb == sgb && *shb_dst == shb => {
                        dp.extend_from_slice(&sp);
                        ds.extend_from_slice(&ss);
                    }
                    _ => {
                        return Err(loader_err(
                            "mismatched quantization schemes across fused DFlash projections",
                        ));
                    }
                }
            }
            upload_slice_linear(a, ring, acc.expect("non-empty parts"), total_rn, k)
        };
        let fc = matrix(
            &mut weights,
            &mut upload_ring,
            "fc",
            h,
            h * cfg.feature_count(),
            0,
            h,
            0,
            h * cfg.feature_count(),
        )?;
        let hidden_norm = upload(&mut weights, &mut upload_ring, "hidden_norm.weight", &[h])?;
        let final_norm = upload(&mut weights, &mut upload_ring, "norm.weight", &[h])?;
        let mut layers = Vec::with_capacity(c.num_hidden_layers);
        for l in 0..c.num_hidden_layers {
            let prefix = format!("layers.{l}");
            let norm = |arena: &mut DeviceArena,
                        ring: &mut crate::cuda::PinnedUploadRing,
                        name: &str,
                        size: usize| {
                upload(arena, ring, &format!("{prefix}.{name}.weight"), &[size])
            };
            let q_name = format!("{prefix}.self_attn.q_proj");
            let k_name = format!("{prefix}.self_attn.k_proj");
            let v_name = format!("{prefix}.self_attn.v_proj");
            let qkv = concat_n_matrix(
                &mut weights,
                &mut upload_ring,
                &[(&q_name, q), (&k_name, kv), (&v_name, kv)],
                h,
            )?;
            let kv_proj = match qkv {
                Linear::DenseBf16 { weight, .. } => Linear::DenseBf16 {
                    weight: weight + (q * h * 2) as u64,
                    n: 2 * kv,
                    k: h,
                },
                Linear::MarlinBf16 { .. } => concat_n_matrix(
                    &mut weights,
                    &mut upload_ring,
                    &[(&k_name, kv), (&v_name, kv)],
                    h,
                )?,
            };
            let out = matrix(
                &mut weights,
                &mut upload_ring,
                &format!("{prefix}.self_attn.o_proj"),
                h,
                q * tp,
                0,
                h,
                r * q,
                q,
            )?;
            let gate_name = format!("{prefix}.mlp.gate_proj");
            let up_name = format!("{prefix}.mlp.up_proj");
            let gate_up = concat_n_matrix(
                &mut weights,
                &mut upload_ring,
                &[(&gate_name, i), (&up_name, i)],
                h,
            )?;
            let down = matrix(
                &mut weights,
                &mut upload_ring,
                &format!("{prefix}.mlp.down_proj"),
                h,
                i * tp,
                0,
                h,
                r * i,
                i,
            )?;
            let conv = |arena: &mut DeviceArena,
                        ring: &mut crate::cuda::PinnedUploadRing,
                        name: &str|
             -> Result<Conv> {
                Ok(Conv {
                    projection: matrix(
                        arena,
                        ring,
                        &format!("{prefix}.{name}.kernel_projection"),
                        coeff,
                        h,
                        0,
                        coeff,
                        0,
                        h,
                    )?,
                    base: upload(
                        arena,
                        ring,
                        &format!("{prefix}.{name}.base_kernel"),
                        &[2, cfg.taps, h],
                    )?,
                })
            };
            let input_norm = norm(&mut weights, &mut upload_ring, "input_layernorm", h)?;
            let post_norm = norm(
                &mut weights,
                &mut upload_ring,
                "post_attention_layernorm",
                h,
            )?;
            let q_norm = norm(&mut weights, &mut upload_ring, "self_attn.q_norm", d)?;
            let k_norm = norm(&mut weights, &mut upload_ring, "self_attn.k_norm", d)?;
            let attn_conv = if cfg.has_conv() {
                Some(conv(&mut weights, &mut upload_ring, "attention_conv")?)
            } else {
                None
            };
            let mlp_conv = if cfg.has_conv() {
                Some(conv(&mut weights, &mut upload_ring, "mlp_conv")?)
            } else {
                None
            };
            layers.push(Layer {
                input_norm,
                post_norm,
                q_norm,
                k_norm,
                qkv,
                kv: kv_proj,
                out,
                gate_up,
                down,
                attn_conv,
                mlp_conv,
            });
        }
        let (hp, pred, succ, host_pred, host_succ) = if cfg.has_selector() {
            let hp = matrix(
                &mut weights,
                &mut upload_ring,
                "candidate_selector.hidden_projection",
                cfg.selector_rank,
                h,
                0,
                cfg.selector_rank,
                0,
                h,
            )?;
            let (pred, succ, host_pred, host_succ) = if use_host_selector_codebooks(&cfg) {
                let load_host_codebook = |name: &str| -> Result<(u64, MappedHostBuffer)> {
                    let bits = read(&archive, name, &[c.vocab_size, cfg.selector_rank])?;
                    let bytes = bits.len() * core::mem::size_of::<u16>();
                    let buf = MappedHostBuffer::alloc_unzeroed(bytes)?;
                    // SAFETY: `buf` is allocated for `bytes` contiguous bytes and `bits` has `bytes` bytes.
                    unsafe {
                        core::ptr::copy_nonoverlapping(
                            bits.as_ptr().cast::<u8>(),
                            buf.host_ptr.cast::<u8>(),
                            bytes,
                        );
                    }
                    Ok((buf.dev_ptr as u64, buf))
                };
                let (p_ptr, p_buf) = load_host_codebook("candidate_selector.predecessor_codebook")?;
                let (s_ptr, s_buf) = load_host_codebook("candidate_selector.successor_codebook")?;
                (p_ptr, s_ptr, Some(p_buf), Some(s_buf))
            } else {
                let p_ptr = upload(
                    &mut weights,
                    &mut upload_ring,
                    "candidate_selector.predecessor_codebook",
                    &[c.vocab_size, cfg.selector_rank],
                )?;
                let s_ptr = upload(
                    &mut weights,
                    &mut upload_ring,
                    "candidate_selector.successor_codebook",
                    &[c.vocab_size, cfg.selector_rank],
                )?;
                (p_ptr, s_ptr, None, None)
            };
            (Some(hp), pred, succ, host_pred, host_succ)
        } else {
            (None, 0u64, 0u64, None, None)
        };
        drop(upload_ring);
        // For compact contexts (`<= 8192` rows, `<= 4 MiB`), keep the exact host-computed FP32
        // cos/sin table for 0-ULP SGLang donor parity; for long contexts (`> 8192` rows, e.g.
        // 128K serving), store FP32 `inv_freq` [d / 2] and evaluate `sincosf` on the fly to save
        // 64 MiB VRAM.
        let rope_uses_inv_freq = rope_rows > 8192;
        let rope = if rope_uses_inv_freq {
            let inv_freq: Vec<f32> = (0..d / 2)
                .map(|j| 1.0f32 / c.rope_theta.powf((2 * j) as f32 / d as f32))
                .collect();
            weights.upload_slice(&inv_freq, &t.stream)?
        } else {
            let mut table = vec![0f32; rope_rows * d];
            for pos in 0..rope_rows {
                for j in 0..d / 2 {
                    let angle = pos as f32 * (1.0 / c.rope_theta.powf((2 * j) as f32 / d as f32));
                    table[pos * d + j] = angle.cos();
                    table[pos * d + d / 2 + j] = angle.sin();
                }
            }
            weights.upload_slice(&table, &t.stream)?
        };
        let logical_pages = rope_rows.div_ceil(DFLASH2_KV_PAGE_BLOCK_TOKENS);
        let (slot_count, ring_phys_per_slot) =
            dflash_ring_params(&cfg, tp, t.cfg.uses_tiered_moe());
        let use_hybrid_sliding_pool = cfg.is_hybrid_window() && logical_pages >= ring_phys_per_slot;
        let mut primary_layer_ids = Vec::with_capacity(c.num_hidden_layers);
        let mut sliding_layer_ids = Vec::new();
        let mut layer_to_pool_idx = vec![(false, 0usize); c.num_hidden_layers];
        for (l, slot) in layer_to_pool_idx
            .iter_mut()
            .enumerate()
            .take(c.num_hidden_layers)
        {
            if use_hybrid_sliding_pool && cfg.layer_windows[l] > 0 {
                *slot = (true, sliding_layer_ids.len());
                sliding_layer_ids.push(l);
            } else {
                *slot = (false, primary_layer_ids.len());
                primary_layer_ids.push(l);
            }
        }
        let phys_kv_pages = if cfg.all_layers_sliding() && logical_pages >= ring_phys_per_slot {
            slot_count * ring_phys_per_slot
        } else {
            logical_pages
        };
        let mut kv = KvPool::new(
            t.device.device_id,
            ffi::WARP34_KV_NAMESPACE_DFLASH_DRAFT_CTX,
            &primary_layer_ids,
            c.num_key_value_heads / tp,
            d,
            DFLASH2_KV_PAGE_BLOCK_TOKENS,
            phys_kv_pages,
            KvFormatPolicy::Bf16,
        )?;
        let raw_pages: Vec<i32> = (0..kv.num_pages)
            .map(|_| kv.alloc_page().unwrap())
            .collect();
        let pages: Vec<i32> = (0..logical_pages)
            .map(|p| raw_pages[p % raw_pages.len()])
            .collect();
        let pages_dev = weights.upload_slice(&pages, &t.stream)?;
        let phys_per_slot = raw_pages.len() / slot_count;
        let ring_pages_dev_buf = if cfg.all_layers_sliding()
            && phys_per_slot * DFLASH2_KV_PAGE_BLOCK_TOKENS > cfg.window + cfg.block_size
        {
            let mut table = Vec::with_capacity(slot_count * logical_pages);
            for s in 0..slot_count {
                let base = s * phys_per_slot;
                for p in 0..logical_pages {
                    table.push(raw_pages[base + (p % phys_per_slot)]);
                }
            }
            let buf = DeviceBuffer::alloc(t.device.device_id, table.len() * 4)?;
            buf.copy_from_host(&table, &t.stream)?;
            Some(buf)
        } else {
            None
        };
        let (sliding_kv, sliding_all_pages, sliding_ring_pages_dev_buf, sliding_pages_dev) =
            if use_hybrid_sliding_pool {
                let sliding_phys_pages = slot_count * ring_phys_per_slot;
                let mut skv = KvPool::new(
                    t.device.device_id,
                    ffi::WARP34_KV_NAMESPACE_DFLASH_DRAFT_CTX,
                    &sliding_layer_ids,
                    c.num_key_value_heads / tp,
                    d,
                    DFLASH2_KV_PAGE_BLOCK_TOKENS,
                    sliding_phys_pages,
                    KvFormatPolicy::Bf16,
                )?;
                let s_raw: Vec<i32> = (0..skv.num_pages)
                    .map(|_| skv.alloc_page().unwrap())
                    .collect();
                let s_phys_per_slot = s_raw.len() / slot_count;
                let mut table = Vec::with_capacity(slot_count * logical_pages);
                for s in 0..slot_count {
                    let base = s * s_phys_per_slot;
                    for p in 0..logical_pages {
                        table.push(s_raw[base + (p % s_phys_per_slot)]);
                    }
                }
                let buf = DeviceBuffer::alloc(t.device.device_id, table.len() * 4)?;
                buf.copy_from_host(&table, &t.stream)?;
                let s_dev = buf.addr();
                (Some(skv), s_raw, Some(buf), s_dev)
            } else {
                (None, Vec::new(), None, 0u64)
            };
        let default_batch_slots = if ring_pages_dev_buf.is_some() {
            slot_count
        } else if raw_pages.len() >= 4096 {
            8.min(slot_count)
        } else {
            4.min(slot_count)
        };
        let hidden = DeviceBuffer::alloc(t.device.device_id, cfg.block_size * h * 2)?;
        let projected = DeviceBuffer::alloc(
            t.device.device_id,
            ((cfg.block_size - 1) * cfg.selector_rank * 2).max(16),
        )?;
        let k_draft = cfg.block_size - 1;
        let topk_elems = k_draft * cfg.max_runtime_top_k();
        let graph_io = DFlashGraphIo {
            forward_graph: None,
            select_greedy_graphs: std::array::from_fn(|_| None),
            oom_disabled: false,
            forward_arena: DeviceArena::new(t.device.device_id, DFLASH2_FORWARD_GRAPH_ARENA_BYTES)?,
            meta_dev: DeviceBuffer::alloc(t.device.device_id, (4 * cfg.block_size + 4) * 4)?,
            topk_ids_dev: DeviceBuffer::alloc(t.device.device_id, topk_elems * 4)?,
            topk_scores_dev: DeviceBuffer::alloc(t.device.device_id, topk_elems * 4)?,
            out_path_dev: DeviceBuffer::alloc(t.device.device_id, 2 * k_draft * 4)?,
        };
        t.stream.synchronize()?;
        let all_pages = raw_pages;
        let scratch_bytes = dflash_scratch_bytes(&cfg);
        let slot_page_offsets =
            Self::uniform_slot_page_offsets(all_pages.len(), default_batch_slots);
        Ok(Self {
            cfg,
            last_step_confs: Vec::new(),
            last_batch_step_confs: Vec::new(),
            use_cuda_graph: true,
            rank: r,
            tp,
            target_embedding: t.embed_tokens_ptr,
            graph_io,
            batch_io: None,
            _weights: weights,
            scratch: DeviceArena::new(t.device.device_id, scratch_bytes)?,
            kv,
            sliding_kv,
            layer_to_pool_idx,
            all_pages,
            all_pages_dev: pages_dev,
            ring_pages_dev_buf,
            ring_slot_count: slot_count,
            sliding_all_pages,
            sliding_ring_pages_dev_buf,
            sliding_pages_dev,
            active_batch_slots: default_batch_slots,
            slot_page_offsets,
            pages_dev,
            capacity,
            total_capacity: capacity,
            max_rows,
            committed: 0,
            active_slot: 0,
            batch_mode: false,
            slot_committed: [0; MAX_DFLASH_BATCH_SLOTS],
            proposal_anchor: None,
            last_ctx_ptr: 0,
            fc,
            hidden_norm,
            final_norm,
            layers,
            rope,
            rope_rows,
            rope_uses_inv_freq,
            hp,
            pred,
            succ,
            _host_pred: host_pred,
            _host_succ: host_succ,
            hidden,
            projected,
        })
    }
    pub fn set_adaptive_v1_top_k(&mut self, enabled: bool) {
        if self.cfg.has_selector() {
            return;
        }
        let next_top_k = if enabled { 8 } else { 1 };
        if self.cfg.top_k != next_top_k {
            self.cfg.top_k = next_top_k;
            self.graph_io.select_greedy_graphs = std::array::from_fn(|_| None);
            if let Some(bio) = self.batch_io.as_mut() {
                bio.graphs = std::array::from_fn(|_| None);
            }
        }
    }
    pub fn committed_len(&self) -> usize {
        self.committed
    }
    pub fn sliding_window(&self) -> usize {
        if self.cfg.all_layers_sliding() {
            self.cfg.window
        } else {
            0
        }
    }
    pub fn sliding_layer_window(&self) -> usize {
        if self.cfg.layer_windows.iter().any(|&w| w > 0) {
            self.cfg.window
        } else {
            0
        }
    }
    pub fn sliding_ring_phys_pages_per_slot(&self) -> Option<usize> {
        if self.sliding_ring_pages_dev_buf.is_some() {
            Some(self.sliding_all_pages.len() / self.ring_slot_count)
        } else {
            self.ring_phys_pages_per_slot()
        }
    }
    pub fn set_committed(&mut self, len: usize) -> Result<()> {
        if len > self.capacity {
            return Err(loader_err("DFlash committed length exceeds capacity"));
        }
        self.committed = len;
        self.slot_committed[self.active_slot] = len;
        self.proposal_anchor = None;
        Ok(())
    }
    #[inline]
    fn layer_uses_sliding_pool(&self, l: usize) -> bool {
        self.layer_to_pool_idx[l].0
    }
    #[inline]
    fn layer_kv_layout(&self, l: usize) -> &ffi::Warp34KvLayerLayout {
        let (is_sliding, idx) = self.layer_to_pool_idx[l];
        if is_sliding {
            &self.sliding_kv.as_ref().unwrap().layers[idx].layout
        } else {
            &self.kv.layers[idx].layout
        }
    }
    pub fn kv_layouts(&self) -> Vec<ffi::Warp34KvLayerLayout> {
        (0..self.layers.len())
            .map(|l| *self.layer_kv_layout(l))
            .collect()
    }
    fn uniform_slot_page_offsets(
        total_pages: usize,
        slot_count: usize,
    ) -> [usize; MAX_DFLASH_BATCH_SLOTS + 1] {
        let slots = slot_count.clamp(1, MAX_DFLASH_BATCH_SLOTS);
        let per_slot = total_pages / slots;
        let used = per_slot * slots;
        let mut offsets = [used; MAX_DFLASH_BATCH_SLOTS + 1];
        for (s, off) in offsets.iter_mut().enumerate().take(slots) {
            *off = s * per_slot;
        }
        offsets
    }
    pub fn is_ring_kv(&self) -> bool {
        self.ring_pages_dev_buf.is_some()
    }
    pub fn total_kv_pages(&self) -> usize {
        self.all_pages.len()
    }
    pub fn max_batch_slot_count(&self) -> usize {
        if self.ring_pages_dev_buf.is_some() {
            self.ring_slot_count
        } else if self.all_pages.len() >= 4096 {
            8.min(self.ring_slot_count)
        } else {
            4.min(self.ring_slot_count)
        }
    }
    pub fn batch_slot_count(&self) -> usize {
        if self.ring_pages_dev_buf.is_some() {
            self.ring_slot_count
        } else {
            self.active_batch_slots
        }
    }
    pub fn slot_page_start(&self, slot: usize) -> usize {
        self.slot_page_offsets[slot.min(self.active_batch_slots)]
    }
    pub fn slot_page_end(&self, slot: usize) -> usize {
        self.slot_page_offsets[(slot + 1).min(self.active_batch_slots)]
    }
    pub fn slot_page_count(&self, slot: usize) -> usize {
        if self.ring_pages_dev_buf.is_some() {
            self.all_pages.len() / self.ring_slot_count
        } else {
            self.slot_page_end(slot)
                .saturating_sub(self.slot_page_start(slot))
        }
    }
    pub fn max_slot_page_count(&self) -> usize {
        if self.ring_pages_dev_buf.is_some() {
            self.all_pages.len() / self.ring_slot_count
        } else {
            (0..self.active_batch_slots)
                .map(|s| self.slot_page_count(s))
                .max()
                .unwrap_or(0)
        }
    }
    pub fn single_slot_capacity(&self) -> usize {
        self.total_capacity
    }
    pub fn slot_capacity(&self, slot: usize) -> usize {
        if self.ring_pages_dev_buf.is_some() {
            self.total_capacity
        } else {
            self.slot_page_count(slot)
                .saturating_mul(DFLASH2_KV_PAGE_BLOCK_TOKENS)
                .saturating_sub(self.cfg.block_size)
        }
    }
    pub fn max_batch_slot_capacity(&self) -> usize {
        if self.ring_pages_dev_buf.is_some() {
            self.total_capacity
        } else {
            self.max_slot_page_count()
                .saturating_mul(DFLASH2_KV_PAGE_BLOCK_TOKENS)
                .saturating_sub(self.cfg.block_size)
        }
    }
    pub fn slot_committed(&self, slot: usize) -> usize {
        if slot == self.active_slot {
            self.committed
        } else {
            self.slot_committed.get(slot).copied().unwrap_or(0)
        }
    }
    pub fn set_slot_committed(&mut self, slot: usize, committed: usize) {
        if slot < self.slot_committed.len() {
            self.slot_committed[slot] = committed;
        }
        if slot == self.active_slot {
            self.committed = committed;
            self.proposal_anchor = None;
        }
    }
    pub fn batch_slot_capacity_for_slots(&self, slots: usize) -> usize {
        if self.ring_pages_dev_buf.is_some() {
            self.total_capacity
        } else {
            let slots = slots.clamp(1, self.max_batch_slot_count().max(1));
            (self.all_pages.len() / slots)
                .saturating_mul(16)
                .saturating_sub(self.cfg.block_size)
        }
    }
    pub fn batch_slot_capacity(&self) -> usize {
        self.slot_capacity(0)
    }
    /// Adjusts the linear KV batch slot count (e.g. `8 -> 4 -> 2`) to a uniform partition
    /// for non-ring full-attention or hybrid `DFlash2` drafters.
    pub fn set_active_batch_slots(&mut self, slots: usize) -> Result<()> {
        if self.ring_pages_dev_buf.is_some() {
            return Ok(());
        }
        let max_slots = self.max_batch_slot_count().max(2);
        let clamped = slots.clamp(2, max_slots);
        let new_offsets = Self::uniform_slot_page_offsets(self.all_pages.len(), clamped);
        if clamped == self.active_batch_slots && new_offsets == self.slot_page_offsets {
            return Ok(());
        }
        self.active_batch_slots = clamped;
        self.slot_page_offsets = new_offsets;
        self.graph_io.forward_graph = None;
        self.graph_io.select_greedy_graphs = std::array::from_fn(|_| None);
        if let Some(bio) = &mut self.batch_io {
            bio.graphs = std::array::from_fn(|_| None);
        }
        if self.batch_mode {
            let active = self.active_slot.min(clamped - 1);
            self.active_slot = active;
            self.bind_slot_pages(active);
        }
        Ok(())
    }
    fn copy_disjoint_page_range_d2d(
        &self,
        t: &Qwen3_5ModelRank,
        src_page_start: usize,
        dst_page_start: usize,
        pages_to_copy: usize,
    ) -> Result<()> {
        if src_page_start == dst_page_start || pages_to_copy == 0 {
            return Ok(());
        }
        t.device.make_current()?;
        for layer in &self.kv.layers {
            let k_stride = layer.layout.k_page_stride_bytes as usize;
            let v_stride = layer.layout.v_page_stride_bytes as usize;
            let k_src = layer.k_buf.addr() + (src_page_start * k_stride) as u64;
            let k_dst = layer.k_buf.addr() + (dst_page_start * k_stride) as u64;
            let v_src = layer.v_buf.addr() + (src_page_start * v_stride) as u64;
            let v_dst = layer.v_buf.addr() + (dst_page_start * v_stride) as u64;
            check_rc(
                // SAFETY: Caller guarantees `[src, src + pages)` and `[dst, dst + pages)` are
                // disjoint ranges inside `layer.k_buf` / `layer.v_buf`.
                unsafe {
                    ffi::warp34_memcpy_d2d_async(
                        k_dst as *mut _,
                        k_src as *const _,
                        pages_to_copy * k_stride,
                        t.stream.handle,
                    )
                },
                "DFlash2 slot K relocate",
            )?;
            check_rc(
                // SAFETY: Same disjoint guarantee for `layer.v_buf`.
                unsafe {
                    ffi::warp34_memcpy_d2d_async(
                        v_dst as *mut _,
                        v_src as *const _,
                        pages_to_copy * v_stride,
                        t.stream.handle,
                    )
                },
                "DFlash2 slot V relocate",
            )?;
        }
        Ok(())
    }
    fn copy_page_range_d2d(
        &self,
        t: &Qwen3_5ModelRank,
        src_page_start: usize,
        dst_page_start: usize,
        pages_to_copy: usize,
    ) -> Result<()> {
        if src_page_start == dst_page_start || pages_to_copy == 0 {
            return Ok(());
        }
        let step = src_page_start.abs_diff(dst_page_start);
        // Stage small-step overlapping relocations through idle `t.scratch_arena` in two
        // bulk D2D copies per layer instead of thousands of tiny `cudaMemcpyAsync` calls.
        if step < pages_to_copy && pages_to_copy > step.saturating_mul(4) {
            let (scratch_ptr, scratch_bytes) = t.scratch_arena.remaining_workspace();
            let max_layer_bytes = self
                .kv
                .layers
                .iter()
                .map(|layer| {
                    let k = pages_to_copy * (layer.layout.k_page_stride_bytes as usize);
                    let v = pages_to_copy * (layer.layout.v_page_stride_bytes as usize);
                    k.max(v)
                })
                .max()
                .unwrap_or(0);
            if scratch_ptr != 0 && max_layer_bytes > 0 && max_layer_bytes <= scratch_bytes {
                t.device.make_current()?;
                let staged_move =
                    |buf_addr: u64, stride: usize, label: &'static str| -> Result<()> {
                        let bytes = pages_to_copy * stride;
                        let src = buf_addr + (src_page_start * stride) as u64;
                        let dst = buf_addr + (dst_page_start * stride) as u64;
                        check_rc(
                            // SAFETY: `scratch_ptr` has `scratch_bytes >= bytes` on `t.stream`
                            // and is disjoint from `self.kv` buffers.
                            unsafe {
                                ffi::warp34_memcpy_d2d_async(
                                    scratch_ptr as *mut _,
                                    src as *const _,
                                    bytes,
                                    t.stream.handle,
                                )
                            },
                            label,
                        )?;
                        check_rc(
                            // SAFETY: `dst` spans `bytes` inside the KV buffer and is disjoint from `scratch_ptr`.
                            unsafe {
                                ffi::warp34_memcpy_d2d_async(
                                    dst as *mut _,
                                    scratch_ptr as *const _,
                                    bytes,
                                    t.stream.handle,
                                )
                            },
                            label,
                        )
                    };
                for layer in &self.kv.layers {
                    staged_move(
                        layer.k_buf.addr(),
                        layer.layout.k_page_stride_bytes as usize,
                        "DFlash2 slot K staged relocate",
                    )?;
                    staged_move(
                        layer.v_buf.addr(),
                        layer.layout.v_page_stride_bytes as usize,
                        "DFlash2 slot V staged relocate",
                    )?;
                }
                return Ok(());
            }
        }
        if dst_page_start < src_page_start {
            let mut off = 0;
            while off < pages_to_copy {
                let chunk = step.min(pages_to_copy - off);
                self.copy_disjoint_page_range_d2d(
                    t,
                    src_page_start + off,
                    dst_page_start + off,
                    chunk,
                )?;
                off += chunk;
            }
        } else {
            let mut end = pages_to_copy;
            while end > 0 {
                let chunk = step.min(end);
                let off = end - chunk;
                self.copy_disjoint_page_range_d2d(
                    t,
                    src_page_start + off,
                    dst_page_start + off,
                    chunk,
                )?;
                end = off;
            }
        }
        Ok(())
    }
    /// Dynamically reconfigures the linear KV per-slot page partition across
    /// `new_slot_pages.len()` slots (supporting both uniform power-of-two and demand-sized
    /// asymmetric partitions) while relocating resident linear KV pages in-place on device
    /// in 2 conflict-free passes. `slot_sources[new_s]` optionally specifies the strictly
    /// increasing source slot index `old_s` whose KV state moves into `new_s` (defaulting to
    /// identity `new_s -> new_s` when `None`), allowing order-preserving compaction + resize
    /// in a single non-truncating pass.
    pub fn reconfigure_batch_slot_pages_from(
        &mut self,
        t: &Qwen3_5ModelRank,
        new_slot_pages: &[usize],
        slot_sources: Option<&[Option<usize>]>,
    ) -> Result<()> {
        if self.ring_pages_dev_buf.is_some() {
            return Ok(());
        }
        let max_slots = self.max_batch_slot_count().max(2);
        let new_slot_count = new_slot_pages.len();
        if !(2..=max_slots).contains(&new_slot_count) || !new_slot_count.is_power_of_two() {
            return Err(loader_err("invalid DFlash2 batch slot count"));
        }
        if let Some(srcs) = slot_sources
            && srcs.len() != new_slot_count
        {
            return Err(loader_err("invalid DFlash2 slot_sources length"));
        }
        let total_pages: usize = new_slot_pages.iter().sum();
        if total_pages > self.all_pages.len()
            || new_slot_pages
                .iter()
                .any(|&p| p * DFLASH2_KV_PAGE_BLOCK_TOKENS < self.cfg.block_size + 16)
        {
            return Err(loader_err(
                "insufficient DFlash2 KV pages for batched slots",
            ));
        }
        let mut new_offsets = [total_pages; MAX_DFLASH_BATCH_SLOTS + 1];
        let mut acc = 0usize;
        for (s, &p) in new_slot_pages.iter().enumerate() {
            new_offsets[s] = acc;
            acc += p;
        }
        let old_slot_count = self.active_batch_slots;
        let is_identity_sources = slot_sources.is_none_or(|srcs| {
            srcs.iter()
                .enumerate()
                .all(|(s, src)| *src == (s < old_slot_count).then_some(s))
        });
        if new_slot_count == old_slot_count
            && new_offsets == self.slot_page_offsets
            && is_identity_sources
        {
            return Ok(());
        }
        if !self.batch_mode {
            self.active_batch_slots = new_slot_count;
            self.slot_page_offsets = new_offsets;
            return Ok(());
        }
        self.slot_committed[self.active_slot] = self.committed;
        let old_offsets = self.slot_page_offsets;
        let old_committed = self.slot_committed;

        let mut sources = [None; MAX_DFLASH_BATCH_SLOTS];
        let mut prev_old: Option<usize> = None;
        for s in 0..new_slot_count {
            let src = match slot_sources {
                Some(srcs) => srcs[s],
                None => (s < old_slot_count).then_some(s),
            };
            if let Some(old_s) = src {
                if old_s >= old_slot_count {
                    return Err(loader_err("DFlash2 slot_sources index out of range"));
                }
                if prev_old.is_some_and(|p| old_s <= p) {
                    return Err(loader_err(
                        "DFlash2 slot_sources must be strictly increasing",
                    ));
                }
                prev_old = Some(old_s);
            }
            sources[s] = src;
        }

        let mut new_committed = [0usize; MAX_DFLASH_BATCH_SLOTS];
        for (s, &new_pages) in new_slot_pages.iter().enumerate() {
            if let Some(old_s) = sources[s] {
                let max_toks =
                    (new_pages * DFLASH2_KV_PAGE_BLOCK_TOKENS).saturating_sub(self.cfg.block_size);
                new_committed[s] = old_committed[old_s].min(max_toks);
            }
        }
        // Pass 1: left-movers (`new_start < old_start`) in ascending slot order.
        for s in 0..new_slot_count {
            let Some(old_s) = sources[s] else {
                continue;
            };
            let old_start = old_offsets[old_s];
            let new_start = new_offsets[s];
            if new_start < old_start {
                let old_pages = old_offsets[old_s + 1] - old_start;
                let new_pages = new_offsets[s + 1] - new_start;
                let pages = new_committed[s]
                    .div_ceil(DFLASH2_KV_PAGE_BLOCK_TOKENS)
                    .min(old_pages)
                    .min(new_pages);
                self.copy_page_range_d2d(t, old_start, new_start, pages)?;
            }
        }
        // Pass 2: right-movers (`new_start > old_start`) in descending slot order.
        for s in (0..new_slot_count).rev() {
            let Some(old_s) = sources[s] else {
                continue;
            };
            let old_start = old_offsets[old_s];
            let new_start = new_offsets[s];
            if new_start > old_start {
                let old_pages = old_offsets[old_s + 1] - old_start;
                let new_pages = new_offsets[s + 1] - new_start;
                let pages = new_committed[s]
                    .div_ceil(DFLASH2_KV_PAGE_BLOCK_TOKENS)
                    .min(old_pages)
                    .min(new_pages);
                self.copy_page_range_d2d(t, old_start, new_start, pages)?;
            }
        }
        // Pass 3: relocate fixed-width ring `sliding_kv` slots when slot indices shifted.
        if let Some(ref skv) = self.sliding_kv {
            let s_phys_per_slot = self.sliding_all_pages.len() / self.ring_slot_count;
            let copy_sliding = |src_slot: usize, dst_slot: usize, tokens: usize| -> Result<()> {
                let s_pages = tokens
                    .div_ceil(DFLASH2_KV_PAGE_BLOCK_TOKENS)
                    .min(s_phys_per_slot);
                if src_slot == dst_slot || s_pages == 0 {
                    return Ok(());
                }
                t.device.make_current()?;
                for layer in &skv.layers {
                    let k_stride = layer.layout.k_page_stride_bytes as usize;
                    let v_stride = layer.layout.v_page_stride_bytes as usize;
                    let k_src = layer.k_buf.addr() + (src_slot * s_phys_per_slot * k_stride) as u64;
                    let k_dst = layer.k_buf.addr() + (dst_slot * s_phys_per_slot * k_stride) as u64;
                    let v_src = layer.v_buf.addr() + (src_slot * s_phys_per_slot * v_stride) as u64;
                    let v_dst = layer.v_buf.addr() + (dst_slot * s_phys_per_slot * v_stride) as u64;
                    check_rc(
                        // SAFETY: Each sliding ring slot owns a disjoint `s_phys_per_slot * stride` span.
                        unsafe {
                            ffi::warp34_memcpy_d2d_async(
                                k_dst as *mut _,
                                k_src as *const _,
                                s_pages * k_stride,
                                t.stream.handle,
                            )
                        },
                        "DFlash2 sliding K relocate",
                    )?;
                    check_rc(
                        // SAFETY: Same disjoint guarantee for `v_buf`.
                        unsafe {
                            ffi::warp34_memcpy_d2d_async(
                                v_dst as *mut _,
                                v_src as *const _,
                                s_pages * v_stride,
                                t.stream.handle,
                            )
                        },
                        "DFlash2 sliding V relocate",
                    )?;
                }
                Ok(())
            };
            for s in 0..new_slot_count {
                if let Some(old_s) = sources[s]
                    && s < old_s
                {
                    copy_sliding(old_s, s, new_committed[s])?;
                }
            }
            for s in (0..new_slot_count).rev() {
                if let Some(old_s) = sources[s]
                    && s > old_s
                {
                    copy_sliding(old_s, s, new_committed[s])?;
                }
            }
        }
        self.slot_committed = new_committed;
        self.graph_io.forward_graph = None;
        self.graph_io.select_greedy_graphs = std::array::from_fn(|_| None);
        if let Some(bio) = &mut self.batch_io {
            bio.graphs = std::array::from_fn(|_| None);
        }
        self.active_batch_slots = new_slot_count;
        self.slot_page_offsets = new_offsets;
        self.active_slot = self.active_slot.min(new_slot_count - 1);
        self.committed = self.slot_committed[self.active_slot];
        self.proposal_anchor = None;
        self.bind_slot_pages(self.active_slot);
        Ok(())
    }
    pub fn reconfigure_batch_slot_pages(
        &mut self,
        t: &Qwen3_5ModelRank,
        new_slot_pages: &[usize],
    ) -> Result<()> {
        self.reconfigure_batch_slot_pages_from(t, new_slot_pages, None)
    }
    pub fn is_batch_mode(&self) -> bool {
        self.batch_mode
    }
    pub fn ring_phys_pages_per_slot(&self) -> Option<usize> {
        self.ring_pages_dev_buf.as_ref().map(|_| {
            if self.batch_mode {
                self.all_pages.len() / self.ring_slot_count
            } else {
                self.all_pages.len()
            }
        })
    }
    #[inline]
    fn active_max_blocks(&self) -> usize {
        if self.ring_pages_dev_buf.is_some() || !self.batch_mode {
            self.rope_rows.div_ceil(DFLASH2_KV_PAGE_BLOCK_TOKENS)
        } else {
            self.slot_page_count(self.active_slot)
        }
    }
    #[inline]
    fn active_sliding_max_blocks(&self) -> usize {
        if self.sliding_ring_pages_dev_buf.is_some() {
            self.rope_rows.div_ceil(DFLASH2_KV_PAGE_BLOCK_TOKENS)
        } else {
            0
        }
    }
    #[inline]
    fn active_phys_page(&self, logical_page: usize) -> i32 {
        if self.batch_mode {
            if self.ring_pages_dev_buf.is_some() {
                let phys_per_slot = self.all_pages.len() / self.ring_slot_count;
                let base = self.active_slot * phys_per_slot;
                self.all_pages[base + (logical_page % phys_per_slot)]
            } else {
                let start = self.slot_page_start(self.active_slot);
                self.all_pages[start + logical_page]
            }
        } else {
            self.all_pages[logical_page % self.all_pages.len()]
        }
    }
    #[inline]
    fn active_sliding_phys_page(&self, logical_page: usize) -> i32 {
        let s_phys_per_slot = self.sliding_all_pages.len() / self.ring_slot_count;
        let base = if self.batch_mode {
            self.active_slot * s_phys_per_slot
        } else {
            0
        };
        self.sliding_all_pages[base + (logical_page % s_phys_per_slot)]
    }
    fn bind_slot_pages(&mut self, slot: usize) {
        let logical_pages = self.rope_rows.div_ceil(DFLASH2_KV_PAGE_BLOCK_TOKENS);
        if let Some(ref ring_buf) = self.ring_pages_dev_buf {
            self.pages_dev = ring_buf.addr() + (slot * logical_pages * 4) as u64;
            self.capacity = self.total_capacity;
        } else {
            let start = self.slot_page_start(slot);
            let slot_pages = self.slot_page_count(slot);
            self.pages_dev = self.all_pages_dev + (start * 4) as u64;
            self.capacity = (slot_pages * 16).saturating_sub(self.cfg.block_size);
        }
        if let Some(ref s_ring_buf) = self.sliding_ring_pages_dev_buf {
            self.sliding_pages_dev = s_ring_buf.addr() + (slot * logical_pages * 4) as u64;
        }
    }
    pub fn set_batch_mode(&mut self, batch_mode: bool) -> Result<()> {
        if batch_mode && self.batch_slot_capacity() < 32 {
            return Err(loader_err("insufficient DFlash KV pages for batched slots"));
        }
        if self.batch_mode != batch_mode {
            self.graph_io.forward_graph = None;
            self.graph_io.select_greedy_graphs = std::array::from_fn(|_| None);
            if let Some(bio) = &mut self.batch_io {
                bio.graphs = std::array::from_fn(|_| None);
            }
            self.batch_mode = batch_mode;
        }
        self.slot_committed = [0; MAX_DFLASH_BATCH_SLOTS];
        self.active_slot = 0;
        self.committed = 0;
        self.proposal_anchor = None;
        if batch_mode {
            self.bind_slot_pages(0);
        } else {
            self.pages_dev = self.all_pages_dev;
            self.capacity = self.total_capacity;
            if let Some(ref s_ring_buf) = self.sliding_ring_pages_dev_buf {
                self.sliding_pages_dev = s_ring_buf.addr();
            }
        }
        Ok(())
    }
    pub fn promote_single_to_batch_slot0(&mut self) -> Result<()> {
        let slot_cap = self.slot_capacity(0);
        if slot_cap < 32 || self.committed > slot_cap {
            return Err(loader_err(
                "single-slot DFlash state exceeds batch slot 0 capacity",
            ));
        }
        if self.ring_pages_dev_buf.is_some() {
            let phys_per_slot = self.all_pages.len() / self.ring_slot_count;
            if self.committed > phys_per_slot * 16 {
                return Err(loader_err(
                    "single-slot DFlash state exceeds slot 0 physical ring span",
                ));
            }
        }
        if !self.batch_mode {
            self.graph_io.forward_graph = None;
            self.graph_io.select_greedy_graphs = std::array::from_fn(|_| None);
            if let Some(bio) = &mut self.batch_io {
                bio.graphs = std::array::from_fn(|_| None);
            }
            self.batch_mode = true;
        }
        self.slot_committed = [0; MAX_DFLASH_BATCH_SLOTS];
        self.slot_committed[0] = self.committed;
        self.active_slot = 0;
        self.proposal_anchor = None;
        self.bind_slot_pages(0);
        Ok(())
    }
    pub fn select_batch_slot(&mut self, slot: usize) -> Result<()> {
        let slot_count = self.batch_slot_count();
        if !self.batch_mode || slot >= slot_count {
            return Err(loader_err("invalid DFlash batch slot"));
        }
        if slot == self.active_slot {
            return Ok(());
        }
        self.slot_committed[self.active_slot] = self.committed;
        self.active_slot = slot;
        self.committed = self.slot_committed[slot];
        self.proposal_anchor = None;
        self.graph_io.forward_graph = None;
        self.bind_slot_pages(slot);
        Ok(())
    }
    pub fn truncate(&mut self, len: usize) -> Result<()> {
        if len > self.committed {
            return Err(loader_err("DFlash truncate grows context"));
        }
        self.committed = len;
        self.slot_committed[self.active_slot] = len;
        self.proposal_anchor = None;
        Ok(())
    }
    pub fn copy_kv_from_slot(
        &mut self,
        t: &Qwen3_5ModelRank,
        src_slot: usize,
        dst_slot: usize,
        tokens: usize,
    ) -> Result<()> {
        let slot_count = self.batch_slot_count();
        if src_slot >= slot_count || dst_slot >= slot_count {
            return Err(loader_err("DFlash2 copy_kv_from_slot slot out of range"));
        }
        if self.ring_pages_dev_buf.is_none() && tokens > self.slot_capacity(dst_slot) {
            return Err(loader_err(
                "DFlash2 copy_kv_from_slot exceeds destination slot capacity",
            ));
        }
        let (src_start, dst_start, max_pages) = if self.ring_pages_dev_buf.is_some() {
            let phys_per_slot = self.all_pages.len() / self.ring_slot_count;
            (
                src_slot * phys_per_slot,
                dst_slot * phys_per_slot,
                phys_per_slot,
            )
        } else {
            (
                self.slot_page_start(src_slot),
                self.slot_page_start(dst_slot),
                self.slot_page_count(src_slot)
                    .min(self.slot_page_count(dst_slot)),
            )
        };
        let pages_to_copy = tokens.div_ceil(DFLASH2_KV_PAGE_BLOCK_TOKENS).min(max_pages);
        if src_slot != dst_slot && pages_to_copy > 0 {
            self.copy_disjoint_page_range_d2d(t, src_start, dst_start, pages_to_copy)?;
            if let Some(ref skv) = self.sliding_kv {
                let s_phys_per_slot = self.sliding_all_pages.len() / self.ring_slot_count;
                let s_pages_to_copy = tokens
                    .div_ceil(DFLASH2_KV_PAGE_BLOCK_TOKENS)
                    .min(s_phys_per_slot);
                for layer in &skv.layers {
                    let k_stride = layer.layout.k_page_stride_bytes as usize;
                    let v_stride = layer.layout.v_page_stride_bytes as usize;
                    let k_src = layer.k_buf.addr() + (src_slot * s_phys_per_slot * k_stride) as u64;
                    let k_dst = layer.k_buf.addr() + (dst_slot * s_phys_per_slot * k_stride) as u64;
                    let v_src = layer.v_buf.addr() + (src_slot * s_phys_per_slot * v_stride) as u64;
                    let v_dst = layer.v_buf.addr() + (dst_slot * s_phys_per_slot * v_stride) as u64;
                    check_rc(
                        // SAFETY: Each slot owns a disjoint `s_phys_per_slot * stride` region inside `k_buf`.
                        unsafe {
                            ffi::warp34_memcpy_d2d_async(
                                k_dst as *mut _,
                                k_src as *const _,
                                s_pages_to_copy * k_stride,
                                t.stream.handle,
                            )
                        },
                        "DFlash2 sliding slot K copy",
                    )?;
                    check_rc(
                        // SAFETY: Each slot owns a disjoint `s_phys_per_slot * stride` region inside `v_buf`.
                        unsafe {
                            ffi::warp34_memcpy_d2d_async(
                                v_dst as *mut _,
                                v_src as *const _,
                                s_pages_to_copy * v_stride,
                                t.stream.handle,
                            )
                        },
                        "DFlash2 sliding slot V copy",
                    )?;
                }
            }
        }
        self.slot_committed[dst_slot] = tokens;
        if self.active_slot == dst_slot {
            self.committed = tokens;
            self.proposal_anchor = None;
        }
        Ok(())
    }
    fn validate_target(&self, t: &Qwen3_5ModelRank) -> Result<()> {
        if self.target_embedding != t.embed_tokens_ptr
            || self.rank != t.rank
            || self.tp != t.tp_size
        {
            return Err(loader_err("DFlash target rank mismatch"));
        }
        t.device.make_current()
    }
    fn metadata(
        &mut self,
        t: &Qwen3_5ModelRank,
        rows: usize,
    ) -> Result<(Warp34AttentionBatch, u64, *const i32)> {
        let before = self.committed;
        let after = before + rows;
        let mut meta = Vec::with_capacity(3 * rows + 4);
        meta.extend((before..after).map(|v| v as i32));
        meta.extend((before..after).map(|p| self.active_phys_page(p / 16) * 16 + (p % 16) as i32));
        if self.sliding_kv.is_some() {
            meta.extend(
                (before..after)
                    .map(|p| self.active_sliding_phys_page(p / 16) * 16 + (p % 16) as i32),
            );
        } else {
            meta.resize(meta.len() + rows, 0i32);
        }
        meta.extend_from_slice(&[0i32, rows as i32, before as i32, after as i32]);
        let base = self.scratch.upload_slice(&meta, &t.stream)?;
        let pos = base;
        let slots = base + (rows * 4) as u64;
        let sliding_slots = slots + (rows * 4) as u64;
        let q_start = sliding_slots + (rows * 4) as u64;
        let ctx_before = q_start + 8;
        let seq_after = ctx_before + 4;
        let batch = Warp34AttentionBatch {
            query_start_loc: q_start as *const i32,
            context_lens_before: ctx_before as *const i32,
            seq_lens_after: seq_after as *const i32,
            block_tables: self.pages_dev as *const i32,
            write_slot_mapping: slots as *const i32,
            valid_token_mask: core::ptr::null(),
            valid_req_mask: core::ptr::null(),
            num_reqs: 1,
            total_tokens: rows as i32,
            max_blocks_per_req: self.active_max_blocks() as i32,
            max_q_len: rows as i32,
            max_seq_len: (self.capacity + self.cfg.block_size) as i32,
            sliding_window: 0,
            mask_mode: ffi::WARP34_ATTN_MASK_NONCAUSAL_WINDOW,
            sm_scale: 1.0 / (self.cfg.model.head_dim as f32).sqrt(),
            reserved: 0,
        };
        Ok((batch, pos, sliding_slots as *const i32))
    }
    fn norm(
        &self,
        t: &Qwen3_5ModelRank,
        x: u64,
        residual: u64,
        w: u64,
        y: u64,
        rows: usize,
    ) -> Result<()> {
        check_rc(
            // SAFETY: device pointers x, residual, w, and y are valid allocations for rows * hidden_size BF16 elements on t.stream.
            unsafe {
                ffi::warp34_rms_norm_bf16(
                    &t.stream.exec(0, 0),
                    x as *const c_void,
                    residual as *mut c_void,
                    w as *const c_void,
                    y as *mut c_void,
                    rows as i32,
                    self.cfg.model.hidden_size as i32,
                    self.cfg.model.rms_norm_eps,
                )
            },
            "DFlash norm",
        )
    }
    #[allow(clippy::too_many_arguments)]
    fn rope_kv_write(
        &self,
        t: &Qwen3_5ModelRank,
        qkv: u64,
        q_out: u64,
        pos: u64,
        qheads: usize,
        layer: &Layer,
        kv_layout: &ffi::Warp34KvLayerLayout,
        write_slot_mapping: *const i32,
        rows: usize,
    ) -> Result<()> {
        check_rc(
            // SAFETY: device pointers and write_slot_mapping are valid allocations for rows BF16 QKV entries according to kv_layout.
            unsafe {
                if self.rope_uses_inv_freq {
                    ffi::warp34_dflash_qk_norm_rope_kv_write_bf16_inv_freq(
                        &t.stream.exec(0, 0),
                        qkv as *mut c_void,
                        q_out as *mut c_void,
                        pos as *const i32,
                        layer.q_norm as *const c_void,
                        layer.k_norm as *const c_void,
                        self.rope as *const f32,
                        kv_layout,
                        write_slot_mapping,
                        rows as i32,
                        qheads as i32,
                        (self.cfg.model.num_key_value_heads / self.tp) as i32,
                        self.cfg.model.head_dim as i32,
                        self.cfg.model.rms_norm_eps,
                    )
                } else {
                    ffi::warp34_dflash_qk_norm_rope_kv_write_bf16_f32_table(
                        &t.stream.exec(0, 0),
                        qkv as *mut c_void,
                        q_out as *mut c_void,
                        pos as *const i32,
                        layer.q_norm as *const c_void,
                        layer.k_norm as *const c_void,
                        self.rope as *const c_void,
                        kv_layout,
                        write_slot_mapping,
                        rows as i32,
                        qheads as i32,
                        (self.cfg.model.num_key_value_heads / self.tp) as i32,
                        self.cfg.model.head_dim as i32,
                        self.rope_rows as i32,
                        self.cfg.model.rms_norm_eps,
                    )
                }
            },
            "DFlash QK norm/RoPE + KV write",
        )
    }
    /// Device address of the projected `[rows, H]` BF16 context (`rms_norm(fc(tap_aux))`)
    /// computed by the most recent [`Self::ingest_no_sync`] or [`Self::project_taps_to_ctx_no_sync`].
    /// Valid in `self.scratch` until the next scratch-resetting operation on `t.stream`.
    #[inline]
    pub fn last_ctx_ptr(&self) -> u64 {
        self.last_ctx_ptr
    }

    /// Projects `[rows, 5*H]` BF16 target taps into `[rows, H]` BF16 `ctx = rms_norm(fc(tap_aux))`
    /// on `t.stream` without mutating KV or `committed` state. Returns the device address of `ctx`.
    pub fn project_taps_to_ctx_no_sync(
        &mut self,
        t: &Qwen3_5ModelRank,
        tap_bf16: u64,
        rows: usize,
    ) -> Result<u64> {
        self.validate_target(t)?;
        if rows == 0 {
            self.last_ctx_ptr = 0;
            return Ok(0);
        }
        let h = self.cfg.model.hidden_size;
        if rows > self.max_rows
            || tap_bf16 == 0
            || !tap_bf16.is_multiple_of(2)
            || tap_bf16
                .checked_add((rows * self.cfg.feature_count() * h * 2) as u64)
                .is_none()
        {
            return Err(loader_err("invalid DFlash tap projection"));
        }
        self.scratch.reset();
        let projected = self.scratch.alloc_aligned(rows * h * 2)?;
        let ctx = self.scratch.alloc_aligned(rows * h * 2)?;
        let had_scratch = self
            .scratch
            .alloc_aligned(rows * h * self.cfg.feature_count() * 2)?;
        self.fc.run(t, tap_bf16, projected, rows, had_scratch)?;
        self.norm(t, projected, 0, self.hidden_norm, ctx, rows)?;
        self.last_ctx_ptr = ctx;
        Ok(ctx)
    }

    /// `ctx_bf16` is a live device span `[rows, H]` of pre-projected BF16 context
    /// (`rms_norm(fc(tap_aux))`). Enqueues KV ingestion on `t.stream` without re-running `fc`/`norm`.
    /// When `skip_sliding_layers` is true, layers with `layer_windows[l] > 0` are skipped (safe
    /// during long-prefix memo replay for chunks strictly older than the sliding window).
    pub fn ingest_ctx_no_sync_layer_filter(
        &mut self,
        t: &Qwen3_5ModelRank,
        ctx_bf16: u64,
        rows: usize,
        skip_sliding_layers: bool,
        skip_full_layers: bool,
    ) -> Result<()> {
        self.validate_target(t)?;
        if rows == 0 {
            return Ok(());
        }
        let h = self.cfg.model.hidden_size;
        if rows > self.max_rows
            || self.committed.saturating_add(rows) > self.capacity
            || ctx_bf16 == 0
            || !ctx_bf16.is_multiple_of(2)
            || ctx_bf16.checked_add((rows * h * 2) as u64).is_none()
        {
            return Err(loader_err("invalid DFlash projected ctx ingest"));
        }
        self.proposal_anchor = None;
        self.scratch.reset();
        let kv = self.cfg.model.num_key_value_heads * self.cfg.model.head_dim / self.tp;
        let had_scratch = self.scratch.alloc_aligned(rows * h * 2)?;
        let packed = self.scratch.alloc_aligned(rows * 2 * kv * 2)?;
        let (batch, pos, sliding_slots) = self.metadata(t, rows)?;
        for (l, layer) in self.layers.iter().enumerate() {
            let is_sliding = self.cfg.layer_windows[l] > 0;
            if (skip_sliding_layers && is_sliding) || (skip_full_layers && !is_sliding) {
                continue;
            }
            let write_slots = if self.layer_uses_sliding_pool(l) {
                sliding_slots
            } else {
                batch.write_slot_mapping
            };
            layer.kv.run(t, ctx_bf16, packed, rows, had_scratch)?;
            self.rope_kv_write(
                t,
                packed,
                0,
                pos,
                0,
                layer,
                self.layer_kv_layout(l),
                write_slots,
                rows,
            )?;
        }
        self.committed += rows;
        self.slot_committed[self.active_slot] = self.committed;
        self.last_ctx_ptr = ctx_bf16;
        Ok(())
    }

    pub fn ingest_ctx_no_sync_filtered(
        &mut self,
        t: &Qwen3_5ModelRank,
        ctx_bf16: u64,
        rows: usize,
        skip_sliding_layers: bool,
    ) -> Result<()> {
        self.ingest_ctx_no_sync_layer_filter(t, ctx_bf16, rows, skip_sliding_layers, false)
    }

    /// `ctx_bf16` is a live device span `[rows, H]` of pre-projected BF16 context
    /// (`rms_norm(fc(tap_aux))`). Enqueues KV ingestion on `t.stream` without re-running `fc`/`norm`.
    pub fn ingest_ctx_no_sync(
        &mut self,
        t: &Qwen3_5ModelRank,
        ctx_bf16: u64,
        rows: usize,
    ) -> Result<()> {
        self.ingest_ctx_no_sync_filtered(t, ctx_bf16, rows, false)
    }

    /// Synchronous wrapper around [`Self::ingest_ctx_no_sync`] for memo replay.
    pub fn ingest_ctx(&mut self, t: &Qwen3_5ModelRank, ctx_bf16: u64, rows: usize) -> Result<()> {
        if rows == 0 {
            self.validate_target(t)?;
            return Ok(());
        }
        self.ingest_ctx_no_sync(t, ctx_bf16, rows)?;
        t.stream.synchronize()
    }

    /// `tap_bf16` is a live device span [rows, 5*H] of committed target taps in BF16.
    /// No unverified rows may be passed here. Enqueues context KV ingestion on `t.stream`
    /// without synchronizing the host thread so a subsequent `forward` on the same stream
    /// can pipeline back-to-back.
    pub fn ingest_no_sync(
        &mut self,
        t: &Qwen3_5ModelRank,
        tap_bf16: u64,
        rows: usize,
    ) -> Result<()> {
        self.validate_target(t)?;
        if rows == 0 {
            return Ok(());
        }
        if rows > self.max_rows
            || self.committed.saturating_add(rows) > self.capacity
            || tap_bf16 == 0
            || !tap_bf16.is_multiple_of(2)
            || tap_bf16
                .checked_add(
                    (rows * self.cfg.feature_count() * self.cfg.model.hidden_size * 2) as u64,
                )
                .is_none()
        {
            return Err(loader_err("invalid DFlash ingest"));
        }
        self.proposal_anchor = None;
        self.scratch.reset();
        let h = self.cfg.model.hidden_size;
        let kv = self.cfg.model.num_key_value_heads * self.cfg.model.head_dim / self.tp;
        let projected = self.scratch.alloc_aligned(rows * h * 2)?;
        let ctx = self.scratch.alloc_aligned(rows * h * 2)?;
        let had_scratch = self
            .scratch
            .alloc_aligned(rows * h * self.cfg.feature_count() * 2)?;
        let packed = self.scratch.alloc_aligned(rows * 2 * kv * 2)?;
        let (batch, pos, sliding_slots) = self.metadata(t, rows)?;
        self.fc.run(t, tap_bf16, projected, rows, had_scratch)?;
        self.norm(t, projected, 0, self.hidden_norm, ctx, rows)?;
        self.last_ctx_ptr = ctx;
        for (l, layer) in self.layers.iter().enumerate() {
            let write_slots = if self.layer_uses_sliding_pool(l) {
                sliding_slots
            } else {
                batch.write_slot_mapping
            };
            layer.kv.run(t, ctx, packed, rows, had_scratch)?;
            self.rope_kv_write(
                t,
                packed,
                0,
                pos,
                0,
                layer,
                self.layer_kv_layout(l),
                write_slots,
                rows,
            )?;
        }
        self.committed += rows;
        self.slot_committed[self.active_slot] = self.committed;
        Ok(())
    }

    /// Batched multi-slot tap ingestion: concatenates `items` (`(slot, tap_bf16, rows)`)
    /// into a single `fc` + `hidden_norm` + per-layer `kv` GEMM and writes each slot's rows
    /// directly into its own physical KV ring pages. Returns the base device pointer of the
    /// concatenated projected `ctx` (`[total_rows, H]` BF16) along with each item's row offset
    /// in `ctx`, or `Ok(None)` when `total_rows` exceeds scratch capacity (`128` rows) so the
    /// caller can fall back to per-slot `ingest_no_sync`.
    pub fn ingest_batched_no_sync(
        &mut self,
        t: &Qwen3_5ModelRank,
        items: &[(usize, u64, usize)],
    ) -> Result<Option<(u64, Vec<usize>)>> {
        self.validate_target(t)?;
        let total_rows: usize = items.iter().map(|&(_, _, r)| r).sum();
        if total_rows == 0 {
            return Ok(Some((0, vec![0; items.len()])));
        }
        // `dflash_scratch_bytes` is sized for 256 rows of `(feature_count + 2) * H`;
        // `tap_concat` + `had_scratch` uses `2 * feature_count * H`, so `<= 128` rows
        // always fits comfortably in `self.scratch`.
        if total_rows > 128.min(self.max_rows) {
            return Ok(None);
        }
        let h = self.cfg.model.hidden_size;
        let feat_elems = self.cfg.feature_count() * h;
        let feat_bytes = feat_elems * 2;
        let kv = self.cfg.model.num_key_value_heads * self.cfg.model.head_dim / self.tp;

        // Validate every slot before mutating any state.
        let prev_slot = self.active_slot;
        let mut slot_offsets = Vec::with_capacity(items.len());
        let mut pos_host = Vec::with_capacity(total_rows);
        let mut write_slots_host = Vec::with_capacity(total_rows);
        let mut sliding_slots_host = Vec::with_capacity(total_rows);
        let mut row_cursor = 0usize;
        for &(slot, tap_bf16, rows) in items {
            slot_offsets.push(row_cursor);
            if rows == 0 {
                continue;
            }
            if slot >= self.active_batch_slots
                || tap_bf16 == 0
                || !tap_bf16.is_multiple_of(2)
                || tap_bf16.checked_add((rows * feat_bytes) as u64).is_none()
            {
                self.select_batch_slot(prev_slot)?;
                return Err(loader_err("invalid batched DFlash ingest"));
            }
            self.select_batch_slot(slot)?;
            let before = self.committed;
            let after = before
                .checked_add(rows)
                .ok_or_else(|| loader_err("DFlash batched ingest committed overflow"))?;
            if after > self.capacity {
                self.select_batch_slot(prev_slot)?;
                return Err(loader_err("DFlash batched ingest exceeds slot capacity"));
            }
            for p in before..after {
                pos_host.push(p as i32);
                write_slots_host.push(self.active_phys_page(p / 16) * 16 + (p % 16) as i32);
                if self.sliding_kv.is_some() {
                    sliding_slots_host
                        .push(self.active_sliding_phys_page(p / 16) * 16 + (p % 16) as i32);
                } else {
                    sliding_slots_host.push(0);
                }
            }
            row_cursor += rows;
        }
        self.select_batch_slot(prev_slot)?;

        self.proposal_anchor = None;
        self.scratch.reset();
        let tap_concat = self.scratch.alloc_aligned(total_rows * feat_bytes)?;
        let projected = self.scratch.alloc_aligned(total_rows * h * 2)?;
        let ctx = self.scratch.alloc_aligned(total_rows * h * 2)?;
        let had_scratch = self.scratch.alloc_aligned(total_rows * feat_bytes)?;
        let packed = self.scratch.alloc_aligned(total_rows * 2 * kv * 2)?;
        let mut meta = Vec::with_capacity(3 * total_rows);
        meta.extend_from_slice(&pos_host);
        meta.extend_from_slice(&write_slots_host);
        meta.extend_from_slice(&sliding_slots_host);
        let meta_base = self.scratch.upload_slice(&meta, &t.stream)?;
        let pos_ptr = meta_base;
        let slots_ptr = (meta_base + (total_rows * 4) as u64) as *const i32;
        let sliding_ptr = (meta_base + (2 * total_rows * 4) as u64) as *const i32;

        for (&(_, tap_bf16, rows), &row_off) in items.iter().zip(&slot_offsets) {
            if rows == 0 {
                continue;
            }
            let dst = tap_concat + (row_off * feat_bytes) as u64;
            check_rc(
                // SAFETY: tap_bf16 and dst hold `rows * feat_bytes` valid BF16 bytes on t.stream.
                unsafe {
                    ffi::warp34_memcpy_d2d_async(
                        dst as *mut c_void,
                        tap_bf16 as *const c_void,
                        rows * feat_bytes,
                        t.stream.handle,
                    )
                },
                "DFlash batched ingest tap gather",
            )?;
        }

        self.fc
            .run(t, tap_concat, projected, total_rows, had_scratch)?;
        self.norm(t, projected, 0, self.hidden_norm, ctx, total_rows)?;
        self.last_ctx_ptr = ctx;
        for (l, layer) in self.layers.iter().enumerate() {
            let write_slots = if self.layer_uses_sliding_pool(l) {
                sliding_ptr
            } else {
                slots_ptr
            };
            layer.kv.run(t, ctx, packed, total_rows, had_scratch)?;
            self.rope_kv_write(
                t,
                packed,
                0,
                pos_ptr,
                0,
                layer,
                self.layer_kv_layout(l),
                write_slots,
                total_rows,
            )?;
        }

        for &(slot, _, rows) in items {
            if rows == 0 {
                continue;
            }
            self.slot_committed[slot] += rows;
        }
        self.committed = self.slot_committed[self.active_slot];
        Ok(Some((ctx, slot_offsets)))
    }

    /// Synchronous wrapper around [`Self::ingest_no_sync`] for single-stream callers.
    /// `tap_bf16` is a live device span [rows, 5*H] of committed target taps in BF16.
    /// No unverified rows may be passed here. This advances committed context.
    pub fn ingest(&mut self, t: &Qwen3_5ModelRank, tap_bf16: u64, rows: usize) -> Result<()> {
        if rows == 0 {
            self.validate_target(t)?;
            return Ok(());
        }
        self.ingest_no_sync(t, tap_bf16, rows)?;
        t.stream.synchronize()
    }
    #[allow(clippy::too_many_arguments)]
    fn conv_rows(
        &self,
        t: &Qwen3_5ModelRank,
        c: &Conv,
        x: u64,
        coeff: u64,
        y: u64,
        rows: usize,
        side: i32,
        had_scratch: u64,
    ) -> Result<()> {
        if side == 0 {
            c.projection.run(t, x, coeff, rows, had_scratch)?;
        }
        check_rc(
            // SAFETY: device pointers x, coeff, c.base, and y are valid allocations for rows * hidden_size BF16 elements.
            unsafe {
                ffi::warp34_dflash_conv_bf16(
                    &t.stream.exec(0, 0),
                    x as *const c_void,
                    coeff as *const c_void,
                    c.base as *const c_void,
                    y as *mut c_void,
                    rows as i32,
                    self.cfg.model.hidden_size as i32,
                    self.cfg.block_size as i32,
                    self.cfg.group as i32,
                    self.cfg.taps as i32,
                    side,
                )
            },
            "DFlash grouped conv",
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn conv(
        &self,
        t: &Qwen3_5ModelRank,
        c: &Conv,
        x: u64,
        coeff: u64,
        y: u64,
        side: i32,
        had_scratch: u64,
    ) -> Result<()> {
        self.conv_rows(t, c, x, coeff, y, self.cfg.block_size, side, had_scratch)
    }
    fn fixed_forward_sliding_slots_ptr(&self) -> *const i32 {
        let m = self.cfg.block_size;
        (self.graph_io.meta_dev.addr() + (3 * m * 4) as u64) as *const i32
    }
    fn fixed_forward_batch_ptrs(&self) -> (Warp34AttentionBatch, u64, u64) {
        let m = self.cfg.block_size;
        let base = self.graph_io.meta_dev.addr();
        let ids_ptr = base;
        let pos_ptr = ids_ptr + (m * 4) as u64;
        let slots_ptr = pos_ptr + (m * 4) as u64;
        let sliding_slots_ptr = slots_ptr + (m * 4) as u64;
        let q_start_ptr = sliding_slots_ptr + (m * 4) as u64;
        let ctx_before_ptr = q_start_ptr + 8;
        let seq_after_ptr = ctx_before_ptr + 4;
        let batch = Warp34AttentionBatch {
            query_start_loc: q_start_ptr as *const i32,
            context_lens_before: ctx_before_ptr as *const i32,
            seq_lens_after: seq_after_ptr as *const i32,
            block_tables: self.pages_dev as *const i32,
            write_slot_mapping: slots_ptr as *const i32,
            valid_token_mask: core::ptr::null(),
            valid_req_mask: core::ptr::null(),
            num_reqs: 1,
            total_tokens: m as i32,
            max_blocks_per_req: self.active_max_blocks() as i32,
            max_q_len: m as i32,
            max_seq_len: (self.capacity + self.cfg.block_size) as i32,
            sliding_window: 0,
            mask_mode: ffi::WARP34_ATTN_MASK_NONCAUSAL_WINDOW,
            sm_scale: 1.0 / (self.cfg.model.head_dim as f32).sqrt(),
            reserved: 0,
        };
        (batch, ids_ptr, pos_ptr)
    }

    fn upload_forward_meta(&self, t: &Qwen3_5ModelRank, anchor: i32) -> Result<()> {
        let m = self.cfg.block_size;
        let before = self.committed;
        let after = before + m;
        if before > self.capacity || after > self.capacity + m {
            return Err(loader_err("DFlash KV capacity exceeded"));
        }
        let mut meta = Vec::with_capacity(4 * m + 4);
        meta.push(anchor);
        meta.resize(m, self.cfg.mask_token);
        meta.extend((before..after).map(|v| v as i32));
        meta.extend((before..after).map(|p| self.active_phys_page(p / 16) * 16 + (p % 16) as i32));
        if self.sliding_kv.is_some() {
            meta.extend(
                (before..after)
                    .map(|p| self.active_sliding_phys_page(p / 16) * 16 + (p % 16) as i32),
            );
        } else {
            meta.resize(meta.len() + m, 0i32);
        }
        meta.extend_from_slice(&[0i32, m as i32, before as i32, after as i32]);
        self.graph_io.meta_dev.copy_from_host(&meta, &t.stream)
    }

    fn enqueue_forward_device_topk(
        &mut self,
        t: &Qwen3_5ModelRank,
        batch: &Warp34AttentionBatch,
        ids_ptr: u64,
        pos_ptr: u64,
        comm: Option<&Tp2Collectives>,
    ) -> Result<()> {
        self.graph_io.forward_arena.reset();
        let c = &self.cfg.model;
        let (h, m, d) = (c.hidden_size, self.cfg.block_size, c.head_dim);
        let (q, kv, i) = (
            c.num_attention_heads * d / self.tp,
            c.num_key_value_heads * d / self.tp,
            c.intermediate_size / self.tp,
        );
        let residual = self.graph_io.forward_arena.alloc_aligned(m * h * 2)?;
        let x = self.graph_io.forward_arena.alloc_aligned(m * h * 2)?;
        let normed = self.graph_io.forward_arena.alloc_aligned(m * h * 2)?;
        let filtered = if self.cfg.has_conv() {
            self.graph_io.forward_arena.alloc_aligned(m * h * 2)?
        } else {
            0
        };
        let coeff = if self.cfg.has_conv() {
            self.graph_io
                .forward_arena
                .alloc_aligned(m * 2 * self.cfg.taps * (h / self.cfg.group) * 2)?
        } else {
            0
        };
        let packed = self
            .graph_io
            .forward_arena
            .alloc_aligned(m * (q + 2 * kv) * 2)?;
        let qb = self.graph_io.forward_arena.alloc_aligned(m * q * 2)?;
        let attn = self.graph_io.forward_arena.alloc_aligned(m * q * 2)?;
        let tmp = self.graph_io.forward_arena.alloc_aligned(m * h * 2)?;
        let gu = self.graph_io.forward_arena.alloc_aligned(m * 2 * i * 2)?;
        let act = self.graph_io.forward_arena.alloc_aligned(m * i * 2)?;
        let had_scratch = self
            .graph_io
            .forward_arena
            .alloc_aligned(m * h.max(q).max(i) * 2)?;
        let head_input = self.graph_io.forward_arena.alloc_aligned((m - 1) * h * 2)?;
        let logits_bytes = (m - 1) * t.local_vocab_size * 2;
        let split_k_bytes = m * (q / d) * 8 * (d * 4 + 8);
        let attn_split_ws_bytes = logits_bytes.max(split_k_bytes).max(4 * 1024 * 1024);
        let logits = self
            .graph_io
            .forward_arena
            .alloc_aligned(attn_split_ws_bytes)?;
        let ex = t.stream.exec(0, 0);
        let attn_ex = t.stream.exec(logits, attn_split_ws_bytes);
        check_rc(
            // SAFETY: ids_ptr contains m valid token IDs, embed_tokens_ptr is valid device memory of vocab_size * h half elements, residual has capacity for m * h BF16 elements.
            unsafe {
                ffi::warp34_embed_lookup_f16_to_bf16(
                    &ex,
                    ids_ptr as *const i32,
                    t.embed_tokens_ptr as *const c_void,
                    residual as *mut c_void,
                    m as i32,
                    h as i32,
                    t.cfg.vocab_size as i32,
                )
            },
            "DFlash shared embedding",
        )?;
        for (l, layer) in self.layers.iter().enumerate() {
            self.norm(
                t,
                if l == 0 { residual } else { x },
                if l == 0 { 0 } else { residual },
                layer.input_norm,
                normed,
                m,
            )?;
            let qkv_in = if let Some(conv) = &layer.attn_conv {
                self.conv(t, conv, normed, coeff, filtered, 0, had_scratch)?;
                filtered
            } else {
                normed
            };
            layer.qkv.run(t, qkv_in, packed, m, had_scratch)?;
            let use_sliding = self.layer_uses_sliding_pool(l);
            let write_slots = if use_sliding {
                self.fixed_forward_sliding_slots_ptr()
            } else {
                batch.write_slot_mapping
            };
            self.rope_kv_write(
                t,
                packed,
                qb,
                pos_ptr,
                q / d,
                layer,
                self.layer_kv_layout(l),
                write_slots,
                m,
            )?;
            let mut layer_batch = *batch;
            layer_batch.sliding_window = self.cfg.layer_windows[l] as i32;
            layer_batch.mask_mode = if self.cfg.layer_is_causal[l] {
                ffi::WARP34_ATTN_MASK_CAUSAL
            } else {
                ffi::WARP34_ATTN_MASK_SYMMETRIC_WINDOW
            };
            if use_sliding {
                layer_batch.block_tables = self.sliding_pages_dev as *const i32;
                layer_batch.max_blocks_per_req = self.active_sliding_max_blocks() as i32;
                layer_batch.write_slot_mapping = write_slots;
            }
            check_rc(
                // SAFETY: kv layout and attention batch describe valid paged memory, qb and attn are valid device buffers for m * q elements, and attn_ex holds disjoint forward_arena scratch.
                unsafe {
                    ffi::warp34_paged_attention_bf16(
                        &attn_ex,
                        self.layer_kv_layout(l),
                        &layer_batch,
                        qb as *const c_void,
                        attn as *mut c_void,
                        (q / d) as i32,
                    )
                },
                "DFlash paged attention",
            )?;
            layer.out.run(t, attn, tmp, m, had_scratch)?;
            if let Some(comm) = comm {
                comm.all_reduce_bf16(&ex, tmp, tmp, self.rank as i32, (m * h) as i32)?;
            }
            let attn_res_in = if let Some(conv) = &layer.attn_conv {
                self.conv(t, conv, tmp, coeff, x, 1, had_scratch)?;
                x
            } else {
                tmp
            };
            self.norm(t, attn_res_in, residual, layer.post_norm, normed, m)?;
            let mlp_in = if let Some(conv) = &layer.mlp_conv {
                self.conv(t, conv, normed, coeff, filtered, 0, had_scratch)?;
                filtered
            } else {
                normed
            };
            layer.gate_up.run(t, mlp_in, gu, m, had_scratch)?;
            check_rc(
                // SAFETY: gu is valid input buffer with m * 2 * i elements, act has capacity for m * i BF16 elements.
                unsafe {
                    ffi::warp34_silu_and_mul_bf16(
                        &ex,
                        gu as *const c_void,
                        act as *mut c_void,
                        m as i32,
                        i as i32,
                    )
                },
                "DFlash SiLU",
            )?;
            let down_out = if layer.mlp_conv.is_some() { tmp } else { x };
            layer.down.run(t, act, down_out, m, had_scratch)?;
            if let Some(comm) = comm {
                comm.all_reduce_bf16(&ex, down_out, down_out, self.rank as i32, (m * h) as i32)?;
            }
            if let Some(conv) = &layer.mlp_conv {
                self.conv(t, conv, tmp, coeff, x, 1, had_scratch)?;
            }
        }
        self.norm(t, x, residual, self.final_norm, self.hidden.addr(), m)?;
        let draft_hidden = self.hidden.addr() + (h * 2) as u64;
        if let Some(hp) = &self.hp {
            hp.run(t, draft_hidden, self.projected.addr(), m - 1, had_scratch)?;
        }
        // Explicit dtype boundary into the target's single resident FP16 head.
        check_rc(
            // SAFETY: draft_hidden contains (m - 1) * h BF16 elements, head_input has capacity for (m - 1) * h FP16 elements.
            unsafe {
                ffi::warp34_cast_bf16_to_f16(
                    &ex,
                    draft_hidden as *const c_void,
                    head_input as *mut c_void,
                    ((m - 1) * h) as i64,
                )
            },
            "DFlash shared head cast",
        )?;
        let lm_head = t
            .lm_head
            .as_ref()
            .ok_or_else(|| loader_err("target checkpoint has no lm_head"))?;
        let lm_scratch_bytes = lm_head
            .input_transform_workspace_bytes(m - 1)
            .ok_or_else(|| loader_err("DFlash lm_head scratch byte calculation overflow"))?;
        let (t_ws_ptr, t_ws_bytes) = t.scratch_arena.remaining_workspace();
        let lm_ex = if lm_scratch_bytes == 0 {
            ex
        } else if t_ws_ptr != 0 && lm_scratch_bytes <= t_ws_bytes {
            t.stream.exec(t_ws_ptr, t_ws_bytes)
        } else {
            let lm_scratch = self
                .graph_io
                .forward_arena
                .alloc_aligned(lm_scratch_bytes)?;
            t.stream.exec(lm_scratch, lm_scratch_bytes)
        };
        lm_head.forward(
            &lm_ex,
            &t.cublas,
            t.marlin_ws.addr(),
            t.marlin_ws.len_bytes / 4,
            head_input,
            logits,
            m - 1,
        )?;
        let topk_elems = (m - 1) * self.cfg.top_k;
        let num_splits = (256 / self.cfg.top_k).clamp(1, 16);
        let split_ids_ws = self
            .graph_io
            .forward_arena
            .alloc_aligned(topk_elems * num_splits * 4)?;
        let split_vals_ws = self
            .graph_io
            .forward_arena
            .alloc_aligned(topk_elems * num_splits * 4)?;
        check_rc(
            // SAFETY: logits contains valid FP16 rows, workspace and output device pointers are valid and aligned.
            unsafe {
                ffi::warp34_topk_rows_split_f16(
                    &ex,
                    logits as *const c_void,
                    split_ids_ws as *mut i32,
                    split_vals_ws as *mut f32,
                    self.graph_io.topk_ids_dev.addr() as *mut i32,
                    self.graph_io.topk_scores_dev.addr() as *mut f32,
                    (m - 1) as i32,
                    t.local_vocab_size as i32,
                    t.vocab_offset as i32,
                    self.cfg.top_k as i32,
                    num_splits as i32,
                )
            },
            "DFlash top-k",
        )
    }

    pub fn has_forward_graph(&self) -> bool {
        self.graph_io.forward_graph.is_some()
    }

    fn ensure_forward_graph(
        &mut self,
        t: &Qwen3_5ModelRank,
        comm: Option<&Tp2Collectives>,
    ) -> Result<()> {
        if self.graph_io.forward_graph.is_some() {
            return Ok(());
        }
        let (batch, ids_ptr, pos_ptr) = self.fixed_forward_batch_ptrs();
        t.stream.synchronize()?;
        let graph = CudaGraph::capture(&t.stream, || {
            self.enqueue_forward_device_topk(t, &batch, ids_ptr, pos_ptr, comm)
        })?;
        self.graph_io.forward_graph = Some(graph);
        Ok(())
    }

    pub fn can_capture_select_greedy(&self) -> bool {
        let (k, n) = (self.cfg.block_size - 1, self.cfg.top_k);
        self.cfg.selector_rank <= 256 && n <= 32 && k <= 16
    }

    pub fn ensure_select_greedy_graph(
        &mut self,
        t: &Qwen3_5ModelRank,
        comm: Option<&Tp2Collectives>,
    ) -> Result<()> {
        let slot_idx = if self.batch_mode { self.active_slot } else { 0 };
        if self.graph_io.select_greedy_graphs[slot_idx].is_some() {
            return Ok(());
        }
        let (batch, ids_ptr, pos_ptr) = self.fixed_forward_batch_ptrs();
        let (k, n) = (self.cfg.block_size - 1, self.cfg.top_k);
        let topk_ids = self.graph_io.topk_ids_dev.addr();
        let topk_scores = self.graph_io.topk_scores_dev.addr();
        let out_path = self.graph_io.out_path_dev.addr();
        let projected = self.projected.addr();
        let pred = self.pred;
        let succ = self.succ;
        let selector_rank = self.cfg.selector_rank as i32;
        let vocab_size = self.cfg.model.vocab_size as i32;
        let rank_i32 = self.rank as i32;
        t.stream.synchronize()?;
        let graph = CudaGraph::capture(&t.stream, || {
            self.enqueue_forward_device_topk(t, &batch, ids_ptr, pos_ptr, comm)?;
            let ex = t.stream.exec(0, 0);
            if let Some(comm) = comm {
                comm.all_gather_topk_f32_i32(
                    &ex,
                    topk_scores,
                    topk_ids,
                    topk_scores,
                    topk_ids,
                    rank_i32,
                    k as i32,
                    n as i32,
                )?;
            }
            let out_confs = out_path + (k * 4) as u64;
            if selector_rank > 0 {
                check_rc(
                    // SAFETY: device arrays topk_ids, topk_scores, projected, pred, succ, out_path (+ out_confs), and ids_ptr are valid and sized for k proposals and n candidates.
                    unsafe {
                        ffi::warp34_dflash_select_greedy_dev_anchor_with_conf_bf16(
                            &ex,
                            topk_ids as *const i32,
                            topk_scores as *const f32,
                            projected as *const c_void,
                            pred as *const c_void,
                            succ as *const c_void,
                            out_path as *mut i32,
                            out_confs as *mut f32,
                            ids_ptr as *const i32,
                            k as i32,
                            n as i32,
                            selector_rank,
                            vocab_size,
                        )
                    },
                    "DFlash greedy selector",
                )
            } else if n == 1 {
                check_rc(
                    // SAFETY: for DFlash v1 (`top_k == 1`), `topk_ids` already holds `k` exact argmax token IDs.
                    unsafe {
                        ffi::warp34_memcpy_d2d_async(
                            out_path as *mut c_void,
                            topk_ids as *const c_void,
                            k * 4,
                            t.stream.handle,
                        )
                    },
                    "DFlash v1 argmax copy",
                )
            } else {
                Ok(())
            }
        })?;
        self.graph_io.select_greedy_graphs[slot_idx] = Some(graph);
        Ok(())
    }

    pub fn can_batch_select_greedy(&self, t: &Qwen3_5ModelRank, batch_size: usize) -> bool {
        if !self.batch_mode
            || !(2..=MAX_DFLASH_DRAFT_BATCH).contains(&batch_size)
            || !self.can_capture_select_greedy()
        {
            return false;
        }
        let c = &self.cfg.model;
        let (h, m, d) = (c.hidden_size, self.cfg.block_size, c.head_dim);
        let (q, kv, i) = (
            c.num_attention_heads * d / self.tp,
            c.num_key_value_heads * d / self.tp,
            c.intermediate_size / self.tp,
        );
        let total_m = batch_size * m;
        let total_k = batch_size * (m - 1);
        let topk_elems = total_k * self.cfg.top_k;
        let num_splits = (256 / self.cfg.top_k).clamp(1, 16);
        let logits_bytes = (total_k * t.local_vocab_size * 2).max(4 * 1024 * 1024);
        let split_k_bytes = total_m * (q / d) * 8 * (d * 4 + 8);
        let attn_split_ws_bytes = logits_bytes.max(split_k_bytes);
        let conv_coeff_bytes = if self.cfg.has_conv() {
            total_m * 2 * self.cfg.taps * (h / self.cfg.group) * 2
        } else {
            0
        };
        let Some(lm_scratch_bytes) = t
            .lm_head
            .as_ref()
            .map_or(Some(0), |lm| lm.input_transform_workspace_bytes(total_k))
        else {
            return false;
        };
        let (t_ws_ptr, t_ws_bytes) = t.scratch_arena.remaining_workspace();
        let lm_arena_bytes = if t_ws_ptr != 0 && lm_scratch_bytes <= t_ws_bytes {
            0
        } else {
            lm_scratch_bytes
        };
        let est_bytes = total_m * h * 2 * 5
            + conv_coeff_bytes
            + total_m * (q + 2 * kv) * 2
            + total_m * q * 2 * 2
            + total_m * 2 * i * 2
            + total_m * i * 2
            + total_m * h.max(q).max(i) * 2
            + total_k * h * 2 * 2
            + attn_split_ws_bytes
            + lm_arena_bytes
            + topk_elems * num_splits * 8
            + 64 * 1024;
        est_bytes <= DFLASH2_FORWARD_GRAPH_ARENA_BYTES
    }

    fn current_batch_slot_max_blocks(&self) -> usize {
        if self.ring_pages_dev_buf.is_some() {
            self.rope_rows.div_ceil(DFLASH2_KV_PAGE_BLOCK_TOKENS)
        } else {
            self.max_slot_page_count()
        }
    }

    fn slot_pages_dev_addr(&self, slot: usize) -> (u64, usize) {
        if let Some(ring_buf) = &self.ring_pages_dev_buf {
            let logical_pages = self.rope_rows.div_ceil(DFLASH2_KV_PAGE_BLOCK_TOKENS);
            (
                ring_buf.addr() + (slot * logical_pages * 4) as u64,
                logical_pages,
            )
        } else {
            let start = self.slot_page_start(slot);
            let slot_pages = self.slot_page_count(slot);
            (self.all_pages_dev + (start * 4) as u64, slot_pages)
        }
    }

    fn ensure_batch_io(&mut self, t: &Qwen3_5ModelRank) -> Result<()> {
        let max_blocks = self.current_batch_slot_max_blocks();
        let sliding_max_blocks = if self.sliding_ring_pages_dev_buf.is_some() {
            self.rope_rows.div_ceil(DFLASH2_KV_PAGE_BLOCK_TOKENS)
        } else {
            0
        };
        let max_b = MAX_DFLASH_DRAFT_BATCH;
        let needed_bt_bytes = max_b * max_blocks * 4;
        if let Some(bio) = self.batch_io.as_mut()
            && bio.sliding_max_blocks == sliding_max_blocks
            && bio.block_tables_dev.len_bytes >= needed_bt_bytes
        {
            if bio.max_blocks != max_blocks {
                bio.max_blocks = max_blocks;
                bio.graphs = std::array::from_fn(|_| None);
            }
            return Ok(());
        }
        let dev = t.device.device_id;
        let m = self.cfg.block_size;
        let k = m - 1;
        let h = self.cfg.model.hidden_size;
        let meta_i32s = max_b * (4 * m + 3) + 1;
        let topk_elems = max_b * k * self.cfg.max_runtime_top_k();
        let alloc_blocks = if self.ring_pages_dev_buf.is_some() {
            max_blocks
        } else {
            self.all_pages.len().max(max_blocks)
        };
        let sliding_block_tables_dev = if sliding_max_blocks > 0 {
            Some(DeviceBuffer::alloc(dev, max_b * sliding_max_blocks * 4)?)
        } else {
            None
        };
        self.batch_io = Some(DFlashBatchIo {
            graphs: std::array::from_fn(|_| None),
            hidden: DeviceBuffer::alloc(dev, max_b * m * h * 2)?,
            projected: DeviceBuffer::alloc(dev, (max_b * k * self.cfg.selector_rank * 2).max(16))?,
            meta_dev: DeviceBuffer::alloc(dev, meta_i32s * 4)?,
            block_tables_dev: DeviceBuffer::alloc(dev, max_b * alloc_blocks * 4)?,
            sliding_block_tables_dev,
            topk_ids_dev: DeviceBuffer::alloc(dev, topk_elems * 4)?,
            topk_scores_dev: DeviceBuffer::alloc(dev, topk_elems * 4)?,
            out_path_dev: DeviceBuffer::alloc(dev, max_b * 2 * k * 4)?,
            max_blocks,
            sliding_max_blocks,
        });
        Ok(())
    }

    fn fixed_batched_sliding_slots_ptr(&self, batch_size: usize) -> *const i32 {
        let bio = self.batch_io.as_ref().expect("DFlash batch_io initialized");
        let total_m = batch_size * self.cfg.block_size;
        (bio.meta_dev.addr() + (3 * total_m * 4) as u64) as *const i32
    }

    fn fixed_batched_forward_ptrs(
        &self,
        batch_size: usize,
    ) -> Result<(Warp34AttentionBatch, u64, u64)> {
        let bio = self
            .batch_io
            .as_ref()
            .ok_or_else(|| loader_err("DFlash batch_io not initialized"))?;
        let m = self.cfg.block_size;
        let total_m = batch_size * m;
        let base = bio.meta_dev.addr();
        let ids_ptr = base;
        let pos_ptr = ids_ptr + (total_m * 4) as u64;
        let slots_ptr = pos_ptr + (total_m * 4) as u64;
        let sliding_slots_ptr = slots_ptr + (total_m * 4) as u64;
        let q_start_ptr = sliding_slots_ptr + (total_m * 4) as u64;
        let ctx_before_ptr = q_start_ptr + ((batch_size + 1) * 4) as u64;
        let seq_after_ptr = ctx_before_ptr + (batch_size * 4) as u64;
        let batch = Warp34AttentionBatch {
            query_start_loc: q_start_ptr as *const i32,
            context_lens_before: ctx_before_ptr as *const i32,
            seq_lens_after: seq_after_ptr as *const i32,
            block_tables: bio.block_tables_dev.addr() as *const i32,
            write_slot_mapping: slots_ptr as *const i32,
            valid_token_mask: core::ptr::null(),
            valid_req_mask: core::ptr::null(),
            num_reqs: batch_size as i32,
            total_tokens: total_m as i32,
            max_blocks_per_req: bio.max_blocks as i32,
            max_q_len: m as i32,
            max_seq_len: (self.max_batch_slot_capacity() + m) as i32,
            sliding_window: 0,
            mask_mode: ffi::WARP34_ATTN_MASK_NONCAUSAL_WINDOW,
            sm_scale: 1.0 / (self.cfg.model.head_dim as f32).sqrt(),
            reserved: 0,
        };
        Ok((batch, ids_ptr, pos_ptr))
    }

    pub fn prepare_batched_select_greedy_inputs_async(
        &mut self,
        t: &Qwen3_5ModelRank,
        slots: &[usize],
        anchors: &[i32],
    ) -> Result<()> {
        self.validate_target(t)?;
        let b = slots.len();
        if !self.batch_mode || b != anchors.len() || !(2..=MAX_DFLASH_DRAFT_BATCH).contains(&b) {
            return Err(loader_err("invalid DFlash batched forward inputs"));
        }
        self.slot_committed[self.active_slot] = self.committed;
        let slot_count = self.batch_slot_count();
        let m = self.cfg.block_size;
        for (&slot, &anchor) in slots.iter().zip(anchors) {
            if slot >= slot_count
                || anchor < 0
                || anchor as usize >= self.cfg.model.vocab_size
                || self.slot_committed[slot] > self.slot_capacity(slot)
            {
                return Err(loader_err("invalid DFlash batch slot or anchor"));
            }
        }
        self.proposal_anchor = None;
        self.ensure_batch_io(t)?;
        let is_ring = self.ring_pages_dev_buf.is_some();
        let ring_phys_per_slot = self.all_pages.len() / self.ring_slot_count;
        let mut meta = Vec::with_capacity(b * (4 * m + 3) + 1);
        for &anchor in anchors {
            meta.push(anchor);
            meta.resize(meta.len() + m - 1, self.cfg.mask_token);
        }
        for &slot in slots {
            let before = self.slot_committed[slot];
            meta.extend((before..before + m).map(|v| v as i32));
        }
        for &slot in slots {
            let before = self.slot_committed[slot];
            let base = if is_ring {
                slot * ring_phys_per_slot
            } else {
                self.slot_page_start(slot)
            };
            for p in before..before + m {
                let page_idx = if is_ring {
                    (p / 16) % ring_phys_per_slot
                } else {
                    p / 16
                };
                let phys_page = self.all_pages[base + page_idx];
                meta.push(phys_page * 16 + (p % 16) as i32);
            }
        }
        if self.sliding_kv.is_some() {
            let s_phys_per_slot = self.sliding_all_pages.len() / self.ring_slot_count;
            for &slot in slots {
                let before = self.slot_committed[slot];
                let base = slot * s_phys_per_slot;
                for p in before..before + m {
                    let phys_page = self.sliding_all_pages[base + ((p / 16) % s_phys_per_slot)];
                    meta.push(phys_page * 16 + (p % 16) as i32);
                }
            }
        } else {
            meta.resize(meta.len() + b * m, 0i32);
        }
        for idx in 0..=b {
            meta.push((idx * m) as i32);
        }
        for &slot in slots {
            meta.push(self.slot_committed[slot] as i32);
        }
        for &slot in slots {
            meta.push((self.slot_committed[slot] + m) as i32);
        }
        let bio = self.batch_io.as_ref().unwrap();
        bio.meta_dev.copy_from_host(&meta, &t.stream)?;
        let max_blocks = bio.max_blocks;
        let dst_base = bio.block_tables_dev.addr();
        for (idx, &slot) in slots.iter().enumerate() {
            let (src_addr, len_blocks) = self.slot_pages_dev_addr(slot);
            let copy_blocks = len_blocks.min(max_blocks);
            if copy_blocks == 0 {
                continue;
            }
            let dst_addr = dst_base + (idx * max_blocks * 4) as u64;
            check_rc(
                // SAFETY: src_addr spans len_blocks >= copy_blocks i32s and dst_addr spans
                // max_blocks >= copy_blocks i32s on t.stream.
                unsafe {
                    ffi::warp34_memcpy_d2d_async(
                        dst_addr as *mut c_void,
                        src_addr as *const c_void,
                        copy_blocks * 4,
                        t.stream.handle,
                    )
                },
                "DFlash batch block_tables copy",
            )?;
        }
        if let (Some(s_ring_buf), Some(s_dst_buf)) = (
            &self.sliding_ring_pages_dev_buf,
            &bio.sliding_block_tables_dev,
        ) {
            let s_max_blocks = bio.sliding_max_blocks;
            let s_dst_base = s_dst_buf.addr();
            for (idx, &slot) in slots.iter().enumerate() {
                let src_addr = s_ring_buf.addr() + (slot * s_max_blocks * 4) as u64;
                let dst_addr = s_dst_base + (idx * s_max_blocks * 4) as u64;
                check_rc(
                    // SAFETY: src_addr and dst_addr each span s_max_blocks i32s on t.stream.
                    unsafe {
                        ffi::warp34_memcpy_d2d_async(
                            dst_addr as *mut c_void,
                            src_addr as *const c_void,
                            s_max_blocks * 4,
                            t.stream.handle,
                        )
                    },
                    "DFlash batch sliding block_tables copy",
                )?;
            }
        }
        Ok(())
    }

    fn enqueue_batched_select_greedy_body(
        &mut self,
        t: &Qwen3_5ModelRank,
        batch_size: usize,
        comm: Option<&Tp2Collectives>,
    ) -> Result<()> {
        let (batch, ids_ptr, pos_ptr) = self.fixed_batched_forward_ptrs(batch_size)?;
        let bio = self
            .batch_io
            .as_ref()
            .ok_or_else(|| loader_err("DFlash batch_io not initialized"))?;
        let hidden_addr = bio.hidden.addr();
        let projected_addr = bio.projected.addr();
        let topk_ids_addr = bio.topk_ids_dev.addr();
        let topk_scores_addr = bio.topk_scores_dev.addr();
        let out_path_addr = bio.out_path_dev.addr();

        self.graph_io.forward_arena.reset();
        let c = &self.cfg.model;
        let (h, m, d) = (c.hidden_size, self.cfg.block_size, c.head_dim);
        let k = m - 1;
        let total_m = batch_size * m;
        let total_k = batch_size * k;
        let (q, kv, i) = (
            c.num_attention_heads * d / self.tp,
            c.num_key_value_heads * d / self.tp,
            c.intermediate_size / self.tp,
        );
        let residual = self.graph_io.forward_arena.alloc_aligned(total_m * h * 2)?;
        let x = self.graph_io.forward_arena.alloc_aligned(total_m * h * 2)?;
        let normed = self.graph_io.forward_arena.alloc_aligned(total_m * h * 2)?;
        let filtered = if self.cfg.has_conv() {
            self.graph_io.forward_arena.alloc_aligned(total_m * h * 2)?
        } else {
            0
        };
        let coeff = if self.cfg.has_conv() {
            self.graph_io
                .forward_arena
                .alloc_aligned(total_m * 2 * self.cfg.taps * (h / self.cfg.group) * 2)?
        } else {
            0
        };
        let packed = self
            .graph_io
            .forward_arena
            .alloc_aligned(total_m * (q + 2 * kv) * 2)?;
        let qb = self.graph_io.forward_arena.alloc_aligned(total_m * q * 2)?;
        let attn = self.graph_io.forward_arena.alloc_aligned(total_m * q * 2)?;
        let tmp = self.graph_io.forward_arena.alloc_aligned(total_m * h * 2)?;
        let gu = self
            .graph_io
            .forward_arena
            .alloc_aligned(total_m * 2 * i * 2)?;
        let act = self.graph_io.forward_arena.alloc_aligned(total_m * i * 2)?;
        let had_scratch = self
            .graph_io
            .forward_arena
            .alloc_aligned(total_m * h.max(q).max(i) * 2)?;
        let draft_hidden = self.graph_io.forward_arena.alloc_aligned(total_k * h * 2)?;
        let head_input = self.graph_io.forward_arena.alloc_aligned(total_k * h * 2)?;
        let logits_bytes = total_k * t.local_vocab_size * 2;
        let split_k_bytes = total_m * (q / d) * 8 * (d * 4 + 8);
        let attn_split_ws_bytes = logits_bytes.max(split_k_bytes).max(4 * 1024 * 1024);
        let logits = self
            .graph_io
            .forward_arena
            .alloc_aligned(attn_split_ws_bytes)?;
        let ex = t.stream.exec(0, 0);
        let attn_ex = t.stream.exec(logits, attn_split_ws_bytes);
        check_rc(
            // SAFETY: ids_ptr holds total_m valid token IDs and residual holds total_m * h BF16s.
            unsafe {
                ffi::warp34_embed_lookup_f16_to_bf16(
                    &ex,
                    ids_ptr as *const i32,
                    t.embed_tokens_ptr as *const c_void,
                    residual as *mut c_void,
                    total_m as i32,
                    h as i32,
                    t.cfg.vocab_size as i32,
                )
            },
            "DFlash batched shared embedding",
        )?;
        for (l, layer) in self.layers.iter().enumerate() {
            self.norm(
                t,
                if l == 0 { residual } else { x },
                if l == 0 { 0 } else { residual },
                layer.input_norm,
                normed,
                total_m,
            )?;
            let qkv_in = if let Some(conv) = &layer.attn_conv {
                self.conv_rows(t, conv, normed, coeff, filtered, total_m, 0, had_scratch)?;
                filtered
            } else {
                normed
            };
            layer.qkv.run(t, qkv_in, packed, total_m, had_scratch)?;
            let use_sliding = self.layer_uses_sliding_pool(l);
            let write_slots = if use_sliding {
                self.fixed_batched_sliding_slots_ptr(batch_size)
            } else {
                batch.write_slot_mapping
            };
            self.rope_kv_write(
                t,
                packed,
                qb,
                pos_ptr,
                q / d,
                layer,
                self.layer_kv_layout(l),
                write_slots,
                total_m,
            )?;
            let mut layer_batch = batch;
            layer_batch.sliding_window = self.cfg.layer_windows[l] as i32;
            layer_batch.mask_mode = if self.cfg.layer_is_causal[l] {
                ffi::WARP34_ATTN_MASK_CAUSAL
            } else {
                ffi::WARP34_ATTN_MASK_SYMMETRIC_WINDOW
            };
            if use_sliding {
                let bio = self.batch_io.as_ref().unwrap();
                layer_batch.block_tables =
                    bio.sliding_block_tables_dev.as_ref().unwrap().addr() as *const i32;
                layer_batch.max_blocks_per_req = bio.sliding_max_blocks as i32;
                layer_batch.write_slot_mapping = write_slots;
            }
            check_rc(
                // SAFETY: kv layout and batched attention descriptor describe valid paged memory for batch_size reqs.
                unsafe {
                    ffi::warp34_paged_attention_bf16(
                        &attn_ex,
                        self.layer_kv_layout(l),
                        &layer_batch,
                        qb as *const c_void,
                        attn as *mut c_void,
                        (q / d) as i32,
                    )
                },
                "DFlash batched paged attention",
            )?;
            layer.out.run(t, attn, tmp, total_m, had_scratch)?;
            if let Some(comm) = comm {
                comm.all_reduce_bf16(&ex, tmp, tmp, self.rank as i32, (total_m * h) as i32)?;
            }
            let attn_res_in = if let Some(conv) = &layer.attn_conv {
                self.conv_rows(t, conv, tmp, coeff, x, total_m, 1, had_scratch)?;
                x
            } else {
                tmp
            };
            self.norm(t, attn_res_in, residual, layer.post_norm, normed, total_m)?;
            let mlp_in = if let Some(conv) = &layer.mlp_conv {
                self.conv_rows(t, conv, normed, coeff, filtered, total_m, 0, had_scratch)?;
                filtered
            } else {
                normed
            };
            layer.gate_up.run(t, mlp_in, gu, total_m, had_scratch)?;
            check_rc(
                // SAFETY: gu holds total_m * 2 * i BF16s, act holds total_m * i BF16s.
                unsafe {
                    ffi::warp34_silu_and_mul_bf16(
                        &ex,
                        gu as *const c_void,
                        act as *mut c_void,
                        total_m as i32,
                        i as i32,
                    )
                },
                "DFlash batched SiLU",
            )?;
            let down_out = if layer.mlp_conv.is_some() { tmp } else { x };
            layer.down.run(t, act, down_out, total_m, had_scratch)?;
            if let Some(comm) = comm {
                comm.all_reduce_bf16(
                    &ex,
                    down_out,
                    down_out,
                    self.rank as i32,
                    (total_m * h) as i32,
                )?;
            }
            if let Some(conv) = &layer.mlp_conv {
                self.conv_rows(t, conv, tmp, coeff, x, total_m, 1, had_scratch)?;
            }
        }
        self.norm(t, x, residual, self.final_norm, hidden_addr, total_m)?;
        let draft_chunk_bytes = k * h * 2;
        for idx in 0..batch_size {
            let src = hidden_addr + ((idx * m + 1) * h * 2) as u64;
            let dst = draft_hidden + (idx * draft_chunk_bytes) as u64;
            check_rc(
                // SAFETY: hidden_addr holds batch_size * m * h BF16s; draft_hidden holds batch_size * k * h BF16s.
                unsafe {
                    ffi::warp34_memcpy_d2d_async(
                        dst as *mut c_void,
                        src as *const c_void,
                        draft_chunk_bytes,
                        t.stream.handle,
                    )
                },
                "DFlash batched pack draft hidden",
            )?;
        }
        if let Some(hp) = &self.hp {
            hp.run(t, draft_hidden, projected_addr, total_k, had_scratch)?;
        }
        check_rc(
            // SAFETY: draft_hidden holds total_k * h BF16s; head_input holds total_k * h FP16s.
            unsafe {
                ffi::warp34_cast_bf16_to_f16(
                    &ex,
                    draft_hidden as *const c_void,
                    head_input as *mut c_void,
                    (total_k * h) as i64,
                )
            },
            "DFlash batched shared head cast",
        )?;
        let lm_head = t
            .lm_head
            .as_ref()
            .ok_or_else(|| loader_err("target checkpoint has no lm_head"))?;
        let lm_scratch_bytes = lm_head
            .input_transform_workspace_bytes(total_k)
            .ok_or_else(|| {
                loader_err("DFlash batched lm_head scratch byte calculation overflow")
            })?;
        let (t_ws_ptr, t_ws_bytes) = t.scratch_arena.remaining_workspace();
        let lm_ex = if lm_scratch_bytes == 0 {
            ex
        } else if t_ws_ptr != 0 && lm_scratch_bytes <= t_ws_bytes {
            t.stream.exec(t_ws_ptr, t_ws_bytes)
        } else {
            let lm_scratch = self
                .graph_io
                .forward_arena
                .alloc_aligned(lm_scratch_bytes)?;
            t.stream.exec(lm_scratch, lm_scratch_bytes)
        };
        lm_head.forward(
            &lm_ex,
            &t.cublas,
            t.marlin_ws.addr(),
            t.marlin_ws.len_bytes / 4,
            head_input,
            logits,
            total_k,
        )?;
        let topk_elems = total_k * self.cfg.top_k;
        let num_splits = (256 / self.cfg.top_k).clamp(1, 16);
        let split_ids_ws = self
            .graph_io
            .forward_arena
            .alloc_aligned(topk_elems * num_splits * 4)?;
        let split_vals_ws = self
            .graph_io
            .forward_arena
            .alloc_aligned(topk_elems * num_splits * 4)?;
        check_rc(
            // SAFETY: logits contains total_k FP16 rows; topk outputs hold total_k * top_k elements.
            unsafe {
                ffi::warp34_topk_rows_split_f16(
                    &ex,
                    logits as *const c_void,
                    split_ids_ws as *mut i32,
                    split_vals_ws as *mut f32,
                    topk_ids_addr as *mut i32,
                    topk_scores_addr as *mut f32,
                    total_k as i32,
                    t.local_vocab_size as i32,
                    t.vocab_offset as i32,
                    self.cfg.top_k as i32,
                    num_splits as i32,
                )
            },
            "DFlash batched top-k",
        )?;
        let n = self.cfg.top_k;
        if let Some(comm) = comm {
            comm.all_gather_topk_f32_i32(
                &ex,
                topk_scores_addr,
                topk_ids_addr,
                topk_scores_addr,
                topk_ids_addr,
                self.rank as i32,
                total_k as i32,
                n as i32,
            )?;
        }
        let selector_rank = self.cfg.selector_rank as i32;
        let vocab_size = self.cfg.model.vocab_size as i32;
        for idx in 0..batch_size {
            let ids_b = topk_ids_addr + (idx * k * n * 4) as u64;
            let scores_b = topk_scores_addr + (idx * k * n * 4) as u64;
            let proj_b = projected_addr + (idx * k * self.cfg.selector_rank * 2) as u64;
            let out_path_b = out_path_addr + (idx * 2 * k * 4) as u64;
            let out_confs_b = out_path_b + (k * 4) as u64;
            let anchor_ptr_b = ids_ptr + (idx * m * 4) as u64;
            if selector_rank > 0 {
                check_rc(
                    // SAFETY: per-sequence slices of batch_io buffers are disjoint and sized for k proposals.
                    unsafe {
                        ffi::warp34_dflash_select_greedy_dev_anchor_with_conf_bf16(
                            &ex,
                            ids_b as *const i32,
                            scores_b as *const f32,
                            proj_b as *const c_void,
                            self.pred as *const c_void,
                            self.succ as *const c_void,
                            out_path_b as *mut i32,
                            out_confs_b as *mut f32,
                            anchor_ptr_b as *const i32,
                            k as i32,
                            n as i32,
                            selector_rank,
                            vocab_size,
                        )
                    },
                    "DFlash batched greedy selector",
                )?;
            } else if n == 1 {
                check_rc(
                    // SAFETY: for DFlash v1 (`top_k == 1`), `ids_b` already holds `k` exact argmax token IDs.
                    unsafe {
                        ffi::warp34_memcpy_d2d_async(
                            out_path_b as *mut c_void,
                            ids_b as *const c_void,
                            k * 4,
                            t.stream.handle,
                        )
                    },
                    "DFlash v1 batched argmax copy",
                )?;
            }
        }
        Ok(())
    }

    pub fn graph_oom_disabled(&self) -> bool {
        self.graph_io.oom_disabled
    }

    pub fn set_graph_oom_disabled(&mut self, disabled: bool) {
        self.graph_io.oom_disabled = disabled;
    }

    pub fn ensure_batched_select_greedy_graph(
        &mut self,
        t: &Qwen3_5ModelRank,
        batch_size: usize,
        comm: Option<&Tp2Collectives>,
    ) -> Result<()> {
        const MIN_DFLASH_BATCH_GRAPH_HARD_VRAM_BYTES: usize = 64 * 1024 * 1024;
        if !(2..=MAX_DFLASH_DRAFT_BATCH).contains(&batch_size) {
            return Err(loader_err("invalid DFlash batch graph size"));
        }
        self.ensure_batch_io(t)?;
        let g_idx = batch_size - 1;
        if self.batch_io.as_ref().unwrap().graphs[g_idx].is_some() {
            return Ok(());
        }
        if self.graph_io.oom_disabled
            || t.device.mem_info()?.0 < MIN_DFLASH_BATCH_GRAPH_HARD_VRAM_BYTES
        {
            self.graph_io.oom_disabled = true;
            return Err(loader_err(
                "insufficient free VRAM for DFlash batched CUDA Graph capture",
            ));
        }
        t.stream.synchronize()?;
        let graph = match CudaGraph::capture(&t.stream, || {
            self.enqueue_batched_select_greedy_body(t, batch_size, comm)
        }) {
            Ok(g) => g,
            Err(e) => {
                if e.code == 2 {
                    self.graph_io.oom_disabled = true;
                }
                return Err(e);
            }
        };
        self.batch_io.as_mut().unwrap().graphs[g_idx] = Some(graph);
        Ok(())
    }

    pub fn replay_batched_select_greedy_graph_async(
        &self,
        t: &Qwen3_5ModelRank,
        batch_size: usize,
    ) -> Result<()> {
        let graph = self
            .batch_io
            .as_ref()
            .and_then(|bio| bio.graphs.get(batch_size - 1))
            .and_then(Option::as_ref)
            .ok_or_else(|| loader_err("DFlash batched select_greedy graph not captured"))?;
        graph.launch(&t.stream)
    }

    pub fn forward_batched_select_greedy_eager_async(
        &mut self,
        t: &Qwen3_5ModelRank,
        batch_size: usize,
        comm: Option<&Tp2Collectives>,
    ) -> Result<()> {
        self.ensure_batch_io(t)?;
        self.enqueue_batched_select_greedy_body(t, batch_size, comm)
    }

    fn top1_ids_and_softmax_confs(
        ids: &[i32],
        scores: &[f32],
        k: usize,
        n: usize,
    ) -> (Vec<i32>, Vec<f32>) {
        let mut path = Vec::with_capacity(k);
        let mut confs = Vec::with_capacity(k);
        for row in 0..k {
            let base = row * n;
            let top_id = ids[base];
            let max_s = scores[base];
            path.push(top_id);
            if !max_s.is_finite() {
                confs.push(0.0);
                continue;
            }
            let mut sum_exp = 0.0f32;
            for j in 0..n {
                let s = scores[base + j];
                if s.is_finite() {
                    sum_exp += (s - max_s).exp();
                }
            }
            confs.push(if sum_exp > 0.0 { 1.0 / sum_exp } else { 0.0 });
        }
        (path, confs)
    }

    fn walk_greedy_edges_and_confs(
        scores: &[f32],
        candidate_ids: &[i32],
        k: usize,
        n: usize,
    ) -> (Vec<i32>, Vec<f32>) {
        let mut path = Vec::with_capacity(k);
        let mut confs = Vec::with_capacity(k);
        let mut predecessor = 0;
        for slot in 0..k {
            let row = &scores[(slot * n + predecessor) * n..(slot * n + predecessor + 1) * n];
            let mut winner = 0;
            for j in 1..n {
                if row[j] > row[winner] {
                    winner = j;
                }
            }
            let max_s = row[winner];
            let mut denom = 0.0f32;
            if max_s.is_finite() {
                for &s in row {
                    if s.is_finite() {
                        denom += (s - max_s).exp();
                    }
                }
            }
            confs.push(if denom > 0.0 { 1.0 / denom } else { 0.0 });
            path.push(candidate_ids[slot * n + winner]);
            predecessor = winner;
        }
        (path, confs)
    }

    pub fn collect_batched_select_greedy_host(
        &mut self,
        t: &Qwen3_5ModelRank,
        batch_size: usize,
    ) -> Result<Vec<Vec<i32>>> {
        let bio = self
            .batch_io
            .as_ref()
            .ok_or_else(|| loader_err("DFlash batch_io not initialized"))?;
        let (k, n) = (self.cfg.block_size - 1, self.cfg.top_k);
        self.last_batch_step_confs.clear();
        if !self.cfg.has_selector() && n > 1 {
            let mut ids = vec![0i32; batch_size * k * n];
            let mut scores = vec![0f32; batch_size * k * n];
            bio.topk_ids_dev.copy_to_host(&mut ids, &t.stream)?;
            bio.topk_scores_dev.copy_to_host(&mut scores, &t.stream)?;
            let mut out = Vec::with_capacity(batch_size);
            for idx in 0..batch_size {
                let base = idx * k * n;
                let (path, confs) = Self::top1_ids_and_softmax_confs(
                    &ids[base..base + k * n],
                    &scores[base..base + k * n],
                    k,
                    n,
                );
                if path
                    .iter()
                    .any(|&id| id < 0 || id as usize >= self.cfg.model.vocab_size)
                {
                    return Err(loader_err("nonfinite DFlash logits/edges"));
                }
                self.last_batch_step_confs.push(confs);
                out.push(path);
            }
            return Ok(out);
        }
        let mut raw = vec![0u32; batch_size * 2 * k];
        bio.out_path_dev.copy_to_host(&mut raw, &t.stream)?;
        let gate = self
            .cfg
            .has_selector()
            .then(|| Self::offloaded_moe_draft_confidence_gate(t))
            .flatten();
        let mut out = Vec::with_capacity(batch_size);
        for idx in 0..batch_size {
            let base = idx * 2 * k;
            let mut path: Vec<i32> = raw[base..base + k].iter().map(|&w| w as i32).collect();
            if path
                .iter()
                .any(|&id| id < 0 || id as usize >= self.cfg.model.vocab_size)
            {
                return Err(loader_err("nonfinite DFlash logits/edges"));
            }
            let confs: Vec<f32> = if self.cfg.has_selector() {
                raw[base + k..base + 2 * k]
                    .iter()
                    .map(|&w| f32::from_bits(w))
                    .collect()
            } else {
                Vec::new()
            };
            if let Some((max_draft, min_step_conf, min_cum_conf, allow_zero_drafts)) = gate {
                Self::truncate_path_by_step_confidences(
                    &mut path,
                    &confs,
                    max_draft,
                    min_step_conf,
                    min_cum_conf,
                    allow_zero_drafts,
                );
            }
            let kept = path.len();
            self.last_batch_step_confs
                .push(confs.into_iter().take(kept).collect());
            out.push(path);
        }
        Ok(out)
    }

    pub fn prepare_select_greedy_graph_inputs_async(
        &mut self,
        t: &Qwen3_5ModelRank,
        anchor: i32,
    ) -> Result<()> {
        self.validate_target(t)?;
        if anchor < 0 || anchor as usize >= self.cfg.model.vocab_size {
            return Err(loader_err("invalid DFlash forward"));
        }
        self.proposal_anchor = None;
        self.upload_forward_meta(t, anchor)
    }

    pub fn replay_select_greedy_graph_async(&self, t: &Qwen3_5ModelRank) -> Result<()> {
        let slot_idx = if self.batch_mode { self.active_slot } else { 0 };
        let graph = self.graph_io.select_greedy_graphs[slot_idx]
            .as_ref()
            .ok_or_else(|| loader_err("DFlash select_greedy graph not captured"))?;
        graph.launch(&t.stream)
    }

    /// Truncates a greedy DFlash2 draft path on offloaded (non-fully-resident) tiered MoE models
    /// using conditioned post-trilinear step softmax probabilities (`confs[j]`):
    /// - When `allow_zero_drafts` is `true` (TP=1 offloaded MoE), applies a pure cumulative
    ///   confidence threshold `prod_{i=0..=j} confs[i] >= min_cum_conf` starting at `j = 0`,
    ///   allowing `0` drafts (`T = 1` verify) on uncertain tokens so doomed speculative tokens
    ///   never pay linear cold-expert DDR5 latency.
    /// - When `allow_zero_drafts` is `false`, retains `j = 0` (`keep >= 1`) and stops at the
    ///   first `j >= 1` where `confs[j] < min_step_conf` or `cum_conf < min_cum_conf`.
    fn truncate_path_by_step_confidences(
        path: &mut Vec<i32>,
        confs: &[f32],
        max_draft: usize,
        min_step_conf: f32,
        min_cum_conf: f32,
        allow_zero_drafts: bool,
    ) {
        if path.is_empty() || (!allow_zero_drafts && path.len() <= 1) {
            return;
        }
        let limit = path.len().min(max_draft).min(confs.len());
        if limit == 0 {
            if allow_zero_drafts {
                path.clear();
            }
            return;
        }
        let mut keep = limit;
        let mut cum_conf = 1.0f32;
        for (j, &conf) in confs.iter().take(limit).enumerate() {
            if !conf.is_finite() || conf <= 0.0 {
                keep = if allow_zero_drafts { j } else { j.max(1) };
                break;
            }
            cum_conf *= conf;
            if allow_zero_drafts {
                if conf < min_step_conf || cum_conf < min_cum_conf {
                    keep = j;
                    break;
                }
            } else if j >= 1 && (conf < min_step_conf || cum_conf < min_cum_conf) {
                keep = j;
                break;
            }
        }
        path.truncate(if allow_zero_drafts { keep } else { keep.max(1) });
    }

    fn offloaded_moe_draft_confidence_gate(
        t: &Qwen3_5ModelRank,
    ) -> Option<(usize, f32, f32, bool)> {
        t.tiered_moe.as_ref()?;
        let local_experts = (t.cfg.num_experts / t.tp_size.max(1)).max(1);
        if t.tiered_moe_hot_per_layer >= local_experts {
            return None;
        }
        if t.tp_size >= 2 {
            Some((7, 0.35, 0.20, false))
        } else if crate::moe_cpu_bridge::has_avx512() && t.tiered_moe_hot_per_layer >= 64 {
            Some((7, 0.35, 0.35, true))
        } else {
            Some((7, 0.0, 0.70, true))
        }
    }

    pub fn collect_select_greedy_host(
        &mut self,
        t: &Qwen3_5ModelRank,
        anchor: i32,
    ) -> Result<Vec<i32>> {
        let (k, n) = (self.cfg.block_size - 1, self.cfg.top_k);
        if !self.cfg.has_selector() && n > 1 {
            let mut ids = vec![0i32; k * n];
            let mut scores = vec![0f32; k * n];
            self.graph_io
                .topk_ids_dev
                .copy_to_host(&mut ids, &t.stream)?;
            self.graph_io
                .topk_scores_dev
                .copy_to_host(&mut scores, &t.stream)?;
            let (path, confs) = Self::top1_ids_and_softmax_confs(&ids, &scores, k, n);
            if path
                .iter()
                .any(|&id| id < 0 || id as usize >= self.cfg.model.vocab_size)
            {
                return Err(loader_err("nonfinite DFlash logits/edges"));
            }
            self.last_step_confs = confs;
            self.proposal_anchor = Some(anchor);
            return Ok(path);
        }
        let mut raw = vec![0u32; 2 * k];
        self.graph_io
            .out_path_dev
            .copy_to_host(&mut raw, &t.stream)?;
        let mut path: Vec<i32> = raw[..k].iter().map(|&w| w as i32).collect();
        if path
            .iter()
            .any(|&id| id < 0 || id as usize >= self.cfg.model.vocab_size)
        {
            return Err(loader_err("nonfinite DFlash logits/edges"));
        }
        let confs: Vec<f32> = if self.cfg.has_selector() {
            raw[k..2 * k].iter().map(|&w| f32::from_bits(w)).collect()
        } else {
            Vec::new()
        };
        if self.cfg.has_selector()
            && let Some((max_draft, min_step_conf, min_cum_conf, allow_zero_drafts)) =
                Self::offloaded_moe_draft_confidence_gate(t)
        {
            Self::truncate_path_by_step_confidences(
                &mut path,
                &confs,
                max_draft,
                min_step_conf,
                min_cum_conf,
                allow_zero_drafts,
            );
        }
        let kept = path.len();
        self.last_step_confs = confs.into_iter().take(kept).collect();
        self.proposal_anchor = Some(anchor);
        Ok(path)
    }

    pub fn launch_forward_graph_async(&mut self, t: &Qwen3_5ModelRank, anchor: i32) -> Result<()> {
        self.validate_target(t)?;
        if anchor < 0 || anchor as usize >= self.cfg.model.vocab_size {
            return Err(loader_err("invalid DFlash forward"));
        }
        self.proposal_anchor = None;
        self.upload_forward_meta(t, anchor)?;
        let graph = self
            .graph_io
            .forward_graph
            .as_ref()
            .ok_or_else(|| loader_err("DFlash forward graph not captured"))?;
        graph.launch(&t.stream)
    }

    pub fn collect_forward_topk_host(
        &mut self,
        t: &Qwen3_5ModelRank,
        anchor: i32,
    ) -> Result<DraftCandidates> {
        let m = self.cfg.block_size;
        let topk_elems = (m - 1) * self.cfg.top_k;
        let mut out = DraftCandidates {
            ids: vec![0; topk_elems],
            scores: vec![0.0; topk_elems],
            rows: m - 1,
            top_k: self.cfg.top_k,
        };
        check_rc(
            // SAFETY: out.ids has capacity for topk_elems i32 elements, source is valid device memory, stream is active.
            unsafe {
                ffi::warp34_memcpy_d2h_async(
                    out.ids.as_mut_ptr().cast(),
                    self.graph_io.topk_ids_dev.addr() as *const c_void,
                    topk_elems * 4,
                    t.stream.handle,
                )
            },
            "DFlash top-k ids copy",
        )?;
        check_rc(
            // SAFETY: out.scores has capacity for topk_elems f32 elements, source is valid device memory, stream is active.
            unsafe {
                ffi::warp34_memcpy_d2h_async(
                    out.scores.as_mut_ptr().cast(),
                    self.graph_io.topk_scores_dev.addr() as *const c_void,
                    topk_elems * 4,
                    t.stream.handle,
                )
            },
            "DFlash top-k scores copy",
        )?;
        t.stream.synchronize()?;
        if out.scores.iter().any(|x| !x.is_finite()) {
            return Err(loader_err("nonfinite DFlash logits"));
        }
        self.proposal_anchor = Some(anchor);
        Ok(out)
    }

    fn forward_device_topk(
        &mut self,
        t: &Qwen3_5ModelRank,
        anchor: i32,
        comm: Option<&Tp2Collectives>,
    ) -> Result<(u64, u64)> {
        self.validate_target(t)?;
        if anchor < 0
            || anchor as usize >= self.cfg.model.vocab_size
            || (self.tp > 1) != comm.is_some()
        {
            return Err(loader_err("invalid DFlash forward"));
        }
        self.proposal_anchor = None;
        self.upload_forward_meta(t, anchor)?;
        if self.use_cuda_graph && !self.graph_io.oom_disabled {
            let graph_res = self.ensure_forward_graph(t, comm).and_then(|()| {
                self.graph_io
                    .forward_graph
                    .as_ref()
                    .unwrap()
                    .launch(&t.stream)
            });
            match graph_res {
                Ok(()) => {}
                // `cudaErrorMemoryAllocation` (`code == 2`) on single-rank DFlash2 disables graph
                // replay for the rank lifetime and falls back to eager execution without retrying
                // `CudaGraph::capture` on every token.
                Err(e) if self.tp == 1 && e.code == 2 => {
                    self.graph_io.forward_graph = None;
                    self.graph_io.oom_disabled = true;
                    let (batch, ids_ptr, pos_ptr) = self.fixed_forward_batch_ptrs();
                    self.enqueue_forward_device_topk(t, &batch, ids_ptr, pos_ptr, comm)?;
                }
                Err(e) => return Err(e),
            }
        } else {
            let (batch, ids_ptr, pos_ptr) = self.fixed_forward_batch_ptrs();
            self.enqueue_forward_device_topk(t, &batch, ids_ptr, pos_ptr, comm)?;
        }
        Ok((
            self.graph_io.topk_ids_dev.addr(),
            self.graph_io.topk_scores_dev.addr(),
        ))
    }

    pub fn forward(
        &mut self,
        t: &Qwen3_5ModelRank,
        anchor: i32,
        comm: Option<&Tp2Collectives>,
    ) -> Result<DraftCandidates> {
        let _ = self.forward_device_topk(t, anchor, comm)?;
        self.collect_forward_topk_host(t, anchor)
    }

    /// Single-rank (`TP=1`) fused forward + greedy selection on device without
    /// intermediate `DraftCandidates` D2H/H2D round-trips.
    pub fn forward_select_greedy(&mut self, t: &Qwen3_5ModelRank, anchor: i32) -> Result<Vec<i32>> {
        if self.tp != 1 {
            return Err(loader_err("forward_select_greedy requires TP=1"));
        }
        self.forward_select_greedy_tp(t, anchor, None)
    }

    /// Fused forward + (optional TP top-k merge) + greedy selection on device without
    /// intermediate `DraftCandidates` D2H/H2D round-trips.
    pub fn forward_select_greedy_tp(
        &mut self,
        t: &Qwen3_5ModelRank,
        anchor: i32,
        comm: Option<&Tp2Collectives>,
    ) -> Result<Vec<i32>> {
        if (self.tp > 1) != comm.is_some() {
            return Err(loader_err("invalid DFlash forward"));
        }
        if self.use_cuda_graph && !self.graph_io.oom_disabled && self.can_capture_select_greedy() {
            self.prepare_select_greedy_graph_inputs_async(t, anchor)?;
            let graph_res = self
                .ensure_select_greedy_graph(t, comm)
                .and_then(|()| self.replay_select_greedy_graph_async(t));
            match graph_res {
                Ok(()) => return self.collect_select_greedy_host(t, anchor),
                Err(e) if self.tp == 1 && e.code == 2 => {
                    let slot_idx = if self.batch_mode { self.active_slot } else { 0 };
                    self.graph_io.select_greedy_graphs[slot_idx] = None;
                    self.graph_io.oom_disabled = true;
                }
                Err(e) => return Err(e),
            }
        }
        let (ids_dev, scores_dev) = self.forward_device_topk(t, anchor, comm)?;
        if let Some(comm) = comm {
            let (k, n) = (self.cfg.block_size - 1, self.cfg.top_k);
            comm.all_gather_topk_f32_i32(
                &t.stream.exec(0, 0),
                scores_dev,
                ids_dev,
                scores_dev,
                ids_dev,
                self.rank as i32,
                k as i32,
                n as i32,
            )?;
        }
        self.proposal_anchor = Some(anchor);
        self.select_greedy_from_device(t, anchor, ids_dev, scores_dev)
    }

    fn select_greedy_from_device(
        &mut self,
        t: &Qwen3_5ModelRank,
        anchor: i32,
        ids: u64,
        vals: u64,
    ) -> Result<Vec<i32>> {
        let (k, n) = (self.cfg.block_size - 1, self.cfg.top_k);
        if !self.cfg.has_selector() {
            let mut raw_ids = vec![0i32; k * n];
            check_rc(
                // SAFETY: `ids` holds `k * n` contiguous i32s on t.stream.
                unsafe {
                    ffi::warp34_memcpy_d2h_async(
                        raw_ids.as_mut_ptr().cast(),
                        ids as *const c_void,
                        k * n * 4,
                        t.stream.handle,
                    )
                },
                "DFlash v1 argmax copy",
            )?;
            let (path, confs) = if n > 1 {
                let mut raw_scores = vec![0f32; k * n];
                check_rc(
                    // SAFETY: `vals` holds `k * n` contiguous f32s on t.stream.
                    unsafe {
                        ffi::warp34_memcpy_d2h_async(
                            raw_scores.as_mut_ptr().cast(),
                            vals as *const c_void,
                            k * n * 4,
                            t.stream.handle,
                        )
                    },
                    "DFlash v1 scores copy",
                )?;
                t.stream.synchronize()?;
                Self::top1_ids_and_softmax_confs(&raw_ids, &raw_scores, k, n)
            } else {
                t.stream.synchronize()?;
                (raw_ids, Vec::new())
            };
            if path
                .iter()
                .any(|&id| id < 0 || id as usize >= self.cfg.model.vocab_size)
            {
                return Err(loader_err("nonfinite DFlash logits/edges"));
            }
            self.last_step_confs = confs;
            return Ok(path);
        }
        if self.cfg.selector_rank <= 256 && n <= 32 && k <= 16 {
            let path_dev = self.scratch.alloc_aligned(2 * k * 4)?;
            let conf_dev = path_dev + (k * 4) as u64;
            check_rc(
                // SAFETY: ids, vals, projected, pred, succ, path_dev, and conf_dev are valid device buffers on t.stream.
                unsafe {
                    ffi::warp34_dflash_select_greedy_with_conf_bf16(
                        &t.stream.exec(0, 0),
                        ids as *const i32,
                        vals as *const f32,
                        self.projected.addr() as *const c_void,
                        self.pred as *const c_void,
                        self.succ as *const c_void,
                        path_dev as *mut i32,
                        conf_dev as *mut f32,
                        anchor,
                        k as i32,
                        n as i32,
                        self.cfg.selector_rank as i32,
                        self.cfg.model.vocab_size as i32,
                    )
                },
                "DFlash greedy selector",
            )?;
            let mut raw = vec![0u32; 2 * k];
            check_rc(
                // SAFETY: raw has capacity for 2 * k u32 elements, path_dev is valid device buffer of 2 * k * 4 bytes.
                unsafe {
                    ffi::warp34_memcpy_d2h_async(
                        raw.as_mut_ptr().cast(),
                        path_dev as *const c_void,
                        2 * k * 4,
                        t.stream.handle,
                    )
                },
                "DFlash greedy path+conf copy",
            )?;
            t.stream.synchronize()?;
            let mut path: Vec<i32> = raw[..k].iter().map(|&w| w as i32).collect();
            if path
                .iter()
                .any(|&id| id < 0 || id as usize >= self.cfg.model.vocab_size)
            {
                return Err(loader_err("nonfinite DFlash logits/edges"));
            }
            let confs: Vec<f32> = raw[k..2 * k].iter().map(|&w| f32::from_bits(w)).collect();
            if let Some((max_draft, min_step_conf, min_cum_conf, allow_zero_drafts)) =
                Self::offloaded_moe_draft_confidence_gate(t)
            {
                Self::truncate_path_by_step_confidences(
                    &mut path,
                    &confs,
                    max_draft,
                    min_step_conf,
                    min_cum_conf,
                    allow_zero_drafts,
                );
            }
            let kept = path.len();
            self.last_step_confs = confs.into_iter().take(kept).collect();
            return Ok(path);
        }
        let edges = self.scratch.alloc_aligned(k * n * n * 4)?;
        check_rc(
            // SAFETY: ids, vals, projected, pred, succ, and edges are valid device allocations on t.stream.
            unsafe {
                ffi::warp34_dflash_edges_bf16(
                    &t.stream.exec(0, 0),
                    ids as *const i32,
                    vals as *const f32,
                    self.projected.addr() as *const c_void,
                    self.pred as *const c_void,
                    self.succ as *const c_void,
                    edges as *mut f32,
                    anchor,
                    k as i32,
                    n as i32,
                    self.cfg.selector_rank as i32,
                    self.cfg.model.vocab_size as i32,
                )
            },
            "DFlash selector",
        )?;
        let mut scores = vec![0f32; k * n * n];
        check_rc(
            // SAFETY: scores has capacity for k * n * n f32 elements, edges is valid device memory of k * n * n * 4 bytes.
            unsafe {
                ffi::warp34_memcpy_d2h_async(
                    scores.as_mut_ptr().cast(),
                    edges as *const c_void,
                    k * n * n * 4,
                    t.stream.handle,
                )
            },
            "DFlash edges copy",
        )?;
        t.stream.synchronize()?;
        if scores.iter().any(|x| !x.is_finite()) {
            return Err(loader_err("nonfinite DFlash edges"));
        }
        let mut candidate_ids = vec![0i32; k * n];
        check_rc(
            // SAFETY: candidate_ids has capacity for k * n i32 elements, ids is valid device memory of k * n * 4 bytes.
            unsafe {
                ffi::warp34_memcpy_d2h_async(
                    candidate_ids.as_mut_ptr().cast(),
                    ids as *const c_void,
                    k * n * 4,
                    t.stream.handle,
                )
            },
            "DFlash candidate ids copy",
        )?;
        t.stream.synchronize()?;
        let (mut path, confs) = Self::walk_greedy_edges_and_confs(&scores, &candidate_ids, k, n);
        if path
            .iter()
            .any(|&id| id < 0 || id as usize >= self.cfg.model.vocab_size)
        {
            return Err(loader_err("nonfinite DFlash logits/edges"));
        }
        if let Some((max_draft, min_step_conf, min_cum_conf, allow_zero_drafts)) =
            Self::offloaded_moe_draft_confidence_gate(t)
        {
            Self::truncate_path_by_step_confidences(
                &mut path,
                &confs,
                max_draft,
                min_step_conf,
                min_cum_conf,
                allow_zero_drafts,
            );
        }
        let kept = path.len();
        self.last_step_confs = confs.into_iter().take(kept).collect();
        Ok(path)
    }

    /// Greedy conditional selector walk over globally merged candidates. The
    /// returned draft tokens are predictions, never target-substituted tokens.
    pub fn select_greedy(
        &mut self,
        t: &Qwen3_5ModelRank,
        anchor: i32,
        candidates: &DraftCandidates,
    ) -> Result<Vec<i32>> {
        self.validate_target(t)?;
        let (k, n) = (self.cfg.block_size - 1, self.cfg.top_k);
        if self.proposal_anchor != Some(anchor)
            || candidates.rows != k
            || candidates.top_k != n
            || candidates.ids.len() != k * n
            || candidates.scores.len() != k * n
            || candidates
                .ids
                .iter()
                .any(|&id| id < 0 || id as usize >= self.cfg.model.vocab_size)
            || candidates.scores.iter().any(|x| !x.is_finite())
        {
            return Err(loader_err("invalid merged DFlash candidates"));
        }
        self.scratch.reset();
        let ids = self.scratch.upload_slice(&candidates.ids, &t.stream)?;
        let vals = self.scratch.upload_slice(&candidates.scores, &t.stream)?;
        self.select_greedy_from_device(t, anchor, ids, vals)
    }
}

#[cfg(test)]
mod memory_tests {
    use super::*;
    use std::io::Write;

    #[test]
    fn state_floor_includes_locked_prefix_without_requiring_preferred_pool() {
        assert_eq!(minimum_serving_state_slots(8).unwrap(), 11);
        assert_eq!(minimum_serving_state_slots(16).unwrap(), 19);
        assert!(minimum_serving_state_slots(usize::MAX).is_err());
    }

    fn config() -> DFlash2Config {
        let model = ModelConfig::from_drafter_json(&serde_json::json!({
            "hidden_size": 256, "intermediate_size": 512,
            "num_attention_heads": 4, "num_key_value_heads": 4,
            "head_dim": 128, "num_hidden_layers": 5, "vocab_size": 1024
        }))
        .unwrap();
        DFlash2Config {
            model,
            block_size: 8,
            target_layers: vec![0, 1, 2, 3, 4],
            tap_final_postnorm: false,
            target_hidden_reduction: None,
            group: 8,
            taps: 4,
            selector_rank: 128,
            top_k: 8,
            mask_token: 0,
            window: 0,
            layer_windows: vec![0; DFLASH2_NUM_LAYERS],
            layer_is_causal: vec![false; DFLASH2_NUM_LAYERS],
        }
    }

    fn archive(
        tensors: Vec<(String, Vec<usize>, &'static str)>,
    ) -> (tempfile::TempDir, SafetensorsArchive) {
        let dir = tempfile::tempdir().unwrap();
        let mut header = serde_json::Map::new();
        let mut offset = 0usize;
        for (name, shape, dtype) in tensors {
            let bytes = shape.iter().product::<usize>() * if dtype == "I32" { 4 } else { 2 };
            header.insert(
                name,
                serde_json::json!({"shape": shape, "dtype": dtype,
                "data_offsets": [offset, offset + bytes]}),
            );
            offset += bytes;
        }
        let header = serde_json::to_vec(&header).unwrap();
        let mut file = std::fs::File::create(dir.path().join("model.safetensors")).unwrap();
        file.write_all(&(header.len() as u64).to_le_bytes())
            .unwrap();
        file.write_all(&header).unwrap();
        file.set_len((8 + header.len() + offset) as u64).unwrap(); // sparse, no weight payload reads
        let a = SafetensorsArchive::open(dir.path()).unwrap();
        (dir, a)
    }

    fn dense_archive(c: &DFlash2Config) -> (tempfile::TempDir, SafetensorsArchive) {
        let h = c.model.hidden_size;
        let q = c.model.num_attention_heads * c.model.head_dim;
        let kv = c.model.num_key_value_heads * c.model.head_dim;
        let i = c.model.intermediate_size;
        let mut tensors = vec![];
        let mut add = |name: String, shape: Vec<usize>| tensors.push((name, shape, "BF16"));
        for name in ["hidden_norm.weight", "norm.weight"] {
            add(name.into(), vec![h]);
        }
        for name in ["predecessor_codebook", "successor_codebook"] {
            add(
                format!("candidate_selector.{name}"),
                vec![c.model.vocab_size, c.selector_rank],
            );
        }
        add("fc.weight".into(), vec![h, h * 5]);
        add(
            "candidate_selector.hidden_projection.weight".into(),
            vec![c.selector_rank, h],
        );
        for l in 0..5 {
            for (name, n) in [
                ("input_layernorm", h),
                ("post_attention_layernorm", h),
                ("self_attn.q_norm", 128),
                ("self_attn.k_norm", 128),
            ] {
                add(format!("layers.{l}.{name}.weight"), vec![n]);
            }
            for conv in ["attention_conv", "mlp_conv"] {
                add(format!("layers.{l}.{conv}.base_kernel"), vec![2, c.taps, h]);
                add(
                    format!("layers.{l}.{conv}.kernel_projection.weight"),
                    vec![2 * c.taps * h / c.group, h],
                );
            }
            for (name, n, k) in [
                ("self_attn.q_proj", q, h),
                ("self_attn.k_proj", kv, h),
                ("self_attn.v_proj", kv, h),
                ("self_attn.o_proj", h, q),
                ("mlp.gate_proj", i, h),
                ("mlp.up_proj", i, h),
                ("mlp.down_proj", h, i),
            ] {
                add(format!("layers.{l}.{name}.weight"), vec![n, k]);
            }
        }
        if c.model.quant != QuantScheme::Unquantized {
            tensors = tensors
                .into_iter()
                .flat_map(|(name, shape, dtype)| {
                    if shape.len() == 2 && name.ends_with(".weight") {
                        let base = name.strip_suffix(".weight").unwrap();
                        vec![
                            (
                                format!("{base}.weight_packed"),
                                vec![shape[0], shape[1] / 8],
                                "I32",
                            ),
                            (
                                format!("{base}.weight_scale"),
                                vec![shape[0], shape[1] / 64],
                                "BF16",
                            ),
                        ]
                    } else {
                        vec![(name, shape, dtype)]
                    }
                })
                .collect();
        }
        archive(tensors)
    }

    #[test]
    fn dflash_dense_shared_arena_tp_and_suffix() {
        let mut c = config();
        let (_dir, a) = dense_archive(&c);
        for tp in [1, 2, 4] {
            for block in [8, 16] {
                c.block_size = block;
                let weights = weight_arena_bytes(&c, &a, tp, 262144).unwrap();
                let short = weight_arena_bytes(&c, &a, tp, 256).unwrap();
                // `262144` uses `inv_freq` (`d/2 * 4B`) while `256` keeps the compact table (`(256+block)*d*4B`).
                let rope_delta = (256 + block) * 128 * 4 - (128 / 2) * 4;
                assert_eq!(weights + rope_delta - short, (262144 - 256) / 16 * 4);
                assert!(
                    mandatory_bytes(&c, &c.model, tp, 262144, weights).unwrap()
                        > weights + 64 * 1024 * 1024
                );
                assert!(weight_arena_bytes(&c, &a, tp, 262145).is_err());
                assert!(weight_arena_bytes(&c, &a, tp, 0).is_err());
            }
        }
        // Only attention and MLP shard: codebooks, FC, convs and RoPE replicate.
        let w1 = weight_arena_bytes(&c, &a, 1, 256).unwrap();
        let w2 = weight_arena_bytes(&c, &a, 2, 256).unwrap();
        let w4 = weight_arena_bytes(&c, &a, 4, 256).unwrap();
        assert_eq!(w1 - w2, 2 * (w2 - w4));
        assert!(w2 > w1 / 2);
    }

    #[test]
    fn dflash_mandatory_native_kv_graphs_and_capped_io() {
        let c = config();
        let base = mandatory_bytes(&c, &c.model, 1, 256, 0).unwrap();
        let next = mandatory_bytes(&c, &c.model, 1, 272, 0).unwrap();
        // Taps/shifted do not grow past 256. No target KV format argument:
        // target TQ4 cannot change the draft's native BF16 payload.
        assert_eq!(next - base, 16 * 5 * 4 * 128 * 4);
        let kv = (256usize + 8).div_ceil(16) * 16 * 5 * 4 * 128 * 4;
        let expected = kv
            + DFLASH2_FORWARD_GRAPH_ARENA_BYTES
            + 32 * 1024 * 1024
            + 8 * 256 * 2
            + 7 * 128 * 2
            + (4 * 8 + 4) * 4
            + 7 * 8 * 8
            + 7 * 4
            + 256 * 256 * 5 * 2 * 2
            + c.model.hyper_hidden_size() * 2
            + 8 * 1024 * 2;
        assert_eq!(base, expected); // no MTP batch-slot buffers or target GDN states
        assert!(product(&[usize::MAX, 2]).is_err());
        assert!(sum(&[usize::MAX, 1]).is_err());
        assert!(mandatory_bytes(&c, &c.model, 1, usize::MAX, 0).is_err());
    }

    #[test]
    fn dflash_quantized_metadata_errors_are_not_zero_reserves() {
        let mut c = config();
        c.model.quant = ModelConfig::parse_quant(Some(&serde_json::json!({
            "quant_method": "compressed-tensors", "format": "pack-quantized",
            "config_groups": {"group_0": {"targets": ["Linear"], "weights": {
                "num_bits": 4, "type": "int", "symmetric": true, "strategy": "group", "group_size": 64
            }}}
        }))).unwrap();
        let (_full_dir, full) = dense_archive(&c);
        for tp in [1, 2, 4] {
            for block in [8, 16] {
                c.block_size = block;
                let linear = |n: usize, k: usize| {
                    n * k / 2 + n * (k / 64) * 2 + 2 * DEVICE_SCRATCH_ALIGNMENT_BYTES
                };
                let expected = DFLASH2_WEIGHT_ARENA_SLACK_BYTES
                    + (256 + block) * 128 * 4
                    + (256 + block).div_ceil(16) * 4
                    + 2 * 256 * 2
                    + 2 * 1024 * 128 * 2
                    + linear(256, 256 * 5)
                    + linear(128, 256)
                    + 5 * ((2 * 256 + 2 * 128) * 2
                        + 4 * 4 * 256 * 2
                        + 2 * linear(256, 256)
                        + linear(512 / tp, 256)
                        + 4 * linear(512 / tp, 256)
                        + linear(256, 512 / tp)
                        + 2 * linear(512 / tp, 256)
                        + linear(256, 512 / tp));
                // Four KV projections: K/V in fused QKV plus separate quantized KV.
                assert_eq!(weight_arena_bytes(&c, &full, tp, 256).unwrap(), expected);
            }
        }
        let (_dir, a) = archive(vec![
            ("fc.weight_packed".into(), vec![128, 32], "I32"),
            ("fc.weight_scale".into(), vec![128, 4], "BF16"),
        ]);
        assert_eq!(
            linear_metadata(&c, &a, "fc", 128, 256, 128, 128).unwrap(),
            128 * 128 / 2 + 128 * 2 * 2 + 2 * DEVICE_SCRATCH_ALIGNMENT_BYTES
        );
        assert!(linear_metadata(&c, &a, "missing", 128, 256, 128, 256).is_err());
        let (_dir, bad) = archive(vec![
            ("fc.weight_packed".into(), vec![128, 32], "I32"),
            ("fc.weight_scale".into(), vec![128, 8], "BF16"),
        ]);
        assert!(linear_metadata(&c, &bad, "fc", 128, 256, 128, 128).is_err());
        let (_dir, channel) = archive(vec![
            ("fc.weight_packed".into(), vec![128, 32], "I32"),
            ("fc.weight_scale".into(), vec![128, 1], "BF16"),
        ]);
        assert!(linear_metadata(&c, &channel, "fc", 128, 256, 128, 128).is_err());
        c.model.quant = ModelConfig::parse_quant(Some(&serde_json::json!({
            "quant_method": "compressed-tensors", "format": "pack-quantized",
            "config_groups": {"group_0": {"targets": ["Linear"], "weights": {
                "num_bits": 4, "type": "int", "symmetric": true, "strategy": "group", "group_size": 64
            }}},
            "transform_config": {"config_groups": {"h64": {
                "type": "hadamard", "head_dim": 64, "randomize": false,
                "apply": [
                    {"location": "input", "inverse": false, "targets": ["re:.*"], "ignore": []},
                    {"location": "weight_input", "inverse": true, "targets": ["re:.*"], "ignore": []}
                ]
            }}}
        }))).unwrap();
        assert_eq!(c.model.quant.input_hadamard("fc").unwrap(), Some(64));
        assert!(linear_metadata(&c, &a, "fc", 128, 256, 128, 128).is_ok());
        assert!(linear_metadata(&c, &a, "fc", 128, 256, 128, 32).is_err());
        for tp in [1, 2, 4] {
            assert!(weight_arena_bytes(&c, &full, tp, 256).is_ok());
        }
    }

    #[test]
    fn dflash2_config_load_validates_and_parses_temp_configs() {
        let dir = tempfile::tempdir().unwrap();
        assert!(DFlash2Config::load(dir.path()).is_err());

        let valid_cfg = serde_json::json!({
            "architectures": ["DFlashDraftModel"],
            "hidden_size": 2560,
            "num_hidden_layers": 5,
            "num_attention_heads": 32,
            "num_key_value_heads": 8,
            "head_dim": 128,
            "intermediate_size": 9216,
            "vocab_size": 248320,
            "use_sliding_window": true,
            "sliding_window": 512,
            "dflash_config": {
                "block_size": 16,
                "target_layer_ids": [1, 7, 13, 19, 25],
                "conv_group_size": 8,
                "conv_kernel_size": 4,
                "selector_rank": 64,
                "selector_top_k": 8,
                "mask_token_id": 248070
            }
        });
        std::fs::write(
            dir.path().join("config.json"),
            serde_json::to_vec(&valid_cfg).unwrap(),
        )
        .unwrap();
        let parsed = DFlash2Config::load(dir.path()).unwrap();
        assert_eq!(parsed.block_size, 16);
        assert_eq!(parsed.window, 512);
        assert_eq!(parsed.target_layers, vec![1, 7, 13, 19, 25]);

        // Standalone quantize_config.json must be rejected
        std::fs::write(dir.path().join("quantize_config.json"), b"{}").unwrap();
        assert!(DFlash2Config::load(dir.path()).is_err());
        std::fs::remove_file(dir.path().join("quantize_config.json")).unwrap();

        // Invalid block_size (7) must be rejected
        let mut bad = valid_cfg;
        bad["dflash_config"]["block_size"] = serde_json::json!(7);
        std::fs::write(
            dir.path().join("config.json"),
            serde_json::to_vec(&bad).unwrap(),
        )
        .unwrap();
        assert!(DFlash2Config::load(dir.path()).is_err());
    }

    #[test]
    fn dflash2_sensenova_loop_config_and_taps() {
        let dir = tempfile::tempdir().unwrap();
        let cfg = serde_json::json!({
            "architectures": ["DFlash2DraftModel"],
            "hidden_size": 4096,
            "num_hidden_layers": 5,
            "num_attention_heads": 16,
            "num_key_value_heads": 4,
            "head_dim": 256,
            "intermediate_size": 8192,
            "vocab_size": 248320,
            "use_sliding_window": true,
            "sliding_window": 2048,
            "layer_types": [
                "sliding_attention",
                "sliding_attention",
                "sliding_attention",
                "sliding_attention",
                "full_attention"
            ],
            "target_feature_sources": [3, 27, 51, 54, "final_postnorm"],
            "dflash_config": {
                "block_size": 8,
                "conv_group_size": 16,
                "conv_kernel_size": 2,
                "selector_rank": 256,
                "selector_top_k": 16,
                "target_layer_ids": [3, 27, 51, 54],
                "mask_token_id": 248044
            }
        });
        std::fs::write(
            dir.path().join("config.json"),
            serde_json::to_vec(&cfg).unwrap(),
        )
        .unwrap();
        let parsed = DFlash2Config::load(dir.path()).unwrap();
        assert!(parsed.tap_final_postnorm);
        assert_eq!(parsed.target_layers, vec![3, 27, 51, 54]);
        assert_eq!(parsed.feature_count(), 5);
        assert_eq!(parsed.layer_windows, [2048, 2048, 2048, 2048, 0]);
        assert!(!parsed.all_layers_sliding());

        let target_dir = tempfile::tempdir().unwrap();
        let target_cfg = serde_json::json!({
            "architectures": ["SenseNovaLoopForConditionalGeneration"],
            "text_config": {
                "hidden_size": 4096,
                "num_hidden_layers": 32,
                "num_attention_heads": 16,
                "num_key_value_heads": 4,
                "head_dim": 256,
                "intermediate_size": 12288,
                "vocab_size": 248320,
                "layer_types": (0..32).map(|i| if i % 4 == 3 { "full_attention" } else { "linear_attention" }).collect::<Vec<_>>(),
                "loop_settings": {
                    "start": 4,
                    "end": 28,
                    "eval_count": 2
                },
                "mhc": {
                    "start": 4,
                    "end": 28,
                    "streams": 2,
                    "iterations": 20,
                    "fixed_identity": false
                }
            }
        });
        std::fs::write(
            target_dir.path().join("config.json"),
            serde_json::to_vec(&target_cfg).unwrap(),
        )
        .unwrap();
        let target = ModelConfig::from_dir(target_dir.path()).unwrap();
        assert_eq!(target.execution_plan().len(), 56);
        assert!(parsed.validate_target_taps(&target).is_ok());

        // Interior (non-leave) mHC layer (exec_idx=4 -> phys=4, inside [4..28)) must be rejected.
        let mut interior = parsed.clone();
        interior.target_layers = vec![3, 4, 51, 54];
        assert!(interior.validate_target_taps(&target).is_err());

        // Out-of-range virtual exec_idx must be rejected.
        let mut oob = parsed;
        oob.target_layers = vec![3, 27, 51, 56];
        assert!(oob.validate_target_taps(&target).is_err());

        // Negative target_feature_sources cases must fail closed.
        for bad_sources in [
            serde_json::json!([]),
            serde_json::json!("final_postnorm"),
            serde_json::json!(["final_postnorm", 3, 27, 51, 54]),
            serde_json::json!([3, 27, 51, 54, "unknown_source"]),
            serde_json::json!([3, 27, 50, 54, "final_postnorm"]),
        ] {
            let mut bad = cfg.clone();
            bad["target_feature_sources"] = bad_sources;
            std::fs::write(
                dir.path().join("config.json"),
                serde_json::to_vec(&bad).unwrap(),
            )
            .unwrap();
            assert!(DFlash2Config::load(dir.path()).is_err());
        }

        // Pure W8A16 compressed-tensors drafter must load cleanly.
        let mut w8 = cfg;
        w8["quantization_config"] = serde_json::json!({
            "quant_method": "compressed-tensors",
            "format": "pack-quantized",
            "config_groups": {
                "group_0": {
                    "targets": ["Linear"],
                    "weights": {
                        "num_bits": 8,
                        "type": "int",
                        "symmetric": true,
                        "strategy": "group",
                        "group_size": 64
                    }
                }
            }
        });
        std::fs::write(
            dir.path().join("config.json"),
            serde_json::to_vec(&w8).unwrap(),
        )
        .unwrap();
        assert!(DFlash2Config::load(dir.path()).is_ok());
    }

    #[test]
    fn dflash2_hyper_connection_reduction_resolution_and_overrides() {
        let dir = tempfile::tempdir().unwrap();
        let base_cfg = serde_json::json!({
            "architectures": ["DFlash2DraftModel"],
            "hidden_size": 2048,
            "num_hidden_layers": 5,
            "num_attention_heads": 32,
            "num_key_value_heads": 8,
            "head_dim": 128,
            "intermediate_size": 9216,
            "vocab_size": 248320,
            "use_sliding_window": true,
            "sliding_window": 512,
            "dflash_config": {
                "block_size": 8,
                "target_layer_ids": [19, 23, 27, 31, 35],
                "conv_group_size": 8,
                "conv_kernel_size": 4,
                "selector_rank": 128,
                "selector_top_k": 8,
                "mask_token_id": 248070
            }
        });
        std::fs::write(
            dir.path().join("config.json"),
            serde_json::to_vec(&base_cfg).unwrap(),
        )
        .unwrap();
        let parsed = DFlash2Config::load(dir.path()).unwrap();
        assert_eq!(parsed.target_hidden_reduction, None);

        // The read-out comes from the drafter config alone; the target architecture is never consulted.
        assert_eq!(
            parsed.resolve_target_hidden_reduction(),
            DFlashTargetHiddenReduction::StreamMean
        );

        for (key, val, expected) in [
            (
                "target_hidden_reduction",
                "stream_mean",
                DFlashTargetHiddenReduction::StreamMean,
            ),
            (
                "feature_source",
                "mean",
                DFlashTargetHiddenReduction::StreamMean,
            ),
            (
                "target_hidden_reduction",
                "post_next_hc_mix",
                DFlashTargetHiddenReduction::NextBlockAttnMix,
            ),
            (
                "feature_source",
                "attn_in_next",
                DFlashTargetHiddenReduction::NextBlockAttnMix,
            ),
            (
                "feature_source",
                "attn_mix",
                DFlashTargetHiddenReduction::NextBlockAttnMix,
            ),
        ] {
            let mut cfg = base_cfg.clone();
            cfg["dflash_config"][key] = serde_json::json!(val);
            std::fs::write(
                dir.path().join("config.json"),
                serde_json::to_vec(&cfg).unwrap(),
            )
            .unwrap();
            let loaded = DFlash2Config::load(dir.path()).unwrap();
            assert_eq!(loaded.target_hidden_reduction, Some(expected));
            assert_eq!(loaded.resolve_target_hidden_reduction(), expected);
        }

        let mut bad_cfg = base_cfg;
        bad_cfg["dflash_config"]["feature_source"] = serde_json::json!("bogus_mode");
        std::fs::write(
            dir.path().join("config.json"),
            serde_json::to_vec(&bad_cfg).unwrap(),
        )
        .unwrap();
        assert!(DFlash2Config::load(dir.path()).is_err());
    }

    #[test]
    fn dflash2_hybrid_layer_types_mandatory_bytes_and_config_fail_fast() {
        let dir = tempfile::tempdir().unwrap();
        let base_cfg = serde_json::json!({
            "architectures": ["DFlash2DraftModel"],
            "hidden_size": 4096,
            "num_hidden_layers": 5,
            "num_attention_heads": 16,
            "num_key_value_heads": 4,
            "head_dim": 256,
            "intermediate_size": 8192,
            "vocab_size": 248320,
            "use_sliding_window": true,
            "sliding_window": 2048,
            "layer_types": [
                "sliding_attention",
                "sliding_attention",
                "sliding_attention",
                "sliding_attention",
                "full_attention"
            ],
            "target_feature_sources": [3, 27, 51, 54, "final_postnorm"],
            "dflash_config": {
                "block_size": 8,
                "conv_group_size": 16,
                "conv_kernel_size": 2,
                "selector_rank": 256,
                "selector_top_k": 16,
                "target_layer_ids": [3, 27, 51, 54],
                "mask_token_id": 248044
            }
        });
        std::fs::write(
            dir.path().join("config.json"),
            serde_json::to_vec(&base_cfg).unwrap(),
        )
        .unwrap();
        let hybrid = DFlash2Config::load(dir.path()).unwrap();
        assert!(hybrid.is_hybrid_window());
        assert!(!hybrid.all_layers_sliding());
        assert_eq!(hybrid.sliding_layer_count(), 4);
        assert_eq!(hybrid.full_layer_count(), 1);

        // Hybrid KV at 16,384 pages (262,144 tokens) allocates ring pages for layers 0..3
        // and linear pages only for layer 4 (~1.27 GiB KV vs ~5.00 GiB if all 5 were full).
        let mut all_full = hybrid.clone();
        all_full.window = 0;
        all_full.layer_windows = vec![0; DFLASH2_NUM_LAYERS];
        let hybrid_bytes = mandatory_bytes(&hybrid, &hybrid.model, 1, 262_144, 0).unwrap();
        let full_bytes = mandatory_bytes(&all_full, &all_full.model, 1, 262_144, 0).unwrap();
        let saved_bytes = full_bytes.saturating_sub(hybrid_bytes);
        assert!(
            saved_bytes > 3_500_000_000,
            "expected hybrid KV to save >3.5 GB at 262K capacity, saved={saved_bytes}"
        );

        // Fail fast when `use_sliding_window=true` + `max_window_layers` omits `layer_types`.
        let mut ambiguous = base_cfg.clone();
        ambiguous.as_object_mut().unwrap().remove("layer_types");
        ambiguous["max_window_layers"] = serde_json::json!(4);
        std::fs::write(
            dir.path().join("config.json"),
            serde_json::to_vec(&ambiguous).unwrap(),
        )
        .unwrap();
        assert!(DFlash2Config::load(dir.path()).is_err());

        // Fail fast when `layer_types` requests `sliding_attention` with `use_sliding_window=false`.
        let mut mismatched = base_cfg;
        mismatched["use_sliding_window"] = serde_json::json!(false);
        std::fs::write(
            dir.path().join("config.json"),
            serde_json::to_vec(&mismatched).unwrap(),
        )
        .unwrap();
        assert!(DFlash2Config::load(dir.path()).is_err());
    }

    #[test]
    fn dflash_v1_config_parsing_and_layer_causality() {
        let dir = tempfile::tempdir().unwrap();
        let v1_cfg = serde_json::json!({
            "architectures": ["DFlashDraftModel"],
            "hidden_size": 2048,
            "num_hidden_layers": 6,
            "num_attention_heads": 32,
            "num_key_value_heads": 8,
            "head_dim": 128,
            "intermediate_size": 6144,
            "vocab_size": 248320,
            "use_sliding_window": true,
            "sliding_window": 4096,
            "layer_types": [
                "sliding_attention",
                "sliding_attention",
                "sliding_attention",
                "sliding_attention",
                "sliding_attention",
                "full_attention"
            ],
            "rope_parameters": { "rope_theta": 10000000, "rope_type": "default" },
            "dflash_config": {
                "block_size": 16,
                "mask_token_id": 248077,
                "target_layer_ids": [1, 6, 11, 16, 22, 27, 32, 37]
            }
        });
        std::fs::write(
            dir.path().join("config.json"),
            serde_json::to_vec(&v1_cfg).unwrap(),
        )
        .unwrap();
        let cfg = DFlash2Config::load(dir.path()).unwrap();
        assert_eq!(cfg.num_layers(), 6);
        assert_eq!(cfg.feature_count(), 8);
        assert!(!cfg.has_conv());
        assert!(!cfg.has_selector());
        assert_eq!(cfg.top_k, 1);
        assert!(cfg.is_hybrid_window());
        assert_eq!(cfg.sliding_layer_count(), 5);
        assert_eq!(cfg.full_layer_count(), 1);
        assert_eq!(
            cfg.layer_is_causal,
            vec![true, true, true, true, true, false]
        );
        assert!(mandatory_bytes(&cfg, &cfg.model, 1, 8192, 0).is_ok());

        // Explicit `is_causal: false` overrides sliding_attention default causality.
        let mut explicit_nc = v1_cfg.clone();
        explicit_nc["is_causal"] = serde_json::json!(false);
        std::fs::write(
            dir.path().join("config.json"),
            serde_json::to_vec(&explicit_nc).unwrap(),
        )
        .unwrap();
        let cfg_nc = DFlash2Config::load(dir.path()).unwrap();
        assert_eq!(cfg_nc.layer_is_causal, vec![false; 6]);

        // Explicit `is_causal: true` makes all layers causal (matching SGLang).
        let mut explicit_c = v1_cfg.clone();
        explicit_c["is_causal"] = serde_json::json!(true);
        std::fs::write(
            dir.path().join("config.json"),
            serde_json::to_vec(&explicit_c).unwrap(),
        )
        .unwrap();
        let cfg_c = DFlash2Config::load(dir.path()).unwrap();
        assert_eq!(cfg_c.layer_is_causal, vec![true; 6]);

        // Speculators `sliding_window_non_causal: true` disables default causality on sliding layers.
        let mut sw_nc = v1_cfg.clone();
        sw_nc["sliding_window_non_causal"] = serde_json::json!(true);
        std::fs::write(
            dir.path().join("config.json"),
            serde_json::to_vec(&sw_nc).unwrap(),
        )
        .unwrap();
        let cfg_sw_nc = DFlash2Config::load(dir.path()).unwrap();
        assert_eq!(cfg_sw_nc.layer_is_causal, vec![false; 6]);

        // `with_block_size_override` accepts 8/16 <= checkpoint block_size and rejects larger/invalid.
        assert_eq!(
            cfg.clone()
                .with_block_size_override(Some(8))
                .unwrap()
                .block_size,
            8
        );
        assert_eq!(
            cfg.clone()
                .with_block_size_override(Some(16))
                .unwrap()
                .block_size,
            16
        );
        assert!(cfg.clone().with_block_size_override(Some(12)).is_err());
        let bs8 = cfg.clone().with_block_size_override(Some(8)).unwrap();
        assert!(bs8.with_block_size_override(Some(16)).is_err());

        // High feature_count (16 taps @ h=5120) scales scratch cleanly past 32 MiB.
        let mut wide = cfg.clone();
        wide.model.hidden_size = 5120;
        wide.target_layers = (0..16).collect();
        assert!(dflash_scratch_bytes(&wide) > 48 * 1024 * 1024);

        // DFlash2DraftModel still requires conv + selector config.
        let mut bad_dflash2 = v1_cfg;
        bad_dflash2["architectures"] = serde_json::json!(["DFlash2DraftModel"]);
        std::fs::write(
            dir.path().join("config.json"),
            serde_json::to_vec(&bad_dflash2).unwrap(),
        )
        .unwrap();
        assert!(DFlash2Config::load(dir.path()).is_err());
    }

    #[test]
    fn dflash2_muse_glimmer_1_5_6656_config_parses() {
        let dir = tempfile::tempdir().unwrap();
        let mg_cfg = serde_json::json!({
            "architectures": ["DFlash2DraftModel"],
            "model_type": "qwen3",
            "hidden_size": 6656,
            "intermediate_size": 19968,
            "num_hidden_layers": 5,
            "num_attention_heads": 32,
            "num_key_value_heads": 8,
            "head_dim": 128,
            "rms_norm_eps": 1e-5,
            "rope_parameters": {
                "rope_theta": 500000.0,
                "rope_type": "default"
            },
            "vocab_size": 202048,
            "max_position_embeddings": 1048576,
            "hidden_act": "silu",
            "attention_bias": false,
            "tie_word_embeddings": false,
            "is_causal": false,
            "num_target_layers": 52,
            "dflash_config": {
                "block_size": 16,
                "mask_token_id": 201818,
                "target_layer_ids": [1, 13, 25, 37, 49],
                "conv_kernel_size": 2,
                "conv_group_size": 16,
                "selector_rank": 256,
                "selector_top_k": 16
            },
            "sliding_window": 2048,
            "use_sliding_window": true,
            "layer_types": [
                "sliding_attention",
                "sliding_attention",
                "sliding_attention",
                "sliding_attention",
                "sliding_attention"
            ]
        });
        std::fs::write(
            dir.path().join("config.json"),
            serde_json::to_vec(&mg_cfg).unwrap(),
        )
        .unwrap();
        let cfg = DFlash2Config::load(dir.path()).unwrap();
        assert_eq!(cfg.model.hidden_size, 6656);
        assert_eq!(cfg.model.head_dim, 128);
        assert_eq!(cfg.block_size, 16);
        assert_eq!(cfg.target_layers, vec![1, 13, 25, 37, 49]);
        assert_eq!(cfg.taps, 2);
        assert_eq!(cfg.group, 16);
        assert_eq!(cfg.selector_rank, 256);
        assert_eq!(cfg.top_k, 16);
        assert_eq!(cfg.window, 2048);
        assert_eq!(cfg.mask_token, 201818);
    }

    #[test]
    fn dflash_v1_adaptive_top_k_and_softmax_confs() {
        let dir = tempfile::tempdir().unwrap();
        let v1_cfg = serde_json::json!({
            "architectures": ["DFlashDraftModel"],
            "block_size": 16,
            "hidden_size": 2048,
            "intermediate_size": 6144,
            "num_attention_heads": 16,
            "num_key_value_heads": 4,
            "head_dim": 128,
            "num_hidden_layers": 6,
            "vocab_size": 248320,
            "rms_norm_eps": 1e-6,
            "rope_theta": 1000000.0,
            "dflash_config": {
                "block_size": 16,
                "mask_token_id": 248070,
                "target_layer_ids": [0, 8, 16, 24, 32, 39]
            }
        });
        std::fs::write(
            dir.path().join("config.json"),
            serde_json::to_vec(&v1_cfg).unwrap(),
        )
        .unwrap();
        let cfg = DFlash2Config::load(dir.path()).unwrap();
        assert_eq!(cfg.top_k, 1);
        assert_eq!(cfg.max_runtime_top_k(), 8);
        assert_eq!(cfg.clone().with_adaptive_v1_top_k(true).top_k, 8);
        assert_eq!(
            cfg.clone()
                .with_adaptive_v1_top_k(true)
                .with_adaptive_v1_top_k(false)
                .top_k,
            1
        );
        let mut dflash2_like = cfg.clone();
        dflash2_like.selector_rank = 64;
        dflash2_like.top_k = 16;
        assert_eq!(dflash2_like.clone().with_adaptive_v1_top_k(false).top_k, 16);
        assert_eq!(dflash2_like.max_runtime_top_k(), 16);

        // Domino / shift_label checkpoints are explicitly rejected rather than mis-loaded.
        let mut domino = v1_cfg.clone();
        domino["projector_type"] = serde_json::json!("domino");
        std::fs::write(
            dir.path().join("config.json"),
            serde_json::to_vec(&domino).unwrap(),
        )
        .unwrap();
        assert!(DFlash2Config::load(dir.path()).is_err());

        let mut shift_lbl = v1_cfg.clone();
        shift_lbl["shift_label"] = serde_json::json!(true);
        std::fs::write(
            dir.path().join("config.json"),
            serde_json::to_vec(&shift_lbl).unwrap(),
        )
        .unwrap();
        assert!(DFlash2Config::load(dir.path()).is_err());

        #[cfg(feature = "cuda")]
        {
            let (ids, confs) = DFlash2Rank::top1_ids_and_softmax_confs(
                &[5, 6, 7, 8],
                &[2.0, 2.0, 10.0, 0.0],
                2,
                2,
            );
            assert_eq!(ids, vec![5, 7]);
            assert!((confs[0] - 0.5).abs() < 1e-4);
            assert!(confs[1] > 0.999);
            let (ids1, confs1) =
                DFlash2Rank::top1_ids_and_softmax_confs(&[3, 4], &[1.0, 2.0], 2, 1);
            assert_eq!(ids1, vec![3, 4]);
            assert_eq!(confs1, vec![1.0, 1.0]);

            // Host lattice walk (`selector_rank > 256` fallback) computes step confidences
            // from the active predecessor row at each slot.
            // k=2, n=2:
            // slot 0, pred 0: [1.0, 2.0] -> winner 1 (id 11), conf = 1 / (exp(-1) + 1)
            // slot 1, pred 1: [0.0, 10.0] -> winner 1 (id 21), conf > 0.999
            let scores = [
                1.0, 2.0, // slot 0, pred 0 -> winner 1
                9.0, 0.0, // slot 0, pred 1 (unused)
                5.0, 0.0, // slot 1, pred 0 (unused because slot 0 winner == 1)
                0.0, 10.0, // slot 1, pred 1 (used because slot 0 winner == 1)
            ];
            let (walk_ids, walk_confs) =
                DFlash2Rank::walk_greedy_edges_and_confs(&scores, &[10, 11, 20, 21], 2, 2);
            assert_eq!(walk_ids, vec![11, 21]);
            let expected_conf0 = 1.0f32 / ((-1.0f32).exp() + 1.0);
            assert!((walk_confs[0] - expected_conf0).abs() < 1e-4);
            assert!(walk_confs[1] > 0.999);
        }

        // `layer_types` with `"sliding_attention"` + `dflash_config.swa_window_size` (even when
        // top-level `sliding_window` is `null` and `use_sliding_window` is omitted) and
        // `dflash_config.causal` are accepted.
        let mut swa_cfg = v1_cfg;
        swa_cfg["sliding_window"] = serde_json::Value::Null;
        swa_cfg["is_causal"] = serde_json::Value::Null;
        swa_cfg["layer_types"] = serde_json::json!([
            "sliding_attention",
            "sliding_attention",
            "sliding_attention",
            "sliding_attention",
            "sliding_attention",
            "full_attention"
        ]);
        swa_cfg["dflash_config"]["swa_window_size"] = serde_json::json!(1024);
        swa_cfg["dflash_config"]["causal"] = serde_json::json!(true);
        std::fs::write(
            dir.path().join("config.json"),
            serde_json::to_vec(&swa_cfg).unwrap(),
        )
        .unwrap();
        let parsed_swa = DFlash2Config::load(dir.path()).unwrap();
        assert_eq!(parsed_swa.window, 1024);
        assert_eq!(
            parsed_swa.layer_windows,
            vec![1024, 1024, 1024, 1024, 1024, 0]
        );
        assert_eq!(parsed_swa.layer_is_causal, vec![true; 6]);
    }
}

#[cfg(all(test, feature = "cuda"))]
#[path = "dflash_tests.rs"]
mod tests;
