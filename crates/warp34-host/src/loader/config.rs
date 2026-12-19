use super::*;

#[path = "config_rules.rs"]
mod config_rules;
pub use config_rules::{
    CompressedTensorRules, HADAMARD_BLOCK_16, HADAMARD_BLOCK_64, HADAMARD_BLOCK_128,
    HADAMARD_BLOCK_512, SUPPORTED_HADAMARD_BLOCKS, SUPPORTED_MARLIN_U4_GROUP_SIZES,
    is_valid_hadamard_block_for_dim,
};

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum QuantScheme {
    Unquantized,
    CompressedTensors {
        num_bits: usize,
        /// `0` denotes per-channel quantization (`group_size == size_k`, `group_blocks == -1`).
        group_size: usize,
        symmetric: bool,
        /// Half-integer 2-bit symmetric offset (`observer_kwargs.code_offset == 0.5`):
        /// decodes `q in {0, 1, 2, 3}` as `(q - 1.5) * scale` instead of `(q - 2) * scale`.
        code_offset_half: bool,
        ignore: Vec<String>,
        rules: Option<std::sync::Arc<CompressedTensorRules>>,
    },
    Gptq {
        bits: usize,
        /// `0` denotes per-channel quantization (`group_size == -1`).
        group_size: usize,
        sym: bool,
        desc_act: bool,
    },
    Awq {
        bits: usize,
        group_size: usize,
        zero_point: bool,
    },
    AutoRound {
        bits: usize,
        /// `0` denotes per-channel quantization (`group_size == -1`).
        group_size: usize,
        sym: bool,
        awq_packing: bool,
    },
}

impl QuantScheme {
    pub fn bits(&self) -> usize {
        match self {
            Self::Unquantized => 0,
            Self::CompressedTensors { num_bits, .. } => *num_bits,
            Self::Gptq { bits, .. } | Self::Awq { bits, .. } | Self::AutoRound { bits, .. } => {
                *bits
            }
        }
    }

    /// Raw configured group size (`0` for channelwise `W8A16` or `Unquantized`).
    pub fn raw_group_size(&self) -> usize {
        match self {
            Self::Unquantized => 0,
            Self::CompressedTensors { group_size, .. }
            | Self::Gptq { group_size, .. }
            | Self::Awq { group_size, .. }
            | Self::AutoRound { group_size, .. } => *group_size,
        }
    }

    pub fn is_channelwise(&self) -> bool {
        self.bits() > 0 && self.raw_group_size() == 0
    }

    pub fn group_size_or(&self, fallback: usize) -> usize {
        let g = self.raw_group_size();
        if g == 0 { fallback } else { g }
    }

    /// Returns `true` when this scheme uses symmetric half-integer 2-bit codes
    /// (`observer_kwargs.code_offset == 0.5`: `q in {0, 1, 2, 3} -> {-1.5, -0.5, +0.5, +1.5}`).
    #[inline]
    pub fn u2_code_offset_half(&self) -> bool {
        matches!(
            self,
            Self::CompressedTensors {
                num_bits: 2,
                symmetric: true,
                code_offset_half: true,
                ..
            }
        )
    }

    pub fn is_awq_packing(&self) -> bool {
        matches!(
            self,
            Self::Awq { .. }
                | Self::AutoRound {
                    awq_packing: true,
                    ..
                }
        )
    }

    pub fn expects_zero_points(&self) -> bool {
        matches!(
            self,
            Self::CompressedTensors {
                symmetric: false,
                ..
            } | Self::Awq {
                zero_point: true,
                ..
            } | Self::AutoRound {
                sym: false,
                awq_packing: true,
                ..
            }
        )
    }

    /// Returns the group size if this scheme uses symmetric 4-bit `U4B8` packing
    /// (`Gptq`, `AutoRound`, or `CompressedTensors`).
    pub fn symmetric_gptq_u4_group_size(&self) -> Option<usize> {
        match self {
            Self::CompressedTensors {
                num_bits: 4,
                group_size,
                symmetric: true,
                ..
            }
            | Self::Gptq {
                bits: 4,
                group_size,
                sym: true,
                ..
            }
            | Self::AutoRound {
                bits: 4,
                group_size,
                sym: true,
                awq_packing: false,
            } if *group_size > 0 => Some(*group_size),
            _ => None,
        }
    }

    /// Returns the group size if this scheme uses symmetric 2-bit (`U2B2`) or 4-bit (`U4B8`)
    /// packing compatible with `ExpertPackLayout` (where `U2B2` is dilated losslessly to `U4B8`).
    pub fn symmetric_gptq_u2_or_u4_group_size(&self) -> Option<usize> {
        match self {
            Self::CompressedTensors {
                num_bits: 2 | 4,
                group_size,
                symmetric: true,
                ..
            } if *group_size > 0 => Some(*group_size),
            _ => self.symmetric_gptq_u4_group_size(),
        }
    }
}

/// High-level transformer model family used to dispatch family-specific norms,
/// attention geometry (SWA/iRoPE), weight naming, and output/tool parsing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ModelFamily {
    Qwen3_5,
    Qwen3Vl,
    Qwen4Exp,
    MuseGlimmer,
}

impl ModelFamily {
    pub fn from_config(model_type: &str, architectures: &[String]) -> Self {
        if matches!(model_type, "muse_glimmer" | "muse_glimmer_text")
            || architectures.iter().any(|a| {
                matches!(
                    a.as_str(),
                    "MuseGlimmerForConditionalGeneration" | "MuseGlimmerForCausalLM"
                )
            })
        {
            return Self::MuseGlimmer;
        }
        if matches!(model_type, "qwen4_exp" | "qwen4_exp_text")
            || architectures.iter().any(|a| {
                matches!(
                    a.as_str(),
                    "Qwen4ExpForConditionalGeneration"
                        | "Qwen4ExpForCausalLM"
                        | "Qwen4MoeForConditionalGeneration"
                        | "Qwen4MoeForCausalLM"
                        | "Qwen4ForConditionalGeneration"
                        | "Qwen4ForCausalLM"
                )
            })
        {
            return Self::Qwen4Exp;
        }
        if matches!(model_type, "qwen3_vl" | "qwen3_vl_text")
            || architectures
                .iter()
                .any(|a| a == "Qwen3VLForConditionalGeneration")
        {
            return Self::Qwen3Vl;
        }
        Self::Qwen3_5
    }

    pub const fn is_qwen(self) -> bool {
        matches!(self, Self::Qwen3_5 | Self::Qwen3Vl | Self::Qwen4Exp)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LayerKind {
    LinearAttention,
    FullAttention,
}

/// Shared-weight looped execution settings (e.g. `SenseNova-Loop-9B`): physical layers
/// `[start..end)` execute `eval_count` times with independent per-visit KV/GDN cache slots.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LoopSettings {
    pub start: usize,
    pub end: usize,
    pub eval_count: usize,
}

/// Manifold-Constrained Hyper-Connections (`mhc`) settings on physical layers `[start..end)`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MhcConfig {
    pub start: usize,
    pub end: usize,
    pub streams: usize,
    pub iterations: usize,
    pub fixed_identity: bool,
    pub pre_scale: f32,
}

/// High-level checkpoint family used to select the execution engine, CUDA kernel warmup plan,
/// CLI subcommand compatibility, and enabled HTTP REST routes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ModelKind {
    /// Autoregressive / multimodal language model (`Qwen3.5` / `Qwen3.6` / `Qwen3.8` / `Qwen3-VL`).
    Llm,
    /// Decision / scoring model (`decision_config.json`, `readout.safetensors`, or noncausal decision config).
    Decision,
    /// Diffusion / flow-matching image generation & editing pipeline (`model_index.json` / `QwenImage21Pipeline`).
    Image,
}

impl ModelKind {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Llm => "llm",
            Self::Decision => "decision",
            Self::Image => "image",
        }
    }

    pub const fn is_image(self) -> bool {
        matches!(self, Self::Image)
    }

    pub const fn is_llm_family(self) -> bool {
        matches!(self, Self::Llm | Self::Decision)
    }

    pub const fn supports_chat_and_completions(self) -> bool {
        matches!(self, Self::Llm | Self::Decision)
    }

    pub const fn supports_images_api(self) -> bool {
        matches!(self, Self::Image)
    }

    /// Detects the checkpoint family from directory metadata (`model_index.json` vs `config.json`
    /// and `decision_config.json` / `readout.safetensors`) without loading weights or initializing CUDA.
    pub fn detect_dir(dir: &Path) -> io::Result<Self> {
        let model_index = dir.join("model_index.json");
        let config_json = dir.join("config.json");
        if crate::qwen_image::QwenImage21PipelineConfig::is_pipeline_dir(dir) {
            let text = fs::read_to_string(&model_index)?;
            let root: Json = serde_json::from_str(&text).map_err(|e| {
                io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("bad model_index.json: {e}"),
                )
            })?;
            let cls = root
                .get("_class_name")
                .and_then(|v| v.as_str())
                .unwrap_or("");
            if cls == "QwenImage21Pipeline" {
                return Ok(Self::Image);
            }
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "unsupported pipeline _class_name='{}' (expected 'QwenImage21Pipeline')",
                    sanitize_diag(cls)
                ),
            ));
        }
        if config_json.is_file() {
            if dir.join("decision_config.json").is_file()
                || dir.join("readout.safetensors").is_file()
            {
                return Ok(Self::Decision);
            }
            let text = fs::read_to_string(&config_json)?;
            let root: Json = serde_json::from_str(&text).map_err(|e| {
                io::Error::new(io::ErrorKind::InvalidData, format!("bad config.json: {e}"))
            })?;
            let has_noncausal_layer = root
                .get("text_config")
                .unwrap_or(&root)
                .get("layer_types")
                .and_then(|v| v.as_array())
                .is_some_and(|arr| {
                    arr.iter()
                        .any(|x| x.as_str() == Some("noncausal_full_attention"))
                });
            let is_decision = has_noncausal_layer
                || root
                    .get("noncausal_full_attention")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(false)
                || root
                    .get("prefix_bidir")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(false)
                || root.get("decision_type").is_some()
                || root.get("decision_config").is_some();
            return Ok(if is_decision {
                Self::Decision
            } else {
                Self::Llm
            });
        }
        Err(io::Error::new(
            io::ErrorKind::NotFound,
            format!(
                "model directory '{}' has neither config.json nor model_index.json",
                dir.display()
            ),
        ))
    }
}

#[derive(Clone, Debug, Default)]
pub struct DecisionConfigMeta {
    pub decision_type: Option<String>,
    pub decision_temperature: Option<f64>,
}

/// Normalizes the Qwen4 generation's `model_type` aliases onto the existing
/// `qwen4_exp` (Qwen3.8-Flash-Next) config family, mirroring vLLM's load-time
/// adapter (`transformers_utils/config.py`, PR #71659) and llama.cpp's arch
/// mapping (PR #33626).
///
/// Qwen4 MoE (`qwen4_moe`) is architecturally identical to Qwen4Exp, so it is
/// rewritten to `qwen4_exp` and reuses the same HC / QSA / PLE / tiered-MoE
/// path. Dense Qwen4 (`qwen4`) is Qwen4Exp minus MoE and PLE; it is rewritten
/// to the same family and distinguished at runtime by `num_experts == 0`
/// (dense SwiGLU FFN) and empty `ple_layer_ids`, exactly as llama.cpp's
/// `qwen4exp` dense-FFN fallback. The nested `text_config` / `vision_config`
/// `model_type` values (`qwen4_moe_text`, `qwen4_vision`, ...) are not gated
/// here: the text body is read through `text_config` and the vision tower is
/// deserialized field-wise, so only the effective backbone type matters.
pub fn normalize_qwen4_model_type(kind: &str) -> String {
    match kind {
        "qwen4_moe" | "qwen4" => "qwen4_exp".to_string(),
        "qwen4_moe_text" | "qwen4_text" => "qwen4_exp_text".to_string(),
        other => other.to_string(),
    }
}

#[derive(Clone, Debug)]
pub struct ModelConfig {
    pub architectures: Vec<String>,
    pub model_type: String,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub vocab_size: usize,
    pub max_position_embeddings: Option<usize>,
    pub rms_norm_eps: f32,
    /// Post-sublayer RMSNorm epsilon for sandwich-norm models (`MuseGlimmer`: `1e-8`).
    /// Equal to `rms_norm_eps` for models without distinct post-norm eps.
    pub post_norm_eps: f32,
    /// Post-QK-norm query pre-scale (`1.0` for Qwen; `3.87` for `MuseGlimmer`).
    pub qk_scale_factor: f32,
    /// Final logit pre-multiplier (`1.0` for Qwen; `0.196116...` for `MuseGlimmer`).
    pub output_multiplier: f32,
    /// Optional final logit tanh softcap (`cap * tanh(logits / cap)`).
    pub final_logit_softcapping: Option<f32>,
    pub rope_theta: f32,
    /// Optional per-layer RoPE base theta (`0.0` = NoPE, empty = uniform `rope_theta`).
    pub layer_rope_thetas: Vec<f32>,
    /// Per-layer sliding window size (`0` = global attention, empty = all global).
    pub layer_windows: Vec<usize>,
    pub rotary_dim: usize,
    pub mrope_section: [usize; 3],
    /// YaRN RoPE scaling (`1.0` = disabled / standard RoPE).
    pub yarn_factor: f32,
    pub yarn_low: f32,
    pub yarn_inv_span: f32,
    pub yarn_mscale: f32,
    pub tie_word_embeddings: bool,
    pub attn_output_gate: bool,
    pub linear_num_key_heads: usize,
    pub linear_num_value_heads: usize,
    pub linear_key_head_dim: usize,
    pub linear_value_head_dim: usize,
    pub linear_conv_kernel_dim: usize,
    pub layer_types: Vec<LayerKind>,
    pub num_experts: usize,
    pub num_experts_per_tok: usize,
    pub moe_intermediate_size: usize,
    pub shared_expert_intermediate_size: usize,
    pub norm_topk_prob: bool,
    pub scoring_func: String,
    pub mlp_only_layers: Vec<usize>,
    pub vision_config: Option<crate::vision::VisionConfig>,
    pub mtp_num_hidden_layers: usize,
    pub mtp_use_dedicated_embeddings: bool,
    pub dflash_block_size: Option<usize>,
    pub dflash_target_layer_ids: Vec<usize>,
    pub eos_token_ids: Vec<i32>,
    pub quant: QuantScheme,
    pub decision_meta: DecisionConfigMeta,
    pub noncausal_full_attention: bool,
    pub prefix_bidir: bool,
    /// Non-overlapping midloop recurrence specifications `(start_layer, end_layer, passes)`.
    pub midloop: Vec<(usize, usize, usize)>,
    /// Shared-weight looped transformer execution plan (`SenseNova-Loop`).
    pub loop_settings: Option<LoopSettings>,
    /// Manifold-Constrained Hyper-Connections (`mhc`) residual routing (`SenseNova-Loop`).
    pub mhc: Option<MhcConfig>,
    // Qwen 3.8 Flash-Next (`qwen4_exp`) extensions:
    pub hc_count: usize,
    pub hc_lowrank: usize,
    /// 1-based layer IDs from `config.json` (`ple_layer_ids`, e.g. `[2]` -> 0-based `layer_idx == 1`).
    pub ple_layer_ids: Vec<usize>,
    pub ple_embed_dim: usize,
    pub ple_conv_kernel_size: usize,
    pub ngram_size: usize,
    pub heads_per_ngram: usize,
    pub ngram_vocab_size_base: usize,
    pub make_ngram_vocab_size_divisible_by: usize,
    pub split_ngram_parts: usize,
    pub ple_embedding_dtype: Option<String>,
    pub ple_seed: u64,
    pub indexer_n_heads: usize,
    pub indexer_kv_heads: usize,
    pub indexer_head_dim: usize,
    pub indexer_budget: usize,
    pub indexer_compress_ratio: usize,
    pub output_gate_type: String,
    pub vision_preprocessor: crate::vision::VisionPreprocessorConfig,
    /// Planner-resolved MoE residency override (`Some(false)` = resident VRAM MoE,
    /// `Some(true)` = tiered `HotExpertCache` + `HostExpertStore`, `None` = standalone fallback).
    pub tiered_moe_override: Option<bool>,
}

impl ModelConfig {
    pub fn from_dir(dir: &Path) -> io::Result<Self> {
        let cfg_text = fs::read_to_string(dir.join("config.json"))?;
        let root: Json = serde_json::from_str(&cfg_text).map_err(|e| {
            io::Error::new(io::ErrorKind::InvalidData, format!("bad config.json: {e}"))
        })?;
        // This is the target-model loader. Drafter callers explicitly opt into
        // windowed attention through from_drafter_json, never artifact metadata.
        let mut cfg = Self::from_json(&root)?;
        let gen_path = dir.join("generation_config.json");
        if gen_path.is_file() {
            let gen_text = fs::read_to_string(&gen_path).map_err(|e| {
                io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("read {}: {e}", gen_path.display()),
                )
            })?;
            let gen_json: Json = serde_json::from_str(&gen_text).map_err(|e| {
                io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("bad {}: {e}", gen_path.display()),
                )
            })?;
            if let Some(eos) = gen_json.get("eos_token_id") {
                let mut push_eos = |id: i64| {
                    if let Ok(tid) = i32::try_from(id)
                        && tid >= 0
                        && (tid as usize) < cfg.vocab_size
                        && !cfg.eos_token_ids.contains(&tid)
                    {
                        cfg.eos_token_ids.push(tid);
                    }
                };
                if let Some(id) = eos.as_i64() {
                    push_eos(id);
                } else if let Some(arr) = eos.as_array() {
                    for x in arr {
                        if let Some(id) = x.as_i64() {
                            push_eos(id);
                        }
                    }
                }
            }
        }
        cfg.vision_preprocessor = crate::vision::VisionPreprocessorConfig::from_model_dir(
            dir,
            cfg.vision_config.as_ref(),
        );
        let tc = root.get("text_config").unwrap_or(&root);
        if root.get("quantization_config").is_none_or(Json::is_null)
            && tc.get("quantization_config").is_none_or(Json::is_null)
            && let Some(standalone_qcfg) = [
                "quantize_config.json",
                "quant_config.json",
                "quantization_config.json",
            ]
            .into_iter()
            .map(|name| dir.join(name))
            .find(|p| p.exists())
        {
            let qtext = fs::read_to_string(&standalone_qcfg).map_err(|e| {
                io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("read {}: {e}", standalone_qcfg.display()),
                )
            })?;
            let mut qjson: Json = serde_json::from_str(&qtext).map_err(|e| {
                io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("bad {}: {e}", standalone_qcfg.display()),
                )
            })?;
            if let Some(obj) = qjson.as_object_mut() {
                if !obj.contains_key("bits")
                    && let Some(b) = obj.get("w_bit").cloned()
                {
                    obj.insert("bits".to_string(), b);
                }
                if !obj.contains_key("group_size")
                    && let Some(g) = obj.get("q_group_size").cloned()
                {
                    obj.insert("group_size".to_string(), g);
                }
                if !obj.contains_key("quant_method") {
                    if obj.contains_key("zero_point") {
                        obj.insert("quant_method".to_string(), Json::String("awq".into()));
                    } else if obj.contains_key("bits") || obj.contains_key("group_size") {
                        obj.insert("quant_method".to_string(), Json::String("gptq".into()));
                    } else {
                        return Err(io::Error::new(
                            io::ErrorKind::InvalidData,
                            format!(
                                "unrecognized standalone {} (missing 'bits', 'group_size', or 'zero_point')",
                                standalone_qcfg.display()
                            ),
                        ));
                    }
                }
            }
            cfg.quant = Self::parse_quant(Some(&qjson))?;
        }
        if dir.join("joint_config.json").is_file() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "unsupported decision checkpoint (joint_config.json / PPLX v1.2 joint-question-inline-readout-v1 is deferred)",
            ));
        }
        let dcfg_path = dir.join("decision_config.json");
        if dcfg_path.is_file() {
            let dtext = fs::read_to_string(&dcfg_path).map_err(|e| {
                io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("read {}: {e}", dcfg_path.display()),
                )
            })?;
            let djson: Json = serde_json::from_str(&dtext).map_err(|e| {
                io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("bad {}: {e}", dcfg_path.display()),
                )
            })?;
            cfg.apply_decision_config_json(&djson)?;
        }
        Ok(cfg)
    }

    pub(crate) fn parse_midloop_specs(
        val: &Json,
        num_hidden_layers: usize,
    ) -> io::Result<Vec<(usize, usize, usize)>> {
        let mut specs = Vec::new();
        if let Some(arr) = val.as_array() {
            specs.reserve(arr.len());
            for entry in arr {
                let triple = entry.as_array().filter(|a| a.len() == 3).ok_or_else(|| {
                    io::Error::new(
                        io::ErrorKind::InvalidData,
                        "invalid midloop entry: expected [start_layer, end_layer, passes]",
                    )
                })?;
                let a = triple[0].as_u64().ok_or_else(|| {
                    io::Error::new(io::ErrorKind::InvalidData, "invalid midloop start_layer")
                })? as usize;
                let b = triple[1].as_u64().ok_or_else(|| {
                    io::Error::new(io::ErrorKind::InvalidData, "invalid midloop end_layer")
                })? as usize;
                let passes = triple[2].as_u64().ok_or_else(|| {
                    io::Error::new(io::ErrorKind::InvalidData, "invalid midloop passes")
                })? as usize;
                specs.push((a, b, passes));
            }
        } else if let Some(obj) = val.as_object() {
            let strategy = obj
                .get("strategy")
                .and_then(|v| v.as_str())
                .unwrap_or("euler");
            let conv = obj.get("conv").and_then(|v| v.as_str()).unwrap_or("A");
            let n_gate = obj.get("n_gate").and_then(|v| v.as_u64()).unwrap_or(0);
            let n_lora = obj.get("n_lora").and_then(|v| v.as_u64()).unwrap_or(0);
            if !strategy.eq_ignore_ascii_case("euler")
                || !conv.eq_ignore_ascii_case("A")
                || n_gate != 0
                || n_lora != 0
            {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "unsupported midloop recurrence configuration (expected parameter-free euler conv='A')",
                ));
            }
            let passes = obj.get("passes").and_then(|v| v.as_u64()).unwrap_or(1) as usize;
            if let Some(blocks) = obj.get("blocks").and_then(|v| v.as_array()) {
                for blk in blocks {
                    let pair = blk.as_array().filter(|a| a.len() == 2).ok_or_else(|| {
                        io::Error::new(
                            io::ErrorKind::InvalidData,
                            "invalid midloop.blocks entry: expected [start_layer, end_layer]",
                        )
                    })?;
                    let a = pair[0].as_u64().ok_or_else(|| {
                        io::Error::new(io::ErrorKind::InvalidData, "invalid midloop start_layer")
                    })? as usize;
                    let b = pair[1].as_u64().ok_or_else(|| {
                        io::Error::new(io::ErrorKind::InvalidData, "invalid midloop end_layer")
                    })? as usize;
                    specs.push((a, b, passes));
                }
            } else if let (Some(a), Some(b)) = (
                obj.get("a").and_then(|v| v.as_u64()),
                obj.get("b").and_then(|v| v.as_u64()),
            ) {
                specs.push((a as usize, b as usize, passes));
            } else {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "invalid midloop object: expected 'blocks' or ('a', 'b')",
                ));
            }
        } else {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "invalid midloop config: expected array of [start_layer, end_layer, passes] triples or object",
            ));
        }
        for &(a, b, passes) in &specs {
            if passes < 1 || a > b || b >= num_hidden_layers {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!(
                        "invalid midloop triple [{a}, {b}, {passes}] for num_hidden_layers={num_hidden_layers}"
                    ),
                ));
            }
        }
        specs.sort_by_key(|&(a, _, _)| a);
        for w in specs.windows(2) {
            if w[0].1 >= w[1].0 {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!(
                        "overlapping midloop ranges [{}, {}] and [{}, {}]",
                        w[0].0, w[0].1, w[1].0, w[1].1
                    ),
                ));
            }
        }
        Ok(specs)
    }

    pub fn apply_decision_config_json(&mut self, dc: &Json) -> io::Result<()> {
        if let Some(fv) = dc.get("format_version").and_then(|v| v.as_u64())
            && fv >= 2
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "unsupported decision_config.json format_version={fv} (PPLX v1.2 joint-question-inline-readout-v1 is deferred)"
                ),
            ));
        }
        if let Some(fid) = dc.get("format_id").and_then(|v| v.as_str())
            && fid.eq_ignore_ascii_case("joint-question-inline-readout-v1")
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "unsupported decision_config.json format_id='joint-question-inline-readout-v1' (PPLX v1.2 is deferred)",
            ));
        }
        if let Some(am) = dc.get("attention_mode").and_then(|v| v.as_str()) {
            if am.eq_ignore_ascii_case("noncausal_full_attention") {
                self.noncausal_full_attention = true;
            } else if am.eq_ignore_ascii_case("prefix_bidir") {
                self.prefix_bidir = true;
            }
        }
        if let Some(nc) = dc.get("noncausal_full_attention").and_then(|v| v.as_bool()) {
            self.noncausal_full_attention = nc;
        }
        if let Some(pb) = dc.get("prefix_bidir").and_then(|v| v.as_bool()) {
            self.prefix_bidir = pb;
        }
        if let Some(ml) = dc.get("midloop").filter(|v| !v.is_null()) {
            self.midloop = Self::parse_midloop_specs(ml, self.num_hidden_layers)?;
        }
        if let Some(t) = dc.get("temperature").and_then(|v| v.as_f64()) {
            self.decision_meta.decision_temperature = Some(t);
        }
        if let Some(dt) = dc
            .get("decision_type")
            .or_else(|| dc.get("type"))
            .and_then(|v| v.as_str())
        {
            self.decision_meta.decision_type = Some(dt.to_string());
        }
        Ok(())
    }

    /// Parses a backbone (target-model) `config.json` tree.
    ///
    /// Backbones must use full causal attention; `sliding_window` fails fast.
    pub fn from_json(root: &Json) -> io::Result<Self> {
        Self::from_json_with_policy(root, /* backbone_sliding_window_fatal = */ true)
    }

    /// Parses a DFlash2 drafter `transformer_layer_config` body.
    ///
    /// DFlash2 drafters legitimately pair sliding-window attention with
    /// full-attention target layers, and `crate::dflash::DFlash2Config`
    /// implements the windowed attention path, so the backbone-only
    /// sliding-window fail-fast is not applied here.
    pub fn from_drafter_json(root: &Json) -> io::Result<Self> {
        Self::from_json_with_policy(root, /* backbone_sliding_window_fatal = */ false)
    }

    #[allow(clippy::cognitive_complexity)]
    fn from_json_with_policy(root: &Json, backbone_sliding_window_fatal: bool) -> io::Result<Self> {
        let tc = root.get("text_config").unwrap_or(root);
        let is_truthy = |v: &serde_json::Value| -> bool {
            match v {
                serde_json::Value::Bool(b) => *b,
                serde_json::Value::Null => false,
                serde_json::Value::Number(n) => n.as_f64().is_some_and(|x| x != 0.0),
                serde_json::Value::String(s) => s != "false" && s != "0" && !s.is_empty(),
                _ => true,
            }
        };
        if tc.get("layer_scale").is_some_and(is_truthy)
            || root.get("layer_scale").is_some_and(is_truthy)
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "layer_scale is not supported on this engine",
            ));
        }
        let architectures = root
            .get("architectures")
            .and_then(|v| v.as_array())
            .map(|arr| {
                arr.iter()
                    .filter_map(|x| x.as_str().map(String::from))
                    .collect::<Vec<_>>()
            })
            .unwrap_or_default();
        let model_type = normalize_qwen4_model_type(
            tc.get("model_type")
                .or_else(|| root.get("model_type"))
                .and_then(|v| v.as_str())
                .unwrap_or("qwen3_5_text"),
        );
        let family = ModelFamily::from_config(&model_type, &architectures);
        let is_muse_glimmer = family == ModelFamily::MuseGlimmer;

        if let Some(act) = tc
            .get("hidden_act")
            .or_else(|| tc.get("hidden_activation"))
            .or_else(|| root.get("hidden_act"))
            .or_else(|| root.get("hidden_activation"))
            .and_then(|v| v.as_str())
            && !act.eq_ignore_ascii_case("silu")
            && !act.eq_ignore_ascii_case("swiglu")
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "unsupported hidden_act='{}' (expected 'silu')",
                    sanitize_diag(act)
                ),
            ));
        }

        let sliding_window = tc
            .get("sliding_window")
            .or_else(|| root.get("sliding_window"))
            .and_then(|v| v.as_i64())
            .unwrap_or(0);
        if backbone_sliding_window_fatal
            && !is_muse_glimmer
            && (tc
                .get("use_sliding_window")
                .or_else(|| root.get("use_sliding_window"))
                .and_then(|v| v.as_bool())
                == Some(true)
                || sliding_window > 0)
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "unsupported sliding_window in backbone attention (warp34 targets full causal attention)",
            ));
        }

        let hidden_size = tc["hidden_size"].as_u64().unwrap_or(2560) as usize;
        let intermediate_size = tc
            .get("intermediate_size")
            .and_then(|v| v.as_u64())
            .unwrap_or(0) as usize;
        let num_hidden_layers = tc["num_hidden_layers"].as_u64().unwrap_or(32) as usize;
        let num_attention_heads = tc["num_attention_heads"].as_u64().unwrap_or(16) as usize;
        if hidden_size == 0 || num_attention_heads == 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "hidden_size and num_attention_heads must be > 0",
            ));
        }
        let num_key_value_heads = tc
            .get("num_key_value_heads")
            .and_then(|v| v.as_u64())
            .unwrap_or(num_attention_heads as u64) as usize;
        let head_dim = tc
            .get("head_dim")
            .and_then(|v| v.as_u64())
            .unwrap_or((hidden_size / num_attention_heads) as u64) as usize;
        let vocab_size = tc["vocab_size"].as_u64().unwrap_or(248320) as usize;
        let rms_norm_eps = tc
            .get("rms_norm_eps")
            .and_then(|v| v.as_f64())
            .unwrap_or(if is_muse_glimmer { 1e-5 } else { 1e-6 }) as f32;
        let post_norm_eps = tc
            .get("post_norm_eps")
            .and_then(|v| v.as_f64())
            .map_or(if is_muse_glimmer { 1e-8 } else { rms_norm_eps }, |v| {
                v as f32
            });
        let qk_scale_factor = tc
            .get("qk_scale_factor")
            .and_then(|v| v.as_f64())
            .unwrap_or(1.0) as f32;
        let output_multiplier = tc
            .get("output_multiplier")
            .and_then(|v| v.as_f64())
            .unwrap_or(1.0) as f32;
        if !post_norm_eps.is_finite() || post_norm_eps <= 0.0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("invalid post_norm_eps={post_norm_eps} (expected finite > 0)"),
            ));
        }
        if !qk_scale_factor.is_finite() || qk_scale_factor <= 0.0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("invalid qk_scale_factor={qk_scale_factor} (expected finite > 0)"),
            ));
        }
        if !output_multiplier.is_finite() || output_multiplier <= 0.0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("invalid output_multiplier={output_multiplier} (expected finite > 0)"),
            ));
        }
        let final_logit_softcapping = tc
            .get("final_logit_softcapping")
            .or_else(|| root.get("final_logit_softcapping"))
            .and_then(|v| v.as_f64())
            .filter(|&v| v > 0.0)
            .map(|v| v as f32);

        let rope_params = tc
            .get("rope_parameters")
            .or_else(|| root.get("rope_parameters"));

        let rope_scaling = tc
            .get("rope_scaling")
            .or_else(|| root.get("rope_scaling"))
            .or_else(|| rope_params.and_then(|rp| rp.get("rope_scaling")));
        if let Some(rs) = rope_scaling
            && !rs.is_null()
        {
            let rtype = rs
                .get("type")
                .or_else(|| rs.get("rope_type"))
                .and_then(|v| v.as_str())
                .unwrap_or("unknown");
            if !rtype.eq_ignore_ascii_case("default") && !rtype.eq_ignore_ascii_case("yarn") {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!(
                        "unsupported rope_scaling type='{}' (only default and yarn RoPE are supported)",
                        sanitize_diag(rtype)
                    ),
                ));
            }
        }

        let rope_type = tc
            .get("rope_type")
            .or_else(|| root.get("rope_type"))
            .or_else(|| rope_params.and_then(|rp| rp.get("rope_type")))
            .or_else(|| rope_params.and_then(|rp| rp.get("type")))
            .and_then(|v| v.as_str());
        if let Some(rt) = rope_type
            && !rt.eq_ignore_ascii_case("default")
            && !rt.eq_ignore_ascii_case("yarn")
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "unsupported rope_type='{}' (only default and yarn RoPE are supported)",
                    sanitize_diag(rt)
                ),
            ));
        }
        let is_qwen3_vl = family == ModelFamily::Qwen3Vl;
        let rope_theta = rope_params
            .and_then(|rp| rp.get("rope_theta"))
            .or_else(|| tc.get("rope_theta"))
            .and_then(|v| v.as_f64())
            .unwrap_or(if is_muse_glimmer {
                500_000.0
            } else if is_qwen3_vl {
                5_000_000.0
            } else {
                10_000_000.0
            }) as f32;
        let layer_rope_thetas =
            if let Some(arr) = tc.get("layer_rope_theta").and_then(|v| v.as_array()) {
                if arr.len() != num_hidden_layers {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!(
                            "layer_rope_theta length {} does not match num_hidden_layers {}",
                            arr.len(),
                            num_hidden_layers
                        ),
                    ));
                }
                let mut out = Vec::with_capacity(arr.len());
                for (i, v) in arr.iter().enumerate() {
                    let theta = v.as_f64().ok_or_else(|| {
                        io::Error::new(
                            io::ErrorKind::InvalidData,
                            format!("invalid layer_rope_theta[{i}]"),
                        )
                    })?;
                    if !theta.is_finite() || theta < 0.0 {
                        return Err(io::Error::new(
                            io::ErrorKind::InvalidData,
                            format!("invalid negative/non-finite layer_rope_theta[{i}]={theta}"),
                        ));
                    }
                    out.push(theta as f32);
                }
                out
            } else {
                Vec::new()
            };
        let mut mrope_section = if is_qwen3_vl {
            [24usize, 20, 20]
        } else {
            [11usize, 11, 10]
        };
        if let Some(arr) = rope_params
            .and_then(|rp| rp.get("mrope_section"))
            .or_else(|| rope_scaling.and_then(|rs| rs.get("mrope_section")))
            .or_else(|| tc.get("mrope_section"))
            .and_then(|v| v.as_array())
            && arr.len() == 3
        {
            mrope_section = [
                arr[0].as_u64().unwrap_or(mrope_section[0] as u64) as usize,
                arr[1].as_u64().unwrap_or(mrope_section[1] as u64) as usize,
                arr[2].as_u64().unwrap_or(mrope_section[2] as u64) as usize,
            ];
        }
        let default_partial_rotary = if is_qwen3_vl || is_muse_glimmer {
            1.0
        } else {
            0.25
        };
        let partial_rotary_factor = rope_params
            .and_then(|rp| rp.get("partial_rotary_factor"))
            .or_else(|| tc.get("partial_rotary_factor"))
            .and_then(|v| v.as_f64())
            .unwrap_or(default_partial_rotary);
        let rotary_dim = ((head_dim as f64) * partial_rotary_factor).round() as usize;

        let yarn_rope_type = rope_type
            .or_else(|| {
                rope_scaling.and_then(|rs| {
                    rs.get("rope_type")
                        .or_else(|| rs.get("type"))
                        .and_then(|v| v.as_str())
                })
            })
            .unwrap_or("");
        let (yarn_factor, yarn_low, yarn_inv_span, yarn_mscale) =
            if yarn_rope_type.eq_ignore_ascii_case("yarn") {
                let factor = rope_params
                    .and_then(|rp| rp.get("factor"))
                    .or_else(|| rope_scaling.and_then(|rs| rs.get("factor")))
                    .and_then(|v| v.as_f64())
                    .unwrap_or(1.0);
                if factor > 1.0 && rotary_dim > 0 {
                    let orig_max_pos = rope_params
                        .and_then(|rp| rp.get("original_max_position_embeddings"))
                        .or_else(|| {
                            rope_scaling.and_then(|rs| rs.get("original_max_position_embeddings"))
                        })
                        .or_else(|| tc.get("max_position_embeddings"))
                        .and_then(|v| v.as_f64())
                        .unwrap_or(262144.0);
                    let beta_fast = rope_params
                        .and_then(|rp| rp.get("beta_fast"))
                        .or_else(|| rope_scaling.and_then(|rs| rs.get("beta_fast")))
                        .and_then(|v| v.as_f64())
                        .unwrap_or(32.0);
                    let beta_slow = rope_params
                        .and_then(|rp| rp.get("beta_slow"))
                        .or_else(|| rope_scaling.and_then(|rs| rs.get("beta_slow")))
                        .and_then(|v| v.as_f64())
                        .unwrap_or(1.0);
                    let find_corr = |num_rot: f64| -> f64 {
                        (rotary_dim as f64)
                            * (orig_max_pos / (num_rot * 2.0 * std::f64::consts::PI)).ln()
                            / (2.0 * (rope_theta as f64).ln())
                    };
                    let low = find_corr(beta_fast).floor().max(0.0);
                    let high = find_corr(beta_slow).ceil().min((rotary_dim - 1) as f64);
                    let span = (high - low).max(1e-3);
                    let mscale = rope_params
                        .and_then(|rp| rp.get("attention_factor"))
                        .or_else(|| rope_scaling.and_then(|rs| rs.get("attention_factor")))
                        .and_then(|v| v.as_f64())
                        .unwrap_or_else(|| 0.1 * factor.ln() + 1.0);
                    (
                        factor as f32,
                        low as f32,
                        (1.0 / span) as f32,
                        mscale as f32,
                    )
                } else {
                    (1.0, 0.0, 0.0, 1.0)
                }
            } else {
                (1.0, 0.0, 0.0, 1.0)
            };

        let max_position_embeddings = tc
            .get("max_position_embeddings")
            .or_else(|| root.get("max_position_embeddings"))
            .and_then(|v| v.as_u64())
            .filter(|&n| n > 0)
            .map(|n| n as usize);

        let tie_word_embeddings = tc
            .get("tie_word_embeddings")
            .or_else(|| root.get("tie_word_embeddings"))
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
        let attention_bias = tc
            .get("attention_bias")
            .or_else(|| root.get("attention_bias"))
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
        if attention_bias {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "unsupported attention_bias=true (Qwen3.5/3.6/3.8 backbone layers are bias-free)",
            ));
        }
        let attn_output_gate = tc
            .get("attn_output_gate")
            .and_then(|v| v.as_bool())
            .unwrap_or(!is_qwen3_vl);

        let linear_num_key_heads = tc
            .get("linear_num_key_heads")
            .and_then(|v| v.as_u64())
            .unwrap_or(16) as usize;
        let linear_num_value_heads = tc
            .get("linear_num_value_heads")
            .and_then(|v| v.as_u64())
            .unwrap_or(32) as usize;
        let linear_key_head_dim = tc
            .get("linear_key_head_dim")
            .and_then(|v| v.as_u64())
            .unwrap_or(128) as usize;
        if linear_key_head_dim != 128 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "unsupported linear_key_head_dim={linear_key_head_dim} (op_gdn kernel requires linear_key_head_dim == 128)"
                ),
            ));
        }
        let linear_value_head_dim = tc
            .get("linear_value_head_dim")
            .and_then(|v| v.as_u64())
            .unwrap_or(128) as usize;
        let linear_conv_kernel_dim = tc
            .get("linear_conv_kernel_dim")
            .and_then(|v| v.as_u64())
            .unwrap_or(4) as usize;

        let (layer_types, layer_windows) = if let Some(arr) =
            tc.get("layer_types").and_then(|v| v.as_array())
        {
            let mut kinds = Vec::with_capacity(arr.len());
            let mut windows = Vec::with_capacity(arr.len());
            let mut has_sliding = false;
            for s in arr {
                match s.as_str().unwrap_or("full_attention") {
                    "linear_attention" => {
                        kinds.push(LayerKind::LinearAttention);
                        windows.push(0);
                    }
                    "sliding_attention" => {
                        let effective_window = if sliding_window > 0 {
                            sliding_window
                        } else {
                            tc.get("dflash_config")
                                .or_else(|| root.get("dflash_config"))
                                .and_then(|v| v.get("swa_window_size"))
                                .and_then(|v| v.as_i64())
                                .unwrap_or(0)
                        };
                        if effective_window <= 0 {
                            return Err(io::Error::new(
                                io::ErrorKind::InvalidData,
                                "layer_types contains 'sliding_attention' without sliding_window > 0",
                            ));
                        }
                        kinds.push(LayerKind::FullAttention);
                        windows.push(effective_window as usize);
                        has_sliding = true;
                    }
                    _ => {
                        kinds.push(LayerKind::FullAttention);
                        windows.push(0);
                    }
                }
            }
            (kinds, if has_sliding { windows } else { Vec::new() })
        } else if is_qwen3_vl || is_muse_glimmer {
            (
                vec![LayerKind::FullAttention; num_hidden_layers],
                Vec::new(),
            )
        } else {
            let interval = tc
                .get("full_attention_interval")
                .and_then(|v| v.as_u64())
                .unwrap_or(4) as usize;
            let kinds = (0..num_hidden_layers)
                .map(|i| {
                    if interval == 1 || (interval > 1 && (i + 1) % interval == 0) {
                        LayerKind::FullAttention
                    } else {
                        LayerKind::LinearAttention
                    }
                })
                .collect();
            (kinds, Vec::new())
        };

        let num_experts = tc.get("num_experts").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
        let num_experts_per_tok = tc
            .get("num_experts_per_tok")
            .and_then(|v| v.as_u64())
            .unwrap_or(0) as usize;
        let moe_intermediate_size = tc
            .get("moe_intermediate_size")
            .and_then(|v| v.as_u64())
            .unwrap_or(0) as usize;
        let shared_expert_intermediate_size = tc
            .get("shared_expert_intermediate_size")
            .and_then(|v| v.as_u64())
            .unwrap_or(0) as usize;
        let norm_topk_prob = tc
            .get("norm_topk_prob")
            .and_then(|v| v.as_bool())
            .unwrap_or(true);
        let scoring_func = tc
            .get("scoring_func")
            .and_then(|v| v.as_str())
            .unwrap_or("softmax")
            .to_string();
        let mlp_only_layers = tc
            .get("mlp_only_layers")
            .and_then(|v| v.as_array())
            .map(|arr| {
                arr.iter()
                    .filter_map(|x| x.as_u64().map(|u| u as usize))
                    .collect()
            })
            .unwrap_or_default();

        let vision_config = if is_muse_glimmer {
            if let Some(vc) = root.get("vision_config").filter(|v| !v.is_null()) {
                let req_pos = |key: &str| -> io::Result<usize> {
                    let v = vc.get(key).and_then(|v| v.as_u64()).ok_or_else(|| {
                        io::Error::new(
                            io::ErrorKind::InvalidData,
                            format!(
                                "Muse Glimmer vision_config missing or invalid integer '{key}'"
                            ),
                        )
                    })? as usize;
                    if v == 0 {
                        return Err(io::Error::new(
                            io::ErrorKind::InvalidData,
                            format!("Muse Glimmer vision_config '{key}' must be > 0"),
                        ));
                    }
                    Ok(v)
                };
                let opt_pos = |key: &str, default: usize| -> io::Result<usize> {
                    match vc.get(key) {
                        None | Some(serde_json::Value::Null) => Ok(default),
                        Some(v) => {
                            let n = v.as_u64().ok_or_else(|| {
                                io::Error::new(
                                    io::ErrorKind::InvalidData,
                                    format!(
                                        "Muse Glimmer vision_config '{key}' must be a positive integer"
                                    ),
                                )
                            })? as usize;
                            if n == 0 {
                                return Err(io::Error::new(
                                    io::ErrorKind::InvalidData,
                                    format!("Muse Glimmer vision_config '{key}' must be > 0"),
                                ));
                            }
                            Ok(n)
                        }
                    }
                };
                let depth = req_pos("num_hidden_layers")?;
                let hidden_size = req_pos("hidden_size")?;
                let intermediate_size = req_pos("intermediate_size")?;
                let num_heads = req_pos("num_attention_heads")?;
                if !hidden_size.is_multiple_of(num_heads) {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!(
                            "Muse Glimmer vision_config hidden_size ({hidden_size}) not divisible by num_attention_heads ({num_heads})"
                        ),
                    ));
                }
                let patch_size = opt_pos("patch_size", 14)?;
                let temporal_patch_size = opt_pos("patch_temporal", 2)?;
                let spatial_merge_size = opt_pos("merge_size", 2)?;
                let pos_emb_height = opt_pos("pos_emb_height", 32)?;
                let pos_emb_width = opt_pos("pos_emb_width", 32)?;
                let default_pos_emb =
                    pos_emb_height.checked_mul(pos_emb_width).ok_or_else(|| {
                        io::Error::new(
                            io::ErrorKind::InvalidData,
                            "Muse Glimmer vision_config pos_emb_height * pos_emb_width overflow",
                        )
                    })?;
                let num_position_embeddings = vc
                    .get("max_position_embeddings")
                    .and_then(|v| v.as_u64())
                    .map_or(default_pos_emb, |u| u as usize);
                let merge_sq = spatial_merge_size
                    .checked_mul(spatial_merge_size)
                    .ok_or_else(|| {
                        io::Error::new(
                            io::ErrorKind::InvalidData,
                            "Muse Glimmer vision_config merge_size overflow",
                        )
                    })?;
                let default_out_hidden = hidden_size.checked_mul(merge_sq).ok_or_else(|| {
                    io::Error::new(
                        io::ErrorKind::InvalidData,
                        "Muse Glimmer vision_config out_hidden_size overflow",
                    )
                })?;
                let out_hidden_size = root
                    .get("out_hidden_size")
                    .and_then(|v| v.as_u64())
                    .map_or(default_out_hidden, |u| u as usize);
                let projector_hidden_size = root
                    .get("projector_hidden_size")
                    .and_then(|v| v.as_u64())
                    .map_or(4096, |u| u as usize);
                let image_token_id = root
                    .get("image_token_id")
                    .and_then(|v| v.as_i64())
                    .unwrap_or(200_092) as i32;
                let layer_norm_eps = vc
                    .get("layer_norm_eps")
                    .and_then(|v| v.as_f64())
                    .unwrap_or(1e-5) as f32;
                let rope_theta = vc
                    .get("rope_parameters")
                    .and_then(|r| r.get("rope_theta"))
                    .and_then(|v| v.as_f64())
                    .unwrap_or(10_000.0) as f32;
                let use_ij_pos_encoding = vc
                    .get("use_ij_pos_encoding")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(false);
                let layer_types: Vec<String> = vc
                    .get("layer_types")
                    .and_then(|v| v.as_array())
                    .map_or_else(
                        || vec!["full_attention".to_string(); depth],
                        |arr| {
                            arr.iter()
                                .filter_map(|x| x.as_str().map(str::to_string))
                                .collect()
                        },
                    );
                let hidden_act = vc
                    .get("hidden_act")
                    .and_then(|v| v.as_str())
                    .unwrap_or("gelu")
                    .to_string();
                Some(crate::vision::VisionConfig {
                    depth,
                    hidden_size,
                    intermediate_size,
                    num_heads,
                    in_channels: 3,
                    patch_size,
                    temporal_patch_size,
                    spatial_merge_size,
                    num_position_embeddings,
                    out_hidden_size,
                    hidden_act,
                    deepstack_visual_indexes: Vec::new(),
                    image_token_id,
                    vision_start_token_id: -1,
                    vision_end_token_id: -1,
                    is_muse_glimmer: true,
                    projector_hidden_size,
                    pos_emb_height,
                    pos_emb_width,
                    use_ij_pos_encoding,
                    layer_norm_eps,
                    rope_theta,
                    layer_types,
                })
            } else {
                None
            }
        } else {
            root.get("vision_config").and_then(|vc| {
                let mut vcfg: crate::vision::VisionConfig =
                    serde_json::from_value(vc.clone()).ok()?;
                if let Some(id) = root.get("image_token_id").and_then(|v| v.as_i64()) {
                    vcfg.image_token_id = id as i32;
                }
                if let Some(id) = root.get("vision_start_token_id").and_then(|v| v.as_i64()) {
                    vcfg.vision_start_token_id = id as i32;
                }
                if let Some(id) = root.get("vision_end_token_id").and_then(|v| v.as_i64()) {
                    vcfg.vision_end_token_id = id as i32;
                }
                Some(vcfg)
            })
        };
        let mtp_num_hidden_layers = tc
            .get("mtp_num_hidden_layers")
            .or_else(|| tc.get("mtp").and_then(|m| m.get("num_hidden_layers")))
            .and_then(|v| v.as_u64())
            .unwrap_or(0) as usize;
        let mtp_use_dedicated_embeddings = tc
            .get("mtp_use_dedicated_embeddings")
            .and_then(|v| v.as_bool())
            .unwrap_or(true);

        let hc_count = tc.get("hc_count").and_then(|v| v.as_u64()).unwrap_or(1) as usize;
        if hc_count == 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "hc_count must be >= 1",
            ));
        }
        let hc_lowrank = tc
            .get("hc_lowrank")
            .and_then(|v| v.as_u64())
            .unwrap_or(if hc_count > 1 { 320 } else { 0 }) as usize;

        let ple_layer_ids: Vec<usize> = tc
            .get("ple_layer_ids")
            .and_then(|v| v.as_array())
            .map(|arr| {
                arr.iter()
                    .filter_map(|x| x.as_u64().map(|u| u as usize))
                    .collect()
            })
            .unwrap_or_default();
        for &abs_id in &ple_layer_ids {
            if abs_id == 0 || abs_id > num_hidden_layers {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!(
                        "invalid 1-based ple_layer_id={abs_id} for num_hidden_layers={num_hidden_layers}"
                    ),
                ));
            }
        }
        let ple_embed_dim = tc.get("ple_embed_dim").and_then(|v| v.as_u64()).unwrap_or(
            if ple_layer_ids.is_empty() {
                0
            } else {
                hidden_size as u64
            },
        ) as usize;
        let ple_conv_kernel_size =
            tc.get("ple_conv_kernel_size")
                .and_then(|v| v.as_u64())
                .unwrap_or(if ple_layer_ids.is_empty() { 0 } else { 4 }) as usize;
        let ngram_size =
            tc.get("ngram_size")
                .and_then(|v| v.as_u64())
                .unwrap_or(if ple_layer_ids.is_empty() { 0 } else { 3 }) as usize;
        let heads_per_ngram =
            tc.get("heads_per_ngram")
                .and_then(|v| v.as_u64())
                .unwrap_or(if ple_layer_ids.is_empty() { 0 } else { 8 }) as usize;
        let ngram_vocab_size_base = tc
            .get("ngram_vocab_size_base")
            .and_then(|v| v.as_u64())
            .unwrap_or(if ple_layer_ids.is_empty() {
                0
            } else {
                20_000_000
            }) as usize;
        let make_ngram_vocab_size_divisible_by = tc
            .get("make_ngram_vocab_size_divisible_by")
            .and_then(|v| v.as_u64())
            .unwrap_or(128) as usize;
        let split_ngram_parts =
            tc.get("split_ngram_parts")
                .and_then(|v| v.as_u64())
                .unwrap_or(if ple_layer_ids.is_empty() { 0 } else { 128 }) as usize;
        let ple_embedding_dtype = tc
            .get("ple_embedding_dtype")
            .and_then(|v| v.as_str())
            .map(String::from);
        let ple_seed = tc
            .get("seed")
            .or_else(|| root.get("seed"))
            .and_then(|v| v.as_u64())
            .unwrap_or(1234);

        let indexer_n_heads = tc
            .get("indexer_n_heads")
            .and_then(|v| v.as_u64())
            .unwrap_or(0) as usize;
        let indexer_kv_heads = tc
            .get("indexer_kv_heads")
            .and_then(|v| v.as_u64())
            .unwrap_or(u64::from(indexer_n_heads > 0)) as usize;
        let indexer_head_dim =
            tc.get("indexer_head_dim")
                .and_then(|v| v.as_u64())
                .unwrap_or(if indexer_n_heads > 0 { 128 } else { 0 }) as usize;
        let indexer_budget =
            tc.get("indexer_budget")
                .and_then(|v| v.as_u64())
                .unwrap_or(if indexer_n_heads > 0 { 2048 } else { 0 }) as usize;
        let indexer_compress_ratio =
            tc.get("indexer_compress_ratio")
                .and_then(|v| v.as_u64())
                .unwrap_or(if indexer_n_heads > 0 { 4 } else { 0 }) as usize;
        if indexer_n_heads > 0 {
            if indexer_kv_heads != 1 || indexer_head_dim != 128 {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!(
                        "unsupported QSA indexer geometry (indexer_kv_heads={indexer_kv_heads}, indexer_head_dim={indexer_head_dim}; expected 1 and 128)"
                    ),
                ));
            }
            if indexer_compress_ratio != 4
                || indexer_budget == 0
                || !indexer_budget.is_multiple_of(indexer_compress_ratio)
            {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!(
                        "invalid QSA indexer budget/compression (indexer_budget={indexer_budget}, indexer_compress_ratio={indexer_compress_ratio}; expected compress_ratio=4)"
                    ),
                ));
            }
        }

        let dflash_cfg = root.get("dflash_config");
        let dflash_block_size = dflash_cfg
            .and_then(|d| d.get("block_size"))
            .or_else(|| root.get("block_size"))
            .and_then(|v| v.as_u64())
            .map(|v| v as usize);
        let dflash_target_layer_ids = dflash_cfg
            .and_then(|d| d.get("target_layer_ids"))
            .and_then(|v| v.as_array())
            .map(|arr| {
                arr.iter()
                    .filter_map(|x| x.as_u64().map(|u| u as usize))
                    .collect()
            })
            .unwrap_or_default();

        let mut eos_token_ids = Vec::new();
        if let Some(eos) = tc.get("eos_token_id").or_else(|| root.get("eos_token_id")) {
            if let Some(id) = eos.as_i64() {
                eos_token_ids.push(id as i32);
            } else if let Some(arr) = eos.as_array() {
                for x in arr {
                    if let Some(id) = x.as_i64() {
                        eos_token_ids.push(id as i32);
                    }
                }
            }
        }
        if family.is_qwen() {
            for default_eos in [248044i32, 248046i32] {
                if (default_eos as usize) < vocab_size && !eos_token_ids.contains(&default_eos) {
                    eos_token_ids.push(default_eos);
                }
            }
        }

        let quant = Self::parse_quant(
            root.get("quantization_config")
                .or_else(|| tc.get("quantization_config")),
        )?;
        let get_f64 = |key: &str| {
            root.get(key)
                .or_else(|| tc.get(key))
                .and_then(|v| v.as_f64())
        };
        let dc = root
            .get("decision_config")
            .or_else(|| tc.get("decision_config"));
        let dc_f64 = |key: &str| dc.and_then(|d| d.get(key)).and_then(|v| v.as_f64());
        let decision_meta = DecisionConfigMeta {
            decision_type: root
                .get("decision_type")
                .or_else(|| tc.get("decision_type"))
                .or_else(|| dc.and_then(|d| d.get("type")))
                .and_then(|v| v.as_str())
                .map(String::from),
            decision_temperature: get_f64("decision_temperature").or_else(|| dc_f64("temperature")),
        };
        let attn_mode = root
            .get("attention_mode")
            .or_else(|| tc.get("attention_mode"))
            .or_else(|| dc.and_then(|d| d.get("attention_mode")))
            .and_then(|v| v.as_str())
            .unwrap_or("");
        let noncausal_full_attention = root
            .get("noncausal_full_attention")
            .or_else(|| tc.get("noncausal_full_attention"))
            .or_else(|| dc.and_then(|d| d.get("noncausal_full_attention")))
            .and_then(|v| v.as_bool())
            .unwrap_or_else(|| attn_mode.eq_ignore_ascii_case("noncausal_full_attention"));
        let prefix_bidir = root
            .get("prefix_bidir")
            .or_else(|| tc.get("prefix_bidir"))
            .or_else(|| dc.and_then(|d| d.get("prefix_bidir")))
            .and_then(|v| v.as_bool())
            .unwrap_or_else(|| attn_mode.eq_ignore_ascii_case("prefix_bidir"));
        let midloop = if let Some(ml) = root
            .get("midloop")
            .or_else(|| tc.get("midloop"))
            .or_else(|| dc.and_then(|d| d.get("midloop")))
            .filter(|v| !v.is_null())
        {
            Self::parse_midloop_specs(ml, num_hidden_layers)?
        } else {
            Vec::new()
        };
        let (loop_settings, mhc) =
            Self::parse_loop_and_mhc(root, tc, num_hidden_layers, &layer_types)?;
        if (loop_settings.is_some() || mhc.is_some())
            && midloop.iter().any(|&(_, _, passes)| passes > 1)
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "midloop is not supported together with loop_settings or mhc",
            ));
        }
        if mhc.is_some() && hc_count > 1 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "mhc is not supported together with hc_count > 1",
            ));
        }
        if loop_settings.is_some() && ple_embed_dim > 0 && !ple_layer_ids.is_empty() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "loop_settings is not supported together with PLE",
            ));
        }

        let output_gate_type = tc
            .get("output_gate_type")
            .or_else(|| root.get("output_gate_type"))
            .and_then(|v| v.as_str())
            .unwrap_or("silu")
            .to_string();

        Ok(Self {
            architectures,
            model_type,
            hidden_size,
            intermediate_size,
            num_hidden_layers,
            num_attention_heads,
            num_key_value_heads,
            head_dim,
            vocab_size,
            max_position_embeddings,
            rms_norm_eps,
            post_norm_eps,
            qk_scale_factor,
            output_multiplier,
            final_logit_softcapping,
            rope_theta,
            layer_rope_thetas,
            layer_windows,
            rotary_dim,
            mrope_section,
            yarn_factor,
            yarn_low,
            yarn_inv_span,
            yarn_mscale,
            tie_word_embeddings,
            attn_output_gate,
            linear_num_key_heads,
            linear_num_value_heads,
            linear_key_head_dim,
            linear_value_head_dim,
            linear_conv_kernel_dim,
            layer_types,
            num_experts,
            num_experts_per_tok,
            moe_intermediate_size,
            shared_expert_intermediate_size,
            norm_topk_prob,
            scoring_func,
            mlp_only_layers,
            vision_config,
            mtp_num_hidden_layers,
            mtp_use_dedicated_embeddings,
            dflash_block_size,
            dflash_target_layer_ids,
            eos_token_ids,
            quant,
            decision_meta,
            noncausal_full_attention,
            prefix_bidir,
            midloop,
            loop_settings,
            mhc,
            hc_count,
            hc_lowrank,
            ple_layer_ids,
            ple_embed_dim,
            ple_conv_kernel_size,
            ngram_size,
            heads_per_ngram,
            ngram_vocab_size_base,
            make_ngram_vocab_size_divisible_by,
            split_ngram_parts,
            ple_embedding_dtype,
            ple_seed,
            indexer_n_heads,
            indexer_kv_heads,
            indexer_head_dim,
            indexer_budget,
            indexer_compress_ratio,
            output_gate_type,
            vision_preprocessor: crate::vision::VisionPreprocessorConfig::default(),
            tiered_moe_override: None,
        })
    }

    fn parse_group_size_i64(v: Option<&Json>, default_gs: i64) -> io::Result<usize> {
        let raw = match v {
            None | Some(Json::Null) => default_gs,
            Some(val) => val.as_i64().ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("invalid quantization group_size {val} (expected integer)"),
                )
            })?,
        };
        if raw == -1 {
            Ok(0)
        } else if raw > 0 {
            Ok(raw as usize)
        } else {
            Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("unsupported quantization group_size={raw} (expected 32, 64, 128, or -1)"),
            ))
        }
    }

    fn validate_bits_and_group_size(
        method: &str,
        bits: usize,
        group_size: usize,
        allow_channelwise_8bit: bool,
    ) -> io::Result<()> {
        match bits {
            2 if method == "compressed-tensors" => {
                if !matches!(group_size, 32 | 64 | 128) {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!(
                            "unsupported {method} 2-bit group_size={} (supported on sm_86/sm_89 Marlin: 32, 64, 128)",
                            if group_size == 0 {
                                -1
                            } else {
                                group_size as i64
                            }
                        ),
                    ));
                }
                Ok(())
            }
            4 => {
                if !matches!(group_size, 32 | 64 | 128) {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!(
                            "unsupported {method} 4-bit group_size={} (supported on sm_86/sm_89 Marlin: 32, 64, 128)",
                            if group_size == 0 {
                                -1
                            } else {
                                group_size as i64
                            }
                        ),
                    ));
                }
                Ok(())
            }
            8 => {
                let ok = matches!(group_size, 32 | 64 | 128)
                    || (allow_channelwise_8bit && group_size == 0);
                if !ok {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!(
                            "unsupported {method} 8-bit group_size={} (supported on sm_86/sm_89 Marlin: 32, 64, 128{})",
                            if group_size == 0 {
                                -1
                            } else {
                                group_size as i64
                            },
                            if allow_channelwise_8bit {
                                ", or -1/channel"
                            } else {
                                ""
                            }
                        ),
                    ));
                }
                Ok(())
            }
            _ => Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "unsupported {method} bit-width bits={bits} (supported on sm_86/sm_89: 4-bit W4A16 or 8-bit W8A16)"
                ),
            )),
        }
    }

    pub(crate) fn parse_quant(qcfg: Option<&Json>) -> io::Result<QuantScheme> {
        let Some(q) = qcfg else {
            return Ok(QuantScheme::Unquantized);
        };
        if q.is_null() {
            return Ok(QuantScheme::Unquantized);
        }
        let raw_method = q
            .get("quant_method")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .trim();
        let method_lc = raw_method.to_ascii_lowercase();
        match method_lc.as_str() {
            "compressed-tensors" | "compressed_tensors" => Self::parse_quant_compressed_tensors(q),
            "gptq" | "gptq_marlin" => Self::parse_quant_gptq(q),
            "awq" | "awq_marlin" => Self::parse_quant_awq(q),
            "auto-round" | "autoround" | "auto_round" => Self::parse_quant_auto_round(q),
            _ => Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "unsupported quantization method '{}' (warp34 sm_86/sm_89 supports: unquantized FP16/BF16/FP32, compressed-tensors pack-quantized W4A16/W8A16, gptq/auto-round symmetric W4A16/W8A16, and awq gemm W4A16)",
                    if raw_method.is_empty() {
                        "<missing quant_method>".to_string()
                    } else {
                        sanitize_diag(raw_method)
                    }
                ),
            )),
        }
    }

    fn parse_quant_compressed_tensors(q: &Json) -> io::Result<QuantScheme> {
        if let Some(fmt) = q.get("format").and_then(|v| v.as_str())
            && fmt != "pack-quantized"
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "unsupported compressed-tensors format '{fmt}' (warp34 sm_86/sm_89 requires weight-only 'pack-quantized' W4A16/W8A16; FP8/NVFP4/W8A8 are not supported)"
                ),
            ));
        }
        if let Some(sp_fmt) = q
            .get("sparsity_config")
            .and_then(|sc| sc.get("format"))
            .and_then(|v| v.as_str())
            && !sp_fmt.is_empty()
            && sp_fmt != "dense"
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "unsupported compressed-tensors sparsity format '{sp_fmt}' (sm_86/sm_89 dense Marlin only)"
                ),
            ));
        }
        let groups_obj = q
            .get("config_groups")
            .and_then(|cg| cg.as_object())
            .ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::InvalidData,
                    "compressed-tensors quantization_config is missing config_groups",
                )
            })?;
        if groups_obj.is_empty() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "compressed-tensors config_groups is empty",
            ));
        }

        let rules = CompressedTensorRules::parse(q)?;
        let mut chosen_linear: Option<(usize, usize, bool, bool)> = None;
        let mut fallback_group: Option<(usize, usize, bool, bool)> = None;
        let mut group_keys: Vec<&String> = groups_obj.keys().collect();
        group_keys.sort();
        for gk in group_keys {
            let grp = &groups_obj[gk];
            let (num_bits, group_size, symmetric, code_offset_half, is_embedding_only) =
                Self::parse_compressed_tensors_group(gk, grp)?;
            if !is_embedding_only {
                if let Some((prev_b, prev_g, prev_s, prev_co)) = chosen_linear {
                    if rules.is_none()
                        && (prev_b, prev_g, prev_s, prev_co)
                            != (num_bits, group_size, symmetric, code_offset_half)
                    {
                        return Err(io::Error::new(
                            io::ErrorKind::InvalidData,
                            format!(
                                "conflicting compressed-tensors quantization in '{}': ({num_bits}-bit, group_size={group_size}, symmetric={symmetric}, code_offset_half={code_offset_half}) vs previous ({prev_b}-bit, group_size={prev_g}, symmetric={prev_s}, code_offset_half={prev_co})",
                                sanitize_diag(gk)
                            ),
                        ));
                    }
                    if prev_b != 4 && num_bits == 4 {
                        chosen_linear = Some((num_bits, group_size, symmetric, code_offset_half));
                    }
                } else {
                    chosen_linear = Some((num_bits, group_size, symmetric, code_offset_half));
                }
            } else if fallback_group.is_none() {
                fallback_group = Some((num_bits, group_size, symmetric, code_offset_half));
            }
        }
        let (num_bits, group_size, symmetric, code_offset_half) =
            chosen_linear.or(fallback_group).ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::InvalidData,
                    "compressed-tensors config_groups did not define any valid quantization group",
                )
            })?;
        let ignore = q
            .get("ignore")
            .and_then(|v| v.as_array())
            .map(|arr| {
                arr.iter()
                    .filter_map(|x| x.as_str().map(String::from))
                    .collect()
            })
            .unwrap_or_default();
        Ok(QuantScheme::CompressedTensors {
            num_bits,
            group_size,
            symmetric,
            code_offset_half,
            ignore,
            rules: rules.map(std::sync::Arc::new),
        })
    }

    fn parse_compressed_tensors_group(
        gk: &str,
        grp: &Json,
    ) -> io::Result<(usize, usize, bool, bool, bool)> {
        let is_embedding_only = grp
            .get("targets")
            .and_then(|v| v.as_array())
            .is_some_and(|arr| {
                !arr.is_empty()
                    && arr
                        .iter()
                        .filter_map(|x| x.as_str())
                        .all(|t| t == "Embedding" || t.contains("embed"))
            });
        if let Some(gfmt) = grp.get("format").and_then(|v| v.as_str())
            && gfmt != "pack-quantized"
            && !(is_embedding_only && gfmt == "lut4-gptq")
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "unsupported compressed-tensors group '{}' format '{}' (expected 'pack-quantized')",
                    sanitize_diag(gk),
                    sanitize_diag(gfmt)
                ),
            ));
        }
        if grp.get("input_activations").is_some_and(|v| !v.is_null())
            || grp.get("output_activations").is_some_and(|v| !v.is_null())
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "unsupported compressed-tensors activation quantization in '{}' (sm_86/sm_89 engine supports weight-only W4A16/W8A16)",
                    sanitize_diag(gk)
                ),
            ));
        }
        let weights = grp.get("weights").filter(|v| !v.is_null()).ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "compressed-tensors group '{}' is missing weights descriptor",
                    sanitize_diag(gk)
                ),
            )
        })?;
        if let Some(wtype) = weights.get("type").and_then(|v| v.as_str())
            && wtype != "int"
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "unsupported compressed-tensors weights.type='{}' in '{}' (expected 'int'; FP8/FP4 are not enabled on sm_86/sm_89)",
                    sanitize_diag(wtype),
                    sanitize_diag(gk)
                ),
            ));
        }
        if let Some(ao) = weights.get("actorder") {
            let dynamic_ao = match ao {
                Json::Null | Json::Bool(false) => false,
                Json::Bool(true) => true,
                Json::String(s) => !matches!(s.as_str(), "none" | "static" | "false" | ""),
                _ => true,
            };
            if dynamic_ao {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!(
                        "unsupported compressed-tensors weights.actorder={} in '{}' (channel-permuted actorder is not supported)",
                        sanitize_diag(&ao.to_string()),
                        sanitize_diag(gk)
                    ),
                ));
            }
        }
        let num_bits = weights
            .get("num_bits")
            .and_then(|v| v.as_u64())
            .unwrap_or(4) as usize;
        let strategy = weights
            .get("strategy")
            .and_then(|v| v.as_str())
            .unwrap_or("group");
        let group_size = match strategy {
            "channel" => 0,
            "group" => Self::parse_group_size_i64(weights.get("group_size"), 32)?,
            other => {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!(
                        "unsupported compressed-tensors weights.strategy='{}' in '{}' (expected 'group' or 8-bit 'channel')",
                        sanitize_diag(other),
                        sanitize_diag(gk)
                    ),
                ));
            }
        };
        let symmetric = weights
            .get("symmetric")
            .and_then(|v| v.as_bool())
            .unwrap_or(true);
        if (num_bits == 2 || num_bits == 8) && !symmetric {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "unsupported compressed-tensors asymmetric {num_bits}-bit weights in '{}' ({num_bits}-bit requires symmetric=true)",
                    sanitize_diag(gk)
                ),
            ));
        }
        if !(matches!(num_bits, 2 | 4) && group_size == 0 && strategy == "channel" && symmetric) {
            Self::validate_bits_and_group_size("compressed-tensors", num_bits, group_size, true)?;
        }
        let code_offset_half = match weights
            .get("observer_kwargs")
            .and_then(|v| v.as_object())
            .and_then(|o| o.get("code_offset"))
            .filter(|v| !v.is_null())
        {
            None => false,
            Some(v) => {
                let val = v.as_f64().ok_or_else(|| {
                    io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!(
                            "invalid compressed-tensors weights.observer_kwargs.code_offset in '{}'",
                            sanitize_diag(gk)
                        ),
                    )
                })?;
                if val == 0.0 {
                    false
                } else if val == 0.5 {
                    if num_bits != 2 || !symmetric {
                        return Err(io::Error::new(
                            io::ErrorKind::InvalidData,
                            format!(
                                "unsupported code_offset=0.5 on {num_bits}-bit (symmetric={symmetric}) group '{}' (only symmetric 2-bit supports code_offset=0.5)",
                                sanitize_diag(gk)
                            ),
                        ));
                    }
                    true
                } else {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!(
                            "unsupported compressed-tensors weights.observer_kwargs.code_offset={val} in '{}' (expected 0.0 or 0.5)",
                            sanitize_diag(gk)
                        ),
                    ));
                }
            }
        };
        Ok((
            num_bits,
            group_size,
            symmetric,
            code_offset_half,
            is_embedding_only,
        ))
    }

    fn parse_quant_gptq(q: &Json) -> io::Result<QuantScheme> {
        let bits = q.get("bits").and_then(|v| v.as_u64()).unwrap_or(4) as usize;
        let group_size = Self::parse_group_size_i64(q.get("group_size"), 128)?;
        let sym = q.get("sym").and_then(|v| v.as_bool()).unwrap_or(true);
        let desc_act = q.get("desc_act").and_then(|v| v.as_bool()).unwrap_or(false);
        if !sym {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "unsupported GPTQ config: sym=false (asymmetric GPTQ is not supported; use sym=true GPTQ/AutoRound or AWQ)",
            ));
        }
        if desc_act && group_size != 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "unsupported GPTQ config: desc_act=true (activation-order channel permutation is not supported; use desc_act=false)",
            ));
        }
        Self::validate_bits_and_group_size("gptq", bits, group_size, true)?;
        if let Some(dyn_obj) = q.get("dynamic").and_then(|v| v.as_object()) {
            for (pat, rule) in dyn_obj {
                if pat.trim_start().starts_with("-:") {
                    continue;
                }
                if let Some(ro) = rule.as_object() {
                    let r_bits = ro
                        .get("bits")
                        .and_then(|v| v.as_u64())
                        .map_or(bits, |x| x as usize);
                    let r_gs = if ro.contains_key("group_size") {
                        Self::parse_group_size_i64(ro.get("group_size"), 128)?
                    } else {
                        group_size
                    };
                    let r_sym = ro.get("sym").and_then(|v| v.as_bool()).unwrap_or(sym);
                    let r_desc = ro
                        .get("desc_act")
                        .and_then(|v| v.as_bool())
                        .unwrap_or(desc_act);
                    if !r_sym {
                        return Err(io::Error::new(
                            io::ErrorKind::InvalidData,
                            format!("unsupported GPTQ dynamic rule '{pat}': sym=false"),
                        ));
                    }
                    if r_desc && r_gs != 0 {
                        return Err(io::Error::new(
                            io::ErrorKind::InvalidData,
                            format!("unsupported GPTQ dynamic rule '{pat}': desc_act=true"),
                        ));
                    }
                    if r_bits != bits || r_gs != group_size {
                        return Err(io::Error::new(
                            io::ErrorKind::InvalidData,
                            format!(
                                "unsupported GPTQ mixed bit/group dynamic override '{pat}' (bits={r_bits}, group_size={r_gs}; only '-:' FP16/BF16 skip rules are supported)"
                            ),
                        ));
                    }
                }
            }
        }
        Ok(QuantScheme::Gptq {
            bits,
            group_size,
            sym,
            desc_act,
        })
    }

    fn parse_quant_awq(q: &Json) -> io::Result<QuantScheme> {
        let bits = q
            .get("bits")
            .or_else(|| q.get("w_bit"))
            .and_then(|v| v.as_u64())
            .unwrap_or(4) as usize;
        let group_size =
            Self::parse_group_size_i64(q.get("group_size").or_else(|| q.get("q_group_size")), 128)?;
        let zero_point = q
            .get("zero_point")
            .and_then(|v| v.as_bool())
            .unwrap_or(true);
        let version = q
            .get("version")
            .and_then(|v| v.as_str())
            .unwrap_or("gemm")
            .to_ascii_lowercase();
        if !matches!(version.as_str(), "gemm" | "marlin") {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("unsupported AWQ version '{version}' (expected 'gemm' or 'marlin')"),
            ));
        }
        Self::validate_bits_and_group_size("awq", bits, group_size, false)?;
        if bits != 4 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("unsupported AWQ bits={bits} (expected 4-bit AWQ)"),
            ));
        }
        Ok(QuantScheme::Awq {
            bits,
            group_size,
            zero_point,
        })
    }

    fn parse_quant_auto_round(q: &Json) -> io::Result<QuantScheme> {
        if let Some(dt) = q.get("data_type").and_then(|v| v.as_str())
            && !dt.to_ascii_lowercase().starts_with("int")
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("unsupported auto-round data_type='{dt}' (expected integer W4A16/W8A16)"),
            ));
        }
        if let Some(act_b) = q.get("act_bits").and_then(|v| v.as_u64())
            && act_b < 16
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "unsupported auto-round act_bits={act_b} (sm_86/sm_89 engine requires weight-only W4A16/W8A16 with act_bits >= 16)"
                ),
            ));
        }
        let packing_fmt = q
            .get("packing_format")
            .or_else(|| q.get("backend"))
            .or_else(|| q.get("vllm_backend"))
            .and_then(|v| v.as_str())
            .unwrap_or("auto_round:auto_gptq")
            .trim()
            .to_ascii_lowercase();
        if packing_fmt.contains("fp8")
            || packing_fmt.contains("mxfp")
            || packing_fmt.contains("nvfp")
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("unsupported auto-round packing_format='{packing_fmt}'"),
            ));
        }
        let awq_packing = packing_fmt.contains("awq");
        let bits = q.get("bits").and_then(|v| v.as_u64()).unwrap_or(4) as usize;
        if awq_packing && bits != 4 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "unsupported auto-round AWQ packing with bits={bits} (AWQ packing requires 4-bit)"
                ),
            ));
        }
        let group_size = Self::parse_group_size_i64(q.get("group_size"), 128)?;
        let sym = q.get("sym").and_then(|v| v.as_bool()).unwrap_or(true);
        let desc_act = q.get("desc_act").and_then(|v| v.as_bool()).unwrap_or(false);
        if desc_act && group_size != 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "unsupported auto-round config: desc_act=true",
            ));
        }
        if !sym && !(awq_packing && bits == 4) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "unsupported auto-round config: sym=false with GPTQ packing (requires sym=true or AWQ packing)",
            ));
        }
        Self::validate_bits_and_group_size("auto-round", bits, group_size, !awq_packing)?;
        if let Some(ec) = q
            .get("extra_config")
            .or_else(|| q.get("layer_config"))
            .and_then(|v| v.as_object())
        {
            Self::validate_auto_round_extra_config(ec, bits, group_size, sym, awq_packing)?;
        }
        Ok(QuantScheme::AutoRound {
            bits,
            group_size,
            sym,
            awq_packing,
        })
    }

    fn validate_auto_round_extra_config(
        ec: &serde_json::Map<String, Json>,
        bits: usize,
        group_size: usize,
        sym: bool,
        awq_packing: bool,
    ) -> io::Result<()> {
        for (k, v) in ec {
            let layer_bits = v
                .get("bits")
                .and_then(|x| x.as_u64())
                .map_or(bits, |x| x as usize);
            if layer_bits >= 16 {
                continue;
            }
            if layer_bits != bits {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!(
                        "unsupported mixed-bit AutoRound override in '{}': {layer_bits}-bit (model base is {bits}-bit)",
                        sanitize_diag(k)
                    ),
                ));
            }
            if let Some(dt) = v.get("data_type").and_then(|x| x.as_str())
                && !dt.to_ascii_lowercase().starts_with("int")
            {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!(
                        "unsupported auto-round data_type='{dt}' in '{}' (expected integer W4A16/W8A16)",
                        sanitize_diag(k)
                    ),
                ));
            }
            if let Some(act_b) = v.get("act_bits").and_then(|x| x.as_u64())
                && act_b < 16
            {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!(
                        "unsupported auto-round act_bits={act_b} in '{}'",
                        sanitize_diag(k)
                    ),
                ));
            }
            let layer_gs = if v.get("group_size").is_some() {
                Self::parse_group_size_i64(v.get("group_size"), group_size as i64)?
            } else {
                group_size
            };
            Self::validate_bits_and_group_size("auto-round", layer_bits, layer_gs, !awq_packing)?;
            let layer_sym = v.get("sym").and_then(|x| x.as_bool()).unwrap_or(sym);
            if !layer_sym && !(awq_packing && layer_bits == 4) {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!(
                        "unsupported auto-round sym=false override in '{}' with GPTQ packing",
                        sanitize_diag(k)
                    ),
                ));
            }
        }
        Ok(())
    }

    pub fn num_full_attention_layers(&self) -> usize {
        self.layer_types
            .iter()
            .filter(|&&k| k == LayerKind::FullAttention)
            .count()
    }

    pub const fn kv_heads_compatible_with_tp(&self, tp_size: usize) -> bool {
        if self.num_key_value_heads == 0
            || tp_size == 0
            || (tp_size > 1 && self.num_key_value_heads < 2)
        {
            false
        } else if self.num_key_value_heads >= tp_size {
            self.num_key_value_heads.is_multiple_of(tp_size)
        } else {
            tp_size.is_multiple_of(self.num_key_value_heads)
        }
    }

    pub const fn local_kv_heads(&self, tp_size: usize) -> usize {
        if tp_size <= 1 || self.num_key_value_heads == 0 {
            self.num_key_value_heads
        } else if self.num_key_value_heads >= tp_size {
            self.num_key_value_heads / tp_size
        } else {
            1
        }
    }

    pub const fn kv_head_shard_index(&self, rank: usize, tp_size: usize) -> usize {
        if tp_size <= 1 || self.num_key_value_heads == 0 || self.num_key_value_heads >= tp_size {
            rank
        } else {
            let rep = tp_size / self.num_key_value_heads;
            rank / rep
        }
    }

    pub fn num_linear_attention_layers(&self) -> usize {
        self.layer_types
            .iter()
            .filter(|&&k| k == LayerKind::LinearAttention)
            .count()
    }

    pub fn family(&self) -> ModelFamily {
        ModelFamily::from_config(&self.model_type, &self.architectures)
    }

    pub fn is_muse_glimmer(&self) -> bool {
        self.family() == ModelFamily::MuseGlimmer
    }

    pub fn is_qwen3_vl(&self) -> bool {
        self.family() == ModelFamily::Qwen3Vl
    }

    pub fn is_qwen4_exp(&self) -> bool {
        self.family() == ModelFamily::Qwen4Exp
    }

    /// Per-layer sliding window (`0` = global full attention).
    pub fn layer_sliding_window(&self, layer_idx: usize) -> usize {
        self.layer_windows.get(layer_idx).copied().unwrap_or(0)
    }

    /// Per-layer RoPE base theta (`0.0` = NoPE).
    pub fn layer_rope_theta(&self, layer_idx: usize) -> f32 {
        self.layer_rope_thetas
            .get(layer_idx)
            .copied()
            .unwrap_or(self.rope_theta)
    }

    /// True when the backbone uses Gemma2-style 4-norm sandwich layers (`input` /
    /// `post_attention` / `pre_feedforward` / `post_feedforward`).
    pub fn has_sandwich_norms(&self) -> bool {
        self.is_muse_glimmer()
    }

    /// True when target embeddings pass through a weightless RMSNorm (`embed_norm`).
    pub fn has_embed_norm(&self) -> bool {
        self.is_muse_glimmer()
    }

    /// True when the final layer norm uses `1.0 + weight` (`GemmaRMSNorm`).
    /// `MuseGlimmer`'s final `model.language_model.norm` uses plain `x * weight`.
    pub fn final_norm_is_unit_offset(&self) -> bool {
        !self.is_muse_glimmer()
    }

    pub fn uses_hyper_connection(&self) -> bool {
        self.hc_count > 1
    }

    pub fn uses_mhc(&self) -> bool {
        self.mhc.is_some()
    }

    /// Returns the ordered sequence of physical layer indices executed during a forward pass.
    /// For non-looped models this is `0..num_hidden_layers`; for `SenseNova-Loop` it repeats
    /// `[start..end)` `eval_count` times (`4 + 24*2 + 4 = 56` virtual layers for `SenseNova-Loop-9B`).
    pub fn execution_plan(&self) -> Vec<usize> {
        if let Some(lp) = self.loop_settings {
            let mut plan = Vec::with_capacity(
                lp.start
                    .saturating_add((lp.end - lp.start).saturating_mul(lp.eval_count))
                    .saturating_add(self.num_hidden_layers - lp.end),
            );
            plan.extend(0..lp.start);
            for _ in 0..lp.eval_count {
                plan.extend(lp.start..lp.end);
            }
            plan.extend(lp.end..self.num_hidden_layers);
            plan
        } else {
            (0..self.num_hidden_layers).collect()
        }
    }

    /// Number of full-attention virtual cache layers across [`Self::execution_plan`].
    pub fn exec_full_attn_layer_count(&self) -> usize {
        self.execution_plan()
            .into_iter()
            .filter(|&p| self.layer_types.get(p) == Some(&LayerKind::FullAttention))
            .count()
    }

    /// Number of linear-attention (GDN) virtual state layers across [`Self::execution_plan`].
    pub fn exec_linear_attn_layer_count(&self) -> usize {
        self.execution_plan()
            .into_iter()
            .filter(|&p| self.layer_types.get(p) == Some(&LayerKind::LinearAttention))
            .count()
    }

    fn parse_loop_and_mhc(
        root: &Json,
        tc: &Json,
        num_hidden_layers: usize,
        layer_types: &[LayerKind],
    ) -> io::Result<(Option<LoopSettings>, Option<MhcConfig>)> {
        let loop_settings = if let Some(lp) = root
            .get("loop_settings")
            .or_else(|| tc.get("loop_settings"))
            .filter(|v| !v.is_null())
        {
            let obj = lp.as_object().ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::InvalidData,
                    "loop_settings must be a JSON object",
                )
            })?;
            let get_usize = |key: &str| -> io::Result<usize> {
                obj.get(key)
                    .and_then(|v| v.as_u64())
                    .and_then(|n| usize::try_from(n).ok())
                    .ok_or_else(|| {
                        io::Error::new(
                            io::ErrorKind::InvalidData,
                            format!("invalid loop_settings.{key}"),
                        )
                    })
            };
            let start = get_usize("start")?;
            let end = get_usize("end")?;
            let eval_count = get_usize("eval_count")?;
            const MAX_LOOP_EVAL_COUNT: usize = 16;
            if !(start < end
                && end <= num_hidden_layers
                && (1..=MAX_LOOP_EVAL_COUNT).contains(&eval_count))
            {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!(
                        "invalid loop_settings interval [{start}, {end}) eval_count={eval_count} (max {MAX_LOOP_EVAL_COUNT}) for num_hidden_layers={num_hidden_layers}"
                    ),
                ));
            }
            if let Some(counts) = obj.get("counts").and_then(|v| v.as_array()) {
                let valid = counts.len() == 1 && counts[0].as_u64() == Some(eval_count as u64);
                if !valid {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        "only fixed-count loop_settings (counts == [eval_count]) are supported",
                    ));
                }
            }
            if !layer_types.contains(&LayerKind::FullAttention) {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "loop_settings requires at least one full_attention layer",
                ));
            }
            Some(LoopSettings {
                start,
                end,
                eval_count,
            })
        } else {
            None
        };

        let mhc = if let Some(m) = root
            .get("mhc")
            .or_else(|| tc.get("mhc"))
            .filter(|v| !v.is_null())
        {
            let obj = m.as_object().ok_or_else(|| {
                io::Error::new(io::ErrorKind::InvalidData, "mhc must be a JSON object")
            })?;
            let get_usize = |key: &str| -> io::Result<usize> {
                obj.get(key)
                    .and_then(|v| v.as_u64())
                    .and_then(|n| usize::try_from(n).ok())
                    .ok_or_else(|| {
                        io::Error::new(io::ErrorKind::InvalidData, format!("invalid mhc.{key}"))
                    })
            };
            let start = get_usize("start")?;
            let end = get_usize("end")?;
            let streams = get_usize("streams")?;
            let iterations = get_usize("iterations")?;
            let fixed_identity = obj
                .get("fixed_identity")
                .and_then(|v| v.as_bool())
                .ok_or_else(|| {
                    io::Error::new(
                        io::ErrorKind::InvalidData,
                        "mhc.fixed_identity must be a boolean",
                    )
                })?;
            let pre_scale = obj
                .get("pre_scale")
                .map(|v| {
                    v.as_f64()
                        .map(|x| x as f32)
                        .filter(|x| x.is_finite() && *x > 0.0)
                        .ok_or_else(|| {
                            io::Error::new(io::ErrorKind::InvalidData, "invalid mhc.pre_scale")
                        })
                })
                .transpose()?
                .unwrap_or(1.0);
            const MAX_MHC_ITERATIONS: usize = 256;
            if !(start < end && end <= num_hidden_layers)
                || !matches!(streams, 2 | 4)
                || !(1..=MAX_MHC_ITERATIONS).contains(&iterations)
            {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!(
                        "invalid mhc range [{start}, {end}) streams={streams} iterations={iterations} (max {MAX_MHC_ITERATIONS})"
                    ),
                ));
            }
            if let Some(lp) = loop_settings {
                let phases = [0, lp.start, lp.end, num_hidden_layers];
                let within_phase = phases.windows(2).any(|w| w[0] <= start && end <= w[1]);
                if !within_phase {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        "mhc range cannot cross a loop_settings phase boundary",
                    ));
                }
            }
            Some(MhcConfig {
                start,
                end,
                streams,
                iterations,
                fixed_identity,
                pre_scale,
            })
        } else {
            None
        };

        Ok((loop_settings, mhc))
    }

    pub fn hyper_hidden_size(&self) -> usize {
        self.hidden_size * self.hc_count.max(1)
    }

    pub fn uses_qsa(&self) -> bool {
        self.indexer_n_heads > 0 && self.indexer_head_dim > 0
    }

    pub fn uses_ple(&self) -> bool {
        self.ple_embed_dim > 0 && !self.ple_layer_ids.is_empty()
    }

    /// Resolves the effective `QuantScheme` for routed MoE experts (`mlp.experts.0.gate_proj`).
    pub fn routed_expert_quant_scheme(&self) -> QuantScheme {
        let first_moe_layer = (0..self.num_hidden_layers)
            .find(|l| !self.mlp_only_layers.contains(l))
            .unwrap_or(0);
        for candidate in [
            format!("model.language_model.layers.{first_moe_layer}.mlp.experts.0.gate_proj"),
            format!("model.layers.{first_moe_layer}.mlp.experts.0.gate_proj"),
            format!("layers.{first_moe_layer}.mlp.experts.0.gate_proj"),
        ] {
            if let Ok(resolved) = self.quant.for_linear(&candidate)
                && resolved != QuantScheme::Unquantized
            {
                return resolved;
            }
        }
        self.quant.clone()
    }

    /// Returns the quantization scheme for routed MoE experts in decoder layer `layer_id`.
    pub fn layer_routed_expert_quant_scheme(&self, layer_id: usize) -> QuantScheme {
        if let QuantScheme::CompressedTensors {
            rules: Some(rules),
            ignore,
            ..
        } = &self.quant
            && let Some((bits, group_size, symmetric, code_offset_half)) =
                rules.resolve_moe_layer_expert(layer_id)
        {
            return QuantScheme::CompressedTensors {
                num_bits: bits,
                group_size,
                symmetric,
                code_offset_half,
                ignore: ignore.clone(),
                rules: Some(rules.clone()),
            };
        }
        self.routed_expert_quant_scheme()
    }

    fn layer_routed_expert_bits_and_group_size(
        &self,
        layer_id: usize,
    ) -> Option<(usize, usize, bool, bool)> {
        if let QuantScheme::CompressedTensors {
            rules: Some(rules), ..
        } = &self.quant
        {
            if let Some(info) = rules.resolve_moe_layer_expert(layer_id) {
                return Some(info);
            }
            let first_moe_layer = (0..self.num_hidden_layers)
                .find(|l| !self.mlp_only_layers.contains(l))
                .unwrap_or(0);
            if let Some(info) = rules.resolve_moe_layer_expert(first_moe_layer) {
                return Some(info);
            }
        }
        match &self.quant {
            QuantScheme::CompressedTensors {
                num_bits,
                group_size,
                symmetric,
                code_offset_half,
                ..
            } => Some((*num_bits, *group_size, *symmetric, *code_offset_half)),
            QuantScheme::Gptq {
                bits,
                group_size,
                sym,
                ..
            } => Some((*bits, *group_size, *sym, false)),
            QuantScheme::AutoRound {
                bits,
                group_size,
                sym,
                awq_packing: false,
            } => Some((*bits, *group_size, *sym, false)),
            _ => None,
        }
    }

    /// Unquantized Qwen4 routed weights use host-mapped FP16, not the packed W2/W4 store.
    pub fn uses_host_f16_experts(&self) -> bool {
        self.num_experts != 0 && self.quant == QuantScheme::Unquantized && self.is_qwen4_exp()
    }

    /// Tensor names eligible for mapped expert storage. The native loader requires both
    /// fused banks; router and shared-expert projections stay in the device weight arena.
    #[cfg(any(test, feature = "cuda"))]
    pub(crate) fn is_host_f16_expert_tensor(&self, name: &str) -> bool {
        let name = name.strip_suffix(".weight").unwrap_or(name);
        (name.ends_with(".mlp.experts.gate_up_proj") || name.ends_with(".mlp.experts.down_proj"))
            && self.uses_host_f16_experts()
    }

    /// Returns the per-layer `ExpertPackLayout` (`bits = 2` or `4`)
    /// for decoder layer `layer_id`.
    pub fn layer_moe_expert_pack_layout(
        &self,
        layer_id: usize,
    ) -> Option<crate::moe_offload::ExpertPackLayout> {
        if self.num_experts == 0 || self.uses_host_f16_experts() {
            return None;
        }
        let (raw_bits, raw_gs, _sym, code_offset_half) = self
            .layer_routed_expert_bits_and_group_size(layer_id)
            .unwrap_or_else(|| {
                (
                    self.quant.bits(),
                    self.quant.group_size_or(32),
                    !self.quant.expects_zero_points(),
                    self.quant.u2_code_offset_half(),
                )
            });
        let group_size = if raw_gs > 0 { raw_gs } else { 32 };
        let bits = if raw_bits == 2 { 2 } else { 4 };
        crate::moe_offload::ExpertPackLayout::new_with_bits(
            self.moe_intermediate_size,
            self.hidden_size,
            group_size,
            bits,
        )
        .ok()
        .map(|lay| lay.with_u2_code_offset_half(bits == 2 && code_offset_half))
    }

    /// Returns the shared upper-bound `ExpertPackLayout` across all MoE layers if this model's
    /// MoE geometry supports host/VRAM tiered `U4B8` / `U2B2` expert storage.
    pub fn moe_expert_pack_layout(&self) -> Option<crate::moe_offload::ExpertPackLayout> {
        if self.num_experts == 0 || self.uses_host_f16_experts() {
            return None;
        }
        let mut min_group_size: Option<usize> = None;
        let mut max_bits: usize = 4;
        if self.num_hidden_layers > 0 {
            let mut layer_bits_max = 0usize;
            for layer_id in 0..self.num_hidden_layers {
                if self.mlp_only_layers.contains(&layer_id) {
                    continue;
                }
                let lay = self.layer_moe_expert_pack_layout(layer_id)?;
                min_group_size =
                    Some(min_group_size.map_or(lay.group_size, |g| g.min(lay.group_size)));
                layer_bits_max = layer_bits_max.max(lay.bits);
            }
            if layer_bits_max > 0 {
                max_bits = layer_bits_max.max(4);
            }
        }
        let group_size = min_group_size.unwrap_or_else(|| {
            self.layer_routed_expert_bits_and_group_size(0).map_or_else(
                || self.quant.group_size_or(32),
                |(_, gs, _, _)| if gs > 0 { gs } else { 32 },
            )
        });
        crate::moe_offload::ExpertPackLayout::new_with_bits(
            self.moe_intermediate_size,
            self.hidden_size,
            group_size,
            max_bits,
        )
        .ok()
    }

    /// Total byte footprint of all routed experts across all MoE decoder layers
    /// when stored in their per-layer `U2B2` / `U4B8` `ExpertPackLayout` slots.
    pub fn routed_expert_total_bytes(&self) -> usize {
        let Some(base_layout) = self.moe_expert_pack_layout() else {
            return 0;
        };
        if self.num_hidden_layers == 0 {
            return 0;
        }
        let mut total = 0usize;
        for layer_id in 0..self.num_hidden_layers {
            if self.mlp_only_layers.contains(&layer_id) {
                continue;
            }
            let stride = self
                .layer_moe_expert_pack_layout(layer_id)
                .map_or(base_layout.stride, |l| l.stride);
            total = total.saturating_add(self.num_experts.saturating_mul(stride));
        }
        total
    }

    /// Returns a clone of this config with an explicit planner-resolved MoE residency decision.
    pub fn with_tiered_moe_override(&self, tiered: bool) -> Self {
        let mut cfg = self.clone();
        cfg.tiered_moe_override = Some(tiered);
        cfg
    }

    /// Returns `true` when this checkpoint has a symmetric `U2B2`/`U4B8` packed all-MoE
    /// expert layout that `RankTieredMoe` can offload between VRAM and pinned host RAM.
    pub fn supports_tiered_moe(&self) -> bool {
        self.mlp_only_layers.is_empty()
            && self.moe_expert_pack_layout().is_some()
            && (self.is_qwen4_exp()
                || self
                    .layer_routed_expert_bits_and_group_size(0)
                    .is_some_and(|(bits, gs, sym, _)| sym && matches!(bits, 2 | 4) && gs > 0))
    }

    pub fn uses_tiered_moe(&self) -> bool {
        if !self.supports_tiered_moe() {
            return false;
        }
        if let Some(tiered) = self.tiered_moe_override {
            return tiered;
        }
        // Fallback heuristic when no per-device VRAM planner has resolved residency yet
        // (e.g. standalone config inspection or unit tests): Qwen4 fixtures or >20 GiB experts.
        const TIERED_MOE_MIN_TOTAL_EXPERT_BYTES: usize = 20 * 1024 * 1024 * 1024;
        self.is_qwen4_exp() || self.routed_expert_total_bytes() > TIERED_MOE_MIN_TOTAL_EXPERT_BYTES
    }

    /// Returns true when the checkpoint requires atomic (unsplit) prefix prefill
    /// (`noncausal_full_attention`, `prefix_bidir`, or multi-pass `midloop`).
    pub fn requires_atomic_prefix_prefill(&self) -> bool {
        self.noncausal_full_attention
            || self.prefix_bidir
            || self.midloop.iter().any(|&(_, _, passes)| passes > 1)
    }

    pub fn qsa_output_width(&self) -> usize {
        if self.uses_qsa() {
            self.indexer_budget + self.indexer_compress_ratio.saturating_sub(1)
        } else {
            0
        }
    }

    /// Sorted unique 0-based layer indices that host a PLE module.
    pub fn ple_layer_indices(&self) -> Vec<usize> {
        let mut indices: Vec<usize> = self
            .ple_layer_ids
            .iter()
            .filter_map(|&abs_id| abs_id.checked_sub(1))
            .collect();
        indices.sort_unstable();
        indices.dedup();
        indices
    }

    pub fn num_ple_layers(&self) -> usize {
        self.ple_layer_indices().len()
    }

    /// Returns the dense `0..num_ple_layers` index if `layer_idx` (0-based) owns a PLE layer.
    pub fn ple_dense_layer_index(&self, layer_idx: usize) -> Option<usize> {
        self.ple_layer_indices().binary_search(&layer_idx).ok()
    }

    /// Number of prior dilated conv steps retained in `StateBundle::ple_conv_state`:
    /// `(ple_conv_kernel_size - 1) * ngram_size` (`(4 - 1) * 3 = 9` for `Qwen3.8-Flash-Next`).
    pub fn ple_conv_state_len(&self) -> usize {
        if self.ple_conv_kernel_size <= 1 || self.ngram_size == 0 {
            0
        } else {
            (self.ple_conv_kernel_size - 1) * self.ngram_size
        }
    }
}
