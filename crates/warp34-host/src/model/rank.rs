//! Per-device model residency, capacity planning, and loading.

pub(super) use super::rank_capacity::*;
use super::*;

#[cfg(feature = "cuda")]
pub(crate) type SpecVerifyGraphKey = (usize, bool, DecodeGraphSampleMode, GraphLoraMode);
#[cfg(feature = "cuda")]
pub(crate) type BatchedSpecVerifyGraphKey = (
    usize,
    usize,
    usize,
    bool,
    DecodeGraphSampleMode,
    GraphLoraMode,
);
#[cfg(feature = "cuda")]
pub(crate) type BatchedDecodeGraphKey = (usize, bool, DecodeGraphSampleMode, GraphLoraMode);

/// Shared PLE lookup data and rank-local staging buffers.
#[cfg(feature = "cuda")]
pub struct PleRankRuntime {
    pub hasher: Arc<crate::ple::PleNgramHasher>,
    pub mmap_table: Arc<crate::ple::PleMmapTable>,
    pub staging_dev: DeviceBuffer,
    pub host_scratch: crate::cuda::MappedHostBuffer,
    pub host_slot: usize,
    pub ids_scratch: Vec<i64>,
    pub slice_tokens_scratch: Vec<i32>,
    pub slice_q_start_scratch: Vec<i32>,
    pub slice_st_in_scratch: Vec<i32>,
    pub slice_st_out_scratch: Vec<i32>,
    pub slice_has_init_scratch: Vec<u8>,
    pub slice_ckpt_dst_scratch: Vec<i32>,
    pub slice_ckpt_off_scratch: Vec<i32>,
}

#[cfg(feature = "cuda")]
impl PleRankRuntime {
    pub(super) fn staged_row_bytes(&self) -> usize {
        self.hasher.ngram_heads * self.mmap_table.staged_bytes_per_head()
    }

    pub(super) fn ensure_staging_rows(&self, rows: usize, context: &'static str) -> Result<()> {
        if rows > self.staging_dev.len_bytes / self.staged_row_bytes() {
            return Err(loader_err(context));
        }
        Ok(())
    }
}

/// One rank of a Qwen 3.5 / 3.8 model resident on a single GPU.
#[cfg(feature = "cuda")]
pub struct Qwen3_5ModelRank {
    pub rank: usize,
    pub tp_size: usize,
    pub device: CudaDevice,
    pub stream: CudaStream,
    pub cublas: CublasHandle,
    pub cfg: ModelConfig,
    pub weight_arena: DeviceArena,
    pub scratch_arena: DeviceArena,
    pub batch_meta_arena: DeviceArena,
    pub marlin_ws: DeviceBuffer,
    pub embed_tokens_ptr: u64,
    pub host_embed_tokens: Option<std::sync::Arc<crate::cuda::MappedHostBuffer>>,
    pub final_residual: FinalResidual,
    pub lm_head: Option<LinearProj>,
    pub local_vocab_size: usize,
    pub vocab_offset: usize,
    pub layers: Vec<DecoderLayerWeights>,
    /// Ordered physical layer indices executed per forward pass (`0..num_hidden_layers` for
    /// non-looped models; repeated `[start..end)` for `SenseNova-Loop`).
    pub execution_plan: Vec<usize>,
    /// Per-execution-step ordinal into `kv_pool.layers` (for full attention) or
    /// `state_pool.layers` (for linear attention), giving each loop visit an independent cache slot.
    pub exec_cache_ordinals: Vec<usize>,
    pub kv_pool: KvPool,
    pub state_pool: StateBundlePool,
    pub checkpoint_pool: Option<crate::cache::GdnCheckpointPool>,
    pub decode_io: DecodeGraphIo,
    pub decode_graph: Vec<((bool, GraphLoraMode), u64, CudaGraph)>,
    pub spec_verify_io: SpecVerifyGraphIo,
    pub spec_verify_graphs: Vec<(SpecVerifyGraphKey, u64, CudaGraph)>,
    pub failed_spec_verify_keys: Vec<SpecVerifyGraphKey>,
    pub batched_spec_verify_io: BatchedSpecVerifyGraphIo,
    pub batched_spec_verify_graphs: Vec<(BatchedSpecVerifyGraphKey, u64, CudaGraph)>,
    pub failed_batched_spec_verify_keys: Vec<BatchedSpecVerifyGraphKey>,
    pub batched_decode_io: BatchedDecodeGraphIo,
    pub batched_decode_graphs: Vec<(BatchedDecodeGraphKey, u64, CudaGraph)>,
    pub aux_stream: CudaStream,
    pub aux_marlin_ws: DeviceBuffer,
    pub aux_fork_event: crate::cuda::CudaEvent,
    pub aux_join_event: crate::cuda::CudaEvent,
    pub capacity_plan: CapacityPlan,
    pub tap_layer_ids: Vec<usize>,
    pub tap_final_postnorm: bool,
    pub hc_tap_next_attn_mix: bool,
    pub tap_aux_bf16: Option<DeviceBuffer>,
    /// Selected-row local-vocabulary logits for native processed verification.
    pub speculative_logits: Option<DeviceBuffer>,
    pub speculative_logits_rows: usize,
    pub last_logits_ptr: u64,
    pub last_logits_rows: usize,
    pub captured_decode_logits_ptr: u64,
    pub last_final_hidden_f16: Option<DeviceBuffer>,
    pub max_tap_rows: usize,
    pub current_pos_plane_stride: i32,
    pub pending_visual_splice: Option<(u64, u64, usize)>,
    pub(crate) vision_splice_idx: Option<DeviceBuffer>,
    pub(crate) vision_splice_emb: Option<DeviceBuffer>,
    pub last_norm_hidden_ptr: u64,
    pub last_norm_hidden_rows: usize,
    pub last_mtp_hidden_ptr: u64,
    pub last_mtp_hidden_rows: usize,
    pub last_batch_state_slots: Vec<usize>,
    pub tiered_moe: Option<crate::moe_offload::RankTieredMoe>,
    pub tiered_moe_hot_per_layer: usize,
    pub ple_runtime: Option<PleRankRuntime>,
    pub lora_runtime: Option<crate::lora::RankLoraRuntime>,
    pub is_capturing_graph: bool,
}

#[cfg(feature = "cuda")]
enum PreloadedAttnShards {
    FullAttention {
        qkv_shard: RawLinearHost,
        output_gate_shard: Option<RawLinearHost>,
        o_shard: RawLinearHost,
    },
    LinearAttention {
        qkvz_shard: RawLinearHost,
        ba_shard: RawLinearHost,
        out_shard: RawLinearHost,
    },
}

#[cfg(feature = "cuda")]
struct PreloadedLayerShards {
    attn: PreloadedAttnShards,
    dense_ffn: Option<(RawLinearHost, RawLinearHost)>,
}

#[cfg(feature = "cuda")]
fn prepare_layer_linear_shards(
    archive: &SafetensorsArchive,
    cfg: &ModelConfig,
    layer_id: usize,
    rank: usize,
    tp_size: usize,
) -> Result<PreloadedLayerShards> {
    let pfx = format!("model.layers.{layer_id}");
    let local_q_heads = cfg.num_attention_heads / tp_size;
    let local_kv_heads = cfg.local_kv_heads(tp_size);
    let kv_shard_idx = cfg.kv_head_shard_index(rank, tp_size);
    let is_muse_glimmer = cfg.is_muse_glimmer();
    let q_mult = if is_muse_glimmer { 1 } else { 2 };
    let q_gate_total = cfg.num_attention_heads * cfg.head_dim * q_mult;
    let q_gate_local = local_q_heads * cfg.head_dim * q_mult;
    let kv_local = local_kv_heads * cfg.head_dim;

    let gdn_k_total = cfg.linear_num_key_heads * cfg.linear_key_head_dim;
    let gdn_v_total = cfg.linear_num_value_heads * cfg.linear_value_head_dim;
    let gdn_k_local = gdn_k_total / tp_size;
    let gdn_v_local = gdn_v_total / tp_size;
    let local_v_heads = cfg.linear_num_value_heads / tp_size;
    let local_interm = cfg.intermediate_size / tp_size;

    let is_moe_layer = cfg.num_experts > 0
        && !cfg.mlp_only_layers.contains(&layer_id)
        && (archive
            .resolve_name(&format!("{pfx}.mlp.gate.weight"))
            .is_some()
            || archive
                .resolve_name(&format!("{pfx}.mlp.gate.weight_packed"))
                .is_some()
            || archive
                .resolve_name(&format!("{pfx}.mlp.gate.qweight"))
                .is_some());

    let pfx_ref = pfx.as_str();
    std::thread::scope(|s| -> Result<PreloadedLayerShards> {
        let ffn_handle = (!is_moe_layer).then(|| {
            let gate_h = s.spawn(move || -> Result<RawLinearHost> {
                RawLinearHost::load_row_shard(
                    archive,
                    &format!("{pfx_ref}.mlp.gate_proj"),
                    &cfg.quant,
                    rank * local_interm,
                    (rank + 1) * local_interm,
                )
            });
            let up_h = s.spawn(move || -> Result<RawLinearHost> {
                RawLinearHost::load_row_shard(
                    archive,
                    &format!("{pfx_ref}.mlp.up_proj"),
                    &cfg.quant,
                    rank * local_interm,
                    (rank + 1) * local_interm,
                )
            });
            let down_h = s.spawn(move || -> Result<RawLinearHost> {
                RawLinearHost::load(archive, &format!("{pfx_ref}.mlp.down_proj"), &cfg.quant)?
                    .into_slice_cols(rank * local_interm, (rank + 1) * local_interm)
            });
            (gate_h, up_h, down_h)
        });

        let attn = match cfg.layer_types[layer_id] {
            LayerKind::FullAttention => {
                let q_h = s.spawn(move || -> Result<RawLinearHost> {
                    let q_shard = RawLinearHost::load_row_shard(
                        archive,
                        &format!("{pfx_ref}.self_attn.q_proj"),
                        &cfg.quant,
                        rank * q_gate_local,
                        (rank + 1) * q_gate_local,
                    )?;
                    debug_assert_eq!(q_shard.size_check() * tp_size, q_gate_total);
                    Ok(q_shard)
                });
                let k_h = s.spawn(move || -> Result<RawLinearHost> {
                    RawLinearHost::load_row_shard(
                        archive,
                        &format!("{pfx_ref}.self_attn.k_proj"),
                        &cfg.quant,
                        kv_shard_idx * kv_local,
                        (kv_shard_idx + 1) * kv_local,
                    )
                });
                let v_h = s.spawn(move || -> Result<RawLinearHost> {
                    RawLinearHost::load_row_shard(
                        archive,
                        &format!("{pfx_ref}.self_attn.v_proj"),
                        &cfg.quant,
                        kv_shard_idx * kv_local,
                        (kv_shard_idx + 1) * kv_local,
                    )
                });
                let o_cols = local_q_heads * cfg.head_dim;
                let o_h = s.spawn(move || -> Result<RawLinearHost> {
                    RawLinearHost::load(
                        archive,
                        &format!("{pfx_ref}.self_attn.o_proj"),
                        &cfg.quant,
                    )?
                    .into_slice_cols(rank * o_cols, (rank + 1) * o_cols)
                });
                let gate_h = is_muse_glimmer.then(|| {
                    s.spawn(move || -> Result<RawLinearHost> {
                        let gate_prefix = if archive
                            .resolve_name(&format!("{pfx_ref}.self_attn.gate_proj.weight"))
                            .is_some()
                            || archive
                                .resolve_name(&format!(
                                    "{pfx_ref}.self_attn.gate_proj.weight_packed"
                                ))
                                .is_some()
                            || archive
                                .resolve_name(&format!("{pfx_ref}.self_attn.gate_proj.qweight"))
                                .is_some()
                        {
                            format!("{pfx_ref}.self_attn.gate_proj")
                        } else {
                            format!("{pfx_ref}.self_attn.output_gate_proj")
                        };
                        RawLinearHost::load_row_shard(
                            archive,
                            &gate_prefix,
                            &cfg.quant,
                            rank * o_cols,
                            (rank + 1) * o_cols,
                        )
                    })
                });
                let q_shard = q_h
                    .join()
                    .map_err(|_| loader_err("q_proj loader panicked"))??;
                let k_shard = k_h
                    .join()
                    .map_err(|_| loader_err("k_proj loader panicked"))??;
                let v_shard = v_h
                    .join()
                    .map_err(|_| loader_err("v_proj loader panicked"))??;
                let o_shard = o_h
                    .join()
                    .map_err(|_| loader_err("o_proj loader panicked"))??;
                let output_gate_shard = match gate_h {
                    Some(h) => Some(
                        h.join()
                            .map_err(|_| loader_err("self_attn.gate_proj loader panicked"))??,
                    ),
                    None => None,
                };
                let qkv_shard = RawLinearHost::concat_rows(&[q_shard, k_shard, v_shard])?;
                PreloadedAttnShards::FullAttention {
                    qkv_shard,
                    output_gate_shard,
                    o_shard,
                }
            }
            LayerKind::LinearAttention => {
                let qkv_h = s.spawn(move || -> Result<Vec<RawLinearHost>> {
                    let qkv_pfx = format!("{pfx_ref}.linear_attn.in_proj_qkv");
                    if tp_size == 1 {
                        let raw_qkv = RawLinearHost::load(archive, &qkv_pfx, &cfg.quant)?;
                        if raw_qkv.dims().0 == 2 * gdn_k_total + gdn_v_total {
                            return Ok(vec![raw_qkv]);
                        }
                        let q_part = raw_qkv.slice_rows(0, gdn_k_local);
                        let k_part = raw_qkv.slice_rows(gdn_k_total, gdn_k_total + gdn_k_local);
                        let v_part =
                            raw_qkv.slice_rows(2 * gdn_k_total, 2 * gdn_k_total + gdn_v_local);
                        return Ok(vec![q_part, k_part, v_part]);
                    }
                    let q_part = RawLinearHost::load_row_shard(
                        archive,
                        &qkv_pfx,
                        &cfg.quant,
                        rank * gdn_k_local,
                        (rank + 1) * gdn_k_local,
                    )?;
                    let k_part = RawLinearHost::load_row_shard(
                        archive,
                        &qkv_pfx,
                        &cfg.quant,
                        gdn_k_total + rank * gdn_k_local,
                        gdn_k_total + (rank + 1) * gdn_k_local,
                    )?;
                    let v_part = RawLinearHost::load_row_shard(
                        archive,
                        &qkv_pfx,
                        &cfg.quant,
                        2 * gdn_k_total + rank * gdn_v_local,
                        2 * gdn_k_total + (rank + 1) * gdn_v_local,
                    )?;
                    Ok(vec![q_part, k_part, v_part])
                });
                let z_h = s.spawn(move || -> Result<RawLinearHost> {
                    RawLinearHost::load_row_shard(
                        archive,
                        &format!("{pfx_ref}.linear_attn.in_proj_z"),
                        &cfg.quant,
                        rank * gdn_v_local,
                        (rank + 1) * gdn_v_local,
                    )
                });
                let b_h = s.spawn(move || -> Result<RawLinearHost> {
                    RawLinearHost::load_row_shard(
                        archive,
                        &format!("{pfx_ref}.linear_attn.in_proj_b"),
                        &cfg.quant,
                        rank * local_v_heads,
                        (rank + 1) * local_v_heads,
                    )
                });
                let a_h = s.spawn(move || -> Result<RawLinearHost> {
                    RawLinearHost::load_row_shard(
                        archive,
                        &format!("{pfx_ref}.linear_attn.in_proj_a"),
                        &cfg.quant,
                        rank * local_v_heads,
                        (rank + 1) * local_v_heads,
                    )
                });
                let out_h = s.spawn(move || -> Result<RawLinearHost> {
                    RawLinearHost::load(
                        archive,
                        &format!("{pfx_ref}.linear_attn.out_proj"),
                        &cfg.quant,
                    )?
                    .into_slice_cols(rank * gdn_v_local, (rank + 1) * gdn_v_local)
                });
                let mut qkvz_parts = qkv_h
                    .join()
                    .map_err(|_| loader_err("in_proj_qkv loader panicked"))??;
                let z_shard = z_h
                    .join()
                    .map_err(|_| loader_err("in_proj_z loader panicked"))??;
                let b_shard = b_h
                    .join()
                    .map_err(|_| loader_err("in_proj_b loader panicked"))??;
                let a_shard = a_h
                    .join()
                    .map_err(|_| loader_err("in_proj_a loader panicked"))??;
                let out_shard = out_h
                    .join()
                    .map_err(|_| loader_err("out_proj loader panicked"))??;
                qkvz_parts.push(z_shard);
                let qkvz_shard = RawLinearHost::concat_rows(&qkvz_parts)?;
                let ba_shard = RawLinearHost::concat_rows(&[b_shard, a_shard])?;
                PreloadedAttnShards::LinearAttention {
                    qkvz_shard,
                    ba_shard,
                    out_shard,
                }
            }
        };

        let dense_ffn = if let Some((gate_h, up_h, down_h)) = ffn_handle {
            let gate_shard = gate_h
                .join()
                .map_err(|_| loader_err("gate_proj loader panicked"))??;
            let up_shard = up_h
                .join()
                .map_err(|_| loader_err("up_proj loader panicked"))??;
            let down_shard = down_h
                .join()
                .map_err(|_| loader_err("down_proj loader panicked"))??;
            let gate_up_shard = RawLinearHost::concat_rows(&[gate_shard, up_shard])?;
            Some((gate_up_shard, down_shard))
        } else {
            None
        };

        Ok(PreloadedLayerShards { attn, dense_ffn })
    })
}

/// Phase-1 rank state after target non-MoE weights, scratch arena, and auxiliary streams
/// have been allocated on the GPU and temporary repack staging has been freed, prior to
/// initializing `PleRankRuntime`, `RankTieredMoe`, `StateBundlePool`, and `KvPool`.
#[cfg(feature = "cuda")]
pub(super) struct PrePoolModelRank {
    rank: usize,
    tp_size: usize,
    device_id: i32,
    device: CudaDevice,
    stream: CudaStream,
    cublas: CublasHandle,
    cfg: ModelConfig,
    total_vram: usize,
    free_vram: usize,
    est_weight_bytes: usize,
    local_kv_heads: usize,
    local_v_heads: usize,
    gdn_k_local: usize,
    gdn_v_local: usize,
    local_vocab_size: usize,
    vocab_offset: usize,
    full_attn_layer_ids: Vec<usize>,
    gdn_layer_ids: Vec<usize>,
    execution_plan: Vec<usize>,
    exec_cache_ordinals: Vec<usize>,
    weight_arena: DeviceArena,
    scratch_arena: DeviceArena,
    batch_meta_arena: DeviceArena,
    marlin_ws: DeviceBuffer,
    embed_tokens_ptr: u64,
    host_embed_tokens: Option<std::sync::Arc<crate::cuda::MappedHostBuffer>>,
    final_residual: FinalResidual,
    lm_head: Option<LinearProj>,
    layers: Vec<DecoderLayerWeights>,
    aux_stream: CudaStream,
    aux_marlin_ws: DeviceBuffer,
    aux_fork_event: crate::cuda::CudaEvent,
    aux_join_event: crate::cuda::CudaEvent,
}

#[cfg(feature = "cuda")]
impl Qwen3_5ModelRank {
    pub fn attach_lora_adapters(
        &mut self,
        adapters: &[crate::lora::LoraAdapterHost],
    ) -> Result<()> {
        self.device.make_current()?;
        self.decode_graph.clear();
        self.spec_verify_graphs.clear();
        self.failed_spec_verify_keys.clear();
        self.batched_spec_verify_graphs.clear();
        self.failed_batched_spec_verify_keys.clear();
        self.batched_decode_graphs.clear();
        if !adapters.is_empty() {
            let target_scratch = if adapters
                .iter()
                .any(|ad| ad.midloop.iter().any(|&(_, _, passes)| passes > 1))
            {
                960 * 1024 * 1024
            } else {
                crate::scheduler::TIERED_MOE_SCRATCH_ARENA_BYTES
            };
            if self.scratch_arena.capacity() < target_scratch {
                self.scratch_arena = DeviceArena::new(self.device.device_id, 4096)?;
                self.scratch_arena = DeviceArena::new(self.device.device_id, target_scratch)?;
            }
        }
        self.lora_runtime = crate::lora::attach_lora_to_rank(
            &self.cfg,
            self.rank,
            self.tp_size,
            self.device.device_id,
            &self.stream,
            &mut self.layers,
            &mut self.lm_head,
            adapters,
        )?;
        Ok(())
    }

    #[inline]
    pub fn set_lora_uniform(&self, lora_id: i32) {
        if let Some(rt) = &self.lora_runtime {
            rt.state.set_uniform(lora_id);
        }
    }

    #[inline]
    pub fn bind_graph_lora_mode(&self, lora_mode: GraphLoraMode, token_lora_ids_ptr: u64) {
        let Some(rt) = &self.lora_runtime else {
            return;
        };
        match lora_mode {
            GraphLoraMode::BaseOnly => rt.state.set_uniform(crate::lora::BASE_MODEL_LORA_ID),
            GraphLoraMode::Uniform(lid) => rt.state.set_uniform(lid),
            GraphLoraMode::Mixed => rt.state.set_device_ids(token_lora_ids_ptr),
        }
    }

    pub fn bind_lora_for_batch(
        &mut self,
        uniform_lora_id: Option<i32>,
        flat_token_lora_ids: Option<&[i32]>,
    ) -> Result<()> {
        let Some(rt) = &self.lora_runtime else {
            return Ok(());
        };
        if let Some(ids) = flat_token_lora_ids {
            let d_ptr = self.batch_meta_arena.upload_slice(ids, &self.stream)?;
            rt.state.set_device_ids(d_ptr);
        } else {
            rt.state
                .set_uniform(uniform_lora_id.unwrap_or(crate::lora::BASE_MODEL_LORA_ID));
        }
        Ok(())
    }

    pub fn load_rank(
        archive: &SafetensorsArchive,
        cfg: &ModelConfig,
        rank: usize,
        tp_size: usize,
        device_id: i32,
        kv_policy: KvFormatPolicy,
        requested_kv_pages: Option<usize>,
    ) -> Result<Self> {
        Self::load_rank_with_capacity(
            archive,
            cfg,
            rank,
            tp_size,
            device_id,
            kv_policy,
            PoolCapacity {
                kv_pages: requested_kv_pages,
                ..PoolCapacity::default()
            },
            None,
        )
    }

    fn validate_tp_geometry(cfg: &ModelConfig, tp_size: usize) -> Result<()> {
        if !matches!(tp_size, 1 | 2 | 4) {
            return Err(loader_err_msg(format!(
                "unsupported tp_size={tp_size} (warp34 supports TP=1, TP=2, or TP=4)"
            )));
        }
        if cfg.vocab_size == 0 || !cfg.vocab_size.is_multiple_of(tp_size) {
            return Err(loader_err_msg(format!(
                "vocab_size={} is not divisible by tp_size={tp_size}",
                cfg.vocab_size
            )));
        }
        if cfg.num_full_attention_layers() > 0 {
            if cfg.num_attention_heads == 0
                || cfg.num_key_value_heads == 0
                || !cfg.num_attention_heads.is_multiple_of(tp_size)
                || !cfg.kv_heads_compatible_with_tp(tp_size)
            {
                return Err(loader_err_msg(format!(
                    "attention heads (q={}, kv={}) are not compatible with tp_size={tp_size}; retry with --tp 1",
                    cfg.num_attention_heads, cfg.num_key_value_heads
                )));
            }
            let local_kv = cfg.local_kv_heads(tp_size);
            if !(cfg.num_attention_heads / tp_size).is_multiple_of(local_kv) {
                return Err(loader_err_msg(format!(
                    "local Q heads ({}) must be a multiple of local KV heads ({local_kv})",
                    cfg.num_attention_heads / tp_size,
                )));
            }
        }
        if cfg.num_linear_attention_layers() > 0 {
            if cfg.linear_num_key_heads == 0
                || cfg.linear_num_value_heads == 0
                || !cfg.linear_num_key_heads.is_multiple_of(tp_size)
                || !cfg.linear_num_value_heads.is_multiple_of(tp_size)
            {
                return Err(loader_err_msg(format!(
                    "GDN linear_attn heads (k={}, v={}) are not divisible by tp_size={tp_size}; retry with --tp 1",
                    cfg.linear_num_key_heads, cfg.linear_num_value_heads
                )));
            }
            let lk = cfg.linear_num_key_heads / tp_size;
            let lv = cfg.linear_num_value_heads / tp_size;
            if !lv.is_multiple_of(lk) {
                return Err(loader_err_msg(format!(
                    "GDN local value heads ({lv}) must be an integer multiple of local key heads ({lk})"
                )));
            }
        }
        if cfg.num_experts > 0 {
            if cfg.uses_tiered_moe() {
                if !cfg.num_experts.is_multiple_of(tp_size)
                    || cfg.moe_intermediate_size == 0
                    || !cfg.moe_intermediate_size.is_multiple_of(8)
                {
                    return Err(loader_err_msg(format!(
                        "tiered MoE num_experts={} / moe_intermediate_size={} incompatible with TP={tp_size}",
                        cfg.num_experts, cfg.moe_intermediate_size
                    )));
                }
            } else if cfg.moe_intermediate_size == 0
                || !cfg.moe_intermediate_size.is_multiple_of(tp_size * 8)
            {
                return Err(loader_err_msg(format!(
                    "moe_intermediate_size={} must be divisible by {} for TP={tp_size}",
                    cfg.moe_intermediate_size,
                    tp_size * 8
                )));
            }
            if cfg.shared_expert_intermediate_size > 0
                && !cfg.shared_expert_intermediate_size.is_multiple_of(tp_size)
            {
                return Err(loader_err_msg(format!(
                    "shared_expert_intermediate_size={} is not divisible by tp_size={tp_size}",
                    cfg.shared_expert_intermediate_size
                )));
            }
        }
        if (cfg.num_experts == 0 || !cfg.mlp_only_layers.is_empty())
            && cfg.intermediate_size > 0
            && !cfg.intermediate_size.is_multiple_of(tp_size)
        {
            return Err(loader_err_msg(format!(
                "intermediate_size={} is not divisible by tp_size={tp_size}",
                cfg.intermediate_size
            )));
        }
        Ok(())
    }

    fn fused_row_siblings(base_name: &str) -> Option<(&str, &'static [&'static str])> {
        for (suffix, group) in [
            (".self_attn.q_proj", &["q_proj", "k_proj", "v_proj"][..]),
            (".self_attn.k_proj", &["q_proj", "k_proj", "v_proj"][..]),
            (".self_attn.v_proj", &["q_proj", "k_proj", "v_proj"][..]),
            (
                ".linear_attn.in_proj_qkv",
                &["in_proj_qkv", "in_proj_z"][..],
            ),
            (".linear_attn.in_proj_z", &["in_proj_qkv", "in_proj_z"][..]),
            (".linear_attn.in_proj_b", &["in_proj_b", "in_proj_a"][..]),
            (".linear_attn.in_proj_a", &["in_proj_b", "in_proj_a"][..]),
            (".mlp.gate_proj", &["gate_proj", "up_proj"][..]),
            (".mlp.up_proj", &["gate_proj", "up_proj"][..]),
            (".shared_expert.gate_proj", &["gate_proj", "up_proj"][..]),
            (".shared_expert.up_proj", &["gate_proj", "up_proj"][..]),
        ] {
            if base_name.ends_with(suffix) {
                let stem_end = base_name.rfind('.').unwrap_or(base_name.len());
                return Some((&base_name[..stem_end], group));
            }
        }
        None
    }

    pub(super) fn estimate_weight_arena_bytes(
        cfg: &ModelConfig,
        archive: &SafetensorsArchive,
        tp_size: usize,
        requested_kv_pages: Option<usize>,
    ) -> usize {
        let embed_fp16_aligned = (cfg
            .vocab_size
            .saturating_mul(cfg.hidden_size)
            .saturating_mul(2))
        .saturating_add(255)
            & !255;
        let mut replicated_bytes = if cfg.uses_tiered_moe() && !cfg.tie_word_embeddings {
            0
        } else {
            embed_fp16_aligned
        };
        let mut sharded_bytes = 0usize;
        if cfg.tie_word_embeddings && tp_size > 1 {
            let lm_shard = ((cfg.vocab_size / tp_size)
                .saturating_mul(cfg.hidden_size)
                .saturating_mul(2))
            .saturating_add(255)
                & !255;
            replicated_bytes = replicated_bytes.saturating_add(lm_shard);
        }

        let bits = cfg.quant.bits();
        let pack_factor = if bits == 8 { 4usize } else { 8usize };

        for (name, info) in archive.iter_entries() {
            if name.starts_with("visual.")
                || name.contains(".visual.")
                || name.starts_with("vision_tower.")
                || name.contains(".vision_tower.")
                || name.starts_with("vision_adapter.")
                || name.contains(".vision_adapter.")
                || name.starts_with("vision_projection.")
                || name.contains(".vision_projection.")
                || name.starts_with("mtp.")
                || name.contains(".mtp.")
                || name.contains("embed_tokens.")
                || (cfg.tie_word_embeddings
                    && (name.starts_with("lm_head.") || name.contains(".lm_head.")))
                || name.ends_with(".g_idx")
                || name.ends_with(".weight_g_idx")
                || name.ends_with(".weight_shape")
                || (name.ends_with(".qzeros") && !cfg.quant.expects_zero_points())
                || cfg.is_host_f16_expert_tensor(name)
                || (name.contains(".experts.") && cfg.uses_tiered_moe())
                || (name.contains(".ple_embedding.")
                    && (!name.ends_with(".weight_scale") || info.num_elems() > 1))
            {
                continue;
            }
            let is_replicated = name.contains("norm.")
                || name.contains("hyper_connection")
                || name.contains(".mhc_attn.")
                || name.contains(".mhc_ffn.")
                || name.contains(".ple.")
                || name.contains(".indexer.")
                || name.ends_with(".mlp.gate.weight")
                || name.ends_with(".mlp.gate.weight_packed")
                || name.ends_with(".mlp.gate.weight_scale")
                || name.ends_with(".mlp.gate.weight_zero_point")
                || name.ends_with(".mlp.gate.qweight")
                || name.ends_with(".mlp.gate.scales")
                || name.ends_with(".mlp.gate.qzeros")
                || name.contains(".shared_expert_gate.");
            let is_col_sharded = name.contains(".o_proj.")
                || name.contains(".out_proj.")
                || name.contains(".down_proj.");
            let raw_gpu_bytes = match info.dtype.as_str() {
                "F16" | "BF16" => {
                    // Online-quantize untied `lm_head.weight` (`N = 248320`) to `MarlinW8A16`
                    // while keeping hyper-connection spine matrices in exact `DenseF16`.
                    let online_u8_gs = if info.shape.len() == 2
                        && (name == "lm_head.weight" || name.ends_with(".lm_head.weight"))
                    {
                        RawLinearHost::lm_head_online_u8_group_size(
                            cfg,
                            info.shape[0] / tp_size.max(1),
                            info.shape[1],
                        )
                    } else {
                        None
                    };
                    if let Some(gs) = online_u8_gs {
                        info.num_elems()
                            .saturating_add((info.num_elems() / gs).saturating_mul(2))
                    } else {
                        info.num_elems().saturating_mul(2)
                    }
                }
                "F32" => {
                    if name.ends_with(".A_log")
                        || name.contains(".mhc_attn.")
                        || name.contains(".mhc_ffn.")
                    {
                        info.num_elems().saturating_mul(4)
                    } else {
                        info.num_elems().saturating_mul(2)
                    }
                }
                "I32" | "U32" => {
                    let is_expert = name.contains(".experts.");
                    if is_expert
                        && info.shape.len() == 2
                        && (name.ends_with(".weight_packed") || name.ends_with(".qweight"))
                    {
                        info.len_bytes as usize
                    } else {
                        let skinny_dequant = if !is_expert
                            && info.shape.len() == 2
                            && (name.ends_with(".weight_packed") || name.ends_with(".qweight"))
                        {
                            let base_name = name
                                .trim_end_matches(".weight_packed")
                                .trim_end_matches(".qweight");
                            cfg.quant.for_linear(base_name).map(|t_quant| {
                                let t_bits = t_quant.bits();
                                let t_pf = match t_bits {
                                    2 => 16usize,
                                    8 => 4usize,
                                    _ => pack_factor,
                                };
                                let (n, k) =
                                    if t_quant.is_awq_packing() && name.ends_with(".qweight") {
                                        (info.shape[1] * 8, info.shape[0])
                                    } else if name.ends_with(".qweight") {
                                        (info.shape[1], info.shape[0] * t_pf)
                                    } else {
                                        (info.shape[0], info.shape[1] * t_pf)
                                    };
                                let (local_n, local_k) = if is_replicated {
                                    (n, k)
                                } else if is_col_sharded {
                                    (n, k.div_ceil(tp_size))
                                } else {
                                    (n.div_ceil(tp_size), k)
                                };
                                let marlin_ok = (local_n % 64 == 0 && local_k % 128 == 0)
                                    || (local_n % 128 == 0 && local_k % 64 == 0);
                                let gs = t_quant.group_size_or(local_k);
                                let gs_ok = (t_quant.is_channelwise()
                                    || matches!(gs, 32 | 64 | 128))
                                    && (gs == 0 || local_k.is_multiple_of(gs));
                                if !marlin_ok || !gs_ok {
                                    Some(n * k * 2)
                                } else if let Some((parent, group)) =
                                    Self::fused_row_siblings(base_name)
                                {
                                    let mut dequant_f16 = false;
                                    let mut widen_w2_to_w4 = false;
                                    for sib in group {
                                        let sib_name = format!("{parent}.{sib}");
                                        let sib_has_packed = archive
                                            .resolve_name(&format!("{sib_name}.weight_packed"))
                                            .is_some()
                                            || archive
                                                .resolve_name(&format!("{sib_name}.qweight"))
                                                .is_some();
                                        let sib_has_f16 = archive
                                            .resolve_name(&format!("{sib_name}.weight"))
                                            .is_some();
                                        if !sib_has_packed && sib_has_f16 {
                                            dequant_f16 = true;
                                            break;
                                        }
                                        let Ok(sib_quant) = cfg.quant.for_linear(&sib_name) else {
                                            dequant_f16 = true;
                                            break;
                                        };
                                        if sib_quant == t_quant {
                                            continue;
                                        }
                                        if matches!(t_bits, 2 | 4)
                                            && matches!(sib_quant.bits(), 2 | 4)
                                            && !t_quant.expects_zero_points()
                                            && !sib_quant.expects_zero_points()
                                            && sib_quant.group_size_or(local_k) == gs
                                        {
                                            if t_bits == 2 && sib_quant.bits() == 4 {
                                                widen_w2_to_w4 = true;
                                            }
                                        } else {
                                            dequant_f16 = true;
                                            break;
                                        }
                                    }
                                    if dequant_f16 {
                                        Some(n * k * 2)
                                    } else if widen_w2_to_w4 {
                                        Some(n * k / 2)
                                    } else {
                                        None
                                    }
                                } else {
                                    None
                                }
                            })
                        } else {
                            Ok(None)
                        };
                        match skinny_dequant {
                            Ok(Some(bytes)) => bytes,
                            Ok(None) => info.len_bytes as usize,
                            Err(_) => (info.len_bytes as usize).saturating_mul(4),
                        }
                    }
                }
                _ => info.len_bytes as usize,
            };
            if is_replicated {
                let aligned = raw_gpu_bytes.saturating_add(255) & !255;
                replicated_bytes = replicated_bytes.saturating_add(aligned);
            } else {
                sharded_bytes = sharded_bytes.saturating_add(raw_gpu_bytes);
            }
        }

        let per_rank_raw = replicated_bytes.saturating_add(sharded_bytes.div_ceil(tp_size));
        let extreme_longctx = tp_size == 1
            && cfg.num_hidden_layers >= EXTREME_LONGCTX_MIN_LAYERS
            && requested_kv_pages.unwrap_or(0) >= EXTREME_LONGCTX_MIN_PAGES;
        let margin = if extreme_longctx {
            WEIGHT_ARENA_EXTREME_LONGCTX_MARGIN_BYTES
        } else {
            WEIGHT_ARENA_DEFAULT_MARGIN_BYTES
        };
        let rounded = per_rank_raw
            .saturating_add(margin)
            .div_ceil(WEIGHT_ARENA_ALIGNMENT_BYTES)
            .saturating_mul(WEIGHT_ARENA_ALIGNMENT_BYTES);
        rounded.max(MIN_WEIGHT_ARENA_BYTES)
    }

    fn load_embed_tokens_f16(archive: &SafetensorsArchive, cfg: &ModelConfig) -> Result<Vec<u16>> {
        let expected_elems = cfg
            .vocab_size
            .checked_mul(cfg.hidden_size)
            .ok_or_else(|| loader_err("embed_tokens size overflow"))?;
        if let Some(embed_key) = archive.resolve_name("model.embed_tokens.weight") {
            if archive
                .resolve_name("model.embed_tokens.weight_scale")
                .is_some()
                || archive
                    .resolve_name("model.embed_tokens.weight_scale_inv")
                    .is_some()
            {
                return Err(loader_err_msg(format!(
                    "unsupported FP8/float-quantized embedding tensor '{embed_key}'"
                )));
            }
            let embed_f16 = archive
                .read_f16_bits(&embed_key)
                .map_err(|e| loader_err_msg(format!("read '{embed_key}' failed: {e}")))?;
            if embed_f16.len() != expected_elems {
                return Err(loader_err_msg(format!(
                    "embed_tokens element count {} does not match vocab_size*hidden_size ({}*{}={expected_elems})",
                    embed_f16.len(),
                    cfg.vocab_size,
                    cfg.hidden_size
                )));
            }
            return Ok(embed_f16);
        }
        if let Some(trit5_key) = archive.resolve_name("model.embed_tokens.weight_5trit") {
            let scale_key = archive
                .resolve_name("model.embed_tokens.weight_scale")
                .ok_or_else(|| {
                    loader_err_msg(format!(
                        "missing 'model.embed_tokens.weight_scale' for '{trit5_key}'"
                    ))
                })?;
            let packed_bytes = archive
                .read_bytes(&trit5_key)
                .map_err(|e| loader_err_msg(format!("read_bytes('{trit5_key}') failed: {e}")))?;
            let scales = archive
                .read_f16_bits(&scale_key)
                .map_err(|e| loader_err_msg(format!("read_f16_bits('{scale_key}') failed: {e}")))?;
            if cfg.hidden_size == 0 || !cfg.hidden_size.is_multiple_of(128) {
                return Err(loader_err_msg(format!(
                    "5-trit embed_tokens requires hidden_size divisible by 128, got {}",
                    cfg.hidden_size
                )));
            }
            let groups = cfg.hidden_size / 128;
            let expected_packed = cfg.vocab_size.saturating_mul(groups).saturating_mul(26);
            if packed_bytes.len() != expected_packed {
                return Err(loader_err_msg(format!(
                    "'{trit5_key}' byte length {} != expected {expected_packed} for [{}, {}]",
                    packed_bytes.len(),
                    cfg.vocab_size,
                    cfg.hidden_size
                )));
            }
            let expected_scales = cfg.vocab_size.saturating_mul(groups);
            if scales.len() != expected_scales {
                return Err(loader_err_msg(format!(
                    "'{scale_key}' element count {} != expected {expected_scales} for [{}, {}]",
                    scales.len(),
                    cfg.vocab_size,
                    cfg.hidden_size
                )));
            }
            let mut embed_f16 = crate::loader::dequant_5trit_n_major_to_f16(
                &packed_bytes,
                &scales,
                cfg.vocab_size,
                cfg.hidden_size,
            );
            if let Some(spec) = cfg.quant.embed_quant() {
                if !cfg.hidden_size.is_multiple_of(spec.hadamard_block_size) {
                    return Err(loader_err_msg(format!(
                        "warp_quant_embed_w2 hadamard_block_size {} does not divide hidden_size {}",
                        spec.hadamard_block_size, cfg.hidden_size
                    )));
                }
                if spec.signs.len() != cfg.hidden_size
                    && spec.signs.len() != spec.hadamard_block_size
                {
                    return Err(loader_err_msg(format!(
                        "warp_quant_embed_w2 signs len {} != hidden_size {} or hadamard_block_size {}",
                        spec.signs.len(),
                        cfg.hidden_size,
                        spec.hadamard_block_size
                    )));
                }
                crate::model::weights::hgptq::hadamard_f16_rows_with_post_signs(
                    &mut embed_f16,
                    spec.hadamard_block_size,
                    Some(&spec.signs),
                );
            }
            return Ok(embed_f16);
        }
        if archive
            .resolve_name("model.embed_tokens.weight_packed")
            .is_some()
            || archive.resolve_name("model.embed_tokens.qweight").is_some()
        {
            let embed_spec = cfg.quant.embed_quant();
            let embed_group_size = embed_spec.map_or(cfg.quant.raw_group_size(), |s| s.group_size);
            let mut embed_quant = cfg.quant.clone();
            if let Some(pk) = archive.resolve_name("model.embed_tokens.weight_packed")
                && let Ok(p_info) = archive.tensor_info(&pk)
                && p_info.shape.len() == 2
                && p_info.shape[0] == cfg.vocab_size
            {
                let has_zp = archive
                    .resolve_name("model.embed_tokens.weight_zero_point")
                    .is_some();
                if p_info.shape[1].saturating_mul(4) == cfg.hidden_size {
                    embed_quant = crate::loader::QuantScheme::CompressedTensors {
                        num_bits: 8,
                        group_size: embed_group_size,
                        symmetric: true,
                        code_offset_half: false,
                        ignore: Vec::new(),
                        rules: None,
                    };
                } else if p_info.shape[1].saturating_mul(8) == cfg.hidden_size {
                    embed_quant = crate::loader::QuantScheme::CompressedTensors {
                        num_bits: 4,
                        group_size: embed_group_size,
                        symmetric: !has_zp,
                        code_offset_half: false,
                        ignore: Vec::new(),
                        rules: None,
                    };
                } else if p_info.shape[1].saturating_mul(16) == cfg.hidden_size {
                    embed_quant = crate::loader::QuantScheme::CompressedTensors {
                        num_bits: 2,
                        group_size: embed_group_size,
                        symmetric: !has_zp,
                        code_offset_half: embed_spec.is_none() && cfg.quant.u2_code_offset_half(),
                        ignore: Vec::new(),
                        rules: None,
                    };
                }
            }
            let raw_embed = RawLinearHost::load(archive, "model.embed_tokens", &embed_quant)?;
            if raw_embed.dims() != (cfg.vocab_size, cfg.hidden_size) {
                return Err(loader_err_msg(format!(
                    "quantized embed_tokens dims {:?} do not match ({}, {})",
                    raw_embed.dims(),
                    cfg.vocab_size,
                    cfg.hidden_size
                )));
            }
            let mut embed_f16 = raw_embed.to_f16_vec();
            if let Some(spec) = embed_spec {
                if !cfg.hidden_size.is_multiple_of(spec.hadamard_block_size) {
                    return Err(loader_err_msg(format!(
                        "embed_tokens hidden_size {} is not divisible by warp_quant_embed_w2 hadamard_block_size {}",
                        cfg.hidden_size, spec.hadamard_block_size
                    )));
                }
                if spec.signs.len() != cfg.hidden_size
                    && spec.signs.len() != spec.hadamard_block_size
                {
                    return Err(loader_err_msg(format!(
                        "warp_quant_embed_w2 signs len {} != hidden_size {} or hadamard_block_size {}",
                        spec.signs.len(),
                        cfg.hidden_size,
                        spec.hadamard_block_size
                    )));
                }
                super::weights::hgptq::hadamard_f16_rows_with_post_signs(
                    &mut embed_f16,
                    spec.hadamard_block_size,
                    Some(&spec.signs),
                );
            }
            return Ok(embed_f16);
        }
        Err(loader_err_msg("missing model.embed_tokens.weight"))
    }

    pub(crate) fn pool_geometry(
        cfg: &ModelConfig,
        tp_size: usize,
        kv_policy: KvFormatPolicy,
        supports_fp8_kv: bool,
    ) -> (usize, usize) {
        target_pool_geometry_with_fp8(cfg, tp_size, kv_policy, supports_fp8_kv)
    }

    pub(super) fn populate_shared_vocab(
        cell: &SharedVocabHost,
        archive: &SafetensorsArchive,
        cfg: &ModelConfig,
    ) {
        let _ = cell
            .host_f16
            .get_or_init(|| Self::load_embed_tokens_f16(archive, cfg));
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn fit_serving_plan_on_devices(
        archive: &SafetensorsArchive,
        cfg: &ModelConfig,
        devices: &[i32],
        requested_policy: KvFormatPolicy,
        allow_kv_format_stepdown: bool,
        allow_kv_pool_expansion: bool,
        requested_kv_pages: Option<usize>,
        requested_state_slots: usize,
        native_mtp: bool,
        dflash_draft_dir: Option<&Path>,
        dflash_block_size: Option<usize>,
        lora_reserve: LoraCapacityReserve,
    ) -> Result<(ServingAutoFitPlan, usize, usize)> {
        let tp_size = devices.len();
        Self::validate_tp_geometry(cfg, tp_size)?;
        let mut min_free_vram = usize::MAX;
        let mut min_total_vram = usize::MAX;
        let mut supports_fp8_kv = true;
        let mut marlin_ws_bytes = 0usize;
        for &device_id in devices {
            prepare_execution_plan(device_id)?;
            let device = CudaDevice::set_current(device_id)?;
            let dev_props = device.props()?;
            dev_props.validate_supported()?;
            supports_fp8_kv &= dev_props.supports_fp8_kv();
            marlin_ws_bytes = marlin_ws_bytes.max(dev_props.marlin_workspace_bytes());
            let (free_vram, total_vram) = device.mem_info()?;
            min_free_vram = min_free_vram.min(free_vram);
            min_total_vram = min_total_vram.min(total_vram);
        }
        if let Some(&first_dev) = devices.first() {
            let _ = CudaDevice::set_current(first_dev)?;
        }

        let raw_est_default = Self::estimate_weight_arena_bytes(cfg, archive, tp_size, Some(0));
        let raw_est_extreme = Self::estimate_weight_arena_bytes(
            cfg,
            archive,
            tp_size,
            Some(EXTREME_LONGCTX_MIN_PAGES),
        );
        let max_packed_tensor_bytes = archive
            .iter_entries()
            .filter(|(name, info)| {
                matches!(info.dtype.as_str(), "I32" | "U32")
                    && !name.contains(".ple_embedding.")
                    && !(cfg.uses_tiered_moe() && name.contains(".experts."))
            })
            .map(|(name, info)| {
                let bytes = info.len_bytes as usize;
                if name.starts_with("lm_head.")
                    || name.contains(".lm_head.")
                    || name.contains(".experts.")
                {
                    bytes.div_ceil(tp_size)
                } else {
                    bytes
                        .div_ceil(tp_size)
                        .saturating_mul(REPACK_STAGING_TENSOR_MULTIPLIER)
                }
            })
            .max()
            .unwrap_or(0);
        let staging_bytes = MIN_REPACK_STAGING_BYTES.max(max_packed_tensor_bytes);
        let archive_has_vision = has_vision_weights(cfg, archive);
        let mtp_experts_w4 = cfg.quant.bits() == 4
            && (archive
                .resolve_name("mtp.layers.0.mlp.experts.0.gate_proj.qweight")
                .is_some()
                || archive
                    .resolve_name("mtp.layers.0.mlp.experts.0.gate_proj.weight_packed")
                    .is_some());
        let mtp_weight_base_bytes = if native_mtp
            && cfg.num_experts > 0
            && !cfg.uses_tiered_moe()
            && !cfg.uses_host_f16_experts()
        {
            crate::mtp::estimate_mtp_weight_base_bytes_from_archive(
                cfg, archive, tp_size, false, false,
            )
        } else {
            None
        };

        let max_cap_tokens = if dflash_draft_dir.is_some() {
            crate::dflash::DFLASH2_MAX_KV_CAPACITY
        } else {
            262_144
        };
        let max_model_context_tokens = cfg
            .max_position_embeddings
            .unwrap_or(262_144)
            .clamp(DEFAULT_TARGET_KV_PAGES * 16, max_cap_tokens);
        let max_target_pages = ((max_model_context_tokens / 16) & !63).max(DEFAULT_TARGET_KV_PAGES);
        let dflash_budget = if let Some(draft) = dflash_draft_dir {
            Some(
                crate::dflash::DFlashReserveBudget::load(draft, cfg, tp_size, dflash_block_size)
                    .map_err(|e| {
                        loader_err_ctx(
                            "DFlash memory preflight",
                            format!("{}: {e}", draft.display()),
                        )
                    })?,
            )
        } else {
            None
        };
        let dflash_slots_upper = dflash_budget.as_ref().map_or(0, |b| b.min_state_slots);

        let eval_candidate = |policy: KvFormatPolicy, pages: usize, auto_mode: bool| {
            let raw_est = if tp_size == 1
                && cfg.num_hidden_layers >= EXTREME_LONGCTX_MIN_LAYERS
                && pages >= EXTREME_LONGCTX_MIN_PAGES
            {
                raw_est_extreme
            } else {
                raw_est_default
            };
            let dflash_res = match &dflash_budget {
                Some(budget) => budget.resident_bytes_for_pages(pages).ok()?,
                None => 0,
            };
            evaluate_serving_kv_candidate_budget_with_mtp_weights(
                cfg,
                tp_size,
                policy,
                supports_fp8_kv,
                pages,
                raw_est,
                staging_bytes,
                marlin_ws_bytes,
                min_free_vram,
                requested_state_slots,
                native_mtp,
                mtp_experts_w4,
                mtp_weight_base_bytes,
                archive_has_vision,
                dflash_res,
                dflash_slots_upper,
                lora_reserve,
                auto_mode,
            )
        };

        let find_for_policy_mode = |policy: KvFormatPolicy,
                                    auto_mode: bool|
         -> Option<(usize, usize, bool)> {
            if let Some(explicit_pages) = requested_kv_pages {
                return eval_candidate(policy, explicit_pages, auto_mode)
                    .map(|(slots, host_embed, _)| (explicit_pages, slots, host_embed));
            }
            if cfg.uses_tiered_moe() {
                return select_tiered_moe_auto_fit_pages(cfg, tp_size, max_target_pages, |pages| {
                    eval_candidate(policy, pages, auto_mode)
                })
                .map(|(pages, slots, host_embed, _)| (pages, slots, host_embed));
            }
            let mut pages = max_target_pages;
            loop {
                if let Some((slots, host_embed, _)) = eval_candidate(policy, pages, auto_mode) {
                    return Some((pages, slots, host_embed));
                }
                if pages <= DEFAULT_TARGET_KV_PAGES {
                    break;
                }
                pages = pages.saturating_sub(64).max(DEFAULT_TARGET_KV_PAGES);
            }
            None
        };

        let mut selected_policy = requested_policy;
        let mut policy_adjusted = false;
        if !matches!(cfg.head_dim, 128 | 256)
            && allow_kv_format_stepdown
            && !matches!(selected_policy, KvFormatPolicy::Fp16 | KvFormatPolicy::Bf16)
        {
            selected_policy = KvFormatPolicy::Fp16;
            policy_adjusted = true;
        }

        let goal_pages = requested_kv_pages.unwrap_or_else(|| {
            if cfg.uses_tiered_moe() {
                TIERED_MOE_AUTO_FIT_IDEAL_KV_PAGES.min(max_target_pages)
            } else {
                max_target_pages
            }
        });
        let can_stepdown_tq4_all = allow_kv_format_stepdown
            && selected_policy == KvFormatPolicy::Tq4
            && matches!(cfg.head_dim, 128 | 256);

        // Try `auto_mode = true` (preserving full vision + multi-slot headroom) across
        // `[selected_policy, Tq4All]` before falling back to `auto_mode = false` so explicit
        // `--max-model-len` / `--kv-pages` and tight cards still step down `tq4 -> tq4_all`
        // rather than silently dropping `vision_headroom` to 0.
        let mut selected_fit = find_for_policy_mode(selected_policy, true);
        if can_stepdown_tq4_all
            && selected_fit.map_or(0, |f| f.0) < goal_pages
            && let Some(tq4_all_fit) = find_for_policy_mode(KvFormatPolicy::Tq4All, true)
            && selected_fit.is_none_or(|cur| tq4_all_fit.0 > cur.0)
        {
            selected_policy = KvFormatPolicy::Tq4All;
            selected_fit = Some(tq4_all_fit);
            policy_adjusted = true;
        }
        let fitted_in_auto_mode = selected_fit.is_some();
        if selected_fit.is_none() {
            selected_fit = find_for_policy_mode(selected_policy, false);
            if can_stepdown_tq4_all
                && selected_fit.map_or(0, |f| f.0) < goal_pages
                && let Some(tq4_all_fit) = find_for_policy_mode(KvFormatPolicy::Tq4All, false)
                && selected_fit.is_none_or(|cur| tq4_all_fit.0 > cur.0)
            {
                selected_policy = KvFormatPolicy::Tq4All;
                selected_fit = Some(tq4_all_fit);
                policy_adjusted = true;
            }
        }
        if allow_kv_pool_expansion
            && fitted_in_auto_mode
            && !cfg.uses_tiered_moe()
            && let Some((base_pages, base_slots, base_host_embed)) = selected_fit
            && base_pages >= goal_pages
        {
            selected_fit = Some(expand_serving_kv_pool_pages(
                base_pages,
                base_slots,
                requested_state_slots,
                base_host_embed,
                |pages| eval_candidate(selected_policy, pages, true),
            ));
        }

        let fitted = selected_fit.is_some();
        let (fitted_pages, estimated_state_slots, host_embed_offload) = selected_fit
            .unwrap_or_else(|| {
                let fallback_pages = requested_kv_pages.unwrap_or(DEFAULT_TARGET_KV_PAGES);
                (
                    fallback_pages,
                    dflash_slots_upper.max(MIN_ACTIVE_STATE_SLOTS),
                    !cfg.tie_word_embeddings,
                )
            });

        let (final_dflash_reserve, final_dflash_slots) = if let Some(budget) = &dflash_budget {
            let res = budget
                .resident_bytes_for_pages(fitted_pages)
                .map_err(|e| loader_err_ctx("DFlash2 memory preflight", e.to_string()))?;
            (res, budget.min_state_slots)
        } else {
            (0, 0)
        };

        Ok((
            ServingAutoFitPlan {
                kv_policy: selected_policy,
                kv_pages: fitted_pages,
                context_tokens: fitted_pages.saturating_mul(16),
                max_model_context_tokens,
                estimated_state_slots,
                host_embed_offload,
                min_free_vram_bytes: min_free_vram,
                total_vram_bytes: min_total_vram,
                kv_policy_auto_adjusted: policy_adjusted,
                kv_pages_auto_fitted: requested_kv_pages.is_none(),
                fitted,
            },
            final_dflash_reserve,
            final_dflash_slots,
        ))
    }

    /// Runs `fit_serving_plan_on_devices`, probing 100% resident MoE placement first for
    /// tiered-capable checkpoints and falling back to tiered `HotExpertCache` + `HostExpertStore`
    /// whenever the resident placement does not fit in live free VRAM (`!plan.fitted`).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn fit_serving_plan_with_moe_residency_on_devices(
        archive: &SafetensorsArchive,
        cfg: &ModelConfig,
        devices: &[i32],
        requested_policy: KvFormatPolicy,
        allow_kv_format_stepdown: bool,
        allow_kv_pool_expansion: bool,
        requested_kv_pages: Option<usize>,
        requested_state_slots: usize,
        native_mtp: bool,
        dflash_draft_dir: Option<&Path>,
        dflash_block_size: Option<usize>,
        lora_reserve: LoraCapacityReserve,
    ) -> Result<(ModelConfig, ServingAutoFitPlan, usize, usize)> {
        if cfg.supports_tiered_moe() && cfg.tiered_moe_override.is_none() {
            let resident_cfg = cfg.with_tiered_moe_override(false);
            let resident_plan = Self::fit_serving_plan_on_devices(
                archive,
                &resident_cfg,
                devices,
                requested_policy,
                allow_kv_format_stepdown,
                allow_kv_pool_expansion,
                requested_kv_pages,
                requested_state_slots,
                native_mtp,
                dflash_draft_dir,
                dflash_block_size,
                lora_reserve,
            )?;
            let min_resident_pages = requested_kv_pages.unwrap_or(
                TIERED_MOE_AUTO_FIT_FLOOR_KV_PAGES
                    .min(resident_plan.0.max_model_context_tokens / 16),
            );
            if resident_plan.0.fitted && resident_plan.0.kv_pages >= min_resident_pages {
                return Ok((
                    resident_cfg,
                    resident_plan.0,
                    resident_plan.1,
                    resident_plan.2,
                ));
            }
            let tiered_cfg = cfg.with_tiered_moe_override(true);
            let tiered_plan = Self::fit_serving_plan_on_devices(
                archive,
                &tiered_cfg,
                devices,
                requested_policy,
                allow_kv_format_stepdown,
                allow_kv_pool_expansion,
                requested_kv_pages,
                requested_state_slots,
                native_mtp,
                dflash_draft_dir,
                dflash_block_size,
                lora_reserve,
            )?;
            return Ok((tiered_cfg, tiered_plan.0, tiered_plan.1, tiered_plan.2));
        }
        let plan = Self::fit_serving_plan_on_devices(
            archive,
            cfg,
            devices,
            requested_policy,
            allow_kv_format_stepdown,
            allow_kv_pool_expansion,
            requested_kv_pages,
            requested_state_slots,
            native_mtp,
            dflash_draft_dir,
            dflash_block_size,
            lora_reserve,
        )?;
        Ok((cfg.clone(), plan.0, plan.1, plan.2))
    }

    #[allow(clippy::cognitive_complexity, clippy::too_many_arguments)]
    pub(super) fn load_rank_with_capacity(
        archive: &SafetensorsArchive,
        cfg: &ModelConfig,
        rank: usize,
        tp_size: usize,
        device_id: i32,
        kv_policy: KvFormatPolicy,
        capacity: PoolCapacity,
        shared_vocab: Option<&SharedVocabHost>,
    ) -> Result<Self> {
        let pre = Self::load_rank_pre_pool(
            archive,
            cfg,
            rank,
            tp_size,
            device_id,
            kv_policy,
            capacity,
            shared_vocab,
        )?;
        pre.finalize_runtime_and_pools(archive, kv_policy, capacity, None)
    }

    /// Resolves whether a tiered-capable MoE checkpoint should use tiered VRAM/host offload
    /// (`true`) or 100% resident VRAM experts (`false`) on `devices`, based on live free VRAM
    /// (including `--max-vram`) and the requested KV/state/speculative/LoRA budgets.
    pub(super) fn plan_tiered_moe_on_devices(
        archive: &SafetensorsArchive,
        cfg: &ModelConfig,
        devices: &[i32],
        kv_policy: KvFormatPolicy,
        capacity: PoolCapacity,
    ) -> Result<bool> {
        if !cfg.supports_tiered_moe() {
            return Ok(false);
        }
        if let Some(tiered) = capacity.tiered_moe_override.or(cfg.tiered_moe_override) {
            return Ok(tiered);
        }
        let tp_size = devices.len();
        Self::validate_tp_geometry(cfg, tp_size)?;
        let mut min_free_vram = usize::MAX;
        let mut supports_fp8_kv = true;
        let mut marlin_ws_bytes = 0usize;
        for &device_id in devices {
            prepare_execution_plan(device_id)?;
            let device = CudaDevice::set_current(device_id)?;
            let dev_props = device.props()?;
            dev_props.validate_supported()?;
            supports_fp8_kv &= dev_props.supports_fp8_kv();
            marlin_ws_bytes = marlin_ws_bytes.max(dev_props.marlin_workspace_bytes());
            let (free_vram, _) = device.mem_info()?;
            min_free_vram = min_free_vram.min(free_vram);
        }
        if let Some(&first_dev) = devices.first() {
            let _ = CudaDevice::set_current(first_dev)?;
        }
        let resident_cfg = cfg.with_tiered_moe_override(false);
        let pages = capacity.kv_pages.unwrap_or(DEFAULT_TARGET_KV_PAGES);
        let resident_raw_est =
            Self::estimate_weight_arena_bytes(&resident_cfg, archive, tp_size, Some(pages));
        let max_packed_tensor_bytes = archive
            .iter_entries()
            .filter(|(name, info)| {
                matches!(info.dtype.as_str(), "I32" | "U32") && !name.contains(".ple_embedding.")
            })
            .map(|(name, info)| {
                let bytes = info.len_bytes as usize;
                if name.starts_with("lm_head.")
                    || name.contains(".lm_head.")
                    || name.contains(".experts.")
                {
                    bytes.div_ceil(tp_size)
                } else {
                    bytes
                        .div_ceil(tp_size)
                        .saturating_mul(REPACK_STAGING_TENSOR_MULTIPLIER)
                }
            })
            .max()
            .unwrap_or(0);
        let staging_bytes = MIN_REPACK_STAGING_BYTES.max(max_packed_tensor_bytes);
        let archive_has_vision = has_vision_weights(&resident_cfg, archive);
        let mtp_experts_w4 = resident_cfg.quant.bits() == 4
            && (archive
                .resolve_name("mtp.layers.0.mlp.experts.0.gate_proj.qweight")
                .is_some()
                || archive
                    .resolve_name("mtp.layers.0.mlp.experts.0.gate_proj.weight_packed")
                    .is_some());
        let mtp_weight_base_bytes = if capacity.native_mtp
            && resident_cfg.num_experts > 0
            && !resident_cfg.uses_host_f16_experts()
        {
            crate::mtp::estimate_mtp_weight_base_bytes_from_archive(
                &resident_cfg,
                archive,
                tp_size,
                false,
                false,
            )
        } else {
            None
        };
        let fits_resident = plan_resident_moe_fits_with_mtp_weights(
            &resident_cfg,
            tp_size,
            min_free_vram,
            resident_raw_est,
            staging_bytes,
            marlin_ws_bytes,
            archive_has_vision,
            kv_policy,
            supports_fp8_kv,
            pages,
            capacity.state_slots.unwrap_or(MIN_ACTIVE_STATE_SLOTS),
            capacity.native_mtp,
            mtp_experts_w4,
            mtp_weight_base_bytes,
            capacity.dflash_reserve_bytes,
            capacity.dflash_min_state_slots,
            capacity.lora_reserve,
            capacity.state_slots.is_some(),
        );
        Ok(!fits_resident)
    }

    #[allow(clippy::cognitive_complexity, clippy::too_many_arguments)]
    pub(super) fn load_rank_pre_pool(
        archive: &SafetensorsArchive,
        cfg: &ModelConfig,
        rank: usize,
        tp_size: usize,
        device_id: i32,
        kv_policy: KvFormatPolicy,
        capacity: PoolCapacity,
        shared_vocab: Option<&SharedVocabHost>,
    ) -> Result<PrePoolModelRank> {
        let requested_kv_pages = capacity.kv_pages;
        Self::validate_tp_geometry(cfg, tp_size)?;
        if !matches!(cfg.head_dim, 128 | 256)
            && !matches!(kv_policy, KvFormatPolicy::Fp16 | KvFormatPolicy::Bf16)
        {
            return Err(loader_err_msg(format!(
                "unsupported KV format {kv_policy:?} for head_dim={} (TQ4, Q8_0, and FP8 require head_dim=128 or 256; use --kv-format fp16)",
                cfg.head_dim
            )));
        }
        prepare_execution_plan(device_id)?;
        let device = CudaDevice::set_current(device_id)?;
        let dev_props = device.props()?;
        dev_props.validate_supported()?;
        let supports_fp8_kv = dev_props.supports_fp8_kv();
        if matches!(kv_policy, KvFormatPolicy::Fp8) && !supports_fp8_kv {
            return Err(loader_err_msg(format!(
                "--kv-format fp8 requires sm_89+ hardware FP8 (40-series or newer); GPU {device_id} ({}) is {}",
                dev_props.name,
                dev_props.sm_tag()
            )));
        }
        let marlin_ws_bytes = dev_props.marlin_workspace_bytes();
        let stream = CudaStream::new(device_id)?;
        let cublas = CublasHandle::new(&stream)?;
        let (free_vram, total_vram) = device.mem_info()?;

        let raw_est_weight_bytes =
            Self::estimate_weight_arena_bytes(cfg, archive, tp_size, requested_kv_pages);
        let max_packed_tensor_bytes = archive
            .iter_entries()
            .filter(|(name, info)| {
                matches!(info.dtype.as_str(), "I32" | "U32")
                    && !name.contains(".ple_embedding.")
                    && !(cfg.uses_tiered_moe() && name.contains(".experts."))
            })
            .map(|(name, info)| {
                let bytes = info.len_bytes as usize;
                if name.starts_with("lm_head.")
                    || name.contains(".lm_head.")
                    || name.contains(".experts.")
                {
                    bytes.div_ceil(tp_size)
                } else {
                    bytes
                        .div_ceil(tp_size)
                        .saturating_mul(REPACK_STAGING_TENSOR_MULTIPLIER)
                }
            })
            .max()
            .unwrap_or(0);
        let staging_bytes = MIN_REPACK_STAGING_BYTES.max(max_packed_tensor_bytes);
        let mut scratch_bytes = plan_scratch_arena_bytes_with_lora(
            cfg,
            tp_size,
            raw_est_weight_bytes,
            requested_kv_pages,
            capacity.lora_reserve,
        );
        if should_use_compact_tiered_moe_scratch(cfg, tp_size, free_vram, capacity.lora_reserve) {
            scratch_bytes = crate::scheduler::DEFAULT_SCRATCH_ARENA_BYTES;
        }
        let pages = requested_kv_pages.unwrap_or(DEFAULT_TARGET_KV_PAGES);
        let (page_bytes, state_bytes) =
            target_pool_geometry_with_fp8(cfg, tp_size, kv_policy, supports_fp8_kv);
        let archive_has_vision = has_vision_weights(cfg, archive);
        let min_state_floor = if capacity.dflash_reserve_bytes != 0 {
            capacity.dflash_min_state_slots
        } else {
            MIN_ACTIVE_STATE_SLOTS
        };
        let steady_without_states = BATCH_META_ARENA_BYTES
            .saturating_add(marlin_ws_bytes.saturating_mul(2))
            .saturating_add(page_bytes.saturating_mul(pages))
            .saturating_add(target_base_headroom(cfg, tp_size, pages, free_vram))
            .saturating_add(capacity.dflash_reserve_bytes)
            .saturating_add(capacity.lora_reserve.device_bytes_per_rank)
            .saturating_add(if capacity.native_mtp {
                crate::mtp::mtp_serving_reserve(cfg, tp_size, pages.saturating_mul(16))
            } else {
                0
            })
            .saturating_add(if rank == 0 {
                capacity.rank0_extra_headroom_bytes
            } else {
                0
            });
        // This is a placement admission floor, not a promise that all requested
        // serving slots fit: the final live-memory planner retains its clamp.
        // Repack staging is freed before pools; only the two Marlin workspaces
        // and batch metadata coexist with them. Architecture-specific runtime
        // allocations (e.g. PLE staging) remain subject to final live admission.
        let steady_bytes =
            steady_without_states.saturating_add(state_bytes.saturating_mul(min_state_floor));
        let mtp_experts_w4 = cfg.quant.bits() == 4
            && (archive
                .resolve_name("mtp.layers.0.mlp.experts.0.gate_proj.qweight")
                .is_some()
                || archive
                    .resolve_name("mtp.layers.0.mlp.experts.0.gate_proj.weight_packed")
                    .is_some());
        let mtp_weight_base_bytes = if capacity.state_slots.is_some()
            && capacity.native_mtp
            && cfg.num_experts > 0
            && !cfg.uses_tiered_moe()
            && !cfg.uses_host_f16_experts()
        {
            crate::mtp::estimate_mtp_weight_base_bytes_from_archive(
                cfg, archive, tp_size, false, false,
            )
        } else {
            None
        };
        let pre_pool_base_headroom = target_base_headroom(cfg, tp_size, pages, free_vram);
        let resident_moe_mtp_reserve = resident_moe_mtp_serving_reserve_for_budget(
            cfg,
            tp_size,
            pages,
            capacity.state_slots.is_some(),
            capacity.native_mtp,
            mtp_experts_w4,
            mtp_weight_base_bytes,
            pre_pool_base_headroom,
            archive_has_vision,
        );
        let desired_gpu_steady_bytes = capacity.state_slots.map(|req_slots| {
            let desired_slots = req_slots.max(min_state_floor);
            // Apply vision reserve symmetrically across TP ranks so all ranks make the same
            // host-embed offload decision and never leak unused slots on non-zero ranks.
            let vision = if archive_has_vision {
                vision_lazy_reserve_bytes(cfg, tp_size)
                    .saturating_sub(target_base_headroom(cfg, tp_size, pages, free_vram))
            } else {
                0
            };
            steady_without_states
                .saturating_add(resident_moe_mtp_reserve)
                .saturating_add(state_bytes.saturating_mul(desired_slots))
                .saturating_add(vision)
        });
        let boot_persistent_bytes = BATCH_META_ARENA_BYTES.saturating_add(marlin_ws_bytes);
        let (est_weight_bytes, use_host_embed) = plan_host_embed_with_serving_budget(
            cfg,
            raw_est_weight_bytes,
            scratch_bytes,
            staging_bytes,
            free_vram,
            boot_persistent_bytes,
            Some(steady_bytes),
            desired_gpu_steady_bytes,
        );
        // `PinnedUploadRing::new` allocates two device repack staging buffers concurrently.
        let min_boot_bytes = est_weight_bytes
            .saturating_add(scratch_bytes)
            .saturating_add(staging_bytes.saturating_mul(2))
            .saturating_add(boot_persistent_bytes)
            .saturating_add(MIN_BOOT_MARGIN_BYTES);
        if min_boot_bytes > free_vram {
            let gib = 1024.0 * 1024.0 * 1024.0;
            let hint = if tp_size == 1 {
                "; retry with --tp 2 across 2 GPUs or use a 4-bit W4A16 checkpoint"
            } else {
                "; use a 4-bit W4A16 / 8-bit W8A16 quantized checkpoint or free GPU memory"
            };
            return Err(loader_err_msg(format!(
                "insufficient VRAM on GPU {device_id} (rank {rank}/{tp_size}): weights + scratch require {:.2} GiB/rank, but only {:.2} GiB is free out of {:.2} GiB{hint}",
                min_boot_bytes as f64 / gib,
                free_vram as f64 / gib,
                total_vram as f64 / gib,
            )));
        }

        let mut weight_arena = DeviceArena::new_on_stream(device_id, est_weight_bytes, &stream)?;
        let scratch_arena = DeviceArena::new_on_stream(device_id, scratch_bytes, &stream)?;
        let _ = stream
            .set_persisting_l2_window(scratch_arena.allocation_base(), scratch_arena.capacity());
        let batch_meta_arena =
            DeviceArena::new_on_stream(device_id, BATCH_META_ARENA_BYTES, &stream)?;
        let marlin_ws = DeviceBuffer::alloc_on_stream(device_id, marlin_ws_bytes, &stream)?;
        let mut upload_ring =
            crate::cuda::PinnedUploadRing::new(device_id, staging_bytes, &stream)?;

        // 1. embed_tokens (replicated in FP16; dequantized on host when packed, and optionally
        //    preloaded in parallel with GPU warmup via `shared_vocab`).
        let has_untied_lm_head = !cfg.tie_word_embeddings
            && [
                "lm_head.weight",
                "lm_head.weight_packed",
                "lm_head.weight_5trit",
                "lm_head.qweight",
            ]
            .iter()
            .any(|k| archive.resolve_name(k).is_some());
        let owned_vocab;
        let embed_f16: &[u16] = if let Some(cell) = shared_vocab {
            let res = cell
                .host_f16
                .get_or_init(|| Self::load_embed_tokens_f16(archive, cfg));
            res.as_ref().map_err(Clone::clone)?.as_slice()
        } else {
            owned_vocab = Self::load_embed_tokens_f16(archive, cfg)?;
            owned_vocab.as_slice()
        };
        let (embed_tokens_ptr, host_embed_tokens) = if use_host_embed {
            let alloc_mapped = || -> Result<std::sync::Arc<crate::cuda::MappedHostBuffer>> {
                let bytes = core::mem::size_of_val(embed_f16);
                let buf = crate::cuda::MappedHostBuffer::alloc_unzeroed(bytes)?;
                // SAFETY: `buf.host_ptr` is a freshly allocated pinned buffer of `bytes` bytes.
                unsafe {
                    core::ptr::copy_nonoverlapping(
                        embed_f16.as_ptr().cast::<u8>(),
                        buf.host_ptr.cast::<u8>(),
                        bytes,
                    );
                }
                Ok(std::sync::Arc::new(buf))
            };
            let buf = if let Some(cell) = shared_vocab {
                let res = cell.mapped_embed.get_or_init(alloc_mapped);
                std::sync::Arc::clone(res.as_ref().map_err(Clone::clone)?)
            } else {
                alloc_mapped()?
            };
            (buf.dev_ptr as u64, Some(buf))
        } else {
            (
                upload_ring.upload_slice(&mut weight_arena, embed_f16, &stream)?,
                None,
            )
        };

        // 2. final norm or multi-stream HyperConnection mixer
        let final_residual = if cfg.uses_hyper_connection() {
            let mixer = load_hc_block_weights(
                archive,
                cfg,
                "model.hyper_connection_mixer",
                false,
                &mut weight_arena,
                &stream,
                &mut upload_ring,
            )?;
            FinalResidual::HyperConnection { mixer }
        } else {
            let norm_key = archive
                .resolve_name("model.norm.weight")
                .ok_or_else(|| loader_err("missing model.norm.weight"))?;
            let norm_f16 = archive
                .read_f16_bits(&norm_key)
                .map_err(|_| loader_err("read model.norm.weight"))?;
            let norm_has_folded_signs = !cfg.is_muse_glimmer()
                && crate::model::weights::gemma_rms_norm_has_folded_signs(&norm_f16);
            FinalResidual::SingleStream {
                norm_ptr: upload_ring.upload_slice(&mut weight_arena, &norm_f16, &stream)?,
                norm_has_folded_signs,
                gemma_offset: !cfg.is_muse_glimmer(),
            }
        };

        // 3. lm_head (sharded along vocab N across TP ranks; None for readout-only decision models)
        let local_vocab_size = cfg.vocab_size / tp_size;
        let vocab_offset = rank * local_vocab_size;
        let lm_head = if cfg.tie_word_embeddings {
            let row_start = vocab_offset;
            let row_end = vocab_offset + local_vocab_size;
            let slice = &embed_f16[row_start * cfg.hidden_size..row_end * cfg.hidden_size];
            let ptr = if tp_size == 1 {
                embed_tokens_ptr
            } else {
                upload_ring.upload_slice(&mut weight_arena, slice, &stream)?
            };
            Some(LinearProj::DenseF16 {
                weight_ptr: ptr,
                size_n: local_vocab_size,
                size_k: cfg.hidden_size,
            })
        } else if has_untied_lm_head {
            let mut sharded = RawLinearHost::load_row_shard(
                archive,
                "lm_head",
                &cfg.quant,
                vocab_offset,
                vocab_offset + local_vocab_size,
            )?;
            if sharded.dims() != (local_vocab_size, cfg.hidden_size) {
                return Err(loader_err_msg(format!(
                    "lm_head shard dims {:?} do not match expected ({local_vocab_size}, {})",
                    sharded.dims(),
                    cfg.hidden_size
                )));
            }
            sharded = sharded.into_lm_head_u8b128_if_eligible(cfg);
            Some(sharded.upload_pipelined(&mut weight_arena, &stream, &mut upload_ring)?)
        } else {
            None
        };

        // 4. Decoder layers (1-layer-ahead host prefetch overlapped with pinned DMA + Marlin repack)
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        let mut full_attn_layer_ids = Vec::new();
        let mut gdn_layer_ids = Vec::new();

        let local_kv_heads = cfg.local_kv_heads(tp_size);
        let gdn_k_total = cfg.linear_num_key_heads * cfg.linear_key_head_dim;
        let gdn_v_total = cfg.linear_num_value_heads * cfg.linear_value_head_dim;
        let gdn_k_local = gdn_k_total / tp_size;
        let gdn_v_local = gdn_v_total / tp_size;
        let local_v_heads = cfg.linear_num_value_heads / tp_size;

        std::thread::scope(|layer_scope| -> Result<()> {
            let (tx, rx) =
                std::sync::mpsc::sync_channel::<Result<(usize, PreloadedLayerShards)>>(1);
            let num_layers = cfg.num_hidden_layers;
            let producer = layer_scope.spawn(move || {
                for lid in 0..num_layers {
                    let res = prepare_layer_linear_shards(archive, cfg, lid, rank, tp_size)
                        .map(|p| (lid, p));
                    let is_err = res.is_err();
                    if tx.send(res).is_err() || is_err {
                        break;
                    }
                }
            });

            let consume_res = (|| -> Result<()> {
                for expected_lid in 0..num_layers {
                    let (layer_id, preloaded) = rx
                        .recv()
                        .map_err(|_| loader_err("layer shard prefetch channel closed"))??;
                    debug_assert_eq!(layer_id, expected_lid);
                    let pfx = format!("model.layers.{layer_id}");
                    let residual = if cfg.uses_hyper_connection() {
                        let attn_hc = load_hc_block_weights(
                            archive,
                            cfg,
                            &format!("{pfx}.attn_hyper_connection"),
                            true,
                            &mut weight_arena,
                            &stream,
                            &mut upload_ring,
                        )?;
                        let mlp_hc = load_hc_block_weights(
                            archive,
                            cfg,
                            &format!("{pfx}.mlp_hyper_connection"),
                            true,
                            &mut weight_arena,
                            &stream,
                            &mut upload_ring,
                        )?;
                        LayerResidual::HyperConnection { attn_hc, mlp_hc }
                    } else {
                        let in_ln_key = archive
                            .resolve_name(&format!("{pfx}.input_layernorm.weight"))
                            .ok_or_else(|| loader_err("missing input_layernorm"))?;
                        let in_ln = archive
                            .read_f16_bits(&in_ln_key)
                            .map_err(|_| loader_err("read input_layernorm"))?;
                        let input_layernorm_ptr =
                            upload_ring.upload_slice(&mut weight_arena, &in_ln, &stream)?;

                        let post_ln_key = archive
                            .resolve_name(&format!("{pfx}.post_attention_layernorm.weight"))
                            .ok_or_else(|| loader_err("missing post_attention_layernorm"))?;
                        let post_ln = archive
                            .read_f16_bits(&post_ln_key)
                            .map_err(|_| loader_err("read post_attention_layernorm"))?;
                        let post_attention_layernorm_ptr =
                            upload_ring.upload_slice(&mut weight_arena, &post_ln, &stream)?;
                        if cfg.is_muse_glimmer() {
                            let pre_ffn_key = archive
                                .resolve_name(&format!("{pfx}.pre_feedforward_layernorm.weight"))
                                .ok_or_else(|| loader_err("missing pre_feedforward_layernorm"))?;
                            let pre_ffn = archive
                                .read_f16_bits(&pre_ffn_key)
                                .map_err(|_| loader_err("read pre_feedforward_layernorm"))?;
                            let pre_feedforward_layernorm_ptr =
                                upload_ring.upload_slice(&mut weight_arena, &pre_ffn, &stream)?;

                            let post_ffn_key = archive
                                .resolve_name(&format!("{pfx}.post_feedforward_layernorm.weight"))
                                .ok_or_else(|| loader_err("missing post_feedforward_layernorm"))?;
                            let post_ffn = archive
                                .read_f16_bits(&post_ffn_key)
                                .map_err(|_| loader_err("read post_feedforward_layernorm"))?;
                            let post_feedforward_layernorm_ptr =
                                upload_ring.upload_slice(&mut weight_arena, &post_ffn, &stream)?;

                            LayerResidual::SandwichStream {
                                input_layernorm_ptr,
                                post_attention_layernorm_ptr,
                                pre_feedforward_layernorm_ptr,
                                post_feedforward_layernorm_ptr,
                                post_norm_eps: cfg.post_norm_eps,
                            }
                        } else {
                            LayerResidual::SingleStream {
                                input_layernorm_ptr,
                                post_attention_layernorm_ptr,
                            }
                        }
                    };
                    let ple = if cfg.uses_ple() && cfg.ple_layer_ids.contains(&(layer_id + 1)) {
                        Some(load_ple_layer_weights(
                            archive,
                            cfg,
                            &pfx,
                            &mut weight_arena,
                            &stream,
                            &mut upload_ring,
                        )?)
                    } else {
                        None
                    };
                    let mhc = if let Some(mhc_cfg) = cfg.mhc
                        && layer_id >= mhc_cfg.start
                        && layer_id < mhc_cfg.end
                    {
                        let load_mhc_router = |suffix: &str,
                                               arena: &mut DeviceArena,
                                               ring: &mut crate::cuda::PinnedUploadRing|
                         -> Result<(u64, u64)> {
                            let w_key = archive
                                .resolve_name(&format!("{pfx}.{suffix}.weight"))
                                .ok_or_else(|| loader_err("missing mhc router weight"))?;
                            let b_key = archive
                                .resolve_name(&format!("{pfx}.{suffix}.bias"))
                                .ok_or_else(|| loader_err("missing mhc router bias"))?;
                            let w = archive
                                .read_f32(&w_key)
                                .map_err(|_| loader_err("read mhc router weight"))?;
                            let b = archive
                                .read_f32(&b_key)
                                .map_err(|_| loader_err("read mhc router bias"))?;
                            let out_dim = 2 * mhc_cfg.streams
                                + if mhc_cfg.fixed_identity {
                                    0
                                } else {
                                    mhc_cfg.streams * mhc_cfg.streams
                                };
                            let expected_w = out_dim * mhc_cfg.streams * cfg.hidden_size;
                            if w.len() != expected_w || b.len() != out_dim {
                                return Err(loader_err("unexpected mhc router tensor shape"));
                            }
                            let w_ptr = ring.upload_slice(arena, &w, &stream)?;
                            let b_ptr = ring.upload_slice(arena, &b, &stream)?;
                            Ok((w_ptr, b_ptr))
                        };
                        let (attn_weight_ptr, attn_bias_ptr) =
                            load_mhc_router("mhc_attn", &mut weight_arena, &mut upload_ring)?;
                        let (ffn_weight_ptr, ffn_bias_ptr) =
                            load_mhc_router("mhc_ffn", &mut weight_arena, &mut upload_ring)?;
                        Some(MhcLayerWeights {
                            attn_weight_ptr,
                            attn_bias_ptr,
                            ffn_weight_ptr,
                            ffn_bias_ptr,
                        })
                    } else {
                        None
                    };

                    let block = match preloaded.attn {
                        PreloadedAttnShards::FullAttention {
                            qkv_shard,
                            output_gate_shard,
                            o_shard,
                        } => {
                            let kv_ord = full_attn_layer_ids.len();
                            full_attn_layer_ids.push(layer_id);

                            let qkv_proj = qkv_shard.upload_pipelined(
                                &mut weight_arena,
                                &stream,
                                &mut upload_ring,
                            )?;
                            let output_gate_proj = match output_gate_shard {
                                Some(shard) => Some(shard.upload_pipelined(
                                    &mut weight_arena,
                                    &stream,
                                    &mut upload_ring,
                                )?),
                                None => None,
                            };
                            let o_proj = o_shard.upload_pipelined(
                                &mut weight_arena,
                                &stream,
                                &mut upload_ring,
                            )?;

                            let (q_norm_ptr, k_norm_ptr) = if cfg.is_muse_glimmer() {
                                (0u64, 0u64)
                            } else {
                                let q_norm_key = archive
                                    .resolve_name(&format!("{pfx}.self_attn.q_norm.weight"))
                                    .ok_or_else(|| loader_err("missing q_norm"))?;
                                let q_norm = archive
                                    .read_f16_bits(&q_norm_key)
                                    .map_err(|_| loader_err("read q_norm"))?;
                                let q_norm_ptr = upload_ring.upload_slice(
                                    &mut weight_arena,
                                    &q_norm,
                                    &stream,
                                )?;

                                let k_norm_key = archive
                                    .resolve_name(&format!("{pfx}.self_attn.k_norm.weight"))
                                    .ok_or_else(|| loader_err("missing k_norm"))?;
                                let k_norm = archive
                                    .read_f16_bits(&k_norm_key)
                                    .map_err(|_| loader_err("read k_norm"))?;
                                let k_norm_ptr = upload_ring.upload_slice(
                                    &mut weight_arena,
                                    &k_norm,
                                    &stream,
                                )?;
                                (q_norm_ptr, k_norm_ptr)
                            };

                            let qsa_indexer = if cfg.uses_qsa() {
                                Some(load_qsa_indexer_weights(
                                    archive,
                                    cfg,
                                    &pfx,
                                    &mut weight_arena,
                                    &stream,
                                    &mut upload_ring,
                                )?)
                            } else {
                                None
                            };

                            LayerBlockWeights::FullAttention(FullAttentionLayerWeights {
                                layer_id,
                                kv_layer_ordinal: kv_ord,
                                qkv_proj,
                                output_gate_proj,
                                o_proj,
                                q_norm_ptr,
                                k_norm_ptr,
                                qsa_indexer,
                            })
                        }
                        PreloadedAttnShards::LinearAttention {
                            qkvz_shard,
                            ba_shard,
                            out_shard,
                        } => {
                            let gdn_ord = gdn_layer_ids.len();
                            gdn_layer_ids.push(layer_id);

                            let in_proj_qkvz = qkvz_shard.upload_pipelined(
                                &mut weight_arena,
                                &stream,
                                &mut upload_ring,
                            )?;
                            let in_proj_ba = ba_shard.upload_pipelined(
                                &mut weight_arena,
                                &stream,
                                &mut upload_ring,
                            )?;
                            let out_proj = out_shard.upload_pipelined(
                                &mut weight_arena,
                                &stream,
                                &mut upload_ring,
                            )?;

                            let conv_key = archive
                                .resolve_name(&format!("{pfx}.linear_attn.conv1d.weight"))
                                .ok_or_else(|| loader_err("missing conv1d.weight"))?;
                            let conv_all = archive
                                .read_f16_bits(&conv_key)
                                .map_err(|_| loader_err("read conv1d.weight"))?;
                            let k_sz = cfg.linear_conv_kernel_dim;
                            let mut conv_local =
                                Vec::with_capacity((2 * gdn_k_local + gdn_v_local) * k_sz);
                            conv_local.extend_from_slice(
                                &conv_all
                                    [rank * gdn_k_local * k_sz..(rank + 1) * gdn_k_local * k_sz],
                            );
                            conv_local.extend_from_slice(
                                &conv_all[(gdn_k_total + rank * gdn_k_local) * k_sz
                                    ..(gdn_k_total + (rank + 1) * gdn_k_local) * k_sz],
                            );
                            conv_local.extend_from_slice(
                                &conv_all[(2 * gdn_k_total + rank * gdn_v_local) * k_sz
                                    ..(2 * gdn_k_total + (rank + 1) * gdn_v_local) * k_sz],
                            );
                            let conv_weight_ptr = upload_ring.upload_slice(
                                &mut weight_arena,
                                &conv_local,
                                &stream,
                            )?;

                            let a_log_key = archive
                                .resolve_name(&format!("{pfx}.linear_attn.A_log"))
                                .ok_or_else(|| loader_err("missing A_log"))?;
                            let a_log_all = archive
                                .read_f32(&a_log_key)
                                .map_err(|_| loader_err("read A_log"))?;
                            let a_log_local =
                                &a_log_all[rank * local_v_heads..(rank + 1) * local_v_heads];
                            let a_log_ptr = upload_ring.upload_slice(
                                &mut weight_arena,
                                a_log_local,
                                &stream,
                            )?;

                            let dt_bias_key = archive
                                .resolve_name(&format!("{pfx}.linear_attn.dt_bias"))
                                .ok_or_else(|| loader_err("missing dt_bias"))?;
                            let dt_bias_all = archive
                                .read_f32(&dt_bias_key)
                                .map_err(|_| loader_err("read dt_bias"))?;
                            let dt_bias_local =
                                &dt_bias_all[rank * local_v_heads..(rank + 1) * local_v_heads];
                            let dt_bias_ptr = upload_ring.upload_slice(
                                &mut weight_arena,
                                dt_bias_local,
                                &stream,
                            )?;

                            let norm_w_key = archive
                                .resolve_name(&format!("{pfx}.linear_attn.norm.weight"))
                                .ok_or_else(|| loader_err("missing linear_attn.norm.weight"))?;
                            let norm_w_all = archive
                                .read_f16_bits(&norm_w_key)
                                .map_err(|_| loader_err("read linear_attn.norm.weight"))?;
                            let norm_weight_ptr = upload_ring.upload_slice(
                                &mut weight_arena,
                                &norm_w_all,
                                &stream,
                            )?;

                            LayerBlockWeights::LinearAttention(GdnLayerWeights {
                                layer_id,
                                gdn_layer_ordinal: gdn_ord,
                                in_proj_qkvz,
                                in_proj_ba,
                                out_proj,
                                conv_weight_ptr,
                                a_log_ptr,
                                dt_bias_ptr,
                                norm_weight_ptr,
                            })
                        }
                    };

                    let ffn = if let Some((gate_up_shard, down_shard)) = preloaded.dense_ffn {
                        let gate_up_proj = gate_up_shard.upload_pipelined(
                            &mut weight_arena,
                            &stream,
                            &mut upload_ring,
                        )?;
                        let down_proj = down_shard.upload_pipelined(
                            &mut weight_arena,
                            &stream,
                            &mut upload_ring,
                        )?;
                        FfnBlockWeights::Dense {
                            gate_up_proj,
                            down_proj,
                        }
                    } else {
                        FfnBlockWeights::Moe(Box::new(load_moe_layer_weights(
                            archive,
                            cfg,
                            cfg.uses_tiered_moe().then_some(layer_id),
                            &pfx,
                            [rank, tp_size],
                            &mut weight_arena,
                            (&stream, &mut upload_ring),
                        )?))
                    };

                    layers.push(DecoderLayerWeights {
                        layer_id,
                        residual,
                        mhc,
                        ple,
                        block,
                        ffn,
                    });
                }
                Ok(())
            })();
            drop(rx);
            let _ = producer.join();
            consume_res
        })?;

        drop(upload_ring);
        let aux_stream = CudaStream::new(device_id)?;
        let aux_marlin_ws = DeviceBuffer::alloc_on_stream(device_id, marlin_ws_bytes, &aux_stream)?;
        let aux_fork_event = crate::cuda::CudaEvent::new(device_id, false)?;
        let aux_join_event = crate::cuda::CudaEvent::new(device_id, false)?;
        stream.synchronize()?;
        aux_stream.synchronize()?;

        // Build virtual execution plan & independent per-visit KV/GDN cache ordinals.
        // For non-looped models `execution_plan == 0..num_hidden_layers`, preserving exact 1:1 ordinals.
        let execution_plan = cfg.execution_plan();
        let mut exec_cache_ordinals = Vec::with_capacity(execution_plan.len());
        let mut exec_full_attn_layer_ids = Vec::new();
        let mut exec_gdn_layer_ids = Vec::new();
        for (exec_idx, &phys_idx) in execution_plan.iter().enumerate() {
            match cfg.layer_types[phys_idx] {
                LayerKind::FullAttention => {
                    exec_cache_ordinals.push(exec_full_attn_layer_ids.len());
                    exec_full_attn_layer_ids.push(exec_idx);
                }
                LayerKind::LinearAttention => {
                    exec_cache_ordinals.push(exec_gdn_layer_ids.len());
                    exec_gdn_layer_ids.push(exec_idx);
                }
            }
        }
        full_attn_layer_ids = exec_full_attn_layer_ids;
        gdn_layer_ids = exec_gdn_layer_ids;

        Ok(PrePoolModelRank {
            rank,
            tp_size,
            device_id,
            device,
            stream,
            cublas,
            cfg: cfg.clone(),
            total_vram,
            free_vram,
            est_weight_bytes,
            local_kv_heads,
            local_v_heads,
            gdn_k_local,
            gdn_v_local,
            local_vocab_size,
            vocab_offset,
            full_attn_layer_ids,
            gdn_layer_ids,
            execution_plan,
            exec_cache_ordinals,
            weight_arena,
            scratch_arena,
            batch_meta_arena,
            marlin_ws,
            embed_tokens_ptr,
            host_embed_tokens,
            final_residual,
            lm_head,
            layers,
            aux_stream,
            aux_marlin_ws,
            aux_fork_event,
            aux_join_event,
        })
    }
}

#[cfg(feature = "cuda")]
impl PrePoolModelRank {
    /// Initializes optional `PleRankRuntime` and `RankTieredMoe` **before** sizing and
    /// allocating `StateBundlePool` and `KvPool` so pool budgets observe live GPU free VRAM
    /// after all model-resident caches and staging workspaces are already allocated.
    pub(super) fn finalize_runtime_and_pools(
        self,
        archive: &SafetensorsArchive,
        kv_policy: KvFormatPolicy,
        capacity: PoolCapacity,
        ple_shared: Option<&(
            std::sync::Arc<crate::ple::PleNgramHasher>,
            std::sync::Arc<crate::ple::PleMmapTable>,
        )>,
    ) -> Result<Qwen3_5ModelRank> {
        let Self {
            rank,
            tp_size,
            device_id,
            device,
            stream,
            cublas,
            cfg,
            total_vram,
            free_vram,
            est_weight_bytes,
            local_kv_heads,
            local_v_heads,
            gdn_k_local,
            gdn_v_local,
            local_vocab_size,
            vocab_offset,
            full_attn_layer_ids,
            gdn_layer_ids,
            execution_plan,
            exec_cache_ordinals,
            weight_arena,
            scratch_arena,
            batch_meta_arena,
            marlin_ws,
            embed_tokens_ptr,
            host_embed_tokens,
            final_residual,
            lm_head,
            layers,
            aux_stream,
            aux_marlin_ws,
            aux_fork_event,
            aux_join_event,
        } = self;

        let _ = CudaDevice::set_current(device_id)?;

        // 1. Allocate PLE staging buffers first so live `mem_info` accounts for them.
        let ple_runtime = if let Some((hasher, table)) = ple_shared {
            Some(super::rank_runtime::alloc_ple_runtime(
                device_id,
                &cfg,
                std::sync::Arc::clone(hasher),
                std::sync::Arc::clone(table),
            )?)
        } else {
            None
        };

        let requested_kv_pages = capacity.kv_pages;
        let block_size = KV_PAGE_BLOCK_TOKENS;
        let supports_fp8_kv = device.props()?.supports_fp8_kv();
        let (bytes_per_kv_page_all_layers, bytes_per_state_slot) =
            target_pool_geometry_with_fp8(&cfg, tp_size, kv_policy, supports_fp8_kv);
        let default_state_slots =
            if cfg.uses_ple() || est_weight_bytes >= LARGE_MODEL_WEIGHT_THRESHOLD_BYTES {
                PLE_OR_LARGE_MODEL_DEFAULT_STATE_SLOTS
            } else {
                STANDARD_DEFAULT_STATE_SLOTS
            };
        let requested_state_slots = capacity.state_slots.unwrap_or(default_state_slots);
        let default_pages = requested_kv_pages.or(Some(DEFAULT_TARGET_KV_PAGES));
        let req_kv_bytes = default_pages
            .unwrap_or(DEFAULT_TARGET_KV_PAGES)
            .saturating_mul(bytes_per_kv_page_all_layers);
        let base_headroom =
            target_base_headroom(&cfg, tp_size, default_pages.unwrap_or(0), free_vram);
        let rank0_extra_headroom = if rank == 0 {
            capacity.rank0_extra_headroom_bytes
        } else {
            0
        };
        let min_state_slots_for_moe = if capacity.state_slots.is_some() {
            tiered_moe_min_state_slots_for_budget(
                tp_size,
                capacity.native_mtp,
                default_pages.unwrap_or(0),
                requested_state_slots,
                capacity.dflash_reserve_bytes,
                capacity.dflash_min_state_slots,
            )
        } else if tp_size >= 2 {
            requested_state_slots
        } else {
            requested_state_slots
                .min(SINGLE_GPU_DFLASH2_MIN_STATE_SLOTS)
                .max(capacity.dflash_min_state_slots)
        };

        // 2. Plan and allocate `RankTieredMoe` (GPU `HotExpertCache` + double-buffered H2D
        //    staging workspace) BEFORE sizing `StateBundlePool` and `KvPool`.
        let (tiered_moe, tiered_moe_hot_per_layer, actual_tiered_moe_bytes, post_pool_moe_reserve) =
            if cfg.uses_tiered_moe() {
                let post_weight_available = device.mem_info()?.0;
                let moe_vision_extra = vision_lazy_extra_headroom(
                    &cfg,
                    tp_size,
                    capacity.state_slots.is_some() && has_vision_weights(&cfg, archive),
                    base_headroom,
                );
                let (hot_per_layer, total_moe_reserve) = plan_tiered_moe_hot_per_layer_with_options(
                    &cfg,
                    tp_size,
                    post_weight_available,
                    base_headroom
                        .saturating_add(moe_vision_extra)
                        .saturating_add(req_kv_bytes)
                        .saturating_add(capacity.lora_reserve.device_bytes_per_rank)
                        .saturating_add(rank0_extra_headroom),
                    bytes_per_state_slot.saturating_mul(min_state_slots_for_moe),
                    capacity.native_mtp,
                    capacity.dflash_reserve_bytes,
                );
                let stage_cap = select_tiered_moe_stage_capacity(&cfg, tp_size, hot_per_layer);
                let eff_dp = capacity.dp_size.max(1);
                let dp_rank = (device_id.max(0) as usize / tp_size.max(1)).min(eff_dp - 1);
                let tm = crate::moe_offload::RankTieredMoe::load_for_rank_with_dp(
                    archive,
                    &cfg,
                    device_id,
                    rank,
                    tp_size,
                    dp_rank,
                    eff_dp,
                    hot_per_layer,
                    stage_cap,
                    &stream,
                )?;
                stream.synchronize()?;
                let available_after_moe = device.mem_info()?.0;
                let allocated_bytes = post_weight_available.saturating_sub(available_after_moe);
                let post_pool_reserve = total_moe_reserve.saturating_sub(allocated_bytes);
                (Some(tm), hot_per_layer, allocated_bytes, post_pool_reserve)
            } else {
                (None, 0, 0, 0)
            };

        // 3. Size and allocate `StateBundlePool` & `KvPool` from live post-TieredMoE free VRAM.
        let mtp_experts_w4 = cfg.quant.bits() == 4
            && (archive
                .resolve_name("mtp.layers.0.mlp.experts.0.gate_proj.qweight")
                .is_some()
                || archive
                    .resolve_name("mtp.layers.0.mlp.experts.0.gate_proj.weight_packed")
                    .is_some());
        let mtp_weight_base_bytes = if capacity.state_slots.is_some()
            && capacity.native_mtp
            && cfg.num_experts > 0
            && !cfg.uses_tiered_moe()
            && !cfg.uses_host_f16_experts()
        {
            crate::mtp::estimate_mtp_weight_base_bytes_from_archive(
                &cfg, archive, tp_size, false, false,
            )
        } else {
            None
        };
        let finalize_pages = default_pages.unwrap_or(DEFAULT_TARGET_KV_PAGES);
        let resident_moe_mtp_reserve = resident_moe_mtp_serving_reserve_for_budget(
            &cfg,
            tp_size,
            finalize_pages,
            capacity.state_slots.is_some(),
            capacity.native_mtp,
            mtp_experts_w4,
            mtp_weight_base_bytes,
            base_headroom,
            has_vision_weights(&cfg, archive),
        );
        // When DFlash2 is active (`dflash_reserve_bytes > 0`), native MTP is not loaded,
        // so `dflash_reserve_bytes` replaces `post_pool_moe_reserve` rather than stacking on top.
        let post_pool_spec_or_moe_reserve = if capacity.dflash_reserve_bytes > 0 {
            capacity.dflash_reserve_bytes
        } else {
            post_pool_moe_reserve
        };
        let required_headroom = base_headroom
            .saturating_add(if capacity.native_mtp {
                crate::mtp::mtp_serving_reserve(
                    &cfg,
                    tp_size,
                    default_pages
                        .unwrap_or(DEFAULT_TARGET_KV_PAGES)
                        .saturating_mul(16),
                )
            } else {
                0
            })
            .saturating_add(resident_moe_mtp_reserve)
            .saturating_add(post_pool_spec_or_moe_reserve)
            .saturating_add(capacity.lora_reserve.device_bytes_per_rank)
            .saturating_add(rank0_extra_headroom);
        let use_live_pool_budget = capacity.state_slots.is_some() || cfg.uses_tiered_moe();
        let pool_weight_bytes = pool_weight_budget(
            use_live_pool_budget,
            weight_arena.used(),
            weight_arena.capacity(),
        );
        let available_for_pools = if use_live_pool_budget {
            device.mem_info()?.0
        } else {
            free_vram.saturating_sub(pool_weight_bytes.saturating_add(scratch_arena.capacity()))
        };
        let base_fixed = pool_weight_bytes
            .saturating_add(scratch_arena.capacity())
            .saturating_add(required_headroom)
            .saturating_add(req_kv_bytes);
        let effective_requested_state_slots =
            if cfg.uses_tiered_moe() && capacity.state_slots.is_some() {
                let max_tiered_serving_slots = if tp_size >= 2 {
                    if capacity.native_mtp && default_pages.unwrap_or(0) < 2048 {
                        16
                    } else {
                        18
                    }
                } else if capacity.dflash_reserve_bytes > 0 {
                    // Preserve `>= 384 MiB` post-drafter VRAM headroom on 24 GiB TP=1 cards so all
                    // `m_verify = 1..=8` speculative verification CUDA Graphs fit without OOM.
                    16
                } else {
                    20
                }
                .max(capacity.dflash_min_state_slots);
                requested_state_slots
                    .min(max_tiered_serving_slots)
                    .max(capacity.dflash_min_state_slots)
            } else {
                requested_state_slots.max(capacity.dflash_min_state_slots)
            };
        let (state_budget_free, state_budget_fixed, vision_reserve) =
            if capacity.state_slots.is_some() {
                // Serving can request many more slots than single-request defaults.
                // `available_for_pools` already reflects live arena capacity, `PleRankRuntime`,
                // and `RankTieredMoe`. `Qwen3VisionEncoder` is loaded lazily on the first
                // multimodal request (`ensure_vision_encoder_loaded`) and requires up to
                // `VISION_ENCODER_LAZY_RESERVE_BYTES` (1.5 GiB) total free VRAM (weights +
                // ViT activations). Always reserve the delta above `base_headroom` ahead of
                // optional extra GDN state slots symmetrically across TP ranks (preventing
                // non-zero ranks from allocating extra state/checkpoint buffers that
                // `truncate_slots` cannot free), protecting only `min_state_floor`.
                let base_reserved = required_headroom.saturating_add(req_kv_bytes);
                let min_state_floor = if capacity.dflash_reserve_bytes != 0 {
                    capacity.dflash_min_state_slots
                } else if capacity.native_mtp {
                    8.min(effective_requested_state_slots)
                        .max(MIN_ACTIVE_STATE_SLOTS)
                } else {
                    MIN_ACTIVE_STATE_SLOTS
                };
                let min_state_bytes = bytes_per_state_slot.saturating_mul(min_state_floor);
                let desired_vision_extra = vision_lazy_extra_headroom(
                    &cfg,
                    tp_size,
                    has_vision_weights(&cfg, archive),
                    base_headroom,
                );
                let vision_reserve = available_for_pools
                    .saturating_sub(base_reserved.saturating_add(min_state_bytes))
                    .min(desired_vision_extra);
                let reserved = base_reserved.saturating_add(vision_reserve);
                if available_for_pools
                    < reserved
                        .saturating_add(bytes_per_state_slot.saturating_mul(MIN_ACTIVE_STATE_SLOTS))
                {
                    return Err(loader_err(
                        "insufficient VRAM for serving state pool and headroom",
                    ));
                }
                (available_for_pools, reserved, vision_reserve)
            } else if cfg.uses_tiered_moe() {
                (
                    available_for_pools,
                    required_headroom.saturating_add(req_kv_bytes),
                    0,
                )
            } else {
                (free_vram, base_fixed, 0)
            };
        let total_state_slots = clamp_state_slots(
            effective_requested_state_slots,
            state_budget_free,
            state_budget_fixed,
            bytes_per_state_slot,
        );
        if total_state_slots < capacity.dflash_min_state_slots {
            return Err(loader_err_msg(format!(
                "insufficient memory for DFlash2: got {} target state slots (requires at least {} plus {:.2} GiB draft reserve; pool_free={:.2} GiB, fixed={:.2} GiB, kv={:.2} GiB, hot_per_layer={}); reduce KV capacity",
                total_state_slots,
                capacity.dflash_min_state_slots,
                capacity.dflash_reserve_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
                state_budget_free as f64 / (1024.0 * 1024.0 * 1024.0),
                state_budget_fixed as f64 / (1024.0 * 1024.0 * 1024.0),
                req_kv_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
                tiered_moe_hot_per_layer,
            )));
        }
        if rank == 0
            && capacity.state_slots.is_some()
            && total_state_slots < effective_requested_state_slots
        {
            eprintln!(
                "warning: serving GDN state pool clamped from {} to {} slots (~{} concurrent active sequences) due to VRAM budget",
                effective_requested_state_slots,
                total_state_slots,
                (total_state_slots / super::rank_capacity::SERVING_STATE_SLOTS_PER_SEQ).max(1),
            );
        }
        let conv_dim = 2 * gdn_k_local + gdn_v_local;
        let mut state_pool = StateBundlePool::new(
            device_id,
            &gdn_layer_ids,
            total_state_slots,
            conv_dim,
            cfg.linear_conv_kernel_dim,
            local_v_heads,
            cfg.linear_key_head_dim,
            cfg.linear_value_head_dim,
        )?;
        if cfg.uses_ple() {
            state_pool.init_ple_state(
                cfg.hc_count * cfg.hidden_size,
                cfg.eos_token_ids.first().copied().unwrap_or(248044),
            )?;
        }
        let state_pool_bytes = total_state_slots * bytes_per_state_slot;

        let (plan_free_vram, plan_weight_bytes) = if use_live_pool_budget {
            let resident_model_bytes = weight_arena.used().saturating_add(actual_tiered_moe_bytes);
            let synthetic_free = available_for_pools
                .saturating_add(resident_model_bytes)
                .saturating_add(scratch_arena.capacity());
            (synthetic_free, resident_model_bytes)
        } else {
            (free_vram, pool_weight_bytes)
        };
        let fixed_without_kv = plan_weight_bytes
            .saturating_add(scratch_arena.capacity())
            .saturating_add(state_pool_bytes);
        let pool_headroom = required_headroom.saturating_add(vision_reserve);
        let planned_kv_pages = plan_target_kv_pages(
            requested_kv_pages,
            capacity.state_slots.is_some(),
            capacity.dflash_reserve_bytes,
            capacity.native_mtp,
            plan_free_vram,
            fixed_without_kv,
            pool_headroom,
            bytes_per_kv_page_all_layers,
        );
        let capacity_plan = CapacityPlanner::plan_with_headroom(
            total_vram,
            plan_free_vram,
            plan_weight_bytes,
            scratch_arena.capacity(),
            state_pool_bytes,
            bytes_per_kv_page_all_layers,
            Some(planned_kv_pages),
            pool_headroom,
        )
        .map_err(|e| loader_err_ctx("CapacityPlanner failed", e))?;

        let mut kv_pool = KvPool::new_target_full_attn(
            device_id,
            &full_attn_layer_ids,
            local_kv_heads,
            cfg.head_dim,
            block_size,
            capacity_plan.max_kv_pages_per_layer,
            kv_policy,
        )?;
        if cfg.uses_qsa() {
            kv_pool.init_qsa_comp_cache(cfg.indexer_head_dim, cfg.indexer_compress_ratio)?;
            state_pool.init_qsa_raw_k_state(
                full_attn_layer_ids.len(),
                cfg.indexer_head_dim,
                cfg.indexer_compress_ratio,
            )?;
        }
        if capacity.enable_checkpoint_pool {
            let host_budget_ranks = tp_size.saturating_mul(capacity.dp_size.max(1));
            let host_kv_pages = crate::cache::plan_auto_host_kv_swap_pages(
                kv_pool.page_bundle_bytes(),
                host_budget_ranks,
                crate::cache::detect_available_host_ram_bytes(),
            );
            kv_pool.enable_host_swap(host_kv_pages);
        }

        let checkpoint_pool = Self::build_rank_checkpoint_pool(
            &device,
            &stream,
            &state_pool,
            !gdn_layer_ids.is_empty(),
            tp_size,
            pool_headroom,
            capacity,
        )?;

        let decode_io =
            DecodeGraphIo::new(device_id, capacity_plan.max_kv_pages_per_layer, &stream)?;
        let spec_verify_io =
            SpecVerifyGraphIo::new(device_id, capacity_plan.max_kv_pages_per_layer, &stream)?;
        let batched_spec_verify_io = BatchedSpecVerifyGraphIo::new(device_id, &stream)?;
        let batched_decode_io =
            BatchedDecodeGraphIo::new(device_id, capacity_plan.max_kv_pages_per_layer, &stream)?;
        device.synchronize()?;

        Ok(Qwen3_5ModelRank {
            rank,
            tp_size,
            device,
            stream,
            cublas,
            cfg,
            weight_arena,
            scratch_arena,
            batch_meta_arena,
            marlin_ws,
            embed_tokens_ptr,
            host_embed_tokens,
            final_residual,
            lm_head,
            local_vocab_size,
            vocab_offset,
            layers,
            execution_plan,
            exec_cache_ordinals,
            kv_pool,
            state_pool,
            checkpoint_pool,
            decode_io,
            decode_graph: Vec::new(),
            spec_verify_io,
            spec_verify_graphs: Vec::new(),
            failed_spec_verify_keys: Vec::new(),
            batched_spec_verify_io,
            batched_spec_verify_graphs: Vec::new(),
            failed_batched_spec_verify_keys: Vec::new(),
            batched_decode_io,
            batched_decode_graphs: Vec::new(),
            aux_stream,
            aux_marlin_ws,
            aux_fork_event,
            aux_join_event,
            capacity_plan,
            tap_layer_ids: Vec::new(),
            tap_final_postnorm: false,
            hc_tap_next_attn_mix: false,
            tap_aux_bf16: None,
            speculative_logits: None,
            speculative_logits_rows: 0,
            last_logits_ptr: 0,
            last_logits_rows: 0,
            captured_decode_logits_ptr: 0,
            last_final_hidden_f16: None,
            max_tap_rows: 0,
            current_pos_plane_stride: 0,
            pending_visual_splice: None,
            vision_splice_idx: None,
            vision_splice_emb: None,
            last_norm_hidden_ptr: 0,
            last_norm_hidden_rows: 0,
            last_mtp_hidden_ptr: 0,
            last_mtp_hidden_rows: 0,
            last_batch_state_slots: vec![0],
            tiered_moe,
            tiered_moe_hot_per_layer,
            ple_runtime,
            lora_runtime: None,
            is_capturing_graph: false,
        })
    }

    fn build_rank_checkpoint_pool(
        device: &CudaDevice,
        stream: &CudaStream,
        state_pool: &StateBundlePool,
        has_gdn_layers: bool,
        tp_size: usize,
        required_headroom: usize,
        capacity: PoolCapacity,
    ) -> Result<Option<crate::cache::GdnCheckpointPool>> {
        if !has_gdn_layers
            || (!capacity.enable_checkpoint_pool
                && capacity.checkpoint_vram_slots.is_none()
                && capacity.checkpoint_host_slots.is_none())
        {
            return Ok(None);
        }
        let explicit_pool =
            capacity.checkpoint_vram_slots.is_some() || capacity.checkpoint_host_slots.is_some();
        let ckpt_layout = crate::cache::GdnCheckpointLayout::from_state_pool(state_pool);
        let vram_slots = match capacity.checkpoint_vram_slots {
            Some(v) => v,
            None => match device.mem_info() {
                Ok((live_free_after_kv, _)) => {
                    let safety_floor = required_headroom.saturating_add(256 * 1024 * 1024);
                    let spare_vram = live_free_after_kv.saturating_sub(safety_floor);
                    (spare_vram / ckpt_layout.bundle_bytes.max(1))
                        .min(crate::cache::MAX_AUTO_VRAM_CHECKPOINT_SLOTS)
                }
                Err(_) => 0,
            },
        };
        let host_slots = match capacity.checkpoint_host_slots {
            Some(h) => h,
            None => crate::cache::plan_auto_host_checkpoint_slots(
                ckpt_layout.bundle_bytes,
                tp_size.saturating_mul(capacity.dp_size.max(1)),
                crate::cache::detect_available_host_ram_bytes(),
            ),
        };
        if vram_slots.saturating_add(host_slots) == 0 {
            return Ok(None);
        }
        match crate::cache::GdnCheckpointPool::new(state_pool, vram_slots, host_slots, stream) {
            Ok(pool) => Ok(Some(pool)),
            Err(e) if explicit_pool => Err(e),
            Err(_) if vram_slots > 0 && host_slots > 0 => {
                Ok(crate::cache::GdnCheckpointPool::new(state_pool, 0, host_slots, stream).ok())
            }
            Err(_) => Ok(None),
        }
    }
}
