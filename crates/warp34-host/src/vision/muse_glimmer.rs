//! Meta Muse Glimmer 1.x ViT-G/14 vision tower (`model.vision_tower.*`),
//! `vision_adapter` (`6144 -> 4096 -> 4096`), `vision_projection` (`4096 -> H_text`),
//! and weightless `perception_emb_norm`.

#[cfg(any(feature = "cuda", test))]
use super::*;

#[cfg(feature = "cuda")]
use linear::{
    forward_bias_maybe_defer, load_fused_qkv_projection, load_projection, load_projection_no_bias,
    projection_scratch_bytes,
};

/// Bilinear interpolation of Muse Glimmer's `[pos_emb_height * pos_emb_width, hidden]` table
/// onto a `(grid_h, grid_w)` patch grid, matching `MuseGlimmerVisionEncoder._get_pos_emb`.
/// Out-of-bounds sample corners are zero-weighted (not clamped).
pub fn muse_glimmer_pos_emb_bilinear(
    pos_table_f32: &[f32],
    pos_emb_height: usize,
    pos_emb_width: usize,
    hidden: usize,
    grid_h: usize,
    grid_w: usize,
    use_ij_pos_encoding: bool,
) -> Vec<f32> {
    let (gh, gw) = if use_ij_pos_encoding {
        (grid_h, grid_w)
    } else {
        (grid_w, grid_h)
    };
    let n = gh * gw;
    let mut out = vec![0.0f32; n * hidden];
    let scale_h = (pos_emb_height as f64 / gh as f64) as f32;
    let scale_w = (pos_emb_width as f64 / gw as f64) as f32;
    let ph_i = pos_emb_height as isize;
    let pw_i = pos_emb_width as isize;

    for r in 0..gh {
        let hg = (r as f32 + 0.5) * scale_h - 0.5;
        let hf = hg.floor() as isize;
        let hc = hf + 1;
        let h_frac = hg - hf as f32;
        let hf_valid = hf >= 0 && hf < ph_i;
        let hc_valid = hc >= 0 && hc < ph_i;
        let hf_off = hf.clamp(0, ph_i - 1) as usize * pos_emb_width;
        let hc_off = hc.clamp(0, ph_i - 1) as usize * pos_emb_width;

        for c in 0..gw {
            let wg = (c as f32 + 0.5) * scale_w - 0.5;
            let wf = wg.floor() as isize;
            let wc = wf + 1;
            let w_frac = wg - wf as f32;
            let wf_valid = wf >= 0 && wf < pw_i;
            let wc_valid = wc >= 0 && wc < pw_i;
            let wf_u = wf.clamp(0, pw_i - 1) as usize;
            let wc_u = wc.clamp(0, pw_i - 1) as usize;

            let idxs = [hf_off + wf_u, hf_off + wc_u, hc_off + wf_u, hc_off + wc_u];
            let weights = [
                if hf_valid && wf_valid {
                    (1.0 - h_frac) * (1.0 - w_frac)
                } else {
                    0.0
                },
                if hf_valid && wc_valid {
                    (1.0 - h_frac) * w_frac
                } else {
                    0.0
                },
                if hc_valid && wf_valid {
                    h_frac * (1.0 - w_frac)
                } else {
                    0.0
                },
                if hc_valid && wc_valid {
                    h_frac * w_frac
                } else {
                    0.0
                },
            ];
            let dst = &mut out[(r * gw + c) * hidden..(r * gw + c + 1) * hidden];
            for (&idx, &w) in idxs.iter().zip(weights.iter()) {
                if w == 0.0 {
                    continue;
                }
                let src = &pos_table_f32[idx * hidden..(idx + 1) * hidden];
                for (d, &s) in dst.iter_mut().zip(src.iter()) {
                    *d += s * w;
                }
            }
        }
    }
    out
}

/// Computes the `block_h x block_w` sparse-window token permutation and per-window valid lengths,
/// matching `MuseGlimmerVisionEncoder._get_sparse_permutation`.
pub fn muse_glimmer_sparse_permutation(
    grid_h: usize,
    grid_w: usize,
    block_h: usize,
    block_w: usize,
) -> (Vec<i32>, Vec<i32>) {
    let tiles_h = grid_h.div_ceil(block_h);
    let tiles_w = grid_w.div_ceil(block_w);
    let mut order = Vec::with_capacity(grid_h * grid_w);
    let mut seq_lens = Vec::with_capacity(tiles_h * tiles_w);
    for th in 0..tiles_h {
        let r0 = th * block_h;
        let r1 = (r0 + block_h).min(grid_h);
        for tw in 0..tiles_w {
            let c0 = tw * block_w;
            let c1 = (c0 + block_w).min(grid_w);
            let mut count = 0i32;
            for r in r0..r1 {
                for c in c0..c1 {
                    order.push((r * grid_w + c) as i32);
                    count += 1;
                }
            }
            seq_lens.push(count);
        }
    }
    (order, seq_lens)
}

/// Computes the `merge_size x merge_size` spatial grouping order for pixel-shuffle downsample,
/// matching `MuseGlimmerVisionEncoder._get_pixel_shuffle_order`.
pub fn muse_glimmer_pixel_shuffle_order(
    grid_h: usize,
    grid_w: usize,
    merge_size: usize,
) -> Vec<i32> {
    let bh = grid_h / merge_size;
    let bw = grid_w / merge_size;
    let mut order = Vec::with_capacity(grid_h * grid_w);
    for r_blk in 0..bh {
        for c_blk in 0..bw {
            for mr in 0..merge_size {
                for mc in 0..merge_size {
                    let r = r_blk * merge_size + mr;
                    let c = c_blk * merge_size + mc;
                    order.push((r * grid_w + c) as i32);
                }
            }
        }
    }
    order
}

#[cfg(feature = "cuda")]
struct MuseGlimmerVisionBlockWeights {
    norm1_weight: u64,
    norm1_bias: u64,
    qkv_proj: LinearProj,
    qkv_bias: u64,
    attn_proj: LinearProj,
    attn_proj_bias: u64,
    norm2_weight: u64,
    norm2_bias: u64,
    mlp_fc1: LinearProj,
    mlp_fc1_bias: u64,
    mlp_fc2: LinearProj,
    mlp_fc2_bias: u64,
}

#[cfg(feature = "cuda")]
pub struct MuseGlimmerVisionEncoder {
    pub cfg: VisionConfig,
    pub text_hidden_size: usize,
    pub text_rms_norm_eps: f32,
    pub device_id: i32,
    pub _arena: DeviceArena,
    pub patch_embed: LinearProj,
    pub pos_embed_f32: Vec<f32>,
    pub ln_pre_weight: u64,
    pub ln_pre_bias: u64,
    pub ln_post_weight: u64,
    pub ln_post_bias: u64,
    blocks: Vec<MuseGlimmerVisionBlockWeights>,
    adapter_fc1: LinearProj,
    adapter_fc2: LinearProj,
    vision_projection: LinearProj,
    marlin_ws: DeviceBuffer,
    marlin_ws_ints: usize,
    has_sparse_layers: bool,
}

#[cfg(feature = "cuda")]
const VISION_LINEAR_CHUNK_ROWS: usize = 2048;

#[cfg(feature = "cuda")]
fn is_muse_glimmer_vision_tensor(name: &str) -> bool {
    name.starts_with("model.vision_tower.")
        || name.starts_with("vision_tower.")
        || name.starts_with("model.vision_adapter.")
        || name.starts_with("vision_adapter.")
        || name.starts_with("model.vision_projection.")
        || name.starts_with("vision_projection.")
}

/// Sizes the persistent GPU weight arena from the actual safetensors header bytes of
/// `model.vision_{tower,adapter,projection}.*` rather than a coarse `bytes_per_elem` guess.
/// For W4A16-HGPTQ ViT-G/14 (~980 MiB raw), this avoids ~550+ MiB of dead arena over-allocation.
#[cfg(feature = "cuda")]
fn estimate_muse_glimmer_vision_arena_bytes(
    archive: &SafetensorsArchive,
    cfg: &VisionConfig,
    text_hidden_size: usize,
    quant: &QuantScheme,
) -> usize {
    let mut tensor_bytes = 0usize;
    let mut matched = 0usize;
    for (name, info) in archive.iter_entries() {
        if !is_muse_glimmer_vision_tensor(name)
            || name.ends_with(".pos_emb")
            || name.ends_with(".g_idx")
            || name.ends_with(".weight_g_idx")
            || name.ends_with(".weight_shape")
            || (name.ends_with(".qzeros") && !quant.expects_zero_points())
        {
            continue;
        }
        // Unquantized / norm / bias tensors are uploaded as FP16 (2 B/elem); packed W4/W8
        // tensors keep their archive byte size (with minor Marlin tile padding covered below).
        let raw_bytes = match info.dtype.as_str() {
            "F16" | "BF16" | "F32" => info.num_elems().saturating_mul(2),
            _ => usize::try_from(info.len_bytes).unwrap_or(usize::MAX),
        };
        let aligned = raw_bytes.saturating_add(255) & !255;
        tensor_bytes = tensor_bytes.saturating_add(aligned);
        matched += 1;
    }
    if matched > 0 {
        // 6% slack covers Marlin tile padding + fused QKV/Hadamard repack alignment.
        return ((tensor_bytes as f64) * 1.06) as usize + 16 * 1024 * 1024;
    }

    let h = cfg.hidden_size;
    let interm = cfg.intermediate_size;
    let out_h = cfg.out_hidden_size;
    let proj_h = cfg.projector_hidden_size;
    let patch_dim = cfg.patch_input_dim();
    let bytes_per_elem: f64 = match quant {
        QuantScheme::Unquantized => 2.1,
        _ => 0.62,
    };
    let block_elems = 3 * h * h + h * h + 2 * h * interm;
    let proj_elems = out_h * proj_h + proj_h * proj_h + proj_h * text_hidden_size;
    (((cfg.depth * block_elems + proj_elems) as f64) * bytes_per_elem) as usize
        + patch_dim * h * 2
        + 32 * 1024 * 1024
}

#[cfg(feature = "cuda")]
impl MuseGlimmerVisionEncoder {
    /// Attempts to load `model.vision_tower.*`, `model.vision_adapter.*`, and
    /// `model.vision_projection.*` from `archive`. Returns `Ok(None)` if the checkpoint
    /// is text-only (no `patch_embedding.weight`).
    pub fn try_load(
        archive: &SafetensorsArchive,
        cfg: &VisionConfig,
        text_hidden_size: usize,
        text_rms_norm_eps: f32,
        quant: &QuantScheme,
        device_id: i32,
        stream: &CudaStream,
    ) -> Result<Option<Self>> {
        let patch_name = "model.vision_tower.patch_embedder.patch_embedding.weight";
        if archive.resolve_name(patch_name).is_none() {
            return Ok(None);
        }

        let h = cfg.hidden_size;
        let interm = cfg.intermediate_size;
        let out_h = cfg.out_hidden_size;
        let proj_h = cfg.projector_hidden_size;
        let patch_dim = cfg.patch_input_dim();

        let est_bytes =
            estimate_muse_glimmer_vision_arena_bytes(archive, cfg, text_hidden_size, quant);
        let mut arena = DeviceArena::new(device_id, est_bytes)?;
        let mut staging: Option<DeviceBuffer> = None;

        let upload_f16 = |arena: &mut DeviceArena, name: &str, expected: usize| -> Result<u64> {
            let key = archive
                .resolve_name(name)
                .ok_or_else(|| CudaError::with_detail(-10, "missing vision tensor", name))?;
            let vals = archive
                .read_f16_bits(&key)
                .map_err(|e| CudaError::with_detail(-10, "load vision tensor", e.to_string()))?;
            if vals.len() != expected {
                return Err(CudaError::with_detail(
                    -10,
                    "vision tensor size mismatch",
                    format!("{name}: expected {expected}, got {}", vals.len()),
                ));
            }
            arena.upload_slice(&vals, stream)
        };

        let patch_embed = load_projection_no_bias(
            archive,
            "model.vision_tower.patch_embedder.patch_embedding",
            quant,
            h,
            patch_dim,
            &mut arena,
            stream,
            &mut staging,
        )?;
        let pos_key = archive
            .resolve_name("model.vision_tower.patch_embedder.position_embedding_table.weight")
            .ok_or_else(|| CudaError::new(-10, "missing vision pos_embed"))?;
        let pos_f16_bits = archive
            .read_f16_bits(&pos_key)
            .map_err(|e| CudaError::with_detail(-10, "load vision pos_embed", e.to_string()))?;
        let mut pos_embed_f32 = vec![0.0f32; pos_f16_bits.len()];
        f16_to_f32_slice(&pos_f16_bits, &mut pos_embed_f32);
        let expected_pos = cfg.pos_emb_height * cfg.pos_emb_width * h;
        if pos_embed_f32.len() != expected_pos {
            return Err(CudaError::with_detail(
                -10,
                "vision pos_embed size mismatch",
                format!("expected {expected_pos}, got {}", pos_embed_f32.len()),
            ));
        }

        let ln_pre_weight = upload_f16(&mut arena, "model.vision_tower.ln_pre.weight", h)?;
        let ln_pre_bias = upload_f16(&mut arena, "model.vision_tower.ln_pre.bias", h)?;
        let ln_post_weight = upload_f16(&mut arena, "model.vision_tower.ln_post.weight", h)?;
        let ln_post_bias = upload_f16(&mut arena, "model.vision_tower.ln_post.bias", h)?;

        let mut blocks = Vec::with_capacity(cfg.depth);
        for i in 0..cfg.depth {
            let pfx = format!("model.vision_tower.layers.{i}");
            let norm1_weight = upload_f16(&mut arena, &format!("{pfx}.norm1.weight"), h)?;
            let norm1_bias = upload_f16(&mut arena, &format!("{pfx}.norm1.bias"), h)?;
            let (qkv_proj, qkv_bias) = load_fused_qkv_projection(
                archive,
                &format!("{pfx}.attn.q_proj"),
                &format!("{pfx}.attn.k_proj"),
                &format!("{pfx}.attn.v_proj"),
                quant,
                h,
                &mut arena,
                stream,
                &mut staging,
            )?;
            let attn_proj = load_projection(
                archive,
                &format!("{pfx}.attn.proj"),
                quant,
                h,
                h,
                &mut arena,
                stream,
                &mut staging,
            )?;
            let attn_proj_bias = upload_f16(&mut arena, &format!("{pfx}.attn.proj.bias"), h)?;
            let norm2_weight = upload_f16(&mut arena, &format!("{pfx}.norm2.weight"), h)?;
            let norm2_bias = upload_f16(&mut arena, &format!("{pfx}.norm2.bias"), h)?;
            let mlp_fc1 = load_projection(
                archive,
                &format!("{pfx}.mlp.fc1"),
                quant,
                interm,
                h,
                &mut arena,
                stream,
                &mut staging,
            )?;
            let mlp_fc1_bias = upload_f16(&mut arena, &format!("{pfx}.mlp.fc1.bias"), interm)?;
            let mlp_fc2 = load_projection(
                archive,
                &format!("{pfx}.mlp.fc2"),
                quant,
                h,
                interm,
                &mut arena,
                stream,
                &mut staging,
            )?;
            let mlp_fc2_bias = upload_f16(&mut arena, &format!("{pfx}.mlp.fc2.bias"), h)?;
            blocks.push(MuseGlimmerVisionBlockWeights {
                norm1_weight,
                norm1_bias,
                qkv_proj,
                qkv_bias,
                attn_proj,
                attn_proj_bias,
                norm2_weight,
                norm2_bias,
                mlp_fc1,
                mlp_fc1_bias,
                mlp_fc2,
                mlp_fc2_bias,
            });
        }

        let adapter_fc1 = load_projection_no_bias(
            archive,
            "model.vision_adapter.fc1",
            quant,
            proj_h,
            out_h,
            &mut arena,
            stream,
            &mut staging,
        )?;
        let adapter_fc2 = load_projection_no_bias(
            archive,
            "model.vision_adapter.fc2",
            quant,
            proj_h,
            proj_h,
            &mut arena,
            stream,
            &mut staging,
        )?;
        let vision_projection = load_projection_no_bias(
            archive,
            "model.vision_projection",
            quant,
            text_hidden_size,
            proj_h,
            &mut arena,
            stream,
            &mut staging,
        )?;

        let marlin_ws_ints = CudaDevice::props_for(device_id)?.marlin_workspace_ints();
        let marlin_ws = DeviceBuffer::alloc(device_id, marlin_ws_ints * 4)?;
        marlin_ws.zero_async(stream)?;
        let has_sparse_layers = cfg.layer_types.iter().any(|t| t != "full_attention");

        stream.synchronize()?;
        Ok(Some(Self {
            cfg: cfg.clone(),
            text_hidden_size,
            text_rms_norm_eps,
            device_id,
            _arena: arena,
            patch_embed,
            pos_embed_f32,
            ln_pre_weight,
            ln_pre_bias,
            ln_post_weight,
            ln_post_bias,
            blocks,
            adapter_fc1,
            adapter_fc2,
            vision_projection,
            marlin_ws,
            marlin_ws_ints,
            has_sparse_layers,
        }))
    }

    /// Replicates encoded GPU 0 visual embeddings to all `TP >= 2` peer ranks.
    pub fn replicate_to_peers_pinned(
        &self,
        dev0: &DeviceBuffer,
        rank0_stream: &CudaStream,
        peers: &[(i32, &CudaStream)],
    ) -> Result<Vec<DeviceBuffer>> {
        let bytes = dev0.len_bytes;
        let mut host = vec![0u8; bytes];
        let _dev0_guard = CudaDevice::set_current(self.device_id)?;
        dev0.copy_to_host(&mut host, rank0_stream)?;
        rank0_stream.synchronize()?;
        let mut peer_bufs = Vec::with_capacity(peers.len());
        for &(peer_dev, peer_stream) in peers {
            let _peer_guard = CudaDevice::set_current(peer_dev)?;
            let buf = DeviceBuffer::alloc(peer_dev, bytes)?;
            buf.copy_from_host(&host, peer_stream)?;
            peer_bufs.push(buf);
        }
        for &(peer_dev, peer_stream) in peers {
            let _peer_guard = CudaDevice::set_current(peer_dev)?;
            peer_stream.synchronize()?;
        }
        Ok(peer_bufs)
    }

    /// Encodes one or more preprocessed images into `[total_merged_tokens, text_hidden_size]` FP16
    /// embeddings on GPU 0 (already passed through `vision_adapter`, `vision_projection`, and
    /// weightless `perception_emb_norm`).
    pub fn encode_images(
        &self,
        images: &[PreprocessedImage],
        cublas: &CublasHandle,
        stream: &CudaStream,
    ) -> Result<DeviceBuffer> {
        let total_patches: usize = images.iter().map(PreprocessedImage::num_patches).sum();
        let merge_size = self.cfg.spatial_merge_size;
        let merge_sq = merge_size * merge_size;
        let total_merged = total_patches / merge_sq;
        let text_h = self.text_hidden_size;
        if total_merged == 0 {
            return DeviceBuffer::alloc(self.device_id, 2);
        }

        let h = self.cfg.hidden_size;
        let interm = self.cfg.intermediate_size;
        let out_h = self.cfg.out_hidden_size;
        let proj_h = self.cfg.projector_hidden_size;
        let num_heads = self.cfg.num_heads;
        let head_dim = self.cfg.head_dim();
        let patch_dim = self.cfg.patch_input_dim();
        let ln_eps = self.cfg.layer_norm_eps;
        let rope_theta = self.cfg.rope_theta;

        // Build host-side metadata: patches_f16, pos_emb_f16, 2D RoPE [col+1, row+1],
        // global/sparse cu_seqlens, window permutation + inverse, pixel-shuffle order.
        let mut all_patches_f16 = Vec::with_capacity(total_patches * patch_dim);
        let mut all_pos_f16 = Vec::with_capacity(total_patches * h);
        let mut pos_wh = Vec::with_capacity(total_patches * 2);
        let mut global_cu = vec![0i32];
        let mut sparse_cu = vec![0i32];
        let mut window_order = Vec::with_capacity(total_patches);
        let mut shuffle_order = Vec::with_capacity(total_patches);

        let mut patch_offset = 0usize;
        for img in images {
            let [gt, gh, gw] = img.grid_thw;
            if gh % merge_size != 0 || gw % merge_size != 0 {
                return Err(CudaError::with_detail(
                    -10,
                    "vision grid mismatch",
                    format!("grid ({gh}, {gw}) must be divisible by merge_size={merge_size}"),
                ));
            }
            let mut p_f16 = vec![0u16; img.patches_f32.len()];
            f32_to_f16_slice(&img.patches_f32, &mut p_f16);
            all_patches_f16.extend_from_slice(&p_f16);
            let pos_f32 = muse_glimmer_pos_emb_bilinear(
                &self.pos_embed_f32,
                self.cfg.pos_emb_height,
                self.cfg.pos_emb_width,
                h,
                gh,
                gw,
                self.cfg.use_ij_pos_encoding,
            );
            let mut pos_f16 = vec![0u16; pos_f32.len()];
            f32_to_f16_slice(&pos_f32, &mut pos_f16);
            let (local_win, local_sparse_lens) = if self.has_sparse_layers {
                muse_glimmer_sparse_permutation(
                    gh,
                    gw,
                    self.cfg.pos_emb_height,
                    self.cfg.pos_emb_width,
                )
            } else {
                (Vec::new(), Vec::new())
            };
            let local_shuffle = muse_glimmer_pixel_shuffle_order(gh, gw, merge_size);
            for _ in 0..gt {
                all_pos_f16.extend_from_slice(&pos_f16);
                for r in 0..gh {
                    for c in 0..gw {
                        // Muse Glimmer RoPE concatenates [freq_w, freq_h] with 1-indexed coords;
                        // op_vision.cu puts pos_hw[2*p] in the first quarter and pos_hw[2*p+1]
                        // in the second quarter, so pass [col + 1, row + 1].
                        pos_wh.push((c + 1) as i32);
                        pos_wh.push((r + 1) as i32);
                    }
                }
                let n_img = gh * gw;
                global_cu.push(global_cu.last().copied().unwrap_or(0) + n_img as i32);
                if self.has_sparse_layers {
                    for &idx in &local_win {
                        window_order.push(patch_offset as i32 + idx);
                    }
                    for &sl in &local_sparse_lens {
                        sparse_cu.push(sparse_cu.last().copied().unwrap_or(0) + sl);
                    }
                }
                for &idx in &local_shuffle {
                    shuffle_order.push(patch_offset as i32 + idx);
                }
                patch_offset += n_img;
            }
        }

        let (inv_order, perm_pos_wh) = if self.has_sparse_layers {
            let mut inv = vec![0i32; total_patches];
            let mut p_wh = vec![0i32; total_patches * 2];
            for (new_i, &old_i) in window_order.iter().enumerate() {
                inv[old_i as usize] = new_i as i32;
                p_wh[2 * new_i] = pos_wh[2 * old_i as usize];
                p_wh[2 * new_i + 1] = pos_wh[2 * old_i as usize + 1];
            }
            (inv, p_wh)
        } else {
            (Vec::new(), pos_wh)
        };

        // Workspace buffers on GPU 0. Chunk token-wise projections over VISION_LINEAR_CHUNK_ROWS
        // so high-resolution screenshots (up to 4096 merged tokens / 16384 patches) never allocate
        // ~1.3 GiB of simultaneous scratch + MLP + dead permute buffers.
        let chunk_rows = total_patches.clamp(1, VISION_LINEAR_CHUNK_ROWS);
        let merged_chunk_rows = total_merged.clamp(1, VISION_LINEAR_CHUNK_ROWS);
        let max_proj_width = [h, 3 * h, interm, out_h, proj_h, text_h]
            .into_iter()
            .max()
            .unwrap();
        let proj_scratch_bytes =
            projection_scratch_bytes(chunk_rows.max(merged_chunk_rows), max_proj_width)?;
        let fa2_lse_bytes = total_patches * num_heads * std::mem::size_of::<f32>();
        let scratch_bytes = proj_scratch_bytes.max(fa2_lse_bytes).max(64 * 1024);
        let scratch = DeviceBuffer::alloc(self.device_id, scratch_bytes)?;
        let ex = stream.exec(scratch.addr(), scratch.len_bytes);

        let patches_d = DeviceBuffer::alloc(self.device_id, all_patches_f16.len() * 2)?;
        patches_d.copy_from_host(&all_patches_f16, stream)?;
        let pos_d = DeviceBuffer::alloc(self.device_id, all_pos_f16.len() * 2)?;
        pos_d.copy_from_host(&all_pos_f16, stream)?;
        let pos_wh_d = DeviceBuffer::alloc(self.device_id, perm_pos_wh.len() * 4)?;
        pos_wh_d.copy_from_host(&perm_pos_wh, stream)?;
        let global_cu_d = DeviceBuffer::alloc(self.device_id, global_cu.len() * 4)?;
        global_cu_d.copy_from_host(&global_cu, stream)?;
        let sparse_cu_d = if self.has_sparse_layers {
            let b = DeviceBuffer::alloc(self.device_id, sparse_cu.len() * 4)?;
            b.copy_from_host(&sparse_cu, stream)?;
            Some(b)
        } else {
            None
        };
        let win_ord_d = if self.has_sparse_layers {
            let b = DeviceBuffer::alloc(self.device_id, window_order.len() * 4)?;
            b.copy_from_host(&window_order, stream)?;
            Some(b)
        } else {
            None
        };
        let inv_ord_d = if self.has_sparse_layers {
            let b = DeviceBuffer::alloc(self.device_id, inv_order.len() * 4)?;
            b.copy_from_host(&inv_order, stream)?;
            Some(b)
        } else {
            None
        };
        let shuffle_d = DeviceBuffer::alloc(self.device_id, shuffle_order.len() * 4)?;
        shuffle_d.copy_from_host(&shuffle_order, stream)?;

        let hidden_f16_bytes = total_patches * h * 2;
        let hidden_f32_bytes = total_patches * h * 4;
        // Keep the 50-layer ViT-G/14 residual stream in FP32 so deep-layer residual
        // accumulation (layer 49 reaches ~2e5 before ln_post) never overflows FP16.
        let mut hidden_a_f32 = DeviceBuffer::alloc(self.device_id, hidden_f32_bytes)?;
        let norm_buf = DeviceBuffer::alloc(self.device_id, hidden_f16_bytes)?;

        // 1. Patch embed (chunked) + bilinear pos_emb + ln_pre -> FP32 residual stream
        let patch_dim = self.cfg.patch_input_dim();
        for start in (0..total_patches).step_by(chunk_rows) {
            let rows = (total_patches - start).min(chunk_rows);
            self.patch_embed.forward(
                &ex,
                cublas,
                self.marlin_ws.addr(),
                self.marlin_ws_ints,
                patches_d.addr() + (start * patch_dim * 2) as u64,
                norm_buf.addr() + (start * h * 2) as u64,
                rows,
            )?;
        }
        check_rc(
            // SAFETY: norm_buf and pos_d hold [total_patches, h] FP16.
            unsafe {
                ffi::warp34_vision_bias_add_f16(
                    &ex,
                    norm_buf.ptr as *const c_void,
                    std::ptr::null(),
                    pos_d.ptr as *const c_void,
                    norm_buf.ptr,
                    total_patches as i32,
                    h as i32,
                )
            },
            "muse_glimmer vision pos_emb add",
        )?;
        check_rc(
            // SAFETY: ln_pre weights/biases are [h] FP16; norm_buf is [total_patches, h] FP16.
            unsafe {
                ffi::warp34_vision_layernorm_f16(
                    &ex,
                    norm_buf.ptr as *const c_void,
                    self.ln_pre_weight as *const c_void,
                    self.ln_pre_bias as *const c_void,
                    norm_buf.ptr,
                    total_patches as i32,
                    h as i32,
                    ln_eps,
                )
            },
            "muse_glimmer vision ln_pre",
        )?;
        check_rc(
            // SAFETY: norm_buf is [total_patches, h] FP16; hidden_a_f32 is [total_patches, h] FP32.
            unsafe {
                ffi::warp34_vision_scale_bias_add_f16_to_f32(
                    &ex,
                    norm_buf.ptr as *const c_void,
                    std::ptr::null(),
                    std::ptr::null(),
                    hidden_a_f32.ptr as *mut f32,
                    total_patches as i32,
                    h as i32,
                    1.0,
                )
            },
            "muse_glimmer vision init f32 residual",
        )?;
        // patches_d and pos_d are dead after step 1; free before allocating permute/block buffers.
        drop(patches_d);
        drop(pos_d);

        // 2. Permute into sparse window order (once before all blocks), then free hidden_b_f32
        // so it does not stay resident alongside qkv_buf/attn_out/mlp_buf during the 50 blocks.
        if let Some(win_d) = win_ord_d {
            let mut hidden_b_f32 = DeviceBuffer::alloc(self.device_id, hidden_f32_bytes)?;
            check_rc(
                // SAFETY: win_d maps 0..total_patches -> 0..total_patches; hidden_a/b_f32 are [total_patches, h] FP32.
                unsafe {
                    ffi::warp34_vision_permute_rows_f32(
                        &ex,
                        hidden_a_f32.ptr as *const f32,
                        win_d.ptr as *const i32,
                        hidden_b_f32.ptr as *mut f32,
                        total_patches as i32,
                        h as i32,
                    )
                },
                "muse_glimmer vision sparse permute",
            )?;
            std::mem::swap(&mut hidden_a_f32, &mut hidden_b_f32);
            drop(hidden_b_f32);
            drop(win_d);
        }

        let qkv_buf = DeviceBuffer::alloc(self.device_id, total_patches * 3 * h * 2)?;
        let attn_out = DeviceBuffer::alloc(self.device_id, hidden_f16_bytes)?;
        let mlp_buf = DeviceBuffer::alloc(self.device_id, chunk_rows * interm * 2)?;

        let num_global_segs = (global_cu.len() - 1) as i32;
        let num_sparse_segs = sparse_cu.len().saturating_sub(1) as i32;
        let num_blocks = self.blocks.len();

        // 3. Vision Transformer blocks (FP32 residual stream, FP16/W4A16 GEMMs & FA2)
        for (layer_idx, blk) in self.blocks.iter().enumerate() {
            let is_full = self
                .cfg
                .layer_types
                .get(layer_idx)
                .is_none_or(|s| s == "full_attention");
            let (cu_ptr, num_segs) = match (is_full, sparse_cu_d.as_ref()) {
                (false, Some(scu)) => (scu.ptr as *const i32, num_sparse_segs),
                _ => (global_cu_d.ptr as *const i32, num_global_segs),
            };

            // norm1 (FP32 -> FP16) -> chunked qkv -> 2D RoPE + FA2 -> chunked proj + FP32 residual
            check_rc(
                // SAFETY: norm1 weights/biases are [h] FP16; hidden_a_f32 is FP32, norm_buf is FP16.
                unsafe {
                    ffi::warp34_vision_layernorm_f32_to_f16(
                        &ex,
                        hidden_a_f32.ptr as *const f32,
                        blk.norm1_weight as *const c_void,
                        blk.norm1_bias as *const c_void,
                        norm_buf.ptr,
                        total_patches as i32,
                        h as i32,
                        ln_eps,
                    )
                },
                "muse_glimmer vision norm1",
            )?;
            let mut deferred_qkv_bias = std::ptr::null();
            for start in (0..total_patches).step_by(chunk_rows) {
                let rows = (total_patches - start).min(chunk_rows);
                deferred_qkv_bias = forward_bias_maybe_defer(
                    &blk.qkv_proj,
                    &ex,
                    cublas,
                    self.marlin_ws.addr(),
                    self.marlin_ws_ints,
                    norm_buf.addr() + (start * h * 2) as u64,
                    blk.qkv_bias,
                    qkv_buf.addr() + (start * 3 * h * 2) as u64,
                    rows,
                    true,
                )?;
            }
            check_rc(
                // SAFETY: qkv_buf is [total_patches, 3*h] FP16; attn_out is [total_patches, h] FP16; cu_ptr has num_segs+1 entries.
                unsafe {
                    ffi::warp34_vision_qkv_rope_attn_f16(
                        &ex,
                        qkv_buf.ptr,
                        deferred_qkv_bias,
                        pos_wh_d.ptr as *const i32,
                        cu_ptr,
                        attn_out.ptr,
                        total_patches as i32,
                        num_segs,
                        num_heads as i32,
                        head_dim as i32,
                        rope_theta,
                    )
                },
                "muse_glimmer vision attn",
            )?;
            for start in (0..total_patches).step_by(chunk_rows) {
                let rows = (total_patches - start).min(chunk_rows);
                blk.attn_proj.forward(
                    &ex,
                    cublas,
                    self.marlin_ws.addr(),
                    self.marlin_ws_ints,
                    attn_out.addr() + (start * h * 2) as u64,
                    norm_buf.addr() + (start * h * 2) as u64,
                    rows,
                )?;
            }
            check_rc(
                // SAFETY: norm_buf is [total_patches, h] FP16; hidden_a_f32 is [total_patches, h] FP32.
                unsafe {
                    ffi::warp34_vision_scale_bias_add_f16_to_f32(
                        &ex,
                        norm_buf.ptr as *const c_void,
                        blk.attn_proj_bias as *const c_void,
                        hidden_a_f32.ptr as *const f32,
                        hidden_a_f32.ptr as *mut f32,
                        total_patches as i32,
                        h as i32,
                        1.0,
                    )
                },
                "muse_glimmer vision attn residual",
            )?;

            // Chunked token-wise MLP: norm2 (FP32 -> FP16) -> fc1 + exact GELU -> fc2 + FP32 residual
            for start in (0..total_patches).step_by(chunk_rows) {
                let rows = (total_patches - start).min(chunk_rows);
                // SAFETY: start * h + rows * h <= total_patches * h, within hidden_a_f32.
                let h_f32_ptr = unsafe { (hidden_a_f32.ptr as *mut f32).add(start * h) };
                check_rc(
                    // SAFETY: norm2 weights/biases are [h] FP16; h_f32_ptr is [rows, h] FP32, norm_buf is [>=rows, h] FP16.
                    unsafe {
                        ffi::warp34_vision_layernorm_f32_to_f16(
                            &ex,
                            h_f32_ptr as *const f32,
                            blk.norm2_weight as *const c_void,
                            blk.norm2_bias as *const c_void,
                            norm_buf.ptr,
                            rows as i32,
                            h as i32,
                            ln_eps,
                        )
                    },
                    "muse_glimmer vision norm2",
                )?;
                let deferred_fc1_bias = forward_bias_maybe_defer(
                    &blk.mlp_fc1,
                    &ex,
                    cublas,
                    self.marlin_ws.addr(),
                    self.marlin_ws_ints,
                    norm_buf.addr(),
                    blk.mlp_fc1_bias,
                    mlp_buf.addr(),
                    rows,
                    true,
                )?;
                check_rc(
                    // SAFETY: mlp_buf is [>=rows, interm] FP16.
                    unsafe {
                        ffi::warp34_vision_bias_gelu_f16(
                            &ex,
                            mlp_buf.ptr as *const c_void,
                            deferred_fc1_bias,
                            mlp_buf.ptr,
                            rows as i32,
                            interm as i32,
                            0, // exact erf GELU
                        )
                    },
                    "muse_glimmer vision mlp gelu",
                )?;
                // Final block's mlp.fc2 output reaches ~2e5 (> FP16 max 65504) before ln_post.
                // Pre-scale its input by an exact power-of-2 (1/32) and unscale by 32 in the
                // FP32 residual add so the FP16 GEMM never overflows and mantissa bits are preserved.
                let fc2_unscale = if layer_idx + 1 == num_blocks {
                    check_rc(
                        // SAFETY: mlp_buf has >= rows * interm FP16 elements.
                        unsafe {
                            ffi::warp34_vision_scale_f16(
                                &ex,
                                mlp_buf.ptr as *const c_void,
                                mlp_buf.ptr,
                                rows * interm,
                                1.0 / 32.0,
                            )
                        },
                        "muse_glimmer vision final fc2 prescale",
                    )?;
                    32.0f32
                } else {
                    1.0f32
                };
                blk.mlp_fc2.forward(
                    &ex,
                    cublas,
                    self.marlin_ws.addr(),
                    self.marlin_ws_ints,
                    mlp_buf.addr(),
                    norm_buf.addr(),
                    rows,
                )?;
                check_rc(
                    // SAFETY: norm_buf is [>=rows, h] FP16; h_f32_ptr is [rows, h] FP32.
                    unsafe {
                        ffi::warp34_vision_scale_bias_add_f16_to_f32(
                            &ex,
                            norm_buf.ptr as *const c_void,
                            blk.mlp_fc2_bias as *const c_void,
                            h_f32_ptr as *const f32,
                            h_f32_ptr,
                            rows as i32,
                            h as i32,
                            fc2_unscale,
                        )
                    },
                    "muse_glimmer vision mlp residual",
                )?;
            }
        }

        // Release block-loop buffers before inverse permute / adapter / projection.
        drop(qkv_buf);
        drop(attn_out);
        drop(mlp_buf);
        drop(pos_wh_d);
        drop(global_cu_d);
        drop(sparse_cu_d);

        // 4. Inverse permute (FP32) + ln_post (FP32 -> FP16)
        if let Some(inv_d) = inv_ord_d {
            let mut hidden_b_f32 = DeviceBuffer::alloc(self.device_id, hidden_f32_bytes)?;
            check_rc(
                // SAFETY: inv_d maps 0..total_patches -> 0..total_patches; hidden_a/b_f32 are [total_patches, h] FP32.
                unsafe {
                    ffi::warp34_vision_permute_rows_f32(
                        &ex,
                        hidden_a_f32.ptr as *const f32,
                        inv_d.ptr as *const i32,
                        hidden_b_f32.ptr as *mut f32,
                        total_patches as i32,
                        h as i32,
                    )
                },
                "muse_glimmer vision inverse permute",
            )?;
            std::mem::swap(&mut hidden_a_f32, &mut hidden_b_f32);
            drop(hidden_b_f32);
            drop(inv_d);
        }
        check_rc(
            // SAFETY: ln_post weights/biases are [h] FP16; hidden_a_f32 is FP32, norm_buf is FP16.
            unsafe {
                ffi::warp34_vision_layernorm_f32_to_f16(
                    &ex,
                    hidden_a_f32.ptr as *const f32,
                    self.ln_post_weight as *const c_void,
                    self.ln_post_bias as *const c_void,
                    norm_buf.ptr,
                    total_patches as i32,
                    h as i32,
                    ln_eps,
                )
            },
            "muse_glimmer vision ln_post",
        )?;
        drop(hidden_a_f32);

        // 5. Pixel-shuffle 2x2 downsample: [total_patches, h] -> [total_merged, h * merge_sq = out_h]
        let merged_buf = DeviceBuffer::alloc(self.device_id, total_merged * out_h * 2)?;
        check_rc(
            // SAFETY: shuffle_d has total_merged * merge_sq indices into norm_buf; merged_buf is [total_merged, out_h] FP16.
            unsafe {
                ffi::warp34_vision_pixel_shuffle_f16(
                    &ex,
                    norm_buf.ptr as *const c_void,
                    shuffle_d.ptr as *const i32,
                    merged_buf.ptr,
                    total_merged as i32,
                    merge_sq as i32,
                    h as i32,
                )
            },
            "muse_glimmer vision pixel_shuffle",
        )?;
        drop(norm_buf);
        drop(shuffle_d);

        // 6-7. Chunked vision_adapter + vision_projection + weightless perception_emb_norm
        let adapter_a = DeviceBuffer::alloc(self.device_id, merged_chunk_rows * proj_h * 2)?;
        let adapter_b = DeviceBuffer::alloc(self.device_id, merged_chunk_rows * proj_h * 2)?;
        let out_buf = DeviceBuffer::alloc(self.device_id, total_merged * text_h * 2)?;
        for start in (0..total_merged).step_by(merged_chunk_rows) {
            let rows = (total_merged - start).min(merged_chunk_rows);
            self.adapter_fc1.forward(
                &ex,
                cublas,
                self.marlin_ws.addr(),
                self.marlin_ws_ints,
                merged_buf.addr() + (start * out_h * 2) as u64,
                adapter_a.addr(),
                rows,
            )?;
            check_rc(
                // SAFETY: adapter_a is [>=rows, proj_h] FP16.
                unsafe {
                    ffi::warp34_vision_bias_gelu_f16(
                        &ex,
                        adapter_a.ptr as *const c_void,
                        std::ptr::null(),
                        adapter_a.ptr,
                        rows as i32,
                        proj_h as i32,
                        0,
                    )
                },
                "muse_glimmer vision adapter fc1 gelu",
            )?;
            self.adapter_fc2.forward(
                &ex,
                cublas,
                self.marlin_ws.addr(),
                self.marlin_ws_ints,
                adapter_a.addr(),
                adapter_b.addr(),
                rows,
            )?;
            check_rc(
                // SAFETY: adapter_b is [>=rows, proj_h] FP16.
                unsafe {
                    ffi::warp34_vision_bias_gelu_f16(
                        &ex,
                        adapter_b.ptr as *const c_void,
                        std::ptr::null(),
                        adapter_b.ptr,
                        rows as i32,
                        proj_h as i32,
                        0,
                    )
                },
                "muse_glimmer vision adapter fc2 gelu",
            )?;
            let out_chunk_addr = out_buf.addr() + (start * text_h * 2) as u64;
            let out_chunk_ptr = out_chunk_addr as *mut c_void;
            self.vision_projection.forward(
                &ex,
                cublas,
                self.marlin_ws.addr(),
                self.marlin_ws_ints,
                adapter_b.addr(),
                out_chunk_addr,
                rows,
            )?;
            check_rc(
                // SAFETY: out_chunk_ptr is [rows, text_h] FP16 within out_buf.
                unsafe {
                    ffi::warp34_rms_norm_weightless_f16(
                        &ex,
                        out_chunk_ptr as *const c_void,
                        out_chunk_ptr,
                        std::ptr::null(),
                        rows as i32,
                        text_h as i32,
                        self.text_rms_norm_eps,
                    )
                },
                "muse_glimmer perception_emb_norm",
            )?;
        }
        drop(adapter_a);
        drop(adapter_b);
        drop(merged_buf);

        stream.synchronize()?;
        Ok(out_buf)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn muse_glimmer_smart_resize_respects_aspect_and_cap() {
        // 56x56 with factor=28 -> 2x2 merged tokens -> 56x56
        assert_eq!(muse_glimmer_smart_resize(56, 56, 28, 4096), (56, 56));
        // 512x256 with factor=28 -> ~18x9 patches, aspect 2:1
        let (h, w) = muse_glimmer_smart_resize(512, 256, 28, 4096);
        assert_eq!(h % 28, 0);
        assert_eq!(w % 28, 0);
        assert!((h / 28) * (w / 28) <= 4096);
        // Huge image 4000x3000 capped to <= 4096 merged tokens
        let (h, w) = muse_glimmer_smart_resize(4000, 3000, 28, 4096);
        assert_eq!(h % 28, 0);
        assert_eq!(w % 28, 0);
        assert!((h / 28) * (w / 28) <= 4096);
    }

    #[test]
    fn muse_glimmer_sparse_permutation_is_bijection() {
        let (ord, lens) = muse_glimmer_sparse_permutation(40, 36, 32, 32);
        assert_eq!(ord.len(), 40 * 36);
        assert_eq!(lens, vec![32 * 32, 32 * 4, 8 * 32, 8 * 4]);
        let mut seen = vec![false; 40 * 36];
        for &i in &ord {
            assert!(!seen[i as usize]);
            seen[i as usize] = true;
        }
        assert!(seen.into_iter().all(|v| v));
    }

    #[test]
    fn muse_glimmer_pixel_shuffle_order_groups_2x2() {
        let ord = muse_glimmer_pixel_shuffle_order(4, 4, 2);
        assert_eq!(
            ord,
            vec![0, 1, 4, 5, 2, 3, 6, 7, 8, 9, 12, 13, 10, 11, 14, 15]
        );
    }

    #[test]
    fn muse_glimmer_pos_emb_identity_on_native_grid() {
        // On a native 2x2 grid matching pos_emb 2x2, bilinear centers land exactly on integers.
        let table = vec![1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
        let out = muse_glimmer_pos_emb_bilinear(&table, 2, 2, 2, 2, 2, true);
        assert_eq!(out, table);
    }

    #[test]
    fn muse_glimmer_smart_resize_clamps_extreme_aspect_ratio_within_budget() {
        let (h, w) = crate::vision::muse_glimmer_smart_resize(100, 10_000, 28, 16);
        assert_eq!(h % 28, 0);
        assert_eq!(w % 28, 0);
        assert!((h / 28) * (w / 28) <= 16);
    }
}
