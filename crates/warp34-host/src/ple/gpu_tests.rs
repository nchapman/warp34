use super::*;
use crate::cuda::{CudaDevice, CudaStream, DeviceBuffer, f16_to_f32};
use core::ffi::c_void;
use warp34_kernels::ffi::{
    WARP34_ATTN_MASK_CAUSAL, WARP34_KV_FORMAT_FP8_E4M3, WARP34_KV_FORMAT_FP16,
    WARP34_KV_FORMAT_Q8_0, WARP34_KV_FORMAT_TQ4, WARP34_KV_NAMESPACE_TARGET_FULL_ATTN,
    WARP34_KV_TRANSFORM_IDENTITY, WARP34_KV_TRANSFORM_RADEMACHER_WHT256, Warp34AttentionBatch,
    Warp34GdnBatch, Warp34KvLayerLayout, warp34_kv_cache_write_strided,
};

fn dev_from_slice<T: Copy>(src: &[T], stream: &CudaStream) -> DeviceBuffer {
    let buf = DeviceBuffer::alloc(0, core::mem::size_of_val(src)).unwrap();
    buf.copy_from_host(src, stream).unwrap();
    stream.synchronize().unwrap();
    buf
}

fn dev_to_vec<T: Copy + Default>(buf: &DeviceBuffer, len: usize, stream: &CudaStream) -> Vec<T> {
    let mut out = vec![T::default(); len];
    buf.copy_to_host(&mut out, stream).unwrap();
    out
}

#[test]
#[allow(clippy::cognitive_complexity)]
fn test_gpu_hc_ple_qsa_kernels_parity() {
    let _dev = CudaDevice::set_current(0).unwrap();
    let stream = CudaStream::new(0).unwrap();
    let ex = stream.exec(0, 0);

    // 1. Verify HyperConnection (GatedResidual) kernels:
    //    hc_init_streams_f16 -> hc_rmsnorm_f16 -> hc_down_silu_inject_f16 -> hc_mix_streams_f16 -> hc_combine_f16
    let m = 3usize;
    let hc_count = 4usize;
    let hidden = 2560usize;
    let rank_dim = 320usize;
    let eps = 1e-6f32;

    let embed_f32: Vec<f32> = (0..m * hidden)
        .map(|i| (((i * 17 + 5) % 97) as f32 - 48.0) * 0.02)
        .collect();
    let embed_f16: Vec<u16> = embed_f32.iter().map(|&v| f32_to_f16(v)).collect();
    let norm_w_f32: Vec<f32> = (0..hc_count * hidden)
        .map(|i| (((i * 13 + 3) % 53) as f32 - 26.0) * 0.01)
        .collect();
    let norm_w_f16: Vec<u16> = norm_w_f32.iter().map(|&v| f32_to_f16(v)).collect();
    let down_in_f32: Vec<f32> = (0..m * rank_dim)
        .map(|i| (((i * 23 + 7) % 89) as f32 - 44.0) * 0.1)
        .collect();
    let down_in_f16: Vec<u16> = down_in_f32.iter().map(|&v| f32_to_f16(v)).collect();
    let inj_in_f32: Vec<f32> = (0..m * hc_count)
        .map(|i| ((i as f32) - 5.5) * 0.8)
        .collect();
    let inj_in_f16: Vec<u16> = inj_in_f32.iter().map(|&v| f32_to_f16(v)).collect();
    let up_in_f32: Vec<f32> = (0..m * hc_count * hidden)
        .map(|i| (((i * 7 + 11) % 71) as f32 - 35.0) * 0.05)
        .collect();
    let up_in_f16: Vec<u16> = up_in_f32.iter().map(|&v| f32_to_f16(v)).collect();
    let blk_out_f32: Vec<f32> = (0..m * hidden)
        .map(|i| (((i * 19 + 1) % 67) as f32 - 33.0) * 0.03)
        .collect();
    let blk_out_f16: Vec<u16> = blk_out_f32.iter().map(|&v| f32_to_f16(v)).collect();
    let ple_delta_f32: Vec<f32> = (0..m * hc_count * hidden)
        .map(|i| (((i * 31 + 2) % 61) as f32 - 30.0) * 0.01)
        .collect();
    let ple_delta_f16: Vec<u16> = ple_delta_f32.iter().map(|&v| f32_to_f16(v)).collect();

    let d_embed = dev_from_slice(&embed_f16, &stream);
    let d_res = DeviceBuffer::alloc(0, m * hc_count * hidden * 2).unwrap();
    let d_norm_w = dev_from_slice(&norm_w_f16, &stream);
    let d_normed = DeviceBuffer::alloc(0, m * hc_count * hidden * 2).unwrap();
    let d_down_in = dev_from_slice(&down_in_f16, &stream);
    let d_down_out = DeviceBuffer::alloc(0, m * rank_dim * 2).unwrap();
    let d_inj_in = dev_from_slice(&inj_in_f16, &stream);
    let d_inj_w = DeviceBuffer::alloc(0, m * hc_count * 4).unwrap();
    let d_up_in = dev_from_slice(&up_in_f16, &stream);
    let d_mixed = DeviceBuffer::alloc(0, m * hidden * 2).unwrap();
    let d_blk_out = dev_from_slice(&blk_out_f16, &stream);
    let d_ple_delta = dev_from_slice(&ple_delta_f16, &stream);
    let d_res_out = DeviceBuffer::alloc(0, m * hc_count * hidden * 2).unwrap();

    gpu_ops::hc_init_streams_f16(&ex, d_embed.addr(), d_res.addr(), 0, m, hc_count, hidden)
        .unwrap();
    gpu_ops::hc_rmsnorm_f16(
        &ex,
        d_res.addr(),
        d_norm_w.addr(),
        d_normed.addr(),
        0,
        m,
        hc_count,
        hidden,
        eps,
    )
    .unwrap();
    gpu_ops::hc_down_silu_inject_f16(
        &ex,
        d_down_in.addr(),
        d_down_out.addr(),
        d_inj_in.addr(),
        d_inj_w.addr(),
        0,
        m,
        rank_dim,
        hc_count,
    )
    .unwrap();
    gpu_ops::hc_mix_streams_f16(
        &ex,
        d_res.addr(),
        d_up_in.addr(),
        d_mixed.addr(),
        0,
        m,
        hc_count,
        hidden,
    )
    .unwrap();
    gpu_ops::hc_combine_f16(
        &ex,
        d_res.addr(),
        d_blk_out.addr(),
        d_inj_w.addr(),
        d_ple_delta.addr(),
        d_res_out.addr(),
        0,
        m,
        hc_count,
        hidden,
    )
    .unwrap();

    let h_normed: Vec<u16> = dev_to_vec(&d_normed, m * hc_count * hidden, &stream);
    let h_down_out: Vec<u16> = dev_to_vec(&d_down_out, m * rank_dim, &stream);
    let h_inj_w: Vec<f32> = dev_to_vec(&d_inj_w, m * hc_count, &stream);
    let h_mixed: Vec<u16> = dev_to_vec(&d_mixed, m * hidden, &stream);
    let h_res_out: Vec<u16> = dev_to_vec(&d_res_out, m * hc_count * hidden, &stream);

    for tok in 0..m {
        let row_slice = &embed_f16[tok * hidden..(tok + 1) * hidden];
        let mean_sq = row_slice
            .iter()
            .map(|&v| {
                let x = f16_to_f32(v);
                x * x
            })
            .sum::<f32>()
            / (hidden as f32);
        let inv_rms = (mean_sq + eps).powf(-0.5);
        for s in 0..hc_count {
            for d in 0..hidden {
                let idx = (tok * hc_count + s) * hidden + d;
                let r = f16_to_f32(embed_f16[tok * hidden + d]);
                let w = f16_to_f32(norm_w_f16[s * hidden + d]);
                let ref_norm = r * inv_rms * (1.0 + w);
                let got_norm = f16_to_f32(h_normed[idx]);
                assert!(
                    (got_norm - ref_norm).abs() < 2e-3,
                    "hc_rmsnorm mismatch at {idx}"
                );
            }
        }
    }

    for i in 0..m * rank_dim {
        let x = f16_to_f32(down_in_f16[i]) * 0.25;
        let ref_silu = x / (1.0 + (-x).exp());
        let got = f16_to_f32(h_down_out[i]);
        assert!((got - ref_silu).abs() < 2e-3, "down silu mismatch at {i}");
    }
    for i in 0..m * hc_count {
        let x = f16_to_f32(inj_in_f16[i]) * 0.25;
        let ref_inj = 2.0 / (1.0 + (-x).exp());
        assert!((h_inj_w[i] - ref_inj).abs() < 1e-5, "inj mismatch at {i}");
    }
    for tok in 0..m {
        for d in 0..hidden {
            let r = f16_to_f32(embed_f16[tok * hidden + d]);
            let mut acc = 0.0f32;
            for s in 0..hc_count {
                let u = f16_to_f32(up_in_f16[(tok * hc_count + s) * hidden + d]);
                acc += (0.25 / (1.0 + (-u).exp())) * r;
            }
            let got_mix = f16_to_f32(h_mixed[tok * hidden + d]);
            assert!((got_mix - acc).abs() < 2e-3);

            let y = f16_to_f32(blk_out_f16[tok * hidden + d]);
            for s in 0..hc_count {
                let idx = (tok * hc_count + s) * hidden + d;
                let p = f16_to_f32(ple_delta_f16[idx]);
                let ref_comb = r + h_inj_w[tok * hc_count + s] * y + p;
                let got_comb = f16_to_f32(h_res_out[idx]);
                assert!((got_comb - ref_comb).abs() < 3e-3);
            }
        }
    }

    // 2. Verify PLE kernels:
    //    ple_dequant_f8_to_f16, ple_dilated_conv1d_f16 (prefill + continuation step), ple_signed_sqrt_gate_f16
    let f8_bytes: Vec<u8> = (0..m * hidden)
        .map(|i| ((i * 29 + 3) % 120) as u8)
        .collect();
    let scale = 0.00019931793f32;
    let lut = F8E4m3ScaleLut::new(scale);
    let d_f8 = dev_from_slice(&f8_bytes, &stream);
    let d_ple_emb = DeviceBuffer::alloc(0, m * hidden * 2).unwrap();
    gpu_ops::ple_dequant_f8_to_f16(&ex, d_f8.addr(), d_ple_emb.addr(), 0, m, hidden, scale)
        .unwrap();
    let h_ple_emb: Vec<u16> = dev_to_vec(&d_ple_emb, m * hidden, &stream);
    for (i, &b) in f8_bytes.iter().enumerate() {
        assert_eq!(h_ple_emb[i], lut.f16_lut[b as usize]);
    }

    // Verify ple_dequant_lut4_to_f16 (4-bit LUT + FP16 group scales):
    let lut4_heads = 2usize;
    let lut4_head_dim = hidden / lut4_heads; // 32
    let lut4_group_size = 16usize;
    let lut4_groups = lut4_head_dim / lut4_group_size; // 2
    let lut4_packed_bytes = lut4_head_dim / 2; // 16
    let lut4_head_stride = lut4_packed_bytes + lut4_groups * 2; // 20
    let lut16: [f32; PLE_LUT4_CODEBOOK_LEN] = [
        -1.0, -0.8128, -0.6546, -0.5151, -0.3918, -0.2808, -0.1791, -0.0834, 0.0105, 0.1048,
        0.2023, 0.306, 0.4208, 0.5524, 0.714, 0.9487,
    ];
    let mut lut4_raw = vec![0u8; m * lut4_heads * lut4_head_stride];
    for h_idx in 0..m * lut4_heads {
        let base = h_idx * lut4_head_stride;
        for j in 0..lut4_packed_bytes {
            let lo = ((h_idx * 5 + j * 3 + 1) & 0x0F) as u8;
            let hi = ((h_idx * 7 + j * 11 + 2) & 0x0F) as u8;
            lut4_raw[base + j] = lo | (hi << 4);
        }
        for g in 0..lut4_groups {
            let sc_bits = f32_to_f16(((h_idx + g + 1) as f32) * 0.125);
            let sc_le = sc_bits.to_le_bytes();
            lut4_raw[base + lut4_packed_bytes + g * 2] = sc_le[0];
            lut4_raw[base + lut4_packed_bytes + g * 2 + 1] = sc_le[1];
        }
    }
    let d_lut4_raw = dev_from_slice(&lut4_raw, &stream);
    let d_lut16 = dev_from_slice(&lut16, &stream);
    let d_lut4_out = DeviceBuffer::alloc(0, m * hidden * 2).unwrap();
    gpu_ops::ple_dequant_lut4_to_f16(
        &ex,
        d_lut4_raw.addr(),
        d_lut16.addr(),
        d_lut4_out.addr(),
        0,
        m,
        lut4_heads,
        lut4_head_dim,
        lut4_group_size,
    )
    .unwrap();
    let h_lut4_out: Vec<u16> = dev_to_vec(&d_lut4_out, m * hidden, &stream);
    for h_idx in 0..m * lut4_heads {
        for col in 0..lut4_head_dim {
            let j = col >> 1;
            let nib = if (col & 1) == 0 {
                (h_idx * 5 + j * 3 + 1) & 0x0F
            } else {
                (h_idx * 7 + j * 11 + 2) & 0x0F
            };
            let g = col / lut4_group_size;
            let sc = f16_to_f32(f32_to_f16(((h_idx + g + 1) as f32) * 0.125));
            let expected = f32_to_f16(lut16[nib] * sc);
            assert_eq!(h_lut4_out[h_idx * lut4_head_dim + col], expected);
        }
    }

    // Verify PLE signed-sqrt sigmoid gate (including exact 0.0 sign preservation):
    let query_vals: Vec<f32> = (0..m * hc_count * hidden)
        .map(|i| {
            if i % 16 == 0 {
                0.0
            } else {
                (((i * 19 + 5) % 83) as f32 - 41.0) * 0.2
            }
        })
        .collect();
    let query_f16: Vec<u16> = query_vals.iter().map(|&v| f32_to_f16(v)).collect();
    let key_f16: Vec<u16> = (0..m * hc_count * hidden)
        .map(|i| f32_to_f16((((i * 7 + 3) % 59) as f32 - 29.0) * 0.1))
        .collect();
    let val_f16: Vec<u16> = (0..m * hidden)
        .map(|i| f32_to_f16((((i * 13 + 1) % 47) as f32 - 23.0) * 0.15))
        .collect();
    let d_qg = dev_from_slice(&query_f16, &stream);
    let d_kg = dev_from_slice(&key_f16, &stream);
    let d_vg = dev_from_slice(&val_f16, &stream);
    let d_gout = DeviceBuffer::alloc(0, m * hc_count * hidden * 2).unwrap();
    gpu_ops::ple_signed_sqrt_gate_f16(
        &ex,
        d_qg.addr(),
        d_kg.addr(),
        d_vg.addr(),
        d_gout.addr(),
        0,
        m,
        hc_count,
        hidden,
        PLE_SIGNED_SQRT_GATE_EPS,
    )
    .unwrap();
    let h_gout: Vec<u16> = dev_to_vec(&d_gout, m * hc_count * hidden, &stream);
    for tok in 0..m {
        for s in 0..hc_count {
            let mut dot = 0.0f32;
            for d in 0..hidden {
                let idx = (tok * hc_count + s) * hidden + d;
                dot += f16_to_f32(query_f16[idx]) * f16_to_f32(key_f16[idx]);
            }
            dot /= (hidden as f32).sqrt();
            let sgn = if dot > 0.0 {
                1.0
            } else if dot < 0.0 {
                -1.0
            } else {
                0.0
            };
            let logit = sgn * dot.abs().max(PLE_SIGNED_SQRT_GATE_EPS).sqrt();
            let g = 1.0 / (1.0 + (-logit).exp());
            for d in 0..hidden {
                let v = f16_to_f32(val_f16[tok * hidden + d]);
                let idx = (tok * hc_count + s) * hidden + d;
                let ref_out = g * v;
                let got = f16_to_f32(h_gout[idx]);
                assert!((got - ref_out).abs() < 3e-3, "gate mismatch at {idx}");
            }
        }
    }

    // Verify PLE stateful dilated conv1d (kernel=4, dilation=3, span=9):
    // Run 12 tokens in one prefill vs 10 tokens prefill + 2 tokens decode continuation!
    let conv_dim = 64usize;
    let seq_total = 12usize;
    let key_seq_f16: Vec<u16> = (0..seq_total * conv_dim)
        .map(|i| f32_to_f16((((i * 11 + 5) % 43) as f32 - 21.0) * 0.05))
        .collect();
    let conv_w_f16: Vec<u16> = (0..conv_dim * 4)
        .map(|i| f32_to_f16((((i * 7 + 1) % 19) as f32 - 9.0) * 0.1))
        .collect();
    let d_conv_w = dev_from_slice(&conv_w_f16, &stream);

    let d_key_full = dev_from_slice(&key_seq_f16, &stream);
    let d_out_full = DeviceBuffer::alloc(0, seq_total * conv_dim * 2).unwrap();
    let d_state_full = DeviceBuffer::alloc(0, 2 * conv_dim * 9 * 2).unwrap();
    let d_qsl_full = dev_from_slice(&[0i32, seq_total as i32], &stream);
    let d_slot0 = dev_from_slice(&[0i32], &stream);
    let d_has0 = dev_from_slice(&[0u8], &stream);
    let batch_full = Warp34GdnBatch {
        query_start_loc: d_qsl_full.addr() as usize as *const i32,
        state_in_indices: d_slot0.addr() as usize as *const i32,
        state_out_indices: d_slot0.addr() as usize as *const i32,
        spec_state_indices: core::ptr::null(),
        checkpoint_dst_indices: core::ptr::null(),
        checkpoint_token_offsets: core::ptr::null(),
        has_initial_state: d_has0.addr() as usize as *const u8,
        valid_req_mask: core::ptr::null(),
        num_reqs: 1,
        total_tokens: seq_total as i32,
        max_verify_tokens: 0,
        max_checkpoints_per_req: 0,
    };
    gpu_ops::ple_dilated_conv1d_f16(
        &ex,
        d_key_full.addr(),
        d_conv_w.addr(),
        d_state_full.addr(),
        d_out_full.addr(),
        &batch_full,
        conv_dim,
    )
    .unwrap();

    // Now run 10 tokens + 2 tokens continuation using state slot 1:
    let split = 10usize;
    let d_key_p1 = dev_from_slice(&key_seq_f16[..split * conv_dim], &stream);
    let d_out_p1 = DeviceBuffer::alloc(0, split * conv_dim * 2).unwrap();
    let d_qsl_p1 = dev_from_slice(&[0i32, split as i32], &stream);
    let d_slot1 = dev_from_slice(&[1i32], &stream);
    let batch_p1 = Warp34GdnBatch {
        query_start_loc: d_qsl_p1.addr() as usize as *const i32,
        state_in_indices: d_slot1.addr() as usize as *const i32,
        state_out_indices: d_slot1.addr() as usize as *const i32,
        total_tokens: split as i32,
        ..batch_full
    };
    gpu_ops::ple_dilated_conv1d_f16(
        &ex,
        d_key_p1.addr(),
        d_conv_w.addr(),
        d_state_full.addr(),
        d_out_p1.addr(),
        &batch_p1,
        conv_dim,
    )
    .unwrap();

    let rem = seq_total - split;
    let d_key_p2 = dev_from_slice(&key_seq_f16[split * conv_dim..], &stream);
    let d_out_p2 = DeviceBuffer::alloc(0, rem * conv_dim * 2).unwrap();
    let d_qsl_p2 = dev_from_slice(&[0i32, rem as i32], &stream);
    let d_has1 = dev_from_slice(&[1u8], &stream);
    let batch_p2 = Warp34GdnBatch {
        query_start_loc: d_qsl_p2.addr() as usize as *const i32,
        state_in_indices: d_slot1.addr() as usize as *const i32,
        state_out_indices: d_slot1.addr() as usize as *const i32,
        has_initial_state: d_has1.addr() as usize as *const u8,
        total_tokens: rem as i32,
        ..batch_full
    };
    gpu_ops::ple_dilated_conv1d_f16(
        &ex,
        d_key_p2.addr(),
        d_conv_w.addr(),
        d_state_full.addr(),
        d_out_p2.addr(),
        &batch_p2,
        conv_dim,
    )
    .unwrap();

    let h_out_full: Vec<u16> = dev_to_vec(&d_out_full, seq_total * conv_dim, &stream);
    let mut h_out_split: Vec<u16> = dev_to_vec(&d_out_p1, split * conv_dim, &stream);
    h_out_split.extend(dev_to_vec::<u16>(&d_out_p2, rem * conv_dim, &stream));
    assert_eq!(h_out_full, h_out_split);

    // Also verify `ple_dilated_conv1d_f16` checkpoint capture (`checkpoint_token_offsets = [6]`)
    // and speculative verification (`max_verify_tokens = 4`, `spec_state_indices = [2, 3, 4, 5]`)
    // followed by rollback to `spec_state_indices[1]` (accepting 2 of 4 tokens):
    let d_state_spec = DeviceBuffer::alloc(0, 7 * conv_dim * 9 * 2).unwrap();
    let d_chk_dst = dev_from_slice(&[6i32], &stream);
    let d_chk_off = dev_from_slice(&[6i32], &stream);
    let d_qsl_6 = dev_from_slice(&[0i32, 6], &stream);
    let d_out_6 = DeviceBuffer::alloc(0, 6 * conv_dim * 2).unwrap();
    let batch_chk = Warp34GdnBatch {
        query_start_loc: d_qsl_6.addr() as usize as *const i32,
        state_in_indices: d_slot1.addr() as usize as *const i32,
        state_out_indices: d_slot1.addr() as usize as *const i32,
        checkpoint_dst_indices: d_chk_dst.addr() as usize as *const i32,
        checkpoint_token_offsets: d_chk_off.addr() as usize as *const i32,
        total_tokens: 6,
        max_checkpoints_per_req: 1,
        ..batch_full
    };
    gpu_ops::ple_dilated_conv1d_f16(
        &ex,
        d_key_full.addr(),
        d_conv_w.addr(),
        d_state_spec.addr(),
        d_out_6.addr(),
        &batch_chk,
        conv_dim,
    )
    .unwrap();
    // Speculative verify of 4 tokens starting from checkpoint slot 6:
    let d_spec_slots = dev_from_slice(&[2i32, 3, 4, 5], &stream);
    let d_qsl_4 = dev_from_slice(&[0i32, 4], &stream);
    let d_out_spec4 = DeviceBuffer::alloc(0, 4 * conv_dim * 2).unwrap();
    let batch_spec = Warp34GdnBatch {
        query_start_loc: d_qsl_4.addr() as usize as *const i32,
        state_in_indices: d_chk_dst.addr() as usize as *const i32,
        state_out_indices: d_chk_dst.addr() as usize as *const i32,
        spec_state_indices: d_spec_slots.addr() as usize as *const i32,
        has_initial_state: d_has1.addr() as usize as *const u8,
        total_tokens: 4,
        max_verify_tokens: 4,
        ..batch_full
    };
    gpu_ops::ple_dilated_conv1d_f16(
        &ex,
        d_key_full.addr() + (6 * conv_dim * 2) as u64,
        d_conv_w.addr(),
        d_state_spec.addr(),
        d_out_spec4.addr(),
        &batch_spec,
        conv_dim,
    )
    .unwrap();
    // Accept 2 of 4 tokens -> resume from `spec_state_indices[1] == slot 3` for the remaining 4 tokens (`8..12`):
    let d_slot3 = dev_from_slice(&[3i32], &stream);
    let d_out_tail4 = DeviceBuffer::alloc(0, 4 * conv_dim * 2).unwrap();
    let batch_tail = Warp34GdnBatch {
        query_start_loc: d_qsl_4.addr() as usize as *const i32,
        state_in_indices: d_slot3.addr() as usize as *const i32,
        state_out_indices: d_slot3.addr() as usize as *const i32,
        has_initial_state: d_has1.addr() as usize as *const u8,
        total_tokens: 4,
        ..batch_full
    };
    gpu_ops::ple_dilated_conv1d_f16(
        &ex,
        d_key_full.addr() + (8 * conv_dim * 2) as u64,
        d_conv_w.addr(),
        d_state_spec.addr(),
        d_out_tail4.addr(),
        &batch_tail,
        conv_dim,
    )
    .unwrap();
    let mut h_out_spec_resumed: Vec<u16> = dev_to_vec(&d_out_6, 6 * conv_dim, &stream);
    let h_spec4: Vec<u16> = dev_to_vec(&d_out_spec4, 4 * conv_dim, &stream);
    h_out_spec_resumed.extend_from_slice(&h_spec4[..2 * conv_dim]);
    h_out_spec_resumed.extend(dev_to_vec::<u16>(&d_out_tail4, 4 * conv_dim, &stream));
    assert_eq!(h_out_spec_resumed, h_out_full);

    // 3. Verify QSA Indexer + Block Selector + Sparse Paged GQA kernels:
    let qsa_tokens = 2usize;
    let q_heads = 12usize;
    let kv_heads = 1usize;
    let head_dim = 256usize;
    let block_size = 16usize;
    let num_pages = 4usize;
    let select_k = 64usize;

    let d_k_cache = dev_from_slice(
        &vec![f32_to_f16(0.1); num_pages * kv_heads * block_size * head_dim],
        &stream,
    );
    let d_v_cache = dev_from_slice(
        &vec![f32_to_f16(0.25); num_pages * kv_heads * block_size * head_dim],
        &stream,
    );
    let kv_layout = Warp34KvLayerLayout {
        k_base: d_k_cache.addr(),
        v_base: d_v_cache.addr(),
        k_page_stride_bytes: (kv_heads * block_size * head_dim * 2) as u64,
        k_head_stride_bytes: (block_size * head_dim * 2) as u64,
        k_token_stride_bytes: (head_dim * 2) as u64,
        v_page_stride_bytes: (kv_heads * block_size * head_dim * 2) as u64,
        v_head_stride_bytes: (block_size * head_dim * 2) as u64,
        v_token_stride_bytes: (head_dim * 2) as u64,
        namespace_id: WARP34_KV_NAMESPACE_TARGET_FULL_ATTN,
        layer_id: 3,
        local_kv_heads: kv_heads as i32,
        head_dim: head_dim as i32,
        block_size: block_size as i32,
        k_format: WARP34_KV_FORMAT_FP16,
        v_format: WARP34_KV_FORMAT_FP16,
        k_transform: WARP34_KV_TRANSFORM_IDENTITY,
        v_transform: WARP34_KV_TRANSFORM_IDENTITY,
        reserved: 0,
    };

    let d_qk_idx_in = dev_from_slice(&vec![f32_to_f16(0.1); qsa_tokens * 5 * 128], &stream);
    let d_q_idx = dev_from_slice(&vec![f32_to_f16(0.1); qsa_tokens * 4 * 128], &stream);
    let d_k_idx = dev_from_slice(&vec![f32_to_f16(0.1); qsa_tokens * 128], &stream);
    let d_idx_norm_w = dev_from_slice(&vec![f32_to_f16(0.0); 128], &stream);
    let d_pos_ids = dev_from_slice(&[20i32, 21, 20, 21, 20, 21], &stream);
    gpu_ops::qsa_indexer_norm_rope_f16(
        &ex,
        d_qk_idx_in.addr(),
        d_idx_norm_w.addr(),
        d_idx_norm_w.addr(),
        d_pos_ids.addr(),
        d_q_idx.addr(),
        d_k_idx.addr(),
        0,
        qsa_tokens,
        4,
        1,
        128,
        64,
        10_000_000.0,
        1e-6,
        11,
        11,
        qsa_tokens,
    )
    .unwrap();

    let d_raw_k = dev_from_slice(&vec![f32_to_f16(0.1); num_pages * 16 * (128 + 8)], &stream);
    let d_comp_k = dev_from_slice(&vec![f32_to_f16(0.1); num_pages * 4 * 128], &stream);
    let d_qsl_attn = dev_from_slice(&[0, qsa_tokens as i32], &stream);
    let d_ctx_before = dev_from_slice(&[20], &stream);
    let d_seq_after = dev_from_slice(&[22], &stream);
    let d_blk_tbl = dev_from_slice(&[2, 1, -1, -1], &stream);
    let d_slot_map = dev_from_slice(&[16 + 4, 16 + 5], &stream);
    gpu_ops::qsa_indexer_cache_update_f16(
        &ex,
        d_k_idx.addr(),
        d_raw_k.addr(),
        d_comp_k.addr(),
        d_idx_norm_w.addr(),
        d_pos_ids.addr(),
        d_slot_map.addr(),
        0,
        qsa_tokens,
        128,
        64,
        10_000_000.0,
        1e-6,
        11,
        11,
        qsa_tokens,
    )
    .unwrap();
    let attn_batch = Warp34AttentionBatch {
        query_start_loc: d_qsl_attn.addr() as usize as *const i32,
        context_lens_before: d_ctx_before.addr() as usize as *const i32,
        seq_lens_after: d_seq_after.addr() as usize as *const i32,
        block_tables: d_blk_tbl.addr() as usize as *const i32,
        write_slot_mapping: d_slot_map.addr() as usize as *const i32,
        valid_token_mask: core::ptr::null(),
        valid_req_mask: core::ptr::null(),
        num_reqs: 1,
        total_tokens: qsa_tokens as i32,
        max_blocks_per_req: 4,
        max_q_len: qsa_tokens as i32,
        max_seq_len: 22,
        mask_mode: WARP34_ATTN_MASK_CAUSAL,
        sliding_window: -1,
        sm_scale: (head_dim as f32).powf(-0.5),
        reserved: 0,
    };

    let d_sel_phys = DeviceBuffer::alloc(0, qsa_tokens * select_k * 4).unwrap();
    let d_sel_log = DeviceBuffer::alloc(0, qsa_tokens * select_k * 4).unwrap();
    let d_num_sel = DeviceBuffer::alloc(0, qsa_tokens * 4).unwrap();
    let d_seq_pos = DeviceBuffer::alloc(0, qsa_tokens * 4).unwrap();

    gpu_ops::qsa_select_blocks_f16(
        &ex,
        d_q_idx.addr(),
        d_comp_k.addr(),
        &attn_batch,
        d_sel_phys.addr(),
        d_sel_log.addr(),
        d_num_sel.addr(),
        d_seq_pos.addr(),
        4,
        128,
        block_size,
        select_k,
        8,
        16,
    )
    .unwrap();

    let h_num_sel: Vec<i32> = dev_to_vec(&d_num_sel, qsa_tokens, &stream);
    let h_seq_pos: Vec<i32> = dev_to_vec(&d_seq_pos, qsa_tokens, &stream);
    let h_sel_phys: Vec<i32> = dev_to_vec(&d_sel_phys, qsa_tokens * select_k, &stream);
    assert_eq!(h_num_sel, vec![6, 6]);
    assert_eq!(h_seq_pos, vec![20, 21]);
    assert_eq!(&h_sel_phys[0..6], &[8, 9, 10, 11, 4, 5]);

    let d_q_main = dev_from_slice(
        &vec![f32_to_f16(0.1); qsa_tokens * q_heads * head_dim],
        &stream,
    );
    let d_gate = dev_from_slice(
        &vec![f32_to_f16(0.0); qsa_tokens * q_heads * head_dim],
        &stream,
    );
    let d_attn_out = DeviceBuffer::alloc(0, qsa_tokens * q_heads * head_dim * 2).unwrap();

    gpu_ops::qsa_sparse_paged_attn_f16(
        &ex,
        d_q_main.addr(),
        d_gate.addr(),
        &kv_layout,
        d_sel_phys.addr(),
        d_sel_log.addr(),
        d_num_sel.addr(),
        d_seq_pos.addr(),
        0,
        d_attn_out.addr(),
        qsa_tokens,
        q_heads,
        select_k,
        attn_batch.sm_scale,
    )
    .unwrap();

    let h_attn_out: Vec<u16> = dev_to_vec(&d_attn_out, qsa_tokens * q_heads * head_dim, &stream);
    // Since V = 0.25 everywhere and sigmoid(0.0) = 0.5, gated attention output must equal 0.125!
    for &v in &h_attn_out {
        let vf = f16_to_f32(v);
        assert!((vf - 0.125).abs() < 1e-3, "expected 0.125, got {vf}");
    }

    // Verify hc_count = 2 scaling (1.0 / hc_count = 0.5, matching vLLM test_hc_ops.py)
    let d_hc2_down_in = dev_from_slice(&[f32_to_f16(2.0); 4], &stream);
    let d_hc2_down_out = DeviceBuffer::alloc(0, 4 * 2).unwrap();
    let d_hc2_inj_in = dev_from_slice(&[f32_to_f16(0.0); 2], &stream);
    let d_hc2_inj_out = DeviceBuffer::alloc(0, 2 * 4).unwrap();
    gpu_ops::hc_down_silu_inject_f16(
        &ex,
        d_hc2_down_in.addr(),
        d_hc2_down_out.addr(),
        d_hc2_inj_in.addr(),
        d_hc2_inj_out.addr(),
        0,
        1,
        4,
        2,
    )
    .unwrap();
    let h_hc2_down: Vec<u16> = dev_to_vec(&d_hc2_down_out, 4, &stream);
    // down = 2.0, hc_count = 2 -> x = 2.0 / 2 = 1.0 -> SiLU(1.0) = 1.0 / (1 + e^-1) = 0.7310586
    let expected_silu1 = 1.0f32 / (1.0f32 + (-1.0f32).exp());
    assert!(
        (f16_to_f32(h_hc2_down[0]) - expected_silu1).abs() < 2e-3,
        "expected SiLU(2.0 / 2) = {expected_silu1}, got {}",
        f16_to_f32(h_hc2_down[0])
    );

    // 4. Non-uniform QSA top-k 4-token group selection (12 completed groups + 1 incomplete tail group
    //    -> select_k = 5: 4 highest-scoring completed groups + tail group)
    //    + sparse paged GQA across FP16, Q8_0 (272 B/row), and TQ4 (132 B/row + Rademacher WHT256)
    //    against an exact CPU softmax + sigmoid-gate reference.
    let nu_pages = 4usize;
    let nu_seq_len = 50usize; // 12 completed 4-token groups (0..11, tokens 0..48) + tail group 12 (tokens 48..50)
    let nu_select_k = 5usize; // must pick 4 highest-scoring completed groups (4..7) + tail group 12
    let nu_q_heads = 2usize;
    // Logical blocks [0, 1, 2, 3] -> physical pages [3, 1, 0, 2]
    let nu_blk_tbl = [3i32, 1, 0, 2];
    // Set compressed K so logical groups 4..7 (phys page 1, phys groups 4..7) have positive dot product
    // with q_idx (+0.75), while all other completed groups have negative dot products (-0.5).
    let mut h_nu_comp_k = vec![f32_to_f16(-0.5); nu_pages * 4 * 128];
    for sub in 0..4 {
        for d in 0..128 {
            h_nu_comp_k[(4 + sub) * 128 + d] = f32_to_f16(0.75);
        }
    }
    let d_nu_comp_k = dev_from_slice(&h_nu_comp_k, &stream);
    let d_nu_q_idx = dev_from_slice(&vec![f32_to_f16(0.5); 4 * 128], &stream);
    let d_nu_qsl = dev_from_slice(&[0i32, 1], &stream);
    let d_nu_ctx_before = dev_from_slice(&[(nu_seq_len - 1) as i32], &stream);
    let d_nu_seq_after = dev_from_slice(&[nu_seq_len as i32], &stream);
    let d_nu_blk_tbl = dev_from_slice(&nu_blk_tbl, &stream);
    let d_nu_slot_map = dev_from_slice(&[2i32 * 16 + 1], &stream);
    let nu_attn_batch = Warp34AttentionBatch {
        query_start_loc: d_nu_qsl.addr() as usize as *const i32,
        context_lens_before: d_nu_ctx_before.addr() as usize as *const i32,
        seq_lens_after: d_nu_seq_after.addr() as usize as *const i32,
        block_tables: d_nu_blk_tbl.addr() as usize as *const i32,
        write_slot_mapping: d_nu_slot_map.addr() as usize as *const i32,
        valid_token_mask: core::ptr::null(),
        valid_req_mask: core::ptr::null(),
        num_reqs: 1,
        total_tokens: 1,
        max_blocks_per_req: 4,
        max_q_len: 1,
        max_seq_len: nu_seq_len as i32,
        mask_mode: WARP34_ATTN_MASK_CAUSAL,
        sliding_window: -1,
        sm_scale: (head_dim as f32).powf(-0.5),
        reserved: 0,
    };
    let d_nu_sel_phys = DeviceBuffer::alloc(0, nu_select_k * 4).unwrap();
    let d_nu_sel_log = DeviceBuffer::alloc(0, nu_select_k * 4).unwrap();
    let d_nu_num_sel = DeviceBuffer::alloc(0, 4).unwrap();
    let d_nu_seq_pos = DeviceBuffer::alloc(0, 4).unwrap();
    gpu_ops::qsa_select_blocks_f16(
        &ex,
        d_nu_q_idx.addr(),
        d_nu_comp_k.addr(),
        &nu_attn_batch,
        d_nu_sel_phys.addr(),
        d_nu_sel_log.addr(),
        d_nu_num_sel.addr(),
        d_nu_seq_pos.addr(),
        4,
        128,
        block_size,
        nu_select_k,
        0,
        0,
    )
    .unwrap();
    let h_nu_num_sel: Vec<i32> = dev_to_vec(&d_nu_num_sel, 1, &stream);
    let h_nu_sel_log: Vec<i32> = dev_to_vec(&d_nu_sel_log, nu_select_k, &stream);
    let h_nu_sel_phys: Vec<i32> = dev_to_vec(&d_nu_sel_phys, nu_select_k, &stream);
    assert_eq!(h_nu_num_sel, vec![5]);
    // Must select logical groups 4..7 (phys groups 4..7 on phys page 1) and tail group 12 (phys group 8 on phys page 2)
    assert_eq!(h_nu_sel_log, vec![4, 5, 6, 7, 12]);
    assert_eq!(h_nu_sel_phys, vec![4, 5, 6, 7, 8]);

    // Populate all 50 tokens across the 4 pages with deterministic non-uniform K and V via warp34_kv_cache_write_strided
    // for FP16, Q8_0 (272 B/row), and TQ4 (132 B/row + Rademacher WHT256).
    let h_nu_k: Vec<u16> = (0..nu_seq_len * head_dim)
        .map(|i| f32_to_f16((((i * 17 + 3) % 53) as f32 - 26.0) * 0.03))
        .collect();
    let h_nu_v: Vec<u16> = (0..nu_seq_len * head_dim)
        .map(|i| f32_to_f16((((i * 23 + 7) % 47) as f32 - 23.0) * 0.04))
        .collect();
    let h_nu_q: Vec<u16> = (0..nu_q_heads * head_dim)
        .map(|i| f32_to_f16((((i * 13 + 11) % 37) as f32 - 18.0) * 0.05))
        .collect();
    let h_nu_gate: Vec<u16> = (0..nu_q_heads * head_dim)
        .map(|i| f32_to_f16((((i * 19 + 5) % 29) as f32 - 14.0) * 0.08))
        .collect();
    let write_slots: Vec<i32> = (0..nu_seq_len)
        .map(|t| {
            let log_blk = t / block_size;
            let off = t % block_size;
            nu_blk_tbl[log_blk] * (block_size as i32) + (off as i32)
        })
        .collect();
    let d_nu_k_in = dev_from_slice(&h_nu_k, &stream);
    let d_nu_v_in = dev_from_slice(&h_nu_v, &stream);
    let d_nu_q = dev_from_slice(&h_nu_q, &stream);
    let d_nu_gate = dev_from_slice(&h_nu_gate, &stream);
    let d_write_slots = dev_from_slice(&write_slots, &stream);
    let d_write_qsl = dev_from_slice(&[0i32, nu_seq_len as i32], &stream);
    let d_write_ctx0 = dev_from_slice(&[0i32], &stream);
    let write_batch = Warp34AttentionBatch {
        query_start_loc: d_write_qsl.addr() as usize as *const i32,
        context_lens_before: d_write_ctx0.addr() as usize as *const i32,
        seq_lens_after: d_nu_seq_after.addr() as usize as *const i32,
        block_tables: d_nu_blk_tbl.addr() as usize as *const i32,
        write_slot_mapping: d_write_slots.addr() as usize as *const i32,
        max_q_len: nu_seq_len as i32,
        total_tokens: nu_seq_len as i32,
        ..nu_attn_batch
    };

    // Exact CPU reference over the selected logical blocks [1 (tokens 16..32), 3 (tokens 48..50)]:
    let selected_tokens: Vec<usize> = (16..32).chain(48..50).collect();
    let mut cpu_ref = vec![0.0f32; nu_q_heads * head_dim];
    for qh in 0..nu_q_heads {
        let mut logits = Vec::with_capacity(selected_tokens.len());
        for &t in &selected_tokens {
            let mut dot = 0.0f32;
            for d in 0..head_dim {
                dot += f16_to_f32(h_nu_q[qh * head_dim + d]) * f16_to_f32(h_nu_k[t * head_dim + d]);
            }
            logits.push(dot * nu_attn_batch.sm_scale);
        }
        let max_l = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let exp_l: Vec<f32> = logits.iter().map(|&l| (l - max_l).exp()).collect();
        let sum_e: f32 = exp_l.iter().sum();
        for d in 0..head_dim {
            let mut acc = 0.0f32;
            for (idx, &t) in selected_tokens.iter().enumerate() {
                acc += (exp_l[idx] / sum_e) * f16_to_f32(h_nu_v[t * head_dim + d]);
            }
            let g = f16_to_f32(h_nu_gate[qh * head_dim + d]);
            let sig = 1.0f32 / (1.0f32 + (-g).exp());
            cpu_ref[qh * head_dim + d] = acc * sig;
        }
    }

    let mut qsa_kv_cases = vec![
        (
            WARP34_KV_FORMAT_FP16,
            WARP34_KV_TRANSFORM_IDENTITY,
            head_dim * 2,
            1.5e-3f32,
            5.0e-4f32,
        ),
        (
            WARP34_KV_FORMAT_Q8_0,
            WARP34_KV_TRANSFORM_IDENTITY,
            272usize,
            4.0e-3f32,
            1.5e-3f32,
        ),
        // Per-128 post-WHT sub-block RMS normalization (`op_kv_cache.cu`) yields
        // measured `rmse = 0.00653..0.00684` and single-element `max_err = 0.02587`
        // on the modulo-53 sawtooth fixture.
        (
            WARP34_KV_FORMAT_TQ4,
            WARP34_KV_TRANSFORM_RADEMACHER_WHT256,
            132usize,
            2.6e-2f32,
            7.0e-3f32,
        ),
    ];
    if CudaDevice::set_current(0)
        .unwrap()
        .props()
        .unwrap()
        .supports_fp8_kv()
    {
        qsa_kv_cases.push((
            WARP34_KV_FORMAT_FP8_E4M3,
            WARP34_KV_TRANSFORM_IDENTITY,
            264usize,
            2.0e-2f32,
            6.0e-3f32,
        ));
    }
    for (fmt, xform, row_bytes, tol, rmse_tol) in qsa_kv_cases {
        let d_kc = DeviceBuffer::alloc(0, nu_pages * block_size * row_bytes).unwrap();
        let d_vc = DeviceBuffer::alloc(0, nu_pages * block_size * row_bytes).unwrap();
        let layout = Warp34KvLayerLayout {
            k_base: d_kc.addr(),
            v_base: d_vc.addr(),
            k_page_stride_bytes: (block_size * row_bytes) as u64,
            k_head_stride_bytes: (block_size * row_bytes) as u64,
            k_token_stride_bytes: row_bytes as u64,
            v_page_stride_bytes: (block_size * row_bytes) as u64,
            v_head_stride_bytes: (block_size * row_bytes) as u64,
            v_token_stride_bytes: row_bytes as u64,
            namespace_id: WARP34_KV_NAMESPACE_TARGET_FULL_ATTN,
            layer_id: 3,
            local_kv_heads: 1,
            head_dim: head_dim as i32,
            block_size: block_size as i32,
            k_format: fmt,
            v_format: fmt,
            k_transform: xform,
            v_transform: xform,
            reserved: 0,
        };
        // SAFETY: `d_kc`, `d_vc`, `d_nu_k_in`, `d_nu_v_in`, and `write_batch` buffers are live
        // and sized for `nu_pages * block_size` rows of `row_bytes` bytes.
        unsafe {
            assert_eq!(
                warp34_kv_cache_write_strided(
                    &ex,
                    &layout,
                    &write_batch,
                    d_nu_k_in.addr() as *const c_void,
                    d_nu_v_in.addr() as *const c_void,
                    head_dim as i32,
                    head_dim as i32,
                ),
                0
            );
        }
        let d_nu_out = DeviceBuffer::alloc(0, nu_q_heads * head_dim * 2).unwrap();
        gpu_ops::qsa_sparse_paged_attn_f16(
            &ex,
            d_nu_q.addr(),
            d_nu_gate.addr(),
            &layout,
            d_nu_sel_phys.addr(),
            d_nu_sel_log.addr(),
            d_nu_num_sel.addr(),
            d_nu_seq_pos.addr(),
            0,
            d_nu_out.addr(),
            1,
            nu_q_heads,
            nu_select_k,
            nu_attn_batch.sm_scale,
        )
        .unwrap();
        let h_nu_out: Vec<u16> = dev_to_vec(&d_nu_out, nu_q_heads * head_dim, &stream);
        let max_err = h_nu_out
            .iter()
            .zip(cpu_ref.iter())
            .map(|(&got, &exp)| (f16_to_f32(got) - exp).abs())
            .fold(0.0f32, f32::max);
        let rmse = (h_nu_out
            .iter()
            .zip(cpu_ref.iter())
            .map(|(&got, &exp)| {
                let d = f16_to_f32(got) - exp;
                d * d
            })
            .sum::<f32>()
            / (h_nu_out.len() as f32))
            .sqrt();
        assert!(
            max_err < tol && rmse < rmse_tol,
            "QSA sparse paged attn format={fmt} max_err={max_err} (tol={tol}) rmse={rmse} (rmse_tol={rmse_tol})"
        );
    }

    // 5. Verify QSA Indexer 4:1 raw-key pooling -> GemmaRMSNorm(k_norm_weight) -> mRoPE(first_pos)
    //    order on non-uniform 4-token inputs (ensuring pool-then-norm-rope is tested and distinct
    //    from norm-rope-then-pool), plus hc_count = 6 (> 4, up to MAX_HC = 8) on hc_mix, hc_combine,
    //    and ple_signed_sqrt_gate.
    let g_tokens = 4usize;
    let g_qk_in: Vec<u16> = (0..g_tokens * 5 * 128)
        .map(|i| {
            let tok = i / (5 * 128);
            let d = i % 128;
            let scale = match tok {
                0 => 0.2f32,
                1 => 1.5f32,
                2 => -0.8f32,
                _ => 2.1f32,
            };
            f32_to_f16((((d * 11 + tok * 29 + 3) % 41) as f32 - 20.0) * 0.05 * scale)
        })
        .collect();
    let g_k_norm_w: Vec<u16> = (0..128)
        .map(|d| f32_to_f16((((d * 7 + 5) % 23) as f32 - 11.0) * 0.04))
        .collect();
    let g_pos = [
        100i32, 101, 102, 103, 100, 101, 102, 103, 100, 101, 102, 103,
    ];
    let g_slots = [8i32, 9, 10, 11]; // sub_block = 2 (slots 8..12)
    let d_g_qk = dev_from_slice(&g_qk_in, &stream);
    let d_g_knw = dev_from_slice(&g_k_norm_w, &stream);
    let d_g_pos = dev_from_slice(&g_pos, &stream);
    let d_g_slots = dev_from_slice(&g_slots, &stream);
    let d_g_q_out = DeviceBuffer::alloc(0, g_tokens * 4 * 128 * 2).unwrap();
    let d_g_k_out = DeviceBuffer::alloc(0, g_tokens * 128 * 2).unwrap();
    let d_g_raw_k = DeviceBuffer::alloc(0, 16 * 128 * 2).unwrap();
    let d_g_comp_k = DeviceBuffer::alloc(0, 4 * 128 * 2).unwrap();
    gpu_ops::qsa_indexer_norm_rope_f16(
        &ex,
        d_g_qk.addr(),
        d_g_knw.addr(),
        d_g_knw.addr(),
        d_g_pos.addr(),
        d_g_q_out.addr(),
        d_g_k_out.addr(),
        0,
        g_tokens,
        4,
        1,
        128,
        64,
        10_000_000.0,
        1e-6,
        11,
        11,
        g_tokens,
    )
    .unwrap();
    gpu_ops::qsa_indexer_cache_update_f16(
        &ex,
        d_g_k_out.addr(),
        d_g_raw_k.addr(),
        d_g_comp_k.addr(),
        d_g_knw.addr(),
        d_g_pos.addr(),
        d_g_slots.addr(),
        0,
        g_tokens,
        128,
        64,
        10_000_000.0,
        1e-6,
        11,
        11,
        g_tokens,
    )
    .unwrap();
    let h_g_comp_k: Vec<u16> = dev_to_vec(&d_g_comp_k, 4 * 128, &stream);
    let got_sub2 = &h_g_comp_k[2 * 128..3 * 128];

    // CPU reference for pool(4 raw keys) -> GemmaRMSNorm -> mRoPE(first_pos = 100):
    let mut pooled_raw = [0.0f32; 128];
    for d in 0..128 {
        let mut s = 0.0f32;
        for tok in 0..4 {
            s += f16_to_f32(g_qk_in[(tok * 5 + 4) * 128 + d]);
        }
        pooled_raw[d] = f16_to_f32(f32_to_f16(0.25f32 * s));
    }
    let sum_sq: f32 = pooled_raw.iter().map(|&x| x * x).sum();
    let inv_rms = (sum_sq / 128.0f32 + 1e-6f32).powf(-0.5);
    let mut normed_pooled = [0.0f32; 128];
    for d in 0..128 {
        normed_pooled[d] = f16_to_f32(f32_to_f16(
            pooled_raw[d] * inv_rms * (1.0f32 + f16_to_f32(g_k_norm_w[d])),
        ));
    }
    let mut ref_comp_k = normed_pooled;
    for i in 0..32 {
        let inv_freq = 1.0f32 / 10_000_000.0f32.powf((2 * i) as f32 / 64.0f32);
        let angle = 100.0f32 * inv_freq; // first_pos = 100
        let sin_a = f16_to_f32(f32_to_f16(angle.sin()));
        let cos_a = f16_to_f32(f32_to_f16(angle.cos()));
        let x1 = normed_pooled[i];
        let x2 = normed_pooled[i + 32];
        ref_comp_k[i] = x1 * cos_a - x2 * sin_a;
        ref_comp_k[i + 32] = x2 * cos_a + x1 * sin_a;
    }
    for d in 0..128 {
        let diff = (f16_to_f32(got_sub2[d]) - ref_comp_k[d]).abs();
        assert!(
            diff < 2e-3,
            "comp_k pool->norm->rope mismatch at d={d}: got={} ref={}",
            f16_to_f32(got_sub2[d]),
            ref_comp_k[d]
        );
    }

    // Also verify cross-step 4-token QSA sub-block pooling via the cached `0x51534130` mRoPE
    // metadata marker: write token 0 (`slot = 8`, `pos = 100`) in step 1, then tokens 1..=3
    // (`slots = [9, 10, 11]`, `pos = [101, 102, 103]`) in step 2, and assert bit-for-bit equality
    // with the single-launch `got_sub2`!
    let d_g_raw_k_split = DeviceBuffer::alloc(0, 16 * (128 + 8) * 2).unwrap();
    let d_g_comp_k_split = DeviceBuffer::alloc(0, 4 * 128 * 2).unwrap();
    let d_pos_step1 = dev_from_slice(&[100i32, 100, 100], &stream);
    let d_slot_step1 = dev_from_slice(&[8i32], &stream);
    gpu_ops::qsa_indexer_cache_update_f16(
        &ex,
        d_g_k_out.addr(),
        d_g_raw_k_split.addr(),
        d_g_comp_k_split.addr(),
        d_g_knw.addr(),
        d_pos_step1.addr(),
        d_slot_step1.addr(),
        0,
        1,
        128,
        64,
        10_000_000.0,
        1e-6,
        11,
        11,
        1,
    )
    .unwrap();
    let d_pos_step2 = dev_from_slice(&[101i32, 102, 103, 101, 102, 103, 101, 102, 103], &stream);
    let d_slot_step2 = dev_from_slice(&[9i32, 10, 11], &stream);
    gpu_ops::qsa_indexer_cache_update_f16(
        &ex,
        d_g_k_out.addr() + (128 * 2) as u64,
        d_g_raw_k_split.addr(),
        d_g_comp_k_split.addr(),
        d_g_knw.addr(),
        d_pos_step2.addr(),
        d_slot_step2.addr(),
        0,
        3,
        128,
        64,
        10_000_000.0,
        1e-6,
        11,
        11,
        3,
    )
    .unwrap();
    let h_g_comp_k_split: Vec<u16> = dev_to_vec(&d_g_comp_k_split, 4 * 128, &stream);
    assert_eq!(
        &h_g_comp_k_split[2 * 128..3 * 128],
        got_sub2,
        "cross-step QSA 4-token sub-block pooling must preserve first_pos via 0x51534130 marker"
    );

    // Verify hc_count = 6 (up to MAX_HC = 8) on hc_mix_streams_f16, hc_combine_f16, and ple_signed_sqrt_gate_f16:
    let hc6 = 6usize;
    let h6 = 64usize;
    let d_res6 = dev_from_slice(&vec![f32_to_f16(1.0); hc6 * h6], &stream);
    let d_up6 = dev_from_slice(&vec![f32_to_f16(0.0); hc6 * h6], &stream);
    let d_mix6 = DeviceBuffer::alloc(0, h6 * 2).unwrap();
    gpu_ops::hc_mix_streams_f16(
        &ex,
        d_res6.addr(),
        d_up6.addr(),
        d_mix6.addr(),
        0,
        1,
        hc6,
        h6,
    )
    .unwrap();
    let h_mix6: Vec<u16> = dev_to_vec(&d_mix6, h6, &stream);
    // 6 streams of 1.0 with gate = sigmoid(0.0) / 6 = 0.5 / 6 -> sum = 6 * (0.5 / 6) * 1.0 = 0.5
    assert!((f16_to_f32(h_mix6[0]) - 0.5).abs() < 1e-3);

    let d_blk6 = dev_from_slice(&vec![f32_to_f16(2.0); h6], &stream);
    let d_inj6 = dev_from_slice(&vec![0.5f32; hc6], &stream);
    let d_comb6 = DeviceBuffer::alloc(0, hc6 * h6 * 2).unwrap();
    gpu_ops::hc_combine_f16(
        &ex,
        d_res6.addr(),
        d_blk6.addr(),
        d_inj6.addr(),
        0,
        d_comb6.addr(),
        0,
        1,
        hc6,
        h6,
    )
    .unwrap();
    let h_comb6: Vec<u16> = dev_to_vec(&d_comb6, hc6 * h6, &stream);
    assert!((f16_to_f32(h_comb6[5 * h6]) - 2.0).abs() < 1e-3);

    let d_ple_out6 = DeviceBuffer::alloc(0, hc6 * h6 * 2).unwrap();
    gpu_ops::ple_signed_sqrt_gate_f16(
        &ex,
        d_up6.addr(),
        d_up6.addr(),
        d_blk6.addr(),
        d_ple_out6.addr(),
        0,
        1,
        hc6,
        h6,
        PLE_SIGNED_SQRT_GATE_EPS,
    )
    .unwrap();
    let h_ple_out6: Vec<u16> = dev_to_vec(&d_ple_out6, hc6 * h6, &stream);
    // dot = 0 -> gate = sigmoid(0) = 0.5 -> 0.5 * 2.0 = 1.0 across all 6 streams
    assert!((f16_to_f32(h_ple_out6[5 * h6]) - 1.0).abs() < 1e-3);

    // 6. Verify multi-chunk (> 512 groups) Bitonic Top-K `qsa_select_blocks_f16` and
    //    GQA-6 (`local_q_heads = 6, local_kv_heads = 1`) + Split-K `qsa_sparse_paged_attn_f16`.
    let lg_pages = 380usize;
    let lg_seq_len = 6002usize; // 1500 completed 4-token groups + 1 incomplete tail group (group 1500)
    let lg_select_k = 513usize;
    let lg_sink = 16usize;
    let lg_recent = 32usize;
    let lg_blk_tbl: Vec<i32> = (0..lg_pages as i32).collect();
    let d_lg_blk_tbl = dev_from_slice(&lg_blk_tbl, &stream);
    let d_lg_qsl = dev_from_slice(&[0i32, 1i32], &stream);
    let d_lg_ctx_before = dev_from_slice(&[(lg_seq_len - 1) as i32], &stream);
    let d_lg_seq_after = dev_from_slice(&[lg_seq_len as i32], &stream);
    let d_lg_slot = dev_from_slice(&[(lg_seq_len - 1) as i32], &stream);
    let lg_batch = Warp34AttentionBatch {
        query_start_loc: d_lg_qsl.addr() as usize as *const i32,
        context_lens_before: d_lg_ctx_before.addr() as usize as *const i32,
        seq_lens_after: d_lg_seq_after.addr() as usize as *const i32,
        block_tables: d_lg_blk_tbl.addr() as usize as *const i32,
        write_slot_mapping: d_lg_slot.addr() as usize as *const i32,
        valid_token_mask: std::ptr::null(),
        num_reqs: 1,
        total_tokens: 1,
        max_q_len: 1,
        max_seq_len: lg_seq_len as i32,
        max_blocks_per_req: lg_pages as i32,
        ..nu_attn_batch
    };
    let d_lg_q_idx = dev_from_slice(&vec![f32_to_f16(1.0); 4 * 128], &stream);
    let mut h_lg_comp_k = vec![f32_to_f16(-1.0); lg_pages * 4 * 128];
    let mut expected_mid: Vec<i32> = Vec::new();
    // Plant 464 high-scoring groups across all three 512-group chunks in [16, 1468):
    for idx in 0..(512 - lg_sink - lg_recent) {
        let g = 20 + idx * 3; // spans chunks 0, 1, and 2 (up to g = 1409)
        expected_mid.push(g as i32);
        let score_val = f32_to_f16(0.5 + (idx as f32) * 0.01);
        for d in 0..128 {
            h_lg_comp_k[g * 128 + d] = score_val;
        }
    }
    let d_lg_comp_k = dev_from_slice(&h_lg_comp_k, &stream);
    let d_lg_sel_phys = DeviceBuffer::alloc(0, lg_select_k * 4).unwrap();
    let d_lg_sel_log = DeviceBuffer::alloc(0, lg_select_k * 4).unwrap();
    let d_lg_num_sel = DeviceBuffer::alloc(0, 4).unwrap();
    let d_lg_seq_pos = DeviceBuffer::alloc(0, 4).unwrap();
    gpu_ops::qsa_select_blocks_f16(
        &ex,
        d_lg_q_idx.addr(),
        d_lg_comp_k.addr(),
        &lg_batch,
        d_lg_sel_phys.addr(),
        d_lg_sel_log.addr(),
        d_lg_num_sel.addr(),
        d_lg_seq_pos.addr(),
        4,
        128,
        block_size,
        lg_select_k,
        lg_sink,
        lg_recent,
    )
    .unwrap();
    let h_lg_num_sel: Vec<i32> = dev_to_vec(&d_lg_num_sel, 1, &stream);
    let h_lg_sel_log: Vec<i32> = dev_to_vec(&d_lg_sel_log, lg_select_k, &stream);
    assert_eq!(h_lg_num_sel, vec![lg_select_k as i32]);
    let mut exp_all: Vec<i32> = (0..lg_sink as i32)
        .chain(expected_mid)
        .chain((1500 - lg_recent as i32)..1500)
        .chain(std::iter::once(1500))
        .collect();
    assert_eq!(exp_all.len(), lg_select_k);
    assert_eq!(h_lg_sel_log, exp_all);
    exp_all.dedup();
    assert_eq!(exp_all.len(), lg_select_k);

    // 6a-split. Verify Split-B `qsa_select_blocks_split_f16_kernel` + `qsa_select_blocks_merge_f16_kernel`
    // (`ex.scratch_ptr != 0`, `total_tokens <= 16`) matches non-split `qsa_select_blocks_f16_kernel`
    // bit-for-bit when cold middle splits (`qsa_cand_better == false`) alternate with hot splits (`true`).
    {
        let sb_pages = 1030usize;
        let sb_seq_len = 16_402usize; // 4100 completed groups + 1 tail group (4100); per_split = 507
        let sb_blk_tbl: Vec<i32> = (0..sb_pages as i32).collect();
        let d_sb_blk_tbl = dev_from_slice(&sb_blk_tbl, &stream);
        let d_sb_ctx_before = dev_from_slice(&[(sb_seq_len - 1) as i32], &stream);
        let d_sb_seq_after = dev_from_slice(&[sb_seq_len as i32], &stream);
        let d_sb_slot = dev_from_slice(&[(sb_seq_len - 1) as i32], &stream);
        let sb_batch = Warp34AttentionBatch {
            query_start_loc: d_lg_qsl.addr() as usize as *const i32,
            context_lens_before: d_sb_ctx_before.addr() as usize as *const i32,
            seq_lens_after: d_sb_seq_after.addr() as usize as *const i32,
            block_tables: d_sb_blk_tbl.addr() as usize as *const i32,
            write_slot_mapping: d_sb_slot.addr() as usize as *const i32,
            valid_token_mask: std::ptr::null(),
            num_reqs: 1,
            total_tokens: 1,
            max_q_len: 1,
            max_seq_len: sb_seq_len as i32,
            max_blocks_per_req: sb_pages as i32,
            ..nu_attn_batch
        };
        let mut h_sb_comp_k = vec![f32_to_f16(-1.0); sb_pages * 4 * 128];
        // Fill split 0 (`[16..480)`) with positive scores (`0.5 + 0.001 * i`) so `thresh_sc > 0`,
        // leave splits 1, 3, 4, 6 completely cold (`score = 0 < thresh_sc` -> `false` branch),
        // and plant higher-scoring overrides in splits 2, 5, and 7 (`true` branch after `false`).
        for i in 0..464usize {
            let g = 16 + i;
            let v = f32_to_f16(0.5 + (i as f32) * 0.002);
            h_sb_comp_k[g * 128..(g + 1) * 128].fill(v);
        }
        for (k_i, g) in [1040usize, 1050, 2560, 2570, 3600, 3610]
            .into_iter()
            .enumerate()
        {
            let v = f32_to_f16(2.0 + (k_i as f32) * 0.1);
            h_sb_comp_k[g * 128..(g + 1) * 128].fill(v);
        }
        let d_sb_comp_k = dev_from_slice(&h_sb_comp_k, &stream);
        let d_sb_scratch = DeviceBuffer::alloc(0, 64 * 1024).unwrap();
        let ex_sb = stream.exec(d_sb_scratch.addr(), 64 * 1024);

        let d_ref_phys = DeviceBuffer::alloc(0, lg_select_k * 4).unwrap();
        let d_ref_log = DeviceBuffer::alloc(0, lg_select_k * 4).unwrap();
        let d_ref_num = DeviceBuffer::alloc(0, 4).unwrap();
        let d_ref_pos = DeviceBuffer::alloc(0, 4).unwrap();
        let d_got_phys = DeviceBuffer::alloc(0, lg_select_k * 4).unwrap();
        let d_got_log = DeviceBuffer::alloc(0, lg_select_k * 4).unwrap();
        let d_got_num = DeviceBuffer::alloc(0, 4).unwrap();
        let d_got_pos = DeviceBuffer::alloc(0, 4).unwrap();

        gpu_ops::qsa_select_blocks_f16(
            &ex,
            d_lg_q_idx.addr(),
            d_sb_comp_k.addr(),
            &sb_batch,
            d_ref_phys.addr(),
            d_ref_log.addr(),
            d_ref_num.addr(),
            d_ref_pos.addr(),
            4,
            128,
            block_size,
            lg_select_k,
            lg_sink,
            lg_recent,
        )
        .unwrap();
        gpu_ops::qsa_select_blocks_f16(
            &ex_sb,
            d_lg_q_idx.addr(),
            d_sb_comp_k.addr(),
            &sb_batch,
            d_got_phys.addr(),
            d_got_log.addr(),
            d_got_num.addr(),
            d_got_pos.addr(),
            4,
            128,
            block_size,
            lg_select_k,
            lg_sink,
            lg_recent,
        )
        .unwrap();

        let ref_log: Vec<i32> = dev_to_vec(&d_ref_log, lg_select_k, &stream);
        let got_log: Vec<i32> = dev_to_vec(&d_got_log, lg_select_k, &stream);
        let ref_phys: Vec<i32> = dev_to_vec(&d_ref_phys, lg_select_k, &stream);
        let got_phys: Vec<i32> = dev_to_vec(&d_got_phys, lg_select_k, &stream);
        assert_eq!(got_log, ref_log, "Split-B QSA logical block mismatch");
        assert_eq!(got_phys, ref_phys, "Split-B QSA physical block mismatch");

        // 6a-mma-split: exercise `qsa_score_decode_mma` + `qsa_merge_topk_split` +
        // `qsa_merge_topk_final` (`>= 256 KiB` scratch) for both single-req bit-exact parity and
        // multi-req masked-slot sentinel zero-fill (`valid_req_mask = [1, 0]`).
        let d_mma_ws = DeviceBuffer::alloc(0, 256 * 1024).unwrap();
        let ex_mma = stream.exec(d_mma_ws.addr(), 256 * 1024);
        gpu_ops::qsa_select_blocks_f16(
            &ex_mma,
            d_lg_q_idx.addr(),
            d_sb_comp_k.addr(),
            &sb_batch,
            d_got_phys.addr(),
            d_got_log.addr(),
            d_got_num.addr(),
            d_got_pos.addr(),
            4,
            128,
            block_size,
            lg_select_k,
            lg_sink,
            lg_recent,
        )
        .unwrap();
        let mma_log: Vec<i32> = dev_to_vec(&d_got_log, lg_select_k, &stream);
        let mma_phys: Vec<i32> = dev_to_vec(&d_got_phys, lg_select_k, &stream);
        assert_eq!(
            mma_log, ref_log,
            "Decode MMA split QSA logical block mismatch"
        );
        assert_eq!(
            mma_phys, ref_phys,
            "Decode MMA split QSA physical block mismatch"
        );

        let h_q_one: Vec<u16> = dev_to_vec(&d_lg_q_idx, 4 * 128, &stream);
        let d_q2 = dev_from_slice(&[h_q_one.clone(), h_q_one].concat(), &stream);
        let d_bt2 = dev_from_slice(&[sb_blk_tbl.clone(), sb_blk_tbl.clone()].concat(), &stream);
        let d_qs2 = dev_from_slice(&[0i32, 1, 2], &stream);
        let d_ctx2 = dev_from_slice(&[(sb_seq_len - 1) as i32, (sb_seq_len - 1) as i32], &stream);
        let d_vrm2 = dev_from_slice(&[1u8, 0u8], &stream);
        let m2_batch = Warp34AttentionBatch {
            query_start_loc: d_qs2.addr() as *const i32,
            context_lens_before: d_ctx2.addr() as *const i32,
            block_tables: d_bt2.addr() as *const i32,
            valid_req_mask: d_vrm2.addr() as *const u8,
            num_reqs: 2,
            total_tokens: 2,
            ..sb_batch
        };
        let d_m2_phys = dev_from_slice(&vec![99i32; 2 * lg_select_k], &stream);
        let d_m2_log = dev_from_slice(&vec![99i32; 2 * lg_select_k], &stream);
        let d_m2_num = dev_from_slice(&[99i32, 99i32], &stream);
        let d_m2_pos = dev_from_slice(&[99i32, 99i32], &stream);
        let d_mma2_ws = DeviceBuffer::alloc(0, 512 * 1024).unwrap();
        let ex_mma2 = stream.exec(d_mma2_ws.addr(), 512 * 1024);
        gpu_ops::qsa_select_blocks_f16(
            &ex_mma2,
            d_q2.addr(),
            d_sb_comp_k.addr(),
            &m2_batch,
            d_m2_phys.addr(),
            d_m2_log.addr(),
            d_m2_num.addr(),
            d_m2_pos.addr(),
            4,
            128,
            block_size,
            lg_select_k,
            lg_sink,
            lg_recent,
        )
        .unwrap();
        let m2_log: Vec<i32> = dev_to_vec(&d_m2_log, 2 * lg_select_k, &stream);
        let m2_phys: Vec<i32> = dev_to_vec(&d_m2_phys, 2 * lg_select_k, &stream);
        let m2_num: Vec<i32> = dev_to_vec(&d_m2_num, 2, &stream);
        let m2_pos: Vec<i32> = dev_to_vec(&d_m2_pos, 2, &stream);
        assert_eq!(&m2_log[..lg_select_k], &ref_log[..]);
        assert_eq!(&m2_phys[..lg_select_k], &ref_phys[..]);
        assert_eq!(
            m2_num[1], 0,
            "masked request must zero out_num_selected_blocks"
        );
        assert_eq!(m2_pos[1], 0, "masked request must zero out_token_seq_pos");
        assert!(
            m2_log[lg_select_k..].iter().all(|&x| x == -1)
                && m2_phys[lg_select_k..].iter().all(|&x| x == -1),
            "masked request must fill -1 sentinels"
        );
    }

    // Verify GQA-6 (`local_q_heads = 6, local_kv_heads = 1`) with and without Split-K scratch:
    let gqa6_heads = 6usize;
    let h_gqa6_q: Vec<u16> = (0..gqa6_heads * head_dim)
        .map(|i| f32_to_f16((((i * 13 + 7) % 43) as f32 - 21.0) * 0.04))
        .collect();
    let h_gqa6_gate: Vec<u16> = (0..gqa6_heads * head_dim)
        .map(|i| f32_to_f16((((i * 19 + 3) % 31) as f32 - 15.0) * 0.06))
        .collect();
    let d_gqa6_q = dev_from_slice(&h_gqa6_q, &stream);
    let d_gqa6_gate = dev_from_slice(&h_gqa6_gate, &stream);
    let d_kc6 = DeviceBuffer::alloc(0, nu_pages * block_size * 132).unwrap();
    let d_vc6 = DeviceBuffer::alloc(0, nu_pages * block_size * 132).unwrap();
    let layout6 = Warp34KvLayerLayout {
        k_base: d_kc6.addr(),
        v_base: d_vc6.addr(),
        k_page_stride_bytes: (block_size * 132) as u64,
        k_head_stride_bytes: (block_size * 132) as u64,
        k_token_stride_bytes: 132,
        v_page_stride_bytes: (block_size * 132) as u64,
        v_head_stride_bytes: (block_size * 132) as u64,
        v_token_stride_bytes: 132,
        k_format: WARP34_KV_FORMAT_TQ4,
        v_format: WARP34_KV_FORMAT_TQ4,
        k_transform: WARP34_KV_TRANSFORM_RADEMACHER_WHT256,
        v_transform: WARP34_KV_TRANSFORM_RADEMACHER_WHT256,
        ..kv_layout
    };
    // SAFETY: `d_kc6`, `d_vc6`, `d_nu_k_in`, and `d_nu_v_in` are valid device allocations matching `layout6` and `write_batch`.
    unsafe {
        assert_eq!(
            warp34_kv_cache_write_strided(
                &ex,
                &layout6,
                &write_batch,
                d_nu_k_in.addr() as *const c_void,
                d_nu_v_in.addr() as *const c_void,
                head_dim as i32,
                head_dim as i32,
            ),
            0
        );
    }
    let d_out_nosplit = DeviceBuffer::alloc(0, gqa6_heads * head_dim * 2).unwrap();
    let d_out_splitk = DeviceBuffer::alloc(0, gqa6_heads * head_dim * 2).unwrap();
    let d_scratch = DeviceBuffer::alloc(0, 256 * 1024).unwrap();
    let mut ex_splitk = ex;
    ex_splitk.scratch_ptr = d_scratch.addr();
    ex_splitk.scratch_size = 256 * 1024;
    let mut ex_nosplit = ex;
    ex_nosplit.scratch_ptr = 0;
    ex_nosplit.scratch_size = 0;
    for (exec_ref, out_buf) in [(&ex_nosplit, &d_out_nosplit), (&ex_splitk, &d_out_splitk)] {
        gpu_ops::qsa_sparse_paged_attn_f16(
            exec_ref,
            d_gqa6_q.addr(),
            d_gqa6_gate.addr(),
            &layout6,
            d_nu_sel_phys.addr(),
            d_nu_sel_log.addr(),
            d_nu_num_sel.addr(),
            d_nu_seq_pos.addr(),
            0,
            out_buf.addr(),
            1,
            gqa6_heads,
            nu_select_k,
            nu_attn_batch.sm_scale,
        )
        .unwrap();
    }
    let h_out_nosplit: Vec<u16> = dev_to_vec(&d_out_nosplit, gqa6_heads * head_dim, &stream);
    let h_out_splitk: Vec<u16> = dev_to_vec(&d_out_splitk, gqa6_heads * head_dim, &stream);
    let max_split_diff = h_out_nosplit
        .iter()
        .zip(h_out_splitk.iter())
        .map(|(&a, &b)| (f16_to_f32(a) - f16_to_f32(b)).abs())
        .fold(0.0f32, f32::max);
    assert!(
        max_split_diff < 1e-3,
        "GQA-6 Split-K vs no-split mismatch: max_split_diff={max_split_diff}"
    );

    // 6b. Verify Tensor-Core `qsa_sparse_paged_attn_mma_f16_kernel` (`num_splits == 1`) against
    // Split-K `qsa_sparse_paged_attn_gqa_f16_kernel` (`num_splits > 1`) across `TQ4`, `Q8_0`,
    // and (on `sm_89+`) `FP8_E4M3` KV caches.
    let mut mma_kv_cases = vec![
        (
            "TQ4",
            WARP34_KV_FORMAT_TQ4,
            WARP34_KV_TRANSFORM_RADEMACHER_WHT256,
            132usize,
        ),
        (
            "Q8_0",
            WARP34_KV_FORMAT_Q8_0,
            WARP34_KV_TRANSFORM_IDENTITY,
            272usize,
        ),
    ];
    if CudaDevice::set_current(0)
        .unwrap()
        .props()
        .unwrap()
        .supports_fp8_kv()
    {
        mma_kv_cases.push((
            "FP8_E4M3",
            WARP34_KV_FORMAT_FP8_E4M3,
            WARP34_KV_TRANSFORM_RADEMACHER_WHT256,
            264usize,
        ));
    }
    for (label, kv_fmt, kv_xform, row_stride) in mma_kv_cases {
        let q_bytes = nu_pages * block_size * row_stride;
        let d_k_q = DeviceBuffer::alloc(0, q_bytes).unwrap();
        let d_v_q = DeviceBuffer::alloc(0, q_bytes).unwrap();
        let layout_q = Warp34KvLayerLayout {
            k_base: d_k_q.addr(),
            v_base: d_v_q.addr(),
            k_page_stride_bytes: (block_size * row_stride) as u64,
            v_page_stride_bytes: (block_size * row_stride) as u64,
            k_head_stride_bytes: (block_size * row_stride) as u64,
            v_head_stride_bytes: (block_size * row_stride) as u64,
            k_token_stride_bytes: row_stride as u64,
            v_token_stride_bytes: row_stride as u64,
            k_format: kv_fmt,
            v_format: kv_fmt,
            k_transform: kv_xform,
            v_transform: kv_xform,
            ..layout6
        };
        // SAFETY: `d_nu_k_in`/`d_nu_v_in` and `d_k_q`/`d_v_q` are sized for `nu_seq_len` tokens.
        unsafe {
            assert_eq!(
                warp34_kv_cache_write_strided(
                    &ex,
                    &layout_q,
                    &write_batch,
                    d_nu_k_in.addr() as *const c_void,
                    d_nu_v_in.addr() as *const c_void,
                    head_dim as i32,
                    head_dim as i32,
                ),
                0
            );
        }
        let d_out_q_mma = DeviceBuffer::alloc(0, gqa6_heads * head_dim * 2).unwrap();
        let d_out_q_ref = DeviceBuffer::alloc(0, gqa6_heads * head_dim * 2).unwrap();
        for (exec_ref, out_buf) in [(&ex_nosplit, &d_out_q_mma), (&ex_splitk, &d_out_q_ref)] {
            gpu_ops::qsa_sparse_paged_attn_hadamard_f16(
                exec_ref,
                d_gqa6_q.addr(),
                d_gqa6_gate.addr(),
                &layout_q,
                d_nu_sel_phys.addr(),
                d_nu_sel_log.addr(),
                d_nu_num_sel.addr(),
                d_nu_seq_pos.addr(),
                0,
                out_buf.addr(),
                1,
                gqa6_heads,
                nu_select_k,
                nu_attn_batch.sm_scale,
            )
            .unwrap();
        }
        let h_mma: Vec<u16> = dev_to_vec(&d_out_q_mma, gqa6_heads * head_dim, &stream);
        let h_ref: Vec<u16> = dev_to_vec(&d_out_q_ref, gqa6_heads * head_dim, &stream);
        let max_diff = h_mma
            .iter()
            .zip(h_ref.iter())
            .map(|(&a, &b)| (f16_to_f32(a) - f16_to_f32(b)).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_diff < 2e-3,
            "GQA-6 MMA vs Split-K mismatch for {label}: max_diff={max_diff}"
        );
    }

    // 7. Verify 0-ULP bit-identity of all producer-fused H_64 and residual-add kernels:
    let had64_ref = |src: &DeviceBuffer, rows: usize, cols: usize| -> Vec<u16> {
        let dst = DeviceBuffer::alloc(0, rows * cols * 2).unwrap();
        // SAFETY: `src` and `dst` hold `rows * cols` FP16 elements with `cols % 64 == 0`.
        unsafe {
            assert_eq!(
                warp34_kernels::ffi::warp34_block_hadamard_f16(
                    &ex,
                    src.addr() as *const c_void,
                    dst.addr() as *mut c_void,
                    rows as i32,
                    cols as i32,
                    cols as i32,
                    64,
                ),
                0
            );
        }
        dev_to_vec(&dst, rows * cols, &stream)
    };
    let add_ref = |init: &[u16], delta: &DeviceBuffer| -> Vec<u16> {
        let dst = dev_from_slice(init, &stream);
        // SAFETY: `dst` and `delta` hold `init.len()` FP16 elements.
        unsafe {
            assert_eq!(
                warp34_kernels::ffi::warp34_add_inplace_f16(
                    &ex,
                    dst.addr() as *mut c_void,
                    delta.addr() as *const c_void,
                    init.len() as i64,
                ),
                0
            );
        }
        dev_to_vec(&dst, init.len(), &stream)
    };
    let d_mix_f_out = DeviceBuffer::alloc(0, m * hidden * 2).unwrap();
    let d_mix_f_had = DeviceBuffer::alloc(0, m * hidden * 2).unwrap();
    gpu_ops::hc_mix_streams_hadamard_f16(
        &ex,
        d_res.addr(),
        d_up_in.addr(),
        d_mix_f_out.addr(),
        d_mix_f_had.addr(),
        0,
        m,
        hc_count,
        hidden,
    )
    .unwrap();
    assert_eq!(
        dev_to_vec::<u16>(&d_mix_f_out, m * hidden, &stream),
        h_mixed
    );
    assert_eq!(
        dev_to_vec::<u16>(&d_mix_f_had, m * hidden, &stream),
        had64_ref(&d_mixed, m, hidden)
    );

    let d_f8_f_had = DeviceBuffer::alloc(0, m * hidden * 2).unwrap();
    gpu_ops::ple_dequant_f8_hadamard_to_f16(
        &ex,
        d_f8.addr(),
        d_f8_f_had.addr(),
        0,
        m,
        hidden,
        scale,
    )
    .unwrap();
    assert_eq!(
        dev_to_vec::<u16>(&d_f8_f_had, m * hidden, &stream),
        had64_ref(&d_ple_emb, m, hidden)
    );

    let d_lut4_f_had = DeviceBuffer::alloc(0, m * hidden * 2).unwrap();
    gpu_ops::ple_dequant_lut4_hadamard_to_f16(
        &ex,
        d_lut4_raw.addr(),
        d_lut16.addr(),
        d_lut4_f_had.addr(),
        0,
        m,
        lut4_heads,
        lut4_head_dim,
        lut4_group_size,
    )
    .unwrap();
    assert_eq!(
        dev_to_vec::<u16>(&d_lut4_f_had, m * hidden, &stream),
        had64_ref(&d_lut4_out, m, hidden)
    );

    let n_res = m * hc_count * hidden;
    let d_res_fused = dev_from_slice(&ple_delta_f16, &stream);
    let d_norm_conv_ref = DeviceBuffer::alloc(0, n_res * 2).unwrap();
    let d_norm_conv_fused = DeviceBuffer::alloc(0, n_res * 2).unwrap();
    let d_delta_fused = DeviceBuffer::alloc(0, n_res * 2).unwrap();
    // Verify boundary validation on mismatched (norm_conv_weight, norm_conv_out):
    assert!(
        gpu_ops::ple_signed_sqrt_gate_norm_add_f16(
            &ex,
            d_qg.addr(),
            d_kg.addr(),
            d_vg.addr(),
            d_delta_fused.addr(),
            d_res_fused.addr(),
            d_norm_w.addr(),
            0,
            0,
            m,
            hc_count,
            hidden,
            PLE_SIGNED_SQRT_GATE_EPS,
            eps,
        )
        .is_err()
    );
    gpu_ops::hc_rmsnorm_f16(
        &ex,
        d_gout.addr(),
        d_norm_w.addr(),
        d_norm_conv_ref.addr(),
        0,
        m,
        hc_count,
        hidden,
        eps,
    )
    .unwrap();
    gpu_ops::ple_signed_sqrt_gate_norm_add_f16(
        &ex,
        d_qg.addr(),
        d_kg.addr(),
        d_vg.addr(),
        d_delta_fused.addr(),
        d_res_fused.addr(),
        d_norm_w.addr(),
        d_norm_conv_fused.addr(),
        0,
        m,
        hc_count,
        hidden,
        PLE_SIGNED_SQRT_GATE_EPS,
        eps,
    )
    .unwrap();
    assert_eq!(dev_to_vec::<u16>(&d_delta_fused, n_res, &stream), h_gout);
    assert_eq!(
        dev_to_vec::<u16>(&d_res_fused, n_res, &stream),
        add_ref(&ple_delta_f16, &d_gout)
    );
    assert_eq!(
        dev_to_vec::<u16>(&d_norm_conv_fused, n_res, &stream),
        dev_to_vec::<u16>(&d_norm_conv_ref, n_res, &stream)
    );

    let conv_res_init: Vec<u16> = (0..seq_total * conv_dim)
        .map(|i| f32_to_f16((((i * 23 + 9) % 53) as f32 - 26.0) * 0.04))
        .collect();
    let d_conv_res_fused = dev_from_slice(&conv_res_init, &stream);
    let d_state_fused = DeviceBuffer::alloc(0, 2 * conv_dim * 9 * 2).unwrap();
    let d_out_conv_fused = DeviceBuffer::alloc(0, seq_total * conv_dim * 2).unwrap();
    gpu_ops::ple_dilated_conv1d_add_f16(
        &ex,
        d_key_full.addr(),
        d_conv_w.addr(),
        d_state_fused.addr(),
        d_out_conv_fused.addr(),
        d_conv_res_fused.addr(),
        &batch_full,
        conv_dim,
    )
    .unwrap();
    assert_eq!(
        dev_to_vec::<u16>(&d_out_conv_fused, seq_total * conv_dim, &stream),
        h_out_full
    );
    assert_eq!(
        dev_to_vec::<u16>(&d_conv_res_fused, seq_total * conv_dim, &stream),
        add_ref(&conv_res_init, &d_out_full)
    );
    assert_eq!(
        dev_to_vec::<u16>(&d_state_fused, conv_dim * 9, &stream),
        dev_to_vec::<u16>(&d_state_full, conv_dim * 9, &stream)
    );

    for (exec_ref, ref_buf) in [(&ex_nosplit, &d_out_nosplit), (&ex_splitk, &d_out_splitk)] {
        let d_qsa_f_had = DeviceBuffer::alloc(0, gqa6_heads * head_dim * 2).unwrap();
        gpu_ops::qsa_sparse_paged_attn_hadamard_f16(
            exec_ref,
            d_gqa6_q.addr(),
            d_gqa6_gate.addr(),
            &layout6,
            d_nu_sel_phys.addr(),
            d_nu_sel_log.addr(),
            d_nu_num_sel.addr(),
            d_nu_seq_pos.addr(),
            0,
            d_qsa_f_had.addr(),
            1,
            gqa6_heads,
            nu_select_k,
            nu_attn_batch.sm_scale,
        )
        .unwrap();
        assert_eq!(
            dev_to_vec::<u16>(&d_qsa_f_had, gqa6_heads * head_dim, &stream),
            had64_ref(ref_buf, 1, gqa6_heads * head_dim)
        );
    }
}

#[test]
fn test_gpu_hc_combine_tap_f16_parity() {
    use crate::cuda::{CudaDevice, CudaStream, DeviceBuffer, f32_to_bf16};

    let _dev = CudaDevice::set_current(0).expect("CUDA device 0");
    let stream = CudaStream::new(0).unwrap();
    let ex = stream.exec(0, 0);

    let num_tokens = 3usize;
    let hc_count = 4usize;
    let hidden_size = 128usize;
    let num_taps = 5usize;
    let tap_stride = (num_taps * hidden_size) as i32;
    let tap_slot = 2usize;
    let tap_offset = (tap_slot * hidden_size) as i32;

    let res_in: Vec<u16> = (0..num_tokens * hc_count * hidden_size)
        .map(|i| f32_to_f16((((i * 19 + 7) % 67) as f32 - 33.0) * 0.05))
        .collect();
    let block_out: Vec<u16> = (0..num_tokens * hidden_size)
        .map(|i| f32_to_f16((((i * 31 + 11) % 73) as f32 - 36.0) * 0.04))
        .collect();
    let inj_w: Vec<f32> = (0..num_tokens * hc_count)
        .map(|i| 0.5 + (i as f32) * 0.125)
        .collect();

    let d_res_ref = dev_from_slice(&res_in, &stream);
    let d_res_tap = dev_from_slice(&res_in, &stream);
    let d_blk = dev_from_slice(&block_out, &stream);
    let d_inj = dev_from_slice(&inj_w, &stream);
    let d_tap = DeviceBuffer::alloc(0, num_tokens * num_taps * hidden_size * 2).unwrap();
    d_tap.zero_async(&stream).unwrap();

    gpu_ops::hc_combine_f16(
        &ex,
        d_res_ref.addr(),
        d_blk.addr(),
        d_inj.addr(),
        0,
        d_res_ref.addr(),
        0,
        num_tokens,
        hc_count,
        hidden_size,
    )
    .unwrap();

    gpu_ops::hc_combine_tap_f16(
        &ex,
        d_res_tap.addr(),
        d_blk.addr(),
        d_inj.addr(),
        0,
        d_res_tap.addr(),
        d_tap.addr(),
        0,
        num_tokens,
        hc_count,
        hidden_size,
        tap_stride,
        tap_offset,
    )
    .unwrap();

    let h_res_ref = dev_to_vec::<u16>(&d_res_ref, res_in.len(), &stream);
    let h_res_tap = dev_to_vec::<u16>(&d_res_tap, res_in.len(), &stream);
    assert_eq!(h_res_tap, h_res_ref);

    let h_tap = dev_to_vec::<u16>(&d_tap, num_tokens * num_taps * hidden_size, &stream);
    for tok in 0..num_tokens {
        for slot in 0..num_taps {
            for d in 0..hidden_size {
                let got = h_tap[(tok * num_taps + slot) * hidden_size + d];
                if slot != tap_slot {
                    assert_eq!(got, 0);
                } else {
                    let mut sum = 0.0f32;
                    for s in 0..hc_count {
                        let idx = (tok * hc_count + s) * hidden_size + d;
                        sum += f16_to_f32(h_res_ref[idx]);
                    }
                    let want = f32_to_bf16(sum / (hc_count as f32));
                    assert_eq!(got, want, "tap mismatch at tok={tok} d={d}");
                }
            }
        }
    }

    assert!(
        gpu_ops::hc_combine_tap_f16(
            &ex,
            d_res_tap.addr(),
            d_blk.addr(),
            d_inj.addr(),
            0,
            d_res_tap.addr(),
            d_tap.addr(),
            0,
            num_tokens,
            hc_count,
            hidden_size,
            (hidden_size - 1) as i32,
            0,
        )
        .is_err()
    );
}

#[test]
fn fused_hc_combine_tap_rmsnorm_matches_unfused_zero_ulp() {
    let _dev = CudaDevice::set_current(0).unwrap();
    let stream = CudaStream::new(0).unwrap();
    let ex = stream.exec(0, 0);
    let num_tokens = 5usize;
    let hc_count = 4usize;
    let hidden_size = 2560usize;
    let eps = 1e-6f32;
    let tap_stride = 5 * hidden_size;
    let tap_offset = 2 * hidden_size;

    let res_init: Vec<u16> = (0..(num_tokens * hc_count * hidden_size))
        .map(|i| crate::cuda::f32_to_f16((((i * 19 + 7) % 97) as f32 - 48.0) * 0.03125))
        .collect();
    let blk_host: Vec<u16> = (0..(num_tokens * hidden_size))
        .map(|i| crate::cuda::f32_to_f16((((i * 31 + 11) % 89) as f32 - 44.0) * 0.03125))
        .collect();
    let inj_host: Vec<f32> = (0..(num_tokens * hc_count))
        .map(|i| 0.25 + ((i * 7 + 3) % 13) as f32 * 0.1)
        .collect();
    let norm_w_host: Vec<u16> = (0..(hc_count * hidden_size))
        .map(|i| crate::cuda::f32_to_f16((((i * 23 + 5) % 61) as f32 - 30.0) * 0.015625))
        .collect();
    let mask_host: [u8; 5] = [1, 0, 1, 1, 0];

    let d_blk = dev_from_slice(&blk_host, &stream);
    let d_inj = dev_from_slice(&inj_host, &stream);
    let d_norm_w = dev_from_slice(&norm_w_host, &stream);
    let d_mask = dev_from_slice(&mask_host, &stream);

    for with_tap in [false, true] {
        for use_mask in [false, true] {
            let mask_ptr = if use_mask { d_mask.addr() } else { 0 };
            let d_res_ref = dev_from_slice(&res_init, &stream);
            let d_res_fused = dev_from_slice(&res_init, &stream);

            let d_norm_ref = DeviceBuffer::alloc(0, res_init.len() * 2).unwrap();
            let d_norm_fused = DeviceBuffer::alloc(0, res_init.len() * 2).unwrap();
            let d_tap_ref = DeviceBuffer::alloc(0, num_tokens * tap_stride * 2).unwrap();
            let d_tap_fused = DeviceBuffer::alloc(0, num_tokens * tap_stride * 2).unwrap();
            d_tap_ref.zero_async(&stream).unwrap();
            d_tap_fused.zero_async(&stream).unwrap();

            gpu_ops::hc_combine_tap_f16(
                &ex,
                d_res_ref.addr(),
                d_blk.addr(),
                d_inj.addr(),
                0,
                d_res_ref.addr(),
                if with_tap { d_tap_ref.addr() } else { 0 },
                mask_ptr,
                num_tokens,
                hc_count,
                hidden_size,
                if with_tap { tap_stride as i32 } else { 0 },
                if with_tap { tap_offset as i32 } else { 0 },
            )
            .unwrap();
            gpu_ops::hc_rmsnorm_f16(
                &ex,
                d_res_ref.addr(),
                d_norm_w.addr(),
                d_norm_ref.addr(),
                mask_ptr,
                num_tokens,
                hc_count,
                hidden_size,
                eps,
            )
            .unwrap();

            gpu_ops::hc_combine_tap_rmsnorm_f16(
                &ex,
                d_res_fused.addr(),
                d_blk.addr(),
                d_inj.addr(),
                0,
                d_res_fused.addr(),
                if with_tap { d_tap_fused.addr() } else { 0 },
                d_norm_w.addr(),
                d_norm_fused.addr(),
                mask_ptr,
                num_tokens,
                hc_count,
                hidden_size,
                eps,
                if with_tap { tap_stride as i32 } else { 0 },
                if with_tap { tap_offset as i32 } else { 0 },
            )
            .unwrap();

            let ref_res: Vec<u16> = dev_to_vec(&d_res_ref, res_init.len(), &stream);
            let fused_res: Vec<u16> = dev_to_vec(&d_res_fused, res_init.len(), &stream);
            let ref_norm: Vec<u16> = dev_to_vec(&d_norm_ref, res_init.len(), &stream);
            let fused_norm: Vec<u16> = dev_to_vec(&d_norm_fused, res_init.len(), &stream);
            assert_eq!(
                fused_res, ref_res,
                "res mismatch tap={with_tap} mask={use_mask}"
            );
            assert_eq!(
                fused_norm, ref_norm,
                "norm mismatch tap={with_tap} mask={use_mask}"
            );
            if with_tap {
                let ref_tap: Vec<u16> = dev_to_vec(&d_tap_ref, num_tokens * tap_stride, &stream);
                let fused_tap: Vec<u16> =
                    dev_to_vec(&d_tap_fused, num_tokens * tap_stride, &stream);
                assert_eq!(fused_tap, ref_tap, "tap mismatch mask={use_mask}");
            }
        }
    }
}

#[test]
#[allow(clippy::cognitive_complexity)]
fn test_mhc_route_and_merge_gpu_parity() {
    let _dev = CudaDevice::set_current(0).unwrap();
    let stream = CudaStream::new(0).unwrap();
    let scratch = DeviceBuffer::alloc(0, 1024 * 1024).unwrap();
    let ex = stream.exec(scratch.addr(), 1024 * 1024);
    let iterations = 20usize;

    for &(num_tokens, hidden, streams, fixed_identity, use_mask, with_leave, pre_scale) in &[
        (1usize, 4096usize, 2usize, false, false, false, 1.0f32),
        (1, 4096, 2, false, false, true, 1.0),
        (3, 128, 2, false, false, false, 1.0),
        (3, 128, 2, true, false, true, 0.5),
        (3, 300, 2, false, true, true, 1.0),
        (3, 128, 2, false, true, false, 1.0),
        (3, 128, 4, false, false, true, 1.0),
        (2, 256, 4, true, false, true, 0.75),
        (12, 256, 2, false, false, true, 1.0),
    ] {
        let flat = streams * hidden;
        let out_dim = 2 * streams + if fixed_identity { 0 } else { streams * streams };
        let res_f16: Vec<u16> = (0..num_tokens * flat)
            .map(|i| f32_to_f16((((i * 17 + 3) % 61) as f32 - 30.0) * 0.05))
            .collect();
        let branch_in_f16: Vec<u16> = (0..num_tokens * hidden)
            .map(|i| f32_to_f16((((i * 13 + 7) % 53) as f32 - 26.0) * 0.04))
            .collect();
        let weight: Vec<f32> = (0..out_dim * flat)
            .map(|i| (((i * 29 + 11) % 97) as f32 - 48.0) * 0.01)
            .collect();
        let bias: Vec<f32> = (0..out_dim)
            .map(|i| ((i as f32) - (out_dim as f32) * 0.5) * 0.15)
            .collect();
        let mask: Vec<u8> = (0..num_tokens).map(|t| u8::from(t % 2 == 0)).collect();

        let d_res = dev_from_slice(&res_f16, &stream);
        let d_branch_in = dev_from_slice(&branch_in_f16, &stream);
        let d_w = dev_from_slice(&weight, &stream);
        let d_b = dev_from_slice(&bias, &stream);
        let d_mask = dev_from_slice(&mask, &stream);
        let d_branch_out = DeviceBuffer::alloc(0, num_tokens * hidden * 2).unwrap();
        let d_post = DeviceBuffer::alloc(0, num_tokens * streams * 4).unwrap();
        let d_mix = DeviceBuffer::alloc(0, num_tokens * streams * streams * 4).unwrap();
        let d_leave = DeviceBuffer::alloc(0, num_tokens * hidden * 2).unwrap();

        let mask_ptr = if use_mask { d_mask.addr() } else { 0 };
        gpu_ops::mhc_route_and_pre_f16(
            &ex,
            d_res.addr(),
            d_w.addr(),
            d_b.addr(),
            d_branch_out.addr(),
            d_post.addr(),
            d_mix.addr(),
            mask_ptr,
            num_tokens,
            streams,
            hidden,
            iterations,
            fixed_identity,
            pre_scale,
        )
        .unwrap();
        gpu_ops::mhc_merge_f16(
            &ex,
            d_res.addr(),
            d_branch_in.addr(),
            d_post.addr(),
            d_mix.addr(),
            if with_leave { d_leave.addr() } else { 0 },
            mask_ptr,
            num_tokens,
            streams,
            hidden,
        )
        .unwrap();

        let h_branch_out: Vec<u16> = dev_to_vec(&d_branch_out, num_tokens * hidden, &stream);
        let h_post: Vec<f32> = dev_to_vec(&d_post, num_tokens * streams, &stream);
        let h_mix: Vec<f32> = dev_to_vec(&d_mix, num_tokens * streams * streams, &stream);
        let h_res_out: Vec<u16> = dev_to_vec(&d_res, num_tokens * flat, &stream);
        let h_leave: Vec<u16> = dev_to_vec(&d_leave, num_tokens * hidden, &stream);

        // CPU FP32 reference matching SenseNova-Loop `ManifoldHyperConnection`.
        for tok in 0..num_tokens {
            if use_mask && mask[tok] == 0 {
                for d in 0..hidden {
                    assert_eq!(h_branch_out[tok * hidden + d], f32_to_f16(0.0));
                    if with_leave {
                        assert_eq!(h_leave[tok * hidden + d], f32_to_f16(0.0));
                    }
                }
                if !with_leave {
                    for k in 0..flat {
                        assert_eq!(h_res_out[tok * flat + k], f32_to_f16(0.0));
                    }
                }
                continue;
            }
            let src = &res_f16[tok * flat..(tok + 1) * flat];
            let sum_sq: f32 = src
                .iter()
                .map(|&v| {
                    let x = f16_to_f32(v);
                    x * x
                })
                .sum();
            let inv_rms = 1.0f32 / (sum_sq / (flat as f32) + 1e-6f32).sqrt();
            let mut logits = vec![0.0f32; out_dim];
            for o in 0..out_dim {
                let mut acc = 0.0f32;
                for k in 0..flat {
                    acc += f16_to_f32(src[k]) * inv_rms * weight[o * flat + k];
                }
                logits[o] = acc + bias[o];
            }
            let pre: Vec<f32> = (0..streams)
                .map(|s| f16_to_f32(f32_to_f16(1.0 / (1.0 + (-logits[s]).exp()))))
                .collect();
            let post: Vec<f32> = (0..streams)
                .map(|s| 2.0 / (1.0 + (-logits[streams + s]).exp()))
                .collect();
            let mix: Vec<f32> = if fixed_identity {
                (0..streams * streams)
                    .map(|idx| {
                        if idx / streams == idx % streams {
                            1.0
                        } else {
                            0.0
                        }
                    })
                    .collect()
            } else {
                let mut m = logits[2 * streams..].to_vec();
                for _ in 0..iterations {
                    for i in 0..streams {
                        let mx = (0..streams)
                            .map(|j| m[i * streams + j])
                            .fold(f32::NEG_INFINITY, f32::max);
                        let lse = mx
                            + (0..streams)
                                .map(|j| (m[i * streams + j] - mx).exp())
                                .sum::<f32>()
                                .ln();
                        for j in 0..streams {
                            m[i * streams + j] -= lse;
                        }
                    }
                    for j in 0..streams {
                        let mx = (0..streams)
                            .map(|i| m[i * streams + j])
                            .fold(f32::NEG_INFINITY, f32::max);
                        let lse = mx
                            + (0..streams)
                                .map(|i| (m[i * streams + j] - mx).exp())
                                .sum::<f32>()
                                .ln();
                        for i in 0..streams {
                            m[i * streams + j] -= lse;
                        }
                    }
                }
                m.into_iter().map(f32::exp).collect()
            };

            for s in 0..streams {
                assert!(
                    (h_post[tok * streams + s] - post[s]).abs() < 1e-4,
                    "post mismatch S={streams} fixed={fixed_identity}"
                );
            }
            for idx in 0..streams * streams {
                assert!(
                    (h_mix[tok * streams * streams + idx] - mix[idx]).abs() < 1e-4,
                    "mix mismatch S={streams} fixed={fixed_identity}"
                );
            }
            for d in 0..hidden {
                let mut b_ref = 0.0f32;
                for s in 0..streams {
                    b_ref += pre[s] * f16_to_f32(src[s * hidden + d]);
                }
                let got = f16_to_f32(h_branch_out[tok * hidden + d]);
                assert!(
                    (got - b_ref * pre_scale).abs() < 2e-3,
                    "branch_out mismatch: got={got} ref={b_ref}"
                );

                let br = f16_to_f32(branch_in_f16[tok * hidden + d]);
                let mut leave_sum = 0.0f32;
                for i in 0..streams {
                    let mut mixed = 0.0f32;
                    for j in 0..streams {
                        mixed += mix[i * streams + j] * f16_to_f32(src[j * hidden + d]);
                    }
                    let upd = mixed + post[i] * br;
                    if !with_leave {
                        let got_r = f16_to_f32(h_res_out[(tok * streams + i) * hidden + d]);
                        assert!(
                            (got_r - upd).abs() < 2e-3,
                            "res_out mismatch: got={got_r} ref={upd}"
                        );
                    }
                    leave_sum += upd;
                }
                if with_leave {
                    let got_l = f16_to_f32(h_leave[tok * hidden + d]);
                    assert!(
                        (got_l - leave_sum / (streams as f32)).abs() < 2e-3,
                        "leave mismatch: got={got_l} ref={}",
                        leave_sum / (streams as f32)
                    );
                }
            }
        }
    }
}
