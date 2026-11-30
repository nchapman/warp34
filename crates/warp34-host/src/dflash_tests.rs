use super::*;
use crate::cuda::{CublasHandle, CudaDevice, CudaStream};

fn f32_to_bf16_rn(val: f32) -> u16 {
    let bits = val.to_bits();
    let lsb = (bits >> 16) & 1;
    (bits.wrapping_add(0x7FFF + lsb) >> 16) as u16
}

fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

#[test]
fn dflash_confidence_gate_truncates_low_prob_tail_and_cum_prob() {
    // 1. Marginal drop at j = 2 truncates tail:
    //    confs = [0.90, 0.85, 0.50, 0.95] -> cum = [0.90, 0.765, 0.382] -> keeps len = 2.
    let mut path = vec![10, 20, 30, 40];
    let confs = vec![0.90, 0.85, 0.50, 0.95];
    DFlash2Rank::truncate_path_by_step_confidences(&mut path, &confs, 7, 0.70, 0.45, false);
    assert_eq!(path, vec![10, 20]);

    // 2. Low-confidence j = 0 (`0.27`) keeps j = 0 (`len = 1`) when `allow_zero_drafts = false`,
    //    and drops all drafts (`len = 0`) when `allow_zero_drafts = true` (TP=1 offloaded MoE).
    let mut uncertain_first = vec![10, 20, 30, 40];
    let uncertain_confs = vec![0.27, 0.95, 0.95, 0.95];
    DFlash2Rank::truncate_path_by_step_confidences(
        &mut uncertain_first,
        &uncertain_confs,
        7,
        0.70,
        0.45,
        false,
    );
    assert_eq!(uncertain_first, vec![10]);

    let mut zero_draft = vec![10, 20, 30, 40];
    DFlash2Rank::truncate_path_by_step_confidences(
        &mut zero_draft,
        &uncertain_confs,
        7,
        0.0,
        0.70,
        true,
    );
    assert!(zero_draft.is_empty());

    let mut chain_draft = vec![10, 20, 30, 40];
    let chain_confs = vec![0.92, 0.85, 0.85, 0.99];
    // cum = [0.92, 0.782, 0.6647 (< 0.70)] -> keeps 2 drafts
    DFlash2Rank::truncate_path_by_step_confidences(
        &mut chain_draft,
        &chain_confs,
        7,
        0.0,
        0.70,
        true,
    );
    assert_eq!(chain_draft, vec![10, 20]);

    // AVX-512 TP=1 gate `(7, 0.35, 0.35, true)` drops uncertain j = 0 (`0.27 < 0.35`)
    // while retaining multi-step confident chains (`cum = 0.658 >= 0.35`).
    let mut avx512_zero = vec![10, 20, 30, 40];
    DFlash2Rank::truncate_path_by_step_confidences(
        &mut avx512_zero,
        &uncertain_confs,
        7,
        0.35,
        0.35,
        true,
    );
    assert!(avx512_zero.is_empty());

    let mut avx512_chain = vec![10, 20, 30, 40];
    DFlash2Rank::truncate_path_by_step_confidences(
        &mut avx512_chain,
        &chain_confs,
        7,
        0.35,
        0.35,
        true,
    );
    assert_eq!(avx512_chain, vec![10, 20, 30, 40]);

    // 3. When all positions remain above both step and cumulative floors, caps at `max_draft`.
    let mut high = vec![10, 20, 30, 40, 50, 60, 70];
    let high_confs = vec![0.99; 7];
    DFlash2Rank::truncate_path_by_step_confidences(&mut high, &high_confs, 6, 0.70, 0.45, false);
    assert_eq!(high.len(), 6);
}

#[test]
fn bf16_marlin_u4b8_and_hadamard_match_reference() {
    let dev = CudaDevice::set_current(0).unwrap();
    let stream = CudaStream::new(0).unwrap();
    let blas = CublasHandle::new(&stream).unwrap();
    let ex = stream.exec(0, 0);

    let (m, n, k, gs) = (8usize, 128usize, 256usize, 64usize);
    let num_groups = k / gs;
    let packed: Vec<u32> = (0..(n * (k / 8)))
        .map(|i| {
            let mut w = 0u32;
            for b in 0..8 {
                let q = ((i * 13 + b * 7 + 3) % 16) as u32;
                w |= q << (b * 4);
            }
            w
        })
        .collect();
    let scales: Vec<u16> = (0..(n * num_groups))
        .map(|i| f32_to_bf16_rn(0.015625 * (1.0 + ((i * 11 + 5) % 17) as f32 * 0.125)))
        .collect();

    let mut w_deq_bf16 = vec![0u16; n * k];
    for r in 0..n {
        for c_word in 0..(k / 8) {
            let w = packed[r * (k / 8) + c_word];
            let col0 = c_word * 8;
            let s = bf16_to_f32(scales[r * num_groups + col0 / gs]);
            for b in 0..8 {
                let q = ((w >> (b * 4)) & 0xF) as i32 - 8;
                w_deq_bf16[r * k + col0 + b] = f32_to_bf16_rn((q as f32) * s);
            }
        }
    }

    let x_host: Vec<u16> = (0..(m * k))
        .map(|i| f32_to_bf16_rn((((i * 17 + 5) % 97) as f32 - 48.0) * 0.03125))
        .collect();
    let mut x_had_cpu = vec![0u16; m * k];
    for r in 0..m {
        for blk in (0..k).step_by(64) {
            let mut v: Vec<f32> = (0..64)
                .map(|j| bf16_to_f32(x_host[r * k + blk + j]))
                .collect();
            let mut h_step = 1usize;
            while h_step < 64 {
                for i0 in (0..64).step_by(h_step * 2) {
                    for j in i0..(i0 + h_step) {
                        let (a, b) = (v[j], v[j + h_step]);
                        v[j] = a + b;
                        v[j + h_step] = a - b;
                    }
                }
                h_step *= 2;
            }
            for j in 0..64 {
                x_had_cpu[r * k + blk + j] = f32_to_bf16_rn(v[j] * 0.125);
            }
        }
    }

    let x_dev = DeviceBuffer::alloc(0, m * k * 2).unwrap();
    x_dev.copy_from_host(&x_host, &stream).unwrap();
    let x_had_dev = DeviceBuffer::alloc(0, m * k * 2).unwrap();
    // SAFETY: x_dev and x_had_dev are valid BF16 device buffers of m * k elements on stream.
    let rc = unsafe {
        ffi::warp34_block_hadamard_bf16(
            &ex,
            x_dev.addr() as *const c_void,
            x_had_dev.addr() as *mut c_void,
            m as i32,
            k as i32,
            k as i32,
            64,
        )
    };
    assert_eq!(rc, 0);
    let mut x_had_gpu = vec![0u16; m * k];
    x_had_dev.copy_to_host(&mut x_had_gpu, &stream).unwrap();
    assert_eq!(x_had_gpu, x_had_cpu);

    let w_deq_dev = DeviceBuffer::alloc(0, n * k * 2).unwrap();
    w_deq_dev.copy_from_host(&w_deq_bf16, &stream).unwrap();
    let y_cublas_deq = DeviceBuffer::alloc(0, m * n * 2).unwrap();
    blas.gemm_bf16(
        x_had_dev.addr(),
        w_deq_dev.addr(),
        y_cublas_deq.addr(),
        m as i32,
        n as i32,
        k as i32,
    )
    .unwrap();

    let tmp_p = DeviceBuffer::alloc(0, packed.len() * 4).unwrap();
    tmp_p.copy_from_host(&packed, &stream).unwrap();
    let w_marlin = DeviceBuffer::alloc(0, packed.len() * 4).unwrap();
    // SAFETY: tmp_p and w_marlin are valid u32 device buffers for [n, k/8] -> Marlin layout.
    let rc = unsafe {
        ffi::warp34_marlin_repack_int4(
            &ex,
            tmp_p.addr() as *const u32,
            w_marlin.addr() as *mut u32,
            k as i64,
            n as i64,
        )
    };
    assert_eq!(rc, 0);
    let perm_s = marlin_permute_scales_from_n_major(&scales, k, n, gs);
    let s_marlin = DeviceBuffer::alloc(0, perm_s.len() * 2).unwrap();
    s_marlin.copy_from_host(&perm_s, &stream).unwrap();
    let ws_bytes = dev.props().unwrap().marlin_workspace_bytes();
    let ws = DeviceBuffer::alloc(0, ws_bytes).unwrap();
    ws.copy_from_host(&vec![0u8; ws_bytes], &stream).unwrap();
    let y_marlin = DeviceBuffer::alloc(0, m * n * 2).unwrap();
    // SAFETY: x_had_dev, w_marlin, s_marlin, y_marlin, and ws are valid device buffers on stream.
    let rc = unsafe {
        ffi::warp34_marlin_gemm_bf16u4(
            &ex,
            x_had_dev.addr() as *const c_void,
            w_marlin.addr() as *const c_void,
            s_marlin.addr() as *const c_void,
            y_marlin.addr() as *mut c_void,
            ws.addr() as *mut i32,
            m as i64,
            n as i64,
            k as i64,
            (ws_bytes / 4) as i64,
            4,
        )
    };
    assert_eq!(rc, 0);

    let mut h_marlin = vec![0u16; m * n];
    let mut h_deq = vec![0u16; m * n];
    y_marlin.copy_to_host(&mut h_marlin, &stream).unwrap();
    y_cublas_deq.copy_to_host(&mut h_deq, &stream).unwrap();

    let (mut err, mut nrm) = (0.0f64, 0.0f64);
    for (&x, &y) in h_marlin.iter().zip(h_deq.iter()) {
        let (xf, yf) = (bf16_to_f32(x) as f64, bf16_to_f32(y) as f64);
        err += (xf - yf).powi(2);
        nrm += yf.powi(2);
    }
    let rel_l2 = (err / nrm).sqrt();
    assert!(rel_l2 < 2e-3, "marlin_vs_deq={rel_l2}");
}

#[test]
fn test_dflash2_bf16u8_and_null_mlp_tap_gpu() {
    use crate::cuda::{f16_to_f32, f32_to_bf16, f32_to_f16};
    let dev = CudaDevice::set_current(0).unwrap();
    let stream = CudaStream::new(0).unwrap();
    let cublas = CublasHandle::new(&stream).unwrap();
    let ex = stream.exec(0, 0);

    // 1. Verify warp34_tap_add_f16_to_bf16 with mlp_f16 == nullptr writes single-stream FP16->BF16.
    let (rows, h, total_taps, slot) = (3usize, 64usize, 5usize, 4usize);
    let src_f16: Vec<u16> = (0..rows * h)
        .map(|i| f32_to_f16(((i as f32 * 0.13).sin()) * 2.0))
        .collect();
    let src_dev = DeviceBuffer::alloc(0, src_f16.len() * 2).unwrap();
    src_dev.copy_from_host(&src_f16, &stream).unwrap();
    let dst_dev = DeviceBuffer::alloc(0, rows * total_taps * h * 2).unwrap();
    dst_dev
        .copy_from_host(&vec![0u16; rows * total_taps * h], &stream)
        .unwrap();
    // SAFETY: src_dev and dst_dev are valid device buffers sized for rows * h and rows * total_taps * h.
    let rc = unsafe {
        ffi::warp34_tap_add_f16_to_bf16(
            &ex,
            src_dev.addr() as *const c_void,
            core::ptr::null(),
            dst_dev.addr() as *mut c_void,
            rows as i32,
            h as i32,
            (total_taps * h) as i32,
            (slot * h) as i32,
        )
    };
    assert_eq!(rc, 0);
    let mut dst_host = vec![0u16; rows * total_taps * h];
    dst_dev.copy_to_host(&mut dst_host, &stream).unwrap();
    for r in 0..rows {
        for c in 0..h {
            let expected = f32_to_bf16(f16_to_f32(src_f16[r * h + c]));
            let got = dst_host[r * total_taps * h + slot * h + c];
            assert_eq!(got, expected, "null-mlp tap mismatch at ({r}, {c})");
        }
    }

    // 2. Verify warp34_marlin_repack_int8 + warp34_marlin_gemm_bf16u8 parity against cuBLAS BF16.
    let (m, n, k, gs) = (8usize, 128usize, 256usize, 64usize);
    let mut x_bf16 = vec![0u16; m * k];
    for (i, v) in x_bf16.iter_mut().enumerate() {
        *v = f32_to_bf16(((i as f32 * 0.17).sin() + (i as f32 * 0.05).cos()) * 0.5);
    }
    let groups = k / gs;
    let mut packed = vec![0u32; n * (k / 4)];
    let mut scales = vec![0u16; n * groups];
    let mut w_deq = vec![0u16; n * k];
    for row in 0..n {
        for g in 0..groups {
            let sc_f32 = 0.01 + ((row * 7 + g * 3) % 11) as f32 * 0.002;
            let sc_bf = f32_to_bf16(sc_f32);
            let sc = bf16_to_f32(sc_bf);
            scales[row * groups + g] = sc_bf;
            for j in 0..gs {
                let col = g * gs + j;
                let q = (((row * 13 + col * 5) % 200) as i32) - 100;
                let u = (q + 128) as u32;
                let word = row * (k / 4) + col / 4;
                packed[word] |= (u & 0xff) << ((col % 4) * 8);
                w_deq[row * k + col] = f32_to_bf16(q as f32 * sc);
            }
        }
    }
    let x_dev = DeviceBuffer::alloc(0, m * k * 2).unwrap();
    x_dev.copy_from_host(&x_bf16, &stream).unwrap();
    let w_deq_dev = DeviceBuffer::alloc(0, n * k * 2).unwrap();
    w_deq_dev.copy_from_host(&w_deq, &stream).unwrap();
    let y_ref = DeviceBuffer::alloc(0, m * n * 2).unwrap();
    cublas
        .gemm_bf16(
            x_dev.addr(),
            w_deq_dev.addr(),
            y_ref.addr(),
            m as i32,
            n as i32,
            k as i32,
        )
        .unwrap();

    let p_dev = DeviceBuffer::alloc(0, packed.len() * 4).unwrap();
    p_dev.copy_from_host(&packed, &stream).unwrap();
    let w_marlin = DeviceBuffer::alloc(0, packed.len() * 4).unwrap();
    // SAFETY: p_dev and w_marlin are valid device allocations of packed.len() u32s.
    let rc = unsafe {
        ffi::warp34_marlin_repack_int8(
            &ex,
            p_dev.addr() as *const u32,
            w_marlin.addr() as *mut u32,
            k as i64,
            n as i64,
        )
    };
    assert_eq!(rc, 0);
    let perm_s = marlin_permute_scales_from_n_major(&scales, k, n, gs);
    let s_marlin = DeviceBuffer::alloc(0, perm_s.len() * 2).unwrap();
    s_marlin.copy_from_host(&perm_s, &stream).unwrap();
    let ws_bytes = dev.props().unwrap().marlin_workspace_bytes();
    let ws = DeviceBuffer::alloc(0, ws_bytes).unwrap();
    ws.copy_from_host(&vec![0u8; ws_bytes], &stream).unwrap();
    let y_marlin = DeviceBuffer::alloc(0, m * n * 2).unwrap();
    // SAFETY: x_dev, w_marlin, s_marlin, y_marlin, and ws are valid device buffers on stream.
    let rc = unsafe {
        ffi::warp34_marlin_gemm_bf16u8(
            &ex,
            x_dev.addr() as *const c_void,
            w_marlin.addr() as *const c_void,
            s_marlin.addr() as *const c_void,
            y_marlin.addr() as *mut c_void,
            ws.addr() as *mut i32,
            m as i64,
            n as i64,
            k as i64,
            (ws_bytes / 4) as i64,
            (gs / 16) as i32,
        )
    };
    assert_eq!(rc, 0);

    let mut h_marlin = vec![0u16; m * n];
    let mut h_ref = vec![0u16; m * n];
    y_marlin.copy_to_host(&mut h_marlin, &stream).unwrap();
    y_ref.copy_to_host(&mut h_ref, &stream).unwrap();
    let (mut err, mut nrm) = (0.0f64, 0.0f64);
    for (&x, &y) in h_marlin.iter().zip(h_ref.iter()) {
        let (xf, yf) = (bf16_to_f32(x) as f64, bf16_to_f32(y) as f64);
        err += (xf - yf).powi(2);
        nrm += yf.powi(2);
    }
    let rel_l2 = (err / nrm).sqrt();
    assert!(rel_l2 < 2e-3, "marlin_bf16u8_vs_ref={rel_l2}");
}

#[cfg(feature = "cuda")]
#[test]
fn test_dflash2_rms_norm_bf16_cta4w_gpu() {
    use crate::cuda::{CudaDevice, CudaStream, DeviceBuffer};
    use std::ffi::c_void;
    use warp34_kernels::ffi;

    let f32_to_bf16 = |v: f32| -> u16 {
        (v.to_bits().wrapping_add(0x7fff + ((v.to_bits() >> 16) & 1)) >> 16) as u16
    };
    let bf16_to_f32 = |h: u16| -> f32 { f32::from_bits((h as u32) << 16) };

    let _dev = CudaDevice::set_current(0).unwrap();
    let stream = CudaStream::new(0).unwrap();
    let ex = stream.exec(0, 0);
    let rows = 8usize;
    let eps = 1e-6f32;

    for &hidden in &[4096usize, 5120usize] {
        let x_bf16: Vec<u16> = (0..rows * hidden)
            .map(|i| f32_to_bf16(((i % 97) as f32 - 48.0) * 0.03125))
            .collect();
        let r_init_bf16: Vec<u16> = (0..rows * hidden)
            .map(|i| f32_to_bf16((((i * 7) % 61) as f32 - 30.0) * 0.025))
            .collect();
        let w_bf16: Vec<u16> = (0..hidden)
            .map(|i| f32_to_bf16(0.5 + ((i % 31) as f32) * 0.03))
            .collect();

        let x_dev = DeviceBuffer::alloc(0, x_bf16.len() * 2).unwrap();
        let r_dev = DeviceBuffer::alloc(0, r_init_bf16.len() * 2).unwrap();
        let w_dev = DeviceBuffer::alloc(0, w_bf16.len() * 2).unwrap();
        let y_dev = DeviceBuffer::alloc(0, x_bf16.len() * 2).unwrap();
        x_dev.copy_from_host(&x_bf16, &stream).unwrap();
        w_dev.copy_from_host(&w_bf16, &stream).unwrap();

        for &with_residual in &[false, true] {
            if with_residual {
                r_dev.copy_from_host(&r_init_bf16, &stream).unwrap();
            }
            // SAFETY: x_dev, r_dev, w_dev, y_dev are 256B-aligned device buffers of rows*hidden bf16s.
            let rc = unsafe {
                ffi::warp34_rms_norm_bf16(
                    &ex,
                    x_dev.addr() as *const c_void,
                    if with_residual {
                        r_dev.addr() as *mut c_void
                    } else {
                        std::ptr::null_mut()
                    },
                    w_dev.addr() as *const c_void,
                    y_dev.addr() as *mut c_void,
                    rows as i32,
                    hidden as i32,
                    eps,
                )
            };
            assert_eq!(rc, 0, "hidden={hidden} with_residual={with_residual}");

            let mut y_host = vec![0u16; rows * hidden];
            let mut r_host = vec![0u16; rows * hidden];
            y_dev.copy_to_host(&mut y_host, &stream).unwrap();
            if with_residual {
                r_dev.copy_to_host(&mut r_host, &stream).unwrap();
            }

            let mut max_abs_y = 0.0f32;
            let mut max_abs_r = 0.0f32;
            for row in 0..rows {
                let mut vals = vec![0.0f32; hidden];
                let mut sq = 0.0f64;
                for (c, slot) in vals.iter_mut().enumerate() {
                    let idx = row * hidden + c;
                    let mut v = bf16_to_f32(x_bf16[idx]);
                    if with_residual {
                        v += bf16_to_f32(r_init_bf16[idx]);
                        max_abs_r = max_abs_r.max((bf16_to_f32(r_host[idx]) - v).abs());
                    }
                    *slot = v;
                    sq += (v as f64) * (v as f64);
                }
                let inv = (1.0 / ((sq / hidden as f64) + eps as f64).sqrt()) as f32;
                for c in 0..hidden {
                    let idx = row * hidden + c;
                    let expected = vals[c] * inv * bf16_to_f32(w_bf16[c]);
                    max_abs_y = max_abs_y.max((bf16_to_f32(y_host[idx]) - expected).abs());
                }
            }
            assert!(
                max_abs_y < 1.5e-2,
                "hidden={hidden} with_residual={with_residual} max_abs_y={max_abs_y}"
            );
            assert!(
                max_abs_r < 1.5e-2,
                "hidden={hidden} with_residual={with_residual} max_abs_r={max_abs_r}"
            );
        }
    }
}

#[test]
fn test_paged_attention_bf16_batched_packed_matches_single_and_respects_sliding_window_gpu() {
    use crate::cache::{KvFormatPolicy, KvPool};

    let _dev = CudaDevice::set_current(0).unwrap();
    let stream = CudaStream::new(0).unwrap();

    let num_q_heads = 16usize;
    let num_kv_heads = 4usize;
    let head_dim = 256usize;
    let block_tokens = 16usize;
    let m = 8usize;
    let ctx_lens = [2100usize, 2116usize];
    let max_seq = 2128usize;
    let pages_per_req = max_seq.div_ceil(block_tokens);

    let mut kv = KvPool::new(
        0,
        ffi::WARP34_KV_NAMESPACE_DFLASH_DRAFT_CTX,
        &[0],
        num_kv_heads,
        head_dim,
        block_tokens,
        2 * pages_per_req,
        KvFormatPolicy::Bf16,
    )
    .unwrap();
    let layout = kv.layers[0].layout;
    let pages0: Vec<i32> = (0..pages_per_req)
        .map(|_| kv.alloc_page().unwrap())
        .collect();
    let pages1: Vec<i32> = (0..pages_per_req)
        .map(|_| kv.alloc_page().unwrap())
        .collect();

    // Populate K/V with deterministic non-zero BF16 data.
    let total_kv_elems = (2 * pages_per_req) * num_kv_heads * block_tokens * head_dim;
    let mut k_host = vec![0u16; total_kv_elems];
    let mut v_host = vec![0u16; total_kv_elems];
    for (idx, slot) in k_host.iter_mut().enumerate() {
        *slot = f32_to_bf16_rn((((idx * 17 + 3) % 29) as f32 - 14.0) * 0.05);
    }
    for (idx, slot) in v_host.iter_mut().enumerate() {
        *slot = f32_to_bf16_rn(0.5 + (((idx * 31 + 7) % 37) as f32 - 18.0) * 0.05);
    }
    kv.layers[0].k_buf.copy_from_host(&k_host, &stream).unwrap();
    kv.layers[0].v_buf.copy_from_host(&v_host, &stream).unwrap();

    let mut q_host = vec![0u16; 2 * m * num_q_heads * head_dim];
    for (idx, slot) in q_host.iter_mut().enumerate() {
        *slot = f32_to_bf16_rn((((idx * 13 + 5) % 23) as f32 - 11.0) * 0.05);
    }
    let q_dev = DeviceBuffer::alloc(0, q_host.len() * 2).unwrap();
    q_dev.copy_from_host(&q_host, &stream).unwrap();

    let scratch_bytes = 8 * 1024 * 1024;
    let scratch = DeviceBuffer::alloc(0, scratch_bytes).unwrap();
    let ex = stream.exec(scratch.addr(), scratch_bytes);

    let run_attn = |sliding_window: i32, num_reqs: usize, req_idx: usize| -> Vec<u16> {
        let q_start: Vec<i32> = (0..=num_reqs).map(|r| (r * m) as i32).collect();
        let ctx_before: Vec<i32> = if num_reqs == 1 {
            vec![ctx_lens[req_idx] as i32]
        } else {
            ctx_lens.iter().map(|&c| c as i32).collect()
        };
        let seq_after: Vec<i32> = ctx_before.iter().map(|&c| c + m as i32).collect();
        let mut bt = Vec::with_capacity(num_reqs * pages_per_req);
        if num_reqs == 1 {
            bt.extend_from_slice(if req_idx == 0 { &pages0 } else { &pages1 });
        } else {
            bt.extend_from_slice(&pages0);
            bt.extend_from_slice(&pages1);
        }
        let q_start_dev = DeviceBuffer::alloc(0, q_start.len() * 4).unwrap();
        let ctx_dev = DeviceBuffer::alloc(0, ctx_before.len() * 4).unwrap();
        let seq_dev = DeviceBuffer::alloc(0, seq_after.len() * 4).unwrap();
        let bt_dev = DeviceBuffer::alloc(0, bt.len() * 4).unwrap();
        q_start_dev.copy_from_host(&q_start, &stream).unwrap();
        ctx_dev.copy_from_host(&ctx_before, &stream).unwrap();
        seq_dev.copy_from_host(&seq_after, &stream).unwrap();
        bt_dev.copy_from_host(&bt, &stream).unwrap();

        let total_tokens = num_reqs * m;
        let out_dev = DeviceBuffer::alloc(0, total_tokens * num_q_heads * head_dim * 2).unwrap();
        // Pre-fill output with a distinct sentinel so skipped/unwritten requests fail loudly.
        let sentinel = vec![f32_to_bf16_rn(-7.5); total_tokens * num_q_heads * head_dim];
        out_dev.copy_from_host(&sentinel, &stream).unwrap();
        let q_ptr = q_dev.addr()
            + if num_reqs == 1 && req_idx == 1 {
                (m * num_q_heads * head_dim * 2) as u64
            } else {
                0
            };
        let batch = ffi::Warp34AttentionBatch {
            query_start_loc: q_start_dev.addr() as *const i32,
            context_lens_before: ctx_dev.addr() as *const i32,
            seq_lens_after: seq_dev.addr() as *const i32,
            block_tables: bt_dev.addr() as *const i32,
            write_slot_mapping: core::ptr::null(),
            valid_token_mask: core::ptr::null(),
            valid_req_mask: core::ptr::null(),
            num_reqs: num_reqs as i32,
            total_tokens: total_tokens as i32,
            max_blocks_per_req: pages_per_req as i32,
            max_q_len: m as i32,
            max_seq_len: max_seq as i32,
            sliding_window,
            mask_mode: ffi::WARP34_ATTN_MASK_NONCAUSAL_WINDOW,
            sm_scale: 1.0 / (head_dim as f32).sqrt(),
            reserved: 0,
        };
        // SAFETY: all device buffers match the batch descriptor dimensions on `stream`.
        let rc = unsafe {
            ffi::warp34_paged_attention_bf16(
                &ex,
                &layout,
                &batch,
                q_ptr as *const c_void,
                out_dev.addr() as *mut c_void,
                num_q_heads as i32,
            )
        };
        assert_eq!(rc, 0);
        let mut out_host = vec![0u16; total_tokens * num_q_heads * head_dim];
        out_dev.copy_to_host(&mut out_host, &stream).unwrap();
        stream.synchronize().unwrap();
        out_host
    };

    for &win in &[2048i32, 0i32] {
        let single0 = run_attn(win, 1, 0);
        let single1 = run_attn(win, 1, 1);
        let batched = run_attn(win, 2, 0);
        let req_elems = m * num_q_heads * head_dim;
        for (req_i, expected) in [(&single0, 0usize), (&single1, 1usize)] {
            let mut max_abs = 0.0f32;
            for j in 0..req_elems {
                let a = bf16_to_f32(req_i[j]);
                let b = bf16_to_f32(batched[expected * req_elems + j]);
                max_abs = max_abs.max((a - b).abs());
            }
            assert!(
                max_abs < 1.5e-2,
                "batched packed BF16 mismatch win={win} req={expected} max_abs={max_abs}"
            );
        }
    }

    // Mutate KV at logical position 0 of req 0 (outside the 2048-token window at ctx=2100):
    // sliding_window=2048 must remain bit-identical, while sliding_window=0 (full_attention) must change.
    let sliding_before = run_attn(2048, 2, 0);
    let full_before = run_attn(0, 2, 0);
    let page0 = pages0[0] as usize;
    for h in 0..num_kv_heads {
        let base = ((page0 * num_kv_heads + h) * block_tokens) * head_dim;
        for d in 0..head_dim {
            v_host[base + d] = f32_to_bf16_rn(4.0);
            k_host[base + d] = f32_to_bf16_rn(4.0);
        }
    }
    kv.layers[0].k_buf.copy_from_host(&k_host, &stream).unwrap();
    kv.layers[0].v_buf.copy_from_host(&v_host, &stream).unwrap();
    let sliding_after = run_attn(2048, 2, 0);
    let full_after = run_attn(0, 2, 0);
    assert_eq!(
        sliding_before, sliding_after,
        "sliding_window=2048 must ignore position 0 when ctx_len=2100"
    );
    assert_ne!(
        full_before, full_after,
        "sliding_window=0 (full_attention) must attend to position 0 when ctx_len=2100"
    );
}
