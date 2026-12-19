use super::*;

#[test]
fn test_f16_f32_conversions_and_specials() {
    // Zero and negative zero
    assert_eq!(f16_to_f32(0x0000), 0.0);
    assert_eq!(f16_to_f32(0x8000), -0.0);
    assert_eq!(f32_to_f16(0.0), 0x0000);
    assert_eq!(f32_to_f16(-0.0), 0x8000);

    // Exact powers of 2
    assert_eq!(f16_to_f32(f32_to_f16(1.0)), 1.0);
    assert_eq!(f16_to_f32(f32_to_f16(-1.0)), -1.0);
    assert_eq!(f16_to_f32(f32_to_f16(0.5)), 0.5);
    assert_eq!(f16_to_f32(f32_to_f16(2.0)), 2.0);

    // Max representable FP16: 65504.0
    assert_eq!(f16_to_f32(0x7bff), 65504.0);
    assert_eq!(f32_to_f16(65504.0), 0x7bff);

    // Infinities
    assert_eq!(f16_to_f32(0x7c00), f32::INFINITY);
    assert_eq!(f16_to_f32(0xfc00), f32::NEG_INFINITY);
    assert_eq!(f32_to_f16(f32::INFINITY), 0x7c00);
    assert_eq!(f32_to_f16(f32::NEG_INFINITY), 0xfc00);

    // NaN
    assert!(f16_to_f32(0x7e00).is_nan());
    let nan_f16 = f32_to_f16(f32::NAN);
    assert_eq!(nan_f16 & 0x7c00, 0x7c00);
    assert_ne!(nan_f16 & 0x03ff, 0);
}

#[test]
fn test_bf16_f32_conversions() {
    assert_eq!(bf16_to_f32(0x0000), 0.0);
    assert_eq!(bf16_to_f32(f32_to_bf16(1.0)), 1.0);
    assert_eq!(bf16_to_f32(f32_to_bf16(-2.5)), -2.5);

    // Overflow of FP16 (e.g. 70000.0) is preserved in BF16!
    let big = 70000.0f32;
    let big_bf16 = f32_to_bf16(big);
    let roundtrip = bf16_to_f32(big_bf16);
    assert!((roundtrip - big).abs() / big < 0.01);

    // Verify SIMD slice conversions (`f16_to_f32_slice`, `f32_to_f16_slice`,
    // `bf16_to_f16_slice_inplace`) match scalar conversions across all finite values
    // plus unaligned tail lengths.
    let finite_f16: Vec<u16> = (0..=u16::MAX)
        .filter(|&v| v & 0x7c00 != 0x7c00 || v & 0x03ff == 0)
        .collect();
    let mut f32_simd = vec![0.0f32; finite_f16.len()];
    f16_to_f32_slice(&finite_f16, &mut f32_simd);
    let f32_scalar: Vec<f32> = finite_f16.iter().copied().map(f16_to_f32).collect();
    assert_eq!(
        f32_simd.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        f32_scalar.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
    );

    let mut f16_roundtrip = vec![0u16; f32_simd.len()];
    f32_to_f16_slice(&f32_simd, &mut f16_roundtrip);
    assert_eq!(f16_roundtrip, finite_f16);

    let finite_bf16: Vec<u16> = (0..=u16::MAX)
        .filter(|&v| v & 0x7f80 != 0x7f80 || v & 0x007f == 0)
        .collect();
    let mut bf16_simd = finite_bf16.clone();
    bf16_to_f16_slice_inplace(&mut bf16_simd);
    let bf16_scalar: Vec<u16> = finite_bf16.iter().copied().map(bf16_to_f16).collect();
    assert_eq!(bf16_simd, bf16_scalar);
}

#[test]
fn test_capacity_planner_budgeting_logic() {
    let total_vram = 24 * 1024 * 1024 * 1024; // 24 GiB
    let free_vram = 22 * 1024 * 1024 * 1024; // 22 GiB
    let weight_arena = 8 * 1024 * 1024 * 1024; // 8 GiB
    let scratch_arena = 1024 * 1024 * 1024; // 1 GiB
    let state_bundle = 512 * 1024 * 1024; // 512 MiB
    let bytes_per_page = 16 * 1024; // 16 KiB

    // Auto page calculation
    let plan = CapacityPlanner::plan(
        total_vram,
        free_vram,
        weight_arena,
        scratch_arena,
        state_bundle,
        bytes_per_page,
        None,
    )
    .unwrap();

    assert!(plan.max_kv_pages_per_layer > 0);
    assert!(plan.headroom_bytes >= MIN_HEADROOM_BYTES);

    // Explicit requested pages exceeding capacity should fail
    let huge_req = plan.max_kv_pages_per_layer + 1_000_000;
    let err = CapacityPlanner::plan(
        total_vram,
        free_vram,
        weight_arena,
        scratch_arena,
        state_bundle,
        bytes_per_page,
        Some(huge_req),
    );
    assert!(err.is_err());
}

#[cfg(feature = "cuda")]
#[test]
fn test_prefill_64q_zero_ulp_parity_across_kv_formats() {
    prefill_variant_fixture(false);
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "GPU microbenchmark; run serially on an idle card with --nocapture"]
fn bench_prefill_query_tiles() {
    prefill_variant_fixture(true);
}

#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
fn run_prefill_tile_benchmark(
    ex: &Warp34Exec,
    stream: &CudaStream,
    arena: &mut DeviceArena,
    layout: &Warp34KvLayerLayout,
    write_batch: &Warp34AttentionBatch,
    block_table_host: &[i32],
    num_pages: usize,
    q_dev: u64,
    out_128q_addr: u64,
    fmt: i32,
) {
    // Repeated physical pages isolate tile compute/dequant costs without a model.
    // End-to-end cold-prefill benchmarks separately measure real HBM working sets.
    let table: Vec<i32> = (0..4096).map(|i| block_table_host[i % num_pages]).collect();
    let pages = arena.upload_slice(&table, stream).unwrap();
    for heads in [16, 24] {
        for (queries, context) in [(256, 8192), (1024, 8192), (1024, 64512)] {
            let starts = arena.upload_slice(&[0i32, queries], stream).unwrap();
            let ctx = arena.upload_slice(&[context], stream).unwrap();
            let seq = arena.upload_slice(&[context + queries], stream).unwrap();
            let batch = Warp34AttentionBatch {
                query_start_loc: starts as *const i32,
                context_lens_before: ctx as *const i32,
                seq_lens_after: seq as *const i32,
                block_tables: pages as *const i32,
                write_slot_mapping: core::ptr::null(),
                total_tokens: queries,
                max_blocks_per_req: 4096,
                max_q_len: queries,
                max_seq_len: context + queries,
                ..*write_batch
            };
            for variant in [1, 2] {
                let invoke = || {
                    check_rc(
                        // SAFETY: `q_dev`, `out_128q_addr`, `layout`, and `batch` pointers
                        // live in `arena`/`k_pool`/`v_pool` for the duration of the test.
                        unsafe {
                            ffi::warp34_paged_attention_f16_force_kernel_for_test(
                                ex,
                                layout,
                                &batch,
                                q_dev as *const c_void,
                                out_128q_addr as *mut c_void,
                                heads,
                                variant,
                            )
                        },
                        "prefill tile benchmark",
                    )
                    .unwrap();
                };
                invoke();
                stream.synchronize().unwrap();
                let start = CudaEvent::new(0, true).unwrap();
                let end = CudaEvent::new(0, true).unwrap();
                start.record(stream).unwrap();
                for _ in 0..5 {
                    invoke();
                }
                end.record(stream).unwrap();
                stream.synchronize().unwrap();
                eprintln!(
                    "tile_bench fmt={fmt} heads={heads} q={queries} ctx={context} rows={} ms={:.4}",
                    if variant == 1 { 64 } else { 128 },
                    start.elapsed_ms(&end).unwrap() / 5.0
                );
            }
        }
    }
}

#[cfg(feature = "cuda")]
fn prefill_variant_fixture(benchmark: bool) {
    let _dev = CudaDevice::set_current(0).unwrap();
    let stream = CudaStream::new(0).unwrap();
    let mut arena = DeviceArena::new(0, 64 * 1024 * 1024).unwrap();
    let ex = stream.exec(arena.buf.addr(), 4 * 1024 * 1024);
    let _ = arena.alloc_aligned(4 * 1024 * 1024).unwrap();

    let num_pages = 32usize;
    let kv_heads = 4usize;
    let head_dim = 256usize;
    let max_tokens = num_pages * 16; // 512

    // Deterministic pseudo-random FP16 inputs for Q, K, and V across 512 tokens.
    let mut rng = 0x9E37_79B9_7F4A_7C15u64;
    let mut next_f16 = || -> u16 {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        let val = ((rng & 0xFFFF) as f32 / 65535.0 - 0.5) * 1.5;
        f32_to_f16(val)
    };

    let max_q_heads = 24usize;
    let query_capacity = if benchmark { 1024 } else { max_tokens };
    let q_host: Vec<u16> = (0..query_capacity * max_q_heads * head_dim)
        .map(|_| next_f16())
        .collect();
    let k_host: Vec<u16> = (0..max_tokens * kv_heads * head_dim)
        .map(|_| next_f16())
        .collect();
    let v_host: Vec<u16> = (0..max_tokens * kv_heads * head_dim)
        .map(|_| next_f16())
        .collect();

    let q_dev = arena.upload_slice(&q_host, &stream).unwrap();
    let k_in_dev = arena.upload_slice(&k_host, &stream).unwrap();
    let v_in_dev = arena.upload_slice(&v_host, &stream).unwrap();
    let out_16q = DeviceBuffer::alloc(0, query_capacity * max_q_heads * head_dim * 2).unwrap();
    let out_64q = DeviceBuffer::alloc(0, query_capacity * max_q_heads * head_dim * 2).unwrap();
    let out_128q = DeviceBuffer::alloc(0, query_capacity * max_q_heads * head_dim * 2).unwrap();

    // Permuted page table to exercise non-contiguous physical page lookups.
    let block_table_host: Vec<i32> = (0..num_pages as i32)
        .map(|i| (i * 7 + 3) % (num_pages as i32))
        .collect();
    let block_table_dev = arena.upload_slice(&block_table_host, &stream).unwrap();
    let write_slots_host: Vec<i32> = (0..max_tokens)
        .map(|t| block_table_host[t / 16] * 16 + (t % 16) as i32)
        .collect();
    let write_slots_dev = arena.upload_slice(&write_slots_host, &stream).unwrap();

    let supports_fp8_kv = _dev.props().unwrap().supports_fp8_kv();
    let mut formats = vec![
        (
            ffi::WARP34_KV_FORMAT_FP16,
            ffi::WARP34_KV_TRANSFORM_IDENTITY,
            512usize,
        ),
        (
            ffi::WARP34_KV_FORMAT_Q8_0,
            ffi::WARP34_KV_TRANSFORM_RADEMACHER_WHT256,
            272usize,
        ),
        (
            ffi::WARP34_KV_FORMAT_TQ4,
            ffi::WARP34_KV_TRANSFORM_RADEMACHER_WHT256,
            132usize,
        ),
    ];
    if supports_fp8_kv {
        formats.push((
            ffi::WARP34_KV_FORMAT_FP8_E4M3,
            ffi::WARP34_KV_TRANSFORM_IDENTITY,
            264usize,
        ));
        formats.push((
            ffi::WARP34_KV_FORMAT_FP8_E4M3,
            ffi::WARP34_KV_TRANSFORM_RADEMACHER_WHT256,
            264usize,
        ));
    } else {
        let Err(err) = crate::cache::KvPool::new(
            0,
            ffi::WARP34_KV_NAMESPACE_TARGET_FULL_ATTN,
            &[0],
            1,
            256,
            16,
            2,
            crate::cache::KvFormatPolicy::Fp8,
        ) else {
            panic!("KvFormatPolicy::Fp8 must be rejected on < sm_89");
        };
        assert!(err.to_string().contains("sm_89+"), "unexpected err: {err}");
    }

    for (fmt, transform, row_bytes) in formats {
        let pool_bytes = num_pages * kv_heads * 16 * row_bytes;
        let k_pool = DeviceBuffer::alloc(0, pool_bytes).unwrap();
        let v_pool = DeviceBuffer::alloc(0, pool_bytes).unwrap();
        let layout = Warp34KvLayerLayout {
            k_base: k_pool.addr(),
            v_base: v_pool.addr(),
            k_page_stride_bytes: (kv_heads * 16 * row_bytes) as u64,
            v_page_stride_bytes: (kv_heads * 16 * row_bytes) as u64,
            k_head_stride_bytes: (16 * row_bytes) as u64,
            v_head_stride_bytes: (16 * row_bytes) as u64,
            k_token_stride_bytes: row_bytes as u64,
            v_token_stride_bytes: row_bytes as u64,
            namespace_id: ffi::WARP34_KV_NAMESPACE_TARGET_FULL_ATTN,
            layer_id: 0,
            local_kv_heads: kv_heads as i32,
            head_dim: head_dim as i32,
            block_size: 16,
            k_format: fmt,
            v_format: fmt,
            k_transform: transform,
            v_transform: transform,
            reserved: 0,
        };

        // Populate all 512 KV positions via the real warp34_kv_cache_write_strided kernel.
        let q_start_all = arena
            .upload_slice(&[0i32, max_tokens as i32], &stream)
            .unwrap();
        let ctx_zero = arena.upload_slice(&[0i32], &stream).unwrap();
        let seq_all = arena.upload_slice(&[max_tokens as i32], &stream).unwrap();
        let write_batch = Warp34AttentionBatch {
            query_start_loc: q_start_all as *const i32,
            context_lens_before: ctx_zero as *const i32,
            seq_lens_after: seq_all as *const i32,
            block_tables: block_table_dev as *const i32,
            write_slot_mapping: write_slots_dev as *const i32,
            valid_token_mask: core::ptr::null(),
            valid_req_mask: core::ptr::null(),
            num_reqs: 1,
            total_tokens: max_tokens as i32,
            max_blocks_per_req: num_pages as i32,
            max_q_len: max_tokens as i32,
            max_seq_len: max_tokens as i32,
            mask_mode: ffi::WARP34_ATTN_MASK_CAUSAL,
            sliding_window: 0,
            sm_scale: 0.0625,
            reserved: 0,
        };
        check_rc(
            // SAFETY: `k_pool`/`v_pool`, `write_batch` arrays, and `k_in_dev`/`v_in_dev` are
            // live device allocations sized for `max_tokens * kv_heads * head_dim`.
            unsafe {
                ffi::warp34_kv_cache_write(
                    &ex,
                    &layout,
                    &write_batch,
                    k_in_dev as *const c_void,
                    v_in_dev as *const c_void,
                )
            },
            "populate kv pool for 64q test",
        )
        .unwrap();

        if benchmark {
            run_prefill_tile_benchmark(
                &ex,
                &stream,
                &mut arena,
                &layout,
                &write_batch,
                &block_table_host,
                num_pages,
                q_dev,
                out_128q.addr(),
                fmt,
            );
            continue;
        }

        // Test both 9B/35B GQA=4 (16 Q heads) and 27B GQA=6 (24 Q heads),
        // including odd chunk sizes and non-zero prefix offsets.
        for num_q_heads in [16usize, 24usize] {
            for (q_len, ctx_before) in [(64usize, 0usize), (65, 19), (137, 128), (256, 200)] {
                let seq_after = ctx_before + q_len;
                let q_start = arena.upload_slice(&[0i32, q_len as i32], &stream).unwrap();
                let ctx_dev = arena.upload_slice(&[ctx_before as i32], &stream).unwrap();
                let seq_dev = arena.upload_slice(&[seq_after as i32], &stream).unwrap();
                let batch = Warp34AttentionBatch {
                    query_start_loc: q_start as *const i32,
                    context_lens_before: ctx_dev as *const i32,
                    seq_lens_after: seq_dev as *const i32,
                    block_tables: block_table_dev as *const i32,
                    write_slot_mapping: core::ptr::null(),
                    valid_token_mask: core::ptr::null(),
                    valid_req_mask: core::ptr::null(),
                    num_reqs: 1,
                    total_tokens: q_len as i32,
                    max_blocks_per_req: num_pages as i32,
                    max_q_len: q_len as i32,
                    max_seq_len: seq_after as i32,
                    mask_mode: ffi::WARP34_ATTN_MASK_CAUSAL,
                    sliding_window: 0,
                    sm_scale: 0.0625,
                    reserved: 0,
                };
                for (use_64q, dst) in [
                    (0i32, out_16q.addr()),
                    (1i32, out_64q.addr()),
                    (2i32, out_128q.addr()),
                ] {
                    check_rc(
                        // SAFETY: `q_dev`, `dst`, `layout`, and `batch` pointers are live device
                        // buffers sized for `q_len * num_q_heads * head_dim`.
                        unsafe {
                            ffi::warp34_paged_attention_f16_force_kernel_for_test(
                                &ex,
                                &layout,
                                &batch,
                                q_dev as *const c_void,
                                dst as *mut c_void,
                                num_q_heads as i32,
                                use_64q,
                            )
                        },
                        "run 16q vs 64q paged attention",
                    )
                    .unwrap();
                }

                let elems = q_len * num_q_heads * head_dim;
                let mut h16 = vec![0u16; elems];
                let mut h64 = vec![0u16; elems];
                let mut h128 = vec![0u16; elems];
                out_128q.copy_to_host(&mut h128, &stream).unwrap();
                out_16q.copy_to_host(&mut h16, &stream).unwrap();
                out_64q.copy_to_host(&mut h64, &stream).unwrap();
                stream.synchronize().unwrap();
                assert_eq!(
                    h16, h128,
                    "128q mismatch fmt={fmt} heads={num_q_heads} q={q_len} ctx={ctx_before}"
                );
                for idx in 0..elems {
                    assert_eq!(
                        h16[idx], h64[idx],
                        "non-zero ULP mismatch fmt={fmt} q_heads={num_q_heads} q_len={q_len} ctx={ctx_before} idx={idx}: 16q=0x{:04x} vs 64q=0x{:04x}",
                        h16[idx], h64[idx]
                    );
                }
            }

            // Multi-request mixed decode + concurrent prefill (num_reqs = 3: 1 decode + 99 prefill + 156 prefill)
            let q_starts_mr = [0i32, 1, 100, 256];
            let ctx_mr = [143i32, 64, 95];
            let seq_mr = [144i32, 163, 251];
            let max_blk_mr = 16usize;
            let mut bt_mr = Vec::with_capacity(3 * max_blk_mr);
            for r in 0..3usize {
                for p in 0..max_blk_mr {
                    bt_mr.push(((p + r * 5) % num_pages) as i32);
                }
            }
            let q_start_dev = arena.upload_slice(&q_starts_mr, &stream).unwrap();
            let ctx_mr_dev = arena.upload_slice(&ctx_mr, &stream).unwrap();
            let seq_mr_dev = arena.upload_slice(&seq_mr, &stream).unwrap();
            let bt_mr_dev = arena.upload_slice(&bt_mr, &stream).unwrap();
            let mr_batch = Warp34AttentionBatch {
                query_start_loc: q_start_dev as *const i32,
                context_lens_before: ctx_mr_dev as *const i32,
                seq_lens_after: seq_mr_dev as *const i32,
                block_tables: bt_mr_dev as *const i32,
                write_slot_mapping: core::ptr::null(),
                valid_token_mask: core::ptr::null(),
                valid_req_mask: core::ptr::null(),
                num_reqs: 3,
                total_tokens: 256,
                max_blocks_per_req: max_blk_mr as i32,
                max_q_len: 156,
                max_seq_len: 251,
                mask_mode: ffi::WARP34_ATTN_MASK_CAUSAL,
                sliding_window: 0,
                sm_scale: 0.0625,
                reserved: 0,
            };
            for (use_64q, dst) in [
                (0i32, out_16q.addr()),
                (1i32, out_64q.addr()),
                (2i32, out_128q.addr()),
            ] {
                check_rc(
                    // SAFETY: `q_dev`, `dst`, `layout`, and `mr_batch` pointers are live device
                    // buffers sized for `256 * num_q_heads * head_dim`.
                    unsafe {
                        ffi::warp34_paged_attention_f16_force_kernel_for_test(
                            &ex,
                            &layout,
                            &mr_batch,
                            q_dev as *const c_void,
                            dst as *mut c_void,
                            num_q_heads as i32,
                            use_64q,
                        )
                    },
                    "run multi-req 16q vs 64q paged attention",
                )
                .unwrap();
            }
            let elems = 256 * num_q_heads * head_dim;
            let mut h16 = vec![0u16; elems];
            let mut h64 = vec![0u16; elems];
            let mut h128 = vec![0u16; elems];
            out_128q.copy_to_host(&mut h128, &stream).unwrap();
            out_16q.copy_to_host(&mut h16, &stream).unwrap();
            out_64q.copy_to_host(&mut h64, &stream).unwrap();
            stream.synchronize().unwrap();
            assert_eq!(
                h16, h128,
                "multi-req 128q mismatch fmt={fmt} heads={num_q_heads}"
            );
            for idx in 0..elems {
                assert_eq!(
                    h16[idx], h64[idx],
                    "multi-req non-zero ULP mismatch fmt={fmt} q_heads={num_q_heads} idx={idx}: 16q=0x{:04x} vs 64q=0x{:04x}",
                    h16[idx], h64[idx]
                );
            }

            // Skip the middle request entirely and mask rows around tile boundaries.
            // Both kernels must preserve inactive outputs, including all-masked tiles.
            let mut valid_tokens = vec![1u8; 256];
            valid_tokens[100..164].fill(0);
            valid_tokens[255] = 0;
            let valid_tokens_dev = arena.upload_slice(&valid_tokens, &stream).unwrap();
            let valid_reqs_dev = arena.upload_slice(&[1u8, 0, 1], &stream).unwrap();
            let masked_batch = Warp34AttentionBatch {
                valid_token_mask: valid_tokens_dev as *const u8,
                valid_req_mask: valid_reqs_dev as *const u8,
                sliding_window: 33,
                ..mr_batch
            };
            for (variant, dst) in [(0, &out_16q), (2, &out_128q)] {
                dst.copy_from_host(&vec![0x5500u16; elems], &stream)
                    .unwrap();
                check_rc(
                    // SAFETY: `q_dev`, `dst`, `layout`, and `masked_batch` pointers (including
                    // `valid_tokens_dev` and `valid_reqs_dev`) are live device buffers.
                    unsafe {
                        ffi::warp34_paged_attention_f16_force_kernel_for_test(
                            &ex,
                            &layout,
                            &masked_batch,
                            q_dev as *const c_void,
                            dst.addr() as *mut c_void,
                            num_q_heads as i32,
                            variant,
                        )
                    },
                    "masked sliding-window 16q vs 128q",
                )
                .unwrap();
            }
            out_16q.copy_to_host(&mut h16, &stream).unwrap();
            out_128q.copy_to_host(&mut h128, &stream).unwrap();
            stream.synchronize().unwrap();
            assert_eq!(
                h16, h128,
                "masked 128q mismatch fmt={fmt} heads={num_q_heads}"
            );
            for row in 0..256 {
                if (1..100).contains(&row) || valid_tokens[row] == 0 {
                    assert!(
                        h128[row * num_q_heads * head_dim..(row + 1) * num_q_heads * head_dim]
                            .iter()
                            .all(|&v| v == 0x5500)
                    );
                }
            }
        }
    }
}

#[test]
fn test_cuda_error_display_includes_runtime_message_only_for_cuda_codes() {
    let synthetic = CudaError::with_detail(-10, "model loader error", "missing tensor");
    assert_eq!(synthetic.runtime_error_string(), None);
    assert_eq!(
        synthetic.to_string(),
        "CUDA error -10 in model loader error: missing tensor"
    );

    let cublas = CudaError::new(3, "warp34_cublas_create");
    assert_eq!(cublas.runtime_error_string(), None);
    assert_eq!(cublas.to_string(), "CUDA error 3 in warp34_cublas_create");

    #[cfg(feature = "cuda")]
    {
        let oom = CudaError::new(2, "warp34_malloc");
        assert_eq!(oom.runtime_error_string(), Some("out of memory"));
        assert_eq!(
            oom.to_string(),
            "CUDA error 2 (out of memory) in warp34_malloc"
        );
    }
}

#[test]
fn test_device_props_validation_across_30_and_40_series_lineup() {
    // 30-series lineup: RTX 3060 (28 SMs, 3 MiB L2) -> RTX 3090 Ti (84 SMs, 6 MiB L2)
    for (name, sms, l2_mib) in [
        ("NVIDIA GeForce RTX 3060", 28, 3),
        ("NVIDIA GeForce RTX 3090", 82, 6),
        ("NVIDIA GeForce RTX 3090 Ti", 84, 6),
    ] {
        let props = CudaDeviceProps {
            device_id: 0,
            compute_major: 8,
            compute_minor: 6,
            multi_processor_count: sms,
            max_shared_mem_per_block_optin: 101_376,
            max_shared_mem_per_multiprocessor: 102_400,
            l2_cache_bytes: l2_mib * 1024 * 1024,
            persisting_l2_max_bytes: (l2_mib * 3 / 4) * 1024 * 1024,
            name: name.to_string(),
        };
        assert_eq!(props.sm_tag(), "sm_86");
        assert_eq!(
            props.validate_supported().unwrap(),
            CudaArchFamily::AmpereSm86
        );
        assert_eq!(props.marlin_workspace_ints(), (sms as usize) * 64);
        assert_eq!(props.marlin_workspace_bytes(), (sms as usize) * 64 * 4);
    }

    // 40-series lineup: RTX 4060 (24 SMs, 24 MiB L2) -> RTX 4090 (128 SMs, 72 MiB L2) -> L40S (142 SMs, 96 MiB L2)
    for (name, sms, l2_mib) in [
        ("NVIDIA GeForce RTX 4060", 24, 24),
        ("NVIDIA GeForce RTX 4080 SUPER", 80, 64),
        ("NVIDIA GeForce RTX 4090", 128, 72),
        ("NVIDIA L40S", 142, 96),
    ] {
        let props = CudaDeviceProps {
            device_id: 0,
            compute_major: 8,
            compute_minor: 9,
            multi_processor_count: sms,
            max_shared_mem_per_block_optin: 101_376,
            max_shared_mem_per_multiprocessor: 102_400,
            l2_cache_bytes: l2_mib * 1024 * 1024,
            persisting_l2_max_bytes: 50 * 1024 * 1024,
            name: name.to_string(),
        };
        assert_eq!(props.sm_tag(), "sm_89");
        assert_eq!(props.validate_supported().unwrap(), CudaArchFamily::AdaSm89);
        assert_eq!(props.marlin_workspace_ints(), (sms as usize) * 64);
        assert_eq!(props.marlin_workspace_bytes(), (sms as usize) * 64 * 4);
    }

    // Future / larger-SM GPU (> 144 SMs) scales marlin workspace automatically.
    let large_sm_props = CudaDeviceProps {
        device_id: 0,
        compute_major: 9,
        compute_minor: 0,
        multi_processor_count: 160,
        max_shared_mem_per_block_optin: 232_448,
        max_shared_mem_per_multiprocessor: 233_472,
        l2_cache_bytes: 50 * 1024 * 1024,
        persisting_l2_max_bytes: 36 * 1024 * 1024,
        name: "NVIDIA H200".to_string(),
    };
    assert_eq!(
        large_sm_props.validate_supported().unwrap(),
        CudaArchFamily::OtherAmpereOrNewer { major: 9, minor: 0 }
    );
    assert_eq!(large_sm_props.marlin_workspace_ints(), 160 * 64);
    assert_eq!(large_sm_props.marlin_workspace_bytes(), 160 * 64 * 4);

    // A100 datacenter lineup: A100 40GB / 80GB (108 SMs, 40 MiB L2, 166,912 B opt-in smem)
    for (name, sms, l2_mib) in [
        ("NVIDIA A100-SXM4-40GB", 108, 40),
        ("NVIDIA A100-SXM4-80GB", 108, 40),
        ("NVIDIA A100 80GB PCIe", 108, 40),
    ] {
        let props = CudaDeviceProps {
            device_id: 0,
            compute_major: 8,
            compute_minor: 0,
            multi_processor_count: sms,
            max_shared_mem_per_block_optin: 166_912,
            max_shared_mem_per_multiprocessor: 167_936,
            l2_cache_bytes: l2_mib * 1024 * 1024,
            persisting_l2_max_bytes: 25 * 1024 * 1024,
            name: name.to_string(),
        };
        assert_eq!(props.sm_tag(), "sm_80");
        assert!(!props.supports_fp8_kv());
        assert_eq!(
            props.validate_supported().unwrap(),
            CudaArchFamily::AmpereSm80
        );
        assert_eq!(props.marlin_workspace_ints(), (sms as usize) * 64);
        assert_eq!(props.marlin_workspace_bytes(), (sms as usize) * 64 * 4);
    }

    // Pre-Ampere (< 8.0, e.g. Turing sm_75 or Volta sm_70) is rejected.
    for (major, minor, name) in [
        (7, 0, "Tesla V100-SXM2-16GB"),
        (7, 5, "NVIDIA GeForce RTX 2080 Ti"),
    ] {
        let unsupported = CudaDeviceProps {
            compute_major: major,
            compute_minor: minor,
            name: name.to_string(),
            ..large_sm_props.clone()
        };
        assert!(unsupported.validate_supported().is_err());
    }

    // Insufficient opt-in shared memory is rejected.
    let small_smem = CudaDeviceProps {
        max_shared_mem_per_block_optin: 49_152,
        ..large_sm_props
    };
    assert!(small_smem.validate_supported().is_err());
}

#[cfg(feature = "cuda")]
#[test]
fn test_runtime_gpu_device_props_and_tp2_sm_cap() {
    let count = CudaDevice::count().unwrap();
    assert!(count >= 1);
    let dev = CudaDevice::set_current(0).unwrap();
    let props = dev.props().unwrap();
    assert_eq!(props.device_id, 0);
    assert!(props.compute_major >= 8);
    assert!(props.multi_processor_count >= 24);
    assert!(props.max_shared_mem_per_block_optin >= MIN_REQUIRED_OPTIN_SMEM_BYTES);
    assert!(props.l2_cache_bytes >= 2 * 1024 * 1024);
    assert!(!props.name.is_empty());
    let family = props.validate_supported().unwrap();
    assert!(matches!(
        family,
        CudaArchFamily::AmpereSm80
            | CudaArchFamily::AmpereSm86
            | CudaArchFamily::AdaSm89
            | CudaArchFamily::OtherAmpereOrNewer { .. }
    ));

    let mut cur_raw = ffi::Warp34DeviceProps::default();
    check_rc(
        // SAFETY: `cur_raw` is a valid initialized stack `Warp34DeviceProps`.
        unsafe { ffi::warp34_get_current_device_props(&raw mut cur_raw) },
        "warp34_get_current_device_props",
    )
    .unwrap();
    assert_eq!(cur_raw.multi_processor_count, props.multi_processor_count);

    let mut min_sms = 0i32;
    check_rc(
        // SAFETY: `min_sms` is a valid initialized stack `i32`.
        unsafe { ffi::warp34_get_tp2_min_sm_count(&raw mut min_sms) },
        "warp34_get_tp2_min_sm_count",
    )
    .unwrap();
    assert!(min_sms >= 24 && min_sms <= props.multi_processor_count);
}

#[cfg(feature = "cuda")]
fn strict_test_env() -> bool {
    ["WARP34_STRICT_TESTS", "CI"].into_iter().any(|var| {
        std::env::var(var).is_ok_and(|val| {
            let trimmed = val.trim();
            trimmed == "1" || trimmed.eq_ignore_ascii_case("true")
        })
    })
}

#[cfg(feature = "cuda")]
#[test]
fn test_tp2_collectives_entrypoints_and_validation() {
    let _gpu_guard = crate::LIB_GPU_ENGINE_LOCK
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    assert!(Tp2Collectives::new_for_tp(1, 4096).is_err());
    assert!(Tp2Collectives::new_for_tp(3, 4096).is_err());
    if CudaDevice::count().unwrap_or(0) < 2 {
        assert!(
            !strict_test_env(),
            "test_tp2_collectives_entrypoints_and_validation requires 2 GPUs"
        );
        return;
    }
    let comm = Tp2Collectives::new_for_tp_with_p2p(2, 128 * 1024, false).unwrap();
    assert_eq!(comm.tp_size, 2);
    assert!(!comm.p2p_vram);

    let s0 = CudaStream::new(0).unwrap();
    let s1 = CudaStream::new(1).unwrap();

    // 1. all_reduce_f16, all_reduce_bf16, all_reduce_f32, broadcast_i32,
    //    all_gather_top1_f32_i32, and gather_vocab_f16 with distinct buffers and concurrent rank launches.
    let n = 128usize;
    let d0_ar_f16 = DeviceBuffer::alloc(0, n * 2).unwrap();
    let d1_ar_f16 = DeviceBuffer::alloc(1, n * 2).unwrap();
    d0_ar_f16
        .copy_from_host(&vec![f32_to_f16(1.0); n], &s0)
        .unwrap();
    d1_ar_f16
        .copy_from_host(&vec![f32_to_f16(2.0); n], &s1)
        .unwrap();

    let d0_ar_bf16 = DeviceBuffer::alloc(0, n * 2).unwrap();
    let d1_ar_bf16 = DeviceBuffer::alloc(1, n * 2).unwrap();
    d0_ar_bf16
        .copy_from_host(&vec![f32_to_bf16(1.25); n], &s0)
        .unwrap();
    d1_ar_bf16
        .copy_from_host(&vec![f32_to_bf16(2.75); n], &s1)
        .unwrap();

    let d0_ar_f32 = DeviceBuffer::alloc(0, 64 * 4).unwrap();
    let d1_ar_f32 = DeviceBuffer::alloc(1, 64 * 4).unwrap();
    d0_ar_f32.copy_from_host(&[1.5f32; 64], &s0).unwrap();
    d1_ar_f32.copy_from_host(&[2.5f32; 64], &s1).unwrap();

    let d0_bcast_i32 = DeviceBuffer::alloc(0, 16 * 4).unwrap();
    let d1_bcast_i32 = DeviceBuffer::alloc(1, 16 * 4).unwrap();
    let bcast_in: Vec<i32> = (0..16).map(|i| 42 + i).collect();
    d0_bcast_i32.copy_from_host(&bcast_in, &s0).unwrap();

    let d0_top1_val_in = DeviceBuffer::alloc(0, 4 * 4).unwrap();
    let d1_top1_val_in = DeviceBuffer::alloc(1, 4 * 4).unwrap();
    let d0_top1_idx_in = DeviceBuffer::alloc(0, 4 * 4).unwrap();
    let d1_top1_idx_in = DeviceBuffer::alloc(1, 4 * 4).unwrap();
    let d0_top1_val_out = DeviceBuffer::alloc(0, 4 * 4).unwrap();
    let d1_top1_val_out = DeviceBuffer::alloc(1, 4 * 4).unwrap();
    let d0_top1_idx_out = DeviceBuffer::alloc(0, 4 * 4).unwrap();
    let d1_top1_idx_out = DeviceBuffer::alloc(1, 4 * 4).unwrap();
    d0_top1_val_in
        .copy_from_host(&[9.0f32, 3.0, 8.0, 2.0], &s0)
        .unwrap();
    d1_top1_val_in
        .copy_from_host(&[4.0f32, 7.0, 5.0, 6.0], &s1)
        .unwrap();
    d0_top1_idx_in
        .copy_from_host(&[10i32, 11, 12, 13], &s0)
        .unwrap();
    d1_top1_idx_in
        .copy_from_host(&[20i32, 21, 22, 23], &s1)
        .unwrap();

    let d0_vocab_in = DeviceBuffer::alloc(0, n * 2).unwrap();
    let d1_vocab_in = DeviceBuffer::alloc(1, n * 2).unwrap();
    let d0_vocab_full = DeviceBuffer::alloc(0, n * 4).unwrap();
    d0_vocab_in
        .copy_from_host(&vec![f32_to_f16(1.0); n], &s0)
        .unwrap();
    d1_vocab_in
        .copy_from_host(&vec![f32_to_f16(2.0); n], &s1)
        .unwrap();
    s0.synchronize().unwrap();
    s1.synchronize().unwrap();

    std::thread::scope(|scope| {
        let comm_ref = &comm;
        let s0_ref = &s0;
        let s1_ref = &s1;
        let d0_ar_f16_addr = d0_ar_f16.addr();
        let d1_ar_f16_addr = d1_ar_f16.addr();
        let d0_ar_bf16_addr = d0_ar_bf16.addr();
        let d1_ar_bf16_addr = d1_ar_bf16.addr();
        let d0_ar_f32_addr = d0_ar_f32.addr();
        let d1_ar_f32_addr = d1_ar_f32.addr();
        let d0_bcast_addr = d0_bcast_i32.addr();
        let d1_bcast_addr = d1_bcast_i32.addr();
        let d0_tv_in = d0_top1_val_in.addr();
        let d1_tv_in = d1_top1_val_in.addr();
        let d0_ti_in = d0_top1_idx_in.addr();
        let d1_ti_in = d1_top1_idx_in.addr();
        let d0_tv_out = d0_top1_val_out.addr();
        let d1_tv_out = d1_top1_val_out.addr();
        let d0_ti_out = d0_top1_idx_out.addr();
        let d1_ti_out = d1_top1_idx_out.addr();
        let d0_vin = d0_vocab_in.addr();
        let d1_vin = d1_vocab_in.addr();
        let d0_vfull = d0_vocab_full.addr();

        let t0 = scope.spawn(move || {
            let _dev = CudaDevice::set_current(0).unwrap();
            let ex0 = s0_ref.exec(0, 0);
            comm_ref
                .all_reduce_f16(&ex0, d0_ar_f16_addr, d0_ar_f16_addr, 0, n as i32)
                .unwrap();
            comm_ref
                .all_reduce_bf16(&ex0, d0_ar_bf16_addr, d0_ar_bf16_addr, 0, n as i32)
                .unwrap();
            comm_ref
                .all_reduce_f32(&ex0, d0_ar_f32_addr, d0_ar_f32_addr, 0, 64)
                .unwrap();
            comm_ref
                .broadcast_i32(&ex0, d0_bcast_addr, d0_bcast_addr, 0, 16)
                .unwrap();
            comm_ref
                .all_gather_top1_f32_i32(&ex0, d0_tv_in, d0_ti_in, d0_tv_out, d0_ti_out, 0, 4)
                .unwrap();
            comm_ref
                .gather_vocab_f16(&ex0, d0_vin, d0_vfull, 0, 1, n as i32)
                .unwrap();
            s0_ref.synchronize().unwrap();
        });
        let t1 = scope.spawn(move || {
            let _dev = CudaDevice::set_current(1).unwrap();
            let ex1 = s1_ref.exec(0, 0);
            comm_ref
                .all_reduce_f16(&ex1, d1_ar_f16_addr, d1_ar_f16_addr, 1, n as i32)
                .unwrap();
            comm_ref
                .all_reduce_bf16(&ex1, d1_ar_bf16_addr, d1_ar_bf16_addr, 1, n as i32)
                .unwrap();
            comm_ref
                .all_reduce_f32(&ex1, d1_ar_f32_addr, d1_ar_f32_addr, 1, 64)
                .unwrap();
            comm_ref
                .broadcast_i32(&ex1, d1_bcast_addr, d1_bcast_addr, 1, 16)
                .unwrap();
            comm_ref
                .all_gather_top1_f32_i32(&ex1, d1_tv_in, d1_ti_in, d1_tv_out, d1_ti_out, 1, 4)
                .unwrap();
            comm_ref
                .gather_vocab_f16(&ex1, d1_vin, 0, 1, 1, n as i32)
                .unwrap();
            s1_ref.synchronize().unwrap();
        });
        t0.join().unwrap();
        t1.join().unwrap();
    });

    let mut h0_f16 = vec![0u16; n];
    let mut h1_f16 = vec![0u16; n];
    d0_ar_f16.copy_to_host(&mut h0_f16, &s0).unwrap();
    d1_ar_f16.copy_to_host(&mut h1_f16, &s1).unwrap();
    let mut h0_bf16 = vec![0u16; n];
    let mut h1_bf16 = vec![0u16; n];
    d0_ar_bf16.copy_to_host(&mut h0_bf16, &s0).unwrap();
    d1_ar_bf16.copy_to_host(&mut h1_bf16, &s1).unwrap();
    let mut h0_f32 = vec![0.0f32; 64];
    let mut h1_f32 = vec![0.0f32; 64];
    d0_ar_f32.copy_to_host(&mut h0_f32, &s0).unwrap();
    d1_ar_f32.copy_to_host(&mut h1_f32, &s1).unwrap();
    let mut bcast_out = vec![0i32; 16];
    d1_bcast_i32.copy_to_host(&mut bcast_out, &s1).unwrap();
    let mut top1_v0 = vec![0.0f32; 4];
    let mut top1_i0 = vec![0i32; 4];
    let mut top1_v1 = vec![0.0f32; 4];
    let mut top1_i1 = vec![0i32; 4];
    d0_top1_val_out.copy_to_host(&mut top1_v0, &s0).unwrap();
    d0_top1_idx_out.copy_to_host(&mut top1_i0, &s0).unwrap();
    d1_top1_val_out.copy_to_host(&mut top1_v1, &s1).unwrap();
    d1_top1_idx_out.copy_to_host(&mut top1_i1, &s1).unwrap();
    let mut vocab_out = vec![0u16; n * 2];
    d0_vocab_full.copy_to_host(&mut vocab_out, &s0).unwrap();
    s0.synchronize().unwrap();
    s1.synchronize().unwrap();

    assert_eq!(h0_f16, vec![f32_to_f16(3.0); n]);
    assert_eq!(h1_f16, vec![f32_to_f16(3.0); n]);
    assert_eq!(h0_bf16, vec![f32_to_bf16(4.0); n]);
    assert_eq!(h1_bf16, vec![f32_to_bf16(4.0); n]);
    assert_eq!(h0_f32, vec![4.0f32; 64]);
    assert_eq!(h1_f32, vec![4.0f32; 64]);
    assert_eq!(bcast_out, bcast_in);
    assert_eq!(top1_v0, vec![9.0, 7.0, 8.0, 6.0]);
    assert_eq!(top1_i0, vec![10, 21, 12, 23]);
    assert_eq!(top1_v1, top1_v0);
    assert_eq!(top1_i1, top1_i0);
    assert_eq!(&vocab_out[..n], &vec![f32_to_f16(1.0); n][..]);
    assert_eq!(&vocab_out[n..], &vec![f32_to_f16(2.0); n][..]);

    verify_tp2_fused_residual_rms_norm_regimes(&comm, &s0, &s1);
    verify_tp2_dma_crossover_and_graph_replay(&s0, &s1);
}

#[cfg(feature = "cuda")]
fn verify_tp2_fused_residual_rms_norm_regimes(
    comm: &Tp2Collectives,
    s0: &CudaStream,
    s1: &CudaStream,
) {
    // 2. Verify all_reduce_residual_gemma_rms_norm_f16 across all 4 hidden_size template regimes
    //    (<=2560, <=4096, <=5120, >5120) including ar_out, residual, out, and tap_dst_bf16.
    for hidden in [128usize, 2560, 4096, 5120, 6144] {
        let d0_in = DeviceBuffer::alloc(0, hidden * 2).unwrap();
        let d1_in = DeviceBuffer::alloc(1, hidden * 2).unwrap();
        let d0_ar = DeviceBuffer::alloc(0, hidden * 2).unwrap();
        let d1_ar = DeviceBuffer::alloc(1, hidden * 2).unwrap();
        let d0_res = DeviceBuffer::alloc(0, hidden * 2).unwrap();
        let d1_res = DeviceBuffer::alloc(1, hidden * 2).unwrap();
        let d0_w = DeviceBuffer::alloc(0, hidden * 2).unwrap();
        let d1_w = DeviceBuffer::alloc(1, hidden * 2).unwrap();
        let d0_out = DeviceBuffer::alloc(0, hidden * 2).unwrap();
        let d1_out = DeviceBuffer::alloc(1, hidden * 2).unwrap();
        let d0_tap = DeviceBuffer::alloc(0, hidden * 2).unwrap();
        let d1_tap = DeviceBuffer::alloc(1, hidden * 2).unwrap();

        d0_in
            .copy_from_host(&vec![f32_to_f16(1.0); hidden], s0)
            .unwrap();
        d1_in
            .copy_from_host(&vec![f32_to_f16(2.0); hidden], s1)
            .unwrap();
        d0_res
            .copy_from_host(&vec![f32_to_f16(0.5); hidden], s0)
            .unwrap();
        d1_res
            .copy_from_host(&vec![f32_to_f16(0.5); hidden], s1)
            .unwrap();
        d0_w.copy_from_host(&vec![f32_to_f16(0.25); hidden], s0)
            .unwrap();
        d1_w.copy_from_host(&vec![f32_to_f16(0.25); hidden], s1)
            .unwrap();
        s0.synchronize().unwrap();
        s1.synchronize().unwrap();

        std::thread::scope(|scope| {
            let (in0, ar0, res0, w0, out0, tap0) = (
                d0_in.addr(),
                d0_ar.addr(),
                d0_res.addr(),
                d0_w.addr(),
                d0_out.addr(),
                d0_tap.addr(),
            );
            let (in1, ar1, res1, w1, out1, tap1) = (
                d1_in.addr(),
                d1_ar.addr(),
                d1_res.addr(),
                d1_w.addr(),
                d1_out.addr(),
                d1_tap.addr(),
            );
            let t0 = scope.spawn(move || {
                let _dev = CudaDevice::set_current(0).unwrap();
                let ex0 = s0.exec(0, 0);
                comm.all_reduce_residual_gemma_rms_norm_f16(
                    &ex0,
                    in0,
                    ar0,
                    res0,
                    w0,
                    out0,
                    tap0,
                    0,
                    1,
                    hidden as i32,
                    1e-6,
                    hidden as i32,
                    0,
                )
                .unwrap();
                s0.synchronize().unwrap();
            });
            let t1 = scope.spawn(move || {
                let _dev = CudaDevice::set_current(1).unwrap();
                let ex1 = s1.exec(0, 0);
                comm.all_reduce_residual_gemma_rms_norm_f16(
                    &ex1,
                    in1,
                    ar1,
                    res1,
                    w1,
                    out1,
                    tap1,
                    1,
                    1,
                    hidden as i32,
                    1e-6,
                    hidden as i32,
                    0,
                )
                .unwrap();
                s1.synchronize().unwrap();
            });
            t0.join().unwrap();
            t1.join().unwrap();
        });

        let mut h_ar = vec![0u16; hidden];
        let mut h_res = vec![0u16; hidden];
        let mut h_out = vec![0u16; hidden];
        let mut h_tap = vec![0u16; hidden];
        d0_ar.copy_to_host(&mut h_ar, s0).unwrap();
        d0_res.copy_to_host(&mut h_res, s0).unwrap();
        d0_out.copy_to_host(&mut h_out, s0).unwrap();
        d0_tap.copy_to_host(&mut h_tap, s0).unwrap();
        s0.synchronize().unwrap();

        assert_eq!(h_ar, vec![f32_to_f16(3.0); hidden], "ar hidden={hidden}");
        assert_eq!(h_res, vec![f32_to_f16(3.5); hidden], "res hidden={hidden}");
        assert_eq!(
            h_tap,
            vec![f32_to_bf16(3.5); hidden],
            "tap_bf16 hidden={hidden}"
        );
        for &v in &h_out {
            assert!(
                (f16_to_f32(v) - 1.25).abs() < 2e-3,
                "norm out mismatch at hidden={hidden}: got {}",
                f16_to_f32(v)
            );
        }
    }
}

#[cfg(feature = "cuda")]
fn verify_tp2_dma_crossover_and_graph_replay(s0: &CudaStream, s1: &CudaStream) {
    use super::collectives::TP2_DMA_THRESHOLD_BYTES;

    const F16_BYTES: usize = std::mem::size_of::<u16>();
    const F32_BYTES: usize = std::mem::size_of::<f32>();
    const VEC8_F16_BYTES: usize = 8 * F16_BYTES;
    const STAGE_CAP_BYTES: usize = 4 * TP2_DMA_THRESHOLD_BYTES;
    const N_F16_BELOW: usize = (TP2_DMA_THRESHOLD_BYTES - VEC8_F16_BYTES) / F16_BYTES;
    const N_F16_AT: usize = TP2_DMA_THRESHOLD_BYTES / F16_BYTES;
    const N_F16_ABOVE: usize = (TP2_DMA_THRESHOLD_BYTES + TP2_DMA_THRESHOLD_BYTES / 2) / F16_BYTES;

    // Exercise both forced mapped-host staging (`allow_p2p = false`) and available P2P (`allow_p2p = true`)
    // across `< 64 KiB`, `== 64 KiB`, and `> 64 KiB` transfers, including back-to-back even-epoch
    // large `gather_vocab_f16` followed immediately by `>= 64 KiB` DMA `all_reduce_f16` and
    // repeated CUDA Graph replays with mutating payloads.
    for allow_p2p in [false, true] {
        let comm = Tp2Collectives::new_for_tp_with_p2p(2, STAGE_CAP_BYTES, allow_p2p).unwrap();

        // 1. Threshold sweep: just below (`65,520 B`), at (`65,536 B`), and above (`98,304 B`) `TP2_DMA_THRESHOLD_BYTES`.
        for n_f16 in [N_F16_BELOW, N_F16_AT, N_F16_ABOVE] {
            let n_f32 = (n_f16 * F16_BYTES) / F32_BYTES;
            let d0_f16 = DeviceBuffer::alloc(0, n_f16 * F16_BYTES).unwrap();
            let d1_f16 = DeviceBuffer::alloc(1, n_f16 * F16_BYTES).unwrap();
            let d0_bf16 = DeviceBuffer::alloc(0, n_f16 * F16_BYTES).unwrap();
            let d1_bf16 = DeviceBuffer::alloc(1, n_f16 * F16_BYTES).unwrap();
            let d0_f32 = DeviceBuffer::alloc(0, n_f32 * F32_BYTES).unwrap();
            let d1_f32 = DeviceBuffer::alloc(1, n_f32 * F32_BYTES).unwrap();

            d0_f16
                .copy_from_host(&vec![f32_to_f16(1.25); n_f16], s0)
                .unwrap();
            d1_f16
                .copy_from_host(&vec![f32_to_f16(2.75); n_f16], s1)
                .unwrap();
            d0_bf16
                .copy_from_host(&vec![f32_to_bf16(0.5); n_f16], s0)
                .unwrap();
            d1_bf16
                .copy_from_host(&vec![f32_to_bf16(1.5); n_f16], s1)
                .unwrap();
            d0_f32.copy_from_host(&vec![3.25f32; n_f32], s0).unwrap();
            d1_f32.copy_from_host(&vec![4.75f32; n_f32], s1).unwrap();
            s0.synchronize().unwrap();
            s1.synchronize().unwrap();

            std::thread::scope(|scope| {
                let (a0_f16, a0_bf16, a0_f32) = (d0_f16.addr(), d0_bf16.addr(), d0_f32.addr());
                let (a1_f16, a1_bf16, a1_f32) = (d1_f16.addr(), d1_bf16.addr(), d1_f32.addr());
                let c = &comm;
                let t0 = scope.spawn(move || {
                    let _dev = CudaDevice::set_current(0).unwrap();
                    let ex0 = s0.exec(0, 0);
                    c.all_reduce_f16(&ex0, a0_f16, a0_f16, 0, n_f16 as i32)
                        .unwrap();
                    c.all_reduce_bf16(&ex0, a0_bf16, a0_bf16, 0, n_f16 as i32)
                        .unwrap();
                    c.all_reduce_f32(&ex0, a0_f32, a0_f32, 0, n_f32 as i32)
                        .unwrap();
                    s0.synchronize().unwrap();
                });
                let t1 = scope.spawn(move || {
                    let _dev = CudaDevice::set_current(1).unwrap();
                    let ex1 = s1.exec(0, 0);
                    c.all_reduce_f16(&ex1, a1_f16, a1_f16, 1, n_f16 as i32)
                        .unwrap();
                    c.all_reduce_bf16(&ex1, a1_bf16, a1_bf16, 1, n_f16 as i32)
                        .unwrap();
                    c.all_reduce_f32(&ex1, a1_f32, a1_f32, 1, n_f32 as i32)
                        .unwrap();
                    s1.synchronize().unwrap();
                });
                t0.join().unwrap();
                t1.join().unwrap();
            });

            let mut h0_f16 = vec![0u16; n_f16];
            let mut h1_f16 = vec![0u16; n_f16];
            let mut h0_bf16 = vec![0u16; n_f16];
            let mut h0_f32 = vec![0.0f32; n_f32];
            d0_f16.copy_to_host(&mut h0_f16, s0).unwrap();
            d1_f16.copy_to_host(&mut h1_f16, s1).unwrap();
            d0_bf16.copy_to_host(&mut h0_bf16, s0).unwrap();
            d0_f32.copy_to_host(&mut h0_f32, s0).unwrap();
            s0.synchronize().unwrap();
            s1.synchronize().unwrap();
            assert_eq!(h0_f16, vec![f32_to_f16(4.0); n_f16]);
            assert_eq!(h1_f16, vec![f32_to_f16(4.0); n_f16]);
            assert_eq!(h0_bf16, vec![f32_to_bf16(2.0); n_f16]);
            assert_eq!(h0_f32, vec![8.0f32; n_f32]);
        }

        // 2. Fused residual+GemmaRMSNorm and HC-combine across `< 64 KiB` (`M=7`), `== 64 KiB` (`M=8`),
        //    and `> 64 KiB` (`M=12`) at `hidden = 4096`.
        let hidden = 4096usize;
        let tokens_at = TP2_DMA_THRESHOLD_BYTES / (hidden * F16_BYTES);
        for num_tokens in [tokens_at - 1, tokens_at, tokens_at + (tokens_at / 2)] {
            let n = num_tokens * hidden;
            let d0_in = DeviceBuffer::alloc(0, n * F16_BYTES).unwrap();
            let d1_in = DeviceBuffer::alloc(1, n * F16_BYTES).unwrap();
            let d0_res = DeviceBuffer::alloc(0, n * F16_BYTES).unwrap();
            let d1_res = DeviceBuffer::alloc(1, n * F16_BYTES).unwrap();
            let d0_w = DeviceBuffer::alloc(0, hidden * F16_BYTES).unwrap();
            let d1_w = DeviceBuffer::alloc(1, hidden * F16_BYTES).unwrap();
            let d0_out = DeviceBuffer::alloc(0, n * F16_BYTES).unwrap();
            let d1_out = DeviceBuffer::alloc(1, n * F16_BYTES).unwrap();
            let d0_hc = DeviceBuffer::alloc(0, n * F16_BYTES).unwrap();
            let d1_hc = DeviceBuffer::alloc(1, n * F16_BYTES).unwrap();
            let d0_inj = DeviceBuffer::alloc(0, num_tokens * F32_BYTES).unwrap();
            let d1_inj = DeviceBuffer::alloc(1, num_tokens * F32_BYTES).unwrap();
            d0_in.copy_from_host(&vec![f32_to_f16(1.0); n], s0).unwrap();
            d1_in.copy_from_host(&vec![f32_to_f16(2.0); n], s1).unwrap();
            d0_res
                .copy_from_host(&vec![f32_to_f16(0.5); n], s0)
                .unwrap();
            d1_res
                .copy_from_host(&vec![f32_to_f16(0.5); n], s1)
                .unwrap();
            d0_w.copy_from_host(&vec![f32_to_f16(0.25); hidden], s0)
                .unwrap();
            d1_w.copy_from_host(&vec![f32_to_f16(0.25); hidden], s1)
                .unwrap();
            d0_inj
                .copy_from_host(&vec![1.0f32; num_tokens], s0)
                .unwrap();
            d1_inj
                .copy_from_host(&vec![1.0f32; num_tokens], s1)
                .unwrap();
            s0.synchronize().unwrap();
            s1.synchronize().unwrap();

            std::thread::scope(|scope| {
                let (in0, res0, w0, out0, hc0, inj0) = (
                    d0_in.addr(),
                    d0_res.addr(),
                    d0_w.addr(),
                    d0_out.addr(),
                    d0_hc.addr(),
                    d0_inj.addr(),
                );
                let (in1, res1, w1, out1, hc1, inj1) = (
                    d1_in.addr(),
                    d1_res.addr(),
                    d1_w.addr(),
                    d1_out.addr(),
                    d1_hc.addr(),
                    d1_inj.addr(),
                );
                let c = &comm;
                let t0 = scope.spawn(move || {
                    let _dev = CudaDevice::set_current(0).unwrap();
                    let ex0 = s0.exec(0, 0);
                    c.all_reduce_residual_gemma_rms_norm_f16(
                        &ex0,
                        in0,
                        0,
                        res0,
                        w0,
                        out0,
                        0,
                        0,
                        num_tokens as i32,
                        hidden as i32,
                        1e-6,
                        0,
                        0,
                    )
                    .unwrap();
                    c.all_reduce_hc_combine_tap_f16(
                        &ex0,
                        res0,
                        in0,
                        0,
                        inj0,
                        0,
                        hc0,
                        0,
                        0,
                        0,
                        num_tokens as i32,
                        1,
                        hidden as i32,
                        0,
                        0,
                    )
                    .unwrap();
                    s0.synchronize().unwrap();
                });
                let t1 = scope.spawn(move || {
                    let _dev = CudaDevice::set_current(1).unwrap();
                    let ex1 = s1.exec(0, 0);
                    c.all_reduce_residual_gemma_rms_norm_f16(
                        &ex1,
                        in1,
                        0,
                        res1,
                        w1,
                        out1,
                        0,
                        1,
                        num_tokens as i32,
                        hidden as i32,
                        1e-6,
                        0,
                        0,
                    )
                    .unwrap();
                    c.all_reduce_hc_combine_tap_f16(
                        &ex1,
                        res1,
                        in1,
                        0,
                        inj1,
                        0,
                        hc1,
                        0,
                        0,
                        1,
                        num_tokens as i32,
                        1,
                        hidden as i32,
                        0,
                        0,
                    )
                    .unwrap();
                    s1.synchronize().unwrap();
                });
                t0.join().unwrap();
                t1.join().unwrap();
            });

            let mut h_res = vec![0u16; n];
            let mut h_hc = vec![0u16; n];
            d0_res.copy_to_host(&mut h_res, s0).unwrap();
            d0_hc.copy_to_host(&mut h_hc, s0).unwrap();
            s0.synchronize().unwrap();
            assert_eq!(h_res, vec![f32_to_f16(3.5); n]);
            assert_eq!(h_hc, vec![f32_to_f16(6.5); n]);
        }

        // 3. Back-to-back odd-epoch + even-epoch large `gather_vocab_f16` (`81,920 B >= 64 KiB`)
        //    followed immediately by `>= 64 KiB` DMA `all_reduce_f16` and `< 64 KiB` `all_reduce_f16`,
        //    both eager and across repeated CUDA Graph replays with changing payloads.
        let n_vocab_rows = 2usize;
        let local_vocab =
            (TP2_DMA_THRESHOLD_BYTES + TP2_DMA_THRESHOLD_BYTES / 4) / (n_vocab_rows * F16_BYTES); // 20,480 elems/row -> 81,920 B (>= 64 KiB)
        let n_vocab_elems = n_vocab_rows * local_vocab;
        let n_large = n_vocab_elems; // 40,960 elems -> 81,920 B (>= 64 KiB DMA)
        let n_small = N_F16_BELOW; // 32,760 elems -> 65,520 B (< 64 KiB SM WB)

        let d0_vin = DeviceBuffer::alloc(0, n_vocab_elems * F16_BYTES).unwrap();
        let d1_vin = DeviceBuffer::alloc(1, n_vocab_elems * F16_BYTES).unwrap();
        let d0_vout_odd = DeviceBuffer::alloc(0, n_vocab_elems * 2 * F16_BYTES).unwrap();
        let d0_vout_even = DeviceBuffer::alloc(0, n_vocab_elems * 2 * F16_BYTES).unwrap();
        let d0_large = DeviceBuffer::alloc(0, n_large * F16_BYTES).unwrap();
        let d1_large = DeviceBuffer::alloc(1, n_large * F16_BYTES).unwrap();
        let d0_small = DeviceBuffer::alloc(0, n_small * F16_BYTES).unwrap();
        let d1_small = DeviceBuffer::alloc(1, n_small * F16_BYTES).unwrap();

        let (vin0, vin1, vodd0, veven0) = (
            d0_vin.addr(),
            d1_vin.addr(),
            d0_vout_odd.addr(),
            d0_vout_even.addr(),
        );
        let (lg0, lg1, sm0, sm1) = (
            d0_large.addr(),
            d1_large.addr(),
            d0_small.addr(),
            d1_small.addr(),
        );

        let (g0, g1) = std::thread::scope(|scope| {
            let c = &comm;
            let t0 = scope.spawn(move || {
                let _dev = CudaDevice::set_current(0).unwrap();
                let ex0 = s0.exec(0, 0);
                super::CudaGraph::capture(s0, || {
                    c.gather_vocab_f16(
                        &ex0,
                        vin0,
                        vodd0,
                        0,
                        n_vocab_rows as i32,
                        local_vocab as i32,
                    )?;
                    c.gather_vocab_f16(
                        &ex0,
                        vin0,
                        veven0,
                        0,
                        n_vocab_rows as i32,
                        local_vocab as i32,
                    )?;
                    c.all_reduce_f16(&ex0, lg0, lg0, 0, n_large as i32)?;
                    c.all_reduce_f16(&ex0, sm0, sm0, 0, n_small as i32)
                })
                .unwrap()
            });
            let t1 = scope.spawn(move || {
                let _dev = CudaDevice::set_current(1).unwrap();
                let ex1 = s1.exec(0, 0);
                super::CudaGraph::capture(s1, || {
                    c.gather_vocab_f16(&ex1, vin1, 0, 1, n_vocab_rows as i32, local_vocab as i32)?;
                    c.gather_vocab_f16(&ex1, vin1, 0, 1, n_vocab_rows as i32, local_vocab as i32)?;
                    c.all_reduce_f16(&ex1, lg1, lg1, 1, n_large as i32)?;
                    c.all_reduce_f16(&ex1, sm1, sm1, 1, n_small as i32)
                })
                .unwrap()
            });
            (t0.join().unwrap(), t1.join().unwrap())
        });

        for replay in 1..=3usize {
            let v0_val = (replay as f32) * 1.5;
            let v1_val = (replay as f32) * 2.5;
            let lg0_val = (replay as f32) * 0.75;
            let lg1_val = (replay as f32) * 1.25;
            let sm0_val = (replay as f32) * 2.0;
            let sm1_val = (replay as f32) * 3.0;

            d0_vin
                .copy_from_host(&vec![f32_to_f16(v0_val); n_vocab_elems], s0)
                .unwrap();
            d1_vin
                .copy_from_host(&vec![f32_to_f16(v1_val); n_vocab_elems], s1)
                .unwrap();
            d0_large
                .copy_from_host(&vec![f32_to_f16(lg0_val); n_large], s0)
                .unwrap();
            d1_large
                .copy_from_host(&vec![f32_to_f16(lg1_val); n_large], s1)
                .unwrap();
            d0_small
                .copy_from_host(&vec![f32_to_f16(sm0_val); n_small], s0)
                .unwrap();
            d1_small
                .copy_from_host(&vec![f32_to_f16(sm1_val); n_small], s1)
                .unwrap();
            s0.synchronize().unwrap();
            s1.synchronize().unwrap();

            std::thread::scope(|scope| {
                let g0_ref = &g0;
                let g1_ref = &g1;
                let t0 = scope.spawn(move || {
                    let _dev = CudaDevice::set_current(0).unwrap();
                    g0_ref.launch(s0).unwrap();
                    s0.synchronize().unwrap();
                });
                let t1 = scope.spawn(move || {
                    let _dev = CudaDevice::set_current(1).unwrap();
                    g1_ref.launch(s1).unwrap();
                    s1.synchronize().unwrap();
                });
                t0.join().unwrap();
                t1.join().unwrap();
            });

            let mut h_vodd = vec![0u16; n_vocab_elems * 2];
            let mut h_veven = vec![0u16; n_vocab_elems * 2];
            let mut h_lg0 = vec![0u16; n_large];
            let mut h_lg1 = vec![0u16; n_large];
            let mut h_sm0 = vec![0u16; n_small];
            let mut h_sm1 = vec![0u16; n_small];
            d0_vout_odd.copy_to_host(&mut h_vodd, s0).unwrap();
            d0_vout_even.copy_to_host(&mut h_veven, s0).unwrap();
            d0_large.copy_to_host(&mut h_lg0, s0).unwrap();
            d1_large.copy_to_host(&mut h_lg1, s1).unwrap();
            d0_small.copy_to_host(&mut h_sm0, s0).unwrap();
            d1_small.copy_to_host(&mut h_sm1, s1).unwrap();
            s0.synchronize().unwrap();
            s1.synchronize().unwrap();

            for row in 0..n_vocab_rows {
                let base = row * local_vocab * 2;
                assert_eq!(
                    &h_vodd[base..base + local_vocab],
                    &vec![f32_to_f16(v0_val); local_vocab][..]
                );
                assert_eq!(
                    &h_vodd[base + local_vocab..base + 2 * local_vocab],
                    &vec![f32_to_f16(v1_val); local_vocab][..]
                );
                assert_eq!(
                    &h_veven[base..base + local_vocab],
                    &vec![f32_to_f16(v0_val); local_vocab][..]
                );
                assert_eq!(
                    &h_veven[base + local_vocab..base + 2 * local_vocab],
                    &vec![f32_to_f16(v1_val); local_vocab][..]
                );
            }
            assert_eq!(h_lg0, vec![f32_to_f16(lg0_val + lg1_val); n_large]);
            assert_eq!(h_lg1, vec![f32_to_f16(lg0_val + lg1_val); n_large]);
            assert_eq!(h_sm0, vec![f32_to_f16(sm0_val + sm1_val); n_small]);
            assert_eq!(h_sm1, vec![f32_to_f16(sm0_val + sm1_val); n_small]);
        }

        verify_tp2_asymmetric_alignment(&comm, s0, s1);
    }
}

#[cfg(feature = "cuda")]
fn verify_tp2_asymmetric_alignment(comm: &Tp2Collectives, s0: &CudaStream, s1: &CudaStream) {
    const F16_BYTES: usize = std::mem::size_of::<u16>();
    const F32_BYTES: usize = std::mem::size_of::<f32>();

    // Asymmetric rank pointer alignment across both 1-CTA (`1,024` elems) and multi-CTA
    // (`8,192` elems -> 2 CTAs) launches: Rank 0 uses a 2-byte-offset (4-byte-offset for f32)
    // sub-slice (`!vec8` / `!vec4`) while Rank 1 uses 16-byte-aligned buffers (`vec8` / `vec4`,
    // and `rank0_full_logits_f16 == 0` in `gather_vocab_f16`), verifying that launch geometry
    // and per-CTA staging ownership remain identical across ranks.
    for (rows, lvocab) in [(1usize, 1024usize), (2usize, 4096usize)] {
        let n_elems = rows * lvocab;
        let full_elems = n_elems * 2;
        let d0_in_unaligned = DeviceBuffer::alloc(0, (n_elems + 1) * F16_BYTES).unwrap();
        let d1_in_aligned = DeviceBuffer::alloc(1, n_elems * F16_BYTES).unwrap();
        let d0_vout_unaligned = DeviceBuffer::alloc(0, (full_elems + 1) * F16_BYTES).unwrap();
        let d0_ar_unaligned = DeviceBuffer::alloc(0, (n_elems + 1) * F16_BYTES).unwrap();
        let d1_ar_aligned = DeviceBuffer::alloc(1, n_elems * F16_BYTES).unwrap();
        let d0_f32_unaligned = DeviceBuffer::alloc(0, (n_elems + 1) * F32_BYTES).unwrap();
        let d1_f32_aligned = DeviceBuffer::alloc(1, n_elems * F32_BYTES).unwrap();

        let mut h0_in = vec![0u16; n_elems + 1];
        let mut h1_in = vec![0u16; n_elems];
        let mut h0_f32 = vec![0.0f32; n_elems + 1];
        let mut h1_f32 = vec![0.0f32; n_elems];
        for i in 0..n_elems {
            let v0 = ((i % 23) as f32) * 0.25;
            let v1 = (((i + 7) % 19) as f32) * 0.5;
            h0_in[i + 1] = f32_to_f16(v0);
            h1_in[i] = f32_to_f16(v1);
            h0_f32[i + 1] = v0;
            h1_f32[i] = v1;
        }
        d0_in_unaligned.copy_from_host(&h0_in, s0).unwrap();
        d1_in_aligned.copy_from_host(&h1_in, s1).unwrap();
        d0_f32_unaligned.copy_from_host(&h0_f32, s0).unwrap();
        d1_f32_aligned.copy_from_host(&h1_f32, s1).unwrap();
        s0.synchronize().unwrap();
        s1.synchronize().unwrap();

        let in0_off = d0_in_unaligned.addr() + (F16_BYTES as u64);
        let in1_al = d1_in_aligned.addr();
        let vout0_off = d0_vout_unaligned.addr() + (F16_BYTES as u64);
        let ar0_off = d0_ar_unaligned.addr() + (F16_BYTES as u64);
        let ar1_al = d1_ar_aligned.addr();
        let f0_off = d0_f32_unaligned.addr() + (F32_BYTES as u64);
        let f1_al = d1_f32_aligned.addr();

        std::thread::scope(|scope| {
            let c = comm;
            let t0 = scope.spawn(move || {
                let _dev = CudaDevice::set_current(0).unwrap();
                let ex0 = s0.exec(0, 0);
                c.gather_vocab_f16(&ex0, in0_off, vout0_off, 0, rows as i32, lvocab as i32)
                    .unwrap();
                c.all_reduce_f16(&ex0, in0_off, ar0_off, 0, n_elems as i32)
                    .unwrap();
                c.all_reduce_f32(&ex0, f0_off, f0_off, 0, n_elems as i32)
                    .unwrap();
                s0.synchronize().unwrap();
            });
            let t1 = scope.spawn(move || {
                let _dev = CudaDevice::set_current(1).unwrap();
                let ex1 = s1.exec(0, 0);
                c.gather_vocab_f16(&ex1, in1_al, 0, 1, rows as i32, lvocab as i32)
                    .unwrap();
                c.all_reduce_f16(&ex1, in1_al, ar1_al, 1, n_elems as i32)
                    .unwrap();
                c.all_reduce_f32(&ex1, f1_al, f1_al, 1, n_elems as i32)
                    .unwrap();
                s1.synchronize().unwrap();
            });
            t0.join().unwrap();
            t1.join().unwrap();
        });

        let mut h_vout = vec![0u16; full_elems + 1];
        let mut h_ar0 = vec![0u16; n_elems + 1];
        let mut h_ar1 = vec![0u16; n_elems];
        let mut h_f0 = vec![0.0f32; n_elems + 1];
        let mut h_f1 = vec![0.0f32; n_elems];
        d0_vout_unaligned.copy_to_host(&mut h_vout, s0).unwrap();
        d0_ar_unaligned.copy_to_host(&mut h_ar0, s0).unwrap();
        d1_ar_aligned.copy_to_host(&mut h_ar1, s1).unwrap();
        d0_f32_unaligned.copy_to_host(&mut h_f0, s0).unwrap();
        d1_f32_aligned.copy_to_host(&mut h_f1, s1).unwrap();
        s0.synchronize().unwrap();
        s1.synchronize().unwrap();

        for r in 0..rows {
            let row_in = r * lvocab;
            let row_out = 1 + r * lvocab * 2;
            assert_eq!(
                &h_vout[row_out..row_out + lvocab],
                &h0_in[1 + row_in..1 + row_in + lvocab]
            );
            assert_eq!(
                &h_vout[row_out + lvocab..row_out + 2 * lvocab],
                &h1_in[row_in..row_in + lvocab]
            );
        }
        assert_eq!(&h_ar0[1..], &h_ar1[..]);
        assert_eq!(&h_f0[1..], &h_f1[..]);
    }
}

#[cfg(feature = "cuda")]
fn upload_slice<T: Copy>(data: &[T], stream: &CudaStream) -> DeviceBuffer {
    let buf = DeviceBuffer::alloc(0, core::mem::size_of_val(data)).unwrap();
    buf.copy_from_host(data, stream).unwrap();
    buf
}

#[cfg(feature = "cuda")]
#[test]
fn test_muse_glimmer_norms_irope_softcap_parity() {
    const F16_BYTES: usize = 2;
    let _dev = CudaDevice::set_current(0).unwrap();
    let stream = CudaStream::new(0).unwrap();
    let scratch = DeviceBuffer::alloc(0, 4 * 1024 * 1024).unwrap();
    let ex = stream.exec(scratch.addr(), scratch.len_bytes);
    crate::cuda::prepare_execution_plan(0).unwrap();

    // 1. Weightless RMSNorm + Fused Add GemmaRMSNorm at Muse Glimmer hidden_size = 6656.
    let hidden = 6656usize;
    let num_tok = 3usize;
    let eps = 1e-5f32;
    let post_eps = 1e-8f32;
    let h_x: Vec<u16> = (0..num_tok * hidden)
        .map(|i| f32_to_f16(((i % 97) as f32 - 48.0) * 0.03125))
        .collect();
    let h_res: Vec<u16> = (0..num_tok * hidden)
        .map(|i| f32_to_f16(((i % 53) as f32 - 26.0) * 0.02))
        .collect();
    let h_w: Vec<u16> = (0..hidden)
        .map(|i| f32_to_f16(((i % 29) as f32 - 14.0) * 0.01))
        .collect();

    let d_x = upload_slice(&h_x, &stream);
    let d_out = DeviceBuffer::alloc(0, num_tok * hidden * F16_BYTES).unwrap();
    // SAFETY: `d_x` and `d_out` are valid device allocations of `num_tok * hidden` FP16 elements.
    let rc = unsafe {
        ffi::warp34_rms_norm_weightless_f16(
            &ex,
            d_x.addr() as *const core::ffi::c_void,
            d_out.addr() as *mut core::ffi::c_void,
            core::ptr::null(),
            num_tok as i32,
            hidden as i32,
            eps,
        )
    };
    assert_eq!(rc, 0);
    let mut h_out = vec![0u16; num_tok * hidden];
    d_out.copy_to_host(&mut h_out, &stream).unwrap();
    stream.synchronize().unwrap();
    for t in 0..num_tok {
        let row = &h_x[t * hidden..(t + 1) * hidden];
        let sum_sq: f64 = row
            .iter()
            .map(|&h| {
                let v = f16_to_f32(h) as f64;
                v * v
            })
            .sum();
        let inv_rms = 1.0 / (sum_sq / (hidden as f64) + eps as f64).sqrt();
        for (j, &raw) in row.iter().enumerate() {
            let expected = (f16_to_f32(raw) as f64 * inv_rms) as f32;
            let got = f16_to_f32(h_out[t * hidden + j]);
            assert!((got - expected).abs() < 2e-3);
        }
    }

    // Fused add + GemmaRMSNorm at hidden_size = 6656 (verifies >6144 cap).
    let d_res = upload_slice(&h_res, &stream);
    let d_w = upload_slice(&h_w, &stream);
    // SAFETY: `d_x`, `d_res`, `d_w`, `d_out` are valid device allocations matching `num_tok * hidden`.
    let rc = unsafe {
        ffi::warp34_fused_add_gemma_rms_norm_f16(
            &ex,
            d_x.addr() as *const core::ffi::c_void,
            d_res.addr() as *mut core::ffi::c_void,
            d_w.addr() as *const core::ffi::c_void,
            d_out.addr() as *mut core::ffi::c_void,
            core::ptr::null(),
            num_tok as i32,
            hidden as i32,
            post_eps,
        )
    };
    assert_eq!(rc, 0);
    d_out.copy_to_host(&mut h_out, &stream).unwrap();
    stream.synchronize().unwrap();
    for t in 0..num_tok {
        let mut sum_sq = 0.0f64;
        let mut vals = Vec::with_capacity(hidden);
        for j in 0..hidden {
            let s = f16_to_f32(f32_to_f16(
                f16_to_f32(h_x[t * hidden + j]) + f16_to_f32(h_res[t * hidden + j]),
            )) as f64;
            sum_sq += s * s;
            vals.push(s);
        }
        let inv_rms = 1.0 / (sum_sq / (hidden as f64) + post_eps as f64).sqrt();
        for j in 0..hidden {
            let w = 1.0 + f16_to_f32(h_w[j]) as f64;
            let expected = (vals[j] * inv_rms * w) as f32;
            let got = f16_to_f32(h_out[t * hidden + j]);
            assert!((got - expected).abs() < 3e-3);
        }
    }

    // 2. Logit scale + tanh softcap at vocab_size = 202048.
    let vocab = 202_048usize;
    let mult = 0.196_116_14f32;
    let softcap = 20.0f32;
    let h_logits: Vec<f32> = (0..vocab)
        .map(|i| ((i % 401) as f32 - 200.0) * 0.75)
        .collect();
    let d_logits = upload_slice(&h_logits, &stream);
    // SAFETY: `d_logits` is a valid device allocation of `vocab` FP32 elements.
    let rc = unsafe {
        ffi::warp34_scale_softcap_logits_f32(
            &ex,
            d_logits.addr() as *mut f32,
            core::ptr::null(),
            1,
            vocab as i32,
            mult,
            softcap,
        )
    };
    assert_eq!(rc, 0);
    let mut got_logits = vec![0.0f32; vocab];
    d_logits.copy_to_host(&mut got_logits, &stream).unwrap();
    stream.synchronize().unwrap();
    for i in 0..vocab {
        let exp = softcap * ((h_logits[i] * mult) / softcap).tanh();
        assert!((got_logits[i] - exp).abs() < 1e-5);
    }

    // 2b. FP16 logit scale + tanh softcap at vocab_size = 202048.
    let h_logits_f16: Vec<u16> = h_logits.iter().map(|&v| f32_to_f16(v)).collect();
    let d_logits_f16 = upload_slice(&h_logits_f16, &stream);
    // SAFETY: `d_logits_f16` is a valid device allocation of `vocab` FP16 elements.
    let rc = unsafe {
        ffi::warp34_scale_softcap_logits_f16(
            &ex,
            d_logits_f16.addr() as *mut core::ffi::c_void,
            core::ptr::null(),
            1,
            vocab as i32,
            mult,
            softcap,
        )
    };
    assert_eq!(rc, 0);
    let mut got_logits_f16 = vec![0u16; vocab];
    d_logits_f16
        .copy_to_host(&mut got_logits_f16, &stream)
        .unwrap();
    stream.synchronize().unwrap();
    for i in 0..vocab {
        let exp = softcap * ((f16_to_f32(h_logits_f16[i]) * mult) / softcap).tanh();
        assert!((f16_to_f32(got_logits_f16[i]) - exp).abs() < 2e-2);
    }
}

#[cfg(feature = "cuda")]
#[test]
#[allow(clippy::cognitive_complexity)]
fn test_muse_glimmer_qk_irope_and_d128_swa_fa2_parity() {
    const F16_BYTES: usize = 2;
    let _dev = CudaDevice::set_current(0).unwrap();
    let stream = CudaStream::new(0).unwrap();
    let scratch = DeviceBuffer::alloc(0, 4 * 1024 * 1024).unwrap();
    let ex = stream.exec(scratch.addr(), scratch.len_bytes);
    crate::cuda::prepare_execution_plan(0).unwrap();

    // 1. Weightless QK-norm + qk_scale_factor + iRoPE (RoPE + NoPE) at head_dim = 128.
    let num_tok = 3usize;
    let nq = 32usize;
    let nkv = 2usize;
    let hd = 128usize;
    let eps = 1e-5f32;
    let qk_scale = 3.87f32;
    let h_q: Vec<u16> = (0..num_tok * nq * hd)
        .map(|i| f32_to_f16(((i % 71) as f32 - 35.0) * 0.05))
        .collect();
    let h_k: Vec<u16> = (0..num_tok * nkv * hd)
        .map(|i| f32_to_f16(((i % 61) as f32 - 30.0) * 0.05))
        .collect();
    let h_pos = vec![0i32, 17, 2049];
    let d_q = upload_slice(&h_q, &stream);
    let d_k = upload_slice(&h_k, &stream);
    let d_pos = upload_slice(&h_pos, &stream);
    let d_qo = DeviceBuffer::alloc(0, h_q.len() * F16_BYTES).unwrap();
    let d_ko = DeviceBuffer::alloc(0, h_k.len() * F16_BYTES).unwrap();

    for rope_theta in [500_000.0f32, 0.0f32] {
        // SAFETY: all Q/K/pos device pointers are valid allocations matching the launch dimensions.
        let rc = unsafe {
            ffi::warp34_fused_qk_weightless_rmsnorm_irope_f16(
                &ex,
                d_q.addr() as *const core::ffi::c_void,
                d_k.addr() as *const core::ffi::c_void,
                d_pos.addr() as *const i32,
                core::ptr::null(),
                d_qo.addr() as *mut core::ffi::c_void,
                d_ko.addr() as *mut core::ffi::c_void,
                num_tok as i32,
                nq as i32,
                nkv as i32,
                hd as i32,
                hd as i32,
                0,
                0,
                rope_theta,
                eps,
                qk_scale,
            )
        };
        assert_eq!(rc, 0);
        let mut got_q = vec![0u16; h_q.len()];
        let mut got_k = vec![0u16; h_k.len()];
        d_qo.copy_to_host(&mut got_q, &stream).unwrap();
        d_ko.copy_to_host(&mut got_k, &stream).unwrap();
        stream.synchronize().unwrap();

        for (is_q, src, dst, nh) in [(true, &h_q, &got_q, nq), (false, &h_k, &got_k, nkv)] {
            let scale = if is_q { qk_scale as f64 } else { 1.0 };
            for (t, &pos_i32) in h_pos.iter().enumerate().take(num_tok) {
                for h_idx in 0..nh {
                    let base = (t * nh + h_idx) * hd;
                    let sum_sq: f64 = src[base..base + hd]
                        .iter()
                        .map(|&v| {
                            let f = f16_to_f32(v) as f64;
                            f * f
                        })
                        .sum();
                    let inv_rms = 1.0 / (sum_sq / (hd as f64) + eps as f64).sqrt();
                    let normed: Vec<f64> = (0..hd)
                        .map(|d| f16_to_f32(src[base + d]) as f64 * inv_rms * scale)
                        .collect();
                    if rope_theta <= 0.0 {
                        for d in 0..hd {
                            assert!((f16_to_f32(dst[base + d]) as f64 - normed[d]).abs() < 2e-2);
                        }
                    } else {
                        let half = hd / 2;
                        let pos = pos_i32 as f64;
                        for d in 0..half {
                            let inv_freq =
                                1.0 / (rope_theta as f64).powf((2 * d) as f64 / hd as f64);
                            let (s, c) = (pos * inv_freq).sin_cos();
                            let e1 = normed[d] * c - normed[d + half] * s;
                            let e2 = normed[d + half] * c + normed[d] * s;
                            assert!((f16_to_f32(dst[base + d]) as f64 - e1).abs() < 2e-2);
                            assert!((f16_to_f32(dst[base + d + half]) as f64 - e2).abs() < 2e-2);
                        }
                    }
                }
            }
        }
    }

    // 2. Paged FA2 d=128 prefill (Global + SWA) vs CPU exact reference.
    let seq_len = 64usize;
    let block_size = 16usize;
    let num_pages = seq_len / block_size;
    let h_q_fa: Vec<u16> = (0..seq_len * nq * hd)
        .map(|i| f32_to_f16(((i % 37) as f32 - 18.0) * 0.04))
        .collect();
    let page_elems = nkv * block_size * hd;
    let h_k_pool: Vec<u16> = (0..num_pages * page_elems)
        .map(|i| f32_to_f16(((i % 41) as f32 - 20.0) * 0.04))
        .collect();
    let h_v_pool: Vec<u16> = (0..num_pages * page_elems)
        .map(|i| f32_to_f16(((i % 43) as f32 - 21.0) * 0.04))
        .collect();
    let d_q_fa = upload_slice(&h_q_fa, &stream);
    let d_k_pool = upload_slice(&h_k_pool, &stream);
    let d_v_pool = upload_slice(&h_v_pool, &stream);
    let d_o_fa = DeviceBuffer::alloc(0, h_q_fa.len() * F16_BYTES).unwrap();
    let d_qstart = upload_slice(&[0i32, seq_len as i32], &stream);
    let d_ctx = upload_slice(&[0i32], &stream);
    let d_seq = upload_slice(&[seq_len as i32], &stream);
    let block_table = [2i32, 0, 3, 1];
    let d_bt = upload_slice(&block_table, &stream);

    let layout = ffi::Warp34KvLayerLayout {
        layer_id: 0,
        namespace_id: ffi::WARP34_KV_NAMESPACE_TARGET_FULL_ATTN,
        k_format: ffi::WARP34_KV_FORMAT_FP16,
        v_format: ffi::WARP34_KV_FORMAT_FP16,
        k_transform: ffi::WARP34_KV_TRANSFORM_IDENTITY,
        v_transform: ffi::WARP34_KV_TRANSFORM_IDENTITY,
        local_kv_heads: nkv as i32,
        head_dim: hd as i32,
        block_size: block_size as i32,
        k_base: d_k_pool.addr(),
        v_base: d_v_pool.addr(),
        k_page_stride_bytes: (page_elems * F16_BYTES) as u64,
        k_head_stride_bytes: (block_size * hd * F16_BYTES) as u64,
        k_token_stride_bytes: (hd * F16_BYTES) as u64,
        v_page_stride_bytes: (page_elems * F16_BYTES) as u64,
        v_head_stride_bytes: (block_size * hd * F16_BYTES) as u64,
        v_token_stride_bytes: (hd * F16_BYTES) as u64,
        reserved: 0,
    };
    let sm_scale = 1.0f32 / (hd as f32).sqrt();
    for swa in [0i32, 24i32] {
        let batch = ffi::Warp34AttentionBatch {
            num_reqs: 1,
            total_tokens: seq_len as i32,
            max_q_len: seq_len as i32,
            max_seq_len: seq_len as i32,
            max_blocks_per_req: num_pages as i32,
            mask_mode: ffi::WARP34_ATTN_MASK_CAUSAL,
            sliding_window: swa,
            sm_scale,
            query_start_loc: d_qstart.addr() as *const i32,
            context_lens_before: d_ctx.addr() as *const i32,
            seq_lens_after: d_seq.addr() as *const i32,
            block_tables: d_bt.addr() as *const i32,
            write_slot_mapping: core::ptr::null(),
            valid_token_mask: core::ptr::null(),
            valid_req_mask: core::ptr::null(),
            reserved: 0,
        };
        // SAFETY: `layout` and `batch` point to valid device allocations covering `seq_len` tokens.
        let rc = unsafe {
            ffi::warp34_paged_attention_f16(
                &ex,
                &layout,
                &batch,
                d_q_fa.addr() as *const core::ffi::c_void,
                d_o_fa.addr() as *mut core::ffi::c_void,
                nq as i32,
            )
        };
        assert_eq!(rc, 0, "paged_attention_f16 failed for swa={swa}");
        let mut got_o = vec![0u16; h_q_fa.len()];
        d_o_fa.copy_to_host(&mut got_o, &stream).unwrap();
        stream.synchronize().unwrap();

        for &qt in &[0usize, 15, 31, 47, 63] {
            let win_start = if swa > 0 {
                qt.saturating_sub((swa as usize) - 1)
            } else {
                0
            };
            for qh in 0..nq {
                let kvh = qh / (nq / nkv);
                let q_base = (qt * nq + qh) * hd;
                let mut scores = Vec::with_capacity(qt - win_start + 1);
                let mut max_s = f64::NEG_INFINITY;
                for kt in win_start..=qt {
                    let p = block_table[kt / block_size] as usize;
                    let off = kt % block_size;
                    let k_base = p * page_elems + (kvh * block_size + off) * hd;
                    let mut dot = 0.0f64;
                    for d in 0..hd {
                        dot += f16_to_f32(h_q_fa[q_base + d]) as f64
                            * f16_to_f32(h_k_pool[k_base + d]) as f64;
                    }
                    let s = dot * sm_scale as f64;
                    max_s = max_s.max(s);
                    scores.push((kt, s));
                }
                let denom: f64 = scores.iter().map(|&(_, s)| (s - max_s).exp()).sum();
                for d in 0..hd {
                    let mut acc = 0.0f64;
                    for &(kt, s) in &scores {
                        let p = block_table[kt / block_size] as usize;
                        let off = kt % block_size;
                        let v_base = p * page_elems + (kvh * block_size + off) * hd;
                        acc +=
                            ((s - max_s).exp() / denom) * f16_to_f32(h_v_pool[v_base + d]) as f64;
                    }
                    assert!((f16_to_f32(got_o[q_base + d]) as f64 - acc).abs() < 3e-3);
                }
            }
        }

        // 2b. Decode M=1 (scalar paged_attention_kernel<__half>) at qt = 63 must match prefill FA2.
        let d_q_dec = upload_slice(&h_q_fa[(seq_len - 1) * nq * hd..], &stream);
        let d_o_dec = DeviceBuffer::alloc(0, nq * hd * F16_BYTES).unwrap();
        let d_qstart_dec = upload_slice(&[0i32, 1i32], &stream);
        let d_ctx_dec = upload_slice(&[(seq_len - 1) as i32], &stream);
        let dec_batch = ffi::Warp34AttentionBatch {
            num_reqs: 1,
            total_tokens: 1,
            max_q_len: 1,
            max_seq_len: seq_len as i32,
            max_blocks_per_req: num_pages as i32,
            mask_mode: ffi::WARP34_ATTN_MASK_CAUSAL,
            sliding_window: swa,
            sm_scale,
            query_start_loc: d_qstart_dec.addr() as *const i32,
            context_lens_before: d_ctx_dec.addr() as *const i32,
            seq_lens_after: d_seq.addr() as *const i32,
            block_tables: d_bt.addr() as *const i32,
            write_slot_mapping: core::ptr::null(),
            valid_token_mask: core::ptr::null(),
            valid_req_mask: core::ptr::null(),
            reserved: 0,
        };
        // SAFETY: decode batch covers 1 query token over the same `seq_len` paged KV pool.
        let rc = unsafe {
            ffi::warp34_paged_attention_f16(
                &ex,
                &layout,
                &dec_batch,
                d_q_dec.addr() as *const core::ffi::c_void,
                d_o_dec.addr() as *mut core::ffi::c_void,
                nq as i32,
            )
        };
        assert_eq!(rc, 0, "decode paged_attention_f16 failed for swa={swa}");
        let mut got_dec = vec![0u16; nq * hd];
        d_o_dec.copy_to_host(&mut got_dec, &stream).unwrap();
        stream.synchronize().unwrap();
        let prefill_last = &got_o[(seq_len - 1) * nq * hd..];
        for i in 0..nq * hd {
            assert!(
                (f16_to_f32(got_dec[i]) - f16_to_f32(prefill_last[i])).abs() < 3e-3,
                "decode vs prefill mismatch at swa={swa} idx={i}"
            );
        }
    }
}

#[cfg(feature = "cuda")]
#[test]
fn paged_attention_hd128_compressed_kv_and_split_kv_parity() {
    let dev = CudaDevice::set_current(0).unwrap();
    let stream = CudaStream::new(0).unwrap();
    let scratch = DeviceBuffer::alloc(0, 8 * 1024 * 1024).unwrap();
    let mut arena = DeviceArena::new(0, 32 * 1024 * 1024).unwrap();
    let ex = stream.exec(scratch.addr(), scratch.len_bytes);

    let hd = 128usize;
    let nq = 32usize;
    let nkv = 4usize; // GQA=8 (Muse Glimmer TP=2 geometry)
    let gqa = nq / nkv;
    let num_pages = 16usize;
    let seq_len = num_pages * 16; // 256 tokens (triggers short_split Split-KV)
    let sm_scale = 1.0f32 / (hd as f32).sqrt();

    let mut rng = 0x517C_C1B7_2722_0A95u64;
    let mut next_f16 = || -> u16 {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        let val = ((rng & 0xFFFF) as f32 / 65535.0 - 0.5) * 1.5;
        f32_to_f16(val)
    };

    let q_host: Vec<u16> = (0..64 * nq * hd).map(|_| next_f16()).collect();
    let k_host: Vec<u16> = (0..seq_len * nkv * hd).map(|_| next_f16()).collect();
    let v_host: Vec<u16> = (0..seq_len * nkv * hd).map(|_| next_f16()).collect();

    let d_q = arena.upload_slice(&q_host, &stream).unwrap();
    let d_k = arena.upload_slice(&k_host, &stream).unwrap();
    let d_v = arena.upload_slice(&v_host, &stream).unwrap();
    let d_out_fast = DeviceBuffer::alloc(0, 64 * nq * hd * 2).unwrap();
    let d_out_16q = DeviceBuffer::alloc(0, 64 * nq * hd * 2).unwrap();

    let bt: Vec<i32> = (0..num_pages as i32)
        .map(|i| (i * 5 + 3) % (num_pages as i32))
        .collect();
    let slots: Vec<i32> = (0..seq_len)
        .map(|t| bt[t / 16] * 16 + (t % 16) as i32)
        .collect();
    let d_bt = arena.upload_slice(&bt, &stream).unwrap();
    let d_slots = arena.upload_slice(&slots, &stream).unwrap();
    let d_seq = arena.upload_slice(&[seq_len as i32], &stream).unwrap();
    let d_qstart_w = arena
        .upload_slice(&[0i32, seq_len as i32], &stream)
        .unwrap();
    let d_ctx_w = arena.upload_slice(&[0i32], &stream).unwrap();

    let cpu_ref = |q_len: usize, swa: i32| -> Vec<f32> {
        let mut out = vec![0.0f32; q_len * nq * hd];
        let ctx_before = seq_len - q_len;
        for t in 0..q_len {
            let q_pos = ctx_before + t;
            let k_min = if swa > 0 {
                (q_pos as i32 - swa + 1).max(0) as usize
            } else {
                0
            };
            for qh in 0..nq {
                let kvh = qh / gqa;
                let q_off = (t * nq + qh) * hd;
                let mut scores = Vec::with_capacity(q_pos - k_min + 1);
                let mut m = f32::NEG_INFINITY;
                for kp in k_min..=q_pos {
                    let k_off = (kp * nkv + kvh) * hd;
                    let mut dot = 0.0f32;
                    for c in 0..hd {
                        dot += f16_to_f32(q_host[q_off + c]) * f16_to_f32(k_host[k_off + c]);
                    }
                    let sc = dot * sm_scale;
                    if sc > m {
                        m = sc;
                    }
                    scores.push(sc);
                }
                let mut l = 0.0f32;
                let mut acc = vec![0.0f32; hd];
                for (idx, &sc) in scores.iter().enumerate() {
                    let p = (sc - m).exp();
                    l += p;
                    let v_off = ((k_min + idx) * nkv + kvh) * hd;
                    for c in 0..hd {
                        acc[c] += p * f16_to_f32(v_host[v_off + c]);
                    }
                }
                let out_off = (t * nq + qh) * hd;
                for c in 0..hd {
                    out[out_off + c] = acc[c] / l;
                }
            }
        }
        out
    };

    let supports_fp8 = dev.props().unwrap().supports_fp8_kv();
    let mut formats = vec![
        (
            "fp16",
            ffi::WARP34_KV_FORMAT_FP16,
            ffi::WARP34_KV_TRANSFORM_IDENTITY,
            256usize,
            4e-3f32,
        ),
        (
            "q8_0",
            ffi::WARP34_KV_FORMAT_Q8_0,
            ffi::WARP34_KV_TRANSFORM_IDENTITY,
            136usize,
            1.5e-2f32,
        ),
        (
            "q8_0_rot",
            ffi::WARP34_KV_FORMAT_Q8_0,
            ffi::WARP34_KV_TRANSFORM_RADEMACHER_WHT256,
            136usize,
            1.5e-2f32,
        ),
        (
            "tq4_wht128",
            ffi::WARP34_KV_FORMAT_TQ4,
            ffi::WARP34_KV_TRANSFORM_RADEMACHER_WHT256,
            66usize,
            6e-2f32,
        ),
    ];
    if supports_fp8 {
        formats.push((
            "fp8",
            ffi::WARP34_KV_FORMAT_FP8_E4M3,
            ffi::WARP34_KV_TRANSFORM_IDENTITY,
            132usize,
            3.5e-2f32,
        ));
        formats.push((
            "fp8_rot",
            ffi::WARP34_KV_FORMAT_FP8_E4M3,
            ffi::WARP34_KV_TRANSFORM_RADEMACHER_WHT256,
            132usize,
            3.5e-2f32,
        ));
    }

    for (name, fmt, xform, row_bytes, tol_vs_fp32) in formats {
        let head_stride = (16 * row_bytes) as u64;
        let page_stride = (nkv * 16 * row_bytes) as u64;
        let k_pool = DeviceBuffer::alloc(0, num_pages * page_stride as usize).unwrap();
        let v_pool = DeviceBuffer::alloc(0, num_pages * page_stride as usize).unwrap();
        let layout = ffi::Warp34KvLayerLayout {
            k_base: k_pool.addr(),
            v_base: v_pool.addr(),
            k_page_stride_bytes: page_stride,
            k_head_stride_bytes: head_stride,
            k_token_stride_bytes: row_bytes as u64,
            v_page_stride_bytes: page_stride,
            v_head_stride_bytes: head_stride,
            v_token_stride_bytes: row_bytes as u64,
            local_kv_heads: nkv as i32,
            head_dim: hd as i32,
            block_size: 16,
            k_format: fmt,
            v_format: fmt,
            k_transform: xform,
            v_transform: xform,
            namespace_id: ffi::WARP34_KV_NAMESPACE_TARGET_FULL_ATTN,
            layer_id: 0,
            reserved: 0,
        };
        let write_batch = ffi::Warp34AttentionBatch {
            num_reqs: 1,
            total_tokens: seq_len as i32,
            max_q_len: seq_len as i32,
            max_seq_len: seq_len as i32,
            max_blocks_per_req: num_pages as i32,
            mask_mode: ffi::WARP34_ATTN_MASK_CAUSAL,
            sliding_window: 0,
            sm_scale,
            query_start_loc: d_qstart_w as *const i32,
            context_lens_before: d_ctx_w as *const i32,
            seq_lens_after: d_seq as *const i32,
            block_tables: d_bt as *const i32,
            write_slot_mapping: d_slots as *const i32,
            valid_token_mask: core::ptr::null(),
            valid_req_mask: core::ptr::null(),
            reserved: 0,
        };
        // SAFETY: All device pointers belong to live allocations sized for `seq_len` tokens.
        let rc_w = unsafe {
            ffi::warp34_kv_cache_write(
                &ex,
                &layout,
                &write_batch,
                d_k as *const core::ffi::c_void,
                d_v as *const core::ffi::c_void,
            )
        };
        assert_eq!(rc_w, 0, "kv_cache_write hd128 failed for {name}");

        for (q_len, swa, force_prefill) in [
            (1usize, 0i32, None),
            (1usize, 64i32, None),
            (16usize, 0i32, None),
            (16usize, 64i32, None),
            (64usize, 0i32, Some(1i32)),
            (64usize, 64i32, Some(1i32)),
            (64usize, 0i32, Some(2i32)),
        ] {
            let d_qstart = arena.upload_slice(&[0i32, q_len as i32], &stream).unwrap();
            let d_ctx = arena
                .upload_slice(&[(seq_len - q_len) as i32], &stream)
                .unwrap();
            let batch = ffi::Warp34AttentionBatch {
                num_reqs: 1,
                total_tokens: q_len as i32,
                max_q_len: q_len as i32,
                max_seq_len: seq_len as i32,
                max_blocks_per_req: num_pages as i32,
                mask_mode: ffi::WARP34_ATTN_MASK_CAUSAL,
                sliding_window: swa,
                sm_scale,
                query_start_loc: d_qstart as *const i32,
                context_lens_before: d_ctx as *const i32,
                seq_lens_after: d_seq as *const i32,
                block_tables: d_bt as *const i32,
                write_slot_mapping: core::ptr::null(),
                valid_token_mask: core::ptr::null(),
                valid_req_mask: core::ptr::null(),
                reserved: 0,
            };
            // SAFETY: Device buffers are sized for up to 64 query tokens and `seq_len` KV tokens.
            let rc_fast = unsafe {
                if let Some(mode) = force_prefill {
                    ffi::warp34_paged_attention_f16_force_kernel_for_test(
                        &ex,
                        &layout,
                        &batch,
                        d_q as *const core::ffi::c_void,
                        d_out_fast.addr() as *mut core::ffi::c_void,
                        nq as i32,
                        mode,
                    )
                } else {
                    ffi::warp34_paged_attention_f16(
                        &ex,
                        &layout,
                        &batch,
                        d_q as *const core::ffi::c_void,
                        d_out_fast.addr() as *mut core::ffi::c_void,
                        nq as i32,
                    )
                }
            };
            assert_eq!(
                rc_fast, 0,
                "fast hd128 attn failed for {name} q={q_len} swa={swa} mode={force_prefill:?}"
            );
            // SAFETY: Device buffers are sized for up to 64 query tokens and `seq_len` KV tokens.
            let rc_16q = unsafe {
                ffi::warp34_paged_attention_f16_force_kernel_for_test(
                    &ex,
                    &layout,
                    &batch,
                    d_q as *const core::ffi::c_void,
                    d_out_16q.addr() as *mut core::ffi::c_void,
                    nq as i32,
                    0,
                )
            };
            assert_eq!(rc_16q, 0, "16q hd128 ref failed for {name} q={q_len}");
            let elems = q_len * nq * hd;
            let mut got_fast = vec![0u16; elems];
            let mut got_16q = vec![0u16; elems];
            d_out_fast.copy_to_host(&mut got_fast, &stream).unwrap();
            d_out_16q.copy_to_host(&mut got_16q, &stream).unwrap();
            stream.synchronize().unwrap();

            let mut max_kernel_diff = 0.0f32;
            for i in 0..elems {
                let d = (f16_to_f32(got_fast[i]) - f16_to_f32(got_16q[i])).abs();
                if d > max_kernel_diff {
                    max_kernel_diff = d;
                }
            }
            assert!(
                max_kernel_diff < 2e-3,
                "hd128 kernel mismatch vs 16q for {name} q={q_len} swa={swa} mode={force_prefill:?}: max_diff={max_kernel_diff}"
            );

            if q_len <= 16 {
                let ref_f32 = cpu_ref(q_len, swa);
                let mut max_fp32_err = 0.0f32;
                for i in 0..elems {
                    let e = (f16_to_f32(got_fast[i]) - ref_f32[i]).abs();
                    if e > max_fp32_err {
                        max_fp32_err = e;
                    }
                }
                assert!(
                    max_fp32_err < tol_vs_fp32,
                    "hd128 accuracy mismatch vs FP32 for {name} q={q_len} swa={swa}: max_err={max_fp32_err} >= {tol_vs_fp32}"
                );
            }
        }
    }
}
