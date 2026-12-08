#![cfg(feature = "cuda")]
mod common;

use std::{sync::atomic::Ordering, time::Duration};
use warp34_host::{
    cache::KvFormatPolicy,
    engine_worker::{EngineWorker, GenerationEvent},
    model::Qwen3_5Engine,
    parser::SamplingParams,
    scheduler::SchedulerConfig,
};

static GPU_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

// Run under flock /tmp/warp34-gpu1.lock with CUDA_VISIBLE_DEVICES=1.
#[test]
fn serving_sixteen_requests_reach_b16() {
    let _guard = GPU_LOCK.lock().unwrap_or_else(|error| error.into_inner());
    if common::require_or_skip_cached_model("Qwen/Qwen3.5-4B", "serving_sixteen_requests_reach_b16")
        .is_none()
    {
        return;
    }
    let worker = EngineWorker::from_loader(|| {
        let engine = Qwen3_5Engine::load_for_serving("Qwen/Qwen3.5-4B", 1, KvFormatPolicy::Tq4, Some(256), true, 16)
            .map_err(|e| e.to_string())?;
        let rank = &engine.ranks[0];
        let state_bytes: usize = rank.state_pool.layers.iter()
            .map(|l| l.conv_state.len_bytes + l.ssm_state.len_bytes).sum();
        let kv_bytes: usize = rank.kv_pool.layers.iter()
            .map(|l| l.k_buf.len_bytes + l.v_buf.len_bytes).sum();
        eprintln!("capacity resources: state_slots={} state_bytes={state_bytes} kv_pages={} kv_bytes={kv_bytes} weight_used={} weight_capacity={} scratch_capacity={} min_headroom={}",
            rank.state_pool.total_slots, rank.kv_pool.num_pages,
            rank.weight_arena.used(), rank.weight_arena.capacity(), rank.scratch_arena.capacity(),
            warp34_host::cuda::MIN_HEADROOM_BYTES);
        Ok(engine)
    }, SchedulerConfig::default()).unwrap();
    tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap()
        .block_on(async {
            let mut streams = Vec::new();
            for i in 0..16 {
                streams.push(
                    worker
                        .submit(
                            vec![100 + i, 200, 300],
                            SamplingParams {
                                max_tokens: 8,
                                ignore_eos: true,
                                temperature: 0.0,
                                ..SamplingParams::default()
                            },
                            None,
                        )
                        .unwrap(),
                );
            }
            let result = tokio::time::timeout(Duration::from_secs(180), async {
                for stream in &mut streams {
                    let mut tokens = 0;
                    let mut finished = false;
                    while let Some(event) = stream.events.recv().await {
                        match event {
                            GenerationEvent::Token { .. } => tokens += 1,
                            GenerationEvent::Finished { .. } => {
                                finished = true;
                                break;
                            }
                            GenerationEvent::Error(e) => return Err(e.to_string()),
                        }
                    }
                    if !finished || tokens != 8 {
                        return Err(format!("finished={finished}, tokens={tokens}"));
                    }
                }
                Ok(())
            })
            .await;
            worker.shutdown().await.unwrap();
            result.unwrap().unwrap();
            let peak = worker.stats.peak_active.load(Ordering::Relaxed);
            let mask = worker.stats.decode_bucket_mask.load(Ordering::Relaxed);
            eprintln!("serving capacity: peak_active={peak}, decode_bucket_mask={mask:#x}");
            assert_eq!(peak, 16);
            assert_ne!(mask & (1 << 4), 0, "B16 must be captured");
        });
}

#[test]
fn single_client_27b_hgptq_serving_allocates_262k_tq4_context() {
    let _guard = GPU_LOCK.lock().unwrap_or_else(|error| error.into_inner());
    let Some(model_dir) = common::require_or_skip_cached_model(
        "nchapman/Qwen3.8-27B-W4A16-HGPTQ",
        "single_client_27b_hgptq_serving_allocates_262k_tq4_context",
    ) else {
        return;
    };
    let engine = Qwen3_5Engine::load_for_serving(
        model_dir.to_str().unwrap(),
        1,
        KvFormatPolicy::Tq4,
        Some(16_384),
        true,
        1,
    )
    .expect("single-client 27B HGPTQ must preserve the 262k TQ4 capacity target");
    assert_eq!(engine.ranks[0].kv_pool.num_pages, 16_384);
    assert!(engine.ranks[0].state_pool.total_slots >= 3);
    let ckpt = engine.ranks[0]
        .checkpoint_pool
        .as_ref()
        .expect("serving must allocate tiered WHT128-Q8_0 checkpoint pool");
    assert!(ckpt.total_slots >= 24);
    assert_eq!(ckpt.allocated_host_slots(), 0);
}

#[test]
fn single_client_27b_mtp_fits_both_long_context_budgets() {
    let _guard = GPU_LOCK.lock().unwrap_or_else(|error| error.into_inner());
    use warp34_host::proposer::{SpeculativeConfig, SpeculativeKind};

    let Some(model_dir) = common::require_or_skip_cached_model(
        "nchapman/Qwen3.8-27B-W4A16-HGPTQ",
        "single_client_27b_mtp_fits_both_long_context_budgets",
    ) else {
        return;
    };
    for pages in [14_336, 16_384] {
        let mut engine = Qwen3_5Engine::load_for_serving_with_mtp(
            model_dir.to_str().unwrap(),
            1,
            KvFormatPolicy::Tq4,
            Some(pages),
            true,
            1,
            true,
        )
        .unwrap_or_else(|error| panic!("target allocation failed at {pages} pages: {error}"));
        engine
            .enable_speculative(&SpeculativeConfig {
                kind: SpeculativeKind::Mtp,
                draft_model: None,
                mtp_k: 3,
                dflash_block_size: None,
            })
            .unwrap_or_else(|error| panic!("MTP allocation failed at {pages} pages: {error}"));
        assert_eq!(engine.ranks[0].kv_pool.num_pages, pages);
        assert!(engine.ranks[0].state_pool.total_slots >= 3);
    }
}

#[test]
fn single_client_27b_dflash_serving_preserves_32k_context() {
    use warp34_host::proposer::{SpeculativeConfig, SpeculativeKind};

    let _guard = GPU_LOCK.lock().unwrap_or_else(|error| error.into_inner());
    let Some(target) = common::require_or_skip_cached_model(
        "nchapman/Qwen3.8-27B-W4A16-HGPTQ",
        "single_client_27b_dflash_serving_preserves_32k_context",
    ) else {
        return;
    };
    let Some(draft) = common::require_or_skip_cached_model(
        "nchapman/Qwen3.8-27B-DFlash2-W4A16-HGPTQ",
        "single_client_27b_dflash_serving_preserves_32k_context",
    ) else {
        return;
    };
    let engine = Qwen3_5Engine::load_for_serving_with_speculative(
        target.to_str().unwrap(),
        1,
        KvFormatPolicy::Tq4,
        Some(2048),
        true,
        1,
        Some(&SpeculativeConfig {
            kind: SpeculativeKind::DFlash2,
            draft_model: Some(draft.to_str().unwrap().to_owned()),
            mtp_k: 3,
            dflash_block_size: None,
        }),
    )
    .expect("single-client DFlash must not require the preferred 24-slot state pool");
    assert_eq!(engine.ranks[0].kv_pool.num_pages, 2048);
    assert!(engine.ranks[0].state_pool.total_slots >= 11);
    drop(engine);

    let auto_engine = Qwen3_5Engine::load_for_serving_with_auto_fit(
        target.to_str().unwrap(),
        1,
        KvFormatPolicy::Tq4,
        true,
        None,
        true,
        6,
        Some(&SpeculativeConfig {
            kind: SpeculativeKind::DFlash2,
            draft_model: Some(draft.to_str().unwrap().to_owned()),
            mtp_k: 3,
            dflash_block_size: None,
        }),
        &[],
    )
    .expect("single-client 27B DFlash2 auto-fit must select tq4_all and 262k context on 24 GiB");
    let fit = auto_engine
        .serving_fit
        .expect("serving_fit must be populated");
    assert!(
        matches!(fit.kv_policy, KvFormatPolicy::Tq4 | KvFormatPolicy::Tq4All),
        "expected Tq4 or Tq4All, got {:?}",
        fit.kv_policy
    );
    assert_eq!(
        fit.kv_policy_auto_adjusted,
        fit.kv_policy == KvFormatPolicy::Tq4All
    );
    assert!(fit.kv_pages_auto_fitted);
    if fit.kv_policy == KvFormatPolicy::Tq4 || fit.min_free_vram_bytes >= 24_203 * 1024 * 1024 {
        assert_eq!(auto_engine.ranks[0].kv_pool.num_pages, 16_384);
    } else {
        assert!(
            auto_engine.ranks[0].kv_pool.num_pages >= 14_336,
            "expected >= 14_336 KV pages when min_free_vram_bytes={} MiB, got {}",
            fit.min_free_vram_bytes / (1024 * 1024),
            auto_engine.ranks[0].kv_pool.num_pages,
        );
        assert_eq!(auto_engine.ranks[0].kv_pool.num_pages, fit.kv_pages);
    }
    assert!(auto_engine.ranks[0].state_pool.total_slots >= 11);
    let auto_ckpt = auto_engine.ranks[0]
        .checkpoint_pool
        .as_ref()
        .expect("27B DFlash2 at 262k context must allocate tiered WHT128-Q8_0 checkpoint pool");
    assert!(
        auto_ckpt.total_slots >= 24 && auto_ckpt.host_slots >= 16,
        "27B DFlash2 at 262k context must retain tiered checkpoints without starving M=8 verify slots, got vram={} host={}",
        auto_ckpt.vram_slots,
        auto_ckpt.host_slots
    );
    assert_eq!(auto_ckpt.allocated_host_slots(), 0);
}

#[test]
fn concurrent_27b_mtp_serving_allocates_verify_and_burst_state_slots() {
    use warp34_host::proposer::{SpeculativeConfig, SpeculativeKind};

    let _guard = GPU_LOCK.lock().unwrap_or_else(|error| error.into_inner());
    let Some(target) = common::require_or_skip_cached_model(
        "nchapman/Qwen3.8-27B-W4A16-HGPTQ",
        "concurrent_27b_mtp_serving_allocates_verify_and_burst_state_slots",
    ) else {
        return;
    };
    let engine = Qwen3_5Engine::load_for_serving_with_speculative(
        target.to_str().unwrap(),
        1,
        KvFormatPolicy::Tq4,
        Some(4096),
        true,
        4,
        Some(&SpeculativeConfig {
            kind: SpeculativeKind::Mtp,
            draft_model: None,
            mtp_k: 3,
            dflash_block_size: None,
        }),
    )
    .expect("concurrent 27B MTP serving must fit 4096 KV pages");
    assert_eq!(engine.ranks[0].kv_pool.num_pages, 4096);
    assert!(
        engine.ranks[0].state_pool.total_slots >= 20,
        "4-slot MTP serving needs >= 20 GDN state slots (12 private + 4 locked + 4 verify), got {}",
        engine.ranks[0].state_pool.total_slots,
    );
}

#[test]
fn flash_next_serving_mtp_and_dflash2_allocate_state_pools_tp1_and_tp2() {
    use warp34_host::proposer::{SpeculativeConfig, SpeculativeKind};

    let _guard = GPU_LOCK.lock().unwrap_or_else(|error| error.into_inner());
    let Some(target) = common::require_or_skip_cached_model(
        "nchapman/Qwen3.8-Flash-Next-W4A16-HGPTQ",
        "flash_next_serving_mtp_and_dflash2_allocate_state_pools_tp1_and_tp2",
    ) else {
        return;
    };
    let Some(draft) = common::require_or_skip_cached_model(
        "nchapman/Qwen3.8-Flash-Next-DFlash2-W4A16-HGPTQ",
        "flash_next_serving_mtp_and_dflash2_allocate_state_pools_tp1_and_tp2",
    ) else {
        return;
    };
    if warp34_host::cuda::CudaDevice::set_current(1).is_ok() {
        let engine_tp2_mtp = Qwen3_5Engine::load_for_serving_with_speculative(
            target.to_str().unwrap(),
            2,
            KvFormatPolicy::Tq4,
            Some(4096),
            true,
            4,
            Some(&SpeculativeConfig {
                kind: SpeculativeKind::Mtp,
                draft_model: None,
                mtp_k: 3,
                dflash_block_size: None,
            }),
        )
        .expect("TP=2 Flash-Next MTP-3 serving at 4096 KV pages must fit in 24 GiB/rank");
        assert_eq!(engine_tp2_mtp.ranks[0].kv_pool.num_pages, 4096);
        assert!(
            engine_tp2_mtp.ranks[0].state_pool.total_slots >= 18,
            "TP=2 Flash-Next MTP-3 serving needs >= 18 GDN state slots, got {}",
            engine_tp2_mtp.ranks[0].state_pool.total_slots,
        );
        assert_eq!(
            engine_tp2_mtp.ranks[0].state_pool.total_slots,
            engine_tp2_mtp.ranks[1].state_pool.total_slots,
            "TP=2 MTP-3 ranks must allocate identical GDN state pool slot counts",
        );
        drop(engine_tp2_mtp);

        let engine_tp2_dflash = Qwen3_5Engine::load_for_serving_with_speculative(
            target.to_str().unwrap(),
            2,
            KvFormatPolicy::Tq4,
            Some(4096),
            true,
            4,
            Some(&SpeculativeConfig {
                kind: SpeculativeKind::DFlash2,
                draft_model: Some(draft.to_str().unwrap().to_owned()),
                mtp_k: 3,
                dflash_block_size: None,
            }),
        )
        .expect("TP=2 Flash-Next DFlash2 serving at 4096 KV pages must fit in 24 GiB/rank");
        assert_eq!(engine_tp2_dflash.ranks[0].kv_pool.num_pages, 4096);
        assert!(
            engine_tp2_dflash.ranks[0].state_pool.total_slots >= 13,
            "TP=2 Flash-Next DFlash2 serving needs >= 13 GDN state slots, got {}",
            engine_tp2_dflash.ranks[0].state_pool.total_slots,
        );
        assert_eq!(
            engine_tp2_dflash.ranks[0].state_pool.total_slots,
            engine_tp2_dflash.ranks[1].state_pool.total_slots,
            "TP=2 DFlash2 ranks must allocate identical GDN state pool slot counts",
        );
    }
}

#[test]
fn invalid_serving_capacity_fails_before_model_resolution() {
    for max_num_seqs in [0, usize::MAX / 4 + 1, usize::MAX] {
        let error = Qwen3_5Engine::load_for_serving(
            "/nonexistent/invalid-capacity-must-not-resolve",
            1,
            KvFormatPolicy::Tq4,
            Some(256),
            true,
            max_num_seqs,
        )
        .err()
        .expect("invalid capacity must fail")
        .to_string();
        assert!(error.contains("serving max_num_seqs"), "{error}");
    }
}
