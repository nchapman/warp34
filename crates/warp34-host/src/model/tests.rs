//! Model serving capacity and tokenizer regression tests.

#[cfg(feature = "cuda")]
mod dflash_serving_preflight_tests {
    use super::*;

    #[test]
    fn dflash_missing_draft_fails_before_target_gpu_loading() {
        let target = tempfile::tempdir().unwrap();
        let config = crate::proposer::SpeculativeConfig {
            kind: crate::proposer::SpeculativeKind::DFlash2,
            draft_model: None,
            mtp_k: 1,
            dflash_block_size: None,
        };
        let error = Qwen3_5Engine::load_for_serving_with_speculative(
            target.path().to_str().unwrap(),
            1,
            KvFormatPolicy::Tq4,
            Some(16384),
            false,
            1,
            Some(&config),
        )
        .err()
        .expect("missing draft must fail before any target allocation");
        assert!(error.to_string().contains("requires --draft-model"));
    }

    #[test]
    fn dflash_reserve_changes_placement_and_live_pool_admission() {
        use super::super::rank::{clamp_state_slots, plan_host_embed_with_budget};
        let mut cfg = ModelConfig::from_drafter_json(&serde_json::json!({
            "hidden_size": 5120, "intermediate_size": 17408,
            "num_attention_heads": 40, "num_key_value_heads": 4,
            "head_dim": 128, "num_hidden_layers": 5, "vocab_size": 152064
        }))
        .unwrap();
        cfg.tie_word_embeddings = false;
        let gib = 1024 * 1024 * 1024;
        let weights = 12 * gib;
        let reserve = gib;
        let steady = 4 * gib;
        let free = weights + gib + steady;
        let placement = |extra| {
            plan_host_embed_with_budget(&cfg, weights, gib, gib / 8, free, 0, Some(steady + extra))
        };
        assert!(!placement(0).1);
        assert!(placement(reserve).1);
        let plan = |extra| {
            crate::cuda::CapacityPlanner::plan_with_headroom(
                free,
                free,
                weights,
                gib,
                gib,
                gib / 256,
                Some(256),
                2 * gib + extra,
            )
        };
        assert_eq!(plan(0).unwrap().max_kv_pages_per_layer, 256);
        assert!(plan(reserve).is_err());
        assert_eq!(
            clamp_state_slots(24, 24 * 1024 + reserve, reserve, 1024),
            24
        );
        assert!(clamp_state_slots(24, 24 * 1024 + reserve - 1, reserve, 1024) < 24);
    }
}

use super::*;

#[cfg(test)]
mod serving_capacity_tests {
    use super::*;

    fn sample_qwen4_exp_config() -> ModelConfig {
        let qfn_json: serde_json::Value = serde_json::from_str(
            r#"{
            "architectures": ["Qwen4ExpForConditionalGeneration"],
            "model_type": "qwen4_exp",
            "quantization_config": {
                "bits": 4,
                "group_size": 128,
                "packing_format": "auto_round:auto_gptq",
                "quant_method": "auto-round",
                "sym": true
            },
            "text_config": {
                "model_type": "qwen4_exp_text",
                "hidden_size": 2560,
                "num_hidden_layers": 48,
                "num_attention_heads": 24,
                "num_key_value_heads": 2,
                "head_dim": 256,
                "vocab_size": 248320,
                "rms_norm_eps": 1e-6,
                "hc_count": 4,
                "hc_lowrank": 320,
                "indexer_n_heads": 4,
                "indexer_kv_heads": 1,
                "indexer_head_dim": 128,
                "indexer_budget": 2048,
                "indexer_compress_ratio": 4,
                "linear_num_key_heads": 16,
                "linear_num_value_heads": 48,
                "linear_key_head_dim": 128,
                "linear_value_head_dim": 128,
                "linear_conv_kernel_dim": 4,
                "num_experts": 512,
                "num_experts_per_tok": 10,
                "moe_intermediate_size": 640,
                "shared_expert_intermediate_size": 640,
                "ple_layer_ids": [2],
                "ple_embed_dim": 2560,
                "ple_conv_kernel_size": 4,
                "ngram_size": 3,
                "heads_per_ngram": 8,
                "ngram_vocab_size_base": 20000000,
                "make_ngram_vocab_size_divisible_by": 128,
                "split_ngram_parts": 128,
                "ple_embedding_dtype": "float8_e4m3fn",
                "mtp_num_hidden_layers": 1,
                "mtp_use_dedicated_embeddings": false
            }
        }"#,
        )
        .unwrap();
        ModelConfig::from_json(&qfn_json).unwrap()
    }

    #[test]
    fn normalize_hf_tokenizer_clears_embedded_truncation() {
        let mut tok = Tokenizer::new(tokenizers::models::wordlevel::WordLevel::default());
        tok.with_pre_tokenizer(Some(tokenizers::pre_tokenizers::whitespace::Whitespace));
        tok.add_tokens(&[
            tokenizers::AddedToken::from("hello", false),
            tokenizers::AddedToken::from("world", false),
        ]);
        tok.with_truncation(Some(tokenizers::TruncationParams {
            max_length: 2,
            ..Default::default()
        }))
        .unwrap();
        let prompt = "hello world hello world hello";
        assert_eq!(tok.encode(prompt, false).unwrap().get_ids().len(), 2);

        let tok = normalize_hf_tokenizer(tok);
        assert_eq!(tok.encode(prompt, false).unwrap().get_ids().len(), 5);
    }

    #[test]
    fn load_first_parsable_tokenizer_falls_through_to_compat() {
        // Qwen4 layout: root tokenizer.json is a native-encoder file that the
        // `tokenizers` crate cannot parse; the HF BPE lives under tokenizer-compat.
        let dir = tempfile::tempdir().unwrap();
        let compat_dir = dir.path().join("tokenizer-compat");
        std::fs::create_dir(&compat_dir).unwrap();

        let mut valid = Tokenizer::new(tokenizers::models::wordlevel::WordLevel::default());
        valid.with_pre_tokenizer(Some(tokenizers::pre_tokenizers::whitespace::Whitespace));
        valid.add_tokens(&[
            tokenizers::AddedToken::from("hello", false),
            tokenizers::AddedToken::from("world", false),
        ]);
        let compat_path = compat_dir.join("tokenizer.json");
        valid.save(&compat_path, false).unwrap();

        let root_path = dir.path().join("tokenizer.json");
        std::fs::write(&root_path, b"{\"not\": \"a tokenizers crate file\"}").unwrap();

        // Root exists but is unparseable: must fall through to the compat file
        // instead of silently yielding no tokenizer.
        let candidates = vec![root_path.clone(), compat_path.clone()];
        let tok = super::load_first_parsable_tokenizer(&candidates)
            .expect("compat tokenizer must be loaded");
        assert_eq!(tok.encode("hello world", false).unwrap().get_ids().len(), 2);

        // A parseable root tokenizer still wins (preference order is preserved).
        let mut root_valid = Tokenizer::new(tokenizers::models::wordlevel::WordLevel::default());
        root_valid.with_pre_tokenizer(Some(tokenizers::pre_tokenizers::whitespace::Whitespace));
        root_valid.add_tokens(&[
            tokenizers::AddedToken::from("root", false),
            tokenizers::AddedToken::from("only", false),
        ]);
        root_valid.save(&root_path, false).unwrap();
        let tok = super::load_first_parsable_tokenizer(&candidates).unwrap();
        assert_eq!(tok.encode("root only", false).unwrap().get_ids().len(), 2);

        // Nothing parses -> None (and the caller reports the failure).
        std::fs::write(&root_path, b"broken").unwrap();
        std::fs::write(&compat_path, b"broken").unwrap();
        assert!(super::load_first_parsable_tokenizer(&candidates).is_none());
    }

    #[test]
    fn serving_budget_is_checked() {
        assert_eq!(serving_state_slots(1).unwrap(), 8);
        assert_eq!(serving_state_slots(2).unwrap(), 8);
        assert_eq!(serving_state_slots(16).unwrap(), 64);
        assert!(serving_state_slots(0).is_err());
        assert!(serving_state_slots(usize::MAX / 4 + 1).is_err());
    }

    #[test]
    fn legacy_pool_budget_charges_allocated_capacity_for_state() {
        // DeviceArena reserves capacity even when uploads leave most of it unused.
        let weights = super::super::rank::pool_weight_budget(false, 200, 600);
        let slots = clamp_state_slots(64, 1200, weights + 100 + 100 + 100, 50);
        assert_eq!(slots, 6);
        assert!(600 + 100 + 100 + 100 + slots * 50 <= 1200);
    }

    #[test]
    fn legacy_pool_budget_charges_allocated_capacity_for_kv() {
        let weights = super::super::rank::pool_weight_budget(false, 200, 600);
        let plan = crate::cuda::CapacityPlanner::plan_with_headroom(
            1200, 1200, weights, 100, 300, 50, None, 100,
        )
        .unwrap();
        assert_eq!(plan.max_kv_pages_per_layer, 2);
        assert!(
            crate::cuda::CapacityPlanner::plan_with_headroom(
                1200,
                1200,
                weights,
                100,
                300,
                50,
                Some(3),
                100,
            )
            .is_err()
        );
        // Live free VRAM already includes allocated capacity; keep its cancellation basis.
        assert_eq!(super::super::rank::pool_weight_budget(true, 200, 600), 200);
        assert_eq!(super::super::rank::pool_weight_budget(false, 600, 600), 600);
    }

    #[test]
    fn serving_budget_respects_memory_clamp() {
        assert_eq!(clamp_state_slots(64, 1000, 400, 10), 60);
        assert_eq!(clamp_state_slots(64, 2000, 400, 10), 64);
        assert_eq!(clamp_state_slots(24, 2000, 400, 10), 24);
        assert_eq!(clamp_state_slots(10, 2000, 400, 10), 10);
        assert_eq!(clamp_state_slots(64, 400, 400, 10), 3);
        assert_eq!(clamp_state_slots(64, 410, 400, 10), 3);
        assert_eq!(clamp_state_slots(64, 0, 400, 0), 64);
    }

    #[test]
    fn plan_tiered_moe_hot_per_layer_adapts_and_clamps_bounds() {
        let cfg = sample_qwen4_exp_config();
        let gib = 1024 * 1024 * 1024;

        // Non-tiered model returns (0, 0)
        let mut dense_cfg = cfg.clone();
        dense_cfg.num_experts = 0;
        assert_eq!(
            plan_tiered_moe_hot_per_layer(&dense_cfg, 1, 20 * gib, gib, gib),
            (0, 0)
        );

        // Uncapped smooth scaling: `plan_tiered_moe_hot_per_layer` fills available VRAM above
        // fixed overhead (8-aligned) up to `local_experts` rather than artificially capping at
        // 96/104/160. Plain mode (`native_mtp = false`) frees the unused MTP reserve for more
        // hot experts.
        let (hot_tp1_mtp, _) = plan_tiered_moe_hot_per_layer(
            &cfg,
            1,
            19_600 * 1024 * 1024,
            gib + 38 * 1024 * 1024,
            450 * 1024 * 1024,
        );
        assert!(hot_tp1_mtp > TIERED_MOE_TP1_COMPACT_KV_DEFAULT_HOT);
        let (hot_tp1_plain, _) = plan_tiered_moe_hot_per_layer_with_options(
            &cfg,
            1,
            19_600 * 1024 * 1024,
            gib + 38 * 1024 * 1024,
            450 * 1024 * 1024,
            false,
            0,
        );
        assert!(hot_tp1_plain > hot_tp1_mtp);
        let (hot_tp1_4k_kv, _) = plan_tiered_moe_hot_per_layer(
            &cfg,
            1,
            19_600 * 1024 * 1024,
            2 * gib,
            450 * 1024 * 1024,
        );
        assert!(hot_tp1_4k_kv < hot_tp1_mtp);

        let (hot_tp2_default, _) = plan_tiered_moe_hot_per_layer(
            &cfg,
            2,
            22_500 * 1024 * 1024,
            gib + 38 * 1024 * 1024,
            450 * 1024 * 1024,
        );
        let (hot_tp2_plain, _) = plan_tiered_moe_hot_per_layer_with_options(
            &cfg,
            2,
            22_500 * 1024 * 1024,
            gib + 38 * 1024 * 1024,
            450 * 1024 * 1024,
            false,
            0,
        );
        assert!(hot_tp2_plain > TIERED_MOE_TP2_DEFAULT_HOT);
        assert!(hot_tp2_plain > hot_tp2_default);

        // On high-VRAM datacenter GPUs (e.g. 40 GiB / 80 GiB A100), `plan_tiered_moe_hot_per_layer`
        // scales smoothly to 100% full GPU residency (`512` on TP=1, `256` on TP=2).
        let (hot_tp1_a100_80g, _) = plan_tiered_moe_hot_per_layer(&cfg, 1, 70 * gib, 2 * gib, gib);
        assert_eq!(hot_tp1_a100_80g, 512);
        let (hot_tp2_a100_40g, _) = plan_tiered_moe_hot_per_layer(&cfg, 2, 38 * gib, 2 * gib, gib);
        assert_eq!(hot_tp2_a100_40g, 256);

        // When DFlash2 reserve exceeds default MTP/graph reserve (e.g. 24 GiB sm_89 TP=2
        // Flash-Next serving at 4096 KV pages), `plan_tiered_moe_hot_per_layer_with_dflash`
        // steps `hot_per_layer` down so target GDN state slots are preserved.
        let (hot_without_dflash, _) = plan_tiered_moe_hot_per_layer_with_dflash(
            &cfg,
            2,
            13_200 * 1024 * 1024,
            1_800 * 1024 * 1024,
            600 * 1024 * 1024,
            0,
        );
        let (hot_with_dflash, _) = plan_tiered_moe_hot_per_layer_with_dflash(
            &cfg,
            2,
            13_200 * 1024 * 1024,
            1_800 * 1024 * 1024,
            600 * 1024 * 1024,
            2_400 * 1024 * 1024,
        );
        assert!(hot_with_dflash < hot_without_dflash);

        // TP=2 at 12288 pages + MTP reserve and 1.2 GiB state pool:
        // exact 2-aligned hot_per_layer = 102, fitting within 19_600 MiB.
        let base_plus_kv_12k = gib + 1536 * 1024 * 1024 + 1824 * 1024 * 1024;
        let min_state_12k = 1200 * 1024 * 1024;
        let (hot_tp2_12k, reserve_12k) = plan_tiered_moe_hot_per_layer(
            &cfg,
            2,
            19_600 * 1024 * 1024,
            base_plus_kv_12k,
            min_state_12k,
        );
        assert_eq!(hot_tp2_12k, 102);
        assert!(base_plus_kv_12k + min_state_12k + reserve_12k <= 19_600 * 1024 * 1024);

        // Insufficient VRAM falls back to min_hot (16 on TP=1, 32 on TP=2)
        let (hot_tp1_min, _) = plan_tiered_moe_hot_per_layer(&cfg, 1, gib, 2 * gib, gib);
        assert_eq!(hot_tp1_min, TIERED_MOE_TP1_MIN_HOT_EXPERTS);
        let (hot_tp2_min, _) = plan_tiered_moe_hot_per_layer(&cfg, 2, gib, 2 * gib, gib);
        assert_eq!(hot_tp2_min, TIERED_MOE_TP2_MIN_HOT_EXPERTS);

        // Compact 8–12 GiB GPU regime (TP=1 ~3.24 GiB post-weight, TP=2 ~4.59 GiB post-weight):
        // selects `TIERED_MOE_TP1_MIN_HOT_EXPERTS` (16) hot experts/layer while reserving
        // `TIERED_MOE_COMPACT_STAGE_RESERVE_SLOTS * exp_bytes` double-buffered staging.
        let mib = 1024 * 1024;
        let exp_bytes = cfg
            .moe_expert_pack_layout()
            .expect("qwen4_exp expert layout")
            .stride;
        let (hot_3060ti_tp1, reserve_3060ti_tp1) =
            plan_tiered_moe_hot_per_layer(&cfg, 1, 3316 * mib, 584 * mib, 237 * mib);
        assert_eq!(hot_3060ti_tp1, TIERED_MOE_TP1_MIN_HOT_EXPERTS);
        assert_eq!(
            reserve_3060ti_tp1,
            (48 * TIERED_MOE_TP1_MIN_HOT_EXPERTS + TIERED_MOE_COMPACT_STAGE_RESERVE_SLOTS)
                * exp_bytes
        );
        assert!(584 * mib + 237 * mib + reserve_3060ti_tp1 <= 3316 * mib);
        let (hot_3060ti_tp2, reserve_3060ti_tp2) =
            plan_tiered_moe_hot_per_layer(&cfg, 2, 4702 * mib, 548 * mib, 252 * mib);
        assert_eq!(hot_3060ti_tp2, TIERED_MOE_TP1_MIN_HOT_EXPERTS);
        assert_eq!(
            reserve_3060ti_tp2,
            (48 * TIERED_MOE_TP1_MIN_HOT_EXPERTS + TIERED_MOE_COMPACT_STAGE_RESERVE_SLOTS)
                * exp_bytes
        );
        assert!(548 * mib + 252 * mib + reserve_3060ti_tp2 <= 4702 * mib);

        // Mixed W2/W4 HGPTQ-RCO (36 GDN layers @ 1,196 KiB W2 + 12 QSA layers @ 2,036 KiB W4 =
        // 65,488 KiB = 63.95 MiB/hot step instead of 95.625 MiB pure-W4): `plan_tiered_moe_hot_per_layer`
        // divides available VRAM by `actual_per_hot_step`, allowing TP=2 at 8,192 TQ4 KV pages
        // (~128K context) + MTP-3 on 24 GiB cards to reach `TIERED_MOE_TP2_DEFAULT_HOT` (160)
        // instead of stepping down to 112.
        let mut rco_targets_w2 = Vec::new();
        let mut rco_targets_w4 = Vec::new();
        for layer in 0..48usize {
            let pat = format!(
                "re:.*(?<!mtp\\.)layers\\.{layer}\\.mlp\\.experts\\.\\d+\\.(gate_proj|up_proj|down_proj)$"
            );
            if (layer + 1).is_multiple_of(4) {
                rco_targets_w4.push(pat);
            } else {
                rco_targets_w2.push(pat);
            }
        }
        let rco_quant_json = serde_json::json!({
            "quant_method": "compressed-tensors",
            "format": "pack-quantized",
            "config_groups": {
                "w2_g64": {
                    "format": "pack-quantized",
                    "targets": rco_targets_w2,
                    "weights": {
                        "actorder": null,
                        "dynamic": false,
                        "group_size": 64,
                        "num_bits": 2,
                        "strategy": "group",
                        "symmetric": true,
                        "type": "int"
                    }
                },
                "w4_g64": {
                    "format": "pack-quantized",
                    "targets": rco_targets_w4,
                    "weights": {
                        "actorder": null,
                        "dynamic": false,
                        "group_size": 64,
                        "num_bits": 4,
                        "strategy": "group",
                        "symmetric": true,
                        "type": "int"
                    }
                }
            },
            "transform_config": {
                "config_groups": {
                    "v": {
                        "head_dim": 64,
                        "precision": "torch.float32",
                        "randomize": false,
                        "requires_grad": false,
                        "type": "hadamard",
                        "apply": [
                            {
                                "ignore": [],
                                "inverse": true,
                                "location": "weight_input",
                                "targets": [
                                    "re:.*(?<!mtp\\.)layers\\.\\d+\\.mlp\\.experts\\.\\d+\\.(gate_proj|up_proj|down_proj)$"
                                ]
                            },
                            {
                                "ignore": [],
                                "inverse": false,
                                "location": "input",
                                "targets": [
                                    "re:.*(?<!mtp\\.)layers\\.\\d+\\.mlp\\.experts\\.\\d+\\.(gate_proj|up_proj|down_proj)$"
                                ]
                            }
                        ]
                    }
                }
            }
        });
        let mut rco_cfg = cfg.clone();
        rco_cfg.moe_intermediate_size = 512;
        rco_cfg.quant = crate::loader::ModelConfig::parse_quant(Some(&rco_quant_json)).unwrap();
        let base_plus_kv_8k_tq4 = gib + 1152 * mib;
        let min_state_18 = 1200 * mib;
        let (hot_rco_tp2_8k, reserve_rco_tp2_8k) = plan_tiered_moe_hot_per_layer(
            &rco_cfg,
            2,
            16_400 * mib,
            base_plus_kv_8k_tq4,
            min_state_18,
        );
        assert!(hot_rco_tp2_8k >= 176);
        assert!(base_plus_kv_8k_tq4 + min_state_18 + reserve_rco_tp2_8k <= 16_400 * mib);
    }

    #[test]
    fn tp2_tiered_moe_stage_capacity_and_compact_scratch() {
        let cfg = sample_qwen4_exp_config();
        let gib = 1024usize * 1024 * 1024;
        assert_eq!(
            super::super::rank_capacity::select_tiered_moe_stage_capacity_with_bridge(
                &cfg, 2, 128, true
            ),
            super::super::rank_capacity::TIERED_MOE_STAGE_CAPACITY_TP4
        );
        assert_eq!(
            super::super::rank_capacity::select_tiered_moe_stage_capacity_with_bridge(
                &cfg, 2, 128, false
            ),
            super::super::rank_capacity::TIERED_MOE_STAGE_CAPACITY_DEFAULT
        );
        assert!(
            super::super::rank_capacity::should_use_compact_tiered_moe_scratch(
                &cfg,
                2,
                24 * gib,
                crate::model::LoraCapacityReserve::default(),
            )
        );
    }

    #[test]
    fn plan_mtp_tiered_moe_hot_experts_matches_target_post_load_reserve() {
        let cfg = sample_qwen4_exp_config();
        let exp_bytes = cfg
            .moe_expert_pack_layout()
            .expect("qwen4_exp expert layout")
            .stride;
        let post_target_extra_reserve =
            TIERED_MOE_STAGE_RESERVE_SLOTS * exp_bytes + TIERED_MOE_MTP_AND_GRAPH_RESERVE_BYTES;

        // Joint contract: the extra reserve set aside by `plan_tiered_moe_hot_per_layer`
        // (even after RankTieredMoe consumes ~275 MiB for staging + slot tables) leaves enough
        // free VRAM for `plan_mtp_tiered_moe_hot_experts` to pick 192 on TP=1 and 256 on TP=2.
        let post_target_free_vram = post_target_extra_reserve - 280 * 1024 * 1024;
        let full_residency_need = cfg.num_experts * exp_bytes + MTP_FULL_RESIDENCY_HEADROOM_BYTES;
        assert_eq!(
            plan_mtp_tiered_moe_hot_experts(1, cfg.num_experts, exp_bytes, full_residency_need),
            cfg.num_experts
        );
        assert_eq!(
            plan_mtp_tiered_moe_hot_experts(1, cfg.num_experts, exp_bytes, full_residency_need - 1),
            MTP_TP1_SERVING_HOT_EXPERTS
        );
        assert!(
            plan_mtp_tiered_moe_hot_experts(1, cfg.num_experts, exp_bytes, post_target_free_vram)
                >= MTP_TP1_STREAMED_PREFILL_MAX_HOT
        );
        assert_eq!(
            plan_mtp_tiered_moe_hot_experts(
                1,
                cfg.num_experts,
                exp_bytes,
                MTP_TP1_SERVING_MIN_FREE_VRAM_BYTES
            ),
            MTP_TP1_SERVING_HOT_EXPERTS
        );
        // Oversized expert_stride_bytes where 320 * stride + headroom exceeds 1,700 MiB must
        // fall through to a smaller tier rather than overcommitting VRAM.
        assert_eq!(
            plan_mtp_tiered_moe_hot_experts(
                1,
                cfg.num_experts,
                6 * 1024 * 1024,
                MTP_TP1_SERVING_MIN_FREE_VRAM_BYTES
            ),
            MTP_TP1_STREAMED_PREFILL_MAX_HOT
        );
        assert_eq!(
            plan_mtp_tiered_moe_hot_experts(
                2,
                cfg.num_experts / 2,
                exp_bytes,
                post_target_free_vram
            ),
            cfg.num_experts / 2
        );

        // Stepped degradation under tighter VRAM budgets (512 MiB partial headroom floor)
        assert_eq!(
            plan_mtp_tiered_moe_hot_experts(
                1,
                512,
                exp_bytes,
                MTP_MEDIUM_HOT_EXPERTS * exp_bytes + MTP_PARTIAL_CACHE_HEADROOM_BYTES
            ),
            MTP_MEDIUM_HOT_EXPERTS
        );
        assert_eq!(
            plan_mtp_tiered_moe_hot_experts(1, 512, exp_bytes, 600 * 1024 * 1024),
            MTP_COMPACT_HOT_EXPERTS
        );
        assert_eq!(
            plan_mtp_tiered_moe_hot_experts(1, 512, exp_bytes, 300 * 1024 * 1024),
            MTP_COMPACT_HOT_EXPERTS
        );
        assert_eq!(
            plan_mtp_tiered_moe_hot_experts(1, 32, exp_bytes, 300 * 1024 * 1024),
            MTP_FALLBACK_HOT_EXPERTS
        );
    }

    #[test]
    fn tiered_moe_pareto_auto_fit_balances_kv_and_hot_experts_across_cards_and_quants() {
        use super::super::rank_capacity::{
            evaluate_serving_kv_candidate_budget, select_tiered_moe_auto_fit_pages,
            tiered_moe_auto_fit_knee_hot,
        };
        let mib = 1024 * 1024;
        let gib = 1024 * mib;
        let mut w4_cfg = sample_qwen4_exp_config();
        w4_cfg.moe_intermediate_size = 512;

        // Build RCO mixed W2/W4 config (63.95 MiB/hot step vs 95.625 MiB W4).
        let mut rco_targets_w2 = Vec::new();
        let mut rco_targets_w4 = Vec::new();
        for layer in 0..48usize {
            let pat = format!(
                "re:.*(?<!mtp\\.)layers\\.{layer}\\.mlp\\.experts\\.\\d+\\.(gate_proj|up_proj|down_proj)$"
            );
            if (layer + 1).is_multiple_of(4) {
                rco_targets_w4.push(pat);
            } else {
                rco_targets_w2.push(pat);
            }
        }
        let rco_quant_json = serde_json::json!({
            "quant_method": "compressed-tensors",
            "format": "pack-quantized",
            "config_groups": {
                "w2_g64": {
                    "format": "pack-quantized",
                    "targets": rco_targets_w2,
                    "weights": { "actorder": null, "dynamic": false, "group_size": 64, "num_bits": 2, "strategy": "group", "symmetric": true, "type": "int" }
                },
                "w4_g64": {
                    "format": "pack-quantized",
                    "targets": rco_targets_w4,
                    "weights": { "actorder": null, "dynamic": false, "group_size": 64, "num_bits": 4, "strategy": "group", "symmetric": true, "type": "int" }
                }
            },
            "transform_config": {
                "config_groups": {
                    "v": {
                        "head_dim": 64,
                        "precision": "torch.float32",
                        "randomize": false,
                        "requires_grad": false,
                        "type": "hadamard",
                        "apply": [
                            { "ignore": [], "inverse": true, "location": "weight_input", "targets": ["re:.*(?<!mtp\\.)layers\\.\\d+\\.mlp\\.experts\\.\\d+\\.(gate_proj|up_proj|down_proj)$"] },
                            { "ignore": [], "inverse": false, "location": "input", "targets": ["re:.*(?<!mtp\\.)layers\\.\\d+\\.mlp\\.experts\\.\\d+\\.(gate_proj|up_proj|down_proj)$"] }
                        ]
                    }
                }
            }
        });
        let mut rco_cfg = w4_cfg.clone();
        rco_cfg.moe_intermediate_size = 512;
        rco_cfg.quant = crate::loader::ModelConfig::parse_quant(Some(&rco_quant_json)).unwrap();

        let fit_for = |cfg: &ModelConfig, tp: usize, free_vram: usize, native_mtp: bool| {
            let raw_est = if tp == 1 { 4_150 * mib } else { 2_800 * mib };
            select_tiered_moe_auto_fit_pages(cfg, tp, 16_384, |pages| {
                evaluate_serving_kv_candidate_budget(
                    cfg,
                    tp,
                    KvFormatPolicy::Tq4,
                    false,
                    pages,
                    raw_est,
                    256 * mib,
                    8 * mib,
                    free_vram,
                    64,
                    native_mtp,
                    true,
                    false,
                    0,
                    0,
                    LoraCapacityReserve::default(),
                    true,
                )
            })
        };

        // 1. 24 GiB TP=1 W4 (Plain & MTP-3): selects 128K (8,192 pages) coding-agent ideal
        //    instead of wasting 1.58 GiB on 262K, and Plain gets more hot experts than MTP-3.
        let (p_24_tp1_w4_plain, _, _, h_24_tp1_w4_plain) =
            fit_for(&w4_cfg, 1, 24 * gib, false).expect("24 GiB TP=1 W4 Plain");
        let (p_24_tp1_w4_mtp, _, _, h_24_tp1_w4_mtp) =
            fit_for(&w4_cfg, 1, 24 * gib, true).expect("24 GiB TP=1 W4 MTP");
        assert_eq!(p_24_tp1_w4_plain, TIERED_MOE_AUTO_FIT_IDEAL_KV_PAGES);
        assert_eq!(p_24_tp1_w4_mtp, TIERED_MOE_AUTO_FIT_IDEAL_KV_PAGES);
        assert!(h_24_tp1_w4_plain > h_24_tp1_w4_mtp);
        assert!(h_24_tp1_w4_mtp >= 112);

        // 2. 24 GiB TP=1 RCO (Plain & MTP-3): 128K KV + ~2x more hot experts than old 96 cap!
        let (p_24_tp1_rco_plain, _, _, h_24_tp1_rco_plain) =
            fit_for(&rco_cfg, 1, 24 * gib, false).expect("24 GiB TP=1 RCO Plain");
        assert_eq!(p_24_tp1_rco_plain, TIERED_MOE_AUTO_FIT_IDEAL_KV_PAGES);
        assert!(h_24_tp1_rco_plain >= 192);

        // 3. 24 GiB TP=2 RCO (Plain & MTP-3): exceeds the 75% Pareto knee (192/256) even at
        //    262K, so it unlocks BOTH 262K KV and >= 75% hot experts!
        let knee_tp2 = tiered_moe_auto_fit_knee_hot(&rco_cfg, 2);
        assert_eq!(knee_tp2, 192);
        let (p_24_tp2_rco_plain, _, _, h_24_tp2_rco_plain) =
            fit_for(&rco_cfg, 2, 24 * gib, false).expect("24 GiB TP=2 RCO Plain");
        let (p_24_tp2_rco_mtp, _, _, h_24_tp2_rco_mtp) =
            fit_for(&rco_cfg, 2, 24 * gib, true).expect("24 GiB TP=2 RCO MTP");
        assert_eq!(p_24_tp2_rco_plain, 16_384);
        assert!(h_24_tp2_rco_plain >= knee_tp2);
        assert_eq!(p_24_tp2_rco_mtp, 16_384);
        assert!(h_24_tp2_rco_mtp >= knee_tp2);

        // 4. 16 GiB TP=1 RCO Plain: fits 128K coding-agent baseline while staying above the
        //    64-expert CPU-bridge cliff.
        let (p_16_tp1_rco_plain, _, _, h_16_tp1_rco_plain) =
            fit_for(&rco_cfg, 1, 15_600 * mib, false).expect("16 GiB TP=1 RCO Plain");
        assert_eq!(p_16_tp1_rco_plain, TIERED_MOE_AUTO_FIT_IDEAL_KV_PAGES);
        assert!(h_16_tp1_rco_plain >= 64);

        // 5. 16 GiB TP=1 W4 (8 state slots): Plain fits 128K with >= 64 hot, and under tighter
        //    headroom where 128K would drop below the 64-expert CPU-bridge cliff, Tier 3a steps
        //    KV down to <= 64K to keep the CPU bridge active (>= 64 hot).
        let (p_16_tp1_w4_plain, _, _, h_16_tp1_w4_plain) =
            select_tiered_moe_auto_fit_pages(&w4_cfg, 1, 16_384, |pages| {
                evaluate_serving_kv_candidate_budget(
                    &w4_cfg,
                    1,
                    KvFormatPolicy::Tq4,
                    false,
                    pages,
                    4_150 * mib,
                    256 * mib,
                    8 * mib,
                    15_600 * mib,
                    8,
                    false,
                    true,
                    false,
                    0,
                    0,
                    LoraCapacityReserve::default(),
                    true,
                )
            })
            .expect("16 GiB TP=1 W4 Plain");
        assert_eq!(p_16_tp1_w4_plain, TIERED_MOE_AUTO_FIT_IDEAL_KV_PAGES);
        assert!(h_16_tp1_w4_plain >= 64);
    }

    #[test]
    fn tiered_moe_pareto_auto_fit_protects_64k_floor_and_compact_fallback() {
        use crate::model::rank_capacity::select_tiered_moe_auto_fit_pages;

        let w4_cfg = sample_qwen4_exp_config();

        // Direct deterministic verification of Tier 2 ([64K..128K] cliff avoidance),
        // floor protection (never crushing context below 64K just to chase hot=64), and Tier 3.
        let (p_mid, _, _, h_mid) = select_tiered_moe_auto_fit_pages(&w4_cfg, 1, 16_384, |pages| {
            let hot = if pages > 6_144 { 56 } else { 64 };
            Some((8, true, hot))
        })
        .expect("Tier 2 intermediate 96K cliff avoidance");
        assert_eq!(p_mid, 6_144);
        assert_eq!(h_mid, 64);

        let (p_cliff, _, _, h_cliff) =
            select_tiered_moe_auto_fit_pages(&w4_cfg, 1, 16_384, |pages| {
                let hot = if pages > TIERED_MOE_AUTO_FIT_FLOOR_KV_PAGES {
                    56
                } else {
                    64
                };
                Some((8, true, hot))
            })
            .expect("Tier 2 64K floor cliff avoidance");
        assert_eq!(p_cliff, TIERED_MOE_AUTO_FIT_FLOOR_KV_PAGES);
        assert_eq!(h_cliff, 64);

        let (p_no_crush, _, _, h_no_crush) =
            select_tiered_moe_auto_fit_pages(&w4_cfg, 1, 16_384, |pages| {
                // hot=64 only fits at <= 8K; planner must NOT crush context to 8K and instead
                // keeps 128K usable context at hot=56 via Tier 3.
                let hot = if pages <= 512 { 64 } else { 56 };
                Some((8, true, hot))
            })
            .expect("Never crush context below 64K to chase hot=64");
        assert_eq!(p_no_crush, TIERED_MOE_AUTO_FIT_IDEAL_KV_PAGES);
        assert_eq!(h_no_crush, 56);

        let (p_compact, _, _, h_compact) =
            select_tiered_moe_auto_fit_pages(&w4_cfg, 1, 16_384, |pages| {
                if pages <= 2_048 {
                    Some((4, true, 16))
                } else {
                    None
                }
            })
            .expect("Tier 3 compact fallback");
        assert_eq!(p_compact, 2_048);
        assert_eq!(h_compact, 16);
    }

    #[test]
    fn plan_scratch_arena_bytes_aligns_with_scheduler_token_caps() {
        let tiered_cfg = sample_qwen4_exp_config();
        let mut dense_64l = tiered_cfg.clone();
        dense_64l.num_experts = 0;
        dense_64l.num_hidden_layers = EXTREME_LONGCTX_MIN_LAYERS;

        // 1. Extreme long-context TP=1 -> 336 MiB -> scheduler clamps to 1,024 tokens
        let extreme_bytes = plan_scratch_arena_bytes(
            &dense_64l,
            1,
            5 * 1024 * 1024 * 1024,
            Some(EXTREME_LONGCTX_MIN_PAGES),
        );
        assert_eq!(
            extreme_bytes,
            crate::scheduler::EXTREME_LONGCTX_SCRATCH_ARENA_BYTES
        );
        let mut sched = SchedulerConfig::default();
        sched.clamp_for_scratch_bytes(extreme_bytes);
        assert_eq!(
            sched.max_num_batched_tokens,
            crate::scheduler::MEDIUM_SCRATCH_MAX_BATCHED_TOKENS
        );

        // 2. Large model (>= 15 GiB weights) on TP=1 -> 384 MiB -> scheduler clamps to 1,024 tokens
        let large_tp1_bytes =
            plan_scratch_arena_bytes(&dense_64l, 1, LARGE_MODEL_WEIGHT_THRESHOLD_BYTES, Some(256));
        assert_eq!(
            large_tp1_bytes,
            crate::scheduler::LARGE_MODEL_TP1_SCRATCH_ARENA_BYTES
        );
        let mut sched = SchedulerConfig::default();
        sched.clamp_for_scratch_bytes(large_tp1_bytes);
        assert_eq!(
            sched.max_num_batched_tokens,
            crate::scheduler::MEDIUM_SCRATCH_MAX_BATCHED_TOKENS
        );

        // 3. Tiered MoE (None or <= 8,192 KV pages) -> 1,056 MiB -> fits 2,048-token layer scratch layout
        assert_eq!(
            plan_scratch_arena_bytes(&tiered_cfg, 1, 3 * 1024 * 1024 * 1024, None),
            crate::scheduler::TIERED_MOE_SCRATCH_ARENA_BYTES
        );
        let tiered_bytes = plan_scratch_arena_bytes(
            &tiered_cfg,
            1,
            3 * 1024 * 1024 * 1024,
            Some(crate::scheduler::TIERED_MOE_FULL_SCRATCH_MAX_KV_PAGES),
        );
        assert_eq!(
            tiered_bytes,
            crate::scheduler::TIERED_MOE_SCRATCH_ARENA_BYTES
        );
        let (tiered_2k_scratch_bytes, ..) = crate::model::layer_scratch_layout(
            &tiered_cfg,
            1,
            crate::scheduler::DEFAULT_MAX_NUM_BATCHED_TOKENS,
        )
        .expect("tiered 2048-token scratch layout");
        assert!(tiered_2k_scratch_bytes <= tiered_bytes);
        for (tp, min_expected) in [(1usize, 3840usize), (2usize, 6016usize)] {
            let streams = tiered_cfg.hc_count.max(1);
            let cap_512m = crate::model::scratch::token_capacity_up_to(
                crate::scheduler::DEFAULT_SCRATCH_ARENA_BYTES,
                tiered_cfg.hidden_size,
                tiered_cfg.vocab_size / tp,
                16,
                256,
                |tokens| {
                    let hc_extra = tokens * (streams - 1) * tiered_cfg.hidden_size * 2
                        + tokens * streams * 4
                        + 512;
                    let transform = (tokens * (tiered_cfg.hidden_size.div_ceil(128) * 128) * 2
                        + 512)
                        .saturating_sub(8 * 1024 * 1024);
                    crate::model::layer_scratch_layout(&tiered_cfg, tp, tokens)
                        .ok()
                        .map(|l| l.0 + hc_extra + transform)
                },
            )
            .expect("tiered 512 MiB token capacity");
            assert!(
                cap_512m >= min_expected,
                "expected >= {min_expected} tokens on TP={tp}, got {cap_512m}"
            );
        }
        let mut sched = SchedulerConfig::default();
        sched.clamp_for_scratch_bytes(tiered_bytes);
        assert_eq!(
            sched.max_num_batched_tokens,
            crate::scheduler::DEFAULT_MAX_NUM_BATCHED_TOKENS
        );

        // 4. Standard model or TP=2 large model -> 512 MiB -> scheduler keeps full 2,048 tokens
        let default_bytes =
            plan_scratch_arena_bytes(&dense_64l, 2, LARGE_MODEL_WEIGHT_THRESHOLD_BYTES, Some(256));
        assert_eq!(default_bytes, crate::scheduler::DEFAULT_SCRATCH_ARENA_BYTES);
        let mut sched = SchedulerConfig::default();
        sched.clamp_for_scratch_bytes(default_bytes);
        assert_eq!(
            sched.max_num_batched_tokens,
            crate::scheduler::DEFAULT_MAX_NUM_BATCHED_TOKENS
        );

        // 5. LoRA adapter with midloop pre-sizes scratch_arena to 960 MiB up front;
        //    non-midloop LoRA pre-sizes scratch_arena to 1,056 MiB.
        let midloop_lora = LoraCapacityReserve {
            device_bytes_per_rank: 1280 * 1024 * 1024,
            has_midloop: true,
            requires_atomic_prefix: true,
        };
        assert_eq!(
            plan_scratch_arena_bytes_with_lora(
                &dense_64l,
                2,
                LARGE_MODEL_WEIGHT_THRESHOLD_BYTES,
                None,
                midloop_lora,
            ),
            MIDLOOP_LORA_SCRATCH_ARENA_BYTES
        );
        let standard_lora = LoraCapacityReserve {
            device_bytes_per_rank: 512 * 1024 * 1024,
            has_midloop: false,
            requires_atomic_prefix: false,
        };
        assert_eq!(
            plan_scratch_arena_bytes_with_lora(
                &dense_64l,
                2,
                LARGE_MODEL_WEIGHT_THRESHOLD_BYTES,
                None,
                standard_lora,
            ),
            crate::scheduler::TIERED_MOE_SCRATCH_ARENA_BYTES
        );
    }

    #[test]
    fn plan_target_kv_pages_auto_sizes_serving_and_preserves_lora_and_headroom() {
        let mib = 1024 * 1024;
        let gib = 1024 * mib;
        let page_bytes = 2 * mib; // e.g. ~2 MiB/page

        // 1. Explicit `--kv-pages` is always honored verbatim.
        assert_eq!(
            plan_target_kv_pages(
                Some(1024),
                true,
                0,
                false,
                24 * gib,
                12 * gib,
                2 * gib,
                page_bytes
            ),
            1024
        );

        // 2. Non-serving CLI/test mode defaults to 256 pages (4,096 tokens).
        assert_eq!(
            plan_target_kv_pages(
                None,
                false,
                0,
                false,
                24 * gib,
                12 * gib,
                2 * gib,
                page_bytes
            ),
            DEFAULT_TARGET_KV_PAGES
        );

        // 3. Serving mode with ample VRAM (24 GiB total, 12 GiB fixed, 2.3 GiB headroom+LoRA)
        //    auto-sizes to DEFAULT_SERVING_TARGET_KV_PAGES (2,048 pages = 32,768 tokens).
        assert_eq!(
            plan_target_kv_pages(
                None,
                true,
                0,
                false,
                24 * gib,
                12 * gib,
                2300 * mib,
                page_bytes
            ),
            DEFAULT_SERVING_TARGET_KV_PAGES
        );

        // 4. Serving mode under tighter VRAM (e.g. TP=1 27B + LoRA where 1.8 GiB remains above
        //    fixed + required_headroom + 1.5 GiB extra margin) scales to 64-aligned 896 pages.
        let fixed = 17 * gib;
        let req_headroom = 3 * gib;
        let free = fixed + req_headroom + AUTO_SERVING_KV_EXTRA_HEADROOM_BYTES + 1800 * mib;
        assert_eq!(
            plan_target_kv_pages(None, true, 0, false, free, fixed, req_headroom, page_bytes),
            896
        );

        // 5. Very tight VRAM falls back to DEFAULT_TARGET_KV_PAGES (256).
        let tight_free = fixed + req_headroom + 512 * mib;
        assert_eq!(
            plan_target_kv_pages(
                None,
                true,
                0,
                false,
                tight_free,
                fixed,
                req_headroom,
                page_bytes
            ),
            DEFAULT_TARGET_KV_PAGES
        );
    }

    #[test]
    fn evaluate_serving_kv_candidate_budget_distinguishes_tq4_and_tq4_all_at_256k() {
        use super::super::rank_capacity::evaluate_serving_kv_candidate_budget;
        let mib = 1024 * 1024;
        let mut cfg = sample_qwen4_exp_config();
        cfg.num_experts = 0;
        cfg.tie_word_embeddings = false;
        cfg.vocab_size = 248_320;
        cfg.hidden_size = 5120;
        cfg.num_hidden_layers = 64;
        cfg.indexer_n_heads = 0;
        cfg.ple_layer_ids.clear();
        cfg.num_key_value_heads = 4;
        cfg.head_dim = 256;
        cfg.linear_num_key_heads = 16;
        cfg.linear_num_value_heads = 48;
        cfg.linear_key_head_dim = 128;
        cfg.linear_value_head_dim = 128;
        cfg.linear_conv_kernel_dim = 4;
        cfg.layer_types = (0..64)
            .map(|i| {
                if i % 4 == 3 {
                    LayerKind::FullAttention
                } else {
                    LayerKind::LinearAttention
                }
            })
            .collect();

        // Real Qwen3.8-27B-W4A16-HGPTQ on-disk weight arena estimate (13.31 GiB body + 2.37 GiB embed)
        let raw_est = 16_056 * mib;
        let staging = 256 * mib;
        let marlin_ws = 8 * mib;
        let free_24g = 24_148 * mib;
        let dflash_reserve = 2_150 * mib;
        let dflash_min_slots = 11usize; // real M=8 DFlash2 minimum (block_size + 3)

        // 1. On 1x 24 GiB with 27B + DFlash2 + vision, 256K (16,384 pages) does not fit in
        //    Tq4 with required GDN state slots + 1.5 GiB lazy ViT headroom, but fits in
        //    Tq4All with >= SINGLE_GPU_DFLASH2_MIN_STATE_SLOTS state slots and host-mapped
        //    embed_tokens.
        assert_eq!(
            evaluate_serving_kv_candidate_budget(
                &cfg,
                1,
                KvFormatPolicy::Tq4,
                false,
                16_384,
                raw_est,
                staging,
                marlin_ws,
                free_24g,
                60,
                false,
                false,
                true,
                dflash_reserve,
                dflash_min_slots,
                LoraCapacityReserve::default(),
                true,
            ),
            None
        );
        let (slots_tq4_all, host_embed, _) = evaluate_serving_kv_candidate_budget(
            &cfg,
            1,
            KvFormatPolicy::Tq4All,
            false,
            16_384,
            raw_est,
            staging,
            marlin_ws,
            free_24g,
            60,
            false,
            false,
            true,
            dflash_reserve,
            dflash_min_slots,
            LoraCapacityReserve::default(),
            true,
        )
        .expect("27B + DFlash2 must fit 256K in Tq4All on 24 GiB");
        assert!(slots_tq4_all >= dflash_min_slots);
        assert!(host_embed);

        // 2. When --kv-format tq4 is explicitly pinned, 27B + DFlash2 + vision still fits
        //    >= 196K (12,288 pages) on 24 GiB while preserving lazy ViT headroom.
        let (slots_tq4_196k, host_embed_196k, _) = evaluate_serving_kv_candidate_budget(
            &cfg,
            1,
            KvFormatPolicy::Tq4,
            false,
            12_288,
            raw_est,
            staging,
            marlin_ws,
            free_24g,
            60,
            false,
            false,
            true,
            dflash_reserve,
            dflash_min_slots,
            LoraCapacityReserve::default(),
            true,
        )
        .expect("27B + DFlash2 with explicit Tq4 must fit 196K + ViT headroom on 24 GiB");
        assert!(slots_tq4_196k >= dflash_min_slots);
        assert!(host_embed_196k);

        // 3. Without DFlash2 (27B Plain), 256K (16,384 pages) fits directly in Tq4.
        let (slots_plain, _, _) = evaluate_serving_kv_candidate_budget(
            &cfg,
            1,
            KvFormatPolicy::Tq4,
            false,
            16_384,
            raw_est,
            staging,
            marlin_ws,
            free_24g,
            8,
            false,
            false,
            true,
            0,
            0,
            LoraCapacityReserve::default(),
            true,
        )
        .expect("27B Plain must fit 256K in Tq4 on 24 GiB");
        assert!(slots_plain >= 4);
    }

    #[test]
    fn serving_auto_planner_sme_invariants() {
        use super::super::rank_capacity::{
            HOST_EMBED_GPU_RESIDENCY_MIN_SLACK_BYTES, MIN_BOOT_MARGIN_BYTES,
            evaluate_serving_kv_candidate_budget, plan_host_embed_with_serving_budget,
            target_pool_geometry,
        };
        let mib = 1024 * 1024;
        let gib = 1024 * mib;

        // C1: LoRA scratch sizing stays aligned with `attach_lora_adapters` even at >= 128K on 64L TP=1.
        let mut dense_64l = sample_qwen4_exp_config();
        dense_64l.num_experts = 0;
        dense_64l.num_hidden_layers = 64;
        dense_64l.indexer_n_heads = 0;
        dense_64l.ple_layer_ids.clear();
        let midloop_lora = LoraCapacityReserve {
            device_bytes_per_rank: 64 * mib,
            has_midloop: true,
            requires_atomic_prefix: false,
        };
        let std_lora = LoraCapacityReserve {
            device_bytes_per_rank: 64 * mib,
            has_midloop: false,
            requires_atomic_prefix: false,
        };
        assert_eq!(
            plan_scratch_arena_bytes_with_lora(&dense_64l, 1, 14 * gib, Some(16_384), midloop_lora),
            960 * mib
        );
        assert_eq!(
            plan_scratch_arena_bytes_with_lora(&dense_64l, 1, 14 * gib, Some(16_384), std_lora),
            crate::scheduler::TIERED_MOE_SCRATCH_ARENA_BYTES
        );

        // C2: Tiered MoE + DFlash2 (M=16 -> 19 min state slots) succeeds on TP=2 without
        // capping `effective_requested_state_slots` below `dflash_min_state_slots` or
        // double-charging `dflash_reserve_bytes`.
        let tiered_cfg = sample_qwen4_exp_config();
        let (slots_tiered_tp2, _, _) = evaluate_serving_kv_candidate_budget(
            &tiered_cfg,
            2,
            KvFormatPolicy::Tq4,
            false,
            1024,
            12 * gib,
            256 * mib,
            8 * mib,
            40 * gib,
            64,
            false,
            false,
            false,
            2_400 * mib,
            19,
            LoraCapacityReserve::default(),
            true,
        )
        .expect("TP=2 tiered MoE + DFlash2 M=16 (19 slots) must fit on 40 GiB");
        assert!(slots_tiered_tp2 >= 19);
        // C2b: TP=1 tiered MoE + DFlash2 (`dflash_min_state_slots = 11`) must reserve at
        // least `dflash_min_state_slots` ahead of `RankTieredMoe` hot-expert placement even
        // when `PLE_OR_LARGE_MODEL_DEFAULT_STATE_SLOTS` (8) or `requested_state_slots` is lower.
        assert_eq!(
            super::rank_capacity::tiered_moe_min_state_slots_for_budget(
                1,
                false,
                2048,
                8,
                2_400 * mib,
                11
            ),
            11
        );
        assert_eq!(
            super::rank_capacity::tiered_moe_min_state_slots_for_budget(
                1,
                false,
                8192,
                20,
                2_400 * mib,
                11
            ),
            11
        );
        let (slots_tiered_tp1, _, _) = evaluate_serving_kv_candidate_budget(
            &tiered_cfg,
            1,
            KvFormatPolicy::Tq4,
            false,
            2048,
            4 * gib,
            256 * mib,
            8 * mib,
            24 * gib,
            8,
            false,
            false,
            true,
            2_400 * mib,
            11,
            LoraCapacityReserve::default(),
            true,
        )
        .expect("TP=1 tiered MoE + DFlash2 (11 slots) must fit on 24 GiB even when requested_state_slots=8");
        assert!(slots_tiered_tp1 >= 11);

        // C3: `plan_host_embed_with_serving_budget` accounts for double-buffered `PinnedUploadRing`
        // (2 * staging_bytes) in boot_need.
        let mut untied = dense_64l.clone();
        untied.tie_word_embeddings = false;
        untied.vocab_size = 248_320;
        untied.hidden_size = 5120;
        let staging = 512 * mib;
        let scratch = 512 * mib;
        let est_weights = 16 * gib;
        // Free VRAM fits 1x staging + slack, but NOT 2x staging + slack -> must offload embed.
        let free_just_under_2x_staging = est_weights
            + scratch
            + staging
            + MIN_BOOT_MARGIN_BYTES
            + HOST_EMBED_GPU_RESIDENCY_MIN_SLACK_BYTES
            + 64 * mib;
        let (_, use_host_embed) = plan_host_embed_with_serving_budget(
            &untied,
            est_weights,
            scratch,
            staging,
            free_just_under_2x_staging,
            0,
            None,
            None,
        );
        assert!(
            use_host_embed,
            "boot_need must account for 2 * staging_bytes in PinnedUploadRing"
        );

        // I4: QSA indexer KV geometry stores only 4:1 compressed keys per KV page (`KvPool::init_qsa_comp_cache`)
        // and stages the 3-token raw-key ring (+8 mRoPE metadata tail) per state slot (`StateBundlePool::init_qsa_raw_k_state`).
        let mut qsa_only = sample_qwen4_exp_config();
        qsa_only.layer_types = vec![LayerKind::FullAttention];
        qsa_only.num_hidden_layers = 1;
        qsa_only.num_key_value_heads = 1;
        qsa_only.head_dim = 256;
        qsa_only.indexer_n_heads = 1;
        qsa_only.indexer_kv_heads = 1;
        qsa_only.indexer_head_dim = 128;
        qsa_only.indexer_compress_ratio = 4;
        let (page_with_qsa, state_with_qsa) =
            target_pool_geometry(&qsa_only, 1, KvFormatPolicy::Fp16);
        let mut no_qsa = qsa_only.clone();
        no_qsa.indexer_n_heads = 0;
        let (page_without_qsa, state_without_qsa) =
            target_pool_geometry(&no_qsa, 1, KvFormatPolicy::Fp16);
        let expected_qsa_page_bytes = (4 * 128) * 2;
        let expected_qsa_state_bytes = (3 * (128 + 8)) * 2;
        assert_eq!(page_with_qsa - page_without_qsa, expected_qsa_page_bytes);
        assert_eq!(state_with_qsa - state_without_qsa, expected_qsa_state_bytes);

        // `clamp_state_slots` must never panic when `requested < MIN_ACTIVE_STATE_SLOTS`.
        assert_eq!(clamp_state_slots(1, 10 * gib, gib, 128 * mib), 1);
        assert_eq!(clamp_state_slots(2, 10 * gib, gib, 128 * mib), 2);
        assert_eq!(clamp_state_slots(0, 10 * gib, gib, 128 * mib), 0);
    }

    #[test]
    fn plan_mtp_draft_lm_head_bytes_respects_quantization_geometry_and_headroom() {
        use crate::mtp::{
            MTP_DRAFT_LM_HEAD_ARENA_SLACK_BYTES, MTP_DRAFT_LM_HEAD_GROUP_SIZE,
            MTP_DRAFT_LM_HEAD_POST_HEADROOM_BYTES, plan_mtp_draft_lm_head_bytes,
        };

        // 1. Already-quantized target `lm_head` -> never duplicated (`None`).
        let already_w4 = LinearProj::MarlinW4A16 {
            b_q_weight_ptr: 0x1000,
            b_scales_ptr: 0x2000,
            size_n: 124_160,
            size_k: 2_560,
            group_blocks: 8,
        };
        assert_eq!(
            plan_mtp_draft_lm_head_bytes(&already_w4, 4 * 1024 * 1024 * 1024),
            None
        );

        // 2. Unaligned `DenseF16` dimensions -> `None`.
        let unaligned_n = LinearProj::DenseF16 {
            weight_ptr: 0x1000,
            size_n: 124_160 + 32,
            size_k: 2_560,
        };
        assert_eq!(
            plan_mtp_draft_lm_head_bytes(&unaligned_n, 4 * 1024 * 1024 * 1024),
            None
        );

        // 3. `Qwen3.8-Flash-Next` TP=2 (`124,160 x 2,560` per rank):
        //    `qweight = 158,924,800 B` (151.56 MiB), `scales = 9,932,800 B` (9.47 MiB),
        //    total `168,857,600 B` (161.04 MiB vs 606.25 MiB DenseF16 = 3.76x smaller).
        let tp2_dense = LinearProj::DenseF16 {
            weight_ptr: 0x1000,
            size_n: 124_160,
            size_k: 2_560,
        };
        let expected_qw = (124_160 / 2) * 2_560;
        let expected_sc = 124_160 * (2_560 / MTP_DRAFT_LM_HEAD_GROUP_SIZE) * 2;
        let expected_arena = expected_qw + expected_sc + MTP_DRAFT_LM_HEAD_ARENA_SLACK_BYTES;
        assert_eq!(
            plan_mtp_draft_lm_head_bytes(
                &tp2_dense,
                expected_arena + MTP_DRAFT_LM_HEAD_POST_HEADROOM_BYTES - 1
            ),
            None,
            "must decline when post-MTP free VRAM cannot preserve headroom"
        );
        assert_eq!(
            plan_mtp_draft_lm_head_bytes(
                &tp2_dense,
                expected_arena + MTP_DRAFT_LM_HEAD_POST_HEADROOM_BYTES
            ),
            Some((expected_qw, expected_sc, expected_arena))
        );
    }

    #[test]
    fn dense_mtp_placement_reserves_initialization_peak() {
        use super::super::rank::plan_host_embed_with_budget;
        let mut cfg = sample_qwen4_exp_config();
        cfg.num_experts = 0;
        cfg.indexer_n_heads = 0;
        cfg.tie_word_embeddings = false;
        let mib = 1024 * 1024;
        for tp in [1, 2, 4] {
            let low = crate::mtp::mtp_serving_reserve(&cfg, tp, 229_376);
            let high = crate::mtp::mtp_serving_reserve(&cfg, tp, 262_144);
            // Only FP16 KV and the two page tables grow once batch rows cap.
            assert_eq!(
                high - low,
                32_768 * cfg.local_kv_heads(tp) * cfg.head_dim * 4 + (32_768 / 16) * 8
            );
            for tokens in [229_376, 262_144] {
                let reserve = crate::mtp::mtp_serving_reserve(&cfg, tp, tokens);
                assert!(reserve > tokens * cfg.local_kv_heads(tp) * cfg.head_dim * 4);
                let weights = 12 * 1024 * mib;
                let scratch = 64 * mib;
                let steady = 3 * 1024 * mib;
                let free = weights + scratch + steady;
                let plan = |free, extra| {
                    plan_host_embed_with_budget(
                        &cfg,
                        weights,
                        scratch,
                        64 * mib,
                        free,
                        0,
                        Some(steady + extra),
                    )
                };
                assert_eq!(plan(free, 0), (weights, false));
                assert!(
                    plan(free, reserve).1,
                    "MTP must influence embedding placement"
                );
                assert_eq!(plan(free + reserve, reserve), (weights, false));
                assert!(plan(free + reserve - 1, reserve).1);
            }
        }
    }

    #[test]
    fn mtp_dense_reserve_saturates_extreme_capacity() {
        let mut cfg = sample_qwen4_exp_config();
        cfg.num_experts = 0;
        cfg.indexer_n_heads = 0;
        assert_eq!(
            crate::mtp::mtp_serving_reserve(&cfg, 1, usize::MAX),
            usize::MAX
        );
    }

    #[test]
    fn mtp_dense_reserve_leaves_moe_contract_unchanged() {
        let cfg = sample_qwen4_exp_config();
        assert_eq!(crate::mtp::mtp_serving_reserve(&cfg, 1, 262_144), 0);
    }

    #[test]
    fn host_f16_mtp_reserve_tracks_draft_pool_and_routed_scratch() {
        let mut cfg = sample_qwen4_exp_config();
        cfg.quant = crate::loader::QuantScheme::Unquantized;
        let reserve = crate::mtp::mtp_serving_reserve;
        for tp in [1, 2, 4] {
            let promoted = if tp == 1 { 131072 } else { 262144 };
            // On the promotion plateau only the scratch arena's request page table grows.
            assert_eq!(reserve(&cfg, tp, 65552) - reserve(&cfg, tp, 65536), 4);
            let kv = 16 * cfg.local_kv_heads(tp) * cfg.head_dim * 4;
            let ratio = cfg.indexer_compress_ratio.max(1);
            let index = (16 * (cfg.indexer_head_dim + 8) + (16 / ratio) * cfg.indexer_head_dim) * 2;
            let tables = 4 * (2 + crate::mtp::MAX_MTP_BATCH_SLOTS);
            assert_eq!(
                reserve(&cfg, tp, promoted + 16) - reserve(&cfg, tp, promoted),
                kv + index + tables
            );
            assert!(reserve(&cfg, tp, 65536) >= promoted / 16 * (kv + index));
            let mut wider = cfg.clone();
            wider.moe_intermediate_size += tp;
            // 256 scratch rows + 1 propose row at the 65,536-token plateau.
            let reserve_rows = 256 + 1;
            assert_eq!(
                reserve(&wider, tp, 65536) - reserve(&cfg, tp, 65536),
                reserve_rows * 2 * cfg.num_experts_per_tok
            );
        }
        assert_eq!(reserve(&cfg, 1, usize::MAX), usize::MAX);
        cfg.indexer_n_heads = 0;
        assert_eq!(
            super::super::rank::resident_moe_mtp_serving_reserve(&cfg, true, true, false),
            0
        );
    }

    #[test]
    fn resident_moe_mtp_serving_reserve_matches_expert_precision_and_mode() {
        use super::super::rank::{
            resident_moe_mtp_serving_reserve, resident_moe_mtp_serving_reserve_for_budget,
        };
        let mib = 1024 * 1024;
        let mut cfg = sample_qwen4_exp_config();
        // Resident MoE (35B-A3B geometry: 40 layers, hidden=2048, moe_inter=512, 256 experts < 20 GiB).
        cfg.model_type = "qwen3_5_moe_text".to_string();
        cfg.architectures = vec!["Qwen3_5MoeForConditionalGeneration".to_string()];
        cfg.hidden_size = 2048;
        cfg.moe_intermediate_size = 512;
        cfg.num_hidden_layers = 40;
        cfg.num_experts = 256;
        cfg.hc_count = 1;
        cfg.indexer_n_heads = 0;
        let w4_256k = resident_moe_mtp_serving_reserve(&cfg, true, true, true);
        let fp16_256k = resident_moe_mtp_serving_reserve(&cfg, true, true, false);
        assert!(
            w4_256k > 256 * mib && w4_256k < 640 * mib,
            "W4 resident MoE MTP reserve at 256K should reflect compact W4 weights, got {} MiB",
            w4_256k / mib
        );
        assert!(
            fp16_256k > w4_256k + 900 * mib,
            "FP16 experts must reserve substantially more than W4 ({} vs {} MiB)",
            fp16_256k / mib,
            w4_256k / mib
        );
        // Reserve scales down cleanly with shorter context and TP=2 sharding.
        let w4_64k = resident_moe_mtp_serving_reserve_for_budget(
            &cfg,
            1,
            4_096,
            true,
            true,
            true,
            None,
            crate::cuda::MIN_HEADROOM_BYTES,
            false,
        );
        assert!(
            w4_64k < w4_256k,
            "shorter context should lower MTP KV reserve ({} vs {} MiB)",
            w4_64k / mib,
            w4_256k / mib
        );
        let fp16_tp2 = resident_moe_mtp_serving_reserve_for_budget(
            &cfg,
            2,
            16_384,
            true,
            true,
            false,
            None,
            crate::cuda::MIN_HEADROOM_BYTES,
            false,
        );
        assert!(
            fp16_tp2 < fp16_256k,
            "TP=2 should shard resident MoE MTP weights and KV ({} vs {} MiB)",
            fp16_tp2 / mib,
            fp16_256k / mib
        );
        // Non-serving or non-MTP leaves single-request / non-MTP budgets untouched.
        assert_eq!(resident_moe_mtp_serving_reserve(&cfg, false, true, true), 0);
        assert_eq!(resident_moe_mtp_serving_reserve(&cfg, true, false, true), 0);
        // Tiered MoE and dense models have their own dedicated reserves, while a
        // planner-selected resident Qwen4/QSA MoE must still reserve its resident MTP MoE layer.
        let tiered = sample_qwen4_exp_config();
        assert_eq!(
            resident_moe_mtp_serving_reserve(&tiered, true, true, true),
            0
        );
        let resident_qwen4 = tiered.with_tiered_moe_override(false);
        assert!(resident_qwen4.uses_qsa());
        let qwen4_w4_with_archive = resident_moe_mtp_serving_reserve_for_budget(
            &resident_qwen4,
            1,
            16_384,
            true,
            true,
            true,
            Some(468 * mib),
            crate::cuda::MIN_HEADROOM_BYTES,
            true,
        );
        assert!(
            qwen4_w4_with_archive > 300 * mib && qwen4_w4_with_archive < 460 * mib,
            "Qwen4-35B-A3B archive-sized W4 MTP reserve with vision should stay ~400 MiB (not 768 MiB), got {} MiB",
            qwen4_w4_with_archive / mib
        );
        // Without vision, post-MTP headroom increases by 128 MiB so CUDA graphs still fit.
        let qwen4_w4_no_vision = resident_moe_mtp_serving_reserve_for_budget(
            &resident_qwen4,
            1,
            16_384,
            true,
            true,
            true,
            Some(468 * mib),
            crate::cuda::MIN_HEADROOM_BYTES,
            false,
        );
        assert_eq!(qwen4_w4_no_vision - qwen4_w4_with_archive, 128 * mib);
        cfg.num_experts = 0;
        assert_eq!(resident_moe_mtp_serving_reserve(&cfg, true, true, true), 0);
    }

    #[test]
    fn target_embedding_budget_boundaries() {
        use super::super::rank::{
            plan_host_embed_with_budget, target_base_headroom, target_pool_geometry,
        };
        let mib = 1024 * 1024;
        let mut cfg = sample_qwen4_exp_config();
        cfg.num_experts = 0;
        cfg.tie_word_embeddings = false;
        cfg.vocab_size = 248_320;
        cfg.hidden_size = 5120;
        cfg.num_hidden_layers = 64;
        cfg.indexer_n_heads = 0;
        cfg.ple_layer_ids.clear();
        cfg.num_key_value_heads = 4;
        cfg.head_dim = 256;
        cfg.layer_types = (0..64)
            .map(|i| {
                if i % 4 == 3 {
                    LayerKind::FullAttention
                } else {
                    LayerKind::LinearAttention
                }
            })
            .collect();
        let (page, state) = target_pool_geometry(&cfg, 1, KvFormatPolicy::Tq4);
        assert_eq!(page * 16_384, 5_603_590_144);
        assert_eq!(state, 153_944_064);
        let weights = 17_258 * mib;
        let host = 14_834 * mib; // full replicated embedding, arena rounded to 2 MiB
        let scratch = 336 * mib;
        let staging = 128 * mib;
        let steady = page * 16_384
            + 3 * state
            + target_base_headroom(&cfg, 1, 16_384, 24 * 1024 * mib)
            + 16 * mib;
        let plan = |free, reserve| {
            plan_host_embed_with_budget(
                &cfg,
                weights,
                scratch,
                staging,
                free,
                16 * mib,
                Some(reserve),
            )
        };
        assert_eq!(plan(weights + scratch + steady, steady), (weights, false));
        assert_eq!(plan(weights + scratch + steady - 1, steady), (host, true));
        assert_eq!(plan(host + scratch + steady, steady), (host, true));
        assert_eq!(plan(host + scratch + steady - 1, steady), (weights, false));
        // Three execution slots fit even when eight requested serving slots do not.
        assert_eq!(
            plan(host + scratch + steady, steady + 5 * state),
            (weights, false)
        );
        // Staging and steady pools fit separately at equality, but not together.
        let boot = host + scratch + staging + 16 * mib + MIN_BOOT_MARGIN_BYTES;
        assert!(boot < host + scratch + steady);
        assert!(host + scratch + steady + staging > host + scratch + steady);
        assert_eq!(plan(usize::MAX - 1, usize::MAX), (weights, false));
        cfg.tie_word_embeddings = true;
        assert_eq!(
            plan_host_embed_with_budget(&cfg, weights, scratch, staging, 1, 0, Some(usize::MAX)),
            (weights, false)
        );
        let tiered = sample_qwen4_exp_config();
        assert_eq!(
            plan_host_embed_with_budget(&tiered, weights, scratch, staging, 1, 0, Some(usize::MAX)),
            (weights, true)
        );
    }

    #[test]
    fn serving_budget_offloads_embed_when_concurrent_mtp_state_slots_exceed_gpu_embed_slack() {
        use super::super::rank::plan_host_embed_with_serving_budget;
        let mut cfg = sample_qwen4_exp_config();
        cfg.num_experts = 0;
        cfg.tie_word_embeddings = false;
        cfg.vocab_size = 248_320;
        cfg.hidden_size = 5120;
        cfg.num_hidden_layers = 64;
        cfg.indexer_n_heads = 0;
        cfg.ple_layer_ids.clear();
        let mib = 1024 * 1024;
        let weights = 17_700 * mib;
        let scratch = 640 * mib;
        let staging = 300 * mib;
        let floor_steady = 3_800 * mib;
        let desired_steady = 8_350 * mib;
        let free_24g = 24_100 * mib;
        let (_, offload_24g) = plan_host_embed_with_serving_budget(
            &cfg,
            weights,
            scratch,
            staging,
            free_24g,
            16 * mib,
            Some(floor_steady),
            Some(desired_steady),
        );
        assert!(
            offload_24g,
            "24 GB card must offload 2.37 GiB embed_tokens so 24 concurrent MTP state slots fit"
        );
        let (_, offload_32g) = plan_host_embed_with_serving_budget(
            &cfg,
            weights,
            scratch,
            staging,
            32_000 * mib,
            16 * mib,
            Some(floor_steady),
            Some(desired_steady),
        );
        assert!(
            !offload_32g,
            "32 GB card fits both GPU embed_tokens and all 24 state slots"
        );
        assert_eq!(crate::mtp::serving_state_slots(1, 3).unwrap(), 8);
        assert_eq!(crate::mtp::serving_state_slots(2, 3).unwrap(), 16);
        assert_eq!(crate::mtp::serving_state_slots(4, 3).unwrap(), 24);
        assert!(crate::mtp::serving_state_slots(0, 3).is_err());
    }

    #[test]
    fn target_pool_geometry_preserves_tp_qsa_and_ple() {
        use super::super::rank::target_pool_geometry;
        let mut cfg = sample_qwen4_exp_config();
        let (page, state) = target_pool_geometry(&cfg, 1, KvFormatPolicy::Tq4);
        let (tp_page, tp_state) = target_pool_geometry(&cfg, 2, KvFormatPolicy::Tq4);
        let full = cfg
            .layer_types
            .iter()
            .filter(|kind| matches!(kind, LayerKind::FullAttention))
            .count();
        let qsa_page = full
            * cfg.indexer_kv_heads
            * (16 / cfg.indexer_compress_ratio)
            * cfg.indexer_head_dim
            * 2;
        let qsa_state = full
            * cfg.indexer_kv_heads
            * cfg.indexer_compress_ratio.saturating_sub(1).max(1)
            * (cfg.indexer_head_dim + 8)
            * 2;
        let ple = cfg.ple_layer_ids.len() * cfg.hc_count * cfg.hidden_size * 18;
        let replicated_state = ple + qsa_state;
        assert_eq!(tp_page, (page - qsa_page) / 2 + qsa_page);
        assert_eq!(tp_state, (state - replicated_state) / 2 + replicated_state);
        // KV heads replicate for TP=4 with two KV heads; QSA remains replicated.
        assert_eq!(
            target_pool_geometry(&cfg, 4, KvFormatPolicy::Tq4).0,
            tp_page
        );
        cfg.indexer_n_heads = 0;
        cfg.ple_layer_ids.clear();
        assert_eq!(
            target_pool_geometry(&cfg, 1, KvFormatPolicy::Tq4),
            (page - qsa_page, state - replicated_state)
        );
    }

    #[test]
    fn plan_host_embed_offload_respects_slack_and_fit_bounds() {
        let mib = 1024 * 1024;
        let gib = 1024 * mib;

        // 1. Tiered-MoE untied (`Qwen3.8-Flash-Next`) always uses mapped host `embed_tokens`.
        let tiered_cfg = sample_qwen4_exp_config();
        assert_eq!(
            plan_host_embed_offload(&tiered_cfg, 3_200 * mib, 336 * mib, 128 * mib, 24 * gib),
            (3_200 * mib, true)
        );

        // 2. Tied embeddings (`2B` / `4B`) never offload `embed_tokens`.
        let mut tied_cfg = sample_qwen4_exp_config();
        tied_cfg.num_experts = 0;
        tied_cfg.tie_word_embeddings = true;
        assert_eq!(
            plan_host_embed_offload(&tied_cfg, 3_600 * mib, 512 * mib, 128 * mib, 7_500 * mib),
            (3_600 * mib, false)
        );

        // 3. Untied dense `9B` (`vocab = 248,320`, `hidden = 4,096` -> `embed = 1,940 MiB`,
        //    `est_weight_bytes = 7,104 MiB`, `scratch = 512 MiB`, `staging = 128 MiB`):
        //    - Keeps GPU `embed_tokens` on 16 GiB (`15,400 MiB` free) and 24 GiB (`23,500 MiB` free).
        //    - Offloads `embed_tokens` to `MappedHostBuffer` on 8 GiB (`7,670 MiB` free), reducing
        //      `est_weight_bytes` to `5,164 MiB`.
        let mut dense_9b = sample_qwen4_exp_config();
        dense_9b.num_experts = 0;
        dense_9b.tie_word_embeddings = false;
        dense_9b.vocab_size = 248_320;
        dense_9b.hidden_size = 4_096;
        let est_9b = 7_104 * mib;
        let scratch_9b = 512 * mib;
        let staging_9b = 128 * mib;

        assert_eq!(
            plan_host_embed_offload(&dense_9b, est_9b, scratch_9b, staging_9b, 23_500 * mib),
            (est_9b, false)
        );
        assert_eq!(
            plan_host_embed_offload(&dense_9b, est_9b, scratch_9b, staging_9b, 15_400 * mib),
            (est_9b, false)
        );
        let (adjusted_8gb, offload_8gb) =
            plan_host_embed_offload(&dense_9b, est_9b, scratch_9b, staging_9b, 7_670 * mib);
        assert!(offload_8gb, "9B TP=1 on 8 GiB must offload embed_tokens");
        assert_eq!(adjusted_8gb, 5_164 * mib);

        // 4. Untied dense `27B TP=1` on 16 GiB (`est_weight_bytes = 16,900 MiB`, `hidden = 5,120`
        //    -> `embed = 2,425 MiB`, `without_embed = 14,476 MiB`): even without `embed_tokens`,
        //    `boot_without_gpu_embed + MIN_HEADROOM_BYTES > 15,400 MiB`, so offload is declined
        //    and pre-flight fails fast with the full model requirement.
        let mut dense_27b = dense_9b;
        dense_27b.hidden_size = 5_120;
        assert_eq!(
            plan_host_embed_offload(&dense_27b, 16_900 * mib, 384 * mib, 256 * mib, 15_400 * mib),
            (16_900 * mib, false)
        );
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn estimate_weight_arena_bytes_excludes_tied_lm_head_and_lut4_ple_scales() {
        // 1. Always-run synthetic safetensors archive covering tied `lm_head.weight`
        //    and multi-element `ple_embedding.weight_scale` vs scalar `ple_embedding.weight_scale`.
        let tmp_dir = std::env::temp_dir().join(format!(
            "warp34_est_weight_arena_test_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&tmp_dir);
        std::fs::create_dir_all(&tmp_dir).unwrap();
        let lm_bytes = 64 * 1024 * 1024usize;
        let lut4_scale_bytes = 32 * 1024 * 1024usize;
        let header = serde_json::json!({
            "lm_head.weight": {
                "dtype": "BF16",
                "shape": [16384, 2048],
                "data_offsets": [0, lm_bytes]
            },
            "model.layers.5.ple.ple_embedding.shard_00.weight_scale": {
                "dtype": "F16",
                "shape": [3355443, 5],
                "data_offsets": [lm_bytes, lm_bytes + lut4_scale_bytes]
            },
            "model.layers.11.ple.ple_embedding.weight_scale": {
                "dtype": "F16",
                "shape": [1],
                "data_offsets": [lm_bytes + lut4_scale_bytes, lm_bytes + lut4_scale_bytes + 2]
            }
        })
        .to_string();
        let st_path = tmp_dir.join("model.safetensors");
        {
            use std::io::Write;
            let mut f = std::fs::File::create(&st_path).unwrap();
            f.write_all(&(header.len() as u64).to_le_bytes()).unwrap();
            f.write_all(header.as_bytes()).unwrap();
            f.set_len((8 + header.len() + lm_bytes + lut4_scale_bytes + 2) as u64)
                .unwrap();
        }
        let synth_archive = crate::loader::SafetensorsArchive::open(&tmp_dir).unwrap();
        let mut synth_cfg = sample_qwen4_exp_config();
        synth_cfg.vocab_size = 16384;
        synth_cfg.hidden_size = 2048;
        // Tiered-MoE with untied embeddings hosts `embed_tokens` in `MappedHostBuffer`,
        // leaving only `lm_head.weight` (64 MiB) + 1-element FP8 PLE scale (256 B) + 96 MiB margin = 162 MiB.
        synth_cfg.tie_word_embeddings = false;
        let synth_tiered_untied =
            Qwen3_5ModelRank::estimate_weight_arena_bytes(&synth_cfg, &synth_archive, 1, Some(128));
        assert_eq!(synth_tiered_untied, 162 * 1024 * 1024);

        // With `embed_tokens` in `weight_arena` (`num_experts = 0`), untied includes both
        // `embed_tokens` (64 MiB) and `lm_head.weight` (64 MiB), while tied excludes `lm_head.weight`.
        synth_cfg.num_experts = 0;
        synth_cfg.tie_word_embeddings = false;
        let synth_untied =
            Qwen3_5ModelRank::estimate_weight_arena_bytes(&synth_cfg, &synth_archive, 1, Some(128));
        synth_cfg.tie_word_embeddings = true;
        let synth_tied =
            Qwen3_5ModelRank::estimate_weight_arena_bytes(&synth_cfg, &synth_archive, 1, Some(128));
        let _ = std::fs::remove_dir_all(&tmp_dir);
        assert_eq!(
            synth_untied - synth_tied,
            lm_bytes,
            "tied config must exclude redundant lm_head.weight (untied={synth_untied}, tied={synth_tied})"
        );
        // `synth_tied` only has `embed_tokens` (64 MiB) + 1-element FP8 PLE scale (256 B) + 96 MiB margin,
        // rounded up to 2 MiB alignment = 162 MiB (multi-element 32 MiB lut4-gptq `shard_00.weight_scale` is excluded).
        assert_eq!(synth_tied, 162 * 1024 * 1024);

        // 2. Real checkpoint check when `nchapman/Qwen3.8-Flash-Next-W4A16-HGPTQ` is cached locally.
        let Ok(dir) =
            crate::loader::resolve_hf_model_dir("nchapman/Qwen3.8-Flash-Next-W4A16-HGPTQ")
        else {
            eprintln!(
                "Skipping real-snapshot check in estimate_weight_arena_bytes_excludes_tied_lm_head_and_lut4_ple_scales: checkpoint not cached"
            );
            return;
        };
        let cfg = ModelConfig::from_dir(&dir).expect("parse config.json");
        let archive = crate::loader::SafetensorsArchive::open(&dir).expect("open archive");
        let tp1_bytes = Qwen3_5ModelRank::estimate_weight_arena_bytes(&cfg, &archive, 1, Some(128));
        let tp2_bytes = Qwen3_5ModelRank::estimate_weight_arena_bytes(&cfg, &archive, 2, Some(128));
        // Host-mmapped lut4-gptq ple_embedding.shard_*.weight_scale (~3.05 GiB across 128 shards) is excluded,
        // keeping TP=1 < 5.6 GiB (vs ~8.6 GiB without exclusion) and TP=2 < 4.3 GiB/rank (vs ~7.2 GiB).
        assert!(
            tp1_bytes < 5600 * 1024 * 1024,
            "unexpectedly large TP=1 weight_arena estimate: {} MiB",
            tp1_bytes / (1024 * 1024)
        );
        assert!(
            tp2_bytes < 4300 * 1024 * 1024,
            "unexpectedly large TP=2 weight_arena estimate: {} MiB",
            tp2_bytes / (1024 * 1024)
        );

        // Both untied tiered-MoE (`embed_tokens` in `MappedHostBuffer`, `lm_head.weight` in `weight_arena`)
        // and tied (`embed_tokens` in `weight_arena`, redundant `lm_head.weight` excluded) avoid duplicating
        // two 1.21 GiB vocab tables in GPU `weight_arena` (~4,246 MiB vs ~5,482 MiB if both were in VRAM).
        assert!(
            tp1_bytes < 4400 * 1024 * 1024,
            "expected untied tiered-MoE host_embed_tokens to keep TP=1 weight_arena < 4400 MiB (got {} MiB)",
            tp1_bytes / (1024 * 1024)
        );
        let mut tied_cfg = cfg.clone();
        tied_cfg.tie_word_embeddings = true;
        let tp1_tied =
            Qwen3_5ModelRank::estimate_weight_arena_bytes(&tied_cfg, &archive, 1, Some(128));
        // Untied quantized tiered-MoE online-quantizes `lm_head.weight` (`BF16 -> MarlinW8A16`,
        // saving ~596 MiB vs FP16 `embed_tokens` in the tied configuration).
        assert!(
            tp1_tied > tp1_bytes && tp1_tied - tp1_bytes >= 580 * 1024 * 1024,
            "expected untied MarlinW8A16 lm_head to save >=580 MiB vs tied FP16 embed_tokens (untied={tp1_bytes}, tied={tp1_tied})"
        );
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn pre_mlp_norm_targets_and_tiered_prerotated_scratch_reservation_preserve_0_ulp() {
        use crate::cuda::{CublasHandle, CudaStream, DeviceBuffer, f32_to_f16};
        use crate::model::weights::{
            FfnBlockWeights, LinearProj, MoeExpertStorage, MoeLayerWeights,
        };
        use warp34_kernels::ffi;

        let Ok(stream) = CudaStream::new(0) else {
            return;
        };
        let cublas = CublasHandle::new(&stream).unwrap();
        let rows = 5usize;
        let h_dim = 256usize;
        let sh_interm = 320usize; // not divisible by 128 -> padded inner.size_k() = 384 (TP=2 geometry)
        let sh_interm_padded = 384usize;
        let num_experts = 16usize;
        let top_k = 4usize;

        let d_router_w = DeviceBuffer::alloc(0, num_experts * h_dim * 2).unwrap();
        let d_sh_gate_w = DeviceBuffer::alloc(0, h_dim * 2).unwrap();
        let d_sh_gu_q = DeviceBuffer::alloc(0, (2 * sh_interm) * (h_dim / 8) * 4).unwrap();
        let d_sh_gu_s = DeviceBuffer::alloc(0, (2 * sh_interm) * (h_dim / 64) * 2).unwrap();
        let d_sh_dn_q = DeviceBuffer::alloc(0, h_dim * (sh_interm_padded / 8) * 4).unwrap();
        let d_sh_dn_s = DeviceBuffer::alloc(0, h_dim * (sh_interm_padded / 64) * 2).unwrap();
        d_router_w
            .copy_from_host(&vec![0x3000u16; num_experts * h_dim], &stream)
            .unwrap();
        d_sh_gate_w
            .copy_from_host(&vec![0x3400u16; h_dim], &stream)
            .unwrap();
        d_sh_gu_q
            .copy_from_host(
                &vec![0x9876_5432u32; (2 * sh_interm) * (h_dim / 8)],
                &stream,
            )
            .unwrap();
        d_sh_gu_s
            .copy_from_host(&vec![0x3400u16; (2 * sh_interm) * (h_dim / 64)], &stream)
            .unwrap();
        d_sh_dn_q
            .copy_from_host(
                &vec![0x8888_8888u32; h_dim * (sh_interm_padded / 8)],
                &stream,
            )
            .unwrap();
        d_sh_dn_s
            .copy_from_host(&vec![0x3400u16; h_dim * (sh_interm_padded / 64)], &stream)
            .unwrap();

        let make_moe = |experts: MoeExpertStorage| {
            FfnBlockWeights::Moe(Box::new(MoeLayerWeights {
                router_gate: LinearProj::DenseF16 {
                    weight_ptr: d_router_w.addr(),
                    size_n: num_experts,
                    size_k: h_dim,
                },
                num_experts,
                top_k,
                norm_topk_prob: true,
                scoring_func: 0,
                local_moe_interm: 128,
                routed_input_hadamard: 64,
                routed_down_hadamard: 64,
                experts,
                local_shared_interm: sh_interm,
                shared_gate_up_proj: Some(LinearProj::Hadamard {
                    inner: Box::new(LinearProj::MarlinW4A16 {
                        b_q_weight_ptr: d_sh_gu_q.addr(),
                        b_scales_ptr: d_sh_gu_s.addr(),
                        size_n: 2 * sh_interm,
                        size_k: h_dim,
                        group_blocks: 4,
                    }),
                    size_n: 2 * sh_interm,
                    size_k: h_dim,
                    block_size: 64,
                    pre_signs_ptr: 0,
                }),
                shared_down_proj: Some(LinearProj::Hadamard {
                    inner: Box::new(LinearProj::MarlinW4A16 {
                        b_q_weight_ptr: d_sh_dn_q.addr(),
                        b_scales_ptr: d_sh_dn_s.addr(),
                        size_n: h_dim,
                        size_k: sh_interm_padded,
                        group_blocks: 4,
                    }),
                    size_n: h_dim,
                    size_k: sh_interm,
                    block_size: 64,
                    pre_signs_ptr: 0,
                }),
                shared_expert_gate: Some(LinearProj::DenseF16 {
                    weight_ptr: d_sh_gate_w.addr(),
                    size_n: 1,
                    size_k: h_dim,
                }),
                routed_down_lora: None,
            }))
        };

        let ffn_tiered = make_moe(MoeExpertStorage::Tiered { layer_id: 0 });
        let d_normed = DeviceBuffer::alloc(0, rows * h_dim * 2).unwrap();
        let d_mlp_out = DeviceBuffer::alloc(0, rows * h_dim * 2).unwrap();
        let d_scratch = DeviceBuffer::alloc(0, 64 * 1024).unwrap();
        let ex_small = stream.exec(d_scratch.addr(), rows * h_dim * 2);
        // Insufficient scratch for both prerotated input and padded shared_down_proj workspace -> fallback [normed, 0]
        assert_eq!(
            ffn_tiered.pre_mlp_norm_targets(
                d_normed.addr(),
                d_mlp_out.addr(),
                &ex_small,
                rows,
                h_dim,
            ),
            [d_normed.addr(), 0]
        );
        let ex_ok = stream.exec(d_scratch.addr(), d_scratch.len_bytes);
        assert_eq!(
            ffn_tiered.pre_mlp_norm_targets(d_normed.addr(), d_mlp_out.addr(), &ex_ok, rows, h_dim),
            [d_normed.addr(), d_scratch.addr()]
        );

        let h_in: Vec<u16> = (0..rows * h_dim)
            .map(|i| f32_to_f16(((i % 29) as f32 - 14.0) * 0.05))
            .collect();
        d_normed.copy_from_host(&h_in, &stream).unwrap();
        // SAFETY: `d_normed` and `d_scratch` are live disjoint device buffers of size `>= rows * h_dim * 2` bytes.
        let rc = unsafe {
            ffi::warp34_block_hadamard_f16(
                &ex_ok,
                d_normed.addr() as *const std::ffi::c_void,
                d_scratch.addr() as *mut std::ffi::c_void,
                rows as i32,
                h_dim as i32,
                h_dim as i32,
                64,
            )
        };
        assert_eq!(rc, 0);
        let mut h_prerot_before = vec![0u16; rows * h_dim];
        d_scratch
            .copy_to_host(&mut h_prerot_before, &stream)
            .unwrap();

        let d_marlin_ws = DeviceBuffer::alloc(0, 4096).unwrap();
        let d_router = DeviceBuffer::alloc(0, rows * num_experts * 2).unwrap();
        let d_topw = DeviceBuffer::alloc(0, rows * top_k * 4).unwrap();
        let d_topids = DeviceBuffer::alloc(0, rows * top_k * 4).unwrap();
        let d_shgu = DeviceBuffer::alloc(0, rows * 2 * sh_interm * 2).unwrap();
        let d_shact = DeviceBuffer::alloc(0, rows * sh_interm * 2).unwrap();
        let d_shout = DeviceBuffer::alloc(0, rows * h_dim * 2).unwrap();
        let d_shgate = DeviceBuffer::alloc(0, rows * 2).unwrap();

        ffn_tiered
            .forward_with_prerotated_input(
                &ex_ok,
                &cublas,
                d_marlin_ws.addr(),
                d_marlin_ws.len_bytes / 4,
                d_normed.addr(),
                d_mlp_out.addr(),
                rows,
                h_dim,
                128,
                0,
                0,
                d_router.addr(),
                d_topw.addr(),
                d_topids.addr(),
                0,
                d_shgu.addr(),
                d_shact.addr(),
                d_shout.addr(),
                d_shgate.addr(),
                d_scratch.addr(),
            )
            .unwrap();

        // Verify the prerotated input stored at `d_scratch.addr()` was not overwritten by `shared_down_proj.forward`.
        let mut h_prerot_after = vec![0u16; rows * h_dim];
        d_scratch
            .copy_to_host(&mut h_prerot_after, &stream)
            .unwrap();
        assert_eq!(h_prerot_after, h_prerot_before);
    }

    #[test]
    fn tp1_tiered_moe_dflash2_caps_state_slots_for_graph_headroom() {
        let mib = 1024 * 1024;
        let gib = 1024 * mib;
        let tiered_cfg = sample_qwen4_exp_config();
        // On a 24 GiB TP=1 card with Qwen3.8-Flash-Next + DFlash2 (`M=8`, `min_slots=11`),
        // `evaluate_serving_kv_candidate_budget` must cap serving GDN state slots to `<= 16`
        // (`2 * 8` full concurrent DFlash2 verify sequences) rather than filling up to `19-20`
        // slots and starving CUDA Graph instantiation (`m_verify = 1..=8`, ~28 MiB/shape).
        let (slots_tp1_m8, _, _) = super::rank_capacity::evaluate_serving_kv_candidate_budget(
            &tiered_cfg,
            1,
            KvFormatPolicy::Tq4,
            false,
            8192,
            3_560 * mib,
            512 * mib,
            8 * mib,
            23_600 * mib,
            64,
            false,
            false,
            false,
            520 * mib,
            11,
            LoraCapacityReserve::default(),
            true,
        )
        .expect("TP=1 tiered MoE + DFlash2 M=8 must fit on 24 GiB");
        assert!(
            (11..=16).contains(&slots_tp1_m8),
            "expected TP=1 DFlash2 M=8 state slots in 11..=16 to preserve CUDA Graph VRAM headroom, got {slots_tp1_m8}"
        );

        // Multimodal `qwen4_exp` (`archive_has_vision = true`) must reserve enough extra headroom
        // (`>= 120 MiB` above the 200 MiB baseline, i.e. `>= 320 MiB` total covering
        // `Qwen3VisionEncoder::try_load` peak ~262–294 MiB + ViT workspace) to reject a tight
        // budget where text-only (`archive_has_vision = false`) still fits, while fitting 131K
        // (`8,192` pages) and `hot_per_layer >= 128` on a 24 GiB TP=1 card.
        let (slots_tp1_m8_vis, _, hot_tp1_m8_vis) =
            super::rank_capacity::evaluate_serving_kv_candidate_budget(
                &tiered_cfg,
                1,
                KvFormatPolicy::Tq4,
                false,
                8192,
                3_560 * mib,
                512 * mib,
                8 * mib,
                23_600 * mib,
                64,
                false,
                false,
                true,
                512 * mib,
                11,
                LoraCapacityReserve::default(),
                true,
            )
            .expect("TP=1 multimodal tiered MoE + DFlash2 M=8 must fit 131K on 24 GiB");
        assert!(
            (11..=16).contains(&slots_tp1_m8_vis),
            "expected multimodal TP=1 DFlash2 M=8 state slots in 11..=16, got {slots_tp1_m8_vis}"
        );
        assert!(
            hot_tp1_m8_vis >= 126,
            "expected multimodal TP=1 hot_per_layer >= 126, got {hot_tp1_m8_vis}"
        );
        // Behavioral verification: compare the minimum VRAM (`min_mib`) needed with
        // `archive_has_vision = true` vs `false` inside the `[20 GiB, 28 GiB)` 24 GiB card band,
        // proving `archive_has_vision = true` enforces `>= 120 MiB` extra headroom (`>= 320 MiB`
        // total reserve above the 200 MiB baseline).
        let min_fit_mib = |has_vis: bool| {
            let mut lo = 20_500usize;
            let mut hi = 28_000usize;
            while lo < hi {
                let mid = (lo + hi) / 2;
                if super::rank_capacity::evaluate_serving_kv_candidate_budget(
                    &tiered_cfg,
                    1,
                    KvFormatPolicy::Tq4,
                    false,
                    8192,
                    16_500 * mib,
                    512 * mib,
                    8 * mib,
                    mid * mib,
                    64,
                    false,
                    false,
                    has_vis,
                    512 * mib,
                    11,
                    LoraCapacityReserve::default(),
                    true,
                )
                .is_some()
                {
                    hi = mid;
                } else {
                    lo = mid + 1;
                }
            }
            lo
        };
        let min_txt_mib = min_fit_mib(false);
        let min_vis_mib = min_fit_mib(true);
        assert!(
            min_vis_mib >= min_txt_mib + 120,
            "expected multimodal reserve to require >= 120 MiB above text-only floor (txt={min_txt_mib} MiB, vis={min_vis_mib} MiB)"
        );

        // When `dflash_min_state_slots` is larger (e.g. `M=16` -> `19` slots on >= 40 GiB),
        // `.max(dflash_min_state_slots)` must still honor the drafter's minimum requirement.
        let (slots_tp1_m16, _, _) = super::rank_capacity::evaluate_serving_kv_candidate_budget(
            &tiered_cfg,
            1,
            KvFormatPolicy::Tq4,
            false,
            8192,
            3_560 * mib,
            512 * mib,
            8 * mib,
            40 * gib,
            64,
            false,
            false,
            false,
            2_400 * mib,
            19,
            LoraCapacityReserve::default(),
            true,
        )
        .expect("TP=1 tiered MoE + DFlash2 M=16 must fit on 40 GiB");
        assert_eq!(slots_tp1_m16, 19);
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn graph_launch_failure_clears_sticky_cuda_last_error() {
        let _dev = CudaDevice::set_current(0).unwrap();
        let stream = CudaStream::new(0).unwrap();
        let ex = stream.exec(0, 0);
        // Trigger a non-zero return from `warp34_graph_launch` (simulating OOM / invalid handle
        // during speculative CUDA Graph capture/launch fallback).
        // SAFETY: `0` is intentionally invalid and handled by CUDA runtime; `stream.handle` is live.
        let launch_rc = unsafe { ffi::warp34_graph_launch(0, stream.handle) };
        assert_ne!(launch_rc, 0);

        // An immediately following eager kernel that inspects `cudaGetLastError()` must NOT
        // fail due to a sticky error left behind by `warp34_graph_launch`.
        let d_in = DeviceBuffer::alloc(0, 256 * 2).unwrap();
        let d_out = DeviceBuffer::alloc(0, 4 * 256 * 2).unwrap();
        d_in.copy_from_host(&vec![0u16; 256], &stream).unwrap();
        // SAFETY: `d_in` (`[1, 256]`) and `d_out` (`[1, 4, 256]`) are live device buffers.
        let eager_rc = unsafe {
            ffi::warp34_hc_init_streams_f16(
                &ex,
                d_in.addr() as *const std::ffi::c_void,
                d_out.addr() as *mut std::ffi::c_void,
                std::ptr::null(),
                1,
                4,
                256,
            )
        };
        assert_eq!(
            eager_rc, 0,
            "sticky CUDA runtime error from failed graph launch poisoned subsequent eager kernel"
        );
        stream.synchronize().unwrap();
    }

    #[test]
    fn planner_selects_resident_or_tiered_moe_from_vram_budget() {
        let gib = 1024 * 1024 * 1024usize;
        let mib = 1024 * 1024usize;

        let qwen4_35b = synthetic_qwen4_moe_cfg(256, 512, 40);
        assert!(qwen4_35b.supports_tiered_moe());

        // Qwen4-35B-A3B W4A16-HGPTQ: non-PLE resident weights are ~19.46 GiB (TP=1)
        // and ~10.3 GiB/rank (TP=2).
        let fits_tp2_24g = super::rank_capacity::plan_resident_moe_fits(
            &qwen4_35b,
            2,
            23 * gib,
            10_300 * mib,
            256 * mib,
            8 * mib,
            true,
            KvFormatPolicy::Tq4,
            false,
            16_384,
            64,
            true,
            true,
            0,
            0,
            LoraCapacityReserve::default(),
            true,
        );
        assert!(
            fits_tp2_24g,
            "Qwen4-35B-A3B should select resident MoE on 2x 24 GiB"
        );

        let fits_tp1_24g = super::rank_capacity::plan_resident_moe_fits(
            &qwen4_35b,
            1,
            23 * gib,
            19_460 * mib,
            256 * mib,
            8 * mib,
            true,
            KvFormatPolicy::Tq4,
            false,
            4096,
            16,
            true,
            true,
            0,
            0,
            LoraCapacityReserve::default(),
            true,
        );
        assert!(
            fits_tp1_24g,
            "Qwen4-35B-A3B should select resident MoE on 1x 24 GiB"
        );

        let fits_tp1_16g = super::rank_capacity::plan_resident_moe_fits(
            &qwen4_35b,
            1,
            15 * gib,
            19_460 * mib,
            256 * mib,
            8 * mib,
            true,
            KvFormatPolicy::Tq4,
            false,
            4096,
            16,
            true,
            true,
            0,
            0,
            LoraCapacityReserve::default(),
            true,
        );
        assert!(
            !fits_tp1_16g,
            "Qwen4-35B-A3B must fall back to tiered MoE on a 16 GiB GPU"
        );

        // 80B Flash-Next (512 experts, ~22 GiB/rank on TP=2) must stay tiered on 2x 24 GiB.
        let flash_next = synthetic_qwen4_moe_cfg(512, 512, 48);
        let flash_fits_tp2_24g = super::rank_capacity::plan_resident_moe_fits(
            &flash_next,
            2,
            23 * gib,
            22_500 * mib,
            256 * mib,
            8 * mib,
            false,
            KvFormatPolicy::Tq4,
            false,
            4096,
            16,
            true,
            true,
            0,
            0,
            LoraCapacityReserve::default(),
            true,
        );
        assert!(
            !flash_fits_tp2_24g,
            "80B Flash-Next must stay tiered on 2x 24 GiB"
        );
    }

    fn synthetic_qwen4_moe_cfg(
        num_experts: usize,
        moe_intermediate_size: usize,
        num_hidden_layers: usize,
    ) -> ModelConfig {
        let mut cfg = ModelConfig::from_json(&serde_json::json!({
            "model_type": "qwen4_moe",
            "architectures": ["Qwen4MoeForCausalLM"],
            "hidden_size": 2048,
            "num_hidden_layers": num_hidden_layers,
            "num_attention_heads": 16,
            "num_key_value_heads": 4,
            "head_dim": 256,
            "vocab_size": 248320,
            "intermediate_size": 512,
            "moe_intermediate_size": moe_intermediate_size,
            "shared_expert_intermediate_size": 512,
            "num_experts": num_experts,
            "num_experts_per_tok": 8,
            "linear_num_key_heads": 16,
            "linear_num_value_heads": 32,
            "linear_key_head_dim": 128,
            "linear_value_head_dim": 128,
            "linear_conv_kernel_dim": 4,
            "full_attention_interval": 4,
            "hyper_connection_num_streams": 4,
            "hyper_connection_rank": 256,
            "ple_embed_dim": 1024,
            "ple_layer_ids": [1],
            "quantization_config": {
                "quant_method": "compressed-tensors",
                "config_groups": {
                    "group_0": {
                        "targets": ["Linear"],
                        "weights": {
                            "num_bits": 4,
                            "type": "int",
                            "symmetric": true,
                            "strategy": "group",
                            "group_size": 64
                        }
                    }
                }
            }
        }))
        .unwrap();
        cfg.tiered_moe_override = None;
        cfg
    }

    #[test]
    fn expand_serving_kv_pool_pages_uses_surplus_vram_without_shrinking_slots_or_offloading_embed()
    {
        // 1. Abundant surplus VRAM expands 16,384 -> 65,536 pages (4x cap, 1M tokens).
        let (pages, slots, offload) =
            super::rank_capacity::expand_serving_kv_pool_pages(16_384, 128, 128, false, |p| {
                (p <= 65_536).then_some((128, false, 0))
            });
        assert_eq!((pages, slots, offload), (65_536, 128, false));

        // 2. Stops at the highest 64-page step that preserves state slots and GPU-resident embed.
        let (pages, slots, offload) =
            super::rank_capacity::expand_serving_kv_pool_pages(16_384, 128, 128, false, |p| {
                if p <= 40_960 {
                    Some((128, false, 0))
                } else if p <= 49_152 {
                    // Would shrink state slots below base_slots -> rejected.
                    Some((96, false, 0))
                } else {
                    // Would force host-embed offload -> rejected.
                    Some((128, true, 0))
                }
            });
        assert_eq!((pages, slots, offload), (40_960, 128, false));

        // 3. Tight VRAM returns the base fit unchanged.
        let (pages, slots, offload) =
            super::rank_capacity::expand_serving_kv_pool_pages(16_384, 17, 17, true, |p| {
                (p <= 16_384).then_some((17, true, 0))
            });
        assert_eq!((pages, slots, offload), (16_384, 17, true));

        // 4. When state slots are still below `requested_state_slots` (e.g. 24 GiB Qwen4-35B DP=2
        // where static fit sees 11 < 32 slots), never eat leftover VRAM for marginal KV expansion
        // that would starve live GDN state-slot allocation.
        let (pages, slots, offload) =
            super::rank_capacity::expand_serving_kv_pool_pages(16_384, 11, 32, true, |p| {
                (p <= 16_704).then_some((11, true, 0))
            });
        assert_eq!((pages, slots, offload), (16_384, 11, true));
    }

    #[test]
    fn standard_qwen4_35b_vram_matrix_preserves_gdn_slots_and_kv_targets() {
        use super::rank_capacity::{
            evaluate_serving_kv_candidate_budget_with_mtp_weights, expand_serving_kv_pool_pages,
            select_tiered_moe_auto_fit_pages, serving_state_slots,
        };
        let gib = 1024 * 1024 * 1024usize;
        let mib = 1024 * 1024usize;
        let requested_slots = serving_state_slots(8).unwrap(); // 32 slots for max_num_seqs=8
        assert_eq!(requested_slots, 32);

        // Resident Qwen4-35B-A3B W4A16-HGPTQ profile (num_kv_heads=2, no PLE, ~18.5 GiB TP=1,
        // ~10.3 GiB/rank TP=2).
        let mut qwen4_resident = synthetic_qwen4_moe_cfg(256, 512, 40);
        qwen4_resident.num_key_value_heads = 2;
        qwen4_resident.ple_layer_ids.clear();
        qwen4_resident.tiered_moe_override = Some(false);
        let mtp_weight_bytes = 560 * mib;

        // 1. 24 GiB RTX 3090 / 3090 Ti / 4090 (TP=1 / DP=2) + MTP-3:
        //    Must fit 262,144 tokens (16,384 pages) AND must NOT expand KV past 16,384 when
        //    static base_slots < requested_slots (32), so live GDN slots stay at 14-16+ instead
        //    of being starved down to 11 for a marginal ~5K-token KV bump.
        let eval_24g_dp2_mtp = |pages: usize| {
            evaluate_serving_kv_candidate_budget_with_mtp_weights(
                &qwen4_resident,
                1,
                KvFormatPolicy::Tq4,
                false,
                pages,
                18_000 * mib,
                256 * mib,
                8 * mib,
                23_800 * mib,
                requested_slots,
                true,
                true,
                Some(mtp_weight_bytes),
                false,
                0,
                0,
                LoraCapacityReserve::default(),
                true,
            )
        };
        let (base_slots_24g, base_offload_24g, _) =
            eval_24g_dp2_mtp(16_384).expect("24 GiB Qwen4-35B DP=2 MTP-3 must fit 262K TQ4");
        assert!(
            base_slots_24g < requested_slots,
            "24 GiB Qwen4-35B DP=2 should be GDN-slot-bound in static fit (got {base_slots_24g} vs {requested_slots})"
        );
        let (exp_pages_24g, exp_slots_24g, _) = expand_serving_kv_pool_pages(
            16_384,
            base_slots_24g,
            requested_slots,
            base_offload_24g,
            eval_24g_dp2_mtp,
        );
        assert_eq!(
            exp_pages_24g, 16_384,
            "24 GiB Qwen4-35B DP=2 MTP-3 must not steal GDN-slot VRAM for marginal KV expansion"
        );
        assert_eq!(exp_slots_24g, base_slots_24g);

        // 2. 24 GiB RTX 3090 / 4090 (TP=1 / DP=2) + DFlash2:
        //    Must fit 262K TQ4 with >= 14 GDN slots and must NOT expand KV past 16,384 while
        //    below requested_slots (32).
        let eval_24g_dp2_dflash = |pages: usize| {
            evaluate_serving_kv_candidate_budget_with_mtp_weights(
                &qwen4_resident,
                1,
                KvFormatPolicy::Tq4,
                false,
                pages,
                19_100 * mib,
                256 * mib,
                8 * mib,
                23_800 * mib,
                requested_slots,
                false,
                false,
                None,
                false,
                1_350 * mib,
                14,
                LoraCapacityReserve::default(),
                true,
            )
        };
        let (base_slots_df, base_offload_df, _) =
            eval_24g_dp2_dflash(16_384).expect("24 GiB Qwen4-35B DP=2 DFlash2 must fit 262K TQ4");
        assert!(
            base_slots_df >= 14 && base_slots_df < requested_slots,
            "expected 14 <= base_slots < 32 for 24 GiB DFlash2, got {base_slots_df}"
        );
        let (exp_pages_df, exp_slots_df, _) = expand_serving_kv_pool_pages(
            16_384,
            base_slots_df,
            requested_slots,
            base_offload_df,
            eval_24g_dp2_dflash,
        );
        assert_eq!(
            exp_pages_df, 16_384,
            "24 GiB Qwen4-35B DP=2 DFlash2 must not steal GDN-slot VRAM for marginal KV expansion"
        );
        assert_eq!(exp_slots_df, base_slots_df);

        // 3. 2x 24 GiB (TP=2) + MTP-3:
        //    Abundant surplus VRAM satisfies all 32 requested GDN slots AND expands KV pool
        //    well beyond 262K (>= 512K) without offloading embeddings or shrinking slots.
        let eval_tp2_24g = |pages: usize| {
            evaluate_serving_kv_candidate_budget_with_mtp_weights(
                &qwen4_resident,
                2,
                KvFormatPolicy::Tq4,
                false,
                pages,
                10_300 * mib,
                256 * mib,
                8 * mib,
                23_600 * mib,
                requested_slots,
                true,
                true,
                Some(mtp_weight_bytes),
                false,
                0,
                0,
                LoraCapacityReserve::default(),
                true,
            )
        };
        let (base_slots_tp2, base_offload_tp2, _) =
            eval_tp2_24g(16_384).expect("2x 24 GiB Qwen4-35B TP=2 MTP-3 must fit 262K TQ4");
        assert_eq!(base_slots_tp2, requested_slots);
        assert!(!base_offload_tp2);
        let (exp_pages_tp2, exp_slots_tp2, exp_offload_tp2) = expand_serving_kv_pool_pages(
            16_384,
            base_slots_tp2,
            requested_slots,
            base_offload_tp2,
            eval_tp2_24g,
        );
        assert!(
            exp_pages_tp2 >= 32_768,
            "2x 24 GiB TP=2 should expand KV pool to >= 512K tokens, got {exp_pages_tp2} pages"
        );
        assert_eq!(exp_slots_tp2, requested_slots);
        assert!(!exp_offload_tp2);

        // 4-6. Tight-VRAM tiered-MoE auto-fit (16 GiB, 12 GiB, 8 GiB):
        let mut qwen4_tiered = synthetic_qwen4_moe_cfg(256, 512, 40);
        qwen4_tiered.num_key_value_heads = 2;
        qwen4_tiered.ple_layer_ids.clear();
        qwen4_tiered.tiered_moe_override = Some(true);
        let non_expert_bytes = 2_600 * mib;

        for (label, free_vram, native_mtp, min_pages, min_slots, min_hot) in [
            ("16g-mtp", 15_500 * mib, true, 8_192usize, 8usize, 64usize),
            ("12g-mtp", 11_500 * mib, true, 8_192usize, 4usize, 48usize),
            ("8g-plain", 7_500 * mib, false, 4_096usize, 4usize, 24usize),
        ] {
            let (pages, slots, _offload, hot_per_layer) =
                select_tiered_moe_auto_fit_pages(&qwen4_tiered, 1, 16_384, |pages| {
                    evaluate_serving_kv_candidate_budget_with_mtp_weights(
                        &qwen4_tiered,
                        1,
                        KvFormatPolicy::Tq4,
                        false,
                        pages,
                        non_expert_bytes,
                        256 * mib,
                        8 * mib,
                        free_vram,
                        requested_slots,
                        native_mtp,
                        native_mtp,
                        native_mtp.then_some(mtp_weight_bytes),
                        false,
                        0,
                        0,
                        LoraCapacityReserve::default(),
                        true,
                    )
                })
                .unwrap_or_else(|| panic!("tiered-MoE {label} ({} GiB) must fit", free_vram / gib));
            assert!(
                pages >= min_pages,
                "tiered-MoE {label}: expected >= {min_pages} pages, got {pages}"
            );
            assert!(
                slots >= min_slots,
                "tiered-MoE {label}: expected >= {min_slots} GDN slots, got {slots}"
            );
            assert!(
                hot_per_layer >= min_hot,
                "tiered-MoE {label}: expected >= {min_hot} hot experts/layer, got {hot_per_layer}"
            );
        }
    }

    #[test]
    fn compact_tiered_moe_fallback_preserves_dflash_reserve() {
        use super::rank_capacity::{
            TIERED_MOE_TP1_MIN_HOT_EXPERTS, plan_tiered_moe_hot_per_layer_with_options,
        };
        let cfg = sample_qwen4_exp_config();
        let exp_bytes = cfg.moe_expert_pack_layout().unwrap().stride;
        let base_kv = 1024 * 1024 * 1024usize;
        let min_state = 256 * 1024 * 1024usize;
        let tight_avail = base_kv + min_state + 512 * 1024 * 1024;

        let dflash_res = 700 * 1024 * 1024usize;
        let (hot_df, reserve_df) = plan_tiered_moe_hot_per_layer_with_options(
            &cfg,
            1,
            tight_avail,
            base_kv,
            min_state,
            false,
            dflash_res,
        );
        assert_eq!(hot_df, TIERED_MOE_TP1_MIN_HOT_EXPERTS);
        assert!(
            reserve_df >= hot_df * cfg.num_hidden_layers * exp_bytes + dflash_res,
            "compact fallback must preserve mandatory DFlash reserve (got {reserve_df})"
        );
    }

    #[test]
    fn plan_mtp_tiered_moe_hot_experts_never_overcommits_tight_vram() {
        use super::rank_capacity::plan_mtp_tiered_moe_hot_experts;
        let stride = 5 * 1024 * 1024usize; // 5 MiB/expert -> 64 experts = 320 MiB
        // With 160 MiB free, returning 64 would overcommit by 2x; must step down within budget.
        let free = 160 * 1024 * 1024usize;
        let k_hot = plan_mtp_tiered_moe_hot_experts(1, 512, stride, free);
        assert!(
            k_hot >= 1 && k_hot * stride <= free,
            "k_hot={k_hot} overcommitted {free}B"
        );
    }

    #[test]
    fn has_vision_weights_detects_muse_glimmer_vit_tower() {
        use super::rank_capacity::{
            MUSE_GLIMMER_VISION_LAZY_RESERVE_BYTES, has_vision_weights, vision_lazy_reserve_bytes,
        };
        use std::io::Write as _;

        let mut cfg = sample_qwen4_exp_config();
        cfg.model_type = "muse_glimmer".to_string();
        cfg.num_experts = 0;
        cfg.vision_config = Some(serde_json::from_str("{}").unwrap());
        assert_eq!(
            vision_lazy_reserve_bytes(&cfg, 1),
            MUSE_GLIMMER_VISION_LAZY_RESERVE_BYTES,
            "Muse Glimmer must reserve 2.0 GiB for ViT-G/14 weights + multi-image activation scratch"
        );

        let tmp_dir = std::env::temp_dir().join(format!(
            "warp34_muse_vision_detect_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&tmp_dir).unwrap();
        let write_safetensors = |path: &std::path::Path, tensor_name: &str, bytes: usize| {
            let hdr = format!(
                r#"{{"{tensor_name}":{{"dtype":"F16","shape":[{}],"data_offsets":[0,{bytes}]}}}}"#,
                bytes / 2
            );
            let mut f = std::fs::File::create(path).unwrap();
            f.write_all(&(hdr.len() as u64).to_le_bytes()).unwrap();
            f.write_all(hdr.as_bytes()).unwrap();
            f.write_all(&vec![0u8; bytes]).unwrap();
        };

        let muse_dir = tmp_dir.join("muse");
        std::fs::create_dir_all(&muse_dir).unwrap();
        write_safetensors(
            &muse_dir.join("model.safetensors"),
            "model.vision_tower.patch_embedder.patch_embedding.weight",
            4 * 1024 * 1024,
        );
        let muse_archive = crate::loader::SafetensorsArchive::open(&muse_dir).unwrap();
        assert!(
            has_vision_weights(&cfg, &muse_archive),
            "Muse Glimmer ViT-G/14 vision weights must be detected so rank_capacity reserves lazy vision VRAM"
        );

        let text_dir = tmp_dir.join("text_only");
        std::fs::create_dir_all(&text_dir).unwrap();
        write_safetensors(
            &text_dir.join("model.safetensors"),
            "model.embed_tokens.weight",
            4,
        );
        let text_archive = crate::loader::SafetensorsArchive::open(&text_dir).unwrap();
        assert!(
            !has_vision_weights(&cfg, &text_archive),
            "text-only archive must not report vision weights"
        );
        assert_eq!(
            Qwen3_5ModelRank::estimate_weight_arena_bytes(&cfg, &muse_archive, 1, None),
            Qwen3_5ModelRank::estimate_weight_arena_bytes(&cfg, &text_archive, 1, None),
            "estimate_weight_arena_bytes must skip model.vision_tower.* so vision weights are not double-counted"
        );

        let _ = std::fs::remove_dir_all(&tmp_dir);
    }
}
