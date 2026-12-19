use super::*;

#[test]
fn test_tensor_info_num_elems() {
    let t = TensorInfo {
        name: "test.weight".into(),
        shard_file: "model.safetensors".into(),
        offset: 0,
        len_bytes: 1024,
        dtype: "F16".into(),
        shape: vec![4, 8, 16],
    };
    assert_eq!(t.num_elems(), 4 * 8 * 16);
}

#[test]
fn test_transpose_gptq_qweight_k8_n_to_n_major() {
    // size_k = 16 (k8 = 2), size_n = 3
    // input is [k8, size_n] = [2, 3]
    // row 0: [1, 2, 3]
    // row 1: [4, 5, 6]
    let input = vec![1u32, 2, 3, 4, 5, 6];
    let out = transpose_gptq_qweight_k8_n_to_n_major(&input, 16, 3);
    // output should be [size_n, k8] = [3, 2]
    // col 0: [1, 4]
    // col 1: [2, 5]
    // col 2: [3, 6]
    assert_eq!(out, vec![1, 4, 2, 5, 3, 6]);
}

#[test]
fn test_model_config_from_json_parsing() {
    let json = serde_json::json!({
        "model_type": "qwen3_5",
        "hidden_size": 2560,
        "num_hidden_layers": 32,
        "num_attention_heads": 20,
        "num_key_value_heads": 4,
        "head_dim": 128,
        "vocab_size": 152064,
        "rms_norm_eps": 1e-6,
        "rope_theta": 1000000.0,
        "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"]
    });

    let cfg = ModelConfig::from_json(&json).unwrap();
    assert_eq!(cfg.model_type, "qwen3_5");
    assert_eq!(cfg.hidden_size, 2560);
    assert_eq!(cfg.num_hidden_layers, 32);
    assert_eq!(cfg.num_attention_heads, 20);
    assert_eq!(cfg.num_key_value_heads, 4);
    assert_eq!(cfg.head_dim, 128);
    assert_eq!(cfg.vocab_size, 152064);
    assert_eq!(cfg.rms_norm_eps, 1e-6);
    assert_eq!(cfg.layer_types.len(), 4);
    assert_eq!(cfg.max_position_embeddings, None);

    let with_max_pos = serde_json::json!({
        "model_type": "qwen3_5",
        "hidden_size": 2560,
        "num_hidden_layers": 32,
        "num_attention_heads": 20,
        "num_key_value_heads": 4,
        "head_dim": 128,
        "vocab_size": 152064,
        "max_position_embeddings": 262144,
        "layer_types": ["linear_attention", "full_attention"]
    });
    assert_eq!(
        ModelConfig::from_json(&with_max_pos)
            .unwrap()
            .max_position_embeddings,
        Some(262_144)
    );

    let nested_vl = serde_json::json!({
        "model_type": "qwen3_5_vl",
        "text_config": {
            "model_type": "qwen3_5_text",
            "hidden_size": 2560,
            "num_hidden_layers": 32,
            "num_attention_heads": 20,
            "num_key_value_heads": 4,
            "head_dim": 128,
            "vocab_size": 152064,
            "max_position_embeddings": 131072,
            "layer_types": ["linear_attention", "full_attention"]
        }
    });
    assert_eq!(
        ModelConfig::from_json(&nested_vl)
            .unwrap()
            .max_position_embeddings,
        Some(131_072)
    );
}

#[test]
fn test_architecture_capabilities_compose_independently() {
    let mut cfg = ModelConfig::from_json(&serde_json::json!({
        "model_type": "qwen3_5",
        "hidden_size": 2560,
        "num_hidden_layers": 4,
        "num_attention_heads": 20,
        "num_key_value_heads": 4,
        "head_dim": 128,
        "vocab_size": 152064
    }))
    .unwrap();
    assert!(!cfg.uses_hyper_connection());
    assert!(!cfg.uses_qsa());
    assert!(!cfg.uses_ple());
    assert!(!cfg.uses_tiered_moe());

    cfg.hc_count = 4;
    assert!(cfg.uses_hyper_connection());
    assert_eq!(cfg.hyper_hidden_size(), 10240);
    assert!(!cfg.uses_qsa());
    assert!(!cfg.uses_ple());
    cfg.hc_count = 1;
    cfg.indexer_n_heads = 4;
    cfg.indexer_head_dim = 128;
    assert!(cfg.uses_qsa());
    assert!(!cfg.uses_hyper_connection());
    cfg.ple_embed_dim = 2560;
    assert!(!cfg.uses_ple());
    cfg.ple_layer_ids = vec![2];
    assert!(cfg.uses_ple());
    cfg.num_experts = 512;
    assert!(!cfg.uses_tiered_moe());
    assert!(!cfg.is_qwen4_exp());
    // A non-qwen4_exp model whose symmetric U4B8 routed experts exceed 20 GiB
    // automatically selects tiered host/VRAM MoE storage.
    cfg.num_hidden_layers = 36;
    cfg.moe_intermediate_size = 640;
    cfg.quant = QuantScheme::Gptq {
        bits: 4,
        group_size: 32,
        sym: true,
        desc_act: false,
    };
    assert!(cfg.uses_tiered_moe());
    cfg.num_hidden_layers = 4;
    assert!(!cfg.uses_tiered_moe());
    cfg.model_type = "qwen4_exp".into();
    assert!(cfg.uses_tiered_moe());
    assert!(!cfg.uses_hyper_connection());
}

#[test]
fn test_model_config_layer_scale_rejected() {
    let json_bool = serde_json::json!({
        "model_type": "qwen3_5",
        "hidden_size": 2560,
        "num_hidden_layers": 32,
        "num_attention_heads": 20,
        "layer_scale": true
    });
    assert!(ModelConfig::from_json(&json_bool).is_err());

    let json_num = serde_json::json!({
        "model_type": "qwen3_5",
        "hidden_size": 2560,
        "num_hidden_layers": 32,
        "num_attention_heads": 20,
        "layer_scale": 1
    });
    assert!(ModelConfig::from_json(&json_num).is_err());
}

#[test]
fn test_read_row_f32_dtypes_and_bounds() {
    use crate::cuda::{f32_to_bf16, f32_to_f16};
    let tmp = std::env::temp_dir().join(format!("warp34_loader_row_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).unwrap();
    let st_path = tmp.join("model.safetensors");

    let f32_vals: [f32; 6] = [1.0, -2.5, 3.25, -4.0, 5.5, 6.75];
    let f32_bytes: Vec<u8> = f32_vals.iter().flat_map(|v| v.to_le_bytes()).collect();
    let bf16_bytes: Vec<u8> = f32_vals
        .iter()
        .flat_map(|&v| f32_to_bf16(v).to_le_bytes())
        .collect();
    let f16_bytes: Vec<u8> = f32_vals
        .iter()
        .flat_map(|&v| f32_to_f16(v).to_le_bytes())
        .collect();
    let i32_bytes: Vec<u8> = [10i32, 20, 30, 40]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();

    let tensors: &[(&str, &str, &[usize], &[u8])] = &[
        ("mat_f32", "F32", &[3, 2], &f32_bytes),
        ("mat_bf16", "BF16", &[3, 2], &bf16_bytes),
        ("mat_f16", "F16", &[3, 2], &f16_bytes),
        ("vec_1d", "F32", &[6], &f32_bytes),
        ("mat_i32", "I32", &[2, 2], &i32_bytes),
        ("mat_trunc", "F32", &[3, 2], &f32_bytes[..16]),
    ];
    let mut header = serde_json::Map::new();
    let mut off = 0usize;
    for (name, dtype, shape, bytes) in tensors {
        header.insert(
            (*name).to_owned(),
            serde_json::json!({
                "dtype": dtype,
                "shape": shape,
                "data_offsets": [off, off + bytes.len()],
            }),
        );
        off += bytes.len();
    }
    let mut hdr_bytes = serde_json::to_vec(&serde_json::Value::Object(header)).unwrap();
    while !hdr_bytes.len().is_multiple_of(8) {
        hdr_bytes.push(b' ');
    }
    let mut file_bytes = (hdr_bytes.len() as u64).to_le_bytes().to_vec();
    file_bytes.extend_from_slice(&hdr_bytes);
    for (_, _, _, bytes) in tensors {
        file_bytes.extend_from_slice(bytes);
    }
    std::fs::write(&st_path, file_bytes).unwrap();

    let archive = SafetensorsArchive::open(&st_path).unwrap();
    assert_eq!(archive.read_row_f32("mat_f32", 0).unwrap(), vec![1.0, -2.5]);
    assert_eq!(
        archive.read_row_f32("mat_f32", 1).unwrap(),
        vec![3.25, -4.0]
    );
    assert_eq!(archive.read_row_f32("mat_f32", 2).unwrap(), vec![5.5, 6.75]);
    assert_eq!(
        archive.read_row_f32("mat_bf16", 1).unwrap(),
        vec![3.25, -4.0]
    );
    assert_eq!(archive.read_row_f32("mat_f16", 2).unwrap(), vec![5.5, 6.75]);

    assert!(archive.read_row_f32("mat_f32", 3).is_err());
    assert!(archive.read_row_f32("vec_1d", 0).is_err());
    assert!(archive.read_row_f32("mat_i32", 0).is_err());
    assert!(archive.read_row_f32("mat_trunc", 2).is_err());
    let _ = std::fs::remove_dir_all(&tmp);
}

fn muse_glimmer_1_5_fixture_json() -> Json {
    let mut layer_types = Vec::with_capacity(52);
    let mut layer_rope_theta = Vec::with_capacity(52);
    for i in 0..52 {
        if (i + 1) % 4 == 0 {
            layer_types.push(serde_json::json!("full_attention"));
            layer_rope_theta.push(serde_json::json!(0));
        } else {
            layer_types.push(serde_json::json!("sliding_attention"));
            layer_rope_theta.push(serde_json::json!(500000.0));
        }
    }
    serde_json::json!({
        "architectures": ["MuseGlimmerForConditionalGeneration"],
        "model_type": "muse_glimmer",
        "image_token_id": 200092,
        "text_config": {
            "attention_bias": false,
            "bos_token_id": 200000,
            "eos_token_id": 200001,
            "final_logit_softcapping": 20.0,
            "head_dim": 128,
            "hidden_activation": "silu",
            "hidden_size": 6656,
            "intermediate_size": 19968,
            "layer_rope_theta": layer_rope_theta,
            "layer_types": layer_types,
            "max_position_embeddings": 1048576,
            "model_type": "muse_glimmer_text",
            "num_attention_heads": 32,
            "num_hidden_layers": 52,
            "num_key_value_heads": 2,
            "output_multiplier": 0.19611613513818404,
            "pad_token_id": 200018,
            "post_norm_eps": 1e-8,
            "qk_scale_factor": 3.87,
            "rms_norm_eps": 1e-5,
            "rope_parameters": { "rope_theta": 500000.0, "rope_type": "default" },
            "sliding_window": 2048,
            "tie_word_embeddings": false,
            "vocab_size": 202048
        },
        "vision_config": {
            "hidden_act": "gelu",
            "hidden_size": 1536,
            "intermediate_size": 8960,
            "num_attention_heads": 16,
            "num_hidden_layers": 50,
            "patch_size": 14,
            "use_ij_pos_encoding": true
        }
    })
}

#[test]
fn parses_muse_glimmer_1_5_config_and_rejects_invalid_swa_irope() {
    let mg_json = muse_glimmer_1_5_fixture_json();
    let cfg = ModelConfig::from_json(&mg_json).unwrap();
    assert_eq!(cfg.family(), ModelFamily::MuseGlimmer);
    assert!(cfg.is_muse_glimmer() && !cfg.is_qwen3_vl() && !cfg.is_qwen4_exp());
    assert!(cfg.has_sandwich_norms() && cfg.has_embed_norm() && !cfg.final_norm_is_unit_offset());
    assert_eq!(
        (
            cfg.num_hidden_layers,
            cfg.num_linear_attention_layers(),
            cfg.exec_full_attn_layer_count(),
            cfg.hidden_size,
            cfg.intermediate_size,
            cfg.num_attention_heads,
            cfg.num_key_value_heads,
            cfg.head_dim,
            cfg.rotary_dim,
        ),
        (52, 0, 52, 6656, 19968, 32, 2, 128, 128)
    );
    assert!((cfg.rms_norm_eps - 1e-5).abs() < 1e-9);
    assert!((cfg.post_norm_eps - 1e-8).abs() < 1e-11);
    assert!((cfg.qk_scale_factor - 3.87).abs() < 1e-5);
    assert!((cfg.output_multiplier - 0.19611614).abs() < 1e-6);
    assert_eq!(cfg.final_logit_softcapping, Some(20.0));
    assert_eq!(cfg.eos_token_ids, vec![200001]);
    assert!(cfg.vision_config.is_some());
    let mut no_vision = mg_json.clone();
    no_vision.as_object_mut().unwrap().remove("vision_config");
    assert!(
        ModelConfig::from_json(&no_vision)
            .unwrap()
            .vision_config
            .is_none()
    );
    let mut with_vision = mg_json.clone();
    with_vision["out_hidden_size"] = serde_json::json!(6144);
    with_vision["projector_hidden_size"] = serde_json::json!(4096);
    with_vision["vision_config"] = serde_json::json!({
        "hidden_size": 1536,
        "intermediate_size": 8960,
        "num_attention_heads": 16,
        "num_hidden_layers": 50,
        "patch_size": 14,
        "patch_temporal": 2,
        "merge_size": 2,
        "pos_emb_height": 32,
        "pos_emb_width": 32,
        "max_position_embeddings": 1024,
        "use_ij_pos_encoding": true,
        "layer_norm_eps": 1e-5,
        "hidden_act": "gelu",
        "rope_parameters": { "rope_theta": 10000.0 },
        "layer_types": ["window_attention", "full_attention"]
    });
    let vcfg = ModelConfig::from_json(&with_vision)
        .unwrap()
        .vision_config
        .expect("Muse Glimmer vision_config parsed");
    assert!(vcfg.is_muse_glimmer);
    assert_eq!(
        (
            vcfg.depth,
            vcfg.hidden_size,
            vcfg.intermediate_size,
            vcfg.num_heads,
            vcfg.head_dim(),
            vcfg.patch_size,
            vcfg.temporal_patch_size,
            vcfg.spatial_merge_size,
            vcfg.out_hidden_size,
            vcfg.projector_hidden_size,
            vcfg.image_token_id,
        ),
        (50, 1536, 8960, 16, 96, 14, 2, 2, 6144, 4096, 200092)
    );
    assert!(vcfg.use_ij_pos_encoding);
    assert_eq!(vcfg.layer_types, vec!["window_attention", "full_attention"]);
    for i in 0..52 {
        let is_global = (i + 1) % 4 == 0;
        assert_eq!(
            cfg.layer_sliding_window(i),
            if is_global { 0 } else { 2048 }
        );
        assert_eq!(
            cfg.layer_rope_theta(i),
            if is_global { 0.0 } else { 500_000.0 }
        );
    }

    let mut bad_theta = mg_json.clone();
    bad_theta["text_config"]["layer_rope_theta"] = serde_json::json!([500000.0, 0.0]);
    assert!(ModelConfig::from_json(&bad_theta).is_err());

    let mut bad_swa = mg_json;
    bad_swa["text_config"]["sliding_window"] = serde_json::json!(0);
    assert!(ModelConfig::from_json(&bad_swa).is_err());
}

fn cfg_with_quant(qcfg: serde_json::Value) -> io::Result<QuantScheme> {
    let root = serde_json::json!({
        "model_type": "qwen3_5_text",
        "hidden_size": 1024,
        "num_hidden_layers": 2,
        "num_attention_heads": 8,
        "num_key_value_heads": 2,
        "head_dim": 128,
        "vocab_size": 1024,
        "layer_types": ["linear_attention", "full_attention"],
        "quantization_config": qcfg,
    });
    ModelConfig::from_json(&root).map(|c| c.quant)
}

#[test]
fn test_parse_quant_supported_schemes() {
    for gs in [32usize, 64, 128] {
        for sym in [true, false] {
            let q = cfg_with_quant(serde_json::json!({
                "quant_method": "compressed-tensors",
                "format": "pack-quantized",
                "config_groups": {
                    "group_0": {
                        "format": "pack-quantized",
                        "targets": ["Linear"],
                        "weights": {
                            "num_bits": 4,
                            "type": "int",
                            "strategy": "group",
                            "group_size": gs,
                            "symmetric": sym,
                            "actorder": "static"
                        }
                    }
                },
                "ignore": ["lm_head"]
            }))
            .unwrap();
            assert_eq!(
                q,
                QuantScheme::CompressedTensors {
                    num_bits: 4,
                    group_size: gs,
                    symmetric: sym,
                    code_offset_half: false,
                    ignore: vec!["lm_head".into()],
                    rules: None,
                }
            );
            assert_eq!(q.expects_zero_points(), !sym);
        }
    }

    // Compressed-tensors W8A16 group & channelwise + multi-group (Linear + Embedding)
    let q_w8_chan = cfg_with_quant(serde_json::json!({
            "quant_method": "compressed-tensors",
            "format": "pack-quantized",
            "config_groups": {
                "group_0": {
                    "targets": ["Embedding"],
                    "weights": { "num_bits": 8, "type": "int", "strategy": "channel", "symmetric": true }
                },
                "group_1": {
                    "targets": ["Linear"],
                    "weights": { "num_bits": 8, "type": "int", "strategy": "channel", "symmetric": true }
                }
            }
        }))
        .unwrap();
    assert_eq!(q_w8_chan.bits(), 8);
    assert!(q_w8_chan.is_channelwise());

    // GPTQ W4A16 & W8A16 with `-:` dynamic skip overrides
    for (bits, gs) in [(4usize, 32i64), (4, 64), (4, 128), (8, 128), (8, -1)] {
        let q = cfg_with_quant(serde_json::json!({
            "quant_method": "gptq",
            "bits": bits,
            "group_size": gs,
            "sym": true,
            "desc_act": false,
            "dynamic": { "-:.*in_proj_a.*": {} }
        }))
        .unwrap();
        assert_eq!(q.bits(), bits);
        assert_eq!(q.is_channelwise(), gs == -1);
    }

    // AWQ gemm W4A16 (zero_point = true & false)
    for zp in [true, false] {
        let q = cfg_with_quant(serde_json::json!({
            "quant_method": "awq",
            "bits": 4,
            "group_size": 64,
            "zero_point": zp,
            "version": "gemm"
        }))
        .unwrap();
        assert_eq!(
            q,
            QuantScheme::Awq {
                bits: 4,
                group_size: 64,
                zero_point: zp
            }
        );
        assert!(q.is_awq_packing());
        assert_eq!(q.expects_zero_points(), zp);
    }

    // AutoRound GPTQ & AWQ packing
    let ar_gptq = cfg_with_quant(serde_json::json!({
        "quant_method": "auto-round",
        "bits": 4,
        "group_size": 128,
        "sym": true,
        "data_type": "int",
        "packing_format": "auto_round:auto_gptq"
    }))
    .unwrap();
    assert!(!ar_gptq.is_awq_packing());

    let ar_awq = cfg_with_quant(serde_json::json!({
        "quant_method": "auto-round",
        "bits": 4,
        "group_size": 32,
        "sym": false,
        "data_type": "int",
        "packing_format": "auto_round:auto_awq"
    }))
    .unwrap();
    assert!(ar_awq.is_awq_packing());
    assert!(ar_awq.expects_zero_points());
}

#[test]
fn test_parse_quant_rejects_unsupported_schemes_with_clear_diagnostics() {
    let bad_cases: &[(&str, serde_json::Value, &str)] = &[
        (
            "fp8 method",
            serde_json::json!({ "quant_method": "fp8" }),
            "unsupported quantization method 'fp8'",
        ),
        (
            "mxfp4 method",
            serde_json::json!({ "quant_method": "mxfp4" }),
            "unsupported quantization method 'mxfp4'",
        ),
        (
            "bitsandbytes method",
            serde_json::json!({ "quant_method": "bitsandbytes", "load_in_4bit": true }),
            "unsupported quantization method 'bitsandbytes'",
        ),
        (
            "ct float-quantized",
            serde_json::json!({
                "quant_method": "compressed-tensors",
                "format": "float-quantized",
                "config_groups": { "group_0": { "weights": { "num_bits": 8, "type": "float" } } }
            }),
            "float-quantized",
        ),
        (
            "ct activation quant W8A8",
            serde_json::json!({
                "quant_method": "compressed-tensors",
                "format": "pack-quantized",
                "config_groups": {
                    "group_0": {
                        "input_activations": { "num_bits": 8, "type": "int" },
                        "weights": { "num_bits": 8, "type": "int", "strategy": "channel", "symmetric": true }
                    }
                }
            }),
            "activation quantization",
        ),
        (
            "ct asymmetric 8-bit",
            serde_json::json!({
                "quant_method": "compressed-tensors",
                "format": "pack-quantized",
                "config_groups": {
                    "group_0": {
                        "weights": { "num_bits": 8, "type": "int", "strategy": "group", "group_size": 128, "symmetric": false }
                    }
                }
            }),
            "asymmetric 8-bit",
        ),
        (
            "ct dynamic actorder",
            serde_json::json!({
                "quant_method": "compressed-tensors",
                "format": "pack-quantized",
                "config_groups": {
                    "group_0": {
                        "weights": { "num_bits": 4, "type": "int", "strategy": "group", "group_size": 128, "actorder": "weight" }
                    }
                }
            }),
            "actorder",
        ),
        (
            "gptq asymmetric",
            serde_json::json!({ "quant_method": "gptq", "bits": 4, "group_size": 128, "sym": false }),
            "sym=false",
        ),
        (
            "gptq desc_act",
            serde_json::json!({ "quant_method": "gptq", "bits": 4, "group_size": 128, "sym": true, "desc_act": true }),
            "desc_act=true",
        ),
        (
            "gptq mixed dynamic bits",
            serde_json::json!({
                "quant_method": "gptq",
                "bits": 4,
                "group_size": 128,
                "sym": true,
                "dynamic": { "+:.*mlp.*": { "bits": 8 } }
            }),
            "dynamic override",
        ),
        (
            "awq gemv",
            serde_json::json!({ "quant_method": "awq", "bits": 4, "group_size": 128, "version": "gemv" }),
            "AWQ version 'gemv'",
        ),
        (
            "unsupported 4-bit group_size=16",
            serde_json::json!({ "quant_method": "awq", "bits": 4, "group_size": 16, "version": "gemm" }),
            "group_size=16",
        ),
        (
            "autoround mxfp4",
            serde_json::json!({ "quant_method": "auto-round", "bits": 4, "data_type": "mx_fp4" }),
            "data_type='mx_fp4'",
        ),
    ];

    for (label, qcfg, needle) in bad_cases {
        let err = cfg_with_quant(qcfg.clone()).expect_err(label);
        assert!(
            err.to_string().contains(needle),
            "case '{label}' error '{err}' did not contain '{needle}'"
        );
    }
}

#[test]
fn test_standalone_quantize_config_fallback_and_g_idx_validation() {
    let tmp = std::env::temp_dir().join(format!("warp34_qcfg_fallback_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).unwrap();
    std::fs::write(
        tmp.join("config.json"),
        serde_json::to_vec(&serde_json::json!({
            "model_type": "qwen3_5_text",
            "hidden_size": 1024,
            "num_hidden_layers": 2,
            "num_attention_heads": 8,
            "num_key_value_heads": 2,
            "head_dim": 128,
            "vocab_size": 1024,
            "layer_types": ["linear_attention", "full_attention"],
        }))
        .unwrap(),
    )
    .unwrap();
    std::fs::write(
        tmp.join("quantize_config.json"),
        serde_json::to_vec(&serde_json::json!({
            "bits": 4,
            "group_size": 64,
            "zero_point": true,
            "version": "gemm"
        }))
        .unwrap(),
    )
    .unwrap();
    let cfg = ModelConfig::from_dir(&tmp).unwrap();
    assert_eq!(
        cfg.quant,
        QuantScheme::Awq {
            bits: 4,
            group_size: 64,
            zero_point: true,
        }
    );
    let _ = std::fs::remove_dir_all(&tmp);

    // Static sequential & all-zero g_idx succeed; permuted g_idx fails fast.
    let seq_g: Vec<u32> = (0..128).map(|k| (k / 32) as u32).collect();
    validate_static_gptq_g_idx(&seq_g, 128, 32, "blk.g_idx").unwrap();
    validate_static_gptq_g_idx(&[0u32; 128], 128, 32, "blk.g_idx").unwrap();
    let mut perm_g = seq_g;
    perm_g.swap(0, 32);
    let err = validate_static_gptq_g_idx(&perm_g, 128, 32, "blk.g_idx").unwrap_err();
    assert!(err.to_string().contains("non-sequential g_idx"));
}

#[test]
fn test_awq_and_u8b128_unpack_and_dequant_roundtrip() {
    const AWQ_ORDER: [usize; 8] = [0, 2, 4, 6, 1, 3, 5, 7];
    let size_k = 64usize;
    let size_n = 16usize;
    let group_size = 32usize;
    let num_groups = size_k / group_size;
    let n8 = size_n / 8;

    let mut raw_q = vec![0u8; size_k * size_n];
    for k in 0..size_k {
        for n in 0..size_n {
            raw_q[k * size_n + n] = ((k * 7 + n * 3 + 5) & 0xF) as u8;
        }
    }
    let mut raw_zp = vec![0u8; num_groups * size_n];
    for g in 0..num_groups {
        for n in 0..size_n {
            raw_zp[g * size_n + n] = ((g * 5 + n * 11 + 1) & 0xF) as u8;
        }
    }
    let mut scales_n_kg = vec![0u16; size_n * num_groups];
    for n in 0..size_n {
        for g in 0..num_groups {
            scales_n_kg[n * num_groups + g] = f32_to_f16(0.0625 * ((n + g + 1) as f32));
        }
    }

    // Pack in AutoAWQ [K, N/8] and [K/g, N/8] interleaved order
    let mut awq_qw = vec![0u32; size_k * n8];
    for k in 0..size_k {
        for np in 0..n8 {
            let mut w = 0u32;
            for (slot, &c) in AWQ_ORDER.iter().enumerate() {
                w |= (raw_q[k * size_n + np * 8 + c] as u32) << (slot * 4);
            }
            awq_qw[k * n8 + np] = w;
        }
    }
    let mut awq_qz = vec![0u32; num_groups * n8];
    for g in 0..num_groups {
        for np in 0..n8 {
            let mut w = 0u32;
            for (slot, &c) in AWQ_ORDER.iter().enumerate() {
                w |= (raw_zp[g * size_n + np * 8 + c] as u32) << (slot * 4);
            }
            awq_qz[g * n8 + np] = w;
        }
    }

    let unpacked_w = unpack_awq_qweight_k_n8_to_n_major(&awq_qw, size_k, size_n);
    let unpacked_z = unpack_awq_qzeros_kg_n8_to_n_major(&awq_qz, size_k, size_n, group_size);
    let deq = dequant_u4_zp_n_major_to_f16(
        &unpacked_w,
        &scales_n_kg,
        &unpacked_z,
        size_n,
        size_k,
        group_size,
    );
    for n in 0..size_n {
        for k in 0..size_k {
            let g = k / group_size;
            let q = raw_q[k * size_n + n] as i32;
            let z = raw_zp[g * size_n + n] as i32;
            let s = f16_to_f32(scales_n_kg[n * num_groups + g]);
            let expected = f32_to_f16(((q - z) as f32) * s);
            assert_eq!(deq[n * size_k + k], expected, "mismatch at n={n}, k={k}");
        }
    }

    // U8B128 GPTQ [K/4, N] -> [N, K/4] -> FP16 roundtrip
    let k4 = size_k / 4;
    let mut gptq_u8 = vec![0u32; k4 * size_n];
    for kw in 0..k4 {
        for n in 0..size_n {
            let mut w = 0u32;
            for b in 0..4 {
                let k = kw * 4 + b;
                let u = ((k * 13 + n * 17) & 0xFF) as u32;
                w |= u << (b * 8);
            }
            gptq_u8[kw * size_n + n] = w;
        }
    }
    let n_maj_u8 = transpose_gptq_qweight_k4_n_to_n_major(&gptq_u8, size_k, size_n);
    let deq_u8 = dequant_u8b128_n_major_to_f16(&n_maj_u8, &scales_n_kg, size_n, size_k, group_size);
    for n in 0..size_n {
        for k in 0..size_k {
            let g = k / group_size;
            let q = (((k * 13 + n * 17) & 0xFF) as i32) - 128;
            let s = f16_to_f32(scales_n_kg[n * num_groups + g]);
            assert_eq!(deq_u8[n * size_k + k], f32_to_f16((q as f32) * s));
        }
    }
}

#[test]
fn test_quantize_f16_n_major_to_u8b128_edge_cases_and_parallel_roundtrip() {
    // 1. All-zero group, signed extrema, and ties-to-even rounding boundaries.
    let size_n = 3usize;
    let size_k = 8usize;
    let group_size = 4usize;
    let sc_exact = 0.25f32; // exact in FP16 (`max_abs = 31.75`, `31.75 / 127 = 0.25`)
    let max_val = 127.0f32 * sc_exact;
    let src_f32: [f32; 24] = [
        // Row 0: group 0 = all zeros; group 1 = signed extrema + zero
        0.0,
        -0.0,
        0.0,
        0.0,
        max_val,
        -max_val,
        0.0,
        -max_val,
        // Row 1: group 0 = positive ties-to-even boundaries (`0.5 -> 0`, `1.5 -> 2`, `2.5 -> 2`)
        max_val,
        0.5 * sc_exact,
        1.5 * sc_exact,
        2.5 * sc_exact,
        // Row 1: group 1 = negative ties-to-even boundaries (`-0.5 -> 0`, `-1.5 -> -2`, `-2.5 -> -2`)
        -max_val,
        -0.5 * sc_exact,
        -1.5 * sc_exact,
        -2.5 * sc_exact,
        // Row 2: subnormal / tiny group + mixed interior values
        1e-4,
        -0.5e-4,
        0.25e-4,
        0.0,
        -1.75,
        0.875,
        -0.125,
        1.25,
    ];
    let src_f16: Vec<u16> = src_f32.iter().map(|&v| f32_to_f16(v)).collect();
    let (packed, scales) = quantize_f16_n_major_to_u8b128(&src_f16, size_n, size_k, group_size);

    // Row 0 group 0: all-zero group emits scale 0 and neutral +128 bytes (`0x8080_8080`).
    assert_eq!(f16_to_f32(scales[0]), 0.0);
    assert_eq!(packed[0], 0x8080_8080);
    // Row 0 group 1: `+max_val -> 255`, `-max_val -> 1`, `0.0 -> 128`.
    assert_eq!(f16_to_f32(scales[1]), sc_exact);
    assert_eq!(packed[1].to_le_bytes(), [255, 1, 128, 1]);
    // Row 1 ties-to-even: `[+127, 0, +2, +2] + 128` and `[-127, 0, -2, -2] + 128`.
    assert_eq!(packed[2].to_le_bytes(), [255, 128, 130, 130]);
    assert_eq!(packed[3].to_le_bytes(), [1, 128, 126, 126]);

    let deq = dequant_u8b128_n_major_to_f16(&packed, &scales, size_n, size_k, group_size);
    for &bits in deq.iter().take(4) {
        assert_eq!(f16_to_f32(bits), 0.0);
    }
    assert_eq!(f16_to_f32(deq[4]), max_val);
    assert_eq!(f16_to_f32(deq[5]), -max_val);

    // 2. Grouped (`32`, `128`) and channelwise (`0`) roundtrip accuracy + parallel equivalence
    // (`size_n = 2048, size_k = 512 -> 1,048,576` elements crosses the multithreaded threshold).
    let big_n = 2048usize;
    let big_k = 512usize;
    let big_f16: Vec<u16> = (0..big_n * big_k)
        .map(|i| {
            if (i / big_k) == 17 {
                0u16 // exercise an all-zero row inside the parallel path
            } else {
                let s = (((i * 37 + (i / big_k) * 13) % 509) as f32 - 254.0) / 128.0;
                f32_to_f16(s)
            }
        })
        .collect();
    for gs in [32usize, 128, 0] {
        let (par_packed, par_scales) = quantize_f16_n_major_to_u8b128(&big_f16, big_n, big_k, gs);
        // Compare selected slices against the single-threaded (<16 rows) path for bit-exact parity.
        for row_off in [0usize, 16, 1020, 2040] {
            let sub = &big_f16[row_off * big_k..(row_off + 8) * big_k];
            let (seq_p, seq_s) = quantize_f16_n_major_to_u8b128(sub, 8, big_k, gs);
            let wp = big_k / 4;
            let gp = big_k.checked_div(gs).unwrap_or(1);
            assert_eq!(&par_packed[row_off * wp..(row_off + 8) * wp], &seq_p[..]);
            assert_eq!(&par_scales[row_off * gp..(row_off + 8) * gp], &seq_s[..]);
        }
        let eff_gs = if gs == 0 { big_k } else { gs };
        let deq_big = dequant_u8b128_n_major_to_f16(&par_packed, &par_scales, big_n, big_k, eff_gs);
        for (idx, (&orig_bits, &got_bits)) in big_f16.iter().zip(deq_big.iter()).enumerate() {
            let orig = f16_to_f32(orig_bits);
            let got = f16_to_f32(got_bits);
            let g_idx = (idx / big_k) * (big_k / eff_gs) + (idx % big_k) / eff_gs;
            let sc = f16_to_f32(par_scales[g_idx]);
            assert!(
                (orig - got).abs() <= 0.52 * sc + 2e-3,
                "gs={gs} idx={idx}: orig={orig}, got={got}, scale={sc}"
            );
        }
    }
}

#[test]
fn standalone_dflash_window_policy_preserves_backbone_validation() {
    let tmp = std::env::temp_dir().join(format!("warp34_drafter_config_{}", std::process::id()));
    std::fs::create_dir_all(&tmp).unwrap();
    let mut config = serde_json::json!({
        "architectures": ["DFlash2DraftModel"],
        "hidden_size": 2560,
        "intermediate_size": 6912,
        "num_attention_heads": 20,
        "num_key_value_heads": 4,
        "num_hidden_layers": 28,
        "vocab_size": 152064,
        "sliding_window": 2048
    });
    let write_config = |value: &serde_json::Value| {
        std::fs::write(tmp.join("config.json"), serde_json::to_vec(value).unwrap()).unwrap();
    };
    write_config(&config);
    assert!(
        ModelConfig::from_dir(&tmp)
            .unwrap_err()
            .to_string()
            .contains("sliding_window"),
        "a declared drafter architecture must not bypass target-model validation"
    );
    ModelConfig::from_drafter_json(&config).expect("explicit drafter parsing supports windows");
    assert!(
        ModelConfig::from_json(&config).is_err(),
        "target parse remains strict"
    );

    config["hidden_act"] = serde_json::json!("gelu");
    write_config(&config);
    assert!(
        ModelConfig::from_drafter_json(&config)
            .unwrap_err()
            .to_string()
            .contains("hidden_act")
    );
    config["hidden_act"] = serde_json::json!("silu");
    config["architectures"] = serde_json::json!(["Qwen3_5ForConditionalGeneration"]);
    write_config(&config);
    assert!(
        ModelConfig::from_dir(&tmp)
            .unwrap_err()
            .to_string()
            .contains("sliding_window")
    );
    std::fs::remove_dir_all(tmp).unwrap();
}

#[test]
fn test_model_config_rejects_unsupported_rope_scaling_and_biases() {
    let base_json = serde_json::json!({
        "hidden_size": 2560,
        "intermediate_size": 6912,
        "num_attention_heads": 20,
        "num_key_value_heads": 4,
        "num_hidden_layers": 28,
        "vocab_size": 152064
    });

    // Valid base parses cleanly
    ModelConfig::from_json(&base_json).unwrap();

    // rope_scaling: default is allowed
    let mut ok_rope = base_json.clone();
    ok_rope["rope_scaling"] = serde_json::json!({ "type": "default" });
    ModelConfig::from_json(&ok_rope).unwrap();

    // rope_scaling: yarn is supported and populates YaRN parameters
    let mut yarn_rope = base_json.clone();
    yarn_rope["rope_scaling"] = serde_json::json!({ "type": "yarn", "factor": 4.0 });
    let yarn_cfg = ModelConfig::from_json(&yarn_rope).unwrap();
    assert!((yarn_cfg.yarn_factor - 4.0).abs() < 1e-6);
    assert!(yarn_cfg.yarn_mscale > 1.0);

    // rope_scaling: dynamic fails fast
    let mut bad_rope = base_json.clone();
    bad_rope["rope_scaling"] = serde_json::json!({ "type": "dynamic" });
    let err = ModelConfig::from_json(&bad_rope).unwrap_err();
    assert!(
        err.to_string()
            .contains("unsupported rope_scaling type='dynamic'")
    );

    // attention_bias=true fails fast
    let mut bad_bias = base_json.clone();
    bad_bias["attention_bias"] = serde_json::json!(true);
    let err = ModelConfig::from_json(&bad_bias).unwrap_err();
    assert!(err.to_string().contains("unsupported attention_bias=true"));

    // linear_key_head_dim != 128 fails fast
    let mut bad_gdn = base_json.clone();
    bad_gdn["linear_key_head_dim"] = serde_json::json!(64);
    let err = ModelConfig::from_json(&bad_gdn).unwrap_err();
    assert!(
        err.to_string()
            .contains("unsupported linear_key_head_dim=64")
    );

    // hidden_act != silu fails fast
    let mut bad_act = base_json.clone();
    bad_act["hidden_act"] = serde_json::json!("gelu");
    let err = ModelConfig::from_json(&bad_act).unwrap_err();
    assert!(err.to_string().contains("unsupported hidden_act='gelu'"));

    // sliding_window > 0 fails fast on backbones
    let mut bad_swa = base_json.clone();
    bad_swa["sliding_window"] = serde_json::json!(4096);
    let err = ModelConfig::from_json(&bad_swa).unwrap_err();
    assert!(err.to_string().contains("unsupported sliding_window"));

    // DFlash2 drafter bodies legitimately use sliding-window attention:
    // the drafter parse path must accept them (regression: the blanket
    // backbone check broke `incoai/Qwen3.8-27B-DFlash2` loading).
    let mut drafter_swa = bad_swa.clone();
    drafter_swa["use_sliding_window"] = serde_json::json!(true);
    assert!(ModelConfig::from_drafter_json(&drafter_swa).is_ok());
}

#[test]
fn test_awq_key_aliases_and_auto_round_extra_config_validation() {
    let base = serde_json::json!({
        "hidden_size": 2560,
        "intermediate_size": 6912,
        "num_attention_heads": 20,
        "num_key_value_heads": 4,
        "num_hidden_layers": 28,
        "vocab_size": 152064
    });

    let mut awq_alias = base.clone();
    awq_alias["quantization_config"] = serde_json::json!({
        "quant_method": "awq",
        "w_bit": 4,
        "q_group_size": 64,
        "zero_point": false,
        "version": "gemm"
    });
    let cfg = ModelConfig::from_json(&awq_alias).unwrap();
    assert_eq!(
        cfg.quant,
        QuantScheme::Awq {
            bits: 4,
            group_size: 64,
            zero_point: false,
        }
    );

    let mut awq_bad_bits = base.clone();
    awq_bad_bits["quantization_config"] = serde_json::json!({
        "quant_method": "awq",
        "w_bit": 8,
        "q_group_size": 128,
        "zero_point": true
    });
    assert!(ModelConfig::from_json(&awq_bad_bits).is_err());

    let mut ar_backend = base.clone();
    ar_backend["quantization_config"] = serde_json::json!({
        "quant_method": "auto-round",
        "bits": 4,
        "group_size": 64,
        "sym": false,
        "backend": "awq:marlin",
        "extra_config": {
            "lm_head": { "bits": 16, "data_type": "fp", "group_size": 0 },
            "model.layers.0.mlp.gate": { "bits": 32, "data_type": "float" }
        }
    });
    let cfg = ModelConfig::from_json(&ar_backend).unwrap();
    assert_eq!(
        cfg.quant,
        QuantScheme::AutoRound {
            bits: 4,
            group_size: 64,
            sym: false,
            awq_packing: true,
        }
    );

    for bad_ec in [
        serde_json::json!({ "model.layers.0.self_attn.q_proj": { "bits": 4, "group_size": 16 } }),
        serde_json::json!({ "model.layers.0.self_attn.q_proj": { "bits": 4, "sym": false } }),
        serde_json::json!({ "model.layers.0.self_attn.q_proj": { "bits": 4, "data_type": "fp8" } }),
        serde_json::json!({ "model.layers.0.self_attn.q_proj": { "bits": 4, "act_bits": 8 } }),
    ] {
        let mut ar_bad = base.clone();
        ar_bad["quantization_config"] = serde_json::json!({
            "quant_method": "auto-round",
            "bits": 4,
            "group_size": 128,
            "sym": true,
            "packing_format": "auto_round:auto_gptq",
            "extra_config": bad_ec
        });
        assert!(
            ModelConfig::from_json(&ar_bad).is_err(),
            "expected error for {bad_ec}"
        );
    }
}

#[test]
fn test_marlin_permute_scales_k_equals_group_size_128_uses_grouped_transpose() {
    let size_k = 128usize;
    let size_n = 64usize;
    let scales: Vec<u16> = (0..size_n as u16).collect();
    let grouped = marlin_permute_scales_k_by_n(&scales, size_k, size_n, 128);
    let channelwise = marlin_permute_scales_k_by_n(&scales, size_k, size_n, 0);
    // For 8x8 transpose (`scale_perm`), index 1 is `0 + 8 * 1 = 8`.
    // For `scale_perm_single`, index 1 is `1`.
    assert_eq!(grouped[1], 8);
    assert_eq!(channelwise[1], 1);
}

#[test]
fn test_qwen4_exp_flash_next_config_and_validation() {
    let qfn_json: Json = serde_json::from_str(
            r#"{
            "architectures": ["Qwen4ExpForConditionalGeneration"],
            "model_type": "qwen4_exp",
            "image_token_id": 248056,
            "vision_start_token_id": 248053,
            "vision_end_token_id": 248054,
            "quantization_config": {
                "bits": 4,
                "group_size": 128,
                "packing_format": "auto_round:auto_gptq",
                "quant_method": "auto-round",
                "sym": true,
                "extra_config": {
                    "lm_head": { "bits": 16, "data_type": "fp" },
                    "model.language_model.layers.0.linear_attn.in_proj_qkv": { "bits": 16, "data_type": "fp" }
                }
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
    let cfg = ModelConfig::from_json(&qfn_json).unwrap();
    assert!(cfg.is_qwen4_exp());
    assert!(cfg.uses_hyper_connection());
    assert_eq!(cfg.hc_count, 4);
    assert_eq!(cfg.hc_lowrank, 320);
    assert_eq!(cfg.hyper_hidden_size(), 10240);
    assert!(cfg.uses_qsa());
    assert_eq!(cfg.indexer_n_heads, 4);
    assert_eq!(cfg.indexer_kv_heads, 1);
    assert_eq!(cfg.indexer_head_dim, 128);
    assert_eq!(cfg.indexer_budget, 2048);
    assert_eq!(cfg.indexer_compress_ratio, 4);
    assert_eq!(cfg.qsa_output_width(), 2051);
    assert_eq!(cfg.ple_layer_indices(), vec![1]);
    assert_eq!(cfg.num_ple_layers(), 1);
    assert_eq!(cfg.ple_dense_layer_index(0), None);
    assert_eq!(cfg.ple_dense_layer_index(1), Some(0));
    assert_eq!(cfg.ple_conv_state_len(), 9);
    assert_eq!(cfg.num_full_attention_layers(), 12);
    assert_eq!(cfg.num_linear_attention_layers(), 36);
    assert_eq!(cfg.num_experts, 512);
    assert_eq!(cfg.num_experts_per_tok, 10);
    assert!(!cfg.mtp_use_dedicated_embeddings);

    // Fail-fast on out-of-range ple_layer_ids or bad QSA indexer geometry
    let mut bad_ple = qfn_json.clone();
    bad_ple["text_config"]["ple_layer_ids"] = serde_json::json!([0]);
    assert!(ModelConfig::from_json(&bad_ple).is_err());

    let mut bad_qsa = qfn_json.clone();
    bad_qsa["text_config"]["indexer_compress_ratio"] = serde_json::json!(3);
    assert!(ModelConfig::from_json(&bad_qsa).is_err());

    verify_qwen4_exp_hgptq_config(&qfn_json);
}

/// Qwen4 MoE (`qwen4_moe`) is a pass-through of the `qwen4_exp` architecture:
/// the config normalizes to the same family while preserving native expert and PLE storage. Field
/// values mirror the real `Qwen/Qwen4-35B-A3B` `config.json` (text_config).
#[test]
fn test_qwen4_moe_config_normalizes_to_qwen4_exp() {
    let q4_json: Json =
        serde_json::from_str(include_str!("../../tests/fixtures/qwen4/config.json")).unwrap();
    let cfg = ModelConfig::from_json(&q4_json).unwrap();
    // `model_type` records the text-body type (as for Flash-Next); both root
    // `qwen4_moe` and body `qwen4_moe_text` normalize into the qwen4_exp family.
    assert_eq!(cfg.model_type, "qwen4_exp_text");
    assert!(cfg.is_qwen4_exp());
    assert!(cfg.uses_hyper_connection());
    assert!(cfg.uses_qsa());
    assert!(cfg.uses_ple());
    // The official BF16 checkpoint has fused floating-point experts, not U4 packs.
    assert!(!cfg.uses_tiered_moe());
    assert!(cfg.moe_expert_pack_layout().is_none());
    assert!(
        cfg.is_host_f16_expert_tensor("model.language_model.layers.0.mlp.experts.gate_up_proj")
    );
    assert!(cfg.is_host_f16_expert_tensor("mtp.layers.0.mlp.experts.down_proj.weight"));
    assert!(!cfg.is_host_f16_expert_tensor("model.layers.0.mlp.experts.0.gate_proj.weight"));
    assert_eq!((cfg.num_experts, cfg.num_experts_per_tok), (256, 8));
    assert_eq!(cfg.moe_intermediate_size, 512);
    assert_eq!((cfg.hc_count, cfg.hc_lowrank), (4, 256));
    assert_eq!((cfg.indexer_n_heads, cfg.indexer_head_dim), (4, 128));
    assert_eq!(cfg.num_full_attention_layers(), 10);
    assert_eq!(cfg.num_linear_attention_layers(), 30);
    assert_eq!(cfg.ple_layer_indices(), vec![1]);
    assert_eq!(cfg.num_hidden_layers, 40);

    // The QSA kernels are compiled for a 128-wide indexer; a checkpoint that
    // widens it must fail fast with a clear error, never silently mis-index.
    let mut wide = q4_json.clone();
    wide["text_config"]["indexer_head_dim"] = serde_json::json!(256);
    let err = ModelConfig::from_json(&wide).unwrap_err().to_string();
    assert!(err.contains("unsupported QSA indexer geometry"), "{err}");
}

/// Dense Qwen4 (`qwen4`) is Qwen4Exp minus MoE and PLE: `num_experts == 0` and
/// no `ple_layer_ids` must resolve to a dense SwiGLU FFN spine with PLE off.
#[test]
fn test_dense_qwen4_config_normalizes_without_moe_or_ple() {
    let q4_json: Json = serde_json::from_str(
        r#"{
        "architectures": ["Qwen4ForCausalLM"],
        "model_type": "qwen4",
        "hidden_size": 2048,
        "intermediate_size": 5632,
        "num_hidden_layers": 40,
        "num_attention_heads": 16,
        "num_key_value_heads": 2,
        "head_dim": 256,
        "vocab_size": 248320,
        "rms_norm_eps": 1e-6,
        "hc_count": 4,
        "hc_lowrank": 320,
        "indexer_n_heads": 16,
        "indexer_kv_heads": 1,
        "indexer_head_dim": 128,
        "indexer_budget": 2048,
        "indexer_compress_ratio": 4,
        "linear_num_key_heads": 16,
        "linear_num_value_heads": 32,
        "linear_key_head_dim": 128,
        "linear_value_head_dim": 128,
        "linear_conv_kernel_dim": 4
    }"#,
    )
    .unwrap();
    let cfg = ModelConfig::from_json(&q4_json).unwrap();
    assert_eq!(cfg.model_type, "qwen4_exp");
    assert!(cfg.is_qwen4_exp());
    assert_eq!(cfg.num_experts, 0);
    assert!(!cfg.uses_tiered_moe());
    assert!(!cfg.uses_ple());
    assert!(cfg.ple_layer_indices().is_empty());
    assert!(cfg.uses_hyper_connection());
    assert!(cfg.uses_qsa());
    assert_eq!(cfg.indexer_n_heads, 16);
    assert_eq!(cfg.num_hidden_layers, 40);

    // A nested text body (vision-capable checkpoint) normalizes identically.
    let nested = serde_json::json!({
        "architectures": ["Qwen4ForConditionalGeneration"],
        "model_type": "qwen4",
        "text_config": q4_json
    });
    let cfg2 = ModelConfig::from_json(&nested).unwrap();
    assert!(cfg2.is_qwen4_exp());
    assert_eq!(cfg2.num_experts, 0);
}

fn verify_qwen4_exp_hgptq_config(qfn_json: &Json) {
    // Verify Qwen3.8-Flash-Next (qwen4_exp) W4A16-HGPTQ compressed-tensors config with
    // H_64 + g64 on attention/GDN and g32 on routed MoE experts resolves tiered MoE layout.
    let mut qfn_hgptq = qfn_json.clone();
    qfn_hgptq["quantization_config"] = serde_json::json!({
        "quant_method": "compressed-tensors",
        "format": "pack-quantized",
        "ignore": [
            "lm_head",
            "re:.*mlp\\.gate$",
            "re:.*mlp\\.shared_expert_gate$",
            "re:.*indexer\\..*",
            "re:.*hyper_connection.*"
        ],
        "config_groups": {
            "group_0": {
                "targets": ["re:.*self_attn\\..*", "re:.*linear_attn\\.in_proj_qkv$", "re:.*linear_attn\\.in_proj_z$", "re:.*linear_attn\\.out_proj$"],
                "weights": { "num_bits": 4, "type": "int", "symmetric": true, "strategy": "group", "group_size": 64, "dynamic": false }
            },
            "group_1": {
                "targets": ["re:.*mlp\\.experts\\..*", "re:.*mlp\\.shared_expert\\..*"],
                "weights": { "num_bits": 4, "type": "int", "symmetric": true, "strategy": "group", "group_size": 32, "dynamic": false }
            }
        },
        "transform_config": {
            "config_groups": {
                "h64": {
                    "type": "hadamard",
                    "head_dim": 64,
                    "randomize": false,
                    "apply": [
                        {
                            "location": "input",
                            "inverse": false,
                            "targets": ["re:.*self_attn\\..*", "re:.*linear_attn\\.in_proj_qkv$", "re:.*linear_attn\\.in_proj_z$", "re:.*linear_attn\\.out_proj$"],
                            "ignore": []
                        },
                        {
                            "location": "weight_input",
                            "inverse": true,
                            "targets": ["re:.*self_attn\\..*", "re:.*linear_attn\\.in_proj_qkv$", "re:.*linear_attn\\.in_proj_z$", "re:.*linear_attn\\.out_proj$"],
                            "ignore": []
                        }
                    ]
                }
            }
        }
    });
    let cfg_hgptq = ModelConfig::from_json(&qfn_hgptq).unwrap();
    assert_eq!(
        cfg_hgptq
            .routed_expert_quant_scheme()
            .symmetric_gptq_u4_group_size(),
        Some(32)
    );
    assert_eq!(cfg_hgptq.moe_expert_pack_layout().unwrap().group_size, 32);
    assert!(cfg_hgptq.uses_tiered_moe());
    assert_eq!(
        cfg_hgptq
            .quant
            .input_hadamard("model.language_model.layers.0.linear_attn.in_proj_qkv")
            .unwrap(),
        Some(64)
    );
    assert_eq!(
        cfg_hgptq
            .quant
            .input_hadamard("model.language_model.layers.0.mlp.experts.0.gate_proj")
            .unwrap(),
        None
    );
}

#[test]
fn test_safetensors_archive_rejects_truncated_and_out_of_bounds_headers() {
    use std::io::Write;
    let tmp = std::env::temp_dir().join(format!("warp34_bad_st_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).unwrap();

    // 1. Truncated file (< 8 bytes)
    let p_short = tmp.join("model.safetensors");
    std::fs::write(&p_short, [1u8, 2, 3]).unwrap();
    assert!(SafetensorsArchive::open(&tmp).is_err());

    // 2. Header length exceeds file length
    let mut f = std::fs::File::create(&p_short).unwrap();
    f.write_all(&1024u64.to_le_bytes()).unwrap();
    f.write_all(b"{}").unwrap();
    drop(f);
    assert!(SafetensorsArchive::open(&tmp).is_err());

    // 3. Tensor data_offsets out of bounds of data section
    let hdr = br#"{"w":{"dtype":"F16","shape":[4,4],"data_offsets":[0,32]}}"#;
    let mut f = std::fs::File::create(&p_short).unwrap();
    f.write_all(&(hdr.len() as u64).to_le_bytes()).unwrap();
    f.write_all(hdr).unwrap();
    f.write_all(&[0u8; 16]).unwrap(); // only 16 bytes instead of 32
    drop(f);
    assert!(SafetensorsArchive::open(&tmp).is_err());

    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn test_resolve_name_language_model_prefix_and_decision_config_midloop_validation() {
    let tmp = std::env::temp_dir().join(format!("warp34_lm_prefix_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).unwrap();

    let hdr = br#"{"language_model.layers.0.input_layernorm.weight":{"dtype":"F16","shape":[4],"data_offsets":[0,8]}}"#;
    let mut bytes = (hdr.len() as u64).to_le_bytes().to_vec();
    bytes.extend_from_slice(hdr);
    bytes.extend_from_slice(&[0u8; 8]);
    std::fs::write(tmp.join("model.safetensors"), &bytes).unwrap();

    let archive = SafetensorsArchive::open(&tmp).unwrap();
    assert_eq!(
        archive.resolve_name("model.layers.0.input_layernorm.weight"),
        Some("language_model.layers.0.input_layernorm.weight".to_string())
    );

    // Valid decision_config.json with midloop, noncausal_full_attention, prefix_bidir
    std::fs::write(
        tmp.join("config.json"),
        serde_json::to_vec(&serde_json::json!({
            "architectures": ["Qwen3_5ForConditionalGeneration"],
            "hidden_size": 1024,
            "num_hidden_layers": 24,
            "vocab_size": 248320
        }))
        .unwrap(),
    )
    .unwrap();
    std::fs::write(
        tmp.join("decision_config.json"),
        serde_json::to_vec(&serde_json::json!({
            "noncausal_full_attention": true,
            "prefix_bidir": true,
            "midloop": [[8, 13, 3], [16, 21, 2]]
        }))
        .unwrap(),
    )
    .unwrap();
    let cfg = ModelConfig::from_dir(&tmp).unwrap();
    assert!(cfg.noncausal_full_attention);
    assert!(cfg.prefix_bidir);
    assert_eq!(cfg.midloop, vec![(8, 13, 3), (16, 21, 2)]);

    // Overlapping or out-of-range midloop rejected
    std::fs::write(
        tmp.join("decision_config.json"),
        r#"{"midloop": [[8, 15, 2], [12, 18, 2]]}"#,
    )
    .unwrap();
    assert!(ModelConfig::from_dir(&tmp).is_err());

    std::fs::write(
        tmp.join("decision_config.json"),
        r#"{"midloop": [[8, 24, 2]]}"#,
    )
    .unwrap();
    assert!(ModelConfig::from_dir(&tmp).is_err());

    // PPLX v1.2 format_version=2 and joint_config.json rejected in ModelConfig::from_dir
    std::fs::write(
        tmp.join("decision_config.json"),
        r#"{"format_version": 2, "format_id": "joint-question-inline-readout-v1"}"#,
    )
    .unwrap();
    assert!(ModelConfig::from_dir(&tmp).is_err());
    std::fs::remove_file(tmp.join("decision_config.json")).unwrap();

    std::fs::write(tmp.join("joint_config.json"), "{}").unwrap();
    assert!(ModelConfig::from_dir(&tmp).is_err());

    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn test_indexed_parallel_open_ple_detection_and_subslice_reads() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path();

    // Shard A: BF16 [4, 2] + I32 [4, 2]
    let bf16_vals: [f32; 8] = [0.5, -1.0, 2.25, 4.0, -0.125, 8.5, 16.0, -3.5];
    let mut shard_a_data = Vec::new();
    for &v in &bf16_vals {
        shard_a_data.extend_from_slice(&f32_to_bf16(v).to_le_bytes());
    }
    let u32_vals: [u32; 8] = [10, 20, 30, 40, 50, 60, 70, 80];
    for &w in &u32_vals {
        shard_a_data.extend_from_slice(&w.to_le_bytes());
    }
    let hdr_a = serde_json::json!({
        "model.layers.0.bf16": {"dtype": "BF16", "shape": [4, 2], "data_offsets": [0, 16]},
        "model.layers.0.packed": {"dtype": "I32", "shape": [4, 2], "data_offsets": [16, 48]},
    })
    .to_string();
    let mut bytes_a = (hdr_a.len() as u64).to_le_bytes().to_vec();
    bytes_a.extend_from_slice(hdr_a.as_bytes());
    bytes_a.extend_from_slice(&shard_a_data);
    std::fs::write(dir.join("model-00001-of-00002.safetensors"), &bytes_a).unwrap();

    // Shard B: F32 [2, 2] + PLE ngram shard marker
    let f32_vals: [f32; 4] = [1.5, -2.5, 3.5, -4.5];
    let mut shard_b_data = Vec::new();
    for &v in &f32_vals {
        shard_b_data.extend_from_slice(&v.to_le_bytes());
    }
    shard_b_data.extend_from_slice(&[0u8; 8]);
    let hdr_b = serde_json::json!({
        "model.layers.1.f32": {"dtype": "F32", "shape": [2, 2], "data_offsets": [0, 16]},
        "model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight": {"dtype": "U8", "shape": [8], "data_offsets": [16, 24]},
    })
    .to_string();
    let mut bytes_b = (hdr_b.len() as u64).to_le_bytes().to_vec();
    bytes_b.extend_from_slice(hdr_b.as_bytes());
    bytes_b.extend_from_slice(&shard_b_data);
    std::fs::write(dir.join("model-00002-of-00002.safetensors"), &bytes_b).unwrap();

    std::fs::write(
        dir.join("model.safetensors.index.json"),
        serde_json::to_vec(&serde_json::json!({
            "weight_map": {
                "model.layers.0.bf16": "model-00001-of-00002.safetensors",
                "model.layers.0.packed": "model-00001-of-00002.safetensors",
                "model.layers.1.f32": "model-00002-of-00002.safetensors",
                "model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight": "model-00002-of-00002.safetensors"
            }
        }))
        .unwrap(),
    )
    .unwrap();

    let archive = SafetensorsArchive::open(dir).unwrap();
    assert!(
        !archive
            .ple_shards
            .contains("model-00001-of-00002.safetensors")
    );
    assert!(
        archive
            .ple_shards
            .contains("model-00002-of-00002.safetensors")
    );
    archive.drop_page_cache();

    let full_bf16 = archive.read_f16_bits("model.layers.0.bf16").unwrap();
    let mid_bf16 = archive
        .read_f16_bits_subslice("model.layers.0.bf16", 2, 4)
        .unwrap();
    assert_eq!(&full_bf16[2..6], mid_bf16.as_slice());
    assert!(
        archive
            .read_f16_bits_subslice("model.layers.0.bf16", 6, 3)
            .is_err()
    );

    let mid_u32 = archive
        .read_u32_subslice("model.layers.0.packed", 4, 4)
        .unwrap();
    assert_eq!(mid_u32, vec![50, 60, 70, 80]);
    assert!(
        archive
            .read_u32_subslice("model.layers.0.packed", 7, 2)
            .is_err()
    );

    let row1_f32 = archive
        .read_f16_bits_subslice("model.layers.1.f32", 2, 2)
        .unwrap();
    assert_eq!(row1_f32, vec![f32_to_f16(3.5), f32_to_f16(-4.5)]);
}

#[test]
fn compressed_tensors_hgptq_code_offset_half_and_h128_h512_rules() {
    let q = cfg_with_quant(serde_json::json!({
        "quant_method": "compressed-tensors",
        "format": "pack-quantized",
        "config_groups": {
            "w4_g64_sym": {
                "targets": [
                    "re:.*mlp\\.gate_proj$",
                    "re:.*visual\\.blocks\\.\\d+\\.mlp\\.linear_fc1$"
                ],
                "weights": {
                    "num_bits": 4,
                    "type": "int",
                    "symmetric": true,
                    "strategy": "group",
                    "group_size": 64,
                    "dynamic": false
                }
            },
            "w2_g128_sym": {
                "targets": ["re:.*mlp\\.down_proj$"],
                "weights": {
                    "num_bits": 2,
                    "type": "int",
                    "symmetric": true,
                    "strategy": "group",
                    "group_size": 128,
                    "dynamic": false,
                    "observer_kwargs": { "code_offset": 0.5 }
                }
            }
        },
        "transform_config": {
            "config_groups": {
                "v": {
                    "type": "hadamard",
                    "head_dim": 512,
                    "randomize": false,
                    "apply": [
                        { "location": "input", "inverse": false, "targets": ["re:.*mlp\\.(gate|down)_proj$"] },
                        { "location": "weight_input", "inverse": true, "targets": ["re:.*mlp\\.(gate|down)_proj$"] }
                    ]
                },
                "v_vision": {
                    "type": "hadamard",
                    "head_dim": 128,
                    "randomize": false,
                    "apply": [
                        { "location": "input", "inverse": false, "targets": ["re:.*visual\\.blocks\\.\\d+\\.mlp\\.linear_fc1$"] },
                        { "location": "weight_input", "inverse": true, "targets": ["re:.*visual\\.blocks\\.\\d+\\.mlp\\.linear_fc1$"] }
                    ]
                }
            }
        },
        "ignore": ["lm_head"]
    }))
    .unwrap();

    let gate = q
        .for_linear("model.language_model.layers.0.mlp.gate_proj")
        .unwrap();
    assert_eq!(gate.bits(), 4);
    assert_eq!(gate.raw_group_size(), 64);
    assert!(!gate.u2_code_offset_half());
    assert_eq!(
        q.input_hadamard("model.language_model.layers.0.mlp.gate_proj")
            .unwrap(),
        Some(512)
    );

    let down = q
        .for_linear("model.language_model.layers.0.mlp.down_proj")
        .unwrap();
    assert_eq!(down.bits(), 2);
    assert_eq!(down.raw_group_size(), 128);
    assert!(down.u2_code_offset_half());
    assert_eq!(
        q.input_hadamard("model.language_model.layers.0.mlp.down_proj")
            .unwrap(),
        Some(512)
    );
    assert_eq!(
        q.input_hadamard("model.visual.blocks.0.mlp.linear_fc1")
            .unwrap(),
        Some(128)
    );

    // Reject code_offset=0.5 on 4-bit weights.
    let bad_w4 = cfg_with_quant(serde_json::json!({
        "quant_method": "compressed-tensors",
        "format": "pack-quantized",
        "config_groups": {
            "g0": {
                "targets": ["Linear"],
                "weights": {
                    "num_bits": 4,
                    "type": "int",
                    "symmetric": true,
                    "strategy": "group",
                    "group_size": 128,
                    "dynamic": false,
                    "observer_kwargs": { "code_offset": 0.5 }
                }
            }
        }
    }));
    assert!(bad_w4.is_err());

    // Reject unknown code_offset values.
    let bad_val = cfg_with_quant(serde_json::json!({
        "quant_method": "compressed-tensors",
        "format": "pack-quantized",
        "config_groups": {
            "g0": {
                "targets": ["Linear"],
                "weights": {
                    "num_bits": 2,
                    "type": "int",
                    "symmetric": true,
                    "strategy": "group",
                    "group_size": 128,
                    "dynamic": false,
                    "observer_kwargs": { "code_offset": 0.25 }
                }
            }
        }
    }));
    assert!(bad_val.is_err());
}

#[test]
fn compressed_tensors_bonsai_h4096_signs_and_embed_w2_rules() {
    let signs: Vec<i8> = (0..4096).map(|i| if i % 2 == 0 { 1 } else { -1 }).collect();
    let q = cfg_with_quant(serde_json::json!({
        "quant_method": "compressed-tensors",
        "format": "pack-quantized",
        "config_groups": {
            "w2_ternary": {
                "targets": [
                    "re:.*(?<!mtp\\.)layers\\.\\d+\\.(self_attn|linear_attn|mlp)\\.(q_proj|o_proj|out_proj|gate_proj)$",
                    "re:(?:^|.*\\.)lm_head$"
                ],
                "weights": {
                    "num_bits": 2,
                    "type": "int",
                    "symmetric": true,
                    "strategy": "group",
                    "group_size": 128,
                    "dynamic": false
                }
            }
        },
        "transform_config": {
            "config_groups": {
                "v": {
                    "type": "hadamard",
                    "head_dim": 4096,
                    "randomize": false,
                    "requires_grad": false,
                    "apply": [
                        { "location": "weight_input", "inverse": true, "targets": [
                            "re:.*(?<!mtp\\.)layers\\.\\d+\\.(self_attn|linear_attn|mlp)\\.(q_proj|gate_proj)$",
                            "re:(?:^|.*\\.)lm_head$"
                        ], "ignore": [] },
                        { "location": "input", "inverse": false, "targets": [
                            "re:.*(?<!mtp\\.)layers\\.\\d+\\.(self_attn|linear_attn|mlp)\\.(q_proj|gate_proj)$",
                            "re:(?:^|.*\\.)lm_head$"
                        ], "ignore": [] }
                    ]
                },
                "v_o_proj": {
                    "type": "hadamard",
                    "head_dim": 4096,
                    "randomize": false,
                    "requires_grad": false,
                    "apply": [
                        { "location": "weight_input", "inverse": true, "targets": [
                            "re:.*(?<!mtp\\.)layers\\.\\d+\\.(self_attn\\.o_proj|linear_attn\\.out_proj)$"
                        ], "ignore": [] },
                        { "location": "input", "inverse": false, "targets": [
                            "re:.*(?<!mtp\\.)layers\\.\\d+\\.(self_attn\\.o_proj|linear_attn\\.out_proj)$"
                        ], "ignore": [] }
                    ]
                }
            }
        },
        "warp_quant_input_signs": {
            "v_o_proj": signs
        },
        "warp_quant_embed_w2": {
            "group_size": 128,
            "hadamard_block_size": 4096,
            "signs": signs
        },
        "warp_quant_lm_head_hadamard": {
            "block_size": 4096,
            "signs": signs
        }
    }))
    .unwrap();

    let (hd_q, signs_q) = q
        .input_hadamard_with_signs("model.language_model.layers.0.self_attn.q_proj")
        .unwrap()
        .unwrap();
    assert_eq!(hd_q, 4096);
    assert!(signs_q.is_none());

    let (hd_lm, signs_lm) = q.input_hadamard_with_signs("lm_head").unwrap().unwrap();
    assert_eq!(hd_lm, 4096);
    assert!(signs_lm.is_none());

    let (hd_o, signs_o) = q
        .input_hadamard_with_signs("model.language_model.layers.3.self_attn.o_proj")
        .unwrap()
        .unwrap();
    assert_eq!(hd_o, 4096);
    assert_eq!(signs_o.as_deref(), Some(signs.as_slice()));

    let (hd_out, signs_out) = q
        .input_hadamard_with_signs("model.language_model.layers.0.linear_attn.out_proj")
        .unwrap()
        .unwrap();
    assert_eq!(hd_out, 4096);
    assert_eq!(signs_out.as_deref(), Some(signs.as_slice()));

    let embed = q.embed_quant().unwrap();
    assert_eq!(embed.group_size, 128);
    assert_eq!(embed.hadamard_block_size, 4096);
    assert_eq!(embed.signs.as_ref(), signs.as_slice());
}

#[test]
fn compressed_tensors_parses_embed_w2_without_linear_transform_groups() {
    let signs: Vec<i8> = (0..1024)
        .map(|i| if (i % 2) == 0 { 1 } else { -1 })
        .collect();
    for transform_config in [
        None,
        Some(serde_json::json!({})),
        Some(serde_json::json!({ "config_groups": {} })),
    ] {
        let mut q = serde_json::json!({
            "quant_method": "compressed-tensors",
            "format": "pack-quantized",
            "ignore": ["lm_head"],
            "config_groups": {
                "group_0": {
                    "targets": ["Linear"],
                    "weights": {
                        "num_bits": 4,
                        "type": "int",
                        "symmetric": true,
                        "strategy": "group",
                        "group_size": 128,
                        "dynamic": false
                    }
                }
            },
            "warp_quant_embed_w2": {
                "group_size": 128,
                "hadamard_block_size": 1024,
                "signs": signs
            }
        });
        if let Some(tc) = transform_config {
            q["transform_config"] = tc;
        }
        let parsed = ModelConfig::parse_quant(Some(&q)).unwrap();
        let embed = parsed
            .embed_quant()
            .expect("warp_quant_embed_w2 must parse even without linear transform groups");
        assert_eq!(embed.group_size, 128);
        assert_eq!(embed.hadamard_block_size, 1024);
        assert_eq!(embed.signs.as_ref(), signs.as_slice());
        assert_eq!(
            parsed
                .input_hadamard("model.layers.0.mlp.down_proj")
                .unwrap(),
            None
        );
    }
}

#[test]
fn test_sensenova_loop_config_parsing_and_execution_plan() {
    let mut layer_types = Vec::with_capacity(32);
    for i in 0..32 {
        layer_types.push(if (i + 1) % 4 == 0 {
            "full_attention"
        } else {
            "linear_attention"
        });
    }
    let tmp = std::env::temp_dir().join(format!("warp34_sensenova_loop_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).unwrap();
    let base_json = |loop_settings: serde_json::Value, mhc: serde_json::Value| {
        serde_json::json!({
            "model_type": "sensenova_loop",
            "text_config": {
                "model_type": "sensenova_loop_text",
                "hidden_size": 4096,
                "intermediate_size": 12288,
                "num_hidden_layers": 32,
                "num_attention_heads": 16,
                "num_key_value_heads": 4,
                "head_dim": 256,
                "vocab_size": 248320,
                "layer_types": layer_types,
                "loop_settings": loop_settings,
                "mhc": mhc
            }
        })
    };
    let valid = base_json(
        serde_json::json!({"start": 4, "end": 28, "eval_count": 2, "counts": [2]}),
        serde_json::json!({
            "start": 4,
            "end": 28,
            "streams": 2,
            "iterations": 20,
            "pre_scale": 1.0,
            "fixed_identity": false
        }),
    );
    std::fs::write(tmp.join("config.json"), serde_json::to_vec(&valid).unwrap()).unwrap();
    let cfg = ModelConfig::from_dir(&tmp).unwrap();
    assert_eq!(cfg.loop_settings.unwrap().eval_count, 2);
    assert_eq!(cfg.mhc.unwrap().streams, 2);
    let plan = cfg.execution_plan();
    assert_eq!(plan.len(), 56);
    assert_eq!(&plan[..4], &[0, 1, 2, 3]);
    assert_eq!(&plan[4..28], &(4..28).collect::<Vec<_>>()[..]);
    assert_eq!(&plan[28..52], &(4..28).collect::<Vec<_>>()[..]);
    assert_eq!(&plan[52..], &[28, 29, 30, 31]);
    assert_eq!(cfg.exec_full_attn_layer_count(), 14);
    assert_eq!(cfg.exec_linear_attn_layer_count(), 42);

    // Invalid mhc.streams = 3 must be rejected.
    let bad_streams = base_json(
        serde_json::json!({"start": 4, "end": 28, "eval_count": 2}),
        serde_json::json!({"start": 4, "end": 28, "streams": 3, "iterations": 20}),
    );
    std::fs::write(
        tmp.join("config.json"),
        serde_json::to_vec(&bad_streams).unwrap(),
    )
    .unwrap();
    assert!(ModelConfig::from_dir(&tmp).is_err());

    // Invalid loop_settings range must be rejected.
    let bad_loop = base_json(
        serde_json::json!({"start": 28, "end": 4, "eval_count": 2}),
        serde_json::json!({"start": 4, "end": 28, "streams": 2, "iterations": 20}),
    );
    std::fs::write(
        tmp.join("config.json"),
        serde_json::to_vec(&bad_loop).unwrap(),
    )
    .unwrap();
    assert!(ModelConfig::from_dir(&tmp).is_err());

    // Excessively large eval_count and mhc.iterations must be rejected.
    let bad_eval = base_json(
        serde_json::json!({"start": 4, "end": 28, "eval_count": 999}),
        serde_json::json!({"start": 4, "end": 28, "streams": 2, "iterations": 20}),
    );
    std::fs::write(
        tmp.join("config.json"),
        serde_json::to_vec(&bad_eval).unwrap(),
    )
    .unwrap();
    assert!(ModelConfig::from_dir(&tmp).is_err());

    let bad_iters = base_json(
        serde_json::json!({"start": 4, "end": 28, "eval_count": 2}),
        serde_json::json!({"start": 4, "end": 28, "streams": 2, "iterations": 9999}),
    );
    std::fs::write(
        tmp.join("config.json"),
        serde_json::to_vec(&bad_iters).unwrap(),
    )
    .unwrap();
    assert!(ModelConfig::from_dir(&tmp).is_err());

    let _ = std::fs::remove_dir_all(&tmp);
}
