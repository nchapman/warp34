use super::*;

fn args(values: &[&str]) -> Vec<String> {
    values.iter().map(|value| (*value).to_string()).collect()
}

fn parse(values: &[&str]) -> CudaCliOptions {
    parse_cuda_options(&args(values)).unwrap().unwrap()
}

#[test]
fn serve_no_webui_is_accepted() {
    let result = parse_cuda_options(&args(&["serve", "--no-webui"]));
    assert!(result.is_ok(), "--no-webui rejected: {:?}", result.err());
}

#[test]
fn serve_webui_defaults_scope_and_arity() {
    let defaults = parse(&["serve"]);
    assert!(defaults.serve.options.webui);
    assert_eq!(defaults.host, "127.0.0.1");
    assert!(!defaults.explicit_host);
    assert_eq!(
        resolve_serve_host(&defaults.host, defaults.explicit_host, None),
        "127.0.0.1"
    );
    assert_eq!(
        resolve_serve_host(&defaults.host, defaults.explicit_host, Some("  ")),
        "127.0.0.1"
    );
    assert_eq!(
        resolve_serve_host(&defaults.host, defaults.explicit_host, Some(" 0.0.0.0 ")),
        "0.0.0.0"
    );
    let explicit = parse(&["serve", "--host", "127.0.0.1"]);
    assert!(explicit.explicit_host);
    assert_eq!(
        resolve_serve_host(&explicit.host, explicit.explicit_host, Some("0.0.0.0")),
        "127.0.0.1"
    );
    for argv in [
        vec!["serve", "--no-webui"],
        vec!["serve", "--no-webui", "--port", "9000"],
        vec!["serve", "--no-webui", "model"],
        vec!["serve", "--no-webui", "--no-webui"],
    ] {
        let options = parse(&argv);
        assert!(!options.serve.options.webui);
        assert!(validate_cuda_options(&options, "serve").is_ok());
    }
    assert_eq!(parse(&["serve", "--no-webui", "model"]).model, "model");
    assert_eq!(parse(&["serve", "--no-webui", "--port", "9000"]).port, 9000);
    for value in ["--no-webui=true", "--no-webui=false"] {
        assert!(parse_cuda_options(&args(&["serve", value])).is_err());
    }
    // A boolean flag consumes no value; an extra positional after the model is invalid.
    assert!(parse_cuda_options(&args(&["serve", "model", "--no-webui", "false"])).is_err());
    for sub in [
        "chat",
        "generate",
        "bench",
        "greedy-diff",
        "dump-diff",
        "profile-diff",
    ] {
        let error = validate_cuda_options(&parse(&[sub, "--no-webui"]), sub).unwrap_err();
        assert!(error.contains("require serve"), "{sub}: {error}");
    }
}

#[test]
fn serve_exposure_help_and_notices() {
    for text in [
        "--no-webui",
        "all API operations",
        "including aliases",
        "not only /v1",
        "/metrics, /api/metrics, and /api/metrics/history",
        "minimal health",
        "enabled webui remain unauthenticated",
        "UI only; metrics and API remain available",
    ] {
        assert!(USAGE.contains(text), "missing help: {text}");
    }
    for address in [
        "127.0.0.1:8000",
        "[::1]:8000",
        "0.0.0.0:8000",
        "[::]:8000",
        "192.0.2.1:8000",
    ] {
        let addr: std::net::SocketAddr = address.parse().unwrap();
        for auth in [false, true] {
            for webui in [false, true] {
                let notice = crate::server::serve_exposure_notice(addr, auth, webui);
                assert_eq!(notice.contains("WARNING"), !addr.ip().is_loopback());
                assert!(notice.contains(&format!("http://{addr}")));
                assert!(notice.contains(if auth {
                    "API auth enabled"
                } else {
                    "API auth disabled"
                }));
                assert!(notice.contains(
                    "metrics (/metrics, /api/metrics, and /api/metrics/history) and minimal health are unauthenticated"
                ));
                assert!(notice.contains(if webui {
                    "webui enabled and unauthenticated"
                } else {
                    "webui disabled (API and metrics remain available)"
                }));
            }
        }
    }
}

#[test]
fn serve_defaults_limits_and_alias() {
    let defaults = parse(&["serve"]);
    assert_eq!(defaults.serve.options.max_num_seqs, 16);
    assert!(defaults.serve.options.max_model_len.is_none());
    assert!(defaults.serve.options.api_key.is_none());
    for limit in ["1", "16"] {
        let prepared = prepare_cuda_cli_with_env(
            &args(&[
                "serve",
                "--model",
                "original",
                "--served-model-name",
                " alias ",
                "--max-num-seqs",
                limit,
                "--max-model-len",
                "123",
            ]),
            |model, _, _| {
                assert_eq!(model, "original");
                Ok("/cache/model".into())
            },
            |_| panic!("no ambient environment lookup"),
        )
        .unwrap()
        .unwrap();
        assert_eq!(
            prepared.options.serve.options.max_num_seqs.to_string(),
            limit
        );
        assert_eq!(prepared.options.serve.options.max_model_len, Some(123));
    }
}

#[test]
fn serve_invalid_controls_never_resolve_or_read_environment() {
    for values in [
        vec!["--max-num-seqs", "0"],
        vec!["--max-num-seqs", "17"],
        vec!["--max-num-seqs", "x"],
        vec!["--max-model-len", "0"],
        vec!["--max-model-len", "-1"],
        vec!["--max-model-len", "x"],
        vec!["--served-model-name", "  "],
        vec!["--served-model-name", "a\nb"],
        vec!["--api-key", "secret", "--api-key-env", "KEY"],
    ] {
        let mut argv = args(&["serve"]);
        argv.extend(args(&values));
        assert!(
            prepare_cuda_cli_with_env(
                &argv,
                |_, _, _| panic!("download"),
                |_| panic!("environment")
            )
            .is_err()
        );
    }
    for flag in [
        "--api-key",
        "--api-key-env",
        "--served-model-name",
        "--max-num-seqs",
        "--max-model-len",
    ] {
        assert!(prepare_cuda_cli(&args(&["serve", flag]), |_, _, _| panic!("download")).is_err());
        let value = if flag.starts_with("--max-") {
            "1"
        } else {
            "value"
        };
        for sub in [
            "generate",
            "bench",
            "chat",
            "dump-diff",
            "profile-diff",
            "greedy-diff",
        ] {
            assert!(
                prepare_cuda_cli_with_env(
                    &args(&[sub, flag, value]),
                    |_, _, _| panic!("download"),
                    |_| panic!("environment")
                )
                .is_err()
            );
        }
    }
}

#[test]
fn serve_ignored_flags_are_rejected_before_download() {
    for (flag, value) in [
        ("--batch-size", Some("4")),
        ("--prompt", Some("text")),
        ("-p", Some("text")),
        ("--image", Some("image.png")),
        ("--max-tokens", Some("4")),
        ("-n", Some("4")),
        ("--no-thinking", None),
        ("--prompt-len", Some("4")),
        ("--gen-len", Some("4")),
        ("--stage", Some("decode")),
        ("--golden", Some("file")),
        ("--out", Some("file")),
        ("--max-prompts", Some("4")),
        ("--compare-tp2", None),
        ("--oracle", Some("file")),
        ("--preset", Some("key")),
        ("--warp34", Some("file")),
        ("--rounds", Some("4")),
        ("--verify-lossless", None),
        ("--verify-radix-warm", None),
        ("--live", None),
    ] {
        let mut argv = args(&["serve", flag]);
        argv.extend(value.map(str::to_string));
        let error = prepare_cuda_cli(&argv, |_, _, _| panic!("download for {flag}"))
            .err()
            .unwrap();
        assert!(error.contains(flag), "{error}");
    }
}

#[test]
fn serve_secret_lookup_is_explicit_once_and_after_validation() {
    let mut calls = 0;
    let prepared = prepare_cuda_cli_with_env(
        &args(&["serve", "--api-key-env", "KEY"]),
        |_, _, _| Ok("/cache/model".into()),
        |name| {
            calls += 1;
            assert_eq!(name, "KEY");
            Ok("secret-value".into())
        },
    )
    .unwrap()
    .unwrap();
    assert_eq!(calls, 1);
    assert!(prepared.options.serve.options.api_key.is_some());
    for value in [
        Ok(String::new()),
        Ok("bad\nsecret".into()),
        Err(env::VarError::NotPresent),
        Err(env::VarError::NotUnicode(std::ffi::OsString::from(
            "secret-value",
        ))),
    ] {
        let error = prepare_cuda_cli_with_env(
            &args(&["serve", "--api-key-env", "KEY"]),
            |_, _, _| panic!("download"),
            |_| value.clone(),
        )
        .err()
        .unwrap();
        assert!(!error.contains("secret"));
    }
    for argv in [
        vec!["serve", "--api-key-env", "KEY", "--help"],
        vec!["serve", "--api-key", "secret", "--api-key-env", "KEY", "-h"],
        vec!["serve", "--batch-size", "4", "--help"],
    ] {
        assert!(
            prepare_cuda_cli_with_env(
                &args(&argv),
                |_, _, _| panic!("download"),
                |_| panic!("environment")
            )
            .unwrap()
            .is_none()
        );
    }
    for value in ["", "bad\nsecret"] {
        let error = prepare_cuda_cli(&args(&["serve", "--api-key", value]), |_, _, _| {
            panic!("download")
        })
        .err()
        .unwrap();
        assert!(!error.contains("secret"));
    }
}

#[test]
fn serve_batch_size_rejected_before_download() {
    let result = prepare_cuda_cli(&args(&["serve", "--batch-size", "4"]), |_, _, _| {
        panic!("serve --batch-size must not download")
    });
    assert!(result.err().unwrap().contains("--max-num-seqs"));
}

#[test]
fn hub_options_default_and_parse_independently() {
    let defaults = parse(&["generate"]);
    assert!(defaults.revision.is_none());
    assert!(defaults.draft_revision.is_none());
    assert!(!defaults.offline);
    assert!(defaults.resolved_model.is_empty());

    let options = parse(&[
        "bench",
        "--revision",
        "refs/pr/12",
        "--draft-revision",
        "draft-commit",
        "--offline",
    ]);
    assert_eq!(options.revision.as_deref(), Some("refs/pr/12"));
    assert_eq!(options.draft_revision.as_deref(), Some("draft-commit"));
    assert!(options.offline);
    let target_only = parse(&["generate", "--revision", "target-commit"]);
    assert!(target_only.draft_revision.is_none());

    let aliased = parse(&[
        "serve",
        "--model-path",
        "org/aliased",
        "--tensor-parallel-size",
        "4",
        "--kv-cache-dtype",
        "bf16",
        "--enforce-eager",
    ]);
    assert_eq!(aliased.model, "org/aliased");
    assert_eq!(aliased.tp, 4);
    assert_eq!(aliased.kv_format, "bf16");
    assert!(!aliased.use_cuda_graph);

    let sglang_aliased = parse(&["serve", "--tp-size", "2", "--disable-cuda-graph"]);
    assert_eq!(sglang_aliased.tp, 2);
    assert!(!sglang_aliased.use_cuda_graph);
}

#[test]
fn revision_values_must_be_nonempty_and_not_options() {
    for flag in ["--revision", "--draft-revision"] {
        assert!(parse_cuda_options(&args(&["generate", flag])).is_err());
        for value in ["", "  ", "--offline", "--model", "-h"] {
            let error = parse_cuda_options(&args(&["generate", flag, value]))
                .err()
                .unwrap();
            assert_eq!(error, format!("missing {flag} value"));
        }
    }
}

#[test]
fn invalid_commands_and_options_never_resolve() {
    let cases: &[(&[&str], &str)] = &[
        (&["unknown"], "unknown subcommand"),
        (&["generate", "--unknown"], "unknown argument"),
        (&["generate", "--tp", "0"], "--tp must be 1, 2, or 4"),
        (&["generate", "--tp", "3"], "--tp must be 1, 2, or 4"),
        (&["generate", "--tp", "5"], "--tp must be 1, 2, or 4"),
        (&["greedy-diff"], "--golden"),
        (&["bench", "--batch-size", "0"], "--batch-size"),
        (&["bench", "--prompt-len", "0"], "--prompt-len must be >= 1"),
        (&["bench", "--gen-len", "0"], "--gen-len must be >= 1"),
        (&["generate", "--kv-format", "unknown"], "--kv-format"),
        (
            &["generate", "--revision", "--offline"],
            "missing --revision",
        ),
        (
            &["generate", "--draft-revision", "draft-ref"],
            "--draft-revision requires --draft-model",
        ),
        (
            &[
                "generate",
                "--speculative",
                "mtp",
                "--draft-revision",
                "draft-ref",
                "--draft-model",
                "org/draft",
            ],
            "--draft-model requires --speculative dflash2",
        ),
        (
            &[
                "generate",
                "--speculative",
                "off",
                "--draft-model",
                "org/draft",
            ],
            "--draft-model cannot be combined with --speculative off",
        ),
        (
            &["generate", "--speculative", "dflash2"],
            "requires --draft-model",
        ),
    ];
    for (values, message) in cases {
        let result = prepare_cuda_cli(&args(values), |_, _, _| {
            panic!("invalid arguments must not resolve models: {values:?}")
        });
        assert!(result.err().unwrap().contains(message), "{values:?}");
    }
}

#[test]
fn help_never_resolves() {
    for values in [
        vec![],
        vec!["--help"],
        vec!["-h"],
        vec!["generate", "--help"],
        vec!["greedy-diff", "--tp", "3", "--help"],
    ] {
        let result = prepare_cuda_cli(&args(&values), |_, _, _| {
            panic!("help must not resolve models")
        });
        assert!(result.unwrap().is_none());
    }
}

#[test]
fn engine_commands_resolve_target_but_preserve_model_id() {
    for sub in [
        "generate",
        "bench",
        "greedy-diff",
        "dump-diff",
        "serve",
        "chat",
    ] {
        let mut calls = 0;
        let mut values = args(&[sub, "--model", "org/target", "--tp", "2"]);
        if sub == "greedy-diff" {
            values.extend(args(&["--golden", "golden.json"]));
        }
        let prepared = prepare_cuda_cli(&values, |spec, options, role| {
            calls += 1;
            assert_eq!(spec, "org/target");
            assert!(options.revision.is_none());
            assert!(!options.offline);
            assert!(matches!(role, ModelRole::Target));
            Ok("/cache/target".into())
        })
        .unwrap()
        .unwrap();
        assert_eq!(calls, 1);
        assert_eq!(prepared.options.model, "org/target");
        assert_eq!(prepared.options.resolved_model, "/cache/target");
        assert!(prepared.spec_config.is_none());
    }
}

#[test]
fn draft_resolution_uses_its_own_revision_and_preserves_original_id() {
    for draft_revision in [None, Some("draft-ref")] {
        let mut values = args(&[
            "generate",
            "--model",
            "org/target",
            "--revision",
            "target-ref",
            "--speculative",
            "dflash2",
            "--draft-model",
            "org/draft",
            "--offline",
        ]);
        if let Some(revision) = draft_revision {
            values.extend(args(&["--draft-revision", revision]));
        }
        let mut calls = Vec::new();
        let prepared = prepare_cuda_cli(&values, |spec, options, role| {
            assert!(options.offline);
            let path = match role {
                ModelRole::Target => {
                    assert_eq!(spec, "org/target");
                    assert_eq!(options.revision.as_deref(), Some("target-ref"));
                    "/cache/target"
                }
                ModelRole::Draft => {
                    assert_eq!(spec, "org/draft");
                    assert_eq!(options.revision.as_deref(), draft_revision);
                    "/cache/draft"
                }
                ModelRole::Lora => unreachable!("unexpected Lora role in draft test"),
            };
            calls.push(spec.to_string());
            Ok(path.into())
        })
        .unwrap()
        .unwrap();
        assert_eq!(calls, ["org/target", "org/draft"]);
        assert_eq!(prepared.options.model, "org/target");
        assert_eq!(prepared.options.draft_model.as_deref(), Some("org/draft"));
        assert_eq!(prepared.options.resolved_model, "/cache/target");
        assert_eq!(
            prepared.spec_config.unwrap().draft_model.as_deref(),
            Some("/cache/draft")
        );
    }
}

#[test]
fn profile_comparison_and_live_parent_never_resolve() {
    for extra in [
        vec![],
        vec!["--live"],
        vec!["--warp34", "profile.json"],
        vec!["--warp34", "profile.json", "--live"],
    ] {
        let mut values = args(&[
            "profile-diff",
            "--revision",
            "target-ref",
            "--speculative",
            "dflash2",
            "--draft-model",
            "org/draft",
            "--draft-revision",
            "draft-ref",
            "--offline",
        ]);
        values.extend(args(&extra));
        let prepared = prepare_cuda_cli(&values, |_, _, _| {
            panic!("profile-diff must defer resolution to a nested live bench")
        })
        .unwrap()
        .unwrap();
        assert!(prepared.options.resolved_model.is_empty());
        assert!(prepared.spec_config.is_none());
    }
}

#[test]
fn live_bench_forwards_hub_options_and_original_ids() {
    let options = parse(&[
        "profile-diff",
        "--live",
        "--model",
        "org/target",
        "--revision",
        "target-ref",
        "--speculative",
        "dflash2",
        "--draft-model",
        "org/draft",
        "--draft-revision",
        "draft-ref",
        "--offline",
        "--kv-pages",
        "128",
    ]);
    let forwarded = profile_bench_args(&options, Path::new("/bin/warp34"));
    assert_eq!(&forwarded[..2], &["/bin/warp34", "bench"]);
    let nested = parse_cuda_options(&forwarded[1..]).unwrap().unwrap();
    assert!(validate_cuda_options(&nested, "bench").is_ok());
    assert_eq!(nested.model, "org/target");
    assert_eq!(nested.draft_model.as_deref(), Some("org/draft"));
    assert_eq!(nested.revision.as_deref(), Some("target-ref"));
    assert_eq!(nested.draft_revision.as_deref(), Some("draft-ref"));
    assert!(nested.offline);
    assert_eq!(nested.kv_pages, Some(128));

    let defaults = profile_bench_args(&parse(&["profile-diff", "--live"]), Path::new("warp34"));
    assert!(!defaults.iter().any(|arg| matches!(
        arg.as_str(),
        "--revision" | "--draft-revision" | "--offline"
    )));
}

#[test]
fn resolution_errors_propagate_before_dispatch() {
    let result = prepare_cuda_cli(&args(&["generate"]), |_, _, _| {
        Err(std::io::Error::other("offline cache miss"))
    });
    assert_eq!(result.err().unwrap(), "offline cache miss");
}

#[cfg(unix)]
#[test]
fn non_utf8_resolved_paths_are_rejected() {
    use std::os::unix::ffi::OsStringExt;
    let path = std::ffi::OsString::from_vec(vec![b'/', 0xff]);
    let result = prepare_cuda_cli(&args(&["generate"]), |_, _, _| {
        Ok(std::path::PathBuf::from(path.clone()))
    });
    assert!(result.err().unwrap().contains("not valid UTF-8"));
}

#[test]
fn kv_policy_parsing_variants() {
    for (name, expected) in [
        ("fp16", KvFormatPolicy::Fp16),
        ("bf16", KvFormatPolicy::Bf16),
        ("fp8", KvFormatPolicy::Fp8),
        ("fp8_e4m3", KvFormatPolicy::Fp8),
        ("q8_0", KvFormatPolicy::Q8_0),
        ("tq4", KvFormatPolicy::Tq4),
        ("tq4_all", KvFormatPolicy::Tq4All),
    ] {
        assert_eq!(parse_kv_policy(name).unwrap(), expected);
    }
    assert!(parse_kv_policy("invalid").is_err());
}

#[test]
fn kv_policy_parsing_and_tensor_diff_metrics() {
    let (max_abs, rel_l2, cos) = tensor_diff_metrics(&[1.0, 2.0, 3.0], &[1.0, 2.0, 3.0]);
    assert_eq!(max_abs, 0.0);
    assert!(rel_l2 < 1e-12);
    assert!((cos - 1.0).abs() < 1e-12);

    let (max_abs_z, rel_z, cos_z) = tensor_diff_metrics(&[0.0, 0.0], &[0.0, 0.0]);
    assert_eq!(max_abs_z, 0.0);
    assert_eq!(rel_z, 0.0);
    assert_eq!(cos_z, 1.0);
    let (_, _, cos_one_zero) = tensor_diff_metrics(&[0.0, 0.0], &[1.0, 1.0]);
    assert_eq!(cos_one_zero, 0.0);

    let ref_vals = vec![1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0];
    let mut mm_ok = ref_vals.clone();
    mm_ok[0] = 1.6;
    mm_ok[1] = 2.6;
    mm_ok[4] = 5.05;
    let (_, last_rel, min_cos) =
        evaluate_golden_tensor_diff("final_norm", &[3, 2], &mm_ok, &ref_vals, true).unwrap();
    assert!(last_rel < 0.05);
    assert!(min_cos > 0.99);
    assert!(evaluate_golden_tensor_diff("final_norm", &[3, 2], &mm_ok, &ref_vals, false).is_err());
    assert!(
        evaluate_golden_tensor_diff("layer_0_hidden_after", &[3, 2], &mm_ok, &ref_vals, true)
            .is_err()
    );
    let mut bad_mid_row = ref_vals.clone();
    bad_mid_row[2] = -3.0;
    bad_mid_row[3] = -4.0;
    assert!(
        evaluate_golden_tensor_diff("final_norm", &[3, 2], &bad_mid_row, &ref_vals, true).is_err()
    );
    assert!(evaluate_golden_tensor_diff("final_norm", &[2, 2], &mm_ok, &ref_vals, true).is_err());

    assert!(
        evaluate_moe_or_golden_tensor_diff("final_norm", &[3, 2], &mm_ok, &ref_vals, false, true)
            .is_ok()
    );
    assert!(
        evaluate_moe_or_golden_tensor_diff(
            "last_final_hidden_f16",
            &[3, 2],
            &mm_ok,
            &ref_vals,
            false,
            true,
        )
        .is_ok()
    );
    assert!(
        evaluate_moe_or_golden_tensor_diff(
            "layer_0_hidden_after",
            &[3, 2],
            &mm_ok,
            &ref_vals,
            false,
            true,
        )
        .is_err()
    );
    assert!(
        evaluate_moe_or_golden_tensor_diff(
            "final_norm",
            &[3, 2],
            &bad_mid_row,
            &ref_vals,
            true,
            true,
        )
        .is_err()
    );

    // Even when full_rel_l2 <= 0.05 across a long sequence, a corrupted final row must fail.
    let long_ref = vec![1.0f32; 512 * 2];
    let mut zeroed_last_row = long_ref.clone();
    zeroed_last_row[511 * 2] = 0.0;
    zeroed_last_row[511 * 2 + 1] = 0.0;
    assert!(
        evaluate_moe_or_golden_tensor_diff(
            "final_norm",
            &[512, 2],
            &zeroed_last_row,
            &long_ref,
            true,
            true,
        )
        .is_err()
    );

    // Sublayer deltas return the actual measured last-row relative L2 error without clipping to 0.05.
    let sub_ref = vec![1.0f32, 2.0, 3.0, 4.0];
    let sub_vals = vec![1.0f32, 2.0, 3.6, 4.8]; // last row scaled by 1.2 -> last_rel_l2 = 0.20
    let (_, reported_sub_rel, _) = evaluate_moe_or_golden_tensor_diff(
        "layer_1_mlp_out",
        &[2, 2],
        &sub_vals,
        &sub_ref,
        false,
        true,
    )
    .unwrap();
    assert!((reported_sub_rel - 0.20).abs() < 1e-6);
}

#[cfg(feature = "cuda")]
#[test]
fn compare_tp1_vs_tp2_tensors_enforces_presence_and_shapes() {
    let mut tp1_map = std::collections::HashMap::new();
    tp1_map.insert(
        "final_norm".to_string(),
        (vec![1, 4], vec![1.0f32, 2.0, 3.0, 4.0]),
    );
    tp1_map.insert("logits".to_string(), (vec![1, 8], vec![0.0f32; 8]));
    tp1_map.insert("logits_last".to_string(), (vec![8], vec![0.0f32; 8]));
    let mut tp2_map = std::collections::HashMap::new();
    tp2_map.insert(
        "final_norm".to_string(),
        (vec![1, 4], vec![1.0f32, 2.0, 3.0, 4.0]),
    );
    tp2_map.insert("logits".to_string(), (vec![1, 4], vec![0.0f32; 4]));
    tp2_map.insert("logits_last".to_string(), (vec![4], vec![0.0f32; 4]));
    let summary = compare_tp1_vs_tp2_tensors(&tp1_map, &tp2_map, false, false).unwrap();
    assert_eq!(summary.max_layer_diff, 0.0);

    let mut tp2_missing = tp2_map.clone();
    tp2_missing.remove("final_norm");
    assert!(compare_tp1_vs_tp2_tensors(&tp1_map, &tp2_missing, false, false).is_err());

    let mut tp2_extra = tp2_map.clone();
    tp2_extra.insert(
        "layer_0_hidden_after".to_string(),
        (vec![1, 4], vec![1.0f32; 4]),
    );
    assert!(compare_tp1_vs_tp2_tensors(&tp1_map, &tp2_extra, false, false).is_err());

    let mut tp2_bad_shape = tp2_map;
    tp2_bad_shape.insert(
        "final_norm".to_string(),
        (vec![2, 2], vec![1.0f32, 2.0, 3.0, 4.0]),
    );
    assert!(compare_tp1_vs_tp2_tensors(&tp1_map, &tp2_bad_shape, false, false).is_err());

    // Execution-order comparison reports the earliest failing layer before `final_norm`.
    let mut tp1_ord = std::collections::HashMap::new();
    let mut tp2_ord = std::collections::HashMap::new();
    tp1_ord.insert("layer_2_hidden_after".into(), (vec![2, 2], vec![1.0; 4]));
    tp2_ord.insert("layer_2_hidden_after".into(), (vec![2, 2], vec![2.0; 4]));
    tp1_ord.insert("final_norm".into(), (vec![2, 2], vec![1.0; 4]));
    tp2_ord.insert("final_norm".into(), (vec![2, 2], vec![2.0; 4]));
    let ord_err = compare_tp1_vs_tp2_tensors(&tp1_ord, &tp2_ord, false, true)
        .err()
        .expect("diverging layer_2 and final_norm must fail");
    assert!(
        ord_err.contains("layer_2_hidden_after"),
        "expected earliest layer to be reported first, got: {ord_err}"
    );
}

#[cfg(feature = "cuda")]
#[test]
fn greedy_diff_image_rejects_speculation() {
    let err = prepare_cuda_cli(
        &args(&[
            "greedy-diff",
            "--golden",
            "gold",
            "--image",
            "rgb://64x64/128,128,128",
            "--speculative",
            "mtp",
        ]),
        |_, _, _| panic!("greedy-diff --image --speculative must fail before download"),
    )
    .err()
    .unwrap();
    assert!(err.contains("--image does not support --speculative"));
}

#[cfg(feature = "cuda")]
#[test]
fn serve_state_slot_seqs_promotes_small_max_num_seqs_for_dflash2() {
    let dflash = crate::proposer::SpeculativeConfig {
        kind: crate::proposer::SpeculativeKind::DFlash2,
        draft_model: Some("draft".to_string()),
        mtp_k: 3,
        dflash_block_size: None,
    };
    let mtp = crate::proposer::SpeculativeConfig {
        kind: crate::proposer::SpeculativeKind::Mtp,
        draft_model: None,
        mtp_k: 3,
        dflash_block_size: None,
    };
    assert_eq!(serve_state_slot_seqs(1, Some(&dflash)), 6);
    assert_eq!(serve_state_slot_seqs(2, Some(&dflash)), 6);
    assert_eq!(serve_state_slot_seqs(8, Some(&dflash)), 8);
    assert_eq!(serve_state_slot_seqs(2, Some(&mtp)), 2);
    assert_eq!(serve_state_slot_seqs(2, None), 2);
}

#[cfg(feature = "cuda")]
#[test]
fn lora_cli_flags_resolve_and_validate() {
    let values = args(&[
        "serve",
        "--model",
        "org/target",
        "--lora-modules",
        "heretic=nchapman/Qwen3.5-9B-Heretic-LoRA",
        "trial3=nchapman/Qwen3.5-9B-Heretic-LoRA/pareto/trial_3@rev123",
    ]);
    let mut roles = Vec::new();
    let prepared = prepare_cuda_cli(&values, |spec, opts, role| {
        roles.push((spec.to_string(), opts.revision.clone(), role));
        Ok(format!("/cache/{}", spec.replace('/', "_")).into())
    })
    .unwrap()
    .unwrap();
    assert_eq!(roles.len(), 3);
    assert_eq!(roles[0].2, ModelRole::Target);
    assert_eq!(roles[1].2, ModelRole::Lora);
    assert_eq!(roles[1].0, "nchapman/Qwen3.5-9B-Heretic-LoRA");
    assert_eq!(roles[2].2, ModelRole::Lora);
    assert_eq!(roles[2].1.as_deref(), Some("rev123"));
    assert_eq!(prepared.options.lora_modules.len(), 2);
    assert_eq!(prepared.options.lora_modules[0].name, "heretic");
    assert_eq!(prepared.options.lora_modules[1].name, "trial3");

    // Duplicate adapter names are rejected before resolution:
    let dup = args(&[
        "serve",
        "--model",
        "org/target",
        "--lora-modules",
        "dup=org/a",
        "dup=org/b",
    ]);
    let err = prepare_cuda_cli(&dup, |_, _, _| panic!("must not resolve"))
        .err()
        .unwrap();
    assert!(err.contains("duplicate LoRA adapter name"));

    // Unknown active adapter name is rejected both with and without --lora-modules:
    let missing_no_modules = args(&["generate", "--model", "org/target", "--lora", "missing"]);
    let err_no_mod = prepare_cuda_cli(&missing_no_modules, |_, _, _| panic!("must not resolve"))
        .err()
        .unwrap();
    assert!(err_no_mod.contains("unknown active LoRA adapter 'missing'"));

    let missing_with_modules = args(&[
        "generate",
        "--model",
        "org/target",
        "--lora-modules",
        "a0=org/a0",
        "--active-lora",
        "missing",
    ]);
    let err_with_mod =
        prepare_cuda_cli(&missing_with_modules, |_, _, _| panic!("must not resolve"))
            .err()
            .unwrap();
    assert!(err_with_mod.contains("unknown active LoRA adapter 'missing'"));

    // profile-diff forwards --lora-modules (with @revision) and --active-lora to nested bench:
    let prof_args = args(&[
        "profile-diff",
        "--model",
        "org/target",
        "--lora-modules",
        "heretic=nchapman/Qwen3.5-9B-Heretic-LoRA@rev1",
        "--active-lora",
        "heretic",
    ]);
    let prof_prepared = prepare_cuda_cli(&prof_args, |_, _, _| panic!("must not resolve"))
        .unwrap()
        .unwrap();
    let bench_argv =
        profile_bench_args(&prof_prepared.options, std::path::Path::new("/bin/warp34"));
    assert!(bench_argv.windows(2).any(|w| w
        == [
            "--lora-modules",
            "heretic=nchapman/Qwen3.5-9B-Heretic-LoRA@rev1"
        ]));
    assert!(
        bench_argv
            .windows(2)
            .any(|w| w == ["--active-lora", "heretic"])
    );
}

#[test]
fn serve_lora_blends_parse_repeated_flags_and_resolve_only_sources() {
    let values = args(&[
        "serve",
        "org/target",
        "--lora-blend",
        "heretic-atticus=heretic:0.7,atticus:0.3",
        "--lora-modules",
        "heretic=org/heretic",
        "atticus=org/atticus",
        "--lora-blend",
        "equal=heretic,atticus",
    ]);
    let mut resolved = Vec::new();
    let prepared = prepare_cuda_cli(&values, |spec, _, role| {
        resolved.push((spec.to_string(), role));
        Ok(format!("/cache/{spec}").into())
    })
    .unwrap()
    .unwrap();
    assert_eq!(
        resolved,
        [
            ("org/target".to_string(), ModelRole::Target),
            ("org/heretic".to_string(), ModelRole::Lora),
            ("org/atticus".to_string(), ModelRole::Lora),
        ]
    );
    let blends = &prepared.options.serve.lora_blends;
    assert_eq!(blends.len(), 2);
    for (blend, (name, scales)) in blends
        .iter()
        .zip([("heretic-atticus", [0.7, 0.3]), ("equal", [1.0, 1.0])])
    {
        assert_eq!(blend.name, name);
        assert_eq!(blend.members.len(), 2);
        assert_eq!(blend.members[0].name, "heretic");
        assert_eq!(blend.members[1].name, "atticus");
        assert_eq!([blend.members[0].scale, blend.members[1].scale], scales);
    }
}

#[test]
fn invalid_lora_blend_flags_never_resolve() {
    let cases: &[(&[&str], &str)] = &[
        (&["serve", "--lora-blend"], "missing --lora-blend value"),
        (
            &["serve", "--lora-blend", "--offline"],
            "missing --lora-blend value",
        ),
        (
            &["serve", "--lora-blend", "mixed=heretic:oops,atticus"],
            "invalid --lora-blend",
        ),
        (
            &[
                "serve",
                "--lora-modules",
                "heretic=org/heretic",
                "--lora-blend",
                "mixed=heretic,missing",
            ],
            "missing",
        ),
    ];
    for (values, expected) in cases {
        let error = prepare_cuda_cli(&args(values), |_, _, _| panic!("must not resolve"))
            .err()
            .unwrap();
        assert!(error.contains(expected), "{values:?}: {error}");
    }
    for sub in [
        "chat",
        "generate",
        "bench",
        "greedy-diff",
        "dump-diff",
        "profile-diff",
        "image",
        "bench-image",
    ] {
        let error = parse_cuda_options(&args(&[sub, "--lora-blend", "mixed=heretic,atticus"]))
            .err()
            .unwrap();
        assert_eq!(error, "--lora-blend requires serve", "{sub}");
    }
}

#[test]
fn serve_rejects_lora_blend_matching_effective_model_name() {
    for mut values in [
        vec!["serve", "mixed"],
        vec!["serve", "org/target", "--alias", "  MIXED  "],
    ] {
        values.extend([
            "--lora-modules",
            "heretic=org/heretic",
            "atticus=org/atticus",
            "--lora-blend",
            "mixed=heretic,atticus",
        ]);
        let error = prepare_cuda_cli(&args(&values), |_, _, _| panic!("must not resolve"))
            .err()
            .unwrap();
        assert!(
            error.contains("LoRA blend name 'mixed' conflicts with the served model name"),
            "{values:?}: {error}"
        );
    }
}

#[cfg(feature = "cuda")]
#[test]
fn max_vram_parsing_and_cap_math() {
    let mib = 1024 * 1024usize;
    let gib = 1024 * mib;
    assert_eq!(parse_byte_size("8g", "--max-vram").unwrap(), 8 * gib);
    assert_eq!(parse_byte_size("7.5GiB", "--max-vram").unwrap(), 7680 * mib);
    assert_eq!(parse_byte_size("7600m", "--max-vram").unwrap(), 7600 * mib);
    assert_eq!(
        parse_byte_size("8192MiB", "--max-vram").unwrap(),
        8192 * mib
    );
    for bad in ["", "0", "-8g", "100m", "abc", "NaN"] {
        assert!(parse_byte_size(bad, "--max-vram").is_err(), "{bad}");
    }
    for flag in ["--max-vram", "--vram-limit"] {
        let opts = parse(&["generate", flag, "8g"]);
        assert_eq!(opts.max_vram_bytes, Some(8 * gib));
    }
    // apply_vram_cap preserves already-used driver/allocation bytes under the cap.
    assert_eq!(
        crate::cuda::apply_vram_cap(23_500 * mib, 24_576 * mib, Some(8 * gib)),
        (7_116 * mib, 8 * gib)
    );
    // Cap larger than physical VRAM is a no-op.
    assert_eq!(
        crate::cuda::apply_vram_cap(7_500 * mib, 8 * gib, Some(24 * gib)),
        (7_500 * mib, 8 * gib)
    );
    // Uncapped returns raw values.
    assert_eq!(
        crate::cuda::apply_vram_cap(23_500 * mib, 24_576 * mib, None),
        (23_500 * mib, 24_576 * mib)
    );
    // profile-diff --live forwards --max-vram to the spawned bench child.
    let opts = parse(&["profile-diff", "--live", "--max-vram", "8g"]);
    let bench_args = super::oracle::profile_bench_args(&opts, Path::new("/bin/warp34"));
    let pos = bench_args
        .iter()
        .position(|a| a == "--max-vram")
        .expect("missing --max-vram in profile_bench_args");
    assert_eq!(bench_args[pos + 1], (8 * gib).to_string());
}

#[cfg(feature = "cuda")]
#[test]
fn token_counts_ctx_size_and_serve_effective_kv_pages() {
    assert_eq!(parse_token_count("4096", "--ctx-size").unwrap(), 4096);
    assert_eq!(parse_token_count("32_768", "--ctx-size").unwrap(), 32_768);
    assert_eq!(parse_token_count("4k", "--ctx-size").unwrap(), 4096);
    assert_eq!(parse_token_count("64K", "--ctx-size").unwrap(), 65_536);
    assert_eq!(parse_token_count("128k", "--ctx-size").unwrap(), 131_072);
    assert_eq!(parse_token_count("1m", "--ctx-size").unwrap(), 1_048_576);
    for bad in ["", " ", "-4", "k", "16x"] {
        assert!(parse_token_count(bad, "--ctx-size").is_err(), "{bad}");
    }

    // --ctx-size / -c / --context-length / --kv-tokens convert tokens to 16-token pages.
    for flag in ["--ctx-size", "-c", "--context-length", "--kv-tokens"] {
        let opts = parse(&["serve", flag, "32k"]);
        assert_eq!(opts.kv_pages, Some(2048));
        assert!(validate_cuda_options(&opts, "serve").is_ok());
    }
    let rounded = parse(&["generate", "-c", "100"]);
    assert_eq!(rounded.kv_pages, Some(7));

    // --ctx-size and --kv-pages cannot be combined, and --ctx-size 0 is rejected before download.
    for bad_args in [
        &["serve", "--ctx-size", "0"][..],
        &["serve", "--ctx-size", "2m"][..],
        &["serve", "--kv-pages", "100000"][..],
        &["serve", "--max-model-len", "2m"][..],
        &["serve", "--ctx-size", "16k", "--kv-pages", "1024"][..],
        &["serve", "-c", "4k", "--max-model-len", "8k"][..],
        &["serve", "--kv-pages", "256", "--max-model-len", "8192"][..],
        &[
            "serve",
            "--speculative",
            "dflash2",
            "--draft-model",
            "draft",
            "-c",
            "512k",
        ][..],
        &[
            "serve",
            "--speculative",
            "dflash2",
            "--draft-model",
            "draft",
            "--max-model-len",
            "512k",
        ][..],
        &["chat", "-i", "--image", "test.png"][..],
    ] {
        let res = prepare_cuda_cli(&args(bad_args), |_, _, _| {
            panic!("invalid context sizing must fail before model resolution: {bad_args:?}")
        });
        assert!(res.is_err(), "{bad_args:?}");
    }

    // ServeCliConfig::effective_kv_pages returns None when neither --ctx-size/--kv-pages
    // nor --max-model-len is set so the serving auto-fit planner sizes KV up to model max,
    // and returns the required pages when --max-model-len or --kv-pages is explicitly set.
    let mtp = crate::proposer::SpeculativeConfig {
        kind: crate::proposer::SpeculativeKind::Mtp,
        draft_model: None,
        mtp_k: 3,
        dflash_block_size: None,
    };
    assert_eq!(ServeCliConfig::effective_kv_pages(None, None, None), None);
    assert_eq!(
        ServeCliConfig::effective_kv_pages(None, Some(16_384), None),
        Some(1024)
    );
    assert_eq!(
        ServeCliConfig::effective_kv_pages(None, Some(65_536), None),
        Some(4096)
    );
    assert_eq!(
        ServeCliConfig::effective_kv_pages(None, None, Some(&mtp)),
        None
    );
    assert_eq!(
        ServeCliConfig::effective_kv_pages(None, Some(16_384), Some(&mtp)),
        Some(1024)
    );
    assert_eq!(
        ServeCliConfig::effective_kv_pages(Some(512), Some(65_536), Some(&mtp)),
        Some(512)
    );

    // --kv-format auto (or omitted --kv-format) leaves explicit_kv_format=false so serve can
    // step down tq4 -> tq4_all when needed; explicit --kv-format pins explicit_kv_format=true.
    assert!(!parse(&["serve", "Qwen/Qwen3.5-4B"]).explicit_kv_format);
    assert!(!parse(&["serve", "Qwen/Qwen3.5-4B", "--kv-format", "auto"]).explicit_kv_format);
    assert!(parse(&["serve", "Qwen/Qwen3.5-4B", "--kv-format", "tq4"]).explicit_kv_format);
    assert!(parse(&["serve", "Qwen/Qwen3.5-4B", "--kv-format", "tq4_all"]).explicit_kv_format);
}

#[cfg(feature = "cuda")]
#[test]
fn positional_model_industry_aliases_and_sampling_validation() {
    // Positional <model> works across subcommands.
    for sub in ["serve", "chat", "generate", "bench"] {
        let opts = parse(&[sub, "Qwen/Qwen3.5-4B"]);
        assert_eq!(opts.model, "Qwen/Qwen3.5-4B");
    }
    // Combining positional <model> with --model is rejected.
    assert!(parse_cuda_options(&args(&["serve", "org/pos", "--model", "org/flag"])).is_err());
    // Extra unexpected positional arguments still fail with "unknown argument".
    let extra_err = parse_cuda_options(&args(&["serve", "org/pos", "extra"]))
        .err()
        .unwrap();
    assert!(extra_err.contains("unknown argument: extra"));

    // Subcommand-aware default max_tokens.
    assert_eq!(parse(&["chat"]).max_tokens, 2048);
    assert_eq!(parse(&["generate"]).max_tokens, 512);
    assert_eq!(parse(&["greedy-diff", "--golden", "g.json"]).max_tokens, 64);
    assert!(super::options::USAGE.contains("2048 chat, 512 generate, 64 greedy-diff"));

    // Industry-standard flag aliases (vLLM, SGLang, llama.cpp).
    let serve_opts = parse(&[
        "serve",
        "-hf",
        "org/model",
        "--alias",
        "my-model",
        "--max-running-requests",
        "8",
        "--max-model-len",
        "64k",
        "--kv-cache-dtype",
        "auto",
        "--speculative-algorithm",
        "nextn",
        "--num-speculative-tokens",
        "2",
    ]);
    assert_eq!(serve_opts.model, "org/model");
    assert_eq!(serve_opts.serve.model_name.as_deref(), Some("my-model"));
    assert_eq!(serve_opts.serve.options.max_num_seqs, 8);
    assert_eq!(serve_opts.serve.options.max_model_len, Some(65_536));
    assert_eq!(
        validate_cuda_options(&serve_opts, "serve").unwrap(),
        KvFormatPolicy::Tq4
    );
    assert_eq!(
        serve_opts.speculative_kind,
        Some(crate::proposer::SpeculativeKind::Mtp)
    );
    assert_eq!(serve_opts.mtp_k, 2);

    // Sampling flags on chat/generate and pre-download validation.
    let gen_opts = parse(&[
        "generate",
        "Qwen/Qwen3.5-4B",
        "--system",
        "You are a concise Rust assistant.",
        "--max-new-tokens",
        "1k",
        "--temp",
        "0.6",
        "--top-p",
        "0.95",
        "--top-k",
        "20",
        "--min-p",
        "0.05",
        "--seed",
        "42",
        "--repeat-penalty",
        "1.05",
        "--presence-penalty",
        "0.2",
        "--frequency-penalty",
        "0.1",
    ]);
    assert!(gen_opts.sampling.is_custom());
    assert_eq!(gen_opts.max_tokens, 1024);
    assert_eq!(
        gen_opts.system_prompt.as_deref(),
        Some("You are a concise Rust assistant.")
    );
    assert!(validate_cuda_options(&gen_opts, "generate").is_ok());

    for bad_sampling in [
        &["generate", "--temp", "-0.5"][..],
        &["generate", "--temp", "2.5"][..],
        &["generate", "--top-p", "0.0"][..],
        &["generate", "--repetition-penalty", "0.0"][..],
        &["generate", "--presence-penalty", "3.0"][..],
    ] {
        assert!(
            prepare_cuda_cli(&args(bad_sampling), |_, _, _| {
                panic!("invalid sampling must fail before download")
            })
            .is_err(),
            "{bad_sampling:?}"
        );
    }
}

#[cfg(feature = "cuda")]
#[test]
fn serve_accepts_sampling_defaults_and_validates_them_before_download() {
    let opts = parse(&[
        "serve",
        "--temperature",
        "0.5",
        "--top-p",
        "0.9",
        "--top-k",
        "-1",
        "--min-p",
        "0.05",
        "--seed",
        "123",
        "--repeat-penalty",
        "1.1",
        "--presence-penalty",
        "0.3",
        "--frequency-penalty",
        "-0.2",
    ]);
    validate_cuda_options(&opts, "serve").unwrap();
    let mut defaults = crate::parser::SamplingParams::default();
    opts.serve
        .options
        .sampling_overrides
        .apply_to(&mut defaults);
    assert_eq!(defaults.temperature, 0.5);
    assert_eq!(defaults.top_p, 0.9);
    assert_eq!(defaults.top_k, -1);
    assert_eq!(defaults.min_p, 0.05);
    assert_eq!(defaults.seed, 123);
    assert_eq!(defaults.repetition_penalty, 1.1);
    assert_eq!(defaults.presence_penalty, 0.3);
    assert_eq!(defaults.frequency_penalty, -0.2);

    let err = prepare_cuda_cli(&args(&["serve", "--top-p", "0"]), |_, _, _| {
        panic!("invalid sampling must fail before download")
    })
    .err()
    .expect("invalid top-p should be rejected");
    assert_eq!(err, "invalid sampling parameters");
}

#[cfg(feature = "cuda")]
#[test]
fn qwen_image_cli_options_and_validation() {
    // Qwen-Image CLI subcommands (`image`, `bench-image`) support positional <model>,
    // `--size <WxH>`, `-o` / `--output`, `--num-inference-steps`, `--guidance-scale`,
    // `--transparent`, and unified `--seed`.
    let img_opts = parse(&[
        "image",
        "Qwen/Qwen-Image-2.1",
        "-p",
        "A translucent glass chess piece",
        "--neg-prompt",
        "blurry",
        "--size",
        "768x512",
        "--num-inference-steps",
        "28",
        "--guidance-scale",
        "4.0",
        "--seed",
        "777",
        "--transparent",
        "-o",
        "/tmp/chess.png",
    ]);
    assert_eq!(img_opts.model, "Qwen/Qwen-Image-2.1");
    assert_eq!(img_opts.tp, 2);
    assert_eq!(img_opts.image_width, Some(768));
    assert_eq!(img_opts.image_height, Some(512));
    assert_eq!(img_opts.image_steps, Some(28));
    assert_eq!(img_opts.cfg_scale, Some(4.0));
    assert_eq!(img_opts.seed, 777);
    assert_eq!(img_opts.sampling.seed, Some(777));
    assert!(img_opts.rgba_output);
    assert_eq!(img_opts.out_json.as_deref(), Some("/tmp/chess.png"));
    assert_eq!(img_opts.negative_prompt.as_deref(), Some("blurry"));
    assert!(validate_cuda_options(&img_opts, "image").is_ok());

    for bad_img in [
        &["image", "--size", "512"][..],
        &["image", "--width", "32"][..],
        &["image", "--height", "4096"][..],
        &["image", "--resolution", "16"][..],
        &["image", "--steps", "0"][..],
        &["image", "--steps", "200"][..],
        &["image", "--cfg-scale", "-1.0"][..],
        &["image", "--tp", "4"][..],
        &["bench-image", "--tp", "4"][..],
        &["serve", "--size", "512x512"][..],
        &["serve", "--steps", "8"][..],
        &["serve", "--rgba"][..],
        &["serve", "-o", "out.png"][..],
    ] {
        assert!(
            prepare_cuda_cli(&args(bad_img), |_, _, _| {
                panic!("invalid image CLI flag must fail before download: {bad_img:?}")
            })
            .is_err(),
            "{bad_img:?}"
        );
    }
}

#[cfg(feature = "cuda")]
#[test]
fn model_kind_detection_and_cli_subcommand_guards() {
    use crate::loader::ModelKind;

    // 1. Image pipeline directory -> ModelKind::Image
    let img_dir = tempfile::tempdir().unwrap();
    fs::write(
        img_dir.path().join("model_index.json"),
        r#"{"_class_name": "QwenImage21Pipeline"}"#,
    )
    .unwrap();
    let img_path = img_dir.path().to_str().unwrap();
    assert_eq!(
        ModelKind::detect_dir(img_dir.path()).unwrap(),
        ModelKind::Image
    );
    assert_eq!(ModelKind::Image.as_str(), "image");
    assert!(
        super::commands::ensure_image_model_dir("Qwen/Qwen-Image-2.1", img_path, "image").is_ok()
    );
    assert!(
        super::commands::ensure_llm_model_dir("Qwen/Qwen-Image-2.1", img_path, "chat")
            .unwrap_err()
            .contains("ModelKind::Image")
    );

    // 2. LLM directory -> ModelKind::Llm
    let llm_dir = tempfile::tempdir().unwrap();
    fs::write(
        llm_dir.path().join("config.json"),
        r#"{"model_type": "qwen3_5", "hidden_size": 256}"#,
    )
    .unwrap();
    let llm_path = llm_dir.path().to_str().unwrap();
    assert_eq!(
        ModelKind::detect_dir(llm_dir.path()).unwrap(),
        ModelKind::Llm
    );
    assert_eq!(ModelKind::Llm.as_str(), "llm");
    assert!(super::commands::ensure_llm_model_dir("Qwen/Qwen3.5-4B", llm_path, "chat").is_ok());
    assert!(
        super::commands::ensure_image_model_dir("Qwen/Qwen3.5-4B", llm_path, "image")
            .unwrap_err()
            .contains("is a llm model")
    );

    // 3. Decision directory (via decision_config.json, readout.safetensors, and noncausal_full_attention)
    let dec_dir = tempfile::tempdir().unwrap();
    fs::write(
        dec_dir.path().join("config.json"),
        r#"{"model_type": "qwen3_5", "layer_types": ["noncausal_full_attention"]}"#,
    )
    .unwrap();
    assert_eq!(
        ModelKind::detect_dir(dec_dir.path()).unwrap(),
        ModelKind::Decision
    );
    assert_eq!(ModelKind::Decision.as_str(), "decision");

    let dec_dir2 = tempfile::tempdir().unwrap();
    fs::write(
        dec_dir2.path().join("config.json"),
        r#"{"model_type": "qwen3_5"}"#,
    )
    .unwrap();
    fs::write(dec_dir2.path().join("decision_config.json"), b"{}").unwrap();
    assert_eq!(
        ModelKind::detect_dir(dec_dir2.path()).unwrap(),
        ModelKind::Decision
    );

    // 4. Unsupported pipeline class and missing config fail cleanly
    let bad_pipe = tempfile::tempdir().unwrap();
    fs::write(
        bad_pipe.path().join("model_index.json"),
        r#"{"_class_name": "StableDiffusionXLPipeline"}"#,
    )
    .unwrap();
    assert!(ModelKind::detect_dir(bad_pipe.path()).is_err());

    let empty_dir = tempfile::tempdir().unwrap();
    assert!(ModelKind::detect_dir(empty_dir.path()).is_err());
    let empty_str = empty_dir.path().to_str().unwrap();
    assert!(super::commands::ensure_image_model_dir("empty", empty_str, "image").is_err());
    assert!(super::commands::ensure_llm_model_dir("empty", empty_str, "chat").is_err());
}

#[cfg(feature = "cuda")]
#[test]
fn load_cli_condition_images_handles_paths_file_urls_data_uris_and_limits() {
    use crate::qwen_image::pipeline::encode_png_bytes;

    let tmp = tempfile::tempdir().unwrap();
    let png = encode_png_bytes(&[100u8; 4 * 4 * 4], 4, 4, 4).unwrap();
    let file_path = tmp.path().join("cond.png");
    fs::write(&file_path, &png).unwrap();

    let file_str = file_path.to_str().unwrap().to_string();
    let file_url = format!("file://{file_str}");
    let data_uri = format!(
        "data:image/png;base64,{}",
        crate::server::encode_base64(&png)
    );

    let loaded =
        super::commands::load_cli_condition_images(&[file_str.clone(), file_url, data_uri], false)
            .unwrap();
    assert_eq!(loaded.len(), 3);
    assert_eq!(loaded[0].width, 4);
    assert_eq!(loaded[1].width, 4);
    assert_eq!(loaded[2].width, 4);

    // Remote URL rejected when allow_remote_images = false
    assert!(
        super::commands::load_cli_condition_images(
            &["https://example.com/a.png".to_string()],
            false
        )
        .is_err()
    );
    // > 4 images rejected
    assert!(super::commands::load_cli_condition_images(&vec![file_str; 5], false).is_err());
    // Non-existent local file rejected
    assert!(
        super::commands::load_cli_condition_images(
            &["/nonexistent/warp34_missing.png".to_string()],
            false
        )
        .is_err()
    );
}

#[cfg(feature = "cuda")]
#[test]
fn gpu_qwen_image_cli_commands_and_dump_diff_end_to_end() {
    use std::process::ExitCode;

    let _gpu_guard = crate::LIB_GPU_ENGINE_LOCK
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    if crate::cuda::CudaDevice::count().unwrap_or(0) < 1 {
        return;
    }

    let tmp = tempfile::tempdir().unwrap();
    let model_dir = tmp.path().join("synth_qwen_image");
    crate::qwen_image::tests::write_synthetic_qwen_image_pipeline_dir(&model_dir);
    let model_str = model_dir.to_str().unwrap().to_string();

    let out_png = tmp.path().join("cli_out.png");
    let out_png_str = out_png.to_str().unwrap().to_string();

    // 1. `run_image` writes valid 64x64 PNG
    let mut img_opts = parse(&[
        "image",
        &model_str,
        "--tp",
        "1",
        "-p",
        "synth fox",
        "--size",
        "64x64",
        "--resolution",
        "64",
        "--steps",
        "2",
        "-o",
        &out_png_str,
    ]);
    img_opts.resolved_model = model_str.clone();
    assert_eq!(
        super::commands::run_image(img_opts).unwrap(),
        ExitCode::SUCCESS
    );
    let decoded = crate::qwen_image::pipeline::QwenImage21ConditionImage::from_image_bytes(
        &fs::read(&out_png).unwrap(),
    )
    .unwrap();
    assert_eq!(decoded.width, 64);
    assert_eq!(decoded.height, 64);

    // 2. `run_bench_image` writes JSON report to `--out`
    let bench_json_path = tmp.path().join("bench_image.json");
    let bench_json_str = bench_json_path.to_str().unwrap().to_string();
    let mut bench_opts = parse(&[
        "bench-image",
        &model_str,
        "--tp",
        "1",
        "-p",
        "synth fox",
        "--size",
        "64x64",
        "--resolution",
        "64",
        "--steps",
        "2",
        "--rounds",
        "1",
        "--out",
        &bench_json_str,
    ]);
    bench_opts.resolved_model = model_str.clone();
    assert_eq!(
        super::commands::run_bench_image(bench_opts).unwrap(),
        ExitCode::SUCCESS
    );
    let report: serde_json::Value =
        serde_json::from_slice(&fs::read(&bench_json_path).unwrap()).unwrap();
    assert_eq!(report["tp"], 1);
    assert_eq!(report["width"], 64);
    assert_eq!(report["height"], 64);

    // 3. `run_dump_diff` dispatches to `run_qwen_image_dump_diff` and verifies `--golden <png>`
    let dump_json_path = tmp.path().join("dump_diff.json");
    let dump_json_str = dump_json_path.to_str().unwrap().to_string();
    let mut dump_opts = parse(&[
        "dump-diff",
        &model_str,
        "--tp",
        "1",
        "-p",
        "synth fox",
        "--size",
        "64x64",
        "--resolution",
        "64",
        "--steps",
        "2",
        "--golden",
        &out_png_str,
        "--out",
        &dump_json_str,
    ]);
    dump_opts.resolved_model = model_str.clone();
    assert_eq!(
        super::oracle::run_dump_diff(dump_opts, super::KvFormatPolicy::Fp16, None).unwrap(),
        ExitCode::SUCCESS
    );
    let dump_report: serde_json::Value =
        serde_json::from_slice(&fs::read(&dump_json_path).unwrap()).unwrap();
    assert_eq!(dump_report["mode"], "golden");
    assert_eq!(dump_report["width"], 64);
    assert_eq!(dump_report["height"], 64);
    assert_eq!(dump_report["channels"], 3);
    assert_eq!(dump_report["pass"], true);
    assert_eq!(dump_report["max_px_diff"], 0);

    // 3b. `run_dump_diff` without `--rgba` against a 4-channel RGBA golden PNG compares RGB
    // without appending the RGBA transparency clause to `effective_prompt`.
    let rgba_golden_path = tmp.path().join("cli_out_rgba_container.png");
    let rgba_golden_str = rgba_golden_path.to_str().unwrap().to_string();
    let rgba_png = crate::qwen_image::pipeline::encode_png_bytes(&decoded.rgba, 64, 64, 4).unwrap();
    fs::write(&rgba_golden_path, rgba_png).unwrap();
    let dump_rgba_json_path = tmp.path().join("dump_diff_rgba_container.json");
    let dump_rgba_json_str = dump_rgba_json_path.to_str().unwrap().to_string();
    let mut dump_rgba_opts = parse(&[
        "dump-diff",
        &model_str,
        "--tp",
        "1",
        "-p",
        "synth fox",
        "--size",
        "64x64",
        "--resolution",
        "64",
        "--steps",
        "2",
        "--golden",
        &rgba_golden_str,
        "--out",
        &dump_rgba_json_str,
    ]);
    dump_rgba_opts.resolved_model = model_str.clone();
    assert_eq!(
        super::oracle::run_dump_diff(dump_rgba_opts, super::KvFormatPolicy::Fp16, None).unwrap(),
        ExitCode::SUCCESS
    );

    // 4. `run_chat` and `run_greedy_diff` reject `ModelKind::Image` before loading LLM weights
    let mut chat_opts = parse(&["chat", &model_str]);
    chat_opts.resolved_model = model_str.clone();
    assert!(
        super::commands::run_chat(chat_opts, super::KvFormatPolicy::Fp16, None)
            .unwrap_err()
            .contains("ModelKind::Image")
    );

    let mut greedy_opts = parse(&["greedy-diff", &model_str, "--golden", &out_png_str]);
    greedy_opts.resolved_model = model_str;
    assert!(
        super::oracle::run_greedy_diff(greedy_opts, super::KvFormatPolicy::Fp16, None)
            .unwrap_err()
            .contains("ModelKind::Image")
    );
}

#[test]
fn bench_and_profile_diff_cli_validation_and_forwarding() {
    for bad_bench in [
        &[
            "bench",
            "--prompt-len",
            "1024",
            "--gen-len",
            "128",
            "--kv-pages",
            "64",
        ][..],
        &[
            "bench",
            "--speculative",
            "dflash2",
            "--draft-model",
            "org/draft",
            "--prompt-len",
            "200000",
            "--gen-len",
            "100000",
        ][..],
    ] {
        assert!(
            prepare_cuda_cli(&args(bad_bench), |_, _, _| {
                panic!("invalid bench args must fail before download")
            })
            .is_err(),
            "{bad_bench:?}"
        );
    }

    let prof_opts = parse(&[
        "profile-diff",
        "--model",
        "org/target",
        "--stage",
        "vision",
        "--batch-size",
        "4",
        "--realistic-prompt",
        "--image",
        "rgb://https://warp34.test/sample.ppm",
        "--allow-remote-images",
    ]);
    assert!(prof_opts.realistic_prompt);
    let prof_args = super::oracle::profile_bench_args(&prof_opts, std::path::Path::new("warp34"));
    assert!(prof_args.windows(2).any(|w| w == ["--stage", "vision"]));
    assert!(prof_args.windows(2).any(|w| w == ["--batch-size", "4"]));
    assert!(prof_args.iter().any(|a| a == "--realistic-prompt"));
    assert!(
        prof_args
            .windows(2)
            .any(|w| w == ["--image", "rgb://https://warp34.test/sample.ppm"])
    );
    assert!(prof_args.iter().any(|a| a == "--allow-remote-images"));

    let summary = super::commands::ServeBootSummary {
        served_model: "qwen3.8-27b-warp34".to_string(),
        checkpoint_label: "nchapman/Qwen3.8-27B-W4A16-HGPTQ-g64".to_string(),
        gpu_name: "NVIDIA GeForce RTX 3090 Ti".to_string(),
        gpu_sm_tag: "sm_86".to_string(),
        gpu_sm_count: 84,
        tp_size: 1,
        dp_size: 1,
        dp_routing: "prefix",
        total_vram_bytes: 24 * 1024 * 1024 * 1024,
        post_load_free_vram_bytes: 467 * 1024 * 1024,
        kv_policy: KvFormatPolicy::Tq4All,
        supports_fp8_kv: false,
        kv_head_dim: 256,
        kv_has_tq4_layers: true,
        kv_compression_ratio: 3.88,
        kv_policy_explicit: false,
        kv_policy_auto_adjusted: true,
        kv_pages: 8_192,
        context_limit: 131_072,
        auto_fit_ceiling_tokens: 262_144,
        context_auto_fitted: true,
        kv_pool_bytes_per_rank: 2_214_592_512,
        state_slots: 13,
        state_pool_bytes_per_rank: 1_969_225_728,
        ckpt_vram_slots: 2,
        ckpt_host_slots: 97,
        ckpt_bytes_per_slot: 43_094_016,
        weight_bytes_per_rank: 15_204_352_000,
        scratch_bytes_per_rank: 336 * 1024 * 1024,
        host_embed_offload: true,
        embed_saved_bytes: 2_542_796_800,
        speculative_label: "dflash2 (Qwen3.8-27B-DFlash2-W4A16-HGPTQ)".to_string(),
        max_num_seqs: 1,
        bind_addr: "0.0.0.0:8000".to_string(),
        auth_enabled: false,
        webui_enabled: true,
        use_cuda_graph: true,
        default_sampling_params: crate::parser::SamplingParams {
            temperature: 1.0,
            top_p: 0.95,
            top_k: 20,
            ..Default::default()
        },
        sampling_from_generation_config: true,
        sampling_overridden: false,
        fixed_sampling_seed: None,
        chat_template_source: "chat_template.jinja".to_string(),
        preserve_thinking: true,
        default_reasoning_effort: None,
        reasoning_effort_budget: true,
        default_reasoning_budget: None,
        default_reasoning_budget_message: None,
        vision_banner: Some(
            "preprocessor_config.json (patch=16, merge=2, pixels=65536..16777216)".to_string(),
        ),
        router_banner: Some(
            "model=\"router\", reassess=10, cloud=[alibaba-token-plan:qwen3.8-max [standard]]"
                .to_string(),
        ),
        lora_adapters: Vec::new(),
    };
    let banner = super::commands::format_serve_boot_banner(&summary);
    assert!(banner.contains("|__/|__/\\__,_/_/  / .___/____/  /_/"));
    assert!(banner.contains("qwen3.8-27b-warp34 (nchapman/Qwen3.8-27B-W4A16-HGPTQ-g64)"));
    assert!(!banner.contains("LoRA         :"));
    assert!(
        banner.contains("Sampling     : temp=1, top_p=0.95, top_k=20 [generation_config.json]; seed=random per request")
    );
    assert!(banner.contains("Template     : chat_template.jinja (preserve_thinking=true)"));
    assert!(banner.contains("Thinking     : effort-budget=on (ceil=32768), budget=auto, cutoff="));
    assert!(banner.contains(
        "Vision       : preprocessor_config.json (patch=16, merge=2, pixels=65536..16777216)"
    ));
    assert!(banner.contains(
        "Router       : model=\"router\", reassess=10, cloud=[alibaba-token-plan:qwen3.8-max [standard]]"
    ));
    assert!(banner.contains(
        "tq4_all (3.88x, 132B/row TQ4 all attention layers) [auto: fewer KV bytes per token than tq4]"
    ));
    assert!(banner.contains("Context      : 131072 tokens per request (8192 KV pages"));
    assert!(banner.contains("[auto-fit ceiling: 262144 tokens]"));
    assert!(banner.contains("13 slots"));
    assert!(banner.contains("99 WHT128-Q8_0 ckpts (2 VRAM + 97 Host, 41.1 MiB/slot)"));
    assert!(banner.contains("host-mapped"));
}

#[cfg(feature = "cuda")]
#[test]
fn serve_boot_banner_formats_lora_and_tq4_tail_variants() {
    let mut summary = super::commands::ServeBootSummary {
        served_model: "qwen3.5-9b".to_string(),
        checkpoint_label: "qwen3.5-9b".to_string(),
        gpu_name: "NVIDIA GeForce RTX 3090 Ti".to_string(),
        gpu_sm_tag: "sm_86".to_string(),
        gpu_sm_count: 84,
        tp_size: 1,
        dp_size: 1,
        dp_routing: "prefix",
        total_vram_bytes: 24 * 1024 * 1024 * 1024,
        post_load_free_vram_bytes: 1024 * 1024 * 1024,
        kv_policy: KvFormatPolicy::Tq4,
        supports_fp8_kv: false,
        kv_head_dim: 256,
        kv_has_tq4_layers: true,
        kv_compression_ratio: 2.53,
        kv_policy_explicit: false,
        kv_policy_auto_adjusted: false,
        kv_pages: 16_384,
        context_limit: 262_144,
        auto_fit_ceiling_tokens: 262_144,
        context_auto_fitted: true,
        kv_pool_bytes_per_rank: 1_986_000_000,
        state_slots: 64,
        state_pool_bytes_per_rank: 4_500_000_000,
        ckpt_vram_slots: 16,
        ckpt_host_slots: 99,
        ckpt_bytes_per_slot: 20_132_659,
        weight_bytes_per_rank: 6_000_000_000,
        scratch_bytes_per_rank: 512 * 1024 * 1024,
        host_embed_offload: false,
        embed_saved_bytes: 0,
        speculative_label: "none".to_string(),
        max_num_seqs: 64,
        bind_addr: "127.0.0.1:8000".to_string(),
        auth_enabled: false,
        webui_enabled: true,
        use_cuda_graph: true,
        default_sampling_params: crate::parser::SamplingParams::default(),
        sampling_from_generation_config: false,
        sampling_overridden: true,
        fixed_sampling_seed: Some(123),
        chat_template_source: "tokenizer_config.json".to_string(),
        preserve_thinking: false,
        default_reasoning_effort: Some("high".to_string()),
        reasoning_effort_budget: true,
        default_reasoning_budget: None,
        default_reasoning_budget_message: None,
        vision_banner: None,
        router_banner: None,
        lora_adapters: vec!["sql-expert".to_string()],
    };
    let banner_sm86 = super::commands::format_serve_boot_banner(&summary);
    assert!(
        banner_sm86
            .contains("Sampling     : temp=0.0 (greedy) [default + CLI overrides]; seed=123")
    );
    assert!(banner_sm86.contains("  LoRA         : sql-expert\n"));
    assert!(banner_sm86.contains("Thinking     : effort=high [configured], effort-budget=on"));
    assert!(banner_sm86.contains("tq4 (2.53x, rotated TQ4 + Q8_0 tail) [auto]"));

    summary.supports_fp8_kv = true;
    summary.kv_compression_ratio = 3.10;
    summary.lora_adapters.push("code-review".to_string());
    let banner_sm89 = super::commands::format_serve_boot_banner(&summary);
    assert!(banner_sm89.contains("  LoRA         : sql-expert, code-review (2 adapters)\n"));
    assert!(banner_sm89.contains("tq4 (3.10x, rotated TQ4 + FP8 tail) [auto]"));

    summary.kv_policy = KvFormatPolicy::Fp16;
    summary.kv_policy_auto_adjusted = true;
    summary.kv_head_dim = 128;
    let banner_fp16_fallback = super::commands::format_serve_boot_banner(&summary);
    assert!(
        banner_fp16_fallback
            .contains("fp16 (1.00x, 256B/row) [auto: fp16 fallback for non-256 head_dim]")
    );

    summary.kv_policy = KvFormatPolicy::Tq4;
    summary.kv_policy_auto_adjusted = false;
    summary.kv_has_tq4_layers = false;
    summary.kv_compression_ratio = 1.94;
    let banner_tq4_all_boundary_fp8 = super::commands::format_serve_boot_banner(&summary);
    assert!(banner_tq4_all_boundary_fp8.contains("tq4 (1.94x, all-boundary FP8) [auto]"));
    summary.supports_fp8_kv = false;
    summary.kv_compression_ratio = 1.88;
    let banner_tq4_all_boundary_q8 = super::commands::format_serve_boot_banner(&summary);
    assert!(banner_tq4_all_boundary_q8.contains("tq4 (1.88x, all-boundary Q8_0) [auto]"));
}

#[cfg(feature = "cuda")]
#[test]
fn serve_cli_parses_reasoning_budget_and_effort_flags() {
    let parse = |extra: &[&str]| -> crate::server::ServeOptions {
        let mut args: Vec<String> = vec!["serve".into(), "model".into()];
        args.extend(extra.iter().map(|s| (*s).to_string()));
        let mut cfg = ServeCliConfig::default();
        let mut i = 2;
        while i < args.len() {
            assert!(cfg.parse(&args, &mut i).unwrap(), "unparsed {}", args[i]);
            i += 1;
        }
        cfg.validate("serve").unwrap();
        cfg.options
    };

    let default_opts = parse(&[]);
    assert!(default_opts.reasoning_effort_budget);
    assert_eq!(default_opts.reasoning_budget, None);
    assert_eq!(default_opts.reasoning_budget_message, None);

    let unlimited = parse(&["--reasoning-budget", "-1"]);
    assert_eq!(unlimited.reasoning_budget, None);
    assert!(!unlimited.reasoning_effort_budget);

    let empty_msg = parse(&[
        "--reasoning-budget",
        "0",
        "--reasoning-budget-message",
        "",
        "--reasoning-effort",
        "low",
    ]);
    assert_eq!(empty_msg.reasoning_budget, Some(0));
    assert_eq!(empty_msg.reasoning_budget_message.as_deref(), Some(""));
    assert_eq!(empty_msg.reasoning_effort.as_deref(), Some("low"));

    let dash_msg = parse(&[
        "--reasoning-budget-message",
        "- time up -",
        "--no-reasoning-effort-budget",
    ]);
    assert_eq!(
        dash_msg.reasoning_budget_message.as_deref(),
        Some("- time up -")
    );
    assert!(!dash_msg.reasoning_effort_budget);

    let budget_off = parse(&["--reasoning-budget", "off", "--reasoning-effort", "off"]);
    assert_eq!(budget_off.reasoning_budget, None);
    assert!(!budget_off.reasoning_effort_budget);
    assert_eq!(budget_off.reasoning_effort.as_deref(), Some("none"));

    let budget_auto = parse(&["--reasoning-budget", "auto"]);
    assert_eq!(budget_auto.reasoning_budget, None);
    assert!(budget_auto.reasoning_effort_budget);

    let budget_suffix = parse(&["--reasoning-budget", "4k"]);
    assert_eq!(budget_suffix.reasoning_budget, Some(4096));
}

#[cfg(feature = "cuda")]
#[test]
fn serve_cli_parses_router_reassess() {
    let parse = |extra: &[&str]| -> ServeCliConfig {
        let mut args: Vec<String> = vec!["serve".into(), "model".into()];
        args.extend(extra.iter().map(|s| (*s).to_string()));
        let mut cfg = ServeCliConfig::default();
        let mut i = 2;
        while i < args.len() {
            assert!(cfg.parse(&args, &mut i).unwrap(), "unparsed {}", args[i]);
            i += 1;
        }
        cfg
    };
    assert_eq!(parse(&[]).router_reassess, None);
    assert_eq!(
        parse(&["--router-reassess", "12"]).router_reassess,
        Some(12)
    );
    assert_eq!(parse(&["--router-reassess", "0"]).router_reassess, Some(0));
    // A non-integer turn count fails fast.
    let mut bad = ServeCliConfig::default();
    let args = vec![
        "serve".to_string(),
        "model".to_string(),
        "--router-reassess".to_string(),
        "p90".to_string(),
    ];
    let mut i = 2;
    assert!(bad.parse(&args, &mut i).is_err());
}

#[test]
fn serve_cli_parses_router_cloud() {
    let parse = |extra: &[&str]| -> ServeCliConfig {
        let mut args: Vec<String> = vec!["serve".into(), "model".into()];
        args.extend(extra.iter().map(|s| (*s).to_string()));
        let mut cfg = ServeCliConfig::default();
        let mut i = 2;
        while i < args.len() {
            assert!(cfg.parse(&args, &mut i).unwrap(), "unparsed {}", args[i]);
            i += 1;
        }
        cfg
    };
    // Omitted -> local-only (no router).
    assert_eq!(parse(&[]).router_cloud, None);
    assert_eq!(
        parse(&["--router-cloud", "alibaba-token-plan/qwen4-max"])
            .router_cloud
            .as_deref(),
        Some("alibaba-token-plan/qwen4-max")
    );
    // Empty, flag-shaped (missing value), plural CSV, and the removed `auto` spec are rejected.
    for bad in [
        "  ",
        "--router-escalate",
        "openrouter/a/x,openrouter/b/y",
        "auto",
    ] {
        let args: Vec<String> = vec![
            "serve".into(),
            "model".into(),
            "--router-cloud".into(),
            bad.into(),
        ];
        let mut cfg = ServeCliConfig::default();
        let mut i = 2;
        assert!(
            cfg.parse(&args, &mut i).is_err(),
            "accepted bad spec {bad:?}"
        );
    }
}

#[test]
fn router_escalate_and_reassess_require_a_cloud_target() {
    let cfg_for = |extra: &[&str]| -> ServeCliConfig {
        let mut args: Vec<String> = vec!["serve".into(), "model".into()];
        args.extend(extra.iter().map(|s| (*s).to_string()));
        let mut cfg = ServeCliConfig::default();
        let mut i = 2;
        while i < args.len() {
            assert!(cfg.parse(&args, &mut i).unwrap(), "unparsed {}", args[i]);
            i += 1;
        }
        cfg
    };
    // Escalation rules / re-assessment interval are inert without a cloud target -> fail fast at validate.
    assert!(
        cfg_for(&["--router-escalate", "send cuda to cloud"])
            .validate("serve")
            .is_err()
    );
    assert!(
        cfg_for(&["--router-reassess", "12"])
            .validate("serve")
            .is_err()
    );
    assert!(
        cfg_for(&["--router-cloud", "none", "--router-escalate", "x"])
            .validate("serve")
            .is_err()
    );
    // With a cloud target they are accepted; local-only without router flags is fine.
    assert!(
        cfg_for(&[
            "--router-cloud",
            "openai/gpt-5",
            "--router-escalate",
            "send cuda to cloud",
            "--router-reassess",
            "12"
        ])
        .validate("serve")
        .is_ok()
    );
    assert!(cfg_for(&[]).validate("serve").is_ok());
}

#[test]
fn serve_cli_parses_router_escalate_rules() {
    let parse = |extra: &[&str]| -> ServeCliConfig {
        let mut args: Vec<String> = vec!["serve".into(), "model".into()];
        args.extend(extra.iter().map(|s| (*s).to_string()));
        let mut cfg = ServeCliConfig::default();
        let mut i = 2;
        while i < args.len() {
            assert!(cfg.parse(&args, &mut i).unwrap(), "unparsed {}", args[i]);
            i += 1;
        }
        cfg
    };
    assert!(parse(&[]).router_escalate.is_empty());
    // Repeatable flag accumulates rules in order; blank rules are dropped.
    let cfg = parse(&[
        "--router-escalate",
        "send all cuda coding to cloud",
        "--router-escalate",
        "   ",
        "--router-escalate",
        "keep all UI work local",
    ]);
    assert_eq!(
        cfg.router_escalate,
        vec![
            "send all cuda coding to cloud".to_string(),
            "keep all UI work local".to_string()
        ]
    );
}

#[cfg(feature = "cuda")]
fn write_minimal_safetensors(path: &std::path::Path, tensor_name: &str) {
    let header =
        format!(r#"{{"{tensor_name}":{{"dtype":"F16","shape":[2],"data_offsets":[0,4]}}}}"#);
    let header_bytes = header.as_bytes();
    let mut out = Vec::with_capacity(8 + header_bytes.len() + 4);
    out.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
    out.extend_from_slice(header_bytes);
    out.extend_from_slice(&[0u8; 4]);
    std::fs::write(path, out).unwrap();
}

#[cfg(feature = "cuda")]
#[test]
fn speculative_auto_resolves_mtp_dflash2_and_off() {
    let tmp = tempfile::tempdir().unwrap();
    let mtp_dir = tmp.path().join("mtp_model");
    std::fs::create_dir_all(&mtp_dir).unwrap();
    write_minimal_safetensors(&mtp_dir.join("model.safetensors"), "mtp.norm.weight");

    let plain_dir = tmp.path().join("plain_model");
    std::fs::create_dir_all(&plain_dir).unwrap();
    write_minimal_safetensors(&plain_dir.join("model.safetensors"), "model.norm.weight");

    let decision_dir = tmp.path().join("decision_model");
    std::fs::create_dir_all(&decision_dir).unwrap();
    write_minimal_safetensors(&decision_dir.join("model.safetensors"), "mtp.norm.weight");
    std::fs::write(decision_dir.join("decision_config.json"), b"{}").unwrap();

    // 1. Default in serve/chat/generate is auto -> picks MTP when checkpoint has MTP weights.
    for sub in ["serve", "chat", "generate"] {
        let args = vec![sub.to_string(), "org/mtp".to_string()];
        let prepared = prepare_cuda_cli(&args, |_, _, _| Ok(mtp_dir.clone()))
            .unwrap()
            .unwrap();
        assert_eq!(prepared.options.speculative_choice, SpeculativeChoice::Auto);
        assert_eq!(
            prepared.spec_config.as_ref().map(|s| (s.kind, s.mtp_k)),
            Some((crate::proposer::SpeculativeKind::Mtp, 3)),
            "sub={sub}"
        );
    }

    // 2. Default in bench stays off even when checkpoint has MTP weights.
    let bench_args = vec!["bench".to_string(), "org/mtp".to_string()];
    let bench = prepare_cuda_cli(&bench_args, |_, _, _| Ok(mtp_dir.clone()))
        .unwrap()
        .unwrap();
    assert_eq!(bench.options.speculative_choice, SpeculativeChoice::Off);
    assert!(bench.spec_config.is_none());

    // 3. Auto stays off for plain checkpoints and Decision-only checkpoints.
    let plain = prepare_cuda_cli(
        &["serve".to_string(), "org/plain".to_string()],
        |_, _, _| Ok(plain_dir.clone()),
    )
    .unwrap()
    .unwrap();
    assert!(plain.spec_config.is_none());

    let decision = prepare_cuda_cli(
        &["serve".to_string(), "org/glide".to_string()],
        |_, _, _| Ok(decision_dir.clone()),
    )
    .unwrap()
    .unwrap();
    assert!(decision.spec_config.is_none());

    // 4. --speculative off disables MTP even when weights are present.
    let disabled = prepare_cuda_cli(
        &[
            "serve".to_string(),
            "org/mtp".to_string(),
            "--speculative".to_string(),
            "off".to_string(),
        ],
        |_, _, _| Ok(mtp_dir.clone()),
    )
    .unwrap()
    .unwrap();
    assert_eq!(disabled.options.speculative_choice, SpeculativeChoice::Off);
    assert!(disabled.spec_config.is_none());

    // 5. Passing --draft-model with default auto promotes to DFlash2 without requiring --speculative dflash2.
    let dflash = prepare_cuda_cli(
        &[
            "serve".to_string(),
            "org/mtp".to_string(),
            "--draft-model".to_string(),
            "org/draft".to_string(),
            "-c".to_string(),
            "auto".to_string(),
        ],
        |model, _, _| Ok(tmp.path().join(model.replace('/', "_"))),
    )
    .unwrap()
    .unwrap();
    assert_eq!(dflash.options.speculative_choice, SpeculativeChoice::Auto);
    assert_eq!(
        dflash.spec_config.as_ref().map(|s| s.kind),
        Some(crate::proposer::SpeculativeKind::DFlash2)
    );
    assert_eq!(dflash.options.ctx_tokens, None);

    // 6. --draft-model with --speculative off is rejected.
    let err = prepare_cuda_cli(
        &[
            "serve".to_string(),
            "org/mtp".to_string(),
            "--speculative".to_string(),
            "off".to_string(),
            "--draft-model".to_string(),
            "org/draft".to_string(),
        ],
        |_, _, _| panic!("must fail before resolution"),
    )
    .err()
    .unwrap();
    assert!(err.contains("--draft-model cannot be combined with --speculative off"));
}

#[cfg(feature = "cuda")]
#[test]
fn dp_cli_options_and_validation() {
    let dp3 = parse(&[
        "serve",
        "org/model",
        "--dp",
        "3",
        "--dp-routing",
        "least-loaded",
    ]);
    assert_eq!(dp3.dp, 3);
    assert!(!dp3.dp_auto);
    assert_eq!(
        dp3.serve.options.dp_routing,
        crate::dp_router::DpRoutingPolicy::LeastLoaded
    );
    assert!(validate_cuda_command(&dp3, "serve").is_ok());

    let dp_auto = parse(&["serve", "org/model", "--dp", "auto"]);
    assert!(dp_auto.dp_auto);
    assert!(validate_cuda_command(&dp_auto, "serve").is_ok());

    // --dp > 1 is rejected on single-sequence subcommands.
    let gen_dp = parse(&["generate", "org/model", "--dp", "2"]);
    assert!(validate_cuda_command(&gen_dp, "generate").is_err());

    // --dp 0 is rejected.
    let dp0 = parse(&["serve", "org/model", "--dp", "0"]);
    assert!(validate_cuda_command(&dp0, "serve").is_err());
}

#[cfg(feature = "cuda")]
#[test]
fn dflash_block_size_and_alias_cli_validation() {
    let ok = parse(&[
        "bench",
        "--model",
        "org/target",
        "--speculative",
        "dflash",
        "--draft-model",
        "org/draft",
        "--dflash-block-size",
        "8",
    ]);
    assert_eq!(
        ok.speculative_kind,
        Some(crate::proposer::SpeculativeKind::DFlash2)
    );
    assert_eq!(ok.dflash_block_size, Some(8));
    assert!(validate_cuda_command(&ok, "bench").is_ok());

    let sglang_alias = parse(&[
        "serve",
        "--model",
        "org/target",
        "--speculative-algorithm",
        "dflash",
        "--speculative-draft-model-path",
        "org/draft",
        "--speculative-dflash-block-size",
        "16",
    ]);
    assert_eq!(sglang_alias.dflash_block_size, Some(16));
    assert!(sglang_alias.adaptive_draft);

    let adaptive = parse(&[
        "bench",
        "--model",
        "m",
        "--speculative",
        "dflash",
        "--draft-model",
        "d",
        "--adaptive-draft",
    ]);
    assert!(adaptive.adaptive_draft);
    let adaptive_off = parse(&[
        "bench",
        "--model",
        "m",
        "--speculative",
        "dflash",
        "--draft-model",
        "d",
        "--adaptive-draft",
        "--no-adaptive-draft",
    ]);
    assert!(!adaptive_off.adaptive_draft);
    assert!(validate_cuda_command(&sglang_alias, "serve").is_ok());

    let prof_args = super::oracle::profile_bench_args(&ok, std::path::Path::new("/bin/warp34"));
    let bs_pos = prof_args
        .iter()
        .position(|a| a == "--dflash-block-size")
        .expect("profile_bench_args must forward --dflash-block-size");
    assert_eq!(prof_args.get(bs_pos + 1).map(String::as_str), Some("8"));

    // Invalid block sizes are rejected at parse time.
    let bad_bs = parse_cuda_options(&args(&[
        "bench",
        "--model",
        "org/target",
        "--speculative",
        "dflash",
        "--draft-model",
        "org/draft",
        "--dflash-block-size",
        "12",
    ]));
    assert!(bad_bs.is_err());

    // --dflash-block-size with --speculative mtp or off is rejected before model resolution.
    for values in [
        &[
            "bench",
            "--model",
            "org/target",
            "--speculative",
            "mtp",
            "--dflash-block-size",
            "8",
        ][..],
        &[
            "serve",
            "--model",
            "org/target",
            "--speculative",
            "off",
            "--dflash-block-size",
            "8",
        ][..],
    ] {
        let err = prepare_cuda_cli(&args(values), |_, _, _| {
            panic!("invalid --dflash-block-size must fail before resolution")
        })
        .err()
        .expect("expected error");
        assert!(err.contains("--dflash-block-size requires --speculative dflash/dflash2"));
    }
}
