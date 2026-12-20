"""Host-only unit tests for `tools/check_bench_regressions.py` and `bench_baselines.json`."""

from __future__ import annotations

import pathlib
import sys
import tempfile
import unittest
from unittest.mock import patch

TOOLS_DIR = pathlib.Path(__file__).resolve().parent.parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import check_bench_regressions as bench_reg  # noqa: E402


class BenchRegressionsTests(unittest.TestCase):
    def setUp(self) -> None:
        self.baselines = bench_reg.load_baselines()

    def test_baselines_schema_covers_quick_and_full_suites(self) -> None:
        cases = self.baselines["cases"]
        for cid in bench_reg.QUICK_SUITE_CASES:
            self.assertIn(cid, cases)
        for cid in bench_reg.FULL_SUITE_CASES:
            self.assertIn(cid, cases)
        # Verify synthetic vs realistic and Plain vs MTP vs DFlash2 separation
        self.assertEqual(cases["4b_tp1_plain"]["speculative"], None)
        self.assertEqual(cases["4b_tp1_plain"]["prompt_source"], "synthetic")
        self.assertEqual(cases["4b_tp1_mtp_synth"]["speculative"], "mtp")
        self.assertEqual(cases["4b_tp1_mtp_synth"]["prompt_source"], "synthetic")
        self.assertEqual(cases["4b_tp1_mtp_realistic"]["speculative"], "mtp")
        self.assertEqual(cases["4b_tp1_mtp_realistic"]["prompt_source"], "realistic")
        self.assertIn("--realistic-prompt", cases["4b_tp1_mtp_realistic"]["extra_args"])
        self.assertEqual(cases["27b_tp2_dflash2_synth"]["speculative"], "dflash2")
        for cid in (*bench_reg.QUICK_SUITE_CASES, *bench_reg.FULL_SUITE_CASES):
            self.assertNotIn("sensenova", cid)
        # Flagship Qwen4-35B-A3B replaces Qwen3.6-35B-A3B in FULL_SUITE_CASES across TP=1 & TP=2.
        shipped = cases["qwen4_35b_tp2_mtp_synth"]
        self.assertIn("qwen4_35b_tp1_plain", bench_reg.FULL_SUITE_CASES)
        self.assertIn("qwen4_35b_tp1_mtp_synth", bench_reg.FULL_SUITE_CASES)
        self.assertIn("qwen4_35b_tp1_dflash2_synth", bench_reg.FULL_SUITE_CASES)
        self.assertIn("qwen4_35b_tp2_plain", bench_reg.FULL_SUITE_CASES)
        self.assertIn("qwen4_35b_tp2_mtp_synth", bench_reg.FULL_SUITE_CASES)
        self.assertIn("qwen4_35b_tp2_dflash2_synth", bench_reg.FULL_SUITE_CASES)
        self.assertIn("muse_glimmer_30b_tp1_dflash2_synth", bench_reg.FULL_SUITE_CASES)
        self.assertIn("muse_glimmer_30b_tp2_plain", bench_reg.FULL_SUITE_CASES)
        self.assertIn("muse_glimmer_30b_tp2_dflash2_synth", bench_reg.FULL_SUITE_CASES)
        self.assertEqual(cases["muse_glimmer_30b_tp2_dflash2_synth"]["speculative"], "dflash2")
        self.assertEqual((shipped["stage"], shipped["batch_size"], shipped["mtp_k"]), ("all", 8, 3))
        self.assertEqual(shipped["max_active_seqs"], 8)
        self.assertNotIn("4b_tp1_dflash2_synth", cases)
        self.assertNotIn("4b_tp1_dflash2_realistic", cases)
        self.assertNotIn("4b_tp2_dflash2_synth", cases)

    def test_normalize_arch_accepts_common_formats(self) -> None:
        self.assertEqual(bench_reg.normalize_arch("8.6"), "sm_86")
        self.assertEqual(bench_reg.normalize_arch("sm_86"), "sm_86")
        self.assertEqual(bench_reg.normalize_arch("89"), "sm_89")
        self.assertEqual(bench_reg.normalize_arch("rtx_3090_ti"), "sm_86")
        self.assertEqual(bench_reg.normalize_arch("rtx_3090"), "sm_86")
        self.assertEqual(bench_reg.normalize_arch("rtx_4090"), "sm_89")
        with self.assertRaises(ValueError):
            bench_reg.normalize_arch("8.0")
        with self.assertRaises(ValueError):
            bench_reg.normalize_arch("sm_75")

    def test_normalize_profile_and_aliases(self) -> None:
        for raw, expected in (
            ("rtx_3090_ti", "rtx_3090_ti"),
            ("3090ti", "rtx_3090_ti"),
            ("3090-ti", "rtx_3090_ti"),
            ("sm_86", "rtx_3090_ti"),
            ("8.6", "rtx_3090_ti"),
            ("rtx_3090", "rtx_3090"),
            ("3090", "rtx_3090"),
            ("RTX 3090", "rtx_3090"),
            ("rtx_4090", "rtx_4090"),
            ("4090", "rtx_4090"),
            ("sm_89", "rtx_4090"),
            ("8.9", "rtx_4090"),
        ):
            with self.subTest(raw=raw):
                self.assertEqual(bench_reg.normalize_profile(raw), expected)
        for bad in ("8.0", "sm_75", "rtx_5090", ""):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                bench_reg.normalize_profile(bad)

    def test_profile_from_gpu_info_and_detect_host_profile(self) -> None:
        self.assertEqual(
            bench_reg.profile_from_gpu_info("NVIDIA GeForce RTX 3090 Ti", "8.6"),
            "rtx_3090_ti",
        )
        self.assertEqual(
            bench_reg.profile_from_gpu_info("NVIDIA GeForce RTX 3090", "8.6"),
            "rtx_3090",
        )
        self.assertEqual(
            bench_reg.profile_from_gpu_info("NVIDIA GeForce RTX 4090", "8.9"),
            "rtx_4090",
        )
        # Fallback by compute capability when GPU name is another Ampere/Ada card
        self.assertEqual(
            bench_reg.profile_from_gpu_info("NVIDIA RTX A6000", "8.6"),
            "rtx_3090",
        )
        self.assertEqual(
            bench_reg.profile_from_gpu_info("NVIDIA L40S", "8.9"),
            "rtx_4090",
        )

        # WARP34_BENCH_PROFILE env var overrides auto-detection
        fake_smi = unittest.mock.Mock(
            stdout="NVIDIA GeForce RTX 3090, 8.6\nNVIDIA GeForce RTX 3090, 8.6\n",
            returncode=0,
        )
        with patch("subprocess.run", return_value=fake_smi):
            with patch.dict("os.environ", {"WARP34_BENCH_PROFILE": ""}, clear=False):
                self.assertEqual(
                    bench_reg.detect_host_profile(),
                    ("rtx_3090", 2),
                )
            with patch.dict("os.environ", {"WARP34_BENCH_PROFILE": "3090ti"}, clear=False):
                self.assertEqual(
                    bench_reg.detect_host_profile(),
                    ("rtx_3090_ti", 2),
                )
            # Explicit CLI override beats WARP34_BENCH_PROFILE
            with patch.dict("os.environ", {"WARP34_BENCH_PROFILE": "3090ti"}, clear=False):
                self.assertEqual(
                    bench_reg.detect_host_profile(env_override="4090"),
                    ("rtx_4090", 2),
                )

    def test_resolve_hardware_baseline_prefers_exact_profile_then_legacy_arch(self) -> None:
        hw = {
            "rtx_3090": {"decode_tok_per_s": 192.3},
            "sm_86": {"decode_tok_per_s": 207.7},
            "sm_89": {"decode_tok_per_s": 224.7},
        }
        self.assertEqual(
            bench_reg.resolve_hardware_baseline(hw, "rtx_3090")["decode_tok_per_s"], 192.3
        )
        self.assertEqual(
            bench_reg.resolve_hardware_baseline(hw, "rtx_3090_ti")["decode_tok_per_s"], 207.7
        )
        self.assertEqual(
            bench_reg.resolve_hardware_baseline(hw, "rtx_4090")["decode_tok_per_s"], 224.7
        )

    def test_evaluate_case_passes_healthy_stage_all_payload(self) -> None:
        payload = {
            "model": "nchapman/Qwen3.5-4B-W4A16-HGPTQ",
            "tp": 1,
            "kv_format": "tq4",
            "speculative": "mtp",
            "decode": {
                "tp": 1,
                "cuda_graph": True,
                "speculative": "mtp",
                "prompt_source": "synthetic",
                "verify_rounds": 16,
                "mean_accepted_drafts": 2.97,
                "prefill_tok_per_s": 9352.5,
                "decode_tok_per_s": 588.6,
            },
            "radix": {
                "ttft_speedup_x": 4.71,
                "lossless_parity": True,
            },
            "scheduler": {
                "batch_size": 8,
                "verify_rounds": 32,
                "aggregate_decode_tok_per_s": 1334.4,
                "total_tok_per_s": 5671.3,
            },
            "vision": {
                "ttft_speedup_x": 2.35,
                "lossless_parity": True,
                "content_hash_isolated": True,
            },
        }
        ev = bench_reg.evaluate_case(
            case_id="4b_tp1_mtp_synth",
            payload=payload,
            baselines_doc=self.baselines,
            arch="sm_86",
            max_regression_pct=12.0,
        )
        self.assertTrue(ev.passed)
        self.assertEqual(ev.mode_label, "MTP-3 (adaptive)")
        self.assertEqual(ev.prompt_source, "synthetic")
        self.assertIn("vLLM 0.31.0", ev.competitor_summary)

        payload["scheduler"]["verify_rounds"] = 0
        self.assertFalse(bench_reg.evaluate_case(
            "4b_tp1_mtp_synth", payload, self.baselines, "sm_86"
        ).passed)

    def test_sparse_moe_b8_fallback_still_requires_b4_mtp_and_measured_decode(self) -> None:
        case = "35b_tp2_mtp_synth"
        scheduler = {
            "batch_size": 8, "max_active_seqs": 8, "turn_peak_active": [8, 8], "verify_rounds": 0,
            "aggregate_decode_tok_per_s": 1079.2,
            "mtp_probe": {"batch_size": 4, "max_active_seqs": 4, "turn_peak_active": [4, 4], "verify_rounds": 32},
        }
        decode = {
            "tp": 2, "speculative": "mtp", "cuda_graph": True, "num_experts": 256,
            "verify_rounds": 16, "mean_accepted_drafts": 2.94, "decode_tok_per_s": 583.7,
        }
        payload = {"decode": decode, "scheduler": scheduler}

        def passes() -> bool:
            return bench_reg.evaluate_case(case, payload, self.baselines, "sm_86").passed

        self.assertTrue(passes())
        self.assertTrue(
            bench_reg.evaluate_case(
                "35b_tp2_mtp_synth_fixed", payload, self.baselines, "sm_86"
            ).passed
        )
        with patch.dict(scheduler, {"mtp_probe": None}):
            self.assertFalse(
                bench_reg.evaluate_case(
                    "35b_tp2_mtp_synth_fixed", payload, self.baselines, "sm_86"
                ).passed
            )
        for section, key, bad in (
            (decode, "verify_rounds", 0), (decode, "mean_accepted_drafts", 0),
            (decode, "num_experts", 0), (scheduler, "batch_size", 4),
            (scheduler, "max_active_seqs", None), (scheduler, "max_active_seqs", 6),
            (scheduler["mtp_probe"], "max_active_seqs", None),
            (scheduler, "turn_peak_active", [8, 4]), (scheduler, "verify_rounds", None),
            (scheduler, "aggregate_decode_tok_per_s", 100), (scheduler, "mtp_probe", None),
            (scheduler["mtp_probe"], "batch_size", 1), (scheduler["mtp_probe"], "verify_rounds", 0),
            (scheduler["mtp_probe"], "turn_peak_active", [2, 2]),
        ):
            with self.subTest(key=key, bad=bad), patch.dict(section, {key: bad}):
                self.assertFalse(passes())

        # Queued prompts don't increase capacity; a probe is needed only above B4.
        for width in (8, 6, 4, 2):
            with self.subTest(width=width), patch.dict(self.baselines["cases"][case], {
                "batch_size": 12, "max_active_seqs": width,
            }), patch.dict(scheduler, {
                "batch_size": 12, "max_active_seqs": width, "turn_peak_active": [width, width],
                "verify_rounds": 0 if width > 4 else 1,
            }):
                if width <= 4:
                    self.assertFalse(passes())  # stale B4 probe
                    del scheduler["mtp_probe"]
                self.assertTrue(passes())
                with patch.dict(scheduler, {"turn_peak_active": [width, width - 1]}):
                    self.assertFalse(passes())
                if width <= 4:
                    with patch.dict(scheduler, {"verify_rounds": 0}):
                        self.assertFalse(passes())

    def test_evaluate_case_catches_throughput_and_invariant_regressions(self) -> None:
        payload = {
            "tp": 1,
            "speculative": "mtp",
            "decode": {
                "tp": 1,
                "cuda_graph": False,
                "speculative": "mtp",
                "prompt_source": "synthetic",
                "mean_accepted_drafts": 0.90,
                "prefill_tok_per_s": 5757.0,
                "decode_tok_per_s": 290.0,
            },
        }
        ev = bench_reg.evaluate_case(
            case_id="4b_tp1_mtp_realistic",
            payload=payload,
            baselines_doc=self.baselines,
            arch="sm_86",
            max_regression_pct=10.0,
        )
        self.assertFalse(ev.passed)
        joined_inv = "\n".join(ev.invariant_failures)
        self.assertIn("expected prompt_source='realistic', got 'synthetic'", joined_inv)
        self.assertIn("expected decode.cuda_graph=True", joined_inv)
        failed_metrics = {m.metric for m in ev.metrics if not m.passed}
        self.assertIn("decode_tok_per_s", failed_metrics)
        self.assertIn("mean_accepted_drafts", failed_metrics)

    def test_render_markdown_report_and_cli_input_mode(self) -> None:
        payload = {
            "tp": 1,
            "cuda_graph": True,
            "speculative": "mtp",
            "prompt_source": "realistic",
            "verify_rounds": 24,
            "mean_accepted_drafts": 1.65,
            "prefill_tok_per_s": 5757.3,
            "decode_tok_per_s": 394.0,
        }
        with tempfile.TemporaryDirectory() as tmp:
            json_path = pathlib.Path(tmp) / "mtp_real.json"
            md_path = pathlib.Path(tmp) / "report.md"
            import json

            json_path.write_text(json.dumps(payload), encoding="utf-8")
            rc = bench_reg.main(
                [
                    "--arch",
                    "sm_86",
                    "--input",
                    f"4b_tp1_mtp_realistic={json_path}",
                    "--markdown-out",
                    str(md_path),
                ]
            )
            self.assertEqual(rc, 0)
            md = md_path.read_text(encoding="utf-8")
            self.assertIn("`rtx_3090_ti`", md)
            self.assertIn("`4b_tp1_mtp_realistic`", md)
            self.assertIn("MTP-3", md)
            self.assertIn("`realistic`", md)
            self.assertIn("**PASS**", md)

            rc_profile = bench_reg.main(
                [
                    "--profile",
                    "rtx_3090",
                    "--input",
                    f"4b_tp1_mtp_realistic={json_path}",
                    "--markdown-out",
                    str(md_path),
                ]
            )
            self.assertEqual(rc_profile, 0)
            self.assertIn("`rtx_3090`", md_path.read_text(encoding="utf-8"))

    def test_build_bench_command_includes_realistic_and_lora_flags(self) -> None:
        cases = self.baselines["cases"]
        cmd_real = bench_reg.build_bench_command(
            pathlib.Path("/bin/warp34"),
            cases["4b_tp1_mtp_realistic"],
            pathlib.Path("/tmp/out.json"),
        )
        self.assertIn("--realistic-prompt", cmd_real)
        self.assertIn("--speculative", cmd_real)
        self.assertIn("--out", cmd_real)
        cmd_lora = bench_reg.build_bench_command(
            pathlib.Path("/bin/warp34"),
            cases["4b_tp1_lora_cai"],
            pathlib.Path("/tmp/out_lora.json"),
        )
        self.assertIn("--active-lora", cmd_lora)
        self.assertIn("cai", cmd_lora)

    def test_speculative_cases_pin_draft_mode_with_wider_adaptive_tolerance(self) -> None:
        cases = self.baselines["cases"]
        for cid, case in cases.items():
            spec = case.get("speculative")
            if spec not in ("mtp", "dflash2"):
                self.assertNotIn("adaptive_draft", case, cid)
                continue
            self.assertIs(bool, type(case.get("adaptive_draft")), f"{cid} must pin adaptive_draft")
            tol = case.get("tolerance") or {}
            if case["adaptive_draft"]:
                # Latency-driven `k*` is a noisy process; its single-sample baseline needs room.
                self.assertGreater(tol.get("max_regression_pct", 0.0), 12.0, cid)
                self.assertGreater(tol.get("acceptance_tolerance", 0.0), 0.25, cid)
            else:
                self.assertEqual(tol, {}, f"{cid} fixed-k cases keep the tight default band")
            cmd = bench_reg.build_bench_command(
                pathlib.Path("/bin/warp34"), case, pathlib.Path("/tmp/out.json")
            )
            flag = "--adaptive-draft" if case["adaptive_draft"] else "--no-adaptive-draft"
            self.assertIn(flag, cmd, cid)
            self.assertNotIn("--adaptive-draft" if flag == "--no-adaptive-draft" else "--no-adaptive-draft", cmd, cid)
        # Every adaptive speculative case with a fixed-k twin keeps its twin aligned.
        for cid in bench_reg.QUICK_SUITE_CASES + bench_reg.FULL_SUITE_CASES:
            case = cases[cid]
            if (
                case.get("speculative") in ("mtp", "dflash2")
                and case.get("adaptive_draft")
                and (not case.get("profiles") or f"{cid}_fixed" in cases)
            ):
                twin = cases[f"{cid}_fixed"]
                self.assertFalse(twin["adaptive_draft"])
                for key in ("model", "tp", "kv_format", "stage", "prompt_len", "gen_len", "batch_size", "speculative"):
                    self.assertEqual(twin[key], case[key], f"{cid}_fixed: {key}")
                self.assertEqual(twin.get("profiles"), ["rtx_3090_ti"], "twins are baselined on one card so far")
                self.assertTrue(bench_reg.case_applies_to_profile(twin, "sm_86"))
                self.assertFalse(bench_reg.case_applies_to_profile(twin, "rtx_4090"))
                self.assertTrue(bench_reg.case_applies_to_profile(case, "rtx_4090"))
                self.assertEqual(
                    bench_reg.format_mode_label(case["speculative"], twin),
                    bench_reg.format_mode_label(case["speculative"], case).replace("(adaptive)", "(fixed k)"),
                )

    def test_evaluate_case_uses_per_case_tolerance(self) -> None:
        adaptive, fixed = "sensenova_9b_tp1_dflash2_synth", "sensenova_9b_tp1_dflash2_synth_fixed"

        def payload(base: dict) -> dict:
            return {
                "tp": 1,
                "speculative": "dflash2",
                "decode": {
                    "tp": 1,
                    "cuda_graph": True,
                    "speculative": "dflash2",
                    "prompt_source": "synthetic",
                    "verify_rounds": 30,
                    "mean_accepted_drafts": round(base["mean_accepted_drafts"] - 0.45, 4),
                    "prefill_tok_per_s": base["prefill_tok_per_s"],
                    "decode_tok_per_s": round(base["decode_tok_per_s"] * 0.84, 1),
                },
            }

        adaptive_base = self.baselines["cases"][adaptive]["hardware"]["rtx_3090_ti"]
        fixed_base = self.baselines["cases"][fixed]["hardware"]["rtx_3090_ti"]
        # 16% below baseline with 0.45 fewer accepted drafts: inside the adaptive band (20% / 0.5) ...
        self.assertTrue(bench_reg.evaluate_case(adaptive, payload(adaptive_base), self.baselines, "sm_86").passed)
        # ... but outside the fixed-k twin's default band (12% / 0.25).
        ev = bench_reg.evaluate_case(fixed, payload(fixed_base), self.baselines, "sm_86")
        self.assertFalse(ev.passed)
        self.assertEqual(
            {m.metric for m in ev.metrics if not m.passed},
            {"decode_tok_per_s", "mean_accepted_drafts"},
        )
        # A 10% dip passes both: the adaptive band is wider, not a free pass for real regressions.
        near = payload(fixed_base)
        near["decode"]["decode_tok_per_s"] = round(fixed_base["decode_tok_per_s"] * 0.90, 1)
        near["decode"]["mean_accepted_drafts"] = fixed_base["mean_accepted_drafts"] - 0.2
        ev_fixed = bench_reg.evaluate_case(fixed, near, self.baselines, "sm_86")
        ev_adapt = bench_reg.evaluate_case(adaptive, near, self.baselines, "sm_86")
        self.assertTrue(ev_fixed.passed)
        self.assertTrue(ev_adapt.passed)
        # Explicit CLI/caller override takes precedence over per-case tolerance.
        ev_tight = bench_reg.evaluate_case(
            adaptive, near, self.baselines, "sm_86", max_regression_pct=5.0
        )
        self.assertFalse(ev_tight.passed)
        self.assertEqual(ev_tight.max_regression_pct, 5.0)
        # Mixed-band report header reflects the effective range, not a single ignored number.
        md = bench_reg.render_markdown_report([ev_fixed, ev_adapt], "rtx_3090_ti")
        self.assertIn("max regression `12.0%–20.0%`", md)
        # Profile scoping normalizes both sides so aliases match canonical profiles.
        self.assertTrue(bench_reg.case_applies_to_profile({"profiles": ["sm_86"]}, "rtx_3090_ti"))
        self.assertFalse(bench_reg.case_applies_to_profile({"profiles": ["sm_86"]}, "rtx_4090"))

    def test_multi_card_baselines_cover_all_three_profiles(self) -> None:
        cases = self.baselines["cases"]
        for cid in bench_reg.FULL_SUITE_CASES:
            hw = cases[cid]["hardware"]
            required = tuple(cases[cid].get("profiles") or ("rtx_3090_ti", "rtx_3090", "rtx_4090"))
            for profile in required:
                self.assertIn(profile, hw, f"{cid} missing {profile} baseline")
                primary_metric = (
                    "scheduler_aggregate_decode_tok_per_s"
                    if cases[cid].get("stage") == "scheduler"
                    else "decode_tok_per_s"
                )
                self.assertGreater(hw[profile][primary_metric], 0.0)
                self.assertIn("gpu_label", hw[profile])
            if "rtx_3090" in required and "rtx_3090_ti" in required:
                # rtx_3090 must track the exact same metric set as rtx_3090_ti
                ti_metrics = {k for k in hw["rtx_3090_ti"] if k not in ("gpu_label", "note")}
                r3090_metrics = {k for k in hw["rtx_3090"] if k not in ("gpu_label", "note")}
                self.assertEqual(r3090_metrics, ti_metrics, f"{cid} rtx_3090 metric mismatch")
            self.assertNotIn("sm_80", hw, f"{cid} should not carry dropped sm_80 baseline")
            self.assertNotIn("sm_86", hw, f"{cid} should use per-card profile keys")
            self.assertNotIn("sm_89", hw, f"{cid} should use per-card profile keys")
        self.assertIn("rtx_3090_ti", cases["4b_tp1_lora_cai"]["hardware"])


if __name__ == "__main__":
    unittest.main()
