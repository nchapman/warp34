import pathlib
import sys
import unittest

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT / "tools"))

import check_serving_matrix as sm  # noqa: E402


class ServingMatrixTests(unittest.TestCase):
    def test_default_matrix_covers_all_kv_formats_and_topologies(self) -> None:
        cases = sm.build_default_cases(include_qwen4=True)
        kv_formats = {c.kv_format for c in cases}
        self.assertEqual(kv_formats, {"fp16", "q8_0", "tq4", "tq4_all"})

        topos = {(c.tp, c.dp) for c in cases}
        self.assertIn((1, 1), topos)
        self.assertIn((2, 1), topos)
        self.assertIn((1, 2), topos)

        all_checks = {chk for c in cases for chk in c.checks}
        for required in (
            "prefix_reuse",
            "concurrent_prefix_reuse",
            "host_kv_swap",
            "json_schema",
            "tool_call",
            "vision",
            "disconnect",
            "dp2_burst_perf",
        ):
            self.assertIn(required, all_checks)

        # Flagship Qwen4-35B-A3B DP=2 covers plain, mtp, and dflash2 side-by-side.
        qwen4_dp2 = {c.case_id: c for c in cases if c.case_id.startswith("qwen4_35b_dp2_")}
        self.assertEqual(set(qwen4_dp2.keys()), {"qwen4_35b_dp2_plain", "qwen4_35b_dp2_mtp", "qwen4_35b_dp2_dflash2"})
        self.assertIsNone(qwen4_dp2["qwen4_35b_dp2_plain"].speculative)
        self.assertEqual(qwen4_dp2["qwen4_35b_dp2_mtp"].speculative, "mtp")
        self.assertEqual(qwen4_dp2["qwen4_35b_dp2_dflash2"].speculative, "dflash2")

        # Tiered MoE offload cases under --max-vram (12g plain + 12g mtp + 8g dflash2).
        offload = {c.case_id: c for c in cases if c.max_vram is not None}
        self.assertEqual(
            set(offload.keys()),
            {
                "qwen4_35b_tp1_offload_12g_plain",
                "qwen4_35b_tp1_offload_12g_mtp",
                "qwen4_35b_tp1_offload_8g_dflash2",
            },
        )
        self.assertEqual(offload["qwen4_35b_tp1_offload_12g_plain"].max_vram, "12g")
        self.assertEqual(offload["qwen4_35b_tp1_offload_12g_mtp"].max_vram, "12g")
        self.assertEqual(offload["qwen4_35b_tp1_offload_8g_dflash2"].max_vram, "8g")

    def test_build_serve_command_wires_flags_correctly(self) -> None:
        case = sm.MatrixCase(
            case_id="qwen4_35b_dp2_dflash2",
            model="nchapman/Qwen4-35B-A3B-W4A16-HGPTQ",
            tp=1,
            dp=2,
            kv_format="tq4",
            speculative="dflash2",
            draft_model="nchapman/Qwen4-35B-A3B-Dflash2-W4A16-HGPTQ",
            max_model_len=262144,
            max_vram="12g",
        )
        cmd = sm.build_serve_command(case, warp34_bin=pathlib.Path("/bin/warp34"), port=18080, offline=True)
        self.assertEqual(cmd[:3], ["/bin/warp34", "serve", "--model"])
        self.assertIn("--dp", cmd)
        self.assertIn("2", cmd)
        self.assertIn("--speculative", cmd)
        self.assertIn("dflash2", cmd)
        self.assertIn("--draft-model", cmd)
        self.assertIn("--max-model-len", cmd)
        self.assertIn("262144", cmd)
        self.assertIn("--max-vram", cmd)
        self.assertIn("12g", cmd)
        self.assertIn("--offline", cmd)

    def test_parse_prometheus_metrics(self) -> None:
        sample = """
        # HELP warp34_active_requests Active
        # TYPE warp34_active_requests gauge
        warp34_active_requests 0
        warp34_failed_requests_total 0
        warp34_cancelled_requests_total 2
        warp34_status{state="ready"} 1
        """
        parsed = sm.parse_prometheus_metrics(sample)
        self.assertEqual(parsed["warp34_active_requests"], 0.0)
        self.assertEqual(parsed["warp34_cancelled_requests_total"], 2.0)
        self.assertEqual(parsed['warp34_status{state="ready"}'], 1.0)

    def test_validate_cross_mode_parity_catches_mtp_or_dflash2_cliff(self) -> None:
        healthy = [
            sm.CaseResult("qwen4_35b_dp2_plain", True, burst_agg_tps=680.0),
            sm.CaseResult("qwen4_35b_dp2_mtp", True, burst_agg_tps=720.0),
            sm.CaseResult("qwen4_35b_dp2_dflash2", True, burst_agg_tps=700.0),
        ]
        self.assertEqual(sm.validate_cross_mode_parity(healthy), [])

        mtp_cliff = [
            sm.CaseResult("qwen4_35b_dp2_plain", True, burst_agg_tps=700.0),
            sm.CaseResult("qwen4_35b_dp2_mtp", True, burst_agg_tps=420.0),
            sm.CaseResult("qwen4_35b_dp2_dflash2", True, burst_agg_tps=710.0),
        ]
        failures = sm.validate_cross_mode_parity(mtp_cliff)
        self.assertEqual(len(failures), 2)
        self.assertTrue(any("qwen4_35b_dp2_mtp" in f for f in failures))
        self.assertTrue(any("spread" in f for f in failures))


if __name__ == "__main__":
    unittest.main()
