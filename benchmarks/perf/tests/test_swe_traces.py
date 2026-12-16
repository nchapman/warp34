"""Unit tests for the 128K+ synthetic SWE traces fixture, tool waits, and managed runner."""

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import random
import tempfile
import threading
import unittest

import run_swe_traces as runner
from warp34perf.config import load_fixture
from warp34perf.workloads import coalesce_turns, estimate_tool_wait_s


class SweTracesTests(unittest.TestCase):
    def test_128k_gzipped_fixture_has_eight_distinct_intact_trajectories(self):
        data = load_fixture(runner.DEFAULT_FIXTURE)
        trajs = data["trajectories"]
        self.assertEqual(len(trajs), 8)
        self.assertEqual(len({t["id"] for t in trajs}), 8)
        self.assertEqual(len({t["repo"] for t in trajs}), 8)
        for t in trajs:
            self.assertEqual(t["resolved"], 1)
            self.assertIn(t["license"], {"MIT", "Apache-2.0", "BSD-2-Clause", "BSD-3-Clause", "ISC"})
            self.assertTrue(t["system"])
            self.assertTrue(t["turns"][0]["user"])
            self.assertGreaterEqual(len(t["turns"]), 50)

    def test_coalesce_turns_preserves_every_tool_in_chronological_order(self):
        turns = [{"user": "fix the bug", "tools": []}]
        for i in range(1, 40):
            turns.append(
                {
                    "user": None,
                    "tools": [
                        {
                            "name": "bash" if i % 3 == 0 else "read",
                            "arguments": {"cmd": f"step_{i}"},
                            "result": f"out_{i}" * (10 + i),
                        }
                    ],
                }
            )
        coalesced = coalesce_turns(turns, 10)
        self.assertEqual(len(coalesced), 10)
        self.assertEqual(coalesced[0]["user"], "fix the bug")
        orig_cmds = [t["arguments"]["cmd"] for turn in turns for t in turn["tools"]]
        new_cmds = [t["arguments"]["cmd"] for turn in coalesced for t in turn["tools"]]
        self.assertEqual(new_cmds, orig_cmds)
        self.assertEqual(len(coalesce_turns(turns, 1)), 1)
        self.assertIs(coalesce_turns(turns, None), turns)

    def test_estimate_tool_wait_is_deterministic_and_models_tool_classes(self):
        read_turn = {"user": None, "tools": [{"name": "read_file", "arguments": {"path": "a.py"}, "result": "ok"}]}
        pytest_turn = {"user": None, "tools": [{"name": "bash", "arguments": {"command": "pytest -q"}, "result": "ok"}]}
        r1 = estimate_tool_wait_s(read_turn, random.Random(42), scale=1.0)
        r2 = estimate_tool_wait_s(read_turn, random.Random(42), scale=1.0)
        p1 = estimate_tool_wait_s(pytest_turn, random.Random(42), scale=1.0)
        self.assertEqual(r1, r2)
        self.assertGreater(p1, r1)
        self.assertEqual(estimate_tool_wait_s(pytest_turn, random.Random(42), scale=0.0), 0.0)
        self.assertAlmostEqual(
            estimate_tool_wait_s(pytest_turn, random.Random(42), scale=0.5),
            round(p1 * 0.5, 4),
            places=3,
        )

    def test_default_workers_scales_four_for_one_gpu_and_eight_for_two(self):
        self.assertEqual(runner.default_workers_for_gpus(1, 1), 4)
        self.assertEqual(runner.default_workers_for_gpus(2, 1), 8)
        self.assertEqual(runner.default_workers_for_gpus(1, 2), 8)

    def test_summarize_run_enforces_128k_context_prefix_and_speed_gates(self):
        records = [
            {
                "session_id": 0,
                "step": 0,
                "status": "ok",
                "tool_wait_s": 0.0,
                "ttft_ms": 200.0,
                "e2e_ms": 1200.0,
                "usage": {
                    "prompt_tokens": 16000,
                    "completion_tokens": 101,
                    "prompt_tokens_details": {"cached_tokens": 0},
                },
            },
            {
                "session_id": 0,
                "step": 1,
                "status": "ok",
                "tool_wait_s": 2.5,
                "ttft_ms": 80.0,
                "e2e_ms": 1080.0,
                "usage": {
                    "prompt_tokens": 135000,
                    "completion_tokens": 101,
                    "prompt_tokens_details": {"cached_tokens": 120000},
                },
            },
        ]
        sessions = [{"session_id": 0, "status": "ok", "e2e_ms": 4800.0}]
        pass_gates = runner.GateThresholds(
            min_completed_sessions=1,
            max_errors=0,
            min_peak_prompt_tokens=131072,
            min_prefix_cache_hit_pct=70.0,
            min_stream_tps_p50=50.0,
        )
        ok_summary = runner.summarize_run(records, sessions, 5.0, pass_gates)
        self.assertTrue(ok_summary["passed"], ok_summary)
        self.assertEqual(ok_summary["peak_prompt_tokens"], 135000)
        self.assertAlmostEqual(ok_summary["total_tool_wait_s"], 2.5)
        self.assertIn("PASS", runner.render_markdown(ok_summary, {
            "model": "test", "tp": 2, "dp": 1, "speculative": "mtp",
            "workers": 8, "sessions": 8, "live_turns": 16,
            "tool_wait_scale": 1.0, "stagger_s": 1.5,
        }))

        strict_gates = runner.GateThresholds(
            min_completed_sessions=2,
            max_errors=0,
            min_peak_prompt_tokens=150000,
            min_prefix_cache_hit_pct=95.0,
            min_stream_tps_p50=200.0,
        )
        fail_summary = runner.summarize_run(records, sessions, 5.0, strict_gates)
        self.assertFalse(fail_summary["passed"])
        self.assertEqual(len(fail_summary["failures"]), 4)

    def test_run_sessions_end_to_end_against_fake_sse_server(self):
        fixture = {
            "trajectories": [
                {
                    "id": f"test:repo_{i}",
                    "system": "You are a coding agent.",
                    "turns": [
                        {"user": f"Issue {i}", "tools": []},
                        {"user": None, "tools": [{"name": "read", "arguments": {"path": "a.py"}, "result": "x = 1"}]},
                        {"user": None, "tools": [{"name": "bash", "arguments": {"cmd": "pytest"}, "result": "1 passed"}]},
                    ],
                }
                for i in range(2)
            ]
        }

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format, *args):
                return

            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                req = json.loads(self.rfile.read(length))
                prompt_toks = max(10, sum(len(str(m.get("content") or "")) for m in req["messages"]))
                cached = int(prompt_toks * 0.85) if len(req["messages"]) > 2 else 0
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                chunks = [
                    {"choices": [{"delta": {"content": "Next "}}]},
                    {"choices": [{"delta": {"content": "step."}}]},
                    {
                        "choices": [{"delta": {}, "finish_reason": "stop"}],
                        "usage": {
                            "prompt_tokens": prompt_toks,
                            "completion_tokens": 12,
                            "prompt_tokens_details": {"cached_tokens": cached},
                        },
                    },
                ]
                for c in chunks:
                    self.wfile.write(f"data: {json.dumps(c)}\n\n".encode())
                self.wfile.write(b"data: [DONE]\n\n")

        srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        port = srv.server_address[1]
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            with tempfile.TemporaryDirectory() as td:
                records, sessions, dur = runner.run_sessions(
                    base_url=f"http://127.0.0.1:{port}/v1",
                    model_id="fake-model",
                    fixture_data=fixture,
                    workers=2,
                    sessions_count=2,
                    live_turns=3,
                    max_tokens=32,
                    tool_wait_scale=0.01,
                    stagger_s=0.01,
                    timeout_s=10.0,
                    seed=34,
                    cache_mode="unique",
                    enable_thinking=False,
                    journal_path=Path(td) / "requests.jsonl",
                )
                self.assertEqual(len(sessions), 2)
                self.assertEqual(len(records), 6)
                self.assertTrue(all(r["status"] == "ok" for r in records))
                self.assertTrue(all(isinstance(r["ttft_ms"], (int, float)) for r in records))
                self.assertTrue(all(isinstance(r["e2e_ms"], (int, float)) for r in records))
                summary = runner.summarize_run(
                    records,
                    sessions,
                    dur,
                    runner.GateThresholds(
                        min_completed_sessions=2,
                        max_errors=0,
                        min_peak_prompt_tokens=1,
                        min_prefix_cache_hit_pct=50.0,
                        min_stream_tps_p50=1.0,
                    ),
                )
                self.assertTrue(summary["passed"], summary)
                self.assertIsNotNone(summary["stream_tps_p50"])
                self.assertIsNotNone(summary["cold_ttft_p50_ms"])
                self.assertIsNotNone(summary["warm_ttft_p50_ms"])
                self.assertGreater(sum(r["tool_wait_s"] for r in records), 0.0)
                self.assertGreater(dur, 0.0)
        finally:
            srv.shutdown()
            srv.server_close()

    def test_build_serve_cmd_forwards_max_vram(self):
        args = runner.parse_args([
            "--spawn-server",
            "--model", "nchapman/Qwen4-35B-A3B-W4A16-HGPTQ",
            "--tp", "1",
            "--dp", "1",
            "--speculative", "mtp",
            "--mtp-k", "3",
            "--max-vram", "12g",
            "--output", "/tmp/out",
        ])
        cmd = runner.build_serve_cmd(args, 18080)
        idx = cmd.index("--max-vram")
        self.assertEqual(cmd[idx + 1], "12g")


if __name__ == "__main__":
    unittest.main()
