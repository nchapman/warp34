from __future__ import annotations

import sys
import unittest
from pathlib import Path

TOOLS_DIR = Path(__file__).resolve().parents[1]
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import check_long_context_scaling as lcs  # noqa: E402


class TestLongContextScaling(unittest.TestCase):
    def test_realistic_prompt_grows_and_rotates_variants(self) -> None:
        p0 = lcs.build_realistic_prompt(4096, variant=0)
        p1 = lcs.build_realistic_prompt(4096, variant=1)
        self.assertGreater(len(p0), 12_000)
        self.assertNotEqual(p0[:512], p1[:512])

    def test_evaluate_regressions_passes_healthy_scaling(self) -> None:
        single = [
            lcs.BenchPoint("plain", 512, 512, 256, 40.0, 12000.0, 95.0, 0.0, 1.0, 10.5),
            lcs.BenchPoint("dflash2", 512, 512, 256, 45.0, 11000.0, 210.0, 2.5, 3.5, 16.0),
            lcs.BenchPoint("plain", 4096, 4096, 256, 250.0, 16000.0, 90.0, 0.0, 1.0, 11.1),
            lcs.BenchPoint("dflash2", 4096, 4096, 256, 260.0, 15500.0, 200.0, 2.3, 3.3, 16.5),
        ]
        batch = [
            lcs.BatchPoint("plain", 4096, 4, 4, 1024, 3.0, 340.0, 80.0, None),
            lcs.BatchPoint("dflash2", 4096, 4, 4, 1024, 1.8, 568.0, 130.0, 0.34),
        ]
        self.assertEqual(lcs.evaluate_regressions(single, batch), [])

    def test_evaluate_regressions_catches_sliding_window_accept_cliff(self) -> None:
        single = [
            lcs.BenchPoint("plain", 512, 512, 256, 40.0, 12000.0, 95.0, 0.0, 1.0, 10.5),
            lcs.BenchPoint("dflash2", 512, 512, 256, 45.0, 11000.0, 210.0, 3.0, 4.0, 16.0),
            lcs.BenchPoint("plain", 4096, 4096, 256, 250.0, 16000.0, 90.0, 0.0, 1.0, 11.1),
            lcs.BenchPoint("dflash2", 4096, 4096, 256, 260.0, 15500.0, 92.0, 0.6, 1.6, 17.0),
        ]
        failures = lcs.evaluate_regressions(single, [])
        self.assertTrue(any("[speedup:single]" in f for f in failures), failures)
        self.assertTrue(any("[accept-cliff:single]" in f for f in failures), failures)

    def test_evaluate_regressions_catches_silent_batch_plain_fallback(self) -> None:
        batch = [
            lcs.BatchPoint("dflash2", 32768, 4, 4, 1024, 5.0, 204.0, 50.0, 0.0, topology="dp2"),
        ]
        failures = lcs.evaluate_regressions([], batch)
        self.assertTrue(any("[batch-fallback:dp2" in f for f in failures), failures)

    def test_evaluate_regressions_isolates_topologies_and_catches_batch_slowdown(self) -> None:
        batch = [
            lcs.BatchPoint("plain", 4096, 4, 4, 1024, 3.0, 260.0, 65.0, None, topology="tp2"),
            lcs.BatchPoint("dflash2", 4096, 4, 4, 1024, 4.0, 180.0, 45.0, 0.30, topology="tp2"),
        ]
        failures = lcs.evaluate_regressions([], batch)
        self.assertTrue(any("[batch-slowdown:tp2" in f for f in failures), failures)

    def test_evaluate_regressions_catches_staggered_slot_starvation(self) -> None:
        batch = [
            lcs.BatchPoint(
                "plain", 4096, 4, 4, 1024, 5.0, 200.0, 50.0, None,
                topology="single", max_ttft_s=2.5, staggered=True,
            ),
            lcs.BatchPoint(
                "dflash2", 4096, 4, 4, 1024, 5.1, 198.0, 49.0, 0.31,
                topology="single", max_ttft_s=18.0, staggered=True,
            ),
        ]
        failures = lcs.evaluate_regressions([], batch)
        self.assertTrue(any("[batch-starvation:single" in f for f in failures), failures)


if __name__ == "__main__":
    unittest.main()
