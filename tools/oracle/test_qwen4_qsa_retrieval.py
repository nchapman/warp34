import io
import json
import math
import unittest
from collections import Counter
from contextlib import redirect_stdout

from qwen4_qsa_retrieval import CASES, metrics, replay


class QsaRetrievalTests(unittest.TestCase):
    def test_mass_sums_only_whole_normalized_variants(self):
        top = [(text, math.log(p)) for text, p in [(" AMBER", .3), ("amber\n", .2),
                                                   ("amber!", .1), ("violet", .4)]]
        result = metrics("amber!", top, "amber")
        self.assertFalse(result["retrieved"])
        self.assertAlmostEqual(result["top5_color_mass"], .5)

    def setUp(self):
        self.rows = []
        self.pieces = {1: "amber", 2: "violet", 3: "Amber", 4: "Violet"}
        for case, (length, color) in CASES.items():
            i = 1 if color == "amber" else 2
            self.rows.append({"id": case, "prompt_token_ids": [i] * length, "expected_token": i,
                              "generated_token_ids": [i + 2], "top5": [[[i + 2, -1], [i, -2]]]})
        self.prompts = {r["id"]: r["prompt_token_ids"] for r in self.rows}
        self.decodes = Counter()
        self.answer = None
        self.completions = 0

    def post(self, path, body):
        if path == "/detokenize":
            ids = body["tokens"]
            if len(ids) == 1:
                self.decodes[ids[0]] += 1
                return {"text": self.pieces[ids[0]]}
            return {"text": f"larkspur-{len(ids)}-{self.pieces[ids[0]]}"}
        prompt = body["prompt"]
        if path == "/tokenize":
            return {"tokens": self.prompts[prompt]}
        self.assertEqual(path, "/v1/completions")
        self.completions += 1
        self.assertEqual(body, {"prompt": prompt, "temperature": 0, "max_tokens": 4, "logprobs": 5,
                                "ignore_eos": True, "model": "test"})
        color = prompt.split("-")[-1]
        logs = {"tokens": [self.answer or color, color], "top_logprobs": [{color: -1}, {color: 0}]}
        return {"choices": [{"logprobs": logs}]}

    def test_surface_mismatch_passes_and_piece_decodes_are_cached(self):
        with redirect_stdout(io.StringIO()) as output:
            self.assertTrue(replay(self.rows, self.post, "test"))
        first, *_, summary = map(json.loads, output.getvalue().splitlines())
        self.assertEqual(summary, {"cases": 6, "surface_matches": 0, "vllm_retrieved": 6, "warp_retrieved": 6})
        self.assertAlmostEqual(first["vllm"]["top5_color_mass"], math.exp(-1) + math.exp(-2))
        self.assertAlmostEqual(first["warp"]["top5_color_mass"], math.exp(-1))
        self.assertEqual(self.decodes, dict.fromkeys(self.pieces, 1))

    def test_only_first_generated_token_counts(self):
        self.answer = "violet"
        with redirect_stdout(io.StringIO()):
            self.assertFalse(replay(self.rows, self.post, "test"))

    def test_round_trip_failure_stops_before_completion(self):
        row = self.rows[0]
        self.prompts[row["id"]] = row["prompt_token_ids"][:-1] + [0]
        with self.assertRaisesRegex(ValueError, "round-trip"):
            replay(self.rows, self.post, "test")
        self.assertEqual(self.completions, 0)

    def test_donor_failure_is_fixture_error(self):
        row = self.rows[0]
        row["generated_token_ids"] = [2]
        with self.assertRaisesRegex(ValueError, "vLLM golden"):
            replay(self.rows, self.post, "test")

    def test_missing_case_cannot_pass(self):
        with self.assertRaisesRegex(ValueError, "one prompt for each"):
            replay(self.rows[:-1], self.post)


if __name__ == "__main__":
    unittest.main()
