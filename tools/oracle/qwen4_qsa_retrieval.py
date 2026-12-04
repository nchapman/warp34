#!/usr/bin/env python3
"""Replay the six Qwen4 QSA boundary prompts against a running warp34 server."""

import argparse
import json
import math
import sys
from functools import cache
from http.client import HTTPException
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

GOLDEN = Path(__file__).with_name("goldens") / "qwen4_35b_a3b_qsa_vllm_bf16.json"
CASES = {f"larkspur-{n}-{color}": (n, color)
         for n in (1984, 2176, 3072) for color in ("amber", "violet")}


def metrics(first, top, color):
    mass = math.fsum(math.exp(lp) for text, lp in top if text.strip().casefold() == color)
    return {"first": first, "retrieved": first.strip().casefold() == color, "top5_color_mass": mass}


def replay(rows, post, model=None):
    if sorted(row["id"] for row in rows) != sorted(CASES):
        raise ValueError("expected one prompt for each of: " + ", ".join(CASES))

    @cache
    def piece(token_id):
        return post("/detokenize", {"tokens": [token_id]})["text"]

    surface_matches = vllm_hits = warp_hits = 0
    for row in rows:
        case = row["id"]
        length, color = CASES[case]
        ids = row["prompt_token_ids"]
        if len(ids) != length:
            raise ValueError(f"{case}: expected {length} prompt tokens, got {len(ids)}")
        prompt = post("/detokenize", {"tokens": ids})["text"]
        if post("/tokenize", {"prompt": prompt})["tokens"] != ids:
            raise ValueError(f"{case}: prompt IDs did not round-trip exactly")
        # expected_token identifies the lowercase answer, not the donor's sampled ID.
        if piece(row["expected_token"]).strip().casefold() != color:
            raise ValueError(f"{case}: expected_token does not decode to {color}")
        vllm = metrics(piece(row["generated_token_ids"][0]),
                       ((piece(i), lp) for i, lp in row["top5"][0]), color)
        payload = {"prompt": prompt, "temperature": 0, "max_tokens": 4, "logprobs": 5, "ignore_eos": True}
        if model is not None:
            payload["model"] = model
        logs = post("/v1/completions", payload)["choices"][0]["logprobs"]
        warp = metrics(logs["tokens"][0], logs["top_logprobs"][0].items(), color)
        same = vllm["first"] == warp["first"]
        print(json.dumps({"case": case, "surface_match": same, "vllm": vllm, "warp": warp}), flush=True)
        surface_matches += same
        vllm_hits += vllm["retrieved"]
        warp_hits += warp["retrieved"]

    if vllm_hits != len(rows):
        raise ValueError(f"vLLM golden retrieved {vllm_hits}/{len(rows)}; fixture is not a valid retrieval reference")
    print(json.dumps({"cases": len(rows), "surface_matches": surface_matches,
                      "vllm_retrieved": vllm_hits, "warp_retrieved": warp_hits}))
    return warp_hits == len(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--golden", type=Path, default=GOLDEN)
    parser.add_argument("--base-url", default="http://localhost:8000")
    parser.add_argument("--model", help="served model name (default: server default)")
    parser.add_argument("--timeout", type=float, default=1800, help="seconds per request (default: 1800)")
    args = parser.parse_args()

    def post(path, body):
        req = Request(args.base_url.rstrip("/") + path, data=json.dumps(body).encode(),
                      headers={"Content-Type": "application/json"})
        try:
            with urlopen(req, timeout=args.timeout) as response:
                return json.load(response)
        except HTTPError as exc:
            raise ValueError(f"{path}: HTTP {exc.code}: {exc.read(1024).decode(errors='replace')}") from exc
        except (HTTPException, OSError) as exc:
            raise ValueError(f"{path}: {exc}") from exc

    try:
        return 0 if replay(json.loads(args.golden.read_text())["prompts"], post, args.model) else 1
    except (OSError, ValueError, KeyError, TypeError, IndexError) as exc:
        print(f"QSA replay failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
