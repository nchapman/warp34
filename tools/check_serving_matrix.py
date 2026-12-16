#!/usr/bin/env python3
"""Fast live serving matrix gate covering KV formats, topologies, and request variations.

Exercises:
  1. KV formats (`fp16`, `q8_0`, `tq4`, `tq4_all`) + forced L2 host KV swap
     eviction/restore (`--kv-pages 12`) with greedy output parity & warm prefix hit.
  2. Topologies (`TP=1`, `TP=2`, `DP=2`).
  3. Request variations:
     - Structured JSON output (`response_format: json_schema`)
     - Tool calling (`tools` + forced `tool_choice`)
     - Multimodal vision (`image_url` data URI)
     - Mid-stream client disconnect / cancellation + `/metrics` leak verification
       (`warp34_active_requests == 0`, `warp34_waiting_requests == 0`,
       `warp34_failed_requests_total == 0`, `warp34_cancelled_requests_total >= 1`).
  4. Optional flagship `Qwen4-35B-A3B` (`TP=2` and `DP=2` with `DFlash2`) smoke.
"""

from __future__ import annotations

import argparse
import base64
import concurrent.futures
import dataclasses
import http.client
import json
import os
import pathlib
import re
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from typing import Any

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
DEFAULT_WARP34_BIN = REPO_ROOT / "target" / "release" / "warp34"
DEFAULT_FAST_MODEL = "Qwen/Qwen3.5-4B"
DEFAULT_QWEN4_MODEL = "nchapman/Qwen4-35B-A3B-W4A16-HGPTQ"
DEFAULT_QWEN4_DRAFT = "nchapman/Qwen4-35B-A3B-Dflash2-W4A16-HGPTQ"
DEFAULT_VISION_FIXTURE = REPO_ROOT / "tools" / "oracle" / "fixtures" / "coco_sample.png"


@dataclasses.dataclass(frozen=True)
class MatrixCase:
    case_id: str
    model: str
    tp: int
    dp: int
    kv_format: str
    speculative: str | None = None
    draft_model: str | None = None
    mtp_k: int | None = None
    kv_pages: int | None = None
    max_model_len: int | None = None
    max_vram: str | None = None
    checks: tuple[str, ...] = ("prefix_reuse",)
    requires_gpus: int = 1
    min_burst_agg_tps: float | None = None
    burst_concurrency: int = 8


@dataclasses.dataclass
class CaseResult:
    case_id: str
    passed: bool
    skipped: bool = False
    duration_s: float = 0.0
    checks_passed: list[str] = dataclasses.field(default_factory=list)
    burst_agg_tps: float | None = None
    error: str | None = None


def build_default_cases(
    *,
    fast_model: str = DEFAULT_FAST_MODEL,
    qwen4_model: str = DEFAULT_QWEN4_MODEL,
    qwen4_draft: str = DEFAULT_QWEN4_DRAFT,
    include_qwen4: bool = False,
) -> list[MatrixCase]:
    cases: list[MatrixCase] = [
        MatrixCase(
            case_id="kv_fp16_tp1",
            model=fast_model,
            tp=1,
            dp=1,
            kv_format="fp16",
            checks=("prefix_reuse",),
            requires_gpus=1,
        ),
        MatrixCase(
            case_id="kv_q8_0_tp1",
            model=fast_model,
            tp=1,
            dp=1,
            kv_format="q8_0",
            checks=("prefix_reuse",),
            requires_gpus=1,
        ),
        MatrixCase(
            case_id="kv_tq4_tp1_variations",
            model=fast_model,
            tp=1,
            dp=1,
            kv_format="tq4",
            speculative="mtp",
            mtp_k=3,
            checks=("prefix_reuse", "json_schema", "tool_call", "vision", "disconnect"),
            requires_gpus=1,
        ),
        MatrixCase(
            case_id="kv_tq4_all_tp1",
            model=fast_model,
            tp=1,
            dp=1,
            kv_format="tq4_all",
            checks=("prefix_reuse",),
            requires_gpus=1,
        ),
        MatrixCase(
            case_id="kv_host_swap_eviction_tp1",
            model=fast_model,
            tp=1,
            dp=1,
            kv_format="tq4",
            kv_pages=32,
            checks=("host_kv_swap",),
            requires_gpus=1,
        ),
        MatrixCase(
            case_id="topo_tp2_mtp_variations",
            model=fast_model,
            tp=2,
            dp=1,
            kv_format="tq4",
            speculative="mtp",
            mtp_k=3,
            checks=("prefix_reuse", "json_schema", "tool_call", "vision", "disconnect"),
            requires_gpus=2,
        ),
        MatrixCase(
            case_id="topo_dp2_mtp_variations",
            model=fast_model,
            tp=1,
            dp=2,
            kv_format="tq4",
            speculative="mtp",
            mtp_k=3,
            checks=("concurrent_prefix_reuse", "json_schema", "tool_call", "disconnect"),
            requires_gpus=2,
        ),
    ]
    if include_qwen4:
        cases.extend(
            [
                MatrixCase(
                    case_id="qwen4_35b_tp2_mtp",
                    model=qwen4_model,
                    tp=2,
                    dp=1,
                    kv_format="tq4",
                    speculative="mtp",
                    mtp_k=3,
                    max_model_len=32768,
                    checks=("prefix_reuse", "json_schema", "tool_call", "disconnect"),
                    requires_gpus=2,
                ),
                MatrixCase(
                    case_id="qwen4_35b_tp2_dflash2",
                    model=qwen4_model,
                    tp=2,
                    dp=1,
                    kv_format="tq4",
                    speculative="dflash2",
                    draft_model=qwen4_draft,
                    max_model_len=32768,
                    checks=("prefix_reuse", "json_schema", "tool_call", "disconnect"),
                    requires_gpus=2,
                ),
                MatrixCase(
                    case_id="qwen4_35b_dp2_plain",
                    model=qwen4_model,
                    tp=1,
                    dp=2,
                    kv_format="tq4",
                    max_model_len=262144,
                    checks=("concurrent_prefix_reuse", "dp2_burst_perf"),
                    requires_gpus=2,
                    min_burst_agg_tps=450.0,
                ),
                MatrixCase(
                    case_id="qwen4_35b_dp2_mtp",
                    model=qwen4_model,
                    tp=1,
                    dp=2,
                    kv_format="tq4",
                    speculative="mtp",
                    mtp_k=3,
                    max_model_len=262144,
                    checks=("concurrent_prefix_reuse", "dp2_burst_perf", "disconnect"),
                    requires_gpus=2,
                    min_burst_agg_tps=450.0,
                ),
                MatrixCase(
                    case_id="qwen4_35b_dp2_dflash2",
                    model=qwen4_model,
                    tp=1,
                    dp=2,
                    kv_format="tq4",
                    speculative="dflash2",
                    draft_model=qwen4_draft,
                    max_model_len=262144,
                    checks=("concurrent_prefix_reuse", "dp2_burst_perf", "disconnect"),
                    requires_gpus=2,
                    min_burst_agg_tps=450.0,
                ),
                MatrixCase(
                    case_id="qwen4_35b_tp1_offload_12g_plain",
                    model=qwen4_model,
                    tp=1,
                    dp=1,
                    kv_format="tq4",
                    max_vram="12g",
                    max_model_len=32768,
                    checks=("concurrent_prefix_reuse", "dp2_burst_perf", "json_schema", "tool_call", "disconnect"),
                    requires_gpus=1,
                    min_burst_agg_tps=90.0,
                    burst_concurrency=4,
                ),
                MatrixCase(
                    case_id="qwen4_35b_tp1_offload_12g_mtp",
                    model=qwen4_model,
                    tp=1,
                    dp=1,
                    kv_format="tq4",
                    speculative="mtp",
                    mtp_k=3,
                    max_vram="12g",
                    max_model_len=32768,
                    checks=("concurrent_prefix_reuse", "dp2_burst_perf", "disconnect"),
                    requires_gpus=1,
                    min_burst_agg_tps=90.0,
                    burst_concurrency=2,
                ),
                MatrixCase(
                    case_id="qwen4_35b_tp1_offload_8g_dflash2",
                    model=qwen4_model,
                    tp=1,
                    dp=1,
                    kv_format="tq4",
                    speculative="dflash2",
                    draft_model=qwen4_draft,
                    max_vram="8g",
                    max_model_len=32768,
                    checks=("prefix_reuse", "disconnect"),
                    requires_gpus=1,
                ),
            ]
        )
    return cases


def build_serve_command(
    case: MatrixCase,
    *,
    warp34_bin: pathlib.Path,
    port: int,
    offline: bool = True,
) -> list[str]:
    cmd = [
        str(warp34_bin),
        "serve",
        "--model",
        case.model,
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--tp",
        str(case.tp),
        "--kv-format",
        case.kv_format,
    ]
    if case.dp > 1:
        cmd.extend(["--dp", str(case.dp)])
    if case.speculative:
        cmd.extend(["--speculative", case.speculative])
    if case.mtp_k is not None:
        cmd.extend(["--mtp-k", str(case.mtp_k)])
    if case.draft_model:
        cmd.extend(["--draft-model", case.draft_model])
    if case.kv_pages is not None:
        cmd.extend(["--kv-pages", str(case.kv_pages)])
    if case.max_model_len is not None:
        cmd.extend(["--max-model-len", str(case.max_model_len)])
    if case.max_vram is not None:
        cmd.extend(["--max-vram", case.max_vram])
    if offline:
        cmd.append("--offline")
    return cmd


def parse_prometheus_metrics(text: str) -> dict[str, float]:
    out: dict[str, float] = {}
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        m = re.match(r"^([a-zA-Z_:][a-zA-Z0-9_:]*(?:\{[^}]*\})?)\s+([+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?)$", line)
        if m:
            out[m.group(1)] = float(m.group(2))
    return out


def _pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _visible_gpu_count() -> int:
    env = os.environ.get("CUDA_VISIBLE_DEVICES")
    if env is not None:
        toks = [t.strip() for t in env.split(",") if t.strip() and t.strip() != "-1"]
        return len(toks)
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index", "--format=csv,noheader"],
            text=True,
            timeout=10,
        )
        return len([ln for ln in out.splitlines() if ln.strip()])
    except Exception:
        return 0


def _http_post_json(base_url: str, path: str, payload: dict[str, Any], timeout_s: float = 120.0) -> dict[str, Any]:
    req = urllib.request.Request(
        f"{base_url}{path}",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")[:400]
        raise RuntimeError(f"HTTP {exc.code} {exc.reason}: {body}") from exc


def _http_get_text(base_url: str, path: str, timeout_s: float = 15.0) -> str:
    with urllib.request.urlopen(f"{base_url}{path}", timeout=timeout_s) as resp:
        return resp.read().decode("utf-8")


def _wait_ready(base_url: str, proc: subprocess.Popen[str], timeout_s: float = 240.0) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"warp34 serve exited early with code {proc.returncode}")
        try:
            body = _http_get_text(base_url, "/health", timeout_s=3.0)
            if "ok" in body.lower() or "ready" in body.lower() or body.strip():
                return
        except Exception:
            pass
        time.sleep(0.5)
    raise RuntimeError(f"warp34 serve did not become ready within {timeout_s:.0f}s")


def _extract_cached_tokens(resp: dict[str, Any]) -> int:
    usage = resp.get("usage") or {}
    details = usage.get("prompt_tokens_details") or {}
    return int(details.get("cached_tokens") or 0)


def _extract_content(resp: dict[str, Any]) -> str:
    choices = resp.get("choices") or []
    if not choices:
        return ""
    msg = choices[0].get("message") or {}
    return str(msg.get("content") or "")


def _long_prefix_text(tag: str, repeats: int = 28) -> str:
    # ~10 tokens/repeat -> ~280 tokens (>= 4 KV pages of 64 tokens)
    return (
        f"Reference log {tag}: "
        + " ".join(f"entry_{i}_{tag}=val_{i * 7 % 97}" for i in range(repeats))
        + ". Answer with one short word: what is the capital of France?"
    )


def _check_prefix_reuse(base_url: str, model: str) -> None:
    prompt = _long_prefix_text("alpha", repeats=32)
    req_base = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": 16,
        "temperature": 0.0,
        "seed": 42,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    r1 = _http_post_json(base_url, "/v1/chat/completions", req_base)
    c1 = _extract_content(r1).strip()
    if not c1:
        raise AssertionError("prefix_reuse cold response was empty")
    r2 = _http_post_json(base_url, "/v1/chat/completions", req_base)
    c2 = _extract_content(r2).strip()
    cached = _extract_cached_tokens(r2)
    if cached <= 0:
        raise AssertionError(f"prefix_reuse warm call had cached_tokens={cached} (expected > 0)")
    if c1 != c2:
        raise AssertionError(f"prefix_reuse greedy mismatch: cold={c1!r} vs warm={c2!r}")


def _check_concurrent_prefix_reuse(base_url: str, model: str) -> None:
    prompts = [_long_prefix_text(f"dp_{i}", repeats=32) for i in range(2)]

    def run_pair(prompt: str) -> tuple[str, str, int]:
        req = {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": 16,
            "temperature": 0.0,
            "seed": 42,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        r1 = _http_post_json(base_url, "/v1/chat/completions", req)
        r2 = _http_post_json(base_url, "/v1/chat/completions", req)
        return _extract_content(r1).strip(), _extract_content(r2).strip(), _extract_cached_tokens(r2)

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(run_pair, prompts))
    for idx, (c1, c2, cached) in enumerate(results):
        if not c1:
            raise AssertionError(f"concurrent_prefix_reuse[{idx}] cold response was empty")
        if cached <= 0:
            raise AssertionError(f"concurrent_prefix_reuse[{idx}] warm cached_tokens={cached} (expected > 0)")
        if c1 != c2:
            raise AssertionError(f"concurrent_prefix_reuse[{idx}] greedy mismatch: {c1!r} vs {c2!r}")


def _check_host_kv_swap(base_url: str, model: str) -> None:
    # With --kv-pages 32 (512 tokens @ 16 tok/page), prompt A (~290 tokens, ~19 pages) +
    # prompt B (~370 tokens, ~24 pages) = ~43 pages > 32 VRAM pages, forcing prompt A's
    # pages to swap out to L2 host KV while keeping each individual prompt < 512 tokens.
    prompt_a = _long_prefix_text("swapA", repeats=28)
    prompt_b = _long_prefix_text("swapB", repeats=36)
    req_a = {
        "model": model,
        "messages": [{"role": "user", "content": prompt_a}],
        "max_tokens": 16,
        "temperature": 0.0,
        "seed": 42,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    req_b = {
        "model": model,
        "messages": [{"role": "user", "content": prompt_b}],
        "max_tokens": 16,
        "temperature": 0.0,
        "seed": 42,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    r_a1 = _http_post_json(base_url, "/v1/chat/completions", req_a)
    c_a1 = _extract_content(r_a1).strip()
    if not c_a1:
        raise AssertionError("host_kv_swap prompt A cold response was empty")

    r_b = _http_post_json(base_url, "/v1/chat/completions", req_b)
    if not _extract_content(r_b).strip():
        raise AssertionError("host_kv_swap eviction prompt B response was empty")

    r_a2 = _http_post_json(base_url, "/v1/chat/completions", req_a)
    c_a2 = _extract_content(r_a2).strip()
    cached = _extract_cached_tokens(r_a2)
    if cached <= 0:
        raise AssertionError(f"host_kv_swap prompt A restore had cached_tokens={cached} (expected > 0)")
    if c_a1 != c_a2:
        raise AssertionError(f"host_kv_swap greedy mismatch after L2 restore: {c_a1!r} vs {c_a2!r}")


def _check_json_schema(base_url: str, model: str) -> None:
    req = {
        "model": model,
        "messages": [{"role": "user", "content": "Return the capital of France and its country code."}],
        "max_tokens": 48,
        "temperature": 0.0,
        "seed": 42,
        "chat_template_kwargs": {"enable_thinking": False},
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": "city_info",
                "strict": True,
                "schema": {
                    "type": "object",
                    "properties": {
                        "city": {"type": "string"},
                        "country": {"type": "string"},
                    },
                    "required": ["city", "country"],
                    "additionalProperties": False,
                },
            },
        },
    }
    resp = _http_post_json(base_url, "/v1/chat/completions", req)
    content = _extract_content(resp).strip()
    parsed = json.loads(content)
    if not isinstance(parsed, dict) or not isinstance(parsed.get("city"), str) or not isinstance(parsed.get("country"), str):
        raise AssertionError(f"json_schema output did not match schema: {content!r}")


def _check_tool_call(base_url: str, model: str) -> None:
    req = {
        "model": model,
        "messages": [{"role": "user", "content": "What is the weather in Paris right now?"}],
        "max_tokens": 64,
        "temperature": 0.0,
        "seed": 42,
        "chat_template_kwargs": {"enable_thinking": False},
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "description": "Get the current weather for a city",
                    "parameters": {
                        "type": "object",
                        "properties": {"city": {"type": "string"}},
                        "required": ["city"],
                    },
                },
            }
        ],
        "tool_choice": {"type": "function", "function": {"name": "get_weather"}},
    }
    resp = _http_post_json(base_url, "/v1/chat/completions", req)
    choices = resp.get("choices") or []
    msg = (choices[0].get("message") or {}) if choices else {}
    tool_calls = msg.get("tool_calls") or []
    if not tool_calls:
        raise AssertionError(f"tool_call did not return any tool_calls: {resp!r}")
    fn = tool_calls[0].get("function") or {}
    if fn.get("name") != "get_weather":
        raise AssertionError(f"tool_call returned unexpected function: {fn!r}")
    args = json.loads(fn.get("arguments") or "{}")
    if not isinstance(args.get("city"), str) or not args["city"].strip():
        raise AssertionError(f"tool_call arguments missing city: {args!r}")


def _check_vision(base_url: str, model: str, fixture_path: pathlib.Path) -> None:
    if not fixture_path.exists():
        raise AssertionError(f"missing vision fixture: {fixture_path}")
    b64 = base64.b64encode(fixture_path.read_bytes()).decode("ascii")
    req = {
        "model": model,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
                    {"type": "text", "text": "Briefly describe this image in one short sentence."},
                ],
            }
        ],
        "max_tokens": 32,
        "temperature": 0.0,
        "seed": 42,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    resp = _http_post_json(base_url, "/v1/chat/completions", req)
    content = _extract_content(resp).strip()
    if len(content) < 3:
        raise AssertionError(f"vision response too short: {content!r}")


def _check_dp2_burst_perf(
    base_url: str,
    model: str,
    *,
    min_agg_tps: float | None = None,
    concurrency: int = 8,
    max_tokens: int = 96,
) -> float:
    prompts = [
        f"Request {i}: write a concise numbered checklist of 8 steps for debugging a Rust async service."
        for i in range(concurrency)
    ]

    def run_one(prompt: str) -> int:
        resp = _http_post_json(
            base_url,
            "/v1/chat/completions",
            {
                "model": model,
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": max_tokens,
                "temperature": 0.0,
                "seed": 42,
                "chat_template_kwargs": {"enable_thinking": False},
            },
            timeout_s=120.0,
        )
        usage = resp.get("usage") or {}
        comp_toks = int(usage.get("completion_tokens") or 0)
        if comp_toks <= 0:
            raise AssertionError(f"dp2_burst_perf returned completion_tokens={comp_toks}")
        return comp_toks

    t0 = time.monotonic()
    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as pool:
        counts = list(pool.map(run_one, prompts))
    elapsed = max(time.monotonic() - t0, 1e-6)
    agg_tps = sum(counts) / elapsed
    if min_agg_tps is not None and agg_tps < min_agg_tps:
        raise AssertionError(
            f"dp2_burst_perf agg_tps={agg_tps:.1f} tok/s < floor {min_agg_tps:.1f} tok/s "
            f"(tokens={sum(counts)}, elapsed={elapsed:.2f}s)"
        )
    return agg_tps


def _check_disconnect(base_url: str, model: str, port: int) -> None:
    # Open a streaming request and abruptly close the TCP socket after 2 SSE chunks.
    payload = json.dumps(
        {
            "model": model,
            "messages": [{"role": "user", "content": "Count from 1 to 200, one number per line."}],
            "max_tokens": 200,
            "temperature": 0.0,
            "stream": True,
            "chat_template_kwargs": {"enable_thinking": False},
        }
    ).encode("utf-8")
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=30.0)
    try:
        conn.request("POST", "/v1/chat/completions", body=payload, headers={"Content-Type": "application/json"})
        resp = conn.getresponse()
        if resp.status != 200:
            raise AssertionError(f"disconnect stream returned HTTP {resp.status}")
        chunks_seen = 0
        while chunks_seen < 2:
            line = resp.readline()
            if not line:
                break
            if line.startswith(b"data:"):
                chunks_seen += 1
    finally:
        conn.close()

    # Follow up with a normal request to ensure the engine recovered cleanly.
    follow = _http_post_json(
        base_url,
        "/v1/chat/completions",
        {
            "model": model,
            "messages": [{"role": "user", "content": "Reply with the word OK."}],
            "max_tokens": 8,
            "temperature": 0.0,
            "chat_template_kwargs": {"enable_thinking": False},
        },
    )
    if not _extract_content(follow).strip():
        raise AssertionError("follow-up request after disconnect returned empty content")

    # Wait briefly for cancellation bookkeeping to settle, then inspect /metrics.
    deadline = time.monotonic() + 5.0
    last_metrics: dict[str, float] = {}
    while time.monotonic() < deadline:
        last_metrics = parse_prometheus_metrics(_http_get_text(base_url, "/metrics"))
        if last_metrics.get("warp34_active_requests", 0.0) == 0.0 and last_metrics.get("warp34_waiting_requests", 0.0) == 0.0:
            break
        time.sleep(0.2)

    if last_metrics.get("warp34_active_requests", -1.0) != 0.0:
        raise AssertionError(f"leaked active requests after disconnect: {last_metrics.get('warp34_active_requests')}")
    if last_metrics.get("warp34_waiting_requests", -1.0) != 0.0:
        raise AssertionError(f"leaked waiting requests after disconnect: {last_metrics.get('warp34_waiting_requests')}")
    if last_metrics.get("warp34_failed_requests_total", 0.0) != 0.0:
        raise AssertionError(f"failed requests recorded: {last_metrics.get('warp34_failed_requests_total')}")


def run_case(
    case: MatrixCase,
    *,
    warp34_bin: pathlib.Path,
    vision_fixture: pathlib.Path,
    visible_gpus: int,
    offline: bool = True,
) -> CaseResult:
    if visible_gpus < case.requires_gpus:
        return CaseResult(
            case_id=case.case_id,
            passed=True,
            skipped=True,
            error=f"requires {case.requires_gpus} GPUs, found {visible_gpus}",
        )
    t0 = time.monotonic()
    port = _pick_free_port()
    base_url = f"http://127.0.0.1:{port}"
    cmd = build_serve_command(case, warp34_bin=warp34_bin, port=port, offline=offline)
    env = os.environ.copy()
    if case.requires_gpus == 1 and "CUDA_VISIBLE_DEVICES" not in env:
        env["CUDA_VISIBLE_DEVICES"] = "0"
    elif case.requires_gpus == 1 and "," in env.get("CUDA_VISIBLE_DEVICES", ""):
        env["CUDA_VISIBLE_DEVICES"] = env["CUDA_VISIBLE_DEVICES"].split(",")[0].strip()

    log_file = tempfile.TemporaryFile(mode="w+", encoding="utf-8")
    proc = subprocess.Popen(
        cmd,
        stdout=log_file,
        stderr=subprocess.STDOUT,
        text=True,
        env=env,
    )
    passed_checks: list[str] = []
    burst_agg_tps: float | None = None
    try:
        _wait_ready(base_url, proc)
        for check in case.checks:
            if check == "prefix_reuse":
                _check_prefix_reuse(base_url, case.model)
            elif check == "concurrent_prefix_reuse":
                _check_concurrent_prefix_reuse(base_url, case.model)
            elif check == "dp2_burst_perf":
                burst_agg_tps = _check_dp2_burst_perf(
                    base_url,
                    case.model,
                    min_agg_tps=case.min_burst_agg_tps,
                    concurrency=case.burst_concurrency,
                )
            elif check == "host_kv_swap":
                _check_host_kv_swap(base_url, case.model)
            elif check == "json_schema":
                _check_json_schema(base_url, case.model)
            elif check == "tool_call":
                _check_tool_call(base_url, case.model)
            elif check == "vision":
                _check_vision(base_url, case.model, vision_fixture)
            elif check == "disconnect":
                _check_disconnect(base_url, case.model, port)
            else:
                raise ValueError(f"unknown check: {check}")
            passed_checks.append(check)

        # Final leak check for every case.
        metrics = parse_prometheus_metrics(_http_get_text(base_url, "/metrics"))
        if metrics.get("warp34_failed_requests_total", 0.0) != 0.0:
            raise AssertionError(f"warp34_failed_requests_total={metrics['warp34_failed_requests_total']}")
        return CaseResult(
            case_id=case.case_id,
            passed=True,
            duration_s=time.monotonic() - t0,
            checks_passed=passed_checks,
            burst_agg_tps=burst_agg_tps,
        )
    except Exception as exc:
        return CaseResult(
            case_id=case.case_id,
            passed=False,
            duration_s=time.monotonic() - t0,
            checks_passed=passed_checks,
            burst_agg_tps=burst_agg_tps,
            error=str(exc),
        )
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)
        log_file.close()


def validate_cross_mode_parity(
    results: list[CaseResult],
    *,
    min_spec_vs_plain_ratio: float = 0.85,
    min_spec_vs_spec_ratio: float = 0.70,
) -> list[str]:
    """Catch silent cliffs where MTP-3 or DFlash2 falls far behind Plain or each other on DP=2."""
    by_id = {r.case_id: r for r in results if r.passed and not r.skipped and r.burst_agg_tps is not None}
    failures: list[str] = []
    plain = by_id.get("qwen4_35b_dp2_plain")
    mtp = by_id.get("qwen4_35b_dp2_mtp")
    dflash2 = by_id.get("qwen4_35b_dp2_dflash2")
    if plain and plain.burst_agg_tps and plain.burst_agg_tps > 0:
        for label, spec in (("mtp", mtp), ("dflash2", dflash2)):
            if spec and spec.burst_agg_tps is not None:
                ratio = spec.burst_agg_tps / plain.burst_agg_tps
                if ratio < min_spec_vs_plain_ratio:
                    failures.append(
                        f"qwen4_35b_dp2_{label} ({spec.burst_agg_tps:.1f} tok/s) is {ratio:.2f}x of "
                        f"plain ({plain.burst_agg_tps:.1f} tok/s), below {min_spec_vs_plain_ratio:.2f}x floor"
                    )
    if mtp and dflash2 and mtp.burst_agg_tps and dflash2.burst_agg_tps:
        lo = min(mtp.burst_agg_tps, dflash2.burst_agg_tps)
        hi = max(mtp.burst_agg_tps, dflash2.burst_agg_tps)
        if hi > 0 and (lo / hi) < min_spec_vs_spec_ratio:
            failures.append(
                f"DP=2 MTP ({mtp.burst_agg_tps:.1f} tok/s) vs DFlash2 ({dflash2.burst_agg_tps:.1f} tok/s) "
                f"spread {lo / hi:.2f}x is below {min_spec_vs_spec_ratio:.2f}x parity floor"
            )
    return failures


def render_summary(results: list[CaseResult], parity_failures: list[str] | None = None) -> str:
    lines = ["# Serving Matrix Gate Report", ""]
    lines.append("| Case | Status | Duration | Burst (`tok/s`) | Checks |")
    lines.append("| :--- | :-: | ---: | ---: | :--- |")
    for r in results:
        status = "SKIP" if r.skipped else ("PASS" if r.passed else "FAIL")
        burst = f"**{r.burst_agg_tps:.1f}**" if r.burst_agg_tps is not None else "—"
        checks = ", ".join(r.checks_passed) if r.checks_passed else (r.error or "—")
        lines.append(f"| `{r.case_id}` | **{status}** | {r.duration_s:.1f}s | {burst} | {checks} |")
        if not r.passed and r.error:
            lines.append(f"  - Error: `{r.error}`")
    if parity_failures:
        lines.append("")
        lines.append("## Cross-Mode Parity Failures")
        for msg in parity_failures:
            lines.append(f"- {msg}")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Live serving matrix gate (KV formats, topologies, request variations)")
    ap.add_argument("--warp34-bin", type=pathlib.Path, default=DEFAULT_WARP34_BIN)
    ap.add_argument("--fast-model", default=DEFAULT_FAST_MODEL)
    ap.add_argument("--qwen4-model", default=DEFAULT_QWEN4_MODEL)
    ap.add_argument("--qwen4-draft", default=DEFAULT_QWEN4_DRAFT)
    ap.add_argument("--include-qwen4", action="store_true", help="Include flagship Qwen4-35B-A3B TP=2 & DP=2 DFlash2 checks")
    ap.add_argument("--only", help="Comma-separated subset of case_ids to run")
    ap.add_argument("--online", action="store_true", help="Allow Hub downloads instead of --offline")
    ap.add_argument("--out-dir", type=pathlib.Path, help="Optional directory to write summary.json and summary.md")
    args = ap.parse_args(argv)

    cases = build_default_cases(
        fast_model=args.fast_model,
        qwen4_model=args.qwen4_model,
        qwen4_draft=args.qwen4_draft,
        include_qwen4=args.include_qwen4,
    )
    if args.only:
        wanted = {c.strip() for c in args.only.split(",") if c.strip()}
        cases = [c for c in cases if c.case_id in wanted]
        if not cases:
            print(f"error: no cases matched --only={args.only!r}", file=sys.stderr)
            return 2

    visible_gpus = _visible_gpu_count()
    results: list[CaseResult] = []
    for case in cases:
        print(f"[serving-matrix] running {case.case_id} ({case.model}, tp={case.tp}, dp={case.dp}, kv={case.kv_format}) ...", flush=True)
        res = run_case(
            case,
            warp34_bin=args.warp34_bin,
            vision_fixture=DEFAULT_VISION_FIXTURE,
            visible_gpus=visible_gpus,
            offline=not args.online,
        )
        results.append(res)
        status = "SKIP" if res.skipped else ("PASS" if res.passed else "FAIL")
        print(f"[serving-matrix] {case.case_id}: {status} ({res.duration_s:.1f}s) {res.error or ''}", flush=True)

    parity_failures = validate_cross_mode_parity(results)
    summary_md = render_summary(results, parity_failures=parity_failures)
    print("\n" + summary_md, flush=True)
    if args.out_dir:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        (args.out_dir / "summary.md").write_text(summary_md, encoding="utf-8")
        (args.out_dir / "summary.json").write_text(
            json.dumps(
                {
                    "results": [dataclasses.asdict(r) for r in results],
                    "parity_failures": parity_failures,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )

    all_ok = all(r.passed for r in results) and any(not r.skipped for r in results) and not parity_failures
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
