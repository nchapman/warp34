#!/usr/bin/env python3
"""Long-context scaling & speculation cliff gate for warp34.

Sweeps realistic, non-repetitive Rust/CUDA source-code prompts across increasing
context lengths (default: 512, 2048, 4096, 8192, 16384, 32768) under `plain`,
`mtp`, and `dflash2` modes to expose:
  - Sliding-window / full-attention KV corruption cliffs past 2048 tokens
  - RoPE table -> inv_freq cliffs past 8192 tokens
  - Batched DFlash2 / MTP slot-capacity cliffs & silent fallback to `step_plain`
  - Long-context VRAM / OOM failures

Examples:
  python3 tools/check_long_context_scaling.py --preset sensenova-9b
  python3 tools/check_long_context_scaling.py --preset qwen35-9b --batch 4
  python3 tools/check_long_context_scaling.py --preset qwen38-27b --tp 2 --gpus 0,1
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import re
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_BIN = REPO_ROOT / "target" / "release" / "warp34"

CORPUS_FILES = [
    "crates/warp34-host/src/dflash.rs",
    "crates/warp34-host/src/proposer.rs",
    "crates/warp34-host/src/proposer/scheduled.rs",
    "crates/warp34-host/src/engine_worker/runner.rs",
    "crates/warp34-host/src/cache.rs",
    "crates/warp34-host/src/radix.rs",
    "crates/warp34-host/src/model/rank.rs",
    "crates/warp34-host/src/model/engine.rs",
    "crates/warp34-host/src/loader/config.rs",
    "crates/warp34-kernels/csrc/ops/op_kv_cache.cu",
    "crates/warp34-kernels/csrc/ops/op_dflash2.cu",
    "crates/warp34-kernels/csrc/ops/op_paged_attn.cu",
]

PRESETS: dict[str, dict[str, Any]] = {
    "sensenova-9b": {
        "model": "nchapman/SenseNova-Loop-9B-W4A16-HGPTQ",
        "draft_model": "nchapman/SenseNova-Loop-9B-DFlash2-W4A16-HGPTQ",
        "modes": ["plain", "dflash2"],
        "tp": 1,
        "kv_format": "tq4",
        "kv_pages": 4096,
    },
    "qwen35-9b": {
        "model": "nchapman/Qwen3.5-9B-W4A16-HGPTQ",
        "draft_model": None,
        "modes": ["plain", "mtp"],
        "tp": 1,
        "kv_format": "tq4",
        "kv_pages": 4096,
    },
    "qwen38-27b": {
        "model": "nchapman/Qwen3.8-27B-W4A16-HGPTQ",
        "draft_model": "nchapman/Qwen3.8-27B-DFlash2-W4A16-HGPTQ",
        "modes": ["plain", "mtp", "dflash2"],
        "tp": 2,
        "kv_format": "tq4",
        "kv_pages": 4096,
    },
    "ornith-35b": {
        "model": "nchapman/Ornith-1.5-35B-A3B-W4A16-HGPTQ",
        "draft_model": "nchapman/Ornith-1.5-35B-A3B-DFlash-W4A16-HGPTQ",
        "modes": ["plain", "dflash2", "dflash2-adaptive"],
        "tp": 2,
        "kv_format": "tq4",
        "kv_pages": 4096,
    },
    "muse-glimmer-30b": {
        "model": "nchapman/Muse-Glimmer-1.5-30B-W4A16-HGPTQ",
        "draft_model": "nchapman/Muse-Glimmer-1.5-30B-DFlash2-W4A16-HGPTQ",
        "modes": ["plain", "dflash2", "dflash2-adaptive"],
        "tp": 2,
        "kv_format": "tq4",
        "kv_pages": 4096,
    },
    "qwen35-4b": {
        "model": "Qwen/Qwen3.5-4B",
        "draft_model": None,
        "modes": ["plain", "mtp"],
        "tp": 1,
        "kv_format": "tq4",
        "kv_pages": 4096,
    },
}


@dataclass
class BenchPoint:
    mode: str
    target_len: int
    prompt_len: int
    gen_len: int
    ttft_ms: float
    prefill_tok_per_s: float
    decode_tok_per_s: float
    mean_accepted_drafts: float
    mean_tokens_per_round: float
    ms_per_verify_round: float
    topology: str = "single"
    error: str | None = None


@dataclass
class BatchPoint:
    mode: str
    target_len: int
    batch_size: int
    ok_reqs: int
    total_out_tokens: int
    wall_s: float
    agg_tok_per_s: float
    min_req_tok_per_s: float
    mtp_accept_rate: float | None
    topology: str = "single"
    max_ttft_s: float = 0.0
    staggered: bool = False
    error: str | None = None


def build_realistic_prompt(target_tokens: int, variant: int = 0) -> str:
    """Build a non-repetitive Rust/CUDA code prompt sized to ~target_tokens.

    Rotates the starting corpus file by `variant` so concurrent batched requests
    have distinct prefixes and do not collapse into identical radix-cache hits.
    """
    files = CORPUS_FILES[variant % len(CORPUS_FILES) :] + CORPUS_FILES[: variant % len(CORPUS_FILES)]
    # ~3.6 chars/token for Rust/CUDA code; overshoot slightly so `warp34 bench --prompt-len`
    # truncates cleanly to exact `target_tokens` without padding/repetition.
    target_chars = max(1024, int(target_tokens * 4.4))
    chunks: list[str] = []
    total = 0
    for rel in files:
        p = REPO_ROOT / rel
        if not p.exists():
            continue
        text = p.read_text(encoding="utf-8", errors="ignore")
        header = f"\n// === FILE: {rel} ===\n"
        need = target_chars - total
        if need <= 0:
            break
        piece = (header + text)[:need]
        chunks.append(piece)
        total += len(piece)
    suffix = (
        "\n\n// Question: Summarize the memory layout, KV cache invariants, and "
        "speculative decoding contract across the code above in concise bullet points.\n"
    )
    return "".join(chunks) + suffix


def extract_json_object(stdout: str) -> dict[str, Any]:
    """Extract the trailing JSON summary object emitted by `warp34 bench`."""
    idx = stdout.rfind("\n{")
    if idx == -1:
        idx = stdout.find("{")
    if idx == -1:
        raise ValueError(f"No JSON object found in warp34 bench output (len={len(stdout)})")
    return json.loads(stdout[idx:])


def run_single_bench(
    *,
    binary: Path,
    model: str,
    draft_model: str | None,
    mode: str,
    target_len: int,
    gen_len: int,
    tp: int,
    kv_format: str,
    kv_pages: int,
    gpus: str,
    timeout_s: int,
    topology: str = "single",
    adaptive_draft: bool = False,
    dflash_block_size: int | None = None,
) -> BenchPoint:
    prompt = build_realistic_prompt(target_len, variant=0)
    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        prefix=f"warp34-longctx-{mode}-{target_len}-",
        suffix=".txt",
        delete=False,
    ) as tf:
        tf.write(prompt)
        prompt_path = tf.name

    cmd = [
        str(binary),
        "bench",
        "--model",
        model,
        "--tp",
        str(tp),
        "--kv-format",
        kv_format,
        "--kv-pages",
        str(kv_pages),
        "--prompt-file",
        prompt_path,
        "--prompt-len",
        str(target_len),
        "--gen-len",
        str(gen_len),
    ]
    base_mode = mode[:-9] if mode.endswith("-adaptive") else mode
    use_adaptive = adaptive_draft or mode.endswith("-adaptive")
    if base_mode == "plain":
        cmd += ["--speculative", "off"]
    elif base_mode == "mtp":
        cmd += ["--speculative", "mtp"]
    elif base_mode == "dflash2":
        if not draft_model:
            return BenchPoint(
                mode=mode,
                target_len=target_len,
                prompt_len=0,
                gen_len=0,
                ttft_ms=0.0,
                prefill_tok_per_s=0.0,
                decode_tok_per_s=0.0,
                mean_accepted_drafts=0.0,
                mean_tokens_per_round=1.0,
                ms_per_verify_round=0.0,
                topology=topology,
                error="dflash2 mode requested without --draft-model",
            )
        cmd += ["--speculative", "dflash2", "--draft-model", draft_model]
        if dflash_block_size is not None:
            cmd += ["--dflash-block-size", str(dflash_block_size)]
    else:
        raise ValueError(f"Unsupported mode: {mode}")
    if base_mode != "plain":
        cmd += ["--adaptive-draft" if use_adaptive else "--no-adaptive-draft"]

    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = gpus
    env["PATH"] = f"/opt/cuda/bin:{env.get('PATH', '')}"

    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            env=env,
            timeout=timeout_s,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return BenchPoint(
            mode=mode,
            target_len=target_len,
            prompt_len=0,
            gen_len=0,
            ttft_ms=0.0,
            prefill_tok_per_s=0.0,
            decode_tok_per_s=0.0,
            mean_accepted_drafts=0.0,
            mean_tokens_per_round=1.0,
            ms_per_verify_round=0.0,
            topology=topology,
            error=f"timeout after {timeout_s}s",
        )
    finally:
        try:
            os.unlink(prompt_path)
        except OSError:
            pass

    if proc.returncode != 0:
        err_tail = (proc.stderr or proc.stdout or "").strip().splitlines()[-3:]
        return BenchPoint(
            mode=mode,
            target_len=target_len,
            prompt_len=0,
            gen_len=0,
            ttft_ms=0.0,
            prefill_tok_per_s=0.0,
            decode_tok_per_s=0.0,
            mean_accepted_drafts=0.0,
            mean_tokens_per_round=1.0,
            ms_per_verify_round=0.0,
            topology=topology,
            error=f"rc={proc.returncode}: {' | '.join(err_tail)}",
        )

    try:
        data = extract_json_object(proc.stdout)
    except Exception as exc:
        return BenchPoint(
            mode=mode,
            target_len=target_len,
            prompt_len=0,
            gen_len=0,
            ttft_ms=0.0,
            prefill_tok_per_s=0.0,
            decode_tok_per_s=0.0,
            mean_accepted_drafts=0.0,
            mean_tokens_per_round=1.0,
            ms_per_verify_round=0.0,
            topology=topology,
            error=f"json parse failed: {exc}",
        )

    return BenchPoint(
        mode=mode,
        target_len=target_len,
        prompt_len=int(data.get("prompt_len") or 0),
        gen_len=int(data.get("gen_len") or 0),
        ttft_ms=float(data.get("ttft_ms") or 0.0),
        prefill_tok_per_s=float(data.get("prefill_tok_per_s") or 0.0),
        decode_tok_per_s=float(data.get("decode_tok_per_s") or 0.0),
        mean_accepted_drafts=float(data.get("mean_accepted_drafts") or 0.0),
        mean_tokens_per_round=float(data.get("mean_tokens_per_round") or 1.0),
        ms_per_verify_round=float(data.get("ms_per_verify_round") or 0.0),
        topology=topology,
    )


def pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def scrape_spec_counters(port: int) -> tuple[float, float]:
    """Return (accepted_drafts, total_drafts) from Prometheus /metrics."""
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/metrics", timeout=5) as resp:
            text = resp.read().decode("utf-8", errors="ignore")
    except Exception:
        return (0.0, 0.0)
    acc = 0.0
    tot = 0.0
    for line in text.splitlines():
        if line.startswith("#"):
            continue
        m_acc = re.match(
            r"^warp34_speculation_accepted_tokens_total(?:\{[^}]*\})?\s+([0-9.eE+-]+)$", line
        )
        if m_acc:
            acc += float(m_acc.group(1))
        m_tot = re.match(
            r"^warp34_speculation_draft_tokens_total(?:\{[^}]*\})?\s+([0-9.eE+-]+)$", line
        )
        if m_tot:
            tot += float(m_tot.group(1))
    return (acc, tot)


def wait_for_health(port: int, proc: subprocess.Popen[str], timeout_s: int = 240) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"warp34 serve exited early with code {proc.returncode}")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as resp:
                if resp.status == 200:
                    return
        except Exception:
            pass
        time.sleep(0.5)
    raise RuntimeError(f"warp34 serve failed health check after {timeout_s}s")


def run_batched_sweep(
    *,
    binary: Path,
    model: str,
    draft_model: str | None,
    mode: str,
    lengths: list[int],
    batch_size: int,
    gen_len: int,
    tp: int,
    dp: int,
    kv_format: str,
    kv_pages: int,
    max_model_len: int,
    gpus: str,
    timeout_s: int,
    topology: str = "single",
    adaptive_draft: bool = False,
    dflash_block_size: int | None = None,
) -> list[BatchPoint]:
    port = pick_free_port()
    cmd = [
        str(binary),
        "serve",
        "--model",
        model,
        "--tp",
        str(tp),
        "--dp",
        str(dp),
        "--kv-format",
        kv_format,
        "--kv-pages",
        str(kv_pages),
        "--max-model-len",
        str(max_model_len),
        "--max-num-seqs",
        str(max(batch_size, 4)),
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
    ]
    base_mode = mode[:-9] if mode.endswith("-adaptive") else mode
    use_adaptive = adaptive_draft or mode.endswith("-adaptive")
    if base_mode == "plain":
        cmd += ["--speculative", "off"]
    elif base_mode == "mtp":
        cmd += ["--speculative", "mtp"]
    elif base_mode == "dflash2":
        if not draft_model:
            return [
                BatchPoint(
                    mode=mode,
                    target_len=L,
                    batch_size=batch_size,
                    ok_reqs=0,
                    total_out_tokens=0,
                    wall_s=0.0,
                    agg_tok_per_s=0.0,
                    min_req_tok_per_s=0.0,
                    mtp_accept_rate=None,
                    topology=topology,
                    error="dflash2 mode requested without --draft-model",
                )
                for L in lengths
            ]
        cmd += ["--speculative", "dflash2", "--draft-model", draft_model]
        if dflash_block_size is not None:
            cmd += ["--dflash-block-size", str(dflash_block_size)]
    if base_mode != "plain":
        cmd += ["--adaptive-draft" if use_adaptive else "--no-adaptive-draft"]

    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = gpus
    env["PATH"] = f"/opt/cuda/bin:{env.get('PATH', '')}"

    # Avoid an unread PIPE buffer that could block long-running serve logs.
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        text=True,
        env=env,
    )
    results: list[BatchPoint] = []
    try:
        wait_for_health(port, proc, timeout_s=240)
        # Run each target length simultaneously, then a final staggered recovery wave at the
        # shortest batch length to catch post-long-context slot-shrink starvation (e.g. stuck at B=2).
        waves: list[tuple[int, bool]] = [(L, False) for L in lengths]
        if batch_size >= 4 and lengths:
            waves.append((min(lengths), True))

        for target_len, staggered in waves:
            acc0, tot0 = scrape_spec_counters(port)
            t0 = time.monotonic()

            def fire_one(idx: int) -> tuple[bool, int, float, float, str | None]:
                if staggered and idx > 0:
                    time.sleep(0.25 * idx)
                # Keep prompt slightly under target_len chars/4 so it fits comfortably.
                prompt = build_realistic_prompt(int(target_len * 0.85), variant=idx)
                body = json.dumps(
                    {
                        "model": model,
                        "messages": [{"role": "user", "content": prompt}],
                        "max_tokens": gen_len,
                        "temperature": 0.0,
                        "stream": True,
                        "stream_options": {"include_usage": True},
                    }
                ).encode("utf-8")
                req = urllib.request.Request(
                    f"http://127.0.0.1:{port}/v1/chat/completions",
                    data=body,
                    headers={"Content-Type": "application/json"},
                )
                r0 = time.monotonic()
                t_first: float | None = None
                out_toks = 0
                chunks = 0
                try:
                    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                        for raw_line in resp:
                            line = raw_line.decode("utf-8", errors="ignore").strip()
                            if not line.startswith("data: "):
                                continue
                            data_str = line[6:]
                            if data_str == "[DONE]":
                                break
                            ev = json.loads(data_str)
                            usage = ev.get("usage")
                            if usage and usage.get("completion_tokens") is not None:
                                out_toks = int(usage["completion_tokens"])
                            choices = ev.get("choices") or []
                            if choices:
                                delta = choices[0].get("delta") or {}
                                if delta.get("content") or delta.get("reasoning_content"):
                                    if t_first is None:
                                        t_first = time.monotonic()
                                    chunks += 1
                    t_end = time.monotonic()
                    if out_toks == 0:
                        out_toks = chunks
                    ttft = (t_first - r0) if t_first is not None else (t_end - r0)
                    dec_dt = max((t_end - t_first) if t_first is not None else (t_end - r0), 1e-6)
                    dec_tps = max(out_toks - 1, 1) / dec_dt
                    return (True, out_toks, dec_tps, ttft, None)
                except Exception as exc:
                    return (False, 0, 0.0, 0.0, str(exc))

            with concurrent.futures.ThreadPoolExecutor(max_workers=batch_size) as ex:
                outcomes = list(ex.map(fire_one, range(batch_size)))

            wall_s = max(time.monotonic() - t0, 1e-6)
            acc1, tot1 = scrape_spec_counters(port)
            d_acc = acc1 - acc0
            d_tot = tot1 - tot0
            accept_rate = (d_acc / d_tot) if d_tot > 0 else (0.0 if mode != "plain" else None)

            ok_reqs = sum(1 for ok, _, _, _, _ in outcomes if ok)
            total_out = sum(tok for ok, tok, _, _, _ in outcomes if ok)
            wall_tps = total_out / wall_s
            min_tps = min((tps for ok, _, tps, _, _ in outcomes if ok), default=0.0)
            max_ttft = max((ttft for ok, _, _, ttft, _ in outcomes if ok), default=0.0)
            errs = [e for ok, _, _, _, e in outcomes if not ok and e]
            results.append(
                BatchPoint(
                    mode=mode,
                    target_len=target_len,
                    batch_size=batch_size,
                    ok_reqs=ok_reqs,
                    total_out_tokens=total_out,
                    wall_s=wall_s,
                    agg_tok_per_s=wall_tps,
                    min_req_tok_per_s=min_tps,
                    mtp_accept_rate=accept_rate,
                    topology=topology,
                    max_ttft_s=max_ttft,
                    staggered=staggered,
                    error="; ".join(errs[:2]) if errs else None,
                )
            )
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)
    return results


def evaluate_regressions(
    single_points: list[BenchPoint],
    batch_points: list[BatchPoint],
    *,
    min_speedup: float = 1.15,
    min_accept_ratio: float = 0.45,
    min_batch_accept: float = 0.15,
    max_batch_wall_regression: float = 0.08,
) -> list[str]:
    """Return list of failure messages (empty = PASS)."""
    failures: list[str] = []

    by_key: dict[tuple[str, str, int], BenchPoint] = {}
    for pt in single_points:
        by_key[(pt.topology, pt.mode, pt.target_len)] = pt
        if pt.error:
            failures.append(f"[single:{pt.topology}] {pt.mode} @ {pt.target_len}: {pt.error}")
        elif pt.decode_tok_per_s <= 0.0:
            failures.append(
                f"[single:{pt.topology}] {pt.mode} @ {pt.target_len}: decode_tok_per_s <= 0"
            )

    topologies = sorted({pt.topology for pt in single_points})
    modes = sorted({pt.mode for pt in single_points})
    lengths = sorted({pt.target_len for pt in single_points})
    for topo in topologies:
        for mode in modes:
            if mode == "plain":
                continue
            short_pts = [
                by_key[(topo, mode, L)]
                for L in lengths
                if L <= 2048
                and (topo, mode, L) in by_key
                and not by_key[(topo, mode, L)].error
            ]
            baseline_acc = short_pts[0].mean_accepted_drafts if short_pts else 0.0

            for L in lengths:
                pt = by_key.get((topo, mode, L))
                if not pt or pt.error:
                    continue
                plain = by_key.get((topo, "plain", L))
                if plain and not plain.error and plain.decode_tok_per_s > 0:
                    speedup = pt.decode_tok_per_s / plain.decode_tok_per_s
                    if speedup < min_speedup:
                        failures.append(
                            f"[speedup:{topo}] {mode} @ {L}: {pt.decode_tok_per_s:.1f} tok/s vs "
                            f"plain {plain.decode_tok_per_s:.1f} tok/s "
                            f"({speedup:.2f}x < {min_speedup:.2f}x)"
                        )
                if L > 2048 and baseline_acc > 0.25:
                    ratio = pt.mean_accepted_drafts / baseline_acc
                    if ratio < min_accept_ratio:
                        failures.append(
                            f"[accept-cliff:{topo}] {mode} @ {L}: "
                            f"mean_accepted={pt.mean_accepted_drafts:.2f} collapsed vs short "
                            f"baseline {baseline_acc:.2f} ({ratio:.2f}x < {min_accept_ratio:.2f}x)"
                        )

    batch_by_key: dict[tuple[str, str, int, bool], BatchPoint] = {
        (bp.topology, bp.mode, bp.target_len, bp.staggered): bp for bp in batch_points
    }
    for bp in batch_points:
        wave_tag = "staggered" if bp.staggered else "burst"
        if bp.error or bp.ok_reqs < bp.batch_size:
            failures.append(
                f"[batch:{bp.topology} B={bp.batch_size} {wave_tag}] {bp.mode} @ {bp.target_len}: "
                f"{bp.ok_reqs}/{bp.batch_size} ok ({bp.error})"
            )
            continue
        if bp.mode != "plain":
            if bp.mtp_accept_rate is not None and bp.mtp_accept_rate < min_batch_accept:
                failures.append(
                    f"[batch-fallback:{bp.topology} B={bp.batch_size} {wave_tag}] {bp.mode} @ {bp.target_len}: "
                    f"accept_rate={bp.mtp_accept_rate:.3f} < {min_batch_accept:.3f} "
                    f"(possible silent fallback to step_plain or broken multi-slot drafts)"
                )
            plain_bp = batch_by_key.get((bp.topology, "plain", bp.target_len, bp.staggered))
            if (
                plain_bp
                and not plain_bp.error
                and plain_bp.agg_tok_per_s > 0.0
                and bp.agg_tok_per_s < plain_bp.agg_tok_per_s * (1.0 - max_batch_wall_regression)
            ):
                failures.append(
                    f"[batch-slowdown:{bp.topology} B={bp.batch_size} {wave_tag}] {bp.mode} @ {bp.target_len}: "
                    f"{bp.agg_tok_per_s:.1f} tok/s < plain {plain_bp.agg_tok_per_s:.1f} tok/s "
                    f"(>{max_batch_wall_regression * 100:.0f}% slower)"
                )
            if (
                bp.staggered
                and plain_bp
                and not plain_bp.error
                and plain_bp.max_ttft_s > 0.0
                and bp.max_ttft_s > max(plain_bp.max_ttft_s * 2.0, plain_bp.max_ttft_s + 5.0)
            ):
                failures.append(
                    f"[batch-starvation:{bp.topology} B={bp.batch_size} staggered] {bp.mode} @ {bp.target_len}: "
                    f"max_ttft={bp.max_ttft_s:.1f}s vs plain {plain_bp.max_ttft_s:.1f}s "
                    f"(possible batch-slot shrink starvation)"
                )

    return failures


def print_report(single_points: list[BenchPoint], batch_points: list[BatchPoint]) -> None:
    plain_map = {
        (pt.topology, pt.target_len): pt.decode_tok_per_s
        for pt in single_points
        if pt.mode == "plain" and not pt.error and pt.decode_tok_per_s > 0
    }
    if single_points:
        print("\n=== Single-Stream Long-Context Scaling (B=1) ===")
        print(
            f"{'Topo':<7} {'Mode':<9} {'Target':>7} {'Prompt':>7} {'TTFT(ms)':>9} {'Prefill':>9} "
            f"{'Decode':>9} {'Accept':>7} {'Tok/Rnd':>7} {'vs Plain':>9}  Status"
        )
        print("-" * 106)
        for pt in single_points:
            key = (pt.topology, pt.target_len)
            sp = (
                f"{pt.decode_tok_per_s / plain_map[key]:.2f}x"
                if pt.mode != "plain" and key in plain_map and not pt.error
                else ("1.00x" if pt.mode == "plain" and not pt.error else "—")
            )
            status = f"ERR: {pt.error}" if pt.error else "OK"
            print(
                f"{pt.topology:<7} {pt.mode:<9} {pt.target_len:>7} {pt.prompt_len:>7} "
                f"{pt.ttft_ms:>9.1f} {pt.prefill_tok_per_s:>9.1f} {pt.decode_tok_per_s:>9.1f} "
                f"{pt.mean_accepted_drafts:>7.2f} {pt.mean_tokens_per_round:>7.2f} {sp:>9}  {status}"
            )

    if batch_points:
        print("\n=== Concurrent Batched Long-Context Scaling ===")
        print(
            f"{'Topo':<7} {'Mode':<9} {'Target':>7} {'Wave':<9} {'B':>3} {'OK':>5} {'Wall tok/s':>10} "
            f"{'MaxTTFT':>8} {'Accept%':>8} {'Wall(s)':>8}  Status"
        )
        print("-" * 102)
        for bp in batch_points:
            acc_str = f"{bp.mtp_accept_rate * 100:.1f}%" if bp.mtp_accept_rate is not None else "—"
            wave = "staggered" if bp.staggered else "burst"
            status = f"ERR: {bp.error}" if bp.error else "OK"
            print(
                f"{bp.topology:<7} {bp.mode:<9} {bp.target_len:>7} {wave:<9} {bp.batch_size:>3} "
                f"{bp.ok_reqs}/{bp.batch_size:>2} {bp.agg_tok_per_s:>10.1f} "
                f"{bp.max_ttft_s:>7.1f}s {acc_str:>8} {bp.wall_s:>8.1f}  {status}"
            )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Long-context scaling & speculation cliff gate")
    p.add_argument("--preset", choices=sorted(PRESETS.keys()), default="qwen35-9b")
    p.add_argument("--model", default=None, help="Override preset target model")
    p.add_argument("--draft-model", default=None, help="Override preset DFlash2 draft model")
    p.add_argument("--modes", default=None, help="Comma-separated modes: plain,mtp,mtp-adaptive,dflash2,dflash2-adaptive")
    p.add_argument("--adaptive-draft", action="store_true", help="Enable --adaptive-draft on all speculative modes")
    p.add_argument("--dflash-block-size", type=int, default=None, choices=[8, 16], help="Override DFlash block size (8 or 16)")
    p.add_argument(
        "--lengths",
        default="512,2048,4096,8192,16384,32768",
        help="Comma-separated prompt lengths to sweep",
    )
    p.add_argument("--gen-len", type=int, default=256)
    p.add_argument("--tp", type=int, default=None)
    p.add_argument(
        "--topologies",
        default=None,
        help="Comma-separated GPU topologies: single,tp2,dp2 (default: derived from --tp)",
    )
    p.add_argument("--gpus", default="0,1")
    p.add_argument("--kv-format", default=None)
    p.add_argument("--kv-pages", type=int, default=None)
    p.add_argument("--batch", type=int, default=0, help="Concurrent batch size for serve sweep (0=skip)")
    p.add_argument(
        "--batch-lengths",
        default="4096,16384,32768",
        help="Comma-separated lengths for concurrent batched serve sweep",
    )
    p.add_argument("--min-speedup", type=float, default=1.15)
    p.add_argument("--min-accept-ratio", type=float, default=0.45)
    p.add_argument("--timeout", type=int, default=180)
    p.add_argument("--binary", type=Path, default=DEFAULT_BIN)
    p.add_argument("--json-out", type=Path, default=None)
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    preset = PRESETS[args.preset]
    model = args.model or preset["model"]
    draft_model = args.draft_model if args.draft_model is not None else preset["draft_model"]
    modes = (
        [m.strip() for m in args.modes.split(",") if m.strip()]
        if args.modes
        else list(preset["modes"])
    )
    lengths = [int(x.strip()) for x in args.lengths.split(",") if x.strip()]
    if not lengths or any(L <= 0 for L in lengths):
        print("error: --lengths must contain at least one positive integer", file=sys.stderr)
        return 2
    tp_default = args.tp if args.tp is not None else int(preset["tp"])
    if args.topologies:
        topologies = [t.strip() for t in args.topologies.split(",") if t.strip()]
    else:
        topologies = ["tp2"] if tp_default == 2 else ["single"]
    valid_topos = {"single", "tp2", "dp2"}
    for topo in topologies:
        if topo not in valid_topos:
            print(f"error: unsupported topology {topo!r} (expected single, tp2, dp2)", file=sys.stderr)
            return 2

    gpu_list = [g.strip() for g in args.gpus.split(",") if g.strip()]
    if not gpu_list:
        print("error: --gpus must specify at least one GPU index", file=sys.stderr)
        return 2
    kv_format = args.kv_format or str(preset["kv_format"])
    max_len = max(lengths)
    min_pages = ((max_len + args.gen_len + 256) // 16 + 63) & ~63
    kv_pages = max(args.kv_pages or int(preset["kv_pages"]), min_pages)

    if not args.binary.exists():
        print(f"error: warp34 binary not found at {args.binary} (run `mise run build`)", file=sys.stderr)
        return 2

    print(
        f"[longctx-gate] model={model} draft={draft_model} modes={modes} "
        f"topologies={topologies} lengths={lengths} kv={kv_format} pages={kv_pages} gpus={args.gpus}"
    )

    single_points: list[BenchPoint] = []
    batch_points: list[BatchPoint] = []
    b_lengths = [int(x.strip()) for x in args.batch_lengths.split(",") if x.strip()]

    for topo in topologies:
        if topo == "single":
            topo_tp, topo_dp = 1, 1
            topo_gpus = gpu_list[0]
        elif topo == "tp2":
            if len(gpu_list) < 2:
                print("error: topology tp2 requires at least 2 GPUs in --gpus", file=sys.stderr)
                return 2
            topo_tp, topo_dp = 2, 1
            topo_gpus = ",".join(gpu_list[:2])
        else:  # dp2
            if len(gpu_list) < 2:
                print("error: topology dp2 requires at least 2 GPUs in --gpus", file=sys.stderr)
                return 2
            topo_tp, topo_dp = 1, 2
            topo_gpus = ",".join(gpu_list[:2])

        if topo != "dp2":
            for L in lengths:
                for mode in modes:
                    print(
                        f"  running single [{topo}] B=1 mode={mode} target_len={L} (gpus={topo_gpus})...",
                        flush=True,
                    )
                    pt = run_single_bench(
                        binary=args.binary,
                        model=model,
                        draft_model=draft_model,
                        mode=mode,
                        target_len=L,
                        gen_len=args.gen_len,
                        tp=topo_tp,
                        kv_format=kv_format,
                        kv_pages=kv_pages,
                        gpus=topo_gpus,
                        timeout_s=args.timeout,
                        topology=topo,
                        adaptive_draft=args.adaptive_draft,
                        dflash_block_size=args.dflash_block_size,
                    )
                    single_points.append(pt)

        effective_batch = args.batch if args.batch > 0 else (4 if topo == "dp2" else 0)
        if effective_batch > 0:
            max_b_len = max(b_lengths)
            serve_max_model_len = max(max_b_len + args.gen_len + 1024, 65536)
            per_replica_batch = max(1, (effective_batch + topo_dp - 1) // topo_dp)
            serve_kv_pages = max(
                kv_pages,
                ((max_b_len + args.gen_len) * per_replica_batch // 16 + 127) & ~63,
            )
            for mode in modes:
                print(
                    f"  running batched [{topo}] B={effective_batch} mode={mode} "
                    f"lengths={b_lengths} (tp={topo_tp}, dp={topo_dp}, pages={serve_kv_pages}, gpus={topo_gpus})...",
                    flush=True,
                )
                batch_points.extend(
                    run_batched_sweep(
                        binary=args.binary,
                        model=model,
                        draft_model=draft_model,
                        mode=mode,
                        lengths=b_lengths,
                        batch_size=effective_batch,
                        gen_len=args.gen_len,
                        tp=topo_tp,
                        dp=topo_dp,
                        kv_format=kv_format,
                        kv_pages=serve_kv_pages,
                        max_model_len=serve_max_model_len,
                        gpus=topo_gpus,
                        timeout_s=args.timeout,
                        topology=topo,
                        adaptive_draft=args.adaptive_draft,
                        dflash_block_size=args.dflash_block_size,
                    )
                )

    print_report(single_points, batch_points)
    failures = evaluate_regressions(
        single_points,
        batch_points,
        min_speedup=args.min_speedup,
        min_accept_ratio=args.min_accept_ratio,
    )

    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(
            json.dumps(
                {
                    "model": model,
                    "draft_model": draft_model,
                    "modes": modes,
                    "lengths": lengths,
                    "single": [asdict(p) for p in single_points],
                    "batch": [asdict(p) for p in batch_points],
                    "failures": failures,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )

    if failures:
        print("\n[longctx-gate] FAILED:")
        for f in failures:
            print(f"  - {f}")
        return 1

    print("\n[longctx-gate] PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
