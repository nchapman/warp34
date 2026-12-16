#!/usr/bin/env python3
"""Docker-free synthetic SWE-bench performance & gate runner using 128K+ nvidia/Open-SWE-Traces.

Replays intact single-instance trajectories from `benchmarks/perf/fixtures/open_swe_intact_128k.json.gz`
against `warp34 serve` (either managed via `--spawn-server` or an already-running `--base-url`),
modeling realistic seeded per-tool-call execution waits and staggered worker arrivals so
concurrent coding agents organically desynchronize instead of hammering prefill in lockstep.

Default concurrency scales with GPU count:
  - 1 GPU (`--tp 1 --dp 1`): 4 concurrent workers
  - 2 GPUs (`--tp 2` or `--dp 2`): 8 concurrent workers
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import dataclasses
import json
import os
from pathlib import Path
import random
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request

PERF_ROOT = Path(__file__).resolve().parent
REPO_ROOT = PERF_ROOT.parents[1]
if str(PERF_ROOT) not in sys.path:
    sys.path.insert(0, str(PERF_ROOT))

from warp34perf.config import load_fixture  # noqa: E402
from warp34perf.metrics import percentile, tokens  # noqa: E402
from warp34perf.transport import stream  # noqa: E402
from warp34perf.workloads import (  # noqa: E402
    agent_trajectory,
    append_replay,
    body,
    coalesce_turns,
    estimate_tool_wait_s,
    messages,
)

DEFAULT_FIXTURE = PERF_ROOT / "fixtures" / "open_swe_intact_128k.json.gz"
DEFAULT_WARP34_BIN = REPO_ROOT / "target" / "release" / "warp34"


def default_workers_for_gpus(tp: int, dp: int) -> int:
    """Return default worker concurrency: 4 on 1 GPU, 8 on 2+ GPUs."""
    gpu_count = max(1, tp * dp)
    return 8 if gpu_count >= 2 else 4


def pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def build_serve_cmd(args: argparse.Namespace, port: int) -> list[str]:
    cmd = [
        str(args.warp34_bin),
        "serve",
        "--model",
        args.model,
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--tp",
        str(args.tp),
        "--kv-format",
        args.kv_format,
        "--max-model-len",
        str(args.max_model_len),
    ]
    if args.dp > 1:
        cmd.extend(["--dp", str(args.dp)])
    if args.revision:
        cmd.extend(["--revision", args.revision])
    if args.served_model_name:
        cmd.extend(["--served-model-name", args.served_model_name])
    if args.kv_pages is not None:
        cmd.extend(["--kv-pages", str(args.kv_pages)])
    if args.max_num_seqs is not None:
        cmd.extend(["--max-num-seqs", str(args.max_num_seqs)])
    if args.max_vram:
        cmd.extend(["--max-vram", str(args.max_vram)])
    if args.speculative and args.speculative != "none":
        spec_arg = "dflash2" if args.speculative in ("dflash", "dflash2") else args.speculative
        cmd.extend(["--speculative", spec_arg])
        if spec_arg == "mtp":
            cmd.extend(["--mtp-k", str(args.mtp_k)])
        elif spec_arg == "dflash2" and args.draft_model:
            cmd.extend(["--draft-model", args.draft_model])
    if args.reasoning_effort:
        cmd.extend(["--reasoning-effort", args.reasoning_effort])
    if args.offline:
        cmd.append("--offline")
    if args.extra_serve_args:
        cmd.extend(args.extra_serve_args)
    return cmd


def wait_for_server(
    base_url: str,
    proc: subprocess.Popen | None,
    timeout_s: float,
    log_path: Path | None = None,
) -> str:
    """Wait until `/v1/models` responds 200 and return the advertised model id."""
    models_url = f"{base_url.rstrip('/')}/models"
    deadline = time.monotonic() + timeout_s
    last_err: str | None = None
    while time.monotonic() < deadline:
        if proc is not None and proc.poll() is not None:
            tail = ""
            if log_path is not None and log_path.exists():
                lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
                tail = "\n" + "\n".join(lines[-20:])
            raise RuntimeError(f"warp34 serve exited prematurely with code {proc.returncode}{tail}")
        try:
            with urllib.request.urlopen(models_url, timeout=5) as resp:
                if resp.status == 200:
                    payload = json.load(resp)
                    data = payload.get("data") or []
                    if data and isinstance(data[0].get("id"), str):
                        return data[0]["id"]
        except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
            last_err = f"{type(exc).__name__}: {exc}"
        time.sleep(1.0)
    raise TimeoutError(f"server at {models_url} did not become ready within {timeout_s}s ({last_err})")


def stop_server(proc: subprocess.Popen) -> None:
    if proc.poll() is not None:
        return
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        proc.wait(timeout=15)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        proc.wait(timeout=5)


def fetch_api_metrics(base_url: str) -> dict | None:
    root = base_url.rstrip("/")
    if root.endswith("/v1"):
        root = root[:-3]
    try:
        with urllib.request.urlopen(f"{root}/api/metrics", timeout=5) as resp:
            if resp.status == 200:
                return json.load(resp)
    except Exception:
        return None
    return None


@dataclasses.dataclass(frozen=True)
class GateThresholds:
    min_completed_sessions: int
    max_errors: int
    min_peak_prompt_tokens: int
    min_prefix_cache_hit_pct: float
    min_stream_tps_p50: float


def summarize_run(
    records: list[dict],
    sessions: list[dict],
    duration_s: float,
    gates: GateThresholds,
) -> dict:
    ok_records = [r for r in records if r.get("status") == "ok"]
    failed_records = [r for r in records if r.get("status") != "ok"]
    completed_sessions = sum(1 for s in sessions if s.get("status") == "ok")

    prompt_tokens_list: list[int] = []
    cached_tokens_warm = 0
    prompt_tokens_warm = 0
    total_output_tokens = 0
    cold_ttfts: list[float] = []
    warm_ttfts: list[float] = []
    stream_tps_list: list[float] = []
    total_tool_wait_s = 0.0
    peak_by_session: dict[int, int] = {}

    for rec in ok_records:
        total_tool_wait_s += float(rec.get("tool_wait_s") or 0.0)
        usage = tokens(rec)
        if usage is None:
            continue
        p_tok, c_tok = usage
        prompt_tokens_list.append(p_tok)
        total_output_tokens += c_tok
        sid = int(rec["session_id"])
        peak_by_session[sid] = max(peak_by_session.get(sid, 0), p_tok)

        cached = rec.get("usage", {}).get("prompt_tokens_details", {}).get("cached_tokens")
        if rec.get("step", 0) > 0 and isinstance(cached, int) and not isinstance(cached, bool):
            cached_tokens_warm += max(0, min(cached, p_tok))
            prompt_tokens_warm += p_tok

        ttft = rec.get("ttft_ms")
        if isinstance(ttft, (int, float)):
            if rec.get("step", 0) == 0:
                cold_ttfts.append(float(ttft))
            else:
                warm_ttfts.append(float(ttft))

        e2e = rec.get("e2e_ms")
        last_out = rec.get("last_output_ms")
        end_ms = float(last_out) if isinstance(last_out, (int, float)) else (
            float(e2e) if isinstance(e2e, (int, float)) else None
        )
        if isinstance(ttft, (int, float)) and end_ms is not None and c_tok > 1:
            decode_s = max((end_ms - float(ttft)) / 1000.0, 1e-6)
            stream_tps_list.append((c_tok - 1) / decode_s)

    peak_prompt_tokens = max(prompt_tokens_list) if prompt_tokens_list else 0
    min_session_peak_tokens = min(peak_by_session.values()) if peak_by_session else 0
    prefix_cache_hit_pct = (
        (100.0 * cached_tokens_warm / prompt_tokens_warm) if prompt_tokens_warm > 0 else None
    )
    stream_tps_p50 = percentile(stream_tps_list, 50)
    agg_output_tps = total_output_tokens / max(duration_s, 1e-9)

    failures: list[str] = []
    if completed_sessions < gates.min_completed_sessions:
        failures.append(
            f"completed_sessions {completed_sessions} < min {gates.min_completed_sessions}"
        )
    if len(failed_records) > gates.max_errors:
        failures.append(f"failed_turns {len(failed_records)} > max {gates.max_errors}")
    if peak_prompt_tokens < gates.min_peak_prompt_tokens:
        failures.append(
            f"peak_prompt_tokens {peak_prompt_tokens} < min {gates.min_peak_prompt_tokens}"
        )
    if gates.min_prefix_cache_hit_pct > 0:
        if prefix_cache_hit_pct is None:
            failures.append("prefix_cache_hit_pct unavailable (no cached_tokens reported on warm turns)")
        elif prefix_cache_hit_pct < gates.min_prefix_cache_hit_pct:
            failures.append(
                f"prefix_cache_hit_pct {prefix_cache_hit_pct:.1f}% < min {gates.min_prefix_cache_hit_pct:.1f}%"
            )
    if gates.min_stream_tps_p50 > 0:
        if stream_tps_p50 is None or stream_tps_p50 < gates.min_stream_tps_p50:
            failures.append(
                f"stream_tps_p50 {stream_tps_p50} < min {gates.min_stream_tps_p50:.1f}"
            )

    return {
        "passed": len(failures) == 0,
        "failures": failures,
        "duration_s": round(duration_s, 3),
        "sessions_total": len(sessions),
        "sessions_completed": completed_sessions,
        "turns_total": len(records),
        "turns_ok": len(ok_records),
        "turns_failed": len(failed_records),
        "peak_prompt_tokens": peak_prompt_tokens,
        "min_session_peak_tokens": min_session_peak_tokens,
        "total_output_tokens": total_output_tokens,
        "aggregate_output_tok_per_s": round(agg_output_tps, 2),
        "stream_tps_p50": round(stream_tps_p50, 2) if stream_tps_p50 is not None else None,
        "stream_tps_p10": round(percentile(stream_tps_list, 10), 2) if stream_tps_list else None,
        "cold_ttft_p50_ms": round(percentile(cold_ttfts, 50), 1) if cold_ttfts else None,
        "warm_ttft_p50_ms": round(percentile(warm_ttfts, 50), 1) if warm_ttfts else None,
        "warm_ttft_p95_ms": round(percentile(warm_ttfts, 95), 1) if warm_ttfts else None,
        "prefix_cache_hit_pct": round(prefix_cache_hit_pct, 2) if prefix_cache_hit_pct is not None else None,
        "total_tool_wait_s": round(total_tool_wait_s, 2),
        "gates": dataclasses.asdict(gates),
    }


def render_markdown(summary: dict, config: dict) -> str:
    status = "PASS" if summary["passed"] else "FAIL"
    lines = [
        f"# Synthetic SWE Traces 128K+ Report — **{status}**",
        "",
        f"- **Model:** `{config['model']}` (`tp={config['tp']}`, `dp={config['dp']}`, `spec={config['speculative']}`)",
        f"- **Workers / Sessions:** `{config['workers']}` workers, `{config['sessions']}` sessions (`live_turns={config['live_turns']}`, `tool_wait_scale={config['tool_wait_scale']}`, `stagger_s={config['stagger_s']}`)",
        f"- **Duration:** `{summary['duration_s']:.1f}s` (cumulative client tool waits: `{summary['total_tool_wait_s']:.1f}s`)",
        f"- **Sessions / Turns:** `{summary['sessions_completed']}/{summary['sessions_total']}` sessions ok, `{summary['turns_ok']}/{summary['turns_total']}` turns ok (`{summary['turns_failed']}` errors)",
        f"- **Context Reached:** peak `{summary['peak_prompt_tokens']:,}` prompt tokens (min session peak `{summary['min_session_peak_tokens']:,}`)",
        f"- **Throughput:** `{summary['aggregate_output_tok_per_s']:.1f}` agg tok/s | stream p50 `{summary['stream_tps_p50']}` tok/s | stream p10 `{summary['stream_tps_p10']}` tok/s",
        f"- **Latency (TTFT):** cold p50 `{summary['cold_ttft_p50_ms']}` ms | warm p50 `{summary['warm_ttft_p50_ms']}` ms | warm p95 `{summary['warm_ttft_p95_ms']}` ms",
        f"- **Warm Prefix Cache Hit:** `{summary['prefix_cache_hit_pct']}%`",
    ]
    if summary["failures"]:
        lines.append("")
        lines.append("## Gate Failures")
        for f in summary["failures"]:
            lines.append(f"- {f}")
    return "\n".join(lines) + "\n"


def run_sessions(
    *,
    base_url: str,
    model_id: str,
    fixture_data: dict,
    workers: int,
    sessions_count: int,
    live_turns: int | None,
    max_tokens: int,
    tool_wait_scale: float,
    stagger_s: float,
    timeout_s: float,
    seed: int,
    cache_mode: str,
    enable_thinking: bool,
    journal_path: Path,
) -> tuple[list[dict], list[dict], float]:
    engine = {
        "id": "warp34-swe-traces",
        "base_url": base_url,
        "model": model_id,
        "request_overrides": {"chat_template_kwargs": {"enable_thinking": enable_thinking}},
    }
    case = {
        "id": "swe-traces-128k",
        "kind": "agent_replay",
        "fixture_data": fixture_data,
        "max_tokens": max_tokens,
        "cache": cache_mode,
        "live_turns": live_turns,
        "tool_wait_mode": "realistic",
        "tool_wait_scale": tool_wait_scale,
        "stagger_s": stagger_s,
    }
    namespace = f"swe128k-{int(time.time())}"
    records: list[dict] = []
    sessions: list[dict] = []
    lock = threading.Lock()
    started = time.perf_counter()

    with journal_path.open("w", encoding="utf-8") as jfh:
        def _write(obj: dict) -> None:
            with lock:
                jfh.write(json.dumps(obj, ensure_ascii=True, allow_nan=False) + "\n")
                jfh.flush()

        def _worker(index: int) -> None:
            if stagger_s > 0 and index < workers:
                time.sleep(index * stagger_s)
            sess_start = time.perf_counter()
            history = messages(case, index, namespace)
            traj = agent_trajectory(fixture_data, index)
            turns = coalesce_turns(traj["turns"], live_turns if live_turns and live_turns > 0 else None)
            rng = random.Random(seed * 1_000_003 + index)
            ok = True
            for step, turn in enumerate(turns):
                wait_s = 0.0
                if step > 0 and tool_wait_scale > 0:
                    wait_s = estimate_tool_wait_s(turn, rng, scale=tool_wait_scale)
                    if wait_s > 0:
                        time.sleep(wait_s)
                append_replay(history, turn, index, step)
                payload = body(engine, case, history)
                res = stream(engine, payload, timeout_s)
                if res.get("status") == "ok" and res.get("tool_calls"):
                    res["status"] = "agent_replay_error"
                    res["error"] = "unexpected live tool call in replay"
                rec = {
                    "type": "request",
                    "session_id": index,
                    "trajectory_id": traj.get("id"),
                    "step": step,
                    "total_steps": len(turns),
                    "tool_wait_s": wait_s,
                    "status": res.get("status"),
                    "error": res.get("error"),
                    "ttft_ms": res.get("first_output_ms"),
                    "last_output_ms": res.get("last_output_ms"),
                    "e2e_ms": res.get("e2e_ms"),
                    "usage": res.get("usage"),
                }
                _write(rec)
                with lock:
                    records.append(rec)
                if res.get("status") != "ok":
                    ok = False
                    break
                assistant = {"role": "assistant", "content": res.get("content", "")}
                if res.get("reasoning"):
                    assistant["reasoning_content"] = res["reasoning"]
                history.append(assistant)
            sess_summary = {
                "type": "session",
                "session_id": index,
                "trajectory_id": traj.get("id"),
                "status": "ok" if ok else "error",
                "e2e_ms": round((time.perf_counter() - sess_start) * 1000.0, 1),
            }
            _write(sess_summary)
            with lock:
                sessions.append(sess_summary)

        with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
            futs = [pool.submit(_worker, idx) for idx in range(sessions_count)]
            for fut in as_completed(futs):
                fut.result()

    return records, sessions, max(time.perf_counter() - started, 1e-9)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base-url", default=None, help="Already-running OpenAI-compatible base URL (e.g. http://127.0.0.1:8000/v1)")
    ap.add_argument("--spawn-server", action="store_true", help="Launch and manage a local warp34 serve process")
    ap.add_argument("--warp34-bin", type=Path, default=DEFAULT_WARP34_BIN)
    ap.add_argument("--model", default="nchapman/Qwen3.8-27B-W4A16-HGPTQ")
    ap.add_argument("--revision", default=None)
    ap.add_argument("--served-model-name", default=None)
    ap.add_argument("--tp", type=int, default=2)
    ap.add_argument("--dp", type=int, default=1)
    ap.add_argument("--kv-format", default="tq4")
    ap.add_argument("--kv-pages", type=int, default=None)
    ap.add_argument("--max-model-len", type=int, default=262144)
    ap.add_argument("--max-num-seqs", type=int, default=None)
    ap.add_argument("--max-vram", default=None, help="VRAM budget for tiered expert offload (e.g. 12g, 8g)")
    ap.add_argument("--speculative", default="mtp", choices=("none", "mtp", "dflash", "dflash2"))
    ap.add_argument("--mtp-k", type=int, default=3)
    ap.add_argument("--draft-model", "--dflash-model", dest="draft_model", default=None)
    ap.add_argument("--reasoning-effort", default=None)
    ap.add_argument("--offline", action="store_true", default=True)
    ap.add_argument("--no-offline", dest="offline", action="store_false")
    ap.add_argument("--startup-timeout-s", type=float, default=300.0)
    ap.add_argument("--extra-serve-arg", dest="extra_serve_args", action="append", default=[])

    ap.add_argument("--fixture", type=Path, default=DEFAULT_FIXTURE)
    ap.add_argument("--workers", type=int, default=None, help="Concurrent workers (default: 4 on 1 GPU, 8 on 2 GPUs)")
    ap.add_argument("--sessions", type=int, default=None, help="Total trajectories to run (default: equals --workers)")
    ap.add_argument("--live-turns", type=int, default=16, help="Coalesced live LLM turns per trajectory (0 = all raw turns)")
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--tool-wait-scale", type=float, default=1.0, help="Scale factor for realistic per-tool waits (0 = disable)")
    ap.add_argument("--stagger-s", type=float, default=1.5, help="Initial ramp-up stagger between workers in seconds")
    ap.add_argument("--timeout-s", type=float, default=240.0)
    ap.add_argument("--seed", type=int, default=34)
    ap.add_argument("--cache-mode", default="unique", choices=("unique", "natural"))
    ap.add_argument("--enable-thinking", action="store_true", default=False)

    ap.add_argument("--output", type=Path, required=True, help="Output directory for report.md, summary.json, requests.jsonl")
    ap.add_argument("--min-completed-sessions", type=int, default=None)
    ap.add_argument("--max-errors", type=int, default=0)
    ap.add_argument("--min-peak-prompt-tokens", type=int, default=131072)
    ap.add_argument("--min-prefix-cache-hit-pct", type=float, default=70.0)
    ap.add_argument("--min-stream-tps-p50", type=float, default=0.0)
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if not args.spawn_server and not args.base_url:
        raise SystemExit("error: pass either --spawn-server or --base-url")
    if args.spawn_server and args.base_url:
        raise SystemExit("error: --spawn-server and --base-url are mutually exclusive")

    workers = args.workers if args.workers is not None else default_workers_for_gpus(args.tp, args.dp)
    sessions_count = args.sessions if args.sessions is not None else workers
    min_completed = (
        args.min_completed_sessions if args.min_completed_sessions is not None else sessions_count
    )

    args.output.mkdir(parents=True, exist_ok=True)
    fixture_data = load_fixture(args.fixture)
    proc: subprocess.Popen | None = None
    log_fh = None

    try:
        if args.spawn_server:
            port = pick_free_port()
            base_url = f"http://127.0.0.1:{port}/v1"
            cmd = build_serve_cmd(args, port)
            log_path = args.output / "warp34-server.log"
            log_fh = log_path.open("w", encoding="utf-8")
            print(f"[swe-traces] spawning server on :{port} ({workers} workers, {sessions_count} sessions): {' '.join(cmd)}", flush=True)
            proc = subprocess.Popen(
                cmd,
                stdout=log_fh,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            model_id = wait_for_server(base_url, proc, args.startup_timeout_s, log_path=log_path)
        else:
            base_url = args.base_url
            model_id = wait_for_server(base_url, None, 30.0)

        metrics_before = fetch_api_metrics(base_url)
        records, sessions, duration_s = run_sessions(
            base_url=base_url,
            model_id=model_id,
            fixture_data=fixture_data,
            workers=workers,
            sessions_count=sessions_count,
            live_turns=args.live_turns if args.live_turns > 0 else None,
            max_tokens=args.max_tokens,
            tool_wait_scale=args.tool_wait_scale,
            stagger_s=args.stagger_s,
            timeout_s=args.timeout_s,
            seed=args.seed,
            cache_mode=args.cache_mode,
            enable_thinking=args.enable_thinking,
            journal_path=args.output / "requests.jsonl",
        )
        metrics_after = fetch_api_metrics(base_url)
    finally:
        if proc is not None:
            stop_server(proc)
        if log_fh is not None:
            log_fh.close()

    gates = GateThresholds(
        min_completed_sessions=min_completed,
        max_errors=args.max_errors,
        min_peak_prompt_tokens=args.min_peak_prompt_tokens,
        min_prefix_cache_hit_pct=args.min_prefix_cache_hit_pct,
        min_stream_tps_p50=args.min_stream_tps_p50,
    )
    summary = summarize_run(records, sessions, duration_s, gates)
    config = {
        "model": args.model,
        "served_model_id": model_id,
        "tp": args.tp,
        "dp": args.dp,
        "speculative": args.speculative,
        "workers": workers,
        "sessions": sessions_count,
        "live_turns": args.live_turns,
        "max_tokens": args.max_tokens,
        "tool_wait_scale": args.tool_wait_scale,
        "stagger_s": args.stagger_s,
        "fixture": str(args.fixture),
    }
    full = {
        "config": config,
        "summary": summary,
        "metrics_before": metrics_before,
        "metrics_after": metrics_after,
    }
    (args.output / "summary.json").write_text(json.dumps(full, indent=2) + "\n", encoding="utf-8")
    md = render_markdown(summary, config)
    (args.output / "report.md").write_text(md, encoding="utf-8")
    print(md, flush=True)
    return 0 if summary["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
