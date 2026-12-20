#!/usr/bin/env python3
"""Automated benchmark regression gate & Markdown comparison table generator.

Evaluates `warp34 bench` JSON summaries against per-card hardware baselines in
`tools/oracle/goldens/bench_baselines.json` (`rtx_3090_ti`, `rtx_3090`, `rtx_4090`) and
renders an apples-to-apples Markdown comparison table that explicitly separates:
  - Execution Mode: `Plain` vs Speculative (`MTP-3` / `DFlash2`)
  - Prompt Regime: `synthetic` (periodic seed for profiler/competitor alignment)
    vs `realistic` (non-repeating ChatML coding prompt measuring natural draft
    acceptance)

Checks both:
  1. Hard correctness invariants (`cuda_graph == True`, `radix.lossless_parity == True`,
     `vision.lossless_parity == True`, `vision.content_hash_isolated == True`, and
     expected `prompt_source` / `speculative` mode).
  2. Quantitative throughput, TTFT speedup, and speculative acceptance floors
     within a configurable tolerance (`--max-regression-pct`, default `12%`).

Can either audit pre-collected JSON files (`--input case_id=path.json`) or run
live `warp34 bench` invocations (`--live --suite quick|full` or `--case <id>`).
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import os
import pathlib
import subprocess
import sys
import tempfile
from typing import Any

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
DEFAULT_BASELINES_PATH = REPO_ROOT / "tools" / "oracle" / "goldens" / "bench_baselines.json"
DEFAULT_WARP34_BIN = REPO_ROOT / "target" / "release" / "warp34"

QUICK_SUITE_CASES: tuple[str, ...] = (
    "4b_tp1_plain",
    "4b_tp1_mtp_synth",
    "4b_tp1_mtp_synth_fixed",
    "4b_tp1_mtp_realistic",
    "4b_tp1_mtp_realistic_fixed",
)

FULL_SUITE_CASES: tuple[str, ...] = (
    "4b_tp1_plain",
    "4b_tp1_mtp_synth",
    "4b_tp1_mtp_synth_fixed",
    "4b_tp1_mtp_realistic",
    "4b_tp1_mtp_realistic_fixed",
    "4b_tp2_plain",
    "4b_tp2_mtp_synth",
    "4b_tp2_mtp_synth_fixed",
    "9b_tp1_lora_heretic",
    "27b_tp2_plain",
    "27b_tp2_mtp_synth",
    "27b_tp2_mtp_synth_fixed",
    "27b_tp2_dflash2_synth",
    "27b_tp2_dflash2_synth_fixed",
    "qwen4_35b_tp1_plain",
    "qwen4_35b_tp1_mtp_synth",
    "qwen4_35b_tp1_dflash2_synth",
    "qwen4_35b_tp2_plain",
    "qwen4_35b_tp2_mtp_synth",
    "qwen4_35b_tp2_dflash2_synth",
    "qwen4_35b_tp1_offload_16g_plain",
    "qwen4_35b_tp1_offload_16g_plain_sched",
    "qwen4_35b_tp1_offload_16g_mtp",
    "qwen4_35b_tp1_offload_16g_mtp_sched",
    "qwen4_35b_tp1_offload_16g_dflash2",
    "qwen4_35b_tp1_offload_8g_plain",
    "qwen4_35b_tp1_offload_8g_mtp",
    "qwen4_35b_tp1_offload_8g_dflash2",
    "flash_next_tp2_mtp_synth",
    "flash_next_tp2_mtp_synth_fixed",
    "muse_glimmer_30b_tp1_dflash2_synth",
    "muse_glimmer_30b_tp2_plain",
    "muse_glimmer_30b_tp2_dflash2_synth",
)


@dataclasses.dataclass(frozen=True)
class MetricComparison:
    metric: str
    measured: float
    baseline: float
    floor: float
    delta_pct: float
    passed: bool


@dataclasses.dataclass(frozen=True)
class CaseEvaluation:
    case_id: str
    label: str
    arch: str
    mode_label: str
    prompt_source: str
    tp: int
    decode_tok_per_s: float | None
    prefill_tok_per_s: float | None
    mean_accepted_drafts: float | None
    radix_ttft_speedup_x: float | None
    scheduler_decode_tok_per_s: float | None
    vision_ttft_speedup_x: float | None
    baseline_decode_tok_per_s: float | None
    decode_delta_pct: float | None
    competitor_summary: str
    metrics: tuple[MetricComparison, ...]
    invariant_failures: tuple[str, ...]
    max_regression_pct: float = 12.0

    @property
    def profile(self) -> str:
        return self.arch

    @property
    def passed(self) -> bool:
        return not self.invariant_failures and all(m.passed for m in self.metrics)


PROFILE_ALIASES: dict[str, str] = {
    "rtx_3090_ti": "rtx_3090_ti",
    "rtx3090ti": "rtx_3090_ti",
    "3090_ti": "rtx_3090_ti",
    "3090ti": "rtx_3090_ti",
    "sm_86": "rtx_3090_ti",
    "8.6": "rtx_3090_ti",
    "86": "rtx_3090_ti",
    "rtx_3090": "rtx_3090",
    "rtx3090": "rtx_3090",
    "3090": "rtx_3090",
    "rtx_4090": "rtx_4090",
    "rtx4090": "rtx_4090",
    "4090": "rtx_4090",
    "sm_89": "rtx_4090",
    "8.9": "rtx_4090",
    "89": "rtx_4090",
}

PROFILE_TO_LEGACY_ARCH: dict[str, str] = {
    "rtx_3090_ti": "sm_86",
    "rtx_3090": "sm_86",
    "rtx_4090": "sm_89",
}


def normalize_arch(raw: str) -> str:
    """Normalize compute capability strings (`8.6`, `86`, `sm_86`) or profile names to `sm_XX`."""
    cleaned = raw.strip().lower().replace("-", "_").replace(" ", "_")
    if cleaned in PROFILE_TO_LEGACY_ARCH:
        return PROFILE_TO_LEGACY_ARCH[cleaned]
    if cleaned.startswith("sm_"):
        cleaned = cleaned[3:]
    cleaned = cleaned.replace(".", "")
    if cleaned in ("86", "89"):
        return f"sm_{cleaned}"
    raise ValueError(f"unsupported or unrecognized CUDA architecture {raw!r} (expected sm_86 or sm_89)")


def normalize_profile(raw: str) -> str:
    """Normalize a hardware profile or legacy arch alias to `rtx_3090_ti`, `rtx_3090`, or `rtx_4090`."""
    cleaned = raw.strip().lower().replace("-", "_").replace(" ", "_")
    if cleaned in PROFILE_ALIASES:
        return PROFILE_ALIASES[cleaned]
    raise ValueError(
        f"unsupported or unrecognized hardware profile {raw!r} "
        "(expected rtx_3090_ti, rtx_3090, rtx_4090, or alias 3090/3090ti/4090/sm_86/sm_89)"
    )


def profile_from_gpu_info(gpu_name: str, compute_cap: str) -> str:
    """Infer canonical hardware profile from GPU name and compute capability."""
    name_lower = gpu_name.strip().lower()
    if "rtx 3090 ti" in name_lower:
        return "rtx_3090_ti"
    if "rtx 3090" in name_lower:
        return "rtx_3090"
    if "rtx 4090" in name_lower:
        return "rtx_4090"
    arch = normalize_arch(compute_cap)
    if arch == "sm_86":
        return "rtx_3090"
    if arch == "sm_89":
        return "rtx_4090"
    raise ValueError(
        f"unsupported GPU {gpu_name!r} (compute capability {compute_cap!r})"
    )


def resolve_hardware_baseline(hw_map: dict[str, Any], profile: str) -> dict[str, Any]:
    """Resolve a case's hardware baseline dict by exact profile key, falling back to legacy sm_XX."""
    norm_profile = normalize_profile(profile)
    if norm_profile in hw_map:
        return hw_map[norm_profile]
    legacy_arch = PROFILE_TO_LEGACY_ARCH.get(norm_profile)
    if legacy_arch and legacy_arch in hw_map:
        return hw_map[legacy_arch]
    return {}


def detect_host_profile(
    env_override: str | None = None,
    cuda_visible_devices: str | None = None,
) -> tuple[str, int]:
    """Detect `(profile, gpu_count)` from `nvidia-smi` (respecting `CUDA_VISIBLE_DEVICES`) or an explicit/env override."""
    override = (
        env_override
        if env_override is not None
        else os.environ.get("WARP34_BENCH_PROFILE")
    )
    if override is not None:
        override = override.strip() or None

    cvd = (
        cuda_visible_devices
        if cuda_visible_devices is not None
        else os.environ.get("CUDA_VISIBLE_DEVICES")
    )
    cmd = ["nvidia-smi", "--query-gpu=name,compute_cap", "--format=csv,noheader"]
    gpu_rows: list[tuple[str, str]] = []
    if cvd is not None:
        cvd_clean = cvd.strip()
        if cvd_clean and cvd_clean not in ("-1", "none", "NoDevFiles"):
            cmd.extend(["-i", cvd_clean])
            try:
                proc = subprocess.run(cmd, check=True, capture_output=True, text=True)
                for line in proc.stdout.splitlines():
                    line = line.strip()
                    if not line:
                        continue
                    if "," in line:
                        name, cap = (part.strip() for part in line.split(",", 1))
                        gpu_rows.append((name, cap))
                    else:
                        gpu_rows.append(("", line))
            except (FileNotFoundError, subprocess.SubprocessError):
                gpu_rows = []
    else:
        try:
            proc = subprocess.run(cmd, check=True, capture_output=True, text=True)
            for line in proc.stdout.splitlines():
                line = line.strip()
                if not line:
                    continue
                if "," in line:
                    name, cap = (part.strip() for part in line.split(",", 1))
                    gpu_rows.append((name, cap))
                else:
                    gpu_rows.append(("", line))
        except (FileNotFoundError, subprocess.SubprocessError):
            gpu_rows = []

    gpu_count = len(gpu_rows)
    if override:
        return normalize_profile(override), max(gpu_count, 1)
    if not gpu_rows:
        raise RuntimeError(
            "unable to query GPU name/compute capability via nvidia-smi; "
            "pass --profile rtx_3090_ti|rtx_3090|rtx_4090 or set WARP34_BENCH_PROFILE"
        )
    return profile_from_gpu_info(gpu_rows[0][0], gpu_rows[0][1]), gpu_count


def detect_host_arch(
    env_override: str | None = None,
    cuda_visible_devices: str | None = None,
) -> tuple[str, int]:
    """Backwards-compatible alias for `detect_host_profile`."""
    return detect_host_profile(
        env_override=env_override,
        cuda_visible_devices=cuda_visible_devices,
    )


def load_baselines(path: pathlib.Path = DEFAULT_BASELINES_PATH) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict) or "cases" not in data or not isinstance(data["cases"], dict):
        raise ValueError(f"invalid benchmark baselines schema in {path}")
    return data


def extract_decode_section(payload: dict[str, Any]) -> dict[str, Any]:
    """Return the decode summary dict from either `--stage all` or `--stage decode` JSON."""
    if isinstance(payload.get("decode"), dict):
        return payload["decode"]
    return payload


DEFAULT_MAX_REGRESSION_PCT: float = 12.0
DEFAULT_ACCEPTANCE_TOLERANCE: float = 0.25


def case_applies_to_profile(case_spec: dict[str, Any], profile: str) -> bool:
    """A case with an explicit `profiles` list is deliberately scoped to those hardware profiles."""
    declared = case_spec.get("profiles")
    if not declared:
        return True
    return normalize_profile(profile) in {normalize_profile(str(p)) for p in declared}


def format_mode_label(speculative: str | None, case_spec: dict[str, Any]) -> str:
    if speculative in ("mtp", "dflash2"):
        label = f"MTP-{case_spec.get('mtp_k', 3)}" if speculative == "mtp" else "DFlash2"
        # The latency-driven adaptive controller makes speculative results vary run to run, so
        # the draft mode is part of a case's identity (fixed cases are bit-reproducible).
        return f"{label} ({'adaptive' if case_spec.get('adaptive_draft', True) else 'fixed k'})"
    extra = case_spec.get("extra_args") or []
    if "--active-lora" in extra:
        idx = extra.index("--active-lora")
        if idx + 1 < len(extra):
            return f"Plain + LoRA ({extra[idx + 1]})"
    return "Plain"


def format_competitor_summary(
    decode_tok_per_s: float | None,
    competitors: dict[str, Any],
) -> str:
    if not competitors:
        return "—"
    parts: list[str] = []
    for comp_key, comp in competitors.items():
        comp_tps = comp.get("decode_tok_per_s")
        comp_label = comp.get("label", comp_key)
        if isinstance(comp_tps, (int, float)) and comp_tps > 0:
            if decode_tok_per_s is not None and decode_tok_per_s > 0:
                speedup = decode_tok_per_s / float(comp_tps)
                parts.append(f"**{speedup:.2f}x** vs {comp_label} ({comp_tps:.1f})")
            else:
                parts.append(f"{comp_label}: {comp_tps:.1f}")
    return "; ".join(parts) if parts else "—"


def _saturated_at(receipt: dict[str, Any], width: int) -> bool:
    peaks = receipt.get("turn_peak_active")
    return (
        type(receipt.get("max_active_seqs")) is int
        and receipt["max_active_seqs"] == width
        and isinstance(peaks, list)
        and len(peaks) == 2
        and all(type(peak) is int and peak == width for peak in peaks)
    )


def evaluate_case(
    case_id: str,
    payload: dict[str, Any],
    baselines_doc: dict[str, Any],
    arch: str,
    max_regression_pct: float | None = None,
    acceptance_tolerance: float | None = None,
) -> CaseEvaluation:
    cases = baselines_doc.get("cases", {})
    if case_id not in cases:
        raise KeyError(f"unknown benchmark case {case_id!r} (known: {', '.join(sorted(cases))})")
    case_spec = cases[case_id]
    # Adaptive cases key their `k*` off measured latency, so their baselines are single samples of
    # a noisy process and declare a wider band than the bit-reproducible fixed-k twins. An explicit
    # caller/CLI override takes precedence over per-case defaults so tightening `--max-regression-pct`
    # is never silently ignored.
    tolerance = case_spec.get("tolerance") or {}
    eff_max_regression_pct = (
        float(max_regression_pct)
        if max_regression_pct is not None
        else float(tolerance.get("max_regression_pct", DEFAULT_MAX_REGRESSION_PCT))
    )
    eff_acceptance_tolerance = (
        float(acceptance_tolerance)
        if acceptance_tolerance is not None
        else float(tolerance.get("acceptance_tolerance", DEFAULT_ACCEPTANCE_TOLERANCE))
    )
    max_regression_pct = eff_max_regression_pct
    acceptance_tolerance = eff_acceptance_tolerance
    hw_map = case_spec.get("hardware", {})
    norm_profile = normalize_profile(arch)
    hw_base = resolve_hardware_baseline(hw_map, norm_profile)

    decode = extract_decode_section(payload)
    radix = payload.get("radix") if isinstance(payload.get("radix"), dict) else None
    scheduler = (
        payload
        if case_spec.get("stage") == "scheduler"
        else (payload.get("scheduler") if isinstance(payload.get("scheduler"), dict) else None)
    )
    vision = payload.get("vision") if isinstance(payload.get("vision"), dict) else None

    invariant_failures: list[str] = []

    if not hw_base:
        invariant_failures.append(
            f"{case_id}: no hardware baseline entry defined for profile {norm_profile}"
        )

    is_scheduler_only = case_spec.get("stage") == "scheduler"
    expected_spec = case_spec.get("speculative")
    actual_spec = decode.get("speculative", payload.get("speculative"))
    if is_scheduler_only:
        if expected_spec is not None:
            sched_rounds = (scheduler or {}).get("verify_rounds")
            if type(sched_rounds) is not int or sched_rounds <= 0:
                invariant_failures.append(
                    f"{case_id}: expected positive scheduler.verify_rounds, got {sched_rounds!r}"
                )
    elif actual_spec != expected_spec:
        invariant_failures.append(
            f"{case_id}: expected speculative={expected_spec!r}, got {actual_spec!r}"
        )

    expected_prompt_source = case_spec.get("prompt_source")
    actual_prompt_source = decode.get("prompt_source", "synthetic")
    if expected_prompt_source and actual_prompt_source != expected_prompt_source:
        invariant_failures.append(
            f"{case_id}: expected prompt_source={expected_prompt_source!r}, got {actual_prompt_source!r}"
        )

    expected_tp = int(case_spec.get("tp", 1))
    actual_tp = int(decode.get("tp", payload.get("tp", 1)))
    if actual_tp != expected_tp:
        invariant_failures.append(f"{case_id}: expected tp={expected_tp}, got {actual_tp}")

    if not is_scheduler_only and decode.get("cuda_graph") is not True:
        invariant_failures.append(
            f"{case_id}: expected decode.cuda_graph=True, got {decode.get('cuda_graph')!r}"
        )

    if radix is not None and radix.get("lossless_parity") is not True:
        invariant_failures.append(
            f"{case_id}: radix.lossless_parity={radix.get('lossless_parity')!r} (expected True)"
        )

    if vision is not None and not vision.get("skipped", False):
        if vision.get("lossless_parity") is not True:
            invariant_failures.append(
                f"{case_id}: vision.lossless_parity={vision.get('lossless_parity')!r} (expected True)"
            )
        if vision.get("content_hash_isolated") is not True:
            invariant_failures.append(
                f"{case_id}: vision.content_hash_isolated={vision.get('content_hash_isolated')!r} (expected True)"
            )

    decode_tps = _as_opt_float(decode.get("decode_tok_per_s"))
    prefill_tps = _as_opt_float(decode.get("prefill_tok_per_s"))
    mean_acc = _as_opt_float(decode.get("mean_accepted_drafts"))
    if expected_spec is not None and case_spec.get("stage") != "scheduler":
        rounds = decode.get("verify_rounds")
        positive_acceptance = mean_acc is not None and math.isfinite(mean_acc) and mean_acc > 0
        if type(rounds) is not int or rounds <= 0 or not positive_acceptance:
            invariant_failures.append(f"{case_id}: expected positive decode.verify_rounds and mean_accepted_drafts")

        if case_spec.get("stage") == "all":
            sched = scheduler or {}
            batch = case_spec["batch_size"]
            if sched.get("batch_size") != batch:
                invariant_failures.append(f"{case_id}: expected scheduler.batch_size={batch}")
            rounds = sched.get("verify_rounds")
            min_rounds = 1
            if case_id.removesuffix("_fixed") == "35b_tp2_mtp_synth":
                # Pin baseline occupancy independently of what the receipt claims.
                width = case_spec.get("max_active_seqs", min(batch, 8))
                experts = decode.get("num_experts")
                if (
                    expected_spec != "mtp" or type(experts) is not int or experts < 64
                    or type(width) is not int or not 1 <= width <= min(batch, 8)
                    or not _saturated_at(sched, width)
                ):
                    invariant_failures.append(f"{case_id}: expected a saturated sparse MTP B{width} scheduler workload")
                elif width > 4:
                    probe = sched.get("mtp_probe")
                    if (
                        not isinstance(probe, dict) or probe.get("batch_size") != 4
                        or not _saturated_at(probe, 4)
                        or type(probe.get("verify_rounds")) is not int or probe["verify_rounds"] <= 0
                    ):
                        invariant_failures.append(f"{case_id}: expected positive scheduled MTP rounds on the B4 probe")
                    min_rounds = 0
                elif "mtp_probe" in sched:
                    invariant_failures.append(f"{case_id}: unexpected MTP probe at scheduler width {width}")
            if type(rounds) is not int or rounds < min_rounds:
                invariant_failures.append(f"{case_id}: expected scheduler.verify_rounds >= {min_rounds}, got {rounds!r}")

    min_peak_active = case_spec.get("min_peak_active")
    if isinstance(min_peak_active, int) and min_peak_active > 0:
        peaks = (scheduler or {}).get("turn_peak_active")
        if (
            not isinstance(peaks, list)
            or not peaks
            or not all(type(p) is int and p >= min_peak_active for p in peaks)
        ):
            invariant_failures.append(
                f"{case_id}: expected scheduler.turn_peak_active >= {min_peak_active}, got {peaks!r}"
            )

    radix_speedup = _as_opt_float(radix.get("ttft_speedup_x")) if radix else None
    sched_decode_tps = (
        _as_opt_float(scheduler.get("aggregate_decode_tok_per_s")) if scheduler else None
    )
    sched_total_tps = _as_opt_float(scheduler.get("total_tok_per_s")) if scheduler else None
    vision_speedup = (
        _as_opt_float(vision.get("ttft_speedup_x"))
        if (vision and not vision.get("skipped", False))
        else None
    )

    measured_lookup: dict[str, float | None] = {
        "decode_tok_per_s": decode_tps,
        "prefill_tok_per_s": prefill_tps,
        "mean_accepted_drafts": mean_acc,
        "radix_ttft_speedup_x": radix_speedup,
        "scheduler_aggregate_decode_tok_per_s": sched_decode_tps,
        "scheduler_total_tok_per_s": sched_total_tps,
        "vision_ttft_speedup_x": vision_speedup,
    }

    comparisons: list[MetricComparison] = []
    scale = max(0.0, 1.0 - max_regression_pct / 100.0)

    for metric_name, measured_val in measured_lookup.items():
        if metric_name not in hw_base:
            continue
        base_val = float(hw_base[metric_name])
        if measured_val is None:
            invariant_failures.append(
                f"{case_id}: missing measured metric {metric_name!r} (baseline {base_val:.2f})"
            )
            continue
        if metric_name == "mean_accepted_drafts":
            floor_val = max(0.1, min(base_val * scale, base_val - acceptance_tolerance))
        elif metric_name.endswith("_speedup_x"):
            # TTFT warm/cold ratios have slightly higher run-to-run jitter on sub-6ms warm prefills
            floor_val = max(1.5, base_val * max(0.0, 1.0 - (max_regression_pct + 8.0) / 100.0))
        else:
            floor_val = base_val * scale
        delta_pct = ((measured_val - base_val) / base_val * 100.0) if base_val > 0 else 0.0
        passed = measured_val >= floor_val
        comparisons.append(
            MetricComparison(
                metric=metric_name,
                measured=measured_val,
                baseline=base_val,
                floor=floor_val,
                delta_pct=delta_pct,
                passed=passed,
            )
        )

    base_decode_tps = _as_opt_float(hw_base.get("decode_tok_per_s"))
    decode_delta_pct = (
        ((decode_tps - base_decode_tps) / base_decode_tps * 100.0)
        if (decode_tps is not None and base_decode_tps is not None and base_decode_tps > 0)
        else None
    )

    return CaseEvaluation(
        case_id=case_id,
        label=case_spec.get("label", case_id),
        arch=norm_profile,
        mode_label=format_mode_label(expected_spec, case_spec),
        prompt_source=actual_prompt_source,
        tp=actual_tp,
        decode_tok_per_s=decode_tps,
        prefill_tok_per_s=prefill_tps,
        mean_accepted_drafts=mean_acc,
        radix_ttft_speedup_x=radix_speedup,
        scheduler_decode_tok_per_s=sched_decode_tps,
        vision_ttft_speedup_x=vision_speedup,
        baseline_decode_tok_per_s=base_decode_tps,
        decode_delta_pct=decode_delta_pct,
        competitor_summary=format_competitor_summary(
            decode_tps, case_spec.get("competitors", {})
        ),
        metrics=tuple(comparisons),
        invariant_failures=tuple(invariant_failures),
        max_regression_pct=max_regression_pct,
    )


def _as_opt_float(val: Any) -> float | None:
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        return float(val)
    return None


def render_markdown_report(
    evaluations: list[CaseEvaluation],
    arch: str,
    max_regression_pct: float | None = None,
) -> str:
    lines: list[str] = []
    passed_count = sum(1 for e in evaluations if e.passed)
    total_count = len(evaluations)
    status_badge = "PASS" if passed_count == total_count else "FAIL"

    eff_bands = sorted({ev.max_regression_pct for ev in evaluations})
    if len(eff_bands) > 1:
        band_str = f"{eff_bands[0]:.1f}%–{eff_bands[-1]:.1f}%"
    elif len(eff_bands) == 1:
        band_str = f"{eff_bands[0]:.1f}%"
    else:
        fallback = DEFAULT_MAX_REGRESSION_PCT if max_regression_pct is None else max_regression_pct
        band_str = f"{fallback:.1f}%"

    lines.append(
        f"### `warp34 bench` Regression & Comparison Report (`{arch}`, `{status_badge}` {passed_count}/{total_count}, max regression `{band_str}`)"
    )
    lines.append("")
    lines.append(
        "| Case | Mode | Prompt | TP | Decode (`tok/s`) | Baseline (`tok/s`) | Delta | Draft Accept | B=8 Sched (`tok/s`) | Radix TTFT | Competitor Reference | Status |"
    )
    lines.append(
        "| :--- | :--- | :--- | :-: | ---: | ---: | ---: | ---: | ---: | ---: | :--- | :-: |"
    )

    for ev in evaluations:
        dec_str = f"**{ev.decode_tok_per_s:.1f}**" if ev.decode_tok_per_s is not None else "—"
        base_str = (
            f"{ev.baseline_decode_tok_per_s:.1f}"
            if ev.baseline_decode_tok_per_s is not None
            else "—"
        )
        delta_str = (
            f"{ev.decode_delta_pct:+.1f}%" if ev.decode_delta_pct is not None else "—"
        )
        acc_str = (
            f"{ev.mean_accepted_drafts:.2f}" if ev.mean_accepted_drafts is not None else "—"
        )
        sched_str = (
            f"{ev.scheduler_decode_tok_per_s:.1f}"
            if ev.scheduler_decode_tok_per_s is not None
            else "—"
        )
        radix_str = (
            f"{ev.radix_ttft_speedup_x:.2f}x"
            if ev.radix_ttft_speedup_x is not None
            else "—"
        )
        status_str = "PASS" if ev.passed else "FAIL"
        lines.append(
            f"| `{ev.case_id}` | {ev.mode_label} | `{ev.prompt_source}` | {ev.tp} | {dec_str} | {base_str} | {delta_str} | {acc_str} | {sched_str} | {radix_str} | {ev.competitor_summary} | **{status_str}** |"
        )

    failures: list[str] = []
    for ev in evaluations:
        for inv in ev.invariant_failures:
            failures.append(inv)
        for m in ev.metrics:
            if not m.passed:
                failures.append(
                    f"{ev.case_id}.{m.metric}: measured {m.measured:.2f} < floor {m.floor:.2f} "
                    f"(baseline {m.baseline:.2f}, {m.delta_pct:+.1f}%)"
                )

    if failures:
        lines.append("")
        lines.append("#### Regression / Invariant Failures")
        for f in failures:
            lines.append(f"- {f}")

    return "\n".join(lines)


def build_bench_command(
    warp34_bin: pathlib.Path,
    case_spec: dict[str, Any],
    out_json: pathlib.Path,
) -> list[str]:
    cmd = [
        str(warp34_bin),
        "bench",
        "--offline",
        "--model",
        str(case_spec["model"]),
        "--tp",
        str(case_spec.get("tp", 1)),
        "--stage",
        str(case_spec.get("stage", "all")),
        "--kv-format",
        str(case_spec.get("kv_format", "tq4")),
        "--prompt-len",
        str(case_spec.get("prompt_len", 128)),
        "--gen-len",
        str(case_spec.get("gen_len", 128)),
        "--batch-size",
        str(case_spec.get("batch_size", 8)),
    ]
    spec = case_spec.get("speculative")
    if spec == "mtp":
        cmd.extend(["--speculative", "mtp", "--mtp-k", str(case_spec.get("mtp_k", 3))])
    elif spec == "dflash2":
        cmd.extend(
            [
                "--speculative",
                "dflash2",
                "--draft-model",
                str(case_spec["draft_model"]),
            ]
        )
    if spec in ("mtp", "dflash2"):
        # Pin the draft mode instead of inheriting the product default (`--adaptive-draft`).
        cmd.append("--adaptive-draft" if case_spec.get("adaptive_draft", True) else "--no-adaptive-draft")
    for arg in case_spec.get("extra_args", []):
        cmd.append(str(arg))
    cmd.extend(["--out", str(out_json)])
    return cmd


def parse_input_spec(spec: str) -> tuple[str, pathlib.Path]:
    if "=" not in spec:
        raise ValueError(
            f"invalid --input {spec!r}; expected format <case_id>=<path/to/output.json>"
        )
    case_id, raw_path = spec.split("=", 1)
    return case_id.strip(), pathlib.Path(raw_path.strip())


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--baselines",
        type=pathlib.Path,
        default=DEFAULT_BASELINES_PATH,
        help="Path to bench_baselines.json",
    )
    parser.add_argument(
        "--profile",
        "--arch",
        dest="profile",
        type=str,
        default=None,
        help="Target hardware profile (rtx_3090_ti, rtx_3090, rtx_4090, or alias 3090/3090ti/4090/sm_86/sm_89); auto-detected via nvidia-smi or WARP34_BENCH_PROFILE if omitted",
    )
    parser.add_argument(
        "--max-regression-pct",
        type=float,
        default=None,
        help="Override maximum allowed throughput regression percentage below baseline for all cases (default: 12.0, or per-case tolerance when declared)",
    )
    parser.add_argument(
        "--input",
        action="append",
        default=[],
        metavar="CASE_ID=JSON_PATH",
        help="Evaluate an existing warp34 bench JSON file for CASE_ID (repeatable)",
    )
    parser.add_argument(
        "--live",
        action="store_true",
        help="Run warp34 bench live for selected cases",
    )
    parser.add_argument(
        "--suite",
        choices=("quick", "full"),
        default="quick",
        help="Preset suite when running with --live and no explicit --case (default: quick)",
    )
    parser.add_argument(
        "--case",
        action="append",
        default=[],
        dest="cases",
        help="Specific case ID(s) from bench_baselines.json to run in --live mode",
    )
    parser.add_argument(
        "--warp34-bin",
        type=pathlib.Path,
        default=DEFAULT_WARP34_BIN,
        help="Path to compiled warp34 release binary",
    )
    parser.add_argument(
        "--out-dir",
        type=pathlib.Path,
        default=None,
        help="Optional directory to persist per-case JSONs and summary.md",
    )
    parser.add_argument(
        "--markdown-out",
        type=pathlib.Path,
        default=None,
        help="Optional path to write the rendered Markdown report",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Fail non-zero if any selected live case is skipped due to GPU count or missing arch baseline",
    )
    args = parser.parse_args(argv)

    baselines_doc = load_baselines(args.baselines)
    all_cases = baselines_doc["cases"]

    if not args.input and not args.live:
        parser.error("pass at least one --input CASE_ID=PATH or --live")

    profile, gpu_count = detect_host_profile(args.profile)
    evaluations: list[CaseEvaluation] = []

    for item in args.input:
        case_id, json_path = parse_input_spec(item)
        with json_path.open("r", encoding="utf-8") as f:
            payload = json.load(f)
        evaluations.append(
            evaluate_case(
                case_id=case_id,
                payload=payload,
                baselines_doc=baselines_doc,
                arch=profile,
                max_regression_pct=args.max_regression_pct,
            )
        )

    if args.live:
        if not args.warp34_bin.exists():
            print(
                f"error: warp34 binary not found at {args.warp34_bin}; run `mise run build` first",
                file=sys.stderr,
            )
            return 2
        selected = (
            tuple(args.cases)
            if args.cases
            else (QUICK_SUITE_CASES if args.suite == "quick" else FULL_SUITE_CASES)
        )
        out_root_ctx = (
            tempfile.TemporaryDirectory(prefix="warp34_bench_gate_")
            if args.out_dir is None
            else None
        )
        try:
            out_dir = (
                 pathlib.Path(out_root_ctx.name)
                if out_root_ctx is not None
                else args.out_dir
            )
            assert out_dir is not None
            out_dir.mkdir(parents=True, exist_ok=True)
            skipped_cases: list[str] = []
            for case_id in selected:
                if case_id not in all_cases:
                    print(f"error: unknown case {case_id!r}", file=sys.stderr)
                    return 2
                case_spec = all_cases[case_id]
                req_tp = int(case_spec.get("tp", 1))
                if not case_applies_to_profile(case_spec, profile):
                    # Deliberately scoped case (e.g. a fixed-k twin baselined on one card so
                    # far): not applicable here, so not a `--strict` skip.
                    print(
                        f"[bench-gate] {case_id}: not applicable to {profile} (declared profiles: {case_spec.get('profiles')})",
                        file=sys.stderr,
                    )
                    continue
                if req_tp > gpu_count:
                    msg = f"{case_id}: requires TP={req_tp}, found {gpu_count} visible GPU(s)"
                    print(f"[bench-gate] skipping {msg}", file=sys.stderr)
                    skipped_cases.append(msg)
                    continue
                if not resolve_hardware_baseline(case_spec.get("hardware", {}), profile):
                    msg = f"{case_id}: no baseline for {profile}"
                    print(f"[bench-gate] skipping {msg}", file=sys.stderr)
                    skipped_cases.append(msg)
                    continue
                out_json = out_dir / f"{case_id}.json"
                cmd = build_bench_command(args.warp34_bin, case_spec, out_json)
                print(f"[bench-gate] running {case_id}: {' '.join(cmd)}", file=sys.stderr)
                proc = subprocess.run(cmd, check=False, capture_output=True, text=True)
                if proc.returncode != 0:
                    tail = (proc.stderr or proc.stdout or "").strip().splitlines()[-8:]
                    summary_err = " | ".join(tail) if tail else f"exit code {proc.returncode}"
                    print(
                        f"[bench-gate] {case_id} command failed (exit {proc.returncode}):\n{proc.stderr}",
                        file=sys.stderr,
                    )
                    evaluations.append(
                        CaseEvaluation(
                            case_id=case_id,
                            label=str(case_spec.get("label", case_id)),
                            arch=profile,
                            mode_label=format_mode_label(case_spec.get("speculative"), case_spec),
                            prompt_source=str(case_spec.get("prompt_source", "synthetic")),
                            tp=req_tp,
                            decode_tok_per_s=None,
                            prefill_tok_per_s=None,
                            mean_accepted_drafts=None,
                            radix_ttft_speedup_x=None,
                            scheduler_decode_tok_per_s=None,
                            vision_ttft_speedup_x=None,
                            baseline_decode_tok_per_s=None,
                            decode_delta_pct=None,
                            competitor_summary="—",
                            metrics=(),
                            invariant_failures=(
                                f"{case_id}: command failed (exit {proc.returncode}): {summary_err}",
                            ),
                        )
                    )
                    continue
                with out_json.open("r", encoding="utf-8") as f:
                    payload = json.load(f)
                evaluations.append(
                    evaluate_case(
                        case_id=case_id,
                        payload=payload,
                        baselines_doc=baselines_doc,
                        arch=profile,
                        max_regression_pct=args.max_regression_pct,
                    )
                )
            if args.strict and skipped_cases:
                for msg in skipped_cases:
                    cid = msg.split(":", 1)[0]
                    spec = all_cases.get(cid, {})
                    evaluations.append(
                        CaseEvaluation(
                            case_id=cid,
                            label=str(spec.get("label", cid)),
                            arch=profile,
                            mode_label=format_mode_label(spec.get("speculative"), spec),
                            prompt_source=str(spec.get("prompt_source", "synthetic")),
                            tp=int(spec.get("tp", 0)),
                            decode_tok_per_s=None,
                            prefill_tok_per_s=None,
                            mean_accepted_drafts=None,
                            radix_ttft_speedup_x=None,
                            scheduler_decode_tok_per_s=None,
                            vision_ttft_speedup_x=None,
                            baseline_decode_tok_per_s=None,
                            decode_delta_pct=None,
                            competitor_summary="—",
                            metrics=(),
                            invariant_failures=(f"strict mode: skipped {msg}",),
                        )
                    )
        finally:
            if out_root_ctx is not None:
                out_root_ctx.cleanup()

    report = render_markdown_report(
        evaluations=evaluations,
        arch=profile,
        max_regression_pct=args.max_regression_pct,
    )
    print(report)

    if args.markdown_out is not None:
        args.markdown_out.parent.mkdir(parents=True, exist_ok=True)
        args.markdown_out.write_text(report + "\n", encoding="utf-8")
    elif args.out_dir is not None:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        (args.out_dir / "summary.md").write_text(report + "\n", encoding="utf-8")

    return 0 if (evaluations and all(ev.passed for ev in evaluations)) else 1


if __name__ == "__main__":
    raise SystemExit(main())
