import { snapshot } from "../fixtures";
import {
  MAX_SAMPLES,
  type Histogram,
  type Pool,
  type Snapshot,
} from "../metrics";
import type { MetricsState } from "../useMetrics";

export const scenarioIds = [
  "connecting",
  "idle",
  "steady",
  "busy",
  "router",
  "stale",
] as const;
export type ScenarioId = (typeof scenarioIds)[number];

// The same cumulative latency buckets (seconds) as the engine's telemetry sampler.
const bounds = [
  0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30, 60, 120,
];
function observe(hist: Histogram, seconds: number, count: number) {
  hist.count += count;
  hist.sum += seconds * count;
  hist.bounds.forEach((bound, i) => {
    if (seconds <= bound) hist.buckets[i] += count;
  });
}

function pool(capacity: number, active: number, cached: number): Pool {
  return { capacity, active, cached, free: capacity - active - cached };
}

function routerUsage(s: Snapshot): Snapshot["cascade_router"] {
  // Not all engine usage comes from routed turns (direct requests and assessments).
  const local = Math.floor(s.requests.completed * 0.7);
  const cloud = Math.floor(local / 3);
  const reassessed = Math.floor(cloud / 5);
  const spend = cloud * 0.0036;
  return {
    local_usage_tracked: true,
    total_requests: local + cloud,
    local_requests: local,
    cloud_requests: cloud,
    intake_cloud_requests: cloud - reassessed,
    reassess_cloud_requests: reassessed,
    router_fallbacks: Math.floor(local / 140),
    cloud_upstream_errors: 0,
    mean_router_latency_ms: 36,
    total_spend_usd: spend,
    models: [
      {
        model: s.model,
        is_local: true,
        requests: local,
        prompt_tokens: Math.floor(s.tokens.prompt * 0.7),
        cached_tokens: Math.floor(s.tokens.cached * 0.7),
        completion_tokens: Math.floor(s.tokens.generated * 0.7),
        spend_usd: 0,
      },
      {
        model: "openai/gpt-4.1",
        is_local: false,
        requests: cloud,
        prompt_tokens: cloud * 1200,
        cached_tokens: cloud * 128,
        completion_tokens: cloud * 180,
        spend_usd: spend,
      },
    ],
  };
}

function advance(s: Snapshot, tick: number, busy: boolean, repeats = 1) {
  const load = (1 + Math.sin(tick / 11) * 0.7 + Math.sin(tick / 4) * 0.3) / 2;
  const batch = (busy ? 4 : 1) + Math.round(load * (busy ? 3 : 1));
  const r = s.requests;
  r.running = (busy ? 8 : 1) + Math.round(load * (busy ? 8 : 2));
  r.waiting = busy ? 2 + Math.round(load * 6) : 0;
  for (let i = 0; i < batch; i++) {
    r.completed += repeats;
    const tail = r.completed % 13 === 0;
    const queue = (busy ? 0.07 : 0.003) * (1 + 3 * load);
    const ttft = queue + (tail ? 0.36 : 0.029) * (1 + 2 * load);
    const tokenTime = (busy ? 0.028 : 0.014) + 0.012 * load;
    const output = 32 + (r.completed % 47) + Math.round(load * 46);
    observe(s.latency.queue, queue, repeats);
    observe(s.latency.ttft, ttft, repeats);
    observe(s.latency.time_per_output_token, tokenTime, repeats);
    observe(s.latency.e2e, ttft + (output - 1) * tokenTime, repeats);
    const computed = 128 + (r.completed % 237);
    const cached = (busy ? 768 : 128) + Math.round(load * 256);
    s.tokens.computed += computed * repeats;
    s.tokens.cached += cached * repeats;
    s.tokens.prompt += (computed + cached) * repeats;
    s.tokens.generated += output * repeats;
    if (busy) {
      const rounds = Math.ceil(output / (2.4 + load));
      s.speculation.rounds += rounds * repeats;
      s.speculation.draft_tokens = s.speculation.rounds * 3;
      s.speculation.accepted_tokens += (output - rounds) * repeats;
    }
  }
  r.submitted = r.completed + r.running + r.waiting;
  s.http_responses.success = r.completed;
  s.pools.kv = pool(
    busy ? 8192 : 4096,
    r.running * 96,
    (busy ? 3072 : 1024) + Math.round(load * 512),
  );
  s.pools.gdn = pool(64, r.running, busy ? 30 : 12);
  if (busy)
    s.pools.gdn_checkpoints = {
      vram_capacity: 32,
      vram_used: 24 + Math.round(load * 6),
      host_capacity: 128,
      host_used: 80 + Math.round(load * 16),
    };
}

export function previewState(
  scenario: ScenarioId,
  sampleCount: number,
  missingInterval = false,
): MetricsState {
  if (
    !Number.isInteger(sampleCount) ||
    sampleCount < 1 ||
    sampleCount > MAX_SAMPLES
  )
    throw new RangeError(
      `sampleCount must be an integer from 1 to ${MAX_SAMPLES}`,
    );
  if (scenario === "connecting")
    return { connection: "connecting", error: null, history: [] };

  const busy = scenario === "busy";
  const s = snapshot({
    instance_id: "preview-engine",
    model: "Qwen/Qwen3.5-4B",
    config: {
      tp_size: 1,
      dp_size: busy ? 2 : 1,
      kv_format: "tq4",
      speculation: busy ? "mtp" : "none",
      max_model_len: 131072,
      ...(busy && { lora_adapters: ["sql-expert", "code-review"] }),
    },
    pools: { kv: pool(4096, 0, 0), gdn: pool(64, 0, 0) },
  });
  for (const hist of Object.values(s.latency)) {
    hist.bounds = [...bounds];
    hist.buckets = bounds.map(() => 0);
  }
  // Seed work before the visible window in one batch. Busy and router show
  // months of lifetime usage, while the plotted two-second deltas stay realistic.
  const daysOnline =
    busy || scenario === "router" ? 90 : scenario === "idle" ? 0 : 2;
  const priorSeconds = daysOnline * 86_400;
  if (priorSeconds) advance(s, 0, busy, priorSeconds / 2);
  // Replay recent traffic, keeping only the selected suffix. Changing the window
  // must never change the current counters, load, or last good (stale) sample.
  const history: Snapshot[] = [];
  const ticks = MAX_SAMPLES + 30;
  for (let tick = 1; tick <= ticks; tick++) {
    s.uptime_seconds = priorSeconds + tick * 2;
    if (scenario !== "idle") advance(s, tick, busy);
    if (tick <= ticks - sampleCount) continue;
    // Drop observations, not work: lifetime counters continue across the gap.
    if (missingInterval && tick >= ticks - 60 && tick < ticks - 45) continue;
    if (scenario === "router") s.cascade_router = routerUsage(s);
    history.push(structuredClone(s));
  }
  return scenario === "stale"
    ? {
        history,
        connection: "offline",
        error: "Metrics endpoint did not respond in time",
      }
    : { history, connection: "live", error: null };
}
