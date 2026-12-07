import { describe, expect, it } from "vitest";
import {
  appendSnapshot,
  counterRate,
  histogramDelta,
  hydrateHistory,
  parseSnapshot,
  percentile,
  quantile,
  ratio,
  recentHistogram,
  MAX_SAMPLES,
} from "./metrics";
import { histogram, snapshot } from "./fixtures";
import { normalizeChartPoints } from "./Chart";

describe("shared metric derivations", () => {
  it("has no invented rates or percentiles before observations", () => {
    const samples = [snapshot()];
    expect(counterRate(samples, (s) => s.tokens.generated)).toBeNull();
    expect(quantile(histogram(), 0.95)).toBeNull();
    expect(recentHistogram(samples, "ttft")).toBeNull();
    expect(ratio(0, 0)).toBeNull();
  });
  it("uses engine elapsed time and accepted output counters for throughput", () => {
    const first = snapshot();
    const last = snapshot({
      uptime_seconds: 102,
      tokens: { ...first.tokens, generated: 120 },
    });
    expect(counterRate([first, last], (s) => s.tokens.generated)).toBe(60);
  });
  it("resets history on process restart or backward counters", () => {
    const first = snapshot({
      tokens: { prompt: 0, cached: 0, computed: 0, generated: 10 },
    });
    const restarted = snapshot({ instance_id: "new" });
    expect(appendSnapshot([first], restarted)).toEqual([restarted]);
    expect(
      appendSnapshot([first], snapshot({ uptime_seconds: 102 })),
    ).toHaveLength(1);
  });
  it("replaces an equal timestamp without discarding the preceding window", () => {
    const first = snapshot({ uptime_seconds: 98 });
    const last = snapshot();
    const live = snapshot({ tokens: { ...last.tokens, generated: 1 } });
    expect(appendSnapshot([first, last], live)).toEqual([first, live]);
  });
  it("bounds both time and sample count", () => {
    let history = [snapshot()];
    for (let i = 1; i <= 1000; i++)
      history = appendSnapshot(history, snapshot({ uptime_seconds: 100 + i }));
    expect(history).toHaveLength(MAX_SAMPLES);
    expect(
      appendSnapshot(history, snapshot({ uptime_seconds: 2000 })),
    ).toHaveLength(1);
  });
  it("hydrates a server history buffer, skipping incompatible entries", () => {
    const buffer = [
      snapshot({ uptime_seconds: 96 }),
      { schema_version: 99 }, // incompatible -> skipped, not zeroed
      snapshot({ uptime_seconds: 98 }),
      snapshot({ uptime_seconds: 100 }),
    ];
    expect(hydrateHistory(buffer).map((s) => s.uptime_seconds)).toEqual([
      96, 98, 100,
    ]);
    expect(hydrateHistory([])).toEqual([]);
  });
  it("derives histogram intervals from cumulative buckets", () => {
    const delta = histogramDelta(histogram(4), histogram(10));
    expect(delta?.count).toBe(6);
    expect(delta?.buckets).toEqual([0, 6, 6, 6]);
    expect(quantile(delta, 0.5)?.value).toBeCloseTo(0.055);
    expect(histogramDelta(histogram(10), histogram(4))).toBeNull();
  });
  it("labels overflow percentiles as lower bounds, not fabricated exact values", () => {
    const overflow = { bounds: [0.1, 1], buckets: [0, 0], count: 1, sum: 5 };
    expect(percentile(quantile(overflow, 0.95))).toBe("≥ 1.00 s");
  });
  it("rejects partial/incompatible metrics and corrupt histogram data", () => {
    expect(parseSnapshot(snapshot())).toEqual(snapshot());
    expect(() => parseSnapshot({ schema_version: 2 })).toThrow();
    const invalid = snapshot();
    invalid.latency.ttft.buckets = [2, 1, 0, 0];
    expect(() => parseSnapshot(invalid)).toThrow();
    expect(() =>
      parseSnapshot({ ...snapshot(), uptime_seconds: NaN }),
    ).toThrow();
  });
  it("accepts explicitly unavailable pool and draft measurements without inventing values", () => {
    const unknown = snapshot();
    unknown.pools.gdn.active = null;
    unknown.pools.gdn.free = null;
    unknown.speculation.draft_tokens = null;
    expect(parseSnapshot(unknown).speculation.draft_tokens).toBeNull();
  });
  it("validates optional tiered GDN checkpoint pool stats", () => {
    const tiered = snapshot({
      pools: {
        kv: { capacity: 100, active: 10, cached: 20, free: 70 },
        gdn: { capacity: 179, active: 4, cached: 46, free: 129 },
        gdn_checkpoints: {
          vram_capacity: 16,
          vram_used: 12,
          host_capacity: 99,
          host_used: 34,
        },
      },
    });
    expect(parseSnapshot(tiered).pools.gdn_checkpoints).toEqual({
      vram_capacity: 16,
      vram_used: 12,
      host_capacity: 99,
      host_used: 34,
    });
    const malformed = {
      ...tiered,
      pools: {
        ...tiered.pools,
        gdn_checkpoints: {
          vram_capacity: -1,
          vram_used: 0,
          host_capacity: 0,
          host_used: 0,
        },
      },
    };
    expect(() => parseSnapshot(malformed)).toThrow();
    const withLora = snapshot({
      config: {
        tp_size: 1,
        kv_format: "tq4",
        speculation: "none",
        lora_adapters: ["sql-expert"],
      },
    });
    expect(parseSnapshot(withLora).config.lora_adapters).toEqual([
      "sql-expert",
    ]);
    expect(() =>
      parseSnapshot({
        ...withLora,
        config: { ...withLora.config, lora_adapters: [123] },
      }),
    ).toThrow();
  });
  it("does not draw across unavailable samples or disconnected intervals", () => {
    const points = normalizeChartPoints([
      { time: 100, value: 1 },
      { time: 102, value: 2 },
      { time: 104, value: null },
      { time: 106, value: 1 },
      { time: 140, value: 1 },
    ]);
    expect(points).toEqual([
      { time: 100, value: 1 },
      { time: 102, value: 2 },
      { time: 104, value: null },
      { time: 106, value: 1 },
      { time: 123, value: null },
      { time: 140, value: 1 },
    ]);
  });
  it("validates optional cascade_router snapshots", () => {
    const withRouter = snapshot({
      cascade_router: {
        total_requests: 104,
        local_requests: 33,
        cloud_requests: 71,
        intake_cloud_requests: 2,
        reassess_cloud_requests: 14,
        router_fallbacks: 0,
        cloud_upstream_errors: 0,
        mean_router_latency_ms: 14.6,
        total_spend_usd: 1.68,
        models: [
          {
            model: "local",
            is_local: true,
            requests: 33,
            prompt_tokens: 0,
            completion_tokens: 0,
            cached_tokens: 0,
            spend_usd: 0,
          },
          {
            model: "anthropic/claude-sonnet-4.6",
            is_local: false,
            requests: 71,
            prompt_tokens: 180000,
            completion_tokens: 14200,
            cached_tokens: 95000,
            spend_usd: 1.68,
          },
        ],
      },
    });
    expect(parseSnapshot(withRouter).cascade_router?.total_spend_usd).toBe(
      1.68,
    );
    expect(() =>
      parseSnapshot({
        ...withRouter,
        cascade_router: { ...withRouter.cascade_router, total_spend_usd: -1 },
      }),
    ).toThrow();
  });
});
