import { describe, expect, it } from "vitest";
import {
  histogramDelta,
  MAX_SAMPLES,
  parseSnapshot,
  quantile,
  type Snapshot,
} from "../metrics";
import { previewState, scenarioIds } from "./scenarios";

const counters = (s: Snapshot) => [
  ...Object.values(s.tokens),
  s.requests.submitted,
  s.requests.completed,
  s.requests.cancelled,
  s.requests.failed,
  ...Object.values(s.http_responses),
  s.speculation.rounds,
  s.speculation.accepted_tokens,
  s.speculation.draft_tokens ?? 0,
];

describe("preview telemetry", () => {
  it("starts connecting without inventing a snapshot", () => {
    expect(scenarioIds).toEqual([
      "connecting",
      "idle",
      "steady",
      "busy",
      "router",
      "stale",
    ]);
    expect(previewState("connecting", 1)).toEqual({
      history: [],
      connection: "connecting",
      error: null,
    });
  });

  it.each(scenarioIds.filter((id) => id !== "connecting"))(
    "%s is a selectable suffix of the same valid engine timeline",
    (id) => {
      const { history } = previewState(id, MAX_SAMPLES);
      expect(history).toHaveLength(MAX_SAMPLES);
      for (const n of [1, 23])
        expect(previewState(id, n).history).toEqual(history.slice(-n));
      for (const [i, sample] of history.entries()) {
        expect(parseSnapshot(sample)).toBe(sample);
        expect(sample.tokens.prompt).toBe(
          sample.tokens.computed + sample.tokens.cached,
        );
        const { completed, cancelled, failed, running, waiting, submitted } =
          sample.requests;
        expect(submitted).toBe(
          completed + cancelled + failed + running + waiting,
        );
        for (const p of [sample.pools.kv, sample.pools.gdn])
          expect(p.capacity).toBe(p.cached + p.active! + p.free!);
        if (!i) continue;
        const prev = history[i - 1];
        expect(sample.uptime_seconds - prev.uptime_seconds).toBe(2);
        const before = counters(prev);
        expect(
          counters(sample).every(
            (n, k) => Number.isSafeInteger(n) && n >= before[k],
          ),
        ).toBe(true);
        for (const key of Object.keys(
          sample.latency,
        ) as (keyof Snapshot["latency"])[]) {
          const delta = histogramDelta(prev.latency[key], sample.latency[key]);
          expect(delta?.buckets.at(-1)).toBe(delta?.count);
          expect(delta).not.toBeNull();
          expect(sample.latency[key].sum).toBeGreaterThanOrEqual(
            prev.latency[key].sum,
          );
        }
      }
    },
  );

  it.each([0, 152, 1.5, NaN])("rejects invalid window %s", (n) => {
    expect(() => previewState("idle", n)).toThrow(RangeError);
  });

  it("can omit a 30-second interval without losing accumulated work", () => {
    const full = previewState("steady", MAX_SAMPLES).history;
    const gapped = previewState("steady", MAX_SAMPLES, true).history;
    expect(gapped).toEqual([...full.slice(0, -61), ...full.slice(-46)]);
    expect(gapped.at(-1)).toEqual(full.at(-1));
  });

  it("distinguishes idle, live traffic and loss of connection", () => {
    const idle = previewState("idle", 2);
    expect(idle.connection).toBe("live");
    expect(counters(idle.history[0])).toEqual(counters(idle.history[1]));
    expect(idle.history[1].requests.running).toBe(0);
    const steady = previewState("steady", MAX_SAMPLES);
    expect(steady.connection).toBe("live");
    const stale = previewState("stale", MAX_SAMPLES);
    expect(stale.connection).toBe("offline");
    expect(stale.error).toBeTruthy();
    expect(stale.history).toEqual(steady.history);
    const rates = new Set<number>();
    const p95s = new Set<number>();
    steady.history.slice(15).forEach((s, i) => {
      const prev = steady.history[i];
      rates.add((s.tokens.generated - prev.tokens.generated) / 30);
      p95s.add(
        quantile(histogramDelta(prev.latency.ttft, s.latency.ttft), 0.95)!
          .value,
      );
    });
    expect(rates.size).toBeGreaterThan(5);
    expect(p95s.size).toBeGreaterThan(5);
  });

  it("shows long-running busy and router totals without inflating the live rate", () => {
    for (const scenario of ["busy", "router"] as const) {
      const [a, b] = previewState(scenario, 2).history;
      expect(a.tokens.prompt).toBeGreaterThan(1_000_000_000);
      expect(a.tokens.generated).toBeGreaterThan(100_000_000);
      expect((b.tokens.generated - a.tokens.generated) / 2).toBeLessThan(1000);
    }
  });

  it("shows queued DP work, prefix reuse and accepted drafts under load", () => {
    const [s] = previewState("busy", 1).history;
    expect(s.config.dp_size).toBeGreaterThan(1);
    expect(s.requests.waiting).toBeGreaterThan(0);
    expect(s.tokens.cached).toBeGreaterThan(0);
    expect(s.pools.gdn_checkpoints?.host_used).toBeGreaterThan(0);
    expect(s.speculation.accepted_tokens).toBeGreaterThan(0);
    expect(s.speculation.accepted_tokens).toBeLessThan(
      s.speculation.draft_tokens!,
    );
  });

  it("accounts for local and cloud model usage separately", () => {
    const [s] = previewState("router", 1).history;
    const router = s.cascade_router!;
    expect(router.local_usage_tracked).toBe(true);
    expect(router.local_requests + router.cloud_requests).toBe(
      router.total_requests,
    );
    for (const isLocal of [true, false]) {
      const row = router.models.find((model) => model.is_local === isLocal)!;
      expect(row.requests).toBe(
        isLocal ? router.local_requests : router.cloud_requests,
      );
      expect(row.prompt_tokens).toBeGreaterThan(row.cached_tokens);
      expect(row.completion_tokens).toBeGreaterThan(0);
      expect(row.spend_usd).toBe(isLocal ? 0 : router.total_spend_usd);
    }
    expect(router.total_spend_usd).toBeGreaterThan(0);
  });
});
