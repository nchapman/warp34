import { useEffect, useState } from "react";
import { apiUrl } from "./basePath";
import {
  appendSnapshot,
  hydrateHistory,
  GAP_SECONDS,
  MAX_SAMPLES,
  WINDOW_SECONDS,
  parseSnapshot,
  type Snapshot,
} from "./metrics";

export interface MetricsState {
  history: Snapshot[];
  connection: "connecting" | "live" | "offline" | "paused";
  error: string | null;
}

// Bound the whole operation, including reading JSON. Even if a stalled body or
// fetch implementation ignores abort, it can't hold a poll/recovery slot open.
async function fetchMetrics(
  path: string,
  controller: AbortController,
): Promise<unknown> {
  const { signal } = controller;
  const timeout = setTimeout(() => controller.abort(), 5000);
  const aborted = new Promise<never>((_, reject) =>
    signal.addEventListener("abort", () => reject(signal.reason), {
      once: true,
    }),
  );
  try {
    return await Promise.race([
      aborted,
      fetch(apiUrl(path), {
        signal,
        cache: "no-store",
        credentials: "same-origin",
        headers: { Accept: "application/json" },
      }).then((response) => {
        if (!response.ok)
          throw new Error(`Metrics endpoint returned HTTP ${response.status}`);
        return response.json();
      }),
    ]);
  } finally {
    clearTimeout(timeout);
  }
}

function fillGaps(local: Snapshot[], buffered: Snapshot[]): Snapshot[] {
  const tail = local.at(-1)!;
  const added: Snapshot[] = [];
  let i = 0;
  for (const point of buffered) {
    const t = point.uptime_seconds;
    if (
      point.instance_id !== tail.instance_id ||
      t < tail.uptime_seconds - WINDOW_SECONDS
    )
      continue;
    while (i < local.length && local[i].uptime_seconds < t) i++;
    const after = local[i];
    const before = local[i - 1];
    // Keep live observations (including equal timestamps), and don't double the
    // sample density in healthy stretches: the count cap would halve the window.
    if (
      after &&
      t < after.uptime_seconds &&
      point.tokens.generated <= after.tokens.generated &&
      (!before ||
        (after.uptime_seconds - before.uptime_seconds > GAP_SECONDS &&
          before.tokens.generated <= point.tokens.generated))
    )
      added.push(point);
  }
  return added.length
    ? [...local, ...added]
        .sort((a, b) => a.uptime_seconds - b.uptime_seconds)
        .slice(-MAX_SAMPLES)
    : local;
}

export function useMetrics(): MetricsState {
  const [state, setState] = useState<MetricsState>({
    history: [],
    connection: "connecting",
    error: null,
  });
  useEffect(() => {
    let disposed = false;
    let timer: ReturnType<typeof setTimeout> | undefined;
    let request: AbortController | null = null;
    let backfillRequest: AbortController | null = null;
    let history: Snapshot[] = [];
    // Buffer mount/show history until a live sample confirms the current instance.
    let pendingWindow: Snapshot[] | null = [];

    async function poll() {
      if (disposed || document.hidden) return;
      const controller = new AbortController();
      request = controller;
      try {
        const snapshot = parseSnapshot(
          await fetchMetrics("/api/metrics", controller),
        );
        if (!disposed && request === controller) {
          const previous = history.at(-1);
          if (
            previous?.instance_id === snapshot.instance_id &&
            (previous.uptime_seconds > snapshot.uptime_seconds ||
              previous.tokens.generated > snapshot.tokens.generated)
          ) {
            // appendSnapshot starts a new series on rollback; discard any window
            // from before that reset, even if it carries the same instance ID.
            backfillRequest?.abort();
            backfillRequest = null;
            pendingWindow = null;
          }
          history = appendSnapshot(history, snapshot);
          let baseline = previous;
          if (pendingWindow) {
            history = fillGaps(history, pendingWindow);
            const sampled = pendingWindow.at(-1);
            if (
              sampled?.instance_id === snapshot.instance_id &&
              (baseline?.instance_id !== snapshot.instance_id ||
                sampled.uptime_seconds > baseline.uptime_seconds)
            )
              baseline = sampled;
            pendingWindow = null;
          }
          setState({ history, connection: "live", error: null });
          if (
            baseline &&
            baseline.instance_id === snapshot.instance_id &&
            baseline.tokens.generated <= snapshot.tokens.generated &&
            snapshot.uptime_seconds - baseline.uptime_seconds > GAP_SECONDS
          )
            void backfill();
        }
      } catch (error) {
        if (!disposed && request === controller)
          setState((previous) => ({
            ...previous,
            connection: "offline",
            error:
              error instanceof Error && error.name !== "AbortError"
                ? error.message
                : "Metrics endpoint did not respond in time",
          }));
      } finally {
        if (!disposed && request === controller) {
          request = null;
          timer = setTimeout(() => void poll(), 2000);
        }
      }
    }

    // One best-effort window per mount/show or detected gap. History never owns
    // connection status and never schedules a retry of its own.
    async function backfill() {
      if (disposed || document.hidden || backfillRequest) return;
      const controller = new AbortController();
      backfillRequest = controller;
      try {
        const data = await fetchMetrics("/api/metrics/history", controller);
        if (
          !disposed &&
          backfillRequest === controller &&
          Array.isArray(data)
        ) {
          const hydrated = hydrateHistory(data);
          if (pendingWindow !== null) {
            pendingWindow = hydrated;
            if (!history.length && hydrated.length)
              setState((old) => ({ ...old, history: hydrated }));
          } else {
            const merged = fillGaps(history, hydrated);
            history = merged;
            setState((old) => ({ ...old, history: merged }));
          }
        }
      } catch {
        // History is best-effort; live polling still shows current state.
      } finally {
        if (backfillRequest === controller) backfillRequest = null;
      }
    }

    function visibilityChanged() {
      pendingWindow = [];
      clearTimeout(timer);
      const previous = request;
      request = null;
      previous?.abort();
      const previousBackfill = backfillRequest;
      backfillRequest = null;
      previousBackfill?.abort();
      setState((old) => ({
        ...old,
        connection: document.hidden ? "paused" : "connecting",
      }));
      if (!document.hidden) start();
    }
    function start() {
      void backfill();
      void poll();
    }
    document.addEventListener("visibilitychange", visibilityChanged);
    if (document.hidden) setState((old) => ({ ...old, connection: "paused" }));
    else start();
    return () => {
      disposed = true;
      clearTimeout(timer);
      request?.abort();
      backfillRequest?.abort();
      document.removeEventListener("visibilitychange", visibilityChanged);
    };
  }, []);
  return state;
}
