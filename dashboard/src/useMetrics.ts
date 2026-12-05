import { useEffect, useState } from "react";
import { apiUrl } from "./basePath";
import {
  appendSnapshot,
  hydrateHistory,
  parseSnapshot,
  type Snapshot,
} from "./metrics";

export interface MetricsState {
  history: Snapshot[];
  connection: "connecting" | "live" | "offline" | "paused";
  error: string | null;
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
    let epoch = 0;

    async function poll() {
      if (disposed || document.hidden) return;
      const controller = new AbortController();
      request = controller;
      const timeout = setTimeout(() => controller.abort(), 5000);
      try {
        const response = await fetch(apiUrl("/api/metrics"), {
          signal: controller.signal,
          cache: "no-store",
          credentials: "same-origin",
          headers: { Accept: "application/json" },
        });
        if (!response.ok)
          throw new Error(`Metrics endpoint returned HTTP ${response.status}`);
        const snapshot = parseSnapshot(await response.json());
        if (!disposed && request === controller)
          setState((previous) => ({
            history: appendSnapshot(previous.history, snapshot),
            connection: "live",
            error: null,
          }));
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
        clearTimeout(timeout);
        if (!disposed && request === controller) {
          request = null;
          timer = setTimeout(() => void poll(), 2000);
        }
      }
    }

    // Backfill the full 5-minute window from the server-side ring buffer. The server, not this
    // tab, is the source of truth for history, so time spent in a background tab (or a refresh,
    // or opening the dashboard after a run) is no longer a blind spot (issue #30). Best-effort:
    // if the endpoint is unavailable we silently fall back to live polling.
    async function backfill() {
      if (disposed) return;
      const controller = new AbortController();
      backfillRequest = controller;
      const timeout = setTimeout(() => controller.abort(), 5000);
      try {
        const response = await fetch(apiUrl("/api/metrics/history"), {
          signal: controller.signal,
          cache: "no-store",
          credentials: "same-origin",
          headers: { Accept: "application/json" },
        });
        if (!response.ok) return;
        const data: unknown = await response.json();
        if (
          !disposed &&
          backfillRequest === controller &&
          Array.isArray(data)
        ) {
          const hydrated = hydrateHistory(data);
          if (hydrated.length > 0)
            setState((previous) => {
              const localTail = previous.history.at(-1)?.uptime_seconds;
              const hydratedTail = hydrated.at(-1)?.uptime_seconds;
              // Never move the chart backwards: if this tab already holds a newer tail than the
              // server window (e.g. the sampler just restarted), keep it; the next poll appends.
              const history =
                localTail !== undefined &&
                hydratedTail !== undefined &&
                localTail > hydratedTail
                  ? previous.history
                  : hydrated;
              return { ...previous, history, connection: "live", error: null };
            });
        }
      } catch {
        // History is best-effort; live polling still shows current state.
      } finally {
        clearTimeout(timeout);
        if (backfillRequest === controller) backfillRequest = null;
      }
    }

    function visibilityChanged() {
      epoch += 1; // supersede any in-flight hydration chain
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
      if (!document.hidden) hydrateThenPoll();
    }
    // Hydrate the server's 5-minute window first, then maintain liveness with the live poll, so
    // the chart is whole before new samples append (and a backgrounded tab backfills on return).
    function hydrateThenPoll() {
      const myEpoch = epoch;
      void backfill().then(() => {
        // Only the current chain may start the poll loop; a superseded (aborted) chain must not,
        // or hide+show inside the backfill window would launch overlapping polls.
        if (!disposed && !document.hidden && myEpoch === epoch) void poll();
      });
    }
    document.addEventListener("visibilitychange", visibilityChanged);
    hydrateThenPoll();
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
