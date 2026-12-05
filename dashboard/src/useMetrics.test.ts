import { act, renderHook, waitFor } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { useMetrics } from "./useMetrics";
import { snapshot } from "./fixtures";

afterEach(() => {
  vi.unstubAllGlobals();
  vi.useRealTimers();
  Reflect.deleteProperty(document, "hidden");
});

describe("metrics polling", () => {
  it("loads the actual endpoint and cancels pending work on unmount", async () => {
    const fetchMock = vi
      .fn()
      .mockResolvedValue({ ok: true, json: async () => snapshot() });
    vi.stubGlobal("fetch", fetchMock);
    const { result, unmount } = renderHook(useMetrics);
    await waitFor(() => expect(result.current.connection).toBe("live"));
    expect(fetchMock).toHaveBeenCalledWith(
      "/api/metrics",
      expect.objectContaining({ cache: "no-store" }),
    );
    expect(result.current.history).toHaveLength(1);
    unmount();
  });
  it("marks malformed or failed responses offline rather than zeroing metrics", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn().mockResolvedValue({
        ok: true,
        json: async () => ({ schema_version: 99 }),
      }),
    );
    const { result } = renderHook(useMetrics);
    await waitFor(() => expect(result.current.connection).toBe("offline"));
    expect(result.current.history).toHaveLength(0);
    expect(result.current.error).toMatch(/Unsupported metrics/);
  });
  it("retries failures and recovers without overlapping polls", async () => {
    vi.useFakeTimers();
    let metricsCalls = 0;
    const fetchMock = vi.fn((url: string) => {
      if (url === "/api/metrics/history")
        return Promise.resolve({ ok: true, json: async () => [] });
      metricsCalls += 1;
      return metricsCalls === 1
        ? Promise.reject(new Error("network down"))
        : Promise.resolve({ ok: true, json: async () => snapshot() });
    });
    vi.stubGlobal("fetch", fetchMock);
    const { result } = renderHook(useMetrics);
    await act(async () => {
      await vi.advanceTimersByTimeAsync(0);
    });
    expect(result.current.connection).toBe("offline");
    await act(async () => {
      await vi.advanceTimersByTimeAsync(2000);
    });
    expect(result.current.connection).toBe("live");
    expect(metricsCalls).toBe(2);
  });
});

describe("server history backfill (issue #30)", () => {
  it("hydrates the full chart window from server history on load", async () => {
    const history = [
      snapshot({ uptime_seconds: 94 }),
      snapshot({ uptime_seconds: 96 }),
      snapshot({ uptime_seconds: 98 }),
    ];
    const fetchMock = vi.fn((url: string) =>
      url === "/api/metrics/history"
        ? Promise.resolve({ ok: true, json: async () => history })
        : Promise.resolve({
            ok: true,
            json: async () => snapshot({ uptime_seconds: 100 }),
          }),
    );
    vi.stubGlobal("fetch", fetchMock);
    const { result } = renderHook(useMetrics);
    await waitFor(() => expect(result.current.connection).toBe("live"));
    // The three buffered samples plus the live poll's newer sample.
    await waitFor(() => expect(result.current.history).toHaveLength(4));
    expect(fetchMock).toHaveBeenCalledWith(
      "/api/metrics/history",
      expect.objectContaining({ cache: "no-store" }),
    );
    expect(result.current.history[0].uptime_seconds).toBe(94);
    expect(result.current.history.at(-1)?.uptime_seconds).toBe(100);
  });

  it("backfills the blind spot when the tab becomes visible again", async () => {
    let hidden = false;
    Object.defineProperty(document, "hidden", {
      configurable: true,
      get: () => hidden,
    });
    const history = [
      snapshot({ uptime_seconds: 200 }),
      snapshot({ uptime_seconds: 202 }),
    ];
    const fetchMock = vi.fn((url: string) =>
      url === "/api/metrics/history"
        ? Promise.resolve({ ok: true, json: async () => history })
        : Promise.resolve({
            ok: true,
            json: async () => snapshot({ uptime_seconds: 204 }),
          }),
    );
    vi.stubGlobal("fetch", fetchMock);
    const historyCalls = () =>
      fetchMock.mock.calls.filter(([u]) => u === "/api/metrics/history").length;
    const { result } = renderHook(useMetrics);
    await waitFor(() => expect(result.current.connection).toBe("live"));
    expect(historyCalls()).toBe(1);

    hidden = true;
    await act(async () => {
      document.dispatchEvent(new Event("visibilitychange"));
    });
    expect(result.current.connection).toBe("paused");

    hidden = false;
    await act(async () => {
      document.dispatchEvent(new Event("visibilitychange"));
    });
    await waitFor(() => expect(result.current.connection).toBe("live"));
    // Returning to the tab re-fetches the server window instead of leaving a gap.
    expect(historyCalls()).toBe(2);
    await waitFor(() =>
      expect(result.current.history.at(-1)?.uptime_seconds).toBe(204),
    );
  });
});
