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

const sample = (uptime_seconds: number, instance_id = "test-instance") =>
  snapshot({ uptime_seconds, instance_id });
const response = (data: unknown) => ({ ok: true, json: async () => data });
function deferredResponse() {
  let resolve!: (data: ReturnType<typeof response>) => void;
  const promise = new Promise<ReturnType<typeof response>>((r) => {
    resolve = r;
  });
  return { promise, resolve };
}
const tick = async (ms = 2000) => {
  await act(async () => {
    await vi.advanceTimersByTimeAsync(ms);
  });
};

describe("foreground history recovery", () => {
  it("backfills once on reconnect, never on offline retries, without replacing the live tail or status", async () => {
    vi.useFakeTimers();
    const recovery = deferredResponse();
    const history = vi
      .fn()
      .mockResolvedValueOnce(response([]))
      .mockReturnValueOnce(recovery.promise);
    const live = vi
      .fn()
      .mockResolvedValueOnce(response(sample(100)))
      .mockRejectedValueOnce(new Error("offline"))
      .mockRejectedValueOnce(new Error("offline"))
      .mockResolvedValueOnce(response(sample(112)))
      .mockResolvedValueOnce(response(sample(114)))
      .mockRejectedValue(new Error("down again"));
    vi.stubGlobal("fetch", (url: string) =>
      url.endsWith("/history") ? history() : live(),
    );
    const { result } = renderHook(useMetrics);
    await tick(4000);
    expect(result.current.connection).toBe("offline");
    expect(history).toHaveBeenCalledTimes(1);
    await tick();
    expect(history).toHaveBeenCalledTimes(2);
    await tick(4000);
    await act(async () =>
      recovery.resolve(
        response([
          sample(104),
          sample(108),
          { ...sample(112), model: "stale" },
          sample(116),
        ]),
      ),
    );
    expect(result.current.history.map((s) => s.uptime_seconds)).toEqual([
      100, 104, 108, 112, 114,
    ]);
    expect(result.current.history.at(-2)?.model).not.toBe("stale");
    expect(result.current.error).toBe("down again");
    expect(result.current.connection).toBe("offline");
    expect(history).toHaveBeenCalledTimes(2);
  });

  it("uses the chart's strict uptime gap threshold even without a failed poll; ignores recovery after restart", async () => {
    vi.useFakeTimers();
    const recovery = deferredResponse();
    const history = vi
      .fn()
      .mockResolvedValueOnce(response([]))
      .mockReturnValueOnce(recovery.promise);
    const live = vi
      .fn()
      .mockResolvedValueOnce(response(sample(100)))
      .mockResolvedValueOnce(response(sample(108)))
      .mockResolvedValueOnce(response(sample(117)))
      .mockResolvedValueOnce(response(sample(200, "new")));
    vi.stubGlobal("fetch", (url: string) =>
      url.endsWith("/history") ? history() : live(),
    );
    const { result } = renderHook(useMetrics);
    await tick(2000);
    expect(history).toHaveBeenCalledTimes(1);
    await tick();
    expect(history).toHaveBeenCalledTimes(2);
    await tick();
    await act(async () => recovery.resolve(response([sample(110)])));
    expect(result.current.history).toEqual([sample(200, "new")]);
    expect(history).toHaveBeenCalledTimes(2);
  });

  it("polls independently of slow mount history and merges its older window", async () => {
    vi.useFakeTimers();
    const initial = deferredResponse();
    vi.stubGlobal("fetch", (url: string) =>
      url.endsWith("/history")
        ? initial.promise
        : Promise.resolve(response(sample(100))),
    );
    const { result } = renderHook(useMetrics);
    await tick(0);
    expect(result.current.connection).toBe("live");
    await act(async () => initial.resolve(response([sample(96), sample(98)])));
    expect(result.current.history.map((s) => s.uptime_seconds)).toEqual([
      96, 98, 100,
    ]);
  });
});

describe("recovery lifecycle", () => {
  it("times out a stuck live poll, retries, and ignores its late result", async () => {
    vi.useFakeTimers();
    const stuck = deferredResponse();
    const live = vi
      .fn()
      .mockReturnValueOnce(stuck.promise)
      .mockResolvedValue(response(sample(100)));
    vi.stubGlobal("fetch", (url: string) =>
      url.endsWith("/history") ? Promise.resolve(response([])) : live(),
    );
    const { result } = renderHook(useMetrics);
    await tick(5000);
    expect(result.current.connection).toBe("offline");
    await tick();
    expect(result.current.connection).toBe("live");
    await act(async () => stuck.resolve(response(sample(1, "old"))));
    expect(result.current.history).toEqual([sample(100)]);
  });

  it("aborts recovery on hide and unmount, and uses the new process's window on show", async () => {
    vi.useFakeTimers();
    const stale = deferredResponse();
    let hidden = false;
    Object.defineProperty(document, "hidden", {
      configurable: true,
      get: () => hidden,
    });
    const visibility = async (value: boolean) => {
      hidden = value;
      await act(async () => {
        document.dispatchEvent(new Event("visibilitychange"));
      });
    };
    const history = vi
      .fn<(signal: AbortSignal) => Promise<ReturnType<typeof response>>>()
      .mockResolvedValueOnce(response([]))
      .mockReturnValueOnce(stale.promise)
      .mockResolvedValueOnce(response([sample(4, "new"), sample(6, "new")]))
      .mockReturnValue(deferredResponse().promise);
    const live = vi
      .fn()
      .mockResolvedValueOnce(response(sample(100)))
      .mockResolvedValueOnce(response(sample(120)))
      .mockResolvedValueOnce(response(sample(8, "new")))
      .mockResolvedValue(response(sample(20, "new")));
    vi.stubGlobal(
      "fetch",
      (url: string, { signal }: { signal: AbortSignal }) =>
        url.endsWith("/history") ? history(signal) : live(),
    );
    const { result, unmount } = renderHook(useMetrics);
    await tick();
    expect(history).toHaveBeenCalledTimes(2);
    await visibility(true);
    expect(history.mock.calls[1][0].aborted).toBe(true);
    await tick(10000);
    expect(live).toHaveBeenCalledTimes(2);
    await visibility(false);
    await act(async () => stale.resolve(response([sample(110)])));
    expect(result.current.history).toEqual([
      sample(4, "new"),
      sample(6, "new"),
      sample(8, "new"),
    ]);
    await tick();
    expect(history).toHaveBeenCalledTimes(4);
    unmount();
    expect(history.mock.calls[3][0].aborted).toBe(true);
    await tick(10000);
    expect(live).toHaveBeenCalledTimes(4);
  });
});

it("does not resurrect pre-reset points when an in-flight recovery returns after a counter rollback", async () => {
  vi.useFakeTimers();
  const recovery = deferredResponse();
  const history = vi
    .fn()
    .mockResolvedValueOnce(response([]))
    .mockReturnValue(recovery.promise);
  const before = sample(112);
  const live = vi
    .fn()
    .mockResolvedValueOnce(response(sample(100)))
    .mockResolvedValueOnce(
      response({ ...before, tokens: { ...before.tokens, generated: 5 } }),
    )
    .mockResolvedValueOnce(response(sample(114)));
  vi.stubGlobal("fetch", (url: string) =>
    url.endsWith("/history") ? history() : live(),
  );
  const { result } = renderHook(useMetrics);
  await tick(4000);
  await act(async () => recovery.resolve(response([sample(104)])));
  expect(result.current.history).toEqual([sample(114)]);
});

it("expires a stuck recovery, ignores its late window, and retries history only for a new gap", async () => {
  vi.useFakeTimers();
  const stuck = deferredResponse();
  const history = vi
    .fn()
    .mockResolvedValueOnce(response([]))
    .mockReturnValueOnce(stuck.promise)
    .mockResolvedValue(response([sample(120)]));
  const live = vi
    .fn()
    .mockResolvedValueOnce(response(sample(100)))
    .mockResolvedValueOnce(response(sample(112)))
    .mockResolvedValueOnce(response(sample(112)))
    .mockResolvedValueOnce(response(sample(112)))
    .mockResolvedValueOnce(response(sample(112)))
    .mockResolvedValueOnce(response(sample(124)));
  vi.stubGlobal("fetch", (url: string) =>
    url.endsWith("/history") ? history() : live(),
  );
  const { result } = renderHook(useMetrics);
  await tick(8000);
  expect(history).toHaveBeenCalledTimes(2);
  await tick();
  expect(history).toHaveBeenCalledTimes(3);
  await act(async () => stuck.resolve(response([sample(104)])));
  expect(result.current.history.map((s) => s.uptime_seconds)).toEqual([
    100, 112, 120, 124,
  ]);
});
