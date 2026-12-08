import { fireEvent, render, screen, within } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import userEvent from "@testing-library/user-event";
import { Dashboard } from "./App";
import { histogram, snapshot } from "./fixtures";

describe("dashboard states", () => {
  it("shows an intentional connecting state without invented data", async () => {
    render(
      <Dashboard
        state={{ history: [], connection: "connecting", error: null }}
      />,
    );
    expect(screen.getByRole("status")).toHaveTextContent("Connecting");
    expect(screen.getByText("Waiting for engine…")).toBeVisible();
    expect(screen.queryByText("0 ms")).not.toBeInTheDocument();
    expect(
      within(screen.getByRole("region", { name: "Tokens" })).getAllByText("—"),
    ).toHaveLength(2);
    expect(await screen.findAllByText("Collecting observations")).toHaveLength(
      2,
    );
  });
  it("shows real model, capacity and load with accessible chart descriptions", async () => {
    render(
      <Dashboard
        state={{ history: [snapshot()], connection: "live", error: null }}
      />,
    );
    expect(screen.getByRole("status")).toHaveTextContent("Engine ready");
    expect(
      screen
        .getByRole("link", { name: "warp34 home" })
        .querySelector("img.brand-logo"),
    ).toHaveAttribute("alt", "warp34");
    expect(screen.getByText("test/model")).toBeVisible();
    expect(
      screen.getByRole("img", {
        name: /KV cache: 10 active, 20 evictable, 70 free/,
      }),
    ).toBeVisible();
    expect(
      await screen.findByRole("img", { name: /Generation throughput/ }),
    ).toBeVisible();
    const throughput = within(
      screen.getByRole("region", { name: "Generation throughput" }),
    );
    expect(throughput.getByText("Requests · left")).toBeVisible();
    expect(throughput.getByText(/running · .* queued/)).toBeVisible();
    expect(
      within(
        screen.getByRole("region", { name: "Engine request outcomes" }),
      ).getByText("Completed"),
    ).toBeVisible();
    expect(screen.queryByRole("region", { name: "Requests" })).toBeNull();
    expect(screen.queryByText("Draft acceptance")).not.toBeInTheDocument();
  });
  it("shows startup totals from the first snapshot without adding cache hits again", () => {
    render(
      <Dashboard
        state={{
          history: [
            snapshot({
              tokens: {
                prompt: 9000,
                cached: 3000,
                computed: 6000,
                generated: 0,
              },
            }),
          ],
          connection: "live",
          error: null,
        }}
      />,
    );
    const tokens = within(screen.getByRole("region", { name: "Tokens" }));
    expect(tokens.getByText("9,000")).toBeVisible();
    expect(tokens.getByText("0")).toBeVisible();
    expect(tokens.queryByText(/cloud/i)).toBeNull();
  });
  it("keeps the last snapshot but explicitly labels disconnected data", () => {
    render(
      <Dashboard
        state={{
          history: [snapshot()],
          connection: "offline",
          error: "Network unavailable",
        }}
      />,
    );
    expect(screen.getByRole("status")).toHaveTextContent("Disconnected");
    expect(screen.getByRole("alert")).toHaveTextContent(
      "last received snapshot",
    );
    expect(screen.getByText("test/model")).toBeVisible();
  });
  it("separates unhealthy worker state from a healthy metrics connection", () => {
    render(
      <Dashboard
        state={{
          history: [snapshot({ status: "unhealthy" })],
          connection: "live",
          error: null,
        }}
      />,
    );
    expect(screen.getByRole("status")).toHaveTextContent("Engine unhealthy");
    expect(screen.getByRole("alert")).toHaveTextContent("worker is unhealthy");
  });
  it("renders untrusted model names as text, never markup", () => {
    render(
      <Dashboard
        state={{
          history: [snapshot({ model: '<img src=x onerror="alert(1)">' })],
          connection: "live",
          error: null,
        }}
      />,
    );
    expect(screen.getByText('<img src=x onerror="alert(1)">')).toBeVisible();
    expect(document.querySelectorAll("img:not(.brand-logo)")).toHaveLength(0);
  });
  it("provides a read-only connection guide and security warning", async () => {
    const user = userEvent.setup();
    render(
      <Dashboard
        state={{
          history: [
            snapshot({
              model: "Qwen/Qwen3.5-4B",
              config: {
                tp_size: 1,
                kv_format: "tq4",
                speculation: "none",
                max_model_len: 8192,
              },
            }),
          ],
          connection: "live",
          error: null,
        }}
      />,
    );
    fireEvent.click(screen.getByRole("link", { name: "Connect" }));
    expect(
      screen.getByRole("heading", { name: "Bring your coding agent." }),
    ).toBeVisible();
    expect(
      screen.getByText(/CLAUDE_CODE_MAX_OUTPUT_TOKENS=2048/),
    ).toBeVisible();
    expect(screen.getByText(/claude --model "Qwen\/Qwen3.5-4B"/)).toBeVisible();
    await user.click(screen.getByRole("tab", { name: "Codex CLI" }));
    expect(screen.getByText(/model_context_window = 8192/)).toBeVisible();
    expect(screen.getByText(/\[model_providers\.warp34\]/)).toBeVisible();
    await user.click(screen.getByRole("tab", { name: "OpenCode" }));
    expect(
      screen.getByText(/"model": "warp34\/Qwen\/Qwen3.5-4B"/),
    ).toBeVisible();
    expect(
      screen.getByText(/API-key authentication is optional/),
    ).toBeVisible();
    expect(screen.getByText(/Use --no-webui to disable/)).toHaveTextContent(
      /metrics and health remain available/,
    );
    expect(screen.getByRole("link", { name: "/api/metrics" })).toHaveAttribute(
      "href",
      "/api/metrics",
    );
    window.history.replaceState(null, "", "/");
  });
  it("supports arrow-key integration tabs with associated panels", async () => {
    const user = userEvent.setup();
    render(
      <Dashboard
        initialEntries={["/connect"]}
        state={{ history: [], connection: "connecting", error: null }}
      />,
    );
    const first = screen.getByRole("tab", { name: "Claude Code" });
    first.focus();
    await user.keyboard("{ArrowRight}");
    const codex = screen.getByRole("tab", { name: "Codex CLI" });
    expect(codex).toHaveFocus();
    expect(codex).toHaveAttribute("aria-selected", "true");
    expect(screen.getByRole("tabpanel", { name: "Codex CLI" })).toHaveAttribute(
      "id",
      codex.getAttribute("aria-controls"),
    );
    await user.keyboard("{End}");
    expect(screen.getByRole("tab", { name: "Python & cURL" })).toHaveFocus();
  });
  it("announces a failed clipboard write instead of silently ignoring it", async () => {
    const user = userEvent.setup();
    vi.spyOn(navigator.clipboard, "writeText").mockRejectedValue(
      new Error("Denied"),
    );
    render(
      <Dashboard
        initialEntries={["/connect"]}
        state={{ history: [], connection: "connecting", error: null }}
      />,
    );
    await user.click(screen.getAllByRole("button", { name: /Copy/ })[0]);
    expect(await screen.findByRole("alert")).toHaveTextContent(
      "Could not copy",
    );
  });
  it("populates throughput and latency panels for zero-generated-token decision workloads", async () => {
    const s1 = snapshot({
      uptime_seconds: 100,
      tokens: { prompt: 1000, computed: 1000, cached: 0, generated: 0 },
      latency: {
        ttft: histogram(0),
        queue: histogram(10),
        e2e: histogram(10),
        time_per_output_token: histogram(0),
      },
    });
    const s2 = snapshot({
      uptime_seconds: 102,
      tokens: { prompt: 3000, computed: 3000, cached: 0, generated: 0 },
      latency: {
        ttft: histogram(0),
        queue: histogram(20),
        e2e: histogram(20),
        time_per_output_token: histogram(0),
      },
    });
    render(
      <Dashboard
        state={{ history: [s1, s2], connection: "live", error: null }}
      />,
    );
    expect(screen.getByText("Prompt tok/s · right")).toBeVisible();
    expect(screen.getByText("1,000")).toBeVisible();
    expect(screen.getByText("Mean decision E2E")).toBeVisible();
    const throughput = within(
      screen.getByRole("region", { name: "Prompt evaluation throughput" }),
    );
    expect(
      await throughput.findByRole("img", {
        name: /Prompt evaluation throughput.*Latest 1.0k tokens per second/,
      }),
    ).toBeVisible();
    const latency = within(
      screen.getByRole("region", { name: "End-to-end latency" }),
    );
    expect(
      await latency.findByRole("img", {
        name: /p95 engine end-to-end latency.*Latest 95.5 milliseconds/i,
      }),
    ).toBeVisible();
  });
  it("does not fill gaps in a TTFT chart with E2E observations", async () => {
    const baseline = snapshot();
    const firstToken = snapshot({
      uptime_seconds: 102,
      latency: { ...baseline.latency, ttft: histogram(1) },
    });
    const idle = snapshot({ ...firstToken, uptime_seconds: 140 });
    const completed = snapshot({
      ...idle,
      uptime_seconds: 142,
      latency: { ...idle.latency, e2e: histogram(1) },
    });
    render(
      <Dashboard
        state={{
          history: [baseline, firstToken, idle, completed],
          connection: "live",
          error: null,
        }}
      />,
    );
    const latency = within(
      screen.getByRole("region", { name: "Time to first token" }),
    );
    expect(
      await latency.findByRole("img", {
        name: /p95 engine time to first token.*Latest observation unavailable.*Peak 95.5 milliseconds/i,
      }),
    ).toBeVisible();
  });
  it("distinguishes observed prefix work from startup counters", () => {
    const first = snapshot({
      tokens: { prompt: 500, cached: 20, computed: 80, generated: 1 },
    });
    const next = snapshot({
      uptime_seconds: 102,
      tokens: { prompt: 600, cached: 50, computed: 90, generated: 2 },
    });
    render(
      <Dashboard
        state={{ history: [first, next], connection: "live", error: null }}
      />,
    );
    const prefix = within(screen.getByRole("region", { name: "Prefix reuse" }));
    expect(
      prefix.getByRole("img", {
        name: /75.*cached.*cached plus computed.*observed window/i,
      }),
    ).toBeVisible();
    expect(
      prefix.getByText("Cached tokens since startup").parentElement,
    ).toHaveTextContent("50");
    expect(
      prefix.getByText("Computed prompt tokens since startup").parentElement,
    ).toHaveTextContent("90");
  });
  it("scales Connect output token budgets above 4096 for long-context servers", () => {
    render(
      <Dashboard
        initialEntries={["/connect"]}
        state={{
          history: [
            snapshot({
              model: "Qwen/Qwen3.5-4B",
              config: {
                tp_size: 1,
                kv_format: "tq4",
                speculation: "mtp",
                max_model_len: 65536,
              },
            }),
          ],
          connection: "live",
          error: null,
        }}
      />,
    );
    expect(
      screen.getByText(/CLAUDE_CODE_MAX_OUTPUT_TOKENS=16384/),
    ).toBeVisible();
  });
  it("renders context badge, cached pool counts, tiered GDN checkpoint occupancy, and paused status", () => {
    render(
      <Dashboard
        state={{
          history: [
            snapshot({
              config: {
                tp_size: 2,
                dp_size: 4,
                kv_format: "tq4",
                speculation: "dflash2",
                max_model_len: 262144,
              },
              pools: {
                kv: { capacity: 16384, active: 64, cached: 512, free: 15808 },
                gdn: { capacity: 179, active: 4, cached: 46, free: 129 },
                gdn_checkpoints: {
                  vram_capacity: 16,
                  vram_used: 12,
                  host_capacity: 99,
                  host_used: 34,
                },
              },
            }),
          ],
          connection: "paused",
          error: null,
        }}
      />,
    );
    expect(screen.getByText("DP 4")).toBeVisible();
    expect(screen.getByText("256k ctx")).toBeVisible();
    expect(screen.getByText("512 cached · 15,808 free")).toBeVisible();
    expect(screen.getByText("WHT128-Q8 checkpoints")).toBeVisible();
    expect(screen.getByText("L1 12/16 VRAM · L2 34/99 RAM")).toBeVisible();
    expect(screen.getByRole("status")).toHaveTextContent("Paused");
    expect(screen.queryByRole("contentinfo")).toBeNull();
  });
  it("shows subtle LoRA adapter indicators on Overview when adapters are loaded", () => {
    const { rerender } = render(
      <Dashboard
        state={{
          history: [
            snapshot({
              config: {
                tp_size: 1,
                kv_format: "tq4",
                speculation: "none",
                lora_adapters: ["sql-expert"],
              },
            }),
          ],
          connection: "live",
          error: null,
        }}
      />,
    );
    expect(screen.getByText("LoRA: sql-expert")).toBeVisible();

    rerender(
      <Dashboard
        state={{
          history: [
            snapshot({
              config: {
                tp_size: 1,
                kv_format: "tq4",
                speculation: "none",
                lora_adapters: ["sql-expert", "code-review"],
              },
            }),
          ],
          connection: "live",
          error: null,
        }}
      />,
    );
    expect(screen.getByText("2 LoRAs")).toBeVisible();
    expect(screen.getByText("LoRA: sql-expert, code-review")).toBeVisible();
  });
  it("renders Cascade Router per-model split and cloud spend when enabled", () => {
    render(
      <Dashboard
        state={{
          history: [
            snapshot({
              model: "Ternary-Bonsai-2.5-27B",
              tokens: {
                prompt: 2234,
                generated: 101,
                cached: 1234,
                computed: 1000,
              },
              cascade_router: {
                local_usage_tracked: true,
                total_requests: 100,
                local_requests: 30,
                cloud_requests: 70,
                intake_cloud_requests: 3,
                reassess_cloud_requests: 12,
                router_fallbacks: 0,
                cloud_upstream_errors: 0,
                mean_router_latency_ms: 14.2,
                total_spend_usd: 1.54,
                models: [
                  {
                    model: "anthropic/claude-sonnet-4.6",
                    is_local: false,
                    requests: 70,
                    prompt_tokens: 350000,
                    completion_tokens: 27900,
                    cached_tokens: 160000,
                    spend_usd: 1.54,
                  },
                  {
                    model: "local",
                    is_local: true,
                    requests: 30,
                    prompt_tokens: 2100,
                    completion_tokens: 99,
                    cached_tokens: 1000,
                    spend_usd: 0,
                  },
                ],
              },
            }),
          ],
          connection: "live",
          error: null,
        }}
      />,
    );
    expect(
      screen.getByRole("heading", { name: "Router (experimental)" }),
    ).toBeVisible();
    expect(screen.getByText("14.2 ms avg · 100 routed")).toBeVisible();
    expect(screen.getByText("3 intake · 12 reassess")).toBeVisible();
    expect(screen.getByText("Fallbacks to local")).toBeVisible();
    expect(screen.queryByText(/effort mix|thinking effort/i)).toBeNull();
    expect(screen.getAllByText("$1.54")).toHaveLength(2);
    expect(screen.getByText("anthropic/claude-sonnet-4.6")).toBeVisible();
    expect(screen.getByText("350.0k / 27.9k")).toBeVisible();
    expect(screen.getByText("2.10k / 99")).toBeVisible();
    const usage = within(screen.getByRole("region", { name: "Tokens" }));
    expect(usage.getByText("352,234")).toBeVisible();
    expect(usage.getByText("28,001")).toBeVisible();
    expect(usage.getByText("Local 2,234 · Cloud 350,000")).toBeVisible();
    expect(usage.getByText("Local 101 · Cloud 27,900")).toBeVisible();
  });
});
