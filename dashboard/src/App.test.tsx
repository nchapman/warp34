import { fireEvent, render, screen } from "@testing-library/react";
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
    expect(await screen.findAllByText("Collecting observations")).toHaveLength(
      3,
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
    expect(screen.queryByText("Draft acceptance")).not.toBeInTheDocument();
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
  it("populates throughput and latency panels for zero-generated-token decision workloads", () => {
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
    expect(screen.getByText("Prompt tokens")).toBeVisible();
    expect(screen.getByText("1,000")).toBeVisible();
    expect(screen.getByText("Mean decision E2E")).toBeVisible();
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
  it("renders context badge, cached pool counts, tiered GDN checkpoint occupancy, and paused footer", () => {
    render(
      <Dashboard
        state={{
          history: [
            snapshot({
              config: {
                tp_size: 2,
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
    expect(screen.getByText("256k ctx")).toBeVisible();
    expect(screen.getByText("512 cached · 15,808 free")).toBeVisible();
    expect(screen.getByText("WHT128-Q8 checkpoints")).toBeVisible();
    expect(screen.getByText("L1 12/16 VRAM · L2 34/99 RAM")).toBeVisible();
    expect(screen.getByRole("contentinfo")).toHaveTextContent(
      /Paused.*Read-only/,
    );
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
              cascade_router: {
                total_requests: 100,
                local_requests: 30,
                cloud_requests: 70,
                intake_cloud_requests: 3,
                observation_spill_requests: 12,
                effort_none: 10,
                effort_low: 25,
                effort_medium: 45,
                effort_high: 20,
                router_fallbacks: 0,
                cloud_upstream_errors: 0,
                mean_router_latency_ms: 14.2,
                total_spend_usd: 1.54,
                models: [
                  {
                    model: "anthropic/claude-sonnet-4.6",
                    is_local: false,
                    requests: 45,
                    prompt_tokens: 210000,
                    completion_tokens: 18500,
                    cached_tokens: 100000,
                    spend_usd: 0.62,
                  },
                  {
                    model: "local",
                    is_local: true,
                    requests: 30,
                    prompt_tokens: 0,
                    completion_tokens: 0,
                    cached_tokens: 0,
                    spend_usd: 0,
                  },
                  {
                    model: "anthropic/claude-opus-4.6",
                    is_local: false,
                    requests: 25,
                    prompt_tokens: 140000,
                    completion_tokens: 9400,
                    cached_tokens: 60000,
                    spend_usd: 0.92,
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
    expect(screen.getByText("$1.54")).toBeVisible();
    expect(screen.getByText("anthropic/claude-sonnet-4.6")).toBeVisible();
    expect(screen.getByText("anthropic/claude-opus-4.6")).toBeVisible();
    expect(screen.getByText("210.0k / 18.5k")).toBeVisible();
    expect(screen.getByText("$0.62")).toBeVisible();
    expect(screen.getByText("$0.92")).toBeVisible();
  });
});
